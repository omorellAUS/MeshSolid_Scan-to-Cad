"""Stage 3B PR 4 regression tests:
- 3B.1 Decoupled axisymmetric hub/shroud meridians & nose-cone/root-fillet + OCC hub solid
- 3B.2 Shared (u, v) blade parameterization across 6 passages (aligned, kink-free iso-curves)
- 3B.3 Low-span B-spline with second-derivative curvature regularization & C1/G1 root-fillet tangency
- 3B.3b _GridInterp2 NaN/Inf nearest-finite fill, out-of-bounds (p, v) clamping, and .npz round-trip
- 3B.4 Raw-mesh zone-split verification (blade_flank vs le_root_fillet) & handoff_parametric routing
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from meshsolid.accuracy import class_limits
from meshsolid.impeller import _GridInterp2, _save_grid_capture
from meshsolid.impeller_param_fit import (
    IMPELLER_ZONE_GATE_SCHEMA_VERSION,
    build_shared_uv_frame,
    decouple_hub_shroud_and_nose_cone,
    evaluate_impeller_blade_zones,
    fit_blade_from_grid_capture,
    fit_regularized_blade_bspline,
    impeller_zone_gate_spec,
    parameterize_blade_passages,
    trim_blade_to_hub_shroud,
)
from meshsolid.pipeline import Params


def _synthetic_meridians() -> tuple[np.ndarray, np.ndarray]:
    """Smooth centrifugal impeller hub and shroud (z, r) meridians (eye at z=24, back at z=0)."""
    t = np.linspace(0.0, 1.0, 41)
    # Hub: nose tip at (z=24, r=0.5) smoothly flaring to (z=4, r=36)
    z_hub = 24.0 - 20.0 * t
    r_hub = 0.5 + 35.5 * (t ** 1.6)
    hub_zr = np.column_stack([z_hub, r_hub])

    # Shroud: eye at (z=24, r=14) flaring to (z=10, r=38)
    z_shr = 24.0 - 14.0 * t
    r_shr = 14.0 + 24.0 * (t ** 1.35)
    shroud_zr = np.column_stack([z_shr, r_shr])
    return hub_zr, shroud_zr


def _synthetic_six_passages(
    hub_zr: np.ndarray,
    shroud_zr: np.ndarray,
    n_blades: int = 6,
) -> list[np.ndarray]:
    """Generate 6 angularly periodic blade passages in cylindrical (r, theta, z)."""
    hub_s = hub_zr[np.argsort(hub_zr[:, 0])]
    shr_s = shroud_zr[np.argsort(shroud_zr[:, 0])]
    u = np.linspace(0.0, 1.0, 21)
    v = np.linspace(0.0, 1.0, 13)
    UU, VV = np.meshgrid(u, v, indexing="ij")
    z_le, z_te = 22.0, 10.0
    Z = z_le + UU * (z_te - z_le)
    R_h = np.interp(Z, hub_s[:, 0], hub_s[:, 1])
    R_s = np.interp(Z, shr_s[:, 0], shr_s[:, 1])
    R = R_h + VV * (R_s - R_h)
    # Smooth backswept camber meanline
    TH_base = 0.15 + 0.45 * (UU ** 1.4) - 0.12 * VV * UU
    sector = 2.0 * math.pi / n_blades
    passages = []
    for k in range(n_blades):
        th_k = TH_base + k * sector
        passages.append(np.column_stack([R.ravel(), th_k.ravel(), Z.ravel()]))
    return passages


# ---------------------------------------------------------------------------
# 1. 3B.1 — Nose-cone & hub/shroud decoupling + OCC hub revolution solid
# ---------------------------------------------------------------------------

def test_decouple_hub_shroud_and_nose_cone_clean_occ_solid():
    hub_zr, shroud_zr = _synthetic_meridians()
    dec = decouple_hub_shroud_and_nose_cone(
        hub_zr,
        shroud_zr,
        nose_cone_r_max=5.0,
        root_fillet_v_min=0.08,
        build_occ_hub=True,
    )
    assert len(dec.nose_cone_zr) > 0
    assert len(dec.hub_meridian_zr) > 0
    assert np.all(dec.nose_cone_zr[:, 1] <= 5.0 + 1e-9)
    assert np.all(dec.hub_meridian_zr[:, 1] > 5.0 - 1e-9)
    assert dec.cusp_count == 0
    assert dec.pole_spike is False
    assert dec.pinched_transition is False
    assert dec.monotonic_nose_transition is True
    assert dec.min_passage_height_mm > 1.0

    # OCC revolved hub solid must be closed and valid
    assert dec.occ_hub_shape is not None
    assert dec.occ_hub_check is not None
    assert dec.occ_hub_check["valid_solid"] is True
    assert dec.occ_hub_check["brep_valid"] is True
    assert dec.occ_hub_check["free_edges"] == 0
    assert dec.occ_hub_check["n_solids"] == 1
    assert dec.occ_hub_check["volume_mm3"] > 0.0

    # Trimming excludes nose-cone cap and root-fillet band
    probe_zr = np.array([
        [23.5, 2.0],   # inside nose-cone cap -> excluded
        [18.0, 6.2],   # inside root-fillet band near hub -> excluded
        [18.0, 15.0],  # clean mid-span blade point -> kept
        [14.0, 24.0],  # clean mid-span blade point -> kept
    ])
    mask = trim_blade_to_hub_shroud(probe_zr, dec, include_root_fillet=False)
    assert mask.tolist() == [False, False, True, True]


def test_decouple_detects_nose_cone_cusp_and_pole_spike():
    hub_zr, shroud_zr = _synthetic_meridians()
    bad_hub = hub_zr.copy()
    # Inject a sharp radial inward spike / cusp right at the nose-cone junction
    bad_hub[3, 1] = bad_hub[3, 1] + 4.5
    bad_hub[4, 1] = max(0.2, bad_hub[4, 1] - 3.0)
    dec = decouple_hub_shroud_and_nose_cone(
        bad_hub,
        shroud_zr,
        nose_cone_r_max=6.0,
        build_occ_hub=False,
    )
    assert dec.cusp_count > 0
    assert dec.pole_spike is True
    assert dec.monotonic_nose_transition is False


# ---------------------------------------------------------------------------
# 2. 3B.2 — Shared (u, v) blade parameterization across 6 passages
# ---------------------------------------------------------------------------

def test_shared_uv_parameterization_six_passages_aligned():
    hub_zr, shroud_zr = _synthetic_meridians()
    passages = _synthetic_six_passages(hub_zr, shroud_zr, n_blades=6)

    shared = build_shared_uv_frame(
        passages,
        n_blades=6,
        hub_zr=hub_zr,
        shroud_zr=shroud_zr,
        coords="cyl",
        n_u=25,
        n_v=17,
    )
    res = parameterize_blade_passages(passages, shared, coords="cyl")
    assert len(res.passages) == 6
    assert res.u_grids_identical is True
    assert res.v_grids_identical is True
    assert res.max_passage_phase_mismatch_deg < 1e-3
    assert res.iso_curve_kink_count == 0
    assert res.summary()["n_passages"] == 6


# ---------------------------------------------------------------------------
# 3. 3B.3 — Curvature regularization & C1/G1 root-fillet tangency
# ---------------------------------------------------------------------------

def test_regularized_bspline_suppresses_washboard_and_enforces_root_g1():
    u = np.linspace(0.0, 1.0, 49)
    v = np.linspace(0.0, 1.0, 25)
    UU, VV = np.meshgrid(u, v, indexing="ij")

    # Smooth quadratic camber + linear span twist + high-frequency washboard ripple
    target_root_dv = 0.25
    y_clean = 0.40 * (UU ** 2) + target_root_dv * VV - 0.08 * (VV ** 2)
    ripple = 0.025 * np.sin(10.0 * math.pi * UU) * np.sin(math.pi * VV)
    y_washboard = y_clean + ripple

    # Unregularized high-knot fit overfits the washboard ripple
    unreg = fit_regularized_blade_bspline(
        UU,
        VV,
        y_washboard,
        degree_u=3,
        degree_v=3,
        n_ctrl_u=19,
        n_ctrl_v=9,
        lambda_u=0.0,
        lambda_v=0.0,
        lambda_uv=0.0,
        root_tangent_v=None,
    )
    # Regularized low-span fit with second-derivative fairing + C1/G1 root tangency
    reg = fit_regularized_blade_bspline(
        UU,
        VV,
        y_washboard,
        degree_u=3,
        degree_v=3,
        n_ctrl_u=7,
        n_ctrl_v=5,
        lambda_u=5e-4,
        lambda_v=2e-2,
        lambda_uv=2e-3,
        root_tangent_v=target_root_dv,
        g1_tol_deg=1.0,
    )

    assert reg.smoothing_applied is False
    assert unreg.curvature_sign_reversals > 0
    assert reg.curvature_sign_reversals == 0
    assert reg.rms_d2u < unreg.rms_d2u
    assert reg.root_g1_angle_deg <= reg.g1_tol_deg
    assert reg.root_g1_angle_deg < 1e-3

    # Verify accuracy against the true underlying clean blade surface
    pred_clean = reg.evaluate_grid(u, v)
    err_vs_clean = float(np.sqrt(np.mean((pred_clean - y_clean) ** 2)))
    assert err_vs_clean < 0.015


# ---------------------------------------------------------------------------
# 4. 3B.3b — _GridInterp2 NaN/Inf fill, clamping, and .npz round-trip
# ---------------------------------------------------------------------------

def test_grid_interp2_nan_inf_clamping_and_npz_roundtrip_into_param_fit(tmp_path):
    pc = np.linspace(0.0, 10.0, 15)
    vc = np.linspace(0.0, 5.0, 11)
    PP, VV = np.meshgrid(pc, vc, indexing="ij")
    G = 0.02 * (PP ** 2) + 0.15 * VV
    G_dirty = G.copy()
    G_dirty[4, 5] = np.nan
    G_dirty[10, 3] = np.inf
    cnt = np.ones_like(G, dtype=int)

    npz_path = _save_grid_capture(tmp_path, sg=1, pc=pc, vc=vc, G=G_dirty, cnt=cnt, errors=["test"], tag="3b")
    assert npz_path is not None and Path(npz_path).exists()

    interp = _GridInterp2.from_npz(npz_path)
    assert interp.nonfinite_filled == 2
    # Out-of-bounds (p, v) clamping matches boundary values deterministically
    assert interp.ev(-5.0, -2.0) == pytest.approx(interp.ev(0.0, 0.0))
    assert interp.ev(25.0, 12.0) == pytest.approx(interp.ev(10.0, 5.0))
    assert np.all(np.isfinite(interp.ev(PP, VV)))

    fit = fit_blade_from_grid_capture(
        npz_path,
        degree_u=3,
        degree_v=3,
        n_ctrl_u=7,
        n_ctrl_v=5,
        lambda_u=1e-4,
        lambda_v=1e-3,
        root_tangent_v=0.75,  # dG/dv_norm = 0.15 * (5.0 - 0.0) = 0.75
        g1_tol_deg=1.0,
    )
    assert fit.grid_interp_nonfinite_filled == 2
    assert fit.grid_bounds_clamped is True
    assert fit.smoothing_applied is False
    assert fit.root_g1_angle_deg <= 1.0
    assert fit.fit_rms < 0.05


# ---------------------------------------------------------------------------
# 5. 3B.4 — Raw-mesh zone-split verification & handoff_parametric routing
# ---------------------------------------------------------------------------

def test_zone_gate_spec_preserves_machined_accuracy_and_default_crease_denoise_off():
    assert Params().crease_denoise == "off"
    cls_rms, cls_p95 = class_limits("machined")
    spec = impeller_zone_gate_spec("machined")
    assert spec.flank_rms_max_mm == pytest.approx(cls_rms)
    assert spec.flank_p95_max_mm == pytest.approx(cls_p95)


def test_raw_mesh_zone_gate_rejects_non_off_crease_denoise():
    with pytest.raises(ValueError, match="crease_denoise"):
        evaluate_impeller_blade_zones(
            flank_deviations_mm=np.zeros(20),
            le_root_deviations_mm=np.zeros(20),
            crease_denoise="on",
        )


def test_raw_mesh_zone_gate_flank_pass_le_root_fail_routes_to_handoff_parametric():
    flank_ok = np.full(100, 0.008)      # passes machined flank (0.020 / 0.040)
    le_root_bad = np.full(60, 0.095)    # fails machined LE/root (0.035 / 0.070)

    ev = evaluate_impeller_blade_zones(
        flank_deviations_mm=flank_ok,
        le_root_deviations_mm=le_root_bad,
        accuracy="machined",
        crease_denoise="off",
        n_blades=6,
        hub_radius_range_mm=(0.5, 36.0),
        shroud_radius_range_mm=(14.0, 38.0),
    )
    assert ev["schema"] == IMPELLER_ZONE_GATE_SCHEMA_VERSION
    assert ev["deviation_reference"] == "raw_input_mesh"
    assert ev["crease_denoise"] == "off"
    assert ev["smoothing_applied"] is False
    assert ev["blade_flank"]["passed"] is True
    assert ev["le_root_fillet"]["passed"] is False
    assert ev["passed"] is False
    assert ev["failed_zones"] == ["le_root_fillet"]
    assert ev["recommended_action"] == "handoff_parametric"

    ho = ev["parametric_handoff"]
    assert ho["action"] == "handoff_parametric"
    assert ho["n_blades"] == 6
    assert ho["hub_radius_range_mm"] == [0.5, 36.0]
    assert ho["shroud_radius_range_mm"] == [14.0, 38.0]
    assert ho["flank_rms_mm"] == pytest.approx(0.008)
    assert ho["le_root_rms_mm"] == pytest.approx(0.095)
    assert ho["failed_zones"] == ["le_root_fillet"]
    assert "le_root_fillet" in ho["reason"]


def test_raw_mesh_zone_gate_direct_trimesh_evaluation_pass_and_fail():
    # Build a flat raw reference blade patch mesh in z = 0 plane
    raw_mesh = trimesh.Trimesh(
        vertices=np.array([
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ]),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        process=False,
    )
    u = np.linspace(0.0, 1.0, 20)
    v = np.linspace(0.0, 1.0, 20)
    UU, VV = np.meshgrid(u, v, indexing="ij")
    pts_pass = np.column_stack([10.0 * UU.ravel(), 10.0 * VV.ravel(), np.full(UU.size, 0.005)])

    ev_pass = evaluate_impeller_blade_zones(
        rebuilt_points_3d=pts_pass,
        rebuilt_u=UU.ravel(),
        rebuilt_v=VV.ravel(),
        raw_mesh=raw_mesh,
        accuracy="machined",
        crease_denoise="off",
        n_blades=6,
    )
    assert ev_pass["passed"] is True
    assert ev_pass["recommended_action"] == "accept_step"
    assert ev_pass["deviation_reference"] == "raw_input_mesh"

    # Perturb only the leading-edge / root-fillet zone by 0.12 mm off the raw mesh
    z_err = np.where((UU <= 0.12) | (VV <= 0.08), 0.12, 0.005)
    pts_fail = np.column_stack([10.0 * UU.ravel(), 10.0 * VV.ravel(), z_err.ravel()])
    ev_fail = evaluate_impeller_blade_zones(
        rebuilt_points_3d=pts_fail,
        rebuilt_u=UU.ravel(),
        rebuilt_v=VV.ravel(),
        raw_mesh=raw_mesh,
        accuracy="machined",
        crease_denoise="off",
        n_blades=6,
    )
    assert ev_fail["blade_flank"]["passed"] is True
    assert ev_fail["le_root_fillet"]["passed"] is False
    assert ev_fail["passed"] is False
    assert ev_fail["recommended_action"] == "handoff_parametric"
