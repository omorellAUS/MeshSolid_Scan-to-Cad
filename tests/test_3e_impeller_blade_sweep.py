"""Stage 3E PR 7 regression tests:
- Single swept/lofted closed OCC TopAbs_SOLID blade from Stage 3B RegularizedBladeBSpline
- Multi-passage 6-blade impeller fused into decoupled revolved hub solid
- Optional shroud-envelope common trim preserving closed TopAbs_SOLID & free_edges == 0
- Forced blade-boolean failure quarantine fallback (silent_drops == 0, parametric_handoff &
  stage3a_taxonomy preserved, STEP export round-trip)
- Guardrails: Params().crease_denoise == "off" and zero smoothing passes
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt

from meshsolid.impeller_blade_sweep import (
    BladeSweepSpec,
    build_blade_solid_from_fit,
    build_impeller_solid_from_param_fit,
    build_shroud_trim_solid,
    rotate_shape_about_axis,
)
from meshsolid.impeller_param_fit import (
    decouple_hub_shroud_and_nose_cone,
    fit_regularized_blade_bspline,
)
from meshsolid.pipeline import Params
from meshsolid.hybrid_export import _count_free_edges
from meshsolid.solid_check import assess_shape
from meshsolid import occ_util as U


def _synthetic_impeller_meridians() -> tuple[np.ndarray, np.ndarray]:
    """Smooth centrifugal impeller hub and shroud (z, r) meridians (eye at z=24, back at z=4)."""
    t = np.linspace(0.0, 1.0, 41)
    z_hub = 24.0 - 20.0 * t
    r_hub = 0.5 + 35.5 * (t ** 1.6)
    hub_zr = np.column_stack([z_hub, r_hub])

    z_shr = 24.0 - 14.0 * t
    r_shr = 14.0 + 24.0 * (t ** 1.35)
    shroud_zr = np.column_stack([z_shr, r_shr])
    return hub_zr, shroud_zr


def _synthetic_regularized_blade_fit():
    """Fit a smooth backswept Stage 3B RegularizedBladeBSpline theta(u, v)."""
    u = np.linspace(0.0, 1.0, 25)
    v = np.linspace(0.0, 1.0, 15)
    UU, VV = np.meshgrid(u, v, indexing="ij")
    th = 0.15 + 0.42 * (UU ** 1.35) - 0.10 * VV * UU
    return fit_regularized_blade_bspline(
        UU,
        VV,
        th,
        degree_u=3,
        degree_v=3,
        n_ctrl_u=7,
        n_ctrl_v=5,
        lambda_u=1e-4,
        lambda_v=1e-4,
        lambda_uv=1e-5,
    )


def test_single_swept_blade_solid_from_regularized_fit():
    hub_zr, shroud_zr = _synthetic_impeller_meridians()
    fit = _synthetic_regularized_blade_fit()
    assert fit.smoothing_applied is False

    spec = BladeSweepSpec(
        thickness_mm=2.2,
        hub_embed_mm=2.0,
        shroud_extend_mm=1.2,
        n_u_samples=15,
        n_v_samples=7,
    )
    blade = build_blade_solid_from_fit(
        fit,
        spec=spec,
        hub_meridian_zr=hub_zr,
        shroud_meridian_zr=shroud_zr,
        z_le=22.0,
        z_te=10.5,
    )
    assert BRepCheck_Analyzer(blade).IsValid()
    info = assess_shape(blade)
    assert info["n_solids"] == 1
    assert info["closed"] is True
    assert _count_free_edges(blade) == 0
    assert float(U.volume(blade)) > 0.0


def test_multi_passage_six_blade_impeller_solid_fuses_cleanly():
    hub_zr, shroud_zr = _synthetic_impeller_meridians()
    dec = decouple_hub_shroud_and_nose_cone(
        hub_zr,
        shroud_zr,
        nose_cone_r_max=5.0,
        root_fillet_v_min=0.08,
        build_occ_hub=True,
    )
    assert dec.occ_hub_shape is not None
    hub_vol = float(U.volume(dec.occ_hub_shape))

    fit = _synthetic_regularized_blade_fit()
    master_blade = build_blade_solid_from_fit(
        fit,
        spec=BladeSweepSpec(
            thickness_mm=2.0,
            hub_embed_mm=2.0,
            shroud_extend_mm=0.0,
            n_u_samples=15,
            n_v_samples=7,
        ),
        hub_meridian_zr=hub_zr,
        shroud_meridian_zr=shroud_zr,
        z_le=22.0,
        z_te=10.5,
    )

    res = build_impeller_solid_from_param_fit(
        dec.occ_hub_shape,
        master_blade,
        n_blades=6,
        decoupled_meridians=dec,
        trim_to_shroud=False,
    )
    assert res.valid_solid is True
    assert res.free_edges == 0
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.n_blades_requested == 6
    assert res.n_blades_fused == 6
    assert res.shroud_trimmed is False
    assert res.fallback_triggered is False
    assert res.smoothing_applied is False
    assert res.volume > hub_vol
    assert res.hybrid_export["silent_drops"] == 0
    assert res.hybrid_export["exported_solids_count"] == 1
    assert res.stage3a_taxonomy["failure_stage"] == "none"
    assert res.parametric_handoff["n_blades_fused"] == 6
    assert res.parametric_handoff["failed_blades"] == []


def test_shroud_trim_common_intersection_keeps_closed_solid():
    hub_zr, shroud_zr = _synthetic_impeller_meridians()
    dec = decouple_hub_shroud_and_nose_cone(
        hub_zr,
        shroud_zr,
        nose_cone_r_max=5.0,
        root_fillet_v_min=0.08,
        build_occ_hub=True,
    )
    fit = _synthetic_regularized_blade_fit()
    # Extend blade tips 2.5 mm past the shroud so shroud_trim actively trims volume
    master_blade = build_blade_solid_from_fit(
        fit,
        spec=BladeSweepSpec(
            thickness_mm=2.0,
            hub_embed_mm=2.0,
            shroud_extend_mm=2.5,
            n_u_samples=15,
            n_v_samples=7,
        ),
        hub_meridian_zr=hub_zr,
        shroud_meridian_zr=shroud_zr,
        z_le=22.0,
        z_te=10.5,
    )

    untrimmed = build_impeller_solid_from_param_fit(
        dec.occ_hub_shape,
        master_blade,
        n_blades=4,
        decoupled_meridians=dec,
        trim_to_shroud=False,
    )
    trimmed = build_impeller_solid_from_param_fit(
        dec.occ_hub_shape,
        master_blade,
        n_blades=4,
        decoupled_meridians=dec,
        trim_to_shroud=True,
    )
    assert untrimmed.valid_solid is True
    assert trimmed.valid_solid is True
    assert trimmed.free_edges == 0
    assert BRepCheck_Analyzer(trimmed.shape).IsValid()
    assert trimmed.n_blades_fused == 4
    assert trimmed.shroud_trimmed is True
    assert trimmed.fallback_triggered is False
    assert trimmed.volume < untrimmed.volume
    assert trimmed.hybrid_export["silent_drops"] == 0


def test_forced_blade_boolean_failure_quarantines_only_failed_blade(tmp_path: Path):
    hub_zr, shroud_zr = _synthetic_impeller_meridians()
    dec = decouple_hub_shroud_and_nose_cone(
        hub_zr,
        shroud_zr,
        nose_cone_r_max=5.0,
        root_fillet_v_min=0.08,
        build_occ_hub=True,
    )
    fit = _synthetic_regularized_blade_fit()
    master_blade = build_blade_solid_from_fit(
        fit,
        spec=BladeSweepSpec(
            thickness_mm=2.0,
            hub_embed_mm=2.0,
            shroud_extend_mm=0.0,
            n_u_samples=15,
            n_v_samples=7,
        ),
        hub_meridian_zr=hub_zr,
        shroud_meridian_zr=shroud_zr,
        z_le=22.0,
        z_te=10.5,
    )

    # Passage 0 and 2 are valid overlapping blades; passage 1 is a disjoint floating solid
    # that forces BRepAlgoAPI_Fuse to produce 2 disconnected solids -> rollback & quarantine.
    sector = 2.0 * math.pi / 3.0
    blade_0 = master_blade
    bad_blade_1 = BRepPrimAPI_MakeBox(gp_Pnt(120.0, 120.0, 120.0), 8.0, 8.0, 8.0).Shape()
    blade_2 = rotate_shape_about_axis(master_blade, 2.0 * sector)

    out_stem = tmp_path / "impeller_quarantine"
    res = build_impeller_solid_from_param_fit(
        dec.occ_hub_shape,
        [blade_0, bad_blade_1, blade_2],
        n_blades=3,
        decoupled_meridians=dec,
        out_stem=out_stem,
        parametric_handoff={"source_case": "STAGE3", "blade_count": 3},
    )

    assert res.valid_solid is True
    assert res.free_edges == 0
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.n_blades_requested == 3
    assert res.n_blades_fused == 2
    assert res.fallback_triggered is True
    assert len(res.quarantined_blades) == 1
    assert res.quarantined_blades[0]["name"] == "blade_02"

    # Zero silent drops and exact face accounting
    hyb = res.hybrid_export
    assert hyb["silent_drops"] == 0
    assert hyb["exported_solids_count"] == 1
    assert hyb["quarantined_shells_count"] >= 1
    assert hyb["input_faces"] == hyb["exported_faces"] + hyb["quarantined_faces"]

    # parametric_handoff and stage3a_taxonomy preserved
    assert res.stage3a_taxonomy["failure_stage"] == "boolean_cut"
    assert res.parametric_handoff["source_case"] == "STAGE3"
    assert res.parametric_handoff["failed_blades"] == ["blade_02"]
    assert "blade_02" in res.parametric_handoff["quarantined_feature_handoffs"]
    assert res.parametric_handoff["hub_radius_range_mm"] is not None
    assert res.parametric_handoff["shroud_radius_range_mm"] is not None

    # STEP export round-trip check
    solid_step = Path(hyb["artifacts"]["hybrid_solids_step"])
    quarantine_step = Path(hyb["artifacts"]["quarantined_shells_step"])
    assert solid_step.is_file() and solid_step.stat().st_size > 0
    assert quarantine_step.is_file() and quarantine_step.stat().st_size > 0
    reloaded = U.read_step(str(solid_step))
    assert BRepCheck_Analyzer(reloaded).IsValid()
    assert assess_shape(reloaded)["n_solids"] == 1

    # JSON-serializable summary
    payload = res.to_dict()
    assert payload["smoothing_applied"] is False
    assert payload["n_blades_fused"] == 2


def test_guardrail_crease_denoise_off_and_no_smoothing():
    assert Params().crease_denoise == "off"
