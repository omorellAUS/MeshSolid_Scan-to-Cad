"""Self-contained regression tests for the 2.1.1 impeller surface slice:
1. Curvature-regularized blade side fitting (_regularize_blade_side_grid / blade_slab)
2. Guarded hub/nose-cone seam G1/fillet blend + strict rollback guard (_fillet_hub_nose_cone_seam)
3. Sharp outer-rim trailing-edge cylindrical trim parity (_outer_rim_te_trim_cylinder / _apply_outer_rim_te_trim)
4. End-to-end impeller.build() telemetry and Params().crease_denoise == "off"
"""
from __future__ import annotations

import numpy as np
import pytest

from meshsolid import impeller as I
from meshsolid.hybrid_export import _count_free_edges
from meshsolid.pipeline import Params
from meshsolid.solid_check import assess_shape


def _make_synthetic_spec(*, r_te: float = 40.0, r_shroud_te: float | None = None):
    """Self-contained 8-blade synthetic impeller Spec (no external scan files)."""
    from scipy.interpolate import RectBivariateSpline, UnivariateSpline

    if r_shroud_te is None:
        r_shroud_te = r_te
    F = I.Frame(
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )

    def lin(r0, z0, r1, z1):
        t0, t1 = r0 - z0, r1 - z1
        s0, s1 = r0 + z0, r1 + z1
        xs = [min(t0, t1) - 5.0, max(t0, t1) + 5.0]
        ys = [s0 + (s1 - s0) / (t1 - t0) * (x - t0) for x in xs]
        us = UnivariateSpline(xs, ys, k=1, s=0)
        return (lambda x, nu=0: us(x, nu)), min(t0, t1), max(t0, t1)

    fh, a, b = lin(10.0, 20.0, r_te, 2.0)
    fs, c, d = lin(14.0, 22.0, r_shroud_te, 10.0)
    sp = I.Spec(frame=F, N=8)
    sp.hub = I.MerCurve(I._Ext1(fh, a, b), a, b)
    sp.shroud = I.MerCurve(I._Ext1(fs, c, d), c, d)
    sp.hub_spline = I._Ext1(fh, a - 10.0, b + 10.0)
    sp.hub_t = (a, b)
    sp.z_le = 20.0
    sp.r_te = float(r_te)
    pp = np.linspace(0.0, 1.0, 8)
    vv = np.linspace(0.0, 1.0, 6)
    sp.camber = I._Ext2(RectBivariateSpline(pp, vv, np.zeros((8, 6)), kx=3, ky=3))
    sp.sides = {
        1: I._Ext2(RectBivariateSpline(pp, vv, np.full((8, 6), 0.05), kx=3, ky=3)),
        -1: I._Ext2(RectBivariateSpline(pp, vv, np.full((8, 6), -0.05), kx=3, ky=3)),
    }
    sp.floor = None
    sp.le_round = None
    return sp


def test_regularize_blade_side_grid_damps_washboard_ripples_and_preserves_thickness():
    """Synthetic washboard-rippled (61, 31, 3) blade grid: curvature regularization strictly
    reduces curvature sign reversals while keeping fit_rms_mm bounded and no smoothing pass."""
    nu, nv = 61, 31
    u = np.linspace(0.0, 1.0, nu)
    v = np.linspace(0.0, 1.0, nv)
    U, V = np.meshgrid(u, v, indexing="ij")

    # Smooth cambered impeller blade surface (mm)
    r_smooth = 12.0 + 28.0 * U
    z_smooth = 20.0 - 16.0 * U + 6.0 * V
    th_smooth = 0.25 * U**2 + 0.05 * V
    # Add high-frequency chordwise washboard ripple (~0.025 mm tangential amplitude, 7 waves)
    ripple_mm = 0.025 * np.sin(2.0 * np.pi * 7.0 * U) * (0.4 + 0.6 * np.sin(np.pi * V))
    th_rippled = th_smooth + ripple_mm / r_smooth

    G_rippled = np.stack(
        [r_smooth * np.cos(th_rippled), r_smooth * np.sin(th_rippled), z_smooth],
        axis=-1,
    )
    G_reg, diag = I._regularize_blade_side_grid(G_rippled, max_drift_mm=0.04)

    assert diag["regularized"] is True
    assert diag["smoothing_applied"] is False
    assert diag["curvature_sign_reversals_before"] > 0
    assert diag["curvature_sign_reversals_after"] < diag["curvature_sign_reversals_before"]
    assert diag["fit_rms_mm"] <= 0.04
    assert I._grid_folds(G_reg) == 0

    # Also verify blade_slab preserves thickness >= t_min when regularizing
    sp = _make_synthetic_spec()
    reg_info: dict = {}
    sol, grids = I.blade_slab(sp, regularize=True, reg_info=reg_info)
    assert reg_info["enabled"] is True
    assert reg_info["smoothing_applied"] is False
    dist = np.linalg.norm(grids[1] - grids[-1], axis=-1)
    assert float(np.min(dist)) >= reg_info["t_min_mm"] - 1e-6
    assert _count_free_edges(sol) == 0


def test_nose_cone_fillet_blend_and_rollback_guard(monkeypatch):
    """_fillet_hub_nose_cone_seam produces a valid closed solid (0 free edges) and rolls back
    cleanly on forced OCC fillet failure without breaking closure."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet

    sp = _make_synthetic_spec()
    base_shape, base_info = I.build(sp, 8.0, log=lambda *a: None, nose_fillet=False)
    assert base_info["valid_solid"] is True
    assert _count_free_edges(base_shape) == 0

    # 1. Normal path: either valid closed fillet applied or clean rollback, always valid closed solid
    res_shape, f_info = I._fillet_hub_nose_cone_seam(base_shape, sp.frame, sp, radius_mm=0.3, log=lambda *a: None)
    assert bool(BRepCheck_Analyzer(res_shape).IsValid()) is True
    assert _count_free_edges(res_shape) == 0
    assert assess_shape(res_shape)["valid_solid"] is True
    assert f_info["edges_selected"] > 0

    # 2. Forced OCC fillet failure: must roll back cleanly to intact closed solid
    def _boom(self):
        raise RuntimeError("simulated OCC fillet failure")

    monkeypatch.setattr(BRepFilletAPI_MakeFillet, "Build", _boom)
    rb_shape, rb_info = I._fillet_hub_nose_cone_seam(base_shape, sp.frame, sp, radius_mm=0.3, log=lambda *a: None)
    assert rb_info["applied"] is False
    assert "simulated OCC fillet failure" in rb_info["reason"]
    assert bool(BRepCheck_Analyzer(rb_shape).IsValid()) is True
    assert _count_free_edges(rb_shape) == 0
    assert assess_shape(rb_shape)["valid_solid"] is True


def test_outer_rim_te_trim_cuts_overhanging_tail_to_sharp_cylinder():
    """Synthetic blade extending past r_outer with an overhanging p > 1.0 tail is trimmed cleanly
    by _outer_rim_te_trim_cylinder into a sharp TE at r == r_outer with 0 free edges."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    r_outer = 40.0
    # Shroud extends past r_outer (43 mm) to simulate an overhanging/curved x2b1941 outer rim
    sp = _make_synthetic_spec(r_te=r_outer, r_shroud_te=43.0)
    slab, _ = I.blade_slab(sp, pr=(-0.05, 1.15), regularize=True)
    max_r_raw = I._shape_max_radius(slab, sp.frame)
    assert max_r_raw > r_outer + 1.0

    trimmed, te_info = I._apply_outer_rim_te_trim(slab, sp.frame, r_outer, -5.0, 35.0, log=lambda *a: None)
    assert te_info["sharp_te_applied"] is True
    assert te_info["method"] == "outer_rim_cylinder_common"
    assert te_info["max_r_after"] <= r_outer + 1e-3
    assert I._shape_max_radius(trimmed, sp.frame) <= r_outer + 1e-3
    assert bool(BRepCheck_Analyzer(trimmed).IsValid()) is True
    assert _count_free_edges(trimmed) == 0
    assert assess_shape(trimmed)["valid_solid"] is True


def test_end_to_end_impeller_build_populates_211_telemetry_and_keeps_crease_denoise_off():
    """End-to-end impeller.build() produces one valid closed solid with blade_regularization,
    nose_cone_fillet, and te_trim telemetry populated and Params().crease_denoise == 'off'."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    assert Params().crease_denoise == "off"

    sp = _make_synthetic_spec()
    shape, info = I.build(sp, 8.0, log=lambda *a: None)

    assert bool(BRepCheck_Analyzer(shape).IsValid()) is True
    assert _count_free_edges(shape) == 0
    assert info["valid_solid"] is True
    assert info["n_solids"] == 1
    assert isinstance(info.get("blade_regularization"), dict)
    assert info["blade_regularization"]["enabled"] is True
    assert info["blade_regularization"]["smoothing_applied"] is False
    assert isinstance(info.get("nose_cone_fillet"), dict)
    assert "applied" in info["nose_cone_fillet"]
    assert isinstance(info.get("te_trim"), dict)
    assert info["te_trim"]["r_outer"] == pytest.approx(40.0, abs=1e-3)


def test_blade_slab_sheet_round_applies_regularization_and_bounds_poles():
    """The final sheet_round blade surface path (le_rho + le_apply=True) must still apply
    curvature regularization (not skip it), keep smoothing_applied=False, preserve the LE
    round volume reduction, and keep B-spline pole counts well below the raw 79x33 grid."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from scipy.interpolate import RectBivariateSpline

    from scipy.interpolate import UnivariateSpline

    sp = _make_synthetic_spec()
    # Align shroud LE to the same eye plane z_le=20 as hub LE (as on real radial impellers)
    t0, t1 = 14.0 - 20.0, 40.0 - 10.0
    s0, s1 = 14.0 + 20.0, 40.0 + 10.0
    xs = [min(t0, t1) - 5.0, max(t0, t1) + 5.0]
    ys = [s0 + (s1 - s0) / (t1 - t0) * (x - t0) for x in xs]
    us = UnivariateSpline(xs, ys, k=1, s=0)
    sp.shroud = I.MerCurve(I._Ext1(lambda x, nu=0: us(x, nu), min(t0, t1), max(t0, t1)), min(t0, t1), max(t0, t1))

    pp = np.linspace(0.0, 1.0, 25)
    vv = np.linspace(0.0, 1.0, 15)
    PP, VV = np.meshgrid(pp, vv, indexing="ij")
    ripple = 0.0012 * np.sin(2.0 * np.pi * 6.0 * PP) * (0.4 + 0.6 * np.sin(np.pi * VV))
    sp.sides = {
        1: I._Ext2(RectBivariateSpline(pp, vv, 0.05 + ripple, kx=3, ky=3)),
        -1: I._Ext2(RectBivariateSpline(pp, vv, -0.05 + ripple, kx=3, ky=3)),
    }

    reg_sharp: dict = {}
    sol_sharp, _ = I.blade_slab(sp, le_rho=0.6, le_apply=False, surf_tol=6e-3, regularize=True, reg_info=reg_sharp)
    reg_round: dict = {}
    sol_round, grids_round = I.blade_slab(sp, le_rho=0.6, le_apply=True, surf_tol=6e-3, regularize=True, reg_info=reg_round)
    unreg_info: dict = {}
    _, _ = I.blade_slab(sp, le_rho=0.6, le_apply=True, surf_tol=6e-3, regularize=False, reg_info=unreg_info)

    assert reg_round["enabled"] is True
    assert reg_round["regularized"] is True
    assert reg_round["le_round_applied"] is True
    assert reg_round["smoothing_applied"] is False
    assert reg_round["curvature_sign_reversals_after"] < reg_round["curvature_sign_reversals_before"]
    assert BRepCheck_Analyzer(sol_round).IsValid()
    assert _count_free_edges(sol_round) == 0
    assert I.U_volume(sol_round) < I.U_volume(sol_sharp)

    pu, pv = reg_round["surface_poles"]["plus"]
    raw_u, raw_v = grids_round[1].shape[:2]
    assert pv <= 15
    assert pu * pv < 0.6 * raw_u * raw_v
    assert pu * pv < unreg_info["surface_poles"]["plus"][0] * unreg_info["surface_poles"]["plus"][1]

def test_simplify_boundary_curves_reduces_dense_bspline_edges_and_preserves_solid(tmp_path):
    """_simplify_boundary_curves reduces dense B-spline 3D/2D edge pole counts while keeping
    a valid closed solid with intact STEP read-back and negligible volume drift."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from meshsolid import occ_util as U

    sp = _make_synthetic_spec()
    shape, info = I.build(sp, 8.0, log=lambda *a: None, nose_fillet=False)
    assert info["valid_solid"] is True
    assert _count_free_edges(shape) == 0
    simp_info = info.get("boundary_curve_simplification")
    assert isinstance(simp_info, dict)
    if simp_info["c3_poles_before"] > 0 or simp_info["pc_poles_before"] > 0:
        assert simp_info["c3_poles_after"] <= simp_info["c3_poles_before"]
        assert simp_info["pc_poles_after"] <= simp_info["pc_poles_before"]

    # Also test direct call on a fresh shape with lower min_poles threshold so simplification triggers
    vol_before = U.volume(shape)
    out_sh, direct_info = I._simplify_boundary_curves(shape, tol=1e-3, min_poles=8, log=lambda *a: None)
    assert bool(BRepCheck_Analyzer(out_sh).IsValid()) is True
    assert _count_free_edges(out_sh) == 0
    assert assess_shape(out_sh)["valid_solid"] is True
    assert abs(U.volume(out_sh) - vol_before) / max(vol_before, 1e-9) < 1e-3

    # Verify STEP read-back stays valid and closed
    step_path = tmp_path / "simplified.step"
    U.write_step(out_sh, step_path)
    rb = U.read_step(step_path)
    assert assess_shape(rb)["valid_solid"] is True
    assert _count_free_edges(rb) == 0
