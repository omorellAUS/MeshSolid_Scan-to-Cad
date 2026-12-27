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


# ------------------------------------------------------------------ 2.1.2 drift cap + hub_revolve guard
def _rippled_blade_grid(amp_mm: float):
    """Smooth cambered blade side grid (61, 31, 3) with a chordwise washboard ripple of amp_mm."""
    nu, nv = 61, 31
    u = np.linspace(0.0, 1.0, nu)
    v = np.linspace(0.0, 1.0, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    r_smooth = 12.0 + 28.0 * U
    z_smooth = 20.0 - 16.0 * U + 6.0 * V
    th_smooth = 0.25 * U**2 + 0.05 * V
    ripple_mm = amp_mm * np.sin(2.0 * np.pi * 7.0 * U) * (0.4 + 0.6 * np.sin(np.pi * V))
    th = th_smooth + ripple_mm / r_smooth
    return np.stack([r_smooth * np.cos(th), r_smooth * np.sin(th), z_smooth], axis=-1)


def test_blade_regularization_small_drift_like_stage3_is_kept():
    """A rippled grid whose fit moves nodes by <= 0.15 mm (STAGE3 scale, budget 0.1196 mm) is still
    regularized: reversals drop and no smoothing pass is applied."""
    assert I._BLADE_REG_MAX_DRIFT_CAP_MM == 0.25
    G = _rippled_blade_grid(0.14)
    out, diag = I._regularize_blade_side_grid(G, max_drift_mm=0.119598)
    measured = float(np.max(np.linalg.norm(out - G, axis=-1)))
    assert diag["regularized"] is True, diag
    assert diag["reason"] == "ok"
    assert diag["smoothing_applied"] is False
    assert 0.0 < measured <= 0.15, measured
    assert diag["max_drift_mm"] == pytest.approx(measured, abs=1e-6)
    assert diag["curvature_sign_reversals_after"] < diag["curvature_sign_reversals_before"]
    assert not np.array_equal(out, G)


def test_blade_regularization_large_drift_like_x2b1941_rolls_back_to_raw_grid():
    """With the loose x2b1941 budget (1.266217 mm) a fit that moves a node by > 0.25 mm rolls back to
    the exact raw grid and reports the measured drift and the 0.25 mm ceiling."""
    G = _rippled_blade_grid(1.3)
    out, diag = I._regularize_blade_side_grid(G, max_drift_mm=1.266217)
    # the loose x2b1941 RMS budget alone would have accepted this fit
    assert diag["fit_rms_mm"] < 1.266217
    assert diag["regularized"] is False
    assert diag["smoothing_applied"] is False
    assert diag["reason"] == "max_drift_exceeded"
    assert diag["max_drift_mm"] > 0.25
    assert diag["max_drift_limit_mm"] == pytest.approx(0.25)
    assert np.array_equal(out, G)
    # the capped call-site budget (min(1.266217, 0.25)) rolls back the same way
    out2, diag2 = I._regularize_blade_side_grid(G, max_drift_mm=min(1.266217, I._BLADE_REG_MAX_DRIFT_CAP_MM))
    assert diag2["regularized"] is False and diag2["reason"] == "max_drift_exceeded"
    assert np.array_equal(out2, G)


def _hub_profile_with_degenerate_curve():
    """Closed meridional hub profile (r, z) with 7 edges and 2 curve edges, like STAGE1's floor profile;
    curve edge index 4 has collapsed to points within 1e-7 mm of each other."""
    hub = np.c_[np.linspace(20.0, 10.0, 300), np.linspace(2.0, 14.0, 300)]
    collapsed = np.repeat(np.array([[10.0, 18.0]]), 200, axis=0)
    collapsed[50] += 5e-8
    collapsed[120, 1] -= 3e-8
    return [
        ("line", (4.0, 0.0), (20.0, 0.0)),
        ("line", (20.0, 0.0), (20.0, 2.0)),
        ("curve", hub),
        ("line", (10.0, 14.0), (10.0, 18.0)),
        ("curve", collapsed),
        ("line", (10.0, 18.0), (4.0, 18.0)),
        ("line", (4.0, 18.0), (4.0, 0.0)),
    ]


def test_hub_revolve_skips_degenerate_curve_edge_and_builds_closed_solid():
    """STAGE1: a hub profile curve edge collapsed within 1e-7 mm is skipped (gap bridged) and the
    revolved hub is a valid closed solid instead of BSplineProfileError; direct _bspline_curve with
    < 2 distinct points still raises BSplineProfileError."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    sp = _make_synthetic_spec()
    prof = _hub_profile_with_degenerate_curve()
    assert len(prof) == 7 and sum(e[0] == "curve" for e in prof) == 2
    Q = np.array([sp.frame.world(r, 0.0, z) for r, z in prof[4][1]])
    assert len(I._dedupe_profile_points(Q)) < 2
    with pytest.raises(I.BSplineProfileError, match="fewer than 2 distinct points"):
        I._bspline_curve(Q)

    solid = I._revolve_profile(sp.frame, prof)
    assert solid is not None and not solid.IsNull()
    assert bool(BRepCheck_Analyzer(solid).IsValid()) is True
    assert _count_free_edges(solid) == 0
    assert assess_shape(solid)["valid_solid"] is True
    assert I._LAST_REVOLVE_PROFILE["skipped_degenerate_curve_edges"] == [4]

    # the same profile without the collapsed edge (lines already meet) gives the same solid volume
    ref = [e for i, e in enumerate(prof) if i != 4]
    ref_solid = I._revolve_profile(sp.frame, ref)
    assert I._LAST_REVOLVE_PROFILE["skipped_degenerate_curve_edges"] == []
    from meshsolid import occ_util as U
    assert U.volume(solid) == pytest.approx(U.volume(ref_solid), rel=1e-6)


def test_hub_revolve_bridges_gap_left_by_degenerate_curve_edge():
    """A collapsed curve edge sitting between two edges that do not meet is replaced by a straight
    bridge so the wire still closes."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    sp = _make_synthetic_spec()
    collapsed = np.repeat(np.array([[15.0, 12.0]]), 40, axis=0)
    prof = [
        ("line", (4.0, 0.0), (20.0, 0.0)),
        ("line", (20.0, 0.0), (20.0, 12.0)),
        ("curve", collapsed),
        ("line", (10.0, 12.0), (4.0, 12.0)),
        ("line", (4.0, 12.0), (4.0, 0.0)),
    ]
    solid = I._revolve_profile(sp.frame, prof)
    assert bool(BRepCheck_Analyzer(solid).IsValid()) is True
    assert _count_free_edges(solid) == 0
    assert I._LAST_REVOLVE_PROFILE["skipped_degenerate_curve_edges"] == [2]
    assert I._LAST_REVOLVE_PROFILE["bridge_segments"] == 1


def test_revolve_profile_two_point_curve_falls_back_to_line_when_bspline_fails(monkeypatch):
    """A curve edge with exactly 2 distinct points becomes a straight segment if the B-spline fails."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    sp = _make_synthetic_spec()
    real = I._edge_poly

    def fail_two_point(P3):
        if len(I._dedupe_profile_points(P3)) == 2:
            raise I.BSplineProfileError("BSpline curve construction failed: simulated 2-point failure")
        return real(P3)

    monkeypatch.setattr(I, "_edge_poly", fail_two_point)
    prof = [
        ("line", (4.0, 0.0), (20.0, 0.0)),
        ("line", (20.0, 0.0), (20.0, 12.0)),
        ("curve", np.array([[20.0, 12.0], [10.0, 12.0]])),
        ("line", (10.0, 12.0), (4.0, 12.0)),
        ("line", (4.0, 12.0), (4.0, 0.0)),
    ]
    solid = I._revolve_profile(sp.frame, prof)
    assert bool(BRepCheck_Analyzer(solid).IsValid()) is True
    assert _count_free_edges(solid) == 0
    assert I._LAST_REVOLVE_PROFILE["line_fallback_curve_edges"] == [2]
