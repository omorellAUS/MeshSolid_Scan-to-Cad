"""2.0.9 PR 2: bspline / cell pre-check routing guardrails and no_piece_diag metrics."""
from types import SimpleNamespace

import numpy as np
import pytest

from meshsolid import build_local as L
from meshsolid import pipeline as P


def _prim(kind):
    return SimpleNamespace(kind=kind, params={})


def _region(rid, kind, area):
    return SimpleNamespace(id=rid, primitive=_prim(kind), area=area)


def _face(dx, dy):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln
    return BRepBuilderAPI_MakeFace(gp_Pln(), 0.0, float(dx), 0.0, float(dy)).Face()


def test_cell_precheck_skips_bspline_saddle():
    regions = [
        _region(3, "bspline", 1224.7),
        _region(7, "bspline", 37.7),
        _region(17, "torus", 16.9),
        _region(1, "plane", 100.0),
    ]
    prims = [r.primitive for r in regions]
    pre = P.cell_precheck(regions, prims, cell_fallback_max=30)
    assert pre["skip"] is True
    assert pre["decision"] == "skip_cell_decomposition"
    assert pre["bspline_regions"] == [3, 7]
    assert any("bspline" in r for r in pre["reasons"])


def test_cell_precheck_allows_simple_analytic_part():
    regions = [_region(i, "plane", 10.0) for i in range(6)]
    pre = P.cell_precheck(regions, [r.primitive for r in regions], cell_fallback_max=30)
    assert pre["skip"] is False
    assert pre["decision"] == "run_cell_decomposition"
    assert pre["reasons"] == []


def test_cell_precheck_skips_high_complexity_without_bspline():
    # freeform=False bracket_cell_nf style: many blends, no stored bspline, many surfaces.
    regions = [_region(i, "plane", 8.0) for i in range(16)]
    regions += [_region(20 + i, "torus", 4.0) for i in range(5)]
    regions += [_region(40 + i, "cone", 3.0) for i in range(4)]
    prims = [object() for _ in range(31)]
    pre = P.cell_precheck(regions, prims, cell_fallback_max=30)
    assert pre["skip"] is True
    assert pre["bspline_regions"] == []
    joined = " ".join(pre["reasons"])
    assert "240 s" in joined


def test_cell_precheck_skips_multiblend_when_surface_count_is_moderate():
    regions = [_region(i, "plane", 8.0) for i in range(20)]
    regions += [_region(30 + i, "torus", 4.0) for i in range(4)]
    prims = [r.primitive for r in regions]
    assert len(prims) <= 30
    pre = P.cell_precheck(regions, prims, cell_fallback_max=30)
    assert pre["skip"] is True
    assert any("multi-blend" in r for r in pre["reasons"])


def test_bspline_routing_guards_large_high_contact_saddle():
    regions = [
        _region(3, "bspline", 1224.7),
        _region(9, "torus", 20.0),
        _region(10, "torus", 20.0),
        _region(0, "cone", 70.0),
        _region(1, "plane", 200.0),
    ]
    nb = {3: {9, 10, 0}, 9: {3}, 10: {3}, 0: {3}, 1: set()}
    rid_index = {r.id: r for r in regions}
    out = L._bspline_routing_diag(regions, nb, rid_index, tangent_contacts=24)
    assert len(out) == 1
    row = out[0]
    assert row["region"] == 3
    assert row["guarded"] is True
    assert row["neighbour_blends"] >= 2
    assert row["tangent_contacts"] == 24
    assert "saddle" in row["reason"]


def test_bspline_routing_does_not_guard_small_isolated_bspline():
    regions = [
        _region(7, "bspline", 5.0),
        _region(1, "plane", 400.0),
    ]
    nb = {7: {1}, 1: {7}}
    rid_index = {r.id: r for r in regions}
    out = L._bspline_routing_diag(regions, nb, rid_index, tangent_contacts=1)
    assert out[0]["guarded"] is False


def test_no_piece_diag_near_threshold_fillet_keeps_legacy_tuple():
    face = _face(8.0, 4.0)
    W = np.ones(4)
    dist = np.full(4, 0.03)
    on_region = np.array([True, True, False, False])
    near = np.ones(4, dtype=bool)
    metric = L._piece_metric(face, W, dist, on_region, near, frac=0.487, keep_frac=0.5)
    assert metric["drop_reason"] == "below_keep_fraction"
    assert metric["area_frac"] == 0.487
    assert metric["median_dist"] == pytest.approx(0.03)
    assert metric["is_sliver"] is False
    assert "perimeter" in metric and "isoperimetric" in metric and "aspect_ratio" in metric

    region = _region(17, "torus", 16.94)
    other = L._piece_metric(face, W, dist, on_region, near, frac=0.072, keep_frac=0.5)
    entry = L._no_piece_diag_entry(region, 2, [metric, other], 0.5)
    assert entry["kind"] == "torus"
    assert entry["area"] == 16.94
    assert entry["n_tools"] == 2
    legacy = entry["pieces(area,frac,median_dist)"]
    assert legacy[0][1] == 0.487
    assert len(legacy[0]) == 3
    reasons = {p["drop_reason"] for p in entry["pieces"]}
    assert "below_keep_fraction" in reasons
    assert all("area_frac" in p and "drop_reason" in p for p in entry["pieces"])


def test_no_piece_diag_marks_degenerate_sliver_separately():
    sliver = _face(20.0, 0.05)
    metric = L._dropped_piece_metric(sliver, None, None, "degenerate")
    assert metric["drop_reason"] == "degenerate"
    assert metric["is_sliver"] is True
    region = _region(18, "torus", 16.77)
    entry = L._no_piece_diag_entry(region, 2, [metric], 0.5)
    # Degenerate remnants were not part of the legacy tuple list.
    assert entry["pieces(area,frac,median_dist)"] == []
    assert entry["pieces"][0]["drop_reason"] == "degenerate"
    assert entry["pieces"][0]["is_sliver"] is True


def test_no_piece_diag_distance_exceeded():
    face = _face(6.0, 6.0)
    W = np.ones(4)
    dist = np.full(4, 5.0)
    on_region = np.ones(4, dtype=bool)
    near = np.zeros(4, dtype=bool)
    metric = L._piece_metric(face, W, dist, on_region, near, frac=0.0, keep_frac=0.5)
    assert metric["drop_reason"] == "distance_exceeded"


def test_explicit_cell_box_still_reaches_cell_builder(tmp_path, monkeypatch):
    import trimesh
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=[20, 10, 5]).export(stl)
    called = {"n": 0}

    def _boom(*_a, **_k):
        called["n"] += 1
        raise ValueError("cell-called")

    monkeypatch.setattr(P, "build_solid", _boom)
    rep, shape, *_ = P.run(stl, tmp_path / "box.step", tmp_path / "box.json", P.Params(builder="cell"))
    assert called["n"] == 1
    attempts = rep["stages"]["build"]["attempts"]
    assert any(a.get("method") == "cell_decomposition" and not a.get("skipped") for a in attempts)
