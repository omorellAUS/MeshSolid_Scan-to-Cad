"""Stage 2B: scatter-based trim tolerance, tight sew and quarantined < 2% planar-triangle fallback."""
import math

import numpy as np
import pytest
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.gp import gp_Pnt

from meshsolid.pipeline import Params
from meshsolid.sew_fallback import (
    FORBIDDEN_FALLBACK_ZONES,
    build_triangle_fallback_faces,
    compute_trim_tolerance,
    sew_with_fallback,
)
from meshsolid.solid_check import _shape_volume

L = 10.0


def _poly_face(pts):
    poly = BRepBuilderAPI_MakePolygon()
    for p in pts:
        poly.Add(gp_Pnt(*p))
    poly.Close()
    return BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()


def _chamfered_cube(c):
    """10 mm cube with corner (L, L, L) cut by a chamfer of leg c.

    Returns (primary planar faces, chamfer triangle vertices, total surface area)."""
    a, b, d = (L - c, L, L), (L, L - c, L), (L, L, L - c)
    faces = [
        _poly_face([(0, 0, 0), (0, L, 0), (L, L, 0), (L, 0, 0)]),          # z = 0
        _poly_face([(0, 0, 0), (L, 0, 0), (L, 0, L), (0, 0, L)]),          # y = 0
        _poly_face([(0, 0, 0), (0, 0, L), (0, L, L), (0, L, 0)]),          # x = 0
        _poly_face([(0, 0, L), (L, 0, L), b, a, (0, L, L)]),               # z = L (cut)
        _poly_face([(L, 0, 0), (L, L, 0), d, b, (L, 0, L)]),               # x = L (cut)
        _poly_face([(0, L, 0), (0, L, L), a, d, (L, L, 0)]),               # y = L (cut)
    ]
    tri = np.array([a, b, d], dtype=float)
    tri_area = math.sqrt(3.0) / 4.0 * (math.sqrt(2.0) * c) ** 2
    total = 6 * L * L - 3 * 0.5 * c * c + tri_area
    return faces, tri, total


def test_trim_tolerance_clamps_and_scales():
    assert compute_trim_tolerance([0.001, 0.002, 0.003]) == pytest.approx(0.05)
    assert compute_trim_tolerance([0.02, 0.04, 0.06]) == pytest.approx(0.12)
    assert compute_trim_tolerance([0.3, 0.4, 0.5]) == pytest.approx(0.5)
    assert compute_trim_tolerance([]) == pytest.approx(0.05)
    assert compute_trim_tolerance(None) == pytest.approx(0.05)
    assert compute_trim_tolerance([float("nan"), 0.0, -1.0, float("inf")]) == pytest.approx(0.05)
    assert isinstance(compute_trim_tolerance([0.04]), float)


def test_small_fillet_fallback_sews_to_valid_solid():
    faces, tri, total = _chamfered_cube(1.0)
    tri_faces, rep = build_triangle_fallback_faces(tri, [[0, 1, 2]], total, zone_by_face=["fillet"])
    assert rep["gate_ok"] is True
    assert rep["gate_reason"] is None
    assert len(tri_faces) == 1
    assert rep["kept_as_triangles_area_frac"] < 0.02
    assert rep["kept_as_triangles_by_zone"]["fillet"]["count"] > 0
    assert rep["degenerate_skipped"] == 0
    tol = compute_trim_tolerance([0.01, 0.015, 0.02])
    solid, tel = sew_with_fallback(faces, tri_faces, sew_tol_mm=tol, fallback_report=rep)
    assert solid is not None
    assert tel["gate_ok"] is True
    assert tel["valid_solid"] is True
    assert tel["free_edges"] == 0
    assert tel["solid_check"]["n_solids"] == 1
    assert tel["kept_as_triangles_count"] == 1
    assert tel["n_primary_faces"] == 6
    expected = L ** 3 - 1.0 / 6.0
    assert _shape_volume(solid) == pytest.approx(expected, rel=1e-9)


def test_degenerate_triangles_are_skipped():
    faces, tri, total = _chamfered_cube(1.0)
    verts = np.vstack([tri, tri[0]])
    _tf, rep = build_triangle_fallback_faces(verts, [[0, 1, 2], [0, 3, 1]], total, zone_by_face=["fillet", "fillet"])
    assert rep["degenerate_skipped"] == 1
    assert rep["kept_as_triangles_count"] == 1
    assert rep["gate_ok"] is True


def test_fallback_area_at_or_over_2pct_fails_gate():
    faces, tri, total = _chamfered_cube(4.0)
    tri_faces, rep = build_triangle_fallback_faces(tri, [[0, 1, 2]], total, zone_by_face=["fillet"])
    assert rep["kept_as_triangles_area_frac"] >= 0.02
    assert rep["gate_ok"] is False
    assert tri_faces == []
    assert rep["gate_reason"].startswith("fallback_area_exceeds_cap")
    assert "2%" in rep["gate_reason"]
    solid, tel = sew_with_fallback(faces, tri_faces, fallback_report=rep)
    assert solid is None
    assert tel["gate_ok"] is False
    assert tel["valid_solid"] is False
    assert "2%" in tel["gate_reason"]


@pytest.mark.parametrize("zone", ["datum", "bore", "primary_datum", "Primary_Bore", "bore_3"])
def test_fallback_on_datum_or_bore_fails_gate(zone):
    faces, tri, total = _chamfered_cube(1.0)
    tri_faces, rep = build_triangle_fallback_faces(tri, [[0, 1, 2]], total, zone_by_face=[zone])
    assert rep["kept_as_triangles_area_frac"] < 0.02
    assert rep["gate_ok"] is False
    assert tri_faces == []
    assert rep["gate_reason"].startswith("fallback_on_primary_datum_or_bore")
    solid, tel = sew_with_fallback(faces, tri_faces, fallback_report=rep)
    assert solid is None
    assert tel["gate_ok"] is False
    assert tel["valid_solid"] is False


def test_forbidden_zone_set():
    assert FORBIDDEN_FALLBACK_ZONES == frozenset({"datum", "bore", "primary_datum", "primary_bore"})


def test_missing_patch_without_fallback_is_not_a_solid():
    faces, _tri, _total = _chamfered_cube(1.0)
    solid, tel = sew_with_fallback(faces, (), sew_tol_mm=0.05)
    assert solid is None
    assert tel["valid_solid"] is False
    assert tel["free_edges"] > 0


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
