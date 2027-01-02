"""Synthetic checks: Fusion triangles may already cover the quads and polygons it also reports."""
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fusion_addin" / "MeshSolid"))
sys.path.insert(0, str(ROOT / "tests"))
from mslib.mesh_io import triangles_from_polygon_mesh  # noqa: E402


# A hexagon in the z=0 plane, plus a second hexagon offset in z.
HEX = [(2, 0), (1, 1), (-1, 1), (-2, 0), (-1, -1), (1, -1)]
COORDS = [float(c) for z in (0, 5) for x, y in HEX for c in (x, y, z)]


def flat(items):
    return [i for item in items for i in item]


def duplicate_nodes(coords, items):
    """Give these faces their own node indices at the same coordinates, as per-normal Fusion nodes can."""
    out = list(coords)
    lookup = {}
    result = []
    for i in items:
        if i not in lookup:
            lookup[i] = len(out) // 3
            out.extend(coords[3 * i:3 * i + 3])
        result.append(lookup[i])
    return out, result


@pytest.mark.parametrize("base", [
    [(0, 1, 2), (0, 2, 3)],
    [(0, 1, 3), (1, 2, 3)],
])
@pytest.mark.parametrize("separate", [False, True])
def test_quad_export_skips_covered_quad_either_diagonal(base, separate):
    coords = list(COORDS)
    quad = [0, 1, 2, 3]
    if separate:
        coords, quad = duplicate_nodes(coords, quad)
    assert triangles_from_polygon_mesh(coords, flat(base), quad_idx=quad) == base


def test_quad_export_keeps_uncovered_quads():
    assert triangles_from_polygon_mesh(COORDS, [], quad_idx=[0, 1, 2, 3]) == [(0, 1, 2), (0, 2, 3)]
    other = [(6, 7, 8)]
    assert triangles_from_polygon_mesh(COORDS, flat(other), quad_idx=[0, 1, 2, 3]) == other + [(0, 1, 2), (0, 2, 3)]


def test_quad_export_keeps_partially_covered_quad():
    base = [(0, 1, 2)]
    assert triangles_from_polygon_mesh(COORDS, flat(base), quad_idx=[0, 1, 2, 3]) == base + [(0, 1, 2), (0, 2, 3)]


def test_quad_export_mixed():
    base = [(0, 1, 3), (1, 2, 3), (6, 7, 8), (6, 8, 9), (6, 9, 10)]
    quads = [0, 1, 2, 3, 2, 3, 4, 5]
    polys = [6, 7, 8, 9, 10, 0, 3, 4, 5, 1]
    # The third polygon below is a five-sided one that is not covered.
    result = triangles_from_polygon_mesh(
        COORDS, flat(base), quad_idx=quads,
        poly_idx=polys, poly_counts=[5, 5])
    assert result == base + [
        (2, 3, 4), (2, 4, 5),
        (0, 3, 4), (0, 4, 5), (0, 5, 1),
    ]


@pytest.mark.parametrize("base", [
    [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)],       # first fan
    [(0, 1, 5), (1, 4, 5), (1, 2, 4), (2, 3, 4)],       # other triangulation
])
@pytest.mark.parametrize("separate", [False, True])
def test_quad_export_skips_covered_ngon_any_triangulation(base, separate):
    neighbours = [(6, 7, 8), (0, 5, 6)]
    coords = list(COORDS)
    poly = [0, 1, 2, 3, 4, 5]
    if separate:
        coords, poly = duplicate_nodes(coords, poly)
    assert triangles_from_polygon_mesh(
        coords, flat(neighbours[:1] + base + neighbours[1:]),
        poly_idx=poly, poly_counts=[6]) == neighbours[:1] + base + neighbours[1:]


def test_quad_export_keeps_uncovered_and_partial_ngons():
    poly = [0, 1, 2, 3, 4, 5]
    fan = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
    assert triangles_from_polygon_mesh(COORDS, [], poly_idx=poly, poly_counts=[6]) == fan
    other = [(6, 7, 8)]
    assert triangles_from_polygon_mesh(COORDS, flat(other), poly_idx=poly, poly_counts=[6]) == other + fan
    partial = fan[:3]
    assert triangles_from_polygon_mesh(COORDS, flat(partial), poly_idx=poly, poly_counts=[6]) == partial + fan


def test_quad_export_all_triangles_unchanged():
    base = [(2, 0, 1), (0, 2, 3), (2, 0, 1)]
    assert triangles_from_polygon_mesh(COORDS, flat(base)) == base
    assert triangles_from_polygon_mesh(COORDS, flat(base), [], [], []) == base


def test_quad_export_mesh_body_reads_node_count_per_polygon(monkeypatch, tmp_path):
    import test_addin as helpers

    m, _Metro, _design, _msgs = helpers._load_strict(monkeypatch, tmp_path)
    coords = [
        0, 0, 0,  1, 0, 0,  1, 1, 0,  0, 1, 0,
        2, 0, 0,  3, 0, 0,  3, 1, 0,  2.5, 2, 0,  2, 1, 0,
        4, 0, 0,  5, 0, 0,  5, 1, 0,  4.5, 2, 0,  4, 1, 0,
    ]
    base = [(0, 1, 3), (1, 2, 3), (4, 5, 6), (4, 6, 8), (6, 7, 8)]
    pm = helpers._strict(
        "fusion.PolygonMesh",
        nodeCoordinatesAsDouble=coords,
        triangleNodeIndices=flat(base), triangleCount=len(base),
        quadNodeIndices=[0, 1, 2, 3], quadCount=1,
        polygonNodeIndices=[4, 5, 6, 7, 8, 9, 10, 11, 12, 13], polygonCount=2,
        nodeCountPerPolygon=[5, 5],
    )
    # No display mesh: falling back to it would fail the test.
    body = helpers._strict("fusion.MeshBody", name="synthetic", mesh=pm)
    out = tmp_path / "synthetic.stl"
    assert m._export_mesh_body(body, str(out)) == 8

    data = out.read_bytes()
    assert struct.unpack_from("<I", data, 80)[0] == 8
    triangles = []
    for i in range(8):
        values = struct.unpack_from("<12fH", data, 84 + 50 * i)
        triangles.append(tuple(tuple(values[3 + 3 * j:6 + 3 * j]) for j in range(3)))
    expected = base + [(9, 10, 11), (9, 11, 12), (9, 12, 13)]
    assert triangles == [
        tuple(tuple(float(c) * 10 for c in coords[3 * v:3 * v + 3]) for v in t)
        for t in expected
    ]
