"""The default (unbounded-selection) gate path must use chunked trimesh distances."""
import inspect
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import universal_auto_solid_gate as uag  # noqa: E402


def _mesh_and_points(n):
    mesh = trimesh.creation.box(extents=(20.0, 12.0, 8.0))
    rng = np.random.default_rng(7)
    points = rng.uniform(-12.0, 12.0, size=(n, 3))
    points[0] = [100.0, -80.0, 60.0]
    points[n // 2] = [-70.0, 90.0, -50.0]
    points[-1] = [10.0, 6.0, 4.0]
    return mesh, points


def test_unbounded_path_splits_queries_into_chunks(monkeypatch):
    chunk = inspect.signature(uag._chunked_trimesh_distance).parameters["chunk"].default
    mesh, points = _mesh_and_points(2 * chunk + 123)
    assert not uag._use_bounded_distance(points, mesh)
    original = trimesh.proximity.closest_point
    sizes = []

    def recording(m, p, *args, **kwargs):
        sizes.append(len(p))
        return original(m, p, *args, **kwargs)

    monkeypatch.setattr(trimesh.proximity, "closest_point", recording)
    d = uag._surface_distance(points, mesh)
    assert len(sizes) > 1
    assert all(0 < s <= chunk for s in sizes)
    assert sum(sizes) == len(points)
    assert d.shape == (len(points),)
    assert np.all(np.isfinite(d))


def test_unbounded_path_matches_direct_closest_point_bitwise():
    points_count = 4500  # more than one default 2000-point chunk, so chunk order matters
    mesh, points = _mesh_and_points(points_count)
    assert not uag._use_bounded_distance(points, mesh)
    _cp, direct, _tid = trimesh.proximity.closest_point(mesh, points)
    expected = np.abs(np.asarray(direct, float))
    actual = uag._surface_distance(points, mesh)
    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()
    assert actual[0] > 50.0 and actual[points_count // 2] > 50.0

    small = points[:20]
    _cp, direct_small, _tid = trimesh.proximity.closest_point(mesh, small)
    assert np.array_equal(uag._surface_distance(small, mesh), np.abs(np.asarray(direct_small, float)))


def test_unbounded_path_exception_falls_back_to_vertex_kdtree(monkeypatch):
    from scipy.spatial import cKDTree

    mesh, points = _mesh_and_points(100)

    def fail(*args, **kwargs):
        raise RuntimeError("proximity backend unavailable")

    monkeypatch.setattr(trimesh.proximity, "closest_point", fail)
    expected, _ = cKDTree(np.asarray(mesh.vertices, float)).query(points)
    assert np.array_equal(uag._surface_distance(points, mesh), np.asarray(expected, float))
