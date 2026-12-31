"""Bounded closest-point queries for the support gate and the universal auto-solid gate (memory fix).

libigl vs trimesh equivalence rule: p95 and max agree within tolerance, the RMS shift is negligible
(<= 0.05 % relative), any outliers above 1 um are confined to a tiny shared-edge-tie fraction with no
systematic bias, and the max diff is <= 25 um on shared-edge ties."""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from meshsolid import support_gate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import universal_auto_solid_gate as uag  # noqa: E402

EDGE_TIE_MAX_DIFF_MM = 0.025


def _mesh_and_points():
    m = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    rng = np.random.default_rng(3)
    P, _ = trimesh.sample.sample_surface(m, 3000, seed=3)
    P = np.asarray(P, float) + rng.normal(scale=0.05, size=(len(P), 3))
    # points exactly on shared edges / vertices (tie cases)
    e = m.vertices[m.edges_unique]
    P = np.vstack([P, e[:200].mean(axis=1), m.vertices[:50]])
    return m, P


def test_libigl_matches_trimesh_under_edge_tie_rule():
    pytest.importorskip("igl")
    m, P = _mesh_and_points()
    _cp_t, d_t, _ = trimesh.proximity.closest_point(m, P)
    d_t = np.abs(np.asarray(d_t, float))
    _cp, d_l, _tri = support_gate.closest_point_bounded(m, P)
    diff = np.abs(d_l - d_t)
    assert np.percentile(d_l, 95) == pytest.approx(np.percentile(d_t, 95), abs=1e-6)
    assert d_l.max() == pytest.approx(d_t.max(), abs=1e-6)
    rms_l = np.sqrt(np.mean(d_l ** 2))
    rms_t = np.sqrt(np.mean(d_t ** 2))
    assert abs(rms_l - rms_t) <= 0.0005 * rms_t
    out = diff > 1e-3
    assert out.mean() < 0.01  # tiny edge-tie fraction
    assert diff.max() <= EDGE_TIE_MAX_DIFF_MM
    # no systematic bias: outliers are not predominantly longer than trimesh
    assert np.count_nonzero(d_l[out] > d_t[out] + 1e-9) <= np.count_nonzero(out) / 2


def test_support_gate_fallback_when_igl_missing(monkeypatch):
    m, P = _mesh_and_points()
    monkeypatch.setitem(sys.modules, "igl", None)  # "import igl" raises ImportError
    calls = {"chunked": 0}
    orig = support_gate._closest_point_chunked_trimesh

    def spy(mesh, pts, *a, **k):
        calls["chunked"] += 1
        return orig(mesh, pts, *a, **k)

    monkeypatch.setattr(support_gate, "_closest_point_chunked_trimesh", spy)
    cp, d, tri = support_gate.closest_point_bounded(m, P)
    assert calls["chunked"] == 1
    _cp_t, d_t, _ = trimesh.proximity.closest_point(m, P)
    assert np.allclose(d, np.abs(d_t), atol=1e-9)
    assert cp.shape == (len(P), 3) and len(tri) == len(P)


def test_support_gate_fallback_when_igl_output_insane(monkeypatch):
    igl = pytest.importorskip("igl")
    m, P = _mesh_and_points()

    def bad(P_, V, F):
        n = len(P_)
        return np.full(n, np.nan), np.zeros(n, np.int64), np.zeros((n, 3))

    monkeypatch.setattr(igl, "point_mesh_squared_distance", bad)
    calls = {"chunked": 0}
    orig = support_gate._closest_point_chunked_trimesh

    def spy(mesh, pts, *a, **k):
        calls["chunked"] += 1
        return orig(mesh, pts, *a, **k)

    monkeypatch.setattr(support_gate, "_closest_point_chunked_trimesh", spy)
    _cp, d, _tri = support_gate.closest_point_bounded(m, P)
    assert calls["chunked"] == 1
    assert np.all(np.isfinite(d))


def test_gate_bounded_path_selection():
    small = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    P = np.asarray(small.vertices, float) * 1.001
    assert not uag._use_bounded_distance(P, small)

    class _Faces:  # face-count stand-in: selection only reads len(mesh.faces)
        def __init__(self, mesh, nf):
            self.vertices = mesh.vertices
            self.faces = np.zeros((nf, 3), np.int64)
            self._m = mesh

    big = _Faces(small, 6_000_000)
    assert uag._use_bounded_distance(np.zeros((1000, 3)), big)
    dense = _Faces(small, 300_000)
    near = np.asarray(small.vertices, float) * 1.001
    assert not uag._use_bounded_distance(near[:100], dense)
    far = np.vstack([near[:100], [[40.0, 0.0, 0.0]]])
    assert uag._use_bounded_distance(far, dense)


def test_gate_surface_distance_uses_libigl_for_large_case(monkeypatch):
    pytest.importorskip("igl")
    m = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    P = np.asarray(m.vertices, float) * 1.01
    monkeypatch.setattr(uag, "_use_bounded_distance", lambda pts, mesh: True)

    def no_trimesh(*a, **k):
        raise AssertionError("trimesh closest_point must not run on the bounded path")

    monkeypatch.setattr(trimesh.proximity, "closest_point", no_trimesh)
    d = uag._surface_distance(P, m)
    assert len(d) == len(P)
    assert np.allclose(d, 0.1, atol=0.05)


def test_gate_surface_distance_small_case_stays_trimesh(monkeypatch):
    m = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    P = np.asarray(m.vertices, float) * 1.01
    calls = {"igl": 0}
    orig = uag._libigl_distance

    def spy(pts, mesh):
        calls["igl"] += 1
        return orig(pts, mesh)

    monkeypatch.setattr(uag, "_libigl_distance", spy)
    d = uag._surface_distance(P, m)
    assert calls["igl"] == 0
    _cp, d_t, _ = trimesh.proximity.closest_point(m, P)
    assert np.array_equal(d, np.abs(d_t))
