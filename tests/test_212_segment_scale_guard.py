"""Stage 1A: scale-safe segmentation guards, seed pre-filtering, and telemetry."""
import time

import numpy as np
import trimesh

from meshsolid.pipeline import Params
from meshsolid.segment import SegParams, segment


def _rounded_profile(w=40.0, h=24.0, r=6.0, n=24):
    pts = []
    corners = [
        (w / 2 - r, h / 2 - r, 0.0),
        (-w / 2 + r, h / 2 - r, 90.0),
        (-w / 2 + r, -h / 2 + r, 180.0),
        (w / 2 - r, -h / 2 + r, 270.0),
    ]
    for cx, cy, a0 in corners:
        for a in np.linspace(a0, a0 + 90.0, n, endpoint=False):
            pts.append((cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))))
    return np.asarray(pts, float)


def _extrude(prof, height):
    n = len(prof)
    bot = np.c_[prof, np.zeros(n)]
    top = np.c_[prof, np.full(n, height)]
    cb = np.array([[prof[:, 0].mean(), prof[:, 1].mean(), 0.0]])
    ct = np.array([[prof[:, 0].mean(), prof[:, 1].mean(), height]])
    verts = np.vstack([bot, top, cb, ct])
    ib, it = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        faces.append([ib, j, i])
        faces.append([it, n + i, n + j])
    mesh = trimesh.Trimesh(verts, np.asarray(faces), process=True)
    mesh.fix_normals()
    return mesh


def _wavy(n=90):
    x = np.linspace(-30.0, 30.0, n)
    y = np.linspace(-20.0, 20.0, n)
    X, Y = np.meshgrid(x, y)
    Z = 3.0 * np.sin(X / 4.0) * np.cos(Y / 5.0) + 1.5 * np.sin((X + Y) / 2.5) + 0.02 * X
    verts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = np.arange(n * n).reshape(n, n)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, :-1].ravel()
    d = idx[1:, 1:].ravel()
    faces = np.vstack([np.c_[a, b, d], np.c_[a, d, c]])
    return trimesh.Trimesh(verts, faces, process=False)


def _kinds(regions):
    out = {}
    for r in regions:
        k = None if r.primitive is None else r.primitive.kind
        out[k] = out.get(k, 0) + 1
    return out


def test_prismatic_and_cylindrical_meshes_keep_exact_primitives():
    box = trimesh.creation.box(extents=(20.0, 10.0, 5.0))
    regs, _lab, info = segment(box, SegParams(tol=0.05))
    assert _kinds(regs) == {"plane": 6}
    assert info["early_stop_reason"] is None
    assert info["primitive_area_frac"] >= 0.98

    cyl = trimesh.creation.cylinder(radius=8.0, height=20.0, sections=96)
    regs, _lab, info = segment(cyl, SegParams(tol=0.05))
    kinds = _kinds(regs)
    assert kinds.get("cylinder", 0) == 1
    assert kinds.get("plane", 0) == 2
    assert info["early_stop_reason"] is None
    assert info["primitive_area_frac"] >= 0.98

    # Rounded prism: side wall is one smooth component of planes and cylinders, so the
    # iterative seed loop runs and the normal-spread pre-filter can skip kinds.
    prism = _extrude(_rounded_profile(), 12.0)
    regs, _lab, info = segment(prism, SegParams(tol=0.05))
    kinds = _kinds(regs)
    assert kinds.get("plane", 0) >= 6
    assert kinds.get("cylinder", 0) == 4
    assert info["early_stop_reason"] is None
    assert info["primitive_area_frac"] >= 0.98
    assert info["seed_fits_skipped"] > 0


def test_freeform_wavy_mesh_stops_instead_of_carving_slivers():
    mesh = _wavy(90)
    assert 8000 <= len(mesh.faces) <= 16000
    params = SegParams(tol=0.05)
    t0 = time.perf_counter()
    regs, labels, info = segment(mesh, params)
    elapsed = time.perf_counter() - t0
    assert elapsed < 180.0, elapsed
    assert info["n_regions"] <= params.max_regions
    assert info["early_stop_reason"] in ("freeform_diminishing_returns", "max_regions")
    assert int((labels < 0).sum()) > 0
    assert info["unassigned_faces"] > 0
    # Baseline on this unfixed mesh carved 234 regions.
    assert info["n_regions"] < 234


def test_max_regions_cap_on_box():
    box = trimesh.creation.box(extents=(20.0, 10.0, 5.0))
    regs, labels, info = segment(box, SegParams(tol=0.05, max_regions=4))
    assert info["n_regions"] <= 4
    assert len(regs) <= 4
    assert info["early_stop_reason"] == "max_regions"
    assert int((labels < 0).sum()) > 0


def test_telemetry_keys_and_types():
    box = trimesh.creation.box(extents=(20.0, 10.0, 5.0))
    _regs, _lab, info = segment(box, SegParams(tol=0.05))
    for key in (
        "sharp_edges",
        "sharp_components",
        "small_regions_merged",
        "regions_simplified",
        "regions_absorbed",
        "unassigned_faces",
        "unassigned_area_frac",
        "budget_hit",
    ):
        assert key in info
    assert isinstance(info["segment_seconds"], float)
    assert info["segment_seconds"] >= 0.0
    assert isinstance(info["n_regions"], int)
    assert info["early_stop_reason"] is None or isinstance(info["early_stop_reason"], str)
    assert isinstance(info["seed_fits_skipped"], int)
    assert isinstance(info["primitive_area_frac"], float)
    assert 0.0 <= info["primitive_area_frac"] <= 1.0


def test_crease_denoise_default_stays_off():
    assert Params().crease_denoise == "off"
