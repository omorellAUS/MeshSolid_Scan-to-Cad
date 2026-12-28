"""Stage 1B: 0.5 deg cardinal axis lock and RMS-guarded 1 mm origin/grid snap."""
import numpy as np
import trimesh

from meshsolid import fit as F
from meshsolid.pipeline import Params
from meshsolid.segment import MeshGraph, Region
from meshsolid.snap import snap


def _rot_x(deg):
    a = np.radians(deg)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, np.cos(a), -np.sin(a)],
                     [0.0, np.sin(a), np.cos(a)]])


def _plane_mesh(tilt_deg=0.0, z0=0.0, n=21, size=20.0):
    x = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(x, x)
    V = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)] @ _rot_x(tilt_deg).T
    V[:, 2] += z0
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.vstack([np.c_[a, b, d], np.c_[a, d, c]])
    m = trimesh.Trimesh(V, faces, process=False)
    m.fix_normals()
    return m


def _cyl_mesh(tilt_deg=0.0, cx=0.0, cy=0.0, radius=5.0, height=20.0, nth=72, nz=21):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    z = np.linspace(0, height, nz)
    T, Z = np.meshgrid(th, z)
    V = np.c_[cx + radius * np.cos(T.ravel()), cy + radius * np.sin(T.ravel()), Z.ravel()]
    V = V @ _rot_x(tilt_deg).T
    idx = np.arange(nth * nz).reshape(nz, nth)
    a = idx[:-1, :].ravel()
    b = idx[:-1, :].ravel() * 0 + idx[:-1, :].ravel()
    b = np.roll(idx, -1, axis=1)[:-1, :].ravel()
    c = idx[1:, :].ravel()
    d = np.roll(idx, -1, axis=1)[1:, :].ravel()
    faces = np.vstack([np.c_[a, b, d], np.c_[a, d, c]])
    m = trimesh.Trimesh(V, faces, process=False)
    m.fix_normals()
    return m


def _region(mesh, kind):
    g = MeshGraph(mesh)
    faces = np.arange(len(mesh.faces))
    P = mesh.vertices
    N = mesh.vertex_normals
    if kind == "plane":
        prim = F.fit_plane(P, N)
    elif kind == "cylinder":
        prim = F.fit_cylinder(P, N)
    else:
        raise ValueError(kind)
    r = Region(id=0, faces=faces, primitive=prim, area=float(mesh.area))
    return g, [r]


def _is_cardinal_z(v):
    v = np.asarray(v, float)
    return min(np.linalg.norm(v - [0, 0, 1.0]), np.linalg.norm(v + [0, 0, 1.0])) <= 1e-12


def test_plane_tilted_0p3_locks_to_world_z():
    g, regs = _region(_plane_mesh(0.3, size=5.0), "plane")
    assert not _is_cardinal_z(regs[0].primitive.params["normal"])
    info = snap(g, regs, tol=0.1)
    assert info["auto_constrain"]["axes_locked"] >= 1
    assert _is_cardinal_z(regs[0].primitive.params["normal"])
    assert any(l["op"] == "world_axis_lock" for l in info["log"])


def test_cylinder_tilted_0p3_locks_to_world_z():
    g, regs = _region(_cyl_mesh(0.3, height=8.0), "cylinder")
    info = snap(g, regs, tol=0.1)
    assert info["auto_constrain"]["axes_locked"] >= 1
    assert _is_cardinal_z(regs[0].primitive.params["axis"])


def test_large_noiseless_plane_0p3_rejected_by_tight_guard():
    g, regs = _region(_plane_mesh(0.3, size=20.0), "plane")
    info = snap(g, regs, tol=0.05)
    assert info["auto_constrain"]["axes_locked"] == 0
    assert info["auto_constrain"]["rejected_rms"] >= 1
    assert any(l["op"] == "reject_world_axis_lock" for l in info["log"])
    assert not _is_cardinal_z(regs[0].primitive.params["normal"])


def test_plane_20mm_tilted_0p3_locks_at_tol_0p1():
    g, regs = _region(_plane_mesh(0.3, size=20.0), "plane")
    info = snap(g, regs, tol=0.1)
    assert info["auto_constrain"]["axes_locked"] >= 1, info["log"]
    assert _is_cardinal_z(regs[0].primitive.params["normal"])


def test_cylinder_20mm_tilted_0p3_locks_at_tol_0p1():
    g, regs = _region(_cyl_mesh(0.3, height=20.0), "cylinder")
    info = snap(g, regs, tol=0.1)
    assert info["auto_constrain"]["axes_locked"] >= 1, info["log"]
    assert _is_cardinal_z(regs[0].primitive.params["axis"])


def test_plane_tilted_1p2_does_not_lock():
    g, regs = _region(_plane_mesh(1.2), "plane")
    info = snap(g, regs, tol=0.1)
    assert info["auto_constrain"]["axes_locked"] == 0
    assert not any(l["op"] == "world_axis_lock" for l in info["log"])
    assert not _is_cardinal_z(regs[0].primitive.params["normal"])


def test_plane_near_origin_and_near_integer_snap():
    for z0, target in ((0.005, 0.0), (10.006, 10.0)):
        g, regs = _region(_plane_mesh(0.0, z0=z0), "plane")
        info = snap(g, regs, tol=0.1)
        assert info["auto_constrain"]["positions_snapped"] >= 1, (z0, info["log"])
        n = regs[0].primitive.params["normal"]
        d = float(regs[0].primitive.params["point"] @ n)
        assert abs(abs(d) - target) <= 1e-9, (z0, d)


def test_offgrid_bore_0p6_rejected_at_tight_tol():
    g, regs = _region(_cyl_mesh(0.0, cx=0.6), "cylinder")
    before = regs[0].primitive.params["point"].copy()
    rms_before = regs[0].primitive.rms
    info = snap(g, regs, tol=0.05)
    ac = info["auto_constrain"]
    assert ac["rejected_rms"] >= 1, info["log"]
    assert ac["positions_snapped"] == 0
    pt = regs[0].primitive.params["point"]
    assert abs(pt[0] - 0.6) <= 1e-6, pt
    assert abs(pt[1]) <= 1e-6, pt
    P = g.V
    rms_after = float(np.sqrt(np.mean(F.signed_distance(regs[0].primitive, P) ** 2)))
    assert rms_after <= max(1.15 * rms_before, rms_before + 0.1 * 0.05) + 1e-9


def test_disabled_by_zero():
    g, regs = _region(_plane_mesh(0.3), "plane")
    info = snap(g, regs, tol=0.1, world_axis_deg=0.0, world_pos_snap_mm=0.0)
    assert info["auto_constrain"]["axes_locked"] == 0
    assert info["auto_constrain"]["positions_snapped"] == 0
    assert {"frame", "direction_clusters", "log"} <= set(info)


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
