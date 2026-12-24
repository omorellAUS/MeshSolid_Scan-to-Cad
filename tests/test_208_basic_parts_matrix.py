"""2.0.8 synthetic basic-part matrix: plate with holes, stepped cylinder, L-bracket, chamfered block.

Each part is built with OpenCASCADE primitives/booleans, tessellated cleanly (no noise) in mm,
exported to STL, and run through ``pipeline.run`` with default ``Params()``.  The truth volume is
the exact OCC volume of the source solid.
"""
import math

import pytest
import trimesh
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from meshsolid.exitcodes import exit_code
from meshsolid.occ_util import shape_to_trimesh, volume
from meshsolid.pipeline import Params, run


def _box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def _cyl(p, d, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p), gp_Dir(*d)), r, h).Shape()


def _edges(s):
    exp = TopExp_Explorer(s, TopAbs_EDGE)
    while exp.More():
        yield TopoDS.Edge(exp.Current())
        exp.Next()


def plate_with_holes(L=60.0, W=40.0, T=8.0, R=4.0):
    s = _box(0, 0, 0, L, W, T)
    for cx, cy in ((15.0, W / 2), (45.0, W / 2)):
        s = BRepAlgoAPI_Cut(s, _cyl((cx, cy, -1.0), (0, 0, 1), R, T + 2.0)).Shape()
    return s


def stepped_cylinder(D1=30.0, H1=20.0, D2=18.0, H2=25.0):
    base = _cyl((0, 0, 0), (0, 0, 1), D1 / 2, H1)
    shaft = _cyl((0, 0, H1), (0, 0, 1), D2 / 2, H2)
    return BRepAlgoAPI_Fuse(base, shaft).Shape()


def l_bracket(L=50.0, W=40.0, T=6.0, U=40.0, R=4.0):
    """Base flange L x W x T plus an upright T x W x U at x = 0; one R-hole through each flange."""
    s = BRepAlgoAPI_Fuse(_box(0, 0, 0, L, W, T), _box(0, 0, 0, T, W, U)).Shape()
    s = BRepAlgoAPI_Cut(s, _cyl((30.0, W / 2, -1.0), (0, 0, 1), R, T + 2.0)).Shape()   # base hole (Z)
    s = BRepAlgoAPI_Cut(s, _cyl((-1.0, W / 2, 24.0), (1, 0, 0), R, T + 2.0)).Shape()   # upright hole (X)
    return s


def chamfered_block(L=40.0, W=30.0, H=20.0, C=3.0):
    """Block with 45 deg, 3 mm chamfers on the four top edges."""
    box = _box(0, 0, 0, L, W, H)
    mk = BRepFilletAPI_MakeChamfer(box)
    n = 0
    seen = set()
    for e in _edges(box):
        if e in seen or any(e.IsSame(s) for s in seen):
            continue
        seen.add(e)
        c = BRepAdaptor_Curve(e)
        p0, p1 = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
        if abs(p0.Z() - H) < 1e-9 and abs(p1.Z() - H) < 1e-9:
            mk.Add(C, e)
            n += 1
    assert n == 4, n
    s = mk.Shape()
    assert mk.IsDone()
    return s


def _write_mesh(tmp_path, name, shape, subdivide_iters=0):
    m = shape_to_trimesh(shape, lin=0.02, ang=0.1)
    if subdivide_iters:
        # planar OCC faces are triangulated with very few, large triangles; split each triangle
        # into 4 per iteration (midpoints only, no vertex is moved), so the mesh stays exact,
        # noise-free and watertight
        v, f = m.vertices, m.faces
        for _ in range(subdivide_iters):
            v, f = trimesh.remesh.subdivide(v, f)
        m = trimesh.Trimesh(v, f, process=True)
        m.merge_vertices()
    assert m.is_watertight, f"{name}: tessellation not watertight"
    assert m.is_winding_consistent, f"{name}: tessellation winding inconsistent"
    assert m.volume > 0
    stl = tmp_path / f"{name}.stl"
    m.export(stl)
    return stl, m


def _check(tmp_path, name, shape, subdivide_iters=0):
    truth_vol = float(volume(shape))
    stl, mesh = _write_mesh(tmp_path, name, shape, subdivide_iters=subdivide_iters)
    step = tmp_path / f"{name}.step"
    rep, out_shape, *_ = run(stl, step, tmp_path / f"{name}.report.json", Params())
    build = (rep.get("stages") or {}).get("build") or {}
    dev = rep.get("deviation") or {}
    ctx = {
        "status": rep.get("status"), "end_reason": rep.get("end_reason"), "failure": rep.get("failure"),
        "build": {k: build.get(k) for k in ("ok", "brepcheck_valid", "n_solids", "volume", "method", "builder")},
        "attempts": build.get("attempts"), "deviation": dev,
        "truth_volume": truth_vol, "mesh_volume": float(mesh.volume), "n_faces": len(mesh.faces),
    }
    assert rep["status"] == "ok", ctx
    assert rep["end_reason"] == "ok", ctx
    assert exit_code(rep) == 0, ctx
    assert out_shape is not None, ctx
    assert step.exists() and step.stat().st_size > 0, ctx
    assert build.get("ok") is True, ctx
    assert build.get("brepcheck_valid") and build.get("n_solids") == 1, ctx
    assert (dev.get("acceptance") or {}).get("passed") is True, ctx
    assert abs(build["volume"] - truth_vol) / truth_vol < 0.01, ctx
    m2s = dev.get("mesh_to_solid") or {}
    s2m = dev.get("solid_to_mesh") or {}
    print(f"\n[{name}] method={build.get('method') or build.get('builder')} faces={len(mesh.faces)} "
          f"volume={build['volume']:.3f} truth={truth_vol:.3f} mesh={mesh.volume:.3f} "
          f"rms={m2s.get('rms')} p95_s2m={s2m.get('p95')}")
    return rep


def test_basic_part_plate_with_holes(tmp_path):
    shape = plate_with_holes()
    expect = 60.0 * 40.0 * 8.0 - 2 * math.pi * 4.0 ** 2 * 8.0
    assert volume(shape) == pytest.approx(expect, rel=1e-6)
    _check(tmp_path, "plate_with_holes", shape)


def test_basic_part_stepped_cylinder(tmp_path):
    shape = stepped_cylinder()
    expect = math.pi * 15.0 ** 2 * 20.0 + math.pi * 9.0 ** 2 * 25.0
    assert volume(shape) == pytest.approx(expect, rel=1e-6)
    _check(tmp_path, "stepped_cylinder", shape)


def test_basic_part_l_bracket(tmp_path):
    shape = l_bracket()
    # fused L = base + upright above the base; each hole removes pi*R^2*T
    expect = (50.0 * 40.0 * 6.0 + 6.0 * 40.0 * 34.0) - 2 * math.pi * 4.0 ** 2 * 6.0
    assert volume(shape) == pytest.approx(expect, rel=1e-6)
    _check(tmp_path, "l_bracket", shape)


def test_basic_part_chamfered_block(tmp_path):
    shape = chamfered_block()
    # four top-edge 45 deg chamfers of leg 3: OCC volume is the truth; sanity-bounded here
    v = volume(shape)
    assert 40.0 * 30.0 * 20.0 - 4.5 * (2 * 40.0 + 2 * 30.0) - 1e-6 < v < 40.0 * 30.0 * 20.0
    _check(tmp_path, "chamfered_block", shape, subdivide_iters=3)
