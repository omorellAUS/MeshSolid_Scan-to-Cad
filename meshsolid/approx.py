"""Last-resort solid when every builder fails. Never a PASS.

The solid is the convex hull of the scan, written as ``<stem>_APPROX.step``.
"""
from __future__ import annotations

from pathlib import Path


def approx_step_path(out_step):
    path = Path(out_step)
    return path.with_name(path.stem + "_APPROX.step")


def write_approx(mesh, out_step):
    """Sew the convex hull into one solid and write the _APPROX STEP. Raises on failure."""
    if mesh is None or len(getattr(mesh, "faces", [])) == 0:
        raise ValueError("no mesh to approximate")
    hull = mesh.convex_hull
    if hull is None or len(hull.faces) < 4:
        raise RuntimeError("convex hull is empty; no approximate solid")
    shape = _sew(hull)
    from .occ_util import check, write_step
    if not check(shape):
        raise RuntimeError("approximate hull did not pass BRepCheck")
    dest = approx_step_path(out_step)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_step(shape, dest)
    return {
        "path": str(dest),
        "method": "convex_hull",
        "area_mm2": round(float(hull.area), 3),
        "volume_mm3": round(float(hull.volume), 3),
        "verdict": "LOW ACCURACY",
        "passed": False,
        "warning": "approximate solid; not a measured PASS",
    }


def _sew(mesh):
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing,
    )
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    sew = BRepBuilderAPI_Sewing(0.05)
    verts = mesh.vertices
    for tri in mesh.faces:
        mk = BRepBuilderAPI_MakePolygon()
        for index in tri:
            x, y, z = verts[int(index)]
            mk.Add(gp_Pnt(float(x), float(y), float(z)))
        mk.Close()
        if not mk.IsDone():
            continue
        face = BRepBuilderAPI_MakeFace(mk.Wire())
        if face.IsDone():
            sew.Add(face.Face())
    sew.Perform()
    sewed = sew.SewedShape()
    if sewed is None or sewed.IsNull():
        raise RuntimeError("approximate sewing produced no shape")
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    exp = TopExp_Explorer(sewed, TopAbs_SHELL)
    if not exp.More():
        raise RuntimeError("approximate sewing produced no shell")
    shell = TopoDS.Shell(exp.Current())
    made = BRepBuilderAPI_MakeSolid(shell)
    if not made.IsDone():
        raise RuntimeError("approximate solid could not be closed")
    return made.Solid()
