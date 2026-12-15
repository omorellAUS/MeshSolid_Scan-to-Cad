"""Convex-hull approximation. Written only with --allow-approx, and it never passes."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def approx_step_path(step_path) -> Path:
    """`bracket.step` -> `bracket_APPROX.step`."""
    p = Path(step_path)
    return p.with_name(p.stem + "_APPROX" + (p.suffix or ".step"))


def convex_hull_solid(mesh):
    """An OpenCascade solid of the mesh convex hull."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
    )
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt

    hull = mesh.convex_hull
    sew = BRepBuilderAPI_Sewing(1e-4)
    v = np.asarray(hull.vertices, float)
    for tri in np.asarray(hull.faces, int):
        poly = BRepBuilderAPI_MakePolygon()
        for i in tri:
            poly.Add(gp_Pnt(float(v[i, 0]), float(v[i, 1]), float(v[i, 2])))
        poly.Close()
        face = BRepBuilderAPI_MakeFace(poly.Wire())
        if face.IsDone():
            sew.Add(face.Face())
    sew.Perform()
    sewed = sew.SewedShape()
    exp = TopExp_Explorer(sewed, TopAbs_SHELL)
    if not exp.More():
        raise RuntimeError("convex hull did not sew to a shell")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(exp.Current()))
    if not solid.IsDone():
        raise RuntimeError("convex hull shell is not a solid")
    return solid.Solid()


def write_approx_hull(mesh, step_path):
    """Write `<name>_APPROX.step`. Returns the path. The caller marks it LOW ACCURACY and not a pass."""
    from .occ_util import write_step
    path = approx_step_path(step_path)
    write_step(convex_hull_solid(mesh), path)
    return path
