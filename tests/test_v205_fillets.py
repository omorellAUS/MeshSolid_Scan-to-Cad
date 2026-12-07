"""MeshSolid 2.0.5 fillet detection and ladder. Low-resolution synthetic parts only."""
import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt

from meshsolid.fillet_ladder import detect_fillet_chains
from meshsolid.occ_util import shape_to_trimesh


def _box(a, b):
    return BRepPrimAPI_MakeBox(gp_Pnt(*a), gp_Pnt(*b)).Shape()


def _fillet_near(shape, corners, radius, z_band):
    maker = BRepFilletAPI_MakeFillet(shape)
    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    added = 0
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        curve = BRepAdaptor_Curve(edge)
        point = curve.Value(0.5 * (curve.FirstParameter() + curve.LastParameter()))
        xy = np.array([point.X(), point.Y()])
        if np.linalg.norm(xy - corners, axis=1).min() < 0.6 and z_band[0] < point.Z() < z_band[1]:
            maker.Add(float(radius), edge)
            added += 1
    if added == 0:
        raise RuntimeError("no edge matched the fillet loci")
    maker.Build()
    if not maker.IsDone():
        raise RuntimeError("fillet did not build")
    return maker.Shape()


def _pocket(radius):
    shell = BRepAlgoAPI_Cut(_box((0, 0, 0), (40, 30, 18)), _box((4, 4, 4), (36, 26, 19))).Shape()
    corners = np.array([[4.0, 4.0], [36.0, 4.0], [4.0, 26.0], [36.0, 26.0]])
    shape = _fillet_near(shell, corners, radius, (5.0, 16.0)) if radius else shell
    return shape, shape_to_trimesh(shape, lin=1.2, ang=0.55)


def test_internal_fillet_radius_is_within_10_percent():
    _shape, mesh = _pocket(2.0)
    chains = detect_fillet_chains(mesh)
    fitted = [chain["fitted_radius_mm"] for chain in chains if chain["fitted_radius_mm"]]
    assert len(fitted) >= 4
    assert all(abs(radius - 2.0) / 2.0 <= 0.10 for radius in fitted)


def test_a_sharp_pocket_does_not_invent_a_fillet():
    _shape, mesh = _pocket(0.0)
    chains = [chain for chain in detect_fillet_chains(mesh) if chain.get("fitted_radius_mm")]
    assert chains == []


def test_detection_rejects_an_empty_mesh():
    with pytest.raises(ValueError, match="vertices"):
        detect_fillet_chains(None)
