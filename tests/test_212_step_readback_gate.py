"""Stage 2A: STEP read-back verification gate and < 0.01 mm micro-gap mend."""
import math

import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shell, TopoDS_Solid
from OCP.gp import gp_Trsf, gp_Vec

from meshsolid.occ_util import write_step
from meshsolid.pipeline import Params
from meshsolid.solid_check import assess_shape, mend_micro_gaps, verify_step_readback

FACE = getattr(TopoDS, "Face_s", None) or TopoDS.Face


def _faces(shape):
    out = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(FACE(exp.Current()))
        exp.Next()
    return out


def _bottom_index(faces):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    surf = getattr(BRepGProp, "SurfaceProperties_s", None) or BRepGProp.SurfaceProperties
    zs = []
    for f in faces:
        p = GProp_GProps()
        surf(f, p)
        zs.append(p.CentreOfMass().Z())
    return zs.index(min(zs))


def _gapped_box_faces(gap):
    """Compound of the 6 box faces with the bottom face moved down by ``gap`` mm."""
    faces = _faces(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    k = _bottom_index(faces)
    bb = BRep_Builder()
    comp = TopoDS_Compound()
    bb.MakeCompound(comp)
    for i, f in enumerate(faces):
        if i == k:
            t = gp_Trsf()
            t.SetTranslation(gp_Vec(0.0, 0.0, -gap))
            f = FACE(BRepBuilderAPI_Transform(f, t, True).Shape())
        bb.Add(comp, f)
    return comp


def test_valid_box_step_passes_readback(tmp_path):
    p = tmp_path / "box.step"
    write_step(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), p)
    rb = verify_step_readback(p, expected_volume=6000.0)
    assert rb["readback_ok"] is True
    assert rb["n_solids"] == 1
    assert rb["valid_solid"] is True
    assert rb["volume_drift_frac"] <= 0.001
    assert rb["wrong_way_wires"] == 0
    assert rb["n_faces"] == 6
    assert rb["face_types"]["plane"] == 6
    assert rb["step_file_bytes"] > 0
    assert rb["volume_mm3"] == pytest.approx(6000.0, rel=1e-9)


def test_valid_cylinder_step_passes_readback(tmp_path):
    p = tmp_path / "cyl.step"
    write_step(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), p)
    rb = verify_step_readback(p, expected_volume=math.pi * 25.0 * 10.0)
    assert rb["readback_ok"] is True
    assert rb["n_solids"] == 1
    assert rb["volume_drift_frac"] <= 0.001
    assert rb["wrong_way_wires"] == 0
    assert rb["n_faces"] == 3
    assert rb["face_types"]["plane"] == 2
    assert rb["face_types"]["cylinder"] == 1
    assert rb["step_file_bytes"] > 0


def test_open_shell_step_fails_readback(tmp_path):
    faces = _faces(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    bb = BRep_Builder()
    sh = TopoDS_Shell()
    bb.MakeShell(sh)
    for f in faces[:5]:
        bb.Add(sh, f)
    p = tmp_path / "open.step"
    write_step(sh, p)
    rb = verify_step_readback(p)
    assert rb["readback_ok"] is False
    assert rb["closed"] is False
    assert rb["n_solids"] == 0


def test_excessive_volume_drift_fails_readback(tmp_path):
    p = tmp_path / "box.step"
    write_step(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), p)
    rb = verify_step_readback(p, expected_volume=6000.0 * 1.01)
    assert rb["readback_ok"] is False
    assert rb["volume_drift_ok"] is False
    assert rb["volume_drift_frac"] > 0.001
    assert rb["valid_solid"] is True


def test_unreadable_step_reports_read_error(tmp_path):
    rb = verify_step_readback(tmp_path / "missing.step")
    assert rb["readback_ok"] is False
    assert rb["read_error"]
    assert rb["step_file_bytes"] == 0


def test_micro_gap_shell_is_mended():
    comp = _gapped_box_faces(0.004)
    mended, info = mend_micro_gaps(comp, max_gap_mm=0.01)
    assert info["mended"] is True
    assert info["max_gap_mm"] == 0.01
    assert assess_shape(mended)["valid_solid"] is True
    assert info["after"]["valid_solid"] is True


def test_large_gap_shell_is_not_mended():
    comp = _gapped_box_faces(0.5)
    mended, info = mend_micro_gaps(comp, max_gap_mm=0.01)
    assert info["mended"] is False
    assert mended.IsSame(comp)
    assert assess_shape(mended)["valid_solid"] is False


def test_wrong_way_outer_wire_and_inverted_shell_detected_in_memory():
    from OCP.BRepTools import BRepTools
    from meshsolid.solid_check import _shape_volume, _wrong_way_wires

    outer = getattr(BRepTools, "OuterWire_s", None) or BRepTools.OuterWire
    box = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
    faces = _faces(box)
    bb = BRep_Builder()
    assert _wrong_way_wires(box) == 0
    assert _wrong_way_wires(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape()) == 0

    sh = TopoDS_Shell()
    bb.MakeShell(sh)
    flipped = False
    for f in faces:
        if not flipped and str(f.Orientation()).endswith("FORWARD"):
            k = FACE(f.EmptyCopied())
            bb.Add(k, outer(f).Reversed())
            bb.Add(sh, k)
            flipped = True
        else:
            bb.Add(sh, f)
    so = TopoDS_Solid()
    bb.MakeSolid(so)
    bb.Add(so, sh)
    assert flipped
    assert _wrong_way_wires(so) >= 1

    sh2 = TopoDS_Shell()
    bb.MakeShell(sh2)
    for f in faces:
        bb.Add(sh2, FACE(f.Reversed()))
    inv = TopoDS_Solid()
    bb.MakeSolid(inv)
    bb.Add(inv, sh2)
    assert _shape_volume(inv) < 0
    assert _wrong_way_wires(inv) >= 1


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
