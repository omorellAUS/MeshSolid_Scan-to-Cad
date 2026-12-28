"""Stage 3A: verified-STEP feature and spline extractor with provenance tags."""
import json
import math

import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shell
from OCP.collections import Array2_gp_Pnt
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from meshsolid.occ_util import write_step
from meshsolid.pipeline import Params
from meshsolid.step_feature_extract import (
    PROVENANCE_TAGS,
    classify_provenance,
    extract_step_features,
)

FACE = getattr(TopoDS, "Face_s", None) or TopoDS.Face


def _faces(shape):
    out = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(FACE(exp.Current()))
        exp.Next()
    return out


def _box_with_bore():
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20.0, 20.0, 10.0).Shape()
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, -1), gp_Dir(0, 0, 1)), 4.0, 12.0).Shape()
    return BRepAlgoAPI_Cut(box, cyl).Shape()


def _bspline_prism():
    arr = Array2_gp_Pnt(1, 4, 1, 4)
    for i in range(1, 5):
        for j in range(1, 5):
            arr.SetValue(i, j, gp_Pnt((i - 1) * 5.0, (j - 1) * 5.0, 0.0))
    surf = GeomAPI_PointsToBSplineSurface(arr, 3, 3).Surface()
    face = BRepBuilderAPI_MakeFace(surf, 1e-6).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 8.0)).Shape()


def test_provenance_taxonomy_constant():
    assert PROVENANCE_TAGS == ("measured", "partly_supported", "constrained", "inferred", "fallback")


@pytest.mark.parametrize("meta,expected", [
    (None, "inferred"),
    ({}, "inferred"),
    ({"support_frac": 0.92}, "measured"),
    ({"support_frac": 0.50}, "partly_supported"),
    ({"support_frac": 0.10}, "inferred"),
    ({"constrained": True, "support_frac": 0.95}, "constrained"),
    ({"fallback_triangle": True, "support_frac": 0.99}, "fallback"),
    ({"fallback": True, "provenance": "measured"}, "fallback"),
    ({"provenance": "fallback"}, "fallback"),
    ({"provenance": "measured", "support_frac": 0.40}, "partly_supported"),
    ({"provenance": "measured", "support_frac": 0.10}, "inferred"),
    ({"provenance": "inferred", "support_frac": 0.99}, "inferred"),
    ({"note": "no support info"}, "inferred"),
])
def test_classify_provenance(meta, expected):
    assert classify_provenance(meta) == expected


def test_box_with_bore_extracts_planes_and_bore(tmp_path):
    p = tmp_path / "bore.step"
    write_step(_box_with_bore(), p)
    res = extract_step_features(p)
    assert res["ok"] is True
    assert res["readback"]["readback_ok"] is True
    assert res["counts_by_type"]["plane"] == 6
    assert res["counts_by_type"]["cylinder"] == 1
    assert res["n_features"] == 7
    cyls = [f for f in res["features"] if f["type"] == "cylinder"]
    c = cyls[0]
    assert c["radius_mm"] == pytest.approx(4.0, abs=1e-4)
    assert c["params"]["radius_mm"] == pytest.approx(4.0, abs=1e-4)
    assert c["role"] == "bore"
    assert c["full_circle"] is True
    assert c["height_mm"] == pytest.approx(10.0, abs=1e-3)
    assert abs(c["axis"][2]) == pytest.approx(1.0, abs=1e-6)
    assert abs(c["axis"][0]) < 1e-6 and abs(c["axis"][1]) < 1e-6
    assert c["provenance"] == "inferred"
    assert c["support_frac"] is None
    for f in res["features"]:
        assert f["face_index"] in range(7)
        assert "area_mm2" in f and f["area_mm2"] > 0
    planes = [f for f in res["features"] if f["type"] == "plane"]
    normals = sorted(tuple(round(x, 6) + 0.0 for x in f["normal"]) for f in planes)
    assert (0.0, 0.0, 1.0) in normals and (0.0, 0.0, -1.0) in normals
    assert (1.0, 0.0, 0.0) in normals and (-1.0, 0.0, 0.0) in normals
    assert res["counts_by_provenance"] == {"inferred": 7}
    assert res["total_area_mm2"] == pytest.approx(sum(f["area_mm2"] for f in res["features"]))


def test_cylinder_boss_role(tmp_path):
    p = tmp_path / "boss.step"
    write_step(BRepPrimAPI_MakeCylinder(5.0, 12.0).Shape(), p)
    res = extract_step_features(p)
    assert res["ok"] is True
    cyls = [f for f in res["features"] if f["type"] == "cylinder"]
    assert len(cyls) == 1
    assert cyls[0]["role"] == "boss"
    assert cyls[0]["radius_mm"] == pytest.approx(5.0, abs=1e-4)
    assert cyls[0]["height_mm"] == pytest.approx(12.0, abs=1e-3)


def test_bspline_solid_extracts_bounded_bspline(tmp_path):
    p = tmp_path / "bspline.step"
    write_step(_bspline_prism(), p)
    res = extract_step_features(p)
    assert res["ok"] is True
    bs = [f for f in res["features"] if f["type"] == "bspline"]
    assert len(bs) >= 1
    for f in bs:
        assert f["u_degree"] <= 3
        assert f["v_degree"] <= 3
        assert f["bounded_ok"] is True
        assert f["n_u_poles"] <= 24 and f["n_v_poles"] <= 24


def test_cone_sphere_torus_records(tmp_path):
    cases = [
        ("cone", BRepPrimAPI_MakeCone(6.0, 3.0, 8.0).Shape()),
        ("sphere", BRepPrimAPI_MakeSphere(5.0).Shape()),
        ("torus", BRepPrimAPI_MakeTorus(10.0, 2.0).Shape()),
    ]
    for name, shape in cases:
        p = tmp_path / (name + ".step")
        write_step(shape, p)
        res = extract_step_features(p)
        assert res["ok"] is True, name
        recs = [f for f in res["features"] if f["type"] == name]
        assert recs, (name, res["counts_by_type"])
        if name == "cone":
            assert recs[0]["ref_radius_mm"] in (pytest.approx(6.0), pytest.approx(3.0))
            assert abs(recs[0]["semi_angle_rad"]) == pytest.approx(math.atan(3.0 / 8.0), abs=1e-6)
        elif name == "sphere":
            assert recs[0]["radius_mm"] == pytest.approx(5.0, abs=1e-6)
        else:
            assert recs[0]["major_radius_mm"] == pytest.approx(10.0, abs=1e-6)
            assert recs[0]["minor_radius_mm"] == pytest.approx(2.0, abs=1e-6)


def test_provenance_by_face_metadata(tmp_path):
    p = tmp_path / "bore_meta.step"
    write_step(_box_with_bore(), p)
    base = extract_step_features(p)
    cyl_idx = [f["face_index"] for f in base["features"] if f["type"] == "cylinder"][0]
    meta = {
        cyl_idx: {"support_frac": 0.95},
        str(0): {"fallback_triangle": True},
    }
    res = extract_step_features(p, provenance_by_face=meta)
    by_idx = {f["face_index"]: f for f in res["features"]}
    assert by_idx[cyl_idx]["provenance"] == "measured"
    assert by_idx[cyl_idx]["support_frac"] == pytest.approx(0.95)
    assert by_idx[0]["provenance"] == "fallback"
    assert res["counts_by_provenance"]["measured"] == 1
    assert res["counts_by_provenance"]["fallback"] == 1
    assert sum(res["area_by_provenance"].values()) == pytest.approx(res["total_area_mm2"])


def test_open_shell_step_is_rejected(tmp_path):
    faces = _faces(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape())
    bb = BRep_Builder()
    sh = TopoDS_Shell()
    bb.MakeShell(sh)
    for f in faces[:5]:
        bb.Add(sh, f)
    p = tmp_path / "open.step"
    write_step(sh, p)
    res = extract_step_features(p, require_valid_solid=True)
    assert res["ok"] is False
    assert res["reason"] == "step_readback_failed"
    assert res["features"] == []
    assert res["readback"]["readback_ok"] is False
    json.dumps(res)


def test_expected_volume_mismatch_fails_gate(tmp_path):
    p = tmp_path / "box.step"
    write_step(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), p)
    ok = extract_step_features(p, expected_volume=6000.0)
    assert ok["ok"] is True and ok["n_features"] == 6
    bad = extract_step_features(p, expected_volume=9000.0)
    assert bad["ok"] is False
    assert bad["reason"] == "step_readback_failed"
    assert bad["features"] == []


def test_result_is_json_serializable(tmp_path):
    p = tmp_path / "bore_json.step"
    write_step(_box_with_bore(), p)
    res = extract_step_features(p)
    text = json.dumps(res)
    assert json.loads(text)["counts_by_type"]["cylinder"] == 1


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
