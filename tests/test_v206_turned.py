"""MeshSolid 2.0.6 turned parts and scan merging. Low resolution only."""
import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from meshsolid.demo_parts import generate
from meshsolid.occ_util import check, shape_to_trimesh
from meshsolid.turned import TurnedError, revolve_section, section_of


def _cylinder(radius, z0, height):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, z0), gp_Dir(0, 0, 1)), radius, height).Shape()


def test_stepped_shaft_section_matches_diameters_and_revolves():
    shape = BRepAlgoAPI_Fuse(_cylinder(10, 0, 30), _cylinder(7, 30, 15)).Shape()
    mesh = shape_to_trimesh(shape, lin=1.2, ang=0.55)
    section = section_of(mesh)
    radii = {round(row["r_mm"], 2) for row in section["section"]}
    assert 10.0 in radii and 7.0 in radii
    assert all(abs(row["r_mm"] - (10.0 if row["r_mm"] > 8 else 7.0)) <= 0.05 for row in section["section"])
    z_main = [row["z_mm"] for row in section["section"] if row["r_mm"] > 8]
    z_end = [row["z_mm"] for row in section["section"] if row["r_mm"] < 8]
    assert max(z_main) - min(z_main) == pytest.approx(30, abs=0.05)
    assert max(z_end) - min(z_end) == pytest.approx(15, abs=0.05)
    assert section["area_change"] <= 0.05
    assert check(revolve_section(section))


def test_keyway_and_cross_hole_are_kept_on_a_low_res_shaft():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from meshsolid.turned import build_turned
    shaft = _cylinder(10, 0, 40)
    keyway = BRepPrimAPI_MakeBox(gp_Pnt(-2, 8, 8), gp_Pnt(2, 14, 20)).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -15, 28), gp_Dir(0, 1, 0)), 2, 30).Shape()
    shape = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(shaft, keyway).Shape(), hole).Shape()
    mesh = shape_to_trimesh(shape, lin=1.2, ang=0.55)
    section = section_of(mesh)
    radii = [row["r_mm"] for row in section["section"]]
    heights = [row["z_mm"] for row in section["section"]]
    assert abs(float(np.median(radii)) - 10.0) <= 0.05
    assert max(heights) - min(heights) == pytest.approx(40.0, abs=0.05)
    built, info = build_turned(mesh)
    assert check(built)
    kinds = {feature["kind"] for feature in info["features_kept"]}
    assert kinds == {"keyway", "cross_hole"}


def test_turned_builder_falls_back_on_a_housing(tmp_path):
    from meshsolid.demo_parts import fast_params
    from meshsolid.pipeline import run
    part = generate("thin_walled_housing", noise=0.0, tilt_deg=0.0, resolution="low")
    params = fast_params()
    params.builder = "turned"
    params.time_budget_s = 40
    stl = tmp_path / "housing.stl"
    part["mesh"].export(stl)
    rep, *_ = run(str(stl), str(tmp_path / "housing.step"), str(tmp_path / "housing.report.json"), params)
    assert "not axisymmetric" in rep["turned_error"]
    assert any("auto path" in note or "not axisymmetric" in note for note in rep.get("warnings") or [])


def test_a_housing_is_not_turned():
    part = generate("thin_walled_housing", noise=0.0, tilt_deg=0.0, resolution="low")
    with pytest.raises(TurnedError, match="not axisymmetric"):
        section_of(part["mesh"])


def test_snap_refuses_a_section_whose_area_would_move():
    from meshsolid.turned import snap_profile
    z = np.linspace(0, 10, 21)
    radius = 5 + 0.4 * np.sin(z)
    _kept, snapped, change = snap_profile(z, radius, tol_mm=2.0)
    assert snapped is False or change <= 0.05


def test_a_mesh_without_vertices_is_a_clear_error():
    with pytest.raises(TurnedError, match="vertices"):
        section_of(None)
