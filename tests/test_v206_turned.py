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


def test_two_partial_scans_merge_without_a_doubled_overlap(tmp_path):
    import trimesh
    from meshsolid.merge_scans import MergeError, merge_files
    shaft = _cylinder(10, 0, 40)
    mesh = shape_to_trimesh(shaft, lin=1.2, ang=0.55)
    centres = mesh.triangles_center[:, 2]
    lower = mesh.submesh([np.where(centres < 22)[0]], append=True)
    upper = mesh.submesh([np.where(centres > 18)[0]], append=True)
    upper.apply_transform(trimesh.transformations.rotation_matrix(np.radians(18), [0, 1, 0]))
    upper.apply_transform(trimesh.transformations.translation_matrix([3.0, -1.5, 2.0]))
    path_a, path_b = tmp_path / "a.stl", tmp_path / "b.stl"
    lower.export(path_a)
    upper.export(path_b)
    report = merge_files(str(path_a), str(path_b), str(tmp_path / "merged.stl"))
    assert report["registration_rms_mm"] < 0.05
    assert report["overlap"] > 0.2
    merged = trimesh.load(tmp_path / "merged.stl", force="mesh")
    separate = len(lower.faces) + len(upper.faces)
    assert len(merged.faces) < separate
    with pytest.raises(MergeError, match="missing scan"):
        merge_files(str(tmp_path / "nope.stl"), str(path_b), str(tmp_path / "out.stl"))


def test_scans_that_do_not_overlap_are_refused(tmp_path):
    import trimesh
    from meshsolid.merge_scans import MergeError, merge_files
    left = shape_to_trimesh(_cylinder(10, 0, 30), lin=1.2, ang=0.55)
    right = trimesh.creation.cylinder(radius=3, height=6, sections=24)
    right.apply_translation([0, 0, 90])
    left.export(tmp_path / "left.stl")
    right.export(tmp_path / "right.stl")
    with pytest.raises(MergeError, match="overlap"):
        merge_files(str(tmp_path / "left.stl"), str(tmp_path / "right.stl"), str(tmp_path / "no.stl"))


def test_shouldered_shaft_diameters_and_lengths_are_within_0_05_mm():
    """The 7 mm journal must not pick up the 10 mm shoulder."""
    part = generate("turned_shaft", noise=0.0, tilt_deg=0.0, resolution="low")
    rows = section_of(part["mesh"])["section"]
    runs = []
    for row in rows:
        if runs and abs(row["r_mm"] - runs[-1]["r"]) <= 0.05:
            runs[-1]["z1"] = row["z_mm"]
        else:
            runs.append({"r": row["r_mm"], "z0": row["z_mm"], "z1": row["z_mm"]})
    expected = ((10.0, 30.0), (7.0, 15.0))
    assert len(runs) == len(expected)
    for run, (radius, length) in zip(runs, expected):
        assert abs(run["r"] - radius) <= 0.05
        assert abs((run["z1"] - run["z0"]) - length) <= 0.05


def test_generator_shaft_and_pinion_blank_are_turned_solids():
    from meshsolid.turned import build_turned
    shaft = generate("turned_shaft", noise=0.0, tilt_deg=0.0, resolution="low")
    pinion = generate("pinion_blank", noise=0.0, tilt_deg=0.0, resolution="low")
    shaft_radii = [row["r_mm"] for row in section_of(shaft["mesh"])["section"]]
    assert min(abs(value - 10.0) for value in shaft_radii) <= 0.05
    pinion_radii = [row["r_mm"] for row in section_of(pinion["mesh"])["section"]]
    for radius in (6.0, 15.0):
        assert min(abs(value - radius) for value in pinion_radii) <= 0.05
    for part in (shaft, pinion):
        solid, info = build_turned(part["mesh"])
        assert check(solid)
        assert info["section"]["area_change"] <= 0.05
def test_a_mesh_without_vertices_is_a_clear_error():
    with pytest.raises(TurnedError, match="vertices"):
        section_of(None)
