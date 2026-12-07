"""MeshSolid 2.0.4 prismatic plan. Low-resolution demo parts only."""
import pytest

from meshsolid.demo_parts import EXPECTED_FEATURES, generate
from meshsolid.prismatic import accept_snap, feature_recall, group_patterns, plan_prismatic


FAMILIES = (
    "thin_walled_housing",
    "lever",
    "bent_sheet_bracket",
    "casting_with_drafts",
)


@pytest.mark.parametrize("family", FAMILIES)
def test_plan_names_features_before_a_solid_is_built(family):
    part = generate(family, seed=0, variant=0, noise=0.02, tilt_deg=3.0, resolution="low")
    plan = plan_prismatic(part["mesh"])
    assert plan["prismatic"] is True
    assert plan["error"] is None
    assert len(plan["direction"]) == 3
    assert plan["steps"]
    assert all(step["to_mm"] > step["from_mm"] for step in plan["steps"])
    assert "shape" not in plan
    for step in plan["steps"]:
        if step["snapped"]:
            assert step["area_change"] <= 0.05
    recall = feature_recall(plan["features"], EXPECTED_FEATURES[family])
    assert recall >= 0.9


def test_a_dome_is_not_prismatic():
    part = generate("domed_cover", seed=0, variant=0, noise=0.02, tilt_deg=3.0, resolution="low")
    plan = plan_prismatic(part["mesh"])
    assert plan["prismatic"] is False
    assert plan["features"] == []
    assert "not prismatic" in plan["error"]


def test_a_mesh_without_vertices_is_a_clear_error():
    with pytest.raises(ValueError, match="vertices"):
        plan_prismatic(None)


def test_snap_keeps_a_contour_when_the_area_would_move():
    assert accept_snap(100.0, 104.0) is True
    assert accept_snap(100.0, 120.0) is False


def test_low_res_demo_parts_build_one_valid_solid():
    from meshsolid.prismatic import PrismaticError, build_prismatic
    from meshsolid.occ_util import check
    for family in FAMILIES:
        part = generate(family, seed=0, variant=0, noise=0.02, tilt_deg=3.0, resolution="low")
        built = build_prismatic(part["mesh"], tol=0.5)
        assert built.ok and built.method == "prismatic"
        assert check(built.shape)
        assert built.volume > 0
        assert built.features_kept


def test_a_dome_falls_back_to_the_existing_path(tmp_path):
    from meshsolid.demo_parts import fast_params
    from meshsolid.pipeline import run
    part = generate("domed_cover", seed=0, variant=0, noise=0.0, tilt_deg=0.0, resolution="low")
    params = fast_params()
    params.builder = "prismatic"
    params.time_budget_s = 45
    stl = tmp_path / "dome.stl"
    part["mesh"].export(stl)
    rep, *_ = run(str(stl), str(tmp_path / "dome.step"), str(tmp_path / "dome.report.json"), params)
    assert rep["build_plan"]["prismatic"] is False
    assert "not prismatic" in rep["prismatic_error"]
    assert any("auto path" in note for note in rep.get("warnings") or [])


def test_a_dome_build_explains_itself():
    from meshsolid.prismatic import PrismaticError, build_prismatic
    part = generate("domed_cover", seed=0, variant=0, noise=0.02, tilt_deg=3.0, resolution="low")
    with pytest.raises(PrismaticError, match="not prismatic"):
        build_prismatic(part["mesh"])


def test_scorer_reads_feature_recall_from_the_plan():
    from meshsolid.demo_parts import _feature_recall
    part = generate("lever", seed=0, variant=0, noise=0.02, tilt_deg=3.0, resolution="low")
    plan = plan_prismatic(part["mesh"])
    assert _feature_recall(part, {"build_plan": plan}) >= 0.9
    assert _feature_recall(part, {}) is None


def test_equal_radii_become_one_pattern():
    holes = [{"kind": "hole", "radius_mm": 2.2}, {"kind": "hole", "radius_mm": 2.3},
             {"kind": "hole", "radius_mm": 6.0}]
    patterns = group_patterns(holes, "hole")
    assert patterns == [{"kind": "hole", "count": 2, "radius_mm": 2.25}]
