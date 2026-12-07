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


def test_equal_radii_become_one_pattern():
    holes = [{"kind": "hole", "radius_mm": 2.2}, {"kind": "hole", "radius_mm": 2.3},
             {"kind": "hole", "radius_mm": 6.0}]
    patterns = group_patterns(holes, "hole")
    assert patterns == [{"kind": "hole", "count": 2, "radius_mm": 2.25}]
