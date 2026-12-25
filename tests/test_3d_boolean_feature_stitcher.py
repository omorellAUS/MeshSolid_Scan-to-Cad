"""Stage 3D PR 6 regression tests for meshsolid.boolean_feature_stitcher."""
from __future__ import annotations

import json
import math
from pathlib import Path
from unittest import mock

import pytest
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape

from meshsolid import boolean_feature_stitcher as bfs
from meshsolid import occ_util as U
from meshsolid.boolean_feature_stitcher import (
    CANONICAL_FEATURE_ORDER,
    FEATURE_STAGE_PRIORITIES,
    PRIORITY_BASE_SOLID,
    PRIORITY_BORES_KEYWAYS,
    PRIORITY_CHAMFERS_FILLETS,
    PRIORITY_PADS_BOSSES_RIBS,
    BooleanFeatureOp,
    stitch_boolean_features,
)
from meshsolid.gear_solid_builder import GearSolidSpec, build_gear_solid
from meshsolid.pipeline import Params


def _make_box(x0: float, y0: float, z0: float, dx: float, dy: float, dz: float):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), dx, dy, dz).Shape()


def _make_cyl(
    x: float,
    y: float,
    z: float,
    radius: float,
    height: float,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
):
    ax = gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*axis))
    return BRepPrimAPI_MakeCylinder(ax, radius, height).Shape()


def test_default_crease_denoise_remains_off():
    assert Params().crease_denoise == "off"


def test_canonical_stage_priority_constants():
    assert (
        PRIORITY_BASE_SOLID
        < PRIORITY_PADS_BOSSES_RIBS
        < PRIORITY_BORES_KEYWAYS
        < PRIORITY_CHAMFERS_FILLETS
    )
    assert CANONICAL_FEATURE_ORDER == ("base_solid", "pads_bosses_ribs", "bores_keyways", "chamfers_fillets")
    assert [FEATURE_STAGE_PRIORITIES[s] for s in CANONICAL_FEATURE_ORDER] == [0, 10, 20, 30]


def test_multi_feature_bracket_deterministic_stitch():
    # Base plate: [0, 60] x [0, 40] x [0, 10] -> vol = 24000
    base = _make_box(0.0, 0.0, 0.0, 60.0, 40.0, 10.0)
    # Rib fused on top: [20, 40] x [15, 25] x [10, 22] -> +2400 (overlaps 1 mm into base)
    rib = _make_box(20.0, 15.0, 9.0, 20.0, 10.0, 13.0)
    # Two through-holes of radius 4 mm through plate (z: -2..12) -> -2 * pi * 16 * 10
    hole_a = _make_cyl(10.0, 20.0, -2.0, 4.0, 14.0)
    hole_b = _make_cyl(50.0, 20.0, -2.0, 4.0, 14.0)
    # Bounding trim common: [0, 56] x [0, 40] x [0, 25] -> removes x in [56, 60] (4 * 40 * 10 = 1600)
    trim_box = _make_box(0.0, 0.0, 0.0, 56.0, 40.0, 25.0)

    # Pass features out of canonical stage order to verify deterministic sorting
    ops = [
        BooleanFeatureOp("trim_end", "common", trim_box, stage="chamfers_fillets", region_id=4),
        BooleanFeatureOp("hole_a", "cut", hole_a, stage="bores_keyways", region_id=2),
        BooleanFeatureOp("hole_b", "cut", hole_b, stage="bores_keyways", region_id=3),
        BooleanFeatureOp("center_rib", "fuse", rib, stage="pads_bosses_ribs", region_id=1),
    ]

    res = stitch_boolean_features(base, ops)

    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.free_edges == 0
    assert res.fallback_triggered is False
    assert res.quarantined_features == []
    assert res.applied_features == ["center_rib", "hole_a", "hole_b", "trim_end"]
    assert [r.name for r in res.step_records] == ["center_rib", "hole_a", "hole_b", "trim_end"]
    assert all(r.applied and r.valid_after and r.free_edges_after == 0 for r in res.step_records)

    expected_vol = 24000.0 + 2400.0 - 2.0 * (math.pi * 16.0 * 10.0) - 1600.0
    assert math.isclose(res.volume, expected_vol, rel_tol=1e-4, abs_tol=0.05)
    assert res.hybrid_export["silent_drops"] == 0
    assert res.hybrid_export["exported_solids_count"] == 1
    assert res.hybrid_export["status"] == "solids_only"
    assert res.stage3a_taxonomy["failure_stage"] == "none"

    # JSON serializability check
    payload = json.dumps(res.to_dict())
    assert "center_rib" in payload


def test_cross_module_gear_shaft_and_cross_pin_stitch():
    spec = GearSolidSpec(
        tooth_count=14,
        module_mm=2.0,
        face_width_mm=12.0,
        bore_diameter_mm=0.0,
    )
    gear_res = build_gear_solid(spec)
    assert gear_res.valid_solid is True

    # Fuse coaxial shaft hub extending above gear (z: 2..26, r=7 mm) and cut a cross-pin hole
    shaft_hub = _make_cyl(0.0, 0.0, 2.0, 7.0, 24.0)
    cross_pin = _make_cyl(-12.0, 0.0, 20.0, 2.0, 24.0, axis=(1.0, 0.0, 0.0))

    res = stitch_boolean_features(
        gear_res.shape,
        [
            BooleanFeatureOp("coaxial_shaft", "fuse", shaft_hub, stage="pads_bosses_ribs", region_id=101),
            BooleanFeatureOp("cross_pin_hole", "cut", cross_pin, stage="bores_keyways", region_id=102),
        ],
        parametric_handoff=gear_res.parametric_handoff,
    )

    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.free_edges == 0
    assert res.fallback_triggered is False
    assert res.applied_features == ["coaxial_shaft", "cross_pin_hole"]
    assert res.hybrid_export["silent_drops"] == 0
    assert res.hybrid_export["exported_solids_count"] == 1
    assert res.stage3a_taxonomy["failure_stage"] == "none"
    assert res.parametric_handoff == gear_res.parametric_handoff
    assert res.volume > gear_res.volume


def test_fuzzy_tolerance_ladder_recovers_near_coincident_seam():
    # Two boxes separated by a 2e-4 mm seam:
    # fuzz=0.0 and fuzz=1e-4 produce 2 disjoint solids (invalid); fuzz=1e-3 snaps them into 1 solid.
    base = _make_box(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
    near_boss = _make_box(10.0002, 0.0, 0.0, 10.0, 10.0, 10.0)

    res = stitch_boolean_features(
        base,
        [
            BooleanFeatureOp(
                "near_coincident_boss",
                "fuse",
                near_boss,
                stage="pads_bosses_ribs",
                fuzzy_ladder=(0.0, 1e-4, 1e-3),
            )
        ],
    )

    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.free_edges == 0
    assert res.fallback_triggered is False
    assert res.step_records[0].applied is True
    assert res.step_records[0].fuzzy_used == pytest.approx(1e-3)
    assert math.isclose(res.volume, 2000.0, rel_tol=1e-3, abs_tol=0.5)
    assert res.hybrid_export["silent_drops"] == 0


def test_rollback_and_quarantine_preserves_handoff_and_step(tmp_path: Path):
    base = _make_box(0.0, 0.0, 0.0, 30.0, 30.0, 10.0)
    good_hole = _make_cyl(10.0, 15.0, -2.0, 3.0, 14.0)
    # Tool that splits the solid completely in half -> n_solids == 2 -> fails validation -> rollback
    splitting_slot = _make_box(14.0, -5.0, -5.0, 2.0, 40.0, 20.0)
    # Normal tool whose cut we will force to raise an exception
    forced_fail_hole = _make_cyl(22.0, 15.0, -2.0, 2.5, 14.0)

    base_handoff = {"family": "bracket_housing", "datum_id": "D1", "required": False}
    slot_handoff = {"feature": "keyway_slot", "width_mm": 2.0, "depth_mm": 10.0}
    hole_handoff = {"feature": "pin_bore", "diameter_mm": 5.0}

    real_cut = bfs.BRepAlgoAPI_Cut

    def flaky_cut(a, b):
        if b is forced_fail_hole:
            raise RuntimeError("simulated_occ_cut_crash")
        return real_cut(a, b)

    out_stem = tmp_path / "stitch_quarantine"
    with mock.patch.object(bfs, "BRepAlgoAPI_Cut", side_effect=flaky_cut):
        res = stitch_boolean_features(
            base,
            [
                BooleanFeatureOp("good_hole", "cut", good_hole, priority=1, region_id=10),
                BooleanFeatureOp(
                    "splitting_slot",
                    "cut",
                    splitting_slot,
                    priority=2,
                    region_id=20,
                    parametric_handoff=slot_handoff,
                ),
                BooleanFeatureOp(
                    "forced_crash_hole",
                    "cut",
                    forced_fail_hole,
                    priority=3,
                    region_id=30,
                    parametric_handoff=hole_handoff,
                ),
            ],
            out_stem=out_stem,
            parametric_handoff=base_handoff,
        )

    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.free_edges == 0
    assert res.fallback_triggered is True
    assert res.applied_features == ["good_hole"]
    assert [q["name"] for q in res.quarantined_features] == ["splitting_slot", "forced_crash_hole"]
    assert "simulated_occ_cut_crash" in res.quarantined_features[1]["reason"]
    assert res.quarantined_features[0]["parametric_handoff"] == slot_handoff
    assert res.quarantined_features[1]["parametric_handoff"] == hole_handoff
    assert res.parametric_handoff is not None
    assert res.parametric_handoff["family"] == "bracket_housing"
    assert res.parametric_handoff["quarantined_feature_handoffs"]["splitting_slot"] == slot_handoff
    assert res.parametric_handoff["quarantined_feature_handoffs"]["forced_crash_hole"] == hole_handoff

    # Volume must equal base minus good_hole only (rolled back cleanly from failed steps)
    expected_vol = 9000.0 - (math.pi * 9.0 * 10.0)
    assert math.isclose(res.volume, expected_vol, rel_tol=1e-4, abs_tol=0.05)

    # Zero-silent-drop accounting & taxonomy
    hyb = res.hybrid_export
    assert hyb["silent_drops"] == 0
    assert hyb["exported_solids_count"] == 1
    assert hyb["quarantined_shells_count"] >= 2
    assert hyb["input_faces"] == hyb["exported_faces"] + hyb["quarantined_faces"]
    assert hyb["status"] == "hybrid_partial"
    assert res.stage3a_taxonomy["failure_stage"] == "boolean_cut"

    # STEP round-trip verification of preserved closed solid and quarantined shells
    sol_step = Path(hyb["artifacts"]["hybrid_solids_step"])
    q_step = Path(hyb["artifacts"]["quarantined_shells_step"])
    assert sol_step.exists() and sol_step.stat().st_size > 0
    assert q_step.exists() and q_step.stat().st_size > 0
    reloaded = U.read_step(sol_step)
    assert BRepCheck_Analyzer(reloaded).IsValid()
    assert math.isclose(U.volume(reloaded), expected_vol, rel_tol=1e-3, abs_tol=0.1)


def test_invalid_base_and_unknown_op_or_stage_rejected():
    with pytest.raises(ValueError):
        BooleanFeatureOp("bad_op", "xor", _make_box(0, 0, 0, 5, 5, 5))

    with pytest.raises(ValueError):
        BooleanFeatureOp("bad_stage", "fuse", _make_box(0, 0, 0, 5, 5, 5), stage="unknown_stage")

    with pytest.raises(ValueError):
        stitch_boolean_features(None, [])
