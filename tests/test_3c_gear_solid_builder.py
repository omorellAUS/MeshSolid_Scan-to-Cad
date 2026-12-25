"""Stage 3C (2.1.0) PR 5 regression tests:
- Parametric OCC spur & helical closed TopAbs_SOLID gear builder
- Root-fillet transition, bore + rectangular keyway cutouts
- GearSolidSpec.from_parametric_handoff round-trip (PINION_A)
- Quarantine fallback via hybrid_export (silent_drops == 0, parametric_handoff preserved,
  and STEP export round-trip).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepCheck import BRepCheck_Analyzer

from meshsolid import occ_util as U
from meshsolid.gear_gate import evaluate_gear_gate
from meshsolid.gear_solid_builder import (
    GEAR_BUILD_ORDER,
    GEAR_BUILDER_SCHEMA_VERSION,
    GearSolidResult,
    GearSolidSpec,
    build_gear_solid,
    theoretical_bore_keyway_volume,
)
from meshsolid.pipeline import Params
from meshsolid.solid_check import assess_shape


# ---------------------------------------------------------------------------
# 1. Closed spur gear solids across multiple tooth counts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tooth_count,module_mm,face_width_mm", [
    (12, 2.0, 10.0),
    (18, 1.5, 12.0),
    (24, 2.5, 15.0),
])
def test_spur_gear_closed_solid_across_tooth_counts(tooth_count, module_mm, face_width_mm):
    spec = GearSolidSpec(
        tooth_count=tooth_count,
        module_mm=module_mm,
        pressure_angle_deg=20.0,
        face_width_mm=face_width_mm,
        helix_angle_deg=0.0,
        hand="spur",
    )
    res = build_gear_solid(spec)
    assert isinstance(res, GearSolidResult)
    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert assess_shape(res.shape)["valid_solid"] is True
    assert res.free_edges == 0
    assert res.fallback_triggered is False
    assert res.fallback_reason is None
    assert res.feature_order == ["gear_body"]

    # Exact pitch, tip, root diameters
    expected_pitch = tooth_count * module_mm
    assert res.pitch_diameter_mm == pytest.approx(expected_pitch, rel=1e-6)
    assert res.tip_diameter_mm == pytest.approx(expected_pitch + 2.0 * module_mm, rel=1e-6)
    assert res.root_diameter_mm == pytest.approx(expected_pitch - 2.5 * module_mm, rel=1e-6)
    assert res.effective_root_fillet_radius_mm > 0.0

    # Volume equals 2D profile area * face_width
    assert res.volume > 0.0
    assert res.volume == pytest.approx(res.profile_area_mm2 * face_width_mm, rel=1e-3)

    # Zero silent drops in hybrid_export accounting
    hyb = res.hybrid_export
    assert hyb["silent_drops"] == 0
    assert hyb["status"] == "solids_only"
    assert hyb["exported_solids_count"] == 1
    assert hyb["input_faces"] == hyb["exported_faces"] + hyb["quarantined_faces"]
    json.dumps(res.to_dict())


# ---------------------------------------------------------------------------
# 2. Closed helical gear solids (right & left hand)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hand,helix_angle_deg", [
    ("right", 15.0),
    ("left", 20.0),
])
def test_helical_gear_closed_solid_right_and_left_hand(hand, helix_angle_deg):
    spec = GearSolidSpec(
        tooth_count=16,
        module_mm=2.0,
        pressure_angle_deg=20.0,
        face_width_mm=14.0,
        helix_angle_deg=helix_angle_deg,
        hand=hand,
    )
    res = build_gear_solid(spec)
    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert assess_shape(res.shape)["valid_solid"] is True
    assert res.free_edges == 0
    assert res.fallback_triggered is False
    assert res.volume > 0.0

    # By Cavalieri's principle, helical volume == transverse profile area * face_width
    expected_vol = res.profile_area_mm2 * spec.face_width_mm
    assert res.volume == pytest.approx(expected_vol, rel=5e-3)
    assert res.hybrid_export["silent_drops"] == 0
    assert res.hybrid_export["status"] == "solids_only"


# ---------------------------------------------------------------------------
# 3. Bore + rectangular keyway cutout (deterministic order + exact volume)
# ---------------------------------------------------------------------------

def test_bore_and_keyway_cutout_exact_volume_reduction():
    base_spec = GearSolidSpec(
        tooth_count=20,
        module_mm=2.0,
        pressure_angle_deg=20.0,
        face_width_mm=12.0,
        helix_angle_deg=0.0,
        hand="spur",
    )
    bore_kw_spec = GearSolidSpec(
        tooth_count=20,
        module_mm=2.0,
        pressure_angle_deg=20.0,
        face_width_mm=12.0,
        helix_angle_deg=0.0,
        hand="spur",
        bore_diameter_mm=14.0,
        keyway_width_mm=5.0,
        keyway_depth_mm=2.3,
    )
    res_base = build_gear_solid(base_spec)
    res_cut = build_gear_solid(bore_kw_spec)

    assert res_base.valid_solid is True
    assert res_cut.valid_solid is True
    assert BRepCheck_Analyzer(res_cut.shape).IsValid()
    assert res_cut.free_edges == 0
    assert res_cut.fallback_triggered is False
    assert tuple(res_cut.feature_order) == GEAR_BUILD_ORDER

    expected_removed = theoretical_bore_keyway_volume(bore_kw_spec)
    actual_removed = res_base.volume - res_cut.volume
    assert expected_removed > 0.0
    assert actual_removed == pytest.approx(expected_removed, rel=2e-3)
    assert res_cut.hybrid_export["silent_drops"] == 0


# ---------------------------------------------------------------------------
# 4. GearSolidSpec.from_parametric_handoff round-trip (PINION_A)
# ---------------------------------------------------------------------------

def test_from_parametric_handoff_pinion_a_round_trip():
    pinion_meta = {
        "detected": True,
        "teeth": 14,
        "hand": "right",
        "face_width_mm": 28.5,
        "bore_diameter_mm": 22.0,
        "snapped": {
            "normal_module": 2.5,
            "pitch_diameter": 36.12,
            "normal_pressure_angle_deg": 20.0,
            "root_fillet_radius": 0.625,
        },
    }
    gate_res = evaluate_gear_gate(
        np.full(50, 0.06),
        np.full(50, 0.12),
        gear_meta=pinion_meta,
        accuracy="machined",
    )
    assert gate_res["recommended_action"] == "handoff_parametric"

    # Accepts both the parametric_handoff sub-dict and the full gear_gate report
    spec_from_sub = GearSolidSpec.from_parametric_handoff(gate_res["parametric_handoff"])
    spec_from_full = GearSolidSpec.from_parametric_handoff(gate_res)
    assert spec_from_sub == spec_from_full

    assert spec_from_sub.tooth_count == 14
    assert spec_from_sub.module_mm == pytest.approx(2.5)
    assert spec_from_sub.pitch_diameter_mm == pytest.approx(36.12, rel=1e-3)
    assert spec_from_sub.bore_diameter_mm == pytest.approx(22.0)
    assert spec_from_sub.face_width_mm == pytest.approx(28.5)
    assert spec_from_sub.hand == "right"
    assert spec_from_sub.is_helical is True
    assert spec_from_sub.helix_angle_deg == pytest.approx(
        math.degrees(math.acos(35.0 / 36.12)), rel=1e-3
    )

    res = build_gear_solid(spec_from_sub)
    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.free_edges == 0
    assert res.fallback_triggered is False
    assert res.feature_order == ["gear_body", "bore_cut"]
    assert res.hybrid_export["silent_drops"] == 0


# ---------------------------------------------------------------------------
# 5. Forced failure quarantine fallback + hybrid_export + STEP round-trip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage,expected_reason", [
    ("gear_body", "gear_tooth_build_failed"),
    ("bore_cut", "gear_boolean_cut_failed"),
])
def test_forced_failure_quarantine_fallback_and_step_round_trip(
    tmp_path: Path, stage: str, expected_reason: str
):
    spec = GearSolidSpec(
        tooth_count=16,
        module_mm=2.0,
        pressure_angle_deg=20.0,
        face_width_mm=10.0,
        helix_angle_deg=0.0,
        hand="spur",
        bore_diameter_mm=10.0,
        keyway_width_mm=4.0,
        keyway_depth_mm=1.8,
    )
    out_stem = tmp_path / f"gear_quarantine_{stage}"
    res = build_gear_solid(spec, out_stem=out_stem, force_failure_stage=stage)

    # Preserved base solid is still a valid closed TopAbs_SOLID
    assert res.valid_solid is True
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert assess_shape(res.shape)["valid_solid"] is True
    assert res.free_edges == 0
    assert res.volume > 0.0

    # Fallback & quarantine accounting
    assert res.fallback_triggered is True
    assert res.fallback_reason == expected_reason

    hyb = res.hybrid_export
    assert hyb["status"] == "hybrid_partial"
    assert hyb["exported_solids_count"] == 1
    assert hyb["quarantined_shells_count"] >= 1
    assert hyb["silent_drops"] == 0
    assert hyb["input_faces"] == hyb["exported_faces"] + hyb["quarantined_faces"]
    assert len(hyb["quarantined_regions"]) >= 1
    assert all(r.get("gear_failure_reason") == expected_reason for r in hyb["quarantined_regions"])

    # parametric_handoff metadata preserved verbatim
    ho = res.parametric_handoff
    assert ho["required"] is True
    assert ho["reason"] == expected_reason
    assert ho["tooth_count"] == 16
    assert ho["module_mm"] == pytest.approx(2.0)
    assert ho["pitch_diameter_mm"] == pytest.approx(32.0)
    assert ho["bore_diameter_mm"] == pytest.approx(10.0)
    assert ho["pressure_angle_deg"] == pytest.approx(20.0)
    assert ho["face_width_mm"] == pytest.approx(10.0)
    assert ho["hand"] == "spur"

    # STEP export round-trip for both preserved solid and quarantined shell
    sol_step = Path(hyb["artifacts"]["hybrid_solids_step"])
    q_step = Path(hyb["artifacts"]["quarantined_shells_step"])
    assert sol_step.exists() and sol_step.stat().st_size > 0
    assert q_step.exists() and q_step.stat().st_size > 0

    reloaded_solid = U.read_step(sol_step)
    assert assess_shape(reloaded_solid)["valid_solid"] is True
    reloaded_q = U.read_step(q_step)
    assert reloaded_q is not None

    # JSON-serializable summary
    d = res.to_dict()
    assert d["schema"] == GEAR_BUILDER_SCHEMA_VERSION
    json.dumps(d)


def test_oversize_bore_triggers_boolean_quarantine_preserving_gear_solid():
    spec = GearSolidSpec(
        tooth_count=12,
        module_mm=2.0,
        face_width_mm=10.0,
        hand="spur",
        bore_diameter_mm=22.0,  # root diameter is 19.0 mm -> breaches wall
    )
    res = build_gear_solid(spec)
    assert res.valid_solid is True
    assert res.free_edges == 0
    assert res.fallback_triggered is True
    assert res.fallback_reason == "gear_boolean_cut_failed"
    assert res.hybrid_export["silent_drops"] == 0
    assert res.hybrid_export["quarantined_shells_count"] == 1
    assert res.parametric_handoff["required"] is True


def test_spec_validation_and_default_crease_denoise_guard():
    assert Params().crease_denoise == "off"
    with pytest.raises(ValueError):
        GearSolidSpec(tooth_count=4, module_mm=2.0)
    with pytest.raises(ValueError):
        GearSolidSpec(tooth_count=12, module_mm=-1.0)
    with pytest.raises(ValueError):
        GearSolidSpec(tooth_count=12, module_mm=2.0, helix_angle_deg=15.0, hand="spur")
