"""MeshSolid 2.0.2. Cases are added per component; this file starts with the fixed gates."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meshsolid.acceptance import annotate_acceptance, describe_gate
from meshsolid.accuracy import (
    CLASSES, GATE_TABLE, RETIRED_MACHINED_RMS_MM, hold_class_limit, normalize_accuracy, resolve_gates,
)
from meshsolid.mesh_source import gates_for_declared_scan
from meshsolid.support_gate import MISSING_MATERIAL_DOC, attach_missing_material, missing_material_pct


def test_fixed_gate_classes_retire_0_009_and_block_blade_scatter():
    assert set(CLASSES) == {"machined", "printed", "organic", "rough_scan"}
    assert RETIRED_MACHINED_RMS_MM == 0.009
    for name, row in GATE_TABLE.items():
        assert row["provisional"] is True
        assert abs(row["rms_mm"] - 0.009) > 1e-6
        assert row["p95_mm"] == pytest.approx(2 * row["rms_mm"])
        assert name in CLASSES
    quiet = resolve_gates("machined", tol=0.006)
    coarse = resolve_gates("machined", tol=1.0)
    assert quiet["rms_limit"] == coarse["rms_limit"] == GATE_TABLE["machined"]["rms_mm"]
    assert abs(quiet["rms_limit"] - 1.5 * 0.006) > 1e-4
    assert quiet["fixed"] is True and quiet["recomputed_from_mesh"] is False
    assert quiet["provisional"] is True
    assert resolve_gates("organic", 0.01)["rms_limit"] == 0.100
    assert resolve_gates("rough_scan", 0.01)["rms_limit"] == 0.250
    assert resolve_gates("printed", 0.01)["rms_limit"] == 0.050
    assert normalize_accuracy("rough-scan") == "rough_scan"
    with pytest.raises(ValueError, match="organic"):
        normalize_accuracy("not-a-class")
    kept, warning = gates_for_declared_scan("scan", quiet, scan_tol=0.2, reason="exact mesh")
    assert kept["rms_limit"] == quiet["rms_limit"]
    assert warning and "not recomputed" in warning
    assert hold_class_limit(True, 0.05, 0.10, quiet["rms_limit"], quiet["p95_limit"]) is False
    assert hold_class_limit(True, 0.01, 0.02, quiet["rms_limit"], quiet["p95_limit"]) is True
    assert hold_class_limit(True, float("nan"), 0.01, quiet["rms_limit"], quiet["p95_limit"]) is False
    acc = {"passed": True}
    annotate_acceptance(acc, accepted=True, rms=0.05, p95=0.10,
                        class_rms=quiet["rms_limit"], class_p95=quiet["p95_limit"],
                        rule="1.5 x the blade-to-blade scatter of the folded side fits")
    assert acc["passed"] is False
    assert "cannot override" in acc["summary"]
    assert acc["secondary_override_blocked"]
    text = (ROOT / "meshsolid" / "impeller_run.py").read_text()
    assert "accept_rms = max(accept_rms, mult * s_rms)" not in text
    assert "hold_class_limit" in text
    summary = describe_gate(False, 0.01, quiet["rms_limit"], "fixed class limit")
    assert "Within the class limit" in summary
    pipe = (ROOT / "meshsolid" / "pipeline.py").read_text()
    assert "hold_class_limit" in pipe
    assert "rejected_by_gate" in pipe


def test_missing_material_pct_is_the_unbacked_solid_percentage():
    assert missing_material_pct(None) is None
    assert missing_material_pct({}) is None
    assert missing_material_pct({"unsupported_pct": "nope"}) is None
    assert missing_material_pct({"unsupported_pct": 1.25}) == 1.25
    rep = {"deviation": {"solid_to_scan_gate": {"unsupported_pct": 0.4, "result": "PASS"}},
           "verdict": {}}
    assert attach_missing_material(rep) == 0.4
    assert rep["missing_material_pct"] == 0.4
    assert rep["deviation"]["missing_material_pct"] == 0.4
    assert rep["verdict"]["missing_material_pct"] == 0.4
    assert "unbacked" in rep["missing_material_definition"]
    assert "unbacked" in MISSING_MATERIAL_DOC
    empty = {}
    attach_missing_material(empty, None)
    assert empty["missing_material_pct"] is None
    with pytest.raises(TypeError):
        attach_missing_material([])
