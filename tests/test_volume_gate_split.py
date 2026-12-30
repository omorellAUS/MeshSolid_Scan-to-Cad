"""Split volume check: round-trip drift is hard; reference-mesh delta is telemetry unless capped."""
import json

import pytest
import trimesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

from meshsolid.occ_util import write_step
from scripts import universal_auto_solid_gate as uag


def _good(**over):
    m = {
        "readback_ok": True, "valid_solid": True, "n_solids": 1, "vol_drift_pct": 0.0,
        "wrong_way_wires": 0, "n_faces": 6, "step_mb": 0.02, "runtime_s": 1.0,
        "rms_mm": 0.005, "p95_mm": 0.01, "within_005_pct": 100.0, "unsupported_area_frac": 0.0,
        "scan_noise_rms_mm": 0.004, "kept_as_triangles_area_frac": 0.0, "kept_as_triangles_by_zone": {},
    }
    m.update(over)
    return m


def test_injected_vol_drift_still_hard_fails():
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good(vol_drift_pct=0.25))
    assert r["status"] == "fail"
    assert any(x.startswith("vol_drift:") for x in r["fail_reasons"])


def test_round_trip_drift_above_limit_fails():
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good(vol_drift_pct=None, round_trip_drift_pct=0.25))
    assert r["status"] == "fail"
    assert any(x.startswith("round_trip_drift:") for x in r["fail_reasons"])


def test_mesh_volume_delta_is_warning_when_accuracy_passes():
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good(mesh_volume_delta_pct=-0.114426))
    assert r["status"] == "pass", r["reasons"]
    assert any(x.startswith("mesh_volume_delta:") for x in r["warnings"])
    assert not any("mesh_volume" in x for x in r["fail_reasons"])


def test_mesh_volume_cap_fails_only_when_given():
    loose = uag.evaluate_part_gate("LIGHT_BRACKET", _good(mesh_volume_delta_pct=-0.114426))
    assert loose["status"] == "pass"
    under = uag.evaluate_part_gate(
        "LIGHT_BRACKET", _good(mesh_volume_delta_pct=-0.114426, mesh_volume_cap_pct=0.25))
    assert under["status"] == "pass", under["reasons"]
    over = uag.evaluate_part_gate(
        "LIGHT_BRACKET", _good(mesh_volume_delta_pct=-0.30, mesh_volume_cap_pct=0.25))
    assert over["status"] == "fail"
    assert any(x.startswith("mesh_volume_cap:") for x in over["fail_reasons"])


def test_mesh_delta_does_not_rescue_or_replace_accuracy_fail():
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good(rms_mm=0.2, mesh_volume_delta_pct=-0.01))
    assert r["status"] == "fail"
    assert any(x.startswith("rms:") for x in r["fail_reasons"])


@pytest.fixture
def box_pair(tmp_path):
    step = tmp_path / "box.step"
    scan = tmp_path / "box.stl"
    write_step(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), step)
    box = trimesh.creation.box(extents=(10.0, 20.0, 30.0))
    box.apply_translation((5.0, 10.0, 15.0))
    box.export(scan)
    return scan, step


def test_expected_mesh_volume_does_not_fail_readback(box_pair, tmp_path):
    scan, step = box_pair
    report = tmp_path / "box.json"
    report.write_text(json.dumps({
        "step_readback": {
            "expected_volume_mm3": 6000.0,
            "volume_mm3": 6000.0,
            "mesh_volume_mm3": 6060.0,
            "volume_drift_frac": 0.0,
        }
    }), encoding="utf-8")
    row = uag.measure_step_against_mesh(
        "LIGHT_BRACKET", scan, step, expected_volume_mm3=6060.0, report_path=report)
    assert row["readback_ok"] is True
    assert row["round_trip_status"] == "measured"
    assert row["round_trip_drift_pct"] == pytest.approx(0.0)
    assert row["mesh_volume_delta_pct"] == pytest.approx((6000.0 - 6060.0) / 6060.0 * 100.0)
    assert row["status"] == "pass", row["reasons"]
    assert any(x.startswith("mesh_volume_delta:") for x in row["warnings"])


def test_round_trip_from_report_fails_when_serialization_drifts(box_pair, tmp_path):
    scan, step = box_pair
    report = tmp_path / "box.json"
    report.write_text(json.dumps({
        "step_readback": {
            "expected_volume_mm3": 6000.0,
            "volume_mm3": 6060.0,
            "mesh_volume_mm3": 6000.0,
        }
    }), encoding="utf-8")
    row = uag.measure_step_against_mesh("LIGHT_BRACKET", scan, step, report_path=report)
    assert row["status"] == "fail"
    assert any("vol_drift:" in x or "round_trip_drift:" in x for x in row["fail_reasons"])


def test_cli_accepts_new_flags_and_keeps_old(box_pair, tmp_path):
    scan, step = box_pair
    js = tmp_path / "gate.json"
    rc = uag.main([
        "--part", "LIGHT_BRACKET", "--scan", str(scan), "--step", str(step),
        "--expected-volume-mm3", "6060", "--mesh-volume-cap-pct", "0.25",
        "--json-out", str(js),
    ])
    data = json.loads(js.read_text(encoding="utf-8"))
    row = data["rows"][0]
    assert "mesh_volume_delta_pct" in row
    assert "round_trip_status" in row
    assert rc in (0, 1, 2)
