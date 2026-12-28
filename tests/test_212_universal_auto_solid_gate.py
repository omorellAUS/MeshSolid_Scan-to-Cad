"""Stage 2C: four-part Universal Auto-Solid metrology gate harness tests (synthetic only)."""
import csv
import json

import pytest
import trimesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

from meshsolid.occ_util import write_step
from meshsolid.pipeline import Params
from scripts import universal_auto_solid_gate as uag


def _good_metrics(**over):
    m = {
        "readback_ok": True, "valid_solid": True, "n_solids": 1, "vol_drift_pct": 0.0,
        "wrong_way_wires": 0, "n_faces": 6, "step_mb": 0.02, "runtime_s": 1.0,
        "rms_mm": 0.005, "p95_mm": 0.01, "within_005_pct": 100.0, "unsupported_area_frac": 0.0,
        "scan_noise_rms_mm": 0.004, "kept_as_triangles_area_frac": 0.0, "kept_as_triangles_by_zone": {},
    }
    m.update(over)
    return m


@pytest.fixture
def box_pair(tmp_path):
    step = tmp_path / "box.step"
    scan = tmp_path / "box.stl"
    write_step(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), step)
    box = trimesh.creation.box(extents=(10.0, 20.0, 30.0))
    box.apply_translation((5.0, 10.0, 15.0))  # trimesh boxes are centred; OCC MakeBox starts at the origin
    box.export(scan)
    return scan, step


def test_locked_part_profiles():
    lb = uag.get_part_gate("LIGHT_BRACKET")
    s3 = uag.get_part_gate("stage3")
    x2 = uag.get_part_gate("X2B1941")
    sl = uag.get_part_gate("Shoe_Last")
    for g in (lb, s3):
        assert g["max_rms_mm"] == 0.030
        assert g["min_within_005_pct"] == 95.0
    assert (lb["max_faces"], lb["max_step_mb"]) == (100, 3.0)
    assert (s3["max_faces"], s3["max_step_mb"]) == (400, 15.0)
    for g in (x2, sl):
        assert g["max_rms_mm"] == 0.050
        assert g["min_within_005_pct"] is None
        assert g["max_faces"] is None
        assert g["max_step_mb"] is None
    for g in (lb, s3, x2, sl):
        assert g["max_runtime_s"] == 300.0
        assert g["max_tri_fallback_frac"] == 0.02
        assert g["max_vol_drift_pct"] == 0.1
        assert g["max_unsupported_area_frac"] == 0.05
    assert set(uag.PART_GATES) == {"LIGHT_BRACKET", "STAGE3", "x2b1941", "shoe_last"}
    with pytest.raises(KeyError):
        uag.get_part_gate("unknown_part")


def test_clean_metrics_pass():
    for part in uag.PART_GATES:
        r = uag.evaluate_part_gate(part, _good_metrics())
        assert r["status"] == "pass", r["reasons"]
        assert r["reasons"] == []


def test_clean_box_measure_and_cli_pass(box_pair, tmp_path):
    scan, step = box_pair
    row = uag.measure_step_against_mesh("LIGHT_BRACKET", scan, step)
    assert row["status"] == "pass", row["reasons"]
    assert row["readback_ok"] is True
    assert row["n_faces"] == 6
    assert row["rms_mm"] <= 0.030
    assert row["within_005_pct"] >= 95.0

    js = tmp_path / "out" / "gate.json"
    cs = tmp_path / "out" / "gate.csv"
    rc = uag.main(["--part", "LIGHT_BRACKET", "--scan", str(scan), "--step", str(step),
                   "--json-out", str(js), "--csv-out", str(cs)])
    assert rc == 0
    summary = json.loads(js.read_text())
    assert summary["rows"][0]["status"] == "pass"
    assert summary["exit_code"] == 0
    with open(cs, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == list(uag.CSV_COLUMNS)
    assert rows[0]["part"] == "LIGHT_BRACKET"
    assert rows[0]["status"] == "pass"


def test_manifest_cli(box_pair, tmp_path):
    scan, step = box_pair
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps([
        {"part": "STAGE3", "scan": scan.name, "step": step.name, "runtime_s": 2.0},
        {"part": "shoe_last", "scan": str(scan), "step": str(step)},
    ]))
    js = tmp_path / "m.json"
    rc = uag.main(["--manifest", str(man), "--json-out", str(js)])
    assert rc == 0
    summary = json.loads(js.read_text())
    assert [r["status"] for r in summary["rows"]] == ["pass", "pass"]


@pytest.mark.parametrize("part,noise", [("LIGHT_BRACKET", 0.015), ("x2b1941", 0.020)])
def test_noise_floor_is_honest_not_done(part, noise):
    r = uag.evaluate_part_gate(part, _good_metrics(scan_noise_rms_mm=noise))
    assert r["status"] == "not_done"
    assert any(x.startswith("noise_floor:") for x in r["not_done_reasons"])
    assert r["fail_reasons"] == []


def test_noise_floor_cli_exit_2(box_pair, tmp_path):
    scan, step = box_pair
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps([{"part": "LIGHT_BRACKET", "scan": str(scan), "step": str(step),
                                "scan_noise_rms_mm": 0.015}]))
    js = tmp_path / "n.json"
    cs = tmp_path / "n.csv"
    rc = uag.main(["--manifest", str(man), "--json-out", str(js), "--csv-out", str(cs)])
    assert rc == 2
    row = json.loads(js.read_text())["rows"][0]
    assert row["status"] == "not_done"
    assert any(x.startswith("noise_floor:") for x in row["reasons"])
    with open(cs, newline="") as fh:
        assert list(csv.DictReader(fh))[0]["status"] == "not_done"


def test_unsupported_area_is_honest_not_done():
    r = uag.evaluate_part_gate("STAGE3", _good_metrics(unsupported_area_frac=0.12))
    assert r["status"] == "not_done"
    assert any(x.startswith("unsupported_area:") for x in r["not_done_reasons"])


def test_accuracy_miss_with_noise_floor_is_not_done():
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good_metrics(scan_noise_rms_mm=0.015, rms_mm=0.05))
    assert r["status"] == "not_done"


def test_accuracy_miss_without_noise_floor_fails():
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good_metrics(rms_mm=0.05))
    assert r["status"] == "fail"
    r2 = uag.evaluate_part_gate("LIGHT_BRACKET", _good_metrics(within_005_pct=90.0))
    assert r2["status"] == "fail"


@pytest.mark.parametrize("part,over", [
    ("LIGHT_BRACKET", {"n_faces": 101}),
    ("LIGHT_BRACKET", {"step_mb": 3.5}),
    ("STAGE3", {"n_faces": 401}),
    ("shoe_last", {"runtime_s": 301.0}),
])
def test_payload_cap_fails(part, over):
    r = uag.evaluate_part_gate(part, _good_metrics(**over))
    assert r["status"] == "fail"
    assert r["fail_reasons"]


def test_unbounded_parts_ignore_face_and_size_caps():
    r = uag.evaluate_part_gate("x2b1941", _good_metrics(n_faces=5000, step_mb=80.0))
    assert r["status"] == "pass", r["reasons"]


@pytest.mark.parametrize("over", [
    {"kept_as_triangles_area_frac": 0.02},
    {"kept_as_triangles_by_zone": {"datum": 1}},
    {"kept_as_triangles_by_zone": {"bore": 2}},
    {"kept_as_triangles_by_zone": {"Primary_Bore": 1}},
    {"kept_as_triangles_by_zone": {"bore_3": 1}},
])
def test_triangle_fallback_gate_fails(over):
    r = uag.evaluate_part_gate("LIGHT_BRACKET", _good_metrics(**over))
    assert r["status"] == "fail"
    assert any(x.startswith("tri_fallback") for x in r["fail_reasons"])


def test_small_fillet_fallback_allowed():
    r = uag.evaluate_part_gate("LIGHT_BRACKET",
                               _good_metrics(kept_as_triangles_area_frac=0.01,
                                             kept_as_triangles_by_zone={"fillet": 3}))
    assert r["status"] == "pass", r["reasons"]


@pytest.mark.parametrize("over", [
    {"readback_ok": False},
    {"vol_drift_pct": 0.25},
    {"wrong_way_wires": 1},
    {"n_solids": 2},
    {"valid_solid": False},
])
def test_step_readback_failure_fails(over):
    r = uag.evaluate_part_gate("STAGE3", _good_metrics(**over))
    assert r["status"] == "fail"


def test_structural_failure_with_noise_floor_still_fails():
    r = uag.evaluate_part_gate("LIGHT_BRACKET",
                               _good_metrics(scan_noise_rms_mm=0.015, readback_ok=False, n_solids=0))
    assert r["status"] == "fail"
    assert r["fail_reasons"]
    assert any(x.startswith("noise_floor:") for x in r["not_done_reasons"])
    assert any(x.startswith("noise_floor:") for x in r["reasons"])


def test_missing_step_fails_readback(box_pair, tmp_path):
    scan, _step = box_pair
    row = uag.measure_step_against_mesh("LIGHT_BRACKET", scan, tmp_path / "missing.step")
    assert row["status"] == "fail"
    assert row["readback_ok"] is False


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
