"""GENERIC acceptance-gate profile and the basic.stl L-section end-to-end regression."""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from scripts import universal_auto_solid_gate as uag

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "universal_auto_solid_gate.py"
BASIC_SHA256 = "551a766c4bc1cd66f8d2a55b5fe325ac02009adc5adfcddbf67eb723289998fc"
BASIC_DEFAULT = Path("/workspace/lb/scans_in/basic.stl")

# The same synthetic 25 x 25 x 50 mm L-section extrusion (20 triangles, 11,250 mm3), used when the
# original basic.stl is not present on this machine. No STL or STEP file is stored in the repository.
_VERTICES = [(5, 5, 50), (5, 5, 0), (5, 25, 50), (5, 25, 0), (0, 25, 50), (0, 25, 0),
             (25, 5, 0), (25, 5, 50), (0, 0, 0), (0, 0, 50), (25, 0, 0), (25, 0, 50)]
_TRIANGLES = [(0, 1, 2), (2, 1, 3), (2, 3, 4), (4, 3, 5), (1, 0, 6), (6, 0, 7), (8, 9, 5),
              (5, 9, 4), (6, 10, 1), (1, 10, 8), (1, 8, 5), (5, 3, 1), (11, 10, 7),
              (7, 10, 6), (4, 9, 0), (0, 9, 11), (0, 11, 7), (0, 2, 4), (11, 9, 10), (10, 9, 8)]


def _write_basic(path):
    data = [b"synthetic basic L-section".ljust(80, b" "), struct.pack("<I", len(_TRIANGLES))]
    for tri in _TRIANGLES:
        a, b, c = (np.asarray(_VERTICES[i], dtype=float) for i in tri)
        n = np.cross(b - a, c - a)
        n = n / np.linalg.norm(n)
        data.append(struct.pack("<12fH", *n, *a, *b, *c, 0))
    path.write_bytes(b"".join(data))


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@pytest.fixture(scope="module")
def basic_build(tmp_path_factory):
    root = tmp_path_factory.mktemp("basic_regression")
    inp = root / "input"
    out = root / "output"
    inp.mkdir()
    out.mkdir()
    scan = inp / "basic.stl"
    explicit = os.environ.get("MESHSOLID_BASIC_STL")
    source = Path(explicit) if explicit else BASIC_DEFAULT
    if explicit or source.is_file():
        assert source.is_file(), f"basic.stl not found: {source}"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == BASIC_SHA256
        shutil.copyfile(source, scan)
        assert scan.read_bytes() == source.read_bytes()
    else:
        _write_basic(scan)
    step = out / "basic.step"
    report = out / "basic.json"
    assert out not in scan.parents
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "meshsolid", str(scan), "-o", str(step), "--report", str(report)],
        cwd=str(ROOT), env=_env(), capture_output=True, text=True, timeout=300,
    )
    runtime = time.monotonic() - t0
    assert proc.returncode == 0, (proc.stdout[-3000:] + "\n" + proc.stderr[-3000:])
    assert step.is_file() and report.is_file()
    return {"root": root, "scan": scan, "step": step, "report": report, "runtime": runtime}


def _run_gate(build, name, extra=(), relative=False):
    report = json.loads(build["report"].read_text(encoding="utf-8"))
    build_stage = (report.get("stages") or {}).get("build") or {}
    frac = build_stage.get("kept_as_triangles_area_frac")
    if frac is None:
        frac = (build_stage.get("sew_fallback") or {}).get("kept_as_triangles_area_frac", 0.0)

    def p(key):
        path = build[key]
        return os.path.relpath(path, build["root"]) if relative else str(path)

    js = build["root"] / f"{name}.json"
    cmd = [sys.executable, str(GATE), *extra,
           "--scan", p("scan"), "--step", p("step"), "--report", p("report"),
           "--runtime-s", f"{build['runtime']:.2f}",
           "--kept-as-triangles-area-frac", str(float(frac or 0.0)),
           "--expected-volume-mm3", "11250", "--json-out", str(js)]
    proc = subprocess.run(cmd, cwd=str(build["root"]), env=_env(), capture_output=True, text=True, timeout=300)
    data = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else None
    return proc, data


def _assert_basic(proc, data):
    assert proc.returncode == 0, proc.stdout[-3000:] + "\n" + proc.stderr[-3000:]
    assert data["exit_code"] == 0
    row = data["rows"][0]
    assert row["status"] == "pass", row["reasons"]
    assert row["part"] == "GENERIC"
    assert row["readback_ok"] is True
    assert row["valid_solid"] is True
    assert row["n_solids"] == 1
    assert row["n_faces"] == 8
    assert abs(row["volume_mm3"] - 11250.0) / 11250.0 * 100.0 <= 0.1
    assert row["round_trip_status"] == "measured"
    assert row["round_trip_drift_pct"] <= 0.1
    return row


def test_basic_stl_cli_passes_generic_gate(basic_build):
    proc, data = _run_gate(basic_build, "gate_generic", ["--part", "GENERIC"])
    row = _assert_basic(proc, data)
    assert row["profile"] == "GENERIC"
    assert data["profile"] == "GENERIC"
    assert "falling back" not in proc.stderr


def test_basic_stl_omitted_part_falls_back_to_generic(basic_build):
    proc, data = _run_gate(basic_build, "gate_omitted", relative=True)
    row = _assert_basic(proc, data)
    assert row["profile"] == "GENERIC (fallback)"
    assert data["profile"] == "GENERIC (fallback)"
    assert "WARNING: --part omitted; falling back to profile: GENERIC (fallback)" in proc.stderr
    assert row["scan_path"] == str(basic_build["scan"])
    assert row["step_path"] == str(basic_build["step"])
    assert row["round_trip_report"] == str(basic_build["report"])


def _good(**over):
    m = {
        "readback_ok": True, "valid_solid": True, "n_solids": 1, "vol_drift_pct": 0.0,
        "round_trip_drift_pct": 0.0, "wrong_way_wires": 0, "n_faces": 8, "step_mb": 0.02,
        "runtime_s": 1.0, "rms_mm": 0.005, "p95_mm": 0.01, "within_005_pct": 100.0,
        "unsupported_area_frac": 0.0, "scan_noise_rms_mm": 0.004,
        "kept_as_triangles_area_frac": 0.0, "kept_as_triangles_by_zone": {},
    }
    m.update(over)
    return m


def test_generic_defaults():
    g = uag.get_part_gate("generic")
    assert g["part"] == "GENERIC"
    assert (g["max_rms_mm"], g["min_within_005_pct"]) == (0.030, 95.0)
    assert (g["max_faces"], g["max_step_mb"]) == (400, 15.0)
    assert (g["max_runtime_s"], g["max_tri_fallback_frac"], g["max_vol_drift_pct"]) == (300.0, 0.02, 0.1)


@pytest.mark.parametrize("over", [
    {},
    {"vol_drift_pct": 0.1, "round_trip_drift_pct": 0.1},
    {"rms_mm": 0.030, "within_005_pct": 95.0},
    {"n_faces": 400, "step_mb": 15.0, "runtime_s": 300.0},
    {"kept_as_triangles_area_frac": 0.0199},
    {"mesh_volume_delta_pct": -1.5},
])
def test_generic_accepts_within_limits(over):
    r = uag.evaluate_part_gate("GENERIC", _good(**over))
    assert r["status"] == "pass", r["reasons"]
    if "mesh_volume_delta_pct" in over:
        assert any(w.startswith("mesh_volume_delta:") for w in r["warnings"])


@pytest.mark.parametrize("over,prefix", [
    ({"readback_ok": False}, "readback:"),
    ({"valid_solid": False}, "valid_solid:"),
    ({"n_solids": 0}, "n_solids:"),
    ({"n_solids": 2}, "n_solids:"),
    ({"vol_drift_pct": 0.1001}, "vol_drift:"),
    ({"round_trip_drift_pct": -0.1001}, "round_trip_drift:"),
    ({"mesh_volume_delta_pct": -1.5, "mesh_volume_cap_pct": 0.25}, "mesh_volume_cap:"),
    ({"kept_as_triangles_area_frac": 0.02}, "tri_fallback:"),
    ({"runtime_s": 300.1}, "runtime:"),
    ({"rms_mm": 0.0301}, "rms:"),
    ({"within_005_pct": 94.9}, "within_005:"),
    ({"n_faces": 401}, "payload:"),
    ({"step_mb": 15.01}, "payload:"),
])
def test_generic_rejects_outside_limits(over, prefix):
    r = uag.evaluate_part_gate("GENERIC", _good(**over))
    assert r["status"] == "fail"
    assert any(x.startswith(prefix) for x in r["fail_reasons"]), r["fail_reasons"]


@pytest.fixture
def readback(monkeypatch):
    """Fast read-back stub for CLI selection and override tests; geometry tests above run the real CLI."""
    rec = {"readback_ok": True, "valid_solid": True, "n_solids": 1, "wrong_way_wires": 0,
           "n_faces": 8, "step_file_bytes": 20000, "volume_mm3": 11250.0}
    monkeypatch.setattr(uag, "verify_step_readback", lambda path: dict(rec))
    return rec


@pytest.mark.parametrize("part_args", [[], ["--part", "BASIC_L"], ["--part", ""]])
def test_cli_fallback_is_recorded(monkeypatch, tmp_path, capsys, part_args):
    calls = []

    def fake(part, scan, step, **kw):
        calls.append((part, scan, step, kw))
        return uag.evaluate_part_gate(part, _good())

    monkeypatch.setattr(uag, "measure_step_against_mesh", fake)
    monkeypatch.chdir(tmp_path)
    rc = uag.main([*part_args, "--scan", "in/a.stl", "--step", "out/a.step", "--report", "out/a.json",
                   "--json-out", str(tmp_path / "gate.json")])
    assert rc == 0
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["profile"] == "GENERIC (fallback)"
    assert data["rows"][0]["profile"] == "GENERIC (fallback)"
    assert data["rows"][0]["requested_part"] == (part_args[1] if part_args else None)
    assert "falling back to profile: GENERIC (fallback)" in capsys.readouterr().err
    part, scan, step, kw = calls[0]
    assert part == "GENERIC"
    assert scan == str(tmp_path / "in" / "a.stl")
    assert step == str(tmp_path / "out" / "a.step")
    assert kw["report_path"] == str(tmp_path / "out" / "a.json")


def test_cli_cap_overrides_apply_to_generic_only(readback, tmp_path, capsys):
    js = tmp_path / "gate.json"
    common = ["--scan", str(tmp_path / "a.stl"), "--step", str(tmp_path / "a.step"), "--json-out", str(js)]
    uag.main(["--part", "GENERIC", *common, "--max-faces", "500", "--max-step-mb", "20"])
    row = json.loads(js.read_text())["rows"][0]
    assert (row["gate"]["max_faces"], row["gate"]["max_step_mb"]) == (500, 20.0)

    rc = uag.main(["--part", "GENERIC", *common, "--max-faces", "7", "--max-step-mb", "0.01"])
    row = json.loads(js.read_text())["rows"][0]
    assert rc == 1
    assert sum(x.startswith("payload:") for x in row["fail_reasons"]) == 2
    assert uag.get_part_gate("GENERIC")["max_faces"] == 400

    with pytest.raises(SystemExit) as exc:
        uag.main(["--part", "LIGHT_BRACKET", *common, "--max-faces", "500"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        uag.main(["--part", "GENERIC", *common, "--max-step-mb", "0"])
    assert exc.value.code == 2
    capsys.readouterr()

    uag.main(["--part", "light_bracket", *common])
    data = json.loads(js.read_text())
    assert "profile" not in data and "profile" not in data["rows"][0]
    assert data["rows"][0]["part"] == "LIGHT_BRACKET"
    assert "falling back" not in capsys.readouterr().err


def test_manifest_unknown_part_falls_back(readback, tmp_path, capsys):
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps([
        {"part": "LIGHT_BRACKET", "scan": "a.stl", "step": "a.step"},
        {"scan": "a.stl", "step": "a.step", "report": "a.json"},
    ]))
    js = tmp_path / "gate.json"
    uag.main(["--manifest", str(man), "--json-out", str(js)])
    data = json.loads(js.read_text())
    assert data["rows"][0]["part"] == "LIGHT_BRACKET"
    assert "profile" not in data["rows"][0]
    assert data["rows"][1]["profile"] == "GENERIC (fallback)"
    assert data["profile"] == "mixed"
    assert "falling back" in capsys.readouterr().err
