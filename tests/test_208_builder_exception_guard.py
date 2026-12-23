"""2.0.8 PR A: a builder that raises (or returns no result) must end as a structured
builder_failed report (exit 4), never as an uncaught AttributeError / exception (exit 1)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from meshsolid import pipeline as P
from meshsolid.exitcodes import exit_code

ROOT = Path(__file__).resolve().parents[1]


def _box(tmp_path):
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=[20, 10, 5]).export(stl)
    return stl


def _boom(*_a, **_k):
    raise ValueError("bspline")


def _patch_builder(monkeypatch, builder):
    if builder == "cell":
        import meshsolid.build as B
        monkeypatch.setattr(P, "build_solid", _boom)
        monkeypatch.setattr(B, "build_solid", _boom)
    elif builder == "extrude":
        import meshsolid.extrude as E
        monkeypatch.setattr(E, "build_extrusion", _boom)
    elif builder == "local":
        import meshsolid.build_local as L
        monkeypatch.setattr(P, "build_local", _boom)
        monkeypatch.setattr(L, "build_local", _boom)
    else:
        raise AssertionError(builder)


def _assert_structured_builder_failure(rep, shape, step, report, builder, method):
    assert shape is None
    assert rep["status"] == "failed"
    assert rep["end_reason"] == "builder_failed"
    assert "bspline" in str(rep.get("failure"))
    assert "No STEP written" in str(rep.get("failure"))
    detail = rep.get("failure_detail")
    assert isinstance(detail, dict)
    assert detail.get("stage") == "build" and detail.get("builder") == builder
    assert "bspline" in str(detail.get("reason"))
    attempts = rep["stages"]["build"]["attempts"]
    assert any(a.get("method") == method and not a.get("ok") and "bspline" in str(a.get("reason"))
               for a in attempts), attempts
    assert not step.exists()
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["end_reason"] == "builder_failed"
    assert exit_code(rep) == 4


def test_builder_cell_exception_is_structured_builder_failed(tmp_path, monkeypatch):
    stl = _box(tmp_path)
    step, report = tmp_path / "cell.step", tmp_path / "cell.json"
    _patch_builder(monkeypatch, "cell")
    rep, shape, *_ = P.run(stl, step, report, P.Params(builder="cell"))
    _assert_structured_builder_failure(rep, shape, step, report, "cell", "cell_decomposition")


def test_builder_extrude_exception_is_structured_builder_failed(tmp_path, monkeypatch):
    stl = _box(tmp_path)
    step, report = tmp_path / "extrude.step", tmp_path / "extrude.json"
    _patch_builder(monkeypatch, "extrude")
    rep, shape, *_ = P.run(stl, step, report, P.Params(builder="extrude"))
    _assert_structured_builder_failure(rep, shape, step, report, "extrude", "extrude_profile")


def test_builder_local_exception_is_structured_builder_failed(tmp_path, monkeypatch):
    stl = _box(tmp_path)
    step, report = tmp_path / "local.step", tmp_path / "local.json"
    _patch_builder(monkeypatch, "local")
    rep, shape, *_ = P.run(stl, step, report, P.Params(builder="local"))
    _assert_structured_builder_failure(rep, shape, step, report, "local", "local_trim")


def test_builder_cell_returning_none_is_structured_builder_failed(tmp_path, monkeypatch):
    stl = _box(tmp_path)
    step, report = tmp_path / "none.step", tmp_path / "none.json"
    monkeypatch.setattr(P, "build_solid", lambda *a, **k: None)
    rep, shape, *_ = P.run(stl, step, report, P.Params(builder="cell"))
    assert shape is None
    assert rep["status"] == "failed"
    assert rep["end_reason"] == "builder_failed"
    assert rep["failure_detail"]["builder"] == "cell"
    assert not step.exists()
    assert exit_code(rep) == 4


_CLI_WRAPPER = r'''
import runpy
import sys

mode = sys.argv[1]
sys.argv = ["meshsolid"] + sys.argv[2:]


def _boom(*_a, **_k):
    raise ValueError("bspline")


import meshsolid.pipeline as P
import meshsolid.build as B
import meshsolid.extrude as E
import meshsolid.build_local as L

if mode == "cell":
    P.build_solid = B.build_solid = _boom
elif mode == "extrude":
    E.build_extrusion = _boom
elif mode == "local":
    P.build_local = L.build_local = _boom
runpy.run_module("meshsolid", run_name="__main__")
'''


@pytest.mark.parametrize("builder", ["cell", "extrude", "local"])
def test_cli_builder_exception_exits_4(tmp_path, builder):
    stl = _box(tmp_path)
    wrapper = tmp_path / "cli_wrapper.py"
    wrapper.write_text(_CLI_WRAPPER, encoding="utf-8")
    step, report = tmp_path / f"{builder}.step", tmp_path / f"{builder}.json"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.run(
        [sys.executable, str(wrapper), builder, str(stl), "--builder", builder,
         "-o", str(step), "--report", str(report)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 4, out
    assert "AttributeError" not in out and "Traceback" not in out, out
    rep = json.loads(report.read_text(encoding="utf-8"))
    assert rep["end_reason"] == "builder_failed"
    assert "bspline" in str(rep.get("failure"))
    assert not step.exists()


def test_guard_leaves_normal_passing_build_unchanged(tmp_path):
    stl = _box(tmp_path)
    step = tmp_path / "ok.step"
    rep, shape, *_ = P.run(stl, step, tmp_path / "ok.json")
    assert rep["status"] == "ok", rep.get("failure")
    assert rep["end_reason"] == "ok"
    assert shape is not None and step.exists()
    assert "failure_detail" not in rep
    assert exit_code(rep) == 0


def test_guard_leaves_auto_fallback_available_when_local_raises(tmp_path, monkeypatch):
    """auto: local trim raises -> recorded as a failed local attempt; revolve / cell fallback still run."""
    # an ellipsoid is not prismatic, so auto does not finish in the extrusion builder and reaches local trim
    stl = tmp_path / "ell.stl"
    m = trimesh.creation.icosphere(subdivisions=3, radius=10)
    m.apply_transform(np.diag([1.0, 0.6, 0.4, 1.0]))
    m.export(stl)
    _patch_builder(monkeypatch, "local")
    rep, _shape, *_ = P.run(stl, tmp_path / "auto.step", tmp_path / "auto.json", P.Params(builder="auto"))
    attempts = rep["stages"]["build"]["attempts"]
    assert any(a.get("method") == "local_trim" and "exception: bspline" in str(a.get("reason"))
               for a in attempts), attempts
    assert any(a.get("method") in {"revolve_profile", "cell_decomposition"} for a in attempts), attempts
    assert rep["end_reason"] in {"ok", "builder_failed", "rejected_by_gate"}
    if rep["end_reason"] == "ok":
        assert "failure_detail" not in rep
