"""2.1.2 W1: report-only Stage 3A STEP feature summary in the pipeline."""
import ast
import copy
import inspect
import json

import pytest
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
from OCP.collections import Array2_gp_Pnt
from OCP.gp import gp_Pnt, gp_Vec

from meshsolid import pipeline, solid_check, step_feature_extract
from meshsolid.occ_util import write_step
from meshsolid.pipeline import Params


@pytest.fixture
def box_step(tmp_path):
    p = tmp_path / "box.step"
    write_step(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), p)
    return p


def _report_for(step):
    rb = solid_check.verify_step_readback(step)
    return {"status": "ok", "step_readback": rb, "warnings": ["existing warning"]}


def _feature_call_nodes():
    tree = ast.parse(inspect.getsource(pipeline))
    core = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_core")
    for parent in ast.walk(core):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(parent, field, None)
            if not isinstance(body, list):
                continue
            for i, node in enumerate(body):
                if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name)
                        and node.value.func.id == "_report_step_features"):
                    yield parent, body, i


def _run_pipeline_feature_block(rep, out_step):
    """Execute the actual call and following status assignments from _run_core."""
    found = list(_feature_call_nodes())
    assert len(found) == 1
    _, body, i = found[0]
    block = ast.Module(body=body[i:i + 3], type_ignores=[])
    code = compile(ast.fix_missing_locations(block), pipeline.__file__, "exec")
    exec(code, {"rep": rep, "out_step": out_step,
                "_report_step_features": pipeline._report_step_features})
    return rep


def test_feature_report_is_wired_between_readback_and_ok():
    found = list(_feature_call_nodes())
    assert len(found) == 1
    parent, body, i = found[0]
    assert isinstance(parent, ast.If)
    assert ast.unparse(parent.test) == "accepted and out_step"
    previous = body[i - 1]
    assert isinstance(previous, ast.Try)
    assert "verify_step_readback" in ast.unparse(previous)
    assert ast.unparse(body[i]) == "_report_step_features(rep, out_step)"
    assert ast.unparse(body[i + 1]) == "rep['status'] = 'ok'"
    assert ast.unparse(body[i + 2]) == "rep['end_reason'] = 'ok'"


def test_report_populated_after_readback_ok(box_step, monkeypatch):
    rep = _report_for(box_step)
    assert rep["step_readback"]["readback_ok"] is True
    before = box_step.read_bytes()
    real = step_feature_extract.extract_step_features
    calls = []

    def spy(step_path, **kwargs):
        calls.append((step_path, kwargs))
        return real(step_path, **kwargs)

    monkeypatch.setattr(step_feature_extract, "extract_step_features", spy)
    pipeline._report_step_features(rep, box_step)

    assert calls == [(box_step, {"require_valid_solid": True})]
    summary = rep["step_features"]
    assert set(summary) == {"n_features", "counts_by_type", "counts_by_provenance",
                            "area_by_provenance", "total_area_mm2", "bspline_bounded_ok"}
    assert summary["n_features"] == 6
    assert summary["counts_by_type"] == {"plane": 6}
    assert summary["counts_by_provenance"] == {"inferred": 6}
    assert summary["area_by_provenance"] == {"inferred": pytest.approx(2200.0)}
    assert summary["total_area_mm2"] == pytest.approx(2200.0)
    assert summary["bspline_bounded_ok"] == 0
    assert rep["status"] == "ok"
    assert rep["warnings"] == ["existing warning"]
    assert box_step.read_bytes() == before
    assert json.loads(json.dumps(summary)) == summary


def test_report_counts_bounded_bsplines(tmp_path):
    arr = Array2_gp_Pnt(1, 4, 1, 4)
    for i in range(1, 5):
        for j in range(1, 5):
            arr.SetValue(i, j, gp_Pnt((i - 1) * 5.0, (j - 1) * 5.0, 0.0))
    surf = GeomAPI_PointsToBSplineSurface(arr, 3, 3).Surface()
    face = BRepBuilderAPI_MakeFace(surf, 1e-6).Face()
    p = tmp_path / "bspline.step"
    write_step(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 8.0)).Shape(), p)
    rep = _report_for(p)
    assert rep["step_readback"]["readback_ok"] is True
    pipeline._report_step_features(rep, p)

    features = step_feature_extract.extract_step_features(p)["features"]
    bounded = [f for f in features if f["type"] == "bspline" and f["params"]["bounded_ok"]]
    assert len(bounded) >= 1
    assert rep["step_features"]["bspline_bounded_ok"] == len(bounded)

    mixed = {
        "ok": True,
        "features": [
            {"type": "bspline", "params": {"bounded_ok": True}},
            {"type": "bspline", "params": {"bounded_ok": False}},
            {"type": "plane", "params": {"bounded_ok": True}},
        ],
        "n_features": 3,
        "counts_by_type": {"bspline": 2, "plane": 1},
        "counts_by_provenance": {"inferred": 3},
        "area_by_provenance": {"inferred": 3.0},
        "total_area_mm2": 3.0,
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(step_feature_extract, "extract_step_features", lambda *a, **k: mixed)
        pipeline._report_step_features(rep, p)
    assert rep["step_features"]["bspline_bounded_ok"] == 1


@pytest.mark.parametrize("initial", [
    {"status": "ok", "step_readback": {"readback_ok": False}, "warnings": []},
    {"status": "ok"},
])
def test_report_skipped_when_readback_not_ok(initial, tmp_path, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("extractor must not run when read-back is not ok")

    monkeypatch.setattr(step_feature_extract, "extract_step_features", must_not_run)
    rep = copy.deepcopy(initial)
    pipeline._report_step_features(rep, tmp_path / "unused.step")
    assert rep == initial
    assert "step_features" not in rep


def test_failed_readback_of_missing_step_is_skipped(tmp_path, monkeypatch):
    p = tmp_path / "missing.step"
    rep = _report_for(p)
    assert rep["step_readback"]["readback_ok"] is False
    before = copy.deepcopy(rep)

    def must_not_run(*args, **kwargs):
        raise AssertionError("extractor must not run")

    monkeypatch.setattr(step_feature_extract, "extract_step_features", must_not_run)
    pipeline._report_step_features(rep, p)
    assert rep == before


@pytest.mark.parametrize("with_existing_warnings", [True, False])
def test_extractor_exception_warns_without_changing_status(box_step, monkeypatch, with_existing_warnings):
    rep = _report_for(box_step)
    rep["end_reason"] = "ok"
    if not with_existing_warnings:
        del rep["warnings"]
    before_step = box_step.read_bytes()
    before_readback = copy.deepcopy(rep["step_readback"])

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic extraction failure")

    monkeypatch.setattr(step_feature_extract, "extract_step_features", boom)
    pipeline._report_step_features(rep, box_step)
    expected = (["existing warning"] if with_existing_warnings else []) + [
        "STEP feature report skipped (RuntimeError: synthetic extraction failure)"]
    assert rep["warnings"] == expected
    assert rep["status"] == "ok"
    assert rep["end_reason"] == "ok"
    assert rep["step_readback"] == before_readback
    assert "step_features" not in rep
    assert box_step.read_bytes() == before_step

    # The actual pipeline location still continues to the normal success status.
    rep["status"] = "running"
    _run_pipeline_feature_block(rep, box_step)
    assert rep["status"] == "ok"
    assert rep["end_reason"] == "ok"
    assert rep["warnings"] == expected + [expected[-1]]


def test_extractor_returned_failure_becomes_warning(box_step, monkeypatch):
    rep = _report_for(box_step)
    monkeypatch.setattr(step_feature_extract, "extract_step_features",
                        lambda *a, **k: {"ok": False, "reason": "step_read_failed", "features": []})
    pipeline._report_step_features(rep, box_step)
    assert "step_features" not in rep
    assert rep["warnings"] == [
        "existing warning",
        "STEP feature report skipped (ValueError: step_read_failed)",
    ]
    assert rep["status"] == "ok"


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
