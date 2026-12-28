"""Stage 3B: bounded, monotonic localized deviation-driven face re-fit loop."""
import json

import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shell
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from meshsolid.local_refit import (
    ALLOWED_MAX_PASSES,
    rank_refit_candidates,
    refit_face_localized,
    run_localized_refit_loop,
)
from meshsolid.occ_util import write_step
from meshsolid.pipeline import Params
from meshsolid.step_feature_extract import extract_step_features

FACE = getattr(TopoDS, "Face_s", None) or TopoDS.Face


def _box_with_bore():
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20.0, 20.0, 10.0).Shape()
    cyl = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(10, 10, -1), gp_Dir(0, 0, 1)), 4.0, 12.0).Shape()
    return BRepAlgoAPI_Cut(box, cyl).Shape()


def _manifest(features):
    return {"ok": True, "features": features}


def _feat(i, prov="measured", area=100.0, support=0.9):
    return {"face_index": i, "type": "plane", "provenance": prov,
            "area_mm2": area, "support_frac": support, "params": {"k": i}}


class Counter:
    def __init__(self, seq):
        self.seq = list(seq)
        self.calls = []

    def __call__(self, face_record, scan_points, pass_idx, best_rms_mm):
        self.calls.append((pass_idx, best_rms_mm))
        item = self.seq[min(pass_idx - 1, len(self.seq) - 1)]
        return dict(item)


def test_allowed_max_passes_constant():
    assert ALLOWED_MAX_PASSES == (1, 2)


def test_ranking_orders_and_limits_and_skips_fallback():
    feats = [_feat(0), _feat(1), _feat(2, "fallback"), _feat(3), _feat(4), _feat(5)]
    devs = {
        0: {"rms_mm": 0.040, "p95_mm": 0.060},
        "1": {"rms_mm": 0.090, "p95_mm": 0.100},
        2: {"rms_mm": 0.200, "p95_mm": 0.300},   # fallback -> skipped
        3: {"rms_mm": 0.010, "p95_mm": 0.020},   # below thresholds -> untouched
        4: {"rms_mm": 0.090, "p95_mm": 0.120},   # same rms as 1, higher p95 -> before 1
        # 5 missing deviation -> untouched
    }
    r = rank_refit_candidates(_manifest(feats), devs)
    assert r["status"] == "ok" and r["noise_limited"] is False
    assert [c["face_index"] for c in r["candidates"]] == [4, 1, 0]
    assert [s["face_index"] for s in r["skipped"]] == [2]
    assert r["skipped"][0]["reason"] == "provenance_skipped:fallback"
    r2 = rank_refit_candidates(_manifest(feats), devs, max_candidates=2)
    assert [c["face_index"] for c in r2["candidates"]] == [4, 1]


def test_ranking_tie_breaks_by_area_then_index():
    feats = [_feat(5, area=10.0), _feat(2, area=50.0), _feat(1, area=50.0)]
    devs = {i: {"rms_mm": 0.07, "p95_mm": 0.08} for i in (1, 2, 5)}
    r = rank_refit_candidates(_manifest(feats), devs)
    assert [c["face_index"] for c in r["candidates"]] == [1, 2, 5]


def test_p95_only_breach_is_candidate():
    feats = [_feat(0)]
    r = rank_refit_candidates(_manifest(feats), {0: {"rms_mm": 0.020, "p95_mm": 0.070}})
    assert [c["face_index"] for c in r["candidates"]] == [0]


def test_noise_floor_returns_not_done():
    feats = [_feat(0)]
    r = rank_refit_candidates(_manifest(feats), {0: {"rms_mm": 0.2, "p95_mm": 0.3}},
                              scan_noise_rms_mm=0.012)
    assert r["status"] == "not_done"
    assert r["noise_limited"] is True
    assert r["candidates"] == []
    assert r["reason"].startswith("noise_floor")


@pytest.mark.parametrize("bad", [0, 3, -1, 2.5])
def test_max_passes_outside_allowed_raises(bad):
    fn = Counter([{"rms_mm": 0.01, "valid": True}])
    with pytest.raises(ValueError):
        refit_face_localized(_feat(0), [], fn, 0.08, max_passes=bad)
    assert fn.calls == []


def test_accepts_improving_two_pass_refit():
    fn = Counter([
        {"rms_mm": 0.040, "valid": True, "params": {"p": 1}, "provenance_meta": {"support_frac": 0.95}},
        {"rms_mm": 0.020, "valid": True, "params": {"p": 2}, "provenance_meta": {"support_frac": 0.95}},
    ])
    r = refit_face_localized(_feat(3), [[0, 0, 0]], fn, 0.080, max_passes=2)
    assert r["accepted"] is True and r["rolled_back"] is False
    assert r["passes_run"] == 2
    assert [p["accepted"] for p in r["passes"]] == [True, True]
    assert r["initial_rms_mm"] == pytest.approx(0.080)
    assert r["final_rms_mm"] == pytest.approx(0.020)
    assert r["improvement_mm"] == pytest.approx(0.060)
    assert r["params"] == {"p": 2}
    assert r["provenance"] == "measured"
    assert r["face_index"] == 3
    assert fn.calls[1][1] == pytest.approx(0.040)
    json.dumps(r)


def test_conservative_provenance_downgrades_low_support():
    fn = Counter([{"rms_mm": 0.02, "valid": True,
                   "provenance_meta": {"provenance": "measured", "support_frac": 0.40}}])
    r = refit_face_localized(_feat(0), [[0, 0, 0]], fn, 0.08, max_passes=1)
    assert r["accepted"] is True
    assert r["provenance"] == "partly_supported"


@pytest.mark.parametrize("after", [0.085, 0.0795])
def test_regressing_or_flat_pass_rolls_back_and_stops(after):
    fn = Counter([{"rms_mm": after, "valid": True}, {"rms_mm": 0.001, "valid": True}])
    r = refit_face_localized(_feat(0), [[0, 0, 0]], fn, 0.080, max_passes=2)
    assert r["passes_run"] == 1
    assert len(fn.calls) == 1
    assert r["accepted"] is False and r["rolled_back"] is True
    assert r["final_rms_mm"] == pytest.approx(0.080)
    assert r["passes"][0]["reason"] == "no_improvement_or_regression"
    assert r["params"] == {"k": 0}
    assert r["provenance"] == "measured"


def test_invalid_geometry_rolls_back_even_with_lower_rms():
    fn = Counter([{"rms_mm": 0.010, "valid": False}, {"rms_mm": 0.001, "valid": True}])
    r = refit_face_localized(_feat(0), [[0, 0, 0]], fn, 0.080, max_passes=2)
    assert r["passes_run"] == 1 and len(fn.calls) == 1
    assert r["accepted"] is False and r["rolled_back"] is True
    assert r["final_rms_mm"] == pytest.approx(0.080)
    assert r["passes"][0]["reason"] == "invalid_geometry"


def test_second_pass_regression_keeps_first_pass():
    fn = Counter([{"rms_mm": 0.040, "valid": True, "params": {"p": 1}},
                  {"rms_mm": 0.050, "valid": True, "params": {"p": 2}}])
    r = refit_face_localized(_feat(0), [[0, 0, 0]], fn, 0.080, max_passes=2)
    assert r["accepted"] is True and r["rolled_back"] is False
    assert r["passes_run"] == 2
    assert r["final_rms_mm"] == pytest.approx(0.040)
    assert r["params"] == {"p": 1}


def _write_bore(tmp_path, name="bore.step"):
    p = tmp_path / name
    write_step(_box_with_bore(), p)
    return p


def test_loop_end_to_end_box_with_bore(tmp_path):
    p = _write_bore(tmp_path)
    base = extract_step_features(p)
    assert base["n_features"] == 7
    idxs = [f["face_index"] for f in base["features"]]
    target, fb = idxs[1], idxs[4]
    prov = {fb: {"fallback_triangle": True}}
    devs = {target: {"rms_mm": 0.080, "p95_mm": 0.120},
            str(fb): {"rms_mm": 0.150, "p95_mm": 0.200}}
    for i in idxs:
        if i not in (target, fb):
            devs[i] = {"rms_mm": 0.010, "p95_mm": 0.020}
    fn = Counter([{"rms_mm": 0.040, "valid": True, "provenance_meta": {"support_frac": 0.9}},
                  {"rms_mm": 0.020, "valid": True, "provenance_meta": {"support_frac": 0.9}}])
    pts = {target: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}
    rep = run_localized_refit_loop(p, pts, devs, fn, provenance_by_face=prov)
    assert rep["ok"] is True and rep["status"] == "ok"
    assert rep["accepted_faces"] == [target]
    assert rep["rolled_back_faces"] == []
    assert [s["face_index"] for s in rep["skipped_faces"]] == [fb]
    assert rep["skipped_faces"][0]["reason"] == "provenance_skipped:fallback"
    assert sorted(rep["untouched_faces"]) == sorted(i for i in idxs if i not in (target, fb))
    assert len(rep["untouched_faces"]) == 5
    assert rep["results"][0]["final_rms_mm"] == pytest.approx(0.020)
    assert rep["n_features"] == 7
    assert len(fn.calls) == 2
    json.dumps(rep)


def test_loop_candidate_without_scan_points_skipped(tmp_path):
    p = _write_bore(tmp_path)
    fn = Counter([{"rms_mm": 0.01, "valid": True}])
    rep = run_localized_refit_loop(p, {}, {0: {"rms_mm": 0.09, "p95_mm": 0.1}}, fn)
    assert rep["status"] == "ok"
    assert rep["skipped_faces"][0]["reason"] == "no_scan_points"
    assert fn.calls == []
    assert 0 not in rep["untouched_faces"]


def test_loop_noise_floor_not_done(tmp_path):
    p = _write_bore(tmp_path)
    fn = Counter([{"rms_mm": 0.01, "valid": True}])
    rep = run_localized_refit_loop(p, {0: [[0, 0, 0]]}, {0: {"rms_mm": 0.09, "p95_mm": 0.1}},
                                   fn, scan_noise_rms_mm=0.012)
    assert rep["ok"] is False
    assert rep["status"] == "not_done"
    assert rep["noise_limited"] is True
    assert len(rep["untouched_faces"]) == 7
    assert fn.calls == []
    json.dumps(rep)


def test_loop_open_shell_fails_readback(tmp_path):
    faces = []
    exp = TopExp_Explorer(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), TopAbs_FACE)
    while exp.More():
        faces.append(FACE(exp.Current()))
        exp.Next()
    bb = BRep_Builder()
    sh = TopoDS_Shell()
    bb.MakeShell(sh)
    for f in faces[:5]:
        bb.Add(sh, f)
    p = tmp_path / "open.step"
    write_step(sh, p)
    fn = Counter([{"rms_mm": 0.01, "valid": True}])
    rep = run_localized_refit_loop(p, {0: [[0, 0, 0]]}, {0: {"rms_mm": 0.09}}, fn)
    assert rep["ok"] is False
    assert rep["status"] == "fail"
    assert rep["reason"] == "step_readback_failed"
    assert fn.calls == []
    json.dumps(rep)


def test_loop_bad_max_passes_raises(tmp_path):
    fn = Counter([{"rms_mm": 0.01, "valid": True}])
    with pytest.raises(ValueError):
        run_localized_refit_loop(tmp_path / "missing.step", {}, {}, fn, max_passes=3)


def test_crease_denoise_default_off():
    assert Params().crease_denoise == "off"
