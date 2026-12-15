"""2.0.7.1 behaviour on the 2.0.6 engine: exit codes, run cap, named builder failure, class rms."""
import numpy as np
import pytest


def test_exit_code_for_each_published_reason():
    from meshsolid.exitcodes import exit_code
    assert exit_code({"status": "ok", "end_reason": "ok"}) == 0
    assert exit_code({"status": "ok_no_output", "end_reason": "ok"}) == 0
    assert exit_code({"status": "input_error", "end_reason": "bad_options"}) == 2
    assert exit_code({"status": "failed", "end_reason": "rejected_by_gate"}) == 3
    assert exit_code({"status": "failed", "end_reason": "gate_rejected"}) == 3
    assert exit_code({"status": "failed", "end_reason": "builder_failed"}) == 4
    assert exit_code({"status": "failed", "end_reason": "approx_hull"}) == 4
    assert exit_code({"status": "ok_approx", "end_reason": "ok"}) == 4
    assert exit_code({"status": "failed", "end_reason": "crashed"}) == 5
    assert exit_code({"status": "timeout", "end_reason": "time_cap"}) == 6
    assert exit_code({"status": "timeout", "end_reason": "timed_out"}) == 6
    assert exit_code({"status": "cancelled", "end_reason": "cancelled"}) == 124
    assert exit_code(None, 124) == 124


def test_run_cap_ceiling_and_default():
    from meshsolid.exitcodes import ABSOLUTE_RUN_CAP_S, effective_run_cap
    from meshsolid.pipeline import Params
    assert ABSOLUTE_RUN_CAP_S == 5400
    assert effective_run_cap(None) == 5400
    assert effective_run_cap(90) == 90
    assert effective_run_cap(99999) == 5400
    assert Params().run_cap_s == 5400
    assert Params().allow_approx is False


def test_outcome_carries_the_exit_code(tmp_path):
    import sys
    sys.path.insert(0, "fusion_addin/MeshSolid")
    from mslib.outcome import explain
    log = tmp_path / "job.log"
    log.write_text("")
    out = explain(0, {"status": "failed", "end_reason": "rejected_by_gate", "failure": "gate"}, str(log))
    assert out["exit_code"] == 3
    out4 = explain(0, {"status": "failed", "end_reason": "approx_hull", "step": "x_APPROX.step",
                       "approximate": {"warning": "approximate solid; not a measured PASS"}}, str(log))
    assert out4["exit_code"] == 4 and out4["importable"] is False and "LOW ACCURACY" in out4["message"]


def test_no_crossing_is_a_named_builder_failure_and_the_wide_retry_still_runs(monkeypatch):
    from meshsolid.errors import BuilderFailed
    from meshsolid import impeller
    with pytest.raises(BuilderFailed) as caught:
        impeller.t_at_r(lambda t: 0.0, 50.0, 0.0, 1.0)
    assert caught.value.stage == "impeller" and caught.value.builder == "t_at_r"
    assert "no crossing" in caught.value.reason
    calls = {"n": 0}

    def fake(sp, r0, ta, tb):
        calls["n"] += 1
        if calls["n"] == 1:
            raise BuilderFailed("impeller", "t_at_r", "no crossing in [0, 1]")
        return 0.4

    monkeypatch.setattr(impeller, "t_at_r", fake)
    curve = impeller._Ext1(lambda t, nu=0: 1.0, 0.0, 1.0, end_window=0.2)
    found, used = impeller.t_at_r_wide(curve, 10.0, 0.0, 1.0)
    assert calls["n"] == 2 and found == 0.4 and used is not curve


def test_class_rms_verdict_keeps_the_scan_noise_target():
    from meshsolid.metrology_spec import CLASS_RMS_MM, SPEC, metrics, verdict
    assert SPEC["pass"]["target"]["rms_mm"] == 0.03
    dv = np.r_[np.full(95, 0.04), np.full(5, 0.04)]
    m = metrics(dv, np.zeros(100, bool), np.zeros(100, bool))
    organic = verdict(m, accuracy="organic")
    assert organic["target"]["result"] == "PASS"
    assert organic["target"]["checks"][0]["name"] == "class_rms"
    assert organic["target"]["checks"][0]["limit"] == CLASS_RMS_MM["organic"] == 0.100
    machined = verdict(m, accuracy="machined")
    assert machined["target"]["result"] == "FAIL" and "class_rms" in machined["target"]["failed"]
    legacy = verdict(m)
    assert legacy["target"]["checks"][0]["name"] == "rms_uncapped"
    assert legacy["target"]["checks"][0]["limit"] == 0.03


def test_stage_record_has_start_and_duration():
    import time
    from meshsolid.pipeline import CURRENT, _stage
    CURRENT["t0"] = time.time()
    CURRENT["open_stage"] = None
    CURRENT["report_path"] = None
    CURRENT["run_cap_s"] = 5400
    rep = {"stages": {}}
    _stage(rep, "load")
    assert set(rep["stage_times"]["load"]) == {"start_s", "duration_s"}
    _stage(rep, "done")
    assert rep["stage_times"]["load"]["duration_s"] is not None
    assert rep["stage_times"]["done"]["duration_s"] == 0.0
