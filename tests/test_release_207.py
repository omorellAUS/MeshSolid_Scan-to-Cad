"""2.0.7 honest results: exit codes, run cap, stage times, hull, Cummins failure, verdict, gears warning."""
import time
from pathlib import Path

import numpy as np
import pytest

from meshsolid import __version__
from meshsolid.errors import BuilderFailed
from meshsolid.exitcodes import ABSOLUTE_RUN_CAP_S, effective_run_cap, exit_code
from meshsolid.gear import helical_teeth_warning
from meshsolid.hull import approx_step_path
from meshsolid.metrology_spec import CLASS_RMS_MM, SPEC, class_rms_limit, metrics, verdict
from meshsolid.pipeline import CURRENT, Params, _stage


def test_version_is_2_0_7():
    assert __version__ == "2.0.7.1"


def test_run_cap_is_ninety_minutes_and_absolute():
    assert ABSOLUTE_RUN_CAP_S == 5400
    assert effective_run_cap(Params()) == 5400
    assert effective_run_cap(Params(time_budget_s=0)) == 5400
    assert effective_run_cap(Params(time_budget_s=60)) == 60
    assert effective_run_cap(Params(time_budget_s=100000)) == 5400
    assert effective_run_cap(Params(run_cap_s=120)) == 120
    assert effective_run_cap(Params(run_cap_s=99999)) == 5400


def test_stage_times_store_start_and_duration():
    rep = {"stages": {}}
    CURRENT.update(rep=rep, report_path=None, t0=time.time(), open_stage=None,
                   params=Params(), run_cap_s=5400, enforce_cap=False)
    _stage(rep, "load_repair")
    time.sleep(0.01)
    _stage(rep, "done")
    slot = rep["stage_times"]["load_repair"]
    assert "start_s" in slot and slot["duration_s"] is not None and slot["duration_s"] >= 0
    assert rep["stage_times"]["done"]["start_s"] >= slot["start_s"]
    assert isinstance(slot["start_s"], float)


def test_stage_limit_stops_the_run():
    rep = {"stages": {}}
    pr = Params()
    pr.stage_limits = dict(pr.stage_limits)
    pr.stage_limits["load_repair"] = -0.001
    CURRENT.update(rep=rep, report_path=None, t0=time.time(), open_stage=None,
                   params=pr, run_cap_s=5400, enforce_cap=False)
    from meshsolid.errors import StageLimitExceeded
    _stage(rep, "load_repair")
    with pytest.raises(StageLimitExceeded) as ei:
        _stage(rep, "segmentation")
    assert ei.value.stage == "load_repair"


def test_run_cap_is_raised_between_stages():
    rep = {"stages": {}}
    CURRENT.update(rep=rep, report_path=None, t0=time.time() - 10, open_stage=None,
                   params=Params(), run_cap_s=1, enforce_cap=False)
    from meshsolid.errors import RunCapExceeded
    _stage(rep, "load_repair")
    with pytest.raises(RunCapExceeded) as ei:
        _stage(rep, "build")
    assert ei.value.stage == "load_repair" and ei.value.cap == 1


def test_approx_name_and_never_passes(tmp_path):
    assert approx_step_path("pinion.step").name == "pinion_APPROX.step"
    step = tmp_path / "part_APPROX.step"
    step.write_text("solid")
    rep = {"status": "failed", "end_reason": "approx_hull", "label": "LOW ACCURACY",
           "step": str(step), "failure": "hull"}
    assert exit_code(rep) == 4
    assert exit_code(rep) != 0
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fusion_addin" / "MeshSolid"))
    from mslib.outcome import explain
    o = explain(4, rep, "/none", step_path=str(step))
    assert o["title"] == "LOW ACCURACY" and not o["importable"]


def test_t_at_r_no_crossing_is_a_named_builder_failure():
    from meshsolid import impeller as I

    def sp(t):
        return float(t)   # radius (s + t) / 2 = t, so r stays inside [0, 10]

    with pytest.raises(BuilderFailed) as ei:
        I.t_at_r(sp, 500.0, 0.0, 10.0)
    assert ei.value.stage == "impeller"
    assert ei.value.builder == "impeller.t_at_r"
    assert "splitter meridional crossing" in ei.value.features
    assert exit_code({"status": "failed", "end_reason": "builder_failed",
                      "builder_failure": {"stage": ei.value.stage}}) == 4


def test_verdict_uses_class_rms_and_keeps_scan_noise_target():
    assert SPEC["pass"]["target"]["rms_mm"] == 0.03
    assert class_rms_limit("machined") == 0.020
    assert class_rms_limit("printed") == CLASS_RMS_MM["printed"] == 0.050
    assert class_rms_limit("organic") == 0.100
    assert class_rms_limit("rough_scan") == 0.250
    dv = np.full(100, 0.025)
    m = metrics(dv, np.zeros(100, bool), np.zeros(100, bool))
    assert verdict(m, accuracy="machined")["target"]["result"] == "FAIL"
    assert "class_rms" in verdict(m, accuracy="machined")["target"]["failed"]
    assert verdict(m, accuracy="printed")["target"]["result"] == "PASS"


def test_helical_teeth_warning_only_when_gears_would_have_built_them():
    spur = type("G", (), {"hand": "spur", "teeth": 20})()
    helical = type("G", (), {"hand": "left", "teeth": 33})()
    assert helical_teeth_warning(None) is None
    assert helical_teeth_warning(spur) is None
    msg = helical_teeth_warning(helical)
    assert "33" in msg and "left" in msg and "--gears auto" in msg


def test_missing_fast_simplification_names_itself(monkeypatch):
    import builtins
    from meshsolid.normalise import decimate_for_recognition
    import trimesh
    real = builtins.__import__

    def boom(name, *a, **k):
        if name == "fast_simplification":
            raise ModuleNotFoundError("No module named 'fast_simplification'")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", boom)
    with pytest.raises(ModuleNotFoundError, match="recognition reduction skipped"):
        decimate_for_recognition(trimesh.creation.box((1, 1, 1)))


def test_roadmap_commands_use_merge_and_not_splines():
    text = (Path(__file__).resolve().parents[1] / "ROADMAP.md").read_text()
    block = text.split("## 2.0.7: real-scan fix release", 1)[1].split("## 2.1.0", 1)[0]
    assert "--splines" not in block
    assert "--merge PINION_B.stl" in block


def test_profile_batch_has_no_backticks_and_runs_twice():
    bat = (Path(__file__).resolve().parents[1] / "scripts" / "profile_x2b1941_207.bat").read_text()
    assert "`" not in bat
    assert bat.lower().count("python -m meshsolid") == 2
    assert "results207" in bat
    assert "--run-cap 5400" in bat
    assert "--fillets ladder" in bat
    assert "fast-simplification" in bat
