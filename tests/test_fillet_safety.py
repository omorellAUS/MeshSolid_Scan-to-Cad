"""Run 2f fillet safety: skip impeller ladders, cap the ladder, keep a pre-fillet STEP."""
from pathlib import Path

import trimesh

from meshsolid.exitcodes import exit_code
from meshsolid.pipeline import Params, run


def test_impeller_ladder_is_skipped_and_recorded(monkeypatch):
    from meshsolid import impeller as I
    from meshsolid import impeller_run as IR
    from meshsolid import fillet_ladder as FL

    mesh = trimesh.creation.box(extents=[20.0, 20.0, 10.0])

    class Spec:
        info = {}
        r_te = 10.0
        z_le = 0.0
        frame = None
        N = 8

    monkeypatch.setattr(I, "analyse", lambda mesh, log=None: Spec())
    monkeypatch.setattr(I, "scan_bore", lambda spec, mesh: 4.0)
    monkeypatch.setattr(I, "build", lambda *a, **k: (object(), {
        "n_solids": 1, "valid": True, "closed": True, "valid_solid": True,
        "brepcheck_valid": True, "n_faces": 6, "volume": 1.0, "seconds": 0.0,
        "le_round": {"ok": True},
    }))
    monkeypatch.setattr(I, "blade_parameters", lambda spec: {})

    called = {"apply_ladder": 0, "detect_fillet_chains": 0}

    def boom_apply(*_a, **_k):
        called["apply_ladder"] += 1
        raise AssertionError("apply_ladder must not run on impellers")

    def boom_detect(*_a, **_k):
        called["detect_fillet_chains"] += 1
        raise AssertionError("detect_fillet_chains must not run on impellers")

    monkeypatch.setattr(FL, "apply_ladder", boom_apply)
    monkeypatch.setattr(FL, "detect_fillet_chains", boom_detect)

    class _PastFillets(Exception):
        pass

    def stop_after_fillets(*_a, **_k):
        raise _PastFillets("reached deviation after the fillet stage")

    monkeypatch.setattr("meshsolid.deviation.deviation", stop_after_fillets)

    rep = {"stages": {}}
    try:
        IR.run_impeller(mesh, rep, Params(fillets="ladder", rim_slots="off"), 0.2, 0.1, 0.2)
    except _PastFillets:
        pass

    assert called["apply_ladder"] == 0
    assert called["detect_fillet_chains"] == 0
    fillets = rep.get("fillets") or {}
    blob = " ".join(str(v) for v in fillets.values()) if isinstance(fillets, dict) else str(fillets)
    assert "fillets not applied" in blob
    notes = " ".join(rep.get("notes") or [])
    assert "fillets not applied (skipped on impellers)" in notes


def test_fillet_ladder_stops_when_max_total_s_exceeded(monkeypatch):
    from meshsolid import fillet_ladder as FL

    chains = [{
        "id": 0, "fitted_radius_mm": 1.5, "reason": None,
        "axis_point": [0.0, 0.0, 0.0], "axis_dir": [0.0, 0.0, 1.0], "length_mm": 8.0,
    }]
    clock = {"t": 10.0}
    monkeypatch.setattr(FL.time, "perf_counter", lambda: clock["t"])

    def fake_detect(_mesh):
        clock["t"] = 10.0 + 601.0
        return list(chains)

    monkeypatch.setattr(FL, "detect_fillet_chains", fake_detect)

    applied = {"n": 0}

    def no_apply(*_a, **_k):
        applied["n"] += 1
        raise AssertionError("ladder must stop before applying chains after the cap")

    monkeypatch.setattr(FL, "_run_ladder", no_apply)

    shape = object()
    built, report = FL.apply_ladder(shape, object(), "ladder", max_total_s=600.0)
    assert built is shape
    assert report["incomplete"] is True
    assert report["max_total_s"] == 600.0
    assert report.get("incomplete_reason")
    assert applied["n"] == 0

    clock["t"] = 20.0

    def advancing_clock():
        clock["t"] += 0.001
        return clock["t"]

    monkeypatch.setattr(FL.time, "perf_counter", advancing_clock)
    built2, report2 = FL.fillet_ladder(shape, chains, max_total_s=0.0)
    assert built2 is shape
    assert report2["incomplete"] is True
    assert report2["max_total_s"] == 0.0
    assert report2.get("incomplete_reason")


def test_pre_fillet_step_survives_incomplete_ladder(tmp_path, monkeypatch):
    from meshsolid import fillet_ladder as FL
    from meshsolid import prismatic as PR
    from meshsolid.prismatic import PrismaticBuild

    mesh = trimesh.creation.box(extents=[30.0, 20.0, 10.0])
    stl = tmp_path / "block.stl"
    mesh.export(stl)
    out_step = tmp_path / "block.step"
    report_path = tmp_path / "block.json"

    dummy = PrismaticBuild(
        shape=object(), volume=6000.0, mesh_volume=6000.0, volume_error_pct=0.0,
        pct_within_0_1_mm=100.0, rms_mm=0.0, features_kept=[], features_dropped=[],
    )
    monkeypatch.setattr(PR, "plan_prismatic", lambda mesh: {
        "prismatic": True, "features": [], "steps": [], "patterns": [],
    })
    monkeypatch.setattr(PR, "build_prismatic", lambda mesh, tol=None: dummy)

    order = []
    seen = {"step_before_ladder": False}

    def fake_write(shape, path):
        order.append("write_step")
        Path(path).write_text("pre-fillet-solid")

    def fake_ladder(shape, mesh, mode="ladder", **_kw):
        order.append("apply_ladder")
        seen["step_before_ladder"] = Path(out_step).is_file()
        return shape, {
            "incomplete": True,
            "incomplete_reason": "fillet ladder exceeded max_total_s",
            "max_total_s": 600.0,
            "chains": [],
            "totals": {"chains": 0, "applied": 0, "reduced": 0, "skipped": 0, "timed_out": 0},
        }

    monkeypatch.setattr("meshsolid.pipeline.write_step", fake_write)
    monkeypatch.setattr(FL, "apply_ladder", fake_ladder)

    rep, *_ = run(
        str(stl), str(out_step), str(report_path),
        Params(builder="prismatic", fillets="ladder", impeller="off", gears="off",
               screws="off", splines="off", split_bodies=False, freeform=False),
    )

    assert order[:2] == ["write_step", "apply_ladder"]
    assert seen["step_before_ladder"] is True
    assert out_step.is_file()
    assert out_step.read_text() == "pre-fillet-solid"
    assert rep.get("pre_fillet_step") == str(out_step)
    assert rep.get("end_reason") == "fillet_incomplete"
    assert exit_code(rep) == 4


def test_fillet_incomplete_maps_to_exit_4():
    assert exit_code({"end_reason": "fillet_incomplete"}) == 4
    assert exit_code({"status": "failed", "end_reason": "fillet_incomplete"}) == 4
