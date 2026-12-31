"""CLI cleanup removes only this run's intermediates and preserves user files."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from meshsolid import cli


def _result(input_path):
    return {
        "status": "ok",
        "end_reason": "ok",
        "input": str(input_path),
        "tolerance": {"tol": 0.1, "noise_sigma_est": 0.01},
        "stages": {"build": {"method": "test", "ok": True, "n_solids": 1, "n_faces": 8, "volume": 1}},
        "regions": [],
        "mesh": {"volume": 1.0},
    }


@pytest.mark.parametrize("earlier_report", ["earlier.json", "earlier.report.json"])
def test_cli_preserves_input_logs_and_earlier_part(tmp_path, monkeypatch, capsys, earlier_report):
    from meshsolid import pipeline

    folder = tmp_path / "job"
    folder.mkdir()
    monkeypatch.chdir(folder)
    preserved = {
        "basic.stl": b"source mesh",
        "cli.out": b"console log",
        "notes.txt": b"user notes",
        "earlier.step": b"earlier STEP",
        earlier_report: b'{"status": "ok"}',
        "earlier.manifest.json": b"{}",
        "earlier.stage": b"earlier stage",
    }
    for name, content in preserved.items():
        (folder / name).write_bytes(content)

    intermediates = ["basic.heartbeat.json", "basic.stage", "basic.deviation.ply"]
    intermediates.append("result.stl")  # copied mesh derived from this run's output name

    def fake_run(input_path, output, report, params, deviation_ply=None, preview=None, meas=None):
        rep = _result(input_path)
        Path(report).write_text(json.dumps(rep))
        (folder / "basic.manifest.json").write_text("{}")
        Path(output).write_text("ISO-10303-21;")
        (folder / "basic.engine.log").write_text("engine log")
        for name in intermediates:
            (folder / name).write_text("intermediate")
        return (rep,)

    monkeypatch.setattr(pipeline, "run", fake_run)
    rc = cli.main(["basic.stl", "-o", "result.step", "--report", "basic.json"])

    assert rc == 0
    for name, content in preserved.items():
        assert (folder / name).read_bytes() == content, name
    assert (folder / "basic.json").is_file()
    assert (folder / "basic.manifest.json").is_file()
    assert (folder / "result.step").is_file()
    assert (folder / "basic.engine.log").read_text() == "engine log"
    for name in intermediates:
        assert not (folder / name).exists(), name
    captured = capsys.readouterr()
    assert f"pruned: deleted {len(intermediates)} file(s)" in captured.out
    assert "prune refused: basic.stl" in captured.err or "prune refused: " + str(folder / "basic.stl") in captured.err
    assert "earlier.stage" in captured.err


@pytest.mark.parametrize("fd", [1, 2])
def test_redirected_output_is_protected_even_with_intermediate_name(tmp_path, fd):
    folder = tmp_path
    report = folder / "basic.json"
    report.write_text("{}")
    redirected = folder / "basic.stage"
    intermediate = folder / "basic.heartbeat.json"
    intermediate.write_text("{}")

    script = """
import sys
from meshsolid.cli import prune_job_folder
prune_job_folder(sys.argv[1])
"""
    with redirected.open("w") as stream:
        kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        kwargs["stdout" if fd == 1 else "stderr"] = stream
        root = str(Path(cli.__file__).resolve().parents[1])
        env = dict(os.environ, PYTHONPATH=root)
        proc = subprocess.run(
            [sys.executable, "-c", script, str(report)],
            env=env, text=True, timeout=30, **kwargs,
        )
    assert proc.returncode == 0, proc.stderr
    assert redirected.is_file()
    assert not intermediate.exists()


def test_guard_refuses_path_outside_job_folder(tmp_path, capsys):
    folder = tmp_path / "job"
    folder.mkdir()
    sibling = tmp_path / "job-other"
    sibling.mkdir()
    outside = sibling / "basic.deviation.ply"
    outside.write_text("outside")
    report = folder / "basic.json"
    report.write_text("{}")

    key = cli._path_key(outside)
    assert not cli._guarded_prune(
        outside, folder, protected=set(), identities=set(), allowed={key}, created={key}
    )
    traversal = folder / ".." / "job-other" / outside.name
    assert not cli._guarded_prune(
        traversal, folder, protected=set(), identities=set(), allowed={key}, created={key}
    )
    assert cli.prune_job_folder(str(report), deviation_ply_path=str(outside)) == []
    assert outside.read_text() == "outside"
    err = capsys.readouterr().err
    assert err.count("outside the job folder") == 3


def test_guard_refuses_symlink_and_preexisting_meshes(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    report = folder / "basic.json"
    report.write_text("{}")
    outside = tmp_path / "outside.stl"
    outside.write_text("outside")

    for ext in (".stl", ".obj", ".ply", ".3mf"):
        (folder / ("basic" + ext)).write_text("user mesh")
    before = cli._snapshot_job_files(report)
    (folder / "basic.heartbeat.json").write_text("{}")

    link = folder / "basic.stage"
    try:
        link.symlink_to(outside)
    except OSError:
        link = None

    deleted = cli.prune_job_folder(str(report), before=before, run_tracked=True)
    assert [Path(p).name for p in deleted] == ["basic.heartbeat.json"]
    for ext in (".stl", ".obj", ".ply", ".3mf"):
        assert (folder / ("basic" + ext)).read_text() == "user mesh"
    if link is not None:
        assert link.is_symlink()
    assert outside.read_text() == "outside"


def test_original_input_is_protected_when_merging(tmp_path, monkeypatch):
    from meshsolid import merge_scans, pipeline

    source = tmp_path / "basic.stl"
    second = tmp_path / "second.obj"
    source.write_text("first")
    second.write_text("second")

    def fake_merge(a, b, merged):
        Path(merged).write_text("merged")
        return {"registration_rms_mm": 0.0, "overlap": 1.0}

    def fake_run(input_path, output, report, params, deviation_ply=None, preview=None, meas=None):
        rep = _result(input_path)
        Path(report).write_text(json.dumps(rep))
        Path(output).write_text("ISO-10303-21;")
        (tmp_path / "basic.stage").write_text("done")
        return (rep,)

    monkeypatch.setattr(merge_scans, "merge_files", fake_merge)
    monkeypatch.setattr(pipeline, "run", fake_run)
    rc = cli.main([
        str(source), "--merge", str(second), "-o", str(tmp_path / "basic.step"),
        "--report", str(tmp_path / "basic.json"),
    ])
    assert rc == 0
    assert source.read_text() == "first"
    assert second.read_text() == "second"
    assert (tmp_path / "basic_merged.stl").is_file()
    assert not (tmp_path / "basic.stage").exists()
