"""2.0.8 PR D: the `pruned:` line only appears when files were actually deleted, and its
"kept ..." clause only names categories that exist in the job folder."""
import json
from pathlib import Path

from meshsolid import cli
from meshsolid.cli import format_prune_line, prune_job_folder



def _touch(folder: Path, *names) -> None:
    for n in names:
        (folder / n).write_text("x")


def _pruned_lines(text: str):
    return [ln for ln in text.splitlines() if ln.startswith("pruned:")]


def test_no_files_deleted_returns_none(tmp_path):
    report = tmp_path / "job.report.json"
    report.write_text("{}")
    _touch(tmp_path, "job.step", "job.log")
    assert prune_job_folder(str(report)) == []
    assert format_prune_line([], str(report)) is None
    assert format_prune_line([], None) is None


def test_failed_run_without_step_or_log_mentions_only_reports(tmp_path):
    report = tmp_path / "job.report.json"
    report.write_text("{}")
    _touch(tmp_path, "job.stl")
    deleted = prune_job_folder(str(report))
    assert deleted and not (tmp_path / "job.stl").exists()
    line = format_prune_line(deleted, str(report))
    assert line == "pruned: deleted 1 file(s); kept reports"
    assert "STEP" not in line and "logs" not in line and "previews" not in line


def test_failed_run_with_report_preview_and_log_no_step(tmp_path):
    report = tmp_path / "job.report.json"
    report.write_text("{}")
    _touch(tmp_path, "job.preview.png", "job.engine.log", "job.deviation.ply", "job.report.heartbeat.json")
    deleted = prune_job_folder(str(report), str(tmp_path / "job.preview.png"), str(tmp_path / "job.deviation.ply"))
    assert len(deleted) == 2
    line = format_prune_line(deleted, str(report))
    assert line == "pruned: deleted 2 file(s); kept reports, previews and logs"
    assert "STEP" not in line


def test_successful_run_with_step_report_and_log_no_preview(tmp_path):
    report = tmp_path / "job.report.json"
    report.write_text("{}")
    _touch(tmp_path, "job.step", "job.engine.log", "job.stl")
    deleted = prune_job_folder(str(report))
    line = format_prune_line(deleted, str(report))
    assert line == "pruned: deleted 1 file(s); kept STEP, reports and logs"
    assert "previews" not in line


def test_stp_suffix_counts_as_step_and_nothing_kept_drops_kept_clause(tmp_path):
    _touch(tmp_path, "o.stp")
    assert format_prune_line(["x"], str(tmp_path / "o.report.json")) == "pruned: deleted 1 file(s); kept STEP"
    assert format_prune_line(["x"], str(tmp_path / "missing_dir" / "r.json")) == "pruned: deleted 1 file(s)"


def test_shared_batch_folder_deletes_only_this_runs_files(tmp_path):
    report = tmp_path / "a.report.json"
    report.write_text("{}")
    _touch(tmp_path, "b.report.json", "a.report.heartbeat.json", "a.deviation.ply",
           "b.deviation.ply", "b.stl", "a.preview.png")
    deleted = prune_job_folder(str(report), str(tmp_path / "a.preview.png"), str(tmp_path / "a.deviation.ply"))
    assert sorted(Path(p).name for p in deleted) == ["a.deviation.ply", "a.report.heartbeat.json"]
    # Other runs' files stay in a shared folder, as before.
    assert (tmp_path / "b.deviation.ply").is_file() and (tmp_path / "b.stl").is_file()
    line = format_prune_line(deleted, str(report))
    assert line == "pruned: deleted 2 file(s); kept reports and previews"
    assert "STEP" not in line and "logs" not in line


def _fake_run_factory(folder: Path, *, write_step: bool, intermediates, log: bool):
    def fake_run(input_path, output, report, params, deviation_ply=None, preview=None, meas=None):
        Path(report).write_text(json.dumps({"status": "ok" if write_step else "failed"}))
        for n in intermediates:
            (folder / n).write_text("x")
        if log:
            (folder / "job.engine.log").write_text("log")
        if write_step and output:
            Path(output).write_text("ISO-10303-21;")
        rep = {"status": "ok" if write_step else "failed",
               "end_reason": "ok" if write_step else "builder_failed",
               "tolerance": {"tol": 0.1, "noise_sigma_est": 0.01},
               "stages": {"build": {"method": "test", "ok": write_step}},
               "regions": [], "mesh": {"volume": 1.0}}
        return (rep,)
    return fake_run


def _run_cli(monkeypatch, folder: Path, fake_run, preview=False):
    from meshsolid import pipeline
    monkeypatch.setattr(pipeline, "run", fake_run)
    argv = ["mesh.stl", "-o", str(folder / "job.step"), "--report", str(folder / "job.report.json")]
    if preview:
        argv += ["--preview", str(folder / "job.preview.png")]
    return cli.main(argv)


def test_cli_failed_run_prints_gated_line_without_step(tmp_path, monkeypatch, capsys):
    fake = _fake_run_factory(tmp_path, write_step=False,
                             intermediates=["job.stl", "job.preview.png", "job.report.heartbeat.json"], log=False)
    _run_cli(monkeypatch, tmp_path, fake, preview=True)
    lines = _pruned_lines(capsys.readouterr().out)
    assert lines == ["pruned: deleted 2 file(s); kept reports and previews"]
    assert not (tmp_path / "job.step").exists()


def test_cli_successful_run_prints_step_reports_and_logs(tmp_path, monkeypatch, capsys):
    fake = _fake_run_factory(tmp_path, write_step=True, intermediates=["job.stl"], log=True)
    _run_cli(monkeypatch, tmp_path, fake)
    lines = _pruned_lines(capsys.readouterr().out)
    assert lines == ["pruned: deleted 1 file(s); kept STEP, reports and logs"]


def test_cli_prints_no_pruned_line_when_nothing_deleted(tmp_path, monkeypatch, capsys):
    fake = _fake_run_factory(tmp_path, write_step=True, intermediates=[], log=True)
    _run_cli(monkeypatch, tmp_path, fake)
    assert _pruned_lines(capsys.readouterr().out) == []
