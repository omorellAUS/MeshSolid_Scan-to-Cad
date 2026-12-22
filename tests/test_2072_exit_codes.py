"""2.0.7.2 Run 2b: watchdog exit 6, recogniser builder_failed, stage_limit, full-mesh note."""
import ctypes
import os
import signal
import subprocess
import sys
import time

import pytest
import trimesh

from meshsolid.exitcodes import exit_code
from meshsolid.pipeline import END_REASONS, _impeller_required_failure


NOTE = "impeller recognition used the full un-decimated mesh"


class _FakeKernel32:
    def __init__(self, open_handle=0xBEEF, terminate_ok=True, terminate_raises=False):
        self.open_handle = open_handle
        self.terminate_ok = terminate_ok
        self.terminate_raises = terminate_raises
        self.calls = []

    def OpenProcess(self, access, inherit, pid):
        self.calls.append(("OpenProcess", access, inherit, pid))
        return self.open_handle

    def TerminateProcess(self, handle, code):
        self.calls.append(("TerminateProcess", handle, code))
        if self.terminate_raises:
            raise OSError("TerminateProcess failed")
        return 1 if self.terminate_ok else 0

    def CloseHandle(self, handle):
        self.calls.append(("CloseHandle", handle))
        return 1

    def CreateToolhelp32Snapshot(self, flags, pid):
        self.calls.append(("CreateToolhelp32Snapshot", flags, pid))
        return 0


def _install_fake_windll(monkeypatch, kernel):
    windll = type("windll", (), {"kernel32": kernel})()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    taskkill = []

    def fake_call(cmd, *args, **kwargs):
        taskkill.append(list(cmd))
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    return taskkill


def test_watchdog_windows_kill_terminates_with_exit_6_and_closes_handle(monkeypatch):
    from meshsolid import watchdog as W

    kernel = _FakeKernel32()
    taskkill = _install_fake_windll(monkeypatch, kernel)
    W._kill(4242)

    assert ("OpenProcess", 0x0001, False, 4242) in kernel.calls
    assert ("TerminateProcess", 0xBEEF, 6) in kernel.calls
    assert ("CloseHandle", 0xBEEF) in kernel.calls
    close_at = kernel.calls.index(("CloseHandle", 0xBEEF))
    term_at = kernel.calls.index(("TerminateProcess", 0xBEEF, 6))
    assert close_at > term_at
    assert not any(cmd[:4] == ["taskkill", "/F", "/T", "/PID"] and cmd[-1] == "4242" for cmd in taskkill)


def test_watchdog_windows_kill_closes_handle_when_terminate_raises(monkeypatch):
    from meshsolid import watchdog as W

    kernel = _FakeKernel32(terminate_raises=True)
    taskkill = _install_fake_windll(monkeypatch, kernel)
    W._kill(77)

    assert ("TerminateProcess", 0xBEEF, 6) in kernel.calls
    assert ("CloseHandle", 0xBEEF) in kernel.calls
    assert ["taskkill", "/F", "/T", "/PID", "77"] in taskkill


def test_watchdog_windows_kill_falls_back_to_taskkill_when_openprocess_fails(monkeypatch):
    from meshsolid import watchdog as W

    kernel = _FakeKernel32(open_handle=0)
    taskkill = _install_fake_windll(monkeypatch, kernel)
    W._kill(88)

    assert ("OpenProcess", 0x0001, False, 88) in kernel.calls
    assert not any(c[0] == "TerminateProcess" for c in kernel.calls)
    assert not any(c[0] == "CloseHandle" for c in kernel.calls)
    assert ["taskkill", "/F", "/T", "/PID", "88"] in taskkill


def test_watchdog_windows_kill_falls_back_when_terminateprocess_fails(monkeypatch):
    from meshsolid import watchdog as W

    kernel = _FakeKernel32(terminate_ok=False)
    taskkill = _install_fake_windll(monkeypatch, kernel)
    W._kill(99)

    assert ("TerminateProcess", 0xBEEF, 6) in kernel.calls
    assert ("CloseHandle", 0xBEEF) in kernel.calls
    assert ["taskkill", "/F", "/T", "/PID", "99"] in taskkill


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX watchdog exit-6 path")
def test_watchdog_posix_kill_lets_handler_exit_6():
    from meshsolid.watchdog import _kill

    ready_r, ready_w = os.pipe()
    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import os, sys, time\n"
         "from meshsolid.cli import _install_timeout_report\n"
         "_install_timeout_report()\n"
         "os.write(int(sys.argv[1]), b'1')\n"
         "time.sleep(30)\n",
         str(ready_w)],
        pass_fds=(ready_w,),
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    os.close(ready_w)
    try:
        os.read(ready_r, 1)
        _kill(proc.pid)
        rc = proc.wait(timeout=5)
        assert rc == 6
    finally:
        os.close(ready_r)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX watchdog SIGKILL fallback")
def test_watchdog_posix_kill_sigkill_if_still_alive():
    from meshsolid.watchdog import _kill

    proc = subprocess.Popen(
        [sys.executable, "-c",
         "import signal, time\n"
         "signal.signal(signal.SIGUSR1, signal.SIG_IGN)\n"
         "time.sleep(30)\n"],
    )
    try:
        time.sleep(0.15)
        t0 = time.time()
        _kill(proc.pid)
        rc = proc.wait(timeout=5)
        elapsed = time.time() - t0
        assert rc == -signal.SIGKILL
        assert elapsed >= 0.4
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_impeller_required_failure_non_crossing_reason_is_builder_failed(tmp_path):
    mesh = trimesh.creation.box(extents=[10, 10, 10])
    report = tmp_path / "impeller.json"
    rep = {"status": "incomplete", "stages": {}, "end_reason": None}
    out, shape, *_ = _impeller_required_failure(
        rep, str(report), time.time(), mesh, "not a bladed rotor")
    assert shape is None
    assert out["end_reason"] == "builder_failed"
    assert out["status"] == "failed"
    detail = out.get("failure_detail") or {}
    assert detail.get("stage") and detail.get("builder") and "not a bladed rotor" in str(detail.get("reason"))
    assert exit_code(out) == 4
    saved = report.read_text(encoding="utf-8")
    assert '"end_reason": "builder_failed"' in saved


def test_stage_limit_is_an_end_reason_and_exits_4():
    assert "stage_limit" in END_REASONS
    assert exit_code({"end_reason": "stage_limit"}) == 4
    assert exit_code({"status": "failed", "end_reason": "stage_limit"}) == 4


def test_full_mesh_note_only_when_impeller_probe_hits(tmp_path, monkeypatch):
    from meshsolid import impeller as I
    from meshsolid import impeller_run as IR
    from meshsolid.pipeline import CURRENT, Params, run

    dense = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    stl = tmp_path / "dense.stl"
    dense.export(stl)

    def fake_probe_yes(mesh):
        return 8, {"reason": "forced impeller"}

    def fake_run_impeller(mesh, rep, *args, **kwargs):
        assert CURRENT.get("deviation_mesh") is not None
        rep["status"] = "ok"
        rep["end_reason"] = "ok"
        return rep, object()

    monkeypatch.setattr(I, "probe", fake_probe_yes)
    monkeypatch.setattr(IR, "run_impeller", fake_run_impeller)
    hit, *_ = run(str(stl), str(tmp_path / "hit.step"), str(tmp_path / "hit.json"),
                  Params(decimate_for_recognition=200, impeller="auto"))
    assert NOTE in " ".join(hit.get("notes") or [])

    def fake_probe_no(mesh):
        return None, {"reason": "not an impeller"}

    monkeypatch.setattr(I, "probe", fake_probe_no)
    from meshsolid import gear as G
    from meshsolid import pipeline as P
    from meshsolid import screw as SC

    monkeypatch.setattr(G, "analyse", lambda mesh, tol: (None, {"reason": "mocked"}))
    monkeypatch.setattr(SC, "analyse", lambda mesh, tol: (None, {"reason": "mocked"}))

    def fake_segment(mesh, sp=None, rng_seed=0):
        raise RuntimeError("stop after auto fall-through")

    monkeypatch.setattr(P, "segment", fake_segment)
    miss_report = tmp_path / "miss.json"
    with pytest.raises(RuntimeError, match="stop after auto fall-through"):
        run(str(stl), str(tmp_path / "miss.step"), str(miss_report),
            Params(decimate_for_recognition=200, impeller="auto"))
    miss_notes = []
    if miss_report.exists():
        import json
        miss_notes = json.loads(miss_report.read_text(encoding="utf-8")).get("notes") or []
    current_notes = (CURRENT.get("rep") or {}).get("notes") or []
    notes = " ".join(list(miss_notes) + list(current_notes))
    assert NOTE not in notes


class _FakeSnapshotKernel32(_FakeKernel32):
    """Toolhelp32 snapshot over a fixed {parent pid: [child pids]} process table."""

    def __init__(self, children):
        super().__init__()
        self.rows = [(parent, child) for parent, kids in children.items() for child in kids]
        self.pos = 0

    def CreateToolhelp32Snapshot(self, flags, pid):
        self.calls.append(("CreateToolhelp32Snapshot", flags, pid))
        self.pos = 0
        return 0x5A5A

    def _fill(self, entry):
        parent, child = self.rows[self.pos]
        entry._obj.th32ParentProcessID = parent
        entry._obj.th32ProcessID = child
        self.pos += 1
        return 1

    def Process32FirstW(self, snap, entry):
        return self._fill(entry) if self.rows else 0

    def Process32NextW(self, snap, entry):
        return self._fill(entry) if self.pos < len(self.rows) else 0


def test_win_descendant_pids_excludes_watchdog_own_pid_and_keeps_siblings(monkeypatch):
    from meshsolid import watchdog as W

    engine, worker_a, worker_b, grandchild, own_child = 1000, 2001, 2002, 3001, 4001
    me = os.getpid()
    kernel = _FakeSnapshotKernel32({
        engine: [worker_a, me, worker_b],
        worker_a: [grandchild],
        me: [own_child],
    })
    _install_fake_windll(monkeypatch, kernel)

    pids = W._win_descendant_pids(engine)

    assert me not in pids
    assert own_child not in pids
    assert sorted(pids) == sorted([worker_a, worker_b, grandchild])


def test_kill_windows_skips_own_pid_but_kills_workers_and_terminates_engine_with_6(monkeypatch):
    from meshsolid import watchdog as W

    me = os.getpid()
    kernel = _FakeKernel32()
    taskkill = _install_fake_windll(monkeypatch, kernel)
    monkeypatch.setattr(W, "_win_descendant_pids", lambda pid: [2001, me, 2002])

    W._kill_windows(4242)

    killed = [cmd[-1] for cmd in taskkill if cmd[:4] == ["taskkill", "/F", "/T", "/PID"]]
    assert str(me) not in killed
    assert "2001" in killed and "2002" in killed
    assert ("TerminateProcess", 0xBEEF, 6) in kernel.calls


def test_win_descendant_pids_excludes_venv_launcher_stub_chain_and_keeps_sibling_workers(monkeypatch):
    """Python 3.13 venv: engine E (1000) -> venv stub V (2000) -> watchdog W (os.getpid()) -> W_child (2002).

    Sibling engine workers: E -> worker_stub (3000) -> worker (3001).
    """
    from meshsolid import watchdog as W

    engine, venv_stub, w_child, worker_stub, worker = 1000, 2000, 2002, 3000, 3001
    me = os.getpid()
    kernel = _FakeSnapshotKernel32({
        engine: [venv_stub, worker_stub],
        venv_stub: [me],
        me: [w_child],
        worker_stub: [worker],
    })
    _install_fake_windll(monkeypatch, kernel)

    pids = W._win_descendant_pids(engine)

    for excluded in (engine, venv_stub, me, w_child):
        assert excluded not in pids
    assert sorted(pids) == sorted([worker_stub, worker])


def test_kill_windows_keeps_venv_launcher_stub_alive_and_terminates_engine_with_6(monkeypatch):
    from meshsolid import watchdog as W

    engine, venv_stub, w_child, worker_stub, worker = 1000, 2000, 2002, 3000, 3001
    me = os.getpid()
    kernel = _FakeSnapshotKernel32({
        engine: [venv_stub, worker_stub],
        venv_stub: [me],
        me: [w_child],
        worker_stub: [worker],
    })
    taskkill = _install_fake_windll(monkeypatch, kernel)

    W._kill_windows(engine)

    killed = [cmd[-1] for cmd in taskkill if cmd[:4] == ["taskkill", "/F", "/T", "/PID"]]
    assert str(venv_stub) not in killed
    assert str(me) not in killed
    assert str(w_child) not in killed
    assert str(engine) not in killed
    assert str(worker_stub) in killed
    assert str(worker) in killed
    assert ("TerminateProcess", 0xBEEF, 6) in kernel.calls


def test_win_descendant_pids_cyclic_parent_snapshot_terminates(monkeypatch):
    """Recycled/stale PIDs: parent_of says me -> 2000 -> me, and 2000 is listed as a child of me."""
    from meshsolid import watchdog as W

    engine, venv_stub, worker = 1000, 2000, 3000
    me = os.getpid()
    kernel = _FakeSnapshotKernel32({
        engine: [venv_stub, worker, me],
        venv_stub: [me],
        me: [venv_stub, engine],
    })
    _install_fake_windll(monkeypatch, kernel)

    def _on_alarm(signum, frame):
        raise TimeoutError("_win_descendant_pids did not terminate on a cyclic snapshot")

    old = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(10)
    try:
        pids = W._win_descendant_pids(engine)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

    assert me not in pids
    assert venv_stub not in pids
    assert engine not in pids
    assert sorted(pids) == [worker]
