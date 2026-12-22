"""Engine watchdog: a separate process that enforces a wall-clock budget on an engine run.

A timer thread or signal handler inside the engine cannot fire while OpenCASCADE runs a long C++ call
(the Python interpreter does not get control back), so the budget is kept by a child process: when it
expires and the run has not finished, the watchdog marks the checkpoint report (written at every stage)
as status "timeout" with the stage it was in, then kills the engine.  A finished run (any status other
than the checkpoint's "incomplete") is never touched.  Works on Windows and POSIX.

    python -m meshsolid.watchdog <engine pid> <budget s> <report path>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

PROCESS_TERMINATE = 0x0001
TIMEOUT_EXIT = 6
POSIX_GRACE_S = 0.75


def _use_windll():
    if sys.platform != "win32":
        return False
    import ctypes
    return hasattr(ctypes, "windll")


def _alive(pid):
    if _use_windll():
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        try:
            k.GetExitCodeProcess(h, ctypes.byref(code))
        finally:
            k.CloseHandle(h)
        return code.value == 259                       # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                               # a zombie (exited, not yet reaped) is not running
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def _win_descendant_pids(root_pid):
    """Child and grandchild PIDs of root_pid. Empty when the snapshot cannot be taken."""
    import ctypes
    from ctypes import wintypes

    k = ctypes.windll.kernel32
    TH32CS_SNAPPROCESS = 0x00000002

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    try:
        snap = k.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    except Exception:
        return []
    if not snap or snap in (-1, 0xFFFFFFFF):
        return []
    children = {}
    parent_of = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        first = getattr(k, "Process32FirstW", None) or getattr(k, "Process32First", None)
        nxt = getattr(k, "Process32NextW", None) or getattr(k, "Process32Next", None)
        if first is None or nxt is None or not first(snap, ctypes.byref(entry)):
            return []
        while True:
            children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
            parent_of[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            if not nxt(snap, ctypes.byref(entry)):
                break
    except Exception:
        return []
    finally:
        try:
            k.CloseHandle(snap)
        except Exception:
            pass

    # On Windows the watchdog is a descendant of the engine, and a venv launcher stub
    # (venv\Scripts\python.exe) can sit between the engine and the watchdog itself. Protect the whole
    # chain from the engine down to os.getpid() so taskkill /T never takes the watchdog with it.
    protected = {int(root_pid)}
    cur = os.getpid()
    steps = 0
    while cur and cur not in protected and steps < 1024:
        protected.add(cur)
        cur = parent_of.get(cur, 0)
        steps += 1
    out, stack, seen = [], list(children.get(int(root_pid), [])), set()
    while stack:
        child = stack.pop()
        # Never list the engine, the watchdog, the launcher stub(s) above it, or walk into their children.
        if child in seen or child in protected:
            continue
        seen.add(child)
        out.append(child)
        stack.extend(children.get(child, []))
    return out


def _taskkill_tree(pid):
    subprocess.call(["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _kill_windows(pid):
    import ctypes
    k = ctypes.windll.kernel32
    # Stop worker children first so they do not linger, without taskkill /T on the engine
    # (that would make the engine exit 1 instead of 6).
    try:
        descendants = _win_descendant_pids(pid)
    except Exception:
        descendants = []
    self_pid = os.getpid()
    for child in descendants:
        if child == self_pid:
            continue
        _taskkill_tree(child)

    handle = None
    terminated = False
    try:
        handle = k.OpenProcess(PROCESS_TERMINATE, False, int(pid))
        if handle:
            terminated = bool(k.TerminateProcess(handle, TIMEOUT_EXIT))
    except Exception:
        terminated = False
    finally:
        if handle:
            k.CloseHandle(handle)
    if not terminated:
        _taskkill_tree(pid)


def _kill_posix(pid):
    import signal
    timeout_sig = getattr(signal, "SIGUSR1", None)
    if timeout_sig is not None:
        try:
            os.kill(pid, timeout_sig)
        except OSError:
            return
        deadline = time.time() + POSIX_GRACE_S
        while time.time() < deadline:
            if not _alive(pid):
                return
            time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _kill(pid):
    if _use_windll():
        _kill_windows(pid)
    else:
        _kill_posix(pid)


def mark_timeout(report_path, budget):
    """Rewrite a checkpoint report as a timeout.  Returns True when it did."""
    try:
        with open(report_path, encoding="utf-8") as f:
            rep = json.load(f)
    except (OSError, ValueError):
        rep = {"tool": "meshsolid", "stages": {}}
    if rep.get("status") not in (None, "incomplete"):
        return False                                   # the run finished and wrote its own report
    stage = rep.get("last_stage")
    rep["status"] = "timeout"
    rep["end_reason"] = "timed_out"
    rep["failure"] = f"time budget of {budget:g} s exceeded during stage '{stage}'; the engine was stopped. No STEP written."
    rep["timeout"] = {"budget_s": budget, "stage": stage, "by": "watchdog"}
    tmp = str(report_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    os.replace(tmp, report_path)
    return True


def main(argv=None):
    pid, budget, report = argv or sys.argv[1:4]
    pid, budget = int(pid), float(budget)
    t_end = time.time() + budget
    while time.time() < t_end:
        if not _alive(pid):
            return 0
        time.sleep(min(1.0, max(0.05, t_end - time.time())))
    if not _alive(pid):
        return 0
    if mark_timeout(report, budget):      # else the run is already writing its final report
        _kill(pid)
    print(f"watchdog: budget {budget:g} s exceeded, engine {pid} stopped", file=sys.stderr, flush=True)
    return 0


def start(budget_s, report_path):
    """Start the watchdog for this process; returns the Popen (terminate it when the run ends)."""
    if not budget_s or budget_s <= 0 or not report_path:
        return None
    kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen([sys.executable, "-m", "meshsolid.watchdog", str(os.getpid()), str(budget_s), str(report_path)],
                            stdin=subprocess.DEVNULL, **kw)


if __name__ == "__main__":
    sys.exit(main())
