"""Run a hang-prone OCC operation with a time limit in a separate process.

POSIX: fork (fast, the shape is inherited).  Windows has no fork: the shape goes to a BRep file and a
fresh `python -m meshsolid.occ_child` process re-finds the edges by their sampled midpoints, fillets,
and writes the result back.  Either way a hang is killed at the timeout and reported as TimeoutError."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np


def edge_midpoint(e):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(e); t = 0.5 * (c.FirstParameter() + c.LastParameter()); p = c.Value(t)
    return [p.X(), p.Y(), p.Z()]


def _edges(shape):
    """Unique edges in explorer order (deterministic for a shape read back from the same BRep)."""
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    out = []; ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current()); ex.Next()
        if not any(e.IsSame(s) for s in out):
            out.append(e)
    return out


def fillet(shape, edges_r):
    """edges_r: [(TopoDS_Edge, radius)].  The valid filleted shape, or None."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepCheck import BRepCheck_Analyzer
    mk = BRepFilletAPI_MakeFillet(shape)
    for e, r in edges_r:
        mk.Add(float(r), e)
    mk.Build()
    if mk.IsDone() and BRepCheck_Analyzer(mk.Shape()).IsValid():
        return mk.Shape()
    return None


def _use_fork():
    return hasattr(os, "fork") and os.environ.get("MESHSOLID_NO_FORK", "") != "1"


def fillet_in_child(shape, edges_r, timeout):
    """fillet() in a child process with a time limit; raises TimeoutError on a hang."""
    from OCP.BRepTools import BRepTools
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shape
    if _use_fork():
        from .impeller import _in_child
        return _in_child(lambda: fillet(shape, edges_r), timeout)
    d = tempfile.mkdtemp(prefix="msfillet_")
    pin, pout, pjob = (os.path.join(d, n) for n in ("in.brep", "out.brep", "job.json"))
    BRepTools.Write_s(shape, pin)
    with open(pjob, "w") as f:
        json.dump({"edges": [{"mid": edge_midpoint(e), "r": float(r)} for e, r in edges_r]}, f)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        p = subprocess.Popen([sys.executable, "-m", "meshsolid.occ_child", pin, pjob, pout],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, creationflags=flags)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
            raise TimeoutError
        if rc != 0 or not os.path.exists(pout):
            return None
        sh = TopoDS_Shape(); BRepTools.Read_s(sh, pout, BRep_Builder())
        return sh
    finally:
        for n in (pin, pout, pjob):
            if os.path.exists(n):
                os.unlink(n)
        os.rmdir(d)


# ------------------------------------------------------------------ killable child with process-tree teardown
def _spawn_kw():
    """Child in its own session / process group so the whole tree can be killed on a timeout."""
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return {"creationflags": flags}
    return {"start_new_session": True}


def _child_env():
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _descendants(pid):
    """Live descendant pids of pid (never pid itself, this process, or this process's ancestors)."""
    parent_of = {}
    if os.name == "nt":
        try:
            from .watchdog import _win_descendant_pids
            return [int(x) for x in _win_descendant_pids(int(pid)) if int(x) != os.getpid()]
        except Exception:  # noqa: BLE001
            return []
    else:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    txt = f.read()
                parent_of[int(d)] = int(txt.rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
    children = {}
    for c, pp in parent_of.items():
        children.setdefault(pp, []).append(c)
    protected = {int(pid), os.getpid()}
    cur, steps = os.getpid(), 0
    while cur and steps < 1024:
        protected.add(cur)
        cur = parent_of.get(cur, 0)
        steps += 1
        if cur == os.getpid():
            break
    out, stack, seen = [], list(children.get(int(pid), [])), set()
    while stack:
        c = stack.pop()
        if c in seen or c in protected:
            continue
        seen.add(c)
        out.append(c)
        stack.extend(children.get(c, []))
    return out


def _pid_alive(pid):
    try:
        from .heartbeat import _alive
        return bool(_alive(int(pid)))
    except Exception:  # noqa: BLE001
        return False


def kill_tree(proc):
    """Kill a spawned child and every descendant (zero orphans). Windows: taskkill /F /T on the child and on
    each descendant pid (never on this process or an ancestor). POSIX: SIGKILL the child's process group
    (it was started in its own session), then any descendant that left the group.
    Returns the descendant pids that were targeted, for the log / tests."""
    pid = int(proc.pid)
    if pid == os.getpid():
        return []
    desc = _descendants(pid)
    if os.name == "nt":
        for target in desc + [pid]:
            if target == os.getpid():
                continue
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(target)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = None
        if pgid is not None and pgid == pid and pgid != os.getpgid(0):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        for target in desc + [pid]:
            try:
                os.kill(target, signal.SIGKILL)
            except OSError:
                pass
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass
    deadline = time.time() + 5.0
    while time.time() < deadline and any(_pid_alive(d) for d in desc):
        time.sleep(0.05)
    return desc


def _wait_child(proc, timeout, result_path=None):
    """Wait for the child. Returns its exit code, or None after killing its tree on timeout.
    A child that finished (result file written and closed) but whose interpreter exit hangs is given a
    short grace period and then has its tree killed; its result is kept."""
    t0 = time.time()
    while True:
        rc = proc.poll()
        if rc is not None:
            return rc
        el = time.time() - t0
        if el > timeout:
            if result_path and os.path.exists(result_path) and os.path.exists(result_path + ".done"):
                kill_tree(proc)
                return 0
            kill_tree(proc)
            return None
        time.sleep(0.05)


def _read_shape(path):
    from OCP.BRepTools import BRepTools
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shape
    sh = TopoDS_Shape()
    BRepTools.Read_s(sh, path, BRep_Builder())
    return sh


def _write_shape(shape, path):
    from OCP.BRepTools import BRepTools
    BRepTools.Write_s(shape, path)


def common_in_child(a, b, timeout, fuzzy=(0.0, 0.01, 0.03)):
    """impeller._common(a, b, fuzzy) in a killable child process with a time limit.

    Returns (shape_or_None, method, error). Raises TimeoutError after killing the child's process tree.
    POSIX: fork (the shapes are inherited, no serialisation of the inputs). Windows (no fork): the two
    shapes go to BRep files and a fresh `python -m meshsolid.occ_child common ...` process runs the boolean.
    MESHSOLID_NO_FORK=1 forces the spawned-process path (used by the tests on Linux)."""
    from .occ_child import _use_fork as use_fork
    d = tempfile.mkdtemp(prefix="mscommon_")
    pa, pb, pout, pres = (os.path.join(d, n) for n in ("a.brep", "b.brep", "out.brep", "result.json"))
    try:
        if use_fork():
            pid = os.fork()
            if pid == 0:                                   # child: own process group, so grandchildren die too
                code = 1
                try:
                    try:
                        os.setpgid(0, 0)
                    except OSError:
                        pass
                    code = _common_job(None, None, pout, pres, fuzzy, shapes=(a, b))
                except BaseException:  # noqa: BLE001
                    code = 1
                finally:
                    os._exit(code)
            proc = _ForkProc(pid)
        else:
            _write_shape(a, pa)
            _write_shape(b, pb)
            proc = subprocess.Popen([sys.executable, "-m", "meshsolid.occ_child", "common", pa, pb, pout, pres,
                                     json.dumps(list(fuzzy))],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, env=_child_env(), **_spawn_kw())
        rc = _wait_child(proc, float(timeout), pres)
        if rc is None:
            raise TimeoutError(f"boolean exceeded {float(timeout):g} s")
        res = {}
        if os.path.exists(pres):
            try:
                with open(pres) as f:
                    res = json.load(f)
            except (OSError, ValueError):
                res = {}
        if rc != 0 and not res:
            return None, None, f"child exited with code {rc}"
        if res.get("error"):
            return None, res.get("method"), res["error"]
        if not res.get("has_shape") or not os.path.exists(pout):
            return None, res.get("method"), None
        return _read_shape(pout), res.get("method"), None
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


class _ForkProc:
    """Minimal Popen-like view of a forked pid."""

    def __init__(self, pid):
        self.pid = int(pid)
        self.returncode = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        try:
            done, status = os.waitpid(self.pid, os.WNOHANG)
        except ChildProcessError:
            self.returncode = -1
            return self.returncode
        if done:
            self.returncode = os.waitstatus_to_exitcode(status)
            return self.returncode
        return None

    def kill(self):
        try:
            os.kill(self.pid, signal.SIGKILL)
        except OSError:
            pass

    def wait(self, timeout=None):
        t0 = time.time()
        while self.poll() is None:
            if timeout is not None and time.time() - t0 > timeout:
                raise subprocess.TimeoutExpired("fork", timeout)
            time.sleep(0.02)
        return self.returncode


def _common_job(pa, pb, pout, pres, fuzzy, shapes=None):
    from . import impeller as I
    res = {}
    hang = os.environ.get("MESHSOLID_TEST_BLADE_TRIM_HANG_PIDFILE", "")
    if hang:                                           # test hook: stand-in for a hung boolean
        g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        with open(hang, "w") as f:
            f.write(f"{os.getpid()} {g.pid}")
        time.sleep(600)
    try:
        if shapes is None:
            a, b = _read_shape(pa), _read_shape(pb)
        else:
            a, b = shapes
        I._COMMON_LAST["method"] = None
        out = I._common(a, b, tuple(fuzzy))
        res["method"] = I._COMMON_LAST["method"]
        if out is not None:
            _write_shape(out, pout)
            res["has_shape"] = True
        else:
            res["has_shape"] = False
        code = 0
    except BaseException as ex:  # noqa: BLE001
        res["error"] = f"{type(ex).__name__}: {ex}"
        code = 1
    tmp = pres + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, pres)
    open(pres + ".done", "w").close()
    return code


def _main(pin, pjob, pout):
    from OCP.BRepTools import BRepTools
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shape
    sh = TopoDS_Shape(); BRepTools.Read_s(sh, pin, BRep_Builder())
    with open(pjob) as f:
        job = json.load(f)
    E = _edges(sh); M = np.array([edge_midpoint(e) for e in E])
    sel = []
    for it in job["edges"]:
        d = np.linalg.norm(M - np.asarray(it["mid"]), axis=1); i = int(np.argmin(d))
        if d[i] > 1e-6 * max(1.0, float(np.abs(M).max())):
            return 3                                   # edge not found again: refuse rather than guess
        sel.append((E[i], it["r"]))
    res = fillet(sh, sel)
    if res is None:
        return 2
    BRepTools.Write_s(res, pout)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "common":
        _, _, pa, pb, pout, pres, fz = sys.argv[:7]
        sys.exit(_common_job(pa, pb, pout, pres, json.loads(fz)))
    sys.exit(_main(*sys.argv[1:4]))
