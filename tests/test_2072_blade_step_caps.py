"""2.0.7.2 blade sub-step heartbeats / start lines and the killable blade-trim time cap (exit 4)."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from meshsolid import impeller as I
from meshsolid import occ_child as C
from meshsolid.errors import BladeTrimTimeout, BuilderFailed
from meshsolid.exitcodes import exit_code


def _synthetic_spec():
    """Open 8-blade wheel: straight hub (r 10, z 20 -> r 40, z 2), straight tip line, radial blades of
    constant angular half-thickness 0.05 rad. Builds to one valid solid in a few seconds."""
    from scipy.interpolate import RectBivariateSpline, UnivariateSpline
    F = I.Frame(np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))

    def lin(r0, z0, r1, z1):
        t0, t1 = r0 - z0, r1 - z1
        s0, s1 = r0 + z0, r1 + z1
        xs = [min(t0, t1) - 5, max(t0, t1) + 5]
        ys = [s0 + (s1 - s0) / (t1 - t0) * (x - t0) for x in xs]
        us = UnivariateSpline(xs, ys, k=1, s=0)
        return (lambda x, nu=0: us(x, nu)), min(t0, t1), max(t0, t1)

    fh, a, b = lin(10, 20, 40, 2)
    fs, c, d = lin(14, 22, 40, 10)
    sp = I.Spec(frame=F, N=8)
    sp.hub = I.MerCurve(I._Ext1(fh, a, b), a, b)
    sp.shroud = I.MerCurve(I._Ext1(fs, c, d), c, d)
    sp.hub_spline = I._Ext1(fh, a - 10, b + 10)
    sp.hub_t = (a, b)
    sp.z_le = 20.0
    sp.r_te = 40.0
    pp = np.linspace(0, 1, 8)
    vv = np.linspace(0, 1, 6)
    sp.camber = I._Ext2(RectBivariateSpline(pp, vv, np.zeros((8, 6)), kx=3, ky=3))
    sp.sides = {1: I._Ext2(RectBivariateSpline(pp, vv, np.full((8, 6), 0.05), kx=3, ky=3)),
                -1: I._Ext2(RectBivariateSpline(pp, vv, np.full((8, 6), -0.05), kx=3, ky=3))}
    sp.floor = None
    sp.le_round = None
    return sp


def _boxes():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    return BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape(), BRepPrimAPI_MakeCylinder(3.0, 20.0).Shape()


def _vol(s):
    from meshsolid import occ_util as U
    return U.volume(s)


# ------------------------------------------------------------------ sub-step logs and heartbeat
def test_build_logs_start_of_each_substep_and_sets_heartbeat_stage(tmp_path, monkeypatch):
    from meshsolid import pipeline as P
    from meshsolid.heartbeat import stage_path
    report = tmp_path / "r.report.json"
    monkeypatch.setitem(P.CURRENT, "report_path", str(report))
    seen = []
    logs = []

    def log(*a):
        msg = " ".join(str(x) for x in a)
        logs.append(msg)
        if msg.startswith("[impeller] start "):
            try:
                seen.append(open(stage_path(report), encoding="utf-8").read().strip())
            except OSError:
                seen.append(None)

    shape, info = I.build(_synthetic_spec(), 8.0, log=log)
    assert info["valid_solid"] is True and info["n_solids"] == 1
    starts = [m for m in logs if m.startswith("[impeller] start ")]
    assert starts == ["[impeller] start hub_revolve", "[impeller] start envelope", "[impeller] start blade_slab",
                      "[impeller] start blade_trim", "[impeller] start fuse_blades"]
    assert seen == ["impeller.hub_revolve", "impeller.envelope", "impeller.blade_slab",
                    "impeller.blade_trim", "impeller.fuse_blades"]
    # the start line comes before the step's own completion line, so a hang inside it is never silent
    assert logs.index("[impeller] start hub_revolve") < next(i for i, m in enumerate(logs) if "hub revolved" in m)
    assert logs.index("[impeller] start blade_trim") < next(i for i, m in enumerate(logs) if "blade trimmed" in m)


def test_substep_without_report_path_only_logs(monkeypatch):
    from meshsolid import pipeline as P
    monkeypatch.setitem(P.CURRENT, "report_path", None)
    logs = []
    I._substep("blade_trim", lambda *a: logs.append(" ".join(map(str, a))))
    assert logs == ["[impeller] start blade_trim"]


# ------------------------------------------------------------------ normal blade trim in the worker
@pytest.mark.parametrize("nofork", ["0", "1"])
def test_blade_trim_in_child_matches_inline_common(monkeypatch, nofork):
    monkeypatch.setenv("MESHSOLID_NO_FORK", nofork)
    a, b = _boxes()
    ref = I._common(a, b)
    ref_method = I._COMMON_LAST["method"]
    out = I._blade_trim_common(a, b, log=lambda *x: None)
    assert out is not None and not out.IsNull()
    assert abs(_vol(out) - _vol(ref)) < 1e-6
    assert I._COMMON_LAST["method"] == ref_method == "exact"


def test_build_with_worker_matches_inline_build(monkeypatch):
    monkeypatch.setenv(I.BLADE_TRIM_TIMEOUT_ENV, "0")          # inline, as before
    _, inline = I.build(_synthetic_spec(), 8.0, log=lambda *x: None)
    monkeypatch.delenv(I.BLADE_TRIM_TIMEOUT_ENV)
    for nofork in ("0", "1"):
        monkeypatch.setenv("MESHSOLID_NO_FORK", nofork)
        _, worker = I.build(_synthetic_spec(), 8.0, log=lambda *x: None)
        assert worker["valid_solid"] is True
        assert abs(worker["volume"] - inline["volume"]) < 1e-6
        assert worker["blade_trim_boolean"] == inline["blade_trim_boolean"]


def test_timeout_default_and_env(monkeypatch):
    monkeypatch.delenv(I.BLADE_TRIM_TIMEOUT_ENV, raising=False)
    assert I.blade_trim_timeout_s() == 300.0
    monkeypatch.setenv(I.BLADE_TRIM_TIMEOUT_ENV, "450")
    assert I.blade_trim_timeout_s() == 450.0
    monkeypatch.setenv(I.BLADE_TRIM_TIMEOUT_ENV, "nonsense")
    assert I.blade_trim_timeout_s() == 300.0


# ------------------------------------------------------------------ timeout kills the worker tree
def test_kill_tree_leaves_no_orphan_grandchild(tmp_path):
    pidfile = tmp_path / "pids.txt"
    code = ("import subprocess,sys,time,os\n"
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'])\n"
            "open(sys.argv[1],'w').write(str(os.getpid())+' '+str(p.pid))\n"
            "time.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, str(pidfile)], **C._spawn_kw())
    try:
        deadline = time.time() + 20
        while not pidfile.exists() and time.time() < deadline:
            time.sleep(0.05)
        child, grandchild = [int(x) for x in pidfile.read_text().split()]
        assert C._pid_alive(child) and C._pid_alive(grandchild)
        targeted = C.kill_tree(proc)
        assert grandchild in targeted
        deadline = time.time() + 10
        while time.time() < deadline and (C._pid_alive(child) or C._pid_alive(grandchild)):
            time.sleep(0.05)
        assert not C._pid_alive(child)
        assert not C._pid_alive(grandchild)
        assert C._pid_alive(os.getpid())
    finally:
        if proc.poll() is None:
            C.kill_tree(proc)


@pytest.mark.parametrize("nofork", ["0", "1"])
def test_blade_trim_timeout_kills_worker_tree_and_raises_builder_failed(tmp_path, nofork):
    pidfile = tmp_path / "pids.txt"
    code = ("import sys\nfrom OCP.BRepPrimAPI import BRepPrimAPI_MakeBox\nfrom meshsolid import impeller as I\n"
            "from meshsolid.errors import BladeTrimTimeout\n"
            "box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()\n"
            "try:\n    I._blade_trim_common(box, box, log=print)\n"
            "except BladeTrimTimeout as e:\n    print('TIMEOUT', e.stage, e.builder, flush=True); sys.exit(0)\n"
            "print('NO TIMEOUT'); sys.exit(3)\n")
    env = dict(os.environ, MESHSOLID_NO_FORK=nofork, MESHSOLID_BLADE_TRIM_TIMEOUT_S="4",
               MESHSOLID_TEST_BLADE_TRIM_HANG_PIDFILE=str(pidfile),
               PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(C.__file__))))
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TIMEOUT impeller blade_trim" in r.stdout
    assert "worker process tree killed" in r.stdout
    assert time.time() - t0 < 60
    worker, grandchild = [int(x) for x in pidfile.read_text().split()]
    deadline = time.time() + 10
    while time.time() < deadline and (C._pid_alive(worker) or C._pid_alive(grandchild)):
        time.sleep(0.05)
    assert not C._pid_alive(worker)
    assert not C._pid_alive(grandchild)


def test_blade_trim_timeout_is_a_builder_failed():
    e = BladeTrimTimeout(300.0)
    assert isinstance(e, BuilderFailed) and e.stage == "impeller" and e.builder == "blade_trim"


def test_pipeline_maps_blade_trim_timeout_to_builder_failed_exit_4(tmp_path, monkeypatch):
    import trimesh
    from meshsolid import impeller_run as IR
    from meshsolid.pipeline import Params, run
    p = tmp_path / "b.stl"
    trimesh.creation.box([10, 10, 10]).export(p)
    monkeypatch.setattr(I, "probe", lambda mesh, *a, **k: (8, {"reason": "forced"}))

    def boom(*a, **k):
        raise BladeTrimTimeout(300.0)
    monkeypatch.setattr(IR, "run_impeller", boom)
    for mode in ("auto", "on"):
        rep, shape, *_ = run(str(p), str(tmp_path / f"o_{mode}.step"), str(tmp_path / f"r_{mode}.json"),
                             Params(impeller=mode))
        assert shape is None
        assert rep["end_reason"] == "builder_failed"
        assert rep["failure_detail"]["builder"] == "blade_trim"
        assert rep["blade_trim_timeout"] == {"timeout_s": 300.0, "step": "blade_trim"}
        assert exit_code(rep) == 4
        assert not (tmp_path / f"o_{mode}.step").exists()
