"""2.0.8 PR E impeller hardening: P1 spline-fit fallback + grid capture, P3 impeller stage limits,
P5 clean stop in auto on a confident probe failure, and --tol wiring into the impeller build."""
import numpy as np
import pytest

from meshsolid import impeller as I
from meshsolid.exitcodes import exit_code


def _side_samples(seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.0, 1.0, 60000); v = rng.uniform(0.0, 1.0, 60000)
    side = np.where(rng.random(len(p)) < 0.5, 1, -1)
    dl = side * (0.04 + 0.01 * p + 0.005 * v) + rng.normal(0, 2e-4, len(p))
    rr = 20 + 60 * p
    inner = (p > 0.03) & (p < 0.97) & (v > 0.0) & (v < 0.92)
    return p, v, dl, side, rr, inner


# ------------------------------------------------------------------ P1
def test_fit_sides_falls_back_to_regular_grid_when_every_spline_raises(tmp_path, monkeypatch):
    import scipy.interpolate as SI

    def boom(*a, **k):
        raise ValueError("fitpack fail")
    monkeypatch.setattr(SI, "RectBivariateSpline", boom)
    monkeypatch.setattr(SI, "LSQBivariateSpline", boom)
    fits, stats = I._fit_sides(*_side_samples(), diag_dir=tmp_path)
    for sg in (1, -1):
        assert stats[sg]["grid_fit_fallback"].startswith("regular_grid_fallback (")
        assert "fitpack fail" in stats[sg]["grid_fit_fallback"]
        q = np.linspace(0.05, 0.95, 30); w = np.linspace(0.02, 0.9, 30)
        val = np.asarray(fits[sg](q, w), float)
        assert val.shape == q.shape and np.all(np.isfinite(val))
        assert np.all(np.sign(val) == sg)
        ext = np.asarray(fits[sg](np.array([-0.05, 1.05]), np.array([0.5, 1.05])), float)   # _Ext2 continuation
        assert np.all(np.isfinite(ext))
        cap = tmp_path / f"impeller_grid_side_{sg}.npz"
        assert stats[sg]["grid_capture"] == str(cap) and cap.exists()
        z = np.load(cap)
        assert {"pc", "vc", "G", "cnt", "sg", "errors"} <= set(z.files)
        assert int(z["sg"]) == sg and any("fitpack fail" in e for e in z["errors"])
        assert z["G"].shape == (len(z["pc"]), len(z["vc"]))


def test_fit_sides_unchanged_when_splines_succeed(tmp_path):
    fits, stats = I._fit_sides(*_side_samples(), diag_dir=tmp_path)
    for sg in (1, -1):
        assert "grid_capture" not in stats[sg]
        assert not str(stats[sg]["grid_fit_fallback"]).startswith("regular_grid_fallback")
    assert not list(tmp_path.glob("*.npz"))


def test_grid_capture_dir_defaults_to_job_folder(tmp_path, monkeypatch):
    from meshsolid import pipeline as P
    monkeypatch.setitem(P.CURRENT, "report_path", str(tmp_path / "job.report.json"))
    assert I._grid_capture_dir() == tmp_path
    monkeypatch.setitem(P.CURRENT, "report_path", None)
    assert I._grid_capture_dir() is None


def test_grid_capture_errors_never_raise(tmp_path):
    blocker = tmp_path / "file"; blocker.write_text("x")
    g = np.zeros((3, 3))
    assert I._save_grid_capture(blocker, 1, [0, 1, 2], [0, 1, 2], g, g, ["e"]) is None
    assert I._save_grid_capture(None, 1, [0, 1, 2], [0, 1, 2], g, g, ["e"]) is None


def test_grid_interp_derivatives_match_linear_field():
    pc = np.linspace(0, 1, 7); vc = np.linspace(0, 1, 5)
    PP, VV = np.meshgrid(pc, vc, indexing="ij")
    g = I._GridInterp2(pc, vc, 2.0 * PP - 3.0 * VV + 1.0)
    q = np.array([0.3, 0.55]); w = np.array([0.2, 0.7])
    assert np.allclose(g.ev(q, w), 2.0 * q - 3.0 * w + 1.0)
    assert np.allclose(g.ev(q, w, dx=1), 2.0) and np.allclose(g.ev(q, w, dy=1), -3.0)
    assert np.allclose(g(q, w), g.ev(q, w))


# ------------------------------------------------------------------ P3
def test_stage_limits_include_calibrated_impeller_stages():
    from meshsolid.pipeline import Params
    lim = Params().stage_limits
    assert lim["impeller_probe"] == 120.0
    assert lim["impeller"] == 3000.0


# ------------------------------------------------------------------ P5
def _probe_fields(nb=16):
    return {"votes": [nb] * 4, "tangential_area_frac": 0.42, "rim_radius": 70.0,
            "reason": "N-fold blades at all radii"}


def test_confidence_predicate():
    from meshsolid.pipeline import _is_confident_impeller_probe as conf
    assert conf(16, _probe_fields())
    assert conf(16, {"votes": [8, 16, 16, 16], "tangential_area_frac": 0.4,
                     "splitter": {"n_full": 8, "n_splitter": 8}})
    assert not conf(16, {"reason": "forced"})
    assert not conf(None, _probe_fields())
    assert not conf(16, _probe_fields() | {"votes": [16, 16, 15, 16]})
    assert not conf(16, _probe_fields() | {"tangential_area_frac": 0.1})
    assert not conf(4, _probe_fields(4))


def _box_stl(tmp_path):
    from meshsolid import synthetic as S
    m = S.to_scan(S.box_with_hole()[0], edge=1.0, noise=0.01)
    p = tmp_path / "b.stl"; m.export(p)
    return p


def test_auto_confident_impeller_failure_stops_with_exit_4(tmp_path, monkeypatch):
    pytest.importorskip("pymeshlab")
    from meshsolid import impeller_run as IR
    from meshsolid import pipeline as P
    p = _box_stl(tmp_path)
    monkeypatch.setattr(I, "probe", lambda mesh: (16, _probe_fields()))

    def boom(*a, **k):
        raise ValueError("no crossing")
    monkeypatch.setattr(IR, "run_impeller", boom)
    general = []

    def seg(*a, **k):
        general.append(1)
        raise RuntimeError("general method reached")
    monkeypatch.setattr(P, "segment", seg)
    out = tmp_path / "o.step"
    rep, shape, *_ = P.run(str(p), str(out), str(tmp_path / "r.json"), P.Params())
    assert rep["status"] == "failed" and rep["end_reason"] == "builder_failed"
    assert exit_code(rep) == 4
    assert shape is None and not out.exists()
    assert "no crossing" in rep["failure_detail"]["reason"]
    assert rep["failure_detail"]["builder"] == "impeller"
    assert not general and "segmentation" not in rep["stages"] and "gear_screw_detect" not in rep["stages"]
    rec = {r["name"]: r for r in rep["recognisers"]}
    assert rec["impeller"]["status"] == "failed"
    assert rec["impeller"]["fell_through_to"] == "none (confident impeller probe)"


def test_auto_unconfident_probe_still_falls_through(tmp_path, monkeypatch):
    pytest.importorskip("pymeshlab")
    from meshsolid import impeller_run as IR
    from meshsolid.pipeline import Params, run
    p = _box_stl(tmp_path)
    monkeypatch.setattr(I, "probe", lambda mesh: (16, {"reason": "forced"}))

    def boom(*a, **k):
        raise ValueError("no crossing")
    monkeypatch.setattr(IR, "run_impeller", boom)
    rep, *_ = run(str(p), str(tmp_path / "o.step"), str(tmp_path / "r.json"), Params())
    assert rep["status"] == "ok"
    assert any("impeller recognition failed" in w for w in rep.get("warnings", []))


# ------------------------------------------------------------------ --tol wiring
def _synthetic_spec():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_2072_blade_step_caps import _synthetic_spec as mk
    return mk()


def test_build_forwards_tol_to_bspline_surface(monkeypatch):
    seen = []
    orig = I._bspline_surface

    def spy(G, tol=2e-3):
        seen.append(tol)
        return orig(G, tol=tol)
    monkeypatch.setattr(I, "_bspline_surface", spy)
    _, info = I.build(_synthetic_spec(), 8.0, log=lambda *a: None, tol=0.01)
    assert seen and all(t == 0.01 for t in seen) and info["tol"] == 0.01
    seen.clear()
    _, info = I.build(_synthetic_spec(), 8.0, log=lambda *a: None)
    assert seen and all(t == 2e-3 for t in seen) and info["tol"] == 2e-3


def test_run_impeller_passes_tol_into_build(monkeypatch, tmp_path):
    from meshsolid import impeller_run as IR
    from meshsolid.pipeline import Params
    seen = {}

    class _Spec:
        info: dict = {}
    monkeypatch.setattr(I, "analyse", lambda mesh, **k: _Spec())
    monkeypatch.setattr(I, "scan_bore", lambda spec, mesh: 8.0)

    def fake_build(spec, bore, **k):
        seen.update(k)
        raise RuntimeError("stop after capture")
    monkeypatch.setattr(I, "build", fake_build)
    with pytest.raises(RuntimeError, match="stop after capture"):
        IR.run_impeller(None, {"stages": {}}, Params(), 0.0123, 0.1, 0.2, out_step=str(tmp_path / "o.step"))
    assert seen.get("tol") == 0.0123
