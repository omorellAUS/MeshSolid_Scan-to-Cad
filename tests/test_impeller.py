import inspect

import numpy as np
import pytest
import trimesh

from meshsolid import impeller as I
from meshsolid.errors import BuilderFailed


def _rotor(n_blades, r_in=10.0, r_out=40.0, teeth_only=False):
    parts = [trimesh.creation.cylinder(radius=r_out, height=4.0, sections=256)]
    parts[0].apply_translation([0, 0, 2.0])
    for k in range(n_blades):
        a = 2 * np.pi * k / n_blades
        if teeth_only:      # gear-like: short teeth in a thin ring at the OD
            b = trimesh.creation.box([3.0, 1.5, 4.0]); b.apply_translation([r_out + 1.0, 0, 2.0])
        else:               # blade: thin radial sheet from the hub to the rim, standing on the disc
            b = trimesh.creation.box([r_out - r_in, 1.2, 8.0]); b.apply_translation([(r_in + r_out) / 2, 0, 8.0])
        b = b.subdivide().subdivide().subdivide()
        b.apply_transform(trimesh.transformations.rotation_matrix(a, [0, 0, 1]))
        parts.append(b)
    m = trimesh.util.concatenate(parts)
    return m.subdivide_to_size(1.0) if hasattr(m, "subdivide_to_size") else m


def test_probe_finds_blades():
    n, info = I.probe(_rotor(9))
    assert n == 9, info


def test_probe_rejects_turned_body_and_gear():
    n, _ = I.probe(_rotor(0))
    assert n is None
    n, _ = I.probe(_rotor(24, teeth_only=True))
    assert n is None


def test_edge_round_recovers_radius():
    rho, t2 = 0.6, 1.0
    h = np.linspace(0.02, 1.5, 15)
    w = np.where(h < rho, t2 - rho + np.sqrt(np.clip(rho ** 2 - (rho - h) ** 2, 0, None)), t2)
    out = I.edge_round(h, w)
    assert abs(out["rho"] - rho) < 0.05 and abs(out["half_t"] - t2) < 0.05


def test_impeller_uses_full_mesh_when_recognition_is_decimated(tmp_path, monkeypatch):
    """When recognition is reduced, impeller probe/build see the full mesh; auto fallthrough keeps the reduced copy."""
    from meshsolid import gear as G
    from meshsolid import impeller_run as IR
    from meshsolid import pipeline as P
    from meshsolid import screw as SC
    from meshsolid.pipeline import CURRENT, Params, run

    dense = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    stl = tmp_path / "dense.stl"
    dense.export(stl)
    target = 200
    seen = {}

    def fake_probe_yes(mesh):
        seen["probe"] = mesh
        seen["full"] = CURRENT.get("deviation_mesh")
        return 8, {"reason": "forced impeller"}

    def fake_run_impeller(mesh, rep, *args, **kwargs):
        seen["run"] = mesh
        rep["status"] = "ok"
        rep["end_reason"] = "ok"
        return rep, object()

    monkeypatch.setattr(I, "probe", fake_probe_yes)
    monkeypatch.setattr(IR, "run_impeller", fake_run_impeller)
    rep, *_ = run(str(stl), str(tmp_path / "hit.step"), str(tmp_path / "hit.json"),
                  Params(decimate_for_recognition=target, impeller="auto"))

    dinfo = rep.get("decimation") or {}
    assert dinfo, "expected decimate_for_recognition to keep a full deviation mesh"
    full_faces = int(dinfo["deviation_faces"])
    rec_faces = int(dinfo["to_faces"])
    assert rec_faces < full_faces
    assert seen.get("full") is not None
    assert len(seen["probe"].faces) == full_faces
    assert len(seen["run"].faces) == full_faces
    assert len(seen["probe"].faces) != rec_faces
    notes = " ".join(rep.get("notes") or [])
    assert "full un-decimated mesh" in notes, notes

    general = {}

    def fake_probe_no(mesh):
        seen["probe_fallthrough"] = mesh
        return None, {"reason": "not an impeller"}

    def fake_segment(mesh, sp=None, rng_seed=0):
        general["mesh"] = mesh
        raise RuntimeError("captured general-path mesh")

    monkeypatch.setattr(I, "probe", fake_probe_no)
    monkeypatch.setattr(G, "analyse", lambda mesh, tol: (None, {"reason": "mocked"}))
    monkeypatch.setattr(SC, "analyse", lambda mesh, tol: (None, {"reason": "mocked"}))
    monkeypatch.setattr(P, "segment", fake_segment)
    try:
        run(str(stl), str(tmp_path / "miss.step"), str(tmp_path / "miss.json"),
            Params(decimate_for_recognition=target, impeller="auto"))
    except RuntimeError as ex:
        assert "captured general-path mesh" in str(ex)
    assert len(seen["probe_fallthrough"].faces) == full_faces
    assert general.get("mesh") is not None
    assert len(general["mesh"].faces) == rec_faces
    miss_notes = []
    miss_path = tmp_path / "miss.json"
    if miss_path.exists():
        import json
        miss_notes = json.loads(miss_path.read_text(encoding="utf-8")).get("notes") or []
    current_notes = (CURRENT.get("rep") or {}).get("notes") or []
    fallthrough_notes = " ".join(list(miss_notes) + list(current_notes))
    assert "full un-decimated mesh" not in fallthrough_notes, fallthrough_notes


def test_hub_rim_crossing_uses_wide_retry_when_spline_ends_short_of_r_te():
    """Cummins hub data stops ~0.07 mm short of r_te (68.859 vs 68.9254)."""
    r_end, r_te = 68.859, 68.9254
    rinc, zdrop = 2.7, 6.0
    r = np.r_[np.linspace(20.0, r_end - rinc, 50),
              (r_end - rinc) + rinc * np.sin(np.linspace(0, np.pi / 2, 12))[1:]]
    z = np.r_[np.linspace(10.0, 3.0, 50),
              3.0 - zdrop * (1 - np.cos(np.linspace(0, np.pi / 2, 12)))[1:]]
    T, S = r - z, r + z
    order = np.argsort(T)
    T, S = T[order], S[order]
    hsp, _ = I.smooth_curve(T, S, n_knots=14)
    assert abs(float((hsp(hsp.t1) + hsp.t1) / 2) - r_end) < 0.02

    with pytest.raises(BuilderFailed, match="no crossing"):
        I.t_at_r(hsp, r_te, T.min(), T.max() + 10)

    info = {}
    th1, hsp_w = I.t_at_r_wide(hsp, r_te, T.min(), T.max() + 10)
    if hsp_w is not hsp:
        info["hub_end_secant_widened"] = True
        hsp = hsp_w
    assert info.get("hub_end_secant_widened") is True
    assert abs(float((hsp(th1) + th1) / 2) - r_te) < 1e-6
    I.MerCurve(hsp, T.min(), th1)

    src = inspect.getsource(I.analyse)
    assert "th1, hsp_w = t_at_r_wide(hsp, r_te, T.min(), T.max() + 10)" in src
    assert 'info["hub_end_secant_widened"] = True' in src
