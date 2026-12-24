"""2.0.8 PR C: local_trim retry early-exit when free edges do not improve, maker_volume early-exit
on retry rounds, and per-region trim failure diagnostics (region_trim_diag)."""
import trimesh

from meshsolid import build_local as BL
from meshsolid import pipeline as P
from meshsolid.exitcodes import exit_code
from meshsolid.segment import SegParams, segment


def _box_mesh():
    return trimesh.creation.box(extents=[20, 10, 5])


def _box_stl(tmp_path):
    stl = tmp_path / "box.stl"
    _box_mesh().export(stl)
    return stl


def _segmented_box_missing_one_face():
    """Box with one face region released (labels -1): every region keeps a piece, but the shell
    stays open, so MakerVolume is attempted and fails and sewing reports free edges."""
    m = _box_mesh()
    regions, labels, _info = segment(m, SegParams())
    rid = regions[0].id
    labels = labels.copy()
    labels[labels == rid] = -1
    return m, labels, [r for r in regions if r.id != rid]


class _MvSpy:
    def __init__(self, monkeypatch):
        self.calls = 0
        orig = BL._assemble_volume

        def spy(*a, **k):
            self.calls += 1
            return orig(*a, **k)

        monkeypatch.setattr(BL, "_assemble_volume", spy)


def test_retry_stops_when_free_edges_do_not_improve(tmp_path, monkeypatch):
    stl = _box_stl(tmp_path)
    calls = []

    def fake_build_local(mesh, labels, regions, tol, volume_offset=0.0, prev_free_edges=None, **_kw):
        calls.append(prev_free_edges)
        n = len(calls)
        # every call fails; each call reports a different small region without a piece so that the
        # drop-faceless retry rounds would otherwise continue to retry 2
        rid = sorted(r.id for r in regions)[0]
        free = {1: 10, 2: 11}.get(n, 12)
        return BL.LocalBuildResult(ok=False, reason="fake open shell", free_edges=free,
                                   regions_without_piece=[rid])

    monkeypatch.setattr(P, "build_local", fake_build_local)
    rep, shape, *_ = P.run(stl, tmp_path / "o.step", tmp_path / "o.json",
                           P.Params(builder="local", drop_faceless_rounds=2, drop_faceless_area_frac=1.0))
    attempts = rep["stages"]["build"]["attempts"]
    methods = [a.get("method") for a in attempts]
    assert methods.count("local_trim") == 1, methods
    assert "local_trim_retry1" in methods, methods
    assert "local_trim_retry2" not in methods, methods
    assert len(calls) == 2, calls
    assert calls[0] is None and calls[1] == 10, calls
    r1 = next(a for a in attempts if a.get("method") == "local_trim_retry1")
    assert r1.get("early_exit_reason") == "free_edges did not improve (10 -> 11)", r1
    assert rep["status"] == "failed"


def test_retry_continues_when_free_edges_improve(tmp_path, monkeypatch):
    stl = _box_stl(tmp_path)
    calls = []

    def fake_build_local(mesh, labels, regions, tol, volume_offset=0.0, prev_free_edges=None, **_kw):
        calls.append(prev_free_edges)
        rid = sorted(r.id for r in regions)[0]
        free = {1: 10, 2: 6}.get(len(calls), 4)
        return BL.LocalBuildResult(ok=False, reason="fake open shell", free_edges=free,
                                   regions_without_piece=[rid])

    monkeypatch.setattr(P, "build_local", fake_build_local)
    rep, _shape, *_ = P.run(stl, tmp_path / "o.step", tmp_path / "o.json",
                            P.Params(builder="local", drop_faceless_rounds=2, drop_faceless_area_frac=1.0))
    attempts = rep["stages"]["build"]["attempts"]
    methods = [a.get("method") for a in attempts]
    assert "local_trim_retry1" in methods and "local_trim_retry2" in methods, methods
    assert calls == [None, 10, 6], calls
    assert not any(a.get("early_exit_reason") for a in attempts), attempts


def test_maker_volume_skipped_on_retry_when_free_edges_do_not_improve(monkeypatch):
    m, labels, regions = _segmented_box_missing_one_face()
    base = BL.build_local(m, labels, regions, 0.01)
    assert not base.ok and base.free_edges > 0, (base.ok, base.free_edges, base.reason)
    assert len(base.assembly_attempts) == 6
    spy = _MvSpy(monkeypatch)
    r = BL.build_local(m, labels, regions, 0.01, prev_free_edges=base.free_edges)
    assert spy.calls == 0
    assert not r.ok
    assert r.maker_volume_skipped == f"free_edges did not improve ({base.free_edges} -> {base.free_edges})"
    assert r.early_exit_reason == r.maker_volume_skipped
    assert r.assembly_attempts == []
    assert r.free_edges == base.free_edges
    j = r.to_json()
    assert j["maker_volume_skipped"] == r.maker_volume_skipped
    assert j["early_exit_reason"] == r.early_exit_reason


def test_maker_volume_still_runs_on_retry_when_free_edges_improve(monkeypatch):
    m, labels, regions = _segmented_box_missing_one_face()
    spy = _MvSpy(monkeypatch)
    r = BL.build_local(m, labels, regions, 0.01, prev_free_edges=50)
    assert spy.calls == 6
    assert r.maker_volume_skipped == "" and r.early_exit_reason == ""
    assert "maker_volume_skipped" not in r.to_json()


def test_region_trim_diag_lists_regions_with_free_edges():
    m, labels, regions = _segmented_box_missing_one_face()
    r = BL.build_local(m, labels, regions, 0.01)
    assert not r.ok and r.free_edges > 0
    diag = r.to_json().get("region_trim_diag")
    assert diag, r.to_json().keys()
    near = {int(k): int(v) for k, v in r.free_edges_near_regions.items()}
    assert {d["region"] for d in diag} == {k for k, v in near.items() if v > 0}
    for d in diag:
        assert d["free_edges_near"] == near[d["region"]]
        assert "free_edges" in d["issues"]
        assert d["kind"] == "plane" and "area_ratio" in d
    keys = [(-d["free_edges_near"], d["region"]) for d in diag]
    assert keys == sorted(keys)


def test_region_trim_diag_lists_regions_without_kept_piece():
    m = _box_mesh()
    regions, labels, _info = segment(m, SegParams())
    r = BL.build_local(m, labels, regions, 0.01, keep_frac=1.01)
    assert not r.ok and set(r.regions_without_piece) == {x.id for x in regions}
    diag = r.to_json().get("region_trim_diag")
    assert diag and {d["region"] for d in diag} == set(r.regions_without_piece)
    for d in diag:
        assert "no_kept_piece" in d["issues"]
        assert d["n_tools"] == 4 and d["best_frac"] == 1.0 and d["area"] > 0


def test_normal_passing_local_trim_unchanged(tmp_path, monkeypatch):
    stl = _box_stl(tmp_path)
    spy = _MvSpy(monkeypatch)
    step = tmp_path / "ok.step"
    rep, shape, *_ = P.run(stl, step, tmp_path / "ok.json", P.Params(builder="local"))
    assert rep["status"] == "ok", rep.get("failure")
    assert exit_code(rep) == 0
    assert step.exists() and shape is not None
    assert spy.calls >= 1
    local = [a for a in rep["stages"]["build"]["attempts"] if a.get("method", "").startswith("local_trim")]
    assert local and local[0]["ok"] and local[0]["method"] == "local_trim+maker_volume"
    for a in local:
        assert "maker_volume_skipped" not in a and "early_exit_reason" not in a
        assert "region_trim_diag" not in a
