"""Step 0 (2.1.2): a failed local_trim retry whose free-edge count is unknown
(_attempt_free_edges -> None) must not crash the retry loop with TypeError
(shoe-last run: 'NoneType' >= 'int' at the local_trim_retry comparison)."""
import trimesh

from meshsolid import build_local as BL
from meshsolid import pipeline as P


def _box_stl(tmp_path):
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=[20, 10, 5]).export(stl)
    return stl


def _run_with_free_edges(tmp_path, monkeypatch, free_seq, attempt_seq=None):
    """Drive the local_trim retry loop with fake failed builds.

    free_seq[n-1] is the free_edges value reported by build_local call n (-1 = unknown).
    attempt_seq, when given, overrides what _attempt_free_edges returns per call.
    Returns (report, prev_free_edges passed to each build_local call).
    """
    stl = _box_stl(tmp_path)
    calls = []

    def fake_build_local(mesh, labels, regions, tol, volume_offset=0.0, prev_free_edges=None, **_kw):
        calls.append(prev_free_edges)
        rid = sorted(r.id for r in regions)[0]
        free = free_seq[min(len(calls), len(free_seq)) - 1]
        return BL.LocalBuildResult(ok=False, reason="fake open shell", free_edges=free,
                                   regions_without_piece=[rid])

    monkeypatch.setattr(P, "build_local", fake_build_local)
    if attempt_seq is not None:
        seen = []

        def fake_attempt(b, attempts):
            v = attempt_seq[min(len(seen), len(attempt_seq) - 1)]
            seen.append(v)
            return v

        monkeypatch.setattr(P, "_attempt_free_edges", fake_attempt)
    rep, _shape, *_ = P.run(stl, tmp_path / "o.step", tmp_path / "o.json",
                            P.Params(builder="local", drop_faceless_rounds=2, drop_faceless_area_frac=1.0))
    return rep, calls


def _methods(rep):
    return [a.get("method") for a in rep["stages"]["build"]["attempts"]]


def _assert_no_type_error(rep):
    text = str(rep.get("failure") or "") + str(rep.get("end_reason") or "")
    assert "TypeError" not in text, text
    assert rep.get("end_reason") != "crashed", rep.get("failure")


def test_retry_free_edges_none_with_int_prev_does_not_raise(tmp_path, monkeypatch):
    # local_trim reports 10 free edges; the retry's free-edge count is unknown (None)
    rep, calls = _run_with_free_edges(tmp_path, monkeypatch, [10, -1, -1], attempt_seq=[10, None, None])
    _assert_no_type_error(rep)
    methods = _methods(rep)
    assert "local_trim_retry1" in methods and "local_trim_retry2" in methods, methods
    # unknown retry count must not replace the known previous count
    assert calls == [None, 10, 10], calls
    assert not any(a.get("early_exit_reason") for a in rep["stages"]["build"]["attempts"])


def test_retry_free_edges_none_with_none_prev_does_not_raise(tmp_path, monkeypatch):
    # every attempt's free-edge count is unknown
    rep, calls = _run_with_free_edges(tmp_path, monkeypatch, [-1, -1, -1], attempt_seq=[None, None, None])
    _assert_no_type_error(rep)
    methods = _methods(rep)
    assert "local_trim_retry1" in methods and "local_trim_retry2" in methods, methods
    assert calls == [None, None, None], calls


def test_retry_free_edges_unknown_default_minus_one_does_not_raise(tmp_path, monkeypatch):
    # no mock of _attempt_free_edges: real helper maps free_edges == -1 (unknown) to None
    rep, calls = _run_with_free_edges(tmp_path, monkeypatch, [10, -1, -1])
    _assert_no_type_error(rep)
    methods = _methods(rep)
    assert "local_trim_retry1" in methods and "local_trim_retry2" in methods, methods
    assert calls == [None, 10, 10], calls


def test_int_retry_free_edges_improves_prev(tmp_path, monkeypatch):
    rep, calls = _run_with_free_edges(tmp_path, monkeypatch, [10, 6, 4])
    _assert_no_type_error(rep)
    methods = _methods(rep)
    assert "local_trim_retry1" in methods and "local_trim_retry2" in methods, methods
    assert calls == [None, 10, 6], calls


def test_int_retry_free_edges_not_improving_early_exits(tmp_path, monkeypatch):
    rep, calls = _run_with_free_edges(tmp_path, monkeypatch, [10, 11, 12])
    _assert_no_type_error(rep)
    methods = _methods(rep)
    assert "local_trim_retry1" in methods and "local_trim_retry2" not in methods, methods
    assert calls == [None, 10], calls
    r1 = next(a for a in rep["stages"]["build"]["attempts"] if a.get("method") == "local_trim_retry1")
    assert r1.get("early_exit_reason") == "free_edges did not improve (10 -> 11)", r1


def test_int_retry_free_edges_equal_prev_early_exits(tmp_path, monkeypatch):
    rep, calls = _run_with_free_edges(tmp_path, monkeypatch, [10, 10, 10])
    methods = _methods(rep)
    assert "local_trim_retry2" not in methods, methods
    assert calls == [None, 10], calls
