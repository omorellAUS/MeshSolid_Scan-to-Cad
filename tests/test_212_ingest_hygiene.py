"""Step 0B (2.1.2): explicit ingest checks and raw-scan reference hygiene.

- check_units flags suspicious sizes and never rescales; the < 1 note says so honestly.
- load_mesh(return_raw=True) hands back an untouched copy of the file's triangles.
- pipeline emits rep["ingest"] and non-fatal ingest warnings, and pins
  CURRENT["deviation_mesh"] to the raw scan when repair changed the surface.
"""
import numpy as np
import trimesh

from meshsolid import manifest as MF
from meshsolid import pipeline as P
from meshsolid.meshio import load_mesh, repair_changed_surface
from meshsolid.normalise import check_units
from meshsolid.pipeline import CURRENT, Params


def _box():
    return trimesh.creation.box(extents=[20, 10, 5])


def _export(mesh, tmp_path, name):
    p = tmp_path / name
    mesh.export(p)
    return p


def _hole_box():
    h = _box()
    h.update_faces(np.arange(len(h.faces)) != 0)
    return h


def _non_manifold():
    b2 = trimesh.creation.box(extents=[20, 10, 5])
    b2.apply_translation([20, 10, 0])
    return trimesh.util.concatenate([_box(), b2])


def _capture_deviation_mesh(monkeypatch):
    """Record CURRENT['deviation_mesh'] right after ingest/normalise (run() clears it on exit)."""
    seen = {}
    real = MF.inspect_mesh_hygiene

    def spy(mesh, mrep):
        dm = CURRENT.get("deviation_mesh")
        seen["deviation_mesh"] = None if dm is None else dm.copy()
        return real(mesh, mrep)

    monkeypatch.setattr(MF, "inspect_mesh_hygiene", spy)
    return seen


def _run(stl, tmp_path, **kw):
    rep, *_ = P.run(str(stl), str(tmp_path / "o.step"), str(tmp_path / "o.json"), Params(**kw))
    return rep


# ---------------------------------------------------------------- check_units

def test_check_units_small_extent_note_is_honest_and_not_scaled():
    m = _box()
    m.apply_scale(0.01)  # largest extent 0.2
    before = np.array(m.vertices, copy=True)
    info = check_units(m)
    assert info["largest_extent_mm"] < 1.0
    assert info["mis_scaled"] is True
    assert info["note"] == "largest extent < 1: looks like metres (not auto-scaled; confirm units)"
    assert "scaled to mm" not in info["note"]
    assert info["scale_factor"] == 1.0
    assert np.array_equal(np.asarray(m.vertices), before)


def test_check_units_large_extents_flagged_not_scaled():
    base = _box()
    inch = base.copy()
    inch.apply_scale(25.4)  # extent 508
    # 25.4 * 20 = 508 < 1000, so scale more to land in the >= 1000 band
    big = base.copy()
    big.apply_scale(60.0)  # extent 1200
    huge = base.copy()
    huge.apply_scale(1000.0)  # extent 20000
    for m, factor in ((big, 25.4), (huge, 1000)):
        before = np.array(m.vertices, copy=True)
        info = check_units(m)
        assert info["mis_scaled"] is True
        assert info["scale_factor"] == factor
        assert np.array_equal(np.asarray(m.vertices), before)
    assert check_units(inch)["largest_extent_mm"] == 508.0


def test_check_units_normal_mm_mesh():
    info = check_units(_box())
    assert info["mis_scaled"] is False
    assert info["unit"] == "mm"
    assert info["largest_extent_mm"] == 20.0


# ---------------------------------------------------------------- raw snapshot

def test_load_mesh_default_signature_unchanged(tmp_path):
    stl = _export(_box(), tmp_path, "box.stl")
    out = load_mesh(str(stl))
    assert len(out) == 2


def test_load_mesh_return_raw_keeps_untouched_input_when_hole_filled(tmp_path):
    stl = _export(_hole_box(), tmp_path, "hole.stl")
    mesh, rep, raw = load_mesh(str(stl), return_raw=True)
    assert rep.holes_filled == 1
    assert len(raw.faces) == 11
    assert len(mesh.faces) == 14
    assert repair_changed_surface(rep) is True
    # raw keeps the file's unmerged STL corners; the working mesh is welded
    assert len(raw.vertices) == 3 * len(raw.faces)
    raw_again = trimesh.load(str(stl), process=False, force="mesh")
    assert np.array_equal(np.asarray(raw.vertices), np.asarray(raw_again.vertices))
    assert np.array_equal(np.asarray(raw.faces), np.asarray(raw_again.faces))
    # mutating the working mesh does not touch the raw snapshot
    mesh.vertices[:] = 0.0
    assert np.abs(np.asarray(raw.vertices)).max() > 0


def test_repair_changed_surface_false_for_clean_box(tmp_path):
    stl = _export(_box(), tmp_path, "box.stl")
    mesh, rep, raw = load_mesh(str(stl), return_raw=True)
    assert rep.merged_vertices > 0  # STL corners welded, surface unchanged
    assert repair_changed_surface(rep) is False
    assert len(raw.faces) == len(mesh.faces) == 12


# ---------------------------------------------------------------- pipeline ingest report

def test_pipeline_ingest_clean_box(tmp_path, monkeypatch):
    seen = _capture_deviation_mesh(monkeypatch)
    rep = _run(_export(_box(), tmp_path, "box.stl"), tmp_path)
    ing = rep["ingest"]
    assert ing["units"] == "mm"
    assert ing["largest_extent_mm"] == 20.0
    assert ing["mis_scaled"] is False
    assert ing["winding_consistent"] is True
    assert ing["non_manifold_edges"] == 0
    assert ing["non_manifold_repaired"] == 0
    assert ing["raw_faces"] == 12
    assert ing["working_faces"] == 12
    assert ing["raw_reference_preserved"] is True
    assert ing["repair_changed_surface"] is False
    assert not any(str(w).startswith("ingest:") for w in rep.get("warnings") or [])
    # clean repair: deviation reference unchanged from previous behaviour (none kept)
    assert seen["deviation_mesh"] is None
    assert Params().crease_denoise == "off"


def test_pipeline_ingest_mis_scaled_warning(tmp_path):
    small = _box()
    small.apply_scale(0.01)
    rep = _run(_export(small, tmp_path, "small.stl"), tmp_path)
    assert rep["ingest"]["mis_scaled"] is True
    assert rep["ingest"]["units"] == "mm (possible m)"
    warns = [w for w in rep.get("warnings") or [] if str(w).startswith("ingest:")]
    assert any("not millimetres" in w and "not auto-scaled" in w for w in warns), rep.get("warnings")


def test_pipeline_ingest_non_manifold_warning(tmp_path):
    # two boxes touching along one edge: 4 faces on that edge, one connected... split off by default,
    # so keep the multi-body split disabled to exercise the single-run ingest report.
    rep = _run(_export(_non_manifold(), tmp_path, "nm.stl"), tmp_path, split_bodies=False)
    assert rep["ingest"]["non_manifold_edges"] > 0
    warns = [w for w in rep.get("warnings") or [] if str(w).startswith("ingest:")]
    assert any("non-manifold" in w for w in warns), rep.get("warnings")


def test_pipeline_pins_deviation_to_raw_scan_when_repair_filled_hole(tmp_path, monkeypatch):
    seen = _capture_deviation_mesh(monkeypatch)
    stl = _export(_hole_box(), tmp_path, "hole.stl")
    rep = _run(stl, tmp_path)
    ing = rep["ingest"]
    assert ing["raw_faces"] == 11
    assert ing["working_faces"] == 14
    assert ing["repair_changed_surface"] is True
    assert ing["deviation_reference"] == "raw_scan"
    dm = seen["deviation_mesh"]
    assert dm is not None
    assert len(dm.faces) == 11  # the raw scan, hole still open, not the repaired 14-face mesh


def test_pipeline_raw_reference_follows_normalise_transform(tmp_path, monkeypatch):
    seen = _capture_deviation_mesh(monkeypatch)
    stl = _export(_hole_box(), tmp_path, "hole.stl")
    rep = _run(stl, tmp_path, normalise="apply")
    norm = rep.get("normalise") or {}
    dm = seen["deviation_mesh"]
    assert dm is not None and len(dm.faces) == 11
    raw = trimesh.load(str(stl), process=False, force="mesh")
    if norm.get("applied"):
        T = np.asarray(norm["transform_scan_to_normalised"], float)
        expect = trimesh.transform_points(np.asarray(raw.vertices, float), T)
        assert np.allclose(np.sort(np.asarray(dm.vertices), axis=0), np.sort(expect, axis=0), atol=1e-6)
    else:
        assert np.allclose(np.asarray(dm.vertices), np.asarray(raw.vertices))


def test_inconsistent_winding_warning_when_repair_cannot_fix(tmp_path, monkeypatch):
    b = _box()
    f = b.faces.copy()
    f[3] = f[3][::-1]
    stl = _export(trimesh.Trimesh(b.vertices.copy(), f, process=False), tmp_path, "wind.stl")
    # repair normally fixes winding; simulate a mesh whose winding cannot be made consistent
    monkeypatch.setattr(trimesh.repair, "fix_winding", lambda m: None)
    rep = _run(stl, tmp_path)
    assert rep["ingest"]["winding_consistent"] is False
    warns = [w for w in rep.get("warnings") or [] if str(w).startswith("ingest:")]
    assert any("winding" in w for w in warns), rep.get("warnings")
