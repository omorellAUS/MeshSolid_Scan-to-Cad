"""Stage 2 (2.1.0) PR 1 regression tests:
- R17/R18 non-sliver below_keep_fraction diagnostic/hybrid gate (sliver_count == 0)
- hybrid_export closed sub-solid / quarantined unstitched shell & guarded saddle accounting
- zero silent drop invariant (input_faces == exported_faces + quarantined_faces)
- manifest.json hybrid_export fields & 2.0.9-choke-v1 backward compatibility
- prev_free_edges no-regression guardrail (e.g. 109 -> 111 early exit)
"""
from __future__ import annotations

import json
from pathlib import Path

from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.gp import gp_Pln, gp_Pnt, gp_Dir

from meshsolid import build_local as L
from meshsolid import occ_util as U
from meshsolid.cli import prune_job_folder
from meshsolid.hybrid_export import hybrid_export, partition_hybrid_shape
from meshsolid.manifest import MANIFEST_SCHEMA_VERSION, build_manifest, write_manifest


def _make_open_box_shell(origin=(30.0, 0.0, 0.0), size=(10.0, 10.0, 10.0)):
    """Build an open 5-face shell (top face removed) with 4 free edges."""
    ox, oy, oz = origin
    dx, dy, dz = size
    box = BRepPrimAPI_MakeBox(gp_Pnt(ox, oy, oz), dx, dy, dz).Shape()
    faces = []
    exp = TopExp_Explorer(box, TopAbs_FACE)
    while exp.More():
        faces.append(TopoDS.Face(exp.Current()))
        exp.Next()
    assert len(faces) == 6
    sew = BRepBuilderAPI_Sewing(1e-3)
    for f in faces[:-1]:
        sew.Add(f)
    sew.Perform()
    assert sew.NbFreeEdges() == 4
    return sew.SewedShape()


def _make_hybrid_compound():
    """Compound with 1 closed box solid (6 faces) + 1 open shell (5 faces) + 1 loose face (1 face)."""
    solid = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 10.0, 10.0, 10.0).Shape()
    open_shell = _make_open_box_shell(origin=(30.0, 0.0, 0.0))
    loose_face = BRepBuilderAPI_MakeFace(
        gp_Pln(gp_Pnt(60.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 0.0, 5.0, 0.0, 5.0
    ).Face()
    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    b.Add(comp, solid)
    b.Add(comp, open_shell)
    b.Add(comp, loose_face)
    return comp


# ---------------------------------------------------------------------------
# 1. R17/R18 non-sliver near-threshold diagnostic/hybrid gate
# ---------------------------------------------------------------------------

def test_near_threshold_gate_accepts_clean_non_sliver_fillet_candidate():
    no_piece_diag = {
        17: {
            "kind": "torus",
            "area": 16.9,
            "n_tools": 4,
            "keep_frac": 0.5,
            "pieces": [
                {
                    "area": 16.2,
                    "area_frac": 0.487,
                    "median_dist": 0.021,
                    "aspect": 3.2,
                    "is_sliver": False,
                    "drop_reason": "below_keep_fraction",
                    "kept": False,
                },
            ],
        },
        18: {
            "kind": "torus",
            "area": 14.4,
            "n_tools": 3,
            "keep_frac": 0.5,
            "pieces": [
                {
                    "area": 13.8,
                    "area_frac": 0.462,
                    "median_dist": 0.019,
                    "aspect": 2.8,
                    "is_sliver": False,
                    "drop_reason": "below_keep_fraction",
                    "kept": False,
                },
            ],
        },
    }
    cands = L.evaluate_near_threshold_fillet_candidates(no_piece_diag, max_median_dist=0.1)
    assert [c["region"] for c in cands] == [17, 18]
    for c in cands:
        assert c["eligible"] is True
        assert c["gate_mode"] == "diagnostic_hybrid_only"
        assert c["sliver_count"] == 0
        assert c["drop_reasons"] == ["below_keep_fraction"]
        assert c["rejection_reasons"] == []
    assert cands[0]["best_area_frac"] == 0.487


def test_near_threshold_gate_rejects_sliver_and_distance_exceeded():
    no_piece_diag = {
        # Region with a sliver alongside a near-threshold piece -> MUST be rejected (sliver_count > 0)
        21: {
            "kind": "torus",
            "keep_frac": 0.5,
            "pieces": [
                {"area_frac": 0.485, "median_dist": 0.02, "is_sliver": False, "drop_reason": "below_keep_fraction"},
                {"area_frac": 0.03, "median_dist": 0.02, "is_sliver": True, "drop_reason": "sliver"},
            ],
        },
        # Region where the piece itself is a sliver
        22: {
            "kind": "torus",
            "keep_frac": 0.5,
            "pieces": [
                {"area_frac": 0.489, "median_dist": 0.01, "is_sliver": True, "drop_reason": "below_keep_fraction"},
            ],
        },
        # Region dropped for distance_exceeded
        23: {
            "kind": "cylinder",
            "keep_frac": 0.5,
            "pieces": [
                {"area_frac": 0.491, "median_dist": 0.55, "is_sliver": False, "drop_reason": "distance_exceeded"},
            ],
        },
        # Region below min_frac (0.45)
        24: {
            "kind": "torus",
            "keep_frac": 0.5,
            "pieces": [
                {"area_frac": 0.39, "median_dist": 0.02, "is_sliver": False, "drop_reason": "below_keep_fraction"},
            ],
        },
    }
    cands = {c["region"]: c for c in L.evaluate_near_threshold_fillet_candidates(no_piece_diag, max_median_dist=0.1)}
    assert cands[21]["eligible"] is False
    assert cands[21]["sliver_count"] == 1
    assert any("sliver_count=1" in r for r in cands[21]["rejection_reasons"])

    assert cands[22]["eligible"] is False
    assert cands[22]["sliver_count"] == 1

    assert cands[23]["eligible"] is False
    assert any("drop_reasons=" in r for r in cands[23]["rejection_reasons"])

    assert cands[24]["eligible"] is False
    assert "no_piece_in_near_threshold_window" in cands[24]["rejection_reasons"]


# ---------------------------------------------------------------------------
# 2. hybrid_export quarantine accounting & STEP output (zero silent drops)
# ---------------------------------------------------------------------------

def test_hybrid_export_partitions_solids_shells_and_guarded_saddle(tmp_path: Path):
    comp = _make_hybrid_compound()
    bspline_routing = [
        {
            "region": 3,
            "kind": "bspline",
            "area": 1224.7,
            "area_frac": 0.24,
            "neighbour_blends": 3,
            "tangent_contacts": 12,
            "guarded": True,
            "reason": "large bspline saddle on a multi-blend / high tangent-contact junction",
        }
    ]
    near_cands = L.evaluate_near_threshold_fillet_candidates(
        {
            17: {
                "kind": "torus",
                "keep_frac": 0.5,
                "pieces": [
                    {"area_frac": 0.487, "median_dist": 0.02, "is_sliver": False, "drop_reason": "below_keep_fraction"}
                ],
            }
        },
        max_median_dist=0.1,
    )

    primary_step = tmp_path / "light_bracket.step"
    out_stem = primary_step.with_suffix("")
    hx = hybrid_export(
        comp,
        out_stem=out_stem,
        bspline_routing=bspline_routing,
        near_threshold_candidates=near_cands,
    )

    assert hx["status"] == "hybrid_partial"
    assert hx["exported_solids_count"] == 1
    assert hx["quarantined_shells_count"] == 2
    assert hx["input_faces"] == 12
    assert hx["exported_faces"] == 6
    assert hx["quarantined_faces"] == 6
    assert hx["silent_drops"] == 0

    reasons = [q["reason"] for q in hx["quarantined_shells"]]
    assert "unstitched_open_shell" in reasons
    assert "loose_unstitched_faces" in reasons
    open_sh = next(q for q in hx["quarantined_shells"] if q["reason"] == "unstitched_open_shell")
    assert open_sh["face_count"] == 5
    assert open_sh["free_edges"] == 4

    q_regions = {(r["region"], r["reason"]) for r in hx["quarantined_regions"]}
    assert (3, "guarded_bspline_saddle") in q_regions
    assert (17, "near_threshold_fillet_drop") in q_regions

    # Primary failed .step path must NOT be created/overwritten
    assert not primary_step.exists()

    sol_step = Path(hx["artifacts"]["hybrid_solids_step"])
    q_step = Path(hx["artifacts"]["quarantined_shells_step"])
    assert sol_step.is_file()
    assert q_step.is_file()

    re_sol = U.read_step(sol_step)
    assert U.count(re_sol, TopAbs_SOLID) == 1
    assert U.count(re_sol, TopAbs_FACE) == 6

    re_q = U.read_step(q_step)
    assert U.count(re_q, TopAbs_FACE) == 6


def test_partition_hybrid_shape_empty_has_zero_silent_drops():
    part = partition_hybrid_shape(None)
    assert part["status"] == "empty"
    assert part["input_faces"] == 0
    assert part["exported_faces"] == 0
    assert part["quarantined_faces"] == 0
    assert part["silent_drops"] == 0


# ---------------------------------------------------------------------------
# 3. manifest.json hybrid_export fields & backward compatibility
# ---------------------------------------------------------------------------

def test_manifest_records_hybrid_export_and_keeps_209_schema(tmp_path: Path):
    comp = _make_hybrid_compound()
    report_path = tmp_path / "light_bracket.report.json"
    out_stem = tmp_path / "light_bracket"
    bspline_routing = [
        {
            "region": 3,
            "kind": "bspline",
            "area": 1224.7,
            "area_frac": 0.24,
            "neighbour_blends": 3,
            "tangent_contacts": 12,
            "guarded": True,
        }
    ]
    hx = hybrid_export(comp, out_stem=out_stem, bspline_routing=bspline_routing)
    rep = {
        "version": "2.0.9",
        "input": "LIGHT_BRACKET.stl",
        "status": "failed",
        "end_reason": "builder_failed",
        "seconds": 42.5,
        "hybrid_export": hx,
        "stages": {
            "build": {
                "method": "local_trim",
                "ok": False,
                "free_edges": 109,
                "tangent_contacts": 12,
                "bspline_routing": bspline_routing,
                "attempts": [{"method": "local_trim", "ok": False, "free_edges": 109}],
            }
        },
        "regions": [{"id": 3, "kind": "bspline", "area": 1224.7}],
    }
    report_path.write_text(json.dumps(rep), encoding="utf-8")

    manifest, mpath = write_manifest(rep, report_path)
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert mpath is not None and mpath.is_file()

    loaded = json.loads(mpath.read_text(encoding="utf-8"))
    mhx = loaded["hybrid_export"]
    assert mhx["status"] == "hybrid_partial"
    assert mhx["exported_solids_count"] == 1
    assert mhx["quarantined_shells_count"] == 2
    assert mhx["exported_faces"] == 6
    assert mhx["quarantined_faces"] == 6
    assert mhx["silent_drops"] == 0
    assert any(r["region"] == 3 and r["reason"] == "guarded_bspline_saddle" for r in mhx["quarantined_regions"])
    assert loaded["artifacts"]["hybrid_solids_step"] == hx["artifacts"]["hybrid_solids_step"]
    assert loaded["artifacts"]["quarantined_shells_step"] == hx["artifacts"]["quarantined_shells_step"]

    # prune_job_folder must retain both hybrid STEP artifacts
    prune_job_folder(report_path)
    assert Path(hx["artifacts"]["hybrid_solids_step"]).is_file()
    assert Path(hx["artifacts"]["quarantined_shells_step"]).is_file()


def test_manifest_without_hybrid_export_is_backward_compatible():
    rep = {
        "version": "2.0.9",
        "input": "box.stl",
        "status": "ok",
        "end_reason": "ok",
        "stages": {"build": {"method": "local_trim", "ok": True, "free_edges": 0, "attempts": []}},
        "regions": [],
    }
    m = build_manifest(rep)
    assert m["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert m["hybrid_export"]["status"] == "not_run"
    assert m["hybrid_export"]["silent_drops"] == 0


# ---------------------------------------------------------------------------
# 4. prev_free_edges no-regression guardrail (109 -> 111 early exit)
# ---------------------------------------------------------------------------

def test_prev_free_edges_no_regression_guardrail():
    # LIGHT_BRACKET pattern: local_trim_retry1 cleared regions_without_piece but free_edges moved 109 -> 111
    regressed = L.check_free_edge_regression(109, 111)
    assert regressed["regressed_or_stalled"] is True
    assert regressed["delta"] == 2
    assert regressed["early_exit_reason"] == "free_edges did not improve (109 -> 111)"

    stalled = L.check_free_edge_regression(109, 109)
    assert stalled["regressed_or_stalled"] is True
    assert stalled["delta"] == 0
    assert stalled["early_exit_reason"] == "free_edges did not improve (109 -> 109)"

    improved = L.check_free_edge_regression(109, 80)
    assert improved["regressed_or_stalled"] is False
    assert improved["delta"] == -29
    assert improved["early_exit_reason"] is None


def test_zero_volume_closed_shell_is_quarantined_not_exported(tmp_path):
    """A degenerate 2-face closed shell with volume == 0 must stay quarantined
    (reason='zero_volume_shell') with silent_drops == 0 and no hybrid_solids.step written."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    f1 = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 0.0, 10.0, 0.0, 10.0).Face()
    f2 = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 0.0, 10.0, 0.0, 10.0).Face().Reversed()
    sew = BRepBuilderAPI_Sewing(1e-3)
    sew.Add(f1)
    sew.Add(f2)
    sew.Perform()
    sewed = sew.SewedShape()
    exp = TopExp_Explorer(sewed, TopAbs_SHELL)
    assert exp.More()
    sh = TopoDS.Shell(exp.Current())

    out_stem = tmp_path / "zero_vol"
    res = hybrid_export(sh, out_stem=out_stem)
    assert res["exported_solids_count"] == 0
    assert res["quarantined_shells_count"] == 1
    assert res["quarantined_shells"][0]["reason"] == "zero_volume_shell"
    assert res["input_faces"] == res["exported_faces"] + res["quarantined_faces"]
    assert res["silent_drops"] == 0
    assert res["artifacts"]["hybrid_solids_step"] is None
    assert not (tmp_path / "zero_vol.hybrid_solids.step").exists()
    assert res["artifacts"]["quarantined_shells_step"] is not None
