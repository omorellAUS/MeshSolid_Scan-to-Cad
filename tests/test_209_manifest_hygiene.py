"""Stage 1 (2.0.9) PR 3 regression tests: pre-B-Rep hygiene gate, manifest.json
choke-point bundle, deterministic impact ranking, region-to-evidence linking,
compact triage summary, and prune_job_folder compatibility.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from meshsolid.cli import format_prune_line, prune_job_folder
from meshsolid.manifest import (
    MANIFEST_SCHEMA_VERSION,
    build_manifest,
    inspect_mesh_hygiene,
    manifest_path_for,
    write_manifest,
)


def _box_mesh(extents=(20.0, 20.0, 10.0), offset=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=extents)
    if any(offset):
        m.apply_translation(offset)
    return m


# ---------------------------------------------------------------------------
# 1. Pre-B-Rep hygiene gate
# ---------------------------------------------------------------------------

def test_hygiene_clean_watertight_box():
    box = _box_mesh()
    h = inspect_mesh_hygiene(box)
    assert h["hygiene_status"] == "clean"
    assert h["recommended_action"] == "proceed_auto"
    assert h["is_watertight"] is True
    assert h["winding_consistent"] is True
    assert h["open_boundary_edges"] == 0
    assert h["non_manifold_edges"] == 0
    assert h["degenerate_faces"] == 0
    assert h["duplicate_faces"] == 0
    assert h["disconnected_components"] == 1
    assert h["face_count"] == len(box.faces)
    assert h["euler_number"] == 2
    assert h["findings"] == []


def test_hygiene_open_mesh_recommends_quarantine():
    box = _box_mesh()
    open_mesh = trimesh.Trimesh(vertices=box.vertices.copy(), faces=box.faces[:-1].copy(), process=False)
    h = inspect_mesh_hygiene(open_mesh)
    assert h["is_watertight"] is False
    assert h["open_boundary_edges"] == 3
    assert h["hygiene_status"] == "quarantine_recommended"
    assert h["recommended_action"] == "quarantine"
    assert any("open_boundary_edges" in f for f in h["findings"])
    assert "not_watertight" in h["findings"]


def test_hygiene_degenerate_duplicate_and_disconnected_mesh():
    b1 = _box_mesh((10.0, 10.0, 10.0), (0.0, 0.0, 0.0))
    b2 = _box_mesh((10.0, 10.0, 10.0), (40.0, 0.0, 0.0))
    verts = np.vstack([b1.vertices, b2.vertices])
    f2 = b2.faces + len(b1.vertices)
    # Add one duplicate face and one zero-area degenerate face
    dup_face = b1.faces[:1].copy()
    degen_face = np.array([[0, 0, 1]], dtype=np.int64)
    faces = np.vstack([b1.faces, f2, dup_face, degen_face])
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    h = inspect_mesh_hygiene(m)
    assert h["disconnected_components"] == 2
    assert h["degenerate_faces"] >= 1
    assert h["duplicate_faces"] >= 1
    assert h["hygiene_status"] in ("warn", "quarantine_recommended")
    assert any("disconnected_components: 2" in f for f in h["findings"])
    assert any("degenerate_faces:" in f for f in h["findings"])
    assert any("duplicate_faces:" in f for f in h["findings"])


# ---------------------------------------------------------------------------
# 2. Manifest path naming & prune_job_folder compatibility
# ---------------------------------------------------------------------------

def test_manifest_path_for_conventions(tmp_path):
    assert manifest_path_for(tmp_path / "report.json") == tmp_path / "manifest.json"
    assert manifest_path_for(tmp_path / "bracket.report.json") == tmp_path / "bracket.manifest.json"
    assert manifest_path_for(tmp_path / "custom.json") == tmp_path / "custom.manifest.json"
    assert manifest_path_for(None) is None


def test_prune_job_folder_keeps_manifest_as_single_job(tmp_path):
    report = tmp_path / "job.report.json"
    manifest = tmp_path / "job.manifest.json"
    report.write_text("{}")
    manifest.write_text("{}")
    (tmp_path / "job.stl").write_text("copied mesh")
    (tmp_path / "job.report.heartbeat.json").write_text("{}")
    deleted = prune_job_folder(str(report))
    # Single-job folder must still delete copied mesh + heartbeat while keeping both report and manifest
    assert not (tmp_path / "job.stl").exists()
    assert not (tmp_path / "job.report.heartbeat.json").exists()
    assert report.is_file()
    assert manifest.is_file()
    line = format_prune_line(deleted, str(report))
    assert line == "pruned: deleted 2 file(s); kept reports"


# ---------------------------------------------------------------------------
# 3. Synthetic bracket-like failure manifest, ranking & region evidence
# ---------------------------------------------------------------------------

def _synthetic_bracket_report() -> dict:
    return {
        "version": "2.0.9",
        "input": "mesh_body.stl",
        "status": "failed",
        "end_reason": "builder_failed",
        "seconds": 244.1,
        "mesh_source": "cad_export",
        "input_class": {"class": "clean_cad"},
        "accuracy": {"class": "machined", "rms_limit": 0.15, "p95_limit": 0.25},
        "stages": {
            "hygiene": {
                "vertex_count": 2282,
                "face_count": 4560,
                "is_watertight": True,
                "winding_consistent": True,
                "open_boundary_edges": 0,
                "non_manifold_edges": 0,
                "degenerate_faces": 0,
                "duplicate_faces": 0,
                "disconnected_components": 1,
                "euler_number": 2,
                "self_intersection_flag": False,
                "hygiene_status": "clean",
                "findings": [],
                "recommended_action": "proceed_auto",
            },
            "revolve_profile": {"coaxial_area_frac": 0.6214},
            "build": {
                "builder": "local_trim",
                "ok": False,
                "cell_precheck": {
                    "skipped": True,
                    "reason": "bspline/freeform regions present",
                },
                "attempts": [
                    {
                        "name": "local_trim",
                        "free_edges": 109,
                        "tangent_contacts": 24,
                        "pieces_kept": 73,
                        "pieces_dropped": 279,
                        "pieces_degenerate": 2,
                        "regions_without_piece": [17, 18],
                        "free_edges_near_regions": {"17": 14, "18": 12, "3": 6},
                        "bspline_routing": [
                            {
                                "region": 3,
                                "kind": "bspline",
                                "area": 1224.74,
                                "area_frac": 0.28,
                                "neighbour_blends": 4,
                                "tangent_contacts": 24,
                                "guarded": True,
                                "reason": "large bspline saddle on a multi-blend / high tangent-contact junction",
                            }
                        ],
                        "no_piece_diag": {
                            "17": {
                                "kind": "torus",
                                "area": 16.94,
                                "n_tools": 5,
                                "keep_frac": 0.5,
                                "pieces(area,frac,median_dist)": [[8.25, 0.487, 0.012]],
                                "pieces": [
                                    {
                                        "area": 8.25,
                                        "area_frac": 0.487,
                                        "median_dist": 0.012,
                                        "is_sliver": False,
                                        "drop_reason": "below_keep_fraction",
                                    }
                                ],
                            },
                            "18": {
                                "kind": "torus",
                                "area": 16.77,
                                "n_tools": 5,
                                "keep_frac": 0.5,
                                "pieces(area,frac,median_dist)": [[8.02, 0.478, 0.014]],
                                "pieces": [
                                    {
                                        "area": 8.02,
                                        "area_frac": 0.478,
                                        "median_dist": 0.014,
                                        "is_sliver": False,
                                        "drop_reason": "below_keep_fraction",
                                    }
                                ],
                            },
                        },
                        "region_trim_diag": [
                            {"region": 17, "kind": "torus", "area": 16.94, "free_edges_near": 14, "issues": ["no_kept_piece", "free_edges"]},
                            {"region": 18, "kind": "torus", "area": 16.77, "free_edges_near": 12, "issues": ["no_kept_piece", "free_edges"]},
                        ],
                    },
                    {
                        "name": "local_trim_retry1",
                        "free_edges": 111,
                        "tangent_contacts": 24,
                        "pieces_dropped": 279,
                        "regions_without_piece": [17, 18],
                        "early_exit_reason": "free_edges did not improve (109 -> 111)",
                    },
                ],
            },
        },
    }


def test_bracket_failure_manifest_ranking_and_region_evidence():
    rep = _synthetic_bracket_report()
    m = build_manifest(rep, report_path="/tmp/bracket.report.json")
    assert m["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert m["exit_code"] == 4
    assert set(m["choke_points"].keys()) == {
        "intake_gate",
        "route_feature_check",
        "sew_build_fault",
        "sign_off_deviation",
    }

    # Deterministic impact ranking keyed by (tangent_contacts, free_edge_delta, dropped_piece_count, regions_without_piece)
    ranked = m["ranked_choke_points"]
    assert ranked[0]["choke_point"] == "sew_build_fault"
    assert ranked[0]["triggered"] is True
    assert ranked[0]["impact_key"] == {
        "tangent_contacts": 24,
        "free_edge_delta": 2,
        "dropped_piece_count": 279,
        "regions_without_piece": 2,
    }
    assert ranked[1]["choke_point"] == "route_feature_check"
    assert ranked[1]["triggered"] is True

    # Region-to-stage evidence links REG 17, 18 (missed_keep_threshold) and REG 3 (guarded_bspline_saddle)
    by_rid = {e["region_id"]: e for e in m["region_evidence"]}
    assert set(by_rid.keys()) == {3, 17, 18}
    assert by_rid[17]["kind"] == "torus"
    assert by_rid[17]["diagnosis"] == "missed_keep_threshold"
    assert by_rid[17]["no_piece_diag"]["best_area_frac"] == 0.487
    assert by_rid[17]["no_piece_diag"]["drop_reasons"] == ["below_keep_fraction"]
    assert by_rid[17]["free_edges_near"] == 14
    assert by_rid[18]["diagnosis"] == "missed_keep_threshold"
    assert by_rid[3]["kind"] == "bspline"
    assert by_rid[3]["bspline_routing"]["guarded"] is True
    assert by_rid[3]["diagnosis"] == "guarded_bspline_saddle"

    # Compact triage summary
    ts = m["triage_summary"]
    assert ts["primary_choke_point"] == "sew_build_fault"
    assert ts["free_edge_delta"] == 2
    assert ts["no_kept_piece"] == 2
    assert 17 in ts["top_regions"] and 18 in ts["top_regions"]
    assert 1 <= len(ts["lines"]) <= 4
    assert any("primary_choke=sew_build_fault" in ln for ln in ts["lines"])

    # Repeatability: identical call yields identical JSON
    m2 = build_manifest(rep, report_path="/tmp/bracket.report.json")
    assert json.dumps(m, sort_keys=True) == json.dumps(m2, sort_keys=True)


# ---------------------------------------------------------------------------
# 4. Synthetic impeller failure & deviation gate rejection
# ---------------------------------------------------------------------------

def test_impeller_hub_revolve_failure_manifest_and_grid_capture():
    rep = {
        "version": "2.0.9",
        "input": "STAGE1.stl",
        "status": "failed",
        "end_reason": "builder_failed",
        "failure_detail": {
            "builder": "impeller",
            "stage": "hub_revolve",
            "reason": "hub_revolve profile construction failed (4 profile edges): Standard_ConstructionError",
        },
        "stages": {
            "hygiene": {"hygiene_status": "clean", "findings": []},
            "impeller_probe": {"blades": 7, "reason": "7-fold periodic"},
        },
        "impeller": {
            "stats": {
                "pressure": {"grid_capture": "/tmp/captures/stage1_pressure.npz"},
                "suction": {"grid_capture": "/tmp/captures/stage1_suction.npz"},
            }
        },
    }
    m = build_manifest(rep, report_path="/tmp/stage1.report.json")
    assert m["exit_code"] == 4
    assert m["ranked_choke_points"][0]["choke_point"] == "sew_build_fault"
    assert m["ranked_choke_points"][0]["triggered"] is True
    assert "hub_revolve" in m["ranked_choke_points"][0]["summary"]
    assert m["choke_points"]["sew_build_fault"]["failure_detail"]["stage"] == "hub_revolve"
    assert m["artifacts"]["grid_captures"] == [
        "/tmp/captures/stage1_pressure.npz",
        "/tmp/captures/stage1_suction.npz",
    ]
    assert m["triage_summary"]["primary_choke_point"] == "sew_build_fault"
    assert m["triage_summary"]["grid_captures"] == m["artifacts"]["grid_captures"]


def test_deviation_gate_rejection_ranks_sign_off_first():
    rep = {
        "status": "failed",
        "end_reason": "rejected_by_gate",
        "accuracy": {"class": "machined", "rms_limit": 0.15, "p95_limit": 0.25},
        "deviation": {
            "mesh_vertices_to_solid": {"rms": 0.7444, "p95": 0.1412},
            "acceptance": {"passed": False, "summary": "rms 0.7444 > 0.15"},
        },
        "stages": {
            "hygiene": {"hygiene_status": "clean", "findings": []},
            "build": {"builder": "local_trim", "ok": True, "free_edges": 0},
        },
    }
    m = build_manifest(rep)
    assert m["exit_code"] == 3
    assert m["ranked_choke_points"][0]["choke_point"] == "sign_off_deviation"
    assert m["ranked_choke_points"][0]["triggered"] is True
    assert m["triage_summary"]["primary_choke_point"] == "sign_off_deviation"


# ---------------------------------------------------------------------------
# 5. End-to-end pipeline.run emits manifest.json alongside report.json
# ---------------------------------------------------------------------------

def test_pipeline_run_emits_manifest_and_hygiene(tmp_path):
    from meshsolid import pipeline

    stl_path = tmp_path / "box.stl"
    _box_mesh((30.0, 20.0, 10.0)).export(str(stl_path))
    step_path = tmp_path / "box.step"
    report_path = tmp_path / "box.report.json"

    rep, shape, *_ = pipeline.run(
        str(stl_path),
        out_step=str(step_path),
        report_path=str(report_path),
        params=pipeline.Params(impeller="off", gears="off", screws="off"),
    )
    assert rep["status"] == "ok"
    assert rep["end_reason"] == "ok"
    assert shape is not None

    # Pre-B-Rep hygiene recorded in report
    hyg = rep["stages"]["hygiene"]
    assert hyg["hygiene_status"] == "clean"
    assert hyg["is_watertight"] is True
    assert hyg["disconnected_components"] == 1

    # Compact triage summary stamped on report
    assert rep["triage_summary"]["status"] == "ok"
    assert rep["triage_summary"]["exit_code"] == 0
    assert rep["triage_summary"]["primary_choke_point"] == "none"

    # Sibling manifest.json written and parseable
    manifest_path = tmp_path / "box.manifest.json"
    assert manifest_path.is_file()
    assert rep["manifest_path"] == str(manifest_path)
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert loaded["exit_code"] == 0
    assert loaded["choke_points"]["intake_gate"]["hygiene_status"] == "clean"
    assert loaded["triage_summary"]["primary_choke_point"] == "none"


def test_ok_accepted_run_with_dirty_intake_keeps_triage_none_and_accept_step():
    """An ok + accept_step run (like x2b1941) must keep triage_summary.primary_choke_point='none'
    and recommended_action='accept_step' while preserving raw intake_gate findings."""
    rep = {
        "version": "2.1.0",
        "input": "synthetic_dirty_ok.stl",
        "status": "ok",
        "end_reason": "ok",
        "accuracy": "organic",
        "class_rms_mm": 0.1,
        "class_p95_mm": 0.2,
        "deviation": {
            "accepted": True,
            "summary": {
                "vertex_to_solid_rms_gate_mm": 0.0891,
                "vertex_to_solid_p95_gate_mm": 0.1530,
            },
        },
        "stages": {
            "hygiene": {
                "hygiene_status": "quarantine_recommended",
                "findings": ["not_watertight", "non_manifold_edges: 58", "duplicate_faces: 25"],
                "recommended_action": "quarantine",
                "is_watertight": False,
                "non_manifold_edges": 58,
                "duplicate_faces": 25,
            },
            "build": {"ok": True, "method": "impeller"},
        },
    }
    m = build_manifest(rep)
    assert m["triage_summary"]["primary_choke_point"] == "none"
    assert m["triage_summary"]["recommended_action"] == "accept_step"
    assert m["choke_points"]["intake_gate"]["hygiene_status"] == "quarantine_recommended"
    assert "non_manifold_edges: 58" in m["choke_points"]["intake_gate"]["findings"]
