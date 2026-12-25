"""Stage 2 (2.1.0) PR 3 regression tests: typed idempotent toolkit actions and bounded critique-retry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from meshsolid.critique_retry import (
    CritiqueRetryReport,
    run_critique_retry,
    select_dominant_failing_region,
)
from meshsolid.toolkit import ALLOWED_ACTIONS, ActionRequest, ToolkitSession


def _make_noisy_box(size=(20.0, 20.0, 20.0), noise_mm: float = 0.05) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size)
    m = m.subdivide().subdivide()
    rng = np.random.default_rng(42)
    v = m.vertices.copy()
    # Perturb only interior face vertices (away from sharp box edges)
    half = np.asarray(size) * 0.5
    on_edge = (np.abs(np.abs(v) - half) < 1e-6).sum(axis=1) >= 2
    interior = ~on_edge
    v[interior] += rng.normal(0.0, noise_mm, size=v[interior].shape)
    m.vertices = v
    return m


def _make_occ_box(dx: float = 20.0, dy: float = 20.0, dz: float = 20.0):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    return BRepPrimAPI_MakeBox(gp_Pnt(-dx / 2, -dy / 2, -dz / 2), dx, dy, dz).Shape()


def _make_occ_open_face():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    pln = gp_Pln(gp_Pnt(0.0, 0.0, 30.0), gp_Dir(0.0, 0.0, 1.0))
    return BRepBuilderAPI_MakeFace(pln, 0.0, 10.0, 0.0, 10.0).Face()


def _make_occ_hybrid_compound():
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    b.Add(comp, _make_occ_box())
    b.Add(comp, _make_occ_open_face())
    return comp


def _bracket_like_manifest() -> dict:
    return {
        "choke_points": {
            "sew_build_fault": {"free_edges": 109},
        },
        "region_evidence": [
            {
                "region_id": 3,
                "kind": "bspline",
                "diagnosis": "guarded_bspline_saddle",
                "in_regions_without_piece": False,
                "split_failures": [],
                "free_edges_near": 14,
                "bspline_routing": {"guarded": True, "tangent_contacts": 2},
            },
            {
                "region_id": 17,
                "kind": "fillet",
                "diagnosis": "missed_keep_threshold",
                "in_regions_without_piece": True,
                "split_failures": [],
                "free_edges_near": 22,
                "bspline_routing": None,
            },
            {
                "region_id": 18,
                "kind": "fillet",
                "diagnosis": "missed_keep_threshold",
                "in_regions_without_piece": True,
                "split_failures": [],
                "free_edges_near": 12,
                "bspline_routing": None,
            },
        ],
        "ranked_choke_points": [
            {"choke_point": "sew_build_fault", "triggered": True, "affected_regions": [17, 18, 3]},
        ],
    }


def test_schema_validation_rejects_invalid_actions_and_params():
    assert len(ALLOWED_ACTIONS) == 8
    with pytest.raises(ValueError, match="Unknown toolkit action"):
        ActionRequest(action="drop_everything", params={})
    with pytest.raises(ValueError, match="Unexpected params"):
        ActionRequest(action="intake_check", params={"foo": 1})
    with pytest.raises(ValueError, match="crease_angle_deg"):
        ActionRequest(action="remesh_crease", params={"crease_angle_deg": 0.0})
    with pytest.raises(ValueError, match="iterations"):
        ActionRequest(action="remesh_crease", params={"iterations": -1})
    with pytest.raises(ValueError, match="region_id"):
        ActionRequest(action="quarantine_region", params={"region_id": -3, "reason": "bad"})
    with pytest.raises(ValueError, match="reason"):
        ActionRequest(action="quarantine_region", params={"region_id": 3, "reason": "   "})
    with pytest.raises(ValueError, match="exactly one"):
        ActionRequest(action="tune_tol", params={"tol": 0.2, "factor": 1.2})
    with pytest.raises(ValueError, match="exactly one"):
        ActionRequest(action="tune_tol", params={})
    with pytest.raises(ValueError, match="tol must be"):
        ActionRequest(action="tune_tol", params={"tol": -0.1})
    with pytest.raises(ValueError, match="n_samples"):
        ActionRequest(action="verify_solid", params={"n_samples": 10})


def test_all_eight_actions_end_to_end(tmp_path: Path):
    noisy = _make_noisy_box()
    raw_verts_orig = noisy.vertices.copy()
    box_shape = _make_occ_box()
    hybrid_shape = _make_occ_hybrid_compound()
    calls = []

    def builder(**kwargs):
        calls.append(kwargs)
        if kwargs["strategy"] == "hybrid":
            return {"ok": False, "free_edges": 4, "regions_without_piece": [3], "shape": hybrid_shape}
        return {"ok": True, "free_edges": 0, "regions_without_piece": [], "shape": box_shape}

    sess = ToolkitSession(mesh=noisy, tol=0.1, builder=builder)

    # 1. intake_check
    r1 = sess.execute("intake_check")
    assert r1.ok is True
    assert r1.idempotent_replay is False
    assert r1.data["hygiene"]["is_watertight"] is True

    # 2. remesh_crease (preserves raw_mesh untouched)
    r2 = sess.execute("remesh_crease", {"crease_angle_deg": 25.0, "iterations": 2})
    assert r2.ok is True
    assert r2.data["diag"]["locked_vertex_max_drift_mm"] == 0.0
    assert r2.data["raw_mesh_preserved"] is True
    assert np.array_equal(sess.raw_mesh.vertices, raw_verts_orig)
    assert not np.array_equal(sess.working_mesh.vertices, raw_verts_orig)

    # 3. sdf_heal (watertight -> not_needed)
    r3 = sess.execute("sdf_heal")
    assert r3.ok is True
    assert r3.reason == "not_needed"

    # 4. quarantine_region
    r4 = sess.execute("quarantine_region", {"region_id": 3, "reason": "guarded_bspline_saddle"})
    assert r4.ok is True
    assert sess.quarantined_regions == {3: "guarded_bspline_saddle"}

    # 5. tune_tol (with clamping)
    r5 = sess.execute("tune_tol", {"tol": 5.0, "min_tol": 0.02, "max_tol": 0.5})
    assert r5.ok is True
    assert r5.reason == "tol_clamped"
    assert sess.tol == pytest.approx(0.5)
    assert r5.data["clamped"] is True

    # 6. build_candidate (hybrid shape)
    r6 = sess.execute("build_candidate", {"strategy": "hybrid", "target_region": 3})
    assert r6.ok is False
    assert r6.data["free_edges"] == 4
    assert calls[-1]["quarantined_regions"] == [3]

    # 7. hybrid_export (enforces silent_drops == 0 and writes both STEP files)
    out_stem = tmp_path / "part_hybrid"
    r7 = sess.execute("hybrid_export", {"out_stem": str(out_stem)})
    assert r7.ok is True
    he = r7.data["hybrid_export"]
    assert he["status"] == "hybrid_partial"
    assert he["silent_drops"] == 0
    assert he["exported_solids_count"] == 1
    assert he["quarantined_shells_count"] == 1
    assert Path(he["artifacts"]["hybrid_solids_step"]).is_file()
    assert Path(he["artifacts"]["quarantined_shells_step"]).is_file()

    # 8. build_candidate (clean solid) + verify_solid (deviation against raw_mesh)
    r8a = sess.execute("build_candidate", {"strategy": "clean"})
    assert r8a.ok is True
    r8b = sess.execute("verify_solid", {"check_deviation": True, "n_samples": 1000, "max_rms_mm": 0.5})
    assert r8b.ok is True
    assert r8b.reason == "verified_solid"
    assert r8b.data["solid_check"]["valid_solid"] is True
    assert r8b.data["volume"] == pytest.approx(8000.0, rel=1e-3)
    assert r8b.data["deviation"]["deviation_reference"] == "raw_input_mesh"
    assert r8b.data["deviation"]["rms_mm"] < 0.5

    # Entire action_log must be JSON-serializable with required keys
    encoded = json.dumps(sess.action_log)
    parsed = json.loads(encoded)
    assert len(parsed) == 9
    for entry in parsed:
        for k in ("action", "params", "idempotency_key", "idempotent_replay", "ok", "reason", "metrics_before", "metrics_after"):
            assert k in entry


def test_sdf_heal_open_and_non_manifold_honest_contract():
    # Open single-face hole on box -> heals watertight without touching raw_mesh
    box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    open_box = trimesh.Trimesh(vertices=box.vertices.copy(), faces=box.faces[:-1].copy(), process=False)
    sess = ToolkitSession(mesh=open_box)
    res = sess.execute("sdf_heal")
    assert res.ok is True
    assert res.reason == "healed_watertight"
    assert len(sess.raw_mesh.faces) == len(open_box.faces)

    # Non-manifold mesh (3 triangles sharing one edge) -> honest unavailable without fabricating geometry
    nm_verts = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [5.0, 5.0, 0.0],
        [5.0, -5.0, 0.0],
        [5.0, 0.0, 5.0],
    ])
    nm_faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    nm_mesh = trimesh.Trimesh(vertices=nm_verts, faces=nm_faces, process=False)
    sess2 = ToolkitSession(mesh=nm_mesh)
    res2 = sess2.execute("sdf_heal", {"voxel_pitch_mm": 0.5})
    assert res2.ok is False
    assert res2.reason == "unavailable"
    assert res2.data["non_manifold_edges_before"] >= 1
    assert len(sess2.working_mesh.faces) == 3


def test_verify_solid_rejects_open_shell():
    sess = ToolkitSession(shape=_make_occ_open_face())
    res = sess.execute("verify_solid")
    assert res.ok is False
    assert res.reason == "invalid_solid"
    assert res.data["solid_check"]["valid_solid"] is False


def test_idempotency_replays_without_double_mutation():
    noisy = _make_noisy_box()
    sess = ToolkitSession(mesh=noisy, tol=0.1)

    # intake_check replay
    a1 = sess.execute("intake_check")
    a2 = sess.execute("intake_check")
    assert a1.idempotent_replay is False
    assert a2.idempotent_replay is True
    assert a2.idempotency_key == a1.idempotency_key

    # quarantine_region replay
    q1 = sess.execute("quarantine_region", {"region_id": 3, "reason": "guarded_bspline_saddle"})
    q2 = sess.execute("quarantine_region", {"region_id": 3, "reason": "guarded_bspline_saddle"})
    assert q1.idempotent_replay is False
    assert q2.idempotent_replay is True
    assert q2.idempotency_key == q1.idempotency_key
    assert sess.quarantined_regions == {3: "guarded_bspline_saddle"}

    # tune_tol replay (must not multiply factor twice!)
    t1 = sess.execute("tune_tol", {"factor": 1.5})
    tol_after_1 = sess.tol
    t2 = sess.execute("tune_tol", {"factor": 1.5})
    assert t1.idempotent_replay is False
    assert t2.idempotent_replay is True
    assert t2.idempotency_key == t1.idempotency_key
    assert sess.tol == pytest.approx(tol_after_1)

    # remesh_crease replay (must not smooth a second time!)
    m1 = sess.execute("remesh_crease", {"crease_angle_deg": 25.0, "iterations": 2})
    verts_after_1 = sess.working_mesh.vertices.copy()
    m2 = sess.execute("remesh_crease", {"crease_angle_deg": 25.0, "iterations": 2})
    assert m1.idempotent_replay is False
    assert m2.idempotent_replay is True
    assert m2.idempotency_key == m1.idempotency_key
    assert np.array_equal(sess.working_mesh.vertices, verts_after_1)


def test_critique_retry_rejects_invalid_max_passes():
    sess = ToolkitSession(tol=0.1)
    manifest = _bracket_like_manifest()
    for bad in (0, -1, 3, 5, True, False, "2"):
        with pytest.raises(ValueError, match="max_passes"):
            run_critique_retry(sess, manifest, max_passes=bad)


def test_critique_retry_isolates_single_dominant_region():
    manifest = _bracket_like_manifest()
    dom = select_dominant_failing_region(manifest)
    assert dom is not None
    # R17 has no_kept_piece=True and more free_edges_near (22) than R18 (12) and R3 (14, kept)
    assert dom["region_id"] == 17
    assert "R17" in dom["rationale"]

    # When only guarded_bspline_saddle R3 is failing, R3 is selected with quarantine_region
    manifest_r3 = {
        "choke_points": {"sew_build_fault": {"free_edges": 14}},
        "region_evidence": [manifest["region_evidence"][0]],
    }
    dom_r3 = select_dominant_failing_region(manifest_r3)
    assert dom_r3 is not None
    assert dom_r3["region_id"] == 3
    assert dom_r3["recommended_action"] == "quarantine_region"


def test_critique_retry_stops_early_on_free_edge_regression():
    # LIGHT_BRACKET scenario: prev_free_edges=109 -> pass 1 moves to 111 -> stop immediately!
    calls = []

    def regressing_builder(**kwargs):
        calls.append(kwargs)
        return {"ok": False, "free_edges": 111, "regions_without_piece": []}

    sess = ToolkitSession(tol=0.1, builder=regressing_builder)
    rep = run_critique_retry(sess, _bracket_like_manifest(), max_passes=2)
    assert isinstance(rep, CritiqueRetryReport)
    assert rep.passes_run == 1
    assert rep.stopped_early is True
    assert rep.stop_reason == "free_edges_did_not_improve"
    assert rep.target_region == 17
    assert rep.initial_free_edges == 109
    assert rep.final_free_edges == 111
    assert len(calls) == 1
    assert calls[0]["target_region"] == 17
    # Verify JSON serializability
    parsed = json.loads(json.dumps(rep.to_dict()))
    assert parsed["stop_reason"] == "free_edges_did_not_improve"


def test_critique_retry_closes_on_pass_1_and_pass_2():
    # Pass 1 closes immediately
    sess1 = ToolkitSession(
        tol=0.1,
        builder=lambda **kw: {"ok": True, "free_edges": 0, "regions_without_piece": []},
    )
    rep1 = run_critique_retry(sess1, _bracket_like_manifest(), max_passes=2)
    assert rep1.passes_run == 1
    assert rep1.stopped_early is True
    assert rep1.stop_reason == "solid_closed"
    assert rep1.ok is True

    # Pass 1 improves (109 -> 40), pass 2 closes (40 -> 0)
    seq = iter([
        {"ok": False, "free_edges": 40, "regions_without_piece": [17]},
        {"ok": True, "free_edges": 0, "regions_without_piece": []},
    ])
    sess2 = ToolkitSession(tol=0.1, builder=lambda **kw: next(seq))
    rep2 = run_critique_retry(sess2, _bracket_like_manifest(), max_passes=2)
    assert rep2.passes_run == 2
    assert rep2.stopped_early is False
    assert rep2.stop_reason == "solid_closed"
    assert rep2.ok is True
    assert rep2.final_free_edges == 0


def test_critique_retry_caps_at_max_passes_on_partial_improvement():
    seq = iter([
        {"ok": False, "free_edges": 60, "regions_without_piece": [17]},
        {"ok": False, "free_edges": 20, "regions_without_piece": [17]},
        {"ok": True, "free_edges": 0, "regions_without_piece": []},  # must never be called
    ])
    calls = []

    def builder(**kw):
        calls.append(kw)
        return next(seq)

    sess = ToolkitSession(tol=0.1, builder=builder)
    rep = run_critique_retry(sess, _bracket_like_manifest(), max_passes=2)
    assert rep.passes_run == 2
    assert rep.stopped_early is False
    assert rep.stop_reason == "max_passes_reached"
    assert rep.final_free_edges == 20
    assert len(calls) == 2
