"""Stage 2 (2.1.0) PR 2 regression tests: opt-in crease-preserving denoising.

Default off leaves the mesh untouched; noisy chamfered blocks get smoother interior
faces while sharp crease / chamfer vertices, open boundaries and non-manifold vertices
stay exactly fixed; the off/on/auto gate skips clean CAD tessellations.
"""
from __future__ import annotations

import json

import numpy as np
import trimesh

from meshsolid.crease_denoise import (
    _topology,
    denoise_mesh_crease_preserving,
    run_crease_denoise_stage,
    should_apply_crease_denoise,
)


def _chamfered_box(a=10.0, b=8.0, c=6.0, ch=1.5) -> trimesh.Trimesh:
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts.append([sx * (a - ch), sy * b, sz * c])
                pts.append([sx * a, sy * (b - ch), sz * c])
                pts.append([sx * a, sy * b, sz * (c - ch)])
    return trimesh.convex.convex_hull(np.array(pts, float))


def _noisy_chamfered_block(subdiv=3, amp=0.01, seed=0):
    clean = _chamfered_box()
    for _ in range(subdiv):
        clean = clean.subdivide()
    V = np.asarray(clean.vertices, float).copy()
    F = np.asarray(clean.faces, np.int64)
    crease_locked, _, _ = _topology(V, F, 25.0, True)
    rng = np.random.default_rng(seed)
    n = np.asarray(clean.vertex_normals, float)
    Vn = V.copy()
    idx = ~crease_locked
    Vn[idx] += n[idx] * rng.normal(0.0, amp, int(idx.sum()))[:, None]
    noisy = trimesh.Trimesh(Vn, F, process=False)
    return clean, noisy, crease_locked


def _plane_distance_rms(clean, X, mask):
    """RMS distance of vertices X[mask] to the plane of an incident face of the clean mesh."""
    Vc = np.asarray(clean.vertices, float)
    F = np.asarray(clean.faces, np.int64)
    fn = np.asarray(clean.face_normals, float)
    best = np.full(len(Vc), np.inf)
    for k in range(3):
        vid = F[:, k]
        d = np.abs(np.einsum("ij,ij->i", X[vid] - Vc[vid], fn))
        np.minimum.at(best, vid, d)
    vals = best[mask]
    return float(np.sqrt(np.mean(vals * vals)))


def test_default_off_leaves_mesh_bit_for_bit_unchanged():
    from meshsolid import pipeline

    assert pipeline.Params().crease_denoise == "off"
    _, noisy, _ = _noisy_chamfered_block()
    before = np.asarray(noisy.vertices).tobytes()
    out, diag = run_crease_denoise_stage(noisy, "off", {"hygiene_status": "warn"}, {"class": "scan"})
    assert out is noisy
    assert np.asarray(out.vertices).tobytes() == before
    assert diag["applied"] is False
    assert diag["reason"] == "disabled_by_default"
    assert diag["mode"] == "off"


def test_noisy_chamfered_block_smooths_interior_and_locks_creases():
    clean, noisy, crease_locked = _noisy_chamfered_block()
    Vn = np.asarray(noisy.vertices, float)
    out, diag = denoise_mesh_crease_preserving(noisy)
    Vo = np.asarray(out.vertices, float)

    assert diag["applied"] is True
    assert diag["locked_crease_edges"] > 0
    assert crease_locked.sum() > 0
    # zero chamfer melting: every sharp crease / chamfer vertex is exactly where it was
    assert diag["locked_vertex_max_drift_mm"] == 0.0
    assert np.array_equal(Vo[crease_locked], Vn[crease_locked])

    assert diag["normal_rms_after_deg"] < diag["normal_rms_before_deg"]
    assert diag["normal_rms_after_deg"] < 0.6 * diag["normal_rms_before_deg"]

    interior = ~crease_locked
    rms_before = _plane_distance_rms(clean, Vn, interior)
    rms_after = _plane_distance_rms(clean, Vo, interior)
    assert rms_after < rms_before
    assert rms_after < 0.75 * rms_before
    # input mesh not modified, connectivity preserved
    assert np.array_equal(np.asarray(out.faces), np.asarray(noisy.faces))


def test_denoiser_is_deterministic_and_respects_max_disp():
    _, noisy, _ = _noisy_chamfered_block()
    a, da = denoise_mesh_crease_preserving(noisy)
    b, db = denoise_mesh_crease_preserving(noisy)
    assert np.array_equal(np.asarray(a.vertices), np.asarray(b.vertices))
    assert da == db
    c, dc = denoise_mesh_crease_preserving(noisy, max_disp_mm=0.002)
    assert dc["max_displacement_mm"] <= 0.002 + 1e-12
    assert dc["locked_vertex_max_drift_mm"] == 0.0


def test_open_boundary_vertices_locked():
    nx, ny = 9, 7
    xs = np.linspace(0, 8, nx)
    ys = np.linspace(0, 6, ny)
    V = np.array([[x, y, 0.0] for y in ys for x in xs])
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            F.append([a, a + 1, a + nx + 1])
            F.append([a, a + nx + 1, a + nx])
    F = np.array(F, np.int64)
    boundary = np.zeros(len(V), bool)
    for j in range(ny):
        for i in range(nx):
            if i in (0, nx - 1) or j in (0, ny - 1):
                boundary[j * nx + i] = True
    rng = np.random.default_rng(1)
    Vn = V.copy()
    Vn[~boundary, 2] += rng.normal(0, 0.02, int((~boundary).sum()))
    mesh = trimesh.Trimesh(Vn, F, process=False)
    out, diag = denoise_mesh_crease_preserving(mesh, lock_boundaries=True)
    Vo = np.asarray(out.vertices, float)
    assert diag["locked_boundary_edges"] > 0
    assert diag["locked_vertex_max_drift_mm"] == 0.0
    assert np.array_equal(Vo[boundary], Vn[boundary])
    assert np.sqrt(np.mean(Vo[~boundary, 2] ** 2)) < np.sqrt(np.mean(Vn[~boundary, 2] ** 2))


def test_non_manifold_edge_vertices_locked():
    # three triangles sharing edge (0, 1): non-manifold
    V = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, -1.0, 0.0],
        [0.5, 0.0, 1.0],
        [0.5, 1.5, 0.3],
        [0.5, -1.5, -0.2],
    ])
    F = np.array([
        [0, 1, 2],
        [1, 0, 3],
        [0, 1, 4],
        [2, 1, 5],
        [0, 2, 5],
        [3, 1, 6],
        [0, 3, 6],
    ], np.int64)
    mesh = trimesh.Trimesh(V, F, process=False)
    locked, _, info = _topology(V, F, 25.0, True)
    assert info["locked_non_manifold_edges"] >= 1
    assert locked[0] and locked[1]
    out, diag = denoise_mesh_crease_preserving(mesh, lock_boundaries=False)
    Vo = np.asarray(out.vertices, float)
    assert diag["locked_non_manifold_edges"] >= 1
    assert np.array_equal(Vo[[0, 1]], V[[0, 1]])
    assert diag["locked_vertex_max_drift_mm"] == 0.0


def test_gate_off_on_auto():
    clean = {"hygiene_status": "clean"}
    warn = {"hygiene_status": "warn"}
    quar = {"hygiene_status": "quarantine_recommended"}
    for hyg in (clean, warn, quar):
        for cls in ("scan", "cad_tessellation", "lowres_tessellation", None):
            assert should_apply_crease_denoise("off", hyg, cls) is False
            assert should_apply_crease_denoise("on", hyg, cls) is True
    assert should_apply_crease_denoise("auto", clean, "cad_tessellation") is False
    assert should_apply_crease_denoise("auto", clean, "lowres_tessellation") is False
    assert should_apply_crease_denoise("auto", clean, {"class": "lowres_tessellation"}) is False
    assert should_apply_crease_denoise("auto", clean, "scan") is True
    assert should_apply_crease_denoise("auto", clean, "decimated") is True
    assert should_apply_crease_denoise("auto", warn, "cad_tessellation") is True
    assert should_apply_crease_denoise("auto", quar, "lowres_tessellation") is True
    assert should_apply_crease_denoise("auto", clean, None) is False
    _, noisy, _ = _noisy_chamfered_block()
    out, diag = run_crease_denoise_stage(noisy, "auto", clean, "lowres_tessellation")
    assert out is noisy and diag["applied"] is False
    assert diag["reason"] == "auto_skip_clean_cad_tessellation"
    out2, diag2 = run_crease_denoise_stage(noisy, "auto", clean, "scan")
    assert diag2["applied"] is True
    assert diag2["locked_vertex_max_drift_mm"] == 0.0
    assert out2 is not noisy


def test_pipeline_on_records_stage_and_manifest(tmp_path):
    from meshsolid import pipeline
    from meshsolid.manifest import MANIFEST_SCHEMA_VERSION

    _, noisy, _ = _noisy_chamfered_block(subdiv=2, amp=0.01)
    stl = tmp_path / "chamfer.stl"
    noisy.export(str(stl))
    rep, *_ = pipeline.run(
        str(stl),
        out_step=str(tmp_path / "chamfer.step"),
        report_path=str(tmp_path / "chamfer.report.json"),
        params=pipeline.Params(impeller="off", gears="off", screws="off", crease_denoise="on"),
    )
    cd = rep["stages"]["crease_denoise"]
    assert cd["mode"] == "on"
    assert cd["applied"] is True
    assert cd["locked_vertex_max_drift_mm"] == 0.0
    manifest = json.loads((tmp_path / "chamfer.manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    mcd = manifest["choke_points"]["intake_gate"]["crease_denoise"]
    assert mcd["applied"] is True
    assert mcd["mode"] == "on"


def test_pipeline_default_off_records_disabled_stage(tmp_path):
    from meshsolid import pipeline

    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=(30.0, 20.0, 10.0)).export(str(stl))
    rep, *_ = pipeline.run(
        str(stl),
        out_step=str(tmp_path / "box.step"),
        report_path=str(tmp_path / "box.report.json"),
        params=pipeline.Params(impeller="off", gears="off", screws="off"),
    )
    cd = rep["stages"]["crease_denoise"]
    assert cd["applied"] is False
    assert cd["reason"] == "disabled_by_default"
    manifest = json.loads((tmp_path / "box.manifest.json").read_text(encoding="utf-8"))
    assert manifest["choke_points"]["intake_gate"]["crease_denoise"]["reason"] == "disabled_by_default"
    assert rep["status"] == "ok"
