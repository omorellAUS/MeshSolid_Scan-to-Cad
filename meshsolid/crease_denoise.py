"""Stage 2 (2.1.0) PR 2: opt-in crease-preserving mesh denoising.

Bilateral face-normal filtering (only across non-crease face neighbours) followed by the
Sun et al. plane-projection vertex update. Every vertex incident to a sharp dihedral edge
(dihedral >= crease_angle_deg), an open boundary edge, or a non-manifold edge is locked
and never moved, so chamfers, sharp bracket edges and open borders cannot melt or shrink.

Off by default: Params.crease_denoise == "off" never moves a vertex, so existing runs are
unchanged. Deterministic: no randomness, fixed iteration order.
"""
from __future__ import annotations

from typing import Any

import numpy as np

CREASE_DENOISE_MODES = ("off", "on", "auto")
CAD_TESSELLATION_CLASSES = ("cad_tessellation", "lowres_tessellation")
NOISY_CLASSES = ("scan", "decimated")


def _empty_diag(reason: str, crease_angle_deg: float, iterations: int) -> dict[str, Any]:
    return {
        "applied": False,
        "reason": reason,
        "crease_angle_deg": float(crease_angle_deg),
        "iterations": int(iterations),
        "locked_crease_edges": 0,
        "locked_boundary_edges": 0,
        "locked_non_manifold_edges": 0,
        "locked_vertices": 0,
        "total_vertices": 0,
        "rms_displacement_mm": 0.0,
        "max_displacement_mm": 0.0,
        "locked_vertex_max_drift_mm": 0.0,
        "normal_rms_before_deg": 0.0,
        "normal_rms_after_deg": 0.0,
    }


def _face_geometry(V: np.ndarray, F: np.ndarray):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ln = np.linalg.norm(fn, axis=1)
    ok = ln > 1e-15
    n = np.zeros_like(fn)
    n[ok] = fn[ok] / ln[ok, None]
    c = V[F].mean(axis=1)
    area = 0.5 * ln
    return n, c, area, ok


def _edge_table(F: np.ndarray):
    n_faces = len(F)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    face_of = np.tile(np.arange(n_faces), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key = key[order]
    face_of = face_of[order]
    new = np.ones(len(key), bool)
    if len(key):
        new[1:] = np.any(key[1:] != key[:-1], axis=1)
    start = np.flatnonzero(new)
    counts = np.diff(np.append(start, len(key)))
    edges = key[start]
    return edges, counts, start, face_of


def _topology(V: np.ndarray, F: np.ndarray, crease_angle_deg: float, lock_boundaries: bool):
    n, _, _, ok = _face_geometry(V, F)
    edges, counts, start, face_of = _edge_table(F)
    manifold = counts == 2
    boundary = counts == 1
    nonman = counts > 2
    m_start = start[manifold]
    f0 = face_of[m_start]
    f1 = face_of[m_start + 1]
    dots = np.clip(np.einsum("ij,ij->i", n[f0], n[f1]), -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    degen = ~(ok[f0] & ok[f1])
    crease = (ang >= float(crease_angle_deg)) | degen
    smooth = ~crease
    locked = np.zeros(len(V), bool)
    crease_edges = edges[manifold][crease]
    if len(crease_edges):
        locked[crease_edges.ravel()] = True
    if lock_boundaries and boundary.any():
        locked[edges[boundary].ravel()] = True
    # non-manifold vertices are never interior: always locked
    if nonman.any():
        locked[edges[nonman].ravel()] = True
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    locked[~used] = True
    if (~ok).any():
        locked[F[~ok].ravel()] = True
    adj = (f0[smooth], f1[smooth])
    info = {
        "locked_crease_edges": int(crease.sum()),
        "locked_boundary_edges": int(boundary.sum()),
        "locked_non_manifold_edges": int(nonman.sum()),
    }
    return locked, adj, info


def _interior_normal_rms_deg(V, F, adj) -> float:
    f0, f1 = adj
    if len(f0) == 0:
        return 0.0
    n, _, _, _ = _face_geometry(V, F)
    dots = np.clip(np.einsum("ij,ij->i", n[f0], n[f1]), -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    return float(np.sqrt(np.mean(ang * ang)))


def _bilateral_normals(n, c, area, adj, sigma_s, sigma_r, ok):
    f0, f1 = adj
    acc = n * area[:, None]
    if len(f0):
        d = np.linalg.norm(c[f0] - c[f1], axis=1)
        dn = np.linalg.norm(n[f0] - n[f1], axis=1)
        w = np.exp(-(d * d) / (2.0 * sigma_s * sigma_s)) * np.exp(-(dn * dn) / (2.0 * sigma_r * sigma_r))
        w = w * np.sqrt(area[f0] * area[f1])
        w = np.where(ok[f0] & ok[f1], w, 0.0)
        np.add.at(acc, f0, w[:, None] * n[f1])
        np.add.at(acc, f1, w[:, None] * n[f0])
    ln = np.linalg.norm(acc, axis=1)
    out = n.copy()
    good = (ln > 1e-15) & ok
    out[good] = acc[good] / ln[good, None]
    return out


def _vertex_update(V, F, nf, cf, ok, unlocked):
    """Sun et al.: v += (1/|F_v|) sum_f n_f (n_f . (c_f - v)), unlocked vertices only."""
    corners_v = F.ravel()
    face_rep = np.repeat(np.arange(len(F)), 3)
    nn = nf[face_rep]
    cc = cf[face_rep]
    vv = V[corners_v]
    proj = np.einsum("ij,ij->i", nn, cc - vv)[:, None] * nn
    proj[~ok[face_rep]] = 0.0
    acc = np.zeros_like(V)
    cnt = np.zeros(len(V))
    np.add.at(acc, corners_v, proj)
    np.add.at(cnt, corners_v, ok[face_rep].astype(float))
    delta = np.zeros_like(V)
    m = (cnt > 0) & unlocked
    delta[m] = acc[m] / cnt[m, None]
    return V + delta


def denoise_mesh_crease_preserving(
    mesh,
    *,
    crease_angle_deg: float = 25.0,
    iterations: int = 3,
    sigma_s: float | None = None,
    sigma_r: float = 0.25,
    max_disp_mm: float | None = None,
    lock_boundaries: bool = True,
):
    """Denoise mesh while keeping sharp creases, boundaries and non-manifold vertices fixed.

    Returns (denoised_mesh, diag). The input mesh is not modified. Face connectivity is
    unchanged, so face indices stay aligned with the input.
    """
    V0 = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if len(F) == 0 or len(V0) == 0:
        return mesh.copy(), _empty_diag("empty_mesh", crease_angle_deg, iterations)

    locked, adj, info = _topology(V0, F, crease_angle_deg, lock_boundaries)
    normal_before = _interior_normal_rms_deg(V0, F, adj)

    if sigma_s is None:
        f0, f1 = adj
        _, c0, _, _ = _face_geometry(V0, F)
        if len(f0):
            sigma_s_used = float(np.median(np.linalg.norm(c0[f0] - c0[f1], axis=1)))
        else:
            E = np.asarray(mesh.edges_unique)
            sigma_s_used = float(np.median(np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1))) if len(E) else 1.0
    else:
        sigma_s_used = float(sigma_s)
    sigma_s_used = max(sigma_s_used, 1e-12)
    sigma_r_used = max(float(sigma_r), 1e-12)

    unlocked = ~locked
    V = V0.copy()
    n_iter = max(int(iterations), 0)
    for _ in range(n_iter):
        n, c, area, ok = _face_geometry(V, F)
        nf = _bilateral_normals(n, c, area, adj, sigma_s_used, sigma_r_used, ok)
        V = _vertex_update(V, F, nf, c, ok, unlocked)
        if max_disp_mm is not None:
            disp = V - V0
            dl = np.linalg.norm(disp, axis=1)
            over = dl > float(max_disp_mm)
            if over.any():
                V[over] = V0[over] + disp[over] * (float(max_disp_mm) / dl[over])[:, None]
        V[locked] = V0[locked]

    _, adj_after, _ = _topology(V, F, crease_angle_deg, lock_boundaries)
    normal_after = _interior_normal_rms_deg(V, F, adj_after)

    disp = np.linalg.norm(V - V0, axis=1)
    drift = float(disp[locked].max()) if locked.any() else 0.0
    out = mesh.copy()
    out.vertices = V

    diag = {
        "applied": True,
        "reason": "applied",
        "crease_angle_deg": float(crease_angle_deg),
        "iterations": n_iter,
        "sigma_s_mm": round(sigma_s_used, 6),
        "sigma_r": float(sigma_r),
        "max_disp_mm": None if max_disp_mm is None else float(max_disp_mm),
        "lock_boundaries": bool(lock_boundaries),
        "locked_crease_edges": info["locked_crease_edges"],
        "locked_boundary_edges": info["locked_boundary_edges"],
        "locked_non_manifold_edges": info["locked_non_manifold_edges"],
        "locked_vertices": int(locked.sum()),
        "total_vertices": int(len(V0)),
        "rms_displacement_mm": float(np.sqrt(np.mean(disp * disp))),
        "max_displacement_mm": float(disp.max()) if len(disp) else 0.0,
        "locked_vertex_max_drift_mm": drift,
        "normal_rms_before_deg": normal_before,
        "normal_rms_after_deg": normal_after,
        "normal_rms_definition": "RMS dihedral angle (deg) across smooth (non-crease) manifold interior edges",
    }
    return out, diag


def _hygiene_status(hygiene) -> str:
    if isinstance(hygiene, dict):
        return str(hygiene.get("hygiene_status") or "unknown")
    if isinstance(hygiene, str):
        return hygiene
    return "unknown"


def _class_name(input_class) -> str | None:
    if isinstance(input_class, dict):
        v = input_class.get("class")
        return None if v is None else str(v)
    if isinstance(input_class, str):
        return input_class
    return None


def crease_denoise_decision(mode, hygiene, input_class=None, *, empty: bool = False) -> tuple[bool, str]:
    """Return (apply, reason) for the opt-in / hygiene gate."""
    m = str(mode or "off").strip().lower()
    if m == "off":
        return False, "disabled_by_default"
    if m not in CREASE_DENOISE_MODES:
        return False, "unknown_mode:" + m
    if empty:
        return False, "empty_mesh"
    if m == "on":
        return True, "forced_on"
    hs = _hygiene_status(hygiene)
    cls = _class_name(input_class)
    if cls in CAD_TESSELLATION_CLASSES and hs == "clean":
        return False, "auto_skip_clean_cad_tessellation"
    if cls in NOISY_CLASSES:
        return True, "auto_noisy_input_class:" + cls
    if hs in ("warn", "quarantine_recommended"):
        return True, "auto_hygiene_" + hs
    return False, "auto_no_noise_evidence"


def should_apply_crease_denoise(mode, hygiene, input_class=None) -> bool:
    """Gate: off (default) -> False; on -> True; auto -> only noisy scans / hygiene flags."""
    return crease_denoise_decision(mode, hygiene, input_class)[0]


def run_crease_denoise_stage(mesh, mode, hygiene, input_class=None):
    """Pipeline helper: apply the gate, denoise when it says so, never raise.

    Returns (mesh, diag); mesh is the input object itself when nothing was applied.
    """
    empty = len(getattr(mesh, "faces", [])) == 0
    apply, reason = crease_denoise_decision(mode, hygiene, input_class, empty=empty)
    if not apply:
        diag = _empty_diag(reason, 25.0, 3)
        diag["mode"] = str(mode or "off")
        diag["total_vertices"] = int(len(getattr(mesh, "vertices", [])))
        return mesh, diag
    try:
        out, diag = denoise_mesh_crease_preserving(mesh)
    except Exception as ex:  # noqa: BLE001
        diag = _empty_diag("error:" + type(ex).__name__ + ": " + str(ex), 25.0, 3)
        diag["mode"] = str(mode or "off")
        return mesh, diag
    diag["mode"] = str(mode or "off")
    diag["gate_reason"] = reason
    return out, diag
