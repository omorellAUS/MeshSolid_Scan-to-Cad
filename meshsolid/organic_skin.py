"""Whole-body organic/freeform routing and 6-patch cube-sphere B-spline skin builder.

Routes closed organic / doubly-curved meshes (such as shoe lasts or sculpted ergonomic bodies)
to a dedicated whole-body B-spline skin before analytic segmentation, so they are not trapped
in analytic primitive fitting or bogus revolved solids.

Clean-room implementation using NumPy, SciPy sparse CG, trimesh ray casting, and OpenCascade (OCP).
Never modifies, smooths, or decimates the input mesh; deviation is always measured against the
original input mesh.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ------------------------------------------------------------------ routing thresholds
# Chosen from measurements across shoe_last_v2, shoe_last_v1, 6 prismatic fixtures,
# LIGHT_BRACKET, basic.stl, STAGE3 impeller, synthetic gears, and synthetic organic/CAD shapes:
#   shoe_last_v2: pln1=0.288, top3_n=0.166, dc15=0.479, smA=0.852 -> ROUTE
#   shoe_last_v1: pln1=0.289, top3_n=0.165, dc15=0.475, smA=0.868 -> ROUTE
#   STAGE3:       pln1=0.366, top3_n=0.345, dc15=0.589, smA=0.977 -> NO (also caught by impeller_probe)
#   LIGHT_BRACKET:pln1=0.503, top3_n=0.369, dc15=0.215, smA=0.358 -> NO
#   fixtures 1-6: pln1=0.527..0.943, top3_n=0.533..0.700, dc15<=0.006 -> NO
#   basic.stl:    pln1=1.000, top3_n=0.688, dc15=0.000 -> NO
ORGANIC_MIN_FACES = 2000
ORGANIC_MAX_PLANAR_PATCH_FRAC = 0.35
ORGANIC_MAX_TOP3_NORMAL_FRAC = 0.25
ORGANIC_MIN_DOUBLY_CURVED_FRAC = 0.35
ORGANIC_MIN_SMOOTH_AREA_FRAC = 0.65
# Noise-robust machined/revolved/prismatic guards (measured across bearings, seals,
# keyway shafts, stepped shafts, pipe elbow, rotated noisy boxes, STAGE3, LIGHT_BRACKET
# vs shoe_last_v2, shoe_last_single, and deformed ellipsoid):
ORGANIC_MAX_ANALYTIC_PLANE_CYL_FRAC = 0.25
ORGANIC_MAX_REVOLVED_FRAC = 0.85
ORGANIC_MAX_TOP3_ANTIPODAL_FRAC = 0.55

_COPLANAR_DEG = 1.5
_SHARP_VERTEX_DEG = 25.0
_DOUBLY_CURVED_K_DIM = 0.15
_SMOOTH_COMP_DEG = 25.0
_PLANAR_COMP_RES = 0.985
_CYL_COMP_SV_MIN = 0.08
_ANTIPODAL_CONE_DEG = 10.0

_RAY_DEFAULT_MAX_RAYS = 153_600  # 6*160*160: the default fine grid is never reduced
_RAY_MAX_BATCH_WORK = 2_500_000
_RAY_MAX_BATCH_SIZE = 512
_RAY_MIN_BATCH_SIZE = 16


def organic_signals(mesh) -> dict:
    """Compute fast O(F+V) geometric signals that separate organic closed bodies from prismatic/CAD parts."""
    t0 = time.time()
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, int)
    nV, nF = int(len(V)), int(len(F))
    wt = bool(getattr(mesh, "is_watertight", False))
    area = np.asarray(mesh.area_faces, float)
    tot_area = float(area.sum()) or 1.0

    adj = np.asarray(mesh.face_adjacency, int)
    ang = np.asarray(mesh.face_adjacency_angles, float)
    adj_edges = np.asarray(mesh.face_adjacency_edges, int)

    # 1. Connected coplanar patches (dihedral <= 1.5 deg) with individual area >= 1% of total area
    parent = np.arange(nF, dtype=int)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(adj):
        for a, b in adj[ang <= np.radians(_COPLANAR_DEG)]:
            ra, rb = _find(int(a)), _find(int(b))
            if ra != rb:
                parent[ra] = rb
    for i in range(nF):
        parent[i] = _find(i)
    patch_areas = np.bincount(parent, weights=area, minlength=nF)
    max_plane_frac = float(patch_areas.max() / tot_area) if nF else 0.0
    planar_patch_frac = float(patch_areas[patch_areas >= 0.01 * tot_area].sum() / tot_area) if nF else 0.0

    # 2. Area share of top-3 normal direction bins (~3 deg quantization on the unit sphere)
    fn = np.asarray(mesh.face_normals, float)
    if nF:
        q = np.round(fn * 18.0).astype(int)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        bin_areas = np.bincount(inv, weights=area)
        top3_normal_frac = float(np.sort(bin_areas)[-3:].sum() / tot_area)
    else:
        top3_normal_frac = 0.0

    # 3. Discrete Gaussian curvature (angle defect) on smooth (non-sharp) vertices
    if nF and nV:
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]

        def _vangle(a, b):
            denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-15)
            return np.arccos(np.clip(np.sum(a * b, axis=1) / denom, -1.0, 1.0))

        ang_sum = np.zeros(nV, float)
        np.add.at(ang_sum, F[:, 0], _vangle(v1 - v0, v2 - v0))
        np.add.at(ang_sum, F[:, 1], _vangle(v0 - v1, v2 - v1))
        np.add.at(ang_sum, F[:, 2], _vangle(v0 - v2, v1 - v2))
        v_area = np.zeros(nV, float)
        np.add.at(v_area, F[:, 0], area / 3.0)
        np.add.at(v_area, F[:, 1], area / 3.0)
        np.add.at(v_area, F[:, 2], area / 3.0)
        # Dimensionless |K| * (A / (4*pi)); equals 1.0 on a sphere of any size, 0 on planes/cylinders/cones
        k_dim = (np.abs(2.0 * np.pi - ang_sum) / np.maximum(v_area, 1e-15)) * (tot_area / (4.0 * np.pi))
        sharp_v = np.zeros(nV, bool)
        if len(adj_edges):
            sharp_v[adj_edges[ang >= np.radians(_SHARP_VERTEX_DEG)].ravel()] = True
        smooth_v = ~sharp_v
        smooth_area_frac = float(v_area[smooth_v].sum() / tot_area)
        doubly_curved_frac = float(v_area[smooth_v & (k_dim > _DOUBLY_CURVED_K_DIM)].sum() / tot_area)
    else:
        smooth_area_frac = 0.0
        doubly_curved_frac = 0.0

    # 4. Noise-robust sharp-crease-bounded planar + cylindrical component coverage
    # Partition faces across edges with dihedral <= 25 deg; on noisy machined scans,
    # scan jitter on a flat plane or cylinder is ~2-8 deg while machined creases are >=30 deg.
    sharp_bounded_planar_frac = 0.0
    sharp_bounded_cyl_frac = 0.0
    if nF:
        p_sm = np.arange(nF, dtype=int)

        def _find_sm(x: int) -> int:
            while p_sm[x] != x:
                p_sm[x] = p_sm[p_sm[x]]
                x = p_sm[x]
            return x

        if len(adj):
            for a, b in adj[ang <= np.radians(_SMOOTH_COMP_DEG)]:
                ra, rb = _find_sm(int(a)), _find_sm(int(b))
                if ra != rb:
                    p_sm[ra] = rb
        for i in range(nF):
            p_sm[i] = _find_sm(i)
        comps: dict[int, list[int]] = {}
        for i in range(nF):
            comps.setdefault(int(p_sm[i]), []).append(i)
        flat_area = 0.0
        cyl_area = 0.0
        for idxs in comps.values():
            idx = np.asarray(idxs, dtype=int)
            ca = float(area[idx].sum())
            if ca < 0.01 * tot_area:
                continue
            nv = (fn[idx] * area[idx, None]).sum(axis=0)
            res = float(np.linalg.norm(nv) / ca)
            if res >= _PLANAR_COMP_RES:
                flat_area += ca
            else:
                wn = fn[idx] * np.sqrt(area[idx, None] / ca)
                sv = np.linalg.svd(wn, compute_uv=False)
                if len(sv) >= 3 and float(sv[2]) < _CYL_COMP_SV_MIN:
                    cyl_area += ca
        sharp_bounded_planar_frac = float(flat_area / tot_area)
        sharp_bounded_cyl_frac = float(cyl_area / tot_area)
    analytic_plane_cyl_frac = sharp_bounded_planar_frac + sharp_bounded_cyl_frac

    # 5. Noise-robust top-3 antipodal 10-deg normal cones (catches noisy/filleted boxes & brackets)
    top3_antipodal_10deg_frac = 0.0
    if nF:
        rem = np.ones(nF, dtype=bool)
        cos_cone = float(np.cos(np.radians(_ANTIPODAL_CONE_DEG)))
        for _ in range(3):
            if not np.any(rem):
                break
            qr = np.round(fn[rem] * 6.0).astype(int)
            uq, inv_r = np.unique(qr, axis=0, return_inverse=True)
            ba = np.bincount(inv_r, weights=area[rem])
            best_d = uq[int(np.argmax(ba))].astype(float)
            dn = float(np.linalg.norm(best_d))
            if dn < 1e-9:
                break
            best_d /= dn
            hit = rem & (np.abs(fn @ best_d) >= cos_cone)
            top3_antipodal_10deg_frac += float(area[hit].sum() / tot_area)
            rem &= ~hit

    # 6. Global axisymmetry / surface-of-revolution meridional area fraction
    # Catches turned/revolved parts (bearings, seals, shafts, keyways, pulleys) even without sharp creases.
    revolved_area_frac = 0.0
    if nF:
        centers = np.asarray(mesh.triangles_center, float)
        ctr = np.average(centers, axis=0, weights=area)
        rel_c = centers - ctr[None, :]
        _, _, vt_c = np.linalg.svd(rel_c, full_matrices=False)
        _, _, vt_n = np.linalg.svd(fn * np.sqrt(area[:, None]), full_matrices=False)
        cand_axes = list(vt_c) + list(vt_n) + list(np.eye(3))
        for u in cand_axes:
            un = float(np.linalg.norm(u))
            if un < 1e-9:
                continue
            u = u / un
            r_vec = rel_c - np.outer(rel_c @ u, u)
            rn = np.linalg.norm(r_vec, axis=1)
            r_hat = r_vec / np.maximum(rn[:, None], 1e-9)
            tang = np.cross(u[None, :], r_hat)
            meridional = (rn < 1e-6) | (np.abs(fn @ u) > 0.92) | (np.abs(np.sum(fn * tang, axis=1)) < 0.15)
            frac = float(area[meridional].sum() / tot_area)
            if frac > revolved_area_frac:
                revolved_area_frac = frac

    return {
        "faces": nF,
        "watertight": wt,
        "max_planar_patch_frac": round(max_plane_frac, 4),
        "planar_patch_area_frac": round(planar_patch_frac, 4),
        "top3_normal_area_frac": round(top3_normal_frac, 4),
        "smooth_doubly_curved_area_frac": round(doubly_curved_frac, 4),
        "smooth_area_frac": round(smooth_area_frac, 4),
        "sharp_bounded_planar_frac": round(sharp_bounded_planar_frac, 4),
        "sharp_bounded_cylindrical_frac": round(sharp_bounded_cyl_frac, 4),
        "analytic_plane_cyl_frac": round(analytic_plane_cyl_frac, 4),
        "top3_antipodal_10deg_frac": round(top3_antipodal_10deg_frac, 4),
        "revolved_area_frac": round(revolved_area_frac, 4),
        "seconds": round(time.time() - t0, 4),
    }


def should_route_organic(mesh, route_mode: str = "auto") -> tuple[bool, dict]:
    """Decide whether to route mesh to the whole-body freeform skin path.

    route_mode is 'auto', 'freeform', or 'analytic'.
    """
    mode = str(route_mode or "auto").strip().lower()
    if mode not in ("auto", "freeform", "analytic"):
        raise ValueError(f"unknown route mode {route_mode!r}; expected auto, freeform, or analytic")
    sig = organic_signals(mesh)
    thresholds = {
        "min_faces": ORGANIC_MIN_FACES,
        "max_planar_patch_area_frac": ORGANIC_MAX_PLANAR_PATCH_FRAC,
        "max_top3_normal_area_frac": ORGANIC_MAX_TOP3_NORMAL_FRAC,
        "min_smooth_doubly_curved_area_frac": ORGANIC_MIN_DOUBLY_CURVED_FRAC,
        "min_smooth_area_frac": ORGANIC_MIN_SMOOTH_AREA_FRAC,
        "max_analytic_plane_cyl_frac": ORGANIC_MAX_ANALYTIC_PLANE_CYL_FRAC,
        "max_revolved_area_frac": ORGANIC_MAX_REVOLVED_FRAC,
        "max_top3_antipodal_10deg_frac": ORGANIC_MAX_TOP3_ANTIPODAL_FRAC,
    }
    if mode == "analytic":
        return False, {"mode": mode, "routed": False, "reason": "forced_analytic", "signals": sig, "thresholds": thresholds}
    if mode == "freeform":
        return True, {"mode": mode, "routed": True, "reason": "forced_freeform", "signals": sig, "thresholds": thresholds}

    checks = {
        "watertight": bool(sig["watertight"]),
        "min_faces": sig["faces"] >= ORGANIC_MIN_FACES,
        "low_planar_area": sig["planar_patch_area_frac"] < ORGANIC_MAX_PLANAR_PATCH_FRAC,
        "low_top3_normals": sig["top3_normal_area_frac"] < ORGANIC_MAX_TOP3_NORMAL_FRAC,
        "high_doubly_curved": sig["smooth_doubly_curved_area_frac"] >= ORGANIC_MIN_DOUBLY_CURVED_FRAC,
        "high_smooth_area": sig["smooth_area_frac"] >= ORGANIC_MIN_SMOOTH_AREA_FRAC,
        "low_analytic_plane_cyl": sig["analytic_plane_cyl_frac"] < ORGANIC_MAX_ANALYTIC_PLANE_CYL_FRAC,
        "not_revolved": sig["revolved_area_frac"] < ORGANIC_MAX_REVOLVED_FRAC,
        "low_antipodal_normals": sig["top3_antipodal_10deg_frac"] < ORGANIC_MAX_TOP3_ANTIPODAL_FRAC,
    }
    routed = all(checks.values())
    failed = [k for k, ok in checks.items() if not ok]
    reason = "organic_signals_matched" if routed else ("not_organic:" + ",".join(failed))
    return routed, {
        "mode": mode,
        "routed": routed,
        "reason": reason,
        "checks": checks,
        "signals": sig,
        "thresholds": thresholds,
    }


# ------------------------------------------------------------------ 6-patch cube-sphere B-spline math
def _clamped_knots(n: int, deg: int = 3) -> np.ndarray:
    return np.concatenate([np.zeros(deg), np.linspace(0.0, 1.0, n - deg + 1), np.ones(deg)])


def _bspline_basis_sparse(t: np.ndarray, n: int, deg: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Cox-de Boor clamped B-spline basis; returns (cols, vals) each of shape (len(t), deg+1)."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    knots = _clamped_knots(n, deg)
    span = np.clip(np.searchsorted(knots, t, side="right") - 1, deg, n - 1)
    k_len = len(t)
    basis = np.zeros((k_len, deg + 1), float)
    basis[:, 0] = 1.0
    left = np.zeros((k_len, deg + 1), float)
    right = np.zeros((k_len, deg + 1), float)
    for j in range(1, deg + 1):
        left[:, j] = t - knots[span + 1 - j]
        right[:, j] = knots[span + j] - t
        saved = np.zeros(k_len, float)
        for r in range(j):
            denom = right[:, r + 1] + left[:, j - r]
            temp = np.where(denom > 0.0, basis[:, r] / np.maximum(denom, 1e-30), 0.0)
            basis[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        basis[:, j] = saved
    cols = span[:, None] - deg + np.arange(deg + 1)[None, :]
    return cols, basis


def _cube_face_point(f: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Outward-oriented point on face f of cube [-1, 1]^3."""
    if f == 0:
        return np.stack([np.ones_like(a), a, b], axis=-1)
    if f == 1:
        return np.stack([-np.ones_like(a), -a, b], axis=-1)
    if f == 2:
        return np.stack([-a, np.ones_like(a), b], axis=-1)
    if f == 3:
        return np.stack([a, -np.ones_like(a), b], axis=-1)
    if f == 4:
        return np.stack([a, b, np.ones_like(a)], axis=-1)
    return np.stack([a, -b, -np.ones_like(a)], axis=-1)


def _build_global_index(n: int) -> tuple[np.ndarray, int]:
    """Deduplicate shared edge and corner control points across the 6 cube faces."""
    coords = np.linspace(-1.0, 1.0, n)
    aa, bb = np.meshgrid(coords, coords, indexing="ij")
    key_to_id: dict[tuple[float, float, float], int] = {}
    gidx = np.zeros((6, n, n), dtype=int)
    for f in range(6):
        pts = _cube_face_point(f, aa, bb)
        for i in range(n):
            for j in range(n):
                k = (round(float(pts[i, j, 0]), 6), round(float(pts[i, j, 1]), 6), round(float(pts[i, j, 2]), 6))
                if k not in key_to_id:
                    key_to_id[k] = len(key_to_id)
                gidx[f, i, j] = key_to_id[k]
    return gidx, len(key_to_id)


def _rdp_simplify(pts: list[tuple[float, float]], eps: float = 0.003) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    a = np.asarray(pts[0], float)
    b = np.asarray(pts[-1], float)
    ab = b - a
    ab_len = float(np.linalg.norm(ab))
    arr = np.asarray(pts, float)
    if ab_len < 1e-12:
        d = np.linalg.norm(arr - a, axis=1)
    else:
        d = np.abs((arr[:, 0] - a[0]) * ab[1] - (arr[:, 1] - a[1]) * ab[0]) / ab_len
    idx = int(np.argmax(d))
    if float(d[idx]) > eps:
        return _rdp_simplify(pts[:idx + 1], eps)[:-1] + _rdp_simplify(pts[idx:], eps)
    return [pts[0], pts[-1]]


def detect_through_bore(mesh) -> dict | None:
    """Detect an internal axisymmetric through-bore (genus-1 organic body) by slicing along
    world and PCA axes and finding nested near-circular inner loops aligned along a 3D line."""
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, int)
    if len(F) < 200 or not getattr(mesh, "is_watertight", False):
        return None
    center = np.asarray(mesh.center_mass, float)
    _, _, Vt = np.linalg.svd(V - center, full_matrices=False)
    cands = [np.eye(3)[0], np.eye(3)[1], np.eye(3)[2], Vt[0], Vt[1], Vt[2]]

    best = None
    for ax in cands:
        ax = ax / np.linalg.norm(ax)
        proj = V @ ax
        lo, hi = float(proj.min()), float(proj.max())
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(ax, ref)
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        rings = []
        for t in np.linspace(0.03, 0.97, 35):
            h = lo + t * (hi - lo)
            sec = mesh.section(plane_origin=ax * h, plane_normal=ax)
            if sec is None or len(sec.discrete) < 2:
                continue
            li = []
            for pts in sec.discrete:
                if len(pts) < 8:
                    continue
                pu = pts @ u
                pv = pts @ v
                li.append(((pu.max() - pu.min()) * (pv.max() - pv.min()), pu, pv))
            if len(li) < 2:
                continue
            li.sort(key=lambda x: -x[0])
            _, ou, ov = li[0]
            for _, pu, pv in li[1:]:
                if pu.min() > ou.min() and pu.max() < ou.max() and pv.min() > ov.min() and pv.max() < ov.max():
                    cu = 0.5 * (pu.min() + pu.max())
                    cv = 0.5 * (pv.min() + pv.max())
                    ru = 0.5 * (pu.max() - pu.min())
                    rv = 0.5 * (pv.max() - pv.min())
                    if min(ru, rv) > 0.5 and max(ru, rv) / min(ru, rv) < 1.35:
                        rings.append((float(h), float(cu), float(cv), float(0.5 * (ru + rv))))
        if len(rings) >= 5:
            cus = np.array([r[1] for r in rings])
            cvs = np.array([r[2] for r in rings])
            if cus.std() < 3.0 and cvs.std() < 3.0:
                if best is None or len(rings) > best[0]:
                    best = (len(rings), ax, u, v, rings)
    if best is None:
        return None

    _, ax, u, v, rings = best
    ring_c3 = np.array([r[1] * u + r[2] * v + r[0] * ax for r in rings])
    ax_pt = ring_c3.mean(axis=0)
    _, _, vt_ax = np.linalg.svd(ring_c3 - ax_pt, full_matrices=False)
    ax_fit = vt_ax[0]
    if ax_fit @ ax < 0:
        ax_fit = -ax_fit
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax_fit[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ax_fit, ref)
    u /= np.linalg.norm(u)
    v = np.cross(ax_fit, u)
    ax_origin = ax_pt - (ax_pt @ ax_fit) * ax_fit

    hs = ring_c3 @ ax_fit
    h_lo, h_hi = float(hs.min()) - 6.0, float(hs.max()) + 6.0
    n_fine = max(250, min(1200, int(round((h_hi - h_lo) / 0.1))))
    raw_prof: list[tuple[float, float]] = []
    for h in np.linspace(h_lo, h_hi, n_fine):
        sec = mesh.section(plane_origin=ax_origin + h * ax_fit, plane_normal=ax_fit)
        if sec is None or len(sec.discrete) < 2:
            continue
        best_r = None
        for pts in sec.discrete:
            if len(pts) < 8:
                continue
            dp = pts - (ax_origin + h * ax_fit)
            pu = dp @ u
            pv = dp @ v
            if np.hypot(0.5 * (pu.min() + pu.max()), 0.5 * (pv.min() + pv.max())) < 2.0:
                r_m = float(np.mean(np.hypot(pu, pv)))
                if best_r is None or r_m < best_r:
                    best_r = r_m
        if best_r is not None:
            raw_prof.append((float(h), best_r))
    if len(raw_prof) < 4:
        return None
    prof = _rdp_simplify(raw_prof, eps=0.003)

    fc = V[F].mean(axis=1)
    h_fc = (fc - ax_origin) @ ax_fit
    r_fc = np.linalg.norm((fc - ax_origin) - np.outer(h_fc, ax_fit), axis=1)
    ph = np.array([p[0] for p in prof])
    pr = np.array([p[1] for p in prof])
    r_env = np.interp(h_fc, ph, pr)
    is_bore_face = (h_fc >= ph[0] - 0.5) & (h_fc <= ph[-1] + 0.5) & (r_fc <= r_env + 1.5)
    return {
        "axis_dir": ax_fit,
        "axis_origin": ax_origin,
        "u": u,
        "v": v,
        "profile": prof,
        "is_bore_face": is_bore_face,
    }


def _build_revolved_bore_solid(bore: dict):
    from OCP.gp import gp_Pnt, gp_Ax1, gp_Dir
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol

    ax = bore["axis_dir"]
    ax_origin = bore["axis_origin"]
    u = bore["u"]
    prof = bore["profile"]
    h0, r0 = prof[0]
    h1, r1 = prof[-1]
    ext_pts = [(h0 - 8.0, 0.0), (h0 - 8.0, r0)] + list(prof) + [(h1 + 8.0, r1), (h1 + 8.0, 0.0)]
    poly = BRepBuilderAPI_MakePolygon()
    for h, r in ext_pts:
        p = ax_origin + h * ax + r * u
        poly.Add(gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    rev_ax = gp_Ax1(gp_Pnt(*map(float, ax_origin)), gp_Dir(*map(float, ax)))
    return BRepPrimAPI_MakeRevol(face, rev_ax, 2.0 * np.pi).Shape()


def _ray_sample_outer_shell(
    mesh, origin, Vt, half, grid_n: int,
    is_bore_face: np.ndarray | None = None,
    batch_size: int = 4000,
    max_rays: int = _RAY_DEFAULT_MAX_RAYS,
):
    """Cast up to max_rays (6*grid_n*grid_n) rays from origin and keep farthest outward hit per ray.

    Chunks ray queries adaptively by face count so trimesh's pure-Python ray_triangle backend
    stays within bounded memory even on dense meshes.
    """
    fn = np.asarray(mesh.face_normals, float)
    if max_rays and max_rays > 0 and 6 * grid_n * grid_n > int(max_rays):
        grid_n = max(4, int(np.floor(np.sqrt(int(max_rays) / 6.0))))
    n_faces = max(int(len(mesh.faces)), 1)
    eff_batch = max(
        _RAY_MIN_BATCH_SIZE,
        min(int(batch_size), _RAY_MAX_BATCH_SIZE, max(_RAY_MIN_BATCH_SIZE, _RAY_MAX_BATCH_WORK // n_faces)),
    )
    ug = np.linspace(0.0, 1.0, grid_n)
    uu, vv = np.meshgrid(ug, ug, indexing="ij")
    aa = np.tan(0.25 * np.pi * (2.0 * uu - 1.0))
    bb = np.tan(0.25 * np.pi * (2.0 * vv - 1.0))

    all_f, all_u, all_v, all_dirs = [], [], [], []
    for f in range(6):
        d_w = (_cube_face_point(f, aa, bb).reshape(-1, 3) * half[None, :]) @ Vt
        d_w /= np.maximum(np.linalg.norm(d_w, axis=1, keepdims=True), 1e-12)
        all_f.append(np.full(grid_n * grid_n, f, dtype=int))
        all_u.append(uu.ravel())
        all_v.append(vv.ravel())
        all_dirs.append(d_w)
    all_f = np.concatenate(all_f)
    all_u = np.concatenate(all_u)
    all_v = np.concatenate(all_v)
    all_dirs = np.vstack(all_dirs)

    best_pt = np.zeros((len(all_dirs), 3), float)
    best_dist = np.full(len(all_dirs), -1.0, float)
    for s0 in range(0, len(all_dirs), eff_batch):
        s1 = min(s0 + eff_batch, len(all_dirs))
        dirs_b = all_dirs[s0:s1]
        locs, idx_ray, idx_tri = mesh.ray.intersects_location(
            np.broadcast_to(origin, dirs_b.shape), dirs_b)
        if len(locs) == 0:
            del locs, idx_ray, idx_tri
            continue
        ok = np.sum(fn[idx_tri] * dirs_b[idx_ray], axis=1) > 0.05
        if is_bore_face is not None:
            ok &= ~is_bore_face[idx_tri]
        if not np.any(ok):
            del locs, idx_ray, idx_tri
            continue
        ir = idx_ray[ok] + s0
        lo = locs[ok]
        del locs, idx_ray, idx_tri
        ds = np.linalg.norm(lo - origin[None, :], axis=1)
        order = np.argsort(ds)
        ir = ir[order]
        lo = lo[order]
        ds = ds[order]
        # Update only where strictly farther
        for k_i in range(len(ir)):
            r_i = int(ir[k_i])
            if ds[k_i] > best_dist[r_i]:
                best_dist[r_i] = ds[k_i]
                best_pt[r_i] = lo[k_i]

    has_pt = best_dist >= 0.0
    valid = np.nonzero(has_pt)[0]
    return best_pt[valid], all_f[valid], all_u[valid], all_v[valid], float(has_pt.mean())


def _fit_cube_sphere_bspline(X, f_v, u_v, v_v, n_ctrl: int, lam: float = 3e-5):
    """Solve coupled 6-patch bicubic B-spline least-squares with low-RAM Jacobi-CG."""
    gidx, n_global = _build_global_index(n_ctrl)
    rows_l, cols_l, vals_l = [], [], []
    for f in range(6):
        mask = f_v == f
        idx_s = np.nonzero(mask)[0]
        if len(idx_s) == 0:
            continue
        cu, bu = _bspline_basis_sparse(u_v[mask], n_ctrl, 3)
        cv, bv = _bspline_basis_sparse(v_v[mask], n_ctrl, 3)
        k_len = len(idx_s)
        rows_l.append(np.repeat(idx_s, 16))
        cols_l.append(gidx[f, cu[:, :, None], cv[:, None, :]].reshape(k_len * 16))
        vals_l.append((bu[:, :, None] * bv[:, None, :]).reshape(k_len * 16))
    B = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(len(X), n_global),
    ).tocsr()

    # Discrete 2nd-difference smoothness regularizer within each face
    r_reg, c_reg, v_reg = [], [], []
    rc = 0
    for f in range(6):
        for i in range(1, n_ctrl - 1):
            for j in range(n_ctrl):
                r_reg.extend([rc, rc, rc])
                c_reg.extend([gidx[f, i - 1, j], gidx[f, i, j], gidx[f, i + 1, j]])
                v_reg.extend([1.0, -2.0, 1.0])
                rc += 1
        for i in range(n_ctrl):
            for j in range(1, n_ctrl - 1):
                r_reg.extend([rc, rc, rc])
                c_reg.extend([gidx[f, i, j - 1], gidx[f, i, j], gidx[f, i, j + 1]])
                v_reg.extend([1.0, -2.0, 1.0])
                rc += 1
    R = sp.coo_matrix((v_reg, (r_reg, c_reg)), shape=(rc, n_global)).tocsr()

    A = ((B.T @ B) + lam * (R.T @ R)).tocsr()
    rhs = B.T @ X
    m_diag = sp.diags(1.0 / np.maximum(A.diagonal(), 1e-12))
    ctrl = np.zeros((n_global, 3), float)
    for k in range(3):
        ctrl[:, k], info = spla.cg(A, rhs[:, k], M=m_diag, rtol=1e-7, maxiter=2500)
        if info != 0:
            ctrl[:, k] = spla.spsolve(A.tocsc(), rhs[:, k])
    res = np.linalg.norm(B @ ctrl - X, axis=1)
    ray_rms = float(np.sqrt(np.mean(res ** 2)))
    ray_p95 = float(np.percentile(res, 95))
    return ctrl, gidx, ray_rms, ray_p95


def _build_occ_cube_sphere_solid(ctrl: np.ndarray, gidx: np.ndarray, n_ctrl: int):
    from OCP.gp import gp_Pnt
    from OCP.collections import (
        Array2_gp_Pnt as TColgp_Array2OfPnt,
        Array1_double as TColStd_Array1OfReal,
        Array1_int as TColStd_Array1OfInteger,
    )
    from OCP.Geom import Geom_BSplineSurface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopoDS import TopoDS
    from .occ_util import volume as occ_vol

    knots_full = _clamped_knots(n_ctrl, 3)
    uk, mults = np.unique(knots_full, return_counts=True)
    k_arr = TColStd_Array1OfReal(1, len(uk))
    m_arr = TColStd_Array1OfInteger(1, len(uk))
    for k_i, (kv, mv) in enumerate(zip(uk, mults), 1):
        k_arr.SetValue(k_i, float(kv))
        m_arr.SetValue(k_i, int(mv))

    sew = BRepBuilderAPI_Sewing(1e-3)
    for f in range(6):
        poles = TColgp_Array2OfPnt(1, n_ctrl, 1, n_ctrl)
        for i in range(n_ctrl):
            for j in range(n_ctrl):
                p = ctrl[gidx[f, i, j]]
                poles.SetValue(i + 1, j + 1, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
        surf = Geom_BSplineSurface(poles, k_arr, k_arr, m_arr, m_arr, 3, 3)
        sew.Add(BRepBuilderAPI_MakeFace(surf, 1e-6).Face())
    sew.Perform()
    sewed = sew.SewedShape()
    shell_cast = getattr(TopoDS, "Shell_s", None) or TopoDS.Shell
    sol = BRepBuilderAPI_MakeSolid(shell_cast(sewed)).Solid()
    sf = ShapeFix_Solid(sol)
    sf.Perform()
    sol = sf.Solid()
    if occ_vol(sol) < 0:
        sol.Reverse()
    return sol, int(sew.NbFreeEdges())


@dataclass
class OrganicBuildResult:
    ok: bool
    shape: object = None
    method: str = "organic_bspline_skin"
    reason: str | None = None
    info: dict = field(default_factory=dict)


def build_organic_skin(mesh, target_ray_rms: float = 0.025,
                       coarse_n: int = 40, coarse_grid: int = 60,
                       fine_n: int = 112, fine_grid: int = 160,
                       lam: float = 3e-5) -> OrganicBuildResult:
    """Build ONE valid closed B-rep solid for an organic/freeform mesh using a 6-patch
    cube-sphere bicubic B-spline skin (plus coaxial through-bore Boolean cut when detected)."""
    t0 = time.time()
    if not getattr(mesh, "is_watertight", False):
        return OrganicBuildResult(ok=False, reason="organic skin requires a watertight closed mesh")

    V = np.asarray(mesh.vertices, float)
    origin = np.asarray(mesh.center_mass, float)
    try:
        if not bool(mesh.contains([origin])[0]):
            origin = 0.5 * (V.max(axis=0) + V.min(axis=0))
    except Exception:  # noqa: BLE001
        pass

    _, _, Vt = np.linalg.svd(V - origin, full_matrices=False)
    if np.linalg.det(Vt) < 0:
        Vt[2] *= -1
    P = (V - origin) @ Vt.T
    half = np.maximum(0.5 * (P.max(axis=0) - P.min(axis=0)), 1e-6)

    bore = detect_through_bore(mesh)
    is_bore_face = bore["is_bore_face"] if bore is not None else None

    # Pass 1: fast coarse fit (sufficient for smooth genus-0 organic shapes like ellipsoids)
    X, f_v, u_v, v_v, hit_frac = _ray_sample_outer_shell(mesh, origin, Vt, half, coarse_grid, is_bore_face)
    if hit_frac < 0.85:
        return OrganicBuildResult(ok=False, reason=f"outer ray coverage too low ({100 * hit_frac:.1f}%)")

    n_used, grid_used = coarse_n, coarse_grid
    ctrl, gidx, ray_rms, ray_p95 = _fit_cube_sphere_bspline(X, f_v, u_v, v_v, coarse_n, lam=lam)

    # Pass 2: refine if coarse ray residual exceeds target (e.g. shoe last with sharp sole/ankle rims)
    if ray_rms > target_ray_rms and fine_n > coarse_n:
        X, f_v, u_v, v_v, hit_frac = _ray_sample_outer_shell(mesh, origin, Vt, half, fine_grid, is_bore_face)
        ctrl, gidx, ray_rms, ray_p95 = _fit_cube_sphere_bspline(X, f_v, u_v, v_v, fine_n, lam=lam)
        n_used, grid_used = fine_n, fine_grid

    outer_sol, free_edges = _build_occ_cube_sphere_solid(ctrl, gidx, n_used)
    final_sol = outer_sol
    bore_cut_ok = False
    if bore is not None:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        bore_sol = _build_revolved_bore_solid(bore)
        cut_op = BRepAlgoAPI_Cut(outer_sol, bore_sol)
        cut_op.Build()
        if not cut_op.IsDone():
            return OrganicBuildResult(ok=False, reason="through-bore Boolean cut failed")
        final_sol = cut_op.Shape()
        bore_cut_ok = True

    from .solid_check import assess_shape
    from .occ_util import count as occ_count, volume as occ_vol
    from OCP.TopAbs import TopAbs_FACE

    rec = assess_shape(final_sol)
    n_faces = int(occ_count(final_sol, TopAbs_FACE))
    vol = float(occ_vol(final_sol))
    info = {
        "n_ctrl": n_used,
        "grid_n": grid_used,
        "lam": lam,
        "ray_hit_frac": round(hit_frac, 4),
        "ray_rms_mm": round(ray_rms, 5),
        "ray_p95_mm": round(ray_p95, 5),
        "outer_free_edges": free_edges,
        "through_bore_detected": bore is not None,
        "through_bore_cut": bore_cut_ok,
        "through_bore_profile_pts": len(bore["profile"]) if bore is not None else 0,
        "n_faces": n_faces,
        "n_solids": rec["n_solids"],
        "closed": rec["closed"],
        "valid_solid": rec["valid_solid"],
        "brepcheck_valid": rec["brepcheck_valid"],
        "volume": vol,
        "seconds": round(time.time() - t0, 2),
    }
    if not rec["valid_solid"] or rec["n_solids"] != 1:
        return OrganicBuildResult(
            ok=False, shape=final_sol, info=info,
            reason=f"invalid organic solid (valid_solid={rec['valid_solid']}, n_solids={rec['n_solids']})",
        )
    return OrganicBuildResult(ok=True, shape=final_sol, info=info)
