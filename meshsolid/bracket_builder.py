"""Stage 3A PR 3: deterministic datum-snapped bracket builder with deferred fillet quarantine.

Four separated, unit-testable stages:
  1. cluster_datum_planes + snap_normals_and_axes
     Clusters near-coplanar triangle faces into exact datum planes (area-weighted with
     MAD/IQR offset outlier rejection) and snaps near-parallel / near-orthogonal normals
     and coaxial cylinder centers onto an exact orthonormal datum frame.
  2. extract_cylinders_with_outlier_rejection
     Segments non-planar curved face clusters, rejects cones/chamfers via normal-covariance
     cylindricality checks, fits cylinder axis/center/radius with robust IQR/MAD outlier
     rejection, classifies internal holes/saddles vs external bosses/fillet arcs, and snaps
     all axes and coaxial centers.
  3. build_bracket_solid (BUILD_ORDER = base_extrusion -> ribs_gussets -> holes_counterbores -> fillets)
     Reconstructs a verified closed TopAbs_SOLID (BRepCheck_Analyzer valid, free_edges == 0)
     in strict deterministic feature order, verifying solid validity after every feature step.
  4. Deferred fillet/saddle failure fallback -> hybrid_export quarantine (silent_drops == 0)
     Applies fillets last; on OCC fillet/saddle failure, retains the valid closed base solid
     and routes only the failed fillet zone into meshsolid.hybrid_export.hybrid_export so
     input_faces == exported_faces + quarantined_faces and silent_drops == 0.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import occ_util as U
from .failure_taxonomy import classify_failure_taxonomy
from .hybrid_export import _count_free_edges, _make_compound, hybrid_export
from .solid_check import assess_shape

BUILD_ORDER: tuple[str, ...] = (
    "base_extrusion",
    "ribs_gussets",
    "holes_counterbores",
    "fillets",
)


@dataclass
class DatumPlane:
    index: int
    normal: tuple[float, float, float]
    offset: float
    origin: tuple[float, float, float]
    area: float
    face_indices: list[int] = field(default_factory=list)
    bbox_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    outlier_count: int = 0
    snapped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "normal": [round(float(x), 8) for x in self.normal],
            "offset": round(float(self.offset), 6),
            "origin": [round(float(x), 6) for x in self.origin],
            "area": round(float(self.area), 4),
            "face_count": len(self.face_indices),
            "bbox_min": [round(float(x), 6) for x in self.bbox_min],
            "bbox_max": [round(float(x), 6) for x in self.bbox_max],
            "outlier_count": int(self.outlier_count),
            "snapped": bool(self.snapped),
        }


@dataclass
class CylinderFeature:
    index: int
    kind: str  # "hole" | "boss"
    axis: tuple[float, float, float]
    center: tuple[float, float, float]
    radius: float
    z_min: float
    z_max: float
    angular_span_deg: float
    face_indices: list[int] = field(default_factory=list)
    inlier_count: int = 0
    outlier_count: int = 0
    rms_radial_error: float = 0.0
    is_fillet_arc: bool = False
    coaxial_group: int = -1
    snapped: bool = False

    @property
    def length(self) -> float:
        return float(max(0.0, self.z_max - self.z_min))

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "kind": str(self.kind),
            "axis": [round(float(x), 8) for x in self.axis],
            "center": [round(float(x), 6) for x in self.center],
            "radius": round(float(self.radius), 6),
            "z_min": round(float(self.z_min), 6),
            "z_max": round(float(self.z_max), 6),
            "length": round(self.length, 6),
            "angular_span_deg": round(float(self.angular_span_deg), 2),
            "face_count": len(self.face_indices),
            "inlier_count": int(self.inlier_count),
            "outlier_count": int(self.outlier_count),
            "rms_radial_error": round(float(self.rms_radial_error), 6),
            "is_fillet_arc": bool(self.is_fillet_arc),
            "coaxial_group": int(self.coaxial_group),
            "snapped": bool(self.snapped),
        }


@dataclass
class BracketBuildResult:
    shape: Any
    valid_solid: bool
    solid_assessment: dict[str, Any]
    free_edges: int
    volume: float
    feature_order: list[str]
    datum_frame: list[list[float]]
    datum_planes: list[DatumPlane]
    cylinders: list[CylinderFeature]
    fillet_fallback_triggered: bool
    fillet_notes: list[str]
    hybrid_export: dict[str, Any]
    stage3a_taxonomy: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_solid": bool(self.valid_solid),
            "solid_assessment": dict(self.solid_assessment),
            "free_edges": int(self.free_edges),
            "volume": round(float(self.volume), 4),
            "feature_order": list(self.feature_order),
            "datum_frame": [[round(float(x), 8) for x in row] for row in self.datum_frame],
            "datum_planes": [p.to_dict() for p in self.datum_planes],
            "cylinders": [c.to_dict() for c in self.cylinders],
            "fillet_fallback_triggered": bool(self.fillet_fallback_triggered),
            "fillet_notes": list(self.fillet_notes),
            "hybrid_export": dict(self.hybrid_export),
            "stage3a_taxonomy": dict(self.stage3a_taxonomy),
        }


def _clean_zero(v: np.ndarray) -> np.ndarray:
    out = np.asarray(v, dtype=float).copy()
    out[np.abs(out) < 1e-12] = 0.0
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return _clean_zero(v / n)


def _canonical_axis(v: np.ndarray) -> np.ndarray:
    u = _unit(v)
    for comp in u:
        if abs(comp) > 1e-9:
            return u if comp > 0 else -u
    return u


def _mesh_face_geometry(mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        empty3 = np.zeros((0, 3), dtype=float)
        return verts, faces, empty3, empty3, np.zeros((0,), dtype=float)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 1e-15, norms, 1.0)
    normals = cross / safe[:, None]
    centroids = tris.mean(axis=1)
    return verts, faces, normals, centroids, areas


def _robust_inlier_mask(values: np.ndarray, *, iqr_k: float = 1.5, hard_tol: float | None = None) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if len(vals) < 4:
        if hard_tol is not None and len(vals) > 0:
            med = float(np.median(vals))
            return np.abs(vals - med) <= hard_tol
        return np.ones(len(vals), dtype=bool)
    q1, med, q3 = np.percentile(vals, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    mad = float(np.median(np.abs(vals - med)))
    tol = max(iqr_k * iqr, 2.5 * 1.4826 * mad, 1e-5)
    if hard_tol is not None:
        tol = min(tol, hard_tol)
    return np.abs(vals - med) <= tol


def cluster_datum_planes(
    mesh,
    *,
    angle_tol_deg: float = 2.0,
    offset_tol_mm: float = 0.25,
    min_area_mm2: float = 1.0,
) -> list[DatumPlane]:
    """Cluster near-coplanar triangle faces into exact datum planes with outlier rejection."""
    verts, faces, normals, centroids, areas = _mesh_face_geometry(mesh)
    n_faces = len(faces)
    if n_faces == 0:
        return []

    cos_tol = math.cos(math.radians(float(angle_tol_deg)))
    valid_mask = areas > 1e-12
    order = np.argsort(-areas)
    assigned = np.zeros(n_faces, dtype=bool)
    normal_groups: list[list[int]] = []

    for seed in order:
        s = int(seed)
        if assigned[s] or not valid_mask[s]:
            continue
        seed_n = normals[s]
        dots = normals @ seed_n
        members = np.where((~assigned) & valid_mask & (dots >= cos_tol))[0]
        if len(members) == 0:
            continue
        assigned[members] = True
        normal_groups.append([int(i) for i in members])

    # Precompute edge -> adjacent faces map so curved cylinder facet strips
    # (whose long boundary edges meet smooth neighbours at 2 deg < theta <= 25 deg)
    # are not misclassified as tiny datum planes.
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi in range(n_faces):
        if not valid_mask[fi]:
            continue
        f = faces[fi]
        for a, b in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))):
            key = (a, b) if a < b else (b, a)
            edge_faces.setdefault(key, []).append(fi)

    cos_smooth_hi = math.cos(math.radians(25.0))

    def _is_curved_strip(face_idx_arr: np.ndarray) -> bool:
        fset = set(int(i) for i in face_idx_arr)
        total_b_len = 0.0
        smooth_b_len = 0.0
        for fi in fset:
            f = faces[fi]
            ni = normals[fi]
            for a, b in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))):
                key = (a, b) if a < b else (b, a)
                nbrs = edge_faces.get(key)
                if not nbrs or len(nbrs) < 2:
                    continue
                for nb in nbrs:
                    if nb in fset:
                        continue
                    elen = float(np.linalg.norm(verts[b] - verts[a]))
                    total_b_len += elen
                    dot = float(ni @ normals[nb])
                    if cos_smooth_hi <= dot < cos_tol:
                        smooth_b_len += elen
        if total_b_len <= 1e-9:
            return False
        return (smooth_b_len / total_b_len) >= 0.45

    planes: list[DatumPlane] = []
    for grp in normal_groups:
        idx = np.asarray(grp, dtype=np.int64)
        w = areas[idx]
        n_avg = _unit((normals[idx] * w[:, None]).sum(axis=0))
        offsets = centroids[idx] @ n_avg
        sort_o = np.argsort(offsets)
        sorted_idx = idx[sort_o]
        sorted_off = offsets[sort_o]

        # Split into coplanar offset sub-clusters
        sub_clusters: list[list[int]] = []
        cur: list[int] = [int(sorted_idx[0])]
        cur_ref = float(sorted_off[0])
        cur_w = float(areas[sorted_idx[0]])
        for k in range(1, len(sorted_idx)):
            fi = int(sorted_idx[k])
            off = float(sorted_off[k])
            if abs(off - cur_ref) <= offset_tol_mm:
                cur.append(fi)
                fi_w = float(areas[fi])
                cur_ref = (cur_ref * cur_w + off * fi_w) / (cur_w + fi_w)
                cur_w += fi_w
            else:
                sub_clusters.append(cur)
                cur = [fi]
                cur_ref = off
                cur_w = float(areas[fi])
        sub_clusters.append(cur)

        for sub in sub_clusters:
            sub_idx = np.asarray(sub, dtype=np.int64)
            sub_w = areas[sub_idx]
            if float(sub_w.sum()) < min_area_mm2:
                continue
            n_init = _unit((normals[sub_idx] * sub_w[:, None]).sum(axis=0))
            sub_off = centroids[sub_idx] @ n_init
            inlier_mask = _robust_inlier_mask(sub_off, iqr_k=1.5, hard_tol=offset_tol_mm)
            if int(inlier_mask.sum()) == 0:
                inlier_mask = np.ones(len(sub_idx), dtype=bool)
            in_idx = sub_idx[inlier_mask]
            in_w = areas[in_idx]
            total_area = float(in_w.sum())
            if total_area < min_area_mm2:
                continue
            if _is_curved_strip(in_idx):
                continue
            n_fit = _unit((normals[in_idx] * in_w[:, None]).sum(axis=0))
            origin = (centroids[in_idx] * in_w[:, None]).sum(axis=0) / total_area
            offset = float(origin @ n_fit)
            v_pts = verts[faces[in_idx]].reshape(-1, 3)
            bmin = tuple(float(x) for x in v_pts.min(axis=0))
            bmax = tuple(float(x) for x in v_pts.max(axis=0))
            planes.append(DatumPlane(
                index=0,
                normal=(float(n_fit[0]), float(n_fit[1]), float(n_fit[2])),
                offset=offset,
                origin=(float(origin[0]), float(origin[1]), float(origin[2])),
                area=total_area,
                face_indices=sorted(int(i) for i in in_idx),
                bbox_min=bmin,
                bbox_max=bmax,
                outlier_count=int(len(sub_idx) - len(in_idx)),
                snapped=False,
            ))

    planes.sort(key=lambda p: (-round(p.area, 6), round(p.offset, 4), p.normal))
    for i, p in enumerate(planes):
        p.index = i
    return planes


def _build_orthonormal_frame(
    planes: list[DatumPlane],
    *,
    parallel_tol_deg: float = 2.0,
    ortho_tol_deg: float = 2.0,
) -> np.ndarray:
    """Build an exact right-handed orthonormal 3x3 frame (rows e0, e1, e2) from dominant planes."""
    cos_par = math.cos(math.radians(float(parallel_tol_deg)))
    sin_orth = math.sin(math.radians(max(float(ortho_tol_deg), 5.0)))
    world = np.eye(3, dtype=float)

    if not planes:
        return world.copy()

    # e0: normal of largest-area datum plane
    e0 = _canonical_axis(np.asarray(planes[0].normal, dtype=float))

    # e1: largest-area plane approximately orthogonal to e0
    e1 = None
    for p in planes[1:]:
        n = np.asarray(p.normal, dtype=float)
        if abs(float(n @ e0)) <= sin_orth:
            cand = n - float(n @ e0) * e0
            if np.linalg.norm(cand) > 0.5:
                e1 = _canonical_axis(cand)
                break
    if e1 is None:
        for w in world:
            cand = w - float(w @ e0) * e0
            if np.linalg.norm(cand) > 0.5:
                e1 = _canonical_axis(cand)
                break
    e2 = _unit(np.cross(e0, e1))
    frame = np.vstack([e0, e1, e2])

    # If the frame is within parallel_tol_deg of canonical world axes, snap frame to exact world axes
    snapped_rows: list[np.ndarray] = []
    used_world: set[int] = set()
    all_world_aligned = True
    for row in frame:
        dots = np.abs(world @ row)
        best_k = int(np.argmax(dots))
        if dots[best_k] >= cos_par and best_k not in used_world:
            used_world.add(best_k)
            sign = 1.0 if float(world[best_k] @ row) >= 0.0 else -1.0
            snapped_rows.append(sign * world[best_k])
        else:
            all_world_aligned = False
            break
    if all_world_aligned and len(snapped_rows) == 3:
        r0, r1 = _canonical_axis(snapped_rows[0]), _canonical_axis(snapped_rows[1])
        r2 = _unit(np.cross(r0, r1))
        return np.vstack([r0, r1, r2])

    # Guarantee right-handed orthonormal frame
    e2 = _unit(np.cross(e0, e1))
    return np.vstack([e0, e1, e2])


def _snap_vector_to_frame(
    vec: np.ndarray,
    frame: np.ndarray,
    *,
    cos_par: float,
    sin_orth: float,
    canonicalize: bool = False,
) -> tuple[np.ndarray, bool]:
    u = _unit(vec)
    dots = frame @ u
    abs_dots = np.abs(dots)
    best_k = int(np.argmax(abs_dots))
    if abs_dots[best_k] >= cos_par:
        snapped = (1.0 if dots[best_k] >= 0.0 else -1.0) * frame[best_k]
        if canonicalize:
            snapped = _canonical_axis(snapped)
        return snapped, True

    # Project out tiny components nearly orthogonal to any datum axis
    proj = u.copy()
    changed = False
    for k in range(3):
        if abs_dots[k] <= sin_orth and abs_dots[k] > 0.0:
            proj = proj - float(proj @ frame[k]) * frame[k]
            changed = True
    if changed and np.linalg.norm(proj) > 1e-9:
        proj = _unit(proj)
        if canonicalize:
            proj = _canonical_axis(proj)
        return proj, True
    return (_canonical_axis(u) if canonicalize else u), False


def snap_normals_and_axes(
    planes: list[DatumPlane],
    cylinders: list[CylinderFeature],
    *,
    parallel_tol_deg: float = 2.0,
    ortho_tol_deg: float = 2.0,
    coaxial_tol_mm: float = 0.25,
) -> tuple[list[DatumPlane], list[CylinderFeature], np.ndarray]:
    """Snap near-parallel/orthogonal plane normals and coaxial cylinder axes & centers."""
    cos_par = math.cos(math.radians(float(parallel_tol_deg)))
    sin_orth = math.sin(math.radians(float(ortho_tol_deg)))
    frame = _build_orthonormal_frame(
        planes,
        parallel_tol_deg=parallel_tol_deg,
        ortho_tol_deg=ortho_tol_deg,
    )

    snapped_planes: list[DatumPlane] = []
    for p in planes:
        n_new, did_snap = _snap_vector_to_frame(
            np.asarray(p.normal, dtype=float),
            frame,
            cos_par=cos_par,
            sin_orth=sin_orth,
            canonicalize=False,
        )
        orig = np.asarray(p.origin, dtype=float)
        off_new = float(orig @ n_new)
        snapped_planes.append(DatumPlane(
            index=p.index,
            normal=(float(n_new[0]), float(n_new[1]), float(n_new[2])),
            offset=off_new,
            origin=p.origin,
            area=p.area,
            face_indices=list(p.face_indices),
            bbox_min=p.bbox_min,
            bbox_max=p.bbox_max,
            outlier_count=p.outlier_count,
            snapped=bool(p.snapped or did_snap),
        ))

    snapped_cyls: list[CylinderFeature] = []
    for c in cylinders:
        a_new, did_snap = _snap_vector_to_frame(
            np.asarray(c.axis, dtype=float),
            frame,
            cos_par=cos_par,
            sin_orth=sin_orth,
            canonicalize=True,
        )
        snapped_cyls.append(CylinderFeature(
            index=c.index,
            kind=c.kind,
            axis=(float(a_new[0]), float(a_new[1]), float(a_new[2])),
            center=c.center,
            radius=c.radius,
            z_min=c.z_min,
            z_max=c.z_max,
            angular_span_deg=c.angular_span_deg,
            face_indices=list(c.face_indices),
            inlier_count=c.inlier_count,
            outlier_count=c.outlier_count,
            rms_radial_error=c.rms_radial_error,
            is_fillet_arc=c.is_fillet_arc,
            coaxial_group=-1,
            snapped=bool(c.snapped or did_snap),
        ))

    # Coaxial center snapping via union-find on parallel-axis cylinders
    nc = len(snapped_cyls)
    parent = list(range(nc))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(nc):
        ai = np.asarray(snapped_cyls[i].axis, dtype=float)
        ci = np.asarray(snapped_cyls[i].center, dtype=float)
        for j in range(i + 1, nc):
            aj = np.asarray(snapped_cyls[j].axis, dtype=float)
            if abs(float(ai @ aj)) < cos_par:
                continue
            cj = np.asarray(snapped_cyls[j].center, dtype=float)
            diff = cj - ci
            trans = diff - float(diff @ ai) * ai
            if float(np.linalg.norm(trans)) <= coaxial_tol_mm:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(nc):
        groups.setdefault(_find(i), []).append(i)

    for gid, members in enumerate(sorted(groups.values(), key=lambda g: g[0])):
        if len(members) == 1:
            snapped_cyls[members[0]].coaxial_group = gid
            continue
        ref_axis = _canonical_axis(np.asarray(snapped_cyls[members[0]].axis, dtype=float))
        weights = np.array([max(1, snapped_cyls[m].inlier_count or len(snapped_cyls[m].face_indices)) for m in members], dtype=float)
        trans_centers = []
        for m in members:
            cm = np.asarray(snapped_cyls[m].center, dtype=float)
            trans_centers.append(cm - float(cm @ ref_axis) * ref_axis)
        shared_trans = (np.vstack(trans_centers) * weights[:, None]).sum(axis=0) / float(weights.sum())
        for m in members:
            cm = np.asarray(snapped_cyls[m].center, dtype=float)
            axial = float(cm @ ref_axis) * ref_axis
            new_c = shared_trans + axial
            snapped_cyls[m].axis = (float(ref_axis[0]), float(ref_axis[1]), float(ref_axis[2]))
            snapped_cyls[m].center = (float(new_c[0]), float(new_c[1]), float(new_c[2]))
            snapped_cyls[m].coaxial_group = gid
            snapped_cyls[m].snapped = True

    return snapped_planes, snapped_cyls, frame


def _kasa_circle_fit(pts_2d: np.ndarray) -> tuple[float, float, float] | None:
    if len(pts_2d) < 3:
        return None
    x = pts_2d[:, 0]
    y = pts_2d[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(pts_2d), dtype=float)])
    b = x * x + y * y
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    cx, cy, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = cx * cx + cy * cy + c0
    if r2 <= 1e-12:
        return None
    return cx, cy, math.sqrt(r2)


def _basis_perp(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = _unit(ref - float(ref @ a) * a)
    v = _unit(np.cross(a, u))
    return u, v


def _connected_curved_components(
    faces: np.ndarray,
    normals: np.ndarray,
    candidate_indices: np.ndarray,
    *,
    crease_angle_deg: float = 25.0,
) -> list[list[int]]:
    if len(candidate_indices) == 0:
        return []
    cos_crease = math.cos(math.radians(float(crease_angle_deg)))
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi in candidate_indices:
        f = faces[int(fi)]
        for a, b in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))):
            key = (a, b) if a < b else (b, a)
            edge_to_faces.setdefault(key, []).append(int(fi))

    adj: dict[int, list[int]] = {int(fi): [] for fi in candidate_indices}
    for flist in edge_to_faces.values():
        if len(flist) < 2:
            continue
        for i in range(len(flist)):
            fi = flist[i]
            ni = normals[fi]
            for j in range(i + 1, len(flist)):
                fj = flist[j]
                if float(ni @ normals[fj]) >= cos_crease:
                    adj[fi].append(fj)
                    adj[fj].append(fi)

    visited: set[int] = set()
    comps: list[list[int]] = []
    for fi in candidate_indices:
        start = int(fi)
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comps.append(sorted(comp))
    return comps


def extract_cylinders_with_outlier_rejection(
    mesh,
    datum_planes: list[DatumPlane],
    *,
    min_faces: int = 12,
    radius_iqr_k: float = 1.5,
    parallel_tol_deg: float = 2.0,
    ortho_tol_deg: float = 2.0,
    coaxial_tol_mm: float = 0.25,
) -> list[CylinderFeature]:
    """Extract cylindrical holes/bosses/fillet arcs from non-planar faces with IQR/MAD rejection."""
    verts, faces, normals, centroids, areas = _mesh_face_geometry(mesh)
    n_faces = len(faces)
    if n_faces == 0:
        return []

    planar_mask = np.zeros(n_faces, dtype=bool)
    for p in datum_planes:
        for fi in p.face_indices:
            if 0 <= fi < n_faces:
                planar_mask[fi] = True

    curved_idx = np.where((~planar_mask) & (areas > 1e-12))[0]
    comps = _connected_curved_components(faces, normals, curved_idx, crease_angle_deg=25.0)

    raw_cyls: list[CylinderFeature] = []
    for comp in comps:
        if len(comp) < min_faces:
            continue
        c_idx = np.asarray(comp, dtype=np.int64)
        w = areas[c_idx]
        n_c = normals[c_idx]
        # Area-weighted normal covariance: cylinder axis has smallest eigenvalue (~0)
        M = (n_c * w[:, None]).T @ n_c
        evals, evecs = np.linalg.eigh(M)
        denom = float(evals[1] + evals[2])
        if denom <= 1e-12:
            continue
        if float(evals[0]) / denom > 0.06:
            # Rejects cones/chamfers (45 deg cone has ratio ~0.5) and spheres (~0.5)
            continue
        if float(evals[1]) / max(float(evals[2]), 1e-12) < 0.015:
            # Rejects near-flat slivers
            continue

        axis = _canonical_axis(evecs[:, 0])
        u, v = _basis_perp(axis)

        v_ids = np.unique(faces[c_idx].ravel())
        pts = verts[v_ids]
        pts_2d = np.column_stack([pts @ u, pts @ v])

        fit0 = _kasa_circle_fit(pts_2d)
        if fit0 is None:
            continue
        cx0, cy0, r0 = fit0
        dists0 = np.hypot(pts_2d[:, 0] - cx0, pts_2d[:, 1] - cy0)
        inlier_mask = _robust_inlier_mask(dists0, iqr_k=radius_iqr_k, hard_tol=max(0.08 * r0, 0.25))
        if int(inlier_mask.sum()) < 6:
            continue

        pts_in = pts_2d[inlier_mask]
        fit1 = _kasa_circle_fit(pts_in)
        if fit1 is None:
            continue
        cx, cy, r = fit1
        if r <= 0.1 or not math.isfinite(r):
            continue

        dists1 = np.hypot(pts_in[:, 0] - cx, pts_in[:, 1] - cy)
        rms_err = float(np.sqrt(np.mean((dists1 - r) ** 2)))
        if rms_err / r > 0.08:
            continue

        # Angular span of inlier vertices around fitted center
        angles = np.sort(np.arctan2(pts_in[:, 1] - cy, pts_in[:, 0] - cx))
        diffs = np.diff(angles)
        wrap_gap = float((angles[0] + 2.0 * math.pi) - angles[-1])
        max_gap = max(float(diffs.max()) if len(diffs) else 2.0 * math.pi, wrap_gap)
        span_deg = float(math.degrees(max(0.0, 2.0 * math.pi - max_gap)))
        if span_deg < 40.0:
            continue

        # Axial extent from inlier vertices
        z_vals = pts[inlier_mask] @ axis
        z_min = float(z_vals.min())
        z_max = float(z_vals.max())
        z_mid = 0.5 * (z_min + z_max)
        center_3d = cx * u + cy * v + z_mid * axis

        # Concave ("hole") vs convex ("boss") from outward mesh normals
        fc_2d = np.column_stack([centroids[c_idx] @ u, centroids[c_idx] @ v])
        fn_2d = np.column_stack([n_c @ u, n_c @ v])
        radial_2d = fc_2d - np.array([cx, cy], dtype=float)
        rad_dot = float((np.sum(radial_2d * fn_2d, axis=1) * w).sum() / max(float(w.sum()), 1e-12))
        kind = "hole" if rad_dot < 0.0 else "boss"
        is_fillet_arc = bool(kind == "boss" and span_deg < 135.0 and r <= 10.0)

        raw_cyls.append(CylinderFeature(
            index=0,
            kind=kind,
            axis=(float(axis[0]), float(axis[1]), float(axis[2])),
            center=(float(center_3d[0]), float(center_3d[1]), float(center_3d[2])),
            radius=float(r),
            z_min=z_min,
            z_max=z_max,
            angular_span_deg=span_deg,
            face_indices=comp,
            inlier_count=int(inlier_mask.sum()),
            outlier_count=int(len(pts_2d) - int(inlier_mask.sum())),
            rms_radial_error=rms_err,
            is_fillet_arc=is_fillet_arc,
            coaxial_group=-1,
            snapped=False,
        ))

    _, snapped_cyls, _ = snap_normals_and_axes(
        datum_planes,
        raw_cyls,
        parallel_tol_deg=parallel_tol_deg,
        ortho_tol_deg=ortho_tol_deg,
        coaxial_tol_mm=coaxial_tol_mm,
    )
    snapped_cyls.sort(key=lambda c: (c.kind, -round(c.radius, 4), tuple(round(x, 3) for x in c.center)))
    for i, c in enumerate(snapped_cyls):
        c.index = i
    return snapped_cyls


# ---------------------------------------------------------------------------
# OCC deterministic feature-ordered solid builder
# ---------------------------------------------------------------------------

def _occ_box(x0: float, y0: float, z0: float, dx: float, dy: float, dz: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(float(x0), float(y0), float(z0)), float(dx), float(dy), float(dz)).Shape()


def _occ_cyl(origin: tuple[float, float, float], axis: tuple[float, float, float], radius: float, height: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    ax2 = gp_Ax2(gp_Pnt(*[float(v) for v in origin]), gp_Dir(*[float(v) for v in axis]))
    return BRepPrimAPI_MakeCylinder(ax2, float(radius), float(height)).Shape()


def _occ_fuse(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    op = BRepAlgoAPI_Fuse(a, b)
    op.Build()
    if not op.IsDone():
        return None
    return op.Shape()


def _occ_cut(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    op = BRepAlgoAPI_Cut(a, b)
    op.Build()
    if not op.IsDone():
        return None
    return op.Shape()


def _occ_prism_triangle(pts_3d: list[tuple[float, float, float]], extrude_vec: tuple[float, float, float]):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    poly = BRepBuilderAPI_MakePolygon()
    for p in pts_3d:
        poly.Add(gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*[float(v) for v in extrude_vec])).Shape()


def _local_to_world_shape(shape, frame_local: np.ndarray):
    """Transform shape built in local (u, v, w) frame back to world space."""
    if np.allclose(frame_local, np.eye(3), atol=1e-9):
        return shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    # world = frame_local.T @ local
    R = frame_local.T
    trsf = gp_Trsf()
    trsf.SetValues(
        float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), 0.0,
        float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), 0.0,
        float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), 0.0,
    )
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _choose_local_uvw_frame(frame: np.ndarray) -> np.ndarray:
    """Arrange orthonormal rows so row 2 (w) is the primary base-slab normal (frame[0])."""
    w = _unit(frame[0])
    u = _unit(frame[1])
    v = _unit(np.cross(w, u))
    # Right-handed: u x v == w
    if float(np.cross(u, v) @ w) < 0.0:
        v = -v
    return np.vstack([u, v, w])


def _vertex_connected_components(faces: np.ndarray, face_indices: np.ndarray) -> list[list[int]]:
    if len(face_indices) == 0:
        return []
    vert_to_faces: dict[int, list[int]] = {}
    for fi in face_indices:
        for vid in faces[int(fi)]:
            vert_to_faces.setdefault(int(vid), []).append(int(fi))
    visited: set[int] = set()
    comps: list[list[int]] = []
    for fi in face_indices:
        s = int(fi)
        if s in visited:
            continue
        stack = [s]
        visited.add(s)
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for vid in faces[cur]:
                for nb in vert_to_faces.get(int(vid), ()):
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        comps.append(sorted(comp))
    return comps


def _make_quarantined_fillet_shell(edges_info: list[tuple[np.ndarray, np.ndarray, float]]):
    """Build an open TopAbs_SHELL ribbon along failed fillet edge(s) for hybrid_export quarantine."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.TopoDS import TopoDS_Shell
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

    shell = TopoDS_Shell()
    builder = BRep_Builder()
    builder.MakeShell(shell)
    added = 0
    for p0, p1, rad in edges_info:
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            continue
        d = vec / length
        r_patch = max(0.5, min(float(rad), 4.0))
        ax3 = gp_Ax3(gp_Pnt(float(p0[0]), float(p0[1]), float(p0[2])), gp_Dir(float(d[0]), float(d[1]), float(d[2])))
        surf = Geom_CylindricalSurface(ax3, r_patch)
        # 90-degree open cylindrical ribbon: guaranteed open shell (free_edges == 4)
        face = BRepBuilderAPI_MakeFace(surf, 0.0, math.pi * 0.5, 0.0, length, 1e-6).Face()
        builder.Add(shell, face)
        added += 1
    if added == 0:
        ax3 = gp_Ax3(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
        surf = Geom_CylindricalSurface(ax3, 1.0)
        face = BRepBuilderAPI_MakeFace(surf, 0.0, math.pi * 0.5, 0.0, 1.0, 1e-6).Face()
        builder.Add(shell, face)
    return shell


def _unique_edges(shape):
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = []
    while exp.More():
        e = TopoDS.Edge(exp.Current())
        if not any(e.IsSame(s) for s in seen):
            seen.append(e)
            yield e
        exp.Next()


def _match_fillet_edges(
    base_solid,
    local_fillet_arcs: list[dict[str, Any]],
    *,
    explicit_radius_mm: float | None,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    w_min: float,
    w_base_top: float,
) -> list[tuple[Any, float, np.ndarray, np.ndarray]]:
    """Return list of (OCC_Edge, radius_mm, p0_local, p1_local) candidates on base_solid."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Line

    matched: list[tuple[Any, float, np.ndarray, np.ndarray]] = []
    for e in _unique_edges(base_solid):
        c = BRepAdaptor_Curve(e)
        if c.GetType() != GeomAbs_Line:
            continue
        p0_gp = c.Value(c.FirstParameter())
        p1_gp = c.Value(c.LastParameter())
        p0 = np.array([p0_gp.X(), p0_gp.Y(), p0_gp.Z()], dtype=float)
        p1 = np.array([p1_gp.X(), p1_gp.Y(), p1_gp.Z()], dtype=float)
        ev = p1 - p0
        elen = float(np.linalg.norm(ev))
        if elen < 1e-4:
            continue
        ed = _canonical_axis(ev / elen)
        mid = 0.5 * (p0 + p1)

        if explicit_radius_mm is not None:
            # Vertical outer corners of the base slab
            if abs(float(ed[2])) > 0.99:
                on_u = abs(mid[0] - u_min) < 0.5 or abs(mid[0] - u_max) < 0.5
                on_v = abs(mid[1] - v_min) < 0.5 or abs(mid[1] - v_max) < 0.5
                in_w = mid[2] >= w_min - 0.5 and mid[2] <= w_base_top + 0.5
                if on_u and on_v and in_w:
                    matched.append((e, float(explicit_radius_mm), p0, p1))
        else:
            for arc in local_fillet_arcs:
                if abs(float(ed @ arc["axis"])) < 0.99:
                    continue
                diff = mid - arc["center"]
                trans = diff - float(diff @ arc["axis"]) * arc["axis"]
                if float(np.linalg.norm(trans)) <= max(arc["radius"] * 1.8, 1.0):
                    z_mid = float(mid @ arc["axis"])
                    if arc["z_min"] - 1.0 <= z_mid <= arc["z_max"] + 1.0:
                        matched.append((e, float(arc["radius"]), p0, p1))
                        break
    return matched


def build_bracket_solid(
    mesh,
    *,
    apply_fillets: bool = True,
    fillet_radius_mm: float | None = None,
    out_stem: str | Path | None = None,
    angle_tol_deg: float = 2.0,
    offset_tol_mm: float = 0.25,
    coaxial_tol_mm: float = 0.25,
    _force_fillet_failure: bool = False,
) -> BracketBuildResult:
    """Build a closed parametric OCC bracket solid in strict deterministic feature order."""
    raw_planes = cluster_datum_planes(
        mesh,
        angle_tol_deg=angle_tol_deg,
        offset_tol_mm=offset_tol_mm,
    )
    cylinders = extract_cylinders_with_outlier_rejection(
        mesh,
        raw_planes,
        parallel_tol_deg=angle_tol_deg,
        ortho_tol_deg=angle_tol_deg,
        coaxial_tol_mm=coaxial_tol_mm,
    )
    planes, cylinders, datum_frame = snap_normals_and_axes(
        raw_planes,
        cylinders,
        parallel_tol_deg=angle_tol_deg,
        ortho_tol_deg=angle_tol_deg,
        coaxial_tol_mm=coaxial_tol_mm,
    )

    local_frame = _choose_local_uvw_frame(datum_frame)
    verts, faces, normals, centroids, areas = _mesh_face_geometry(mesh)
    verts_l = verts @ local_frame.T
    centroids_l = centroids @ local_frame.T

    u_min, v_min, w_min = [float(x) for x in verts_l.min(axis=0)]
    u_max, v_max, w_max = [float(x) for x in verts_l.max(axis=0)]

    # ------------------------------------------------------------------
    # Step 1: base_extrusion
    # ------------------------------------------------------------------
    feature_order: list[str] = ["base_extrusion"]
    w_candidates: list[tuple[float, float]] = []
    for p in planes:
        nl = local_frame @ np.asarray(p.normal, dtype=float)
        if nl[2] > 0.99:
            wl = float((local_frame @ np.asarray(p.origin, dtype=float))[2])
            if w_min + 0.5 < wl < w_max - 0.5:
                w_candidates.append((p.area, wl))
    w_candidates.sort(key=lambda t: (-t[0], t[1]))
    w_base_top = float(w_candidates[0][1]) if w_candidates else w_max

    solid = _occ_box(u_min, v_min, w_min, u_max - u_min, v_max - v_min, w_base_top - w_min)
    if not assess_shape(solid)["valid_solid"]:
        raise RuntimeError("base_extrusion failed to produce a valid closed solid")

    # ------------------------------------------------------------------
    # Step 2: ribs_gussets
    # ------------------------------------------------------------------
    feature_order.append("ribs_gussets")
    above_mask = centroids_l[:, 2] > (w_base_top + 0.15)
    gusset_handled = np.zeros(len(faces), dtype=bool)
    gusset_prisms: list[Any] = []

    # 2a. Diagonal gusset ribs from diagonal datum planes above base slab
    for p in planes:
        nl = local_frame @ np.asarray(p.normal, dtype=float)
        abs_nl = np.abs(nl)
        # Diagonal in U-W plane (normal perpendicular to V)
        if abs_nl[1] < 0.05 and abs_nl[0] > 0.15 and abs_nl[2] > 0.15:
            p_pts = verts_l[faces[p.face_indices]].reshape(-1, 3)
            gu0, gv0, gw0 = [float(x) for x in p_pts.min(axis=0)]
            gu1, gv1, gw1 = [float(x) for x in p_pts.max(axis=0)]
            if gw1 <= w_base_top + 0.5 or (gu1 - gu0) < 0.5 or (gv1 - gv0) < 0.5 or (gw1 - gw0) < 0.5:
                continue
            ov = 0.2
            if nl[0] > 0 and nl[2] > 0:
                tri = [(gu0 - ov, gv0, gw0 - ov), (gu1, gv0, gw0 - ov), (gu1, gv0, gw0), (gu0, gv0, gw1), (gu0 - ov, gv0, gw1)]
            elif nl[0] < 0 and nl[2] > 0:
                tri = [(gu1 + ov, gv0, gw0 - ov), (gu0, gv0, gw0 - ov), (gu0, gv0, gw0), (gu1, gv0, gw1), (gu1 + ov, gv0, gw1)]
            elif nl[0] > 0 and nl[2] < 0:
                tri = [(gu0 - ov, gv0, gw1 + ov), (gu1, gv0, gw1 + ov), (gu1, gv0, gw1), (gu0, gv0, gw0), (gu0 - ov, gv0, gw0)]
            else:
                tri = [(gu1 + ov, gv0, gw1 + ov), (gu0, gv0, gw1 + ov), (gu0, gv0, gw1), (gu1, gv0, gw0), (gu1 + ov, gv0, gw0)]
            gusset_prisms.append(_occ_prism_triangle(tri, (0.0, gv1 - gv0, 0.0)))
            in_g = (
                (centroids_l[:, 0] >= gu0 - 0.05) & (centroids_l[:, 0] <= gu1 + 0.05)
                & (centroids_l[:, 1] >= gv0 - 0.05) & (centroids_l[:, 1] <= gv1 + 0.05)
                & (centroids_l[:, 2] >= gw0 - 0.05) & (centroids_l[:, 2] <= gw1 + 0.05)
            )
            gusset_handled |= in_g
        # Diagonal in V-W plane (normal perpendicular to U)
        elif abs_nl[0] < 0.05 and abs_nl[1] > 0.15 and abs_nl[2] > 0.15:
            p_pts = verts_l[faces[p.face_indices]].reshape(-1, 3)
            gu0, gv0, gw0 = [float(x) for x in p_pts.min(axis=0)]
            gu1, gv1, gw1 = [float(x) for x in p_pts.max(axis=0)]
            if gw1 <= w_base_top + 0.5 or (gu1 - gu0) < 0.5 or (gv1 - gv0) < 0.5 or (gw1 - gw0) < 0.5:
                continue
            ov = 0.2
            if nl[1] > 0 and nl[2] > 0:
                tri = [(gu0, gv0 - ov, gw0 - ov), (gu0, gv1, gw0 - ov), (gu0, gv0 - ov, gw1)]
            else:
                tri = [(gu0, gv1 + ov, gw0 - ov), (gu0, gv0, gw0 - ov), (gu0, gv1 + ov, gw1)]
            gusset_prisms.append(_occ_prism_triangle(tri, (gu1 - gu0, 0.0, 0.0)))
            in_g = (
                (centroids_l[:, 0] >= gu0 - 0.05) & (centroids_l[:, 0] <= gu1 + 0.05)
                & (centroids_l[:, 1] >= gv0 - 0.05) & (centroids_l[:, 1] <= gv1 + 0.05)
                & (centroids_l[:, 2] >= gw0 - 0.05) & (centroids_l[:, 2] <= gw1 + 0.05)
            )
            gusset_handled |= in_g

    # Convert bosses into local frame for ear/rib matching
    local_bosses: list[dict[str, Any]] = []
    local_fillet_arcs: list[dict[str, Any]] = []
    for c in cylinders:
        al = _canonical_axis(local_frame @ np.asarray(c.axis, dtype=float))
        cl = local_frame @ np.asarray(c.center, dtype=float)
        # Recompute local z_min/z_max along al
        sign = 1.0 if float((local_frame @ np.asarray(c.axis, dtype=float)) @ al) >= 0.0 else -1.0
        zl0, zl1 = (c.z_min, c.z_max) if sign > 0 else (-c.z_max, -c.z_min)
        rec = {
            "cyl": c,
            "axis": al,
            "center": cl,
            "radius": c.radius,
            "z_min": float(zl0),
            "z_max": float(zl1),
        }
        if c.kind == "boss" and not c.is_fillet_arc and c.angular_span_deg >= 120.0:
            local_bosses.append(rec)
        elif c.is_fillet_arc:
            local_fillet_arcs.append(rec)

    # 2b. Remaining connected components above base slab (vertical walls, saddle blocks, clevis ears)
    rem_above = np.where(above_mask & (~gusset_handled))[0]
    above_comps = _vertex_connected_components(faces, rem_above)
    for comp in above_comps:
        c_pts = verts_l[faces[comp]].reshape(-1, 3)
        cu0, cv0, cw0 = [float(x) for x in c_pts.min(axis=0)]
        cu1, cv1, cw1 = [float(x) for x in c_pts.max(axis=0)]
        if (cu1 - cu0) < 0.2 or (cv1 - cv0) < 0.2 or (cw1 - w_base_top) < 0.2:
            continue

        # Check for matching convex cylindrical boss (e.g. rounded clevis ear top)
        matched_bosses = [
            b for b in local_bosses
            if (cu0 - 0.5 <= b["center"][0] <= cu1 + 0.5)
            and (cv0 - 0.5 <= b["center"][1] <= cv1 + 0.5)
            and (w_base_top - 0.5 <= b["center"][2] <= cw1 + 0.5)
        ]
        if matched_bosses:
            b = matched_bosses[0]
            stem_top = max(w_base_top + 0.2, float(b["center"][2]))
            stem = _occ_box(cu0, cv0, w_base_top - 0.2, cu1 - cu0, cv1 - cv0, stem_top - (w_base_top - 0.2))
            cand = _occ_fuse(solid, stem)
            if cand is not None and assess_shape(cand)["valid_solid"]:
                solid = cand
            # Fuse exact snapped boss cylinder
            c_start = b["center"] + (b["z_min"] - float(b["center"] @ b["axis"])) * b["axis"]
            boss_h = max(0.2, b["z_max"] - b["z_min"])
            boss_shape = _occ_cyl(tuple(c_start), tuple(b["axis"]), b["radius"], boss_h)
            cand = _occ_fuse(solid, boss_shape)
            if cand is not None and assess_shape(cand)["valid_solid"]:
                solid = cand
        else:
            wall = _occ_box(cu0, cv0, w_base_top - 0.2, cu1 - cu0, cv1 - cv0, cw1 - (w_base_top - 0.2))
            cand = _occ_fuse(solid, wall)
            if cand is not None and assess_shape(cand)["valid_solid"]:
                solid = cand

    # Fuse diagonal gusset prisms after walls so both base and wall are present
    for gp in gusset_prisms:
        cand = _occ_fuse(solid, gp)
        if cand is not None and assess_shape(cand)["valid_solid"]:
            solid = cand

    # ------------------------------------------------------------------
    # Step 3: holes_counterbores
    # ------------------------------------------------------------------
    feature_order.append("holes_counterbores")
    hole_cuts: list[dict[str, Any]] = []
    for c in cylinders:
        if c.kind != "hole":
            continue
        al = _canonical_axis(local_frame @ np.asarray(c.axis, dtype=float))
        cl = local_frame @ np.asarray(c.center, dtype=float)
        sign = 1.0 if float((local_frame @ np.asarray(c.axis, dtype=float)) @ al) >= 0.0 else -1.0
        zl0, zl1 = (c.z_min, c.z_max) if sign > 0 else (-c.z_max, -c.z_min)

        # Merge coaxial cuts with identical snapped axis, transverse center, and matching radius
        merged = False
        for hc in hole_cuts:
            if abs(float(al @ hc["axis"])) < 0.999:
                continue
            diff = cl - hc["center"]
            trans = diff - float(diff @ hc["axis"]) * hc["axis"]
            if float(np.linalg.norm(trans)) <= 1e-3 and abs(c.radius - hc["radius"]) <= 0.15:
                hc["z_min"] = min(hc["z_min"], float(zl0))
                hc["z_max"] = max(hc["z_max"], float(zl1))
                merged = True
                break
        if not merged:
            hole_cuts.append({
                "axis": al,
                "center": cl,
                "radius": float(c.radius),
                "z_min": float(zl0),
                "z_max": float(zl1),
            })

    for hc in hole_cuts:
        pad = 1.0
        z0 = hc["z_min"] - pad
        z1 = hc["z_max"] + pad
        c_start = hc["center"] + (z0 - float(hc["center"] @ hc["axis"])) * hc["axis"]
        cyl_shape = _occ_cyl(tuple(c_start), tuple(hc["axis"]), hc["radius"], max(0.5, z1 - z0))
        cand = _occ_cut(solid, cyl_shape)
        if cand is not None and assess_shape(cand)["valid_solid"]:
            solid = cand

    base_solid_local = solid

    # ------------------------------------------------------------------
    # Step 4: fillets (ALWAYS LAST, guarded with hybrid_export quarantine)
    # ------------------------------------------------------------------
    feature_order.append("fillets")
    fillet_fallback_triggered = False
    fillet_notes: list[str] = []
    quarantine_shell_local = None
    region_trim_diag: list[dict[str, Any]] = []

    if apply_fillets:
        matched_edges = _match_fillet_edges(
            base_solid_local,
            local_fillet_arcs,
            explicit_radius_mm=fillet_radius_mm,
            u_min=u_min,
            u_max=u_max,
            v_min=v_min,
            v_max=v_max,
            w_min=w_min,
            w_base_top=w_base_top,
        )
        if matched_edges or _force_fillet_failure:
            fillet_ok = False
            fillet_err = ""
            if not _force_fillet_failure and matched_edges:
                try:
                    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
                    mk = BRepFilletAPI_MakeFillet(base_solid_local)
                    for edge, rad, _, _ in matched_edges:
                        mk.Add(float(rad), edge)
                    mk.Build()
                    if mk.IsDone():
                        cand = mk.Shape()
                        cand_check = assess_shape(cand)
                        if cand_check["valid_solid"] and _count_free_edges(cand) == 0 and float(U.volume(cand)) > 0.0:
                            solid = cand
                            fillet_ok = True
                            fillet_notes.append(f"applied {len(matched_edges)} fillet edge(s)")
                        else:
                            fillet_err = "fillet produced invalid or open shape"
                    else:
                        fillet_err = "BRepFilletAPI_MakeFillet.IsDone() == False"
                except Exception as exc:  # noqa: BLE001
                    fillet_err = f"BRepFilletAPI_MakeFillet raised: {exc}"
            else:
                fillet_err = "forced_fillet_failure"

            if not fillet_ok:
                # Preserve valid closed base_solid; quarantine ONLY the failed fillet zone
                fillet_fallback_triggered = True
                solid = base_solid_local
                fillet_notes.append(f"fillet_fallback_quarantined: {fillet_err}")
                edge_infos = [
                    (p0, p1, rad) for _, rad, p0, p1 in matched_edges
                ] if matched_edges else [
                    (
                        np.array([u_min, v_min, w_min], dtype=float),
                        np.array([u_min, v_min, w_base_top], dtype=float),
                        float(fillet_radius_mm or 2.0),
                    )
                ]
                quarantine_shell_local = _make_quarantined_fillet_shell(edge_infos)
                region_trim_diag.append({
                    "region": 0,
                    "kind": "fillet_zone",
                    "issues": ["fillet_stitch_failed"],
                    "free_edges_near": _count_free_edges(quarantine_shell_local),
                })

    # Transform final solid (and optional quarantine shell) back to world coordinates
    final_solid_world = _local_to_world_shape(solid, local_frame)
    assessment = assess_shape(final_solid_world)
    free_e = int(_count_free_edges(final_solid_world))
    vol = float(U.volume(final_solid_world)) if assessment["valid_solid"] else 0.0

    if quarantine_shell_local is not None:
        q_world = _local_to_world_shape(quarantine_shell_local, local_frame)
        hybrid_input = _make_compound([final_solid_world, q_world])
    else:
        hybrid_input = final_solid_world

    hyb = hybrid_export(
        hybrid_input,
        out_stem=out_stem,
        region_trim_diag=region_trim_diag if region_trim_diag else None,
    )
    if fillet_fallback_triggered:
        # Ensure explicit fillet_stitch_failed region record in quarantined_regions
        has_fillet_rec = any(
            isinstance(r, dict) and r.get("reason") == "fillet_stitch_failed"
            for r in hyb.get("quarantined_regions") or []
        )
        if not has_fillet_rec:
            hyb.setdefault("quarantined_regions", []).append({
                "region": 0,
                "kind": "fillet_zone",
                "reason": "fillet_stitch_failed",
                "free_edges": int(sum(int(q.get("free_edges") or 0) for q in hyb.get("quarantined_shells") or [])),
                "detail": "; ".join(fillet_notes),
            })

    # Emit additive Stage 3A failure taxonomy
    synth_rep: dict[str, Any] = {
        "status": "ok" if assessment["valid_solid"] else "failed",
        "end_reason": "ok" if assessment["valid_solid"] else "builder_failed",
        "stages": {
            "build": {
                "ok": bool(assessment["valid_solid"]),
                "free_edges": free_e,
            },
            "hybrid_export": hyb,
        },
    }
    if fillet_fallback_triggered and not assessment["valid_solid"]:
        synth_rep["end_reason"] = "fillet_incomplete"
    tax = classify_failure_taxonomy(synth_rep)

    return BracketBuildResult(
        shape=final_solid_world,
        valid_solid=bool(assessment["valid_solid"] and free_e == 0 and vol > 0.0),
        solid_assessment=assessment,
        free_edges=free_e,
        volume=vol,
        feature_order=feature_order,
        datum_frame=datum_frame.tolist(),
        datum_planes=planes,
        cylinders=cylinders,
        fillet_fallback_triggered=fillet_fallback_triggered,
        fillet_notes=fillet_notes,
        hybrid_export=hyb,
        stage3a_taxonomy=tax,
    )
