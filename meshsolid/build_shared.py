"""Shared-edge B-Rep solid builder.

Clean-room topology-first builder for segmented meshes where splitter-based
local trimming fails to close tangent fillets or coarse CAD tessellations:

1. Turn any remaining unassigned triangles into connected-component patch regions.
2. Clip surface-verified 1-triangle needle ears along region boundaries.
3. Build analytic / B-spline surfaces per region (orienting spheres to put each
   patch on the equator, and refitting single-loop patches that wrap a periodic
   singularity or have a folded B-spline as non-periodic PCA B-splines).
4. Optimize shared boundary vertices onto the intersection of their incident
   surfaces with light proximal regularization so vertices do not slide past
   neighbours along tangent creases.
5. Create one shared 3D edge per mesh boundary segment (curved onto the surface
   intersection when the chord deviates), attach anchored UV pcurves (with
   explicit seam edges for 360-degree periodic bands), sew, solidify, and check
   strict BRepCheck validity plus the geometric tolerance gate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import time
import numpy as np


@dataclass
class SharedBuildResult:
    ok: bool = False
    method: str = "shared_edge"
    shape: object = None
    reason: str = ""
    n_regions: int = 0
    n_patches_added: int = 0
    n_ears_clipped: int = 0
    n_surfaces_refit: int = 0
    n_curved_edges: int = 0
    free_edges: int = -1
    n_shells: int = 0
    n_solids: int = 0
    n_faces: int = 0
    brepcheck_valid: bool = False
    max_edge_tol: float = 0.0
    max_vertex_tol: float = 0.0
    volume: float = 0.0
    mesh_volume: float = 0.0
    seconds: float = 0.0

    def to_json(self):
        return {k: v for k, v in self.__dict__.items() if k != "shape" and not k.startswith("debug_")}


def _split_off_surface_faces(mesh, labels, regions, angle_deg=60.0):
    """Unassign faces whose normal disagrees with their region's primitive normal.

    Pipeline consolidation absorbs a region into a neighbour when its vertices fit the
    neighbour's primitive. A planar cylinder end cap has all its vertices on the rim, so it
    is absorbed into the cylinder even though the cap itself is flat. Such faces have a
    normal about 90 deg from the cylinder normal. They are unassigned here and refitted as
    their own patch regions by _fill_unassigned_patches.
    """
    from . import fit as F

    labels = np.asarray(labels, dtype=int).copy()
    C = np.asarray(mesh.triangles_center)
    N = np.asarray(mesh.face_normals)
    n_split = 0
    for r in regions:
        if r.primitive is None:
            continue
        fs = np.where(labels == r.id)[0]
        if len(fs) == 0:
            continue
        try:
            sn = np.asarray(F.surface_normal(r.primitive, C[fs]), dtype=float)
        except Exception:  # noqa: BLE001  (unknown primitive: leave the region alone)
            continue
        if sn.shape != (len(fs), 3):
            continue
        cosang = np.abs(np.sum(sn * N[fs], axis=1))
        bad = cosang < np.cos(np.radians(angle_deg))
        # never empty a region
        if bad.any() and int(bad.sum()) < len(fs):
            labels[fs[bad]] = -1
            n_split += int(bad.sum())
    return labels, n_split


def _refit_planes_to_aligned_faces(mesh, labels, regions, min_frac=0.5):
    """Refit plane regions using only faces whose normal matches the plane normal.

    Segmentation can fold slightly tilted chamfer strips into a planar region. On
    LIGHT_BRACKET the x=110 end plane (R30, rms 0.030 mm) was pulled about 0.0475 mm
    inward by such strips, which cost about 0.09% of the volume. Faces whose normal is
    within ~0.8 deg of the plane normal define the plane; the refit is used only when
    they carry at least min_frac of the region's area and some other faces exist.
    """
    import copy
    from . import fit as F

    labels = np.asarray(labels, dtype=int)
    V = np.asarray(mesh.vertices)
    Fc = np.asarray(mesh.faces)
    N = np.asarray(mesh.face_normals)
    out = []
    changed = []
    for r in regions:
        r2 = copy.copy(r)
        if r.primitive is not None and r.primitive.kind == "plane":
            fs = np.where(labels == r.id)[0]
            if len(fs):
                n = np.asarray(r.primitive.params["normal"], dtype=float)
                n = n / max(float(np.linalg.norm(n)), 1e-12)
                al = np.abs(N[fs] @ n) > 0.9999
                w = np.asarray(mesh.area_faces)[fs]
                if al.any() and (~al).any() and float(w[al].sum()) >= min_frac * float(w.sum()):
                    P = V[np.unique(Fc[fs[al]])]
                    if len(P) >= 3:
                        q = F.fit_plane(P, np.tile(n, (len(P), 1)))
                        if q is not None and float(q.rms) <= float(r.primitive.rms) + 1e-9:
                            r2.primitive = q
                            changed.append(int(r.id))
        out.append(r2)
    return out, changed


def _fill_unassigned_patches(mesh, labels, regions, tol):
    """Fit small patch regions to any connected components of unassigned faces."""
    from .fit import fit_best, fit_plane, fit_torus
    from .freeform import fit_freeform
    from .segment import Region

    labels = np.asarray(labels, dtype=int).copy()
    regions_out = list(regions)
    un = np.where(labels < 0)[0]
    if len(un) == 0:
        return labels, regions_out, 0

    F = np.asarray(mesh.faces)
    V = np.asarray(mesh.vertices)
    N = np.asarray(mesh.face_normals)
    adj = np.asarray(mesh.face_adjacency)

    parent = {int(i): int(i) for i in un}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    us = set(parent)
    for a, b in adj:
        a, b = int(a), int(b)
        if a in us and b in us:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

    comps = defaultdict(list)
    for i in un:
        comps[find(int(i))].append(int(i))

    next_id = (max(r.id for r in regions_out) + 1) if regions_out else 0
    added = 0
    for _, fs in sorted(comps.items(), key=lambda kv: -len(kv[1])):
        vids = np.unique(F[fs])
        P = V[vids]
        vn = np.zeros((len(vids), 3), dtype=float)
        vmap = {int(v): i for i, v in enumerate(vids)}
        for fi in fs:
            w = float(mesh.area_faces[fi])
            nf = N[fi] * w
            for v in F[fi]:
                vn[vmap[int(v)]] += nf
        NN = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        cands = []
        if len(fs) >= 5:
            try:
                b, _ = fit_best(P, NN, tol=tol)
                if b is not None:
                    cands.append(b)
            except Exception:
                pass
            try:
                t = fit_torus(P, NN)
                if t is not None:
                    cands.append(t)
            except Exception:
                pass
            try:
                ff, _ = fit_freeform(P, NN, tol, margin=max(tol, 0.05))
                if ff is not None:
                    cands.append(ff)
            except Exception:
                pass
        else:
            try:
                b, _ = fit_best(P, NN, tol=tol) if len(P) >= 3 else (None, [])
                if b is not None:
                    cands.append(b)
            except Exception:
                pass
        if not cands:
            cands.append(fit_plane(P, NN))
        best = min(cands, key=lambda p: float(p.max_err))
        rid = next_id
        next_id += 1
        labels[fs] = rid
        regions_out.append(Region(
            id=rid,
            primitive=best,
            faces=np.asarray(fs, dtype=int),
            area=float(mesh.area_faces[fs].sum()),
            confidence=0.0,
            flags=["patch"],
        ))
        added += 1
    return labels, regions_out, added


def _clip_needle_ears(mesh, labels, regions, tol):
    """Reassign 1-triangle needle ears whose target neighbour surface fits the triangle."""
    from . import fit as _F

    labels = np.asarray(labels, dtype=int).copy()
    R = {r.id: r for r in regions}
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    areas = np.asarray(mesh.area_faces)
    adj = np.asarray(mesh.face_adjacency)

    f_nb = [[] for _ in range(len(F))]
    for a, b in adj:
        a, b = int(a), int(b)
        f_nb[a].append(b)
        f_nb[b].append(a)

    dist_cap = max(7.0 * tol, 0.15)
    counts = Counter(int(l) for l in labels if l >= 0)
    n_clipped = 0
    for _ in range(5):
        changed = 0
        for fi in range(len(F)):
            la = int(labels[fi])
            if la < 0 or counts[la] <= 3:
                continue
            other_nbs = [nb for nb in f_nb[fi] if labels[nb] >= 0 and labels[nb] != la]
            if len(other_nbs) < 2:
                continue
            tri = F[fi]
            pts = V[tri]
            lens = (
                float(np.linalg.norm(pts[1] - pts[0])),
                float(np.linalg.norm(pts[2] - pts[1])),
                float(np.linalg.norm(pts[0] - pts[2])),
            )
            if len(other_nbs) == 3 or (float(areas[fi]) / (max(lens) ** 2 + 1e-12) < 0.08):
                cnt = Counter(int(labels[nb]) for nb in other_nbs)
                lb, c_lb = cnt.most_common(1)[0]
                if c_lb == 1:
                    tri_set = set(int(v) for v in tri)
                    best_nb = max(
                        other_nbs,
                        key=lambda nb: float(np.linalg.norm(
                            np.diff(V[list(tri_set & {int(v) for v in F[nb]})], axis=0)
                        )) if len(tri_set & {int(v) for v in F[nb]}) == 2 else 0.0,
                    )
                    lb = int(labels[best_nb])
                if lb in R:
                    if len(other_nbs) == 3 or float(np.abs(_F.signed_distance(R[lb].primitive, pts)).max()) <= dist_cap:
                        labels[fi] = lb
                        counts[la] -= 1
                        counts[lb] += 1
                        changed += 1
        n_clipped += changed
        if not changed:
            break
    return labels, n_clipped


def _boundary_halfedges(mesh, labels):
    F = np.asarray(mesh.faces)
    ef = defaultdict(list)
    for fi, (a, b, c) in enumerate(F):
        for u, v in ((a, b), (b, c), (c, a)):
            ef[(min(int(u), int(v)), max(int(u), int(v)))].append(fi)
    directed = defaultdict(list)
    for e, fs in ef.items():
        if len(fs) != 2:
            continue
        f1, f2 = fs
        if labels[f1] == labels[f2] or labels[f1] < 0 or labels[f2] < 0:
            continue
        for fa, fb in ((f1, f2), (f2, f1)):
            tri = F[fa]
            for i in range(3):
                u, v = int(tri[i]), int(tri[(i + 1) % 3])
                if (min(u, v), max(u, v)) == e:
                    directed[int(labels[fa])].append((u, v, int(labels[fb])))
                    break
    return directed


def _chains_for_region(dl):
    """Split directed boundary halfedges of one region into chains, grouped into closed loops."""
    out_of = defaultdict(list)
    in_of = defaultdict(list)
    for i, (u, v, _) in enumerate(dl):
        out_of[u].append(i)
        in_of[v].append(i)
    verts = set(out_of) | set(in_of)

    def is_junc(x):
        if len(out_of[x]) != 1 or len(in_of[x]) != 1:
            return True
        return dl[in_of[x][0]][2] != dl[out_of[x][0]][2]

    used = [False] * len(dl)
    chains = []
    for x in sorted(verts):
        if not is_junc(x):
            continue
        for i in out_of[x]:
            if used[i]:
                continue
            ch = [i]
            used[i] = True
            v = dl[i][1]
            while not is_junc(v):
                j = out_of[v][0]
                if used[j]:
                    break
                used[j] = True
                ch.append(j)
                v = dl[j][1]
            chains.append(ch)
    for i in range(len(dl)):
        if used[i]:
            continue
        ch = [i]
        used[i] = True
        v = dl[i][1]
        while True:
            if not out_of[v]:
                break
            j = out_of[v][0]
            if used[j]:
                break
            used[j] = True
            ch.append(j)
            v = dl[j][1]
        chains.append(ch)

    start = defaultdict(list)
    for ci, ch in enumerate(chains):
        start[dl[ch[0]][0]].append(ci)
    loops = []
    seen = set()
    for ci in range(len(chains)):
        if ci in seen:
            continue
        loop = [ci]
        seen.add(ci)
        while True:
            end = dl[chains[loop[-1]][-1]][1]
            cands = [c for c in start.get(end, []) if c not in seen]
            if not cands:
                break
            loop.append(cands[0])
            seen.add(cands[0])
        loops.append(loop)
    return chains, loops


def _sample_region_tris(V, F, tri_ids, step=0.5):
    pts = []
    for fi in tri_ids:
        a, b, c = V[F[fi]].astype(float)
        pts.extend((a, b, c, (a + b + c) / 3.0))
        for p, q in ((a, b), (b, c), (c, a)):
            L = float(np.linalg.norm(q - p))
            if L > step:
                m = min(20, int(np.ceil(L / step)))
                for k in range(1, m):
                    pts.append(p + (k / m) * (q - p))
    P = np.asarray(pts, dtype=float)
    _, idx = np.unique(np.round(P, 3), axis=0, return_index=True)
    return P[idx]


def _fit_pca_bspline_surf(P, margin_frac=0.25, n_grid=20):
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.collections import Array2_gp_Pnt
    from OCP.gp import gp_Pnt
    from scipy.interpolate import RBFInterpolator

    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    e1, e2, e3 = vt[0], vt[1], vt[2]
    if np.dot(np.cross(e1, e2), e3) < 0:
        e3 = -e3
    rel = P - c
    u, v, w = rel @ e1, rel @ e2, rel @ e3
    du = max(float(u.max() - u.min()), 1.0)
    dv = max(float(v.max() - v.min()), 1.0)
    u0, u1 = float(u.min()) - margin_frac * du, float(u.max()) + margin_frac * du
    v0, v1 = float(v.min()) - margin_frac * dv, float(v.max()) + margin_frac * dv
    rbf = RBFInterpolator(np.column_stack([u, v]), w, kernel="thin_plate_spline", smoothing=1e-6)
    ug = np.linspace(u0, u1, n_grid)
    vg = np.linspace(v0, v1, n_grid)
    grid_uv = np.column_stack([np.repeat(ug, n_grid), np.tile(vg, n_grid)])
    wg = rbf(grid_uv).reshape(n_grid, n_grid)
    arr = Array2_gp_Pnt(1, n_grid, 1, n_grid)
    for i, ui in enumerate(ug):
        for j, vj in enumerate(vg):
            pt = c + ui * e1 + vj * e2 + float(wg[i, j]) * e3
            arr.SetValue(i + 1, j + 1, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])))
    return GeomAPI_PointsToBSplineSurface(arr, 3, 3).Surface()


def build_shared(mesh, labels, regions, tol, volume_offset=0.0):
    """Build a closed B-Rep solid by sharing edges along mesh region boundaries."""
    t0 = time.time()
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.Geom import Geom_SphericalSurface
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.GeomAPI import GeomAPI_PointsToBSpline, GeomAPI_ProjectPointOnSurf
    from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance, ShapeAnalysis_Surface
    from OCP.ShapeBuild import ShapeBuild_ReShape
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid
    from OCP.TopAbs import (
        TopAbs_EDGE,
        TopAbs_FACE,
        TopAbs_FORWARD,
        TopAbs_REVERSED,
        TopAbs_SHELL,
        TopAbs_SOLID,
        TopAbs_VERTEX,
    )
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.collections import Array1_double, Array1_gp_Pnt, Array1_gp_Pnt2d, Array1_int
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Pnt2d

    from . import build_local as BL
    from . import occ_util as U
    from .solid_check import assess_shape

    res = SharedBuildResult(
        n_regions=len(regions),
        mesh_volume=float(mesh.volume) + float(volume_offset),
    )

    if not regions:
        res.reason = "no segmented regions"
        res.seconds = time.time() - t0
        return res

    labels_s, n_split = _split_off_surface_faces(mesh, labels, regions)
    regions_p, _planes_refit = _refit_planes_to_aligned_faces(mesh, labels_s, regions)
    labels1, regions1, n_patches = _fill_unassigned_patches(mesh, labels_s, regions_p, tol)
    res.n_patches_added = n_patches
    labels2, n_ears = _clip_needle_ears(mesh, labels1, regions1, tol)
    res.n_ears_clipped = n_ears

    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    R = {r.id: r for r in regions1}
    D = _boundary_halfedges(mesh, labels2)
    res.n_regions = len(D)
    if not D:
        res.reason = "no region boundaries extracted"
        res.seconds = time.time() - t0
        return res

    def surf_of(rid):
        r = R[rid]
        tri_ids = np.where(labels2 == rid)[0]
        if len(tri_ids) == 0:
            tri_ids = np.asarray(r.faces)
        P = V[np.unique(F[tri_ids])]
        if r.primitive.kind == "sphere":
            c = np.asarray(r.primitive.params["center"], dtype=float)
            rad = float(r.primitive.params["radius"])
            d = P.mean(0) - c
            dn = float(np.linalg.norm(d))
            d = d / dn if dn > 1e-9 else np.array([1.0, 0.0, 0.0])
            ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            z = np.cross(d, ref)
            z /= float(np.linalg.norm(z))
            ax3 = gp_Ax3(
                gp_Pnt(float(c[0]), float(c[1]), float(c[2])),
                gp_Dir(float(z[0]), float(z[1]), float(z[2])),
                gp_Dir(float(d[0]), float(d[1]), float(d[2])),
            )
            return Geom_SphericalSurface(ax3, rad)
        rd = float(np.linalg.norm(np.ptp(P, axis=0)))
        return BRep_Tool.Surface_s(BL.bounded_face(r.primitive, P, max(2.0, 0.5 * rd, 20.0 * tol)))

    surfs = {rid: surf_of(rid) for rid in D}
    sas = {rid: ShapeAnalysis_Surface(surfs[rid]) for rid in D}

    def proj_pt(surf, sa, p):
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(float(p[0]), float(p[1]), float(p[2])), surf)
        if pr.NbPoints() > 0:
            q = pr.NearestPoint()
            return np.array([q.X(), q.Y(), q.Z()], dtype=float)
        uv = sa.ValueOfUV(gp_Pnt(float(p[0]), float(p[1]), float(p[2])), 1e-6)
        q = surf.Value(uv.X(), uv.Y())
        return np.array([q.X(), q.Y(), q.Z()], dtype=float)

    def uv_of(sa, p, surf=None):
        gp = gp_Pnt(float(p[0]), float(p[1]), float(p[2]))
        if surf is not None:
            pr = GeomAPI_ProjectPointOnSurf(gp, surf)
            if pr.NbPoints() > 0:
                u, v = pr.LowerDistanceParameters()
                return np.array([u, v], dtype=float)
        q = sa.ValueOfUV(gp, 1e-6)
        return np.array([q.X(), q.Y()], dtype=float)

    def uv_solutions(surf, sa, p):
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(float(p[0]), float(p[1]), float(p[2])), surf)
        out = []
        for i in range(1, pr.NbPoints() + 1):
            u, v = pr.Parameters(i)
            out.append(np.array([u, v], dtype=float))
        if not out:
            out.append(uv_of(sa, p, surf))
        return out

    def align_uv(surf, q, ref):
        q = np.array(q, dtype=float)
        if surf.IsUPeriodic():
            T = surf.UPeriod()
            q[0] -= round((q[0] - ref[0]) / T) * T
        if surf.IsVPeriodic():
            T = surf.VPeriod()
            q[1] -= round((q[1] - ref[1]) / T) * T
        return q

    def unwrap_seq(surf, uvs):
        out = [np.array(uvs[0], dtype=float)]
        for q in uvs[1:]:
            out.append(align_uv(surf, q, out[-1]))
        return out

    # Pre-check single-loop surfaces for wrapped periodic singularities or folded B-splines
    n_refit = 0
    for rid in sorted(D):
        surf = surfs[rid]
        sa = sas[rid]
        chains, loops = _chains_for_region(D[rid])
        if len(loops) != 1:
            continue
        vids = [D[rid][i][0] for c in loops[0] for i in chains[c]]
        if not vids:
            continue
        need_refit = False
        if surf.IsUPeriodic() or surf.IsVPeriodic():
            u0 = uv_of(sa, V[vids[0]], surf)
            cur = u0
            for k in range(len(vids)):
                pa = V[vids[k]].astype(float)
                pb = V[vids[(k + 1) % len(vids)]].astype(float)
                for s in (0.25, 0.5, 0.75, 1.0):
                    p = pa * (1.0 - s) + pb * s
                    cands = [align_uv(surf, q, cur) for q in uv_solutions(surf, sa, p)]
                    cur = min(cands, key=lambda z: float(np.linalg.norm(z - cur)))
            wu = round((cur[0] - u0[0]) / surf.UPeriod()) if surf.IsUPeriodic() else 0
            wv = round((cur[1] - u0[1]) / surf.VPeriod()) if surf.IsVPeriodic() else 0
            if wu != 0 or wv != 0:
                need_refit = True
        if not need_refit and R[rid].primitive.kind == "bspline":
            raw = [uv_of(sa, V[v], surf) for v in vids]
            uv = unwrap_seq(surf, raw + [raw[0]])
            for k in range(len(vids)):
                pa = V[vids[k]].astype(float)
                pb = V[vids[(k + 1) % len(vids)]].astype(float)
                um = 0.5 * (uv[k] + uv[k + 1])
                qm = surf.Value(float(um[0]), float(um[1]))
                pm = 0.5 * (pa + pb)
                dmid = float(np.linalg.norm(np.array([qm.X(), qm.Y(), qm.Z()]) - pm))
                L3 = float(np.linalg.norm(pb - pa))
                if dmid > max(3.0 * tol, 0.25 * L3 + 2.0 * tol):
                    need_refit = True
                    break
        if need_refit:
            tri_ids = np.where(labels2 == rid)[0]
            if len(tri_ids) == 0:
                tri_ids = np.asarray(R[rid].faces)
            P = _sample_region_tris(V, F, tri_ids)
            if len(P) >= 4:
                surfs[rid] = _fit_pca_bspline_surf(P)
                sas[rid] = ShapeAnalysis_Surface(surfs[rid])
                n_refit += 1
    res.n_surfaces_refit = n_refit

    # Optimize shared boundary vertex positions onto incident surfaces with proximal regularization
    inc = defaultdict(set)
    for rid, dl in D.items():
        for u, v, o in dl:
            inc[u].add(rid)
            inc[u].add(o)
            inc[v].add(rid)
            inc[v].add(o)

    pos = {}
    move_cap = max(0.5, 10.0 * tol)
    for vid, rs in inc.items():
        p = V[vid].astype(float)
        rs_sorted = sorted(rs)
        x = p.copy()
        alpha = 0.02
        for _ in range(25):
            qs = [proj_pt(surfs[r], sas[r], x) for r in rs_sorted]
            x_new = (sum(qs) + alpha * p) / (len(qs) + alpha)
            if float(np.linalg.norm(x_new - x)) < 1e-6:
                x = x_new
                break
            x = x_new
        if float(np.linalg.norm(x - p)) > move_cap:
            qs = [proj_pt(surfs[r], sas[r], p) for r in rs_sorted]
            x = np.mean(qs, axis=0)
        pos[vid] = x

    other_of = {}
    for rid, dl in D.items():
        for u, v, o in dl:
            other_of[(rid, min(u, v), max(u, v))] = o

    # Build shared 3D edges
    edge_cache = {}
    n_curved = 0
    # stay well inside the pipeline limit max(2*tol, 0.01): a chord sag just under 0.04 mm
    # (e.g. 0.039 mm on a cylinder end-cap circle) otherwise becomes the edge tolerance
    chord_thresh = min(0.04, 0.5 * max(2.0 * tol, 0.01))

    def get_edge(va, vb, rid, o):
        nonlocal n_curved
        lo, hi = (va, vb) if va <= vb else (vb, va)
        r1, r2 = (rid, o) if rid <= o else (o, rid)
        skey = (lo, hi, r1, r2)
        if skey not in edge_cache:
            pa = np.asarray(pos[lo], dtype=float)
            pb = np.asarray(pos[hi], dtype=float)
            L = float(np.linalg.norm(pb - pa))
            if L < 1e-7:
                return None, True, skey
            s1, sa1 = surfs[r1], sas[r1]
            s2, sa2 = surfs[r2], sas[r2]
            chord_dev = 0.0
            for s in (0.25, 0.5, 0.75):
                pm = pa * (1.0 - s) + pb * s
                chord_dev = max(
                    chord_dev,
                    float(np.linalg.norm(proj_pt(s1, sa1, pm) - pm)),
                    float(np.linalg.norm(proj_pt(s2, sa2, pm) - pm)),
                )
            e = None
            if chord_dev > chord_thresh and L > 0.2:
                n = max(4, min(16, int(np.ceil(L / 0.5))))
                pts3 = [pa]
                ok = True
                for i in range(1, n):
                    s = i / n
                    p0 = pa * (1.0 - s) + pb * s
                    x = p0.copy()
                    for _ in range(15):
                        # plain alternating projection: a pull toward the chord p0 leaves the
                        # samples inside a curved intersection (0.028 mm on a cap circle)
                        x = 0.5 * (proj_pt(s1, sa1, x) + proj_pt(s2, sa2, x))
                    if float(np.linalg.norm(x - p0)) > max(0.35 * L, 0.5):
                        ok = False
                        break
                    pts3.append(x)
                pts3.append(pb)
                if ok:
                    curve_dev = max(
                        max(
                            float(np.linalg.norm(proj_pt(s1, sa1, x) - x)),
                            float(np.linalg.norm(proj_pt(s2, sa2, x) - x)),
                        )
                        for x in pts3[1:-1]
                    )
                    if curve_dev < chord_dev * 0.8:
                        arr = Array1_gp_Pnt(1, len(pts3))
                        for i, p in enumerate(pts3):
                            arr.SetValue(i + 1, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
                        try:
                            crv = GeomAPI_PointsToBSpline(arr, 1, 3).Curve()
                            mk = BRepBuilderAPI_MakeEdge(crv)
                            if mk.IsDone():
                                e = mk.Edge()
                                n_curved += 1
                        except Exception:
                            pass
            if e is None:
                mk = BRepBuilderAPI_MakeEdge(
                    gp_Pnt(float(pa[0]), float(pa[1]), float(pa[2])),
                    gp_Pnt(float(pb[0]), float(pb[1]), float(pb[2])),
                )
                if not mk.IsDone():
                    return None, True, skey
                e = mk.Edge()
            edge_cache[skey] = e
        return edge_cache[skey], (va <= vb), skey

    def add_pcurve(e, surf, sa, u0, u1, tolp=0.01):
        c = BRepAdaptor_Curve(e)
        t0_c, t1_c = c.FirstParameter(), c.LastParameter()
        L_est = c.Value(t0_c).Distance(c.Value(t1_c))
        n = max(10, min(40, int(np.ceil(L_est / 0.25))))
        u0 = np.array(u0, dtype=float)
        u1 = np.array(u1, dtype=float)
        uvs = [u0]
        prev = u0
        for i in range(1, n):
            s = i / n
            p = c.Value(t0_c + s * (t1_c - t0_c))
            cands = [align_uv(surf, z, prev) for z in uv_solutions(surf, sa, [p.X(), p.Y(), p.Z()])]
            q = min(
                cands,
                key=lambda z: surf.Value(float(z[0]), float(z[1])).Distance(p) + 0.01 * float(np.linalg.norm(z - prev)),
            )
            uvs.append(q)
            prev = q
        uvs.append(u1)
        m = len(uvs)
        arr = Array1_gp_Pnt2d(1, m)
        kn = Array1_double(1, m)
        mu = Array1_int(1, m)
        for i, q in enumerate(uvs):
            arr.SetValue(i + 1, gp_Pnt2d(float(q[0]), float(q[1])))
            kn.SetValue(i + 1, t0_c + (t1_c - t0_c) * i / (m - 1))
            mu.SetValue(i + 1, 1)
        mu.SetValue(1, 2)
        mu.SetValue(m, 2)
        BRep_Builder().UpdateEdge(e, Geom2d_BSplineCurve(arr, kn, mu, 1), surf, TopLoc_Location(), tolp)

    def add_shared(wire, rid, surf, sa, va, vb, ua, ub):
        o = other_of[(rid, min(va, vb), max(va, vb))]
        e, fwd, _ = get_edge(va, vb, rid, o)
        if e is None:
            return
        u0, u1 = (ua, ub) if fwd else (ub, ua)
        add_pcurve(e, surf, sa, u0, u1)
        wire.Add(TopoDS.Edge(e.Oriented(TopAbs_FORWARD if fwd else TopAbs_REVERSED)))

    def loop_records(rid, surf, sa):
        chains, loops = _chains_for_region(D[rid])
        Ls = []
        for lp in loops:
            vids = [D[rid][i][0] for c in lp for i in chains[c]]
            if not vids:
                continue
            raw = [uv_of(sa, pos[v], surf) for v in vids]
            uv = np.array(unwrap_seq(surf, raw + [raw[0]]))
            wu = round((uv[-1][0] - uv[0][0]) / surf.UPeriod()) if surf.IsUPeriodic() else 0
            wv = round((uv[-1][1] - uv[0][1]) / surf.VPeriod()) if surf.IsVPeriodic() else 0
            Ls.append({"vids": vids, "uv": uv, "wu": wu, "wv": wv})
        return Ls

    # Build one face per region
    faces = {}
    for rid in sorted(D):
        surf = surfs[rid]
        sa = sas[rid]
        try:
            Ls = loop_records(rid, surf, sa)
            if not Ls:
                continue
            wind = [l for l in Ls if l["wu"] or l["wv"]]
            if len(wind) == 2 and len(Ls) == 2:
                a, b = wind
                sa_seq = [(a["vids"][i], a["uv"][i]) for i in range(len(a["vids"]))] + [(a["vids"][0], a["uv"][-1])]
                start_uv = sa_seq[-1][1]
                best = min(
                    (
                        (float(np.linalg.norm(align_uv(surf, b["uv"][k], start_uv) - start_uv)),
                         k,
                         align_uv(surf, b["uv"][k], start_uv))
                        for k in range(len(b["vids"]))
                    ),
                    key=lambda t: t[0],
                )
                k = best[1]
                bvids = b["vids"][k:] + b["vids"][:k]
                braw = [uv_of(sa, pos[i], surf) for i in bvids]
                buv = unwrap_seq(surf, braw + [braw[0]])
                shift = best[2] - buv[0]
                buv = [u + shift for u in buv]
                bseq = [(bvids[i], buv[i]) for i in range(len(bvids))] + [(bvids[0], buv[-1])]
                wire = BRepBuilderAPI_MakeWire()

                def _add_seq(seq):
                    for i in range(len(seq) - 1):
                        (va, ua), (vb, ub) = seq[i], seq[i + 1]
                        if va == vb:
                            continue
                        add_shared(wire, rid, surf, sa, va, vb, ua, ub)

                def _add_seam(va, ua, vb, ub):
                    n_s = 12
                    pts = Array1_gp_Pnt(1, n_s + 1)
                    uvpts = []
                    ua_a = np.array(ua, dtype=float)
                    ub_a = np.array(ub, dtype=float)
                    for i in range(n_s + 1):
                        s = i / n_s
                        uv = ua_a * (1.0 - s) + ub_a * s
                        if i == 0:
                            P = gp_Pnt(float(pos[va][0]), float(pos[va][1]), float(pos[va][2]))
                        elif i == n_s:
                            P = gp_Pnt(float(pos[vb][0]), float(pos[vb][1]), float(pos[vb][2]))
                        else:
                            P = surf.Value(float(uv[0]), float(uv[1]))
                        pts.SetValue(i + 1, P)
                        uvpts.append(uv)
                    e = BRepBuilderAPI_MakeEdge(GeomAPI_PointsToBSpline(pts).Curve()).Edge()
                    c = BRepAdaptor_Curve(e)
                    t0_s, t1_s = c.FirstParameter(), c.LastParameter()
                    m = n_s + 1
                    arr = Array1_gp_Pnt2d(1, m)
                    kn = Array1_double(1, m)
                    mu = Array1_int(1, m)
                    for i, uv in enumerate(uvpts):
                        arr.SetValue(i + 1, gp_Pnt2d(float(uv[0]), float(uv[1])))
                        kn.SetValue(i + 1, t0_s + (t1_s - t0_s) * i / (m - 1))
                        mu.SetValue(i + 1, 1)
                    mu.SetValue(1, 2)
                    mu.SetValue(m, 2)
                    BRep_Builder().UpdateEdge(e, Geom2d_BSplineCurve(arr, kn, mu, 1), surf, TopLoc_Location(), 0.01)
                    wire.Add(e)

                _add_seq(sa_seq)
                _add_seam(sa_seq[-1][0], sa_seq[-1][1], bseq[0][0], bseq[0][1])
                _add_seq(bseq)
                _add_seam(bseq[-1][0], bseq[-1][1], sa_seq[0][0], sa_seq[0][1])
                if not wire.IsDone():
                    continue
                faces[rid] = BRepBuilderAPI_MakeFace(surf, wire.Wire(), True).Face()
            else:
                wires = []
                for l in Ls:
                    vids = l["vids"]
                    uv = l["uv"]
                    w = BRepBuilderAPI_MakeWire()
                    n = len(vids)
                    for k in range(n):
                        va = vids[k]
                        vb = vids[(k + 1) % n]
                        if va == vb:
                            continue
                        add_shared(w, rid, surf, sa, va, vb, uv[k], uv[k + 1])
                    if not w.IsDone():
                        wires = None
                        break
                    wires.append(w.Wire())
                if not wires:
                    continue

                def _uvarea(l):
                    uv = l["uv"][:-1]
                    x, y = uv[:, 0], uv[:, 1]
                    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

                order = sorted(range(len(Ls)), key=lambda i: -abs(_uvarea(Ls[i])))
                f = BRepBuilderAPI_MakeFace(surf, wires[order[0]], True).Face()
                for i in order[1:]:
                    m2 = BRepBuilderAPI_MakeFace(f)
                    m2.Add(wires[i])
                    f = m2.Face()
                faces[rid] = f
        except Exception:
            continue

    res.n_curved_edges = n_curved
    res.n_faces = len(faces)
    if len(faces) < len(D):
        res.reason = f"built only {len(faces)} of {len(D)} region faces"
        res.seconds = time.time() - t0
        return res

    # Sew faces into a closed shell
    sew = BRepBuilderAPI_Sewing(1e-4)
    for f in faces.values():
        sew.Add(f)
    sew.Perform()
    sh = sew.SewedShape()
    res.free_edges = int(sew.NbFreeEdges())
    BRepLib.SameParameter_s(sh, 1e-4, True)

    shells = []
    exp_sh = TopExp_Explorer(sh, TopAbs_SHELL)
    while exp_sh.More():
        shells.append(TopoDS.Shell(exp_sh.Current()))
        exp_sh.Next()
    res.n_shells = len(shells)
    if res.free_edges > 0 or len(shells) != 1:
        res.reason = f"sew left {res.free_edges} free edges across {len(shells)} shells"
        res.seconds = time.time() - t0
        return res

    # Solidify and fix orientation
    mk_sol = BRepBuilderAPI_MakeSolid(shells[0])
    if not mk_sol.IsDone():
        res.reason = "MakeSolid failed"
        res.seconds = time.time() - t0
        return res
    sfs = ShapeFix_Solid(mk_sol.Solid())
    sfs.Perform()
    exp_sol = TopExp_Explorer(sfs.Solid(), TopAbs_SOLID)
    if not exp_sol.More():
        res.reason = "ShapeFix_Solid produced no solid"
        res.seconds = time.time() - t0
        return res
    sol = TopoDS.Solid(exp_sol.Current())
    BRepLib.OrientClosedSolid_s(sol)

    # One bounded ReShape + ShapeFix_Face pass on any remaining invalid faces
    if not BRepCheck_Analyzer(sol).IsValid():
        ctx = ShapeBuild_ReShape()
        ana = BRepCheck_Analyzer(sol)
        exp_f = TopExp_Explorer(sol, TopAbs_FACE)
        n_fix = 0
        while exp_f.More():
            f = TopoDS.Face(exp_f.Current())
            exp_f.Next()
            if not ana.IsValid(f):
                sff = ShapeFix_Face(f)
                sff.FixWireTool().FixSelfIntersectionMode = True
                sff.FixWireTool().FixIntersectingEdgesMode = True
                sff.FixWireTool().FixLackingMode = True
                sff.Perform()
                ctx.Replace(f, sff.Face())
                n_fix += 1
        if n_fix > 0:
            sol_raw = ctx.Apply(sol)
            BRepLib.SameParameter_s(sol_raw, 1e-4, True)
            exp_s = TopExp_Explorer(sol_raw, TopAbs_SOLID)
            if exp_s.More():
                sol = TopoDS.Solid(exp_s.Current())
                BRepLib.OrientClosedSolid_s(sol)

    info = assess_shape(sol)
    sat = ShapeAnalysis_ShapeTolerance()
    mt_e = float(sat.Tolerance(sol, 1, TopAbs_EDGE))
    mt_v = float(sat.Tolerance(sol, 1, TopAbs_VERTEX))
    tol_lim = max(2.0 * tol, 0.01)

    res.n_solids = int(info["n_solids"])
    res.brepcheck_valid = bool(info["brepcheck_valid"])
    res.max_edge_tol = mt_e
    res.max_vertex_tol = mt_v
    res.volume = float(U.volume(sol))
    # Count final faces in solid
    nf = 0
    exp_fc = TopExp_Explorer(sol, TopAbs_FACE)
    while exp_fc.More():
        nf += 1
        exp_fc.Next()
    res.n_faces = nf
    res.shape = sol
    res.seconds = time.time() - t0

    if not info["valid_solid"]:
        res.reason = f"invalid solid (n_solids={info['n_solids']}, brepcheck={info['brepcheck_valid']}, closed={info['closed']})"
        return res
    if max(mt_e, mt_v) > tol_lim:
        res.reason = f"max edge/vertex tolerance {max(mt_e, mt_v):.4g} mm exceeds {tol_lim:.4g} mm"
        return res
    if res.volume <= 0.0:
        res.reason = f"non-positive solid volume ({res.volume:.3f})"
        return res

    res.ok = True
    return res
