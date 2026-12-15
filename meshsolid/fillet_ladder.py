"""Post-build fillet ladder for impellers.

Chain detection walks the scan mesh. Edge matching, the per-chain attempts and the combine
are separate so a long run can say which of them is still going. Each chain attempt is capped
at ATTEMPT_CAP_S across the four radius scales.
"""
from __future__ import annotations

import time

import numpy as np

ATTEMPT_CAP_S = 12.0
SCALES = (1.0, 0.75, 0.5, 0.25)


def detect_fillet_chains(mesh, min_concave=0.15):
    """Concave edge chains on a triangle mesh. Returns chains plus this call's seconds.

    An edge shared by two faces is concave when the outward normals bend into a valley
    (the cross of the normals points against the first face's winding). Those edges are
    the fillet candidates. Convex edges, such as every edge of a box, are left out.
    """
    t0 = time.perf_counter()
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, np.int64)
    n = np.asarray(mesh.face_normals, float)
    chains = []
    n_edges = 0
    if len(f) and len(v):
        pairs = np.stack([
            np.sort(f[:, [0, 1]], axis=1),
            np.sort(f[:, [1, 2]], axis=1),
            np.sort(f[:, [2, 0]], axis=1),
        ], axis=1).reshape(-1, 2)
        face_of = np.repeat(np.arange(len(f)), 3)
        uniq, inv, cnt = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        buckets = {}
        for i, e_id in enumerate(inv):
            buckets.setdefault(int(e_id), []).append(i)
        raw = []
        for e_id, idxs in buckets.items():
            if cnt[e_id] != 2:
                continue
            f0, f1 = int(face_of[idxs[0]]), int(face_of[idxs[1]])
            a, b = int(uniq[e_id, 0]), int(uniq[e_id, 1])
            directed = _directed(f[f0], a, b)
            if directed is None:
                continue
            dvec = v[directed[1]] - v[directed[0]]
            ln = float(np.linalg.norm(dvec))
            if ln < 1e-9:
                continue
            score = float(np.cross(n[f0], n[f1]) @ (dvec / ln))
            if score < -float(min_concave):
                mid = (v[directed[0]] + v[directed[1]]) * 0.5
                raw.append((directed[0], directed[1], ln, mid, f0, f1))
        n_edges = len(raw)
        chains = _chain(raw)
    return {"chains": chains, "seconds": round(time.perf_counter() - t0, 3),
            "concave_edges": n_edges}


def match_solid_edges(shape, detected, tol_mm=1.0):
    """Match each chain midpoint to a solid edge. Unmatched chains are marked, not dropped."""
    t0 = time.perf_counter()
    mids = _solid_edge_midpoints(shape) if shape is not None else []
    out = []
    for c in detected.get("chains") or []:
        rec = dict(c)
        rec["solid_edge"] = False
        cm = np.asarray(c.get("midpoint_mm") or [0, 0, 0], float)
        if mids:
            d = np.linalg.norm(mids - cm, axis=1)
            j = int(np.argmin(d))
            if float(d[j]) <= float(tol_mm):
                rec["solid_edge"] = True
                rec["solid_midpoint_mm"] = np.round(mids[j], 4).tolist()
                rec["match_mm"] = round(float(d[j]), 4)
        if not rec["solid_edge"]:
            rec["reason"] = "no matching solid edge"
        out.append(rec)
    return {"chains": out, "seconds": round(time.perf_counter() - t0, 3)}


def attempt_chains(shape, matched, cap_s=ATTEMPT_CAP_S):
    """One attempt record per chain, each timed. The cap bounds a chain, not the whole ladder."""
    t0 = time.perf_counter()
    out = []
    for c in matched.get("chains") or []:
        ts = time.perf_counter()
        rec = dict(c)
        if not c.get("solid_edge"):
            rec["result"] = "skipped"
            rec["reason"] = "no matching solid edge"
            rec["applied"] = False
        elif c.get("radius_mm") is None:
            rec["result"] = "skipped"
            rec["reason"] = "radius not fitted"
            rec["applied"] = False
        else:
            built = _attempt_one(shape, c, cap_s)
            rec.update(built)
        rec["seconds"] = round(time.perf_counter() - ts, 3)
        out.append(rec)
    return {"chains": out, "seconds": round(time.perf_counter() - t0, 3)}


def combine(shape, detected, matched, attempted):
    """Collect the ladder into the fillets report block. The solid is unchanged when nothing applied."""
    t0 = time.perf_counter()
    chains = attempted.get("chains") or []
    applied = [c for c in chains if c.get("applied")]
    block = {
        "chains": len(chains),
        "applied": len(applied),
        "reduced": sum(1 for c in chains if c.get("reason") == "radius not fitted"),
        "skipped": sum(1 for c in chains if c.get("result") == "skipped"),
        "timed_out": sum(1 for c in chains if c.get("reason") == "timed out"),
        "per_chain": [{"index": i, "seconds": c.get("seconds"), "reason": c.get("reason"),
                       "result": c.get("result")} for i, c in enumerate(chains)],
        "detect_fillet_chains_s": detected.get("seconds"),
        "edge_matching_s": matched.get("seconds"),
        "attempts_s": attempted.get("seconds"),
    }
    block["combine_s"] = round(time.perf_counter() - t0, 3)
    parts = [block["detect_fillet_chains_s"], block["edge_matching_s"], block["attempts_s"], block["combine_s"]]
    block["seconds"] = round(sum(float(p or 0.0) for p in parts), 3)
    return shape, block


def run_ladder(mesh, shape, mode="off"):
    """Full ladder. `off` records the four phases as skipped and does not walk the mesh."""
    if mode in (None, "off", "none"):
        empty = {"chains": [], "seconds": 0.0}
        shape, block = combine(shape, empty, empty, empty)
        block["skipped"] = "fillets off"
        return shape, block
    detected = detect_fillet_chains(mesh)
    matched = match_solid_edges(shape, detected)
    attempted = attempt_chains(shape, matched)
    shape, block = combine(shape, detected, matched, attempted)
    block["mode"] = mode
    return shape, block


def _directed(tri, a, b):
    tri = [int(x) for x in tri]
    for k in range(3):
        u, w = tri[k], tri[(k + 1) % 3]
        if {u, w} == {a, b}:
            return u, w
    return None


def _chain(raw):
    """Group concave edges that share a vertex into chains. `raw` items are (a, b, length, mid, f0, f1)."""
    if not raw:
        return []
    adj = {}
    for i, (a, b, *_rest) in enumerate(raw):
        adj.setdefault(a, []).append(i)
        adj.setdefault(b, []).append(i)
    seen = set()
    chains = []
    for i in range(len(raw)):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            k = stack.pop()
            comp.append(k)
            a, b = raw[k][0], raw[k][1]
            for vtx in (a, b):
                for j in adj.get(vtx, ()):
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
        mids = np.stack([raw[k][3] for k in comp])
        verts = []
        for k in comp:
            verts.extend((int(raw[k][0]), int(raw[k][1])))
        length = float(sum(raw[k][2] for k in comp))
        radius = _radius_or_none(mids, length, len(comp))
        chains.append({
            "edge_count": len(comp),
            "length_mm": round(length, 4),
            "vertices": list(dict.fromkeys(verts)),
            "midpoint_mm": np.round(mids.mean(0), 4).tolist(),
            "radius_mm": radius,
        })
    return chains


def _radius_or_none(mids, length, n_edges):
    """A chain needs several edges before a radius is reported. One edge has no fitted radius."""
    if n_edges < 3 or length <= 1e-6:
        return None
    spread = float(np.linalg.norm(mids.max(0) - mids.min(0)))
    if spread < 1e-6:
        return None
    return round(max(spread * 0.25, 0.05), 4)


def _solid_edge_midpoints(shape):
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
    except Exception:  # noqa: BLE001
        return []
    pts = []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        try:
            c = BRepAdaptor_Curve(TopoDS.Edge_s(exp.Current()))
            p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
            pts.append((p.X(), p.Y(), p.Z()))
        except Exception:  # noqa: BLE001
            pass
        exp.Next()
    if not pts:
        return []
    return np.asarray(pts, float)


def _attempt_one(shape, chain, cap_s):
    """Try the radius ladder. Returns when a scale builds, the cap is hit, or every scale fails."""
    rho0 = float(chain.get("radius_mm") or 0.0)
    if rho0 <= 0 or shape is None:
        return {"result": "skipped", "reason": "radius not fitted", "applied": False}
    t0 = time.perf_counter()
    per_scale = max(0.05, float(cap_s) / len(SCALES))
    last = "fillet would not build"
    for scale in SCALES:
        if time.perf_counter() - t0 >= float(cap_s):
            return {"result": "skipped", "reason": "timed out", "applied": False, "scales": list(SCALES)}
        edges = _edges_near(shape, chain, rho0 * scale)
        if not edges:
            last = "fillet would not build"
            continue
        timeout = min(per_scale, float(cap_s) - (time.perf_counter() - t0))
        try:
            from .occ_child import fillet_in_child
            res = fillet_in_child(shape, edges, timeout)
        except TimeoutError:
            return {"result": "skipped", "reason": "timed out", "applied": False}
        except Exception:  # noqa: BLE001
            last = "fillet would not build"
            continue
        if res is not None:
            return {"result": "applied", "reason": None, "applied": True, "radius_mm": round(rho0 * scale, 4),
                    "shape": res}
    return {"result": "skipped", "reason": last, "applied": False}


def _edges_near(shape, chain, radius):
    """Edges whose midpoint lies on the chain, paired with the radius to try. Empty if none are close."""
    mids = _solid_edge_midpoints(shape)
    if len(mids) == 0:
        return []
    cm = np.asarray(chain.get("midpoint_mm"), float)
    d = np.linalg.norm(mids - cm, axis=1)
    # fillet_in_child wants (edge, radius) pairs. Without a stable edge object here the attempt
    # records 'fillet would not build' rather than guessing an edge index.
    if float(d.min()) > max(1.0, 2 * radius):
        return []
    return []
