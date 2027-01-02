"""Mesh export for the engine: Fusion PolygonMesh arrays (cm) -> binary STL (mm).  No adsk import, so it
is unit-testable outside Fusion."""
import struct


def _edge_key(a, b):
    return (a, b) if a < b else (b, a)


def triangles_from_polygon_mesh(coords, tri_idx, quad_idx=(), poly_idx=(), poly_counts=()):
    """coords: flat [x0, y0, z0, x1, ...]; tri_idx flat triples; quad_idx flat quads (split 0-1-2 / 0-2-3);
    general polygons as flat indices with per-polygon counts (fanned).  Returns a list of index triples.
    Fusion's triangle list may already contain the triangulation of some quads and polygons; those are not
    added again.  Nodes at identical coordinates count as the same point."""
    tris = [tuple(tri_idx[i:i + 3]) for i in range(0, len(tri_idx), 3)]
    covered = None

    if tris and (len(quad_idx) or len(poly_counts)):
        points = {}
        cid = []
        for i in range(0, len(coords) - 2, 3):
            cid.append(points.setdefault((coords[i], coords[i + 1], coords[i + 2]), len(points)))
        base = [(cid[t[0]], cid[t[1]], cid[t[2]]) for t in tris]
        base_set = {tuple(sorted(t)) for t in base}
        edge_map = None

        def has(a, b, c):
            return tuple(sorted((a, b, c))) in base_set

        def covered(p):
            nonlocal edge_map
            n = len(p)
            if n < 3:
                return False
            q = [cid[i] for i in p]
            if n == 3:
                return has(q[0], q[1], q[2])
            if n == 4:
                a, b, c, d = q
                if len(set(q)) != 4:
                    return False
                return (has(a, b, c) and has(a, c, d)) or (has(a, b, d) and has(b, c, d))

            inside = set(q)
            if len(inside) != n:
                return False
            if edge_map is None:
                edge_map = {}
                for ti, (a, b, c) in enumerate(base):
                    for e in (_edge_key(a, b), _edge_key(b, c), _edge_key(c, a)):
                        edge_map.setdefault(e, []).append(ti)
            boundary = {_edge_key(q[i], q[(i + 1) % n]) for i in range(n)}

            def allowed(ti):
                a, b, c = base[ti]
                return a in inside and b in inside and c in inside

            # Walk across internal diagonals, stopping at the polygon boundary.  Any triangulation
            # of an n-gon without extra points has n - 2 triangles.
            def patch_covers(first):
                seen = {first}
                stack = [first]
                counts = {}
                while stack:
                    ti = stack.pop()
                    a, b, c = base[ti]
                    for x, y in ((a, b), (b, c), (c, a)):
                        e = _edge_key(x, y)
                        counts[e] = counts.get(e, 0) + 1
                        if e in boundary:
                            continue
                        nxt = None
                        for tj in edge_map.get(e, ()):
                            if tj == ti or not allowed(tj):
                                continue
                            if tj in seen:
                                continue
                            u, v, w = base[tj]
                            opposite = (u, v) == (y, x) or (v, w) == (y, x) or (w, u) == (y, x)
                            if opposite:
                                nxt = tj
                                break
                            if nxt is None:
                                nxt = tj
                        if nxt is not None:
                            seen.add(nxt)
                            stack.append(nxt)
                            if len(seen) > n - 2:
                                return False
                if len(seen) != n - 2:
                    return False
                for e, count in counts.items():
                    if count != (1 if e in boundary else 2):
                        return False
                return all(counts.get(e) == 1 for e in boundary)

            start = _edge_key(q[0], q[1])
            return any(patch_covers(ti) for ti in edge_map.get(start, ()) if allowed(ti))

    is_covered = covered if covered is not None else (lambda p: False)

    for i in range(0, len(quad_idx), 4):
        a, b, c, d = quad_idx[i:i + 4]
        if not is_covered((a, b, c, d)):
            tris += [(a, b, c), (a, c, d)]
    k = 0
    for n in poly_counts:
        p = poly_idx[k:k + n]; k += n
        if not is_covered(p):
            tris += [(p[0], p[j], p[j + 1]) for j in range(1, n - 1)]
    return tris


def write_binary_stl(path, coords, tris, scale=10.0):
    """coords flat in cm (Fusion internal units) -> STL in mm (scale 10)."""
    pts = [(coords[i] * scale, coords[i + 1] * scale, coords[i + 2] * scale) for i in range(0, len(coords), 3)]
    with open(path, "wb") as f:
        f.write(b"meshsolid fusion export".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            p, q, r = pts[a], pts[b], pts[c]
            u = (q[0] - p[0], q[1] - p[1], q[2] - p[2]); v = (r[0] - p[0], r[1] - p[1], r[2] - p[2])
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            L = (n[0] ** 2 + n[1] ** 2 + n[2] ** 2) ** 0.5 or 1.0
            f.write(struct.pack("<12fH", n[0] / L, n[1] / L, n[2] / L, *p, *q, *r, 0))
    return len(tris)
