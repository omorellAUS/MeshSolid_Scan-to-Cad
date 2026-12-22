"""Concave fillet chains from a scan, then a radius ladder on a solid.

Detection does not build a fillet. The ladder never discards a valid solid:
a failed attempt is rolled back, and a fillet that cannot be built leaves the
original shape in place.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

SCALES = (1.0, 0.75, 0.5, 0.25)
GROUP_TIMEOUT_S = 12.0
MAX_TOTAL_S = 600.0


def fillet_edges_near(shape, points, radius, tolerance_mm=1.2, timeout_s=8.0):
    """Fillet concave edges whose midpoint lies near one of ``points``."""
    if shape is None:
        raise ValueError("fillet_edges_near needs a solid")
    targets = np.asarray(points, float)
    if targets.ndim != 2 or targets.shape[1] != 3 or len(targets) == 0:
        raise ValueError("fillet targets must be Nx3 points")
    current = shape
    applied = 0
    for edge in _concave_edges(shape):
        if float(np.linalg.norm(targets - edge["mid"], axis=1).min()) > float(tolerance_mm):
            continue
        trial = _try_fillet(current, edge["edge"], float(radius), timeout_s)
        if trial is None:
            continue
        current = trial
        applied += 1
    if applied == 0:
        raise RuntimeError(f"no concave edge near the targets accepted a {float(radius):.3f} mm fillet")
    return current


def fillet_concave_edges(shape, radius, limit=4, timeout_s=8.0):
    """Put ``radius`` on up to ``limit`` concave edges. Raises if none can be built."""
    if shape is None:
        raise ValueError("fillet_concave_edges needs a solid")
    current = shape
    applied = 0
    for edge in _concave_edges(shape)[: int(limit)]:
        trial = _try_fillet(current, edge["edge"], float(radius), timeout_s)
        if trial is None:
            continue
        current = trial
        applied += 1
    if applied == 0:
        raise RuntimeError(f"no concave edge accepted a {float(radius):.3f} mm fillet")
    return current


def detect_fillet_chains(mesh, min_length_mm=3.0, radius_limits=(0.4, 12.0)):
    """Concave internal junctions and one fitted radius each. No solid is built."""
    if mesh is None or len(getattr(mesh, "vertices", [])) < 8 or len(getattr(mesh, "faces", [])) < 4:
        raise ValueError("fillet detection needs a mesh with vertices and faces")
    planes = _support_planes(mesh)
    if len(planes) < 2:
        return []
    vertices = np.asarray(mesh.vertices, float)
    hull = mesh.convex_hull
    chains = []
    for index_a in range(len(planes)):
        for index_b in range(index_a + 1, len(planes)):
            chain = _chain_from_planes(planes[index_a], planes[index_b], vertices, hull,
                                       min_length_mm, radius_limits)
            if chain is not None:
                chains.append(chain)
    chains = _unique_chains(chains)
    for number, chain in enumerate(chains):
        chain["id"] = number
    return chains


def _support_planes(mesh):
    normals = np.asarray(mesh.face_normals, float)
    areas = np.asarray(mesh.area_faces, float)
    centres = np.asarray(mesh.triangles_center, float)
    used = np.zeros(len(normals), bool)
    planes = []
    for index in np.argsort(-areas):
        if used[index]:
            continue
        normal = normals[index]
        offset = float(centres[index] @ normal)
        grow = (normals @ normal > math.cos(math.radians(18.0))) & (np.abs(centres @ normal - offset) < 0.8) & ~used
        if float(areas[grow].sum()) < 30.0:
            used[grow] = True
            continue
        fitted = np.average(normals[grow], axis=0, weights=areas[grow])
        fitted = fitted / np.linalg.norm(fitted)
        origin = np.average(centres[grow], axis=0, weights=areas[grow])
        planes.append({"normal": fitted, "origin": origin})
        used[grow] = True
    return planes


def _chain_from_planes(plane_a, plane_b, vertices, hull, min_length, radius_limits):
    normal_a, origin_a = plane_a["normal"], plane_a["origin"]
    normal_b, origin_b = plane_b["normal"], plane_b["origin"]
    dot = float(np.clip(normal_a @ normal_b, -1.0, 1.0))
    if not (-0.45 < dot < 0.55):
        return None
    direction = np.cross(normal_a, normal_b)
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        return None
    direction = direction / length
    matrix = np.stack([normal_a, normal_b, direction])
    try:
        point = np.linalg.solve(matrix, np.array([normal_a @ origin_a, normal_b @ origin_b, 0.0]))
    except np.linalg.LinAlgError:
        return None
    dist_a = np.abs((vertices - origin_a) @ normal_a)
    dist_b = np.abs((vertices - origin_b) @ normal_b)
    along = (vertices - point) @ direction
    off_line = np.linalg.norm(vertices - point - np.outer(along, direction), axis=1)
    band = (dist_a > 0.12) & (dist_b > 0.12) & (dist_a < 3.2) & (dist_b < 3.2) & (off_line < 3.2)
    if int(band.sum()) < 4:
        return None
    points = vertices[band]
    span = float(np.ptp((points - point) @ direction))
    if span < min_length:
        return None
    station = point + direction * float(((points - point) @ direction).mean())
    try:
        inside = bool(hull.contains([station])[0])
    except Exception:
        inside = False
    if not inside:
        return None
    radius, residual, kind, centre_distance = _fit_radius(points, point, direction)
    low, high = radius_limits
    # A rolling-ball fillet's centre sits about one radius off the sharp corner. A cylinder
    # that only looks locally flat puts the centre much further away.
    if radius > 0 and not (0.8 * radius <= centre_distance <= 2.2 * radius):
        return None
    if not (low <= radius <= high) or residual > 0.35 * max(radius, 0.2):
        return {"fitted_radius_mm": None, "confidence": 0.0, "length_mm": round(span, 3),
                "kind": kind, "axis_point": station.tolist(), "axis_dir": direction.tolist(),
                "reason": "radius not fitted"}
    confidence = max(0.0, 1.0 - residual / max(radius, 0.2))
    return {"fitted_radius_mm": round(float(radius), 3), "confidence": round(float(confidence), 3),
            "length_mm": round(span, 3), "kind": kind, "axis_point": [round(float(x), 4) for x in station],
            "axis_dir": [round(float(x), 6) for x in direction], "reason": None}


def _fit_radius(points, origin, direction):
    helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    axis_u = np.cross(direction, helper)
    axis_u = axis_u / np.linalg.norm(axis_u)
    axis_v = np.cross(direction, axis_u)
    quad = np.c_[(points - origin) @ axis_u, (points - origin) @ axis_v]
    x, y = quad[:, 0], quad[:, 1]
    matrix = np.c_[2 * x, 2 * y, np.ones(len(quad))]
    coef, *_ = np.linalg.lstsq(matrix, x * x + y * y, rcond=None)
    centre = coef[:2]
    radius = float(np.sqrt(max(coef[2] + centre @ centre, 0.0)))
    residual = float(np.abs(np.linalg.norm(quad - centre, axis=1) - radius).mean())
    return radius, residual, "cylinder", float(np.linalg.norm(centre))


def apply_ladder(shape, mesh, mode="off", skip_points=None, le_tip=None, timeout_s=GROUP_TIMEOUT_S,
                 max_total_s=MAX_TOTAL_S):
    """Run the ladder when ``mode`` is ``ladder``. Any other mode leaves the solid unchanged."""
    if mode != "ladder":
        return shape, None
    if shape is None:
        return None, {"error": "no solid to fillet", "chains": [], "totals": _empty_totals()}
    import sys
    import time
    t0 = time.perf_counter()
    try:
        chains = detect_fillet_chains(mesh)
    except ValueError as exc:
        return shape, {"error": str(exc), "chains": [], "totals": _empty_totals()}
    detect_s = time.perf_counter() - t0
    print(f"[impeller] detect_fillet_chains ({detect_s:.3f}s)", file=sys.stderr, flush=True)
    if _cap_exceeded(t0, max_total_s):
        report = {"chains": [], "totals": _empty_totals(), "timeout_s": float(timeout_s),
                  "detect_fillet_chains_s": round(detect_s, 3)}
        _mark_incomplete(report, max_total_s,
                         f"fillet ladder exceeded max_total_s ({float(max_total_s):g} s) after detect_fillet_chains")
        return shape, report
    built, report = fillet_ladder(shape, chains, timeout_s=timeout_s, skip_points=skip_points, le_tip=le_tip,
                                  max_total_s=max_total_s, started=t0)
    report["detect_fillet_chains_s"] = round(detect_s, 3)
    return built, report


def _empty_totals():
    return {"chains": 0, "applied": 0, "reduced": 0, "skipped": 0, "timed_out": 0}


def fillet_ladder(shape, chains, timeout_s=GROUP_TIMEOUT_S, scales=SCALES, skip_points=None, le_tip=None,
                  max_total_s=MAX_TOTAL_S, started=None):
    """Fillet ``chains`` onto ``shape``. Returns ``(shape, report)``. The input solid is kept if every attempt fails."""
    if shape is None:
        raise ValueError("fillet ladder needs a solid")
    report = {"chains": [], "totals": {"chains": 0, "applied": 0, "reduced": 0, "skipped": 0, "timed_out": 0},
              "timeout_s": float(timeout_s)}
    t0 = time.perf_counter() if started is None else float(started)
    if _cap_exceeded(t0, max_total_s):
        _mark_incomplete(report, max_total_s,
                         f"fillet ladder exceeded max_total_s ({float(max_total_s):g} s) before applying chains")
        return shape, report
    incomplete = False
    try:
        rows, built, incomplete = _run_ladder(
            shape, chains or [], float(timeout_s), tuple(scales), skip_points, le_tip,
            max_total_s=max_total_s, started=t0)
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        return shape, report
    report["chains"] = rows
    report["edge_matching_s"] = round(sum(float(r.get("match_s") or 0.0) for r in rows), 3)
    for row in rows:
        report["totals"]["chains"] += 1
        status = row["status"]
        if status in report["totals"]:
            report["totals"][status] += 1
        elif status == "timed out":
            report["totals"]["timed_out"] += 1
    if incomplete:
        _mark_incomplete(report, max_total_s,
                         f"fillet ladder exceeded max_total_s ({float(max_total_s):g} s); remaining chains were not applied")
        return shape if built is None else built, report
    return built, report


def fillet_summary(report):
    """One line for the add-in. None when the ladder did not run."""
    if not report:
        return None
    totals = report.get("totals") or {}
    if not totals.get("chains"):
        return None
    return ("fillets {applied} applied, {reduced} reduced, {skipped} skipped, {timed_out} timed out"
            .format(applied=totals.get("applied", 0), reduced=totals.get("reduced", 0),
                    skipped=totals.get("skipped", 0), timed_out=totals.get("timed_out", 0)))


def _cap_exceeded(started, max_total_s):
    if max_total_s is None:
        return False
    return (time.perf_counter() - float(started)) > float(max_total_s)


def _mark_incomplete(report, max_total_s, reason):
    report["incomplete"] = True
    report["max_total_s"] = float(max_total_s)
    report["incomplete_reason"] = reason
    return report


def _run_ladder(shape, chains, timeout_s, scales, skip_points, le_tip, max_total_s=MAX_TOTAL_S, started=None):
    rows = []
    ready = []
    match_total = 0.0
    t0 = time.perf_counter() if started is None else float(started)
    incomplete = False
    for chain in chains:
        if _cap_exceeded(t0, max_total_s):
            incomplete = True
            break
        row = {"id": chain.get("id"), "fitted_radius_mm": chain.get("fitted_radius_mm"),
               "applied_radius_mm": None, "status": "skipped", "reason": chain.get("reason")}
        if row["reason"]:
            row["seconds"] = 0.0
            rows.append(row)
            continue
        if chain.get("fitted_radius_mm") is None:
            row["reason"] = "radius not fitted"
            row["seconds"] = 0.0
            rows.append(row)
            continue
        t_match = time.perf_counter()
        edge = _match_edge(shape, chain)
        match_s = time.perf_counter() - t_match
        row["match_s"] = round(match_s, 3)
        row["seconds"] = round(match_s, 3)
        match_total += match_s
        if edge is None:
            row["reason"] = "no matching solid edge"
            rows.append(row)
            continue
        if _blocked(edge["mid"], skip_points, le_tip):
            row["reason"] = _blocked(edge["mid"], skip_points, le_tip)
            rows.append(row)
            continue
        t_try = time.perf_counter()
        worked = _largest_scale(shape, edge["edge"], float(chain["fitted_radius_mm"]), scales, timeout_s)
        try_s = time.perf_counter() - t_try
        row["attempt_s"] = round(try_s, 3)
        row["seconds"] = round(match_s + try_s, 3)
        if worked is None:
            row["status"] = "timed out" if _LAST_TIMEOUT["hit"] else "skipped"
            row["reason"] = "timed out" if _LAST_TIMEOUT["hit"] else "fillet would not build"
            rows.append(row)
            continue
        ready.append((chain, edge["mid"], worked, row))
        rows.append(row)
    print(f"[impeller] edge matching ({match_total:.3f}s)", file=sys.stderr, flush=True)
    if incomplete:
        return rows, shape, True
    if not ready:
        return rows, shape, False
    if _cap_exceeded(t0, max_total_s):
        return rows, shape, True
    combined = _combine(shape, ready, scales, timeout_s)
    if combined is not None:
        scale, built = combined
        for chain, _mid, solo_scale, row in ready:
            applied = float(chain["fitted_radius_mm"]) * scale
            row["applied_radius_mm"] = round(applied, 3)
            row["status"] = "applied" if abs(scale - 1.0) < 1e-6 and abs(solo_scale - 1.0) < 1e-6 else "reduced"
            row["reason"] = None
        return rows, built, False
    current = shape
    for chain, mid, solo_scale, row in ready:
        if _cap_exceeded(t0, max_total_s):
            return rows, current, True
        edge = _match_edge(current, chain) or _match_edge_mid(current, mid)
        if edge is None:
            row["reason"] = "edge lost after an earlier fillet"
            continue
        trial = _try_fillet(current, edge["edge"], float(chain["fitted_radius_mm"]) * solo_scale, timeout_s)
        if trial is None:
            row["status"] = "timed out" if _LAST_TIMEOUT["hit"] else "skipped"
            row["reason"] = "timed out" if _LAST_TIMEOUT["hit"] else "fillet would not build"
            continue
        current = trial
        row["applied_radius_mm"] = round(float(chain["fitted_radius_mm"]) * solo_scale, 3)
        row["status"] = "applied" if abs(solo_scale - 1.0) < 1e-6 else "reduced"
        row["reason"] = None
    return rows, current, False


def _combine(shape, ready, scales, timeout_s):
    from .occ_child import fillet_in_child
    for scale in scales:
        pairs = []
        for chain, _mid, solo_scale, _row in ready:
            if scale > solo_scale + 1e-9:
                continue
            edge = _match_edge(shape, chain)
            if edge is None:
                continue
            pairs.append((edge["edge"], float(chain["fitted_radius_mm"]) * scale))
        if len(pairs) != len(ready):
            continue
        _LAST_TIMEOUT["hit"] = False
        try:
            trial = fillet_in_child(shape, pairs, timeout_s)
        except TimeoutError:
            _LAST_TIMEOUT["hit"] = True
            trial = None
        except Exception:
            trial = None
        if _valid_solid(trial):
            return scale, trial
    return None


def _largest_scale(shape, edge, radius, scales, timeout_s):
    for scale in scales:
        if _try_fillet(shape, edge, radius * scale, timeout_s) is not None:
            return scale
        if _LAST_TIMEOUT["hit"]:
            return None
    return None


def _try_fillet(shape, edge, radius, timeout_s):
    from .occ_child import fillet_in_child
    _LAST_TIMEOUT["hit"] = False
    try:
        trial = fillet_in_child(shape, [(edge, float(radius))], timeout_s)
    except TimeoutError:
        _LAST_TIMEOUT["hit"] = True
        return None
    except Exception:
        return None
    return trial if _valid_solid(trial) else None


_LAST_TIMEOUT = {"hit": False}


def _blocked(mid, skip_points, le_tip):
    if le_tip is not None:
        try:
            if le_tip(mid):
                return "leading-edge tip kept sharp"
        except Exception:
            return "leading-edge tip kept sharp"
    if skip_points is not None and len(skip_points):
        points = np.asarray(skip_points, float)
        if np.linalg.norm(points - mid, axis=1).min() < 1.5:
            return "balance cut"
    return None


def _match_edge(shape, chain):
    origin = np.asarray(chain["axis_point"], float)
    direction = np.asarray(chain["axis_dir"], float)
    half = 0.5 * float(chain.get("length_mm") or 0.0) + 2.0
    best = None
    for edge in _concave_edges(shape):
        rel = edge["mid"] - origin
        along = float(rel @ direction)
        gap = float(np.linalg.norm(rel - along * direction))
        if gap < 1.8 and abs(along) <= half and (best is None or gap < best[0]):
            best = (gap, edge)
    return None if best is None else best[1]


def _match_edge_mid(shape, mid):
    best = None
    for edge in _concave_edges(shape):
        gap = float(np.linalg.norm(edge["mid"] - mid))
        if gap < 1.2 and (best is None or gap < best[0]):
            best = (gap, edge)
    return None if best is None else best[1]


def _concave_edges(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    from OCP.gp import gp_Pnt
    mapping = Map()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, mapping)
    classifier = BRepClass3d_SolidClassifier(shape)
    found = []
    for index in range(1, mapping.Extent() + 1):
        if mapping.FindFromIndex(index).Extent() != 2:
            continue
        edge = TopoDS.Edge(mapping.FindKey(index))
        curve = BRepAdaptor_Curve(edge)
        start, end = curve.FirstParameter(), curve.LastParameter()
        mid_parameter = 0.5 * (start + end)
        mid = curve.Value(mid_parameter)
        point = np.array([mid.X(), mid.Y(), mid.Z()])
        tangent = curve.DN(mid_parameter, 1)
        tangent = np.array([tangent.X(), tangent.Y(), tangent.Z()])
        norm = float(np.linalg.norm(tangent))
        if norm < 1e-9:
            continue
        tangent = tangent / norm
        helper = np.array([1.0, 0.0, 0.0] if abs(tangent[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis_u = np.cross(tangent, helper)
        axis_u = axis_u / np.linalg.norm(axis_u)
        axis_v = np.cross(tangent, axis_u)
        inside = 0
        for angle in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
            sample = point + 0.4 * (math.cos(angle) * axis_u + math.sin(angle) * axis_v)
            classifier.Perform(gp_Pnt(*map(float, sample)), 1e-6)
            inside += classifier.State() == TopAbs_IN
        if inside >= 4:
            found.append({"edge": edge, "mid": point})
    return found


def _valid_solid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    if shape is None:
        return False
    try:
        if shape.IsNull() or not BRepCheck_Analyzer(shape).IsValid():
            return False
    except Exception:
        return False
    count = 0
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        count += 1
        explorer.Next()
    return count == 1


def _unique_chains(chains):
    kept = []
    for chain in chains:
        point = np.asarray(chain["axis_point"], float)
        if any(np.linalg.norm(point - np.asarray(other["axis_point"], float)) < 1.5 for other in kept):
            continue
        kept.append(chain)
    return kept
