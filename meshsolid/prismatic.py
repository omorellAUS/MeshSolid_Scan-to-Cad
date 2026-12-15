"""Prismatic build plan, then an opt-in solid.

The plan is computed from the mesh before any solid is built. ``--builder prismatic``
uses it. ``auto`` does not. A part that is not prismatic returns a clear reason.
"""
from __future__ import annotations

import math

import numpy as np

CIRC_MAX = 0.08
SNAP_AREA_MAX = 0.05
DRAFT_RADIUS_CHANGE = 0.08

class PrismaticError(ValueError):
    """The prismatic builder cannot make this solid. The message is safe to show."""


def feature_recall(found, expected):
    """Matched feature counts over the expected counts. Extra detections are not penalised."""
    from collections import Counter
    have = Counter(item.get("kind") for item in found or [])
    need = hit = 0
    for kind, count in expected:
        n = int(count)
        if n < 0:
            raise ValueError(f"expected count for {kind} must be >= 0")
        need += n
        hit += min(n, int(have.get(kind, 0)))
    if need <= 0:
        raise ValueError("expected feature list is empty")
    return hit / need


def accept_snap(raw_area, snapped_area, limit=SNAP_AREA_MAX):
    """False when snapping changes the section area by more than ``limit``."""
    raw = abs(float(raw_area))
    if raw <= 1e-9:
        return False
    return abs(abs(float(snapped_area)) - raw) / raw <= float(limit)


def group_patterns(features, kind):
    """Holes or bosses that share a radius, when there are at least two."""
    radii = sorted(float(item["radius_mm"]) for item in features
                   if item.get("kind") == kind and item.get("radius_mm") is not None)
    groups = _cluster(radii, 0.12)
    return [{"kind": kind, "count": len(group), "radius_mm": round(float(np.mean(group)), 3)}
            for group in groups if len(group) >= 2]


def plan_prismatic(mesh):
    """Build-direction, steps, and features. Does not create a solid."""
    if mesh is None or len(getattr(mesh, "vertices", [])) < 20 or len(getattr(mesh, "faces", [])) < 4:
        raise ValueError("prismatic plan needs a mesh with vertices and faces")
    best = None
    for direction in _candidate_axes(mesh):
        scored = _score_axis(mesh, direction)
        if scored is None:
            continue
        if best is None or scored["score"] > best["score"]:
            best = scored
    features = [] if best is None else best["features"]
    kinds = {}
    for item in features:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    # A lone draft is a dome, not a prismatic stack. A straight step, a drafted tube, or a taper is.
    prismatic = bool(kinds.get("step") or kinds.get("draft", 0) >= 2 or kinds.get("slanted_face"))
    if best is None or not prismatic:
        return {
            "prismatic": False,
            "error": "This part is not prismatic: no stack of straight or drafted sections was found.",
            "direction": None,
            "steps": [],
            "features": [],
            "patterns": [],
        }
    features = best["features"]
    return {
        "prismatic": True,
        "error": None,
        "direction": [round(float(x), 6) for x in best["direction"]],
        "steps": best["steps"],
        "features": features,
        "patterns": group_patterns(features, "hole") + group_patterns(features, "boss"),
        "area_snap_limit": SNAP_AREA_MAX,
        "crown_trim": _crown_trim(best["steps"]),
    }


def snap_contour(Q, tol=0.5):
    """Snap a closed 2D loop to lines and arcs. A large area change keeps the raw contour."""
    from .extrude import _area2, simplify_loop, split_profile
    Q = np.asarray(Q, float)
    if len(Q) < 3:
        raise ValueError("a section contour needs at least 3 points")
    raw = abs(_area2(Q))
    simplified = simplify_loop(Q, 0.2)
    if len(simplified) < 3:
        simplified = Q
    segments = split_profile(simplified, max(float(tol), 0.4))
    snapped_area = _segment_area(simplified, segments)
    if not accept_snap(raw, snapped_area):
        n = len(simplified)
        segments = [("line", i, (i + 1) % n) for i in range(n)]
        return simplified, segments, False, 0.0
    change = abs(snapped_area - raw) / raw if raw > 1e-9 else 0.0
    return simplified, segments, True, change


def _candidate_axes(mesh):
    verts = np.asarray(mesh.vertices, float)
    _, axes = np.linalg.eigh(np.cov(verts.T))
    return [axes[:, i] for i in range(3)]


def _score_axis(mesh, direction):
    from trimesh.intersections import mesh_plane
    from .extrude import _area2, _inside, _levels, _loops
    direction = np.asarray(direction, float)
    direction = direction / np.linalg.norm(direction)
    origin_u, origin_v = _frame(direction)
    extent = float(np.linalg.norm(mesh.extents))
    levels = _levels(mesh, direction, merge=max(1.2, 0.025 * extent))
    if len(levels) < 2:
        return None
    key = max(0.05, 0.002 * extent)
    span = float(levels[-1] - levels[0])
    if span <= 0.5:
        return None
    slabs = []
    for low, high in zip(levels[:-1], levels[1:]):
        if high - low < 0.4:
            continue
        mid = 0.5 * (low + high)
        loops = _section(mesh, mesh_plane, _loops, direction, mid, origin_u, origin_v, key)
        if loops is None:
            return None
        if loops:
            slabs.append((low, high, loops))
    if not slabs:
        return None
    low_h = levels[0] + 0.2 * span
    high_h = levels[0] + 0.8 * span
    low_loops = _section(mesh, mesh_plane, _loops, direction, low_h, origin_u, origin_v, key) or []
    high_loops = _section(mesh, mesh_plane, _loops, direction, high_h, origin_u, origin_v, key) or []
    features = []
    steps = []
    score = 0
    # One representative slab, the one with the most loops, names the sketch features.
    # Every slab still becomes a step so the heights are in the plan before anything is built.
    richest = max(slabs, key=lambda item: len(item[2]))
    for low, high, loops in slabs:
        outer = _outer(loops, _area2)
        if outer is None:
            continue
        steps.append(_step_record(outer, low, high, _area2))
        if (low, high, loops) == richest:
            added, gained = _features_from_loops(mesh, loops, direction, origin_u, origin_v, low, high, _area2, _inside)
            features.extend(added)
            score += gained
    drafted = _draft_features(low_loops, high_loops, _area2, _inside)
    if drafted:
        features = [item for item in features if item["kind"] not in {"hole", "boss", "step"} or item.get("radius_mm") is None]
        # Straight steps stay. Circular loops that changed radius are drafts, not holes.
        features.extend(drafted)
        score += 3 * len(drafted)
    slanted = _slanted_feature(low_loops, high_loops, _area2)
    if slanted and not drafted:
        features.append(slanted)
        score += 2
    if not any(item["kind"] == "step" for item in features) and steps and not drafted:
        features.insert(0, {"kind": "step", "from_mm": round(float(levels[0]), 3),
                            "to_mm": round(float(levels[-1]), 3)})
        score += 2
    return {"score": score, "direction": direction, "steps": steps, "features": features,
            "slabs": slabs, "frame": (origin_u, origin_v),
            "ends": (low_h, low_loops, high_h, high_loops)}


def _features_from_loops(mesh, loops, direction, origin_u, origin_v, low, high, area2, inside):
    features = []
    score = 0
    areas = [abs(area2(loop[0])) for loop in loops]
    if not areas or max(areas) <= 1.0:
        return features, score
    outer_area = max(areas)
    outer_i = int(np.argmax(areas))
    depths = []
    for index, (quad, _) in enumerate(loops):
        centre = quad.mean(0)
        depths.append(sum(inside(centre, loops[j][0]) for j in range(len(loops)) if j != index))
    for index, (quad, points) in enumerate(loops):
        area = areas[index]
        circular = _circularity(quad) <= CIRC_MAX
        depth = depths[index]
        radius = _loop_radius(quad) if circular else None
        if index == outer_i:
            if circular:
                score += 3
            else:
                features.append({"kind": "step", "from_mm": round(float(low), 3), "to_mm": round(float(high), 3),
                                 "area_mm2": round(float(area), 2)})
                score += 2
                bosses = _bosses_from_arcs(quad)
                features.extend(bosses)
                score += 2 * len(bosses)
            continue
        if area < 1.0:
            continue
        if circular and depth % 2 == 1:
            kind = _hole_kind(mesh, points, direction)
            item = {"kind": kind, "radius_mm": round(float(radius), 3),
                    "from_mm": round(float(low), 3), "to_mm": round(float(high), 3)}
            if kind == "cross_hole":
                item["note"] = "axis is not the build direction"
            features.append(item)
            score += 3
        elif circular and depth % 2 == 0:
            features.append({"kind": "boss", "radius_mm": round(float(radius), 3),
                             "from_mm": round(float(low), 3), "to_mm": round(float(high), 3)})
            score += 3
        elif (not circular) and depth % 2 == 1 and area > 0.25 * outer_area:
            features.append({"kind": "pocket", "from_mm": round(float(low), 3),
                             "to_mm": round(float(high), 3), "area_mm2": round(float(area), 2)})
            score += 2
        elif (not circular) and depth % 2 == 1 and area <= 0.25 * outer_area and _circularity(quad) <= 0.45:
            features.append({"kind": "cross_hole", "radius_mm": round(_loop_radius(quad), 3),
                             "from_mm": round(float(low), 3), "to_mm": round(float(high), 3),
                             "note": "axis is not the build direction"})
            score += 3
        elif index != outer_i and 8.0 <= area <= 40.0 and _circularity(quad) <= 0.2:
            # A cross hole can sit beside the outer chain when the opening splits a thin wall.
            features.append({"kind": "cross_hole", "radius_mm": round(_loop_radius(quad), 3),
                             "from_mm": round(float(low), 3), "to_mm": round(float(high), 3),
                             "note": "axis is not the build direction"})
            score += 3
    return features, score


def _bosses_from_arcs(quad):
    from .extrude import simplify_loop, split_profile, _circle
    if _circularity(quad) <= CIRC_MAX:
        return []
    simplified = simplify_loop(quad, 0.2)
    if len(simplified) < 4:
        return []
    segments = split_profile(simplified, 0.6)
    if not any(seg[0] == "line" for seg in segments):
        return []
    radii = []
    for seg in segments:
        if seg[0] != "arc":
            continue
        _, radius = _circle(simplified[[seg[1], seg[2], seg[3]]])
        if 2.5 <= radius <= 0.5 * max(np.ptp(quad[:, 0]), np.ptp(quad[:, 1])):
            radii.append(float(radius))
    return [{"kind": "boss", "radius_mm": round(float(np.mean(group)), 3)}
            for group in _cluster(sorted(radii), 0.12)]


def _draft_features(low_loops, high_loops, area2, inside):
    if not low_loops or not high_loops:
        return []
    found = []
    used = set()
    for quad, _ in low_loops:
        if _circularity(quad) > CIRC_MAX:
            continue
        centre = quad.mean(0)
        radius = _loop_radius(quad)
        match = None
        for index, (other, _) in enumerate(high_loops):
            if index in used or _circularity(other) > CIRC_MAX:
                continue
            if np.linalg.norm(other.mean(0) - centre) > max(2.0, 0.35 * radius):
                continue
            match = index
            break
        if match is None:
            continue
        used.add(match)
        other_r = _loop_radius(high_loops[match][0])
        if abs(other_r - radius) / max(radius, other_r, 1e-6) < DRAFT_RADIUS_CHANGE:
            continue
        found.append({"kind": "draft", "radius_mm": round(float(min(radius, other_r)), 3),
                      "radius_end_mm": round(float(max(radius, other_r)), 3)})
    return found


def _slanted_feature(low_loops, high_loops, area2):
    if not low_loops or not high_loops:
        return None
    low = max(low_loops, key=lambda item: abs(area2(item[0])))[0]
    high = max(high_loops, key=lambda item: abs(area2(item[0])))[0]
    if _circularity(low) <= CIRC_MAX or _circularity(high) <= CIRC_MAX:
        return None
    low_w = float(max(np.ptp(low[:, 0]), np.ptp(low[:, 1])))
    high_w = float(max(np.ptp(high[:, 0]), np.ptp(high[:, 1])))
    if abs(high_w - low_w) / max(low_w, high_w, 1e-6) < DRAFT_RADIUS_CHANGE:
        return None
    return {"kind": "slanted_face", "width_mm": round(low_w, 3), "width_end_mm": round(high_w, 3),
            "note": "symmetric taper about the section centre"}


def _hole_kind(mesh, points, direction):
    from scipy.spatial import cKDTree
    points = np.asarray(points, float)
    if len(points) < 3:
        return "hole"
    tree = cKDTree(np.asarray(mesh.vertices, float))
    near = set()
    for batch in tree.query_ball_point(points[:: max(1, len(points) // 30)], r=1.8):
        near.update(batch)
    if len(near) < 12:
        return "cross_hole" if _circularity(points[:, :2]) > CIRC_MAX else "hole"
    normals = np.asarray(mesh.vertex_normals, float)[list(near)]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    _, axes = np.linalg.eigh(np.cov(normals.T))
    axis = axes[:, 0]
    aligned = abs(float(axis @ direction))
    return "hole" if aligned >= math.cos(math.radians(25.0)) else "cross_hole"


def _step_record(outer, low, high, area2):
    quad = outer[0]
    raw = abs(area2(quad))
    try:
        _, segments, snapped, change = snap_contour(quad)
    except Exception:
        segments, snapped, change = [], False, 0.0
    return {
        "from_mm": round(float(low), 3),
        "to_mm": round(float(high), 3),
        "area_mm2": round(float(raw), 2),
        "lines": int(sum(seg[0] == "line" for seg in segments)),
        "arcs": int(sum(seg[0] == "arc" for seg in segments)),
        "snapped": bool(snapped),
        "area_change": round(float(change), 4),
    }


def _section(mesh, mesh_plane, loops_fn, direction, height, origin_u, origin_v, key):
    segments = mesh_plane(mesh, direction, direction * float(height))
    if len(segments) == 0:
        return []
    loops, broken = loops_fn(np.asarray(segments), key)
    if broken:
        return None
    framed = []
    for loop in loops:
        quad = np.c_[(loop - direction * height) @ origin_u, (loop - direction * height) @ origin_v]
        if len(quad) >= 3 and abs(_shoelace(quad)) > 0.5:
            framed.append((quad, loop))
    return framed


def _outer(loops, area2):
    if not loops:
        return None
    return max(loops, key=lambda item: abs(area2(item[0])))


def _circularity(quad):
    centre = np.asarray(quad, float).mean(0)
    radii = np.linalg.norm(np.asarray(quad, float) - centre, axis=1)
    mean = float(radii.mean())
    if mean < 1e-6:
        return 1.0
    return float(radii.std() / mean)


def _loop_radius(quad):
    centre = np.asarray(quad, float).mean(0)
    return float(np.linalg.norm(np.asarray(quad, float) - centre, axis=1).mean())


def _cluster(values, tol):
    groups = []
    for value in values:
        if groups and abs(value - groups[-1][-1]) / max(groups[-1][-1], 1e-6) <= tol:
            groups[-1].append(value)
        else:
            groups.append([value])
    return groups


def _frame(direction):
    helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    origin_u = np.cross(direction, helper)
    origin_u = origin_u / np.linalg.norm(origin_u)
    origin_v = np.cross(direction, origin_u)
    return origin_u, origin_v


def _shoelace(quad):
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _segment_area(quad, segments):
    """Shoelace of the snapped contour. Arcs are sampled so a bad circle is visible as an area change."""
    from .extrude import _circle
    points = []
    n = len(quad)
    for seg in segments:
        if seg[0] == "line":
            points.append(quad[seg[1] % n])
        else:
            i0, im, i1 = seg[1] % n, seg[2] % n, seg[3] % n
            centre, radius = _circle(quad[[i0, im, i1]])
            a0 = math.atan2(float(quad[i0, 1] - centre[1]), float(quad[i0, 0] - centre[0]))
            a1 = math.atan2(float(quad[i1, 1] - centre[1]), float(quad[i1, 0] - centre[0]))
            am = math.atan2(float(quad[im, 1] - centre[1]), float(quad[im, 0] - centre[0]))
            a1 = _angle_towards(a0, a1, am)
            for angle in np.linspace(a0, a1, 8, endpoint=False):
                points.append(centre + radius * np.array([math.cos(angle), math.sin(angle)]))
    if len(points) < 3:
        return _shoelace(quad)
    return abs(_shoelace(np.asarray(points, float)))


def build_prismatic(mesh, tol=0.5):
    """Solid from the plan. Raises PrismaticError with a clear message. Does not fall back itself."""
    if mesh is None or len(getattr(mesh, "vertices", [])) < 20:
        raise PrismaticError("prismatic build needs a mesh with vertices")
    chosen = _select(mesh)
    plan = plan_prismatic(mesh)
    if chosen is None or not plan["prismatic"]:
        raise PrismaticError(plan.get("error") or "This part is not prismatic: no stack of straight or drafted sections was found.")
    try:
        shape, kept, dropped, rms, within = _construct(mesh, chosen, float(tol))
    except PrismaticError:
        raise
    except Exception as exc:
        raise PrismaticError(f"prismatic solid failed: {type(exc).__name__}: {exc}") from exc
    volume = _volume(shape)
    mesh_volume = float(getattr(mesh, "volume", 0.0) or 0.0)
    if volume <= 0 or not _valid_solid(shape):
        raise PrismaticError("prismatic solid is not one valid solid")
    error_pct = None if abs(mesh_volume) < 1e-6 else 100.0 * (volume - mesh_volume) / mesh_volume
    return PrismaticBuild(shape=shape, volume=volume, mesh_volume=mesh_volume,
                          volume_error_pct=None if error_pct is None else round(error_pct, 3),
                          pct_within_0_1_mm=None if within is None else round(100.0 * within, 2),
                          rms_mm=None if rms is None else round(rms, 4),
                          features_kept=kept, features_dropped=dropped)


class PrismaticBuild:
    """Pipeline-facing result. ``shape`` is the only field left out of the report."""

    def __init__(self, shape, volume, mesh_volume, volume_error_pct, pct_within_0_1_mm, rms_mm,
                 features_kept, features_dropped):
        self.ok = True
        self.method = "prismatic"
        self.shape = shape
        self.reason = ""
        self.volume = volume
        self.mesh_volume = mesh_volume
        self.volume_error_pct = volume_error_pct
        self.pct_within_0_1_mm = pct_within_0_1_mm
        self.rms_mm = rms_mm
        self.features_kept = list(features_kept)
        self.features_dropped = list(features_dropped)

    def to_json(self):
        return {k: v for k, v in self.__dict__.items() if k != "shape"}


def _crown_trim(steps):
    """True when the top section is smaller than the body, so the solid stops on that crown."""
    areas = [float(step.get("area_mm2") or 0.0) for step in steps or []]
    if len(areas) < 2 or max(areas) <= 0:
        return False
    return areas[-1] < 0.9 * max(areas)


def _end_samples(mesh, chosen):
    low_h, _low_loops, high_h, _high_loops = chosen["ends"]
    direction = chosen["direction"]
    origin_u, origin_v = chosen["frame"]
    span = (high_h - low_h) / 0.6
    start = low_h - 0.2 * span
    samples = []
    for height in (start + 0.08 * span, start + 0.92 * span):
        loops = _section_at(mesh, direction, height, origin_u, origin_v) or []
        if loops:
            samples.append((height, loops))
    return samples


def _select(mesh):
    best = None
    for direction in _candidate_axes(mesh):
        scored = _score_axis(mesh, direction)
        if scored is None:
            continue
        if best is None or scored["score"] > best["score"]:
            best = scored
    return best


def _construct(mesh, chosen, tol):
    direction = chosen["direction"]
    origin_u, origin_v = chosen["frame"]
    drafts = [item for item in chosen["features"] if item["kind"] == "draft"]
    kept, dropped = [], []
    if drafts:
        shape = _draft_solid(mesh, chosen, direction, origin_u, origin_v, tol, kept, dropped)
    else:
        shape = None
        for low, high, loops in chosen["slabs"]:
            outer = _outer(loops, _shoelace_abs)
            if outer is None:
                continue
            prism = _prism(outer[0], direction, origin_u, origin_v, low, high, tol)
            shape = prism if shape is None else _boolean("fuse", shape, prism)
            if shape is None:
                raise PrismaticError(f"could not fuse the section from {low:.2f} to {high:.2f} mm")
        if shape is None:
            raise PrismaticError("no section prism could be built")
        kept.append("step")
        shape = _optional_cuts(mesh, shape, chosen, direction, origin_u, origin_v, tol, kept, dropped)
        if any(item["kind"] == "slanted_face" for item in chosen["features"]):
            tapered = _loft_pair(_end_samples(mesh, chosen), direction, origin_u, origin_v, tol, which="outer")
            if tapered is not None and _better(mesh, tapered, shape):
                shape = tapered
                kept.append("slanted_face")
            else:
                dropped.append("slanted_face")
    rms, within = _deviation(mesh, shape)
    return shape, kept, dropped, rms, within


def _draft_solid(mesh, chosen, direction, origin_u, origin_v, tol, kept, dropped):
    low_h, low_loops, high_h, high_loops = chosen["ends"]
    span = (high_h - low_h) / 0.6
    start = low_h - 0.2 * span
    samples = []
    for height in (start + 0.04 * span, start + 0.96 * span):
        loops = _section_at(mesh, direction, height, origin_u, origin_v)
        if not loops:
            raise PrismaticError("drafted section is open, so no loft was built")
        samples.append((height, loops))
    outer = _loft_pair(samples, direction, origin_u, origin_v, tol, which="outer")
    straight = _prism(max(samples[0][1], key=lambda item: abs(_shoelace(item[0])))[0],
                      direction, origin_u, origin_v, samples[0][0], samples[1][0], tol)
    if outer is not None and _better(mesh, outer, straight):
        shape = outer
        kept.append("draft")
    else:
        shape = straight
        kept.append("step")
        dropped.append("draft")
    inner = _loft_pair(samples, direction, origin_u, origin_v, tol, which="inner")
    if inner is not None:
        cut = _boolean("cut", shape, inner)
        if cut is not None and _better(mesh, cut, shape):
            shape = cut
            kept.append("draft")
        else:
            dropped.append("draft")
    return shape


def _optional_cuts(mesh, shape, chosen, direction, origin_u, origin_v, tol, kept, dropped):
    for low, high, loops in chosen["slabs"]:
        areas = [abs(_shoelace(loop[0])) for loop in loops]
        if not areas:
            continue
        outer_i = int(np.argmax(areas))
        outer_area = areas[outer_i]
        for index, (quad, points) in enumerate(loops):
            if index == outer_i:
                continue
            kind, op = _optional_kind(quad, points, loops, index, outer_area, mesh, direction)
            if kind is None:
                continue
            tool = _prism(quad, direction, origin_u, origin_v, low, high, tol)
            if kind == "cross_hole":
                tool = _cross_cylinder(points, mesh, direction) or tool
            trial = _boolean(op, shape, tool)
            if trial is not None and _better(mesh, trial, shape):
                shape = trial
                kept.append(kind)
            else:
                dropped.append(kind)
    return shape


def _optional_kind(quad, points, loops, index, outer_area, mesh, direction):
    from .extrude import _inside
    area = abs(_shoelace(quad))
    centre = quad.mean(0)
    depth = sum(_inside(centre, loops[j][0]) for j in range(len(loops)) if j != index)
    circular = _circularity(quad) <= CIRC_MAX
    if circular and depth % 2 == 1:
        return (_hole_kind(mesh, points, direction), "cut")
    if circular and depth % 2 == 0:
        return ("boss", "fuse")
    if (not circular) and depth % 2 == 1 and area > 0.25 * outer_area:
        return ("pocket", "cut")
    if 8.0 <= area <= 40.0 and _circularity(quad) <= 0.2:
        return ("cross_hole", "cut")
    return None, None


def _cross_cylinder(points, mesh, direction):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from scipy.spatial import cKDTree
    points = np.asarray(points, float)
    tree = cKDTree(np.asarray(mesh.vertices, float))
    near = set()
    for batch in tree.query_ball_point(points[:: max(1, len(points) // 20)], r=1.8):
        near.update(batch)
    if len(near) < 8:
        return None
    normals = np.asarray(mesh.vertex_normals, float)[list(near)]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    _, axes = np.linalg.eigh(np.cov(normals.T))
    axis = axes[:, 0]
    if abs(float(axis @ direction)) >= math.cos(math.radians(25.0)):
        return None
    centre = points.mean(0)
    radial = points - centre
    radial = radial - np.outer(radial @ axis, axis)
    radius = float(np.linalg.norm(radial, axis=1).mean())
    if radius < 0.4:
        return None
    length = float(np.linalg.norm(mesh.extents)) + 4.0
    origin = centre - axis * (0.5 * length)
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, axis))), radius, length).Shape()


def _loft_pair(samples, direction, origin_u, origin_v, tol, which):
    wires = []
    for height, loops in samples:
        pick = _pick_loop(loops, which)
        if pick is None:
            return None
        wire = _wire_on_plane(pick, direction, origin_u, origin_v, height, tol)
        if wire is None:
            return None
        wires.append(wire)
    if len(wires) != 2:
        return None
    try:
        from .loft import _thru
        return _thru(wires, tol)
    except Exception:
        return None


def _pick_loop(loops, which):
    if not loops:
        return None
    ranked = sorted(loops, key=lambda item: abs(_shoelace(item[0])), reverse=True)
    if which == "outer":
        return ranked[0][0]
    circular = [item for item in ranked[1:] if _circularity(item[0]) <= CIRC_MAX]
    return circular[0][0] if circular else None


def _prism(quad, direction, origin_u, origin_v, low, high, tol):
    for candidate in (quad, np.asarray(quad)[::-1]):
        shape = _prism_once(candidate, direction, origin_u, origin_v, low, high, tol)
        if shape is not None:
            return shape
    raise PrismaticError(f"section sketch from {low:.2f} to {high:.2f} mm did not become a prism")


def _prism_once(quad, direction, origin_u, origin_v, low, high, tol):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec
    from .extrude import _wire
    try:
        simplified, segments, _snapped, _change = snap_contour(quad, tol)
    except Exception:
        return None
    origin = direction * float(low)
    points = origin + simplified[:, :1] * origin_u + simplified[:, 1:2] * origin_v
    wire = _wire(points, segments)
    if wire is None:
        return None
    face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, direction))), wire, True)
    if not face.IsDone():
        return None
    made = BRepPrimAPI_MakePrism(face.Face(), gp_Vec(*map(float, direction * (float(high) - float(low)))))
    if not made.IsDone():
        return None
    return made.Shape()


def _wire_on_plane(quad, direction, origin_u, origin_v, height, tol):
    from .extrude import _wire
    try:
        simplified, segments, _snapped, _change = snap_contour(quad, tol)
    except Exception:
        return None
    origin = direction * float(height)
    points = origin + simplified[:, :1] * origin_u + simplified[:, 1:2] * origin_v
    return _wire(points, segments)


def _section_at(mesh, direction, height, origin_u, origin_v):
    from trimesh.intersections import mesh_plane
    from .extrude import _loops
    extent = float(np.linalg.norm(mesh.extents))
    return _section(mesh, mesh_plane, _loops, direction, height, origin_u, origin_v, max(0.05, 0.002 * extent))


def _boolean(op, base, tool):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    if base is None or tool is None:
        return None
    algo = BRepAlgoAPI_Fuse if op == "fuse" else BRepAlgoAPI_Cut
    made = algo(base, tool)
    made.SetFuzzyValue(1e-4)
    made.Build()
    if not made.IsDone():
        return None
    shape = made.Shape()
    return shape if _valid_solid(shape) else None


def _better(mesh, candidate, current):
    if candidate is None:
        return False
    new, _ = _deviation(mesh, candidate)
    old, _ = _deviation(mesh, current)
    return new + 1e-4 < old


def _deviation(mesh, shape):
    from trimesh.proximity import closest_point
    from .occ_util import shape_to_trimesh
    solid = shape_to_trimesh(shape, lin=0.6, ang=0.5)
    if solid is None or len(getattr(solid, "faces", [])) == 0:
        return 1e6, 0.0
    points = np.asarray(mesh.vertices, float)
    if len(points) > 400:
        points = points[:: max(1, len(points) // 400)]
    _closest, dist, _face = closest_point(solid, points)
    dist = np.asarray(dist, float)
    return float(np.sqrt(np.mean(dist * dist))), float(np.mean(dist <= 0.1))


def _valid_solid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    if shape is None:
        return False
    try:
        if not BRepCheck_Analyzer(shape).IsValid():
            return False
    except Exception:
        return False
    count = 0
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        count += 1
        explorer.Next()
    return count == 1


def _volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def _shoelace_abs(quad):
    return abs(_shoelace(quad))


def _angle_towards(start, end, middle):
    def wrap(delta):
        return (delta + math.pi) % (2 * math.pi) - math.pi
    if wrap(middle - start) * wrap(end - start) < 0:
        end = start + wrap(end - start) - math.copysign(2 * math.pi, wrap(end - start) or 1.0)
    else:
        end = start + wrap(end - start)
    return end
