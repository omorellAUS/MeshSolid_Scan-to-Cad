"""Turned parts from the scan's own axial section.

``auto`` does not call this. ``--builder turned`` does. A part that is not
axisymmetric raises TurnedError so the pipeline can fall back.
"""
from __future__ import annotations

import math

import numpy as np

from .prismatic import accept_snap

AREA_LIMIT = 0.05


class TurnedError(ValueError):
    """The turned builder cannot make this solid. The message is safe to show."""


def section_of(mesh):
    """Axis and the scan's outer half-section. No solid is built."""
    if mesh is None or len(getattr(mesh, "vertices", [])) < 30:
        raise TurnedError("turned section needs a mesh with vertices")
    vertices = np.asarray(mesh.vertices, float)
    origin = vertices.mean(0)
    best = None
    _, axes = np.linalg.eigh(np.cov(vertices.T))
    for column in range(3):
        direction = axes[:, column]
        direction = direction / np.linalg.norm(direction)
        score, samples = _radial_samples(vertices, origin, direction)
        if best is None or score < best[0]:
            best = (score, direction, samples)
    score, direction, samples = best
    refined_origin, refined_direction = _refine_axis(vertices, origin, direction)
    refined_score, refined_samples = _radial_samples(vertices, refined_origin, refined_direction)
    if refined_score <= score:
        origin, direction, score, samples = refined_origin, refined_direction, refined_score, refined_samples
    if score > 0.07:
        raise TurnedError(
            "This part is not axisymmetric: the section radius varies around the axis. "
            "The existing auto path will be used.")
    z_vals, radii = _profile_from_caps(samples)
    if len(z_vals) < 2:
        raise TurnedError("the axial section does not have enough slices to revolve")
    snapped, did_snap, change = snap_profile(z_vals, radii)
    return {
        "axis_point": [round(float(x), 4) for x in origin],
        "axis_dir": [round(float(x), 6) for x in direction],
        "roundness": round(float(score), 4),
        "section": [{"z_mm": round(float(z), 4), "r_mm": round(float(r), 4)} for z, r in snapped],
        "snapped": bool(did_snap),
        "area_change": round(float(change), 4),
        "_origin": origin,
        "_direction": direction,
        "_profile": snapped,
    }


def snap_profile(z_vals, radii, tol_mm=0.05):
    """Collapse collinear runs. A snap that moves the section area by more than 5% is refused."""
    raw = list(zip(np.asarray(z_vals, float), np.asarray(radii, float)))
    if len(raw) < 2:
        raise TurnedError("a turned section needs at least two slices")
    kept = [raw[0]]
    for point in raw[1:]:
        if len(kept) < 2:
            kept.append(point)
            continue
        if _off_line(kept[-2], kept[-1], point) <= tol_mm:
            kept[-1] = point
        else:
            kept.append(point)
    raw_area = _profile_area(raw)
    snapped_area = _profile_area(kept)
    if not accept_snap(raw_area, snapped_area, AREA_LIMIT):
        return raw, False, abs(snapped_area - raw_area) / raw_area if raw_area else 0.0
    change = abs(snapped_area - raw_area) / raw_area if raw_area else 0.0
    return kept, True, change


def build_turned(mesh, fillets="off"):
    """Revolve the section, then keep a keyway, cross hole, or flat only when it lowers deviation."""
    section = section_of(mesh)
    shape = revolve_section(section)
    kept, dropped = [], []
    for feature in _detect_features(mesh, section):
        tool = _feature_tool(section, feature)
        if tool is None:
            feature["status"] = "skipped"
            feature["reason"] = "could not build the cutter"
            dropped.append(feature)
            continue
        trial = _cut(shape, tool)
        if trial is not None and _lower_deviation(mesh, trial, shape):
            shape = trial
            feature["status"] = "kept"
            kept.append(feature)
        else:
            feature["status"] = "dropped"
            feature["reason"] = "deviation did not fall"
            dropped.append(feature)
    if fillets == "ladder":
        from .fillet_ladder import apply_ladder
        filleted, fillet_report = apply_ladder(shape, mesh, "ladder")
        if filleted is not None:
            shape = filleted
        section["fillets"] = fillet_report
    if not _one_solid(shape):
        raise TurnedError("turned features left the solid invalid; the revolve was not replaced")
    return shape, {"section": _public_section(section), "features_kept": kept, "features_dropped": dropped,
                   "fillets": section.get("fillets")}


def _public_section(section):
    return {key: value for key, value in section.items() if not key.startswith("_")}


def _detect_features(mesh, section):
    origin = section["_origin"]
    direction = section["_direction"]
    vertices = np.asarray(mesh.vertices, float)
    axial = (vertices - origin) @ direction
    radial_vec = vertices - origin - axial[:, None] * direction
    radius = np.linalg.norm(radial_vec, axis=1)
    helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    axis_x = np.cross(direction, helper)
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = np.cross(direction, axis_x)
    theta = np.arctan2(radial_vec @ axis_y, radial_vec @ axis_x)
    outer = _outer_at(axial, section["_profile"])
    deficit = outer - radius
    features = []
    keyway = _keyway(axial, theta, radius, deficit)
    if keyway:
        features.append(keyway)
    hole = _cross_hole(vertices, origin, direction, axial, radius, outer, theta, keyway)
    if hole:
        features.append(hole)
    flats = _flats(axial, theta, radius, outer, direction, axis_x, axis_y)
    features.extend(flats)
    return features


def _outer_at(axial, profile):
    z_vals = np.array([row[0] for row in profile])
    radii = np.array([row[1] for row in profile])
    order = np.argsort(z_vals)
    return np.interp(axial, z_vals[order], radii[order])


def _keyway(axial, theta, radius, deficit):
    mask = deficit > 0.4
    if int(mask.sum()) < 4:
        return None
    angles = theta[mask]
    centre = float(np.angle(np.exp(1j * angles).mean()))
    delta = (angles - centre + np.pi) % (2 * np.pi) - np.pi
    tight = np.abs(delta) < np.radians(35)
    if int(tight.sum()) < 4:
        return None
    chosen = np.where(mask)[0][tight]
    depth = float(np.median(deficit[chosen]))
    if depth < 0.4:
        return None
    length = float(axial[chosen].max() - axial[chosen].min())
    if length < 2.0:
        return None
    width = float(2.0 * np.median(radius[chosen] + deficit[chosen]) * np.sin(np.max(np.abs(delta[tight]))))
    return {"kind": "keyway", "width_mm": round(width, 3), "depth_mm": round(depth, 3),
            "length_mm": round(length, 3), "z_mm": round(float(np.median(axial[chosen])), 3),
            "angle_rad": centre}


def _cross_hole(vertices, origin, direction, axial, radius, outer, theta, keyway):
    """The hole mouth is a local circle on the outer surface, which is what a coarse scan shows."""
    rim = np.abs(radius - outer) < 0.45
    if keyway is not None:
        delta = (theta - keyway["angle_rad"] + np.pi) % (2 * np.pi) - np.pi
        in_length = np.abs(axial - keyway["z_mm"]) < 0.5 * keyway["length_mm"] + 1.0
        rim = rim & ~(in_length & (np.abs(delta) < np.radians(40)))
    # End rings are the whole circumference, not a hole.
    if len(axial):
        rim = rim & (axial > float(axial.min()) + 1.0) & (axial < float(axial.max()) - 1.0)
    indexes = np.where(rim)[0]
    if len(indexes) < 12:
        return None
    order = indexes[np.argsort(axial[indexes])]
    start = 0
    best = None
    for index in range(1, len(order) + 1):
        if index < len(order) and axial[order[index]] - axial[order[index - 1]] <= 3.0:
            continue
        cluster = order[start:index]
        start = index
        if len(cluster) < 12:
            continue
        found = _fit_hole_cluster(vertices[cluster], origin, direction)
        if found is not None and (best is None or found["radius_mm"] < best["radius_mm"]):
            best = found
    return best


def _fit_hole_cluster(points, origin, direction):
    centred = points - points.mean(0)
    _, axes = np.linalg.eigh(np.cov(centred.T))
    hole_axis = axes[:, 2]
    if abs(float(hole_axis @ direction)) > 0.5:
        return None
    plane_u = np.cross(hole_axis, direction)
    norm = float(np.linalg.norm(plane_u))
    if norm < 1e-6:
        return None
    plane_u /= norm
    plane_v = np.cross(hole_axis, plane_u)
    quad = np.c_[(points - origin) @ plane_u, (points - origin) @ plane_v]
    x, y = quad[:, 0], quad[:, 1]
    matrix = np.c_[2 * x, 2 * y, np.ones(len(quad))]
    coef, *_ = np.linalg.lstsq(matrix, x * x + y * y, rcond=None)
    centre = coef[:2]
    hole_r = float(np.sqrt(max(coef[2] + centre @ centre, 0.0)))
    residual = float(np.abs(np.linalg.norm(quad - centre, axis=1) - hole_r).mean())
    if not (0.5 <= hole_r <= 8.0) or residual > 0.25 * hole_r:
        return None
    centre_3d = origin + centre[0] * plane_u + centre[1] * plane_v
    along = float((centre_3d - origin) @ direction)
    return {"kind": "cross_hole", "radius_mm": round(hole_r, 3), "z_mm": round(along, 3),
            "axis": [round(float(v), 6) for v in hole_axis],
            "centre": [round(float(v), 4) for v in centre_3d],
            "through": True}


def _flats(axial, theta, radius, outer, direction, axis_x, axis_y):
    mask = (outer - radius) > 0.3
    if int(mask.sum()) < 8:
        return []
    # A flat is a wide patch whose radius falls as cos(theta - theta0).
    angles = theta[mask]
    centre = float(np.angle(np.exp(1j * angles).mean()))
    delta = np.abs((angles - centre + np.pi) % (2 * np.pi) - np.pi)
    if float(np.percentile(delta, 90)) < np.radians(25):
        return []
    depth = float(np.median((outer - radius)[mask]))
    opening = float(np.median(outer[mask]))
    return [{"kind": "flats", "depth_mm": round(depth, 3), "across_mm": round(2 * (opening - depth), 3),
             "angle_rad": centre, "z0_mm": round(float(axial[mask].min()), 3),
             "z1_mm": round(float(axial[mask].max()), 3)}]


def _feature_tool(section, feature):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    origin = section["_origin"]
    direction = section["_direction"]
    helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    axis_x = np.cross(direction, helper)
    axis_x /= np.linalg.norm(axis_x)
    axis_y = np.cross(direction, axis_x)
    kind = feature["kind"]
    if kind == "keyway":
        angle = feature["angle_rad"]
        radial = math.cos(angle) * axis_x + math.sin(angle) * axis_y
        centre = origin + direction * feature["z_mm"] + radial * (feature["depth_mm"] + 2.0)
        return _box_at(centre, radial, direction, feature["width_mm"], feature["depth_mm"] + 4.0, feature["length_mm"] + 1.0)
    if kind == "cross_hole":
        axis = np.asarray(feature["axis"], float)
        centre = np.asarray(feature["centre"], float)
        length = 80.0
        start = centre - axis * (0.5 * length)
        return BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(*map(float, start)), gp_Dir(*map(float, axis))),
            float(feature["radius_mm"]), length).Shape()
    if kind == "flats":
        angle = feature["angle_rad"]
        radial = math.cos(angle) * axis_x + math.sin(angle) * axis_y
        half = 0.5 * feature["across_mm"]
        centre = origin + direction * (0.5 * (feature["z0_mm"] + feature["z1_mm"])) + radial * (half + 15.0)
        return _box_at(centre, radial, direction, 40.0, 30.0, feature["z1_mm"] - feature["z0_mm"] + 2.0)
    return None


def _box_at(centre, normal, length_dir, width, depth, length):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    length_dir = np.asarray(length_dir, float)
    length_dir = length_dir / np.linalg.norm(length_dir)
    width_dir = np.cross(normal, length_dir)
    corner = (np.asarray(centre, float) - width_dir * (0.5 * width) - length_dir * (0.5 * length)
              - normal * (0.5 * depth))
    axes = gp_Ax2(gp_Pnt(*map(float, corner)), gp_Dir(*map(float, normal)), gp_Dir(*map(float, width_dir)))
    return BRepPrimAPI_MakeBox(axes, float(depth), float(width), float(length)).Shape()


def _cut(shape, tool):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    made = BRepAlgoAPI_Cut(shape, tool)
    made.Build()
    if not made.IsDone():
        return None
    result = made.Shape()
    return result if _one_solid(result) else None


def _lower_deviation(mesh, candidate, current):
    from .prismatic import _deviation
    new, _within = _deviation(mesh, candidate)
    old, _within_old = _deviation(mesh, current)
    return new + 1e-4 < old


def revolve_section(section):
    """Revolve the snapped half-section into one solid."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    origin = np.asarray(section["_origin"], float)
    direction = np.asarray(section["_direction"], float)
    direction = direction / np.linalg.norm(direction)
    helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    radial = np.cross(direction, helper)
    radial = radial / np.linalg.norm(radial)
    profile = section["_profile"]
    polygon = BRepBuilderAPI_MakePolygon()
    start = origin + direction * float(profile[0][0])
    polygon.Add(gp_Pnt(*map(float, start)))
    for z_val, radius in profile:
        point = origin + direction * float(z_val) + radial * max(float(radius), 0.0)
        polygon.Add(gp_Pnt(*map(float, point)))
    end = origin + direction * float(profile[-1][0])
    polygon.Add(gp_Pnt(*map(float, end)))
    polygon.Close()
    if not polygon.IsDone():
        raise TurnedError("the axial section did not close into a wire")
    face = BRepBuilderAPI_MakeFace(polygon.Wire())
    if not face.IsDone():
        raise TurnedError("the axial section did not become a face")
    spun = BRepPrimAPI_MakeRevol(face.Face(), gp_Ax1(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, direction))))
    if not spun.IsDone():
        raise TurnedError("the revolve did not finish")
    shape = spun.Shape()
    if not _one_solid(shape):
        raise TurnedError("the revolve is not one valid solid")
    return shape


def _refine_axis(vertices, origin, direction):
    """Axis through the circle centres of the two ends, so a side feature does not tilt it."""
    direction = np.asarray(direction, float)
    direction = direction / np.linalg.norm(direction)
    axial = (vertices - np.asarray(origin, float)) @ direction
    low = vertices[axial <= np.percentile(axial, 25)]
    high = vertices[axial >= np.percentile(axial, 75)]

    def centre(points):
        helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis_u = np.cross(direction, helper)
        axis_u = axis_u / np.linalg.norm(axis_u)
        axis_v = np.cross(direction, axis_u)
        relative = points - points.mean(0)
        quad = np.c_[relative @ axis_u, relative @ axis_v]
        x, y = quad[:, 0], quad[:, 1]
        matrix = np.c_[2 * x, 2 * y, np.ones(len(quad))]
        coef, *_ = np.linalg.lstsq(matrix, x * x + y * y, rcond=None)
        return points.mean(0) + coef[0] * axis_u + coef[1] * axis_v

    if len(low) < 8 or len(high) < 8:
        return np.asarray(origin, float), direction
    start, end = centre(low), centre(high)
    new_direction = end - start
    if float(np.linalg.norm(new_direction)) < 1.0:
        return start, direction
    new_direction = new_direction / np.linalg.norm(new_direction)
    return start, new_direction


def _radial_samples(vertices, origin, direction):
    axial = (vertices - origin) @ direction
    radial = vertices - origin - axial[:, None] * direction
    radius = np.linalg.norm(radial, axis=1)
    helper = np.array([1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
    axis_x = np.cross(direction, helper)
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = np.cross(direction, axis_x)
    theta = np.arctan2(radial @ axis_y, radial @ axis_x)
    order = np.argsort(axial)
    axial, radius, theta = axial[order], radius[order], theta[order]
    ordered = vertices[order]
    if len(axial) < 30:
        return 1.0, (axial, radius, theta, ordered)
    cuts = np.linspace(axial[0], axial[-1], 12)
    spreads = []
    for low, high in zip(cuts[:-1], cuts[1:]):
        band = radius[(axial >= low) & (axial < high)]
        if len(band) < 8:
            continue
        outer = float(np.percentile(band, 98))
        if outer < 0.5:
            continue
        spreads.append(float(np.std(band) / outer))
    score = float(np.median(spreads)) if spreads else 1.0
    return score, (axial, radius, theta, ordered)


def _profile_from_caps(samples):
    """Corners of the half-section. Only full-circle rings become stations, so a keyway is not the profile."""
    axial, radius, theta, points = samples
    stations = []
    # A ring is one cluster. Rounding each vertex to 0.01 mm splits a slightly tilted
    # end ring into bins of one or two points, so the real circle never becomes a station.
    group_start = 0
    for index in range(1, len(axial) + 1):
        if index < len(axial) and axial[index] - axial[index - 1] <= 0.8:
            continue
        pick = slice(group_start, index)
        group_start = index
        band = radius[pick]
        if len(band) < 8 or float(band.max()) < 0.5:
            continue
        bins = np.floor((theta[pick] + np.pi) / (2 * np.pi) * 12).astype(int) % 12
        if len(set(bins.tolist())) < 8:
            continue
        # Circle fit in the ring's own plane. Distance-to-axis max() reads high when the
        # axis is tilted: the far side of the 7 mm journal was reported as 7.54 mm.
        stations.append((float(np.median(axial[pick])), _outer_circle_radius(points[pick])))
    if len(stations) < 2:
        return _outer_profile(samples)
    points_z, points_r = [], []
    for (z0, r0), (z1, r1) in zip(stations, stations[1:]):
        # A step takes the smaller of the two rings. Vertices between them are keyways,
        # holes and the shoulder face; they must not set the journal diameter.
        side = float(min(r0, r1))
        points_z.extend((z0, z1))
        points_r.extend((side, side))
        groove = _groove(axial, radius, z0, z1, side)
        if groove[0]:
            points_z.extend(groove[0])
            points_r.extend(groove[1])
    order = np.argsort(points_z, kind="mergesort")
    return np.asarray(points_z)[order], np.asarray(points_r)[order]


def _outer_circle_radius(points):
    """Radius of the outer circle in a station. An annular shoulder uses its outer ring."""
    pts = np.asarray(points, float)
    centre = pts.mean(0)
    _, axes = np.linalg.eigh(np.cov(pts - centre, rowvar=False))
    plane_u, plane_v = axes[:, 2], axes[:, 1]
    quad = np.c_[(pts - centre) @ plane_u, (pts - centre) @ plane_v]
    radial = np.linalg.norm(quad, axis=1)
    # An annular shoulder (r from 7 to 10) is not one circle. Keep its outer ring.
    if float(radial.max() - np.percentile(radial, 10)) > 0.5:
        quad = quad[radial >= np.percentile(radial, 80)]
        if len(quad) < 4:
            return float(radial.max())
    x, y = quad[:, 0], quad[:, 1]
    matrix = np.c_[2 * x, 2 * y, np.ones(len(quad))]
    coef, *_ = np.linalg.lstsq(matrix, x * x + y * y, rcond=None)
    circle = coef[:2]
    return float(np.sqrt(max(coef[2] + circle @ circle, 0.0)))


def _groove(axial, radius, z0, z1, side, theta=None):
    """A full-ring dip between two shoulders. Empty when the side stays at one radius."""
    band = (axial > z0 + 0.02) & (axial < z1 - 0.02)
    if band.sum() < 8 or side < 0.5:
        return [], []
    z_key = np.round(axial[band], 2)
    dips = []
    for value in sorted(set(z_key.tolist())):
        local = radius[band][np.abs(z_key - value) < 0.011]
        if len(local) < 4:
            continue
        if float(np.percentile(local, 90)) < side - 0.3:
            dips.append((float(value), float(np.percentile(local, 90))))
    if len(dips) < 2:
        return [], []
    return [dips[0][0], dips[-1][0]], [dips[0][1], dips[-1][1]]


def _outer_profile(samples, bin_mm=0.4):
    axial, radius = samples[0], samples[1]
    z0, z1 = float(axial[0]), float(axial[-1])
    edges = np.arange(z0, z1 + bin_mm, bin_mm)
    z_out, r_out = [], []
    for low, high in zip(edges[:-1], edges[1:]):
        band = radius[(axial >= low) & (axial < high)]
        if len(band) < 3:
            continue
        z_out.append(0.5 * (low + high))
        r_out.append(float(np.percentile(band, 98)))
    return np.asarray(z_out), np.asarray(r_out)


def _off_line(a, b, c):
    a, b, c = (np.asarray(p, float) for p in (a, b, c))
    span = b - a
    length = float(np.linalg.norm(span))
    if length < 1e-9:
        return float(np.linalg.norm(c - a))
    return float(np.linalg.norm(np.cross(np.append(span, 0), np.append(c - a, 0))) / length)


def _profile_area(points):
    closed = [(points[0][0], 0.0), *points, (points[-1][0], 0.0)]
    x = np.array([p[0] for p in closed])
    y = np.array([p[1] for p in closed])
    return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _one_solid(shape):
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
