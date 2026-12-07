"""Concave fillet chains from a scan, then a radius ladder on a solid.

Detection does not build a fillet. The ladder never discards a valid solid:
a failed attempt is rolled back, and a fillet that cannot be built leaves the
original shape in place.
"""
from __future__ import annotations

import math

import numpy as np

SCALES = (1.0, 0.75, 0.5, 0.25)
GROUP_TIMEOUT_S = 12.0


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
    radius, residual, kind = _fit_radius(points, point, direction)
    low, high = radius_limits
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
    return radius, residual, "cylinder"


def _unique_chains(chains):
    kept = []
    for chain in chains:
        point = np.asarray(chain["axis_point"], float)
        if any(np.linalg.norm(point - np.asarray(other["axis_point"], float)) < 1.5 for other in kept):
            continue
        kept.append(chain)
    return kept
