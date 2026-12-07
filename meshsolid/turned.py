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
    if score > 0.06:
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


def _radial_samples(vertices, origin, direction):
    axial = (vertices - origin) @ direction
    radial = vertices - origin - axial[:, None] * direction
    radius = np.linalg.norm(radial, axis=1)
    order = np.argsort(axial)
    axial, radius = axial[order], radius[order]
    if len(axial) < 30:
        return 1.0, (axial, radius)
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
    return score, (axial, radius)


def _profile_from_caps(samples):
    """Corners of the half-section. Rings of the scan fix the stations; the side radius is the smaller one."""
    axial, radius = samples
    z_key = np.round(axial, 2)
    stations = []
    for value in sorted(set(z_key.tolist())):
        band = radius[np.abs(z_key - value) < 0.011]
        if len(band) < 8 or float(band.max()) < 0.5:
            continue
        stations.append((float(value), float(band.max())))
    if len(stations) < 2:
        return _outer_profile(samples)
    points_z, points_r = [], []
    for (z0, r0), (z1, r1) in zip(stations, stations[1:]):
        between = radius[(axial > z0 + 0.02) & (axial < z1 - 0.02)]
        side = float(between.max()) if len(between) else float(min(r0, r1))
        points_z.extend((z0, z1))
        points_r.extend((side, side))
        groove = _groove(axial, radius, z0, z1, side)
        if groove[0]:
            points_z.extend(groove[0])
            points_r.extend(groove[1])
    order = np.argsort(points_z, kind="mergesort")
    return np.asarray(points_z)[order], np.asarray(points_r)[order]


def _groove(axial, radius, z0, z1, side):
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
    axial, radius = samples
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
