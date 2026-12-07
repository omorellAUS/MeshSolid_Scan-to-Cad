"""Backface balance ring: the outer annulus of an impeller's back face.

The ring is disregarded. It is not fitted and not cut. Metrology lists it on
its own line and does not count it in the 5 % exclusion cap.

The width is provisional in the sense that 30 mm is the default Olly asked for.
The detector does not invent a plane when the part is not axisymmetric.
"""
from __future__ import annotations

import numpy as np

DEFAULT_BACKFACE_RING_MM = 30.0
RING_RADIUS_FRACTION = 0.25


def scaled_ring_width(outer_radius_mm, cap_mm=DEFAULT_BACKFACE_RING_MM, fraction=RING_RADIUS_FRACTION):
    """Default width: min(30 mm, a quarter of the outer radius), so a small part is not eaten."""
    try:
        outer = float(outer_radius_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"outer radius must be a number of mm, got {outer_radius_mm!r}") from exc
    if not np.isfinite(outer) or outer <= 0:
        raise ValueError(f"outer radius must be positive, got {outer_radius_mm!r}")
    return float(min(float(cap_mm), fraction * outer))


class BackfaceRingError(ValueError):
    """The part has no axisymmetric back face, so the ring cannot be applied."""


def _public(ring):
    """JSON-safe view. The vertex mask stays off the report."""
    return {k: ring[k] for k in (
        "width_mm", "width_source", "radius_outer_mm", "radius_inner_mm", "z_mm", "n_points",
        "axis_point", "axis_dir", "counted_against", "line")}


def detect_backface_ring(vertices, axis_point, axis_dir, width_mm=DEFAULT_BACKFACE_RING_MM, normals=None):
    """Annulus on the back face from the outer edge inward by ``width_mm``.

    ``vertices`` are scan (or solid) points in millimetres. ``normals``, when
    given, must match them. Without normals the axial end slab is used, which
    is less sure and still refuses a part that is not a disc about the axis.
    """
    width = None
    if width_mm is not None:
        try:
            width = float(width_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"backface ring width must be a positive number of mm, got {width_mm!r}") from exc
        if not np.isfinite(width) or width <= 0:
            raise ValueError(f"backface ring width must be a positive number of mm, got {width_mm!r}")
    V = np.asarray(vertices, float)
    if V.ndim != 2 or V.shape[1] != 3 or V.shape[0] < 20:
        raise BackfaceRingError("no axisymmetric backface: the mesh does not have enough vertices")
    u = np.asarray(axis_dir, float).reshape(-1)
    if u.size != 3 or not np.isfinite(u).all() or float(np.linalg.norm(u)) < 1e-9:
        raise BackfaceRingError("no axisymmetric backface: the rotation axis is missing")
    u = u / float(np.linalg.norm(u))
    origin = np.asarray(axis_point, float).reshape(3)
    z = (V - origin) @ u
    radial = V - origin - z[:, None] * u
    radius = np.linalg.norm(radial, axis=1)
    R = float(np.percentile(radius, 98))
    if not np.isfinite(R) or R < 5.0:
        raise BackfaceRingError("no axisymmetric backface: the part is too small for an outer ring")
    if normals is None:
        axial = np.ones(len(V), bool)
    else:
        N = np.asarray(normals, float)
        if N.shape != V.shape:
            raise ValueError(f"backface ring normals have shape {N.shape}, vertices have shape {V.shape}")
        axial = np.abs(N @ u) > 0.85
    if int(axial.sum()) < 30:
        raise BackfaceRingError("no axisymmetric backface: not enough vertices face along the axis")
    outer = axial & (radius >= 0.65 * R)
    if int(outer.sum()) < 12:
        raise BackfaceRingError("no axisymmetric backface: the outer annulus has no axial face")
    z_outer = z[outer]
    zlo, zhi = float(np.percentile(z, 5)), float(np.percentile(z, 95))
    mid = 0.5 * (zlo + zhi)
    if float(np.median(z_outer)) >= mid:
        z_back = float(np.percentile(z_outer, 90))
    else:
        z_back = float(np.percentile(z_outer, 10))
    slab = max(1.0, 0.04 * max(zhi - zlo, 1.0))
    on_plane = axial & (np.abs(z - z_back) <= slab)
    if int(on_plane.sum()) < 20:
        raise BackfaceRingError("no axisymmetric backface: the end plane is not a face")
    r_outer = float(np.percentile(radius[on_plane], 98))
    if width is None:
        width = scaled_ring_width(r_outer)
        width_source = (f"min({DEFAULT_BACKFACE_RING_MM:g} mm, {RING_RADIUS_FRACTION:g} x outer radius "
                        f"{r_outer:.1f} mm)")
    else:
        width_source = "explicit"
    r_inner = max(0.0, r_outer - width)
    ring = on_plane & (radius >= r_inner - 1e-6) & (radius <= r_outer + 0.5)
    if int(ring.sum()) < 8:
        raise BackfaceRingError(
            f"no axisymmetric backface ring: a width of {width:g} mm did not cover the outer annulus")
    # The outer face has to go most of the way around the axis.
    e1 = np.cross(u, np.array([1.0, 0.0, 0.0]))
    if float(np.linalg.norm(e1)) < 0.1:
        e1 = np.cross(u, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    ang = np.arctan2(radial[ring] @ e2, radial[ring] @ e1)
    hist, _ = np.histogram(ang, bins=12, range=(-np.pi, np.pi))
    if int((hist > 0).sum()) < 8:
        raise BackfaceRingError("no axisymmetric backface: the outer face does not go around the axis")
    n = int(ring.sum())
    line = (f"backface balance ring: {n} points, {r_inner:.1f}–{r_outer:.1f} mm radius, "
            f"width {width:g} mm; not fitted or cut; not counted in the 5 % exclusion cap")
    out = {
        "mask": ring,
        "width_mm": width,
        "width_source": width_source,
        "radius_outer_mm": round(r_outer, 3),
        "radius_inner_mm": round(r_inner, 3),
        "z_mm": round(z_back, 3),
        "n_points": n,
        "axis_point": [round(float(x), 4) for x in origin],
        "axis_dir": [round(float(x), 6) for x in u],
        "counted_against": "not the 5 % exclusion cap",
        "line": line,
    }
    out["public"] = _public(out)
    return out
