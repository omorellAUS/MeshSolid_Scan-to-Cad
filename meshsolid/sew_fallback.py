"""2.1.2 Stage 2B: scatter-based trim tolerance, tight sew and quarantined planar-triangle fallback.

Standalone helpers (not wired into the pipeline in this change):

* compute_trim_tolerance derives the sew/trim tolerance from the per-region fit scatter.
* build_triangle_fallback_faces turns residual unfitted mesh triangles into exact planar B-Rep
  faces, but only when the Stage 2 quarantine gates pass (< 2% of total surface area and zero
  fallback triangles on primary datums or bores).  No convex-hull or approximate fallback is used.
* sew_with_fallback sews primary analytic/B-spline faces plus approved fallback triangles,
  promotes one closed shell to a solid, optionally mends < 0.01 mm micro-gaps, and validates with
  meshsolid.solid_check.assess_shape.
"""
from __future__ import annotations

import numpy as np

FORBIDDEN_FALLBACK_ZONES = frozenset({"datum", "bore", "primary_datum", "primary_bore"})
_FORBIDDEN_PREFIXES = ("datum", "bore", "primary_datum", "primary_bore")


def compute_trim_tolerance(region_rms_values, lo_mm=0.05, hi_mm=0.5):
    """Return 3 x median(fit sigma) clamped to [lo_mm, hi_mm]; lo_mm when no usable value."""
    lo, hi = float(lo_mm), float(hi_mm)
    vals = np.asarray([], dtype=float)
    if region_rms_values is not None:
        try:
            arr = np.asarray(list(region_rms_values), dtype=float).ravel()
        except (TypeError, ValueError):
            arr = np.asarray([], dtype=float)
        vals = arr[np.isfinite(arr) & (arr > 0.0)]
    if len(vals) == 0:
        return lo
    return float(np.clip(3.0 * float(np.median(vals)), lo, hi))


def _zone_forbidden(zone):
    z = str(zone).strip().lower()
    return z in FORBIDDEN_FALLBACK_ZONES or z.startswith(_FORBIDDEN_PREFIXES)


def _zone_of(zone_by_face, i):
    if zone_by_face is None:
        return "unclassified"
    try:
        if isinstance(zone_by_face, dict):
            z = zone_by_face.get(i, "unclassified")
        else:
            z = zone_by_face[i]
    except (IndexError, KeyError, TypeError):
        z = "unclassified"
    if z is None:
        return "unclassified"
    return str(z)


def _triangle_area(a, b, c):
    return 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))


def _planar_triangle_face(p0, p1, p2):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    poly = BRepBuilderAPI_MakePolygon(gp_Pnt(*[float(x) for x in p0]),
                                      gp_Pnt(*[float(x) for x in p1]),
                                      gp_Pnt(*[float(x) for x in p2]), True)
    if not poly.IsDone():
        return None
    mf = BRepBuilderAPI_MakeFace(poly.Wire(), True)
    if not mf.IsDone():
        return None
    return mf.Face()


def build_triangle_fallback_faces(vertices, faces, total_mesh_area, zone_by_face=None, max_area_frac=0.02):
    """Build exact planar B-Rep faces for residual mesh triangles if the quarantine gates pass.

    Returns (tri_faces, report).  When a gate fails, tri_faces is [] and report names the failing
    gate in gate_reason.
    """
    V = np.asarray(vertices, dtype=float).reshape(-1, 3)
    F = (np.asarray(faces, dtype=np.int64).reshape(-1, 3) if len(faces)
         else np.zeros((0, 3), dtype=np.int64))
    total = float(total_mesh_area) if total_mesh_area is not None else 0.0
    cap = float(max_area_frac)

    kept = []  # (p0, p1, p2)
    degenerate = 0
    by_zone = {}
    forbidden_hits = {}
    area_sum = 0.0
    for i, tri in enumerate(F):
        p0, p1, p2 = V[tri[0]], V[tri[1]], V[tri[2]]
        area = _triangle_area(p0, p1, p2)
        if not np.isfinite(area) or area <= 0.0:
            degenerate += 1
            continue
        zone = _zone_of(zone_by_face, i)
        kept.append((p0, p1, p2))
        area_sum += area
        rec = by_zone.setdefault(zone, {"count": 0, "area_mm2": 0.0, "area_frac": 0.0})
        rec["count"] += 1
        rec["area_mm2"] += area
        if _zone_forbidden(zone):
            forbidden_hits[zone] = forbidden_hits.get(zone, 0) + 1
    for rec in by_zone.values():
        rec["area_frac"] = ((rec["area_mm2"] / total) if total > 0.0
                            else (float("inf") if rec["area_mm2"] > 0 else 0.0))
    if total > 0.0:
        frac = area_sum / total
    else:
        frac = float("inf") if area_sum > 0.0 else 0.0

    report = {
        "gate_ok": True,
        "gate_reason": None,
        "kept_as_triangles_count": len(kept),
        "kept_as_triangles_area_mm2": float(area_sum),
        "kept_as_triangles_area_frac": float(frac),
        "kept_as_triangles_by_zone": by_zone,
        "degenerate_skipped": int(degenerate),
        "max_area_frac": cap,
        "total_mesh_area_mm2": total,
        "faces_failed": 0,
    }

    if forbidden_hits:
        names = ", ".join(f"{z} ({n})" for z, n in sorted(forbidden_hits.items()))
        report["gate_ok"] = False
        report["gate_reason"] = f"fallback_on_primary_datum_or_bore: {names}; 0 fallback triangles allowed"
        return [], report
    if frac >= cap:
        report["gate_ok"] = False
        report["gate_reason"] = f"fallback_area_exceeds_cap: kept_as_triangles_area_frac={frac:.6g} >= {cap:.6g} ({cap * 100:g}% cap)"
        return [], report

    tri_faces = []
    failed = 0
    for p0, p1, p2 in kept:
        f = _planar_triangle_face(p0, p1, p2)
        if f is None:
            failed += 1
        else:
            tri_faces.append(f)
    report["faces_failed"] = failed
    if failed:
        report["gate_ok"] = False
        report["gate_reason"] = f"fallback_face_build_failed: {failed} triangle(s)"
        return [], report
    return tri_faces, report


def _cast(kind):
    from OCP.TopoDS import TopoDS
    return getattr(TopoDS, kind + "_s", None) or getattr(TopoDS, kind)


def _shells(shape):
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    cast = _cast("Shell")
    out = []
    exp = TopExp_Explorer(shape, TopAbs_SHELL)
    while exp.More():
        out.append(cast(exp.Current()))
        exp.Next()
    return out


def _promote(sewed, free_edges):
    """Promote one closed shell to a positively oriented solid; return (solid_or_none, check)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepLib import BRepLib
    from meshsolid.solid_check import _shape_volume, assess_shape

    shells = _shells(sewed)
    if len(shells) != 1 or free_edges > 0:
        return None, assess_shape(sewed)
    solid = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
    try:
        if _shape_volume(solid) < 0.0:
            orient = getattr(BRepLib, "OrientClosedSolid_s", None) or BRepLib.OrientClosedSolid
            orient(solid)
    except Exception:  # noqa: BLE001
        pass
    check = assess_shape(solid)
    try:
        vol_ok = _shape_volume(solid) > 0.0
    except Exception:  # noqa: BLE001
        vol_ok = False
    if check["valid_solid"] and vol_ok:
        return solid, check
    return None, check


def sew_with_fallback(primary_faces, fallback_faces=(), sew_tol_mm=0.05, micro_gap_mm=0.01, fallback_report=None):
    """Sew primary faces plus approved fallback triangles into one valid closed solid.

    Returns (solid_or_none, telemetry).  A failed fallback gate never emits a solid.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from meshsolid.solid_check import assess_shape, mend_micro_gaps

    primary = list(primary_faces or [])
    fallback = list(fallback_faces or [])
    rep = fallback_report or {}
    tel = {
        "sew_tol_mm": float(sew_tol_mm),
        "micro_gap_mm": float(micro_gap_mm),
        "n_primary_faces": len(primary),
        "kept_as_triangles_count": int(rep.get("kept_as_triangles_count", len(fallback))),
        "kept_as_triangles_area_frac": rep.get("kept_as_triangles_area_frac"),
        "kept_as_triangles_by_zone": rep.get("kept_as_triangles_by_zone", {}),
        "n_shells": None,
        "free_edges": None,
        "mended_micro_gaps": False,
        "micro_gap_info": None,
        "valid_solid": False,
        "gate_ok": True,
        "gate_reason": None,
        "solid_check": None,
    }

    if fallback_report is not None and not fallback_report.get("gate_ok", True):
        tel["gate_ok"] = False
        tel["valid_solid"] = False
        tel["gate_reason"] = fallback_report.get("gate_reason") or "fallback_gate_failed"
        return None, tel

    if not primary and not fallback:
        tel["gate_ok"] = False
        tel["gate_reason"] = "no_faces_to_sew"
        return None, tel

    try:
        sew = BRepBuilderAPI_Sewing(float(sew_tol_mm))
        sew.SetMaxTolerance(float(sew_tol_mm))
        for f in primary + fallback:
            sew.Add(f)
        sew.Perform()
        sewed = sew.SewedShape()
        free_edges = int(sew.NbFreeEdges())
    except Exception as exc:  # noqa: BLE001
        tel["gate_ok"] = False
        tel["gate_reason"] = f"sew_failed: {type(exc).__name__}: {exc}"
        return None, tel

    tel["free_edges"] = free_edges
    tel["n_shells"] = len(_shells(sewed))
    solid, check = _promote(sewed, free_edges)

    if solid is None and float(micro_gap_mm) > 0.0:
        mended, info = mend_micro_gaps(sewed, max_gap_mm=float(micro_gap_mm))
        tel["micro_gap_info"] = info
        if info.get("mended"):
            mcheck = assess_shape(mended)
            if mcheck["valid_solid"]:
                solid, check = mended, mcheck
                tel["mended_micro_gaps"] = True

    tel["solid_check"] = check
    tel["valid_solid"] = bool(solid is not None and check.get("valid_solid"))
    if not tel["valid_solid"]:
        solid = None
        tel["gate_ok"] = False
        tel["gate_reason"] = (f"sew_not_closed_solid: free_edges={free_edges}, shells={tel['n_shells']}, "
                              f"n_solids={check.get('n_solids')}, closed={check.get('closed')}, "
                              f"brepcheck_valid={check.get('brepcheck_valid')}")
    return solid, tel
