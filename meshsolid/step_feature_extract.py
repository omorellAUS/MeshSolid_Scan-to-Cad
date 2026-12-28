"""Stage 3A: verified-STEP feature and spline extractor with provenance tags.

Reads a STEP file back from disk, gates extraction on
meshsolid.solid_check.verify_step_readback, and returns a JSON-serializable
manifest of analytic and B-spline face records.  Each record carries an explicit
provenance tag; a face is never labelled "measured" without support metadata.
"""
from __future__ import annotations

import math

PROVENANCE_TAGS = ("measured", "partly_supported", "constrained", "inferred", "fallback")


def _num(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def classify_provenance(meta=None, full_support_min=0.80, partial_support_min=0.25):
    """Conservative provenance tag for one face.

    Precedence: no metadata -> "inferred"; fallback flags -> "fallback"; explicit valid tag
    (downgraded when support_frac is below full_support_min); "constrained"; then
    support_frac thresholds; otherwise "inferred".
    """
    if not meta or not isinstance(meta, dict):
        return "inferred"
    explicit = meta.get("provenance")
    if meta.get("fallback_triangle") or meta.get("fallback") or explicit == "fallback":
        return "fallback"
    support = _num(meta.get("support_frac")) if meta.get("support_frac") is not None else None

    if isinstance(explicit, str) and explicit in PROVENANCE_TAGS:
        if explicit == "measured" and support is not None and support < full_support_min:
            return "partly_supported" if support >= partial_support_min else "inferred"
        return explicit
    if meta.get("constrained"):
        return "constrained"
    if support is not None:
        if support >= full_support_min:
            return "measured"
        if support >= partial_support_min:
            return "partly_supported"
        return "inferred"
    return "inferred"


def _xyz(p):
    return [float(p.X()), float(p.Y()), float(p.Z())]


def _face_area(face):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    surf = getattr(BRepGProp, "SurfaceProperties_s", None) or BRepGProp.SurfaceProperties
    surf(face, props)
    return float(props.Mass())


def extract_face_feature(face, face_index, meta=None):
    """JSON-serializable feature record for one TopoDS_Face."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import (
        GeomAbs_BSplineSurface,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )
    from OCP.TopAbs import TopAbs_REVERSED

    ad = BRepAdaptor_Surface(face, True)
    stype = ad.GetType()
    reversed_ = face.Orientation() == TopAbs_REVERSED
    try:
        area = _face_area(face)
    except Exception:  # noqa: BLE001
        area = None
    u0, u1 = float(ad.FirstUParameter()), float(ad.LastUParameter())
    v0, v1 = float(ad.FirstVParameter()), float(ad.LastVParameter())

    if stype == GeomAbs_Plane:
        pln = ad.Plane()
        n = pln.Axis().Direction()
        normal = [float(n.X()), float(n.Y()), float(n.Z())]
        if reversed_:
            normal = [-c for c in normal]
        ftype = "plane"
        params = {"origin": _xyz(pln.Location()), "normal": normal}
    elif stype == GeomAbs_Cylinder:
        cyl = ad.Cylinder()
        ftype = "cylinder"
        u_span = abs(u1 - u0)
        params = {
            "origin": _xyz(cyl.Location()),
            "axis": _xyz(cyl.Axis().Direction()),
            "radius_mm": float(cyl.Radius()),
            "u_span_rad": u_span,
            "full_circle": bool(abs(u_span - 2.0 * math.pi) < 0.05),
            "v_min_mm": v0,
            "v_max_mm": v1,
            "height_mm": abs(v1 - v0),
            "role": "bore" if reversed_ else "boss",
        }
    elif stype == GeomAbs_Cone:
        cone = ad.Cone()
        ftype = "cone"
        params = {
            "origin": _xyz(cone.Location()),
            "axis": _xyz(cone.Axis().Direction()),
            "semi_angle_rad": float(cone.SemiAngle()),
            "ref_radius_mm": float(cone.RefRadius()),
            "v_min_mm": v0,
            "v_max_mm": v1,
        }
    elif stype == GeomAbs_Sphere:
        sph = ad.Sphere()
        ftype = "sphere"
        params = {"center": _xyz(sph.Location()), "radius_mm": float(sph.Radius())}
    elif stype == GeomAbs_Torus:
        tor = ad.Torus()
        ftype = "torus"
        params = {
            "center": _xyz(tor.Location()),
            "axis": _xyz(tor.Axis().Direction()),
            "major_radius_mm": float(tor.MajorRadius()),
            "minor_radius_mm": float(tor.MinorRadius()),
        }
    elif stype == GeomAbs_BSplineSurface:
        bs = ad.BSpline()
        ud, vd = int(bs.UDegree()), int(bs.VDegree())
        nu, nv = int(bs.NbUPoles()), int(bs.NbVPoles())
        ftype = "bspline"
        params = {
            "u_degree": ud,
            "v_degree": vd,
            "n_u_poles": nu,
            "n_v_poles": nv,
            "bounded_ok": bool(ud <= 3 and vd <= 3 and nu <= 24 and nv <= 24),
        }
    else:
        ftype = "other"
        params = {"surface_type": str(getattr(stype, "name", stype))}

    support = None
    if isinstance(meta, dict) and meta.get("support_frac") is not None:
        support = _num(meta.get("support_frac"))
    rec = {
        "face_index": int(face_index),
        "type": ftype,
        "area_mm2": area,
        "provenance": classify_provenance(meta),
        "support_frac": support,
        "params": params,
    }
    for k, v in params.items():
        rec.setdefault(k, v)
    return rec


def _json_safe(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return _json_safe(value.item())
    except Exception:  # noqa: BLE001
        pass
    return str(value)


def _meta_for(provenance_by_face, idx):
    if provenance_by_face is None:
        return None
    if isinstance(provenance_by_face, dict):
        if idx in provenance_by_face:
            return provenance_by_face[idx]
        return provenance_by_face.get(str(idx))
    try:
        return provenance_by_face[idx]
    except (IndexError, TypeError, KeyError):
        return None


def _read_shape(step_path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        return None
    if int(reader.TransferRoots()) < 1:
        return None
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        return None
    return shape


def extract_step_features(step_path, provenance_by_face=None, require_valid_solid=True, expected_volume=None):
    """Extract feature records from a STEP file that passes the read-back gate.

    provenance_by_face maps face index (TopExp order, int or str key) to a metadata dict.
    """
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .solid_check import verify_step_readback

    readback = _json_safe(dict(verify_step_readback(step_path, expected_volume=expected_volume)))
    # verify_step_readback reports success as "readback_ok"; expose it as "ok" too.
    readback_ok = bool(readback.get("readback_ok", readback.get("ok", False)))
    readback["ok"] = readback_ok
    empty = {"counts_by_type": {}, "counts_by_provenance": {}}
    if require_valid_solid and not readback_ok:
        return {"ok": False, "reason": "step_readback_failed", "readback": readback,
                "features": [], **empty}

    shape = _read_shape(step_path)
    if shape is None:
        return {"ok": False, "reason": "step_read_failed", "readback": readback,
                "features": [], **empty}

    face_of = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    features = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    idx = 0
    while exp.More():
        face = face_of(exp.Current())
        meta = _meta_for(provenance_by_face, idx)
        try:
            rec = extract_face_feature(face, idx, meta)
        except Exception as exc:  # noqa: BLE001
            rec = {"face_index": idx, "type": "other", "area_mm2": None,
                   "provenance": classify_provenance(meta),
                   "support_frac": None, "params": {},
                   "extract_error": f"{type(exc).__name__}: {exc}"}
        features.append(rec)
        idx += 1
        exp.Next()

    counts_by_type, counts_by_prov, area_by_prov = {}, {}, {}
    total_area = 0.0
    for rec in features:
        counts_by_type[rec["type"]] = counts_by_type.get(rec["type"], 0) + 1
        p = rec["provenance"]
        counts_by_prov[p] = counts_by_prov.get(p, 0) + 1
        a = rec.get("area_mm2") or 0.0
        area_by_prov[p] = area_by_prov.get(p, 0.0) + float(a)
        total_area += float(a)

    return _json_safe({
        "ok": bool(readback_ok),
        "reason": None if readback_ok else "step_readback_failed",
        "step_path": str(step_path),
        "readback": readback,
        "features": features,
        "n_features": len(features),
        "counts_by_type": counts_by_type,
        "counts_by_provenance": counts_by_prov,
        "area_by_provenance": area_by_prov,
        "total_area_mm2": total_area,
    })
