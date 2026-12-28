"""Strict ``valid_solid``: exactly one closed solid that passes BRepCheck_Analyzer.

The solid count is always returned, including zero.
"""
from __future__ import annotations


def valid_solid_record(n_solids, brepcheck_valid, closed):
    n = 0 if n_solids is None else int(n_solids)
    brep = bool(brepcheck_valid)
    is_closed = bool(closed)
    return {
        "n_solids": n,
        "brepcheck_valid": brep,
        "closed": is_closed,
        "valid_solid": bool(n == 1 and brep and is_closed),
    }


def _shells_closed(shape):
    from OCP.ShapeAnalysis import ShapeAnalysis_Shell
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    shell_of = getattr(TopoDS, "Shell_s", None) or TopoDS.Shell
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    n = 0
    while solids.More():
        n += 1
        shells = TopExp_Explorer(solids.Current(), TopAbs_SHELL)
        saw = False
        while shells.More():
            saw = True
            analysis = ShapeAnalysis_Shell()
            analysis.LoadShells(shell_of(shells.Current()))
            if analysis.HasFreeEdges():
                return n, False
            shells.Next()
        if not saw:
            return n, False
        solids.Next()
    return n, n > 0


def assess_shape(shape):
    """Kernel check plus a closed-shell check. ``n_solids`` is always set."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    brep = bool(BRepCheck_Analyzer(shape).IsValid())
    try:
        n, closed = _shells_closed(shape)
    except Exception:
        n = 0
        exp = TopExp_Explorer(shape, TopAbs_SOLID)
        while exp.More():
            n += 1
            exp.Next()
        closed = False
    return valid_solid_record(n, brep, closed)


# ---------------------------------------------------------------------------
# 2.1.2 Stage 2A: STEP read-back verification gate and bounded micro-gap mend.
# ---------------------------------------------------------------------------

def _cast(kind):
    from OCP.TopoDS import TopoDS
    return getattr(TopoDS, kind + "_s", None) or getattr(TopoDS, kind)


def _explore(shape, kind, cast):
    from OCP.TopExp import TopExp_Explorer
    out = []
    exp = TopExp_Explorer(shape, kind)
    while exp.More():
        out.append(cast(exp.Current()))
        exp.Next()
    return out


def _shape_volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    vol_props = getattr(BRepGProp, "VolumeProperties_s", None) or BRepGProp.VolumeProperties
    vol_props(shape, props)
    return float(props.Mass())


def _face_types(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_FACE
    names = {0: "plane", 1: "cylinder", 2: "cone", 3: "sphere", 4: "torus", 6: "bspline"}
    counts = {"plane": 0, "cylinder": 0, "cone": 0, "sphere": 0, "torus": 0, "bspline": 0, "other": 0}
    faces = _explore(shape, TopAbs_FACE, _cast("Face"))
    for f in faces:
        try:
            t = int(BRepAdaptor_Surface(f).GetType())
        except Exception:  # noqa: BLE001
            t = -1
        counts[names.get(t, "other")] += 1
    return len(faces), counts


def _wrong_way_wires(shape):
    """Count wires whose orientation disagrees with their face, plus inverted (negative-volume) solids.

    A wire is wrong-way when ``ShapeAnalysis_Wire.CheckOuterBound`` reports a bad outer bound, or when
    ``BRepCheck_Wire.Orientation`` / ``BRepCheck_Face.OrientationOfWires`` report a bad orientation.
    """
    from OCP.BRepCheck import BRepCheck_Face, BRepCheck_Status, BRepCheck_Wire
    from OCP.BRepTools import BRepTools
    from OCP.ShapeAnalysis import ShapeAnalysis_Wire
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_WIRE

    bad_status = {BRepCheck_Status.BRepCheck_BadOrientation,
                  BRepCheck_Status.BRepCheck_BadOrientationOfSubshape}
    outer_wire = getattr(BRepTools, "OuterWire_s", None) or BRepTools.OuterWire
    face_cast, wire_cast = _cast("Face"), _cast("Wire")
    n_bad = 0
    for f in _explore(shape, TopAbs_FACE, face_cast):
        face_bad = False
        try:
            if BRepCheck_Face(f).OrientationOfWires() in bad_status:
                face_bad = True
        except Exception:  # noqa: BLE001
            pass
        try:
            ow = outer_wire(f)
        except Exception:  # noqa: BLE001
            ow = None
        wire_bad = 0
        for w in _explore(f, TopAbs_WIRE, wire_cast):
            bad = False
            try:
                if BRepCheck_Wire(w).Orientation(f) in bad_status:
                    bad = True
            except Exception:  # noqa: BLE001
                pass
            if not bad and ow is not None and w.IsSame(ow):
                try:
                    if ShapeAnalysis_Wire(w, f, 1.0e-6).CheckOuterBound():
                        bad = True
                except Exception:  # noqa: BLE001
                    pass
            wire_bad += int(bad)
        if wire_bad == 0 and face_bad:
            wire_bad = 1
        n_bad += wire_bad
    # An inverted shell keeps every wire consistent with its (flipped) faces, so the wire checks above
    # stay clean; it shows up as a negative solid volume instead.
    for s in _explore(shape, TopAbs_SOLID, _cast("Solid")):
        try:
            if _shape_volume(s) < 0.0:
                n_bad += 1
        except Exception:  # noqa: BLE001
            pass
    return n_bad


def _max_edge_tol(shape):
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_EDGE
    tol = getattr(BRep_Tool, "Tolerance_s", None) or BRep_Tool.Tolerance
    vals = []
    for e in _explore(shape, TopAbs_EDGE, _cast("Edge")):
        try:
            vals.append(float(tol(e)))
        except Exception:  # noqa: BLE001
            pass
    return max(vals) if vals else 0.0


def verify_step_readback(step_path, expected_volume=None, max_vol_drift_frac=0.001):
    """Read a written ``.step`` back from disk and check it is one valid closed solid.

    Checks: readable STEP, ``assess_shape`` valid solid, positive volume, volume drift against
    ``expected_volume`` (<= ``max_vol_drift_frac``), and wrong-way wire loops / inverted solids.
    """
    import os
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    path = str(step_path)
    try:
        nbytes = int(os.path.getsize(path))
    except OSError:
        nbytes = 0
    rec = {
        "readback_ok": False,
        "step_file_bytes": nbytes,
        "n_solids": 0,
        "brepcheck_valid": False,
        "closed": False,
        "valid_solid": False,
        "n_faces": 0,
        "face_types": {"plane": 0, "cylinder": 0, "cone": 0, "sphere": 0, "torus": 0, "bspline": 0, "other": 0},
        "volume_mm3": None,
        "expected_volume_mm3": None if expected_volume is None else float(expected_volume),
        "volume_drift_frac": None,
        "volume_drift_ok": True,
        "wrong_way_wires": 0,
        "max_edge_tol_mm": None,
        "max_vol_drift_frac": float(max_vol_drift_frac),
    }
    try:
        reader = STEPControl_Reader()
        status = reader.ReadFile(path)
        if status != IFSelect_RetDone:
            rec["read_error"] = f"STEP ReadFile status {status}"
            return rec
        n_roots = int(reader.TransferRoots())
        if n_roots < 1:
            rec["read_error"] = f"STEP TransferRoots transferred {n_roots} roots"
            return rec
        shape = reader.OneShape()
        if shape is None or shape.IsNull():
            rec["read_error"] = "STEP read produced a null shape"
            return rec
    except Exception as exc:  # noqa: BLE001
        rec["read_error"] = f"{type(exc).__name__}: {exc}"
        return rec

    rec.update(assess_shape(shape))
    try:
        rec["volume_mm3"] = _shape_volume(shape)
    except Exception as exc:  # noqa: BLE001
        rec["volume_mm3"] = None
        rec["volume_error"] = f"{type(exc).__name__}: {exc}"
    vol = rec["volume_mm3"]
    if expected_volume is not None and float(expected_volume) > 0 and vol is not None:
        rec["volume_drift_frac"] = abs(vol - float(expected_volume)) / float(expected_volume)
        rec["volume_drift_ok"] = bool(rec["volume_drift_frac"] <= float(max_vol_drift_frac))
    elif expected_volume is not None and float(expected_volume) > 0:
        rec["volume_drift_ok"] = False
    try:
        rec["n_faces"], rec["face_types"] = _face_types(shape)
    except Exception as exc:  # noqa: BLE001
        rec["face_types_error"] = f"{type(exc).__name__}: {exc}"
    try:
        rec["wrong_way_wires"] = int(_wrong_way_wires(shape))
    except Exception as exc:  # noqa: BLE001
        rec["wrong_way_wires_error"] = f"{type(exc).__name__}: {exc}"
    try:
        rec["max_edge_tol_mm"] = _max_edge_tol(shape)
    except Exception as exc:  # noqa: BLE001
        rec["max_edge_tol_error"] = f"{type(exc).__name__}: {exc}"
    rec["readback_ok"] = bool(rec["valid_solid"] and vol is not None and vol > 0
                              and rec["volume_drift_ok"] and rec["wrong_way_wires"] == 0)
    return rec


def mend_micro_gaps(shape, max_gap_mm=0.01):
    """Sew gaps strictly smaller than ``max_gap_mm`` and return a closed solid if that succeeds.

    Returns ``(mended_shape, info)``.  When the sewn result is not one valid closed solid (for example a
    gap larger than ``max_gap_mm``), the input ``shape`` is returned unchanged with ``mended: False``.
    """
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_SHELL

    max_gap = float(max_gap_mm)
    before = assess_shape(shape)
    info = {"mended": False, "max_gap_mm": max_gap, "before": before, "after": before,
            "free_edges_after_sew": None, "reason": None}
    try:
        sewing = BRepBuilderAPI_Sewing(max_gap)
        sewing.SetMaxTolerance(max_gap)
        sewing.Add(shape)
        sewing.Perform()
        sewn = sewing.SewedShape()
        info["free_edges_after_sew"] = int(sewing.NbFreeEdges())
        shells = _explore(sewn, TopAbs_SHELL, _cast("Shell"))
        if len(shells) != 1:
            info["reason"] = f"sewing produced {len(shells)} shells"
            return shape, info
        if info["free_edges_after_sew"] > 0:
            info["reason"] = f"{info['free_edges_after_sew']} free edges remain after sewing"
            return shape, info
        solid = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
        try:
            if _shape_volume(solid) < 0.0:
                orient = getattr(BRepLib, "OrientClosedSolid_s", None) or BRepLib.OrientClosedSolid
                orient(solid)
        except Exception:  # noqa: BLE001
            pass
        after = assess_shape(solid)
        info["after"] = after
        if not after["valid_solid"] or _shape_volume(solid) <= 0.0:
            info["reason"] = "sewn result is not a valid closed solid"
            info["after"] = before
            return shape, info
        info["mended"] = True
        info["volume_mm3"] = _shape_volume(solid)
        return solid, info
    except Exception as exc:  # noqa: BLE001
        info["reason"] = f"{type(exc).__name__}: {exc}"
        info["after"] = before
        return shape, info
