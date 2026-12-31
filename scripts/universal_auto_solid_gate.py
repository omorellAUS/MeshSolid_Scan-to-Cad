"""Stage 2C: Universal Auto-Solid metrology gate harness.

Evaluates a written STEP solid against its source scan for the four locked roadmap parts
(LIGHT_BRACKET, STAGE3, x2b1941, shoe_last) and reports one of three honest statuses:

* ``pass``     - every hard gate met and no noise-floor / coverage limitation.
* ``not_done`` - the part is limited by local scan noise (scan_noise_rms_mm > T/3) or by
                 unsupported area; never reported as ``pass``.
* ``fail``     - a measurable structural / validity / fallback / payload / runtime / accuracy miss.

GENERIC profile: the CLI also accepts --part GENERIC for other prismatic mechanical parts.
If --part is omitted or unknown, the CLI falls back to GENERIC and warns on stderr. The thresholds
and caps are listed in GENERIC_DESCRIPTION and in --help.

Reuses ``meshsolid.solid_check.verify_step_readback`` (STEP read-back), ``meshsolid.scan_noise.estimate``
(local scan noise) and ``meshsolid.sew_fallback`` forbidden-zone rules (triangle fallback).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from meshsolid.sew_fallback import FORBIDDEN_FALLBACK_ZONES, _zone_forbidden  # noqa: E402
from meshsolid.solid_check import verify_step_readback  # noqa: E402

PART_GATES = {
    "LIGHT_BRACKET": {
        "max_rms_mm": 0.030, "min_within_005_pct": 95.0, "max_faces": 100, "max_step_mb": 3.0,
        "max_runtime_s": 300.0, "max_tri_fallback_frac": 0.02, "max_vol_drift_pct": 0.1,
        "max_unsupported_area_frac": 0.05,
    },
    "STAGE3": {
        "max_rms_mm": 0.030, "min_within_005_pct": 95.0, "max_faces": 400, "max_step_mb": 15.0,
        "max_runtime_s": 300.0, "max_tri_fallback_frac": 0.02, "max_vol_drift_pct": 0.1,
        "max_unsupported_area_frac": 0.05,
    },
    "x2b1941": {
        "max_rms_mm": 0.050, "min_within_005_pct": None, "max_faces": None, "max_step_mb": None,
        "max_runtime_s": 300.0, "max_tri_fallback_frac": 0.02, "max_vol_drift_pct": 0.1,
        "max_unsupported_area_frac": 0.05,
    },
    "shoe_last": {
        "max_rms_mm": 0.050, "min_within_005_pct": None, "max_faces": None, "max_step_mb": None,
        "max_runtime_s": 300.0, "max_tri_fallback_frac": 0.02, "max_vol_drift_pct": 0.1,
        "max_unsupported_area_frac": 0.05,
    },
}

_PART_LOOKUP = {k.lower(): k for k in PART_GATES}

# GENERIC is kept apart from the four locked roadmap profiles in PART_GATES.
GENERIC_DESCRIPTION = """GENERIC profile (prismatic CAD bar):
  - exactly 1 valid closed solid that passes STEP read-back;
  - round-trip (STEP write to read-back) volume drift is a hard fail above 0.1%;
    if the pipeline report has no round-trip data, round_trip_status is "unavailable" (as for the
    locked profiles), so pass --report to check the drift;
  - reference-mesh volume delta is warning/telemetry only, unless --mesh-volume-cap-pct is given;
  - kept_as_triangles < 2% of area;
  - runtime <= 300 s;
  - RMS <= 0.030 mm and >= 95% of samples within +/-0.05 mm;
  - scan noise > T/3 (T = 0.030 mm) or unsupported area > 5% gives not_done unless a hard gate fails;
  - faces <= 400 (--max-faces) and STEP <= 15 MB (--max-step-mb).
Caps rationale: the same limits as STAGE3, the largest capped locked profile. 400 faces is about
4 times the LIGHT_BRACKET limit (100) and leaves room for multi-feature prismatic parts, while a
faceted or shattered export still exceeds it. 15 MB (1 MB = 1,000,000 bytes) is 37.5 kB per face
at 400 faces, close to the ~30 kB per face of LIGHT_BRACKET's budget (3 MB / 100 faces), and is
the STAGE3 size budget. The caps are fixed rather than scaled by physical size, because face count
and STEP size depend on feature count, not on dimensions. Raise them explicitly with the two
override flags, which apply only to GENERIC (including fallback runs).
Relative --scan, --step and --report paths are resolved against the current working directory
(manifest paths are resolved against the manifest's directory)."""

GENERIC_GATE = {
    "max_rms_mm": 0.030, "min_within_005_pct": 95.0, "max_faces": 400, "max_step_mb": 15.0,
    "max_runtime_s": 300.0, "max_tri_fallback_frac": 0.02, "max_vol_drift_pct": 0.1,
    "max_unsupported_area_frac": 0.05,
}

TELEMETRY_FIELDS = (
    "readback_ok", "valid_solid", "n_solids", "vol_drift_pct", "wrong_way_wires", "n_faces", "step_mb",
    "runtime_s", "rms_mm", "p95_mm", "within_005_pct", "unsupported_area_frac", "scan_noise_rms_mm",
    "kept_as_triangles_area_frac", "kept_as_triangles_by_zone",
)

CSV_COLUMNS = (
    "part", "status", "reasons", "n_faces", "step_mb", "runtime_s", "rms_mm", "p95_mm", "within_005_pct",
    "unsupported_area_frac", "scan_noise_rms_mm", "kept_as_triangles_area_frac", "vol_drift_pct", "readback_ok",
)

EXIT_PASS, EXIT_FAIL, EXIT_NOT_DONE = 0, 1, 2


def get_part_gate(name):
    """Return a copy of the locked gate profile for ``name`` (case-insensitive)."""
    if str(name).strip().lower() == "generic":
        gate = dict(GENERIC_GATE)
        gate["part"] = "GENERIC"
        return gate
    key = _PART_LOOKUP.get(str(name).strip().lower())
    if key is None:
        raise KeyError(f"unknown part {name!r}; known parts: {', '.join(PART_GATES)}")
    gate = dict(PART_GATES[key])
    gate["part"] = key
    return gate


def _absolute_path(path):
    """Make a relative path absolute against the current directory; leave absolute paths as given."""
    if path is None or path == "":
        return path
    if Path(path).is_absolute():
        return path
    return os.path.abspath(os.fspath(path))


def _positive_override(kind):
    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid value {text!r}") from None
        if not np.isfinite(value) or value <= 0:
            raise argparse.ArgumentTypeError("must be a finite number greater than 0")
        return value
    return parse


def _num(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _truthy(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "ok", "pass")
    return bool(v)


def _zone_counts(by_zone):
    """Yield (zone, count) from {zone: count}, {zone: {"count": n}} or a list of zone names / dicts."""
    if not by_zone:
        return
    if isinstance(by_zone, dict):
        items = list(by_zone.items())
    else:
        counts = {}
        for z in by_zone:
            if isinstance(z, dict):
                name, c = z.get("zone", "unclassified"), z.get("count", 1)
            else:
                name, c = z, 1
            counts[str(name)] = counts.get(str(name), 0) + (_num(c) or 0)
        items = list(counts.items())
    for zone, c in items:
        if isinstance(c, dict):
            c = c.get("count", 0)
        yield str(zone), (_num(c) or 0)


def evaluate_part_gate(part_name, metrics, gate=None):
    """Evaluate measured / read-back ``metrics`` against the locked gate of ``part_name``."""
    g = dict(gate) if gate is not None else get_part_gate(part_name)
    m = dict(metrics or {})
    not_done = []
    structural_fail = []
    accuracy_fail = []

    # --- STEP read-back / solid validity -------------------------------------------------------
    if not _truthy(m.get("readback_ok")):
        structural_fail.append("readback: STEP read-back did not pass (readback_ok=%r)" % (m.get("readback_ok"),))
    if not _truthy(m.get("valid_solid")):
        structural_fail.append("valid_solid: not a valid closed solid (valid_solid=%r)" % (m.get("valid_solid"),))
    n_solids = _num(m.get("n_solids"))
    if n_solids is None or int(n_solids) != 1:
        structural_fail.append("n_solids: %r != 1" % (m.get("n_solids"),))
    www = _num(m.get("wrong_way_wires")) or 0.0
    if www > 0:
        structural_fail.append("wrong_way_wires: %d > 0" % int(www))
    drift = _num(m.get("vol_drift_pct"))
    if drift is not None and abs(drift) > g["max_vol_drift_pct"]:
        structural_fail.append("vol_drift: %.4f%% > %.4f%%" % (abs(drift), g["max_vol_drift_pct"]))
    # Round-trip drift (in-memory B-Rep before the STEP write vs the solid read back).
    # Hard fail above the same 0.1% limit. Absent when the pipeline report was not found.
    rt = _num(m.get("round_trip_drift_pct"))
    if rt is not None and abs(rt) > g["max_vol_drift_pct"] and drift is None:
        structural_fail.append("round_trip_drift: %.4f%% > %.4f%%" % (abs(rt), g["max_vol_drift_pct"]))
    elif rt is not None and abs(rt) > g["max_vol_drift_pct"] and drift is not None and abs(drift - rt) > 1e-12:
        structural_fail.append("round_trip_drift: %.4f%% > %.4f%%" % (abs(rt), g["max_vol_drift_pct"]))

    # --- triangle fallback gate ----------------------------------------------------------------
    tri = _num(m.get("kept_as_triangles_area_frac"))
    if tri is not None and tri >= g["max_tri_fallback_frac"]:
        structural_fail.append("tri_fallback: kept_as_triangles_area_frac %.4f >= %.4f"
                               % (tri, g["max_tri_fallback_frac"]))
    for zone, count in _zone_counts(m.get("kept_as_triangles_by_zone")):
        if count > 0 and _zone_forbidden(zone):
            structural_fail.append("tri_fallback_zone: %d kept_as_triangles on forbidden zone %r"
                                   % (int(count), zone))

    # --- payload & runtime ---------------------------------------------------------------------
    for key, lim_key in (("n_faces", "max_faces"), ("step_mb", "max_step_mb")):
        lim = g.get(lim_key)
        val = _num(m.get(key))
        if lim is not None and val is not None and val > lim:
            structural_fail.append("payload: %s %g > %g" % (key, val, lim))
    lim = g.get("max_runtime_s")
    rt = _num(m.get("runtime_s"))
    if lim is not None and rt is not None and rt > lim:
        structural_fail.append("runtime: runtime_s %g s > %g s" % (rt, lim))

    # --- accuracy ------------------------------------------------------------------------------
    rms = _num(m.get("rms_mm"))
    if rms is None:
        accuracy_fail.append("rms: rms_mm not measured")
    elif rms > g["max_rms_mm"]:
        accuracy_fail.append("rms: rms_mm %.4f > %.4f mm" % (rms, g["max_rms_mm"]))
    if g.get("min_within_005_pct") is not None:
        w = _num(m.get("within_005_pct"))
        if w is None:
            accuracy_fail.append("within_005: within_005_pct not measured")
        elif w < g["min_within_005_pct"]:
            accuracy_fail.append("within_005: within_005_pct %.2f < %.2f" % (w, g["min_within_005_pct"]))

    # --- honest not_done triggers --------------------------------------------------------------
    noise = _num(m.get("scan_noise_rms_mm"))
    t_third = g["max_rms_mm"] / 3.0
    if noise is not None and noise > t_third:
        not_done.append("noise_floor: scan_noise_rms_mm %.4f mm > T/3 = %.4f mm (T = max_rms_mm %.4f mm)"
                        % (noise, t_third, g["max_rms_mm"]))
    unsup = _num(m.get("unsupported_area_frac"))
    if unsup is not None and unsup > g["max_unsupported_area_frac"]:
        not_done.append("unsupported_area: unsupported_area_frac %.4f > %.4f"
                        % (unsup, g["max_unsupported_area_frac"]))

    # Reference-mesh volume delta is telemetry. It fails only when a fixture cap is given.
    warnings = []
    mesh_delta = _num(m.get("mesh_volume_delta_pct"))
    cap = _num(m.get("mesh_volume_cap_pct"))
    if mesh_delta is not None:
        if cap is not None and abs(mesh_delta) > cap:
            structural_fail.append("mesh_volume_cap: %.4f%% > %.4f%%" % (abs(mesh_delta), cap))
        elif abs(mesh_delta) > g["max_vol_drift_pct"]:
            warnings.append("mesh_volume_delta: %.4f%% (reference mesh vs STEP read-back); telemetry only"
                            % abs(mesh_delta))

    if not_done:
        # Accuracy misses alongside a noise-floor / coverage limitation are attributed to not_done.
        not_done.extend(accuracy_fail)
        fail = list(structural_fail)
        status = "fail" if structural_fail else "not_done"
    else:
        fail = structural_fail + accuracy_fail
        status = "fail" if fail else "pass"

    result = {
        "part": g.get("part", str(part_name)),
        "status": status,
        "reasons": fail + not_done,
        "fail_reasons": fail,
        "not_done_reasons": not_done,
        "warnings": warnings,
        "gate": {k: v for k, v in g.items() if k != "part"},
    }
    for k in TELEMETRY_FIELDS:
        result[k] = m.get(k)
    for k, v in m.items():
        if k not in result:
            result[k] = v
    return result


# ---------------------------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------------------------

def _load_mesh(path):
    import trimesh
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def _read_shape(step_path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    if r.ReadFile(str(step_path)) != IFSelect_RetDone:
        return None
    if int(r.TransferRoots()) < 1:
        return None
    s = r.OneShape()
    return None if s is None or s.IsNull() else s


def _tessellate(shape, lin=0.01, ang=0.1):
    """Tessellate ``shape`` into a trimesh (OCP 7.7 / 7.8 compatible static access)."""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    face_cast = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    tri_of = getattr(BRep_Tool, "Triangulation_s", None) or BRep_Tool.Triangulation
    BRepMesh_IncrementalMesh(shape, lin, False, ang, True)
    verts, faces, off = [], [], 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = face_cast(exp.Current())
        loc = TopLoc_Location()
        tri = tri_of(face, loc)
        if tri is not None:
            tr = loc.Transformation()
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(tr)
                verts.append((p.X(), p.Y(), p.Z()))
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                faces.append((off + a - 1, off + c - 1, off + b - 1) if rev
                             else (off + a - 1, off + b - 1, off + c - 1))
            off += tri.NbNodes()
        exp.Next()
    if not verts or not faces:
        return None
    return trimesh.Trimesh(vertices=np.asarray(verts, float), faces=np.asarray(faces, np.int64), process=False)


# Bounded libigl path for _surface_distance: only large or far-point queries leave the trimesh path.
# trimesh's candidate list grows with faces x points and with each point's distance to the surface; on the
# STAGE3 gate (5.6M-face STEP tessellation, 409k scan points, some up to 20.5 mm away) it ran past 11 GB.
_LIBIGL_FACE_POINT_PRODUCT = 1e10   # faces * points; LIGHT_BRACKET (~8e4 faces, ~1e5 points) stays on trimesh
_LIBIGL_FAR_MM = 5.0               # a query point farther than this from every mesh vertex counts as far
_LIBIGL_FAR_MIN_FACES = 250_000    # ...but only on meshes dense enough for far points to explode candidates


def _use_bounded_distance(points, mesh):
    """True when the query is large (faces x points) or has far points on a dense mesh."""
    points = np.asarray(points, float)
    nf = int(len(getattr(mesh, "faces", [])))
    if nf * len(points) >= _LIBIGL_FACE_POINT_PRODUCT:
        return True
    if nf >= _LIBIGL_FAR_MIN_FACES and len(points):
        from scipy.spatial import cKDTree
        dv, _ = cKDTree(np.asarray(mesh.vertices, float)).query(points)
        if float(np.max(dv)) > _LIBIGL_FAR_MM:
            return True
    return False


def _libigl_distance(points, mesh):
    """Unsigned point-to-surface distances from libigl, or None if unavailable / fails a sanity check.

    libigl vs trimesh equivalence rule (accepted 31 Dec 2026): p95 and max agree within tolerance, the RMS
    shift is negligible (<= 0.05 % relative), any outliers above 1 um are confined to a tiny shared-edge-tie
    fraction with no systematic bias, and the max diff is <= 25 um on shared-edge ties.  Measured on STAGE3:
    19 um max diff on a 20k near subset, libigl shorter on 29/29 differing points; both directions in
    9.4 s + 0.6 s at 5.0 GB peak where trimesh exceeded 11 GB."""
    try:
        import igl
    except ImportError:
        return None
    try:
        d2, _tri, _cp = igl.point_mesh_squared_distance(
            np.ascontiguousarray(points, dtype=float),
            np.ascontiguousarray(mesh.vertices, dtype=float),
            np.ascontiguousarray(mesh.faces, dtype=np.int64))
    except Exception:  # noqa: BLE001
        return None
    d = np.sqrt(np.maximum(np.asarray(d2, float).reshape(-1), 0.0))
    if len(d) != len(points) or not np.all(np.isfinite(d)):
        return None
    return d


def _chunked_trimesh_distance(points, mesh, chunk=2000, budget=1e6):
    """trimesh closest_point in chunks capped by estimated candidate pairs (fallback when libigl fails)."""
    import trimesh
    from scipy.spatial import cKDTree
    n = len(points)
    out = np.empty(n)
    tc = np.asarray(mesh.triangles_center, float)
    el = np.asarray(mesh.edges_unique_length, float)
    h = max(float(np.median(el)), 1e-9) if len(el) else 1.0
    d0, _ = cKDTree(tc).query(points)
    cost = 1.0 + (d0 / h) ** 2 * 3.0
    order = np.argsort(d0)
    cs = np.cumsum(cost[order])
    s0 = 0
    while s0 < n:
        base = cs[s0 - 1] if s0 else 0.0
        e = int(np.searchsorted(cs, base + budget, side="right"))
        e = min(max(e, s0 + 1), s0 + chunk, n)
        idx = order[s0:e]
        try:
            _cp, d, _t = trimesh.proximity.closest_point(mesh, points[idx])
        except MemoryError:
            if budget <= 1e4:
                raise
            budget /= 4
            continue
        out[idx] = np.abs(np.asarray(d, float))
        s0 = e
    return out


def _surface_distance(points, mesh):
    import trimesh
    points = np.asarray(points, float)
    if len(points) == 0:
        return np.zeros(0)
    if _use_bounded_distance(points, mesh):
        d = _libigl_distance(points, mesh)
        if d is not None:
            return d
        try:
            return _chunked_trimesh_distance(points, mesh)
        except Exception:  # noqa: BLE001
            from scipy.spatial import cKDTree
            dv, _ = cKDTree(np.asarray(mesh.vertices, float)).query(points)
            return np.asarray(dv, float)
    try:
        _cp, d, _tid = trimesh.proximity.closest_point(mesh, points)
        return np.abs(np.asarray(d, float))
    except Exception:  # noqa: BLE001  (e.g. proximity backend missing) -> vertex KD-tree fallback
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.asarray(mesh.vertices, float)).query(points)
        return np.asarray(d, float)


def _dense_samples(mesh, n=20000, seed=0):
    import trimesh
    pts = [np.asarray(mesh.vertices, float)]
    try:
        s, _ = trimesh.sample.sample_surface(mesh, int(n), seed=seed)
        pts.append(np.asarray(s, float))
    except Exception:  # noqa: BLE001
        pass
    return np.vstack(pts)


def estimate_scan_noise_rms(scan):
    """Local scan noise (median accepted patch rms_quadric) or None when the mesh is too small."""
    try:
        from meshsolid import scan_noise
        est = scan_noise.estimate(scan)
        summ = est.get("all")
        if summ and summ.get("median_rms_quadric") is not None:
            return float(summ["median_rms_quadric"])
    except Exception:  # noqa: BLE001
        return None
    return None


def _pipeline_report_for(step_path, report_path=None):
    """Pipeline JSON beside the STEP (LB.step -> LB.json), or an explicit report path."""
    if report_path:
        p = Path(report_path)
        return p if p.is_file() else None
    step = Path(step_path)
    cand = step.with_suffix(".json")
    return cand if cand.is_file() else None


def _round_trip_from_report(report_path):
    """Round-trip drift recorded by the pipeline: in-memory B-Rep volume vs STEP read-back.

    The pipeline stores this in step_readback, comparing the solid volume before write_step
    with the volume of the solid read back from the written STEP.
    """
    if report_path is None:
        return None, "pipeline report not found beside the STEP"
    try:
        data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, f"pipeline report unreadable: {type(exc).__name__}: {exc}"
    rb = data.get("step_readback") or {}
    before = _num(rb.get("expected_volume_mm3"))
    after = _num(rb.get("volume_mm3"))
    if before is None or after is None or before <= 0:
        return None, "pipeline report has no pre-write B-Rep volume"
    drift_pct = abs(after - before) / before * 100.0
    return {
        "round_trip_before_mm3": before,
        "round_trip_readback_mm3": after,
        "round_trip_drift_pct": drift_pct,
        "round_trip_report": str(report_path),
    }, None


def measure_step_against_mesh(part_name, scan_path, step_path, runtime_s=0.0,
                              kept_as_triangles_area_frac=0.0, kept_as_triangles_by_zone=None,
                              expected_volume_mm3=None, scan_noise_rms_mm=None,
                              report_path=None, mesh_volume_cap_pct=None, max_faces=None, max_step_mb=None):
    """Measure a written STEP against its scan and evaluate the part gate. Returns a telemetry row."""
    gate = get_part_gate(part_name)
    if max_faces is not None or max_step_mb is not None:
        if gate["part"] != "GENERIC":
            raise ValueError("--max-faces and --max-step-mb apply only to the GENERIC profile")
        if max_faces is not None:
            gate["max_faces"] = int(max_faces)
        if max_step_mb is not None:
            gate["max_step_mb"] = float(max_step_mb)
    # Structural read-back only. Do not pass the reference-mesh volume: that used to make
    # readback_ok false when the mesh volume differed by more than 0.1%.
    rb = verify_step_readback(step_path)
    metrics = {
        "readback_ok": bool(rb.get("readback_ok")),
        "valid_solid": bool(rb.get("valid_solid")),
        "n_solids": rb.get("n_solids"),
        "vol_drift_pct": None,
        "wrong_way_wires": rb.get("wrong_way_wires", 0),
        "n_faces": rb.get("n_faces"),
        "step_mb": float(rb.get("step_file_bytes") or 0) / 1.0e6,
        "runtime_s": float(runtime_s or 0.0),
        "rms_mm": None, "p95_mm": None, "within_005_pct": None, "unsupported_area_frac": None,
        "scan_noise_rms_mm": None,
        "kept_as_triangles_area_frac": kept_as_triangles_area_frac,
        "kept_as_triangles_by_zone": kept_as_triangles_by_zone,
        "volume_mm3": rb.get("volume_mm3"),
        "scan_path": str(scan_path),
        "step_path": str(step_path),
    }
    if rb.get("read_error"):
        metrics["read_error"] = rb["read_error"]

    scan = None
    try:
        scan = _load_mesh(scan_path)
    except Exception as exc:  # noqa: BLE001
        metrics["scan_error"] = f"{type(exc).__name__}: {exc}"

    step_mesh = None
    shape = _read_shape(step_path)
    if shape is not None:
        try:
            step_mesh = _tessellate(shape)
        except Exception as exc:  # noqa: BLE001
            metrics["tessellate_error"] = f"{type(exc).__name__}: {exc}"

    if (scan is not None and step_mesh is not None and len(getattr(scan, "faces", []))
            and len(step_mesh.faces)):
        scan_pts = _dense_samples(scan)
        step_pts = _dense_samples(step_mesh)
        d_scan_to_step = _surface_distance(scan_pts, step_mesh)
        d_step_to_scan = _surface_distance(step_pts, scan)
        both = np.concatenate([d_scan_to_step, d_step_to_scan])
        metrics["rms_mm"] = float(np.sqrt(np.mean(both ** 2)))
        metrics["p95_mm"] = float(np.percentile(both, 95))
        metrics["within_005_pct"] = float(100.0 * np.mean(both <= 0.05))
        thr = max(0.5, 10.0 * gate["max_rms_mm"])
        metrics["unsupported_threshold_mm"] = float(thr)
        metrics["unsupported_area_frac"] = float(np.mean(d_step_to_scan > thr))
        metrics["n_scan_samples"] = int(len(scan_pts))
        metrics["n_step_samples"] = int(len(step_pts))

    if scan_noise_rms_mm is not None:
        metrics["scan_noise_rms_mm"] = float(scan_noise_rms_mm)
        metrics["scan_noise_source"] = "override"
    elif scan is not None:
        metrics["scan_noise_rms_mm"] = estimate_scan_noise_rms(scan)
        metrics["scan_noise_source"] = "meshsolid.scan_noise.estimate"

    report = _pipeline_report_for(step_path, report_path)
    rt, rt_why = _round_trip_from_report(report)
    if rt is None:
        metrics["round_trip_status"] = "unavailable"
        metrics["round_trip_note"] = rt_why
        metrics["round_trip_drift_pct"] = None
    else:
        metrics.update(rt)
        metrics["round_trip_status"] = "measured"
        # Keep vol_drift_pct as the hard volume check, now the round-trip drift.
        metrics["vol_drift_pct"] = rt["round_trip_drift_pct"]

    readback_vol = _num(rb.get("volume_mm3"))
    ref = _num(expected_volume_mm3)
    ref_source = "expected_volume_mm3" if ref is not None else None
    if ref is None and scan is not None and bool(getattr(scan, "is_watertight", False)):
        try:
            ref = abs(float(scan.volume))
            ref_source = "scan_mesh_volume"
        except Exception:  # noqa: BLE001
            ref = None
    if ref is not None and ref > 0 and readback_vol is not None:
        metrics["mesh_volume_reference_mm3"] = ref
        metrics["mesh_volume_reference_source"] = ref_source
        metrics["mesh_volume_delta_pct"] = (readback_vol - ref) / ref * 100.0
        metrics["mesh_volume_delta_mm3"] = readback_vol - ref
    else:
        metrics["mesh_volume_delta_pct"] = None
    if mesh_volume_cap_pct is not None:
        metrics["mesh_volume_cap_pct"] = float(mesh_volume_cap_pct)

    return evaluate_part_gate(part_name, metrics, gate)


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def _csv_value(v):
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return "" if v is None else v


def exit_code_for(rows):
    statuses = [r.get("status") for r in rows]
    if not statuses or any(s == "fail" for s in statuses):
        return EXIT_FAIL
    if any(s == "not_done" for s in statuses):
        return EXIT_NOT_DONE
    return EXIT_PASS


def write_outputs(rows, json_out=None, csv_out=None):
    summary = {
        "n_parts": len(rows),
        "n_pass": sum(r.get("status") == "pass" for r in rows),
        "n_not_done": sum(r.get("status") == "not_done" for r in rows),
        "n_fail": sum(r.get("status") == "fail" for r in rows),
        "rows": rows,
    }
    summary["exit_code"] = exit_code_for(rows)
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if csv_out:
        Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: _csv_value(r.get(c)) for c in CSV_COLUMNS})
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 2C Universal Auto-Solid metrology gate harness",
                                 epilog=GENERIC_DESCRIPTION,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="JSON list of {part, scan, step, runtime_s?, kept_as_triangles_area_frac?, "
                                       "kept_as_triangles_by_zone?}")
    ap.add_argument("--part", help="LIGHT_BRACKET, STAGE3, x2b1941, shoe_last or GENERIC; "
                                   "omitted or unknown values fall back to GENERIC with a warning")
    ap.add_argument("--scan")
    ap.add_argument("--step")
    ap.add_argument("--runtime-s", type=float, default=0.0)
    ap.add_argument("--kept-as-triangles-area-frac", type=float, default=0.0)
    ap.add_argument("--expected-volume-mm3", type=float, default=None)
    ap.add_argument("--scan-noise-rms-mm", type=float, default=None,
                    help="explicit local scan noise override (mm)")
    ap.add_argument("--report", default=None,
                    help="pipeline JSON report with step_readback (default: STEP path with .json)")
    ap.add_argument("--mesh-volume-cap-pct", type=float, default=None,
                    help="optional fixture cap on the reference-mesh volume delta (percent); "
                         "hard fail only when given. Suggested 0.25 for coarse lowres_tessellation "
                         "scans of about 0.5 mm")
    ap.add_argument("--max-faces", type=_positive_override(int), default=None,
                    help="GENERIC only: override the maximum face count (default 400)")
    ap.add_argument("--max-step-mb", type=_positive_override(float), default=None,
                    help="GENERIC only: override the maximum STEP size in MB (default 15.0)")
    ap.add_argument("--json-out")
    ap.add_argument("--csv-out")
    args = ap.parse_args(argv)

    jobs = []
    if args.manifest:
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("parts", [])
        base = Path(args.manifest).resolve().parent
        for item in data:
            job = dict(item)
            for k in ("scan", "step"):
                p = Path(job[k])
                job[k] = str(p if p.is_absolute() else base / p)
            # Reports in a manifest keep their previous base: the current working directory.
            if job.get("report"):
                job["report"] = _absolute_path(job["report"])
            elif "report" not in job and args.report:
                job["report"] = _absolute_path(args.report)
            jobs.append(job)
    elif args.scan and args.step:
        jobs.append({"part": args.part, "scan": args.scan, "step": args.step, "runtime_s": args.runtime_s,
                     "kept_as_triangles_area_frac": args.kept_as_triangles_area_frac,
                     "expected_volume_mm3": args.expected_volume_mm3,
                     "scan_noise_rms_mm": args.scan_noise_rms_mm,
                     "report": _absolute_path(args.report),
                     "mesh_volume_cap_pct": args.mesh_volume_cap_pct})
        jobs[-1]["scan"] = _absolute_path(args.scan)
        jobs[-1]["step"] = _absolute_path(args.step)
    else:
        ap.error("provide --manifest or --scan and --step (with optional --part)")

    overrides = {}
    if args.max_faces is not None:
        overrides["max_faces"] = args.max_faces
    if args.max_step_mb is not None:
        overrides["max_step_mb"] = args.max_step_mb
    if overrides and any(str(j.get("part")).strip().lower() in _PART_LOOKUP for j in jobs):
        ap.error("--max-faces and --max-step-mb apply only to the GENERIC profile; "
                 "the locked part profiles cannot be overridden")

    rows = []
    for job in jobs:
        requested = job.get("part")
        normalized = str(requested).strip().lower()
        fallback = normalized not in _PART_LOOKUP and normalized != "generic"
        if fallback:
            if requested is None or str(requested).strip() == "":
                what = "--part omitted"
            else:
                what = f"unknown part {requested!r}"
            print(f"WARNING: {what}; falling back to profile: GENERIC (fallback)", file=sys.stderr)
        selected = "GENERIC" if fallback else requested
        try:
            row = measure_step_against_mesh(
                selected, job["scan"], job["step"],
                runtime_s=job.get("runtime_s", 0.0) or 0.0,
                kept_as_triangles_area_frac=job.get("kept_as_triangles_area_frac", 0.0) or 0.0,
                kept_as_triangles_by_zone=job.get("kept_as_triangles_by_zone"),
                expected_volume_mm3=job.get("expected_volume_mm3", args.expected_volume_mm3),
                scan_noise_rms_mm=job.get("scan_noise_rms_mm"),
                report_path=job.get("report", args.report),
                mesh_volume_cap_pct=job.get("mesh_volume_cap_pct", args.mesh_volume_cap_pct),
                **overrides,
            )
        except Exception as exc:  # noqa: BLE001
            msg = f"error: {type(exc).__name__}: {exc}"
            row = {"part": selected if fallback else job.get("part"), "status": "fail", "reasons": [msg],
                   "fail_reasons": [msg], "not_done_reasons": []}
        if fallback:
            row["profile"] = "GENERIC (fallback)"
            row["requested_part"] = requested
        elif normalized == "generic":
            row["profile"] = "GENERIC"
        rows.append(row)

    has_generic = any("profile" in r for r in rows)
    summary = write_outputs(rows, None if has_generic else args.json_out, args.csv_out)
    if has_generic:
        profiles = {r.get("profile", r.get("part")) for r in rows}
        summary["profile"] = profiles.pop() if len(profiles) == 1 else "mixed"
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    for r in rows:
        print(f"{r.get('part')}: {r.get('status')}" + (f" - {'; '.join(r.get('reasons') or [])}"
                                                     if r.get("reasons") else ""))
        if r.get("round_trip_status") or r.get("mesh_volume_delta_pct") is not None or r.get("warnings"):
            rt = r.get("round_trip_drift_pct")
            md = r.get("mesh_volume_delta_pct")
            print("  round_trip: %s%s" % (
                r.get("round_trip_status"),
                "" if rt is None else " drift %.6f%% (before %.6f, read-back %.6f)" % (
                    rt, r.get("round_trip_before_mm3"), r.get("round_trip_readback_mm3"))))
            if r.get("round_trip_note"):
                print("  round_trip_note: %s" % r.get("round_trip_note"))
            if md is not None:
                print("  mesh_volume_delta: %+.6f%% (%+.4f mm3 vs %s %.6f)" % (
                    md, r.get("mesh_volume_delta_mm3"), r.get("mesh_volume_reference_source"),
                    r.get("mesh_volume_reference_mm3")))
            for w in r.get("warnings") or []:
                print("  warn: %s" % w)
    if not (args.json_out or args.csv_out):
        print(json.dumps(summary, indent=2, default=str))
    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
