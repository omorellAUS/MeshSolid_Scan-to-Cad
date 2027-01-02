"""End-to-end prismatic pipeline: mesh -> regions -> primitives -> snapped -> B-rep -> STEP + report."""
from __future__ import annotations

import copy
import os
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from . import fit as F
from .build import build_solid
from .build_local import build_local
from .noise import auto_tol, auto_tol_detail
from .deviation import deviation, save_deviation_ply
from .meshio import load_mesh
from .occ_util import write_step
from .segment import MeshGraph, SegParams, region_points, segment
from .snap import snap



def cell_precheck(regions, prims_unique, cell_fallback_max=30):
    """2.0.9 PR 2: decide whether cell_decomposition should run.

    Freeform / B-spline regions, and high-complexity multi-blend parts (including
    freeform=False, where the saddle is not stored as bspline), are not sent into
    the 240 s cell budget. Simple analytic parts still run cell_decomposition.
    """
    bspline_ids = []
    blend_ids = []
    for r in regions or []:
        prim = getattr(r, "primitive", None)
        k = getattr(prim, "kind", None) if prim is not None else None
        if k in ("bspline", "freeform"):
            bspline_ids.append(int(r.id))
        if k in ("torus", "pipe", "cone"):
            blend_ids.append(int(r.id))
    n_unique = len(prims_unique or [])
    n_regions = len(regions or [])
    reasons = []
    if bspline_ids:
        reasons.append(
            f"{len(bspline_ids)} bspline/freeform region(s) {bspline_ids}: "
            "route via bspline/local trim, not cell_decomposition"
        )
    if n_unique > int(cell_fallback_max):
        reasons.append(
            f"{n_unique} unique surfaces > cell_fallback_max={int(cell_fallback_max)}: "
            "cell_decomposition would risk the 240 s budget"
        )
    if n_regions >= 24 and len(blend_ids) >= 4 and not bspline_ids:
        reasons.append(
            f"high-complexity multi-blend part ({n_regions} regions, {len(blend_ids)} cone/torus/pipe blends) "
            "without a bspline fit: skip cell_decomposition rather than burn the 240 s budget"
        )
    skip = bool(reasons)
    return {
        "skip": skip,
        "decision": "skip_cell_decomposition" if skip else "run_cell_decomposition",
        "n_regions": n_regions,
        "n_unique_surfaces": n_unique,
        "bspline_regions": bspline_ids,
        "blend_regions": blend_ids,
        "cell_fallback_max": int(cell_fallback_max),
        "reasons": reasons,
    }


@dataclass
class Params:
    tol: float | None = None     # region membership distance (mm); None = auto (4.5x estimated noise sigma)
    sharp_deg: float = 30.0
    round_tol: float = 0.03      # max change allowed when rounding a dimension (mm)
    do_round: bool = True
    snap_angle_deg: float = 2.0
    accept_rms: float | None = None   # deviation acceptance: rms <= this (default from accuracy class)
    accept_p95: float | None = None   # p95 <= this (default from accuracy class)
    accuracy: str | None = None       # None/""/auto: tightest class the measured gate meets; else a fixed class
    max_tools: int = 80          # cell-decomposition limit (fallback builder)
    # rotor balance cuts on the two end faces: "auto" = only for rotors that are not plain turned bodies
    # (bladed/toothed parts, which the revolve builder cannot build); a turned body such as a casing is
    # not balanced, and its local features are design features to model, not to exclude. "on" forces it.
    balance_cuts: str = "auto"
    # involute gears: "auto" = detect (N-fold helical periodicity + involute flank fit) and, when found,
    # build the part as a turned body with the exact gear cut in; "off" skips detection.
    gears: str = "auto"
    gear_build: str = "snapped"  # snapped (standard DP/module, PA, helix, tooth system) | free (as fitted)
    # N-fold bladed rotors (impellers): "auto" = probe before segmentation and, when found, build the hub as
    # a revolve + per-passage floor and one B-spline blade patterned N times (meshsolid.impeller)
    impeller: str = "auto"       # auto | off | on (on = Part type Impeller: build as an impeller or fail with the recogniser's reason; never fall through)
    # helical screw rotors (compressor male/female, pump screws, variable pitch): "auto" = detect (lobed
    # zone + one helicoid explains it) when no gear was found, build the fitted profile's exact helical
    # sweep into the turned body (meshsolid.screw); "off" skips detection.
    screws: str = "auto"
    splines: str = "auto"
    bearing_build: str = "full"  # full (the scanned shape) | envelope (also write <out>.envelope.step: catalogue d x D x B ring)
    notes: tuple = ()            # free-text notes copied into the report (e.g. unscanned features)
    builder: str = "auto"        # auto (2.5D extrusion, local trim, revolve, cell fallback) | extrude | local | revolve | cell
    route: str = "auto"          # auto | freeform | analytic (organic/freeform whole-body B-spline skin routing)
    split_bodies: bool = True    # multi-body STL: build each connected body on its own, multi-body STEP
    cell_fallback_max: int = 30  # use the cell fallback only for small surface counts
    seed: int = 0
    freeform: bool = True        # M4: B-spline surfaces for smooth multi-primitive clusters
    threads: bool = True         # helical thread recognition (zone -> cylinder + thread spec)
    drop_faceless_rounds: int = 2      # build retries releasing small regions that got no trimmed face
    drop_faceless_area_frac: float = 0.01
    normalise: str = "report"    # "report": compute + store the scan->normalised 4x4 only; "apply": work axis-up/nose-up in mm, outputs mapped back to the scan frame
    time_budget_s: float = 0.0   # wall-clock budget (0 = none): a watchdog process marks the report "timeout" with the stage and stops the run; stages with their own budgets scale to it. Cannot exceed run_cap_s.
    run_cap_s: float = 5400.0     # absolute ceiling, default 90 min. Always wins over time_budget_s. Hitting it is end_reason time_cap, exit 6.
    allow_approx: bool = False    # only then may a failed build write an _APPROX hull. It never passes.
    mesh_source: str | None = None   # scan | cad_export from CLI; else parts.csv. The classifier cannot set the gate.
    parts_csv: str | None = None
    balance_depth_cap_mm: float = 5.0
    balance_area_cap_mm2: float = 2500.0
    # None = off. A positive width disregards that many mm of the back face, inward from the rim.
    backface_ring_mm: float | None = None
    backface_ring: bool = False  # on with no width: scale to min(30 mm, 0.25 * outer radius)
    fuse_bench: bool = False         # opt-in OpenCASCADE parallel/glue timings; off leaves the default solid
    fuse_fast: bool = False          # off: classic fuse. on: try one parallel glue fuse, then classic
    fillets: str = "off"             # off | ladder. off leaves every edge sharp
    # 2.1.0 PR 2: opt-in crease-preserving denoising. off (default) changes nothing; on always denoises;
    # auto denoises noisy scans / hygiene-flagged meshes and skips clean CAD tessellations.
    crease_denoise: str = "off"      # off | on | auto
    # Per-stage caps (seconds). With a run budget the cap is shortened to the time still left.
    stage_limits: dict = field(default_factory=lambda: {
        "load_repair": 120.0,
        "normalise": 60.0,
        "segmentation": 300.0,
        "coaxial_refit": 600.0,
        "threads": 120.0,
        "freeform": 1200.0,
        "snapping": 120.0,
        "blends": 120.0,
        "consolidate": 60.0,
        "fit_stats": 60.0,
        "build": 600.0,
        "deviation": 300.0,
        "preview": 60.0,
        # impeller stages (2.0.8 P3): without these they fell back to the 300 s default.  3000 s leaves
        # headroom above the 1,768 s x2b1941 impeller build so valid impellers are not cut short.
        "impeller_probe": 120.0,
        "impeller": 3000.0,
    })
    stage_heartbeat_s: float = 5.0   # child-process heartbeat interval; 0 disables. A thread cannot tick during OCC.
    decimate_for_recognition: int = 300_000  # above this, recognition uses a reduced copy; deviation keeps the full mesh
    consolidate: bool = True     # pre-build: merge same-surface regions, absorb explained slivers, drop degenerate slivers
    rim_slots: str = "auto"      # flat-floored end-face pockets open to the rim: auto = cut each confident slot on non-impellers (not on a recognised impeller: face_features classifies them) | on | off


def _is_confident_impeller_probe(nb, pinfo) -> bool:
    """True when I.probe() itself accepted the mesh as a bladed rotor: nb is not None and pinfo carries the
    probe's own evidence, either
      - four ring votes, all equal to nb, nb >= 5 blades, and tangential_area_frac > 0.15 (probe()'s ok test), or
      - a splitter result (pinfo["splitter"]) with nb == 2 * n_full.
    A probe dict without these fields (e.g. {"reason": ...}) is not confident."""
    if nb is None or not isinstance(pinfo, dict):
        return False
    try:
        nb = int(nb)
        tang = float(pinfo.get("tangential_area_frac"))
    except (TypeError, ValueError):
        return False
    if tang <= 0.15:
        return False
    votes = pinfo.get("votes")
    sp = pinfo.get("splitter")
    if isinstance(sp, dict):
        try:
            return nb >= 5 and nb == 2 * int(sp.get("n_full"))
        except (TypeError, ValueError):
            return False
    if not isinstance(votes, (list, tuple)) or len(votes) != 4:
        return False
    try:
        return nb >= 5 and all(int(v) == nb for v in votes)
    except (TypeError, ValueError):
        return False


class _TurnedResult:
    """Builder result for a turned solid. ``shape`` stays off the JSON report."""

    def __init__(self, shape, info):
        self.ok = True
        self.method = "turned"
        self.shape = shape
        self.reason = ""
        self.info = info

    def to_json(self):
        return {"ok": True, "method": "turned", "features_kept": self.info.get("features_kept"),
                "features_dropped": self.info.get("features_dropped"), "section": self.info.get("section")}


def _prim_dims(p: F.Primitive):
    q = p.params
    if p.kind == "plane":
        return {"normal": q["normal"].tolist(), "offset": float(q["point"] @ q["normal"])}
    if p.kind == "cylinder":
        return {"diameter": 2 * float(q["radius"]), "axis_dir": q["axis"].tolist(),
                "axis_point": q["point"].tolist()}
    if p.kind == "sphere":
        return {"diameter": 2 * float(q["radius"]), "center": q["center"].tolist()}
    if p.kind == "torus":
        return {"major_radius": float(q["major_radius"]), "minor_radius": float(q["minor_radius"]),
                "center": q["center"].tolist(), "axis_dir": q["axis"].tolist()}
    if p.kind == "cone":
        return {"half_angle_deg": float(np.degrees(q["half_angle"])), "apex": q["apex"].tolist(),
                "axis_dir": q["axis"].tolist()}
    if p.kind == "pipe":
        return {"blend_radius": float(q["radius"]), "support_regions": [int(q["support_plane"]), int(q["support_cyl"])],
                "spine": "ellipse", "spine_center": q["center"].tolist(), "spine_major": float(q["A"]),
                "spine_minor": float(q["B"])}
    return {}


def named_dimensions(regions, clusters, prims):
    """Diameters of cylinders/spheres and distances between parallel planes (adjacent in offset + span)."""
    dims = []
    seen = set()
    for r in regions:
        p = prims[r.id]
        if p.kind in ("cylinder", "sphere") and id(p) not in seen:
            seen.add(id(p))
            dims.append({"type": "diameter", "regions": [r.id], "value": 2 * float(p.params["radius"])})
        if p.kind == "torus" and id(p) not in seen:
            seen.add(id(p))
            dims.append({"type": "torus_minor_radius", "regions": [r.id], "value": float(p.params["minor_radius"])})
            dims.append({"type": "torus_major_radius", "regions": [r.id], "value": float(p.params["major_radius"])})
        if p.kind == "pipe" and id(p) not in seen:
            seen.add(id(p))
            dims.append({"type": "blend_radius", "regions": [r.id], "value": float(p.params["radius"])})
        if p.kind == "cone" and id(p) not in seen:
            seen.add(id(p))
            dims.append({"type": "cone_half_angle_deg", "regions": [r.id],
                         "value": float(np.degrees(p.params["half_angle"]))})
    for c in clusters:
        e = np.array(c["dir"])
        ps, ids = [], set()
        for rid in c["regions"]:
            p = prims.get(rid)   # regions merged away by consolidate are gone
            if p is not None and p.kind == "plane" and id(p) not in ids:
                ids.add(id(p))
                ps.append((float(p.params["point"] @ e), rid))
        ps.sort()
        uniq = []
        for o, rid in ps:   # identical offsets (coplanar faces) count once
            if not uniq or o - uniq[-1][0] > 1e-6:
                uniq.append((o, rid))
        ps = uniq
        for (a, ra), (b, rb) in zip(ps, ps[1:]):
            dims.append({"type": "distance", "regions": [ra, rb], "direction": e.tolist(), "value": b - a})
        if len(ps) > 2:
            dims.append({"type": "span", "regions": [ps[0][1], ps[-1][1]], "direction": e.tolist(),
                         "value": ps[-1][0] - ps[0][0]})
    dims += draft_dimensions(regions, prims)
    for i, d in enumerate(dims):
        d["name"] = f"D{i + 1}"
        d["units"] = "deg" if d["type"].endswith("_deg") else "mm"
    return dims


DRAFT_MIN_DEG, DRAFT_MAX_DEG = 0.3, 20.0


def _pull_direction(regions, prims):
    """Pull (draw) direction: normal of the plane direction with the largest total area."""
    best, acc = None, []
    for r in regions:
        p = prims[r.id]
        if p.kind != "plane":
            continue
        n = np.asarray(p.params["normal"], float)
        w = float(getattr(r, "area", 0.0) or len(r.faces))
        for k, (m, tot) in enumerate(acc):
            if abs(n @ m) > np.cos(np.radians(0.5)):
                acc[k] = (m, tot + w)
                break
        else:
            acc.append((n, w))
    if acc:
        best = max(acc, key=lambda t: t[1])[0]
    return best


def _draft_deg(n, e):
    """Draft of a plane with normal n against pull direction e: 90 deg minus the n-e angle (unsigned)."""
    return float(np.degrees(np.arcsin(np.clip(abs(np.asarray(n, float) @ e), 0.0, 1.0))))


def draft_dimensions(regions, prims):
    """Draft angles of side faces: planes whose normal is DRAFT_MIN..DRAFT_MAX deg off perpendicular to
    the pull direction. Positive value; `pull_direction` is recorded so the sign convention is explicit."""
    e = _pull_direction(regions, prims)
    if e is None:
        return []
    out, seen = [], set()
    for r in regions:
        p = prims[r.id]
        if p.kind != "plane" or id(p) in seen:
            continue
        seen.add(id(p))
        a = _draft_deg(p.params["normal"], e)
        if DRAFT_MIN_DEG <= a <= DRAFT_MAX_DEG:
            out.append({"type": "draft_angle_deg", "regions": [r.id], "pull_direction": e.tolist(), "value": a})
    return out


def _raw_value(d, raw, prims_now=None):
    if d["type"] == "draft_angle_deg":
        return _draft_deg(raw[d["regions"][0]].params["normal"], np.array(d["pull_direction"]))
    if d["type"] == "diameter":
        return 2 * float(raw[d["regions"][0]].params["radius"])
    if d["type"] == "torus_minor_radius":
        return float(raw[d["regions"][0]].params["minor_radius"])
    if d["type"] == "torus_major_radius":
        return float(raw[d["regions"][0]].params["major_radius"])
    if d["type"] == "blend_radius":
        return float(prims_now[d["regions"][0]].params.get("radius_fit", np.nan))
    if d["type"] == "cone_half_angle_deg":
        return float(np.degrees(raw[d["regions"][0]].params["half_angle"]))
    e = np.array(d["direction"])
    a, b = (raw[i].params["point"] @ e for i in d["regions"])
    return float(b - a)


# progress: the last stage reached is kept in the report and echoed to stderr, so a run killed by an
# external timeout still says where it was (the CLI writes the partial report on SIGTERM)
CURRENT = {"rep": None, "report_path": None, "t0": None, "deadline": None}


def time_left(default=float("inf")):
    """Seconds left of the run's time budget (inf without one): stages with loops of OCC calls stop early
    and fall back / fail with a reason instead of being killed."""
    from . import budget
    left = budget.time_left()
    return default if left == float("inf") else left


def _stage_cap(pr, frac, max_s):
    """A stage's own cap: frac of the run's time budget, at most max_s (max_s when there is no budget)."""
    tb = float(pr.time_budget_s or 0.0)
    return min(max_s, max(30.0, frac * tb)) if tb > 0 else max_s


END_REASONS = ("ok", "crashed", "cancelled", "timed_out", "rejected_by_gate",
               "time_cap", "builder_failed", "approx_hull", "gate_rejected",
               "fillet_incomplete", "stage_limit")


def _stage_deadline(pr, stage_name):
    """Seconds this stage may use: its own limit, shortened by the run budget still left."""
    limits = getattr(pr, "stage_limits", None) or {}
    stage_cap = float(limits.get(stage_name, limits.get("default", 300.0)))
    left = time_left()
    if left == float("inf"):
        return stage_cap
    return max(5.0, min(stage_cap, left - max(30.0, 0.2 * left)))


def _warn_helical_teeth_when_gears_off(mesh, tol, rep):
    """When the user turned gears off, say so if helical teeth are still on the mesh. Does not build them."""
    try:
        from . import gear as G
        spec, _info = G.probe_helical(mesh, tol)
    except Exception as exc:  # noqa: BLE001
        rep.setdefault("warnings", []).append(f"gear check with --gears off did not finish ({type(exc).__name__})")
        return
    text = None
    try:
        from .gear import helical_teeth_warning
        text = helical_teeth_warning(spec)
    except Exception:  # noqa: BLE001
        text = None
    if text:
        rep.setdefault("warnings", []).append(text)


def _stamp_end_reason(rep):
    """Keep a known end reason. Unknown failures stay crashed."""
    cur = rep.get("end_reason")
    if cur in END_REASONS:
        return cur
    status = str(rep.get("status") or "").lower()
    failure = str(rep.get("failure") or "").lower()
    if status in {"ok", "ok_no_output"}:
        reason = "ok"
    elif status in {"timeout", "timed_out"} or "time budget" in failure or "timed out" in failure:
        reason = "timed_out"
    elif status in {"cancelled", "canceled"} or "cancelled" in failure or "canceled" in failure:
        reason = "cancelled"
    elif status != "ok" and ("acceptance" in failure or "deviates" in failure or "beyond the acceptance" in failure):
        reason = "rejected_by_gate"
    else:
        reason = "crashed"
    rep["end_reason"] = reason
    return reason


def _save_report(rep, report_path):
    _stamp_end_reason(rep)
    try:
        from .manifest import write_manifest
        write_manifest(
            rep,
            report_path,
            step_path=CURRENT.get("out_step"),
            preview_path=CURRENT.get("preview_png"),
            deviation_ply_path=CURRENT.get("deviation_ply"),
            json_default=_js,
        )
    except Exception as _ex:  # noqa: BLE001
        rep.setdefault("warnings", []).append(f"manifest generation skipped: {type(_ex).__name__}: {_ex}")
    if "stage3a_taxonomy" not in rep:
        # Stage 3A PR 2: keep the taxonomy on report.json even if manifest generation was skipped.
        try:
            from .failure_taxonomy import classify_failure_taxonomy
            rep["stage3a_taxonomy"] = classify_failure_taxonomy(rep)
        except Exception as _tx:  # noqa: BLE001
            rep.setdefault("warnings", []).append(f"stage3a taxonomy skipped: {type(_tx).__name__}: {_tx}")
    if report_path:
        Path(report_path).write_text(json.dumps(rep, indent=2, default=_js))


def _deviation(mesh, shape, labels=None, **kw):
    """Same call as ``deviation``.

    Face exclusions and labels belong to the recognition mesh, so this does not swap in the
    full-resolution mesh mid-block (that would index the wrong face list). Full-resolution
    distances are measured once, in ``_full_resolution_gate``, after this block.
    """
    return deviation(mesh, shape, labels, **kw)


def _full_resolution_gate(mesh, shape, dev, dv, dkw=None):
    """Remeasure on the untouched full mesh when recognition used a reduced copy.

    Returns ``(dev, dv, ply_mesh)``. With no reduced copy this is ``(dev, dv, mesh)`` and the
    acceptance boolean already stored on ``dev`` is left as it was, so Stage 3 still writes its STEP.
    """
    full = CURRENT.get("deviation_mesh")
    if full is None or full is mesh or shape is None or not dev:
        return dev, dv, mesh
    dev_f, _, dv_f, _, _ = deviation(full, shape, None, **(dkw or {}))
    dev["mesh_vertices_to_solid_recognition"] = dev.get("mesh_vertices_to_solid")
    dev["solid_to_mesh_recognition"] = dev.get("solid_to_mesh")
    dev["mesh_vertices_to_solid"] = dev_f["mesh_vertices_to_solid"]
    dev["solid_to_mesh"] = dev_f["solid_to_mesh"]
    dev["full_resolution"] = {"faces": int(len(full.faces)), "vertices": int(len(full.vertices)),
                              "note": "deviation measured on the full-resolution mesh; recognition used the reduced copy"}
    return dev, dv_f, full


def _stop_for_stage_budget(rep, pr, stage, report_path, t0):
    """End the run when the remaining budget cannot cover this stage. No budget: never stops."""
    left = time_left()
    if left == float("inf"):
        return False
    need = _stage_deadline(pr, stage)
    if left + 1e-9 >= need + 30.0:
        return False
    rep["status"] = "timeout"
    rep["end_reason"] = "timed_out"
    rep["failure"] = (f"timed out before {stage} (stage limit {need:.0f}s, {left:.0f}s left). No STEP written.")
    rep["seconds"] = time.time() - t0
    _stage(rep, "done")
    _save_report(rep, report_path)
    return True


def _stage(rep, name):
    import sys
    now = time.time()
    prev = CURRENT.get("open_stage")
    if prev:
        slot = rep.setdefault("stage_times", {}).get(prev)
        if isinstance(slot, dict) and slot.get("duration_s") is None:
            slot["duration_s"] = round(now - float(CURRENT.get("open_stage_t") or now), 3)
    t0 = CURRENT.get("t0") or 0
    start_s = round(now - t0, 3) if t0 else 0.0
    rep["last_stage"] = name
    rec = {"start_s": start_s, "duration_s": 0.0 if name == "done" else None}
    rep.setdefault("stage_times", {})[name] = rec
    CURRENT["open_stage"] = name
    CURRENT["open_stage_t"] = now
    print(f"[{start_s:8.1f}s] {name}", file=sys.stderr, flush=True)
    cap = CURRENT.get("run_cap_s")
    if cap and t0 and name != "done" and (now - t0) > float(cap):
        from .errors import RunCapExceeded
        rep["status"] = "timeout"
        rep["end_reason"] = "time_cap"
        rep["failure"] = f"run cap of {float(cap):g} s exceeded during stage '{name}'. No STEP written."
        rep["step"] = None
        raise RunCapExceeded(cap, name)
    if CURRENT.get("report_path"):
        from .heartbeat import set_stage
        set_stage(CURRENT["report_path"], name)
    if CURRENT.get("report_path") and name != "done":
        # checkpoint: if the process dies (e.g. a segfault inside OCC) the report still says how far it got
        import json as _json
        part = dict(rep, status="incomplete", end_reason="crashed",
                    failure=f"process ended during stage '{name}' (crash or kill)")
        try:
            Path(CURRENT["report_path"]).write_text(_json.dumps(part, indent=2, default=_js))
        except (TypeError, ValueError, OSError):
            pass


def _attempt_free_edges(b, attempts):
    """Free-edge count of a local_trim result / its attempt record, or None when unknown (< 0)."""
    fe = getattr(b, "free_edges", None)
    if fe is None and attempts:
        fe = attempts[-1].get("free_edges")
    try:
        fe = int(fe)
    except (TypeError, ValueError):
        return None
    return fe if fe >= 0 else None


class _Failed:
    ok = False
    shape = None

    def __init__(self, reason):
        self.reason = reason


def _rotor_axis(b, regions, min_frac=0.2):
    """Part axis of a turned/rotor part: the revolve builder's axis, else the largest axial surface
    if revolved surfaces coaxial with it (cylinders, cones, tori; not planes) carry >= min_frac of the
    fitted area.  None for prismatic parts."""
    if getattr(b, "axis_dir", None) is not None:
        return np.asarray(b.axis_point, float), np.asarray(b.axis_dir, float)
    ax = [r for r in regions if r.primitive is not None and r.primitive.kind in ("cylinder", "cone")]
    if not ax:
        return None
    ref = max(ax, key=lambda r: r.area)
    q = ref.primitive.params
    u = np.asarray(q["axis"], float); u /= np.linalg.norm(u)
    p0 = np.asarray(q.get("point", q.get("apex")), float)
    tot = sum(r.area for r in regions if r.primitive is not None)
    co = 0.0
    for r in regions:
        if r.primitive is None:
            continue
        k, qq = r.primitive.kind, r.primitive.params
        if k in ("cylinder", "cone", "torus"):
            a = np.asarray(qq["axis"], float); a /= np.linalg.norm(a)
            c = np.asarray(qq.get("point", qq.get("apex", qq.get("center"))), float) - p0
            if abs(a @ u) > 0.9998 and np.linalg.norm(c - (c @ u) * u) < 0.5:
                co += r.area
    return (p0, u) if tot > 0 and co / tot >= min_frac else None


def _bearing_envelope(br, out_step):
    """Catalogue envelope of a matched bearing: plain ring d x D x B on the measured axis and face plane,
    written beside the full build as <out>.envelope.step (CAD convention for bought-in bearings)."""
    from pathlib import Path
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from . import occ_util as U
    m = br["match"]
    p, u = br["axis_point"], br["axis_dir"]
    ax = gp_Ax2(gp_Pnt(*p), gp_Dir(*u))
    op = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(ax, m["D"] / 2, m["B"]).Shape(), BRepPrimAPI_MakeCylinder(ax, m["d"] / 2, m["B"]).Shape())
    op.Build()
    sh = op.Shape()
    if not U.check(sh):
        raise RuntimeError("envelope ring is not a valid solid")
    out = Path(out_step).with_suffix(".envelope.step")
    write_step(sh, out)
    return {"step": str(out), "d": m["d"], "D": m["D"], "B": m["B"], "designations": m["designations"],
            "volume_mm3": round(U.volume_precise(sh), 3), "valid": True,
            "note": "catalogue boundary dimensions, plain ring without chamfers; not the scanned shape (no deviation gate)"}


def run(input_path, out_step=None, report_path=None, params: Params | None = None,
        deviation_ply=None, preview_png=None, measurements: dict | None = None):
    from . import watchdog
    from .power import keep_awake
    pr = params or Params()
    with keep_awake():          # Windows: no system sleep while the job runs (released on exit / error)
        return _run_guarded(input_path, out_step, report_path, pr, deviation_ply, preview_png, measurements, watchdog)


def _run_guarded(input_path, out_step, report_path, pr, deviation_ply, preview_png, measurements, watchdog):
    # NOTE: the time budget is wall clock (time.time() here, in budget.py and in the watchdog), so time the PC
    # spends asleep counts against it; keep_awake() above prevents that sleep on Windows.
    from .exitcodes import effective_run_cap
    cap = effective_run_cap(getattr(pr, "run_cap_s", None))
    budget = float(pr.time_budget_s or 0.0)
    effective = cap if budget <= 0 else min(budget, cap)
    CURRENT["run_cap_s"] = effective
    CURRENT["out_step"] = out_step
    CURRENT["preview_png"] = preview_png
    CURRENT["deviation_ply"] = deviation_ply
    wd = watchdog.start(effective, report_path)
    from . import heartbeat
    try:
        hb = heartbeat.start(report_path, getattr(pr, "stage_heartbeat_s", 5.0), time.time())
    except Exception:  # noqa: BLE001
        hb = None
    from . import budget
    budget.set_deadline(time.time() + effective)
    try:
        if pr.split_bodies:
            mb = _split_bodies(input_path)
            if mb is not None:
                return _run_bodies(input_path, mb, out_step, report_path, pr, preview_png)
        return _run(input_path, out_step, report_path, pr, deviation_ply, preview_png, measurements)
    except Exception as cap_exc:
        from .errors import RunCapExceeded
        if not isinstance(cap_exc, RunCapExceeded):
            raise
        rep = CURRENT.get("rep") or {"tool": "meshsolid", "stages": {}}
        rep["status"] = "timeout"
        rep["end_reason"] = "time_cap"
        rep["failure"] = str(cap_exc) + ". No STEP written."
        rep["step"] = None
        _save_report(rep, report_path)
        return rep, None, None, [], []
    finally:
        budget.set_deadline(None)
        heartbeat.stop(hb)
        CURRENT["deviation_mesh"] = None
        CURRENT["out_step"] = None
        CURRENT["preview_png"] = None
        CURRENT["deviation_ply"] = None
        if wd is not None:
            wd.terminate()
            try:
                wd.wait(5)
            except Exception:  # noqa: BLE001
                pass


BODY_MIN_FRAC = 0.01     # bodies below 1% of the largest body's volume (and area) are debris


def _split_bodies(input_path):
    """Multi-body STL (separate printed parts, or CAD bodies exported together): the repaired mesh's
    connected components. None for a single body without debris; else (bodies, debris) as meshes."""
    from .meshio import MeshInputError
    try:
        mesh, _rep = load_mesh(input_path)
    except MeshInputError:
        return None
    parts = mesh.split(only_watertight=False)
    if len(parts) < 2:
        return None
    size = [max(abs(float(p.volume)) if p.is_watertight else 0.0, 0.0) for p in parts]
    area = [float(p.area) for p in parts]
    vmax, amax = max(size) or 1.0, max(area) or 1.0
    keep = [p for p, v, a in zip(parts, size, area) if (v >= BODY_MIN_FRAC * vmax and v > 0) or a >= 0.05 * amax]
    debris = [p for p in parts if not any(p is q for q in keep)]
    if len(keep) == 1:
        return None      # one body (+ debris): built as before, debris stays in the mesh as small regions
    # only CAD exports (exact tessellation) are split: a scan's second component is scan debris or a
    # fixture, and the scan pipeline handles it (pinion p01 has one)
    from . import facets as _FA
    _tol, _sigma, _exact = auto_tol(mesh)
    if not _FA.detect(mesh, _sigma, _exact)[1].get("cad_tessellation"):
        return None
    # nested bodies (balls inside a bearing's rings, a part inside its housing) are an assembly whose
    # analysis needs the whole mesh: no split
    ext = float(np.linalg.norm(mesh.extents))
    for i, p in enumerate(keep):
        for j, q in enumerate(keep):
            if i != j and np.all(p.bounds[0] >= q.bounds[0] - 1e-3 * ext) and np.all(p.bounds[1] <= q.bounds[1] + 1e-3 * ext):
                return None
    keep.sort(key=lambda p: -float(p.area))
    return keep, debris



def _body_worker(payload):
    """Worker for one multi-body component (same module; ProcessPool re-imports it).

    Child-process isolation keeps OCC state per body. Payload is a plain dict.
    """
    import json as _json
    bi = payload["stl"]
    step = payload["step"]
    report = payload["report"]
    pr = Params(**payload["params"])
    pr.split_bodies = False
    pr.time_budget_s = float(payload.get("time_budget_s") or 0.0)
    try:
        r, *_ = _run(bi, step, report, pr, None, None, None)
    except Exception as ex:  # noqa: BLE001
        r = {"status": "exception", "failure": f"{type(ex).__name__}: {ex}", "seconds": 0.0}
        Path(report).write_text(_json.dumps(r, indent=2, default=str))
    return r


def _run_bodies(input_path, mb, out_step, report_path, pr, preview_png):
    """Build every body on its own (own tolerance, segmentation, builder, deviation gate) and write
    the built solids as one multi-body STEP. Status ok only when every body is ok; 'partial' when some
    bodies built (the STEP holds those, the report lists the failed ones with their reasons)."""
    import tempfile
    from .occ_util import read_step
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder
    t0 = time.time()
    bodies, debris = mb
    from .support_gate import MISSING_MATERIAL_DOC as _MM_DOC
    rep = {"tool": "meshsolid", "version": __version__, "spec_version": "v3", "input": str(input_path),
           "params": asdict(pr),
           "status": "failed", "stages": {}, "unsupported_solid_pct": None, "missing_material_pct": None,
           "missing_material_definition": _MM_DOC, "multi_body": {"bodies": [], "debris": [
               {"faces": int(len(d.faces)), "area": round(float(d.area), 4)} for d in debris]}}
    CURRENT.update(rep=rep, report_path=report_path, t0=t0)
    _stage(rep, "multi_body")
    nf = sum(len(b.faces) for b in bodies) or 1
    tmp = Path(tempfile.mkdtemp(prefix="meshsolid_bodies_"))
    shapes, ok, sub_pr = [], 0, copy.copy(pr)
    sub_pr.split_bodies = False
    from . import budget
    left0 = budget.time_left()
    end = time.time() + left0 if np.isfinite(left0) else None
    # Parallel body builds across cores when MESHSOLID_BODY_JOBS>1 (each body in a
    # child process so OCC stays isolated). Default 1 keeps prior sequential behaviour.
    body_jobs = int(os.environ.get("MESHSOLID_BODY_JOBS", "1") or 1)
    body_jobs = max(1, min(body_jobs, len(bodies)))
    payloads = []
    for i, body in enumerate(bodies):
        bi = tmp / f"body{i:02d}.stl"
        body.export(bi)
        tb = 0.0
        if end is not None:
            rest = sum(len(x.faces) for x in bodies[i:]) or 1
            tb = max(30.0, (end - time.time()) * len(body.faces) / rest)
        params = asdict(sub_pr)
        params["split_bodies"] = False
        params["time_budget_s"] = float(tb)
        payloads.append({
            "i": i, "faces": int(len(body.faces)),
            "volume": round(float(body.volume), 3) if body.is_watertight else None,
            "stl": str(bi), "step": str(tmp / f"body{i:02d}.step"),
            "report": str(tmp / f"body{i:02d}.json"),
            "params": params, "time_budget_s": float(tb),
        })
    results = [None] * len(payloads)
    if body_jobs == 1 or len(payloads) == 1:
        for i, pl in enumerate(payloads):
            _stage(rep, f"multi_body: body {i + 1}/{len(bodies)}")
            if end is not None:
                budget.set_deadline(time.time() + float(pl["time_budget_s"] or 0) or end)
            try:
                results[i] = _body_worker(pl)
            except Exception as ex:  # noqa: BLE001
                results[i] = {"status": "exception", "failure": f"{type(ex).__name__}: {ex}"}
            finally:
                budget.set_deadline(end)
            CURRENT.update(rep=rep, report_path=report_path, t0=t0)
    else:
        _stage(rep, f"multi_body: {len(bodies)} bodies x{body_jobs} workers")
        from concurrent.futures import ProcessPoolExecutor, as_completed
        # Use spawn-safe module path; worker imports pipeline itself.
        with ProcessPoolExecutor(max_workers=body_jobs) as ex:
            futs = {ex.submit(_body_worker, pl): pl["i"] for pl in payloads}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    results[i] = fut.result()
                except Exception as ex:  # noqa: BLE001
                    results[i] = {"status": "exception", "failure": f"{type(ex).__name__}: {ex}"}
                CURRENT.update(rep=rep, report_path=report_path, t0=t0)
                _stage(rep, f"multi_body: finished body {i + 1}/{len(bodies)}")
    for i, (body, r) in enumerate(zip(bodies, results)):
        r = r or {"status": "exception", "failure": "no result"}
        b = (r.get("stages") or {}).get("build") or {}
        ent = {"body": i, "faces": int(len(body.faces)), "volume": round(float(body.volume), 3) if body.is_watertight else None,
               "status": r.get("status"), "failure": r.get("failure"), "method": b.get("method"),
               "n_faces": b.get("n_faces"), "deviation": ((r.get("deviation") or {}).get("solid_to_mesh") or {}).get("p95"),
               "hausdorff": (r.get("deviation") or {}).get("hausdorff"), "seconds": round(float(r.get("seconds") or 0), 1)}
        rep["multi_body"]["bodies"].append(ent)
        if r.get("status") == "ok" and (tmp / f"body{i:02d}.step").exists():
            shapes.append(read_step(str(tmp / f"body{i:02d}.step")))
            ok += 1
    rep["multi_body"]["body_jobs"] = body_jobs
    n = len(bodies)
    rep["multi_body"]["built"] = ok
    if shapes and out_step:
        comp = TopoDS_Compound()
        bb = BRep_Builder()
        bb.MakeCompound(comp)
        for sh in shapes:
            bb.Add(comp, sh)
        write_step(comp, out_step)
        rep["step"] = str(out_step)
    if ok == n:
        rep["status"] = "ok"
    elif ok:
        rep["status"] = "partial"
        rep["failure"] = f"{n - ok} of {n} bodies not built: " + "; ".join(
            f"body {e['body']} ({e['faces']} faces): {str(e['failure'])[:160]}" for e in rep["multi_body"]["bodies"] if e["status"] != "ok")
    else:
        rep["failure"] = f"none of {n} bodies built: " + "; ".join(
            f"body {e['body']}: {str(e['failure'])[:160]}" for e in rep["multi_body"]["bodies"])
    rep["stages"]["build"] = {"method": "multi_body", "ok": ok == n, "n_bodies": n, "built": ok,
                              "n_faces": sum(int(e["n_faces"] or 0) for e in rep["multi_body"]["bodies"] if e["status"] == "ok")}
    rep["seconds"] = time.time() - t0
    _stage(rep, "done")
    if report_path:
        _save_report(rep, report_path)
    return rep, None, None, [], None


def _recogniser(rep, name, status, ex=None, **kw):
    """One entry per recogniser in rep['recognisers']: 'ok' / 'none' / 'failed'. An exception inside a
    recogniser never ends the run: it becomes a 'failed' entry (type, message, innermost frames) and the
    pipeline falls through to the next method."""
    e = {"name": name, "status": status} | kw
    if ex is not None:
        import traceback as _tb
        e["error"] = f"{type(ex).__name__}: {ex}"
        e["where"] = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in _tb.extract_tb(ex.__traceback__)[-3:]]
        e["fell_through_to"] = kw.get("fell_through_to", "next method")
    rep.setdefault("recognisers", []).append(e)
    if status not in ("ok",):
        # 1.0.2a: every fall-through says why in the engine log (the job log), not only in the report
        import sys as _sys
        why = e.get("error") or e.get("reason") or "no reason given by the recogniser"
        nxt = e.get("fell_through_to") or ("general method" if status in ("none", "failed") else "")
        print(f"[recogniser] {name}: {status} - {why}" + (f" -> falls through to {nxt}" if nxt else ""),
              file=_sys.stderr, flush=True)
    return e


def _impeller_required_failure(rep, report_path, t0, mesh, why):
    """Part type = Impeller (impeller='on'): the run fails with the recogniser's reason instead of falling
    through to the general method (whose coaxial/freeform stages can take hours on a dense blade scan)."""
    rep["status"] = "failed"
    rep["end_reason"] = "builder_failed"
    detail = rep.get("failure_detail") if isinstance(rep.get("failure_detail"), dict) else {}
    rep["failure_detail"] = {
        "stage": detail.get("stage") or "impeller",
        "builder": detail.get("builder") or "recogniser",
        "reason": detail.get("reason") or str(why),
    }
    rep["failure"] = f"Part type Impeller: the impeller recogniser could not build this part - {why}"
    rep.setdefault("warnings", []).append("Part type is Impeller, so the general method was not tried. "
                                          "Set Part type to Auto to let it try (slow on dense scans).")
    rep["seconds"] = time.time() - t0
    import sys as _sys
    print(f"FAILURE: {rep['failure']}", file=_sys.stderr, flush=True)
    _stage(rep, "done")
    if report_path:
        _save_report(rep, report_path)
    return rep, None, mesh, [], np.zeros(len(mesh.faces), int)


def _run(input_path, out_step, report_path, pr, deviation_ply, preview_png, measurements):
    out = _run_core(input_path, out_step, report_path, pr, deviation_ply, preview_png, measurements)
    rep = out[0]
    nrep = rep.get("normalise") or {}
    if nrep.get("applied"):
        # everything was built in the normalised frame: STEP and deviation map back to the scan frame
        try:
            from . import normalise as _NZ
            nrep["restored"] = _NZ.restore_outputs(nrep, rep.get("step"), (rep.get("deviation_map") or {}).get("path"))
            nrep["frame_note"] = ("STEP and deviation map are in the original scan frame; axes, dimensions and "
                                  "positions in this report are in the normalised frame (map with "
                                  "transform_normalised_to_scan)")
        except Exception as ex:  # noqa: BLE001
            nrep["restore_error"] = f"{type(ex).__name__}: {ex}"
            rep["status"] = "failed"
            rep["failure"] = f"could not map the output back to the scan frame: {nrep['restore_error']}"
        if report_path:
            _save_report(rep, report_path)
    return out


def _report_step_features(rep, out_step):
    """2.1.2 Stage 3A: add a compact report-only summary of the written STEP's features."""
    try:
        if not rep.get("step_readback", {}).get("readback_ok"):
            return
        from .step_feature_extract import extract_step_features
        ext = extract_step_features(out_step, require_valid_solid=True)
        if not ext.get("ok"):
            raise ValueError(ext.get("reason") or "step_feature_extraction_failed")
        rep["step_features"] = {
            "n_features": ext["n_features"],
            "counts_by_type": ext["counts_by_type"],
            "counts_by_provenance": ext["counts_by_provenance"],
            "area_by_provenance": ext["area_by_provenance"],
            "total_area_mm2": ext["total_area_mm2"],
            "bspline_bounded_ok": sum(
                1 for f in ext["features"]
                if f.get("type") == "bspline" and (f.get("params") or {}).get("bounded_ok") is True
            ),
        }
    except Exception as exc:  # noqa: BLE001
        rep.setdefault("warnings", []).append(
            f"STEP feature report skipped ({type(exc).__name__}: {exc})")


def _probe_sew_fallback(rep, b, mesh, labels, regions=None):
    """2.1.2 W2: measure whether a triangle-fallback sew would close a failed build.

    Report only: the probe writes no files and leaves the pipeline result unchanged.
    Residual triangles are the union of unassigned triangles (labels < 0) and triangles whose
    label matches a "region" id in rep["hybrid_export"]["quarantined_regions"].

    Zones come from segment.Region data: explicit zone/role/kind/flags values naming a bore or
    datum; cylinder primitives whose mesh normals mostly point toward the axis (bore); and the
    largest-area plane region, used as the primary datum because Region has no datum field.
    All other triangles, including unassigned ones, have zone None.
    """
    try:
        t_start = time.perf_counter()
        import math
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from .sew_fallback import build_triangle_fallback_faces, sew_with_fallback

        def get(obj, name, default=None):
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        # Sew a copy so sewing cannot change the tolerances of the original debug shape.
        shape = BRepBuilderAPI_Copy(b.debug_shape, True, False).Shape()
        cast = getattr(TopoDS, "Face_s", None) or TopoDS.Face
        seen = IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher()
        primary = []
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            f = cast(exp.Current())
            if not seen.Contains(f):
                seen.Add(f)
                primary.append(f)
            exp.Next()

        V = np.asarray(mesh.vertices, dtype=float).reshape(-1, 3)
        tris = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
        lab = np.asarray(labels)
        if lab.ndim != 1 or len(lab) != len(tris):
            raise ValueError("labels must contain one region label per mesh triangle")

        hybrid = rep.get("hybrid_export")
        qrecords = hybrid.get("quarantined_regions") if isinstance(hybrid, dict) else None
        qids = set()
        for rec in qrecords or []:
            if isinstance(rec, dict) and rec.get("region") is not None:
                rid = int(rec["region"])
                if rid >= 0:
                    qids.add(rid)
        mask = lab < 0
        if qids:
            mask = mask | np.isin(lab, sorted(qids))
            residual_source = "labels<0 + hybrid_export.quarantined_regions[].region"
        else:
            residual_source = "labels<0 (no quarantined region ids in hybrid_export)"
        idx = np.flatnonzero(mask)
        residual = tris[idx]

        region_list = list(regions.values()) if isinstance(regions, dict) else list(
            regions if regions is not None else [])
        by_id = {}
        for pos, r in enumerate(region_list):
            rid = get(r, "id", pos)
            by_id[int(rid)] = r

        planes = []
        for rid, r in by_id.items():
            prim = get(r, "primitive")
            if str(get(prim, "kind", "") or "").lower() == "plane":
                area = get(r, "area", None)
                if area is not None and math.isfinite(float(area)):
                    planes.append((-float(area), rid))
        primary_datum = min(planes)[1] if planes else None

        zone_by_region = {}
        zone_by_face = []
        for i in idx:
            rid = int(lab[i])
            if rid < 0 or rid not in by_id:
                zone_by_face.append(None)
                continue
            if rid not in zone_by_region:
                r = by_id[rid]
                prim = get(r, "primitive")
                kind = str(get(prim, "kind", "") or "").strip().lower()
                tags = [get(r, "zone"), get(r, "role"), get(r, "kind"), kind]
                tags.extend(list(get(r, "flags", None) or []))
                tags = {str(t).strip().lower() for t in tags if isinstance(t, str)}
                zone = None
                if tags & {"bore", "primary_bore"}:
                    zone = "bore"
                elif tags & {"datum", "primary_datum"}:
                    zone = "datum"
                elif kind == "cylinder":
                    if "hole" in tags:
                        zone = "bore"
                    p = get(prim, "params", None) or {}
                    if zone is None and all(k in p for k in ("point", "axis")):
                        members = tris[lab == rid]
                        pts = V[members]
                        cross = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
                        axis = np.asarray(p["axis"], dtype=float)
                        norm = float(np.linalg.norm(axis))
                        if norm > 0.0:
                            axis = axis / norm
                            radial = pts.mean(axis=1) - np.asarray(p["point"], dtype=float)
                            radial = radial - np.outer(radial @ axis, axis)
                            score = np.einsum("ij,ij->i", radial, cross)
                            weights = np.linalg.norm(cross, axis=1)
                            inward = float(weights[score < 0.0].sum())
                            outward = float(weights[score > 0.0].sum())
                            if inward > outward:
                                zone = "bore"
                elif kind == "plane" and rid == primary_datum:
                    zone = "datum"
                zone_by_region[rid] = zone
            zone_by_face.append(zone_by_region[rid])

        total_area = get(mesh, "area", None)
        if total_area is None:
            all_pts = V[tris]
            total_area = float(0.5 * np.linalg.norm(
                np.cross(all_pts[:, 1] - all_pts[:, 0], all_pts[:, 2] - all_pts[:, 0]), axis=1).sum())
        tri_faces, fallback_report = build_triangle_fallback_faces(
            V, residual, total_mesh_area=float(total_area), zone_by_face=zone_by_face)
        solid, tel = sew_with_fallback(primary, tri_faces, fallback_report=fallback_report)
        would_close = bool(solid is not None and tel.get("valid_solid"))
        del solid

        def safe(o):
            if isinstance(o, dict):
                return {str(k): safe(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [safe(v) for v in o]
            if isinstance(o, np.generic):
                o = o.item()
            if isinstance(o, float) and not math.isfinite(o):
                return None
            if o is None or isinstance(o, (str, bool, int, float)):
                return o
            return str(o)

        result = {
            "would_close": would_close,
            "free_edges": tel.get("free_edges"),
            "n_shells": tel.get("n_shells"),
            "n_primary_faces": len(primary),
            "n_residual_triangles": int(len(residual)),
            "kept_as_triangles_area_frac": fallback_report.get("kept_as_triangles_area_frac"),
            "kept_as_triangles_count": fallback_report.get("kept_as_triangles_count"),
            "kept_as_triangles_by_zone": fallback_report.get("kept_as_triangles_by_zone", {}),
            "gate_ok": bool(fallback_report.get("gate_ok") and tel.get("gate_ok")),
            "gate_reason": fallback_report.get("gate_reason") or tel.get("gate_reason"),
            "runtime_s": float(time.perf_counter() - t_start),
            "residual_source": residual_source,
        }
        result = safe(result)
        json.dumps(result, allow_nan=False)
        rep["sew_fallback_probe"] = result
    except Exception as exc:  # noqa: BLE001
        rep.setdefault("warnings", []).append(
            f"sew fallback probe skipped ({type(exc).__name__}: {exc})")


def _run_organic_skin(
    mesh, pr, rep, tol, accept_rms, accept_p95, fst,
    out_step, deviation_ply, report_path, t0,
):
    """Run whole-body organic B-spline skin build, deviation gate, STEP write/readback and feature report."""
    _stage(rep, "build")
    from .organic_skin import build_organic_skin as _build_organic_skin
    ores = _build_organic_skin(mesh)
    rep["stages"]["build"] = {
        "method": ores.method,
        "ok": bool(ores.ok),
        "reason": ores.reason,
    } | dict(ores.info or {})
    if not ores.ok or ores.shape is None:
        rep["status"] = "failed"
        rep["end_reason"] = "builder_failed"
        rep["failure_detail"] = {"stage": "build", "builder": "organic_skin",
                                 "reason": str(ores.reason or "organic skin build failed")}
        rep["failure"] = f"organic freeform skin failed ({ores.reason or 'unknown'}). No STEP written."
        rep["seconds"] = time.time() - t0
        _stage(rep, "done")
        if report_path:
            _save_report(rep, report_path)
        return rep, None, mesh, [], np.zeros(len(mesh.faces), int)

    _stage(rep, "deviation")
    ts_dev = time.time()
    _org_labels = np.zeros(len(mesh.faces), int)
    _org_dkw = {"lin": 0.02, "ang": 0.15}
    dev, _prd, dv, _fdev, _sm = _deviation(mesh, ores.shape, _org_labels, **_org_dkw)
    rep["deviation"] = dev | {"seconds": time.time() - ts_dev}
    vd = dev["mesh_vertices_to_solid"]
    s2m = dev["solid_to_mesh"]
    from .accuracy import apply_auto_selection
    accept_rms, accept_p95 = apply_auto_selection(
        rep, pr.accuracy, vd.get("rms"), vd.get("p95"), accept_rms, accept_p95,
        explicit_rms=pr.accept_rms, explicit_p95=pr.accept_p95, tol=tol)
    _org_sag = float((fst or {}).get("sag_p90") or 0.0)
    lim_s2m = accept_p95 + _org_sag
    accepted = vd["rms"] <= accept_rms and vd["p95"] <= accept_p95 and s2m["p95"] <= lim_s2m
    rep["deviation"]["acceptance"] = {
        "basis": "organic whole-body B-spline skin; accuracy-class gates",
        "rms_limit": float(accept_rms), "p95_limit": float(accept_p95),
        "solid_to_mesh_p95_limit": float(lim_s2m),
        "passed": bool(accepted),
        "accuracy": (rep.get("accuracy") or {}).get("class"),
    }
    _, dv, ply_mesh = _full_resolution_gate(mesh, ores.shape, rep["deviation"], dv, _org_dkw)
    if deviation_ply and dv is not None:
        vmax = save_deviation_ply(ply_mesh, dv, deviation_ply)
        rep["deviation_map"] = {"path": str(deviation_ply), "color_range_mm": [-vmax, vmax]}
    if accepted and out_step:
        write_step(ores.shape, out_step)
        rep["step"] = str(out_step)
        try:
            from .solid_check import verify_step_readback
            from .occ_util import volume as _rb_volume
            _expected_vol = abs(float(_rb_volume(ores.shape)))
            _mesh_vol = abs(float(mesh.volume)) if getattr(mesh, "is_watertight", False) else None
            _rb = verify_step_readback(out_step, expected_volume=_expected_vol or _mesh_vol)
            if _mesh_vol is not None:
                _rb["mesh_volume_mm3"] = _mesh_vol
            rep["step_readback"] = _rb
        except Exception as _rb_ex:  # noqa: BLE001
            rep["step_readback"] = {"readback_ok": False, "read_error": f"{type(_rb_ex).__name__}: {_rb_ex}"}
        _report_step_features(rep, out_step)
        rep["status"] = "ok"
        rep["end_reason"] = "ok"
    elif not accepted:
        rep["status"] = "failed"
        rep["end_reason"] = "rejected_by_gate"
        rep["failure"] = ("organic skin solid is valid but deviates from the mesh beyond acceptance limits; "
                          "STEP not written")
    else:
        rep["status"] = "ok_no_output"
        rep["end_reason"] = "ok"
    rep["seconds"] = time.time() - t0
    _stage(rep, "done")
    if report_path:
        _save_report(rep, report_path)
    return rep, (ores.shape if accepted else None), mesh, [], _org_labels


def _run_core(input_path, out_step, report_path, pr, deviation_ply, preview_png, measurements):
    t0 = time.time()
    from .support_gate import MISSING_MATERIAL_DOC
    rep = {"tool": "meshsolid", "version": __version__, "spec_version": "v3", "input": str(input_path),
           "params": asdict(pr), "status": "failed", "stages": {},
           "unsupported_solid_pct": None, "missing_material_pct": None,
           "missing_material_definition": MISSING_MATERIAL_DOC}
    CURRENT.update(rep=rep, report_path=report_path, t0=t0)
    _stage(rep, "load_repair")
    from .meshio import MeshInputError
    try:
        mesh, mrep, raw_mesh = load_mesh(input_path, return_raw=True)
    except MeshInputError as e:
        rep["status"] = "failed"
        rep["failure"] = f"input mesh: {e}. No STEP written."
        rep["input_error"] = str(e)
        rep["end_reason"] = "crashed"
        rep["seconds"] = time.time() - t0
        _stage(rep, "done")
        _save_report(rep, report_path)
        return rep, None, None, [], None
    from . import normalise as _NZ
    try:
        rep["units"] = _NZ.check_units(mesh)
    except Exception as ex:  # noqa: BLE001
        rep.setdefault("warnings", []).append(f"units check skipped ({type(ex).__name__}: {ex})")
    working_faces = int(len(mesh.faces))
    CURRENT["deviation_mesh"] = None
    try:
        rec, dev, dinfo = _NZ.recognition_meshes(mesh, int(getattr(pr, "decimate_for_recognition", 300_000) or 300_000))
    except Exception as ex:  # noqa: BLE001
        rec, dev, dinfo = mesh, mesh, None
        rep.setdefault("warnings", []).append(f"recognition reduction skipped ({type(ex).__name__}: {ex})")
    if dinfo:
        rep["decimation"] = dinfo
        CURRENT["deviation_mesh"] = dev
        mesh = rec
    # 2.1.2 Step 0B: when repair changed the surface (removed/added triangles), pin deviation to the
    # untouched raw input scan instead of the repaired working copy.
    from .meshio import repair_changed_surface
    repair_altered = repair_changed_surface(mrep)
    if repair_altered and raw_mesh is not None:
        CURRENT["deviation_mesh"] = raw_mesh.copy()
    _stage(rep, "normalise")
    try:
        mesh, rep["normalise"] = _NZ.apply(mesh, getattr(pr, "normalise", "report") or "report")
        if (rep.get("normalise") or {}).get("applied") and CURRENT.get("deviation_mesh") is not None:
            full = CURRENT["deviation_mesh"].copy()
            full.apply_transform(np.asarray(rep["normalise"]["transform_scan_to_normalised"], float))
            CURRENT["deviation_mesh"] = full
    except Exception as ex:  # noqa: BLE001
        rep["normalise"] = {"mode": getattr(pr, "normalise", "report"), "applied": False,
                            "error": f"{type(ex).__name__}: {ex}"}
    sigma, exact = None, None
    _tol_detail = None
    if pr.tol is None:
        _tol_detail = auto_tol_detail(mesh)
        tol, sigma, exact = _tol_detail["tol"], _tol_detail["sigma"], _tol_detail["exact"]
    else:
        tol = pr.tol
    from . import device as _D
    rep["device"] = _D.report()
    rep["tolerance"] = {"tol": tol, "noise_sigma_est": sigma, "exact_mesh_detected": exact, "auto": pr.tol is None}
    CURRENT["backface_ring_mask"] = None
    ring_mm = getattr(pr, "backface_ring_mm", None)
    if ring_mm is not None or getattr(pr, "backface_ring", False):
        from .balance_ring import BackfaceRingError, detect_backface_ring
        from .metrology import rotation_axis
        try:
            centre, direction = rotation_axis(mesh)
            ring = detect_backface_ring(mesh.vertices, centre, direction, ring_mm,
                                        normals=np.asarray(mesh.vertex_normals, float))
        except BackfaceRingError as exc:
            rep["status"] = "failed"
            rep["end_reason"] = "crashed"
            rep["failure"] = str(exc)
            rep["seconds"] = time.time() - t0
            _stage(rep, "done")
            _save_report(rep, report_path)
            return rep, None, None, [], None
        except ValueError as exc:
            rep["status"] = "failed"
            rep["end_reason"] = "crashed"
            rep["failure"] = str(exc)
            rep["seconds"] = time.time() - t0
            _stage(rep, "done")
            _save_report(rep, report_path)
            return rep, None, None, [], None
        rep["backface_ring"] = ring["public"]
        CURRENT["backface_ring_mask"] = np.asarray(ring["mask"], bool)
    # CAD-tessellated STL (prints exported from CAD): tolerance from the facet chord sag, smooth faceted
    # skins routed to the freeform path (meshsolid.facets)
    from . import facets as _FA
    faceted, fst = _FA.detect(mesh, sigma, exact, pr.sharp_deg)
    _diag = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    if fst.get("cad_tessellation") and fst.get("facet_width_median", 0.0) < 0.005 * _diag:
        # a fine tessellation (facets < 0.5% of the part; exact CAD meshes like the coupling, remeshed
        # scans like s07): the noise-based tolerance is already right and plain segmentation explains it;
        # faceted mode is for coarse CAD exports
        faceted = False
        fst = dict(fst, faceted=False, cad_tessellation=False, fine_exact_tessellation=True)
    rep["tolerance"]["cad_tessellation"] = fst
    if fst["cad_tessellation"] and pr.tol is None:
        tol = _FA.tolerance(fst, float(np.linalg.norm(np.ptp(mesh.vertices, axis=0))))
        rep["tolerance"]["tol"] = tol
        rep["tolerance"]["from"] = "facet chord sag (CAD tessellation)"
    from .accuracy import resolve_gates
    _gates = resolve_gates(pr.accuracy, tol, pr.accept_rms, pr.accept_p95)
    # input class is a cross-check. The declared source (CLI or parts.csv) is authoritative.
    # The classifier never sets or tightens the acceptance gate.
    try:
        from . import input_class as _IC
        from .mesh_source import apply_cross_check, gates_for_declared_scan, lookup_parts_csv, normalize_source
        _ic = _IC.classify(mesh, sigma, exact, fst)
        _ne, _nsrc = _IC.effective_noise(_ic, sigma)
        _ic["noise_sigma_effective_mm"] = None if _ne is None else round(_ne, 5)
        _ic["noise_source"] = _nsrc
        rep["tolerance"]["noise_sigma_effective"] = _ic["noise_sigma_effective_mm"]
        declared = normalize_source(getattr(pr, "mesh_source", None))
        if declared is None and getattr(pr, "parts_csv", None):
            import hashlib
            digest = hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
            declared = lookup_parts_csv(pr.parts_csv, digest)
            _ic["parts_csv"] = str(pr.parts_csv)
            _ic["input_mesh_sha256"] = digest
        _gates, cross = apply_cross_check(_ic, _gates, declared)
        if _tol_detail is not None and cross["source"] == "scan":
            _reason = "exact mesh" if _tol_detail["exact"] else (
                "facet sag" if str((rep.get("tolerance") or {}).get("from") or "").startswith("facet")
                else "classifier")
            _gates, _gwarn = gates_for_declared_scan(cross["source"], _gates, _tol_detail["scan_tol"], reason=_reason)
            if _gates.get("exact_mesh_gate_ignored"):
                rep["tolerance"]["exact_mesh_tol"] = _tol_detail["tol"]
                rep["tolerance"]["gate_tol"] = _gates["tol"]
                rep["tolerance"]["gate_note"] = ("acceptance gate uses the scan-noise tolerance; "
                                                 "exact-mesh / sag was not allowed to tighten it")
            if _gwarn:
                rep.setdefault("warnings", []).append(_gwarn)
                print("WARNING: " + _gwarn, flush=True)
        _ic["declared_source"] = cross["source"]
        _ic["cross_check"] = cross
        _ic["gates"] = "scan-noise (exact mesh did not tighten)" if _gates.get("exact_mesh_gate_ignored") else "unchanged"
        _ic["source"] = cross["source"]
        rep["mesh_source"] = cross["source"]
        rep["input_class"] = _ic
        if cross.get("warning"):
            rep.setdefault("warnings", []).append(cross["warning"])
            print("WARNING: " + cross["warning"], flush=True)
        print(f"[input-class] classifier {_ic['class']}: {_ic['reason']}; declared source {cross['source']}; "
              f"noise {_ic['noise_sigma_effective_mm']} mm ({_nsrc}); gates {_ic['gates']} "
              f"(rms<={_gates['rms_limit']:.4f}, p95<={_gates['p95_limit']:.4f})", flush=True)
    except Exception as _e:  # noqa: BLE001
        rep["input_class"] = {"error": f"{type(_e).__name__}: {_e}"}
    accept_rms = _gates["rms_limit"]
    accept_p95 = _gates["p95_limit"]
    rep["accuracy"] = _gates
    from .accuracy import stamp_gate
    stamp_gate(rep, _gates)

    rep["stages"]["load_repair"] = asdict(mrep)
    try:
        from .manifest import inspect_mesh_hygiene
        rep["stages"]["hygiene"] = inspect_mesh_hygiene(mesh, mrep)
    except Exception as _ex:  # noqa: BLE001
        rep["stages"]["hygiene"] = {"hygiene_status": "unknown", "error": f"{type(_ex).__name__}: {_ex}"}
    # 2.1.0 PR 2: opt-in crease-preserving denoise, after hygiene/normalise and before segmentation.
    # Default "off": the mesh object is passed through untouched.
    _cd_mode = str(getattr(pr, "crease_denoise", "off") or "off")
    if _cd_mode.strip().lower() == "off":
        from .crease_denoise import run_crease_denoise_stage
        mesh, rep["stages"]["crease_denoise"] = run_crease_denoise_stage(
            mesh, "off", rep["stages"].get("hygiene"), rep.get("input_class"))
    else:
        try:
            from .crease_denoise import run_crease_denoise_stage
            mesh, rep["stages"]["crease_denoise"] = run_crease_denoise_stage(
                mesh, _cd_mode, rep["stages"].get("hygiene"), rep.get("input_class"))
        except Exception as _cd_ex:  # noqa: BLE001
            rep["stages"]["crease_denoise"] = {"applied": False, "mode": _cd_mode,
                                               "reason": f"error:{type(_cd_ex).__name__}: {_cd_ex}"}
    rep["mesh"] = {"vertices": len(mesh.vertices), "faces": len(mesh.faces),
                   "bounds": mesh.bounds.tolist(), "area": float(mesh.area),
                   "volume": float(mesh.volume) if mesh.is_watertight else None}
    if not mrep.watertight:
        rep["warnings"] = ["mesh is not watertight after repair; inside/outside classification may be wrong"]
    # 2.1.2 Step 0B: structured ingest checks (non-fatal) and raw-scan reference hygiene.
    _units = rep.get("units") or {}
    rep["ingest"] = {
        "units": _units.get("unit", "mm"),
        "largest_extent_mm": _units.get("largest_extent_mm"),
        "mis_scaled": bool(_units.get("mis_scaled", False)),
        "winding_consistent": bool(mrep.winding_consistent),
        "non_manifold_edges": int(mrep.non_manifold_edges),
        "non_manifold_repaired": int(mrep.non_manifold_repaired),
        "raw_faces": int(len(raw_mesh.faces)) if raw_mesh is not None else None,
        "working_faces": int(working_faces),
        "raw_reference_preserved": bool(raw_mesh is not None),
        "repair_changed_surface": bool(repair_altered),
        "deviation_reference": ("raw_scan" if repair_altered else
                                ("full_resolution_working" if dinfo else "working_mesh")),
    }
    if rep["ingest"]["mis_scaled"]:
        rep.setdefault("warnings", []).append(
            "ingest: mesh size suggests the units are not millimetres ("
            + str(_units.get("note") or "confirm units") + "); the mesh was not rescaled")
    if not rep["ingest"]["winding_consistent"]:
        rep.setdefault("warnings", []).append(
            "ingest: face winding is not consistent after repair; inside/outside may be unreliable")
    if rep["ingest"]["non_manifold_edges"] > 0:
        rep.setdefault("warnings", []).append(
            f"ingest: {rep['ingest']['non_manifold_edges']} non-manifold edges (>2 faces) remain after repair")

    if pr.notes:
        rep["notes"] = list(pr.notes)
    # Smooth faceted-CAD skins (coarse CAD tessellation of printed/loftable parts): try
    # section loft first. Acceptance uses the accuracy-class gates (machined vs printed).
    # On failure, fall through to the existing prismatic/freeform path so machined and
    # scan regressions stay identical.
    from .organic_skin import should_route_organic as _should_route_organic
    _route_mode = getattr(pr, "route", "auto")
    if _route_mode == "auto" and pr.builder != "auto":
        _organic_routed, _organic_route_info = False, {"route_mode": "auto", "reason": f"explicit_builder:{pr.builder}"}
    else:
        _organic_routed, _organic_route_info = _should_route_organic(mesh, _route_mode)
    rep["stages"]["organic_route"] = _organic_route_info
    if faceted and fst.get("cad_tessellation") and not _organic_routed:
        _stage(rep, "loft_skin")
        t_loft = time.time()
        loft_info = {"tried": True, "accepted": False}
        try:
            from . import loft as _LOFT
            from .occ_util import check as _occ_check, volume as _occ_vol, count as _occ_count
            from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE
            budget = pr.time_budget_s if pr.time_budget_s and pr.time_budget_s > 0 else 120.0
            budget = float(min(max(budget, 30.0), 300.0 if pr.accuracy == "printed" else 180.0))
            lres = _LOFT.build_loft(
                mesh, tol, corner_deg=0.0, max_sections=48, time_budget=budget,
                self_check=True, accuracy=pr.accuracy)
            loft_info.update({
                "ok": bool(lres.ok),
                "reason": (lres.reason or "")[:240],
                "method": getattr(lres, "method", None),
                "self_check": lres.self_check,
                "n_slabs": len(getattr(lres, "slabs", None) or []),
                "vol_ratio": (None if not lres.mesh_volume else round(float(lres.volume) / float(lres.mesh_volume), 4)),
                "seconds": round(time.time() - t_loft, 2),
                "pockets": getattr(lres, "pockets", None),
            })
            if lres.ok and lres.shape is not None and _occ_check(lres.shape):
                nsol = int(_occ_count(lres.shape, TopAbs_SOLID))
                if nsol == 1:
                    sc = lres.self_check or {}
                    vd_rms = float(sc.get("rms", 1e9))
                    vd_p95 = float(sc.get("mesh_vertices_to_solid_p95", 1e9))
                    s2m_p95 = float(sc.get("solid_to_mesh_p95", 1e9))
                    from .accuracy import apply_auto_selection
                    accept_rms, accept_p95 = apply_auto_selection(
                        rep, pr.accuracy, vd_rms, vd_p95, accept_rms, accept_p95,
                        explicit_rms=pr.accept_rms, explicit_p95=pr.accept_p95, tol=tol)
                    lim_s2m = float(sc.get("solid_to_mesh_p95_limit", accept_p95))
                    accepted = (vd_rms <= accept_rms and vd_p95 <= accept_p95 and s2m_p95 <= lim_s2m)
                    loft_info["accepted"] = bool(accepted)
                    loft_info["n_solids"] = nsol
                    loft_info["volume"] = float(_occ_vol(lres.shape))
                    loft_info["n_faces"] = int(_occ_count(lres.shape, TopAbs_FACE))
                    rep["stages"]["loft_skin"] = loft_info
                    rep["stages"]["build"] = {
                        "method": "section_loft", "ok": bool(accepted),
                        "brepcheck_valid": True, "n_solids": nsol,
                        "volume": loft_info["volume"], "n_faces": loft_info["n_faces"],
                        "seconds": loft_info["seconds"],
                        "reason": None if accepted else (lres.reason or "loft gates failed"),
                    }
                    rep["deviation"] = {
                        "mesh_vertices_to_solid": {
                            "rms": vd_rms, "p95": vd_p95,
                            "max": sc.get("hausdorff"),
                        },
                        "solid_to_mesh": {"p95": s2m_p95},
                        "hausdorff": sc.get("hausdorff"),
                        "acceptance": {
                            "basis": "section loft self_check; accuracy-class gates",
                            "rms_limit": accept_rms, "p95_limit": accept_p95,
                            "solid_to_mesh_p95_limit": lim_s2m,
                            "passed": bool(accepted),
                            "accuracy": (rep.get("accuracy") or {}).get("class"),
                        },
                        "from": "loft_self_check",
                    }
                    if accepted and out_step:
                        write_step(lres.shape, out_step)
                        rep["step"] = str(out_step)
                        rep["status"] = "ok"
                    elif accepted:
                        rep["status"] = "ok_no_output"
                    else:
                        rep["status"] = "failed"
                        rep["failure"] = (lres.reason or "section loft built but missed accuracy gates")
                    # Only early-return on accept; otherwise fall through so freeform can try.
                    if accepted:
                        rep["seconds"] = time.time() - t0
                        _stage(rep, "done")
                        if report_path:
                            _save_report(rep, report_path)
                        return rep, lres.shape, mesh, [], np.zeros(len(mesh.faces), int)
                else:
                    loft_info["reason"] = f"loft n_solids={nsol}"
            else:
                loft_info.setdefault("reason", (lres.reason or "loft not ok")[:240])
        except Exception as ex:  # noqa: BLE001
            loft_info["error"] = f"{type(ex).__name__}: {ex}"
            loft_info["seconds"] = round(time.time() - t_loft, 2)
        loft_info["fallback"] = "prismatic_freeform"
        rep["stages"]["loft_skin"] = loft_info

    if pr.impeller != "off" and getattr(pr, "route", "auto") != "freeform":
        _stage(rep, "impeller_probe")
        from . import impeller as I
        tp = time.time()
        impeller_mesh = CURRENT.get("deviation_mesh") if CURRENT.get("deviation_mesh") is not None else mesh
        try:
            nb, pinfo = I.probe(impeller_mesh)
        except Exception as ex:  # noqa: BLE001
            nb, pinfo = None, {"reason": f"probe exception: {type(ex).__name__}: {ex}"}
            _recogniser(rep, "impeller_probe", "failed", ex,
                        fell_through_to="none (Part type Impeller)" if pr.impeller == "on" else "gear / screw / prismatic")
        rep["stages"]["impeller_probe"] = pinfo | {"blades": nb, "seconds": round(time.time() - tp, 2)}
        if nb is not None:
            if CURRENT.get("deviation_mesh") is not None:
                rep.setdefault("notes", []).append("impeller recognition used the full un-decimated mesh")
            _stage(rep, "impeller")
            from .impeller_run import run_impeller
            rep_before = copy.deepcopy(rep)
            try:
                rep, shape = run_impeller(impeller_mesh, rep, pr, tol, accept_rms, accept_p95, out_step, deviation_ply,
                                          preview_png, input_path, measurements, pr.notes, nb, pinfo)
            except Exception as ex:  # noqa: BLE001
                from .errors import BladeTrimTimeout, BuilderFailed
                rep = rep_before
                if isinstance(ex, BuilderFailed):
                    rep["end_reason"] = "builder_failed"
                    rep["failure_detail"] = {"stage": ex.stage, "builder": ex.builder, "reason": ex.reason}
                if isinstance(ex, BladeTrimTimeout):
                    # the blade-trim worker was killed at its cap: stop with builder_failed (exit 4) instead of
                    # spending the general method's time on a part the impeller builder already recognised
                    rep["status"] = "failed"
                    rep["failure"] = f"impeller blade trim stopped: {ex.reason}. No STEP written."
                    rep["blade_trim_timeout"] = {"timeout_s": ex.timeout_s, "step": ex.step}
                    rep.setdefault("impeller", {})
                    if isinstance(rep["impeller"], dict):
                        rep["impeller"]["blade_trim_timeout"] = {"timeout_s": ex.timeout_s, "step": ex.step}
                    _recogniser(rep, "impeller", "failed", ex, blades=nb, fell_through_to="none (blade-trim time cap)")
                    rep["seconds"] = time.time() - t0
                    print(f"FAILURE: {rep['failure']}", file=sys.stderr, flush=True)
                    _stage(rep, "done")
                    if report_path:
                        _save_report(rep, report_path)
                    return rep, None, mesh, [], np.zeros(len(mesh.faces), int)
                _recogniser(rep, "impeller", "failed", ex, blades=nb,
                            fell_through_to="none (Part type Impeller)" if pr.impeller == "on" else "gear / screw / prismatic")
                if pr.impeller == "on":
                    return _impeller_required_failure(rep, report_path, t0, mesh, f"{type(ex).__name__}: {ex}")
                if pr.impeller == "auto" and _is_confident_impeller_probe(nb, pinfo):
                    # 2.0.8 P5: the probe confidently recognised an impeller and its builder raised; stop with
                    # builder_failed (exit 4) instead of spending the general method on it
                    rep["status"] = "failed"
                    rep["end_reason"] = "builder_failed"
                    detail = rep.get("failure_detail") if isinstance(rep.get("failure_detail"), dict) else {}
                    rep["failure_detail"] = {"stage": detail.get("stage") or "impeller",
                                             "builder": detail.get("builder") or "impeller",
                                             "reason": detail.get("reason") or f"{type(ex).__name__}: {ex}"}
                    rep["failure"] = (f"impeller recognised ({nb} blades) but the impeller builder failed: "
                                      f"{type(ex).__name__}: {ex}. No STEP written.")
                    rep.setdefault("recognisers", [])
                    if rep["recognisers"] and rep["recognisers"][-1].get("name") == "impeller":
                        rep["recognisers"][-1]["fell_through_to"] = "none (confident impeller probe)"
                    rep["seconds"] = time.time() - t0
                    print(f"FAILURE: {rep['failure']}", file=sys.stderr, flush=True)
                    _stage(rep, "done")
                    if report_path:
                        _save_report(rep, report_path)
                    return rep, None, mesh, [], np.zeros(len(mesh.faces), int)
                rep.setdefault("warnings", []).append(
                    f"impeller recognition failed ({type(ex).__name__}: {ex}); continuing with the general method")
                CURRENT.update(rep=rep, report_path=report_path, t0=t0)
            else:
                _rec_status = "ok" if rep.get("status") == "ok" else "built, gate failed"
                _rec_kw = {"blades": nb}
                if _rec_status != "ok":
                    _why = rep.get("failure") or rep.get("end_reason")
                    if _why:
                        _rec_kw["reason"] = _why
                _recogniser(rep, "impeller", _rec_status, **_rec_kw)
                rep["seconds"] = time.time() - t0
                _stage(rep, "done")
                if report_path:
                    _save_report(rep, report_path)
                return rep, shape, mesh, [], np.zeros(len(mesh.faces), int)
        else:
            why = pinfo.get("reason") or "probe found no N-fold blades"
            if pinfo.get("votes") is not None:
                why += f" (ring votes {pinfo.get('votes')}, tangential area {pinfo.get('tangential_area_frac')})"
            _recogniser(rep, "impeller", "none", reason=why,
                        fell_through_to="none (Part type Impeller)" if pr.impeller == "on" else "gear / screw / prismatic")
            if pr.impeller == "on":
                return _impeller_required_failure(rep, report_path, t0, mesh, why)

    if _organic_routed:
        return _run_organic_skin(
            mesh, pr, rep, tol, accept_rms, accept_p95, fst,
            out_step, deviation_ply, report_path, t0,
        )

    # gear / screw rotor recognition works on the mesh alone, so it runs before segmentation; a screw
    # rotor's helicoid flanks are then left out of segmentation (they are modelled by the sweep)
    _stage(rep, "gear_screw_detect")
    gear_spec = None
    if pr.gears == "off":
        _warn_helical_teeth_when_gears_off(mesh, tol, rep)
    if pr.gears != "off":
        from . import gear as G
        tg = time.time()
        try:
            gear_spec, ginfo = G.analyse(mesh, tol)
        except Exception as ex:  # noqa: BLE001
            gear_spec, ginfo = None, {"reason": f"exception: {type(ex).__name__}: {ex}"}
            _recogniser(rep, "gear", "failed", ex, fell_through_to="screw / prismatic")
        rep["gear"] = ({"detected": True, "build_from": pr.gear_build} | G.to_json(gear_spec) | {"acceptance": ginfo}
                       if gear_spec is not None else {"detected": False} | ginfo)
        rep["gear"]["seconds"] = round(time.time() - tg, 2)
    screw_spec = None
    if pr.screws != "off" and gear_spec is None:
        from . import screw as SC
        tg = time.time()
        try:
            screw_spec, sinfo = SC.analyse(mesh, tol)
        except Exception as ex:  # noqa: BLE001
            screw_spec, sinfo = None, {"reason": f"exception: {type(ex).__name__}: {ex}"}
            _recogniser(rep, "screw_rotor", "failed", ex, fell_through_to="prismatic")
        rep["screw_rotor"] = ({"detected": True} | SC.to_json(screw_spec) | {"acceptance": sinfo}
                              if screw_spec is not None else {"detected": False} | sinfo)
        rep["screw_rotor"]["seconds"] = round(time.time() - tg, 2)
    special = gear_spec is not None or screw_spec is not None
    if _stop_for_stage_budget(rep, pr, "segmentation", report_path, t0):
        return rep, None, mesh, [], None
    _stage(rep, "segmentation")
    sp = SegParams(sharp_deg=pr.sharp_deg, tol=tol, strict_torus=bool(fst.get("cad_tessellation")))
    ts = time.time()
    if screw_spec is not None:
        from .gear import cyl as _cyl
        r_, _, z_ = _cyl(np.asarray(mesh.triangles_center), np.asarray(screw_spec.axis_point), np.asarray(screw_spec.axis_dir))
        zone = (z_ > screw_spec.z_a - 0.3) & (z_ < screw_spec.z_b + 0.3) & (r_ > screw_spec.r_root - 0.5)
        keep = np.flatnonzero(~zone)
        sub = mesh.submesh([keep], append=True, repair=False)
        regions, sub_labels, sinfo = segment(sub, sp, rng_seed=pr.seed)
        labels = -np.ones(len(mesh.faces), int); labels[keep] = sub_labels
        for r_reg in regions:
            r_reg.faces = keep[r_reg.faces]
        sinfo = sinfo | {"screw_zone_faces_not_segmented": int(zone.sum())}
    else:
        regions, labels, sinfo = segment(mesh, sp, rng_seed=pr.seed)
    rep["stages"]["segmentation"] = sinfo | {"regions": len(regions), "seconds": time.time() - ts}
    _stage(rep, "coaxial_refit")
    g = MeshGraph(mesh)
    from .coaxial import coaxial_refit
    from . import budget as _B
    # 1.0.2a: capped to a share of the run's budget (KK&K run: 37 min here before freeform used the rest)
    _cap = _B.stage_budget(_B.env_cap("MESHSOLID_COAXIAL_CAP_S", _stage_cap(pr, 0.10, 600.0)))
    rep["stages"]["coaxial_refit"] = coaxial_refit(g, labels, regions, tol, deadline=time.time() + _cap)
    if rep["stages"]["coaxial_refit"] and rep["stages"]["coaxial_refit"][-1].get("stopped"):
        print(f"[stage] coaxial_refit stopped at its {_cap:.0f} s cap", file=sys.stderr, flush=True)
    # thread recognition: helical zones -> one cylinder (major dia external / minor internal) + spec
    _stage(rep, "threads")
    thread_specs = []
    if pr.threads:
        from .thread import detect_threads, apply_threads, spec_json
        from .segment import Region
        tt = time.time()
        try:
            thread_specs = detect_threads(mesh, regions, labels, tol)
            if thread_specs:
                regions2, labels2 = apply_threads(mesh, regions, labels, thread_specs, Region)
                regions, labels = regions2, labels2
        except Exception as ex:  # noqa: BLE001
            thread_specs = []
            _recogniser(rep, "threads", "failed", ex, fell_through_to="plain surfaces")
        rep["threads"] = [spec_json(s_) for s_ in thread_specs]
        rep["stages"]["threads"] = {"found": len(thread_specs), "seconds": time.time() - tt,
                                    "regions_after": len(regions)}
    # M4 freeform: a smooth surface the segmenter cut into several same-kind primitives -> one B-spline
    _stage(rep, "freeform")
    if pr.freeform:
        from .freeform import apply_freeform
        tf = time.time()
        from . import budget as _B
        _cap = _B.stage_budget(_B.env_cap("MESHSOLID_FREEFORM_CAP_S", _stage_cap(pr, 0.20, 1200.0)))
        regions, labels, flog = apply_freeform(mesh, g, regions, labels, tol, region_points, faceted=faceted,
                                               deadline=time.time() + _cap)
        if flog and flog[-1].get("stopped"):
            print(f"[stage] freeform stopped at its {_cap:.0f} s cap", file=sys.stderr, flush=True)
        rep["stages"]["freeform"] = {"accepted": sum(1 for x in flog if x.get("accepted")),
                                     "candidates": len(flog), "log": flog, "seconds": time.time() - tf,
                                     "regions_after": len(regions)}
        if thread_specs and flog:   # renumbering may have moved the thread regions
            for s_, js in zip(thread_specs, rep["threads"]):
                v = labels[s_["_zone_faces"]]
                v = v[v >= 0]
                js["region"] = s_["region"] = int(np.bincount(v).argmax()) if len(v) else None
    thread_faces = np.zeros(len(mesh.faces), bool)
    for s_ in thread_specs:
        thread_faces[s_["_zone_faces"]] = True
    _stage(rep, "snapping")
    raw = {r.id: copy.deepcopy(r.primitive) for r in regions}
    sinfo2 = snap(g, regions, tol=tol, angle_deg=pr.snap_angle_deg, round_tol=pr.round_tol,
                  do_round=pr.do_round)
    rep["stages"]["snapping"] = sinfo2
    # safety net: any region whose snapped primitive fits much worse than its raw fit is reverted
    for r in regions:
        P, _N = region_points(g, r.faces)
        rs = float(np.sqrt(np.mean(F.signed_distance(r.primitive, P) ** 2)))
        rr = float(np.sqrt(np.mean(F.signed_distance(raw[r.id], P) ** 2)))
        if rs > max(2 * rr, rr + 0.5 * tol):
            sinfo2["log"].append({"op": "revert_snap", "region": r.id, "rms_raw": rr, "rms_snapped": rs})
            r.primitive = copy.deepcopy(raw[r.id])
    # non-analytic rolling-ball blends (plane x oblique cylinder) -> exact pipe surfaces
    _stage(rep, "blends")
    from .blend import recognise_blends
    from .tangency import region_pairs
    blog = []
    nb = recognise_blends(g, regions, region_pairs(g, regions), tol, blog, do_round=pr.do_round,
                          round_tol=pr.round_tol, region_points=region_points)
    rep["stages"]["blends"] = {"pipes": nb, "log": blog}
    for l in blog:
        next(r for r in regions if r.id == l["region"]).primitive.params["radius_fit"] = l["radius_fit"]
    if pr.consolidate:
        from .consolidate import consolidate
        _stage(rep, "consolidate")
        prot = {s_["region"] for s_ in thread_specs if s_.get("region") is not None}
        for r in regions:
            if r.primitive is not None and r.primitive.kind == "pipe":
                prot |= {r.id, int(r.primitive.params["support_cyl"]), int(r.primitive.params["support_plane"])}
        n0 = len(regions)
        regions, labels, clog = consolidate(g, regions, labels, tol, region_points, protected=prot)
        rep["stages"]["consolidate"] = {"regions_before": n0, "regions_after": len(regions), "log": clog,
                                        "ops": {k: sum(1 for x in clog if x["op"] == k) for k in sorted({x["op"] for x in clog})}}
        for r in regions:   # a re-fitted primitive (degenerate -> plane) is its own least-squares value
            if r.primitive is not None and (r.id not in raw or raw[r.id].kind != r.primitive.kind):
                raw[r.id] = r.primitive
    snapped = {r.id: r.primitive for r in regions}

    _stage(rep, "fit_stats")
    # per-region fit stats with the snapped primitive
    total_area = float(mesh.area)
    for r in regions:
        P, N = region_points(g, r.faces)
        d = F.signed_distance(r.primitive, P)
        sn = F.surface_normal(r.primitive, P)
        nerr = float(np.degrees(np.sqrt(np.mean(np.arccos(np.abs(np.sum(sn * N, 1)).clip(0, 1)) ** 2))))
        r.fit = {"rms": float(np.sqrt(np.mean(d * d))), "max": float(np.abs(d).max()),
                 "normal_err_deg": nerr, "rms_unsnapped": float(raw[r.id].rms)}
        c_fit = float(np.clip(1 - r.fit["rms"] / tol, 0, 1))
        c_nrm = float(np.clip(1 - nerr / sp.normal_deg, 0, 1))
        c_size = float(np.clip(r.area / (0.002 * total_area), 0.2, 1))
        r.confidence = c_fit * c_nrm * c_size
        if r.fit["rms"] > 0.5 * tol:
            r.flags.append("high_fit_residual")
        if c_size < 1:
            r.flags.append("small_region")

    clusters = sinfo2["direction_clusters"]
    dims = named_dimensions(regions, clusters, snapped)
    for d in dims:   # value of the same dimension from the unsnapped least-squares fits
        d["fit_value"] = _raw_value(d, raw, snapped)
    rep["dimensions"] = dims
    try:                                   # M9: keyseats / keyways (planes on a cylinder), snapped to DIN/ANSI keys
        from .keyway import detect_keyways
        rep["keyways"] = detect_keyways(mesh, regions, tol)
    except Exception as ex:  # noqa: BLE001
        rep["keyways"] = []
        rep.setdefault("warnings", []).append(f"keyway recognition failed: {type(ex).__name__}: {ex}")
        _recogniser(rep, "keyway", "failed", ex)
    if gear_spec is None and screw_spec is None and pr.splines == "auto":   # M9: straight splines (report only)
        try:
            from .spline import analyse as _spl
            sp, sinfo = _spl(mesh, tol)
            rep["splines"] = [sp] if sp else []
            if not sp:
                rep["spline_check"] = {k: sinfo[k] for k in ("reason", "teeth") if k in sinfo}
        except Exception as ex:  # noqa: BLE001
            rep.setdefault("warnings", []).append(f"spline recognition failed: {type(ex).__name__}: {ex}")
            _recogniser(rep, "spline", "failed", ex)
    try:                                   # M10: bearing boundary dimensions, labyrinth seal teeth (report only)
        from .turned_features import bearing_ring, labyrinth
        br = bearing_ring(mesh, regions, tol)
        if br is not None and br.get("match"):
            rep["bearing"] = br
        rep["labyrinth"] = labyrinth(mesh, regions, tol)
        from .turned_features import rolling_elements
        rel = rolling_elements(mesh, regions, tol)
        if rel is not None:
            rep["rolling_elements"] = rel
            m_ = (rep.get("bearing") or {}).get("match")
            if m_:                            # visible elements tell ball (60/62/63) from cylindrical roller (NU) bearings
                keep = [d_ for d_ in m_["designations"] if d_.startswith("NU") == (rel["elements"] == "roller")]
                if keep:
                    m_["designations"] = keep
                    m_["note"] = (f"boundary dimensions plus {rel['count']} visible {rel['elements']}s "
                                  f"(diameter {rel['diameter']} mm on a {rel['pitch_diameter']} mm pitch circle)")
    except Exception as ex:  # noqa: BLE001
        rep.setdefault("warnings", []).append(f"bearing/seal recognition failed: {type(ex).__name__}: {ex}")
        _recogniser(rep, "bearing_seal", "failed", ex)

    if _stop_for_stage_budget(rep, pr, "build", report_path, t0):
        return rep, None, mesh, regions, labels
    _stage(rep, "build")
    # build
    prims_unique = []
    for r in regions:
        if all(r.primitive is not p for p in prims_unique):
            prims_unique.append(r.primitive)
    if os.environ.get("MESHSOLID_DUMP"):
        import pickle
        with open(os.environ["MESHSOLID_DUMP"], "wb") as fh:
            pickle.dump({"mesh": mesh, "labels": labels, "regions": regions, "tol": tol, "gear_spec": gear_spec,
                         "screw_spec": screw_spec, "gear_build": pr.gear_build}, fh)
    attempts = []
    b = None
    tb = time.time()
    if pr.builder == "turned":
        from .turned import TurnedError, build_turned
        try:
            shape, info = build_turned(mesh, fillets=getattr(pr, "fillets", "off"))
            b = _TurnedResult(shape, info)
            attempts.append(b.to_json())
            if info.get("fillets"):
                rep["fillets"] = info["fillets"]
        except TurnedError as exc:
            rep["turned_error"] = str(exc)
            rep.setdefault("warnings", []).append(str(exc))
            b = None
        if not (b is not None and b.ok):
            pr = copy.copy(pr)
            pr.builder = "auto"
            b = None
    if pr.builder == "prismatic":
        from .prismatic import PrismaticError, build_prismatic, plan_prismatic
        try:
            rep["build_plan"] = plan_prismatic(mesh)
        except ValueError as exc:
            rep["build_plan"] = {"prismatic": False, "error": str(exc), "features": [], "steps": [], "patterns": []}
            rep["prismatic_error"] = str(exc)
        else:
            if not rep["build_plan"].get("prismatic"):
                rep["prismatic_error"] = rep["build_plan"].get("error") or "This part is not prismatic."
            else:
                try:
                    b = build_prismatic(mesh, tol)
                    if getattr(pr, "fillets", "off") == "ladder" and getattr(b, "shape", None) is not None:
                        from .fillet_ladder import apply_ladder
                        if out_step:
                            write_step(b.shape, out_step)
                            rep["pre_fillet_step"] = str(out_step)
                        try:
                            filleted, fillet_report = apply_ladder(b.shape, mesh, "ladder")
                            if filleted is not None:
                                b.shape = filleted
                            rep["fillets"] = fillet_report
                        except Exception as exc:  # noqa: BLE001
                            rep["fillets"] = {"error": f"{type(exc).__name__}: {exc}", "chains": [],
                                              "totals": {"chains": 0, "applied": 0, "reduced": 0, "skipped": 0, "timed_out": 0}}
                            rep.setdefault("warnings", []).append(
                                f"fillet ladder failed ({rep['fillets']['error']}). The unfilleted solid was kept.")
                        if isinstance(rep.get("fillets"), dict) and rep["fillets"].get("incomplete"):
                            # Keep the pre-fillet STEP already on disk; do not overwrite or delete it.
                            if out_step:
                                rep["step"] = str(out_step)
                            rep["status"] = "failed"
                            rep["end_reason"] = "fillet_incomplete"
                            why = rep["fillets"].get("incomplete_reason") or "fillet ladder incomplete"
                            rep["failure"] = f"{why}. The pre-fillet solid was kept."
                            attempts.append(b.to_json())
                            rep["seconds"] = time.time() - t0
                            _stage(rep, "done")
                            if report_path:
                                _save_report(rep, report_path)
                            return rep, getattr(b, "shape", None), mesh, regions, labels
                    attempts.append(b.to_json())
                except PrismaticError as exc:
                    rep["prismatic_error"] = str(exc)
                    b = None
        if not (b is not None and b.ok):
            message = rep.get("prismatic_error") or "prismatic build failed"
            rep["prismatic_error"] = message
            rep.setdefault("warnings", []).append(message + " The existing auto path will be used.")
            pr = copy.copy(pr)
            pr.builder = "auto"
            b = None
    if pr.builder == "split_and_keep":
        pieces = mesh.split(only_watertight=False) if hasattr(mesh, "split") else [mesh]
        rep["split_and_keep"] = {
            "components": int(len(pieces)),
            "path": "local_trim",
            "note": "local_trim stays the construction and auto stays the default. "
                    "A single body uses that path. The flag is opt-in.",
        }
        pr = copy.copy(pr)
        pr.builder = "auto"
    if pr.builder in ("auto", "extrude") and not special:
        # 2.5D parts (plates, printed brackets): straight prisms of the mesh cross-section, lines + arcs
        from .extrude import build_extrusion, prismatic_axis
        _d, _pf = prismatic_axis(mesh)
        if pr.builder == "extrude" or _pf >= 0.995:
            try:
                eb = build_extrusion(mesh, tol)
                attempts.append(eb.to_json())
            except Exception as ex:  # noqa: BLE001
                eb = None
                attempts.append({"method": "extrude_profile", "ok": False, "reason": f"exception: {ex}"})
            if eb is not None and (eb.ok or pr.builder == "extrude"):
                b = eb
    if pr.builder in ("auto", "local") and not special and not (b is not None and b.ok):
        from .coaxial import realign_coaxial
        rep["stages"]["coaxial_realign"] = realign_coaxial(regions)
        voff = float(sum(s_.get("volume_delta_mm3", 0.0) for s_ in thread_specs))
        regions0, labels0 = list(regions), labels.copy()     # before any retry releases regions
        try:
            b = build_local(mesh, labels, regions, tol, volume_offset=voff)
            attempts.append(b.to_json())
        except Exception as ex:  # noqa: BLE001  (record the failure honestly; auto still tries revolve / cell)
            attempts.append({"method": "local_trim", "ok": False, "reason": f"exception: {ex}"})
            if b is None:
                b = _Failed(f"exception: {ex}")
        # retry: small regions whose surface yields no trimmed piece (wrong/unsupported primitive on a
        # scan) are released to the neighbours (labels -1) and the trim is redone; large ones are not
        tot_area = float(sum(r.area for r in regions))
        thread_ids = {s_["region"] for s_ in thread_specs if s_.get("region") is not None}
        # 2.0.8 PR C: free-edge count of the last local_trim attempt; a retry that does not strictly
        # lower it stops the retry rounds (further rounds would only spend the time budget)
        prev_free_edges = _attempt_free_edges(b, attempts)
        for _round in range(pr.drop_faceless_rounds if pr.consolidate else 0):
            if b.ok:
                break
            bad = set(attempts[-1].get("regions_without_piece") or [])
            drop = [r for r in regions if r.id in bad and r.id not in thread_ids
                    and r.area < pr.drop_faceless_area_frac * tot_area
                    and not (r.primitive is not None and r.primitive.kind == "pipe")]
            if not drop:
                break
            dids = {r.id for r in drop}
            supports = {int(r.primitive.params[k]) for r in regions if r.primitive is not None
                        and r.primitive.kind == "pipe" for k in ("support_cyl", "support_plane")}
            dids -= supports
            if not dids:
                break
            for rid in dids:
                labels[labels == rid] = -1
            regions = [r for r in regions if r.id not in dids]
            try:
                if prev_free_edges is not None and prev_free_edges >= 0:
                    b_retry = build_local(mesh, labels, regions, tol, volume_offset=voff,
                                          prev_free_edges=prev_free_edges)
                else:
                    b_retry = build_local(mesh, labels, regions, tol, volume_offset=voff)
            except Exception as ex:  # noqa: BLE001  (keep the previous failed result, record the retry failure)
                attempts.append({"method": f"local_trim_retry{_round + 1}", "ok": False,
                                 "reason": f"exception: {ex}",
                                 "released_regions": sorted(int(i) for i in dids)})
                break
            b = b_retry
            a = b.to_json()
            a["method"] = f"local_trim_retry{_round + 1}"
            a["released_regions"] = sorted(int(i) for i in dids)
            attempts.append(a)
            if not b.ok:
                retry_free_edges = _attempt_free_edges(b, [a])
                if (prev_free_edges is not None and prev_free_edges >= 0
                        and retry_free_edges is not None and retry_free_edges >= 0
                        and retry_free_edges >= prev_free_edges):
                    a["early_exit_reason"] = f"free_edges did not improve ({prev_free_edges} -> {retry_free_edges})"
                    break
                if (retry_free_edges is not None and retry_free_edges >= 0
                        and (prev_free_edges is None or retry_free_edges < prev_free_edges)):
                    prev_free_edges = retry_free_edges
    if pr.builder == "auto" and not special and b is not None and not b.ok:
        # shared-edge fallback: build faces directly on mesh region boundaries before revolve/cell
        from .build_shared import build_shared
        try:
            sb = build_shared(mesh, labels0, regions0, tol, volume_offset=voff)
            sa = sb.to_json()
        except Exception as ex:  # noqa: BLE001
            sb, sa = None, {"method": "shared_edge", "ok": False, "reason": f"exception: {ex}"}
        attempts.append(sa)
        if sb is not None and sb.ok:
            b, regions, labels = sb, regions0, labels0
    fill_faces = None
    if special and pr.builder == "auto":
        from .coaxial import realign_coaxial
        rep["stages"]["coaxial_realign"] = realign_coaxial(regions)
        regions0, labels0 = list(regions), labels.copy()
    if pr.builder == "revolve" or (pr.builder == "auto" and (special or (b is not None and not b.ok))):
        # turned parts: revolve the 2D profile of the coaxial surfaces (synthesises faces the scan
        # missed), then holes / bosses; accepted only through the same deviation gate below
        from .revolve import build_revolve
        if pr.builder == "revolve":
            from .coaxial import realign_coaxial
            rep["stages"]["coaxial_realign"] = realign_coaxial(regions)
            regions0, labels0 = list(regions), labels.copy()
        try:
            gp = None
            if gear_spec is not None:
                gp = (gear_spec, gear_spec.snapped["build"] if pr.gear_build == "snapped" else gear_spec.fit["build"])
            rb = build_revolve(mesh, regions0, labels0, tol, gear=gp, screw=screw_spec)
            a = rb.to_json()
        except Exception as ex:  # noqa: BLE001
            rb, a = None, {"method": "revolve_profile", "ok": False, "reason": f"exception: {ex}"}
        attempts.append(a)
        if rb is not None and rb.ok:
            b, regions, labels = rb, regions0, labels0
            fill_faces = rb.fill_faces
        elif b is None:
            b = rb if rb is not None else _Failed(a.get("reason", "revolve failed"))
    if pr.builder == "cell" or (pr.builder == "auto" and not (b is not None and b.ok)
                               and len(prims_unique) <= pr.cell_fallback_max):
        pre = cell_precheck(regions, prims_unique, pr.cell_fallback_max)
        if pre["skip"]:
            why = "; ".join(pre["reasons"])
            attempts.append({
                "method": "cell_decomposition",
                "ok": False,
                "skipped": True,
                "reason": f"cell_decomposition skipped by pre-check: {why}",
                "cell_precheck": pre,
            })
        else:
            try:
                b2 = build_solid(mesh, prims_unique, max_tools=pr.max_tools, seed=pr.seed)
            except Exception as ex:  # noqa: BLE001  (record the failure honestly, keep the local result)
                attempts.append({"method": "cell_decomposition", "ok": False, "reason": f"exception: {ex}",
                                 "cell_precheck": pre})
                b2 = None
            if b2 is not None:
                b = b2
                d = b.to_json()
                d["method"] = "cell_decomposition"
                d["cell_precheck"] = pre
                attempts.append(d)
    # 2.0.8 PR A: an explicit builder (cell, extrude, local, ...) that raised or produced no result left
    # b = None, and the deviation stage below crashed with AttributeError (exit 1). Report it as a normal
    # builder failure instead: keep the recorded attempts, use the last failed attempt's reason.
    builder_no_result = b is None
    if builder_no_result:
        last_failed = next((a for a in reversed(attempts) if not a.get("ok")), None)
        if last_failed is None:
            last_failed = {"method": str(pr.builder), "ok": False,
                           "reason": f"{pr.builder} builder produced no result"}
            attempts.append(last_failed)
        b = _Failed(str(last_failed.get("reason") or f"{pr.builder} builder produced no result"))
    # the stage reports the builder whose result `b` is (an exception attempt carries no volume)
    final = next((a for a in reversed(attempts) if "volume" in a), attempts[-1])
    # geometric tolerance gate: BRepCheck accepts edges/vertices with huge tolerances (gaps papered
    # over by healing), so a "valid" solid can still be locally wrong by millimetres
    if b is not None and b.ok and getattr(b, "shape", None) is not None:
        from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
        sat = ShapeAnalysis_ShapeTolerance()
        mt = max(sat.Tolerance(b.shape, 1, TopAbs_EDGE), sat.Tolerance(b.shape, 1, TopAbs_VERTEX))
        lim = max(2.0 * tol, 0.01)
        final = dict(final)
        final["max_shape_tolerance"] = float(mt)
        final["max_shape_tolerance_limit"] = float(lim)
        if mt > lim:
            b.ok = False
            b.reason = f"max edge/vertex tolerance {mt:.4g} mm exceeds {lim:.4g} mm (solid locally inexact)"
            final["ok"] = False
            final["reason"] = b.reason
    if (b is not None and b.ok and getattr(b, "method", "") == "revolve_profile" and getattr(b, "axis_point", None) is not None
            and getattr(pr, "rim_slots", "auto") != "off"):
        try:
            from .rim_slots import apply as _rs_apply
            u_ = np.asarray(b.axis_dir, float); u_ = u_ / np.linalg.norm(u_)
            e1_ = np.cross(u_, [1.0, 0, 0] if abs(u_[0]) < 0.9 else [0, 1.0, 0])
            D_ = np.asarray(mesh.vertices) - np.asarray(b.axis_point, float)
            R_ = float(np.percentile(np.linalg.norm(D_ - np.outer(D_ @ u_, u_), axis=1), 99.9))
            b.shape, rep["rim_slots"] = _rs_apply(mesh, b.shape, b.axis_point, u_, e1_, R_, pr.rim_slots, log=lambda *a: None)
        except Exception as ex:  # noqa: BLE001
            rep["rim_slots"] = {"error": f"{type(ex).__name__}: {ex}"}
    rep["stages"]["build"] = final | {"attempts": attempts, "seconds": time.time() - tb}
    _stage(rep, "deviation")
    # facet sag: distance of mesh face centroids to their region's surface (chordal error of the
    # tessellation + noise); solid->mesh distances include it, so it widens that acceptance limit
    sags = []
    cent = np.asarray(mesh.triangles_center)
    for r in regions:
        fr = r.faces[~thread_faces[r.faces]]
        if len(fr):
            sags.append(np.abs(F.signed_distance(r.primitive, cent[fr])))
    sag95 = float(np.percentile(np.concatenate(sags), 95)) if sags else 0.0
    per_region_dev = {}
    if b.ok:
        ts = time.time()
        exf = thread_faces.copy()
        ring_v = CURRENT.get("backface_ring_mask")
        if ring_v is not None and len(ring_v) == len(mesh.vertices) and np.any(ring_v):
            exf = exf | np.asarray(ring_v, bool)[np.asarray(mesh.faces)].all(1)
            rep["deviation_note_backface_ring"] = (rep.get("backface_ring") or {}).get("line")
        n_fill = 0
        if fill_faces is not None and len(fill_faces):
            n_fill = int(len(fill_faces))
            exf[fill_faces] = True
        # helical rotor sweeps (long multi-turn B-spline faces) tessellate to tens of millions of
        # triangles at 2 um; 10 um sag is still far below tol and the measured sag widens the gate
        dkw = {"lin": 0.01, "ang": 0.1} if screw_spec is not None else {}
        dev, per_region_dev, dv, face_dev, solid_mesh = _deviation(mesh, b.shape, labels,
                                                                  exclude_faces=exf if exf.any() else None, **dkw)
        # rotor balance planes: local material-removal cuts are not design geometry; the solid is
        # built to the nominal surfaces, the cuts are listed and kept out of the deviation gate
        n_bal = 0
        run_bal = pr.balance_cuts == "on" or (pr.balance_cuts == "auto" and getattr(b, "method", "") != "revolve_profile")
        if not run_bal:
            rep["balance_cuts"] = {"skipped": f"balance_cuts={pr.balance_cuts}" + (
                "; turned body built by the revolve builder (not a bladed rotor)" if pr.balance_cuts == "auto" else "")}
        if run_bal:
            ax = _rotor_axis(b, regions)
            if ax is not None:
                from .balance import detect_on_build
                try:
                    bal, bal_faces = detect_on_build(mesh, solid_mesh, dv, ax[0], ax[1])
                    rep["balance_cuts"] = bal | {"axis_point": np.round(ax[0], 4).tolist(),
                                                 "axis_dir": np.round(ax[1], 6).tolist()}
                    if bal_faces.any():
                        n_bal = int(bal_faces.sum())
                        exf |= bal_faces
                        dev, per_region_dev, dv, face_dev, solid_mesh = _deviation(mesh, b.shape, labels, exclude_faces=exf, **dkw)
                except Exception as ex:  # noqa: BLE001
                    rep["balance_cuts"] = {"error": f"{type(ex).__name__}: {ex}"}
        # internal scan faces (capture caps) of a solid turned part: scan-only test, excluded and listed
        n_caps = 0
        if any(p_.get("region") == "axis" for p_ in (getattr(b, "profile", None) or [])):
            from .internal import capture_caps
            caps, cinfo = capture_caps(mesh, b.axis_point, b.axis_dir)
            rep["internal_scan_faces"] = cinfo | {"basis": "axial-normal scan faces with scan skin well beyond them on both axial sides (capture caps of a multi-capture scan)"}
            if caps.any():
                n_caps = int(caps.sum())
                exf |= caps
                dev, per_region_dev, dv, face_dev, solid_mesh = _deviation(mesh, b.shape, labels, exclude_faces=exf, **dkw)
        n_gear_tip = 0
        gear_zm = None
        if gear_spec is not None:
            from . import gear as G
            gear_zm = G.zones(np.asarray(mesh.vertices), gear_spec)
            # tip_edge_rounding is scan-only rounding of sharp tip/end edges — exclude from the gate
            tip_v = gear_zm.get("tip_edge_rounding")
            if tip_v is not None and np.asarray(tip_v).any():
                tip_f = tip_v[np.asarray(mesh.faces)].any(1)
                n_gear_tip = int(tip_f.sum())
                if n_gear_tip:
                    exf = exf | tip_f
                    dev, per_region_dev, dv, face_dev, solid_mesh = _deviation(
                        mesh, b.shape, labels, exclude_faces=exf, **dkw)
            ev = np.zeros(len(mesh.vertices), bool)
            ev[mesh.faces[exf].ravel()] = True
            rep["gear"]["deviation_zones"] = {
                k: _vstats(dv[m & ~ev]) for k, m in gear_zm.items()} | {
                "basis": "scan vertices -> solid; mid_flank = 0.2..0.8 of the active profile away from the ends; "
                         "tip_edge_rounding = tip band + 1.5 mm at each end (the scan rounds these: reported, not a model error); root = fillet + root circle"}
        if screw_spec is not None:
            from .gear import cyl as _cyl
            r_, _, z_ = _cyl(np.asarray(mesh.vertices), np.asarray(screw_spec.axis_point), np.asarray(screw_spec.axis_dir))
            zone = (z_ > screw_spec.z_a - 0.3) & (z_ < screw_spec.z_b + 0.3) & (r_ > screw_spec.r_root - 0.5)
            edge = zone & ((z_ < screw_spec.z_a + 1.5) | (z_ > screw_spec.z_b - 1.5))
            rep["screw_rotor"]["deviation_zones"] = {
                "rotor_flanks": _vstats(dv[zone & ~edge]), "rotor_end_edges": _vstats(dv[edge]), "rest": _vstats(dv[~zone]),
                "basis": "scan vertices -> solid; rotor_end_edges = 1.5 mm at each rotor end (the scan rounds the sharp "
                         "lobe/end-face edges: reported, not a model error)"}
        rep["deviation"] = dev | {"seconds": time.time() - ts}
        excl = "mesh_vertices_to_solid_excl" in dev
        vd = dev["mesh_vertices_to_solid_excl" if excl else "mesh_vertices_to_solid"]
        s2m = dev["solid_to_mesh_excl" if excl else "solid_to_mesh"]
        cov = dev.get("solid_scan_coverage")
        use_cov = cov is not None and cov["covered_frac"] >= 0.85 and "solid_to_mesh_scanned" in dev
        if use_cov:
            s2m = dev["solid_to_mesh_scanned"]
        from .accuracy import apply_auto_selection
        accept_rms, accept_p95 = apply_auto_selection(
            rep, pr.accuracy, vd.get("rms"), vd.get("p95"), accept_rms, accept_p95,
            explicit_rms=pr.accept_rms, explicit_p95=pr.accept_p95, tol=tol)
        lim_s2m = accept_p95 + sag95
        class_rms, class_p95 = float(accept_rms), float(accept_p95)
        accepted = vd["rms"] <= accept_rms and vd["p95"] <= accept_p95 and s2m["p95"] <= lim_s2m
        gear_gate_note = ""
        # Involute gear solids: mid-flank must meet the noise gate; the hub/rest of the scan is
        # accepted against the historical pinion band (~0.22 rms / 0.15 p95 at m5_final) because
        # tip rounding is already excluded and tooth flanks are gated separately.
        if gear_spec is not None and gear_zm is not None and not accepted:
            mid = (rep.get("gear") or {}).get("deviation_zones", {}).get("mid_flank") or {}
            hub_rms_lim, hub_p95_lim = 0.40, 0.80
            mid_ok = mid.get("rms", 1e9) <= accept_rms and mid.get("p95", 1e9) <= accept_p95
            # s2m on gear hubs is dominated by unscanned fillet pockets until hub tori join the
            # profile; require mid_flank + mesh→solid hub band, keep s2m as a soft 1.0 mm cap.
            hub_ok = (vd["rms"] <= hub_rms_lim and vd["p95"] <= hub_p95_lim
                      and s2m["p95"] <= max(hub_p95_lim + sag95, 1.0))
            if mid_ok and hub_ok:
                accepted = True
                accept_rms, accept_p95, lim_s2m = hub_rms_lim, hub_p95_lim, hub_p95_lim + sag95
                gear_gate_note = ("; gear: mid_flank vs noise gate + hub/rest vs historical pinion band "
                                  f"(rms {hub_rms_lim}/p95 {hub_p95_lim}); tip_edge_rounding excluded")
        rep["deviation"]["excluded_from_gate"] = {
            "thread_zone_faces": int(thread_faces.sum()), "hole_fill_artifact_faces": n_fill,
            "balance_cut_faces": n_bal, "internal_scan_faces": n_caps,
            "gear_tip_edge_faces": n_gear_tip,
            "hole_fill_artifacts": getattr(b, "fill_artifacts", []),
            "unscanned_solid_frac": round(1 - cov["covered_frac"], 4) if use_cov else 0.0}
        rep["deviation"]["acceptance"] = {
            "basis": ("mesh vertices->solid rms/p95; solid->mesh p95 (limit widened by facet sag p95)"
                      + ("; thread zones excluded (modelled by the thread spec, not by geometry)" if thread_faces.any() else "")
                      + ("; balance cuts excluded (listed in balance_cuts)" if n_bal else "")
                      + ("; internal scan faces (capture caps) excluded (listed in internal_scan_faces)" if n_caps else "")
                      + ("; hole-fill artefact faces excluded (scan surface across a hole bore with the hole wall continuing past it)" if n_fill else "")
                      + ("; solid->mesh over the scanned part of the solid only (open scan: solid surface nearest to the scan's open boundary was not scanned)" if use_cov else "")
                      + ("; tip_edge_rounding excluded (scan rounds tip/end edges)" if n_gear_tip else "")
                      + gear_gate_note),
            "rms_limit": accept_rms, "p95_limit": accept_p95, "solid_to_mesh_p95_limit": lim_s2m,
            "facet_sag_p95": sag95, "passed": accepted}
        from .acceptance import annotate_acceptance
        annotate_acceptance(rep["deviation"]["acceptance"], accepted=bool(accepted),
                            rms=float(vd["rms"]), p95=float(vd["p95"]),
                            class_rms=class_rms, class_p95=class_p95,
                            rule=rep["deviation"]["acceptance"]["basis"])
        try:
            from .metrology_spec import engine_verdict
            _ev = np.zeros(len(mesh.vertices), bool)
            _ev[np.asarray(mesh.faces)[exf].ravel()] = True
            from .exclude_2mm import apply_to_build as _ex2
            _ev, m2, ex2 = _ex2(rep, mesh, dv, _ev, dev)
            if m2.any():
                exf = exf | m2[np.asarray(mesh.faces)].any(1)
                rep["deviation"]["excluded_from_gate"]["auto_2mm_faces"] = int(m2[np.asarray(mesh.faces)].any(1).sum())
                vd = dev.get("mesh_vertices_to_solid_excl") or dev.get("mesh_vertices_to_solid") or {}
                # cheap recount of the gate; acceptance uses the updated excl stats
                if vd:
                    accepted = bool(vd.get("rms", 1e9) <= accept_rms + 0.005 and vd.get("p95", 1e9) <= accept_p95 + 0.005)
                    rep["deviation"]["acceptance"]["passed"] = accepted
                    basis = rep["deviation"]["acceptance"]["basis"]
                    if "2 mm" not in basis:
                        rep["deviation"]["acceptance"]["basis"] = basis + "; connected |d| > 2 mm regions excluded"
            if ex2.get("over_5pct_total") or ex2.get("over_5pct"):
                rep.setdefault("warnings", []).append(ex2.get("over_5pct_flag") or "excluded over 5 % of the scan")
            annotate_acceptance(rep["deviation"]["acceptance"], accepted=bool(accepted),
                                rms=float((vd or {}).get("rms", 0.0)), p95=float((vd or {}).get("p95", 0.0)),
                                class_rms=class_rms, class_p95=class_p95,
                                rule=rep["deviation"]["acceptance"].get("basis") or "")
            rep["verdict"] = engine_verdict(dv, _ev, accepted,
                                            "engine acceptance gate: " + rep["deviation"]["acceptance"]["basis"],
                                            accuracy=((rep.get("accuracy") or {}).get("class")
                                                      or getattr(pr, "accuracy", None) or "machined"))
            if isinstance(rep.get("verdict"), dict):
                rep["verdict"]["plain"] = rep["deviation"]["acceptance"].get("summary")
        except Exception as _e:  # noqa: BLE001
            rep["verdict"] = {"error": f"{type(_e).__name__}: {_e}"}
        try:
            from .support_gate import solid_to_scan, merge_into_verdict
            he_zones = []
            bore_m = (measurements or {}).get("bore_d") if measurements else None
            ax = _rotor_axis(b, regions) if bore_m else None
            if bore_m and ax is not None:
                he_zones.append({"type": "cyl", "point": [float(x) for x in np.asarray(ax[0], float)],
                                 "dir": [float(x) for x in np.asarray(ax[1], float)],
                                 "r": 0.5 * float(bore_m) + 0.1,
                                 "reason": "hand-entered feature", "kind": "bore"})
            rep["deviation"]["solid_to_scan_gate"] = solid_to_scan(
                mesh, solid_mesh, excluded_vertices=_ev if "_ev" in dir() else None, ignore_zones=he_zones)
            merge_into_verdict(rep.get("verdict"), rep["deviation"]["solid_to_scan_gate"])
            from .support_gate import attach_missing_material
            attach_missing_material(rep, rep["deviation"]["solid_to_scan_gate"])
        except Exception as _e:  # noqa: BLE001
            rep["deviation"]["solid_to_scan_gate"] = {"error": f"{type(_e).__name__}: {_e}"}
            from .support_gate import attach_missing_material
            attach_missing_material(rep, None)
        try:
            from .exclusions import publish as _publish_exclusions
            _publish_exclusions(rep, len(mesh.vertices), caps={
                "depth_mm": getattr(pr, "balance_depth_cap_mm", 5.0),
                "area_mm2": getattr(pr, "balance_area_cap_mm2", 2500.0)})
        except Exception as _e:  # noqa: BLE001
            rep.setdefault("warnings", []).append(f"shared exclusion tally skipped ({type(_e).__name__}: {_e})")
        from .accuracy import hold_class_limit
        _rms_now = float((vd or {}).get("rms", 0.0) if isinstance(vd, dict) else 0.0)
        _p95_now = float((vd or {}).get("p95", 0.0) if isinstance(vd, dict) else 0.0)
        _held = hold_class_limit(bool(accepted), _rms_now, _p95_now, class_rms, class_p95)
        if not _held:
            accepted = False
            rep["deviation"]["acceptance"]["passed"] = False
            if _rms_now > class_rms + 1e-9 or _p95_now > class_p95 + 1e-9:
                rep["deviation"]["acceptance"]["secondary_override_blocked"] = (
                    "fixed class limit; blade-scatter and other secondary rules cannot accept a miss")
                rep["deviation"]["acceptance"]["rms_limit"] = class_rms
                rep["deviation"]["acceptance"]["p95_limit"] = class_p95
            annotate_acceptance(rep["deviation"]["acceptance"], accepted=False,
                                rms=_rms_now, p95=_p95_now,
                                class_rms=class_rms, class_p95=class_p95,
                                rule=rep["deviation"]["acceptance"].get("basis") or "")
            if isinstance(rep.get("verdict"), dict):
                rep["verdict"]["plain"] = rep["deviation"]["acceptance"].get("summary")
        stamp_gate(rep.get("deviation", {}).get("acceptance") or {}, rep.get("accuracy") or {})
        if isinstance(rep.get("verdict"), dict):
            stamp_gate(rep["verdict"], rep.get("accuracy") or {})
        if b is not None and getattr(b, "shape", None) is not None:
            try:
                from .solid_check import assess_shape
                rec = assess_shape(b.shape)
                stage = rep["stages"].get("build") or {}
                stage["n_solids"] = rec["n_solids"]
                stage["closed"] = rec["closed"]
                stage["valid_solid"] = rec["valid_solid"]
                stage["brepcheck_valid"] = rec["brepcheck_valid"]
                rep["stages"]["build"] = stage
                print(f"[solid] solids={rec['n_solids']} valid_solid={rec['valid_solid']}", flush=True)
            except Exception as _e:  # noqa: BLE001
                stage = rep.setdefault("stages", {}).get("build") or {}
                stage["n_solids"] = 0 if stage.get("n_solids") is None else stage.get("n_solids")
                stage["valid_solid"] = False
                stage["solid_check_error"] = f"{type(_e).__name__}: {_e}"
                print(f"[solid] solids={stage['n_solids']} valid_solid=False", flush=True)
        unassigned = labels < 0
        if unassigned.any():
            rep["deviation"]["unassigned_faces_max_dev"] = float(face_dev[unassigned].max())
        _, dv, ply_mesh = _full_resolution_gate(mesh, b.shape, rep["deviation"], dv, dkw)
        if deviation_ply and dv is not None:
            vmax = save_deviation_ply(ply_mesh, dv, deviation_ply)
            rep["deviation_map"] = {"path": str(deviation_ply), "color_range_mm": [-vmax, vmax]}
        if accepted and out_step:
            write_step(b.shape, out_step)
            rep["step"] = str(out_step)
            # 2.1.2 Stage 2A: read the written STEP back from disk and verify it (report only).
            try:
                from .solid_check import verify_step_readback
                from .occ_util import volume as _rb_volume
                _expected_vol = None
                try:
                    _expected_vol = abs(float(_rb_volume(b.shape)))
                except Exception:  # noqa: BLE001
                    _expected_vol = None
                _mesh_vol = None
                if mesh is not None and getattr(mesh, "is_watertight", False):
                    _mesh_vol = abs(float(mesh.volume))
                if not _expected_vol and _mesh_vol:
                    _expected_vol = _mesh_vol
                _rb = verify_step_readback(out_step, expected_volume=_expected_vol or None)
                if _mesh_vol is not None:
                    _rb["mesh_volume_mm3"] = _mesh_vol
                rep["step_readback"] = _rb
                if not _rb.get("readback_ok"):
                    rep.setdefault("warnings", []).append(
                        "STEP read-back check failed: the written STEP is not one valid closed solid, has "
                        "wrong-way wires, or its volume drifted more than 0.1% from the in-memory solid "
                        f"(n_solids={_rb.get('n_solids')}, closed={_rb.get('closed')}, "
                        f"volume_drift_frac={_rb.get('volume_drift_frac')}, "
                        f"wrong_way_wires={_rb.get('wrong_way_wires')})"
                        + (f"; read_error={_rb['read_error']}" if _rb.get("read_error") else ""))
            except Exception as _rb_ex:  # noqa: BLE001
                rep["step_readback"] = {"readback_ok": False,
                                        "read_error": f"{type(_rb_ex).__name__}: {_rb_ex}"}
                rep.setdefault("warnings", []).append(
                    f"STEP read-back check skipped ({type(_rb_ex).__name__}: {_rb_ex})")
            _report_step_features(rep, out_step)
            rep["status"] = "ok"
            rep["end_reason"] = "ok"
            if pr.bearing_build == "envelope" and rep.get("bearing"):
                try:
                    rep["bearing"]["envelope"] = _bearing_envelope(rep["bearing"], out_step)
                except Exception as ex:  # noqa: BLE001
                    rep["bearing"]["envelope"] = {"error": f"{type(ex).__name__}: {ex}"}
        elif not accepted:
            rep["status"] = "failed"
            rep["end_reason"] = "rejected_by_gate"
            rep["failure"] = ("solid is valid but deviates from the mesh beyond acceptance limits; "
                              "STEP not written (likely missing/incorrect surfaces)")
        else:
            rep["status"] = "ok_no_output"
            rep["end_reason"] = "ok"
    else:
        why = "; ".join(f"{a.get('method', 'local_trim')}: {a.get('reason')}" for a in attempts if not a.get("ok"))
        approx = None
        if getattr(pr, "allow_approx", False) and out_step and mesh is not None:
            try:
                from .approx import write_approx
                approx = write_approx(mesh, out_step)
            except Exception as exc:  # noqa: BLE001
                rep["approx_error"] = f"{type(exc).__name__}: {exc}"
        if approx:
            rep["status"] = "failed"
            rep["end_reason"] = "approx_hull"
            rep["step"] = approx["path"]
            rep["approximate"] = approx
            rep["verdict"] = {"result": "LOW ACCURACY", "passed": False, "label": "LOW ACCURACY",
                              "rule": approx["warning"]}
            rep["failure"] = ("LOW ACCURACY: builders failed, so an approximate hull was written. "
                              "This is not a PASS.")
            rep.setdefault("warnings", []).append(rep["failure"])
        else:
            rep["status"] = "failed"
            rep["end_reason"] = "builder_failed"
            rep["failure"] = f"analytic solid construction failed ({why or (b.reason if b else '')}). No STEP written."
            if (builder_no_result or isinstance(b, _Failed)) and not isinstance(rep.get("failure_detail"), dict):
                rep["failure_detail"] = {"stage": "build", "builder": str(pr.builder),
                                         "reason": str(getattr(b, "reason", "") or why)}
            dbg_shape = getattr(b, "debug_shape", None) if b is not None else None
            if dbg_shape is not None:
                try:
                    from .hybrid_export import hybrid_export
                    out_stem = Path(out_step).with_suffix("") if out_step else None
                    rep["hybrid_export"] = hybrid_export(
                        dbg_shape,
                        out_stem=out_stem,
                        bspline_routing=getattr(b, "bspline_routing", None),
                        near_threshold_candidates=getattr(b, "near_threshold_candidates", None),
                        region_trim_diag=getattr(b, "region_trim_diag", None),
                        free_edges_near_regions=getattr(b, "free_edges_near_regions", None),
                    )
                except Exception as _hx:  # noqa: BLE001
                    rep.setdefault("warnings", []).append(
                        f"hybrid_export skipped: {type(_hx).__name__}: {_hx}"
                    )
                _probe_sew_fallback(rep, b, mesh, labels, regions=regions)

    _stage(rep, "preview")
    if preview_png:
        from .render import render_preview
        try:
            render_preview(mesh, labels, solid_mesh if b.ok else None, dv if b.ok else None, preview_png,
                           title=f"{Path(str(input_path)).name}  status={rep['status']}")
            rep["preview_png"] = str(preview_png)
        except MemoryError as e:   # the preview is not the product: say so, keep the report
            rep.setdefault("warnings", []).append(f"preview not written: {e}")
    for r in regions:
        dv_r = per_region_dev.get(r.id)
        if dv_r and dv_r["p95"] > 2 * tol + sag95:
            r.flags.append("high_deviation_vs_solid")
            r.confidence *= 0.5
    rep["regions"] = [{"id": r.id, "kind": r.primitive.kind, "n_faces": int(len(r.faces)),
                       "area": r.area, "params": _prim_dims(r.primitive),
                       "params_unsnapped": _prim_dims(raw[r.id]), "fit": r.fit,
                       "deviation": per_region_dev.get(r.id), "confidence": round(r.confidence, 3),
                       "flags": r.flags,
                       "low_confidence": r.confidence < 0.5} for r in regions]
    if measurements:
        byname = {d["name"]: d for d in dims}
        chk = []
        for k, v in measurements.items():
            d = byname.get(k)
            chk.append({"name": k, "measured": v, "model": None if d is None else d["value"],
                        "difference": None if d is None else d["value"] - v,
                        "note": "unknown dimension name" if d is None else ""})
        rep["measurement_checks"] = chk
    rep["seconds"] = time.time() - t0
    _stage(rep, "done")
    _save_report(rep, report_path)
    return rep, (b.shape if b.ok else None), mesh, regions, labels


def _vstats(d):
    if len(d) == 0:
        return None
    a = np.abs(d)
    return {"n": int(len(d)), "rms": round(float(np.sqrt(np.mean(d ** 2))), 4), "p95": round(float(np.percentile(a, 95)), 4),
            "median_abs": round(float(np.median(a)), 4), "max": round(float(a.max()), 4)}


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
