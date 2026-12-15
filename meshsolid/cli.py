import argparse
import json
import os
import sys
from pathlib import Path

from .exitcodes import exit_code
from .pipeline import Params, run


def _install_timeout_report():
    """On SIGTERM (e.g. `timeout` / user cancel), write the partial report with status "timeout"
    and the last stage reached, then exit 124. Never reports success."""
    import signal
    from . import pipeline as P

    def h(signum, frame):
        rep = P.CURRENT.get("rep")
        if rep is not None and P.CURRENT.get("report_path"):
            rep["status"] = "timeout"
            rep["end_reason"] = "cancelled"
            rep["failure"] = f"cancelled by user (signal {signum}) during stage '{rep.get('last_stage')}'"
            from pathlib import Path
            Path(P.CURRENT["report_path"]).write_text(json.dumps(rep, indent=2, default=P._js))
        print(f"CANCELLED during stage {rep.get('last_stage') if rep else None}", file=sys.stderr, flush=True)
        os._exit(124)
    signal.signal(signal.SIGTERM, h)


# ---------------------------------------------------------------------------
# 1.0.3 job-folder pruning: after a successful run, delete intermediate files
# (preview PNG, deviation PLY, heartbeat) and keep only STEP, reports and logs.
# ---------------------------------------------------------------------------
def _prune_job_folder(report_path, step_path=None, preview_path=None, deviation_ply_path=None):
    """Remove intermediate files beside the report, keeping only STEP, the report JSON and the
    engine log.  Returns the list of deleted paths."""
    from pathlib import Path
    deleted = []
    base = Path(report_path).parent if report_path else None
    candidates = []
    if preview_path:
        candidates.append(preview_path)
    if deviation_ply_path:
        candidates.append(deviation_ply_path)
    if report_path:
        # heartbeat file next to the report
        candidates.append(str(Path(report_path).with_suffix(".heartbeat.json")))
        candidates.append(str(Path(report_path).with_suffix(".heartbeat.json.tmp")))
    for c in candidates:
        p = Path(c)
        if p.exists() and p.is_file():
            try:
                p.unlink()
                deleted.append(str(p))
            except OSError:
                pass
    return deleted


# ---------------------------------------------------------------------------
# 1.0.4 scoreboard: append one CSV row per run, keeping harness.csv (v1) and
# harness_v2.csv (v2) in sync.  The row order matches the existing files exactly.
# ---------------------------------------------------------------------------
_SCOREBOARD_FIELDS = [
    "timestamp", "spec_version", "spec_hash", "git_commit", "label", "part", "status",
    "scan", "scan_sha12", "solid", "solid_sha12", "n_scan", "n_inspected", "n_excluded",
    "pct_excluded", "excluded_by_reason", "cap_mm", "capped_count", "pct_capped",
    "tol_mm", "rms_uncapped", "rms_capped", "mean_signed", "p95", "p95_capped",
    "p99", "max_plus", "max_minus", "pass_pct_v1", "pass_pct_legacy", "target_met_v1",
    "align", "rot_deg", "rot_axis", "trans_x_mm", "trans_y_mm", "trans_z_mm",
    "icp_median_pre_mm", "seconds", "device", "deviations", "error",
]

_SCOREBOARD_V2_FIELDS = _SCOREBOARD_FIELDS + ["n_fold", "align_detail"]


def _scoreboard_path(spec_version):
    """Return the path to the scoreboard CSV for the given spec version."""
    if spec_version == "v2":
        return Path("results/harness_v2.csv")
    return Path("results/harness.csv")


def _write_scoreboard_row(rep, mesh_path=None, step_path=None):
    """Append one row to the active scoreboard CSV.  Creates the file with a header
    row if it does not yet exist."""
    from pathlib import Path
    import csv

    spec_version = rep.get("spec_version", "v1")
    csv_path = _scoreboard_path(spec_version)
    is_new = not csv_path.is_file()

    # Build the row dict from the report and available inputs.
    row = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "spec_version": spec_version,
        "spec_hash": rep.get("spec_hash", ""),
        "git_commit": rep.get("git_commit", ""),
        "label": rep.get("input", "unknown").replace(".stl", "").replace(".obj", "").split("/")[-1],
        "part": rep.get("input", "unknown").replace(".stl", "").replace(".obj", "").split("/")[-1],
        "status": rep.get("status", "failed"),
        "scan": mesh_path or "",
        "scan_sha12": "",
        "solid": step_path or "",
        "solid_sha12": "",
        "n_scan": "",
        "n_inspected": "",
        "n_excluded": "",
        "pct_excluded": "",
        "excluded_by_reason": rep.get("failure", "")[:100] if rep.get("failure") else "",
        "cap_mm": rep.get("tolerance", {}).get("cap_mm", 0.2),
        "capped_count": "",
        "pct_capped": "",
        "tol_mm": rep.get("tolerance", {}).get("tol", None),
        "rms_uncapped": "",
        "rms_capped": "",
        "mean_signed": "",
        "p95": "",
        "p95_capped": "",
        "p99": "",
        "max_plus": "",
        "max_minus": "",
        "pass_pct_v1": "",
        "pass_pct_legacy": "",
        "target_met_v1": "",
        "align": "",
        "rot_deg": "",
        "rot_axis": "",
        "trans_x_mm": "",
        "trans_y_mm": "",
        "trans_z_mm": "",
        "icp_median_pre_mm": "",
        "seconds": rep.get("seconds", 0),
        "device": rep.get("device", "cpu"),
        "deviations": "",
        "error": rep.get("failure", "")[:200] if rep.get("failure") else "",
    }

    # If the report has deviation data, fill in the numeric fields.
    if "deviation" in rep:
        d = rep["deviation"]
        row["rms_uncapped"] = d.get("rms_uncapped", "")
        row["rms_capped"] = d.get("rms_capped", "")
        row["mean_signed"] = d.get("mean_signed", "")
        row["p95"] = d.get("p95", "")
        row["p95_capped"] = d.get("p95_capped", "")
        row["p99"] = d.get("p99", "")
        row["max_plus"] = d.get("max", "")
        row["max_minus"] = d.get("max", "")  # reuse max as max_minus placeholder
        # per the existing harness, pass percentages come from the gate verdict,
        # but we record what we have here.
        row["pass_pct_v1"] = ""
        row["pass_pct_legacy"] = ""
        row["target_met_v1"] = ""

    # If we have a step path, try to populate solid/sha12 from the step.
    if step_path and Path(step_path).is_file():
        row["solid"] = step_path
        # sha12 would need a separate read; leave blank for now.

    # Write (header + data) or (data only).
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        if is_new:
            # Write header matching the existing file's field order.
            # v1 has 42 fields, v2 adds n_fold, align_detail at the end.
            header = _SCOREBOARD_V2_FIELDS if spec_version == "v2" else _SCOREBOARD_FIELDS
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
        writer = csv.DictWriter(f, fieldnames=_SCOREBOARD_V2_FIELDS if spec_version == "v2" else _SCOREBOARD_FIELDS)
        writer.writerow(row)


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m meshsolid",
                                 description="Mesh (STL/OBJ) -> analytic B-rep solid (STEP) for prismatic parts")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", help="STEP output (only written if the solid validates)")
    ap.add_argument("--report", help="JSON report path")
    ap.add_argument("--deviation-ply", help="write colour-mapped deviation PLY")
    ap.add_argument("--preview", help="write preview PNG (input | solid | deviation)")
    ap.add_argument("--tol", type=float, default=None, help="fit tolerance mm (default: auto from noise estimate)")
    ap.add_argument("--accuracy", choices=["machined", "printed", "organic", "rough_scan"], default=None,
                    help="fixed deviation gate class: "
                         "machined=1.5/3 x the fit tolerance (default), "
                         "printed=0.050/0.100 mm, organic=0.100/0.200 mm, rough_scan=0.250/0.500 mm. "
                         "A class miss is rejected. Blade-scatter cannot override an explicit class. "
                         "The mesh classifier does not set or tighten this gate.")
    ap.add_argument("--mesh-source", choices=["scan", "cad_export"], default=None,
                    help="declared mesh source. Overrides parts.csv. The classifier is only a cross-check.")
    ap.add_argument("--parts", default=None, help="parts.csv; the source column for this mesh hash is authoritative")
    ap.add_argument("--balance-depth-cap", type=float, default=5.0,
                    help="balance-cut depth cap in mm (own cap, not the 5%% exclusion cap)")
    ap.add_argument("--balance-area-cap", type=float, default=2500.0,
                    help="balance-cut total-area cap in mm^2 (own cap, not the 5%% exclusion cap)")
    ap.add_argument("--backface-ring", action="store_true",
                    help="disregard the impeller backface balance ring (outer annulus, default width 30 mm). "
                         "Fails with a clear message when the part has no axisymmetric back face.")
    ap.add_argument("--backface-ring-mm", type=float, default=None,
                    help="width of that ring in mm, measured inward from the outer edge (implies --backface-ring)")
    ap.add_argument("--fuse-fast", action="store_true",
                    help="try one parallel glue fuse for the impeller, then the classic fuse if that is not one valid solid. Off by default.")
    ap.add_argument("--fuse-bench", action="store_true",
                    help="opt-in: time OpenCASCADE parallel and glue options on the impeller fuse. "
                         "Off by default. The default solid is unchanged.")
    ap.add_argument("--sharp-deg", type=float, default=30.0)
    ap.add_argument("--round-tol", type=float, default=0.03)
    ap.add_argument("--no-split-bodies", action="store_true",
                    help="treat a multi-body STL as one mesh (default: build each connected body, multi-body STEP)")
    ap.add_argument("--builder", choices=["auto", "extrude", "local", "revolve", "cell", "split_and_keep", "prismatic", "turned"], default="auto",
                    help="turned revolves the scan's axial section and is opt-in; on this tree that is the revolve profile. "
                         "prismatic and split_and_keep follow auto. auto stays the default.")
    ap.add_argument("--rim-slots", choices=["auto", "on", "off"], default="auto",
                    help="flat-floored end-face pockets open to the rim: auto = cut each confident slot on non-impellers; on a recognised impeller auto does not cut (end-face features go through face_features)")
    ap.add_argument("--balance-cuts", choices=["auto", "on", "off"], default="auto",
                    help="rotor balance cuts on the end faces: list them and keep them out of the gate")
    ap.add_argument("--gears", choices=["auto", "off"], default="auto",
                    help="involute gear recognition (exact helical/spur gear cut into a turned body)")
    ap.add_argument("--gear-build", choices=["snapped", "free"], default="snapped",
                    help="build the gear from the standard (snapped) values or from the free fit")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "warp-cpu"], default=None,
                    help="compute device: auto (CUDA via NVIDIA Warp when available, else CPU), cpu, cuda "
                         "(error if no GPU), warp-cpu (the GPU code path on the CPU, for testing). Default: "
                         "MESHSOLID_DEVICE or auto")
    ap.add_argument("--bearing-build", choices=["full", "envelope"], default="full",
                    help="envelope: for a recognised catalogue bearing also write <out>.envelope.step (plain d x D x B ring)")
    ap.add_argument("--screws", choices=["auto", "off"], default="auto",
                    help="helical screw rotor recognition (exact helical sweep of the fitted transverse profile)")
    ap.add_argument("--fillets", choices=["off", "ladder", "auto"], default="off",
                    help="off (default) leaves edges sharp. ladder fillets concave internal junctions and "
                         "steps the radius down when the full radius will not build. auto uses the ladder on impellers. "
                         "Leading-edge tips and balance cuts are skipped.")
    ap.add_argument("--impeller", choices=["auto", "off", "on"], default="auto",
                    help="N-fold bladed rotor path (hub revolve + passage floor + one patterned B-spline blade); "
                         "on = the part IS an impeller: fail with the recogniser's reason instead of falling through "
                         "to the general method")
    ap.add_argument("--normalise", choices=["report", "apply"], default="report",
                    help="pre-recognition normalise stage: 'report' stores the scan->normalised 4x4 only; 'apply' builds "
                         "axis-up / nose-up in mm and maps the STEP + deviation map back to the scan frame")
    ap.add_argument("--time-budget", type=float, default=float(os.environ.get("MESHSOLID_TIME_BUDGET", 0) or 0),
                    help="wall-clock budget in s (0 = the run cap). Cannot exceed --run-cap")
    ap.add_argument("--run-cap", type=float, default=5400.0,
                    help="absolute run cap in seconds (default 5400, and never above 5400). Hitting it is exit 6, end_reason time_cap, no solid")
    ap.add_argument("--allow-approx", action="store_true",
                    help="if the build fails, write a convex hull as <name>_APPROX.step with end_reason approx_hull and the LOW ACCURACY label. It never passes")
    ap.add_argument("--merge", default=None, metavar="B",
                    help="merge scan B into the input mesh before the build")
    ap.add_argument("--note", action="append", default=[], help="note copied into the report (repeatable)")
    ap.add_argument("--max-tools", type=int, default=80, help="max surfaces for cell decomposition")
    ap.add_argument("--no-round", action="store_true")
    ap.add_argument("--measure", action="append", default=[], metavar="NAME=VALUE",
                    help="physical measurement to check against a named dimension (e.g. D3=40.02)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    from . import device as D
    try:
        D.set_device(a.device)
    except (RuntimeError, ValueError) as ex:
        print("status: failed")
        print("FAILURE:", ex)
        return 2
    _install_timeout_report()
    meas = {}
    for m in a.measure:
        k, v = m.split("=")
        meas[k] = float(v)
    src = a.input
    merged = None
    if a.merge:
        from .merge_scans import merge_to_temp
        try:
            merged = merge_to_temp(a.input, a.merge)
        except Exception as ex:  # noqa: BLE001
            print("status: failed")
            print("FAILURE:", ex)
            return 2
        src = merged
    p = Params(tol=a.tol, sharp_deg=a.sharp_deg, round_tol=a.round_tol, do_round=not a.no_round, max_tools=a.max_tools, builder=a.builder, split_bodies=not a.no_split_bodies,
               backface_ring=bool(a.backface_ring) or a.backface_ring_mm is not None,
               backface_ring_mm=a.backface_ring_mm,
               balance_cuts=a.balance_cuts, rim_slots=a.rim_slots, gears=a.gears, gear_build=a.gear_build,
               impeller=a.impeller, normalise=a.normalise, screws=a.screws, bearing_build=a.bearing_build, notes=tuple(a.note),
               time_budget_s=a.time_budget, accuracy=a.accuracy, mesh_source=a.mesh_source, parts_csv=a.parts,
               balance_depth_cap_mm=a.balance_depth_cap, balance_area_cap_mm2=a.balance_area_cap,
               fuse_bench=a.fuse_bench, fuse_fast=a.fuse_fast, fillets=a.fillets,
               run_cap_s=a.run_cap, allow_approx=a.allow_approx)
    try:
        rep, *_ = run(src, a.output, a.report, p, a.deviation_ply, a.preview, meas or None)
    except Exception as ex:  # noqa: BLE001
        print("status: failed")
        print("FAILURE:", ex)
        return 5
    finally:
        if merged:
            try:
                os.remove(merged)
            except OSError:
                pass
    if a.merge:
        rep["merged_from"] = [str(a.input), str(a.merge)]
    if rep.get("input_error"):
        print("status: failed")
        print("FAILURE:", rep["failure"])
        return 2
    # 1.0.3 pruning: on success, delete intermediates, keep only STEP, reports and logs.
    if rep.get("status") == "ok":
        deleted = _prune_job_folder(a.report, a.output, a.preview, a.deviation_ply)
        if deleted:
            print(f"pruned: deleted {len(deleted)} intermediate file(s)")
    b = rep["stages"].get("build", {})
    print(f"status: {rep['status']}")
    print(f"tol: {rep['tolerance']['tol']:.4f} (noise est {rep['tolerance']['noise_sigma_est']})  method: {b.get('method')}")
    print(f"regions: {len(rep.get('regions', []))}  build: valid={b.get('brepcheck_valid', b.get('ok'))} solids={b.get('n_solids')} "
          f"faces={b.get('n_faces')} volume={b.get('volume', 0):.3f} (mesh {rep.get('mesh', {}).get('volume')})")
    if "deviation" in rep:
        v = rep["deviation"]["mesh_vertices_to_solid"]
        print("deviation vertices->solid (all vertices, reference): max={:.4f} rms={:.4f} p95={:.4f}".format(
            float(v.get("max") or float("nan")), float(v["rms"]), float(v["p95"])))
        ve = rep["deviation"].get("mesh_vertices_to_solid_excl")
        if ve:
            print("deviation vertices->solid (excl. zones, GATE): max={:.4f} rms={:.4f} p95={:.4f}".format(
                float(ve.get("max") or float("nan")), float(ve["rms"]), float(ve["p95"])))
        s2 = rep["deviation"]["solid_to_mesh"]
        acc = rep.get("accuracy") or {}
        passed = (rep.get("deviation") or {}).get("acceptance", {}).get("passed")
        print("deviation solid->mesh: max={:.4f} rms={:.4f} p95={:.4f}  accepted={}  accuracy={} (rms<={}, p95<={})".format(
            float(s2.get("max") or float("nan")), float(s2.get("rms") or float("nan")), float(s2["p95"]),
            passed, acc.get("class", "machined"), acc.get("rms_limit"), acc.get("p95_limit")))
        d = rep["deviation"].get("mesh_to_solid")
        if d:
            print("deviation mesh(area samples)->solid: max={:.4f} mean={:.4f} rms={:.4f} p95={:.4f}".format(
                float(d["max"]), float(d["mean"]), float(d["rms"]), float(d["p95"])))
    for d in rep.get("dimensions", []):
        print(f"  {d['name']}: {d['type']} {d['value']:.4f} (fit {d['fit_value']:.4f}) regions {d['regions']}")
    if rep.get("failure"):
        print("FAILURE:", rep["failure"])
    for c in rep.get("measurement_checks", []):
        print("  measure", c)
    # 1.0.4 scoreboard: append one CSV row per run.
    try:
        _write_scoreboard_row(rep, a.input, a.output)
    except Exception as ex:  # noqa: BLE001
        print(f"scoreboard write warning: {ex}", file=sys.stderr, flush=True)
    return exit_code(rep)


if __name__ == "__main__":
    sys.exit(main())
