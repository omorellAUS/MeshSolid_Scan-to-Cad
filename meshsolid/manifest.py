"""Stage 1 (2.0.9) PR 3: pre-B-Rep hygiene gate, manifest.json choke-point bundle,
and compact triage summary.

Deterministic and non-breaking: hygiene flags bad scans before expensive OCC passes
without aborting valid meshes, and manifest.json ranks the four roadmap choke points
by failure impact keyed by (tangent_contacts, free_edge_delta, dropped_piece_count,
regions_without_piece) rather than raw face area alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .exitcodes import exit_code as _exit_code

MANIFEST_SCHEMA_VERSION = "2.0.9-choke-v1"

_CHOKE_ORDER = {
    "sew_build_fault": 0,
    "intake_gate": 1,
    "route_feature_check": 2,
    "sign_off_deviation": 3,
}

_SEVERITY_RANK = {
    "high": 3,
    "medium": 2,
    "low": 1,
    "none": 0,
}


def manifest_path_for(report_path: str | Path | None) -> Path | None:
    """Return the sibling manifest JSON path for a report path.

    - report.json -> manifest.json
    - job.report.json -> job.manifest.json
    - job.json -> job.manifest.json
    """
    if not report_path:
        return None
    p = Path(report_path)
    low = p.name.lower()
    if low == "report.json":
        return p.with_name("manifest.json")
    if low.endswith(".report.json"):
        return p.with_name(p.name[: -len(".report.json")] + ".manifest.json")
    return p.with_name(p.stem + ".manifest.json")


def _connected_face_components(faces: np.ndarray, edge_inv: np.ndarray) -> int:
    """Count edge-connected face components in O(F log F) without Python loops."""
    n_faces = int(len(faces))
    if n_faces <= 1:
        return n_faces
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    face_ids = np.repeat(np.arange(n_faces, dtype=np.int64), 3)
    order = np.argsort(edge_inv, kind="mergesort")
    e_sorted = edge_inv[order]
    f_sorted = face_ids[order]
    same = e_sorted[1:] == e_sorted[:-1]
    rows = f_sorted[:-1][same]
    cols = f_sorted[1:][same]
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_faces, n_faces),
    )
    n_comp, _ = connected_components(graph, directed=False)
    return int(n_comp)


def inspect_mesh_hygiene(mesh, repair_report=None) -> dict[str, Any]:
    """Run a fast, deterministic pre-B-Rep hygiene inspection on a trimesh.Trimesh.

    Never raises on unusual topology and never aborts the pipeline; callers record
    the returned dict under report["stages"]["hygiene"] and feed it into
    Choke Point 1 (intake_gate) of manifest.json.
    """
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_verts = int(len(verts))
    n_faces = int(len(faces))

    is_watertight = bool(getattr(mesh, "is_watertight", False))
    winding_consistent = bool(getattr(mesh, "is_winding_consistent", False))

    if n_faces > 0:
        edges = np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        )
        uniq_edges, inv_flat, edge_cnt = np.unique(
            edges, axis=0, return_inverse=True, return_counts=True
        )
        inv_flat = inv_flat.ravel()
        edge_inv_per_face = inv_flat.reshape(3, n_faces).T.ravel()
        open_boundary_edges = int((edge_cnt == 1).sum())
        non_manifold_edges = int((edge_cnt > 2).sum())
        n_edges = int(len(uniq_edges))

        dup_v = (
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0])
        )
        fv = verts[faces]
        non_finite = ~np.isfinite(fv).all(axis=(1, 2))
        cross = np.cross(fv[:, 1] - fv[:, 0], fv[:, 2] - fv[:, 0])
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        degenerate_faces = int((dup_v | non_finite | ~(areas > 1e-12)).sum())

        sorted_faces = np.sort(faces, axis=1)
        _, f_cnt = np.unique(sorted_faces, axis=0, return_counts=True)
        duplicate_faces = int((f_cnt - 1).sum())

        disconnected_components = _connected_face_components(faces, edge_inv_per_face)
        euler_number = int(getattr(mesh, "euler_number", n_verts - n_edges + n_faces))
    else:
        open_boundary_edges = 0
        non_manifold_edges = 0
        degenerate_faces = 0
        duplicate_faces = 0
        disconnected_components = 0
        euler_number = 0

    removed_internal = int(getattr(repair_report, "removed_internal_walls", 0) or 0)
    self_intersection_flag = bool(non_manifold_edges > 0 or removed_internal > 0)

    findings: list[str] = []
    if open_boundary_edges > 0:
        findings.append(f"open_boundary_edges: {open_boundary_edges}")
    if not is_watertight:
        findings.append("not_watertight")
    if non_manifold_edges > 0:
        findings.append(f"non_manifold_edges: {non_manifold_edges}")
    if not winding_consistent:
        findings.append("winding_inconsistent")
    if degenerate_faces > 0:
        findings.append(f"degenerate_faces: {degenerate_faces}")
    if duplicate_faces > 0:
        findings.append(f"duplicate_faces: {duplicate_faces}")
    if disconnected_components > 1:
        findings.append(f"disconnected_components: {disconnected_components}")
    if removed_internal > 0:
        findings.append(f"removed_internal_walls: {removed_internal}")

    degen_frac = (degenerate_faces / n_faces) if n_faces > 0 else 0.0
    if (
        non_manifold_edges > 0
        or (not is_watertight and open_boundary_edges > 0)
        or degen_frac >= 0.01
    ):
        hygiene_status = "quarantine_recommended"
        recommended_action = "quarantine"
    elif findings:
        hygiene_status = "warn"
        recommended_action = "proceed_auto"
    else:
        hygiene_status = "clean"
        recommended_action = "proceed_auto"

    return {
        "vertex_count": n_verts,
        "face_count": n_faces,
        "is_watertight": is_watertight,
        "winding_consistent": winding_consistent,
        "open_boundary_edges": open_boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "degenerate_faces": degenerate_faces,
        "duplicate_faces": duplicate_faces,
        "disconnected_components": disconnected_components,
        "euler_number": euler_number,
        "self_intersection_flag": self_intersection_flag,
        "self_intersection_checked": False,
        "hygiene_status": hygiene_status,
        "findings": findings,
        "recommended_action": recommended_action,
    }


def _collect_grid_captures(obj: Any, out: list[str]) -> None:
    """Recursively collect .npz grid_capture paths from impeller stats."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "grid_capture" and isinstance(v, str) and v:
                if v not in out:
                    out.append(v)
            elif isinstance(v, (dict, list)):
                _collect_grid_captures(v, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _collect_grid_captures(item, out)


def _as_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _extract_free_edges(d: dict[str, Any]) -> int | None:
    for key in ("free_edges", "sew_free_edges", "open_edges"):
        v = d.get(key)
        if v is not None and not isinstance(v, bool):
            try:
                iv = int(v)
                if iv >= 0:
                    return iv
            except (TypeError, ValueError):
                pass
    return None


def _build_sources(rep: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stages = rep.get("stages") if isinstance(rep.get("stages"), dict) else {}
    build = stages.get("build") if isinstance(stages.get("build"), dict) else {}
    raw_attempts = build.get("attempts")
    attempts = [a for a in raw_attempts if isinstance(a, dict)] if isinstance(raw_attempts, list) else []
    return build, attempts


def _merge_region_evidence(
    rep: dict[str, Any],
    build: dict[str, Any],
    attempts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Link per-region surface types, no_piece_diag, bspline_routing, and trim/seam counts."""
    sources = list(attempts) + ([build] if build else [])

    rep_regions: dict[int, dict[str, Any]] = {}
    for r in rep.get("regions") or []:
        if isinstance(r, dict) and r.get("id") is not None:
            try:
                rep_regions[int(r["id"])] = r
            except (TypeError, ValueError):
                pass

    nop_set: set[int] = set()
    no_piece_by_rid: dict[int, dict[str, Any]] = {}
    bspline_by_rid: dict[int, dict[str, Any]] = {}
    trim_by_rid: dict[int, dict[str, Any]] = {}
    free_near_by_rid: dict[int, int] = {}
    split_errors_by_rid: dict[int, list[str]] = {}
    invalid_by_rid: dict[int, int] = {}

    for src in sources:
        for r in src.get("regions_without_piece") or []:
            try:
                nop_set.add(int(r))
            except (TypeError, ValueError):
                pass
        npd = src.get("no_piece_diag")
        if isinstance(npd, dict):
            for k, v in npd.items():
                if not isinstance(v, dict):
                    continue
                try:
                    rid = int(k)
                except (TypeError, ValueError):
                    continue
                nop_set.add(rid)
                prev = no_piece_by_rid.get(rid)
                if prev is None or (len(v.get("pieces") or []) >= len(prev.get("pieces") or [])):
                    no_piece_by_rid[rid] = v
        for entry in src.get("bspline_routing") or []:
            if isinstance(entry, dict) and entry.get("region") is not None:
                try:
                    rid = int(entry["region"])
                    bspline_by_rid[rid] = entry
                except (TypeError, ValueError):
                    pass
        for entry in src.get("region_trim_diag") or []:
            if isinstance(entry, dict) and entry.get("region") is not None:
                try:
                    rid = int(entry["region"])
                    prev = trim_by_rid.get(rid)
                    if prev is None or _as_int(entry.get("free_edges_near")) >= _as_int(prev.get("free_edges_near")):
                        trim_by_rid[rid] = entry
                except (TypeError, ValueError):
                    pass
        fnr = src.get("free_edges_near_regions")
        if isinstance(fnr, dict):
            for k, v in fnr.items():
                try:
                    rid = int(k)
                    free_near_by_rid[rid] = max(free_near_by_rid.get(rid, 0), _as_int(v))
                except (TypeError, ValueError):
                    pass
        for sf in src.get("split_failures") or []:
            if isinstance(sf, dict) and sf.get("region") is not None:
                try:
                    rid = int(sf["region"])
                    split_errors_by_rid.setdefault(rid, []).append(str(sf.get("error", "")))
                except (TypeError, ValueError):
                    pass
        for inv in src.get("invalid_pieces") or []:
            if isinstance(inv, dict) and inv.get("region") is not None:
                try:
                    rid = int(inv["region"])
                    invalid_by_rid[rid] = invalid_by_rid.get(rid, 0) + 1
                except (TypeError, ValueError):
                    pass

    all_rids = (
        nop_set
        | set(no_piece_by_rid)
        | set(bspline_by_rid)
        | set(trim_by_rid)
        | {k for k, v in free_near_by_rid.items() if v > 0}
        | set(split_errors_by_rid)
        | set(invalid_by_rid)
    )

    evidence: list[dict[str, Any]] = []
    for rid in sorted(all_rids):
        r_meta = rep_regions.get(rid) or {}
        npd = no_piece_by_rid.get(rid)
        bsp = bspline_by_rid.get(rid)
        trm = trim_by_rid.get(rid) or {}

        kind = (
            (trm.get("kind"))
            or (npd.get("kind") if npd else None)
            or (bsp.get("kind") if bsp else None)
            or ((r_meta.get("primitive") or {}).get("kind") if isinstance(r_meta.get("primitive"), dict) else r_meta.get("kind"))
        )
        area = (
            trm.get("area")
            if trm.get("area") is not None
            else (npd.get("area") if npd and npd.get("area") is not None
                  else (bsp.get("area") if bsp and bsp.get("area") is not None else r_meta.get("area")))
        )
        free_near = max(free_near_by_rid.get(rid, 0), _as_int(trm.get("free_edges_near")))
        split_errs = list(split_errors_by_rid.get(rid) or trm.get("split_errors") or [])
        invalid_n = max(invalid_by_rid.get(rid, 0), _as_int(trm.get("invalid_pieces")))

        issues: list[str] = list(trm.get("issues") or [])
        if rid in nop_set and "no_kept_piece" not in issues:
            issues.append("no_kept_piece")
        if split_errs and "split_failed" not in issues:
            issues.append("split_failed")
        if invalid_n > 0 and "invalid_piece" not in issues:
            issues.append("invalid_piece")
        if free_near > 0 and "free_edges" not in issues:
            issues.append("free_edges")
        if bsp and bsp.get("guarded") and "guarded_bspline_saddle" not in issues:
            issues.append("guarded_bspline_saddle")

        npd_summary = None
        drop_reasons: list[str] = []
        if npd is not None:
            pieces = [p for p in (npd.get("pieces") or []) if isinstance(p, dict)]
            legacy = npd.get("pieces(area,frac,median_dist)") or []
            drop_reasons = sorted({str(p["drop_reason"]) for p in pieces if p.get("drop_reason")})
            sliver_count = sum(1 for p in pieces if p.get("is_sliver"))
            best_frac = None
            fracs = [float(p["area_frac"]) for p in pieces if p.get("area_frac") is not None]
            if not fracs and legacy:
                fracs = [float(t[1]) for t in legacy if isinstance(t, (list, tuple)) and len(t) >= 2]
            if fracs:
                best_frac = round(max(fracs), 4)
            npd_summary = {
                "keep_frac": npd.get("keep_frac", 0.5),
                "n_tools": npd.get("n_tools"),
                "best_area_frac": best_frac,
                "drop_reasons": drop_reasons,
                "sliver_count": sliver_count,
                "pieces_count": len(pieces) if pieces else len(legacy),
            }

        bsp_summary = None
        if bsp is not None:
            bsp_summary = {
                "guarded": bool(bsp.get("guarded")),
                "area_frac": bsp.get("area_frac"),
                "neighbour_blends": bsp.get("neighbour_blends"),
                "tangent_contacts": bsp.get("tangent_contacts"),
                "reason": bsp.get("reason"),
            }

        if split_errs:
            diagnosis = "split_failed"
        elif rid in nop_set:
            if "below_keep_fraction" in drop_reasons or (
                npd_summary is not None
                and npd_summary["best_area_frac"] is not None
                and npd_summary["best_area_frac"] < float(npd_summary.get("keep_frac") or 0.5)
                and not set(drop_reasons).issubset({"sliver", "degenerate", "no_samples"})
            ):
                diagnosis = "missed_keep_threshold"
            elif drop_reasons and set(drop_reasons).issubset({"sliver", "degenerate", "no_samples"}):
                diagnosis = "sliver_or_degenerate_drop"
            else:
                diagnosis = "no_kept_piece"
        elif bsp_summary and bsp_summary["guarded"]:
            diagnosis = "guarded_bspline_saddle"
        elif free_near > 0:
            diagnosis = "seam_free_edges"
        elif invalid_n > 0:
            diagnosis = "invalid_piece"
        else:
            diagnosis = "observed"

        evidence.append({
            "region_id": rid,
            "kind": kind,
            "area": area,
            "in_regions_without_piece": rid in nop_set,
            "free_edges_near": free_near,
            "split_failures": len(split_errs),
            "split_errors": split_errs[:4],
            "invalid_pieces": invalid_n,
            "issues": issues,
            "no_piece_diag": npd_summary,
            "bspline_routing": bsp_summary,
            "diagnosis": diagnosis,
        })

    evidence.sort(
        key=lambda e: (
            -int(e["in_regions_without_piece"]),
            -int(e["free_edges_near"]),
            -int(e["split_failures"]),
            -int(bool((e.get("bspline_routing") or {}).get("guarded"))),
            int(e["region_id"]),
        )
    )
    meta = {
        "regions_without_piece": sorted(nop_set),
        "split_failed_regions": sorted(k for k, v in split_errors_by_rid.items() if v),
        "guarded_bspline_regions": sorted(k for k, v in bspline_by_rid.items() if v.get("guarded")),
    }
    return evidence, meta


def _extract_deviation_metrics(rep: dict[str, Any]) -> dict[str, Any]:
    dev = rep.get("deviation") if isinstance(rep.get("deviation"), dict) else {}
    acc = rep.get("accuracy") if isinstance(rep.get("accuracy"), dict) else {}
    acceptance = dev.get("acceptance") if isinstance(dev.get("acceptance"), dict) else {}
    primary = (
        dev.get("mesh_vertices_to_solid_excl")
        or dev.get("mesh_vertices_to_solid")
        or dev.get("solid_to_mesh")
        or {}
    )
    if not isinstance(primary, dict):
        primary = {}
    return {
        "gate_class": acc.get("class"),
        "rms_limit": acc.get("rms_limit"),
        "p95_limit": acc.get("p95_limit"),
        "rms": primary.get("rms"),
        "p95": primary.get("p95"),
        "accepted": acceptance.get("passed"),
        "summary": acceptance.get("summary"),
    }


def build_manifest(
    rep: dict[str, Any],
    *,
    report_path: str | Path | None = None,
    step_path: str | Path | None = None,
    preview_path: str | Path | None = None,
    deviation_ply_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the versioned 2.0.9 manifest.json choke-point evidence bundle."""
    stages = rep.get("stages") if isinstance(rep.get("stages"), dict) else {}
    build, attempts = _build_sources(rep)
    rc = _exit_code(rep)
    status = rep.get("status")
    end_reason = rep.get("end_reason")

    grid_captures: list[str] = []
    _collect_grid_captures(rep.get("impeller"), grid_captures)
    _collect_grid_captures(stages.get("impeller"), grid_captures)

    # ---- Choke Point 1: Intake gate ----
    hygiene = stages.get("hygiene") if isinstance(stages.get("hygiene"), dict) else {}
    hygiene_status = hygiene.get("hygiene_status") or "unknown"
    hygiene_findings = list(hygiene.get("findings") or [])
    intake_triggered = hygiene_status in ("warn", "quarantine_recommended")
    intake_severity = (
        "high" if hygiene_status == "quarantine_recommended"
        else ("medium" if hygiene_status == "warn" else "none")
    )
    intake_action = hygiene.get("recommended_action") or (
        "quarantine" if hygiene_status == "quarantine_recommended" else "proceed_auto"
    )
    intake_gate = {
        "hygiene_status": hygiene_status,
        "findings": hygiene_findings,
        "metrics": {
            k: hygiene.get(k)
            for k in (
                "vertex_count",
                "face_count",
                "is_watertight",
                "winding_consistent",
                "open_boundary_edges",
                "non_manifold_edges",
                "degenerate_faces",
                "duplicate_faces",
                "disconnected_components",
                "euler_number",
                "self_intersection_flag",
            )
            if k in hygiene
        },
        "mesh_source": rep.get("mesh_source"),
        "input_class": (rep.get("input_class") or {}).get("class")
        if isinstance(rep.get("input_class"), dict) else None,
        "recommended_action": intake_action,
    }
    # 2.1.0 PR 2: additive crease-denoise summary (only when the run recorded the stage).
    _cd = stages.get("crease_denoise")
    if isinstance(_cd, dict):
        intake_gate["crease_denoise"] = {
            k: _cd.get(k)
            for k in (
                "mode",
                "applied",
                "reason",
                "gate_reason",
                "crease_angle_deg",
                "iterations",
                "locked_crease_edges",
                "locked_vertices",
                "total_vertices",
                "rms_displacement_mm",
                "max_displacement_mm",
                "locked_vertex_max_drift_mm",
                "normal_rms_before_deg",
                "normal_rms_after_deg",
            )
            if k in _cd
        }

    # ---- Choke Point 2: Route / feature check ----
    cell_precheck = build.get("cell_precheck")
    if cell_precheck is None:
        for a in attempts:
            if isinstance(a.get("cell_precheck"), dict):
                cell_precheck = a["cell_precheck"]
                break
    bspline_routing = build.get("bspline_routing")
    if bspline_routing is None:
        for a in attempts:
            if isinstance(a.get("bspline_routing"), list):
                bspline_routing = a["bspline_routing"]
                break
    bspline_routing = list(bspline_routing or [])
    guarded_bspline = [e for e in bspline_routing if isinstance(e, dict) and e.get("guarded")]
    impeller_probe = stages.get("impeller_probe") if isinstance(stages.get("impeller_probe"), dict) else None
    coaxial_area_frac = None
    for cand in (stages.get("revolve_profile"), build):
        if isinstance(cand, dict) and cand.get("coaxial_area_frac") is not None:
            coaxial_area_frac = cand.get("coaxial_area_frac")
            break
    builder_name = build.get("builder") or build.get("method")
    if not builder_name and (
        rep.get("impeller")
        or (isinstance(rep.get("failure_detail"), dict) and rep["failure_detail"].get("builder") == "impeller")
    ):
        builder_name = "impeller"
    route_triggered = bool(
        (isinstance(cell_precheck, dict) and cell_precheck.get("skipped"))
        or guarded_bspline
    )
    route_severity = "medium" if guarded_bspline else ("low" if route_triggered else "none")
    route_action = (
        "override_freeform" if guarded_bspline
        else ("route_builder" if route_triggered else "proceed_auto")
    )
    route_feature_check = {
        "builder": builder_name,
        "cell_precheck": cell_precheck,
        "bspline_routing": bspline_routing,
        "guarded_bspline_regions": sorted(
            int(e["region"]) for e in guarded_bspline if e.get("region") is not None
        ),
        "impeller_probe": (
            {
                "blades": impeller_probe.get("blades"),
                "reason": impeller_probe.get("reason"),
            }
            if impeller_probe is not None else None
        ),
        "coaxial_area_frac": coaxial_area_frac,
        "recommended_action": route_action,
    }

    # ---- Choke Point 3: Sew / build fault ----
    region_evidence, reg_meta = _merge_region_evidence(rep, build, attempts)

    sources = list(attempts) + ([build] if build else [])
    tangent_contacts = max(
        (_as_int(s.get("tangent_contacts")) for s in sources),
        default=0,
    )
    if not tangent_contacts and bspline_routing:
        tangent_contacts = max(
            (_as_int(e.get("tangent_contacts")) for e in bspline_routing if isinstance(e, dict)),
            default=0,
        )

    attempt_free_edges = [fe for fe in (_extract_free_edges(a) for a in attempts) if fe is not None]
    if not attempt_free_edges:
        b_fe = _extract_free_edges(build)
        if b_fe is not None:
            attempt_free_edges = [b_fe]
    if len(attempt_free_edges) >= 2:
        free_edge_delta = int(attempt_free_edges[-1] - attempt_free_edges[0])
    else:
        free_edge_delta = 0
    worst_free_edges = max(attempt_free_edges) if attempt_free_edges else 0
    final_free_edges = attempt_free_edges[-1] if attempt_free_edges else 0

    dropped_piece_count = max(
        (_as_int(s.get("pieces_dropped")) for s in sources),
        default=0,
    )
    if dropped_piece_count == 0 and reg_meta["regions_without_piece"]:
        dropped_piece_count = sum(
            max(1, _as_int((e.get("no_piece_diag") or {}).get("pieces_count")))
            for e in region_evidence
            if e["in_regions_without_piece"]
        )

    early_exit_reasons = []
    for s in sources:
        for k in ("early_exit_reason", "maker_volume_skipped"):
            val = s.get(k)
            if isinstance(val, str) and val and val not in early_exit_reasons:
                early_exit_reasons.append(val)

    failure_detail = rep.get("failure_detail") if isinstance(rep.get("failure_detail"), dict) else None
    blade_trim_timeout = rep.get("blade_trim_timeout") if isinstance(rep.get("blade_trim_timeout"), dict) else None

    top_region_trim_diag: list[dict[str, Any]] = []
    for s in sources:
        rtd = s.get("region_trim_diag")
        if isinstance(rtd, list) and rtd:
            top_region_trim_diag = list(rtd[:10])
            break

    sew_triggered = bool(
        end_reason in ("builder_failed", "approx_hull", "stage_limit", "fillet_incomplete", "timed_out", "time_cap", "crashed")
        or failure_detail is not None
        or blade_trim_timeout is not None
        or reg_meta["regions_without_piece"]
        or reg_meta["split_failed_regions"]
        or worst_free_edges > 0
        or (rc not in (0, 3) and status not in ("ok", "ok_no_output"))
    )
    if sew_triggered:
        if (
            end_reason in ("builder_failed", "crashed", "timed_out", "time_cap")
            or failure_detail is not None
            or blade_trim_timeout is not None
            or reg_meta["regions_without_piece"]
            or worst_free_edges > 0
        ):
            sew_severity = "high"
        else:
            sew_severity = "medium"
    else:
        sew_severity = "none"

    if blade_trim_timeout is not None:
        sew_action = "retry_with_tol"
    elif failure_detail is not None:
        sew_action = "handoff_parametric"
    elif reg_meta["regions_without_piece"] or worst_free_edges > 0:
        sew_action = "hybrid_export" if tangent_contacts >= 8 else "retry_with_tol"
    else:
        sew_action = "proceed_auto"

    sew_build_fault = {
        "attempts_count": len(attempts),
        "tangent_contacts": tangent_contacts,
        "free_edges_final": final_free_edges,
        "free_edges_worst": worst_free_edges,
        "free_edge_delta": free_edge_delta,
        "dropped_piece_count": dropped_piece_count,
        "regions_without_piece": reg_meta["regions_without_piece"],
        "split_failed_regions": reg_meta["split_failed_regions"],
        "early_exit_reasons": early_exit_reasons,
        "failure_detail": failure_detail,
        "blade_trim_timeout": blade_trim_timeout,
        "top_region_trim_diag": top_region_trim_diag,
        "region_evidence": region_evidence,
        "grid_captures": grid_captures,
        "recommended_action": sew_action,
    }

    # ---- Choke Point 4: Sign-off / deviation ----
    dev_metrics = _extract_deviation_metrics(rep)
    from .gear_gate import summarize_gear_gate_from_report
    gear_gate = summarize_gear_gate_from_report(rep)
    gear_gate_failed = bool(gear_gate is not None and not gear_gate.get("passed", False))
    signoff_triggered = bool(
        end_reason in ("rejected_by_gate", "gate_rejected")
        or dev_metrics["accepted"] is False
        or gear_gate_failed
    )
    signoff_severity = "high" if signoff_triggered else "none"
    signoff_action = (
        "handoff_parametric" if signoff_triggered
        else ("accept_step" if rc == 0 else "reject")
    )
    sign_off_deviation = {
        **dev_metrics,
        "status": status,
        "end_reason": end_reason,
        "recommended_action": signoff_action,
    }
    if gear_gate is not None:
        sign_off_deviation["gear_gate"] = gear_gate

    # ---- Deterministic impact ranking ----
    zero_key = {
        "tangent_contacts": 0,
        "free_edge_delta": 0,
        "dropped_piece_count": 0,
        "regions_without_piece": 0,
    }
    sew_key = {
        "tangent_contacts": int(tangent_contacts),
        "free_edge_delta": int(free_edge_delta),
        "dropped_piece_count": int(dropped_piece_count),
        "regions_without_piece": len(reg_meta["regions_without_piece"]),
    }
    route_key = {
        "tangent_contacts": int(tangent_contacts) if guarded_bspline else 0,
        "free_edge_delta": 0,
        "dropped_piece_count": 0,
        "regions_without_piece": 0,
    }

    if failure_detail is not None:
        sew_summary = (
            f"builder_failed in {failure_detail.get('builder') or builder_name or 'builder'}"
            f".{failure_detail.get('stage') or 'build'}: {str(failure_detail.get('reason') or '')[:140]}"
        )
    elif blade_trim_timeout is not None:
        sew_summary = f"blade_trim_timeout ({blade_trim_timeout.get('timeout_s')}s) at {blade_trim_timeout.get('step')}"
    elif sew_triggered:
        sew_summary = (
            f"tangent_contacts={tangent_contacts}, free_edges={final_free_edges} "
            f"(delta={free_edge_delta:+d}), dropped_pieces={dropped_piece_count}, "
            f"regions_without_piece={reg_meta['regions_without_piece']}"
        )
    else:
        sew_summary = "no sew/build fault"

    ranked_choke_points = [
        {
            "choke_point": "sew_build_fault",
            "triggered": sew_triggered,
            "severity": sew_severity,
            "impact_key": sew_key,
            "affected_regions": [e["region_id"] for e in region_evidence[:10]],
            "summary": sew_summary,
            "recommended_action": sew_action,
        },
        {
            "choke_point": "intake_gate",
            "triggered": intake_triggered,
            "severity": intake_severity,
            "impact_key": dict(zero_key),
            "affected_regions": [],
            "summary": (
                f"hygiene={hygiene_status} ({', '.join(hygiene_findings[:4])})"
                if hygiene_findings else f"hygiene={hygiene_status}"
            ),
            "recommended_action": intake_action,
        },
        {
            "choke_point": "route_feature_check",
            "triggered": route_triggered,
            "severity": route_severity,
            "impact_key": route_key,
            "affected_regions": route_feature_check["guarded_bspline_regions"],
            "summary": (
                f"guarded bspline regions={route_feature_check['guarded_bspline_regions']}, "
                f"cell_precheck_skipped={bool(isinstance(cell_precheck, dict) and cell_precheck.get('skipped'))}"
                if route_triggered else "routing nominal"
            ),
            "recommended_action": route_action,
        },
        {
            "choke_point": "sign_off_deviation",
            "triggered": signoff_triggered,
            "severity": signoff_severity,
            "impact_key": dict(zero_key),
            "affected_regions": [],
            "summary": (
                (
                    f"gear_gate failed -> handoff_parametric (rms={dev_metrics['rms']}, "
                    f"p95={dev_metrics['p95']}, class={dev_metrics['gate_class']})"
                    if gear_gate_failed
                    else f"rejected_by_gate (rms={dev_metrics['rms']}, p95={dev_metrics['p95']}, "
                         f"class={dev_metrics['gate_class']})"
                )
                if signoff_triggered else f"sign-off status={status} ({end_reason})"
            ),
            "recommended_action": signoff_action,
        },
    ]

    ranked_choke_points.sort(
        key=lambda c: (
            1 if c["triggered"] else 0,
            c["impact_key"]["tangent_contacts"],
            c["impact_key"]["free_edge_delta"],
            c["impact_key"]["dropped_piece_count"],
            c["impact_key"]["regions_without_piece"],
            _SEVERITY_RANK.get(c["severity"], 0),
            -_CHOKE_ORDER.get(c["choke_point"], 99),
        ),
        reverse=True,
    )

    # ---- Compact triage summary (1-4 short deterministic lines) ----
    top_cp = ranked_choke_points[0]
    top_regions = [e["region_id"] for e in region_evidence[:5]]
    accepted_ok = (
        status == "ok"
        and end_reason == "ok"
        and signoff_action == "accept_step"
    )
    if accepted_ok:
        primary_cp = "none"
        rec_action = "accept_step"
    else:
        primary_cp = top_cp["choke_point"] if top_cp["triggered"] else "none"
        rec_action = top_cp["recommended_action"] if top_cp["triggered"] else (
            "accept_step" if rc == 0 else "inspect_report"
        )

    lines = [
        f"triage: status={status} end_reason={end_reason} exit={rc} primary_choke={primary_cp} action={rec_action}"
    ]
    if sew_triggered:
        lines.append(
            f"triage: free_edges={final_free_edges} (delta={free_edge_delta:+d}) "
            f"split_failed={len(reg_meta['split_failed_regions'])} "
            f"no_kept_piece={len(reg_meta['regions_without_piece'])} "
            f"tangent_contacts={tangent_contacts}"
        )
    if top_regions:
        brief = ", ".join(
            f"R{e['region_id']}({e['kind'] or '?'}:{e['diagnosis']})"
            for e in region_evidence[:4]
        )
        lines.append(f"triage: top_regions={brief}")
    if intake_triggered:
        lines.append(f"triage: hygiene={hygiene_status} ({', '.join(hygiene_findings[:3])})")
    if grid_captures:
        lines.append(f"triage: grid_captures={', '.join(grid_captures[:2])}")

    triage_summary = {
        "status": status,
        "end_reason": end_reason,
        "exit_code": rc,
        "primary_choke_point": primary_cp,
        "top_regions": top_regions,
        "worst_free_edges": worst_free_edges,
        "free_edge_delta": free_edge_delta,
        "split_failed": len(reg_meta["split_failed_regions"]),
        "no_kept_piece": len(reg_meta["regions_without_piece"]),
        "grid_captures": grid_captures,
        "recommended_action": rec_action,
        "lines": lines[:4],
    }

    hybrid_section = _build_hybrid_export_section(rep, build, attempts, bspline_routing)
    hybrid_art = hybrid_section.get("artifacts") or {}
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "version": rep.get("version"),
        "input": rep.get("input"),
        "status": status,
        "end_reason": end_reason,
        "exit_code": rc,
        "seconds": rep.get("seconds"),
        "artifacts": {
            "report": str(report_path) if report_path else None,
            "step": str(step_path) if step_path else rep.get("output"),
            "preview": str(preview_path) if preview_path else None,
            "deviation_ply": str(deviation_ply_path) if deviation_ply_path else None,
            "grid_captures": grid_captures,
            "hybrid_solids_step": hybrid_art.get("hybrid_solids_step"),
            "quarantined_shells_step": hybrid_art.get("quarantined_shells_step"),
        },
        "triage_summary": triage_summary,
        "ranked_choke_points": ranked_choke_points,
        "choke_points": {
            "intake_gate": intake_gate,
            "route_feature_check": route_feature_check,
            "sew_build_fault": sew_build_fault,
            "sign_off_deviation": sign_off_deviation,
        },
        "region_evidence": region_evidence,
        "hybrid_export": hybrid_section,
    }


def _build_hybrid_export_section(
    rep: dict[str, Any],
    build: dict[str, Any],
    attempts: list[dict[str, Any]],
    bspline_routing: list[dict[str, Any]],
) -> dict[str, Any]:
    """Normalize hybrid_export quarantine accounting for manifest.json (2.1.0 PR 1)."""
    ntc = build.get("near_threshold_candidates")
    if ntc is None:
        for a in attempts:
            if isinstance(a.get("near_threshold_candidates"), list):
                ntc = a["near_threshold_candidates"]
                break
    ntc_list = list(ntc or [])

    raw = rep.get("hybrid_export")
    if isinstance(raw, dict):
        artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), dict) else {}
        exported_solids = list(raw.get("exported_solids") or [])
        quarantined_shells = list(raw.get("quarantined_shells") or [])
        quarantined_regions = list(raw.get("quarantined_regions") or [])
        exported_faces = _as_int(raw.get("exported_faces"))
        quarantined_faces = _as_int(raw.get("quarantined_faces"))
        input_faces = _as_int(raw.get("input_faces"), exported_faces + quarantined_faces)
        silent_drops = _as_int(raw.get("silent_drops"), input_faces - (exported_faces + quarantined_faces))
        return {
            "status": str(raw.get("status") or "empty"),
            "exported_solids_count": _as_int(raw.get("exported_solids_count"), len(exported_solids)),
            "quarantined_shells_count": _as_int(raw.get("quarantined_shells_count"), len(quarantined_shells)),
            "input_faces": input_faces,
            "exported_faces": exported_faces,
            "quarantined_faces": quarantined_faces,
            "silent_drops": silent_drops,
            "exported_solids": exported_solids,
            "quarantined_shells": quarantined_shells,
            "quarantined_regions": quarantined_regions,
            "near_threshold_candidates": list(raw.get("near_threshold_candidates") or ntc_list),
            "artifacts": {
                "hybrid_solids_step": artifacts.get("hybrid_solids_step"),
                "quarantined_shells_step": artifacts.get("quarantined_shells_step"),
            },
        }

    # Build a metadata-only quarantine record when hybrid_export was not invoked on an OCC shape
    quarantined_regions: list[dict[str, Any]] = []
    for e in bspline_routing:
        if isinstance(e, dict) and e.get("guarded"):
            quarantined_regions.append({
                "region": int(e["region"]),
                "kind": e.get("kind") or "bspline",
                "reason": "guarded_bspline_saddle",
                "area": e.get("area"),
                "area_frac": e.get("area_frac"),
                "neighbour_blends": _as_int(e.get("neighbour_blends")),
                "tangent_contacts": _as_int(e.get("tangent_contacts")),
            })
    for c in ntc_list:
        if isinstance(c, dict) and c.get("eligible"):
            quarantined_regions.append({
                "region": int(c["region"]),
                "kind": c.get("kind"),
                "reason": "near_threshold_fillet_drop",
                "gate_mode": c.get("gate_mode") or "diagnostic_hybrid_only",
                "best_area_frac": c.get("best_area_frac"),
                "sliver_count": _as_int(c.get("sliver_count")),
            })
    quarantined_regions.sort(key=lambda r: (int(r["region"]), str(r["reason"])))
    return {
        "status": "quarantined_only" if quarantined_regions else "not_run",
        "exported_solids_count": 0,
        "quarantined_shells_count": 0,
        "input_faces": 0,
        "exported_faces": 0,
        "quarantined_faces": 0,
        "silent_drops": 0,
        "exported_solids": [],
        "quarantined_shells": [],
        "quarantined_regions": quarantined_regions,
        "near_threshold_candidates": ntc_list,
        "artifacts": {
            "hybrid_solids_step": None,
            "quarantined_shells_step": None,
        },
    }


def write_manifest(
    rep: dict[str, Any],
    report_path: str | Path | None = None,
    *,
    step_path: str | Path | None = None,
    preview_path: str | Path | None = None,
    deviation_ply_path: str | Path | None = None,
    json_default=None,
) -> tuple[dict[str, Any], Path | None]:
    """Build manifest, stamp rep["triage_summary"], and write sibling manifest JSON."""
    manifest = build_manifest(
        rep,
        report_path=report_path,
        step_path=step_path,
        preview_path=preview_path,
        deviation_ply_path=deviation_ply_path,
    )
    rep["triage_summary"] = manifest["triage_summary"]
    # Stage 3A PR 2: additive failure-stage taxonomy (diagnostic only; 2.0.9-choke-v1 schema unchanged).
    try:
        from .failure_taxonomy import classify_failure_taxonomy
        taxonomy = classify_failure_taxonomy(rep)
    except Exception as _tx:  # noqa: BLE001
        taxonomy = {"schema_version": "3a-taxonomy-v1", "error": f"{type(_tx).__name__}: {_tx}"}
    manifest["stage3a_taxonomy"] = taxonomy
    rep["stage3a_taxonomy"] = taxonomy
    mpath = manifest_path_for(report_path)
    if mpath is not None:
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")
        rep["manifest_path"] = str(mpath)
    return manifest, mpath
