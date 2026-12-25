"""Stage 3A PR 2: failure-stage taxonomy and clean CAD-to-STL fixture manifest validation.

Additive and diagnostic only: nothing here changes routing, gates, acceptance limits or
exit codes.  ``classify_failure_taxonomy`` reads an existing report dict and returns a
deterministic, JSON-serializable record that ``manifest.write_manifest`` stamps under
``report["stage3a_taxonomy"]`` and ``manifest["stage3a_taxonomy"]``.

failure_stage separates *where* a rebuild broke:
    none | segmentation | primitive_fit | sketch_loop_closure | boolean_cut | fillet_stitch
failure_class separates *what kind* of failure it was:
    none             status ok / exit 0
    topology_failure no valid closed solid, build or stitch failed (exit 4 / crash)
    fidelity_drift   valid closed solid built, rejected by the accuracy / gear gate (exit 3)
    both             topology failure and a deviation-gate rejection recorded together
"""
from __future__ import annotations

import json
from typing import Any

TAXONOMY_SCHEMA_VERSION = "3a-taxonomy-v1"
FIXTURE_SCHEMA_VERSION = "3a-fixture-v1"

FAILURE_STAGES = ("none", "segmentation", "primitive_fit", "sketch_loop_closure", "boolean_cut", "fillet_stitch")
FAILURE_CLASSES = ("none", "topology_failure", "fidelity_drift", "both")
FIXTURE_LANES = ("clean_cad_stl", "noisy_raw_scan", "unknown")
FIXTURE_FAMILIES = ("light_bracket", "l_bracket", "gusseted_plate", "clevis_lug")
FIXTURE_MANIFEST_LANES = ("cad_stl_clean", "cad_stl_tessellation_stress", "raw_scan")

_TOPOLOGY_REASONS = {"builder_failed", "approx_hull", "stage_limit", "fillet_incomplete", "crashed"}
_GATE_REASONS = {"rejected_by_gate", "gate_rejected"}


def _d(x: Any) -> dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _l(x: Any) -> list[Any]:
    return list(x) if isinstance(x, (list, tuple)) else []


def _int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _exit_code(rep: dict[str, Any]) -> int:
    from .exitcodes import exit_code
    try:
        return int(exit_code(rep))
    except Exception:  # noqa: BLE001
        return 5


def _walk_strings(obj: Any, out: list[str], depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(obj, str):
        out.append(obj.lower())
    elif isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            out.append(str(k).lower())
            _walk_strings(obj[k], out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _walk_strings(v, out, depth + 1)


def _build_records(rep: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stages = _d(rep.get("stages"))
    build = _d(stages.get("build"))
    attempts = [a for a in _l(build.get("attempts")) if isinstance(a, dict)]
    return build, attempts


def _collect_region_signals(build: dict[str, Any], attempts: list[dict[str, Any]]) -> dict[str, Any]:
    no_piece: set[int] = set()
    split_failed: set[int] = set()
    below_keep = False
    free_edges = _int(build.get("free_edges"))
    tangent = _int(build.get("tangent_contacts"))
    guarded_bspline = False
    early_exit: list[str] = []
    maker_volume_skipped = str(build.get("maker_volume_skipped") or "")
    for rec in [build] + attempts:
        for rid in _l(rec.get("regions_without_piece")):
            no_piece.add(_int(rid, -1))
        for rid in _l(rec.get("split_failed_regions")) + _l(rec.get("split_failures")):
            split_failed.add(_int(rid, -1))
        free_edges = max(free_edges, _int(rec.get("free_edges")))
        tangent = max(tangent, _int(rec.get("tangent_contacts")))
        if rec.get("early_exit_reason"):
            early_exit.append(str(rec["early_exit_reason"]))
        if rec.get("maker_volume_skipped"):
            maker_volume_skipped = str(rec["maker_volume_skipped"])
        for e in _l(rec.get("bspline_routing")):
            if isinstance(e, dict) and e.get("guarded"):
                guarded_bspline = True
        npd = rec.get("no_piece_diag")
        if isinstance(npd, dict):
            for rid, diag in npd.items():
                if not isinstance(diag, dict):
                    continue
                drops = [str(x) for x in _l(diag.get("drop_reasons"))]
                for p in _l(diag.get("pieces")):
                    if isinstance(p, dict) and p.get("drop_reason"):
                        drops.append(str(p["drop_reason"]))
                if "below_keep_fraction" in drops:
                    below_keep = True
                    no_piece.add(_int(rid, -1))
        for td in _l(rec.get("region_trim_diag")):
            if isinstance(td, dict) and "no_kept_piece" in [str(i) for i in _l(td.get("issues"))]:
                no_piece.add(_int(td.get("region"), -1))
    no_piece.discard(-1)
    split_failed.discard(-1)
    return {
        "regions_without_piece": sorted(no_piece),
        "split_failed_regions": sorted(split_failed),
        "below_keep_fraction": below_keep,
        "free_edges": free_edges,
        "tangent_contacts": tangent,
        "guarded_bspline": guarded_bspline,
        "early_exit_reasons": early_exit,
        "maker_volume_skipped": maker_volume_skipped,
    }


def infer_fixture_lane(rep: dict[str, Any]) -> str:
    """Infer the fixture lane from recorded fields only (no new CLI flags)."""
    explicit = rep.get("fixture_lane")
    if explicit in FIXTURE_LANES:
        return str(explicit)
    if explicit in FIXTURE_MANIFEST_LANES:
        return "noisy_raw_scan" if explicit == "raw_scan" else "clean_cad_stl"
    src = rep.get("mesh_source")
    if isinstance(src, dict):
        src = src.get("source")
    src = str(src or "").lower()
    ic = rep.get("input_class")
    cls = str(_d(ic).get("class") or (ic if isinstance(ic, str) else "")).lower()
    if src == "cad_export" or cls in ("cad_tessellation", "lowres_tessellation", "cad_export", "clean_cad"):
        return "clean_cad_stl"
    if src == "scan" or cls in ("scan", "decimated"):
        return "noisy_raw_scan"
    hyg = _d(_d(rep.get("stages")).get("hygiene"))
    if hyg.get("hygiene_status") in ("warn", "quarantine_recommended"):
        return "noisy_raw_scan"
    return "unknown"


def quarantine_accounting(rep: dict[str, Any]) -> dict[str, Any]:
    """Hybrid-export face accounting: input_faces == exported_faces + quarantined_faces, silent_drops == 0."""
    hx = rep.get("hybrid_export")
    if not isinstance(hx, dict) or not any(k in hx for k in ("input_faces", "exported_faces", "quarantined_faces")):
        return {
            "hybrid_export_recorded": False,
            "input_faces": 0,
            "exported_faces": 0,
            "quarantined_faces": 0,
            "silent_drops": 0,
            "balanced": True,
            "silent_drops_zero": True,
            "invariant_ok": True,
        }
    exported = _int(hx.get("exported_faces"))
    quarantined = _int(hx.get("quarantined_faces"))
    inputs = _int(hx.get("input_faces"), exported + quarantined)
    silent = _int(hx.get("silent_drops"), inputs - (exported + quarantined))
    balanced = inputs == exported + quarantined
    return {
        "hybrid_export_recorded": True,
        "input_faces": inputs,
        "exported_faces": exported,
        "quarantined_faces": quarantined,
        "silent_drops": silent,
        "balanced": balanced,
        "silent_drops_zero": silent == 0,
        "invariant_ok": bool(balanced and silent == 0),
    }


def _gear_gate_failed(rep: dict[str, Any]) -> bool:
    try:
        from .gear_gate import summarize_gear_gate_from_report
        gg = summarize_gear_gate_from_report(rep)
    except Exception:  # noqa: BLE001
        return False
    return bool(gg is not None and not gg.get("passed", False))


def classify_failure_taxonomy(rep: dict[str, Any]) -> dict[str, Any]:
    """Classify a report into failure stage / class / fixture lane (deterministic)."""
    rep = _d(rep)
    stages = _d(rep.get("stages"))
    build, attempts = _build_records(rep)
    status = str(rep.get("status") or "").lower()
    end_reason = str(rep.get("end_reason") or "").lower()
    rc = _exit_code(rep)
    sig = _collect_region_signals(build, attempts)

    strings: list[str] = []
    _walk_strings(rep.get("failure"), strings)
    _walk_strings(rep.get("failure_detail"), strings)
    _walk_strings(build.get("failure_detail"), strings)
    _walk_strings(rep.get("error"), strings)
    for a in attempts:
        _walk_strings(a.get("failure_detail"), strings)
        _walk_strings(a.get("error"), strings)
    blob = " | ".join(strings)
    fd_stage = str(_d(rep.get("failure_detail")).get("stage") or "").lower()

    evidence: list[str] = []
    if end_reason:
        evidence.append(f"end_reason={end_reason}")
    evidence.append(f"exit_code={rc}")

    acceptance = _d(_d(rep.get("deviation")).get("acceptance"))
    gear_failed = _gear_gate_failed(rep)
    gate_rejected = bool(end_reason in _GATE_REASONS or rc == 3 or acceptance.get("passed") is False or gear_failed)

    ok = (
        (status in ("ok", "ok_no_output") or end_reason == "ok" or rc == 0)
        and not gate_rejected
        and end_reason not in _TOPOLOGY_REASONS
        and status not in ("failed", "incomplete", "crashed", "ok_approx")
    )

    build_ok = build.get("ok")
    if ok:
        failure_class = "none"
    elif gate_rejected and build_ok is not False and end_reason not in _TOPOLOGY_REASONS and rc != 4:
        failure_class = "fidelity_drift"
    elif gate_rejected:
        failure_class = "both"
    else:
        failure_class = "topology_failure"

    stage_hits: dict[str, list[str]] = {s: [] for s in FAILURE_STAGES}

    seg = _d(stages.get("segmentation")) or _d(stages.get("segment"))
    if seg:
        n_regions = seg.get("n_regions", seg.get("regions"))
        if seg.get("ok") is False or seg.get("failed") or (isinstance(n_regions, (int, float)) and not isinstance(n_regions, bool) and n_regions == 0):
            stage_hits["segmentation"].append("segmentation_failed_or_empty")
    unassigned = None
    for src in (seg, _d(stages.get("fit")), build):
        for k in ("unassigned_frac", "unassigned_area_frac", "unassigned_face_frac"):
            if isinstance(src.get(k), (int, float)):
                unassigned = float(src[k])
    if unassigned is not None and unassigned > 0.5:
        stage_hits["segmentation"].append(f"excessive_unassigned_faces={unassigned:.3f}")
    if "segmentation" in blob and ("fail" in blob or "empty" in blob or "collapsed" in blob):
        stage_hits["segmentation"].append("segmentation_failure_text")
    if fd_stage in ("segmentation", "segment"):
        stage_hits["segmentation"].append("failure_detail.stage=segmentation")

    if "bsplineprofileerror" in blob:
        stage_hits["primitive_fit"].append("BSplineProfileError")
    if "hub_revolve" in blob or fd_stage == "hub_revolve":
        stage_hits["primitive_fit"].append("hub_revolve")
    if fd_stage in ("primitive_fit", "fit", "profile_fit", "blade_fit", "impeller_profile"):
        stage_hits["primitive_fit"].append(f"failure_detail.stage={fd_stage}")
    cp = _d(build.get("cell_precheck"))
    if cp.get("skipped") and "bspline" in str(cp.get("reason") or "").lower():
        stage_hits["primitive_fit"].append("cell_precheck_guarded_bspline_skip")
    if sig["guarded_bspline"]:
        stage_hits["primitive_fit"].append("guarded_bspline_saddle")
    if _l(rep.get("unmodelled_regions")) or _l(build.get("unmodelled_regions")):
        stage_hits["primitive_fit"].append("unmodelled_regions")

    if "not closed" in blob or "open wire" in blob or "loop closure" in blob:
        stage_hits["sketch_loop_closure"].append("profile_wire_not_closed")
    if fd_stage in ("extrude_profile", "revolve_profile", "sketch_loop_closure") and "fail" in blob:
        stage_hits["sketch_loop_closure"].append(f"failure_detail.stage={fd_stage}")

    if "bladetrimtimeout" in blob or ("blade trim" in blob and "timeout" in blob):
        stage_hits["boolean_cut"].append("BladeTrimTimeout")
    if "brepalgoapi" in blob or ("boolean" in blob and ("fail" in blob or "error" in blob)):
        stage_hits["boolean_cut"].append("boolean_failure")
    if sig["maker_volume_skipped"]:
        stage_hits["boolean_cut"].append("maker_volume_skipped")
    if "maker_volume" in blob and ("fail" in blob or "skip" in blob or "budget" in blob):
        stage_hits["boolean_cut"].append("maker_volume")
    if sig["split_failed_regions"]:
        stage_hits["boolean_cut"].append("split_failed_regions=" + ",".join(map(str, sig["split_failed_regions"])))
    if fd_stage in ("boolean_cut", "boolean", "cell_decomposition", "maker_volume", "blade_trim"):
        stage_hits["boolean_cut"].append(f"failure_detail.stage={fd_stage}")
    cd = _d(stages.get("cell_decomposition"))
    if cd and (cd.get("ok") is False or cd.get("failed")):
        stage_hits["boolean_cut"].append("cell_decomposition_failed")

    if sig["regions_without_piece"]:
        stage_hits["fillet_stitch"].append("regions_without_piece=" + ",".join(map(str, sig["regions_without_piece"])))
    if sig["below_keep_fraction"]:
        stage_hits["fillet_stitch"].append("below_keep_fraction")
    if sig["free_edges"] > 0 and (sig["tangent_contacts"] > 0 or sig["regions_without_piece"]):
        stage_hits["fillet_stitch"].append(f"free_edges={sig['free_edges']}")
        if sig["tangent_contacts"] > 0:
            stage_hits["fillet_stitch"].append(f"tangent_contacts={sig['tangent_contacts']}")
    if any("free_edges did not improve" in r for r in sig["early_exit_reasons"]):
        stage_hits["fillet_stitch"].append("free_edge_regression_early_exit")
    if end_reason == "fillet_incomplete" or ("fillet" in blob and ("fail" in blob or "incomplete" in blob)):
        stage_hits["fillet_stitch"].append("fillet_failure")
    if fd_stage in ("fillet_stitch", "fillet", "sewing", "sew", "local_trim"):
        stage_hits["fillet_stitch"].append(f"failure_detail.stage={fd_stage}")
    if "sew" in blob and ("open" in blob or "unsewn" in blob or "fail" in blob):
        stage_hits["fillet_stitch"].append("open_or_unsewn_shell")

    if failure_class == "none":
        failure_stage = "none"
    elif failure_class == "fidelity_drift":
        # A closed solid exists; the miss is surface/primitive fidelity against the raw mesh.
        failure_stage = "primitive_fit"
        evidence.append("deviation_gate_rejected_closed_solid")
        if gear_failed:
            evidence.append("gear_gate_failed")
    else:
        failure_stage = "primitive_fit"
        explicit = None
        if "not closed" in blob:
            explicit = "sketch_loop_closure"
        elif "bsplineprofileerror" in blob or "hub_revolve" in blob:
            explicit = "primitive_fit"
        elif "bladetrimtimeout" in blob:
            explicit = "boolean_cut"
        chosen = False
        if explicit:
            failure_stage = explicit
            chosen = True
        else:
            for s in ("fillet_stitch", "boolean_cut", "sketch_loop_closure", "primitive_fit", "segmentation"):
                if stage_hits[s]:
                    failure_stage = s
                    chosen = True
                    break
        if not chosen:
            evidence.append("no_stage_signal_default=primitive_fit")
        for s in ("segmentation", "primitive_fit", "sketch_loop_closure", "boolean_cut", "fillet_stitch"):
            for e in stage_hits[s]:
                evidence.append(f"{s}:{e}")
        if failure_class == "both":
            evidence.append("deviation_gate_rejected")

    hyg = _d(stages.get("hygiene")).get("hygiene_status")
    if hyg:
        evidence.append(f"hygiene_status={hyg}")

    seen: set[str] = set()
    ev = [e for e in evidence if not (e in seen or seen.add(e))]
    out = {
        "schema_version": TAXONOMY_SCHEMA_VERSION,
        "failure_stage": failure_stage,
        "failure_class": failure_class,
        "fixture_lane": infer_fixture_lane(rep),
        "status": rep.get("status"),
        "end_reason": rep.get("end_reason"),
        "exit_code": rc,
        "evidence": ev,
        "quarantine_accounting": quarantine_accounting(rep),
    }
    json.dumps(out)
    return out


def validate_fixture_manifest(doc: Any) -> dict[str, Any]:
    """Validate a Stage 3A fixture manifest (schema_version 3a-fixture-v1)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return {"ok": False, "errors": ["manifest is not an object"], "families": [], "lanes": []}
    if doc.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        errors.append(f"schema_version must be {FIXTURE_SCHEMA_VERSION}")
    fixtures = doc.get("fixtures")
    if not isinstance(fixtures, list) or not fixtures:
        errors.append("fixtures must be a non-empty list")
        fixtures = []
    families: set[str] = set()
    lanes: set[str] = set()
    ids: set[str] = set()
    for i, f in enumerate(fixtures):
        if not isinstance(f, dict):
            errors.append(f"fixtures[{i}] is not an object")
            continue
        fid = f.get("id")
        if not isinstance(fid, str) or not fid:
            errors.append(f"fixtures[{i}] missing id")
        elif fid in ids:
            errors.append(f"duplicate fixture id {fid}")
        else:
            ids.add(fid)
        fam = f.get("family")
        if fam not in FIXTURE_FAMILIES:
            errors.append(f"fixtures[{i}] family {fam!r} not in {list(FIXTURE_FAMILIES)}")
        else:
            families.add(fam)
        lane = f.get("lane")
        if lane not in FIXTURE_MANIFEST_LANES:
            errors.append(f"fixtures[{i}] lane {lane!r} not in {list(FIXTURE_MANIFEST_LANES)}")
        else:
            lanes.add(lane)
    declared_f = doc.get("families")
    if declared_f is not None and sorted(declared_f) != sorted(FIXTURE_FAMILIES):
        errors.append("families must list exactly " + ", ".join(FIXTURE_FAMILIES))
    declared_l = doc.get("lanes")
    if declared_l is not None and sorted(declared_l) != sorted(FIXTURE_MANIFEST_LANES):
        errors.append("lanes must list exactly " + ", ".join(FIXTURE_MANIFEST_LANES))
    return {"ok": not errors, "errors": errors, "families": sorted(families), "lanes": sorted(lanes)}
