"""Stage 3B: bounded, monotonic localized deviation-driven face re-fit loop.

Built on Stage 3A's read-back-gated `extract_step_features` manifest.  Only faces
whose raw-scan deviation breaches the RMS or p95 threshold are candidates; faces
tagged with a skipped provenance (default "fallback") are quarantined.  Each
candidate gets at most 1-2 re-fit passes, and a pass is kept only when the
geometry is valid and the raw-scan RMS improves by at least
`min_improvement_mm`; otherwise that pass is rolled back and the face stops
early.  No post-fit smoothing is applied, and untouched faces are never rebuilt.
"""
from __future__ import annotations

import math

from .step_feature_extract import classify_provenance, extract_step_features

ALLOWED_MAX_PASSES = (1, 2)


def _num(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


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
        if isinstance(value, np.ndarray):
            return _json_safe(value.tolist())
    except Exception:  # noqa: BLE001
        pass
    return str(value)


def _lookup(mapping, idx):
    if mapping is None:
        return None
    if isinstance(mapping, dict):
        if idx in mapping:
            return mapping[idx]
        if str(idx) in mapping:
            return mapping[str(idx)]
        try:
            return mapping.get(int(idx))
        except (TypeError, ValueError):
            return None
    try:
        return mapping[idx]
    except (IndexError, TypeError, KeyError):
        return None


def _check_max_passes(max_passes):
    if isinstance(max_passes, bool) or max_passes not in ALLOWED_MAX_PASSES:
        raise ValueError(f"max_passes must be one of {ALLOWED_MAX_PASSES}, got {max_passes!r}")
    return int(max_passes)


def rank_refit_candidates(manifest, face_deviations, rms_threshold_mm=0.030,
                          p95_threshold_mm=0.050, max_candidates=8,
                          skip_provenance=("fallback",), scan_noise_rms_mm=None):
    """Select and rank faces breaching the RMS or p95 deviation threshold."""
    if scan_noise_rms_mm is not None:
        noise = _num(scan_noise_rms_mm)
        limit = float(rms_threshold_mm) / 3.0
        if noise is not None and noise > limit:
            return {
                "noise_limited": True,
                "status": "not_done",
                "reason": (f"noise_floor: scan_noise_rms_mm {noise:.6g} > "
                           f"rms_threshold_mm/3 {limit:.6g}"),
                "candidates": [],
                "skipped": [],
            }

    skip = set(skip_provenance or ())
    candidates, skipped = [], []
    for feat in (manifest or {}).get("features", []) or []:
        idx = feat.get("face_index")
        dev = _lookup(face_deviations, idx)
        if not isinstance(dev, dict):
            continue
        rms = _num(dev.get("rms_mm"))
        p95 = _num(dev.get("p95_mm"))
        rms_bad = rms is not None and rms > float(rms_threshold_mm)
        p95_bad = p95 is not None and p95 > float(p95_threshold_mm)
        if not (rms_bad or p95_bad):
            continue
        prov = feat.get("provenance")
        if prov in skip:
            skipped.append({
                "face_index": idx,
                "type": feat.get("type"),
                "provenance": prov,
                "rms_mm": rms,
                "p95_mm": p95,
                "reason": f"provenance_skipped:{prov}",
            })
            continue
        candidates.append({
            "face_index": idx,
            "type": feat.get("type"),
            "provenance": prov,
            "area_mm2": _num(feat.get("area_mm2")),
            "rms_mm": rms,
            "p95_mm": p95,
            "support_frac": feat.get("support_frac"),
        })

    def key(c):
        return (
            -(c["rms_mm"] if c["rms_mm"] is not None else -math.inf),
            -(c["p95_mm"] if c["p95_mm"] is not None else -math.inf),
            -(c["area_mm2"] if c["area_mm2"] is not None else -math.inf),
            c["face_index"] if c["face_index"] is not None else math.inf,
        )

    candidates.sort(key=key)
    deferred = []
    if max_candidates is not None:
        n = max(0, int(max_candidates))
        deferred = candidates[n:]
        candidates = candidates[:n]
    return {
        "noise_limited": False,
        "status": "ok",
        "reason": None,
        "candidates": candidates,
        "skipped": skipped,
        "deferred": deferred,
    }


def refit_face_localized(face_record, scan_points, refit_fn, current_rms_mm,
                         max_passes=2, min_improvement_mm=0.002):
    """Bounded 1-2 pass localized re-fit of one face with a no-regression guard."""
    max_passes = _check_max_passes(max_passes)
    face_record = face_record or {}
    initial = float(current_rms_mm)
    best_rms = initial
    best_params = face_record.get("params")
    provenance = face_record.get("provenance")
    min_imp = float(min_improvement_mm)
    passes = []
    accepted_any = False
    reason = None

    for pass_idx in range(1, max_passes + 1):
        try:
            res = refit_fn(face_record, scan_points, pass_idx, best_rms)
        except Exception as exc:  # noqa: BLE001
            res = {"valid": False, "note": f"refit_fn_error: {type(exc).__name__}: {exc}"}
        if not isinstance(res, dict):
            res = {"valid": False, "note": "refit_fn returned non-dict"}
        valid = bool(res.get("valid", False))
        new_rms = _num(res.get("rms_mm"))
        finite_ok = new_rms is not None and new_rms >= 0.0
        improved = finite_ok and (best_rms - new_rms) >= min_imp
        entry = {
            "pass": pass_idx,
            "rms_before_mm": best_rms,
            "rms_mm": new_rms,
            "valid": valid,
            "accepted": False,
            "reason": None,
        }
        if res.get("note") is not None:
            entry["note"] = str(res.get("note"))
        if valid and improved:
            entry["accepted"] = True
            entry["improvement_mm"] = best_rms - new_rms
            best_rms = new_rms
            if res.get("params") is not None:
                best_params = res.get("params")
            meta = res.get("provenance_meta") or {"support_frac": face_record.get("support_frac")}
            provenance = classify_provenance(meta)
            accepted_any = True
            passes.append(entry)
            continue
        entry["reason"] = "invalid_geometry" if (not valid or not finite_ok) else "no_improvement_or_regression"
        reason = entry["reason"]
        passes.append(entry)
        break  # roll back this pass and stop early

    return _json_safe({
        "face_index": face_record.get("face_index"),
        "accepted": accepted_any,
        "rolled_back": not accepted_any,
        "initial_rms_mm": initial,
        "final_rms_mm": best_rms,
        "improvement_mm": initial - best_rms,
        "passes_run": len(passes),
        "passes": passes,
        "provenance": provenance,
        "params": best_params,
        "reason": None if accepted_any and reason is None else reason,
    })


def run_localized_refit_loop(step_path, scan_points_by_face, face_deviations, refit_fn,
                             rms_threshold_mm=0.030, p95_threshold_mm=0.050,
                             max_candidates=8, max_passes=2, min_improvement_mm=0.002,
                             skip_provenance=("fallback",), scan_noise_rms_mm=None,
                             provenance_by_face=None, expected_volume=None):
    """Read-back-gated extraction followed by targeted per-face localized re-fit."""
    max_passes = _check_max_passes(max_passes)
    manifest = extract_step_features(
        step_path, provenance_by_face=provenance_by_face,
        require_valid_solid=True, expected_volume=expected_volume,
    )
    base = {
        "accepted_faces": [], "rolled_back_faces": [], "skipped_faces": [],
        "untouched_faces": [], "results": [],
    }
    if not manifest.get("ok", False):
        return _json_safe({
            "ok": False, "status": "fail", "reason": "step_readback_failed",
            "readback": manifest.get("readback"), "noise_limited": False,
            **base, "n_features": 0,
        })

    features = manifest.get("features", []) or []
    all_idx = [f.get("face_index") for f in features]
    ranked = rank_refit_candidates(
        manifest, face_deviations, rms_threshold_mm=rms_threshold_mm,
        p95_threshold_mm=p95_threshold_mm, max_candidates=max_candidates,
        skip_provenance=skip_provenance, scan_noise_rms_mm=scan_noise_rms_mm,
    )
    if ranked.get("noise_limited"):
        return _json_safe({
            "ok": False, "status": "not_done", "reason": ranked.get("reason"),
            "readback": manifest.get("readback"), "noise_limited": True,
            **base, "untouched_faces": all_idx, "n_features": len(features),
        })

    by_idx = {f.get("face_index"): f for f in features}
    accepted, rolled_back, skipped, results = [], [], [], []
    handled = set()
    for s in ranked.get("skipped", []):
        skipped.append(s)
        handled.add(s.get("face_index"))

    # Faces over the deviation threshold but beyond max_candidates are not rebuilt
    # and are reported as skipped rather than untouched.
    for d in ranked.get("deferred", []):
        skipped.append({"face_index": d.get("face_index"), "type": d.get("type"),
                        "provenance": d.get("provenance"),
                        "reason": "max_candidates_exceeded"})
        handled.add(d.get("face_index"))

    for cand in ranked.get("candidates", []):
        idx = cand.get("face_index")
        handled.add(idx)
        pts = _lookup(scan_points_by_face, idx)
        if pts is None or (hasattr(pts, "__len__") and len(pts) == 0):
            skipped.append({"face_index": idx, "type": cand.get("type"),
                            "provenance": cand.get("provenance"),
                            "reason": "no_scan_points"})
            continue
        face_record = dict(by_idx.get(idx) or {})
        current = cand.get("rms_mm")
        if current is None:
            current = cand.get("p95_mm")
        res = refit_face_localized(
            face_record, pts, refit_fn, current,
            max_passes=max_passes, min_improvement_mm=min_improvement_mm,
        )
        res["candidate"] = cand
        results.append(res)
        if res["accepted"]:
            accepted.append(idx)
        else:
            rolled_back.append(idx)

    untouched = [i for i in all_idx if i not in handled]
    return _json_safe({
        "ok": True,
        "status": "ok",
        "reason": None,
        "readback": manifest.get("readback"),
        "noise_limited": False,
        "accepted_faces": accepted,
        "rolled_back_faces": rolled_back,
        "skipped_faces": skipped,
        "untouched_faces": untouched,
        "n_features": len(features),
        "results": results,
        "candidates": ranked.get("candidates", []),
    })
