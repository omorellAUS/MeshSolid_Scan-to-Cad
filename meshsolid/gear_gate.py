"""Stage 2 (2.1.0): Separate gear/pinion tooth-flank & root-fillet acceptance gate
and explicit handoff_parametric signalling.

Calibrated from PINION_A (machined class: rms <= 0.020 mm, p95 <= 0.040 mm;
PINION_A measured overall rms = 0.7444 mm, p95 = 0.1412 mm).

Tooth-flank limits match the accuracy class constants in meshsolid.accuracy
and never weaken the machined class. Root-fillet / non-flank limits are tracked
separately so flank pass + fillet fail (or vice versa) cannot silently pass.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .accuracy import normalize_accuracy

GEAR_GATE_SCHEMA_VERSION = "2.1.0-gear-gate-v1"

# Calibrated from PINION_A (machined class 0.020 / 0.040 mm; PINION_A measured
# rms=0.7444 mm, p95=0.1412 mm). Tooth-flank limits equal GATE_TABLE; root-fillet
# limits are tracked independently.
GEAR_GATE_TABLE: dict[str, dict[str, float]] = {
    "machined": {
        "flank_rms_max_mm": 0.020,
        "flank_p95_max_mm": 0.040,
        "fillet_rms_max_mm": 0.035,
        "fillet_p95_max_mm": 0.070,
    },
    "printed": {
        "flank_rms_max_mm": 0.050,
        "flank_p95_max_mm": 0.100,
        "fillet_rms_max_mm": 0.085,
        "fillet_p95_max_mm": 0.170,
    },
    "organic": {
        "flank_rms_max_mm": 0.100,
        "flank_p95_max_mm": 0.200,
        "fillet_rms_max_mm": 0.150,
        "fillet_p95_max_mm": 0.300,
    },
    "rough_scan": {
        "flank_rms_max_mm": 0.250,
        "flank_p95_max_mm": 0.500,
        "fillet_rms_max_mm": 0.350,
        "fillet_p95_max_mm": 0.700,
    },
}


@dataclass(frozen=True)
class GearGateSpec:
    """Separate tooth-flank and root-fillet deviation limits (mm)."""

    accuracy_class: str
    flank_rms_max_mm: float
    flank_p95_max_mm: float
    fillet_rms_max_mm: float
    fillet_p95_max_mm: float
    overall_rms_max_mm: float | None = None
    overall_p95_max_mm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def gear_gate_spec(accuracy: str | None = "machined") -> GearGateSpec:
    """Return the calibrated GearGateSpec for an accuracy class."""
    cls = normalize_accuracy(accuracy)
    row = GEAR_GATE_TABLE[cls]
    return GearGateSpec(
        accuracy_class=cls,
        flank_rms_max_mm=float(row["flank_rms_max_mm"]),
        flank_p95_max_mm=float(row["flank_p95_max_mm"]),
        fillet_rms_max_mm=float(row["fillet_rms_max_mm"]),
        fillet_p95_max_mm=float(row["fillet_p95_max_mm"]),
    )


def _float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _int_or_none(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _zone_stats(src: Any) -> dict[str, Any]:
    """Compute or normalize {n, rms, p95, max} from a 1D array or stats dict."""
    if src is None:
        return {"n": 0, "rms": None, "p95": None, "max": None}
    if isinstance(src, dict):
        n = _int_or_none(src.get("n"))
        rms = _float_or_none(src.get("rms"))
        p95 = _float_or_none(src.get("p95"))
        mx = _float_or_none(src.get("max"))
        if n is None:
            n = 1 if (rms is not None or p95 is not None) else 0
        return {
            "n": n,
            "rms": round(rms, 6) if rms is not None else None,
            "p95": round(p95, 6) if p95 is not None else None,
            "max": round(mx, 6) if mx is not None else None,
        }
    arr = np.asarray(src, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "rms": None, "p95": None, "max": None}
    abs_arr = np.abs(arr)
    return {
        "n": int(arr.size),
        "rms": round(float(np.sqrt(np.mean(arr ** 2))), 6),
        "p95": round(float(np.percentile(abs_arr, 95)), 6),
        "max": round(float(np.max(abs_arr)), 6),
    }


def _evaluate_zone(
    zone_name: str,
    src: Any,
    rms_limit: float,
    p95_limit: float,
) -> dict[str, Any]:
    st = _zone_stats(src)
    fail_reasons: list[str] = []
    if st["n"] <= 0 or st["rms"] is None or st["p95"] is None:
        fail_reasons.append(f"missing_{zone_name}_measurements")
    else:
        if st["rms"] > rms_limit:
            fail_reasons.append(
                f"{zone_name}_rms_exceeded ({st['rms']:.4f} > {rms_limit:.4f} mm)"
            )
        if st["p95"] > p95_limit:
            fail_reasons.append(
                f"{zone_name}_p95_exceeded ({st['p95']:.4f} > {p95_limit:.4f} mm)"
            )
    return {
        **st,
        "rms_limit": float(rms_limit),
        "p95_limit": float(p95_limit),
        "passed": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
    }


def _extract_parametric_handoff(
    gear_meta: dict[str, Any] | None,
    *,
    passed: bool,
    reasons: list[str],
) -> dict[str, Any]:
    meta = gear_meta if isinstance(gear_meta, dict) else {}
    snapped = meta.get("snapped") if isinstance(meta.get("snapped"), dict) else {}
    free_fit = meta.get("free_fit") if isinstance(meta.get("free_fit"), dict) else {}

    tooth_count = _int_or_none(
        meta.get("tooth_count") if meta.get("tooth_count") is not None else meta.get("teeth")
    )
    module_mm = _float_or_none(
        meta.get("module_mm")
        if meta.get("module_mm") is not None
        else (
            snapped.get("normal_module")
            if snapped.get("normal_module") is not None
            else meta.get("normal_module")
        )
    )
    pitch_diameter_mm = _float_or_none(
        meta.get("pitch_diameter_mm")
        if meta.get("pitch_diameter_mm") is not None
        else (
            snapped.get("pitch_diameter")
            if snapped.get("pitch_diameter") is not None
            else meta.get("pitch_diameter")
        )
    )
    bore_diameter_mm = _float_or_none(
        meta.get("bore_diameter_mm")
        if meta.get("bore_diameter_mm") is not None
        else meta.get("bore_diameter")
    )
    pressure_angle_deg = _float_or_none(
        meta.get("pressure_angle_deg")
        if meta.get("pressure_angle_deg") is not None
        else (
            snapped.get("normal_pressure_angle_deg")
            if snapped.get("normal_pressure_angle_deg") is not None
            else free_fit.get("pressure_angle_normal_deg")
        )
    )
    root_fillet_radius_mm = _float_or_none(
        meta.get("root_fillet_radius_mm")
        if meta.get("root_fillet_radius_mm") is not None
        else (
            snapped.get("root_fillet_radius")
            if snapped.get("root_fillet_radius") is not None
            else free_fit.get("root_fillet_radius")
        )
    )
    face_width_mm = _float_or_none(meta.get("face_width_mm"))
    hand = meta.get("hand") if isinstance(meta.get("hand"), str) else None

    reason_text = (
        "within_tolerance"
        if passed
        else ("; ".join(reasons) if reasons else "gear_deviation_exceeded_tolerance")
    )
    return {
        "required": not passed,
        "reason": reason_text,
        "tooth_count": tooth_count,
        "module_mm": module_mm,
        "pitch_diameter_mm": pitch_diameter_mm,
        "bore_diameter_mm": bore_diameter_mm,
        "pressure_angle_deg": pressure_angle_deg,
        "root_fillet_radius_mm": root_fillet_radius_mm,
        "face_width_mm": face_width_mm,
        "hand": hand,
    }


def evaluate_gear_gate(
    flank_dev_mm: Any,
    fillet_dev_mm: Any,
    *,
    gear_meta: dict[str, Any] | None = None,
    accuracy: str | None = "machined",
    overall_rms_mm: float | None = None,
    overall_p95_mm: float | None = None,
    spec: GearGateSpec | None = None,
) -> dict[str, Any]:
    """Evaluate separate tooth-flank and root-fillet deviation gates.

    Returns a JSON-serializable report with passed, recommended_action
    ("accept_step" or "handoff_parametric"), per-zone flank and fillet
    summaries, and a parametric_handoff payload.
    """
    active_spec = spec if spec is not None else gear_gate_spec(accuracy)
    flank = _evaluate_zone(
        "flank",
        flank_dev_mm,
        active_spec.flank_rms_max_mm,
        active_spec.flank_p95_max_mm,
    )
    fillet = _evaluate_zone(
        "fillet",
        fillet_dev_mm,
        active_spec.fillet_rms_max_mm,
        active_spec.fillet_p95_max_mm,
    )

    overall_rms = _float_or_none(overall_rms_mm)
    overall_p95 = _float_or_none(overall_p95_mm)
    overall_fail: list[str] = []
    if active_spec.overall_rms_max_mm is not None and overall_rms is not None:
        if overall_rms > active_spec.overall_rms_max_mm:
            overall_fail.append(
                f"overall_rms_exceeded ({overall_rms:.4f} > {active_spec.overall_rms_max_mm:.4f} mm)"
            )
    if active_spec.overall_p95_max_mm is not None and overall_p95 is not None:
        if overall_p95 > active_spec.overall_p95_max_mm:
            overall_fail.append(
                f"overall_p95_exceeded ({overall_p95:.4f} > {active_spec.overall_p95_max_mm:.4f} mm)"
            )

    reasons = list(flank["fail_reasons"]) + list(fillet["fail_reasons"]) + overall_fail
    passed = bool(flank["passed"] and fillet["passed"] and not overall_fail)
    recommended_action = "accept_step" if passed else "handoff_parametric"

    handoff = _extract_parametric_handoff(
        gear_meta,
        passed=passed,
        reasons=reasons,
    )

    return {
        "schema": GEAR_GATE_SCHEMA_VERSION,
        "accuracy_class": active_spec.accuracy_class,
        "spec": active_spec.to_dict(),
        "passed": passed,
        "recommended_action": recommended_action,
        "reasons": reasons,
        "flank": flank,
        "fillet": fillet,
        "overall": {
            "rms": round(overall_rms, 6) if overall_rms is not None else None,
            "p95": round(overall_p95, 6) if overall_p95 is not None else None,
            "rms_limit": active_spec.overall_rms_max_mm,
            "p95_limit": active_spec.overall_p95_max_mm,
            "passed": len(overall_fail) == 0,
            "fail_reasons": overall_fail,
        },
        "parametric_handoff": handoff,
    }


def summarize_gear_gate_from_report(rep: dict[str, Any] | None) -> dict[str, Any] | None:
    """Summarize gear/pinion flank & fillet gate status from a pipeline report.

    Returns None when no gear/pinion was detected in rep.
    """
    if not isinstance(rep, dict):
        return None
    gear = rep.get("gear")
    if not isinstance(gear, dict):
        return None
    if gear.get("detected") is False:
        return None
    if gear.get("detected") is not True and not (
        gear.get("teeth") is not None
        or gear.get("tooth_count") is not None
        or isinstance(gear.get("deviation_zones"), dict)
    ):
        return None

    acc = rep.get("accuracy") if isinstance(rep.get("accuracy"), dict) else {}
    params = rep.get("params") if isinstance(rep.get("params"), dict) else {}
    raw_acc = acc.get("class") or acc.get("selected") or params.get("accuracy") or "machined"
    try:
        accuracy_cls = normalize_accuracy(str(raw_acc))
    except ValueError:
        accuracy_cls = "machined"

    dev = rep.get("deviation") if isinstance(rep.get("deviation"), dict) else {}
    vd = dev.get("mesh_vertices_to_solid_excl") or dev.get("mesh_vertices_to_solid")
    vd = vd if isinstance(vd, dict) else {}
    overall_rms = _float_or_none(vd.get("rms"))
    overall_p95 = _float_or_none(vd.get("p95"))

    dz = gear.get("deviation_zones") if isinstance(gear.get("deviation_zones"), dict) else {}
    flank_src = dz.get("mid_flank") if "mid_flank" in dz else dz.get("flank")
    fillet_src = (
        dz.get("root")
        if "root" in dz
        else (dz.get("fillet") if "fillet" in dz else dz.get("root_fillet"))
    )

    result = evaluate_gear_gate(
        flank_src,
        fillet_src,
        gear_meta=gear,
        accuracy=accuracy_cls,
        overall_rms_mm=overall_rms,
        overall_p95_mm=overall_p95,
    )

    # Stay consistent with report-level gate rejection (e.g. PINION_A rejected_by_gate).
    end_reason = str(rep.get("end_reason") or "")
    dev_acc = dev.get("acceptance") if isinstance(dev.get("acceptance"), dict) else {}
    report_rejected = (
        end_reason in ("rejected_by_gate", "gate_rejected")
        or dev_acc.get("passed") is False
    )
    if report_rejected and result["passed"]:
        result["passed"] = False
        result["recommended_action"] = "handoff_parametric"
        result["reasons"].append("report_rejected_by_gate")
        result["parametric_handoff"]["required"] = True
        result["parametric_handoff"]["reason"] = "; ".join(result["reasons"])

    return result
