"""Plain-language gate reporting.

A miss of the selected class limit is a rejection. Blade-scatter and any other
secondary rule cannot keep the solid. ``annotate_acceptance`` sets ``passed``
false when the class is missed.
"""
from __future__ import annotations

from .accuracy import hold_class_limit


def _over_class(rms: float | None, class_rms: float | None) -> bool:
    try:
        return (class_rms is not None and rms is not None and float(class_rms) > 0
                and float(rms) > float(class_rms) + 1e-12)
    except (TypeError, ValueError):
        return False


def describe_gate(accepted: bool, rms: float | None, class_rms: float | None, rule: str = "") -> str:
    """One or two sentences for the report and the log.

    A solid outside the class limit is rejected even when ``rule`` is the old
    blade-scatter widening.
    """
    if _over_class(rms, class_rms):
        limit = float(class_rms)
        ratio = float(rms) / limit
        return (f"Rejected by the class limit: {ratio:.1f}x over {limit:.3f} mm. "
                "A secondary rule such as blade-scatter cannot override the class.")
    parts: list[str] = []
    text = rule or ""
    if accepted and text:
        parts.append("Accepted by the class limit.")
    elif accepted:
        parts.append("Accepted by the class limit.")
    else:
        parts.append("Rejected.")
    if class_rms is not None and rms is not None:
        try:
            if float(class_rms) > 0:
                parts.append(f"Within the class limit ({float(class_rms):.3f} mm).")
        except (TypeError, ValueError):
            pass
    return " ".join(parts)


def annotate_acceptance(acceptance: dict, *, accepted: bool, rms: float, p95: float,
                        class_rms: float, class_p95: float, rule: str) -> dict:
    """Record the class check. A class miss forces ``passed`` false."""
    if not isinstance(acceptance, dict):
        raise TypeError("acceptance must be a dict")
    held = hold_class_limit(accepted, rms, p95, class_rms, class_p95)
    acceptance["passed"] = bool(held)
    acceptance["summary"] = describe_gate(held, rms, class_rms, rule)
    try:
        acceptance["class_rms_limit"] = float(class_rms)
        acceptance["class_p95_limit"] = float(class_p95)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"class limits must be numbers in mm, got {class_rms!r}, {class_p95!r}") from exc
    acceptance["class_limit_passed"] = bool(hold_class_limit(True, rms, p95, class_rms, class_p95))
    acceptance["accepting_rule"] = rule or ""
    if not held and accepted:
        acceptance["secondary_override_blocked"] = (
            "fixed class limit; blade-scatter and other secondary rules cannot accept a miss")
    return acceptance
