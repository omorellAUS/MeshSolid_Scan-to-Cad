"""Fixed deviation-acceptance classes (MeshSolid 2.0.2).

The user selects one class. The rms and p95 limits are the constants in
``GATE_TABLE``. They are never recomputed from a mesh, from the fit tolerance,
or from a noise estimate.

The 2.0.0 / 2.0.1 machined gate was ``1.5·tol`` and ``3·tol``. On a quiet scan
that came out near 0.009 mm rms. That figure is retired
(``RETIRED_MACHINED_RMS_MM``). A secondary rule, including 1.5× / 3×
blade-scatter widening, cannot accept a solid that misses the selected class.

These numbers are provisional. They wait for Olly's sign-off after repeat-scan
measurement (``python -m meshsolid.scan_noise``). See ``docs/2.0.2_architecture.md``.

| class       | rms mm | p95 mm | status                                      |
| machined    | 0.020  | 0.040  | provisional; replaces the retired 0.009 mm  |
| printed     | 0.050  | 0.100  | provisional; the previous absolute pair     |
| organic     | 0.100  | 0.200  | provisional                                 |
| rough_scan  | 0.250  | 0.500  | provisional                                 |
"""
from __future__ import annotations

from typing import Any

# Retired. Not a limit. It is the old auto machined rms (1.5·tol on a quiet scan).
RETIRED_MACHINED_RMS_MM = 0.009

# Provisional 2.0.2 constants (mm). Awaiting Olly's repeat-scan sign-off.
GATE_TABLE: dict[str, dict[str, Any]] = {
    "machined": {
        "rms_mm": 0.020,
        "p95_mm": 0.040,
        "provisional": True,
        "note": "provisional machined class; the auto-computed 0.009 mm limit is retired",
    },
    "printed": {
        "rms_mm": 0.050,
        "p95_mm": 0.100,
        "provisional": True,
        "note": "provisional printed class; the previous 0.05 / 0.10 mm pair, now a fixed constant",
    },
    "organic": {
        "rms_mm": 0.100,
        "p95_mm": 0.200,
        "provisional": True,
        "note": "provisional organic class, awaiting repeat-scan sign-off",
    },
    "rough_scan": {
        "rms_mm": 0.250,
        "p95_mm": 0.500,
        "provisional": True,
        "note": "provisional rough-scan class, awaiting repeat-scan sign-off",
    },
}

CLASSES = tuple(GATE_TABLE)

PRINTED_RMS_MM = GATE_TABLE["printed"]["rms_mm"]
PRINTED_P95_MM = GATE_TABLE["printed"]["p95_mm"]

_ALIASES = {
    "scan": "machined",
    "scanned": "machined",
    "default": "machined",
    "strict": "machined",
    "print": "printed",
    "fdm": "printed",
    "sla": "printed",
    "drone": "printed",
    "org": "organic",
    "rough": "rough_scan",
    "roughscan": "rough_scan",
    "rough-scan": "rough_scan",
    "lowres": "rough_scan",
    "low_res": "rough_scan",
}


def _auto_token(accuracy: str | None) -> bool:
    """True only for the literal request ``auto`` (any case). Not an alias."""
    return isinstance(accuracy, str) and accuracy.strip().lower().replace(" ", "_") == "auto"


def requested_auto(accuracy: str | None) -> bool:
    """No class was given: ``None``, blank, or ``auto``.

    Aliases such as ``default`` and ``strict`` are explicit machined requests.
    """
    if accuracy is None:
        return True
    text = str(accuracy).strip().lower().replace(" ", "_")
    return text in ("", "auto")


def normalize_accuracy(accuracy: str | None) -> str:
    # None and "" stay machined. Callers that already resolved a class, and the
    # historical default, do not change. An unspecified request (None, "", auto)
    # is re-gated by select_gate once the measured rms and p95 are known.
    if accuracy is None or accuracy == "":
        return "machined"
    a = str(accuracy).strip().lower().replace(" ", "_")
    a = _ALIASES.get(a, a)
    if a not in GATE_TABLE:
        raise ValueError(
            f"unknown accuracy class {accuracy!r}; expected one of {', '.join(CLASSES)}")
    return a


def class_limits(accuracy: str | None) -> tuple[float, float]:
    """Fixed ``(rms_mm, p95_mm)``. The mesh cannot move these."""
    row = GATE_TABLE[normalize_accuracy(accuracy)]
    return float(row["rms_mm"]), float(row["p95_mm"])


def resolve_gates(accuracy: str | None, tol: float,
                  accept_rms: float | None = None,
                  accept_p95: float | None = None) -> dict[str, Any]:
    """rms/p95 limits for the report. ``tol`` is recorded and does not scale the class.

    ``auto`` with no explicit accept_rms / accept_p95 keeps the machined numbers
    as a placeholder (``auto_pending``) until ``select_gate`` sees the deviation.
    An explicit override on ``auto`` is the same as a missing class: machined
    plus that override.
    """
    if _auto_token(accuracy):
        if accept_rms is None and accept_p95 is None:
            gates = dict(resolve_gates("machined", tol))
            gates["auto"] = True
            gates["auto_pending"] = True
            return gates
        accuracy = None
    try:
        tol_f = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fit tolerance must be a number in mm, got {tol!r}") from exc
    cls = normalize_accuracy(accuracy)
    row = GATE_TABLE[cls]
    rms = float(row["rms_mm"])
    p95 = float(row["p95_mm"])
    basis = (f"{cls}: fixed rms≤{rms:.3f} mm, p95≤{p95:.3f} mm "
             f"({row['note']}; not recomputed from the mesh)")
    if accept_rms is not None:
        rms = float(accept_rms)
        basis += f"; overridden accept_rms={accept_rms}"
    if accept_p95 is not None:
        p95 = float(accept_p95)
        basis += f"; overridden accept_p95={accept_p95}"
    overridden = accept_rms is not None or accept_p95 is not None
    return {
        "class": cls,
        "rms_limit": float(rms),
        "p95_limit": float(p95),
        "class_rms_mm": float(row["rms_mm"]),
        "class_p95_mm": float(row["p95_mm"]),
        "gate_overridden": overridden,
        "tol": tol_f,
        "basis": basis,
        "fixed": True,
        "provisional": True,
        "recomputed_from_mesh": False,
        "retired_machined_rms_mm": RETIRED_MACHINED_RMS_MM,
    }


def stamp_gate(target, gates):
    """Copy the override flag and the original class limits onto a result dict."""
    if not isinstance(target, dict) or not isinstance(gates, dict):
        return target
    target["gate_overridden"] = bool(gates.get("gate_overridden"))
    target["class_rms_mm"] = gates.get("class_rms_mm")
    target["class_p95_mm"] = gates.get("class_p95_mm")
    return target


def hold_class_limit(accepted: bool, rms: float | None, p95: float | None,
                     class_rms: float | None, class_p95: float | None, eps: float = 1e-9) -> bool:
    """A secondary rule cannot keep a solid that misses the selected limit.

    ``class_rms`` / ``class_p95`` are the limits already chosen (the fixed class,
    or an explicit accept_rms / accept_p95). A missing or non-finite value is a miss.
    """
    try:
        rms_f = float(rms)
        p95_f = float(p95)
        lim_r = float(class_rms)
        lim_p = float(class_p95)
    except (TypeError, ValueError):
        return False
    if rms_f != rms_f or p95_f != p95_f or lim_r != lim_r or lim_p != lim_p:
        return False
    if rms_f > lim_r + float(eps) or p95_f > lim_p + float(eps):
        return False
    return bool(accepted)


def _fmt_meas(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if number != number or number in (float("inf"), float("-inf")):
        return "nan"
    text = f"{number:.4f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _cmp_text(measured, limit) -> str:
    try:
        number = float(measured)
        lim = float(limit)
    except (TypeError, ValueError):
        return f"{_fmt_meas(measured)} > {float(limit):.3f}"
    if number != number:
        return f"nan > {lim:.3f}"
    op = "<=" if number <= lim + 1e-9 else ">"
    return f"{_fmt_meas(number)} {op} {lim:.3f}"


def select_gate(accuracy: str | None, rms: float | None, p95: float | None, *,
                accept_rms: float | None = None, accept_p95: float | None = None,
                tol: float = 0.0) -> dict[str, Any]:
    """Class gate for one measured deviation.

    An explicit class (including aliases) and an explicit ``accept_rms`` /
    ``accept_p95`` resolve exactly as ``resolve_gates`` does today. ``accepted``
    is that limit check only.

    ``None``, ``""``, or ``auto``, with no explicit override, picks the tightest
    class in machined, printed, organic, rough_scan whose rms and p95 the
    measurement meets. Missing rough_scan leaves ``accepted`` false and the
    rough_scan limits in place so the caller still rejects.
    """
    overridden = accept_rms is not None or accept_p95 is not None
    if overridden or not requested_auto(accuracy):
        acc = None if (overridden and requested_auto(accuracy)) else accuracy
        gates = dict(resolve_gates(acc, tol, accept_rms, accept_p95))
        gates["auto"] = False
        gates["accepted"] = bool(hold_class_limit(
            True, rms, p95, gates["rms_limit"], gates["p95_limit"]))
        gates["log"] = None
        return gates
    measured_rms = _finite(rms)
    measured_p95 = _finite(p95)
    chosen = None
    rlim = plim = None
    if measured_rms is not None and measured_p95 is not None:
        for name in CLASSES:
            row = GATE_TABLE[name]
            trial_rms, trial_p95 = float(row["rms_mm"]), float(row["p95_mm"])
            if hold_class_limit(True, measured_rms, measured_p95, trial_rms, trial_p95):
                chosen = name
                rlim, plim = trial_rms, trial_p95
                break
    picked = {"rms": measured_rms, "p95": measured_p95}
    if chosen is None:
        row = GATE_TABLE["rough_scan"]
        rlim, plim = float(row["rms_mm"]), float(row["p95_mm"])
        gates = dict(resolve_gates("rough_scan", tol))
        gates["accepted"] = False
        gates["auto"] = True
        gates["auto_pending"] = False
        gates["auto_selected_from"] = picked
        gates["log"] = (f"[accuracy] auto: no class fits "
                        f"(rms {_cmp_text(rms, rlim)}, p95 {_cmp_text(p95, plim)})")
        return gates
    gates = dict(resolve_gates(chosen, tol))
    gates["accepted"] = True
    gates["auto"] = True
    gates["auto_pending"] = False
    gates["auto_selected_from"] = picked
    gates["log"] = (f"[accuracy] auto: selected {chosen} "
                    f"(rms {_fmt_meas(measured_rms)} <= {rlim:.3f}, "
                    f"p95 {_fmt_meas(measured_p95)} <= {plim:.3f})")
    basis = gates.get("basis") or ""
    gates["basis"] = (basis + f"; auto-selected from measured rms {_fmt_meas(measured_rms)} mm, "
                      f"p95 {_fmt_meas(measured_p95)} mm")
    return gates


def apply_auto_selection(rep, accuracy, rms, p95, accept_rms, accept_p95, *,
                         explicit_rms=None, explicit_p95=None, tol=0.0):
    """Stamp ``rep['accuracy']`` when the request is auto. Return the limits to enforce.

    Explicit classes and explicit accept_rms / accept_p95 return the limits the
    caller already resolved, and do not rewrite the report.
    """
    if explicit_rms is not None or explicit_p95 is not None or not requested_auto(accuracy):
        return float(accept_rms), float(accept_p95)
    chosen = select_gate(accuracy, rms, p95, tol=tol)
    acc = rep.get("accuracy") if isinstance(rep, dict) else None
    if not isinstance(acc, dict):
        acc = {}
        if isinstance(rep, dict):
            rep["accuracy"] = acc
    for key in ("class", "rms_limit", "p95_limit", "class_rms_mm", "class_p95_mm", "basis",
                "auto", "auto_pending", "auto_selected_from"):
        if key in chosen:
            acc[key] = chosen[key]
    acc["gate_overridden"] = False
    if chosen.get("log"):
        print(chosen["log"], flush=True)
    return float(chosen["rms_limit"]), float(chosen["p95_limit"])
