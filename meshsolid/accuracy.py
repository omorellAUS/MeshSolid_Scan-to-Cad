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


def normalize_accuracy(accuracy: str | None) -> str:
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
    """rms/p95 limits for the report. ``tol`` is recorded and does not scale the class."""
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
