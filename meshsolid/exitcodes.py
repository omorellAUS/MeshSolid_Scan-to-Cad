"""Engine process exit codes. The add-in (outcome.py) and run_tests use the same numbers.

0 pass
2 bad options (and an unusable input mesh)
3 gate rejected
4 builder failed, including a convex-hull approximation and a stage limit
5 crash
6 run cap (time_cap)
"""
from __future__ import annotations

EXIT_PASS = 0
EXIT_BAD_OPTIONS = 2
EXIT_GATE = 3
EXIT_BUILDER = 4
EXIT_CRASH = 5
EXIT_RUN_CAP = 6

# 90 minutes. A request above this is clamped. The 2.3.0 batch timeout cannot raise it.
ABSOLUTE_RUN_CAP_S = 5400.0


def effective_run_cap(pr) -> float:
    """Seconds this run may use. A zero time budget means the configured cap. Nothing exceeds 5400 s."""
    raw = getattr(pr, "run_cap_s", None)
    ceiling = ABSOLUTE_RUN_CAP_S if raw is None else float(raw)
    ceiling = min(max(ceiling, 1.0), ABSOLUTE_RUN_CAP_S)
    requested = float(getattr(pr, "time_budget_s", 0.0) or 0.0)
    if requested <= 0:
        return ceiling
    return min(requested, ceiling)


def exit_code(rep) -> int:
    """Map a finished report to a process exit code. A missing report is a crash."""
    if not rep:
        return EXIT_CRASH
    if rep.get("input_error") or rep.get("end_reason") in ("bad_options", "bad_input"):
        return EXIT_BAD_OPTIONS
    reason = rep.get("end_reason")
    status = rep.get("status")
    if reason == "time_cap" or status == "timeout":
        return EXIT_RUN_CAP
    if reason == "cancelled":
        return 124
    if reason == "gate_rejected":
        return EXIT_GATE
    if reason in ("crashed",) or status == "incomplete":
        return EXIT_CRASH
    if status == "ok" or status == "ok_no_output":
        return EXIT_PASS
    if reason in ("builder_failed", "approx_hull", "stage_limit"):
        return EXIT_BUILDER
    acc = ((rep.get("deviation") or {}).get("acceptance") or {})
    if status == "failed" and acc.get("passed") is False:
        return EXIT_GATE
    if status == "failed":
        return EXIT_BUILDER
    return EXIT_BUILDER
