"""Process exit codes shared by the CLI, the add-in outcome text, and the test runners.

0 pass
2 bad options or bad input
3 gate rejected
4 builder failed, including an approximate hull (never a pass)
5 crash
6 run cap
124 cancelled
"""
from __future__ import annotations

ABSOLUTE_RUN_CAP_S = 5400.0


def effective_run_cap(requested, ceiling=ABSOLUTE_RUN_CAP_S):
    """Seconds the run may use. The ceiling always wins. A missing request is the ceiling."""
    cap = ABSOLUTE_RUN_CAP_S if requested is None else float(requested)
    if cap <= 0:
        cap = ABSOLUTE_RUN_CAP_S
    return min(cap, float(ceiling))


def exit_code(rep, process_rc=None):
    """Map a report (and an optional process code) to the published exit code."""
    if process_rc == 124:
        return 124
    if not isinstance(rep, dict):
        return 5 if process_rc not in (0, None) else 0
    reason = str(rep.get("end_reason") or "")
    status = str(rep.get("status") or "")
    if reason == "cancelled" or status in {"cancelled", "canceled"}:
        return 124
    if reason in {"time_cap", "timed_out"} or status in {"timeout", "timed_out"}:
        return 6
    if reason in {"rejected_by_gate", "gate_rejected"}:
        return 3
    if reason in {"builder_failed", "approx_hull", "stage_limit", "fillet_incomplete"} or status == "ok_approx":
        return 4
    if reason in {"input_error", "bad_input", "bad_options"} or status in {"input_error", "bad_input"}:
        return 2
    if status in {"ok", "ok_no_output"} or reason == "ok":
        return 0
    if reason == "crashed" or status in {"failed", "incomplete", "crashed"}:
        return 5
    if process_rc not in (0, None):
        return int(process_rc)
    return 5
