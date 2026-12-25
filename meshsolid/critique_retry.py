"""Stage 2 (2.1.0) PR 3: bounded 1-2 pass critique-retry policy.

Enforces three roadmap invariants:
  1. Hard pass cap: max_passes must be 1 or 2 (no open-ended retry loops).
  2. Single-region focus: isolates only the single dominant failing region from
     manifest["region_evidence"] (with fallback to ranked_choke_points) and
     records an explicit rationale.
  3. No-regression early exit: honours check_free_edge_regression from
     meshsolid.build_local so if current_free_edges >= prev_free_edges
     (e.g. LIGHT_BRACKET 109 -> 111), retry stops immediately instead of
     burning pass 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .build_local import check_free_edge_regression
from .toolkit import ToolkitSession

ALLOWED_MAX_PASSES = (1, 2)

_QUARANTINE_DIAGNOSES = frozenset({
    "guarded_bspline_saddle",
    "sliver_or_degenerate_drop",
    "split_failed",
})


def _as_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _region_priority_key(entry: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Deterministic ranking key for dominant failing region (higher is worse; lower region_id breaks ties)."""
    no_piece = 1 if (
        bool(entry.get("in_regions_without_piece"))
        or str(entry.get("diagnosis") or "") in ("missed_keep_threshold", "no_kept_piece", "sliver_or_degenerate_drop")
    ) else 0

    split_raw = entry.get("split_failures")
    if isinstance(split_raw, list):
        split_cnt = len(split_raw)
    else:
        split_cnt = _as_int(entry.get("split_failures_count", split_raw), 0)

    free_near = _as_int(entry.get("free_edges_near"), 0)

    bsp = entry.get("bspline_routing")
    guarded_bsp = 1 if (
        str(entry.get("diagnosis") or "") == "guarded_bspline_saddle"
        or (isinstance(bsp, dict) and bool(bsp.get("guarded")))
    ) else 0

    rid = _as_int(entry.get("region_id"), 10**9)
    return (no_piece, split_cnt, free_near, guarded_bsp, -rid)


def select_dominant_failing_region(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the single dominant failing region from manifest.json with explicit rationale."""
    if not isinstance(manifest, dict):
        return None

    evidence = [e for e in (manifest.get("region_evidence") or []) if isinstance(e, dict)]
    candidates = []
    for e in evidence:
        if e.get("region_id") is None:
            continue
        key = _region_priority_key(e)
        if key[:4] == (0, 0, 0, 0):
            continue
        candidates.append((key, e))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_key, top = candidates[0]
        rid = _as_int(top.get("region_id"))
        diagnosis = str(top.get("diagnosis") or "unknown")
        kind = top.get("kind")
        reasons: list[str] = []
        if top_key[0]:
            reasons.append("no_kept_piece")
        if top_key[1]:
            reasons.append(f"split_failures={top_key[1]}")
        if top_key[2]:
            reasons.append(f"free_edges_near={top_key[2]}")
        if top_key[3]:
            reasons.append("guarded_bspline_saddle")
        action = "quarantine_region" if diagnosis in _QUARANTINE_DIAGNOSES else "tune_tol"
        return {
            "region_id": rid,
            "kind": kind,
            "diagnosis": diagnosis,
            "source": "region_evidence",
            "recommended_action": action,
            "rationale": f"R{rid} ({kind or '?'}:" + f"{diagnosis}) dominant by {', '.join(reasons)}",
            "signals": {
                "no_kept_piece": bool(top_key[0]),
                "split_failures": int(top_key[1]),
                "free_edges_near": int(top_key[2]),
                "guarded_bspline_saddle": bool(top_key[3]),
            },
        }

    for cp in (manifest.get("ranked_choke_points") or []):
        if not isinstance(cp, dict) or not cp.get("triggered"):
            continue
        affected = cp.get("affected_regions") or []
        if affected:
            rid = _as_int(affected[0])
            cp_name = str(cp.get("choke_point") or "unknown")
            return {
                "region_id": rid,
                "kind": None,
                "diagnosis": cp_name,
                "source": "ranked_choke_points",
                "recommended_action": "tune_tol",
                "rationale": f"R{rid} first affected region on triggered choke point {cp_name}",
                "signals": {
                    "no_kept_piece": False,
                    "split_failures": 0,
                    "free_edges_near": 0,
                    "guarded_bspline_saddle": False,
                },
            }

    return None


@dataclass(frozen=True)
class CritiqueRetryReport:
    """JSON-serializable summary of a bounded critique-retry run."""

    passes_run: int
    max_passes: int
    stopped_early: bool
    stop_reason: str
    dominant_region: dict[str, Any] | None
    target_region: int | None
    rationale: str
    initial_free_edges: int | None
    final_free_edges: int | None
    ok: bool
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passes_run": self.passes_run,
            "max_passes": self.max_passes,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "dominant_region": self.dominant_region,
            "target_region": self.target_region,
            "rationale": self.rationale,
            "initial_free_edges": self.initial_free_edges,
            "final_free_edges": self.final_free_edges,
            "ok": self.ok,
            "history": list(self.history),
        }


def _extract_initial_free_edges(manifest: dict[str, Any], session: ToolkitSession, override: int | None) -> int | None:
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, int) or override < 0:
            raise ValueError("prev_free_edges must be None or a non-negative integer")
        return override
    if isinstance(manifest, dict):
        sew = (manifest.get("choke_points") or {}).get("sew_build_fault") or {}
        if sew.get("free_edges") is not None:
            return _as_int(sew["free_edges"])
    fe = session.last_build_metrics.get("free_edges")
    return None if fe is None else int(fe)


def run_critique_retry(
    session: ToolkitSession,
    manifest: dict[str, Any],
    *,
    max_passes: int = 2,
    prev_free_edges: int | None = None,
    tol_step: float = 1.25,
    strategy: str = "critique_retry",
) -> CritiqueRetryReport:
    """Run at most 1-2 bounded critique-retry passes targeting only the dominant failing region."""
    if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes not in ALLOWED_MAX_PASSES:
        raise ValueError(f"max_passes must be in {ALLOWED_MAX_PASSES}, got {max_passes!r}")
    if isinstance(tol_step, bool) or not isinstance(tol_step, (int, float)) or float(tol_step) <= 0.0:
        raise ValueError("tol_step must be a positive number")

    initial_fe = _extract_initial_free_edges(manifest, session, prev_free_edges)
    dominant = select_dominant_failing_region(manifest)
    if dominant is None:
        return CritiqueRetryReport(
            passes_run=0,
            max_passes=max_passes,
            stopped_early=True,
            stop_reason="no_failing_region",
            dominant_region=None,
            target_region=None,
            rationale="no failing region identified in manifest",
            initial_free_edges=initial_fe,
            final_free_edges=initial_fe,
            ok=False,
            history=[],
        )

    target_region = int(dominant["region_id"])
    diagnosis = str(dominant["diagnosis"])
    rationale = str(dominant["rationale"])
    recommended = str(dominant["recommended_action"])

    cur_prev_fe = initial_fe
    final_fe = initial_fe
    final_ok = False
    history: list[dict[str, Any]] = []

    for pass_idx in range(1, max_passes + 1):
        before = {
            "prev_free_edges": cur_prev_fe,
            "tol": round(session.tol, 6),
            "quarantined_regions": sorted(session.quarantined_regions.keys()),
        }
        pass_actions: list[dict[str, Any]] = []

        if recommended == "quarantine_region":
            q_res = session.execute(
                "quarantine_region",
                {"region_id": target_region, "reason": diagnosis},
            )
            pass_actions.append(q_res.to_dict())
            if pass_idx > 1:
                t_res = session.execute("tune_tol", {"factor": float(tol_step)})
                pass_actions.append(t_res.to_dict())
        else:
            t_res = session.execute("tune_tol", {"factor": float(tol_step)})
            pass_actions.append(t_res.to_dict())

        b_res = session.execute(
            "build_candidate",
            {
                "target_region": target_region,
                "strategy": f"{strategy}_pass{pass_idx}",
            },
        )
        pass_actions.append(b_res.to_dict())

        cur_fe = b_res.data.get("free_edges")
        cur_ok = bool(b_res.ok)
        reg_check = check_free_edge_regression(cur_prev_fe, cur_fe)

        after = {
            "free_edges": cur_fe,
            "ok": cur_ok,
            "tol": round(session.tol, 6),
            "quarantined_regions": sorted(session.quarantined_regions.keys()),
            "regions_without_piece": b_res.data.get("regions_without_piece", []),
        }
        history.append({
            "pass_index": pass_idx,
            "target_region": target_region,
            "actions": [a["action"] for a in pass_actions],
            "metrics_before": before,
            "metrics_after": after,
            "regression_check": reg_check,
        })

        final_fe = cur_fe
        final_ok = cur_ok

        if cur_ok and cur_fe == 0:
            return CritiqueRetryReport(
                passes_run=pass_idx,
                max_passes=max_passes,
                stopped_early=pass_idx < max_passes,
                stop_reason="solid_closed",
                dominant_region=dominant,
                target_region=target_region,
                rationale=rationale,
                initial_free_edges=initial_fe,
                final_free_edges=final_fe,
                ok=True,
                history=history,
            )

        if reg_check["regressed_or_stalled"]:
            return CritiqueRetryReport(
                passes_run=pass_idx,
                max_passes=max_passes,
                stopped_early=True,
                stop_reason="free_edges_did_not_improve",
                dominant_region=dominant,
                target_region=target_region,
                rationale=rationale,
                initial_free_edges=initial_fe,
                final_free_edges=final_fe,
                ok=final_ok,
                history=history,
            )

        if cur_fe is not None:
            cur_prev_fe = int(cur_fe)

    return CritiqueRetryReport(
        passes_run=max_passes,
        max_passes=max_passes,
        stopped_early=False,
        stop_reason="max_passes_reached",
        dominant_region=dominant,
        target_region=target_region,
        rationale=rationale,
        initial_free_edges=initial_fe,
        final_free_edges=final_fe,
        ok=final_ok,
        history=history,
    )
