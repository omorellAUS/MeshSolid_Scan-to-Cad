"""Stage 3D PR 6: deterministic pure-OCC boolean feature stitcher.

Applies ordered boolean feature operations (fuse, cut, common) onto a validated
closed OCC TopAbs_SOLID base body using canonical feature-stage priorities:
  base_solid (0) -> pads_bosses_ribs (10) -> bores_keyways (20) -> chamfers_fillets (30)

Each step runs through a bounded fuzzy-tolerance ladder before automatic
rollback to the last valid closed TopAbs_SOLID and zero-silent-drop
hybrid_export quarantine accounting (with parametric_handoff metadata preserved).

Hard rules preserved:
  - No smoothing passes or mesh-decimation workarounds.
  - Strictly OCP 7.8 compatible imports (no TopTools_ListOfShape / TColgp_Array1OfPnt).
  - Every failed boolean feature rolls back cleanly and is quarantined so
    hybrid_export maintains silent_drops == 0 and exported_solids_count >= 1.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shell

from . import occ_util as U
from .failure_taxonomy import classify_failure_taxonomy
from .hybrid_export import (
    _count_free_edges,
    _count_unique_faces,
    _make_compound,
    hybrid_export,
)
from .solid_check import assess_shape

VALID_BOOLEAN_OPS: tuple[str, ...] = ("fuse", "cut", "common")
DEFAULT_FUZZY_LADDER: tuple[float, ...] = (0.0, 1e-4, 1e-3)

# Canonical stitch-order priorities:
# base solid -> pads/bosses & ribs/gussets -> bores/counterbores/keyways -> chamfers/fillets
PRIORITY_BASE_SOLID: int = 0
PRIORITY_PADS_BOSSES_RIBS: int = 10
PRIORITY_BORES_KEYWAYS: int = 20
PRIORITY_CHAMFERS_FILLETS: int = 30

CANONICAL_FEATURE_ORDER: tuple[str, ...] = (
    "base_solid",
    "pads_bosses_ribs",
    "bores_keyways",
    "chamfers_fillets",
)
FEATURE_STAGE_PRIORITIES: dict[str, int] = {
    "base_solid": PRIORITY_BASE_SOLID,
    "pads_bosses_ribs": PRIORITY_PADS_BOSSES_RIBS,
    "bores_keyways": PRIORITY_BORES_KEYWAYS,
    "chamfers_fillets": PRIORITY_CHAMFERS_FILLETS,
}


@dataclass
class BooleanFeatureOp:
    """Single deterministic boolean feature operation against the working solid."""

    name: str
    op: str
    tool: Any
    priority: int | None = None
    stage: str | None = None
    region_id: int | None = None
    required: bool = False
    fuzzy_ladder: tuple[float, ...] = DEFAULT_FUZZY_LADDER
    parametric_handoff: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("BooleanFeatureOp.name must be a non-empty string")
        self.op = str(self.op).strip().lower()
        if self.op not in VALID_BOOLEAN_OPS:
            raise ValueError(
                f"BooleanFeatureOp.op must be one of {VALID_BOOLEAN_OPS}, got {self.op!r}"
            )
        if self.stage is not None:
            self.stage = str(self.stage).strip().lower()
            if self.stage not in FEATURE_STAGE_PRIORITIES:
                raise ValueError(
                    f"BooleanFeatureOp.stage must be one of {CANONICAL_FEATURE_ORDER}, got {self.stage!r}"
                )
        if self.priority is None:
            if self.stage is not None:
                self.priority = FEATURE_STAGE_PRIORITIES[self.stage]
            else:
                self.priority = 0
        elif not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise ValueError(
                f"BooleanFeatureOp.priority must be int or None, got {self.priority!r}"
            )
        if self.region_id is not None and (
            not isinstance(self.region_id, int) or isinstance(self.region_id, bool)
        ):
            raise ValueError(
                f"BooleanFeatureOp.region_id must be int or None, got {self.region_id!r}"
            )
        if not isinstance(self.fuzzy_ladder, (tuple, list)) or len(self.fuzzy_ladder) == 0:
            raise ValueError("BooleanFeatureOp.fuzzy_ladder must be a non-empty sequence of floats")
        cleaned: list[float] = []
        for f in self.fuzzy_ladder:
            fv = float(f)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"fuzzy_ladder entries must be finite and >= 0, got {f!r}")
            cleaned.append(fv)
        self.fuzzy_ladder = tuple(cleaned)
        if self.parametric_handoff is not None:
            if not isinstance(self.parametric_handoff, dict):
                raise ValueError("BooleanFeatureOp.parametric_handoff must be dict or None")
            self.parametric_handoff = copy.deepcopy(self.parametric_handoff)


@dataclass
class BooleanStepRecord:
    """Per-step audit record for one BooleanFeatureOp."""

    name: str
    op: str
    applied: bool
    fuzzy_used: float | None
    volume_before: float
    volume_after: float
    free_edges_after: int
    valid_after: bool
    reason: str
    priority: int = 0
    stage: str | None = None
    region_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "priority": int(self.priority),
            "stage": self.stage,
            "region_id": self.region_id,
            "applied": bool(self.applied),
            "fuzzy_used": None if self.fuzzy_used is None else float(self.fuzzy_used),
            "volume_before": round(float(self.volume_before), 6),
            "volume_after": round(float(self.volume_after), 6),
            "free_edges_after": int(self.free_edges_after),
            "valid_after": bool(self.valid_after),
            "reason": str(self.reason),
        }


@dataclass
class BooleanStitchResult:
    """Final output of stitch_boolean_features with full quarantine accounting."""

    shape: Any
    valid_solid: bool
    free_edges: int
    volume: float
    applied_features: list[str]
    quarantined_features: list[dict[str, Any]]
    fallback_triggered: bool
    step_records: list[BooleanStepRecord]
    hybrid_export: dict[str, Any]
    stage3a_taxonomy: dict[str, Any]
    parametric_handoff: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_solid": bool(self.valid_solid),
            "free_edges": int(self.free_edges),
            "volume": round(float(self.volume), 6),
            "applied_features": list(self.applied_features),
            "quarantined_features": [copy.deepcopy(q) for q in self.quarantined_features],
            "fallback_triggered": bool(self.fallback_triggered),
            "step_records": [r.to_dict() for r in self.step_records],
            "hybrid_export": copy.deepcopy(self.hybrid_export),
            "stage3a_taxonomy": copy.deepcopy(self.stage3a_taxonomy),
            "parametric_handoff": copy.deepcopy(self.parametric_handoff),
        }


def _extract_single_solid(shape: Any) -> Any | None:
    """If shape contains exactly one TopAbs_SOLID, return it as a TopoDS_Solid."""
    if shape is None:
        return None
    try:
        if shape.IsNull():
            return None
    except Exception:  # noqa: BLE001
        return None
    solids: list[Any] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(TopoDS.Solid(exp.Current()))
        exp.Next()
    if len(solids) != 1:
        return None
    return solids[0]


def _validate_closed_solid(shape: Any) -> tuple[bool, int, float, str]:
    """Strict closed TopAbs_SOLID check: BRepCheck + assess_shape + 0 free edges + vol > 0."""
    if shape is None:
        return False, 0, 0.0, "shape_is_none"
    try:
        if shape.IsNull():
            return False, 0, 0.0, "shape_is_null"
    except Exception as exc:  # noqa: BLE001
        return False, 0, 0.0, f"shape_null_check_error:{exc}"

    try:
        assessment = assess_shape(shape)
    except Exception as exc:  # noqa: BLE001
        return False, 0, 0.0, f"assess_shape_error:{exc}"

    if not assessment.get("brepcheck_valid", False):
        return False, int(_count_free_edges(shape)), 0.0, "brepcheck_invalid"
    if int(assessment.get("n_solids", 0)) != 1:
        return (
            False,
            int(_count_free_edges(shape)),
            0.0,
            f"n_solids={assessment.get('n_solids', 0)}",
        )
    if not assessment.get("closed", False):
        return False, int(_count_free_edges(shape)), 0.0, "shell_not_closed"

    free_e = int(_count_free_edges(shape))
    if free_e != 0:
        return False, free_e, 0.0, f"free_edges={free_e}"

    try:
        vol = float(U.volume(shape))
    except Exception as exc:  # noqa: BLE001
        return False, free_e, 0.0, f"volume_error:{exc}"

    if not math.isfinite(vol) or vol <= 0.0:
        return False, free_e, 0.0, f"non_positive_volume={vol}"

    return True, 0, vol, "ok"


def _validate_tool_shape(tool: Any) -> tuple[bool, str]:
    """Validate that a boolean tool shape is non-null, BRepCheck-valid, and has faces."""
    if tool is None:
        return False, "tool_is_none"
    try:
        if tool.IsNull():
            return False, "tool_is_null"
    except Exception as exc:  # noqa: BLE001
        return False, f"tool_null_check_error:{exc}"

    n_faces = _count_unique_faces(tool)
    if n_faces <= 0:
        return False, "tool_has_no_faces"

    try:
        if not bool(BRepCheck_Analyzer(tool).IsValid()):
            return False, "tool_brepcheck_invalid"
    except Exception as exc:  # noqa: BLE001
        return False, f"tool_brepcheck_error:{exc}"

    return True, "ok"


def _tool_to_quarantine_shells(tool: Any) -> list[Any]:
    """Extract a failed tool's faces into non-promotable open TopoDS_Shell(s).

    Every face of the failed tool is preserved in quarantined_shells (so
    hybrid_export keeps silent_drops == 0) while guaranteeing no shell is
    accidentally promoted to a second exported solid.
    """
    if tool is None:
        return []
    try:
        if tool.IsNull():
            return []
    except Exception:  # noqa: BLE001
        return []

    faces: list[Any] = []
    exp = TopExp_Explorer(tool, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face(exp.Current())
        if not any(f.IsSame(seen) for seen in faces):
            faces.append(f)
        exp.Next()

    if not faces:
        return []

    builder = BRep_Builder()
    if len(faces) == 1:
        sh = TopoDS_Shell()
        builder.MakeShell(sh)
        builder.Add(sh, faces[0])
        return [sh]

    sh_main = TopoDS_Shell()
    builder.MakeShell(sh_main)
    for f in faces[:-1]:
        builder.Add(sh_main, f)

    sh_cap = TopoDS_Shell()
    builder.MakeShell(sh_cap)
    builder.Add(sh_cap, faces[-1])

    return [sh_main, sh_cap]


def _run_occ_boolean(op_name: str, base_shape: Any, tool_shape: Any, fuzzy: float) -> Any:
    """Execute one OCC boolean operation with deterministic single-threaded settings."""
    if op_name == "fuse":
        algo = BRepAlgoAPI_Fuse(base_shape, tool_shape)
    elif op_name == "cut":
        algo = BRepAlgoAPI_Cut(base_shape, tool_shape)
    elif op_name == "common":
        algo = BRepAlgoAPI_Common(base_shape, tool_shape)
    else:
        raise ValueError(f"Unsupported boolean op: {op_name!r}")

    if hasattr(algo, "SetRunParallel"):
        algo.SetRunParallel(False)
    if fuzzy > 0.0 and hasattr(algo, "SetFuzzyValue"):
        algo.SetFuzzyValue(float(fuzzy))
        algo.Build()
    elif not algo.IsDone():
        algo.Build()

    if not algo.IsDone():
        raise RuntimeError(f"BRepAlgoAPI_{op_name.capitalize()} did not complete (fuzzy={fuzzy:g})")

    res = algo.Shape()
    if res is None or res.IsNull():
        raise RuntimeError(f"BRepAlgoAPI_{op_name.capitalize()} returned null shape")
    return res


def _try_unify_same_domain(solid: Any, ref_vol: float) -> Any:
    """Optionally unify coplanar/coaxial faces if the solid stays strictly valid."""
    try:
        unifier = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
        unifier.Build()
        cand = _extract_single_solid(unifier.Shape())
        if cand is None:
            return solid
        ok, _fe, u_vol, _reason = _validate_closed_solid(cand)
        if not ok:
            return solid
        if abs(u_vol - ref_vol) > max(1e-3, 1e-4 * max(ref_vol, 1.0)):
            return solid
        return cand
    except Exception:  # noqa: BLE001
        return solid


def stitch_boolean_features(
    base_solid: Any,
    features: Sequence[BooleanFeatureOp],
    *,
    out_stem: str | Path | None = None,
    unify_same_domain: bool = True,
    parametric_handoff: dict[str, Any] | None = None,
) -> BooleanStitchResult:
    """Deterministically apply ordered boolean features onto a valid closed base solid.

    Features are sorted by (priority, original_index) so ties preserve caller order.
    Canonical stage priorities:
      base_solid (0) -> pads_bosses_ribs (10) -> bores_keyways (20) -> chamfers_fillets (30)

    Each step runs through its bounded fuzzy_ladder and validates the result with
    BRepCheck_Analyzer + assess_shape + free_edges == 0 + volume > 0.
    Any feature that fails across all fuzzy tolerances rolls back cleanly to the last
    valid closed TopAbs_SOLID and is quarantined into hybrid_export with
    silent_drops == 0 and any parametric_handoff metadata preserved intact.
    """
    base_ok, base_fe, base_vol, base_reason = _validate_closed_solid(base_solid)
    if not base_ok:
        raise ValueError(
            f"base_solid must be a valid closed TopAbs_SOLID "
            f"(reason={base_reason}, free_edges={base_fe}, volume={base_vol})"
        )

    current_solid = _extract_single_solid(base_solid)
    if current_solid is None:
        raise ValueError("base_solid does not contain a single TopAbs_SOLID")
    current_vol = base_vol

    if parametric_handoff is not None and not isinstance(parametric_handoff, dict):
        raise ValueError("parametric_handoff must be dict or None")
    base_handoff = copy.deepcopy(parametric_handoff) if parametric_handoff is not None else None

    feature_list = list(features)
    for idx, feat in enumerate(feature_list):
        if not isinstance(feat, BooleanFeatureOp):
            raise ValueError(
                f"features[{idx}] must be BooleanFeatureOp, got {type(feat).__name__}"
            )

    ordered: list[tuple[int, BooleanFeatureOp]] = sorted(
        enumerate(feature_list),
        key=lambda pair: (int(pair[1].priority or 0), pair[0]),
    )

    applied_features: list[str] = []
    quarantined_features: list[dict[str, Any]] = []
    step_records: list[BooleanStepRecord] = []
    quarantine_shapes: list[Any] = []
    region_trim_diag: list[dict[str, Any]] = []

    def _record_quarantine(orig_idx: int, feat: BooleanFeatureOp, reason: str, vol_before: float) -> None:
        step_records.append(
            BooleanStepRecord(
                name=feat.name,
                op=feat.op,
                priority=int(feat.priority or 0),
                stage=feat.stage,
                region_id=feat.region_id,
                applied=False,
                fuzzy_used=None,
                volume_before=vol_before,
                volume_after=current_vol,
                free_edges_after=0,
                valid_after=True,
                reason=reason,
            )
        )
        q_entry: dict[str, Any] = {
            "name": feat.name,
            "op": feat.op,
            "region_id": feat.region_id,
            "priority": int(feat.priority or 0),
            "stage": feat.stage,
            "required": feat.required,
            "reason": reason,
        }
        if feat.parametric_handoff is not None:
            q_entry["parametric_handoff"] = copy.deepcopy(feat.parametric_handoff)
        quarantined_features.append(q_entry)
        q_shells = _tool_to_quarantine_shells(feat.tool)
        quarantine_shapes.extend(q_shells)
        q_free = int(sum(_count_free_edges(s) for s in q_shells))
        rid = feat.region_id if feat.region_id is not None else (orig_idx + 1)
        region_trim_diag.append(
            {
                "region": rid,
                "kind": f"boolean_{feat.op}:{feat.name}",
                "issues": ["split_failed", f"boolean_{feat.op}_failed", reason],
                "free_edges_near": q_free,
            }
        )

    for orig_idx, feat in ordered:
        vol_before = current_vol
        tool_ok, tool_reason = _validate_tool_shape(feat.tool)
        if not tool_ok:
            _record_quarantine(orig_idx, feat, tool_reason, vol_before)
            continue

        step_applied = False
        used_fuzzy: float | None = None
        last_reason = "boolean_failed"

        for fuzz in feat.fuzzy_ladder:
            try:
                raw_res = _run_occ_boolean(feat.op, current_solid, feat.tool, fuzz)
            except Exception as exc:  # noqa: BLE001
                last_reason = f"exception:{type(exc).__name__}:{exc}"
                continue

            cand_solid = _extract_single_solid(raw_res)
            if cand_solid is None:
                ok_raw, _fe_raw, _v_raw, r_raw = _validate_closed_solid(raw_res)
                last_reason = f"non_single_solid:{r_raw}" if not ok_raw else "non_single_solid"
                continue

            ok_c, fe_c, vol_c, reason_c = _validate_closed_solid(cand_solid)
            if not ok_c:
                last_reason = f"invalid_result(fuzzy={fuzz:g}):{reason_c}"
                continue

            if unify_same_domain:
                cand_solid = _try_unify_same_domain(cand_solid, vol_c)
                ok_u, fe_u, vol_u, _ = _validate_closed_solid(cand_solid)
                if ok_u:
                    fe_c, vol_c = fe_u, vol_u

            current_solid = cand_solid
            current_vol = vol_c
            step_applied = True
            used_fuzzy = float(fuzz)
            applied_features.append(feat.name)
            step_records.append(
                BooleanStepRecord(
                    name=feat.name,
                    op=feat.op,
                    priority=int(feat.priority or 0),
                    stage=feat.stage,
                    region_id=feat.region_id,
                    applied=True,
                    fuzzy_used=used_fuzzy,
                    volume_before=vol_before,
                    volume_after=vol_c,
                    free_edges_after=fe_c,
                    valid_after=True,
                    reason="ok",
                )
            )
            break

        if not step_applied:
            # Rollback: current_solid stays at the last valid closed TopAbs_SOLID.
            _record_quarantine(orig_idx, feat, last_reason, vol_before)

    final_ok, final_fe, final_vol, _ = _validate_closed_solid(current_solid)
    fallback_triggered = len(quarantined_features) > 0

    if quarantine_shapes:
        hybrid_input = _make_compound([current_solid, *quarantine_shapes])
    else:
        hybrid_input = current_solid

    hyb = hybrid_export(
        hybrid_input,
        out_stem=out_stem,
        region_trim_diag=region_trim_diag if region_trim_diag else None,
    )

    if fallback_triggered:
        reasons_summary = "; ".join(
            f"{q['name']}({q['op']}):{q['reason']}" for q in quarantined_features
        )
        synth_rep: dict[str, Any] = {
            "status": "incomplete",
            "end_reason": "boolean_feature_quarantined",
            "exit_code": 4,
            "failure_detail": {
                "stage": "boolean_cut",
                "message": f"boolean_failure: {reasons_summary}",
            },
            "stages": {
                "build": {
                    "ok": False,
                    "free_edges": final_fe,
                },
                "hybrid_export": hyb,
            },
        }
    else:
        synth_rep = {
            "status": "ok",
            "end_reason": "ok",
            "exit_code": 0,
            "stages": {
                "build": {
                    "ok": bool(final_ok),
                    "free_edges": final_fe,
                },
                "hybrid_export": hyb,
            },
        }

    tax = classify_failure_taxonomy(synth_rep)

    # Preserve optional parametric_handoff intact on result (base + any quarantined feature handoffs)
    q_handoffs = {
        q["name"]: copy.deepcopy(q["parametric_handoff"])
        for q in quarantined_features
        if "parametric_handoff" in q
    }
    result_handoff: dict[str, Any] | None = None
    if base_handoff is not None or q_handoffs:
        result_handoff = copy.deepcopy(base_handoff) if base_handoff is not None else {}
        if q_handoffs:
            result_handoff["quarantined_feature_handoffs"] = q_handoffs

    return BooleanStitchResult(
        shape=current_solid,
        valid_solid=bool(final_ok),
        free_edges=int(final_fe),
        volume=float(final_vol),
        applied_features=applied_features,
        quarantined_features=quarantined_features,
        fallback_triggered=fallback_triggered,
        step_records=step_records,
        hybrid_export=hyb,
        stage3a_taxonomy=tax,
        parametric_handoff=result_handoff,
    )
