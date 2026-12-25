"""Stage 2 (2.1.0) PR 3: typed, idempotent toolkit action contracts.

Wraps MeshSolid's verified building blocks (hygiene inspection, crease-preserving
denoising, bounded SDF/topology healing, candidate building, region quarantine,
bounded tolerance tuning, hybrid STEP export, and OCC solid verification) behind
strict schema validation, deterministic idempotency keys, and JSON-serializable
action telemetry.

Raw input mesh reference is preserved untouched on the session so final deviation
checks in verify_solid always measure against the raw input mesh rather than
a denoised or healed working copy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .crease_denoise import denoise_mesh_crease_preserving
from .hybrid_export import hybrid_export as _hybrid_export
from .manifest import inspect_mesh_hygiene
from .solid_check import assess_shape

ALLOWED_ACTIONS: tuple[str, ...] = (
    "intake_check",
    "remesh_crease",
    "sdf_heal",
    "build_candidate",
    "quarantine_region",
    "tune_tol",
    "hybrid_export",
    "verify_solid",
)

DEFAULT_MIN_TOL = 0.01
DEFAULT_MAX_TOL = 2.0


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _json_canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _mesh_fingerprint(mesh) -> str:
    if mesh is None:
        return "none"
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    h = hashlib.sha256()
    h.update(f"{verts.shape}:{faces.shape}".encode("ascii"))
    if verts.size:
        h.update(np.ascontiguousarray(np.round(verts, 9)).tobytes())
    if faces.size:
        h.update(np.ascontiguousarray(faces).tobytes())
    return h.hexdigest()[:16]


def _shape_volume(shape) -> float | None:
    if shape is None:
        return None
    try:
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        vol = float(props.Mass())
        return round(vol, 6) if math.isfinite(vol) else None
    except Exception:
        return None


def _normalize_and_validate_params(action: str, params: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise ValueError(f"Unknown toolkit action {action!r}; allowed: {list(ALLOWED_ACTIONS)}")
    if params is None:
        raw: dict[str, Any] = {}
    elif isinstance(params, dict):
        raw = dict(params)
    else:
        raise ValueError(f"params for {action!r} must be a dict, got {type(params).__name__}")

    if action == "intake_check":
        extra = set(raw)
        if extra:
            raise ValueError(f"Unexpected params for intake_check: {sorted(extra)}")
        return {}

    if action == "remesh_crease":
        allowed = {"crease_angle_deg", "iterations", "sigma_s", "sigma_r", "max_disp_mm", "lock_boundaries"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for remesh_crease: {sorted(extra)}")
        angle = raw.get("crease_angle_deg", 25.0)
        if not _is_real_number(angle) or not (0.0 < float(angle) < 180.0):
            raise ValueError("crease_angle_deg must be a finite number in (0, 180)")
        iters = raw.get("iterations", 3)
        if not _is_strict_int(iters) or not (0 <= iters <= 50):
            raise ValueError("iterations must be an integer in [0, 50]")
        sigma_s = raw.get("sigma_s", None)
        if sigma_s is not None and (not _is_real_number(sigma_s) or float(sigma_s) <= 0.0):
            raise ValueError("sigma_s must be None or a positive finite number")
        sigma_r = raw.get("sigma_r", 0.25)
        if not _is_real_number(sigma_r) or float(sigma_r) <= 0.0:
            raise ValueError("sigma_r must be a positive finite number")
        max_disp = raw.get("max_disp_mm", None)
        if max_disp is not None and (not _is_real_number(max_disp) or float(max_disp) <= 0.0):
            raise ValueError("max_disp_mm must be None or a positive finite number")
        lock_b = raw.get("lock_boundaries", True)
        if not isinstance(lock_b, bool):
            raise ValueError("lock_boundaries must be a bool")
        return {
            "crease_angle_deg": float(angle),
            "iterations": int(iters),
            "sigma_s": None if sigma_s is None else float(sigma_s),
            "sigma_r": float(sigma_r),
            "max_disp_mm": None if max_disp is None else float(max_disp),
            "lock_boundaries": lock_b,
        }

    if action == "sdf_heal":
        allowed = {"voxel_pitch_mm", "max_holes"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for sdf_heal: {sorted(extra)}")
        pitch = raw.get("voxel_pitch_mm", None)
        if pitch is not None and (not _is_real_number(pitch) or float(pitch) <= 0.0):
            raise ValueError("voxel_pitch_mm must be None or a positive finite number")
        max_holes = raw.get("max_holes", 16)
        if not _is_strict_int(max_holes) or max_holes < 0:
            raise ValueError("max_holes must be a non-negative integer")
        return {
            "voxel_pitch_mm": None if pitch is None else float(pitch),
            "max_holes": int(max_holes),
        }

    if action == "build_candidate":
        allowed = {"tol", "target_region", "strategy", "quarantined_regions"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for build_candidate: {sorted(extra)}")
        tol = raw.get("tol", None)
        if tol is not None and (not _is_real_number(tol) or float(tol) <= 0.0):
            raise ValueError("tol must be None or a positive finite number")
        target_region = raw.get("target_region", None)
        if target_region is not None and (not _is_strict_int(target_region) or target_region < 0):
            raise ValueError("target_region must be None or a non-negative integer")
        strategy = raw.get("strategy", "default")
        if not isinstance(strategy, str) or not strategy.strip():
            raise ValueError("strategy must be a non-empty string")
        q_regs = raw.get("quarantined_regions", None)
        if q_regs is not None:
            if not isinstance(q_regs, (list, tuple, set)) or not all(_is_strict_int(r) and r >= 0 for r in q_regs):
                raise ValueError("quarantined_regions must be a sequence of non-negative integers")
            q_regs = sorted({int(r) for r in q_regs})
        return {
            "tol": None if tol is None else float(tol),
            "target_region": target_region,
            "strategy": strategy.strip(),
            "quarantined_regions": q_regs,
        }

    if action == "quarantine_region":
        allowed = {"region_id", "reason"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for quarantine_region: {sorted(extra)}")
        if "region_id" not in raw:
            raise ValueError("quarantine_region requires region_id")
        rid = raw["region_id"]
        if not _is_strict_int(rid) or rid < 0:
            raise ValueError("region_id must be a non-negative integer")
        reason = raw.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        return {"region_id": int(rid), "reason": reason.strip()}

    if action == "tune_tol":
        allowed = {"tol", "factor", "min_tol", "max_tol"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for tune_tol: {sorted(extra)}")
        has_tol = "tol" in raw and raw["tol"] is not None
        has_factor = "factor" in raw and raw["factor"] is not None
        if has_tol == has_factor:
            raise ValueError("tune_tol requires exactly one of tol or factor")
        min_tol = raw.get("min_tol", DEFAULT_MIN_TOL)
        max_tol = raw.get("max_tol", DEFAULT_MAX_TOL)
        if not _is_real_number(min_tol) or float(min_tol) <= 0.0:
            raise ValueError("min_tol must be a positive finite number")
        if not _is_real_number(max_tol) or float(max_tol) < float(min_tol):
            raise ValueError("max_tol must be a finite number >= min_tol")
        if has_tol:
            tol_v = raw["tol"]
            if not _is_real_number(tol_v) or float(tol_v) <= 0.0:
                raise ValueError("tol must be a positive finite number")
            return {
                "tol": float(tol_v),
                "factor": None,
                "min_tol": float(min_tol),
                "max_tol": float(max_tol),
            }
        fac_v = raw["factor"]
        if not _is_real_number(fac_v) or float(fac_v) <= 0.0:
            raise ValueError("factor must be a positive finite number")
        return {
            "tol": None,
            "factor": float(fac_v),
            "min_tol": float(min_tol),
            "max_tol": float(max_tol),
        }

    if action == "hybrid_export":
        allowed = {
            "out_stem",
            "bspline_routing",
            "near_threshold_candidates",
            "region_trim_diag",
            "free_edges_near_regions",
        }
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for hybrid_export: {sorted(extra)}")
        out_stem = raw.get("out_stem", None)
        if out_stem is not None and not isinstance(out_stem, (str, Path)):
            raise ValueError("out_stem must be None, str, or Path")
        for list_key in ("bspline_routing", "near_threshold_candidates", "region_trim_diag"):
            v = raw.get(list_key, None)
            if v is not None and not isinstance(v, list):
                raise ValueError(f"{list_key} must be None or a list")
        fenr = raw.get("free_edges_near_regions", None)
        if fenr is not None and not isinstance(fenr, dict):
            raise ValueError("free_edges_near_regions must be None or a dict")
        return {
            "out_stem": None if out_stem is None else str(out_stem),
            "bspline_routing": raw.get("bspline_routing", None),
            "near_threshold_candidates": raw.get("near_threshold_candidates", None),
            "region_trim_diag": raw.get("region_trim_diag", None),
            "free_edges_near_regions": fenr,
        }

    if action == "verify_solid":
        allowed = {"check_deviation", "n_samples", "max_rms_mm", "max_p95_mm"}
        extra = set(raw) - allowed
        if extra:
            raise ValueError(f"Unexpected params for verify_solid: {sorted(extra)}")
        check_dev = raw.get("check_deviation", False)
        if not isinstance(check_dev, bool):
            raise ValueError("check_deviation must be a bool")
        n_samples = raw.get("n_samples", 5000)
        if not _is_strict_int(n_samples) or n_samples < 100:
            raise ValueError("n_samples must be an integer >= 100")
        for gate_k in ("max_rms_mm", "max_p95_mm"):
            gv = raw.get(gate_k, None)
            if gv is not None and (not _is_real_number(gv) or float(gv) <= 0.0):
                raise ValueError(f"{gate_k} must be None or a positive finite number")
        return {
            "check_deviation": check_dev,
            "n_samples": int(n_samples),
            "max_rms_mm": None if raw.get("max_rms_mm") is None else float(raw["max_rms_mm"]),
            "max_p95_mm": None if raw.get("max_p95_mm") is None else float(raw["max_p95_mm"]),
        }

    raise ValueError(f"Unhandled action {action!r}")


@dataclass(frozen=True)
class ActionRequest:
    """Typed, validated toolkit action request."""

    action: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized = _normalize_and_validate_params(self.action, self.params)
        object.__setattr__(self, "params", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "params": dict(self.params)}


@dataclass(frozen=True)
class ActionResult:
    """JSON-serializable result emitted by every toolkit action."""

    action: str
    params: dict[str, Any]
    idempotency_key: str
    idempotent_replay: bool
    ok: bool
    reason: str
    metrics_before: dict[str, Any]
    metrics_after: dict[str, Any]
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "params": self.params,
            "idempotency_key": self.idempotency_key,
            "idempotent_replay": self.idempotent_replay,
            "ok": self.ok,
            "reason": self.reason,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "data": self.data,
        }


class ToolkitSession:
    """Stateful, deterministic execution session for MeshSolid toolkit actions.

    Preserves raw_mesh separately from working_mesh so denoising/healing
    never alters the deviation ground truth used by verify_solid.
    """

    def __init__(
        self,
        *,
        mesh=None,
        shape=None,
        tol: float = 0.1,
        min_tol: float = DEFAULT_MIN_TOL,
        max_tol: float = DEFAULT_MAX_TOL,
        builder: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        if not _is_real_number(min_tol) or float(min_tol) <= 0.0:
            raise ValueError("min_tol must be a positive finite number")
        if not _is_real_number(max_tol) or float(max_tol) < float(min_tol):
            raise ValueError("max_tol must be >= min_tol")
        if not _is_real_number(tol) or float(tol) <= 0.0:
            raise ValueError("tol must be a positive finite number")

        self.raw_mesh = mesh.copy() if mesh is not None else None
        self.working_mesh = mesh.copy() if mesh is not None else None
        self.current_shape = shape
        self.min_tol = float(min_tol)
        self.max_tol = float(max_tol)
        self.tol = min(max(float(tol), self.min_tol), self.max_tol)
        self.builder = builder

        self.quarantined_regions: dict[int, str] = {}
        self.last_hygiene: dict[str, Any] | None = None
        self.last_build_metrics: dict[str, Any] = {}
        self._shape_rev: int = 0
        self._cache: dict[str, ActionResult] = {}
        self._action_log: list[dict[str, Any]] = []

    @property
    def action_log(self) -> list[dict[str, Any]]:
        return list(self._action_log)

    def state_fingerprint(self) -> str:
        payload = {
            "working_mesh": _mesh_fingerprint(self.working_mesh),
            "tol": round(self.tol, 9),
            "quarantined_regions": {str(k): v for k, v in sorted(self.quarantined_regions.items())},
            "shape_rev": self._shape_rev,
            "has_shape": self.current_shape is not None,
        }
        return hashlib.sha256(_json_canonical(payload).encode("utf-8")).hexdigest()[:20]

    def _compute_key(self, action: str, params: dict[str, Any], state_fp: str) -> str:
        payload = {"action": action, "params": params, "state_fingerprint": state_fp}
        return hashlib.sha256(_json_canonical(payload).encode("utf-8")).hexdigest()[:24]

    def _snapshot_metrics(self) -> dict[str, Any]:
        return {
            "tol": round(self.tol, 6),
            "quarantined_count": len(self.quarantined_regions),
            "quarantined_regions": sorted(self.quarantined_regions.keys()),
            "has_shape": self.current_shape is not None,
            "free_edges": self.last_build_metrics.get("free_edges"),
            "build_ok": self.last_build_metrics.get("ok"),
            "working_mesh_fp": _mesh_fingerprint(self.working_mesh),
        }

    def execute(self, request: ActionRequest | str, params: dict[str, Any] | None = None) -> ActionResult:
        """Validate, check idempotency, execute action, and record JSON log entry."""
        if isinstance(request, str):
            req = ActionRequest(action=request, params=params or {})
        elif isinstance(request, ActionRequest):
            if params is not None:
                raise ValueError("Do not pass params separately when request is already an ActionRequest")
            req = request
        else:
            raise ValueError(f"request must be ActionRequest or str, got {type(request).__name__}")

        pre_fp = self.state_fingerprint()
        pre_key = self._compute_key(req.action, req.params, pre_fp)

        cached = self._cache.get(pre_key)
        if cached is not None:
            replay = ActionResult(
                action=cached.action,
                params=dict(cached.params),
                idempotency_key=cached.idempotency_key,
                idempotent_replay=True,
                ok=cached.ok,
                reason=cached.reason,
                metrics_before=self._snapshot_metrics(),
                metrics_after=self._snapshot_metrics(),
                data=dict(cached.data),
            )
            self._action_log.append(replay.to_dict())
            return replay

        metrics_before = self._snapshot_metrics()
        ok, reason, data = self._dispatch(req.action, req.params)
        metrics_after = self._snapshot_metrics()

        result = ActionResult(
            action=req.action,
            params=dict(req.params),
            idempotency_key=pre_key,
            idempotent_replay=False,
            ok=ok,
            reason=reason,
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            data=data,
        )

        # Cache under both pre-state and post-state fingerprints so an immediate
        # repeat of the same action on the resulting state replays idempotently
        # without double-mutating state, while a later state change re-executes.
        post_fp = self.state_fingerprint()
        post_key = self._compute_key(req.action, req.params, post_fp)
        self._cache[pre_key] = result
        self._cache[post_key] = result
        self._action_log.append(result.to_dict())
        return result

    def _dispatch(self, action: str, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        if action == "intake_check":
            return self._act_intake_check()
        if action == "remesh_crease":
            return self._act_remesh_crease(params)
        if action == "sdf_heal":
            return self._act_sdf_heal(params)
        if action == "build_candidate":
            return self._act_build_candidate(params)
        if action == "quarantine_region":
            return self._act_quarantine_region(params)
        if action == "tune_tol":
            return self._act_tune_tol(params)
        if action == "hybrid_export":
            return self._act_hybrid_export(params)
        if action == "verify_solid":
            return self._act_verify_solid(params)
        raise ValueError(f"Unknown toolkit action {action!r}")

    def _act_intake_check(self) -> tuple[bool, str, dict[str, Any]]:
        if self.working_mesh is None:
            return False, "no_mesh_loaded", {}
        hygiene = inspect_mesh_hygiene(self.working_mesh)
        self.last_hygiene = hygiene
        status = str(hygiene.get("hygiene_status", "unknown"))
        return True, f"hygiene_{status}", {"hygiene": hygiene}

    def _act_remesh_crease(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        if self.working_mesh is None:
            return False, "no_mesh_loaded", {}
        denoised, diag = denoise_mesh_crease_preserving(
            self.working_mesh,
            crease_angle_deg=params["crease_angle_deg"],
            iterations=params["iterations"],
            sigma_s=params["sigma_s"],
            sigma_r=params["sigma_r"],
            max_disp_mm=params["max_disp_mm"],
            lock_boundaries=params["lock_boundaries"],
        )
        self.working_mesh = denoised
        return (
            bool(diag.get("applied", False)),
            str(diag.get("reason", "applied")),
            {"diag": diag, "raw_mesh_preserved": self.raw_mesh is not None},
        )

    def _act_sdf_heal(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        if self.working_mesh is None:
            return False, "no_mesh_loaded", {}
        hygiene_before = inspect_mesh_hygiene(self.working_mesh)
        is_wt = bool(hygiene_before.get("is_watertight"))
        open_e = int(hygiene_before.get("open_boundary_edges", 0))
        nm_e = int(hygiene_before.get("non_manifold_edges", 0))
        if is_wt and open_e == 0 and nm_e == 0:
            return True, "not_needed", {
                "status": "not_needed",
                "open_boundary_edges_before": 0,
                "open_boundary_edges_after": 0,
                "non_manifold_edges_before": 0,
                "non_manifold_edges_after": 0,
                "raw_mesh_preserved": self.raw_mesh is not None,
            }

        if nm_e == 0 and open_e > 0:
            candidate = self.working_mesh.copy()
            try:
                import trimesh.repair as _tr_repair

                _tr_repair.fill_holes(candidate)
            except Exception:
                pass
            hygiene_after = inspect_mesh_hygiene(candidate)
            open_after = int(hygiene_after.get("open_boundary_edges", open_e))
            nm_after = int(hygiene_after.get("non_manifold_edges", nm_e))
            if bool(hygiene_after.get("is_watertight")) and open_after == 0 and nm_after == 0:
                self.working_mesh = candidate
                return True, "healed_watertight", {
                    "status": "healed_watertight",
                    "open_boundary_edges_before": open_e,
                    "open_boundary_edges_after": open_after,
                    "non_manifold_edges_before": nm_e,
                    "non_manifold_edges_after": nm_after,
                    "raw_mesh_preserved": self.raw_mesh is not None,
                }

        return False, "unavailable", {
            "status": "unavailable",
            "detail": "narrow-band SDF closure unavailable for open/non-manifold mesh without fabricating geometry",
            "open_boundary_edges_before": open_e,
            "open_boundary_edges_after": open_e,
            "non_manifold_edges_before": nm_e,
            "non_manifold_edges_after": nm_e,
            "voxel_pitch_mm": params["voxel_pitch_mm"],
            "raw_mesh_preserved": self.raw_mesh is not None,
        }

    def _act_build_candidate(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        if self.builder is None:
            return False, "no_builder_configured", {}
        tol_used = float(params["tol"]) if params["tol"] is not None else self.tol
        q_regs = (
            list(params["quarantined_regions"])
            if params["quarantined_regions"] is not None
            else sorted(self.quarantined_regions.keys())
        )
        raw_out = self.builder(
            mesh=self.working_mesh,
            raw_mesh=self.raw_mesh,
            tol=tol_used,
            quarantined_regions=q_regs,
            target_region=params["target_region"],
            strategy=params["strategy"],
        )
        if not isinstance(raw_out, dict):
            raise ValueError("builder callback must return a dict")

        ok = bool(raw_out.get("ok", False))
        free_edges_raw = raw_out.get("free_edges")
        free_edges = None if free_edges_raw is None else int(free_edges_raw)
        rwp = [int(r) for r in (raw_out.get("regions_without_piece") or [])]
        shape = raw_out.get("shape")
        if shape is not None:
            self.current_shape = shape
            self._shape_rev += 1

        self.last_build_metrics = {
            "ok": ok,
            "free_edges": free_edges,
            "regions_without_piece": rwp,
            "tol": round(tol_used, 6),
            "strategy": params["strategy"],
            "target_region": params["target_region"],
            "quarantined_regions": q_regs,
        }
        reason = "candidate_valid" if (ok and (free_edges == 0 or free_edges is None)) else "candidate_open_or_failed"
        return ok, reason, {
            **self.last_build_metrics,
            "has_shape": self.current_shape is not None,
        }

    def _act_quarantine_region(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        rid = int(params["region_id"])
        reason = str(params["reason"])
        already = self.quarantined_regions.get(rid) == reason
        self.quarantined_regions[rid] = reason
        return True, ("already_quarantined" if already else "quarantined"), {
            "region_id": rid,
            "quarantine_reason": reason,
            "quarantined_regions": {str(k): v for k, v in sorted(self.quarantined_regions.items())},
        }

    def _act_tune_tol(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        min_t = max(self.min_tol, float(params["min_tol"]))
        max_t = min(self.max_tol, float(params["max_tol"]))
        if max_t < min_t:
            raise ValueError(f"Effective tolerance bounds empty: min_tol={min_t} > max_tol={max_t}")
        tol_before = self.tol
        requested = float(params["tol"]) if params["tol"] is not None else tol_before * float(params["factor"])
        clamped_tol = min(max(requested, min_t), max_t)
        clamped = not math.isclose(requested, clamped_tol, rel_tol=1e-12, abs_tol=1e-12)
        self.tol = clamped_tol
        return True, ("tol_clamped" if clamped else "tol_updated"), {
            "tol_before": round(tol_before, 6),
            "requested_tol": round(requested, 6),
            "tol_after": round(clamped_tol, 6),
            "clamped": clamped,
            "min_tol": round(min_t, 6),
            "max_tol": round(max_t, 6),
        }

    def _act_hybrid_export(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        if self.current_shape is None:
            return False, "no_shape_available", {}
        report = _hybrid_export(
            self.current_shape,
            out_stem=params["out_stem"],
            bspline_routing=params["bspline_routing"],
            near_threshold_candidates=params["near_threshold_candidates"],
            region_trim_diag=params["region_trim_diag"],
            free_edges_near_regions=params["free_edges_near_regions"],
        )
        silent_drops = int(report.get("silent_drops", -1))
        if silent_drops != 0:
            raise RuntimeError(f"hybrid_export accounting invariant violated: silent_drops={silent_drops}")
        ok = report.get("status") in ("solids_only", "hybrid_partial", "quarantined_only")
        return ok, f"hybrid_export_{report.get('status', 'unknown')}", {
            "hybrid_export": report,
            "session_quarantined_regions": {str(k): v for k, v in sorted(self.quarantined_regions.items())},
        }

    def _act_verify_solid(self, params: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        if self.current_shape is None:
            return False, "no_shape_available", {}
        solid = assess_shape(self.current_shape)
        volume = _shape_volume(self.current_shape)
        valid = bool(solid.get("valid_solid")) and (volume is None or volume > 0.0)

        dev_summary: dict[str, Any] | None = None
        dev_ok = True
        if params["check_deviation"]:
            if self.raw_mesh is None:
                return False, "no_raw_mesh_for_deviation", {"solid_check": solid, "volume": volume}
            from .deviation import deviation as _compute_deviation

            dev, *_ = _compute_deviation(self.raw_mesh, self.current_shape, n_samples=params["n_samples"])
            m2s = dev.get("mesh_to_solid") or {}
            rms = m2s.get("rms")
            p95 = m2s.get("p95")
            dev_summary = {
                "deviation_reference": "raw_input_mesh",
                "rms_mm": None if rms is None else round(float(rms), 6),
                "p95_mm": None if p95 is None else round(float(p95), 6),
            }
            if params["max_rms_mm"] is not None and rms is not None and float(rms) > params["max_rms_mm"]:
                dev_ok = False
            if params["max_p95_mm"] is not None and p95 is not None and float(p95) > params["max_p95_mm"]:
                dev_ok = False

        ok = bool(valid and dev_ok)
        if not valid:
            reason = "invalid_solid"
        elif not dev_ok:
            reason = "deviation_gate_failed"
        else:
            reason = "verified_solid"
        return ok, reason, {
            "solid_check": solid,
            "volume": volume,
            "deviation": dev_summary,
        }
