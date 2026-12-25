"""Stage 3C (2.1.0): Parametric OCC spur/helical gear solid builder with
root-fillet transitions, bore/keyway cutouts, and hybrid_export quarantine fallback.

Constructs closed, BRepCheck_Analyzer-valid TopAbs_SOLID gear bodies (free_edges == 0)
from extracted or specified gear parameters (including gear_gate parametric_handoff
payloads), with zero post-fit smoothing passes and zero silent drops.

Deterministic feature build order:
    gear_body -> bore_cut -> keyway_cut

If a tooth profile, helical loft, or bore/keyway boolean fails (or produces an invalid /
open shape), the builder preserves the last valid closed TopAbs_SOLID (or closed gear
blank), routes the failed feature zone into meshsolid.hybrid_export.hybrid_export with
silent_drops == 0, and preserves parametric_handoff metadata verbatim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import occ_util as U
from .hybrid_export import _count_free_edges, _make_compound, hybrid_export
from .solid_check import assess_shape

GEAR_BUILDER_SCHEMA_VERSION = "2.1.0-gear-builder-v1"

GEAR_BUILD_ORDER: tuple[str, ...] = (
    "gear_body",
    "bore_cut",
    "keyway_cut",
)


def _inv(alpha_rad: float) -> float:
    """Involute function inv(alpha) = tan(alpha) - alpha."""
    return math.tan(alpha_rad) - alpha_rad


def _float_or_none(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _int_or_none(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class GearSolidSpec:
    """Typed parameter contract for parametric spur and helical gear solids."""

    tooth_count: int
    module_mm: float
    pressure_angle_deg: float = 20.0
    face_width_mm: float = 10.0
    helix_angle_deg: float = 0.0
    hand: str = "right"
    root_fillet_radius_mm: float | None = None
    bore_diameter_mm: float = 0.0
    keyway_width_mm: float = 0.0
    keyway_depth_mm: float = 0.0
    profile_shift: float = 0.0
    min_wall_mm: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.tooth_count, (int, np.integer)) or int(self.tooth_count) < 6:
            raise ValueError(f"tooth_count must be an integer >= 6, got {self.tooth_count!r}")
        if not math.isfinite(self.module_mm) or self.module_mm <= 0.0:
            raise ValueError(f"module_mm must be finite and > 0, got {self.module_mm!r}")
        if not math.isfinite(self.pressure_angle_deg) or not (10.0 <= self.pressure_angle_deg <= 35.0):
            raise ValueError(
                f"pressure_angle_deg must be in [10.0, 35.0], got {self.pressure_angle_deg!r}"
            )
        if not math.isfinite(self.face_width_mm) or self.face_width_mm <= 0.0:
            raise ValueError(f"face_width_mm must be finite and > 0, got {self.face_width_mm!r}")
        if not math.isfinite(self.helix_angle_deg) or not (0.0 <= self.helix_angle_deg <= 45.0):
            raise ValueError(
                f"helix_angle_deg must be in [0.0, 45.0], got {self.helix_angle_deg!r}"
            )
        hand_norm = str(self.hand).strip().lower()
        if hand_norm not in {"right", "left", "spur"}:
            raise ValueError(f"hand must be 'right', 'left', or 'spur', got {self.hand!r}")
        object.__setattr__(self, "tooth_count", int(self.tooth_count))
        object.__setattr__(self, "hand", hand_norm)
        if self.helix_angle_deg > 1e-6 and hand_norm == "spur":
            raise ValueError("helical gear (helix_angle_deg > 0) requires hand='right' or 'left'")
        if self.root_fillet_radius_mm is not None:
            if not math.isfinite(self.root_fillet_radius_mm) or self.root_fillet_radius_mm < 0.0:
                raise ValueError(
                    f"root_fillet_radius_mm must be finite and >= 0, got {self.root_fillet_radius_mm!r}"
                )
        if not math.isfinite(self.bore_diameter_mm) or self.bore_diameter_mm < 0.0:
            raise ValueError(
                f"bore_diameter_mm must be finite and >= 0, got {self.bore_diameter_mm!r}"
            )
        if not math.isfinite(self.keyway_width_mm) or self.keyway_width_mm < 0.0:
            raise ValueError(
                f"keyway_width_mm must be finite and >= 0, got {self.keyway_width_mm!r}"
            )
        if not math.isfinite(self.keyway_depth_mm) or self.keyway_depth_mm < 0.0:
            raise ValueError(
                f"keyway_depth_mm must be finite and >= 0, got {self.keyway_depth_mm!r}"
            )
        if not math.isfinite(self.profile_shift) or not (-0.6 <= self.profile_shift <= 0.8):
            raise ValueError(f"profile_shift must be in [-0.6, 0.8], got {self.profile_shift!r}")
        if not math.isfinite(self.min_wall_mm) or self.min_wall_mm <= 0.0:
            raise ValueError(f"min_wall_mm must be > 0, got {self.min_wall_mm!r}")

    @property
    def is_helical(self) -> bool:
        return self.helix_angle_deg > 1e-6

    @property
    def twist_sign(self) -> float:
        if not self.is_helical:
            return 0.0
        return 1.0 if self.hand == "right" else -1.0

    @property
    def helix_angle_rad(self) -> float:
        return math.radians(self.helix_angle_deg)

    @property
    def transverse_module_mm(self) -> float:
        return self.module_mm / math.cos(self.helix_angle_rad)

    @property
    def transverse_pressure_angle_rad(self) -> float:
        alpha_n = math.radians(self.pressure_angle_deg)
        return math.atan(math.tan(alpha_n) / math.cos(self.helix_angle_rad))

    @property
    def pitch_diameter_mm(self) -> float:
        return float(self.tooth_count) * self.transverse_module_mm

    @property
    def base_diameter_mm(self) -> float:
        return self.pitch_diameter_mm * math.cos(self.transverse_pressure_angle_rad)

    @property
    def addendum_mm(self) -> float:
        return (1.0 + self.profile_shift) * self.module_mm

    @property
    def dedendum_mm(self) -> float:
        return (1.25 - self.profile_shift) * self.module_mm

    @property
    def tip_diameter_mm(self) -> float:
        return self.pitch_diameter_mm + 2.0 * self.addendum_mm

    @property
    def root_diameter_mm(self) -> float:
        return self.pitch_diameter_mm - 2.0 * self.dedendum_mm

    @property
    def requested_root_fillet_radius_mm(self) -> float:
        if self.root_fillet_radius_mm is not None:
            return float(self.root_fillet_radius_mm)
        return 0.3 * self.module_mm

    @classmethod
    def from_parametric_handoff(
        cls,
        handoff: dict[str, Any],
        **overrides: Any,
    ) -> GearSolidSpec:
        """Construct a GearSolidSpec directly from a gear_gate parametric_handoff dict
        (or a full evaluate_gear_gate report containing 'parametric_handoff')."""
        if not isinstance(handoff, dict):
            raise TypeError(f"handoff must be a dict, got {type(handoff).__name__}")
        src = (
            handoff["parametric_handoff"]
            if isinstance(handoff.get("parametric_handoff"), dict)
            else handoff
        )

        tooth_count = _int_or_none(overrides.get("tooth_count", src.get("tooth_count")))
        if tooth_count is None:
            raise ValueError("parametric_handoff is missing required 'tooth_count'")

        module_mm = _float_or_none(overrides.get("module_mm", src.get("module_mm")))
        pitch_d = _float_or_none(src.get("pitch_diameter_mm"))
        if module_mm is None:
            if pitch_d is not None and tooth_count > 0:
                module_mm = pitch_d / float(tooth_count)
            else:
                raise ValueError("parametric_handoff must provide 'module_mm' or 'pitch_diameter_mm'")

        pressure_angle_deg = _float_or_none(
            overrides.get("pressure_angle_deg", src.get("pressure_angle_deg"))
        )
        if pressure_angle_deg is None:
            pressure_angle_deg = 20.0

        face_width_mm = _float_or_none(
            overrides.get("face_width_mm", src.get("face_width_mm"))
        )
        if face_width_mm is None:
            face_width_mm = 10.0

        raw_hand = overrides.get("hand", src.get("hand"))
        hand_str = str(raw_hand).strip().lower() if isinstance(raw_hand, str) and raw_hand.strip() else None

        helix_angle_deg = _float_or_none(
            overrides.get("helix_angle_deg", src.get("helix_angle_deg"))
        )
        if helix_angle_deg is None:
            # Infer helix angle from d = Z * m_n / cos(beta) when hand is helical
            if (
                pitch_d is not None
                and pitch_d > tooth_count * module_mm * 1.0005
                and hand_str != "spur"
            ):
                cos_b = max(1e-6, min(1.0, (tooth_count * module_mm) / pitch_d))
                helix_angle_deg = math.degrees(math.acos(cos_b))
            else:
                helix_angle_deg = 0.0

        if hand_str is None:
            hand_str = "right" if helix_angle_deg > 1e-6 else "spur"
        elif helix_angle_deg > 1e-6 and hand_str == "spur":
            hand_str = "right"

        root_fillet = _float_or_none(
            overrides.get("root_fillet_radius_mm", src.get("root_fillet_radius_mm"))
        )
        bore_d = _float_or_none(
            overrides.get("bore_diameter_mm", src.get("bore_diameter_mm"))
        )
        kw_w = _float_or_none(
            overrides.get("keyway_width_mm", src.get("keyway_width_mm"))
        )
        kw_d = _float_or_none(
            overrides.get("keyway_depth_mm", src.get("keyway_depth_mm"))
        )
        p_shift = _float_or_none(
            overrides.get("profile_shift", src.get("profile_shift"))
        )
        min_wall = _float_or_none(overrides.get("min_wall_mm"))

        return cls(
            tooth_count=tooth_count,
            module_mm=module_mm,
            pressure_angle_deg=pressure_angle_deg,
            face_width_mm=face_width_mm,
            helix_angle_deg=helix_angle_deg,
            hand=hand_str,
            root_fillet_radius_mm=root_fillet,
            bore_diameter_mm=0.0 if bore_d is None else bore_d,
            keyway_width_mm=0.0 if kw_w is None else kw_w,
            keyway_depth_mm=0.0 if kw_d is None else kw_d,
            profile_shift=0.0 if p_shift is None else p_shift,
            min_wall_mm=0.5 if min_wall is None else min_wall,
        )

    def to_parametric_handoff(
        self,
        *,
        required: bool = False,
        reason: str = "built_solid",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize gear parameters in the standard parametric_handoff contract."""
        payload: dict[str, Any] = {
            "required": bool(required),
            "reason": str(reason),
            "tooth_count": int(self.tooth_count),
            "module_mm": round(float(self.module_mm), 6),
            "pitch_diameter_mm": round(float(self.pitch_diameter_mm), 6),
            "bore_diameter_mm": round(float(self.bore_diameter_mm), 6),
            "pressure_angle_deg": round(float(self.pressure_angle_deg), 6),
            "helix_angle_deg": round(float(self.helix_angle_deg), 6),
            "hand": str(self.hand),
            "face_width_mm": round(float(self.face_width_mm), 6),
            "root_fillet_radius_mm": round(float(self.requested_root_fillet_radius_mm), 6),
            "keyway_width_mm": round(float(self.keyway_width_mm), 6),
            "keyway_depth_mm": round(float(self.keyway_depth_mm), 6),
            "profile_shift": round(float(self.profile_shift), 6),
        }
        if extra:
            for k, v in extra.items():
                if k not in payload:
                    payload[k] = v
        return payload


@dataclass
class GearSolidResult:
    """Output of build_gear_solid with topology validation and quarantine accounting."""

    shape: Any
    valid_solid: bool
    free_edges: int
    volume: float
    pitch_diameter_mm: float
    tip_diameter_mm: float
    root_diameter_mm: float
    fallback_triggered: bool
    fallback_reason: str | None
    hybrid_export: dict[str, Any]
    parametric_handoff: dict[str, Any]
    feature_order: list[str]
    profile_area_mm2: float = 0.0
    effective_root_fillet_radius_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": GEAR_BUILDER_SCHEMA_VERSION,
            "valid_solid": bool(self.valid_solid),
            "free_edges": int(self.free_edges),
            "volume": round(float(self.volume), 6),
            "pitch_diameter_mm": round(float(self.pitch_diameter_mm), 6),
            "tip_diameter_mm": round(float(self.tip_diameter_mm), 6),
            "root_diameter_mm": round(float(self.root_diameter_mm), 6),
            "profile_area_mm2": round(float(self.profile_area_mm2), 6),
            "effective_root_fillet_radius_mm": round(float(self.effective_root_fillet_radius_mm), 6),
            "fallback_triggered": bool(self.fallback_triggered),
            "fallback_reason": self.fallback_reason,
            "hybrid_export": dict(self.hybrid_export),
            "parametric_handoff": dict(self.parametric_handoff),
            "feature_order": list(self.feature_order),
        }


# ---------------------------------------------------------------------------
# 2D involute tooth-profile geometry & OCC wire construction
# ---------------------------------------------------------------------------

def _tooth_profile_geometry(spec: GearSolidSpec, n_flank: int = 9) -> dict[str, Any]:
    """Compute exact polar geometry for one symmetric tooth centered at theta = 0.

    Returns radii, angles, effective clamped root-fillet radius, and exact
    flank/fillet/tip/root point lists in counter-clockwise order from
    theta = -pitch_ang/2 to +pitch_ang/2.
    """
    z = spec.tooth_count
    m_n = spec.module_mm
    alpha_t = spec.transverse_pressure_angle_rad
    r_p = 0.5 * spec.pitch_diameter_mm
    r_b = 0.5 * spec.base_diameter_mm
    r_a = 0.5 * spec.tip_diameter_mm
    r_f = 0.5 * spec.root_diameter_mm

    if r_f <= 0.1 * m_n:
        raise ValueError(
            f"root radius ({r_f:.4f} mm) is non-positive for Z={z}, m={m_n}"
        )

    pitch_ang = 2.0 * math.pi / float(z)
    half_pitch = 0.5 * pitch_ang

    # Half tooth angular thickness at pitch circle
    psi_p = (0.5 * math.pi + 2.0 * spec.profile_shift * math.tan(alpha_t)) / float(z)
    inv_alpha_t = _inv(alpha_t)

    def theta_involute(r: float) -> float:
        if r <= r_b:
            return psi_p + inv_alpha_t
        cos_a = max(-1.0, min(1.0, r_b / r))
        a = math.acos(cos_a)
        return psi_p + inv_alpha_t - _inv(a)

    # Guard against pointed tooth tip (clamp tip radius slightly if needed)
    min_tip_ang = max(1e-3, 0.005 * pitch_ang)
    if theta_involute(r_a) < min_tip_ang:
        lo, hi = r_p, r_a
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if theta_involute(mid) > min_tip_ang:
                lo = mid
            else:
                hi = mid
        r_a = lo

    # Involute flank start radius
    r_inv_start = max(r_b, r_f + 0.08 * m_n)
    if r_inv_start >= r_a - 0.05 * m_n:
        r_inv_start = r_f + 0.25 * (r_a - r_f)
    theta_start = theta_involute(r_inv_start)
    theta_tip = theta_involute(r_a)

    # Clamp root fillet radius so it never crosses valley midpoint or inv_start
    gap_ang = half_pitch - theta_start
    if gap_ang <= 2e-3:
        r_fil = 0.0
    else:
        max_sin = math.sin(0.88 * gap_ang)
        r_fil_gap_max = r_f * max_sin / max(1e-6, 1.0 - max_sin)
        r_fil_rad_max = max(0.0, (r_inv_start * r_inv_start - r_f * r_f) / (2.0 * r_f))
        r_fil_max = min(r_fil_gap_max, 0.92 * r_fil_rad_max)
        r_fil = max(0.0, min(spec.requested_root_fillet_radius_mm, r_fil_max))

    if r_fil > 1e-4:
        r_c = r_f + r_fil
        delta_c = math.asin(max(-1.0, min(1.0, r_fil / r_c)))
        theta_root_tan = theta_start + delta_c
        r_ray_tan = math.sqrt(max(r_f * r_f, r_c * r_c - r_fil * r_fil))
    else:
        r_fil = 0.0
        delta_c = 0.0
        theta_root_tan = theta_start
        r_ray_tan = r_f

    # Sample right involute flank from r_inv_start to r_a
    rs_flank = np.linspace(r_inv_start, r_a, max(5, int(n_flank)))
    right_flank = [
        (float(r * math.cos(theta_involute(float(r)))),
         float(r * math.sin(theta_involute(float(r)))))
        for r in rs_flank
    ]
    left_flank = [(x, -y) for (x, y) in right_flank]

    return {
        "r_p": r_p,
        "r_b": r_b,
        "r_a": r_a,
        "r_f": r_f,
        "pitch_ang": pitch_ang,
        "half_pitch": half_pitch,
        "r_inv_start": r_inv_start,
        "theta_start": theta_start,
        "theta_tip": theta_tip,
        "r_fil": r_fil,
        "theta_root_tan": theta_root_tan,
        "r_ray_tan": r_ray_tan,
        "left_flank": left_flank,
        "right_flank": right_flank,
    }


def _rot2(pt: tuple[float, float], ang: float) -> tuple[float, float]:
    c, s = math.cos(ang), math.sin(ang)
    return (c * pt[0] - s * pt[1], s * pt[0] + c * pt[1])


def _p3(xy: tuple[float, float], z: float = 0.0):
    from OCP.gp import gp_Pnt
    return gp_Pnt(float(xy[0]), float(xy[1]), float(z))


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _make_arc_edge(
    p_start: tuple[float, float],
    p_mid: tuple[float, float],
    p_end: tuple[float, float],
    z: float = 0.0,
):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GC import GC_MakeArcOfCircle

    arc = GC_MakeArcOfCircle(_p3(p_start, z), _p3(p_mid, z), _p3(p_end, z))
    if not arc.IsDone():
        return BRepBuilderAPI_MakeEdge(_p3(p_start, z), _p3(p_end, z)).Edge()
    return BRepBuilderAPI_MakeEdge(arc.Value()).Edge()


def _make_bspline_edge(pts: list[tuple[float, float]], z: float = 0.0):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.collections import Array1_gp_Pnt as TColgp_Array1OfPnt

    arr = TColgp_Array1OfPnt(1, len(pts))
    for idx, xy in enumerate(pts, start=1):
        arr.SetValue(idx, _p3(xy, z))
    bs = GeomAPI_PointsToBSpline(arr, 3, 3)
    if not bs.IsDone():
        bs = GeomAPI_PointsToBSpline(arr, 2, 3)
    return BRepBuilderAPI_MakeEdge(bs.Curve()).Edge()


def build_gear_profile_wire(
    spec: GearSolidSpec,
    *,
    z: float = 0.0,
    rotation_rad: float = 0.0,
    n_flank: int = 9,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build a closed, non-self-intersecting 2D OCC wire and planar face for the gear.

    Returns (wire, face, geom_info).
    """
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer

    g = _tooth_profile_geometry(spec, n_flank=n_flank)
    r_f = g["r_f"]
    r_a = g["r_a"]
    r_fil = g["r_fil"]
    r_ray_tan = g["r_ray_tan"]
    r_inv_start = g["r_inv_start"]
    half_pitch = g["half_pitch"]
    pitch_ang = g["pitch_ang"]
    theta_start = g["theta_start"]
    theta_tip = g["theta_tip"]
    theta_root_tan = g["theta_root_tan"]
    left_flank = g["left_flank"]
    right_flank = g["right_flank"]

    def polar(r: float, th: float) -> tuple[float, float]:
        return (r * math.cos(th), r * math.sin(th))

    # Precompute base-tooth (theta=0) landmarks
    p_valley_l = polar(r_f, -half_pitch)
    p_root_l = polar(r_f, -theta_root_tan)
    p_ray_l = polar(r_ray_tan, -theta_start)
    p_inv_l_start = left_flank[0]
    p_tip_l = left_flank[-1]
    p_tip_mid = polar(r_a, 0.0)
    p_tip_r = right_flank[-1]
    p_inv_r_start = right_flank[0]
    p_ray_r = polar(r_ray_tan, theta_start)
    p_root_r = polar(r_f, theta_root_tan)
    p_valley_r = polar(r_f, half_pitch)

    # Fillet arc midpoints (exact on circle of radius r_fil centered at (r_f + r_fil, +/-theta_root_tan))
    if r_fil > 1e-4:
        r_c = r_f + r_fil
        c_l = polar(r_c, -theta_root_tan)
        ang_l0 = math.atan2(p_root_l[1] - c_l[1], p_root_l[0] - c_l[0])
        ang_l1 = math.atan2(p_ray_l[1] - c_l[1], p_ray_l[0] - c_l[0])
        # Shortest arc midpoint
        d_l = (ang_l1 - ang_l0 + math.pi) % (2.0 * math.pi) - math.pi
        ang_lm = ang_l0 + 0.5 * d_l
        p_fil_l_mid = (c_l[0] + r_fil * math.cos(ang_lm), c_l[1] + r_fil * math.sin(ang_lm))

        c_r = polar(r_c, theta_root_tan)
        ang_r0 = math.atan2(p_ray_r[1] - c_r[1], p_ray_r[0] - c_r[0])
        ang_r1 = math.atan2(p_root_r[1] - c_r[1], p_root_r[0] - c_r[0])
        d_r = (ang_r1 - ang_r0 + math.pi) % (2.0 * math.pi) - math.pi
        ang_rm = ang_r0 + 0.5 * d_r
        p_fil_r_mid = (c_r[0] + r_fil * math.cos(ang_rm), c_r[1] + r_fil * math.sin(ang_rm))
    else:
        p_fil_l_mid = p_root_l
        p_fil_r_mid = p_root_r

    p_root_arc_l_mid = polar(r_f, -0.5 * (half_pitch + theta_root_tan))
    p_root_arc_r_mid = polar(r_f, 0.5 * (half_pitch + theta_root_tan))

    edges = []
    tol_pt = 1e-5

    for k in range(spec.tooth_count):
        ang = rotation_rad + k * pitch_ang

        # 1. Left valley root arc: valley_l -> root_l
        vl = _rot2(p_valley_l, ang)
        rl = _rot2(p_root_l, ang)
        if _dist2(vl, rl) > tol_pt:
            edges.append(_make_arc_edge(vl, _rot2(p_root_arc_l_mid, ang), rl, z))

        # 2. Left root fillet arc: root_l -> ray_l
        rayl = _rot2(p_ray_l, ang)
        if r_fil > 1e-4 and _dist2(rl, rayl) > tol_pt:
            edges.append(_make_arc_edge(rl, _rot2(p_fil_l_mid, ang), rayl, z))

        # 3. Left radial stub (when r_ray_tan < r_inv_start): ray_l -> inv_l_start
        invls = _rot2(p_inv_l_start, ang)
        if _dist2(rayl, invls) > tol_pt:
            edges.append(BRepBuilderAPI_MakeEdge(_p3(rayl, z), _p3(invls, z)).Edge())

        # 4. Left involute flank: inv_l_start -> tip_l
        l_pts = [_rot2(pt, ang) for pt in left_flank]
        edges.append(_make_bspline_edge(l_pts, z))

        # 5. Tip arc: tip_l -> tip_r
        tipl = _rot2(p_tip_l, ang)
        tipr = _rot2(p_tip_r, ang)
        if _dist2(tipl, tipr) > tol_pt:
            edges.append(_make_arc_edge(tipl, _rot2(p_tip_mid, ang), tipr, z))

        # 6. Right involute flank: tip_r -> inv_r_start (reversed order)
        r_pts = [_rot2(pt, ang) for pt in reversed(right_flank)]
        edges.append(_make_bspline_edge(r_pts, z))

        # 7. Right radial stub: inv_r_start -> ray_r
        invrs = _rot2(p_inv_r_start, ang)
        rayr = _rot2(p_ray_r, ang)
        if _dist2(invrs, rayr) > tol_pt:
            edges.append(BRepBuilderAPI_MakeEdge(_p3(invrs, z), _p3(rayr, z)).Edge())

        # 8. Right root fillet arc: ray_r -> root_r
        rr = _rot2(p_root_r, ang)
        if r_fil > 1e-4 and _dist2(rayr, rr) > tol_pt:
            edges.append(_make_arc_edge(rayr, _rot2(p_fil_r_mid, ang), rr, z))

        # 9. Right valley root arc: root_r -> valley_r
        vr = _rot2(p_valley_r, ang)
        if _dist2(rr, vr) > tol_pt:
            edges.append(_make_arc_edge(rr, _rot2(p_root_arc_r_mid, ang), vr, z))

    mw = BRepBuilderAPI_MakeWire()
    for _e in edges:
        mw.Add(_e)
    if not mw.IsDone():
        raise RuntimeError("Failed to assemble closed 2D gear profile wire")
    wire = mw.Wire()
    if not wire.Closed():
        raise RuntimeError("2D gear profile wire is not closed")

    mf = BRepBuilderAPI_MakeFace(wire, True)
    if not mf.IsDone():
        raise RuntimeError("Failed to build planar face from 2D gear profile wire")
    face = mf.Face()
    if not BRepCheck_Analyzer(face).IsValid():
        raise RuntimeError("2D gear profile planar face failed BRepCheck_Analyzer")

    return wire, face, g


def theoretical_bore_keyway_volume(spec: GearSolidSpec) -> float:
    """Exact analytic volume removed by bore_diameter_mm + rectangular keyway."""
    if spec.bore_diameter_mm <= 0.0:
        return 0.0
    r = 0.5 * spec.bore_diameter_mm
    area = math.pi * r * r
    if spec.keyway_width_mm > 0.0 and spec.keyway_depth_mm > 0.0:
        w = spec.keyway_width_mm
        if w < spec.bore_diameter_mm:
            half_w = 0.5 * w
            # Exact area of { |y| <= w/2, sqrt(r^2 - y^2) <= x <= r + keyway_depth }
            chord_area = half_w * math.sqrt(max(0.0, r * r - half_w * half_w)) + (
                r * r * math.asin(max(-1.0, min(1.0, half_w / r)))
            )
            area += w * (r + spec.keyway_depth_mm) - chord_area
    return area * spec.face_width_mm


# ---------------------------------------------------------------------------
# OCC solid construction & quarantine helpers
# ---------------------------------------------------------------------------

def _is_valid_closed_solid(shape) -> tuple[bool, int, float]:
    """Return (valid_closed_solid, free_edges, volume)."""
    if shape is None:
        return False, -1, 0.0
    ass = assess_shape(shape)
    free_e = _count_free_edges(shape)
    try:
        vol = float(U.volume(shape))
    except Exception:  # noqa: BLE001
        vol = 0.0
    ok = bool(ass["valid_solid"] and free_e == 0 and vol > 0.0)
    return ok, free_e, vol


def _make_gear_blank_solid(radius_mm: float, height_mm: float):
    """Build a guaranteed valid closed cylindrical gear blank solid."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    ax = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    return BRepPrimAPI_MakeCylinder(ax, float(radius_mm), float(height_mm)).Shape()


def _make_quarantined_zone_shell(
    radius_mm: float,
    height_mm: float,
    *,
    arc_rad: float = 0.6,
):
    """Build an open TopAbs_SHELL cylindrical ribbon representing a failed gear zone
    so hybrid_export records it cleanly under quarantined_shells with silent_drops == 0."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.TopoDS import TopoDS_Shell
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

    surf = Geom_CylindricalSurface(
        gp_Ax3(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0), gp_Dir(1.0, 0.0, 0.0)),
        max(0.25, float(radius_mm)),
    )
    face = BRepBuilderAPI_MakeFace(surf, 0.0, float(arc_rad), 0.0, float(height_mm), 1e-6).Face()
    shell = TopoDS_Shell()
    builder = BRep_Builder()
    builder.MakeShell(shell)
    builder.Add(shell, face)
    return shell


def _build_spur_solid(face, face_width_mm: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    prism = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, float(face_width_mm)))
    if not prism.IsDone():
        raise RuntimeError("BRepPrimAPI_MakePrism failed for spur gear")
    return prism.Shape()


def _build_helical_solid(spec: GearSolidSpec, n_flank: int = 9):
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections

    r_p = 0.5 * spec.pitch_diameter_mm
    total_twist_rad = spec.twist_sign * (
        spec.face_width_mm * math.tan(spec.helix_angle_rad) / r_p
    )
    total_twist_deg = abs(math.degrees(total_twist_rad))
    # Smooth B-spline loft across enough sections to capture helix curvature accurately
    n_sections = max(5, min(25, int(math.ceil(total_twist_deg / 5.0)) + 2))

    # Build smooth solid loft first (isSolid=True, ruled=False)
    loft = BRepOffsetAPI_ThruSections(True, False, 1e-6)
    loft.CheckCompatibility(True)
    for i in range(n_sections):
        frac = float(i) / float(n_sections - 1)
        z_i = frac * spec.face_width_mm
        rot_i = frac * total_twist_rad
        wire_i, _face_i, _g = build_gear_profile_wire(
            spec, z=z_i, rotation_rad=rot_i, n_flank=n_flank
        )
        loft.AddWire(wire_i)
    loft.Build()
    if loft.IsDone():
        cand = loft.Shape()
        ok, _fe, _vol = _is_valid_closed_solid(cand)
        if ok:
            return cand

    # Deterministic fallback: ruled multi-section loft (isSolid=True, ruled=True)
    n_ruled = max(n_sections, int(math.ceil(total_twist_deg / 2.5)) + 2)
    loft_r = BRepOffsetAPI_ThruSections(True, True, 1e-6)
    loft_r.CheckCompatibility(True)
    for i in range(n_ruled):
        frac = float(i) / float(n_ruled - 1)
        z_i = frac * spec.face_width_mm
        rot_i = frac * total_twist_rad
        wire_i, _face_i, _g = build_gear_profile_wire(
            spec, z=z_i, rotation_rad=rot_i, n_flank=n_flank
        )
        loft_r.AddWire(wire_i)
    loft_r.Build()
    if not loft_r.IsDone():
        raise RuntimeError("BRepOffsetAPI_ThruSections failed for helical gear")
    return loft_r.Shape()


def _apply_bore_cut(solid, spec: GearSolidSpec):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    max_bore = spec.root_diameter_mm - 2.0 * spec.min_wall_mm
    if spec.bore_diameter_mm >= max_bore:
        raise ValueError(
            f"bore_diameter_mm ({spec.bore_diameter_mm:.3f}) exceeds safe wall limit "
            f"({max_bore:.3f} mm for root_diameter={spec.root_diameter_mm:.3f} mm)"
        )
    pad = max(1.0, 0.1 * spec.face_width_mm)
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, -pad), gp_Dir(0.0, 0.0, 1.0))
    cyl = BRepPrimAPI_MakeCylinder(
        ax, 0.5 * spec.bore_diameter_mm, spec.face_width_mm + 2.0 * pad
    ).Shape()
    cut = BRepAlgoAPI_Cut(solid, cyl)
    cut.Build()
    if not cut.IsDone():
        raise RuntimeError("BRepAlgoAPI_Cut failed for bore")
    return cut.Shape()


def _apply_keyway_cut(solid, spec: GearSolidSpec):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    if spec.bore_diameter_mm <= 0.0:
        raise ValueError("keyway requires bore_diameter_mm > 0")
    if spec.keyway_width_mm >= spec.bore_diameter_mm:
        raise ValueError(
            f"keyway_width_mm ({spec.keyway_width_mm:.3f}) must be < bore_diameter_mm "
            f"({spec.bore_diameter_mm:.3f})"
        )
    r_bore = 0.5 * spec.bore_diameter_mm
    x_outer = r_bore + spec.keyway_depth_mm
    r_root = 0.5 * spec.root_diameter_mm
    if x_outer >= r_root - spec.min_wall_mm:
        raise ValueError(
            f"keyway outer radius ({x_outer:.3f}) breaches root wall limit "
            f"({r_root - spec.min_wall_mm:.3f} mm)"
        )
    pad = max(1.0, 0.1 * spec.face_width_mm)
    half_w = 0.5 * spec.keyway_width_mm
    box = BRepPrimAPI_MakeBox(
        gp_Pnt(0.0, -half_w, -pad),
        gp_Pnt(x_outer, half_w, spec.face_width_mm + pad),
    ).Shape()
    cut = BRepAlgoAPI_Cut(solid, box)
    cut.Build()
    if not cut.IsDone():
        raise RuntimeError("BRepAlgoAPI_Cut failed for keyway")
    return cut.Shape()


def build_gear_solid(
    spec: GearSolidSpec,
    *,
    out_stem: str | Path | None = None,
    n_flank: int = 9,
    force_failure_stage: str | None = None,
) -> GearSolidResult:
    """Construct a closed OCC TopAbs_SOLID gear from GearSolidSpec.

    Deterministic build order: gear_body -> bore_cut -> keyway_cut.
    Enforces BRepCheck_Analyzer + free_edges == 0 after every step.
    On failure, preserves the last valid closed TopAbs_SOLID (or closed gear blank),
    routes the failed feature zone into hybrid_export with silent_drops == 0,
    and preserves parametric_handoff metadata verbatim.
    """
    feature_order: list[str] = []
    fallback_triggered = False
    fallback_reason: str | None = None
    quarantine_shapes: list[Any] = []
    region_trim_diag: list[dict[str, Any]] = []
    profile_area = 0.0
    eff_fillet = 0.0

    # ------------------------------------------------------------------
    # Step 1: gear_body (2D profile + spur prism or helical loft)
    # ------------------------------------------------------------------
    feature_order.append("gear_body")
    solid = None
    try:
        if force_failure_stage == "gear_body":
            raise RuntimeError("forced gear_tooth_build_failed for quarantine test")
        _wire, face, ginfo = build_gear_profile_wire(spec, z=0.0, rotation_rad=0.0, n_flank=n_flank)
        profile_area = float(U.area(face))
        eff_fillet = float(ginfo["r_fil"])

        if spec.is_helical:
            cand = _build_helical_solid(spec, n_flank=n_flank)
        else:
            cand = _build_spur_solid(face, spec.face_width_mm)

        ok, fe, _vol = _is_valid_closed_solid(cand)
        if not ok:
            raise RuntimeError(f"gear_body failed solid check (free_edges={fe})")
        solid = cand
    except Exception as exc:  # noqa: BLE001
        fallback_triggered = True
        fallback_reason = "gear_tooth_build_failed"
        solid = _make_gear_blank_solid(0.5 * spec.pitch_diameter_mm, spec.face_width_mm)
        q_shell = _make_quarantined_zone_shell(0.5 * spec.tip_diameter_mm, spec.face_width_mm)
        quarantine_shapes.append(q_shell)
        region_trim_diag.append({
            "region": 0,
            "kind": "gear_tooth",
            "issues": ["gear_tooth_build_failed", str(exc)],
            "free_edges_near": _count_free_edges(q_shell),
        })

    # ------------------------------------------------------------------
    # Step 2: bore_cut (optional cylindrical bore)
    # ------------------------------------------------------------------
    if spec.bore_diameter_mm > 0.0:
        feature_order.append("bore_cut")
        try:
            if force_failure_stage == "bore_cut":
                raise RuntimeError("forced bore_cut failure for quarantine test")
            cand = _apply_bore_cut(solid, spec)
            ok, fe, _vol = _is_valid_closed_solid(cand)
            if not ok:
                raise RuntimeError(f"bore_cut failed solid check (free_edges={fe})")
            solid = cand
        except Exception as exc:  # noqa: BLE001
            fallback_triggered = True
            fallback_reason = fallback_reason or "gear_boolean_cut_failed"
            q_shell = _make_quarantined_zone_shell(
                0.5 * spec.bore_diameter_mm, spec.face_width_mm, arc_rad=0.8
            )
            quarantine_shapes.append(q_shell)
            region_trim_diag.append({
                "region": 1,
                "kind": "gear_bore",
                "issues": ["gear_boolean_cut_failed", str(exc)],
                "free_edges_near": _count_free_edges(q_shell),
            })

    # ------------------------------------------------------------------
    # Step 3: keyway_cut (optional rectangular bore keyway)
    # ------------------------------------------------------------------
    if spec.keyway_width_mm > 0.0 and spec.keyway_depth_mm > 0.0:
        feature_order.append("keyway_cut")
        try:
            if force_failure_stage == "keyway_cut":
                raise RuntimeError("forced keyway_cut failure for quarantine test")
            if fallback_reason == "gear_boolean_cut_failed" and any(
                d.get("kind") == "gear_bore" for d in region_trim_diag
            ):
                raise RuntimeError("skipped keyway_cut because bore_cut was quarantined")
            cand = _apply_keyway_cut(solid, spec)
            ok, fe, _vol = _is_valid_closed_solid(cand)
            if not ok:
                raise RuntimeError(f"keyway_cut failed solid check (free_edges={fe})")
            solid = cand
        except Exception as exc:  # noqa: BLE001
            fallback_triggered = True
            fallback_reason = fallback_reason or "gear_boolean_cut_failed"
            q_shell = _make_quarantined_zone_shell(
                max(0.5, 0.5 * spec.bore_diameter_mm + spec.keyway_depth_mm),
                spec.face_width_mm,
                arc_rad=0.4,
            )
            quarantine_shapes.append(q_shell)
            region_trim_diag.append({
                "region": 2,
                "kind": "gear_keyway",
                "issues": ["gear_boolean_cut_failed", str(exc)],
                "free_edges_near": _count_free_edges(q_shell),
            })

    # ------------------------------------------------------------------
    # Final solid assessment + hybrid_export accounting (silent_drops == 0)
    # ------------------------------------------------------------------
    valid_solid, free_edges, vol = _is_valid_closed_solid(solid)
    if quarantine_shapes:
        hybrid_input = _make_compound([solid, *quarantine_shapes])
    else:
        hybrid_input = solid

    hyb = hybrid_export(
        hybrid_input,
        out_stem=out_stem,
        region_trim_diag=region_trim_diag if region_trim_diag else None,
    )
    if fallback_triggered:
        # Ensure explicit gear failure reason is recorded on quarantined_regions
        for rec in hyb.get("quarantined_regions", []):
            rec["gear_failure_reason"] = fallback_reason

    handoff = spec.to_parametric_handoff(
        required=bool(fallback_triggered or not valid_solid),
        reason=fallback_reason if fallback_triggered else "built_solid",
    )

    return GearSolidResult(
        shape=solid,
        valid_solid=valid_solid,
        free_edges=free_edges,
        volume=vol,
        pitch_diameter_mm=spec.pitch_diameter_mm,
        tip_diameter_mm=spec.tip_diameter_mm,
        root_diameter_mm=spec.root_diameter_mm,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
        hybrid_export=hyb,
        parametric_handoff=handoff,
        feature_order=feature_order,
        profile_area_mm2=profile_area,
        effective_root_fillet_radius_mm=eff_fillet,
    )
