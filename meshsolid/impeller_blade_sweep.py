"""Stage 3E PR 7: swept/lofted multi-passage impeller blade solid builder & hub/shroud stitcher.

Constructs closed OCC TopAbs_SOLID impeller blades from Stage 3B regularized
(u, v) B-spline surface fits (or 3D camber grids), replicates or accepts
multi-passage blades, and fuses/intersects them into the decoupled revolved
hub/shroud solid via Stage 3D boolean_feature_stitcher (canonical priority
ordering + bounded fuzzy ladder + automatic localized rollback).

Hard rules preserved:
  - Params().crease_denoise stays "off" by default (raw-mesh deviation pinned).
  - Zero smoothing passes added to mask fit or boolean errors.
  - Failed blade booleans or shroud intersections roll back ONLY the offending
    feature into hybrid_export quarantine with silent_drops == 0, while
    preserving parametric_handoff and stage3a_taxonomy metadata intact.
  - Strictly OCP 7.8 compatible imports (OCP.collections.Array1_gp_Pnt and
    mw.Add(edge); no TopTools_ListOfShape or OCP.TColgp.TColgp_Array1OfPnt).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.collections import Array1_gp_Pnt
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import GeomAbs_C2
from OCP.GeomAPI import GeomAPI_PointsToBSpline
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

from .boolean_feature_stitcher import (
    DEFAULT_FUZZY_LADDER,
    PRIORITY_BORES_KEYWAYS,
    PRIORITY_PADS_BOSSES_RIBS,
    BooleanFeatureOp,
    BooleanStitchResult,
    _extract_single_solid,
    _validate_closed_solid,
    stitch_boolean_features,
)
from .impeller import Frame, _dedupe_profile_points, _revolve_profile, _slab_from_grids
from .impeller_param_fit import (
    DecoupledMeridians,
    RegularizedBladeBSpline,
    _as_zr,
    _default_frame,
    _order_from_nose_tip,
)


@dataclass
class BladeSweepSpec:
    """Parameters controlling closed swept/lofted blade solid construction."""

    thickness_mm: float = 2.0
    le_thickness_ratio: float = 0.55
    te_thickness_ratio: float = 0.45
    tip_taper_ratio: float = 0.75
    hub_embed_mm: float = 1.5
    shroud_extend_mm: float = 1.0
    n_u_samples: int = 17
    n_v_samples: int = 9
    ruled: bool = False
    round_le: bool = True

    def __post_init__(self) -> None:
        self.thickness_mm = float(self.thickness_mm)
        self.le_thickness_ratio = float(self.le_thickness_ratio)
        self.te_thickness_ratio = float(self.te_thickness_ratio)
        self.tip_taper_ratio = float(self.tip_taper_ratio)
        self.hub_embed_mm = float(self.hub_embed_mm)
        self.shroud_extend_mm = float(self.shroud_extend_mm)
        self.n_u_samples = int(self.n_u_samples)
        self.n_v_samples = int(self.n_v_samples)
        self.ruled = bool(self.ruled)
        self.round_le = bool(self.round_le)

        if not math.isfinite(self.thickness_mm) or self.thickness_mm <= 0.0:
            raise ValueError(f"thickness_mm must be finite and > 0, got {self.thickness_mm!r}")
        for name, val in (
            ("le_thickness_ratio", self.le_thickness_ratio),
            ("te_thickness_ratio", self.te_thickness_ratio),
            ("tip_taper_ratio", self.tip_taper_ratio),
        ):
            if not math.isfinite(val) or val <= 0.05 or val > 2.0:
                raise ValueError(f"{name} must be in (0.05, 2.0], got {val!r}")
        if not math.isfinite(self.hub_embed_mm) or self.hub_embed_mm < 0.0:
            raise ValueError(f"hub_embed_mm must be >= 0, got {self.hub_embed_mm!r}")
        if not math.isfinite(self.shroud_extend_mm) or self.shroud_extend_mm < 0.0:
            raise ValueError(f"shroud_extend_mm must be >= 0, got {self.shroud_extend_mm!r}")
        if self.n_u_samples < 5:
            raise ValueError(f"n_u_samples must be >= 5, got {self.n_u_samples}")
        if self.n_v_samples < 3:
            raise ValueError(f"n_v_samples must be >= 3, got {self.n_v_samples}")


@dataclass
class ImpellerSweepResult:
    """Result of Stage 3E multi-passage impeller blade sweep & hub/shroud stitch."""

    shape: Any
    valid_solid: bool
    free_edges: int
    volume: float
    n_blades_requested: int
    n_blades_fused: int
    shroud_trimmed: bool
    quarantined_blades: list[dict[str, Any]]
    fallback_triggered: bool
    stitch_result: BooleanStitchResult
    hybrid_export: dict[str, Any]
    parametric_handoff: dict[str, Any]
    stage3a_taxonomy: dict[str, Any]
    smoothing_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_solid": bool(self.valid_solid),
            "free_edges": int(self.free_edges),
            "volume": round(float(self.volume), 6),
            "n_blades_requested": int(self.n_blades_requested),
            "n_blades_fused": int(self.n_blades_fused),
            "shroud_trimmed": bool(self.shroud_trimmed),
            "quarantined_blades": [copy.deepcopy(q) for q in self.quarantined_blades],
            "fallback_triggered": bool(self.fallback_triggered),
            "smoothing_applied": False,
            "stitch_result": self.stitch_result.to_dict(),
            "hybrid_export": copy.deepcopy(self.hybrid_export),
            "parametric_handoff": copy.deepcopy(self.parametric_handoff),
            "stage3a_taxonomy": copy.deepcopy(self.stage3a_taxonomy),
        }


# ---------------------------------------------------------------------------
# Internal OCC curve & wire helpers (strictly OCP 7.8 compatible)
# ---------------------------------------------------------------------------

def _make_bspline_edge(points: np.ndarray) -> Any:
    """Build a C2-continuous OCC B-spline TopoDS_Edge through ordered 3D points."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError(f"points must have shape (N>=2, 3), got {pts.shape}")
    if len(pts) == 2:
        p0 = gp_Pnt(float(pts[0, 0]), float(pts[0, 1]), float(pts[0, 2]))
        p1 = gp_Pnt(float(pts[1, 0]), float(pts[1, 1]), float(pts[1, 2]))
        return BRepBuilderAPI_MakeEdge(p0, p1).Edge()

    arr = Array1_gp_Pnt(1, len(pts))
    for idx, p in enumerate(pts, start=1):
        arr.SetValue(idx, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
    deg_max = min(3, len(pts) - 1)
    deg_min = min(3, deg_max)
    builder = GeomAPI_PointsToBSpline(arr, deg_min, deg_max, GeomAbs_C2, 1e-4)
    if not builder.IsDone():
        raise RuntimeError("GeomAPI_PointsToBSpline failed on blade section curve")
    return BRepBuilderAPI_MakeEdge(builder.Curve()).Edge()


def _make_le_cap_edge(p_pre: np.ndarray, p_tip: np.ndarray, p_suc: np.ndarray, round_le: bool) -> Any:
    """Build a 3-point rounded leading-edge arc (falling back to line if nearly collinear)."""
    gp_a = gp_Pnt(float(p_pre[0]), float(p_pre[1]), float(p_pre[2]))
    gp_c = gp_Pnt(float(p_suc[0]), float(p_suc[1]), float(p_suc[2]))
    if round_le:
        v1 = p_tip - p_pre
        v2 = p_suc - p_tip
        cross_norm = float(np.linalg.norm(np.cross(v1, v2)))
        if cross_norm > 1e-6:
            gp_b = gp_Pnt(float(p_tip[0]), float(p_tip[1]), float(p_tip[2]))
            arc = GC_MakeArcOfCircle(gp_a, gp_b, gp_c)
            if arc.IsDone():
                return BRepBuilderAPI_MakeEdge(arc.Value()).Edge()
    return BRepBuilderAPI_MakeEdge(gp_a, gp_c).Edge()


def _build_section_wire(
    p_suc: np.ndarray,
    p_pre: np.ndarray,
    p_le_tip: np.ndarray,
    *,
    round_le: bool = True,
) -> Any:
    """Build a closed 4-edge airfoil cross-section TopoDS_Wire using mw.Add(edge)."""
    e_suc = _make_bspline_edge(p_suc)
    e_te = BRepBuilderAPI_MakeEdge(
        gp_Pnt(float(p_suc[-1, 0]), float(p_suc[-1, 1]), float(p_suc[-1, 2])),
        gp_Pnt(float(p_pre[-1, 0]), float(p_pre[-1, 1]), float(p_pre[-1, 2])),
    ).Edge()
    e_pre = _make_bspline_edge(p_pre[::-1])
    e_le = _make_le_cap_edge(p_pre[0], p_le_tip, p_suc[0], round_le=round_le)

    mw = BRepBuilderAPI_MakeWire()
    for edge in (e_suc, e_te, e_pre, e_le):
        mw.Add(edge)
    if not mw.IsDone():
        raise RuntimeError("BRepBuilderAPI_MakeWire failed to close blade airfoil section")
    return mw.Wire()


def _compute_grid_normals(camber_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit chord tangents t_u and consistently oriented unit surface normals n."""
    n_u, n_v, _ = camber_xyz.shape
    tu = np.zeros_like(camber_xyz)
    tu[1:-1] = camber_xyz[2:] - camber_xyz[:-2]
    tu[0] = camber_xyz[1] - camber_xyz[0]
    tu[-1] = camber_xyz[-1] - camber_xyz[-2]
    tu_norm = np.linalg.norm(tu, axis=-1, keepdims=True)
    if np.any(tu_norm < 1e-9):
        raise ValueError("Degenerate chord spacing in blade camber grid")
    tu = tu / tu_norm

    tv = np.zeros_like(camber_xyz)
    tv[:, 1:-1] = camber_xyz[:, 2:] - camber_xyz[:, :-2]
    tv[:, 0] = camber_xyz[:, 1] - camber_xyz[:, 0]
    tv[:, -1] = camber_xyz[:, -1] - camber_xyz[:, -2]
    tv_norm = np.linalg.norm(tv, axis=-1, keepdims=True)
    if np.any(tv_norm < 1e-9):
        raise ValueError("Degenerate span spacing in blade camber grid")
    tv = tv / tv_norm

    normals = np.cross(tu, tv)
    n_norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    if np.any(n_norm < 1e-9):
        raise ValueError("Degenerate blade camber surface normal (chord and span collinear)")
    normals = normals / n_norm

    # Enforce consistent orientation across the (u, v) grid
    for i in range(n_u):
        for j in range(n_v):
            if i == 0 and j == 0:
                continue
            ref = normals[i - 1, j] if i > 0 else normals[i, j - 1]
            if float(np.dot(normals[i, j], ref)) < 0.0:
                normals[i, j] = -normals[i, j]
    return tu, normals


def _extend_camber_span(
    camber_xyz: np.ndarray,
    hub_embed_mm: float,
    shroud_extend_mm: float,
    frame: Frame,
) -> np.ndarray:
    """Extend camber grid linearly into the hub and past the shroud along span v.

    Clamps hub embed locally so no root station crosses within 0.5 mm of the rotor axis.
    """
    n_u, n_v, _ = camber_xyz.shape
    stations: list[np.ndarray] = []

    if hub_embed_mm > 0.0:
        d_hub = camber_xyz[:, 1, :] - camber_xyz[:, 0, :]
        d_len = np.linalg.norm(d_hub, axis=-1, keepdims=True)
        d_unit = d_hub / np.maximum(d_len, 1e-9)

        # Compute current radial distance from rotor axis to clamp safe embed depth
        rel = camber_xyz[:, 0, :] - frame.a0[None, :]
        axial = (rel @ frame.u)[:, None] * frame.u[None, :]
        rad_vec = rel - axial
        r_cur = np.linalg.norm(rad_vec, axis=-1)

        # Radial component of inward step (-d_unit)
        d_axial = (d_unit @ frame.u)[:, None] * frame.u[None, :]
        d_rad = d_unit - d_axial
        dr_per_mm = np.linalg.norm(d_rad, axis=-1)
        safe_embed = np.full(n_u, float(hub_embed_mm), dtype=float)
        mask = dr_per_mm > 1e-6
        max_safe = np.maximum(0.0, (r_cur - 0.5) / np.where(mask, dr_per_mm, 1.0))
        safe_embed = np.where(mask, np.minimum(safe_embed, max_safe), safe_embed)
        # Keep uniform minimum positive embed if > 1e-3 so wire stays smooth
        eff_embed = np.maximum(safe_embed, 0.0)
        if float(np.min(eff_embed)) > 1e-3:
            p_hub_ext = camber_xyz[:, 0, :] - eff_embed[:, None] * d_unit
            stations.append(p_hub_ext)

    for j in range(n_v):
        stations.append(camber_xyz[:, j, :])

    if shroud_extend_mm > 0.0:
        d_shr = camber_xyz[:, -1, :] - camber_xyz[:, -2, :]
        d_len = np.linalg.norm(d_shr, axis=-1, keepdims=True)
        d_unit = d_shr / np.maximum(d_len, 1e-9)
        p_shr_ext = camber_xyz[:, -1, :] + float(shroud_extend_mm) * d_unit
        stations.append(p_shr_ext)

    return np.stack(stations, axis=1)


# ---------------------------------------------------------------------------
# Public API: Stage 3E.1 — Camber evaluation & single-blade swept solid
# ---------------------------------------------------------------------------

def evaluate_blade_camber_grid_from_fit(
    blade_fit: RegularizedBladeBSpline,
    hub_meridian_zr: np.ndarray,
    shroud_meridian_zr: np.ndarray,
    *,
    z_le: float,
    z_te: float,
    n_u: int = 17,
    n_v: int = 9,
    frame: Frame | None = None,
) -> np.ndarray:
    """Evaluate a (n_u, n_v, 3) Cartesian camber surface grid from a Stage 3B
    RegularizedBladeBSpline theta(u, v) fit and decoupled hub/shroud meridians."""
    if not isinstance(blade_fit, RegularizedBladeBSpline):
        raise TypeError(f"blade_fit must be RegularizedBladeBSpline, got {type(blade_fit).__name__}")
    hub_zr = _as_zr(hub_meridian_zr, "hub_meridian_zr")
    shr_zr = _as_zr(shroud_meridian_zr, "shroud_meridian_zr")
    hub_s = hub_zr[np.argsort(hub_zr[:, 0], kind="mergesort")]
    shr_s = shr_zr[np.argsort(shr_zr[:, 0], kind="mergesort")]

    F = _default_frame() if frame is None else frame
    u_grid = np.linspace(0.0, 1.0, int(n_u))
    v_grid = np.linspace(0.0, 1.0, int(n_v))
    UU, VV = np.meshgrid(u_grid, v_grid, indexing="ij")

    Z = float(z_le) + UU * (float(z_te) - float(z_le))
    R_h = np.interp(Z, hub_s[:, 0], hub_s[:, 1])
    R_s = np.interp(Z, shr_s[:, 0], shr_s[:, 1])
    R = R_h + VV * (R_s - R_h)
    TH = blade_fit.evaluate_grid(u_grid, v_grid)

    out = np.empty((int(n_u), int(n_v), 3), dtype=float)
    for i in range(int(n_u)):
        for j in range(int(n_v)):
            out[i, j] = F.world(float(R[i, j]), float(TH[i, j]), float(Z[i, j]))
    return out


def build_blade_solid_from_fit(
    blade_source: RegularizedBladeBSpline | np.ndarray,
    *,
    spec: BladeSweepSpec | None = None,
    hub_meridian_zr: np.ndarray | None = None,
    shroud_meridian_zr: np.ndarray | None = None,
    z_le: float | None = None,
    z_te: float | None = None,
    frame: Frame | None = None,
) -> Any:
    """Build a single closed OCC TopAbs_SOLID swept/lofted impeller blade.

    Accepts either:
      - a (n_u, n_v, 3) Cartesian camber surface grid, OR
      - a Stage 3B RegularizedBladeBSpline theta(u, v) fit paired with
        hub_meridian_zr, shroud_meridian_zr, z_le, and z_te.

    Verifies strict BRepCheck_Analyzer + assess_shape + free_edges == 0 + volume > 0.
    No smoothing passes are applied.
    """
    cfg = BladeSweepSpec() if spec is None else spec
    F = _default_frame() if frame is None else frame

    if isinstance(blade_source, RegularizedBladeBSpline):
        if hub_meridian_zr is None or shroud_meridian_zr is None or z_le is None or z_te is None:
            raise ValueError(
                "RegularizedBladeBSpline input requires hub_meridian_zr, "
                "shroud_meridian_zr, z_le, and z_te"
            )
        camber_xyz = evaluate_blade_camber_grid_from_fit(
            blade_source,
            hub_meridian_zr,
            shroud_meridian_zr,
            z_le=z_le,
            z_te=z_te,
            n_u=cfg.n_u_samples,
            n_v=cfg.n_v_samples,
            frame=F,
        )
    else:
        camber_xyz = np.asarray(blade_source, dtype=float)
        if camber_xyz.ndim != 3 or camber_xyz.shape[2] != 3:
            raise ValueError(
                f"camber_grid_xyz must have shape (n_u, n_v, 3), got {camber_xyz.shape}"
            )
        if camber_xyz.shape[0] < 5 or camber_xyz.shape[1] < 3:
            raise ValueError(
                f"camber_grid_xyz needs at least (5, 3) stations, got {camber_xyz.shape[:2]}"
            )
        if not np.all(np.isfinite(camber_xyz)):
            raise ValueError("camber_grid_xyz contains non-finite values")

    ext_xyz = _extend_camber_span(
        camber_xyz,
        hub_embed_mm=cfg.hub_embed_mm,
        shroud_extend_mm=cfg.shroud_extend_mm,
        frame=F,
    )
    tu, normals = _compute_grid_normals(ext_xyz)
    n_u, n_v_ext, _ = ext_xyz.shape

    u_norm = np.linspace(0.0, 1.0, n_u)
    v_norm = np.linspace(0.0, 1.0, n_v_ext)
    end_blend = (1.0 - u_norm) * cfg.le_thickness_ratio + u_norm * cfg.te_thickness_ratio
    w_u = end_blend + (1.0 - end_blend) * np.sin(math.pi * u_norm)
    w_v = 1.0 - (1.0 - cfg.tip_taper_ratio) * v_norm
    half_t = 0.5 * cfg.thickness_mm * w_u[:, None] * w_v[None, :]

    g_suc = ext_xyz + half_t[:, :, None] * normals
    g_pre = ext_xyz - half_t[:, :, None] * normals

    # Build closed blade solid from suction/pressure B-spline sheets + 4 ruled
    # boundary-iso closing faces (handles non-planar 3D hub/shroud end caps cleanly).
    raw_solid = _slab_from_grids(g_suc, g_pre, surf_tol=2e-3)
    cand = _extract_single_solid(raw_solid)
    ok, fe, vol, reason = _validate_closed_solid(cand)
    if ok and cand is not None:
        return cand

    raise RuntimeError(
        f"Failed to build valid closed blade solid: {reason} (free_edges={fe}, volume={vol})"
    )


# ---------------------------------------------------------------------------
# Public API: Stage 3E.2 — Shroud trim envelope & periodic blade rotation
# ---------------------------------------------------------------------------

def rotate_shape_about_axis(
    shape: Any,
    angle_rad: float,
    frame: Frame | None = None,
) -> Any:
    """Return a rotated copy of an OCC shape about the impeller rotor axis."""
    F = _default_frame() if frame is None else frame
    trsf = gp_Trsf()
    axis = gp_Ax1(
        gp_Pnt(float(F.a0[0]), float(F.a0[1]), float(F.a0[2])),
        gp_Dir(float(F.u[0]), float(F.u[1]), float(F.u[2])),
    )
    trsf.SetRotation(axis, float(angle_rad))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def build_shroud_trim_solid(
    shroud_meridian_zr: np.ndarray,
    hub_meridian_zr: np.ndarray,
    *,
    frame: Frame | None = None,
    back_pad_mm: float = 5.0,
    top_pad_mm: float = 2.0,
    outer_pad_mm: float = 3.0,
) -> Any:
    """Build a closed revolved OCC TopAbs_SOLID shroud envelope for common-trimming blades.

    Encloses the entire hub and nose cone while using the exact shroud meridian
    as the outer meridional boundary so protruding blade tips trim flush.
    """
    F = _default_frame() if frame is None else frame
    shr_zr = _order_from_nose_tip(_as_zr(shroud_meridian_zr, "shroud_meridian_zr"))
    hub_zr = _order_from_nose_tip(_as_zr(hub_meridian_zr, "hub_meridian_zr"))

    # Convert shroud (z, r) -> (r, z) and deduplicate
    shr_rz = np.column_stack([shr_zr[:, 1], shr_zr[:, 0]])
    p3 = np.column_stack([shr_rz[:, 0], np.zeros(len(shr_rz)), shr_rz[:, 1]])
    p3_clean = _dedupe_profile_points(p3, tol=1e-4)
    shr_clean = np.column_stack([p3_clean[:, 0], p3_clean[:, 2]])
    if len(shr_clean) < 2:
        raise ValueError("shroud_meridian_zr collapsed to fewer than 2 distinct points")

    r_eye, z_eye = float(shr_clean[0, 0]), float(shr_clean[0, 1])
    r_tip, z_tip = float(shr_clean[-1, 0]), float(shr_clean[-1, 1])

    # Determine axial direction: nose/eye is at z_eye, back is past the far hub end
    hub_z_min, hub_z_max = float(np.min(hub_zr[:, 0])), float(np.max(hub_zr[:, 0]))
    sign_to_eye = 1.0 if z_eye >= z_tip else -1.0
    if sign_to_eye > 0.0:
        z_back = min(hub_z_min, z_tip) - float(back_pad_mm)
        z_top = max(hub_z_max, z_eye) + float(top_pad_mm)
    else:
        z_back = max(hub_z_max, z_tip) + float(back_pad_mm)
        z_top = min(hub_z_min, z_eye) - float(top_pad_mm)

    r_outer = max(float(np.max(hub_zr[:, 1])), float(np.max(shr_clean[:, 0]))) + float(outer_pad_mm)

    edges2d: list[tuple[Any, ...]] = []
    # 1. Axis from back to top
    edges2d.append(("line", (0.0, z_back), (0.0, z_top)))
    # 2. Top eye cap out to shroud eye radius
    edges2d.append(("line", (0.0, z_top), (r_eye, z_top)))
    # 3. Drop to shroud eye start if top_pad moved past z_eye
    if abs(z_top - z_eye) > 1e-5:
        edges2d.append(("line", (r_eye, z_top), (r_eye, z_eye)))
    # 4. Exact shroud meridian from eye to outer tip
    edges2d.append(("curve", shr_clean))
    # 5. Out radially from shroud tip to r_outer (if needed)
    if abs(r_outer - r_tip) > 1e-5:
        edges2d.append(("line", (r_tip, z_tip), (r_outer, z_tip)))
    # 6. Down outer rim to z_back
    edges2d.append(("line", (r_outer, z_tip), (r_outer, z_back)))
    # 7. Back face inward to axis
    edges2d.append(("line", (r_outer, z_back), (0.0, z_back)))

    solid = _extract_single_solid(_revolve_profile(F, edges2d))
    ok, fe, vol, reason = _validate_closed_solid(solid)
    if not ok or solid is None:
        raise RuntimeError(
            f"Shroud trim solid failed validation: {reason} (free_edges={fe}, volume={vol})"
        )
    return solid


# ---------------------------------------------------------------------------
# Public API: Stage 3E.3 — Multi-passage impeller stitch & quarantine fallback
# ---------------------------------------------------------------------------

def build_impeller_solid_from_param_fit(
    hub_solid: Any,
    blade_solids: Any,
    *,
    n_blades: int | None = None,
    frame: Frame | None = None,
    shroud_trim_solid: Any = None,
    decoupled_meridians: DecoupledMeridians | None = None,
    trim_to_shroud: bool = False,
    out_stem: str | Path | None = None,
    fuzzy_ladder: tuple[float, ...] = DEFAULT_FUZZY_LADDER,
    unify_same_domain: bool = False,
    parametric_handoff: dict[str, Any] | None = None,
) -> ImpellerSweepResult:
    """Fuse multi-passage swept blade solids into the revolved hub solid and
    optionally intersect with a shroud trim envelope via boolean_feature_stitcher.

    Parameters
    ----------
    hub_solid : TopoDS_Solid
        Validated closed axisymmetric OCC hub solid (e.g. from
        decouple_hub_shroud_and_nose_cone(..., build_occ_hub=True).occ_hub_shape).
    blade_solids : TopoDS_Solid or Sequence[TopoDS_Solid]
        Either a single master blade solid (replicated n_blades times about the
        rotor axis by 2*pi*k/n_blades) or an explicit sequence of per-passage
        blade solids.
    n_blades : int, optional
        Required when blade_solids is a single master blade solid; inferred from
        len(blade_solids) when a sequence is passed.
    shroud_trim_solid : TopoDS_Solid, optional
        Closed revolved shroud envelope for common-trimming blade tips.
    decoupled_meridians : DecoupledMeridians, optional
        When provided, populates hub/shroud radius ranges in parametric_handoff
        and (if trim_to_shroud=True and shroud_trim_solid is None) builds the
        shroud trim envelope automatically.
    """
    F = _default_frame() if frame is None else frame

    if isinstance(blade_solids, Sequence) and not isinstance(blade_solids, (str, bytes)):
        per_passage_blades = list(blade_solids)
        if len(per_passage_blades) == 0:
            raise ValueError("blade_solids sequence must be non-empty")
        n_req = len(per_passage_blades) if n_blades is None else int(n_blades)
        if n_req != len(per_passage_blades):
            raise ValueError(
                f"n_blades={n_req} does not match len(blade_solids)={len(per_passage_blades)}"
            )
    else:
        if n_blades is None or int(n_blades) < 1:
            raise ValueError("n_blades >= 1 is required when passing a single master blade solid")
        n_req = int(n_blades)
        sector = 2.0 * math.pi / float(n_req)
        per_passage_blades = [
            blade_solids if k == 0 else rotate_shape_about_axis(blade_solids, k * sector, frame=F)
            for k in range(n_req)
        ]

    hub_r_range: list[float] | None = None
    shr_r_range: list[float] | None = None
    if decoupled_meridians is not None:
        hub_r_range = [
            round(float(decoupled_meridians.hub_radius_range_mm[0]), 6),
            round(float(decoupled_meridians.hub_radius_range_mm[1]), 6),
        ]
        shr_r_range = [
            round(float(decoupled_meridians.shroud_radius_range_mm[0]), 6),
            round(float(decoupled_meridians.shroud_radius_range_mm[1]), 6),
        ]
        if trim_to_shroud and shroud_trim_solid is None:
            full_hub_zr = np.vstack(
                [decoupled_meridians.nose_cone_zr, decoupled_meridians.hub_meridian_zr]
            )
            shroud_trim_solid = build_shroud_trim_solid(
                decoupled_meridians.shroud_meridian_zr,
                full_hub_zr,
                frame=F,
            )

    features: list[BooleanFeatureOp] = []
    for k, blade_shape in enumerate(per_passage_blades):
        blade_name = f"blade_{k + 1:02d}"
        features.append(
            BooleanFeatureOp(
                name=blade_name,
                op="fuse",
                tool=blade_shape,
                priority=PRIORITY_PADS_BOSSES_RIBS,
                stage="pads_bosses_ribs",
                region_id=k + 1,
                fuzzy_ladder=fuzzy_ladder,
                parametric_handoff={
                    "feature": blade_name,
                    "passage_index": k,
                    "n_blades": n_req,
                    "angle_deg": round(360.0 * k / float(n_req), 4),
                    "op": "fuse",
                },
            )
        )

    if shroud_trim_solid is not None:
        features.append(
            BooleanFeatureOp(
                name="shroud_trim",
                op="common",
                tool=shroud_trim_solid,
                priority=PRIORITY_BORES_KEYWAYS,
                stage="bores_keyways",
                region_id=n_req + 1,
                fuzzy_ladder=fuzzy_ladder,
                parametric_handoff={
                    "feature": "shroud_trim",
                    "op": "common",
                    "shroud_radius_range_mm": shr_r_range,
                },
            )
        )

    base_handoff: dict[str, Any] = copy.deepcopy(parametric_handoff) if parametric_handoff else {}
    base_handoff.setdefault("kind", "impeller_blade_sweep")
    base_handoff["n_blades"] = n_req
    if hub_r_range is not None:
        base_handoff["hub_radius_range_mm"] = hub_r_range
    if shr_r_range is not None:
        base_handoff["shroud_radius_range_mm"] = shr_r_range

    stitch = stitch_boolean_features(
        hub_solid,
        features,
        out_stem=out_stem,
        unify_same_domain=unify_same_domain,
        parametric_handoff=base_handoff,
    )

    fused_blades = [name for name in stitch.applied_features if name.startswith("blade_")]
    shroud_trimmed = "shroud_trim" in stitch.applied_features
    quarantined_names = [q["name"] for q in stitch.quarantined_features]

    final_handoff: dict[str, Any] = (
        copy.deepcopy(stitch.parametric_handoff)
        if stitch.parametric_handoff is not None
        else copy.deepcopy(base_handoff)
    )
    final_handoff["n_blades_requested"] = n_req
    final_handoff["n_blades_fused"] = len(fused_blades)
    final_handoff["failed_blades"] = [n for n in quarantined_names if n.startswith("blade_")]
    final_handoff["shroud_trimmed"] = shroud_trimmed
    final_handoff["reason"] = (
        "ok"
        if not stitch.fallback_triggered
        else f"quarantined:{','.join(quarantined_names)}"
    )

    return ImpellerSweepResult(
        shape=stitch.shape,
        valid_solid=stitch.valid_solid,
        free_edges=stitch.free_edges,
        volume=stitch.volume,
        n_blades_requested=n_req,
        n_blades_fused=len(fused_blades),
        shroud_trimmed=shroud_trimmed,
        quarantined_blades=list(stitch.quarantined_features),
        fallback_triggered=stitch.fallback_triggered,
        stitch_result=stitch,
        hybrid_export=stitch.hybrid_export,
        parametric_handoff=final_handoff,
        stage3a_taxonomy=stitch.stage3a_taxonomy,
        smoothing_applied=False,
    )
