"""Stage 3B: Decoupled, shared-(u, v) impeller blade parameterization with
second-derivative curvature regularization, C1/G1 root-fillet tangency,
_GridInterp2 capture integration, and raw-mesh zone-split verification.

Hard rules preserved by design:
- Params.crease_denoise remains "off" by default; all deviation checks stay
  pinned to the raw input mesh (deviation_reference == "raw_input_mesh").
- Zero post-fit mesh or grid smoothing passes: ripple suppression comes
  strictly from disciplined low-span B-spline parameterization and explicit
  second-derivative curvature/fairing regularization in the linear solve.
- Persistent zone misses route straight to recommended_action ==
  "handoff_parametric" with parametric_handoff metadata preserved.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .accuracy import normalize_accuracy
from .impeller import (
    Frame,
    _GridInterp2,
    _basis,
    _dedupe_profile_points,
    _revolve_profile,
)

IMPELLER_PARAM_FIT_SCHEMA_VERSION = "3b-impeller-param-fit-v1"
IMPELLER_ZONE_GATE_SCHEMA_VERSION = "3b-impeller-zone-gate-v1"

# Separate blade-flank and leading-edge/root-fillet deviation limits (mm).
# Blade-flank limits match meshsolid.accuracy.GATE_TABLE and never weaken
# the machined class (0.020 / 0.040 mm).
IMPELLER_ZONE_TABLE: dict[str, dict[str, float]] = {
    "machined": {
        "flank_rms_max_mm": 0.020,
        "flank_p95_max_mm": 0.040,
        "le_root_rms_max_mm": 0.035,
        "le_root_p95_max_mm": 0.070,
    },
    "printed": {
        "flank_rms_max_mm": 0.050,
        "flank_p95_max_mm": 0.100,
        "le_root_rms_max_mm": 0.085,
        "le_root_p95_max_mm": 0.170,
    },
    "organic": {
        "flank_rms_max_mm": 0.100,
        "flank_p95_max_mm": 0.200,
        "le_root_rms_max_mm": 0.150,
        "le_root_p95_max_mm": 0.300,
    },
    "rough_scan": {
        "flank_rms_max_mm": 0.250,
        "flank_p95_max_mm": 0.500,
        "le_root_rms_max_mm": 0.350,
        "le_root_p95_max_mm": 0.700,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_frame() -> Frame:
    u = np.array([0.0, 0.0, 1.0], dtype=float)
    e1, e2 = _basis(u)
    return Frame(a0=np.zeros(3, dtype=float), u=u, e1=e1, e2=e2)


def _as_zr(arr: Any, name: str) -> np.ndarray:
    pts = np.asarray(arr, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError(f"{name} must be an (N, 2) array of (z, r) with N >= 2; got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{name} contains non-finite values")
    return pts.copy()


def _wrap_angle(theta: np.ndarray | float) -> np.ndarray:
    return (np.asarray(theta, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def _open_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    """Clamped uniform knot vector on [0, 1] with length n_ctrl + degree + 1."""
    if n_ctrl <= degree:
        raise ValueError(f"n_ctrl ({n_ctrl}) must be > degree ({degree})")
    n_internal = n_ctrl - degree - 1
    if n_internal > 0:
        internal = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
    else:
        internal = np.empty(0, dtype=float)
    return np.concatenate([
        np.zeros(degree + 1, dtype=float),
        internal,
        np.ones(degree + 1, dtype=float),
    ])


def _bspline_basis_matrix(t: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    """Exact Cox-de Boor B-spline basis matrix B[i, j] = N_{j, degree}(t[i])."""
    t = np.clip(np.asarray(t, dtype=float).ravel(), float(knots[0]), float(knots[-1]))
    n_ctrl = len(knots) - degree - 1
    m = len(t)
    # Degree 0
    B = np.zeros((m, n_ctrl + degree), dtype=float)
    for j in range(n_ctrl + degree):
        k0, k1 = knots[j], knots[j + 1]
        if j == n_ctrl - 1:
            mask = (t >= k0) & (t <= k1)
        else:
            mask = (t >= k0) & (t < k1)
        B[mask, j] = 1.0
    # Ensure t == knots[-1] activates the last clamped basis function
    at_end = t >= knots[-1]
    if np.any(at_end):
        B[at_end, :] = 0.0
        B[at_end, n_ctrl - 1] = 1.0

    for p in range(1, degree + 1):
        n_cols = n_ctrl + degree - p
        Bn = np.zeros((m, n_cols), dtype=float)
        for j in range(n_cols):
            d1 = knots[j + p] - knots[j]
            d2 = knots[j + p + 1] - knots[j + 1]
            if d1 > 0.0:
                Bn[:, j] += ((t - knots[j]) / d1) * B[:, j]
            if d2 > 0.0:
                Bn[:, j] += ((knots[j + p + 1] - t) / d2) * B[:, j + 1]
        B = Bn
    return B


def _second_diff_matrix(n: int) -> np.ndarray:
    """(n - 2, n) second-difference matrix for curvature/fairing regularization."""
    if n < 3:
        return np.zeros((0, n), dtype=float)
    D = np.zeros((n - 2, n), dtype=float)
    for i in range(n - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    return D


def _first_diff_matrix(n: int) -> np.ndarray:
    """(n - 1, n) first-difference matrix for mixed-twist regularization."""
    if n < 2:
        return np.zeros((0, n), dtype=float)
    D = np.zeros((n - 1, n), dtype=float)
    for i in range(n - 1):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0
    return D


def _bspline_deriv_basis_matrix(
    t: np.ndarray,
    knots: np.ndarray,
    degree: int,
    order: int,
) -> np.ndarray:
    """Exact analytical B-spline derivative basis matrix B^{(order)}[i, j]."""
    from scipy.interpolate import BSpline

    t_arr = np.clip(np.asarray(t, dtype=float).ravel(), float(knots[0]), float(knots[-1]))
    n_ctrl = len(knots) - degree - 1
    out = np.zeros((len(t_arr), n_ctrl), dtype=float)
    eye = np.eye(n_ctrl, dtype=float)
    for j in range(n_ctrl):
        spl = BSpline(knots, eye[j], degree, extrapolate=False)
        out[:, j] = np.nan_to_num(spl.derivative(order)(t_arr), nan=0.0)
    return out


def _check_occ_solid(shape: Any) -> dict[str, Any]:
    """Verify OCC TopAbs_SOLID validity, BRepCheck_Analyzer, free edges, and volume."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    from .hybrid_export import _count_free_edges

    n_solids = 0
    exp_s = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp_s.More():
        n_solids += 1
        exp_s.Next()

    free_edges = int(_count_free_edges(shape))
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    volume = float(props.Mass())
    brep_valid = bool(BRepCheck_Analyzer(shape).IsValid())
    return {
        "n_solids": n_solids,
        "brep_valid": brep_valid,
        "free_edges": free_edges,
        "volume_mm3": round(volume, 6),
        "valid_solid": bool(n_solids >= 1 and brep_valid and free_edges == 0 and volume > 0.0),
    }


# ---------------------------------------------------------------------------
# 3B.1 — Decouple axisymmetric hub/shroud meridians & nose-cone/root-fillet
# ---------------------------------------------------------------------------

@dataclass
class DecoupledMeridians:
    """Decoupled axisymmetric hub/shroud meridians, nose-cone cap, and root-fillet band."""

    nose_cone_zr: np.ndarray          # (N_nose, 2) (z, r) with r <= nose_cone_r_max
    hub_meridian_zr: np.ndarray       # (N_hub, 2) (z, r) with r > nose_cone_r_max
    shroud_meridian_zr: np.ndarray    # (N_shroud, 2) (z, r)
    nose_cone_r_max: float
    root_fillet_v_min: float
    cusp_count: int
    pole_spike: bool
    pinched_transition: bool
    monotonic_nose_transition: bool
    min_passage_height_mm: float
    hub_radius_range_mm: tuple[float, float]
    shroud_radius_range_mm: tuple[float, float]
    occ_hub_shape: Any = None
    occ_hub_check: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "nose_cone_points": int(len(self.nose_cone_zr)),
            "hub_meridian_points": int(len(self.hub_meridian_zr)),
            "shroud_meridian_points": int(len(self.shroud_meridian_zr)),
            "nose_cone_r_max": float(self.nose_cone_r_max),
            "root_fillet_v_min": float(self.root_fillet_v_min),
            "cusp_count": int(self.cusp_count),
            "pole_spike": bool(self.pole_spike),
            "pinched_transition": bool(self.pinched_transition),
            "monotonic_nose_transition": bool(self.monotonic_nose_transition),
            "min_passage_height_mm": round(float(self.min_passage_height_mm), 6),
            "hub_radius_range_mm": [round(self.hub_radius_range_mm[0], 6), round(self.hub_radius_range_mm[1], 6)],
            "shroud_radius_range_mm": [round(self.shroud_radius_range_mm[0], 6), round(self.shroud_radius_range_mm[1], 6)],
            "occ_hub_check": self.occ_hub_check,
        }


def _order_from_nose_tip(zr: np.ndarray) -> np.ndarray:
    """Order meridional (z, r) points monotonically from the nose tip (smallest r) outward."""
    # Sort by z first; if the nose (smallest r) is at the high-z end (impeller eye
    # convention in meshsolid.impeller), reverse so index 0 is the nose tip.
    order = np.argsort(zr[:, 0], kind="mergesort")
    pts = zr[order]
    if pts[-1, 1] < pts[0, 1]:
        pts = pts[::-1].copy()
    return pts


def _build_occ_hub_solid(
    ordered_hub_zr: np.ndarray,
    frame: Frame,
    *,
    back_z: float | None = None,
    bore_r: float = 0.0,
) -> tuple[Any, dict[str, Any]]:
    """Build a closed axisymmetric OCC hub solid via _revolve_profile."""
    # Convert (z, r) -> (r, z) for _revolve_profile
    rz = np.column_stack([ordered_hub_zr[:, 1], ordered_hub_zr[:, 0]])
    r_axis = max(0.0, float(bore_r))
    # Clamp tiny pole radii cleanly onto the axis if within 1e-4 mm
    rz[:, 0] = np.where(rz[:, 0] < r_axis + 1e-4, r_axis, rz[:, 0])
    # Deduplicate consecutive close points via impeller._dedupe_profile_points
    p3 = np.column_stack([rz[:, 0], np.zeros(len(rz)), rz[:, 1]])
    p3_clean = _dedupe_profile_points(p3, tol=1e-4)
    rz_clean = np.column_stack([p3_clean[:, 0], p3_clean[:, 2]])
    if len(rz_clean) < 2:
        raise ValueError("hub meridian collapsed to fewer than 2 distinct points")

    r_start, z_start = float(rz_clean[0, 0]), float(rz_clean[0, 1])
    r_end, z_end = float(rz_clean[-1, 0]), float(rz_clean[-1, 1])

    if back_z is None:
        # Place back face slightly behind the outer rim end if z_end == z_start
        if abs(z_end - z_start) < 1e-3:
            z_back = z_end - 2.0
        else:
            # Extend back face away from nose tip by a small flange thickness
            sign = -1.0 if z_end < z_start else 1.0
            z_back = z_end + sign * max(1.5, 0.05 * abs(z_end - z_start))
    else:
        z_back = float(back_z)
        if abs(z_back - z_start) < 1e-3:
            raise ValueError("back_z cannot coincide with nose-cone tip z")

    edges2d: list[tuple[Any, ...]] = []
    # 1. Axis / bore line from back face to nose tip
    edges2d.append(("line", (r_axis, z_back), (r_axis, z_start)))
    # 2. Optional nose-tip flat cap if curve starts off-axis
    if r_start > r_axis + 1e-4:
        edges2d.append(("line", (r_axis, z_start), (r_start, z_start)))
    # 3. Hub meridian curve (nose tip -> outer rim)
    if len(rz_clean) == 2:
        edges2d.append(("line", (r_start, z_start), (r_end, z_end)))
    else:
        edges2d.append(("curve", rz_clean))
    # 4. Outer rim vertical/axial drop to back face
    if abs(z_end - z_back) > 1e-4:
        edges2d.append(("line", (r_end, z_end), (r_end, z_back)))
    # 5. Back face closing line to axis
    edges2d.append(("line", (r_end, z_back), (r_axis, z_back)))

    shape = _revolve_profile(frame, edges2d)
    chk = _check_occ_solid(shape)
    return shape, chk


def decouple_hub_shroud_and_nose_cone(
    hub_zr: Any,
    shroud_zr: Any,
    *,
    nose_cone_r_max: float | None = None,
    root_fillet_v_min: float = 0.08,
    cusp_angle_deg: float = 25.0,
    min_passage_height_tol_mm: float = 0.25,
    frame: Frame | None = None,
    build_occ_hub: bool = True,
    back_z: float | None = None,
    bore_r: float = 0.0,
) -> DecoupledMeridians:
    """Split axisymmetric hub/shroud meridians from the nose-cone pole cap and
    root-fillet transition band before blade surface fitting.

    Verifies that axial cross-sections at the nose-cone junction have no cusps,
    pole spikes, or pinched transitions, and optionally builds the decoupled
    OCC revolved hub solid.
    """
    hub = _order_from_nose_tip(_as_zr(hub_zr, "hub_zr"))
    shroud = _order_from_nose_tip(_as_zr(shroud_zr, "shroud_zr"))
    if not (0.0 <= root_fillet_v_min < 0.5):
        raise ValueError(f"root_fillet_v_min must lie in [0, 0.5); got {root_fillet_v_min}")

    r_min = float(np.min(hub[:, 1]))
    r_max = float(np.max(hub[:, 1]))
    if nose_cone_r_max is None:
        nose_cone_r_max = r_min + 0.15 * max(r_max - r_min, 1e-6)
    nose_cone_r_max = float(nose_cone_r_max)

    nose_mask = hub[:, 1] <= nose_cone_r_max
    nose_cone_zr = hub[nose_mask].copy()
    hub_meridian_zr = hub[~nose_mask].copy()

    # Check pole spikes: negative radius or sharp radial jump near pole
    pole_spike = bool(np.any(hub[:, 1] < -1e-6))
    dr = np.diff(hub[:, 1])
    dz = np.diff(hub[:, 0])
    ds = np.hypot(dz, dr)
    valid_seg = ds > 1e-9

    # Monotonic radius transition across the nose-cone junction (dr >= 0 from tip outward)
    junction_band = hub[:, 1] <= nose_cone_r_max * 1.5 + 1e-6
    j_idx = np.where(junction_band)[0]
    if len(j_idx) >= 2:
        j_end = min(int(j_idx[-1]) + 1, len(hub) - 1)
        dr_j = np.diff(hub[: j_end + 1, 1])
        monotonic_nose_transition = bool(np.all(dr_j >= -1e-6))
        if np.any(dr_j < -0.05 * max(nose_cone_r_max, 1.0)):
            pole_spike = True
    else:
        monotonic_nose_transition = bool(np.all(dr >= -1e-6))

    # Cusp detection along the meridional curve (especially at the nose-cone junction)
    cusp_count = 0
    if len(hub) >= 3:
        tangents = np.column_stack([dz, dr])
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        good = norms.ravel() > 1e-9
        if np.sum(good) >= 2:
            unit_t = tangents[good] / norms[good]
            dots = np.clip(np.einsum("ij,ij->i", unit_t[:-1], unit_t[1:]), -1.0, 1.0)
            angles_deg = np.degrees(np.arccos(dots))
            cusp_count = int(np.sum(angles_deg > float(cusp_angle_deg)))
            # Detect a pole spike if the first segment reverses sharply (> 60 deg)
            if len(angles_deg) > 0 and angles_deg[0] > 60.0 and len(nose_cone_zr) > 0:
                pole_spike = True

    # Pinched transition check: compare shroud radius vs hub radius over overlapping z
    z_lo = max(float(np.min(hub[:, 0])), float(np.min(shroud[:, 0])))
    z_hi = min(float(np.max(hub[:, 0])), float(np.max(shroud[:, 0])))
    if z_hi > z_lo + 1e-6:
        z_eval = np.linspace(z_lo, z_hi, 64)
        hub_z_sort = hub[np.argsort(hub[:, 0])]
        shr_z_sort = shroud[np.argsort(shroud[:, 0])]
        r_h = np.interp(z_eval, hub_z_sort[:, 0], hub_z_sort[:, 1])
        r_s = np.interp(z_eval, shr_z_sort[:, 0], shr_z_sort[:, 1])
        heights = r_s - r_h
        min_passage_height_mm = float(np.min(heights))
        pinched_transition = bool(min_passage_height_mm < float(min_passage_height_tol_mm))
    else:
        # Compare meridional radial gap when axial spans don't overlap
        min_passage_height_mm = float(np.min(shroud[:, 1]) - np.max(hub[:, 1]))
        pinched_transition = bool(min_passage_height_mm < float(min_passage_height_tol_mm))

    occ_shape = None
    occ_check = None
    if build_occ_hub:
        active_frame = frame if frame is not None else _default_frame()
        occ_shape, occ_check = _build_occ_hub_solid(
            hub, active_frame, back_z=back_z, bore_r=bore_r
        )

    return DecoupledMeridians(
        nose_cone_zr=nose_cone_zr,
        hub_meridian_zr=hub_meridian_zr,
        shroud_meridian_zr=shroud,
        nose_cone_r_max=nose_cone_r_max,
        root_fillet_v_min=float(root_fillet_v_min),
        cusp_count=cusp_count,
        pole_spike=pole_spike,
        pinched_transition=pinched_transition,
        monotonic_nose_transition=monotonic_nose_transition,
        min_passage_height_mm=min_passage_height_mm,
        hub_radius_range_mm=(float(np.min(hub[:, 1])), float(np.max(hub[:, 1]))),
        shroud_radius_range_mm=(float(np.min(shroud[:, 1])), float(np.max(shroud[:, 1]))),
        occ_hub_shape=occ_shape,
        occ_hub_check=occ_check,
    )


def trim_blade_to_hub_shroud(
    blade_rz: Any,
    decoupled: DecoupledMeridians,
    *,
    include_root_fillet: bool = False,
) -> np.ndarray:
    """Return boolean mask of blade (z, r) points lying cleanly outside the
    decoupled nose-cone cap and between the hub and shroud meridians."""
    pts = _as_zr(blade_rz, "blade_rz")
    hub_all = np.vstack([decoupled.nose_cone_zr, decoupled.hub_meridian_zr]) if len(decoupled.nose_cone_zr) else decoupled.hub_meridian_zr
    hub_s = hub_all[np.argsort(hub_all[:, 0])]
    shr_s = decoupled.shroud_meridian_zr[np.argsort(decoupled.shroud_meridian_zr[:, 0])]

    r_h = np.interp(pts[:, 0], hub_s[:, 0], hub_s[:, 1])
    r_s = np.interp(pts[:, 0], shr_s[:, 0], shr_s[:, 1])
    span = np.maximum(r_s - r_h, 1e-6)
    v = (pts[:, 1] - r_h) / span
    v_lo = 0.0 if include_root_fillet else decoupled.root_fillet_v_min
    return (pts[:, 1] > decoupled.nose_cone_r_max) & (v >= v_lo - 1e-9) & (v <= 1.0 + 1e-9)


# ---------------------------------------------------------------------------
# 3B.2 — Shared (u, v) blade parameterization across all passages
# ---------------------------------------------------------------------------

@dataclass
class SharedUVFrame:
    """Canonical shared camber/meanline (u, v) frame shared across all N passages."""

    n_blades: int
    sector_angle_rad: float
    theta_ref_rad: float
    u_grid: np.ndarray                # (n_u,) in [0, 1], LE -> TE
    v_grid: np.ndarray                # (n_v,) in [0, 1], hub -> shroud
    camber_theta_grid: np.ndarray     # (n_u, n_v) shared camber angle (rad)
    z_le: float
    z_te: float
    hub_zr: np.ndarray
    shroud_zr: np.ndarray
    frame: Frame


@dataclass
class ParameterizedPassages:
    """All N blade passages parameterized on the identical shared (u_grid, v_grid)."""

    shared_frame: SharedUVFrame
    passages: list[dict[str, Any]]
    u_grids_identical: bool
    v_grids_identical: bool
    max_passage_phase_mismatch_rad: float
    max_passage_phase_mismatch_deg: float
    iso_curve_kink_count: int

    def summary(self) -> dict[str, Any]:
        return {
            "n_passages": len(self.passages),
            "u_grid_len": int(len(self.shared_frame.u_grid)),
            "v_grid_len": int(len(self.shared_frame.v_grid)),
            "u_grids_identical": bool(self.u_grids_identical),
            "v_grids_identical": bool(self.v_grids_identical),
            "max_passage_phase_mismatch_rad": round(float(self.max_passage_phase_mismatch_rad), 8),
            "max_passage_phase_mismatch_deg": round(float(self.max_passage_phase_mismatch_deg), 6),
            "iso_curve_kink_count": int(self.iso_curve_kink_count),
        }


def _normalize_passage_cyl(
    pts: Any,
    frame: Frame,
    coords: str = "cyl",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 4:
        raise ValueError(f"Each passage must be an (M, 3) array with M >= 4; got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Passage points contain non-finite values")
    if coords == "world":
        return frame.local(arr)
    if coords == "cyl":
        return arr[:, 0], arr[:, 1], arr[:, 2]
    raise ValueError(f"coords must be 'cyl' or 'world'; got {coords!r}")


def _compute_uv(
    r: np.ndarray,
    z: np.ndarray,
    z_le: float,
    z_te: float,
    hub_s: np.ndarray,
    shr_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    dz = z_te - z_le
    if abs(dz) < 1e-9:
        raise ValueError("Degenerate axial span (z_le == z_te)")
    u = np.clip((z - z_le) / dz, 0.0, 1.0)
    r_h = np.interp(z, hub_s[:, 0], hub_s[:, 1])
    r_s = np.interp(z, shr_s[:, 0], shr_s[:, 1])
    span = np.maximum(r_s - r_h, 1e-6)
    v = np.clip((r - r_h) / span, 0.0, 1.0)
    return u, v


def _fit_poly_surface_uv(
    u: np.ndarray,
    v: np.ndarray,
    y: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    deg_u: int = 3,
    deg_v: int = 2,
    reg: float = 1e-6,
) -> np.ndarray:
    """Low-degree regularized tensor-product polynomial fit for shared camber meanline."""
    cols = []
    for i in range(deg_u + 1):
        ui = u ** i
        for j in range(deg_v + 1):
            cols.append(ui * (v ** j))
    A = np.column_stack(cols)
    ata = A.T @ A + reg * np.eye(A.shape[1])
    coef = np.linalg.solve(ata, A.T @ y)

    UU, VV = np.meshgrid(u_grid, v_grid, indexing="ij")
    out = np.zeros_like(UU, dtype=float)
    idx = 0
    for i in range(deg_u + 1):
        ui = UU ** i
        for j in range(deg_v + 1):
            out += coef[idx] * ui * (VV ** j)
            idx += 1
    return out


def build_shared_uv_frame(
    passage_points: list[Any],
    n_blades: int,
    hub_zr: Any,
    shroud_zr: Any,
    *,
    coords: str = "cyl",
    n_u: int = 25,
    n_v: int = 17,
    z_le: float | None = None,
    z_te: float | None = None,
    frame: Frame | None = None,
) -> SharedUVFrame:
    """Build a single shared camber/meanline (u, v) frame across all blade passages.

    u in [0, 1] runs leading edge -> trailing edge; v in [0, 1] runs hub -> shroud.
    """
    if n_blades < 1:
        raise ValueError(f"n_blades must be >= 1; got {n_blades}")
    if len(passage_points) != n_blades:
        raise ValueError(
            f"Expected {n_blades} passage point sets; got {len(passage_points)}"
        )
    active_frame = frame if frame is not None else _default_frame()
    hub = _as_zr(hub_zr, "hub_zr")
    shroud = _as_zr(shroud_zr, "shroud_zr")
    hub_s = hub[np.argsort(hub[:, 0])]
    shr_s = shroud[np.argsort(shroud[:, 0])]
    sector_angle = 2.0 * math.pi / float(n_blades)

    cyl_list = [_normalize_passage_cyl(p, active_frame, coords=coords) for p in passage_points]
    all_z = np.concatenate([c[2] for c in cyl_list])
    if z_le is None:
        # In impeller.py convention eye/LE is at max z, TE at min z; if hub nose
        # is at low z, LE is min z. Follow _order_from_nose_tip(hub).
        hub_ord = _order_from_nose_tip(hub)
        if hub_ord[0, 0] > hub_ord[-1, 0]:
            z_le = float(np.max(all_z))
            z_te = float(np.min(all_z)) if z_te is None else float(z_te)
        else:
            z_le = float(np.min(all_z))
            z_te = float(np.max(all_z)) if z_te is None else float(z_te)
    elif z_te is None:
        z_te = float(np.max(all_z)) if abs(float(np.max(all_z)) - z_le) > abs(float(np.min(all_z)) - z_le) else float(np.min(all_z))

    # Reference angle from passage 0 near the leading edge (u <= 0.15)
    r0, th0, z0 = cyl_list[0]
    u0, _ = _compute_uv(r0, z0, float(z_le), float(z_te), hub_s, shr_s)
    le_mask = u0 <= 0.15
    th_le = th0[le_mask] if np.any(le_mask) else th0
    theta_ref = float(np.arctan2(np.mean(np.sin(th_le)), np.mean(np.cos(th_le))))

    # Fold every passage k into canonical sector 0
    u_all: list[np.ndarray] = []
    v_all: list[np.ndarray] = []
    th_all: list[np.ndarray] = []
    for k, (rk, thk, zk) in enumerate(cyl_list):
        uk, vk = _compute_uv(rk, zk, float(z_le), float(z_te), hub_s, shr_s)
        th_fold = _wrap_angle(thk - theta_ref - k * sector_angle)
        u_all.append(uk)
        v_all.append(vk)
        th_all.append(th_fold)

    u_cat = np.concatenate(u_all)
    v_cat = np.concatenate(v_all)
    th_cat = np.concatenate(th_all)

    u_grid = np.linspace(0.0, 1.0, int(n_u))
    v_grid = np.linspace(0.0, 1.0, int(n_v))
    camber_theta_grid = _fit_poly_surface_uv(u_cat, v_cat, th_cat, u_grid, v_grid)

    return SharedUVFrame(
        n_blades=int(n_blades),
        sector_angle_rad=sector_angle,
        theta_ref_rad=theta_ref,
        u_grid=u_grid,
        v_grid=v_grid,
        camber_theta_grid=camber_theta_grid,
        z_le=float(z_le),
        z_te=float(z_te),
        hub_zr=hub_s,
        shroud_zr=shr_s,
        frame=active_frame,
    )


def _count_grid_kinks(grid: np.ndarray, u_grid: np.ndarray, v_grid: np.ndarray, kink_deg: float = 15.0) -> int:
    """Count slope-change kinks along constant-u and constant-v iso-curves."""
    kinks = 0
    # Along u (fixed v)
    du = np.diff(u_grid)
    for j in range(grid.shape[1]):
        dy = np.diff(grid[:, j])
        t = np.column_stack([du, dy])
        n = np.linalg.norm(t, axis=1, keepdims=True)
        good = n.ravel() > 1e-12
        if np.sum(good) >= 2:
            ut = t[good] / n[good]
            ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ut[:-1], ut[1:]), -1.0, 1.0)))
            kinks += int(np.sum(ang > kink_deg))
    # Along v (fixed u)
    dv = np.diff(v_grid)
    for i in range(grid.shape[0]):
        dy = np.diff(grid[i, :])
        t = np.column_stack([dv, dy])
        n = np.linalg.norm(t, axis=1, keepdims=True)
        good = n.ravel() > 1e-12
        if np.sum(good) >= 2:
            ut = t[good] / n[good]
            ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ut[:-1], ut[1:]), -1.0, 1.0)))
            kinks += int(np.sum(ang > kink_deg))
    return kinks


def parameterize_blade_passages(
    passage_points: list[Any],
    shared_frame: SharedUVFrame,
    *,
    coords: str = "cyl",
    kink_angle_deg: float = 15.0,
) -> ParameterizedPassages:
    """Parameterize every blade passage onto the identical shared (u_grid, v_grid)
    knots using the shared camber/meanline frame."""
    if len(passage_points) != shared_frame.n_blades:
        raise ValueError(
            f"Expected {shared_frame.n_blades} passages; got {len(passage_points)}"
        )

    passages: list[dict[str, Any]] = []
    phase_mismatches: list[float] = []
    total_kinks = 0

    for k, pts in enumerate(passage_points):
        rk, thk, zk = _normalize_passage_cyl(pts, shared_frame.frame, coords=coords)
        uk, vk = _compute_uv(
            rk, zk, shared_frame.z_le, shared_frame.z_te,
            shared_frame.hub_zr, shared_frame.shroud_zr,
        )
        # Unwrap relative to passage k's expected angular sector
        th_rel = _wrap_angle(thk - shared_frame.theta_ref_rad - k * shared_frame.sector_angle_rad)
        # Fit passage camber on the exact shared (u_grid, v_grid)
        theta_grid_k = _fit_poly_surface_uv(
            uk, vk, th_rel, shared_frame.u_grid, shared_frame.v_grid
        )
        delta_camber = theta_grid_k - shared_frame.camber_theta_grid
        phase_err = float(np.max(np.abs(delta_camber)))
        phase_mismatches.append(phase_err)
        total_kinks += _count_grid_kinks(
            theta_grid_k, shared_frame.u_grid, shared_frame.v_grid, kink_deg=kink_angle_deg
        )
        passages.append({
            "passage_index": k,
            "sector_offset_rad": float(k * shared_frame.sector_angle_rad),
            "u_grid": shared_frame.u_grid.copy(),
            "v_grid": shared_frame.v_grid.copy(),
            "theta_rel_grid": theta_grid_k,
            "delta_camber_grid": delta_camber,
            "max_phase_mismatch_rad": phase_err,
        })

    u_identical = all(np.array_equal(p["u_grid"], shared_frame.u_grid) for p in passages)
    v_identical = all(np.array_equal(p["v_grid"], shared_frame.v_grid) for p in passages)
    max_rad = max(phase_mismatches) if phase_mismatches else 0.0

    return ParameterizedPassages(
        shared_frame=shared_frame,
        passages=passages,
        u_grids_identical=u_identical,
        v_grids_identical=v_identical,
        max_passage_phase_mismatch_rad=max_rad,
        max_passage_phase_mismatch_deg=math.degrees(max_rad),
        iso_curve_kink_count=total_kinks,
    )


# ---------------------------------------------------------------------------
# 3B.3 — Regularized low-span B-spline fit with C1/G1 root-fillet tangency
# ---------------------------------------------------------------------------

@dataclass
class RegularizedBladeBSpline:
    """Disciplined low-span B-spline blade surface solved with second-derivative
    curvature regularization and C1/G1 root-fillet tangency (zero smoothing)."""

    degree_u: int
    degree_v: int
    n_ctrl_u: int
    n_ctrl_v: int
    knots_u: np.ndarray
    knots_v: np.ndarray
    ctrl_pts: np.ndarray              # (n_ctrl_u, n_ctrl_v) scalar field
    lambda_u: float
    lambda_v: float
    lambda_uv: float
    fit_rms: float
    curvature_sign_reversals: int
    max_abs_d2u: float
    rms_d2u: float
    root_g1_angle_deg: float
    g1_tol_deg: float
    smoothing_applied: bool = False
    grid_interp_nonfinite_filled: int = 0
    grid_bounds_clamped: bool = False

    def evaluate(self, u: Any, v: Any) -> np.ndarray:
        u_arr, v_arr = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        Bu = _bspline_basis_matrix(u_arr.ravel(), self.knots_u, self.degree_u)
        Bv = _bspline_basis_matrix(v_arr.ravel(), self.knots_v, self.degree_v)
        # Efficient evaluation: sum_{a,b} Bu[i, a] * ctrl_pts[a, b] * Bv[i, b]
        val = np.einsum("ia,ab,ib->i", Bu, self.ctrl_pts, Bv)
        return val.reshape(u_arr.shape)

    def evaluate_grid(self, u_grid: np.ndarray, v_grid: np.ndarray) -> np.ndarray:
        Bu = _bspline_basis_matrix(u_grid, self.knots_u, self.degree_u)
        Bv = _bspline_basis_matrix(v_grid, self.knots_v, self.degree_v)
        return Bu @ self.ctrl_pts @ Bv.T

    def root_dv(self, u_samples: np.ndarray) -> np.ndarray:
        """Exact partial derivative dS/dv(u, 0) at the root-fillet boundary v = 0."""
        denom = float(self.knots_v[self.degree_v + 1] - self.knots_v[1])
        factor = float(self.degree_v) / max(denom, 1e-12)
        Bu = _bspline_basis_matrix(u_samples, self.knots_u, self.degree_u)
        dc = self.ctrl_pts[:, 1] - self.ctrl_pts[:, 0]
        return factor * (Bu @ dc)

    def summary(self) -> dict[str, Any]:
        return {
            "degree_u": self.degree_u,
            "degree_v": self.degree_v,
            "n_ctrl_u": self.n_ctrl_u,
            "n_ctrl_v": self.n_ctrl_v,
            "lambda_u": self.lambda_u,
            "lambda_v": self.lambda_v,
            "lambda_uv": self.lambda_uv,
            "fit_rms": round(self.fit_rms, 6),
            "curvature_sign_reversals": int(self.curvature_sign_reversals),
            "max_abs_d2u": round(self.max_abs_d2u, 6),
            "rms_d2u": round(self.rms_d2u, 6),
            "root_g1_angle_deg": round(self.root_g1_angle_deg, 6),
            "g1_tol_deg": float(self.g1_tol_deg),
            "smoothing_applied": False,
            "grid_interp_nonfinite_filled": int(self.grid_interp_nonfinite_filled),
            "grid_bounds_clamped": bool(self.grid_bounds_clamped),
        }


def _curvature_comb_metrics(
    surf_grid: np.ndarray,
    u_grid: np.ndarray,
    eps_ratio: float = 0.05,
) -> tuple[int, float, float]:
    """Compute chordwise second-derivative curvature comb metrics (no smoothing)."""
    du = float(u_grid[1] - u_grid[0])
    d2u = np.diff(surf_grid, n=2, axis=0) / (du ** 2)
    max_abs = float(np.max(np.abs(d2u))) if d2u.size else 0.0
    rms_d2u = float(np.sqrt(np.mean(d2u ** 2))) if d2u.size else 0.0
    thresh = max(1e-6, eps_ratio * max_abs)
    reversals = 0
    for j in range(d2u.shape[1]):
        col = d2u[:, j]
        sig = np.where(np.abs(col) > thresh, np.sign(col), 0.0)
        nz = sig[sig != 0.0]
        if len(nz) >= 2:
            reversals += int(np.sum(nz[:-1] * nz[1:] < 0.0))
    return reversals, max_abs, rms_d2u


def fit_regularized_blade_bspline(
    u: Any,
    v: Any,
    y: Any,
    *,
    degree_u: int = 3,
    degree_v: int = 3,
    n_ctrl_u: int = 7,
    n_ctrl_v: int = 5,
    lambda_u: float = 1e-4,
    lambda_v: float = 1e-4,
    lambda_uv: float = 1e-5,
    root_tangent_v: float | np.ndarray | None = None,
    g1_tol_deg: float = 2.0,
    grid_interp_nonfinite_filled: int = 0,
    grid_bounds_clamped: bool = False,
) -> RegularizedBladeBSpline:
    """Fit a low-span B-spline surface using penalized least squares with
    second-derivative curvature regularization and exact C1/G1 root-fillet
    tangency at v = 0.

    No post-fit smoothing pass is ever applied.
    """
    u_arr, v_arr, y_arr = np.broadcast_arrays(
        np.asarray(u, dtype=float),
        np.asarray(v, dtype=float),
        np.asarray(y, dtype=float),
    )
    u_flat = u_arr.ravel()
    v_flat = v_arr.ravel()
    y_flat = y_arr.ravel()
    finite = np.isfinite(u_flat) & np.isfinite(v_flat) & np.isfinite(y_flat)
    if np.sum(finite) < (degree_u + 1) * (degree_v + 1):
        raise ValueError("Insufficient finite samples for B-spline fit")
    u_flat = np.clip(u_flat[finite], 0.0, 1.0)
    v_flat = np.clip(v_flat[finite], 0.0, 1.0)
    y_flat = y_flat[finite]

    if n_ctrl_u <= degree_u or n_ctrl_v <= degree_v:
        raise ValueError("n_ctrl_u > degree_u and n_ctrl_v > degree_v are required")

    knots_u = _open_uniform_knots(n_ctrl_u, degree_u)
    knots_v = _open_uniform_knots(n_ctrl_v, degree_v)

    Bu = _bspline_basis_matrix(u_flat, knots_u, degree_u)
    Bv = _bspline_basis_matrix(v_flat, knots_v, degree_v)
    # Row-wise Kronecker product: B[i, a * n_ctrl_v + b] = Bu[i, a] * Bv[i, b]
    B = (Bu[:, :, None] * Bv[:, None, :]).reshape(len(u_flat), n_ctrl_u * n_ctrl_v)

    # Continuous second-derivative curvature/fairing regularization:
    # integral (d^2 S / du^2)^2 du dv + integral (d^2 S / dv^2)^2 du dv + mixed twist
    q_u = np.linspace(0.0, 1.0, 25)
    q_v = np.linspace(0.0, 1.0, 17)
    w_q = 1.0 / float(len(q_u) * len(q_v))

    Bu0_q = _bspline_basis_matrix(q_u, knots_u, degree_u)
    Bv0_q = _bspline_basis_matrix(q_v, knots_v, degree_v)
    Bu2_q = _bspline_deriv_basis_matrix(q_u, knots_u, degree_u, 2) if degree_u >= 2 else np.zeros_like(Bu0_q)
    Bv2_q = _bspline_deriv_basis_matrix(q_v, knots_v, degree_v, 2) if degree_v >= 2 else np.zeros_like(Bv0_q)
    Bu1_q = _bspline_deriv_basis_matrix(q_u, knots_u, degree_u, 1) if degree_u >= 1 else np.zeros_like(Bu0_q)
    Bv1_q = _bspline_deriv_basis_matrix(q_v, knots_v, degree_v, 1) if degree_v >= 1 else np.zeros_like(Bv0_q)

    # Exact Gram matrices via Kronecker identity: (A kron B)^T (A kron B) = (A^T A) kron (B^T B)
    scale = float(len(u_flat)) * w_q
    H = B.T @ B
    if lambda_u > 0.0:
        H = H + (scale * float(lambda_u)) * np.kron(Bu2_q.T @ Bu2_q, Bv0_q.T @ Bv0_q)
    if lambda_v > 0.0:
        H = H + (scale * float(lambda_v)) * np.kron(Bu0_q.T @ Bu0_q, Bv2_q.T @ Bv2_q)
    if lambda_uv > 0.0:
        H = H + (scale * float(lambda_uv)) * np.kron(Bu1_q.T @ Bu1_q, Bv1_q.T @ Bv1_q)
    H = H + 1e-12 * np.eye(n_ctrl_u * n_ctrl_v)
    rhs = B.T @ y_flat

    # Exact C1/G1 root-fillet tangency constraint at v = 0:
    # For a clamped B-spline, dS/dv(u, 0) = (p_v / (t_v[p_v+1] - t_v[1])) * sum_a N_a(u) * (C[a, 1] - C[a, 0]).
    # Eliminating C[:, 1] = C[:, 0] + delta_v * target_dv enforces exact G1 tangency everywhere along v = 0.
    u_check = np.linspace(0.0, 1.0, 41)
    if root_tangent_v is not None:
        if np.ndim(root_tangent_v) == 0:
            target_dv_ctrl = np.full(n_ctrl_u, float(root_tangent_v), dtype=float)
            target_dv_eval = np.full_like(u_check, float(root_tangent_v), dtype=float)
        else:
            tv = np.asarray(root_tangent_v, dtype=float).ravel()
            if len(tv) == n_ctrl_u:
                target_dv_ctrl = tv.copy()
                target_dv_eval = _bspline_basis_matrix(u_check, knots_u, degree_u) @ target_dv_ctrl
            else:
                # Project sampled target tangent onto the u-basis
                u_t = np.linspace(0.0, 1.0, len(tv))
                Bu_t = _bspline_basis_matrix(u_t, knots_u, degree_u)
                target_dv_ctrl = np.linalg.lstsq(Bu_t, tv, rcond=None)[0]
                target_dv_eval = np.interp(u_check, u_t, tv)

        step_v = float(knots_v[degree_v + 1] - knots_v[1]) / float(degree_v)
        # Affine map c = M @ z + c0 where z drops column b = 1 for every row a
        n_free = n_ctrl_u * (n_ctrl_v - 1)
        M = np.zeros((n_ctrl_u * n_ctrl_v, n_free), dtype=float)
        c0 = np.zeros(n_ctrl_u * n_ctrl_v, dtype=float)
        col_z = 0
        for a in range(n_ctrl_u):
            idx0 = a * n_ctrl_v + 0
            idx1 = a * n_ctrl_v + 1
            M[idx0, col_z] = 1.0
            M[idx1, col_z] = 1.0
            c0[idx1] = step_v * target_dv_ctrl[a]
            col_z += 1
            for b in range(2, n_ctrl_v):
                M[a * n_ctrl_v + b, col_z] = 1.0
                col_z += 1

        H_red = M.T @ H @ M + 1e-12 * np.eye(n_free)
        rhs_red = M.T @ (rhs - H @ c0)
        z_sol = np.linalg.solve(H_red, rhs_red)
        c_vec = M @ z_sol + c0
    else:
        c_vec = np.linalg.solve(H, rhs)
        target_dv_eval = None

    ctrl_pts = c_vec.reshape(n_ctrl_u, n_ctrl_v)
    pred = B @ c_vec
    fit_rms = float(np.sqrt(np.mean((pred - y_flat) ** 2)))

    # Evaluate curvature comb on a dense grid (no smoothing!)
    u_dense = np.linspace(0.0, 1.0, 61)
    v_dense = np.linspace(0.0, 1.0, 25)
    surf_dense = _bspline_basis_matrix(u_dense, knots_u, degree_u) @ ctrl_pts @ _bspline_basis_matrix(v_dense, knots_v, degree_v).T
    reversals, max_d2u, rms_d2u = _curvature_comb_metrics(surf_dense, u_dense)

    # Measure root-fillet G1 tangent angle at v = 0
    if target_dv_eval is not None:
        denom = float(knots_v[degree_v + 1] - knots_v[1])
        actual_dv = (float(degree_v) / max(denom, 1e-12)) * (
            _bspline_basis_matrix(u_check, knots_u, degree_u) @ (ctrl_pts[:, 1] - ctrl_pts[:, 0])
        )
        # Angle between 2D tangent vectors (1, actual_dv) and (1, target_dv)
        dot = 1.0 + actual_dv * target_dv_eval
        norm = np.hypot(1.0, actual_dv) * np.hypot(1.0, target_dv_eval)
        angles = np.degrees(np.arccos(np.clip(dot / np.maximum(norm, 1e-12), -1.0, 1.0)))
        root_g1_angle_deg = float(np.max(angles))
    else:
        root_g1_angle_deg = 0.0

    return RegularizedBladeBSpline(
        degree_u=int(degree_u),
        degree_v=int(degree_v),
        n_ctrl_u=int(n_ctrl_u),
        n_ctrl_v=int(n_ctrl_v),
        knots_u=knots_u,
        knots_v=knots_v,
        ctrl_pts=ctrl_pts,
        lambda_u=float(lambda_u),
        lambda_v=float(lambda_v),
        lambda_uv=float(lambda_uv),
        fit_rms=fit_rms,
        curvature_sign_reversals=reversals,
        max_abs_d2u=max_d2u,
        rms_d2u=rms_d2u,
        root_g1_angle_deg=root_g1_angle_deg,
        g1_tol_deg=float(g1_tol_deg),
        smoothing_applied=False,
        grid_interp_nonfinite_filled=int(grid_interp_nonfinite_filled),
        grid_bounds_clamped=bool(grid_bounds_clamped),
    )


def fit_blade_from_grid_capture(
    source: str | Path | _GridInterp2,
    *,
    n_sample_u: int = 33,
    n_sample_v: int = 21,
    degree_u: int = 3,
    degree_v: int = 3,
    n_ctrl_u: int = 7,
    n_ctrl_v: int = 5,
    lambda_u: float = 1e-4,
    lambda_v: float = 1e-4,
    lambda_uv: float = 1e-5,
    root_tangent_v: float | np.ndarray | None = None,
    g1_tol_deg: float = 2.0,
) -> RegularizedBladeBSpline:
    """Load a gridded blade capture via _GridInterp2 (preserving axis/shape/finite
    validation, nearest-finite fill, and deterministic (p, v) clamping) and fit a
    regularized low-span B-spline without any smoothing pass."""
    interp = source if isinstance(source, _GridInterp2) else _GridInterp2.from_npz(source)
    p_lo, p_hi = interp._p_bounds
    v_lo, v_hi = interp._v_bounds

    u_q = np.linspace(0.0, 1.0, int(n_sample_u))
    v_q = np.linspace(0.0, 1.0, int(n_sample_v))
    p_phys = p_lo + u_q * (p_hi - p_lo)
    v_phys = v_lo + v_q * (v_hi - v_lo)
    PP, VV = np.meshgrid(p_phys, v_phys, indexing="ij")
    G_eval = interp.ev(PP, VV)
    UU, VN = np.meshgrid(u_q, v_q, indexing="ij")

    return fit_regularized_blade_bspline(
        UU,
        VN,
        G_eval,
        degree_u=degree_u,
        degree_v=degree_v,
        n_ctrl_u=n_ctrl_u,
        n_ctrl_v=n_ctrl_v,
        lambda_u=lambda_u,
        lambda_v=lambda_v,
        lambda_uv=lambda_uv,
        root_tangent_v=root_tangent_v,
        g1_tol_deg=g1_tol_deg,
        grid_interp_nonfinite_filled=int(interp.nonfinite_filled),
        grid_bounds_clamped=True,
    )


# ---------------------------------------------------------------------------
# 3B.4 — Raw-mesh zone-split verification & handoff_parametric routing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ImpellerZoneGateSpec:
    """Separate blade-flank and leading-edge/root-fillet deviation limits (mm)."""

    accuracy_class: str
    flank_rms_max_mm: float
    flank_p95_max_mm: float
    le_root_rms_max_mm: float
    le_root_p95_max_mm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def impeller_zone_gate_spec(accuracy: str | None = "machined") -> ImpellerZoneGateSpec:
    cls = normalize_accuracy(accuracy)
    row = IMPELLER_ZONE_TABLE[cls]
    return ImpellerZoneGateSpec(
        accuracy_class=cls,
        flank_rms_max_mm=float(row["flank_rms_max_mm"]),
        flank_p95_max_mm=float(row["flank_p95_max_mm"]),
        le_root_rms_max_mm=float(row["le_root_rms_max_mm"]),
        le_root_p95_max_mm=float(row["le_root_p95_max_mm"]),
    )


def _zone_stats(arr_or_dict: Any) -> dict[str, Any]:
    if arr_or_dict is None:
        return {"n": 0, "rms": None, "p95": None, "max": None}
    if isinstance(arr_or_dict, dict):
        n = int(arr_or_dict.get("n", 0))
        rms = arr_or_dict.get("rms")
        p95 = arr_or_dict.get("p95")
        mx = arr_or_dict.get("max")
        return {
            "n": n,
            "rms": round(float(rms), 6) if rms is not None and np.isfinite(rms) else None,
            "p95": round(float(p95), 6) if p95 is not None and np.isfinite(p95) else None,
            "max": round(float(mx), 6) if mx is not None and np.isfinite(mx) else None,
        }
    arr = np.asarray(arr_or_dict, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "rms": None, "p95": None, "max": None}
    abs_arr = np.abs(arr)
    return {
        "n": int(arr.size),
        "rms": round(float(np.sqrt(np.mean(arr ** 2))), 6),
        "p95": round(float(np.percentile(abs_arr, 95)), 6),
        "max": round(float(np.max(abs_arr)), 6),
    }


def _eval_zone(name: str, src: Any, rms_limit: float, p95_limit: float) -> dict[str, Any]:
    st = _zone_stats(src)
    fail_reasons: list[str] = []
    if st["n"] <= 0 or st["rms"] is None or st["p95"] is None:
        fail_reasons.append(f"missing_{name}_measurements")
    else:
        if st["rms"] > rms_limit:
            fail_reasons.append(
                f"{name}_rms_exceeded ({st['rms']:.4f} > {rms_limit:.4f} mm)"
            )
        if st["p95"] > p95_limit:
            fail_reasons.append(
                f"{name}_p95_exceeded ({st['p95']:.4f} > {p95_limit:.4f} mm)"
            )
    return {
        **st,
        "rms_limit": float(rms_limit),
        "p95_limit": float(p95_limit),
        "passed": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
    }


def _raw_mesh_distances(points_3d: np.ndarray, raw_mesh: Any) -> np.ndarray:
    """Compute unsigned point-to-surface distances against a raw trimesh.Trimesh."""
    pts = np.asarray(points_3d, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty(0, dtype=float)
    try:
        from trimesh.proximity import closest_point
        _, dists, _ = closest_point(raw_mesh, pts)
        return np.asarray(dists, dtype=float)
    except Exception:
        # Deterministic fallback to vertex KDTree if trimesh proximity is unavailable
        from scipy.spatial import cKDTree
        verts = np.asarray(raw_mesh.vertices, dtype=float)
        dists, _ = cKDTree(verts).query(pts, k=1)
        return np.asarray(dists, dtype=float)


def evaluate_impeller_blade_zones(
    *,
    flank_deviations_mm: Any = None,
    le_root_deviations_mm: Any = None,
    rebuilt_points_3d: Any = None,
    rebuilt_u: Any = None,
    rebuilt_v: Any = None,
    raw_mesh: Any = None,
    le_u_max: float = 0.12,
    root_fillet_v_min: float = 0.08,
    accuracy: str | None = "machined",
    spec: ImpellerZoneGateSpec | None = None,
    crease_denoise: str = "off",
    n_blades: int | None = None,
    hub_radius_range_mm: tuple[float, float] | list[float] | None = None,
    shroud_radius_range_mm: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate rebuilt impeller blades strictly against the RAW input mesh with
    separate zone limits (blade_flank vs. le_root_fillet) and route persistent
    misses straight to handoff_parametric with parametric_handoff metadata."""
    cd = str(crease_denoise or "off").strip().lower()
    if cd != "off":
        raise ValueError(
            f"Stage 3B blade verification must stay pinned to the raw input mesh "
            f"(crease_denoise == 'off'); got {crease_denoise!r}"
        )

    active_spec = spec if spec is not None else impeller_zone_gate_spec(accuracy)

    # Optionally compute raw-mesh distances directly from rebuilt 3D points + (u, v)
    if (flank_deviations_mm is None or le_root_deviations_mm is None) and raw_mesh is not None:
        if rebuilt_points_3d is None or rebuilt_u is None or rebuilt_v is None:
            raise ValueError(
                "rebuilt_points_3d, rebuilt_u, and rebuilt_v are required when evaluating against raw_mesh"
            )
        pts = np.asarray(rebuilt_points_3d, dtype=float).reshape(-1, 3)
        u_arr = np.asarray(rebuilt_u, dtype=float).ravel()
        v_arr = np.asarray(rebuilt_v, dtype=float).ravel()
        if not (len(pts) == len(u_arr) == len(v_arr)):
            raise ValueError("rebuilt_points_3d, rebuilt_u, and rebuilt_v must have equal length")
        dists = _raw_mesh_distances(pts, raw_mesh)
        is_le_root = (u_arr <= float(le_u_max)) | (v_arr <= float(root_fillet_v_min))
        if flank_deviations_mm is None:
            flank_deviations_mm = dists[~is_le_root]
        if le_root_deviations_mm is None:
            le_root_deviations_mm = dists[is_le_root]

    blade_flank = _eval_zone(
        "blade_flank",
        flank_deviations_mm,
        active_spec.flank_rms_max_mm,
        active_spec.flank_p95_max_mm,
    )
    le_root_fillet = _eval_zone(
        "le_root_fillet",
        le_root_deviations_mm,
        active_spec.le_root_rms_max_mm,
        active_spec.le_root_p95_max_mm,
    )

    failed_zones: list[str] = []
    if not blade_flank["passed"]:
        failed_zones.append("blade_flank")
    if not le_root_fillet["passed"]:
        failed_zones.append("le_root_fillet")

    reasons = list(blade_flank["fail_reasons"]) + list(le_root_fillet["fail_reasons"])
    passed = len(failed_zones) == 0
    recommended_action = "accept_step" if passed else "handoff_parametric"

    hub_rng = [round(float(hub_radius_range_mm[0]), 6), round(float(hub_radius_range_mm[1]), 6)] if hub_radius_range_mm is not None else None
    shr_rng = [round(float(shroud_radius_range_mm[0]), 6), round(float(shroud_radius_range_mm[1]), 6)] if shroud_radius_range_mm is not None else None

    parametric_handoff = {
        "action": "none" if passed else "handoff_parametric",
        "n_blades": int(n_blades) if n_blades is not None else None,
        "hub_radius_range_mm": hub_rng,
        "shroud_radius_range_mm": shr_rng,
        "flank_rms_mm": blade_flank["rms"],
        "flank_p95_mm": blade_flank["p95"],
        "le_root_rms_mm": le_root_fillet["rms"],
        "le_root_p95_mm": le_root_fillet["p95"],
        "failed_zones": failed_zones,
        "reason": "all zones within limits" if passed else "; ".join(reasons),
        "deviation_reference": "raw_input_mesh",
    }

    return {
        "schema": IMPELLER_ZONE_GATE_SCHEMA_VERSION,
        "accuracy_class": active_spec.accuracy_class,
        "deviation_reference": "raw_input_mesh",
        "crease_denoise": "off",
        "smoothing_applied": False,
        "spec": active_spec.to_dict(),
        "passed": passed,
        "recommended_action": recommended_action,
        "failed_zones": failed_zones,
        "reasons": reasons,
        "blade_flank": blade_flank,
        "le_root_fillet": le_root_fillet,
        "parametric_handoff": parametric_handoff,
    }
