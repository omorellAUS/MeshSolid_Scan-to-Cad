"""MeshSolid 2.1.2 regression tests for revolve.py shoulder-chain bridging and PINION_B round-trip."""
from __future__ import annotations

import numpy as np

from meshsolid.hybrid_export import _count_free_edges
from meshsolid.manifest import build_manifest
from meshsolid.occ_util import check, shape_to_trimesh
from meshsolid.pipeline import Params
from meshsolid.revolve import (
    RevolveResult,
    _bridge_short_segments,
    _chain,
    build_revolve,
)
from meshsolid.segment import SegParams, segment


def _make_stepped_pinion_solid():
    """Synthetic PINION_A -> CAD-tessellation PINION_B style stepped shaft with a central
    gear-blank zone, lower flange, lower stub shaft, upper journals, and a small through-bore."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def cyl(r: float, z0: float, z1: float):
        return BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0.0, 0.0, z0), gp_Dir(0.0, 0.0, 1.0)),
            r,
            z1 - z0,
        ).Shape()

    # Lower stub shaft (-120..-88, r=11), lower flange (-88..-76, r=28),
    # central gear-blank zone (-76..-32, r=19.5), upper journal (-32..50, r=11),
    # upper stub shaft (50..130, r=7.25)
    body = cyl(11.0, -120.0, -88.0)
    for part in (
        cyl(28.0, -88.0, -76.0),
        cyl(19.5, -76.0, -32.0),
        cyl(11.0, -32.0, 50.0),
        cyl(7.25, 50.0, 130.0),
    ):
        body = BRepAlgoAPI_Fuse(body, part).Shape()
    # Small through-bore (r=2.4) so the revolve profile closes via the bore rather than a synthetic axis
    bore = cyl(2.4, -125.0, 135.0)
    return BRepAlgoAPI_Cut(body, bore).Shape()


def test_pinion_b_cad_tessellation_roundtrip_retains_full_span_and_volume():
    """A CAD-tessellated stepped pinion shaft (long cylinder/plane facets with end-ring vertices)
    must not drop the lower flange and stub shaft as 'shorter than 2 tol' or 'not on the profile loop'."""
    solid = _make_stepped_pinion_solid()
    mesh = shape_to_trimesh(solid, lin=0.05, ang=0.20)
    assert mesh.is_watertight
    tol = 0.03
    regions, labels, _ = segment(mesh, SegParams(tol=tol))
    res = build_revolve(mesh, regions, labels, tol=tol)

    assert res.ok, f"build_revolve failed: {res.reason}"
    assert res.brepcheck_valid is True
    assert res.n_solids == 1
    assert check(res.shape)
    assert _count_free_edges(res.shape) == 0

    # Full 250 mm axial span and volume retained (not truncated to the upper half ~27% volume)
    rel_vol_err = abs(res.volume - res.mesh_volume) / max(res.mesh_volume, 1e-6)
    assert rel_vol_err < 0.03, (
        f"volume truncated or drifted: solid={res.volume:.1f} vs mesh={res.mesh_volume:.1f} "
        f"(rel_err={rel_vol_err:.4f})"
    )

    diag = res.shoulder_chain_diag
    for key in (
        "gaps_detected",
        "gaps_bridged",
        "dropped_short_count",
        "axial_span_before",
        "axial_span_after",
        "fallback_used",
    ):
        assert key in diag, f"missing shoulder_chain_diag key: {key}"
    assert diag["axial_span_after"] >= 245.0, f"axial span truncated: {diag}"
    assert diag["gaps_bridged"] > 0
    assert len(res.bridged_segments) == diag["gaps_bridged"]
    assert diag["fallback_used"] is True


def test_short_shoulder_span_bridges_into_adjacent_segments_and_chains_bidirectionally():
    """A short (<= 2*tol) shoulder span between gear:end0 and the lower flange must be bridged
    into adjacent valid segments and chained bidirectionally so lower-flange/stub-shaft regions
    are never stranded off the profile loop."""
    tol = 0.05

    def line_seg(region, p0, p1):
        p0 = np.asarray(p0, float)
        p1 = np.asarray(p1, float)
        length = float(np.linalg.norm(p1 - p0))
        d = (p1 - p0) / max(length, 1e-12)
        return {
            "region": region,
            "curve": ("line", p0.copy(), d),
            "t0": 0.0,
            "t1": length,
            "n": 100,
            "E0": p0.copy(),
            "E1": p1.copy(),
            "tm": 0.5 * length,
        }

    # Longest segment is gear:tip in the middle of the shaft; no synthetic axis segment,
    # and a short (0.04 mm < 2*tol=0.10 mm) shoulder step sits between gear:end0 and the lower flange.
    segs = [
        line_seg("gear:tip", (19.6, -74.0), (19.6, -33.0)),       # 41 mm (longest)
        line_seg("gear:end1", (19.6, -33.0), (11.0, -33.0)),
        line_seg(170, (11.0, -33.0), (11.0, 48.0)),
        line_seg(166, (11.0, 48.0), (7.25, 48.0)),
        line_seg(165, (7.25, 48.0), (7.25, 130.0)),
        line_seg(0, (7.25, 130.0), (2.4, 130.0)),
        line_seg("gear:end0", (19.6, -74.0), (19.0, -74.0)),
        line_seg(8, (19.0, -74.50), (19.0, -74.54)),              # 0.04 mm <= 2*tol shoulder sliver
        line_seg(331, (19.0, -75.0), (28.0, -75.0)),              # lower flange top
        line_seg(9, (28.0, -75.0), (28.0, -90.0)),                # lower flange OD
        line_seg(333, (28.0, -90.0), (11.0, -90.0)),              # lower flange bottom
        line_seg(12, (11.0, -90.0), (11.0, -120.0)),              # lower stub shaft
        line_seg(332, (11.0, -120.0), (2.4, -120.0)),             # bottom end plane
    ]

    res = RevolveResult()
    kept, short_diag = _bridge_short_segments(segs, tol, res)
    assert short_diag["short_total"] == 1
    assert short_diag["dropped_short_count"] == 0
    assert len(res.bridged_segments) == 1
    assert res.bridged_segments[0]["region"] == 8
    assert res.bridged_segments[0]["action"] in ("bridged_gap", "snapped_to_adjacent_intersection")

    chain_diag = {}
    order = _chain(kept, diag_out=chain_diag)
    chained_regions = {kept[i]["region"] for i, _ in order}
    for must_keep in ("gear:tip", "gear:end0", 331, 9, 333, 12, 332, 165, 0):
        assert must_keep in chained_regions, f"region {must_keep} dropped from profile loop"
    assert chain_diag.get("bwd_steps", 0) > 0


def test_genuine_fidelity_failure_keeps_rejected_by_gate_handoff_parametric(tmp_path):
    """Genuine fidelity failures must still route rejected_by_gate -> handoff_parametric."""
    report = {
        "tool": "meshsolid",
        "version": "2.1.2",
        "status": "failed",
        "end_reason": "rejected_by_gate",
        "input": str(tmp_path / "pinion_bad.stl"),
        "stages": {
            "build": {
                "ok": True,
                "method": "revolve_profile",
                "valid_solid": True,
                "n_solids": 1,
                "volume": 52396.0,
                "mesh_volume": 196645.0,
            }
        },
        "deviation": {
            "accepted": False,
            "rms": 4.8367,
            "p95": 0.1503,
            "max": 71.1194,
        },
        "verdict": {
            "accepted": False,
            "reason": "rms 4.8367 > 0.25",
        },
    }
    manifest = build_manifest(report)
    assert manifest["end_reason"] == "rejected_by_gate"
    assert manifest["choke_points"]["sign_off_deviation"]["recommended_action"] == "handoff_parametric"
    assert manifest["triage_summary"]["recommended_action"] == "handoff_parametric"


def test_crease_denoise_default_is_off():
    assert Params().crease_denoise == "off"
