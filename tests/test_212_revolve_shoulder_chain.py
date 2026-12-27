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


def _disk_cap(radius, n=48, z=0.0):
    """CAD-tessellated flat circular cap: every vertex on the outer circle, triangles span r = 0."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    V = np.c_[radius * np.cos(ang), radius * np.sin(ang), np.full(n, z)]
    F = np.array([[0, i, i + 1] for i in range(1, n - 1)], dtype=int)
    return V, F


def _annulus_ring(r_in, r_out, n=48, z=0.0):
    """Perimeter-only end ring of a hollow bore: triangles stay at r >= r_in > 0."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    outer = np.c_[r_out * np.cos(ang), r_out * np.sin(ang), np.full(n, z)]
    inner = np.c_[r_in * np.cos(ang), r_in * np.sin(ang), np.full(n, z)]
    V = np.vstack([outer, inner])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
    return V, np.asarray(faces, dtype=int)


def test_end_covers_axis_cad_cap_true_and_hollow_bore_ring_false():
    from meshsolid.revolve import _end_covers_axis

    a0 = np.zeros(3)
    u = np.array([0.0, 0.0, 1.0])
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(u, e1)
    rm = 28.72
    zlo, zhi, endlen = 0.0, 100.0, 2.0

    V, F = _disk_cap(11.11, z=0.0)
    rr = np.hypot(V[:, 0], V[:, 1])
    assert rr.min() > 0.25 * rm  # perimeter-only vertices: the old vertex test misses this cap
    near = rr < 0.25 * rm
    covered, faces = _end_covers_axis(V, F, a0, u, e1, e2, zlo, zhi, "lo", endlen, near=near)
    assert covered is True
    assert len(faces) > 0

    V, F = _annulus_ring(8.0, 11.11, z=0.0)
    rr = np.hypot(V[:, 0], V[:, 1])
    near = rr < 0.25 * rm
    covered, faces = _end_covers_axis(V, F, a0, u, e1, e2, zlo, zhi, "lo", endlen, near=near)
    assert covered is False
    assert len(faces) == 0


def _make_solid_stepped_shaft_with_perimeter_caps():
    """Solid stepped shaft (no bore) whose OCC tessellation puts end-cap vertices only on the
    outer circles, plus a ~32 mm lower stub shaft."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def cyl(r, z0, z1):
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, z0), gp_Dir(0.0, 0.0, 1.0)), r, z1 - z0).Shape()

    body = cyl(11.0, -120.0, -88.0)
    for part in (cyl(28.0, -88.0, -76.0), cyl(19.5, -76.0, -32.0), cyl(11.0, -32.0, 50.0), cyl(7.25, 50.0, 130.0)):
        body = BRepAlgoAPI_Fuse(body, part).Shape()
    return body


def test_solid_stepped_shaft_perimeter_only_bottom_cap_synthesises_axis_caps_and_keeps_stub():
    solid = _make_solid_stepped_shaft_with_perimeter_caps()
    mesh = shape_to_trimesh(solid, lin=0.05, ang=0.20)
    assert mesh.is_watertight
    V = np.asarray(mesh.vertices)
    z = V[:, 2]
    rr = np.hypot(V[:, 0], V[:, 1])
    endlen = 0.02 * (z.max() - z.min())
    assert rr[z < z.min() + endlen].min() > 0.25 * rr.max()

    tol = 0.03
    regions, labels, _ = segment(mesh, SegParams(tol=tol))
    res = build_revolve(mesh, regions, labels, tol=tol)
    assert res.ok, f"build_revolve failed: {res.reason}"
    assert res.brepcheck_valid is True
    assert res.n_solids == 1

    profile_regions = [p["region"] for p in res.profile]
    assert "axis" in profile_regions
    assert "axis:cap_lo" in profile_regions
    assert "axis:cap_hi" in profile_regions

    rel_vol_err = abs(res.volume - res.mesh_volume) / max(res.mesh_volume, 1e-6)
    assert rel_vol_err < 0.03, f"solid={res.volume:.1f} mesh={res.mesh_volume:.1f}"

    diag = res.shoulder_chain_diag
    for key in (
        "gaps_detected",
        "gaps_bridged",
        "dropped_short_count",
        "axial_span_before",
        "axial_span_after",
        "fallback_used",
        "axis_caps_synthesised",
        "preserved_flip_count",
    ):
        assert key in diag, f"missing shoulder_chain_diag key: {key}"
    assert diag["axis_caps_synthesised"] == 2
    assert diag["axial_span_after"] >= 245.0, diag
    caps = [b for b in res.bridged_segments if b.get("action") == "axis_cap_synthesised"]
    assert {c["region"] for c in caps} == {"axis:cap_lo", "axis:cap_hi"}
    assert all("z_mm" in c and "r_mm" in c for c in caps)


def test_hollow_bore_end_ring_does_not_synthesise_axis_or_caps():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def cyl(r, z0, z1):
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, z0), gp_Dir(0.0, 0.0, 1.0)), r, z1 - z0).Shape()

    tube = BRepAlgoAPI_Cut(cyl(11.11, -50.0, 50.0), cyl(8.0, -60.0, 60.0)).Shape()
    mesh = shape_to_trimesh(tube, lin=0.05, ang=0.20)
    tol = 0.03
    regions, labels, _ = segment(mesh, SegParams(tol=tol))
    res = build_revolve(mesh, regions, labels, tol=tol)
    assert res.ok, res.reason
    profile_regions = [p["region"] for p in res.profile]
    assert "axis" not in profile_regions
    assert "axis:cap_lo" not in profile_regions
    assert "axis:cap_hi" not in profile_regions
    assert res.shoulder_chain_diag["axis_caps_synthesised"] == 0
    rel_vol_err = abs(res.volume - res.mesh_volume) / max(res.mesh_volume, 1e-6)
    assert rel_vol_err < 0.03


def _line_seg(region, p0, p1, n=100, fixed=False):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    length = float(np.linalg.norm(p1 - p0))
    d = (p1 - p0) / max(length, 1e-12)
    return {
        "region": region,
        "curve": ("line", p0.copy(), d),
        "t0": 0.0,
        "t1": length,
        "n": n,
        "E0": p0.copy(),
        "E1": p1.copy(),
        "tm": 0.5 * length,
        "fixed": fixed,
    }


def test_flip_guard_clamps_major_shaft_to_its_data_ends_and_scopes_by_length():
    from meshsolid.revolve import _clamp_joins_to_data_ends, _is_major_coaxial_shaft

    tol = 0.03
    shaft = _line_seg(12, (11.11, -96.98), (11.11, -146.77))  # ~49.8 mm coaxial stub
    sliver = _line_seg(6, (11.0, -127.5), (9.5, -129.0))       # short chamfer, not coaxial
    short_coax = _line_seg(99, (11.0, 0.0), (11.0, -1.5))      # coaxial but < 2 mm
    assert _is_major_coaxial_shaft(shaft, tol) is True
    assert _is_major_coaxial_shaft(sliver, tol) is False
    assert _is_major_coaxial_shaft(short_coax, tol) is False

    prev = _line_seg(13, (2.39, 130.0), (2.39, 127.11))
    nxt = _line_seg(334, (11.64, -96.98), (12.65, -94.89))
    chain = [prev, shaft, nxt]
    joins = [
        ([np.array([11.11, -150.0])], None),
        ([np.array([11.11, -100.0])], None),
        ([np.array([2.39, 128.0])], None),
    ]

    def reversed_(k):
        s = chain[k]
        vin = joins[k - 1][0][-1]
        vout = joins[k][0][0]
        ti = float(np.dot(vin - s["curve"][1], s["curve"][2]))
        to = float(np.dot(vout - s["curve"][1], s["curve"][2]))
        dirn = np.sign(s["t1"] - s["t0"]) or 1.0
        return (to - ti) * dirn <= 0

    assert reversed_(1)
    assert _clamp_joins_to_data_ends(chain, joins, 1) is True
    assert not reversed_(1)
    assert np.allclose(joins[0][0][-1], shaft["E0"])
    assert np.allclose(joins[1][0][0], shaft["E1"])


def test_scoped_flip_guard_preserves_major_shaft_drops_short_reversed_sliver_and_keeps_overlap_suppression(monkeypatch):
    import meshsolid.revolve as R
    from meshsolid.revolve import _suppress_overlaps

    solid = _make_solid_stepped_shaft_with_perimeter_caps()
    mesh = shape_to_trimesh(solid, lin=0.05, ang=0.20)
    tol = 0.03
    regions, labels, _ = segment(mesh, SegParams(tol=tol))

    # Without an axis segment the chain joins a distant neighbour and reverses major shaft cylinders;
    # the scoped guard keeps them instead of dropping them as "reversed after trimming".
    monkeypatch.setattr(R, "_end_covers_axis", lambda *a, **k: (False, np.zeros(0, dtype=int)))
    res = build_revolve(mesh, regions, labels, tol=tol)
    assert res.ok, res.reason
    preserved = [b for b in res.bridged_segments if b.get("action") == "preserved_from_flip"]
    assert preserved, res.bridged_segments
    assert res.shoulder_chain_diag["preserved_flip_count"] == len(preserved)
    assert all(p["span_mm"] > max(5.0, 20 * tol) for p in preserved)
    kept_regions = {p["region"] for p in res.profile}
    for p in preserved:
        assert p["region"] in kept_regions
        assert not any(d["region"] == p["region"] and d["why"] == "reversed after trimming" for d in res.dropped_segments)
    monkeypatch.undo()

    # A short (< 2 mm axial) chamfer reversed by its join is still dropped as "reversed after trimming".
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def cyl(r, z0, z1):
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, z0), gp_Dir(0.0, 0.0, 1.0)), r, z1 - z0).Shape()

    body = solid
    ring = BRepAlgoAPI_Cut(
        cyl(12.0, -120.1, -118.5),
        BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0.0, 0.0, -120.0), gp_Dir(0.0, 0.0, 1.0)), 9.5, 11.0, 1.5).Shape(),
    ).Shape()
    chamfered = BRepAlgoAPI_Cut(body, ring).Shape()
    cmesh = shape_to_trimesh(chamfered, lin=0.05, ang=0.20)
    cregions, clabels, _ = segment(cmesh, SegParams(tol=tol))
    base = build_revolve(cmesh, cregions, clabels, tol=tol)
    assert base.ok, base.reason
    chamfer_ids = {
        p["region"] for p in base.profile
        if p["kind"] == "line" and abs(p["from"][1] - p["to"][1]) < 2.0 and abs(p["from"][0] - p["to"][0]) > 0.5
        and min(p["from"][1], p["to"][1]) < -120.0
    }
    assert chamfer_ids, base.profile

    orig_join = R._join

    def force_stub_exit(A, a_end, B, b_start, tol_):
        pts, conn = orig_join(A, a_end, B, b_start, tol_)
        a_end = np.asarray(a_end, float)
        if abs(a_end[0] - 11.0) < 0.05 and a_end[1] < -120.0 and abs(np.asarray(B[2])[1]) < 0.99:
            return [np.array([11.0, a_end[1] - 4.5])], None
        return pts, conn

    monkeypatch.setattr(R, "_join", force_stub_exit)
    forced = build_revolve(cmesh, cregions, clabels, tol=tol)
    monkeypatch.undo()
    dropped_reversed = {d["region"] for d in forced.dropped_segments if d["why"] == "reversed after trimming"}
    assert dropped_reversed & chamfer_ids, (forced.dropped_segments, chamfer_ids)
    assert not any(
        b.get("action") == "preserved_from_flip" and b["region"] in chamfer_ids for b in forced.bridged_segments
    )

    # Overlapping duplicate fits are still removed by _suppress_overlaps.
    res_ov = RevolveResult()
    strong = _line_seg(334, (12.0, -90.0), (12.0, -40.0), n=500)
    overlap = _line_seg(11, (12.05, -88.0), (12.05, -42.0), n=40)
    kept = _suppress_overlaps([strong, overlap], tol, res_ov)
    assert [s["region"] for s in kept] == [334]
    assert {"region": 11, "why": "overlaps region 334"} in res_ov.dropped_segments
