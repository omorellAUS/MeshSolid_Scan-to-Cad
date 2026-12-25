"""Stage 3A PR 3: focused regression tests for meshsolid.bracket_builder."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import trimesh
from OCP.BRepCheck import BRepCheck_Analyzer

from meshsolid.bracket_builder import (
    BUILD_ORDER,
    CylinderFeature,
    DatumPlane,
    build_bracket_solid,
    cluster_datum_planes,
    extract_cylinders_with_outlier_rejection,
    snap_normals_and_axes,
)
from meshsolid.occ_util import read_step, shape_to_trimesh, volume
from meshsolid.solid_check import assess_shape
from tests.fixtures_3a_brackets import FIXTURES, build_fixture


def _rot_matrix(axis: tuple[float, float, float], deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=float)
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(a, a)


def test_datum_snapping_eliminates_injected_skew_and_aligns_coaxial_centers():
    # Inject 0.35 deg and 0.45 deg skew onto near-orthogonal datum planes
    R1 = _rot_matrix((1.0, 0.0, 0.0), 0.35)
    R2 = _rot_matrix((0.0, 0.0, 1.0), -0.45)
    n_z = R1 @ np.array([0.0, 0.0, 1.0])
    n_x = R2 @ np.array([1.0, 0.0, 0.0])
    n_y = _rot_matrix((1.0, 0.0, 0.0), 0.20) @ np.array([0.0, 1.0, 0.0])

    planes = [
        DatumPlane(0, tuple(n_z), 8.0, (40.0, 25.0, 8.0), 4000.0, [0]),
        DatumPlane(1, tuple(n_x), 0.0, (0.0, 25.0, 4.0), 1200.0, [1]),
        DatumPlane(2, tuple(n_y), 50.0, (40.0, 50.0, 4.0), 900.0, [2]),
    ]
    # Twin near-coaxial cylinders with 0.05 mm transverse offset and 0.3 deg axis skew
    a1 = _rot_matrix((1.0, 0.0, 0.0), 0.30) @ np.array([0.0, 1.0, 0.0])
    a2 = _rot_matrix((0.0, 0.0, 1.0), -0.25) @ np.array([0.0, 1.0, 0.0])
    cyls = [
        CylinderFeature(0, "hole", tuple(a1), (25.00, 9.0, 26.00), 5.0, 6.0, 12.0, 360.0, [10], inlier_count=40),
        CylinderFeature(1, "hole", tuple(a2), (25.08, 27.0, 25.92), 5.0, 24.0, 30.0, 360.0, [11], inlier_count=40),
    ]

    sp, sc, frame = snap_normals_and_axes(planes, cyls, parallel_tol_deg=2.0, ortho_tol_deg=2.0, coaxial_tol_mm=0.25)

    # Snapped normals are exact 0 deg / 90 deg orthonormal
    for i in range(len(sp)):
        ni = np.asarray(sp[i].normal)
        assert abs(np.linalg.norm(ni) - 1.0) < 1e-12
        for j in range(i + 1, len(sp)):
            dot = abs(float(ni @ np.asarray(sp[j].normal)))
            assert dot < 1e-9 or abs(dot - 1.0) < 1e-9

    # Snapped cylinders share exact axis and exact transverse center (0.0 mm skew)
    assert sc[0].coaxial_group == sc[1].coaxial_group
    assert np.allclose(sc[0].axis, sc[1].axis, atol=1e-12)
    ax = np.asarray(sc[0].axis)
    diff = np.asarray(sc[1].center) - np.asarray(sc[0].center)
    trans = diff - float(diff @ ax) * ax
    assert float(np.linalg.norm(trans)) < 1e-12
    assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-12)


def test_datum_snapping_on_skewed_real_mesh_l_bracket():
    gt_shape, _ = build_fixture("l_bracket")
    mesh = shape_to_trimesh(gt_shape, 0.05, 0.15)
    # Inject 0.4 deg rigid skew to the mesh
    R = _rot_matrix((0.3, 0.7, 0.2), 0.4)
    skewed = trimesh.Trimesh(vertices=mesh.vertices @ R.T, faces=mesh.faces, process=False)

    res = build_bracket_solid(skewed)
    assert res.valid_solid is True
    assert res.free_edges == 0
    assert BRepCheck_Analyzer(res.shape).IsValid()
    # Snapped datum planes must be exact 0/90 deg
    for p in res.datum_planes:
        n = np.asarray(p.normal)
        dots = np.abs(np.eye(3) @ n)
        assert float(dots.max()) > 1.0 - 1e-9


def test_cylinder_extraction_all_four_fixtures_and_outlier_rejection():
    # 1. clevis_lug: twin coaxial pin bores (r=5.0) + twin bosses (r=12.0) + 2 mounting holes (r=2.75)
    s_cl, _ = build_fixture("clevis_lug")
    m_cl = shape_to_trimesh(s_cl, 0.05, 0.15)
    planes_cl = cluster_datum_planes(m_cl)
    cyls_cl = extract_cylinders_with_outlier_rejection(m_cl, planes_cl)
    pin_holes = [c for c in cyls_cl if c.kind == "hole" and abs(c.radius - 5.0) < 0.05]
    ear_bosses = [c for c in cyls_cl if c.kind == "boss" and abs(c.radius - 12.0) < 0.05]
    mount_holes = [c for c in cyls_cl if c.kind == "hole" and abs(c.radius - 2.75) < 0.05]
    assert len(pin_holes) == 2
    assert len(ear_bosses) == 2
    assert len(mount_holes) == 2
    # All 4 coaxial ear features (2 bosses + 2 pin bores) share exact coaxial group
    assert len({c.coaxial_group for c in pin_holes + ear_bosses}) == 1

    # 2. light_bracket_clean: 4 bolt holes (r=3.3) + transverse saddle cut (r=12.0)
    s_lb, _ = build_fixture("light_bracket_clean")
    m_lb = shape_to_trimesh(s_lb, 0.05, 0.15)
    cyls_lb = extract_cylinders_with_outlier_rejection(m_lb, cluster_datum_planes(m_lb))
    lb_holes = [c for c in cyls_lb if c.kind == "hole" and abs(c.radius - 3.3) < 0.05]
    lb_saddle = [c for c in cyls_lb if c.kind == "hole" and abs(c.radius - 12.0) < 0.1]
    assert len(lb_holes) == 4
    assert len(lb_saddle) == 1

    # 3. Robust IQR/MAD outlier rejection on a perturbed bolt hole
    s_l, _ = build_fixture("l_bracket")
    m_l = shape_to_trimesh(s_l, 0.05, 0.15)
    planes_l = cluster_datum_planes(m_l)
    cyls_clean = extract_cylinders_with_outlier_rejection(m_l, planes_l)
    assert len(cyls_clean) == 2
    # The clean l_bracket bore has vertices only on the two datum-plane rims.
    # Subdivide generator edges of the first bore to insert a mid-height interior ring,
    # snapping those new vertices radially onto the fitted cylinder so the clean
    # subdivided bore still has outlier_count == 0.
    c0 = np.asarray(cyls_clean[0].center, dtype=float)
    a0 = np.asarray(cyls_clean[0].axis, dtype=float)
    a0 = a0 / np.linalg.norm(a0)
    r0 = float(cyls_clean[0].radius)
    bore_faces = set(int(i) for i in cyls_clean[0].face_indices)

    def _transverse(p):
        d = np.asarray(p, dtype=float) - c0
        return d - float(d @ a0) * a0

    verts = [np.asarray(v, dtype=float) for v in m_l.vertices]
    faces_out = []
    mid_of = {}

    def _generator_mid(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in mid_of:
            mid = 0.5 * (verts[a] + verts[b])
            t = _transverse(mid)
            n = float(np.linalg.norm(t))
            if n > 1e-12:
                mid = mid + (r0 - n) * (t / n)
            mid_of[key] = len(verts)
            verts.append(mid)
        return mid_of[key]

    def _is_generator(a, b):
        ta, tb = _transverse(verts[a]), _transverse(verts[b])
        denom = float(np.linalg.norm(ta) * np.linalg.norm(tb))
        if denom <= 1e-12:
            return False
        return float(np.dot(ta, tb) / denom) > 0.9999

    for fi, f in enumerate(m_l.faces):
        f = [int(x) for x in f]
        if fi not in bore_faces:
            faces_out.append(f)
            continue
        ax = [float(verts[v] @ a0) for v in f]
        circ = None
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            if abs(ax[i] - ax[j]) < 1e-6:
                circ = (i, j, k)
                break
        i, j, k = circ
        p, q, r = f[i], f[j], f[k]
        gen_pr = _is_generator(p, r)
        gen_qr = _is_generator(q, r)
        if gen_pr and gen_qr:
            m_pr = _generator_mid(p, r)
            m_qr = _generator_mid(q, r)
            faces_out.extend(([p, q, m_qr], [p, m_qr, m_pr], [m_pr, m_qr, r]))
        elif gen_pr:
            m_pr = _generator_mid(p, r)
            faces_out.extend(([p, q, m_pr], [m_pr, q, r]))
        elif gen_qr:
            m_qr = _generator_mid(q, r)
            faces_out.extend(([p, q, m_qr], [p, m_qr, r]))
        else:
            faces_out.append([p, q, r])

    m_sub = trimesh.Trimesh(vertices=np.vstack(verts), faces=np.asarray(faces_out, dtype=np.int64), process=False)
    planes_sub = cluster_datum_planes(m_sub)
    planar_sub = set()
    for plane in planes_sub:
        planar_sub.update(int(i) for i in plane.face_indices)
    interior = []
    for vid in sorted(mid_of.values()):
        touching = np.where(np.any(m_sub.faces == int(vid), axis=1))[0]
        if len(touching) and all(int(fi) not in planar_sub for fi in touching):
            interior.append(int(vid))
    assert len(interior) >= 2, "subdivided l_bracket bore has no mid-height interior ring"
    cyls_sub = extract_cylinders_with_outlier_rejection(m_sub, planes_sub)
    assert all(c.outlier_count == 0 for c in cyls_sub)

    # Perturb 2 strictly bore-incident interior vertices radially outward by 0.05 mm
    verts_noisy = m_sub.vertices.copy()
    for vid in interior[:2]:
        v = verts_noisy[vid] - c0
        rad = v - float(v @ a0) * a0
        verts_noisy[vid] += 0.05 * (rad / max(np.linalg.norm(rad), 1e-9))
    m_noisy = trimesh.Trimesh(vertices=verts_noisy, faces=m_sub.faces, process=False)
    cyls_noisy = extract_cylinders_with_outlier_rejection(m_noisy, cluster_datum_planes(m_noisy))
    assert len(cyls_noisy) == 2
    for c in cyls_noisy:
        assert abs(c.radius - 3.3) < 0.06
    assert any(c.outlier_count >= 1 for c in cyls_noisy)


@pytest.mark.parametrize("fixture_name", list(FIXTURES.keys()))
def test_deterministic_build_order_all_four_fixtures(fixture_name):
    gt_shape, _ = build_fixture(fixture_name)
    gt_vol = float(volume(gt_shape))
    mesh = shape_to_trimesh(gt_shape, 0.05, 0.15)

    res = build_bracket_solid(mesh)
    assert res.valid_solid is True
    assert res.solid_assessment["valid_solid"] is True
    assert res.solid_assessment["n_solids"] == 1
    assert res.solid_assessment["closed"] is True
    assert res.free_edges == 0
    assert BRepCheck_Analyzer(res.shape).IsValid()
    assert res.volume > 0.0
    rel_err = abs(res.volume - gt_vol) / gt_vol
    assert rel_err < 0.01, f"{fixture_name}: volume error {rel_err:.4f} too high"

    # Strict deterministic feature order
    assert res.feature_order == list(BUILD_ORDER)
    assert res.feature_order == [
        "base_extrusion",
        "ribs_gussets",
        "holes_counterbores",
        "fillets",
    ]

    # Zero silent drops accounting invariant
    hyb = res.hybrid_export
    assert hyb["silent_drops"] == 0
    assert hyb["input_faces"] == hyb["exported_faces"] + hyb["quarantined_faces"]
    assert hyb["exported_solids_count"] == 1
    assert res.stage3a_taxonomy["failure_stage"] == "none"
    assert res.stage3a_taxonomy["failure_class"] == "none"

    # JSON serializability
    json.dumps(res.to_dict())


def test_deferred_fillet_fallback_preserves_base_solid_and_quarantines_zone(tmp_path):
    gt_shape, _ = build_fixture("light_bracket_clean")
    mesh = shape_to_trimesh(gt_shape, 0.05, 0.15)

    # 1. Valid fillet radius succeeds without fallback
    res_ok = build_bracket_solid(mesh, apply_fillets=True, fillet_radius_mm=3.0)
    assert res_ok.valid_solid is True
    assert res_ok.fillet_fallback_triggered is False
    assert res_ok.free_edges == 0
    assert res_ok.hybrid_export["status"] == "solids_only"
    assert res_ok.hybrid_export["silent_drops"] == 0

    # 2. Impossible OCC fillet radius triggers deferred fallback while keeping valid closed base solid
    stem = tmp_path / "light_bracket_fallback"
    res_fail = build_bracket_solid(mesh, apply_fillets=True, fillet_radius_mm=50.0, out_stem=stem)
    assert res_fail.fillet_fallback_triggered is True
    assert res_fail.feature_order == list(BUILD_ORDER)
    assert res_fail.valid_solid is True
    assert res_fail.solid_assessment["valid_solid"] is True
    assert res_fail.free_edges == 0
    assert res_fail.volume > 0.0
    assert BRepCheck_Analyzer(res_fail.shape).IsValid()

    hyb = res_fail.hybrid_export
    assert hyb["status"] == "hybrid_partial"
    assert hyb["exported_solids_count"] == 1
    assert hyb["quarantined_shells_count"] >= 1
    assert hyb["silent_drops"] == 0
    assert hyb["input_faces"] == hyb["exported_faces"] + hyb["quarantined_faces"]
    assert any(r.get("reason") == "fillet_stitch_failed" for r in hyb["quarantined_regions"])

    # STEP export round-trip: writes .hybrid_solids.step & .quarantined_shells.step, never <stem>.step
    sol_step = tmp_path / "light_bracket_fallback.hybrid_solids.step"
    q_step = tmp_path / "light_bracket_fallback.quarantined_shells.step"
    primary_step = tmp_path / "light_bracket_fallback.step"
    assert sol_step.is_file()
    assert q_step.is_file()
    assert not primary_step.exists()

    reloaded = read_step(sol_step)
    assert assess_shape(reloaded)["valid_solid"] is True

    # 3. Forced fillet failure also preserves valid closed base solid with silent_drops == 0
    res_forced = build_bracket_solid(mesh, apply_fillets=True, _force_fillet_failure=True)
    assert res_forced.fillet_fallback_triggered is True
    assert res_forced.valid_solid is True
    assert res_forced.free_edges == 0
    assert res_forced.hybrid_export["exported_solids_count"] == 1
    assert res_forced.hybrid_export["quarantined_shells_count"] >= 1
    assert res_forced.hybrid_export["silent_drops"] == 0
    assert (
        res_forced.hybrid_export["input_faces"]
        == res_forced.hybrid_export["exported_faces"] + res_forced.hybrid_export["quarantined_faces"]
    )
