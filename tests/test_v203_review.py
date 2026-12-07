"""MeshSolid 2.0.3 review fixes. One case per component; this file starts with scan noise."""
import numpy as np
import pytest
import trimesh

from meshsolid.scan_noise import repeat_scan_report


def _noisy_copy(base, sigma, seed):
    normals = np.asarray(base.vertex_normals, float)
    mesh = base.copy()
    rng = np.random.default_rng(seed)
    mesh.vertices = np.asarray(base.vertices, float) + normals * rng.normal(0.0, sigma, (len(base.vertices), 1))
    return mesh


@pytest.mark.parametrize("sigma", (0.02, 0.05))
def test_two_noisy_spheres_recover_sigma_within_5_percent(sigma):
    base = trimesh.creation.icosphere(subdivisions=3, radius=25.0)
    a = _noisy_copy(base, sigma, 1)
    b = _noisy_copy(base, sigma, 2)
    report = repeat_scan_report(a, b, target_rms=0.03, samples=5000, seed=0)
    assert report["diff_method"] == "paired_vertex_normal"
    assert report["single_scan_sigma_mm"] == pytest.approx(sigma, rel=0.05)


def test_explicit_accept_rms_is_flagged_and_the_class_limit_is_kept():
    from meshsolid.accuracy import resolve_gates, stamp_gate
    from meshsolid.metrology_pdf import statistics_rows
    gates = resolve_gates("machined", tol=0.01, accept_rms=0.2)
    assert gates["gate_overridden"] is True
    assert gates["rms_limit"] == 0.2
    assert gates["class_rms_mm"] == 0.020
    assert gates["class_p95_mm"] == 0.040
    plain = resolve_gates("printed", 0.01)
    assert plain["gate_overridden"] is False
    acc = {}
    stamp_gate(acc, gates)
    assert acc["gate_overridden"] is True and acc["class_rms_mm"] == 0.020
    rows = statistics_rows({"gate_overridden": True, "class_rms_mm": 0.02, "class_p95_mm": 0.04,
                            "result": "FAIL", "verdict": {"target": {}, "engine_limit": {}}}, 0.05)
    labels = [r[0] for r in rows]
    assert "gate overridden" in labels and "class limit (original)" in labels


def test_unsupported_solid_pct_keeps_the_old_name_as_an_alias():
    from meshsolid.support_gate import MISSING_MATERIAL_DOC, attach_missing_material
    rep = {"deviation": {"solid_to_scan_gate": {"unsupported_pct": 0.4}}}
    assert attach_missing_material(rep) == 0.4
    assert rep["unsupported_solid_pct"] == 0.4
    assert rep["missing_material_pct"] == 0.4
    assert rep["deviation"]["unsupported_solid_pct"] == 0.4
    assert "alias" in MISSING_MATERIAL_DOC or "alias" in rep["unsupported_solid_alias"]


def test_backface_ring_default_shrinks_on_a_small_part():
    import importlib.util
    from pathlib import Path
    from meshsolid.balance_ring import detect_backface_ring, scaled_ring_width
    from meshsolid.metrology import rotation_axis
    assert scaled_ring_width(20) == 5.0
    assert scaled_ring_width(200) == 30.0
    spec = importlib.util.spec_from_file_location(
        "t202", Path(__file__).with_name("test_v202_demo_and_gates.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mesh = mod._cylinder_with_chamfer()
    centre, direction = rotation_axis(mesh)
    ring = detect_backface_ring(mesh.vertices, centre, direction, None, normals=mesh.vertex_normals)
    assert ring["width_mm"] == pytest.approx(min(30.0, 0.25 * ring["radius_outer_mm"]), abs=0.6)
    assert ring["width_mm"] < 30
    assert ring["width_source"].startswith("min(30")
    explicit = detect_backface_ring(mesh.vertices, centre, direction, 12.0, normals=mesh.vertex_normals)
    assert explicit["width_mm"] == 12.0 and explicit["width_source"] == "explicit"


def test_coarse_scan_warns_that_balance_cuts_may_be_missed():
    from meshsolid.balance import spacing_warning
    from meshsolid.exclusions import standalone_balance_cuts
    from meshsolid.metrology import rotation_axis, signed_distances
    box = trimesh.creation.box(extents=(40, 30, 20))
    assert spacing_warning(box, 1.2)
    assert "coarser" in spacing_warning(box, 1.2)
    centre, direction = rotation_axis(box)
    dv, *_ = signed_distances(box, box)
    found = standalone_balance_cuts(box, box, dv, centre, direction, n_model=2000)
    assert found["balance"].get("spacing_warning")
    fine = trimesh.creation.icosphere(subdivisions=4, radius=8.0)
    assert spacing_warning(fine, 1.2) is None
