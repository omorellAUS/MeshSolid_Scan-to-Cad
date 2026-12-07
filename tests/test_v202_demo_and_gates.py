"""MeshSolid 2.0.2. Cases are added per component; this file starts with the fixed gates."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meshsolid.acceptance import annotate_acceptance, describe_gate
from meshsolid.accuracy import (
    CLASSES, GATE_TABLE, RETIRED_MACHINED_RMS_MM, hold_class_limit, normalize_accuracy, resolve_gates,
)
from meshsolid.mesh_source import gates_for_declared_scan
from meshsolid.support_gate import MISSING_MATERIAL_DOC, attach_missing_material, missing_material_pct


def test_fixed_gate_classes_retire_0_009_and_block_blade_scatter():
    assert set(CLASSES) == {"machined", "printed", "organic", "rough_scan"}
    assert RETIRED_MACHINED_RMS_MM == 0.009
    for name, row in GATE_TABLE.items():
        assert row["provisional"] is True
        assert abs(row["rms_mm"] - 0.009) > 1e-6
        assert row["p95_mm"] == pytest.approx(2 * row["rms_mm"])
        assert name in CLASSES
    quiet = resolve_gates("machined", tol=0.006)
    coarse = resolve_gates("machined", tol=1.0)
    assert quiet["rms_limit"] == coarse["rms_limit"] == GATE_TABLE["machined"]["rms_mm"]
    assert abs(quiet["rms_limit"] - 1.5 * 0.006) > 1e-4
    assert quiet["fixed"] is True and quiet["recomputed_from_mesh"] is False
    assert quiet["provisional"] is True
    assert resolve_gates("organic", 0.01)["rms_limit"] == 0.100
    assert resolve_gates("rough_scan", 0.01)["rms_limit"] == 0.250
    assert resolve_gates("printed", 0.01)["rms_limit"] == 0.050
    assert normalize_accuracy("rough-scan") == "rough_scan"
    with pytest.raises(ValueError, match="organic"):
        normalize_accuracy("not-a-class")
    kept, warning = gates_for_declared_scan("scan", quiet, scan_tol=0.2, reason="exact mesh")
    assert kept["rms_limit"] == quiet["rms_limit"]
    assert warning and "not recomputed" in warning
    assert hold_class_limit(True, 0.05, 0.10, quiet["rms_limit"], quiet["p95_limit"]) is False
    assert hold_class_limit(True, 0.01, 0.02, quiet["rms_limit"], quiet["p95_limit"]) is True
    assert hold_class_limit(True, float("nan"), 0.01, quiet["rms_limit"], quiet["p95_limit"]) is False
    acc = {"passed": True}
    annotate_acceptance(acc, accepted=True, rms=0.05, p95=0.10,
                        class_rms=quiet["rms_limit"], class_p95=quiet["p95_limit"],
                        rule="1.5 x the blade-to-blade scatter of the folded side fits")
    assert acc["passed"] is False
    assert "cannot override" in acc["summary"]
    assert acc["secondary_override_blocked"]
    text = (ROOT / "meshsolid" / "impeller_run.py").read_text()
    assert "accept_rms = max(accept_rms, mult * s_rms)" not in text
    assert "hold_class_limit" in text
    summary = describe_gate(False, 0.01, quiet["rms_limit"], "fixed class limit")
    assert "Within the class limit" in summary
    pipe = (ROOT / "meshsolid" / "pipeline.py").read_text()
    assert "hold_class_limit" in pipe
    assert "rejected_by_gate" in pipe


def test_missing_material_pct_is_the_unbacked_solid_percentage():
    assert missing_material_pct(None) is None
    assert missing_material_pct({}) is None
    assert missing_material_pct({"unsupported_pct": "nope"}) is None
    assert missing_material_pct({"unsupported_pct": 1.25}) == 1.25
    rep = {"deviation": {"solid_to_scan_gate": {"unsupported_pct": 0.4, "result": "PASS"}},
           "verdict": {}}
    assert attach_missing_material(rep) == 0.4
    assert rep["missing_material_pct"] == 0.4
    assert rep["deviation"]["missing_material_pct"] == 0.4
    assert rep["verdict"]["missing_material_pct"] == 0.4
    assert "unbacked" in rep["missing_material_definition"]
    assert "unbacked" in MISSING_MATERIAL_DOC
    empty = {}
    attach_missing_material(empty, None)
    assert empty["missing_material_pct"] is None
    with pytest.raises(TypeError):
        attach_missing_material([])


def _disc_with_cuts():
    """Dense disc with four pockets. Spacing stays under the 1.2 mm balance-cut link."""
    R, H, nr, nt = 36.0, 8.0, 46, 180
    import numpy as np
    import trimesh
    V, F = [], []

    def add(p):
        V.append(p)
        return len(V) - 1

    bot = [add((R * np.cos(2 * np.pi * i / nt), R * np.sin(2 * np.pi * i / nt), 0.0)) for i in range(nt)]
    top = [add((R * np.cos(2 * np.pi * i / nt), R * np.sin(2 * np.pi * i / nt), H)) for i in range(nt)]
    for i in range(nt):
        a, b = bot[i], bot[(i + 1) % nt]
        c, d = top[i], top[(i + 1) % nt]
        F.append((a, b, c))
        F.append((b, d, c))

    def cap(z, outward):
        center = add((0.0, 0.0, z))
        prev = None
        for r in np.linspace(0, R, nr)[1:]:
            row = [add((r * np.cos(2 * np.pi * i / nt), r * np.sin(2 * np.pi * i / nt), z)) for i in range(nt)]
            for i in range(nt):
                c, d = row[i], row[(i + 1) % nt]
                if prev is None:
                    F.append((center, c, d) if outward else (center, d, c))
                else:
                    a, b = prev[i], prev[(i + 1) % nt]
                    if outward:
                        F.append((a, c, b))
                        F.append((b, c, d))
                    else:
                        F.append((a, b, c))
                        F.append((b, d, c))
            prev = row

    cap(H, True)
    cap(0.0, False)
    solid = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, int), process=False)
    if solid.volume < 0:
        solid.invert()
    scan = solid.copy()
    verts = np.array(scan.vertices, float)
    for k in range(4):
        ang = np.radians(5 + 90 * k)
        centre = np.array([27 * np.cos(ang), 27 * np.sin(ang)])
        sel = (np.linalg.norm(verts[:, :2] - centre, axis=1) < 3.6) & (verts[:, 2] > 7.5)
        verts[sel, 2] -= 0.9
    scan.vertices = verts
    return solid, scan


def test_standalone_metrology_detects_balance_cuts_without_engine_metadata(tmp_path):
    from meshsolid.exclusions import standalone_balance_cuts
    from meshsolid.metrology import rotation_axis, run, signed_distances
    solid, scan = _disc_with_cuts()
    axis = rotation_axis(solid)
    dv, *_ = signed_distances(scan, solid)
    found = standalone_balance_cuts(scan, solid, dv, axis[0], axis[1], n_model=25000)
    assert found["decision"]["balance_cuts"]["count"] == 4
    assert int(found["vertex_mask"].sum()) > 0
    solid.export(tmp_path / "solid.stl")
    scan.export(tmp_path / "scan.stl")
    rep = run(tmp_path / "scan.stl", tmp_path / "solid.stl", tmp_path / "metro", device="cpu",
              align=False, pdf=False, do_map=False, do_zones=False, do_histogram=False,
              do_section=False, n_probes=1, auto_exclude_2mm=False, spec_version="v3")
    assert (rep["stats"].get("balance_cuts") or {}).get("count") == 4
    assert rep["stats"]["spec_metrics"]["n_balance_cuts"] > 0
    assert rep.get("convert_report") in (None, "")
    assert any(e.get("reason") == "balance cut" for e in rep["not_inspected"])
    assert "missing_material_pct" in rep
    empty = solid.copy()
    empty.vertices = empty.vertices[:0]
    empty.faces = empty.faces[:0]
    with pytest.raises(ValueError, match="faces"):
        standalone_balance_cuts(empty, empty, dv[:0], axis[0], axis[1])


def test_user_face_exclusion_is_not_in_the_5pct_cap(tmp_path):
    import trimesh
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from meshsolid.metrology import run
    from meshsolid.occ_util import write_step
    write_step(BRepPrimAPI_MakeBox(20.0, 20.0, 20.0).Shape(), str(tmp_path / "box.step"))
    scan = trimesh.creation.box(extents=(20.0, 20.0, 20.0)).subdivide().subdivide()
    scan.apply_translation([10, 10, 10])
    scan.vertices[scan.vertices[:, 2] > 19.5, 2] += 0.8
    scan.export(tmp_path / "scan.stl")
    top = trimesh.Trimesh([[0, 0, 20], [20, 0, 20], [20, 20, 20], [0, 20, 20]], [[0, 1, 2], [0, 2, 3]])
    top.export(tmp_path / "faces.stl")
    rep = run(tmp_path / "scan.stl", tmp_path / "box.step", tmp_path / "out", device="cpu", align=False,
              pdf=False, do_map=False, do_zones=False, do_histogram=False, do_section=False, n_probes=1,
              auto_exclude_2mm=False, exclude_faces=[tmp_path / "faces.stl"], spec_version="v3")
    chosen = [e for e in rep["not_inspected"] if e["reason"] == "user face selection"]
    assert chosen and chosen[0]["n"] > 0
    uf = rep["stats"]["user_face_exclusions"]
    assert uf["n_points"] == chosen[0]["n"]
    assert uf["pct_of_scan"] > 5.0
    assert "not counted" in uf["line"] or "not in the 5" in uf["line"]
    assert rep["stats"]["pct_excluded"] <= 5.0
    assert rep["stats"]["excluded_over_5pct"] is False
    assert "13.9" not in str(rep["stats"].get("result_label") or "")
    assert rep["stats"]["spec_metrics"]["n_user_face"] == uf["n_points"]
    with pytest.raises(ValueError, match="cannot read face selection"):
        run(tmp_path / "scan.stl", tmp_path / "box.step", tmp_path / "bad", device="cpu", align=False,
            pdf=False, do_map=False, do_zones=False, do_histogram=False, do_section=False, n_probes=1,
            auto_exclude_2mm=False, exclude_faces=[tmp_path / "missing-face.stl"], spec_version="v3")


def test_stats_table_wraps_rule_and_engine_limit_inside_the_cells():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from meshsolid.metrology_pdf import draw_stats_table
    long = ("rms <= 0.03 mm, >= 90 % within the band with beyond-cap points counted as failures, "
            "<= 5 % excluded, and the engine-limit rule repeats so the cell would overflow. ") * 4
    rows = [
        ["rule", long],
        ["engine-limit", "FAIL · 13.9 % excluded > 5 %  " + long],
        ["rms uncapped", "0.0123 mm"],
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=100)
    wrapped, artists = draw_stats_table(ax, rows, [0.34, 0.66], fontsize=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    flat = [cell for row in wrapped for cell in row]
    for (text, rect), src in zip(artists, flat):
        if src in {"rms uncapped", "0.0123 mm"}:
            continue
        tb = text.get_window_extent(renderer)
        rb = rect.get_window_extent(renderer)
        assert tb.x1 <= rb.x1 + 2.0
        assert tb.x0 >= rb.x0 - 2.0
    for row in wrapped:
        if str(row[0]).strip().lower() in {"rule", "engine-limit"}:
            assert "\n" in row[1]
            for line in row[1].split("\n"):
                assert len(line) <= 70
    plt.close(fig)


def _cylinder_with_chamfer():
    import numpy as np
    import trimesh
    R, H, nt = 20.0, 12.0, 36
    V, F = [], []

    def add(p):
        V.append(tuple(p))
        return len(V) - 1

    rings = []
    for k in range(6):
        z = H * k / 5
        rings.append([add((R * np.cos(2 * np.pi * i / nt), R * np.sin(2 * np.pi * i / nt), z)) for i in range(nt)])
    for k in range(5):
        for i in range(nt):
            a, b = rings[k][i], rings[k][(i + 1) % nt]
            c, d = rings[k + 1][i], rings[k + 1][(i + 1) % nt]
            F.append((a, b, c))
            F.append((b, d, c))

    def cap(z, outward, rmax):
        center = add((0, 0, z))
        prev = None
        for r in np.linspace(0, rmax, 5)[1:]:
            row = [add((r * np.cos(2 * np.pi * i / nt), r * np.sin(2 * np.pi * i / nt), z)) for i in range(nt)]
            for i in range(nt):
                c, d = row[i], row[(i + 1) % nt]
                if prev is None:
                    F.append((center, c, d) if outward else (center, d, c))
                else:
                    a, b = prev[i], prev[(i + 1) % nt]
                    if outward:
                        F.append((a, c, b))
                        F.append((b, c, d))
                    else:
                        F.append((a, b, c))
                        F.append((b, d, c))
            prev = row
        return prev

    cap(0.0, False, R)
    # The rotation axis often points -Z, so the high-z cap is the back face.
    inner = cap(H, True, R - 1.2)
    # Steep chamfer, still within 3 mm of the flat back face, so its normal is not axial.
    outer = [add((R * np.cos(2 * np.pi * i / nt), R * np.sin(2 * np.pi * i / nt), H - 1.5)) for i in range(nt)]
    for i in range(nt):
        a, b = inner[i], inner[(i + 1) % nt]
        c, d = outer[i], outer[(i + 1) % nt]
        F.append((a, c, b))
        F.append((b, c, d))
    mesh = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, int), process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def test_whole_zone_exclude_includes_the_chamfer_and_skips_the_5pct_cap(tmp_path):
    import numpy as np
    import trimesh
    from meshsolid.metrology import classify_zones, run, zone_membership_mask
    part = _cylinder_with_chamfer()
    zones, kind, _note = classify_zones(part, part)
    assert kind == "impeller"
    mask, _zk, _n = zone_membership_mask(part, part, "backface")
    P = np.asarray(part.vertices, float)
    r = np.linalg.norm(P[:, :2], axis=1)
    chamfer = (np.abs(P[:, 2] - 10.5) < 0.2) & (r > 19)
    assert chamfer.any()
    assert int((chamfer & (zones == "backface")).sum()) == 0
    assert int((chamfer & mask).sum()) == int(chamfer.sum())
    part.export(tmp_path / "scan.stl")
    part.export(tmp_path / "solid.stl")
    rep = run(tmp_path / "scan.stl", tmp_path / "solid.stl", tmp_path / "out", device="cpu",
              align=False, pdf=False, do_map=False, do_zones=False, do_histogram=False,
              do_section=False, n_probes=1, auto_exclude_2mm=False, exclude_zones=["backface"])
    rows = rep["stats"]["zone_exclusions"]
    assert rows and rows[0]["zone"] == "backface"
    assert rows[0]["n_points"] >= int(mask.sum())
    assert "not counted" in rows[0]["line"] or "not in the 5" in rows[0]["line"]
    assert rep["stats"]["pct_excluded"] <= 5.0
    assert rep["stats"]["excluded_over_5pct"] is False
    assert rep["stats"]["spec_metrics"]["n_zone_excluded"] == rows[0]["n_points"]
    # a zone name that matches nothing is reported with a zero count, not a crash
    empty = run(tmp_path / "scan.stl", tmp_path / "solid.stl", tmp_path / "empty", device="cpu",
                align=False, pdf=False, do_map=False, do_zones=False, do_histogram=False,
                do_section=False, n_probes=1, auto_exclude_2mm=False, exclude_zones=["blades"])
    assert empty["stats"]["zone_exclusions"][0]["n_points"] == 0
    box = trimesh.creation.box(extents=(30, 20, 10))
    with pytest.raises(ValueError, match="not recognised"):
        zone_membership_mask(box, box, "backface")
    with pytest.raises(ValueError, match="unknown zone"):
        zone_membership_mask(part, part, "nope")
    bare = part.copy()
    bare.vertices = bare.vertices[:0]
    bare.faces = bare.faces[:0]
    with pytest.raises(ValueError, match="no vertices"):
        zone_membership_mask(bare, part, "backface")


def test_backface_balance_ring_is_its_own_line_and_refuses_a_box(tmp_path):
    import trimesh
    from meshsolid.balance_ring import BackfaceRingError, detect_backface_ring
    from meshsolid.metrology import rotation_axis, run
    from meshsolid.pipeline import Params, run as engine_run
    part = _cylinder_with_chamfer()
    centre, direction = rotation_axis(part)
    ring = detect_backface_ring(part.vertices, centre, direction, 8.0,
                                normals=part.vertex_normals)
    assert ring["n_points"] > 0
    assert ring["radius_outer_mm"] - ring["radius_inner_mm"] == pytest.approx(8.0, abs=1.5)
    assert "not counted" in ring["line"]
    with pytest.raises(ValueError, match="positive"):
        detect_backface_ring(part.vertices, centre, direction, 0)
    box = trimesh.creation.box(extents=(40, 25, 12))
    bc, bu = rotation_axis(box)
    with pytest.raises(BackfaceRingError, match="no axisymmetric backface"):
        detect_backface_ring(box.vertices, bc, bu, 30.0, normals=box.vertex_normals)
    part.export(tmp_path / "scan.stl")
    part.export(tmp_path / "solid.stl")
    rep = run(tmp_path / "scan.stl", tmp_path / "solid.stl", tmp_path / "out", device="cpu",
              align=False, pdf=False, do_map=False, do_zones=False, do_histogram=False,
              do_section=False, n_probes=1, auto_exclude_2mm=False, backface_ring_mm=8.0)
    info = rep["stats"]["backface_ring"]
    assert info["n_points"] > 0
    assert "not counted" in info["line"] or "not in the 5" in info["line"]
    assert rep["stats"]["pct_excluded"] <= 5.0
    assert rep["stats"]["spec_metrics"]["n_backface_ring"] == info["n_points"]
    box.export(tmp_path / "box.stl")
    failed = engine_run(tmp_path / "box.stl", None, None,
                        Params(backface_ring_mm=30.0, impeller="off", gears="off", screws="off",
                               splines="off", freeform=False, threads=False))
    assert failed[0]["end_reason"] == "crashed"
    assert "no axisymmetric backface" in failed[0]["failure"]
    assert "step" not in failed[0]


def test_demo_families_are_deterministic_and_the_scorer_records_a_row(tmp_path):
    from meshsolid.demo_parts import FAMILIES, generate, iter_parts, score_parts
    parts = list(iter_parts(variants=2, seed=3, resolution="low", noise=0.01, tilt_deg=2.0))
    assert len(parts) == 16
    assert {p["family"] for p in parts} == set(FAMILIES)
    again = generate("spur_gear", seed=3, variant=1, noise=0.01, tilt_deg=2.0, resolution="low")
    match = next(p for p in parts if p["id"] == again["id"])
    assert (match["mesh"].vertices == again["mesh"].vertices).all()
    with pytest.raises(KeyError, match="unknown demo family"):
        generate("not-a-part")
    subset = list(iter_parts(variants=1, seed=2, resolution="low", noise=0.01, tilt_deg=1.0,
                             families=("bent_sheet_bracket",)))
    rows = score_parts(subset, tmp_path)
    assert rows[0]["family"] == "bent_sheet_bracket"
    assert rows[0]["end_reason"] in {"ok", "rejected_by_gate", "crashed", "timed_out", "cancelled"}
    assert "missing_material_pct" in rows[0]
    if rows[0]["end_reason"] != "ok":
        assert rows[0]["failing_stage"]
    assert (tmp_path / "score.json").is_file() and (tmp_path / "score.csv").is_file()


def test_repeat_scan_noise_recovers_sigma_and_rejects_a_missing_file(tmp_path):
    import numpy as np
    import trimesh
    from meshsolid.scan_noise import ScanNoiseError, main as scan_noise_main, repeat_scan_report
    n, pitch, sigma = 28, 1.0, 0.04
    xs = np.arange(n) * pitch
    x, y = np.meshgrid(xs, xs)
    v = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [(a, a + 1, a + n), (a + 1, a + n + 1, a + n)]
    base = trimesh.Trimesh(v, np.asarray(faces, int), process=False)
    base.fix_normals()
    rng = np.random.default_rng(11)
    a = base.copy()
    b = base.copy()
    a.vertices = np.asarray(a.vertices) + rng.normal(0, sigma, a.vertices.shape) * np.array([0, 0, 1.0])
    b.vertices = np.asarray(b.vertices) + rng.normal(0, sigma, b.vertices.shape) * np.array([0, 0, 1.0])
    b.apply_translation([0.2, -0.15, 0.1])
    report = repeat_scan_report(a, b, part_id="plate-1", v3_baseline_rms=0.08, target_rms=0.03, samples=4000, seed=11)
    assert report["single_scan_sigma_mm"] == pytest.approx(sigma, rel=0.20)
    assert report["diff_rms_mm"] == pytest.approx(report["single_scan_sigma_mm"] * np.sqrt(2), abs=1e-5)
    assert "√2" in report["sqrt2_note"]
    budget = np.sqrt(max(0.0, 0.03 ** 2 - report["single_scan_sigma_mm"] ** 2))
    assert report["model_error_budget_mm"] == pytest.approx(budget, abs=1e-6)
    assert report["variance_reduction_from_v3"]["variance_reduction_mm2"] == pytest.approx(0.08 ** 2 - 0.03 ** 2, abs=1e-8)
    a.export(tmp_path / "a.stl")
    b.export(tmp_path / "b.stl")
    out = tmp_path / "noise.json"
    assert scan_noise_main([str(tmp_path / "a.stl"), str(tmp_path / "b.stl"), "--out", str(out),
                            "--part-id", "plate-1", "--target-rms", "0.03", "--samples", "4000", "--seed", "11"]) == 0
    assert scan_noise_main([str(tmp_path / "missing.stl"), str(tmp_path / "b.stl"), "--out", str(out)]) == 1
    with pytest.raises(ScanNoiseError, match="positive"):
        repeat_scan_report(a, b, target_rms=-1)
