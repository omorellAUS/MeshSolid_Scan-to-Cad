"""Stage 3A PR 2: clean CAD-to-STL bracket fixture lane and failure-stage taxonomy."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
from OCP.TopAbs import TopAbs_SOLID

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures_3a_brackets import (  # noqa: E402
    FIXTURES,
    build_fixture,
    export_fixture_stl,
    fixture_manifest,
)
from meshsolid.failure_taxonomy import (  # noqa: E402
    FAILURE_CLASSES,
    FAILURE_STAGES,
    classify_failure_taxonomy,
    validate_fixture_manifest,
)
from meshsolid.manifest import MANIFEST_SCHEMA_VERSION, build_manifest, inspect_mesh_hygiene, write_manifest  # noqa: E402
from meshsolid.occ_util import check, count, volume  # noqa: E402

FIXTURE_NAMES = ["light_bracket_clean", "l_bracket", "gusseted_plate", "clevis_lug"]


# ---------------------------------------------------------------------------
# 1. Clean CAD-to-STL fixture lane
# ---------------------------------------------------------------------------

def test_fixture_manifest_schema_families_and_lanes():
    doc = fixture_manifest()
    assert doc["schema_version"] == "3a-fixture-v1"
    res = validate_fixture_manifest(doc)
    assert res["ok"], res["errors"]
    assert res["families"] == ["clevis_lug", "gusseted_plate", "l_bracket", "light_bracket"]
    assert doc["lanes"] == ["cad_stl_clean", "cad_stl_tessellation_stress", "raw_scan"]
    assert sorted(FIXTURES) == sorted(FIXTURE_NAMES)
    assert all(f["lane"] == "cad_stl_clean" and f["noise_mm"] == 0.0 for f in doc["fixtures"])

    bad = copy.deepcopy(doc)
    bad["fixtures"][0]["lane"] = "noisy"
    bad["fixtures"][1]["family"] = "impeller"
    res = validate_fixture_manifest(bad)
    assert res["ok"] is False and len(res["errors"]) == 2
    assert validate_fixture_manifest({"schema_version": "x", "fixtures": []})["ok"] is False


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_clean_bracket_fixture_is_closed_solid_and_watertight_stl(name, tmp_path):
    shape, truth = build_fixture(name)
    assert check(shape)
    assert volume(shape) > 0
    assert count(shape, TopAbs_SOLID) == 1
    assert truth["fixture_lane"] == "clean_cad_stl"

    stl = tmp_path / f"{name}.stl"
    mesh, _ = export_fixture_stl(name, stl)
    assert stl.is_file() and stl.stat().st_size > 0
    hyg = inspect_mesh_hygiene(mesh)
    assert hyg["hygiene_status"] == "clean", hyg
    assert hyg["is_watertight"] is True
    assert hyg["non_manifold_edges"] == 0
    # deterministic tessellation
    mesh2, _ = export_fixture_stl(name, tmp_path / f"{name}_b.stl")
    assert len(mesh.faces) == len(mesh2.faces)


# ---------------------------------------------------------------------------
# 2. Failure-stage taxonomy
# ---------------------------------------------------------------------------

def _bracket_report():
    return {
        "version": "2.1.0",
        "input": "LIGHT_BRACKET.stl",
        "status": "failed",
        "end_reason": "builder_failed",
        "mesh_source": "cad_export",
        "input_class": {"class": "clean_cad"},
        "stages": {
            "hygiene": {"hygiene_status": "clean", "findings": []},
            "build": {
                "builder": "local_trim",
                "ok": False,
                "cell_precheck": {"skipped": True, "reason": "bspline/freeform regions present"},
                "attempts": [
                    {
                        "name": "local_trim",
                        "free_edges": 109,
                        "tangent_contacts": 24,
                        "regions_without_piece": [17, 18],
                        "no_piece_diag": {
                            "17": {"kind": "torus", "pieces": [{"drop_reason": "below_keep_fraction"}]},
                            "18": {"kind": "torus", "pieces": [{"drop_reason": "below_keep_fraction"}]},
                        },
                        "region_trim_diag": [
                            {"region": 17, "kind": "torus", "issues": ["no_kept_piece", "free_edges"]},
                            {"region": 18, "kind": "torus", "issues": ["no_kept_piece", "free_edges"]},
                        ],
                    },
                    {
                        "name": "local_trim_retry1",
                        "free_edges": 111,
                        "tangent_contacts": 24,
                        "regions_without_piece": [17, 18],
                        "early_exit_reason": "free_edges did not improve (109 -> 111)",
                    },
                ],
            },
        },
    }


def _assert_shape(t):
    assert t["schema_version"] == "3a-taxonomy-v1"
    assert t["failure_stage"] in FAILURE_STAGES
    assert t["failure_class"] in FAILURE_CLASSES
    assert isinstance(t["evidence"], list)
    json.dumps(t)


def test_taxonomy_ok_report_is_none():
    t = classify_failure_taxonomy({"status": "ok", "end_reason": "ok", "stages": {"build": {"ok": True, "free_edges": 0}}})
    _assert_shape(t)
    assert t["failure_stage"] == "none"
    assert t["failure_class"] == "none"
    assert t["fixture_lane"] == "unknown"


def test_taxonomy_light_bracket_fillet_stitch_topology_failure():
    rep = _bracket_report()
    t = classify_failure_taxonomy(rep)
    _assert_shape(t)
    assert t["failure_stage"] == "fillet_stitch"
    assert t["failure_class"] == "topology_failure"
    assert t["fixture_lane"] == "clean_cad_stl"
    assert "fillet_stitch:regions_without_piece=17,18" in t["evidence"]
    assert "fillet_stitch:free_edges=111" in t["evidence"]
    assert classify_failure_taxonomy(copy.deepcopy(rep)) == t


def test_taxonomy_stage1_hub_revolve_bspline_profile_error():
    rep = {
        "input": "STAGE1.stl",
        "status": "failed",
        "end_reason": "builder_failed",
        "failure": "impeller hub_revolve: BSplineProfileError: BSpline curve construction failed",
        "failure_detail": {"builder": "impeller", "stage": "hub_revolve", "reason": "BSplineProfileError"},
        "mesh_source": "scan",
        "stages": {"hygiene": {"hygiene_status": "clean"}},
    }
    t = classify_failure_taxonomy(rep)
    _assert_shape(t)
    assert t["failure_stage"] == "primitive_fit"
    assert t["failure_class"] == "topology_failure"
    assert t["fixture_lane"] == "noisy_raw_scan"


def test_taxonomy_pinion_a_gate_rejection_is_fidelity_drift():
    rep = {
        "input": "PINION_A.stl",
        "status": "rejected",
        "end_reason": "rejected_by_gate",
        "accuracy": {"class": "machined"},
        "deviation": {
            "mesh_vertices_to_solid": {"rms": 0.7444, "p95": 0.1412},
            "acceptance": {"passed": False},
        },
        "stages": {"build": {"ok": True, "free_edges": 0}},
    }
    t = classify_failure_taxonomy(rep)
    _assert_shape(t)
    assert t["failure_class"] == "fidelity_drift"
    assert t["exit_code"] == 3


def test_taxonomy_segmentation_failure():
    rep = {
        "status": "failed",
        "end_reason": "builder_failed",
        "stages": {"segmentation": {"ok": False, "n_regions": 0}},
    }
    t = classify_failure_taxonomy(rep)
    assert t["failure_stage"] == "segmentation"
    assert t["failure_class"] == "topology_failure"


def test_taxonomy_sketch_loop_closure_failure():
    rep = {
        "status": "failed",
        "end_reason": "builder_failed",
        "failure": "extrude_profile failed: profile wire not closed",
        "failure_detail": {"stage": "extrude_profile", "reason": "profile wire not closed"},
    }
    t = classify_failure_taxonomy(rep)
    assert t["failure_stage"] == "sketch_loop_closure"
    assert t["failure_class"] == "topology_failure"


def test_taxonomy_boolean_cut_blade_trim_timeout_and_split_failures():
    rep = {
        "status": "failed",
        "end_reason": "builder_failed",
        "failure": "BladeTrimTimeout: blade trim exceeded budget",
    }
    t = classify_failure_taxonomy(rep)
    assert t["failure_stage"] == "boolean_cut"
    assert t["failure_class"] == "topology_failure"

    rep2 = {
        "status": "failed",
        "end_reason": "builder_failed",
        "stages": {"build": {"ok": False, "split_failed_regions": [4, 9], "maker_volume_skipped": "budget"}},
    }
    t2 = classify_failure_taxonomy(rep2)
    assert t2["failure_stage"] == "boolean_cut"


def test_taxonomy_both_when_topology_and_gate_fail_together():
    rep = _bracket_report()
    rep["deviation"] = {"acceptance": {"passed": False}}
    t = classify_failure_taxonomy(rep)
    assert t["failure_class"] == "both"
    assert t["failure_stage"] == "fillet_stitch"


def test_taxonomy_quarantine_accounting_invariant():
    rep = _bracket_report()
    rep["hybrid_export"] = {
        "status": "hybrid_partial",
        "input_faces": 12,
        "exported_faces": 6,
        "quarantined_faces": 6,
        "silent_drops": 0,
    }
    qa = classify_failure_taxonomy(rep)["quarantine_accounting"]
    assert qa["hybrid_export_recorded"] is True
    assert qa["input_faces"] == qa["exported_faces"] + qa["quarantined_faces"]
    assert qa["silent_drops"] == 0
    assert qa["invariant_ok"] is True

    rep["hybrid_export"]["input_faces"] = 13
    qa = classify_failure_taxonomy(rep)["quarantine_accounting"]
    assert qa["balanced"] is False and qa["invariant_ok"] is False


# ---------------------------------------------------------------------------
# 3. Manifest wiring (additive, 2.0.9-choke-v1 compatible)
# ---------------------------------------------------------------------------

def test_manifest_carries_stage3a_taxonomy_and_keeps_209_schema(tmp_path):
    rep = _bracket_report()
    rp = tmp_path / "bracket.report.json"
    manifest, mp = write_manifest(rep, rp)
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION == "2.0.9-choke-v1"
    assert manifest["stage3a_taxonomy"]["failure_stage"] == "fillet_stitch"
    assert rep["stage3a_taxonomy"] == manifest["stage3a_taxonomy"]
    loaded = json.loads(mp.read_text(encoding="utf-8"))
    assert loaded["stage3a_taxonomy"]["failure_class"] == "topology_failure"
    assert set(loaded["choke_points"]) == {"intake_gate", "route_feature_check", "sew_build_fault", "sign_off_deviation"}
    assert build_manifest(rep)["schema_version"] == "2.0.9-choke-v1"


# ---------------------------------------------------------------------------
# 4. End-to-end pipeline on a clean bracket fixture
# ---------------------------------------------------------------------------

def test_pipeline_run_on_clean_l_bracket_records_taxonomy(tmp_path):
    from meshsolid.pipeline import Params, run

    stl = tmp_path / "l_bracket.stl"
    export_fixture_stl("l_bracket", stl)
    step = tmp_path / "l_bracket.step"
    report = tmp_path / "l_bracket.report.json"
    pr = Params()
    assert pr.crease_denoise == "off"
    run(str(stl), str(step), str(report), pr)

    rep = json.loads(report.read_text(encoding="utf-8"))
    tax = rep["stage3a_taxonomy"]
    _assert_shape(tax)
    manifests = sorted(tmp_path.glob("*manifest*.json"))
    assert manifests, list(tmp_path.iterdir())
    man = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert man["schema_version"] == "2.0.9-choke-v1"
    assert man["stage3a_taxonomy"] == tax
    if rep.get("status") == "ok":
        assert tax["failure_stage"] == "none" and tax["failure_class"] == "none"
    qa = tax["quarantine_accounting"]
    assert qa["input_faces"] == qa["exported_faces"] + qa["quarantined_faces"]
    assert qa["silent_drops"] == 0
