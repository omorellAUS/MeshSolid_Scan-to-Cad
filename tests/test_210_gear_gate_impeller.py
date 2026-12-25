"""Stage 2 (2.1.0) PR 4 regression tests:
- Separate gear/pinion tooth-flank & root-fillet rms/p95 acceptance gates
  calibrated from PINION_A + explicit handoff_parametric signalling in manifest.json
- _GridInterp2 .npz fallback capture/load round-trip, interpolation accuracy,
  boundary clamping, and non-finite / minimal grid edge cases.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from meshsolid.accuracy import class_limits
from meshsolid.gear_gate import (
    GEAR_GATE_SCHEMA_VERSION,
    GearGateSpec,
    evaluate_gear_gate,
    gear_gate_spec,
    summarize_gear_gate_from_report,
)
from meshsolid.impeller import (
    _Ext2,
    _GridInterp2,
    _load_grid_capture,
    _save_grid_capture,
)
from meshsolid.manifest import MANIFEST_SCHEMA_VERSION, build_manifest


def _pinion_a_meta() -> dict:
    return {
        "detected": True,
        "teeth": 14,
        "hand": "right",
        "face_width_mm": 28.5,
        "bore_diameter_mm": 22.0,
        "snapped": {
            "normal_module": 2.5,
            "pitch_diameter": 36.12,
            "normal_pressure_angle_deg": 20.0,
            "root_fillet_radius": 0.625,
        },
    }


# ---------------------------------------------------------------------------
# 1. Separate gear/pinion tooth-flank & root-fillet acceptance gate
# ---------------------------------------------------------------------------

def test_machined_gear_gate_never_weakens_accuracy_class():
    cls_rms, cls_p95 = class_limits("machined")
    spec = gear_gate_spec("machined")
    assert isinstance(spec, GearGateSpec)
    assert spec.accuracy_class == "machined"
    assert spec.flank_rms_max_mm == pytest.approx(cls_rms)
    assert spec.flank_p95_max_mm == pytest.approx(cls_p95)
    assert spec.flank_rms_max_mm == pytest.approx(0.020)
    assert spec.flank_p95_max_mm == pytest.approx(0.040)
    assert spec.fillet_rms_max_mm == pytest.approx(0.035)
    assert spec.fillet_p95_max_mm == pytest.approx(0.070)


def test_gear_gate_pinion_a_calibrated_failure_signals_handoff_parametric():
    # PINION_A measured overall rms=0.7444 mm, p95=0.1412 mm on machined class.
    rng = np.random.default_rng(210)
    flank_dev = np.concatenate([rng.normal(0.0, 0.06, 900), np.full(100, 0.25)])
    fillet_dev = np.concatenate([rng.normal(0.0, 0.12, 900), np.full(100, 2.25)])
    res = evaluate_gear_gate(
        flank_dev,
        fillet_dev,
        gear_meta=_pinion_a_meta(),
        accuracy="machined",
        overall_rms_mm=0.7444,
        overall_p95_mm=0.1412,
    )
    assert res["schema"] == GEAR_GATE_SCHEMA_VERSION
    assert res["passed"] is False
    assert res["recommended_action"] == "handoff_parametric"
    assert res["flank"]["passed"] is False
    assert res["fillet"]["passed"] is False
    assert res["overall"]["rms"] == pytest.approx(0.7444)
    assert res["overall"]["p95"] == pytest.approx(0.1412)
    ho = res["parametric_handoff"]
    assert ho["required"] is True
    assert ho["tooth_count"] == 14
    assert ho["module_mm"] == pytest.approx(2.5)
    assert ho["pitch_diameter_mm"] == pytest.approx(36.12)
    assert ho["bore_diameter_mm"] == pytest.approx(22.0)
    assert ho["pressure_angle_deg"] == pytest.approx(20.0)
    assert ho["root_fillet_radius_mm"] == pytest.approx(0.625)
    assert "flank_" in ho["reason"] and "fillet_" in ho["reason"]
    # JSON-serializable
    json.dumps(res)


def test_gear_gate_flank_pass_fillet_fail_triggers_handoff():
    flank_dev = np.full(200, 0.012)   # rms=0.012 <= 0.020, p95=0.012 <= 0.040
    fillet_dev = np.full(200, 0.085)  # rms=0.085 > 0.035, p95=0.085 > 0.070
    res = evaluate_gear_gate(flank_dev, fillet_dev, gear_meta=_pinion_a_meta(), accuracy="machined")
    assert res["flank"]["passed"] is True
    assert res["fillet"]["passed"] is False
    assert res["passed"] is False
    assert res["recommended_action"] == "handoff_parametric"
    assert res["parametric_handoff"]["required"] is True


def test_gear_gate_flank_fail_fillet_pass_triggers_handoff():
    flank_dev = np.full(200, 0.055)   # rms=0.055 > 0.020, p95=0.055 > 0.040
    fillet_dev = np.full(200, 0.020)  # rms=0.020 <= 0.035, p95=0.020 <= 0.070
    res = evaluate_gear_gate(flank_dev, fillet_dev, gear_meta=_pinion_a_meta(), accuracy="machined")
    assert res["flank"]["passed"] is False
    assert res["fillet"]["passed"] is True
    assert res["passed"] is False
    assert res["recommended_action"] == "handoff_parametric"
    assert res["parametric_handoff"]["required"] is True


def test_gear_gate_both_pass_machined_accepts_step():
    flank_dev = np.linspace(-0.015, 0.015, 400)
    fillet_dev = np.linspace(-0.028, 0.028, 400)
    res = evaluate_gear_gate(flank_dev, fillet_dev, gear_meta=_pinion_a_meta(), accuracy="machined")
    assert res["flank"]["passed"] is True
    assert res["fillet"]["passed"] is True
    assert res["passed"] is True
    assert res["recommended_action"] == "accept_step"
    assert res["parametric_handoff"]["required"] is False
    assert res["parametric_handoff"]["reason"] == "within_tolerance"


def test_gear_gate_missing_measurements_fail_closed():
    res = evaluate_gear_gate([], [0.01, 0.01], accuracy="machined")
    assert res["passed"] is False
    assert res["recommended_action"] == "handoff_parametric"
    assert any("missing_flank_measurements" in r for r in res["reasons"])


# ---------------------------------------------------------------------------
# 2. Manifest sign_off_deviation gear_gate & handoff_parametric wiring
# ---------------------------------------------------------------------------

def test_manifest_sign_off_deviation_pinion_a_handoff_parametric():
    rep = {
        "status": "rejected",
        "end_reason": "rejected_by_gate",
        "accuracy": {"class": "machined"},
        "deviation": {
            "mesh_vertices_to_solid": {"rms": 0.7444, "p95": 0.1412, "max": 3.21},
            "acceptance": {"passed": False, "rms_limit": 0.020, "p95_limit": 0.040},
        },
        "gear": {
            **_pinion_a_meta(),
            "deviation_zones": {
                "mid_flank": {"n": 4200, "rms": 0.061, "p95": 0.118, "max": 0.32},
                "root": {"n": 1850, "rms": 0.412, "p95": 0.245, "max": 2.95},
            },
        },
    }
    m = build_manifest(rep)
    assert m["schema_version"] == MANIFEST_SCHEMA_VERSION
    so = m["choke_points"]["sign_off_deviation"]
    assert so["recommended_action"] == "handoff_parametric"
    assert "gear_gate" in so
    gg = so["gear_gate"]
    assert gg["passed"] is False
    assert gg["recommended_action"] == "handoff_parametric"
    assert gg["flank"]["passed"] is False
    assert gg["fillet"]["passed"] is False
    assert gg["parametric_handoff"]["tooth_count"] == 14
    assert gg["parametric_handoff"]["module_mm"] == pytest.approx(2.5)
    assert m["triage_summary"]["primary_choke_point"] == "sign_off_deviation"
    assert m["triage_summary"]["recommended_action"] == "handoff_parametric"


def test_manifest_non_gear_report_keeps_sign_off_backward_compatible():
    rep = {
        "status": "ok",
        "end_reason": "ok",
        "gear": {"detected": False, "reason": "no N-fold periodic zone"},
        "deviation": {
            "mesh_vertices_to_solid": {"rms": 0.008, "p95": 0.015, "max": 0.03},
            "acceptance": {"passed": True, "rms_limit": 0.020, "p95_limit": 0.040},
        },
    }
    assert summarize_gear_gate_from_report(rep) is None
    m = build_manifest(rep)
    so = m["choke_points"]["sign_off_deviation"]
    assert "gear_gate" not in so
    assert so["recommended_action"] == "accept_step"


# ---------------------------------------------------------------------------
# 3. _GridInterp2 .npz fallback validation
# ---------------------------------------------------------------------------

def test_grid_interp2_npz_capture_load_and_round_trip(tmp_path: Path):
    pc = np.linspace(0.0, 1.0, 17)
    vc = np.linspace(0.05, 0.95, 13)
    PP, VV = np.meshgrid(pc, vc, indexing="ij")
    G = 0.25 * np.sin(np.pi * PP) * np.cos(0.5 * np.pi * VV) + 0.1 * PP - 0.05 * VV
    cnt = np.full(G.shape, 25, dtype=int)
    errors = ["s x1: ValueError: mock fitpack failure", "lsq: ValueError: mock lsq failure"]

    npz_path = _save_grid_capture(tmp_path, sg=1, pc=pc, vc=vc, G=G, cnt=cnt, errors=errors, tag="test")
    assert npz_path is not None and Path(npz_path).exists()

    cap = _load_grid_capture(npz_path)
    assert cap["sg"] == 1
    assert cap["errors"] == errors
    assert np.array_equal(cap["pc"], pc)
    assert np.array_equal(cap["vc"], vc)
    assert np.array_equal(cap["G"], G)

    direct = _GridInterp2(pc, vc, G)
    reloaded = _GridInterp2.from_npz(npz_path)
    qp = np.linspace(0.02, 0.98, 29)
    qv = np.linspace(0.08, 0.92, 23)
    QP, QV = np.meshgrid(qp, qv, indexing="ij")
    assert np.array_equal(direct.ev(QP, QV), reloaded.ev(QP, QV))
    assert np.array_equal(direct.ev(QP, QV, dx=1), reloaded.ev(QP, QV, dx=1))
    assert np.array_equal(direct.ev(QP, QV, dy=1), reloaded.ev(QP, QV, dy=1))

    # Verify _Ext2 wrapper works cleanly with reloaded _GridInterp2
    ext = _Ext2(reloaded, (pc[0], vc[0]), (pc[-1], vc[-1]), lin=(False, False, False, True))
    vals = ext(np.array([-0.1, 0.5, 1.1]), np.array([0.0, 0.5, 1.05]))
    assert np.all(np.isfinite(vals))


def test_grid_interp2_bilinear_exact_and_curved_blade_accuracy():
    # Exact on bilinear surface f(p, v) = a + b*p + c*v + d*p*v
    pc = np.linspace(0.0, 1.0, 9)
    vc = np.linspace(0.0, 1.0, 7)
    PP, VV = np.meshgrid(pc, vc, indexing="ij")
    G_lin = 1.2 - 0.7 * PP + 0.4 * VV + 0.9 * PP * VV
    interp_lin = _GridInterp2(pc, vc, G_lin)
    qp = np.linspace(0.05, 0.95, 31)
    qv = np.linspace(0.05, 0.95, 25)
    QP, QV = np.meshgrid(qp, qv, indexing="ij")
    expected_lin = 1.2 - 0.7 * QP + 0.4 * QV + 0.9 * QP * QV
    assert np.max(np.abs(interp_lin(QP, QV) - expected_lin)) < 1e-12

    # High accuracy on smooth curved synthetic blade surface
    pc_c = np.linspace(0.0, 1.0, 41)
    vc_c = np.linspace(0.0, 1.0, 33)
    PPc, VVc = np.meshgrid(pc_c, vc_c, indexing="ij")
    G_curv = 0.35 * np.sin(1.2 * np.pi * PPc) * (0.6 + 0.4 * VVc ** 2) + 0.15 * np.cos(np.pi * VVc)
    interp_curv = _GridInterp2(pc_c, vc_c, G_curv)
    expected_curv = 0.35 * np.sin(1.2 * np.pi * QP) * (0.6 + 0.4 * QV ** 2) + 0.15 * np.cos(np.pi * QV)
    err = interp_curv.ev(QP, QV) - expected_curv
    rms = float(np.sqrt(np.mean(err ** 2)))
    assert rms < 5e-4


def test_grid_interp2_boundary_clamping_and_determinism():
    pc = np.linspace(0.1, 0.9, 9)
    vc = np.linspace(0.2, 0.8, 7)
    PP, VV = np.meshgrid(pc, vc, indexing="ij")
    G = 2.0 * PP - 3.0 * VV
    interp = _GridInterp2(pc, vc, G)

    # Out-of-bounds queries clamp deterministically to grid boundary values
    assert interp.ev(-5.0, -5.0) == pytest.approx(interp.ev(0.1, 0.2))
    assert interp.ev(5.0, 5.0) == pytest.approx(interp.ev(0.9, 0.8))
    assert interp.ev(-1.0, 0.5) == pytest.approx(interp.ev(0.1, 0.5))
    assert interp.ev(0.5, 9.0) == pytest.approx(interp.ev(0.5, 0.8))

    # Deterministic across repeated evaluations
    q1 = interp.ev(np.array([-0.5, 0.3, 1.5]), np.array([0.0, 0.5, 1.2]))
    q2 = interp.ev(np.array([-0.5, 0.3, 1.5]), np.array([0.0, 0.5, 1.2]))
    assert np.array_equal(q1, q2)


def test_grid_interp2_nonfinite_fill_minimal_grid_and_validation_errors(tmp_path: Path):
    # Minimal 2x2 grid works
    g2 = _GridInterp2([0.0, 1.0], [0.0, 1.0], [[0.0, 1.0], [2.0, 3.0]])
    assert float(g2.ev(0.5, 0.5)) == pytest.approx(1.5)
    assert g2.nonfinite_filled == 0

    # Isolated NaN/Inf cells are filled from nearest finite neighbor
    pc = np.linspace(0.0, 1.0, 5)
    vc = np.linspace(0.0, 1.0, 5)
    PP, VV = np.meshgrid(pc, vc, indexing="ij")
    G = PP + VV
    G[2, 2] = np.nan
    G[0, 4] = np.inf
    gn = _GridInterp2(pc, vc, G)
    assert gn.nonfinite_filled == 2
    assert np.all(np.isfinite(gn.ev(PP, VV)))
    assert np.all(np.isfinite(gn.ev(PP, VV, dx=1)))
    assert np.all(np.isfinite(gn.ev(PP, VV, dy=1)))

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        _GridInterp2([0.0], [0.0, 1.0], [[0.0, 1.0]])
    with pytest.raises(ValueError):
        _GridInterp2([1.0, 0.0], [0.0, 1.0], [[0.0, 1.0], [2.0, 3.0]])
    with pytest.raises(ValueError):
        _GridInterp2([0.0, 1.0], [0.0, 1.0], np.full((2, 2), np.nan))
    with pytest.raises(ValueError):
        _GridInterp2([0.0, 1.0], [0.0, 1.0], np.zeros((2, 3)))

    # Missing required keys in .npz raises ValueError
    bad_npz = tmp_path / "bad_capture.npz"
    np.savez(bad_npz, pc=pc, vc=vc)
    with pytest.raises(ValueError, match="missing required keys"):
        _GridInterp2.from_npz(bad_npz)
