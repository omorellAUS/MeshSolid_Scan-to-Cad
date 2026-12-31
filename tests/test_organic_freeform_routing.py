"""Tests for organic/freeform routing rule, CLI --route override, and whole-body B-spline skin."""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from meshsolid.cli import build_parser
from meshsolid.organic_skin import (
    ORGANIC_MAX_PLANAR_PATCH_FRAC,
    ORGANIC_MAX_TOP3_NORMAL_FRAC,
    ORGANIC_MIN_DOUBLY_CURVED_FRAC,
    ORGANIC_MIN_SMOOTH_AREA_FRAC,
    build_organic_skin,
    organic_signals,
    should_route_organic,
)


def _make_deformed_ellipsoid(subdivisions: int = 4) -> trimesh.Trimesh:
    sph = trimesh.creation.icosphere(subdivisions=subdivisions, radius=50.0)
    V = sph.vertices.copy()
    V[:, 0] *= 1.8
    V[:, 1] *= 0.8 + 0.15 * np.sin(V[:, 0] / 40.0)
    V[:, 2] *= 0.7 + 0.10 * np.cos(V[:, 0] / 30.0)
    return trimesh.Trimesh(vertices=V, faces=sph.faces, process=True)


def test_organic_routing_triggers_on_deformed_ellipsoid():
    m = _make_deformed_ellipsoid()
    routed, info = should_route_organic(m, "auto")
    sig = info["signals"]
    assert routed is True
    assert info["reason"] == "organic_signals_matched"
    assert sig["watertight"] is True
    assert sig["planar_patch_area_frac"] < ORGANIC_MAX_PLANAR_PATCH_FRAC
    assert sig["top3_normal_area_frac"] < ORGANIC_MAX_TOP3_NORMAL_FRAC
    assert sig["smooth_doubly_curved_area_frac"] >= ORGANIC_MIN_DOUBLY_CURVED_FRAC
    assert sig["smooth_area_frac"] >= ORGANIC_MIN_SMOOTH_AREA_FRAC


def test_organic_routing_rejects_box_and_cylinder():
    box = trimesh.creation.box((60.0, 40.0, 20.0))
    cyl = trimesh.creation.cylinder(radius=25.0, height=80.0, sections=48)
    for m in (box, cyl):
        routed, info = should_route_organic(m, "auto")
        assert routed is False
        assert info["reason"].startswith("not_organic:")


def test_organic_routing_explicit_overrides():
    box = trimesh.creation.box((60.0, 40.0, 20.0))
    ellip = _make_deformed_ellipsoid()

    r_force, i_force = should_route_organic(box, "freeform")
    assert r_force is True
    assert i_force["reason"] == "forced_freeform"

    r_ana, i_ana = should_route_organic(ellip, "analytic")
    assert r_ana is False
    assert i_ana["reason"] == "forced_analytic"

    with pytest.raises(ValueError):
        should_route_organic(ellip, "bogus")


def test_cli_route_flag_choices():
    ap = build_parser()
    assert ap.parse_args(["part.stl"]).route == "auto"
    assert ap.parse_args(["part.stl", "--route", "freeform"]).route == "freeform"
    assert ap.parse_args(["part.stl", "--route", "analytic"]).route == "analytic"
    with pytest.raises(SystemExit):
        ap.parse_args(["part.stl", "--route", "invalid"])


def test_build_organic_skin_rejects_open_mesh():
    m = _make_deformed_ellipsoid()
    open_m = trimesh.Trimesh(vertices=m.vertices, faces=m.faces[:-10], process=True)
    assert not open_m.is_watertight
    res = build_organic_skin(open_m)
    assert res.ok is False
    assert "watertight" in (res.reason or "").lower()


def test_build_organic_skin_deformed_ellipsoid_valid_solid_and_step(tmp_path):
    from meshsolid.occ_util import write_step
    from meshsolid.solid_check import verify_step_readback

    m = _make_deformed_ellipsoid(subdivisions=3)
    res = build_organic_skin(m, coarse_n=24, coarse_grid=36, fine_n=24, fine_grid=36)
    assert res.ok is True, f"organic skin failed: {res.reason}"
    assert res.shape is not None
    assert res.info["n_solids"] == 1
    assert res.info["valid_solid"] is True
    assert res.info["closed"] is True
    assert res.info["n_faces"] == 6
    assert res.info["outer_free_edges"] == 0
    assert res.info["through_bore_detected"] is False
    assert res.info["ray_rms_mm"] < 0.05

    vol_diff_pct = abs(res.info["volume"] - float(m.volume)) / float(m.volume) * 100.0
    assert vol_diff_pct < 0.5

    step_path = tmp_path / "ellipsoid.step"
    write_step(res.shape, str(step_path))
    rb = verify_step_readback(str(step_path), expected_volume=res.info["volume"])
    assert rb["readback_ok"] is True
    assert rb["n_solids"] == 1
    assert rb["wrong_way_wires"] == 0
    assert rb["volume_drift_frac"] < 1e-3
