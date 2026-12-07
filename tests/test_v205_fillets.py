"""MeshSolid 2.0.5 fillet detection and ladder. Low-resolution synthetic parts only."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt

from meshsolid.fillet_ladder import detect_fillet_chains, fillet_ladder, fillet_summary
from meshsolid.occ_util import check, shape_to_trimesh


def _box(a, b):
    return BRepPrimAPI_MakeBox(gp_Pnt(*a), gp_Pnt(*b)).Shape()


def _fillet_near(shape, corners, radius, z_band):
    maker = BRepFilletAPI_MakeFillet(shape)
    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    added = 0
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        curve = BRepAdaptor_Curve(edge)
        point = curve.Value(0.5 * (curve.FirstParameter() + curve.LastParameter()))
        xy = np.array([point.X(), point.Y()])
        if np.linalg.norm(xy - corners, axis=1).min() < 0.6 and z_band[0] < point.Z() < z_band[1]:
            maker.Add(float(radius), edge)
            added += 1
    if added == 0:
        raise RuntimeError("no edge matched the fillet loci")
    maker.Build()
    if not maker.IsDone():
        raise RuntimeError("fillet did not build")
    return maker.Shape()


def _pocket(radius):
    shell = BRepAlgoAPI_Cut(_box((0, 0, 0), (40, 30, 18)), _box((4, 4, 4), (36, 26, 19))).Shape()
    corners = np.array([[4.0, 4.0], [36.0, 4.0], [4.0, 26.0], [36.0, 26.0]])
    shape = _fillet_near(shell, corners, radius, (5.0, 16.0)) if radius else shell
    return shape, shape_to_trimesh(shape, lin=1.2, ang=0.55)


def test_internal_fillet_radius_is_within_10_percent():
    _shape, mesh = _pocket(2.0)
    chains = detect_fillet_chains(mesh)
    fitted = [chain["fitted_radius_mm"] for chain in chains if chain["fitted_radius_mm"]]
    assert len(fitted) >= 4
    assert all(abs(radius - 2.0) / 2.0 <= 0.10 for radius in fitted)


def test_a_sharp_pocket_does_not_invent_a_fillet():
    _shape, mesh = _pocket(0.0)
    chains = [chain for chain in detect_fillet_chains(mesh) if chain.get("fitted_radius_mm")]
    assert chains == []


def test_ladder_keeps_one_valid_solid_and_reports_every_chain():
    sharp, _mesh = _pocket(0.0)
    _filleted, mesh = _pocket(2.0)
    chains = detect_fillet_chains(mesh)
    built, report = fillet_ladder(sharp, chains, timeout_s=12)
    assert check(built)
    assert report["totals"]["chains"] == len(chains) >= 4
    assert report["totals"]["applied"] + report["totals"]["reduced"] >= 1
    assert all(row["status"] in {"applied", "reduced", "skipped", "timed out"} for row in report["chains"])
    assert fillet_summary(report)


def test_an_impossible_radius_steps_down():
    sharp, _mesh = _pocket(0.0)
    _filleted, mesh = _pocket(2.0)
    chains = detect_fillet_chains(mesh)[:1]
    chains[0]["fitted_radius_mm"] = 25.0
    built, report = fillet_ladder(sharp, chains, timeout_s=8)
    assert check(built)
    assert report["chains"][0]["status"] == "reduced"
    assert report["chains"][0]["applied_radius_mm"] < 25.0


def test_a_leading_edge_tip_is_not_filleted():
    sharp, _mesh = _pocket(0.0)
    _filleted, mesh = _pocket(2.0)
    chains = detect_fillet_chains(mesh)[:1]
    built, report = fillet_ladder(sharp, chains, le_tip=lambda _mid: True)
    assert check(built)
    assert report["chains"][0]["status"] == "skipped"
    assert report["chains"][0]["reason"] == "leading-edge tip kept sharp"


def test_addin_shows_the_fillet_summary():
    path = Path(__file__).resolve().parents[1] / "fusion_addin/MeshSolid/mslib/outcome.py"
    spec = importlib.util.spec_from_file_location("outcome_fillet", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    line = module.fillet_line({"fillets": {"totals": {"chains": 2, "applied": 1, "reduced": 1,
                                                     "skipped": 0, "timed_out": 0}}})
    assert line == "fillets 1 applied, 1 reduced, 0 skipped, 0 timed out"
    assert module.fillet_line({}) is None


def test_a_balance_cut_is_not_filleted():
    sharp, _mesh = _pocket(0.0)
    _filleted, mesh = _pocket(2.0)
    chains = detect_fillet_chains(mesh)[:1]
    built, report = fillet_ladder(sharp, chains, skip_points=[chains[0]["axis_point"]])
    assert check(built)
    assert report["chains"][0]["status"] == "skipped"
    assert report["chains"][0]["reason"] == "balance cut"


def test_fillets_off_does_not_change_the_solid():
    from meshsolid.fillet_ladder import apply_ladder
    from meshsolid.pipeline import Params
    sharp, mesh = _pocket(0.0)
    same, report = apply_ladder(sharp, mesh, "off")
    assert same is sharp and report is None
    assert Params().fillets == "off"


@pytest.mark.parametrize("family,radius", (("thin_walled_housing", 2.0), ("bent_sheet_bracket", 1.5)))
def test_demo_family_fillet_radius_is_within_10_percent(family, radius):
    from meshsolid.demo_parts import generate
    part = generate(family, seed=0, variant=0, noise=0.0, tilt_deg=0.0, resolution="low", fillet_mm=radius)
    assert part["fillet_radius_mm"] == radius
    chains = [chain for chain in detect_fillet_chains(part["mesh"]) if chain.get("fitted_radius_mm")]
    assert chains
    assert min(abs(chain["fitted_radius_mm"] - radius) / radius for chain in chains) <= 0.10


def _vane_shapes():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from meshsolid.fillet_ladder import fillet_concave_edges
    plate = _box((0, 0, 0), (30, 16, 4))
    fin = _box((8, 6, 4), (10.4, 14, 20))
    sharp = BRepAlgoAPI_Fuse(plate, fin).Shape()
    filleted = fillet_concave_edges(sharp, 1.5, limit=2)
    return sharp, filleted, shape_to_trimesh(filleted, lin=1.2, ang=0.55)


def test_vane_root_is_filleted_and_the_tip_stays_sharp():
    sharp, _filleted, mesh = _vane_shapes()
    chains = [chain for chain in detect_fillet_chains(mesh) if chain.get("fitted_radius_mm")]
    assert chains
    assert min(abs(chain["fitted_radius_mm"] - 1.5) / 1.5 for chain in chains) <= 0.10
    assert all(chain["axis_point"][2] < 8.0 for chain in chains)
    built, report = fillet_ladder(sharp, chains, timeout_s=8)
    assert check(built)
    assert report["totals"]["chains"] == len(chains)
    assert all(row["status"] in {"applied", "reduced", "skipped", "timed out"} for row in report["chains"])
    assert all(row["status"] != "skipped" or row["reason"] for row in report["chains"])


def test_lever_and_casting_say_why_a_fillet_is_refused():
    from meshsolid.demo_parts import generate
    with pytest.raises(RuntimeError, match="cylinder"):
        generate("lever", fillet_mm=2.0, noise=0.0, tilt_deg=0.0, resolution="low")
    with pytest.raises(RuntimeError, match="casting"):
        generate("casting_with_drafts", fillet_mm=2.0, noise=0.0, tilt_deg=0.0, resolution="low")


def test_detection_rejects_an_empty_mesh():
    with pytest.raises(ValueError, match="vertices"):
        detect_fillet_chains(None)
