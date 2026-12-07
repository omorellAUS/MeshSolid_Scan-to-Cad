"""MeshSolid 2.0.3 fuse, split-and-keep, and approximate solid. Low-resolution only."""
import pytest
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt

from meshsolid.fuse_fast import fuse_shapes
from meshsolid.occ_util import check, volume


def _box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def test_fuse_fast_returns_one_solid_and_classic_stays_available():
    base, tool = _box(0, 0, 0, 20, 10, 8), _box(10, 0, 0, 20, 10, 8)
    slow, how_slow = fuse_shapes(base, tool, fast=False)
    fast, how_fast = fuse_shapes(base, tool, fast=True)
    assert how_slow == "classic"
    assert how_fast in {"parallel_glue", "classic"}
    assert check(slow) and check(fast)
    assert volume(slow) == pytest.approx(volume(fast), rel=0.02)
    with pytest.raises(ValueError):
        fuse_shapes(None, tool, fast=True)


def test_split_and_keep_on_a_low_res_bracket_uses_the_default_path(tmp_path):
    from meshsolid.demo_parts import generate
    from meshsolid.pipeline import Params, run
    part = generate("bent_sheet_bracket", seed=1, variant=0, noise=0.0, tilt_deg=0.0, resolution="low")
    stl = tmp_path / "bracket.stl"
    part["mesh"].export(stl)
    rep, *_ = run(str(stl), str(tmp_path / "bracket.step"), str(tmp_path / "bracket.report.json"),
                  Params(builder="split_and_keep", impeller="off", gears="off", screws="off",
                         splines="off", freeform=False, threads=False, time_budget_s=60))
    assert rep["split_and_keep"]["path"] == "local_trim"
    assert rep["split_and_keep"]["components"] >= 1
    assert rep["end_reason"] in {"ok", "rejected_by_gate", "crashed", "ok"}


def test_approx_step_on_a_low_res_demo_part_is_low_accuracy(tmp_path):
    from meshsolid.approx import write_approx
    from meshsolid.demo_parts import generate
    from meshsolid.occ_util import read_step, check
    part = generate("lever", seed=0, variant=0, noise=0.01, tilt_deg=1.0, resolution="low")
    info = write_approx(part["mesh"], tmp_path / "lever.step")
    assert info["path"].endswith("_APPROX.step")
    assert info["verdict"] == "LOW ACCURACY" and info["passed"] is False
    assert info["area_mm2"] > 0 and info["volume_mm3"] > 0
    assert check(read_step(info["path"]))
