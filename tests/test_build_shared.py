"""Focused unit tests for meshsolid.build_shared and its pipeline wiring."""
from __future__ import annotations

import tempfile
import numpy as np
import trimesh

from meshsolid.build_shared import build_shared
from meshsolid.segment import SegParams, segment
from meshsolid.solid_check import assess_shape


def _tessellate_occ_shape(shape, linear_deflection=0.1, angular_deflection=0.2):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer

    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)
    with tempfile.NamedTemporaryFile(suffix=".stl") as f:
        w = StlAPI_Writer()
        w.Write(shape, f.name)
        m = trimesh.load(f.name, force="mesh")
    m.merge_vertices()
    m.fix_normals()
    return m


def _make_cylinder_on_plate_mesh():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    plate = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 30.0, 20.0, 6.0).Shape()
    boss = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15.0, 10.0, 6.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 10.0).Shape()
    fused = BRepAlgoAPI_Fuse(plate, boss).Shape()
    return _tessellate_occ_shape(fused, linear_deflection=0.1, angular_deflection=0.2)


def _make_cone_on_box_mesh():
    """Non-prismatic solid: rectangular block with a frustum cone boss on top."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    plate = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 30.0, 20.0, 6.0).Shape()
    cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(15.0, 10.0, 6.0), gp_Dir(0.0, 0.0, 1.0)), 6.0, 3.0, 10.0).Shape()
    fused = BRepAlgoAPI_Fuse(plate, cone).Shape()
    return _tessellate_occ_shape(fused, linear_deflection=0.1, angular_deflection=0.2)


def _make_two_axis_boss_mesh():
    """Non-prismatic, non-lofted solid: block with both Z-axis and X-axis cylinder bosses."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    plate = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 30.0, 20.0, 12.0).Shape()
    boss_z = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15.0, 10.0, 12.0), gp_Dir(0.0, 0.0, 1.0)), 4.5, 8.0).Shape()
    boss_x = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30.0, 10.0, 6.0), gp_Dir(1.0, 0.0, 0.0)), 3.5, 8.0).Shape()
    fused = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(plate, boss_z).Shape(), boss_x).Shape()
    return _tessellate_occ_shape(fused, linear_deflection=0.1, angular_deflection=0.2)


def test_build_shared_cylinder_on_plate():
    mesh = _make_cylinder_on_plate_mesh()
    assert mesh.is_watertight
    tol = 0.05
    regions, labels = segment(mesh, SegParams(tol=tol))[:2]
    res = build_shared(mesh, labels, regions, tol)
    assert res.ok, f"build_shared failed: {res.reason}"
    assert res.method == "shared_edge"
    assert res.free_edges == 0
    assert res.n_solids == 1
    assert res.brepcheck_valid
    info = assess_shape(res.shape)
    assert info["valid_solid"]
    assert max(res.max_edge_tol, res.max_vertex_tol) <= max(2.0 * tol, 0.01)
    drift_pct = abs(res.volume - mesh.volume) / mesh.volume * 100.0
    assert drift_pct < 1.0, f"volume drift {drift_pct:.3f}% too high"


def test_build_shared_cone_on_box():
    mesh = _make_cone_on_box_mesh()
    assert mesh.is_watertight
    tol = 0.05
    regions, labels = segment(mesh, SegParams(tol=tol))[:2]
    res = build_shared(mesh, labels, regions, tol)
    assert res.ok, f"build_shared failed on cone-on-box: {res.reason}"
    assert res.free_edges == 0
    assert res.n_solids == 1
    assert res.brepcheck_valid
    assert assess_shape(res.shape)["valid_solid"]
    assert max(res.max_edge_tol, res.max_vertex_tol) <= max(2.0 * tol, 0.01)
    drift_pct = abs(res.volume - mesh.volume) / mesh.volume * 100.0
    assert drift_pct < 1.0, f"volume drift {drift_pct:.3f}% too high"


def test_pipeline_wires_shared_edge_after_local_trim_failure(tmp_path, monkeypatch):
    from meshsolid import pipeline as PL
    from meshsolid.build_local import LocalBuildResult

    mesh = _make_two_axis_boss_mesh()
    stl_path = tmp_path / "two_axis.stl"
    step_path = tmp_path / "two_axis.step"
    rep_path = tmp_path / "two_axis.json"
    mesh.export(str(stl_path))

    # Force build_local to fail so pipeline must fall back to build_shared before revolve
    def _fail_local(*args, **kwargs):
        return LocalBuildResult(ok=False, method="local_trim", reason="forced failure for test", free_edges=12)

    monkeypatch.setattr(PL, "build_local", _fail_local)
    params = PL.Params(builder="auto")
    out = PL.run(str(stl_path), str(step_path), params=params, report_path=str(rep_path))
    rep = out[1] if isinstance(out, tuple) and isinstance(out[1], dict) else (out[0] if isinstance(out, tuple) else out)
    assert rep["status"] == "ok", f"pipeline failed: {rep.get('end_reason')} / {rep.get('stages', {}).get('build')}"
    build_stage = rep["stages"]["build"]
    assert build_stage["method"] == "shared_edge"
    methods = [a.get("method") for a in build_stage["attempts"]]
    assert "local_trim" in methods
    assert "shared_edge" in methods
    assert methods.index("local_trim") < methods.index("shared_edge")
    assert "revolve_profile" not in methods
    assert step_path.exists() and step_path.stat().st_size > 0
