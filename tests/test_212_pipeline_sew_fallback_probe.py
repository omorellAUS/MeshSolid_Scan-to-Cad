"""2.1.2 W2: report-only sew_with_fallback rescue probe."""
import ast
import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound

from meshsolid import pipeline, sew_fallback
from meshsolid.fit import Primitive
from meshsolid.pipeline import Params
from meshsolid.segment import Region


def _face():
    return getattr(TopoDS, "Face_s", None) or TopoDS.Face


def _open_box():
    """Long box without its x=100 end; that end is under 2% of the surface area."""
    box = BRepPrimAPI_MakeBox(100.0, 1.0, 1.0).Shape()
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    exp = TopExp_Explorer(box, TopAbs_FACE)
    while exp.More():
        f = _face()(exp.Current())
        plane = BRepAdaptor_Surface(f).Plane()
        missing = (abs(plane.Axis().Direction().X()) > 0.9
                   and abs(plane.Location().X() - 100.0) < 1e-9)
        if not missing:
            builder.Add(comp, f)
        exp.Next()
    vertices = np.array([
        [100.0, 0.0, 0.0], [100.0, 1.0, 0.0],
        [100.0, 1.0, 1.0], [100.0, 0.0, 1.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=np.int64)
    mesh = SimpleNamespace(vertices=vertices, faces=faces, area=2.0 * (100.0 + 100.0 + 1.0))
    labels = np.array([-1, -1, 0], dtype=np.int64)
    return SimpleNamespace(debug_shape=comp), mesh, labels


def _rep(**extra):
    rep = {"status": "failed", "end_reason": "builder_failed", "failure": "analytic solid construction failed"}
    rep.update(extra)
    return rep


def _quarantine(rid):
    return {"input_faces": 5, "exported_faces": 0, "quarantined_faces": 5, "silent_drops": 0,
            "quarantined_regions": [{"region": rid, "kind": "plane", "reason": "no_kept_piece"}]}


def _plane(rid, z, area):
    return Region(id=rid, faces=np.array([], dtype=np.int64),
                  primitive=Primitive("plane", {"point": np.array([0.0, 0.0, z]),
                                                "normal": np.array([0.0, 0.0, 1.0])}),
                  area=area)


def test_open_box_with_residual_triangles_would_close():
    b, mesh, labels = _open_box()
    rep = _rep()
    pipeline._probe_sew_fallback(rep, b, mesh, labels, regions=[])
    assert not rep.get("warnings"), rep.get("warnings")
    probe = rep["sew_fallback_probe"]
    assert probe["would_close"] is True
    assert probe["n_primary_faces"] == 5
    assert probe["n_residual_triangles"] == 2
    assert probe["kept_as_triangles_count"] == 2
    assert probe["kept_as_triangles_area_frac"] == pytest.approx(1.0 / 402.0)
    assert probe["free_edges"] == 0
    assert probe["n_shells"] == 1
    assert probe["gate_ok"] is True
    assert probe["gate_reason"] is None
    assert probe["kept_as_triangles_by_zone"]["unclassified"]["count"] == 2
    assert probe["runtime_s"] >= 0.0
    assert "labels<0" in probe["residual_source"]
    json.dumps(probe, allow_nan=False)
    assert rep["status"] == "failed"
    assert rep["end_reason"] == "builder_failed"


def test_quarantined_inward_cylinder_is_a_forbidden_bore():
    b, mesh, _ = _open_box()
    # Two triangles on a unit cylinder around the z axis, wound so normals point inward.
    verts = list(mesh.vertices[:0])
    ring = [[1.0, 0.0], [0.9, np.sqrt(1.0 - 0.9 ** 2)], [0.8, 0.6]]
    verts = [[x, y, 0.0] for x, y in ring] + [[1.0, 0.0, 0.5]]
    faces = np.array([[0, 3, 1], [1, 3, 2], [0, 1, 2]], dtype=np.int64)
    mesh = SimpleNamespace(vertices=np.asarray(verts, dtype=float), faces=faces, area=1000.0)
    labels = np.array([1, -1, 0], dtype=np.int64)
    # Keep only the inward-facing cylinder triangle and one unassigned triangle as residual.
    cyl = Region(id=1, faces=np.array([0]), primitive=Primitive(
        "cylinder", {"point": np.zeros(3), "axis": np.array([0.0, 0.0, 1.0]), "radius": 1.0}),
        area=0.25)
    regions = [_plane(0, 0.0, 10.0), cyl]
    hybrid = _quarantine(1)
    before = copy.deepcopy(hybrid)
    rep = _rep(hybrid_export=hybrid)
    pipeline._probe_sew_fallback(rep, b, mesh, labels, regions=regions)
    assert not rep.get("warnings"), rep.get("warnings")
    probe = rep["sew_fallback_probe"]
    assert probe["n_residual_triangles"] == 2
    assert probe["kept_as_triangles_by_zone"]["bore"]["count"] == 1
    assert probe["gate_ok"] is False
    assert probe["gate_reason"].startswith("fallback_on_primary_datum_or_bore")
    assert "bore" in probe["gate_reason"]
    assert probe["would_close"] is False
    assert rep["hybrid_export"] == before


def test_explicit_bore_region_fails_closed():
    b, mesh, labels = _open_box()
    labels = labels.copy()
    labels[:2] = 1
    bore = Region(id=1, faces=np.array([0, 1]), primitive=None, area=1.0, flags=["bore"])
    rep = _rep(hybrid_export=_quarantine(1))
    pipeline._probe_sew_fallback(rep, b, mesh, labels, regions=[_plane(0, 0, 100), bore])
    probe = rep["sew_fallback_probe"]
    assert probe["kept_as_triangles_by_zone"]["bore"]["count"] == 2
    assert probe["gate_ok"] is False
    assert probe["gate_reason"].startswith("fallback_on_primary_datum_or_bore")
    assert probe["would_close"] is False


@pytest.mark.parametrize("area, forbidden", [(200.0, True), (1.0, False)])
def test_only_largest_plane_is_primary_datum(area, forbidden):
    b, mesh, labels = _open_box()
    labels = labels.copy()
    labels[:2] = 1
    regions = [_plane(0, 0.0, 100.0), _plane(1, 0.0, area)]
    rep = _rep(hybrid_export=_quarantine(1))
    pipeline._probe_sew_fallback(rep, b, mesh, labels, regions=regions)
    probe = rep["sew_fallback_probe"]
    assert probe["n_residual_triangles"] == 2
    if forbidden:
        assert probe["kept_as_triangles_by_zone"]["datum"]["count"] == 2
        assert probe["gate_ok"] is False
        assert probe["would_close"] is False
    else:
        assert "datum" not in probe["kept_as_triangles_by_zone"]
        assert probe["would_close"] is True


def test_sew_exception_warns_without_changing_status(monkeypatch):
    b, mesh, labels = _open_box()

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic sew failure")

    monkeypatch.setattr(sew_fallback, "sew_with_fallback", boom)
    rep = _rep()
    before = copy.deepcopy(rep)
    pipeline._probe_sew_fallback(rep, b, mesh, labels, regions=[])
    assert len(rep["warnings"]) == 1
    assert rep["warnings"][0].startswith("sew fallback probe skipped (")
    assert "synthetic sew failure" in rep["warnings"][0]
    assert "sew_fallback_probe" not in rep
    rep.pop("warnings")
    assert rep == before


def test_probe_writes_no_files_and_keeps_default(tmp_path, monkeypatch):
    b, mesh, labels = _open_box()
    monkeypatch.chdir(tmp_path)

    def forbidden_write(*args, **kwargs):
        raise AssertionError("probe attempted to write STEP")

    monkeypatch.setattr(pipeline, "write_step", forbidden_write)
    rep = _rep()
    pipeline._probe_sew_fallback(rep, b, mesh, labels, regions=[])
    assert not rep.get("warnings"), rep.get("warnings")
    assert rep["sew_fallback_probe"]["would_close"] is True
    assert list(tmp_path.iterdir()) == []
    assert Params().crease_denoise == "off"


def test_probe_is_called_once_in_builder_failed_branch():
    tree = ast.parse(Path(inspect.getfile(pipeline)).read_text())
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "_probe_sew_fallback"]
    assert len(calls) == 1
    call = calls[0]
    assert ast.unparse(call) == "_probe_sew_fallback(rep, b, mesh, labels, regions=regions)"

    parents = {}
    for parent in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(parent, field, None)
            if isinstance(block, list):
                for stmt in block:
                    parents[stmt] = (parent, field)

    stmt = next(n for n in parents if isinstance(n, ast.Expr) and n.value is call)
    parent, field = parents[stmt]
    assert isinstance(parent, ast.If) and field == "body"
    assert ast.unparse(parent.test) == "dbg_shape is not None"
    i = parent.body.index(stmt)
    assert isinstance(parent.body[i - 1], ast.Try)
    assert "rep['hybrid_export'] = hybrid_export" in ast.unparse(parent.body[i - 1])

    branch, branch_field = parents[parent]
    assert isinstance(branch, ast.If)
    assert branch_field == "orelse"
    assert ast.unparse(branch.test) == "approx"
    assert "rep['end_reason'] = 'builder_failed'" in [ast.unparse(s) for s in branch.orelse]
