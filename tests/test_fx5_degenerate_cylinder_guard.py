"""Fixture 5 (05_chamfer_datum): a planar datum plus two small bevel strips below sharp_deg
must not be accepted as one cylinder, and uniform coarse cylinder arcs must stay cylinders."""
import numpy as np
import trimesh

from meshsolid.segment import segment


def _strip_patch(profile_xz, y0=2.5, y1=47.5):
    """Open patch: polyline in the XZ plane extruded along Y, two triangles per segment."""
    p = np.asarray(profile_xz, float)
    n = len(p)
    verts = np.vstack([np.c_[p[:, 0], np.full(n, y0), p[:, 1]],
                       np.c_[p[:, 0], np.full(n, y1), p[:, 1]]])
    faces = []
    for i in range(n - 1):
        a, b, c, d = i, i + 1, n + i + 1, n + i
        faces += [[a, b, c], [a, c, d]]
    return trimesh.Trimesh(verts, np.asarray(faces), process=True)


def _arc_patch(radius, steps_deg):
    ang = np.radians(np.concatenate([[0.0], np.cumsum(steps_deg)]))
    return _strip_patch(np.c_[radius * np.cos(ang), radius * np.sin(ang)], 0.0, 20.0)


def _kinds(mesh):
    regions, labels, info = segment(mesh)
    return regions, labels, info


def test_datum_with_bevel_strips_is_split_into_planes():
    # 05_chamfer_datum regions[4]: X=80 datum (Z 4..22) with 18 deg bevels down to Z=0 and up to Z=26
    mesh = _strip_patch([(78.7, 0.0), (80.0, 4.0), (80.0, 22.0), (78.7, 26.0)])
    regions, labels, info = _kinds(mesh)
    assert info["degenerate_cylinders_split"] == 1
    assert len(regions) == 3
    assert all(r.primitive is not None and r.primitive.kind == "plane" for r in regions)
    assert sorted(len(r.faces) for r in regions) == [2, 2, 2]
    assert int((labels < 0).sum()) == 0
    datum = [r for r in regions if abs(float(r.primitive.params["normal"][0])) > 0.999]
    assert len(datum) == 1
    n = np.asarray(datum[0].primitive.params["normal"], float)
    pt = np.asarray(datum[0].primitive.params["point"], float)
    assert abs(abs(float(n @ pt)) - 80.0) < 1e-6


def test_uniform_coarse_cylinder_arc_stays_cylinder():
    # three equal 22.5 deg facets: exact vertex fit, normal_err_deg ~8.4, but equal strips
    mesh = _arc_patch(10.0, [22.5, 22.5, 22.5])
    regions, labels, info = _kinds(mesh)
    assert info["degenerate_cylinders_split"] == 0
    assert [r.primitive.kind for r in regions] == ["cylinder"]


def test_coarse_full_cylinder_stays_cylinder():
    mesh = trimesh.creation.cylinder(radius=10.0, height=20.0, sections=13)
    regions, labels, info = _kinds(mesh)
    assert info["degenerate_cylinders_split"] == 0
    assert "cylinder" in [r.primitive.kind for r in regions if r.primitive is not None]
