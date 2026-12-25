"""Stage 3A clean CAD-to-STL bracket fixture lane (pure OCC, zero scan noise).

Four deterministic bracket families, separate from the noisy raw-scan lane:
  light_bracket_clean  rectangular base + arched top saddle + 4 through-holes (chamfered) + fillets
  l_bracket            L-shaped mounting bracket with 2 bolt holes
  gusseted_plate       base plate + vertical wall + triangular stiffening gusset + 2 holes
  clevis_lug           base flange + twin clevis ears + coaxial pin bore
"""
from __future__ import annotations

import math

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from meshsolid.failure_taxonomy import FIXTURE_SCHEMA_VERSION
from meshsolid.occ_util import shape_to_trimesh

FIXTURE_LANE = "clean_cad_stl"


def _box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def _cyl(p, d, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p), gp_Dir(*d)), r, h).Shape()


def _fuse(a, b):
    op = BRepAlgoAPI_Fuse(a, b)
    op.Build()
    return op.Shape()


def _cut(a, b):
    op = BRepAlgoAPI_Cut(a, b)
    op.Build()
    return op.Shape()


def _edges(shape):
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = set()
    while exp.More():
        e = TopoDS.Edge_s(exp.Current())
        key = e.HashCode(1 << 30) if hasattr(e, "HashCode") else id(e)
        if key not in seen:
            seen.add(key)
            yield e
        exp.Next()


def _prism_triangle(pts, vec):
    poly = BRepBuilderAPI_MakePolygon()
    for p in pts:
        poly.Add(gp_Pnt(*p))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*vec)).Shape()


def light_bracket_clean():
    L, W, T = 80.0, 50.0, 8.0
    s = _box(0, 0, 0, L, W, T)
    # arched top saddle: raised block with a transverse cylindrical saddle cut
    sx0, sx1, sy0, sy1, sh = 25.0, 55.0, 10.0, 40.0, 22.0
    s = _fuse(s, _box(sx0, sy0, T - 0.5, sx1 - sx0, sy1 - sy0, sh))
    saddle_r = 12.0
    top = T - 0.5 + sh
    s = _cut(s, _cyl((sx0 - 1.0, (sy0 + sy1) / 2, top + 4.0), (1, 0, 0), saddle_r, (sx1 - sx0) + 2.0))
    holes = [(8.0, 8.0), (L - 8.0, 8.0), (8.0, W - 8.0), (L - 8.0, W - 8.0)]
    hr = 3.3
    for (hx, hy) in holes:
        s = _cut(s, _cyl((hx, hy, -1.0), (0, 0, 1), hr, T + 2.0))
    # chamfer the top rims of the four holes
    try:
        mk = BRepFilletAPI_MakeChamfer(s)
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAbs import GeomAbs_Circle
        for e in _edges(s):
            c = BRepAdaptor_Curve(e)
            if c.GetType() == GeomAbs_Circle and abs(c.Circle().Radius() - hr) < 1e-6:
                z = c.Circle().Location().Z()
                if abs(z - T) < 1e-6:
                    mk.Add(0.6, e)
        cand = mk.Shape()
        if mk.IsDone():
            s = cand
    except Exception:  # noqa: BLE001
        pass
    # fillet the four vertical outer corners of the base
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAbs import GeomAbs_Line
        mk = BRepFilletAPI_MakeFillet(s)
        n = 0
        for e in _edges(s):
            c = BRepAdaptor_Curve(e)
            if c.GetType() != GeomAbs_Line:
                continue
            p0, p1 = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
            if abs(p0.X() - p1.X()) < 1e-9 and abs(p0.Y() - p1.Y()) < 1e-9:
                on_corner = (abs(p0.X()) < 1e-6 or abs(p0.X() - L) < 1e-6) and (abs(p0.Y()) < 1e-6 or abs(p0.Y() - W) < 1e-6)
                if on_corner:
                    mk.Add(4.0, e)
                    n += 1
        if n and mk.IsDone():
            s = mk.Shape()
    except Exception:  # noqa: BLE001
        pass
    truth = {"family": "light_bracket", "L": L, "W": W, "T": T, "hole_d": 2 * hr, "n_holes": 4, "saddle_r": saddle_r}
    return s, truth


def l_bracket():
    L, W, T, Hv = 60.0, 40.0, 6.0, 50.0
    s = _fuse(_box(0, 0, 0, L, W, T), _box(0, 0, 0, T, W, Hv))
    hr = 3.3
    s = _cut(s, _cyl((L * 0.65, W / 2, -1.0), (0, 0, 1), hr, T + 2.0))
    s = _cut(s, _cyl((-1.0, W / 2, Hv * 0.7), (1, 0, 0), hr, T + 2.0))
    return s, {"family": "l_bracket", "L": L, "W": W, "T": T, "H": Hv, "hole_d": 2 * hr, "n_holes": 2}


def gusseted_plate():
    L, W, T, Hv, Tw = 70.0, 45.0, 6.0, 45.0, 6.0
    s = _fuse(_box(0, 0, 0, L, W, T), _box(0, 0, 0, Tw, W, Hv))
    gt = 5.0
    gy = (W - gt) / 2
    gusset = _prism_triangle([(Tw, gy, T), (Tw + 30.0, gy, T), (Tw, gy, T + 30.0)], (0, gt, 0))
    s = _fuse(s, gusset)
    hr = 3.3
    s = _cut(s, _cyl((L * 0.6, W * 0.25, -1.0), (0, 0, 1), hr, T + 2.0))
    s = _cut(s, _cyl((L * 0.6, W * 0.75, -1.0), (0, 0, 1), hr, T + 2.0))
    return s, {"family": "gusseted_plate", "L": L, "W": W, "T": T, "H": Hv, "hole_d": 2 * hr, "n_holes": 2}


def clevis_lug():
    L, W, T = 50.0, 36.0, 8.0
    ear_t, gap, ear_h, ear_r = 6.0, 12.0, 30.0, 12.0
    s = _box(0, 0, 0, L, W, T)
    y1 = (W - gap) / 2 - ear_t
    y2 = (W + gap) / 2
    cx, cz = L / 2, T + ear_h - ear_r
    for y in (y1, y2):
        ear = _fuse(_box(cx - ear_r, y, T - 0.5, 2 * ear_r, ear_t, cz - (T - 0.5)),
                    _cyl((cx, y, cz), (0, 1, 0), ear_r, ear_t))
        s = _fuse(s, ear)
    pin_r = 5.0
    s = _cut(s, _cyl((cx, -1.0, cz), (0, 1, 0), pin_r, W + 2.0))
    hr = 2.75
    s = _cut(s, _cyl((8.0, W / 2, -1.0), (0, 0, 1), hr, T + 2.0))
    s = _cut(s, _cyl((L - 8.0, W / 2, -1.0), (0, 0, 1), hr, T + 2.0))
    return s, {"family": "clevis_lug", "L": L, "W": W, "T": T, "pin_d": 2 * pin_r, "gap": gap}


FIXTURES = {
    "light_bracket_clean": light_bracket_clean,
    "l_bracket": l_bracket,
    "gusseted_plate": gusseted_plate,
    "clevis_lug": clevis_lug,
}


def build_fixture(name):
    shape, truth = FIXTURES[name]()
    truth = dict(truth, fixture_id=name, fixture_lane=FIXTURE_LANE)
    return shape, truth


def export_fixture_stl(name, path, lin=0.01, ang=0.1):
    """Tessellate a clean fixture to a watertight, zero-noise STL."""
    shape, truth = build_fixture(name)
    mesh = shape_to_trimesh(shape, lin, ang)
    mesh.export(str(path))
    return mesh, truth


def fixture_manifest():
    fixtures = []
    for fid, fn in FIXTURES.items():
        _, truth = fn()
        fixtures.append({
            "id": fid,
            "family": truth["family"],
            "lane": "cad_stl_clean",
            "fixture_lane": FIXTURE_LANE,
            "noise_mm": 0.0,
            "units": "mm",
        })
    return {
        "schema_version": FIXTURE_SCHEMA_VERSION,
        "families": ["light_bracket", "l_bracket", "gusseted_plate", "clevis_lug"],
        "lanes": ["cad_stl_clean", "cad_stl_tessellation_stress", "raw_scan"],
        "fixtures": fixtures,
    }
