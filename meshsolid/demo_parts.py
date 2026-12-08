"""Synthetic noisy, tilted scans for eight part families (MeshSolid 2.0.2).

    python -m meshsolid.demo_parts --out DIR [--variants N] [--seed S]
    python scripts/score_demo_parts.py --out DIR

Variant 0 is the canonical size. Later variants use a seeded scale. The default
resolution is coarse so a box run stays short. Generated files belong in a
temp directory, not in the repository.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import trimesh

FAMILIES = (
    "thin_walled_housing",
    "domed_cover",
    "lever",
    "pulley_v_groove",
    "spur_gear",
    "bent_sheet_bracket",
    "casting_with_drafts",
    "hex_bolt",
)
RESOLUTION = {"low": (1.2, 0.55), "medium": (0.55, 0.35), "high": (0.2, 0.2)}

# What the generator actually built. Feature recall compares a plan against this list.
EXPECTED_FEATURES = {
    "thin_walled_housing": (("step", 1), ("pocket", 1), ("boss", 2)),
    "lever": (("step", 1), ("boss", 2), ("hole", 1)),
    "bent_sheet_bracket": (("step", 1), ("cross_hole", 1)),
    "casting_with_drafts": (("draft", 2),),
}
PRISMATIC_FAMILIES = tuple(EXPECTED_FEATURES)


def _scale(seed, variant):
    if int(variant) == 0:
        return 1.0
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(variant) & 0xFFFFFFFF, 0xD3A01])
    return float(rng.uniform(0.92, 1.08))


def _box(x0, y0, z0, x1, y1, z1):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def _cyl(x, y, z, r, h):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()


def _fuse(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    return BRepAlgoAPI_Fuse(a, b).Shape()


def _cut(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    return BRepAlgoAPI_Cut(a, b).Shape()


def _prism(pts, z0, z1):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    mk = BRepBuilderAPI_MakePolygon()
    for x, y in pts:
        mk.Add(gp_Pnt(float(x), float(y), float(z0)))
    mk.Close()
    if not mk.IsDone():
        raise RuntimeError("demo part polygon did not close")
    face = BRepBuilderAPI_MakeFace(mk.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, float(z1) - float(z0))).Shape()


def _revolve(profile):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    mk = BRepBuilderAPI_MakePolygon()
    for r, z in profile:
        mk.Add(gp_Pnt(float(r), 0.0, float(z)))
    mk.Close()
    face = BRepBuilderAPI_MakeFace(mk.Wire()).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def _housing(s):
    L, W, H, t = 46.0 * s, 34.0 * s, 18.0 * s, 3.5 * s
    body = _cut(_box(0, 0, 0, L, W, H), _box(t, t, t, L - t, W - t, H + 1))
    return _fuse(_fuse(body, _cyl(12 * s, 11 * s, t * 0.2, 3.2 * s, 7 * s)),
                 _cyl(L - 12 * s, W - 11 * s, t * 0.2, 2.6 * s, 5.5 * s))


def _dome(s):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt
    R, h = 16.0 * s, 5.0 * s
    rim = _cyl(0, 0, 0, R, h)
    dome = _cut(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, h), R).Shape(),
                _box(-R - 1, -R - 1, -R, R + 1, R + 1, h))
    return _fuse(rim, dome)


def _lever(s):
    arm = _box(0, 0, 0, 40 * s, 8 * s, 4 * s)
    hub = _cyl(6 * s, 4 * s, -s, 6 * s, 6 * s)
    pad = _cyl(36 * s, 4 * s, 0, 5 * s, 4 * s)
    return _cut(_fuse(_fuse(arm, hub), pad), _cyl(6 * s, 4 * s, -2 * s, 2.2 * s, 9 * s))


def _pulley(s):
    R, bore, H, g = 18 * s, 6 * s, 12 * s, 2.4 * s
    mid = H / 2
    return _revolve([(bore, 0), (R, 0), (R, mid - g), (R - g, mid), (R, mid + g), (R, H), (bore, H)])


def _gear(s):
    n, r_root, r_tip, thick, bore = 12, 11 * s, 15 * s, 6 * s, 4 * s
    half = np.pi / n
    pts = []
    for i in range(n):
        a = 2 * np.pi * i / n
        pts.append((r_root * np.cos(a), r_root * np.sin(a)))
        pts.append((r_tip * np.cos(a + 0.35 * half), r_tip * np.sin(a + 0.35 * half)))
        pts.append((r_tip * np.cos(a + 1.15 * half), r_tip * np.sin(a + 1.15 * half)))
    return _cut(_prism(pts, 0, thick), _cyl(0, 0, -1, bore, thick + 2))


def _bracket(s):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    t, L, W, H = 2.4 * s, 32 * s, 16 * s, 22 * s
    body = _fuse(_box(0, 0, 0, L, W, t), _box(0, 0, 0, t, W, H))
    hole = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(-1, W / 2, H * 0.62), gp_Dir(1, 0, 0)), 2 * s, t + 3).Shape()
    return _cut(body, hole)


def _casting(s):
    H = 18 * s
    return _revolve([(6 * s, 0), (8 * s, 0), (14 * s, H), (4 * s, H)])


def _turned_shaft(s):
    """Shouldered shaft with a keyway and a radial cross hole. Not in the default eight families."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    shaft = _fuse(_cyl(0, 0, 0, 10 * s, 30 * s), _cyl(0, 0, 30 * s, 7 * s, 15 * s))
    keyway = BRepPrimAPI_MakeBox(gp_Pnt(-2 * s, 8 * s, 6 * s), gp_Pnt(2 * s, 14 * s, 18 * s)).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -16 * s, 22 * s), gp_Dir(0, 1, 0)), 2 * s, 32 * s).Shape()
    return BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(shaft, keyway).Shape(), hole).Shape()


def _pinion_blank(s):
    """Hub and disc, the turned blank of a pinion. Teeth are not part of the revolve."""
    return _fuse(_cyl(0, 0, 0, 6 * s, 12 * s), _cyl(0, 0, 12 * s, 15 * s, 8 * s))


def _bolt(s):
    R = 10 * s / np.sqrt(3)
    pts = [(R * np.cos(np.pi / 6 + i * np.pi / 3), R * np.sin(np.pi / 6 + i * np.pi / 3)) for i in range(6)]
    return _fuse(_prism(pts, 0, 4.2 * s), _cyl(0, 0, 4.2 * s, 2.8 * s, 16 * s))


_BUILDERS = {
    "thin_walled_housing": _housing, "domed_cover": _dome, "lever": _lever,
    "pulley_v_groove": _pulley, "spur_gear": _gear, "bent_sheet_bracket": _bracket,
    "casting_with_drafts": _casting, "hex_bolt": _bolt,
    "turned_shaft": _turned_shaft, "pinion_blank": _pinion_blank,
}


def _fillet_loci(family, scale):
    """Points on the concave edges that receive the known-radius fillet."""
    s = float(scale)
    if family == "thin_walled_housing":
        length, width, height, wall = 46.0 * s, 34.0 * s, 18.0 * s, 3.5 * s
        z = 0.5 * (wall + height)
        return [(wall, wall, z), (length - wall, wall, z), (wall, width - wall, z),
                (length - wall, width - wall, z)]
    if family == "bent_sheet_bracket":
        wall, width = 2.4 * s, 16.0 * s
        return [(wall, 0.5 * width, wall)]
    if family == "lever":
        raise ValueError("the lever hub is a cylinder, so a constant-radius plane fillet is not recovered from it")
    if family == "casting_with_drafts":
        raise ValueError("the casting's concave edge does not accept a constant-radius fillet")
    raise ValueError(f"{family} has no known-radius fillet; use housing or the bent bracket")


def generate(family, seed=0, variant=0, noise=0.02, tilt_deg=3.0, resolution="low", fillet_mm=0.0):
    if family not in _BUILDERS:
        raise KeyError(f"unknown demo family {family!r}; expected one of {', '.join(FAMILIES)}")
    if resolution not in RESOLUTION:
        raise KeyError(f"unknown resolution {resolution!r}; expected one of {', '.join(RESOLUTION)}")
    try:
        scale = _scale(seed, variant)
        shape = _BUILDERS[family](scale)
        if float(fillet_mm) > 0:
            from .fillet_ladder import fillet_edges_near
            shape = fillet_edges_near(shape, _fillet_loci(family, scale), float(fillet_mm))
        from .occ_util import shape_to_trimesh
        lin, ang = RESOLUTION[resolution]
        mesh = shape_to_trimesh(shape, lin=lin, ang=ang)
    except Exception as exc:
        raise RuntimeError(f"could not build demo part {family!r}: {type(exc).__name__}: {exc}") from exc
    if mesh is None or len(mesh.faces) == 0:
        raise RuntimeError(f"demo part {family!r} tessellated to an empty mesh")
    rng = np.random.default_rng(int(seed) + 1009 * (int(variant) + 1) + (sum(ord(c) for c in family) % 997))
    if noise and float(noise) > 0:
        normals = np.asarray(mesh.vertex_normals, float)
        mesh.vertices = np.asarray(mesh.vertices, float) + normals * rng.normal(0, float(noise), (len(mesh.vertices), 1))
    if tilt_deg:
        axis = np.array([0.15, 0.95, 0.05])
        axis = axis / np.linalg.norm(axis)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(float(tilt_deg)), axis))
    record = {"id": f"{family}_v{int(variant)}_s{int(seed)}", "family": family, "variant": int(variant),
              "seed": int(seed), "noise_mm": float(noise), "tilt_deg": float(tilt_deg),
              "resolution": resolution, "scale": scale, "vertices": int(len(mesh.vertices)),
              "faces": int(len(mesh.faces)), "mesh": mesh}
    if float(fillet_mm) > 0:
        record["fillet_radius_mm"] = float(fillet_mm)
    return record


def iter_parts(variants=1, seed=0, noise=0.02, tilt_deg=3.0, resolution="low", families=None):
    chosen = tuple(families) if families else FAMILIES
    unknown = [name for name in chosen if name not in _BUILDERS]
    if unknown:
        raise KeyError(f"unknown demo family {unknown[0]!r}; expected one of {', '.join(FAMILIES)}")
    for variant in range(int(variants)):
        for name in chosen:
            yield generate(name, seed=seed, variant=variant, noise=noise, tilt_deg=tilt_deg, resolution=resolution)


def fast_params():
    from .pipeline import Params
    return Params(impeller="off", gears="off", screws="off", splines="off", freeform=False,
                  threads=False, balance_cuts="off", time_budget_s=90.0, accuracy="machined")


def _failing_stage(rep):
    end = (rep or {}).get("end_reason")
    if end in (None, "ok"):
        return None
    if end == "rejected_by_gate":
        return "acceptance"
    return (rep or {}).get("last_stage")


def summarize_report(part, rep):
    dev = (rep or {}).get("deviation") or {}
    metrics = ((rep or {}).get("verdict") or {}).get("metrics") or {}
    m2s = dev.get("mesh_vertices_to_solid") or {}
    m2s_x = dev.get("mesh_vertices_to_solid_excl") or {}
    build = ((rep or {}).get("stages") or {}).get("build") or {}
    return {"id": part["id"], "family": part["family"], "variant": part["variant"], "seed": part["seed"],
            "status": (rep or {}).get("status"), "end_reason": (rep or {}).get("end_reason"),
            "failing_stage": _failing_stage(rep), "valid_solid": build.get("valid_solid"),
            "rms_uncapped": metrics.get("rms_uncapped", m2s.get("rms")),
            "rms_capped": metrics.get("rms_capped", m2s_x.get("rms", m2s.get("rms"))),
            "unsupported_solid_pct": (rep or {}).get("unsupported_solid_pct", (rep or {}).get("missing_material_pct")),
            "missing_material_pct": (rep or {}).get("missing_material_pct", (rep or {}).get("unsupported_solid_pct")),
            "faces": part.get("faces"), "resolution": part.get("resolution"),
            "feature_recall": _feature_recall(part, rep)}


def _feature_recall(part, rep):
    expected = EXPECTED_FEATURES.get(part.get("family"))
    plan = (rep or {}).get("build_plan") or {}
    if not expected or not plan.get("prismatic"):
        return None
    from .prismatic import feature_recall
    return round(feature_recall(plan.get("features") or [], expected), 3)


def format_table(rows):
    cols = ("family", "variant", "status", "end_reason", "failing_stage", "valid_solid",
            "rms_uncapped", "rms_capped", "missing_material_pct", "feature_recall")
    show = [["" if row.get(c) is None else str(row.get(c)) for c in cols] for row in rows]
    widths = [len(c) for c in cols]
    for cells in show:
        for i, text in enumerate(cells):
            widths[i] = max(widths[i], len(text))
    lines = ["  ".join(c.ljust(widths[i]) for i, c in enumerate(cols)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(text.ljust(widths[i]) for i, text in enumerate(cells)) for cells in show]
    return "\n".join(lines)


def score_parts(parts, out_dir, params=None):
    from .pipeline import run
    out = Path(out_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"cannot write scorer output to {out}: {exc}") from exc
    params = fast_params() if params is None else params
    rows = []
    for part in parts:
        stl = out / f"{part['id']}.stl"
        try:
            part["mesh"].export(stl)
            rep, *_ = run(str(stl), str(out / f"{part['id']}.step"), str(out / f"{part['id']}.report.json"), params)
        except Exception as exc:  # noqa: BLE001
            rep = {"status": "crashed", "end_reason": "crashed", "last_stage": "run",
                   "failure": f"{type(exc).__name__}: {exc}", "missing_material_pct": None}
        rows.append(summarize_report(part, rep))
    (out / "score.json").write_text(json.dumps({"tool": "meshsolid.demo_parts", "n": len(rows), "parts": rows}, indent=2))
    with (out / "score.csv").open("w", newline="") as handle:
        fields = list(rows[0].keys()) if rows else ["id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    text = format_table(rows)
    (out / "score.txt").write_text(text + "\n")
    print(text)
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m meshsolid.demo_parts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--tilt", type=float, default=3.0)
    ap.add_argument("--resolution", default="low", choices=tuple(RESOLUTION))
    ap.add_argument("--families", default=None)
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args(argv)
    families = None if not args.families else tuple(x.strip() for x in args.families.split(",") if x.strip())
    try:
        parts = list(iter_parts(variants=args.variants, seed=args.seed, noise=args.noise, tilt_deg=args.tilt,
                                resolution=args.resolution, families=families))
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for part in parts:
        part["mesh"].export(out / f"{part['id']}.stl")
        manifest.append({k: part[k] for k in ("id", "family", "variant", "seed", "noise_mm", "tilt_deg",
                                               "resolution", "scale", "vertices", "faces")})
        print(f"{part['id']}  faces={part['faces']}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.score:
        score_parts(parts, out)
    return manifest


if __name__ == "__main__":
    main()
