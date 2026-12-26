"""Stage 2 (2.1.0) PR 1: hybrid_export quarantine accounting.

Partitions an OCC shape (compound, solid, shell, or face collection) into:
  - exported_solids: valid closed TopAbs_SOLID bodies (BRepCheck valid, volume > 0, 0 free edges)
  - quarantined_shells: unstitched open shells, invalid solids/shells, loose unstitched faces,
    plus explicit region-level quarantine records (R3-style guarded bspline saddles, R17/R18
    near-threshold non-sliver fillet drops, etc.)

Enforces the zero-silent-drop accounting invariant:
  input_faces == exported_faces + quarantined_faces  (silent_drops == 0)

When out_stem is provided, writes <out_stem>.hybrid_solids.step and/or
<out_stem>.quarantined_shells.step without ever overwriting the primary <out_stem>.step path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.ShapeFix import ShapeFix_Shell, ShapeFix_Solid
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound

from . import occ_util as U

MIN_SOLID_VOLUME_MM3 = 1e-3


def _count_unique_faces(shape) -> int:
    if shape is None:
        return 0
    seen = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        f = exp.Current()
        if not any(f.IsSame(s) for s in seen):
            seen.append(f)
        exp.Next()
    return len(seen)


def _count_free_edges(shape) -> int:
    """Count non-degenerated boundary edges attached to fewer than 2 faces in shape."""
    if shape is None:
        return 0
    try:
        from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _Map
        emap = _Map()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
        free = 0
        for i in range(1, emap.Extent() + 1):
            edge = TopoDS.Edge(emap.FindKey(i))
            if BRep_Tool.Degenerated_s(edge):
                continue
            if emap.FindFromIndex(i).Extent() < 2:
                free += 1
        return int(free)
    except Exception:  # noqa: BLE001
        # Pure TopExp_Explorer fallback if OCP.collections map is unavailable
        edges = []
        counts = []
        exp_f = TopExp_Explorer(shape, TopAbs_FACE)
        while exp_f.More():
            f = exp_f.Current()
            exp_e = TopExp_Explorer(f, TopAbs_EDGE)
            face_edges = []
            while exp_e.More():
                e = TopoDS.Edge(exp_e.Current())
                if not BRep_Tool.Degenerated_s(e) and not any(e.IsSame(fe) for fe in face_edges):
                    face_edges.append(e)
                exp_e.Next()
            for e in face_edges:
                for idx, seen_e in enumerate(edges):
                    if e.IsSame(seen_e):
                        counts[idx] += 1
                        break
                else:
                    edges.append(e)
                    counts.append(1)
            exp_f.Next()
        return int(sum(1 for c in counts if c < 2))


def _make_compound(shapes: list) -> Any:
    if len(shapes) == 1:
        return shapes[0]
    from OCP.BRep import BRep_Builder
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


def _try_promote_closed_shell(shell):
    """If a standalone shell is closed (0 free edges), try promoting to a valid solid."""
    try:
        fx = ShapeFix_Shell(shell)
        fx.Perform()
        fixed_sh = TopoDS.Shell(fx.Shell()) if fx.Shell().ShapeType() == TopAbs_SHELL else shell
        mk = BRepBuilderAPI_MakeSolid()
        mk.Add(fixed_sh)
        if not mk.IsDone():
            return None
        solid = mk.Solid()
        fs = ShapeFix_Solid(solid)
        fs.Perform()
        cand = fs.Shape()
        if cand.ShapeType() != TopAbs_SOLID:
            return None
        if not bool(BRepCheck_Analyzer(cand).IsValid()):
            return None
        vol = float(U.volume(cand))
        return cand, vol
    except Exception:  # noqa: BLE001
        return None


def collect_quarantined_regions(
    *,
    bspline_routing: list[dict[str, Any]] | None = None,
    near_threshold_candidates: list[dict[str, Any]] | None = None,
    region_trim_diag: list[dict[str, Any]] | None = None,
    free_edges_near_regions: dict[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic region-level quarantine records with explicit reasons."""
    records: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()

    for entry in bspline_routing or []:
        if not isinstance(entry, dict) or not entry.get("guarded"):
            continue
        rid = int(entry["region"])
        key = (rid, "guarded_bspline_saddle")
        if key in seen:
            continue
        seen.add(key)
        records.append({
            "region": rid,
            "kind": entry.get("kind") or "bspline",
            "reason": "guarded_bspline_saddle",
            "area": entry.get("area"),
            "area_frac": entry.get("area_frac"),
            "neighbour_blends": int(entry.get("neighbour_blends") or 0),
            "tangent_contacts": int(entry.get("tangent_contacts") or 0),
            "detail": entry.get("reason") or "large bspline saddle on multi-blend / high tangent-contact junction",
        })

    for cand in near_threshold_candidates or []:
        if not isinstance(cand, dict) or not cand.get("eligible"):
            continue
        rid = int(cand["region"])
        key = (rid, "near_threshold_fillet_drop")
        if key in seen:
            continue
        seen.add(key)
        records.append({
            "region": rid,
            "kind": cand.get("kind"),
            "reason": "near_threshold_fillet_drop",
            "gate_mode": cand.get("gate_mode") or "diagnostic_hybrid_only",
            "best_area_frac": cand.get("best_area_frac"),
            "best_median_dist": cand.get("best_median_dist"),
            "sliver_count": int(cand.get("sliver_count") or 0),
            "drop_reasons": list(cand.get("drop_reasons") or []),
            "detail": "non-sliver near-threshold piece dropped solely for below_keep_fraction (diagnostic/hybrid gate only)",
        })

    free_near_map: dict[int, int] = {}
    for k, v in (free_edges_near_regions or {}).items():
        try:
            free_near_map[int(k)] = int(v)
        except (TypeError, ValueError):
            continue

    for entry in region_trim_diag or []:
        if not isinstance(entry, dict) or entry.get("region") is None:
            continue
        rid = int(entry["region"])
        issues = [str(i) for i in (entry.get("issues") or [])]
        n_free = int(entry.get("free_edges_near") or free_near_map.get(rid, 0))
        if n_free > 0:
            reason = "unstitched_open_shell"
        elif "split_failed" in issues:
            reason = "split_failed"
        elif "no_kept_piece" in issues:
            reason = "no_kept_piece"
        else:
            continue
        key = (rid, reason)
        if key in seen:
            continue
        seen.add(key)
        records.append({
            "region": rid,
            "kind": entry.get("kind"),
            "reason": reason,
            "free_edges": n_free,
            "issues": issues,
        })

    records.sort(key=lambda r: (int(r["region"]), str(r["reason"])))
    return records


def partition_hybrid_shape(
    shape,
    *,
    bspline_routing: list[dict[str, Any]] | None = None,
    near_threshold_candidates: list[dict[str, Any]] | None = None,
    region_trim_diag: list[dict[str, Any]] | None = None,
    free_edges_near_regions: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Partition an OCC shape into valid closed sub-solids and quarantined unstitched shells/faces.

    Returns a dict with both serializable metadata and _solid_shapes / _quarantine_shapes
    lists (internal OCC handles for optional STEP writing).
    """
    input_faces = _count_unique_faces(shape)
    exported_solids: list[dict[str, Any]] = []
    quarantined_shells: list[dict[str, Any]] = []
    solid_shapes: list[Any] = []
    quarantine_shapes: list[Any] = []

    if shape is not None:
        # 1. Inspect every TopAbs_SOLID
        exp_sol = TopExp_Explorer(shape, TopAbs_SOLID)
        sol_idx = 0
        while exp_sol.More():
            sol = TopoDS.Solid(exp_sol.Current())
            fcount = _count_unique_faces(sol)
            free_e = _count_free_edges(sol)
            valid = bool(BRepCheck_Analyzer(sol).IsValid())
            try:
                vol = float(U.volume(sol))
            except Exception:  # noqa: BLE001
                vol = 0.0
            if valid and vol >= MIN_SOLID_VOLUME_MM3 and free_e == 0:
                exported_solids.append({
                    "index": sol_idx,
                    "shape_type": "SOLID",
                    "face_count": fcount,
                    "volume": round(vol, 4),
                    "free_edges": 0,
                    "closed": True,
                    "brepcheck_valid": True,
                })
                solid_shapes.append(sol)
            else:
                reason = "unstitched_open_solid" if free_e > 0 else "invalid_solid_quarantined"
                quarantined_shells.append({
                    "index": len(quarantined_shells),
                    "shape_type": "SOLID",
                    "reason": reason,
                    "face_count": fcount,
                    "free_edges": free_e,
                    "volume": round(vol, 4),
                    "brepcheck_valid": valid,
                })
                quarantine_shapes.append(sol)
            sol_idx += 1
            exp_sol.Next()

        # 2. Inspect every TopAbs_SHELL not already inside a TopAbs_SOLID
        exp_sh = TopExp_Explorer(shape, TopAbs_SHELL, TopAbs_SOLID)
        while exp_sh.More():
            sh = TopoDS.Shell(exp_sh.Current())
            fcount = _count_unique_faces(sh)
            free_e = _count_free_edges(sh)
            promoted = _try_promote_closed_shell(sh) if free_e == 0 else None
            if promoted is not None and promoted[1] >= MIN_SOLID_VOLUME_MM3:
                cand_solid, vol = promoted
                exported_solids.append({
                    "index": len(exported_solids),
                    "shape_type": "SOLID",
                    "promoted_from_shell": True,
                    "face_count": fcount,
                    "volume": round(vol, 4),
                    "free_edges": 0,
                    "closed": True,
                    "brepcheck_valid": True,
                })
                solid_shapes.append(cand_solid)
            else:
                if free_e > 0:
                    reason = "unstitched_open_shell"
                elif promoted is not None:
                    reason = "zero_volume_shell"
                else:
                    reason = "invalid_closed_shell"
                quarantined_shells.append({
                    "index": len(quarantined_shells),
                    "shape_type": "SHELL",
                    "reason": reason,
                    "face_count": fcount,
                    "free_edges": free_e,
                    "brepcheck_valid": bool(BRepCheck_Analyzer(sh).IsValid()),
                })
                quarantine_shapes.append(sh)
            exp_sh.Next()

        # 3. Inspect any loose TopAbs_FACE not inside a shell or solid (zero silent drops)
        loose_faces = []
        exp_f = TopExp_Explorer(shape, TopAbs_FACE, TopAbs_SHELL)
        while exp_f.More():
            loose_faces.append(TopoDS.Face(exp_f.Current()))
            exp_f.Next()
        if loose_faces:
            loose_comp = _make_compound(loose_faces)
            quarantined_shells.append({
                "index": len(quarantined_shells),
                "shape_type": "FACE_GROUP",
                "reason": "loose_unstitched_faces",
                "face_count": len(loose_faces),
                "free_edges": _count_free_edges(loose_comp),
                "brepcheck_valid": bool(BRepCheck_Analyzer(loose_comp).IsValid()),
            })
            quarantine_shapes.append(loose_comp)

    exported_faces = int(sum(int(s["face_count"]) for s in exported_solids))
    quarantined_faces = int(sum(int(q["face_count"]) for q in quarantined_shells))
    silent_drops = int(input_faces - (exported_faces + quarantined_faces))
    if silent_drops != 0:
        raise ValueError(
            f"hybrid_export accounting invariant violated: input_faces={input_faces}, "
            f"exported_faces={exported_faces}, quarantined_faces={quarantined_faces}, "
            f"silent_drops={silent_drops}"
        )

    quarantined_regions = collect_quarantined_regions(
        bspline_routing=bspline_routing,
        near_threshold_candidates=near_threshold_candidates,
        region_trim_diag=region_trim_diag,
        free_edges_near_regions=free_edges_near_regions,
    )

    if exported_solids and (quarantined_shells or quarantined_regions):
        status = "hybrid_partial"
    elif exported_solids:
        status = "solids_only"
    elif quarantined_shells or quarantined_regions:
        status = "quarantined_only"
    else:
        status = "empty"

    return {
        "status": status,
        "exported_solids_count": len(exported_solids),
        "quarantined_shells_count": len(quarantined_shells),
        "input_faces": input_faces,
        "exported_faces": exported_faces,
        "quarantined_faces": quarantined_faces,
        "silent_drops": silent_drops,
        "exported_solids": exported_solids,
        "quarantined_shells": quarantined_shells,
        "quarantined_regions": quarantined_regions,
        "near_threshold_candidates": list(near_threshold_candidates or []),
        "artifacts": {
            "hybrid_solids_step": None,
            "quarantined_shells_step": None,
        },
        "_solid_shapes": solid_shapes,
        "_quarantine_shapes": quarantine_shapes,
    }


def hybrid_export(
    shape,
    *,
    out_stem: str | Path | None = None,
    bspline_routing: list[dict[str, Any]] | None = None,
    near_threshold_candidates: list[dict[str, Any]] | None = None,
    region_trim_diag: list[dict[str, Any]] | None = None,
    free_edges_near_regions: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Partition shape and optionally write separate hybrid_solids / quarantined_shells STEPs.

    Never overwrites a primary <stem>.step file; always writes to
    <out_stem>.hybrid_solids.step and <out_stem>.quarantined_shells.step.
    Returns a clean JSON-serializable accounting dict.
    """
    part = partition_hybrid_shape(
        shape,
        bspline_routing=bspline_routing,
        near_threshold_candidates=near_threshold_candidates,
        region_trim_diag=region_trim_diag,
        free_edges_near_regions=free_edges_near_regions,
    )
    solid_shapes = part.pop("_solid_shapes")
    quarantine_shapes = part.pop("_quarantine_shapes")

    if out_stem is not None:
        stem_path = Path(out_stem)
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        base = str(stem_path)
        if solid_shapes:
            sol_path = Path(f"{base}.hybrid_solids.step")
            U.write_step(_make_compound(solid_shapes), sol_path)
            part["artifacts"]["hybrid_solids_step"] = str(sol_path)
        if quarantine_shapes:
            q_path = Path(f"{base}.quarantined_shells.step")
            U.write_step(_make_compound(quarantine_shapes), q_path)
            part["artifacts"]["quarantined_shells_step"] = str(q_path)

    return part
