"""Pipeline path for N-fold bladed rotors (impellers): analyse -> build -> deviation gate with the
scan-only geometry and balance cuts excluded -> STEP + report."""
from __future__ import annotations

import sys
import time
from pathlib import Path


def _log_impeller(rep, name, started):
    """One post-build line: [impeller] <step> (<s>s), also stored on impeller.post_build."""
    dt = time.perf_counter() - started
    print(f"[impeller] {name} ({dt:.3f}s)", file=sys.stderr, flush=True)
    block = rep.get("impeller")
    if not isinstance(block, dict):
        block = {}
        rep["impeller"] = block
    block.setdefault("post_build", {})[name] = round(dt, 3)

import numpy as np


def impeller_build_stage(binfo):
    """Build-stage record. ``valid_solid`` is exactly one closed BRepCheck solid. The count is always logged."""
    from .solid_check import valid_solid_record
    rec = valid_solid_record(binfo.get("n_solids"), binfo.get("valid"), binfo.get("closed"))
    if "valid_solid" in binfo and "closed" in binfo:
        rec["valid_solid"] = bool(binfo.get("valid_solid"))
        rec["closed"] = bool(binfo.get("closed"))
    return {"method": "impeller", "ok": bool(rec["brepcheck_valid"] and rec["n_solids"] == 1),
            "brepcheck_valid": rec["brepcheck_valid"], "valid": rec["brepcheck_valid"],
            "valid_solid": rec["valid_solid"], "closed": rec["closed"], "n_solids": rec["n_solids"],
            "n_faces": binfo.get("n_faces"), "volume": binfo.get("volume"), "seconds": binfo.get("seconds"),
            "fuse_profile": binfo.get("fuse_profile"), "fuse_bench": binfo.get("fuse_bench")}


def _le_tip_skip(spec):
    """True on a leading-edge tip. Rounding there is wear, so the ladder leaves it sharp."""
    frame = getattr(spec, "frame", None)
    if frame is None:
        return None
    z_le = float(getattr(spec, "z_le", 0.0) or 0.0)
    r_te = float(getattr(spec, "r_te", 0.0) or 0.0)

    def skip(mid):
        local = np.asarray(mid, float) - np.asarray(frame.a0, float)
        radius = float(np.hypot(local @ np.asarray(frame.e1, float), local @ np.asarray(frame.e2, float)))
        height = float(local @ np.asarray(frame.u, float))
        return abs(height - z_le) < 2.0 and r_te > 0.0 and radius > 0.65 * r_te

    return skip


def _balance_cut_points(rep, spec):
    """World points of named balance cuts. The ladder does not fillet those edges."""
    frame = getattr(spec, "frame", None)
    if frame is None:
        return []
    points = []
    for feat in ((rep.get("face_features") or {}).get("features") or []):
        if feat.get("kind") != "balance_cut":
            continue
        radius = 0.5 * (float(feat.get("r_inner") or 0.0) + float(feat.get("r_outer") or 0.0))
        angle = np.radians(float(feat.get("centre_deg") or 0.0))
        height = float(feat.get("z_mm") or 0.0)
        points.append(np.asarray(frame.a0, float)
                      + radius * np.cos(angle) * np.asarray(frame.e1, float)
                      + radius * np.sin(angle) * np.asarray(frame.e2, float)
                      + height * np.asarray(frame.u, float))
    return points


def run_impeller(mesh, rep, pr, tol, accept_rms, accept_p95, out_step=None, deviation_ply=None,
                 preview_png=None, input_path="", measurements=None, notes=None, N=None, probe_info=None):
    from . import impeller as I
    from .deviation import deviation
    from .occ_util import write_step
    from .balance import detect_on_build, scan_only, end_faces
    t0 = time.time()
    imp = rep["impeller"] = {"detected": True, "blades": N, "probe": probe_info}
    spec = I.analyse(mesh, log=lambda *a: None)
    spec._pts = None
    imp["analysis"] = spec.info
    bore = (measurements or {}).get("bore_d") or I.scan_bore(spec, mesh)
    if bore is None:
        # no bore surfaces in the scan (blind hub, or the bore covered by a fixture): build the hub solid to
        # the axis, as scanned, and say so; a design bore can still be given with --measure bore_d=<mm>
        bore = 0.0
        imp["bore"] = {"d": 0.0, "source": "none in scan: hub built solid to the axis"}
        rep.setdefault("warnings", []).append(
            "impeller: the scan has no bore; the hub is built solid to the axis (give --measure bore_d=<mm> for a bore)")
    else:
        imp["bore"] = {"d": bore, "source": "measure bore_d" if (measurements or {}).get("bore_d") else "scan"}
    _blog = []

    def _build_log(*a):
        # build steps to the engine log (timings; cummins_165 spent 1590 s in build with no trace)
        msg = " ".join(str(x) for x in a)
        _blog.append(msg)
        print(msg, flush=True)

    try:
        import os
        fuse_bench = bool(getattr(pr, "fuse_bench", False) or os.environ.get("MESHSOLID_FUSE_BENCH") == "1")
        shape, binfo = I.build(spec, bore, log=_build_log, fuse_bench=fuse_bench,
                               fuse_fast=bool(getattr(pr, "fuse_fast", False)))
    finally:
        imp["build_log"] = _blog[-200:]
    imp["build"] = binfo
    le = binfo.get("le_round") or {}
    imp["le_round_flag"] = {"rounded": bool(le.get("ok")), "method": le.get("method"),
                            "rho_mm": le.get("rho") if le.get("ok") else None}
    if not le.get("ok"):
        rep.setdefault("warnings", []).append(
            "leading-edge round not modelled: the LE edges in the eye plane are sharp "
            f"(estimated r {le.get('rho', float('nan')):.2f} mm; {le.get('method', 'not attempted')})")
    imp["blade_parameters"] = I.blade_parameters(spec)
    imp["nominal"] = {"back_face": "flat plane z = 0 (the scan's back plane)",
                      "balance_cuts": "not modelled: built to the nominal surfaces, listed under balance_cuts",
                      "front_face": spec.info.get("eye")}
    if notes:
        imp["notes"] = list(notes)
    rep["stages"]["build"] = impeller_build_stage(binfo)
    if not rep["stages"]["build"]["ok"]:
        rep["status"] = "failed"
        rep["end_reason"] = "crashed"
        rep["failure"] = f"impeller build: valid={binfo['valid']} solids={binfo['n_solids']}"
        from .support_gate import attach_missing_material
        attach_missing_material(rep, None)
        return rep, None
    # Adaptive end-face classification (front/back): balance cuts and irregular slots are
    # excluded with a 2 mm boundary; periodic couplings (Hirth) are recognised and modelled
    # when the builder can; concentric bores/registers stay with the hub.  rim_slots auto
    # does not cut on impellers — a one-off back-face slot is class (a), not design geometry.
    ff_vmask = np.zeros(len(mesh.vertices), bool)
    _t = time.perf_counter()
    try:
        from . import face_features as FF
        ff, ff_vmask = FF.classify_mesh(mesh, spec.frame.a0, spec.frame.u, spec.frame.e1, spec.r_te,
                                        n_blades=N or getattr(spec, "N", None))
        shape, ff = FF.apply_modelled(shape, ff, spec.frame.a0, spec.frame.u, spec.frame.e1, log=lambda *a: None)
        rep["face_features"] = ff
        imp["face_features"] = ff.get("summary")
    except Exception as ex:  # noqa: BLE001
        rep["face_features"] = {"error": f"{type(ex).__name__}: {ex}"}
    _log_impeller(rep, "face_features", _t)
    if getattr(pr, "fillets", "off") == "ladder" and shape is not None:
        from .fillet_ladder import apply_ladder
        _t = time.perf_counter()
        try:
            filleted, fillet_report = apply_ladder(
                shape, mesh, "ladder", le_tip=_le_tip_skip(spec),
                skip_points=_balance_cut_points(rep, spec))
            if filleted is not None:
                shape = filleted
            rep["fillets"] = fillet_report
        except Exception as exc:  # noqa: BLE001
            rep["fillets"] = {"error": f"{type(exc).__name__}: {exc}", "chains": [],
                              "totals": {"chains": 0, "applied": 0, "reduced": 0, "skipped": 0, "timed_out": 0}}
            rep.setdefault("warnings", []).append(f"fillet ladder failed ({rep['fillets']['error']}). The unfilleted solid was kept.")
        _log_impeller(rep, "fillet_ladder", _t)
    if getattr(pr, "rim_slots", "auto") == "on":
        _t = time.perf_counter()
        try:
            from .rim_slots import apply as _rs_apply
            shape, rep["rim_slots"] = _rs_apply(mesh, shape, spec.frame.a0, spec.frame.u, spec.frame.e1, spec.r_te,
                                                pr.rim_slots, log=lambda *a: None)
        except Exception as ex:  # noqa: BLE001
            rep["rim_slots"] = {"error": f"{type(ex).__name__}: {ex}"}
        _log_impeller(rep, "rim_slots", _t)
    elif getattr(pr, "rim_slots", "auto") != "off":
        rep["rim_slots"] = {"skipped": "rim_slots=auto does not cut on impellers; "
                             "end-face features are classified by face_features "
                             "(irregular slots and balance cuts are excluded, not cut)",
                             "flag": "auto"}
    labels = np.zeros(len(mesh.faces), int)
    # freeform B-spline faces: a 0.01 mm chord deflection (the distance error bound) is far below the fit tolerance; the angular
    # deflection only smooths normals, and a tight one exploded the triangle count on CAD-scan blades (0.5 rad); keeps the
    # tessellation (and the closest-point search) to ~1M triangles
    _t = time.perf_counter()
    dev, _, dv, face_dev, solid_mesh = deviation(mesh, shape, labels, lin=0.01, ang=0.5)
    _log_impeller(rep, "deviation_mesh_to_solid", _t)
    # scan-only geometry (stub/fixture beyond the model, cap) and balance cuts: excluded and listed
    F = spec.frame
    P = np.c_[(mesh.vertices - F.a0) @ F.e1, (mesh.vertices - F.a0) @ F.e2, (mesh.vertices - F.a0) @ F.u]
    import trimesh
    Q, fi = trimesh.sample.sample_surface(solid_mesh, 400000, seed=4)
    Ql = np.c_[(Q - F.a0) @ F.e1, (Q - F.a0) @ F.e2, (Q - F.a0) @ F.u]
    Nq = solid_mesh.face_normals[fi]; Nl = np.c_[Nq @ F.e1, Nq @ F.e2, Nq @ F.u]
    faces = end_faces(Ql, Nl, 0.5 * bore, spec.r_te)
    stub, cap = scan_only(P, dv, faces, float(Ql[:, 2].min()), float(Ql[:, 2].max()), 0.5 * bore)
    ring_mask = np.zeros(len(mesh.vertices), bool)
    ring_mm = getattr(pr, "backface_ring_mm", None)
    if ring_mm is not None or getattr(pr, "backface_ring", False):
        from .balance_ring import BackfaceRingError, detect_backface_ring
        try:
            ring = detect_backface_ring(np.asarray(mesh.vertices, float), F.a0, F.u, ring_mm,
                                        normals=np.asarray(mesh.vertex_normals, float))
        except (BackfaceRingError, ValueError) as exc:
            rep["status"] = "failed"
            rep["end_reason"] = "crashed"
            rep["failure"] = str(exc)
            from .support_gate import attach_missing_material
            attach_missing_material(rep, None)
            return rep, None
        rep["backface_ring"] = ring["public"]
        ring_mask = np.asarray(ring["mask"], bool)
        # Points on the ring are not balance cuts and are not used to pull the back face.
        dv = np.array(dv, float)
        dv[ring_mask] = 0.0
    exv = stub | cap | ff_vmask | ring_mask
    bal, bal_faces = detect_on_build(mesh, solid_mesh, dv, F.a0, F.u)
    rep["balance_cuts"] = bal | {"axis_point": np.round(F.a0, 4).tolist(), "axis_dir": np.round(F.u, 6).tolist(),
                                 "note": "end-face exclusions and named Metrology regions come from face_features; "
                                         "balance_cuts remains a listing of irregular cuts on the two planes"}
    ff_faces = ff_vmask[np.asarray(mesh.faces)].any(1) if ff_vmask.any() else np.zeros(len(mesh.faces), bool)
    exf = exv[np.asarray(mesh.faces)].any(1) | bal_faces | ff_faces
    dev, _, dv, face_dev, solid_mesh = deviation(mesh, shape, labels, lin=0.01, ang=0.5, exclude_faces=exf)
    rep["deviation"] = dev
    vd = dev.get("mesh_vertices_to_solid_excl", dev["mesh_vertices_to_solid"])
    from .accuracy import apply_auto_selection
    accept_rms, accept_p95 = apply_auto_selection(
        rep, getattr(pr, "accuracy", None), vd.get("rms"), vd.get("p95"),
        accept_rms, accept_p95,
        explicit_rms=getattr(pr, "accept_rms", None),
        explicit_p95=getattr(pr, "accept_p95", None),
        tol=tol)
    class_rms, class_p95 = float(accept_rms), float(accept_p95)
    gate_basis = f"fixed class limit rms<={class_rms:.4f} mm, p95<={class_p95:.4f} mm"
    if pr.accept_rms is None and pr.accept_p95 is None:
        # Blade-to-blade scatter is reported. It does not widen the class limit.
        sf = [v for v in (spec.info.get("side_fit") or {}).values() if isinstance(v, dict)]
        if sf:
            s_rms = max(float(v["rms_mm"]) for v in sf)
            s_p95 = max(float(v["p95_mm"]) for v in sf)
            n_ex = int((exv[np.asarray(mesh.faces)].any(1)).sum()) + int(bal_faces.sum())
            mult = 3.0 if n_ex == 0 else 1.5
            wider = mult * s_rms > class_rms + 1e-12 or mult * s_p95 > class_p95 + 1e-12
            gate_basis = (f"fixed class limit rms<={class_rms:.4f} mm, p95<={class_p95:.4f} mm; "
                          f"{mult:g} x blade-to-blade scatter (rms {s_rms:.4f}, p95 {s_p95:.4f} mm, "
                          f"exclusions={n_ex}) "
                          + ("is wider than the class and is not applied"
                             if wider else "is inside the class and is not applied"))
    from .accuracy import hold_class_limit, stamp_gate
    accepted = hold_class_limit(
        float(vd["rms"]) <= class_rms + 1e-9 and float(vd["p95"]) <= class_p95 + 1e-9,
        vd["rms"], vd["p95"], class_rms, class_p95)
    rep["deviation"]["excluded_from_gate"] = {"scan_only_faces": int((exv[np.asarray(mesh.faces)].any(1)).sum()),
                                              "balance_cut_faces": int(bal_faces.sum()),
                                              "face_feature_faces": int(ff_faces.sum())}
    rep["deviation"]["acceptance"] = {"basis": "mesh vertices -> solid rms/p95, scan-only stub/cap and "
                                      "classified end-face features (balance cuts, irregular slots, uncertain) excluded",
                                      "rms_limit": accept_rms, "p95_limit": accept_p95, "limits_basis": gate_basis,
                                      "passed": bool(accepted)}
    from .acceptance import annotate_acceptance
    annotate_acceptance(rep["deviation"]["acceptance"], accepted=bool(accepted),
                        rms=float(vd["rms"]), p95=float(vd["p95"]),
                        class_rms=class_rms, class_p95=class_p95, rule=gate_basis)
    try:
        from .metrology_spec import engine_verdict
        _ev = np.zeros(len(mesh.vertices), bool)
        _ev[np.asarray(mesh.faces)[exf].ravel()] = True
        from .exclude_2mm import apply_to_build as _ex2
        _ev, m2, ex2 = _ex2(rep, mesh, dv, _ev, dev)
        if m2.any():
            exf = exf | m2[np.asarray(mesh.faces)].any(1)
            vd = dev.get("mesh_vertices_to_solid_excl") or dev.get("mesh_vertices_to_solid") or {}
            if vd:
                accepted = hold_class_limit(
                    float(vd.get("rms", 1e9)) <= class_rms + 1e-9 and float(vd.get("p95", 1e9)) <= class_p95 + 1e-9,
                    vd.get("rms"), vd.get("p95"), class_rms, class_p95)
                rep["deviation"]["acceptance"]["passed"] = accepted
            rep["deviation"]["excluded_from_gate"]["auto_2mm_faces"] = int(m2[np.asarray(mesh.faces)].any(1).sum())
            basis = rep["deviation"]["acceptance"]["basis"]
            if "2 mm" not in basis:
                rep["deviation"]["acceptance"]["basis"] = basis + "; connected |d| > 2 mm regions excluded"
        if ex2.get("over_5pct_total") or ex2.get("over_5pct"):
            rep.setdefault("warnings", []).append(ex2.get("over_5pct_flag") or "excluded over 5 % of the scan")
        vd_now = vd if isinstance(vd, dict) else {}
        annotate_acceptance(rep["deviation"]["acceptance"], accepted=bool(accepted),
                            rms=float(vd_now.get("rms", 0.0)), p95=float(vd_now.get("p95", 0.0)),
                            class_rms=class_rms, class_p95=class_p95, rule=gate_basis)
        rep["verdict"] = engine_verdict(dv, _ev, accepted, "engine acceptance gate: " + rep["deviation"]["acceptance"]["basis"]
                                        + f" ({gate_basis})",
                                        accuracy=((rep.get("accuracy") or {}).get("class")
                                                  or getattr(pr, "accuracy", None) or "machined"))
        if isinstance(rep.get("verdict"), dict):
            rep["verdict"]["plain"] = rep["deviation"]["acceptance"].get("summary")
    except Exception as _e:  # noqa: BLE001
        rep["verdict"] = {"error": f"{type(_e).__name__}: {_e}"}
    stamp_gate(rep.get("deviation", {}).get("acceptance") or {}, rep.get("accuracy") or {})
    if isinstance(rep.get("verdict"), dict):
        stamp_gate(rep["verdict"], rep.get("accuracy") or {})
    try:
        from .support_gate import solid_to_scan, merge_into_verdict
        he_zones = []
        if str((imp.get("bore") or {}).get("source") or "").startswith("measure") and bore:
            he_zones.append({"type": "cyl", "point": np.asarray(F.a0, float).tolist(),
                             "dir": np.asarray(F.u, float).tolist(), "r": 0.5 * float(bore) + 0.1,
                             "reason": "hand-entered feature", "kind": "bore"})
        _t = time.perf_counter()
        rep["deviation"]["solid_to_scan_gate"] = solid_to_scan(
            mesh, solid_mesh, excluded_vertices=_ev if "_ev" in dir() else None, ignore_zones=he_zones)
        merge_into_verdict(rep.get("verdict"), rep["deviation"]["solid_to_scan_gate"])
        from .support_gate import attach_missing_material
        attach_missing_material(rep, rep["deviation"]["solid_to_scan_gate"])
        _log_impeller(rep, "solid_to_scan", _t)
    except Exception as _e:  # noqa: BLE001
        rep["deviation"]["solid_to_scan_gate"] = {"error": f"{type(_e).__name__}: {_e}"}
        from .support_gate import attach_missing_material
        attach_missing_material(rep, None)
    _t = time.perf_counter()
    try:
        from .exclusions import publish as _publish_exclusions, hand_entered_volume_mm3, volume_check
        caps = {"depth_mm": getattr(pr, "balance_depth_cap_mm", 5.0),
                "area_mm2": getattr(pr, "balance_area_cap_mm2", 2500.0)}
        _publish_exclusions(rep, len(mesh.vertices), caps=caps)
        length = abs(float((binfo.get("front_face") or {}).get("z") or 0.0))
        he_vol = 0.0
        if str((imp.get("bore") or {}).get("source") or "").startswith("measure") and bore and length:
            he_vol = hand_entered_volume_mm3([{"kind": "bore", "d_mm": float(bore), "length_mm": length}])
        rep["volume_check"] = volume_check(binfo.get("volume"), (rep.get("mesh") or {}).get("volume"), he_vol)
    except Exception as _e:  # noqa: BLE001
        rep.setdefault("warnings", []).append(f"exclusion / volume check skipped ({type(_e).__name__}: {_e})")
    _log_impeller(rep, "volume_unsupported", _t)
    from .pipeline import CURRENT
    full = CURRENT.get("deviation_mesh")
    ply_mesh = mesh
    if full is not None and full is not mesh:
        _t = time.perf_counter()
        dev_f, _, dv_f, _, _ = deviation(full, shape, None, lin=0.01, ang=0.5)
        _log_impeller(rep, "deviation_full_resolution", _t)
        rep["deviation"]["mesh_vertices_to_solid_recognition"] = rep["deviation"].get("mesh_vertices_to_solid")
        rep["deviation"]["mesh_vertices_to_solid"] = dev_f["mesh_vertices_to_solid"]
        rep["deviation"]["solid_to_mesh_recognition"] = rep["deviation"].get("solid_to_mesh")
        rep["deviation"]["solid_to_mesh"] = dev_f["solid_to_mesh"]
        rep["deviation"]["full_resolution"] = {
            "faces": int(len(full.faces)),
            "note": "deviation measured on the full-resolution mesh; recognition used the reduced copy"}
        dv, ply_mesh = dv_f, full
        # `accepted` is left as the recognition gate decided it. The STEP decision does not move.
    if deviation_ply:
        from .deviation import save_deviation_ply
        save_deviation_ply(ply_mesh, dv, deviation_ply)
    if accepted and out_step:
        _t = time.perf_counter()
        write_step(shape, out_step); rep["step"] = str(out_step); rep["status"] = "ok"
        rep["end_reason"] = "ok"
        _log_impeller(rep, "step_write", _t)
    elif not accepted:
        rep["status"] = "failed"
        rep["end_reason"] = "rejected_by_gate"
        rep["failure"] = "impeller solid is valid but deviates beyond the acceptance limits; STEP not written"
    else:
        rep["status"] = "ok_no_output"
        rep["end_reason"] = "ok"
    if preview_png:
        from .render import render_preview
        try:
            # excluded (scan-only, balance-cut) vertices shown as 0 so the colour scale is the gated surface's
            ev = np.zeros(len(mesh.vertices), bool); ev[np.asarray(mesh.faces)[exf].ravel()] = True
            render_preview(mesh, labels, solid_mesh, np.where(ev, 0.0, dv), preview_png,
                           title=f"{Path(str(input_path)).name}  impeller N={N}  status={rep['status']}")
            rep["preview_png"] = str(preview_png)
        except MemoryError as e:
            rep.setdefault("warnings", []).append(f"preview not written: {e}")
    imp["seconds"] = round(time.time() - t0, 1)
    return rep, shape
