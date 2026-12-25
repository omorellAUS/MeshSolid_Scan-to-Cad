# MeshSolid Roadmap

**Repository Baseline:** `main` @ `eb705a1` (`eb705a130c447234f89a04b5a1e933335b5513ed`)
**Pinned Stable Release:** `2.0.9` @ `efc2176` (proprietary-licensed baseline)
**License:** Oliver Ross Morell — Personal, Non-Commercial (proprietary)

---

## Completed

### 2.0.9 — Licensing Scrub & Clean Baseline
- **PR #42 (`efc2176`):** Migrated repository to the proprietary personal, non-commercial `LICENSE`; removed all `GPL-3.0-or-later` references across `README.md`, `package.xml`, and `freecad_addin/MeshSolid/package.xml`; updated `scripts/pack_install_zip.py` to bundle `LICENSE`.
- **Repository Hygiene:** Purged all 12 historical GitHub releases and 20 legacy local/remote tags (`1.0.x`–`2.0.8` plus tag-only refs `1.0.7`–`1.3.0`).
- **Published Baseline:** Rebuilt and published `MeshSolid 2.0.9` (`MeshSolid-2.0.9-windows.zip`, SHA-256 `0021b7e9024fff95f82182ec125514b1a44d5d796df87b404aaabac34174d17b`).

### Stage 2 (2.1.0) — Core Pipeline Features (Merged into `main`)
- **PR #43 (`36178e0`) — `hybrid_export` & R17/R18 Gating:**
  - Added `meshsolid/hybrid_export.py` quarantine accounting (`input_faces == exported_faces + quarantined_faces`, `silent_drops == 0`), emitting `<stem>.hybrid_solids.step` and `<stem>.quarantined_shells.step` without touching failed primary `<stem>.step`.
  - Added diagnostic/hybrid-only `evaluate_near_threshold_fillet_candidates()` (`sliver_count == 0`, `drop_reasons == ["below_keep_fraction"]`, `[0.45, keep_frac)`, `median_dist <= tol`) and `check_free_edge_regression()` (`109 -> 111` early exit).
- **PR #44 (`2646bfa`) — Crease-Preserving Denoising:**
  - Added `meshsolid/crease_denoise.py` locking vertices on sharp dihedral edges (`>= 25°`), open boundaries, non-manifold edges, unused vertices, and degenerate faces (`locked_vertex_max_drift_mm == 0.0`).
  - Defaults to `Params.crease_denoise = "off"` (preserving raw-mesh deviation baselines); `"auto"` mode skips clean CAD tessellations.
- **PR #45 (`cf6a6f5`) — Toolkit Action Contracts & Critique Retry:**
  - Added typed, idempotent toolkit action contracts and bounded 1–2 pass critique-retry policy respecting `prev_free_edges` early exit.
- **PR #46 (`960077d`) — Gear/Pinion Fidelity Gates & `_GridInterp2` Hardening:**
  - Added `meshsolid/gear_gate.py` with separate tooth-flank (`rms <= 0.020`, `p95 <= 0.040`) and root-fillet (`rms <= 0.035`, `p95 <= 0.070`) acceptance gates; failures or missing zone data emit `recommended_action="handoff_parametric"` and `parametric_handoff` metadata.
  - Hardened `_GridInterp2` in `meshsolid/impeller.py` with axis/shape/finite validation, isolated `NaN`/`Inf` nearest-finite fill, deterministic `(p, v)` clamping, and `from_npz` / `_load_grid_capture`.

---

## Active Gate — Stage 2 Windows Verification

Before tagging `2.1.0` or cutting Stage 3 feature PRs, execute the packaged Windows verification bundle (`meshsolid_main_960077d_stage2.zip` + `run_210_stage2_tests.bat`, non-destructive to the Fusion 360 add-in):

- [ ] **`bracket` (`LIGHT_BRACKET.stl`):** Confirm `hybrid_export` (`silent_drops == 0`, `exported_faces + quarantined_faces == input_faces`, `.quarantined_shells.step` present without creating a failed `.step`), `R17`/`R18` `near_threshold_candidates`, and `R3` `guarded_bspline_saddle`.
- [ ] **`stage3` (`STAGE3.stl`):** Confirm `ok` status and record raw-mesh `rms`/`p95` baseline.
- [ ] **`x2b1941` (`x2b1941.stl`):** Confirm `ok` status and record raw-mesh `rms`/`p95` baseline.
- [ ] **`pinion_a` (`PINION_A.stl`):** Confirm `gear_gate` telemetry and `sign_off_deviation.recommended_action == "handoff_parametric"` in `pinion_a.manifest.json`.
- [ ] **Raw-mesh deviation rule:** Confirm `crease_denoise` stays `"off"` on default runs so final deviation is pinned against the raw input mesh.
- [ ] **Timing reconciliation:** Capture `wall_elapsed_s`, `report_seconds`, and `wall_minus_report_s` in `<case>.timing.json` and `summary.txt`.

---

## Stage 3 — Critical Engineering Rebuild Fixes (Required)

### Stage 3A — Bracket Builder (Clean CAD-to-STL & Prismatic Parts)
*Problem:* Noise-free CAD bodies converted to STL still fail to rebuild due to lossy BREP-to-facet collapse, fitted-normal skew (`0.01°–0.1°`) causing OCC boolean slivers, and premature fillet failures aborting the whole solid.

- [x] **3A.1 — Clean CAD-to-STL Fixture Lane & Failure Taxonomy (PR #49, `c4809d0`)**
  - Add a dedicated clean-STL fixture category (`LIGHT_BRACKET`, L-bracket, gusseted plate, clevis/lug) separate from noisy raw scans.
  - Emit exact failure-stage taxonomy in `report` / `manifest.json`: `segmentation`, `primitive_fit`, `sketch_loop_closure`, `boolean_cut`, or `fillet_stitch` (distinguishing topology failure from fidelity drift).
- [x] **3A.2 — Primitive Clustering & Exact Snapping (PR #50, `df42150`)**
  - Cluster near-coplanar faces into exact datum planes; extract cylindrical hole/boss axes and radii with outlier rejection.
  - Snap near-parallel/orthogonal normals and co-axial centers prior to building solids to eliminate sliver faces from minor tessellation/fitting skew.
- [x] **3A.3 — Deterministic Feature Order & Deferred Fillet Fallback (PR #50, `df42150`)**
  - Enforce rebuild order: base datum/primary extrusion → ribs/gussets → through-holes/counterbores → **fillets last**.
  - When a fillet or saddle fails OCC intersection, retain the valid closed base solid (`TopAbs_SOLID`, `BRepCheck_Analyzer`, `free_edges == 0`) and route only the failed fillet region into `hybrid_export` / quarantine with `silent_drops == 0`.

### Stage 3B — Impeller Surface-Fitting Parameterization Rebuild (`STAGE3` & Multi-Scan)
*Problem:* Washboard ripples on Stage 3 vanes and rough/pinched inducer leading-edge fillets near the nose cone recur across multiple distinct impeller scans—confirming a surface-fitting parameterization defect rather than one-off scan noise.

- [x] **3B.1 — Decouple Hub, Nose-Cone & Root Fillet (PR #51, `acb7be4`)**
  - Reconstruct axisymmetric hub and shroud meridians (revolution profile) first; split the nose-cone pole and root fillet out of the blade surface fit, then trim/intersect blades cleanly.
  - Exit gate: axial cross-sections at the nose-cone junction show no cusps, pole spikes, or pinched transitions before blade intersection.
- [x] **3B.2 — Shared `(u, v)` Blade Parameterization (PR #51, `acb7be4`)**
  - Normalize chordwise (`u`, leading edge → trailing edge) and spanwise (`v`, hub → shroud) coordinates across all blades using a shared camber/meanline frame before solving control points.
  - Exit gate: adjacent passages show aligned, kink-free iso-curves with no out-of-phase ripples.
- [x] **3B.3 — Curvature Regularization & Knot Discipline (PR #51, `acb7be4`)**
  - Lower initial spline degree/span count and add second-derivative (curvature/fairing) regularization plus C1/G1 tangency constraints at root-fillet boundaries instead of over-fitting high-frequency knots.
  - Exit gate: curvature combs along mid-span and root-fillet sections show monotonic arcs without sign reversals across multiple impeller scans.
- [x] **3B.4 — Zone-Split Verification & Parametric Handoff (PR #51, `acb7be4`)**
  - Keep `_GridInterp2` finite-fill/clamping active on gridded capture inputs.
  - Evaluate rebuilt blades against the **raw input mesh** using separate zone limits (blade flank vs. leading-edge/root fillet); route unrecoverable zones straight to `handoff_parametric` rather than adding smoothing passes.

### Stage 3C–3E — Solid Builders & Boolean Stitcher (Merged into `main`)
- [x] **3C — Parametric Gear Solid Builder (PR #53, `0cc4c24`):** Added `meshsolid/gear_solid_builder.py` for closed involute spur/helical `TopAbs_SOLID` bodies with root-fillet transitions, bore/keyway cuts, `from_parametric_handoff`, and `hybrid_export` quarantine fallback (`silent_drops == 0`).
- [x] **3D — Deterministic Boolean Feature Stitcher (PR #54, `85dd31f`):** Added `meshsolid/boolean_feature_stitcher.py` enforcing canonical feature order (`base -> pads/bosses/ribs -> bores/keyways -> chamfers/fillets`), bounded fuzzy retry (`0.0 -> 1e-4 -> 1e-3`), localized quarantine rollback, and `parametric_handoff` preservation.
- [x] **3E — Swept Multi-Passage Impeller Blade Solid Builder (PR #55, `eb705a1`):** Added `meshsolid/impeller_blade_sweep.py` fusing ruled-cap `_slab_from_grids` multi-passage blades onto revolved hub/shroud solids via `boolean_feature_stitcher` with localized `hybrid_export` quarantine rollback (`silent_drops == 0`).

---

## Release Sync & Tagging (`2.1.0` Close-Out)

- [x] **PR `chore/2.1.0-release-prep` (PR #47, `870f5a6`):** Synced `ROADMAP.md` and `CHANGELOG.md`; bumped version metadata to `2.1.0` across `meshsolid/__init__.py`, `package.xml`, `freecad_addin/MeshSolid/package.xml`, `fusion_addin/MeshSolid/MeshSolid.manifest`, `fusion_addin/MeshSolid/mslib/ui_options.py`, `INSTALL_MeshSolid.bat`, and `README.md`.
- [x] **License & Packaging Audit (PR #47 dry-run):** Verified `scripts/pack_install_zip.py` bundles `LICENSE` with zero `GPL` strings in either `package.xml` (`MeshSolid-2.1.0-windows.zip` dry-run `testzip=None`).
- [ ] **Final Tag Gate:** Only tag `2.1.0` and publish the GitHub Release after the Windows verification bundle passes and any Stage 3A/3B blocker fixes are merged.

---

## Verification CLI Commands

```bash
python -m meshsolid LIGHT_BRACKET.stl -o bracket.step --report bracket.report.json
python -m meshsolid LIGHT_BRACKET.stl -o bracket_cell.step --report bracket_cell.report.json --builder cell
python -m meshsolid STAGE3.stl -o stage3.step --report stage3.report.json
python -m meshsolid x2b1941.stl -o x2b1941.step --report x2b1941.report.json
python -m meshsolid PINION_A.stl -o pinion_a.step --report pinion_a.report.json
python -m meshsolid STAGE1.stl -o stage1.step --report stage1.report.json
python -m meshsolid CUMMINS_IMPELLER.stl -o cummins.step --report cummins.report.json
```
