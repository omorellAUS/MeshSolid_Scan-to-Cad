# MeshSolid 2.1.3

Generic shared-edge builder and STAGE3 impeller work merged to wip, published for Fusion 360 testing.

- PR #77 (merge `b17723b`): bound deviation/support-gate memory (libigl closest-point with chunked trimesh fallback).
- PR #78 (merge `71d9e03`): prune only this run's intermediates and protect user files.
- PR #79 (merge `db9e80f`): split degenerate datum+bevel cylinder regions into planar strips.
- PR #80 (merge `77c88df`): GENERIC part profile and basic.stl regression test.
- PR #82 (merge `0879cd5`): bound unbounded gate surface distance with chunked trimesh.
- PR #81 (merge `9b69b90`): organic/freeform B-spline skin routing and --route CLI override.
- Shared-edge builder on wip (`83f0e14`..`cbd275b`): LIGHT_BRACKET builds a valid solid; volume gate split into round-trip drift and reference-mesh delta.
- PR #83 (`6d05fff`, merge `43e164b`): blade-surface regularisation inside the fit for the final rounded blade (STAGE3 ripple/size).
- PR #84 (`214d6fc`, merge `679f595`): simplify dense B-spline boundary curves and pcurves (STAGE3 STEP 30.1 -> 13.2 MB).
- PR #85 (`2a117f9`, `a7b6f2c`, merge `b0442af`): exact constant-radius rolling-ball root fillet on 26/26 STAGE3 roots at the scan-measured median radius (1.7226 mm, no taper); nose junction fix and LE round guard; axis alignment decoupled from blade-fit changes (axis residual 0.0047 mm); smooth LE-round ramp; STEP write precision mode Greatest; pipeline report records step_readback with the pre-write B-Rep volume.

- `fix/2.1.3-organic-routing-gate`: tighten `organic_skin.should_route_organic` with noise-robust sharp-crease planar+cylindrical coverage (`analytic_plane_cyl_frac < 0.25`), global axisymmetry (`revolved_area_frac < 0.85`), and antipodal 10° normal cones (`top3_antipodal_10deg_frac < 0.55`) so machined/revolved parts (bearings, seals, shafts, keyways, pipe elbows, rotated boxes) stay on the analytic/segmentation path while organic bodies (shoe last, deformed ellipsoid) still route organic; cap `_ray_sample_outer_shell` memory via face-count-adaptive ray chunking and `max_rays`; extract `pipeline._run_organic_skin` so `_run_core` keeps a single `_report_step_features` call while organic STEP exports still record `rep["step_features"]` once.

Known STAGE3 status: gate_wrap combined RMS 0.1063 mm, 49.81% within +/-0.05 mm; STEP round-trip volume drift +0.30%. Not yet a passing STAGE3 gate.

- Params.crease_denoise default remains "off".

### Shipped files

- `meshsolid/__init__.py`
- `meshsolid/build_shared.py`
- `meshsolid/cli.py`
- `meshsolid/impeller.py`
- `meshsolid/impeller_run.py`
- `meshsolid/occ_util.py`
- `meshsolid/organic_skin.py`
- `meshsolid/pipeline.py`
- `meshsolid/segment.py`
- `meshsolid/support_gate.py`

# MeshSolid 2.1.2

Telemetry and safety scaffolding in PRs #63–#74. Universal Auto-Solid gates are unmeasured.

- PR #74 (`bce529d`, merge `420dcc9`): report-only `sew_with_fallback` rescue probe in the `builder_failed` path, written to `rep['sew_fallback_probe']`.
- PR #73 (`c303718`, merge `932dc4a`): report-only Stage 3A STEP feature report in `pipeline.run`, written to `rep['step_features']`.
- PR #72 (`3b1d6b6`, merge `8c2a59c`): Stage 3B bounded monotonic localized deviation-driven face re-fit loop in `meshsolid/local_refit.py`, not wired into the pipeline.
- PR #71 (`a8fbabf`, merge `834eee0`): Stage 3A verified-STEP feature and spline extractor with provenance tags in `meshsolid/step_feature_extract.py`.
- PR #70 (`8a392e1`, merge `3a4b0a1`): Stage 2C four-part Universal Auto-Solid metrology gate harness with honest `not_done` status in `scripts/universal_auto_solid_gate.py`, which is not bundled in the Windows zip.
- PR #69 (`f9a5d24`, merge `c53b5a4`): Stage 2B scatter trim tolerance, tight sew and quarantined <2% planar-triangle fallback in `meshsolid/sew_fallback.py`.
- PR #68 (`49e3fda`, merge `f7b4e2f`): Stage 2A STEP read-back verification gate and bounded <0.01 mm micro-gap mend.
- PR #67 (`6bd8e6a`, merge `7947e64`): Stage 1C bounded degree-3 B-splines and 1.02x area-slack ripple guard, with direct B-spline fits for unassigned components.
- PR #66 (`b996e12`, `8679513`, merge `b8a4f8e`): Stage 1B 0.5° cardinal axis lock and RMS-guarded 1 mm grid snap.
- PR #65 (`fa84d04`, merge `9392202`): Stage 1A scale-safe segmentation guards, seed pre-filtering, and telemetry.
- PR #64 (`34542fd`, merge `410e774`): Step 0B raw-scan reference and structured ingest checks.
- PR #63 (`26c9b56`, merge `b484e5e`): guard `retry_free_edges` against `None` in the `local_trim` retry loop.

Universal Auto-Solid gates (RMS, ±0.05 mm share, payload, runtime, kept_as_triangles) were not measured on real scans in this cycle; W1/W2 add report-only telemetry (rep['step_features'], rep['sew_fallback_probe']) with no change to STEP output or CLI options.

- `Params.crease_denoise` default remains `"off"`.

### Shipped files

- `meshsolid/freeform.py`
- `meshsolid/local_refit.py`
- `meshsolid/meshio.py`
- `meshsolid/normalise.py`
- `meshsolid/pipeline.py`
- `meshsolid/segment.py`
- `meshsolid/sew_fallback.py`
- `meshsolid/snap.py`
- `meshsolid/solid_check.py`
- `meshsolid/step_feature_extract.py`

# MeshSolid 2.1.1

Revolve shoulder-chain and axis end-cap fix, plus the impeller surface slice already on main after 2.1.0.

- PR #60 (`7b92726`, merge `c1850bc`): `revolve_profile` bridges short gear-to-flange shoulder spans, detects CAD end caps over the axis, and keeps major shafts that a distant join had reversed. Live Windows PINION_B (`params.crease_denoise = "off"`): solid volume 196,752.61 mm³ against mesh 196,645.01 mm³ (+0.055%), axial span 277.6641 mm unchanged, `axis_caps_synthesised = 1`, `preserved_flip_count = 0`, `valid_solid = true`, `brepcheck_valid = true`. Gear gate `mid_flank.rms = 0.0134 mm`, `root.rms = 0.0178 mm`.
- PR #59 (`4c5cdce`): regularized impeller blade fit, nose-cone fillet blend, and outer-rim trailing-edge trim wired into `meshsolid/impeller.py`.
- `hybrid_export` zero-volume shell promotion guard and quarantine accounting (`input_faces == exported_faces + quarantined_faces`, `silent_drops == 0`) are unchanged from 2.1.0 (PR #57, `6bb229d`). They are not new in 2.1.1.
- PR #61 (impeller drift cap and STAGE1 hub guard) is not included.
- `Params.crease_denoise` default remains `"off"`.

### Shipped files

- `meshsolid/revolve.py`
- `meshsolid/impeller.py`

# MeshSolid 2.1.0

Stage 2 hybrid export, crease-preserving denoising, toolkit actions, and gear/pinion gating on 2.0.9. Not a release. Tag `2.1.0` and the GitHub Release stay uncreated until live Windows verification.

- PR #42 (`efc2176`): licence switched to personal non-commercial use, with `package.xml` licence metadata updated and `LICENSE` included by `scripts/pack_install_zip.py`. Tag `2.0.9` was re-pointed to `efc2176`.
- PR #43 (`36178e0`): `hybrid_export` quarantine accounting (`input_faces == exported_faces + quarantined_faces`, `silent_drops == 0`) and the R17/R18 non-sliver near-threshold diagnostic gate (`diagnostic_hybrid_only`).
- PR #44 (`2646bfa`): opt-in crease-preserving denoising. `Params.crease_denoise` default remains `"off"`, so deviation stays pinned against the raw input mesh.
- PR #45 (`cf6a6f5`): 8 typed idempotent toolkit actions (`intake_check`, `remesh_crease`, `sdf_heal`, `build_candidate`, `quarantine_region`, `tune_tol`, `hybrid_export`, `verify_solid`) and a bounded 1-2 pass critique-retry with the `prev_free_edges` early exit.
- PR #46 (`960077d`): separate gear/pinion tooth-flank and root-fillet rms/p95 gates, explicit `handoff_parametric` signalling, and `_GridInterp2` `.npz` fallback validation.
- PR #49 (`c4809d0`): Stage 3A clean CAD-to-STL bracket fixture lane (`3a-fixture-v1`) and additive `stage3a_taxonomy` failure-stage classification (`meshsolid/failure_taxonomy.py`).
- PR #50 (`df42150`): Stage 3A deterministic datum-snapped bracket builder (`meshsolid/bracket_builder.py`) with cylinder outlier rejection, fixed feature order, and deferred fillet quarantine (`silent_drops == 0`).
- PR #51 (`acb7be4`): Stage 3B impeller surface-fitting parameterization rebuild (`meshsolid/impeller_param_fit.py`) with decoupled hub/nose-cone, shared `(u, v)` passages, continuous second-derivative curvature regularization + root G1 tangency (zero post-fit smoothing), `_GridInterp2` integration, and raw-mesh zone-split `handoff_parametric` gates.
- PR #53 (`0cc4c24`): Stage 3C parametric OCC spur/helical gear solid builder (`meshsolid/gear_solid_builder.py`) with root-fillet transitions, bore/keyway cutouts, `from_parametric_handoff`, and `hybrid_export` quarantine fallback (`silent_drops == 0`).
- PR #54 (`85dd31f`): Stage 3D deterministic boolean feature stitcher (`meshsolid/boolean_feature_stitcher.py`) with canonical feature priority order, bounded fuzzy ladder (`0.0 -> 1e-4 -> 1e-3`), localized quarantine rollback, and `parametric_handoff` preservation.
- PR #55 (`eb705a1`): Stage 3E swept multi-passage impeller blade solid builder (`meshsolid/impeller_blade_sweep.py`) fusing ruled-cap `_slab_from_grids` blades onto revolved hub/shroud solids via `boolean_feature_stitcher` with localized `hybrid_export` quarantine rollback.

Live Windows verification is **pending** (not yet run): `run_210_stage2_tests.bat` on `LIGHT_BRACKET`, `STAGE3`, `x2b1941`, and `PINION_A`, including the `.bat` wall-clock vs report `seconds` timing deltas, the raw-mesh deviation check, `hybrid_export` `silent_drops == 0` on `LIGHT_BRACKET`, and `gear_gate` / `handoff_parametric` telemetry on `PINION_A`.

### Shipped files

- `meshsolid/hybrid_export.py`
- `meshsolid/crease_denoise.py`
- `meshsolid/toolkit.py`
- `meshsolid/critique_retry.py`
- `meshsolid/gear_gate.py`
- `meshsolid/failure_taxonomy.py`
- `meshsolid/bracket_builder.py`
- `meshsolid/impeller_param_fit.py`
- `meshsolid/gear_solid_builder.py`
- `meshsolid/boolean_feature_stitcher.py`
- `meshsolid/impeller_blade_sweep.py`

# MeshSolid 2.0.9

Stage 1 builder diagnostics and intake triage on 2.0.8.

- PR #37 (`97d2755`): `impeller_probe` zero-weight guard, and `hub_revolve` `_dedupe_profile_points` so a collapsed B-spline profile ends as a clean `BuilderFailed` instead of an uncaught `Standard_ConstructionError`.
- PR #38 (`7b21a2a`): PR B `cell_precheck` skip before `cell_decomposition`, diagnostic-only `_bspline_routing_diag`, and `no_piece_diag` per-piece sliver and drop-reason metrics. Existing `no_piece_diag` keys are kept.
- PR #39 (`681d7a1`): `2.0.9-choke-v1` `manifest.json` ranked choke-point bundle, compact `triage_summary`, and a non-aborting pre-B-Rep hygiene gate.

Stage 1 Windows verification on main @ `681d7a1` (25 Dec 2026):

- `bracket_cell` (`LIGHT_BRACKET.stl`, `--builder cell`): `builder_failed` (exit 4) in 94.8 s, versus 327.8 s on the Stage 0 `bracket_cell_nf` run. `cell_precheck` skipped `cell_decomposition` (3 bspline/freeform regions [3, 7, 13], 33 unique surfaces), so the 240 s cell budget was not spent. `bracket_cell.manifest.json` written; intake hygiene `clean`.
- `bracket_auto` (`LIGHT_BRACKET.stl`, `auto`): `builder_failed` (exit 4) in 236.4 s. `manifest.json` ranked `sew_build_fault` first (`tangent_contacts=28`, `free_edges=111`, `free_edge_delta=+2`, `dropped_pieces=279`, `regions_without_piece=[17, 18]`). `no_piece_diag` for R17 (area fraction 0.487) and R18 (0.478) records `below_keep_fraction` with `sliver_count: 0`. Region R3 is `guarded_bspline_saddle` under `route_feature_check`.
- `stage1` (`STAGE1.stl`, `auto`): `builder_failed` (exit 4) in 877.6 s. `_dedupe_profile_points` reported `BSplineProfileError: BSpline profile has fewer than 2 distinct points after removing points closer than 1e-07 mm`, and the run ended as `BuilderFailed` with no uncaught `Standard_ConstructionError`. Intake hygiene `quarantine_recommended` (`not_watertight`, 312 non-manifold edges, `winding_inconsistent`, 205 duplicate faces, 59 disconnected components).

`stage1` runtime: the report `seconds` field is 877.625 s. `stage_times` are `load_repair` 471.602 s, `normalise` 2.406 s, `impeller_probe` 98.621 s, and `impeller` 304.994 s (sum 877.623 s). The log has one `[impeller] start hub_revolve` and one `BuilderFailed`, then `done`. The 877.6 s is compute, mostly `load_repair` on the 3,852,832-face input (recognition later uses the 300,000-face mesh). It is not `_dedupe_profile_points` overhead and not a retry loop. The batch wrapper printed `elapsed=1337.8s` for the same process; that wall time is outside the report `stage_times` and is not broken down in the log.

Not verified on `681d7a1`: `stage3` and `x2b1941` (private Windows scans, not re-run in the Stage 1 spot-check).

### Shipped files

- `meshsolid/manifest.py`

# MeshSolid 2.0.8

Builder hardening on 2.0.7.2. Not a release.

- PR #28: impeller blade sub-step heartbeats and start lines, and a killable 300 s blade-trim cap (exit 4).
- PR #29: a builder exception or `b is None` is reported as a structured `builder_failed` (exit 4).
- PR #30: `local_trim` retry and `maker_volume` exit early when free edges do not improve, and per-region trim diagnostics (`region_trim_diag`) are saved in the report.
- PR #31: the `pruned:` line names only the files actually deleted and the categories actually kept.
- PR #32: impeller hardening (spline-fit fallback and grid capture, impeller stage limits, confident-probe clean stop in `auto`, `--tol` wiring).
- PR #33 (`da6f2d6`): synthetic basic-parts matrix (`tests/test_208_basic_parts_matrix.py`).

Stage 0 Windows matrix on main @ `da6f2d6` (24 Dec 2026):

- `orphan_check`: 0 real `meshsolid`/`occ_child` survivors after `taskkill /F /T`. The 1 listed PID was the venv launcher stub of the check script itself.
- `stage3`: ok, STEP written, rms=0.0609, p95=0.1172.
- `x2b1941`: ok, STEP written, rms=0.1056, p95=0.1520 (624.4 s).
- `pinion_a`: rejected by gate, rms=0.7444, p95=0.1412.
- `bracket` (`LIGHT_BRACKET`): early exit, `builder_failed` (exit 4) in 232.8 s.
- `cummins` (`CUMMINS_IMPELLER`): stopped by the 300 s blade-trim cap, `builder_failed` (exit 4).
- `bracket_cell_nf` (`builder=cell`, `freeform=False`): `cell_decomposition` hit its 240 s budget, `builder_failed` (exit 4). Turning `freeform` off does not rescue `cell_decomposition`.
- `stage1`: `builder_failed` (exit 4), `hub_revolve` raised `Standard_ConstructionError: BSpline curve: Knots interval values too close`.

Queued for Stage 1 (2.0.9):

- PR B: `bspline`/pre-check gating for the `cell` builder.
- `stage1` `hub_revolve` BSpline knot-interval failure.
- Non-fatal `l_bracket` `impeller_probe` `ZeroDivisionError: Weights sum to zero, can't be normalized`.

### Shipped files

Shipped files: none

# MeshSolid 2.0.7.2

Builder error fixes on 2.0.7.1. Not a release.

- PR #20: impeller recognition uses the full mesh.
- PR #21: impeller builds skip fillets. The fillet ladder is capped at 600 s. When the ladder does not finish, the pre-fillet STEP is kept and the run is `fillet_incomplete`, exit 4.
- PR #22: a Cummins hub rim crossing uses the wide retry (`t_at_r_wide`).
- PR #23 and PR #25: a watchdog timeout exits 6 on Windows and POSIX. On Windows the watchdog excludes its own process (`os.getpid()`) from the tree kill. Recogniser failures are classified as `builder_failed`, and stage limits are recorded as `stage_limit`.
- PR #24: `scripts/profile_x2b1941_207.bat` is in the install zip. `fast-simplification` is pinned to `==0.2.0`. The zip build checks the deny-list, the `### Shipped files` declaration, and prints the zip SHA-256. A CLI option diff check keeps every 2.0.7.1 option.

### Shipped files

- `scripts/profile_x2b1941_207.bat`

# MeshSolid 2.0.7.1

Honest results, on the 2.0.6 engine. Not a release.

2.0.7 was built on the 1.0.6 line and published before the 2.0.0–2.0.6 history was on main. That build is withdrawn: it does not contain the 2.0.x engine. 2.0.7.1 ports the same honest-results behaviour onto tag 2.0.6, and every 2.0.6 option still runs.

- Exit codes: 0 pass, 2 bad options, 3 gate rejected, 4 builder failed (including an approximate hull), 5 crash, 6 run cap. Cancel stays 124.
- `--run-cap` defaults to 5400 s and cannot be set higher. A shorter `--time-budget` still applies. Hitting the cap is `time_cap`, exit 6, and no solid.
- `--allow-approx` is the only way to write a convex hull. The file is `*_APPROX.step`, the verdict is LOW ACCURACY, and it never passes. Without the flag, a failed build writes no hull.
- Stage records store `start_s` and `duration_s`. Impeller post-build steps log `[impeller] <step> (<s>s)` and store the seconds on `impeller.post_build`. Fillet rows carry per-chain seconds, including the edge match behind "no matching solid edge". `detect_fillet_chains` is timed on its own.
- A Cummins splitter with no radius crossing is a named builder failure (`impeller` / `t_at_r`, exit 4). The wide retry still runs first.
- `--gears off` warns when helical teeth are on the mesh.
- The metrology verdict uses the class rms (machined 0.020, printed 0.050, organic 0.100, rough_scan 0.250). The 0.03 mm scan-noise target in the measurement spec is unchanged.
- `fast-simplification` is a dependency and is the first recognition decimator. Deviation stays on the full scan. Quadric collapse remains the fallback.
- A non-manifold edge shared by exactly three faces drops the smallest face when that makes the edge manifold. Edges that remain are listed by count and midpoint.
- `scripts/profile_x2b1941_207.bat` runs the organic impeller profile twice under the cap.

Sign-off notes carried from the 15 Dec 2026 replan:

1. Suspect the fillet ladder before the deviation passes. On x2b1941 the Stage 3 ladder took 35 min against 12 min for the classic fuse, on 129k faces. The existing fillets block has no per-chain seconds (58 chains, 0 applied, 5 reduced, 53 skipped, 0 timed out; 37 "no matching solid edge", 8 "radius not fitted", 8 "fillet would not build"). Attempts are capped at 12 s each over 4 scales, so that part is bounded at minutes. The unbounded parts were `detect_fillet_chains` on the full 1.31M-face mesh, and the edge matching behind the 37 skips. Those are timed now, including the STEP write.
2. For 2.0.9 item 4, a segmentation speed-up must not throw away tooth faces. The 22% unassigned faces on PINION_A are probably helical flanks. PINION_A must still detect 33 teeth after the speed-up. "Segmentation keeps reprocessing them" stays a hypothesis.

# MeshSolid 2.0.6

Turned parts and scan merging. Opt-in. Not a release. `auto` does not switch to turned.

- `--builder turned` takes the scan's own axial half-section, snaps lines and arcs, and revolves it. A snap that moves the section area by more than 5% is refused. A part that is not axisymmetric records `turned_error` and continues on `auto`.
- A keyway, a radial cross hole, and flats are cut only when the cut lowers deviation. `--fillets ladder` still runs on that solid.
- `python -m meshsolid merge A.stl B.stl -o merged.stl` and `--merge` register with Open3D (FPFH, RANSAC, then point-to-plane ICP) and drop overlap triangles. The inputs are not decimated. Low overlap or a missing file is a clear refusal. Open3D is optional.

Known limitations: not verified on Olly's pinion scans. `auto` does not select turned. Flats are detected only as a wide patch and are not in the passing demo. One keyway and one cross hole. A bore is not a second profile. Open3D must be installed to merge. Gate class constants are still provisional.

# MeshSolid 2.0.5

Fillets that do not fail. Opt-in. Not a release. `--fillets` defaults to `off`.

- Concave internal junctions are detected on the scan and fitted with one cylinder radius and a confidence.
- `--fillets ladder` tries each chain alone, then the successes together, then 75/50/25 percent. Each attempt has a 12 second limit. An invalid result is rolled back. The unfilleted solid is kept if nothing builds.
- The report lists fitted radius, applied radius, and status (`applied`, `reduced`, `skipped` with a reason, or `timed out`). The add-in shows one totals line.
- The ladder runs on `--builder prismatic` and on the impeller build. Leading-edge tips and balance cuts are skipped.

Known limitations: not verified on the light bracket or on Stage 3. One radius per chain. The lever hub is a cylinder, so this fitter does not recover a fillet there. The casting's concave edge does not accept a constant-radius fillet. Housing recovers 2.0 mm and the bent bracket recovers 1.5 mm on low-resolution meshes. Gate class constants are still provisional. `split_and_keep` is still a stub. `_APPROX` is still a convex hull. `--fuse-fast` is still unverified on Stage 3.

# MeshSolid 2.0.4

Prismatic auto-construct, opt-in. Not a release. `auto` is unchanged.

- `--builder prismatic` writes a build plan before any solid: direction, section heights, holes and patterns, cross holes, slanted faces, and drafts. Each step is one snapped sketch. A snap that moves the section area by more than 5% is refused. A hole, pocket, boss, cross hole, draft, or slanted face is kept only when it lowers the deviation.
- A part that is not prismatic, or a prismatic solid that cannot be built, records `prismatic_error` and continues on the existing auto path.
- `python scripts/score_demo_parts.py --families thin_walled_housing,lever,bent_sheet_bracket,casting_with_drafts` scores those parts with the prismatic builder and prints feature recall.

Known limitations: the light-bracket check (one valid solid, volume within 1%, 95% of points within ±0.1 mm) is Olly's PC run. Low-resolution demo meshes are coarser than 0.1 mm. Feature recall is on those synthetic families only. Gate class constants are still provisional. `split_and_keep` is still a stub. `_APPROX` is still a convex hull. `--fuse-fast` is still unverified on Stage 3.

# MeshSolid 2.0.3

Review fixes on 2.0.2, then an opt-in faster fuse and an approximate solid. Pre-release. 2.0.2 commit is `2d41101f` (merge of PR #7).

- Repeat-scan noise uses paired vertex differences along the normal. Point-to-triangle distance was about 25% low when both scans were noisy.
- Explicit `accept_rms` / `accept_p95` set `gate_overridden` and keep the original class limits on the report, PDF, and PNG.
- `unsupported_solid_pct` is the unbacked-solid percentage. `missing_material_pct` is the same number for this release.
- A backface ring with no width is `min(30 mm, 0.25 × outer radius)`. An explicit width is kept.
- A scan coarser than the 1.2 mm balance-cut link warns that a count of zero can miss cuts.

Known limitations:

- `split_and_keep` is currently a stub. It counts connected bodies, then follows the auto path. It does not build each body on its own or drop failures.
- `_APPROX` is a convex hull, not a scan-following surface. Verdict is LOW ACCURACY and is never a class pass.
- `--fuse-fast` is opt-in and not yet verified on Stage 3. That check needs Olly's PC run. The default fuse is unchanged.
- Gate class constants are still provisional. They are not a fit to a measured noise floor.
- p95 = 2 × rms assumes a light tail and is wrong for heavy-tailed errors. Engine and Metrology balance-cut counts can differ. A requested backface ring with no width uses min(30 mm, 0.25 × outer radius).

- `--fuse-fast` tries one parallel glue fuse, then the classic fuse. `--builder split_and_keep` is the stub above. If every builder fails, a convex-hull `<name>_APPROX.step` is written.

# MeshSolid 2.0.2

Provisional fixed gate classes, Metrology fixes, and synthetic test parts. Stage 3 fuse geometry is unchanged. Gate numbers await Olly's repeat-scan sign-off.

- Fixed classes `machined`, `printed`, `organic`, `rough_scan` in `meshsolid.accuracy.GATE_TABLE`. The auto 0.009 mm machined limit is retired. A class miss is `rejected_by_gate`; blade-scatter cannot override it. Reports include `missing_material_pct` (unbacked solid beyond the support tolerance).
- Standalone Metrology detects balance cuts without an engine report. Stats-table `rule` and `engine-limit` text wraps inside the cell. User face selections, whole-zone excludes (`--exclude-zone`), and the optional backface balance ring (`--backface-ring-mm`, default width 30 mm when `--backface-ring` is set) are each on their own line and are not in the 5 % cap. No axisymmetric back face fails with a clear message.
- `python -m meshsolid.demo_parts` and `python scripts/score_demo_parts.py` build and score eight noisy tilted families. `python -m meshsolid.scan_noise` reports single-scan σ as σ_diff / √2 and the model-error budget against 0.03 mm.

Known limitations: class limits are provisional; demo scores are not a claim about a real scanner; balance-cut detection needs point spacing under about 1.2 mm; the backface ring and whole-zone exclude need a recognised axisymmetric part.

# MeshSolid 2.0.1

Honest checks on the 2.0.0 engine. Stage 3 solid-building geometry is unchanged: the impeller fuse still uses the same booleans, and the STEP gate still uses the same deviation mask. What changed is measurement and reporting.

- **One exclusion list.** `meshsolid.exclusions` is the policy the engine and Metrology both call. Balance cuts have their own depth cap (5 mm) and total-area cap (2500 mm²), are reported on their own line, and do not count toward the general 5 % exclusion cap.
- **Hand-entered features.** Volume error % subtracts them (a design bore) from the mesh volume. The solid-to-scan support check ignores samples on those features.
- **`valid_solid`.** Exactly one closed solid that passes `BRepCheck_Analyzer`. The solid count is always logged.
- **Mesh source.** `parts.csv` has a `source` column (`scan` or `cad_export`). The declared source is authoritative. The mesh classifier only warns when it disagrees and cannot set or tighten a gate.
- **Spec v3.** New reports and scoreboard rows are tagged `spec_version = v3`. `python -m meshsolid.remeasure` re-measures an existing STEP + mesh under v3 and lists every metric that moved versus v2.
- **Fuse profile.** Each impeller fuse boolean is timed into the report. `--fuse-bench` (off by default) times OpenCASCADE parallel and glue options and discards those shapes.

# MeshSolid 2.0.0

Reliability and traceability on the 1.0.2a engine. Solid-building geometry and the gate that decides whether a STEP is written are unchanged, so a Stage 3 run still writes its STEP.

## What's new

- **End reason on every run:** `ok`, `crashed`, `cancelled`, `timed_out` or `rejected_by_gate`, including a cancel (SIGTERM) and a watchdog timeout.
- **Per-stage time limits**, shortened when the run budget is almost gone.
- **Heartbeat child process** that keeps rewriting the heartbeat file during a long stage. A thread cannot run while OpenCASCADE holds the interpreter, which is why the file used to stop moving on Test Net.
- **Large-mesh recognition.** Above about 300,000 faces, recognition uses a reduced copy. Deviation is measured on the untouched full-resolution mesh.
- **Units check** flags a mesh scaled by 25.4 or by 1000. Nothing is rescaled automatically.
- **Job folders** drop the copied mesh, the deviation PLY and the heartbeat once the run finishes. The STEP, the reports, the logs and the preview PNG stay (the Fusion review opens that PNG as soon as the run returns).
- **Gate text.** When the 1.5x blade-scatter rule keeps a solid that missed the class limit, the verdict says so (for example `5.6x over 0.009 mm`). The accept boolean, and whether the STEP is written, is the same.
- **`&` in a display name** (KK&K Stage 1) stays in the report. File names use the safe id `KKandK_Stage_1` in the add-in and the batch runner.
- **Seven report bugs:** scoreboard `Path` import, units `asarray` axis, the misleading accepted-at-5.6x line, the stalled heartbeat, `solids=None` on an impeller build, the PDF shift labelled `m`, and the PDF beyond-cap percentage that did not match the JSON.

## Known open issues

- The open issues from 1.0.2a below still apply. This release does not retune impeller or gear geometry.

# MeshSolid 1.0.2a

Bug-fix release on top of 1.0.2, from the user's 1.0.2 test runs (X2-B1941 STG1, KK&K stage 1, LS pinion).

## What's new (fixes)

- **Face classifier no longer excludes blade passages and the hub (STG1 53.8 % excluded).** 1.0.2 read the hub flow surface between the blades, which sits behind a thin back plate, as end-face features. That gave 15 "balance cuts" 24° apart (the 15 blade passages at the rim), an "unclassified ring" over 37.5 % of the scan (the hub) and two "wide depressions" on the nose. Fixes:
  - Only the true end face is classified: points in the thin axial slab at the end plane whose normals point **out** of the part through that face. Surfaces that face into the part (hub, passages, blade roots) are ignored, and the 2 mm exclusion border no longer reaches through the plate.
  - A family of patches that repeats N-fold about the axis (N = the recognised blade count, or any regular N ≥ 3) is periodic and is **never** called a balance cut. The blade count is passed from the impeller build.
  - A large uncertain region (a near-full ring, wider than 90°, or more than 5 % of the scan) is **flagged and kept inspected**, not auto-excluded.
  - Metrology re-checks conversion reports written by 1.0.2 with the same rules, so re-running Metrology on an old STG1 conversion no longer greys out the blades. It also caps end-face classifier exclusions at 5 % per region and 5 % in total; anything over the cap is flagged and kept inspected.
  - STG1 re-check on the user's data: classifier exclusion fell from 53.8 % to 0.2 % (new conversion) or 0.5 % (old 1.0.2 conversion report).
- **Stage 3 regression fixed (13 blades: rms 0.356 mm, 41.8 % excluded, no STEP on 1.0.2).** The impeller build itself was fine; 1.0.2's classifier recognised the 13 blade passages at the back face as a 13-tooth Hirth coupling and **cut it into the solid**, and excluded 13 passage "balance cuts" and a ring. An N-fold signal whose N equals the blade count (or the full-blade count of a splitter wheel) is now blading: never Hirth, never modelled, never cut. `apply_modelled` refuses such a cut from an old report too. A real coupling with another count (KK&K: 24 teeth on 16 blades) is unchanged. Box rebuild of the Stage 3 scan: 1.0.2 gave a Hirth-cut solid, gate rms 0.155 mm, 43.2 % excluded, FAIL, no STEP. 1.0.2a gives status ok, STEP written, gate rms 0.046 / p95 0.081 mm, classifier exclusion 2.6 %.
- **Prominent WARNING banner.** Total exclusion above 5 %, flagged classifier regions and alignment pose warnings are shown as a red WARNING banner at the top of the PDF, in the HTML results view and in the Fusion Metrology result message. The Metrology CLI prints them as `WARNING:` lines.
- **PDF statistics table** now always lists the spec version, rms uncapped, rms capped and the capped count / % (and the final alignment pose).
- **Alignment bounds (spec v2).** The half-pitch rotation clamp is reapplied after every `refine_on_deviation` step, so the refinement can no longer undo it and jump to a neighbouring blade. The blade / tooth count from the conversion report (or estimate) is used. The final pose (rotation about the axis, axis tilt, translation) is written to `report.json` (`stats.pose_summary`, `alignment.final_pose`) and the PDF, with a WARNING when the rotation hits the bound, the tilt is above 0.5° or the translation above 1 mm.
- **PC stays awake during a job.** On Windows, conversion and Metrology jobs call `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` and release it when the job ends, also on error. Only system sleep is blocked, so the display can still turn off. Note: the time budget is wall-clock, so before this fix any time the PC spent asleep counted against it.
- **Recogniser fall-through is explained, and slow stages are capped.** Every recogniser that falls through now writes its reason to the engine log (`[recogniser] impeller: none - ...`), not only to the report. The general method's `coaxial_refit` step is capped at 10 % of the time budget (at most 600 s) and `freeform` at 20 % (at most 1200 s); each stops cleanly with a logged reason. The KK&K run spent 37 min in coaxial_refit and timed out at 7560 s.
- **Part type Impeller no longer falls through.** The Impeller part type now sends `--impeller on`. If the impeller recogniser cannot build the part, the run fails at once with the recogniser's reason instead of spending hours in the general method. Auto still falls through as before.

## Known open issues

- **Input-class misdetection** (a rough scan labelled `cad_tessellation`, as on KK&K) is only logged, not fixed.
- **KK&K stage 1** (holdout, untuned) still needs the engine log of job 20261116-232354 to explain why the impeller recogniser rejected it.
- Tiny fragments next to the blade passages (each under 0.1 % of the scan) can still be listed as balance cuts when an old 1.0.2 conversion report is re-measured; rebuild the conversion to clear them.
- All 1.0.2 open issues below still apply.

# MeshSolid 1.0.2

What's new since 1.0.1, and the known open issues. This is the engine and Fusion add-in package built from the `measure-v1` branch.

## What's new

- **Spec v1 / v2 Metrology and the honest verdict.** One-sided signed distance from scan to solid, 0.2 mm cap, `pass_pct_v1` counting capped points as failures (legacy counting is still logged). Spec v2 alignment is bounded point-to-plane ICP on at least 500k points, with a final rigid refinement and a warning above 0.01° or 0.01 mm. The target verdict is rms ≤ 0.03 mm, at least 90 % of points within ±0.05 mm (capped points count as failures), and no more than 5 % excluded. PASS is refused above 5 % excluded. Both pass percentages are labelled with the spec version.

- **Normalise.** The `--normalise report|apply` stage stores a 4×4 scan-to-normalised transform in the conversion report.

- **Recogniser fall-through.** A recogniser that fails no longer crashes the run; control falls through to the next one.

- **Splitter recognition.** Impeller splitters are detected from ring votes plus a per-sector leading-edge family test, and the build cuts them at the splitter leading edge. Cummins-style splitter vanes are the intended case.

- **Input-class detector.** Scan, CAD tessellation and decimated / low-resolution meshes are classified, with gates loosened for rough meshes (Cummins is treated as a low-resolution class). `--accuracy` defaults to unset so a low-res tessellation is not stuck on machined gates.

- **Cummins fixes.** Blade-trim and related impeller-build fixes so a Cummins 165 run produces a valid solid (fit accuracy is still short of the target; see open issues).

- **Turned-part gate.** A turned body with a minority of milled flats and cross-holes still passes the coaxial-area gate (cut features are credited). Cell-decomposition fallback uses a 2 % volume gate, so a tiny sliver is no longer accepted as the part.

- **Face classifier and balance-cut exclusion.** Front (nose) and back (balance-plane) faces of a recognised impeller are classified adaptively: irregular or non-periodic marks (balance cuts, drill marks, a one-off back-face slot) are not modelled and are listed as named Metrology exclusions with a 2 mm sector boundary; N-fold functional couplings (Hirth, drive dogs) are recognised and reported; concentric bores, spigots and registers stay with the hub. Uncertain features are excluded and flagged. `rim_slots=auto` no longer cuts on a recognised impeller.

- **2 mm auto-exclusion (any part).** Connected scan regions more than 2 mm from the solid become named whole-region exclusions in Metrology and the conversion report. Each is listed with its area, % of points and reason; its boundary is drawn on the deviation map; the total excluded % is stored and flagged when it is over 5 %. Those points are kept out of a cheap alignment refine and the conversion gate. `--no-auto-exclude-2mm` turns it off.

- **Solid-to-scan support gate.** Flags unsupported solid area above 0.5 % (material the solid has that the scan does not back). The result is merged into the honest verdict.

## Known open issues

- **Surface ripples** on stage 1 and stage 3 impeller skins.
- **Blade fit accuracy** is still short of the 90 % within ±0.05 mm target. STG1 is about 60 % within ±0.05 mm (0.063 mm rms, FAIL).
- **Turned-part profile collapse.** A small turned part with a milled flat and cross-holes is now recognised as turned, but the revolve profile can still collapse, and the run fails honestly instead of writing a sliver.
- **KK&K build time** is long; runs have hit the local-trim budget or been incomplete on this part.
- **Hirth modelling pending.** A Hirth coupling is recognised (tooth count, included angle, radii, height) and a cutter exists, but modelling on the real KK&K stage 1 part is not confirmed and is left pending when the profile test is inconclusive.
- **Root fillets.** Variable-radius G1 root fillets (and the impeller hub boolean) are not finished.

# 1.0.x history from main (not part of the 2.0.x engine)

These entries were on `main` (1.0.3 through 1.0.6) and were missing from the 2.0.6 changelog. The 2.0.x line branched from 1.0.2a and supersedes this engine.

# MeshSolid 1.0.5

Test generator and noise limit: procedural generation of 100+ synthetic parts with nasty cases (tiny fillets, thin walls, near-tangent faces, holes in the scan); noise limit measured from a repeat scan of one impeller, deciding whether 0.03 mm is reachable; scoring on feature recall and precision, valid solid, volume error, run time and rms, written to the scoreboard.

## What's new (1.0.5)

- **Procedural generator.** A new `scripts/gen_parts.py` randomises synthetic parts into 100+ variants, with nasty cases: tiny fillets, thin walls, near-tangent faces, holes in the scan. Each part is tagged with which failure modes are present, enabling recall/precision measurement.
- **Noise limit measurement.** A new `scripts/measure_noise_limit.py` runs a given scan multiple times and computes the irreducible noise floor (mean RMS + 2*sd as a conservative bound). Flags whether the 0.03 mm target is reachable.
- **Scoring pipeline.** Parts generated by `gen_parts.py` can be run through the meshsolid pipeline; metrics recorded include feature recall/precision, valid solid rate, volume error, mean runtime, and mean RMS. Results are written to the scoreboard CSV (harness_v2.csv).
- **Done line.** One command (`python scripts/gen_parts.py && python scripts/measure_noise_limit.py ...`) scores 100+ generated parts and names the broken layer for each failure, and the repeat-scan noise figure is recorded.


# MeshSolid 1.0.6

Gates and closing the shell: fixed tolerance classes (machined, printed, organic, rough scan); shell-closing ladder implemented; bracket round 3 completed.

## What's new (1.0.6)

- **Fixed tolerance classes.** Four accuracy classes are now supported:
  - `machined` (default): rms ≤ 1.5·tol, p95 ≤ 3·tol
  - `printed`: rms ≤ 0.05 mm, p95 ≤ 0.10 mm (absolute gates)
  - `organic`: rms ≤ 0.20 mm, p95 ≤ 0.40 mm (loose, for non-prismatic / impeller parts)
  - `rough_scan`: rms ≤ 0.50 mm, p95 ≤ 1.00 mm (very loose, for hand-held scans)
  - `normalize_accuracy()` resolves the class name from user input.
  - `resolve_gates()` returns the acceptance gates (`rms_limit`, `p95_limit`, `basis`) for the given class.
  - Explicit `accept_rms` / `accept_p95` always override the class defaults.
- **Shell-closing ladder.** A four-step ladder (looser sewing → shape healing → prismatic builder → freeform fallback) that always attempts to produce a valid solid. The freeform fallback marks approximate areas in the report.
- **Bracket round 3.** Fillet only edges the scan shows as rounded; sharp corners are kept sharp; lip and floor fillets are added; the bore is snapped to a standard size.

**Done when** Stage 3 passes the machined gate, the five shell-failure jobs each give one valid solid, and the bracket passes its gate.

# MeshSolid 1.0.4

Traceability and baseline: every report tagged with spec version/hash/git_commit/run_id; one scoreboard CSV written per run; baseline re-measure of STG1, Stage 3 and pinion under spec v2; add-in fixes for decimal-comma parsing and display-mesh fallback warning.

## What's new (1.0.4)

- **Report tagging.** Every `report.json` now carries `spec_version`, `spec_hash` (from the frozen SPEC dict), `git_commit` (via `git rev-parse HEAD`), and `run_id` (ISO timestamp + short git commit). These are written at the start of every engine run so the full provenance trail is baked into each job's report.
- **Scoreboard CSV.** After each run, one row is appended to the active scoreboard (`results/harness.csv` for spec v1, `results/harness_v2.csv` for spec v2). The row contains the fields from the existing harness files plus the new provenance columns. The file is created with a header row on first write.
- **Baseline re-measure.** A new helper (`scripts/baseline_metrology.py`) re-runs Metrology on STG1, Stage 3 and the pinion under spec v2, producing a reference baseline CSV. Future releases must not score worse than these numbers on the scoreboard.
- **Add-in fixes.** Decimal-comma parsing in the add-in parameter UI; a warning when the display-mesh fallback is used (visible in the conversion report and PDF).

# MeshSolid 1.0.3

Reliability release: per-stage time limits with heartbeat, input normalisation for oversized meshes, and job-folder pruning. Every run ends with a readable reason (crashed / cancelled / watchdog-killed / timed out / gate-rejected / ok) recorded in `report.json["end_reason"]`.

## What's new (1.0.3)

- **Per-stage time limits and heartbeat.** Each named stage (segmentation, build, deviation, freeform, ...) has its own time cap, scaled from the run budget. A heartbeat file next to the report names the current stage and its last touch time, so a stuck run is detectable. The checkpoint report written at every stage still says how far the run got if the process dies.
- **Separate end reasons.** `report.json["end_reason"]` is one of: `ok`, `crashed`, `cancelled`, `watchdog_killed`, `timed_out`, `gate_rejected`. A cancelled run (SIGTERM / user cancel) writes a partial report and exits 124 without claiming success.
- **Input normalisation.** Meshes over ~300k faces are reduced with quadric edge-collapse decimation for recognition; the full mesh is kept for deviation. Scale and units are checked: a part ~1,650 mm across is flagged as potentially mm-or-inches and must be confirmed before build.
- **Job-folder pruning.** On success, intermediate files (preview PNG, deviation PLY, heartbeat) are deleted; only STEP, reports and logs are kept.

