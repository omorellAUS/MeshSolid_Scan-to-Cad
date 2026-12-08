# MeshSolid 2.0.6

Turned parts and scan merging. Opt-in. Not a release. `auto` does not switch to turned.

- `--builder turned` takes the scan's own axial half-section, snaps lines and arcs, and revolves it. A snap that moves the section area by more than 5% is refused. A part that is not axisymmetric records `turned_error` and continues on `auto`.
- A keyway, a radial cross hole, and flats are cut only when the cut lowers deviation. `--fillets ladder` still runs on that solid.
- `python -m meshsolid merge A.stl B.stl -o merged.stl` and `--merge` register with Open3D (FPFH, RANSAC, then point-to-plane ICP) and drop overlap triangles. The inputs are not decimated. Low overlap or a missing file is a clear refusal. Open3D is optional.

Known limitations: not verified on Olly's pinion scans. `auto` does not select turned. The 7 mm journal on the low-resolution shouldered shaft reads about 7.5 mm because the shoulder ring is coarse; a plain step without a keyway stays within 0.05 mm. Flats are detected only as a wide patch and are not in the passing demo. One keyway and one cross hole. Open3D must be installed to merge. Gate class constants are still provisional.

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

