# MeshSolid roadmap from 2.0.6 (frozen 2026-12-09)

## How this roadmap changes

It only changes by a replan that Olly signs off, and every change gets a dated line in the change log at the bottom. Detail finer than this document belongs in each release's architecture note, where it is checked against the real code. If a release misses its done line, stop and replan before the next release starts.

## Preconditions

- 2.0.7 starts only if the 2.0.3 `scan_noise` bias fix and the `gate_overridden` report flag are on the release branch. Both should be there from the 2.0.3 pre-release, but this is not yet verified; the 2.0.7 agent confirms they are present before any other work.

## Order before and at the start of 2.0.7

1. Olly runs the 2.0.6 PC tests (from Monday 14 Dec 2026). Hand-labelling can start in parallel once the 2.1.0 label list is published; the pinion is labelled only after `merge` is final in 2.0.7.
2. Agent step 1: confirm the 2.0.3 preconditions, then check whether p95 is signed or unsigned, before any baseline is frozen.
3. Agent step 2: land the `.gitignore` entries and the `git ls-files` test.
4. Agent step 3: check the synthetic family IDs against the generator code and fix the mapping below. The names are provisional until this step is done, because the ID list is append-only.

## Test parts

Real scans (never committed):

- `LIGHT_BRACKET.stl`
- `STAGE3.stl` (s3)
- `PINION_A.stl` and `PINION_B.stl` (x2b1872 pinion, merged)
- `x2b1941.stl`
- `kk-and-k-s1.stl` (with Hirth teeth)
- `CUMMINS_IMPELLER.stl` (KTA38, 140 mm, 8 blades and 8 splitters, rough scan)

Synthetic families (append-only IDs; names provisional until agent step 3):

| ID | Family |
|---|---|
| 0 | thin-walled housing with bosses |
| 1 | domed cover |
| 2 | lever |
| 3 | V-groove pulley |
| 4 | spur gear |
| 5 | bent sheet bracket |
| 6 | casting with draft |
| 7 | hex bolt |

IDs are never renumbered or sorted. The 2.0.5 and 2.0.6 generator parts (shouldered shaft, fillet test parts) may be appended as 8 or 9 only by a dated replan. The 90000 to 99999 held-out seed range has room for 10 families.

## Accuracy classes (from 2.0.2, all provisional until gate sign-off)

| Class | rms (mm) | p95 (mm) |
|---|---|---|
| `machined` | 0.020 | 0.040 |
| `printed` | 0.050 | 0.100 |
| `organic` | 0.100 | 0.200 |
| `rough_scan` | 0.250 | 0.500 |

## Core regression set and frozen baseline

Parts: bracket, Stage 3, merged pinion, x2b1941 and the Cummins impeller (if its 2.0.7 run finishes within 45 minutes), each run with that release's commands in its pinned class, plus all synthetic tests.

Baseline: the 2.0.7 results are frozen. Per part it stores rms, p95, absolute volume error against the scan, valid or invalid, the pinned class and the thread mode. Numbers and class are stored separately, so a gate sign-off rechecks pass or fail without re-baselining.

Exact agreement: the two seeded baseline runs must be identical at the stored precision of 6 decimals. Any difference is logged with the stage where it diverged, the thread count and whether OpenCascade parallel mode was on, and the part reruns single-threaded. If that agrees, the baseline uses single-threaded mode and the nondeterminism goes into 2.0.8 as a bug. Regression runs use the baseline's thread mode.

Pinned class: the tightest class where the part's 2.0.7 rms and p95 are both at most 90% of that class's limits. The 10% headroom is deliberate, so the regression allowance (max(5%, floor)) can never fail a part on its pinned class alone. It is computed offline from the stored numbers, checking classes from tightest to loosest until one qualifies, so no extra runs are needed. If a part passes a class outright but has 10% headroom in none, it is pinned to the tightest class it passes, recorded as "passes <class>, headroom under 10%", and flagged because its regression check will be tight. Only a part that passes no class at all is recorded as failing with no class.

From 2.1.0 on, every command uses `--accuracy <pinned>`. Exceptions: the Cummins impeller uses `<pinned>` if it was baselined and `rough_scan` otherwise; kk-and-k-s1 is not in the regression set, has no pinned class, and uses the class written in its command.

Stage 3 baseline run: the fillet-ladder run (`impeller.step`), since 2.1.1 and 2.1.2 build on it. `impeller_off` is a fillet comparison only, and `s3_fast` is compared against `s3_classic` only.

A release fails regression if any of these happen:

- a part that was valid no longer is;
- overall rms or p95 is worse than the baseline by more than max(5%, floor), where the floor is 0.001 mm for `machined` and `printed` and 0.002 mm for `organic` and `rough_scan` (the floor is deliberate: about 5% at machined levels);
- absolute volume error is worse than the baseline's by more than 0.5 percentage points (only where volume is measurable);
- a part no longer passes its pinned class.

Baseline changes (added columns such as 2.1.0's vane-only rms, and re-deriving pinned classes at gate sign-off with a before and after table) need sign-off.

## Noise-only test (diagnostic, never a pass)

With sigma as the measured single-scan noise:

- if rms <= sigma, the result is "within noise"; otherwise compare sqrt(rms^2 - sigma^2) to the class rms limit;
- p95 uses sqrt(p95^2 - (k * sigma)^2) against the class p95 limit, with k = 1.96 if p95 is of unsigned deviation and 1.645 if signed (checked in agent step 1). This assumes Gaussian noise.
- with no measured sigma the result is "noise test unavailable".

`--gate diagnostic` writes the STEP with `gate_overridden` and the original class limits, and still counts as a fail.

Exception: the 2.0.7 baseline runs use diagnostic mode only to get the numbers and a STEP. Their pass or fail comes from the offline pinned-class calculation, and their `gate_overridden` flag is ignored when later releases compare against the baseline. Later regression runs use normal gating.

## Scan-file protection (from 2.0.7)

`.gitignore` covers `*.stl`, `*.step`, `*.obj`, `*.report.json`, `results/` and the regression archive. A test runs `git ls-files` and fails on any tracked file of those types. The archive location comes from a config setting that defaults to `%LOCALAPPDATA%\meshsolid_regression`.

---

## 2.0.7: real-scan fix release

Superseded: 2.0.7 is now split into 2.0.7 to 2.0.10. See Replans, 15 Dec 2026.

Timebox: 3 hours of build-agent time. Anything unfinished moves to 2.0.8, and the release notes list what was cut. The baseline work comes first inside the cap, after the agent steps in the Order section: `--gate diagnostic`, the offline pinned-class calculator, then the baseline runs. A missing baseline blocks every later release, so fixes are what get cut, never the baseline.

Features:

- fixes for the 2.0.6 PC test failures;
- `_APPROX` gets `end_reason: approx_hull` and a visible "approximate, not to gate" label, and never passes a gate;
- `split_and_keep` is replaced if the tests hit it;
- the `--gate diagnostic` mode (needed for the baseline runs), built on the existing `gate_overridden` flag;
- scan-file protection, the p95 definition check, the family ID check and the frozen baseline;
- not blocking: the 2.0.2 gate sign-off waits for the two repeat scans.

Problems to overcome: so far everything is proven only on synthetic parts, `--fuse-fast` is unverified, the gates are provisional, and the hull fallback can pass for a real result.

Done when:

- Bracket: one valid solid; at least 95% of points within ±0.1 mm of the scan; volume within 1% of the scan's enclosed volume, with holes closed by a flat or minimal-area patch, counted only if the patched area is under 2% of the surface (otherwise reported as "not measurable").
- Stage 3 with the fillet ladder: valid, no vane ripples, sharp leading edges, no balance cut.
- Merged pinion: one valid turned solid, each diameter within 0.05 mm of a least-squares circle fit on the merged scan. `printed` is the expected class, since `machined` rms 0.020 mm sits next to the 0.03 mm noise target.
- Stage 3 fuse-fast: under 5 minutes, rms and volume within 1% of classic.
- x2b1941 and (time permitting) Cummins recorded; p95 recorded for every part.
- No `approx_hull` result passes; every part's pinned class is recorded; the baseline is frozen.

Tests (2.0.7 sets the pinned classes, so these use starting classes):

```
python -m meshsolid LIGHT_BRACKET.stl -o bracket.step --report bracket.report.json --builder prismatic --fillets ladder --impeller off --gears off --screws off --accuracy printed
python -m meshsolid STAGE3.stl -o impeller_off.step --report impeller_off.report.json --impeller on --fillets off --accuracy organic
python -m meshsolid STAGE3.stl -o impeller.step --report impeller.report.json --impeller on --fillets ladder --accuracy organic
python -m meshsolid PINION_A.stl --merge PINION_B.stl -o pinion.step --report pinion.report.json --builder turned --fillets off --impeller off --gears off --screws off --accuracy machined
python -m meshsolid STAGE3.stl -o s3_classic.step --report s3_classic.report.json --impeller on --accuracy organic
python -m meshsolid STAGE3.stl -o s3_fast.step --report s3_fast.report.json --impeller on --fuse-fast --accuracy organic
python -m meshsolid x2b1941.stl -o x2b1941.step --report x2b1941.report.json --impeller on --fillets ladder --accuracy organic
python -m meshsolid CUMMINS_IMPELLER.stl -o cummins.step --report cummins.report.json --impeller on --fillets ladder --accuracy rough_scan
```

Baseline runs add `--gate diagnostic`, so a class miss still writes a STEP for volume and metrology. The pinned class is then computed offline from the stored rms and p95 (see the pinned-class rule); the starting classes above do not limit it.

## 2.1.0: region map

Features:

- labelled regions with a confidence each: vane, splitter, hub, backface, balance ring, bore, flat, cylinder, fillet, thread, teeth, plus `unlabelled`;
- a map image in the report, and relabel or exclude in Fusion;
- each region goes to its own builder;
- the old auto path stays behind `--region-map off` until the region map matches or beats it;
- the label list and format are frozen at the start of the release.

Labels:

- Labelled in Blender, one material slot per label, exported as OBJ with Forward -Y, Up Z, triangulated faces, scale 1.0 and transforms applied.
- The import checks the bounding box against the STL and refuses axis swaps or scale mismatches (mm versus m).
- Faces are matched one-to-one by centroid within 1% of the median edge length; the import refuses if triangle counts differ or more than 0.1% of faces are unmatched; unmatched faces become `unlabelled` and are not scored.
- The repo stores only a `.npy` label array with the STL's SHA-256, triangle count, units and label-list version, loaded with `allow_pickle=False`.
- Hand-labelling bracket, Stage 3 and pinion is Olly's PC time, roughly 1 to 2 hours per part.

Done when (suggested):

- at least 90% of triangle area labelled correctly on the synthetic families and at least 85% on bracket, Stage 3 and pinion;
- balance rings and cuts always excluded, enforced in the engine;
- a relabelled region rebuilds on its own;
- vane-only rms column added for the frozen 2.0.7 Stage 3 and x2b1941 STEPs, and Cummins if baselined, stored with the label array's hash, and signed off;
- regression passes, with region map on matching or beating off.

Tests (proposed `--region-map`):

```
python -m meshsolid LIGHT_BRACKET.stl -o bracket.step --report bracket.report.json --region-map on --accuracy <pinned>
python -m meshsolid STAGE3.stl -o s3.step --report s3.report.json --region-map on --impeller on --accuracy <pinned>
python -m meshsolid pinion_merged.stl -o pinion.step --report pinion.report.json --region-map on --accuracy <pinned>
python -m meshsolid x2b1941.stl -o x2b1941.step --report x2b1941.report.json --region-map on --impeller on --accuracy <pinned>
```

## 2.1.1: smooth vanes

Features: vanes lofted from few control points, ruled where it fits; a curvature check flags any ripple; splitters built as their own feature; sharp leading edges; a fillet at every concave root.

Problems to overcome: noise becomes ripples, splitters merge into the main blades, wear gets copied.

Done when (suggested):

- zero ripple flags on Stage 3, x2b1941 and Cummins;
- vane-only rms no more than 10% above the signed-off 2.1.0 vane column (the 1.0.2a figures are history only); Cummins is held to this only if baselined, otherwise it is judged on ripple flags, blade and splitter count and passing `rough_scan`, with no vane rms comparison;
- overall metrics pass the regression rule and each part passes its pinned class;
- all 8 blades and 8 splitters found on Cummins.

Tests (proposed `--vanes smooth`):

```
python -m meshsolid STAGE3.stl -o s3.step --report s3.report.json --impeller on --vanes smooth --fillets ladder --accuracy <pinned>
python -m meshsolid x2b1941.stl -o x2b1941.step --report x2b1941.report.json --impeller on --vanes smooth --fillets ladder --accuracy <pinned>
python -m meshsolid CUMMINS_IMPELLER.stl -o cummins.step --report cummins.report.json --impeller on --vanes smooth --splitters on --accuracy <pinned, or rough_scan if not baselined>
```

## 2.1.2: metrology refine loop and Hirth teeth

Depends on a measured sigma (the 2.0.3 `scan_noise` fix plus the repeat scans). Without one, the refine loop is disabled and the report says why. The Hirth builder ships either way.

Features: deviation solids add material where undersize and remove it where oversize, only in trusted regions; stop at 0.9 x sigma, at under 2% improvement per pass, or after 3 passes; roll back any pass that makes the solid invalid or raises rms; a parametric Hirth builder.

Done when (suggested):

- rms never ends below 0.9 x sigma;
- no pass leaves an invalid solid, and excluded regions stay untouched;
- kk-and-k-s1 tooth count exact and tooth angle within 0.5 degrees of the scan fit;
- kk-and-k-s1 finishes in 30 minutes or less;
- regression passes.

Tests (proposed `--refine`, `--hirth`):

```
python -m meshsolid STAGE3.stl -o s3_ref.step --report s3_ref.report.json --impeller on --refine 3 --trust-regions vane,hub --accuracy <pinned>
python -m meshsolid kk-and-k-s1.stl -o kk.step --report kk.report.json --impeller on --hirth on --accuracy organic
```

kk-and-k-s1 uses `organic` because it is not in the regression set and has no pinned class. If it is too rough for the teeth, a cleaner Hirth scan is needed.

## 2.2.0: parametric timeline in Fusion

Features: a Fusion timeline with named sketches and features and editable driving dimensions; a JSON build spec for BuildAgentOllama covering turned, prismatic, gear and impeller parts.

Done when (suggested):

- on bracket and pinion, editing a hole diameter or shoulder length recomputes cleanly;
- the rebuilt part passes metrology against the scan in its pinned class;
- a part rebuilt from the JSON spec matches the original MeshSolid solid within 0.05 mm, measured model to model;
- regression passes.

Tests: in Fusion, run bracket and pinion with timeline output on, edit one dimension on each, then rebuild both from the spec and compare.

## 2.3.0: batch runs

Features: folder or list input, queued jobs and crash resume; 45-minute default timeout with optional per-part overrides in `batch.json` (only needed if Hirth refine passes 45 minutes); a summary CSV and the configurable archive; the core regression set as one batch command.

Done when (suggested): all six real parts run unattended, a crash on one does not stop the rest, and the CSV matches the individual reports.

Test (proposed):

```
python -m meshsolid batch parts_folder --out results --summary results/summary.csv --timeout 45m --overrides batch.json
```

## 2.3.1: MCP connector and Qwen triage

Features: an MCP connector; qwen3.5:9b triage suggesting builder, flags and exclusions; the engine validates triage output against an allowed list of flags and values; hard rules, including no balance cuts, are enforced by the engine whatever triage says.

Held-out set: at least 20 synthetic parts covering all 8 families, at least 2 each. Family k uses seeds 90000 + 1000k to 90999 + 1000k; tuning uses seeds 0 to 9999. The generator refuses held-out seeds outside held-out scoring mode, and a test checks it.

Done when (suggested):

- triage picks the right builder on at least 5 of 6 real parts and at least 90% of the held-out set;
- 100% of invalid suggestions rejected, tested with deliberately bad triage output;
- every MCP call returns a valid report or a clear error;
- regression passes.

Test (proposed):

```
python -m meshsolid triage parts_folder --model qwen3.5:9b --out triage.json
```

---

## Replans

### Replan 2026-12-09: additional features post roadmap (signed off 15 Dec 2026, amended by the 15 Dec replan)

Source: review of nine open-source CAD tools (SolidCraft, SolidCore, build123d, CadQuery, OpenSCAD, FreeCAD 26.3, FreeCAD MCP, Zoo Design Studio, Sculta). Ideas only: no code is copied, and nothing is taken from GPL projects (Sculta, OpenSCAD).

#### A. Mass properties and STEP round-trip check (2.0.7, behind the baseline)

- Queued inside the 2.0.7 timebox after all baseline work. If the cap is hit, it moves to 2.0.8. The baseline already stores validity, so a slip loses nothing the baseline needs.
- Round trip: write the STEP, re-read it, and compare validity and volume before and after. A difference is reported as export loss.
- Volume uses the baseline's existing definition: absolute volume error against the scan. "Measurable" uses the 2.0.7 bracket rule: holes closed by a flat or minimal-area patch, counted only if the patched area is under 2% of the surface, otherwise "not measurable". This is the one definition of measurable volume in the repo.
- Also reported: surface area, centre of gravity and inertia, labelled "geometric (unit density)", not physical.
- The report schema gets a version number (`report_schema`). The baseline comparison uses an explicit list of compared columns (rms, p95, volume error, valid, pinned class). New fields never enter the comparison unless a dated replan adds them.

#### B. Fillet failure diagnosis (2.0.8 by default, or 2.0.7 by trigger)

- Trigger: if at least half of the failing parts in the 2.0.7 set trace to fillet failures, counted from the 2.0.6 PC test reports of Monday 14 Dec 2026, diagnosis takes A's slot in 2.0.7 and A moves to 2.0.8. Otherwise diagnosis goes into 2.0.8. Nothing else decides this.
- Method: OCC often fails a fillet without naming the edge, so diagnosis tries edges individually and bisects groups to find every failing edge, not just the first.
- Edge order is fixed by a stable key (edge midpoint sorted by x, then y, then z in the part frame, rounded to 1e-6 mm), so repeat runs match.
- Diagnosis has its own time cap, separate from 2.0.5's 12 s per-group fillet limit: proposed 120 s per part, set in config. On hitting the cap it stops and reports "diagnosis incomplete" with the list of untested edges, and never overruns.
- Rollback rule: if any concave internal junction ends without its fillet, the result gets `end_reason: fillet_incomplete` and a visible "fillets incomplete, not to gate" label in the report and in Fusion, the same pattern as `approx_hull`. It is a hard-rule fail ("fillet every concave internal junction") and never counts as a pass. The report lists every failed edge with its stable key and the OCC error.
- Fillet order affects which edges succeed, so the diagnosis records the order it used. It does not search for a better order. That stays future work.
- Tests: a synthetic fillet test part with one deliberately unfilletable edge and one with three. Both must report every failed edge, `fillet_incomplete`, and no pass. A forced-timeout run must report "diagnosis incomplete" with the untested edges listed. Two runs must give identical edge lists.

#### C. One spec format (2.2.0, merges candidates #1 and #5)

- The 2.2.0 JSON build spec is a single format: an ordered list of the same commands the engine runs, for example `{"command": "fillet", "params": {...}}`, with one plain-text file per part, readable enough to diff in git. There is no separate command-list format, so no migration is needed.
- A failed run reports the step number, command, parameters and error, and exits non-zero.
- The spec carries `spec_version`.
- Privacy: specs hold real part dimensions. Before 2.2.0 specs are committed, confirm whether the repo is public. If it is, specs for customer parts stay out of git, like scans, or the repo goes private.

#### D. Restricted MCP mode (2.3.1, the default and only mode)

- The MCP server exposes only typed operations. There is no raw Python and no arbitrary shell.
- File access is limited to an allowlist of named project folders, set in config.
- Path checks resolve the full path first, then compare case-insensitively against the allowlist. They reject:
  - `..` traversal;
  - symlinks and junctions that point outside the allowlist;
  - UNC paths (`\\server\share`, `\\?\`, `\\.\`);
  - drive-relative paths (`D:foo`);
  - 8.3 short names (expanded with the long-path API before comparing, or rejected if they can't be expanded);
  - anything else outside the named folders.
- Tests: one explicit test per rejected path form above, plus one allowed path in each named folder.
- This adds to the existing 2.3.1 rules: the engine validates triage output and enforces the hard rules whatever triage says.

#### E. BRep sewing and repair (conditional)

- Trigger: at least two failures in the 2.0.6 PC tests trace to sewing or open-shell problems. Otherwise it is parked, and nothing goes on the roadmap.
- If triggered, it is scheduled by a later dated replan, never mid-release.
- Rules: sew at a fixed, recorded tolerance that never rises automatically. The tolerance used is written into the report and counted as deviation. Open shells are still refused, never closed silently.

#### Change log line

- 2026-12-09: additional features post roadmap added by replan: mass properties and STEP round trip in 2.0.7 behind the baseline (slips to 2.0.8 on cap); fillet diagnosis in 2.0.8, or 2.0.7 if at least half of the failing parts trace to fillets, with `fillet_incomplete` as a hard-rule fail; command-list spec merged into the 2.2.0 spec; restricted MCP mode as the 2.3.1 default with Windows path tests; sewing conditional on two or more sewing failures. Signed off by Olly on <date>.

#### Amendments from the 15 Dec replan

Checked against the 9 Dec file as written:
- Windows path cases: present (UNC, `\\?\`, `\\.\`, drive-relative, 8.3, junctions,
  symlinks, case-insensitive, one test each). No change.
- B trigger denominator: amended to "the parts that failed their done line in the 14 Dec
  2.0.6 tests, out of the 5 tested (bracket, pinion, Stage 3, x2b1941, Cummins)". Count:
  2 of 5 trace to fillets. Not triggered.
- B placement: by its own rule B would go to 2.0.8. This replan deliberately overrides
  that and puts B in 2.0.10, alongside the fillet work it diagnoses. This is an override that needs Olly's sign-off.
- 2.0.8 stub: superseded. 2.0.8 is now the hard-rule checks release in section 3.
- Privacy: the 9 Dec text only had a check. It is now a decision point with a deadline:
  before 2.2.0 starts, Olly decides "repo private" or "customer specs stay out of git".
  2.2.0 does not start without that decision.
- Export-loss threshold: the 9 Dec text had none. Now a STEP round trip fails if validity
  changes, the solid count changes, or the volume differs by more than 0.01%.
- E (sewing): 0 failures trace to sewing. Not triggered.

### Replan 2026-12-15: after the 2.0.6 PC tests (signed off 15 Dec 2026, rev 4)

Status: SIGNED OFF by Olly on 15 Dec 2026 (rev 4, with the two sign-off notes below). One sign-off covers this entry and the
amended 9 Dec "Additional features post roadmap" entry (section 6).

Rev 2 answers Olly's nine review points of 15 Dec, marked [R1] to [R9]. Rev 3 answers his
second review, marked [S1] to [S9]. Rev 4 answers his third, marked [T1] to [T6].

#### 1. Evidence snapshot (not a baseline) [R1]
These are single runs of the 2.0.6 engine on Olly's PC (RTX 3060), 14 to 15 Dec 2026.
They are evidence for this replan only. They are not a regression baseline: they are not
two-run checked, one took 9 h, and several are failures or flawed passes.

| Part | Result | Hard rules | Main cause |
|---|---|---|---|
| Light bracket (printed, prismatic) | FAIL, gate rejected after 99 s | n/a | Segmentation 64.9 s [S1]. One extrude, 2.8 deg off-axis. About 46% of the volume missing, max 25.8 mm off. Recognition good (holes 4.00 to 4.02, R1/R3, 30.00 spacing). All fillets skipped. |
| Pinion A (machined, then printed) | FAIL, convex hull, about 22 min each | n/a | Gears off (a test-script error). Turned builder refused it (not axisymmetric). Segmentation took 636 s against its 300 s stage limit (over 2x) [S1]. The build stage ran about 635 s against its 600 s limit and the revolve fallback made 0 solids. 33 helical teeth detected but not used. |
| Stage 3: classic, fast, fillets ladder | Valid, rms 0.050 and p95 0.100 (organic on numbers) | FAIL: rippled vanes, no fillets, blunt LE (r 0.795), blades short of the nose, flat nose | Fit tol 0.006 below facet sag 0.011 (likely cause of the ripple). Fuse-fast slower (1269 s against 720 s). All three outputs identical. |
| x2b1941 (organic, fillets ladder) | Valid, rms 0.090, p95 0.152; best so far | FAIL: 0 of 58 fillets, wrong nose cone. Vanes smooth. | 2.03% of the solid unsupported (max 2.28 mm). 9.0 h run, almost all in the `impeller` stage (starts 20.6 s, lasts 32,465 s). The build inside it took 1543 s (blade fuse 1458 s). About 8.6 h passes after the valid solid with no log lines [T1]. `fast_simplification` missing. |
| Cummins (rough_scan) | Named failure after 13.4 s engine time (30 s wall clock, exit 2) | n/a | Splitter impeller (8+8) found, then "no crossing" in impeller.py t_at_r. end_reason `crashed`. 8 non-manifold edges left unrepaired. |

On Cummins, both numbers in the earlier summary were right but measured different things.
The bat's 30 s is wall clock (Python start-up, imports and file pruning included). The
report's 13.4 s is engine time. The log ends with a named FAILURE line, not a traceback,
but end_reason is `crashed`. 2.0.7 makes it a proper builder failure (exit 4) with the
stage and recogniser named.

Note on timings [S1]: in 2.0.6 the report's `stage_times` records the elapsed time when each
stage *starts* (pipeline.py `_stage`). Stage durations come from the `stages` block or from
the difference between consecutive start times. Rev 2 misread the pinion's 636 s as coaxial
refit. It was segmentation.

x2b1941 8.6 h check, done 15 Dec from the existing report and log, no new run [T1]:
- Stage start times: load_repair 0.0 s, normalise 16.3 s, impeller_probe 19.2 s,
  impeller 20.6 s, done 32,485.9 s. So the `impeller` stage lasted 32,465 s (9.0 h),
  matching its own `impeller.seconds`.
- The 26 min is a duration, not a start time: `stages.build.seconds` = 1543.2 s, of which
  the blade fuse (`fuse_base_blades`) was 1457.5 s. The log prints "fused (1541.0s)
  valid=True" and then nothing until "done".
- So the gap is after the build and inside the impeller stage. In 2.0.6 that covers the
  fillet ladder (58 chains), rim slots, two deviation passes (tessellated at lin 0.01
  against the scan) and the volume and unsupported-solid checks.
- The report does carry "recognition reduction skipped (ModuleNotFoundError: No module
  named 'fast_simplification')". The whole run therefore used the full 1,312,024-face
  mesh. Recognition itself was fast (probe 1.3 s), so slow recognition is ruled out. The
  missing module can only matter if a post-build step scales with face count, such as the
  deviation passes.

Pattern: recognition mostly works. Builders ignore it, fail silently into a hull, overrun
their limits, and report passes that the geometry does not support.

#### 2. Definitions used below
- Timebox: build-agent time per release, 3 h, as in ROADMAP.md. [R3]
- Run cap: wall-clock limit for one engine run on one part, 90 min. Hitting it gives
  end_reason `time_cap`, exit 6 and no solid. [R3]
- Cap versus the 2.3.0 batch timeout [S7]: the 90 min run cap is the absolute ceiling and
  always wins. The 2.3.0 batch default of 45 min still applies to batch jobs, and a
  `batch.json` override can raise one part up to 90 min, never above. The ROADMAP rule
  "Cummins joins the baseline only if it runs within 45 minutes" is unchanged.
- PC time [S6, T5]: the 3 h timebox is agent time only. Baseline runs need Olly's PC, two
  runs of each: Stage 3 impeller ladder (35 min), classic (12 min) and fast (21 min), so
  about 136 min; pinion (22 min) 44 min; bracket (2 min) 4 min; Cummins about 1 min;
  x2b1941 between 52 min (26 min build, gap fixed) and 180 min (both runs to the cap).
  Total about 4 to 6 h, using 14 Dec times.
  These are overnight jobs, counted per release in the release notes, not in the timebox.
- Hard-rule column: every baseline row carries smooth vanes, concave junctions filleted,
  sharp LE and hub-to-nose join as pass, fail or "not checked yet". A part can pass its class on
  numbers and still fail a hard rule, and the baseline must show it. [R1]
- Hard-rule failures and regressions [S3]: until the 2.0.10 signed baseline update, a
  hard-rule fail is recorded in the column only. It does not count as a regression and does
  not fail the release's regression check, so 2.0.8 and 2.0.9 cannot fail on unchanged
  parts. From the 2.0.10 sign-off on, a part whose hard rule passed and then fails is a
  regression.
- Hard-rule fail output [S3]: the STEP is still written. The report, log and Fusion add-in
  show a visible HARD-RULE FAIL label naming the rule, the same way `fillet_incomplete`
  works today. A hard-rule fail never counts as passing a done line.

#### 3. Release order
2.0.7 to 2.0.10 replace the old 2.0.7. Everything from 2.1.0 on keeps its frozen content
and order, minus the items pulled forward here. Every release has a 3 h timebox; anything
unfinished moves to the next release and is listed in the release notes. [R7]

##### 2.0.7: honest results (3 h timebox, profiling first, then baseline)
0. Find the 8.6 h first, before any baseline run [S2, T1, T2]. Section 1 already places
   it after the build, inside the impeller stage. Item 0 does not wait for item 4:
   - Add timers and log lines around each post-build step in impeller_run.py (fillet
     ladder, rim slots, each deviation pass, volume and unsupported checks, STEP write).
     This is a small change on its own, ahead of item 4's full stage accounting.
   - Run x2b1941 twice under the 90 min cap, watched through the existing `stage_times`,
     heartbeat file and the new log lines: once as on 14 Dec, once with
     `fast-simplification` installed. Whatever step is running when a run hits the cap
     is named in the log.
   - Fix the step the logs name. If x2b1941 still hits the 90 min cap, its baseline row is
     recorded as exit 6 with no numbers. That misses the 2.0.7 done line and triggers a
     replan.
1. Baseline exactly as ROADMAP.md says: agent steps, `--gate diagnostic`, the offline
   pinned-class calculator, then two seeded runs per part on the 2.0.7 engine, frozen at
   the end of 2.0.7. Adds the hard-rule column (all "not checked yet" until 2.0.8). [R1]
2. No silent hull. A failed build exits with a named failure: stage, builder and the
   features it could not place. The convex hull is written only with `--allow-approx`.
   Even then it keeps end_reason `approx_hull`, the LOW ACCURACY label and the `_APPROX`
   file name, and it never passes. This deliberately reverses the 2.0.3 "always return a
   solid" behaviour. [R6]
3. Exit codes: 0 pass, 2 bad options, 3 gate rejected, 4 builder failed, 5 crash,
   6 run cap hit. Code 2 meant "gate rejected" in the 14 Dec runs, so the Fusion add-in
   (outcome.py), run_tests.bat and test_addin.py change in the same release, and
   test_addin.py gets one test per code. [R6]
4. Stage limits enforced and every second of a run attributed to a named stage. The report
   records each stage's start and duration, so start times cannot be misread as durations
   again [S1]. The 90 min run cap applies.
5. Cummins: the splitter "no crossing" becomes a named builder failure, then a fix if the
   timebox allows. Non-manifold edges are repaired or listed by count and location.
6. Gears off with helical teeth detected gives a warning that suggests gears auto.
7. Metrology verdict: the `rms_uncapped <= 0.03` check is replaced by the class rms
   limit. The 0.03 mm `scan_noise` noise target, the error budget and the ROADMAP note
   that machined 0.020 sits next to the 0.03 noise target all stay unchanged. Only the
   verdict check changes. [R5]
8. ROADMAP.md test commands fixed. 2.0.6 has no `--splines` CLI flag: argparse rejects it
   and cli.py has no such option, although the engine's params carry `splines: auto`
   internally. So commands drop it, and any future flag is added on purpose. Merging is
   `--merge B` on the main CLI. (`python -m meshsolid.merge_scans A B -o out` also exists
   as a separate tool.) [R8]
9. `fast-simplification` added to the install requirements.

Moved out of 2.0.7: the hard-rule gate checks (now 2.0.8) [R3]. A (mass properties and
STEP round trip) moves to 2.0.8 by default; it was only "if time" before.

Done when: the baseline is frozen as the roadmap defines it. Every test ends in a PASS or
a named failure with its own exit code, inside the 90 min cap. No `_APPROX` file is
written without `--allow-approx`. Cummins ends in a named failure or builds. x2b1941
finishes inside the cap with numbers no worse than 14 Dec, and the 8.6 h gap is explained.

##### 2.0.8: hard-rule checks, calibrated (3 h timebox) [R3]
Each check gets a numeric limit, tuned on Stage 3, x2b1941 and Cummins (if it builds)
plus the synthetic families 0 to 7 with known good and bad versions. Limits are stored
in the report and signed off before they gate anything.
- Limits are relative to each scan's facet sag (Stage 3 0.011 mm, x2b1941 0.002 mm), not
  absolute, so they transfer between scans [S5].
- Validation on held-out data [S5]: synthetic impellers with a known injected ripple,
  generated from the ROADMAP's held-out seed range and never used in tuning. Two real parts
  alone only bracket a limit; they don't validate it.
- Vane smoothness: curvature variation along the vane, relative to facet sag.
- Leading edge: an LE round larger than the LE radius measured on the scan is refused.
- Hub-to-nose join: gap measured on the solid geometry, not taken from a flag.
- Fillets: each concave junction has an applied fillet or is listed as failed.
Then A (mass properties and STEP round trip), if the timebox allows.
From this release on, hard-rule fails follow the rules in section 2 [S3].

Done when: on the held-out synthetic impellers every injected ripple fails and every clean
one passes, as do the known-good and known-bad versions of families 0 to 7. Stage 3 fails
smoothness, LE and join. x2b1941 passes smoothness. The baseline's hard-rule column is
filled in, and because that changes the baseline, Olly signs off the filled column [S9].

##### 2.0.9: recognition picks the builder (3 h timebox)
Work goes in item order [T4]. Only the item 4 speed targets (120 s and 20 s) may overflow
to 2.0.11. If any of items 1 to 3 (routing, prismatic, segmentation inside 300 s) is not done, that is a
missed done line and triggers a short replan. The gear route (item 5) may also
overflow, but PINION_A's done line then counts as missed.

1. Routing: the recognised features choose the builder. Teeth go to gear, planes and holes
   go to multi-direction prismatic, axisymmetric goes to turned. Flags still override.
   Pulled forward from 2.1.0.
2. Prismatic builder: several extrude directions, revolved and curved features (the
   bracket's half-round boss and cross bore), and the extrude direction snapped to the axis.
3. Segmentation inside its 300 s stage limit on every baseline part. It comes before the
   gear route because 2.0.7 enforces stage limits, so PINION_A would stop at segmentation.
4. Segmentation speed targets [S1, T6]: at most 120 s on PINION_A (was 636 s) and at most
   20 s on the bracket (was 64.9 s). Method: first profile segmentation on PINION_A. The
   working cause, per the pinion report, is the 22% of faces left unassigned, which
   segmentation keeps reprocessing; the fix then assigns or drops those faces early. If the
   profile shows another cause, the 120 s and 20 s targets are re-set with Olly at that
   point; the 300 s limit in item 3 does not move. Rev 2 aimed these at coaxial refit by
   mistake. The build stage also stays inside its 600 s limit on PINION_A (was about 635 s).
5. Gear route for helical pinions.

Done when: the bracket passes `printed` (95% within ±0.1 mm, volume within 1%, as ROADMAP).
PINION_A builds one valid solid with teeth and passes `printed`, which is the ROADMAP's
expected pinion class. [R7]

##### 2.0.10: impeller quality (3 h timebox)
This release is larger than 3 h [S8]. Work goes in item order. Items 1 and 2 are the
core: missing either is a missed done line and triggers a short replan [T3]. Items 3 to
5 may overflow to 2.0.11, listed in the release notes. The signed baseline update
(item 6) always runs at the end, on whatever landed.

1. Smooth vanes: the fit tolerance is never below the facet sag, plus a fairness limit.
   Pulled forward from 2.1.1.
2. Nose profile taken from the scan and a correct hub-to-nose join, on both Stage 3 and
   x2b1941.
3. Fillets actually applied at the roots and the nose, together with B (fillet diagnosis).
4. Sharp leading edges.
5. Fuse speed [S4]: this LOOSENS the roadmap target, which was the whole Stage 3
   `--fuse-fast` run under 5 min. The new targets are the blade fuse alone at most 5 min,
   and the whole Stage 3 run under 15 min. Reason: the whole run also includes load,
   segmentation, fitting and fillets, which `--fuse-fast` cannot speed up, and on 14 Dec
   the classic run alone took 12 min. Rev 2 called this "the original target, kept", which
   was wrong. If Olly does not accept the loosening, the original 5 min whole-run target
   stands and is listed as unmet.
6. Signed baseline update for Stage 3 and x2b1941 [R2]. Smoothing the vanes is expected
   to raise Stage 3's rms against the scan, because the current rms comes from vanes that
   follow the facets. Fillets and the nose profile move x2b1941's numbers. For these two
   parts only, the regression rule is replaced, just for this release, by:
   - all four hard rules pass;
   - each part still passes its pinned class;
   - every changed number is listed with its old and new values and a reason.
   Olly signs off the new rows, which then become the baseline.

Done when: Stage 3 and x2b1941 pass the vane-smoothness and hub-to-nose join checks
inside their pinned class, and the baseline update is signed off. Fillet and leading-edge
checks join the done line in whichever release lands them (2.0.10 or 2.0.11). Rev 3 let
the whole done line move with overflow, which removed the stop-and-replan rule; that is
withdrawn [T3].

##### Unchanged after that
2.1.0 region map (minus the routing, now in 2.0.9). 2.1.1 (minus smooth vanes, now in
2.0.10). 2.1.2 refine loop plus Hirth teeth. 2.2.0 Fusion timeline plus one command-list
spec (C). 2.3.0 batch runs. 2.3.1 MCP, restricted mode by default (D), plus Qwen triage.

#### 4. x2b1941 as reference [R4]
x2b1941 is the reference for accuracy numbers and vane smoothness only. It fails two hard
rules (0 of 58 fillets, wrong nose cone). Those must improve, not be preserved.
Its 2.03% unsupported solid fails the fixed 0.5% solid-to-scan check. That limit stays
fixed, not class-based: unsupported solid is invented material, and the likely source here
is the wrong nose cone (max 2.28 mm). x2b1941 is recorded as failing that check until
2.0.10 fixes the nose.

#### 5. Open items with owners [R8]
- PINION_B: Olly. The merge test is blocked until PINION_B.stl is supplied or confirmed
  not to exist. Until then the merge done line reads "blocked: no PINION_B" and does not
  count as a pass or a fail.
- Test-script fixes: the pinion uses `--gears auto`, and exit-code labels follow section 3.

#### 6. Amendments to the 9 Dec entry [R9]
Checked against the 9 Dec file as written:
- Windows path cases: present (UNC, `\\?\`, `\\.\`, drive-relative, 8.3, junctions,
  symlinks, case-insensitive, one test each). No change.
- B trigger denominator: amended to "the parts that failed their done line in the 14 Dec
  2.0.6 tests, out of the 5 tested (bracket, pinion, Stage 3, x2b1941, Cummins)". Count:
  2 of 5 trace to fillets. Not triggered.
- B placement: by its own rule B would go to 2.0.8. This replan deliberately overrides
  that and puts B in 2.0.10, alongside the fillet work it diagnoses. This is an override that needs Olly's sign-off.
- 2.0.8 stub: superseded. 2.0.8 is now the hard-rule checks release in section 3.
- Privacy: the 9 Dec text only had a check. It is now a decision point with a deadline:
  before 2.2.0 starts, Olly decides "repo private" or "customer specs stay out of git".
  2.2.0 does not start without that decision.
- Export-loss threshold: the 9 Dec text had none. Now a STEP round trip fails if validity
  changes, the solid count changes, or the volume differs by more than 0.01%.
- E (sewing): 0 failures trace to sewing. Not triggered.

#### 7. Sign-off notes (15 Dec 2026), carried into the 2.0.7 and 2.0.9 release notes
1. 2.0.7 item 0: suspect the fillet ladder before the deviation passes. Stage 3's ladder
   run took 35 min against 12 min for classic on a 129k-face mesh. Checked in the existing
   x2b1941 report: the fillets block has no per-chain seconds (totals 58 chains, 0 applied,
   5 reduced, 53 skipped, 0 timed out; 37 "no matching solid edge", 8 "radius not
   fitted", 8 "fillet would not build"). Fillet attempts are capped at 12 s each over 4
   scales, so the attempts alone are bounded at minutes. The unbounded, untimed parts are
   chain detection (`detect_fillet_chains`) on the full 1.31M-face mesh, and the edge
   matching behind the 37 "no matching solid edge" skips. These are the first suspects.
   Timers go around every post-build step, including the STEP write.
2. 2.0.9 item 4: the segmentation speed-up must not throw away tooth faces. The 22%
   unassigned faces on PINION_A are probably the helical flanks. Added to item 4's done
   line: PINION_A still detects its 33 teeth after the speed-up. "Segmentation keeps
   reprocessing them" stays a hypothesis for the profile step.
Item 0 needs a handoff (agent adds timers, Olly runs on the PC, agent fixes); waiting time
is not agent time, so the 3 h timebox holds.

#### Change log
- 15 Dec 2026: replan after the 2.0.6 tests, rev 2 after Olly's first review, rev 3 after
  his second (segmentation timing fix, 8.6 h profiling first, hard-rule regression and
  output rules, fuse target marked as loosened, scale-free calibration with held-out
  synthetic data, PC hours, cap precedence, 2.0.10 priority order, column sign-off), rev 4
  after his third (8.6 h located after the build from the existing report, profiling
  decoupled from item 4, core items in 2.0.9 and 2.0.10 can't overflow, 2.0.9 order, PC
  hours 4 to 6 h, segmentation method). Signed off by Olly on 15 Dec 2026, with two sign-off notes (section 7).

## Change log

- 2026-12-15: 2.0.7 test commands drop --splines (the engine has no such flag) and merge with --merge B on the main CLI. Signed-off replan rev 4.
- 2026-12-09: roadmap rewritten after 2.0.6 and frozen after review rounds with Olly. Final edits: all four class limits written out, `<pinned>` used for every command after 2.0.7, family ID check added as agent step 3, 2.0.3 precondition added, Cummins added to the baseline if it runs within 45 minutes.
- 2026-12-09: pinned class defined with 10% headroom and computed offline from diagnostic baseline runs; Stage 3 baseline is the fillet-ladder run; Cummins and kk-and-k-s1 exceptions written in; 2.0.3 precondition reworded as unverified.
- 2026-12-09: diagnostic baseline runs exempted from the diagnostic-fail rule; parts without 10% headroom pinned with a flag; Cummins vane column made conditional; baseline work put first in the 2.0.7 timebox.
- 2026-12-15: two replans signed off by Olly (9 Dec additional features, amended; 15 Dec post-2.0.6 tests, rev 4). 2.0.7 split into 2.0.7 to 2.0.10.
- 2026-12-24: status section added for the 24 Dec 2026 build roadmap: Stage 0 (2.0.8) marked done (tagged 2.0.8 at 7067842, release published) with the Stage 0 Windows verification results; Stage 1 (2.0.9) recorded as next / active gate, not started. Frozen sections and signed-off replans unchanged.
- 2026-12-24: 24 Dec 2026 status section updated to the replanned Stage 1 (2.0.9) to Stage 3 (2.1.x) plan: Stage 1 (2.0.9) split into PR 1 (numeric guards: stage1 hub_revolve BSpline knot-interval guard and l_bracket impeller_probe ZeroDivisionError), PR 2 (PR B routing lock: bspline / pre-check gating) and PR 3 (manifest.json choke-point bundle, compact triage summary, and pre-B-Rep hygiene gate kept in 2.0.9); crease-preserving denoising moved deliberately from 2.0.9 to 2.1.0 into Stage 2 (2.1.0); Stage 0 (2.0.8) results filled in with the full Windows matrix. Frozen sections and signed-off replans unchanged.
- 2026-12-25: 24 Dec 2026 status section synced for the 2.0.9 release: Stage 1 (2.0.9) marked DONE (PR #40 squash-merge cfceac3, tag 2.0.9, MeshSolid-2.0.9-windows.zip) with shipped items and open caveats (stage3 and x2b1941 unverified on 681d7a1 / cfceac3; stage1 .bat wall clock 1337.8 s vs report seconds 877.6 s unexplained); Stage 2 (2.1.0) marked NEXT with entry criteria (LIGHT_BRACKET solid generation deferred to 2.1.0; focus on R3 saddle/setback seam behavior and targeted below_keep_fraction checks on R17/R18). Frozen sections and signed-off replans unchanged.
- 2026-12-25: 24 Dec 2026 status section synced for Stage 2 (2.1.0) close-out prep: PR #42 (efc2176 licence switch to personal non-commercial, package.xml / pack_install_zip.py cleanup, tag 2.0.9 re-pointed to efc2176, MeshSolid-2.0.9-windows.zip 626,159 bytes, SHA-256 0021b7e9024fff95f82182ec125514b1a44d5d796df87b404aaabac34174d17b) and Stage 2 PRs #43 (36178e0), #44 (2646bfa), #45 (cf6a6f5) and #46 (960077d) recorded as merged into main; Stage 2 (2.1.0) marked CODE COMPLETE — PENDING WINDOWS VERIFICATION (LIGHT_BRACKET, STAGE3, x2b1941, PINION_A, raw-mesh deviation check, and .bat wall-clock vs report seconds delta pending before tagging 2.1.0). Frozen sections and signed-off replans unchanged.

## Build roadmap status, 24 Dec 2026 (Stage 0 done, Stage 1 next; updated 25 Dec 2026: Stage 1 done, Stage 2 code complete, pending Windows verification)

This section records the status of the 24 Dec 2026 build roadmap (Stages 0 to 3). It is a
status record only. It does not change the frozen sections or the signed-off replans above,
and any change to those still needs a replan that Olly signs off.

Sequence: STAGE 0 (2.0.8): DONE -> STAGE 1 (2.0.9): DONE -> STAGE 2 (2.1.0): CODE COMPLETE — PENDING WINDOWS VERIFICATION -> STAGE 3 (2.1.x): BACKLOG.
Active stage: Stage 2 (2.1.0) is code complete on main @ 960077d and pending live Windows verification. Stage 1 (2.0.9) is released. Tag 2.0.9 was later re-pointed by PR #42 to efc2176. The Stage 1 release record below still names the original tag commit cfceac3.
Updated 24 Dec 2026 to the replanned 2.0.9 PR stack: Stage 1 is split into PR 1 (numeric
guards), PR 2 (PR B routing lock) and PR 3 (manifest.json choke-point bundle, compact
triage summary and pre-B-Rep hygiene gate, kept in 2.0.9); crease-preserving denoising
moved deliberately from 2.0.9 to 2.1.0.

### Strategy carried over from the 24 Dec 2026 roadmap

Representation strategy: route each rebuild problem to the representation and tool best
suited to it, keeping STEP / B-Rep as the final export target.

1. Pre-repair / topology healing: SDF / voxel narrow-band level sets for topology closure
   only, never final dimensions; project recognised planes and cylinders back to raw scan points.
2. Feature-preserving surface prep: dual contouring, crease-preserving denoising, quad-dominant remesh.
3. Prismatic and turned rebuilds: parametric feature recipes (planes, cylinders, bores, bolt circles, extrusions).
4. Rotating and organic parts: curve-network / lofted skeletons and .npz grid captures (_GridInterp2).
5. Gears and pinions: measurement extraction (pitch, module, bore, tooth count), then parametric CAD recreation.
6. Hybrid / partial export: valid closed sub-solids exported alongside quarantined unstitched shells.
7. Orchestration and UI: Python core with typed contracts, strict report schemas and clean process-tree teardown (taskkill /F /T).

Choke points, each a typed pause state backed by a manifest.json evidence pack and idempotent actions:

1. Intake gate: hygiene stats; actions quarantine, remesh_crease, sdf_heal, proceed_auto.
2. Route / feature check: recognised regions and class confidence; actions route_builder, override_freeform, split_regions, handoff_parametric.
3. Sew / build fault: region_trim_diag, worst free edges, split_failed / no_kept_piece, .npz capture; actions drop_region, retry_with_tol, hybrid_export.
4. Sign-off / deviation: validity, volume, rms / p95 heatmaps; actions accept_step, handoff_parametric, reject.

### Stage 0 (2.0.8): DONE

- Tagged 2.0.8 at 706784261a34d89ee3014d89fed0dd1bc552aff0 (main after PR #34, the 2.0.8 release prep).
- GitHub release published with MeshSolid-2.0.8-windows.zip (612,467 bytes, SHA-256 461cb42db733f46158287d49bfc2cfc8ed1f0012b19bf6e91d82907db529c8c7).
- Merged foundation PRs:
  - PR #28 (BladeTrimTimeout 300 s cap)
  - PR #29 (builder_failed guard)
  - PR #30 (local_trim_retry early exit + region_trim_diag)
  - PR #31 (honest pruned: output)
  - PR #32 (impeller hardening / _GridInterp2 / --tol)
  - PR #33 (4-fixture synthetic basic-parts matrix, 39/39 passed, da6f2d6)
  - PR #34 (2.0.8 release prep)
  - PR #35 (ROADMAP.md sync)

Stage 0 Windows verification matrix (main @ da6f2d6, 24 Dec 2026, 80 min):

| Check | Result |
|---|---|
| orphan_check | PASS, 0 real meshsolid / occ_child survivors after taskkill /F /T (PID 7024 was the launcher shim) |
| bracket_cell_nf | builder_failed (exit 4), 327.8 s, 96/1,400 cells; settled PR B for 2.0.9 |
| cummins | builder_failed (exit 4), 339.7 s vs 600 s cap; PR #28 verified |
| bracket | builder_failed (exit 4), 232.8 s vs 527.1 s; PR #30 2.3x faster |
| pinion_a | rejected_by_gate (exit 3), 1,059.9 s, rms=0.7444, p95=0.1412; queued for 2.1.0 |
| stage3 | ok (exit 0), 738.9 s, stage3.step, rms=0.0609, p95=0.1172 |
| x2b1941 | ok (exit 0), 624.4 s vs 1,768.1 s, x2b1941.step, 2.8x faster, rms=0.1056, p95=0.1520 |
| stage1 | builder_failed (exit 4), 918.6 s, hub_revolve BSpline knot-interval error; queued for 2.0.9 PR 1 |

Released:

- Lightweight tag 2.0.8 (7067842) published with MeshSolid-2.0.8-windows.zip.
- Stray release-note line trimmed on the GitHub release page.

### Stage 1 (2.0.9): DONE

Released 25 Dec 2026.

- Merge SHA cfceac37043976337a98e473cf91f2f6cab2c893 (PR #40 squash-merge, the 2.0.9 release prep). PRs #37, #38 and #39 shipped the Stage 1 changes.
- Tag 2.0.9 at cfceac37043976337a98e473cf91f2f6cab2c893. GitHub release published with MeshSolid-2.0.9-windows.zip (625,494 bytes, SHA-256 c8ac4ad948060be58020f02d33640eb519b24313ac2c11ff9a0d512055996756).

Key shipped items (Windows verification on main @ 681d7a1, 25 Dec 2026):

- cell_precheck: LIGHT_BRACKET (builder="cell") skipped cell_decomposition on the pre-check (3 bspline regions [3, 7, 13]); bracket_cell 94.8 s vs 327.8 s, no 240 s cell stall.
- 2.0.9-choke-v1 manifest.json, compact triage_summary and pre-B-Rep hygiene gate (meshsolid/manifest.py). stage1 intake hygiene flagged quarantine_recommended (not_watertight, 312 non-manifold edges, winding_inconsistent, 205 duplicate faces).
- _dedupe_profile_points -> clean BuilderFailed: stage1 hub_revolve profile construction failed with BSplineProfileError instead of an uncaught OCC error. stage1 report seconds 877.6 s (load_repair 471.6 s + impeller 305.0 s + impeller_probe 98.6 s + normalise 2.4 s).
- no_piece_diag per-piece sliver/drop telemetry: R17 and R18 dropped for below_keep_fraction, sliver_count: 0.

Open caveats / 2.0.9 verification gaps:

- stage3 and x2b1941 remain unverified on 681d7a1 / cfceac3.
- stage1 .bat outer wall clock (1337.8 s) vs report seconds (877.6 s) delta still unexplained.

Original Stage 1 plan (24 Dec 2026), kept for the record:


Routing lock, numeric guards and evidence bundle, split into three PRs, one change per PR,
each stopping at its own [GATE].

**PR 1 -- Numeric guards (smallest, highest-ROI):**

- hub_revolve BSpline knot-interval guard (stage1): validate / deduplicate knot spacing before
  OCC BSpline curve construction and fail cleanly with a clear builder_failed reason.
- impeller_probe zero-weight guard (l_bracket): fix the non-fatal ZeroDivisionError
  ("Weights sum to zero, can't be normalized").
- Exit bar: targeted unit / fixture tests pass; zero regressions on test_208_basic_parts_matrix.py.

**PR 2 -- PR B routing lock:**

- Route freeform / B-spline regions via bspline / pre-check gating (not freeform=False into
  cell_decomposition), logging why cell_decomposition was skipped or capped.
- Exit bar: LIGHT_BRACKET (builder="cell") routes deterministically without burning the 240 s
  cell budget.

**PR 3 -- manifest.json choke-point bundle, hygiene intake and compact triage:**

- Emit versioned manifest.json: status, end_reason, exit_code, top region_trim_diag outliers,
  stats[sg]["grid_capture"] .npz paths, and optional viewport / deviation render paths.
- Pre-B-Rep hygiene gate [KEPT IN 2.0.9]: populate intake metrics (component count, open
  boundary edges, normal / winding consistency, self-intersection flags) directly in
  manifest.json so bad scans are flagged before expensive OCC passes.
- Compact triage summary: worst free_edges, split_failed, no_kept_piece and capture paths
  printed in the CLI / log summary.
- Low-priority docs note: optionally trim "Builder hardening on 2.0.7.2. Not a release." from
  CHANGELOG.md during 2.0.9 release prep.

### Stage 2 (2.1.0): CODE COMPLETE — PENDING WINDOWS VERIFICATION

Merged into main (not tagged as 2.1.0):

- PR #42 (`efc2176`): licence switched to personal non-commercial use; `package.xml` licence metadata and `scripts/pack_install_zip.py` updated so the install zip includes `LICENSE`. Tag `2.0.9` re-pointed to `efc2176`. Rebuilt `MeshSolid-2.0.9-windows.zip` is 626,159 bytes, SHA-256 `0021b7e9024fff95f82182ec125514b1a44d5d796df87b404aaabac34174d17b`.
- PR #43 (`36178e0`): `hybrid_export` quarantine accounting and the R17/R18 non-sliver diagnostic gate.
- PR #44 (`2646bfa`): opt-in crease-preserving denoising, default `"off"`.
- PR #45 (`cf6a6f5`): 8 typed idempotent toolkit actions and bounded 1-2 pass critique-retry.
- PR #46 (`960077d`): separate gear/pinion tooth-flank and root-fillet gates, `handoff_parametric` signalling, and `_GridInterp2` validation.

Pending before tagging `2.1.0` (live Windows results not yet in):

- `LIGHT_BRACKET`, `STAGE3`, `x2b1941`, and `PINION_A` via `run_210_stage2_tests.bat`.
- Final deviation pinned against the raw input mesh (not a denoised copy), including when crease denoising is enabled.
- `.bat` wall-clock vs report `seconds` delta (the open 1337.8 s vs 877.6 s caveat).


Entry criteria:

- LIGHT_BRACKET solid generation remains deferred to 2.1.0.
- Focus on R3 saddle/setback seam behavior (hybrid_export / handoff_parametric and targeted below_keep_fraction checks on R17/R18) rather than another blind auto sew.
- Carry the open 2.0.9 caveats above: stage3 and x2b1941 unverified on 681d7a1 / cfceac3, and the unexplained stage1 .bat wall-clock delta.

Planned Stage 2 items:


- Crease-preserving denoising [MOVED DELIBERATELY FROM 2.0.9]: smooth flat / noisy interior
  patches while locking sharp dihedral edges for brackets and blocks, gated by opt-in / intake
  hygiene flags.
- Typed, idempotent toolkit actions: intake_check, remesh_crease, sdf_heal, build_candidate,
  quarantine_region, tune_tol, hybrid_export, verify_solid.
- Gear / pinion gating (PINION_A track): separate tooth-flank / fillet rms and p95 acceptance
  gates calibrated from PINION_A, plus explicit handoff_parametric signalling when machined
  tolerances miss.
- Bounded critique-retry policy: cap retries at 1-2 targeted passes honouring the
  prev_free_edges early exit and isolating only the dominant failing region.
- Impeller fidelity pass: benchmark --tol blade rms / deviation on STAGE3 and x2b1941, and
  validate the _GridInterp2 fallback on captured .npz grids.

### Stage 3 (2.1.x): supervisor loop, batch resilience and explicit boundaries (backlog)

- LLM / CAD-UI supervisor loop: reads manifest.json and CAD-UI renders, selects one
  schema-validated toolkit action, and logs action, rationale and before / after metrics.
- Quarantine and hybrid partial export: auto-route severely damaged or non-manifold meshes to
  pre-remesh / SDF repair, and allow valid sub-solids plus quarantined unstitched shells to
  export cleanly.
- Automated Windows teardown tests: process-tree and timeout regression coverage
  (taskkill /F /T parity) for CUMMINS_IMPELLER and forced cancellation.
- Explicit scope boundaries: non-mechanical / architectural / residential extension / freeform
  meshes, mating fits and un-scanned threads stay permanently out of the analytic B-Rep solver path.
