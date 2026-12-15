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

## Change log

- 2026-12-15: 2.0.7 test commands drop --splines (the engine has no such flag) and merge with --merge B on the main CLI. Signed-off replan rev 4.
- 2026-12-09: roadmap rewritten after 2.0.6 and frozen after review rounds with Olly. Final edits: all four class limits written out, `<pinned>` used for every command after 2.0.7, family ID check added as agent step 3, 2.0.3 precondition added, Cummins added to the baseline if it runs within 45 minutes.
- 2026-12-09: pinned class defined with 10% headroom and computed offline from diagnostic baseline runs; Stage 3 baseline is the fillet-ladder run; Cummins and kk-and-k-s1 exceptions written in; 2.0.3 precondition reworded as unverified.
- 2026-12-09: diagnostic baseline runs exempted from the diagnostic-fail rule; parts without 10% headroom pinned with a flag; Cummins vane column made conditional; baseline work put first in the 2.0.7 timebox.
