# MeshSolid Roadmap

**Repository Baseline:** `main` @ `6bb229d` (`6bb229d2f0139b2284a2ced24863da4229328e75`)
**Pinned Stable Releases:** `2.0.9` @ `efc2176` | `2.1.0` @ `6bb229d`
**Licence:** Oliver Ross Morell — Personal, Non-Commercial (proprietary; zero GPL strings in package metadata)
**Release Cadence:** 2–3% vertical-slice PRs; stop at `[GATE]` before every merge, tag, or release; `Params.crease_denoise = "off"` by default (raw-mesh deviation pinned).

---

## Roadmap Matrix (`2.0.0` – `2.3.1`)

| Track / Version | Target Status | Rolled-In Scope & Deliverables | Exit Criteria / Verification |
| --- | --- | --- | --- |
| **Baseline (`2.0.0–2.0.9`)** | Locked | `2.0.0–2.0.3` reliability/gates/FuseProfile lineage; `2.0.9` proprietary-licensed baseline pinned at `efc2176` (`MeshSolid-2.0.9-windows.zip`, SHA-256 `0021b7e9024fff95f82182ec125514b1a44d5d796df87b404aaabac34174d17b`). | Tag/SHA integrity and `crease_denoise=off` baseline preserved. |
| **`2.1.0` Release** | **Shipped (`6bb229d`)** | `MIN_SOLID_VOLUME_MM3 = 1e-3` sliver quarantine (`silent_drops == 0`), `accepted_ok` `triage_summary` guard (PR #57), `gear_gate` live (`PINION_A` flank `0.0334 mm` / root `0.0561 mm`), Stage 2 (`hybrid_export`, `crease_denoise`, `toolkit`, `critique_retry`, `gear_gate`) + Stage 3A–3E standalone solid-builder modules (`failure_taxonomy`, `bracket_builder`, `impeller_param_fit`, `gear_solid_builder`, `boolean_feature_stitcher`, `impeller_blade_sweep`). Artifact: `MeshSolid-2.1.0-windows.zip` (`707,707` bytes, SHA-256 `f859f7bd5c9981b65e1206f39c99f9edaed06ef4e45560934f846e05e09fa415`). | Confirm `ms_210_smoke` produces no `bracket.hybrid_solids.step`; audit any remaining Fusion Generic tab delta. |
| **`2.1.1` Vanes, Surfaces & Trim** | **Next Up (~2–3% slice)** | Wire `impeller_param_fit.py` curvature-regularized B-spline fit into `meshsolid/impeller.py` (`STAGE3` vane ripples), G1/fillet nose-cone junction, `x2b1941` outer-rim TE trim parity with `STAGE3`, and curvature-ripple checks. | Closed solids with lower curvature ripples and zero `STAGE3` (`0.0502 mm`) / `x2b1941` (`0.0891 mm`) gate regressions. |
| **`2.1.2` Metrology & Bracket Recovery** | **Queued (~2–3% slice)** | Retessellated `PINION_A` round-trip rebuild + cross-mesh metrology suite (scan vs. roundtrip STEP + topology/tooth-count parity), `LIGHT_BRACKET` Coons/Gordon boundary-patch fallback for `guarded_bspline_saddle` (Region 3), torus `keep_frac` hardening near `0.5` (Regions 17 & 18) with free-edge rollback guard, and two-pass filtered metrology / nose-profile / Hirth-teeth work. | Symmetric cross-mesh residuals (`PINION_A` flank `0.0334 mm` / root `0.0561 mm` non-regressing) and zero-sliver `LIGHT_BRACKET` fallback tests. |
| **`2.2.0` Parametric Timeline & Core Audits** | Planned (3%+ post-reset) | Native editable Fusion sketches/features with rule-based fillets/chamfers, paired with explicit disposition of `2.0.4–2.0.6` items still needed (`segment.py`/`snap.py`/`build.py` fillet ladder, grooves/keyways/flats, Open3D multi-scan merging). | Feature-tree round-trip checks + explicit disposition of any skipped `2.0.x` modules. |
| **`2.3.0` Overnight Batch Runs** | Planned (3%+ post-reset) | Batch panel with per-part settings, retry ladder, wake lock, and parallel jobs over `parts.csv` / `scoreboard.py` timing deltas. | Unattended multi-part run with bounded wall-clock vs. report overhead. |
| **`2.3.1` Local API & AI Assist** | Planned (3%+ post-reset) | Localhost-only MCP server with token auth, build-plan submission, and local-LLM triage. | Auth-gated local calls with deterministic `manifest.json` / report outputs. |

---

## Cross-Cutting Tracks Rolled In

- **Front-end geometry router:** Keep the pre-check in front of builders so simple prismatic parts can route to fast script generation while freeform, worn, or multi-feature scans stay on MeshSolid with manual override.
- **Metrology refinement loop:** Carry forward operator zone tagging (`trust`, `ignore`, `fix`) with add/remove-material passes and before/after report deltas once `2.1.x` stabilizes.
- **Module-contract audit (`meshsolid/`):** Treat `meshio.py`, `segment.py`, `fit.py`, `snap.py`, `build.py`, `deviation.py`, `pipeline.py`, and `synthetic.py` as named contracts so refactors never quietly drop hole-fill limits, snap-revert guards, or `UnifySameDomain` checks.
- **Later / non-blocking:** Curvature-aligned quad remeshing where meshes remain the target, curved-skin freeform backlog, and optional external drawing generation.
- **Permanent scope boundaries:** Non-mechanical / architectural / residential extension / freeform meshes, mating fits, and un-scanned threads remain permanently outside the analytic B-Rep solver path.

---

## Concrete Build-Out Steps From Here

1. **Close `ms_210_smoke` & `2.0.4–2.0.6` inventory:** Confirm `bracket.hybrid_solids.step` is gone on `2.1.0` (`6bb229d`) and record which fillet-ladder, turned-feature, and scan-merging hooks already exist in `meshsolid/`.
2. **Cut the `2.1.1` slice (Vanes, Surface Network & Trim):** Wire `impeller_param_fit.py` curvature regularization, nose-cone G1/fillet blending, and `x2b1941` outer-rim trailing-edge trim parity into `meshsolid/impeller.py`; hold at `[GATE]`.
3. **Stand up the `2.1.2` slice (Metrology Harness & Bracket Recovery):** Lock `PINION_A` scan/roundtrip/cross-mesh fixtures alongside the `LIGHT_BRACKET` Region 3 boundary-patch fallback and `R17`/`R18` rollback guard; hold at `[GATE]`.
4. **Roll out `2.2.0` – `2.3.1` post-reset:** Execute in gated 3%+ slices with budget pacing and zero weakened assertions.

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
