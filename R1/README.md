# Revision 1 (R1) Code, Validation Studies, and Logs

This directory archives the technical validation studies, frozen updated acceptance/screening code, reproduction scripts, compact numerical summaries, and non-confidential verification logs generated for Revision 1 of AMM.

Tag `v0.2.0` and the top-level repository files remain unchanged as the original submission baseline.

## Contents

- `code/phase_averaged_guard/` — Frozen updated `amm` band-gap acceptance rule (three-resolution grid-phase averaging, additive phase-spread allowance, two-step span floor, decoupled finest-grid phase-noise gate, phase-spread growth veto, and per-solve band-index inertia checks) with unit tests.
- `code/screening_and_export/` — Updated `amm`/`app` manufacturing screening, connector/void/watertightness two-surface completeness checks, and unresolved-edge projection fixes with regression tests.
- `studies/` — Per-study reproduction scripts (`.py`), pre-specified analysis plans (`ANALYSIS_PLAN.md`), and compact numerical summary tables (`.json`, `.csv`) across all R1 numerical and software verification studies (`T01`–`T12`, `T14`–`T22`, `X0_1`–`X0_7`), excluding multi-GB raw FE solver checkpoints.
- `logs/` — Machine-readable verification summary (`task_outcomes.json`), archive check (`archive_check.json`), and `SHA256SUMS`.

## Licenses

Code under BSD-3-Clause; numerical summary data under CC-BY-4.0 (matching `v0.2.0`).
