# Confirmatory Analysis Plan — Task T11: Physical-Unit Scaling, Cutoff, and Similarity Verification

**Task ID:** T11 (serves Reviewer 4 Comment 1, `R4.1`)  
**Status:** Frozen pre-execution analysis plan (no confirmatory runs, conversions, or solver evaluations executed prior to freezing)  
**Target output folder (run-local only):** `work/tasks/T11/`  
**Software under test:** Released `amm` v0.2.0 (`C:/AI/AgenticMetamaterials/amm/`, read-only; no parent-repository files modified)

---

## 1. Research Questions

This confirmatory study tests three specific, non-overlapping questions addressing Reviewer 4 Comment 1 (`R4.1`):

1. **Q1 — Physical-unit scale equivalence (kHz vs. Hz):**  
   On the original nominal PA12 mount geometry and nominal PA12 material, does the released `amm` v0.2.0 workflow map the baseline 20 mm, 11.50–14.95 kHz request and the geometrically scaled ($\lambda = 100$) 2 m, 115.0–149.5 Hz request to matched normalized targets, analytic-bounds verdicts, atlas rankings, and numerical certificate verdicts, with all resolved physical band-gap edges scaling by a factor of $100$ within numerical tolerance?
2. **Q2 — Separation of request conversion, analytic bounds, numerical cutoff admissibility, and certificate verdict:**  
   At $a = 20\text{ mm}$ on the same PA12 mount geometry and material, does the pipeline cleanly separate:
   - zero and malformed gap intervals (rejected at input validation and refuted by analytic bound `W1` as `PROVEN_INFEASIBLE`),
   - positive well-ordered intervals at or below the Bloch checker's positive rigid-mode cutoff $f^*_{\text{lo}} \le \texttt{zero\_tol\_f} = 0.001$ (accepted as valid requests and `NOT_REFUTED` by analytic bounds, yet numerically ineligible at `bloch.certify_gap` entry and failing closed to `undetermined` without executing Bloch inertia counts), and
   - positive well-ordered intervals strictly above the cutoff $f^*_{\text{lo}} > 0.001$ (numerically eligible for Bloch inertia-count evaluation, yet **not** accepted as a complete band gap when modes occupy the claimed interval)?
   In addition, does an exact normalized equality control (`f_lo = 0.001`, unit `"f*"`) disambiguate any IEEE-754 binary64 floating-point round-trip shift arising when `0.0010` is converted to Hz and normalized back to $f^*$?
3. **Q3 — Dimensional similarity scaling and physical-scope boundaries:**  
   For a geometrically similar $6 \times 6 \times 6$ PA12 mount block under corresponding axial bonded-rigid-plate boundary conditions (fixed bottom plate, uniform axial displacement on rigid top plate, traction-free lateral faces, small-strain linear elasticity), how do band-gap frequency, homogenized effective moduli, whole-block axial stiffness, deflection, and mass scale with length ratio $\lambda = a / a_0$, and which non-scaling engineering factors (outer envelope, mass, self-weight stress, frequency-dependent polymer viscoelasticity/damping, and fixed manufacturing limits) prevent interpreting the 2 m Hz scale-equivalence demonstration as a compact low-frequency device?

---

## 2. Data, Baseline Specification, and Split Roles

### 2.1 Development / Baseline Material (Inspected Read-Only to Fix Protocol)

The following submitted materials were inspected solely to pin the exact baseline geometry, material properties, software contract, and reference methodology:

- **Submitted manuscript and review:** `input/manuscript/body.tex`, `input/manuscript/results.tex`, `input/manuscript/supp_body.tex`, and `input/reviews/reviews/ADES-D-26-02857-reviews.txt` (Reviewer 4 Comment 1).
- **Original nominal PA12 mount specification** (from `results/verification/v6/case1/config_design.json` and `supp_body.tex` Table S4):
  - **Design:** `family = "resonator"`, `kind = "cube_bars"`, `params = {"c": 0.592174, "w": 0.151304}` (bar width $w = 0.151304a$, spanning $6.05216 \ge 3$ voxels at $n = 40$, so the `FEATURE_MIN_VOXELS = 3.0` check passes on both static and Bloch blocks).
  - **Material:** `"PA12"` from `amm.units.MATERIALS["PA12"]`: $E_s = 1.70 \times 10^9\text{ Pa}$, $\nu_s = 0.39$, $\rho_s = 1010.0\text{ kg/m}^3$, shear-wave speed $c_t = \sqrt{E_s / [2(1+\nu_s)\rho_s]}$.
  - **Baseline physical request ($S_{20\text{mm}}$):** $a_0 = 20\text{ mm}$ (`[20.0, "mm"]`), $E_{100,\min} = 60.0\text{ MPa}$, complete band gap over $11.50$--$14.95\text{ kHz}$ (also checked against `11500.0`--`14950.0 Hz` as stored in `config_design.json`).
  - **Baseline macro block:** $6 \times 6 \times 6$ cell array ($N = 6$ per axis) under bonded rigid end plates and traction-free lateral faces (`scripts/verify/v6/macro.py` and `scripts/verify/v6/finite_fe.py`), load $W = 1.8\text{ kN}$, deflection limit $\delta_{\max} = 0.25\text{ mm}$ ($k_{\text{req}} = 7.2\text{ kN/mm}$).
- **Released `amm` v0.2.0 code contract (read-only):** `amm/units.py`, `amm/bounds.py`, `amm/bloch.py`, `amm/certify.py`, `amm/tools.py`, `amm/outcomes.py`, `amm/data.py`, confirming:
  - Unit normalization: $f^* = f a / c_t$, $E^* = E / E_s$.
  - Input validation (`Session.set_target`): requires `0 < gap.f_lo < gap.f_hi`; rejects non-positive or non-increasing intervals with a `ToolError` and records `W1` `bound_violation` evidence.
  - Analytic bounds (`amm.bounds.check`): rule `W1` refutes (`PROVEN_INFEASIBLE`) `f_lo <= 0` and/or `f_hi <= f_lo`, with no positive lower cutoff.
  - Numerical Bloch admissibility (`amm.bloch.certify_gap`): enforces strict inequality `f_hi > f_lo > zero_tol_f` with default `zero_tol_f = 1e-3` (the $\Gamma$-point rigid-mode guard threshold requiring exactly 3 modes below $f^* = 0.001$), raising `ValueError("need f_hi > f_lo > zero_tol_f")` otherwise.
  - Fail-closed certificate wrapper (`amm.certify._bloch_block` / `certify.certify`): catches `ValueError` from `bloch.certify_gap` and returns `passed = False`, `verdict = "undetermined"`, `reason = "solver error: need f_hi > f_lo > zero_tol_f"` with zero counted Bloch resolutions.

### 2.2 Sealed Confirmatory Splits (Unopened and Uncomputed Until Plan Freeze)

**Zero confirmatory computations, unit conversions, round-trip checks, bounds calls, Bloch solves, certificates, or macro-block FE solves have been executed prior to freezing this document.** All three confirmatory splits remain sealed until this plan's hash is recorded:

- **Split A — Scale-Equivalence Pair (2 full sessions + 1 unit-label conversion check):**
  - `A1_20mm_kHz`: PA12, $a = 20.0\text{ mm}$, $E_{100,\min} = 60.0\text{ MPa}$, complete gap `[11.50, 14.95]` `"kHz"`, full Profile C session (`set_material`, `set_constraints`, `set_target`, `check_bounds`, `atlas_suggest`, `certify` on `cube_bars(0.592174, 0.151304)`).
  - `A2_2m_Hz`: PA12, $a = 2.0\text{ m}$ ($\lambda = 100$), $E_{100,\min} = 60.0\text{ MPa}$, complete gap `[115.0, 149.5]` `"Hz"`, identical Profile C session and design.
  - `A1b_20mm_Hz_parity`: Conversion-only parity check of `[11500.0, 14950.0]` `"Hz"` at `20.0 mm` against `A1_20mm_kHz` (`[11.50, 14.95]` `"kHz"`) to confirm unit-prefix equivalence with the submitted `config_design.json`.

- **Split B — Cutoff, Floating-Point Round-Trip, and Bounds-Control Matrix (8 cases at $a = 20.0\text{ mm}$, PA12, `cube_bars(0.592174, 0.151304)`, $E_{100,\min} = 60.0\text{ MPa}$):**  
  Fix the nominal normalized upper endpoint at $f^*_{\text{hi,nom}} = 0.0020$ (strictly above all tested lower endpoints and inside the low-Hz acoustic regime at $a = 20\text{ mm}$, $\approx 77.8\text{ Hz}$). Generate physical Hz inputs in full IEEE-754 binary64 precision via $f_{\text{Hz}}(f^*) = f^* \cdot c_t(\text{PA12}) / a$ with $a = 0.02\text{ m}$ (no manual decimal rounding):
  1. `B1_pos_0009_Hz`: Hz input generated from $f^*_{\text{lo,nom}} = 0.0009$, $f^*_{\text{hi,nom}} = 0.0020$.
  2. `B2_pos_0010_Hz`: Hz input generated from $f^*_{\text{lo,nom}} = 0.0010$, $f^*_{\text{hi,nom}} = 0.0020$ (floating-point round-trip test at the exact cutoff).
  3. `B3_pos_0011_Hz`: Hz input generated from $f^*_{\text{lo,nom}} = 0.0011$, $f^*_{\text{hi,nom}} = 0.0020$.
  4. `B4_exact_0010_fstar`: Exact normalized equality control `f_lo = 0.001`, `f_hi = 0.002`, `unit = "f*"` (bypasses Hz conversion so $f^*_{\text{lo,actual}} \equiv 0.001$ identically).
  5. `B5_zero_Hz`: Bounds control `f_lo = 0.0` Hz, `f_hi = f_Hz(0.0020)` Hz.
  6. `B6_neg_Hz`: Malformed control (negative lower endpoint) `f_lo = -f_Hz(0.0010)` Hz, `f_hi = f_Hz(0.0020)` Hz.
  7. `B7_equal_Hz`: Malformed control (degenerate equal-endpoint interval, both above cutoff) `f_lo = f_Hz(0.0020)` Hz, `f_hi = f_Hz(0.0020)` Hz.
  8. `B8_reversed_Hz`: Malformed control (reversed interval, both endpoints above cutoff) `f_lo = f_Hz(0.0020)` Hz, `f_hi = f_Hz(0.0011)` Hz.

- **Split C — Geometrically Similar $6 \times 6 \times 6$ Block Scaling Verification:**  
  Using the fresh Split A guarded static certificates (`A1_20mm_kHz` and `A2_2m_Hz`), evaluate the homogenized $6 \times 6 \times 6$ block axial stiffness ($m = 8$ `hex8i` elements per cell edge, both guarded $\nu_{100}$ bounds, taking the less stiff bound, via a read-only import of `finite_fe.py`), uniaxial stiffness estimate $6 E_{100} a$, axial deflection under fixed $1.8\text{ kN}$ load and under fixed nominal stress $\sigma_0 = W / A_0$, single-cell mass $\phi \rho_s a^3$, $6 \times 6 \times 6$ block mass $216 \phi \rho_s a^3$ (reported with guarded density bounds and extrapolated density), and envelope dimensions ($H = 6a$, $A = 36a^2$, $V = 216a^3$).

---

## 3. Endpoints, Targets, and Prespecified Thresholds

### 3.1 Primary Endpoints (Confirmatory Acceptance Gates)

| ID | Endpoint | Prespecified Target / Pass Criterion |
|---|---|---|
| **E1** | **Scale-equivalent target normalization (`A1` vs. `A2`)** | Normalized targets (`E100_min`, `gap.f_lo`, `gap.f_hi`) agree to $|\Delta x^*| \le 10^{-15}$ (relative difference $\le 10^{-14}$). Same tolerance for `A1_20mm_kHz` vs. `A1b_20mm_Hz_parity`. |
| **E2** | **Scale-equivalent decision & solver agreement (`A1` vs. `A2`)** | Exact match on: `check_bounds` (`bounds_verdict`, `violated`, `atlas.verdict`, `verdict`), `atlas_suggest` top-5 candidate order, `certify` static verdict & rung, Bloch verdict, overall certificate `verdict` (`certified`), `outcome` (`certified_candidate`), and `as_built` pass/fail booleans. All normalized guarded static bounds (`E100`, `G`, `bulk`, `density`, `nu100`) and normalized Bloch edges ($n = 20, 30, 40$, phases $0.25, 0.5$, extrapolated edges, and `safe_interval` $[s_{\text{lo}}^*, s_{\text{hi}}^*]$) agree within relative tolerance $10^{-12}$. |
| **E3** | **Physical gap-edge scaling ratio (`A1` vs. `A2`)** | For every resolved gap edge (safe lower edge, safe upper edge, per-resolution edges $n=20, 30, 40$, and extrapolated edges) converted to physical Hz via $f = f^* c_t / a$, the ratio $R_f = f_{20\text{mm}} / f_{2\text{m}}$ satisfies $|R_f - 100| / 100 \le 10^{-12}$. |
| **E4** | **Distinctness of zero & malformed controls (`B5`–`B8`) from positive cutoff ineligibility (`B1`, `B4`, and `B2` if $f^*_{\text{lo,actual}} \le 0.001$)** | Every case in `B5`–`B8` is: (i) rejected at `Session.set_target` (`ok = False`) with `ToolError`, and (ii) classified by `amm.bounds.check_request` as `PROVEN_INFEASIBLE` with violated bound `"W1"` (`f_lo <= 0` for `B5`, `B6`; `f_hi <= f_lo` for `B7`, `B8`). Every positive well-ordered case (`B1`–`B4`) is: (i) accepted at `Session.set_target` (`ok = True`), and (ii) classified by `amm.bounds.check_request` and `Session.check_bounds` as `bounds_verdict = "NOT_REFUTED"`, `violated = []`. |
| **E5** | **Strict cutoff boundary, round-trip disambiguation, and non-acceptance of eligible acoustic-band intervals (`B1`–`B4`)** | Record exact float64 `f_lo_actual`, `f_hi_actual`, and $\Delta_{\text{cut}} = f^*_{\text{lo,actual}} - 0.001$ (in absolute units and IEEE-754 ULPs) for all four cases. Required stage-by-stage outcomes:<br>- **`B1_pos_0009_Hz`** ($f^*_{\text{lo,actual}} < 0.001$): numerically **ineligible** (`bloch.certify_gap` raises `ValueError("need f_hi > f_lo > zero_tol_f")`; 0 Bloch resolutions counted; `bloch_block` and `Session.certify` return `passed = False`, `verdict = "undetermined"`, `safe_interval = None`, `reason` containing `need f_hi > f_lo > zero_tol_f`).<br>- **`B4_exact_0010_fstar`** ($f^*_{\text{lo,actual}} \equiv 0.001$, $\Delta_{\text{cut}} = 0$): numerically **ineligible** with the exact same `ValueError` and fail-closed `undetermined` outcome as `B1`, establishing the strict boundary $f^*_{\text{lo}} > 0.001$.<br>- **`B2_pos_0010_Hz`** (prespecified branch on observed $\Delta_{\text{cut}}$ without peeking):<br>&nbsp;&nbsp;• If $f^*_{\text{lo,actual}} \le 0.001$: must match `B1`/`B4` (numerically **ineligible**, `ValueError`, 0 counted Bloch resolutions, fail-closed `undetermined`).<br>&nbsp;&nbsp;• If $f^*_{\text{lo,actual}} > 0.001$ (IEEE-754 upward round-trip): must be numerically **eligible** (no `ValueError`; inertia counts executed at $n=20$ and $n=30$; count failures at both resolutions; `passed = False`, `verdict = "undetermined"`, `evidence = "against"`, `safe_interval = None` — **not** `"certified"`), while `B4` remains ineligible, explicitly disambiguating floating-point round trip.<br>- **`B3_pos_0011_Hz`** ($f^*_{\text{lo,actual}} > 0.001$): numerically **eligible** (no `ValueError`; inertia counts executed at $n=20$ and $n=30$ over all 37 wave vectors; count failures at both resolutions; `passed = False`, `verdict = "undetermined"`, `evidence = "against"`, `safe_interval = None` — **not** `"certified"`), proving above-cutoff eligibility is not gap acceptance. |
| **E6** | **Geometrically similar $6 \times 6 \times 6$ block scaling table (Split C)** | All four required physical scalings verified analytically and numerically at $\lambda = a_2 / a_1 = 100$: (i) frequency $f \propto \lambda^{-1}$ (ratio $10^{-2}$), (ii) homogenized effective moduli $E_{100}, G, K$ and $\nu_{100}, \phi \propto \lambda^0$ (ratio $1$), (iii) whole-block axial stiffness $k_{\text{block}} = k^* E_s a \propto \lambda^1$ (ratio $100$ within relative tolerance $10^{-12}$ in both 3D homogenized FE at $m=8$ and uniaxial estimate), and (iv) cell and whole-block mass $M \propto \lambda^3$ (ratio $10^6$ within relative tolerance $10^{-12}$). Fixed similarity assumptions and non-scaling constraints (12 m cube envelope, multi-hundred-ton mass, $\lambda^1$ self-weight stress, PA12 viscoelastic damping/frequency dependence, fixed SLS fabrication feature/offset limits) are explicitly tabulated so no compact low-frequency device claim is made. |

### 3.2 Secondary / Diagnostic Endpoints (Recorded Without Altering Primary Verdict Rules)

- **S1 — Parity with submitted V5 mount certificate:** Compare `A1_20mm_kHz` normalized guarded static bounds and Bloch safe interval against the archived V5 record (`results/verification/v6/case1/session_design/summary.json`) to verify reproducibility of the published 20 mm mount baseline.
- **S2 — Atlas verdict vs. analytic-bounds verdict separation in Split B:** Record `Session.check_bounds()["atlas"]["verdict"]` alongside `bounds_verdict` for `B1`–`B4`, verifying that any atlas `NOT_FOUND_IN_FAMILIES` estimate is kept strictly distinct from analytic `PROVEN_INFEASIBLE` and from the Bloch numerical cutoff.
- **S3 — Static-block consistency in Split B:** Verify that `static` block certification (`E100_min = 60.0 MPa`, rung `(32, 48, 64)`) passes identically across `B1`–`B4`, confirming that every non-certification in `B1`–`B4` originates solely from the Bloch gap block.
- **S4 — Physical-scale sensitivity of `as_built` offset:** Record the physical surface offset $0.01a$ ($0.2\text{ mm}$ at $20\text{ mm}$ vs. $20\text{ mm}$ at $2\text{ m}$) to document that `as_built` scales geometrically rather than holding a fixed manufacturing tolerance.

---

## 4. Exact Execution Procedure

### 4.1 Environment and Isolation

1. **Interpreter:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` invoked strictly with `-B` and `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=C:/AI/AgenticMetamaterials`, and `AMM_DATA_DIR=C:/AI/AgenticMetamaterials/results/atlas` (read-only).
2. **Workspace isolation:** Every script, session directory, checkpoint JSON, log, summary table, and `FOR_WRITER.md` is written exclusively inside `work/tasks/T11/`. Never write, modify, or delete any file in `C:/AI/AgenticMetamaterials/amm/`, `results/`, `scripts/`, `input/`, or `revision/`.
3. **Single-GPU discipline:** Run sequentially (one GPU/CPU job at a time) on the single RTX 4090 workstation.
4. **Incremental checkpointing:** Save each completed sub-run immediately to `work/tasks/T11/checkpoints/<case_id>.json` so partial progress is resumable without re-running completed solves.

### 4.2 Step-by-Step Protocol

1. **Script `work/tasks/T11/run_t11.py`:**
   - **Step 1 (Split A — Scale equivalence):**
     - Run `A1b_20mm_Hz_parity` through `amm.units.normalize` and record normalized targets for `[11500.0, 14950.0]` Hz at `20.0 mm`.
     - For each of `A1_20mm_kHz` (`20.0 mm`, `[11.50, 14.95] kHz`) and `A2_2m_Hz` (`2.0 m`, `[115.0, 149.5] Hz`):
       - Initialize `amm.tools.Session(root=work/tasks/T11/sessions/<case_id>, profile="C")`.
       - Execute in order: `set_material(name="PA12")`, `set_constraints(cell_size=..., cell_size_unit=...)`, `set_target(E100_min={"value": 60.0, "unit": "MPa"}, gap={"f_lo": ..., "f_hi": ..., "unit": ...}, gap_type="complete")`, `check_bounds()`, `atlas_suggest(top=5)`, `certify(design={"kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}})`.
       - Read the full certificate JSON written under `<session>/certificates/` and compute physical frequencies for all resolved edges (`n=20, 30, 40`, phases, extrapolated, and `safe_interval`) via `amm.units.to_physical` and `f* * c_t / a`.
       - Save checkpoint JSON; compute exact differences and physical ratios between `A1` and `A2`.
   - **Step 2 (Split B — Cutoff, round-trip, and bounds controls):**
     - Compute `c_t_pa12 = amm.units.c_t(amm.units.MATERIALS["PA12"])` and `a = 0.02`.
     - Construct the 8 prespecified inputs `B1`–`B8` in full IEEE-754 float64 precision (`f_Hz = f_star_nom * c_t_pa12 / a`, plus exact `"f*"` for `B4` and `0.0` for `B5`).
     - For EVERY case `B1`–`B8`, trace all four stages independently and record in a single structured record:
       1. **Stage 1 (Request conversion & input validation):**
          - Direct `amm.units.normalize(req)` $\to$ exact `f_lo_actual`, `f_hi_actual`, `repr`, float64 `.hex()`, `f_lo_actual - 0.001`, ULP distance from `0.001` via `math.ulp` / `math.nextafter` step count, and boolean predicates `f_lo_actual > 0`, `f_hi_actual > f_lo_actual`, `f_lo_actual > 0.001`.
          - Fresh `Session(root=work/tasks/T11/sessions/<case_id>, profile="C")` calling `set_material("PA12")`, `set_constraints(cell_size=20.0, cell_size_unit="mm")`, and `set_target(E100_min={"value": 60.0, "unit": "MPa"}, gap=..., gap_type="complete")` $\to$ record `ok`, `error`, `normalized`, and any recorded `Session.evidence` entries (`W1`).
       2. **Stage 2 (Analytic bounds):**
          - Direct `amm.bounds.check_request(req)` $\to$ record `verdict`, `violated` (bound IDs and statements), `advisory`, `targets`.
          - For cases accepted by `set_target` (`B1`–`B4`): `Session.call("check_bounds")` $\to$ record `bounds_verdict`, `violated`, `atlas.verdict`, and top-level `verdict` separately.
       3. **Stage 3 (Numerical admissibility — Bloch checker directly):**
          - Build the `cube_bars(0.592174, 0.151304)` meshes at `n = 20, 30` (reused read-only across `B1`–`B8` so geometry/mesh assembly is identical) and call `amm.bloch.certify_gap(meshes, f_lo_actual, f_hi_actual, n_path=4, n_interior=10)` (with default `zero_tol_f = 1e-3`) inside a `try/except ValueError` block $\to$ record `admissible` (`True`/`False`), exception type and exact message if raised, or else `passed`, `claim.below_band`, per-resolution `n_failures`, `passed`, `numerically_sane`, and `convergence` presence.
          - Also call `amm.certify.bloch_block(spec, norm["gap"], nu=0.39)` directly $\to$ record `passed`, `reason`, `verdict`, `feature`, `resolutions` keys present.
       4. **Stage 4 (Full certificate verdict via tool contract):**
          - For cases accepted by `set_target` (`B1`–`B4`): call `Session.call("certify", {"design": ...})` $\to$ record `ok`, top-level `verdict`, `outcome`, `static.verdict`, `gap.verdict`, `gap.safe_interval`, and `resolutions` present in the written full certificate JSON. (For `B5`–`B8`, `set_target` rejected the gap target, so record `not_reached_blocked_at_set_target` and separately note the direct Stage 3 outcome.)
     - Save each case's checkpoint JSON immediately after completion.
   - **Step 3 (Split C — Geometrically similar $6 \times 6 \times 6$ block scaling):**
     - Import `finite_fe` read-only (`sys.path` to `C:/AI/AgenticMetamaterials/scripts/verify/v6`, with `-B`) and, using the fresh Split A guarded static bounds (`E100_lower`, `G_lower`, `nu100_bounds`) from `A1_20mm_kHz` and `A2_2m_Hz`, solve `homogenized_block(cubic_C(E_lo, nu_bound, G_lo), tiles=(6, 6, 6), m=8)` for both `nu_lower` and `nu_upper` and select the lower-stiffness bound (matching `macro.py`).
     - Compute physical whole-block stiffness $k_{\text{block}} = k^* E_s a$, uniaxial estimate $k_{\text{uniax}} = E_{100,\text{lo}} A / H = 6 E_{100,\text{lo}} a$, deflection at fixed load $1.8\text{ kN}$ and at fixed nominal stress $\sigma_0 = 1800 / (0.12^2)\text{ Pa}$, single-cell mass $\phi \rho_s a^3$, $6 \times 6 \times 6$ block mass $216 \phi \rho_s a^3$ (for guarded lower/upper and extrapolated $\phi$), outer envelope dimensions, and self-weight stress scale $\rho_s g H$ (with $g = 9.80665\text{ m/s}^2$).
     - Verify exact scaling ratios ($10^{-2}$, $1$, $10^2$, $10^6$) against prespecified tolerance $10^{-12}$.
2. **Outputs to generate during execution:**
   - `work/tasks/T11/checkpoints/*.json` (per-case checkpoints)
   - `work/tasks/T11/t11_results.json` (complete machine-readable record with all exact float64 values, stage traces, comparisons, and pass/fail gate checks)
   - `work/tasks/T11/t11_summary.md` (human-readable verification tables and diagnostics)
   - `work/tasks/T11/FOR_WRITER.md` (manuscript/supplement/response facts and exact numbers with source file paths, adhering to all house rules: no lab-report metadata, no compact low-Hz device claim).

---

## 5. Stopping Rule

- Execution consists of a **fixed, bounded set of runs**: 2 full sessions + 1 conversion check in Split A, 8 traced cases (4 full sessions + 4 input-rejected controls, all 8 with direct conversion/bounds/Bloch-entry traces) in Split B, and 2 homogenized $6 \times 6 \times 6$ macro-block solves in Split C.
- **No adaptive changes** to the design geometry, material properties, fixed upper endpoint ($f^*_{\text{hi,nom}} = 0.0020$), cutoff threshold (`zero_tol_f = 1e-3`), solver parameters, or acceptance tolerances are permitted after freezing this plan.
- **Early stop / failure handling:** If any run encounters an unexpected solver failure (e.g., PARDISO factorization failure, NaN/Inf, GPU out-of-memory error) or deviates from a prespecified gate, stop without tuning parameters or editing `amm/`, record the exact diagnostic trace, and classify the study according to Section 6.

---

## 6. Decision Criteria: Support, Contradiction, and Inconclusive

- **Supports (`R4.1` partial stance confirmed):**  
  **All six** primary gates **E1, E2, E3, E4, E5, and E6** pass simultaneously:
  1. `A1_20mm_kHz` and `A2_2m_Hz` yield matched normalized targets ($\le 10^{-15}$ abs / $10^{-14}$ rel), identical verdicts (`certified`), matched normalized bounds and Bloch edges ($\le 10^{-12}$ rel), and physical edge scaling $f_{20\text{mm}} / f_{2\text{m}} = 100$ within $10^{-12}$ relative error.
  2. Zero (`B5`) and malformed (`B6`–`B8`) intervals are cleanly separated (rejected by `set_target` and refuted under analytic bound `W1` as `PROVEN_INFEASIBLE`) from positive intervals at or below the cutoff (`B1`, `B4`, and `B2` if $f^*_{\text{lo,actual}} \le 0.001$), which pass `set_target` and analytic bounds (`NOT_REFUTED`) but are rejected as numerically ineligible by `bloch.certify_gap` (`ValueError`) and fail closed to `undetermined` with zero counted resolutions.
  3. Any floating-point round-trip shift at `B2_pos_0010_Hz` is explicitly recorded and cleanly disambiguated by `B4_exact_0010_fstar` ($f^*_{\text{lo,actual}} \equiv 0.001$).
  4. Above-cutoff positive intervals (`B3`, and `B2` if round-trip $> 0.001$) enter Bloch inertia counting, fail counts at $n = 20$ and $n = 30$, and return `passed = False`, `verdict = "undetermined"` (`evidence = "against"`) — confirming that above-cutoff eligibility is **not** gap acceptance.
  5. The geometrically similar $6 \times 6 \times 6$ block scaling table confirms $\lambda^{-1}$ frequency, $\lambda^0$ modulus, $\lambda^1$ whole-block stiffness (within $10^{-12}$ rel), and $\lambda^3$ mass scaling, while documenting envelope, mass, self-weight, damping, and manufacturing non-scalability (no compact low-frequency device claim).

- **Contradicts:**  
  Any substantive failure of **E1–E6**, including:
  - `A1_20mm_kHz` and `A2_2m_Hz` produce different verdicts, mismatched normalized targets ($> 10^{-14}$ rel), mismatched normalized edges ($> 10^{-12}$ rel), or physical edge ratio deviating from $100$ by $> 10^{-12}$ rel.
  - Any zero or malformed interval (`B5`–`B8`) passes `set_target` or passes `amm.bounds.check_request` without `W1` `PROVEN_INFEASIBLE`.
  - Any positive well-ordered interval (`B1`–`B4`) is falsely refuted by analytic bounds (`W1`), or an exact-cutoff / below-cutoff interval (`B1` or `B4`) is admitted to Bloch inertia counting, or an above-cutoff acoustic-band interval (`B3`, or `B2` if $> 0.001$) is falsely certified as a complete band gap.
  - Whole-block stiffness or mass scaling deviates from $\lambda^1$ or $\lambda^3$ beyond $10^{-12}$ relative error.

- **Inconclusive:**  
  If a runtime/infrastructure error (e.g., solver crash, missing read-only atlas data, or non-deterministic hardware fault unrelated to the mathematical contract) prevents completing one or more of Splits A–C, or if `A1_20mm_kHz` / `A2_2m_Hz` unexpectedly yields `undetermined` on the released checker such that no resolved physical gap edges exist to verify the $100\times$ edge ratio (E3). In that event, report the incomplete or unresolved gates transparently without modifying this plan or claiming support.

---

## 7. Binding Scope Guardrails (for Downstream Reporting)

- **No compact low-frequency device claim:** Demonstrating that a $2\text{ m}$ unit cell ($12\text{ m} \times 12\text{ m} \times 12\text{ m}$ block, $10^6\times$ mass) reproduces the normalized PA12 mount problem at $115.0$--$149.5\text{ Hz}$ verifies unit normalization and linear-elastic dimensional similarity only; it does **not** demonstrate a practical or compact low-Hz vibration mount.
- **Model assumptions kept explicit:** Linear small-strain elasticity of a single isotropic solid with fixed nominal datasheet properties ($E_s, \nu_s, \rho_s$), zero self-weight, zero frequency-dependent viscoelastic dispersion/damping, and geometrically scaled surface offset ($0.01a$).
- **House-rule compliance for `FOR_WRITER.md`:** Keep run-local file names, paths, tool internals, and lab-report metadata (hash digests, clock times, run dates, seeds, attempt counts) out of the main text (and omit lab-report metadata from the supplement and tables as well).
