# T04 Historical Residual Aggregation & Stored-Record Audit Report

## 1. Scope and Provenance

This audit parses every stored Q1 and Q2 eigen-solve record for the eight historical DOLFINx-vs-AMM comparison cells under `results/verification/dolfinx/` (read-only), without running any new finite-element solves and without modifying any parent-repository file.

All run-local scripts and outputs live in `work/tasks/T04/`:
- Run-local corrected comparison summary script: `tasks/T04/compare_corrected.py`
- Corrected per-case JSONs and expanded summary table: `tasks/T04/corrected_summary/<case>.json` and `tasks/T04/corrected_summary/summary.csv` (all 29 original columns verified bit-for-bit identical to `results/verification/dolfinx/summary.csv`)
- Comprehensive residual audit script: `tasks/T04/audit_historical_residuals.py`
- Machine-readable audit record: `tasks/T04/historical_residual_audit.json`
- Structured CSV tables:
  - `tasks/T04/table_q1_identity.csv`
  - `tasks/T04/table_q2_levels.csv`
  - `tasks/T04/table_actual_extrema.csv`
  - `tasks/T04/table_cap_hits.csv`
  - `tasks/T04/table_supplemental_k.csv`
  - `tasks/T04/table_alternate_solver_coverage.csv`

### Complete Accounting of Stored Records (Zero Double Counting)

Across the eight historical comparison cells, every stored DOLFINx eigen solve accounts for the exact **7,638** historical solves recorded in `results/verification/dolfinx/NOTES.md`:

| Record class | Files | Raw solve records | Unique `(case, level, k)` | Deduplication / merge audit |
|---|---:|---:|---:|---|
| DOLFINx Q1 identity (`q1id_n20.json`) | 8 | 48 | 46 | 2 exact duplicate `k` entries (`cb_c0.6_w0.2`, `cb_c0.8_w0.3`: `adversarial[0] == X`); `max_dup_diff = 0.0` |
| DOLFINx Q2 primary levels (`q2_n*.json`) | 28 | 738 | 626 | 112 within-file duplicate `k` entries (`Gamma`/`X` repeats in path + `S_amm`/`S_dfx` overlap); `max_dup_diff = 0.0` |
| DOLFINx Q2 per-`k` component files (`q2_n*_k*.json`) | 29 | 29 | (merged) | Verified exact 1:1 match (`merged["records"] == part_recs`) with their parent `q2_n*.json`; excluded from separate counting |
| DOLFINx supplemental search (`search.json`) | 8 | 6,840 | 2,159 | Kept separate from primary Q2 ladder (`exact`: `n=10`, `qsub=2`; `fcm`: `n=10`, `qsub=1`); `max_dup_diff = 0.0` |
| DOLFINx alternate-solver cross-check (`q2_n*_slepc.json`) | 6 | 12 | 12 | SLEPc shift-invert subspace + MUMPS, `--no-fast`; 6 of 8 cases |
| **Total DOLFINx solves** | **50 merged** | **7,638** | **2,843** | Reconciles `7,638` exactly with zero double counting |
| AMM Q1 identity (`amm/*_id_n20_ks_id.json`) | 8 | 48 | 46 | 2 exact duplicate `k` entries matching Q1 `ks_id`; `max_dup_diff = 0.0` |
| AMM supplemental `cert` at `S_dfx` (`amm/*_cert_n*_ks_dfx.json`) | 11 | 64 | 42 | 8 cases at `n=20`, 3 box cases at `n=30`; `max_dup_diff = 0.0` |

### Residual Metric and Rigid-Body Filter

- Both DOLFINx `block_eigs` (`scripts/verify/dolfinx/bloch_dolfinx.py`) and AMM `subspace_eigs` (`scripts/verify/dolfinx/amm_bands.py`) compute the relative residual as
  $$\text{rel\_res}_j = \frac{\|\mathbf{K}\mathbf{x}_j - \lambda_j \mathbf{M}\mathbf{x}_j\|_2}{\max(\|\mathbf{K}\mathbf{x}_j\|_2, 10^{-300})}$$
  with rigid-body modes excluded by $|\lambda_j| > 10^{-9}$.
- Across all 7,638 DOLFINx records, **zero** modes with $|\lambda_j| \le 10^{-9}$ occur outside $\Gamma$. The largest rigid-body $|\lambda|$ is $8.176 \times 10^{-12}$ (`cb_c0.6_w0.2_nu0.342`, Q2 $n=30$, $\Gamma$, band 3) and the smallest non-rigid $|\lambda|$ is $1.686 \times 10^{-7}$ (`strut_bcc_R0.27_r0.06_nu0.342`, Q2 $n=30$, $k/\pi = [0.000953, 0.000953, 0]$, band 1) — a clean separation factor of $2.06 \times 10^4$.
- SLEPc (`slepc_eigs`) reports `EPS.ErrorType.RELATIVE` via `eps.computeError`.
- Because `rel_res` uses the Euclidean norm normalized by $\|\mathbf{K}\mathbf{x}\|_2$ rather than the $\mathbf{M}^{-1}$-norm residual of Parlett's theorem, residual magnitudes alone are **not** used to infer rigorous frequency or band-edge error bounds.

---

## 2. Solver Stop-Condition Epistemology (Direct vs. Inferential)

Neither `block_eigs` nor `subspace_eigs` persists the per-iteration residual history `hist` in the stored JSON records; only final `lam`, `rel_res`, and iteration count (`iters_or_nconv` / `iters`) are stored. Consequently, stop reasons divide cleanly into **directly established** and **inferential** categories:

| Solver | Stop rule in code | Direct vs. inferential classification from stored JSON |
|---|---|---|
| DOLFINx `block_eigs` (`rtol=1e-8`, `maxit=60`, $\sigma=-10^{-2}$) | (1) `rmax <= 1e-8`<br>(2) `len(hist) > 6` (`iters >= 7`) and `rmax <= 1e-7` and `rmax > 0.7 * hist[-4]`<br>(3) loop ends at `iters == 60` | - `rmax <= 1e-8`: **Direct** convergence to `rtol = 1e-8`.<br>- `iters == 60` and `rmax > 1e-7`: **Direct** iteration cap (neither `rtol` nor stagnation cap $\le 10^{-7}$ was reachable).<br>- `7 <= iters < 60` and `1e-8 < rmax <= 1e-7`: **Inferential** — consistent with the relaxed stagnation policy (the only early-exit branch reachable in code, but `hist` was not stored, so `rmax > 0.7 * hist[-4]` and its physical/numerical cause cannot be directly verified from the JSON).<br>- `iters == 60` and `1e-8 < rmax <= 1e-7`: **Inferential / ambiguous** (cannot distinguish `maxit=60` cap from stagnation firing on iteration 60; occurs in 0 primary Q1/Q2 records and 5 unique `k` records in `search.json`). |
| AMM `subspace_eigs` (`rtol=1e-10`, `maxit=600`, $\sigma=-10^{-2}$) | (1) `rmax <= 1e-10`<br>(2) `len(hist) > 8` (`iters >= 9`) and `rmax <= 1e-8` and `rmax > 0.7 * hist[-5]`<br>(3) loop ends at `iters == 600` | - `rmax <= 1e-10`: **Direct** convergence to `rtol = 1e-10`.<br>- `iters == 600` and `rmax > 1e-8`: **Direct** iteration cap.<br>- `9 <= iters < 600` and `1e-10 < rmax <= 1e-8`: **Inferential** — consistent with AMM's stagnation policy (`hist` not stored). |

---

## 3. Q1 Identity Reconciliation (Weak Study Grade Confirmed)

The pre-registered Q1 identity gate (`results/verification/dolfinx/NOTES.md`) required **both** (a) relative frequency agreement $|f_D - f_{\text{AMM}}| \le 10^{-6}\max(f_{\text{AMM}}, 0.01)$ across non-rigid bands $1 \dots n_b+4$, and (b) relative eigenvalue residuals $\le 10^{-8}$ on **both** DOLFINx and AMM sides. Any identity failure triggers the literal pre-registered gate verdict **weak**.

- `scripts/verify/dolfinx/compare.py` set `identity.passed` using **frequency agreement only** (`True` for all 8 cells, max relative frequency difference $1.888 \times 10^{-9}$ on `strut_bcc` at near-$\Gamma$ `k/pi = [0.0099, 0.0066, 0.0033]`), while recording `identity.residuals_le_1e8 = False` on **6 of 8 cells**.
- Reproducing every stored Q1 record confirms the exact reported maxima and the literal **weak** grade (`tasks/T04/table_q1_identity.csv`):

| Case | $n_b$ | Unique $k$ (raw) | Max rel. $\Delta f^*$ | DOLFINx Q1 max non-rigid res (band/cluster, $k/\pi$, $\lambda$, iters, stop basis) | AMM Q1 max non-rigid res (band/cluster, $k/\pi$, $\lambda$, iters, stop basis) | Both $\le 10^{-8}$? |
|---|---:|---:|---:|---|---|---|
| `cb_c0.6_w0.2_nu0.342` | 6 | 5 (6) | $2.593 \times 10^{-12}$ | $6.849 \times 10^{-8}$ (b8 singlet, interior, $\lambda=8.998$, it=9, inferential) | $8.212 \times 10^{-11}$ (b10 singlet, interior, $\lambda=9.482$, it=29, direct) | No (DFX) |
| `cb_c0.8_w0.3_nu0.3` | 6 | 5 (6) | $3.430 \times 10^{-13}$ | **$9.670 \times 10^{-8}$** (b7 in doublet `[7,8]`, $\Gamma$, $\lambda=6.169$, it=10, **inferential**) | $5.861 \times 10^{-9}$ (b9 in doublet `[9,10]`, R, $\lambda=10.01$, it=37, inferential) | No (DFX) |
| `cb_c0.5_w0.2_nu0.3` | 6 | 6 (6) | $1.351 \times 10^{-12}$ | $9.372 \times 10^{-9}$ (b5 in triplet `[4,5,6]`, $\Gamma$, $\lambda=2.010$, it=5, direct) | $7.383 \times 10^{-11}$ (b10 singlet, R, $\lambda=10.14$, it=29, direct) | Yes |
| `cb_c0.6_w0.3_nu0.3` | 6 | 6 (6) | $4.140 \times 10^{-13}$ | $9.429 \times 10^{-8}$ (b10 singlet, M, $\lambda=10.63$, it=11, inferential) | $9.671 \times 10^{-11}$ (b10 singlet, X, $\lambda=10.17$, it=29, direct) | No (DFX) |
| `cb_c0.7_w0.3_nu0.3` | 6 | 6 (6) | $3.433 \times 10^{-13}$ | $7.847 \times 10^{-8}$ (b5 singlet, interior, $\lambda=2.116$, it=23, inferential) | $8.774 \times 10^{-11}$ (b10 singlet, interior, $\lambda=10.68$, it=35, direct) | No (DFX) |
| `tpms_schwarzp_d0.25_nu0.3` | 6 | 6 (6) | $1.586 \times 10^{-12}$ | $4.629 \times 10^{-8}$ (b8 singlet, interior, $\lambda=12.75$, it=9, inferential) | $8.277 \times 10^{-11}$ (b10 singlet, X, $\lambda=17.67$, it=34, direct) | No (DFX) |
| `strut_bcc_R0.27_r0.06_nu0.342` | 12 | 6 (6) | $1.888 \times 10^{-9}$ | $5.958 \times 10^{-8}$ (b1 singlet, near-$\Gamma$, $\lambda=3.406\times 10^{-5}$, it=11, inferential) | **$3.234 \times 10^{-8}$** (b1 singlet, near-$\Gamma$, $\lambda=3.406\times 10^{-5}$, it=600, **direct cap**) | No (Both) |
| `thin_sl_c0.402_w0.061_nu0.3` | 6 | 6 (6) | $1.020 \times 10^{-10}$ | $9.365 \times 10^{-9}$ (b9 singlet, interior, $\lambda=14.84$, it=28, direct) | $5.789 \times 10^{-10}$ (b1 singlet, M, $\lambda=2.037\times 10^{-3}$, it=30, inferential) | Yes |

### Distinct Explanations for the Two Q1 Maxima

1. **DOLFINx Q1 maximum ($9.670 \times 10^{-8}$)**: Occurs on `cb_c0.8_w0.3_nu0.3` at $\Gamma = [0, 0, 0]$, band 7 (part of the degenerate optical/upper-bounding-band doublet `[7, 8]` at $\lambda = 6.169$, $f^* = 0.6374$), **not** on a rigid-body mode and **not** on a small-$\lambda$ acoustic mode. At `iters = 10` ($7 \le 10 < 60$, $10^{-8} < 9.670 \times 10^{-8} \le 10^{-7}$), the stop is **inferentially consistent with the relaxed stagnation policy** (`hist` not stored). Across all 46 unique Q1 wave vectors on DOLFINx, 30 converged directly ($\le 10^{-8}$), 16 exited in the inferential stagnation window, and 0 hit the iteration cap.
2. **AMM Q1 maximum ($3.234 \times 10^{-8}$)**: Occurs on `strut_bcc_R0.27_r0.06_nu0.342` at the near-$\Gamma$ adversarial wave vector $k/\pi = [0.0099, 0.0066, 0.0033]$, acoustic band 1 (singlet, $\lambda = 3.406 \times 10^{-5}$, $f^* = 0.001522$). Here `iters = 600 == maxit` with `rmax = 3.234e-8 > 1e-8`, so **hitting the iteration cap is directly established**. Across all 46 unique Q1 wave vectors on AMM, 40 converged directly ($\le 10^{-10}$), 5 exited in the inferential AMM stagnation window ($10^{-10} < \text{rmax} \le 10^{-8}$, still meeting the $10^{-8}$ criterion), and 1 (`strut_bcc` near-$\Gamma$) directly hit `maxit = 600`. Although the small acoustic eigenvalue magnifies $\|\mathbf{K}\mathbf{x} - \lambda\mathbf{M}\mathbf{x}\|_2 / \|\mathbf{K}\mathbf{x}\|_2$ by $1/\lambda$ ($\lambda_j \cdot \text{rel\_res}_j \approx 1.10\text{--}1.13 \times 10^{-12}$ across acoustic bands 1–3) and clusters shift-invert eigenvalues near $-1/\sigma = 100$, this magnification does not erase or replace the direct iteration-cap termination or the weak Q1 grade.

---

## 4. Full Q2 Residual Aggregation (All 28 Available Levels) and Distinction Between BCC Maximum and Omitted Finest Levels

### Complete Level Inventory

- **Exact cube-and-bar cells (5 cells, planned `lv = [10, 15, 20]`, added `n4 = 30`)**:
  - 4 cells (`cb_c0.6_w0.2_nu0.342`, `cb_c0.5_w0.2_nu0.3`, `cb_c0.6_w0.3_nu0.3`, `cb_c0.7_w0.3_nu0.3`) have `q2_n30.json` (**19 exact-box levels total**). All four `n=30` files were **omitted** by `scripts/verify/dolfinx/compare.py` lines 228–230 (`for n in lv` instead of `for n in alln`).
  - 1 cell (`cb_c0.8_w0.3_nu0.3`) has no `q2_n30.json`: the container run was killed by signal 9 (OOM at 40 GB memory limit, `results/verification/dolfinx/logs/run_pass2.log`).
- **Shared-voxel (`fcm`) curved cells (3 cells, planned `lv = [16, 20, 30]`, added `n4 = 40`)**:
  - All 3 cells (`tpms_schwarzp_d0.25_nu0.3`, `strut_bcc_R0.27_r0.06_nu0.342`, `thin_sl_c0.402_w0.061_nu0.3`) have `n = 16, 20, 30` (**9 `fcm` levels total**). None has `q2_n40.json` (never run; `NOTES.md` deviation 8).
- **Total available primary Q2 levels**: **28** (`626` unique `(case, level, k)` solves: `388` direct convergence, `217` inferential stagnation, `21` direct iteration cap at `maxit=60`, `0` ambiguous).

### Critical Distinction: BCC $4.807 \times 10^{-5}$ Maximum vs. Finest-Level Omission Defect

These are **two distinct, independent findings**:
1. **The BCC maximum ($4.807 \times 10^{-5}$) already occurred in an included level**: `strut_bcc_R0.27_r0.06_nu0.342` is a shared-voxel (`fcm`) cell whose `lv` is `[16, 20, 30]`, so its $n=30$ level **was already included** in `compare.py`'s `lv` loop (`strut_bcc_R0.27_r0.06_nu0.342.json` already recorded `max_rel_res = 4.807127140408424e-05`). It occurs on acoustic band 1 at near-$\Gamma$ $k/\pi = [0.000953, 0.000953, 0]$ ($\lambda_1 = 1.686 \times 10^{-7}$, direct `maxit = 60` iteration cap; $\lambda_1 \cdot \text{rel\_res}_1 = 8.10 \times 10^{-12}$). On `strut_bcc`'s bounding bands (bands 12 and 13), the Q2 maximum across all levels is **$5.431 \times 10^{-8}$** (at $n=20$, $k/\pi = [0.25, 0.25, 0]$, band 12, `iters = 19`, inferential stagnation); at `strut_bcc`'s **actual historical extrema** ($\Gamma = [0, 0, 0]$ across $n=16, 20, 30$), residuals are $5.521 \times 10^{-11}$ to $2.796 \times 10^{-10}$ (all directly converged in 9 iterations). Even at the $n=30$ near-$\Gamma$ point where band 1 hit $4.807 \times 10^{-5}$, bands 12 and 13 had residuals $1.520 \times 10^{-10}$ and $1.575 \times 10^{-10}$.
2. **The `compare.py` omitted-level defect applies to the four exact-box $n=30$ levels** (`cb_c0.6_w0.2`, `cb_c0.5_w0.2`, `cb_c0.6_w0.3`, `cb_c0.7_w0.3`): because `compare.py` looped over `lv = [10, 15, 20]` instead of `alln = [10, 15, 20, 30]`, the finest level used in `levels_reference = [15, 20, 30]` was omitted from `max_rel_res` and `max_rel_res_edge_bands`. Correcting the loop to `alln` happens to leave the pooled case maxima unchanged on all four boxes (coarser levels had larger pooled maxima), **but** per-level inspection exposes that two of the omitted $n=30$ finest-level actual extrema exited above $10^{-8}$ under the inferential relaxed stagnation policy:
   - `cb_c0.6_w0.2_nu0.342` ($n=30$, lower extremum at R, band 6 in triplet `[4, 5, 6]`, $f^* = 0.320790$): `rel_res = 3.012e-8` (`iters = 43`; record max `5.163e-8` on band 10; band 7 at R `3.055e-8`).
   - `cb_c0.7_w0.3_nu0.3` ($n=30$, upper extremum at R, band 7 in doublet `[7, 8]`, $f^* = 0.697141$): `rel_res = 1.402e-8` (`iters = 15`; record max `4.131e-8` on band 9).
   - The other two omitted $n=30$ levels (`cb_c0.5_w0.2` and `cb_c0.6_w0.3`) converged directly ($\le 7.414 \times 10^{-9}$ across all non-rigid bands and $\le 1.128 \times 10^{-9}$ at actual extrema).

### Summary Across All 28 Available Q2 Levels (`tasks/T04/table_q2_levels.csv`)

| Case | $n$ | In `lv`? | Unique $k$ (stops: c/s/cap) | All non-rigid max (band, $k/\pi$, $\lambda$, basis) | Acoustic max (b1–3) | Optical max (b4+) | Bounding-band max (b$n_b$, b$n_b+1$) | Actual ext lo / hi (level) |
|---|---:|---|---|---|---|---|---|---|
| `cb_c0.6_w0.2` | 10 | Yes | 35 (15/20/0) | $9.529\times 10^{-8}$ (b7, `[1,0.956,0.956]`, 9.01, inf) | $1.665\times 10^{-8}$ | $9.529\times 10^{-8}$ | $9.529\times 10^{-8}$ | $7.28\times 10^{-9}$ / $3.27\times 10^{-8}$* |
| `cb_c0.6_w0.2` | 15 | Yes | 35 (14/21/0) | $8.240\times 10^{-8}$ (b8, `[0.25,0.25,0]`, 7.64, inf) | $3.347\times 10^{-9}$ | $8.240\times 10^{-8}$ | $7.787\times 10^{-8}$ | $5.98\times 10^{-9}$ / $2.38\times 10^{-8}$* |
| `cb_c0.6_w0.2` | 20 | Yes | 6 (1/5/0) | $6.576\times 10^{-8}$ (b9 `[9,10]`, R, 9.37, inf) | $7.860\times 10^{-10}$ | $6.576\times 10^{-8}$ | $3.613\times 10^{-8}$ | $1.57\times 10^{-8}$ / $9.10\times 10^{-10}$ |
| `cb_c0.6_w0.2` | **30** | **No** | 2 (1/1/0) | $5.163\times 10^{-8}$ (b10 `[9,10]`, R, 9.27, inf) | $1.855\times 10^{-10}$ | $5.163\times 10^{-8}$ | $3.055\times 10^{-8}$ | **$3.01\times 10^{-8}$** / $6.35\times 10^{-10}$ |
| `cb_c0.8_w0.3` | 10 | Yes | 36 (15/21/0) | $8.544\times 10^{-8}$ (b4, `[0.25,0.25,0.25]`, 2.14, inf) | $1.404\times 10^{-8}$ | $8.544\times 10^{-8}$ | $5.727\times 10^{-8}$ | $3.34\times 10^{-10}$ / $6.07\times 10^{-9}$ |
| `cb_c0.8_w0.3` | 15 | Yes | 36 (19/17/0) | $9.861\times 10^{-8}$ (b5, interior, 1.73, inf) | $2.896\times 10^{-8}$ | $9.861\times 10^{-8}$ | $8.113\times 10^{-8}$ | $5.10\times 10^{-11}$ / $6.60\times 10^{-11}$ |
| `cb_c0.8_w0.3` | 20 | Yes | 6 (6/0/0) | $9.813\times 10^{-9}$ (b9 `[9,10]`, $\Gamma$, 8.49, dir) | $3.882\times 10^{-9}$ | $9.813\times 10^{-9}$ | $1.390\times 10^{-9}$ | $3.98\times 10^{-11}$ / $8.48\times 10^{-11}$ |
| `cb_c0.5_w0.2` | 10 | Yes | 36 (30/6/0) | $3.554\times 10^{-8}$ (b10, `[0.25,0,0]`, 7.54, inf) | $7.145\times 10^{-9}$ | $3.554\times 10^{-8}$ | $1.272\times 10^{-8}$ | $1.71\times 10^{-10}$ / $5.37\times 10^{-10}$ |
| `cb_c0.5_w0.2` | 15 | Yes | 36 (31/5/0) | $8.940\times 10^{-8}$ (b10, `[0.25,0.25,0.25]`, 7.19, inf) | $9.380\times 10^{-9}$ | $8.940\times 10^{-8}$ | $1.838\times 10^{-8}$ | $8.33\times 10^{-10}$ / $9.83\times 10^{-10}$ |
| `cb_c0.5_w0.2` | 20 | Yes | 7 (7/0/0) | $7.123\times 10^{-9}$ (b7 `[7,8,9]`, R, 5.95, dir) | $2.642\times 10^{-9}$ | $7.123\times 10^{-9}$ | $7.123\times 10^{-9}$ | $9.07\times 10^{-10}$ / $6.88\times 10^{-10}$ |
| `cb_c0.5_w0.2` | **30** | **No** | 2 (2/0/0) | $7.414\times 10^{-9}$ (b9 `[8,9]`, X, 5.91, dir) | $5.854\times 10^{-10}$ | $7.414\times 10^{-9}$ | $2.008\times 10^{-9}$ | $1.74\times 10^{-10}$ / $1.13\times 10^{-9}$ |
| `cb_c0.6_w0.3` | 10 | Yes | 35 (28/4/3) | $8.499\times 10^{-7}$ (b1 `[1,2]`, `[0.003125,0,0]`, $4.73\times 10^{-6}$, dir cap) | $8.499\times 10^{-7}$ | $8.310\times 10^{-8}$ | $7.488\times 10^{-8}$ | $3.26\times 10^{-11}$ / $6.05\times 10^{-9}$ |
| `cb_c0.6_w0.3` | 15 | Yes | 35 (29/4/2) | $1.692\times 10^{-6}$ (b1 `[1,2]`, `[0.003125,0,0]`, $4.60\times 10^{-6}$, dir cap) | $1.692\times 10^{-6}$ | $5.892\times 10^{-8}$ | $5.892\times 10^{-8}$ | $9.73\times 10^{-11}$ / $1.67\times 10^{-10}$ |
| `cb_c0.6_w0.3` | 20 | Yes | 6 (4/1/1) | $2.357\times 10^{-6}$ (b2 `[1,2]`, `[0.003125,0,0]`, $4.55\times 10^{-6}$, dir cap) | $2.357\times 10^{-6}$ | $2.008\times 10^{-8}$ | $3.333\times 10^{-9}$ | $3.98\times 10^{-10}$ / $8.33\times 10^{-11}$ |
| `cb_c0.6_w0.3` | **30** | **No** | 2 (2/0/0) | $3.036\times 10^{-9}$ (b10, X, 9.64, dir) | $5.492\times 10^{-11}$ | $3.036\times 10^{-9}$ | $2.995\times 10^{-10}$ | $2.70\times 10^{-10}$ / $1.55\times 10^{-10}$ |
| `cb_c0.7_w0.3` | 10 | Yes | 38 (26/12/0) | $9.882\times 10^{-8}$ (b7, interior, 7.93, inf) | $2.191\times 10^{-8}$ | $9.882\times 10^{-8}$ | **$9.882\times 10^{-8}$** | $1.95\times 10^{-10}$ / $8.38\times 10^{-9}$ |
| `cb_c0.7_w0.3` | 15 | Yes | 38 (25/13/0) | $7.994\times 10^{-8}$ (b5 `[4,5]`, `[0.75,0,0]`, 1.74, inf) | $4.690\times 10^{-8}$ | $7.994\times 10^{-8}$ | $2.037\times 10^{-8}$ | $6.11\times 10^{-10}$ / $3.82\times 10^{-10}$ |
| `cb_c0.7_w0.3` | 20 | Yes | 6 (3/3/0) | $7.749\times 10^{-8}$ (b7 `[7,8]`, `[1,0.999,0.999]`, 7.40, inf) | $4.598\times 10^{-8}$ | $7.749\times 10^{-8}$ | $7.749\times 10^{-8}$ | $7.81\times 10^{-11}$ / **$5.53\times 10^{-8}$** |
| `cb_c0.7_w0.3` | **30** | **No** | 2 (1/1/0) | $4.131\times 10^{-8}$ (b9 `[9,10]`, R, 11.56, inf) | $1.056\times 10^{-9}$ | $4.131\times 10^{-8}$ | $1.402\times 10^{-8}$ | $1.47\times 10^{-10}$ / **$1.40\times 10^{-8}$** |
| `tpms_schwarzp` | 16 | Yes | 37 (32/4/1) | $2.141\times 10^{-6}$ (b2 `[1,2]`, `[0.003125,0,0]`, $3.94\times 10^{-6}$, dir cap) | $2.141\times 10^{-6}$ | $5.743\times 10^{-8}$ | $5.743\times 10^{-8}$ | $2.95\times 10^{-11}$ / $5.42\times 10^{-11}$ |
| `tpms_schwarzp` | 20 | Yes | 37 (25/11/1) | $3.329\times 10^{-6}$ (b1 `[1,2]`, `[0.003125,0,0]`, $3.94\times 10^{-6}$, dir cap) | $3.329\times 10^{-6}$ | $9.662\times 10^{-8}$ | $7.552\times 10^{-8}$ | $4.97\times 10^{-10}$ / $7.43\times 10^{-11}$ |
| `tpms_schwarzp` | 30 | Yes | 4 (4/0/0) | $4.483\times 10^{-9}$ (b10 `[9,10]`, R, 17.19, dir) | $1.862\times 10^{-9}$ | $4.483\times 10^{-9}$ | $1.256\times 10^{-9}$ | $8.27\times 10^{-11}$ / $1.74\times 10^{-10}$ |
| `strut_bcc` | 16 | Yes | 35 (25/5/5) | $9.524\times 10^{-6}$ (b1, `[0.000953,0.000953,0]`, $1.79\times 10^{-7}$, dir cap) | $9.524\times 10^{-6}$ | $5.046\times 10^{-8}$ | $3.193\times 10^{-8}$ | $1.37\times 10^{-10}$ / $5.52\times 10^{-11}$ |
| `strut_bcc` | 20 | Yes | 35 (24/6/5) | $1.612\times 10^{-5}$ (b1, `[0.000953,0.000953,0]`, $1.75\times 10^{-7}$, dir cap) | $1.612\times 10^{-5}$ | $6.496\times 10^{-8}$ | **$5.431\times 10^{-8}$** | $1.21\times 10^{-10}$ / $8.13\times 10^{-11}$ |
| `strut_bcc` | 30 | Yes | 7 (4/0/3) | **$4.807\times 10^{-5}$** (b1, `[0.000953,0.000953,0]`, $1.69\times 10^{-7}$, dir cap) | $4.807\times 10^{-5}$ | $7.312\times 10^{-9}$ | $1.315\times 10^{-9}$ | $2.80\times 10^{-10}$ / $2.69\times 10^{-10}$ |
| `thin_sl` | 16 | Yes | 34 (9/25/0) | $9.593\times 10^{-8}$ (b1, `[0.9914,0.8704,0.8513]`, $4.58\times 10^{-3}$, inf) | $9.593\times 10^{-8}$ | $3.170\times 10^{-8}$ | $3.170\times 10^{-8}$ | $4.02\times 10^{-11}$ / $1.11\times 10^{-8}$ |
| `thin_sl` | 20 | Yes | 34 (4/30/0) | $7.970\times 10^{-8}$ (b10, `[1,0.5,0.5]`, 14.88, inf) | $2.972\times 10^{-8}$ | $7.970\times 10^{-8}$ | $7.667\times 10^{-8}$ | $5.52\times 10^{-11}$ / $1.21\times 10^{-8}$ |
| `thin_sl` | 30 | Yes | 4 (2/2/0) | $3.503\times 10^{-8}$ (b10, X, 14.88, inf) | $2.017\times 10^{-8}$ | $3.503\times 10^{-8}$ | $2.241\times 10^{-8}$ | $1.36\times 10^{-10}$ / **$1.30\times 10^{-8}$** |

\*On `cb_c0.6_w0.2_nu0.342` at $n=10$ and $n=15$, the level-wide upper extremum was at X ($3.27\times 10^{-8}$ and $2.38\times 10^{-8}$, inferential stagnation), whereas on the reference extrapolation $k$-set $\{R, \Gamma\}$ the upper extremum was at $\Gamma$ ($3.68\times 10^{-10}$ and $4.91\times 10^{-10}$, direct convergence).

---

## 5. Supplemental `k` Records (Deduplicated)

Full inventory is in `tasks/T04/table_supplemental_k.csv`:
- **Coarse DOLFINx search (`search.json`, 8 files)**: 6,840 raw solves = 2,159 unique `(case, k)` records (`1,122` direct convergence, `988` inferential stagnation, `44` direct `maxit=60` cap hits, and `5` **ambiguous** `iters=60` with $10^{-8} < \text{rmax} \le 10^{-7}$ across `tpms` (2), `strut_bcc` (2), and `thin_sl` (1)). Max non-rigid residual in search is $4.532 \times 10^{-6}$ (`strut_bcc` near-$\Gamma$ band 1, direct cap); max bounding-band residual is $9.998 \times 10^{-8}$ (`cb_c0.7_w0.3` band 7, inferential stagnation).
- **AMM certificate-model evaluations at `S_dfx` (`amm/*_cert_n*_ks_dfx.json`, 11 files)**: 64 raw solves = 42 unique `(case, n, k)` records (`34` direct convergence, `3` inferential stagnation, `5` direct `maxit=600` cap hits on near-$\Gamma$ acoustic modes of `cb_c0.6_w0.3` $n=20, 30$, `tpms` $n=20$, and `strut_bcc` $n=20$, up to $4.877 \times 10^{-6}$ on `strut_bcc` band 1; bounding-band residuals on these 11 files never exceed $1.800 \times 10^{-11}$).
- **Per-`k` component files (`q2_n*_k*.json`, 29 files)** and **within-file duplicate `k` entries (114 entries across Q1/Q2)** were verified to match their merged/first occurrences to `0.0` absolute difference and excluded from double counting.

---

## 6. Alternate-Solver (SLEPc) Coverage and Gaps

Full inventory is in `tasks/T04/table_alternate_solver_coverage.csv`:
- **Where SLEPc ran (6 of 8 cases, 12 total `(case, k)` points)**: intermediate level only (`n=15` for the 5 exact boxes, `n=20` for `thin_sl`) at the 2 edge wave vectors (`ks_edge.json`). SLEPc residuals were $1.93\times 10^{-16}$ to $1.25\times 10^{-14}$; relative frequency agreement with `block_eigs` across all non-rigid bands was $1.16\times 10^{-14}$ to $8.16\times 10^{-13}$ on the five boxes and up to $5.25\times 10^{-11}$ on `thin_sl` (bounding-band differences $\le 1.59\times 10^{-13}$ across all 12 points).
- **Documented coverage gaps**:
  1. **Completely missing on the two highest-residual cells**: `strut_bcc_R0.27_r0.06_nu0.342` (max Q2 residual $4.807 \times 10^{-5}$, max Q1 AMM residual $3.234 \times 10^{-8}$) and `tpms_schwarzp_d0.25_nu0.3` (max Q2 residual $3.329 \times 10^{-6}$).
  2. **Zero finest-level checks (0 of 8 cells)**: Neither the omitted $n=30$ box levels (including the two finest-level extrema above $10^{-8}$: `cb_c0.6_w0.2` $n=30$ at R with $3.012\times 10^{-8}$ and `cb_c0.7_w0.3` $n=30$ at R with $1.402\times 10^{-8}$), nor `cb_c0.8_w0.3` $n=20$, nor any `fcm` $n=30$ level (including `thin_sl` $n=30$ at X with $1.296\times 10^{-8}$) was cross-checked by SLEPc.
  3. **Zero iteration-cap wave vectors checked (0 of 21 Q2 cap hits)**: Even on `cb_c0.6_w0.3_nu0.3`, SLEPc ran at X and $\Gamma$, not at $k/\pi = [0.003125, 0, 0]$.
  4. **Only 2 of 12 SLEPc-checked points actually tested a stagnant `block_eigs` solve ($> 10^{-8}$)**: `cb_c0.7_w0.3` $n=15$ at X (`block` max $3.915\times 10^{-8}$, agreed to $1.004\times 10^{-13}$) and `thin_sl` $n=20$ at X (`block` max $4.143\times 10^{-8}$, band 7 $1.212\times 10^{-8}$, agreed to $6.161\times 10^{-12}$, band 7 $3.200\times 10^{-15}$).
  5. **Zero third-solver checks on Q1 identity pencils**: On `strut_bcc` Q1 at $k/\pi = [0.0099, 0.0066, 0.0033]$, both DOLFINx ($5.958\times 10^{-8}$, inferential stagnation) and AMM ($3.234\times 10^{-8}$, direct cap) exited above $10^{-8}$.
