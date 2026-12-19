# Task T11 Verification Summary: Physical-Unit Scaling, Cutoff, and Similarity Verification

- **Task ID:** T11 (serves Reviewer 4 Comment 1, `R4.1`)
- **Primary data source:** `work/tasks/T11/t11_results.json` (with per-case checkpoints in `work/tasks/T11/checkpoints/*.json`)
- **Software under test:** Released `amm` v0.2.0 (read-only)
- **Baseline geometry and material:** `resonator` / `cube_bars` (`c = 0.592174`, `w = 0.151304`; bar width `w = 0.151304 a`, spanning `6.05216` voxels at `n = 40` and `9.68346` voxels at `n = 64`), nominal `PA12` (`E_s = 1.70 GPa`, `nu_s = 0.39`, `rho_s = 1010.0 kg/m^3`, shear-wave speed `c_t = 778.1106791942551 m/s`), static target `E100_min = 60.0 MPa` (`E100_min / E_s = 0.03529411764705882`).
- **Overall outcome:** **`supports`** — all six prespecified primary gates (**E1–E6**) and all four secondary checks (**S1–S4**) passed with zero deviations from the frozen analysis plan (`work/tasks/T11/ANALYSIS_PLAN.md`).

---

## 1. Primary Gate Scorecard

| Gate | Requirement | Measured Result | Status |
|---|---|---|---|
| **E1** | Normalized targets agree (`A1_20mm_kHz` vs `A2_2m_Hz`, and `A1_20mm_kHz` vs `A1b_20mm_Hz_parity`) within `<= 1e-15` abs / `<= 1e-14` rel | `abs_diff = 0.0`, `rel_diff = 0.0`, `0` ULP for `E100_min`, `f_lo`, and `f_hi` in both pairs | **PASS** |
| **E2** | Exact verdict/ranking match and normalized static/Bloch outputs agree within `<= 1e-12` rel (`A1` vs `A2`) | Exact match on all 11 categorical/ranking checks (`NOT_REFUTED`, atlas `FEASIBLE`, identical top-5 order, `certified` / `certified_candidate`, `rung = [32, 48, 64]`, `as_built = {dilate: True, erode: False}`); `max_static_rel_diff = 0.0`, `max_bloch_norm_rel_diff = 0.0` | **PASS** |
| **E3** | Every resolved physical gap edge scales by `f_20mm / f_2m = 100` within `<= 1e-12` rel | Checked across all 14 distinct resolved edge values — 16 recorded comparisons in `t11_results.json` because `convergence["phase_edges"]` includes the unshifted `n = 30` pair (`phase 0.0`) alongside `edges["30"]` (`safe_interval`, `extrapolated`, `n = 20, 30, 40`, and shifted `n = 30` phases `0.25, 0.5`): `max |R_f - 100| / 100 = 1.421e-16` (`0.0` on `safe_interval`) | **PASS** |
| **E4** | Zero & malformed controls (`B5`–`B8`) rejected by `set_target` and refuted by analytic bound `W1` (`PROVEN_INFEASIBLE`); positive well-ordered cases (`B1`–`B4`) accepted by `set_target` and `NOT_REFUTED` by analytic bounds | `B5`–`B8`: all 4 rejected at `set_target` (`ToolError`) and `PROVEN_INFEASIBLE` (`W1`: zero/negative lower endpoint for `B5`–`B6`, non-positive-width equal/reversed endpoints for `B7`–`B8`); `B1`–`B4`: all 4 accepted at `set_target` and `NOT_REFUTED` (`violated = []`) | **PASS** |
| **E5** | Strict positive cutoff `f*_lo > 0.001` at Bloch entry, floating-point round-trip disambiguation (`B2` vs `B4`), and non-acceptance of eligible above-cutoff interval (`B3`) | `B1` (`0.0008999999999999999`), `B2` (`0.001`, `0` ULP round-trip), and `B4` (`0.001`, exact `"f*"`) all raise `ValueError("need f_hi > f_lo > zero_tol_f")` with 0 counted Bloch resolutions and fail closed to `undetermined`; `B3` (`0.0011`) enters Bloch counts (`n=20, 30`, 37 wave vectors), fails the constant-band-index count check (`below_lo == below_hi == 3`) at 35/37 sampled wave vectors at both resolutions (saved off-Gamma failures show `below_lo = below_hi = 0`), and returns `undetermined` (`evidence = "against"`, `safe_interval = None`) | **PASS** |
| **E6** | Geometrically similar `6 x 6 x 6` block scaling verified at `lambda = 100`: `f ~ lambda^-1`, moduli `~ lambda^0`, whole-block stiffness `~ lambda^1`, mass `~ lambda^3` within `<= 1e-12` rel | All 16 scaling checks pass with `max_rel_err = 2.328e-16` (`0.0` for 3D FE `m=8` stiffness and safe-interval frequencies) | **PASS** |

---

## 2. Split A: Scale Equivalence (`20 mm`, `11.50–14.95 kHz` vs. `2 m`, `115.0–149.5 Hz`)

### 2.1 Target Normalization and Session Decisions

- `E100_min = 60.0 MPa` $\to$ `E100_min / E_s = 0.03529411764705882` (identical in `A1_20mm_kHz`, `A2_2m_Hz`, and `A1b_20mm_Hz_parity`).
- Gap target:
  - `A1_20mm_kHz` (`a = 20.0 mm`, `[11.50, 14.95] kHz`) $\to$ `[0.2955877693879852, 0.38426410020438073]`.
  - `A2_2m_Hz` (`a = 2.0 m`, `[115.0, 149.5] Hz`) $\to$ `[0.2955877693879852, 0.38426410020438073]`.
  - `A1b_20mm_Hz_parity` (`a = 20.0 mm`, `[11500.0, 14950.0] Hz`) $\to$ `[0.2955877693879852, 0.38426410020438073]`.
  - All pairwise differences are `0.0` (`0` ULP).
- Both full Profile C sessions returned identical `check_bounds` (`bounds_verdict = "NOT_REFUTED"`, `atlas.verdict = "FEASIBLE"`, `n_cells = 2714`, `n_clear = 3`, `n_possible = 193`), identical `atlas_suggest` top-5 candidate ranking (with `cube_bars(c=0.592174, w=0.151304)` ranked #1), and identical `certify` verdicts (`verdict = "certified"`, `outcome = "certified_candidate"`, `static.rung = [32, 48, 64]`, `as_built = {dilate: True, erode: False}`, `robust = False`).

### 2.2 Physical Band-Gap Edge Scaling (`A1_20mm_kHz` vs. `A2_2m_Hz`)

| Edge Quantity | Normalized `f*` (identical in `A1` & `A2`) | `A1` (`a = 20 mm`) [Hz] | `A2` (`a = 2 m`) [Hz] | Ratio `f_20mm / f_2m` | `|R_f - 100| / 100` |
|---|---|---|---|---|---|
| Safe lower edge | `0.264338209864039` | `10284.219201` (`10.284 kHz`) | `102.842192` | `100.0` | `0.0` |
| Safe upper edge | `0.6579059960900706` | `25596.184073` (`25.596 kHz`) | `255.961841` | `100.0` | `0.0` |
| Extrapolated lower edge | `0.2525128291375507` | `9824.146449` | `98.241464` | `100.0` | `0.0` |
| Extrapolated upper edge | `0.695651983372493` | `27064.711863` | `270.647119` | `100.0` | `0.0` |
| `n = 20` lower / upper | `0.2643382099` / `0.7563777387` | `10284.219` / `29427.280` | `102.842` / `294.273` | `100.0` / `100.0` | `0.0` / `0.0` |
| `n = 30` lower / upper | `0.2572676632` / `0.7263058780` | `10009.136` / `28257.318` | `100.091` / `282.573` | `100.0` / `100.0` | `0.0` / `0.0` |
| `n = 40` lower / upper | `0.2551874233` / `0.7145249770` | `9928.203` / `27798.976` | `99.282` / `277.990` | `100.0` / `100.0` | `0.0` / `0.0` |
| `n = 30`, phase `0.25` lo / hi | `0.2602079134` / `0.7368009510` | `10123.528` / `28665.634` | `101.235` / `286.656` | `100.0` / `100.0` | `0.0` / `0.0` |
| `n = 30`, phase `0.50` lo / hi | `0.2621137635` / `0.7421475358` | `10197.676` / `28873.646` | `101.977` / `288.736` | `100.0` / `99.99999999999999` | `0.0` / `1.421e-16` |

### 2.3 Secondary Checks S1 and S4

- **S1 (V5 archived parity):** Every normalized static bound (`E100`, `G`, `bulk`, `density`, `nu100` lower and upper) and the Bloch `safe_interval` `[0.264338209864039, 0.6579059960900706]` matched the archived V5 mount certificate (`results/verification/v6/case1/session_design/summary.json`) with `rel_diff = 0.0`.
- **S4 (`as_built` physical offset):** The fixed `0.01 a` surface offset corresponds to `0.20 mm` at `a = 20 mm` and `20.0 mm` at `a = 2 m` (ratio `100.0`), demonstrating that `as_built` scales geometrically rather than holding a fixed manufacturing tolerance.

---

## 3. Split B: Four-Stage Trace of Cutoff, Round-Trip, and Bounds Controls (`a = 20 mm`, PA12)

Upper endpoint fixed at `f*_hi,nom = 0.0020` (`f_hi = 77.81106791942551 Hz`, normalized back to exact `0.002`). Cutoff `zero_tol_f = 0.001` (`38.905533959712756 Hz` at `a = 20 mm`).

| Case | Input `[f_lo, f_hi]` (unit) | Actual Normalized `[f*_lo, f*_hi]` | `Delta_cut = f*_lo - 0.001` (ULP) | Stage 1: `set_target` | Stage 2: Analytic Bounds (`bounds.check_request`) & Atlas (`Session.check_bounds`) | Stage 3: Direct Bloch (`bloch.certify_gap` / `bloch_block`) | Stage 4: Full `Session.certify` Verdict |
|---|---|---|---|---|---|---|---|
| `B1_pos_0009_Hz` | `[35.014981, 77.811068]` Hz | `[0.0008999999999999999, 0.002]` | `-1.000e-4` (`-8.14e14` ULP) | Accepted (`ok = True`) | `NOT_REFUTED` (`violated = []`); Atlas `NOT_FOUND_IN_FAMILIES` (`0/2714` possible) | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")`; 0 counted res.; `bloch_block` fails closed (`undetermined`) | `undetermined` (`numerically_undetermined`); static `certified`; gap `undetermined` (0 res., `safe_interval = None`) |
| `B2_pos_0010_Hz` | `[38.905534, 77.811068]` Hz | `[0.001, 0.002]` | `0.0` (`0` ULP; exact round-trip) | Accepted (`ok = True`) | `NOT_REFUTED` (`violated = []`); Atlas `NOT_FOUND_IN_FAMILIES` (`0/2714` possible) | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")`; 0 counted res.; `bloch_block` fails closed (`undetermined`) | `undetermined` (`numerically_undetermined`); static `certified`; gap `undetermined` (0 res., `safe_interval = None`) |
| `B3_pos_0011_Hz` | `[42.796087, 77.811068]` Hz | `[0.0011, 0.002]` | `+1.000e-4` (`+4.61e14` ULP) | Accepted (`ok = True`) | `NOT_REFUTED` (`violated = []`); Atlas `NOT_FOUND_IN_FAMILIES` (`0/2714` possible) | **Eligible, failed count checks:** no `ValueError`; `below_band = 3`; direct `29/31` failed (`n=20, 30`); `bloch_block` `35/37` failed (`n=20, 30`; saved off-Gamma failures show `below_lo = below_hi = 0` vs required `3`), `undetermined` (`evidence = "against"`) | `undetermined` (`numerically_undetermined`); static `certified`; gap `undetermined` (`evidence = "against"`, `35/37` failed count checks at `n=20, 30`, `safe_interval = None`) |
| `B4_exact_0010_fstar` | `[0.001, 0.002]` `f*` | `[0.001, 0.002]` | `0.0` (`0` ULP; exact control) | Accepted (`ok = True`) | `NOT_REFUTED` (`violated = []`); Atlas `NOT_FOUND_IN_FAMILIES` (`0/2714` possible) | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")`; 0 counted res.; `bloch_block` fails closed (`undetermined`) | `undetermined` (`numerically_undetermined`); static `certified`; gap `undetermined` (0 res., `safe_interval = None`) |
| `B5_zero_Hz` | `[0.0, 77.811068]` Hz | `[0.0, 0.002]` | `-1.000e-3` | **Rejected** (`ToolError`, `W1` recorded) | **`PROVEN_INFEASIBLE`** (`W1`: complete gap cannot contain `f = 0`); session blocked | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")` | Blocked at `set_target` |
| `B6_neg_Hz` | `[-38.905534, 77.811068]` Hz | `[-0.001, 0.002]` | `-2.000e-3` | **Rejected** (`ToolError`, `W1` recorded) | **`PROVEN_INFEASIBLE`** (`W1`: complete gap cannot contain `f = 0`); session blocked | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")` | Blocked at `set_target` |
| `B7_equal_Hz` | `[77.811068, 77.811068]` Hz | `[0.002, 0.002]` | `+1.000e-3` | **Rejected** (`ToolError`, `W1` recorded) | **`PROVEN_INFEASIBLE`** (`W1`: gap upper edge not above lower edge); session blocked | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")` | Blocked at `set_target` |
| `B8_reversed_Hz` | `[77.811068, 42.796087]` Hz | `[0.002, 0.0011]` | `+1.000e-3` | **Rejected** (`ToolError`, `W1` recorded) | **`PROVEN_INFEASIBLE`** (`W1`: gap upper edge not above lower edge); session blocked | **Ineligible:** `ValueError("need f_hi > f_lo > zero_tol_f")` | Blocked at `set_target` |

**Secondary Checks S2 and S3:**
- **S2:** Across all four positive well-ordered cases (`B1`–`B4`), `bounds_verdict = "NOT_REFUTED"` (`violated = []`) is cleanly separated from the search-tier atlas estimate `NOT_FOUND_IN_FAMILIES` (`0/2714` cells possible) and from the Bloch numerical cutoff.
- **S3:** Across `B1`–`B4`, the static certification block passed identically (`verdict = "certified"`, `rung = [32, 48, 64]`, `max_rel_diff_vs_A1 = 0.0`), confirming every non-certification originated exclusively from the Bloch gap block.
- **Floating-point round-trip note:** In IEEE-754 float64 for PA12 at `a = 20 mm`, `0.0010 * c_t / a * a / c_t` round-tripped back to `0.001` identically (`0` ULP), matching `B4_exact_0010_fstar` (`0.001` in `f*` directly). For `0.0009`, the round-trip shifted by `-1` ULP to `0.0008999999999999999`. Both `B2` and `B4` confirm that equality `f*_lo == 0.001` is strictly excluded by `f_hi > f_lo > zero_tol_f`.

---

## 4. Split C: Geometrically Similar `6 x 6 x 6` Block Scaling (`lambda = a_2 / a_1 = 100`)

Boundary conditions: fixed bottom rigid plate, uniform axial displacement on bonded rigid top plate, traction-free lateral faces, small-strain linear elasticity of isotropic PA12 (`E_s = 1.70 GPa`, `nu_s = 0.39`, `rho_s = 1010 kg/m^3`), zero self-weight, zero viscoelastic damping. Homogenized `6 x 6 x 6` 3D FE solved at `m = 8` `hex8i` elements per cell edge (`352,947` DOF; residual `1.347e-15`), taking the less stiff of the two guarded `nu100` bounds (`nu_lower = 0.04150213`, giving `k* = 0.22511601570423548`, matching archived V5 `macro_design.json` to `0.0` relative difference).

| Quantity | Scaling Law | `a_0 = 20 mm` (`0.12 m` block) | `a = 2 m` (`12 m` block) | Measured Ratio (`2 m / 20 mm`) | Rel. Error vs. Theory |
|---|---|---|---|---|---|
| Requested gap band | `lambda^-1` | `11.50–14.95 kHz` | `115.0–149.5 Hz` | `1.000000e-2` | `0.0` |
| Certified safe gap interval | `lambda^-1` | `10.284–25.596 kHz` | `102.842–255.962 Hz` | `1.000000e-2` | `0.0` |
| Guarded effective `E100` | `lambda^0` | `63.759 MPa` | `63.759 MPa` | `1.0` | `0.0` |
| Guarded effective `G` | `lambda^0` | `2.493 MPa` | `2.493 MPa` | `1.0` | `0.0` |
| Guarded effective bulk `K` | `lambda^0` | `23.168 MPa` | `23.168 MPa` | `1.0` | `0.0` |
| Guarded `nu100` bounds | `lambda^0` | `[0.04150, 0.04394]` | `[0.04150, 0.04394]` | `1.0` | `0.0` |
| Solid fraction `phi` (extrap. [guarded]) | `lambda^0` | `0.23577` `[0.23550, 0.23604]` | `0.23577` `[0.23550, 0.23604]` | `1.0` | `0.0` |
| Whole-block axial stiffness `k_block` (3D FE, `m=8`) | `lambda^1` | `7.6539 kN/mm` (`7.6539 MN/m`) | `765.394 kN/mm` (`765.394 MN/m`) | `100.0` | `0.0` |
| Uniaxial stiffness estimate `6 E100 a` | `lambda^1` | `7.6511 kN/mm` (`7.6511 MN/m`) | `765.108 kN/mm` (`765.108 MN/m`) | `100.0` | `1.421e-16` |
| Axial deflection under fixed `W = 1.8 kN` | `lambda^-1` | `0.2352 mm` | `0.002352 mm` (`2.352 um`) | `1.000000e-2` | `0.0` |
| Axial deflection under fixed nominal stress `125 kPa` (`W = 1.8 kN` vs `18 MN`) | `lambda^1` (`strain ~ lambda^0 = 0.1960%`) | `0.2352 mm` | `23.517 mm` | `100.0` | `0.0` |
| Single-cell mass (extrap. `phi`) | `lambda^3` | `1.9050 g` | `1,905.01 kg` | `1.000000e6` | `1.164e-16` |
| `6 x 6 x 6` block mass (extrap. [guarded]) | `lambda^3` | `0.4115 kg` `[0.4110, 0.4119] kg` | `411.48 t` `[411.01, 411.95] t` | `1.000000e6` | `2.328e-16` |
| Outer envelope (`H`, `A`, `V`) | `lambda^1, lambda^2, lambda^3` | `0.12 m`, `0.0144 m^2`, `1.728e-3 m^3` | `12 m`, `144 m^2`, `1,728 m^3` | `100`, `10^4`, `10^6` | `0.0` |
| Effective self-weight stress `phi rho_s g H` | `lambda^1` | `0.280 kPa` (`solid: 1.189 kPa`) | `28.02 kPa` (`solid: 118.86 kPa`) | `100.0` | `1.421e-16` |
| Bar width `w a` / `as_built` offset `0.01 a` | `lambda^1` | `3.026 mm` / `0.20 mm` | `302.61 mm` / `20.0 mm` | `100.0` | `0.0` |

### Scope Boundary (No Compact Low-Frequency Device Claim)

Scaling the unit cell by `100x` shifts the certified band gap from `10.28–25.60 kHz` down to `102.8–256.0 Hz` strictly as a verification of physical-unit mapping and linear-elastic dimensional similarity. The scaled `6 x 6 x 6` block occupies a `12 m` cube (`1,728 m^3`), weighs `411.5 metric tonnes`, experiences `100x` higher self-weight stress (`28.0 kPa` effective / `118.9 kPa` solid-column vs `0.28 kPa` / `1.19 kPa`, neglected in the linear-elastic model), neglects PA12 frequency-dependent viscoelastic dispersion and damping, and exceeds fixed SLS build envelopes while scaling the `0.01 a` surface offset to `20 mm` (versus fixed `0.15 mm` SLS tolerance and `0.8 mm` minimum feature). Accordingly, **no compact low-frequency device is claimed or demonstrated**.
