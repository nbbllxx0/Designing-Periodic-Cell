# Task T07 Summary — Independent Exact-Geometry Curved PA12 Reference

**Overall Status:** `QUALIFIED` (all four Section 7.1 qualification prerequisites pass cleanly; zero protocol deviations; `ANALYSIS_PLAN.md` SHA-256 verified unchanged).  
**Primary Source:** `tasks/T07/t07_results.json`  
**Modal Handoff Manifest (T19):** `tasks/T07/modal_fields/manifest.json` (`93` modal `.npz` files + `4` mesh metadata `.npz` files; `handoff_qualified = True`).  
**Figure Data Handoff (T13):** `tasks/T07/figure_data/*.csv` (`5` CSV tables; `figure_files` left empty in T07).

## 1. Qualification Gate Summary (`tasks/T07/t07_results.json`)

| Prerequisite | Status | Key Measured Evidence |
|---|---|---|
| 1. Geometry, pairing, Hermitian/SPD | **PASS** | All 4 curved levels (`L1_s1`, `L2_s2`, `L3_compact`, `L3_s3`) watertight, constant Jacobian sign (min abs scaled Jacobian `0.6122 >= 0.50`), strict volume/area/interface decay (`vol_rel_err`: `5.462e-4 -> 3.435e-5 -> 6.796e-6`; `int_max`: `1.856e-4 -> 2.228e-5 -> 6.506e-6` on $11 \times 11$ per-face grid), `0` unmatched/ambiguous/slave-to-slave DOFs, max pair dist `0.0`, phase err `0.0`, max raw herm `K=1.68e-16`, `M=7.80e-18`, all $M$ SPD (`0` neg, `0` pert). |
| 2. T15 solver, inertia, brackets, cross-checks | **PASS** | `224/224` curved solves qualified (`57` full T15 certified + `167` screening verified), `1,307/1,307` Sylvester inertia shifts exact (`0` mismatch, `0` odd, `0` perturbed), `0` restart-cap hits, max `BE=1.27e-16`, max scaled residual `comp_BE=4.61e-15`, max M-solve res `4.68e-16`, max cert M-orth defect `3.65e-13`, max band 6/7 rel $f^*$ half-width `2.50e-10 <= 1e-8`, all Alt & ARPACK cross-checks on `L1_s1`/`L2_s2` `<= 7.76e-13` in $\lambda$ (`<= 1.26e-13` optical rel $f^*$). |
| 3. Discrete $O_h$ Bloch symmetry (`L1_s1`) | **PASS** | `max |Delta f*| = 4.513e-14 <= 1e-11` across bands 1–12 (`perm_xy`, `mirror_x`, `inversion` vs `K_gen`). |
| 4. Reference precision adequacy | **PASS** | Lower edge `u_ref/e = 1.356% <= 3%` (`u_sol/u_mesh = 1.61e-8`); upper edge `u_ref/e = 1.415% <= 3%` (`u_sol/u_mesh = 5.03e-10`); strict step shrinking on both ladders. |
| Resources (CPU-only) | **PASS** | Peak host RAM working set `34,319.1 MiB <= 36,537.6 MiB` cap (`L3_s3`); process GPU VRAM `0.0 MiB` (`any_gpu_ctx = False`). |

## 2. Curved-$Q_2$ Convergence Ladder & Conservative Reference Uncertainty

| Edge / Extremizer | `L1_s1` (400) | `L2_s2` (3,200) | `L3_compact` (7,416) | `L3_s3` (10,800) | `p_obs` (self-sim) | `u_mesh` | `u_sol` | `u_ref` (`%`) | Reference Band `I_ref` ($f^*$ / kHz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Lower (band 6 max, `R`) | `0.204235` | `0.199633` | `0.198676` | `0.198274` (`15.4279 kHz`) | `1.209` | `0.002688` | `4.32e-11` | `0.002688` (`1.36%`) | `[0.195586, 0.200961]` (`[15.2188, 15.6370] kHz`) |
| Upper (band 7 min, `X`) | `0.909147` | `0.890671` | `0.887300` | `0.884415` (`68.8173 kHz`) | `0.973` | `0.012511` | `6.29e-12` | `0.012511` (`1.41%`) | `[0.871905, 0.896926]` (`[67.8438, 69.7908] kHz`) |

Companion lower-edge Richardson diagnostic (`L1 -> L2 -> L3_s3`): `e_Rich = 0.196124` (`15.2606 kHz`); upper-edge Richardson omitted because `p_obs = 0.973 < 1.0` (conservative `2 * |Delta_23_s|` fallback triggered automatically per plan).

## 3. Verdicts Against Predeclared Section 7 Decision Rules

| Target / Question | Interval ($f^*$ / kHz) | Lower Margin ($f^*$ / kHz / `u_ref`) | Upper Margin ($f^*$ / kHz / `u_ref`) | Verdict |
|---|---|---|---|---|
| Archived PA12 Claim | `[0.449807, 0.539769]` (`[35.00, 42.00] kHz`) | `+0.251534` / `+19.57 kHz` / `93.6 u_ref` | `+0.344646` / `+26.82 kHz` / `27.5 u_ref` | **SUPPORTS** (`100%` claim inertia = 6) |
| `v15` Finer Certified Safe Interval (`n=30,40,60`) | `[0.207176, 0.865563]` (`[16.1206, 67.3504] kHz`) | `+0.008902` / `+0.6927 kHz` / `3.31 u_ref` | `+0.018853` / `+1.4670 kHz` / `1.51 u_ref` | **SUPPORTS** |
| `v6` Original Safe Interval (`n=20,30,40`) | `[0.212220, 0.849962]` (`[16.5131, 66.1365] kHz`) | `+0.013946` / `+1.0852 kHz` / `5.19 u_ref` | `+0.034453` / `+2.6808 kHz` / `2.75 u_ref` | **SUPPORTS** |
| `v6` Released / T05 Rescored (`n=20,30,40`) | `[0.212220, None]` (`[16.5131 kHz, withheld]`) | `+0.013946` / `+1.0852 kHz` / `5.19 u_ref` | withheld (drift toward claim) | **SUPPORTS** (resolved lower edge) |
| Off-path / `M-R` Extremum Stability (`R`/`X`) | `154` (`L1`), `49` (`L2`), `16` (`L3c`), `5` (`L3s`) | `max f6` strictly at `R` (`d6 = 0.0`) | `min f7` strictly at `X` (`d7 = 0.0`) | **SUPPORTS** (`Gamma-X` flatness `+1.120e-8`) |
| T19 / R4.2 Modal-Handoff Readiness | `93` `.npz` fields + `4` mesh metadata `.npz` | Indexed band 6–7 agreement (`below=6`) | Max M-orth defect `3.65e-13 <= 1e-11` | **QUALIFIED HANDOFF** |

## 4. Matched AMM `hex8i` Same-$\mathbf{k}$ Net Differences (vs. Curved-$Q_2$ `L3_s3`)

| AMM `hex8i` Resolution | `ndof` | Archived Repro Error (`lo` / `hi`) | Net Diff Band 6 at `R` ($f^*$ / kHz / `%`) | Net Diff Band 7 at `X` ($f^*$ / kHz / `%`) |
|---|---:|---|---|---|
| `n = 20` (53 $k$) | 8,118 | `8.99e-15` / `1.78e-15` | `+0.008171` / `+0.6358 kHz` / `+4.12%` | `+0.052049` / `+4.0500 kHz` / `+5.89%` |
| `n = 30` (53 $k$) | 23,328 | `6.86e-15` / `5.55e-16` | `+0.008902` / `+0.6927 kHz` / `+4.49%` | `+0.050188` / `+3.9052 kHz` / `+5.67%` |
| `n = 40` (53 $k$) | 50,682 | `7.99e-15` / `1.22e-15` | `+0.002101` / `+0.1635 kHz` / `+1.06%` | `+0.016109` / `+1.2535 kHz` / `+1.82%` |
| `n = 60` (4 $k$) | 156,834 | `1.42e-15` / `1.11e-15` | `+0.000663` / `+0.0516 kHz` / `+0.33%` | `+0.005826` / `+0.4533 kHz` / `+0.66%` |
