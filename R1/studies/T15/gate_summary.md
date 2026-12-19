# Task T15 — Independent Eigensolver & Indexed Inertia/Bracketing Subgate Record

**Overall Verdict:** `QUALIFIED (all 7 gates S1-S7 pass; zero excluded protocol criteria)`

## 1. Gate Summary (against `gate_protocol.json`, every listed criterion enforced)

| Gate | Status | Key Measured Quantities |
|---|---|---|
| `S1_hermitian_K_and_M` | **PASS** | max raw herm(K)=1.27e-16, herm(M)=9.15e-17 |
| `S2_positive_definite_M_and_mass_solves` | **PASS** | M_SPD=True (neg=0, pert=0), max M-solve res=4.12e-13 |
| `S3_rigid_modes_and_near_gamma_gating` | **PASS** | Gamma exact 3=True (max |lam|=1.56e-13, f*=7.92e-08); non-Gamma rigid=0, n_neg(0)=0 |
| `S4_cluster_multiplicities_and_index_completeness` | **PASS** | 124 shifts verified, mismatch=0, odd=0, pert=0 |
| `S5_certified_mode_and_cluster_brackets` | **PASS** | orth=1.83e-13, all_contained=True, n4_dense_RQ_100pct=True (raw dsygvd outside: 7: T01_Q2_n4_Gamma: 2, T01_Q2_n4_Kgen: 3, T01_Q2_n4_nearGamma: 2), rigid_0_in_bracket=True, max opt rel f* hw=3.40e-10, max ac abs f* hw=1.37e-08 |
| `S6_independent_solver_agreement_and_tighter_tolerance` | **PASS** | all_converged=True, per-mode=303/303 (primary) & 303/303 (alt), max BE=3.04e-15, max comp_BE(relK>1e-12)=1.88e-16, max lam>=1 relK=1.29e-12 (hom=8.49e-13; lam>=0.05 >1e-11: 6/294, max=1.48e-11), BK-vs-Alt lam=1.28e-12, n4 dense RQ lam=2.20e-13, BCC repro opt rel f*=6.78e-12 |
| `S7_resource_headroom_host_and_device` | **PASS** | peak RAM=3430.0 MiB (4.70% avail), PARDISO peak=1297.5 MiB, proc VRAM=0.0 MiB (dev peak 2498.9 MiB, min free 22065.1 MiB) |

## 2. Per-Pencil Verification Table

| Pencil | $N$ | `nev` | BK `restarts` (`stop`) | BK `max_relK` | BK `max_compBE` | BK `max_BE` | M-solve Res | Inertia Shifts (mm/pert) | ARPACK mm | BK vs Alt $|\Delta\lambda|$ | Opt rel $f^*$ HW | Ac abs $f^*$ HW | Peak RAM (MiB) | Proc VRAM (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `T01_Q2_n4_Gamma` | 1,536 | 61 | 14 (`converged_rel_K_and_be`) | 5.99e-13 | 3.82e-14 | 3.04e-15 | 4.16e-16 | 7 (0/0) | 5 | 2.13e-13 | 5.07e-13 | - | 331.8 | 0.0 |
| `T01_Q2_n4_R` | 1,536 | 24 | 6 (`converged_rel_K_and_be`) | 3.90e-13 | 1.94e-14 | 1.54e-15 | 1.55e-16 | 3 (0/0) | 0 | 2.84e-14 | 3.10e-13 | - | 337.1 | 0.0 |
| `T01_Q2_n4_Kgen` | 1,536 | 38 | 11 (`converged_rel_K_and_be`) | 6.30e-13 | 3.32e-14 | 2.27e-15 | 4.14e-16 | 38 (0/0) | 0 | 7.11e-14 | 3.63e-13 | - | 345.0 | 0.0 |
| `T01_Q2_n4_nearGamma` | 1,536 | 15 | 6 (`converged_comp_be_and_be`) | 8.31e-08 | 2.15e-15 | 1.56e-16 | 5.12e-16 | 6 (0/0) | 0 | 2.13e-14 | 7.38e-14 | 2.28e-11 | 340.5 | 0.0 |
| `T01_Q2_n8_Gamma` | 12,288 | 61 | 21 (`converged_rel_K_and_be`) | 8.08e-13 | 1.43e-14 | 4.03e-16 | 5.98e-16 | 7 (0/0) | 2 | 2.45e-13 | 6.83e-13 | - | 1528.6 | 0.0 |
| `T01_Q2_n8_R` | 12,288 | 24 | 6 (`converged_rel_K_and_be`) | 8.49e-13 | 1.11e-14 | 3.21e-16 | 2.22e-16 | 3 (0/0) | 0 | 2.13e-14 | 6.76e-13 | - | 1445.2 | 0.0 |
| `T01_Q2_n8_Kgen` | 12,288 | 38 | 11 (`converged_rel_K_and_be`) | 6.50e-13 | 2.36e-15 | 5.68e-17 | 4.07e-16 | 32 (0/0) | 0 | 5.68e-14 | 6.30e-13 | - | 1529.6 | 0.0 |
| `BCC_Q1_id_n20_nearGamma` | 9,798 | 16->17 | 6 (`converged_comp_be_and_be`) | 1.04e-08 | 3.65e-16 | 6.54e-18 | 4.43e-16 | 12 (0/0) | 0 | 4.97e-14 | 4.17e-12 | 2.03e-11 | 1119.5 | 0.0 |
| `BCC_Q2_fcm_n16_nearGamma` | 37,302 | 16->17 | 7 (`converged_comp_be_and_be`) | 8.09e-06 | 4.96e-16 | 2.29e-18 | 4.12e-13 | 9 (0/0) | 0 | 7.11e-14 | 3.40e-10 | 1.37e-08 | 3430.0 | 0.0 |
| `BCC_Q2_fcm_n16_Gamma` | 37,302 | 16->17 | 6 (`converged_comp_be_and_be`) | 1.41e-11 | 5.02e-16 | 1.76e-18 | 4.12e-13 | 7 (0/0) | 0 | 1.28e-12 | 3.22e-10 | - | 3274.7 | 0.0 |

## 3. Historical Near-Gamma BCC Same-Pencil Re-Solve & Bracketing Summary

### `BCC_Q1_id_n20_nearGamma` ($N = 9,798$)
- **Band 1:** $\lambda_1 = 3.405793240104e-05$ ($f_1^* = 1.521670169788e-03$), `rel_K` = `1.036e-08`, `comp_BE` = `1.106e-16`, `cancel_scale` = `2.080e-08`, `BE` = `3.739e-18`, certified $\Delta\lambda = \pm9.080e-13$ ($f_1^*$ half-width = `2.028e-11`).
- **Bounding band 12:** $f_{12}^* = 0.363528067717$, `rel_K` = `1.418e-13`, `comp_BE` = `8.641e-17`, certified $\Delta\lambda = \pm9.588e-13$ (rel $f^*$ half-width = `2.466e-13`).
- **Bounding band 13:** $f_{13}^* = 0.828382881254$, `rel_K` = `9.097e-14`, `comp_BE` = `2.821e-16`, certified $\Delta\lambda = \pm1.624e-12$ (rel $f^*$ half-width = `8.048e-14`).
- **vs `historical_AMM_Q1_id_n20`:** hist `rel_res[1]` = `3.234e-08` (iters=600), hist `rel_res[12,13]` = `(5.095e-13, 1.524e-13)`, $\Delta f_1^* = -5.119e-13$, $\Delta f_{12}^* = -2.609e-15$, $\Delta f_{13}^* = -1.110e-16$, max optical rel $f^*$ diff = `2.194e-14`.
- **vs `historical_DOLFINx_Q1_id_n20`:** hist `rel_res[1]` = `5.958e-08` (iters=11), hist `rel_res[12,13]` = `(5.551e-10, 3.808e-10)`, $\Delta f_1^* = +1.836e-11$, $\Delta f_{12}^* = +7.555e-14$, $\Delta f_{13}^* = +3.453e-14$, max optical rel $f^*$ diff = `3.131e-12`.

### `BCC_Q2_fcm_n16_nearGamma` ($N = 37,302$)
- **Band 1:** $\lambda_1 = 1.794015881868e-07$ ($f_1^* = 1.104395247503e-04$), `rel_K` = `8.098e-06`, `comp_BE` = `1.141e-16`, `cancel_scale` = `1.576e-05`, `BE` = `1.859e-18`, certified $\Delta\lambda = \pm4.437e-11$ ($f_1^*$ half-width = `1.366e-08`).
- **Bounding band 12:** $f_{12}^* = 0.353332360476$, `rel_K` = `1.019e-12`, `comp_BE` = `1.454e-16`, certified $\Delta\lambda = \pm3.342e-11$ (rel $f^*$ half-width = `9.100e-12`).
- **Bounding band 13:** $f_{13}^* = 0.786248998774$, `rel_K` = `6.062e-13`, `comp_BE` = `4.419e-16`, certified $\Delta\lambda = \pm1.374e-10$ (rel $f^*$ half-width = `7.553e-12`).
- **vs `historical_DOLFINx_Q2_fcm_n16`:** hist `rel_res[1]` = `9.524e-06` (iters=60), hist `rel_res[12,13]` = `(5.332e-11, 4.451e-11)`, $\Delta f_1^* = -3.268e-10$, $\Delta f_{12}^* = -6.495e-14$, $\Delta f_{13}^* = -5.984e-14$, max optical rel $f^*$ diff = `6.776e-12`.

### `BCC_Q2_fcm_n16_Gamma` ($N = 37,302$)
- **Band 1:** $\lambda_1 = -1.558521675257e-13$ ($f_1^* = 0.000000000000e+00$), `rel_K` = `9.936e-01`, `comp_BE` = `1.366e-16`, `cancel_scale` = `1.615e+00`, `BE` = `2.095e-18`, certified $\Delta\lambda = \pm4.689e-11$ ($f_1^*$ half-width = `8.913e-07`).
- **Bounding band 12:** $f_{12}^* = 0.353332394742$, `rel_K` = `1.012e-12`, `comp_BE` = `1.523e-16`, certified $\Delta\lambda = \pm3.294e-11$ (rel $f^*$ half-width = `8.969e-12`).
- **Bounding band 13:** $f_{13}^* = 0.786248885062$, `rel_K` = `6.263e-13`, `comp_BE` = `4.317e-16`, certified $\Delta\lambda = \pm1.433e-10$ (rel $f^*$ half-width = `7.879e-12`).
- **vs `historical_DOLFINx_Q2_fcm_n16`:** hist `rel_res[1]` = `1.000e+00` (iters=9), hist `rel_res[12,13]` = `(1.375e-10, 5.521e-11)`, $\Delta f_1^* = +0.000e+00$, $\Delta f_{12}^* = -1.197e-13$, $\Delta f_{13}^* = -6.339e-14$, max optical rel $f^*$ diff = `5.503e-12`.

## 4. Key Numerical & Diagnostic Findings for Downstream Worklist

1. **MKL PARDISO `mtype=-2` pivot-perturbation threshold on finite-cell $Q_2$ pencils:** Default `mtype=-2` (`iparm(1)=0` -> `iparm(10)=8`, $10^{-8}$ threshold) perturbed 555 pivots in $K + 0.01 M$ and 4,240 pivots in $M$ on `BCC_Q2_fcm_n16` because partial voxels yield $\operatorname{diag}(M)$ down to $3.34\times 10^{-11}$ and $\operatorname{diag}(K)$ down to $7.20\times 10^{-7}$. Initializing PARDISO via `pardisoinit` with `iparm(10)=13` ($10^{-13}$ for $K - \sigma M$) and `iparm(10)=14` ($10^{-14}$ for $M$ inertia), `iparm(11)=1` (scaling), `iparm(13)=1` (weighted matching), `iparm(8)=2` (iterative refinement), and `mtype=2` (SPD Cholesky) for $M$ mass solves eliminated **every** perturbed pivot (`0/124` inertia shifts perturbed; `M` inertia `n_pos=37,302, n_neg=0, pert=0`; mass-solve residual $\le 4.12e-13$).
2. **Single-vector ARPACK drops high-multiplicity copies; Sylvester inertia catches them:** On `T01_Q2_n4_Gamma` and `T01_Q2_n8_Gamma` (clusters `[3, 12, 12, 12, 16, 6]`), single-vector `ARPACKShiftInvert` achieved `<= 2.2e-13` residuals yet dropped 5 and 2 degenerate copies (`arpack_max_mismatch = 5, 2`), immediately flagged by Sylvester inertia. Both block Krylov configurations (`BlockKrylovTight` and `BlockShiftInvertAlt`) captured every copy with `0/124` inertia mismatches and zero restart-cap hits.
3. **Closed-cluster top boundary required on BCC:** Historical `nev = below_band + 4 = 16` splits BCC's cubic triplet `[15, 16, 17]`. Automatically extending the certified window to `nev = 17` closes the triplet and yields exact two-sided Sylvester inertia counts (`mismatch = 0`) and 100% strict Weyl/Parlett cluster-bracket containment on every cluster.
4. **Componentwise float64 SpMV cancellation accounts for near-$\Gamma$ and soft-rotational unscaled residual behavior:** On `BCC_Q2_fcm_n16_nearGamma` band 1 ($\lambda_1 = 1.794\times 10^{-7}$), the IEEE-754 float64 SpMV cancellation scale is $\epsilon_{\text{mach}}(\||K||u|\|_2 + |\lambda_1|\||M||u|\|_2)/\|Ku\|_2 = 1.58e-05$. All four tested standard-precision shift-invert runs reach sub-ulp componentwise backward error (`comp_BE` = `1.14e-16` for primary block Krylov) while unscaled $\|r\|_2/\|Ku\|_2$ levels off at `8.09e-06` (primary), `8.02e-06` (alternate config), `7.27e-06` (ARPACK $\sigma=-0.01$), and `6.34e-06` (ARPACK $\sigma=0$), comparable to historical DOLFINx `9.52e-06`. Likewise, across all 294 modes with $\lambda \ge 0.05$, every mode with $\lambda \ge 1.0$ (including all BCC bounding bands 12 & 13 and all homogeneous optical modes) achieves unscaled `rel_K <= 1.29e-12`, and only `6/294` modes exceed `1e-11` — exclusively the soft rotational triplet (bands 4–6, $\lambda=0.118$) on the two BCC $Q_2$ pencils (`<= 1.48e-11`, where float64 cancellation scale is `2.28e-11`–`2.56e-11` and `comp_BE <= 1.45e-16`). Certified $M^{-1}$-norm brackets bound `BCC_Q2_fcm_n16_nearGamma` $f_1^*$ to $\pm 1.37e-08$ absolute and bounding bands 12 & 13 to $\pm 9.10e-12$ and $\pm 7.55e-12$ relative.
5. **Dense LAPACK Rayleigh-quotient vs raw `dsygvd`/`zhegvd` containment:** On the four $n=4$ pencils ($N=1{,}536$), 100% of dense LAPACK Rayleigh quotients $v^H K v / v^H M v$ fall inside the certified brackets (`all_n4_literal_dense_rayleigh_modes_inside_certified_brackets = True`), whereas `7` raw LAPACK generalized eigenvalues (`T01_Q2_n4_Gamma: 2, T01_Q2_n4_Kgen: 3, T01_Q2_n4_nearGamma: 2`) sit outside the ultra-tight `O(1e-13)` brackets due to $O(10^{-12})$ dense Cholesky-reduction drift (max raw-vs-Rayleigh drift `3.58e-12`).
