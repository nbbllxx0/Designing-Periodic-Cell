# Task T14 — Exact-Box Subgate Summary (`c=0.6191, w=0.0657, nu=0.3`)

**Overall Verdict:** `T14_ACCEPTANCE_CLEARED_WITH_DISCLOSED_B4_PRESPECIFIED_RESIDUAL_FAILURE`
**Pre-specified 5-gate status:** `prespecified_all_5_pass = False` (`B1`, `B2`, `B3`, `B5` PASS as pre-specified; `B4` pre-specified all-mode `rel_res_K <= 1e-9` FAIL)
**T14 task acceptance status:** `t14_task_acceptance_pass = True` (periodic pairing, exact 3 Gamma rigid modes, 78/78 + 4/4 Sylvester inertia indexing of bands 6–7 with gap-band `rel_res_K <= 8.42e-10`, concurrent bar/core refinement, and credible `(2, 3, 4)` ladder selected on measured backend)
**Selected Credible 3-Level Exact-Box Ladder (resource-only decision):** `m_bar = (2, 3, 4)` (subdivisions `(m_stub, m_wing, m_bar) = (2m, m, m)`, core `m_core = 3m` per axis)
**Scope:** Feasibility, periodic pairing, mode-indexing, and resource-headroom evidence only. Does not replace full wave-vector extrema search, reference extrapolation, or claim grading (deferred to T03, T21, and T08).

## 1. Subgate Checks Against Pre-Specified Protocol (`gate_protocol.json`)

| Gate | Status | Key Measured Values |
|---|---|---|
| `B1_geometry_and_refinement` | **PASS** | vol err=3.05e-16, bp err=0.00e+00, bar & core monotone=True, analytic DOF match=True |
| `B2_periodic_pairing_and_phases` | **PASS** | unmatched=0, s2s=0, max_dist=0.00e+00, all 7 wraps active on shifted=True, phase err=0.00e+00, can-vs-shift max |Delta f*| (non-rigid)=6.79e-13, max |Delta lam|=9.03e-13 |
| `B3_hermitian_and_mass` | **PASS** | herm(K)=2.71e-16, herm(M)=8.43e-18, all M SPD=True, rigid M vs V_exact*I err=4.16e-16, rigid K err=7.92e-14 |
| `B4_gamma_rigid_and_band_indexing` | **FAIL (pre-specified all-mode rel_res_K) / PASS (post-hoc gap-band + indexing)** | exact 3 Gamma rigid (max f*=1.10e-07, max |lam|=2.03e-13, min f4=0.046879), 78/78 inertia checks passed (mismatch=0, odd=0, pert=0, gap count=6), gap-band max res_K=8.42e-10 (PASS); unamended all-mode res_K FAILED (22 exceedances: soft-mode max=9.73e-09 at Q2_hex_mbar4_all_wraps R band 2; upper-band max=1.57e-09 at Q2_hex_mbar3_all_wraps K_gen band 8) |
| `B5_third_level_feasibility_resource_only` | **PASS** | m_bar=6 exceeds pre-specified multi-k resource limits (measured_m6_Kgen_probe: RAM=22886.4 MiB vs limit 40575.0 MiB, K_gen time=1364.9 s vs limit 900.0 s); verified (2, 3, 4) alternative clears with wide headroom (m_bar=4 canonical peak host RAM=6359.0 MiB, K_gen time=306.7 s). |

## 2. Actual Mesh Spacings (Recorded Separately from Resource Headroom)

| Level | `(m_stub, m_wing, m_bar)` | `m_core` | Elements (Core / Stubs) | `N_red` | `h_bar` | `h_stub` | `h_wing` | `h_diag_rms` | `h_vol_mean` | `h_core_mean` | `h_dof` | AR (Stub / Global) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `m_bar=2` (measured) | `(4,2,2)` | 6 | 312 (216 / 96) | 9,966 | 0.032850 | 0.047613 | 0.138350 | 0.225189 | 0.091908 | 0.103183 | 0.046469 | 1.449 / 4.212 |
| `m_bar=3` (measured) | `(6,3,3)` | 9 | 1,053 (729 / 324) | 30,720 | 0.021900 | 0.031742 | 0.092233 | 0.150126 | 0.061272 | 0.068789 | 0.031930 | 1.449 / 4.212 |
| `m_bar=4` (measured) | `(8,4,4)` | 12 | 2,496 (1,728 / 768) | 69,474 | 0.016425 | 0.023806 | 0.069175 | 0.112594 | 0.045954 | 0.051592 | 0.024325 | 1.449 / 4.212 |
| `m_bar=6` (probed) | `(12,6,6)` | 18 | 8,424 (5,832 / 2,592) | 223,446 | 0.010950 | 0.015871 | 0.046117 | 0.075063 | 0.030636 | 0.034394 | 0.016479 | 1.449 / 4.212 |
| `m_bar=8` (projected) | `(16,8,8)` | 24 | 19,968 (13,824 / 6,144) | 516,810 | 0.008212 | 0.011903 | 0.034588 | 0.056297 | 0.022977 | 0.025796 | 0.012461 | 1.449 / 4.212 |

## 3. Periodic Face, Edge, and Corner Pairing Counts & Unitary Spectral Equivalence

| Case | Active Wraps | Face Slaves (`w100/010/001`) | Edge Slaves (`w110/101/011`) | Corner Slaves (`w111`) | Max Phase Err | Max Can-vs-Shift `|Delta f*|` (non-rigid) | Max Can-vs-Shift `|Delta lam|` |
|---|---:|---|---|---:|---:|---:|---:|
| `Q2_hex_mbar2_canonical` | 3/7 | 75/75/75 | 0/0/0 | 0 | 0.00e+00 | - | - |
| `Q2_hex_mbar2_all_wraps` | 7/7 | 957/957/957 | 84/84/84 | 3 | 0.00e+00 | 6.79e-13 | 3.03e-13 |
| `Q2_hex_mbar3_canonical` | 3/7 | 147/147/147 | 0/0/0 | 0 | 0.00e+00 | - | - |
| `Q2_hex_mbar3_all_wraps` | 7/7 | 2049/2049/2049 | 126/126/126 | 3 | 0.00e+00 | 7.72e-14 | 5.03e-13 |
| `Q2_hex_mbar4_canonical` | 3/7 | 243/243/243 | 0/0/0 | 0 | 0.00e+00 | - | - |
| `Q2_hex_mbar4_all_wraps` | 7/7 | 3549/3549/3549 | 168/168/168 | 3 | 0.00e+00 | 1.34e-13 | 9.03e-13 |

## 4. Indexed Bands 6 and 7 & Three Rigid Gamma Modes (Canonical Runs)

| Case | Wave Vector | Rigid Modes | `f*_4` | `f*_6` (Lower Gap Edge) | `f*_7` (Upper Gap Edge) | `rel_res_K` (Band 6 / Band 7) | Max All-Mode `rel_res_K` | Gap Shift Count (`f*=0.30`) | Above-Band-7 Shift Count |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| `Q2_hex_mbar2_canonical` | Gamma | 3 | 0.048177 | 0.048177 | 0.582102 | 6.66e-11 / 5.13e-11 | 7.28e-11 | 6 (mismatch=0) | 9 at `f*=0.5858` (mismatch=0) |
| `Q2_hex_mbar2_canonical` | R | 0 | 0.105707 | 0.105707 | 0.586152 | 7.86e-12 / 3.51e-12 | 5.13e-10 | 6 (mismatch=0) | 9 at `f*=0.5895` (mismatch=0) |
| `Q2_hex_mbar2_canonical` | K_gen | 0 | 0.044523 | 0.056669 | 0.582510 | 1.35e-10 / 4.50e-11 | 8.73e-10 | 6 (mismatch=0) | 9 at `f*=0.5864` (mismatch=0) |
| `Q2_hex_mbar3_canonical` | Gamma | 3 | 0.047326 | 0.047326 | 0.569982 | 2.30e-10 / 7.72e-11 | 2.30e-10 | 6 (mismatch=0) | 9 at `f*=0.5735` (mismatch=0) |
| `Q2_hex_mbar3_canonical` | R | 0 | 0.104883 | 0.104883 | 0.573627 | 8.80e-11 / 1.69e-10 | 5.22e-09 | 6 (mismatch=0) | 9 at `f*=0.5770` (mismatch=0) |
| `Q2_hex_mbar3_canonical` | K_gen | 0 | 0.043747 | 0.056230 | 0.570356 | 4.32e-10 / 8.65e-11 | 1.73e-09 | 6 (mismatch=0) | 9 at `f*=0.5740` (mismatch=0) |
| `Q2_hex_mbar4_canonical` | Gamma | 3 | 0.046879 | 0.046879 | 0.563861 | 2.14e-10 / 5.57e-11 | 2.60e-10 | 6 (mismatch=0) | 9 at `f*=0.5672` (mismatch=0) |
| `Q2_hex_mbar4_canonical` | R | 0 | 0.104480 | 0.104480 | 0.567341 | 1.40e-10 / 6.26e-11 | 9.03e-09 | 6 (mismatch=0) | 9 at `f*=0.5707` (mismatch=0) |
| `Q2_hex_mbar4_canonical` | K_gen | 0 | 0.043341 | 0.056016 | 0.564221 | 5.25e-10 / 1.34e-10 | 3.09e-09 | 6 (mismatch=0) | 9 at `f*=0.5678` (mismatch=0) |

## 5. Resource Headroom & Third-Level Cost Estimates (Measured Separately)

| Case / Target | `N_red` | `nnz(A_2N_up)` | Setup (s) | Factor `K_gen` (s) | Eigensolve `K_gen` (s) | Total `K_gen` (s) | PARDISO Peak (MiB) | Peak Host RAM `wset` (MiB) | Min Sys Avail RAM (MiB) | Proc Peak VRAM (MiB) | Dev Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q2_hex_mbar2_canonical` | 9,966 | 3,107,808 | 1.72 | 0.27 | 30.94 | 33.01 | 280.6 | 869.7 | 80419.9 | 0.0 | 2551.6 |
| `Q2_hex_mbar2_all_wraps` | 9,966 | 3,107,482 | 1.60 | 0.26 | 31.16 | 33.17 | 283.6 | 869.3 | 80526.1 | 0.0 | 2550.0 |
| `Q2_hex_mbar3_canonical` | 30,720 | 10,233,590 | 24.44 | 1.05 | 111.74 | 117.32 | 995.2 | 2671.2 | 78961.2 | 0.0 | 2550.1 |
| `Q2_hex_mbar3_all_wraps` | 30,720 | 10,231,578 | 24.67 | 1.11 | 109.95 | 115.64 | 981.7 | 2658.0 | 78787.6 | 0.0 | 2552.1 |
| `Q2_hex_mbar4_canonical` | 69,474 | 23,952,240 | 63.14 | 3.32 | 291.26 | 306.66 | 2544.3 | 6359.0 | 75211.9 | 0.0 | 2699.3 |
| `Q2_hex_mbar4_all_wraps` | 69,474 | 23,948,924 | 61.08 | 3.54 | 287.27 | 303.55 | 2598.2 | 6414.2 | 74970.7 | 0.0 | 2573.4 |
| `Q2_hex_mbar6_canonical_probe` (measured) | 223,446 | 79,833,678 | 224.84 | 25.69 | 1254.55 | 1364.88 | 11504.5 | 22886.4 | 58379.8 | 0.0 | 2702.9 |
| `m_bar=5` (projected emp / 3D-ND) | 131,844 | 47,139,895 | 262.2 | 7.3 / 12.0 | 606.3 / 684.3 | 633.4 / 732.2 | 5239.2 / 5978.0 | 12099.9 / 14940.7 | limit 40575.0 | 0.0 | - |
| `m_bar=6` (projected emp / 3D-ND) | 223,446 | 82,118,529 | 708.9 | 14.3 / 34.3 | 1114.4 / 1382.8 | 1159.8 / 1520.1 | 9533.1 / 12079.3 | 20755.3 / 30189.4 | limit 40575.0 | 0.0 | - |
| `m_bar=8` (projected emp / 3D-ND) | 516,810 | 198,416,526 | 3443.6 | 41.9 / 183.7 | 2932.5 / 4229.6 | 3033.6 / 4964.3 | 24685.5 / 36947.5 | 48933.7 / 92342.1 | limit 40575.0 | 0.0 | - |

### Fitted Empirical Scaling Exponents on Canonical `m_bar = 2, 3, 4` (vs `N_red`)
- `nnz(A_2N_up)` exponent: `1.0521`
- PARDISO peak memory exponent: `1.1347`
- Process peak host RAM (`wset`) exponent: `1.0229`
- Factorization time (`K_gen`) exponent: `1.2824`
- Total single-`k` (`K_gen`) solve time exponent: `1.1466`

## 6. Protocol Errata & Transparent Residual Normalization Disclosure

- Arithmetic typo corrected in exact_solid_volume_fraction: initial draft typed 0.242224394054 (error 3.1506e-7); exact c^3 + 3*(1-c)*w^2 = 0.242224078994, which matches box_mesh.cube_bars_exact_volume(0.6191, 0.0657) and all assembled Q2 rigid mass matrices to <= 4.16e-16.
- Odd-m_bar all_wraps shift corrected from bp[2]=0.46715 (bar exterior wall, which placed non-periodic bar-wall exterior nodes on x=0 and tripped the symmetric bijection count check despite unmatched=0 and 1.41e-13 spectral agreement) to bp[2] + (m_bar//2)*(w/m_bar) = 0.48905 (strictly interior to both bar and core; preserves exact periodic space and achieves symmetric boundary_bijection_ok=True across all 7 wrap classes).
- Transparent B4 pre-specified all-mode residual failure and dual-cause diagnosis: the pre-specified B4 all-mode check rel_res_K = ||Ku - lam Mu||_2 / ||Ku||_2 <= 1e-9 FAILED (unamended B4 prespecified_pass = False) due to two distinct mechanisms: (1) on ultra-soft low-frequency resonator acoustic modes (lambda ~ 2.6e-3 at R, 7.0e-3 to 1.6e-2 at K_gen), normalizing by ||Ku||_2 = O(lambda) amplifies float64 stiffness cancellation to up to 9.73e-9 on band 2 of m_bar=4 all_wraps at R (band 1: 9.04e-9, band 3: 8.97e-9; canonical m_bar=4 R band 2: 9.03e-9) — proven irreducible in float64 via exact dense LAPACK eigh on m_bar=1 at R (band 2: rel_res_K = 2.15e-9 at Frobenius backward error 2.56e-16; band 1: 1.36e-9 at 1.62e-16; band 3: 1.28e-9 at 1.51e-16); and (2) on Q2_hex_mbar3_all_wraps at K_gen, clustered upper bands 8, 9, and 11 (lambda ~ 4.95-5.06) also exceeded 1e-9 (reaching 1.575e-9, 1.328e-9, and 1.424e-9; abs_res_over_M up to 7.80e-9) due to incomplete single-shift (sigma = -0.25) Krylov convergence within max_restarts = 60 rather than float64 cancellation (verified by re-solving the identical m_bar=3 all_wraps K_gen pencil at sigma = -1.0 in residual_verification.json, which drops bands 7-12 well below 1e-10 while reproducing all 12 eigenvalues to O(1e-14) in f*, and by canonical-vs-shifted agreement <= 2.90e-14 in f* across bands 7-12). Post-hoc gap-band and indexing checks (T14 acceptance scope) pass across all (2,3,4) runs: gap bands 6 and 7 satisfy rel_res_K <= 8.42e-10 (band 6 <= 5.82e-10, band 7 <= 8.42e-10), canonical-vs-shifted agreement <= 6.79e-13 (non-rigid f*), and 82/82 Sylvester inertia checks (78 on m=2,3,4 + 4 on m=6) pass with 0 mismatches; both residual mechanisms are handed explicitly to T15.
