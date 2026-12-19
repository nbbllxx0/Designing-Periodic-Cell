# Task T01 — Independent FE Backend Qualification Gate Record

**Overall Verdict:** `QUALIFIED (operator-approved governing G4 non-rigid f* & all-mode lambda dense cross-check)`
**Unamended Literal G4 All-Mode $f^*$ Pass:** `False` (transparently retained: $\Gamma$ rigid-body $\sqrt{\max(\lambda,0)}$ roundoff gives $|\Delta f^*|=5.01e-07 > 10^{-10}$, while governing non-rigid $|\Delta f^*|=2.64e-13$ and all-mode $|\Delta\lambda|=8.21e-12$ both pass $\le 10^{-10}$ under the binding 2026-12-11 operator ruling).
**Qualified Backend:** Native `scikit-fem` (`skfem 12.0.2`) + Intel MKL PARDISO (`pypardiso 0.4.7`) in designated `amm` interpreter (`Python 3.10.18`), zero `amm` imports.

## 1. Backend & Environment Availability
- **CPU:** 24 physical cores / 32 logical processors (`MKL_NUM_THREADS=16`, `MKL_CBWR=AUTO,STRICT`).
- **Host RAM (baseline):** 98152.1 MiB total (95.85 GiB), 81709.9 MiB available (79.79 GiB).
- **GPU VRAM (baseline via nvml):** NVIDIA GeForce RTX 4090 — 24564 MiB total, 22280 MiB free, 2284 MiB used.
- **Available native FE / solver libraries:** `skfem 12.0.2`, `pypardiso 0.4.7`, `scipy 1.15.3`, `numpy 2.2.6`, `torch 2.5.1+cu124`, `cupy 13.6.0`, `pyvista 0.46.3`, `pyamg 5.3.0`.
- **Not installed / inactive:** `dolfinx=None`, `petsc4py=None`, `slepc4py=None`, `gmsh=None`, `meshio=None`, Docker isolated DOLFINx daemon running = `False` (writable-mount launcher not invoked).

## 2. Gate Evaluation Summary (against `gate_protocol.json`)

| Gate | Status | Key Measured Quantities |
|---|---|---|
| `G1_periodic_pairing` | **PASS** | unmatched=0, s2s=0, max_dist=0.00e+00, bijections=True |
| `G2_hermitian_and_mass` | **PASS** | herm(K)=1.88e-16, herm(M)=7.68e-17, M_SPD=True, rigid_M_err=1.44e-15, homog_C_err=1.82e-14 (PARDISO mtype=[2], pert=0) |
| `G3_gamma_translations` | **PASS** | exact_3=True, max_rigid_f*=6.58e-08, max_|lam|=1.64e-13, min_f4=1.000219, neg_shift_cnt=0 |
| `G4_mode_indexing_and_eigensolver` | **PASS (governing criterion operator-approved)** | qual_bench max_res_K=4.55e-10 (77 shifts); incl_diag_n12 max_res_K=8.82e-10 (88 shifts, 108 incl. scaling; mismatch=0, odd=0, pert=0); n4_dense: nonrigid_f=2.64e-13 (PASS), all_lam=8.21e-12 (PASS), unamended_literal_all_f=5.01e-07 (FAIL at Gamma lambda=0, transparently disclosed); near_Gamma_class_only_ok=True (res_K=5.21e-07, excluded) |
| `G5_primary_Q2_hex_analytic_and_convergence` | **PASS** | Q2_n8 max_rel=7.83e-04 (T:7.83e-04, L:2.56e-04), graded=9.40e-04, min_RR_diff=+9.97e-09 (all 13 runs, at Q2_hex_scale_n12:K_gen; bench+diag=+5.05e-08), p_obs(Q2)=[3.9181, 3.9971] |
| `G5_auxiliary_P2_tet_kuhn6_n8` | **FAIL** | P2_tet_n8=1.97e-02 (T:1.97e-02, L:4.80e-03), p_obs(noncross7)=[3.8633, 3.9877], diag_n12=4.58e-03 |
| `G6_resource_headroom` | **PASS** | n12_peak_RAM=5030.8 MiB (6.16% of avail); CPU proc peak VRAM=0.0 MiB (GPU ctx=False, dev peak=2436.1 MiB, samples=128..36271 across 13 runs); GPU test: proc peak=508.2 MiB, dev peak=2796.1/24564 MiB, dev min free=21767.9 MiB, solo_compute=True (other C-only PIDs=0, other python GPU PIDs=0; torch alloc peak=66.3 MiB) |

## 3. Homogeneous Bloch Accuracy by Mesh and Wave Vector

| Case | Elem | $N_{\text{red}}$ | Wave Vector | `nev` | Max Rel Err (T) | Max Rel Err (L) | Min Signed Diff | Max Res ($\|r\|/\|Ku\|$) | Discrete Inertia | Continuum Count | Solve Time (s) | Peak Host RAM (MiB) | Proc Peak VRAM (MiB) | Dev Peak VRAM (MiB) | GPU Samples |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `Q2_hex_uniform_n4` | `hex2` | 1,536 | Gamma | 61 | 8.190e-03 | 3.754e-03 | +3.754e-03 | 4.59e-11 | PASS | MATCH | 5.33 | 337.9 | 0.0 | 2283.3 | 413 |
| `Q2_hex_uniform_n4` | `hex2` | 1,536 | R | 24 | 4.603e-04 | 1.264e-04 | +2.048e-04 | 2.98e-11 | PASS | MATCH | 4.05 | 337.9 | 0.0 | 2283.3 | 413 |
| `Q2_hex_uniform_n4` | `hex2` | 1,536 | K_gen | 38 | 1.111e-02 | 1.651e-03 | +8.048e-07 | 3.26e-11 | PASS | MATCH | 4.02 | 337.9 | 0.0 | 2283.3 | 413 |
| `Q2_hex_uniform_n6` | `hex2` | 5,184 | Gamma | 61 | 1.747e-03 | 7.904e-04 | +7.904e-04 | 1.20e-10 | PASS | MATCH | 21.86 | 645.6 | 0.0 | 2289.5 | 2397 |
| `Q2_hex_uniform_n6` | `hex2` | 5,184 | R | 24 | 9.348e-05 | 2.634e-05 | +4.267e-05 | 9.19e-11 | PASS | MATCH | 19.54 | 645.6 | 0.0 | 2289.5 | 2397 |
| `Q2_hex_uniform_n6` | `hex2` | 5,184 | K_gen | 38 | 2.391e-03 | 3.412e-04 | +1.594e-07 | 2.11e-10 | PASS | MATCH | 32.75 | 645.6 | 0.0 | 2289.5 | 2397 |
| `Q2_hex_uniform_n8` | `hex2` | 12,288 | Gamma | 61 | 5.700e-04 | 2.560e-04 | +2.560e-04 | 1.84e-10 | PASS | MATCH | 95.87 | 1440.3 | 0.0 | 2283.3 | 7472 |
| `Q2_hex_uniform_n8` | `hex2` | 12,288 | R | 24 | 2.988e-05 | 8.475e-06 | +1.373e-05 | 1.81e-10 | PASS | MATCH | 92.24 | 1440.3 | 0.0 | 2283.3 | 7472 |
| `Q2_hex_uniform_n8` | `hex2` | 12,288 | K_gen | 38 | 7.834e-04 | 1.097e-04 | +5.046e-08 | 2.64e-10 | PASS | MATCH | 43.60 | 1440.3 | 0.0 | 2283.3 | 7472 |
| `Q2_hex_graded_n8` | `hex2` | 12,288 | Gamma | 61 | 7.929e-04 | 3.972e-04 | +2.193e-04 | 2.91e-10 | PASS | MATCH | 164.47 | 1430.3 | 0.0 | 2410.5 | 11496 |
| `Q2_hex_graded_n8` | `hex2` | 12,288 | R | 24 | 3.703e-05 | 1.028e-05 | +1.630e-05 | 2.35e-10 | PASS | MATCH | 142.46 | 1430.3 | 0.0 | 2410.5 | 11496 |
| `Q2_hex_graded_n8` | `hex2` | 12,288 | K_gen | 38 | 9.395e-04 | 1.324e-04 | +6.115e-08 | 2.64e-10 | PASS | MATCH | 44.32 | 1430.3 | 0.0 | 2410.5 | 11496 |
| `P2_tet_uniform_n4` | `tet2` | 1,536 | Gamma | 61 | 8.388e-02 | 7.608e-02 | +3.687e-03 | 1.40e-10 | PASS | COARSE_SHIFT | 4.82 | 332.6 | 0.0 | 2313.9 | 326 |
| `P2_tet_uniform_n4` | `tet2` | 1,536 | R | 24 | 1.973e-02 | 5.652e-03 | +1.210e-03 | 6.63e-11 | PASS | MATCH | 3.17 | 332.6 | 0.0 | 2313.9 | 326 |
| `P2_tet_uniform_n4` | `tet2` | 1,536 | K_gen | 38 | 8.700e-02 | 6.192e-02 | +1.239e-05 | 4.41e-11 | PASS | COARSE_SHIFT | 2.96 | 332.6 | 0.0 | 2313.9 | 326 |
| `P2_tet_uniform_n6` | `tet2` | 5,184 | Gamma | 61 | 5.326e-02 | 7.600e-04 | +7.830e-04 | 2.63e-10 | PASS | MATCH | 25.41 | 540.4 | 0.0 | 2324.1 | 1491 |
| `P2_tet_uniform_n6` | `tet2` | 5,184 | R | 24 | 4.583e-03 | 1.242e-03 | +2.511e-04 | 8.85e-11 | PASS | MATCH | 10.94 | 540.4 | 0.0 | 2324.1 | 1491 |
| `P2_tet_uniform_n6` | `tet2` | 5,184 | K_gen | 38 | 3.102e-02 | 2.496e-02 | +2.472e-06 | 4.60e-11 | PASS | COARSE_SHIFT | 7.60 | 540.4 | 0.0 | 2324.1 | 1491 |
| `P2_tet_uniform_n8` | `tet2` | 12,288 | Gamma | 61 | 1.973e-02 | 2.501e-04 | +2.546e-04 | 4.55e-10 | PASS | MATCH | 121.99 | 1180.4 | 0.0 | 2324.1 | 6499 |
| `P2_tet_uniform_n8` | `tet2` | 12,288 | R | 24 | 1.557e-03 | 4.105e-04 | +8.088e-05 | 2.16e-10 | PASS | MATCH | 48.81 | 1180.4 | 0.0 | 2324.1 | 6499 |
| `P2_tet_uniform_n8` | `tet2` | 12,288 | K_gen | 38 | 1.217e-02 | 4.802e-03 | +7.850e-07 | 7.89e-11 | PASS | MATCH | 27.47 | 1180.4 | 0.0 | 2324.1 | 6499 |
| `P2_tet_uniform_n12_diag` | `tet2` | 41,472 | Gamma | 61 | 4.583e-03 | 5.090e-05 | +5.133e-05 | 6.56e-10 | PASS | MATCH | 507.51 | 4357.8 | 0.0 | 2436.1 | 36271 |
| `P2_tet_uniform_n12_diag` | `tet2` | 41,472 | R | 24 | 3.258e-04 | 8.383e-05 | +1.619e-05 | 8.82e-10 | PASS | MATCH | 504.82 | 4357.8 | 0.0 | 2436.1 | 36271 |
| `P2_tet_uniform_n12_diag` | `tet2` | 41,472 | K_gen | 38 | 2.974e-03 | 1.167e-05 | +1.555e-07 | 1.44e-10 | PASS | MATCH | 111.15 | 4357.8 | 0.0 | 2436.1 | 36271 |

## 4. Resource Scaling & Factorization Headroom Sweep (`Q2 hex`, complex $K_{\text{gen}}$, `nev=38`)

| $n$ | $N_{\text{red}}$ | $2N_{\text{real}}$ | `nnz(A_2N_up)` | Setup (s) | Factor (s) | Eigensolve (s) | Total (s) | PARDISO Peak (MiB) | Process Peak Host RAM (MiB) | Min Sys Avail RAM (MiB) | Proc Peak VRAM (MiB) | Dev Peak VRAM (MiB) | GPU Samples |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,536 | 3,072 | 590,310 | 0.38 | 0.08 | 2.49 | 4.04 | 54.2 | 254.5 | 81480.3 | 0.0 | 2313.9 | 128 |
| 6 | 5,184 | 10,368 | 1,993,294 | 1.13 | 0.23 | 31.19 | 34.17 | 245.8 | 634.3 | 81120.8 | 0.0 | 2324.1 | 1098 |
| 8 | 12,288 | 24,576 | 4,723,950 | 6.79 | 0.78 | 40.02 | 50.76 | 658.9 | 1429.8 | 80362.6 | 0.0 | 2324.1 | 1619 |
| 10 | 24,000 | 48,000 | 9,232,448 | 22.91 | 1.84 | 67.05 | 98.29 | 1347.8 | 2782.3 | 79054.5 | 0.0 | 2324.1 | 3138 |
| 12 | 41,472 | 82,944 | 15,951,240 | 42.01 | 5.08 | 136.81 | 200.44 | 2603.5 | 5030.8 | 76631.5 | 0.0 | 2324.1 | 6390 |

## 5. Observed Convergence Orders ($O(h^4)$ Verification)

| Mode Target | Q2 Hex `4->6` | Q2 Hex `6->8` | P2 Tet `4->6` | P2 Tet `6->8` | P2 Tet `8->12 (diag)` |
|---|---:|---:|---:|---:|---:|
| `Gamma_mode4_T_m100` | 3.843 | 3.918 | 3.821 | 3.905 | 3.950 |
| `Gamma_mode56_L_m100` | 3.843 | 3.918 | 3.751 | 3.863 | 3.926 |
| `R_mode1_T_shell1` | 3.931 | 3.965 | 3.848 | 3.920 | 3.958 |
| `R_mode17_L_shell1` | 3.868 | 3.942 | 3.880 | 3.938 | 3.968 |
| `Kgen_mode1_T_fund` | 3.994 | 3.997 | 3.972 | 3.986 | 3.993 |
| `Kgen_mode3_L_fund` | 3.992 | 3.996 | 3.975 | 3.988 | 3.994 |
| `Kgen_mode4_T_fold` | 3.892 | 3.945 | 3.893 | 3.945 | 3.972 |
| `Kgen_mode36_L_fold` | 3.889 | 3.943 | 2.241 | 5.729 | 14.847 |

## 6. Near-$\Gamma$ Acoustic Mode Non-Rigid Classification Check (Classification Only)
- Scope: `classification_only_not_residual_qualified_for_T15` (excluded from the G4 benchmark/diagnostic/scaling residual aggregate; **not** evidence of near-$\Gamma$ residual qualification for T15).
- Classification passed: `True` at $\mathbf{k}/\pi = [0.0005, 0.0, 0.0]$: `is_gamma=False`, `n_modes_below_1e3=3`, `n_rigid_found=0`, all three low-frequency acoustic modes retained in `max_rel_res_K_nonrigid`.
- Observed near-$\Gamma$ `max_rel_res_K_nonrigid` = `5.21e-07` (exceeds `1e-9` because $\|\mathbf{K}\mathbf{u}\|_2 = O(\lambda) \approx 4\times 10^{-6}$ amplifies $O(10^{-12})$ float64 residuals; dense LAPACK agreement is `max_abs_lam_diff=7.03e-12`, `max_abs_f_diff=4.95e-10`).

## 7. Operator Ruling (2026-12-11), Workspace Isolation & Minor Disclosures
- **Binding operator ruling (2026-12-11; all verified numerical measurements preserved unchanged with zero CPU or GPU benchmark reruns):**
  1. **G4 dense cross-check criterion (approved as governing):** Eigenvalue-space comparison ($|\Delta\lambda| \le 10^{-10}$, measured `8.21e-12`) together with non-rigid frequency comparison ($|\Delta f^*| \le 10^{-10}$, measured `2.64e-13`) is approved as the governing G4 dense cross-check criterion, while retaining the transparent disclosure that unamended literal $\sqrt{\max(\lambda,0)}$ roundoff at $\Gamma$ ($\lambda=0$) reached `5.01e-07`.
  2. **G6 resource headroom (accepted as sufficient):** The recorded host RAM (`5,030.8 MiB` peak at $n=12$, `6.16%` of `81,709.9 MiB` available) and RTX 4090 headroom measurements (`0.0 MiB` CPU process peak VRAM across all 13 CPU runs; standalone GPU smoke test `508.2 MiB` process peak, `2,796.1 / 24,564 MiB` device peak, `21,767.9 MiB` min free, `solo_compute=True`) are accepted as sufficient for this CPU FE backend (the pipeline runs one task at a time and normal Windows WDDM desktop GUI processes are expected).
  3. **Parent-repository bytecode waiver (waived):** The corrected `env_probe.py` and all T01 scripts import zero modules from the parent repository and enforce `-B` / `sys.dont_write_bytecode=True` to prevent recurrence. The three historical `amm/__pycache__` `.pyc` files created during attempt 0 before `-B` was added are formally waived under the 2026-12-11 operator ruling and remain untouched because workspace isolation strictly prohibits writing, moving, or deleting any file outside the run folder.
- **Minor notes retained (auxiliary coarse-tet continuum shifts):** Three auxiliary coarse-tet `(case, wave_vector)` entries in Section 3 show `COARSE_SHIFT` relative to fixed continuum reference counts while discrete Sylvester inertia matches computed discrete eigenvalues (`mismatch=0`, `odd=0`, `pert=0`): `P2_tet_uniform_n4:Gamma` at $f^*=1.935$ (`57` vs `61`), `P2_tet_uniform_n4:K_gen` at $f^*=1.202$ (`13` vs `15`) and $f^*=1.571$ (`34` vs `38`), and `P2_tet_uniform_n6:K_gen` at $f^*=1.571$ (`35` vs `38`). All three resolve cleanly to `MATCH` by $n=8$ and $n=12$, and every primary Q2 hexahedral case matches at all levels ($n=4, 6, 8$, graded $8$, $10$, $12$).
- **Gate clearance:** T01 clears (`QUALIFIED`) and unlocks downstream tasks `T14`, `T03`, `T15`, `T16`, `T17`, and `T08`.
