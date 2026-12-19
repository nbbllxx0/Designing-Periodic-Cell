# Task T16 — PA12 Curved Geometry Subgate Summary (`c=0.356522, w=0.108696, nu=0.39`)

**Overall Verdict:** `T16_QUALIFIED_PA12_CURVED_Q2_THREE_LEVEL_PATH`
**All 5 Pre-Specified Gates Pass:** `True`
**Selected Credible 3-Level Curved Q2 Ladder:** `L1_s1 (1,1,1,1,2) -> L2_s2 (2,2,2,2,4) -> L3_compact (3,2,3,2,5)`
**Geometry Construction:** Direct analytic equations of the central sphere (`r_s = c = 0.356522`) and three orthogonal circular cylinders (`r_l = w/2 = 0.054348`) via an `O_h`-symmetric 32-block-per-octant (256-block full cell) curved isoparametric `MeshHex2` (`ElementHex2`, `intorder=5`) in scikit-fem. Neither shared-voxel geometry nor exported STL is used.

## 1. Pre-Specified Subgate Checks (`gate_protocol.json`)

| Gate | Status | Key Measured Values |
|---|---|---|
| `C1_geometry_and_discrepancy_decay` | **PASS** | watertight=True, node_mismatch=3.33e-16, const_jac_sign=True, min_scaled_jac=0.6122, trans_lig=[4, 8, 12], vol_rel_err=5.462e-04->3.435e-05->6.796e-06, int_max=1.856e-04->2.228e-05->6.506e-06 |
| `C2_periodic_pairing_and_phases` | **PASS** | unmatched=0, s2s=0, max_dist=1.12e-16, all_7_wraps_shifted=True, phase_err=0.00e+00, can_vs_shift max |Delta f*|=8.85e-14, max |Delta lam|=8.06e-13 |
| `C3_hermitian_and_mass` | **PASS** | herm(K)=1.79e-16, herm(M)=1.81e-17, all_M_SPD=True, rigid_M_vs_Vmesh=2.50e-16, rigid_K=1.60e-14 |
| `C4_gamma_rigid_and_band_indexing` | **PASS** | 3_Gamma_rigid=True (max f*=8.59e-08, max |lam|=1.05e-13, min f4=0.160586), inertia=50/50 (gap=6 all=True), max res_sum=2.36e-10, max abs_res_M=4.43e-10, max res_K(6,7)=3.35e-11, L1 2shift_vs_1shift |Delta f*|=4.77e-14 |
| `C5_third_level_forecast_resource_only` | **PASS** | L3_s3 K_gen probe: RAM=31805.2 MiB (limit 36537.6), time=940.42s (limit 900s); L3_compact K_gen probe: RAM=20678.9 MiB, time=492.20s, inertia_ok=True, gap6=True; proc_vram=0.0 MiB |

## 2. Analytic-Domain vs Curved Q2 Mesh Discrepancy & Transverse Ligament Refinement

| Level | `(m_h,m_r,m_1,m_s,m_lig)` | Elements | `N_red` | Trans Lig Hexes (Q2 Nodes) | Circ Arcs | Axial Hexes | `h_lig_trans_max` | `h_sph_max` | Min Scaled Jac | Vol Rel Err | Free Area Rel Err | Max Interface Err (Sph / Cyl) | RMS Interface Err |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `L1_s1_canonical` | `(1,1,1,1,2)` | 400 | 10,662 | 4 (9) | 8 | 2 | 0.03152 | 0.23876 | 0.6846 | 5.462e-04 | 3.449e-04 | 1.856e-04 (1.86e-04 / 3.63e-05) | 7.558e-05 |
| `L_mid_canonical` | `(2,1,2,1,3)` | 1,760 | 45,786 | 6 (13) | 16 | 3 | 0.03152 | 0.12114 | 0.6299 | 3.435e-05 | 2.191e-05 | 2.228e-05 (2.23e-05 / 2.31e-06) | 5.569e-06 |
| `L2_s2_canonical` | `(2,2,2,2,4)` | 3,200 | 80,946 | 8 (17) | 16 | 4 | 0.01576 | 0.12114 | 0.6299 | 3.435e-05 | 2.191e-05 | 2.228e-05 (2.23e-05 / 2.31e-06) | 5.569e-06 |
| `L3_compact_geom_only` | `(3,2,3,2,5)` | 7,416 | 186,342 | 10 (21) | 24 | 5 | 0.01576 | 0.08098 | 0.6122 | 6.796e-06 | 4.343e-06 | 6.506e-06 (6.51e-06 / 4.58e-07) | 1.353e-06 |
| `L3_s3_geom_only` | `(3,3,3,3,6)` | 10,800 | 268,446 | 12 (25) | 24 | 6 | 0.01051 | 0.08098 | 0.6122 | 6.796e-06 | 4.343e-06 | 6.506e-06 (6.51e-06 / 4.58e-07) | 1.353e-06 |

## 3. Periodic Pairing & Canonical-vs-Shifted Unitary Spectral Equivalence

| Case | Active Wraps | Face Slaves (`w100/010/001`) | Edge Slaves (`w110/101/011`) | Corner (`w111`) | Max Pair Dist | Max Phase Err | Can-vs-Shift `|Delta f*|` (non-rigid) | Can-vs-Shift `|Delta lam|` |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `L1_s1_canonical` | 3/7 | 171/171/171 | 0/0/0 | 0 | 0.00e+00 | 0.00e+00 | - | - |
| `L1_s1_all_wraps` | 7/7 | 1029/1029/1029 | 60/60/60 | 3 | 1.96e-17 | 0.00e+00 | 6.95e-14 | 2.08e-13 |
| `L2_s2_canonical` | 3/7 | 627/627/627 | 0/0/0 | 0 | 0.00e+00 | 0.00e+00 | - | - |
| `L2_s2_all_wraps` | 7/7 | 3981/3981/3981 | 120/120/120 | 3 | 1.12e-16 | 0.00e+00 | 8.85e-14 | 8.06e-13 |

## 4. Indexed Bands 6 and 7 & Three Gamma Translations (T01 Wave Vectors)

| Case | Wave Vector | Rigid Modes | `f*_4` | `f*_6` (Lower Gap Edge) | `f*_7` (Upper Gap Edge) | `res_K` (Band 6 / Band 7) | Max `res_sum` / `abs_res_M` | Gap Count (`f*=0.50`) | Above-Band-7 Count |
|---|---|---:|---:|---:|---:|---|---|---|
| `L1_s1_canonical` | `Gamma` | 3 | 0.167590 | 0.167590 | 0.909147 | 2.72e-11 / 2.86e-12 | 1.36e-11 / 9.60e-11 | 6 (mm=0) | 9 at `f*=0.9762` (mm=0) |
| `L1_s1_canonical` | `R` | 0 | 0.204235 | 0.204235 | 1.019955 | 7.10e-12 / 8.75e-13 | 5.87e-11 / 1.47e-11 | 6 (mm=0) | 9 at `f*=1.0520` (mm=0) |
| `L1_s1_canonical` | `K_gen` | 0 | 0.151728 | 0.162519 | 0.914849 | 1.23e-11 / 7.09e-12 | 4.03e-11 / 4.43e-10 | 6 (mm=0) | 7 at `f*=0.9192` (mm=0) |
| `L_mid_canonical` | `Gamma` | 3 | 0.163349 | 0.163349 | 0.899329 | 3.35e-11 / 5.12e-12 | 4.52e-11 / 7.48e-11 | 6 (mm=0) | 9 at `f*=0.9609` (mm=0) |
| `L_mid_canonical` | `R` | 0 | 0.200898 | 0.200898 | 1.000209 | 1.90e-11 / 7.04e-12 | 2.03e-10 / 2.07e-10 | 6 (mm=0) | 9 at `f*=1.0307` (mm=0) |
| `L_mid_canonical` | `K_gen` | 0 | 0.147946 | 0.158442 | 0.904821 | 2.82e-11 / 6.54e-12 | 1.52e-10 / 4.12e-10 | 6 (mm=0) | 7 at `f*=0.9090` (mm=0) |
| `L2_s2_canonical` | `Gamma` | 3 | 0.160586 | 0.160586 | 0.890671 | 2.15e-11 / 3.81e-12 | 1.08e-11 / 1.75e-10 | 6 (mm=0) | 9 at `f*=0.9478` (mm=0) |
| `L2_s2_canonical` | `R` | 0 | 0.199633 | 0.199633 | 0.983444 | 2.31e-11 / 5.68e-12 | 2.36e-10 / 1.43e-10 | 6 (mm=0) | 9 at `f*=1.0129` (mm=0) |
| `L2_s2_canonical` | `K_gen` | 0 | 0.145487 | 0.155781 | 0.895969 | 3.08e-11 / 9.10e-12 | 1.73e-10 / 2.57e-10 | 6 (mm=0) | 7 at `f*=0.9000` (mm=0) |
| `L3_compact_Kgen_probe` | `K_gen` | 0 | 0.144222 | 0.154415 | 0.892519 | 6.84e-11 / 9.32e-12 | 3.26e-10 / 1.98e-10 | 6 (mm=0) | 7 at `f*=0.8965` (mm=0) |
| `L3_s3_Kgen_probe` | `K_gen` | 0 | 0.143430 | 0.153558 | 0.889571 | 8.48e-11 / 7.68e-12 | 3.81e-10 / 1.49e-10 | 6 (mm=0) | 7 at `f*=0.8935` (mm=0) |

## 5. Resource Headroom & Third-Level Forecast (`K_gen` Complex Bloch Solve)

| Case / Forecast | `N_red` | `nnz(A_2N_up)` | Setup (s) | Factor Low/Gap (s) | Eigensolve `K_gen` (s) | Total `K_gen` (s) | PARDISO Peak (MiB) | Peak Host `wset` (MiB) | Min Sys Avail (MiB) | Proc Peak VRAM (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `L1_s1_canonical` (measured) | 10,662 | 3,795,190 | 2.09 | 0.36 / 0.25 | 12.70 | 15.10 | 399.8 | 967.3 | 72171.6 | 0.0 |
| `L1_s1_all_wraps` (measured) | 10,662 | 3,795,120 | 2.01 | 0.35 / 0.25 | 12.56 | 14.95 | 394.0 | 952.9 | 72189.8 | 0.0 |
| `L_mid_canonical` (measured) | 45,786 | 16,599,810 | 43.87 | 3.03 / 2.53 | 65.54 | 79.06 | 2113.8 | 4237.7 | 68970.8 | 0.0 |
| `L2_s2_canonical` (measured) | 80,946 | 29,961,826 | 80.64 | 8.01 / 7.42 | 134.47 | 169.36 | 4161.7 | 7972.5 | 65331.7 | 0.0 |
| `L2_s2_all_wraps` (measured) | 80,946 | 29,961,494 | 82.07 | 7.79 / 6.96 | 139.08 | 172.65 | 4121.9 | 7959.8 | 65389.7 | 0.0 |
| `L3_compact` (forecast emp / 3D-ND) | 186,342 | 69,708,260 / 68,973,718 | 459.1 | 27.1 / 42.4 | 344.0 / 408.7 | 437.1 / 571.8 | 10793.6 / 12650.0 | 18570.6 / 24233.4 | limit 36537.6 | 0.0 |
| `L3_s3` (forecast emp / 3D-ND) | 268,446 | 101,083,218 / 99,364,173 | 905.3 | 47.1 / 88.1 | 524.7 / 665.0 | 672.8 / 1001.5 | 16443.8 / 20581.9 | 27099.3 / 39428.5 | limit 36537.6 | 0.0 |
| `L3_compact_Kgen_probe` (MEASURED) | 186,342 | 69,323,432 | 199.29 | 37.03 / 34.91 | 337.17 | 492.20 | 12097.2 | 20678.9 | 52356.5 | 0.0 |
| `L3_s3_Kgen_probe` (MEASURED) | 268,446 | 100,675,872 | 291.36 | 74.43 / 71.39 | 630.52 | 940.42 | 19296.2 | 31805.2 | 41307.6 | 0.0 |

### Fitted Empirical Power-Law Exponents vs `N_red` (Anchored on `L1_s1`, `L_mid`, `L2_s2` Canonical)
- `nnz_upper_2n` exponent: `1.018`
- `t_setup_s` exponent: `1.8598`
- `t_factor_low_s` exponent: `1.5162`
- `t_factor_gap_s` exponent: `1.6595`
- `t_eigensolve_Kgen_s` exponent: `1.1565`
- `t_total_Kgen_s` exponent: `1.1815`
- `pardiso_peak_mib` exponent: `1.1532`
- `peak_host_wset_mib` exponent: `1.0352`

