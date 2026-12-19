# Task T17 — BCC Curved Geometry Subgate Summary (`R=0.27, r=0.06, nu=0.342`)

**Overall Verdict:** `T17_QUALIFIED_BCC_CURVED_Q2_THREE_LEVEL_PATH`
**All 5 Pre-Specified Gates Pass:** `True`
**Selected Credible 3-Level Curved Q2 Ladder:** `L1_s1 (1,1,1,1) -> L2_s2 (2,2,2,2) -> L3_s3 (3,3,3,3)`
**Geometry Construction:** Direct analytic equations of the 9 BCC nodal spheres (`R = 0.27`) and 4 capped body-diagonal cylindrical struts (`r = 0.06`) via an `O_h`- and BCC-inversion-symmetric 39-block-per-octant (312-block full cell) curved isoparametric `MeshHex2` (`ElementHex2`, `intorder=5`) in scikit-fem. Neither shared-voxel geometry nor exported STL is used.

## 1. Pre-Specified Subgate Checks (`gate_protocol.json`)

| Gate | Status | Key Measured Values |
|---|---|---|
| `C1_geometry_and_discrepancy_decay` | **PASS** | intersections_clean=True, watertight=True, node_mismatch=2.22e-16, const_jac_sign=True, min_scaled_jac=0.6664, trans_strut=[4, 8, 12], vol_rel_err=8.974e-04->5.620e-05->1.112e-05, int_max=2.699e-04->3.397e-05->1.089e-05 |
| `C2_periodic_pairing_and_phases` | **PASS** | unmatched=0, s2s=0, max_dist=1.12e-16, all_7_wraps_can=True, distinct_4_wraps_shift=True, phase_err=0.00e+00, can_vs_shift max |Delta f*|=2.09e-14, max |Delta lam|=3.66e-13 |
| `C3_hermitian_and_mass` | **PASS** | herm(K)=1.59e-16, herm(M)=6.90e-17, all_M_SPD=True, rigid_M_vs_Vmesh=2.22e-16, rigid_K=7.33e-15 |
| `C4_gamma_rigid_and_band_indexing` | **PASS** | 3_Gamma_rigid=True (max f*=4.71e-08, max |lam|=5.76e-14, min f4=0.088038), inertia=50/50 (gap=12 all=True), max res_sum=8.69e-11, max abs_res_M=1.71e-10, max res_K(12,13)=7.01e-11, L1 2shift_vs_1shift |Delta f*|=2.67e-14 |
| `C5_third_level_forecast_resource_only` | **PASS** | L3_s3 K_gen probe: RAM=20263.4 MiB (limit 34435.5), time=338.06s (limit 900s), inertia_ok=True, gap12=True; proc_vram=0.0 MiB |

## 2. Analytic-Domain vs Curved Q2 Mesh Discrepancy & Local Strut Refinement

| Level | `(m_c,m_r,m_in,m_ax)` | Elements | `N_red` | Trans Strut Hexes (Q2 Nodes) | Circ Arcs | Full-Strut Axial | `h_strut_trans_max` | `h_sph_max` | Min Scaled Jac | Vol Rel Err | Free Area Rel Err | Max Interface Err (Sph / Cyl) | RMS Interface Err |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `L1_s1_canonical` | `(1,1,1,1)` | 312 | 8,670 | 4 (9) | 6 | 2 | 0.03060 | 0.20665 | 0.7047 | 8.974e-04 | 5.479e-04 | 2.699e-04 (2.70e-04 / 1.24e-04) | 1.140e-04 |
| `L_mid_canonical` | `(2,1,2,2)` | 1,728 | 46,230 | 6 (13) | 12 | 4 | 0.03060 | 0.10535 | 0.6797 | 5.620e-05 | 3.553e-05 | 3.397e-05 (3.40e-05 / 8.03e-06) | 1.189e-05 |
| `L2_s2_canonical` | `(2,2,2,2)` | 2,496 | 64,590 | 8 (17) | 12 | 4 | 0.01530 | 0.10535 | 0.6767 | 5.620e-05 | 3.553e-05 | 3.397e-05 (3.40e-05 / 8.03e-06) | 1.189e-05 |
| `L3_compact_geom_only` | `(3,2,3,3)` | 6,696 | 171,270 | 10 (21) | 18 | 6 | 0.01530 | 0.07048 | 0.6697 | 1.112e-05 | 7.083e-06 | 1.089e-05 (1.09e-05 / 1.60e-06) | 3.406e-06 |
| `L3_s3_geom_only` | `(3,3,3,3)` | 8,424 | 212,670 | 12 (25) | 18 | 6 | 0.01020 | 0.07048 | 0.6664 | 1.112e-05 | 7.083e-06 | 1.089e-05 (1.09e-05 / 1.60e-06) | 3.406e-06 |

## 3. Periodic Pairing & Canonical-vs-Shifted Unitary Spectral Equivalence

| Case | Active Wraps | Face Slaves (`w100/010/001`) | Edge Slaves (`w110/101/011`) | Corner (`w111`) | Max Pair Dist | Max Phase Err | Can-vs-Shift `|Delta f*|` (non-rigid) | Can-vs-Shift `|Delta lam|` |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `L1_s1_canonical` | 7/7 | 171/171/171 | 27/27/27 | 3 | 2.78e-17 | 0.00e+00 | - | - |
| `L1_s1_shifted_x` | 4/7 | 171/171/171 | 0/0/27 | 0 | 0.00e+00 | 0.00e+00 | 8.88e-15 | 2.24e-13 |
| `L2_s2_canonical` | 7/7 | 627/627/627 | 51/51/51 | 3 | 2.78e-17 | 0.00e+00 | - | - |
| `L2_s2_shifted_x` | 4/7 | 627/627/627 | 0/0/51 | 0 | 1.11e-16 | 0.00e+00 | 2.09e-14 | 3.66e-13 |

## 4. Indexed Bands 12 and 13 & Three Gamma Translations (T01 Wave Vectors)

| Case | Wave Vector | Rigid Modes | `f*_4` | `f*_12` (Lower Gap Edge) | `f*_13` (Upper Gap Edge) | `res_K` (Band 12 / Band 13) | Max `res_sum` / `abs_res_M` | Gap Count (`f*=0.55`) | Above-Band-13 Count |
|---|---|---:|---:|---:|---:|---|---|---|
| `L1_s1_canonical` | `Gamma` | 3 | 0.089067 | 0.356983 | 0.840201 | 1.53e-12 / 4.75e-12 | 1.15e-11 / 6.82e-11 | 12 (mm=0) | 14 at `f*=0.8807` (mm=0) |
| `L1_s1_canonical` | `R` | 0 | 0.220239 | 0.239762 | 0.895863 | 3.29e-12 / 5.64e-13 | 1.97e-12 / 8.16e-12 | 12 (mm=0) | 16 at `f*=0.9345` (mm=0) |
| `L1_s1_canonical` | `K_gen` | 0 | 0.128171 | 0.349686 | 0.852100 | 1.90e-11 / 1.10e-11 | 2.16e-11 / 1.71e-10 | 12 (mm=0) | 13 at `f*=0.8573` (mm=0) |
| `L_mid_canonical` | `Gamma` | 3 | 0.088197 | 0.350541 | 0.776114 | 4.18e-12 / 1.72e-12 | 2.87e-11 / 1.81e-11 | 12 (mm=0) | 14 at `f*=0.8046` (mm=0) |
| `L_mid_canonical` | `R` | 0 | 0.209479 | 0.235392 | 0.816198 | 7.89e-12 / 1.59e-12 | 5.09e-12 / 1.64e-11 | 12 (mm=0) | 16 at `f*=0.8430` (mm=0) |
| `L_mid_canonical` | `K_gen` | 0 | 0.124104 | 0.343302 | 0.785398 | 7.01e-11 / 5.04e-12 | 5.81e-11 / 1.22e-10 | 12 (mm=0) | 13 at `f*=0.7902` (mm=0) |
| `L2_s2_canonical` | `Gamma` | 3 | 0.088038 | 0.349664 | 0.772738 | 5.62e-12 / 4.05e-12 | 4.23e-11 / 5.90e-11 | 12 (mm=0) | 14 at `f*=0.8007` (mm=0) |
| `L2_s2_canonical` | `R` | 0 | 0.208289 | 0.234777 | 0.812033 | 1.21e-11 / 2.66e-12 | 7.42e-12 / 2.62e-11 | 12 (mm=0) | 16 at `f*=0.8385` (mm=0) |
| `L2_s2_canonical` | `K_gen` | 0 | 0.123609 | 0.342430 | 0.781895 | 5.11e-11 / 5.56e-12 | 8.69e-11 / 8.82e-11 | 12 (mm=0) | 13 at `f*=0.7866` (mm=0) |
| `L3_s3_Kgen_probe` | `K_gen` | 0 | 0.122649 | 0.340789 | 0.771469 | 1.08e-10 / 1.01e-11 | 1.89e-10 / 1.84e-10 | 12 (mm=0) | 13 at `f*=0.7761` (mm=0) |

## 5. Resource Headroom & Third-Level Forecast (`K_gen` Complex Bloch Solve)

| Case / Forecast | `N_red` | `nnz(A_2N_up)` | Setup (s) | Factor Low/Gap (s) | Eigensolve `K_gen` (s) | Total `K_gen` (s) | PARDISO Peak (MiB) | Peak Host `wset` (MiB) | Min Sys Avail (MiB) | Proc Peak VRAM (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `L1_s1_canonical` (measured) | 8,670 | 2,995,654 | 1.60 | 0.20 / 0.13 | 5.97 | 7.77 | 216.6 | 725.4 | 68229.3 | 0.0 |
| `L1_s1_shifted_x` (measured) | 8,670 | 2,995,672 | 1.62 | 0.21 / 0.13 | 6.13 | 8.04 | 216.6 | 707.7 | 68318.2 | 0.0 |
| `L_mid_canonical` (measured) | 46,230 | 16,417,738 | 42.85 | 1.40 / 0.92 | 39.54 | 46.60 | 1371.0 | 3641.6 | 65408.9 | 0.0 |
| `L2_s2_canonical` (measured) | 64,590 | 23,512,246 | 61.46 | 2.37 / 1.74 | 63.04 | 74.35 | 2198.2 | 5398.1 | 63706.5 | 0.0 |
| `L2_s2_shifted_x` (measured) | 64,590 | 23,512,200 | 61.91 | 2.43 / 1.72 | 59.26 | 70.72 | 2208.5 | 5408.9 | 63642.6 | 0.0 |
| `L3_compact` (forecast emp / 3D-ND) | 171,270 | 63,260,286 / 62,346,220 | 426.4 | 7.3 / 16.7 | 188.4 / 231.3 | 209.4 / 288.0 | 6392.4 / 8067.8 | 13746.2 / 19811.9 | limit 34435.5 | 0.0 |
| `L3_s3` (forecast emp / 3D-ND) | 212,670 | 78,941,944 / 77,416,773 | 638.3 | 9.5 / 25.7 | 242.2 / 308.8 | 266.1 / 395.2 | 8177.2 / 10767.7 | 17024.6 / 26441.9 | limit 34435.5 | 0.0 |
| `L3_s3_Kgen_probe` (MEASURED) | 212,670 | 78,846,832 | 216.73 | 14.82 / 12.53 | 273.21 | 338.06 | 9793.4 | 20263.4 | 48720.9 | 0.0 |

### Fitted Empirical Power-Law Exponents vs `N_red` (Anchored on `L1_s1`, `L_mid`, `L2_s2` Canonical)
- `nnz_upper_2n` exponent: `1.0229`
- `t_setup_s` exponent: `1.8638`
- `t_factor_low_s` exponent: `1.213`
- `t_factor_gap_s` exponent: `1.2554`
- `t_eigensolve_Kgen_s` exponent: `1.1596`
- `t_total_Kgen_s` exponent: `1.1069`
- `pardiso_peak_mib` exponent: `1.1374`
- `peak_host_wset_mib` exponent: `0.988`

