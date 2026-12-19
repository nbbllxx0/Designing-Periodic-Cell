# Task T18 Summary: Independent Exact-Geometry Curved Q2 BCC Reference

- **Qualification Prerequisite (Section 7.1):** `QUALIFIED` (all 4 prerequisites pass; primary strictly self-similar ladder `L1_s1 -> L2_s2 -> L3_s3` completed 100%).
- **Original Nominal Claim Verdict (`[0.488735, 0.558555]` / `[252.00, 288.00]` kHz):** `supports` (margins `+0.140730 f*` / `+72.56 kHz` = `64.8 u_ref` below, `+0.204122 f*` / `+105.25 kHz` = `20.2 u_ref` above; 100% Sylvester inertia = 12 across all 3 levels).
- **Archived Guarded Safe Interval Verdict (`[0.367720, 0.601461]` / `[189.60, 310.12]` kHz):** `supports` (margins `+0.019714 f*` / `+10.16 kHz` = `9.08 u_ref` below, `+0.161216 f*` / `+83.13 kHz` = `15.94 u_ref` above).
- **Archived `v1b` Marginal Claim Verdict (`[0.370057, 0.599123]` / `[190.81, 308.92]` kHz):** `supports` (margins `+0.022051 f*` = `10.16 u_ref` below, `+0.163554 f*` = `16.17 u_ref` above; 12/12 `L3_s3` inertia = 12).
- **Brillouin-Zone Extremum Stability Verdict (Section 7.4):** `supports_gamma_extremum_stability` ($\Gamma = (0,0,0)$ remains the unique global extremizer for both band 12 and band 13 across all three curved-$Q_2$ mesh levels, all 185 `L1_s1` exploration/multistart points, all 54 `L2_s2` points including all 6 near-$\Gamma$ cubic rays, and all 12 `L3_s3` anchors and carried competitors).

## Curved-$Q_2$ Convergence and Separate Uncertainty Budget (at $\Gamma$)

| Edge | `L1_s1` | `L2_s2` | `L3_s3` (`e^finest`) | `p_obs` | `u_mesh` | `u_bnd` | `u_sol` | `u_samp` | `u_ref` (rel %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Band 12 (lo) | 0.356983 | 0.349664 | 0.348006 (179.44 kHz) | 1.662 | 2.153964e-03 | 1.688746e-05 | 4.093e-12 | 0.000e+00 | 2.170851e-03 (0.624%) |
| Band 13 (hi) | 0.840201 | 0.772738 | 0.762677 (393.25 kHz) | 2.359 | 1.006078e-02 | 5.586579e-05 | 4.694e-12 | 0.000e+00 | 1.011665e-02 (1.326%) |

## Net Differences: Matched AMM `hex8i` Minus Curved-$Q_2$ `L3_s3` (12 Matched Points)

| AMM Resolution | $\Delta f_{12}^{\mathrm{net}}(\Gamma)$ (`%`) | $\Delta f_{13}^{\mathrm{net}}(\Gamma)$ (`%`) | $\max |\Delta f_{12}^{\mathrm{net}}|$ (`%`) | $\max |\Delta f_{13}^{\mathrm{net}}|$ (`%`) |
|---|---:|---:|---:|---:|
| `n = 20` | +0.015109 (+4.34%) | +0.064733 (+8.49%) | 0.025468 (9.82%) | 0.079323 (9.92%) |
| `n = 30` | +0.008742 (+2.51%) | +0.036179 (+4.74%) | 0.013518 (5.21%) | 0.044278 (5.54%) |
| `n = 40` | +0.005265 (+1.51%) | +0.020784 (+2.73%) | 0.007863 (3.03%) | 0.025439 (3.18%) |

## Qualification & Resource Summary

- **Total curved-$Q_2$ Bloch solves audited:** 253 (52 with full T15 two-sided cluster brackets); total Sylvester inertia shifts audited: 1672 (`0` mismatches, `0` odd counts, `0` perturbed pivots).
- **Discrete $O_h$ symmetry on `L1_s1` (bands 1–18):** `max |Delta f*| = 1.420e-14` (`<= 1e-11`).
- **Fixed-boundary radial-interior anchors at $\Gamma$:** Level 2 (`L2_s2 - L_mid`): `Delta f12 = -0.000878`, `Delta f13 = -0.003376`; Level 3 (`L3_s3 - L3_compact`): `Delta f12 = -0.000210`, `Delta f13 = -0.000685`.
- **AMM reproduction check:** `all_repro_within_1e-7 = True` (raw edges `n=20,30,40`, `n=30` phases `0, 0.25, 0.5`, and guarded safe interval `[0.3677198192, 0.6014606223]` reproduced).
- **Peak host RAM:** `21455.8 MiB` (`<= 34435.5 MiB` cap); **process GPU VRAM:** `0.0 MiB`.
