# Task T19 Summary — PA12 Band-Gap Mechanism Identification, Local-Control Comparison, and Frozen-Checker Agreement

**Overall Qualification Status (Strict Frozen Plan):** `UNQUALIFIED` (Stages 0–5 all passed; `ANALYSIS_PLAN.md` SHA-256 verified unchanged; all optical, gap-edge, and local-control modes pass `u_sol/f* <= 1e-8`, and all mesh/shift/participation/tracking floors pass, **but** `39/1955` certified ultra-low-frequency near-$\Gamma$ acoustic modes exceed `ANALYSIS_PLAN.md:210` under float64 linear-Weyl bounds — no post hoc qualification exception is applied).  
**Predeclared Section 7 Verdict (Strict):** **`INCONCLUSIVE_UNQUALIFIED`**  
**Diagnostic Physical Four-Pillar Attribution (If Near-$\Gamma$ Acoustic Linear-Weyl Floor Waived):** **`PARTIAL_MIXED_OR_NONDISCRIMINATING`** (`MIXED_COUPLED_LR_BRAGG, NON_DISCRIMINATING_CONTROL, CHECKER_UNRESOLVED_AT_DEFAULT, CHECKER_RESOLVED_AT_FINER_30_40_60`)  
**Primary Source:** `tasks/T19/t19_results.json`  
**Figure Data Handoff (T13):** `tasks/T19/figure_data/*.csv` (`5` CSV tables; `figure_files` left empty in T19).

---

## 1. Qualification Gate, Full Solver-Precision Audit, & Adequacy Summary (`tasks/T19/t19_results.json`)

| Gate / Floor | Status | Key Measured Evidence |
|---|---|---|
| Stage 0: Upstream T07 & T22 integrity | **PASS** | T07 qualified (`93` modal `.npz` files reused verbatim); T22 `83/83` frozen files exact, `checker_hash = 1eec0718a004752a`, config id `89159c375c337797`. |
| Stage 1: `PERT10` geometry, pairing, $O_h$ | **PASS** | Watertight across `L1_s1..L3_s3`, constant Jacobian sign (`min scaled Jac = 0.6111 >= 0.50`), strict volume/area/interface/$\mu_{\mathrm{core}}$ decay, `0` pairing defects, $O_h$ symmetry `max |Delta f*| = 2.137e-14 <= 1e-11`. |
| Stage 2: Clamped local controls (`LOC_NOM` / `LOC_PERT10`) | **PASS** | `8/8` solves across `L1_s1..L3_s3` qualified, strict SPD for $K_{\mathrm{loc}}$ & $M_{\mathrm{loc}}$, `0` inertia mismatches/perturbed pivots, ARPACK cross-checks passed (`L1_s1`, `L2_s2`), `max u_sol/f* = 4.12e-11 <= 1e-8`, `24/24` aligned parametric overlaps `O_param = 0.99972–0.99997`. |
| Stage 3: `NOM` tracking & observables | **PASS** | All newly solved nominal points — including all adaptive bisections and crossing-point verification probes on `L1_s1` and `L2_s2` — solved with full T15 certification (`ANALYSIS_PLAN.md:175`); `0` unresolved steps across bands 1–9 on `GX` and `MR`, `c_t_eff`/`c_l_eff` slope agreement `<= 0.011% <= 0.5%`, max pointwise Floquet err `3.97e-15`, max face-RMS Floquet err `9.88e-16`. |
| Stage 4: `PERT10` Bloch, tracking, cross-checks | **PASS** | `L1_s1` Alt-Krylov & ARPACK cross-checks `<= 3.53e-13` in $\lambda$; `5/5` `L3_compact` solves qualified; `0` unresolved steps across bands 1–9 on `L1_s1` & `L2_s2`; exact element-DOF bijection verified (`O_param >= 0.9929` on vertices). |
| Stage 5: Live frozen T22 checker | **PASS** | `checker_hash = 1eec0718a004752a`, `0` isolation violations; Schedule A (`20,30,40`) and Schedule B (`30,40,60`) completed sequentially. |
| Solver precision (`ANALYSIS_PLAN.md:210`) | **FAILS STRICT FLOOR (39/1955 modes)** | Full audit of all `1955` certified nonrigid modes across `162` certified files: **`1651/1651` optical, gap-edge, and local-control modes pass** (`max u_sol/f* = 5.647e-10 <= 1e-8`). **`39` ultra-low-frequency near-$\Gamma$ acoustic modes (`f* <= 0.00882`, `lam <= 1.104e-03`) in `16` files exceed `1e-8`** (worst `3.389e-06`, abs `u_sol = 1.909e-09` in `T19/checkpoints/nom_bloch/L2_s2_LW_0p01.json` band `1`) solely due to irreducible IEEE-754 float64 SpMV cancellation (`comp_backward_err <= 1.84e-16 < eps_float64`). No post hoc exception is applied -> strict qualification status `UNQUALIFIED`, strict verdict `INCONCLUSIVE_UNQUALIFIED`. |
| Other Section 5.1 adequacy floors | **PASS** | `max u_ref/f* = 2.82% <= 3%` (`1.36%`/`1.41%` `NOM` edges, `0.88%`/`0.60%` `PERT10` edges, `1.50%`/`1.33%` `LOC T1u`, `2.82%`/`2.43%` `LOC T1g`); `max u_Delta_direct = 0.33% <= 2.5%` (with exact measured & 200x-scaled acoustic certified half-widths propagated); `max u_q = 0.0263 <= 0.03` (`NOM_X_b7_u_f_T_lig`; lower edge `R` max `u_q = 0.0131`, upper edge `X` `u_f_T_lig = 0.0263`, `u_f_V_lig = 0.0154`). Peak host RAM across stage summaries `9298.5 MiB <= 36,537.6 MiB`; curved-$Q_2$ GPU VRAM `0.0 MiB`. |

---

## 2. Diagnostic Four-Pillar Mechanism Grading (`ANALYSIS_PLAN.md` Section 5.2 & Section 7)

| Pillar | Grade | Key Quantitative Evidence |
|---|---|---|
| **P1 & P1b:** Participation & Subwavelength Scale | **`MIXED_HYBRID_BRAGG_LR`** | Lower edge `R` (bands 4–6, `f* = 0.198274`, `15.43 kHz`): `f_T_core = 98.59%` vs `mu_core = 95.91%` (`eta_T_core = +0.6548 +/- 0.0106`, `r_rigid = 0.9989`, `f_V_lig = 71.51% +/- 1.31%`, `f_V_lig+collar = 82.46%`, `rho_bnd/cell = 0.1707`), `lambda_t_solid/a = 5.044 > 4.0`, **BUT** `lambda_t_eff/a = 0.568 <= 2.5` (Bragg scale in effective lattice, `c_t_eff/c_t = 0.1127`), **AND** upper edge `X` (band 7, `f* = 0.884415`, `68.82 kHz`) is ligament-localized/core-deforming (`f_T_lig = 70.63% +/- 2.63%`, `r_rigid = 0.0000`, `f_V_core = 62.79%`, `rho_bnd/cell = 5.484`). |
| **P2a:** Local-Control Shape & Frequency | **`PASS`** | Clamped `LOC_NOM` `T1u` core translation (`f* = 0.220958 +/- 0.003312`, `17.19 kHz`, `eta_T_core = +0.7554`, `f_V_lig = 73.29%`) matches Bloch `R(b4-6)` with `O_M0 = 0.99921`, `O_Mcore = 0.99995`, `delta_loc = -10.27%` (`|delta_loc| <= 25%`). (`LOC_NOM` `T1g` core rotation lies at `0.216769`, `16.87 kHz`.) |
| **P2b:** $+10\%$ Perturbation Trend & Discrimination | **`NON_DISCRIMINATING_CONTROL`** | Lower edge `R(b6)` shifts `+9.41% +/- 0.09%`, closely tracking `LOC` `T1u` (`+9.83% +/- 0.17%`, `R_pert = 0.957`). It discriminates against bending-dominated transverse dispersive neighbors (`c_t_eff`: `+15.01% +/- 0.27%`, `X b1-2 TA`: `+15.01%`, `M b2 z-trans`: `+15.34%`; separation `5.2–5.5 pp > 3.0 pp`), **BUT fails discrimination against axial-stiffness longitudinal acoustic neighbors** (`c_l_eff`: `+7.74% +/- 0.15%`, `GX-mid b3 LA`: `+8.00%`, `X b6 LA`: `+8.25%`; separation `1.59–2.10 pp <= 3.0 pp`). Upper edge `X(b7)` shifts `-0.73% +/- 0.16%`. |
| **P3:** Tracked Branch Interaction (`GX` & `MR`) | **`MIXED_COUPLED_LR_BRAGG`** | Active crossing/veering classification across all bands 1–7 (`NOM L2_s2` min continuation overlap `0.941687`, global min across both meshes & geometries `0.925625 >= 0.85`; `NOM L2_s2` & global min $\Gamma$ split-sum `0.999529 >= 0.90`): **2 paired symmetry-protected crossing intervals on `GX` and 1 on `MR`** (every probe directly measured including merged accidental-degeneracy probes: min relative splitting `<= 3.88e-04 < 1e-3`, swap overlaps `>= 0.999`, peak measured cross-mixing `<= 2.57e-16` on `NOM L2_s2` and `<= 2.51e-15` across all sets) and **0 avoided crossings** across all non-crossing branch pairs (max inter-branch mixing `<= 0.0034`, zero character exchanges). Lower-edge `R(b4-6)` is the zone-boundary cutoff of a strongly dispersive coupled core-translation manifold (`M-R` `z`-translation partner disperses `0.0724 -> 0.1996`, `beta = 0.936 >> 0.25`; full manifold `0 -> 0.1983`, `beta = 2.00`). |
| **P4:** Live Frozen T22 Checker vs. T07 | **`FINER_SCHEDULE_ONLY`** | Both schedules agree with T07 on `below_band = 6` and `R`/`X` extremizers with zero breached endpoints. **Default (`20,30,40`):** `undetermined` / `edge_status = partial`, safe `[0.212220, null]` (lower margin `+5.19 u_ref`, upper withheld for monotone drift toward claim). **Case 2 finer (`30,40,60`):** `certified` / `edge_status = resolved`, safe `[0.207176, 0.865563]` (`[16.1206, 67.3504] kHz`, margins `+3.31 u_ref` lower, `+1.51 u_ref` upper). |

---

## 3. Perturbation Response Table (`NOM` $w = 0.108696$ $\to$ `PERT10` $w = 0.1195656$, $+10\%$)

| Mode / Quantity | Level | `NOM` ($f^*$ or ratio) | `PERT10` | Shift $\Delta_{\mathrm{pert}}$ | $u_{\Delta,\mathrm{direct}}$ | $u_{\Delta,\mathrm{cons}}$ | $O_{\mathrm{param}}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Local control T1u (clamped core translation) | `L3_s3` | `0.220958` | `0.242689` | `+9.83%` | `0.17%` | `2.00%` | `0.999969` |
| Local control T1g (clamped core rotation) | `L3_s3` | `0.216769` | `0.244309` | `+12.70%` | `0.33%` | `3.72%` | `0.999849` |
| Bloch lower edge R (b4-6, T1u core trans) | `L3_compact` | `0.198676` | `0.217373` | `+9.41%` | `0.09%` | `1.31%` | `0.999971` |
| Bloch upper edge X (b7, lig-localized) | `L3_compact` | `0.887300` | `0.880861` | `-0.73%` | `0.16%` | `0.97%` | `0.994753` |
| Bloch dispersive LA at X (b6, x-trans) | `L3_compact` | `0.183543` | `0.198681` | `+8.25%` | `0.09%` | `1.14%` | `0.999983` |
| Bloch dispersive LA at (0.5,0,0)pi (b3) | `L3_compact` | `0.128090` | `0.138338` | `+8.00%` | `0.09%` | `1.12%` | `0.999984` |
| Bloch dispersive TA at X (b1-2, yz-trans) | `L3_compact` | `0.050220` | `0.057755` | `+15.01%` | `0.19%` | `2.38%` | `0.999991` |
| Bloch dispersive TA at (0.5,0,0)pi (b1-2) | `L3_compact` | `0.028781` | `0.033124` | `+15.09%` | `0.19%` | `2.39%` | `0.999995` |
| Bloch dispersive M-R z-trans at M (b2) | `L3_compact` | `0.071728` | `0.082728` | `+15.34%` | `0.19%` | `2.41%` | `0.99999` |
| Bloch M-R flat xy-trans at M (b5-6) | `L3_compact` | `0.191093` | `0.207969` | `+8.83%` | `0.09%` | `1.23%` | `0.999971` |
| Bloch Gamma optical rotation (b4-6) | `L3_compact` | `0.159167` | `0.183753` | `+15.45%` | `0.19%` | `2.41%` | `0.999856` |
| Bloch R acoustic-edge rotation (b1-3) | `L3_compact` | `0.038700` | `0.045976` | `+18.80%` | `0.04%` | `1.00%` | `0.999895` |
| Bloch R upper optical (b7-9, lig-loc) | `L3_compact` | `0.977126` | `0.985577` | `+0.86%` | `0.21%` | `1.69%` | `0.996549` |
| Effective longitudinal speed c_l_eff / c_t | `L2_s2` | `0.564366` | `0.608043` | `+7.74%` | `0.15%` | `2.61%` | `` |
| Effective transverse speed c_t_eff / c_t | `L2_s2` | `0.112687` | `0.129603` | `+15.01%` | `0.27%` | `5.96%` | `` |
