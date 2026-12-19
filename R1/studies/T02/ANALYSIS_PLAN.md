# T02 Confirmatory Analysis Plan: Matched Wave-Vector Convergence and Quarter-Phase Outside-Wedge Audit

**Task ID:** T02 (Confirmatory Study — Frozen Prior to Reading Any Confirmatory Outcome)  
**Serves:** A.1, R1.2, R3.4 (primary); supports R3.1 and downstream rule-freeze handoff to T22 and figure handoff to T13.  
**Working Directory:** `work/tasks/T02/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, and `revision/` are read-only).  
**Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment, MKL PARDISO `mtype=-2` with `MKL_CBWR=AUTO,STRICT`, `MKL_NUM_THREADS=16`, single RTX 4090 GPU for coarse adversarial search only; zero LLM calls).

---

## 1. Research Questions

This confirmatory study tests five distinct questions on identical discrete finite-element models (`amm.fem.CellMesh`, `hex8i` incompatible-mode hexahedra with finite-cell partial-voxel integration, `amm.bloch.InertiaCounter` FP64 PARDISO $LDL^T$ inertia counts and shift-invert Lanczos eigensolves):

1. **Q1 — Historical Geometry-Mismatch Attribution (A.1):** On the sphere-and-ligaments resonator at $n = 20$, grid phase $0$, $\nu = 0.3$, how much of the submitted manuscript's reported $0.30\%$ ($0.29795\%$) exceedance of band 6 over the 37-point estimate (`0.1961169159` vs. `0.1967012470`) was caused purely by comparing the archived exact geometry (`c = 0.356522, w = 0.108696`) against a rounded geometry (`c = 0.357, w = 0.109`) at the high-symmetry corner $R = (\pi,\pi,\pi)$ already contained in the 37-point path?
2. **Q2 — Historical Dense-Scan Identity Reconciliation (A.1):** Across all 12 rows of the submitted $n = 20$, $S = 20$ dense-scan records (`results/verification/v11/kscan_n20_S20.json` and `v12/kscan_power_n20_S20.json`), which rows match their upstream certificate/reference input identities exactly, and what is the true reconciled coverage tally and scope when mismatched rows are excluded?
3. **Q3 — Matched Nested Wedge-Grid Convergence ($n = 20$, phase $0$, R1.2):** On identical geometry, material, phase, and mesh within each of four multi-family cells (sphere-ligaments resonator, cube-and-bars resonator, Schwarz P TPMS network, and BCC strut lattice), do genuinely nested irreducible-wedge grids ($W_{10} \subset W_{20} \subset W_{40}$, steps $\pi/10, \pi/20, \pi/40$) preserve the archived claim-endpoint inertia count verdicts and stabilize both indexed band edges ($f_j^{\max}$ and $f_{j+1}^{\min}$) within the predeclared margin criterion?
4. **Q4 — Adequacy of the 37-Point Checker Set vs. Path Comparators (R1.2, GPT refinement):** Evaluated separately from dense-grid convergence, how do the 21-point path ($K_{21}$), $M$–$R$-augmented 25-point path ($K_{25}$), and actual 37-point checker set ($K_{37}$) perform against the qualified finest nested dense-grid extrema on both claim-endpoint counts and indexed band-edge discrepancy (including checked solver uncertainty) relative to predeclared claim and guard margins?
5. **Q5 — Quarter-Voxel Phase-Shift Outside-Wedge Audit ($n = 30$, R3.4):** On the near-edge held-out cube-and-bars cell (`c = 0.6875, w = 0.2229, nu = 0.3`) at the finer counted certificate resolution $n = 30$, under matched grid phases `0.0` and `0.25` across nested signed $\pi/4$ and $\pi/8$ grids (including mixed-sign octants outside the $1/48$ cubic wedge, reduced only by verified discrete symmetries with reciprocal duplicates removed), signed images of the 37 points, and local competitor refinement, do the frozen positive probes (Claim A and its historical upper guard) survive outside the cubic wedge, does the negative control (Claim B) fail counts as expected, and how much do both band edges move outside the wedge relative to margins?

**Scope Boundary (Binding):** Sampled wave-vector convergence on a fixed mesh ($n = 20$ or $n = 30$) is strictly distinct from spatial mesh convergence and **never constitutes a continuous Brillouin-zone proof**. All conclusions remain scoped to the tested discrete models, resolutions, phases, and wave-vector sets.

---

## 2. Data, Splits, and Roles

### 2.1 Development / Historical Archived Records (Read-Only Reference Inputs)

The following immutable files from the submitted repository (`C:/AI/AgenticMetamaterials/results/verification/`) were inspected **solely** to fix exact input specs, archived claim/guard baselines, band indices, historical timing rates for feasibility forecasting, and upstream join keys:

- `v1b/cells.json`, `v1b/summary.json`, `v1b/thin_sl_c0.357_w0.109_nu0.3_amm.json`
- `dolfinx/*.json` (8 comparison cell records)
- `v6/case1/session_design/certificates/7db650ec44d50a1d_08d26401ae0bf0dc.json` (`mount_PA12`)
- `v6/case2/session_PA12/certificates/e5519f4fdbef64db_e212dc39bc22b626.json` (`filter_PA12`)
- `v6/case2/session_316L/certificates/f1d00ed043a926f1_0dc7c12bea6f73f4.json` (`filter_316L`)
- `v11/kscan_n20_S20.json`, `v12/kscan_power_n20_S20.json`, `v12/gap_guard_audit.json`
- `v21_heldout/cells.json`, `v21_heldout/results.json`, `v21_heldout/certs/ho_cb_c0.6875_w0.2229_nu0.3_A.json`, `v21_heldout/certs/ho_cb_c0.6875_w0.2229_nu0.3_B.json`

### 2.2 Frozen Test Cases and Predeclared Baselines

All full-precision archived FP64 endpoints are frozen below (10-decimal brief values match to $< 4 \times 10^{-11}$):

| Case ID | Family / Kind | Exact Parameters | $\nu$ | $n$ | Bands $(j, j+1)$ | Archived Claim $[f_{\mathrm{lo}}, f_{\mathrm{hi}}]$ | Historical Safe Guard $[s_{\mathrm{lo}}, s_{\mathrm{hi}}]$ | Archived 37-pt Edges at $n$ (phase 0) | Role |
|---|---|---|---|---:|---|---|---|---|---|
| `sl_exact` | `resonator` / `sphere_ligaments` | `c=0.356522, w=0.108696` | 0.300 | 20 | (6, 7) | `[0.3915801274681585, 0.44515648293663895]` | `[0.20246762777916202, 0.8227002446137643]` | `[0.196116915907685, 0.9193961451142513]` | Primary A.1 + nested wedge |
| `sl_rounded` | `resonator` / `sphere_ligaments` | `c=0.357, w=0.109` | 0.300 | 20 | (6, 7) | same claim (for $R$-point control only) | n/a | historical rounded $R$: `0.19670124702310876` | A.1 matched rounded twin at $R$ |
| `cb_06875_n20` | `resonator` / `cube_bars` | `c=0.6875, w=0.2229` | 0.300 | 20 | (6, 7) | `[0.49172850147591773, 0.6476513838281936]` (Claim A) | `[0.34868834051520625, 0.6830589896687653]` | `[0.3353383811929378, 0.6964837841865792]` | Nested wedge box control |
| `tpms_schwarzp` | `tpms` / `schwarz_p` | `mode="network", density=0.25` | 0.300 | 20 | (6, 7) | `[0.4821542675645598, 0.787663739130882]` | `[0.4798839383592626, 0.8278936223387547]` | `[0.4798839383592626, 0.8390312121376483]` | Nested wedge TPMS control |
| `strut_bcc` | `struts` / `bcc` | `R=0.27, r=0.06` | 0.342 | 20 | (12, 13) | `[0.48873537983769566, 0.5585547198145093]` | `[0.367719819208437, 0.6014606223017093]` | `[0.36311432408574884, 0.827410195436739]` | Nested wedge strut control |
| `cb_06875_n30` | `resonator` / `cube_bars` | `c=0.6875, w=0.2229` | 0.300 | 30 | (6, 7) | Claim A `[0.49172850147591773, 0.6476513838281936]` + upper guard `0.6830589896687653` (positive probes); Claim B `[0.4293593485350074, 0.7100205367691039]` (negative control) | `[0.34868834051520625, 0.6830589896687653]` | phase 0: `[0.34133217837521546, 0.6966270531289207]`; phase 0.25 reused-$k$: `[0.33386617786357636, 0.6937038854772473]` | Primary R3.4 shifted-grid outside-wedge audit |

### 2.3 Sealed Confirmatory Data (Uncomputed Until Freeze)

No new finite-element assembly, PARDISO inertia factorization, Lanczos eigensolve, adversarial GPU search regeneration, symmetry-verification solve, or programmatic reconciliation run has been executed prior to freezing this plan. The following confirmatory outcomes remain strictly sealed until this plan's hash is recorded:

1. All new matched $R$-point exact vs. rounded Bloch solves (`sl_exact` vs. `sl_rounded`) and exact-input sparse reproduction.
2. All new $n = 20$ wave-vector solves on $K_{21}$, $K_{25}$, $K_{37}$, $W_{10}$, $W_{20}$, and $W_{40}$ across all four cases (`sl_exact`, `cb_06875_n20`, `tpms_schwarzp`, `strut_bcc`).
3. All new $n = 30$ symmetry verification checks and matched phase `0.0` vs. phase `0.25` solves across $G_{\pi/4}^{\text{signed}}$, $G_{\pi/8}^{\text{signed}}$, $K_{37}^{\text{signed}}$, and local competitor refinement $L_{\text{refine}}$ for Claim A, the historical upper guard, and Claim B.
4. The programmatic 12-row historical identity audit and reconciled tally output.

---

## 3. Predeclared Endpoints, Margins, and Solver-Uncertainty Metrics

### 3.1 Per-Set and Per-Grid Endpoints

For every tested case, resolution $n$, phase $\phi$, and wave-vector set $G$, record:

1. **Endpoint Inertia Counts and Pivot Diagnostics:**
   - Count of eigenvalues below each frozen probe frequency (`f_lo`, `f_hi`; plus `s_hi` and `s_lo`, and Claim B `[f_lo_B, f_hi_B]` on `cb_06875_n30`).
   - Number of count failures (`below != j`), list of failing wave vectors (with exact coordinates in units of $\pi$ and counts), total `odd` count flags (`n_neg % 2 != 0`), and total `perturbed` pivot flags (`iparm(14) > 0`).
   - $\Gamma$-point acoustic-mode sanity check: exactly 3 modes below $f^* = 10^{-3}$ with `odd == 0` and `perturbed == 0`.
2. **Indexed Band-Edge Estimates, Brackets, and Extremizing $\mathbf{k}^*$:**
   - Lower gap edge (top of band $j$): $e_{\mathrm{lo}}(G) = \max_{\mathbf{k} \in G} f_j(\mathbf{k})$, extremizing $\mathbf{k}_{\mathrm{lo}}^* / \pi$ (full unrounded FP64 coordinates and in-wedge vs. outside-wedge flag), and **index-certified inertia bracket** $[L_{\mathrm{lo}}(G), U_{\mathrm{lo}}(G)]$ such that:
     - at $\mathbf{k}_{\mathrm{lo}}^*$: $N(\mathbf{k}_{\mathrm{lo}}^*, f_{\mathrm{brk,lo}}^-) < j$ and $N(\mathbf{k}_{\mathrm{lo}}^*, f_{\mathrm{brk,lo}}^+) = j$ (both with `odd == 0, perturbed == 0`), giving $L_{\mathrm{lo}}(G) = f_{\mathrm{brk,lo}}^-$;
     - over all $\mathbf{k} \in G$: every un-solved point satisfies $N(\mathbf{k}, e_{\mathrm{lo}}(G)(1 + \epsilon_{\mathrm{screen}})) = j$ (`odd == 0, perturbed == 0`), giving $U_{\mathrm{lo}}(G) = \max\bigl(f_{\mathrm{brk,lo}}^+, e_{\mathrm{lo}}(G)(1 + \epsilon_{\mathrm{screen}})\bigr)$ (and on single-point or exhaustive-Lanczos sets where every $\mathbf{k}$ is directly solved, $U_{\mathrm{lo}}(G) = f_{\mathrm{brk,lo}}^+$).
   - Upper gap edge (bottom of band $j+1$): $e_{\mathrm{hi}}(G) = \min_{\mathbf{k} \in G} f_{j+1}(\mathbf{k})$, extremizing $\mathbf{k}_{\mathrm{hi}}^* / \pi$, and **index-certified inertia bracket** $[L_{\mathrm{hi}}(G), U_{\mathrm{hi}}(G)]$ such that:
     - at $\mathbf{k}_{\mathrm{hi}}^*$: $N(\mathbf{k}_{\mathrm{hi}}^*, f_{\mathrm{brk,hi}}^-) = j$ and $N(\mathbf{k}_{\mathrm{hi}}^*, f_{\mathrm{brk,hi}}^+) > j$ (`odd == 0, perturbed == 0`), giving $U_{\mathrm{hi}}(G) = f_{\mathrm{brk,hi}}^+$;
     - over all $\mathbf{k} \in G$: every un-solved point satisfies $N(\mathbf{k}, e_{\mathrm{hi}}(G)(1 - \epsilon_{\mathrm{screen}})) = j$ (`odd == 0, perturbed == 0`), giving $L_{\mathrm{hi}}(G) = \min\bigl(f_{\mathrm{brk,hi}}^-, e_{\mathrm{hi}}(G)(1 - \epsilon_{\mathrm{screen}})\bigr)$ (or $L_{\mathrm{hi}}(G) = f_{\mathrm{brk,hi}}^-$ when exhaustively solved).
3. **Checked Solver Uncertainty (Reported Separately and Included in Margin Tests):**
   - At each extremizing $\mathbf{k}^*$, extract the eigenpair $(\lambda, \mathbf{u})$ via shift-invert Lanczos and compute:
     - Standard relative residual $r_{\mathrm{rel}} = \|(\mathbf{K}(\mathbf{k}^*) - \lambda \mathbf{M}(\mathbf{k}^*))\mathbf{u}\|_2 / (\|\mathbf{K}\mathbf{u}\|_2 + |\lambda|\|\mathbf{M}\mathbf{u}\|_2)$;
     - Exact Parlett $M^{-1}$-norm eigenvalue bound $\Delta\lambda_{\mathrm{Parlett}} = \sqrt{\mathbf{r}^H \mathbf{M}^{-1} \mathbf{r} / (\mathbf{u}^H \mathbf{M} \mathbf{u})}$ via a direct Hermitian positive-definite solve $\mathbf{M}(\mathbf{k}^*)\mathbf{y} = \mathbf{r}$, converted to frequency uncertainty $\Delta f_{\mathrm{Parlett}} = \Delta\lambda_{\mathrm{Parlett}} / \bigl(2 (2\pi c_t)^2 f^*\bigr)$.
   - Total per-edge solver uncertainty:
     $$u_{\mathrm{solver}}(G) = \max\Bigl(\tfrac{1}{2}(U(G) - L(G)),\; \Delta f_{\mathrm{Parlett}}(\mathbf{k}^*)\Bigr).$$
   - For any edge comparison between sets $A$ and $B$, report **separately**:
     - Point shift $\Delta e = e(B) - e(A)$ (signed and inward-positive $\Delta_{\mathrm{inward}}$),
     - Combined solver uncertainty $u_\Delta = u_{\mathrm{solver}}(A) + u_{\mathrm{solver}}(B)$, and
     - Conservative uncertainty-inclusive inward bound:
       $$\Delta_{\mathrm{lo}}^{\mathrm{worst}}(A \to B) = \max\bigl(0,\; U_{\mathrm{lo}}(B) - L_{\mathrm{lo}}(A)\bigr), \qquad \Delta_{\mathrm{hi}}^{\mathrm{worst}}(A \to B) = \max\bigl(0,\; U_{\mathrm{hi}}(A) - L_{\mathrm{hi}}(B)\bigr).$$

### 3.2 Predeclared Claim and Guard Margins

For each edge evaluated against a reference baseline edge $e_{\mathrm{lo}}^{(0)}, e_{\mathrm{hi}}^{(0)}$ (the matched $K_{37}$ edge for sparse-adequacy tests, the coarser nested level $W_{S_{\mathrm{prev}}}$ for dense-convergence tests, and the matched in-wedge phase-specific baseline for $n = 30$ outside-wedge tests):

- **Lower claim margin:** $M_{\mathrm{claim,lo}} = f_{\mathrm{lo}} - e_{\mathrm{lo}}^{(0)}$.
- **Lower guard margin:** $M_{\mathrm{guard,lo}} = s_{\mathrm{lo}} - e_{\mathrm{lo}}^{(0)}$.
- **Upper claim margin:** $M_{\mathrm{claim,hi}} = e_{\mathrm{hi}}^{(0)} - f_{\mathrm{hi}}$.
- **Upper guard margin:** $M_{\mathrm{guard,hi}} = e_{\mathrm{hi}}^{(0)} - s_{\mathrm{hi}}$.

**Predeclared Margin Denominator ($M_{\mathrm{eff}}$) and Missing-Margin Rule:**
- When both $M_{\mathrm{claim}} > 0$ and $M_{\mathrm{guard}} > 0$, the governing denominator is the smaller positive margin: $M_{\mathrm{eff}} = \min(M_{\mathrm{claim}}, M_{\mathrm{guard}})$.
- **Explicit pre-check of historical baselines:** From Section 2.2, `tpms_schwarzp` at $n = 20$ has $M_{\mathrm{claim,lo}} = 0.002270 > 0$ but $M_{\mathrm{guard,lo}} = s_{\mathrm{lo}} - e_{\mathrm{lo}}^{(n=20)} = 0.0$ (zero guard slack because the $n = 20$ edge is the binding upper element of $s_{\mathrm{lo}}$). Whenever either applicable margin is $\le 0$ (missing positive margin):
  - Evaluate the remaining positive margin separately (for `tpms_schwarzp` lower edge: $M_{\mathrm{claim,lo}} = 0.002270$, $10\%$ threshold $= 2.270 \times 10^{-4}$), AND
  - Mark the guard margin explicitly as **`missing_zero_or_nonpositive`**. Any inward shift exceeding $u_\Delta$ violates the historical safe edge; even zero shift cannot establish a positive guard-margin buffer and therefore limits any guard-margin claim on that edge (per acceptance criteria).

Frozen reference margin summary (computed from archived baselines in Section 2.2; recomputed on the newly measured matched baselines during execution):

| Case ($n$, phase) | Edge | $M_{\mathrm{claim}}$ | $M_{\mathrm{guard}}$ | Governing Positive $M_{\mathrm{eff}}$ | $10\%$ Threshold ($0.10 M_{\mathrm{eff}}$) | Missing-Margin Note |
|---|---|---:|---:|---:|---:|---|
| `sl_exact` (20, 0) | Lower (b6) | 0.195463 | 0.006351 | 0.006351 | `6.351e-4` | Both positive |
| `sl_exact` (20, 0) | Upper (b7) | 0.474240 | 0.096696 | 0.096696 | `9.670e-3` | Both positive |
| `cb_06875_n20` (20, 0) | Lower (b6) | 0.156390 | 0.013350 | 0.013350 | `1.335e-3` | Both positive |
| `cb_06875_n20` (20, 0) | Upper (b7) | 0.048832 | 0.013425 | 0.013425 | `1.342e-3` | Both positive |
| `tpms_schwarzp` (20, 0) | Lower (b6) | 0.002270 | **0.000000** | 0.002270 (claim only) | `2.270e-4` (claim) | **Missing guard margin ($M_{\mathrm{guard,lo}} = 0$)** |
| `tpms_schwarzp` (20, 0) | Upper (b7) | 0.051367 | 0.011138 | 0.011138 | `1.114e-3` | Both positive |
| `strut_bcc` (20, 0) | Lower (b12) | 0.125621 | 0.004605 | 0.004605 | `4.605e-4` | Both positive |
| `strut_bcc` (20, 0) | Upper (b13) | 0.268855 | 0.225950 | 0.225950 | `2.260e-2` | Both positive |
| `cb_06875_n30` (30, 0) | Lower (b6) | 0.150396 | 0.007356 | 0.007356 | `7.356e-4` | Both positive |
| `cb_06875_n30` (30, 0) | Upper (b7) | 0.048976 | 0.013568 | 0.013568 | `1.357e-3` | Both positive |
| `cb_06875_n30` (30, 0.25) | Lower (b6) | ~0.15786 | ~0.01482 | ~0.01482 (from matched phase-0.25 $K_{37}$) | ~`1.48e-3` | Both expected positive (verified on matched run) |
| `cb_06875_n30` (30, 0.25) | Upper (b7) | ~0.04605 | ~0.01064 | ~0.01064 (from matched phase-0.25 $K_{37}$) | ~`1.06e-3` | Both expected positive (verified on matched run) |

---

## 4. Exact Experimental Procedure

All runs write incremental per-case / per-grid JSON checkpoints under `work/tasks/T02/checkpoints/` so no long compute run can lose partial progress. All assemblies use `amm.certify._mesh(spec, n, nu, phase=phase)` without altering `amm/` source files.

### Part 1 — Historical Identity Reconciliation and A.1 Matched $R$-Point Control (Always Deliverable)

1. **12-Row Historical Reconciliation:** Programmatically load all 12 rows of `v11/kscan_n20_S20.json` and `v12/kscan_power_n20_S20.json` and join each row against its authoritative upstream source file (`dolfinx/*.json`, `v1b/cells.json` + `v1b/thin_sl_c0.357_w0.109_nu0.3_amm.json`, `v6/.../certificates/*.json`). Compare `(family, kind, params, nu, below_band, claim, lo20_37pt, hi20_37pt, safe)` with strict tolerance `1e-12`. Classify each row as `matched_identity` or `mismatched_identity` with field-level diffs, and compute the reconciled matched-only historical tally and its scope (including released-rule certification status from `v12/gap_guard_audit.json`).
2. **Matched Exact vs. Rounded $R$-Point Control (`sl_exact` vs. `sl_rounded`, $n = 20$, phase $0$):**
   - Build both meshes (`c=0.356522, w=0.108696` and `c=0.357, w=0.109`) at $n = 20$, $\nu = 0.3$, phase $0.0$.
   - At $R = (\pi,\pi,\pi)$ (and also $X = (\pi,0,0)$ for band 7):
     - Run exact `amm.bloch.InertiaCounter.edge` (`tol=1e-7`, `v0` seed `12345`) on both meshes to test exact reproduction of archived `lo20_37pt = 0.196116915907685` (exact) and `0.19670124702310876` (rounded), and `hi20_37pt = 0.9193961451142513` at $X$.
     - Compute tightened Lanczos eigenpairs (`tol=1e-10`), Parlett $M^{-1}$-norm residuals, and index-certified inertia brackets with half-width $\le 10^{-8} f^*$ (`odd == 0, perturbed == 0`).
     - Compute exact vs. rounded difference $\Delta f_6(R) = f_6^{\text{rounded}}(R) - f_6^{\text{exact}}(R)$ (absolute and relative %) and compare directly against the historical `0.29795%` exceedance.

### Part 2 — Matched Wave-Vector Comparators and Nested Wedge Grids ($n = 20$, phase $0$)

For each of the four cases (`sl_exact`, `cb_06875_n20`, `tpms_schwarzp`, `strut_bcc`), construct **one single `CellMesh`** at $n = 20$, phase $0.0$, and evaluate all six wave-vector sets on that identical mesh and `InertiaCounter` symbolic factorization:

1. **Path and Checker Comparator Sets (Evaluated Separately from Nested Grids):**
   - **$K_{21}$ (21-point path):** `amm.bloch.kpath(4, ("G", "X", "M", "G", "R", "X"))[0]` (21 entries, 19 unique points; omits $M$–$R$).
   - **$K_{25}$ ($M$–$R$-augmented 25-point path):** $K_{21}$ appended with the 4 points along $M \to R$ at step $\pi/4$, namely $\pi(1,1,t)$ for $t \in \{0.25, 0.50, 0.75, 1.00\}$ (25 entries, 22 unique points; covers all 6 edges of the simple-cubic IBZ tetrahedron at step $\pi/4$).
   - **$K_{37}$ (37-point checker set):** $K_{21}$ (21) + `amm.bloch.ibz_interior(10, seed=0)` (10) + `amm.bloch.adversarial_ks(_mesh(spec, 10, nu)[0], f_lo, f_hi)` (6, exact default parameters).
     - **Replay vs. reconstruction verification:** Compare regenerated unrounded `adversarial_ks` rounded to 4 decimals in units of $\pi$ against archived `adversarial["ks"]`. Label `exact_unrounded_replay` if all 6 match to 4 decimals; otherwise label `reconstructed_unrounded` and additionally run `archived_rounded_37pt` using the archived 4-decimal coordinates as a sensitivity check.
   - On $K_{21}$, $K_{25}$, and $K_{37}$: perform direct inertia counts at `(f_lo, f_hi)` and `(s_lo, s_hi)` at every point, exact running-extremum Lanczos edge search with screening cushion $\epsilon_{\mathrm{screen}} = 10^{-6}$, certified inertia bracketing (half-width $\le 10^{-7} f^*$) at the extremizing $\mathbf{k}^*$, and Parlett $M^{-1}$-norm residual check.

2. **Nested Irreducible-Wedge Grids ($W_{10} \subset W_{20} \subset W_{40}$):**
   - Domain: $W_S = \{\frac{\pi}{S}(i, j, l) : 0 \le l \le j \le i \le S\}$ for $S \in \{10, 20, 40\}$:
     - $W_{10}$: $286$ points.
     - $W_{20}$: $1,771$ points ($1,485$ strictly new points beyond $W_{10}$; note $K_{21} \subset K_{25} \subset W_{20} \subset W_{40}$).
     - $W_{40}$: $12,341$ points ($10,570$ strictly new points beyond $W_{20}$).
   - **Evaluation protocol:**
     - Initialize running lower and upper edges from high-symmetry vertices $\{\Gamma, X, M, R\} \subset W_{10}$ (solved directly by Lanczos + inertia bracket).
     - On $W_{10}$ and $W_{20} \setminus W_{10}$: evaluate **explicit** inertia counts at `(f_lo, f_hi)` AND screen at `(e_lo * (1 + 1e-6), e_hi * (1 - 1e-6))` (4 factorizations/point; whenever a screen triggers, immediately solve via Lanczos and update `e_lo`/`e_hi`).
     - On $W_{40} \setminus W_{20}$ (subject to the Pre-Outcome Feasibility Gate in Section 5):
       - Whenever `e_lo * (1 + 1e-6) < f_lo` and `e_hi * (1 - 1e-6) > f_hi`, factor at the tighter interior sandwich shifts `(e_lo * (1 + 1e-6), e_hi * (1 - 1e-6))` (2 factorizations/point). By Sylvester's law of inertia and strict monotonicity of $N(\mathbf{k}, \sigma)$, `below == j` with `odd == 0, perturbed == 0` at both sandwich shifts certifies `count(f_lo) == count(f_hi) == j` identically.
       - Whenever either sandwich shift triggers (`below != j`), has `odd != 0` or `perturbed != 0`, or fails strict sandwiching (`e_lo * (1 + 1e-6) >= f_lo` or `e_hi * (1 - 1e-6) <= f_hi`), immediately perform **explicit** factorizations at `(f_lo, f_hi)` and solve the triggered band edge via Lanczos.
       - In addition, verify the sandwich equivalence empirically on 100% of $W_{10}$ and $W_{20}$ and on a fixed deterministic 50-point audit subset of $W_{40} \setminus W_{20}$ per case (explicitly factoring at `(f_lo, f_hi)`).
     - At completion of each level $S \in \{10, 20, 40\}$, compute the certified inertia bracket (half-width $\le 10^{-7} f^*$) and Parlett $M^{-1}$-norm residual at $\mathbf{k}_{\mathrm{lo}}^*(W_S)$ and $\mathbf{k}_{\mathrm{hi}}^*(W_S)$, and evaluate exact counts at `(s_lo, s_hi)` at those extremizing points.
     - Checkpoint after every 500 wave vectors on $W_{40}$ and after each completed level $W_{10}, W_{20}, W_{40}$.

### Part 3 — Matched Quarter-Phase Outside-Wedge Audit (`cb_06875_n30`, $n = 30$)

Build two meshes of `cube_bars(c=0.6875, w=0.2229, nu=0.3)` at $n = 30$: $\mathcal{M}_0$ (`phase = 0.0`) and $\mathcal{M}_{0.25}$ (`phase = 0.25`).

1. **Pre-Scan Symmetry Verification Gate:**
   - **Discrete mesh symmetry check:** Verify on `cov` and `sub6` arrays (tolerance $10^{-14}$) that $\mathcal{M}_0$ is invariant under all 48 operations of $O_h$, while $\mathcal{M}_{0.25}$ is invariant under all 6 axis permutations $S_3$ and breaks single-axis mirror reflections ($x \mapsto 1 - x$, etc.).
   - **Direct Bloch-spectrum symmetry verification:** At $\mathbf{k}_{\mathrm{sym}} = \pi(0.75, 0.50, 0.25)$ (generic interior point on the $\pi/8$ grid), solve bands 6 and 7 on both $\mathcal{M}_0$ and $\mathcal{M}_{0.25}$ at all 6 $S_3$ permutations, at time-reversal image $-\mathbf{k}_{\mathrm{sym}}$, and at all 3 single-sign-flip mirror images.
   - **Reduction rule:** Use $D_{3d} = S_3 \times \{\pm I\}$ (order 12) + $2\pi\mathbb{Z}^3$ periodicity **only if** all $S_3$ and $-I$ images agree on bands 6 and 7 within $\le 10^{-7} f^*$ on both meshes. If any generator failed, restrict reduction strictly to the verified subgroup (fallback: $\{\pm I\}$ alone). Never apply unverified $O_h$ mirror reductions to $\mathcal{M}_{0.25}$.
2. **Matched Wave-Vector Domains (Evaluated Identically on Both $\mathcal{M}_0$ and $\mathcal{M}_{0.25}$):**
   - Remove all reciprocal duplicates ($\mathbf{k} \equiv \mathbf{k} + 2\pi\mathbf{m}$, identifying $-\pi \equiv +\pi$ per coordinate) and deduplicate modulo verified $D_{3d}$:
     - **$G_{\pi/4}^{\text{signed}}$:** 512 full-BZ points in $(-\pi,\pi]^3$ at step $\pi/4 \to$ **65** unique $D_{3d}$ orbits (35 inside the $O_h$ wedge + 30 strictly outside-wedge mixed-sign orbits).
     - **$G_{\pi/8}^{\text{signed}}$:** 4,096 full-BZ points in $(-\pi,\pi]^3$ at step $\pi/8$ (strictly nested superset of $G_{\pi/4}^{\text{signed}}$) $\to$ **417** unique $D_{3d}$ orbits (165 inside-wedge + 252 strictly outside-wedge; 352 strictly new orbits beyond $G_{\pi/4}^{\text{signed}}$).
     - **$K_{37}^{\text{signed}}$:** All 8 sign images $(\pm k_x, \pm k_y, \pm k_z)$ of the unrounded 37-point set of `cb_06875`, wrapped into $(-\pi,\pi]^3$ and deduplicated modulo verified $D_{3d}$ (partitioned into in-wedge 37-point baseline vs. strictly outside-wedge signed images).
   - **Probes evaluated at every unique wave vector:**
     - Positive probe 1 (Claim A): explicit inertia counts at `f_lo_A = 0.49172850147591773` and `f_hi_A = 0.6476513838281936`.
     - Positive probe 2 (Historical guards): explicit inertia counts at `s_hi = 0.6830589896687653` (primary positive upper-guard probe) and `s_lo = 0.34868834051520625`.
     - Negative control (Claim B): explicit inertia counts at `f_lo_B = 0.4293593485350074` and `f_hi_B = 0.7100205367691039` (on all 65 points of $G_{\pi/4}^{\text{signed}}$ and all points of $K_{37}^{\text{signed}}$ and $G_{\pi/8}^{\text{signed}}$; monotonicity optimization permitted only where an explicit count at a tighter shift already certifies failure or pass, while still logging exact failing counts across both in-wedge and outside-wedge subsets!).
     - Indexed band-edge tracking (bands 6 and 7): running-extremum screening ($\epsilon_{\mathrm{screen}} = 10^{-6}$) separately tracking the overall extremum, the in-wedge extremum, and the strictly outside-wedge extremum!
3. **Local Competitor Refinement ($L_{\text{refine}}$):**
   - For each phase (`0.0`, `0.25`) and each edge (band 6 max, band 7 min), select competitor seeds from $G_{\pi/8}^{\text{signed}} \cup K_{37}^{\text{signed}}$: the overall extremizer, the best strictly in-wedge competitor, the best strictly outside-wedge competitor, plus up to 1 additional distinct runner-up within $2\%$ of the extremum (up to 4 unique seeds per edge per phase, identified via an additional competitor-window screen at $e_{\mathrm{lo}}(1 - 0.02)$ / $e_{\mathrm{hi}}(1 + 0.02)$ capped at 12 Lanczos solves per side).
   - Run two nested rounds of 26-neighbor cube-stencil refinement around each seed (wrapped into $(-\pi,\pi]^3$, deduplicated modulo verified $D_{3d}$): Round 1 at step $\Delta_1 = \pi/16$, updating each seed to the stencil extremizer if improved; Round 2 at step $\Delta_2 = \pi/32$.
   - Evaluate all frozen probes (Claim A, historical guards, Claim B) and certified inertia brackets + Parlett $M^{-1}$-norm residuals at the final extremizers.

---

## 5. Pre-Outcome Feasibility Forecast and Stopping Rule

### 5.1 Pre-Outcome Analytical Forecast (From Historical Timings Only)

Using archived $n = 20, S = 20$ wall times (`v11/kscan_n20_S20.json`) and archived $n = 30$ timings (`ho_cb_c0.6875_w0.2229_nu0.3_A.json`):

| Component | `ndof` | Historical Rate (2 shifts/k) | New Unique $\mathbf{k}$ | Forecasted Time |
|---|---:|---:|---:|---:|
| Part 1: Reconciliation + A.1 $R$-point | 8,118 | 0.32 s/k | 2 | < 2 min |
| Part 2 ($K_{21}, K_{25}, K_{37}, W_{10}, W_{20}$, 4 cases, 4 shifts/k) | 8,118–12,330 | 0.32–0.74 s/k (2 shifts) | 1,771 + comparators/case | ~1.9 h |
| Part 3 (`cb_06875_n30`, phase 0 & 0.25, $\pi/4, \pi/8, K_{37}^{\text{signed}}, L_{\text{refine}}$) | 41,604 | ~3.75 s/k (2 shifts) | ~550/phase | ~2.0–2.5 h |
| Part 2 $W_{40} \setminus W_{20}$ — `sl_exact` (2 shifts/k sandwich) | 8,118 | 0.322 s/k | 10,570 | ~1.0 h |
| Part 2 $W_{40} \setminus W_{20}$ — `strut_bcc` (2 shifts/k sandwich) | 9,798 | 0.416 s/k | 10,570 | ~1.2 h |
| Part 2 $W_{40} \setminus W_{20}$ — `tpms_schwarzp` (2 shifts/k sandwich) | 9,918 | 0.448 s/k | 10,570 | ~1.3 h |
| Part 2 $W_{40} \setminus W_{20}$ — `cb_06875_n20` (2 shifts/k sandwich) | 12,330 | 0.736 s/k | 10,570 | ~2.2 h |
| **Grand Total Forecast** | — | — | — | **~9.7–10.2 h** (within 16 h single-call limit and 18 h estimate) |

### 5.2 Execution Priority Order, Live Feasibility Gate, and Stopping Rule

1. **Execution order:** (1) Part 1 (reconciliation + A.1 $R$-point); (2) Part 2 through $W_{20}$ for all 4 cases; (3) Part 3 ($n = 30$ quarter-phase audit); (4) Part 2 $W_{40}$ runs in order `sl_exact` $\to$ `strut_bcc` $\to$ `tpms_schwarzp` $\to$ `cb_06875_n20`.
2. **Pre-outcome $S = 40$ feasibility gate (evaluated per case BEFORE reading any $W_{40}$ outcome):**
   - Measure actual wall-clock seconds per factorization $\tau_{\mathrm{fact}}$ from the completed $W_{10}$ run of that case (or 10 timing probe factorizations before $W_{40}$).
   - Compute projected $W_{40}$ runtime $T_{\mathrm{proj}}(S=40) = 10{,}570 \times 2 \times \tau_{\mathrm{fact}} \times 1.15$ and record peak host RAM.
   - **Proceed with $W_{40}$ for that case if and only if:** $T_{\mathrm{proj}}(S=40) \le 4.5\text{ h}$ ($16{,}200\text{ s}$), total elapsed + $T_{\mathrm{proj}}(S=40) \le 14.0\text{ h}$ ($50{,}400\text{ s}$), and peak RAM $\le 16\text{ GiB}$.
   - **Stopping rule on infeasibility or overrun:** If a case fails the pre-outcome gate (or exceeds a hard 4.5 h runtime wall on $W_{40}$, or hits a fatal PARDISO memory/numerical failure), terminate $W_{40}$ cleanly for that case, preserve completed $W_{10}$ and $W_{20}$ results and checkpoints, mark finer convergence ($S = 20 \to 40$) **`untested_infeasible`**, and proceed to any remaining feasible cases. Never substitute an un-nested grid or lower the threshold post hoc.

---

## 6. Decision Rules: Support, Contradiction, Inconclusive, and T22 Disposition

Every criterion below is evaluated separately for each sub-study. **No positive conclusion may be claimed if any prerequisite qualification fails.**

### 6.1 Qualification Gate (Applies to Every Sub-Study)

A comparison is **qualified** only if:
- Zero `odd` raw counts and zero `perturbed` PARDISO pivots across every reported count and bracket endpoint;
- $\Gamma$-point acoustic check passes (exactly 3 modes below $f^* = 10^{-3}$);
- Checked solver uncertainty satisfies $u_{\mathrm{solver}} \le 10^{-5} f^*$ on screened grids ($\le 10^{-7} f^*$ on single-point $R$ checks) AND combined comparison uncertainty satisfies $u_\Delta < 0.05\, M_{\mathrm{eff}}$ for every tested positive margin;
- On Part 3 ($n = 30$), all symmetry generators used for reduction pass the pre-scan symmetry verification gate ($\le 10^{-7} f^*$).

Any failure of this gate makes the affected comparison **inconclusive / unqualified** (blocking a positive claim).

### 6.2 Sub-Study Verdicts

1. **A.1 Exact-vs-Rounded $R$-Point Attribution (Q1 & Q2):**
   - **Supports A.1 correction:** On `sl_exact` at $R$, the reproduced band-6 frequency matches the archived sparse baseline `0.196116915907685` within checked solver uncertainty ($|f_6^{\text{exact}}(R) - 0.196116915907685| \le u_{\mathrm{solver}}(R)$); `sl_rounded` reproduces the historical `0.19670124702310876` within $u_{\mathrm{solver}}(R)$; the exact-vs-rounded difference at $R$ accounts for the reported $\approx 0.30\%$ ($0.29795\%$) exceedance; and the historical tally is reconciled strictly to matched identities only.
   - **Contradicts A.1 correction:** Exact-input $R$ differs from the archived sparse baseline by more than $u_{\mathrm{solver}}(R)$, OR rounded-input $R$ does not account for the $0.30\%$ shift.
   - **Inconclusive:** Solver qualification fails at $R$.

2. **Nested Dense-Grid Convergence — Evaluated Separately per Case (Q3):**
   - **Supports dense-grid convergence (for case $c$):** $W_{40}$ is feasible, completed, and qualified; the final two required nested levels ($W_{20} \to W_{40}$) preserve the archived claim-endpoint count verdict (`n_fail == 0`); AND for BOTH edges (band $j$ and band $j+1$), both the point shift and uncertainty-inclusive inward movement satisfy $\Delta_{\mathrm{inward}}^{\mathrm{worst}}(W_{20} \to W_{40}) < 0.10\, M_{\mathrm{eff}}$ (with any missing/zero guard margin disclosed separately and limiting guard-margin claims).
   - **Contradicts dense-grid convergence (for case $c$):** Either $W_{40}$ discovers a new claim-endpoint or positive-guard count failure absent at $W_{20}$, OR either edge moves inward by $\Delta_{\mathrm{inward}}(W_{20} \to W_{40}) \ge 0.10\, M_{\mathrm{eff}}$ (or moves across a zero-slack guard beyond $u_\Delta$).
   - **Inconclusive / Untested (for case $c$):** $W_{40}$ is `untested_infeasible`, OR the qualification gate fails, OR $\Delta_{\mathrm{inward}} < 0.10\, M_{\mathrm{eff}} \le \Delta_{\mathrm{inward}}^{\mathrm{worst}}$ (uncertainty straddles the $10\%$ threshold).

3. **37-Point Sparse-Set Adequacy — Evaluated Separately from Dense Convergence (Q4, GPT Refinement):**
   - **Supports 37-point adequacy (for case $c$):** Qualified finest nested grid ($W_{40}$) is available; $K_{37}$ and $W_{40}$ agree on claim-endpoint count verdicts (`n_fail == 0`) AND on positive guard-endpoint count verdicts; AND for BOTH edges, the discrepancy between $K_{37}$ and $W_{40}$ (including solver uncertainty: $\Delta_{\mathrm{inward}}^{\mathrm{worst}}(K_{37} \to W_{40})$) is strictly $< 0.10\, M_{\mathrm{eff}}$ AND does not cross any zero-slack guard beyond $u_\Delta$. (Note: if $M_{\mathrm{guard}} \le 0$ as on `tpms_schwarzp` lower edge, adequacy is reported separately for the positive claim margin vs. the missing guard margin, limiting any guard-buffer claim on that edge.)
   - **Contradicts 37-point adequacy (for case $c$):** $W_{10}$, $W_{20}$, $W_{40}$, or $K_{25}$ discovers a claim-endpoint or guard-endpoint violation missed by $K_{37}$, OR $\Delta_{\mathrm{inward}}(K_{37} \to W_{\text{finest}}) \ge 0.10\, M_{\mathrm{eff}}$, OR a dense grid exceeds a zero-slack historical guard beyond $u_\Delta$.
   - **Inconclusive / Limited:** $W_{40}$ is `untested_infeasible` (limiting sparse adequacy strictly to the completed $W_{20}$ comparator), OR solver uncertainty straddles the threshold, OR `reconstructed_unrounded` differs materially from `archived_rounded_37pt` without clear resolution.
   - Separately report $K_{21}$ vs. $K_{25}$ vs. $K_{37}$ to quantify the incremental value of the $M$–$R$ leg and the 16 non-path points (10 interior + 6 adversarial).

4. **Quarter-Phase Outside-Wedge Audit at $n = 30$ (`cb_06875_n30`, Q5):**
   - **Negative control check (prerequisite for detection power):** Claim B must show count failures (`n_fail > 0`) on `cb_06875_n30` under both phases (`0.0` and `0.25`); if Claim B failed to trigger count failures, the scan's detection power is invalid (inconclusive).
   - **Supports positive outside-wedge survival (for `cb_06875_n30`):** Symmetry gate passes; Claim B triggers count failures as expected; across $G_{\pi/4}^{\text{signed}}$, $G_{\pi/8}^{\text{signed}}$, $K_{37}^{\text{signed}}$, and $L_{\text{refine}}$ at both `phase = 0.0` and `phase = 0.25`, Claim A has **zero** count failures (`below == 6` everywhere), the historical upper guard `0.6830589897` has **zero** count failures (`below == 6` everywhere), AND on both nested convergence ($G_{\pi/4}^{\text{signed}} \to G_{\pi/8}^{\text{signed}} \to L_{\text{refine}}$) and outside-vs-inside wedge comparison at `phase = 0.25`, inward edge movement (including solver uncertainty) is $< 0.10\, M_{\mathrm{eff}}$ for both edges. (Explicitly note this tests one near-edge cell and is not a general symmetry-invariance theorem.)
   - **Contradicts positive outside-wedge survival:** Any point in $G_{\pi/4}^{\text{signed}}$, $G_{\pi/8}^{\text{signed}}$, $K_{37}^{\text{signed}}$, or $L_{\text{refine}}$ at `phase = 0.25` (or `0.0`) causes a count failure on Claim A or on the historical upper guard `0.6830589897`, OR moves either edge inward by $\ge 0.10\, M_{\mathrm{eff}}$ relative to the matched in-wedge baseline or coarser nested level.
   - **Inconclusive:** Symmetry verification gate fails, negative control Claim B fails to trigger, solver qualification fails, or uncertainty straddles the $10\%$ threshold.

### 6.3 Production Disposition Handoff to T22

Based strictly on the verdicts above, T02 emits one frozen disposition record for T22 (`production_disposition`):

- **`retain_37pt_scoped`:** All four $n = 20$ cases support both dense-grid convergence ($W_{20} \to W_{40}$) and 37-point sparse adequacy (with any zero-slack guard margin such as `tpms_schwarzp` lower edge explicitly scoped), AND `cb_06875_n30` supports positive outside-wedge survival at `phase = 0.25`. No production sampling-set change is required; manuscript claims remain strictly scoped to tested discrete domains (no continuous-zone proof).
- **`augment_sampling_policy`:** Any contradiction in Q3, Q4, or Q5 occurs (a missed count failure, a guard breach, or an inward edge movement $\ge 10\%$ of $M_{\mathrm{eff}}$). Specify the exact mechanism observed: (a) $M$–$R$ leg miss $\to$ recommend adding $M$–$R$ leg ($K_{25}$ base); (b) off-path interior miss $\to$ recommend denser interior/adversarial sampling or sampling-margin allowance; (c) quarter-phase outside-wedge miss $\to$ recommend $D_{3d}$ signed-image checks at shifted phases.
- **`limit_or_withdraw_affected_claim`:** No contradiction occurs on completed levels, but one or more cases are `untested_infeasible` at $S = 40$, lack a positive guard margin, or fail solver qualification. Keep A.1 and all qualified findings intact; withdraw or narrow claims on every unqualified or missing-margin edge and forward the exact limitation to T22.
