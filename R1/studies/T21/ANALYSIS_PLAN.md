# T21 Confirmatory Analysis Plan: New Box-Pencil Qualification, Predetermined-Domain Competitor Verification, Guard Uncertainty Propagation, and Frozen Reference Thresholds for T08

**Task ID:** T21 (Confirmatory Study — Frozen Prior to Reading Any Confirmatory Outcome)  
**Serves:** A.2, R1.3, R1.4a, R1.4b, R1.4c, R1.6b  
**Dependencies:** T03 (synchronized $(2,3,4)$ conforming $Q_2$ box references & controlled thin-bar voxel diagnosis), T20 (historical same-pencil indexed-bracket and competing-$k$ verification engine), T15 (qualified independent `block_krylov_tight` eigensolver & two-sided Sylvester-inertia / block $M^{-1}$-norm bracketing), T14 (self-similar breakpoint-aligned $Q_2$ box mesh generator & resource scaling), T01 (qualified `SkfemBlochModel` $Q_2$ hexahedral Bloch assembler)  
**Working Directory:** `work/tasks/T21/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, `revision/`, and upstream task folders are strictly read-only; no `.tex`, `.bib`, or parent-repo files are edited).  
**Compute Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment, CPU-only MKL PARDISO with `MKL_CBWR=AUTO,STRICT`, `MKL_NUM_THREADS=16`, `PYTHONDONTWRITEBYTECODE=1` / `python -B`; zero GPU jobs; zero LLM calls).

---

## 1. Research Questions

Task T03 delivered two new box-cell numerical studies using shift-invert ARPACK (`eigsh`, `rtol=1e-10`) with default-pivot PARDISO (`PardisoHermitian2N`), without T15/T20's tight pivoting (`piv_eps=13/14`), without full block $M^{-1}$-norm backsolve error bounds (`delta_M`), without complete competing-$k$ Sylvester inertia exclusion across the predetermined dense $Q_2$ domain at $m_{\mathrm{bar}} = 3, 4$ or across the predetermined 37-point AMM checker domain on non-baseline thin-bar ablation meshes, and without propagating certified solver brackets through fit branches, phase spreads, and both guarded endpoints:

- **New synchronized $(m_{\mathrm{bar}} = 2, 3, 4)$ conforming $Q_2$ box references** for the four historical thin-bar / 316L cells (`ho_cb_c0.6191_w0.0657_nu0.3`, `ho_cb_c0.639_w0.0667_nu0.3`, `ho_cb_c0.4759_w0.0613_nu0.3`, `eng_316L_cb_c0.787_w0.06`): T03 solved 93 carried pencils across the three levels (`ndof = 9,966; 30,720; 69,474`), with maximum residual `rel_res_K = 1.40e-8` and single-vector Parlett radius `1.70e-8` on `eng_316L` ($m_{\mathrm{bar}} = 3$). The seventh band is ultra-flat on the three held-out cells (runner-up gaps of $4.4\times 10^{-16}\text{--}1.5\times 10^{-13}$ among carried wave vectors) and nearly tied between $M$ and $R$ on `eng_316L` (gaps of $1.37\text{--}2.45\times 10^{-9}$), while the full predetermined dense pool ($97\text{--}99$ wave vectors) was screened only at $m_{\mathrm{bar}} = 2$ (with 6 axial neighbors probed at $m_{\mathrm{bar}} = 3$ and no full-pool screening at $m_{\mathrm{bar}} = 4$).
- **Controlled thin-bar voxel diagnosis on `ho_cb_c0.6191_w0.0657_nu0.3`:** T03 ran 42 controlled voxel meshes across $n \in \{20, 30, 40, 60\}$, grid phases $\{0.0, 0.25, 0.5\}$, `default` vs. `doubled` subvoxel sampling $s$, and `hex8` vs. `hex8i` full elements (168 vertex solves + 26 guard replays under $p_{\max} = 2.0$ and $p_{\max} = 1.0$). T03 evaluated only the four symmetry vertices $\{\Gamma, X, M, R\}$ on the 42 runs and screened the 37-point AMM checker domain only on the 3 baseline `phase=0, default, hex8i` runs ($n = 20, 30, 40$), leaving competing-$k$ coverage on the remaining ablation phases, resolutions ($n=60$), `doubled` $s$, and `hex8` meshes untested—particularly salient after T20 showed that at `n=30` on this cell, $[0.25, 0, 0]\pi$ overlaps $\Gamma$ within $10^{-13}$.

This confirmatory study applies T20's independent tight-tolerance, two-sided Sylvester-indexed block $M^{-1}$-norm bracketing and Sylvester inertia domain-exclusion methodology to T03's new models to answer **five research questions**:

1. **Q1 — Same-Pencil Qualification of T03's Synchronized $(2,3,4)$ $Q_2$ Box References (A.2, R1.4a, R1.6b):** On identical assembled $Q_2$ pencils for all 4 cells $\times$ 3 levels across all 93 carried worklist pencils, what are the independent tight-tolerance ($\mathrm{rel\_K} \le 10^{-11}$, $\mathrm{BE} \le 10^{-14}$) two-sided Sylvester-indexed block $M^{-1}$-norm brackets, signed/absolute fixed-$k$ shifts relative to T03, and propagated shifts on `m_bar = 4` conforming upper bounds and both `h_geom` and `h_dof` empirical continuum extrapolations?
2. **Q2 — Predetermined Sampled-Domain Competitor Resolution & Matched-$k$ vs. Re-Searched Bounds (A.2, R1.4a, R1.6b):** When every wave vector in each cell's predetermined dense $Q_2$ sampled domain $S_{\mathrm{dense}}(c)$ ($97\text{--}99$ unique wave vectors) is rigorously excluded by tight Sylvester inertia or promoted to a full certified solve at **all three levels** $m_{\mathrm{bar}} \in \{2, 3, 4\}$ (with 3-level back-evaluation of any promoted competitor), do any non-carried wave vectors beat or overlap T03's carried extrema, and how do **matched-$k$** (`S_carried` and per-fixed-$k$) bounds compare against the **re-searched** full-$S_{\mathrm{dense}}$ bounds on every level and after 3-level extrapolation?
3. **Q3 — Same-Pencil Qualification & Predetermined-Domain Screening of T03's Thin-Bar Voxel Ablation Meshes, Phases, and Factorial Controls (R1.4a, R1.4b, R1.6b):** On identical assembled voxel pencils for all 42 controlled meshes ($168$ vertex pencils) AND across the frozen predetermined voxel sampled domain $S_{\mathrm{vox}}$ (the 35 unique wave vectors of the archived 37-point AMM domain unioned with T03's Q2 carried $k$ points = 39 unique wave vectors), what are the certified indexed brackets, fixed-$k$ shifts, matched-vertex / kept-$k$ vs. re-searched $S_{\mathrm{vox}}$ boundary shifts, and propagated uncertainties on phase spreads, subvoxel-doubling contrasts, `hex8i`-vs-`hex8` contrasts, sampling$\times$element interactions, and unmatched residuals above Q2?
4. **Q4 — Uncertainty Propagation Through Fitted Branches, Phase Spread, and Both Guarded Endpoints (A.2, R1.3, R1.4a, R1.4b, R1.6b):** When certified frequency intervals are propagated conservatively through every bracket corner of:
   - the 3-level revised $Q_2$ continuum extrapolation (`fit_and_regrade`, 8 corners per `(cell, side, h_metric, domain)`),
   - all 26 thin-bar voxel guard replays (`gap_convergence`, 32 corners over `(e_n1, e_n2, e_n3, e_ph25, e_ph50)` under both $p_{\max} = 2.0$ and $p_{\max} = 1.0$, plus released-rule feature suppression), and
   - joint reference-by-checker grading (256 joint corners when paired with T20's certified checker endpoints; 8 reference corners otherwise; plus conforming `m_bar = 4` upper-bound checks),
   do any fit branches (`admissible_order`, `admissible_order_capped`, `inadmissible_*`, `nonmonotone`; `order-fit`, `noise`, `drift_toward_claim`, `fail`, `P_MAX` cap), phase-spread gates, guarded endpoints, or grading/claim verdicts change?
5. **Q5 — Qualification Decision Table and Frozen Reference Thresholds for T08 (A.2, R1.4c, R1.6b):** Under the frozen 5-gate qualification rule (requiring strict local+core refinement adequacy, full solver/indexing qualification, complete predetermined-domain competitor resolution, admissible fit-branch invariance, and decision-driving uncertainty discrimination under the frozen 10% margin rule—never qualifying by nominal refinement or fallback extrapolation alone), which of T03's four new synchronized $(2,3,4)$ $Q_2$ references **qualify**, which remain **unqualified / unresolved**, and what exact **frozen reference qualification protocol and numerical thresholds** are exported to govern T08's 12 prospective cube-and-bar validation cells?

**Scope Boundary (Binding):** T21 qualifies the discrete numerical references and voxel ablation controls produced in T03 on their **frozen meshes, formulations, and predetermined sampled wave-vector domains** and freezes the reference qualification thresholds for T08. Continuous Brillouin-zone sampling adequacy belongs to T02, software/UI projection fixes to T05, parameter sensitivity sweeps to T06/T22, curved-geometry references to T16–T19/T07, and execution of the 12 new prospective cube-and-bar cells to T08.

---

## 2. Data, Splits, and Roles

### 2.1 Read-Only Upstream Inputs & Development Calibration Data (Inspected for Planning Only)

The following immutable archived records and completed upstream task outputs were inspected strictly to freeze exact mesh parameters, predetermined sampled domains, baseline T03 frequencies/residuals/extrapolations/margins, prior-overlap labels, and host RAM/runtime forecasts:

1. **Completed Task T03 (`work/tasks/T03/`, Read-Only):**
   - `protocol_frozen.json`, `q2_raw/*.json` (4 cells), `q2_references.json`, `thinbar_diagnosis.json`, `grading_comparison.json`, `residual_worklist.json` (93 Q2 + 168 voxel records), `historical_regrade.json`, `fit_and_regrade.py`, `run_q2_references.py`, `run_thinbar_diagnosis.py`.
2. **Completed Upstream Qualification & Verification Tasks (Read-Only):**
   - **T01** (`work/tasks/T01/skfem_bloch.py`): qualified conforming $Q_2$ (`hex27`, `intorder=5`) Bloch assembler.
   - **T14** (`work/tasks/T14/box_mesh.py`, `gate_record.json`): canonical breakpoint-aligned self-similar box mesh generator and MKL PARDISO host RAM/runtime scaling.
   - **T15** (`work/tasks/T15/t15_solvers.py`, `gate_record.json`): qualified independent `block_krylov_tight` eigensolver, tight PARDISO wrappers (`PardisoHermitian2NTight`, `PardisoHermitian2NSPD`), and `certify_indexed_brackets`.
   - **T20** (`work/tasks/T20/t20_core.py`, `verdict_effects.json`, `sampled_boundary_shifts.json`): verified real-symmetric $N \times N$ fast path, Method A/B indexed bracketing, Sylvester inertia competing-$k$ exclusion, and certified historical checker guarded-endpoint intervals for the four T03 cells.
3. **Immutable Parent Repository Archive (`C:/AI/AgenticMetamaterials/results/verification/`, Read-Only):**
   - `dolfinx/inputs/<case>.json` and `dolfinx/raw/<case>/{ks_dfx,ks_sub,ks_edge}.json` for reconstructing the exact deterministic predetermined sampled domains $S_{\mathrm{dense}}(c)$ and $S_{\mathrm{vox}}$, plus read-only import (`python -B`) of `amm.geometry`, `amm.fem`, and `amm.bloch` strictly to reproduce T03's exact voxel pencils and guard replay rules.
4. **Explicit Prior-Overlap Disclosure (T20 Stratum `W3a` vs. T21 Stratum `P2`):**
   - **Zero** of T03's 93 synchronized $(2,3,4)$ $Q_2$ pencils (Stratum `P1`) and **zero** of T03's non-baseline thin-bar ablation pencils (`n=60`, `doubled` $s$, `hex8`, or phases `0.25, 0.5` at `n=20, 40, 60`) were solved in T15 or T20.
   - Inside Stratum `P2`, the baseline `default hex8i` pencils of `ho_cb_c0.6191_w0.0657_nu0.3` at `(n=20, phase=0)`, `(n=30, phase in {0, 0.25, 0.5})`, and `(n=40, phase=0)` overlap the historical checker pencils evaluated in T20 Stratum `W3a` (20 vertex pencils out of 168 in `P2a`, plus overlapping $S_{37}$ points on those 5 meshes in `P2b`). In T21, every overlapping pencil is explicitly tagged `prior_T20_checker_overlap = True`, cross-checked for exact same-pencil consistency against T03's assembly, and reported separately from newly unblinded sealed T21 pencils when reporting novel-pencil coverage.

### 2.2 Sealed Confirmatory Data (Strictly Uncomputed Until Plan Freeze)

**Zero** T21 matrix assemblies, tight-PARDISO factorizations, independent `block_krylov_tight` eigensolves, Sylvester inertia competing-$k$ exclusions on $S_{\mathrm{dense}}(c)$ or $S_{\mathrm{vox}}$, matched-$k$ vs. re-searched boundary comparisons, corner uncertainty propagations through `fit_and_regrade` or `gap_convergence`, qualification table rows, or frozen T08 threshold exports have been computed prior to freezing this document. All of the following remain strictly sealed until `tasks/T21/ANALYSIS_PLAN.md` is hashed and frozen:

1. Every independent same-pencil re-solve and certified two-sided Sylvester-indexed block $M^{-1}$-norm bracket across Stratum `P1` (all 93 carried $Q_2$ pencils) and Stratum `P2a` (all 168 thin-bar voxel vertex pencils, excluding only the disclosed 20-pencil `W3a` overlap when counting novel pencils).
2. Every Sylvester inertia exclusion count and promoted competitor solve across $S_{\mathrm{dense}}(c)$ at $m_{\mathrm{bar}} \in \{2, 3, 4\}$ (Stratum `P1`) and across $S_{\mathrm{vox}}$ on the ablation meshes (Stratum `P2b`), plus all 3-level back-evaluations of any newly promoted competitor.
3. All fixed-$k$ shifts, matched-$k$ vs. re-searched sampled-boundary shifts, 8-corner `fit_and_regrade` propagations, phase-spread and factorial-contrast propagations, 32-corner guard-replay propagations (26 sequences $\times$ 2 order caps), 256-corner joint grading propagations, qualification verdicts, and frozen T08 reference thresholds.

---

## 3. Frozen Worklist and Predetermined Sampled Domains (Three Strata)

### Stratum P1 — Synchronized $(m_{\mathrm{bar}} = 2, 3, 4)$ Conforming $Q_2$ Box References (4 Cells $\times$ 3 Levels)

Canonical breakpoint-aligned self-similar $Q_2$ (`hex27`, `intorder=5`) meshes with $(m_{\mathrm{bar}}, m_{\mathrm{stub}}, m_{\mathrm{wing}}, m_{\mathrm{core}}) = (m, 2m, m, 3m)$ for $m \in \{2, 3, 4\}$ (`312`, `1,053`, `2,496` elements; `ndof = 9,966; 30,720; 69,474`; exact spacing ratios $r_{23}=1.500000$, $r_{34}=1.333333$ on every geometric spacing definition):

| Sub-ID | Cell | $(c, w, \nu)$ | $n_b$ | Matched-$k$ $S_{\mathrm{carried}}$ (real / cplx) | Predetermined $S_{\mathrm{dense}}$ (real / cplx) | Extra $k$ Screened per Level | T03 Worst `rel_res_K` (`parlett_df`) & Runner-Up Gap |
|---|---|---|---:|---:|---:|---:|---|
| `P1a` | `ho_cb_c0.6191_w0.0657_nu0.3` | `(0.6191, 0.0657, 0.3)` | 6 | 8 (4 / 4) | 99 (4 / 95) | 91 | `8.06e-11` (`7.17e-12`); b7 gap `7.77e-16`–`1.44e-14` |
| `P1b` | `ho_cb_c0.639_w0.0667_nu0.3` | `(0.639, 0.0667, 0.3)` | 6 | 8 (4 / 4) | 99 (4 / 95) | 91 | `8.21e-11` (`7.24e-12`); b7 gap `4.44e-16`–`6.33e-15` |
| `P1c` | `ho_cb_c0.4759_w0.0613_nu0.3` | `(0.4759, 0.0613, 0.3)` | 6 | 8 (4 / 4) | 98 (4 / 94) | 90 | `1.06e-10` (`9.68e-12`); b7 gap `6.98e-14`–`1.49e-13` |
| `P1d` | `eng_316L_cb_c0.787_w0.06` | `(0.786957, 0.06, 0.3)` | 6 | 7 (4 / 3) | 97 (4 / 93) | 90 | `1.40e-08` (`1.70e-08`, $m=3$ near-$R$); b7 $M$ vs $R$ gap `1.37e-9`–`2.45e-9` |

- **Predetermined $S_{\mathrm{dense}}(c)$ definition (exact, deterministic, zero post-hoc edits):**
  $$S_{\mathrm{dense}}(c) = \mathrm{dedup}_{10^{-6}}\!\bigl(\texttt{kpath(8)} \;\cup\; \texttt{ibz\_interior(40, seed=20261211)} \;\cup\; K_{\mathrm{amm,37}}(c) \;\cup\; K_{\mathrm{dfx}}(c) \;\cup\; S_{\mathrm{carried}}(c)\bigr),$$
  matching `tasks/T03/run_q2_references.py` exactly.
- **All-3-Level Competitor Screening:** Every $k \in S_{\mathrm{dense}}(c) \setminus S_{\mathrm{carried}}(c)$ is screened by tight Sylvester inertia (`piv_eps=13`) at **all three levels** $m_{\mathrm{bar}} = 2, 3, 4$. Any promoted competitor at any level is fully solved and index-certified at that level AND back-evaluated across all three levels $m_{\mathrm{bar}} \in \{2, 3, 4\}$ so matched-$k$ (`S_carried`, plus fixed-$k$ per-point) and re-searched (`S_dense`) multi-level extrapolations are compared on complete, aligned 3-level data.

### Stratum P2 — Controlled Thin-Bar Voxel Ablation Meshes, Phases, and Predetermined $S_{\mathrm{vox}}$ Screening (`ho_cb_c0.6191_w0.0657_nu0.3`)

All **42** controlled voxel meshes from T03 ($c=0.6191, w=0.0657, \nu=0.3, n_b=6$):

| Sub-Stratum | Mesh Grid (`n`, `sampling`, `element`, `phase`) | Meshes | `ndof` Range | Matched-Vertex Worklist (`P2a`) | Predetermined $S_{\mathrm{vox}}$ Domain Screening (`P2b`) |
|---|---|---:|---:|---|---|
| `P2-n20` | `n=20`, `default` ($s=6$), `{hex8, hex8i}`, phases `{0, 0.25, 0.5}` | 6 | 8,718–10,506 | 24 vertex pencils (4 overlap `W3a`) | Full 39-point $S_{\mathrm{vox}}$ inertia screen + promotion on all 6 meshes |
| `P2-n30` | `n=30`, `{default (s=4), doubled (s=8)}`, `{hex8, hex8i}`, phases `{0, 0.25, 0.5}` | 12 | 25,440–28,896 | 48 vertex pencils (12 overlap `W3a`) | Full 39-point $S_{\mathrm{vox}}$ inertia screen + promotion on all 12 meshes |
| `P2-n40` | `n=40`, `{default (s=3), doubled (s=6)}`, `{hex8, hex8i}`, phases `{0, 0.25, 0.5}` | 12 | 54,744–61,974 | 48 vertex pencils (4 overlap `W3a`) | Full 39-point $S_{\mathrm{vox}}$ inertia screen + promotion on all 12 meshes |
| `P2-n60-ph0` | `n=60`, `{default (s=2), doubled (s=4)}`, `{hex8, hex8i}`, `phase=0.0` (guard-driving finest rung) | 4 | 182,682–184,761 | 16 vertex pencils (0 overlap) | Full 39-point $S_{\mathrm{vox}}$ inertia screen + promotion on all 4 guard-driving meshes (subject to Sec. 6 RAM/time gate) |
| `P2-n60-ph25_50` | `n=60`, `{default (s=2), doubled (s=4)}`, `{hex8, hex8i}`, phases `{0.25, 0.5}` (factorial phase audit only) | 8 | 182,682–198,456 | 32 vertex pencils (0 overlap) | 39-point $S_{\mathrm{vox}}$ screen attempted strictly under Sec. 6 RAM/time gate; if gated, `n=60` phases `0.25, 0.5` stay explicitly scoped to matched-vertex (`fixed_k_only`) |

- **Predetermined $S_{\mathrm{vox}}$ definition:**
  $$S_{\mathrm{vox}} = \mathrm{dedup}_{10^{-6}}\!\bigl(K_{\mathrm{amm,37}}(\text{ho\_cb\_c0.6191}) \;\cup\; S_{\mathrm{carried,Q2}}(\text{ho\_cb\_c0.6191})\bigr)$$
  comprising **39** unique wave vectors (4 real vertices `Gamma, X, M, R` + 35 complex wave vectors: the 31 unique complex points of the archived 37-point AMM checker domain plus the 4 complex Q2 carried competitors).
- **26 Frozen Guard-Replay Sequences:** Every one of T03's 26 guard replays—10 on `(20, 30, 40)` (`default` $\times$ `{hex8i, hex8}` $\times$ `{kept_GR, envelope, fixed_X, fixed_Gamma, fixed_R}`, `phase_n=30`) and 16 on `(30, 40, 60)` (`{default, doubled}` $\times$ `{hex8i, hex8}` $\times$ `{envelope, fixed_X, fixed_Gamma, fixed_R}`, `phase_n=40`)—is propagated under BOTH $p_{\max} = 2.0$ and $p_{\max} = 1.0$, AND compared between matched-vertex/`kept_GR` domains and re-searched $S_{\mathrm{vox}}$ domains!

### Stratum P3 — Propagated Uncertainty, Qualification Decision Table, and Frozen T08 Reference Thresholds

Covers:
1. All **4** new synchronized $(2,3,4)$ $Q_2$ cells (evaluated on BOTH `h_geom` and `h_dof`, BOTH `S_carried` and `S_dense`, across all claims A/B and V18/V19), PLUS the **6** historical refinement-inadequate exact-box cells from T03 (`cb_c0.8_w0.3`, 3 held-out thin-bar `1,1,2`, `ho_cb_c0.4094_w0.115` `2,2,3`, `eng_316L` `1,1,2`) carried explicitly as negative controls showing why nominal refinement or fallback extrapolation alone cannot qualify a reference;
2. All **26** thin-bar voxel guard replays ($\times$ 2 order caps = 52 guard evaluations) + phase-spread and factorial-contrast uncertainty envelopes at $n \in \{20, 30, 40, 60\}$;
3. Export of the machine-readable qualification table (`t21_qualification_table.json` / `.csv`) and frozen reference qualification & grading threshold specification (`t08_frozen_reference_thresholds.json`) for T08.

---

## 4. Endpoints, Certified Bracketing Formulas, and Propagation Rules

### 4.1 Same-Pencil Matrix Identity & Numerical Qualification Prerequisite

Before accepting any pencil $(K, M)$, verify and record:
1. **Exact Discrete Identity:**
   - Stratum `P1` ($Q_2$): exact match to `tasks/T03/protocol_frozen.json` and `tasks/T03/q2_raw/<case>.json` (`n_elements_total`, `n_elements_core`, `n_elements_bar_stubs`, `n_dofs_reduced`, `breakpoint_alignment_max_err == 0.0`, `volume_abs_err <= 1e-14`, `orthogonality_min_deg == 90.0`, `skewness_max == 0.0`, `scaled_jacobian_min == 1.0`, exact self-similar spacing ratios $1.500000$ and $1.333333$).
   - Stratum `P2` (voxel): exact match to `tasks/T03/thinbar_diagnosis.json` (`ndof`, `density`, `n_full`, `n_partial`, `n_absent`), bit-identical occupancy `(cov, sub)` against `amm.geometry.design_cell` at default $s$, and bit-identical partial-element FCM matrices between paired `hex8` and `hex8i` meshes.
2. **Hermitian Symmetry & Mass-Matrix SPD Verification:**
   - Raw relative asymmetry $\|K - K^H\|_{\max} / \|K\|_{\max} \le 10^{-14}$ and $\|M - M^H\|_{\max} / \|M\|_{\max} \le 10^{-14}$ prior to exact symmetrization $\frac{1}{2}(A + A^H)$.
   - Strict positive definiteness of $M$: verified by tight Sylvester inertia (`PardisoHermitian2NTight(piv_eps=14)` for complex $k$, or `PardisoRealSymNTight(piv_eps=14)` for real $k \in \{0, \pi\}^3$): `n_neg == 0`, `n_pos == N`, `odd == 0`, `n_perturbed == 0`.
3. **Real-Symmetric $N \times N$ Fast Path Verification (Real $k \in \{0, \pi\}^3$ Only):**
   - For real vertices where $\max|\operatorname{Im}(K)|/\max|K| \le 10^{-14}$ and $\max|\operatorname{Im}(M)|/\max|M| \le 10^{-14}$, verify in Stage 0 on at least one medium-$N$ $Q_2$ pencil ($m_{\mathrm{bar}} = 3$, $N=30{,}720$) and one voxel pencil (`n=40`, `hex8` and `hex8i`) that real-symmetric $N \times N$ (`mtype=-2, piv_eps=13`, `mtype=2` SPD Cholesky) and complex $2N$ agree to $\le 10^{-13}$ in $\lambda$ with identical inertia counts (`odd == 0, n_perturbed == 0`).

### 4.2 Independent Solver Tolerances and Two-Sided Certified Indexed Brackets (T15 / T20 Method)

1. **Stopping & Acceptance Criterion (No Hidden Stagnation Exits):**
   - Record all four per-mode diagnostics on every solved non-rigid mode $(\tilde{\lambda}_j, u_j)$ with $r_j = K u_j - \tilde{\lambda}_j M u_j$: unscaled Euclidean relative residual $\mathrm{rel\_K}_j = \|r_j\|_2 / \max(\|K u_j\|_2, 10^{-300})$, normwise backward error $\mathrm{BE}_j$, scaled normwise residual $\mathrm{comp\_BE}_j = \|r_j\|_2 / (\||K|\,|u_j|\|_2 + |\tilde{\lambda}_j|\,\||M|\,|u_j|\|_2)$, and IEEE-754 float64 SpMV cancellation scale $\eta_{\mathrm{cancel},j} = \epsilon_{\mathrm{mach}}(\||K|\,|u_j|\|_2 + |\tilde{\lambda}_j|\,\||M|\,|u_j|\|_2) / \max(\|K u_j\|_2, 10^{-300})$.
   - Require $\mathrm{rel\_K}_j \le 10^{-11}$ (targeting $10^{-12}$) and $\mathrm{BE}_j \le 10^{-14}$ whenever $\eta_{\mathrm{cancel},j} < 10^{-11}$; if $\eta_{\mathrm{cancel},j} \ge 10^{-11}$, require $\mathrm{BE}_j \le 10^{-14}$ and $\mathrm{comp\_BE}_j \le 5\times 10^{-15}$.
   - Verify stiffness spectrum integrity on **every** solved pencil (including targeted shift-invert Method B solves): at $\Gamma$, $N(\sigma=-0.01) = 0$, exactly 3 rigid modes with $|\tilde{\lambda}| \le 10^{-11}$, and $N(\sigma_{\mathrm{above}}) = 3$ below band 4; away from $\Gamma$, $N(\sigma=0) = 0$ ($K(k) \succ 0$).
2. **Certified Indexed Cluster Bracketing:**
   - **Method A (Full-Window `block_krylov_tight` + Two-Sided Sylvester Inertia + Block $M^{-1}$-Norm Radius):** Used on all $N \le 70{,}000$ pencils (`m_bar = 2, 3, 4` for Stratum `P1`, and `n = 20, 30, 40` for Stratum `P2`), closing the top cluster automatically (`auto_close_top_cluster=True`) so degenerate multiplets are never split.
   - **Method B (Targeted Shift-Invert `block_krylov_tight` + Two-Sided Sylvester Inertia + Block $M^{-1}$-Norm Radius / Direct Indexed Sylvester Bracket):** Used on `n = 60` voxel pencils ($N = 182{,}682\text{--}198{,}456$) where only gap-bounding clusters $(6, 7)$ are needed, with explicit $\Gamma$/non-$\Gamma$ stiffness-spectrum verification (`N(-0.01)=0, N(sigma_above)=3` at $\Gamma$; `N(0)=0` away from $\Gamma$).
   - For every closed cluster $C = [i_0, i_1]$ of multiplicity $m = i_1 - i_0 + 1$, require exact two-sided inertia (`n_neg(sigma_-) == i_0`, `n_neg(sigma_+) == i_1 + 1`, `odd == 0`, `n_perturbed == 0`), solve $M Z_C = R_C$ and second-backsolve error bound $M W_C = M Z_C - R_C$ via SPD Cholesky of $M$, compute:
     $$\Delta_{\lambda}^{\mathrm{cert}}(C) = \frac{\rho_{\mathrm{block}}(C) + \delta_M(C)}{\sqrt{\max(1 - \|U_C^H M U_C - I\|_2,\, 0.5)}}(1 + 10^{-6}),$$
     and verify strict containment $[\tilde{\lambda}_{i_0} - \Delta_{\lambda}^{\mathrm{cert}}(C),\; \tilde{\lambda}_{i_1} + \Delta_{\lambda}^{\mathrm{cert}}(C)] \subset (\sigma_-, \sigma_+)$. Convert strictly positive lower bounds ($\lambda_j^- > 0$) to numerically verified frequency intervals $[f_j^-, f_j^+]$ via $f^* = \sqrt{\lambda} / (2\pi c_t(\nu))$. (Direct indexed Sylvester bracketing refined to $\frac{1}{2}(f^+ - f^-) \le \min(10^{-8} f^*, 10^{-3} M_{\mathrm{eff}})$ is permitted strictly as a Method B fallback if needed.)

### 4.3 Predetermined-Domain Competitor Screening and Sylvester Inertia Exclusion

For every `(case/mesh, level, phase)` with predetermined sampled domain $S$ ($S_{\mathrm{dense}}(c)$ for `P1`, $S_{\mathrm{vox}}$ for `P2`):

1. **Step 1 — Certify the Matched-$k$ Set ($S_{\mathrm{carried}}$ or $S_{\mathrm{vert}}$):** Solve and index-certify every $k$ in the matched set to obtain certified matched boundaries $e_{\mathrm{lo,match}}^- = \max_{k} f_{n_b}^-(k)$ and $e_{\mathrm{hi,match}}^+ = \min_{k} f_{n_b+1}^+(k)$.
2. **Step 2 — Rigorous Sylvester Inertia Exclusion & Competitor Promotion Over $S \setminus S_{\mathrm{match}}$:**
   Define inward screening thresholds with explicit proximity margin $\Delta_{\mathrm{screen}} = \max(10^{-5} f^*, 0.005\, M_{\mathrm{eff}})$ (strictly tighter than the 10% margin rule so every near-tie or competitor is caught):
   $$\sigma_{\mathrm{lo,screen}} = \sigma\bigl(e_{\mathrm{lo,cur}}^- - \Delta_{\mathrm{screen}}\bigr), \qquad \sigma_{\mathrm{hi,screen}} = \sigma\bigl(e_{\mathrm{hi,cur}}^+ + \Delta_{\mathrm{screen}}\bigr).$$
   For every remaining $k \in S \setminus S_{\mathrm{match}}$:
   - Check tight Sylvester inertia (`piv_eps=13`, reusing a single symbolic pattern per mesh) at $\sigma_{\mathrm{lo,screen}}$ and $\sigma_{\mathrm{hi,screen}}$, asserting `odd == 0, n_perturbed == 0`.
   - `n_neg(sigma_lo_screen) == n_b` rigorously proves $f_{n_b}(k) < e_{\mathrm{lo,cur}}^- - \Delta_{\mathrm{screen}} < e_{\mathrm{lo,cur}}^-$, strictly excluding $k$ on the lower edge. If `n_neg < n_b`, $k$ is immediately promoted to a full certified solve and $e_{\mathrm{lo,cur}}^-$ is updated.
   - `n_neg(sigma_hi_screen) == n_b` rigorously proves $f_{n_b+1}(k) > e_{\mathrm{hi,cur}}^+ + \Delta_{\mathrm{screen}} > e_{\mathrm{hi,cur}}^+$, strictly excluding $k$ on the upper edge. If `n_neg > n_b`, $k$ is immediately promoted to a full certified solve and $e_{\mathrm{hi,cur}}^+$ is updated.
   - **Mandatory 3-Level Back-Evaluation (Stratum `P1`):** Any newly promoted competitor $k^*$ on any level $m_{\mathrm{bar}} \in \{2, 3, 4\}$ is evaluated and certified at **all three levels** $m_{\mathrm{bar}} \in \{2, 3, 4\}$ so the re-searched domain $S_{\mathrm{dense}}$ yields complete 3-level envelopes and per-$k$ sequences.
   - **Strict Incomplete-Screening Flag:** If ANY $k \in S$ cannot be excluded or solved within Sec. 6 resource bounds (or gives `odd != 0` or `n_perturbed != 0`), set `competing_k_resolved = False` on that `(mesh, level, side)`, list every unresolved $k$ explicitly, and prohibit qualifying the affected reference or calling the affected boundary `unaffected`.

### 4.4 Strictly Separated Output Layers & Conservative Corner Propagation

T21 writes **four strictly separated structured output layers** under `work/tasks/T21/`:

1. **Layer 1 — Fixed-$k$ Shifts & Certified Brackets (`fixed_k_shifts.{json,csv}`):** Every solved `(stratum, case/run_key, level, phase, sampling, element, k, band)` with T03 baseline `f_T03`, `rel_res_K_T03`, `parlett_df_T03`; T21 certified `f_cert`, `[f_lo, f_hi]`, `u_idx`, `rel_res_K`, `BE`, `comp_BE`, `eta_cancel`, inertia flags, `prior_T20_overlap`; signed shift $\Delta f_{\mathrm{signed}} = f_{\mathrm{cert}} - f_{\mathrm{T03}}$ and worst-case $|\Delta f|_{\max}$.
2. **Layer 2 — Sampled-Boundary Comparison: Matched-$k$ vs. Re-Searched Predetermined Domain (`sampled_boundary_shifts.{json,csv}`):** Separately for `S_carried` vs. `S_dense` (`P1`) and `S_vert` / `S_kept_GR` vs. `S_vox` (`P2`), recording certified boundary intervals $[e^-, e^+]$, boundary uncertainty $u_{\mathrm{idx}}$, shift vs. T03, domain-expansion shift $\Delta_{\mathrm{domain}} = e(S_{\mathrm{full}}) - e(S_{\mathrm{match}})$, `extremizer_changed`, `competing_k_overlap`, `competing_k_resolved`, and counts of solved vs. inertia-excluded vs. unresolved $k$.
3. **Layer 3 — Propagated Fit-Branch, Phase-Spread, Guard-Replay, and Verdict Effects (`propagated_effects.{json,csv}`):**
   - **`P1` Reference Propagation (Exact 8-Corner Envelope per `(case, side, h_metric, domain)`):** Evaluate T03's exact `fit_and_regrade.fit_three_level_revised` across all $2^3 = 8$ corners $(E_2^\pm, E_3^\pm, E_4^\pm)$ for BOTH `h_geom` and `h_dof` and BOTH `S_carried` and `S_dense`. Record `[ext_min, ext_max]`, `[u_min, u_max]`, `[p_min, p_max]`, `fit_branch_invariant` (identical `sequence_class`, `p_cap` regime, and `u_floor` regime across all 8 corners), `h_geom_vs_h_dof_agree`, and joint 256-corner grading (when paired with T20's certified checker endpoints; 8 corners otherwise) plus conforming `m_bar = 4` upper-bound checks.
   - **`P2` Phase-Spread, Factorial Contrast, and 26 Guard-Replay Propagations (Exact 32-Corner Envelope):**
     - Propagate certified intervals through phase spread $P(n, s, \text{elem})$, subvoxel-doubling effect $\Delta_s$, `hex8i`-vs-`hex8` effect $\Delta_{\mathrm{elem}}$, interaction $\Delta_{s\times\mathrm{elem}}$, and unmatched residual excess above Q2 `m_bar=4` and Q2 continuum extrapolation.
     - For every one of the 26 guard-replay sequences under BOTH $p_{\max} = 2.0$ and $p_{\max} = 1.0$ (and under BOTH matched-vertex/`kept_GR` and re-searched $S_{\mathrm{vox}}$ domains), evaluate `amm.bloch.gap_convergence` across all $2^5 = 32$ corners of `(e_n1, e_n2, e_n3, e_ph25, e_ph50)` for both lower and upper edges, recording `guard_branch_invariant` (identical branch among `order-fit`, `noise`, `drift_toward_claim`, `fail`, identical `p_amm` existence in `[0.25, 8.0]`, and identical `P_MAX` cap), `[safe_lo_min, safe_lo_max]`, `[safe_hi_min, safe_hi_max]`, `[ext_min, ext_max]`, `[phase_spread_min, phase_spread_max]`, feature-check suppression status, and joint grading against the newly certified Q2 `ho_cb_c0.6191` reference!
4. **Layer 4 — Qualification Table & Frozen Reference Thresholds for T08 (`t21_qualification_table.{json,csv}` and `t08_frozen_reference_thresholds.json`):** Machine-readable qualification verdict for every T03 new reference (and negative-control historical refinement-inadequate cells) plus the complete frozen reference qualification and grading specification exported to govern T08.

---

## 5. Frozen Baseline Margin Denominators and 10% Discrimination Thresholds

Per the task acceptance rule, for every graded reference edge or claim decision, the governing positive denominator is:
$$M_{\mathrm{eff}}^{\mathrm{grade}} = \min(M_{\mathrm{grade}},\; u_{\mathrm{ref}}), \qquad M_{\mathrm{eff}}^{\mathrm{claim}} = \min(M_{\mathrm{claim}},\; u_{\mathrm{ref}}), \qquad \tau = 0.10\, M_{\mathrm{eff}},$$
where $M_{\mathrm{grade}}$ is the positive distance of the guarded endpoint $s$ to its nearest active grading boundary ($\mathrm{ext} \pm 2u$). When no finite guarded endpoint exists (`no_safe_edge`), or for intrinsic standalone reference discrimination, $M_{\mathrm{eff}}^{\mathrm{ref}} = u_{\mathrm{ref}}$ with $\tau_{\mathrm{ref}} = 0.10\, u_{\mathrm{ref}}$. Both baseline (T03) and newly certified (T21) denominators are evaluated; the stricter (smaller) governs.

Frozen baseline table (computed directly from read-only `tasks/T03/grading_comparison.json` prior to T21 execution):

| Cell | Edge | Spacing | T03 Verdict (`m4` Conf. Check) | $M_{\mathrm{grade}}$ | $u_{\mathrm{ref}}$ | $M_{\mathrm{eff}}^{\mathrm{grade}}$ | 10% Threshold ($\tau$) | `m4` Conf. Margin |
|---|---|---|---|---:|---:|---:|---:|---:|
| `ho_cb_c0.6191_w0.0657_nu0.3` (A) | Lower (b6) | `h_geom` / `h_dof` | `no_safe_edge` (n/a) | n/a | `0.001122` / `0.001036` | `0.001122` / `0.001036` | `1.122e-04` / `1.036e-04` | n/a |
| `ho_cb_c0.6191_w0.0657_nu0.3` (A) | Upper (b7) | `h_geom` / `h_dof` | `unsound` (`unsound_for_certain`) | `0.024052` / `0.025597` | `0.018981` / `0.017436` | `0.018981` / `0.017436` | `1.898e-03` / `1.744e-03` | `0.043033` |
| `ho_cb_c0.639_w0.0667_nu0.3` (A) | Lower (b6) | `h_geom` / `h_dof` | `sound` (`sound_at_sampled_k`) | `0.009347` / `0.009441` | `0.001211` / `0.001118` | `0.001211` / `0.001118` | `1.211e-04` / `1.118e-04` | `0.010558` |
| `ho_cb_c0.639_w0.0667_nu0.3` (A) | Upper (b7) | `h_geom` / `h_dof` | `no_safe_edge` (n/a) | n/a | `0.021934` / `0.020128` | `0.021934` / `0.020128` | `2.193e-03` / `2.013e-03` | n/a |
| `ho_cb_c0.4759_w0.0613_nu0.3` (A/B) | Lower (b6) | `h_geom` / `h_dof` | `no_safe_edge` (n/a) | n/a | `0.000754` / `0.000698` | `0.000754` / `0.000698` | `7.537e-05` / `6.976e-05` | n/a |
| `ho_cb_c0.4759_w0.0613_nu0.3` (A/B) | Upper (b7) | `h_geom` / `h_dof` | `no_safe_edge` (n/a) | n/a | `0.006553` / `0.006070` | `0.006553` / `0.006070` | `6.553e-04` / `6.070e-04` | n/a |
| `eng_316L_cb_c0.787_w0.06` (V19) | Lower (b6) | `h_geom` / `h_dof` | `sound` (`sound_at_sampled_k`) | `0.003276` / `0.003469` | `0.002320` / `0.002127` | `0.002320` / `0.002127` | `2.320e-04` / `2.127e-04` | `0.005596` |
| `eng_316L_cb_c0.787_w0.06` (V19) | Upper (b7) | `h_geom` / `h_dof` | `sound` (`below_upper_bound`) | `0.002392` / `0.002405` | `8.694e-05` / `8.257e-05` | `8.694e-05` / `8.257e-05` | **`8.694e-06` / `8.257e-06`** | `0.002653` |

*(Tightest threshold in T21: `eng_316L_cb_c0.787_w0.06` upper edge at $\tau = 8.257\times 10^{-6}$ under `h_dof` and $8.694\times 10^{-6}$ under `h_geom`. For thin-bar voxel guard replays in Stratum `P2` that produce a finite guarded endpoint—the 5 `n20_30_40_default_hex8i` upper edges under $p_{\max} \in \{2, 1\}$ and the 8 `n30_40_60_doubled` lower edges (`0.107731` `hex8i`, `0.108015` `hex8`)—the applicable margin denominator uses the newly certified `ho_cb_c0.6191` Q2 reference $M_{\mathrm{eff}} = \min(M_{\mathrm{grade}}, u_{\mathrm{ref}})$, including the tight $p_{\max}=1.0$ conforming `m_bar=4` upper-bound margin `0.567330 - 0.563861 = 0.003469` $\Rightarrow \tau_{\mathrm{m4}} = 3.469\times 10^{-4}$; for abstaining guard replays, branch-threshold margins to the `order-fit` (`p in [0.25, 8.0]`), `ratio_p0 = 1.409421`, and phase-noise (`|d| <= 2P`) boundaries are also checked explicitly.)*

---

## 6. Exact Procedure, Incremental Checkpointing, Feasibility Forecast, and Stopping Rule

### 6.1 Execution Stages and Atomic Per-Pencil Checkpointing

Every completed pencil solve and every Sylvester inertia screening batch is written atomically (`mkstemp` + `os.replace`) under `work/tasks/T21/checkpoints/<stage>/<key>.json` before advancing so execution is 100% resumable with zero lost progress:

1. **Stage 0 — Matrix Identity & Real-$N$ vs. Complex-$2N$ Cross-Check:** Verify exact $Q_2$ mesh audit match (`protocol_frozen.json`), exact voxel occupancy/partial-matrix parity (`thinbar_diagnosis.json`), and real-symmetric $N \times N$ vs. complex $2N$ agreement ($\le 10^{-13}$ in $\lambda$, identical inertia) on one $m_{\mathrm{bar}} = 3$ $Q_2$ pencil and one `n=40` `hex8`/`hex8i` voxel pencil.
2. **Stage 1 — Stratum `P1a–d` Matched-$k$ Qualification (93 Carried $Q_2$ Pencils):** Run T15/T20 Method A (`block_krylov_tight`, tight `piv_eps=13/14`, two-sided Sylvester inertia, block $M^{-1}$-norm radius with Cholesky backsolve bound, real $N \times N$ fast path on the 48 real-vertex pencils and complex $2N$ on the 45 complex-$k$ pencils).
3. **Stage 2 — Stratum `P1a–d` Predetermined $S_{\mathrm{dense}}(c)$ Competitor Screening Across All 3 Levels ($m_{\mathrm{bar}} = 2, 3, 4$):** For all 4 cells and all 3 levels, screen all 90–91 non-carried wave vectors in $S_{\mathrm{dense}}(c) \setminus S_{\mathrm{carried}}(c)$ by tight Sylvester inertia (`piv_eps=13`, single symbolic pattern per mesh) at both $\sigma_{\mathrm{lo,screen}}$ and $\sigma_{\mathrm{hi,screen}}$; promote any unexcluded wave vector to full Method A certified solve AND back-evaluate it across all 3 levels $m_{\mathrm{bar}} \in \{2, 3, 4\}$.
4. **Stage 3 — Stratum `P2a` Thin-Bar Voxel Matched-Vertex Qualification (42 Meshes $\times$ 4 Vertices = 168 Pencils):** Run real-symmetric $N \times N$ tight Method A (`n = 20, 30, 40`, 120 pencils) and Method B (`n = 60`, 48 pencils, with explicit $\Gamma$/non-$\Gamma$ stiffness-spectrum checks) on all 42 meshes, tagging the 20 pencils overlapping T20 `W3a` and verifying bit-identity of paired `hex8`/`hex8i` partial-element matrices.
5. **Stage 4 — Stratum `P2b` Predetermined $S_{\mathrm{vox}}$ Screening on Thin-Bar Ablation Meshes:** Screen all 35 non-vertex wave vectors of $S_{\mathrm{vox}}$ by tight Sylvester inertia (`piv_eps=13`) on:
   - Priority 1: all 30 meshes at $n \in \{20, 30, 40\}$ (all phases, `default`/`doubled`, `hex8`/`hex8i`);
   - Priority 2: all 4 guard-driving `phase=0.0` meshes at $n = 60$ (`default`/`doubled` $\times$ `hex8`/`hex8i`);
   - Priority 3: the 8 factorial-only `phase in {0.25, 0.5}` meshes at $n = 60$, executed strictly within the Sec. 6.2 wall-time and RAM gate.
   Promote every unexcluded competitor to a full certified solve.
6. **Stage 5 — Deterministic Propagation, Qualification Audit, T08 Threshold Export, and Writer Handoff:** Pure deterministic post-processing reading only verified checkpoints to emit Layers 1–4 (`fixed_k_shifts.{json,csv}`, `sampled_boundary_shifts.{json,csv}`, `propagated_effects.{json,csv}`, `t21_qualification_table.{json,csv}`, `t08_frozen_reference_thresholds.json`, `t21_summary.json`, and `FOR_WRITER.md`).

### 6.2 Pre-Outcome Feasibility Forecast & Hard Stopping Rules

Anchored directly on T03's measured timings (93 $Q_2$ solves: 1.0 h total without real-$N$ fast path; 42 voxel runs: 0.86 h total), T14's PARDISO benchmarks ($2N = 446{,}892$: 25.7 s/factorization, 22.9 GiB RSS), and T20's real-symmetric $N \times N$ speedups ($\approx 4\times$):

| Stage | Workload | Dominant Cost | Forecasted Wall Time |
|---|---|---|---:|
| Stage 0 | Assembler identity + real-vs-$2N$ check | 3 medium-$N$ cross-checks | ~0.1 h |
| Stage 1 (`P1` matched-$k$) | 93 $Q_2$ pencils ($N = 9{,}966\text{--}69{,}474$) | 45 complex + 48 real-$N$ Method A | ~0.8–1.2 h |
| Stage 2 (`P1` $S_{\mathrm{dense}}$) | 4 cells $\times$ 3 levels $\times$ ~90 extra $k$ inertia screens | `m_bar=4` ($2N=138{,}948$) numeric factorizations + promotions | ~1.2–1.8 h |
| Stage 3 (`P2a` 42 meshes) | 168 real-$N$ voxel vertex pencils ($N = 8{,}718\text{--}198{,}456$) | 48 `n=60` real-$N$ Method B + 120 `n<=40` Method A | ~0.6–0.9 h |
| Stage 4 (`P2b` $S_{\mathrm{vox}}$) | 30 `n<=40` meshes + 4 `n=60` ph0 (+ up to 8 `n=60` ph25/50) | 35 complex $k$ $\times$ 2 inertia shifts per mesh | ~1.5–2.8 h |
| Stage 5 (Compile & Export) | 8/32/256-corner propagation + T08 export | Pure deterministic post-processing | < 0.1 h |
| **Total Forecast** | — | — | **~4.3–6.9 h** (within 8 h est. & 16 h single-call wall) |

**Hard Stopping Rules (Binding):**
- **Host RAM ceiling:** Monitor process RSS and free system RAM before every large-$N$ ($N > 100{,}000$) symbolic factorization. Abort and skip that individual pencil/batch cleanly (freeing PARDISO memory immediately) if RSS exceeds **48 GiB** or available system RAM drops below **16 GiB**.
- **Per-pencil & overall wall-time caps:** Cap any single pencil solve at **45 minutes** (`2,700 s`) and overall compute stages (Stages 0–4) at **14.5 hours** (`52,200 s`) to guarantee clean Stage 5 compilation within the 16-hour call limit.
- **No silent extrapolation or post-hoc tolerance relaxation:** Any skipped, gated, or pivot-perturbed pencil or unscreened competitor is recorded explicitly as `unresolved_infeasible` / `unresolved_competing_k`, blocks qualification of any dependent reference, and restricts any dependent comparison strictly to `fixed_k_only` / `unresolved`.

---

## 7. Decision Rules: Qualification, Support, Contradiction, and Inconclusive Outcomes

### 7.1 Five-Gate Reference Qualification Rule (T03 New References & Frozen T08 Rule)

A new box reference qualifies (`qualification_status = "qualified"`) **if and only if ALL FIVE gates pass simultaneously on BOTH gap edges**:

1. **`Q-Mesh` (Synchronized Local + Core Refinement Adequacy):** Strictly increasing element counts across all 3 levels in every segment (`m_bar`, `m_stub`, `m_wing`, `m_core`) on a pre-frozen self-similar breakpoint-aligned $Q_2$ ladder, with zero breakpoint error, $|\Delta V| \le 10^{-14}$, $90^\circ$ orthogonality, zero skewness, unit scaled Jacobian, and exact geometric spacing-ratio proportionality. *(Nominal refinement alone or non-synchronized segment rounding fails `Q-Mesh` $\Rightarrow$ `disqualified_refinement_inadequate`.)*
2. **`Q-Solver` (Same-Pencil Numerical & Indexing Qualification):** 100% of driving pencils pass exact matrix/DOF identity, Hermitian $K,M$, SPD $M$, stiffness-spectrum checks ($\Gamma$ 3 rigid modes + $N(-0.01)=0, N(\sigma_{\mathrm{above}})=3$; non-$\Gamma$ $N(0)=0$), exact two-sided Sylvester inertia indexing (`odd == 0, n_perturbed == 0`, strict gap containment), independent residual/backward-error targets ($\mathrm{rel\_K} \le 10^{-11}, \mathrm{BE} \le 10^{-14}$ when $\eta_{\mathrm{cancel}} < 10^{-11}$; else $\mathrm{BE} \le 10^{-14}, \mathrm{comp\_BE} \le 5\times 10^{-15}$), and validated positive lower eigenvalue bounds on every gap-bounding mode.
3. **`Q-Domain` (Complete Predetermined-Domain Competitor Resolution):** Every wave vector in $S_{\mathrm{dense}}(c)$ at every level $m_{\mathrm{bar}} \in \{2, 3, 4\}$ is either certified by full solve or rigorously excluded by tight Sylvester inertia (`competing_k_resolved = True`), with every promoted competitor back-evaluated across all 3 levels and matched-$k$ vs. re-searched shifts explicitly documented.
4. **`Q-Fit` (Admissible Order & Branch Invariance — No Fallback Extrapolation):** Both `h_geom` and `h_dof` achieve `sequence_class in {"admissible_order", "admissible_order_capped"}` ($0.5 \le p \le 4.0$, no fallback/non-monotone/inadmissible heuristic) with `fit_branch_invariant = True` across all 8 certified corners on BOTH gap edges, AND agree on grading verdicts whenever compared against checker outputs.
5. **`Q-Margin` (Decision-Driving Uncertainty Discrimination Under the Frozen 10% Margin Rule):** For BOTH `h_geom` and `h_dof`, on BOTH edges and all active claims/verdicts, every propagated solver uncertainty half-width ($u_{\mathrm{idx,prop}}(\mathrm{ext})$, $u_{\mathrm{idx,prop}}(u_{\mathrm{ref}})$, $u_{\mathrm{idx}}(m_4)$, $u_{\mathrm{idx,prop}}(M)$) and (for T21 same-pencil checks vs. T03) every signed shift $|\Delta_{\mathrm{signed}}|$ and combined shift $|\Delta_{\mathrm{signed}}| + u_{\mathrm{idx,prop}}$ satisfies $\le 0.10\, M_{\mathrm{eff}}$ (with $M_{\mathrm{eff}} = \min(M_{\mathrm{grade}}, u_{\mathrm{ref}})$ or $u_{\mathrm{ref}}$ when `no_safe_edge`), AND every edge grade, conforming `m_bar = 4` upper-bound verdict, and claim truth is identical across all certified corners (8 reference corners or 256 joint corners).

### 7.2 Classification of Outcomes (Support, Contradiction, Inconclusive / Unresolved)

- **Support (`qualified` for a `P1` reference; `unaffected` for a `P2` ablation/guard replay):**
  - `P1`: All 5 gates (`Q-Mesh`, `Q-Solver`, `Q-Domain`, `Q-Fit`, `Q-Margin`) pass on both edges. The new synchronized $(2,3,4)$ $Q_2$ reference is certified for manuscript grading and validates the exact protocol exported to T08.
  - `P2`: All driving pencils pass `Q-Solver`, all predetermined $S_{\mathrm{vox}}$ competitors resolve (`competing_k_resolved = True`), `guard_branch_invariant = True` across all 32 corners (both $p_{\max}=2.0$ and $p_{\max}=1.0$), grading/public verdicts are invariant across all corners, and every propagated solver shift and uncertainty on raw edges, phase spreads, factorial contrasts, and guarded endpoints is $\le 0.10\, M_{\mathrm{eff}}$.
- **Contradiction (`unqualified_verdict_or_branch_changed` / `unqualified_margin_exceeded` for `P1`; `affected_branch_or_verdict_changed` / `affected_margin_exceeded` for `P2`):**
  - `Q-Solver` and `Q-Domain` pass, **but** tighter independent solves or newly promoted predetermined-domain competitors change an active fit/guard branch, flip a grading/conforming/claim verdict, fail `Q-Fit` (inadmissible order / non-monotone / `h_geom`-vs-`h_dof` grade conflict), or produce a certified shift exceeding $0.10\, M_{\mathrm{eff}}$. Any such change is reported prominently without hiding or retuning; an affected reference is **not qualified** for empirical continuum grading (conforming `m_bar = 4` upper-bound status is still reported separately).
- **Inconclusive / Scoped Limitation (`unresolved`):**
  - Any failure of `Q-Solver` (indexing/inertia/residual/positive-bound failure) or `Q-Domain` (unscreened or perturbed competitor, resource-gated `unresolved_infeasible`), OR any case where point shifts are $\le 0.10\, M_{\mathrm{eff}}$ while propagated solver uncertainty $u_{\mathrm{idx,prop}}$ straddles $0.10\, M_{\mathrm{eff}}$ or a fit/guard/verdict boundary. In every such case, qualification (or `unaffected`) is strictly withheld, the exact reason code (`unresolved_indexing`, `unresolved_competing_k`, `unresolved_fit_branch`, `unresolved_guard_branch`, `unresolved_infeasible`, `uncertainty_straddles_threshold`) is recorded in the qualification table, and claims are restricted strictly to quantified `fixed_k_only` / fixed-subset shifts.

### 7.3 Frozen Reference Threshold Specification Exported for T08 (`t08_frozen_reference_thresholds.json`)

Upon completion of Stage 5, T21 exports `work/tasks/T21/t08_frozen_reference_thresholds.json` locking the exact prospective reference qualification & grading contract for T08's 12 newly drawn cube-and-bar cells:
- Synchronized $(m_{\mathrm{bar}} = 2, 3, 4)$ canonical breakpoint-aligned $Q_2$ mesh specification (`Q-Mesh` invariants and tolerances);
- Independent `block_krylov_tight` + two-sided Sylvester inertia + block $M^{-1}$-norm bracket tolerances (`Q-Solver`);
- Predetermined $S_{\mathrm{dense}}$ wave-vector screening and 3-level competitor back-evaluation protocol (`Q-Domain`);
- Revised 3-level order-fit rules (`p_min=0.5`, `p_cap=4.0`, `p_max_solve=12.0`, `u_floor_rel=1e-4`, raw-step gate removed, zero fallback qualification, dual `h_geom` & `h_dof` audit, `Q-Fit`);
- 10% solver-uncertainty discrimination rule (`u_idx_prop <= 0.10 * min(M_grade, u_ref)` and `<= 0.10 * u_ref`, `Q-Margin`), explicit separation of conforming `m_bar = 4` Rayleigh-Ritz upper-bound checks from empirical continuum extrapolation, and exact edge/claim grading formulas (`sound`, `marginal`, `unsound`, `ungraded`, `withheld`; `true`, `false`, `indeterminate`, `unresolved`).

### 7.4 House Rules for Downstream Reporting (`FOR_WRITER.md`)

When T21 executes after plan freeze, `work/tasks/T21/FOR_WRITER.md` will enforce all revision house rules: keep file names, paths, tool/library internals, and internal task/stratum labels out of `main.tex` (separate `supplement.tex` at most); omit all lab-report metadata (hashes, clock times, run dates, random seeds, attempt/iteration counts, compute budgets, reruns, and approval records) everywhere including the supplement and tables; state in plain words what was fixed prior to collecting outcomes; describe floating-point mass solves and Sylvester counts as *numerically verified inclusion brackets* and `comp_BE` as a *scaled normwise residual*; and preserve historical Table 2 numbers intact.
