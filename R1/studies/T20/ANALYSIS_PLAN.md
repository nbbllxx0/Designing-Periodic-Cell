# T20 Confirmatory Analysis Plan: Historical Same-Pencil Residual Impact on Fixed-$k$ Eigenvalues, Sampled Boundaries, Guard Branches, and Verdicts

**Task ID:** T20 (Confirmatory Study — Frozen Prior to Reading Any Confirmatory Outcome)  
**Serves:** A.2, A.4, R1.3, R1.4a, R1.4b, R1.4c, R1.6b  
**Dependencies:** T04 (historical residual audit & worklist), T15 (qualified independent eigensolver & indexed Sylvester-inertia / mass-solve bracketing engine)  
**Working Directory:** `work/tasks/T20/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, and `revision/` are read-only; no `.tex`, `.bib`, or parent-repo files are edited).  
**Compute Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment, CPU-only MKL PARDISO with `MKL_CBWR=AUTO,STRICT`, `MKL_NUM_THREADS=16`, `PYTHONDONTWRITEBYTECODE=1` / `python -B`; zero GPU jobs; zero LLM calls).

---

## 1. Research Questions

Historical residual aggregation (T04) showed that Euclidean relative residuals $\|K x - \lambda M x\|_2 / \max(\|K x\|_2, 10^{-300})$ exceeded $10^{-8}$ on 6/8 $Q_1$ identity cells (up to $9.670 \times 10^{-8}$ on DOLFINx and $3.234 \times 10^{-8}$ on AMM, preserving the literal **weak** Q1 grade), reached $4.807 \times 10^{-5}$ on near-$\Gamma$ acoustic modes of $Q_2$ `strut_bcc`, $3.329 \times 10^{-6}$ on $Q_2$ `tpms_schwarzp`, up to $9.882 \times 10^{-8}$ on $Q_2$ bounding bands, and $(1.30\text{--}5.53)\times 10^{-8}$ at several actual historical gap-edge extrema (including two omitted $n=30$ box levels and historical thin-bar points). Because Euclidean relative residuals neither certify global mode index/multiplicity nor bound frequency or band-edge errors directly, this confirmatory study answers five questions on **identical historical assembled pencils** $(K, M)$:

1. **Q1 — Worst Historical $Q_1$ Identity Rows (A.4, R1.6b):** On identical $Q_1$ finite-cell identity pencils (`cb_c0.8_w0.3_nu0.3` and `strut_bcc_R0.27_r0.06_nu0.342`, plus `cb_c0.6_w0.3_nu0.3` as a secondary completeness check), what are the index-certified frequency shifts and mass-norm brackets of historical DOLFINx and AMM solves across all archived $Q_1$ wave vectors and modes $1 \dots n_b+4$? (Preserving the literal historical **weak** $Q_1$ grade regardless of frequency agreement.)
2. **Q2 — BCC and Schwarz P $Q_2$ Residual Maxima (A.4, R1.6b):** On identical $Q_2$ finite-cell pencils for `strut_bcc_R0.27_r0.06_nu0.342` ($n=16, 20, 30$) and `tpms_schwarzp_d0.25_nu0.3` ($n=16, 20$), what are the certified fixed-$k$ shifts and indexed brackets at both the near-$\Gamma$ acoustic iteration-cap maxima ($4.807 \times 10^{-5}$ and $3.329 \times 10^{-6}$) and the bounding-band residual maxima ($5.431 \times 10^{-8}$ and $7.552 \times 10^{-8}$), and do any near-$\Gamma$ or bounding-band residual errors propagate to the gap-bounding bands $(n_b, n_b+1)$?
3. **Q3 — Historical Thin-Bar Reference and Checker Points (A.2, R1.4a, R1.4b, R1.4c, R1.6b):** On the historical `1, 1, 2` exact-box DOLFINx $Q_2$ pencils (`n=15, 20, 30`) and historical AMM `hex8i` checker pencils (`n=20, 30, 40` and `n=30` phases `0.0, 0.25, 0.5`; `n=30, 40, 60` and `n=40` phases for `eng_316L`) for the old thin-bar cells (`ho_cb_c0.6191_w0.0657_nu0.3`, `ho_cb_c0.639_w0.0667_nu0.3`, `ho_cb_c0.4759_w0.0613_nu0.3`, `eng_316L_cb_c0.787_w0.06`), did eigensolver residuals or competing near-degenerate wave vectors (e.g. $X$ vs. $[0.9969,0,0]\pi$, separated by $10^{-15}$) materially affect the historical reference edges (e.g. `0.559896`), historical checker safe edges (e.g. `0.606894`), guard branches, or claim/edge verdicts?
4. **Q4 — Sampled-Boundary Impact Across All 8 Historical V1c Comparison Cells (A.4, R1.3, R1.6b):** Freezing the exact archived sampled $k$-domains of each comparison (both the reference $k$-set $S_{\mathrm{ref}}$ driving `compare.py` extrapolation and the full level-wide archived $k$-set $S_{\mathrm{all}}$, plus each cell's archived checker $k$-set $K_{37}$ and `edge_k_kept`), what are the certified **fixed-$k$ shifts**, **sampled-boundary shifts** (after re-solving or rigorously excluding every competing extremum on $S$), and **propagated reference/checker interval shifts** across all driving reference levels and checker levels and phases?
5. **Q5 — Guard-Branch and Verdict Robustness (R1.6b, A.4, R1.3):** When validated positive frequency bounds are propagated conservatively through `max`/`min` over $S$, multi-level Richardson extrapolation (`compare.py`), multi-level + multi-phase checker guards (evaluated separately under both the archived V1c guard rule and the released v0.2.0 guard rule), rigorous conforming upper-bound checks, and claim decisions, which sampled decisions satisfy the strict pre-registered `unaffected` criterion (shifts and indexed uncertainties $\le 10\%$ of $\min(M_{\mathrm{grade}}, u_{\mathrm{ref}})$ and unchanged verdict across all certified corners), which are `affected`, and which remain strictly `unresolved` or limited to `fixed_k_only`?

**Scope Boundary (Binding):** T20 isolates **same-pencil eigensolver error** on the **frozen archived discrete models and archived sampled $k$-domains**. It does **not** alter geometry, mesh discretization, element formulation, or Brillouin-zone sampling; continuous-BZ coverage belongs to T02, thin-bar mesh/formulation causes to T03, and new-model residuals to T21.

---

## 2. Data, Splits, and Roles

### 2.1 Read-Only Historical Archived Inputs & Prior Qualification Data (Inspected for Planning Only)

The following immutable archived records and completed upstream task outputs were inspected **strictly** to freeze exact cell specifications, archived sampled $k$-domains, archived frequencies/residuals, historical guard branches, margin denominators, and host RAM/runtime scaling forecasts:

1. **Submitted Historical Archive (Read-Only, `C:/AI/AgenticMetamaterials/results/verification/`):**
   - `dolfinx/inputs/<case>.json`, `dolfinx/<case>.json`, `dolfinx/summary.csv`, `dolfinx/raw/<case>/q1id_n20.json`, `dolfinx/raw/<case>/q2_n*.json`, `dolfinx/amm/<case>_id_n20_ks_id.json` for all 8 V1c cells.
   - `v21_heldout/results.json`, `v21_heldout/certs/<cid>_A.json`, and `dolfinx/raw/<cid>/q2_n*.json` for the three historical thin-bar held-out cells (`ho_cb_c0.6191_w0.0657_nu0.3`, `ho_cb_c0.639_w0.0667_nu0.3`, `ho_cb_c0.4759_w0.0613_nu0.3`).
   - `v18/references.json`, `v19/rejudge.json`, `dolfinx/inputs/eng_316L_cb_c0.787_w0.06.json`, and `dolfinx/raw/eng_316L_cb_c0.787_w0.06/q2_n*.json` for the historical `316L` thin-bar engineering filter.
2. **Completed Upstream Tasks (Read-Only):**
   - **T04** (`work/tasks/T04/historical_residual_audit.json`, `table_q1_identity.csv`, `table_q2_levels.csv`, `table_actual_extrema.csv`, `table_cap_hits.csv`, `table_alternate_solver_coverage.csv`): supplies the deduplicated historical residual worklist and stop-basis classifications.
   - **T14** (`work/tasks/T14/gate_record.json`): supplies measured MKL PARDISO host RAM and factorization runtime scaling up to $N = 223{,}446$ (`n_real2n = 446,892`, 11.5 GiB PARDISO peak, 22.9 GiB RSS, 25.7 s/factorization).
   - **T15** (`work/tasks/T15/gate_record.json`, `t15_solvers.py`): supplies the qualified independent eigensolver (`block_krylov_tight`), tight PARDISO wrappers (`PardisoHermitian2NTight`, `PardisoHermitian2NSPD`), and `certify_indexed_brackets`.
     - **Explicit Prior Qualification Overlap Disclosure:** Three historical BCC pencils (`BCC_Q1_id_n20_nearGamma`, `BCC_Q2_fcm_n16_nearGamma`, `BCC_Q2_fcm_n16_Gamma`) were already solved during T15 solver qualification. In T20, those three points are labeled explicitly as `prior_T15_qualification_overlap`, kept transparently separated from newly evaluated sealed T20 pencils, and never counted as newly unblinded confirmatory data when reporting novel-pencil coverage.

### 2.2 Sealed Confirmatory Data (Uncomputed Until Plan Freeze)

**Zero** new T20 assemblies, factorizations, eigensolves, Sylvester inertia exclusions, mass-norm inclusion radii, fixed-$k$ shift evaluations, sampled-boundary propagations, or verdict re-evaluations have been executed before freezing this plan. All of the following remain strictly sealed until `tasks/T20/ANALYSIS_PLAN.md` is hashed and frozen:

1. Every new same-pencil re-solve and certified indexed bracket across Strata W1, W2, W3, and W4 (all DOLFINx $Q_1$, DOLFINx exact-box $Q_2$, DOLFINx FCM $Q_2$, and AMM `hex8i` checker levels & phases, excluding only the 3 already-disclosed T15 BCC qualification pencils).
2. All competing-$k$ Sylvester inertia exclusion counts and competing-extremum re-solves across every frozen archived sampled domain ($S_{\mathrm{ref}}$, $S_{\mathrm{all}}$, $K_{37}$, `edge_k_kept`).
3. All fixed-$k$ shifts, sampled-boundary shifts, corner-propagated reference extrapolations, corner-propagated checker guard intervals, guard-branch invariance outcomes, and verdict/margin decisions.

---

## 3. Frozen Worklist (Four Explicit Strata)

Every archived sampled domain $S$ is **frozen identically** to the deduplicated wave-vector list stored in the submitted historical JSON file for that `(case, model, level, phase)`. No wave vector is added to or dropped from any archived domain.

### Stratum W1 — Two Worst $Q_1$ Identity Rows (+ Secondary Completeness Check)
Exact $Q_1$ finite-cell identity model (`fcm_id`, `deg=1`, 1-point sub-cube midpoint rule on partial voxels, exact `2x2x2` Gauss stiffness & exact mass on full voxels; `n=20`), compared against both archived `q1id_n20.json` (DOLFINx) and `<case>_id_n20_ks_id.json` (AMM) across bands $1 \dots n_b+4$:

| Sub-ID | Case | Role | `ndof` | Unique $k$ in Archived `q1id_n20` | Historical Worst Non-Rigid Residual & Location |
|---|---|---|---:|---:|---|
| `W1a` | `cb_c0.8_w0.3_nu0.3` | Primary worst DOLFINx $Q_1$ row | 16,062 | 5 | DFX $9.670 \times 10^{-8}$ ($\Gamma$, b7 in `[7,8]`); AMM $5.861 \times 10^{-9}$ ($R$, b9 in `[9,10]`) |
| `W1b` | `strut_bcc_R0.27_r0.06_nu0.342` | Primary worst AMM / dual-failure $Q_1$ row | 9,798 | 6 (1 T15 overlap + 5 sealed) | AMM $3.234 \times 10^{-8}$ (cap) & DFX $5.958 \times 10^{-8}$ at near-$\Gamma$ `[0.0099,0.0066,0.0033]` b1; interior b13 $4.106 \times 10^{-8}$ |
| `W1c` | `cb_c0.6_w0.3_nu0.3` | Secondary completeness check (2nd-worst DFX $Q_1$) | 9,678 | 6 | DFX $9.429 \times 10^{-8}$ ($M$, b10); AMM $9.671 \times 10^{-11}$ ($X$, b10) |

### Stratum W2 — BCC and Schwarz P $Q_2$ Residual Maxima
Exact historical $Q_2$ shared-voxel FCM pencils (`qsub=2` tensor Gauss on $s^3$ sub-cubes for partial cells, exact `qdeg=6` on full cells), targeting both pooled non-rigid (near-$\Gamma$ cap-hit) maxima and bounding-band maxima:

| Sub-ID | Case | Level $n$ | `ndof` | Target Wave Vectors ($k/\pi$) | Historical Target Residual(s) |
|---|---|---:|---:|---|---|
| `W2a` | `strut_bcc_R0.27_r0.06_nu0.342` | 30 | 186,534 | `[0.000953, 0.000953, 0]` (max cap hit), plus `[0.0031, 0, 0]`, `[0.003125, 0, 0]` (if feasible; see Sec. 6) | b1 $4.807 \times 10^{-5}$ (overall Q2 max, direct cap); b12/b13 $1.52\text{--}1.57 \times 10^{-10}$ |
| `W2b` | `strut_bcc_R0.27_r0.06_nu0.342` | 20 | 66,846 | `[0.000953, 0.000953, 0]` (near-$\Gamma$ cap hit) and `[0.25, 0.25, 0]` (BCC bounding-band max) | b1 $1.612 \times 10^{-5}$ (cap); b12 $5.431 \times 10^{-8}$ (inferential) |
| `W2c` | `strut_bcc_R0.27_r0.06_nu0.342` | 16 | 37,302 | `[0.000953, 0.000953, 0]` (`prior_T15_overlap`) and `[0.25, 0.25, 0]` (sealed) | b1 $9.524 \times 10^{-6}$ (cap); b12 $3.193 \times 10^{-8}$ |
| `W2d` | `tpms_schwarzp_d0.25_nu0.3` | 20 | 70,098 | `[0.003125, 0, 0]` (Schwarz P overall max), `[0.75, 0, 0]` (bounding-band max), plus optical max $k$ | b1 $3.329 \times 10^{-6}$ (cap); b6 $7.552 \times 10^{-8}$ |
| `W2e` | `tpms_schwarzp_d0.25_nu0.3` | 16 | 38,922 | `[0.003125, 0, 0]` (cap hit) and `[1, 0.5, 0]` (bounding-band max) | b2 $2.141 \times 10^{-6}$ (cap); b7 $5.743 \times 10^{-8}$ |

### Stratum W3 — Old Thin-Bar Points (Historical Exact-Box `1, 1, 2` Reference + AMM Checker Levels & Phases)
Exact historical `cube_bars_axes(c, w, n)` $Q_2$ pencils AND exact historical `amm.certify._mesh` (`hex8i`) checker pencils on the four historical thin-bar cells:

| Sub-ID | Case | Reference Levels & `ndof` (`ks_ref`) | Checker Levels & Phases | Key Historical Targets & Competing-$k$ Risks |
|---|---|---|---|---|
| `W3a` | `ho_cb_c0.6191_w0.0657_nu0.3` (Primary) | $n=15$ (`21,468`), $n=20$ (`60,264`), $n=30$ (`157,134`; real $R, X$) | $n=20, 30, 40$; phases `0, 0.25, 0.5` at $n=30$ (`edge_k_kept`: $R$ / $\Gamma, R$) | $n=15$ `hi` $1.933\times 10^{-8}$ (runner-up gap $2.78\times 10^{-15}$ between $X$ and $[0.9969,0,0]$); $n=20$ `hi` gap $1.78\times 10^{-15}$; $n=30$ `hi` at $X$ $1.615\times 10^{-8}$ (`0.559896`); AMM `safe_hi = 0.606894` (`unsound`) |
| `W3b` | `ho_cb_c0.639_w0.0667_nu0.3` | $n=15$ (`21,468`), $n=20$ (`60,264`), $n=30$ (`211,038`; real $R, \Gamma$) | $n=20, 30, 40$; phases `0, 0.25, 0.5` at $n=30$ | $n=15$ `hi` $1.043\times 10^{-8}$ (runner-up gap $9.99\times 10^{-16}$); $n=20$ `hi` gap $2.74\times 10^{-14}$; AMM `safe_lo = 0.114231` (`sound`), `hi` `no_safe_edge` |
| `W3c` | `ho_cb_c0.4759_w0.0613_nu0.3` | $n=15$ (`11,340`), $n=20$ (`22,116`), $n=30$ (`80,142`; real $R, \Gamma$) | $n=20, 30$ claim-count check (`n_failures > 0` at every $n$) | $n=15$ near-$\Gamma$ max res $6.962\times 10^{-7}$; `hi` runner-up gaps $8.66\times 10^{-15}$ ($n=15$) & $1.65\times 10^{-14}$ ($n=20$); AMM claim-count failure audit |
| `W3d` | `eng_316L_cb_c0.787_w0.06` | $n=15$ (`37,068`), $n=20$ (`89,940`), $n=30$ (`355,422`; real $R$ only — subject to Sec. 6 RAM gate) | $n=30, 40, 60$; phases `0, 0.25, 0.5` at $n=40$ (V18/V19) | $n=20$ b6/b7 max $3.322\times 10^{-8}$; $n=15,20$ `hi` runner-up gap $3.15\times 10^{-11}$; tightest $10\%$ margin `6.673e-06` (`u_hi = 6.673e-05`) |

### Stratum W4 — All 8 Historical V1c Comparison Cells (Reference Levels + Checker Levels & Phases)
Covers **all 8** V1c cells at every driving reference level (`levels_reference`, plus `n=10` for `coarse_reference` on the four boxes where `levels_reference = [15, 20, 30]`) AND every driving AMM checker level (`n=20, 30, 40`) and grid phase (`phase = 0.0, 0.25, 0.5` at `n=30`):

| Case | Model | $n_b$ | Reference Levels (`ndof`) | Archived $S_{\mathrm{ref}}$ (`ks_ref`) | Checker Levels & Phases (`edge_k_kept`) | Notable Residual / Competing-$k$ Features |
|---|---|---:|---|---|---|---|
| `cb_c0.6_w0.2_nu0.342` | exact $Q_2$ | 6 | 15 (`25,428`), 20 (`57,810`), 30 (`186,942`, real) [+10 (`8,166`)] | 2 real: $R, \Gamma$ | $n=20,30,40$; ph `0,0.25,0.5`@30 ($R$ / $X$) | Omitted $n=30$ $R$ b6 `3.012e-8`; $n=15$ level-wide `hi` at $X$ vs `[0.9969,0,0]` (`3.67e-12` gap) differs from $S_{\mathrm{ref}}$ ($\Gamma$) |
| `cb_c0.8_w0.3_nu0.3` | exact $Q_2$ | 6 | 10 (`11,448`), 15 (`64,494`), 20 (`118,458`) | 6 (4 real + 2 complex) | $n=20,30,40$; ph `0,0.25,0.5`@30 ($X$ / $R$) | $n=20$ `hi` $R$ vs `[0.9995,0.9995,0.9995]` (`1.68e-8` gap); historical V1c `noise` vs released `drift_toward_claim` branch |
| `cb_c0.5_w0.2_nu0.3` | exact $Q_2$ | 6 | 15 (`16,740`), 20 (`41,634`), 30 (`154,962`, real) [+10 (`8,166`)] | 2 real: $R, X$ | $n=20,30,40$; ph `0,0.25,0.5`@30 ($X$ / $X$) | Omitted $n=30$; `lo` shifts $X \to R$ between $n=15$ and $n=20$; $n=20$ `hi` $X$ vs `[0.9969,0,0]` (`1.18e-11` gap); V1c vs released branch |
| `cb_c0.6_w0.3_nu0.3` | exact $Q_2$ | 6 | 15 (`32,556`), 20 (`69,690`), 30 (`226,686`, real) [+10 (`9,678`)] | 2 real: $X, \Gamma$ | $n=20,30,40$; ph `0,0.25,0.5`@30 ($X$ / $\Gamma$) | Omitted $n=30$; near-$\Gamma$ cap hits $2.36\times 10^{-6}$ at $n=20$; $n=20$ `hi` $\Gamma$ vs `[0.0031,0,0]` (`5.52e-9` gap); V1c vs released branch |
| `cb_c0.7_w0.3_nu0.3` | exact $Q_2$ | 6 | 15 (`44,124`), 20 (`89,898`), 30 (`293,754`, real) [+10 (`13,212`)] | 2 real: $X, R$ | $n=20,30,40$; ph `0,0.25,0.5`@30 ($X$ / $R$) | Omitted $n=30$ $R$ b7 `1.402e-8`; $n=20$ $R$ b7 `5.533e-8` (max actual-extremum res) vs `[1,0.999,0.999]` (`3.16e-8` gap) |
| `tpms_schwarzp_d0.25_nu0.3` | FCM $Q_2$ | 6 | 16 (`38,922`), 20 (`70,098`), 30 (`207,966`, real) | 4 real: $X, \Gamma, M, R$ | $n=20,30,40$; ph `0,0.25,0.5`@30 ($X$ / $\Gamma$) | Missing historical SLEPc; $n=16,20$ `hi` $\Gamma$ vs `[0.0031,0,0]` (`1.0e-10` gap); $n=30$ `hi` $\Gamma$ vs $X$ (`3.71e-6` gap); AMM `p ≈ 2.03` near `P_MAX=2` cap |
| `strut_bcc_R0.27_r0.06_nu0.342` | FCM $Q_2$ | 12 | 16 (`37,302`), 20 (`66,846`), 30 (`186,534`) | 7 (4 real + 3 near-$\Gamma$ complex) | $n=20,30,40$; ph `0,0.25,0.5`@30 ($\Gamma$ / $\Gamma$) | Missing historical SLEPc; overall Q2 max `4.807e-5`; $\Gamma$ vs `[0.000953,0.000953,0]` gap `3.42e-8` (b12) and `1.07e-7` (b13) |
| `thin_sl_c0.402_w0.061_nu0.3` | FCM $Q_2$ | 6 | 16 (`41,874`), 20 (`74,250`), 30 (`222,126`, real) | 4 real: $R, X, \Gamma, M$ | $n=20,30,40$; ph `0,0.25,0.5`@30 ($R$ / $\Gamma$) | Only `marginal` historical verdict (`lo`); $n=30$ `hi` at $X$ `1.296e-8` vs $\Gamma$ (`5.92e-10` gap); tightest V1c $10\%$ threshold `1.590e-05` (`u_hi = 1.590e-4`) |

---

## 4. Endpoints, Certified Bracketing Formulas, and Propagation Rules

### 4.1 Same-Pencil Matrix Identity & Numerical Qualification Gate (Prerequisite)

Before computing any shift on a pencil $(K, M)$, verify and log:
1. **Exact Discrete Identity:**
   - Exact DOF count equality: `ndof_rebuilt == ndof_archived`.
   - Exact-box $Q_2$: `cube_bars_axes(c, w, n)` matches archived `cells_per_axis`, `n_cells`, `h_max`, `h_min` to $\le 10^{-14}$ (`qdeg = 6`).
   - Shared-voxel FCM $Q_2$ / $Q_1$: exported `(cov, sub)` matches archived `fcm_info[str(n)]` (`n_cells`, `n_partial`, `s` exact integers; `|density - density_hist| <= 1e-14`), using `qsub=2` for FCM $Q_2$ and 1-point sub-cube midpoint for $Q_1$ `fcm_id`.
   - AMM checker pencils: assembled directly from `amm.certify._mesh(spec, n, nu, phase=phase)` (`hex8i` full + finite-cell partial), matching archived certificate `ndof` identically.
2. **Hermitian Symmetry and Mass-Matrix SPD Verification:**
   - Raw relative asymmetry $\|K - K^H\|_{\max} / \|K\|_{\max} \le 10^{-14}$ and $\|M - M^H\|_{\max} / \|M\|_{\max} \le 10^{-14}$ prior to exact symmetrization $\frac{1}{2}(A + A^H)$.
   - Strict positive definiteness of $M$: verified via tight Sylvester inertia (`PardisoHermitian2NTight(piv_eps=14)` or real-symmetric $N \times N$ `mtype=-2, piv_eps=14` for real $k \in \{0,\pi\}^3$): `n_neg == 0`, `n_pos == N`, `odd == 0`, `n_perturbed == 0`.
3. **Real-Symmetric $N \times N$ Fast Path Equivalence (Real $k \in \{0, \pi\}^3$ Only):**
   - For high-symmetry vertices $k \in \{0, \pi\}^3$ where $\max|\operatorname{Im}(K)| = \max|\operatorname{Im}(M)| = 0$, real-symmetric $N \times N$ PARDISO (`mtype=-2, piv_eps=13` and `mtype=2` SPD Cholesky) is algebraically identical to the complex $2N$ form at $\approx 4\times$ lower RAM and runtime. Before using the real path on any $N > 80{,}000$ pencil, verify on at least one medium-$N$ pencil per family ($Q_2$ exact box, $Q_2$ FCM, AMM `hex8i`) that real $N \times N$ and complex $2N$ agree to $\le 10^{-13}$ in $\lambda$ and give identical inertia counts (`odd == 0, n_perturbed == 0`).

### 4.2 Target Independent Solver Tolerance & Certified Indexing / Bracketing

1. **Target Independent Residual Tolerance ($\le 10^{-11}$ Where Numerically Meaningful):**
   - For every solved non-rigid mode $(\tilde{\lambda}_j, u_j)$ with residual $r_j = K u_j - \tilde{\lambda}_j M u_j$, compute and record all four diagnostics:
     - Unscaled Euclidean relative residual: $\mathrm{rel\_K}_j = \|r_j\|_2 / \max(\|K u_j\|_2, 10^{-300})$;
     - Normwise backward error: $\mathrm{BE}_j = \|r_j\|_2 / \bigl((\|K\|_F + |\tilde{\lambda}_j|\,\|M\|_F)\|u_j\|_2\bigr)$;
     - Componentwise backward error: $\mathrm{comp\_BE}_j = \|r_j\|_2 / \bigl(\||K|\,|u_j|\|_2 + |\tilde{\lambda}_j|\,\||M|\,|u_j|\|_2\bigr)$;
     - IEEE-754 float64 SpMV cancellation floor: $\eta_{\mathrm{cancel},j} = \epsilon_{\mathrm{mach}}\bigl(\||K|\,|u_j|\|_2 + |\tilde{\lambda}_j|\,\||M|\,|u_j|\|_2\bigr) / \max(\|K u_j\|_2, 10^{-300})$.
   - **Stopping & Acceptance Criterion (No Hidden Stagnation Exits):**
     - Whenever $\eta_{\mathrm{cancel},j} < 10^{-11}$ (numerically meaningful regime: all optical and gap-bounding bands), require $\mathrm{rel\_K}_j \le 10^{-11}$ (targeting $10^{-12}$ in `block_krylov_tight`) **and** $\mathrm{BE}_j \le 10^{-14}$.
     - Whenever $\eta_{\mathrm{cancel},j} \ge 10^{-11}$ (small-$\lambda$ near-$\Gamma$ acoustic modes or extreme soft modes where float64 SpMV rounding prevents unscaled $\mathrm{rel\_K}_j \le 10^{-11}$), require $\mathrm{BE}_j \le 10^{-14}$ **and** $\mathrm{comp\_BE}_j \le 5 \times 10^{-15}$ (T15's qualified criterion), and record the exact cancellation floor $\eta_{\mathrm{cancel},j}$ alongside $\mathrm{rel\_K}_j$.
     - At $\Gamma$, require exactly 3 rigid modes with $|\tilde{\lambda}| \le 10^{-11}$ and $N(\sigma=-0.01) = 0$; outside $\Gamma$, require $N(\sigma=0) = 0$ (strict positive definiteness of $K(k)$).

2. **Certified Index/Multiplicity Verification and Mass-Norm Inclusion Radius / Direct Indexed Bracket:**
   - **Method A (T15 Full-Window Block Krylov + Two-Sided Sylvester Inertia + Block Mass-Norm Radius):** Used for all W1 ($Q_1$), all W2 near-$\Gamma$ & bounding-band maxima (subject to Sec. 6 RAM gate on `strut_bcc` $n=30$), and all W3/W4 pencils with $N \le 120{,}000$.
     - Extend the solved window automatically (`auto_close_top_cluster=True`) so the top requested band never splits a degenerate cluster.
     - Partition computed eigenvalues into clusters $C = [i_0, i_1]$ of multiplicity $m = i_1 - i_0 + 1$; execute two-sided Sylvester inertia counts at $\sigma_- < \tilde{\lambda}_{i_0}$ and $\sigma_+ > \tilde{\lambda}_{i_1}$ verifying exact global indices (`n_neg(sigma_-) == i_0`, `n_neg(sigma_+) == i_1 + 1`, `odd == 0`, `n_perturbed == 0`).
     - Factor $M$ by SPD Cholesky (`PardisoHermitian2NSPD` or real $N \times N$ `mtype=2, max_ir=2`), solve $M Z_C = R_C$ and error-bound backsolve $M W_C = M Z_C - R_C$, and compute the certified cluster inclusion radius:
       $$\Delta_{\lambda}^{\mathrm{cert}}(C) = \frac{\rho_{\mathrm{block}}(C) + \delta_M(C)}{\sqrt{\max(1 - \|U_C^H M U_C - I\|_2,\, 0.5)}}(1 + 10^{-6}),$$
       where $\rho_{\mathrm{block}}(C) = \sqrt{\lambda_{\max}(R_C^H Z_C)}$ (reducing for a singlet $m=1$ to the exact mass-norm inclusion radius $\sqrt{r^H M^{-1} r / (u^H M u)}$) and $\delta_M(C) = \sqrt{\lambda_{\max}(E_C^H W_C)}$.
     - Require strict containment inside the inertia-verified spectral gap: $\sigma_- < \tilde{\lambda}_{i_0} - \Delta_{\lambda}^{\mathrm{cert}}(C)$ and $\tilde{\lambda}_{i_1} + \Delta_{\lambda}^{\mathrm{cert}}(C) < \sigma_+$. Every ordered eigenvalue $j \in C$ is then rigorously certified to lie in $[\lambda_j^-, \lambda_j^+] = [\tilde{\lambda}_j - \Delta_{\lambda}^{\mathrm{cert}}(C),\, \tilde{\lambda}_j + \Delta_{\lambda}^{\mathrm{cert}}(C)]$.
   - **Method B (Targeted Shift-Invert + Direct Indexed Sylvester Bracket / Mass-Norm Radius for Large $N > 120{,}000$ Gap-Edge Pencils):** Used on $n=30$ $Q_2$ edge pencils ($N = 154{,}962\text{--}355{,}422$) and `n=40`/`n=60` AMM checker edge pencils when only the gap-bounding bands $(n_b, n_b+1)$ are needed:
     - Shift directly near the archived target band $\sigma_{\mathrm{target}}$ (with tight PARDISO `piv_eps=13`), solve the closed target cluster $C$ containing band $j \in \{n_b, n_b+1\}$ to $\mathrm{rel\_K} \le 10^{-11}$, verify exact global index and multiplicity via two-sided Sylvester inertia counts $N(\sigma_-) = i_0$ and $N(\sigma_+) = i_1 + 1$ (`odd == 0, n_perturbed == 0`), and certify $[\lambda_j^-, \lambda_j^+]$ via either:
       - **(B1)** the exact block mass-norm radius $\Delta_{\lambda}^{\mathrm{cert}}(C)$ using SPD Cholesky of $M$, OR
       - **(B2) Direct Indexed Sylvester Bracket:** two verified inertia counts bracketing band $j$ directly, $N(\sigma_{\mathrm{lo}}) < j$ and $N(\sigma_{\mathrm{hi}}) \ge j$ (`odd == 0, n_perturbed == 0`), refined until $\frac{1}{2}(f^*(\sigma_{\mathrm{hi}}) - f^*(\sigma_{\mathrm{lo}})) \le \min(10^{-8} f^*,\, 10^{-3} M_{\mathrm{eff}})$.
   - **Conversion of Validated Positive Bounds to Frequency:**
     - Only strictly positive lower bounds ($\lambda_j^- > 0$) are converted to positive frequency bounds:
       $$f_j^- = \frac{\sqrt{\lambda_j^-}}{2\pi c_t(\nu)}, \qquad f_j^+ = \frac{\sqrt{\lambda_j^+}}{2\pi c_t(\nu)}, \qquad c_t(\nu) = \sqrt{\frac{1}{2(1+\nu)}}.$$
     - If $\lambda_j^- \le 0$ on a non-$\Gamma$ acoustic mode (e.g. near-$\Gamma$ `strut_bcc` if $\Delta_{\lambda}^{\mathrm{cert}} \ge \tilde{\lambda}_1$), attempt a direct positive Sylvester count $N(\sigma_{\mathrm{pos}}) = 0$ at $\sigma_{\mathrm{pos}} > 0$ to validate positivity; if still non-positive, set `positive_lower_bound_validated = False` and never claim a validated positive lower frequency bound for that mode.

### 4.3 Competing-Extremum Screening and Sylvester Inertia Exclusion on Frozen Archived Domains

For every `(case, model, level, phase)` with frozen archived sampled domain $S$ ($S_{\mathrm{ref}}$, $S_{\mathrm{all}}$, $K_{37}$, or `edge_k_kept`):

1. **Step 1 — Certify the Archived Extremizer(s):** Re-solve the archived lower-edge extremizer $k_{\mathrm{lo},0}^*$ (band $n_b$) and upper-edge extremizer $k_{\mathrm{hi},0}^*$ (band $n_b+1$) to obtain certified indexed intervals $[f_{n_b}^-(k_{\mathrm{lo},0}^*), f_{n_b}^+(k_{\mathrm{lo},0}^*)]$ and $[f_{n_b+1}^-(k_{\mathrm{hi},0}^*), f_{n_b+1}^+(k_{\mathrm{hi},0}^*)]$.
2. **Step 2 — Mandatory Re-Solve of Plausible Competitors:** Re-solve and index-certify EVERY $k \in S$ satisfying either:
   - **Proximity trigger:** $f_{n_b}^-(k_{\mathrm{lo},0}^*) - f_{n_b,\mathrm{hist}}(k) \le \Delta_{\mathrm{screen}}$ (for lower edge) or $f_{n_b+1,\mathrm{hist}}(k) - f_{n_b+1}^+(k_{\mathrm{hi},0}^*) \le \Delta_{\mathrm{screen}}$ (for upper edge), where $\Delta_{\mathrm{screen}} = \max\bigl(10^{-3} f^*,\; 0.05\, M_{\mathrm{eff}},\; 100 \cdot \mathrm{rel\_res}_{\mathrm{hist}}(k)\cdot f_{\mathrm{hist}}(k)\bigr)$; OR
   - **Residual trigger:** $\mathrm{rel\_res}_{\mathrm{hist}}(k) > 10^{-8}$ on band $n_b$ or $n_b+1$ inside $S_{\mathrm{ref}}(c, n)$.
3. **Step 3 — Rigorous Sylvester Inertia Exclusion of All Remaining $k \in S$:** Let $e_{\mathrm{lo}}^- = \max_{k \in S_{\mathrm{solved}}} f_{n_b}^-(k)$ and $e_{\mathrm{hi}}^+ = \min_{k \in S_{\mathrm{solved}}} f_{n_b+1}^+(k)$. For every remaining $k \in S \setminus S_{\mathrm{solved}}$:
   - **Lower-edge exclusion:** Factor $K(k) - \sigma(e_{\mathrm{lo}}^-) M(k)$ with tight PARDISO (`piv_eps=13`). By Sylvester's law of inertia on the verified Hermitian/SPD pencil, `n_neg == n_b` with `odd == 0, n_perturbed == 0` **rigorously proves** $f_{n_b}(k) < e_{\mathrm{lo}}^-$, so $k$ cannot increase the maximum over $S$. If `n_neg < n_b`, $k$ is a live competitor and is immediately promoted to full certified re-solve (Step 2) and $e_{\mathrm{lo}}^-$ is updated.
   - **Upper-edge exclusion:** Factor $K(k) - \sigma(e_{\mathrm{hi}}^+) M(k)$. `n_neg == n_b` with `odd == 0, n_perturbed == 0` **rigorously proves** $f_{n_b+1}(k) > e_{\mathrm{hi}}^+$, so $k$ cannot decrease the minimum over $S$. If `n_neg > n_b`, $k$ is immediately promoted to full certified re-solve and $e_{\mathrm{hi}}^+$ is updated.
   - *(Note: When $e_{\mathrm{lo}}^- < e_{\mathrm{hi}}^+$ and `n_neg` is checked at both shifts, this requires at most 2 factorizations per un-solved $k$, reusing a single symbolic pattern per mesh.)*
   - If ANY $k \in S$ cannot be either inertia-excluded or solved within the Sec. 6 resource bounds (or yields `odd != 0` or `n_perturbed != 0`), mark `competing_k_resolved = False` on that domain and prohibit any `unaffected` sampled-boundary or verdict claim for it!
4. **Step 4 — Checker Claim-Count Re-Verification & `edge_k_kept` Stability:** On the AMM checker side at `n=20, 30`, also re-verify all archived claim-endpoint inertia counts at `(f_lo, f_hi)` across $K_{37}$ with tight PARDISO (`piv_eps=13`, `odd == 0, n_perturbed == 0`) and record whether the `top` (1 or 2 most extreme $k$ at $n=30$ passed to `n=40` and phases `0.25, 0.5`) could change under certified intervals.

### 4.4 Strictly Separated Saved Outputs (Three Distinct Layers)

T20 saves **three strictly separate layers** in structured JSON and CSV files under `work/tasks/T20/`:

1. **Layer 1 — Fixed-$k$ Shifts (`fixed_k_shifts.json` / `.csv`):** For every solved `(stratum, case, model, level, phase, k, band)`:
   - Archived `f_hist`, `lam_hist`, `rel_res_hist`, `iters_hist`, `stop_basis_hist`;
   - Certified `f_cert`, `[f_lo_cert, f_hi_cert]`, `u_idx = 0.5*(f_hi_cert - f_lo_cert)`, `lam_cert`, `[lam_lo_cert, lam_hi_cert]`, `rel_res_K`, `BE`, `comp_BE`, `eta_cancel`, cluster multiplicity, inertia verification flags, and `positive_lower_bound_validated`;
   - Signed shift $\Delta f_{\mathrm{signed}} = f_{\mathrm{cert}} - f_{\mathrm{hist}}$, shift interval $[f_{\mathrm{lo,cert}} - f_{\mathrm{hist}},\, f_{\mathrm{hi,cert}} - f_{\mathrm{hist}}]$, worst-case absolute shift $|\Delta f|_{\max}$, and relative shift $\Delta f / \max(f_{\mathrm{hist}}, 0.01)$.
2. **Layer 2 — Sampled-Boundary Shifts (`sampled_boundary_shifts.json` / `.csv`):** Separately for $S_{\mathrm{ref}}$, $S_{\mathrm{all}}$, $K_{37}$, and `edge_k_kept` at each `(case, model, level, phase, side)`:
   - Certified boundary interval $[e^-(S), e^+(S)]$ (via $\max_k$ for lower edge, $\min_k$ for upper edge), point boundary $e_{\mathrm{cert}}(S)$, boundary uncertainty $u_{\mathrm{idx}}(S) = \frac{1}{2}(e^+(S) - e^-(S))$;
   - Signed boundary shift $\Delta e_{\mathrm{signed}}(S) = e_{\mathrm{cert}}(S) - e_{\mathrm{hist}}(S)$, worst-case absolute boundary shift $|\Delta e|_{\max}(S)$, `extremizer_changed`, `competing_k_overlap`, `competing_k_resolved`, and count of solved vs. inertia-excluded $k$ in $S$.
3. **Layer 3 — Propagated Reference, Checker Guard, and Verdict Effects (`verdict_effects.json` / `.csv`):**
   - **Reference propagation (exact 8-corner envelope over `levels_reference = [n1, n2, n3]`):** Evaluate `compare.py`'s `extrapolate(h, [E1, E2, E3])` at certified point boundaries AND all $2^3 = 8$ endpoint combinations $(E_1^\pm, E_2^\pm, E_3^\pm)$ (plus `coarse_reference` on `lv` and `upper_bounds_over_sampled_k` on $S_{\mathrm{all}}$). Record `[ext_min, ext_max]`, `[u_min, u_max]`, point shifts $\Delta \mathrm{ext}$, $\Delta u$, propagated half-widths, and **`ref_branch_invariant`** (`True` iff all 8 corners use the identical `order-fit` vs. `non-monotone` branch and `p`-clipping regime).
   - **Checker guard propagation (exact 32-corner envelope over 5 independent edge inputs `(e_n1, e_n2, e_n3, e_ph25, e_ph50)`):** Evaluate **separately** under:
     - **(G-Hist)** the archived historical V1c guard rule (reproducing submitted `results/verification/dolfinx/summary.csv` bit-for-bit on archived inputs), AND
     - **(G-Rel)** the released v0.2.0 guard rule (`amm.bloch.gap_convergence` with `drift_toward_claim` veto + `feature_check`).
     Record `[s_min, s_max]`, signed/absolute shifts $\Delta s$, propagated half-widths, and **`guard_branch_invariant`** (`True` iff all 32 corners take the identical `_edge_guard` branch — `order-fit`, `noise`, `drift_toward_claim`, or `fail` — and same `P_MAX` cap regime).
   - **Joint verdict propagation (exact $8 \times 32 = 256$ joint corners per side):** Propagate through `classify_lo` / `classify_hi` (`sound` / `marginal` / `unsound` / `no_safe_edge`), `rigorous_lo_sound_at_sampled_k`, `rigorous_hi_unsound`, `claim_inside_reference`, `claim_inside_finest_gap`, and checker public verdict (`certified` / `undetermined` / `refuted`), plus margin shifts $\Delta M_{\mathrm{grade}}$ and $\Delta M_{\mathrm{claim}}$.

---

## 5. Frozen Baseline Margin Denominators and 10% Thresholds

Per the task acceptance rule, for each graded edge the governing denominator is the **smaller of the applicable positive grading margin $M_{\mathrm{grade}}$ and the reference uncertainty $u_{\mathrm{ref}}$**:
$$M_{\mathrm{eff}}^{\mathrm{grade}} = \min(M_{\mathrm{grade}},\; u_{\mathrm{ref}}), \qquad \tau_{\mathrm{grade}} = 0.10\, M_{\mathrm{eff}}^{\mathrm{grade}},$$
where $M_{\mathrm{grade}}$ is the positive distance of the guarded endpoint $s$ to its nearest active grading boundary ($\mathrm{ext} \pm 2u$): $s_{\mathrm{lo}} - (\mathrm{ext}_{\mathrm{lo}} + 2u_{\mathrm{lo}})$ for `sound` lower edges, $(\mathrm{ext}_{\mathrm{hi}} - 2u_{\mathrm{hi}}) - s_{\mathrm{hi}}$ for `sound` upper edges, $\min\bigl((\mathrm{ext}_{\mathrm{lo}} + 2u_{\mathrm{lo}}) - s_{\mathrm{lo}},\, s_{\mathrm{lo}} - (\mathrm{ext}_{\mathrm{lo}} - 2u_{\mathrm{lo}})\bigr)$ for `marginal` lower edges, and $s_{\mathrm{hi}} - (\mathrm{ext}_{\mathrm{hi}} + 2u_{\mathrm{hi}})$ for `unsound` upper edges. For claim decisions, the governing denominator is $M_{\mathrm{eff}}^{\mathrm{claim}} = \min(M_{\mathrm{claim}},\, u_{\mathrm{ref}})$ with $\tau_{\mathrm{claim}} = 0.10\, M_{\mathrm{eff}}^{\mathrm{claim}}$. (Both archived and newly certified denominators are checked; if the newly certified denominator is smaller, the stricter of the two governs.)

Frozen archived baseline table (computed directly from the immutable historical records in Section 2.1):

| Case | Edge | Archived Verdict | $M_{\mathrm{grade}}$ | $u_{\mathrm{ref}}$ | $M_{\mathrm{eff}}^{\mathrm{grade}}$ | $10\%$ Threshold ($\tau_{\mathrm{grade}}$) | Checker $M_{\mathrm{claim}}$ |
|---|---|---|---:|---:|---:|---:|---:|
| `cb_c0.6_w0.2_nu0.342` | Lower (b6) | `sound` | 0.009866 | 0.001699 | 0.001699 | `1.699e-04` | 0.110446 |
| `cb_c0.6_w0.2_nu0.342` | Upper (b7) | `sound` | 0.012754 | 0.003384 | 0.003384 | `3.384e-04` | 0.019701 |
| `cb_c0.8_w0.3_nu0.3` | Lower (b6) | `sound` | 0.019203 | 0.001784 | 0.001784 | `1.784e-04` | 0.064855 |
| `cb_c0.8_w0.3_nu0.3` | Upper (b7) | `sound` | 0.001958 | 0.000645 | 0.000645 | `6.446e-05` | 0.015053 |
| `cb_c0.5_w0.2_nu0.3` | Lower (b6) | `sound` | 0.020552 | 0.000346 | 0.000346 | `3.461e-05` | 0.032982 |
| `cb_c0.5_w0.2_nu0.3` | Upper (b7) | `sound` | 0.005891 | 0.003188 | 0.003188 | `3.188e-04` | 0.034655 |
| `cb_c0.6_w0.3_nu0.3` | Lower (b6) | `sound` | 0.023628 | 0.002262 | 0.002262 | `2.262e-04` | 0.014986 |
| `cb_c0.6_w0.3_nu0.3` | Upper (b7) | `sound` | 0.002642 | 0.001450 | 0.001450 | `1.450e-04` | 0.030251 |
| `cb_c0.7_w0.3_nu0.3` | Lower (b6) | `sound` | 0.037867 | 0.003119 | 0.003119 | `3.119e-04` | 0.020757 |
| `cb_c0.7_w0.3_nu0.3` | Upper (b7) | `sound` | 0.010880 | 0.001273 | 0.001273 | `1.273e-04` | 0.043941 |
| `tpms_schwarzp_d0.25_nu0.3` | Lower (b6) | `sound` | 0.013378 | 0.000941 | 0.000941 | `9.413e-05` | 0.002270 |
| `tpms_schwarzp_d0.25_nu0.3` | Upper (b7) | `sound` | 0.001938 | 0.000857 | 0.000857 | `8.573e-05` | 0.040230 |
| `strut_bcc_R0.27_r0.06_nu0.342` | Lower (b12) | `sound` | 0.013725 | 0.002125 | 0.002125 | `2.125e-04` | 0.121016 |
| `strut_bcc_R0.27_r0.06_nu0.342` | Upper (b13) | `sound` | 0.149089 | 0.010312 | 0.010312 | `1.031e-03` | 0.042906 |
| `thin_sl_c0.402_w0.061_nu0.3` | Lower (b6) | `marginal` | 0.003722 | 0.007621 | 0.003722 | `3.722e-04` | 0.110859 |
| `thin_sl_c0.402_w0.061_nu0.3` | Upper (b7) | `sound` | 0.019200 | 0.000159 | 0.000159 | `1.590e-05` | 0.320862 |
| `ho_cb_c0.6191_w0.0657_nu0.3` (A) | Lower (b6) | `no safe edge` | n/a | 0.000415 | 0.000415 ($u_{\mathrm{ref}}$) | `4.147e-05` | n/a |
| `ho_cb_c0.6191_w0.0657_nu0.3` (A) | Upper (b7) | `unsound` | 0.016102 | 0.015448 | 0.015448 | `1.545e-03` | 0.004542 |
| `ho_cb_c0.639_w0.0667_nu0.3` (A) | Lower (b6) | `sound` | 0.009975 | 0.000480 | 0.000480 | `4.799e-05` | 0.173407 |
| `ho_cb_c0.639_w0.0667_nu0.3` (A) | Upper (b7) | `no safe edge` | n/a | 0.017836 | 0.017836 ($u_{\mathrm{ref}}$) | `1.784e-03` | n/a |
| `ho_cb_c0.4759_w0.0613_nu0.3` (A) | Lower (b6) | `no safe edge` | n/a | 0.000408 | 0.000408 ($u_{\mathrm{ref}}$) | `4.083e-05` | n/a |
| `ho_cb_c0.4759_w0.0613_nu0.3` (A) | Upper (b7) | `no safe edge` | n/a | 0.007500 | 0.007500 ($u_{\mathrm{ref}}$) | `7.500e-04` | n/a |
| `eng_316L_cb_c0.787_w0.06` (V19) | Lower (b6) | `sound` | 0.004704 | 0.000871 | 0.000871 | `8.705e-05` | 0.021431 |
| `eng_316L_cb_c0.787_w0.06` (V19) | Upper (b7) | `sound` | 0.002449 | 0.000067 | 0.000067 | `6.673e-06` | 0.437512 |

*(Note: Under released v0.2.0 guard rule G-Rel, `cb_c0.8_w0.3`, `cb_c0.5_w0.2`, and `cb_c0.6_w0.3` have `safe_hi = None` (`no_safe_edge`), so their G-Rel upper-edge denominator uses $u_{\mathrm{ref}}$ and checks guard-branch invariance (`drift_toward_claim` preserved across all 32 corners), while their G-Hist grading margins remain as tabulated above.)*

---

## 6. Exact Procedure, Incremental Checkpointing, Feasibility Forecast, and Stopping Rule

### 6.1 Execution Order and Incremental Per-Pencil Checkpointing

Every completed pencil solve or Sylvester exclusion batch is written atomically to `work/tasks/T20/checkpoints/<stratum>/<pencil_key>.json` before advancing, so execution is 100% resumable and no partial progress can be lost. Execution proceeds in strict priority order:

1. **Stage 0 — Same-Pencil Assembler & Real-vs-2N Verification:** Verify bit-for-bit occupancy export for `tpms_schwarzp` and `thin_sl` (matching `fcm_info`), exact-box `cube_bars_axes` match, `ndof` equality, and real $N \times N$ vs. complex $2N$ equivalence ($\le 10^{-13}$ in $\lambda$) on one medium-$N$ pencil per family.
2. **Stage 1 — Stratum W1 (Two Worst $Q_1$ Identity Rows + Secondary `cb_c0.6_w0.3`):** Full T15 Method A on all unique $k$ ($N = 9{,}678\text{--}16{,}062$).
3. **Stage 2 — Stratum W2 (BCC and Schwarz P $Q_2$ Residual Maxima):** Full T15 Method A on `strut_bcc` ($n=16, 20$) and `tpms_schwarzp` ($n=16, 20$), followed by `strut_bcc` $n=30$ (`N = 186,534`, complex $2N = 373{,}068$) under the Stage-level RAM/time gate (with Method B targeted shift-invert + direct indexed bracket on bands 1 and 12–13 if full 17-band Method A exceeds the per-pencil time cap).
4. **Stage 3 — Stratum W3 (Old Thin-Bar Points):**
   - `ho_cb_c0.6191_w0.0657_nu0.3` (primary) first: $Q_2$ $n=15, 20, 30$ (with real $N \times N$ at $n=30$ $R, X$) + competing-$k$ re-solves/inertia exclusions + AMM checker $n=20, 30, 40$ and phases `0.0, 0.25, 0.5`.
   - `ho_cb_c0.639_w0.0667_nu0.3` and `ho_cb_c0.4759_w0.0613_nu0.3` next ($Q_2$ $n=15, 20, 30$ + AMM checker).
   - `eng_316L_cb_c0.787_w0.06` last in W3 ($Q_2$ $n=15, 20$ + AMM checker $n=30, 40, 60$ and phases `0, 0.25, 0.5`; $Q_2$ $n=30$ at $N=355{,}422$ real $R$ attempted strictly under the RAM gate).
5. **Stage 4 — Stratum W4 (All 8 V1c Comparison Cells — Reference Levels + Checker Levels & Phases):**
   - All 8 cells' AMM checker pencils ($n=20, 30, 40$ and $n=30$ phases `0, 0.25, 0.5`, plus $K_{37}$ inertia screening and claim-count verification).
   - All 8 cells' $Q_2$ reference levels (`levels_reference` + `n=10` for `coarse_reference`): $n \le 20$ via Method A + Sylvester exclusion across $S_{\mathrm{ref}}$ and $S_{\mathrm{all}}$; $n = 30$ real-$k$ pencils ($N = 154{,}962\text{--}293{,}754$) via real-symmetric $N \times N$ Method A/B; complex-$k$ $n = 30$ (`strut_bcc`) under the RAM/time gate.
6. **Stage 5 — Propagation & Compilation:** Run a pure deterministic post-processing script reading only verified checkpoints to generate `fixed_k_shifts.{json,csv}`, `sampled_boundary_shifts.{json,csv}`, `verdict_effects.{json,csv}`, `t20_summary.json`, and `FOR_WRITER.md`.

### 6.2 Pre-Outcome Resource Feasibility Forecast & Stopping Rule

Anchored directly on T14 (`N = 223,446`, complex $2N = 446{,}892$: 11.5 GiB PARDISO peak, 22.9 GiB RSS, 25.7 s/factorization) and T15 (`N = 37,302`, complex $2N = 74{,}604$: 1.3 GiB PARDISO peak, 3.4 GiB RSS):

| Stage | Pencil Sizes ($N$) | Expected Dominant Cost | Forecasted Wall Time |
|---|---|---|---|
| Stage 0 + Stage 1 (W1 $Q_1$) | 9,678–16,062 | 16 sealed $Q_1$ pencils | ~0.2 h |
| Stage 2 (W2 BCC & Schwarz P $Q_2$ max) | 37,302–186,534 | `strut_bcc` $n=30$ complex near-$\Gamma$ (1–3 $k$) + 6 medium-$N$ | ~1.0–1.5 h |
| Stage 3 (W3 Old thin-bar + 316L) | 11,340–355,422 ($Q_2$); `n=20..60` AMM | $n=30$ real $Q_2$ (4 cells) + competing-$k$ + AMM levels/phases | ~2.0–3.0 h |
| Stage 4 (W4 All 8 V1c ref + checker) | 8,166–293,754 ($Q_2$); `n=20..40` AMM | 8 cells $\times$ (3–4 $Q_2$ levels + $S_{\mathrm{ref}}/S_{\mathrm{all}}$ exclusions + AMM) | ~4.5–6.5 h |
| Stage 5 (Propagation & Audit) | Pure post-processing | 256-corner propagation + report generation | < 0.1 h |
| **Total Forecast** | — | — | **~7.8–11.3 h** (within 14 h est. & 16 h single-call wall) |

**Hard Stopping Rules (Per-Pencil & Overall):**
- **Host RAM ceiling:** Monitor available host RAM before every large-$N$ ($N > 120{,}000$) symbolic factorization. Abort and skip that individual pencil cleanly (freeing PARDISO memory immediately) if projected or measured process RSS exceeds **48 GiB** (or leaves $< 16\text{ GiB}$ free system RAM).
- **Per-pencil runtime cap:** Cap any single pencil solve at **45 minutes** (`2,700 s`) and overall run wall time at **14.5 hours** (`52,200 s`) to leave a clean buffer for Stage 5 compilation within the 16-hour call limit.
- **On any skipped / infeasible / unverified pencil:** Never extrapolate across missing solves, never weaken tolerances post hoc, and never assert `unaffected` for any comparison depending on that pencil. Mark that pencil **`unresolved_infeasible`**, preserve all completed checkpoints, and limit the affected comparison strictly to **quantified fixed-$k$ effects** (for solved pencils) or an **`unresolved` verdict**.

---

## 7. Decision Rules: Support, Contradiction, and Inconclusive / Scoped Limitation

Every sampled decision (each cell's lower-edge grading verdict, upper-edge grading verdict, conforming upper-bound verdict, and claim decision — evaluated separately under archived G-Hist and released G-Rel guard rules) is classified strictly into one of four outcomes:

1. **`unaffected` (Supports robustness of the sampled decision to historical solver residuals)** — awarded **if and only if ALL FIVE** conditions hold simultaneously:
   - **(C1) Full Numerical & Indexing Qualification:** Every driving pencil passes same-pencil identity, Hermitian $K,M$, SPD $M$, exact Sylvester indexing/cluster multiplicity (`odd == 0, n_perturbed == 0`, strict gap containment), target independent tolerance ($\mathrm{rel\_K} \le 10^{-11}$ where $\eta_{\mathrm{cancel}} < 10^{-11}$; otherwise $\mathrm{BE} \le 10^{-14}$ and $\mathrm{comp\_BE} \le 5\times 10^{-15}$), and validated positive lower eigenvalue bounds on every gap-bounding mode;
   - **(C2) Complete Competing-$k$ Resolution:** Every wave vector in the frozen archived sampled domain $S$ is either certified by full solve or rigorously excluded by Sylvester inertia (`competing_k_resolved = True`);
   - **(C3) Branch Invariance:** Both reference extrapolation (`ref_branch_invariant = True` across all 8 corners) and checker guard (`guard_branch_invariant = True` across all 32 corners) remain strictly on the identical branch with no `edge_k_kept` flip;
   - **(C4) Unchanged Verdict:** The grading verdict and claim decision are identical to the archived verdict at the certified point values AND across all $256$ joint certified corners; AND
   - **(C5) Strict 10% Margin & Uncertainty Bound:** For the governing positive denominator $M_{\mathrm{eff}} = \min(M_{\mathrm{grade}}, u_{\mathrm{ref}})$ (and $M_{\mathrm{eff}}^{\mathrm{claim}} = \min(M_{\mathrm{claim}}, u_{\mathrm{ref}})$ for claim decisions), EVERY one of:
     - signed shift magnitude $|\Delta_{\mathrm{signed}}|$,
     - worst-case absolute shift $|\Delta|_{\max}$ (for reference edge, reference uncertainty, checker guarded endpoint, and net margin),
     - propagated indexed uncertainty half-width $u_{\mathrm{idx,prop}}$, and
     - combined uncertainty-inclusive shift $|\Delta_{\mathrm{signed}}| + u_{\mathrm{idx,prop}}$
     satisfies $\le 0.10\, M_{\mathrm{eff}}$.

2. **`affected_verdict_changed` (Contradicts robustness — verdict flips):** Conditions (C1)–(C3) pass (or a single certified point shift already proves a threshold crossing strictly outside uncertainty), and the propagated verdict or active guard branch changes from the archived historical verdict.

3. **`affected_margin_exceeded` (Contradicts $< 10\%$ stability — material solver shift without verdict flip):** Conditions (C1)–(C4) pass (verdict is unchanged), **but** a certified shift $|\Delta_{\mathrm{signed}}|$ exceeds $0.10\, M_{\mathrm{eff}}$. The historical verdict survives, but solver-residual impact cannot be called negligible relative to the margin/reference uncertainty.

4. **`unresolved` / `fixed_k_only` (Inconclusive or Scoped Limitation):** Any failure of (C1), (C2), or (C3), OR a missing/non-positive margin denominator where applicable, OR a case where point shifts are $\le 0.10\, M_{\mathrm{eff}}$ while propagated indexed uncertainty $u_{\mathrm{idx,prop}}$ straddles $0.10\, M_{\mathrm{eff}}$ or a verdict boundary. In every such case, the `unaffected` label is strictly withheld, and the report restricts claims to **quantified fixed-$k$ shifts** (for solved pencils) and/or an explicit **`unresolved` verdict** stating the exact unresolved component (`unresolved_indexing`, `unresolved_competing_k`, `unresolved_guard_branch`, `unresolved_infeasible`, or `uncertainty_straddles_threshold`).

### House Rules for Downstream Reporting (`FOR_WRITER.md`)
When T20 executes after plan freeze, its writing handoff (`work/tasks/T20/FOR_WRITER.md`) will enforce all revision house rules: keep file names, paths, tool internals, and run labels out of `main.tex` (separate `supplement.tex` at most); omit all lab-report metadata (hashes, clock times, dates, seeds, attempt/iteration counts, budgets, reruns) everywhere including the supplement and tables; state in plain words what was frozen before collecting outcomes; and preserve historical Table 2 numbers and the literal **weak** $Q_1$ grade intact.
