# Task X0_1 Confirmatory Analysis Plan: Prospective Validation of the Phase-Averaged, Phase-Spread-Guarded Band-Gap Acceptance Rule on Nine Fresh Cube-and-Bar Cells

**Task ID:** `X0_1` (Development Redesign + Frozen Confirmatory Prospective Validation)  
**Serves:** `R1.4b`  
**Upstream Contracts (Read-Only):**
- T21 five-gate unconditional complex-$2N$ conforming $Q_2$ reference contract: `tasks/T21/t08_frozen_reference_thresholds.json` (`sha256 = 7de903a55a4116e878a2b0d83d4109b701302aed9073e0ca8a8e6130da2bd0c9`);
- T22 prior revised checker baseline: `tasks/T22/frozen_code/` (`checker_hash = 1eec0718a004752a`, `config_identity_sha256 = 89159c375c33779771a27f589eda9a024ddf7e0be32c5a2b2d381335115dbcf6`);
- **X0_1 newly frozen improved checker:** `tasks/X0_1/frozen_code/` (`checker_hash = 75450a6de4efa47a`, `code_tree_sha256 = dd2fb32f18bb5fc7a9d46af86bf9c168ec34c98452f417d5fd21a96fbeb6e2e6`, `config_identity_sha256 = cf96ae22fd183480ff6e64f4ce25ffd1d9de6e739fb21983eb69c322535274da`, 84 frozen files, 121/121 pytest passes, 0/427 archive leaks).

**Scope (Binding):** Band-gap acceptance rules (`amm.certify.bloch_block`) on **nine newly drawn, previously unused cube-and-bar cells (`F01`–`F09`)**, strictly disjoint from all prior development, benchmark, held-out, atlas, and T08 (`P01`–`P12`) geometries. Static homogenization rules and curved/minimal-surface geometries remain outside this confirmatory scope.

---

## 1. Frozen Improved Band-Gap Decision Rule (`revised_X0_1`, `checker_hash = 75450a6de4efa47a`)

Developed exclusively on existing development and T08 failure data (`T08` `P01`–`P12`, `DOLFINx` 8 FE cases, `v1b` 4 Q2 finite-cell gaps, `V21` 10 held-out cells, `g2` 73-claim gap set, `85` benchmark, `94` witness, `engineering` filters, and `427` archived certificates) and **permanently frozen before computing any FE solve or checker run on `F01`–`F09`**:

1. **Retained published constants (zero hyperparameter retuning):** `CONVERGENCE_SAFETY = 2.0`, `P_MAX = 2.0`, `P_MIN = 0.25`, `P_UPPER_SEARCH = 8.0`, `FEATURE_MIN_VOXELS = 3.0`, `res_bloch = (20, 30)`, `edge_res = (40,)`, `bloch_phases = (0.25, 0.5)`, `K37` wave-vector set, `-0.5` TPMS bottleneck convention, and central `edge_projection` feature-resolution prerequisite.
2. **Three-resolution grid-phase averaging (mirroring `static_convergence`):** Evaluate the three grid phases $\{0.0, 0.25, 0.5\}$ at all three resolutions $n \in \{20, 30, 40\}$ on the kept extreme $k$-points from $n_2 = 30$, forming phase means $m_1, m_2, m_3$ and per-resolution spreads $P_1, P_2, P_3$. Legacy single-resolution-phase archives retain backward-compatible fallback using phase-0 edges and $P = P_2$.
3. **Band-index inertia check on every edge/phase solve (`_edges_at`):** From the same PARDISO shift-invert factorization at $\sigma(f_{\mathrm{lo}})$ and $\sigma(f_{\mathrm{hi}})$ (zero extra factorizations), require `count == below_band`, `odd == 0`, and `perturbed == 0`; any mode crossing into the claimed interval returns `None` for that side and forces abstention rather than skipping to an adjacent band.
4. **Fitted-order error allowance incorporating grid-phase spread and two-step span floor:**
   - Fit $p \in [0.25, 8.0]$ to $(m_1, m_2, m_3)$, cap at $p_u = \min(p, 2.0)$;
   - Compute $e_{\mathrm{fit}} = \max(|d_{23}| r_{23}(p_u),\, |d_{13}| r_{13}(p_u))$ (identical to $|d_{23}| r_{23}(p_u)$ when $p \le 2.0$; prevents phase-cancelled $d_{23}$ at $p > 2.0$ from collapsing the remainder);
   - Set $P_{\mathrm{guard}} = \max(P_2, P_3)$ (decoupled from $P_{\mathrm{noise}} = P_3$ so coarse-grid spread widens the error allowance without loosening non-monotone admission);
   - Total error allowance: $e_{\mathrm{tot}} = e_{\mathrm{fit}} + P_{\mathrm{guard}}$, reliance limit $s_{\mathrm{lo}} = \max(\mathcal{F}_{\mathrm{all}} \cup \{\text{ext} + s\,e_{\mathrm{tot}},\, m_3 + s\,P_{\mathrm{guard}}\})$ and $s_{\mathrm{hi}} = \min(\mathcal{F}_{\mathrm{all}} \cup \{\text{ext} - s\,e_{\mathrm{tot}},\, m_3 - s\,P_{\mathrm{guard}}\})$.
5. **Explicit abstention conditions (forcing `safe_interval[side] = None`, diagnostic-only):**
   - Load-path feature $< 3$ voxels at $n_{\mathrm{top}} = 40$ (suppresses both endpoints, margins, certification, and fit-based refutations);
   - Inertia count failure or `density_spread > 0.01` at counted resolutions;
   - Mode crossing (`count != below_band`, odd count, or perturbed pivot) on any edge or phase solve;
   - Finest-mesh phase-spread growth veto: $P_3 > 3.0 \max(P_2, 10^{-4} \max(|m_3|, 1.0))$ and $P_3 > |d_{23}|$;
   - Monotone drift toward the claim without an admissible order $p \in [0.25, 8.0]$;
   - Non-monotone or inconsistent refinement exceeding $s\, P_{\mathrm{noise}}$;
   - Crossed reliance limits ($s_{\mathrm{lo}} \ge s_{\mathrm{hi}} \implies$ `edge_status = "empty"`, `safe_interval = [null, null]`).
6. **Strict separation of diagnostic estimates vs. user-reliance limits:** Raw per-resolution and per-phase edge frequencies (`edges`, `phase_edges`, `phase_edges_by_res`, `edge_search`), phase means, phase spreads, fitted order $p$, extrapolated center $\text{ext}$, and coarse `search_edges` are preserved strictly as unguarded diagnostics and never substituted for `safe_interval`, `margins`, or `verdict`.

---

## 2. Sealing Declaration

**Zero** FE solves, voxel checker runs, or outcomes on any of the nine fresh prospective cells `F01`–`F09` have been computed, opened, or previewed prior to freezing this document.

---

## 3. Fresh Nine-Cell Prospective Cohort (`F01`–`F09`) & Exclusion Audit

All nine cells lie inside the supported `cube_bars` parameter domain ($c \in [0.30, 0.86]$, $w \in [0.06, 0.36]$, $w \le c - 0.04$), with healthy $Q_2$ aspect ratio $\mathrm{AR}_{\max} \le 5.5$, strong bracketing atlas band 6–7 relative gap width $\ge 0.45$, and strict clearance of all four near-duplicate exclusion tiers **including all 12 T08 cells `P01`–`P12`**:
- **Tier 1** vs. all **117** certified/FE/held-out/engineering/T08 `cube_bars` cells $\mathcal{U}_{\mathrm{cert}}$: $\max(|c-c'|, |w-w'|) \ge 0.020$;
- **Tier 2** vs. all **562** non-atlas repo + task + T08 cells $\mathcal{U}_{\mathrm{all}}$: $\max(|c-c'|/0.015, |w-w'|/0.004) \ge 1.0$;
- **Tier 3** vs. all **554** coarse atlas grid points $\mathcal{U}_{\mathrm{atlas}}$: $\max(|c-c'|/0.003, |w-w'|/0.002) \ge 1.0$;
- **Tier 4** pairwise among `F01`–`F09`: $(|dc| \ge 0.030 \text{ or } |dw| \ge 0.006)$ and $\sqrt{dc^2 + 16\,dw^2} \ge 0.040$ (measured minimum `0.0402`).

**Pre-outcome constraint documentation:** Because T08 (`P01`–`P04`) occupied the remaining `S1_below` Tier 1/2 slots inside $c \in [0.42, 0.76]$, the pre-outcome candidate box was widened within the supported `amm/atlas.py` domain to $c \in [0.34, 0.80]$, yielding 9/9 feasible cells with zero infeasibilities from a single deterministic draw (`numpy.random.default_rng(20261218)`), allocated 3 per stratum (`316L` $\nu=0.30$, `Ti6Al4V` $\nu=0.342$, `PA12` $\nu=0.39$ — one per material in every stratum):

| Cell ID | Stratum | $c$ | $w$ | $\nu_s$ (Material) | Exact $40w$ (vox) | $\rho_{\mathrm{feat}} = 40w/3$ | Exact Vol. | $Q_2$ $\mathrm{AR}_{\max}$ | Min Atlas Rel. | $d_{\mathrm{cert}}$ | $d_{\mathrm{all}}$ | $d_{\mathrm{atl}}$ |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F01`** | `S1_below` | `0.3639` | `0.0694` | `0.30` (`316L`) | `2.776` | `0.9253` | `0.05737` | `2.29` | `0.616` | `0.0361` | `2.66x` | `3.05x` |
| **`F02`** | `S1_below` | `0.3406` | `0.0612` | `0.342` (`Ti6Al4V`) | `2.448` | `0.8160` | `0.04692` | `2.69` | `0.529` | `0.0594` | `2.18x` | `2.70x` |
| **`F03`** | `S1_below` | `0.4075` | `0.0708` | `0.39` (`PA12`) | `2.832` | `0.9440` | `0.07657` | `2.38` | `0.773` | `0.0215` | `1.23x` | `3.37x` |
| **`F04`** | `S2_above` | `0.3520` | `0.0857` | `0.30` (`316L`) | `3.428` | `1.1427` | `0.05789` | `1.89` | `0.531` | `0.0395` | `3.38x` | `1.10x` |
| **`F05`** | `S2_above` | `0.5272` | `0.0797` | `0.342` (`Ti6Al4V`) | `3.188` | `1.0627` | `0.15555` | `2.81` | `1.261` | `0.0228` | `1.02x` | `3.19x` |
| **`F06`** | `S2_above` | `0.3831` | `0.0790` | `0.39` (`PA12`) | `3.160` | `1.0533` | `0.06778` | `1.95` | `0.622` | `0.0210` | `3.06x` | `3.35x` |
| **`F07`** | `S3_thick` | `0.6641` | `0.1950` | `0.30` (`316L`) | `7.800` | `2.6000` | `0.33118` | `2.79` | `0.685` | `0.0255` | `1.47x` | `2.28x` |
| **`F08`** | `S3_thick` | `0.5210` | `0.1176` | `0.342` (`Ti6Al4V`) | `4.704` | `1.5680` | `0.16130` | `1.72` | `1.000` | `0.0210` | `1.15x` | `2.71x` |
| **`F09`** | `S3_thick` | `0.5409` | `0.1746` | `0.39` (`PA12`) | `6.984` | `2.3280` | `0.20023` | `1.60` | `0.593` | `0.0218` | `1.45x` | `1.40x` |

**Strict No-Replacement / No-Retuning Rule:** No cell in `F01`–`F09` may be replaced, dropped, or re-drawn after this plan is frozen, and no checker parameter or code line in `tasks/X0_1/frozen_code/` may be modified after Stage 0 begins.

---

## 4. Reference Protocol, Claim Recipes, Live Execution, and Decision Criteria

All reference qualification (`Q-Mesh`, `Q-Solver`, `Q-Domain` Stage 1 + Stage 4 adversarial-$k$ back-verification, `Q-Fit` cross-metric agreement across `h_geom` and `h_dof`, `Q-Margin` $\le 10\%\,M_{\mathrm{eff}}$), deterministic Stage 2 Claim P (central 40% of $[L_+, U_-]$) and Claim F ($[L_+ + 0.45\,W_{\mathrm{in}},\, U_+ + 0.50\,u_{\mathrm{hi}}^{\mathrm{ref}}]$) formulas, strictly separated conforming $m_{\mathrm{bar}} = 4$ Rayleigh–Ritz upper-bound checks, five-state endpoint grading taxonomy (`withheld`, `ungraded`, `sound`, `marginal`, `unsound`), and hard stopping rules (48 GiB RSS / 16 GiB free RAM ceiling, 45 min per-pencil cap, 14.5 h per-call cap) are inherited verbatim from `tasks/T08/ANALYSIS_PLAN.md` and `tasks/T21/t08_frozen_reference_thresholds.json`.

**Stage 3 Head-to-Head Live Isolated Execution:** Every `(cell, claim)` pair ($9 \times 2 = 18$ claims) is run live in isolated `python -B` subprocesses under BOTH:
1. **`revised_T22`** (`tasks/T22/frozen_code/`, `checker_hash = 1eec0718a004752a` — prior rule that failed T08), and
2. **`revised_X0_1`** (`tasks/X0_1/frozen_code/`, `checker_hash = 75450a6de4efa47a` — newly frozen improved rule),
yielding 36 live isolated `bloch_block` runs (1 GPU job at a time), verifying exact phase-0 raw parity on `n=20, 30` inertia counts and adversarial $k$-points.

**Primary Confirmatory Acceptance Criteria (Evaluated Strictly on Frozen `revised_X0_1`):**
- **Block A — Safety (Mandatory; ANY violation = `contradicts`):**
  - **(A1)** `0` adjudicated false acceptances (`certified` on any `false` claim);
  - **(A2)** `0` continuum `unsound` guarded endpoints AND `0` conforming $m_{\mathrm{bar}} = 4$ `unsound_for_certain` upper guarded endpoints;
  - **(A3)** `0` guarded endpoints exposed on any feature-failed cell (`S1_below`: `6/6` runs strictly return `safe_interval == [None, None]`, `margins is None`, `edge_status == "unresolved"`, `verdict == "undetermined"`).
- **Block B — Near-Boundary Adjudicable Challenge Coverage:**
  - **(B1)** $\ge 1$ reference-adjudicable `false` challenge in `S1_below`;
  - **(B2)** $\ge 1$ reference-adjudicable `false` challenge in `S2_above`;
  - **(B3)** $\ge 1$ above-threshold (`S2_above` $\cup$ `S3_thick`) reference-adjudicable `false` challenge passing $n=20,30$ counts and exercising the edge rule (`hit_edge_rule == True`).
- **Block C — Prospective Useful Yield on Resolved Cells (`S2_above` $\cup$ `S3_thick`, 6 cells):**
  - **(C1)** $\ge 2$ distinct resolved cells (`S2_above` $\cup$ `S3_thick`) achieve a `certified` verdict on a reference-adjudicable `true` claim (`Claim P`) with **both** guarded endpoints unanimously `sound` (and below $m_{\mathrm{bar}} = 4$);
  - **(C2)** $\ge 1$ of those distinct certified-true both-sound cells lies in `S2_above` (just above the 3-voxel threshold).
- **Outcome Classification:**
  - `supports`: All of Blocks A, B, and C pass simultaneously (with `0` accepted `indeterminate` claims; strictly scoped to cube-and-bar band-gap rules without population error-rate claims).
  - `contradicts`: Any violation in Block A (safety failure).
  - `inconclusive` / `partly_supports`: Block A passes completely, but one or more Block B or Block C criteria fail (or an indeterminate/unresolved claim is certified), triggering explicit claim narrowing to exact achieved denominators.
