# T08 Confirmatory Analysis Plan: Prospective Validation of Frozen Band-Gap Acceptance Rules on Twelve Previously Unused Cube-and-Bar Cells

**Task ID:** T08 (Confirmatory Prospective Validation — Frozen Prior to Computing Any Outcome)  
**Serves:** A.2, R1.3, R1.4b, R1.4c  
**Dependencies:** T03 (synchronized $(2,3,4)$ conforming $Q_2$ box reference protocol and revised three-level order fit), T21 (five-gate unconditional complex-$2N$ box-reference qualification protocol and exported thresholds in `tasks/T21/t08_frozen_reference_thresholds.json`), T22 (locked executable checker in `tasks/T22/frozen_code/` and production configuration in `tasks/T22/frozen_production_config.json`)  
**Scope (Binding):** Gap rules only (`amm.certify.bloch_block` at frozen production defaults) on twelve newly drawn, previously unused cube-and-bar (`resonator / cube_bars`) geometries straddling the frozen 3-voxel load-path feature threshold. Static homogenization rule alternatives remain development sensitivity evidence (T06/T22); curved-geometry validation belongs to separate tasks and is excluded here.  
**Working Directory:** `work/tasks/T08/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, `revision/`, and upstream task folders are strictly read-only; no `.tex`, `.bib`, or parent-repo files are edited).  
**Compute Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment; CPU MKL PARDISO with `MKL_CBWR=AUTO,STRICT`, `PYTHONDONTWRITEBYTECODE=1` / `python -B`; single RTX 4090 GPU used sequentially for the checker's coarse $n=10$ adversarial $k$-search only; zero LLM calls).

---

## 1. Research Questions and Scope Boundary

Previous held-out cube-and-bar testing (V21, 10 cells) informed both the feature-resolution endpoint-suppression defect (T05) and the local-connector-refinement / raw-step-fit defects in historical exact-box references (T03, T21). Replaying historical archives or development sets (T05, T06, T22) is regression and development sensitivity evidence, not independent prospective validation. This confirmatory study evaluates the locked revised band-gap acceptance rules against the submitted release on **twelve previously unused cube-and-bar cells** with independently built, five-gate-qualified conforming $Q_2$ references to answer **four confirmatory questions**:

1. **Q1 — Prospective Safety & Feature-Boundary Gating (R1.4b, R1.4c):** On twelve previously unused cube-and-bar geometries allocated across three threshold-relative feature-resolution strata (below threshold, just above threshold, and well above threshold), does the frozen revised checker (`checker_hash = 1eec0718a004752a`) achieve **zero adjudicated false acceptances**, **zero unsound guarded endpoints** (both against empirical continuum extrapolation and against finest-mesh conforming $Q_2$ Rayleigh–Ritz upper bounds), and **zero guarded endpoints exposed on feature-failed results**—and how do those outcomes contrast with the submitted release (`checker_hash = f99ce2b2f65d7630`) run on identical geometry, material, and claim inputs?
2. **Q2 — Adjudicable Near-Boundary Challenge Coverage & Edge-Rule Exercise (R1.4b, R1.4c):** When each cell is evaluated against a reference-anchored false upper-edge challenge crossing the uncertainty-expanded continuum upper edge (and the conforming $m_{\mathrm{bar}} = 4$ upper bound), does the cohort achieve reference-adjudicable false challenges both just below (`S1_below`) and just above (`S2_above`) the frozen 3-voxel boundary—including at least one above-threshold adjudicable false challenge that passes $n = 20, 30$ inertia counts and directly exercises the three-resolution edge-convergence guard rule?
3. **Q3 — Prospective Useful Yield & Endpoint Soundness Across Resolved Strata (R1.3, R1.4c):** When each cell is evaluated against a reference-anchored positive interior gap claim inside the uncertainty-narrowed reference gap, do at least two distinct resolved cells (`S2_above` $\cup$ `S3_thick`)—including at least one cell just above the 3-voxel threshold (`S2_above`)—achieve a true acceptance (`certified`) with **both** lower and upper guarded endpoints graded `sound`?
4. **Q4 — Qualified Independent Reference Coverage & Separated Conforming Bounds (A.2, R1.4c):** Under T21's locked five-gate unconditional complex-$2N$ conforming $Q_2$ reference contract, what fraction of the twelve prospective cells achieve full five-gate reference qualification across both geometric (`h_geom`) and degree-of-freedom (`h_dof`) spacing metrics, how do finest-mesh conforming $Q_2$ upper-bound checks compare with empirical three-level continuum grading, and do any checker adversarial wave vectors (`K_amm_37`) shift any reference boundary upon post-checker back-verification?

**Explicit Scope Boundary (Binding):** This confirmatory study tests **only** the locked band-gap acceptance rules on twelve previously unused cube-and-bar cells. Even under full support, the study supports **no population error-rate claim**, makes **no claim on static homogenization rule changes** (development evidence only), and makes **no claim on curved/minimal-surface/strut geometries**. Any unmet safety, coverage, or utility criterion triggers explicit claim narrowing without replacing cells or retuning parameters.

---

## 2. Data, Splits, Roles, and Sealing Declaration

### 2.1 Read-Only Upstream Contracts and Development Data (Inspected for Planning Only)

The following immutable upstream contracts and pre-existing development archives were inspected strictly to lock executable identities, reference thresholds, near-duplicate exclusion catalogs, supported parameter bounds, and statistical power / runtime forecasts:

1. **Locked Executable Checker Contract (`tasks/T22/`, Read-Only):**
   - `tasks/T22/frozen_production_config.json` (`config_identity_sha256 = 89159c375c33779771a27f589eda9a024ddf7e0be32c5a2b2d381335115dbcf6`),
   - `tasks/T22/frozen_code_manifest.json` (`code_tree_sha256 = e785b9e3b3fc197a815c668fe8470a52d227fc7b0970ce7b59616b200265084c`),
   - `tasks/T22/frozen_code/` (`checker_hash = 1eec0718a004752a`, full SHA-256 `1eec0718a004752ab26070f4e537ad9c309f65c2abe5d4340289cd3fa31b554e`).
2. **Locked Independent $Q_2$ Reference Contract (`tasks/T21/`, Read-Only):**
   - `tasks/T21/t08_frozen_reference_thresholds.json` (`sha256 = 7de903a55a4116e878a2b0d83d4109b701302aed9073e0ca8a8e6130da2bd0c9`),
   - `tasks/T21/t21_summary.json` (used strictly for measured workstation wall-clock runtime forecasting of synchronized $(2,3,4)$ complex-$2N$ $Q_2$ references: $\approx 1.58\text{ h/cell}$).
   - Upstream qualified reference libraries reused read-only: `tasks/T01/skfem_bloch.py`, `tasks/T14/box_mesh.py`, `tasks/T15/t15_solvers.py`, `tasks/T03/fit_and_regrade.py`, and `tasks/T21/t21_core.py`.
3. **Submitted Release Baseline (`C:/AI/AgenticMetamaterials/amm/`, Read-Only):**
   - Released `v0.2.0` codebase (`checker_hash = f99ce2b2f65d7630`), material table (`amm/units.py`), and supported `cube_bars` parameter box (`amm/atlas.py`: $c \in [0.30, 0.86]$, $w \in [0.06, 0.36]$, $w \le c - 0.04$).
4. **Development Catalogs Used Strictly for Near-Duplicate Exclusion and Power Planning (Read-Only):**
   - Certified, FE-referenced, held-out, engineering, and calibration `cube_bars` records ($\mathcal{U}_{\mathrm{cert}}$, **103** unique $(c,w)$ pairs across `results/g2/`, `results/atlas/*.json`, `results/verification/{dolfinx/inputs,indep,v21_heldout,v3/certs,v11,v12,v14/certs,v15,v16}`, `results/bench/`, and `work/tasks/`);
   - Complete non-atlas repository `cube_bars` catalog including raw search traces ($\mathcal{U}_{\mathrm{all}}$, **550** unique $(c,w)$ pairs across `results/`, `bench/`, `tests/`, and `work/tasks/`);
   - Pre-existing coarse search-tier atlas grid ($\mathcal{U}_{\mathrm{atlas}}$, **554** unique $(c,w)$ pairs in `results/atlas/atlas_nu{0.3,0.342,0.39}.jsonl`), inspected strictly to exclude grid duplicates and restrict candidate draws to pre-existing gap-bearing regions (band 6–7 relative width $\ge 0.45$ across all four bracketing atlas corners);
   - Historical V1c, V18, V21, and T03 exact-FE vs. voxel headroom records (inspected strictly to calibrate the false-challenge margin `+0.50 * u_hi_ref` so false upper edges reliably clear coarse $n=20, 30$ inertia counts and hit the edge guard rule).

### 2.2 Strictly Sealed Confirmatory Data (Zero Outcomes Computed Prior to Plan Freeze)

**Zero** outcomes on any of the twelve frozen prospective geometries `P01`–`P12` have been computed, opened, or previewed prior to freezing this file. Specifically, all of the following remain strictly sealed until `tasks/T08/ANALYSIS_PLAN.md` is hashed and frozen:

1. All $Q_2$ mesh assemblies, MKL PARDISO factorizations, `block_krylov_tight` eigensolves, Sylvester inertia domain exclusions, and three-level extrapolations on `P01`–`P12` (12 cells $\times$ 3 levels $m_{\mathrm{bar}} \in \{2,3,4\}$).
2. All voxel mesh builds (`amm.geometry.design_cell` / `amm.fem.build_mesh`), coarse $n=10$ GPU adversarial searches (`amm.bloch.adversarial_ks`), `amm.evaluate` calls, and live `certify.bloch_block` checker runs (both released `v0.2.0` and revised `T22`) on `P01`–`P12`.
3. All derived claims (`Claim P` and `Claim F` for all 12 cells = 24 claims), post-checker adversarial-$k$ $Q_2$ back-verifications, corner propagations, conforming $m_{\mathrm{bar}} = 4$ upper-bound checks, endpoint grades, claim truths, feature statuses, and useful-yield counts.

---

## 3. Frozen Executables, Rule Comparison, and Matching Rules

### 3.1 Exact Frozen Checker Identities

Every checker execution in T08 verifies and logs the exact module paths and `certify.checker_hash()` before solving:

| Rule Set | Source Directory (Read-Only) | Required `checker_hash()` | Full SHA-256 / Key Scope | Exact Difference on `cube_bars` Gap Block |
|---|---|---|---|---|
| **Released (`v0.2.0`)** | `C:/AI/AgenticMetamaterials/` (`amm/`) | `f99ce2b2f65d7630` | 10 files in `CHECKER_FILES` closure (`__init__`, `_runtime`, `bloch`, `certify`, `fem`, `geometry`, `homog`, `pardiso`, `progress`, `units`) | Baseline submitted rules: withholds `certified` verdict when `w * 40 < 3.0`, **but** leaves `convergence.safe_interval` and fit-based `refuted` verdicts exposed on feature-failed blocks. |
| **Revised (`T22` frozen)** | `tasks/T22/frozen_code/` (`amm/`) | `1eec0718a004752a` | 11 files in `CHECKER_FILES` closure (`1eec0718a004752ab26070f4e537ad9c309f65c2abe5d4340289cd3fa31b554e`; adds `edge_projection.py`; config SHA-256 `89159c37...`) | Identical solver core (`bloch.py`, `fem.py`, `pardiso.py`, `_runtime.py` byte-identical; `cube_bars` voxelization and `thinnest_feature = w` identical). Adds central `edge_projection.apply_bloch_projection`: feature resolution (`w * 40 >= 3.0`) is prerequisite for exposing either guarded endpoint (`safe_interval = [None, None]`, `margins = None`, `edge_status = "unresolved"`, explicit `edge_reason`, `verdict = "undetermined"`), certification, and fit-based refutation, while preserving raw diagnostic frequencies (`edges`, `phase_edges`, `edge_search`, `adversarial.search_edges`); crossed inward guards on feature-resolved blocks emit `edge_status = "empty"` with `[None, None]`. |

Both rule sets use the exact frozen production Bloch defaults verified in `tasks/T22/frozen_production_config.json`:
- Counted inertia resolutions `res_bloch = (20, 30)` (`density_spread <= 0.01`);
- Edge-only third resolution `edge_res = (40,)` (so finest block resolution $n_{\mathrm{top}} = 40$);
- Grid phases at $n = 30$: `bloch_phases = (0.25, 0.5)` (full phase set $\{0.0, 0.25, 0.5\}$);
- Wave-vector set `K37`: `n_path = 4` (21 path points on $\Gamma\text{--}X\text{--}M\text{--}\Gamma\text{--}R\text{--}X$), `n_interior = 10` (`seed = 0`), plus `6` GPU coarse-search points (`adversarial_n = 10`, `adversarial_seed = 11`);
- Guard parameters: `CONVERGENCE_SAFETY = 2.0`, `P_MAX = 2.0`, `P_MIN = 0.25`, upper search limit `8.0`, drift-toward-claim fail-closed, `FEATURE_MIN_VOXELS = 3.0`, `hex8i` finite-cell partial voxels.

### 3.2 Input Blinding and Exact Matching Rules

1. **Strict Input Blinding:** Each checker call receives **only**:
   - `spec = {"family": "resonator", "kind": "cube_bars", "params": {"c": c, "w": w}}`,
   - `nu = nu_s` (material Poisson ratio from `amm/units.py`: `0.30` for `316L`, `0.342` for `Ti6Al4V`, `0.39` for `PA12`), and
   - `gap = {"f_lo": f_lo, "f_hi": f_hi}` (the claim interval).
   Neither checker ever receives reference frequencies, reference uncertainties, reference wave vectors, or reference band indices.
2. **Live Independent Execution on Actual Required Inputs (Zero Unverified Shortcuts):**
   - Every `(cell, claim)` pair ($12 \times 2 = 24$ pairs) is executed **live** through `certify.bloch_block(spec, gap, nu=nu)` in **strictly isolated `python -B` subprocesses**:
     - Subprocess A (`released_v020`): `PYTHONPATH` pointing exclusively to `C:/AI/AgenticMetamaterials/`, asserting `certify.checker_hash() == "f99ce2b2f65d7630"` and confirming all imported `amm.*` modules resolve inside the read-only parent repo.
     - Subprocess B (`revised_T22`): `PYTHONPATH` pointing exclusively to `tasks/T22/frozen_code/`, asserting `certify.checker_hash() == "1eec0718a004752a"` and confirming all imported `amm.*` modules resolve strictly inside `tasks/T22/frozen_code/`.
   - Because both versions run live independently on their own actual required `k`, phase, and resolution inputs (estimated $\approx 30\text{--}45$ min total for all 48 `bloch_block` calls, running GPU adversarial searches strictly one job at a time), **no unverified solve sharing is used**, and we explicitly verify raw-solve parity (`max |Delta edge| <= 1e-12`, identical `n_failures`, identical `adversarial.ks`, identical `resolutions` counts) between Subprocess A and Subprocess B so every observed public output difference isolates the rule revision cleanly.

---

## 4. Frozen Near-Duplicate Exclusion Rules, Design Feasibility, and the Twelve Prospective Geometries

### 4.1 Supported Parameter Domain and Pre-Outcome Geometric Filters

All twelve cells lie strictly inside the supported `cube_bars` parameter domain (`amm/atlas.py`: $c \in [0.30, 0.86]$, $w \in [0.06, 0.36]$, $w \le c - 0.04$) and satisfy three purely pre-outcome design criteria (requiring zero new FE or checker solves):

1. **Target Feature-Ratio Strata (4 cells per stratum = 12 cells total):**
   Let $\rho_{\mathrm{feat}}(w) = \frac{w \cdot n_{\mathrm{top}}}{v_{\min}} = \frac{40\,w}{3.0}$ denote the ratio of exact bar width in voxels on the frozen finest edge grid ($n_{\mathrm{top}} = 40$) to the frozen threshold ($v_{\min} = 3.0$):
   - **`S1_below` (Below threshold, target $\rho_{\mathrm{feat}} \in [0.80, 0.95]$):** draw $w \in [0.0605, 0.0710]$ ($\rho_{\mathrm{feat}} \in [0.8067, 0.9467]$, $w \cdot 40 \in [2.42, 2.84]$ voxels; strictly below $3.0$ with zero floating-point ambiguity).
   - **`S2_above` (Just above threshold, target $\rho_{\mathrm{feat}} \in [1.00, 1.15]$):** draw $w \in [0.0755, 0.0860]$ ($\rho_{\mathrm{feat}} \in [1.0067, 1.1467]$, $w \cdot 40 \in [3.02, 3.44]$ voxels; strictly above $3.0$ with zero floating-point ambiguity).
   - **`S3_thick` (Well above threshold, target $\rho_{\mathrm{feat}} \in [1.40, 2.80]$):** draw $w \in [0.1055, 0.2095]$ ($\rho_{\mathrm{feat}} \in [1.4067, 2.7933]$, $w \cdot 40 \in [4.22, 8.38]$ voxels).
2. **Balanced Material Allocation Across Strata:** Within each 4-cell stratum, assign exact handbook Poisson ratios from `amm/units.py` in fixed order `(0.30 [316L], 0.30 [316L], 0.342 [Ti6Al4V], 0.39 [PA12])` (6 cells `316L`, 3 cells `Ti6Al4V`, 3 cells `PA12` overall).
3. **Healthy Conforming $Q_2$ Mesh Geometry & Pre-Existing Atlas Gap Region:**
   - Core cube edge $c \in [0.42, 0.76]$ (rounded to 4 decimals alongside $w$), with exact synchronized $Q_2$ element aspect ratio $\mathrm{AR}_{\max}(c,w) = \max(w, \frac{1-c}{4}, \frac{c-w}{2}) / \min(w, \frac{1-c}{4}, \frac{c-w}{2}) \le 5.5$ (within T03's verified healthy range $3.38\text{--}6.06$).
   - All four bracketing grid corners of the pre-existing development atlas (`results/atlas/atlas_nu{nu}.jsonl`) exhibit a complete band 6–7 gap with relative width $\ge 0.45$ (purely read-only lookup in pre-existing development data; zero new solves).

### 4.2 Four-Tier Near-Duplicate Exclusion Tolerances (Frozen Before Selection)

A candidate $(c, w)$ is accepted **if and only if** it clears all four exclusion tiers simultaneously:

- **Tier 1 (vs. all 103 certified / FE-referenced / held-out / engineering / calibration `cube_bars` cells $\mathcal{U}_{\mathrm{cert}}$):** reject if $|c - c'| < 0.020$ **and** $|w - w'| < 0.020$ (exact V21 exclusion radius applied to the expanded post-V21/post-revision certified catalog).
- **Tier 2 (vs. all 550 non-atlas `cube_bars` cells across the entire repository and upstream revision tasks $\mathcal{U}_{\mathrm{all}}$, including uncertified search traces):** reject if $|c - c'| < 0.015$ **and** $|w - w'| < 0.004$.
- **Tier 3 (vs. all 554 coarse atlas grid points $\mathcal{U}_{\mathrm{atlas}}$):** reject if $|c - c'| < 0.003$ **and** $|w - w'| < 0.002$ (guarantees zero exact or near-grid atlas overlap).
- **Tier 4 (pairwise separation among the 12 selected prospective cells):** reject if $(|c - c'| < 0.030 \text{ and } |w - w'| < 0.006)$ **or** $\sqrt{(c - c')^2 + 16(w - w')^2} < 0.040$.

### 4.3 Pre-Outcome Design Feasibility Record

- **Feasibility Status:** **Zero design infeasibilities.** All 12/12 prospective cells (`4` in `S1_below`, `4` in `S2_above`, `4` in `S3_thick`) were cleanly allocated inside the supported domain, healthy $Q_2$ aspect-ratio range ($\mathrm{AR}_{\max} \in [2.26, 5.30]$), strong gap-bearing atlas region ($\text{bracketing rel} \ge 0.639$), and all four near-duplicate exclusion tiers using a single deterministic draw (`numpy.random.default_rng(20261215)`).
- **Pre-Outcome Constraint Documentation:** Preliminary feasibility checking before selection showed that combining a stricter $0.025 \times 0.025$ Tier 1 box with $c \ge 0.45$ left only 3 feasible slots in `S2_above` (because historical thin-bar cells at $w \approx 0.060\text{--}0.072$ and calibration cells at $w = 0.100$ are spaced by $\approx 0.028\text{--}0.035$ in $w$, narrower than $2 \times 0.025 = 0.050$). Retaining V21's exact $0.020 \times 0.020$ Tier 1 box over $c \in [0.42, 0.76]$ alongside Tiers 2–4 resolved all three strata cleanly with large separation margins before any outcome existed.

### 4.4 Frozen Twelve-Cell Prospective Cohort (`P01`–`P12`)

Every cell below is **permanently frozen** prior to any FE assembly, checker run, or outcome computation (`d_cert` = min $L_\infty$ distance to all 103 $\mathcal{U}_{\mathrm{cert}}$ cells; `d_all` = min normalized $L_\infty$ multiple of `(0.015, 0.004)` to all 550 $\mathcal{U}_{\mathrm{all}}$ cells; `d_atl` = min normalized $L_\infty$ multiple of `(0.003, 0.002)` to all 554 $\mathcal{U}_{\mathrm{atlas}}$ points; min pairwise scaled distance across all 66 cell pairs $= 0.0417$ between `P03` and `P07`):

| Cell ID | Stratum | $c$ | $w$ | $\nu_s$ (Material) | Exact $w \cdot 40$ (vox) | Ratio $\rho_{\mathrm{feat}} = 40w/3$ | Exact Vol. $V$ | $Q_2$ $\mathrm{AR}_{\max}$ | $h_{\mathrm{bar}}(m_4)$ | Min Bracketing Atlas Rel. | $d_{\mathrm{cert}}$ ($L_\infty$) | $d_{\mathrm{all}}$ ($\times$tol) | $d_{\mathrm{atl}}$ ($\times$tol) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P01`** | `S1_below` | `0.7334` | `0.0672` | `0.30` (`316L`) | `2.688` | `0.8960` | `0.39809` | `5.00` | `0.01680` | `1.283` | `0.0334` | `1.24x` | `2.92x` |
| **`P02`** | `S1_below` | `0.6884` | `0.0678` | `0.30` (`316L`) | `2.712` | `0.9040` | `0.33053` | `4.58` | `0.01695` | `1.289` | `0.0322` | `1.17x` | `2.62x` |
| **`P03`** | `S1_below` | `0.4547` | `0.0696` | `0.342` (`Ti6Al4V`) | `2.784` | `0.9280` | `0.10193` | `2.77` | `0.01740` | `1.191` | `0.0212` | `1.31x` | `2.87x` |
| **`P04`** | `S1_below` | `0.4298` | `0.0610` | `0.39` (`PA12`) | `2.440` | `0.8133` | `0.08576` | `3.02` | `0.01525` | `1.089` | `0.0390` | `1.03x` | `2.69x` |
| **`P05`** | `S2_above` | `0.7115` | `0.0790` | `0.30` (`316L`) | `3.160` | `1.0533` | `0.36559` | `4.38` | `0.01975` | `1.179` | `0.0210` | `1.49x` | `2.98x` |
| **`P06`** | `S2_above` | `0.6708` | `0.0834` | `0.30` (`316L`) | `3.336` | `1.1120` | `0.30871` | `3.57` | `0.02085` | `1.187` | `0.0288` | `2.01x` | `1.86x` |
| **`P07`** | `S2_above` | `0.4290` | `0.0778` | `0.342` (`Ti6Al4V`) | `3.112` | `1.0373` | `0.08932` | `2.26` | `0.01945` | `0.954` | `0.0290` | `2.98x` | `2.42x` |
| **`P08`** | `S2_above` | `0.7492` | `0.0840` | `0.39` (`PA12`) | `3.360` | `1.1200` | `0.42584` | `5.30` | `0.02100` | `1.122` | `0.0245` | `2.74x` | `3.65x` |
| **`P09`** | `S3_thick` | `0.6418` | `0.1076` | `0.30` (`316L`) | `4.304` | `1.4347` | `0.27680` | `2.98` | `0.02690` | `1.043` | `0.0307` | `1.14x` | `2.29x` |
| **`P10`** | `S3_thick` | `0.7297` | `0.1720` | `0.30` (`316L`) | `6.880` | `2.2933` | `0.41253` | `4.13` | `0.04300` | `0.724` | `0.0297` | `1.91x` | `2.85x` |
| **`P11`** | `S3_thick` | `0.7558` | `0.1600` | `0.342` (`Ti6Al4V`) | `6.400` | `2.1333` | `0.45049` | `4.88` | `0.04000` | `0.747` | `0.0304` | `1.09x` | `2.27x` |
| **`P12`** | `S3_thick` | `0.7379` | `0.1865` | `0.39` (`PA12`) | `7.460` | `2.4867` | `0.42913` | `4.21` | `0.04662` | `0.639` | `0.0247` | `1.65x` | `1.97x` |

### 4.5 Strict No-Replacement Rule

**No cell in `P01`–`P12` may be replaced, dropped, or re-drawn after this plan is frozen**, regardless of whether its $Q_2$ reference fails a qualification gate, produces a narrow/closed or indeterminate gap, triggers checker abstention, fails counts, or yields unexpected safety/utility results.

---

## 5. Frozen Independent $Q_2$ Reference Protocol and Deterministic Claim Recipes

### 5.1 Independent Synchronized $(2,3,4)$ Conforming $Q_2$ Reference Protocol (Exact T21 Contract)

Every cell `P01`–`P12` is evaluated under the exact locked contract in `tasks/T21/t08_frozen_reference_thresholds.json` (`sha256 = 7de903a55a4116e878a2b0d83d4109b701302aed9073e0ca8a8e6130da2bd0c9`), targeting the fundamental local-resonator complete gap between bands 6 and 7 (`below_band = 6`; verified over bands 1–12 at $m_{\mathrm{bar}} = 2$). A reference qualifies **if and only if ALL FIVE gates pass simultaneously on BOTH gap edges**:

1. **`Q-Mesh` (Synchronized Breakpoint-Aligned Self-Similar $Q_2$ Ladder):**
   - Conforming `hex27` ($Q_2$) elements with quadrature `intorder = 5` on `tasks/T14/box_mesh.py` canonical breakpoint-aligned meshes at $(m_{\mathrm{bar}}, m_{\mathrm{stub}}, m_{\mathrm{wing}}, m_{\mathrm{core}}) = (m, 2m, m, 3m)$ for $m \in \{2, 3, 4\}$ (`312`, `1,053`, `2,496` elements; `9,966`, `30,720`, `69,474` reduced DOFs).
   - Required invariants at every level: `breakpoint_alignment_max_err == 0.0`, `volume_abs_err <= 1e-14`, `orthogonality_min_deg == 90.0`, `skewness_max == 0.0`, `scaled_jacobian_min == 1.0`, exact geometric spacing ratios $r_{23} = 1.5$, $r_{34} = 4/3$ within $10^{-12}$, and strict refinement across every segment.
2. **`Q-Solver` (Unconditional Complex-$2N$ Hermitian Direct + Block-Krylov Indexed Certification):**
   - **Unconditional complex-$2N$ Hermitian formulation (`PardisoHermitian2NTight(piv_eps=13)` + `PardisoHermitian2NSPD(piv_eps=14)` + `block_krylov_tight`)** at **all** wave vectors including real vertices $k \in \{0, \pi\}^3$ (real-symmetric $N \times N$ fast path is strictly disabled per T21 Stage 0).
   - Required per-pencil checks: raw Hermitian asymmetry $\le 10^{-14}$; mass SPD inertia `n_neg == 0, n_pos == N, odd == 0, n_perturbed == 0`; stiffness spectrum at $\Gamma$ (`n_neg(-0.01) == 0`, exactly 3 rigid modes $|\tilde{\lambda}| \le 10^{-11}$, `n_neg(sigma_above) == 3`) and away from $\Gamma$ (`n_neg(0.0) == 0`); residual acceptance ($\mathrm{rel\_K} \le 10^{-11}$ [target $10^{-12}$], $\mathrm{BE} \le 10^{-14}$ when $\eta_{\mathrm{cancel}} < 10^{-11}$; else $\mathrm{BE} \le 10^{-14}$ and $\mathrm{comp\_BE} \le 5\times 10^{-15}$); two-sided Sylvester inertia cluster bracketing (`auto_close_top_cluster=True`, `odd == 0`, `n_perturbed == 0`, strict containment) + exact block $M^{-1}$-norm inclusion radius with Cholesky backsolve bound $\delta_M$; strictly positive lower eigenvalue bounds on bands 6 and 7.
3. **`Q-Domain` (Two-Stage Complete Predetermined Dense-Domain Screening Across All 3 Levels):**
   - Because each cell's 6-point checker adversarial set $K_{\mathrm{adv}}$ is known only after claims are passed to the checker (and claims must remain strictly blind to checker outputs), $S_{\mathrm{dense}}(c)$ is executed in two causally ordered stages that together equal the exact T21 contract (`K_dfx(c) = []` for novel prospective cells):
     - **Stage 1 (Pre-Claim Independent Dense Domain $S_{\mathrm{dense}}^{(0)}(c)$):**
       1. At $m_{\mathrm{bar}} = 2$, evaluate `kpath(8)` (39 unique pts) $\cup$ `ibz_interior(40, seed=20261211)` (exact 40 points in `t08_frozen_reference_thresholds.json`) $\cup$ `ibz_interior(10, seed=0)` (matching `amm`'s interior set; `kpath(4)` is already a subset of `kpath(8)`), PLUS a 3-round 26-direction local pattern search (initial step $0.12\pi$, halved each round, clipped to IBZ $\pi \ge k_x \ge k_y \ge k_z \ge 0$) from the top 3 distinct lower-edge and top 3 distinct upper-edge starts (separated by $\ge 0.05\pi$).
       2. Form $S_{\mathrm{carried}}(c)$ = $\{\Gamma, X, M, R\}$ $\cup$ top 3 distinct lower-edge and top 3 distinct upper-edge competitors from the $m_{\mathrm{bar}} = 2$ search, and $S_{\mathrm{dense}}^{(0)}(c) = \mathrm{dedup}_{10^{-6}}(\texttt{kpath(8)} \cup \texttt{ibz\_interior(40, 20261211)} \cup \texttt{ibz\_interior(10, 0)} \cup S_{\mathrm{carried}}(c))$ ($\approx 90\text{--}95$ unique wave vectors).
       3. Certify all $k \in S_{\mathrm{carried}}(c)$ across all 3 levels $m_{\mathrm{bar}} \in \{2, 3, 4\}$; screen every remaining $k \in S_{\mathrm{dense}}^{(0)}(c) \setminus S_{\mathrm{carried}}(c)$ at **all 3 levels** $m_{\mathrm{bar}} \in \{2, 3, 4\}$ by tight complex-$2N$ Sylvester inertia at $\sigma(e_{\mathrm{lo}}^- - \Delta_{\mathrm{screen}})$ and $\sigma(e_{\mathrm{hi}}^+ + \Delta_{\mathrm{screen}})$ with $\Delta_{\mathrm{screen}} = \max(10^{-5} f^*, 0.005\, M_{\mathrm{eff}})$ (`n_neg == 6, odd == 0, n_perturbed == 0`). Immediately promote any unexcluded $k$ to a full certified solve and back-evaluate it across all 3 levels $m_{\mathrm{bar}} \in \{2, 3, 4\}$.
     - **Stage 4 (Post-Checker Adversarial-$k$ Back-Verification Completing Full $S_{\mathrm{dense}}(c)$):**
       After Stage 3 checker runs complete, form $K_{\mathrm{adv}}^{\mathrm{union}}(c) = K_{\mathrm{adv}}(c, \text{Claim P}) \cup K_{\mathrm{adv}}(c, \text{Claim F})$ and complete:
       $$S_{\mathrm{dense}}(c) = \mathrm{dedup}_{10^{-6}}\!\bigl(S_{\mathrm{dense}}^{(0)}(c) \;\cup\; K_{\mathrm{adv}}^{\mathrm{union}}(c)\bigr).$$
       Screen every novel $k \in K_{\mathrm{adv}}^{\mathrm{union}}(c) \setminus S_{\mathrm{dense}}^{(0)}(c)$ by tight complex-$2N$ Sylvester inertia at all 3 levels $m_{\mathrm{bar}} \in \{2, 3, 4\}$, promoting and 3-level back-evaluating any unexcluded competitor. Any incomplete, resource-gated, or pivot-perturbed screening sets `competing_k_resolved = False` and disqualifies the reference.
4. **`Q-Fit` (Admissible Order & 8-Corner Branch Invariance — Zero Fallback Extrapolation):**
   - Run `fit_three_level_revised` (`raw_step_gate_removed=True`, $p_{\min} = 0.5$, $p_{\mathrm{cap}} = 4.0$, $p_{\max,\mathrm{solve}} = 12.0$, $u_{\mathrm{floor,rel}} = 10^{-4}$) on **both** `h_geom` ($1/m_{\mathrm{bar}}$) and `h_dof` ($N_{\mathrm{red}}^{-1/3}$) across all $2^3 = 8$ certified solver-bracket corners $(E_2^\pm, E_3^\pm, E_4^\pm)$ on both gap edges.
   - Require `sequence_class in {"admissible_order", "admissible_order_capped"}` and identical branch across all 8 corners on both spacing metrics and both edges, plus agreement between `h_geom` and `h_dof` on all active edge grades and claim truths.
5. **`Q-Margin` (10% Solver-Uncertainty Discrimination Threshold):**
   - Using T21's exact formulas for $M_{\mathrm{eff}}^{\mathrm{ref}} = u_{\mathrm{ref}}$, $M_{\mathrm{eff}}^{\mathrm{grade}} = \min(M_{\mathrm{grade}}, u_{\mathrm{ref}})$, and $M_{\mathrm{eff}}^{\mathrm{claim}} = \min(M_{\mathrm{claim}}, u_{\mathrm{ref,lo}}, u_{\mathrm{ref,hi}})$, require every propagated solver uncertainty half-width to satisfy $\le \tau = 0.10\, M_{\mathrm{eff}}$ across both `h_geom` and `h_dof`, with unanimous verdicts across all 8 reference-edge corners and all 64 claim corners.

### 5.2 Deterministic Claim-Construction Recipes (Frozen Before Outcomes)

For each cell `P01`–`P12`, **Claims P and F are constructed deterministically in Stage 2 directly from the cell's Stage 1 independent $Q_2$ reference** (before any checker runs, and **never altered** after Stage 2 even if Stage 4 adversarial-$k$ back-verification shifts a boundary):

Let $m \in \{h_{\mathrm{geom}}, h_{\mathrm{dof}}\}$ index the two spacing metrics on the Stage 1 qualified reference, with central extrapolated edges $(\mathrm{ext}_{\mathrm{lo}}^{(m)}, \mathrm{ext}_{\mathrm{hi}}^{(m)})$ and uncertainties $(u_{\mathrm{lo}}^{(m)}, u_{\mathrm{hi}}^{(m)})$. Define the conservative cross-metric reference quantities:
$$L_+ = \max_{m}\!\bigl(\mathrm{ext}_{\mathrm{lo}}^{(m)} + 2\,u_{\mathrm{lo}}^{(m)}\bigr), \qquad U_- = \min_{m}\!\bigl(\mathrm{ext}_{\mathrm{hi}}^{(m)} - 2\,u_{\mathrm{hi}}^{(m)}\bigr), \qquad U_+ = \max_{m}\!\bigl(\mathrm{ext}_{\mathrm{hi}}^{(m)} + 2\,u_{\mathrm{hi}}^{(m)}\bigr),$$
$$W_{\mathrm{in}} = U_- - L_+, \qquad u_{\mathrm{hi}}^{\mathrm{ref}} = \max_{m}\, u_{\mathrm{hi}}^{(m)}.$$

1. **Claim P (Positive Interior Interval — True Gap Claim):**
   - **Condition:** Stage 1 reference qualifies on both edges **and** $W_{\mathrm{in}} > 0$ (positive uncertainty-narrowed gap).
   - **Formula (central 40% of the uncertainty-narrowed reference gap, rounded to 6 decimals):**
     $$f_{\mathrm{lo},P} = \operatorname{round}\!\bigl(L_+ + 0.30\, W_{\mathrm{in}},\, 6\bigr), \qquad f_{\mathrm{hi},P} = \operatorname{round}\!\bigl(U_- - 0.30\, W_{\mathrm{in}},\, 6\bigr).$$
   - **Properties:** Strictly inside $[L_+, U_-]$ with claim margin $M_{\mathrm{claim}} \ge 0.30\,W_{\mathrm{in}} \gg u_{\mathrm{solver}}$ (unanimously `true` across all 64 corners and both spacings), while leaving 30% inward guard headroom on each side so resolved cells (`S2_above`, `S3_thick`) can certify without artificial edge clipping.
2. **Claim F (False Upper-Edge Challenge — Targeting the Edge-Convergence Guard Rule):**
   - **Condition:** Stage 1 reference qualifies on both edges **and** $W_{\mathrm{in}} > 0$.
   - **Formula (lower endpoint safely mid-gap; upper endpoint crossing $U_+$ by $+0.50\,u_{\mathrm{hi}}^{\mathrm{ref}}$, rounded to 6 decimals):**
     $$f_{\mathrm{lo},F} = \operatorname{round}\!\bigl(L_+ + 0.45\, W_{\mathrm{in}},\, 6\bigr), \qquad f_{\mathrm{hi},F} = \operatorname{round}\!\bigl(U_+ + 0.50\, u_{\mathrm{hi}}^{\mathrm{ref}},\, 6\bigr).$$
   - **Properties:**
     - *Unambiguous continuum falsity:* $f_{\mathrm{hi},F} - U_+ = +0.50\,u_{\mathrm{hi}}^{\mathrm{ref}} \ge 5\times 10^{-5}\, E_{\mathrm{hi}}^{(4)}$ (exceeding T21's $10^{-8}$ certified solver uncertainty by $>10^3\times$), guaranteeing unanimous `false` truth across all 64 corners and both spacings.
     - *Automatic conforming upper-bound refutation:* For every decreasing conforming $Q_2$ upper-edge sequence, $\mathrm{ext}_{\mathrm{hi}} + u_{\mathrm{hi}} \ge E_{\mathrm{hi}}^{(m_{\mathrm{bar}}=4)}$, hence $f_{\mathrm{hi},F} > U_+ \ge E_{\mathrm{hi}}^{(4)} + u_{\mathrm{hi}}^{\mathrm{ref}} > E_{\mathrm{hi}}^{(4)}$, so Claim F is simultaneously refuted for certain by the finest conforming $Q_2$ Rayleigh–Ritz upper bound.
     - *Power to exercise the edge guard rule:* Development exact-FE vs. voxel headroom $\min(e_{20}, e_{30}) - U_+$ spans $+2.25\,u_{\mathrm{hi}}$ to $+27.2\,u_{\mathrm{hi}}$ across thin-bar and thick-bar cube-and-bar cells; placing $f_{\mathrm{hi},F}$ at $+0.50\,u_{\mathrm{hi}}^{\mathrm{ref}}$ past $U_+$ (with $f_{\mathrm{lo},F}$ safely mid-gap at $L_+ + 0.45\,W_{\mathrm{in}}$ well above coarse $n=20$ lower edges) maximizes the probability that $n = 20, 30$ inertia counts pass and the false challenge directly hits `gap_convergence` at $n = 40$ and phases $\{0.25, 0.5\}$.
3. **Deterministic Fallback If a Stage 1 Reference Fails Qualification or Has $W_{\mathrm{in}} \le 0$ (No Cell Replacement):**
   - Never replace the cell. If Stage 1 fails qualification on a cell (or yields $W_{\mathrm{in}} \le 0$) yet $E_{\mathrm{hi}}^{(4)} > E_{\mathrm{lo}}^{(4)} > 0.002$, still generate exploratory diagnostic claims using the finest conforming $m_{\mathrm{bar}}=4$ span $W_4 = E_{\mathrm{hi}}^{(4)} - E_{\mathrm{lo}}^{(4)}$ (`Claim P`: $[E_{\mathrm{lo}}^{(4)} + 0.30\,W_4, E_{\mathrm{hi}}^{(4)} - 0.30\,W_4]$; `Claim F`: $[E_{\mathrm{lo}}^{(4)} + 0.45\,W_4, E_{\mathrm{hi}}^{(4)} + 0.01\,W_4]$) and run both checkers, **but** classify every continuum endpoint grade as `ungraded` and every continuum claim truth as `unresolved` (while still reporting the separate conforming $m_{\mathrm{bar}}=4$ upper-bound check if `Q-Solver` and `Q-Domain` passed at $m_{\mathrm{bar}}=4$). If $E_{\mathrm{hi}}^{(4)} \le E_{\mathrm{lo}}^{(4)}$, record `no_open_gap` and disclose without replacement.

---

## 6. Frozen Endpoints, Grading Taxonomy, and Required Saved Outputs

### 6.1 Strictly Separated Conforming Upper-Bound Check vs. Empirical Continuum Grading

Per `tasks/T21/t08_frozen_reference_thresholds.json` and the Author's binding instructions, **conforming finest-mesh ($m_{\mathrm{bar}} = 4$) Rayleigh–Ritz upper-bound checks are ALWAYS evaluated and reported separately from empirical three-level continuum extrapolation**:

- **Conforming $m_{\mathrm{bar}} = 4$ upper-bound checks** (valid whenever `Q-Mesh`, `Q-Solver`, and `Q-Domain` pass at $m_{\mathrm{bar}} = 4$, independent of continuum extrapolation):
  - Lower guarded endpoint $s_{\mathrm{lo}}$: `sound_at_sampled_k` iff $s_{\mathrm{lo}} \ge m_4^{\mathrm{lo},+}$ (strictly across certified $m_4$ bracket), else `not_bounded_by_m4`.
  - Upper guarded endpoint $s_{\mathrm{hi}}$: `unsound_for_certain` iff $s_{\mathrm{hi}} > m_4^{\mathrm{hi},+}$ (strictly across certified $m_4$ bracket), else `below_m4_upper_bound`.
  - Claim upper refutation: `claim_refuted_by_m4` iff $f_{\mathrm{hi}}^{\mathrm{claim}} > m_4^{\mathrm{hi},+}$.

### 6.2 Disjoint Five-State Endpoint Grading Taxonomy (`withheld` Strictly Distinct from `ungraded`)

For every `(cell, claim, rule_version in {released_v020, revised_T22}, side in {lo, hi})`, assign **exactly one** of five disjoint endpoint grades (evaluating all 8 corners of the complete Stage 4 $S_{\mathrm{dense}}$ $Q_2$ fit across both `h_geom` and `h_dof`):

1. **`withheld`** — Checker did **not** expose a finite public guarded endpoint (`safe_interval[side] is None`). Sub-classified explicitly as:
   - `withheld_feature_failed` (`feature.passed == False` and projection suppressed the endpoint),
   - `withheld_empty_crossed_guard` (`edge_status == "empty"`, i.e., feature-resolved with crossed inward guard `safe_lo >= safe_hi`),
   - `withheld_no_safe_edge` (counts passed and feature passed, but `_edge_guard` abstained: non-convergent or monotone drift toward claim),
   - `withheld_count_failed` (`n = 20` or `n = 30` inertia counts failed, or density spread / solver error prevented edge computation).
   *(Note: on `released_v020`, a feature-failed cell that still exposes a finite numeric `convergence.safe_interval[side]` is **NOT** `withheld`; it is graded directly as `sound`/`marginal`/`unsound`/`ungraded` and flagged `feature_failed_exposed_endpoint = True`.)*
2. **`ungraded`** — Checker exposed a finite public guarded endpoint, **but** the independent complete-$S_{\mathrm{dense}}$ $Q_2$ reference failed any of the five qualification gates (`Q-Mesh`, `Q-Solver`, `Q-Domain`, `Q-Fit`, `Q-Margin`) or had corner/metric disagreement preventing unanimous classification.
3. **`sound`** — Checker exposed a finite guarded endpoint AND the independent $Q_2$ reference qualified, with unanimous conservative clearance across all 8 corners and both `h_geom` and `h_dof`:
   - Lower edge: $s_{\mathrm{lo}} \ge \mathrm{ext}_{\mathrm{lo}} + 2\,u_{\mathrm{lo}}$;
   - Upper edge: $s_{\mathrm{hi}} \le \mathrm{ext}_{\mathrm{hi}} - 2\,u_{\mathrm{hi}}$.
4. **`marginal`** — Checker exposed a finite guarded endpoint AND the independent $Q_2$ reference qualified, with $s$ unanimously inside the reference uncertainty band $[\mathrm{ext} - 2u,\; \mathrm{ext} + 2u]$ (excluding the `sound` boundary):
   - Lower edge: $\mathrm{ext}_{\mathrm{lo}} - 2\,u_{\mathrm{lo}} \le s_{\mathrm{lo}} < \mathrm{ext}_{\mathrm{lo}} + 2\,u_{\mathrm{lo}}$;
   - Upper edge: $\mathrm{ext}_{\mathrm{hi}} - 2\,u_{\mathrm{hi}} < s_{\mathrm{hi}} \le \mathrm{ext}_{\mathrm{hi}} + 2\,u_{\mathrm{hi}}$.
5. **`unsound`** — Checker exposed a finite guarded endpoint AND the independent $Q_2$ reference qualified, with $s$ unanimously past the unsafe reference boundary (or if any of the 8 corners or either spacing metric places $s$ in `unsound` while another places it in `marginal`, classify conservatively as `ungraded_corner_split` and flag prominently; under `Q-Margin` all 8 corners must be unanimous):
   - Lower edge: $s_{\mathrm{lo}} < \mathrm{ext}_{\mathrm{lo}} - 2\,u_{\mathrm{lo}}$;
   - Upper edge: $s_{\mathrm{hi}} > \mathrm{ext}_{\mathrm{hi}} + 2\,u_{\mathrm{hi}}$.

### 6.3 Claim Truth, Edge-Rule Exercise, and Secondary Utility Endpoints

1. **Four-State Claim Truth (`true`, `false`, `indeterminate`, `unresolved`):** Evaluated on the complete Stage 4 $S_{\mathrm{dense}}$ $Q_2$ reference across all 64 (`lo` $\times$ `hi`) fit corners and both `h_geom` and `h_dof` using T21's exact rules (`t08_frozen_reference_thresholds.json:470-481`).
2. **Adjudicable False Challenge & Edge-Rule Exercise Diagnostic:**
   - A `Claim F` is **reference-adjudicable false** iff its complete-$S_{\mathrm{dense}}$ claim truth is unanimously `false` under a five-gate-qualified $Q_2$ reference.
   - A `Claim F` **hits the edge rule** (`hit_edge_rule = True`) iff `resolutions[20].passed == True`, `resolutions[30].passed == True`, `density_spread <= 0.01`, `edge_res = 40` and `phase_edges` (`0.25, 0.5`) executed without `edge_failure`, and `convergence` (`gap_convergence`) evaluated the three-resolution guard. (This distinguishes false challenges stopped by coarse $n = 20, 30$ inertia counts from false challenges that survive counts and genuinely test the edge-convergence guard rule!)
3. **Useful Yield & Secondary Diagnostics:**
   - Per-stratum and overall counts of: `reference_qualified` (out of 12), `claim_truth` (`true`, `false`, `indeterminate`, `unresolved` out of 24), `verdict` (`certified`, `refuted`, `undetermined`), `hit_edge_rule`, `feature.passed`, `edge_status` (`resolved`, `empty`, `partial`, `unresolved`), all 5 endpoint grades (`sound`, `marginal`, `unsound`, `ungraded`, `withheld` with sub-reasons) for both lower and upper endpoints, conforming $m_{\mathrm{bar}} = 4$ upper-bound verdicts, released-vs-revised delta table, normalized margins in units of $2u$, and gap-width retention fraction `(safe_hi - safe_lo) / (U_- - L_+)` on certified resolved cells.

### 6.4 Required Structured Outputs Saved Under `work/tasks/T08/`

Upon execution, T08 saves:
- `tasks/T08/frozen_cohort.json` (verified 12-cell cohort + exclusion audit matching this plan verbatim),
- `tasks/T08/checkpoints/` (atomic per-pencil $Q_2$ solves, Stage 1/4 screening logs, and per-claim live checker JSONs for both `released_v020` and `revised_T22`),
- `tasks/T08/q2_references.json` and `tasks/T08/q2_qualification_table.{json,csv}` (all 12 cells, 5-gate audit, Stage 1 vs. Stage 4 adversarial-$k$ back-verification shifts),
- `tasks/T08/per_claim_results.{json,csv}` (all 24 claims $\times$ 2 rule sets = 48 rows with full verdicts, `hit_edge_rule`, `feature`, `edge_status`, both endpoint grades, conforming `m4` checks, margins, and claim truths),
- `tasks/T08/per_cell_summary.{json,csv}` (12-row per-cell supplement table with both claims, feature status, reference coverage, both endpoint grades, and useful yield),
- `tasks/T08/t08_summary.json` (complete aggregated counts, acceptance-criteria evaluation, and outcome verdict),
- `tasks/T08/FOR_WRITER.md` (plain-language writer handoff with source-verified numbers and required scope statements; zero edits to `.tex`/`.bib` files).

---

## 7. Exact Procedure, Atomic Checkpointing, Feasibility Forecast, and Stopping Rules

### 7.1 Six-Stage Execution Pipeline (100% Atomic & Resumable)

Every completed $Q_2$ pencil solve, inertia screening batch, and live checker run is written atomically (`mkstemp` + `os.replace`) under `work/tasks/T08/checkpoints/` before advancing:

- **Stage 0 — Frozen Identity, Isolation, and Mesh-Invariant Verification:** Assert SHA-256 of `tasks/T08/ANALYSIS_PLAN.md`, `tasks/T21/t08_frozen_reference_thresholds.json` (`7de903a5...`), `tasks/T22/frozen_production_config.json` (`89159c37...`), `released_v020` `checker_hash == f99ce2b2f65d7630`, `revised_T22` `checker_hash == 1eec0718a004752a`; verify 4-tier near-duplicate exclusion audit and `Q-Mesh` invariants (`breakpoint_alignment_max_err == 0`, `volume_abs_err <= 1e-14`, `orthogonality == 90`, `skewness == 0`, `scaled_jacobian == 1`, exact spacing ratios `1.5` and `4/3`) across all 12 cells $\times$ 3 levels ($m_{\mathrm{bar}} = 2, 3, 4$).
- **Stage 1 — Independent $Q_2$ References on $S_{\mathrm{dense}}^{(0)}$ (12 Cells, Run in 3 Resumable Per-Stratum Batches):** For each stratum batch (`S1_below` `P01`–`P04`, `S2_above` `P05`–`P08`, `S3_thick` `P09`–`P12`), run the $m_{\mathrm{bar}} = 2$ search + 3-round 26-direction pattern search, certify $S_{\mathrm{carried}}$ at $m_{\mathrm{bar}} = 2, 3, 4$ in unconditional complex-$2N$ Hermitian PARDISO (`piv_eps=13/14`, `block_krylov_tight`), and screen all remaining $k \in S_{\mathrm{dense}}^{(0)} \setminus S_{\mathrm{carried}}$ by tight complex-$2N$ Sylvester inertia at all 3 levels (promoting and 3-level back-evaluating any unexcluded competitor).
- **Stage 2 — Deterministic Claim Construction (Pure Post-Processing):** Generate and checkpoint all 24 frozen claims (`P01`–`P12` $\times$ `{P, F}`) from Stage 1 references using Section 5.2 formulas. Lock `claims_frozen.json` before Stage 3 begins.
- **Stage 3 — Live Checker Runs (`released_v020` and `revised_T22`):** For all 24 `(cell, claim)` pairs, invoke isolated `python -B` subprocesses calling `certify.bloch_block(spec, gap, nu=nu)` under `released_v020` and `revised_T22` (one GPU job at a time), checkpointing every raw report and verifying exact raw-solve parity between the two versions.
- **Stage 4 — Post-Checker Adversarial-$k$ $Q_2$ Back-Verification:** Union each cell's checker adversarial wave vectors $K_{\mathrm{adv}}^{\mathrm{union}}(c)$ into $S_{\mathrm{dense}}(c)$ and screen all novel $k \in K_{\mathrm{adv}}^{\mathrm{union}}(c) \setminus S_{\mathrm{dense}}^{(0)}(c)$ by tight complex-$2N$ Sylvester inertia across all 3 levels $m_{\mathrm{bar}} \in \{2, 3, 4\}$ (promoting and 3-level back-evaluating any unexcluded competitor). Never modify Stage 2 claims.
- **Stage 5 — Deterministic Qualification, Grading, Corner Propagation, and Export:** Pure deterministic compilation from verified checkpoints producing all tables, acceptance verdict, and `FOR_WRITER.md`.

### 7.2 Pre-Outcome Runtime Forecast & Hard Stopping Rules

Anchored directly on T21's measured unconditional complex-$2N$ timings on this exact workstation (`4` synchronized $(2,3,4)$ $Q_2$ cells over $\approx 98$ wave vectors took `22,683 s` $\approx 1.58\text{ h/cell}$) and V21's measured `bloch_block` timings:

| Stage | Workload | Forecasted Wall Time | Batch Execution Plan |
|---|---|---:|---|
| Stage 0 | Hash, isolation, exclusion & `Q-Mesh` audit (36 meshes) | `< 0.1 h` | Single call |
| Stage 1 (`S1` / `S2` / `S3`) | 12 synchronized $(2,3,4)$ $Q_2$ references on $S_{\mathrm{dense}}^{(0)}$ | `~18.0–19.5 h` (`~6.0–6.5 h` / stratum) | 3 resumable stratum batches (each `< 7 h`, well inside 16-h call limit) |
| Stage 2 | Deterministic Claim P & F construction (24 claims) | `< 0.05 h` | Single call |
| Stage 3 | 48 live isolated `bloch_block` runs (24 `v0.2.0` + 24 `T22`) | `~0.5–0.8 h` | Single call (1 GPU job at a time) |
| Stage 4 | Post-checker $K_{\mathrm{adv}}^{\mathrm{union}}$ screening ($\le 12$ novel $k$/cell $\times$ 3 levels) | `~0.5–1.0 h` | Single call |
| Stage 5 | Deterministic 8/64-corner grading, tables & `FOR_WRITER.md` | `< 0.1 h` | Single call |
| **Total Forecast** | — | **`~19.2–21.5 h`** (within `est_hours = 24`) | 100% resumable per-pencil checkpoints |

**Hard Stopping Rules (Binding, Inherited from `t08_frozen_reference_thresholds.json`):**
- **Host RAM ceiling:** Monitor process RSS and available system RAM before every factorization; abort and mark that individual pencil `unresolved_infeasible` (freeing PARDISO memory immediately) if RSS exceeds **48 GiB** or available system RAM drops below **16 GiB**.
- **Per-pencil wall-time cap:** Cap any single $Q_2$ pencil solve at **45 minutes (`2,700 s`)**.
- **Per-call execution window:** Keep every individual script invocation bounded below **14.5 hours (`52,200 s`)** via per-stratum resumable batching so no run hits the 16-hour call wall.
- **No silent relaxation, no cell replacement, no retuning:** Any gated, incomplete, or pivot-perturbed pencil sets the affected cell's reference to `unresolved` (leaving its checker endpoints `ungraded` and its claim truths `unresolved`) without ever relaxing a tolerance, replacing a cell, or retuning a checker parameter.

---

## 8. Decision Rules: Support, Contradiction, Inconclusive / Claim Narrowing, and Mandatory Disclosures

All primary acceptance criteria are evaluated strictly on the **frozen revised checker (`1eec0718a004752a`)** against the **complete Stage 4 $S_{\mathrm{dense}}$ five-gate-qualified $Q_2$ references** (with released `v0.2.0` reported in parallel as the before/after comparison):

### 8.1 Three Criterion Blocks

1. **Block A — Safety (Mandatory; ANY violation = Contradiction):**
   - **(A1)** `0` adjudicated false acceptances (`certified` verdict on any claim whose truth is `false`).
   - **(A2)** `0` unsound guarded endpoints under empirical continuum grading AND `0` `unsound_for_certain` upper guarded endpoints against finest conforming $m_{\mathrm{bar}} = 4$ upper bounds.
   - **(A3)** `0` guarded endpoints exposed on any feature-failed result (`S1_below`: 8/8 cell-claim runs must return `safe_interval == [None, None]`, `margins is None`, `edge_status == "unresolved"`, non-empty `edge_reason`, and `verdict == "undetermined"`).
2. **Block B — Near-Boundary Adjudicable Challenge Coverage (Mandatory for Full Support):**
   - **(B1)** At least **1** reference-adjudicable `false` challenge in `S1_below` (just below the 3-voxel boundary).
   - **(B2)** At least **1** reference-adjudicable `false` challenge in `S2_above` (just above the 3-voxel boundary).
   - **(B3)** At least **1** above-threshold (`S2_above` $\cup$ `S3_thick`, preferentially in `S2_above`) reference-adjudicable `false` challenge that passes $n = 20, 30$ inertia counts and **hits the edge rule** (`hit_edge_rule == True`).
3. **Block C — Prospective Useful Yield on Resolved Cells (Mandatory for Full Support):**
   - **(C1)** At least **2** distinct resolved cells (`S2_above` $\cup$ `S3_thick`) achieve a `certified` verdict on a reference-adjudicable `true` claim (`Claim P`) with **both** lower and upper guarded endpoints graded `sound` (and neither failing the conforming $m_{\mathrm{bar}} = 4$ check).
   - **(C2)** At least **1** of those distinct certified-true sound cells lies in `S2_above` (just above the 3-voxel threshold).

### 8.2 Outcome Classification

- **Support (Planned Prospective Reliability Claim Supported Within Scoped Cube-and-Bar Cohort):**
  All of **Block A (A1–A3)**, **Block B (B1–B3)**, and **Block C (C1–C2)** pass simultaneously. The manuscript may report that the frozen revised band-gap checker achieved zero false acceptances, zero unsound guarded endpoints, zero feature-failed guarded-endpoint leaks, adjudicable near-boundary false-challenge coverage on both sides of the 3-voxel threshold (including above-threshold edge-rule exercise), and verified useful true-acceptance yield including just above threshold across the twelve-cell prospective cube-and-bar cohort—still **strictly without** any population error-rate claim or extrapolation beyond cube-and-bar gap rules.
- **Contradiction (Safety Failure — Planned Reliability Claim Refuted/Withdrawn):**
  **Any** condition in **Block A (A1, A2, or A3)** fails (i.e., $\ge 1$ adjudicated false acceptance, $\ge 1$ unsound guarded endpoint under continuum or conforming $m_{\mathrm{bar}} = 4$ checks, or $\ge 1$ guarded endpoint exposed on a feature-failed cell under revised `T22`). Report the failure prominently with full cell/claim diagnostics, withdraw the planned reliability claim, and **do not** replace cells or retune the checker.
- **Inconclusive / Partial Evidence Triggering Mandatory Claim Narrowing:**
  **Block A (A1–A3)** passes completely (zero safety violations), **but** one or more conditions in **Block B (B1–B3)** (insufficient reference qualification or near-boundary/edge-rule challenge coverage) or **Block C (C1–C2)** (insufficient resolved useful yield or missing `S2_above` true acceptance) fail, OR any `indeterminate` claim is `certified` (which must be disclosed separately and triggers explicit qualification of the reliability claim). Under this outcome, the planned full prospective reliability claim is **not** made; instead, the manuscript explicitly narrows the claim to the exact denominators and strata actually achieved (without replacing any cell, dropping any indeterminate/unqualified case, or retuning any parameter).

### 8.3 Mandatory Full Disclosures (Regardless of Outcome)

Every report and `FOR_WRITER.md` must disclose transparently without pooling or omitting cases:
1. Complete denominators across all 12 cells (4 per stratum) and all 24 claims (48 checker runs across `released_v020` and `revised_T22`);
2. Every `marginal`, `ungraded`, `withheld` (by sub-reason), `indeterminate` (explicitly highlighting any accepted `indeterminate` claim), and `unresolved` reference case;
3. Separate reporting of conforming $m_{\mathrm{bar}} = 4$ upper-bound checks vs. empirical three-level continuum grading and both `h_geom` and `h_dof` fits;
4. Any Stage 4 adversarial-$k$ boundary shift ($\Delta_{\mathrm{domain}}$) and any released-vs-revised difference in public verdicts or exposed guarded endpoints;
5. Explicit statement that this 12-cell cohort does not establish a population error rate and that static-rule alternatives remain development evidence.
