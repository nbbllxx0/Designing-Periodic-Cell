# T19 Confirmatory Analysis Plan: PA12 Band-Gap Mechanism Identification, Local-Control Comparison, and Frozen-Checker Agreement

**Task ID:** T19 (Confirmatory Study — Frozen Prior to Reading Any Sealed Outcome)  
**Serves:** R4.2 (Reviewer 4, Comment 2: applicability of the formulation and frozen acceptance checker to local-resonance vs. Bragg / coupled-resonator elastic-wave band gaps).  
**Upstream Qualified Dependencies:**
- **T07** (`QUALIFIED`, all four qualification gates passed; nominal PA12 analytic-domain curved-$Q_2$ Bloch reference and modal-field handoff under `tasks/T07/`);
- **T22** (`LOCKED_FOR_T08_AND_T12`; frozen production checker executable under `tasks/T22/frozen_code/`, authenticated `checker_hash = 1eec0718a004752a`, configuration identity `89159c375c337797`).

**Working Directory:** `work/tasks/T19/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, `revision/`, and upstream task folders `tasks/T01/`, `tasks/T07/`, `tasks/T15/`, `tasks/T16/`, `tasks/T22/` are strictly read-only).  
**Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment, `-B` bytecode disabled, CPU-only Intel MKL PARDISO `mtype=-2` tight LDL$^T$ and `mtype=2` SPD Cholesky, `MKL_CBWR=AUTO,STRICT`, `MKL_NUM_THREADS=16`, `0.0 MiB` process GPU VRAM during all curved-$Q_2$ solves; bounded single-job GPU usage only inside the frozen checker's `adversarial_ks` search, never overlapping with any other GPU job; zero LLM calls).  
**Figure Output Rule:** T19 is an experiment task, not a figure task; `figure_files` stays empty (figure-ready data tables are exported under `tasks/T19/figure_data/` for T13).

---

## 1. Research Questions and Binding Scope Boundaries

Reviewer 4 asks whether the AMM formulation and numerical acceptance checker work when an elastic-wave band gap forms by local resonance rather than pure Bragg scattering (R4.2). This confirmatory study tests the nominal polyamide 12 (PA12) sphere-and-ligament filter unit cell ($c = 0.356522$, $w = 0.108696$, $\nu_s = 0.39$) — **with zero post hoc replacement geometry** — across four coupled scientific questions:

1. **Q1 — Modal Participation, Phase-Relative Motion, and Wavelength Regime Across Tracked Branches:** Across $\Gamma$–$X$, $M$–$R$, and T07's qualified competing extrema, what are the mass-normalized tracked dispersions of both gap-edge bands (bands 6 and 7) and nearby clusters (bands 1–12+), and what do their exact curved-$Q_2$ core kinetic energy relative to the core mass fraction ($\mu_{\mathrm{core}} = 95.906\%$), ligament strain energy, intra-/inter-cell phase-relative motion, and bulk-solid vs. effective-lattice wavelength ratios establish about the physical mechanism of the band 6–7 gap?
2. **Q2 — $+10\%$ Ligament-Diameter Perturbation Response (Fixed Core Radius and Material):** Keeping the central sphere radius ($c = 0.356522$) and isotropic PA12 material ($\nu_s = 0.39$, $E_s = 1.70\text{ GPa}$, $\rho_s = 1010\text{ kg/m}^3$) fixed while increasing the six circular ligament diameters by exactly $+10\%$ ($w_{\mathrm{pert}} = 1.10\, w_{\mathrm{nom}} = 0.1195656$), how do the tracked gap-edge branches (bands 6 and 7), nearby optical clusters, and dispersive acoustic neighbors shift beyond quantified discretization and solver uncertainty?
3. **Q3 — Independent Local-Mode Control and Discrimination Against Inter-Cell Coupling:** Solving the distinct isolated local control — a single sphere core with its six analytically defined ligaments truncated at the six cell midplanes ($X_d = \pm 0.5$) under fixed outer cross-sections ($\mathbf{u} = \mathbf{0}$) for both nominal ($w_{\mathrm{nom}}$) and $+10\%$ perturbed ($w_{\mathrm{pert}}$) geometries — how do the core-dominated local mode shape(s), frequency(ies), and $+10\%$ perturbation trend compare against the tracked Bloch gap-edge branches **and** against the dispersive acoustic neighbors? Crucially, does the local control cleanly **discriminate** local-resonance behavior from shared single-solid inter-cell coupling / effective-medium stiffening, or is the control non-discriminating or indicative of a mixed coupled-resonator / Bragg–LR mechanism?
4. **Q4 — Independent Frozen-Checker Agreement With T07 on the Nominal PA12 Request:** When the locked T22 production checker (`tasks/T22/frozen_code/`, `checker_hash = 1eec0718a004752a`) is executed live on the nominal PA12 filter request ($[35.00, 42.00]\text{ kHz}$ at $a = 10\text{ mm}$, i.e., $f^* \in [0.4498074752, 0.5397689702]$), do its indexed gap band (`below_band = 6`), kept extremizers, guarded safe interval, edge status, and verdict agree with T07's qualified curved-$Q_2$ reference — evaluated transparently at **both** the default production schedule (`n = 20, 30, 40`) and the manuscript's Case 2 finer filter schedule (`n = 30, 40, 60`)?

### Binding Scope Boundaries
- **Single-solid linear elasticity only:** The formulation covers small-strain linear elasticity of one isotropic solid in periodic cubic cells. Multi-material rubber-coated resonators, contact/friction, and viscoelastic damping are explicitly excluded.
- **Insufficient single cues:** Band flatness, core kinetic-energy dominance alone (without referencing the $95.9\%$ core mass fraction), and an upward shift under thicker ligaments alone are **insufficient** to prove local resonance because thickening single-solid ligaments simultaneously stiffens inter-cell coupling and effective acoustic wave speeds.
- **Positive local-resonance bar:** A positive local-resonance demonstration requires the pre-specified local control, participation, and branch-interaction evidence to agree beyond numerical uncertainty **plus** agreement of the qualified curved-$Q_2$ reference (T07) and the frozen checker (T22) on the indexed band 6–7 gap.
- **Transparent reporting of ambiguity; no post hoc geometry swap:** A non-discriminating local control, a mixed coupled-resonator / Bragg–LR mechanism, a Bragg-dominated gap, or an unresolved checker (including default-schedule upper-edge withholding) is reported verbatim as the scientific finding. **Never substitute a more favorable geometry, material, or perturbation.**

---

## 2. Data, Splits, Roles, and Strictly Sealed Data

### 2.1 Development / Upstream Read-Only Inputs Already Inspected (Planning Only)

The following immutable files were inspected solely to freeze exact geometry parameters, material constants, solver/mesh interfaces, T07 reference baselines, and T22 checker contracts:

- `input/reviews/reviews/ADES-D-26-02857-reviews.txt` and `input/manuscript/results.tex` — Reviewer 4 Comment 2 (R4.2) and the submitted Case 2 PA12 filter specification ($35.00\text{--}42.00\text{ kHz}$ at $a = 10\text{ mm}$, evaluated at default `n = 20, 30, 40` and finer `n = 30, 40, 60`).
- `results/verification/v6/case2/config_PA12.json` and `results/verification/v15/filters.json` — archived PA12 filter request parameters and finer-schedule settings.
- `tasks/T07/ANALYSIS_PLAN.md`, `tasks/T07/FOR_WRITER.md`, `tasks/T07/t07_summary.md`, and `tasks/T07/t07_core.py` (code only) — T07's qualified curved-$Q_2$ nominal gap edges ($e_{\mathrm{lo}}^{\mathrm{T07}} = 0.198274 \pm 0.002688$ at $R$, $e_{\mathrm{hi}}^{\mathrm{T07}} = 0.884415 \pm 0.012511$ at $X$, `below_band = 6`), T15 solver/bracketing rules, and `PA12EnergyDecomposer` code definitions.
- `tasks/T16/pa12_mesh.py` (code only) and `tasks/T01/skfem_bloch.py` (code only) — exact analytic multi-block curved-$Q_2$ mesh generator and dimensionless frequency/wave-speed conventions.
- `tasks/T22/FOR_WRITER.md`, `tasks/T22/frozen_production_config.json`, and `tasks/T22/frozen_code/amm/certify.py` (code only) — frozen production checker identity (`checker_hash = 1eec0718a004752a`) and `bloch_block` / `certify` API.

### 2.2 Frozen Geometry, Material, and Request Parameters

All closed-form analytic geometry constants are computed from the exact sphere-and-six-cylinder equations ($\|X\| \le c$ union $\rho_d \le r = w/2$ for $X = x - (0.5, 0.5, 0.5)$):

| Parameter / Exact Closed-Form Quantity | Nominal PA12 (`NOM`) | $+10\%$ Ligament Diameter (`PERT10`) | Relative Change |
|---|---|---|---|
| Cell family / kind | `resonator` / `sphere_ligaments` | `resonator` / `sphere_ligaments` | fixed |
| Sphere radius $c$ | `0.356522` ($3.56522\text{ mm}$) | `0.356522` ($3.56522\text{ mm}$) | `0.000%` (fixed) |
| Ligament diameter $w$ ($r = w/2$) | `0.1086960` (`r = 0.0543480`) | `0.1195656` (`r = 0.0597828`) | `+10.000%` |
| Material (PA12 isotropic) | $E_s = 1.70\text{ GPa}$, $\nu_s = 0.39$, $\rho_s = 1010\text{ kg/m}^3$ | identical | `0.000%` (fixed) |
| Wave speeds / scale ($a = 10\text{ mm}$) | $c_t = 778.110679\text{ m/s}$, $c_l/c_t = 2.354879$, $c_t/a = 77.811068\text{ kHz}/f^*$ | identical | `0.000%` (fixed) |
| Sphere–cylinder intersection $x_{\mathrm{int}} = \sqrt{c^2 - r^2}$ | `0.3523552630` | `0.3514739724` | `-0.250%` |
| Exposed ligament half-length $l_{\mathrm{exp}} = 0.5 - x_{\mathrm{int}}$ | `0.1476447370` ($l_{\mathrm{exp}}/w = 1.3583$) | `0.1485260276` ($l_{\mathrm{exp}}/w = 1.2422$) | `+0.597%` |
| Exact sphere-core volume $V_{\mathrm{core}} = \frac{4}{3}\pi c^3$ | `0.1898224663` | `0.1898224663` | `0.000%` (fixed) |
| Exact ligament volume $V_{\mathrm{lig}} = V_{\mathrm{tot}} - V_{\mathrm{core}}$ | `0.0081040518` | `0.0098354589` | `+21.365%` |
| Exact total solid volume $V_{\mathrm{tot}}$ | `0.1979265181` | `0.1996579252` | `+0.875%` |
| Exact core mass fraction $\mu_{\mathrm{core}} = V_{\mathrm{core}} / V_{\mathrm{tot}}$ | `0.95905525` (`95.906%`) | `0.95073845` (`95.074%`) | `-0.832 pp` |
| Exact ligament mass fraction $\mu_{\mathrm{lig}} = V_{\mathrm{lig}} / V_{\mathrm{tot}}$ | `0.04094475` (`4.094%`) | `0.04926155` (`4.926%`) | `+0.832 pp` |
| Exact free surface area $A_{\mathrm{free}}$ | `1.8437872168` | `1.8641788984` | `+1.106%` |
| Exact periodic / outer-disk area $A_{\mathrm{per}} = 6\pi r^2$ | `0.0556760295` | `0.0673679957` | `+21.000%` |
| Nominal physical gap request | $[35.00, 42.00]\text{ kHz}$ ($f^* \in [0.4498074752, 0.5397689702]$) | — (mechanism perturbation only) | — |

### 2.3 Strictly Sealed Data (Unopened and Uncomputed Until Plan Hash Freeze)

Prior to recording this file's hash, **zero** T19 scripts have been written, **zero** T19 solves or checker runs have been executed, and **none** of the following sealed files or outcomes have been opened or computed:

1. All detailed T07 nominal modal-field data and dispersion tables: `tasks/T07/modal_fields/manifest.json`, all `.npz` modal files under `tasks/T07/modal_fields/`, `tasks/T07/t07_results.json`, and all `tasks/T07/figure_data/*.csv` files (including the exact list of T07 carried competing extrema beyond $R$ and $X$).
2. All new nominal PA12 (`NOM`) curved-$Q_2$ Bloch solves along the $\pi/8$ intermediate points of $\Gamma$–$X$ and $M$–$R$, long-wavelength acoustic slope points $(0.01, 0, 0)\pi$ and $(0.02, 0, 0)\pi$, and any bisection points triggered by branch tracking.
3. All $+10\%$ ligament-diameter (`PERT10`) curved-$Q_2$ mesh audits and Bloch solves across `L1_s1`, `L2_s2`, and `L3_compact`.
4. All distinct fixed-outer-cross-section local-control solves (`LOC_NOM` and `LOC_PERT10`) across `L1_s1`, `L2_s2`, `L3_compact`, and `L3_s3`.
5. All mass-normalized branch-tracking overlaps, core-vs-mass-fraction participation profiles, phase-relative motion metrics, effective-medium wavelength ratios, local-control vs. Bloch overlaps, and perturbation-trend discrimination statistics.
6. Both live independent executions of the frozen T22 checker (`tasks/T22/frozen_code/`, `checker_hash = 1eec0718a004752a`) on the nominal PA12 request (Schedule A default `n = 20, 30, 40` and Schedule B finer `n = 30, 40, 60`).

---

## 3. Frozen Geometric Partition, Observables, and Branch-Tracking Tolerances

### 3.1 Frozen Analytic Geometric Partition

In canonical cell coordinates $\mathbf{X} = \mathbf{x} - (0.5, 0.5, 0.5) \in [-0.5, 0.5]^3$ on the curved-$Q_2$ domain $\Omega$ (fifth-order Gauss volume quadrature `intorder = 5`, matching T07's `PA12EnergyDecomposer`):

1. **Primary two-region partition (identical for `NOM`, `PERT10`, `LOC_NOM`, `LOC_PERT10`):**
   - **Sphere core $\Omega_{\mathrm{core}}$:** $\{\mathbf{x} \in \Omega : \|\mathbf{X}\|_2 \le c\}$ (exact radius $c = 0.356522$).
   - **Six circular ligaments $\Omega_{\mathrm{lig}}$:** $\{\mathbf{x} \in \Omega : \|\mathbf{X}\|_2 > c\}$, partitioned by dominant axis and sign into six disjoint half-ligaments $\Omega_{\mathrm{lig},\pm d}$ ($d \in \{x, y, z\}$), where $\Omega_{\mathrm{lig},+x}$ satisfies $\|\mathbf{X}\|_2 > c$, $X_x > 0$, $|X_x| \ge |X_y|$, $|X_x| \ge |X_z|$ (and symmetrically for $-x, \pm y, \pm z$). Let $\Omega_{\mathrm{lig},d} = \Omega_{\mathrm{lig},+d} \cup \Omega_{\mathrm{lig},-d}$.
   - **Six outer midplane cross-sections $\partial\Omega_{\mathrm{outer}}$:** the six circular disks of radius $r = w/2$ lying on $|X_d| = 0.5$ ($x, y, z \in \{0, 1\}$), denoted $\Gamma_{\pm x}, \Gamma_{\pm y}, \Gamma_{\pm z}$ with total area $A_{\mathrm{per}} = 6\pi r^2$.
   - **Exact partition verification (required on every mesh level):** Quadrature-integrated region matrices satisfy $M_{\mathrm{core}} + \sum_{d} M_{\mathrm{lig},d} = M_0$ and $K_{\mathrm{core}} + \sum_{d} K_{\mathrm{lig},d} = K_0$ with partition defect $\le 10^{-13}$, and $\mathbf{e}_x^T M_{\mathrm{core}} \mathbf{e}_x / \mathbf{e}_x^T M_0 \mathbf{e}_x$ matches analytic $\mu_{\mathrm{core}}$ within $10^{-3}$ (shrinking monotonically across `L1 -> L2 -> L3`).
2. **Secondary junction-shell sensitivity diagnostic (supplementary, does not alter primary criteria):**
   - Because elastic strain concentrates near the re-entrant circular sphere–ligament crease ($\|\mathbf{X}\|_2 = c$), also split $\Omega_{\mathrm{core}}$ into an **inner core** ($\|\mathbf{X}\|_2 \le c - \delta_j$) and a **junction collar** ($c - \delta_j < \|\mathbf{X}\|_2 \le c$) with fixed collar thickness $\delta_j = r_{\mathrm{nom}}/2 = 0.027174$, recording $f_{V,\mathrm{collar}}$ and $f_{V,\mathrm{lig+collar}} = f_{V,\mathrm{lig}} + f_{V,\mathrm{collar}}$ as an explicit sensitivity diagnostic of junction stress concentration.

### 3.2 Exact Basis-Invariant Physical Observables

For any converged eigenmode $\mathbf{u} \in \mathbb{C}^{N_{\mathrm{unc}}}$ (normalized so $\mathbf{u}^H M_0 \mathbf{u} = 1$) — and for every $d$-fold degenerate cluster with $M_0$-orthonormal basis $U_c \in \mathbb{C}^{N_{\mathrm{unc}} \times d}$, reporting both the **unitary-invariant cluster trace average** and **invariant principal eigenvalue range** $[\lambda_{\min}, \lambda_{\max}]$ of the projected $d \times d$ Hermitian operator so no reported value depends on arbitrary basis rotations within degenerate multiplets:

1. **Core Kinetic Energy Relative to Mass Fraction:**
   - Core and ligament kinetic-energy fractions:
     $$f_{T,\mathrm{core}} = \mathbf{u}^H M_{\mathrm{core}} \mathbf{u}, \qquad f_{T,\mathrm{lig}} = 1 - f_{T,\mathrm{core}} = \sum_{d \in \{x,y,z\}} \mathbf{u}^H M_{\mathrm{lig},d} \mathbf{u}.$$
   - Three complementary metrics relative to the exact core mass fraction $\mu_{\mathrm{core}} = V_{\mathrm{core}} / V_{\mathrm{tot}}$ (mesh-quadrature consistent):
     $$\mathcal{E}_{T,\mathrm{core}} = \frac{f_{T,\mathrm{core}}}{\mu_{\mathrm{core}}}, \qquad \Delta f_{T,\mathrm{core}} = f_{T,\mathrm{core}} - \mu_{\mathrm{core}}, \qquad \eta_{T,\mathrm{core}} = \frac{f_{T,\mathrm{core}} - \mu_{\mathrm{core}}}{1 - \mu_{\mathrm{core}}} = 1 - \frac{f_{T,\mathrm{lig}}}{\mu_{\mathrm{lig}}}.$$
     (Uniform motion yields $\mathcal{E}_{T,\mathrm{core}} = 1$, $\Delta f_{T,\mathrm{core}} = 0$, $\eta_{T,\mathrm{core}} = 0$; core localization with stationary midplane ligaments yields $\eta_{T,\mathrm{core}} \to 1$; ligament-dominated vibration yields $\mathcal{E}_{T,\mathrm{lig}} = f_{T,\mathrm{lig}}/\mu_{\mathrm{lig}} \gg 1$ and $\eta_{T,\mathrm{core}} \ll 0$.)
   - Exact sphere-core rigid-body decomposition (using T07's $M_{\mathrm{core}}$-orthonormal 3-translation basis $Q_{\mathrm{trans}}$ and 3-rotation basis $Q_{\mathrm{rot}}$ about $(0.5, 0.5, 0.5)$):
     $$f_{T,\mathrm{core,trans}} = \|Q_{\mathrm{trans}}^T M_{\mathrm{core}} \mathbf{u}\|_2^2, \qquad f_{T,\mathrm{core,rot}} = \|Q_{\mathrm{rot}}^T M_{\mathrm{core}} \mathbf{u}\|_2^2, \qquad f_{T,\mathrm{core,def}} = \max(f_{T,\mathrm{core}} - f_{T,\mathrm{core,trans}} - f_{T,\mathrm{core,rot}}, 0),$$
     and rigid-core share $r_{\mathrm{rigid}} = (f_{T,\mathrm{core,trans}} + f_{T,\mathrm{core,rot}}) / \max(f_{T,\mathrm{core}}, 10^{-15})$.

2. **Ligament Strain Energy:**
   - For non-rigid modes ($\lambda = \mathbf{u}^H K_0 \mathbf{u} > 10^{-10}$):
     $$f_{V,\mathrm{lig}} = \frac{\mathbf{u}^H K_{\mathrm{lig}} \mathbf{u}}{\mathbf{u}^H K_0 \mathbf{u}}, \qquad f_{V,\mathrm{lig},d} = \frac{\mathbf{u}^H K_{\mathrm{lig},d} \mathbf{u}}{\mathbf{u}^H K_0 \mathbf{u}}, \qquad f_{V,\mathrm{core}} = 1 - f_{V,\mathrm{lig}}, \qquad \mathcal{E}_{V,\mathrm{lig}} = \frac{f_{V,\mathrm{lig}}}{\mu_{\mathrm{lig}}}.$$
   - For degenerate clusters $U_c$, report cluster trace average $\frac{1}{d}\mathrm{tr}((\Lambda_c^{-1/2} U_c^H K_{\mathrm{lig}} U_c \Lambda_c^{-1/2}))$ and principal range.

3. **Phase-Relative Motion (Inter-Cell and Intra-Cell):**
   - **Inter-cell core-to-core Floquet phase:** $\Delta\phi_{\mathrm{inter},d} = k_d \in [0, \pi]$ along lattice axes $d \in \{x, y, z\}$ (verified against opposite midplane cross-section mean displacements $\bar{\mathbf{u}}_{\mathrm{mid},+d} / \bar{\mathbf{u}}_{\mathrm{mid},-d} = e^{i k_d}$ to $\le 10^{-12}$ whenever $\|\bar{\mathbf{u}}_{\mathrm{mid},\pm d}\| > 10^{-8}$).
   - **Mass-weighted core and ligament mean displacements & core mean rotation:**
     $$\bar{\mathbf{u}}_{\mathrm{core}} = \frac{1}{V_{\mathrm{core}}}\int_{\Omega_{\mathrm{core}}} \mathbf{u}\, dV, \qquad \bar{\mathbf{u}}_{\mathrm{lig}} = \frac{1}{V_{\mathrm{lig}}}\int_{\Omega_{\mathrm{lig}}} \mathbf{u}\, dV, \qquad \bar{\mathbf{u}}_{\mathrm{mid},\pm d} = \frac{1}{A_{\mathrm{per}}/6}\int_{\Gamma_{\pm d}} \mathbf{u}\, dA.$$
   - **Intra-cell core-to-ligament complex phase alignment** (evaluated on translation-active modes with $\|\bar{\mathbf{u}}_{\mathrm{core}}\|_2 > 10^{-4}$ and $\|\bar{\mathbf{u}}_{\mathrm{lig}}\|_2 > 10^{-4}$; along $\Gamma$–$X$ and $M$–$R$, evaluated on canonical longitudinal $\parallel \mathbf{k}$ and transverse $\perp \mathbf{k}$ polarizations inside doublets/triplets):
     $$z_{\mathrm{core,lig}} = \frac{\bar{\mathbf{u}}_{\mathrm{core}}^H \bar{\mathbf{u}}_{\mathrm{lig}}}{\|\bar{\mathbf{u}}_{\mathrm{core}}\|_2 \|\bar{\mathbf{u}}_{\mathrm{lig}}\|_2}, \qquad \phi_{\mathrm{core,lig}} = \arg(z_{\mathrm{core,lig}}) \in (-\pi, \pi], \qquad \cos\phi_{\mathrm{core,lig}} = \mathrm{Re}(z_{\mathrm{core,lig}}).$$
   - **Basis-invariant boundary-to-cell RMS displacement ratio** (assembled via exact curved-$Q_2$ `FacetBasis` surface mass matrix $M_{\mathrm{per}}$ on $\partial\Omega_{\mathrm{outer}}$, valid for translational, rotational, and core-deforming modes alike; identically $0$ for the clamped local control):
     $$\rho_{\mathrm{bnd/cell}} = \sqrt{\frac{\frac{1}{A_{\mathrm{per}}}\, \mathbf{u}^H M_{\mathrm{per}} \mathbf{u}}{\frac{1}{V_{\mathrm{tot}}}\, \mathbf{u}^H M_0 \mathbf{u}}},$$
     with cluster-invariant version $\bar{\rho}_{\mathrm{bnd/cell}} = \sqrt{\frac{V_{\mathrm{tot}}}{d\, A_{\mathrm{per}}}\mathrm{tr}(U_c^H M_{\mathrm{per}} U_c)}$; plus midplane-to-core mean amplitude ratio $\rho_{\mathrm{mid/core}}$ for translation-active modes and axial-vs-transverse ligament kinetic-energy fraction $f_{T,\mathrm{lig,axial}} / f_{T,\mathrm{lig}}$ vs. $f_{T,\mathrm{lig,trans}} / f_{T,\mathrm{lig}}$.

4. **Wavelength Ratios (Both Bulk-Solid and Homogenized Effective-Lattice):**
   - **Bulk-solid PA12 wavelengths relative to cell size $a$:**
     $$\frac{\lambda_{t,\mathrm{solid}}}{a} = \frac{1}{f^*}, \qquad \frac{\lambda_{l,\mathrm{solid}}}{a} = \frac{c_l / c_t}{f^*} = \frac{2.354879}{f^*}.$$
   - **Homogenized effective-lattice acoustic wave speeds and wavelengths** (computed directly on the curved-$Q_2$ mesh from the three long-wavelength acoustic branches along $[100]$ at $\mathbf{k}_1/\pi = (0.01, 0, 0)$, cross-checked at $\mathbf{k}_2/\pi = (0.02, 0, 0)$ requiring relative slope agreement $\le 0.5\%$):
     $$\frac{c_{t,\mathrm{eff}}}{c_t} = \frac{2 f^*_{1,2}(0.01\pi, 0, 0)}{0.01}, \qquad \frac{c_{l,\mathrm{eff}}}{c_t} = \frac{2 f^*_{3}(0.01\pi, 0, 0)}{0.01},$$
     $$\frac{\lambda_{t,\mathrm{eff}}}{a} = \frac{c_{t,\mathrm{eff}} / c_t}{f^*}, \qquad \frac{\lambda_{l,\mathrm{eff}}}{a} = \frac{c_{l,\mathrm{eff}} / c_t}{f^*}.$$
     (Also record the Bloch wavelength $\lambda_{\mathrm{Bloch}}/a = 2\pi / \|\mathbf{k}\|_2$ for $\mathbf{k} \neq \mathbf{0}$ and internal geometric ratios $\lambda_{t,\mathrm{solid}} / (2c)$ and $\lambda_{t,\mathrm{solid}} / (2 l_{\mathrm{exp}})$ as supplementary diagnostics.)

### 3.3 Frozen Branch-Tracking Protocol and Tolerances

1. **Cluster grouping tolerance (matching T07/T15):** Eigenvalues are grouped into degenerate clusters whenever adjacent levels satisfy $(\lambda_{i+1} - \lambda_i) / \max(\lambda_{i+1}, 10^{-12}) \le 10^{-4}$ OR $(\lambda_{i+1} - \lambda_i) \le 10^{-9}$.
2. **Primary mass-normalized subspace overlap (unitary-invariant):** Between an $M_0$-orthonormal cluster $U_A \in \mathbb{C}^{N_{\mathrm{unc}} \times d_A}$ at $\mathbf{k}_j$ and $U_B \in \mathbb{C}^{N_{\mathrm{unc}} \times d_B}$ at $\mathbf{k}_{j+1}$ (full-cell displacement fields $U_{\mathrm{full}} = P(\mathbf{k}) U_{\mathrm{red}}$):
   $$C_{AB} = U_A^H M_0 U_B \in \mathbb{C}^{d_A \times d_B}, \qquad O(A \to B) = \frac{1}{d_A}\|C_{AB}\|_F^2 \in [0, 1], \qquad \sigma_{\min}(C_{AB}) = \min_q \sigma_q(C_{AB}).$$
   - **Envelope cross-check:** Also compute the periodic-envelope overlap $C^{\mathrm{env}}_{AB} = V_A^H M_0 V_B$, where $V(\mathbf{x}; \mathbf{k}) = e^{-i \mathbf{k}\cdot(\mathbf{x} - \mathbf{x}_0)} U_{\mathrm{full}}(\mathbf{x}; \mathbf{k})$. Record both; flag any step where primary and envelope branch assignments disagree and resolve by midpoint bisection.
3. **Frozen tracking, crossing, and hybridization tolerances:**
   - **Initial leg grid:** Uniform $\pi/8$ spacing along $\Gamma$–$X$ ($\mathbf{k}/\pi = (t, 0, 0)$) and $M$–$R$ ($\mathbf{k}/\pi = (1, 1, t)$) for $t \in \{0, \frac{1}{8}, \frac{2}{8}, \frac{3}{8}, \frac{4}{8}, \frac{5}{8}, \frac{6}{8}, \frac{7}{8}, 1\}$ (9 points per leg), tracking all clusters in bands $1 \dots \text{nev}_{\text{closed}}$ ($\ge 12$).
   - **Unambiguous single-cluster continuation:** $O(A \to B^*) \ge 0.85$ AND $\max_{B \neq B^*} O(A \to B) \le 0.15$ AND $\sigma_{\min}(C_{AB^*}) \ge 0.80$ (for $d_A = d_{B^*}$).
   - **Unambiguous symmetry split/merge at high-symmetry endpoints ($\Gamma, X, M, R$):** Summed overlap onto the split child subspaces $\sum_{s} O(A \to B_s) \ge 0.90$ with each child satisfying $O(B_s \to A) \ge 0.85$.
   - **Adaptive bisection trigger:** Whenever any step $\mathbf{k}_j \to \mathbf{k}_{j+1}$ fails the unambiguous continuation / split-merge criterion OR two outgoing clusters each have $O(A \to B) \ge 0.15$, bisect the segment (up to 2 bisection levels: $\Delta k = \pi/16 \to \pi/32$; hard cap of 6 bisection solves per leg on `L2_s2`).
   - **Crossing vs. avoided-crossing (hybridization / veering) classification after bisection:**
     - *Symmetry-protected crossing:* On the bisected step, off-diagonal swap overlaps recover to $\ge 0.90$ across the crossing while the minimum cluster separation falls below $10^{-3} f^*$ with no persistent two-branch mixing.
     - *Resolved avoided crossing / hybridization (veering):* On the bisected step, a non-zero minimum splitting $\Delta f^*_{\mathrm{veer}} > 5 u_{\mathrm{ref,branch}}$ persists AND the two branches exchange physical character across the veering point (e.g., core-localization / rigid-core / polarization signature swaps, with peak two-branch mixing overlap $\in [0.25, 0.75]$).
     - *Unresolved tracking step:* Remains below $0.85$ without a clean crossing or veering classification after $\Delta k = \pi/32$ (recorded as tracking ambiguity).
4. **Cross-geometry (`NOM` $\leftrightarrow$ `PERT10`) branch matching:**
   - Because `NOM` and `PERT10` share the identical 256-block structured curved-$Q_2$ topology and DOF ordering at each level `(m_h, m_r, m_1, m_s, m_lig)`, compute the parametric-isomorphism overlap using $M_{\mathrm{geom}} = \frac{1}{2}(M_{0,\mathrm{nom}} + M_{0,\mathrm{pert}})$ on $M_{\mathrm{geom}}$-orthonormalized cluster bases, requiring $O_{\mathrm{param}}(A_{\mathrm{nom}} \to B_{\mathrm{pert}}) \ge 0.85$ AND consistent $O_h$/$C_{4v}$ degeneracy and rigid-core / ligament polarization signature. If a perturbation-induced level crossing occurs, match by maximum $O_{\mathrm{param}} \ge 0.85$ rather than blind band index and report the swap explicitly.
5. **Local-control vs. Bloch modal overlap:**
   - Zero-extend every normalized local-control eigenvector $\phi_m \in \mathbb{R}^{|\mathcal{I}|}$ to $\tilde{\phi}_m \in \mathbb{R}^{N_{\mathrm{unc}}}$ ($\tilde{\phi}_m[\mathcal{D}] = 0$). Compute both:
     - Full-cell $M_0$-subspace overlap: $C^{\mathrm{loc}}_{M_0}(\mathbf{k}) = \tilde{\Phi}_A^T M_0 U_B(\mathbf{k})$, $O_{M_0}(\mathcal{M}_{\mathrm{loc},A} \to B(\mathbf{k})) = \frac{1}{d_A}\|C^{\mathrm{loc}}_{M_0}\|_F^2$ (and symmetric $O_{M_0}(B(\mathbf{k}) \to \mathcal{M}_{\mathrm{loc},A}) = \frac{1}{d_B}\|C^{\mathrm{loc}}_{M_0}\|_F^2$);
     - Core-restricted $M_{\mathrm{core}}$-subspace overlap $O_{M_{\mathrm{core}}}$ on $M_{\mathrm{core}}$-orthonormalized columns (whenever $f_{T,\mathrm{core}} > 10^{-3}$).

---

## 4. Exact Staged Experimental Procedure and Qualification Gates

### Stage 0 — Upstream Integrity Verification
1. Verify `tasks/T07/t07_results.json` (`overall_status == "QUALIFIED"`) and `tasks/T07/modal_fields/manifest.json` (`handoff_qualified == True`), reading T07's carried competing extrema list on `L3_compact` and `L2_s2`.
2. Verify `tasks/T22/frozen_code/` matches `tasks/T22/frozen_production_config.json` (`checker_hash == "1eec0718a004752a"`, `code_tree_sha256 == "e785b9e3b3fc197a815c668fe8470a52d227fc7b0970ce7b59616b200265084c"`, strict workspace isolation — all imported `amm` modules resolve strictly inside `tasks/T22/frozen_code/`).

### Stage 1 — Perturbed (`PERT10`) Curved-$Q_2$ Mesh Construction & Qualification
Build `PERT10` (`c = 0.356522`, `w = 0.1195656`, $\nu_s = 0.39$) across all four curved-$Q_2$ levels (`L1_s1 = (1,1,1,1,2)`, `L2_s2 = (2,2,2,2,4)`, `L3_compact = (3,2,3,2,5)`, `L3_s3 = (3,3,3,3,6)`) via `tasks/T16/pa12_mesh.py` and verify every T16/T07 C1–C3 gate:
- `watertight_ok = True`, `max_shared_q2_node_mismatch <= 1e-11`, `same_sign_everywhere = True`, `scaled_jacobian_min >= 0.50`;
- Strictly decreasing volume, free-area, periodic-area, and $11 \times 11$ per-face curved-interface discrepancies across `L1_s1 -> L2_s2 -> L3_compact`;
- Exact periodic boundary pairing (`0` unmatched, `0` ambiguous, `0` slave-to-slave, max dist $\le 10^{-10}$, phase error $\le 10^{-14}$);
- Exact discrete $O_h$ Bloch symmetry on `L1_s1` at $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$ (`perm_xy`, `mirror_x`, `inversion`): $|\Delta f^*| \le 10^{-11}$ across bands 1–12.

### Stage 2 — Distinct Fixed-Outer-Cross-Section Local Control (`LOC_NOM` and `LOC_PERT10`)
For both `NOM` and `PERT10`, across **all four** curved-$Q_2$ mesh levels (`L1_s1`, `L2_s2`, `L3_compact`, `L3_s3`):
1. Identify the exact Dirichlet DOF set $\mathcal{D}$ on the six midplane outer cross-sections $\partial\Omega_{\mathrm{outer}}$ ($|X_d| = 0.5$ within $10^{-11}$), verifying programmatically that 100% of constrained nodes lie on the six circular ligament end-disks ($\|\mathbf{X}\|_2 > c$, zero sphere nodes constrained) and match `2 * n_periodic_face_nodes`.
2. Extract real-symmetric interior matrices $K_{\mathrm{loc}} = K_0[\mathcal{I}, \mathcal{I}]$, $M_{\mathrm{loc}} = M_0[\mathcal{I}, \mathcal{I}]$; verify symmetry $\le 10^{-13}$ and strict positive-definiteness of BOTH $K_{\mathrm{loc}}$ and $M_{\mathrm{loc}}$ via tight PARDISO `mtype=-2` Sylvester inertia (`n_neg = 0`, `odd = 0`, `n_perturbed = 0`).
3. Solve $K_{\mathrm{loc}} \phi = \lambda M_{\mathrm{loc}} \phi$ for the lowest $\text{nev} \ge 15$ modes (with automatic top-cluster closure so no degenerate multiplet is split) using T15 tight block Krylov (`BE <= 1e-14`, `rel_res_K <= 1e-12` or `comp_BE <= 5e-15`, zero restart-cap hits), full two-sided Sylvester inertia around every cluster (`0` mismatches, `0` odd, `0` perturbed), direct SPD Cholesky `mtype=2` mass solves (`m_solve_rel_res <= 1e-11`) for certified $M^{-1}$-norm cluster brackets ($u_{\mathrm{sol}}/f^* \le 10^{-8}$, $M$-orthogonality defect $\le 10^{-11}$), plus independent `scipy.sparse.linalg.eigsh` (ARPACK shift-invert) cross-check on `L1_s1` and `L2_s2` ($|\Delta\lambda| \le 10^{-9}$, $|\Delta f^*|/f^* \le 10^{-10}$).
4. Compute exact region energy decompositions (core/ligament $T$ & $V$, rigid-core translation/rotation/deformation, junction-collar sensitivity) for every local-control cluster, identify all **core-dominated local modes** ($\eta_{T,\mathrm{core}} \ge 0.35$, $r_{\mathrm{rigid}} \ge 0.90$, $f_{V,\mathrm{lig}} \ge 0.50$, separating $T_{1u}$ translational and $T_{1g}$ rotational triplets) and any **ligament-dominated local modes** ($f_{T,\mathrm{lig}} \ge 0.50$), and compute self-similar 3-level mesh convergence (`L1_s1 -> L2_s2 -> L3_s3`) and conservative $u_{\mathrm{ref,loc}}$ for both `LOC_NOM` and `LOC_PERT10`.

### Stage 3 — Nominal PA12 (`NOM`) Branch Tracking, Participation, Phase-Relative Motion, and Local-Control Comparison
1. **Reuse all qualified T07 modal fields verbatim** (zero recomputation of completed T07 solves); supplement with only the strictly missing wave vectors using T07's identical tight solver and full T15 certification:
   - `L1_s1`: 4 intermediate $\pi/8$ points on $\Gamma$–$X$ ($t \in \{\frac{1}{8}, \frac{3}{8}, \frac{5}{8}, \frac{7}{8}\}$) + long-wavelength points $(0.01, 0, 0)\pi$ and $(0.02, 0, 0)\pi$ (6 solves; $M$–$R$ $\pi/8$ already exists in T07, verify modal fields saved or solve missing `.npz` only);
   - `L2_s2`: 4 intermediate $\pi/8$ points on $\Gamma$–$X$ + 4 intermediate $\pi/8$ points on $M$–$R$ + long-wavelength points $(0.01, 0, 0)\pi$ and $(0.02, 0, 0)\pi$ (10 solves, plus any adaptive bisection solves up to cap 6/leg).
2. Execute Section 3.3 branch tracking across $\Gamma$–$X$ and $M$–$R$ on both `L1_s1` and `L2_s2` (verifying tracking consistency between `L1_s1` and `L2_s2`), and evaluate all Section 3.2 observables and `LOC_NOM`-vs-Bloch overlaps at every tracked point AND at all T07 qualified competing extrema carried onto `L2_s2`, `L3_compact`, and `L3_s3`.

### Stage 4 — Perturbed (`PERT10`) Bloch Solves, Branch Tracking, and Perturbation-Trend Comparison
Using the identical T07/T15 tight two-shift deflated block Krylov solver, full T15 certified brackets, and independent cross-solver check (single-shift block Krylov `sigma = -0.20, seed = 19` + ARPACK on `L1_s1` at $\Gamma, R, X$):
1. `L1_s1`: Full $\Gamma$–$X$ ($\pi/8$, 9 pts), full $M$–$R$ ($\pi/8$, 9 pts), long-wavelength $(0.01, 0, 0)\pi$ and $(0.02, 0, 0)\pi$, plus T07's distinct carried competing extrema (if outside $\Gamma$–$X$ and $M$–$R$) and $O_h$ check (~26–30 pts).
2. `L2_s2`: Full $\Gamma$–$X$ ($\pi/8$, 9 pts), full $M$–$R$ ($\pi/8$, 9 pts), long-wavelength $(0.01, 0, 0)\pi$, plus up to 4 top distinct carried competing extrema from T07 (full T15 brackets on all vertices, extrema, and carried sites; ~20–23 pts, plus bisection cap 6/leg if triggered).
3. `L3_compact`: Mesh-convergence verification with full T15 certified brackets at $\{\Gamma, X, M, R\}$ plus any shifted `PERT10` band-6 or band-7 winning extremizer if distinct from $R, X$ (4–6 pts).
4. Execute Section 3.3 branch tracking on `PERT10`, match `NOM` $\leftrightarrow$ `PERT10` branches via parametric overlap $O_{\mathrm{param}} \ge 0.85$, compute `LOC_PERT10`-vs-`PERT10` overlaps, and compute exact perturbation shifts $\Delta_{\mathrm{pert}}$ for the local control(s), lower gap edge (band 6), upper gap edge (band 7), nearby optical clusters, and dispersive acoustic neighbors (including $\Delta_{\mathrm{pert}} c_{t,\mathrm{eff}}$ and $\Delta_{\mathrm{pert}} c_{l,\mathrm{eff}}$) with propagated discretization+solver uncertainty!

### Stage 5 — Independent Live Run of the Frozen T22 Checker on the Nominal PA12 Request
Importing exclusively from `tasks/T22/frozen_code/` (asserting `checker_hash == "1eec0718a004752a"` and workspace isolation in-process):
1. **Schedule A (Default Frozen Production Schedule):** Run `amm.certify.bloch_block` (and full `amm.certify.certify` with gap target only, matching `config_PA12.json`) on `spec = {"family": "resonator", "kind": "sphere_ligaments", "params": {"c": 0.356522, "w": 0.108696}}`, `nu = 0.39`, `gap = {"f_lo": 0.44980747515562963, "f_hi": 0.5397689701867555}` at default frozen settings `res_bloch = (20, 30)`, `edge_res = (40,)`, `bloch_phases = (0.25, 0.5)`, `feature_min_voxels = 3.0`, `K37`.
2. **Schedule B (Case 2 Finer Engineering-Filter Schedule):** Run the exact same frozen executable (`checker_hash == "1eec0718a004752a"`) on the identical nominal PA12 request at the manuscript's Case 2 finer schedule `res_bloch = (30, 40)`, `edge_res = (60,)`, `bloch_phases = (0.25, 0.5)`, `feature_min_voxels = 3.0`, `K37`.
3. Grade both schedules independently against T07's qualified curved-$Q_2$ reference (`below_band = 6`, $e_{\mathrm{lo}}^{\mathrm{T07}} = 0.198274 \pm 0.002688$ at $R$, $e_{\mathrm{hi}}^{\mathrm{T07}} = 0.884415 \pm 0.012511$ at $X$).

---

## 5. Predeclared Endpoints, Uncertainty Budget, and Quantitative Mechanism Criteria

### 5.1 Numerical Uncertainty Budget and Adequacy Thresholds

1. **Frequency discretization + solver uncertainty ($u_{\mathrm{ref}}$):**
   - For any frequency $f^*$ evaluated on the self-similar 3-level ladder `(L1_s1, L2_s2, L3_s3)` (`LOC_NOM`, `LOC_PERT10`, and `NOM` extrema from T07): use T07's identical conservative rule (`1.25 * r_Rich` floored at `|Delta_23_s|` when monotone with $p_{\mathrm{obs}} \in [1.0, 6.0]$, capped at $p_{\mathrm{eff}} = \min(p_{\mathrm{obs}}, 4.0)$; otherwise `2.0 * max(|Delta_23_c|, |Delta_23_s|, |Delta_jac|)`), plus $u_{\mathrm{sol}}$.
   - For any frequency evaluated on the primary 3-level ladder `(L1_s1, L2_s2, L3_compact)` (`PERT10` anchors/extrema): $u_{\mathrm{mesh}} = 2.0 |\Delta_{23}^{\mathrm{c}}|$, $u_{\mathrm{ref}} = u_{\mathrm{mesh}} + u_{\mathrm{sol}}$.
   - For intermediate path points evaluated on `(L1_s1, L2_s2)`: $u_{\mathrm{mesh}} = |\Delta_{12}|$, $u_{\mathrm{ref}} = |\Delta_{12}| + u_{\mathrm{sol}}$.
2. **Propagated uncertainty on fractional perturbation shifts ($\Delta_{\mathrm{pert}} = (f^*_{\mathrm{pert}} - f^*_{\mathrm{nom}}) / f^*_{\mathrm{nom}}$):**
   - Because `NOM` and `PERT10` share the exact same mesh topology and discretization errors cancel partially in the ratio, compute **both**:
     - Direct convergence uncertainty of the shift itself: $u_{\Delta,\mathrm{direct}} = 2.0 |\Delta_{\mathrm{pert}}^{(L3)} - \Delta_{\mathrm{pert}}^{(L2)}|$ (or $|\Delta_{\mathrm{pert}}^{(L2)} - \Delta_{\mathrm{pert}}^{(L1)}|$ where only L1/L2 exist) + propagated solver half-widths;
     - Conservative uncorrelated upper bound: $u_{\Delta,\mathrm{cons}} = \sqrt{(u_{\mathrm{ref,nom}}/f^*_{\mathrm{nom}})^2 + (u_{\mathrm{ref,pert}}/f^*_{\mathrm{pert}})^2}$.
     - Use the governing uncertainty $u_{\Delta} = \max(u_{\Delta,\mathrm{direct}}, u_{\Delta,\mathrm{sol}})$ (and report $u_{\Delta,\mathrm{cons}}$ alongside for full transparency; require $u_{\Delta,\mathrm{direct}} \le 0.025$, i.e. $2.5$ percentage points, for adequate shift precision!).
3. **Participation & overlap mesh uncertainty:** For any dimensionless participation fraction or overlap $q \in [0, 1]$, set $u_q = \max(|q^{(L3)} - q^{(L2)}|, 0.5|q^{(L2)} - q^{(L1)}|)$ (or $|q^{(L2)} - q^{(L1)}|$ on L1/L2-only path points).
4. **Precision adequacy floors:**
   - $u_{\mathrm{sol}} / f^* \le 10^{-8}$ on all certified Bloch and local-control modes;
   - $u_{\mathrm{ref}} / f^* \le 0.03$ ($3\%$) on all primary `LOC_NOM`, `LOC_PERT10`, and `PERT10` gap-edge frequencies;
   - $u_{\Delta,\mathrm{direct}} \le 0.025$ on primary perturbation shifts and $u_q \le 0.03$ on primary participation and overlap metrics.

### 5.2 Frozen Four-Pillar Mechanism Criteria and Thresholds

All threshold checks below are evaluated **beyond numerical uncertainty** (margin must exceed its governing $u$).

| Pillar | Quantitative Criterion | Pass Threshold (Positive LR) | Mixed / Ambiguous / Non-Discriminating Zone | Contradiction / Fails LR |
|---|---|---|---|---|
| **P1: Participation & Wavelength** | Lower edge ($B_{\mathrm{lo}}$ at $\mathbf{k}_{\mathrm{lo}}^*$) core KE enrichment above $\mu_{\mathrm{core}} = 95.91\%$ | $\eta_{T,\mathrm{core}} \ge 0.35$ ($\Delta f_{T,\mathrm{core}} > 0.015$) AND $r_{\mathrm{rigid}} \ge 0.90$ AND $f_{V,\mathrm{lig}} \ge 0.50$ | Meets core/ligament participation, **but** $\lambda_{t,\mathrm{eff}}/a \le 2.5$ (lattice-Bragg scale despite $\lambda_{t,\mathrm{solid}}/a > 2.0$) OR upper edge is ligament-localized ($f_{T,\mathrm{lig}} \ge 0.50$) / core-deforming rather than core-coupled reopening | $\eta_{T,\mathrm{core}} < 0.20$ OR $f_{V,\mathrm{lig}} < 0.35$ OR $\lambda_{t,\mathrm{solid}}/a \le 2.0$ |
| **P1b: Subwavelength Scale** | Both bulk-solid AND effective-lattice shear wavelengths at lower edge $e_{\mathrm{lo}}$ | $\lambda_{t,\mathrm{solid}}/a > 4.0$ **AND** $\lambda_{t,\mathrm{eff}}/a > 2.5$ | $\lambda_{t,\mathrm{solid}}/a > 2.0$ with $\lambda_{t,\mathrm{eff}}/a \in (0, 2.5]$ (**hybrid Bragg–LR regime**) | $\lambda_{t,\mathrm{solid}}/a \le 2.0$ |
| **P2a: Local-Control Shape & Frequency** | Matched core-dominated local mode $\mathcal{M}_{\mathrm{loc,core}}$ vs. $B_{\mathrm{lo}}(\mathbf{k}_{\mathrm{lo}}^*)$ | $O_{M_0} \ge 0.85$ AND $O_{M_{\mathrm{core}}} \ge 0.95$ AND $|\delta_{\mathrm{loc}}| = |f^*_{\mathrm{Bloch}} - f^*_{\mathrm{loc}}| / f^*_{\mathrm{loc}} \le 0.25$ | $O_{M_0} \ge 0.85$ with $|\delta_{\mathrm{loc}}| > 0.25$ (strong inter-cell/boundary coupling shift) OR $O_{M_0} \in [0.50, 0.85)$ | $O_{M_0} < 0.50$ |
| **P2b: Perturbation Trend & Discrimination** | $+10\%$ ligament-diameter shift: $\Delta_{\mathrm{pert}}^{\mathrm{edge}}$ vs. $\Delta_{\mathrm{pert}}^{\mathrm{loc}}$ AND vs. dispersive neighbor $\Delta_{\mathrm{pert}}^{\mathrm{disp}}$ | Same positive sign ($> 3 u_\Delta$), ratio $R_{\mathrm{pert}} = \Delta_{\mathrm{pert}}^{\mathrm{edge}} / \Delta_{\mathrm{pert}}^{\mathrm{loc}} \in [0.75, 1.25]$, **AND** discriminating: $|\Delta_{\mathrm{pert}}^{\mathrm{loc}} - \Delta_{\mathrm{pert}}^{\mathrm{disp}}| > \max(0.03,\; 2 u_{\Delta,\mathrm{diff}})$ with $|\Delta_{\mathrm{pert}}^{\mathrm{edge}} - \Delta_{\mathrm{pert}}^{\mathrm{loc}}| < |\Delta_{\mathrm{pert}}^{\mathrm{edge}} - \Delta_{\mathrm{pert}}^{\mathrm{disp}}|$ | Same sign and $R_{\mathrm{pert}} \in [0.75, 1.25]$, **but** $|\Delta_{\mathrm{pert}}^{\mathrm{loc}} - \Delta_{\mathrm{pert}}^{\mathrm{disp}}| \le \max(0.03,\; 2 u_{\Delta,\mathrm{diff}})$ OR $|\Delta_{\mathrm{pert}}^{\mathrm{edge}} - \Delta_{\mathrm{pert}}^{\mathrm{loc}}| \ge |\Delta_{\mathrm{pert}}^{\mathrm{edge}} - \Delta_{\mathrm{pert}}^{\mathrm{disp}}|$ (**`NON_DISCRIMINATING_CONTROL`**) | Opposite sign beyond $3 u_\Delta$, or $R_{\mathrm{pert}} \notin [0.50, 1.50]$ beyond uncertainty |
| **P3: Branch Interaction** | Tracked dispersion topology across $\Gamma$–$X$ and $M$–$R$ (bands 1–12+) | Resolved avoided crossing / veering with a dispersive acoustic branch ($\Delta f^*_{\mathrm{veer}} > 5 u_{\mathrm{ref}}$ with character swap) **OR** ultra-flat lower-edge resonator branch ($\beta \le 0.15$) with bounded inter-cell bandwidth ($\le 0.25 f_{\mathrm{mid}}$) | Strong inter-cell dispersion ($\beta > 0.25$) or zone-boundary coupled-core opening without a flat subwavelength hybridization plateau (**`MIXED_COUPLED_LR_BRAGG`**) | Purely dispersive Bragg folding with no resonator branch character |
| **P4: Frozen Checker Agreement** | Live T22 checker (`1eec0718a004752a`) vs. T07 reference on nominal PA12 request | **Default (`20,30,40`):** `below_band == 6`, `verdict == "certified"`, `edge_status == "resolved"`, $s_{\mathrm{lo}} > e_{\mathrm{lo}}^{\mathrm{T07}} + u_{\mathrm{ref,lo}}$, $s_{\mathrm{hi}} < e_{\mathrm{hi}}^{\mathrm{T07}} - u_{\mathrm{ref,hi}}$, extremizers $R/X$ | Default (`20,30,40`) returns `undetermined`/`partial` while Case 2 finer (`30,40,60`) passes all 5 criteria (**`FINER_SCHEDULE_ONLY`**); or both unresolved (**`CHECKER_UNRESOLVED_BOTH`**) | `below_band != 6`, OR any resolved guarded endpoint breaches T07 reference gap beyond $u_{\mathrm{ref}}$ |

---

## 6. Resource Forecast, Incremental Checkpointing, and Stopping Rule

### 6.1 Pre-Outcome Resource Forecast (Anchored on T07 Measured Rates)

| Stage | Computation | Est. Solves | Forecast Wall Time | Forecast Peak Host RAM | Process GPU VRAM |
|---|---|---:|---:|---:|---:|
| 0–1 | Upstream verification + `PERT10` mesh builds & audits (`L1`–`L3_s3`) + $O_h$ check | 4 meshes + 4 k | ~0.05 h | < 3 GiB | `0.0 MiB` |
| 2 | Local control (`LOC_NOM` & `LOC_PERT10`, real-symmetric `L1`, `L2`, `L3_compact`, `L3_s3`, ARPACK cross-checks) | 8 solves | ~0.40 h | $\le 15\text{ GiB}$ | `0.0 MiB` |
| 3 | `NOM` missing $\pi/8$ $\Gamma$–$X$/$M$–$R$ + acoustic slopes (`L1`, `L2`) + tracking & overlaps | ~16–24 k | ~0.55 h | $\le 10\text{ GiB}$ | `0.0 MiB` |
| 4 | `PERT10` Bloch (`L1`: ~28 k; `L2`: ~22 k + bisection; `L3_compact`: 4–6 k) + cross-checks | ~54–62 k | ~1.90 h | $\le 23\text{ GiB}$ | `0.0 MiB` |
| 5 | Live frozen T22 checker (`1eec0718a004752a`): Schedule A (`20,30,40`) + Schedule B (`30,40,60`) | 2 live certs | ~0.35 h | $\le 8\text{ GiB}$ | bounded (`adversarial_ks` only) |
| 6 | Compilation (`t19_results.json`, `figure_data/*.csv`, `t19_summary.md`, `FOR_WRITER.md`) | — | ~0.05 h | < 2 GiB | `0.0 MiB` |
| **Total** | — | — | **~3.3 h** (est. 7 h) | **$\le 23\text{ GiB}$** (cap $35.7\text{ GiB}$) | sequential only |

### 6.2 Incremental Checkpointing and Hard Stopping Rule

- **Atomic per-case checkpointing (binding):** Every completed `(case, level, k_id)` solve, local-control solve, and frozen-checker run writes an atomic JSON checkpoint (and `.npz` modal field where applicable) under `tasks/T19/checkpoints/` immediately upon completion so no long compute run can lose partial progress.
- **Hard caps:**
  - Host RAM cap: $\le 36{,}537.6\text{ MiB}$ ($50\%$ of baseline available host RAM, matching T07/T16);
  - Curved-$Q_2$ GPU VRAM cap: `0.0 MiB` (CPU-only PARDISO); frozen checker runs sequentially after curved-$Q_2$ solves finish (at most one GPU job at a time);
  - Per-point timeouts: `600 s` (`L1_s1`), `1,200 s` (`L2_s2`), `1,800 s` (`L3_compact`), `2,700 s` (`L3_s3` local control);
  - Total wall-clock cap: `12.0 h` (`43,200 s`, safely inside the 16-hour per-call limit).
- **Fail-closed stopping rules:**
  1. If any `PERT10` or local-control mesh fails C1–C3 geometry/Jacobian/pairing/$O_h$ checks, or any eigensolve fails T15 residuals/inertia/brackets/cross-checks, record full failure diagnostics and mark the affected result **`unqualified / incomplete`**. Never lower tolerances post hoc.
  2. If `L3_s3` local control exceeds RAM or per-point timeout, terminate `L3_s3` cleanly, preserve `L1_s1`, `L2_s2`, and `L3_compact`, and compute $u_{\mathrm{ref,loc}}$ from `(L1_s1, L2_s2, L3_compact)` using $u_{\mathrm{mesh}} = 2.0|\Delta_{23}^{\mathrm{c}}|$.
  3. If `L3_compact` fails on `PERT10` mandatory vertices $\{\Gamma, X, M, R\}$, stop and mark T19 **`incomplete`** cleanly.
  4. **Never substitute a replacement geometry, material, or perturbation.**

---

## 7. Predeclared Decision Rules: Support, Partial/Mixed, Contradiction, and Inconclusive

Every pillar (P1, P2, P3, P4) is graded independently once all stages complete, and the overall T19 verdict is assigned strictly by the following mutually exclusive decision rules:

1. **`INCONCLUSIVE_UNQUALIFIED`:**
   - Any qualification gate fails (Stage 0 integrity, Stage 1 `PERT10` geometry/pairing/$O_h$, Stage 2 local-control SPD/inertia/brackets/cross-check, Stage 3/4 Bloch T15 brackets/cross-checks, or Stage 5 frozen-checker execution error); **OR**
   - Any primary adequacy floor fails ($u_{\mathrm{ref}}/f^* > 0.03$, $u_{\Delta,\mathrm{direct}} > 0.025$, $u_q > 0.03$) leaving a governing pillar comparison unresolved within numerical uncertainty; **OR**
   - Branch tracking on either gap-edge branch remains unresolved after $\pi/32$ bisection.

2. **`SUPPORTS_LOCAL_RESONANCE` (Positive Local-Resonance Demonstration):**
   - Qualification passes completely, **AND** all four pillars pass their strict Positive-LR thresholds in Section 5.2 beyond numerical uncertainty (P1 core participation + P1b subwavelength $\lambda_{t,\mathrm{solid}}/a > 4.0$ & $\lambda_{t,\mathrm{eff}}/a > 2.5$ + P2a local-control match + P2b perturbation agreement **and** discrimination against the dispersive neighbor + P3 resolved avoided crossing or flat resonator branch + P4 frozen-checker indexed-gap agreement):
     - **`SUPPORTS_LOCAL_RESONANCE (unconditional default checker)`** if Schedule A (`20,30,40`) passes all 5 P4 criteria;
     - **`SUPPORTS_LOCAL_RESONANCE_FINER_SCHEDULE_ONLY`** if Schedule A (`20,30,40`) is unresolved (`undetermined`/`partial`) while Schedule B (`30,40,60`, the manuscript's Case 2 schedule) passes all 5 P4 criteria (explicitly disclosing that default settings leave the upper edge unresolved).

3. **`PARTIAL_MIXED_OR_NONDISCRIMINATING` (Valid Partial Scientific Outcome — Does Not Claim Pure Local Resonance):**
   - Qualification passes completely, no Contradiction criterion triggers, and lower-edge modes exhibit genuine core-mass / ligament-spring mechanics ($\eta_{T,\mathrm{core}} \ge 0.20$ and $f_{V,\mathrm{lig}} \ge 0.35$), **BUT** one or more strict Positive-LR requirements falls in the Mixed / Ambiguous / Non-Discriminating zone of Section 5.2. Report **every** active sub-label simultaneously:
     - `MIXED_COUPLED_LR_BRAGG`: effective-lattice wavelength sits at the Bragg scale ($\lambda_{t,\mathrm{eff}}/a \le 2.5$), OR strong inter-cell dispersion ($\beta > 0.25$) / zone-boundary coupled-core opening without a flat subwavelength hybridization plateau, OR $|\delta_{\mathrm{loc}}| > 0.25$, OR upper gap edge is a ligament-localized / core-deformation mode rather than a core-coupled reopening;
     - `NON_DISCRIMINATING_CONTROL`: $+10\%$ ligament perturbation shifts the local control and the dispersive acoustic neighbor by indistinguishable amounts ($|\Delta_{\mathrm{pert}}^{\mathrm{loc}} - \Delta_{\mathrm{pert}}^{\mathrm{disp}}| \le \max(0.03,\; 2 u_{\Delta,\mathrm{diff}})$) or fails to match the local control more closely than the dispersive neighbor;
     - `CHECKER_UNRESOLVED_AT_DEFAULT` (paired with `CHECKER_RESOLVED_AT_FINER_30_40_60` if Schedule B passes) or `CHECKER_UNRESOLVED_BOTH` (if neither Schedule A nor Schedule B certifies both edges).

4. **`CONTRADICTS_LOCAL_RESONANCE`:**
   - Qualification passes completely, **AND** any of the following holds beyond numerical uncertainty:
     - Lower gap edge fails basic core-resonator mechanics ($\eta_{T,\mathrm{core}} < 0.20$ OR $f_{V,\mathrm{lig}} < 0.35$ OR $\lambda_{t,\mathrm{solid}}/a \le 2.0$); **OR**
     - Matched core-dominated local-control mode overlap is $O_{M_0} < 0.50$; **OR**
     - Tracked lower-edge perturbation shift has the opposite sign from $\Delta_{\mathrm{pert}}^{\mathrm{loc}}$ beyond $3 u_\Delta$; **OR**
     - Frozen T22 checker disagrees with T07 on `below_band != 6` or produces a resolved guarded endpoint breaching T07's reference gap beyond $u_{\mathrm{ref}}$.

---

## 8. Planned Outputs (Generated Only After Plan Freeze)

Once this plan's hash is frozen, T19 execution will write solely inside `work/tasks/T19/`:
- Scripts: `t19_core.py`, `run_t19_stage.py`, `compile_t19.py`;
- Atomic checkpoints & modal fields: `tasks/T19/checkpoints/{geom,local_control,nom_bloch,pert10_bloch,checker}/`;
- Master compiled results & summary: `tasks/T19/t19_results.json`, `tasks/T19/t19_summary.md`;
- Figure-ready data tables for T13 (`figure_files` left empty in T19): `tasks/T19/figure_data/{pa12_tracked_branches_nom.csv, pa12_tracked_branches_pert10.csv, pa12_local_control_comparison.csv, pa12_perturbation_summary.csv, pa12_frozen_checker_comparison.csv}`;
- Writer handoff (plain engineering language, zero prohibited lab-report metadata): `tasks/T19/FOR_WRITER.md`.
