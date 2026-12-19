# T18 Confirmatory Analysis Plan: Independent Exact-Geometry Curved BCC Reference

**Task ID:** T18 (Confirmatory Study — Frozen Prior to Reading Any Confirmatory Outcome)  
**Serves:** R1.5 (primary); supports figure-data handoff to T13 (with `figure_files` left empty in T18). Optional Schwarz P curved modeling remains strictly outside the required scope.  
**Upstream Qualified Dependencies:** T17 (`T17_QUALIFIED_BCC_CURVED_Q2_THREE_LEVEL_PATH`, all 5 pre-specified gates `C1`–`C5` passed; strictly self-similar 3-level ladder `L1_s1 -> L2_s2 -> L3_s3` directly qualified) and T15 (`QUALIFIED`, all 7 pre-specified gates `S1`–`S7` passed).  
**Working Directory:** `work/tasks/T18/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, `revision/`, and upstream task folders `tasks/T01/`, `tasks/T15/`, `tasks/T17/` are strictly read-only).  
**Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment, `-B` bytecode disabled, CPU-only Intel MKL PARDISO `mtype=-2` tight LDL$^T$ and `mtype=2` SPD Cholesky, `MKL_CBWR=AUTO,STRICT`, `MKL_NUM_THREADS=16`, `0.0 MiB` process GPU VRAM, zero LLM calls).

---

## 1. Research Questions and Scope Boundaries

This confirmatory study computes an independent, analytic-domain curved quadratic ($Q_2$) finite-element elastic Bloch reference for the rounded-node body-centered cubic (BCC) strut lattice unit cell ($R = 0.27$, $r = 0.06$, $\nu_s = 0.342$, Ti-6Al-4V preset, original released cell size $a = 6\text{ mm}$) and grades the archived AMM finite-cell voxel predictions, archived claims, and guarded band-gap safe interval against it. It addresses three primary questions:

1. **Q1 — Independent Curved-$Q_2$ Reference and Indexed Same-$\mathbf{k}$ Net Differences (R1.5):** Across three strictly self-similar curved isoparametric triquadratic (`MeshHex2`) meshes with strictly increasing local strut and curved-boundary resolution built directly from the exact analytic sphere and capped-cylinder equations (zero shared-voxel geometry, zero STL stand-ins), what are the qualified indexed frequencies of gap-bounding bands 12 and 13 (`below_band = 12`) across the archived 37-point checker wave-vector set, the $M$–$R$ leg, and a frozen independent interior multistart search carrying competing edge sites across levels—and what are the exact **net differences** (combining geometric representation, element formulation/order, and mesh discretization) against matched AMM `hex8i` finite-cell voxel solves ($n = 20, 30, 40$)?
2. **Q2 — Archived Claim and Guarded Safe-Interval Soundness Under Separately Quantified Uncertainties (R1.5):** Saving **mesh** ($u_{\mathrm{mesh}}$), **boundary** ($u_{\mathrm{bnd}}$), **solver** ($u_{\mathrm{sol}}$), and **sampling** ($u_{\mathrm{samp}}$) uncertainties separately and combining them into a conservative total reference uncertainty $u_{\mathrm{ref}}$, does the qualified curved-$Q_2$ reference band 12–13 gap $[e_{\mathrm{lo}}^{\mathrm{ref}}, e_{\mathrm{hi}}^{\mathrm{ref}}]$ contain:
   - (a) the **original archived nominal Ti-6Al-4V request claim** (`codex-C-r1-A15`, `dolfinx`, `v1b`): $[f_{\mathrm{lo}}, f_{\mathrm{hi}}] = [0.48873537983769566,\; 0.5585547198145093]$ ($[252.0000,\; 288.0000]\text{ kHz}$ at $a = 6\text{ mm}$),
   - (b) the **archived AMM guarded safe interval** (unchanged between the original E4 / `v1b` / `dolfinx` certificate and the released `v0.2.0` / T05 rules, since $2r = 0.12a = 4.80 \ge 3$ voxels at $n = 40$ and fitted orders $p_{\mathrm{lo}} = 0.750, p_{\mathrm{hi}} = 0.786 \in [0.25, 8]$): $[s_{\mathrm{lo}}, s_{\mathrm{hi}}] = [0.367719819208437,\; 0.6014606223017093]$ ($[189.6024,\; 310.1230]\text{ kHz}$ at $a = 6\text{ mm}$), and
   - (c) the **archived `v1b` marginal stress-test claim** (pressed directly inside the guarded safe interval): $[f_{\mathrm{lo}}^{\mathrm{marg}}, f_{\mathrm{hi}}^{\mathrm{marg}}] = [0.37005722723939405,\; 0.5991232142706648]$ ($[190.8076,\; 308.9178]\text{ kHz}$ at $a = 6\text{ mm}$)?
3. **Q3 — Brillouin-Zone Extremum Stability Across Meshes and Off-Path / $M$–$R$ / Near-$\Gamma$ Competitors (R1.5):** On the exact analytic curved BCC domain, do the global lower-gap (band 12 max) and upper-gap (band 13 min) sampled extrema remain at the archived checker extremizing site $\Gamma = (0, 0, 0)$, or do competing sites along $M$–$R$, inside the irreducible Brillouin zone (IBZ), or in a near-$\Gamma$ dome/trough overtake $\Gamma$ across mesh refinement?

### Binding Scope Boundaries
- **Net difference, never isolated voxel error:** Comparing AMM's `hex8i` finite-cell voxel model against T18's analytic-domain curved `MeshHex2` ($Q_2$) model measures a **net difference** combining geometric representation, element formulation/order, and mesh resolution. T18 never claims to isolate voxel-only geometric error from element-order effects.
- **Sampled Brillouin-zone extrema, not a continuous-zone proof:** Extrema over the union of the archived checker set, $M$–$R$ leg, frozen interior multistart search, and local verification stencils are rigorous discrete-sample bounds on qualified meshes, not a continuous-IBZ mathematical proof.
- **Disagreement is valid evidence:** Any disagreement between the qualified curved-$Q_2$ reference and an archived AMM guarded endpoint, claim, or extremizing wave vector is reported transparently as a primary scientific finding—never suppressed or patched post hoc.
- **Unqualified cases remain incomplete:** If any curved mesh level, periodic pairing check, T15 residual/inertia/bracket gate, or uncertainty-adequacy check fails, the affected result is marked strictly **`unqualified / incomplete`** and never replaced with a shared-voxel or STL surrogate.
- **Schwarz P excluded:** Optional Schwarz P curved-geometry validation stays strictly outside T18's required scope.
- **Static targets noted for completeness only:** The original E4 request also specified $\phi \le 0.21$ and $C_{44} = G \ge 464\text{ MPa}$ ($0.0040773286\,E_s$). T18 is scoped to the elastic Bloch band-gap comparison (while verifying exact analytic volume fraction $V_{\mathrm{exact}} = 0.195002243342 \le 0.21$).

---

## 2. Data, Splits, Roles, and Sealed Confirmatory Data

### 2.1 Development / Archived Reference Inputs (Read-Only, Already Inspected)

The following immutable files from the parent repository and completed upstream subgates were inspected **solely** to freeze exact geometry parameters, original material constants and request, archived claims and guarded safe interval, archived checker wave vectors, and T17/T15 qualification and resource baselines:

- `C:/AI/AgenticMetamaterials/amm/units.py` — Ti-6Al-4V LPBF datasheet constants (`E = 113.8e9 Pa`, `nu = 0.342`, `rho = 4430.0 kg/m^3`).
- `C:/AI/AgenticMetamaterials/amm/bloch.py` — exact `SC_PATH`, `kpath(4)`, `ibz_interior(10, seed=0)`, `to_ibz`, and released `_edge_guard` / `gap_convergence` definitions.
- `C:/AI/AgenticMetamaterials/results/bench/e4/jobs/codex-C-r1-A15/{prompt.txt, run.json, session/certificates/feceec63a345ee84_8306e070463fa197.json}` — original E4 Ti-6Al-4V request ($252\text{--}288\text{ kHz}$, $C_{44} \ge 464\text{ MPa}$, $\phi \le 0.21$), released unit-cell size ($a = 6\text{ mm}$), archived default-resolution ($n = 20, 30, 40$) BCC certificate, archived 6 adversarial wave vectors, and guarded safe interval.
- `C:/AI/AgenticMetamaterials/results/verification/dolfinx/{inputs/strut_bcc_R0.27_r0.06_nu0.342.json, strut_bcc_R0.27_r0.06_nu0.342.json}` — archived 37-point checker $k$-set and historical shared-voxel DOLFINx $Q_2$ FCM context (context only; never a target or substitute for analytic curved-$Q_2$).
- `C:/AI/AgenticMetamaterials/results/verification/v1b/{cells.json, compare_strut_bcc_R0.27_r0.06_nu0.342.json, strut_bcc_R0.27_r0.06_nu0.342_amm.json, strut_bcc_R0.27_r0.06_nu0.342_amm_marginal.json}` — archived `v1b` nominal and marginal stress-test claims and historical shared-voxel $Q_2$ FCM context.
- `work/tasks/T05/outputs/certificate_impact_inventory.csv` — confirmation that the archived BCC cell (`2r = 0.12a = 4.80` voxels at $n = 40$) has zero feature-rule flip and retains its identical certified safe interval under the released `v0.2.0` / T05 rules.
- `work/tasks/T17/{gate_protocol.json, gate_record.json, gate_summary.md, bcc_mesh.py, run_t17_gate.py}` — T17 qualified curved `MeshHex2` geometry family, closed-form exact volume/area/intersection formulas, periodic pairing verification across all 7 wrap classes and half-cell shift, and measured resource scaling anchors (`L1_s1`, `L_mid`, `L2_s2`, `L3_compact`, `L3_s3`) at T17's three qualification checkpoints ($\Gamma$, $R$, and $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$) only.
- `work/tasks/T15/{gate_protocol.json, gate_record.json, gate_summary.md, t15_solvers.py}` — T15 qualified standalone eigensolver, tight MKL PARDISO `mtype=-2` / `mtype=2` configuration, exact Sylvester inertia completeness checks, closed-cluster top extension, and Weyl/Parlett block $M^{-1}$-norm bracketing engine (already qualified on near-$\Gamma$ BCC pencils).

### 2.2 Frozen Input Specification and Archived Baselines

| Parameter / Archived Quantity | Exact Frozen Value | Physical Value ($a = 6\text{ mm}$) / Source |
|---|---|---|
| Cell family / kind | `struts` / `bcc` | Rounded-node BCC lattice (`A15`, `dolfinx`, `v1b`, `T17`) |
| Geometric parameters | $R = 0.27$, $r = 0.06$ (strut diameter $2r = 0.12a$) | Node radius $1.62\text{ mm}$, strut radius $0.36\text{ mm}$, strut diameter $0.72\text{ mm}$ ($4.80$ voxels at $n=40$) |
| Analytic geometry (closed-form) | $V_{\mathrm{exact}} = 0.195002243342074$, $A_{\mathrm{free,exact}} = 2.67292109061311$, $A_{\mathrm{per,exact}} = 1.3741326266801757$ | $s_{\mathrm{int}} = 0.263248931622$, $L_{\mathrm{exposed}} = 0.339527540541$, all intersections disjoint (`T17`) |
| Original material (Ti-6Al-4V) | $E_s = 113.8 \times 10^9\text{ Pa}$, $\nu_s = 0.342$, $\rho_s = 4430.0\text{ kg/m}^3$ | $c_t = 3093.698681077929\text{ m/s}$, scale $c_t / a = 515.616446846322\text{ kHz}/f^*$ |
| Original nominal gap claim (`below_band = 12`) | $[f_{\mathrm{lo}}, f_{\mathrm{hi}}] = [0.48873537983769566,\; 0.5585547198145093]$ | $[252.0000,\; 288.0000]\text{ kHz}$ (`codex-C-r1-A15`, `dolfinx`, `v1b`) |
| Archived `v1b` marginal stress-test claim | $[f_{\mathrm{lo}}^{\mathrm{marg}}, f_{\mathrm{hi}}^{\mathrm{marg}}] = [0.37005722723939405,\; 0.5991232142706648]$ | $[190.8076,\; 308.9178]\text{ kHz}$ (`v1b/compare_strut_bcc...json`) |
| Archived AMM `hex8i` raw edges ($n = 20, 30, 40$, both at $\Gamma$) | $n=20$: $[0.36311432408574884,\; 0.827410195436739]$<br>$n=30$: $[0.35674801882095836,\; 0.7988561644605978]$<br>$n=40$: $[0.35327104720849467,\; 0.7834607707687782]$ | $n=20$: $[187.2277,\; 426.6263]\text{ kHz}$<br>$n=30$: $[183.9451,\; 411.9034]\text{ kHz}$<br>$n=40$: $[182.1524,\; 403.9653]\text{ kHz}$ |
| Archived AMM `n=30` grid-phase edges (phases `0, 0.25, 0.5`) | `[0.3567480188, 0.7988561645]`, `[0.3560627616, 0.7950814200]`, `[0.3547840040, 0.7920833296]` | Phase spreads: `0.001964` (lo), `0.006773` (hi) |
| Archived AMM guarded safe interval (original & released/T05 identical) | $[s_{\mathrm{lo}}, s_{\mathrm{hi}}] = [0.367719819208437,\; 0.6014606223017093]$ | $[189.6024,\; 310.1230]\text{ kHz}$ ($p_{\mathrm{lo}} = 0.7495$, $p_{\mathrm{hi}} = 0.7861$, `certified`) |
| Archived 37-point checker $k$-set ($K_{37}$) | 21-pt `kpath(4)` (19 unique) + 10-pt `ibz_interior(10, seed=0)` (10 unique) + 6 archived `adversarial.ks` (4 unique: `[0.0099,0.0066,0.0033]` $\times 2$, `[0.0062,0,0]`, `[0.0141,0,0]` $\times 2$, `[0.0031,0,0]`) | 37 entries, **33** unique IBZ wave vectors (`dolfinx/inputs/...json`, `A15` cert) |
| Historical shared-voxel DOLFINx $Q_2$ FCM (context only, NOT T18 reference) | $n=16$: $[0.353332, 0.786249]$; $n=20$: $[0.351870, 0.781487]$; $n=30$: $[0.349745, 0.771174]$ (all at $\Gamma$) | $n=30$: $[180.3342,\; 397.6302]\text{ kHz}$ (shared voxel domain) |

### 2.3 Sealed Confirmatory Data (Strictly Uncomputed Until Plan Freeze)

No T18 scripts have been written and no T18 Bloch solves have been executed prior to freezing this plan. All of the following confirmatory outcomes remain strictly sealed until this file's hash is recorded by the pipeline:

1. All curved-$Q_2$ BCC Bloch solves at $X = (\pi, 0, 0)$, $M = (\pi, \pi, 0)$, along the 21-point symmetry path, along the $M$–$R$ leg, at the 10 interior and 4 unique near-$\Gamma$ archived adversarial checker points, across the entire frozen interior multistart extremum search, and across the local verification stencils on `L1_s1`, `L2_s2`, and `L3_s3` (plus $\Gamma$, $X$, $M$, $R$ on `L3_s3`, since T17 probed only `K_gen` on `L3_s3`).
2. All T15 full-certification indexed cluster brackets (`certify_indexed_brackets`: tight MKL PARDISO `mtype=-2` `piv_eps=13/14`, `mtype=2` SPD Cholesky mass solves with second-backsolve $M^{-1}$-norm error bound, closed-cluster top extension, and two-sided Sylvester inertia counts around every eigenvalue cluster) on BCC curved-$Q_2$ pencils.
3. All boundary-perturbation sensitivity solves ($R \pm 10^{-3}$, $r \pm 10^{-3}$ on `L1_s1` and `L2_s2`) and fixed-boundary interior-radial decomposition solves (`L_mid` at Level 2 and `L3_compact` at Level 3) at the winning extremizing wave vector(s).
4. All discrete $O_h$ symmetry verification solves on `L1_s1` and independent alternate-solver / ARPACK cross-checks on `L1_s1` and `L2_s2` extremizing wave vectors.
5. All matched AMM `hex8i` same-$\mathbf{k}$ Bloch solves at $n \in \{20, 30, 40\}$ across the full checker + $M$–$R$ + carried competing-site wave-vector set (plus $n = 30$ grid-phase reproduction).
6. All separately quantified mesh, boundary, solver, and sampling uncertainty estimates, all AMM-vs-curved-$Q_2$ net differences, all nominal/marginal claim and guarded-interval margins, and all figure-data CSV tables for T13.

---

## 3. Curved-$Q_2$ Mesh Hierarchy and Frozen Wave-Vector Protocol

### 3.1 Three-Level Strictly Self-Similar Curved Quadratic Mesh Ladder (Local Strut & Curved-Boundary Refinement)

Every curved mesh is generated directly from the exact analytic 9-sphere and 4-capped-cylinder equations via `tasks/T17/bcc_mesh.py` (`skfem.MeshHex2`, `ElementHex2`, fifth-order Gaussian volume quadrature `intorder=5`, 312-block $O_h$- and BCC-inversion-symmetric multi-block topology; zero voxel or STL input):

| Role / Level | Tuple `(m_c,m_r,m_in,m_ax)` | Elements | $N_{\mathrm{red}}$ | Trans Strut Hexes (Q2 Nodes) | Circ Arcs | Full-Strut Axial Jacket Hexes | $\max h_{\mathrm{strut,trans}}$ | $\max h_{\mathrm{sph}}$ | Min Scaled Jac | Vol Rel Err | Max Int Err (Sph / Cyl) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Primary L1 (`L1_s1`) | `(1,1,1,1)` | 312 | 8,670 | 4 (9) | 6 | 2 | 0.03060 | 0.20665 | 0.7047 | `8.974e-4` | `2.699e-4` (`2.70e-4` / `1.24e-4`) |
| Primary L2 (`L2_s2`) | `(2,2,2,2)` | 2,496 | 64,590 | 8 (17) | 12 | 4 | 0.01530 | 0.10535 | 0.6767 | `5.620e-5` | `3.397e-5` (`3.40e-5` / `8.03e-6`) |
| Primary L3 (`L3_s3`, T17 C5-selected) | `(3,3,3,3)` | 8,424 | 212,670 | 12 (25) | 18 | 6 | 0.01020 | 0.07048 | 0.6664 | `1.112e-5` | `1.089e-5` (`1.09e-5` / `1.60e-6`) |
| Fixed-boundary radial anchor L2 (`L_mid`) | `(2,1,2,2)` | 1,728 | 46,230 | 6 (13) | 12 | 4 | 0.03060 | 0.10535 | 0.6797 | `5.620e-5` | `3.397e-5` (`3.40e-5` / `8.03e-6`) |
| Fixed-boundary radial anchor / fallback L3 (`L3_compact`) | `(3,2,3,3)` | 6,696 | 171,270 | 10 (21) | 18 | 6 | 0.01530 | 0.07048 | 0.6697 | `1.112e-5` | `1.089e-5` (`1.09e-5` / `1.60e-6`) |

- **Primary three-level ladder across all carried competitors:** `L1_s1 (1,1,1,1) -> L2_s2 (2,2,2,2) -> L3_s3 (3,3,3,3)` (the T17 C5-qualified strictly self-similar ladder, scaling every geometric spacing strictly as $h \propto (1, 1/2, 1/3)$, strictly refining transverse strut hexes `4 -> 8 -> 12`, Q2 nodes `9 -> 17 -> 25`, circumferential arcs `6 -> 12 -> 18`, and exposed full-strut axial jacket hexes `2 -> 4 -> 6`, while reducing volume error at $O(h^4)$ from `8.974e-4` to `1.112e-5`, free-surface area error from `5.479e-4` to `7.083e-6`, and max curved-interface error from `2.699e-4` to `1.089e-5`).
- **Fixed-boundary interior-radial anchors (`L_mid` and `L3_compact`):** Evaluated strictly at the winning extremizing wave vector(s) $\{\mathbf{k}_{12}^*, \mathbf{k}_{13}^*\}$ (1–2 points each) to directly measure pure radial-interior strut discretization shifts ($\Delta_{\mathrm{rad}, L2} = e^{(L2_{s2})} - e^{(L_{\mathrm{mid}})}$, $\Delta_{\mathrm{rad}, L3} = e^{(L3_{s3})} - e^{(L3_{\mathrm{compact}})}$) while holding the curved boundary geometry identical (`L_mid` matches `L2_s2`'s boundary identically; `L3_compact` matches `L3_s3`'s boundary identically). `L3_compact` also serves as the predeclared fallback third level only if `L3_s3` trips a Section 6 hardware cap.
- **Per-level geometry, periodic-pairing, and $O_h$ symmetry re-audit:** Every built mesh level must pass all T17 C1–C3 checks in-process (`all_intersections_clean_and_disjoint=True`, `watertight_ok=True`, `max_shared_q2_node_mismatch <= 1e-11`, `same_sign_everywhere=True`, `scaled_jacobian_min >= 0.50`, `unmatched_slaves=0`, `ambiguous_slaves=0`, `slave_to_slave_count=0`, `max_pairing_distance <= 1e-10`, `boundary_bijection_ok=True`, all 7 periodic wrap classes active on canonical meshes, `max_phase_entry_err <= 1e-14`), plus discrete $O_h$ Bloch symmetry verification on `L1_s1` at $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$ across axis permutation $(0.21, 0.37, 0.13)$, mirror $(-0.37, 0.21, 0.13)$, and inversion $(-0.37, -0.21, -0.13)$ requiring $|\Delta f^*| \le 10^{-11}$ across bands 1–18.

### 3.2 Frozen Wave-Vector Sets and Multi-Mesh Carry-Forward Protocol

All wave vectors lie in the conventional simple-cubic IBZ $\mathcal{W} = \{\mathbf{k} \in \mathbb{R}^3 : 0 \le k_z \le k_y \le k_x \le \pi\}$ (deduplicated at Euclidean tolerance $10^{-12}\pi$ while preserving exact index mappings to every named subset):

1. **Stage A (`L1_s1` — Complete Checker Set, $M$–$R$ Leg, and Frozen Independent Interior Multistart Search):**
   - **Archived 37-point checker set ($K_{37}$):** 37 entries, **33** unique points (`kpath(4)` 19 unique + `ibz_interior(10, seed=0)` 10 unique + archived 6 `adversarial.ks` 4 unique near-$\Gamma$ points).
   - **$M$–$R$ leg ($K_{MR,\pi/8}$):** $\mathbf{k}/\pi = (1, 1, t)$ for $t \in \{0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875\}$ (**7** strictly new points; endpoints $M$ and $R$ already in $K_{21}$).
   - **Frozen interior & face exploration seed set ($K_{\mathrm{seed}}$):**
     - All **13** strictly new points of the nested $\pi/4$ IBZ tetrahedron grid $W_4 = \{\frac{\pi}{4}(i,j,l) : 0 \le l \le j \le i \le 4\} \setminus (K_{21} \cup K_{MR,\pi/4})$, covering all interior and face midpoints at step $\pi/4$;
     - **24** deterministic interior points drawn once from `np.random.default_rng(202618).uniform(0.0, np.pi, size=(24, 3))` sorted descending per row into $\mathcal{W}$;
     - T17 qualification anchor $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$ (**1** point).
     - Combined initial exploration set $K_{\mathrm{init}} = K_{37} \cup K_{MR,\pi/8} \cup K_{\mathrm{seed}}$: **78** unique wave vectors.
   - **Frozen multistart local pattern search on `L1_s1` ($K_{\mathrm{ms}}$):**
     - From $K_{\mathrm{init}}$, greedily select the **top 3** distinct starting seeds for maximizing band 12 ($f_{12}$) and the **top 3** distinct starting seeds for minimizing band 13 ($f_{13}$), enforcing minimum pairwise Euclidean separation $\|\mathbf{k}_a - \mathbf{k}_b\|_2 / \pi \ge 0.10$ so competing basins (vertices, edges, faces, interior) are independently explored.
     - From each selected start, run **3** deterministic rounds of pattern search with halving step sizes $\Delta \in \{0.08\pi, 0.04\pi, 0.02\pi\}$ along the **14** frozen unit directions (6 coordinate axes $\pm \mathbf{e}_x, \pm \mathbf{e}_y, \pm \mathbf{e}_z$ and 8 body diagonals $(\pm 1, \pm 1, \pm 1)/\sqrt{3}$), projecting each trial point into $\mathcal{W}$ via `to_ibz` and skipping any trial point within $10^{-5}\pi$ of an already evaluated point in $K_{\mathrm{init}} \cup K_{\mathrm{ms}}$. At each round, advance the start to the strict best improving neighbor if any improves $f_{12}$ (lower edge) or $f_{13}$ (upper edge).
     - Record all multistart trajectories, the final-round inward improvement $\Delta_{\mathrm{ms,last}, b}$ ($b \in \{12, 13\}$), and all competing local extrema.

2. **Stage B (`L2_s2` — Full Checker Set, $M$–$R$ Leg, Carried Competitors, Local Verification Stencil, and Boundary-Sensitivity Probes):**
   - Evaluate on `L2_s2`:
     1. All **33** unique points of $K_{37}$ (giving complete 100% same-$\mathbf{k}$ coverage of the archived checker set on both `L1_s1` and `L2_s2`);
     2. All **3** interior $\pi/4$ points of $M$–$R$ ($t \in \{0.25, 0.50, 0.75\}$), plus the best `L1_s1` $M$–$R$ point for each band if on a $\pi/8$ half-step;
     3. T17 anchor $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$;
     4. **Carried competing edge sites from `L1_s1` ($K_{\mathrm{carry,L1}}$):** greedily select from $K_{\mathrm{init}} \cup K_{\mathrm{ms}}$ the top **5** distinct band-12 maximizers and top **5** distinct band-13 minimizers (minimum pairwise separation $0.05\pi$), plus up to 2 additional distinct points within $2\%$ of the `L1_s1` band-12 max or band-13 min (capped at 12 strictly new carried points beyond $K_{37} \cup K_{MR,\pi/4} \cup \{K_{\mathrm{gen}}\}$).
   - **Frozen local verification stencil on `L2_s2` (for sampling uncertainty $u_{\mathrm{samp}}$):**
     - Executed around each `L2_s2` winning extremizer $\mathbf{k}_b^{*(L2)}$ ($b \in \{12, 13\}$, deduplicated if shared):
       - If $\mathbf{k}_b^{*(L2)} = \Gamma$ (or $\|\mathbf{k}_b^{*(L2)}\|_2 \le 0.02\pi$): evaluate along the 3 irreducible cubic symmetry rays $\mathbf{d}_1 = (1, 0, 0)$, $\mathbf{d}_2 = (1, 1, 0)/\sqrt{2}$, $\mathbf{d}_3 = (1, 1, 1)/\sqrt{3}$ from $\Gamma$ at two frozen radii $t_1 = 0.005\pi$ and $t_2 = 0.01\pi$ (**6** points total).
       - If $\mathbf{k}_b^{*(L2)}$ lies away from $\Gamma$: evaluate along the 6 axial directions $\pm \mathbf{e}_x, \pm \mathbf{e}_y, \pm \mathbf{e}_z$ at step $\Delta_{\mathrm{ver}} = 0.01\pi$ (and at $0.005\pi$ along any inward-projecting rays if on an IBZ boundary face/edge/vertex), projected into $\mathcal{W}$ via `to_ibz` (at most 6–9 extra solves per distinct non-$\Gamma$ winner).
   - **Frozen analytic boundary-perturbation sensitivity probes (for boundary uncertainty $u_{\mathrm{bnd}}$):**
     - At the unique winning extremizer(s) $\{\mathbf{k}_{12}^{*(L2)}, \mathbf{k}_{13}^{*(L2)}\}$ on `L2_s2` (and cross-checked on `L1_s1`), evaluate 4 perturbed analytic-geometry meshes with symmetric finite-difference perturbations $\delta_R = 10^{-3}$ and $\delta_r = 10^{-3}$: $(R + \delta_R, r)$, $(R - \delta_R, r)$, $(R, r + \delta_r)$, $(R, r - \delta_r)$ (each verified clean and disjoint by `bcc_exact_geometry`).
   - **Fixed-boundary radial-interior anchor (`L_mid`):** Evaluate `L_mid = (2, 1, 2, 2)` at the unique winning extremizer(s) $\{\mathbf{k}_{12}^{*(L2)}, \mathbf{k}_{13}^{*(L2)}\}$.

3. **Stage C (`L3_s3` — Strictly Self-Similar Third Level on Mandatory Anchors & Carried Competitors + `L3_compact` Radial Anchor):**
   - Carry forward to `L3_s3 = (3, 3, 3, 3)` the union (deduplicated at $10^{-12}\pi$, **10–14** unique points):
     1. **4 mandatory IBZ vertices:** $\Gamma, X, M, R$;
     2. **3 mandatory edge midpoints:** $M$–$R$ midpoint $(1, 1, 0.5)\pi$, $X$–$M$ midpoint $(1, 0.5, 0)\pi$, and $\Gamma$–$X$ midpoint $(0.5, 0, 0)\pi$;
     3. **1 mandatory T17 anchor:** $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$;
     4. **1 mandatory archived near-$\Gamma$ adversarial anchor:** $\mathbf{k}_{\mathrm{adv,1}}/\pi = (0.0099, 0.0066, 0.0033)$ (testing near-$\Gamma$ dispersion and T15 cancellation brackets at Level 3);
     5. **Top 3 distinct band-12 maximizers from `L2_s2`** (minimum pairwise separation $0.05\pi$, explicitly including the `L2_s2` overall band-12 winner, best $M$–$R$ point, and best strictly off-path/interior competitor);
     6. **Top 3 distinct band-13 minimizers from `L2_s2`** (minimum pairwise separation $0.05\pi$, explicitly including the `L2_s2` overall band-13 winner, best $M$–$R$ point, and best strictly off-path/interior competitor).
   - If any carried runner-up overtakes the `L2_s2` winner on `L3_s3`, trigger the frozen `L2_s2` local verification stencil around that new winning wave vector before compiling $u_{\mathrm{samp}}$.
   - **Fixed-boundary radial-interior anchor (`L3_compact`):** Evaluate `L3_compact = (3, 2, 3, 3)` at the final `L3_s3` winning extremizer(s) $\{\mathbf{k}_{12}^{*(L3)}, \mathbf{k}_{13}^{*(L3)}\}$ (1–2 points) to isolate the Level-3 radial-interior shift $\Delta_{\mathrm{rad}, L3} = e^{(L3_{s3})} - e^{(L3_{\mathrm{compact}})}$ at identical curved boundary discretization.

4. **Stage D (Matched AMM `hex8i` Finite-Cell Voxel Same-$\mathbf{k}$ Reference Table):**
   - Using unmodified `amm.fem.CellMesh` + `amm.bloch.InertiaCounter` (`family='struts', kind='bcc', R=0.27, r=0.06, nu=0.342, phase=0.0`), evaluate indexed bands 12 and 13 (with exact Sylvester inertia counts at both the nominal claim $[0.4887353798, 0.5585547198]$ and marginal claim $[0.3700572272, 0.5991232143]$, zero perturbed pivots, tightened Lanczos `tol = 1e-10`, and Parlett $M^{-1}$-norm residuals):
     - At $n \in \{20, 30, 40\}$ across the complete union $K_{37} \cup K_{MR,\pi/8} \cup \{\text{all carried competing sites evaluated on } L2\text{ and }L3\}$ (verifying reproduction of archived E4 / `v1b` / `dolfinx` edges at $n = 20, 30, 40$ within $\le 10^{-7} f^*$);
     - At $n = 30$ across grid phases $\{0.0, 0.25, 0.5\}$ at the winning extremizer(s) to verify exact reproduction of archived `amm_phase_edges` and safe interval `[0.3677198192, 0.6014606223]`.

---

## 4. Independent Mode, Solver, and Bracketing Qualification (From T15 & T17)

1. **Primary Eigensolver (T17 Two-Shift Deflated Block Krylov Upgraded With T15 Tight PARDISO & Stopping Rule):**
   - Uses `PardisoHermitian2NTight` (`mtype=-2`, `pardisoinit`, `iparm(10)=13` for $K - \sigma M$ and `14` for $M$ inertia, `iparm(11)=1`, `iparm(13)=1`, `iparm(8)=2`) with `sigma_low = -0.25` (bands 1–12, `nev_low = 12`) and `sigma_gap = sigma(f* = 0.55)` (verifying exact Sylvester inertia `below == 12, odd == 0, n_perturbed == 0` at `sigma_gap`, deflating bands 1–12, and solving bands 13–18, `nev_hi = 6`), followed by full Rayleigh–Ritz polish on `[V1, V2]` and T15 automatic closed-cluster top extension (`cluster_rel_gap_tol = 1e-4`, `cluster_abs_gap_tol = 1e-9`) so no degenerate multiplet at the window top is ever split.
   - **Sequential factorization memory discipline:** On `L3_s3` and `L3_compact`, keep at most **one** MKL PARDISO factorization allocated in RAM at any instant (free the `sigma_low` factor before `sigma_gap`, free `sigma_gap` before `mtype=2` SPD Cholesky mass solves, and free `mtype=2` before cluster inertia shifts) so peak host RAM stays comfortably inside the T17 C5 cap.
   - **Explicit T15 per-mode stopping criterion (zero hidden stagnation exits; restart-cap hit fails qualification):**
     - Every non-rigid mode $i \in \{1, \dots, \text{nev}_{\text{closed}}\}$ satisfies normwise backward error $\mathrm{BE}_i \le 10^{-14}$ AND ($\mathrm{rel\_res\_K}_i \le 10^{-12}$ OR componentwise backward error $\mathrm{comp\_BE}_i \le 5 \times 10^{-15}$);
     - Every $\Gamma$ rigid mode satisfies $|\lambda_i| \le 10^{-11}$ (exact 3 rigid modes at $\Gamma$ with $f_4^* \ge 0.02$; exact 0 rigid modes at non-$\Gamma$ with `n_neg(sigma=0) == 0`).
2. **Full T15 Certified Indexed Bracketing (`certify_indexed_brackets`):**
   - Applied to **100%** of wave vectors evaluated on `L3_s3` and `L3_compact`, to all 4 IBZ vertices + `K_gen` + all carried competing sites + all winning extremizers on `L2_s2`, and to all 4 IBZ vertices + `K_gen` + all winning/carried sites on `L1_s1`:
     - Pre-symmetrization Hermitian raw asymmetry: $\mathrm{herm}(K) \le 10^{-13}$, $\mathrm{herm}(M) \le 10^{-13}$;
     - Strict $M$ SPD verification via tight `mtype=-2` (`piv_eps=14`) inertia (`n_neg = 0, odd = 0, n_perturbed = 0`);
     - Direct SPD Cholesky mass solves (`PardisoHermitian2NSPD`, `mtype=2, iparm(8)=2`) on $M Z = R$ plus second-backsolve error bound $M W = M Z - R$, requiring mass-solve relative residual $\le 10^{-11}$;
     - Two-sided Sylvester inertia counts around **every** cluster in $1 \dots \text{nev}_{\text{closed}}$ PLUS explicit inertia counts at BOTH the nominal claim endpoints $(f_{\mathrm{lo}}, f_{\mathrm{hi}})$ and the marginal claim endpoints $(f_{\mathrm{lo}}^{\mathrm{marg}}, f_{\mathrm{hi}}^{\mathrm{marg}})$: **zero mismatches, zero odd counts, zero perturbed pivots**;
     - Strict two-sided inertia containment of Weyl/Parlett block $M^{-1}$-norm brackets $[\lambda_i - \Delta\lambda_{\mathrm{cert}}, \lambda_i + \Delta\lambda_{\mathrm{cert}}]$, with $M$-orthogonality defect $\le 10^{-11}$ and certified relative frequency half-width $u_{\mathrm{sol}} / f^* = \Delta f_{\mathrm{cert}} / f^* \le 10^{-8}$ on both bounding bands 12 and 13 (and exact zero inside the $\Gamma$ rigid-mode bracket).
   - On non-extremal exploratory screening points (`L1_s1` search and non-extremal `L2_s2` interior points): still enforce Hermitian checks, Sylvester inertia counts at $\sigma_{\mathrm{neg}}/0$, at the nominal claim endpoints $(f_{\mathrm{lo}}, f_{\mathrm{hi}})$ (`below == 12, odd == 0, n_perturbed == 0`), and above band 13, plus full T15 per-mode residual convergence.
3. **Independent Cross-Solver Verification (T15 Gate S6):**
   - At the winning extremizer(s) $\{\mathbf{k}_{12}^*, \mathbf{k}_{13}^*\}$ and $K_{\mathrm{gen}}$ on `L1_s1` and `L2_s2`, run an independent single-shift block Krylov configuration (`sigma = -0.20`, independent seed `19`, `m_krylov_max = 8`)—plus genuinely separate single-vector `ARPACKShiftInvert` (`tol = 1e-13`, audited by Sylvester inertia) on `L1_s1`—requiring $|\Delta\lambda| \le 10^{-9}$ and optical $|\Delta f^*| / f^* \le 10^{-10}$.

---

## 5. Predeclared Endpoints, Separate Uncertainty Components, and Thresholds

### 5.1 Saved Primary Endpoints

1. **Geometry, Boundary, and Periodic Pairing Audit Table:** All metrics in Section 3.1 across `L1_s1`, `L2_s2`, `L3_s3`, `L_mid`, and `L3_compact`, plus $O_h$ discrete symmetry audit on `L1_s1`.
2. **Indexed Same-$\mathbf{k}$ Comparisons (Net Differences):** For every matched $\mathbf{k}$ across `L1_s1`, `L2_s2`, `L3_s3`, and AMM `hex8i` ($n = 20, 30, 40$), record $f_{12}^*(\mathbf{k}), f_{13}^*(\mathbf{k})$ (in $f^*$ and kHz), certified brackets, and signed/relative **net differences**:
   $$\Delta f_b^{\mathrm{net}}(\mathbf{k}) = f_b^{\mathrm{AMM},n}(\mathbf{k}) - f_b^{Q_2,\mathrm{finest}}(\mathbf{k}), \qquad \delta f_b^{\mathrm{net}}(\mathbf{k}) = \frac{\Delta f_b^{\mathrm{net}}(\mathbf{k})}{f_b^{Q_2,\mathrm{finest}}(\mathbf{k})}, \quad b \in \{12, 13\}.$$
3. **Sampled Lower and Upper Extrema Across Meshes and Wave-Vector Subsets:**
   - Per level $\ell \in \{\mathrm{L1\_s1}, \mathrm{L2\_s2}, \mathrm{L3\_s3}\}$: $e_{\mathrm{lo}}^{(\ell)} = \max_{\mathbf{k}} f_{12}^{(\ell)}(\mathbf{k})$ at $\mathbf{k}_{\mathrm{lo}}^{*(\ell)}/\pi$, $e_{\mathrm{hi}}^{(\ell)} = \min_{\mathbf{k}} f_{13}^{(\ell)}(\mathbf{k})$ at $\mathbf{k}_{\mathrm{hi}}^{*(\ell)}/\pi$, certified solver half-widths, and subset breakdown across $K_{21}$, $K_{25}$ ($+M$–$R$), $K_{37}$, and $K_{\mathrm{all}}$ (including frozen interior multistart search and local verification stencils).
4. **Separately Saved Uncertainty Budget Components ($u_{\mathrm{mesh}}$, $u_{\mathrm{bnd}}$, $u_{\mathrm{sol}}$, $u_{\mathrm{samp}}$) and Combined Conservative Reference Uncertainty ($u_{\mathrm{ref}}$):**
   For each bounding edge $b \in \{12, 13\}$ at its finest qualified curved-$Q_2$ edge $e_b^{\mathrm{finest}}$ (`L3_s3`, or `L3_compact` only if `L3_s3` trips a Section 6 hardware cap), compute and store **each of the four uncertainty components separately**:
   - **(a) Mesh discretization uncertainty ($u_{\mathrm{mesh}, b}$):**
     - From the strictly self-similar ladder `L1_s1 -> L2_s2 -> L3_s3` ($h \propto 1, 1/2, 1/3$): $\Delta_{12} = e^{(L2_{s2})} - e^{(L1_{s1})}$, $\Delta_{23} = e^{(L3_{s3})} - e^{(L2_{s2})}$, empirical order $p_{\mathrm{obs}}$ solving $\frac{(1/2)^p - (1/3)^p}{1^p - (1/2)^p} = \frac{\Delta_{23}}{\Delta_{12}}$ whenever strictly monotone with $\Delta_{23}/\Delta_{12} \in (0, 0.5)$.
     - If `L3_s3` is qualified AND monotone convergence holds with $p_{\mathrm{obs}} \in [1.0, 6.0]$: set $p_{\mathrm{eff}} = \min(p_{\mathrm{obs}}, 4.0)$ (capped at theoretical smooth $Q_2$ eigenvalue order 4), $r_{\mathrm{Rich}} = |\Delta_{23}| \frac{(1/3)^{p_{\mathrm{eff}}}}{(1/2)^{p_{\mathrm{eff}}} - (1/3)^{p_{\mathrm{eff}}}}$, and
       $$u_{\mathrm{mesh}, b} = \max\!\bigl(1.25\, r_{\mathrm{Rich}},\; |\Delta_{23}|\bigr).$$
     - Otherwise (non-monotone, $p_{\mathrm{obs}} < 1.0$, or fallback to non-self-similar `L3_compact`):
       $$u_{\mathrm{mesh}, b} = 2.0\, |\Delta_{23}|.$$
     - Also save companion diagnostics (never replacing directly computed `L3_s3` edges): Richardson point estimate $e_{\mathrm{Rich}, b}$ (when $p_{\mathrm{obs}} \in [1.0, 6.0]$) and fixed-boundary radial-interior shifts $\Delta_{\mathrm{rad}, L2} = e^{(L2_{s2})} - e^{(L_{\mathrm{mid}})}$ and $\Delta_{\mathrm{rad}, L3} = e^{(L3_{s3})} - e^{(L3_{\mathrm{compact}})}$.
   - **(b) Curved-boundary representation uncertainty ($u_{\mathrm{bnd}, b}$):**
     - Using the central finite-difference shape sensitivities $S_{R, b}, S_{r, b}$ measured on `L2_s2` at $\delta_R = \delta_r = 10^{-3}$ (cross-checked on `L1_s1`) and the measured worst-case pointwise surface discrepancies on the finest curved mesh ($\varepsilon_{\mathrm{sph}}^{(L3)} = 1.0891 \times 10^{-5}$, $\varepsilon_{\mathrm{cyl}}^{(L3)} = 1.5953 \times 10^{-6}$):
       $$u_{\mathrm{bnd}, b} = |S_{R, b}|\,\varepsilon_{\mathrm{sph}}^{(L3)} + |S_{r, b}|\,\varepsilon_{\mathrm{cyl}}^{(L3)},$$
       saved alongside all geometric boundary discrepancy metrics ($\varepsilon_V, \varepsilon_{A,\mathrm{free}}, \varepsilon_{A,\mathrm{per}}, \varepsilon_{\mathrm{sph}}, \varepsilon_{\mathrm{cyl}}, \varepsilon_{\mathrm{rms}}$) across all three levels.
   - **(c) Certified solver uncertainty ($u_{\mathrm{sol}, b}$):**
     - Exact T15 Weyl/Parlett block $M^{-1}$-norm certified frequency half-width $u_{\mathrm{sol}, b} = \Delta f_{\mathrm{cert}, b}^{\mathrm{finest}}$ at the winning extremizing wave vector on the finest qualified curved mesh.
   - **(d) Brillouin-zone $\mathbf{k}$-sampling uncertainty ($u_{\mathrm{samp}, b}$):**
     - From the frozen multistart final-round improvement $\Delta_{\mathrm{ms,last}, b}$ (`L1_s1`, $\Delta = 0.04\pi \to 0.02\pi$), any inward improvement $\Delta_{\mathrm{ver,inward}, b}$ found by the frozen `L2_s2` local verification stencil, the maximum 1D quadratic-fit overshoot $\max_d \delta_{q,d}$ across all local verification rays/axes on `L2_s2` (fitting $q_d(t) = f_b(\mathbf{k}_b^*) + a_d t + c_d t^2$ through $(0, 0.005\pi, 0.01\pi)$ along each ray at $\Gamma$, or $(-\Delta_{\mathrm{ver}}, 0, +\Delta_{\mathrm{ver}})$ along each interior axis, and taking $\delta_{q,d} = 0$ whenever strictly outward-monotone), and any cross-level rank-reversal inward shift $\Delta_{\mathrm{carry\_rank}, b}$ between `L2_s2` and `L3_s3`:
       $$u_{\mathrm{samp}, b} = \max\!\Bigl(\Delta_{\mathrm{ms,last}, b},\; \Delta_{\mathrm{ver,inward}, b},\; \max_d \delta_{q,d},\; \Delta_{\mathrm{carry\_rank}, b}\Bigr),$$
       saved alongside explicit sampling diagnostics (`delta_subset_K37_to_Kall`, `delta_MR_vs_K37`, local stencil variation at $t_1 = 0.005\pi$, and distinct runner-up gap on `L3_s3`).
   - **(e) Combined conservative total reference uncertainty ($u_{\mathrm{ref}, b}$):**
     $$u_{\mathrm{ref}, b} = u_{\mathrm{mesh}, b} + u_{\mathrm{bnd}, b} + u_{\mathrm{sol}, b} + u_{\mathrm{samp}, b}, \qquad I_b^{\mathrm{ref}} = [e_b^{\mathrm{finest}} - u_{\mathrm{ref}, b},\; e_b^{\mathrm{finest}} + u_{\mathrm{ref}, b}].$$
     *(Note: Because $u_{\mathrm{mesh}, b}$ from `L1_s1 -> L2_s2 -> L3_s3` already captures coupled mesh+boundary convergence, adding $u_{\mathrm{bnd}, b}$ linearly is strictly conservative and prevents any under-estimation.)*
5. **Claim and Guarded Safe-Interval Containment Margins (Both $f^*$ and kHz at $a = 6\text{ mm}$):**
   - For the nominal claim $[0.4887353798, 0.5585547198]$, the marginal claim $[0.3700572272, 0.5991232143]$, and the archived guarded safe interval $[0.3677198192, 0.6014606223]$, compute signed containment margins (positive = conservative / inside reference gap):
     $$m_{\mathrm{lo}} = t_{\mathrm{lo}} - e_{\mathrm{lo}}^{\mathrm{finest}}, \qquad m_{\mathrm{hi}} = e_{\mathrm{hi}}^{\mathrm{finest}} - t_{\mathrm{hi}},$$
     reported in $f^*$, kHz, relative %, and multiples of $u_{\mathrm{ref}}$ ($m / u_{\mathrm{ref}}$), together with worst-case uncertainty-inclusive margins $m^{\mathrm{worst}} = m - u_{\mathrm{ref}}$.
6. **Figure Data Handoff for T13 (`tasks/T18/figure_data/`, with `figure_files` left empty):**
   - Save clean CSV tables (`bcc_dispersion_path.csv`, `bcc_mesh_convergence.csv`, `bcc_same_k_net_diffs.csv`, `bcc_uncertainty_budget.csv`, `bcc_guarded_interval_comparison.csv`) for downstream plotting in T13.

### 5.2 Adequacy-of-Uncertainty Thresholds (Predeclared)

- **Solver bracket adequacy:** $u_{\mathrm{sol}} / f^* \le 10^{-8}$ on both bands 12 and 13 at all certified `L2_s2` and `L3_s3` extremizing wave vectors, AND $u_{\mathrm{sol}} \le 0.01\, u_{\mathrm{mesh}}$.
- **Boundary-discrepancy adequacy:** Strictly decreasing volume, free-surface area, periodic-face area, and max/RMS curved-interface discrepancies across `L1_s1 -> L2_s2 -> L3_s3`, AND $u_{\mathrm{bnd}} / e^{\mathrm{finest}} \le 0.005$ ($0.5\%$ relative) on both bounding edges.
- **Reference-precision adequacy floor:** $u_{\mathrm{ref}} / e^{\mathrm{finest}} \le 0.03$ ($3\%$ relative total uncertainty on both bounding edges) AND strictly shrinking refinement step $|\Delta_{23}| < |\Delta_{12}|$.
- **Directional margin resolution:** A containment or violation verdict against any target endpoint $t$ (claim bound or guarded safe edge) is declared **resolved** if and only if $|m| > u_{\mathrm{ref}}$; if $|m| \le u_{\mathrm{ref}}$, that specific edge comparison is declared **`inconclusive_within_reference_uncertainty`**.

---

## 6. Execution Plan, Resource Forecast, Checkpointing, and Stopping Rule

### 6.1 Pre-Outcome Resource Forecast (From T17 Measured Anchors Only)

| Stage | Mesh / Model | Unique $\mathbf{k}$ | T17 Measured Rate | Forecasted Wall Time | Forecasted Peak Host RAM | Process VRAM |
|---|---|---:|---:|---:|---:|---:|
| 1 | Geometry, periodic pairing & $O_h$ symmetry audit (`L1`–`L3`) | 4 | — | ~0.05 h | < 2 GiB | `0.0 MiB` |
| 2 | `L1_s1` (`N_red = 8,670`): $K_{\mathrm{init}} + K_{\mathrm{ms}}$ + T15 cert + bnd-sens + alt/ARPACK | ~200 | ~8–10 s/k | ~0.55 h | ~0.9 GiB | `0.0 MiB` |
| 3 | `L2_s2` (`N_red = 64,590`): $K_{37} + K_{MR} + K_{\mathrm{carry}}$ + local stencil + bnd-sens + `L_mid` + T15 cert + alt | ~65 | ~75–95 s/k | ~1.70 h | ~5.8 GiB | `0.0 MiB` |
| 4 | `L3_s3` (`N_red = 212,670`): 9 anchors + carried competitors + full T15 cert + `L3_compact` radial anchor | 12–16 | ~450–600 s/k | ~2.20 h | ~22.5 GiB | `0.0 MiB` |
| 5 | Matched AMM `hex8i` same-$\mathbf{k}$ ($n = 20, 30, 40$ + $n=30$ phases) | ~90 | 1–15 s/k | ~0.35 h | ~3.5 GiB | `0.0 MiB` |
| 6 | Compilation (`t18_results.json`, `t18_summary.md`, `figure_data/`, `FOR_WRITER.md`) | — | — | ~0.05 h | < 2 GiB | `0.0 MiB` |
| **Total** | — | — | — | **~4.9 h** | **$\le 23\text{ GiB}$** (cap $33.6\text{ GiB}$) | **`0.0 MiB`** |

### 6.2 Checkpointing and Hard Stopping Rule

- **Incremental Checkpointing (Binding):** Every solved `(level, k_id)` writes an atomic JSON checkpoint under `tasks/T18/checkpoints/<level>/<k_id>.json` immediately upon completion so no long compute run can lose partial progress.
- **Hard Resource and Runtime Caps:**
  - Host RAM cap: $\le 34{,}435.5\text{ MiB}$ ($50\%$ of T17 baseline available host RAM `68,870.93 MiB`, matching T17 C5).
  - Process GPU VRAM cap: `0.0 MiB` (CPU-only backend; zero GPU contexts).
  - Per-point timeout: `1,800 s` (`30 min`) on `L3_s3` (covering eigensolve + full T15 certification) and `1,500 s` (`25 min`) on `L3_compact`.
  - Total wall-clock cap: `14.0 h` (`50,400 s`, safely inside the 16-hour single-call limit).
- **Stopping Rule on Qualification Failure or Resource Limit:**
  1. If any geometry, periodic pairing, Hermitian/SPD, inertia, T15 residual/bracketing, or convergence check fails on a level or wave vector, record full failure diagnostics and mark the affected case **`unqualified / incomplete`**. Never relax tolerances post hoc and never substitute a shared-voxel or STL model.
  2. If `L3_s3` exceeds its host RAM, per-point timeout, or remaining-budget gate, terminate `L3_s3` cleanly, preserve all completed `L1_s1` and `L2_s2` results, and run the predeclared fallback third level `L3_compact = (3, 2, 3, 3)` (`N_red = 171,270`, identical `L3_s3` curved boundary accuracy) using the non-self-similar conservative formula $u_{\mathrm{mesh}} = 2.0\,|\Delta_{23}^{\mathrm{c}}|$.
  3. If neither `L3_s3` nor `L3_compact` completes its mandatory 4 vertices and winning extremizers under Section 4 gates, stop and mark T18 **`incomplete`** cleanly.

---

## 7. Decision Rules: Support, Contradiction, and Inconclusive

Every verdict below is evaluated independently once all runs complete. **No positive conclusion may be claimed unless the Qualification Prerequisite passes completely.**

### 7.1 Qualification Prerequisite (Applies to Every Verdict)

T18 is **qualified** if and only if ALL of the following hold:
1. All three curved-$Q_2$ levels (`L1_s1`, `L2_s2`, `L3_s3` — or `L3_compact` if the Section 6.2 fallback triggers) pass every T17 C1–C3 clean-intersection, watertightness, Jacobian ($\ge 0.50$), strictly increasing local strut and curved-boundary refinement, strictly decreasing volume/area/interface discrepancy, periodic pairing (`0` unmatched, `0` ambiguous, `0` slave-to-slave, max dist $\le 10^{-10}$, all 7 canonical wraps active, phase err $\le 10^{-14}$), and Hermitian/SPD check.
2. Every reported wave vector passes T15 qualification: exact 3 rigid modes at $\Gamma$ ($|\lambda| \le 10^{-11}$, $f_4^* \ge 0.02$) and 0 at non-$\Gamma$ (`n_neg(sigma=0) == 0`); `0` inertia mismatches, `0` odd counts, `0` perturbed pivots across every inertia shift; every non-rigid mode converges cleanly without hitting the restart cap ($\mathrm{BE} \le 10^{-14}$ and $\mathrm{rel\_res\_K} \le 10^{-12}$ or $\mathrm{comp\_BE} \le 5 \times 10^{-15}$); every certified extremizer has closed-cluster two-sided inertia containment, $M$-orthogonality defect $\le 10^{-11}$, and $u_{\mathrm{sol}} / f^* \le 10^{-8}$; and cross-solver checks on `L1_s1` and `L2_s2` agree within $|\Delta\lambda| \le 10^{-9}$ and optical $|\Delta f^*| / f^* \le 10^{-10}$.
3. Discrete $O_h$ symmetry holds on `L1_s1` within $|\Delta f^*| \le 10^{-11}$ across bands 1–18.
4. Uncertainty adequacy holds on both bounding edges: $u_{\mathrm{ref}} / e^{\mathrm{finest}} \le 0.03$, $u_{\mathrm{bnd}} / e^{\mathrm{finest}} \le 0.005$, $u_{\mathrm{sol}} \le 0.01\, u_{\mathrm{mesh}}$, and strictly shrinking refinement step $|\Delta_{23}| < |\Delta_{12}|$.

If any prerequisite fails, T18 is **`inconclusive / unqualified (incomplete)`**.

### 7.2 Original Nominal Request Claim Verdict ($[0.4887353798, 0.5585547198]$ / $[252.00, 288.00]\text{ kHz}$)

- **Supports nominal claim:** T18 is qualified; Sylvester inertia confirms `below == 12` (`odd == 0, n_perturbed == 0`) at both $f_{\mathrm{lo}}$ and $f_{\mathrm{hi}}$ across every evaluated wave vector on all three curved-$Q_2$ mesh levels; AND both margins clear total conservative reference uncertainty: $f_{\mathrm{lo}} > e_{\mathrm{lo}}^{\mathrm{finest}} + u_{\mathrm{ref,lo}}$ AND $f_{\mathrm{hi}} < e_{\mathrm{hi}}^{\mathrm{finest}} - u_{\mathrm{ref,hi}}$.
- **Contradicts nominal claim:** T18 is qualified AND any evaluated wave vector on the finest qualified curved mesh exhibits an inertia count failure (`below != 12`) at $f_{\mathrm{lo}}$ or $f_{\mathrm{hi}}$, OR $f_{\mathrm{lo}} < e_{\mathrm{lo}}^{\mathrm{finest}} - u_{\mathrm{ref,lo}}$, OR $f_{\mathrm{hi}} > e_{\mathrm{hi}}^{\mathrm{finest}} + u_{\mathrm{ref,hi}}$.
- **Inconclusive:** Qualification fails, OR either claim endpoint lies within $[e^{\mathrm{finest}} - u_{\mathrm{ref}},\; e^{\mathrm{finest}} + u_{\mathrm{ref}}]$.

### 7.3 Guarded Safe-Interval and Marginal Stress-Test Claim Verdicts (Evaluated Independently)

Evaluated independently for the archived guarded safe interval $[s_{\mathrm{lo}}, s_{\mathrm{hi}}] = [0.3677198192, 0.6014606223]$ ($[189.6024, 310.1230]\text{ kHz}$) and the archived `v1b` marginal stress-test claim $[0.3700572272, 0.5991232143]$ ($[190.8076, 308.9178]\text{ kHz}$):

- **Supports soundness:** T18 is qualified AND both endpoints lie strictly inside the curved-$Q_2$ reference gap beyond total reference uncertainty:
  $$t_{\mathrm{lo}} > e_{\mathrm{lo}}^{\mathrm{finest}} + u_{\mathrm{ref,lo}} \qquad\text{AND}\qquad t_{\mathrm{hi}} < e_{\mathrm{hi}}^{\mathrm{finest}} - u_{\mathrm{ref,hi}}.$$
- **Contradicts soundness (disagreement — valid evidence):** T18 is qualified AND at least one endpoint lies outside the curved-$Q_2$ reference gap beyond total reference uncertainty:
  $$t_{\mathrm{lo}} < e_{\mathrm{lo}}^{\mathrm{finest}} - u_{\mathrm{ref,lo}} \qquad\text{OR}\qquad t_{\mathrm{hi}} > e_{\mathrm{hi}}^{\mathrm{finest}} + u_{\mathrm{ref,hi}}.$$
  Report the exact breach magnitude in $f^*$, kHz, relative %, and multiples of $u_{\mathrm{ref}}$, and attribute whether the disagreement arises from same-$\mathbf{k}$ net difference (at $\Gamma$) or from an off-$\Gamma$ / $M$–$R$ / interior extremum shift.
- **Inconclusive (edge-level):** Qualification fails, OR neither endpoint breaches beyond $u_{\mathrm{ref}}$, but at least one endpoint lies within $[e^{\mathrm{finest}} - u_{\mathrm{ref}},\; e^{\mathrm{finest}} + u_{\mathrm{ref}}]$.

### 7.4 Brillouin-Zone Extremum Stability Verdict (R1.5)

- **Supports $\Gamma$-extremum stability:** On the finest qualified curved-$Q_2$ mesh (and local verification stencils), neither $M$–$R$, the frozen interior multistart search, nor the near-$\Gamma$ verification rays moves band 12 above $f_{12}^{\mathrm{finest}}(\Gamma) + u_{\mathrm{sol,lo}}$ or band 13 below $f_{13}^{\mathrm{finest}}(\Gamma) - u_{\mathrm{sol,hi}}$.
- **Contradicts $\Gamma$-extremum stability:** A wave vector along $M$–$R$, inside the IBZ, or along a near-$\Gamma$ ray moves band 12 above $f_{12}^{\mathrm{finest}}(\Gamma) + u_{\mathrm{sol,lo}}$ or band 13 below $f_{13}^{\mathrm{finest}}(\Gamma) - u_{\mathrm{sol,hi}}$; report the new extremizing $\mathbf{k}^*/\pi$, the exact inward shift magnitude (in $f^*$, kHz, and relative to $u_{\mathrm{ref}}$ and archived guard margins), and its impact on Section 7.3.
- **Inconclusive:** Qualification fails or competitor evaluation on the finest qualified third level is incomplete.
