# T07 Confirmatory Analysis Plan: Independent Exact-Geometry Curved PA12 Reference

**Task ID:** T07 (Confirmatory Study — Frozen Prior to Reading Any Confirmatory Outcome)  
**Serves:** R1.5 (primary), R4.2 (indexed-gap and modal-field baseline handoff to T19); supports figure-data handoff to T13 (with `figure_files` left empty in T07).  
**Upstream Qualified Dependencies:** T16 (`T16_QUALIFIED_PA12_CURVED_Q2_THREE_LEVEL_PATH`, all 5 pre-specified gates `C1`–`C5` passed) and T15 (`QUALIFIED`, all 7 pre-specified gates `S1`–`S7` passed).  
**Working Directory:** `work/tasks/T07/` (strictly isolated; parent repository `C:/AI/AgenticMetamaterials/`, `input/`, `revision/`, and upstream task folders `tasks/T01/`, `tasks/T15/`, `tasks/T16/` are strictly read-only).  
**Environment:** `C:/Users/nbbll/anaconda3/envs/amm/python.exe` (`amm` environment, `-B` bytecode disabled, CPU-only Intel MKL PARDISO `mtype=-2` tight LDL$^T$ and `mtype=2` SPD Cholesky, `MKL_CBWR=AUTO,STRICT`, `MKL_NUM_THREADS=16`, `0.0 MiB` process GPU VRAM, zero LLM calls).

---

## 1. Research Questions and Scope Boundaries

This confirmatory study computes an independent, analytic-domain curved quadratic ($Q_2$) finite-element elastic Bloch reference for the nominal polyamide 12 (PA12) sphere-and-ligament filter unit cell ($c = 0.356522$, $w = 0.108696$, $\nu_s = 0.39$) and grades the archived AMM finite-cell voxel predictions and guarded band-gap intervals against it. It tests four distinct questions:

1. **Q1 — Independent Curved-$Q_2$ Reference and Indexed Same-$\mathbf{k}$ Net Differences (R1.5):** Across three curved isoparametric triquadratic (`MeshHex2`) meshes with strictly increasing measured connector and boundary resolution built directly from the analytic sphere-and-cylinder equations (no shared voxels, no STL surfaces), what are the qualified indexed frequencies of gap-bounding bands 6 and 7 across the archived 37-point checker wave-vector set, the $M$–$R$ leg, and a frozen interior multistart extremum search carrying competing edge sites across meshes—and what are the exact **net differences** (combining geometry representation, element order/formulation, and discretization) against the matched AMM `hex8i` finite-cell voxel models ($n = 20, 30, 40$, plus $n = 60$ at extremizing sites)?
2. **Q2 — Claim and Guarded Safe-Interval Soundness Against the Qualified Curved Reference (R1.5):** Accounting for quantified mesh/boundary-refinement uncertainty and certified T15 $M^{-1}$-norm solver brackets, does the qualified curved-$Q_2$ reference band 6–7 gap $[e_{\mathrm{lo}}^{\mathrm{ref}}, e_{\mathrm{hi}}^{\mathrm{ref}}]$ contain:
   - (a) the archived physical PA12 filter claim $[f_{\mathrm{lo}}, f_{\mathrm{hi}}] = [0.44980747515562963, 0.5397689701867555]$ ($35.00\text{--}42.00\text{ kHz}$ at $a = 10\text{ mm}$),
   - (b) the finer-resolution released-rule certified guarded safe interval (`v15`, $n = 30, 40, 60$): $[0.20717566917757396, 0.865562668669535]$ ($16.1206\text{--}67.3504\text{ kHz}$), and
   - (c) the default-resolution archived guarded safe intervals (`v6`, $n = 20, 30, 40$): original-rule $[0.21222000998228135, 0.8499623573242151]$ ($16.5131\text{--}66.1365\text{ kHz}$) and released-rule / T05 rescored $[0.21222000998228135, \mathrm{None}]$ (lower safe edge $16.5131\text{ kHz}$; upper edge suppressed as unresolved due to monotone drift toward the claim)?
3. **Q3 — Brillouin-Zone Extremum Stability Across Meshes and Off-Path / $M$–$R$ Competitors (R1.5):** On the curved analytic PA12 domain, do the global lower-gap (band 6 max) and upper-gap (band 7 min) extrema remain at the archived checker sites ($R = (\pi,\pi,\pi)$ and $X = (\pi,0,0)$), or do competing sites along the $M$–$R$ leg or inside the irreducible Brillouin zone (IBZ) overtake them across mesh refinement?
4. **Q4 — Indexed-Gap Alignment and Qualified Modal-Field Baseline for T19 (R4.2):** Does the frozen AMM checker resolve the same indexed band 6–7 gap as the qualified curved-$Q_2$ reference on the nominal PA12 cell, and do the saved $M$-orthonormal curved-$Q_2$ modal fields (bands $1 \dots \text{nev}_{\text{closed}} \ge 12$) with exact sphere-core vs. ligament energy decompositions provide a qualified, mesh-verified baseline for downstream local-resonance and ligament-perturbation analysis in T19?

### Binding Scope Boundaries
- **Net difference, never isolated voxel error:** Comparing AMM's `hex8i` finite-cell voxel model against T07's analytic curved `MeshHex2` ($Q_2$) model measures a **net difference** combining geometric representation, element formulation/order, and mesh resolution. T07 never claims to isolate voxel-only geometric error from element-order effects.
- **Sampled Brillouin-zone extrema, not a continuous-zone proof:** Extrema over the union of the checker set, $M$–$R$ leg, and frozen interior multistart search are rigorous sampled bounds on discrete meshes, not a continuous-IBZ mathematical proof.
- **Disagreement is valid evidence:** Any disagreement between the qualified curved-$Q_2$ reference and an archived AMM guarded interval (or extremizing wave vector) is reported transparently as a primary scientific finding—never suppressed or patched post hoc.
- **An unqualified case stays incomplete:** If any mesh level, periodic pairing check, T15 residual/inertia/bracket gate, or uncertainty-adequacy check fails, the affected result is reported strictly as `unqualified / incomplete` and never replaced with a shared-voxel or STL surrogate.

---

## 2. Data, Splits, Roles, and Sealed Confirmatory Data

### 2.1 Development / Archived Reference Inputs (Read-Only, Already Inspected)

The following immutable files from the parent repository and completed upstream subgates were inspected **solely** to freeze exact geometry parameters, material constants, archived claim and guarded intervals, archived checker wave vectors, and T16/T15 qualification and resource baselines:

- `C:/AI/AgenticMetamaterials/amm/units.py` — PA12 material datasheet constants (`E = 1.70e9 Pa`, `nu = 0.39`, `rho = 1010.0 kg/m^3`).
- `C:/AI/AgenticMetamaterials/amm/bloch.py` — exact `SC_PATH`, `kpath(4)`, `ibz_interior(10, seed=0)`, and `_edge_guard` / `gap_convergence` definitions.
- `C:/AI/AgenticMetamaterials/results/verification/v6/case2/config_PA12.json` and `v6/case2/session_PA12/certificates/e5519f4fdbef64db_e212dc39bc22b626.json` — archived default-resolution ($n = 20, 30, 40$) nominal PA12 filter certificate, physical target ($35\text{--}42\text{ kHz}$ at $a = 10\text{ mm}$), archived 6 adversarial wave vectors, and T05/v0.2.0 rescored status.
- `C:/AI/AgenticMetamaterials/results/verification/v15/filters.json` (`cells["PA12"]`) — archived finer-resolution ($n = 30, 40, 60$) released-rule certified nominal PA12 filter record.
- `work/tasks/T16/gate_protocol.json`, `gate_record.json`, `gate_summary.md`, `pa12_mesh.py` — T16 qualified curved `MeshHex2` geometry family, closed-form exact volume/area formulas, periodic pairing verification, and resource scaling anchors (`L1_s1`, `L2_s2`, `L3_compact`, `L3_s3`) measured at T16's three qualification checkpoints ($\Gamma$, $R$, and $K_{\mathrm{gen}} = (0.37, 0.21, 0.13)\pi$) only.
- `work/tasks/T15/gate_protocol.json`, `gate_record.json`, `gate_summary.md`, `t15_solvers.py` — T15 qualified standalone eigensolver, tight MKL PARDISO `mtype=-2` / `mtype=2` configuration, exact Sylvester inertia completeness checks, and Weyl/Parlett block $M^{-1}$-norm bracketing engine.

### 2.2 Frozen Input Specification and Archived Baselines

| Parameter / Archived Quantity | Exact Frozen Value | Physical Value ($a = 10\text{ mm}$) / Source |
|---|---|---|
| Cell family / kind | `resonator` / `sphere_ligaments` | Nominal PA12 filter (`v6`, `v15`, `T16`) |
| Geometric parameters | $c = 0.356522$, $w = 0.108696$ ($r = w/2 = 0.054348$) | Sphere radius $3.56522\text{ mm}$, ligament diameter $1.08696\text{ mm}$ |
| Analytic geometry (closed-form) | $V_{\mathrm{exact}} = 0.1979265180781341$, $A_{\mathrm{free,exact}} = 1.843787216755293$, $A_{\mathrm{per,exact}} = 0.0556760295335825$ | $X_{\mathrm{int}} = \sqrt{c^2 - r^2} = 0.3523552630229894$, $l_{\mathrm{exp}} = 0.1476447369770106$ (`T16`) |
| Material constants (PA12) | $E_s = 1.70 \times 10^9\text{ Pa}$, $\nu_s = 0.39$, $\rho_s = 1010.0\text{ kg/m}^3$ | $c_t = 778.110679194255\text{ m/s}$, scale $c_t / a = 77.811067919426\text{ kHz}/f^*$ |
| Archived gap claim (`below_band = 6`) | $[f_{\mathrm{lo}}, f_{\mathrm{hi}}] = [0.44980747515562963,\; 0.5397689701867555]$ | $[35.0000,\; 42.0000]\text{ kHz}$ (`v6`, `v15`) |
| Archived `v6` raw edges ($n = 20, 30, 40$, $R$ / $X$) | $n=20$: $[0.20644487270419767,\; 0.9364646519194163]$<br>$n=30$: $[0.20717566917757396,\; 0.9346038519247432]$<br>$n=40$: $[0.2003748864472592,\; 0.9005244315136315]$ | $n=20$: $[16.0637,\; 72.8673]\text{ kHz}$<br>$n=30$: $[16.1206,\; 72.7225]\text{ kHz}$<br>$n=40$: $[15.5914,\; 70.0708]\text{ kHz}$ |
| Archived `v6` original safe interval (certified) | $[s_{\mathrm{lo}}^{(6)}, s_{\mathrm{hi}}^{(6)}] = [0.21222000998228135,\; 0.8499623573242151]$ | $[16.5131,\; 66.1365]\text{ kHz}$ (`v6` raw certificate) |
| Archived `v6` released / T05 rescored interval | $[0.21222000998228135,\; \mathrm{None}]$ (`undetermined`) | Lower $16.5131\text{ kHz}$; upper withheld (monotone drift toward claim) |
| Archived `v15` raw edges ($n = 30, 40, 60$, $R$ / $X$) | $n=30$: $[0.20717566917757396,\; 0.9346038519247432]$<br>$n=40$: $[0.2003748864472592,\; 0.9005244315136315]$<br>$n=60$: $[0.19893690771844072,\; 0.8902415600888972]$ | $n=30$: $[16.1206,\; 72.7225]\text{ kHz}$<br>$n=40$: $[15.5914,\; 70.0708]\text{ kHz}$<br>$n=60$: $[15.4795,\; 69.2706]\text{ kHz}$ |
| Archived `v15` finer released-rule safe interval (primary certified baseline) | $[s_{\mathrm{lo}}^{(15)}, s_{\mathrm{hi}}^{(15)}] = [0.20717566917757396,\; 0.865562668669535]$ | $[16.1206,\; 67.3504]\text{ kHz}$ (`v15/filters.json`, `certified`, $w = 6.52$ voxels at $n=60$) |
| Archived 37-point checker $k$-set (identical in `v6` & `v15`) | 21-pt `kpath(4)` (19 unique) + 10-pt `ibz_interior(10, seed=0)` + 6 archived `adversarial.ks` (5 unique: `[0.9929,0.0054,0.0054]`, `[0.8344,0,0]`, `[0.8427,0.0347,0.0238]`, `[0.9879,0.0027,0.0027]` $\times 2$, `[0.4844,0,0]`) | 37 entries, **34** unique IBZ wave vectors |

### 2.3 Sealed Confirmatory Data (Strictly Uncomputed Until Plan Freeze)

No T07 scripts have been written and no T07 Bloch solves have been executed prior to freezing this plan. All of the following confirmatory outcomes remain strictly sealed until this file's hash is recorded by the pipeline:

1. All curved-$Q_2$ PA12 Bloch solves at $X = (\pi, 0, 0)$, $M = (\pi, \pi, 0)$, along the 21-point symmetry path, along the $M$–$R$ leg, at the 10 interior and 6 archived adversarial checker points, and across the entire frozen interior multistart extremum search on `L1_s1`, `L2_s2`, `L3_compact`, and `L3_s3`.
2. All T15 full-certification indexed cluster brackets (`certify_indexed_brackets`: tight MKL PARDISO `mtype=-2` `piv_eps=13/14`, `mtype=2` SPD Cholesky mass solves with second-backsolve $M^{-1}$-norm error bound, and two-sided Sylvester inertia counts around every eigenvalue cluster) on PA12 curved-$Q_2$ pencils.
3. All discrete $O_h$ symmetry verification solves on `L1_s1` and independent alternate-solver / ARPACK cross-checks on `L1_s1` and `L2_s2` extremizing wave vectors.
4. All matched AMM `hex8i` same-$\mathbf{k}$ Bloch solves at $n \in \{20, 30, 40, 60\}$ across the full checker + $M$–$R$ + carried competing-site wave-vector set.
5. All mesh-change, boundary-change, radial-jacket sensitivity, and self-similar Richardson extrapolation estimates, all AMM-vs-curved-$Q_2$ net differences, all guarded-interval comparisons, and all saved modal fields and core/ligament energy decompositions for T19.

---

## 3. Curved-$Q_2$ Mesh Hierarchy and Frozen Wave-Vector Protocol

### 3.1 Three-Level Curved Quadratic Mesh Ladder (Strictly Increasing Connector and Boundary Resolution)

Every curved mesh is generated directly from the exact analytic sphere and three orthogonal circular cylinders via `tasks/T16/pa12_mesh.py` (`skfem.MeshHex2`, `ElementHex2`, fifth-order Gaussian volume quadrature `intorder=5`, 256-block $O_h$-symmetric multi-block topology; zero voxel or STL input):

| Role / Level | Tuple `(m_h,m_r,m_1,m_s,m_lig)` | Elements | $N_{\mathrm{red}}$ | Trans Lig Hexes (Q2 Nodes) | Circ Arcs | Axial Hexes | $\max h_{\mathrm{lig,trans}}$ | $\max h_{\mathrm{sph}}$ | Min Scaled Jac | Vol Rel Err | Max Int Err (Sph / Cyl) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| Primary L1 (`L1_s1`) | `(1,1,1,1,2)` | 400 | 10,662 | 4 (9) | 8 | 2 | 0.03152 | 0.23876 | 0.6846 | `5.462e-4` | `1.856e-4` (`1.86e-4` / `3.63e-5`) |
| Primary L2 (`L2_s2`) | `(2,2,2,2,4)` | 3,200 | 80,946 | 8 (17) | 16 | 4 | 0.01576 | 0.12114 | 0.6299 | `3.435e-5` | `2.228e-5` (`2.23e-5` / `2.31e-6`) |
| Primary L3 (`L3_compact`, T16 C5-selected) | `(3,2,3,2,5)` | 7,416 | 186,342 | 10 (21) | 24 | 5 | 0.01576 (core `0.00761`) | 0.08098 | 0.6122 | `6.796e-6` | `6.506e-6` (`6.51e-6` / `4.58e-7`) |
| Self-similar L3 companion (`L3_s3`) | `(3,3,3,3,6)` | 10,800 | 268,446 | 12 (25) | 24 | 6 | 0.01051 | 0.08098 | 0.6122 | `6.796e-6` | `6.506e-6` (`6.51e-6` / `4.58e-7`) |

- **Primary three-level ladder across all carried competitors:** `L1_s1 -> L2_s2 -> L3_compact` (the T16 C5-qualified ladder, strictly refining transverse ligament hexes `4 -> 8 -> 10`, Q2 nodes `9 -> 17 -> 21`, circumferential arcs `8 -> 16 -> 24`, axial exposed hexes `2 -> 4 -> 5`, and strictly reducing volume, free-area, periodic-area, and max/RMS curved-interface discrepancies).
- **Strictly self-similar third-level companion (`L3_s3`):** Executed at the winning extremizing wave vectors ($\mathbf{k}_{\mathrm{lo}}^*, \mathbf{k}_{\mathrm{hi}}^*$), archived $R$/$X$ (if distinct from the winners), and $\Gamma$ (3–5 points total, subject to Section 6 resource gates). Because `(L1_s1, L2_s2, L3_s3)` scales every geometric and radial-jacket spacing strictly as $h \propto (1, 1/2, 1/3)$, `L3_s3` provides both a clean self-similar Richardson convergence check and a direct measurement of the O-grid radial-jacket difference $\Delta_{\mathrm{jac}} = e^{(L3_{s3})} - e^{(L3_{\mathrm{compact}})}$.
- **Per-level geometry and periodic-pairing re-audit:** Every built mesh level must pass all T16 C1–C3 checks in-process (`watertight_ok=True`, `max_shared_q2_node_mismatch <= 1e-11`, `same_sign_everywhere=True`, `scaled_jacobian_min >= 0.50`, `unmatched_slaves=0`, `ambiguous_slaves=0`, `slave_to_slave_count=0`, `max_pairing_distance <= 1e-10`, `boundary_bijection_ok=True`, `max_phase_entry_err <= 1e-14`, plus $O_h$ discrete Bloch symmetry verification on `L1_s1` at $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$ across axis permutation $(0.21, 0.37, 0.13)$, mirror $(-0.37, 0.21, 0.13)$, and inversion $(-0.37, -0.21, -0.13)$ requiring $|\Delta f^*| \le 10^{-11}$ across bands 1–12).

### 3.2 Frozen Wave-Vector Sets and Multi-Mesh Carry-Forward Protocol

All wave vectors lie in the simple-cubic IBZ $\mathcal{W} = \{\mathbf{k} \in \mathbb{R}^3 : 0 \le k_z \le k_y \le k_x \le \pi\}$ (deduplicated at Euclidean tolerance $10^{-12}\pi$ while preserving exact index mappings to every named subset):

1. **Stage A (`L1_s1` — Complete Checker Set, $M$–$R$ Leg, and Frozen Interior Multistart Search):**
   - **Archived 37-point checker set ($K_{37}$):** 37 entries, **34** unique points (`kpath(4)` 19 unique + `ibz_interior(10, seed=0)` 10 unique + archived 6 `adversarial.ks` 5 unique).
   - **$M$–$R$ leg ($K_{MR,\pi/8}$):** $\mathbf{k}/\pi = (1, 1, t)$ for $t \in \{0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875\}$ (**7** strictly new points; endpoints $M$ and $R$ already in $K_{21}$).
   - **Frozen interior & face exploration seed set ($K_{\mathrm{seed}}$):**
     - All **13** strictly new points of the nested $\pi/4$ IBZ tetrahedron grid $W_4 = \{\frac{\pi}{4}(i,j,l) : 0 \le l \le j \le i \le 4\} \setminus (K_{21} \cup K_{MR,\pi/4})$, covering all interior and face midpoints at step $\pi/4$;
     - **24** deterministic interior points drawn once from `np.random.default_rng(202607).uniform(0.0, np.pi, size=(24, 3))` sorted descending per row into $\mathcal{W}$;
     - T16 qualification anchor $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$ (**1** point).
     - Combined initial exploration set $K_{\mathrm{init}} = K_{37} \cup K_{MR,\pi/8} \cup K_{\mathrm{seed}}$: **79** unique wave vectors.
   - **Frozen multistart local pattern search on `L1_s1` ($K_{\mathrm{ms}}$):**
     - From $K_{\mathrm{init}}$, greedily select the **top 3** distinct starting seeds for maximizing band 6 ($f_6$) and the **top 3** distinct starting seeds for minimizing band 7 ($f_7$), enforcing minimum pairwise Euclidean separation $\|\mathbf{k}_a - \mathbf{k}_b\|_2 / \pi \ge 0.10$ so competing basins (vertices, edges, faces, interior) are independently explored.
     - From each selected start, run **3** deterministic rounds of pattern search with halving step sizes $\Delta \in \{0.08\pi, 0.04\pi, 0.02\pi\}$ along the **14** frozen unit directions (6 coordinate axes $\pm \mathbf{e}_x, \pm \mathbf{e}_y, \pm \mathbf{e}_z$ and 8 body diagonals $(\pm 1, \pm 1, \pm 1)/\sqrt{3}$), projecting each trial point into $\mathcal{W}$ via `to_ibz` and skipping any trial point within $10^{-5}\pi$ of an already evaluated point in $K_{\mathrm{init}} \cup K_{\mathrm{ms}}$. At each round, advance the start to the strict best improving neighbor if any improves $f_6$ (lower edge) or $f_7$ (upper edge).
     - Record all multistart trajectories and all competing local extrema.

2. **Stage B (`L2_s2` — Full Checker Set, $M$–$R$ Leg, and Carried Competing Edge Sites):**
   - Evaluate on `L2_s2`:
     1. All **34** unique points of $K_{37}$ (giving complete 100% same-$\mathbf{k}$ coverage of the archived checker set on both `L1_s1` and `L2_s2`);
     2. All **3** interior $\pi/4$ points of $M$–$R$ ($t \in \{0.25, 0.50, 0.75\}$), plus the best `L1_s1` $M$–$R$ point for each band if on the $\pi/8$ half-steps;
     3. T16 anchor $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$;
     4. **Carried competing edge sites from `L1_s1` ($K_{\mathrm{carry,L1}}$):** greedily select from $K_{\mathrm{init}} \cup K_{\mathrm{ms}}$ the top **5** distinct band-6 maximizers and top **5** distinct band-7 minimizers (minimum pairwise separation $0.05\pi$), plus up to 2 additional distinct points within $2\%$ of the `L1_s1` band-6 max or band-7 min (capped at 12 strictly new carried points beyond $K_{37} \cup K_{MR,\pi/4} \cup \{K_{\mathrm{gen}}\}$).
   - **Non-vertex local verification on `L2_s2`:** For each band ($b \in \{6, 7\}$), if the `L2_s2` winning extremizer lies off the 4 high-symmetry vertices $\{\Gamma, X, M, R\}$, perform 1 deterministic round of 6-axial-neighbor ($\pm \mathbf{e}_x, \pm \mathbf{e}_y, \pm \mathbf{e}_z$) local verification at step $\Delta = 0.02\pi$ projected into $\mathcal{W}$ (at most 6 extra solves per non-vertex winning band).

3. **Stage C (`L3_compact` — Mandatory Anchors and Top Carried Competing Sites):**
   - Carry forward to `L3_compact` the union (deduplicated at $10^{-12}\pi$, typically **12–16** unique points):
     1. **4 mandatory IBZ vertices:** $\Gamma, X, M, R$;
     2. **3 mandatory edge midpoints:** $M$–$R$ midpoint $(1, 1, 0.5)\pi$, $X$–$M$ midpoint $(1, 0.5, 0)\pi$, and $\Gamma$–$X$ midpoint $(0.5, 0, 0)\pi$;
     3. **1 mandatory T16 anchor:** $K_{\mathrm{gen}}/\pi = (0.37, 0.21, 0.13)$;
     4. **Top 4 distinct band-6 maximizers from `L2_s2`** (minimum pairwise separation $0.05\pi$, explicitly including the `L2_s2` overall band-6 winner, best $M$–$R$ point, and best strictly off-path/interior competitor);
     5. **Top 4 distinct band-7 minimizers from `L2_s2`** (minimum pairwise separation $0.05\pi$, explicitly including the `L2_s2` overall band-7 winner, best $M$–$R$ point, and best strictly off-path/interior competitor).

4. **Stage D (`L3_s3` — Strictly Self-Similar Companion at Extrema and $\Gamma$):**
   - Evaluate on `L3_s3 = (3, 3, 3, 3, 6)` **3 to 5** points:
     1. $\Gamma = (0, 0, 0)$ (rigid-mode and T19 modal convergence check);
     2. Final `L3_compact` band-6 winning extremizer $\mathbf{k}_{\mathrm{lo}}^*$;
     3. Final `L3_compact` band-7 winning extremizer $\mathbf{k}_{\mathrm{hi}}^*$;
     4. Archived $R$ and/or $X$ if either differs from $(\mathbf{k}_{\mathrm{lo}}^*, \mathbf{k}_{\mathrm{hi}}^*)$ (or top distinct runner-up within $1\%$ of the winning extremum, hard-capped at 5 total `L3_s3` points).

5. **Stage E (Matched AMM `hex8i` Same-$\mathbf{k}$ Reference Table):**
   - Using unmodified `amm.fem.CellMesh` + `amm.bloch.InertiaCounter` (`c = 0.356522, w = 0.108696, nu = 0.39, phase = 0.0`), evaluate indexed bands 6 and 7 (with exact Sylvester inertia counts at the archived claim $[f_{\mathrm{lo}}, f_{\mathrm{hi}}]$, zero perturbed pivots, tightened Lanczos `tol = 1e-10`, and Parlett $M^{-1}$-norm residuals):
     - At $n \in \{20, 30, 40\}$ across the complete union $K_{37} \cup K_{MR,\pi/8} \cup \{\text{all carried competing sites evaluated on } L2\text{ and }L3\}$;
     - At $n = 60$ at $(\mathbf{k}_{\mathrm{lo}}^*, \mathbf{k}_{\mathrm{hi}}^*)$ and $(R, X)$ (verifying reproduction of archived `v6` and `v15` edges at $n = 20, 30, 40, 60$ within $\le 10^{-7} f^*$).

---

## 4. Independent Mode, Solver, and Bracketing Qualification (From T15 & T16)

1. **Primary Eigensolver (Upgraded T16 Two-Shift Deflated Block Krylov with T15 Tight PARDISO & Stopping Rule):**
   - Uses `PardisoHermitian2NTight` (`mtype=-2`, `pardisoinit`, `iparm(10)=13` for $K - \sigma M$ and `14` for $M$ inertia, `iparm(11)=1`, `iparm(13)=1`, `iparm(8)=2`) with `sigma_low = -0.25` (bands 1–6) and `sigma_gap = sigma(f* = 0.50)` (deflated bands 7–12+, verifying exact Sylvester inertia `below == 6, odd == 0, n_perturbed == 0` at `sigma_gap`), followed by full Rayleigh–Ritz polish and T15 automatic closed-cluster top extension (`cluster_rel_gap_tol = 1e-4`, `cluster_abs_gap_tol = 1e-9`) so no degenerate multiplet at the window top is split.
   - **Explicit T15 per-mode stopping criterion (zero hidden stagnation exits; restart-cap hit fails qualification):**
     - Every non-rigid mode $i \in \{1, \dots, \text{nev}_{\text{closed}}\}$ satisfies normwise backward error $\mathrm{BE}_i \le 10^{-14}$ AND ($\mathrm{rel\_res\_K}_i \le 10^{-12}$ OR componentwise backward error $\mathrm{comp\_BE}_i \le 5 \times 10^{-15}$);
     - Every $\Gamma$ rigid mode satisfies $|\lambda_i| \le 10^{-11}$ (exact 3 rigid modes at $\Gamma$ with $f_4^* \ge 0.02$; exact 0 rigid modes at non-$\Gamma$ with `n_neg(sigma=0) == 0`).
2. **Full T15 Certified Indexed Bracketing (`certify_indexed_brackets`):**
   - Applied to **100%** of wave vectors evaluated on `L3_compact` and `L3_s3`, to all 4 IBZ vertices + all carried competing sites + all winning extremizers on `L2_s2`, and to all 4 IBZ vertices + all winning/carried sites on `L1_s1`:
     - Pre-symmetrization Hermitian raw asymmetry: $\mathrm{herm}(K) \le 10^{-13}$, $\mathrm{herm}(M) \le 10^{-13}$;
     - Strict $M$ SPD verification via tight `mtype=-2` (`piv_eps=14`) inertia (`n_neg = 0, odd = 0, n_perturbed = 0`);
     - Direct SPD Cholesky mass solves (`PardisoHermitian2NSPD`, `mtype=2, iparm(8)=2`) on $M Z = R$ plus second-backsolve error bound $M W = M Z - R$, requiring mass-solve relative residual $\le 10^{-11}$;
     - Two-sided Sylvester inertia counts around **every** cluster in $1 \dots \text{nev}_{\text{closed}}$ PLUS explicit inertia counts at the archived claim endpoints $(f_{\mathrm{lo}}, f_{\mathrm{hi}})$: **zero mismatches, zero odd counts, zero perturbed pivots**;
     - Strict two-sided inertia containment of Weyl/Parlett block $M^{-1}$-norm brackets $[\lambda_i - \Delta\lambda_{\mathrm{cert}}, \lambda_i + \Delta\lambda_{\mathrm{cert}}]$, with $M$-orthogonality defect $\le 10^{-11}$ and certified relative frequency half-width $u_{\mathrm{sol}} / f^* = \Delta f_{\mathrm{cert}} / f^* \le 10^{-8}$ on both bounding bands 6 and 7 (and exact zero inside the $\Gamma$ rigid-mode bracket).
   - On non-extremal exploratory screening points (`L1_s1` search and non-extremal `L2_s2` interior points): still enforce Hermitian checks, Sylvester inertia counts at $\sigma_{\mathrm{neg}}/0$, at the archived claim endpoints $(f_{\mathrm{lo}}, f_{\mathrm{hi}})$ (`below == 6, odd == 0, n_perturbed == 0`), and above band 7, plus full T15 per-mode residual convergence.
3. **Independent Cross-Solver Verification (T15 Gate S6):**
   - At the final winning extremizers $(\mathbf{k}_{\mathrm{lo}}^*, \mathbf{k}_{\mathrm{hi}}^*)$ and $\Gamma$ on `L1_s1` and `L2_s2`, run an independent single-shift block Krylov configuration (`sigma = -0.20`, independent seed `19`, `m_krylov_max = 8`)—plus genuinely separate single-vector `ARPACKShiftInvert` (`tol = 1e-13`, audited by Sylvester inertia) on `L1_s1`—requiring $|\Delta\lambda| \le 10^{-9}$ and optical $|\Delta f^*| / f^* \le 10^{-10}$.

---

## 5. Predeclared Endpoints, Uncertainty Budget, Thresholds, and T19 Modal Handoff

### 5.1 Saved Primary Endpoints

1. **Geometry, Boundary, and Periodic Pairing Audit Table:** All metrics in Section 3.1 across `L1_s1`, `L2_s2`, `L3_compact`, and `L3_s3`.
2. **Indexed Same-$\mathbf{k}$ Comparisons (Net Differences):** For every matched $\mathbf{k}$ across `L1_s1`, `L2_s2`, `L3_compact`, `L3_s3`, and AMM `hex8i` ($n = 20, 30, 40, 60$), record $f_6^*(\mathbf{k}), f_7^*(\mathbf{k})$ (in $f^*$ and kHz), certified brackets, and signed/relative **net differences**:
   $$\Delta f_b^{\mathrm{net}}(\mathbf{k}) = f_b^{\mathrm{AMM},n}(\mathbf{k}) - f_b^{\mathrm{Q2,finest}}(\mathbf{k}), \qquad \delta f_b^{\mathrm{net}}(\mathbf{k}) = \frac{\Delta f_b^{\mathrm{net}}(\mathbf{k})}{f_b^{\mathrm{Q2,finest}}(\mathbf{k})}, \quad b \in \{6, 7\}.$$
3. **Sampled Lower and Upper Extrema Across Meshes and Wave-Vector Subsets:**
   - Per level $\ell \in \{\mathrm{L1\_s1}, \mathrm{L2\_s2}, \mathrm{L3\_compact}\}$ (and `L3_s3` at extrema): $e_{\mathrm{lo}}^{(\ell)} = \max_{\mathbf{k}} f_6^{(\ell)}(\mathbf{k})$ at $\mathbf{k}_{\mathrm{lo}}^{*(\ell)}/\pi$, $e_{\mathrm{hi}}^{(\ell)} = \min_{\mathbf{k}} f_7^{(\ell)}(\mathbf{k})$ at $\mathbf{k}_{\mathrm{hi}}^{*(\ell)}/\pi$, certified solver half-widths $(u_{\mathrm{sol,lo}}^{(\ell)}, u_{\mathrm{sol,hi}}^{(\ell)})$, and subset breakdown across $K_{21}$, $K_{25}$ ($+M$–$R$), $K_{37}$, and $K_{\mathrm{all}}$ (including multistart interior search).
4. **Boundary/Mesh Changes and Conservative Reference Uncertainty Budget ($u_{\mathrm{ref}}$):**
   - At each winning extremizing wave vector, record:
     - Primary ladder step changes: $\Delta_{12} = e^{(L2)} - e^{(L1)}$, $\Delta_{23}^{\mathrm{c}} = e^{(L3_{\mathrm{compact}})} - e^{(L2)}$;
     - Self-similar ladder step change and radial-jacket sensitivity (when `L3_s3` completes): $\Delta_{23}^{\mathrm{s}} = e^{(L3_{s3})} - e^{(L2)}$, $\Delta_{\mathrm{jac}} = e^{(L3_{s3})} - e^{(L3_{\mathrm{compact}})}$, and empirical convergence order $p_{\mathrm{obs}}$ solving $\frac{(1/2)^p - (1/3)^p}{1^p - (1/2)^p} = \frac{\Delta_{23}^{\mathrm{s}}}{\Delta_{12}}$ (whenever strictly monotone with $\Delta_{23}^{\mathrm{s}} / \Delta_{12} \in (0, 0.5)$);
     - Boundary discrepancy decay across levels (`vol_rel_err`, `area_free_rel_err`, `int_max`, `int_rms`).
   - **Predeclared Conservative Reference Uncertainty Half-Width ($u_{\mathrm{ref}}$) for each edge $b \in \{6, 7\}$:**
     - Let $e^{\mathrm{finest}}$ be the finest qualified curved-$Q_2$ edge (`L3_s3` if qualified at that extremizer, else `L3_compact`), with certified T15 solver half-width $u_{\mathrm{sol}} = \Delta f_{\mathrm{cert}}^{\mathrm{finest}}$.
     - Define the discretization/mesh uncertainty component $u_{\mathrm{mesh}}$:
       - If strictly self-similar `L3_s3` is qualified AND monotone convergence holds with $p_{\mathrm{obs}} \in [1.0, 6.0]$: set $p_{\mathrm{eff}} = \min(p_{\mathrm{obs}}, 4.0)$ (capped at theoretical $Q_2$ eigenvalue order $4$), $r_{\mathrm{Rich}} = |\Delta_{23}^{\mathrm{s}}| \cdot \frac{(1/3)^{p_{\mathrm{eff}}}}{(1/2)^{p_{\mathrm{eff}}} - (1/3)^{p_{\mathrm{eff}}}}$, and
         $$u_{\mathrm{mesh}} = \max\!\bigl(1.25\, r_{\mathrm{Rich}},\; |\Delta_{23}^{\mathrm{s}}|\bigr).$$
       - Otherwise (non-monotone, $p_{\mathrm{obs}} < 1.0$, or only `L3_compact` qualified): set
         $$u_{\mathrm{mesh}} = 2.0 \max\!\bigl(|\Delta_{23}^{\mathrm{c}}|,\; |\Delta_{23}^{\mathrm{s}}|\text{ if available},\; |\Delta_{\mathrm{jac}}|\text{ if available}\bigr).$$
     - Total conservative reference uncertainty:
       $$u_{\mathrm{ref}} = u_{\mathrm{mesh}} + u_{\mathrm{sol}}, \qquad I^{\mathrm{ref}} = [e^{\mathrm{finest}} - u_{\mathrm{ref}},\; e^{\mathrm{finest}} + u_{\mathrm{ref}}].$$
     - Report Richardson-extrapolated point values $e_{\mathrm{Rich}} = e^{(L3_{s3})} + \Delta_{23}^{\mathrm{s}} \frac{(1/3)^{p_{\mathrm{eff}}}}{(1/2)^{p_{\mathrm{eff}}} - (1/3)^{p_{\mathrm{eff}}}}$ strictly as a companion diagnostic alongside, never replacing, the directly computed `L3_compact` and `L3_s3` edges.
5. **Guarded Interval and Claim Comparisons (Both $f^*$ and kHz):**
   - For the archived claim $[f_{\mathrm{lo}}, f_{\mathrm{hi}}]$ and each archived guarded interval (`v15` finer certified $[0.2071756692, 0.8655626687]$, `v6` original $[0.2122200100, 0.8499623573]$, and `v6` released $[0.2122200100, \mathrm{None}]$), compute signed containment margins (positive = conservative / inside reference gap):
     $$m_{\mathrm{lo}} = t_{\mathrm{lo}} - e_{\mathrm{lo}}^{\mathrm{finest}}, \qquad m_{\mathrm{hi}} = e_{\mathrm{hi}}^{\mathrm{finest}} - t_{\mathrm{hi}},$$
     reported in $f^*$, kHz, relative %, and multiples of $u_{\mathrm{ref}}$ ($m / u_{\mathrm{ref}}$), together with worst-case uncertainty-inclusive margins $m^{\mathrm{worst}} = m - u_{\mathrm{ref}}$.
6. **Saved Modal Fields and Energy Decompositions for T19 (`tasks/T07/modal_fields/`):**
   - Save mesh & DOF metadata (`p_q2`, `t_q2`, periodic pairing arrays, and analytic element/node masks partitioning the central sphere core $\|X\| \le c$ vs. the $x$-, $y$-, $z$-ligaments $\|X\| > c$ and junction boundary) for every mesh level.
   - Save $M$-orthonormal reduced eigenvectors `U_red` (`complex128`, bands $1 \dots \text{nev}_{\text{closed}}$) and prolongated full nodal fields `U_full = P(k) @ U_red` at:
     - `L1_s1`: all 24 unique symmetry-path points ($K_{21} \cup K_{MR,\pi/4}$ + key path points) plus all carried competing edge sites;
     - `L2_s2`: all 22 unique $\pi/4$ symmetry-path points ($K_{21} \cup K_{MR,\pi/4}$) plus final $(\mathbf{k}_{\mathrm{lo}}^*, \mathbf{k}_{\mathrm{hi}}^*)$ and top carried competing sites;
     - `L3_compact`: $\Gamma, X, M, R$, $(\mathbf{k}_{\mathrm{lo}}^*, \mathbf{k}_{\mathrm{hi}}^*)$, and top distinct carried competitors;
     - `L3_s3`: all 3–5 evaluated points ($\Gamma$, $\mathbf{k}_{\mathrm{lo}}^*$, $\mathbf{k}_{\mathrm{hi}}^*$, and archived $R$/$X$ if distinct).
   - For every solved $(\text{level}, \mathbf{k})$ and every mode $1 \dots \text{nev}_{\text{closed}}$, compute and save exact curved-$Q_2$ element-integrated sphere-core vs. ligament kinetic-energy fractions ($T_{\mathrm{core}}/T_{\mathrm{tot}}, T_{\mathrm{lig}}/T_{\mathrm{tot}}$), strain-energy fractions ($V_{\mathrm{core}}/V_{\mathrm{tot}}, V_{\mathrm{lig}}/V_{\mathrm{tot}}$), and sphere-core rigid-translation and rigid-rotation kinetic-energy fractions in `modal_fields/manifest.json`.

### 5.2 Adequacy-of-Uncertainty Thresholds (Predeclared)

- **Solver bracket adequacy:** $u_{\mathrm{sol}} / f^* \le 10^{-8}$ on both bands 6 and 7 at all certified `L2_s2`, `L3_compact`, and `L3_s3` extremizing wave vectors, AND $u_{\mathrm{sol}} \le 0.01\, u_{\mathrm{mesh}}$.
- **Reference-precision adequacy floor:** $u_{\mathrm{ref}} / e^{\mathrm{finest}} \le 0.03$ ($3\%$ relative uncertainty on both bounding edges) AND strictly shrinking refinement step $|\Delta_{23}^{\mathrm{s}}| < |\Delta_{12}|$ on the self-similar ladder (or $|\Delta_{23}^{\mathrm{c}}| < |\Delta_{12}|$ if `L3_s3` is unavailable).
- **Directional margin resolution:** A containment or violation verdict against any target endpoint $t$ (claim bound or guarded safe edge) is declared **resolved** if and only if $|m| > u_{\mathrm{ref}}$; if $|m| \le u_{\mathrm{ref}}$, that specific edge comparison is declared **`inconclusive_within_reference_uncertainty`**.

---

## 6. Execution Plan, Resource Forecast, Checkpointing, and Stopping Rule

### 6.1 Pre-Outcome Resource Forecast (From T16 Measured Anchors Only)

| Stage | Mesh / Model | Unique $\mathbf{k}$ | T16 Measured Rate | Forecasted Wall Time | Forecasted Peak Host RAM | Process VRAM |
|---|---|---:|---:|---:|---:|---:|
| 1 | Geometry, pairing & $O_h$ check (`L1`–`L3`) | 4 | — | ~0.05 h | < 2 GiB | `0.0 MiB` |
| 2 | `L1_s1` (`N_red = 10,662`): $K_{\mathrm{init}} + K_{\mathrm{ms}}$ + T15 cert + alt/ARPACK | ~200 | ~13 s/k | ~0.75 h | ~1.0 GiB | `0.0 MiB` |
| 3 | `L2_s2` (`N_red = 80,946`): $K_{37} + K_{MR,\pi/4} + K_{\mathrm{carry}}$ + T15 cert + alt | ~50–55 | ~170–220 s/k | ~2.6 h | ~8.0 GiB | `0.0 MiB` |
| 4 | `L3_compact` (`N_red = 186,342`): 8 anchors + carried competitors + full T15 cert | ~12–16 | ~620 s/k | ~2.7 h | ~20.7 GiB | `0.0 MiB` |
| 5 | `L3_s3` (`N_red = 268,446`): $\Gamma$, $\mathbf{k}_{\mathrm{lo}}^*$, $\mathbf{k}_{\mathrm{hi}}^*$ (+ $R$/$X$ if distinct) + full T15 cert | 3–5 | ~1,080 s/k | ~1.2 h | ~31.8 GiB | `0.0 MiB` |
| 6 | Matched AMM `hex8i` same-$\mathbf{k}$ ($n = 20, 30, 40, 60$) | ~95 | 1–15 s/k | ~0.4 h | ~4.0 GiB | `0.0 MiB` |
| 7 | Compilation (`t07_results.json`, `modal_fields/manifest.json`, `figure_data/`, `FOR_WRITER.md`) | — | — | ~0.1 h | < 2 GiB | `0.0 MiB` |
| **Total** | — | — | — | **~7.8 h** | **$\le 31.8\text{ GiB}$** (cap $35.7\text{ GiB}$) | **`0.0 MiB`** |

### 6.2 Checkpointing and Hard Stopping Rule

- **Incremental Checkpointing (Binding):** Every solved `(level, k_id)` saves an atomic JSON checkpoint under `tasks/T07/checkpoints/<level>/<k_id>.json` (and `.npz` modal field when scheduled) immediately upon completion so no long compute run can lose partial progress.
- **Hard Resource and Runtime Caps:**
  - Host RAM cap: $\le 36{,}537.6\text{ MiB}$ ($50\%$ of baseline available host RAM, matching T16 C5).
  - Process GPU VRAM cap: `0.0 MiB` (CPU-only backend; zero GPU contexts).
  - Per-point timeout: `1,800 s` (`30 min`) on `L3_compact`; `2,700 s` (`45 min`) on `L3_s3`.
  - Total wall-clock cap: `14.0 h` (`50,400 s`, safely inside the 16-hour single-call limit).
- **Stopping Rule on Qualification Failure or Resource Limit:**
  1. If any geometry, periodic pairing, Hermitian/SPD, inertia, T15 residual/bracketing, or convergence check fails on a level or wave vector, record full failure diagnostics and mark the affected case **`unqualified / incomplete`**. Never lower tolerances post hoc and never substitute a shared-voxel or STL model.
  2. If `L3_s3` fails its RAM, per-point time, or remaining-budget gate, terminate `L3_s3` cleanly, preserve all completed `L1_s1`, `L2_s2`, and `L3_compact` results, and compute $u_{\mathrm{ref}}$ from the primary `(L1_s1, L2_s2, L3_compact)` ladder using the predeclared non-self-similar conservative formula ($u_{\mathrm{mesh}} = 2|\Delta_{23}^{\mathrm{c}}|$).
  3. If `L3_compact` fails to complete its mandatory 4 vertices and winning extremizers, stop and mark T07 **`incomplete`** cleanly.

---

## 7. Decision Rules: Support, Contradiction, and Inconclusive

Every verdict below is evaluated independently once all runs complete. **No positive conclusion may be claimed unless the Qualification Gate passes completely.**

### 7.1 Qualification Prerequisite (Applies to Every Verdict)

T07 is **qualified** if and only if ALL of the following hold:
1. All three primary curved-$Q_2$ levels (`L1_s1`, `L2_s2`, `L3_compact`, plus `L3_s3` wherever reported) pass every T16 C1–C3 geometry, watertightness, Jacobian ($\ge 0.50$), strictly increasing connector/boundary refinement, strictly decreasing volume/area/interface discrepancy, periodic pairing (`0` unmatched, `0` slave-to-slave, max dist $\le 10^{-10}$, phase err $\le 10^{-14}$), and Hermitian/SPD check.
2. Every reported wave vector passes T15 qualification: exact 3 rigid modes at $\Gamma$ ($|\lambda| \le 10^{-11}$) and 0 at non-$\Gamma$; `0` inertia mismatches, `0` odd counts, `0` perturbed pivots across every inertia shift; every non-rigid mode converges cleanly without hitting the restart cap ($\mathrm{BE} \le 10^{-14}$ and $\mathrm{rel\_res\_K} \le 10^{-12}$ or $\mathrm{comp\_BE} \le 5 \times 10^{-15}$); every certified extremizer has strict two-sided inertia containment, $M$-orthogonality defect $\le 10^{-11}$, and $u_{\mathrm{sol}} / f^* \le 10^{-8}$; and cross-solver checks on `L1_s1` and `L2_s2` agree within $|\Delta\lambda| \le 10^{-9}$ and optical $|\Delta f^*| / f^* \le 10^{-10}$.
3. Discrete $O_h$ symmetry holds on `L1_s1` within $|\Delta f^*| \le 10^{-11}$ across bands 1–12.
4. Reference precision satisfies $u_{\mathrm{ref}} / e^{\mathrm{finest}} \le 0.03$ on both bounding edges, $u_{\mathrm{sol}} \le 0.01\, u_{\mathrm{mesh}}$, and strictly shrinking refinement step $|\Delta_{23}| < |\Delta_{12}|$.

If any prerequisite fails, T07 is **`inconclusive / unqualified (incomplete)`**.

### 7.2 Archived Claim Verdict ($[0.4498074752, 0.5397689702]$ / $35.00\text{--}42.00\text{ kHz}$)

- **Supports archived claim:** T07 is qualified; Sylvester inertia confirms `below == 6` (`odd == 0, n_perturbed == 0`) at both $f_{\mathrm{lo}}$ and $f_{\mathrm{hi}}$ across every evaluated wave vector on all three curved-$Q_2$ mesh levels (and `L3_s3`); AND both margins clear conservative reference uncertainty: $f_{\mathrm{lo}} > e_{\mathrm{lo}}^{\mathrm{finest}} + u_{\mathrm{ref,lo}}$ AND $f_{\mathrm{hi}} < e_{\mathrm{hi}}^{\mathrm{finest}} - u_{\mathrm{ref,hi}}$.
- **Contradicts archived claim:** T07 is qualified AND any evaluated wave vector on the finest qualified curved mesh exhibits an inertia count failure (`below != 6`) at $f_{\mathrm{lo}}$ or $f_{\mathrm{hi}}$, OR $f_{\mathrm{lo}} < e_{\mathrm{lo}}^{\mathrm{finest}} - u_{\mathrm{ref,lo}}$, OR $f_{\mathrm{hi}} > e_{\mathrm{hi}}^{\mathrm{finest}} + u_{\mathrm{ref,hi}}$.
- **Inconclusive:** Qualification fails, OR either claim endpoint lies within $[e^{\mathrm{finest}} - u_{\mathrm{ref}},\; e^{\mathrm{finest}} + u_{\mathrm{ref}}]$.

### 7.3 Guarded Safe-Interval Soundness Verdicts (Evaluated Independently for `v15` Finer Certified, `v6` Original, and `v6` Released)

For each archived guarded interval $[s_{\mathrm{lo}}, s_{\mathrm{hi}}]$:
- **Supports guard soundness:** T07 is qualified AND every resolved guarded endpoint lies strictly inside the curved-$Q_2$ reference gap beyond reference uncertainty:
  $$s_{\mathrm{lo}} > e_{\mathrm{lo}}^{\mathrm{finest}} + u_{\mathrm{ref,lo}} \quad (\text{if } s_{\mathrm{lo}} \text{ resolved}) \qquad\text{AND}\qquad s_{\mathrm{hi}} < e_{\mathrm{hi}}^{\mathrm{finest}} - u_{\mathrm{ref,hi}} \quad (\text{if } s_{\mathrm{hi}} \text{ resolved}).$$
- **Contradicts guard soundness (disagreement — valid evidence):** T07 is qualified AND at least one resolved guarded endpoint lies outside the curved-$Q_2$ reference gap beyond reference uncertainty:
  $$s_{\mathrm{lo}} < e_{\mathrm{lo}}^{\mathrm{finest}} - u_{\mathrm{ref,lo}} \qquad\text{OR}\qquad s_{\mathrm{hi}} > e_{\mathrm{hi}}^{\mathrm{finest}} + u_{\mathrm{ref,hi}}.$$
  Report the exact breach magnitude in $f^*$, kHz, and multiples of $u_{\mathrm{ref}}$, and attribute whether the breach arises from same-$\mathbf{k}$ net difference (at $R$ or $X$) or from an off-path / $M$–$R$ extremum shift.
- **Inconclusive (edge-level):** Qualification fails, OR neither resolved endpoint breaches beyond $u_{\mathrm{ref}}$, but at least one resolved endpoint lies within $[e^{\mathrm{finest}} - u_{\mathrm{ref}},\; e^{\mathrm{finest}} + u_{\mathrm{ref}}]$.
- *Note for `v6` released (`[0.2122200100, None]`):* Grade the resolved lower edge `0.2122200100` directly under the rule above and note that the upper edge was already withheld as undetermined by the released drift-toward-claim rule (while separately grading `v6` original's `0.8499623573` and `v15` finer certified's `0.8655626687` for complete transparency).

### 7.4 Off-Path / $M$–$R$ Extremum Stability Verdict (R1.5)

- **Supports $R$/$X$ extremum stability:** On the finest qualified curved-$Q_2$ mesh, neither $M$–$R$ nor the frozen interior multistart search exceeds $f_6^{\mathrm{finest}}(R)$ or falls below $f_7^{\mathrm{finest}}(X)$ by more than $u_{\mathrm{sol}}$.
- **Contradicts $R$/$X$ extremum stability:** A wave vector along $M$–$R$ or in the interior moves band 6 above $f_6^{\mathrm{finest}}(R) + u_{\mathrm{sol}}$ or band 7 below $f_7^{\mathrm{finest}}(X) - u_{\mathrm{sol}}$; report the new extremizing $\mathbf{k}^* / \pi$, the inward shift magnitude (in $f^*$, kHz, and relative to $u_{\mathrm{ref}}$ and archived guard margins), and its impact on Section 7.3.
- **Inconclusive:** Qualification fails or competitor evaluation on `L3_compact` is incomplete.

### 7.5 T19 / R4.2 Modal-Handoff Readiness Verdict

- **Qualified handoff to T19:** T07 passes Section 7.1, confirms that the frozen AMM checker and the qualified curved-$Q_2$ reference resolve the same indexed band 6–7 gap (`below_band = 6`), and writes all predeclared `U_red`, `U_full`, mesh region partitions, and exact core/ligament energy decompositions under `tasks/T07/modal_fields/` with $M$-orthonormality defect $\le 10^{-11}$ and zero NaN/Inf entries.
- **Incomplete handoff:** Any missing modal field or failed qualification check marks the T19 handoff incomplete and blocks downstream positive local-resonance claims until resolved.
