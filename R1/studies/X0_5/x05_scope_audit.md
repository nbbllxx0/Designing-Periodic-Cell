# Task X0_5 — Local-Resonance Scope-Boundary Audit (`R4.2`)

## 1. Executive Summary
- **Audit scope (per binding author directive of 2026-12-18):** Zero FE runs; read-only scope-boundary audit of AMM's built-in single-phase parametric families, constitutive/solver formulation, T19 diagnostic cross-verification, and revised manuscript/supplement/response text.
- **Overclaims of local-resonance coverage found:** `0` (zero affirmative overclaims across all `10` revised manuscript, supplement, and response files).
- **T19 numerical cross-verification:** `55/55` reported numbers in `results.tex`, `supp_body.tex`, and `response_letter.tex` match `tasks/T19/t19_results.json` exactly.
- **Built-in parametric family inventory (identical across `released_v020` and `revised_X0_1`):** `3` single-phase cubic ($O_h$) families (`tpms`, `struts`, `resonator`), `9` geometry kinds, `13` search arms, `2722` atlas grid specs per Poisson ratio (`tpms`: `224`, `struts`: `1395`, `resonator`: `1103`).
- **Excluded physics/geometries absent from `amm/`:** Multi-material coated inclusions (`0` multi-solid hits; `1` docstring hit in `amm/bounds.py:7` states `'two-phase solid + void'`), viscoelastic damping (`0` hits), contact/friction (`0` hits), cantilevered/spiral/chiral internal-resonator geometries (`0` hits).

## 2. Built-in Parametric Families & Constitutive Scope (`amm/`)

| Family | Kinds | Search Arms | Parameters & Validity | Atlas Specs / $\nu_s$ | Structural Topology |
|---|---|---:|---|---:|---|
| `tpms` | `gyroid`, `schwarz_p`, `diamond`, `iwp` | 8 (network, sheet) | `density` $\in [0.06, 0.60]$ (or threshold $t$) | 224 | Single-phase bicontinuous periodic minimal-surface solid ($O_h$, percolating in $x,y,z$) |
| `struts` | `sc`, `bcc`, `octet` | 3 | `r` $\in [0.04, 0.15]$, `R` $\in [0.0, 0.32]$ (`R=0` or `R >= r + 0.03`) | 1395 | Single-phase periodic straight-strut lattice with optional node spheres ($O_h$) |
| `resonator` | `cube_bars`, `sphere_ligaments` | 2 | `cube_bars`: `c` $\in [0.30, 0.86]$, `w` $\in [0.06, 0.36]$, `w <= c - 0.04`; `sphere_ligaments`: `c` $\in [0.12, 0.46]$, `w` $\in [0.06, 0.34]$, `w <= 2c - 0.02` | 1103 | Single-phase central cube/sphere joined symmetrically to all 6 periodic cell faces by 6 straight axial bars/ligaments ($O_h$); **no cantilevered, spiral/chiral, or multi-material coated internal resonator** |

### Constitutive & Solver Scope
- **Solid phases:** Single homogeneous isotropic linear-elastic solid ($E_s, \nu_s, \rho_s$) + void; `4` presets (`PA12`, `Ti6Al4V`, `316L`, `AlSi10Mg`) plus custom single-material `{E, nu, rho}` dict.
- **Bloch formulation:** Undamped Hermitian generalized eigenproblem $K(\mathbf{k})\mathbf{U} = \omega^2 M(\mathbf{k})\mathbf{U}$ in dimensionless $f^* = f a / c_t$, with cubic $O_h$ + time-reversal IBZ reduction and $f^*_{\mathrm{lo}} > 10^{-3}$.
- **Topology gate:** `clean()` keeps only the single largest periodically face-connected component; `certify.py` requires 3-axis percolation (`x, y, z`), `removed_fraction <= 1%`, and `FEATURE_MIN_VOXELS = 3.0` across the load-path bottleneck.
- **Codebase parity (`v0.2.0` vs. `revised_X0_1`):** `family_constants_identical = True`, `units_py_identical = True`, `fem_py_identical = True`.

## 3. Revised Manuscript, Supplement, and Response Audit
- **Total keyword mentions inspected:** `31` across `10` files (`abstract.tex`, `meta.tex`, `highlights.txt`, `main.tex`, `body.tex`, `results.tex`, `supplement.tex`, `supp_body.tex`, `response_letter.tex`, `cover_letter.tex`).
- **Affirmative overclaims of local-resonance coverage:** `0` (the only regex hit matching `demonstrat*...local resonance` is the explicit negative disclaimer `'provides no demonstration of pure subwavelength local resonance'` in `results.tex:359` and `response_letter.tex:369`; the only other regex hit is Reviewer 4's verbatim quoted question in `response_letter.tex:359`).
- **T19 cross-verification:** `55/55` numbers match `tasks/T19/t19_results.json`.

### Scope-Boundary Completeness Checklist (Current Revised Text Before Next Writing Pass)
- `body_sec4_1_states_single_isotropic_solid_scope`: `True`
- `body_sec4_1_excludes_multimaterial_coated_contact_damping`: `True`
- `body_sec4_1_explicitly_excludes_dedicated_internal_resonators_as_future_work`: `False`
- `results_sec7_3_states_no_pure_lr_demonstration`: `True`
- `results_sec7_3_explains_builtin_resonator_family_is_connected_mass_ligament`: `False`
- `results_sec10_scope_mentions_local_resonance_exclusion_and_future_work`: `False`
- `supp_sec13_mentions_scope_boundary_and_future_work`: `False`
- `response_r4_2_mentions_builtin_family_scope_and_future_work`: `False`
- `unqualified_resonators_family_label_in_intro_or_sec4_1`: `body_line_13=True`, `body_line_109=True` — Section 1 (line 13) lists 'resonators' as a family label before Section 4.1 (line 109) defines it as single-phase connected mass-and-bar/ligament cells; qualifying this in Sections 1, 4.1, 7.3, and 10 prevents any reader from mistaking the family label for dedicated subwavelength local resonators.

### Recommended Targeted Scope-Boundary Tightenings for Writer (`FOR_WRITER.md`)
1. Section 1 (body.tex:13) & Section 4.1 (body.tex:107-109): Clarify that the third built-in family ('resonators': cube-and-bar and sphere-and-ligament cells) consists of single-phase straight-connector mass-and-ligament periodic cells targeting Bragg-scattering and coupled structural-resonance gaps, and explicitly state that dedicated single-solid internal-resonator geometries (e.g., cantilevered or chiral/spiral-ligament subwavelength resonators) and multi-material coated-inclusion local-resonance metamaterials lie outside the current release scope (left to future work).
2. Section 7.3 (results.tex:355-370): Retain all verified T19 numbers and the inconclusive/negative local-resonance interpretation intact; add one explicit sentence noting that the straight axial connectors of the built-in mass-and-ligament family couple core translation directly to longitudinal lattice wave propagation, so operation of the checker on a demonstrated pure subwavelength local-resonance band gap remains unestablished and outside the current release scope.
3. Section 10 'Scope of the physical model' (results.tex:400-408): Add an explicit scope-boundary and future-work paragraph stating that AMM's current release targets single-phase isotropic Bragg-scattering and coupled structural-resonance periodic cells (TPMS, struts, and straight-connector mass-and-ligament cells), whereas multi-material coated-inclusion metamaterials, dedicated internal-resonator subwavelength geometries, contact/friction, and viscoelastic damping lie outside current release scope and remain future work.
4. Supplement Section S13.2-S13.3 (supp_body.tex:894-964): Add one brief scope-boundary closing note echoing that AMM's built-in parametric families cover single-phase cubic TPMS, struts, and straight-connector mass-and-ligament cells without multi-material coated inclusions or cantilevered/chiral internal resonators, so pure subwavelength local-resonance demonstration remains outside current release scope (future work).
5. Response Letter Comment R4.2 (response_letter.tex:357-370): Retain stance 'partial'; format with the binding three-block structure (verbatim quote, bold Response, \medskip + bold 'Changes in the revised manuscript:' with indented excerpts); explicitly state the parametric-family and constitutive scope boundary (current release targets single-phase isotropic Bragg/coupled structural-resonance cells; dedicated internal-resonator geometries and multi-material coated-inclusion local-resonance metamaterials are outside current release scope and noted as future work) and acknowledge candidly that operation on a demonstrated pure local-resonance gap remains unestablished.
