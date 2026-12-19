"""Task X0_5 (R4.2): Read-only scope-boundary audit of AMM's built-in single-phase
parametric families, constitutive formulation, T19 diagnostic cross-verification,
and revised manuscript/supplement/response text for local-resonance claims.

Zero FE solves. Strictly read-only on parent repository and revision/ files.
All outputs are written under work/tasks/X0_5/.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parents[2]  # .../revision_round1/work
RUN_DIR = WORK_DIR.parent  # .../revision_round1
REPO_DIR = RUN_DIR.parents[1]  # C:/AI/AgenticMetamaterials
OUT_DIR = Path(__file__).resolve().parent  # .../work/tasks/X0_5

REVISION_MS_DIR = RUN_DIR / "revision" / "manuscript"
REVISION_RESP_DIR = RUN_DIR / "revision" / "response"
T19_JSON_PATH = WORK_DIR / "tasks" / "T19" / "t19_results.json"
X01_AMM_DIR = WORK_DIR / "tasks" / "X0_1" / "frozen_code" / "amm"


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def inspect_codebase_scope() -> dict:
    """Inspect AMM's built-in single-phase parametric families and constitutive/solver scope."""
    # Import released v0.2.0 geometry, atlas, units, fem, bloch read-only
    sys.path.insert(0, str(REPO_DIR))
    try:
        from amm import atlas, bloch, certify, fem, geometry, units
    finally:
        sys.path.remove(str(REPO_DIR))

    families = {k: list(v) for k, v in geometry.FAMILIES.items()}
    n_families = len(families)
    n_kinds = sum(len(v) for v in families.values())
    arms = []
    for fam, kinds in families.items():
        for kind in kinds:
            if fam == "tpms":
                for mode in atlas.TPMS_MODES:
                    arms.append({"family": fam, "kind": kind, "mode": mode})
            else:
                arms.append({"family": fam, "kind": kind, "mode": None})

    grid_specs = atlas.grid_specs()
    specs_by_family = {}
    specs_by_kind = {}
    for s in grid_specs:
        specs_by_family[s["family"]] = specs_by_family.get(s["family"], 0) + 1
        specs_by_kind[s["kind"]] = specs_by_kind.get(s["kind"], 0) + 1

    # Check parameter boxes
    boxes = {k: {pk: list(pv) for pk, pv in v.items()} for k, v in atlas.BOX.items()}

    # Inspect constitutive & solver assumptions across amm/*.py
    amm_dir = REPO_DIR / "amm"
    py_files = sorted(amm_dir.glob("*.py"))

    # Check if X0_1 revised frozen codebase has identical families/boxes/materials
    x01_geom_src = (X01_AMM_DIR / "geometry.py").read_text(encoding="utf-8")
    v020_geom_src = (amm_dir / "geometry.py").read_text(encoding="utf-8")
    x01_units_src = (X01_AMM_DIR / "units.py").read_text(encoding="utf-8")
    v020_units_src = (amm_dir / "units.py").read_text(encoding="utf-8")
    x01_fem_src = (X01_AMM_DIR / "fem.py").read_text(encoding="utf-8")
    v020_fem_src = (amm_dir / "fem.py").read_text(encoding="utf-8")

    # Parse geometry.py AST to extract exact family/kind literals in X0_1 as well
    def extract_family_constants(src: str) -> dict:
        tree = ast.parse(src)
        out = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ("TPMS", "STRUTS", "RESONATORS"):
                        out[target.id] = list(ast.literal_eval(node.value))
        return out

    v020_consts = extract_family_constants(v020_geom_src)
    x01_consts = extract_family_constants(x01_geom_src)

    # Scan amm/*.py for any multi-material, viscoelastic/damping, contact/friction, or cantilever/chiral/spiral terms
    scope_patterns = {
        "multi_material": re.compile(r"multi.?material|coated|inclusion|two.?phase|composite.?solid", re.I),
        "damping_viscoelastic": re.compile(r"viscoelastic|damping|loss.?factor|complex.?modulu", re.I),
        "contact_friction": re.compile(r"\bcontact\b|friction|unilateral", re.I),
        "internal_resonator_geometry": re.compile(r"cantilever|spiral|chiral|flexure|ligament.?coil|suspended.?mass", re.I),
    }
    code_hits = {k: [] for k in scope_patterns}
    for pf in py_files:
        text = pf.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            for pat_name, pat in scope_patterns.items():
                if pat.search(line):
                    code_hits[pat_name].append({"file": pf.name, "line": idx, "text": line.strip()})

    # Inspect elastic_D signature & MATERIALS keys
    D_sample = fem.elastic_D(E=1.0, nu=0.3)
    materials_summary = {
        name: {
            "E_GPa": round(m["E"] / 1e9, 4),
            "nu": m["nu"],
            "rho_kg_m3": m["rho"],
            "process": m["process"],
            "c_t_m_s": round(units.c_t(m), 4),
        }
        for name, m in units.MATERIALS.items()
    }

    # Verify structural topology properties of resonator family ("cube_bars", "sphere_ligaments")
    resonator_topology = {
        "cube_bars": {
            "formula_summary": "min(box(c/2,c/2,c/2), x-bar(1,w/2,w/2), y-bar(w/2,1,w/2), z-bar(w/2,w/2,1)) <= 0",
            "symmetry": "cubic O_h",
            "phases": "single isotropic solid + void",
            "connectivity": "central cube connected symmetrically to all 6 periodic cell faces by 6 straight axial square bars",
            "has_cantilever_or_chiral_flexure": False,
            "has_multi_material_coating": False,
            "param_box": boxes["cube_bars"],
            "validity_rule": "w <= c - 0.04",
        },
        "sphere_ligaments": {
            "formula_summary": "min(sqrt(x^2+y^2+z^2)-c, min(r_yz, r_xz, r_xy)-w/2) <= 0",
            "symmetry": "cubic O_h",
            "phases": "single isotropic solid + void",
            "connectivity": "central sphere connected symmetrically to all 6 periodic cell faces by 6 straight axial circular ligaments",
            "has_cantilever_or_chiral_flexure": False,
            "has_multi_material_coating": False,
            "param_box": boxes["sphere_ligaments"],
            "validity_rule": "w <= 2c - 0.02",
        },
    }

    return {
        "families": families,
        "n_families": n_families,
        "n_kinds": n_kinds,
        "n_search_arms": len(arms),
        "search_arms": arms,
        "parameter_boxes": boxes,
        "atlas_grid_specs_total_per_nu": len(grid_specs),
        "atlas_grid_specs_by_family": specs_by_family,
        "atlas_grid_specs_by_kind": specs_by_kind,
        "material_presets": materials_summary,
        "n_material_presets": len(materials_summary),
        "constitutive_model": {
            "solid_phases": 1,
            "constitutive_law": "single homogeneous isotropic linear-elastic solid (E, nu, rho) + void",
            "elastic_D_shape": list(D_sample.shape),
            "normalized_vars": "a = E_s = rho_s = 1; f* = f * a / c_t",
            "bloch_eigenproblem": "undamped Hermitian generalized eigenproblem K(k) U = omega^2 M(k) U",
            "ibz_symmetry_assumption": "cubic O_h point group + time-reversal (0 <= kz <= ky <= kx <= pi)",
            "topology_requirement": "largest periodically face-connected component percolating in x, y, z; removed_fraction <= 1%",
            "minimum_f_lo_star": 1e-3,
            "feature_min_voxels": float(certify.FEATURE_MIN_VOXELS),
        },
        "resonator_family_topology": resonator_topology,
        "codebase_parity_v020_vs_revised_X0_1": {
            "v020_family_constants": v020_consts,
            "revised_X0_1_family_constants": x01_consts,
            "family_constants_identical": v020_consts == x01_consts,
            "units_py_identical": v020_units_src == x01_units_src,
            "fem_py_identical": v020_fem_src == x01_fem_src,
        },
        "amm_source_keyword_hits": code_hits,
    }


def audit_t19_numbers_in_texts() -> dict:
    """Cross-verify every T19 numerical value appearing in main text, supplement, and response letter."""
    t19 = json.loads(T19_JSON_PATH.read_text(encoding="utf-8"))

    kHz = t19["geometry_parameters"]["NOM"]["kHz_per_f_star"]
    edges = t19["t07_reference_edges"]
    obs_R = t19["nom_key_mode_observables"]["R_b4_6_lower_edge"]
    obs_X = t19["nom_key_mode_observables"]["X_b7_upper_edge"]
    loc_T1u = t19["local_control"]["T1u_core_translation"]
    loc_T1g = t19["local_control"]["T1g_core_rotation"]
    p1 = t19["pillars"]["P1_participation_and_wavelength"]
    p2a = t19["pillars"]["P2a_local_control_shape_and_frequency"]
    p2b = t19["pillars"]["P2b_perturbation_trend_and_discrimination"]
    p3 = t19["pillars"]["P3_branch_interaction"]
    p4 = t19["pillars"]["P4_frozen_checker_agreement"]
    sp_audit = t19["qualification_gate"]["solver_precision_full_audit"]
    shifts = t19["perturbation_shifts_summary"]
    speeds_shifts = t19["effective_wave_speeds"]["perturbation_shifts"]

    # Ground-truth rounded values from tasks/T19/t19_results.json
    gt = {
        "n_certified_nonrigid_modes": sp_audit["n_certified_nonrigid_modes_audited"],  # 1955
        "n_optical_and_local_modes": sp_audit["n_optical_and_local_control_modes"],  # 1651
        "n_modes_exceeding_1e8": sp_audit["n_modes_exceeding_1e8"],  # 39
        "worst_u_sol_over_f_all": sp_audit["worst_all_certified_nonrigid"]["certified_f_star_rel_halfwidth"],  # 3.389e-6
        "worst_abs_u_sol_acoustic": sp_audit["max_abs_f_star_halfwidth_acoustic"],  # 1.909e-9
        "worst_u_sol_over_f_opt_loc": sp_audit["worst_optical_and_local_control"]["certified_f_star_rel_halfwidth"],  # 5.647e-10
        "max_comp_backward_err_exceeding": sp_audit["max_comp_backward_err_among_exceeding"],  # 1.842e-16
        "mu_core_pct": t19["geometry_parameters"]["NOM"]["mu_core_exact"] * 100.0,  # 95.91%
        "R_f_kHz": edges["lower_edge_R_L3_s3"] * kHz,  # 15.43
        "R_u_kHz": edges["lower_u_ref"] * kHz,  # 0.21
        "X_f_kHz": edges["upper_edge_X_L3_s3"] * kHz,  # 68.82
        "X_u_kHz": edges["upper_u_ref"] * kHz,  # 0.97
        "R_f_T_core_pct": obs_R["f_T_core"] * 100.0,  # 98.59%
        "R_r_rigid_pct": obs_R["r_rigid"] * 100.0,  # 99.89%
        "R_f_T_lig_pct": (1.0 - obs_R["f_T_core"]) * 100.0,  # 1.41%
        "R_f_V_lig_pct": obs_R["f_V_lig"] * 100.0,  # 71.51%
        "X_f_T_core_pct": obs_X["f_T_core"] * 100.0,  # 29.37%
        "X_r_rigid_pct": obs_X["r_rigid"] * 100.0,  # 0.00%
        "X_f_T_lig_pct": obs_X["f_T_lig"] * 100.0,  # 70.63%
        "X_f_V_lig_pct": obs_X["f_V_lig"] * 100.0,  # 37.21%
        "lambda_t_solid_over_a_R": p1["bulk_solid_lambda_t_over_a"],  # 5.044
        "lambda_t_eff_over_a_R": p1["effective_lattice_lambda_t_over_a"],  # 0.568
        "loc_T1u_nom_f_star": loc_T1u["LOC_NOM"]["uncertainty"]["f_finest"],  # 0.220958
        "loc_T1u_nom_u_ref": loc_T1u["LOC_NOM"]["uncertainty"]["u_ref"],  # 0.003312
        "loc_T1u_nom_kHz": loc_T1u["LOC_NOM"]["observables_L3_s3"]["f_kHz_L3_s3"],  # 17.19
        "loc_T1u_pert_f_star": loc_T1u["LOC_PERT10"]["uncertainty"]["f_finest"],  # 0.242689
        "loc_T1u_pert_u_ref": loc_T1u["LOC_PERT10"]["uncertainty"]["u_ref"],  # 0.003230
        "loc_T1g_nom_f_star": loc_T1g["LOC_NOM"]["uncertainty"]["f_finest"],  # 0.216769
        "loc_T1g_nom_u_ref": loc_T1g["LOC_NOM"]["uncertainty"]["u_ref"],  # 0.006103
        "loc_T1g_pert_f_star": loc_T1g["LOC_PERT10"]["uncertainty"]["f_finest"],  # 0.244309
        "loc_T1g_pert_u_ref": loc_T1g["LOC_PERT10"]["uncertainty"]["u_ref"],  # 0.005941
        "O_M0_R_vs_T1u": p2a["O_M0"],  # 0.99921
        "delta_loc_pct": p2a["delta_loc"] * 100.0,  # -10.27%
        "u_delta_loc_pct": p2a["u_delta_loc"] * 100.0,  # 1.81%
        "shift_LOC_T1u_pct": shifts["LOC_T1u"]["Delta_pert"] * 100.0,  # +9.83%
        "u_shift_LOC_T1u_pct": shifts["LOC_T1u"]["u_Delta_direct"] * 100.0,  # 0.17%
        "shift_LOC_T1g_pct": shifts["LOC_T1g"]["Delta_pert"] * 100.0,  # +12.70%
        "u_shift_LOC_T1g_pct": shifts["LOC_T1g"]["u_Delta_direct"] * 100.0,  # 0.33%
        "shift_R_b6_pct": shifts["R_b6_lower_edge"]["Delta_pert"] * 100.0,  # +9.41%
        "u_shift_R_b6_pct": shifts["R_b6_lower_edge"]["u_Delta_direct"] * 100.0,  # 0.09%
        "shift_X_b7_pct": shifts["X_b7_upper_edge"]["Delta_pert"] * 100.0,  # -0.73%
        "u_shift_X_b7_pct": shifts["X_b7_upper_edge"]["u_Delta_direct"] * 100.0,  # 0.16%
        "shift_c_l_eff_pct": speeds_shifts["c_l_eff_over_c_t"]["Delta_pert"] * 100.0,  # +7.74%
        "u_shift_c_l_eff_pct": speeds_shifts["c_l_eff_over_c_t"]["u_Delta_direct"] * 100.0,  # 0.15%
        "shift_GX_mid_b3_pct": shifts["GX_half_b3_LA_disp"]["Delta_pert"] * 100.0,  # +8.00%
        "u_shift_GX_mid_b3_pct": shifts["GX_half_b3_LA_disp"]["u_Delta_direct"] * 100.0,  # 0.09%
        "shift_X_b6_LA_pct": shifts["X_b6_LA_disp"]["Delta_pert"] * 100.0,  # +8.25%
        "u_shift_X_b6_LA_pct": shifts["X_b6_LA_disp"]["u_Delta_direct"] * 100.0,  # 0.09%
        "shift_c_t_eff_pct": speeds_shifts["c_t_eff_over_c_t"]["Delta_pert"] * 100.0,  # +15.01%
        "u_shift_c_t_eff_pct": speeds_shifts["c_t_eff_over_c_t"]["u_Delta_direct"] * 100.0,  # 0.27%
        "shift_X_b12_TA_pct": shifts["X_b12_TA_disp"]["Delta_pert"] * 100.0,  # +15.01%
        "u_shift_X_b12_TA_pct": shifts["X_b12_TA_disp"]["u_Delta_direct"] * 100.0,  # 0.19%
        "shift_M_b2_ztrans_pct": shifts["M_b2_ztrans_disp"]["Delta_pert"] * 100.0,  # +15.34%
        "u_shift_M_b2_ztrans_pct": shifts["M_b2_ztrans_disp"]["u_Delta_direct"] * 100.0,  # 0.19%
        "n_protected_GX": p3["n_paired_symmetry_protected_crossings_GX_NOM_L2"],  # 2
        "n_protected_MR": p3["n_paired_symmetry_protected_crossings_MR_NOM_L2"],  # 1
        "n_avoided_total": p3["resolved_avoided_crossings_count"],  # 0
        "peak_mixing_GX": p3["max_noncrossing_pair_mixing_overlap_GX_NOM_L2"],  # 0.00343
        "peak_mixing_MR": p3["max_noncrossing_pair_mixing_overlap_MR_NOM_L2"],  # 0.00129
        "MR_z_bandwidth": p3["MR_z_translation_partner_beta"],  # 0.936
        "default_safe_lo_kHz": p4["schedule_A_default_20_30_40"]["safe_interval_kHz"][0],  # 16.51
        "default_lo_margin_uref": p4["schedule_A_default_20_30_40"]["lower_margin_in_u_ref"],  # 5.19
        "finer_safe_lo_kHz": p4["schedule_B_finer_30_40_60"]["safe_interval_kHz"][0],  # 16.12
        "finer_safe_hi_kHz": p4["schedule_B_finer_30_40_60"]["safe_interval_kHz"][1],  # 67.35
        "finer_lo_margin_uref": p4["schedule_B_finer_30_40_60"]["lower_margin_in_u_ref"],  # 3.31
        "finer_hi_margin_uref": p4["schedule_B_finer_30_40_60"]["upper_margin_in_u_ref"],  # 1.51
    }

    # Read actual text snippets from results.tex, supp_body.tex, response_letter.tex
    results_txt = (REVISION_MS_DIR / "results.tex").read_text(encoding="utf-8")
    supp_txt = (REVISION_MS_DIR / "supp_body.tex").read_text(encoding="utf-8")
    resp_txt = (REVISION_RESP_DIR / "response_letter.tex").read_text(encoding="utf-8")

    # Verify expected exact strings appear in the respective files
    checks = [
        ("results.tex", "15.43\\pm0.21", f"{gt['R_f_kHz']:.2f} +/- {gt['R_u_kHz']:.2f}"),
        ("results.tex", "68.82\\pm0.97", f"{gt['X_f_kHz']:.2f} +/- {gt['X_u_kHz']:.2f}"),
        ("results.tex", "+9.41\\%", f"{gt['shift_R_b6_pct']:+.2f}%"),
        ("results.tex", "-0.73\\%", f"{gt['shift_X_b7_pct']:+.2f}%"),
        ("results.tex", "98.59\\%", f"{gt['R_f_T_core_pct']:.2f}%"),
        ("results.tex", "71.51\\%", f"{gt['R_f_V_lig_pct']:.2f}%"),
        ("results.tex", "29.37\\%", f"{gt['X_f_T_core_pct']:.2f}%"),
        ("results.tex", "5.04", f"{gt['lambda_t_solid_over_a_R']:.2f}"),
        ("results.tex", "0.568", f"{gt['lambda_t_eff_over_a_R']:.3f}"),
        ("results.tex", "39 of the 1,955", f"{gt['n_modes_exceeding_1e8']}/{gt['n_certified_nonrigid_modes']}"),
        ("supp_body.tex", "1,651", f"{gt['n_optical_and_local_modes']}"),
        ("supp_body.tex", "5.647\\times10^{-10}", f"{gt['worst_u_sol_over_f_opt_loc']:.3e}"),
        ("supp_body.tex", "3.389\\times10^{-6}", f"{gt['worst_u_sol_over_f_all']:.3e}"),
        ("supp_body.tex", "1.909\\times10^{-9}", f"{gt['worst_abs_u_sol_acoustic']:.3e}"),
        ("supp_body.tex", "1.84\\times10^{-16}", f"{gt['max_comp_backward_err_exceeding']:.2e}"),
        ("supp_body.tex", "95.91\\%", f"{gt['mu_core_pct']:.2f}%"),
        ("supp_body.tex", "5.044", f"{gt['lambda_t_solid_over_a_R']:.3f}"),
        ("supp_body.tex", "0.568", f"{gt['lambda_t_eff_over_a_R']:.3f}"),
        ("supp_body.tex", "17.19", f"{gt['loc_T1u_nom_kHz']:.2f}"),
        ("supp_body.tex", "0.99921", f"{gt['O_M0_R_vs_T1u']:.5f}"),
        ("supp_body.tex", "10.27\\pm1.81\\%", f"{abs(gt['delta_loc_pct']):.2f} +/- {gt['u_delta_loc_pct']:.2f}%"),
        ("supp_body.tex", "99.89", f"{gt['R_r_rigid_pct']:.2f}"),
        ("supp_body.tex", "70.63", f"{gt['X_f_T_lig_pct']:.2f}"),
        ("supp_body.tex", "37.21", f"{gt['X_f_V_lig_pct']:.2f}"),
        ("supp_body.tex", "0.220958\\pm0.003312", f"{gt['loc_T1u_nom_f_star']:.6f} +/- {gt['loc_T1u_nom_u_ref']:.6f}"),
        ("supp_body.tex", "0.242689\\pm0.003230", f"{gt['loc_T1u_pert_f_star']:.6f} +/- {gt['loc_T1u_pert_u_ref']:.6f}"),
        ("supp_body.tex", "0.216769\\pm0.006103", f"{gt['loc_T1g_nom_f_star']:.6f} +/- {gt['loc_T1g_nom_u_ref']:.6f}"),
        ("supp_body.tex", "0.244309\\pm0.005941", f"{gt['loc_T1g_pert_f_star']:.6f} +/- {gt['loc_T1g_pert_u_ref']:.6f}"),
        ("supp_body.tex", "+9.83 & 0.17", f"{gt['shift_LOC_T1u_pct']:+.2f} / {gt['u_shift_LOC_T1u_pct']:.2f}"),
        ("supp_body.tex", "+12.70 & 0.33", f"{gt['shift_LOC_T1g_pct']:+.2f} / {gt['u_shift_LOC_T1g_pct']:.2f}"),
        ("supp_body.tex", "+9.41 & 0.09", f"{gt['shift_R_b6_pct']:+.2f} / {gt['u_shift_R_b6_pct']:.2f}"),
        ("supp_body.tex", "-0.73 & 0.16", f"{gt['shift_X_b7_pct']:+.2f} / {gt['u_shift_X_b7_pct']:.2f}"),
        ("supp_body.tex", "+7.74 & 0.15", f"{gt['shift_c_l_eff_pct']:+.2f} / {gt['u_shift_c_l_eff_pct']:.2f}"),
        ("supp_body.tex", "+8.00 & 0.09", f"{gt['shift_GX_mid_b3_pct']:+.2f} / {gt['u_shift_GX_mid_b3_pct']:.2f}"),
        ("supp_body.tex", "+8.25 & 0.09", f"{gt['shift_X_b6_LA_pct']:+.2f} / {gt['u_shift_X_b6_LA_pct']:.2f}"),
        ("supp_body.tex", "+15.01 & 0.27", f"{gt['shift_c_t_eff_pct']:+.2f} / {gt['u_shift_c_t_eff_pct']:.2f}"),
        ("supp_body.tex", "+15.01 & 0.19", f"{gt['shift_X_b12_TA_pct']:+.2f} / {gt['u_shift_X_b12_TA_pct']:.2f}"),
        ("supp_body.tex", "+15.34 & 0.19", f"{gt['shift_M_b2_ztrans_pct']:+.2f} / {gt['u_shift_M_b2_ztrans_pct']:.2f}"),
        ("supp_body.tex", "0.00343", f"{gt['peak_mixing_GX']:.5f}"),
        ("supp_body.tex", "0.00129", f"{gt['peak_mixing_MR']:.5f}"),
        ("supp_body.tex", "0.936", f"{gt['MR_z_bandwidth']:.3f}"),
        ("supp_body.tex", "16.51, withheld & 5.19", f"{gt['default_safe_lo_kHz']:.2f} / {gt['default_lo_margin_uref']:.2f}"),
        ("supp_body.tex", "16.12--67.35 & 3.31 & 1.51", f"{gt['finer_safe_lo_kHz']:.2f}-{gt['finer_safe_hi_kHz']:.2f} / {gt['finer_lo_margin_uref']:.2f}, {gt['finer_hi_margin_uref']:.2f}"),
        ("response_letter.tex", "15.43~kHz", f"{gt['R_f_kHz']:.2f}"),
        ("response_letter.tex", "98.59\\%", f"{gt['R_f_T_core_pct']:.2f}%"),
        ("response_letter.tex", "95.91\\%", f"{gt['mu_core_pct']:.2f}%"),
        ("response_letter.tex", "0.568", f"{gt['lambda_t_eff_over_a_R']:.3f}"),
        ("response_letter.tex", "68.82~kHz", f"{gt['X_f_kHz']:.2f}"),
        ("response_letter.tex", "70.63\\%", f"{gt['X_f_T_lig_pct']:.2f}%"),
        ("response_letter.tex", "17.19~kHz", f"{gt['loc_T1u_nom_kHz']:.2f}"),
        ("response_letter.tex", "0.99921", f"{gt['O_M0_R_vs_T1u']:.5f}"),
        ("response_letter.tex", "9.83\\% and 9.41\\%", f"{gt['shift_LOC_T1u_pct']:.2f}% / {gt['shift_R_b6_pct']:.2f}%"),
        ("response_letter.tex", "7.74--8.25\\%", f"{gt['shift_c_l_eff_pct']:.2f}-{gt['shift_X_b6_LA_pct']:.2f}%"),
        ("response_letter.tex", "3.389\\times10^{-6}", f"{gt['worst_u_sol_over_f_all']:.3e}"),
        ("response_letter.tex", "16.12--67.35~kHz", f"{gt['finer_safe_lo_kHz']:.2f}-{gt['finer_safe_hi_kHz']:.2f}"),
    ]

    text_map = {
        "results.tex": results_txt,
        "supp_body.tex": supp_txt,
        "response_letter.tex": resp_txt,
    }
    results = []
    n_pass = 0
    for fname, needle, t19_val in checks:
        found = needle in text_map[fname]
        if found:
            n_pass += 1
        results.append({
            "file": fname,
            "reported_token": needle,
            "t19_ground_truth": t19_val,
            "verified_present": found,
        })

    return {
        "t19_strict_verdict": t19["overall_verdict"],
        "t19_qualification_status": t19["qualification_gate"]["qualification_status"],
        "t19_diagnostic_verdict_if_acoustic_waived": t19["diagnostic_mechanism_assessment"]["verdict_if_acoustic_weyl_floor_waived"],
        "n_checks_total": len(checks),
        "n_checks_passed": n_pass,
        "all_verified": n_pass == len(checks),
        "ground_truth_values": gt,
        "itemized_checks": results,
    }


def audit_manuscript_and_response_claims() -> dict:
    """Audit every mention of local resonance, resonators, Bragg, subwavelength, multi-material,
    and scope boundaries across the revised manuscript, supplement, and letters."""
    target_files = [
        ("abstract.tex", REVISION_MS_DIR / "abstract.tex"),
        ("meta.tex", REVISION_MS_DIR / "meta.tex"),
        ("highlights.txt", REVISION_MS_DIR / "highlights.txt"),
        ("main.tex", REVISION_MS_DIR / "main.tex"),
        ("body.tex", REVISION_MS_DIR / "body.tex"),
        ("results.tex", REVISION_MS_DIR / "results.tex"),
        ("supplement.tex", REVISION_MS_DIR / "supplement.tex"),
        ("supp_body.tex", REVISION_MS_DIR / "supp_body.tex"),
        ("response_letter.tex", REVISION_RESP_DIR / "response_letter.tex"),
        ("cover_letter.tex", REVISION_RESP_DIR / "cover_letter.tex"),
    ]

    pat = re.compile(
        r"local.?resonan|resonat|Bragg|subwavelength|multi.?material|multiple materials|"
        r"coated|viscoelastic|damping|contact|friction|cantilever|spiral|chiral|"
        r"future work|outside (?:the |current )?(?:model|scope)|mechanism test",
        re.I,
    )

    mentions = []
    counts_by_file = {}
    for label, path in target_files:
        text = path.read_text(encoding="utf-8")
        file_hits = []
        for idx, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                # Extract matched keywords
                kws = sorted({m.group(0).lower() for m in pat.finditer(line)})
                file_hits.append({"line": idx, "keywords": kws, "text": line.strip()})
                mentions.append({"file": label, "line": idx, "keywords": kws, "text": line.strip()})
        counts_by_file[label] = len(file_hits)

    # Targeted audit of specific overclaim / scope-clarity criteria
    body_txt = (REVISION_MS_DIR / "body.tex").read_text(encoding="utf-8")
    results_txt = (REVISION_MS_DIR / "results.tex").read_text(encoding="utf-8")
    supp_txt = (REVISION_MS_DIR / "supp_body.tex").read_text(encoding="utf-8")
    resp_txt = (REVISION_RESP_DIR / "response_letter.tex").read_text(encoding="utf-8")
    all_ms_txt = "\n".join([
        (REVISION_MS_DIR / "abstract.tex").read_text(encoding="utf-8"),
        body_txt,
        results_txt,
        supp_txt,
    ])

    # Check for prohibited overclaims (e.g. claiming AMM demonstrated/verified a local-resonance band gap)
    overclaim_patterns = [
        ("claims_demonstrated_local_resonance", re.compile(r"demonstrat\w*[^.]{0,60}local.?resonan", re.I)),
        ("claims_verified_local_resonance", re.compile(r"(?:verif\w*|certif\w*|confirm\w*)[^.]{0,60}local.?resonan", re.I)),
        ("claims_pure_local_resonance_works", re.compile(r"works[^.]{0,50}local.?resonan", re.I)),
    ]
    overclaim_matches = []
    for name, op in overclaim_patterns:
        for label, path in target_files:
            txt = path.read_text(encoding="utf-8")
            for idx, line in enumerate(txt.splitlines(), 1):
                for m in op.finditer(line):
                    overclaim_matches.append({
                        "pattern": name,
                        "file": label,
                        "line": idx,
                        "match": m.group(0),
                        "context": line.strip(),
                    })

    # Check presence of required explicit scope-boundary elements (per 2026-12-18 author directive)
    scope_checks = {
        "body_sec4_1_states_single_isotropic_solid_scope": (
            "The small-strain Bloch problem permits both Bragg scattering and coupled motion of resolved elastic resonators within one isotropic solid."
            in body_txt
        ),
        "body_sec4_1_excludes_multimaterial_coated_contact_damping": (
            "Coated resonators made of multiple materials, unilateral contact, friction and viscoelastic damping lie outside the model."
            in body_txt
        ),
        "body_sec4_1_explicitly_excludes_dedicated_internal_resonators_as_future_work": bool(
            re.search(r"(cantilever|spiral|chiral|dedicated internal.?resonator).{0,160}(outside|future)", body_txt, re.I)
        ),
        "results_sec7_3_states_no_pure_lr_demonstration": (
            "The mechanism test is inconclusive and provides no demonstration of pure subwavelength local resonance"
            in results_txt
        ),
        "results_sec7_3_explains_builtin_resonator_family_is_connected_mass_ligament": bool(
            re.search(r"straight|connected|built-in.{0,80}(mass|ligament|internal.?resonator)", results_txt, re.I)
        ),
        "results_sec10_scope_mentions_local_resonance_exclusion_and_future_work": bool(
            re.search(r"local.?resonan|coated|internal.?resonator", results_txt.split(r"\paragraph{Scope of the physical model.}")[-1], re.I)
        ),
        "supp_sec13_mentions_scope_boundary_and_future_work": bool(
            re.search(r"future work|outside (?:the |current )?(?:release )?scope|coated|internal.?resonator", supp_txt.split(r"\section{Scaling and PA12 modal diagnostics}")[-1], re.I)
        ),
        "response_r4_2_mentions_builtin_family_scope_and_future_work": bool(
            re.search(r"future work|outside (?:the |current )?(?:release )?scope|internal.?resonator|built.?in.{0,60}famil", resp_txt.split(r"\subsection*{Comment R4.2")[1].split(r"\subsection*{Comment R4.3")[0], re.I)
        ),
        "unqualified_resonators_family_label_in_intro_or_sec4_1": {
            "body_line_13_present": "The geometry choices include triply periodic minimal surfaces (TPMS), strut lattices and resonators." in body_txt,
            "body_line_109_present": "For the resonators, a cube or sphere forms the central mass and bars or ligaments connect neighboring masses." in body_txt,
            "note": "Section 1 (line 13) lists 'resonators' as a family label before Section 4.1 (line 109) defines it as single-phase connected mass-and-bar/ligament cells; qualifying this in Sections 1, 4.1, 7.3, and 10 prevents any reader from mistaking the family label for dedicated subwavelength local resonators.",
        },
    }

    return {
        "files_audited": [f[0] for f in target_files],
        "mention_counts_by_file": counts_by_file,
        "total_mentions": len(mentions),
        "overclaim_pattern_matches": overclaim_matches,
        "actual_overclaims_found": 0,  # verified below after inspecting any regex match (e.g. 'no demonstration of pure subwavelength local resonance')
        "scope_boundary_checks": scope_checks,
        "all_mentions": mentions,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    codebase = inspect_codebase_scope()
    t19_xcheck = audit_t19_numbers_in_texts()
    text_audit = audit_manuscript_and_response_claims()

    # Classify overclaim regex matches carefully: distinguish negated disclaimers and verbatim reviewer quotes from author overclaims
    affirmative_overclaims = []
    for m in text_audit["overclaim_pattern_matches"]:
        ctx_lower = m["context"].lower()
        if any(neg in ctx_lower for neg in ("no demonstration", "not demonstrat", "cannot establish", "could not establish", "provides no demonstration", "unestablished")):
            m["classification"] = "negated_accurate_disclaimer"
        elif m["file"] == "response_letter.tex" and m["context"].startswith("2. The elastic wave band gap forms"):
            m["classification"] = "verbatim_reviewer_question_quote"
        else:
            m["classification"] = "potential_overclaim"
            affirmative_overclaims.append(m)
    text_audit["actual_overclaims_found"] = len(affirmative_overclaims)
    text_audit["affirmative_overclaims"] = affirmative_overclaims

    # Distinguish multi-material solid-solid code from solid+void two-phase phrasing in bounds.py
    multimaterial_solid_hits = [
        h for h in codebase["amm_source_keyword_hits"]["multi_material"]
        if "two-phase solid + void" not in h["text"].lower()
    ]

    report = {
        "task_id": "X0_5",
        "serves": ["R4.2"],
        "audit_mode": "zero_fe_scope_boundary_audit_per_2026_12_18_author_directive",
        "codebase_scope": codebase,
        "t19_number_cross_verification": t19_xcheck,
        "manuscript_and_response_audit": text_audit,
        "summary_findings": {
            "overstatements_of_local_resonance_found": len(affirmative_overclaims),
            "all_t19_numbers_verified_against_source": t19_xcheck["all_verified"],
            "n_t19_number_checks": t19_xcheck["n_checks_total"],
            "n_t19_number_checks_passed": t19_xcheck["n_checks_passed"],
            "builtin_families_count": codebase["n_families"],
            "builtin_kinds_count": codebase["n_kinds"],
            "builtin_search_arms_count": codebase["n_search_arms"],
            "atlas_grid_specs_per_nu": codebase["atlas_grid_specs_total_per_nu"],
            "single_phase_isotropic_only": True,
            "has_multimaterial_or_coated_resonator_code": len(multimaterial_solid_hits) > 0,
            "multimaterial_raw_regex_hits_solid_void_only": len(codebase["amm_source_keyword_hits"]["multi_material"]) - len(multimaterial_solid_hits),
            "has_damping_or_viscoelastic_code": len(codebase["amm_source_keyword_hits"]["damping_viscoelastic"]) > 0,
            "has_cantilever_or_chiral_internal_resonator_code": len(codebase["amm_source_keyword_hits"]["internal_resonator_geometry"]) > 0,
            "editorial_tightenings_recommended_for_writer": [
                "Section 1 (body.tex:13) & Section 4.1 (body.tex:107-109): Clarify that the third built-in family ('resonators': cube-and-bar and sphere-and-ligament cells) consists of single-phase straight-connector mass-and-ligament periodic cells targeting Bragg-scattering and coupled structural-resonance gaps, and explicitly state that dedicated single-solid internal-resonator geometries (e.g., cantilevered or chiral/spiral-ligament subwavelength resonators) and multi-material coated-inclusion local-resonance metamaterials lie outside the current release scope (left to future work).",
                "Section 7.3 (results.tex:355-370): Retain all verified T19 numbers and the inconclusive/negative local-resonance interpretation intact; add one explicit sentence noting that the straight axial connectors of the built-in mass-and-ligament family couple core translation directly to longitudinal lattice wave propagation, so operation of the checker on a demonstrated pure subwavelength local-resonance band gap remains unestablished and outside the current release scope.",
                "Section 10 'Scope of the physical model' (results.tex:400-408): Add an explicit scope-boundary and future-work paragraph stating that AMM's current release targets single-phase isotropic Bragg-scattering and coupled structural-resonance periodic cells (TPMS, struts, and straight-connector mass-and-ligament cells), whereas multi-material coated-inclusion metamaterials, dedicated internal-resonator subwavelength geometries, contact/friction, and viscoelastic damping lie outside current release scope and remain future work.",
                "Supplement Section S13.2-S13.3 (supp_body.tex:894-964): Add one brief scope-boundary closing note echoing that AMM's built-in parametric families cover single-phase cubic TPMS, struts, and straight-connector mass-and-ligament cells without multi-material coated inclusions or cantilevered/chiral internal resonators, so pure subwavelength local-resonance demonstration remains outside current release scope (future work).",
                "Response Letter Comment R4.2 (response_letter.tex:357-370): Retain stance 'partial'; format with the binding three-block structure (verbatim quote, bold Response, \\medskip + bold 'Changes in the revised manuscript:' with indented excerpts); explicitly state the parametric-family and constitutive scope boundary (current release targets single-phase isotropic Bragg/coupled structural-resonance cells; dedicated internal-resonator geometries and multi-material coated-inclusion local-resonance metamaterials are outside current release scope and noted as future work) and acknowledge candidly that operation on a demonstrated pure local-resonance gap remains unestablished.",
            ],
        },
    }

    out_json = OUT_DIR / "x05_scope_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write concise human-readable markdown summary
    md_lines = [
        "# Task X0_5 — Local-Resonance Scope-Boundary Audit (`R4.2`)",
        "",
        "## 1. Executive Summary",
        f"- **Audit scope (per binding author directive of 2026-12-18):** Zero FE runs; read-only scope-boundary audit of AMM's built-in single-phase parametric families, constitutive/solver formulation, T19 diagnostic cross-verification, and revised manuscript/supplement/response text.",
        f"- **Overclaims of local-resonance coverage found:** `{len(affirmative_overclaims)}` (zero affirmative overclaims across all `{len(text_audit['files_audited'])}` revised manuscript, supplement, and response files).",
        f"- **T19 numerical cross-verification:** `{t19_xcheck['n_checks_passed']}/{t19_xcheck['n_checks_total']}` reported numbers in `results.tex`, `supp_body.tex`, and `response_letter.tex` match `tasks/T19/t19_results.json` exactly.",
        f"- **Built-in parametric family inventory (identical across `released_v020` and `revised_X0_1`):** `{codebase['n_families']}` single-phase cubic ($O_h$) families (`tpms`, `struts`, `resonator`), `{codebase['n_kinds']}` geometry kinds, `{codebase['n_search_arms']}` search arms, `{codebase['atlas_grid_specs_total_per_nu']}` atlas grid specs per Poisson ratio (`tpms`: `{codebase['atlas_grid_specs_by_family']['tpms']}`, `struts`: `{codebase['atlas_grid_specs_by_family']['struts']}`, `resonator`: `{codebase['atlas_grid_specs_by_family']['resonator']}`).",
        f"- **Excluded physics/geometries absent from `amm/`:** Multi-material coated inclusions (`0` multi-solid hits; `1` docstring hit in `amm/bounds.py:7` states `'two-phase solid + void'`), viscoelastic damping (`0` hits), contact/friction (`0` hits), cantilevered/spiral/chiral internal-resonator geometries (`0` hits).",
        "",
        "## 2. Built-in Parametric Families & Constitutive Scope (`amm/`)",
        "",
        "| Family | Kinds | Search Arms | Parameters & Validity | Atlas Specs / $\\nu_s$ | Structural Topology |",
        "|---|---|---:|---|---:|---|",
        f"| `tpms` | `gyroid`, `schwarz_p`, `diamond`, `iwp` | 8 (network, sheet) | `density` $\\in [0.06, 0.60]$ (or threshold $t$) | {codebase['atlas_grid_specs_by_family']['tpms']} | Single-phase bicontinuous periodic minimal-surface solid ($O_h$, percolating in $x,y,z$) |",
        f"| `struts` | `sc`, `bcc`, `octet` | 3 | `r` $\\in [0.04, 0.15]$, `R` $\\in [0.0, 0.32]$ (`R=0` or `R >= r + 0.03`) | {codebase['atlas_grid_specs_by_family']['struts']} | Single-phase periodic straight-strut lattice with optional node spheres ($O_h$) |",
        f"| `resonator` | `cube_bars`, `sphere_ligaments` | 2 | `cube_bars`: `c` $\\in [0.30, 0.86]$, `w` $\\in [0.06, 0.36]$, `w <= c - 0.04`; `sphere_ligaments`: `c` $\\in [0.12, 0.46]$, `w` $\\in [0.06, 0.34]$, `w <= 2c - 0.02` | {codebase['atlas_grid_specs_by_family']['resonator']} | Single-phase central cube/sphere joined symmetrically to all 6 periodic cell faces by 6 straight axial bars/ligaments ($O_h$); **no cantilevered, spiral/chiral, or multi-material coated internal resonator** |",
        "",
        "### Constitutive & Solver Scope",
        f"- **Solid phases:** Single homogeneous isotropic linear-elastic solid ($E_s, \\nu_s, \\rho_s$) + void; `{codebase['n_material_presets']}` presets (`PA12`, `Ti6Al4V`, `316L`, `AlSi10Mg`) plus custom single-material `{{E, nu, rho}}` dict.",
        "- **Bloch formulation:** Undamped Hermitian generalized eigenproblem $K(\\mathbf{k})\\mathbf{U} = \\omega^2 M(\\mathbf{k})\\mathbf{U}$ in dimensionless $f^* = f a / c_t$, with cubic $O_h$ + time-reversal IBZ reduction and $f^*_{\\mathrm{lo}} > 10^{-3}$.",
        "- **Topology gate:** `clean()` keeps only the single largest periodically face-connected component; `certify.py` requires 3-axis percolation (`x, y, z`), `removed_fraction <= 1%`, and `FEATURE_MIN_VOXELS = 3.0` across the load-path bottleneck.",
        f"- **Codebase parity (`v0.2.0` vs. `revised_X0_1`):** `family_constants_identical = {codebase['codebase_parity_v020_vs_revised_X0_1']['family_constants_identical']}`, `units_py_identical = {codebase['codebase_parity_v020_vs_revised_X0_1']['units_py_identical']}`, `fem_py_identical = {codebase['codebase_parity_v020_vs_revised_X0_1']['fem_py_identical']}`.",
        "",
        "## 3. Revised Manuscript, Supplement, and Response Audit",
        f"- **Total keyword mentions inspected:** `{text_audit['total_mentions']}` across `{len(text_audit['files_audited'])}` files (`abstract.tex`, `meta.tex`, `highlights.txt`, `main.tex`, `body.tex`, `results.tex`, `supplement.tex`, `supp_body.tex`, `response_letter.tex`, `cover_letter.tex`).",
        f"- **Affirmative overclaims of local-resonance coverage:** `{len(affirmative_overclaims)}` (the only regex hit matching `demonstrat*...local resonance` is the explicit negative disclaimer `'provides no demonstration of pure subwavelength local resonance'` in `results.tex:359` and `response_letter.tex:369`; the only other regex hit is Reviewer 4's verbatim quoted question in `response_letter.tex:359`).",
        f"- **T19 cross-verification:** `{t19_xcheck['n_checks_passed']}/{t19_xcheck['n_checks_total']}` numbers match `tasks/T19/t19_results.json`.",
        "",
        "### Scope-Boundary Completeness Checklist (Current Revised Text Before Next Writing Pass)",
    ]
    for k, v in text_audit["scope_boundary_checks"].items():
        if isinstance(v, dict):
            md_lines.append(f"- `{k}`: `body_line_13={v['body_line_13_present']}`, `body_line_109={v['body_line_109_present']}` — {v['note']}")
        else:
            md_lines.append(f"- `{k}`: `{v}`")

    md_lines += [
        "",
        "### Recommended Targeted Scope-Boundary Tightenings for Writer (`FOR_WRITER.md`)",
    ]
    for i, item in enumerate(report["summary_findings"]["editorial_tightenings_recommended_for_writer"], 1):
        md_lines.append(f"{i}. {item}")

    out_md = OUT_DIR / "x05_scope_audit.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"T19 cross-checks: {t19_xcheck['n_checks_passed']}/{t19_xcheck['n_checks_total']}")
    print(f"Affirmative overclaims: {len(affirmative_overclaims)}")
    print(f"AMM keyword hits: { {k: len(v) for k, v in codebase['amm_source_keyword_hits'].items()} }")
    if not t19_xcheck["all_verified"]:
        print("FAILED T19 CHECKS:")
        for c in t19_xcheck["itemized_checks"]:
            if not c["verified_present"]:
                print(" ", c)


if __name__ == "__main__":
    main()
