"""Task T03 Part F: Compile unified grading comparison (historical vs revised vs new synchronized Q2),
full residual worklists (for T21), and thin-bar diagnosis summary tables.

Reads only files inside work/tasks/T03/ and read-only parent repo JSONs.
Writes:
  - tasks/T03/residual_worklist.json
  - tasks/T03/grading_comparison.json
  - tasks/T03/t03_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

T03_DIR = Path(__file__).resolve().parent
PARENT_REPO = Path(r"C:\AI\AgenticMetamaterials")
V19_REJUDGE = PARENT_REPO / "results" / "verification" / "v19" / "rejudge.json"
V21_RES = PARENT_REPO / "results" / "verification" / "v21_heldout" / "results.json"

if str(T03_DIR) not in sys.path:
    sys.path.insert(0, str(T03_DIR))

import fit_and_regrade as far  # noqa: E402


TARGET_CASES = [
    "ho_cb_c0.6191_w0.0657_nu0.3",
    "ho_cb_c0.639_w0.0667_nu0.3",
    "ho_cb_c0.4759_w0.0613_nu0.3",
    "eng_316L_cb_c0.787_w0.06",
]


def build_residual_worklist(q2_raws: dict[str, Any], diag: dict[str, Any]) -> dict[str, Any]:
    q2_items = []
    for case, d in q2_raws.items():
        u_lo = d["envelope_fits"]["fit_lo_h_geom"]["u"]
        u_hi = d["envelope_fits"]["fit_hi_h_geom"]["u"]
        for m_str in ("2", "3", "4"):
            for r in d["levels"][m_str]["records"]:
                df_lo = r["residuals_lo"]["parlett_df_band_lo"]
                df_hi = r["residuals_hi"]["parlett_df_band_hi"]
                q2_items.append(
                    {
                        "source": "conforming_Q2_skfem",
                        "case": case,
                        "m_bar": int(m_str),
                        "ndof_reduced": int(d["levels"][m_str]["setup_info"]["n_dofs_reduced"]),
                        "k_label": r["label"],
                        "k_over_pi": r["k_over_pi"],
                        "indexing_verified": bool(r["indexing_verified"]),
                        "f_band_lo": float(r["f_band_lo"]),
                        "rel_res_K_lo": float(r["residuals_lo"]["rel_res_K"][0]),
                        "parlett_rho_M_lo": float(r["residuals_lo"]["parlett_rho_M"][0]),
                        "parlett_df_lo": float(df_lo),
                        "parlett_df_lo_over_u_lo": float(df_lo / u_lo) if u_lo else None,
                        "f_band_hi": float(r["f_band_hi"]),
                        "rel_res_K_hi": float(r["residuals_hi"]["rel_res_K"][0]),
                        "parlett_rho_M_hi": float(r["residuals_hi"]["parlett_rho_M"][0]),
                        "parlett_df_hi": float(df_hi),
                        "parlett_df_hi_over_u_hi": float(df_hi / u_hi) if u_hi else None,
                        "lo_method": r["solver_stats"]["lo_method"],
                        "hi_method": r["solver_stats"]["hi_method"],
                    }
                )

    vox_items = []
    for run_key, r in diag["runs"].items():
        for k_label, kr in r["k_results"].items():
            vox_items.append(
                {
                    "source": "voxel_amm_diagnosis",
                    "run_key": run_key,
                    "n": int(r["n"]),
                    "phase": float(r["phase"]),
                    "sampling_mode": r["sampling_mode"],
                    "s": int(r["s"]),
                    "element": r["element"],
                    "ndof": int(r["ndof"]),
                    "k_label": k_label,
                    "k_over_pi": kr["k_over_pi"],
                    "indexing_verified": bool(kr["indexing_verified"]),
                    "f_band_lo": float(kr["f_band_lo"]),
                    "rel_res_K_lo": float(kr["residuals_lo"]["rel_res_K"][0]),
                    "parlett_df_lo": float(kr["residuals_lo"]["parlett_df_band_lo"]),
                    "f_band_hi": float(kr["f_band_hi"]),
                    "rel_res_K_hi": float(kr["residuals_hi"]["rel_res_K"][0]),
                    "parlett_df_hi": float(kr["residuals_hi"]["parlett_df_band_hi"]),
                }
            )

    q2_summary = {
        "n_records": len(q2_items),
        "all_indexing_verified": all(x["indexing_verified"] for x in q2_items),
        "max_rel_res_K_lo": max(x["rel_res_K_lo"] for x in q2_items),
        "max_rel_res_K_hi": max(x["rel_res_K_hi"] for x in q2_items),
        "max_parlett_df_lo": max(x["parlett_df_lo"] for x in q2_items),
        "max_parlett_df_hi": max(x["parlett_df_hi"] for x in q2_items),
        "max_parlett_df_over_u_lo": max(x["parlett_df_lo_over_u_lo"] for x in q2_items),
        "max_parlett_df_over_u_hi": max(x["parlett_df_hi_over_u_hi"] for x in q2_items),
        "per_case": {
            case: {
                "n_records": sum(1 for x in q2_items if x["case"] == case),
                "all_indexing_verified": all(x["indexing_verified"] for x in q2_items if x["case"] == case),
                "max_rel_res_K_lo": max(x["rel_res_K_lo"] for x in q2_items if x["case"] == case),
                "max_rel_res_K_hi": max(x["rel_res_K_hi"] for x in q2_items if x["case"] == case),
                "max_parlett_df_lo": max(x["parlett_df_lo"] for x in q2_items if x["case"] == case),
                "max_parlett_df_hi": max(x["parlett_df_hi"] for x in q2_items if x["case"] == case),
            }
            for case in TARGET_CASES
        },
    }
    vox_summary = {
        "n_records": len(vox_items),
        "all_indexing_verified": all(x["indexing_verified"] for x in vox_items),
        "max_rel_res_K_lo": max(x["rel_res_K_lo"] for x in vox_items),
        "max_rel_res_K_hi": max(x["rel_res_K_hi"] for x in vox_items),
        "max_parlett_df_lo": max(x["parlett_df_lo"] for x in vox_items),
        "max_parlett_df_hi": max(x["parlett_df_hi"] for x in vox_items),
    }

    assert q2_summary["all_indexing_verified"], "Some Q2 records failed indexing verification!"
    assert vox_summary["all_indexing_verified"], "Some voxel records failed indexing verification!"

    return {
        "q2_summary": q2_summary,
        "voxel_summary": vox_summary,
        "q2_worklist": q2_items,
        "voxel_worklist": vox_items,
    }


def build_grading_comparison(
    hist_regrade: dict[str, Any],
    q2_raws: dict[str, Any],
    diag: dict[str, Any],
) -> dict[str, Any]:
    v21 = json.loads(V21_RES.read_text(encoding="utf-8"))
    v19 = json.loads(V19_REJUDGE.read_text(encoding="utf-8"))

    # 1. Four newly qualified synchronized (2,3,4) Q2 cells: historical vs revised-stored vs new-Q2
    new_q2_graded: dict[str, Any] = {}
    for case in TARGET_CASES:
        q2 = q2_raws[case]
        ef = q2["envelope_fits"]
        fin_lo = float(q2["finest_conforming_m4"]["lo"])
        fin_hi = float(q2["finest_conforming_m4"]["hi"])
        rlo_g = ef["fit_lo_h_geom"]
        rhi_g = ef["fit_hi_h_geom"]
        rlo_d = ef["fit_lo_h_dof"]
        rhi_d = ef["fit_hi_h_dof"]

        if case.startswith("ho_cb_"):
            h_cell = hist_regrade["v21_heldout"][case]
            v21_cell = v21["cells"][case]
            claims_out = {}
            for ck in ("A", "B"):
                cl = v21_cell["claims"][ck]
                f_lo, f_hi = cl["claim"]
                s_lo, s_hi = cl["safe"]

                def truth_from_fit(fl, fh, rl, rh):
                    if fl >= rl["ext"] + 2 * rl["u"] and fh <= rh["ext"] - 2 * rh["u"]:
                        return "true"
                    if fl < rl["ext"] - 2 * rl["u"] or fh > rh["ext"] + 2 * rh["u"]:
                        return "false"
                    return "indeterminate"

                claims_out[ck] = {
                    "claim": [f_lo, f_hi],
                    "amm_safe": [s_lo, s_hi],
                    "checker_verdict": cl["verdict"],
                    "feature_passed": cl["feature"]["passed"],
                    "historical_112_grade": {
                        "truth": cl["truth"],
                        "edge_lo": cl["edge_lo"],
                        "edge_hi": cl["edge_hi"],
                        "unsound_for_certain": cl["unsound_for_certain"],
                    },
                    "revised_fit_on_stored_112": h_cell["claims"][ck]["revised_by_h_metric"]["h_nom"],
                    "new_synchronized_Q2_234": {
                        "truth_h_geom": truth_from_fit(f_lo, f_hi, rlo_g, rhi_g),
                        "truth_h_dof": truth_from_fit(f_lo, f_hi, rlo_d, rhi_d),
                        "claim_refuted_by_m4_conforming_upper_bound": bool(f_hi > fin_hi),
                        "lo_h_geom": far.grade_edge_separated(s_lo, "lo", fin_lo, rlo_g),
                        "hi_h_geom": far.grade_edge_separated(s_hi, "hi", fin_hi, rhi_g),
                        "lo_h_dof": far.grade_edge_separated(s_lo, "lo", fin_lo, rlo_d),
                        "hi_h_dof": far.grade_edge_separated(s_hi, "hi", fin_hi, rhi_d),
                        "h_geom_vs_h_dof_grade_agree": bool(
                            far.grade_edge_separated(s_lo, "lo", fin_lo, rlo_g)["empirical_continuum_extrapolation"]["grade"]
                            == far.grade_edge_separated(s_lo, "lo", fin_lo, rlo_d)["empirical_continuum_extrapolation"]["grade"]
                            and far.grade_edge_separated(s_hi, "hi", fin_hi, rhi_g)["empirical_continuum_extrapolation"]["grade"]
                            == far.grade_edge_separated(s_hi, "hi", fin_hi, rhi_d)["empirical_continuum_extrapolation"]["grade"]
                        ),
                    },
                }
            new_q2_graded[case] = {
                "group": "V21_heldout_thin_bar",
                "c": q2["c"],
                "w": q2["w"],
                "nu": q2["nu"],
                "historical_112_mesh": h_cell["refinement_audit"],
                "new_234_finest_conforming": q2["finest_conforming_m4"],
                "new_234_envelope_lo_h_geom": rlo_g,
                "new_234_envelope_hi_h_geom": rhi_g,
                "new_234_envelope_lo_h_dof": rlo_d,
                "new_234_envelope_hi_h_dof": rhi_d,
                "claims": claims_out,
            }
        else:
            # eng_316L_cb_c0.787_w0.06
            h_eng = hist_regrade["v18_engineering"]["316L"]["gap"]
            f_lo, f_hi = hist_regrade["v18_engineering"]["316L"]["claim"]
            s_v18_lo, s_v18_hi = h_eng["amm_safe_v18"]
            s_v19_lo, s_v19_hi = v19["filters"]["316L"]["safe_interval"]
            new_q2_graded[case] = {
                "group": "V18_V19_engineering_316L",
                "c": q2["c"],
                "w": q2["w"],
                "nu": q2["nu"],
                "claim": [f_lo, f_hi],
                "historical_112_mesh": h_eng["refinement_audit"],
                "new_234_finest_conforming": q2["finest_conforming_m4"],
                "new_234_envelope_lo_h_geom": rlo_g,
                "new_234_envelope_hi_h_geom": rhi_g,
                "new_234_envelope_lo_h_dof": rlo_d,
                "new_234_envelope_hi_h_dof": rhi_d,
                "v18_pre_fix_safe": {
                    "amm_safe": [s_v18_lo, s_v18_hi],
                    "historical_112_verdicts": h_eng["historical_verdicts_v18"],
                    "revised_fit_on_stored_112": h_eng["revised_grades_v18"]["h_nom"],
                    "new_synchronized_Q2_234_h_geom": {
                        "lo": far.grade_edge_separated(s_v18_lo, "lo", fin_lo, rlo_g),
                        "hi": far.grade_edge_separated(s_v18_hi, "hi", fin_hi, rhi_g),
                    },
                },
                "v19_released_safe": {
                    "amm_safe": [s_v19_lo, s_v19_hi],
                    "historical_112_verdicts": h_eng["historical_verdicts_v19"],
                    "revised_fit_on_stored_112": h_eng["revised_grades_v19_on_stored_112_mesh"]["h_nom"],
                    "new_synchronized_Q2_234_h_geom": {
                        "claim_inside_ref_2u": bool(f_lo >= rlo_g["ext"] + 2 * rlo_g["u"] and f_hi <= rhi_g["ext"] - 2 * rhi_g["u"]),
                        "lo": far.grade_edge_separated(s_v19_lo, "lo", fin_lo, rlo_g),
                        "hi": far.grade_edge_separated(s_v19_hi, "hi", fin_hi, rhi_g),
                    },
                    "new_synchronized_Q2_234_h_dof": {
                        "claim_inside_ref_2u": bool(f_lo >= rlo_d["ext"] + 2 * rlo_d["u"] and f_hi <= rhi_d["ext"] - 2 * rhi_d["u"]),
                        "lo": far.grade_edge_separated(s_v19_lo, "lo", fin_lo, rlo_d),
                        "hi": far.grade_edge_separated(s_v19_hi, "hi", fin_hi, rhi_d),
                    },
                },
            }

    # 2. Grade ALL thin-bar diagnosis guard replays against BOTH new Q2 m_bar=4 conforming bound & extrapolated continuum
    q2_tb = q2_raws["ho_cb_c0.6191_w0.0657_nu0.3"]
    tb_fin_lo = float(q2_tb["finest_conforming_m4"]["lo"])
    tb_fin_hi = float(q2_tb["finest_conforming_m4"]["hi"])
    tb_rlo = q2_tb["envelope_fits"]["fit_lo_h_geom"]
    tb_rhi = q2_tb["envelope_fits"]["fit_hi_h_geom"]
    # Also per-k Q2 references for fixed-k replays (X, Gamma, R)
    tb_pk_map = {pk["label"]: pk for pk in q2_tb["per_k_fits"]}

    replays_graded = {}
    for name, rp in diag["guard_replays"].items():
        ksel = rp["k_selector"]
        if ksel in tb_pk_map:
            ref_hi_use = tb_pk_map[ksel]["fit_hi_h_geom"]
            fin_hi_use = float(tb_pk_map[ksel]["seq_hi"][-1])
        else:
            ref_hi_use = tb_rhi
            fin_hi_use = tb_fin_hi

        g2 = rp["guard_pmax2_historical"]
        g1 = rp["guard_pmax1_alt"]
        s2_lo, s2_hi = g2["safe_interval"]
        s1_lo, s1_hi = g1["safe_interval"]
        fin_vox_hi = rp["raw_edges_hi"][str(rp["ladder"][-1])]
        replays_graded[name] = {
            "ladder": rp["ladder"],
            "sampling_mode": rp["sampling_mode"],
            "element": rp["element"],
            "k_selector": ksel,
            "feature_passed": rp["feature_check_at_finest"]["passed"],
            "feature_voxels": rp["feature_check_at_finest"]["voxels"],
            "raw_edges_hi": rp["raw_edges_hi"],
            "d12_hi": rp.get("d12_hi"),
            "d23_hi": rp.get("d23_hi"),
            "step_ratio_hi_d23_over_d12": rp.get("step_ratio_hi_d23_over_d12"),
            "guard_order_search_bounds": rp.get("guard_order_search_bounds"),
            "apparent_order_unbounded_hi": rp.get("apparent_order_unbounded_hi"),
            "raw_finest_minus_Q2_m4": float(fin_vox_hi - fin_hi_use),
            "raw_finest_minus_Q2_ext": float(fin_vox_hi - ref_hi_use["ext"]),
            "guard_pmax2": {
                "p_hi": g2["upper_edge"].get("p"),
                "p_used_hi": g2["upper_edge"].get("p_used"),
                "extrapolated_hi": g2["upper_edge"].get("extrapolated"),
                "remaining_hi": g2["upper_edge"].get("remaining"),
                "phase_spread_hi": g2["upper_edge"].get("phase_spread"),
                "safe_interval": [s2_lo, s2_hi],
                "guard_passed": g2["passed"],
                "public_verdict_with_feature_gate": (
                    "certified" if (g2["passed"] and rp["feature_check_at_finest"]["passed"]) else "undetermined"
                ),
                "grade_lo_vs_Q2": far.grade_edge_separated(s2_lo, "lo", tb_fin_lo, tb_rlo),
                "grade_hi_vs_Q2": far.grade_edge_separated(s2_hi, "hi", fin_hi_use, ref_hi_use),
            },
            "guard_pmax1": {
                "p_used_hi": g1["upper_edge"].get("p_used"),
                "extrapolated_hi": g1["upper_edge"].get("extrapolated"),
                "safe_interval": [s1_lo, s1_hi],
                "grade_hi_vs_Q2": far.grade_edge_separated(s1_hi, "hi", fin_hi_use, ref_hi_use),
            },
        }

    # 3. Causal attribution audit for n=40 and n=60 (explicitly reporting unmatched residual vs Q2!)
    causal_audit = {}
    for n in (40, 60):
        # Compare phase=0 default hex8i (historical model), phase-mean, doubled s, hex8 vs hex8i against Q2 m_bar=4 and Q2 ext
        r_ph0_d_8i = diag["runs"][f"n{n}_ph0.0_default_s{3 if n==40 else 2}_hex8i"]
        r_ph0_2_8i = diag["runs"][f"n{n}_ph0.0_doubled_s{6 if n==40 else 4}_hex8i"]
        r_ph0_d_8 = diag["runs"][f"n{n}_ph0.0_default_s{3 if n==40 else 2}_hex8"]
        r_ph0_2_8 = diag["runs"][f"n{n}_ph0.0_doubled_s{6 if n==40 else 4}_hex8"]
        ph_vals_d8i = [diag["runs"][f"n{n}_ph{ph}_default_s{3 if n==40 else 2}_hex8i"]["k_results"]["X"]["f_band_hi"] for ph in (0.0, 0.25, 0.5)]
        ph_vals_28i = [diag["runs"][f"n{n}_ph{ph}_doubled_s{6 if n==40 else 4}_hex8i"]["k_results"]["X"]["f_band_hi"] for ph in (0.0, 0.25, 0.5)]
        f_q2_m4_X = float(tb_pk_map["X"]["seq_hi"][-1])
        f_q2_ext_X = float(tb_pk_map["X"]["fit_hi_h_geom"]["ext"])
        f_vox_X = r_ph0_d_8i["k_results"]["X"]["f_band_hi"]
        f_vox_28i_X = r_ph0_2_8i["k_results"]["X"]["f_band_hi"]
        f_vox_d8_X = r_ph0_d_8["k_results"]["X"]["f_band_hi"]
        f_vox_28_X = r_ph0_2_8["k_results"]["X"]["f_band_hi"]
        causal_audit[f"n{n}_fixed_X_phase0"] = {
            "f7_Q2_m4_X": f_q2_m4_X,
            "f7_Q2_ext_X": f_q2_ext_X,
            "f7_voxel_default_hex8i_ph0": f_vox_X,
            "f7_voxel_doubled_hex8i_ph0": f_vox_28i_X,
            "f7_voxel_default_hex8_ph0": f_vox_d8_X,
            "f7_voxel_doubled_hex8_ph0": f_vox_28_X,
            "total_excess_over_Q2_m4": float(f_vox_X - f_q2_m4_X),
            "total_excess_over_Q2_ext": float(f_vox_X - f_q2_ext_X),
            "effect_subvoxel_doubling_at_hex8i_ph0": float(f_vox_28i_X - f_vox_X),
            "effect_hex8i_vs_hex8_at_default_s_ph0": float(f_vox_X - f_vox_d8_X),
            "interaction_sampling_x_element_ph0": float((f_vox_28i_X - f_vox_28_X) - (f_vox_X - f_vox_d8_X)),
            "phase_range_default_hex8i": [float(min(ph_vals_d8i)), float(max(ph_vals_d8i))],
            "phase_spread_default_hex8i": float(max(ph_vals_d8i) - min(ph_vals_d8i)),
            "phase_range_doubled_hex8i": [float(min(ph_vals_28i)), float(max(ph_vals_28i))],
            "phase_spread_doubled_hex8i": float(max(ph_vals_28i) - min(ph_vals_28i)),
            "unmatched_excess_even_at_lowest_phase_doubled_hex8i_vs_Q2_m4": float(min(ph_vals_28i) - f_q2_m4_X),
            "unmatched_excess_even_at_lowest_phase_doubled_hex8i_vs_Q2_ext": float(min(ph_vals_28i) - f_q2_ext_X),
            "attribution_status": "unmatched_residual_unresolved (partial-element trilinear locking, coarse bar discretization, and mesh/geometry interactions not uniquely separable without modifying amm partial-element formulation)",
        }

    return {
        "historical_exact_box_17_cases_refinement_audit": hist_regrade["refinement_adequacy_summary_all_17_stored_box_cells"],
        "new_synchronized_Q2_four_cells": new_q2_graded,
        "thinbar_guard_replays_graded": replays_graded,
        "thinbar_causal_attribution_audit": causal_audit,
    }


def main() -> None:
    hist_regrade = json.loads((T03_DIR / "historical_regrade.json").read_text(encoding="utf-8"))
    fit_tests = json.loads((T03_DIR / "fit_tests.json").read_text(encoding="utf-8"))
    diag = json.loads((T03_DIR / "thinbar_diagnosis.json").read_text(encoding="utf-8"))
    q2_raws = {c: json.loads((T03_DIR / "q2_raw" / f"{c}.json").read_text(encoding="utf-8")) for c in TARGET_CASES}

    wl = build_residual_worklist(q2_raws, diag)
    (T03_DIR / "residual_worklist.json").write_text(json.dumps(wl, indent=2), encoding="utf-8")

    gc = build_grading_comparison(hist_regrade, q2_raws, diag)
    (T03_DIR / "grading_comparison.json").write_text(json.dumps(gc, indent=2), encoding="utf-8")

    # Summarize sampling reclassifications by geometric region (n=30, 40, 60)
    samp_reclass_summary = {}
    for sk, sv in diag["sampling_element_transitions"].items():
        samp_reclass_summary[sk] = {
            "n": sv["n"],
            "phase": sv["phase"],
            "s_default": sv["s_default"],
            "s_doubled": sv["s_doubled"],
            "whole_cell_reclassified": sv["whole_cell_transitions"]["n_reclassified"],
            "whole_cell_transitions": sv["whole_cell_transitions"]["transitions"],
            "by_region_reclassified": {
                rk: rv["n_reclassified"]
                for rk, rv in sv["by_region_transitions"].items()
                if rv["n_reclassified"] > 0
            },
            "bar_stub_only_reclassified": sv["bar_stub_only_transitions"]["n_reclassified"],
            "bar_stub_including_junction_reclassified": sv["bar_stub_including_junction_transitions"]["n_reclassified"],
            "core_boundary_only_reclassified": sv["core_boundary_only_transitions"]["n_reclassified"],
            "core_edge_only_reclassified": sv["core_edge_only_transitions"]["n_reclassified"],
            "core_corner_only_reclassified": sv["core_corner_only_transitions"]["n_reclassified"],
        }

    # Summarize guard replay diagnostics (order search limit 8.0 and (30,40,60) step-ratio ranges)
    rp_203040_hex8i = {
        k: {"p_amm": v["guard_pmax2"]["p_hi"], "p_unbounded": v["apparent_order_unbounded_hi"]}
        for k, v in gc["thinbar_guard_replays_graded"].items()
        if v["ladder"] == [20, 30, 40] and v["element"] == "hex8i"
    }
    rp_203040_hex8 = {
        k: {"p_amm": v["guard_pmax2"]["p_hi"], "p_unbounded": v["apparent_order_unbounded_hi"]}
        for k, v in gc["thinbar_guard_replays_graded"].items()
        if v["ladder"] == [20, 30, 40] and v["element"] == "hex8"
    }
    ratios_304060_8i = [
        v["step_ratio_hi_d23_over_d12"]
        for v in gc["thinbar_guard_replays_graded"].values()
        if v["ladder"] == [30, 40, 60] and v["element"] == "hex8i"
    ]
    ratios_304060_8 = [
        v["step_ratio_hi_d23_over_d12"]
        for v in gc["thinbar_guard_replays_graded"].values()
        if v["ladder"] == [30, 40, 60] and v["element"] == "hex8"
    ]

    summary = {
        "task_id": "T03",
        "fit_tests_passed": f"{fit_tests['n_passed']}/{fit_tests['n_tests']}",
        "historical_reproduction_max_abs_diff": hist_regrade["historical_reproduction"]["max_abs_diff_vs_stored_jsons"],
        "stored_exact_box_refinement_adequacy": hist_regrade["refinement_adequacy_summary_all_17_stored_box_cells"],
        "residual_worklist_summary": {
            "q2": wl["q2_summary"],
            "voxel": wl["voxel_summary"],
        },
        "new_synchronized_Q2_overview": {
            c: {
                "m4_lo": q2_raws[c]["finest_conforming_m4"]["lo"],
                "m4_hi": q2_raws[c]["finest_conforming_m4"]["hi"],
                "ext_lo": q2_raws[c]["envelope_fits"]["fit_lo_h_geom"]["ext"],
                "u_lo": q2_raws[c]["envelope_fits"]["fit_lo_h_geom"]["u"],
                "p_lo": q2_raws[c]["envelope_fits"]["fit_lo_h_geom"]["p_algebraic"],
                "ext_hi": q2_raws[c]["envelope_fits"]["fit_hi_h_geom"]["ext"],
                "u_hi": q2_raws[c]["envelope_fits"]["fit_hi_h_geom"]["u"],
                "p_hi": q2_raws[c]["envelope_fits"]["fit_hi_h_geom"]["p_algebraic"],
            }
            for c in TARGET_CASES
        },
        "thinbar_sampling_reclassification_summary": samp_reclass_summary,
        "thinbar_guard_replay_diagnostics": {
            "amm_bloch_order_search_bounds": [0.25, 8.0],
            "n20_30_40_default_hex8i_orders": rp_203040_hex8i,
            "n20_30_40_default_hex8_orders": rp_203040_hex8,
            "n30_40_60_step_ratio_range_hex8i": [float(min(ratios_304060_8i)), float(max(ratios_304060_8i))],
            "n30_40_60_step_ratio_range_hex8": [float(min(ratios_304060_8)), float(max(ratios_304060_8))],
            "n30_40_60_all_16_have_p_none": all(
                v["guard_pmax2"]["p_hi"] is None
                for v in gc["thinbar_guard_replays_graded"].values()
                if v["ladder"] == [30, 40, 60]
            ),
        },
        "thinbar_causal_audit": gc["thinbar_causal_attribution_audit"],
        "protocol_execution_notes": {
            "q2_local_search_starts": (
                "run_q2_references.py ran 3-round 26-direction pattern search at m_bar=2 from the top 2 distinct starts "
                "per edge (separated by >= 0.05*pi), rather than the 3 starts described in protocol_frozen.json; all 4 "
                "symmetry vertices (Gamma, X, M, R), all historical DOLFINx ks_edge and ks_sub points, and the top "
                "distinct m_bar=2 competitors were retained across all 3 levels with complete h_geom == h_dof grade agreement."
            ),
        },
    }
    (T03_DIR / "t03_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== T03 Unified Compilation Complete ===")
    print(f"Residual worklist: Q2={wl['q2_summary']['n_records']} records (all_idx={wl['q2_summary']['all_indexing_verified']}, max df_P={max(wl['q2_summary']['max_parlett_df_lo'], wl['q2_summary']['max_parlett_df_hi']):.2e})")
    print(f"                   Voxel={wl['voxel_summary']['n_records']} records (all_idx={wl['voxel_summary']['all_indexing_verified']}, max df_P={max(wl['voxel_summary']['max_parlett_df_lo'], wl['voxel_summary']['max_parlett_df_hi']):.2e})")
    print("\n--- New Synchronized Q2 (2,3,4) Grading Summary ---")
    for c, v in gc["new_synchronized_Q2_four_cells"].items():
        if "claims" in v:
            for ck, cl in v["claims"].items():
                if cl["amm_safe"][0] is not None or cl["amm_safe"][1] is not None or ck == "A":
                    n2 = cl["new_synchronized_Q2_234"]
                    print(
                        f"  {c} {ck}: hist=({cl['historical_112_grade']['edge_lo']}/{cl['historical_112_grade']['edge_hi']}, truth={cl['historical_112_grade']['truth']}) | "
                        f"new234=({n2['lo_h_geom']['empirical_continuum_extrapolation']['grade']}/{n2['hi_h_geom']['empirical_continuum_extrapolation']['grade']}, "
                        f"conf_hi_unsound={n2['hi_h_geom']['conforming_fixed_k_upper_comparison'].get('unsound_for_certain_above_Q2_upper_bound')}, "
                        f"truth={n2['truth_h_geom']}, h_agree={n2['h_geom_vs_h_dof_grade_agree']})"
                    )
        else:
            v19g = v["v19_released_safe"]["new_synchronized_Q2_234_h_geom"]
            print(
                f"  {c} (V19): hist=({v['v19_released_safe']['historical_112_verdicts']['lo']}/{v['v19_released_safe']['historical_112_verdicts']['hi']}) | "
                f"new234=({v19g['lo']['empirical_continuum_extrapolation']['grade']}/{v19g['hi']['empirical_continuum_extrapolation']['grade']}, "
                f"m2u_lo={v19g['lo']['empirical_continuum_extrapolation']['margin_over_2u']:.2f}, "
                f"m2u_hi={v19g['hi']['empirical_continuum_extrapolation']['margin_over_2u']:.2f}, claim_in={v19g['claim_inside_ref_2u']})"
            )

    print("\n--- Thin-Bar Guard Replays (vs Q2 m4=0.563861 and ext=0.544880 ± 0.037962) ---")
    for name, rp in gc["thinbar_guard_replays_graded"].items():
        if "envelope" in name or "kept_GR" in name or name.endswith("_fixed_X"):
            g2 = rp["guard_pmax2"]
            gh = g2["grade_hi_vs_Q2"]
            s_hi = g2["safe_interval"][1]
            s_str = f"{s_hi:.6f}" if s_hi is not None else "None    "
            p_str = f"{g2['p_hi']:.2f}" if g2["p_hi"] is not None else "None"
            print(
                f"  {name:38s} feat={str(rp['feature_passed']):5s} raw_fin={rp['raw_edges_hi'][str(rp['ladder'][-1])]:.6f} "
                f"p={p_str:5s} safe_hi={s_str} conf_unsound={str(gh['conforming_fixed_k_upper_comparison'].get('unsound_for_certain_above_Q2_upper_bound')):5s} "
                f"ext_grade={gh['empirical_continuum_extrapolation']['grade']}"
            )

    print("\n--- Thin-Bar Causal Attribution Audit (fixed k=X) ---")
    for k, ca in gc["thinbar_causal_attribution_audit"].items():
        print(
            f"  {k}: vox_ph0={ca['f7_voxel_default_hex8i_ph0']:.6f} vs Q2_m4={ca['f7_Q2_m4_X']:.6f} (excess={ca['total_excess_over_Q2_m4']:+.6f}) | "
            f"d_s={ca['effect_subvoxel_doubling_at_hex8i_ph0']:+.6f}, d_elem={ca['effect_hex8i_vs_hex8_at_default_s_ph0']:+.6f}, "
            f"inter={ca['interaction_sampling_x_element_ph0']:+.6f}, ph_spread={ca['phase_spread_default_hex8i']:.6f}, "
            f"unmatched_min_vs_m4={ca['unmatched_excess_even_at_lowest_phase_doubled_hex8i_vs_Q2_m4']:+.6f}"
        )


if __name__ == "__main__":
    main()
