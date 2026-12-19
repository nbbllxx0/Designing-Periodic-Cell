"""Compile master T02 summary, T22 disposition handoff, and T13 figure-data tables from verified outputs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

T02_DIR = Path(r"C:\AI\AgenticMetamaterials\ADES_R1\revision_round1\work\tasks\T02")


def main() -> None:
    p1 = json.loads((T02_DIR / "part1_results.json").read_text(encoding="utf-8"))
    p2_w20 = json.loads((T02_DIR / "part2_w20_all.json").read_text(encoding="utf-8"))
    p2_w40 = json.loads((T02_DIR / "part2_w40_all.json").read_text(encoding="utf-8"))
    p3 = json.loads((T02_DIR / "part3_results.json").read_text(encoding="utf-8"))
    p3_p025_cache = json.loads((T02_DIR / "checkpoints" / "part3_n30_p025_eval_cache.json").read_text(encoding="utf-8"))

    plan_hash = hashlib.sha256((T02_DIR / "ANALYSIS_PLAN.md").read_bytes()).hexdigest()
    expected_hash = "c55acde82039932aa278b7ac6ebe86feb7d3c2268f42017ff1726d4fb66c796f"
    assert plan_hash == expected_hash, f"ANALYSIS_PLAN.md hash mismatch: {plan_hash} != {expected_hash}"

    # ---- Sub-study verdicts ----
    # Q1 & Q2: A.1
    verdict_q1_q2 = p1["r_point_control"]["verdict_A1"]
    assert verdict_q1_q2 == "supports"

    # Q3 (nested dense convergence) and Q4 (37-pt sparse adequacy) per case
    part2_cases_summary = {}
    nested_csv_rows = []
    for cname in ("sl_exact", "cb_06875_n20", "tpms_schwarzp", "strut_bcc"):
        c20 = p2_w20["cases"][cname]
        c40 = p2_w40["cases"][cname]

        # Qualification checks strictly per frozen Section 6.1:
        # "Zero odd raw counts and zero perturbed PARDISO pivots across every reported count and bracket endpoint."
        # On tpms_schwarzp, s_lo == exact eigenvalue f_6(X) (zero-slack guard, M_guard_lo = 0.0), so factoring
        # K(X) - sigma(s_lo) M(X) hits an exact zero eigenvalue (perturbed=4 on K21/K25/K37, 2 on W10, 4 cumulative
        # on W20, 2 on W40, with below=5 instead of 6). Under the strict frozen gate, that fails full-count
        # qualification on tpms_schwarzp while claim, screening, bracket, and positive-guard counts remain clean
        # (0 odd, 0 perturbed), leaving the positive claim-margin comparisons numerically usable.
        k21 = c20["comparators"]["K21"]
        k25 = c20["comparators"]["K25"]
        k37 = c20["comparators"]["K37"]
        w10 = c20["W10"]
        w20 = c20["W20"]
        k37_flags = k37["flags_breakdown"]
        w40_flags = c40["flags_breakdown"]

        odd_by_set = {
            "K21": int(k21["odd_total"]),
            "K25": int(k25["odd_total"]),
            "K37": int(k37["odd_total"]),
            "W10": int(w10["odd_total"]),
            "W20": int(w20["odd_total"]),
            "W40": int(c40["odd_total"]),
        }
        perturbed_by_set = {
            "K21": int(k21["perturbed_total"]),
            "K25": int(k25["perturbed_total"]),
            "K37": int(k37["perturbed_total"]),
            "W10": int(w10["perturbed_total"]),
            "W20": int(w20["perturbed_total"]),
            "W40": int(c40["perturbed_total"]),
        }
        zero_flags_all_reported_counts = (
            all(v == 0 for v in odd_by_set.values())
            and all(v == 0 for v in perturbed_by_set.values())
        )
        zero_flags_claim_screen_bracket_and_pos_guard = (
            k21["flags_breakdown"]["claim"]["odd"] == 0 and k21["flags_breakdown"]["claim"]["perturbed"] == 0
            and k21["flags_breakdown"]["screen"]["odd"] == 0 and k21["flags_breakdown"]["screen"]["perturbed"] == 0
            and k21["flags_breakdown"]["bracket"]["odd"] == 0 and k21["flags_breakdown"]["bracket"]["perturbed"] == 0
            and k25["flags_breakdown"]["claim"]["odd"] == 0 and k25["flags_breakdown"]["claim"]["perturbed"] == 0
            and k25["flags_breakdown"]["screen"]["odd"] == 0 and k25["flags_breakdown"]["screen"]["perturbed"] == 0
            and k25["flags_breakdown"]["bracket"]["odd"] == 0 and k25["flags_breakdown"]["bracket"]["perturbed"] == 0
            and k37_flags["claim"]["odd"] == 0 and k37_flags["claim"]["perturbed"] == 0
            and k37_flags["screen"]["odd"] == 0 and k37_flags["screen"]["perturbed"] == 0
            and k37_flags["bracket"]["odd"] == 0 and k37_flags["bracket"]["perturbed"] == 0
            and w40_flags["scan_and_bracket"]["odd"] == 0 and w40_flags["scan_and_bracket"]["perturbed"] == 0
            and k37["n_fail_safe_hi"] == 0
            and c40["extremizer_safe_counts"]["safe_hi_pass_at_k_hi"]
            and (c20["margins"]["K37"]["lower"]["missing_guard_margin"] or (
                k37["n_fail_safe_lo"] == 0 and c40["extremizer_safe_counts"]["safe_lo_pass_at_k_lo"]
            ))
        )
        u_ok = (
            k21["lower_edge"]["u_solver_rel"] <= 1e-5 and k21["upper_edge"]["u_solver_rel"] <= 1e-5
            and k25["lower_edge"]["u_solver_rel"] <= 1e-5 and k25["upper_edge"]["u_solver_rel"] <= 1e-5
            and k37["lower_edge"]["u_solver_rel"] <= 1e-5 and k37["upper_edge"]["u_solver_rel"] <= 1e-5
            and w10["lower_edge"]["u_solver_rel"] <= 1e-5 and w10["upper_edge"]["u_solver_rel"] <= 1e-5
            and w20["lower_edge"]["u_solver_rel"] <= 1e-5 and w20["upper_edge"]["u_solver_rel"] <= 1e-5
            and c40["lower_edge"]["u_solver_rel"] <= 1e-5 and c40["upper_edge"]["u_solver_rel"] <= 1e-5
            and c40["comparisons"]["W20_to_W40_lower"]["u_delta_lt_5pct_Meff"]
            and c40["comparisons"]["W20_to_W40_upper"]["u_delta_lt_5pct_Meff"]
            and c40["comparisons"]["K37_to_W40_lower"]["u_delta_lt_5pct_Meff"]
            and c40["comparisons"]["K37_to_W40_upper"]["u_delta_lt_5pct_Meff"]
        )
        qualified = bool(c20["gamma_check"]["passed"] and zero_flags_all_reported_counts and u_ok and c40["status"] == "completed")

        w20_40_lo = c40["comparisons"]["W20_to_W40_lower"]
        w20_40_hi = c40["comparisons"]["W20_to_W40_upper"]
        k37_40_lo = c40["comparisons"]["K37_to_W40_lower"]
        k37_40_hi = c40["comparisons"]["K37_to_W40_upper"]

        q3_ok = bool(
            qualified
            and w20["n_fail_claim"] == 0
            and c40["n_fail_claim"] == 0
            and w20_40_lo["status"] == "supports_within_10pct"
            and w20_40_hi["status"] == "supports_within_10pct"
        )
        q4_ok = bool(
            qualified
            and k37["n_fail_claim"] == 0
            and c40["n_fail_claim"] == 0
            and k37_40_lo["status"] == "supports_within_10pct"
            and k37_40_hi["status"] == "supports_within_10pct"
            and c20["k37_construction"]["replay_status"] == "exact_unrounded_replay"
        )
        positive_claim_margin_usable = bool(
            c20["gamma_check"]["passed"]
            and zero_flags_claim_screen_bracket_and_pos_guard
            and u_ok
            and c40["status"] == "completed"
            and k37["n_fail_claim"] == 0
            and w20["n_fail_claim"] == 0
            and c40["n_fail_claim"] == 0
            and w20_40_lo["status"] == "supports_within_10pct"
            and w20_40_hi["status"] == "supports_within_10pct"
            and k37_40_lo["status"] == "supports_within_10pct"
            and k37_40_hi["status"] == "supports_within_10pct"
            and c20["k37_construction"]["replay_status"] == "exact_unrounded_replay"
        )

        missing_guard_note = (
            "lower_edge M_guard=0.0 (missing_zero_or_nonpositive): factoring at zero-slack s_lo == f_6(X) "
            "triggers perturbed pivots (4 on K21/K25/K37, 2 on W10, 4 cumulative on W20, 2 on W40; below=5 != 6), "
            "failing strict Section 6.1 all-reported-counts qualification and withdrawing any lower-guard or "
            "unconditional qualification claim on tpms_schwarzp at n=20; positive claim-margin and upper-edge "
            "comparisons have zero pivot/parity flags and remain numerically usable."
            if c20["margins"]["K37"]["lower"]["missing_guard_margin"]
            else "both claim and guard margins positive on both edges; zero odd/perturbed flags across all reported counts"
        )

        part2_cases_summary[cname] = {
            "spec": c20["spec"],
            "nu": c20["nu"],
            "n": c20["n"],
            "ndof": c20["ndof"],
            "below_band": c20["below_band"],
            "claim": c20["claim"],
            "safe": c20["safe"],
            "k37_replay_status": c20["k37_construction"]["replay_status"],
            "qualified": qualified,
            "qualification_breakdown": {
                "strict_all_reported_counts_qualified": qualified,
                "gamma_check_passed": bool(c20["gamma_check"]["passed"]),
                "u_solver_and_comparison_ok": bool(u_ok),
                "w40_completed": bool(c40["status"] == "completed"),
                "zero_flags_all_reported_counts": bool(zero_flags_all_reported_counts),
                "zero_flags_claim_screen_bracket_and_positive_guard": bool(zero_flags_claim_screen_bracket_and_pos_guard),
                "odd_counts_by_set": odd_by_set,
                "perturbed_counts_by_set": perturbed_by_set,
                "safe_guard_counts": {
                    "K37_n_fail_safe_lo": int(k37["n_fail_safe_lo"]),
                    "K37_n_fail_safe_hi": int(k37["n_fail_safe_hi"]),
                    "W40_safe_lo_pass_at_k_lo": bool(c40["extremizer_safe_counts"]["safe_lo_pass_at_k_lo"]),
                    "W40_safe_hi_pass_at_k_hi": bool(c40["extremizer_safe_counts"]["safe_hi_pass_at_k_hi"]),
                },
                "positive_claim_margin_comparison_usable": positive_claim_margin_usable,
            },
            "missing_guard_note": missing_guard_note,
            "verdict_Q3_dense_convergence": "supports" if q3_ok else "inconclusive",
            "verdict_Q4_37pt_adequacy": "supports" if q4_ok else "inconclusive",
            "edges_by_set": {
                "K21": {"n_k": c20["comparators"]["K21"]["n_k"], "n_fail_claim": c20["comparators"]["K21"]["n_fail_claim"],
                        "e_lo": c20["comparators"]["K21"]["lower_edge"]["e"], "k_lo": c20["comparators"]["K21"]["lower_edge"]["k_over_pi"],
                        "L_lo": c20["comparators"]["K21"]["lower_edge"]["L"], "U_lo": c20["comparators"]["K21"]["lower_edge"]["U"],
                        "u_lo": c20["comparators"]["K21"]["lower_edge"]["u_solver"],
                        "e_hi": c20["comparators"]["K21"]["upper_edge"]["e"], "k_hi": c20["comparators"]["K21"]["upper_edge"]["k_over_pi"],
                        "L_hi": c20["comparators"]["K21"]["upper_edge"]["L"], "U_hi": c20["comparators"]["K21"]["upper_edge"]["U"],
                        "u_hi": c20["comparators"]["K21"]["upper_edge"]["u_solver"]},
                "K25": {"n_k": c20["comparators"]["K25"]["n_k"], "n_fail_claim": c20["comparators"]["K25"]["n_fail_claim"],
                        "e_lo": c20["comparators"]["K25"]["lower_edge"]["e"], "k_lo": c20["comparators"]["K25"]["lower_edge"]["k_over_pi"],
                        "L_lo": c20["comparators"]["K25"]["lower_edge"]["L"], "U_lo": c20["comparators"]["K25"]["lower_edge"]["U"],
                        "u_lo": c20["comparators"]["K25"]["lower_edge"]["u_solver"],
                        "e_hi": c20["comparators"]["K25"]["upper_edge"]["e"], "k_hi": c20["comparators"]["K25"]["upper_edge"]["k_over_pi"],
                        "L_hi": c20["comparators"]["K25"]["upper_edge"]["L"], "U_hi": c20["comparators"]["K25"]["upper_edge"]["U"],
                        "u_hi": c20["comparators"]["K25"]["upper_edge"]["u_solver"]},
                "K37": {"n_k": c20["comparators"]["K37"]["n_k"], "n_fail_claim": c20["comparators"]["K37"]["n_fail_claim"],
                        "e_lo": c20["comparators"]["K37"]["lower_edge"]["e"], "k_lo": c20["comparators"]["K37"]["lower_edge"]["k_over_pi"],
                        "L_lo": c20["comparators"]["K37"]["lower_edge"]["L"], "U_lo": c20["comparators"]["K37"]["lower_edge"]["U"],
                        "u_lo": c20["comparators"]["K37"]["lower_edge"]["u_solver"],
                        "e_hi": c20["comparators"]["K37"]["upper_edge"]["e"], "k_hi": c20["comparators"]["K37"]["upper_edge"]["k_over_pi"],
                        "L_hi": c20["comparators"]["K37"]["upper_edge"]["L"], "U_hi": c20["comparators"]["K37"]["upper_edge"]["U"],
                        "u_hi": c20["comparators"]["K37"]["upper_edge"]["u_solver"]},
                "W10": {"n_k": 286, "n_fail_claim": c20["W10"]["n_fail_claim"],
                        "e_lo": c20["W10"]["lower_edge"]["e"], "k_lo": c20["W10"]["lower_edge"]["k_over_pi"],
                        "L_lo": c20["W10"]["lower_edge"]["L"], "U_lo": c20["W10"]["lower_edge"]["U"],
                        "u_lo": c20["W10"]["lower_edge"]["u_solver"],
                        "e_hi": c20["W10"]["upper_edge"]["e"], "k_hi": c20["W10"]["upper_edge"]["k_over_pi"],
                        "L_hi": c20["W10"]["upper_edge"]["L"], "U_hi": c20["W10"]["upper_edge"]["U"],
                        "u_hi": c20["W10"]["upper_edge"]["u_solver"]},
                "W20": {"n_k": 1771, "n_fail_claim": c20["W20"]["n_fail_claim"],
                        "e_lo": c20["W20"]["lower_edge"]["e"], "k_lo": c20["W20"]["lower_edge"]["k_over_pi"],
                        "L_lo": c20["W20"]["lower_edge"]["L"], "U_lo": c20["W20"]["lower_edge"]["U"],
                        "u_lo": c20["W20"]["lower_edge"]["u_solver"],
                        "e_hi": c20["W20"]["upper_edge"]["e"], "k_hi": c20["W20"]["upper_edge"]["k_over_pi"],
                        "L_hi": c20["W20"]["upper_edge"]["L"], "U_hi": c20["W20"]["upper_edge"]["U"],
                        "u_hi": c20["W20"]["upper_edge"]["u_solver"]},
                "W40": {"n_k": 12341, "n_fail_claim": c40["n_fail_claim"],
                        "e_lo": c40["lower_edge"]["e"], "k_lo": c40["lower_edge"]["k_over_pi"],
                        "L_lo": c40["lower_edge"]["L"], "U_lo": c40["lower_edge"]["U"],
                        "u_lo": c40["lower_edge"]["u_solver"],
                        "e_hi": c40["upper_edge"]["e"], "k_hi": c40["upper_edge"]["k_over_pi"],
                        "L_hi": c40["upper_edge"]["L"], "U_hi": c40["upper_edge"]["U"],
                        "u_hi": c40["upper_edge"]["u_solver"]},
            },
            "margins_K37": c20["margins"]["K37"],
            "W20_to_W40": {"lower": w20_40_lo, "upper": w20_40_hi},
            "K37_to_W40": {"lower": k37_40_lo, "upper": k37_40_hi},
            "s40_feasibility_gate": c40["feasibility_gate"],
            "sandwich_audit": {
                "W10": c20["W10"]["sandwich_audit"],
                "W20": c20["W20"]["sandwich_audit"],
                "W40": c40["sandwich_audit"],
            },
        }

        for sname in ("K21", "K25", "K37", "W10", "W20", "W40"):
            ed = part2_cases_summary[cname]["edges_by_set"][sname]
            nested_csv_rows.append({
                "case": cname,
                "set": sname,
                "n_k": ed["n_k"],
                "n_fail_claim": ed["n_fail_claim"],
                "e_lo": f"{ed['e_lo']:.12f}",
                "L_lo": f"{ed['L_lo']:.12f}",
                "U_lo": f"{ed['U_lo']:.12f}",
                "u_lo": f"{ed['u_lo']:.4e}",
                "k_lo_over_pi": str(ed["k_lo"]),
                "e_hi": f"{ed['e_hi']:.12f}",
                "L_hi": f"{ed['L_hi']:.12f}",
                "U_hi": f"{ed['U_hi']:.12f}",
                "u_hi": f"{ed['u_hi']:.4e}",
                "k_hi_over_pi": str(ed["k_hi"]),
                "M_claim_lo": f"{c20['margins']['K37']['lower']['M_claim']:.10f}",
                "M_guard_lo": f"{c20['margins']['K37']['lower']['M_guard']:.10f}",
                "M_claim_hi": f"{c20['margins']['K37']['upper']['M_claim']:.10f}",
                "M_guard_hi": f"{c20['margins']['K37']['upper']['M_guard']:.10f}",
                "odd_total": odd_by_set[sname],
                "perturbed_total": perturbed_by_set[sname],
                "strict_qualified": qualified,
            })

    # Q5: n=30 quarter-phase outside-wedge audit
    sym_ok = bool(p3["symmetry_gate"]["d3d_verified_both_phases"])
    p0 = p3["phase_0.0"]
    p025 = p3["phase_0.25"]
    neg_ctrl_ok = bool(p0["union_final"]["counts_overall"]["claim_B_n_fail"] > 0
                       and p025["union_final"]["counts_overall"]["claim_B_n_fail"] > 0)
    pos_probes_ok = bool(
        p0["union_final"]["counts_overall"]["claim_A_n_fail"] == 0
        and p0["union_final"]["counts_overall"]["safe_lo_n_fail"] == 0
        and p0["union_final"]["counts_overall"]["safe_hi_n_fail"] == 0
        and p025["union_final"]["counts_overall"]["claim_A_n_fail"] == 0
        and p025["union_final"]["counts_overall"]["safe_lo_n_fail"] == 0
        and p025["union_final"]["counts_overall"]["safe_hi_n_fail"] == 0
    )
    n30_flags_ok = bool(
        p0["gamma_check"]["passed"] and p025["gamma_check"]["passed"]
        and p0["union_final"]["odd_total"] == 0 and p0["union_final"]["perturbed_total"] == 0
        and p025["union_final"]["odd_total"] == 0 and p025["union_final"]["perturbed_total"] == 0
    )
    n30_edges_ok = all(
        v["status"] == "supports_within_10pct"
        for ph in (p0, p025)
        for v in ph["comparisons"].values()
    )
    verdict_q5 = "supports" if (sym_ok and neg_ctrl_ok and pos_probes_ok and n30_flags_ok and n30_edges_ok) else "inconclusive"

    # Reused-k nuance at phase=0.25
    p025_X_f6 = p3_p025_cache["1.0000000000,0.0000000000,0.0000000000"]["f6"]
    p025_R_f6 = p3_p025_cache["1.0000000000,1.0000000000,1.0000000000"]["f6"]
    p025_M_f7 = p3_p025_cache["1.0000000000,1.0000000000,0.0000000000"]["f7"]
    reused_k_nuance = {
        "archived_reused_k_lo_phase025": 0.33386617786357636,
        "reproduced_X_f6_phase025": p025_X_f6,
        "true_in_wedge_R_f6_phase025": p025_R_f6,
        "diff_R_minus_X_phase025": p025_R_f6 - p025_X_f6,
        "rel_pct_R_minus_X_phase025": (p025_R_f6 - p025_X_f6) / p025_X_f6 * 100.0,
        "archived_reused_k_hi_phase025": 0.6937038854772473,
        "reproduced_M_f7_phase025": p025_M_f7,
        "note": (
            "At phase=0.25, the lower-edge (band-6) extremizer switches inside the 1/48 wedge from X=(1,0,0) "
            "(used by phase=0.0 and archived reused-k phase_edges) to R=(1,1,1), raising the phase-0.25 lower edge "
            "by 9.97e-4 (+0.299%), while remaining well below both the phase-0.0 lower edge (0.341332) and the "
            "historical safe lower guard (0.348688). Outside-wedge mixed-sign orbits add zero inward shift."
        ),
    }

    # Build n=30 CSV table for T13 / writer
    n30_csv_rows = []
    for ph_label, ph_obj in (("0.0", p0), ("0.25", p025)):
        for dname in ("G_pi4_signed", "K37_signed", "G_pi8_signed", "L_refine_only", "union_final"):
            d = ph_obj[dname]
            ca, ci, co = d["counts_overall"], d["counts_in_wedge"], d["counts_out_wedge"]
            eo, ei, eout = d["edges_overall"], d["edges_in_wedge"], d["edges_out_wedge"]
            n30_csv_rows.append({
                "phase": ph_label,
                "domain": dname,
                "n_k_total": ca["n_k"],
                "n_k_in": ci["n_k"],
                "n_k_out": co["n_k"],
                "claim_A_fail": ca["claim_A_n_fail"],
                "safe_lo_fail": ca["safe_lo_n_fail"],
                "safe_hi_fail": ca["safe_hi_n_fail"],
                "claim_B_fail_total": ca["claim_B_n_fail"],
                "claim_B_fail_in": ci["claim_B_n_fail"],
                "claim_B_fail_out": co["claim_B_n_fail"],
                "e_lo_overall": f"{eo['lower_edge']['e']:.10f}",
                "k_lo_overall": str(eo["lower_edge"]["k_over_pi"]),
                "e_lo_in": f"{ei['lower_edge']['e']:.10f}",
                "e_lo_out": f"{eout['lower_edge']['e']:.10f}",
                "e_hi_overall": f"{eo['upper_edge']['e']:.10f}",
                "k_hi_overall": str(eo["upper_edge"]["k_over_pi"]),
                "e_hi_in": f"{ei['upper_edge']['e']:.10f}",
                "e_hi_out": f"{eout['upper_edge']['e']:.10f}",
                "odd_total": d["odd_total"],
                "perturbed_total": d["perturbed_total"],
            })

    # Production disposition for T22 strictly per frozen Section 6.1 & 6.3
    all_q3_ok = all(v["verdict_Q3_dense_convergence"] == "supports" for v in part2_cases_summary.values())
    all_q4_ok = all(v["verdict_Q4_37pt_adequacy"] == "supports" for v in part2_cases_summary.values())
    any_contradiction = (
        verdict_q1_q2 == "contradicts"
        or any(
            v["verdict_Q3_dense_convergence"] == "contradicts" or v["verdict_Q4_37pt_adequacy"] == "contradicts"
            for v in part2_cases_summary.values()
        )
        or verdict_q5 == "contradicts"
    )
    any_missing_guard = any(
        p2_w20["cases"][c]["margins"]["K37"]["lower"]["missing_guard_margin"]
        or p2_w20["cases"][c]["margins"]["K37"]["upper"]["missing_guard_margin"]
        for c in part2_cases_summary
    )
    if any_contradiction:
        disposition_code = "augment_sampling_policy"
    elif all_q3_ok and all_q4_ok and verdict_q5 == "supports" and not any_missing_guard:
        disposition_code = "retain_37pt_scoped"
    else:
        disposition_code = "limit_or_withdraw_affected_claim"

    overall_outcome = (
        "contradicts" if any_contradiction else (
            "supports" if disposition_code == "retain_37pt_scoped" else "partly_supports"
        )
    )

    disposition = {
        "task_id": "T02",
        "production_disposition": disposition_code,
        "augment_sampling_policy_triggered": any_contradiction,
        "verdicts": {
            "Q1_Q2_A1_mismatch_and_reconciliation": verdict_q1_q2,
            "Q3_nested_W10_W20_W40_convergence": {k: v["verdict_Q3_dense_convergence"] for k, v in part2_cases_summary.items()},
            "Q4_37pt_sparse_adequacy": {k: v["verdict_Q4_37pt_adequacy"] for k, v in part2_cases_summary.items()},
            "Q5_n30_quarter_phase_outside_wedge": verdict_q5,
        },
        "positive_claim_margin_usability": {
            k: v["qualification_breakdown"]["positive_claim_margin_comparison_usable"]
            for k, v in part2_cases_summary.items()
        },
        "sampling_policy_recommendation": (
            "Emit limit_or_withdraw_affected_claim under the frozen Section 6.1 and 6.3 decision rules. "
            "No contradiction occurred on any completed grid (augment_sampling_policy is NOT triggered): "
            "A.1 (Q1/Q2), three of four n=20 cases (sl_exact, cb_06875_n20, strut_bcc), and the n=30 "
            "quarter-phase outside-wedge audit (cb_06875_n30, Q5) all pass strict full-count qualification "
            "with zero odd/perturbed pivots, zero missed claim or guard failures, and zero inward point shift. "
            "On the fourth n=20 case (tpms_schwarzp), the archived lower guard equals the exact band-6 eigenvalue "
            "at X (s_lo == f_6(X) = 0.4798839383592626, M_guard_lo = 0.0), causing perturbed PARDISO pivots "
            "(4 on K21/K25/K37, 2 on W10, 4 cumulative on W20, 2 on W40; below = 5 instead of 6) that fail "
            "strict Section 6.1 all-reported-counts qualification. Keep A.1, the three strictly qualified n=20 "
            "cases, and the n=30 case intact as discrete-grid evidence against mandating dense-grid replacement; "
            "withdraw any unconditional full-count qualification or lower-guard-margin claim on tpms_schwarzp at "
            "n=20 (retaining its zero-pivot positive claim-margin and upper-edge comparisons explicitly as limited "
            "numerical evidence). Moving to retain_37pt_scoped for T22 requires an explicit author ruling on this "
            "zero-slack lower-guard probe (or retaining the 37-point set with the tpms_schwarzp limitation preserved)."
        ),
        "mandatory_scope_qualifications_for_T22_and_manuscript": [
            "A.1 correction: exclude mismatched rounded row thin_sl_c0.357_w0.109_nu0.3 from the historical S=20 dense-scan tally (reconciled scope: 11 matched rows, 19,481 k-points, 0 claim failures, 0 edge misses; 9/11 pass the released n=40 3-voxel feature rule while thin_sl_c0.402_w0.061_nu0.3 and filter_316L fail it).",
            "tpms_schwarzp strict qualification limitation (n=20): the archived lower guard has zero slack (M_guard_lo = 0.0, s_lo == f_6(X) = 0.4798839383592626), so factoring directly at s_lo triggers perturbed pivots (4 on K21/K25/K37, 2 on W10, 4 cumulative on W20, 2 on W40) with below = 5 instead of 6. Under the frozen Section 6.1 all-reported-counts gate, tpms_schwarzp is unqualified/inconclusive for Q3 and Q4, withdrawing any unconditional 4-case qualification or lower-guard-margin buffer claim at n=20. All claim counts, screening counts, bracket endpoints, and positive upper-guard counts on tpms_schwarzp have 0 odd/perturbed flags and 0 claim failures, so the positive claim-margin (M_claim_lo = 0.002270, delta_worst = 5.04e-7 = 0.0222% of M_claim_lo) and upper-edge (M_eff_hi = 0.011138, delta_worst = 8.81e-7 = 0.0079% of M_eff_hi) comparisons remain numerically usable as limited evidence.",
            "cb_06875_n30 at phase=0.25 breaks Oh mirror symmetry down to D3d = S3 x {+/-I} (up to 0.165% mirror splitting on band 6 at k_sym), yet Claim A and the historical upper guard survive all 675 D3d orbits (including 432 strictly outside-wedge orbits and local pi/16, pi/32 refinement) with zero inward point shift beyond matched in-wedge K37 (worst-case uncertainty-inclusive inward movement <= 7.32e-7, <= 0.00685% of M_eff across both phases). However, the archived reused-k phase_edges missed the in-wedge lower-edge extremizer switch from X to R at phase=0.25 (+9.97e-4); T22 should document this reused-k phase-edge caveat (and may optionally evaluate all four high-symmetry vertices {G, X, M, R} during phase-edge checks).",
            "Sampled wave-vector convergence on a fixed discrete mesh (n=20 or n=30) is distinct from spatial mesh convergence and never proves continuous Brillouin-zone band-gap closure.",
            "Single-cell n=30 outside-wedge confirmation (cb_06875_n30) is not a general symmetry-invariance theorem across all geometries.",
        ],
        "source_files": [
            "tasks/T02/part1_results.json",
            "tasks/T02/part2_w20_all.json",
            "tasks/T02/part2_w40_all.json",
            "tasks/T02/part3_results.json",
            "tasks/T02/t02_summary.json",
        ],
    }

    master = {
        "task_id": "T02",
        "analysis_plan_sha256_verified": plan_hash == expected_hash,
        "overall_outcome": overall_outcome,
        "production_disposition": disposition,
        "part1_reconciliation_summary": p1["reconciliation"]["summary"],
        "part1_r_point_comparison": p1["r_point_control"]["comparison"],
        "part1_r_point_qualification": p1["r_point_control"]["qualification"],
        "part1_auxiliary_x_bracket_note": (
            "Both primary R-point band-6 brackets meet the <= 1e-8 f* target (rel_half_width = 5.00e-9, zero perturbed pivots). "
            "Both auxiliary X-point band-7 brackets have rel_half_width = 1.50e-8 (u_solver = 1.38e-8), exceeding the procedural "
            "1e-8 target because shifts within +/-1.4e-8 f* trigger PARDISO perturbed pivots (perturbed=2) under default iparm(10)=13, "
            "while remaining well below the governing Section 6.1 qualification threshold (1e-7 f*)."
        ),
        "part2_cases": part2_cases_summary,
        "part3_symmetry_gate_summary": {
            "k_sym_over_pi": p3["symmetry_gate"]["k_sym_over_pi"],
            "verified_subgroup": p3["symmetry_gate"]["verified_subgroup"],
            "phase_0.0_mesh": {
                "s3_max_diff_sub6": p3["symmetry_gate"]["mesh_symmetry"]["phase_0.0"]["s3_max_diff_sub6"],
                "oh_max_diff_sub6": p3["symmetry_gate"]["mesh_symmetry"]["phase_0.0"]["oh_max_diff_sub6"],
            },
            "phase_0.25_mesh": {
                "s3_max_diff_sub6": p3["symmetry_gate"]["mesh_symmetry"]["phase_0.25"]["s3_max_diff_sub6"],
                "mirror_x_min_roll_cov": p3["symmetry_gate"]["mesh_symmetry"]["phase_0.25"]["single_axis_mirrors_best_integer_roll"]["x"]["cov_min_roll_diff"],
                "mirror_x_min_roll_sub6": p3["symmetry_gate"]["mesh_symmetry"]["phase_0.25"]["single_axis_mirrors_best_integer_roll"]["x"]["sub6_min_roll_diff"],
            },
            "phase_0.0_bloch": {
                "s3_max_rel_b6": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.0"]["s3_max_rel_diff_b6"],
                "s3_max_rel_b7": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.0"]["s3_max_rel_diff_b7"],
                "inv_rel_b6": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.0"]["inv_rel_diff_b6"],
                "inv_rel_b7": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.0"]["inv_rel_diff_b7"],
                "mirror_max_rel_b6": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.0"]["mirror_max_rel_diff_b6"],
                "mirror_max_rel_b7": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.0"]["mirror_max_rel_diff_b7"],
            },
            "phase_0.25_bloch": {
                "s3_max_rel_b6": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["s3_max_rel_diff_b6"],
                "s3_max_rel_b7": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["s3_max_rel_diff_b7"],
                "inv_rel_b6": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["inv_rel_diff_b6"],
                "inv_rel_b7": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["inv_rel_diff_b7"],
                "mirror_max_rel_b6": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["mirror_max_rel_diff_b6"],
                "mirror_max_rel_b7": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["mirror_max_rel_diff_b7"],
                "mirror_diffs": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["mirror_diffs"],
            },
        },
        "part3_domain_counts": p3["domain_counts"],
        "part3_reused_k_nuance": reused_k_nuance,
        "part3_verdict": verdict_q5,
    }

    (T02_DIR / "t02_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    (T02_DIR / "t02_disposition_for_T22.json").write_text(json.dumps(disposition, indent=2), encoding="utf-8")

    # Write CSV data tables for T13 figure maker and writer
    with (T02_DIR / "t02_nested_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(nested_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(nested_csv_rows)

    with (T02_DIR / "t02_n30_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(n30_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(n30_csv_rows)

    # Compact figure-data JSON for T13
    fig_data = {
        "purpose": "Structured wave-vector convergence, A.1 exact-vs-rounded R-point, and n=30 quarter-phase outside-wedge data for T13 figures",
        "part1_r_point": p1["r_point_control"]["comparison"],
        "part1_reconciliation": p1["reconciliation"]["summary"],
        "part2_nested_and_comparators": nested_csv_rows,
        "part3_n30_domains": n30_csv_rows,
        "part3_symmetry_mirror_splittings_phase025": p3["symmetry_gate"]["bloch_symmetry"]["phase_0.25"]["mirror_diffs"],
        "part3_reused_k_nuance": reused_k_nuance,
    }
    (T02_DIR / "t02_figure_data_for_T13.json").write_text(json.dumps(fig_data, indent=2), encoding="utf-8")

    print("Compiled T02 summary cleanly!")
    print("  ANALYSIS_PLAN.md sha256 verified:", master["analysis_plan_sha256_verified"])
    print("  Production disposition for T22:", disposition_code)
    print("  Verdicts:", json.dumps(disposition["verdicts"], indent=2))


if __name__ == "__main__":
    main()
