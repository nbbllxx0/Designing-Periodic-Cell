"""Independent self-audit of all Task T21 outputs, checkpoints, plan invariance,
and numerical invariants."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

T21_DIR = Path(__file__).resolve().parent
if str(T21_DIR) not in sys.path:
    sys.path.insert(0, str(T21_DIR))

import t21_core as c21  # noqa: E402


def main() -> None:
    print("=== T21 Independent Output Audit ===", flush=True)

    # 1. Plan sha256 invariance
    h = c21.verify_plan_sha256()
    print(f"[OK] ANALYSIS_PLAN.md sha256 intact: {h}", flush=True)

    # 2. Required Layer 1-4 files exist and parse cleanly
    required_files = [
        "fixed_k_shifts.json",
        "fixed_k_shifts.csv",
        "sampled_boundary_shifts.json",
        "sampled_boundary_shifts.csv",
        "propagated_effects.json",
        "propagated_effects.csv",
        "p1_claim_decisions.csv",
        "p1_reference_fits.csv",
        "p2_guard_replays.csv",
        "t21_qualification_table.json",
        "t21_qualification_table.csv",
        "t08_frozen_reference_thresholds.json",
        "t21_summary.json",
    ]
    for fn in required_files:
        p = T21_DIR / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output file: {p}"
    print(f"[OK] All {len(required_files)} Layer 1-4 output files exist and are non-empty.", flush=True)

    s0 = json.loads((T21_DIR / "checkpoints" / "stage0_verification.json").read_text(encoding="utf-8"))
    l1 = json.loads((T21_DIR / "fixed_k_shifts.json").read_text(encoding="utf-8"))
    l2 = json.loads((T21_DIR / "sampled_boundary_shifts.json").read_text(encoding="utf-8"))
    l3 = json.loads((T21_DIR / "propagated_effects.json").read_text(encoding="utf-8"))
    qt = json.loads((T21_DIR / "t21_qualification_table.json").read_text(encoding="utf-8"))
    t08 = json.loads((T21_DIR / "t08_frozen_reference_thresholds.json").read_text(encoding="utf-8"))
    sm = json.loads((T21_DIR / "t21_summary.json").read_text(encoding="utf-8"))

    # 2b. Verify Stage 0 strict gate enforcement (real-N fast path disabled, unconditional complex_2N)
    assert s0["q_mesh_all_passed"] is True
    assert s0["real_fastpath_authorized"] is False
    assert s0["governing_solver_formulation"] == "complex_2N_Hermitian_unconditional"
    assert s0["n_crosschecks_passed_literal_abs_1e13"] == 3
    assert s0["all_passed_literal_abs_1e13"] is False
    assert s0["fastpath_gate_outcome"] is not None
    print(
        f"[OK] Stage 0 strict gate enforced: real_fastpath_authorized=False "
        f"(literal_abs_1e13={s0['n_crosschecks_passed_literal_abs_1e13']}/6), "
        f"governing_solver={s0['governing_solver_formulation']}.",
        flush=True,
    )

    # 3. Verify 100% of Layer 1 solved pencils pass every solver/indexing/SPD/Hermitian/residual invariant
    #    AND 100% use canonical complex_2N (zero real_N fast-path uses)
    bad_l1 = []
    non_c2n = []
    for r in l1["rows"]:
        if r["method"] not in ("MethodA_complex_2N", "MethodB_complex_2N"):
            non_c2n.append((r["case"], r["level"], r["k_label"], r["method"]))
        ok = (
            r["qualified"]
            and r["certified"]
            and r["residual_tol_ok"]
            and r["herm_ok"]
            and r["M_spd_ok"]
            and r["stiffness_spectrum_ok"]
            and r["all_inertia_exact"]
            and r["positive_lower_bound_validated"]
            and r["n_odd"] == 0
            and r["n_perturbed"] == 0
        )
        if not ok:
            bad_l1.append((r["case"], r["level"], r["k_label"], r["side"]))
    assert not non_c2n, f"Found non-complex_2N pencils: {non_c2n[:5]}"
    assert not bad_l1, f"Unqualified Layer 1 rows: {bad_l1[:5]}"
    assert l1["n_pencils_complex_2N"] == l1["n_pencils_total"] == 592
    assert l1["n_pencils_real_N"] == 0
    rrs = l1["residual_regime_summary"]
    n_mean = rrs["meaningful_regime"]["n_rows"]
    n_canc = rrs["cancel_limited_regime"]["n_rows"]
    n_canc_exc = rrs["cancel_limited_subset_exceeding_ordinary_rel_res_K_1e11"]["n_rows"]
    assert n_mean + n_canc == l1["n_mode_rows"] == 1184
    assert rrs["meaningful_regime"]["n_passed"] == n_mean
    assert rrs["cancel_limited_regime"]["n_passed"] == n_canc
    assert rrs["all_mode_rows_residual_tol_ok"] is True
    print(
        f"[OK] All {l1['n_mode_rows']} Layer 1 mode rows ({l1['n_pencils_total']} pencils, 100% complex_2N, 0 real_N) "
        f"pass 100% of Q-Solver invariants ({n_mean} meaningful + {n_canc} cancel-limited [{n_canc_exc} rel_K>1e-11]).",
        flush=True,
    )

    # 4. Verify Stage 1 (93) and Stage 3 (168) exact pencil counts + exact T20 W3 overlap decomposition
    lo_rows = [r for r in l1["rows"] if r["side"] == "lo"]
    s1_cnt = sum(1 for r in lo_rows if r["source_stage"] == "stage1_p1_matched")
    s3_cnt = sum(1 for r in lo_rows if r["source_stage"] == "stage3_p2a_vertex")
    n_t20_sol = sum(1 for r in lo_rows if r["prior_T20_solved"])
    n_t20_exc = sum(1 for r in lo_rows if r["prior_T20_inertia_excluded"])
    n_t20_zero = sum(1 for r in lo_rows if not r["prior_T20_any_coverage"])
    n_t20_mesh = sum(1 for r in lo_rows if r["prior_T20_mesh_k37_membership"])
    assert s1_cnt == 93, f"Expected 93 Stage 1 pencils, got {s1_cnt}"
    assert s3_cnt == 168, f"Expected 168 Stage 3 pencils, got {s3_cnt}"
    assert n_t20_sol == 15, f"Expected 15 prior T20 solved pencils, got {n_t20_sol}"
    assert n_t20_exc == 9, f"Expected 9 prior T20 inertia-excluded pencils, got {n_t20_exc}"
    assert n_t20_zero == 568, f"Expected 568 zero-prior-T20 pencils, got {n_t20_zero}"
    assert n_t20_mesh == 36, f"Expected 36 mesh+K37 pencils, got {n_t20_mesh}"
    print(
        f"[OK] Exact pencil & T20 W3 overlap counts verified: Stage1={s1_cnt}, Stage3={s3_cnt}, "
        f"prior_T20_solved={n_t20_sol}, prior_T20_excluded={n_t20_exc}, zero_prior={n_t20_zero}, "
        f"newly_eigensolved={592 - n_t20_sol}, mesh_K37={n_t20_mesh}.",
        flush=True,
    )

    # 5. Verify Layer 2 disjoint partition invariant, complex_2N screening shift re-verification, P1 S_dense & negative controls
    bad_part = []
    for r in l2["rows"]:
        if r["n_solved"] + r["n_inertia_excluded"] + r["n_unresolved"] != r["domain_size"]:
            bad_part.append((r["case"], r["level"], r["domain"], r["side"], r["n_solved"], r["n_inertia_excluded"], r["n_unresolved"], r["domain_size"]))
    assert not bad_part, f"Layer 2 non-disjoint partition rows: {bad_part[:5]}"
    assert l2["p1_screening_shift_audit"]["all_complex_2N_and_strictly_valid"] is True
    assert l2["p2_screening_shift_audit"]["all_complex_2N_and_strictly_valid"] is True
    assert l2["p1_s_dense_all_resolved"] is True
    assert qt["n_new_sync_q2_evaluated"] == 4
    assert qt["n_historical_negative_controls"] == 6
    assert qt["n_historical_negative_controls_disqualified"] == 6
    print(
        f"[OK] Layer 2 disjoint partition verified on all {l2['n_rows']} rows; "
        f"{l2['p1_screening_shift_audit']['n_excluded_checks_verified']} P1 and "
        f"{l2['p2_screening_shift_audit']['n_excluded_checks_verified']} P2 inertia exclusions re-verified against complex_2N; "
        f"qualification table: {qt['n_new_sync_q2_qualified']}/4 new sync Q2 qualified, "
        f"{qt['n_historical_negative_controls_disqualified']}/6 historical negative controls disqualified.",
        flush=True,
    )

    # 6. Verify 32 P1 reference fits, 32 P1 claim decisions, 64 joint grades (0 truth mismatches), and 52 matched P2 guards
    assert len(l3["p1_reference_fits"]) == 32
    assert len(l3["p1_claim_decisions"]) == 32
    assert len(l3["p1_joint_grading"]) == 64
    assert all(r["claim_truth_matches_t03"] and r["claim_truth_invariant_64_corners"] for r in l3["p1_claim_decisions"])
    assert all(r["claim_max_combined_over_tau"] <= 1.0 for r in l3["p1_claim_decisions"])
    assert all(
        r["verdict_matches_t03"] and r["verdict_invariant_all_corners"] and r["claim_truth_matches_t03"] and r["claim_truth_invariant_64_corners"]
        for r in l3["p1_joint_grading"]
    )
    p2_m_guards = [r for r in l3["p2_guard_replays"] if r["domain_mode"] == "matched"]
    assert len(p2_m_guards) == 52, f"Expected 52 matched P2 guard evals, got {len(p2_m_guards)}"
    print(
        f"[OK] Layer 3 counts & claim invariants verified: 32 P1 fits, 32 P1 claim decisions (0 mismatches), "
        f"64 P1 joint grades (0 mismatches), 52 matched + {len(l3['p2_guard_replays']) - 52} S_vox P2 guard replays.",
        flush=True,
    )

    # 6b. Verify optional doubled-sampling excess above continuum extrapolation uncertainty intervals are present
    for r in l3["p2_factorial_contrasts"]:
        for k_req in (
            "excess_dbl_hex8i_over_q2_ext_hgeom",
            "excess_dbl_hex8i_over_q2_ext_hgeom_lo_solver",
            "excess_dbl_hex8i_over_q2_ext_hgeom_hi_solver",
            "excess_dbl_hex8i_over_q2_ext_hgeom_u_idx",
            "excess_dbl_hex8i_over_q2_ext_hgeom_2u_ref_lo",
            "excess_dbl_hex8i_over_q2_ext_hgeom_2u_ref_hi",
        ):
            assert k_req in r and r[k_req] is not None, f"Missing {k_req} in p2_factorial_contrasts"
        assert r["excess_dbl_hex8i_over_q2_ext_hgeom_lo_solver"] <= r["excess_dbl_hex8i_over_q2_ext_hgeom"] <= r["excess_dbl_hex8i_over_q2_ext_hgeom_hi_solver"]
        assert r["excess_dbl_hex8i_over_q2_ext_hgeom_2u_ref_lo"] <= r["excess_dbl_hex8i_over_q2_ext_hgeom_lo_solver"]
        assert r["excess_dbl_hex8i_over_q2_ext_hgeom_hi_solver"] <= r["excess_dbl_hex8i_over_q2_ext_hgeom_2u_ref_hi"]
    print(
        f"[OK] All {len(l3['p2_factorial_contrasts'])} p2_factorial_contrasts rows include solver & +/-2u_ref "
        f"uncertainty intervals for doubled-sampling excess above Q2 continuum extrapolation.",
        flush=True,
    )

    # 7. Verify T08 frozen contract has all 5 gates, unconditional complex_2N, complete S_dense (K_dfx + ibz_interior), edge+claim margin formulas, and claim_truth_rules
    for gk in ("gate_1_Q_Mesh", "gate_2_Q_Solver", "gate_3_Q_Domain", "gate_4_Q_Fit", "gate_5_Q_Margin", "grading_and_separation_contract"):
        assert gk in t08, f"Missing {gk} in t08_frozen_reference_thresholds.json"
    assert t08["gate_2_Q_Solver"]["linear_algebra_formulation"] == "complex_2N_Hermitian_unconditional"
    assert t08["gate_2_Q_Solver"]["real_symmetric_N_fastpath"]["permitted"] is False
    g3 = t08["gate_3_Q_Domain"]
    assert "K_dfx(cell)" in g3["predetermined_S_dense_construction"]
    assert "ibz_interior(40, seed=20261211)" in g3["predetermined_S_dense_construction"]
    sd_spec = g3["predetermined_S_dense_spec"]
    assert sd_spec["plan_reference"] == "ANALYSIS_PLAN.md:77"
    assert sd_spec["dedup_tol_rad"] == 1e-6
    assert sd_spec["ibz_interior"]["n_points"] == 40
    assert sd_spec["ibz_interior"]["seed"] == 20261211
    assert len(sd_spec["ibz_interior"]["points_over_pi"]) == 40
    assert sd_spec["K_dfx"]["empty_when_no_archived_dolfinx"] is True
    assert "claim_margin_formulas" in t08["gate_5_Q_Margin"]
    assert "claim_effective_denominator" in t08["gate_5_Q_Margin"]
    assert "edge_margin_formulas" in t08["gate_5_Q_Margin"]
    assert "claim_truth_rules" in t08["grading_and_separation_contract"]
    assert "claim_upper_refutation" in t08["grading_and_separation_contract"]["conforming_m4_upper_bound_checks"]
    print(
        "[OK] t08_frozen_reference_thresholds.json complete with all 5 gates, unconditional complex_2N "
        "(real_symmetric_N_fastpath.permitted=False), complete ANALYSIS_PLAN.md:77 S_dense contract "
        "(K_dfx + deterministic ibz_interior(40, seed=20261211) + 40 coordinates), edge & claim margin rules, and claim truth rules.",
        flush=True,
    )

    # 8. Verify summary self-consistency & operator ruling record
    assert sm["plan_sha256"] == h
    assert sm["pencil_inventory"]["total_solved_pencils"] == l1["n_pencils_total"]
    assert sm["p1_domain_and_qualification_summary"]["all_grades_invariant_and_match_t03"] is True
    assert sm["p1_domain_and_qualification_summary"]["all_claim_decisions_invariant_and_match_t03"] is True
    opr = sm["operator_ruling_2026_12_15"]
    assert opr["correction_budget_approval"]["approved_under_correction_budget"] is True
    assert opr["correction_budget_approval"]["active_complex_2N_cumulative_stages_0_to_4_s"] == 64134.85
    assert opr["stage5_contract_export_update"]["zero_new_fe_solves"] is True
    assert opr["stage5_contract_export_update"]["exported_complete_S_dense_with_K_dfx_and_ibz_interior_spec"] is True
    print(
        "[OK] t21_summary.json operator_ruling_2026_12_15 verified "
        "(cumulative Stages 0-4 = 64,134.85 s approved under correction budget; zero new FE solves).",
        flush=True,
    )
    print("\n=== ALL T21 AUDIT CHECKS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
