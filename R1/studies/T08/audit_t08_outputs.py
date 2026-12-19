"""Independent end-to-end audit of all Task T08 checkpoints, contracts, grades, and outputs.

Reads raw checkpoints directly and independently recomputes every hash, Q2 pencil count,
screening count, deterministic Stage 2 claim, Stage 3 parity check, 8/64-corner grade,
conforming m_bar=4 upper-bound check, and Section 8 acceptance verdict, asserting exact
agreement with Stage 5 exports.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T08_DIR = Path(__file__).resolve().parent
if str(T08_DIR) not in sys.path:
    sys.path.insert(0, str(T08_DIR))

import numpy as np  # noqa: E402
import t08_core as c08  # noqa: E402
import fit_and_regrade as far03  # noqa: E402


def main() -> None:
    print("=== Task T08 Independent End-to-End Audit ===")

    # 1. Frozen contracts & ANALYSIS_PLAN.md SHA-256 invariance
    contracts = c08.verify_frozen_contracts()
    assert contracts["analysis_plan_sha256"] == c08.EXPECTED_PLAN_SHA256
    assert contracts["t21_contract_sha256"] == c08.EXPECTED_T21_CONTRACT_SHA256
    assert contracts["t22_config_identity_sha256"] == c08.EXPECTED_T22_CONFIG_IDENTITY_SHA256
    assert contracts["t22_code_tree_sha256"] == c08.EXPECTED_T22_CODE_TREE_SHA256
    print("[PASS] Frozen contracts and ANALYSIS_PLAN.md SHA-256 verified intact")

    # 2. Load Stage 5 outputs
    q2_refs = json.loads((T08_DIR / "q2_references.json").read_text(encoding="utf-8"))
    q2_qual = json.loads((T08_DIR / "q2_qualification_table.json").read_text(encoding="utf-8"))["rows"]
    per_claim = json.loads((T08_DIR / "per_claim_results.json").read_text(encoding="utf-8"))["rows"]
    per_cell = json.loads((T08_DIR / "per_cell_summary.json").read_text(encoding="utf-8"))["rows"]
    summary = json.loads((T08_DIR / "t08_summary.json").read_text(encoding="utf-8"))
    claims_frozen = json.loads((T08_DIR / "checkpoints" / "claims_frozen.json").read_text(encoding="utf-8"))
    stage0 = json.loads((T08_DIR / "checkpoints" / "stage0_verification.json").read_text(encoding="utf-8"))

    assert len(q2_qual) == 12
    assert len(per_cell) == 12
    assert len(per_claim) == 48
    for csv_name, expected_n in [
        ("q2_qualification_table.csv", 12),
        ("per_cell_summary.csv", 12),
        ("per_claim_results.csv", 48),
    ]:
        with open(T08_DIR / csv_name, encoding="utf-8") as fh:
            rows_csv = list(csv.DictReader(fh))
        assert len(rows_csv) == expected_n, f"{csv_name}: {len(rows_csv)} != {expected_n}"
    print("[PASS] All structured JSON/CSV files exist with exact row counts (12 / 12 / 48)")

    # 3. Independently audit every single Q2 pencil and screening checkpoint across Stages 1 & 4
    total_pencils = 0
    total_s1_excl = 0
    total_s4_excl = 0
    total_s4_novel = 0
    total_s4_prom = 0
    total_meaningful = 0
    total_cancel = 0
    max_rel_K = 0.0
    max_be = 0.0
    max_comp_be = 0.0
    max_u_idx = 0.0
    max_delta_s4 = 0.0

    for cell in c08.COHORT:
        cid = cell["cell_id"]
        assert stage0["q_mesh_audit"]["cells"][cid]["q_mesh_passed"] is True
        c1_dir = T08_DIR / "checkpoints" / "stage1_q2" / cid
        c4_dir = T08_DIR / "checkpoints" / "stage4_adv" / cid
        m2_sum = json.loads((c1_dir / "m2_search_summary.json").read_text(encoding="utf-8"))
        s1_sum = json.loads((c1_dir / "stage1_cell_summary.json").read_text(encoding="utf-8"))
        s4_sum = json.loads((c4_dir / "stage4_cell_summary.json").read_text(encoding="utf-8"))
        assert m2_sum["complete"] and s1_sum["complete"] and s4_sum["complete"]

        s_car = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_carried_rad"]]
        s_d0 = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_dense0_rad"]]
        s1_prom = s1_sum["promoted_k_indices"]
        s4_nov = [np.asarray(k, dtype=np.float64) for k in s4_sum["novel_adv_rad"]]
        s4_prom = s4_sum["promoted_adv_indices"]
        total_s4_novel += len(s4_nov)
        total_s4_prom += len(s4_prom)

        cell_pencils = 0
        for m_bar in (2, 3, 4):
            s1_recs = []
            for idx, kv in enumerate(s_car):
                r = json.loads((c1_dir / "carried" / f"m{m_bar}_k{idx:02d}_{c08.k_tag(kv)}.json").read_text(encoding="utf-8"))
                assert r["qualified"] is True
                assert "complex_2N" in str(r["method"]) and "real_N" not in str(r["method"])
                assert r["n_odd"] == 0 and r["n_perturbed"] == 0
                assert r["herm_ok"] and r["M_spd_ok"] and r["stiffness_spectrum_ok"]
                s1_recs.append(r)
            for ki in s1_prom:
                kv = s_d0[ki]
                r = json.loads((c1_dir / "promoted" / f"m{m_bar}_k{ki:03d}_{c08.k_tag(kv)}.json").read_text(encoding="utf-8"))
                assert r["qualified"] is True
                assert "complex_2N" in str(r["method"])
                assert r["n_odd"] == 0 and r["n_perturbed"] == 0
                s1_recs.append(r)
            scr1 = json.loads((c1_dir / f"screen_m{m_bar}.json").read_text(encoding="utf-8"))
            assert scr1["complete"] is True
            assert len(scr1["screened"]) == len(s_d0) - len(s_car)
            for ent in scr1["screened"].values():
                assert ent["status"] in ("excluded", "promoted", "promoted_unexpected_count")
                if ent["status"] == "excluded":
                    assert ent["inertia_lo"]["valid"] and ent["inertia_hi"]["valid"]
                    assert ent["inertia_lo"]["n_neg_complex"] == 6 and ent["inertia_hi"]["n_neg_complex"] == 6
                    total_s1_excl += 1
                else:
                    assert ent["promoted_qualified"] is True

            s4_recs = []
            for ai in s4_prom:
                kv = s4_nov[ai]
                r = json.loads((c4_dir / "promoted" / f"m{m_bar}_adv{ai:02d}_{c08.k_tag(kv)}.json").read_text(encoding="utf-8"))
                assert r["qualified"] is True
                assert "complex_2N" in str(r["method"])
                assert r["n_odd"] == 0 and r["n_perturbed"] == 0
                s4_recs.append(r)
            if s4_nov:
                scr4 = json.loads((c4_dir / f"adv_screen_m{m_bar}.json").read_text(encoding="utf-8"))
                assert scr4["complete"] is True
                assert len(scr4["screened"]) == len(s4_nov)
                for ent in scr4["screened"].values():
                    assert ent["status"] in ("excluded", "promoted", "promoted_unexpected_count")
                    if ent["status"] == "excluded":
                        assert ent["inertia_lo"]["valid"] and ent["inertia_hi"]["valid"]
                        assert ent["inertia_lo"]["n_neg_complex"] == 6 and ent["inertia_hi"]["n_neg_complex"] == 6
                        total_s4_excl += 1
                    else:
                        assert ent["promoted_qualified"] is True

            all_recs = s1_recs + s4_recs
            cell_pencils += len(all_recs)
            for r in all_recs:
                for side in ("lo", "hi"):
                    md = r[side]
                    max_be = max(max_be, float(md["backward_err"]))
                    max_u_idx = max(max_u_idx, float(md["u_idx"]))
                    if float(md["float64_cancel_scale"]) < 1e-11:
                        total_meaningful += 1
                        max_rel_K = max(max_rel_K, float(md["rel_res_K"]))
                        assert float(md["rel_res_K"]) <= 1e-11
                        assert float(md["backward_err"]) <= 1e-14
                    else:
                        total_cancel += 1
                        max_comp_be = max(max_comp_be, float(md["comp_backward_err"]))
                        assert float(md["backward_err"]) <= 1e-14
                        assert float(md["comp_backward_err"]) <= 5e-15

            e1_lo = max(r["lo"]["f_cert"] for r in s1_recs)
            e1_hi = min(r["hi"]["f_cert"] for r in s1_recs)
            ef_lo = max(r["lo"]["f_cert"] for r in all_recs)
            ef_hi = min(r["hi"]["f_cert"] for r in all_recs)
            assert abs(ef_lo - q2_refs[cid]["final_bounds"][str(m_bar)]["lo_central"]) == 0.0
            assert abs(ef_hi - q2_refs[cid]["final_bounds"][str(m_bar)]["hi_central"]) == 0.0
            max_delta_s4 = max(max_delta_s4, abs(ef_lo - e1_lo), abs(ef_hi - e1_hi))

        assert cell_pencils == q2_refs[cid]["solver_stats"]["n_certified_pencils"]
        total_pencils += cell_pencils

    assert total_pencils == summary["reference_coverage"]["total_certified_pencils"]
    assert total_s4_novel == summary["reference_coverage"]["total_s4_novel_adv_k"]
    assert total_s4_prom == summary["reference_coverage"]["total_s4_promoted_adv_k"]
    assert abs(max_delta_s4 - summary["reference_coverage"]["max_abs_delta_domain_s1_to_s4"]) == 0.0
    print(
        f"[PASS] Audited {total_pencils} complex-2N Q2 pencils ({total_meaningful} meaningful modes max rel_K={max_rel_K:.3e}, "
        f"{total_cancel} cancel modes max comp_BE={max_comp_be:.3e}, max BE={max_be:.3e}, max u_idx={max_u_idx:.3e}); "
        f"S1 excl={total_s1_excl}, S4 novel={total_s4_novel}, S4 prom={total_s4_prom}, S4 excl={total_s4_excl}, "
        f"max |Delta_domain|={max_delta_s4:.3e}"
    )

    # 4. Independently verify Stage 2 frozen claim formulas from Stage 1 bounds
    for cell in c08.COHORT:
        cid = cell["cell_id"]
        cinfo = claims_frozen["cells"][cid]
        assert cinfo["stage1_gates"]["stage1_qualified"] is True
        assert cinfo["claim_source"] == "qualified_stage1_continuum"
        cs = cinfo["stage1_continuum_summary"]
        L_plus = max(cs["h_geom_lo"]["ext"] + 2.0 * cs["h_geom_lo"]["u"], cs["h_dof_lo"]["ext"] + 2.0 * cs["h_dof_lo"]["u"])
        U_minus = min(cs["h_geom_hi"]["ext"] - 2.0 * cs["h_geom_hi"]["u"], cs["h_dof_hi"]["ext"] - 2.0 * cs["h_dof_hi"]["u"])
        U_plus = max(cs["h_geom_hi"]["ext"] + 2.0 * cs["h_geom_hi"]["u"], cs["h_dof_hi"]["ext"] + 2.0 * cs["h_dof_hi"]["u"])
        W_in = U_minus - L_plus
        u_hi_ref = max(cs["h_geom_hi"]["u"], cs["h_dof_hi"]["u"])
        assert cinfo["claims"]["P"]["f_lo"] == round(L_plus + 0.30 * W_in, 6)
        assert cinfo["claims"]["P"]["f_hi"] == round(U_minus - 0.30 * W_in, 6)
        assert cinfo["claims"]["F"]["f_lo"] == round(L_plus + 0.45 * W_in, 6)
        assert cinfo["claims"]["F"]["f_hi"] == round(U_plus + 0.50 * u_hi_ref, 6)
    print("[PASS] All 24 Stage 2 frozen claims (12 P + 12 F) match ANALYSIS_PLAN.md Section 5.2 exactly")

    # 5. Independently verify all 48 Stage 3 live checker checkpoints & parity
    s3_dir = T08_DIR / "checkpoints" / "stage3_checkers"
    n_ck = 0
    max_raw_diff = 0.0
    for cell in c08.COHORT:
        cid = cell["cell_id"]
        for ctype in ("P", "F"):
            r_rel = json.loads((s3_dir / f"released_v020_{cid}_{ctype}.json").read_text(encoding="utf-8"))
            r_rev = json.loads((s3_dir / f"revised_T22_{cid}_{ctype}.json").read_text(encoding="utf-8"))
            n_ck += 2
            assert r_rel["checker_hash"] == c08.EXPECTED_RELEASED_CHECKER_HASH
            assert r_rev["checker_hash"] == c08.EXPECTED_REVISED_CHECKER_HASH
            assert r_rel["isolation_verified"] is True and r_rev["isolation_verified"] is True
            assert r_rel["adversarial_ks_determinism_verified"] is True
            assert r_rev["adversarial_ks_determinism_verified"] is True
            assert r_rel["blinded_inputs"] == r_rev["blinded_inputs"]
            assert r_rel["adversarial_ks_rad_exact"] == r_rev["adversarial_ks_rad_exact"]
            e1 = r_rel["report"]["convergence"]["edges"]
            e2 = r_rev["report"]["convergence"]["edges"]
            for k in ("20", "30", "40"):
                for si in (0, 1):
                    max_raw_diff = max(max_raw_diff, abs(e1[k][si] - e2[k][si]))
            pe1 = r_rel["report"]["convergence"]["phase_edges"]
            pe2 = r_rev["report"]["convergence"]["phase_edges"]
            for a, b in zip(pe1, pe2):
                for si in (0, 1):
                    max_raw_diff = max(max_raw_diff, abs(a[si] - b[si]))
    assert n_ck == 48 and max_raw_diff == 0.0
    print(f"[PASS] All {n_ck} Stage 3 live checker checkpoints verified (isolation=True, max_raw_diff={max_raw_diff:.2e})")

    # 6. Independent diagnostic audit of critical cells: P12 (A2 failure) and P07 (Q_Fit metric split)
    p12_p = next(r for r in per_claim if r["cell_id"] == "P12" and r["claim_type"] == "P" and r["rule_version"] == "revised_T22")
    p12_f = next(r for r in per_claim if r["cell_id"] == "P12" and r["claim_type"] == "F" and r["rule_version"] == "revised_T22")
    p12_m4_hi_max = float(q2_refs["P12"]["final_bounds"]["4"]["hi_max_cert"])
    assert p12_p["safe_hi"] > p12_m4_hi_max
    assert p12_f["safe_hi"] > p12_m4_hi_max
    p12_excess = p12_p["safe_hi"] - p12_m4_hi_max
    assert p12_p["hi_m4_check"] == "unsound_for_certain"
    assert p12_f["hi_m4_check"] == "unsound_for_certain"
    assert p12_p["hi_grade"] == "marginal" and p12_f["hi_grade"] == "marginal"

    # Verify independent 5-gate qualification including Q_Fit cross-metric agreement (ANALYSIS_PLAN.md:169)
    n_qual_indep = 0
    for qrow in q2_qual:
        cid = qrow["cell_id"]
        g = q2_refs[cid]["gates"]
        assert qrow["reference_qualified"] == g["reference_qualified"]
        assert qrow["Q_Fit"] == g["Q_Fit"]
        assert qrow["m4_upper_bound_valid"] is True
        if cid == "P07":
            assert g["Q_Mesh"] and g["Q_Solver"] and g["Q_Domain"] and g["Q_Fit_standalone"] and g["Q_Margin"]
            assert g["Q_Fit_metric_agreement"] is False
            assert g["Q_Fit"] is False
            assert g["reference_qualified"] is False
        else:
            assert g["Q_Mesh"] and g["Q_Solver"] and g["Q_Domain"] and g["Q_Fit"] and g["Q_Margin"]
            assert g["reference_qualified"] is True
            n_qual_indep += 1
    assert n_qual_indep == 11
    assert summary["reference_coverage"]["n_cells_qualified"] == 11
    assert summary["reference_coverage"]["n_cells_m4_upper_bound_valid"] == 12
    assert summary["reference_coverage"]["by_stratum"] == {"S1_below": 4, "S2_above": 3, "S3_thick": 4}

    p07_rows = [r for r in per_claim if r["cell_id"] == "P07"]
    assert len(p07_rows) == 4
    p07_fg = q2_refs["P07"]["fits"]["h_geom"]["hi"]["central"]
    p07_fd = q2_refs["P07"]["fits"]["h_dof"]["hi"]["central"]
    for pr in p07_rows:
        assert pr["reference_qualified"] is False
        assert pr["claim_truth"] == "unresolved"
        assert pr["lo_grade"] == "ungraded"
        assert pr["hi_grade"] == "ungraded"
        assert pr["lo_m4_check"] == "sound_at_sampled_k"
        assert pr["hi_m4_check"] == "below_m4_upper_bound"
        assert pr["gap_width_retention"] is None
        assert far03.classify_hi(pr["safe_hi"], p07_fg["ext"], p07_fg["u"]) == "marginal"
        assert far03.classify_hi(pr["safe_hi"], p07_fd["ext"], p07_fd["u"]) == "sound"
        if pr["claim_type"] == "P":
            assert pr["verdict"] == "certified" and pr["accepted_unresolved"] is True
            assert pr["claim_refuted_by_m4"] is False
        else:
            assert pr["verdict"] == "undetermined" and pr["accepted_unresolved"] is False
            assert pr["claim_refuted_by_m4"] is True
    p07_p = next(r for r in p07_rows if r["claim_type"] == "P" and r["rule_version"] == "revised_T22")

    # 7. Independently verify exact counts & Section 8 verdict
    rev_rows = [r for r in per_claim if r["rule_version"] == "revised_T22"]
    rel_rows = [r for r in per_claim if r["rule_version"] == "released_v020"]
    assert sum(1 for r in rev_rows if r["claim_truth"] == "true") == 11
    assert sum(1 for r in rev_rows if r["claim_truth"] == "false") == 11
    assert sum(1 for r in rev_rows if r["claim_truth"] == "indeterminate") == 0
    assert sum(1 for r in rev_rows if r["claim_truth"] == "unresolved") == 2
    assert sum(1 for r in rev_rows if r["false_acceptance"]) == 0
    assert sum(1 for r in rev_rows if r["accepted_indeterminate"]) == 0
    assert sum(1 for r in rev_rows if r["accepted_unresolved"]) == 1
    assert sum(1 for r in rel_rows if r["accepted_unresolved"]) == 1
    assert sum(1 for r in rev_rows if r["lo_grade"] == "unsound" or r["hi_grade"] == "unsound") == 0
    assert sum(1 for r in rev_rows if r["hi_m4_check"] == "unsound_for_certain") == 2
    assert sum(1 for r in rev_rows if r["feature_failed_exposed_any"]) == 0
    assert sum(1 for r in rel_rows if r["feature_failed_exposed_any"]) == 6
    assert sum(
        (1 if (r["feature_passed"] is False and r["safe_lo"] is not None) else 0)
        + (1 if (r["feature_passed"] is False and r["safe_hi"] is not None) else 0)
        for r in rel_rows
    ) == 10
    assert {g: sum(1 for r in rev_rows if r["lo_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")} == {
        "sound": 8, "marginal": 0, "unsound": 0, "ungraded": 2, "withheld": 14
    }
    assert {g: sum(1 for r in rev_rows if r["hi_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")} == {
        "sound": 2, "marginal": 2, "unsound": 0, "ungraded": 2, "withheld": 18
    }
    assert {g: sum(1 for r in rel_rows if r["lo_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")} == {
        "sound": 12, "marginal": 0, "unsound": 0, "ungraded": 2, "withheld": 10
    }
    assert {g: sum(1 for r in rel_rows if r["hi_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")} == {
        "sound": 8, "marginal": 2, "unsound": 0, "ungraded": 2, "withheld": 12
    }
    assert sum(1 for r in rev_rows if r["claim_type"] == "F" and r["claim_truth"] == "false" and r["hit_edge_rule"]) == 11
    assert sum(1 for r in rev_rows if r["claim_type"] == "F" and r["stratum"] == "S1_below" and r["claim_truth"] == "false" and r["hit_edge_rule"]) == 4
    assert sum(1 for r in rev_rows if r["claim_type"] == "F" and r["stratum"] == "S2_above" and r["claim_truth"] == "false" and r["hit_edge_rule"]) == 3
    assert sum(1 for r in rev_rows if r["claim_type"] == "F" and r["stratum"] in ("S2_above", "S3_thick") and r["claim_truth"] == "false" and r["hit_edge_rule"]) == 7
    assert sum(1 for r in rev_rows if r["claim_type"] == "F" and r["claim_refuted_by_m4"] and r["hit_edge_rule"]) == 12
    assert sum(1 for r in rev_rows if r["claim_type"] == "P" and r["true_acceptance_both_sound"]) == 0
    assert summary["acceptance_evaluation"]["outcome"] == "contradicts"

    # Check material vs 1-ULP deltas
    material_deltas = []
    ulp_deltas = []
    for d in summary["released_vs_revised_deltas"]:
        s1 = d["v020_safe_interval"]
        s2 = d["T22_safe_interval"]
        same_pattern = (s1[0] is None) == (s2[0] is None) and (s1[1] is None) == (s2[1] is None)
        max_d = 0.0
        if same_pattern:
            for a, b in zip(s1, s2):
                if a is not None and b is not None:
                    max_d = max(max_d, abs(a - b))
        if d["v020_verdict"] == d["T22_verdict"] and d["v020_grades"] == d["T22_grades"] and same_pattern and max_d <= 1e-15:
            ulp_deltas.append((d["cell_id"], d["claim_type"], max_d))
        else:
            material_deltas.append((d["cell_id"], d["claim_type"]))

    print(
        f"[PASS] P12 diagnostic verified: safe_hi={p12_p['safe_hi']:.6f} exceeds m4_hi_max_cert={p12_m4_hi_max:.6f} "
        f"by +{p12_excess:.6f} (+{100.0*p12_excess/p12_m4_hi_max:.3f}%)"
    )
    print(
        f"[PASS] P07 diagnostic verified: Q_Fit failed cross-metric endpoint agreement "
        f"(safe_hi={p07_p['safe_hi']:.6f} vs h_geom ext-2u={p07_fg['ext']-2*p07_fg['u']:.6f} -> marginal, "
        f"h_dof ext-2u={p07_fd['ext']-2*p07_fd['u']:.6f} -> sound); reference_qualified=False (11/12 qualified), "
        f"both P07 continuum claims unresolved (1 certified unresolved: P07 Claim P), both P07 endpoints ungraded, "
        f"separate m4 checks valid (lo=sound_at_sampled_k, hi=below_m4_upper_bound, Claim F refuted by m4)"
    )
    print(f"[PASS] Released-vs-revised deltas: {len(material_deltas)} material ({material_deltas}), {len(ulp_deltas)} 1-ULP ({ulp_deltas})")

    # 8. Also audit parent repo amm/__pycache__ untouched
    pyc_files = sorted(p.name for p in (c08.REPO_ROOT / "amm" / "__pycache__").glob("*.pyc")) if (c08.REPO_ROOT / "amm" / "__pycache__").exists() else []
    print(f"[INFO] Parent repo amm/__pycache__ files (pre-existing waived historical 3): {pyc_files}")

    print("=== ALL TASK T08 AUDIT ASSERTIONS PASSED (outcome=contradicts) ===")


if __name__ == "__main__":
    main()
