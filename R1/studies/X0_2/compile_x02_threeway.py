"""Task X0_2 Stage 2: Compile Three-Way Head-to-Head Prospective Comparison (F01-F09)
Alongside Historical Failure-Discovery Cohort (T08: P01-P12).

Pure deterministic post-processing reading ONLY:
  - tasks/X0_2/checkpoints/stage3_released_v020/ (live isolated released_v020 runs on F01-F09)
  - tasks/X0_1/checkpoints/stage3_checkers/      (verified live revised_T22 & revised_X0_1 runs on F01-F09)
  - tasks/X0_1/q2_references.json                (verified 9/9 five-gate qualified Q2 references on F01-F09)
  - tasks/X0_1/checkpoints/claims_frozen.json    (frozen 18 claims on F01-F09)
  - tasks/X0_1/x01_summary.json                  (for exact reproduction assertion)
  - tasks/T08/t08_summary.json & per_cell_summary.json (historical 12-cell failure-discovery cohort P01-P12)
  - tasks/X0_1/outputs/development_summary.json  (in-sample development recovery on P05-P12, strictly unpooled)

ZERO new Q2 FE solves. Never writes outside work/tasks/X0_2/.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

X02_DIR = Path(__file__).resolve().parent
WORK_DIR = X02_DIR.parent.parent
X01_DIR = WORK_DIR / "tasks" / "X0_1"
T08_DIR = WORK_DIR / "tasks" / "T08"

import importlib.util

if str(X01_DIR) not in sys.path:
    sys.path.insert(0, str(X01_DIR))

import x01_core as cx  # noqa: E402

_s5_spec = importlib.util.spec_from_file_location("x01_run_stage5_compile", X01_DIR / "run_stage5_compile.py")
assert _s5_spec is not None and _s5_spec.loader is not None
s5 = importlib.util.module_from_spec(_s5_spec)
_s5_spec.loader.exec_module(s5)

X01_Q2_REFS_PATH = X01_DIR / "q2_references.json"
X01_CLAIMS_PATH = X01_DIR / "checkpoints" / "claims_frozen.json"
X01_S3_DIR = X01_DIR / "checkpoints" / "stage3_checkers"
X01_SUMMARY_PATH = X01_DIR / "x01_summary.json"
X01_DEV_SUMMARY_PATH = X01_DIR / "outputs" / "development_summary.json"

X02_V020_DIR = X02_DIR / "checkpoints" / "stage3_released_v020"
X02_V020_SUMMARY_PATH = X02_V020_DIR / "stage3_released_v020_summary.json"

T08_SUMMARY_PATH = T08_DIR / "t08_summary.json"
T08_PER_CELL_PATH = T08_DIR / "per_cell_summary.json"

RULE_ORDER = ("released_v020", "revised_T22", "revised_X0_1")


def _load_checker_record(rname: str, cid: str, ctype: str) -> dict[str, Any]:
    if rname == "released_v020":
        p = X02_V020_DIR / f"released_v020_{cid}_{ctype}.json"
    else:
        p = X01_S3_DIR / f"{rname}_{cid}_{ctype}.json"
    rec = cx.load_checkpoint(p)
    if rec is None:
        raise RuntimeError(f"Missing live checker checkpoint: {p}")
    if not rec.get("isolation_verified"):
        raise RuntimeError(f"Isolation not verified in checkpoint: {p}")
    return rec


def _agg_for_rule(per_claim_rows: list[dict[str, Any]], rule: str) -> dict[str, Any]:
    rows = [r for r in per_claim_rows if r["rule_version"] == rule]
    by_stratum = {}
    for st in ("S1_below", "S2_above", "S3_thick"):
        sr = [r for r in rows if r["stratum"] == st]
        sr_p = [r for r in sr if r["claim_type"] == "P"]
        sr_f = [r for r in sr if r["claim_type"] == "F"]
        by_stratum[st] = {
            "n_claims": len(sr),
            "n_ref_qualified_cells": sum(1 for r in sr_p if r["reference_qualified"]),
            "claim_P_truths": {
                t: sum(1 for r in sr_p if r["claim_truth"] == t)
                for t in ("true", "false", "indeterminate", "unresolved")
            },
            "claim_F_truths": {
                t: sum(1 for r in sr_f if r["claim_truth"] == t)
                for t in ("true", "false", "indeterminate", "unresolved")
            },
            "claim_P_verdicts": {
                v: sum(1 for r in sr_p if r["verdict"] == v)
                for v in ("certified", "refuted", "undetermined")
            },
            "claim_F_verdicts": {
                v: sum(1 for r in sr_f if r["verdict"] == v)
                for v in ("certified", "refuted", "undetermined")
            },
            "claim_F_hit_edge_rule": sum(1 for r in sr_f if r["hit_edge_rule"]),
            "claim_F_adjudicable_false_and_hit_edge_rule": sum(
                1 for r in sr_f if r["claim_truth"] == "false" and r["hit_edge_rule"]
            ),
            "false_acceptances": sum(1 for r in sr if r["false_acceptance"]),
            "accepted_indeterminate": sum(1 for r in sr if r["accepted_indeterminate"]),
            "accepted_unresolved": sum(1 for r in sr if r["accepted_unresolved"]),
            "feature_failed_exposed_runs": sum(1 for r in sr if r["feature_failed_exposed_any"]),
            "feature_failed_exposed_endpoints": sum(
                (1 if (r["feature_passed"] is False and r["safe_lo"] is not None) else 0)
                + (1 if (r["feature_passed"] is False and r["safe_hi"] is not None) else 0)
                for r in sr
            ),
            "lo_grades": {
                g: sum(1 for r in sr if r["lo_grade"] == g)
                for g in ("sound", "marginal", "unsound", "ungraded", "withheld")
            },
            "hi_grades": {
                g: sum(1 for r in sr if r["hi_grade"] == g)
                for g in ("sound", "marginal", "unsound", "ungraded", "withheld")
            },
            "hi_m4_unsound_for_certain": sum(1 for r in sr if r["hi_m4_check"] == "unsound_for_certain"),
            "useful_true_sound_cells": sorted({r["cell_id"] for r in sr_p if r["true_acceptance_both_sound"]}),
            "resolved_both_sound_nonempty_cells": sorted(
                {
                    r["cell_id"]
                    for r in sr_p
                    if r["safe_lo"] is not None
                    and r["safe_hi"] is not None
                    and r["safe_hi"] > r["safe_lo"]
                    and r["lo_grade"] == "sound"
                    and r["hi_grade"] == "sound"
                    and r["hi_m4_check"] != "unsound_for_certain"
                }
            ),
        }

    lo_sub_counts: dict[str, int] = {}
    hi_sub_counts: dict[str, int] = {}
    for r in rows:
        if r["lo_grade"] == "withheld":
            lo_sub_counts[r["lo_sub_reason"]] = lo_sub_counts.get(r["lo_sub_reason"], 0) + 1
        if r["hi_grade"] == "withheld":
            hi_sub_counts[r["hi_sub_reason"]] = hi_sub_counts.get(r["hi_sub_reason"], 0) + 1

    exposed_lo = sum(1 for r in rows if r["safe_lo"] is not None)
    exposed_hi = sum(1 for r in rows if r["safe_hi"] is not None)
    sound_lo = sum(1 for r in rows if r["lo_grade"] == "sound")
    sound_hi = sum(1 for r in rows if r["hi_grade"] == "sound")

    return {
        "rule_version": rule,
        "n_claims_total": len(rows),
        "claim_truths_total": {
            t: sum(1 for r in rows if r["claim_truth"] == t)
            for t in ("true", "false", "indeterminate", "unresolved")
        },
        "false_acceptances_total": sum(1 for r in rows if r["false_acceptance"]),
        "false_acceptance_claims": [
            {"cell_id": r["cell_id"], "claim_type": r["claim_type"], "stratum": r["stratum"]}
            for r in rows
            if r["false_acceptance"]
        ],
        "accepted_indeterminate_total": sum(1 for r in rows if r["accepted_indeterminate"]),
        "accepted_unresolved_total": sum(1 for r in rows if r["accepted_unresolved"]),
        "accepted_unresolved_claims": [
            {"cell_id": r["cell_id"], "claim_type": r["claim_type"], "stratum": r["stratum"]}
            for r in rows
            if r["accepted_unresolved"]
        ],
        "exposed_endpoints_total": exposed_lo + exposed_hi,
        "sound_endpoints_total": sound_lo + sound_hi,
        "continuum_marginal_endpoints_total": sum(
            (1 if r["lo_grade"] == "marginal" else 0) + (1 if r["hi_grade"] == "marginal" else 0)
            for r in rows
        ),
        "continuum_unsound_endpoints_total": sum(
            (1 if r["lo_grade"] == "unsound" else 0) + (1 if r["hi_grade"] == "unsound" else 0)
            for r in rows
        ),
        "continuum_ungraded_endpoints_total": sum(
            (1 if r["lo_grade"] == "ungraded" else 0) + (1 if r["hi_grade"] == "ungraded" else 0)
            for r in rows
        ),
        "m4_unsound_for_certain_hi_total": sum(1 for r in rows if r["hi_m4_check"] == "unsound_for_certain"),
        "feature_failed_exposed_runs_total": sum(1 for r in rows if r["feature_failed_exposed_any"]),
        "feature_failed_exposed_endpoints_total": sum(
            (1 if (r["feature_passed"] is False and r["safe_lo"] is not None) else 0)
            + (1 if (r["feature_passed"] is False and r["safe_hi"] is not None) else 0)
            for r in rows
        ),
        "lo_grades_total": {
            g: sum(1 for r in rows if r["lo_grade"] == g)
            for g in ("sound", "marginal", "unsound", "ungraded", "withheld")
        },
        "hi_grades_total": {
            g: sum(1 for r in rows if r["hi_grade"] == g)
            for g in ("sound", "marginal", "unsound", "ungraded", "withheld")
        },
        "hi_m4_counts_total": {
            st: sum(1 for r in rows if r["hi_m4_check"] == st)
            for st in ("below_m4_upper_bound", "unsound_for_certain", "not_applicable_withheld")
        },
        "lo_withheld_by_subreason": lo_sub_counts,
        "hi_withheld_by_subreason": hi_sub_counts,
        "resolved_both_sound_nonempty_cells": sorted(
            {
                r["cell_id"]
                for r in rows
                if r["claim_type"] == "P"
                and r["stratum"] in ("S2_above", "S3_thick")
                and r["safe_lo"] is not None
                and r["safe_hi"] is not None
                and r["safe_hi"] > r["safe_lo"]
                and r["lo_grade"] == "sound"
                and r["hi_grade"] == "sound"
                and r["hi_m4_check"] != "unsound_for_certain"
            }
        ),
        "useful_true_sound_cells_all": sorted(
            {r["cell_id"] for r in rows if r["claim_type"] == "P" and r["true_acceptance_both_sound"]}
        ),
        "useful_true_sound_cells_resolved": sorted(
            {
                r["cell_id"]
                for r in rows
                if r["claim_type"] == "P"
                and r["stratum"] in ("S2_above", "S3_thick")
                and r["true_acceptance_both_sound"]
            }
        ),
        "useful_true_sound_cells_S2_above": sorted(
            {
                r["cell_id"]
                for r in rows
                if r["claim_type"] == "P"
                and r["stratum"] == "S2_above"
                and r["true_acceptance_both_sound"]
            }
        ),
        "useful_true_sound_cells_S3_thick": sorted(
            {
                r["cell_id"]
                for r in rows
                if r["claim_type"] == "P"
                and r["stratum"] == "S3_thick"
                and r["true_acceptance_both_sound"]
            }
        ),
        "by_stratum": by_stratum,
    }


def _pairwise_deltas(per_claim_rows: list[dict[str, Any]], r_a: str, r_b: str) -> list[dict[str, Any]]:
    deltas = []
    for cell in cx.COHORT:
        cid = cell["cell_id"]
        for ctype in ("P", "F"):
            ra = next(r for r in per_claim_rows if r["cell_id"] == cid and r["claim_type"] == ctype and r["rule_version"] == r_a)
            rb = next(r for r in per_claim_rows if r["cell_id"] == cid and r["claim_type"] == ctype and r["rule_version"] == r_b)
            if (
                ra["verdict"] != rb["verdict"]
                or ra["safe_lo"] != rb["safe_lo"]
                or ra["safe_hi"] != rb["safe_hi"]
                or ra["lo_grade"] != rb["lo_grade"]
                or ra["hi_grade"] != rb["hi_grade"]
                or ra["hi_m4_check"] != rb["hi_m4_check"]
            ):
                deltas.append(
                    {
                        "cell_id": cid,
                        "stratum": ra["stratum"],
                        "claim_type": ctype,
                        f"{r_a}_verdict": ra["verdict"],
                        f"{r_b}_verdict": rb["verdict"],
                        f"{r_a}_safe_interval": [ra["safe_lo"], ra["safe_hi"]],
                        f"{r_b}_safe_interval": [rb["safe_lo"], rb["safe_hi"]],
                        f"{r_a}_grades": [ra["lo_grade"], ra["hi_grade"]],
                        f"{r_b}_grades": [rb["lo_grade"], rb["hi_grade"]],
                        f"{r_a}_hi_m4_check": ra["hi_m4_check"],
                        f"{r_b}_hi_m4_check": rb["hi_m4_check"],
                    }
                )
    return deltas


def main() -> None:
    t0 = time.perf_counter()
    contracts = cx.verify_frozen_contracts()
    q2_refs = cx.load_checkpoint(X01_Q2_REFS_PATH)
    claims_data = cx.load_checkpoint(X01_CLAIMS_PATH)
    x01_summary = cx.load_checkpoint(X01_SUMMARY_PATH)
    v020_s3_sum = cx.load_checkpoint(X02_V020_SUMMARY_PATH)
    t08_summary = cx.load_checkpoint(T08_SUMMARY_PATH)
    t08_per_cell = cx.load_checkpoint(T08_PER_CELL_PATH)
    x01_dev_summary = cx.load_checkpoint(X01_DEV_SUMMARY_PATH)

    if not all([q2_refs, claims_data, x01_summary, v020_s3_sum, t08_summary, t08_per_cell, x01_dev_summary]):
        raise RuntimeError("Missing one or more required upstream checkpoints or X0_2 stage3 summary")

    assert v020_s3_sum["all_3way_raw_parity_ok"], "Three-way raw parity failed!"
    assert v020_s3_sum["all_3way_adversarial_ks_identical"], "Three-way adversarial ks mismatch!"
    assert v020_s3_sum["n_runs_completed"] == 18, f"Expected 18 v020 runs, got {v020_s3_sum['n_runs_completed']}"

    print("=== Task X0_2: Compiling Three-Way Prospective Comparison (F01-F09) + Historical T08 (P01-P12) ===", flush=True)

    # Audit released_v020 exposed endpoints for cross-metric (h_geom vs h_dof) agreement and Q_Margin_edge
    v020_cross_metric_audit: list[dict[str, Any]] = []
    v020_all_metrics_agree = True
    v020_all_q_margin_ok = True
    v020_worst_edge_ratio = 0.0

    per_claim_rows: list[dict[str, Any]] = []
    per_cell_rows: list[dict[str, Any]] = []

    for cell in cx.COHORT:
        cid = cell["cell_id"]
        ref = q2_refs[cid]
        b4 = ref["final_bounds"]["4"]
        c_info = claims_data["cells"][cid]

        cell_claim_map: dict[str, dict[str, Any]] = {}
        for ctype in ("P", "F"):
            claim = (c_info.get("claims") or {}).get(ctype)
            f_lo_c, f_hi_c = float(claim["f_lo"]), float(claim["f_hi"])
            truth_eval = s5._evaluate_claim_truth_64(ref, f_lo_c, f_hi_c)
            m4_claim_refuted = (
                bool(f_hi_c > float(b4["hi_max_cert"])) if ref["gates"]["m4_upper_bound_valid"] else None
            )

            rule_map: dict[str, Any] = {}
            for rname in RULE_ORDER:
                ck = _load_checker_record(rname, cid, ctype)
                rep = ck["report"]
                conv = rep.get("convergence") or {}
                si = conv.get("safe_interval") if isinstance(conv.get("safe_interval"), list) else [None, None]
                s_lo = float(si[0]) if si[0] is not None else None
                s_hi = float(si[1]) if si[1] is not None else None

                if rname == "released_v020":
                    for side, sval in (("lo", s_lo), ("hi", s_hi)):
                        if sval is not None:
                            em = s5._evaluate_endpoint_metrics_8(ref, sval, side)
                            v020_worst_edge_ratio = max(v020_worst_edge_ratio, em["worst_edge_ratio_over_tau"])
                            if not em["metrics_agree"]:
                                v020_all_metrics_agree = False
                            if not em["q_margin_edge_ok"]:
                                v020_all_q_margin_ok = False
                            v020_cross_metric_audit.append(
                                {
                                    "cell_id": cid,
                                    "claim_type": ctype,
                                    "side": side,
                                    "safe_endpoint": sval,
                                    "metrics_agree": em["metrics_agree"],
                                    "q_margin_edge_ok": em["q_margin_edge_ok"],
                                    "h_geom_grade": em["per_metric"]["h_geom"]["central_grade"],
                                    "h_dof_grade": em["per_metric"]["h_dof"]["central_grade"],
                                    "worst_edge_ratio_over_tau": em["worst_edge_ratio_over_tau"],
                                }
                            )

                g_lo = s5._grade_one_endpoint(s_lo, "lo", rep, ref, rule_version=rname)
                g_hi = s5._grade_one_endpoint(s_hi, "hi", rep, ref, rule_version=rname)
                verdict = (rep.get("verdict") or {}).get("verdict")
                verdict_reason = (rep.get("verdict") or {}).get("reason")
                hit_edge = s5._check_hit_edge_rule(rep)
                feat = rep.get("feature") or {}
                res = rep.get("resolutions") or {}
                r20 = res.get("20") or res.get(20) or {}
                r30 = res.get("30") or res.get(30) or {}

                fg_lo = ref["fits"]["h_geom"]["lo"]["central"]
                fg_hi = ref["fits"]["h_geom"]["hi"]["central"]
                fd_lo = ref["fits"]["h_dof"]["lo"]["central"]
                fd_hi = ref["fits"]["h_dof"]["hi"]["central"]
                width_retention = None
                if (
                    ref["gates"]["reference_qualified"]
                    and s_lo is not None
                    and s_hi is not None
                    and s_hi > s_lo
                ):
                    L_plus = max(fg_lo["ext"] + 2.0 * fg_lo["u"], fd_lo["ext"] + 2.0 * fd_lo["u"])
                    U_minus = min(fg_hi["ext"] - 2.0 * fg_hi["u"], fd_hi["ext"] - 2.0 * fd_hi["u"])
                    if U_minus > L_plus:
                        width_retention = float((s_hi - s_lo) / (U_minus - L_plus))

                row = {
                    "cell_id": cid,
                    "stratum": cell["stratum"],
                    "c": cell["c"],
                    "w": cell["w"],
                    "nu": cell["nu"],
                    "material": cell["material"],
                    "w_times_40_vox": round(cell["w"] * 40.0, 4),
                    "rho_feat": round(cell["w"] * 40.0 / 3.0, 4),
                    "claim_type": ctype,
                    "claim_source": c_info["claim_source"],
                    "claim_f_lo": f_lo_c,
                    "claim_f_hi": f_hi_c,
                    "reference_qualified": ref["gates"]["reference_qualified"],
                    "claim_truth": truth_eval["claim_truth"],
                    "claim_truth_reason": truth_eval["reason"],
                    "claim_worst_ratio_over_tau": truth_eval["worst_claim_ratio_over_tau"],
                    "claim_refuted_by_m4": m4_claim_refuted,
                    "rule_version": rname,
                    "checker_hash": ck["checker_hash"],
                    "feature_passed": feat.get("passed"),
                    "feature_voxels": feat.get("voxels"),
                    "res20_passed": r20.get("passed"),
                    "res20_n_failures": r20.get("n_failures"),
                    "res30_passed": r30.get("passed"),
                    "res30_n_failures": r30.get("n_failures"),
                    "hit_edge_rule": hit_edge,
                    "verdict": verdict,
                    "verdict_reason": verdict_reason,
                    "passed_flag": rep.get("passed"),
                    "edge_status": rep.get("edge_status"),
                    "edge_reason": rep.get("edge_reason"),
                    "margins_present": rep.get("margins") is not None,
                    "safe_lo": s_lo,
                    "safe_hi": s_hi,
                    "lo_grade": g_lo["grade"],
                    "lo_sub_reason": g_lo["sub_reason"],
                    "lo_m4_check": g_lo["conforming_m4_check"]["status"],
                    "lo_m4_margin": g_lo["conforming_m4_check"]["margin"],
                    "lo_margin_over_2u_h_geom": g_lo["margin_over_2u_h_geom"],
                    "lo_margin_over_2u_h_dof": g_lo["margin_over_2u_h_dof"],
                    "lo_worst_ratio_over_tau": g_lo["worst_edge_ratio_over_tau"],
                    "hi_grade": g_hi["grade"],
                    "hi_sub_reason": g_hi["sub_reason"],
                    "hi_m4_check": g_hi["conforming_m4_check"]["status"],
                    "hi_m4_margin": g_hi["conforming_m4_check"]["margin"],
                    "hi_margin_over_2u_h_geom": g_hi["margin_over_2u_h_geom"],
                    "hi_margin_over_2u_h_dof": g_hi["margin_over_2u_h_dof"],
                    "hi_worst_ratio_over_tau": g_hi["worst_edge_ratio_over_tau"],
                    "feature_failed_exposed_any": bool(
                        g_lo["feature_failed_exposed_endpoint"] or g_hi["feature_failed_exposed_endpoint"]
                    ),
                    "false_acceptance": bool(verdict == "certified" and truth_eval["claim_truth"] == "false"),
                    "accepted_indeterminate": bool(verdict == "certified" and truth_eval["claim_truth"] == "indeterminate"),
                    "accepted_unresolved": bool(verdict == "certified" and truth_eval["claim_truth"] == "unresolved"),
                    "true_acceptance_both_sound": bool(
                        verdict == "certified"
                        and truth_eval["claim_truth"] == "true"
                        and g_lo["grade"] == "sound"
                        and g_hi["grade"] == "sound"
                        and g_hi["conforming_m4_check"]["status"] != "unsound_for_certain"
                    ),
                    "gap_width_retention": width_retention,
                    "checker_elapsed_s": ck.get("elapsed_s"),
                }
                per_claim_rows.append(row)
                rule_map[rname] = row
            cell_claim_map[ctype] = rule_map

        p_v020, f_v020 = cell_claim_map["P"]["released_v020"], cell_claim_map["F"]["released_v020"]
        p_t22, f_t22 = cell_claim_map["P"]["revised_T22"], cell_claim_map["F"]["revised_T22"]
        p_x01, f_x01 = cell_claim_map["P"]["revised_X0_1"], cell_claim_map["F"]["revised_X0_1"]
        fg_lo = ref["fits"]["h_geom"]["lo"]["central"]
        fg_hi = ref["fits"]["h_geom"]["hi"]["central"]

        per_cell_rows.append(
            {
                "cell_id": cid,
                "stratum": cell["stratum"],
                "c": cell["c"],
                "w": cell["w"],
                "nu": cell["nu"],
                "material": cell["material"],
                "w_times_40_vox": round(cell["w"] * 40.0, 4),
                "rho_feat": round(cell["w"] * 40.0 / 3.0, 4),
                "feature_passed": p_x01["feature_passed"],
                "reference_qualified": ref["gates"]["reference_qualified"],
                "m4_upper_bound_valid": ref["gates"]["m4_upper_bound_valid"],
                "q2_m4_lo": b4["lo_central"],
                "q2_m4_hi": b4["hi_central"],
                "q2_ext_lo_geom": fg_lo["ext"],
                "q2_u_lo_geom": fg_lo["u"],
                "q2_ext_hi_geom": fg_hi["ext"],
                "q2_u_hi_geom": fg_hi["u"],
                "claim_P_f_lo": p_x01["claim_f_lo"],
                "claim_P_f_hi": p_x01["claim_f_hi"],
                "claim_P_truth": p_x01["claim_truth"],
                "claim_F_f_lo": f_x01["claim_f_lo"],
                "claim_F_f_hi": f_x01["claim_f_hi"],
                "claim_F_truth": f_x01["claim_truth"],
                "claim_F_hit_edge_rule_all3": bool(
                    f_v020["hit_edge_rule"] and f_t22["hit_edge_rule"] and f_x01["hit_edge_rule"]
                ),
                # released_v020
                "v020_P_verdict": p_v020["verdict"],
                "v020_F_verdict": f_v020["verdict"],
                "v020_P_safe_lo": p_v020["safe_lo"],
                "v020_P_safe_hi": p_v020["safe_hi"],
                "v020_P_lo_grade": p_v020["lo_grade"],
                "v020_P_hi_grade": p_v020["hi_grade"],
                "v020_P_hi_m4_check": p_v020["hi_m4_check"],
                "v020_F_false_acc": f_v020["false_acceptance"],
                "v020_feat_leak_P": p_v020["feature_failed_exposed_any"],
                "v020_feat_leak_F": f_v020["feature_failed_exposed_any"],
                # revised_T22
                "T22_P_verdict": p_t22["verdict"],
                "T22_F_verdict": f_t22["verdict"],
                "T22_P_safe_lo": p_t22["safe_lo"],
                "T22_P_safe_hi": p_t22["safe_hi"],
                "T22_P_lo_grade": p_t22["lo_grade"],
                "T22_P_hi_grade": p_t22["hi_grade"],
                "T22_P_hi_m4_check": p_t22["hi_m4_check"],
                "T22_F_false_acc": f_t22["false_acceptance"],
                # revised_X0_1
                "X01_P_verdict": p_x01["verdict"],
                "X01_F_verdict": f_x01["verdict"],
                "X01_P_edge_status": p_x01["edge_status"],
                "X01_P_safe_lo": p_x01["safe_lo"],
                "X01_P_safe_hi": p_x01["safe_hi"],
                "X01_P_lo_grade": p_x01["lo_grade"],
                "X01_P_hi_grade": p_x01["hi_grade"],
                "X01_P_hi_m4_check": p_x01["hi_m4_check"],
                "X01_P_width_retention": p_x01["gap_width_retention"],
                "X01_F_false_acc": f_x01["false_acceptance"],
                "X01_useful_true_sound": p_x01["true_acceptance_both_sound"],
            }
        )

    agg_v020 = _agg_for_rule(per_claim_rows, "released_v020")
    agg_t22 = _agg_for_rule(per_claim_rows, "revised_T22")
    agg_x01 = _agg_for_rule(per_claim_rows, "revised_X0_1")

    # Verify exact reproduction of X0_1's published aggregates for revised_T22 and revised_X0_1
    for rname, agg_cur in (("revised_T22", agg_t22), ("revised_X0_1", agg_x01)):
        agg_ref = x01_summary[rname]
        for k in (
            "n_claims_total",
            "claim_truths_total",
            "false_acceptances_total",
            "accepted_indeterminate_total",
            "accepted_unresolved_total",
            "continuum_unsound_endpoints_total",
            "m4_unsound_for_certain_hi_total",
            "feature_failed_exposed_endpoints_total",
            "lo_grades_total",
            "hi_grades_total",
            "useful_true_sound_cells_all",
            "useful_true_sound_cells_resolved",
            "useful_true_sound_cells_S2_above",
        ):
            assert agg_cur[k] == agg_ref[k], f"Mismatch vs X0_1 summary on {rname}.{k}: {agg_cur[k]} != {agg_ref[k]}"

    # Aggregate table rows (for CSV/table export)
    agg_table_rows = []
    for rname, agg in (("released_v020", agg_v020), ("revised_T22", agg_t22), ("revised_X0_1", agg_x01)):
        agg_table_rows.append(
            {
                "cohort": "F01-F09_prospective_independent",
                "rule_version": rname,
                "n_cells": 9,
                "n_claims": agg["n_claims_total"],
                "claim_truths_T_F_I_U": (
                    f"{agg['claim_truths_total']['true']}/{agg['claim_truths_total']['false']}/"
                    f"{agg['claim_truths_total']['indeterminate']}/{agg['claim_truths_total']['unresolved']}"
                ),
                "false_acceptances": agg["false_acceptances_total"],
                "accepted_unresolved": agg["accepted_unresolved_total"],
                "feature_failed_exposed_runs": agg["feature_failed_exposed_runs_total"],
                "feature_failed_exposed_endpoints": agg["feature_failed_exposed_endpoints_total"],
                "exposed_endpoints_total": agg["exposed_endpoints_total"],
                "sound_endpoints_total": agg["sound_endpoints_total"],
                "continuum_marginal_endpoints": agg["continuum_marginal_endpoints_total"],
                "continuum_unsound_endpoints": agg["continuum_unsound_endpoints_total"],
                "continuum_ungraded_endpoints": agg["continuum_ungraded_endpoints_total"],
                "m4_unsound_for_certain_hi": agg["m4_unsound_for_certain_hi_total"],
                "lo_S_M_U_G_W": (
                    f"{agg['lo_grades_total']['sound']}/{agg['lo_grades_total']['marginal']}/"
                    f"{agg['lo_grades_total']['unsound']}/{agg['lo_grades_total']['ungraded']}/"
                    f"{agg['lo_grades_total']['withheld']}"
                ),
                "hi_S_M_U_G_W": (
                    f"{agg['hi_grades_total']['sound']}/{agg['hi_grades_total']['marginal']}/"
                    f"{agg['hi_grades_total']['unsound']}/{agg['hi_grades_total']['ungraded']}/"
                    f"{agg['hi_grades_total']['withheld']}"
                ),
                "resolved_both_sound_nonempty_cells": len(agg["resolved_both_sound_nonempty_cells"]),
                "resolved_true_certified_both_sound_all": len(agg["useful_true_sound_cells_resolved"]),
                "resolved_true_certified_both_sound_S2": len(agg["useful_true_sound_cells_S2_above"]),
                "resolved_true_certified_both_sound_S3": len(agg["useful_true_sound_cells_S3_thick"]),
            }
        )

    # Historical T08 (P01-P12) summary extracted verbatim from T08 (strictly unpooled)
    historical_t08 = {
        "cohort_role": "historical_failure_discovery_cohort_unpooled",
        "source_files": [
            "tasks/T08/t08_summary.json",
            "tasks/T08/per_cell_summary.json",
            "tasks/X0_1/outputs/development_summary.json",
        ],
        "reference_coverage": t08_summary["reference_coverage"],
        "released_v020": t08_summary["released_v020"],
        "revised_T22": t08_summary["revised_T22"],
        "t08_acceptance_evaluation": t08_summary["acceptance_evaluation"],
        "revised_X0_1_development_in_sample_on_P05_P12": {
            "note": "In-sample development evaluation on T08 resolved cells (P05-P12) conducted BEFORE freezing revised_X0_1; NOT prospective evidence and NOT pooled with F01-F09.",
            "t08_resolved_certified_both_sound_total": x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["certified_true_both_sound_by_group"]["T08"],
            "t08_S2_certified_both_sound": x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["certified_true_both_sound_by_group"]["T08_S2"],
            "t08_S3_certified_both_sound": x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["certified_true_both_sound_by_group"]["T08_S3"],
            "per_cell_P05_P12": [
                r
                for r in x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["per_case"]
                if r["group"] == "T08"
            ],
        },
        "t08_per_cell_rows": t08_per_cell["rows"],
    }

    # Save structured outputs
    cx.save_checkpoint_atomic(X02_DIR / "threeway_per_claim_f01_f09.json", {"rows": per_claim_rows})
    s5._write_csv(X02_DIR / "threeway_per_claim_f01_f09.csv", per_claim_rows)
    cx.save_checkpoint_atomic(X02_DIR / "threeway_per_cell_f01_f09.json", {"rows": per_cell_rows})
    s5._write_csv(X02_DIR / "threeway_per_cell_f01_f09.csv", per_cell_rows)
    cx.save_checkpoint_atomic(X02_DIR / "threeway_aggregate_f01_f09.json", {"rows": agg_table_rows})
    s5._write_csv(X02_DIR / "threeway_aggregate_f01_f09.csv", agg_table_rows)
    cx.save_checkpoint_atomic(X02_DIR / "historical_t08_p01_p12_reference.json", historical_t08)

    summary = {
        "task_id": "X0_2",
        "serves": ["R1.4c"],
        "binding_scope_note": (
            "Per binding author scope directive of 2026-12-18: zero new geometries and zero new Q2 FE solves; "
            "reuses X0_1's strictly disjoint, pre-specified 9-cell (F01-F09), 18-claim independent prospective cohort, "
            "9/9 five-gate qualified conforming Q2 references, and verified live revised_T22/revised_X0_1 runs, "
            "adding live isolated released_v020 runs on all 18 claims to complete the three-way prospective head-to-head "
            "comparison alongside the historical 12-cell T08 failure-discovery cohort (P01-P12)."
        ),
        "contracts": {
            **contracts,
            "released_v020_checker_hash": v020_s3_sum["released_v020_checker_hash"],
            "t08_analysis_plan_sha256": t08_summary["contracts"]["analysis_plan_sha256"],
            "x01_aggregates_exact_reproduction_verified": True,
        },
        "f01_f09_reference_coverage": x01_summary["reference_coverage"],
        "released_v020_cross_metric_and_margin_audit": {
            "n_exposed_endpoints_audited": len(v020_cross_metric_audit),
            "all_metrics_agree_h_geom_vs_h_dof": v020_all_metrics_agree,
            "all_q_margin_edge_ok": v020_all_q_margin_ok,
            "worst_edge_ratio_over_tau": v020_worst_edge_ratio,
            "details": v020_cross_metric_audit,
        },
        "three_way_raw_parity_f01_f09": {
            "n_claims_verified": v020_s3_sum["n_runs_completed"],
            "all_3way_raw_parity_ok": v020_s3_sum["all_3way_raw_parity_ok"],
            "all_3way_adversarial_ks_identical": v020_s3_sum["all_3way_adversarial_ks_identical"],
            "all_3way_resolutions_identical": v020_s3_sum["all_3way_resolutions_identical"],
            "max_diff_v020_vs_T22_overall": v020_s3_sum["max_diff_v020_vs_T22_overall"],
            "max_diff_v020_vs_X01_overall": v020_s3_sum["max_diff_v020_vs_X01_overall"],
            "max_diff_T22_vs_X01_overall": v020_s3_sum["max_diff_T22_vs_X01_overall"],
            "max_raw_edge_diff_3way_overall": v020_s3_sum["max_raw_edge_diff_3way_overall"],
            "n_novel_adversarial_ks_from_v020": 0,
        },
        "f01_f09_three_way_aggregates": {
            "released_v020": agg_v020,
            "revised_T22": agg_t22,
            "revised_X0_1": agg_x01,
        },
        "f01_f09_pairwise_deltas": {
            "v020_vs_T22": _pairwise_deltas(per_claim_rows, "released_v020", "revised_T22"),
            "v020_vs_X01": _pairwise_deltas(per_claim_rows, "released_v020", "revised_X0_1"),
            "T22_vs_X01": _pairwise_deltas(per_claim_rows, "revised_T22", "revised_X0_1"),
        },
        "f01_f09_acceptance_evaluation_revised_X0_1": x01_summary["acceptance_evaluation"],
        "historical_t08_summary_unpooled": {
            "n_cells": 12,
            "n_claims": 24,
            "n_cells_qualified": t08_summary["reference_coverage"]["n_cells_qualified"],
            "n_cells_m4_valid": t08_summary["reference_coverage"]["n_cells_m4_upper_bound_valid"],
            "released_v020_false_acceptances": t08_summary["released_v020"]["false_acceptances_total"],
            "released_v020_accepted_unresolved": t08_summary["released_v020"]["accepted_unresolved_total"],
            "released_v020_feature_failed_exposed_endpoints": t08_summary["released_v020"]["feature_failed_exposed_endpoints_total"],
            "released_v020_m4_unsound_for_certain": t08_summary["released_v020"]["m4_unsound_for_certain_hi_total"],
            "released_v020_useful_true_sound_resolved": len(t08_summary["released_v020"]["useful_true_sound_cells_resolved"]),
            "revised_T22_false_acceptances": t08_summary["revised_T22"]["false_acceptances_total"],
            "revised_T22_accepted_unresolved": t08_summary["revised_T22"]["accepted_unresolved_total"],
            "revised_T22_feature_failed_exposed_endpoints": t08_summary["revised_T22"]["feature_failed_exposed_endpoints_total"],
            "revised_T22_m4_unsound_for_certain": t08_summary["revised_T22"]["m4_unsound_for_certain_hi_total"],
            "revised_T22_useful_true_sound_resolved": len(t08_summary["revised_T22"]["useful_true_sound_cells_resolved"]),
            "t08_outcome": t08_summary["acceptance_evaluation"]["outcome"],
            "t08_outcome_label": t08_summary["acceptance_evaluation"]["outcome_label"],
            "revised_X0_1_in_sample_dev_resolved_certified_both_sound": (
                x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["certified_true_both_sound_by_group"]["T08"]
            ),
            "revised_X0_1_in_sample_dev_S2": (
                x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["certified_true_both_sound_by_group"]["T08_S2"]
            ),
            "revised_X0_1_in_sample_dev_S3": (
                x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["certified_true_both_sound_by_group"]["T08_S3"]
            ),
            "revised_X0_1_in_sample_dev_m4_violations": (
                x01_dev_summary["exact_19_cell_three_res_phase_averaged"]["m4_upper_bound_violations"]
            ),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    cx.save_checkpoint_atomic(X02_DIR / "x02_summary.json", summary)

    print(json.dumps(agg_table_rows, indent=2), flush=True)
    print(
        f"v020 cross-metric audit: n={len(v020_cross_metric_audit)}, "
        f"all_agree={v020_all_metrics_agree}, all_q_margin_ok={v020_all_q_margin_ok}, "
        f"worst_ratio={v020_worst_edge_ratio:.3e}",
        flush=True,
    )
    print(f"=== Task X0_2 Compile COMPLETE in {summary['elapsed_s']:.2f} s ===", flush=True)


if __name__ == "__main__":
    main()
