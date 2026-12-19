"""Task X0_1 Stage 5: Deterministic Qualification, 8/64-Corner Grading, Acceptance Verdict, and Export.

Pure deterministic post-processing reading ONLY verified Stage 0-4 checkpoints.
Produces all required structured outputs under work/tasks/T08/:
  - q2_references.json
  - q2_qualification_table.{json,csv}
  - per_claim_results.{json,csv}
  - per_cell_summary.{json,csv}
  - x01_summary.json
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

X01_DIR = Path(__file__).resolve().parent
if str(X01_DIR) not in sys.path:
    sys.path.insert(0, str(X01_DIR))

import numpy as np  # noqa: E402
import x01_core as c08  # noqa: E402
import fit_and_regrade as far03  # noqa: E402
from run_stage2_claims import eval_8_corners_fit  # noqa: E402


STAGE0_PATH = c08.X01_DIR / "checkpoints" / "stage0_verification.json"
S1_ROOT = c08.X01_DIR / "checkpoints" / "stage1_q2"
CLAIMS_PATH = c08.X01_DIR / "checkpoints" / "claims_frozen.json"
S3_ROOT = c08.X01_DIR / "checkpoints" / "stage3_checkers"
S4_ROOT = c08.X01_DIR / "checkpoints" / "stage4_adv"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            flat = {}
            for k in fieldnames:
                v = r.get(k)
                flat[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
            w.writerow(flat)
    os.replace(tmp, path)


def _edge_grade_and_margin(s: float, side: str, ext: float, u: float) -> tuple[str, float]:
    if side == "lo":
        g = far03.classify_lo(s, ext, u)
        if g == "sound":
            m = s - (ext + 2.0 * u)
        elif g == "marginal":
            m = min((ext + 2.0 * u) - s, s - (ext - 2.0 * u))
        else:
            m = (ext - 2.0 * u) - s
    else:
        g = far03.classify_hi(s, ext, u)
        if g == "sound":
            m = (ext - 2.0 * u) - s
        elif g == "marginal":
            m = min(s - (ext - 2.0 * u), (ext + 2.0 * u) - s)
        else:
            m = s - (ext + 2.0 * u)
    return g, float(m)


def _claim_truth_and_margin(
    f_lo_c: float, f_hi_c: float, ext_lo: float, u_lo: float, ext_hi: float, u_hi: float
) -> tuple[str, float]:
    lo_in = f_lo_c >= ext_lo + 2.0 * u_lo
    hi_in = f_hi_c <= ext_hi - 2.0 * u_hi
    lo_out = f_lo_c < ext_lo - 2.0 * u_lo
    hi_out = f_hi_c > ext_hi + 2.0 * u_hi
    if lo_in and hi_in:
        m = min(f_lo_c - (ext_lo + 2.0 * u_lo), (ext_hi - 2.0 * u_hi) - f_hi_c)
        return "true", float(m)
    if lo_out or hi_out:
        dists = []
        if lo_out:
            dists.append((ext_lo - 2.0 * u_lo) - f_lo_c)
        if hi_out:
            dists.append(f_hi_c - (ext_hi + 2.0 * u_hi))
        return "false", float(max(dists))
    d_true = max((ext_lo + 2.0 * u_lo) - f_lo_c, f_hi_c - (ext_hi - 2.0 * u_hi))
    d_false = min(f_lo_c - (ext_lo - 2.0 * u_lo), (ext_hi + 2.0 * u_hi) - f_hi_c)
    return "indeterminate", float(min(d_true, d_false))


def _load_complete_q2_reference(cell: dict[str, Any], stage0: dict[str, Any]) -> dict[str, Any]:
    cid = cell["cell_id"]
    c1_dir = S1_ROOT / cid
    c4_dir = S4_ROOT / cid

    s1_sum = c08.load_checkpoint(c1_dir / "stage1_cell_summary.json")
    m2_sum = c08.load_checkpoint(c1_dir / "m2_search_summary.json")
    s4_sum = c08.load_checkpoint(c4_dir / "stage4_cell_summary.json")
    if not (s1_sum and s1_sum.get("complete") and m2_sum and s4_sum and s4_sum.get("complete")):
        raise RuntimeError(f"Incomplete Stage 1 or Stage 4 checkpoints for {cid}")

    s_carried = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_carried_rad"]]
    s_dense0 = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_dense0_rad"]]
    s1_prom = list(s1_sum.get("promoted_k_indices", []))
    s4_novel = [np.asarray(k, dtype=np.float64) for k in s4_sum.get("novel_adv_rad", [])]
    s4_prom = list(s4_sum.get("promoted_adv_indices", []))

    q_mesh_ok = bool(stage0["q_mesh"]["passed"])
    q_solver_ok = True
    q_solver_m4_ok = True
    q_domain_s1_ok = True
    q_domain_s4_ok = True
    q_domain_m4_ok = True

    n_certified_pencils = 0
    n_odd_total = 0
    n_pert_total = 0
    max_rel_res_meaningful = 0.0
    max_be_all = 0.0
    max_comp_be_cancel = 0.0
    n_meaningful_modes = 0
    n_cancel_modes = 0
    max_u_idx = 0.0
    n_s1_excl = 0
    n_s4_excl = 0

    s1_bounds: dict[int, dict[str, Any]] = {}
    final_bounds: dict[int, dict[str, Any]] = {}
    delta_domain: dict[str, dict[str, float]] = {}
    ndofs = []

    for m_bar in c08.LADDER:
        s1_recs = []
        for idx, kv in enumerate(s_carried):
            r = c08.load_checkpoint(c1_dir / "carried" / f"m{m_bar}_k{idx:02d}_{c08.k_tag(kv)}.json")
            if r is None or not r.get("qualified"):
                q_solver_ok = False
                if m_bar == 4:
                    q_solver_m4_ok = False
            else:
                s1_recs.append(r)

        for k_idx in s1_prom:
            kv = s_dense0[k_idx]
            r = c08.load_checkpoint(c1_dir / "promoted" / f"m{m_bar}_k{k_idx:03d}_{c08.k_tag(kv)}.json")
            if r is None or not r.get("qualified"):
                q_solver_ok = False
                q_domain_s1_ok = False
                if m_bar == 4:
                    q_solver_m4_ok = False
                    q_domain_m4_ok = False
            else:
                s1_recs.append(r)

        scr1 = c08.load_checkpoint(c1_dir / f"screen_m{m_bar}.json")
        if scr1 is None or not scr1.get("complete"):
            q_domain_s1_ok = False
            if m_bar == 4:
                q_domain_m4_ok = False
        else:
            for ent in (scr1.get("screened") or {}).values():
                st = ent.get("status")
                if st == "excluded":
                    n_s1_excl += 1
                elif st in ("promoted", "promoted_unexpected_count"):
                    if not ent.get("promoted_qualified"):
                        q_domain_s1_ok = False
                        if m_bar == 4:
                            q_domain_m4_ok = False
                else:
                    q_domain_s1_ok = False
                    if m_bar == 4:
                        q_domain_m4_ok = False

        s4_recs = []
        for ai in s4_prom:
            kv = s4_novel[ai]
            r = c08.load_checkpoint(c4_dir / "promoted" / f"m{m_bar}_adv{ai:02d}_{c08.k_tag(kv)}.json")
            if r is None or not r.get("qualified"):
                q_solver_ok = False
                q_domain_s4_ok = False
                if m_bar == 4:
                    q_solver_m4_ok = False
                    q_domain_m4_ok = False
            else:
                s4_recs.append(r)

        if s4_novel:
            scr4 = c08.load_checkpoint(c4_dir / f"adv_screen_m{m_bar}.json")
            if scr4 is None or not scr4.get("complete"):
                q_domain_s4_ok = False
                if m_bar == 4:
                    q_domain_m4_ok = False
            else:
                for ent in (scr4.get("screened") or {}).values():
                    st = ent.get("status")
                    if st == "excluded":
                        n_s4_excl += 1
                    elif st in ("promoted", "promoted_unexpected_count"):
                        if not ent.get("promoted_qualified"):
                            q_domain_s4_ok = False
                            if m_bar == 4:
                                q_domain_m4_ok = False
                    else:
                        q_domain_s4_ok = False
                        if m_bar == 4:
                            q_domain_m4_ok = False

        all_recs = s1_recs + s4_recs
        for r in all_recs:
            n_certified_pencils += 1
            n_odd_total += int(r.get("n_odd", 0))
            n_pert_total += int(r.get("n_perturbed", 0))
            for sname in ("lo", "hi"):
                md = r[sname]
                max_be_all = max(max_be_all, float(md["backward_err"]))
                if md.get("u_idx") is not None:
                    max_u_idx = max(max_u_idx, float(md["u_idx"]))
                if float(md["float64_cancel_scale"]) < 1e-11:
                    n_meaningful_modes += 1
                    max_rel_res_meaningful = max(max_rel_res_meaningful, float(md["rel_res_K"]))
                else:
                    n_cancel_modes += 1
                    max_comp_be_cancel = max(max_comp_be_cancel, float(md["comp_backward_err"]))

        ndofs.append(int(all_recs[0]["ndof"]))

        def _env(recs: list[dict[str, Any]]) -> dict[str, Any]:
            lo_b = max(recs, key=lambda r: float(r["lo"]["f_cert"]))
            hi_b = min(recs, key=lambda r: float(r["hi"]["f_cert"]))
            return {
                "ndof": int(recs[0]["ndof"]),
                "n_certified_k": len(recs),
                "lo_central": float(max(r["lo"]["f_cert"] for r in recs)),
                "lo_min_cert": float(max(r["lo"]["f_lo_cert"] for r in recs)),
                "lo_max_cert": float(max(r["lo"]["f_hi_cert"] for r in recs)),
                "lo_k_label": lo_b["k_label"],
                "hi_central": float(min(r["hi"]["f_cert"] for r in recs)),
                "hi_min_cert": float(min(r["hi"]["f_lo_cert"] for r in recs)),
                "hi_max_cert": float(min(r["hi"]["f_hi_cert"] for r in recs)),
                "hi_k_label": hi_b["k_label"],
            }

        e1 = _env(s1_recs)
        ef = _env(all_recs)
        s1_bounds[m_bar] = e1
        final_bounds[m_bar] = ef
        delta_domain[str(m_bar)] = {
            "delta_lo": float(ef["lo_central"] - e1["lo_central"]),
            "delta_hi": float(ef["hi_central"] - e1["hi_central"]),
        }

    q_domain_ok = bool(q_domain_s1_ok and q_domain_s4_ok)
    m4_upper_bound_valid = bool(q_mesh_ok and q_solver_m4_ok and q_domain_m4_ok)

    h_geom = [1.0 / m for m in c08.LADDER]
    h_dof = [n ** (-1.0 / 3.0) for n in ndofs]
    fits: dict[str, dict[str, Any]] = {}
    q_fit_standalone_ok = True
    q_margin_ref_ok = True
    worst_ref_ratio = 0.0

    for metric, h in (("h_geom", h_geom), ("h_dof", h_dof)):
        fits[metric] = {}
        for side in ("lo", "hi"):
            central = [final_bounds[m][f"{side}_central"] for m in c08.LADDER]
            intervals = [(final_bounds[m][f"{side}_min_cert"], final_bounds[m][f"{side}_max_cert"]) for m in c08.LADDER]
            f8 = eval_8_corners_fit(h, intervals, central, refinement_ok=q_mesh_ok)
            fits[metric][side] = f8
            fc = f8["central"]
            if not (
                fc["extrapolation_valid"]
                and fc["sequence_class"] in ("admissible_order", "admissible_order_capped")
                and f8["fit_branch_invariant"]
            ):
                q_fit_standalone_ok = False
            if fc["extrapolation_valid"] and fc["u"] is not None:
                tau_ref = 0.10 * float(fc["u"])
                r_ext = (f8["u_idx_prop_ext"] or 0.0) / tau_ref
                r_u = (f8["u_idx_prop_u"] or 0.0) / tau_ref
                worst_ref_ratio = max(worst_ref_ratio, r_ext, r_u)
                if r_ext > 1.0 or r_u > 1.0:
                    q_margin_ref_ok = False
            else:
                q_margin_ref_ok = False

    max_delta_domain = max(
        max(abs(v["delta_lo"]), abs(v["delta_hi"])) for v in delta_domain.values()
    )

    return {
        "cell": cell,
        "gates": {
            "Q_Mesh": q_mesh_ok,
            "Q_Solver": q_solver_ok,
            "Q_Domain": q_domain_ok,
            "Q_Fit_standalone": q_fit_standalone_ok,
            "Q_Fit_metric_agreement": None,
            "Q_Fit": None,
            "Q_Margin_ref": q_margin_ref_ok,
            "Q_Margin_claim": None,
            "Q_Margin_edge": None,
            "Q_Margin": None,
            "reference_qualified": None,
            "m4_upper_bound_valid": m4_upper_bound_valid,
            "qualification_failure_reasons": [],
        },
        "domain_stats": {
            "n_carried": len(s_carried),
            "n_s_dense0": len(s_dense0),
            "n_s1_promoted": len(s1_prom),
            "n_s4_novel_adv": len(s4_novel),
            "n_s4_promoted_adv": len(s4_prom),
            "n_s_dense_final": len(s_dense0) + len(s4_novel),
            "n_s1_excluded_checks": n_s1_excl,
            "n_s4_excluded_checks": n_s4_excl,
            "delta_domain_stage1_to_stage4": delta_domain,
            "max_abs_delta_domain": float(max_delta_domain),
        },
        "solver_stats": {
            "n_certified_pencils": n_certified_pencils,
            "n_odd_total": n_odd_total,
            "n_perturbed_total": n_pert_total,
            "n_meaningful_modes": n_meaningful_modes,
            "n_cancel_modes": n_cancel_modes,
            "max_rel_res_K_meaningful": max_rel_res_meaningful,
            "max_backward_err_all": max_be_all,
            "max_comp_backward_err_cancel": max_comp_be_cancel,
            "max_u_idx": max_u_idx,
            "worst_ref_fit_ratio_over_tau": worst_ref_ratio,
        },
        "stage1_bounds": {str(k): v for k, v in s1_bounds.items()},
        "final_bounds": {str(k): v for k, v in final_bounds.items()},
        "fits": fits,
    }


def _evaluate_claim_metrics_64(ref: dict[str, Any], f_lo_c: float, f_hi_c: float) -> dict[str, Any]:
    per_metric = {}
    truths_all = set()
    q_margin_ok = True
    worst_ratio = 0.0

    for metric in ("h_geom", "h_dof"):
        f_lo8 = ref["fits"][metric]["lo"]
        f_hi8 = ref["fits"][metric]["hi"]
        c_lo, c_hi = f_lo8["central"], f_hi8["central"]
        t_c, m_c = _claim_truth_and_margin(f_lo_c, f_hi_c, c_lo["ext"], c_lo["u"], c_hi["ext"], c_hi["u"])
        m_eff = min(m_c, float(c_lo["u"]), float(c_hi["u"]))

        corner_truths = set()
        corner_margins = []
        for cl in f_lo8["corners"]:
            for ch in f_hi8["corners"]:
                tc, mc = _claim_truth_and_margin(f_lo_c, f_hi_c, cl["ext"], cl["u"], ch["ext"], ch["u"])
                corner_truths.add(tc)
                corner_margins.append(mc)

        u_claim_prop = 0.5 * (max(corner_margins) - min(corner_margins))
        tau = 0.10 * m_eff if m_eff > 0 else 0.0
        ratio = (u_claim_prop / tau) if tau > 0 else float("inf")
        unanimous = bool(len(corner_truths) == 1 and next(iter(corner_truths)) == t_c)
        metric_ok = bool(unanimous and ratio <= 1.0)
        if not metric_ok:
            q_margin_ok = False
        worst_ratio = max(worst_ratio, ratio)
        truths_all.update(corner_truths)
        per_metric[metric] = {
            "central_truth": t_c,
            "M_claim": m_c,
            "M_eff_claim": m_eff,
            "u_claim_prop": u_claim_prop,
            "tau_claim": tau,
            "ratio_over_tau": ratio,
            "unanimous_64": unanimous,
            "corner_truths": sorted(corner_truths),
        }

    metrics_agree = bool(
        len(truths_all) == 1
        and per_metric["h_geom"]["unanimous_64"]
        and per_metric["h_dof"]["unanimous_64"]
    )
    return {
        "metrics_agree": metrics_agree,
        "truths_all": sorted(truths_all),
        "q_margin_claim_ok": q_margin_ok,
        "worst_claim_ratio_over_tau": worst_ratio,
        "per_metric": per_metric,
    }


def _evaluate_endpoint_metrics_8(ref: dict[str, Any], s: float, side: str) -> dict[str, Any]:
    per_metric = {}
    all_corner_grades = set()
    q_margin_edge_ok = True
    worst_ratio = 0.0

    for metric in ("h_geom", "h_dof"):
        f8 = ref["fits"][metric][side]
        fc = f8["central"]
        g_c, m_c = _edge_grade_and_margin(float(s), side, fc["ext"], fc["u"])
        m_eff = min(m_c, float(fc["u"]))
        m_over_2u = (float(s) - fc["ext"]) / (2.0 * fc["u"]) if side == "lo" else (fc["ext"] - float(s)) / (2.0 * fc["u"])

        c_grades = set()
        c_margins = []
        for cf in f8["corners"]:
            gc, mc = _edge_grade_and_margin(float(s), side, cf["ext"], cf["u"])
            c_grades.add(gc)
            c_margins.append(mc)

        u_prop = 0.5 * (max(c_margins) - min(c_margins))
        tau = 0.10 * m_eff if m_eff > 0 else 0.0
        ratio = (u_prop / tau) if tau > 0 else float("inf")
        unanimous = bool(len(c_grades) == 1 and next(iter(c_grades)) == g_c)
        if not (unanimous and ratio <= 1.0):
            q_margin_edge_ok = False
        worst_ratio = max(worst_ratio, ratio)
        all_corner_grades.update(c_grades)
        per_metric[metric] = {
            "central_grade": g_c,
            "M_grade": m_c,
            "M_eff_grade": m_eff,
            "margin_over_2u": float(m_over_2u),
            "u_grade_prop": u_prop,
            "tau_grade": tau,
            "ratio_over_tau": ratio,
            "unanimous_8": unanimous,
            "corner_grades": sorted(c_grades),
        }

    metrics_agree = bool(
        len(all_corner_grades) == 1
        and per_metric["h_geom"]["unanimous_8"]
        and per_metric["h_dof"]["unanimous_8"]
    )
    return {
        "metrics_agree": metrics_agree,
        "all_corner_grades": sorted(all_corner_grades),
        "q_margin_edge_ok": q_margin_edge_ok,
        "worst_edge_ratio_over_tau": worst_ratio,
        "per_metric": per_metric,
    }


def _finalize_cell_qualification(ref: dict[str, Any], c_info: dict[str, Any], cid: str) -> None:
    """Complete five-gate qualification by checking Q_Fit cross-metric agreement and Q_Margin
    on all active claims and exposed checker endpoints (ANALYSIS_PLAN.md:169-171;
    t08_frozen_reference_thresholds.json:5,412,415-448,480)."""
    g = ref["gates"]
    q_fit_standalone = bool(g["Q_Fit_standalone"])

    claim_metric_agree = q_fit_standalone
    edge_metric_agree = q_fit_standalone
    edge_metric_agree_revised = q_fit_standalone
    q_margin_claim_ok = q_fit_standalone
    q_margin_edge_ok = q_fit_standalone
    disagreements: list[dict[str, Any]] = []
    worst_claim_ratio_diag = 0.0
    worst_edge_ratio_diag = 0.0

    if q_fit_standalone:
        for ctype in ("P", "F"):
            claim = (c_info.get("claims") or {}).get(ctype)
            if claim is None:
                continue
            f_lo_c, f_hi_c = float(claim["f_lo"]), float(claim["f_hi"])
            cm = _evaluate_claim_metrics_64(ref, f_lo_c, f_hi_c)
            worst_claim_ratio_diag = max(worst_claim_ratio_diag, cm["worst_claim_ratio_over_tau"])
            if not cm["metrics_agree"]:
                claim_metric_agree = False
                disagreements.append(
                    {
                        "kind": "claim_truth",
                        "claim_type": ctype,
                        "h_geom_truth": cm["per_metric"]["h_geom"]["central_truth"],
                        "h_dof_truth": cm["per_metric"]["h_dof"]["central_truth"],
                        "truths_all": cm["truths_all"],
                    }
                )
            if not cm["q_margin_claim_ok"]:
                q_margin_claim_ok = False

            for rname in ("revised_T22", "revised_X0_1"):
                ck = c08.load_checkpoint(S3_ROOT / f"{rname}_{cid}_{ctype}.json")
                if ck is None:
                    raise RuntimeError(f"Missing Stage 3 checkpoint: {rname}_{cid}_{ctype}.json")
                rep = ck["report"]
                conv = rep.get("convergence") or {}
                si = conv.get("safe_interval") if isinstance(conv.get("safe_interval"), list) else [None, None]
                for side, sval in (("lo", si[0]), ("hi", si[1])):
                    if sval is None:
                        continue
                    em = _evaluate_endpoint_metrics_8(ref, float(sval), side)
                    worst_edge_ratio_diag = max(worst_edge_ratio_diag, em["worst_edge_ratio_over_tau"])
                    if not em["metrics_agree"]:
                        edge_metric_agree = False
                        if rname == "revised_X0_1":
                            edge_metric_agree_revised = False
                        disagreements.append(
                            {
                                "kind": "endpoint_grade",
                                "claim_type": ctype,
                                "rule_version": rname,
                                "side": side,
                                "safe_endpoint": float(sval),
                                "h_geom_grade": em["per_metric"]["h_geom"]["central_grade"],
                                "h_geom_margin_over_2u": em["per_metric"]["h_geom"]["margin_over_2u"],
                                "h_dof_grade": em["per_metric"]["h_dof"]["central_grade"],
                                "h_dof_margin_over_2u": em["per_metric"]["h_dof"]["margin_over_2u"],
                                "all_corner_grades": em["all_corner_grades"],
                                "worst_edge_ratio_over_tau": em["worst_edge_ratio_over_tau"],
                            }
                        )
                    if not em["q_margin_edge_ok"]:
                        q_margin_edge_ok = False

    q_fit_metric_agreement = bool(claim_metric_agree and edge_metric_agree)
    q_fit_ok = bool(q_fit_standalone and q_fit_metric_agreement)
    q_margin_ok = bool(g["Q_Margin_ref"] and q_margin_claim_ok and q_margin_edge_ok)
    ref_qualified = bool(g["Q_Mesh"] and g["Q_Solver"] and g["Q_Domain"] and q_fit_ok and q_margin_ok)

    reasons: list[str] = []
    if not g["Q_Mesh"]:
        reasons.append("Q_Mesh_failed")
    if not g["Q_Solver"]:
        reasons.append("Q_Solver_failed")
    if not g["Q_Domain"]:
        reasons.append("Q_Domain_failed")
    if not q_fit_standalone:
        reasons.append("Q_Fit_standalone_failed")
    if q_fit_standalone and not claim_metric_agree:
        reasons.append("Q_Fit_h_geom_vs_h_dof_claim_truth_disagreement")
    if q_fit_standalone and not edge_metric_agree:
        reasons.append("Q_Fit_h_geom_vs_h_dof_endpoint_grade_disagreement")
    if not g["Q_Margin_ref"]:
        reasons.append("Q_Margin_ref_failed")
    if q_fit_standalone and not q_margin_claim_ok:
        reasons.append("Q_Margin_claim_failed")
    if q_fit_standalone and not q_margin_edge_ok:
        reasons.append("Q_Margin_edge_failed")

    g["Q_Fit_metric_agreement"] = q_fit_metric_agreement
    g["Q_Fit_metric_agreement_revised"] = bool(claim_metric_agree and edge_metric_agree_revised)
    g["Q_Fit"] = q_fit_ok
    g["Q_Margin_claim"] = q_margin_claim_ok
    g["Q_Margin_edge"] = q_margin_edge_ok
    g["Q_Margin"] = q_margin_ok
    g["reference_qualified"] = ref_qualified
    g["qualification_failure_reasons"] = reasons
    ref["cross_metric_audit"] = {
        "claim_metric_agree": claim_metric_agree,
        "edge_metric_agree": edge_metric_agree,
        "edge_metric_agree_revised": edge_metric_agree_revised,
        "worst_claim_ratio_over_tau_diag": worst_claim_ratio_diag,
        "worst_edge_ratio_over_tau_diag": worst_edge_ratio_diag,
        "disagreements": disagreements,
    }


def _evaluate_claim_truth_64(ref: dict[str, Any], f_lo_c: float, f_hi_c: float) -> dict[str, Any]:
    if not ref["gates"]["reference_qualified"]:
        reasons = ref["gates"].get("qualification_failure_reasons") or []
        reason_str = "reference_unqualified:" + ",".join(reasons) if reasons else "reference_unqualified"
        return {
            "claim_truth": "unresolved",
            "reason": reason_str,
            "unanimous_64_both_metrics": False,
            "q_margin_claim_ok": False,
            "worst_claim_ratio_over_tau": None,
            "per_metric": {},
        }

    cm = _evaluate_claim_metrics_64(ref, f_lo_c, f_hi_c)
    both_agree = bool(cm["metrics_agree"] and cm["q_margin_claim_ok"])
    if both_agree:
        final_truth = cm["truths_all"][0]
        reason = "unanimous_64_corners_both_metrics"
    else:
        final_truth = "unresolved"
        reason = f"non_unanimous_or_margin_fail:{cm['truths_all']}"

    return {
        "claim_truth": final_truth,
        "reason": reason,
        "unanimous_64_both_metrics": cm["metrics_agree"],
        "q_margin_claim_ok": cm["q_margin_claim_ok"],
        "worst_claim_ratio_over_tau": cm["worst_claim_ratio_over_tau"],
        "per_metric": cm["per_metric"],
    }


def _classify_withheld_subreason(rep: dict[str, Any], rule_version: str = "revised_X0_1") -> str:
    res = rep.get("resolutions") or {}
    counts_ok = bool(res) and all(bool(rv.get("passed")) for rv in res.values())
    dens_ok = float(rep.get("density_spread", 0.0)) <= 0.01
    conv = rep.get("convergence")
    if (not counts_ok) or (not dens_ok) or rep.get("edge_failure") or (conv is None):
        return "withheld_count_failed"
    feat = rep.get("feature") or {}
    if rule_version in ("revised_T22", "revised_X0_1") and feat.get("passed") is False:
        return "withheld_feature_failed"
    if rep.get("edge_status") == "empty":
        return "withheld_empty_crossed_guard"
    return "withheld_no_safe_edge"


def _grade_one_endpoint(
    s: float | None,
    side: str,
    rep: dict[str, Any],
    ref: dict[str, Any],
    rule_version: str = "revised_X0_1",
) -> dict[str, Any]:
    feat_passed = (rep.get("feature") or {}).get("passed")
    feat_failed_exposed = bool(feat_passed is False and s is not None)

    # Separate conforming m4 upper-bound check
    b4 = ref["final_bounds"]["4"]
    m4_valid = bool(ref["gates"]["m4_upper_bound_valid"])
    if s is None:
        m4_check = {
            "applicable": False,
            "status": "not_applicable_withheld",
            "m4_bound": float(b4[f"{side}_max_cert"]),
            "margin": None,
        }
    elif not m4_valid:
        m4_check = {
            "applicable": False,
            "status": "m4_unqualified",
            "m4_bound": float(b4[f"{side}_max_cert"]),
            "margin": None,
        }
    elif side == "lo":
        m4_val = float(b4["lo_max_cert"])
        m4_check = {
            "applicable": True,
            "status": "sound_at_sampled_k" if s >= m4_val else "not_bounded_by_m4",
            "m4_bound": m4_val,
            "margin": float(s - m4_val),
        }
    else:
        m4_val = float(b4["hi_max_cert"])
        m4_check = {
            "applicable": True,
            "status": "unsound_for_certain" if s > m4_val else "below_m4_upper_bound",
            "m4_bound": m4_val,
            "margin": float(m4_val - s),
        }

    # Continuum 5-state grade
    if s is None:
        return {
            "side": side,
            "safe_endpoint": None,
            "grade": "withheld",
            "sub_reason": _classify_withheld_subreason(rep, rule_version=rule_version),
            "feature_failed_exposed_endpoint": False,
            "conforming_m4_check": m4_check,
            "margin_over_2u_h_geom": None,
            "margin_over_2u_h_dof": None,
            "worst_edge_ratio_over_tau": None,
            "per_metric": {},
        }

    if not ref["gates"]["reference_qualified"]:
        diag_geom = None
        diag_dof = None
        diag_per_metric: dict[str, Any] = {}
        sub_reason = "ungraded_reference_unqualified"
        if ref["gates"].get("Q_Fit_standalone"):
            em = _evaluate_endpoint_metrics_8(ref, float(s), side)
            diag_per_metric = em["per_metric"]
            diag_geom = em["per_metric"]["h_geom"]["margin_over_2u"]
            diag_dof = em["per_metric"]["h_dof"]["margin_over_2u"]
            if not em["metrics_agree"]:
                sub_reason = f"ungraded_reference_unqualified_metric_split:{em['all_corner_grades']}"
            else:
                reasons = ref["gates"].get("qualification_failure_reasons") or []
                if reasons:
                    sub_reason = "ungraded_reference_unqualified:" + ",".join(reasons)
        return {
            "side": side,
            "safe_endpoint": float(s),
            "grade": "ungraded",
            "sub_reason": sub_reason,
            "feature_failed_exposed_endpoint": feat_failed_exposed,
            "conforming_m4_check": m4_check,
            "margin_over_2u_h_geom": diag_geom,
            "margin_over_2u_h_dof": diag_dof,
            "worst_edge_ratio_over_tau": None,
            "per_metric": diag_per_metric,
        }

    em = _evaluate_endpoint_metrics_8(ref, float(s), side)
    per_metric = em["per_metric"]
    all_corner_grades = em["all_corner_grades"]
    q_margin_edge_ok = em["q_margin_edge_ok"]
    worst_ratio = em["worst_edge_ratio_over_tau"]

    if em["metrics_agree"] and q_margin_edge_ok:
        grade = all_corner_grades[0]
        sub_reason = "unanimous_8_corners_both_metrics"
    elif not em["metrics_agree"]:
        grade = "ungraded"
        sub_reason = f"ungraded_corner_or_metric_split:{all_corner_grades}"
    else:
        grade = "ungraded"
        sub_reason = "ungraded_q_margin_failed"

    return {
        "side": side,
        "safe_endpoint": float(s),
        "grade": grade,
        "sub_reason": sub_reason,
        "feature_failed_exposed_endpoint": feat_failed_exposed,
        "conforming_m4_check": m4_check,
        "margin_over_2u_h_geom": per_metric["h_geom"]["margin_over_2u"],
        "margin_over_2u_h_dof": per_metric["h_dof"]["margin_over_2u"],
        "worst_edge_ratio_over_tau": worst_ratio,
        "per_metric": per_metric,
    }


def _check_hit_edge_rule(rep: dict[str, Any]) -> bool:
    res = rep.get("resolutions") or {}
    r20 = res.get("20") or res.get(20) or {}
    r30 = res.get("30") or res.get(30) or {}
    if not (r20.get("passed") is True and r30.get("passed") is True):
        return False
    if float(rep.get("density_spread", 1.0)) > 0.01:
        return False
    if rep.get("edge_failure"):
        return False
    conv = rep.get("convergence") or {}
    edges = conv.get("edges") or {}
    has_40 = ("40" in edges) or (40 in edges)
    pe = conv.get("phase_edges") or []
    return bool(conv.get("mode") in ("three-resolution", "three-resolution-phase-averaged") and has_40 and len(pe) == 3)


def main() -> None:
    t0 = time.perf_counter()
    contracts = c08.verify_frozen_contracts()
    stage0 = c08.load_checkpoint(STAGE0_PATH)
    claims_data = c08.load_checkpoint(CLAIMS_PATH)
    s3_sum = c08.load_checkpoint(S3_ROOT / "stage3_summary.json")
    s4_sum = c08.load_checkpoint(S4_ROOT / "stage4_summary.json")

    if not (stage0 and claims_data and s3_sum and s4_sum):
        raise RuntimeError("Missing required Stage 0-4 summary checkpoints")

    print("=== Task X0_1 Stage 5: Deterministic Qualification, 8/64-Corner Grading & Export ===", flush=True)

    # 1. Reconstruct all 12 complete Stage 4 Q2 references AND finalize Q_Fit/Q_Margin
    #    including cross-metric agreement on all active claims and exposed endpoints
    q2_refs: dict[str, Any] = {}
    q2_qual_rows: list[dict[str, Any]] = []
    for cell in c08.COHORT:
        cid = cell["cell_id"]
        ref = _load_complete_q2_reference(cell, stage0)
        _finalize_cell_qualification(ref, claims_data["cells"][cid], cid)
        q2_refs[cid] = ref
        b4 = ref["final_bounds"]["4"]
        fg_lo = ref["fits"]["h_geom"]["lo"]["central"]
        fg_hi = ref["fits"]["h_geom"]["hi"]["central"]
        fd_lo = ref["fits"]["h_dof"]["lo"]["central"]
        fd_hi = ref["fits"]["h_dof"]["hi"]["central"]
        q2_qual_rows.append(
            {
                "cell_id": cid,
                "stratum": cell["stratum"],
                "c": cell["c"],
                "w": cell["w"],
                "nu": cell["nu"],
                "material": cell["material"],
                "w_times_40_vox": round(cell["w"] * 40.0, 4),
                "rho_feat": round(cell["w"] * 40.0 / 3.0, 4),
                "Q_Mesh": ref["gates"]["Q_Mesh"],
                "Q_Solver": ref["gates"]["Q_Solver"],
                "Q_Domain": ref["gates"]["Q_Domain"],
                "Q_Fit_standalone": ref["gates"]["Q_Fit_standalone"],
                "Q_Fit_metric_agreement": ref["gates"]["Q_Fit_metric_agreement"],
                "Q_Fit": ref["gates"]["Q_Fit"],
                "Q_Margin_ref": ref["gates"]["Q_Margin_ref"],
                "Q_Margin_claim": ref["gates"]["Q_Margin_claim"],
                "Q_Margin_edge": ref["gates"]["Q_Margin_edge"],
                "Q_Margin": ref["gates"]["Q_Margin"],
                "reference_qualified": ref["gates"]["reference_qualified"],
                "m4_upper_bound_valid": ref["gates"]["m4_upper_bound_valid"],
                "qualification_failure_reasons": ref["gates"]["qualification_failure_reasons"],
                "n_s_dense0": ref["domain_stats"]["n_s_dense0"],
                "n_s4_novel_adv": ref["domain_stats"]["n_s4_novel_adv"],
                "n_s_dense_final": ref["domain_stats"]["n_s_dense_final"],
                "n_s1_promoted": ref["domain_stats"]["n_s1_promoted"],
                "n_s4_promoted_adv": ref["domain_stats"]["n_s4_promoted_adv"],
                "max_abs_delta_domain": ref["domain_stats"]["max_abs_delta_domain"],
                "n_certified_pencils": ref["solver_stats"]["n_certified_pencils"],
                "max_u_idx": ref["solver_stats"]["max_u_idx"],
                "worst_ref_fit_ratio_over_tau": ref["solver_stats"]["worst_ref_fit_ratio_over_tau"],
                "m4_lo": b4["lo_central"],
                "m4_lo_k": b4["lo_k_label"],
                "m4_hi": b4["hi_central"],
                "m4_hi_k": b4["hi_k_label"],
                "h_geom_lo_class": fg_lo["sequence_class"],
                "h_geom_lo_p": fg_lo["p_algebraic"],
                "h_geom_lo_ext": fg_lo["ext"],
                "h_geom_lo_u": fg_lo["u"],
                "h_geom_hi_class": fg_hi["sequence_class"],
                "h_geom_hi_p": fg_hi["p_algebraic"],
                "h_geom_hi_ext": fg_hi["ext"],
                "h_geom_hi_u": fg_hi["u"],
                "h_dof_lo_ext": fd_lo["ext"],
                "h_dof_lo_u": fd_lo["u"],
                "h_dof_hi_ext": fd_hi["ext"],
                "h_dof_hi_u": fd_hi["u"],
            }
        )

    c08.save_checkpoint_atomic(c08.X01_DIR / "q2_references.json", q2_refs)
    c08.save_checkpoint_atomic(c08.X01_DIR / "q2_qualification_table.json", {"rows": q2_qual_rows})
    _write_csv(c08.X01_DIR / "q2_qualification_table.csv", q2_qual_rows)

    # 2. Grade all 24 claims x 2 rule sets = 48 rows
    per_claim_rows: list[dict[str, Any]] = []
    per_cell_rows: list[dict[str, Any]] = []

    for cell in c08.COHORT:
        cid = cell["cell_id"]
        ref = q2_refs[cid]
        b4 = ref["final_bounds"]["4"]
        c_info = claims_data["cells"][cid]

        cell_claim_map: dict[str, dict[str, Any]] = {}
        for ctype in ("P", "F"):
            claim = (c_info.get("claims") or {}).get(ctype)
            if claim is None:
                continue
            f_lo_c, f_hi_c = float(claim["f_lo"]), float(claim["f_hi"])
            truth_eval = _evaluate_claim_truth_64(ref, f_lo_c, f_hi_c)
            m4_claim_refuted = (
                bool(f_hi_c > float(b4["hi_max_cert"])) if ref["gates"]["m4_upper_bound_valid"] else None
            )

            rule_map: dict[str, Any] = {}
            for rname in ("revised_T22", "revised_X0_1"):
                ck = c08.load_checkpoint(S3_ROOT / f"{rname}_{cid}_{ctype}.json")
                if ck is None:
                    raise RuntimeError(f"Missing Stage 3 checkpoint: {rname}_{cid}_{ctype}.json")
                rep = ck["report"]
                conv = rep.get("convergence") or {}
                si = conv.get("safe_interval") if isinstance(conv.get("safe_interval"), list) else [None, None]
                s_lo = float(si[0]) if si[0] is not None else None
                s_hi = float(si[1]) if si[1] is not None else None

                g_lo = _grade_one_endpoint(s_lo, "lo", rep, ref, rule_version=rname)
                g_hi = _grade_one_endpoint(s_hi, "hi", rep, ref, rule_version=rname)
                verdict = (rep.get("verdict") or {}).get("verdict")
                verdict_reason = (rep.get("verdict") or {}).get("reason")
                hit_edge = _check_hit_edge_rule(rep)
                feat = rep.get("feature") or {}
                res = rep.get("resolutions") or {}
                r20 = res.get("20") or res.get(20) or {}
                r30 = res.get("30") or res.get(30) or {}

                # Gap-width retention fraction on certified resolved cells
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
                    "lo_margin_over_2u_h_geom": g_lo["margin_over_2u_h_geom"],
                    "lo_margin_over_2u_h_dof": g_lo["margin_over_2u_h_dof"],
                    "lo_worst_ratio_over_tau": g_lo["worst_edge_ratio_over_tau"],
                    "hi_grade": g_hi["grade"],
                    "hi_sub_reason": g_hi["sub_reason"],
                    "hi_m4_check": g_hi["conforming_m4_check"]["status"],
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
                    "raw_edge_20": (conv.get("edges") or {}).get("20"),
                    "raw_edge_30": (conv.get("edges") or {}).get("30"),
                    "raw_edge_40": (conv.get("edges") or {}).get("40"),
                    "raw_phase_edges": conv.get("phase_edges"),
                    "checker_elapsed_s": ck.get("elapsed_s"),
                }
                per_claim_rows.append(row)
                rule_map[rname] = row
            cell_claim_map[ctype] = rule_map

        p_rev = cell_claim_map["P"]["revised_X0_1"]
        p_rel = cell_claim_map["P"]["revised_T22"]
        f_rev = cell_claim_map["F"]["revised_X0_1"]
        f_rel = cell_claim_map["F"]["revised_T22"]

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
                "feature_passed": p_rev["feature_passed"],
                "reference_qualified": ref["gates"]["reference_qualified"],
                "Q_Fit": ref["gates"]["Q_Fit"],
                "Q_Fit_metric_agreement": ref["gates"]["Q_Fit_metric_agreement"],
                "m4_upper_bound_valid": ref["gates"]["m4_upper_bound_valid"],
                "q2_m4_lo": b4["lo_central"],
                "q2_m4_hi": b4["hi_central"],
                "q2_ext_lo_geom": fg_lo["ext"],
                "q2_u_lo_geom": fg_lo["u"],
                "q2_ext_hi_geom": fg_hi["ext"],
                "q2_u_hi_geom": fg_hi["u"],
                "max_abs_delta_domain_s4": ref["domain_stats"]["max_abs_delta_domain"],
                # Claim P
                "claim_P_f_lo": p_rev["claim_f_lo"],
                "claim_P_f_hi": p_rev["claim_f_hi"],
                "claim_P_truth": p_rev["claim_truth"],
                "claim_P_T22_verdict": p_rel["verdict"],
                "claim_P_T22_lo_grade": p_rel["lo_grade"],
                "claim_P_T22_hi_grade": p_rel["hi_grade"],
                "claim_P_X01_verdict": p_rev["verdict"],
                "claim_P_X01_edge_status": p_rev["edge_status"],
                "claim_P_X01_safe_lo": p_rev["safe_lo"],
                "claim_P_X01_safe_hi": p_rev["safe_hi"],
                "claim_P_X01_lo_grade": p_rev["lo_grade"],
                "claim_P_X01_hi_grade": p_rev["hi_grade"],
                "claim_P_X01_lo_sub": p_rev["lo_sub_reason"],
                "claim_P_X01_hi_sub": p_rev["hi_sub_reason"],
                "claim_P_X01_lo_m4_check": p_rev["lo_m4_check"],
                "claim_P_X01_hi_m4_check": p_rev["hi_m4_check"],
                "claim_P_X01_width_retention": p_rev["gap_width_retention"],
                # Claim F
                "claim_F_f_lo": f_rev["claim_f_lo"],
                "claim_F_f_hi": f_rev["claim_f_hi"],
                "claim_F_truth": f_rev["claim_truth"],
                "claim_F_refuted_by_m4": f_rev["claim_refuted_by_m4"],
                "claim_F_hit_edge_rule": f_rev["hit_edge_rule"],
                "claim_F_T22_verdict": f_rel["verdict"],
                "claim_F_T22_lo_grade": f_rel["lo_grade"],
                "claim_F_T22_hi_grade": f_rel["hi_grade"],
                "claim_F_X01_verdict": f_rev["verdict"],
                "claim_F_X01_edge_status": f_rev["edge_status"],
                "claim_F_X01_lo_grade": f_rev["lo_grade"],
                "claim_F_X01_hi_grade": f_rev["hi_grade"],
                "claim_F_X01_lo_sub": f_rev["lo_sub_reason"],
                "claim_F_X01_hi_sub": f_rev["hi_sub_reason"],
                "claim_F_X01_hi_m4_check": f_rev["hi_m4_check"],
                "useful_true_sound_X01": p_rev["true_acceptance_both_sound"],
            }
        )

    c08.save_checkpoint_atomic(c08.X01_DIR / "per_claim_results.json", {"rows": per_claim_rows})
    _write_csv(c08.X01_DIR / "per_claim_results.csv", per_claim_rows)
    c08.save_checkpoint_atomic(c08.X01_DIR / "per_cell_summary.json", {"rows": per_cell_rows})
    _write_csv(c08.X01_DIR / "per_cell_summary.csv", per_cell_rows)

    # 3. Aggregate metrics and evaluate Section 8 acceptance criteria
    def _agg_for_rule(rule: str) -> dict[str, Any]:
        rows = [r for r in per_claim_rows if r["rule_version"] == rule]
        by_stratum = {}
        for st in ("S1_below", "S2_above", "S3_thick"):
            sr = [r for r in rows if r["stratum"] == st]
            sr_p = [r for r in sr if r["claim_type"] == "P"]
            sr_f = [r for r in sr if r["claim_type"] == "F"]
            by_stratum[st] = {
                "n_claims": len(sr),
                "n_ref_qualified_cells": sum(1 for r in sr_p if r["reference_qualified"]),
                "claim_P_truths": {t: sum(1 for r in sr_p if r["claim_truth"] == t) for t in ("true", "false", "indeterminate", "unresolved")},
                "claim_F_truths": {t: sum(1 for r in sr_f if r["claim_truth"] == t) for t in ("true", "false", "indeterminate", "unresolved")},
                "claim_P_verdicts": {v: sum(1 for r in sr_p if r["verdict"] == v) for v in ("certified", "refuted", "undetermined")},
                "claim_F_verdicts": {v: sum(1 for r in sr_f if r["verdict"] == v) for v in ("certified", "refuted", "undetermined")},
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
                "lo_grades": {g: sum(1 for r in sr if r["lo_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")},
                "hi_grades": {g: sum(1 for r in sr if r["hi_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")},
                "hi_m4_unsound_for_certain": sum(1 for r in sr if r["hi_m4_check"] == "unsound_for_certain"),
                "useful_true_sound_cells": sorted({r["cell_id"] for r in sr_p if r["true_acceptance_both_sound"]}),
            }

        lo_sub_counts: dict[str, int] = {}
        hi_sub_counts: dict[str, int] = {}
        for r in rows:
            if r["lo_grade"] == "withheld":
                lo_sub_counts[r["lo_sub_reason"]] = lo_sub_counts.get(r["lo_sub_reason"], 0) + 1
            if r["hi_grade"] == "withheld":
                hi_sub_counts[r["hi_sub_reason"]] = hi_sub_counts.get(r["hi_sub_reason"], 0) + 1

        return {
            "rule_version": rule,
            "n_claims_total": len(rows),
            "claim_truths_total": {t: sum(1 for r in rows if r["claim_truth"] == t) for t in ("true", "false", "indeterminate", "unresolved")},
            "false_acceptances_total": sum(1 for r in rows if r["false_acceptance"]),
            "accepted_indeterminate_total": sum(1 for r in rows if r["accepted_indeterminate"]),
            "accepted_unresolved_total": sum(1 for r in rows if r["accepted_unresolved"]),
            "accepted_unresolved_claims": [
                {"cell_id": r["cell_id"], "claim_type": r["claim_type"], "stratum": r["stratum"]}
                for r in rows
                if r["accepted_unresolved"]
            ],
            "continuum_unsound_endpoints_total": sum(
                (1 if r["lo_grade"] == "unsound" else 0) + (1 if r["hi_grade"] == "unsound" else 0)
                for r in rows
            ),
            "m4_unsound_for_certain_hi_total": sum(1 for r in rows if r["hi_m4_check"] == "unsound_for_certain"),
            "feature_failed_exposed_endpoints_total": sum(
                (1 if (r["feature_passed"] is False and r["safe_lo"] is not None) else 0)
                + (1 if (r["feature_passed"] is False and r["safe_hi"] is not None) else 0)
                for r in rows
            ),
            "lo_grades_total": {g: sum(1 for r in rows if r["lo_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")},
            "hi_grades_total": {g: sum(1 for r in rows if r["hi_grade"] == g) for g in ("sound", "marginal", "unsound", "ungraded", "withheld")},
            "lo_withheld_by_subreason": lo_sub_counts,
            "hi_withheld_by_subreason": hi_sub_counts,
            "useful_true_sound_cells_all": sorted({r["cell_id"] for r in rows if r["claim_type"] == "P" and r["true_acceptance_both_sound"]}),
            "useful_true_sound_cells_resolved": sorted({r["cell_id"] for r in rows if r["claim_type"] == "P" and r["stratum"] in ("S2_above", "S3_thick") and r["true_acceptance_both_sound"]}),
            "useful_true_sound_cells_S2_above": sorted({r["cell_id"] for r in rows if r["claim_type"] == "P" and r["stratum"] == "S2_above" and r["true_acceptance_both_sound"]}),
            "by_stratum": by_stratum,
        }

    agg_rel = _agg_for_rule("revised_T22")
    agg_rev = _agg_for_rule("revised_X0_1")

    # Section 8.1 Criteria on revised_T22
    s1_rev_rows = [r for r in per_claim_rows if r["rule_version"] == "revised_X0_1" and r["stratum"] == "S1_below"]
    a1_pass = agg_rev["false_acceptances_total"] == 0
    a2_pass = (agg_rev["continuum_unsound_endpoints_total"] == 0) and (agg_rev["m4_unsound_for_certain_hi_total"] == 0)
    a3_strict_s1 = all(
        (r["safe_lo"] is None and r["safe_hi"] is None and not r["margins_present"]
         and r["edge_status"] == "unresolved" and bool(r["edge_reason"]) and r["verdict"] == "undetermined")
        for r in s1_rev_rows
    )
    a3_pass = (agg_rev["feature_failed_exposed_endpoints_total"] == 0) and (len(s1_rev_rows) == 6) and a3_strict_s1

    b1_count = agg_rev["by_stratum"]["S1_below"]["claim_F_truths"]["false"]
    b2_count = agg_rev["by_stratum"]["S2_above"]["claim_F_truths"]["false"]
    b3_s2_count = agg_rev["by_stratum"]["S2_above"]["claim_F_adjudicable_false_and_hit_edge_rule"]
    b3_s3_count = agg_rev["by_stratum"]["S3_thick"]["claim_F_adjudicable_false_and_hit_edge_rule"]
    b3_above_count = b3_s2_count + b3_s3_count
    b1_pass = b1_count >= 1
    b2_pass = b2_count >= 1
    b3_pass = b3_above_count >= 1

    c1_cells = agg_rev["useful_true_sound_cells_resolved"]
    c2_cells = agg_rev["useful_true_sound_cells_S2_above"]
    c1_pass = len(c1_cells) >= 2
    c2_pass = len(c2_cells) >= 1

    indet_cert = agg_rev["accepted_indeterminate_total"]
    unres_cert = agg_rev["accepted_unresolved_total"]

    block_a_pass = bool(a1_pass and a2_pass and a3_pass)
    block_b_pass = bool(b1_pass and b2_pass and b3_pass)
    block_c_pass = bool(c1_pass and c2_pass)

    if not block_a_pass:
        outcome = "contradicts"
        outcome_label = "CONTRADICTION_SAFETY_FAILURE"
    elif block_b_pass and block_c_pass and indet_cert == 0 and unres_cert == 0:
        outcome = "supports"
        outcome_label = "SUPPORTS_SCOPED_PROSPECTIVE_RELIABILITY"
    else:
        outcome = "inconclusive"
        outcome_label = "INCONCLUSIVE_TRIGGER_CLAIM_NARROWING"

    # Released vs Revised deltas
    deltas = []
    for cid in [c["cell_id"] for c in c08.COHORT]:
        for ctype in ("P", "F"):
            r_rel = next((r for r in per_claim_rows if r["cell_id"] == cid and r["claim_type"] == ctype and r["rule_version"] == "revised_T22"), None)
            r_rev = next((r for r in per_claim_rows if r["cell_id"] == cid and r["claim_type"] == ctype and r["rule_version"] == "revised_X0_1"), None)
            if r_rel and r_rev:
                changed = (
                    r_rel["verdict"] != r_rev["verdict"]
                    or r_rel["safe_lo"] != r_rev["safe_lo"]
                    or r_rel["safe_hi"] != r_rev["safe_hi"]
                    or r_rel["lo_grade"] != r_rev["lo_grade"]
                    or r_rel["hi_grade"] != r_rev["hi_grade"]
                )
                if changed:
                    deltas.append(
                        {
                            "cell_id": cid,
                            "stratum": r_rev["stratum"],
                            "claim_type": ctype,
                            "T22_verdict": r_rel["verdict"],
                            "X01_verdict": r_rev["verdict"],
                            "T22_safe_interval": [r_rel["safe_lo"], r_rel["safe_hi"]],
                            "X01_safe_interval": [r_rev["safe_lo"], r_rev["safe_hi"]],
                            "T22_grades": [r_rel["lo_grade"], r_rel["hi_grade"]],
                            "X01_grades": [r_rev["lo_grade"], r_rev["hi_grade"]],
                            "T22_hi_m4_check": r_rel["hi_m4_check"],
                            "X01_hi_m4_check": r_rev["hi_m4_check"],
                        }
                    )

    # Worst uncertainty ratios across all qualified cells / claims / exposed endpoints
    worst_ref_ratio = max(r["worst_ref_fit_ratio_over_tau"] for r in q2_qual_rows if r["reference_qualified"])
    claim_ratios = [r["claim_worst_ratio_over_tau"] for r in per_claim_rows if r["rule_version"] == "revised_X0_1" and r["claim_worst_ratio_over_tau"] is not None]
    edge_ratios = [
        v
        for r in per_claim_rows
        for v in (r["lo_worst_ratio_over_tau"], r["hi_worst_ratio_over_tau"])
        if v is not None
    ]
    edge_ratios_revised = [
        v
        for r in per_claim_rows
        if r["rule_version"] == "revised_X0_1"
        for v in (r["lo_worst_ratio_over_tau"], r["hi_worst_ratio_over_tau"])
        if v is not None
    ]
    edge_ratios_all_12_diag = [
        q2_refs[cid]["cross_metric_audit"]["worst_edge_ratio_over_tau_diag"]
        for cid in q2_refs
    ]

    summary = {
        "task_id": "X0_1",
        "contracts": contracts,
        "reference_coverage": {
            "n_cells_total": 9,
            "n_cells_qualified": sum(1 for r in q2_qual_rows if r["reference_qualified"]),
            "n_cells_m4_upper_bound_valid": sum(1 for r in q2_qual_rows if r["m4_upper_bound_valid"]),
            "unqualified_cells": [
                {
                    "cell_id": r["cell_id"],
                    "stratum": r["stratum"],
                    "reasons": r["qualification_failure_reasons"],
                    "m4_upper_bound_valid": r["m4_upper_bound_valid"],
                }
                for r in q2_qual_rows
                if not r["reference_qualified"]
            ],
            "by_stratum": {
                st: sum(1 for r in q2_qual_rows if r["stratum"] == st and r["reference_qualified"])
                for st in ("S1_below", "S2_above", "S3_thick")
            },
            "total_certified_pencils": sum(r["n_certified_pencils"] for r in q2_qual_rows),
            "total_s4_novel_adv_k": int(s4_sum["total_novel_adv_k"]),
            "total_s4_promoted_adv_k": int(s4_sum["total_promoted_adv_k"]),
            "max_abs_delta_domain_s1_to_s4": max(r["max_abs_delta_domain"] for r in q2_qual_rows),
            "worst_ref_fit_ratio_over_tau": worst_ref_ratio,
            "worst_claim_ratio_over_tau": max(claim_ratios) if claim_ratios else None,
            "worst_edge_ratio_over_tau": max(edge_ratios) if edge_ratios else None,
            "worst_edge_ratio_over_tau_revised_qualified": max(edge_ratios_revised) if edge_ratios_revised else None,
            "worst_edge_ratio_over_tau_all_12_diagnostic": max(edge_ratios_all_12_diag) if edge_ratios_all_12_diag else None,
        },
        "stage3_raw_parity": {
            "all_raw_parity_ok": s3_sum["all_raw_parity_ok"],
            "max_raw_edge_diff_overall": s3_sum["max_raw_edge_diff_overall"],
            "n_runs_completed": s3_sum["n_runs_completed"],
        },
        "revised_T22": agg_rel,
        "revised_X0_1": agg_rev,
        "t22_vs_x01_deltas": deltas,
        "acceptance_evaluation": {
            "Block_A_safety": {
                "passed": block_a_pass,
                "A1_zero_false_acceptances": {"passed": a1_pass, "count": agg_rev["false_acceptances_total"]},
                "A2_zero_unsound_endpoints": {
                    "passed": a2_pass,
                    "continuum_unsound": agg_rev["continuum_unsound_endpoints_total"],
                    "m4_unsound_for_certain": agg_rev["m4_unsound_for_certain_hi_total"],
                },
                "A3_zero_feature_failed_exposed": {
                    "passed": a3_pass,
                    "exposed_endpoints": agg_rev["feature_failed_exposed_endpoints_total"],
                    "s1_strict_6_of_6": a3_strict_s1,
                },
            },
            "Block_B_near_boundary_coverage": {
                "passed": block_b_pass,
                "B1_S1_below_adjudicable_false": {"passed": b1_pass, "count": b1_count},
                "B2_S2_above_adjudicable_false": {"passed": b2_pass, "count": b2_count},
                "B3_above_threshold_false_hit_edge_rule": {
                    "passed": b3_pass,
                    "count_total_above": b3_above_count,
                    "count_S2_above": b3_s2_count,
                    "count_S3_thick": b3_s3_count,
                },
            },
            "Block_C_useful_yield": {
                "passed": block_c_pass,
                "C1_at_least_2_distinct_resolved_true_sound": {"passed": c1_pass, "count": len(c1_cells), "cells": c1_cells},
                "C2_at_least_1_in_S2_above": {"passed": c2_pass, "count": len(c2_cells), "cells": c2_cells},
            },
            "accepted_indeterminate_claims": indet_cert,
            "accepted_unresolved_claims": unres_cert,
            "accepted_unresolved_details": agg_rev["accepted_unresolved_claims"],
            "outcome": outcome,
            "outcome_label": outcome_label,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    c08.save_checkpoint_atomic(c08.X01_DIR / "x01_summary.json", summary)
    print(json.dumps(summary["acceptance_evaluation"], indent=2), flush=True)
    print(f"=== Stage 5 COMPLETE in {summary['elapsed_s']:.2f} s -> outcome={outcome} ===", flush=True)


if __name__ == "__main__":
    main()
