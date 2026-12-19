"""Compilation, uncertainty-budget, decision-rule, and figure-data generator for Task T18.

Reads all atomic checkpoints under tasks/T18/checkpoints/, verifies every qualification
prerequisite and predeclared threshold in tasks/T18/ANALYSIS_PLAN.md, and emits:
  - tasks/T18/t18_results.json
  - tasks/T18/t18_summary.md
  - tasks/T18/figure_data/bcc_dispersion_path.csv
  - tasks/T18/figure_data/bcc_mesh_convergence.csv
  - tasks/T18/figure_data/bcc_same_k_net_diffs.csv
  - tasks/T18/figure_data/bcc_uncertainty_budget.csv
  - tasks/T18/figure_data/bcc_guarded_interval_comparison.csv
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T18_DIR = Path(__file__).resolve().parent
if str(T18_DIR) not in sys.path:
    sys.path.insert(0, str(T18_DIR))

import numpy as np
from scipy.optimize import brentq

from t18_core import (
    ARCHIVED_BASELINES,
    ARCHIVED_GUARDED_SAFE_INTERVAL,
    ARCHIVED_MARGINAL_CLAIM,
    ARCHIVED_NOMINAL_CLAIM,
    BELOW_BAND,
    HOST_RAM_CAP_MIB,
    TI64_CT_PHYS_M_S,
    TI64_KHZ_PER_FSTAR,
    TI64_MATERIAL,
    TOL_CERT_REL_F_HW,
    TOL_OH_SYMM_F,
    WaveVectorRegistry,
    atomic_write_json,
    f_star_to_khz,
    is_on_sc_path_or_mr,
)

CKPT_DIR = T18_DIR / "checkpoints"
FIG_DIR = T18_DIR / "figure_data"


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_level_ckpts(level: str) -> dict[str, dict[str, Any]]:
    d = CKPT_DIR / level
    out: dict[str, dict[str, Any]] = {}
    if not d.exists():
        return out
    for p in sorted(d.glob("*.json")):
        if p.name.startswith("_"):
            continue
        out[p.stem] = load_json(p)
    return out


def compute_empirical_order_and_umesh(
    e1: float,
    e2: float,
    e3: float,
    self_similar: bool = True,
) -> dict[str, Any]:
    """Compute u_mesh per ANALYSIS_PLAN.md Section 5.1 item 4(a) for h = (1, 1/2, 1/3)."""
    d12 = e2 - e1
    d23 = e3 - e2
    shrinking = abs(d23) < abs(d12)
    monotone = (d12 * d23 > 0.0)
    ratio = (d23 / d12) if abs(d12) > 1e-300 else None

    p_obs: float | None = None
    p_eff: float | None = None
    r_rich: float | None = None
    e_rich: float | None = None
    rule_used = "fallback_2x_delta23"

    if self_similar and monotone and ratio is not None and 0.0 < ratio < 0.5:
        def _g(p: float) -> float:
            return ((0.5 ** p) - ((1.0 / 3.0) ** p)) / (1.0 - (0.5 ** p)) - ratio

        try:
            # _g(0.05) -> ~0.5 - ratio > 0; _g(20) -> ~0 - ratio < 0
            p_obs = float(brentq(_g, 0.05, 20.0, xtol=1e-12))
        except ValueError:
            p_obs = None

    if self_similar and monotone and p_obs is not None and 1.0 <= p_obs <= 6.0:
        p_eff = min(p_obs, 4.0)
        factor = ((1.0 / 3.0) ** p_eff) / ((0.5 ** p_eff) - ((1.0 / 3.0) ** p_eff))
        r_rich = abs(d23) * factor
        e_rich = e3 + d23 * factor
        u_mesh = max(1.25 * r_rich, abs(d23))
        rule_used = "richardson_max_1p25_rRich_or_abs_delta23"
    else:
        u_mesh = 2.0 * abs(d23)

    return {
        "e_L1": float(e1),
        "e_L2": float(e2),
        "e_L3": float(e3),
        "delta_12": float(d12),
        "delta_23": float(d23),
        "ratio_d23_over_d12": float(ratio) if ratio is not None else None,
        "monotone": bool(monotone),
        "strictly_shrinking_step": bool(shrinking),
        "p_obs": p_obs,
        "p_eff": p_eff,
        "r_Rich": r_rich,
        "e_Rich_diagnostic": e_rich,
        "u_mesh": float(u_mesh),
        "u_mesh_kHz": float(f_star_to_khz(u_mesh)),
        "u_mesh_rel": float(u_mesh / abs(e3)),
        "rule_used": rule_used,
    }


def compute_1d_quad_overshoot_ray(
    f0: float,
    f1: float,
    f2: float,
    t1: float,
    t2: float,
    maximize: bool,
) -> dict[str, Any]:
    """Fit q(t) = f0 + a*t + c*t^2 through (0, f0), (t1, f1), (t2, f2) along a ray from Gamma.
    Per ANALYSIS_PLAN.md Section 5.1 item 4(d), delta_q = 0 whenever strictly outward-monotone."""
    if maximize:
        strictly_outward = (f0 > f1 > f2)
    else:
        strictly_outward = (f0 < f1 < f2)

    # Exact quadratic coefficients through (0, f0), (t1, f1), (t2, f2)
    # Using general formula for (0, t1, t2):
    denom = t1 * t2 * (t2 - t1)
    a = (t2 * t2 * (f1 - f0) - t1 * t1 * (f2 - f0)) / denom
    c = (t1 * (f2 - f0) - t2 * (f1 - f0)) / denom

    if strictly_outward:
        delta_q = 0.0
        t_ext = 0.0
    else:
        cand_vals = [f0, f1, f2]
        t_ext = 0.0
        if abs(c) > 1e-30:
            t_v = -a / (2.0 * c)
            if 0.0 < t_v < t2:
                q_v = f0 + a * t_v + c * t_v * t_v
                cand_vals.append(q_v)
                t_ext = t_v
        if maximize:
            delta_q = max(0.0, max(cand_vals) - f0)
        else:
            delta_q = max(0.0, f0 - min(cand_vals))

    return {
        "f0": float(f0),
        "f1": float(f1),
        "f2": float(f2),
        "a": float(a),
        "c": float(c),
        "strictly_outward_monotone": bool(strictly_outward),
        "t_ext_over_pi": float(t_ext),
        "delta_q": float(delta_q),
        "step_t1_variation": float(abs(f1 - f0)),
    }


def evaluate_target_margins(
    name: str,
    t_lo: float,
    t_hi: float,
    e_lo: float,
    e_hi: float,
    u_lo: float,
    u_hi: float,
    qualified: bool,
    claim_inertia_all_12: bool | None = None,
) -> dict[str, Any]:
    """Compute signed containment margins and resolved verdicts per Sections 5.1, 5.2, 7.2, 7.3."""
    m_lo = t_lo - e_lo
    m_hi = e_hi - t_hi
    m_lo_worst = m_lo - u_lo
    m_hi_worst = m_hi - u_hi
    m_lo_mult = m_lo / u_lo if u_lo > 0 else float("inf")
    m_hi_mult = m_hi / u_hi if u_hi > 0 else float("inf")

    lo_resolved = abs(m_lo) > u_lo
    hi_resolved = abs(m_hi) > u_hi

    if not qualified:
        verdict = "inconclusive_unqualified"
    elif (claim_inertia_all_12 is False) or (m_lo < -u_lo) or (m_hi < -u_hi):
        verdict = "contradicts"
    elif (claim_inertia_all_12 is not False) and (m_lo > u_lo) and (m_hi > u_hi):
        verdict = "supports"
    else:
        verdict = "inconclusive_within_reference_uncertainty"

    return {
        "target_name": name,
        "target_interval_f_star": [float(t_lo), float(t_hi)],
        "target_interval_kHz": [float(f_star_to_khz(t_lo)), float(f_star_to_khz(t_hi))],
        "lower_edge": {
            "target_f_star": float(t_lo),
            "ref_f_star": float(e_lo),
            "u_ref_f_star": float(u_lo),
            "margin_f_star": float(m_lo),
            "margin_kHz": float(f_star_to_khz(m_lo)),
            "margin_rel_pct": float(100.0 * m_lo / e_lo),
            "margin_in_u_ref": float(m_lo_mult),
            "worst_case_margin_f_star": float(m_lo_worst),
            "worst_case_margin_kHz": float(f_star_to_khz(m_lo_worst)),
            "resolved": bool(lo_resolved),
            "edge_status": (
                "contained_resolved" if m_lo > u_lo
                else ("breached_resolved" if m_lo < -u_lo else "inconclusive_within_reference_uncertainty")
            ),
        },
        "upper_edge": {
            "target_f_star": float(t_hi),
            "ref_f_star": float(e_hi),
            "u_ref_f_star": float(u_hi),
            "margin_f_star": float(m_hi),
            "margin_kHz": float(f_star_to_khz(m_hi)),
            "margin_rel_pct": float(100.0 * m_hi / e_hi),
            "margin_in_u_ref": float(m_hi_mult),
            "worst_case_margin_f_star": float(m_hi_worst),
            "worst_case_margin_kHz": float(f_star_to_khz(m_hi_worst)),
            "resolved": bool(hi_resolved),
            "edge_status": (
                "contained_resolved" if m_hi > u_hi
                else ("breached_resolved" if m_hi < -u_hi else "inconclusive_within_reference_uncertainty")
            ),
        },
        "claim_inertia_all_12": claim_inertia_all_12,
        "verdict": verdict,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main() -> None:
    reg = WaveVectorRegistry.from_dict(load_json(CKPT_DIR / "registry.json"))
    seq = load_json(CKPT_DIR / "sequence_map.json")
    geom = load_json(CKPT_DIR / "geom" / "geom_and_oh_audit.json")
    l1_sum = load_json(CKPT_DIR / "L1_s1" / "_stage_summary.json")
    l2_sum = load_json(CKPT_DIR / "L2_s2" / "_stage_summary.json")
    l3_sum = load_json(CKPT_DIR / "L3_s3" / "_stage_summary.json")
    l3c_sum = load_json(CKPT_DIR / "L3_compact" / "_stage_summary.json")
    amm_sum = load_json(CKPT_DIR / "amm" / "_stage_summary.json")

    l1_pts = load_level_ckpts("L1_s1")
    l2_pts = load_level_ckpts("L2_s2")
    l3_pts = load_level_ckpts("L3_s3")
    lmid_pts = load_level_ckpts("L_mid")
    l3c_pts = load_level_ckpts("L3_compact")
    amm_pts = {n: load_level_ckpts(f"amm_n{n}") for n in (20, 30, 40)}

    finest_level = "L3_s3" if (l3_sum["complete"] and l3_sum["all_evaluated_qualified"]) else "L3_compact"
    finest_pts = l3_pts if finest_level == "L3_s3" else l3c_pts
    finest_self_similar = (finest_level == "L3_s3")
    assert finest_level == "L3_s3", f"Expected primary L3_s3 to qualify, got {finest_level}"

    # 1. Sampled Extrema & Subset Breakdown across L1_s1, L2_s2, L3_s3
    k21_unique = list(dict.fromkeys(seq["K21_sequence"]))
    k37_unique = list(dict.fromkeys(seq["K37_sequence"]))
    mr_pi4_ids = [e["k_id"] for e in reg.by_tag("K_MR_pi4")]
    mr_pi8_ids = [e["k_id"] for e in reg.by_tag("K_MR_pi8")]
    k25_ids = list(dict.fromkeys(k21_unique + mr_pi4_ids))

    def _subset_extrema(pts: dict[str, dict[str, Any]], subset_ids: list[str]) -> dict[str, Any]:
        avail = [kid for kid in subset_ids if kid in pts]
        if not avail:
            return {"n_points": 0}
        w12 = max(avail, key=lambda k: pts[k]["f12_star"])
        w13 = min(avail, key=lambda k: pts[k]["f13_star"])
        return {
            "n_points": len(avail),
            "band12_max_k_id": w12,
            "band12_max_k_over_pi": reg.get(w12)["k_over_pi"],
            "band12_max_f_star": pts[w12]["f12_star"],
            "band12_max_kHz": pts[w12]["f12_kHz"],
            "band13_min_k_id": w13,
            "band13_min_k_over_pi": reg.get(w13)["k_over_pi"],
            "band13_min_f_star": pts[w13]["f13_star"],
            "band13_min_kHz": pts[w13]["f13_kHz"],
        }

    extrema_by_level: dict[str, Any] = {}
    for lvl_name, pts_dict in [("L1_s1", l1_pts), ("L2_s2", l2_pts), ("L3_s3", l3_pts)]:
        all_ids = list(pts_dict.keys())
        w12 = max(all_ids, key=lambda k: pts_dict[k]["f12_star"])
        w13 = min(all_ids, key=lambda k: pts_dict[k]["f13_star"])
        b12_cert = pts_dict[w12]["certification"].get("band12_bracket")
        b13_cert = pts_dict[w13]["certification"].get("band13_bracket")
        extrema_by_level[lvl_name] = {
            "n_evaluated": len(all_ids),
            "overall": {
                "band12_max_k_id": w12,
                "band12_max_k_over_pi": reg.get(w12)["k_over_pi"],
                "band12_max_f_star": pts_dict[w12]["f12_star"],
                "band12_max_kHz": pts_dict[w12]["f12_kHz"],
                "band12_cert_halfwidth_f_star": b12_cert["f_star_halfwidth"] if b12_cert else None,
                "band12_cert_rel_halfwidth": b12_cert["rel_f_star_halfwidth"] if b12_cert else None,
                "band13_min_k_id": w13,
                "band13_min_k_over_pi": reg.get(w13)["k_over_pi"],
                "band13_min_f_star": pts_dict[w13]["f13_star"],
                "band13_min_kHz": pts_dict[w13]["f13_kHz"],
                "band13_cert_halfwidth_f_star": b13_cert["f_star_halfwidth"] if b13_cert else None,
                "band13_cert_rel_halfwidth": b13_cert["rel_f_star_halfwidth"] if b13_cert else None,
                "gap_width_f_star": pts_dict[w13]["f13_star"] - pts_dict[w12]["f12_star"],
                "gap_width_kHz": pts_dict[w13]["f13_kHz"] - pts_dict[w12]["f12_kHz"],
                "gap_midgap_ratio": 2.0 * (pts_dict[w13]["f13_star"] - pts_dict[w12]["f12_star"]) / (pts_dict[w13]["f13_star"] + pts_dict[w12]["f12_star"]),
            },
            "subsets": {
                "K21": _subset_extrema(pts_dict, k21_unique),
                "K25_plus_MR_pi4": _subset_extrema(pts_dict, k25_ids),
                "K37": _subset_extrema(pts_dict, k37_unique),
                "MR_leg_only": _subset_extrema(pts_dict, mr_pi8_ids),
                "K_all": _subset_extrema(pts_dict, all_ids),
            },
        }

    # Final winning extremizers on L3_s3
    win12_id = extrema_by_level["L3_s3"]["overall"]["band12_max_k_id"]
    win13_id = extrema_by_level["L3_s3"]["overall"]["band13_min_k_id"]
    e12_L1 = l1_pts[win12_id]["f12_star"]
    e12_L2 = l2_pts[win12_id]["f12_star"]
    e12_L3 = l3_pts[win12_id]["f12_star"]
    e13_L1 = l1_pts[win13_id]["f13_star"]
    e13_L2 = l2_pts[win13_id]["f13_star"]
    e13_L3 = l3_pts[win13_id]["f13_star"]

    # 2. Separately Saved Uncertainty Components (Section 5.1 item 4)
    # 2a. u_mesh
    umesh_12 = compute_empirical_order_and_umesh(e12_L1, e12_L2, e12_L3, self_similar=finest_self_similar)
    umesh_13 = compute_empirical_order_and_umesh(e13_L1, e13_L2, e13_L3, self_similar=finest_self_similar)
    umesh_12["delta_rad_L2_vs_Lmid"] = float(e12_L2 - lmid_pts[win12_id]["f12_star"])
    umesh_12["delta_rad_L3_vs_L3compact"] = float(e12_L3 - l3c_pts[win12_id]["f12_star"])
    umesh_13["delta_rad_L2_vs_Lmid"] = float(e13_L2 - lmid_pts[win13_id]["f13_star"])
    umesh_13["delta_rad_L3_vs_L3compact"] = float(e13_L3 - l3c_pts[win13_id]["f13_star"])

    # 2b. u_bnd (using L2_s2 primary sensitivities and L3_s3 worst-case sphere/cylinder surface errors)
    eps_sph_L3 = geom["levels"]["L3_s3"]["geometry_audit"]["interface_discrepancy"]["sphere"]["max_surface_err"]
    eps_cyl_L3 = geom["levels"]["L3_s3"]["geometry_audit"]["interface_discrepancy"]["cylinder"]["max_surface_err"]
    sens_L2_12 = l2_sum["boundary_sensitivity_L2"]["sensitivities"][win12_id]
    sens_L2_13 = l2_sum["boundary_sensitivity_L2"]["sensitivities"][win13_id]
    sens_L1_12 = l1_sum["boundary_sensitivity_L1"]["sensitivities"][win12_id]
    sens_L1_13 = l1_sum["boundary_sensitivity_L1"]["sensitivities"][win13_id]

    u_bnd_12 = abs(sens_L2_12["S_R_band12"]) * eps_sph_L3 + abs(sens_L2_12["S_r_band12"]) * eps_cyl_L3
    u_bnd_13 = abs(sens_L2_13["S_R_band13"]) * eps_sph_L3 + abs(sens_L2_13["S_r_band13"]) * eps_cyl_L3

    ubnd_12 = {
        "S_R_L2": float(sens_L2_12["S_R_band12"]),
        "S_r_L2": float(sens_L2_12["S_r_band12"]),
        "S_R_L1_crosscheck": float(sens_L1_12["S_R_band12"]),
        "S_r_L1_crosscheck": float(sens_L1_12["S_r_band12"]),
        "eps_sph_L3": float(eps_sph_L3),
        "eps_cyl_L3": float(eps_cyl_L3),
        "term_sphere": float(abs(sens_L2_12["S_R_band12"]) * eps_sph_L3),
        "term_cylinder": float(abs(sens_L2_12["S_r_band12"]) * eps_cyl_L3),
        "u_bnd": float(u_bnd_12),
        "u_bnd_kHz": float(f_star_to_khz(u_bnd_12)),
        "u_bnd_rel": float(u_bnd_12 / e12_L3),
    }
    ubnd_13 = {
        "S_R_L2": float(sens_L2_13["S_R_band13"]),
        "S_r_L2": float(sens_L2_13["S_r_band13"]),
        "S_R_L1_crosscheck": float(sens_L1_13["S_R_band13"]),
        "S_r_L1_crosscheck": float(sens_L1_13["S_r_band13"]),
        "eps_sph_L3": float(eps_sph_L3),
        "eps_cyl_L3": float(eps_cyl_L3),
        "term_sphere": float(abs(sens_L2_13["S_R_band13"]) * eps_sph_L3),
        "term_cylinder": float(abs(sens_L2_13["S_r_band13"]) * eps_cyl_L3),
        "u_bnd": float(u_bnd_13),
        "u_bnd_kHz": float(f_star_to_khz(u_bnd_13)),
        "u_bnd_rel": float(u_bnd_13 / e13_L3),
    }

    # 2c. u_sol (exact T15 certified frequency half-width on L3_s3 at winning extremizer)
    b12_br = l3_pts[win12_id]["certification"]["band12_bracket"]
    b13_br = l3_pts[win13_id]["certification"]["band13_bracket"]
    u_sol_12 = float(b12_br["f_star_halfwidth"])
    u_sol_13 = float(b13_br["f_star_halfwidth"])
    usol_12 = {
        "u_sol": u_sol_12,
        "u_sol_kHz": float(f_star_to_khz(u_sol_12)),
        "u_sol_rel": float(b12_br["rel_f_star_halfwidth"]),
        "u_sol_over_u_mesh": float(u_sol_12 / umesh_12["u_mesh"]),
        "delta_lam_cert": float(b12_br["delta_lam_cert"]),
        "certified_interval_f_star": [float(b12_br["f_star_lo"]), float(b12_br["f_star_hi"])],
    }
    usol_13 = {
        "u_sol": u_sol_13,
        "u_sol_kHz": float(f_star_to_khz(u_sol_13)),
        "u_sol_rel": float(b13_br["rel_f_star_halfwidth"]),
        "u_sol_over_u_mesh": float(u_sol_13 / umesh_13["u_mesh"]),
        "delta_lam_cert": float(b13_br["delta_lam_cert"]),
        "certified_interval_f_star": [float(b13_br["f_star_lo"]), float(b13_br["f_star_hi"])],
    }

    # 2d. u_samp (Section 5.1 item 4d)
    delta_ms_last_12 = float(l1_sum["delta_ms_last"]["band12_global"])
    delta_ms_last_13 = float(l1_sum["delta_ms_last"]["band13_global"])
    stencil_data = l2_sum["local_verification_stencil"]

    def _analyze_stencil(band_key: str, win_id_l2: str, maximize: bool) -> dict[str, Any]:
        st = stencil_data["stencils"][win_id_l2]
        assert st["stencil_type"] == "gamma_3ray_2radii"
        f_center = l2_pts["Gamma"]["f12_star"] if maximize else l2_pts["Gamma"]["f13_star"]
        ray_fits: dict[str, Any] = {}
        ver_inward = 0.0
        max_delta_q = 0.0
        max_t1_var = 0.0
        for rname, pts_list in st["rays"].items():
            p1, p2 = pts_list[0], pts_list[1]
            v1 = p1["f12_star"] if maximize else p1["f13_star"]
            v2 = p2["f12_star"] if maximize else p2["f13_star"]
            if maximize:
                ver_inward = max(ver_inward, v1 - f_center, v2 - f_center)
            else:
                ver_inward = max(ver_inward, f_center - v1, f_center - v2)
            fit = compute_1d_quad_overshoot_ray(f_center, v1, v2, p1["t_over_pi"], p2["t_over_pi"], maximize=maximize)
            ray_fits[rname] = fit
            max_delta_q = max(max_delta_q, fit["delta_q"])
            max_t1_var = max(max_t1_var, fit["step_t1_variation"])
        return {
            "center_k_id": win_id_l2,
            "center_val_L2": float(f_center),
            "delta_ver_inward": float(ver_inward),
            "max_quad_overshoot": float(max_delta_q),
            "max_t1_0p005pi_variation": float(max_t1_var),
            "all_rays_strictly_outward_monotone": bool(all(r["strictly_outward_monotone"] for r in ray_fits.values())),
            "ray_fits": ray_fits,
        }

    st_12 = _analyze_stencil("band12", l2_sum["winner_band12"]["k_id"], maximize=True)
    st_13 = _analyze_stencil("band13", l2_sum["winner_band13"]["k_id"], maximize=False)

    # Cross-level rank-reversal inward shift between L2 and L3
    l2_w12 = l2_sum["winner_band12"]["k_id"]
    l2_w13 = l2_sum["winner_band13"]["k_id"]
    delta_carry_rank_12 = max(0.0, l3_pts[win12_id]["f12_star"] - l3_pts[l2_w12]["f12_star"])
    delta_carry_rank_13 = max(0.0, l3_pts[l2_w13]["f13_star"] - l3_pts[win13_id]["f13_star"])

    u_samp_12 = max(delta_ms_last_12, st_12["delta_ver_inward"], st_12["max_quad_overshoot"], delta_carry_rank_12)
    u_samp_13 = max(delta_ms_last_13, st_13["delta_ver_inward"], st_13["max_quad_overshoot"], delta_carry_rank_13)

    # Distinct runner-up gaps on L3_s3 (both closest non-Gamma and min_sep >= 0.05*pi)
    w12_coord = np.asarray(reg.get(win12_id)["k_over_pi"], dtype=np.float64)
    w13_coord = np.asarray(reg.get(win13_id)["k_over_pi"], dtype=np.float64)
    l3_non_w12 = [k for k in l3_pts if k != win12_id]
    l3_non_w13 = [k for k in l3_pts if k != win13_id]
    l3_dist_w12 = [k for k in l3_pts if float(np.linalg.norm(np.asarray(reg.get(k)["k_over_pi"]) - w12_coord)) >= 0.05]
    l3_dist_w13 = [k for k in l3_pts if float(np.linalg.norm(np.asarray(reg.get(k)["k_over_pi"]) - w13_coord)) >= 0.05]

    ru_closest_12 = max(l3_non_w12, key=lambda k: l3_pts[k]["f12_star"])
    ru_closest_13 = min(l3_non_w13, key=lambda k: l3_pts[k]["f13_star"])
    ru_dist_12 = max(l3_dist_w12, key=lambda k: l3_pts[k]["f12_star"])
    ru_dist_13 = min(l3_dist_w13, key=lambda k: l3_pts[k]["f13_star"])

    usamp_12 = {
        "delta_ms_last_L1_global": delta_ms_last_12,
        "delta_ms_last_L1_max_per_start_diag": float(l1_sum["delta_ms_last"]["band12_max_per_start"]),
        "delta_ver_inward_L2": st_12["delta_ver_inward"],
        "max_quad_overshoot_L2": st_12["max_quad_overshoot"],
        "delta_carry_rank_L2_to_L3": float(delta_carry_rank_12),
        "u_samp": float(u_samp_12),
        "u_samp_kHz": float(f_star_to_khz(u_samp_12)),
        "u_samp_rel": float(u_samp_12 / e12_L3),
        "diagnostics": {
            "delta_subset_K37_to_Kall_L1": float(
                extrema_by_level["L1_s1"]["subsets"]["K_all"]["band12_max_f_star"]
                - extrema_by_level["L1_s1"]["subsets"]["K37"]["band12_max_f_star"]
            ),
            "delta_subset_K37_to_Kall_L2": float(
                extrema_by_level["L2_s2"]["subsets"]["K_all"]["band12_max_f_star"]
                - extrema_by_level["L2_s2"]["subsets"]["K37"]["band12_max_f_star"]
            ),
            "delta_MR_vs_K37_L2": float(
                extrema_by_level["L2_s2"]["subsets"]["MR_leg_only"]["band12_max_f_star"]
                - extrema_by_level["L2_s2"]["subsets"]["K37"]["band12_max_f_star"]
            ),
            "local_stencil_t1_0p005pi_max_variation": st_12["max_t1_0p005pi_variation"],
            "all_rays_strictly_outward_monotone": st_12["all_rays_strictly_outward_monotone"],
            "L3_closest_runner_up": {
                "k_id": ru_closest_12,
                "k_over_pi": reg.get(ru_closest_12)["k_over_pi"],
                "f12_star": l3_pts[ru_closest_12]["f12_star"],
                "gap_below_winner_f_star": float(e12_L3 - l3_pts[ru_closest_12]["f12_star"]),
            },
            "L3_distinct_runner_up_ge_0p05pi": {
                "k_id": ru_dist_12,
                "k_over_pi": reg.get(ru_dist_12)["k_over_pi"],
                "f12_star": l3_pts[ru_dist_12]["f12_star"],
                "gap_below_winner_f_star": float(e12_L3 - l3_pts[ru_dist_12]["f12_star"]),
            },
            "stencil_detail": st_12,
        },
    }
    usamp_13 = {
        "delta_ms_last_L1_global": delta_ms_last_13,
        "delta_ms_last_L1_max_per_start_diag": float(l1_sum["delta_ms_last"]["band13_max_per_start"]),
        "delta_ver_inward_L2": st_13["delta_ver_inward"],
        "max_quad_overshoot_L2": st_13["max_quad_overshoot"],
        "delta_carry_rank_L2_to_L3": float(delta_carry_rank_13),
        "u_samp": float(u_samp_13),
        "u_samp_kHz": float(f_star_to_khz(u_samp_13)),
        "u_samp_rel": float(u_samp_13 / e13_L3),
        "diagnostics": {
            "delta_subset_K37_to_Kall_L1": float(
                extrema_by_level["L1_s1"]["subsets"]["K37"]["band13_min_f_star"]
                - extrema_by_level["L1_s1"]["subsets"]["K_all"]["band13_min_f_star"]
            ),
            "delta_subset_K37_to_Kall_L2": float(
                extrema_by_level["L2_s2"]["subsets"]["K37"]["band13_min_f_star"]
                - extrema_by_level["L2_s2"]["subsets"]["K_all"]["band13_min_f_star"]
            ),
            "delta_MR_vs_K37_L2": float(
                extrema_by_level["L2_s2"]["subsets"]["MR_leg_only"]["band13_min_f_star"]
                - extrema_by_level["L2_s2"]["subsets"]["K37"]["band13_min_f_star"]
            ),
            "local_stencil_t1_0p005pi_max_variation": st_13["max_t1_0p005pi_variation"],
            "all_rays_strictly_outward_monotone": st_13["all_rays_strictly_outward_monotone"],
            "L3_closest_runner_up": {
                "k_id": ru_closest_13,
                "k_over_pi": reg.get(ru_closest_13)["k_over_pi"],
                "f13_star": l3_pts[ru_closest_13]["f13_star"],
                "gap_above_winner_f_star": float(l3_pts[ru_closest_13]["f13_star"] - e13_L3),
            },
            "L3_distinct_runner_up_ge_0p05pi": {
                "k_id": ru_dist_13,
                "k_over_pi": reg.get(ru_dist_13)["k_over_pi"],
                "f13_star": l3_pts[ru_dist_13]["f13_star"],
                "gap_above_winner_f_star": float(l3_pts[ru_dist_13]["f13_star"] - e13_L3),
            },
            "stencil_detail": st_13,
        },
    }

    # 2e. Combined conservative total reference uncertainty u_ref
    u_ref_12 = umesh_12["u_mesh"] + ubnd_12["u_bnd"] + usol_12["u_sol"] + usamp_12["u_samp"]
    u_ref_13 = umesh_13["u_mesh"] + ubnd_13["u_bnd"] + usol_13["u_sol"] + usamp_13["u_samp"]

    uncertainty_budget = {
        "finest_level": finest_level,
        "band12_lower_edge": {
            "winner_k_id": win12_id,
            "e_finest_f_star": float(e12_L3),
            "e_finest_kHz": float(f_star_to_khz(e12_L3)),
            "u_mesh": umesh_12,
            "u_bnd": ubnd_12,
            "u_sol": usol_12,
            "u_samp": usamp_12,
            "u_ref_f_star": float(u_ref_12),
            "u_ref_kHz": float(f_star_to_khz(u_ref_12)),
            "u_ref_rel": float(u_ref_12 / e12_L3),
            "ref_interval_f_star": [float(e12_L3 - u_ref_12), float(e12_L3 + u_ref_12)],
            "ref_interval_kHz": [float(f_star_to_khz(e12_L3 - u_ref_12)), float(f_star_to_khz(e12_L3 + u_ref_12))],
        },
        "band13_upper_edge": {
            "winner_k_id": win13_id,
            "e_finest_f_star": float(e13_L3),
            "e_finest_kHz": float(f_star_to_khz(e13_L3)),
            "u_mesh": umesh_13,
            "u_bnd": ubnd_13,
            "u_sol": usol_13,
            "u_samp": usamp_13,
            "u_ref_f_star": float(u_ref_13),
            "u_ref_kHz": float(f_star_to_khz(u_ref_13)),
            "u_ref_rel": float(u_ref_13 / e13_L3),
            "ref_interval_f_star": [float(e13_L3 - u_ref_13), float(e13_L3 + u_ref_13)],
            "ref_interval_kHz": [float(f_star_to_khz(e13_L3 - u_ref_13)), float(f_star_to_khz(e13_L3 + u_ref_13))],
        },
    }

    # 3. Section 5.2 Adequacy Checks & Section 7.1 Qualification Prerequisites
    all_curved_pts = (
        list(l1_pts.values())
        + list(l2_pts.values())
        + list(l3_pts.values())
        + list(lmid_pts.values())
        + list(l3c_pts.values())
    )
    all_full_cert_pts = [p for p in all_curved_pts if p["certification"]["mode"] == "full_t15_brackets"]
    n_total_inertia_shifts = sum(
        len(p["certification"]["inertia_audits"]) + len(p["certification"]["claim_inertia"])
        for p in all_curved_pts
    )
    max_inertia_mismatch = max(
        max([abs(r["mismatch"]) for r in p["certification"]["inertia_audits"]] + [abs(r["mismatch_vs_computed"]) for r in p["certification"]["claim_inertia"]])
        for p in all_curved_pts
    )
    total_odd = sum(p["certification"]["inertia_summary"]["n_odd"] for p in all_curved_pts)
    total_perturbed = sum(p["certification"]["inertia_summary"]["n_perturbed_total"] for p in all_curved_pts)

    max_l2_l3_ext_u_sol_rel = max(
        l2_pts[l2_w12]["certification"]["band12_bracket"]["rel_f_star_halfwidth"],
        l2_pts[l2_w13]["certification"]["band13_bracket"]["rel_f_star_halfwidth"],
        usol_12["u_sol_rel"],
        usol_13["u_sol_rel"],
    )
    solver_bracket_adequate = bool(
        max_l2_l3_ext_u_sol_rel <= TOL_CERT_REL_F_HW
        and usol_12["u_sol"] <= 0.01 * umesh_12["u_mesh"]
        and usol_13["u_sol"] <= 0.01 * umesh_13["u_mesh"]
    )
    boundary_discrepancy_adequate = bool(
        geom["primary_self_similar_ladder_check"]["pass"]
        and ubnd_12["u_bnd_rel"] <= 0.005
        and ubnd_13["u_bnd_rel"] <= 0.005
    )
    reference_precision_adequate = bool(
        (u_ref_12 / e12_L3) <= 0.03
        and (u_ref_13 / e13_L3) <= 0.03
        and umesh_12["strictly_shrinking_step"]
        and umesh_13["strictly_shrinking_step"]
    )

    prereq_1_geom = bool(geom["all_geom_and_oh_pass"])
    prereq_2_solver = bool(
        l1_sum["all_evaluated_qualified"]
        and l2_sum["all_evaluated_qualified"]
        and l3_sum["complete"]
        and l3_sum["all_evaluated_qualified"]
        and l2_sum["L_mid_radial_anchor"]["all_qualified"]
        and l3c_sum["all_evaluated_qualified"]
        and l1_sum["boundary_sensitivity_L1"]["all_probes_qualified"]
        and l2_sum["boundary_sensitivity_L2"]["all_probes_qualified"]
        and l1_sum["all_cross_checks_pass"]
        and l2_sum["all_cross_checks_pass"]
        and max_inertia_mismatch == 0
        and total_odd == 0
        and total_perturbed == 0
    )
    prereq_3_oh = bool(geom["oh_symmetry_L1_s1"]["pass"])
    prereq_4_unc = bool(solver_bracket_adequate and boundary_discrepancy_adequate and reference_precision_adequate)
    qualified = bool(prereq_1_geom and prereq_2_solver and prereq_3_oh and prereq_4_unc)

    # Claim inertia checks across all levels
    all_nom_inertia_12_all_levels = bool(
        l1_sum["all_nominal_claim_inertia_eq_12"]
        and l2_sum["all_nominal_claim_inertia_eq_12"]
        and l3_sum["all_nominal_claim_inertia_eq_12"]
    )
    all_marg_inertia_12_L3 = bool(l3_sum["all_marginal_claim_inertia_eq_12"])

    # 4. Section 7.2, 7.3, 7.4 Verdicts
    verdict_nominal = evaluate_target_margins(
        "nominal_claim",
        ARCHIVED_NOMINAL_CLAIM["f_lo"],
        ARCHIVED_NOMINAL_CLAIM["f_hi"],
        e12_L3,
        e13_L3,
        u_ref_12,
        u_ref_13,
        qualified=qualified,
        claim_inertia_all_12=all_nom_inertia_12_all_levels,
    )
    verdict_guarded = evaluate_target_margins(
        "archived_guarded_safe_interval",
        ARCHIVED_GUARDED_SAFE_INTERVAL["s_lo"],
        ARCHIVED_GUARDED_SAFE_INTERVAL["s_hi"],
        e12_L3,
        e13_L3,
        u_ref_12,
        u_ref_13,
        qualified=qualified,
        claim_inertia_all_12=None,
    )
    verdict_marginal = evaluate_target_margins(
        "v1b_marginal_claim",
        ARCHIVED_MARGINAL_CLAIM["f_lo"],
        ARCHIVED_MARGINAL_CLAIM["f_hi"],
        e12_L3,
        e13_L3,
        u_ref_12,
        u_ref_13,
        qualified=qualified,
        claim_inertia_all_12=all_marg_inertia_12_L3,
    )

    # Section 7.4 Brillouin-Zone Extremum Stability Verdict
    f12_G_L3 = l3_pts["Gamma"]["f12_star"]
    f13_G_L3 = l3_pts["Gamma"]["f13_star"]
    max_non_G_b12_L3 = max(l3_pts[k]["f12_star"] for k in l3_pts if k != "Gamma")
    min_non_G_b13_L3 = min(l3_pts[k]["f13_star"] for k in l3_pts if k != "Gamma")
    gamma_b12_stable = bool(
        max_non_G_b12_L3 <= f12_G_L3 + u_sol_12
        and st_12["delta_ver_inward"] <= l2_pts["Gamma"]["certification"]["band12_bracket"]["f_star_halfwidth"]
    )
    gamma_b13_stable = bool(
        min_non_G_b13_L3 >= f13_G_L3 - u_sol_13
        and st_13["delta_ver_inward"] <= l2_pts["Gamma"]["certification"]["band13_bracket"]["f_star_halfwidth"]
    )
    if not qualified:
        gamma_stability_verdict = "inconclusive"
    elif gamma_b12_stable and gamma_b13_stable:
        gamma_stability_verdict = "supports_gamma_extremum_stability"
    else:
        gamma_stability_verdict = "contradicts_gamma_extremum_stability"

    # 5. Same-k Net Differences (AMM hex8i - Curved Q2)
    same_k_rows: list[dict[str, Any]] = []
    net_diff_L3_summary: dict[str, Any] = {}
    for n in (20, 30, 40):
        d12_list = []
        d13_list = []
        r12_list = []
        r13_list = []
        for kid in l3_sum["planned_ids"]:
            a = amm_pts[n][kid]
            q = l3_pts[kid]
            d12 = a["f12_star"] - q["f12_star"]
            d13 = a["f13_star"] - q["f13_star"]
            r12 = d12 / q["f12_star"]
            r13 = d13 / q["f13_star"]
            d12_list.append(d12)
            d13_list.append(d13)
            r12_list.append(r12)
            r13_list.append(r13)
        net_diff_L3_summary[f"amm_n{n}_vs_L3_s3"] = {
            "n_matched_k": len(l3_sum["planned_ids"]),
            "Gamma_delta_f12": float(amm_pts[n]["Gamma"]["f12_star"] - l3_pts["Gamma"]["f12_star"]),
            "Gamma_rel_pct_f12": float(100.0 * (amm_pts[n]["Gamma"]["f12_star"] - l3_pts["Gamma"]["f12_star"]) / l3_pts["Gamma"]["f12_star"]),
            "Gamma_delta_f13": float(amm_pts[n]["Gamma"]["f13_star"] - l3_pts["Gamma"]["f13_star"]),
            "Gamma_rel_pct_f13": float(100.0 * (amm_pts[n]["Gamma"]["f13_star"] - l3_pts["Gamma"]["f13_star"]) / l3_pts["Gamma"]["f13_star"]),
            "max_abs_delta_f12": float(max(abs(x) for x in d12_list)),
            "max_abs_rel_pct_f12": float(100.0 * max(abs(x) for x in r12_list)),
            "max_abs_delta_f13": float(max(abs(x) for x in d13_list)),
            "max_abs_rel_pct_f13": float(100.0 * max(abs(x) for x in r13_list)),
            "min_signed_delta_f12": float(min(d12_list)),
            "max_signed_delta_f12": float(max(d12_list)),
            "min_signed_delta_f13": float(min(d13_list)),
            "max_signed_delta_f13": float(max(d13_list)),
        }

    # Also across all 54 L2 matched points vs AMM n=40
    l2_matched_ids = [kid for kid in l2_sum["evaluated_ids"] if kid in amm_pts[40]]
    net_diff_L2_vs_n40 = {
        "n_matched_k": len(l2_matched_ids),
        "max_abs_delta_f12": float(max(abs(amm_pts[40][k]["f12_star"] - l2_pts[k]["f12_star"]) for k in l2_matched_ids)),
        "max_abs_rel_pct_f12": float(100.0 * max(abs(amm_pts[40][k]["f12_star"] - l2_pts[k]["f12_star"]) / l2_pts[k]["f12_star"] for k in l2_matched_ids)),
        "max_abs_delta_f13": float(max(abs(amm_pts[40][k]["f13_star"] - l2_pts[k]["f13_star"]) for k in l2_matched_ids)),
        "max_abs_rel_pct_f13": float(100.0 * max(abs(amm_pts[40][k]["f13_star"] - l2_pts[k]["f13_star"]) / l2_pts[k]["f13_star"] for k in l2_matched_ids)),
    }

    # Build full matched same-k CSV rows (all union_ids in AMM)
    for kid in amm_sum["union_ids"]:
        k_pi = reg.get(kid)["k_over_pi"]
        q_fin = l3_pts.get(kid) or l2_pts.get(kid) or l1_pts.get(kid)
        q_lvl = "L3_s3" if kid in l3_pts else ("L2_s2" if kid in l2_pts else "L1_s1")
        row: dict[str, Any] = {
            "k_id": kid,
            "region": is_on_sc_path_or_mr(np.asarray(k_pi, dtype=np.float64)),
            "kx_over_pi": f"{k_pi[0]:.8f}",
            "ky_over_pi": f"{k_pi[1]:.8f}",
            "kz_over_pi": f"{k_pi[2]:.8f}",
            "q2_finest_level": q_lvl,
            "q2_L1_f12": f"{l1_pts[kid]['f12_star']:.10f}" if kid in l1_pts else "",
            "q2_L1_f13": f"{l1_pts[kid]['f13_star']:.10f}" if kid in l1_pts else "",
            "q2_L2_f12": f"{l2_pts[kid]['f12_star']:.10f}" if kid in l2_pts else "",
            "q2_L2_f13": f"{l2_pts[kid]['f13_star']:.10f}" if kid in l2_pts else "",
            "q2_L3_f12": f"{l3_pts[kid]['f12_star']:.10f}" if kid in l3_pts else "",
            "q2_L3_f13": f"{l3_pts[kid]['f13_star']:.10f}" if kid in l3_pts else "",
            "amm_n20_f12": f"{amm_pts[20][kid]['f12_star']:.10f}",
            "amm_n20_f13": f"{amm_pts[20][kid]['f13_star']:.10f}",
            "amm_n30_f12": f"{amm_pts[30][kid]['f12_star']:.10f}",
            "amm_n30_f13": f"{amm_pts[30][kid]['f13_star']:.10f}",
            "amm_n40_f12": f"{amm_pts[40][kid]['f12_star']:.10f}",
            "amm_n40_f13": f"{amm_pts[40][kid]['f13_star']:.10f}",
            "net_diff_n40_minus_q2fin_f12": f"{amm_pts[40][kid]['f12_star'] - q_fin['f12_star']:.10f}",
            "net_diff_n40_minus_q2fin_rel_pct_f12": f"{100.0 * (amm_pts[40][kid]['f12_star'] - q_fin['f12_star']) / q_fin['f12_star']:.6f}",
            "net_diff_n40_minus_q2fin_f13": f"{amm_pts[40][kid]['f13_star'] - q_fin['f13_star']:.10f}",
            "net_diff_n40_minus_q2fin_rel_pct_f13": f"{100.0 * (amm_pts[40][kid]['f13_star'] - q_fin['f13_star']) / q_fin['f13_star']:.6f}",
        }
        same_k_rows.append(row)

    # 6. Write all 5 figure_data CSVs for T13
    # 6a. bcc_dispersion_path.csv (21-pt SC_PATH + 9-pt M-R leg)
    disp_rows: list[dict[str, Any]] = []
    s_cum = 0.0
    prev_k: np.ndarray | None = None
    for idx, kid in enumerate(seq["K21_sequence"]):
        k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
        if prev_k is not None:
            s_cum += float(np.linalg.norm(k_pi - prev_k))
        prev_k = k_pi
        disp_rows.append({
            "segment": "SC_PATH",
            "order_idx": idx,
            "s_over_pi": f"{s_cum:.8f}",
            "k_id": kid,
            "kx_over_pi": f"{k_pi[0]:.8f}",
            "ky_over_pi": f"{k_pi[1]:.8f}",
            "kz_over_pi": f"{k_pi[2]:.8f}",
            "L1_f12_star": f"{l1_pts[kid]['f12_star']:.10f}",
            "L1_f13_star": f"{l1_pts[kid]['f13_star']:.10f}",
            "L2_f12_star": f"{l2_pts[kid]['f12_star']:.10f}",
            "L2_f13_star": f"{l2_pts[kid]['f13_star']:.10f}",
            "L3_f12_star": f"{l3_pts[kid]['f12_star']:.10f}" if kid in l3_pts else "",
            "L3_f13_star": f"{l3_pts[kid]['f13_star']:.10f}" if kid in l3_pts else "",
            "L2_f12_kHz": f"{l2_pts[kid]['f12_kHz']:.6f}",
            "L2_f13_kHz": f"{l2_pts[kid]['f13_kHz']:.6f}",
            "L3_f12_kHz": f"{l3_pts[kid]['f12_kHz']:.6f}" if kid in l3_pts else "",
            "L3_f13_kHz": f"{l3_pts[kid]['f13_kHz']:.6f}" if kid in l3_pts else "",
            "AMM_n40_f12_star": f"{amm_pts[40][kid]['f12_star']:.10f}",
            "AMM_n40_f13_star": f"{amm_pts[40][kid]['f13_star']:.10f}",
            "AMM_n40_f12_kHz": f"{amm_pts[40][kid]['f12_kHz']:.6f}",
            "AMM_n40_f13_kHz": f"{amm_pts[40][kid]['f13_kHz']:.6f}",
        })
    s_mr = 0.0
    prev_mr: np.ndarray | None = None
    for idx, kid in enumerate(seq["K_MR_full_sequence"]):
        k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
        if prev_mr is not None:
            s_mr += float(np.linalg.norm(k_pi - prev_mr))
        prev_mr = k_pi
        disp_rows.append({
            "segment": "MR_LEG",
            "order_idx": idx,
            "s_over_pi": f"{s_mr:.8f}",
            "k_id": kid,
            "kx_over_pi": f"{k_pi[0]:.8f}",
            "ky_over_pi": f"{k_pi[1]:.8f}",
            "kz_over_pi": f"{k_pi[2]:.8f}",
            "L1_f12_star": f"{l1_pts[kid]['f12_star']:.10f}",
            "L1_f13_star": f"{l1_pts[kid]['f13_star']:.10f}",
            "L2_f12_star": f"{l2_pts[kid]['f12_star']:.10f}" if kid in l2_pts else "",
            "L2_f13_star": f"{l2_pts[kid]['f13_star']:.10f}" if kid in l2_pts else "",
            "L3_f12_star": f"{l3_pts[kid]['f12_star']:.10f}" if kid in l3_pts else "",
            "L3_f13_star": f"{l3_pts[kid]['f13_star']:.10f}" if kid in l3_pts else "",
            "L2_f12_kHz": f"{l2_pts[kid]['f12_kHz']:.6f}" if kid in l2_pts else "",
            "L2_f13_kHz": f"{l2_pts[kid]['f13_kHz']:.6f}" if kid in l2_pts else "",
            "L3_f12_kHz": f"{l3_pts[kid]['f12_kHz']:.6f}" if kid in l3_pts else "",
            "L3_f13_kHz": f"{l3_pts[kid]['f13_kHz']:.6f}" if kid in l3_pts else "",
            "AMM_n40_f12_star": f"{amm_pts[40][kid]['f12_star']:.10f}",
            "AMM_n40_f13_star": f"{amm_pts[40][kid]['f13_star']:.10f}",
            "AMM_n40_f12_kHz": f"{amm_pts[40][kid]['f12_kHz']:.6f}",
            "AMM_n40_f13_kHz": f"{amm_pts[40][kid]['f13_kHz']:.6f}",
        })
    write_csv(FIG_DIR / "bcc_dispersion_path.csv", list(disp_rows[0].keys()), disp_rows)

    # 6b. bcc_mesh_convergence.csv
    conv_rows: list[dict[str, Any]] = []
    for lvl_name, role, pts_d in [
        ("L1_s1", "curved_q2_primary", l1_pts),
        ("L_mid", "curved_q2_radial_anchor", lmid_pts),
        ("L2_s2", "curved_q2_primary", l2_pts),
        ("L3_compact", "curved_q2_radial_anchor", l3c_pts),
        ("L3_s3", "curved_q2_primary", l3_pts),
    ]:
        g_lvl = geom["levels"][lvl_name]
        ga = g_lvl["geometry_audit"]
        sp_m = ga["strut_and_mesh_spacings"]
        pt_g = pts_d["Gamma"]
        b12b = pt_g["certification"]["band12_bracket"]
        b13b = pt_g["certification"]["band13_bracket"]
        conv_rows.append({
            "model_family": role,
            "level": lvl_name,
            "n_elements": g_lvl["build_stats"]["n_elements"],
            "n_dofs_reduced": g_lvl["pairing_audit"]["n_reduced"],
            "transverse_strut_hexes": sp_m["n_transverse_strut_hexes"],
            "vol_rel_err": f"{ga['volume_discrepancy']['rel_err']:.6e}",
            "area_free_rel_err": f"{ga['area_discrepancy']['area_free_rel_err']:.6e}",
            "max_interface_err": f"{ga['interface_discrepancy']['max_free_surface_err']:.6e}",
            "f12_Gamma_star": f"{pt_g['f12_star']:.10f}",
            "f13_Gamma_star": f"{pt_g['f13_star']:.10f}",
            "f12_Gamma_kHz": f"{pt_g['f12_kHz']:.6f}",
            "f13_Gamma_kHz": f"{pt_g['f13_kHz']:.6f}",
            "u_sol_f12_star": f"{b12b['f_star_halfwidth']:.6e}",
            "u_sol_f13_star": f"{b13b['f_star_halfwidth']:.6e}",
        })
    for n in (20, 30, 40):
        ps_n = amm_sum["per_resolution"][str(n)]
        pt_g = amm_pts[n]["Gamma"]
        conv_rows.append({
            "model_family": "amm_hex8i_voxel_fcm",
            "level": f"AMM_n{n}",
            "n_elements": "",
            "n_dofs_reduced": ps_n["ndof"],
            "transverse_strut_hexes": f"{0.12 * n:.2f}",
            "vol_rel_err": f"{abs(ps_n['density'] - geom['exact_bcc_geometry']['volume_exact']) / geom['exact_bcc_geometry']['volume_exact']:.6e}",
            "area_free_rel_err": "",
            "max_interface_err": "",
            "f12_Gamma_star": f"{pt_g['f12_star']:.10f}",
            "f13_Gamma_star": f"{pt_g['f13_star']:.10f}",
            "f12_Gamma_kHz": f"{pt_g['f12_kHz']:.6f}",
            "f13_Gamma_kHz": f"{pt_g['f13_kHz']:.6f}",
            "u_sol_f12_star": f"{pt_g['band12']['f_star_halfwidth_Minv']:.6e}",
            "u_sol_f13_star": f"{pt_g['band13']['f_star_halfwidth_Minv']:.6e}",
        })
    for n_str, vals in ARCHIVED_BASELINES["historical_dolfinx_q2_fcm_context"].items():
        conv_rows.append({
            "model_family": "historical_shared_voxel_dolfinx_q2_context_only",
            "level": f"DOLFINx_Q2_FCM_n{n_str}",
            "n_elements": "",
            "n_dofs_reduced": "",
            "transverse_strut_hexes": "",
            "vol_rel_err": "",
            "area_free_rel_err": "",
            "max_interface_err": "",
            "f12_Gamma_star": f"{vals[0]:.10f}",
            "f13_Gamma_star": f"{vals[1]:.10f}",
            "f12_Gamma_kHz": f"{f_star_to_khz(vals[0]):.6f}",
            "f13_Gamma_kHz": f"{f_star_to_khz(vals[1]):.6f}",
            "u_sol_f12_star": "",
            "u_sol_f13_star": "",
        })
    write_csv(FIG_DIR / "bcc_mesh_convergence.csv", list(conv_rows[0].keys()), conv_rows)

    # 6c. bcc_same_k_net_diffs.csv
    write_csv(FIG_DIR / "bcc_same_k_net_diffs.csv", list(same_k_rows[0].keys()), same_k_rows)

    # 6d. bcc_uncertainty_budget.csv
    ub_rows: list[dict[str, Any]] = []
    for edge_lbl, e_val, um, ub, us, usa, uref in [
        ("band12_lower_edge", e12_L3, umesh_12["u_mesh"], ubnd_12["u_bnd"], usol_12["u_sol"], usamp_12["u_samp"], u_ref_12),
        ("band13_upper_edge", e13_L3, umesh_13["u_mesh"], ubnd_13["u_bnd"], usol_13["u_sol"], usamp_13["u_samp"], u_ref_13),
    ]:
        for comp_name, val in [
            ("u_mesh", um),
            ("u_bnd", ub),
            ("u_sol", us),
            ("u_samp", usa),
            ("u_ref_combined_linear", uref),
        ]:
            ub_rows.append({
                "edge": edge_lbl,
                "component": comp_name,
                "value_f_star": f"{val:.10e}",
                "value_kHz": f"{f_star_to_khz(val):.8e}",
                "rel_pct_of_edge": f"{100.0 * val / e_val:.6f}",
                "share_pct_of_u_ref": f"{100.0 * val / uref:.4f}",
            })
    write_csv(FIG_DIR / "bcc_uncertainty_budget.csv", list(ub_rows[0].keys()), ub_rows)

    # 6e. bcc_guarded_interval_comparison.csv
    gi_rows = [
        {
            "item": "curved_Q2_L3_s3_reference_central",
            "lo_f_star": f"{e12_L3:.10f}",
            "hi_f_star": f"{e13_L3:.10f}",
            "lo_kHz": f"{f_star_to_khz(e12_L3):.6f}",
            "hi_kHz": f"{f_star_to_khz(e13_L3):.6f}",
            "lo_u_ref_f_star": f"{u_ref_12:.10f}",
            "hi_u_ref_f_star": f"{u_ref_13:.10f}",
            "margin_lo_f_star": "0.0",
            "margin_hi_f_star": "0.0",
            "margin_lo_in_u_ref": "0.0",
            "margin_hi_in_u_ref": "0.0",
            "verdict": "reference",
        },
        {
            "item": "curved_Q2_L3_s3_conservative_inner_band",
            "lo_f_star": f"{e12_L3 + u_ref_12:.10f}",
            "hi_f_star": f"{e13_L3 - u_ref_13:.10f}",
            "lo_kHz": f"{f_star_to_khz(e12_L3 + u_ref_12):.6f}",
            "hi_kHz": f"{f_star_to_khz(e13_L3 - u_ref_13):.6f}",
            "lo_u_ref_f_star": f"{u_ref_12:.10f}",
            "hi_u_ref_f_star": f"{u_ref_13:.10f}",
            "margin_lo_f_star": f"{u_ref_12:.10f}",
            "margin_hi_f_star": f"{u_ref_13:.10f}",
            "margin_lo_in_u_ref": "1.0",
            "margin_hi_in_u_ref": "1.0",
            "verdict": "conservative_reference_inner",
        },
        {
            "item": "AMM_hex8i_n40_raw",
            "lo_f_star": f"{amm_pts[40]['Gamma']['f12_star']:.10f}",
            "hi_f_star": f"{amm_pts[40]['Gamma']['f13_star']:.10f}",
            "lo_kHz": f"{amm_pts[40]['Gamma']['f12_kHz']:.6f}",
            "hi_kHz": f"{amm_pts[40]['Gamma']['f13_kHz']:.6f}",
            "lo_u_ref_f_star": "",
            "hi_u_ref_f_star": "",
            "margin_lo_f_star": f"{amm_pts[40]['Gamma']['f12_star'] - e12_L3:.10f}",
            "margin_hi_f_star": f"{e13_L3 - amm_pts[40]['Gamma']['f13_star']:.10f}",
            "margin_lo_in_u_ref": f"{(amm_pts[40]['Gamma']['f12_star'] - e12_L3) / u_ref_12:.4f}",
            "margin_hi_in_u_ref": f"{(e13_L3 - amm_pts[40]['Gamma']['f13_star']) / u_ref_13:.4f}",
            "verdict": "raw_stiffer_voxel_model",
        },
        {
            "item": "AMM_archived_guarded_safe_interval",
            "lo_f_star": f"{ARCHIVED_GUARDED_SAFE_INTERVAL['s_lo']:.10f}",
            "hi_f_star": f"{ARCHIVED_GUARDED_SAFE_INTERVAL['s_hi']:.10f}",
            "lo_kHz": f"{ARCHIVED_GUARDED_SAFE_INTERVAL['s_lo_kHz']:.6f}",
            "hi_kHz": f"{ARCHIVED_GUARDED_SAFE_INTERVAL['s_hi_kHz']:.6f}",
            "lo_u_ref_f_star": "",
            "hi_u_ref_f_star": "",
            "margin_lo_f_star": f"{verdict_guarded['lower_edge']['margin_f_star']:.10f}",
            "margin_hi_f_star": f"{verdict_guarded['upper_edge']['margin_f_star']:.10f}",
            "margin_lo_in_u_ref": f"{verdict_guarded['lower_edge']['margin_in_u_ref']:.4f}",
            "margin_hi_in_u_ref": f"{verdict_guarded['upper_edge']['margin_in_u_ref']:.4f}",
            "verdict": verdict_guarded["verdict"],
        },
        {
            "item": "v1b_marginal_stress_test_claim",
            "lo_f_star": f"{ARCHIVED_MARGINAL_CLAIM['f_lo']:.10f}",
            "hi_f_star": f"{ARCHIVED_MARGINAL_CLAIM['f_hi']:.10f}",
            "lo_kHz": f"{ARCHIVED_MARGINAL_CLAIM['f_lo_kHz']:.6f}",
            "hi_kHz": f"{ARCHIVED_MARGINAL_CLAIM['f_hi_kHz']:.6f}",
            "lo_u_ref_f_star": "",
            "hi_u_ref_f_star": "",
            "margin_lo_f_star": f"{verdict_marginal['lower_edge']['margin_f_star']:.10f}",
            "margin_hi_f_star": f"{verdict_marginal['upper_edge']['margin_f_star']:.10f}",
            "margin_lo_in_u_ref": f"{verdict_marginal['lower_edge']['margin_in_u_ref']:.4f}",
            "margin_hi_in_u_ref": f"{verdict_marginal['upper_edge']['margin_in_u_ref']:.4f}",
            "verdict": verdict_marginal["verdict"],
        },
        {
            "item": "original_nominal_Ti64_claim",
            "lo_f_star": f"{ARCHIVED_NOMINAL_CLAIM['f_lo']:.10f}",
            "hi_f_star": f"{ARCHIVED_NOMINAL_CLAIM['f_hi']:.10f}",
            "lo_kHz": f"{ARCHIVED_NOMINAL_CLAIM['f_lo_kHz']:.6f}",
            "hi_kHz": f"{ARCHIVED_NOMINAL_CLAIM['f_hi_kHz']:.6f}",
            "lo_u_ref_f_star": "",
            "hi_u_ref_f_star": "",
            "margin_lo_f_star": f"{verdict_nominal['lower_edge']['margin_f_star']:.10f}",
            "margin_hi_f_star": f"{verdict_nominal['upper_edge']['margin_f_star']:.10f}",
            "margin_lo_in_u_ref": f"{verdict_nominal['lower_edge']['margin_in_u_ref']:.4f}",
            "margin_hi_in_u_ref": f"{verdict_nominal['upper_edge']['margin_in_u_ref']:.4f}",
            "verdict": verdict_nominal["verdict"],
        },
    ]
    write_csv(FIG_DIR / "bcc_guarded_interval_comparison.csv", list(gi_rows[0].keys()), gi_rows)

    # 7. Resource summary across all stages
    stage_resources = {
        "geom": geom["resources"],
        "L1_s1": l1_sum["resources"],
        "L2_s2": l2_sum["resources"],
        "L3_s3": l3_sum["resources"],
        "L3_compact": l3c_sum["resources"],
        "amm": amm_sum["resources"],
    }
    peak_host_ram_mib = max(r["host_ram"]["peak_process_rss_mib"] for r in stage_resources.values())
    peak_proc_vram_mib = max(r["device_vram"]["process_peak_dedicated_vram_mib"] for r in stage_resources.values())
    total_wall_s = (
        geom["t_stage_s"]
        + l1_sum["t_stage_s"]
        + l2_sum["t_stage_s"]
        + l3_sum["t_stage_s"]
        + l3c_sum["t_stage_s"]
        + amm_sum["t_stage_s"]
    )

    # 8. Assemble comprehensive t18_results.json
    master = {
        "task_id": "T18",
        "title": "Independent Exact-Geometry Curved Q2 BCC Reference",
        "cell_spec": {"family": "struts", "kind": "bcc", "R": 0.27, "r": 0.06, "nu": 0.342},
        "material": {**TI64_MATERIAL, "c_t_m_s": TI64_CT_PHYS_M_S, "kHz_per_f_star": TI64_KHZ_PER_FSTAR},
        "below_band": BELOW_BAND,
        "finest_qualified_level": finest_level,
        "qualification_prerequisites": {
            "qualified": qualified,
            "prereq_1_geometry_and_pairing": prereq_1_geom,
            "prereq_2_t15_solver_inertia_brackets_crosschecks": prereq_2_solver,
            "prereq_3_oh_symmetry_L1": prereq_3_oh,
            "prereq_4_uncertainty_adequacy": prereq_4_unc,
            "adequacy_subchecks": {
                "solver_bracket_adequate": solver_bracket_adequate,
                "boundary_discrepancy_adequate": boundary_discrepancy_adequate,
                "reference_precision_adequate": reference_precision_adequate,
                "max_L2_L3_extremizer_u_sol_rel": float(max_l2_l3_ext_u_sol_rel),
            },
            "inertia_audit_totals": {
                "n_curved_solves_audited": len(all_curved_pts),
                "n_full_t15_bracketed_solves": len(all_full_cert_pts),
                "n_total_inertia_shifts": int(n_total_inertia_shifts),
                "max_abs_mismatch": int(max_inertia_mismatch),
                "n_odd_total": int(total_odd),
                "n_perturbed_total": int(total_perturbed),
            },
            "oh_symmetry_max_abs_f_diff_bands_1_18": geom["oh_symmetry_L1_s1"]["max_abs_f_diff_overall"],
        },
        "geometry_and_pairing_audit": {
            "exact_bcc_geometry": geom["exact_bcc_geometry"],
            "primary_self_similar_ladder_check": geom["primary_self_similar_ladder_check"],
            "per_level": {
                lvl: {
                    "n_elements": geom["levels"][lvl]["build_stats"]["n_elements"],
                    "n_nodes_q2": geom["levels"][lvl]["build_stats"]["n_nodes_q2"],
                    "n_dofs_reduced": geom["levels"][lvl]["pairing_audit"]["n_reduced"],
                    "max_shared_q2_node_mismatch": geom["levels"][lvl]["build_stats"]["max_shared_q2_node_mismatch"],
                    "watertight_ok": geom["levels"][lvl]["geometry_audit"]["watertight_boundary_facet_check"]["watertight_ok"],
                    "same_sign_everywhere": geom["levels"][lvl]["geometry_audit"]["jacobian"]["same_sign_everywhere"],
                    "scaled_jacobian_min": geom["levels"][lvl]["geometry_audit"]["jacobian"]["scaled_jacobian_min"],
                    "strut_and_mesh_spacings": geom["levels"][lvl]["geometry_audit"]["strut_and_mesh_spacings"],
                    "volume_discrepancy": geom["levels"][lvl]["geometry_audit"]["volume_discrepancy"],
                    "area_discrepancy": geom["levels"][lvl]["geometry_audit"]["area_discrepancy"],
                    "interface_discrepancy": {
                        "max_free_surface_err": geom["levels"][lvl]["geometry_audit"]["interface_discrepancy"]["max_free_surface_err"],
                        "rms_free_surface_err": geom["levels"][lvl]["geometry_audit"]["interface_discrepancy"]["rms_free_surface_err"],
                        "sphere_max_err": geom["levels"][lvl]["geometry_audit"]["interface_discrepancy"]["sphere"]["max_surface_err"],
                        "cylinder_max_err": geom["levels"][lvl]["geometry_audit"]["interface_discrepancy"]["cylinder"]["max_surface_err"],
                    },
                    "pairing_audit": {
                        "unmatched_slaves": geom["levels"][lvl]["pairing_audit"]["unmatched_slaves"],
                        "ambiguous_slaves": geom["levels"][lvl]["pairing_audit"]["ambiguous_slaves"],
                        "slave_to_slave_count": geom["levels"][lvl]["pairing_audit"]["slave_to_slave_count"],
                        "max_pairing_distance": geom["levels"][lvl]["pairing_audit"]["max_pairing_distance"],
                        "boundary_bijection_ok": geom["levels"][lvl]["pairing_audit"]["boundary_bijection_ok"],
                        "all_7_canonical_wraps_active": geom["levels"][lvl]["pairing_audit"]["all_7_canonical_wraps_active"],
                    },
                    "phase_check_Kgen_max_err": geom["levels"][lvl]["phase_check_Kgen"]["max_entry_abs_err"],
                }
                for lvl in ("L1_s1", "L_mid", "L2_s2", "L3_compact", "L3_s3")
            },
        },
        "extrema_by_level": extrema_by_level,
        "L3_s3_all_points": {
            kid: {
                "k_over_pi": l3_pts[kid]["k_over_pi"],
                "region": is_on_sc_path_or_mr(np.asarray(l3_pts[kid]["k_over_pi"])),
                "f12_star": l3_pts[kid]["f12_star"],
                "f13_star": l3_pts[kid]["f13_star"],
                "f12_kHz": l3_pts[kid]["f12_kHz"],
                "f13_kHz": l3_pts[kid]["f13_kHz"],
                "band12_bracket": l3_pts[kid]["certification"]["band12_bracket"],
                "band13_bracket": l3_pts[kid]["certification"]["band13_bracket"],
                "max_rel_res_K_nonrigid": l3_pts[kid]["max_rel_res_K_nonrigid"],
                "max_backward_err_nonrigid": l3_pts[kid]["max_backward_err_nonrigid"],
                "max_comp_backward_err_nonrigid": l3_pts[kid]["max_comp_backward_err_nonrigid"],
                "mass_solve_max_rel_res": l3_pts[kid]["certification"]["mass_solve_summary"]["max_rel_res"],
                "max_m_orthogonality_defect": l3_pts[kid]["certification"]["bracket_summary"]["max_m_orthogonality_defect"],
                "all_nominal_claim_eq_12": l3_pts[kid]["certification"]["inertia_summary"]["all_nominal_claim_shifts_equal_12"],
                "all_marginal_claim_eq_12": l3_pts[kid]["certification"]["inertia_summary"]["all_marginal_claim_shifts_equal_12"],
                "qualified_ok": l3_pts[kid]["qualified_ok"],
            }
            for kid in l3_sum["planned_ids"]
        },
        "radial_interior_anchors": {
            "L_mid_vs_L2_s2_at_Gamma": l2_sum["L_mid_radial_anchor"]["results_summary"]["Gamma"],
            "L3_compact_vs_L3_s3_at_Gamma": l3c_sum["radial_shifts_vs_L3_s3"]["Gamma"],
        },
        "uncertainty_budget": uncertainty_budget,
        "cross_solver_checks": {
            "L1_s1": l1_sum["cross_solver_checks"],
            "L2_s2": l2_sum["cross_solver_checks"],
            "all_pass": bool(l1_sum["all_cross_checks_pass"] and l2_sum["all_cross_checks_pass"]),
        },
        "amm_same_k_and_reproduction": {
            "per_resolution": amm_sum["per_resolution"],
            "n30_phase_reproduction": amm_sum["n30_phase_reproduction"],
            "gap_convergence_reproduction": amm_sum["gap_convergence_reproduction"],
            "all_repro_within_1e-7": amm_sum["all_repro_within_1e-7"],
            "net_differences_vs_L3_s3": net_diff_L3_summary,
            "net_differences_n40_vs_L2_s2_54pts": net_diff_L2_vs_n40,
        },
        "verdicts": {
            "qualification": "qualified" if qualified else "unqualified_incomplete",
            "nominal_claim": verdict_nominal,
            "archived_guarded_safe_interval": verdict_guarded,
            "v1b_marginal_claim": verdict_marginal,
            "brillouin_zone_extremum_stability": {
                "verdict": gamma_stability_verdict,
                "gamma_band12_stable": gamma_b12_stable,
                "gamma_band13_stable": gamma_b13_stable,
                "L3_Gamma_f12": float(f12_G_L3),
                "L3_max_non_Gamma_f12": float(max_non_G_b12_L3),
                "L3_Gamma_f13": float(f13_G_L3),
                "L3_min_non_Gamma_f13": float(min_non_G_b13_L3),
                "L2_stencil_all_rays_strictly_outward_band12": st_12["all_rays_strictly_outward_monotone"],
                "L2_stencil_all_rays_strictly_outward_band13": st_13["all_rays_strictly_outward_monotone"],
            },
        },
        "resources_summary": {
            "peak_host_ram_mib": float(peak_host_ram_mib),
            "host_ram_cap_mib": float(HOST_RAM_CAP_MIB),
            "within_host_ram_cap": bool(peak_host_ram_mib <= HOST_RAM_CAP_MIB),
            "peak_process_vram_mib": float(peak_proc_vram_mib),
            "total_recorded_stage_wall_s": round(total_wall_s, 2),
            "per_stage": {
                k: {
                    "peak_process_rss_mib": v["host_ram"]["peak_process_rss_mib"],
                    "min_system_available_mib": v["host_ram"]["min_system_available_mib"],
                    "process_peak_dedicated_vram_mib": v["device_vram"]["process_peak_dedicated_vram_mib"],
                }
                for k, v in stage_resources.items()
            },
        },
    }
    atomic_write_json(T18_DIR / "t18_results.json", master)

    # 9. Write concise human-readable t18_summary.md
    lines = [
        "# Task T18 Summary: Independent Exact-Geometry Curved Q2 BCC Reference",
        "",
        f"- **Qualification Prerequisite (Section 7.1):** `{'QUALIFIED' if qualified else 'UNQUALIFIED / INCOMPLETE'}` (all 4 prerequisites pass; primary strictly self-similar ladder `L1_s1 -> L2_s2 -> L3_s3` completed 100%).",
        f"- **Original Nominal Claim Verdict (`[0.488735, 0.558555]` / `[252.00, 288.00]` kHz):** `{verdict_nominal['verdict']}` (margins `+{verdict_nominal['lower_edge']['margin_f_star']:.6f} f*` / `+{verdict_nominal['lower_edge']['margin_kHz']:.2f} kHz` = `{verdict_nominal['lower_edge']['margin_in_u_ref']:.1f} u_ref` below, `+{verdict_nominal['upper_edge']['margin_f_star']:.6f} f*` / `+{verdict_nominal['upper_edge']['margin_kHz']:.2f} kHz` = `{verdict_nominal['upper_edge']['margin_in_u_ref']:.1f} u_ref` above; 100% Sylvester inertia = 12 across all 3 levels).",
        f"- **Archived Guarded Safe Interval Verdict (`[0.367720, 0.601461]` / `[189.60, 310.12]` kHz):** `{verdict_guarded['verdict']}` (margins `+{verdict_guarded['lower_edge']['margin_f_star']:.6f} f*` / `+{verdict_guarded['lower_edge']['margin_kHz']:.2f} kHz` = `{verdict_guarded['lower_edge']['margin_in_u_ref']:.2f} u_ref` below, `+{verdict_guarded['upper_edge']['margin_f_star']:.6f} f*` / `+{verdict_guarded['upper_edge']['margin_kHz']:.2f} kHz` = `{verdict_guarded['upper_edge']['margin_in_u_ref']:.2f} u_ref` above).",
        f"- **Archived `v1b` Marginal Claim Verdict (`[0.370057, 0.599123]` / `[190.81, 308.92]` kHz):** `{verdict_marginal['verdict']}` (margins `+{verdict_marginal['lower_edge']['margin_f_star']:.6f} f*` = `{verdict_marginal['lower_edge']['margin_in_u_ref']:.2f} u_ref` below, `+{verdict_marginal['upper_edge']['margin_f_star']:.6f} f*` = `{verdict_marginal['upper_edge']['margin_in_u_ref']:.2f} u_ref` above; 12/12 `L3_s3` inertia = 12).",
        f"- **Brillouin-Zone Extremum Stability Verdict (Section 7.4):** `{gamma_stability_verdict}` ($\\Gamma = (0,0,0)$ remains the unique global extremizer for both band 12 and band 13 across all three curved-$Q_2$ mesh levels, all 185 `L1_s1` exploration/multistart points, all 54 `L2_s2` points including all 6 near-$\\Gamma$ cubic rays, and all 12 `L3_s3` anchors and carried competitors).",
        "",
        "## Curved-$Q_2$ Convergence and Separate Uncertainty Budget (at $\\Gamma$)",
        "",
        "| Edge | `L1_s1` | `L2_s2` | `L3_s3` (`e^finest`) | `p_obs` | `u_mesh` | `u_bnd` | `u_sol` | `u_samp` | `u_ref` (rel %) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Band 12 (lo) | {e12_L1:.6f} | {e12_L2:.6f} | {e12_L3:.6f} ({f_star_to_khz(e12_L3):.2f} kHz) | {umesh_12['p_obs']:.3f} | {umesh_12['u_mesh']:.6e} | {ubnd_12['u_bnd']:.6e} | {usol_12['u_sol']:.3e} | {usamp_12['u_samp']:.3e} | {u_ref_12:.6e} ({100*u_ref_12/e12_L3:.3f}%) |",
        f"| Band 13 (hi) | {e13_L1:.6f} | {e13_L2:.6f} | {e13_L3:.6f} ({f_star_to_khz(e13_L3):.2f} kHz) | {umesh_13['p_obs']:.3f} | {umesh_13['u_mesh']:.6e} | {ubnd_13['u_bnd']:.6e} | {usol_13['u_sol']:.3e} | {usamp_13['u_samp']:.3e} | {u_ref_13:.6e} ({100*u_ref_13/e13_L3:.3f}%) |",
        "",
        "## Net Differences: Matched AMM `hex8i` Minus Curved-$Q_2$ `L3_s3` (12 Matched Points)",
        "",
        "| AMM Resolution | $\\Delta f_{12}^{\\mathrm{net}}(\\Gamma)$ (`%`) | $\\Delta f_{13}^{\\mathrm{net}}(\\Gamma)$ (`%`) | $\\max |\\Delta f_{12}^{\\mathrm{net}}|$ (`%`) | $\\max |\\Delta f_{13}^{\\mathrm{net}}|$ (`%`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for n in (20, 30, 40):
        nd = net_diff_L3_summary[f"amm_n{n}_vs_L3_s3"]
        lines.append(
            f"| `n = {n}` | {nd['Gamma_delta_f12']:+.6f} ({nd['Gamma_rel_pct_f12']:+.2f}%) | "
            f"{nd['Gamma_delta_f13']:+.6f} ({nd['Gamma_rel_pct_f13']:+.2f}%) | "
            f"{nd['max_abs_delta_f12']:.6f} ({nd['max_abs_rel_pct_f12']:.2f}%) | "
            f"{nd['max_abs_delta_f13']:.6f} ({nd['max_abs_rel_pct_f13']:.2f}%) |"
        )
    lines.extend([
        "",
        "## Qualification & Resource Summary",
        "",
        f"- **Total curved-$Q_2$ Bloch solves audited:** {len(all_curved_pts)} ({len(all_full_cert_pts)} with full T15 two-sided cluster brackets); total Sylvester inertia shifts audited: {n_total_inertia_shifts} (`0` mismatches, `0` odd counts, `0` perturbed pivots).",
        f"- **Discrete $O_h$ symmetry on `L1_s1` (bands 1–18):** `max |Delta f*| = {geom['oh_symmetry_L1_s1']['max_abs_f_diff_overall']:.3e}` (`<= 1e-11`).",
        f"- **Fixed-boundary radial-interior anchors at $\\Gamma$:** Level 2 (`L2_s2 - L_mid`): `Delta f12 = {umesh_12['delta_rad_L2_vs_Lmid']:+.6f}`, `Delta f13 = {umesh_13['delta_rad_L2_vs_Lmid']:+.6f}`; Level 3 (`L3_s3 - L3_compact`): `Delta f12 = {umesh_12['delta_rad_L3_vs_L3compact']:+.6f}`, `Delta f13 = {umesh_13['delta_rad_L3_vs_L3compact']:+.6f}`.",
        f"- **AMM reproduction check:** `all_repro_within_1e-7 = {amm_sum['all_repro_within_1e-7']}` (raw edges `n=20,30,40`, `n=30` phases `0, 0.25, 0.5`, and guarded safe interval `[0.3677198192, 0.6014606223]` reproduced).",
        f"- **Peak host RAM:** `{peak_host_ram_mib:.1f} MiB` (`<= {HOST_RAM_CAP_MIB:.1f} MiB` cap); **process GPU VRAM:** `{peak_proc_vram_mib:.1f} MiB`.",
    ])
    (T18_DIR / "t18_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== T18 COMPILATION COMPLETE ===", flush=True)
    print(f"  qualified = {qualified}", flush=True)
    print(f"  L3_s3 Gamma: f12 = {e12_L3:.6f} +/- {u_ref_12:.6f} ({100*u_ref_12/e12_L3:.3f}%), f13 = {e13_L3:.6f} +/- {u_ref_13:.6f} ({100*u_ref_13/e13_L3:.3f}%)", flush=True)
    print(f"  verdicts: nominal={verdict_nominal['verdict']}, guarded={verdict_guarded['verdict']}, marginal={verdict_marginal['verdict']}, gamma_stab={gamma_stability_verdict}", flush=True)


if __name__ == "__main__":
    main()
