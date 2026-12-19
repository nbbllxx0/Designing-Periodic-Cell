"""Compile all Task T07 confirmatory results, evaluate Section 7 decision rules,
generate modal_fields/manifest.json (for T19), figure_data/ CSVs (for T13),
t07_results.json, and FOR_WRITER.md (strictly adhering to house rules).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T07_DIR = Path(__file__).resolve().parent
WORK_DIR = T07_DIR.parent.parent
for _p in (T07_DIR, T07_DIR.parent / "T01", T07_DIR.parent / "T15", T07_DIR.parent / "T16"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from scipy.optimize import brentq

from t07_core import (
    ARCHIVED_BASELINES,
    ARCHIVED_CLAIM,
    HOST_RAM_CAP_MIB,
    MESH_LEVELS,
    PA12_CT_PHYS_M_S,
    PA12_KHZ_PER_FSTAR,
    PA12_MATERIAL,
    TOL_BE,
    TOL_CERT_REL_F_HW,
    TOL_COMP_BE,
    TOL_CROSS_LAM,
    TOL_CROSS_OPT_REL_F,
    TOL_HERM,
    TOL_M_ORTH,
    TOL_M_SOLVE_RES,
    TOL_OH_SYMM_F,
    TOL_REL_K,
    TOL_RIGID_LAM,
    WaveVectorRegistry,
    atomic_write_json,
    f_star_to_khz,
)

CKPT_DIR = T07_DIR / "checkpoints"
MODAL_DIR = T07_DIR / "modal_fields"
FIG_DATA_DIR = T07_DIR / "figure_data"


def load_json(path: Path) -> Any:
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


def solve_self_similar_order(d12: float, d23: float) -> float | None:
    """Solve ((1/2)^p - (1/3)^p) / (1 - (1/2)^p) = d23 / d12 for p > 0."""
    if d12 == 0.0 or d23 == 0.0 or (d12 * d23) <= 0.0:
        return None
    ratio = d23 / d12
    # For h = (1, 1/2, 1/3): as p -> 0+, ratio -> ln(3/2)/ln(2) = 0.5849625; as p -> inf, ratio -> 0.
    # Analysis plan requires ratio in (0, 0.5) and monotone.
    if not (0.0 < ratio < 0.5):
        return None
    g = lambda p: ((0.5 ** p) - ((1.0 / 3.0) ** p)) / (1.0 - (0.5 ** p)) - ratio
    try:
        return float(brentq(g, 0.05, 15.0))
    except ValueError:
        return None


def compute_edge_uncertainty(
    e_l1: float,
    e_l2: float,
    e_l3c: float,
    u_sol_l3c: float,
    e_l3s: float | None,
    u_sol_l3s: float | None,
) -> dict[str, Any]:
    """Exact predeclared conservative reference uncertainty budget (ANALYSIS_PLAN.md Section 5.1 #4)."""
    d12 = e_l2 - e_l1
    d23_c = e_l3c - e_l2
    d23_s = (e_l3s - e_l2) if e_l3s is not None else None
    d_jac = (e_l3s - e_l3c) if e_l3s is not None else None

    p_obs = solve_self_similar_order(d12, d23_s) if d23_s is not None else None
    use_self_similar = (e_l3s is not None and u_sol_l3s is not None)
    e_finest = float(e_l3s) if use_self_similar else float(e_l3c)
    u_sol = float(u_sol_l3s) if use_self_similar else float(u_sol_l3c)
    finest_level = "L3_s3" if use_self_similar else "L3_compact"

    p_eff = None
    r_rich = None
    e_rich = None
    if use_self_similar and p_obs is not None and (1.0 <= p_obs <= 6.0):
        p_eff = min(p_obs, 4.0)
        factor = ((1.0 / 3.0) ** p_eff) / ((0.5 ** p_eff) - ((1.0 / 3.0) ** p_eff))
        r_rich = abs(d23_s) * factor
        e_rich = float(e_l3s + d23_s * factor)
        u_mesh = max(1.25 * r_rich, abs(d23_s))
        formula = "self_similar_richardson_max(1.25*r_Rich, |Delta_23_s|)"
    else:
        cands = [abs(d23_c)]
        if d23_s is not None:
            cands.append(abs(d23_s))
        if d_jac is not None:
            cands.append(abs(d_jac))
        u_mesh = 2.0 * max(cands)
        formula = "conservative_fallback_2*max(|Delta_23_c|, |Delta_23_s|, |Delta_jac|)"

    u_ref = u_mesh + u_sol
    u_mesh_primary_only = 2.0 * abs(d23_c)
    u_ref_primary_only = u_mesh_primary_only + u_sol_l3c

    step_shrink_s = (abs(d23_s) < abs(d12)) if d23_s is not None else None
    step_shrink_c = (abs(d23_c) < abs(d12))
    step_shrink_ok = bool(step_shrink_s if step_shrink_s is not None else step_shrink_c)

    return {
        "finest_level": finest_level,
        "e_L1_s1": float(e_l1),
        "e_L2_s2": float(e_l2),
        "e_L3_compact": float(e_l3c),
        "e_L3_s3": float(e_l3s) if e_l3s is not None else None,
        "e_finest": e_finest,
        "e_finest_kHz": float(f_star_to_khz(e_finest)),
        "Delta_12": float(d12),
        "Delta_23_compact": float(d23_c),
        "Delta_23_selfsim": float(d23_s) if d23_s is not None else None,
        "Delta_jac_L3s3_minus_L3c": float(d_jac) if d_jac is not None else None,
        "p_obs": float(p_obs) if p_obs is not None else None,
        "p_eff": float(p_eff) if p_eff is not None else None,
        "r_Rich": float(r_rich) if r_rich is not None else None,
        "e_Rich_diagnostic": float(e_rich) if e_rich is not None else None,
        "e_Rich_diagnostic_kHz": float(f_star_to_khz(e_rich)) if e_rich is not None else None,
        "u_mesh_formula": formula,
        "u_mesh": float(u_mesh),
        "u_mesh_kHz": float(f_star_to_khz(u_mesh)),
        "u_sol": float(u_sol),
        "u_sol_kHz": float(f_star_to_khz(u_sol)),
        "u_sol_over_u_mesh": float(u_sol / max(u_mesh, 1e-300)),
        "u_ref": float(u_ref),
        "u_ref_kHz": float(f_star_to_khz(u_ref)),
        "u_ref_rel": float(u_ref / e_finest),
        "I_ref": [float(e_finest - u_ref), float(e_finest + u_ref)],
        "I_ref_kHz": [float(f_star_to_khz(e_finest - u_ref)), float(f_star_to_khz(e_finest + u_ref))],
        "primary_only_companion": {
            "e_L3_compact": float(e_l3c),
            "u_mesh": float(u_mesh_primary_only),
            "u_sol": float(u_sol_l3c),
            "u_ref": float(u_ref_primary_only),
            "u_ref_rel": float(u_ref_primary_only / e_l3c),
        },
        "adequacy_checks": {
            "u_sol_rel_le_1e-8": bool((u_sol / e_finest) <= TOL_CERT_REL_F_HW),
            "u_sol_le_0.01_u_mesh": bool(u_sol <= 0.01 * u_mesh),
            "u_ref_rel_le_0.03": bool((u_ref / e_finest) <= 0.03),
            "step_shrinking_strict": step_shrink_ok,
        },
    }


def grade_interval(
    name: str,
    t_lo: float | None,
    t_hi: float | None,
    lo_unc: dict[str, Any],
    hi_unc: dict[str, Any],
    qualified: bool,
) -> dict[str, Any]:
    """Evaluate Section 7.2 / 7.3 containment margins and directional verdicts."""
    e_lo, u_lo = lo_unc["e_finest"], lo_unc["u_ref"]
    e_hi, u_hi = hi_unc["e_finest"], hi_unc["u_ref"]

    def _grade_edge(t: float | None, e: float, u: float, side: str) -> dict[str, Any]:
        if t is None:
            return {"target_f_star": None, "target_kHz": None, "status": "withheld_unresolved"}
        m = (t - e) if side == "lo" else (e - t)  # positive = inside reference gap (conservative)
        m_worst = m - u
        if not qualified:
            status = "unqualified"
        elif m > u:
            status = "inside_resolved"
        elif m < -u:
            status = "outside_breach_resolved"
        else:
            status = "inconclusive_within_reference_uncertainty"
        return {
            "target_f_star": float(t),
            "target_kHz": float(f_star_to_khz(t)),
            "margin_f_star": float(m),
            "margin_kHz": float(f_star_to_khz(m)),
            "margin_rel_pct_of_ref": float(100.0 * m / e),
            "margin_in_u_ref": float(m / u),
            "worst_case_margin_f_star": float(m_worst),
            "worst_case_margin_kHz": float(f_star_to_khz(m_worst)),
            "status": status,
        }

    lo_g = _grade_edge(t_lo, e_lo, u_lo, "lo")
    hi_g = _grade_edge(t_hi, e_hi, u_hi, "hi")

    resolved_statuses = [g["status"] for g in (lo_g, hi_g) if g["status"] != "withheld_unresolved"]
    if not qualified:
        verdict = "inconclusive_unqualified"
    elif any(s == "outside_breach_resolved" for s in resolved_statuses):
        verdict = "contradicts"
    elif all(s == "inside_resolved" for s in resolved_statuses) and len(resolved_statuses) > 0:
        verdict = "supports"
    else:
        verdict = "inconclusive_within_reference_uncertainty"

    return {
        "name": name,
        "lower_edge": lo_g,
        "upper_edge": hi_g,
        "verdict": verdict,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    print("=== Compiling Task T07 Confirmatory Results ===", flush=True)
    reg = WaveVectorRegistry.from_dict(load_json(CKPT_DIR / "registry.json"))
    seq_map = load_json(CKPT_DIR / "sequence_map.json")
    geom_audit = load_json(CKPT_DIR / "geom" / "geom_and_oh_audit.json")
    l1_sum = load_json(CKPT_DIR / "L1_s1" / "_stage_summary.json")
    l2_sum = load_json(CKPT_DIR / "L2_s2" / "_stage_summary.json")
    l3c_sum = load_json(CKPT_DIR / "L3_compact" / "_stage_summary.json")
    l3s_sum = load_json(CKPT_DIR / "L3_s3" / "_stage_summary.json")
    amm_sum = load_json(CKPT_DIR / "amm" / "_stage_summary.json")

    ck_l1 = load_level_ckpts("L1_s1")
    ck_l2 = load_level_ckpts("L2_s2")
    ck_l3c = load_level_ckpts("L3_compact")
    ck_l3s = load_level_ckpts("L3_s3")
    ck_amm = {n: load_level_ckpts(f"amm_n{n}") for n in (20, 30, 40, 60)}

    # ------------------------------------------------------------------
    # 1. Extrema Across Meshes and Subsets (Section 5.1 #3)
    # ------------------------------------------------------------------
    k21_set = set(seq_map["K21_sequence"])
    k25_set = k21_set | {e["k_id"] for e in reg.by_tag("K_MR_pi4")}
    k37_set = set(seq_map["K37_sequence"])
    mr_all_set = {e["k_id"] for e in reg.by_tag("K_MR_pi8")} | {"M", "R"}

    def _subset_extrema(ck: dict[str, dict[str, Any]], subset_ids: set[str] | None) -> dict[str, Any]:
        keys = [k for k in ck.keys() if (subset_ids is None or k in subset_ids)]
        if not keys:
            return {"n_k": 0}
        win_lo = max(keys, key=lambda k: ck[k]["f6_star"])
        win_hi = min(keys, key=lambda k: ck[k]["f7_star"])
        r_lo, r_hi = ck[win_lo], ck[win_hi]
        u_sol_lo = r_lo["certification"]["band6_bracket"]["f_star_halfwidth"] if r_lo["certification"]["mode"] == "full_t15_brackets" else None
        u_sol_hi = r_hi["certification"]["band7_bracket"]["f_star_halfwidth"] if r_hi["certification"]["mode"] == "full_t15_brackets" else None
        return {
            "n_k": len(keys),
            "lower_edge": {
                "k_id": win_lo,
                "k_over_pi": r_lo["k_over_pi"],
                "f6_star": r_lo["f6_star"],
                "f6_kHz": r_lo["f6_kHz"],
                "u_sol_f_star": u_sol_lo,
                "u_sol_rel": (u_sol_lo / r_lo["f6_star"]) if u_sol_lo is not None else None,
            },
            "upper_edge": {
                "k_id": win_hi,
                "k_over_pi": r_hi["k_over_pi"],
                "f7_star": r_hi["f7_star"],
                "f7_kHz": r_hi["f7_kHz"],
                "u_sol_f_star": u_sol_hi,
                "u_sol_rel": (u_sol_hi / r_hi["f7_star"]) if u_sol_hi is not None else None,
            },
            "gap_width_f_star": float(r_hi["f7_star"] - r_lo["f6_star"]),
            "gap_width_kHz": float(r_hi["f7_kHz"] - r_lo["f6_kHz"]),
            "gap_rel_pct": float(200.0 * (r_hi["f7_star"] - r_lo["f6_star"]) / (r_hi["f7_star"] + r_lo["f6_star"])),
        }

    extrema_by_level = {
        "L1_s1": {
            "K21": _subset_extrema(ck_l1, k21_set),
            "K25_plus_MR_pi4": _subset_extrema(ck_l1, k25_set),
            "K37": _subset_extrema(ck_l1, k37_set),
            "MR_pi8": _subset_extrema(ck_l1, mr_all_set),
            "K_all": _subset_extrema(ck_l1, None),
        },
        "L2_s2": {
            "K21": _subset_extrema(ck_l2, k21_set),
            "K25_plus_MR_pi4": _subset_extrema(ck_l2, k25_set),
            "K37": _subset_extrema(ck_l2, k37_set),
            "K_all": _subset_extrema(ck_l2, None),
        },
        "L3_compact": {
            "K_all": _subset_extrema(ck_l3c, None),
        },
        "L3_s3": {
            "K_all": _subset_extrema(ck_l3s, None),
        },
    }

    # Inspect ultra-flat Gamma-X dispersion of band 7 to full 12-digit precision!
    gx_line_ids = ["Gamma", "P_G_X_1of4", "ADV_05", "P_G_X_2of4", "MS_band7_s3_r1_d00", "MS_band7_s3_r3_d00",
                   "P_G_X_3of4", "MS_band7_s2_r1_d01", "ADV_01", "MS_band7_s2_r2_d01", "MS_band7_s2_r3_d01", "X"]
    gx_flatness: dict[str, list[dict[str, Any]]] = {}
    for lvl_name, ck in [("L1_s1", ck_l1), ("L2_s2", ck_l2), ("L3_compact", ck_l3c), ("L3_s3", ck_l3s)]:
        f7_x = ck["X"]["f7_star"]
        rows = []
        for kid in gx_line_ids:
            if kid in ck:
                r = ck[kid]
                hw = r["certification"]["band7_bracket"]["f_star_halfwidth"] if r["certification"]["mode"] == "full_t15_brackets" else None
                rows.append({
                    "k_id": kid,
                    "kx_over_pi": r["k_over_pi"][0],
                    "f7_star": r["f7_star"],
                    "f7_minus_f7X": float(r["f7_star"] - f7_x),
                    "u_sol_f7": hw,
                })
        gx_flatness[lvl_name] = rows

    # ------------------------------------------------------------------
    # 2. Conservative Reference Uncertainty Budget (Section 5.1 #4)
    # ------------------------------------------------------------------
    # Winning extremizers on L3_compact (and check L3_s3)
    k_lo_star = extrema_by_level["L3_compact"]["K_all"]["lower_edge"]["k_id"]
    k_hi_star = extrema_by_level["L3_compact"]["K_all"]["upper_edge"]["k_id"]
    # Also check if any L3_s3 point beats k_lo_star or k_hi_star!
    s3_win_lo = extrema_by_level["L3_s3"]["K_all"]["lower_edge"]["k_id"]
    s3_win_hi = extrema_by_level["L3_s3"]["K_all"]["upper_edge"]["k_id"]

    # Check Section 7.4 extremum stability vs R and X!
    def _check_extremum_stability(ck: dict[str, dict[str, Any]], lvl: str) -> dict[str, Any]:
        f6_R = ck["R"]["f6_star"]
        f7_X = ck["X"]["f7_star"]
        u6_R = ck["R"]["certification"]["band6_bracket"]["f_star_halfwidth"]
        u7_X = ck["X"]["certification"]["band7_bracket"]["f_star_halfwidth"]
        win6 = max(ck.keys(), key=lambda k: ck[k]["f6_star"])
        win7 = min(ck.keys(), key=lambda k: ck[k]["f7_star"])
        d6 = ck[win6]["f6_star"] - f6_R
        d7 = f7_X - ck[win7]["f7_star"]  # positive if win7 is lower than X
        # Also check best strictly non-R and non-X competitor
        non_R = [k for k in ck.keys() if k != "R"]
        non_X = [k for k in ck.keys() if k != "X"]
        best_nonR = max(non_R, key=lambda k: ck[k]["f6_star"])
        best_nonX = min(non_X, key=lambda k: ck[k]["f7_star"])
        exceeds_R = bool(d6 > u6_R)
        below_X = bool(d7 > u7_X)
        return {
            "level": lvl,
            "f6_R": f6_R,
            "u_sol_f6_R": u6_R,
            "max_f6_k_id": win6,
            "max_f6": ck[win6]["f6_star"],
            "max_f6_minus_f6R": float(d6),
            "exceeds_R_beyond_usol": exceeds_R,
            "best_nonR_k_id": best_nonR,
            "best_nonR_f6": ck[best_nonR]["f6_star"],
            "best_nonR_minus_f6R": float(ck[best_nonR]["f6_star"] - f6_R),
            "f7_X": f7_X,
            "u_sol_f7_X": u7_X,
            "min_f7_k_id": win7,
            "min_f7": ck[win7]["f7_star"],
            "f7X_minus_min_f7": float(d7),
            "below_X_beyond_usol": below_X,
            "best_nonX_k_id": best_nonX,
            "best_nonX_f7": ck[best_nonX]["f7_star"],
            "best_nonX_minus_f7X": float(ck[best_nonX]["f7_star"] - f7_X),
            "supports_RX_stability": bool((not exceeds_R) and (not below_X)),
        }

    stability = {
        "L1_s1": _check_extremum_stability(ck_l1, "L1_s1"),
        "L2_s2": _check_extremum_stability(ck_l2, "L2_s2"),
        "L3_compact": _check_extremum_stability(ck_l3c, "L3_compact"),
        "L3_s3": _check_extremum_stability(ck_l3s, "L3_s3"),
    }

    lo_unc = compute_edge_uncertainty(
        e_l1=ck_l1[k_lo_star]["f6_star"],
        e_l2=ck_l2[k_lo_star]["f6_star"],
        e_l3c=ck_l3c[k_lo_star]["f6_star"],
        u_sol_l3c=ck_l3c[k_lo_star]["certification"]["band6_bracket"]["f_star_halfwidth"],
        e_l3s=ck_l3s[k_lo_star]["f6_star"] if k_lo_star in ck_l3s else None,
        u_sol_l3s=ck_l3s[k_lo_star]["certification"]["band6_bracket"]["f_star_halfwidth"] if k_lo_star in ck_l3s else None,
    )
    hi_unc = compute_edge_uncertainty(
        e_l1=ck_l1[k_hi_star]["f7_star"],
        e_l2=ck_l2[k_hi_star]["f7_star"],
        e_l3c=ck_l3c[k_hi_star]["f7_star"],
        u_sol_l3c=ck_l3c[k_hi_star]["certification"]["band7_bracket"]["f_star_halfwidth"],
        e_l3s=ck_l3s[k_hi_star]["f7_star"] if k_hi_star in ck_l3s else None,
        u_sol_l3s=ck_l3s[k_hi_star]["certification"]["band7_bracket"]["f_star_halfwidth"] if k_hi_star in ck_l3s else None,
    )

    # ------------------------------------------------------------------
    # 3. Qualification Gate Evaluation (Section 7.1)
    # ------------------------------------------------------------------
    all_curved_ck = [
        (lvl, kid, r)
        for lvl, d in [("L1_s1", ck_l1), ("L2_s2", ck_l2), ("L3_compact", ck_l3c), ("L3_s3", ck_l3s)]
        for kid, r in d.items()
    ]
    total_inertia_shifts = 0
    total_inertia_mm = 0
    total_inertia_odd = 0
    total_inertia_pert = 0
    max_herm_K = 0.0
    max_herm_M = 0.0
    max_phase_err = 0.0
    max_be_nr = 0.0
    max_relK_nr = 0.0
    max_compBE_nr = 0.0
    max_msolve_res = 0.0
    max_orth_cert = 0.0
    max_b67_rel_hw = 0.0
    n_full_cert = 0
    n_scr = 0
    for lvl, kid, r in all_curved_ck:
        max_herm_K = max(max_herm_K, r["matrix_info"]["K_hermitian_raw"]["max_rel_err"])
        max_herm_M = max(max_herm_M, r["matrix_info"]["M_hermitian_raw"]["max_rel_err"])
        max_phase_err = max(max_phase_err, r["phase_audit"]["max_entry_abs_err"])
        max_be_nr = max(max_be_nr, r["max_backward_err_nonrigid"])
        max_relK_nr = max(max_relK_nr, r["max_rel_res_K_nonrigid"])
        max_compBE_nr = max(max_compBE_nr, r["max_comp_backward_err_nonrigid"])
        cert = r["certification"]
        ins = cert["inertia_summary"]
        total_inertia_shifts += ins["n_claim_shifts"] + ins.get("n_cluster_shifts", ins.get("n_screening_shifts", 0))
        total_inertia_mm += ins["max_abs_mismatch"]
        total_inertia_odd += ins["n_odd"]
        total_inertia_pert += ins["n_perturbed_total"]
        if cert["mode"] == "full_t15_brackets":
            n_full_cert += 1
            max_msolve_res = max(max_msolve_res, cert["mass_solve_summary"]["max_rel_res"])
            max_orth_cert = max(max_orth_cert, cert["bracket_summary"]["max_m_orthogonality_defect"])
            max_b67_rel_hw = max(max_b67_rel_hw, cert["bracket_summary"]["max_band67_rel_f_halfwidth"])
        else:
            n_scr += 1

    peak_ram_all = max(
        geom_audit["resources"]["host_ram"]["peak_process_wset_mib"],
        l1_sum["resources"]["host_ram"]["peak_process_wset_mib"],
        l2_sum["resources"]["host_ram"]["peak_process_wset_mib"],
        l3c_sum["resources"]["host_ram"]["peak_process_wset_mib"],
        l3s_sum["resources"]["host_ram"]["peak_process_wset_mib"],
        amm_sum["resources"]["host_ram"]["peak_process_wset_mib"],
    )
    peak_vram_all = max(
        (s["resources"]["device_vram"]["process_peak_dedicated_vram_mib"] or 0.0)
        for s in (geom_audit, l1_sum, l2_sum, l3c_sum, l3s_sum, amm_sum)
    )
    any_gpu_ctx = any(
        bool(s["resources"]["device_vram"]["process_gpu_context_detected"])
        for s in (geom_audit, l1_sum, l2_sum, l3c_sum, l3s_sum, amm_sum)
    )

    q_check1 = bool(geom_audit["all_geom_and_oh_pass"] and max_herm_K <= TOL_HERM and max_herm_M <= TOL_HERM and max_phase_err <= 1e-14)
    q_check2 = bool(
        l1_sum["all_evaluated_qualified"]
        and l2_sum["all_evaluated_qualified"]
        and l3c_sum["complete"] and l3c_sum["all_evaluated_qualified"]
        and l3s_sum["complete"] and l3s_sum["all_evaluated_qualified"]
        and l1_sum["all_cross_checks_pass"]
        and l2_sum["all_cross_checks_pass"]
        and total_inertia_mm == 0 and total_inertia_odd == 0 and total_inertia_pert == 0
        and max_msolve_res <= TOL_M_SOLVE_RES
        and max_orth_cert <= TOL_M_ORTH
        and max_b67_rel_hw <= TOL_CERT_REL_F_HW
    )
    q_check3 = bool(geom_audit["oh_symmetry_L1_s1"]["pass"])
    q_check4 = bool(
        all(lo_unc["adequacy_checks"].values())
        and all(hi_unc["adequacy_checks"].values())
    )
    qualified_overall = bool(q_check1 and q_check2 and q_check3 and q_check4)

    qualification_gate = {
        "qualified_overall": qualified_overall,
        "check1_geom_pairing_herm_spd": q_check1,
        "check2_t15_solvers_inertia_brackets_crosschecks": q_check2,
        "check3_oh_symmetry_L1": q_check3,
        "check4_reference_precision_adequacy": q_check4,
        "aggregates": {
            "total_curved_points_solved": len(all_curved_ck),
            "n_full_t15_certified": n_full_cert,
            "n_screening_verified": n_scr,
            "total_inertia_shifts_checked": total_inertia_shifts,
            "total_inertia_mismatches": total_inertia_mm,
            "total_inertia_odd": total_inertia_odd,
            "total_inertia_perturbed_pivots": total_inertia_pert,
            "max_raw_herm_K": max_herm_K,
            "max_raw_herm_M": max_herm_M,
            "max_phase_entry_err": max_phase_err,
            "max_backward_err_nonrigid": max_be_nr,
            "max_rel_res_K_nonrigid": max_relK_nr,
            "max_comp_backward_err_nonrigid": max_compBE_nr,
            "max_mass_solve_rel_res": max_msolve_res,
            "max_m_orthogonality_defect_cert": max_orth_cert,
            "max_band67_rel_f_halfwidth": max_b67_rel_hw,
            "peak_host_ram_wset_mib": peak_ram_all,
            "host_ram_cap_mib": HOST_RAM_CAP_MIB,
            "peak_process_gpu_vram_mib": peak_vram_all,
            "any_process_gpu_context": any_gpu_ctx,
        },
    }

    # ------------------------------------------------------------------
    # 4. Section 7.2 & 7.3 Verdicts (Archived Claim & Guarded Intervals)
    # ------------------------------------------------------------------
    all_claim_inertia_eq_6 = bool(
        l1_sum["all_claim_inertia_eq_6"]
        and l2_sum["all_claim_inertia_eq_6"]
        and l3c_sum["all_claim_inertia_eq_6"]
        and l3s_sum["all_claim_inertia_eq_6"]
    )
    claim_grade = grade_interval(
        "archived_PA12_claim_35_42_kHz",
        ARCHIVED_CLAIM["f_lo"],
        ARCHIVED_CLAIM["f_hi"],
        lo_unc,
        hi_unc,
        qualified_overall and all_claim_inertia_eq_6,
    )
    claim_grade["all_curved_claim_inertia_eq_6"] = all_claim_inertia_eq_6

    v15_grade = grade_interval(
        "v15_finer_certified_safe_interval_n30_40_60",
        ARCHIVED_BASELINES["v15_finer_safe_interval"][0],
        ARCHIVED_BASELINES["v15_finer_safe_interval"][1],
        lo_unc,
        hi_unc,
        qualified_overall,
    )
    v6_orig_grade = grade_interval(
        "v6_original_safe_interval_n20_30_40",
        ARCHIVED_BASELINES["v6_original_safe_interval"][0],
        ARCHIVED_BASELINES["v6_original_safe_interval"][1],
        lo_unc,
        hi_unc,
        qualified_overall,
    )
    v6_rel_grade = grade_interval(
        "v6_released_T05_rescored_interval_n20_30_40",
        ARCHIVED_BASELINES["v6_released_safe_interval"][0],
        ARCHIVED_BASELINES["v6_released_safe_interval"][1],
        lo_unc,
        hi_unc,
        qualified_overall,
    )

    # ------------------------------------------------------------------
    # 5. Indexed Same-k Net Differences (AMM hex8i vs Curved Q2)
    # ------------------------------------------------------------------
    same_k_rows: list[dict[str, Any]] = []
    for kid in amm_sum["union_ids"]:
        k_pi = reg.get(kid)["k_over_pi"]
        # Finest available curved Q2 at this k
        if kid in ck_l3s:
            fin_lvl, fin_r = "L3_s3", ck_l3s[kid]
        elif kid in ck_l3c:
            fin_lvl, fin_r = "L3_compact", ck_l3c[kid]
        elif kid in ck_l2:
            fin_lvl, fin_r = "L2_s2", ck_l2[kid]
        else:
            fin_lvl, fin_r = "L1_s1", ck_l1[kid]
        row: dict[str, Any] = {
            "k_id": kid,
            "kx_pi": k_pi[0],
            "ky_pi": k_pi[1],
            "kz_pi": k_pi[2],
            "finest_Q2_level": fin_lvl,
            "Q2_f6": fin_r["f6_star"],
            "Q2_f7": fin_r["f7_star"],
            "Q2_L1_f6": ck_l1[kid]["f6_star"] if kid in ck_l1 else None,
            "Q2_L1_f7": ck_l1[kid]["f7_star"] if kid in ck_l1 else None,
            "Q2_L2_f6": ck_l2[kid]["f6_star"] if kid in ck_l2 else None,
            "Q2_L2_f7": ck_l2[kid]["f7_star"] if kid in ck_l2 else None,
            "Q2_L3c_f6": ck_l3c[kid]["f6_star"] if kid in ck_l3c else None,
            "Q2_L3c_f7": ck_l3c[kid]["f7_star"] if kid in ck_l3c else None,
            "Q2_L3s_f6": ck_l3s[kid]["f6_star"] if kid in ck_l3s else None,
            "Q2_L3s_f7": ck_l3s[kid]["f7_star"] if kid in ck_l3s else None,
        }
        for n in (20, 30, 40, 60):
            if kid in ck_amm[n]:
                ar = ck_amm[n][kid]
                df6 = ar["f6_star"] - fin_r["f6_star"]
                df7 = ar["f7_star"] - fin_r["f7_star"]
                row[f"AMM_n{n}_f6"] = ar["f6_star"]
                row[f"AMM_n{n}_f7"] = ar["f7_star"]
                row[f"net_diff_n{n}_f6"] = df6
                row[f"net_diff_n{n}_f7"] = df7
                row[f"net_rel_pct_n{n}_f6"] = 100.0 * df6 / fin_r["f6_star"]
                row[f"net_rel_pct_n{n}_f7"] = 100.0 * df7 / fin_r["f7_star"]
            else:
                for col in (f"AMM_n{n}_f6", f"AMM_n{n}_f7", f"net_diff_n{n}_f6", f"net_diff_n{n}_f7", f"net_rel_pct_n{n}_f6", f"net_rel_pct_n{n}_f7"):
                    row[col] = None
        same_k_rows.append(row)

    # Summary statistics of net differences across K37 (all 34 unique points vs L2_s2, and at key points vs L3_s3/L3_compact)
    net_diff_summary: dict[str, Any] = {}
    for n in (20, 30, 40):
        d6_k37 = [ck_amm[n][k]["f6_star"] - ck_l2[k]["f6_star"] for k in k37_set]
        d7_k37 = [ck_amm[n][k]["f7_star"] - ck_l2[k]["f7_star"] for k in k37_set]
        r6_k37 = [100.0 * (ck_amm[n][k]["f6_star"] - ck_l2[k]["f6_star"]) / ck_l2[k]["f6_star"] for k in k37_set]
        r7_k37 = [100.0 * (ck_amm[n][k]["f7_star"] - ck_l2[k]["f7_star"]) / ck_l2[k]["f7_star"] for k in k37_set]
        # vs L3_compact on the 16 L3_compact points
        l3c_ids = list(ck_l3c.keys())
        r6_l3c = [100.0 * (ck_amm[n][k]["f6_star"] - ck_l3c[k]["f6_star"]) / ck_l3c[k]["f6_star"] for k in l3c_ids]
        r7_l3c = [100.0 * (ck_amm[n][k]["f7_star"] - ck_l3c[k]["f7_star"]) / ck_l3c[k]["f7_star"] for k in l3c_ids]
        net_diff_summary[f"n{n}"] = {
            "vs_L2_K37_34pts": {
                "f6_mean_diff": float(np.mean(d6_k37)),
                "f6_max_abs_diff": float(np.max(np.abs(d6_k37))),
                "f6_mean_rel_pct": float(np.mean(r6_k37)),
                "f6_max_abs_rel_pct": float(np.max(np.abs(r6_k37))),
                "f7_mean_diff": float(np.mean(d7_k37)),
                "f7_max_abs_diff": float(np.max(np.abs(d7_k37))),
                "f7_mean_rel_pct": float(np.mean(r7_k37)),
                "f7_max_abs_rel_pct": float(np.max(np.abs(r7_k37))),
            },
            "vs_L3_compact_16pts": {
                "f6_mean_rel_pct": float(np.mean(r6_l3c)),
                "f6_max_abs_rel_pct": float(np.max(np.abs(r6_l3c))),
                "f7_mean_rel_pct": float(np.mean(r7_l3c)),
                "f7_max_abs_rel_pct": float(np.max(np.abs(r7_l3c))),
            },
            "at_R_vs_L3_s3": {
                "AMM_f6": ck_amm[n]["R"]["f6_star"],
                "Q2_L3_s3_f6": ck_l3s["R"]["f6_star"],
                "net_diff_f6": float(ck_amm[n]["R"]["f6_star"] - ck_l3s["R"]["f6_star"]),
                "net_diff_kHz": float(f_star_to_khz(ck_amm[n]["R"]["f6_star"] - ck_l3s["R"]["f6_star"])),
                "net_rel_pct": float(100.0 * (ck_amm[n]["R"]["f6_star"] - ck_l3s["R"]["f6_star"]) / ck_l3s["R"]["f6_star"]),
            },
            "at_X_vs_L3_s3": {
                "AMM_f7": ck_amm[n]["X"]["f7_star"],
                "Q2_L3_s3_f7": ck_l3s["X"]["f7_star"],
                "net_diff_f7": float(ck_amm[n]["X"]["f7_star"] - ck_l3s["X"]["f7_star"]),
                "net_diff_kHz": float(f_star_to_khz(ck_amm[n]["X"]["f7_star"] - ck_l3s["X"]["f7_star"])),
                "net_rel_pct": float(100.0 * (ck_amm[n]["X"]["f7_star"] - ck_l3s["X"]["f7_star"]) / ck_l3s["X"]["f7_star"]),
            },
        }
    # Add n=60 at R, X, Gamma, M vs L3_s3 / L3_compact
    net_diff_summary["n60"] = {
        "at_R_vs_L3_s3": {
            "AMM_f6": ck_amm[60]["R"]["f6_star"],
            "Q2_L3_s3_f6": ck_l3s["R"]["f6_star"],
            "net_diff_f6": float(ck_amm[60]["R"]["f6_star"] - ck_l3s["R"]["f6_star"]),
            "net_diff_kHz": float(f_star_to_khz(ck_amm[60]["R"]["f6_star"] - ck_l3s["R"]["f6_star"])),
            "net_rel_pct": float(100.0 * (ck_amm[60]["R"]["f6_star"] - ck_l3s["R"]["f6_star"]) / ck_l3s["R"]["f6_star"]),
        },
        "at_X_vs_L3_s3": {
            "AMM_f7": ck_amm[60]["X"]["f7_star"],
            "Q2_L3_s3_f7": ck_l3s["X"]["f7_star"],
            "net_diff_f7": float(ck_amm[60]["X"]["f7_star"] - ck_l3s["X"]["f7_star"]),
            "net_diff_kHz": float(f_star_to_khz(ck_amm[60]["X"]["f7_star"] - ck_l3s["X"]["f7_star"])),
            "net_rel_pct": float(100.0 * (ck_amm[60]["X"]["f7_star"] - ck_l3s["X"]["f7_star"]) / ck_l3s["X"]["f7_star"]),
        },
        "at_Gamma_vs_L3_s3": {
            "AMM_f6": ck_amm[60]["Gamma"]["f6_star"],
            "Q2_L3_s3_f6": ck_l3s["Gamma"]["f6_star"],
            "net_rel_pct_f6": float(100.0 * (ck_amm[60]["Gamma"]["f6_star"] - ck_l3s["Gamma"]["f6_star"]) / ck_l3s["Gamma"]["f6_star"]),
            "AMM_f7": ck_amm[60]["Gamma"]["f7_star"],
            "Q2_L3_s3_f7": ck_l3s["Gamma"]["f7_star"],
            "net_rel_pct_f7": float(100.0 * (ck_amm[60]["Gamma"]["f7_star"] - ck_l3s["Gamma"]["f7_star"]) / ck_l3s["Gamma"]["f7_star"]),
        },
        "at_M_vs_L3_compact": {
            "AMM_f6": ck_amm[60]["M"]["f6_star"],
            "Q2_L3_compact_f6": ck_l3c["M"]["f6_star"],
            "net_rel_pct_f6": float(100.0 * (ck_amm[60]["M"]["f6_star"] - ck_l3c["M"]["f6_star"]) / ck_l3c["M"]["f6_star"]),
            "AMM_f7": ck_amm[60]["M"]["f7_star"],
            "Q2_L3_compact_f7": ck_l3c["M"]["f7_star"],
            "net_rel_pct_f7": float(100.0 * (ck_amm[60]["M"]["f7_star"] - ck_l3c["M"]["f7_star"]) / ck_l3c["M"]["f7_star"]),
        },
    }

    # ------------------------------------------------------------------
    # 6. Build modal_fields/manifest.json & T19 Handoff Audit (Section 7.5)
    # ------------------------------------------------------------------
    mesh_meta_files = {}
    for lvl in MESH_LEVELS:
        mp_file = MODAL_DIR / f"{lvl}_mesh_meta.npz"
        mesh_meta_files[lvl] = {
            "file": str(mp_file.relative_to(WORK_DIR)).replace("\\", "/"),
            "exists": mp_file.exists(),
            "size_bytes": int(mp_file.stat().st_size) if mp_file.exists() else 0,
        }

    saved_modal_fields: list[dict[str, Any]] = []
    max_modal_orth_def = 0.0
    all_modal_exist_finite = True
    for lvl, s_sum in [("L1_s1", l1_sum), ("L2_s2", l2_sum), ("L3_compact", l3c_sum), ("L3_s3", l3s_sum)]:
        for kid, rec in s_sum["modal_fields_saved"].items():
            fpath = WORK_DIR / rec["file"]
            exists = fpath.exists()
            all_modal_exist_finite &= bool(exists and rec["all_finite"])
            max_modal_orth_def = max(max_modal_orth_def, float(rec["m_orthogonality_defect"]))
            saved_modal_fields.append(rec)

    # Full energy decomposition table for every solved (level, k)
    energy_decompositions_all: dict[str, dict[str, Any]] = {}
    for lvl, ck in [("L1_s1", ck_l1), ("L2_s2", ck_l2), ("L3_compact", ck_l3c), ("L3_s3", ck_l3s)]:
        energy_decompositions_all[lvl] = {
            kid: {
                "k_over_pi": r["k_over_pi"],
                "f_star": r["f_star"],
                "f_kHz": r["f_kHz"],
                "energy_decomposition": r["energy_decomposition"],
            }
            for kid, r in ck.items()
        }

    t19_handoff_qualified = bool(
        qualified_overall
        and all_claim_inertia_eq_6
        and amm_sum["all_inertia_ok"]
        and all(v["exists"] for v in mesh_meta_files.values())
        and all_modal_exist_finite
        and max_modal_orth_def <= TOL_M_ORTH
    )

    manifest = {
        "task": "T07",
        "purpose": "Qualified curved-Q2 PA12 modal fields and exact sphere-core vs. ligament energy decompositions for downstream T19 (R4.2)",
        "handoff_qualified": t19_handoff_qualified,
        "indexed_gap_agreement": {
            "below_band": 6,
            "curved_Q2_all_claim_inertia_eq_6": all_claim_inertia_eq_6,
            "amm_hex8i_all_claim_inertia_eq_6": amm_sum["all_inertia_ok"],
            "same_indexed_gap_resolved": bool(all_claim_inertia_eq_6 and amm_sum["all_inertia_ok"]),
        },
        "mesh_metadata_files": mesh_meta_files,
        "n_modal_field_files": len(saved_modal_fields),
        "max_m_orthogonality_defect": max_modal_orth_def,
        "all_files_exist_and_finite": all_modal_exist_finite,
        "decomposer_audits": {
            "L1_s1": l1_sum["decomposer_audit"],
            "L2_s2": l2_sum["decomposer_audit"],
            "L3_compact": l3c_sum["decomposer_audit"],
            "L3_s3": l3s_sum["decomposer_audit"],
        },
        "saved_modal_fields": saved_modal_fields,
        "energy_decompositions_by_level": energy_decompositions_all,
    }
    atomic_write_json(MODAL_DIR / "manifest.json", manifest)

    # ------------------------------------------------------------------
    # 7. Write Figure Data CSVs for T13 (tasks/T07/figure_data/)
    # ------------------------------------------------------------------
    # 7a. Symmetry path dispersion (K21 + M-R)
    path_seq = seq_map["K21_sequence"] + ["MR_1of8", "MR_2of8", "MR_3of8", "MR_4of8", "MR_5of8", "MR_6of8", "MR_7of8", "R"]
    disp_rows = []
    for idx, kid in enumerate(path_seq):
        k_pi = reg.get(kid)["k_over_pi"]
        r = {
            "seq_idx": idx,
            "k_id": kid,
            "kx_pi": k_pi[0],
            "ky_pi": k_pi[1],
            "kz_pi": k_pi[2],
            "L1_f6": ck_l1[kid]["f6_star"],
            "L1_f7": ck_l1[kid]["f7_star"],
            "L2_f6": ck_l2[kid]["f6_star"] if kid in ck_l2 else "",
            "L2_f7": ck_l2[kid]["f7_star"] if kid in ck_l2 else "",
            "L3c_f6": ck_l3c[kid]["f6_star"] if kid in ck_l3c else "",
            "L3c_f7": ck_l3c[kid]["f7_star"] if kid in ck_l3c else "",
            "L3s_f6": ck_l3s[kid]["f6_star"] if kid in ck_l3s else "",
            "L3s_f7": ck_l3s[kid]["f7_star"] if kid in ck_l3s else "",
            "AMM_n20_f6": ck_amm[20][kid]["f6_star"] if kid in ck_amm[20] else "",
            "AMM_n20_f7": ck_amm[20][kid]["f7_star"] if kid in ck_amm[20] else "",
            "AMM_n30_f6": ck_amm[30][kid]["f6_star"] if kid in ck_amm[30] else "",
            "AMM_n30_f7": ck_amm[30][kid]["f7_star"] if kid in ck_amm[30] else "",
            "AMM_n40_f6": ck_amm[40][kid]["f6_star"] if kid in ck_amm[40] else "",
            "AMM_n40_f7": ck_amm[40][kid]["f7_star"] if kid in ck_amm[40] else "",
        }
        for b in range(12):
            r[f"L2_b{b+1}"] = ck_l2[kid]["f_star"][b] if kid in ck_l2 else ""
            r[f"L1_b{b+1}"] = ck_l1[kid]["f_star"][b]
        disp_rows.append(r)
    write_csv(FIG_DATA_DIR / "pa12_dispersion_path.csv", list(disp_rows[0].keys()), disp_rows)

    # 7b. Mesh & boundary convergence table
    conv_rows = []
    for lvl, ck in [("L1_s1", ck_l1), ("L2_s2", ck_l2), ("L3_compact", ck_l3c), ("L3_s3", ck_l3s)]:
        gl = geom_audit["levels"][lvl]
        sp_m = gl["geometry_audit"]["ligament_and_mesh_spacings"]
        conv_rows.append({
            "model": f"Curved_Q2_{lvl}",
            "elements_or_n": gl["build_stats"]["n_elements"],
            "N_red": gl["pairing_audit"]["n_reduced"],
            "trans_lig_hexes": sp_m["n_transverse_ligament_hexes"],
            "h_lig_core_trans": sp_m["h_lig_core_trans"],
            "h_lig_trans_max": sp_m["h_lig_trans_max"],
            "vol_rel_err": gl["geometry_audit"]["volume_discrepancy"]["rel_err"],
            "area_free_rel_err": gl["geometry_audit"]["area_discrepancy"]["area_free_rel_err"],
            "int_max_err": gl["geometry_audit"]["interface_discrepancy"]["max_free_surface_err"],
            "int_rms_err": gl["geometry_audit"]["interface_discrepancy"]["rms_free_surface_err"],
            "e_lo_R_f_star": ck["R"]["f6_star"],
            "e_lo_R_kHz": ck["R"]["f6_kHz"],
            "e_hi_X_f_star": ck["X"]["f7_star"],
            "e_hi_X_kHz": ck["X"]["f7_kHz"],
            "u_sol_lo": ck["R"]["certification"]["band6_bracket"]["f_star_halfwidth"],
            "u_sol_hi": ck["X"]["certification"]["band7_bracket"]["f_star_halfwidth"],
        })
    for n in (20, 30, 40, 60):
        pn = amm_sum["per_resolution"][str(n)]
        conv_rows.append({
            "model": f"AMM_hex8i_n{n}",
            "elements_or_n": n,
            "N_red": pn["ndof"],
            "trans_lig_hexes": round(0.108696 * n, 3),
            "h_lig_core_trans": 1.0 / n,
            "h_lig_trans_max": 1.0 / n,
            "vol_rel_err": abs(pn["density"] - geom_audit["exact_pa12_geometry"]["volume_exact"]) / geom_audit["exact_pa12_geometry"]["volume_exact"],
            "area_free_rel_err": "",
            "int_max_err": "",
            "int_rms_err": "",
            "e_lo_R_f_star": pn["R_f6_star"],
            "e_lo_R_kHz": f_star_to_khz(pn["R_f6_star"]),
            "e_hi_X_f_star": pn["X_f7_star"],
            "e_hi_X_kHz": f_star_to_khz(pn["X_f7_star"]),
            "u_sol_lo": ck_amm[n]["R"]["band6"]["f_star_halfwidth_Minv"],
            "u_sol_hi": ck_amm[n]["X"]["band7"]["f_star_halfwidth_Minv"],
        })
    write_csv(FIG_DATA_DIR / "pa12_mesh_convergence.csv", list(conv_rows[0].keys()), conv_rows)

    # 7c. Same-k net differences CSV
    write_csv(FIG_DATA_DIR / "pa12_same_k_net_diffs.csv", list(same_k_rows[0].keys()), same_k_rows)

    # 7d. Guarded interval comparison CSV
    guard_rows = [
        {
            "item": "Curved_Q2_L3_s3_finest",
            "lo_f_star": lo_unc["e_finest"], "lo_kHz": lo_unc["e_finest_kHz"],
            "lo_u_ref": lo_unc["u_ref"], "hi_f_star": hi_unc["e_finest"], "hi_kHz": hi_unc["e_finest_kHz"],
            "hi_u_ref": hi_unc["u_ref"], "verdict": "reference",
        },
        {
            "item": "Curved_Q2_L3_compact",
            "lo_f_star": lo_unc["e_L3_compact"], "lo_kHz": f_star_to_khz(lo_unc["e_L3_compact"]),
            "lo_u_ref": lo_unc["primary_only_companion"]["u_ref"],
            "hi_f_star": hi_unc["e_L3_compact"], "hi_kHz": f_star_to_khz(hi_unc["e_L3_compact"]),
            "hi_u_ref": hi_unc["primary_only_companion"]["u_ref"], "verdict": "primary_L3_reference",
        },
        {
            "item": "Archived_PA12_claim_35_42kHz",
            "lo_f_star": ARCHIVED_CLAIM["f_lo"], "lo_kHz": ARCHIVED_CLAIM["f_lo_kHz"],
            "lo_u_ref": "", "hi_f_star": ARCHIVED_CLAIM["f_hi"], "hi_kHz": ARCHIVED_CLAIM["f_hi_kHz"],
            "hi_u_ref": "", "verdict": claim_grade["verdict"],
        },
        {
            "item": "v15_finer_safe_interval_n30_40_60",
            "lo_f_star": ARCHIVED_BASELINES["v15_finer_safe_interval"][0], "lo_kHz": f_star_to_khz(ARCHIVED_BASELINES["v15_finer_safe_interval"][0]),
            "lo_u_ref": "", "hi_f_star": ARCHIVED_BASELINES["v15_finer_safe_interval"][1], "hi_kHz": f_star_to_khz(ARCHIVED_BASELINES["v15_finer_safe_interval"][1]),
            "hi_u_ref": "", "verdict": v15_grade["verdict"],
        },
        {
            "item": "v6_original_safe_interval_n20_30_40",
            "lo_f_star": ARCHIVED_BASELINES["v6_original_safe_interval"][0], "lo_kHz": f_star_to_khz(ARCHIVED_BASELINES["v6_original_safe_interval"][0]),
            "lo_u_ref": "", "hi_f_star": ARCHIVED_BASELINES["v6_original_safe_interval"][1], "hi_kHz": f_star_to_khz(ARCHIVED_BASELINES["v6_original_safe_interval"][1]),
            "hi_u_ref": "", "verdict": v6_orig_grade["verdict"],
        },
        {
            "item": "v6_released_rescored_n20_30_40",
            "lo_f_star": ARCHIVED_BASELINES["v6_released_safe_interval"][0], "lo_kHz": f_star_to_khz(ARCHIVED_BASELINES["v6_released_safe_interval"][0]),
            "lo_u_ref": "", "hi_f_star": "", "hi_kHz": "",
            "hi_u_ref": "", "verdict": v6_rel_grade["verdict"],
        },
    ]
    write_csv(FIG_DATA_DIR / "pa12_guarded_interval_comparison.csv", list(guard_rows[0].keys()), guard_rows)

    # 7e. Modal energy summary CSV at key k-points across levels
    mod_rows = []
    for lvl, ck in [("L1_s1", ck_l1), ("L2_s2", ck_l2), ("L3_compact", ck_l3c), ("L3_s3", ck_l3s)]:
        for kid in ["Gamma", "X", "M", "R", "K_gen"]:
            if kid not in ck:
                continue
            r = ck[kid]
            ed = r["energy_decomposition"]
            for b in range(r["nev_closed"]):
                mod_rows.append({
                    "level": lvl,
                    "k_id": kid,
                    "band": b + 1,
                    "f_star": r["f_star"][b],
                    "f_kHz": r["f_kHz"][b],
                    "T_core_frac": ed["T_core_frac"][b],
                    "T_lig_frac": ed["T_lig_frac"][b],
                    "T_core_trans_frac": ed["T_core_trans_frac"][b],
                    "T_core_rot_frac": ed["T_core_rot_frac"][b],
                    "T_core_def_frac": ed["T_core_def_frac"][b],
                    "V_core_frac": "" if ed["V_core_frac"][b] is None else ed["V_core_frac"][b],
                    "V_lig_frac": "" if ed["V_lig_frac"][b] is None else ed["V_lig_frac"][b],
                })
    write_csv(FIG_DATA_DIR / "pa12_modal_energy_summary.csv", list(mod_rows[0].keys()), mod_rows)

    # ------------------------------------------------------------------
    # 8. Consolidate tasks/T07/t07_results.json
    # ------------------------------------------------------------------
    t07_results = {
        "task_id": "T07",
        "cell_specification": {
            "family": "resonator",
            "kind": "sphere_ligaments",
            "c": 0.356522,
            "w": 0.108696,
            "material": PA12_MATERIAL,
            "c_t_m_s": PA12_CT_PHYS_M_S,
            "kHz_per_f_star": PA12_KHZ_PER_FSTAR,
        },
        "archived_claim": ARCHIVED_CLAIM,
        "archived_baselines": ARCHIVED_BASELINES,
        "qualification_gate": qualification_gate,
        "geometry_and_pairing_audit": geom_audit,
        "extrema_by_level_and_subset": extrema_by_level,
        "gamma_X_band7_flatness": gx_flatness,
        "extremum_stability_vs_RX": stability,
        "reference_uncertainty_budget": {
            "winning_k_lo": k_lo_star,
            "winning_k_hi": k_hi_star,
            "L3_s3_win_lo": s3_win_lo,
            "L3_s3_win_hi": s3_win_hi,
            "lower_edge_band6": lo_unc,
            "upper_edge_band7": hi_unc,
        },
        "verdicts": {
            "qualification": "qualified" if qualified_overall else "unqualified_incomplete",
            "archived_claim_35_42_kHz": claim_grade,
            "v15_finer_safe_interval": v15_grade,
            "v6_original_safe_interval": v6_orig_grade,
            "v6_released_rescored_interval": v6_rel_grade,
            "off_path_MR_extremum_stability_L3_compact": "supports" if stability["L3_compact"]["supports_RX_stability"] else "contradicts",
            "off_path_MR_extremum_stability_L3_s3": "supports" if stability["L3_s3"]["supports_RX_stability"] else "contradicts",
            "t19_modal_handoff": "qualified_handoff" if t19_handoff_qualified else "incomplete_handoff",
        },
        "amm_same_k_summary": amm_sum,
        "same_k_net_difference_summary": net_diff_summary,
        "cross_solver_checks": {
            "L1_s1": l1_sum["cross_solver_checks"],
            "L2_s2": l2_sum["cross_solver_checks"],
        },
        "stage_summaries": {
            "L1_s1": {k: v for k, v in l1_sum.items() if k not in ("modal_fields_saved", "multistart_trajectories")},
            "L2_s2": {k: v for k, v in l2_sum.items() if k not in ("modal_fields_saved",)},
            "L3_compact": {k: v for k, v in l3c_sum.items() if k not in ("modal_fields_saved",)},
            "L3_s3": {k: v for k, v in l3s_sum.items() if k not in ("modal_fields_saved",)},
        },
        "modal_handoff_summary": {
            "manifest_file": "tasks/T07/modal_fields/manifest.json",
            "handoff_qualified": t19_handoff_qualified,
            "n_modal_field_files": len(saved_modal_fields),
            "max_m_orthogonality_defect": max_modal_orth_def,
        },
        "figure_data_files": [
            "tasks/T07/figure_data/pa12_dispersion_path.csv",
            "tasks/T07/figure_data/pa12_mesh_convergence.csv",
            "tasks/T07/figure_data/pa12_same_k_net_diffs.csv",
            "tasks/T07/figure_data/pa12_guarded_interval_comparison.csv",
            "tasks/T07/figure_data/pa12_modal_energy_summary.csv",
        ],
    }
    atomic_write_json(T07_DIR / "t07_results.json", t07_results)

    # Print key executive summary to stdout for immediate verification
    print(f"Qualification gate: {t07_results['verdicts']['qualification']}")
    print(f"  Lower edge (band 6 max at {k_lo_star}): L1={lo_unc['e_L1_s1']:.6f} -> L2={lo_unc['e_L2_s2']:.6f} -> L3c={lo_unc['e_L3_compact']:.6f} -> L3s={lo_unc['e_L3_s3']:.6f} ({lo_unc['e_finest_kHz']:.4f} kHz)")
    print(f"    p_obs={lo_unc['p_obs']}, u_mesh={lo_unc['u_mesh']:.6f}, u_sol={lo_unc['u_sol']:.3e}, u_ref={lo_unc['u_ref']:.6f} ({100*lo_unc['u_ref_rel']:.3f}%), I_ref=[{lo_unc['I_ref'][0]:.6f}, {lo_unc['I_ref'][1]:.6f}], e_Rich={lo_unc['e_Rich_diagnostic']}")
    print(f"  Upper edge (band 7 min at {k_hi_star}): L1={hi_unc['e_L1_s1']:.6f} -> L2={hi_unc['e_L2_s2']:.6f} -> L3c={hi_unc['e_L3_compact']:.6f} -> L3s={hi_unc['e_L3_s3']:.6f} ({hi_unc['e_finest_kHz']:.4f} kHz)")
    print(f"    p_obs={hi_unc['p_obs']}, u_mesh={hi_unc['u_mesh']:.6f}, u_sol={hi_unc['u_sol']:.3e}, u_ref={hi_unc['u_ref']:.6f} ({100*hi_unc['u_ref_rel']:.3f}%), I_ref=[{hi_unc['I_ref'][0]:.6f}, {hi_unc['I_ref'][1]:.6f}], e_Rich={hi_unc['e_Rich_diagnostic']}")
    print(f"  Verdicts:")
    print(f"    Claim [35, 42] kHz: {claim_grade['verdict']} (m_lo={claim_grade['lower_edge']['margin_f_star']:+.6f} [{claim_grade['lower_edge']['margin_in_u_ref']:.1f} u_ref], m_hi={claim_grade['upper_edge']['margin_f_star']:+.6f} [{claim_grade['upper_edge']['margin_in_u_ref']:.1f} u_ref])")
    print(f"    v15 safe interval : {v15_grade['verdict']} (m_lo={v15_grade['lower_edge']['margin_f_star']:+.6f} [{v15_grade['lower_edge']['margin_in_u_ref']:.1f} u_ref], m_hi={v15_grade['upper_edge']['margin_f_star']:+.6f} [{v15_grade['upper_edge']['margin_in_u_ref']:.1f} u_ref])")
    print(f"    v6 orig interval  : {v6_orig_grade['verdict']} (m_lo={v6_orig_grade['lower_edge']['margin_f_star']:+.6f} [{v6_orig_grade['lower_edge']['margin_in_u_ref']:.1f} u_ref], m_hi={v6_orig_grade['upper_edge']['margin_f_star']:+.6f} [{v6_orig_grade['upper_edge']['margin_in_u_ref']:.1f} u_ref])")
    print(f"    v6 rel interval   : {v6_rel_grade['verdict']} (m_lo={v6_rel_grade['lower_edge']['margin_f_star']:+.6f} [{v6_rel_grade['lower_edge']['margin_in_u_ref']:.1f} u_ref], upper=withheld)")
    print(f"    R/X stability L3c : {stability['L3_compact']['supports_RX_stability']} (d6={stability['L3_compact']['max_f6_minus_f6R']:.3e}, d7={stability['L3_compact']['f7X_minus_min_f7']:.3e})")
    print(f"    R/X stability L3s : {stability['L3_s3']['supports_RX_stability']} (d6={stability['L3_s3']['max_f6_minus_f6R']:.3e}, d7={stability['L3_s3']['f7X_minus_min_f7']:.3e})")
    print(f"    T19 modal handoff : {t07_results['verdicts']['t19_modal_handoff']} ({len(saved_modal_fields)} files, max orth={max_modal_orth_def:.2e})")


if __name__ == "__main__":
    main()
