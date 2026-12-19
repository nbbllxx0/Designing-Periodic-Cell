"""Stage 5 of Task T20: Pure deterministic post-processing & corner-propagation compiler.

Reads ONLY verified checkpoints under work/tasks/T20/checkpoints/ and immutable archived records,
and writes the three strictly separated output layers:
  - Layer 1: fixed_k_shifts.json & fixed_k_shifts.csv
  - Layer 2: sampled_boundary_shifts.json & sampled_boundary_shifts.csv
  - Layer 3: verdict_effects.json & verdict_effects.csv
  - Master summary: t20_summary.json

Strictly implements Sections 4.4, 5, and 7 of tasks/T20/ANALYSIS_PLAN.md, including:
  - Exact multi-level conforming upper-bound propagation matching scripts/verify/dolfinx/compare.py:159-171;
  - Exact coarse-reference k-set (S_coarse = L[levels_coarse[-1]]) propagation matching compare.py:108-120;
  - Complete claim acceptance checks including claim_inside_finest_gap, reference-uncertainty shifts,
    and net claim margin shifts (M_claim, M_cir, M_fin) under all four C5 bounds;
  - Explicit hist_per_k_available flag on Layer 1 rows (False for checker pencils where archived
    certificates store only level/phase boundaries) and explicit per-decision corner counts.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

T20_DIR = Path(__file__).resolve().parent
if str(T20_DIR) not in sys.path:
    sys.path.insert(0, str(T20_DIR))

import t20_archive as arch  # noqa: E402
import t20_core as core  # noqa: E402


CKPT_DIR = T20_DIR / "checkpoints"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------------
# Layer 1: Fixed-k Shifts across W1, W2, W3, W4
# ---------------------------------------------------------------------------
def collect_layer1() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def add_row(r: dict[str, Any]):
        key = (
            r["stratum"],
            r["case"],
            r["model"],
            r["level"],
            r["phase"],
            r["archive_source"],
            tuple(np.round(r["k_over_pi"], 6).tolist()),
            r["band_1based"],
        )
        if key not in seen_keys:
            seen_keys.add(key)
            rows.append(r)

    # W1
    w1_dir = CKPT_DIR / "W1"
    if w1_dir.exists():
        for p in sorted(w1_dir.glob("W1*.json")):
            if p.name == "w1_summary.json":
                continue
            d = core.load_checkpoint(p)
            if not d or "band_diffs" not in d:
                continue
            for bd in d["band_diffs"]:
                for src in ("dfx", "amm"):
                    s = bd[src]
                    f_lo = bd["f_lo_cert"]
                    f_hi = bd["f_hi_cert"]
                    f_h = s["f_hist"]
                    add_row(
                        {
                            "stratum": "W1",
                            "sub_id": d["sub_id"],
                            "case": d["case"],
                            "model": d["model"],
                            "level": d["level"],
                            "phase": d["phase"],
                            "archive_source": src,
                            "hist_per_k_available": True,
                            "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                            "band_1based": bd["band_1based"],
                            "is_rigid": bd["is_rigid"],
                            "cluster_multiplicity": bd["cluster_multiplicity"],
                            "prior_T15_qualification_overlap": d.get("prior_T15_qualification_overlap", False),
                            "qualified": d.get("qualified", False),
                            "f_hist": f_h,
                            "lam_hist": s["lam_hist"],
                            "rel_res_hist": s["rel_res_hist"],
                            "iters_hist": s["iters_hist"],
                            "f_cert": bd["f_cert"],
                            "f_lo_cert": f_lo,
                            "f_hi_cert": f_hi,
                            "u_idx": bd["u_idx"],
                            "lam_cert": bd["lam_cert"],
                            "lam_lo_cert": bd["lam_lo_cert"],
                            "lam_hi_cert": bd["lam_hi_cert"],
                            "positive_lower_bound_validated": bd["positive_lower_bound_validated"],
                            "rel_res_K": bd["rel_res_K"],
                            "backward_err": bd["backward_err"],
                            "comp_backward_err": bd["comp_backward_err"],
                            "float64_cancel_scale": bd["float64_cancel_scale"],
                            "df_signed": s["df_signed"],
                            "df_shift_lo": (f_lo - f_h) if f_lo is not None else None,
                            "df_shift_hi": f_hi - f_h,
                            "df_abs_max": s["df_abs_max"],
                            "df_rel_hist_norm": s["df_rel_hist_norm"],
                        }
                    )

    # W2
    w2_dir = CKPT_DIR / "W2"
    if w2_dir.exists():
        for p in sorted(w2_dir.glob("W2*.json")):
            if p.name == "w2_summary.json":
                continue
            d = core.load_checkpoint(p)
            if not d or "band_diffs" not in d:
                continue
            for bd in d["band_diffs"]:
                f_lo = bd["f_lo_cert"]
                f_hi = bd["f_hi_cert"]
                f_h = bd["f_hist"]
                add_row(
                    {
                        "stratum": "W2",
                        "sub_id": d["sub_id"],
                        "case": d["case"],
                        "model": d["model"],
                        "level": d["level"],
                        "phase": d["phase"],
                        "archive_source": "dfx",
                        "hist_per_k_available": True,
                        "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                        "band_1based": bd["band_1based"],
                        "is_rigid": bd["is_rigid"],
                        "cluster_multiplicity": bd["cluster_multiplicity"],
                        "prior_T15_qualification_overlap": d.get("prior_T15_qualification_overlap", False),
                        "qualified": d.get("qualified", False),
                        "f_hist": f_h,
                        "lam_hist": bd["lam_hist"],
                        "rel_res_hist": bd["rel_res_hist"],
                        "iters_hist": bd["iters_hist"],
                        "f_cert": bd["f_cert"],
                        "f_lo_cert": f_lo,
                        "f_hi_cert": f_hi,
                        "u_idx": bd["u_idx"],
                        "lam_cert": bd["lam_cert"],
                        "lam_lo_cert": bd["lam_lo_cert"],
                        "lam_hi_cert": bd["lam_hi_cert"],
                        "positive_lower_bound_validated": bd["positive_lower_bound_validated"],
                        "rel_res_K": bd["rel_res_K"],
                        "backward_err": bd["backward_err"],
                        "comp_backward_err": bd["comp_backward_err"],
                        "float64_cancel_scale": bd["float64_cancel_scale"],
                        "df_signed": bd["df_signed"],
                        "df_shift_lo": (f_lo - f_h) if f_lo is not None else None,
                        "df_shift_hi": f_hi - f_h,
                        "df_abs_max": bd["df_abs_max"],
                        "df_rel_hist_norm": bd["df_rel_hist_norm"],
                    }
                )

    # W3 & W4 Q2 pencils and AMM checker pencils
    for strat in ("W3", "W4"):
        pdir = CKPT_DIR / strat / "pencils_q2"
        if pdir.exists():
            for p in sorted(pdir.glob("*.json")):
                d = core.load_checkpoint(p)
                if not d or not d.get("qualified"):
                    continue
                for side_key in ("lo", "hi"):
                    bd = d.get(side_key)
                    if not bd:
                        continue
                    f_lo = bd["f_lo_cert"]
                    f_hi = bd["f_hi_cert"]
                    f_h = bd["f_hist"]
                    add_row(
                        {
                            "stratum": strat,
                            "sub_id": f"{strat}_q2",
                            "case": d["case"],
                            "model": d["model"],
                            "level": d["level"],
                            "phase": d["phase"],
                            "archive_source": "dfx",
                            "hist_per_k_available": True,
                            "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                            "band_1based": bd["band_1based"],
                            "is_rigid": False,
                            "cluster_multiplicity": bd["cluster_multiplicity"],
                            "prior_T15_qualification_overlap": d.get("prior_T15_qualification_overlap", False),
                            "qualified": d.get("qualified", False),
                            "f_hist": f_h,
                            "lam_hist": bd["lam_hist"],
                            "rel_res_hist": bd["rel_res_hist"],
                            "iters_hist": bd["iters_hist"],
                            "f_cert": bd["f_cert"],
                            "f_lo_cert": f_lo,
                            "f_hi_cert": f_hi,
                            "u_idx": bd["u_idx"],
                            "lam_cert": bd["lam_cert"],
                            "lam_lo_cert": bd["lam_lo_cert"],
                            "lam_hi_cert": bd["lam_hi_cert"],
                            "positive_lower_bound_validated": bd["positive_lower_bound_validated"],
                            "rel_res_K": bd["rel_res_K"],
                            "backward_err": bd["backward_err"],
                            "comp_backward_err": bd["comp_backward_err"],
                            "float64_cancel_scale": bd["float64_cancel_scale"],
                            "df_signed": bd["df_signed"],
                            "df_shift_lo": (f_lo - f_h) if f_lo is not None else None,
                            "df_shift_hi": f_hi - f_h,
                            "df_abs_max": bd["df_abs_max"],
                            "df_rel_hist_norm": bd["df_rel_hist_norm"],
                        }
                    )

        # Note: Archived AMM checker certificates store only level/phase boundary values
        # (not per-k frequencies), so these rows record certified per-k frequencies/brackets
        # with hist_per_k_available=False; checker historical shifts live in Layer 2 (boundaries)
        # and Layer 3 (propagated guarded endpoints).
        adir = CKPT_DIR / strat / "pencils_amm"
        if adir.exists():
            for p in sorted(adir.glob("*.json")):
                d = core.load_checkpoint(p)
                if not d or not d.get("qualified"):
                    continue
                for side_key in ("lo", "hi"):
                    bd = d.get(side_key)
                    if not bd:
                        continue
                    add_row(
                        {
                            "stratum": strat,
                            "sub_id": f"{strat}_amm",
                            "case": d["case"],
                            "model": d["model"],
                            "level": d["level"],
                            "phase": d["phase"],
                            "archive_source": "amm_checker_pencil",
                            "hist_per_k_available": False,
                            "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                            "band_1based": bd["band_1based"],
                            "is_rigid": False,
                            "cluster_multiplicity": bd["cluster_multiplicity"],
                            "prior_T15_qualification_overlap": False,
                            "qualified": d.get("qualified", False),
                            "f_hist": None,
                            "lam_hist": None,
                            "rel_res_hist": None,
                            "iters_hist": None,
                            "f_cert": bd["f_cert"],
                            "f_lo_cert": bd["f_lo_cert"],
                            "f_hi_cert": bd["f_hi_cert"],
                            "u_idx": bd["u_idx"],
                            "lam_cert": bd["lam_cert"],
                            "lam_lo_cert": bd["lam_lo_cert"],
                            "lam_hi_cert": bd["lam_hi_cert"],
                            "positive_lower_bound_validated": bd["positive_lower_bound_validated"],
                            "rel_res_K": bd["rel_res_K"],
                            "backward_err": bd["backward_err"],
                            "comp_backward_err": bd["comp_backward_err"],
                            "float64_cancel_scale": bd["float64_cancel_scale"],
                            "df_signed": None,
                            "df_shift_lo": None,
                            "df_shift_hi": None,
                            "df_abs_max": None,
                            "df_rel_hist_norm": None,
                        }
                    )

    return rows


# ---------------------------------------------------------------------------
# Helper: Construct verified S_coarse domain matching compare.py:108-120
# ---------------------------------------------------------------------------
def build_s_coarse_domain(
    a: dict[str, Any],
    n: int,
    q2_dom_n: dict[str, Any],
    strat: str,
) -> dict[str, Any]:
    """Compute certified boundary summary on ks_coarse = L[levels_coarse[-1]]['records']
    for level n in levels_coarse, strictly verifying that every unsolved k in ks_coarse
    was Sylvester-inertia-excluded against bounds at least as strong as S_coarse's certified bounds.
    """
    nb = int(a["below_band"])
    recs_all = arch.dedup_records(a["q2_levels"][n]["records"])
    ks_coarse = a["ks_coarse"]
    sc_indices = [i for i, r in enumerate(recs_all) if arch.k_in_list(r["k"], ks_coarse)]
    pdir = CKPT_DIR / strat / "pencils_q2"

    solved_sc: dict[int, dict[str, Any]] = {}
    for i in sc_indices:
        k_tag = arch.k_key_str(recs_all[i]["k"])
        ckp = pdir / f"{a['case']}_n{n}_k{i:02d}_{k_tag}.json"
        if ckp.exists():
            d = core.load_checkpoint(ckp)
            if d and d.get("qualified"):
                solved_sc[i] = d

    # Historical extrema on S_coarse
    i_lo_h = max(sc_indices, key=lambda i: recs_all[i]["f"][nb - 1])
    i_hi_h = min(sc_indices, key=lambda i: recs_all[i]["f"][nb])
    e_lo_hist = float(recs_all[i_lo_h]["f"][nb - 1])
    e_hi_hist = float(recs_all[i_hi_h]["f"][nb])
    k_lo_hist = (np.asarray(recs_all[i_lo_h]["k"]) / np.pi).tolist()
    k_hi_hist = (np.asarray(recs_all[i_hi_h]["k"]) / np.pi).tolist()

    if not solved_sc:
        return {"domain": "S_coarse", "n_k": len(sc_indices), "competing_k_resolved": False}

    dom_solved = list(solved_sc.values())
    e_lo_minus = max(float(s["lo"]["f_lo_cert"]) for s in dom_solved)
    e_lo_plus = max(float(s["lo"]["f_hi_cert"]) for s in dom_solved)
    s_lo_best = max(dom_solved, key=lambda s: float(s["lo"]["f_cert"]))
    e_lo_cert = float(s_lo_best["lo"]["f_cert"])
    k_lo_cert = s_lo_best["k_over_pi"]

    e_hi_minus = min(float(s["hi"]["f_lo_cert"]) for s in dom_solved)
    e_hi_plus = min(float(s["hi"]["f_hi_cert"]) for s in dom_solved)
    s_hi_best = min(dom_solved, key=lambda s: float(s["hi"]["f_cert"]))
    e_hi_cert = float(s_hi_best["hi"]["f_cert"])
    k_hi_cert = s_hi_best["k_over_pi"]

    # Verify every unsolved k in sc_indices was rigorously excluded at thresholds valid for S_coarse:
    #   excluded_lo at f_lo_test <= e_lo_minus proves f_nb(k) < f_lo_test <= e_lo_minus(S_coarse)
    #   excluded_hi at f_hi_test >= e_hi_plus  proves f_{nb+1}(k) > f_hi_test >= e_hi_plus(S_coarse)
    excluded_map = q2_dom_n.get("excluded_k") or {}
    unsolved_sc = [i for i in sc_indices if i not in solved_sc]
    all_excl_valid = True
    for i in unsolved_sc:
        ex = excluded_map.get(str(i))
        if not ex or not (ex.get("excluded_lo") and ex.get("excluded_hi")):
            all_excl_valid = False
            break
        if float(ex["f_lo_test"]) > e_lo_minus + 1e-15 or float(ex["f_hi_test"]) < e_hi_plus - 1e-15:
            all_excl_valid = False
            break

    resolved = bool(all_excl_valid and (len(solved_sc) + len(unsolved_sc) == len(sc_indices)))
    lo_overlap = sum(1 for s in dom_solved if float(s["lo"]["f_hi_cert"]) >= e_lo_minus) > 1
    hi_overlap = sum(1 for s in dom_solved if float(s["hi"]["f_lo_cert"]) <= e_hi_plus) > 1

    return {
        "domain": "S_coarse",
        "n_k": len(sc_indices),
        "n_solved": len(solved_sc),
        "n_solved_qualified": len(solved_sc),
        "n_inertia_excluded": len(unsolved_sc) if all_excl_valid else 0,
        "competing_k_resolved": resolved,
        "lo": {
            "e_hist": e_lo_hist,
            "k_hist_over_pi": k_lo_hist,
            "e_cert": e_lo_cert if resolved else None,
            "e_lo_cert": e_lo_minus if resolved else None,
            "e_hi_cert": e_lo_plus if resolved else None,
            "u_idx": 0.5 * (e_lo_plus - e_lo_minus) if resolved else None,
            "k_cert_over_pi": k_lo_cert if resolved else None,
            "de_signed": (e_lo_cert - e_lo_hist) if resolved else None,
            "de_abs_max": max(abs(e_lo_plus - e_lo_hist), abs(e_lo_minus - e_lo_hist)) if resolved else None,
            "extremizer_changed": (not np.allclose(k_lo_cert, k_lo_hist, atol=1e-7)) if resolved else None,
            "competing_k_overlap": lo_overlap if resolved else None,
        },
        "hi": {
            "e_hist": e_hi_hist,
            "k_hist_over_pi": k_hi_hist,
            "e_cert": e_hi_cert if resolved else None,
            "e_lo_cert": e_hi_minus if resolved else None,
            "e_hi_cert": e_hi_plus if resolved else None,
            "u_idx": 0.5 * (e_hi_plus - e_hi_minus) if resolved else None,
            "k_cert_over_pi": k_hi_cert if resolved else None,
            "de_signed": (e_hi_cert - e_hi_hist) if resolved else None,
            "de_abs_max": max(abs(e_hi_plus - e_hi_hist), abs(e_hi_minus - e_hi_hist)) if resolved else None,
            "extremizer_changed": (not np.allclose(k_hi_cert, k_hi_hist, atol=1e-7)) if resolved else None,
            "competing_k_overlap": hi_overlap if resolved else None,
        },
    }


# ---------------------------------------------------------------------------
# Layer 2: Sampled-Boundary Shifts across W3 & W4 (S_ref, S_all, S_coarse, K37, edge_k_kept)
# ---------------------------------------------------------------------------
def collect_layer2() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strat in ("W3", "W4"):
        sdir = CKPT_DIR / strat
        if not sdir.exists():
            continue
        # Q2 domain files
        for p in sorted(sdir.glob("*_q2_n*_domain.json")):
            d = core.load_checkpoint(p)
            if not d:
                continue
            a = arch.load_case_archive(d["case"])
            dom_pairs: list[tuple[str, dict[str, Any]]] = []
            for dom_key in ("S_ref", "S_all"):
                dom = d.get(dom_key)
                if dom and dom.get("n_k", 0) > 0:
                    dom_pairs.append((dom_key, dom))
            if a["levels_coarse"] != a["levels_ref"] and int(d["level"]) in a["levels_coarse"]:
                sc_dom = build_s_coarse_domain(a, int(d["level"]), d, strat)
                if sc_dom.get("n_k", 0) > 0:
                    dom_pairs.append(("S_coarse", sc_dom))

            for dom_key, dom in dom_pairs:
                for side in ("lo", "hi"):
                    sb_d = dom[side]
                    rows.append(
                        {
                            "stratum": strat,
                            "case": d["case"],
                            "model": d["model"],
                            "level": d["level"],
                            "phase": 0.0,
                            "domain": dom_key,
                            "side": side,
                            "n_k": dom["n_k"],
                            "n_solved": dom["n_solved"],
                            "n_inertia_excluded": dom["n_inertia_excluded"],
                            "competing_k_resolved": dom["competing_k_resolved"],
                            "e_hist": sb_d.get("e_hist"),
                            "k_hist_over_pi": [round(x, 6) for x in sb_d["k_hist_over_pi"]] if sb_d.get("k_hist_over_pi") else None,
                            "e_cert": sb_d.get("e_cert"),
                            "e_lo_cert": sb_d.get("e_lo_cert"),
                            "e_hi_cert": sb_d.get("e_hi_cert"),
                            "u_idx": sb_d.get("u_idx"),
                            "k_cert_over_pi": [round(x, 6) for x in sb_d["k_cert_over_pi"]] if sb_d.get("k_cert_over_pi") else None,
                            "de_signed": sb_d.get("de_signed"),
                            "de_abs_max": sb_d.get("de_abs_max"),
                            "extremizer_changed": sb_d.get("extremizer_changed"),
                            "competing_k_overlap": sb_d.get("competing_k_overlap"),
                        }
                    )
        # AMM checker files
        for p in sorted(sdir.glob("*_amm_checker.json")):
            d = core.load_checkpoint(p)
            if not d:
                continue
            n1, n2, n3 = d["amm_ns"]
            for lvl_k, lrec in sorted(d["levels"].items(), key=lambda kv: int(kv[0])):
                if not lrec.get("edges_computed", True):
                    continue
                dom_name = "K37" if int(lvl_k) in (n1, n2) else "edge_k_kept"
                for side in ("lo", "hi"):
                    sb_d = lrec[side]
                    rows.append(
                        {
                            "stratum": strat,
                            "case": d["case"],
                            "model": "amm_hex8i",
                            "level": int(lvl_k),
                            "phase": 0.0,
                            "domain": dom_name,
                            "side": side,
                            "n_k": lrec["n_k"],
                            "n_solved": lrec["n_solved"],
                            "n_inertia_excluded": lrec["n_inertia_excluded"],
                            "competing_k_resolved": lrec["competing_k_resolved"],
                            "e_hist": sb_d.get("e_hist"),
                            "k_hist_over_pi": None,
                            "e_cert": sb_d.get("e_cert"),
                            "e_lo_cert": sb_d.get("e_lo_cert"),
                            "e_hi_cert": sb_d.get("e_hi_cert"),
                            "u_idx": sb_d.get("u_idx"),
                            "k_cert_over_pi": [round(x, 6) for x in sb_d["k_cert_over_pi"]] if sb_d.get("k_cert_over_pi") else None,
                            "de_signed": sb_d.get("de_signed"),
                            "de_abs_max": sb_d.get("de_abs_max"),
                            "extremizer_changed": None,
                            "competing_k_overlap": None,
                        }
                    )
            for ph_k, prec in sorted(d["phases"].items(), key=lambda kv: float(kv[0])):
                for side in ("lo", "hi"):
                    sb_d = prec[side]
                    rows.append(
                        {
                            "stratum": strat,
                            "case": d["case"],
                            "model": "amm_hex8i",
                            "level": d["amm_phase_n"],
                            "phase": float(ph_k),
                            "domain": "edge_k_kept",
                            "side": side,
                            "n_k": prec["n_k"],
                            "n_solved": prec["n_solved"],
                            "n_inertia_excluded": 0,
                            "competing_k_resolved": prec["competing_k_resolved"],
                            "e_hist": sb_d.get("e_hist"),
                            "k_hist_over_pi": None,
                            "e_cert": sb_d.get("e_cert"),
                            "e_lo_cert": sb_d.get("e_lo_cert"),
                            "e_hi_cert": sb_d.get("e_hi_cert"),
                            "u_idx": sb_d.get("u_idx"),
                            "k_cert_over_pi": [round(x, 6) for x in sb_d["k_cert_over_pi"]] if sb_d.get("k_cert_over_pi") else None,
                            "de_signed": sb_d.get("de_signed"),
                            "de_abs_max": sb_d.get("de_abs_max"),
                            "extremizer_changed": None,
                            "competing_k_overlap": None,
                        }
                    )
    return rows


# ---------------------------------------------------------------------------
# Layer 3: Exact 8-Corner Ref + 32-Corner Guard + Joint Verdict Propagation
# ---------------------------------------------------------------------------
def propagate_reference_8corners(
    levels: list[int],
    q2_domains: dict[int, dict[str, Any]],
    side: str,
    dom_key: str = "S_ref",
) -> dict[str, Any]:
    h = [1.0 / n for n in levels]
    resolved_all = all(
        (n in q2_domains) and (dom_key in q2_domains[n]) and bool(q2_domains[n][dom_key].get("competing_k_resolved"))
        for n in levels
    )
    E_hist = [float(q2_domains[n][dom_key][side]["e_hist"]) for n in levels if n in q2_domains and dom_key in q2_domains[n]]
    ref_hist = arch.extrapolate_ref(h, E_hist) if len(E_hist) == 3 else None

    if not resolved_all:
        missing = [
            n
            for n in levels
            if (n not in q2_domains) or (dom_key not in q2_domains[n]) or (not q2_domains[n][dom_key].get("competing_k_resolved"))
        ]
        return {
            "resolved": False,
            "unresolved_levels": missing,
            "ref_hist": ref_hist,
            "ref_branch_invariant": False,
        }

    E_pt = [float(q2_domains[n][dom_key][side]["e_cert"]) for n in levels]
    E_iv = [
        (float(q2_domains[n][dom_key][side]["e_lo_cert"]), float(q2_domains[n][dom_key][side]["e_hi_cert"]))
        for n in levels
    ]
    ref_pt = arch.extrapolate_ref(h, E_pt)

    corners = []
    for bits in itertools.product((0, 1), repeat=3):
        Ec = [E_iv[j][bits[j]] for j in range(3)]
        corners.append(arch.extrapolate_ref(h, Ec))

    exts = [c["ext"] for c in corners]
    us = [c["u"] for c in corners]
    branches = {(c["mode"], c["p_clip"]) for c in corners}
    hist_branch = (ref_hist["mode"], ref_hist["p_clip"])
    pt_branch = (ref_pt["mode"], ref_pt["p_clip"])
    branch_inv = bool(len(branches) == 1 and pt_branch == hist_branch)

    ext_min, ext_max = min(exts), max(exts)
    u_min, u_max = min(us), max(us)
    return {
        "resolved": True,
        "levels": levels,
        "domain": dom_key,
        "ref_hist": ref_hist,
        "ref_cert": ref_pt,
        "ext_min": ext_min,
        "ext_max": ext_max,
        "u_min": u_min,
        "u_max": u_max,
        "d_ext_signed": ref_pt["ext"] - ref_hist["ext"],
        "d_ext_abs_max": max(abs(ext_max - ref_hist["ext"]), abs(ext_min - ref_hist["ext"])),
        "u_idx_prop_ext": 0.5 * (ext_max - ext_min),
        "d_u_signed": ref_pt["u"] - ref_hist["u"],
        "d_u_abs_max": max(abs(u_max - ref_hist["u"]), abs(u_min - ref_hist["u"])),
        "u_idx_prop_u": 0.5 * (u_max - u_min),
        "ref_branch_hist": list(hist_branch),
        "ref_branch_cert": list(pt_branch),
        "ref_branch_invariant": branch_inv,
        "corners": corners,
    }


def propagate_guard_32corners(
    amm_ck: dict[str, Any],
    side: str,
    rule: str,
) -> dict[str, Any]:
    n1, n2, n3 = amm_ck["amm_ns"]
    lv = amm_ck["levels"]
    ph = amm_ck["phases"]

    # Check if historical edges even exist (e.g. ho_cb_c0.4759 failed claim counts, no edges)
    if not lv.get(str(n1), {}).get("edges_computed", False):
        return {
            "resolved": True,
            "has_edges": False,
            "rule": rule,
            "s_hist": None,
            "s_cert": None,
            "guard_branch_invariant": True,
            "edge_k_kept_stable": True,
            "corners": [(None, {"branch": "claim_count_failed", "p_cap": "none"})],
        }

    req_blocks = [lv.get(str(n1)), lv.get(str(n2)), lv.get(str(n3)), ph.get("0.25"), ph.get("0.5")]
    all_res = all(b is not None and bool(b.get("competing_k_resolved")) for b in req_blocks)
    kept_stab_rec = lv[str(n2)].get("edge_k_kept_stability") or {}
    if kept_stab_rec:
        if side == "lo":
            kept_stable = bool(kept_stab_rec.get("lo_best_in_kept", True) and not kept_stab_rec.get("lo_outside_overlap", False))
        else:
            kept_stable = bool(kept_stab_rec.get("hi_best_in_kept", True) and not kept_stab_rec.get("hi_outside_overlap", False))
    else:
        kept_stable = True

    f_hist = [float(lv[str(n)][side]["e_hist"]) for n in (n1, n2, n3)]
    ph_hist = [float(lv[str(n2)][side]["e_hist"]), float(ph["0.25"][side]["e_hist"]), float(ph["0.5"][side]["e_hist"])]
    s_hist, info_hist = arch.edge_guard_eval([n1, n2, n3], f_hist, ph_hist, side, rule=rule)

    if not all_res:
        return {
            "resolved": False,
            "has_edges": True,
            "rule": rule,
            "s_hist": s_hist,
            "info_hist": info_hist,
            "guard_branch_invariant": False,
            "edge_k_kept_stable": kept_stable,
        }

    f_pt = [float(lv[str(n)][side]["e_cert"]) for n in (n1, n2, n3)]
    ph_pt = [float(lv[str(n2)][side]["e_cert"]), float(ph["0.25"][side]["e_cert"]), float(ph["0.5"][side]["e_cert"])]
    s_pt, info_pt = arch.edge_guard_eval([n1, n2, n3], f_pt, ph_pt, side, rule=rule)

    # 5 independent edge inputs: (e_n1, e_n2, e_n3, e_ph25, e_ph50); note phase_edges[0] == e_n2!
    ivs = [
        (float(lv[str(n1)][side]["e_lo_cert"]), float(lv[str(n1)][side]["e_hi_cert"])),
        (float(lv[str(n2)][side]["e_lo_cert"]), float(lv[str(n2)][side]["e_hi_cert"])),
        (float(lv[str(n3)][side]["e_lo_cert"]), float(lv[str(n3)][side]["e_hi_cert"])),
        (float(ph["0.25"][side]["e_lo_cert"]), float(ph["0.25"][side]["e_hi_cert"])),
        (float(ph["0.5"][side]["e_lo_cert"]), float(ph["0.5"][side]["e_hi_cert"])),
    ]
    corners = []
    for bits in itertools.product((0, 1), repeat=5):
        e1, e2, e3, p25, p50 = [ivs[j][bits[j]] for j in range(5)]
        sc, ic = arch.edge_guard_eval([n1, n2, n3], [e1, e2, e3], [e2, p25, p50], side, rule=rule)
        ic = dict(ic)
        ic["edges_all"] = [e1, e2, e3, e2, p25, p50]
        corners.append((sc, ic))

    branches = {(ic["branch"], ic["p_cap"]) for _, ic in corners}
    b_hist = (info_hist["branch"], info_hist["p_cap"])
    b_pt = (info_pt["branch"], info_pt["p_cap"])
    branch_inv = bool(len(branches) == 1 and b_pt == b_hist and kept_stable)

    s_vals = [sc for sc, _ in corners if sc is not None]
    if len(s_vals) == len(corners) and s_hist is not None and s_pt is not None:
        s_min, s_max = min(s_vals), max(s_vals)
        d_s_signed = s_pt - s_hist
        d_s_abs_max = max(abs(s_max - s_hist), abs(s_min - s_hist))
        u_prop_s = 0.5 * (s_max - s_min)
    else:
        s_min = min(s_vals) if s_vals else None
        s_max = max(s_vals) if s_vals else None
        d_s_signed = None
        d_s_abs_max = None
        u_prop_s = None

    return {
        "resolved": True,
        "has_edges": True,
        "rule": rule,
        "s_hist": s_hist,
        "info_hist": info_hist,
        "s_cert": s_pt,
        "info_cert": info_pt,
        "s_min": s_min,
        "s_max": s_max,
        "d_s_signed": d_s_signed,
        "d_s_abs_max": d_s_abs_max,
        "u_idx_prop_s": u_prop_s,
        "guard_branch_hist": list(b_hist),
        "guard_branch_cert": list(b_pt),
        "edge_k_kept_stable": kept_stable,
        "guard_branch_invariant": branch_inv,
        "corners": corners,
        "edges_all_hist": f_hist + ph_hist,
        "edges_all_cert": f_pt + ph_pt,
    }


def evaluate_edge_decision(
    case: str,
    stratum: str,
    side: str,
    rule: str,
    ref_prop: dict[str, Any],
    grd_prop: dict[str, Any],
    a: dict[str, Any],
    ub_ck: dict[str, Any] | None,
) -> dict[str, Any]:
    """Strict Section 7 classification across all reference x guard joint corners
    (8 x 32 = 256 when checker edges exist; 8 x 1 = 8 on claim-count-failing cells)."""
    rh = ref_prop.get("ref_hist")
    sh = grd_prop.get("s_hist")
    v_hist, m_hist = arch.grading_margin(side, sh, rh["ext"], rh["u"]) if rh else (None, None)
    m_eff_hist = min(m_hist, rh["u"]) if (m_hist is not None and m_hist > 0) else (rh["u"] if rh else None)

    if not ref_prop.get("resolved"):
        return {
            "stratum": stratum,
            "case": case,
            "side": side,
            "rule": rule,
            "outcome": "unresolved",
            "unresolved_reason": f"unresolved_ref_levels:{ref_prop.get('unresolved_levels')}",
            "verdict_hist": v_hist,
            "m_grade_hist": m_hist,
            "u_ref_hist": rh["u"] if rh else None,
            "m_eff_gov": m_eff_hist,
        }
    if not grd_prop.get("resolved"):
        return {
            "stratum": stratum,
            "case": case,
            "side": side,
            "rule": rule,
            "outcome": "unresolved",
            "unresolved_reason": "unresolved_checker_domain",
            "verdict_hist": v_hist,
            "m_grade_hist": m_hist,
            "u_ref_hist": rh["u"],
            "m_eff_gov": m_eff_hist,
        }

    # Certified point verdict and margin
    rc = ref_prop["ref_cert"]
    sc = grd_prop.get("s_cert")
    v_cert, m_cert = arch.grading_margin(side, sc, rc["ext"], rc["u"])
    m_eff_cert = min(m_cert, rc["u"]) if (m_cert is not None and m_cert > 0) else rc["u"]
    m_eff_gov = min(m_eff_hist, m_eff_cert) if (m_eff_hist is not None and m_eff_cert is not None) else m_eff_hist
    tau = 0.10 * m_eff_gov if (m_eff_gov is not None and m_eff_gov > 0) else None

    # Exact reference x guard joint corners (8 x 32 = 256 when checker edges exist; 8 x 1 = 8 otherwise)
    n_ref_corners = len(ref_prop["corners"])
    n_guard_corners = len(grd_prop["corners"])
    n_joint_corners = n_ref_corners * n_guard_corners

    joint_verdicts: set[str] = set()
    joint_margins: list[float] = []
    for rc_c in ref_prop["corners"]:
        for sc_c, _ in grd_prop["corners"]:
            vc, mc = arch.grading_margin(side, sc_c, rc_c["ext"], rc_c["u"])
            joint_verdicts.add(vc)
            if mc is not None:
                joint_margins.append(mc)

    verdict_unchanged = bool(len(joint_verdicts) == 1 and v_cert == v_hist)

    # Margin shifts
    if m_hist is not None and m_cert is not None and joint_margins:
        m_min, m_max = min(joint_margins), max(joint_margins)
        d_m_signed = m_cert - m_hist
        d_m_abs_max = max(abs(m_max - m_hist), abs(m_min - m_hist))
        u_prop_m = 0.5 * (m_max - m_min)
    else:
        d_m_signed = None
        d_m_abs_max = None
        u_prop_m = None

    # Rigorous multi-level conforming upper-bound checks on exact-box models
    # Strictly matches scripts/verify/dolfinx/compare.py:159-171 (per-k min over all levels, then max/min over k)
    rig_check = None
    if a["model"] == "exact" and sh is not None and grd_prop.get("s_min") is not None:
        if ub_ck is None or not ub_ck.get("competing_k_resolved"):
            rig_check = {
                "name": "rigorous_lo_sound_at_sampled_k" if side == "lo" else "rigorous_hi_unsound",
                "resolved": False,
                "unchanged": False,
            }
        else:
            ub_s = ub_ck[side]
            ub_h = float(ub_s["ub_hist"])
            ub_c = float(ub_s["ub_cert"])
            ub_lo = float(ub_s["ub_lo_cert"])
            ub_hi = float(ub_s["ub_hi_cert"])
            if side == "lo":
                rig_hist = bool(sh >= ub_h)
                rig_cert = bool(sc >= ub_c)
                rig_all_corners = {bool(sc_c >= ub_hi) for sc_c, _ in grd_prop["corners"] if sc_c is not None} | {
                    bool(sc_c >= ub_lo) for sc_c, _ in grd_prop["corners"] if sc_c is not None
                }
                rig_name = "rigorous_lo_sound_at_sampled_k"
                rig_margin_hist = float(sh - ub_h)
                rig_margin_cert = float(sc - ub_c)
            else:
                rig_hist = bool(sh > ub_h)
                rig_cert = bool(sc > ub_c)
                rig_all_corners = {bool(sc_c > ub_hi) for sc_c, _ in grd_prop["corners"] if sc_c is not None} | {
                    bool(sc_c > ub_lo) for sc_c, _ in grd_prop["corners"] if sc_c is not None
                }
                rig_name = "rigorous_hi_unsound"
                rig_margin_hist = float(sh - ub_h)
                rig_margin_cert = float(sc - ub_c)

            # Verify bit-for-bit match against archived compare.py on V1c cells under G-Hist
            if stratum == "W4" and rule == "G-Hist":
                sj = arch.load_json(arch.DFX_DIR / f"{case}.json")
                assert abs(ub_h - float(sj["upper_bounds_over_sampled_k"][side])) <= 1e-15
                assert rig_hist == bool(sj[rig_name]), f"rig_hist mismatch on {case} {side}"

            rig_check = {
                "name": rig_name,
                "resolved": True,
                "n_k_union": int(ub_ck["n_k_union"]),
                "ub_hist": ub_h,
                "ub_cert": ub_c,
                "ub_lo_cert": ub_lo,
                "ub_hi_cert": ub_hi,
                "dub_signed": float(ub_s["dub_signed"]),
                "dub_abs_max": float(ub_s["dub_abs_max"]),
                "u_idx_ub": float(ub_s["u_idx"]),
                "hist": rig_hist,
                "cert": rig_cert,
                "cert_corners": sorted(rig_all_corners),
                "unchanged": bool(rig_all_corners == {rig_hist} and rig_cert == rig_hist),
                "rig_margin_hist": rig_margin_hist,
                "rig_margin_cert": rig_margin_cert,
            }

    # Section 7 decision rule
    c2_ub_ok = (rig_check is None) or bool(rig_check.get("resolved", True))
    c3_branch = bool(ref_prop["ref_branch_invariant"] and grd_prop["guard_branch_invariant"])
    c4_verdict = bool(verdict_unchanged and (rig_check is None or rig_check["unchanged"]))

    # Collect all quantities subject to <= 0.10 * M_eff (C5)
    signed_mags = [abs(ref_prop["d_ext_signed"]), abs(ref_prop["d_u_signed"])]
    abs_maxes = [ref_prop["d_ext_abs_max"], ref_prop["d_u_abs_max"]]
    u_props = [ref_prop["u_idx_prop_ext"], ref_prop["u_idx_prop_u"]]
    combined = [
        abs(ref_prop["d_ext_signed"]) + ref_prop["u_idx_prop_ext"],
        abs(ref_prop["d_u_signed"]) + ref_prop["u_idx_prop_u"],
    ]
    if grd_prop.get("d_s_signed") is not None:
        signed_mags.append(abs(grd_prop["d_s_signed"]))
        abs_maxes.append(grd_prop["d_s_abs_max"])
        u_props.append(grd_prop["u_idx_prop_s"])
        combined.append(abs(grd_prop["d_s_signed"]) + grd_prop["u_idx_prop_s"])
    if d_m_signed is not None:
        signed_mags.append(abs(d_m_signed))
        abs_maxes.append(d_m_abs_max)
        u_props.append(u_prop_m)
        combined.append(abs(d_m_signed) + u_prop_m)
    if rig_check is not None and rig_check.get("resolved"):
        signed_mags.append(abs(rig_check["dub_signed"]))
        abs_maxes.append(rig_check["dub_abs_max"])
        u_props.append(rig_check["u_idx_ub"])
        combined.append(abs(rig_check["dub_signed"]) + rig_check["u_idx_ub"])

    max_signed = max(signed_mags)
    max_abs = max(abs_maxes)
    max_u_prop = max(u_props)
    max_combined = max(combined)
    ratio_max_to_tau = (max_combined / tau) if (tau is not None and tau > 0) else None

    unresolved_reason = None
    if not c2_ub_ok:
        outcome = "unresolved"
        unresolved_reason = "unresolved_multilevel_upper_bound"
    elif not c3_branch:
        if not grd_prop.get("edge_k_kept_stable", True):
            outcome = "unresolved"
            unresolved_reason = "unresolved_competing_k_kept_flip"
        elif not grd_prop["guard_branch_invariant"]:
            if grd_prop["guard_branch_cert"] != grd_prop["guard_branch_hist"] and len({(ic["branch"], ic["p_cap"]) for _, ic in grd_prop["corners"]}) == 1:
                outcome = "affected_verdict_changed"
            else:
                outcome = "unresolved"
                unresolved_reason = "unresolved_guard_branch"
        else:
            outcome = "unresolved"
            unresolved_reason = "unresolved_ref_branch"
    elif not c4_verdict:
        if len(joint_verdicts) == 1 and v_cert != v_hist:
            outcome = "affected_verdict_changed"
        else:
            outcome = "unresolved"
            unresolved_reason = "uncertainty_straddles_verdict_boundary"
    elif tau is None or tau <= 0:
        outcome = "unresolved"
        unresolved_reason = "nonpositive_margin_denominator"
    elif max_signed > tau:
        outcome = "affected_margin_exceeded"
    elif max_abs <= tau and max_u_prop <= tau and max_combined <= tau:
        outcome = "unaffected"
    else:
        outcome = "unresolved"
        unresolved_reason = "uncertainty_straddles_threshold"

    return {
        "stratum": stratum,
        "case": case,
        "side": side,
        "rule": rule,
        "outcome": outcome,
        "unresolved_reason": unresolved_reason,
        "n_ref_corners": n_ref_corners,
        "n_guard_corners": n_guard_corners,
        "n_joint_corners": n_joint_corners,
        "verdict_hist": v_hist,
        "verdict_cert": v_cert,
        "verdict_corners": sorted(joint_verdicts),
        "ref_branch_invariant": ref_prop["ref_branch_invariant"],
        "guard_branch_invariant": grd_prop["guard_branch_invariant"],
        "edge_k_kept_stable": grd_prop.get("edge_k_kept_stable"),
        "ext_hist": rh["ext"],
        "ext_cert": rc["ext"],
        "d_ext_signed": ref_prop["d_ext_signed"],
        "u_idx_prop_ext": ref_prop["u_idx_prop_ext"],
        "u_ref_hist": rh["u"],
        "u_ref_cert": rc["u"],
        "d_u_signed": ref_prop["d_u_signed"],
        "u_idx_prop_u": ref_prop["u_idx_prop_u"],
        "s_hist": sh,
        "s_cert": sc,
        "d_s_signed": grd_prop.get("d_s_signed"),
        "u_idx_prop_s": grd_prop.get("u_idx_prop_s"),
        "m_grade_hist": m_hist,
        "m_grade_cert": m_cert,
        "d_m_signed": d_m_signed,
        "u_idx_prop_m": u_prop_m,
        "m_eff_gov": m_eff_gov,
        "tau_10pct": tau,
        "max_signed_shift": max_signed,
        "max_abs_shift": max_abs,
        "max_u_idx_prop": max_u_prop,
        "max_combined_shift": max_combined,
        "max_combined_over_tau": ratio_max_to_tau,
        "rigorous_check": rig_check,
    }


def evaluate_claim_decision(
    case: str,
    stratum: str,
    rule: str,
    ref_lo: dict[str, Any],
    ref_hi: dict[str, Any],
    finest_sref: dict[str, Any] | None,
    grd_lo: dict[str, Any],
    grd_hi: dict[str, Any],
    amm_ck: dict[str, Any],
    a: dict[str, Any],
) -> dict[str, Any]:
    """Complete prespecified claim propagation (ANALYSIS_PLAN.md Sections 4.4, 5, 7):
    - Propagates claim_inside_reference (64 ref corners), claim_inside_finest_gap (4 finest corners),
      and checker public verdict (32 x 32 = 1,024 guard corners, or 1 when no checker edges exist).
    - Checks all four C5 metrics (signed, abs_max, u_idx_prop, combined) across reference edges,
      reference uncertainties, finest-level edges, checker guarded endpoints, and net claim margins
      (M_claim, M_cir, M_fin) against tau_claim = 0.10 * min(M_claim, u_ref).
    """
    f_lo, f_hi = float(a["claim"][0]), float(a["claim"][1])
    n1, n2, _ = amm_ck["amm_ns"]
    cc_ok_n1 = bool(amm_ck["claim_counts"][str(n1)]["passed"])
    cc_ok_n2 = bool(amm_ck["claim_counts"][str(n2)]["passed"])
    all_cc_passed = bool(cc_ok_n1 and cc_ok_n2)

    feat_passed = None
    if rule == "G-Rel":
        feat_info = a["amm"].get("feature")
        if feat_info is not None:
            feat_passed = bool(feat_info["passed"])
        else:
            if str(arch.REPO_ROOT) not in sys.path:
                sys.path.append(str(arch.REPO_ROOT))
            from amm import certify as amm_cert  # noqa: E402
            feat_passed = bool(amm_cert.feature_check(a["spec"], amm_ck["amm_ns"][-1])["passed"])

    if not (
        ref_lo.get("resolved")
        and ref_hi.get("resolved")
        and grd_lo.get("resolved")
        and grd_hi.get("resolved")
        and finest_sref is not None
        and finest_sref.get("competing_k_resolved")
    ):
        return {
            "stratum": stratum,
            "case": case,
            "rule": rule,
            "outcome": "unresolved",
            "unresolved_reason": "upstream_edge_unresolved",
            "claim_counts_passed": all_cc_passed,
        }

    # 1. claim_inside_reference (exact 8 x 8 = 64 joint reference corners) + net margin M_cir
    rh_lo, rh_hi = ref_lo["ref_hist"], ref_hi["ref_hist"]
    rc_lo, rc_hi = ref_lo["ref_cert"], ref_hi["ref_cert"]
    cir_hist = bool((f_lo >= rh_lo["ext"] + 2.0 * rh_lo["u"]) and (f_hi <= rh_hi["ext"] - 2.0 * rh_hi["u"]))
    cir_cert = bool((f_lo >= rc_lo["ext"] + 2.0 * rc_lo["u"]) and (f_hi <= rc_hi["ext"] - 2.0 * rc_hi["u"]))
    cir_corners: set[bool] = set()
    m_cir_corners: list[float] = []
    for c_lo in ref_lo["corners"]:
        for c_hi in ref_hi["corners"]:
            cir_corners.add(bool((f_lo >= c_lo["ext"] + 2.0 * c_lo["u"]) and (f_hi <= c_hi["ext"] - 2.0 * c_hi["u"])))
            m_cir_corners.append(min(f_lo - (c_lo["ext"] + 2.0 * c_lo["u"]), (c_hi["ext"] - 2.0 * c_hi["u"]) - f_hi))

    m_cir_hist = float(min(f_lo - (rh_lo["ext"] + 2.0 * rh_lo["u"]), (rh_hi["ext"] - 2.0 * rh_hi["u"]) - f_hi))
    m_cir_cert = float(min(f_lo - (rc_lo["ext"] + 2.0 * rc_lo["u"]), (rc_hi["ext"] - 2.0 * rc_hi["u"]) - f_hi))
    d_m_cir_signed = m_cir_cert - m_cir_hist
    d_m_cir_abs_max = max(abs(max(m_cir_corners) - m_cir_hist), abs(min(m_cir_corners) - m_cir_hist))
    u_prop_m_cir = 0.5 * (max(m_cir_corners) - min(m_cir_corners))

    # 2. claim_inside_finest_gap (exact 2 x 2 = 4 finest-level corners, compare.py:173) + net margin M_fin
    fin_lo_h, fin_hi_h = float(finest_sref["lo"]["e_hist"]), float(finest_sref["hi"]["e_hist"])
    fin_lo_c, fin_hi_c = float(finest_sref["lo"]["e_cert"]), float(finest_sref["hi"]["e_cert"])
    fin_lo_iv = (float(finest_sref["lo"]["e_lo_cert"]), float(finest_sref["lo"]["e_hi_cert"]))
    fin_hi_iv = (float(finest_sref["hi"]["e_lo_cert"]), float(finest_sref["hi"]["e_hi_cert"]))
    cifg_hist = bool(f_lo > fin_lo_h and f_hi < fin_hi_h)
    cifg_cert = bool(f_lo > fin_lo_c and f_hi < fin_hi_c)
    cifg_corners: set[bool] = set()
    m_fin_corners: list[float] = []
    for fl in fin_lo_iv:
        for fh in fin_hi_iv:
            cifg_corners.add(bool(f_lo > fl and f_hi < fh))
            m_fin_corners.append(min(f_lo - fl, fh - f_hi))

    m_fin_hist = float(min(f_lo - fin_lo_h, fin_hi_h - f_hi))
    m_fin_cert = float(min(f_lo - fin_lo_c, fin_hi_c - f_hi))
    d_m_fin_signed = m_fin_cert - m_fin_hist
    d_m_fin_abs_max = max(abs(max(m_fin_corners) - m_fin_hist), abs(min(m_fin_corners) - m_fin_hist))
    u_prop_m_fin = 0.5 * (max(m_fin_corners) - min(m_fin_corners))

    if stratum == "W4" and rule == "G-Hist":
        sj = arch.load_json(arch.DFX_DIR / f"{case}.json")
        assert cir_hist == bool(sj["claim_inside_reference"]), f"cir mismatch on {case}"
        assert cifg_hist == bool(sj["claim_inside_finest_gap"]), f"cifg mismatch on {case}"

    # 3. Checker public verdict (exact guard_lo x guard_hi corners) + net checker claim margin M_claim
    # Include the released checker's density_spread <= 0.01 condition (amm/certify.py:401-402)
    density_spread = a["amm"].get("density_spread")
    if density_spread is None:
        lvls = amm_ck.get("levels") or {}
        d_pair: list[float] = []
        for n_d in (n1, n2):
            sk_map = (lvls.get(str(n_d)) or {}).get("solved_k") or {}
            dens_vals = [
                float(rec["mat_info"]["density"])
                for rec in sk_map.values()
                if isinstance(rec, dict) and isinstance(rec.get("mat_info"), dict) and rec["mat_info"].get("density") is not None
            ]
            if dens_vals:
                d_pair.append(dens_vals[0])
        if len(d_pair) == 2:
            density_spread = float(max(d_pair) - min(d_pair))
    density_spread_ok = True if density_spread is None else bool(float(density_spread) <= 0.01)

    sh_lo, sh_hi = grd_lo.get("s_hist"), grd_hi.get("s_hist")
    sc_lo, sc_hi = grd_lo.get("s_cert"), grd_hi.get("s_cert")

    edges_all_hist = None
    edges_all_cert = None
    if grd_lo.get("has_edges") and grd_hi.get("has_edges"):
        edges_all_hist = list(zip(grd_lo["edges_all_hist"], grd_hi["edges_all_hist"]))
        edges_all_cert = list(zip(grd_lo["edges_all_cert"], grd_hi["edges_all_cert"]))

    def pub_v(slo, shi, ilo, ihi, e_all=None) -> str:
        passed_g = bool(slo is not None and shi is not None and slo < shi and f_lo >= slo and f_hi <= shi)
        conv_d = {"lower_edge": ilo or {}, "upper_edge": ihi or {}, "passed": passed_g}
        return arch.checker_public_verdict(
            conv_d,
            (f_lo, f_hi),
            all_cc_passed,
            feature_passed=feat_passed,
            edges_all=e_all,
            density_spread=density_spread,
        )

    pv_hist = pub_v(sh_lo, sh_hi, grd_lo.get("info_hist"), grd_hi.get("info_hist"), edges_all_hist)
    pv_cert = pub_v(sc_lo, sc_hi, grd_lo.get("info_cert"), grd_hi.get("info_cert"), edges_all_cert)
    pv_corners: set[str] = set()
    m_claim_corners: list[float] = []
    for s_l, i_l in grd_lo["corners"]:
        for s_h, i_h in grd_hi["corners"]:
            e_corner = (
                list(zip(i_l["edges_all"], i_h["edges_all"]))
                if ("edges_all" in i_l and "edges_all" in i_h)
                else None
            )
            pv_corners.add(pub_v(s_l, s_h, i_l, i_h, e_corner))
            if s_l is not None and s_h is not None:
                m_claim_corners.append(min(f_lo - s_l, s_h - f_hi))

    m_claim_hist = float(min(f_lo - sh_lo, sh_hi - f_hi)) if (sh_lo is not None and sh_hi is not None) else None
    m_claim_cert = float(min(f_lo - sc_lo, sc_hi - f_hi)) if (sc_lo is not None and sc_hi is not None) else None
    if m_claim_hist is not None and m_claim_cert is not None and len(m_claim_corners) == len(grd_lo["corners"]) * len(grd_hi["corners"]):
        d_m_claim_signed = m_claim_cert - m_claim_hist
        d_m_claim_abs_max = max(abs(max(m_claim_corners) - m_claim_hist), abs(min(m_claim_corners) - m_claim_hist))
        u_prop_m_claim = 0.5 * (max(m_claim_corners) - min(m_claim_corners))
    else:
        d_m_claim_signed = None
        d_m_claim_abs_max = None
        u_prop_m_claim = None

    # 4. Governing denominator M_eff^claim = min(M_claim, u_ref) (stricter of archived and certified)
    u_ref_min = min(rh_lo["u"], rh_hi["u"], rc_lo["u"], rc_hi["u"])
    if m_claim_hist is not None and m_claim_hist > 0 and m_claim_cert is not None and m_claim_cert > 0:
        m_eff_claim = min(m_claim_hist, m_claim_cert, u_ref_min)
    else:
        m_eff_claim = u_ref_min
    tau_claim = 0.10 * m_eff_claim

    # 5. Complete Section 7 (C5) check across ALL reference edges, reference uncertainties,
    #    finest-level edges, checker guarded endpoints, and net claim margins (M_claim, M_cir, M_fin)
    signed_mags = [
        abs(ref_lo["d_ext_signed"]),
        abs(ref_hi["d_ext_signed"]),
        abs(ref_lo["d_u_signed"]),
        abs(ref_hi["d_u_signed"]),
        abs(float(finest_sref["lo"]["de_signed"])),
        abs(float(finest_sref["hi"]["de_signed"])),
        abs(d_m_cir_signed),
        abs(d_m_fin_signed),
    ]
    abs_maxes = [
        ref_lo["d_ext_abs_max"],
        ref_hi["d_ext_abs_max"],
        ref_lo["d_u_abs_max"],
        ref_hi["d_u_abs_max"],
        float(finest_sref["lo"]["de_abs_max"]),
        float(finest_sref["hi"]["de_abs_max"]),
        d_m_cir_abs_max,
        d_m_fin_abs_max,
    ]
    u_props = [
        ref_lo["u_idx_prop_ext"],
        ref_hi["u_idx_prop_ext"],
        ref_lo["u_idx_prop_u"],
        ref_hi["u_idx_prop_u"],
        float(finest_sref["lo"]["u_idx"]),
        float(finest_sref["hi"]["u_idx"]),
        u_prop_m_cir,
        u_prop_m_fin,
    ]
    combined = [
        abs(ref_lo["d_ext_signed"]) + ref_lo["u_idx_prop_ext"],
        abs(ref_hi["d_ext_signed"]) + ref_hi["u_idx_prop_ext"],
        abs(ref_lo["d_u_signed"]) + ref_lo["u_idx_prop_u"],
        abs(ref_hi["d_u_signed"]) + ref_hi["u_idx_prop_u"],
        abs(float(finest_sref["lo"]["de_signed"])) + float(finest_sref["lo"]["u_idx"]),
        abs(float(finest_sref["hi"]["de_signed"])) + float(finest_sref["hi"]["u_idx"]),
        abs(d_m_cir_signed) + u_prop_m_cir,
        abs(d_m_fin_signed) + u_prop_m_fin,
    ]
    if grd_lo.get("d_s_signed") is not None:
        signed_mags.append(abs(grd_lo["d_s_signed"]))
        abs_maxes.append(grd_lo["d_s_abs_max"])
        u_props.append(grd_lo["u_idx_prop_s"])
        combined.append(abs(grd_lo["d_s_signed"]) + grd_lo["u_idx_prop_s"])
    if grd_hi.get("d_s_signed") is not None:
        signed_mags.append(abs(grd_hi["d_s_signed"]))
        abs_maxes.append(grd_hi["d_s_abs_max"])
        u_props.append(grd_hi["u_idx_prop_s"])
        combined.append(abs(grd_hi["d_s_signed"]) + grd_hi["u_idx_prop_s"])
    if d_m_claim_signed is not None:
        signed_mags.append(abs(d_m_claim_signed))
        abs_maxes.append(d_m_claim_abs_max)
        u_props.append(u_prop_m_claim)
        combined.append(abs(d_m_claim_signed) + u_prop_m_claim)

    max_signed = max(signed_mags)
    max_abs = max(abs_maxes)
    max_u_prop = max(u_props)
    max_comb = max(combined)

    ok_branch = bool(
        ref_lo["ref_branch_invariant"]
        and ref_hi["ref_branch_invariant"]
        and grd_lo["guard_branch_invariant"]
        and grd_hi["guard_branch_invariant"]
    )
    ok_verdict = bool(
        cir_corners == {cir_hist}
        and cir_cert == cir_hist
        and cifg_corners == {cifg_hist}
        and cifg_cert == cifg_hist
        and pv_corners == {pv_hist}
        and pv_cert == pv_hist
    )

    unresolved_reason = None
    if not ok_branch:
        outcome = "unresolved"
        if not (grd_lo.get("edge_k_kept_stable", True) and grd_hi.get("edge_k_kept_stable", True)):
            unresolved_reason = "unresolved_competing_k_kept_flip"
        elif not (grd_lo["guard_branch_invariant"] and grd_hi["guard_branch_invariant"]):
            unresolved_reason = "unresolved_guard_branch"
        else:
            unresolved_reason = "unresolved_ref_branch"
    elif not ok_verdict:
        if (
            (len(pv_corners) == 1 and pv_cert != pv_hist)
            or (len(cir_corners) == 1 and cir_cert != cir_hist)
            or (len(cifg_corners) == 1 and cifg_cert != cifg_hist)
        ):
            outcome = "affected_verdict_changed"
        else:
            outcome = "unresolved"
            unresolved_reason = "uncertainty_straddles_verdict_boundary"
    elif tau_claim is None or tau_claim <= 0:
        outcome = "unresolved"
        unresolved_reason = "nonpositive_margin_denominator"
    elif max_signed > tau_claim:
        outcome = "affected_margin_exceeded"
    elif max_abs <= tau_claim and max_u_prop <= tau_claim and max_comb <= tau_claim:
        outcome = "unaffected"
    else:
        outcome = "unresolved"
        unresolved_reason = "uncertainty_straddles_threshold"

    return {
        "stratum": stratum,
        "case": case,
        "rule": rule,
        "outcome": outcome,
        "unresolved_reason": unresolved_reason,
        "n_ref_claim_corners": len(ref_lo["corners"]) * len(ref_hi["corners"]),
        "n_fin_claim_corners": 4,
        "n_guard_claim_corners": len(grd_lo["corners"]) * len(grd_hi["corners"]),
        "claim_counts_passed_n1": cc_ok_n1,
        "claim_counts_passed_n2": cc_ok_n2,
        "density_spread": density_spread,
        "density_spread_ok": density_spread_ok,
        "claim_inside_ref_hist": cir_hist,
        "claim_inside_ref_cert": cir_cert,
        "claim_inside_ref_corners": sorted(cir_corners),
        "claim_inside_finest_gap_hist": cifg_hist,
        "claim_inside_finest_gap_cert": cifg_cert,
        "claim_inside_finest_gap_corners": sorted(cifg_corners),
        "public_verdict_hist": pv_hist,
        "public_verdict_cert": pv_cert,
        "public_verdict_corners": sorted(pv_corners),
        "m_claim_hist": m_claim_hist,
        "m_claim_cert": m_claim_cert,
        "d_m_claim_signed": d_m_claim_signed,
        "d_m_claim_abs_max": d_m_claim_abs_max,
        "u_idx_prop_m_claim": u_prop_m_claim,
        "m_cir_hist": m_cir_hist,
        "m_cir_cert": m_cir_cert,
        "d_m_cir_signed": d_m_cir_signed,
        "d_m_cir_abs_max": d_m_cir_abs_max,
        "u_idx_prop_m_cir": u_prop_m_cir,
        "m_fin_hist": m_fin_hist,
        "m_fin_cert": m_fin_cert,
        "d_m_fin_signed": d_m_fin_signed,
        "d_m_fin_abs_max": d_m_fin_abs_max,
        "u_idx_prop_m_fin": u_prop_m_fin,
        "m_eff_claim": m_eff_claim,
        "tau_claim_10pct": tau_claim,
        "max_signed_shift": max_signed,
        "max_abs_shift": max_abs,
        "max_u_idx_prop": max_u_prop,
        "max_combined_shift": max_comb,
        "max_combined_over_tau": max_comb / tau_claim if tau_claim > 0 else None,
    }


def main():
    print("=== Stage 5: Deterministic Propagation & 3-Layer Output Compilation ===", flush=True)

    # Layer 1
    l1 = collect_layer1()
    n_l1_with_hist = sum(1 for r in l1 if r["hist_per_k_available"])
    n_l1_amm_only = sum(1 for r in l1 if not r["hist_per_k_available"])
    core.save_checkpoint_atomic(
        T20_DIR / "fixed_k_shifts.json",
        {
            "n_rows": len(l1),
            "n_rows_with_hist_per_k": n_l1_with_hist,
            "n_rows_amm_certified_only": n_l1_amm_only,
            "rows": l1,
        },
    )
    l1_fields = [
        "stratum", "sub_id", "case", "model", "level", "phase", "archive_source", "hist_per_k_available",
        "k_over_pi", "band_1based", "is_rigid", "cluster_multiplicity",
        "prior_T15_qualification_overlap", "qualified",
        "f_hist", "lam_hist", "rel_res_hist", "iters_hist", "f_cert", "f_lo_cert", "f_hi_cert", "u_idx",
        "lam_cert", "lam_lo_cert", "lam_hi_cert", "positive_lower_bound_validated",
        "rel_res_K", "backward_err", "comp_backward_err", "float64_cancel_scale",
        "df_signed", "df_shift_lo", "df_shift_hi", "df_abs_max", "df_rel_hist_norm",
    ]
    write_csv(T20_DIR / "fixed_k_shifts.csv", l1, l1_fields)
    print(
        f"[Layer 1] Wrote fixed_k_shifts.json & .csv ({len(l1)} rows: "
        f"{n_l1_with_hist} with historical per-k shifts + {n_l1_amm_only} checker certified-only pencils)",
        flush=True,
    )

    # Layer 2
    l2 = collect_layer2()
    core.save_checkpoint_atomic(T20_DIR / "sampled_boundary_shifts.json", {"n_rows": len(l2), "rows": l2})
    l2_fields = [
        "stratum", "case", "model", "level", "phase", "domain", "side",
        "n_k", "n_solved", "n_inertia_excluded", "competing_k_resolved",
        "e_hist", "k_hist_over_pi", "e_cert", "e_lo_cert", "e_hi_cert", "u_idx", "k_cert_over_pi",
        "de_signed", "de_abs_max", "extremizer_changed", "competing_k_overlap",
    ]
    write_csv(T20_DIR / "sampled_boundary_shifts.csv", l2, l2_fields)
    print(f"[Layer 2] Wrote sampled_boundary_shifts.json & .csv ({len(l2)} rows)", flush=True)

    # Layer 3: Verdict effects across all 12 cases
    edge_rows: list[dict[str, Any]] = []
    claim_rows: list[dict[str, Any]] = []
    coarse_ref_rows: list[dict[str, Any]] = []
    ub_multilevel_rows: list[dict[str, Any]] = []

    all_cases = [("W4", c) for c in arch.V1C_CASES] + [("W3", c) for _, c, _ in arch.W3_CASES]
    for strat, case in all_cases:
        a = arch.load_case_archive(case)
        sdir = CKPT_DIR / strat
        q2_doms: dict[int, dict[str, Any]] = {}
        for n in sorted(set(a["levels_ref"]) | set(a["levels_coarse"])):
            d = core.load_checkpoint(sdir / f"{case}_q2_n{n}_domain.json")
            if d:
                d_copy = dict(d)
                if a["levels_coarse"] != a["levels_ref"] and n in a["levels_coarse"]:
                    d_copy["S_coarse"] = build_s_coarse_domain(a, n, d, strat)
                q2_doms[n] = d_copy
        amm_ck = core.load_checkpoint(sdir / f"{case}_amm_checker.json")
        if amm_ck is None:
            continue

        ub_ck = None
        if a["model"] == "exact":
            ub_ck = core.load_checkpoint(CKPT_DIR / "ub_multilevel" / f"{case}_ub.json")
            if ub_ck is not None:
                ub_multilevel_rows.append(
                    {
                        "stratum": strat,
                        "case": case,
                        "levels": ub_ck["levels"],
                        "n_k_union": ub_ck["n_k_union"],
                        "competing_k_resolved": ub_ck["competing_k_resolved"],
                        "ub_lo_hist": ub_ck["lo"]["ub_hist"],
                        "ub_lo_cert": ub_ck["lo"]["ub_cert"],
                        "dub_lo_signed": ub_ck["lo"]["dub_signed"],
                        "u_idx_ub_lo": ub_ck["lo"]["u_idx"],
                        "ub_hi_hist": ub_ck["hi"]["ub_hist"],
                        "ub_hi_cert": ub_ck["hi"]["ub_cert"],
                        "dub_hi_signed": ub_ck["hi"]["dub_signed"],
                        "u_idx_ub_hi": ub_ck["hi"]["u_idx"],
                        "lo_extremizer_changed": ub_ck["lo"]["extremizer_changed"],
                        "lo_competing_k_overlap": ub_ck["lo"]["competing_k_overlap"],
                    }
                )

        ref_lo = propagate_reference_8corners(a["levels_ref"], q2_doms, "lo", dom_key="S_ref")
        ref_hi = propagate_reference_8corners(a["levels_ref"], q2_doms, "hi", dom_key="S_ref")
        fin_n = a["levels_ref"][-1]
        finest_sref = q2_doms[fin_n]["S_ref"] if fin_n in q2_doms else None

        # Coarse reference propagation using the exact coarse k-set S_coarse = L[levels_coarse[-1]]
        if a["levels_coarse"] != a["levels_ref"]:
            sj = arch.load_json(arch.DFX_DIR / f"{case}.json") if strat == "W4" else None
            for side in ("lo", "hi"):
                cr = propagate_reference_8corners(a["levels_coarse"], q2_doms, side, dom_key="S_coarse")
                if sj is not None and cr.get("resolved"):
                    stored_cr = sj["coarse_reference"][f"ref_{side}"]
                    assert abs(cr["ref_hist"]["ext"] - float(stored_cr["ext"])) <= 1e-14, (
                        f"Coarse ref ext mismatch on {case} {side}: {cr['ref_hist']['ext']} vs {stored_cr['ext']}"
                    )
                    assert abs(cr["ref_hist"]["u"] - float(stored_cr["u"])) <= 1e-14, (
                        f"Coarse ref u mismatch on {case} {side}: {cr['ref_hist']['u']} vs {stored_cr['u']}"
                    )
                coarse_ref_rows.append(
                    {
                        "case": case,
                        "side": side,
                        "levels_coarse": a["levels_coarse"],
                        "n_k_coarse": len(a["ks_coarse"]),
                        "resolved": cr["resolved"],
                        "ext_hist": cr["ref_hist"]["ext"] if cr.get("ref_hist") else None,
                        "ext_cert": cr["ref_cert"]["ext"] if cr.get("ref_cert") else None,
                        "u_ref_hist": cr["ref_hist"]["u"] if cr.get("ref_hist") else None,
                        "u_ref_cert": cr["ref_cert"]["u"] if cr.get("ref_cert") else None,
                        "d_ext_signed": cr.get("d_ext_signed"),
                        "d_ext_abs_max": cr.get("d_ext_abs_max"),
                        "u_idx_prop_ext": cr.get("u_idx_prop_ext"),
                        "d_u_signed": cr.get("d_u_signed"),
                        "d_u_abs_max": cr.get("d_u_abs_max"),
                        "u_idx_prop_u": cr.get("u_idx_prop_u"),
                        "ref_branch_invariant": cr.get("ref_branch_invariant"),
                    }
                )

        if strat == "W4":
            rules = ["G-Hist", "G-Rel"]
        elif case == "eng_316L_cb_c0.787_w0.06":
            rules = ["G-V15", "G-Rel"]
        else:
            rules = ["G-Rel"]

        for rule in rules:
            grd_lo = propagate_guard_32corners(amm_ck, "lo", rule=rule)
            grd_hi = propagate_guard_32corners(amm_ck, "hi", rule=rule)
            edge_rows.append(evaluate_edge_decision(case, strat, "lo", rule, ref_lo, grd_lo, a, ub_ck))
            edge_rows.append(evaluate_edge_decision(case, strat, "hi", rule, ref_hi, grd_hi, a, ub_ck))
            claim_rows.append(
                evaluate_claim_decision(case, strat, rule, ref_lo, ref_hi, finest_sref, grd_lo, grd_hi, amm_ck, a)
            )

    core.save_checkpoint_atomic(
        T20_DIR / "verdict_effects.json",
        {
            "n_edge_decisions": len(edge_rows),
            "n_claim_decisions": len(claim_rows),
            "edge_decisions": edge_rows,
            "claim_decisions": claim_rows,
            "coarse_reference_checks": coarse_ref_rows,
            "upper_bounds_over_sampled_k": ub_multilevel_rows,
        },
    )
    e_fields = [
        "stratum", "case", "side", "rule", "outcome", "unresolved_reason",
        "n_ref_corners", "n_guard_corners", "n_joint_corners",
        "verdict_hist", "verdict_cert", "verdict_corners",
        "ref_branch_invariant", "guard_branch_invariant", "edge_k_kept_stable",
        "ext_hist", "ext_cert", "d_ext_signed", "u_idx_prop_ext",
        "u_ref_hist", "u_ref_cert", "d_u_signed", "u_idx_prop_u",
        "s_hist", "s_cert", "d_s_signed", "u_idx_prop_s",
        "m_grade_hist", "m_grade_cert", "d_m_signed", "u_idx_prop_m", "m_eff_gov", "tau_10pct",
        "max_signed_shift", "max_abs_shift", "max_u_idx_prop", "max_combined_shift", "max_combined_over_tau",
    ]
    write_csv(T20_DIR / "verdict_effects.csv", edge_rows, e_fields)
    print(f"[Layer 3] Wrote verdict_effects.json & .csv ({len(edge_rows)} edge decisions, {len(claim_rows)} claim decisions)", flush=True)

    # Separate edge, claim, and overall maximum ratios for V1c and all 12 cells
    def _max_ratio_entry(items: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
        elig = [r for r in items if r.get("outcome") == "unaffected" and r.get("max_combined_over_tau") is not None]
        if not elig:
            return None
        best = max(elig, key=lambda r: float(r["max_combined_over_tau"]))
        return {
            "kind": kind,
            "case": best["case"],
            "side": best.get("side"),
            "rule": best["rule"],
            "tau_10pct": best.get("tau_10pct", best.get("tau_claim_10pct")),
            "max_combined_shift": best["max_combined_shift"],
            "max_combined_over_tau": best["max_combined_over_tau"],
        }

    v1c_edge_max = _max_ratio_entry([r for r in edge_rows if r["stratum"] == "W4"], "edge")
    v1c_claim_max = _max_ratio_entry([r for r in claim_rows if r["stratum"] == "W4"], "claim")
    all_edge_max = _max_ratio_entry(edge_rows, "edge")
    all_claim_max = _max_ratio_entry(claim_rows, "claim")
    v1c_overall_max = max([x for x in (v1c_edge_max, v1c_claim_max) if x is not None], key=lambda x: x["max_combined_over_tau"])
    all_overall_max = max([x for x in (all_edge_max, all_claim_max) if x is not None], key=lambda x: x["max_combined_over_tau"])

    from collections import Counter
    edge_counts = dict(Counter((r["rule"], r["outcome"]) for r in edge_rows))
    claim_counts = dict(Counter((r["rule"], r["outcome"]) for r in claim_rows))
    summary = {
        "stage": "Stage5_Complete",
        "layer1_n_rows": len(l1),
        "layer1_n_rows_with_hist_per_k": n_l1_with_hist,
        "layer1_n_rows_amm_certified_only": n_l1_amm_only,
        "layer2_n_rows": len(l2),
        "layer3_n_edge_decisions": len(edge_rows),
        "layer3_n_claim_decisions": len(claim_rows),
        "edge_outcome_counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(edge_counts.items())},
        "claim_outcome_counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(claim_counts.items())},
        "threshold_ratio_maxima": {
            "v1c_unaffected_edge_max": v1c_edge_max,
            "v1c_unaffected_claim_max": v1c_claim_max,
            "v1c_unaffected_overall_max": v1c_overall_max,
            "all_unaffected_edge_max": all_edge_max,
            "all_unaffected_claim_max": all_claim_max,
            "all_unaffected_overall_max": all_overall_max,
        },
        "stage0": core.load_checkpoint(CKPT_DIR / "stage0_verification.json"),
        "w1_summary": core.load_checkpoint(CKPT_DIR / "W1" / "w1_summary.json"),
        "w2_summary": core.load_checkpoint(CKPT_DIR / "W2" / "w2_summary.json"),
        "w3_summary": core.load_checkpoint(CKPT_DIR / "W3" / "w3_summary.json"),
        "w4_summary": core.load_checkpoint(CKPT_DIR / "W4" / "w4_summary.json"),
        "ub_multilevel_summary": core.load_checkpoint(CKPT_DIR / "ub_multilevel" / "ub_multilevel_summary.json"),
        "method_b_stiffness_spectrum_summary": core.load_checkpoint(CKPT_DIR / "method_b_spectrum" / "method_b_spectrum_summary.json"),
    }
    core.save_checkpoint_atomic(T20_DIR / "t20_summary.json", summary)
    print("\n=== Stage 5 Summary ===")
    print("Edge outcomes:", summary["edge_outcome_counts"])
    print("Claim outcomes:", summary["claim_outcome_counts"])
    print("Threshold ratio maxima:")
    for k, v in summary["threshold_ratio_maxima"].items():
        print(f"  {k:28s}: {v['max_combined_over_tau']:.6e} ({v['kind']} {v['case']} {v.get('side')} {v['rule']})")
    for r in edge_rows:
        rat = f"{r['max_combined_over_tau']:.3e}" if r.get("max_combined_over_tau") is not None else "n/a"
        print(
            f"  {r['case']:32s} {r['side']:2s} {r['rule']:6s} [{r['n_joint_corners']:3d}c] -> {r['outcome']:22s} "
            f"(v={r['verdict_hist']}->{r['verdict_cert']}, max/tau={rat}, reason={r.get('unresolved_reason')})"
        )


if __name__ == "__main__":
    main()
