"""Part 2 of T02: Matched Wave-Vector Comparators (K21, K25, K37) and Nested Wedge Grids (W10, W20, W40).

Usage:
  python -B part2_nested_wedge.py --stage w20
  python -B part2_nested_wedge.py --stage w40 --case sl_exact [--cumulative-elapsed-s 0.0]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from t02_core import (
    CKPT_DIR,
    FROZEN_CASES,
    T02_DIR,
    bloch,
    build_k_sets_part2,
    certify,
    compare_edges,
    compute_margins,
    compute_set_bracket,
    fast_edge_value,
    gamma_acoustic_check,
    get_peak_ram_mib,
    get_runtime_info,
    save_json_atomic,
    solve_band_eigenpair,
    wedge_grid_int_tuples,
)

PART2_CASES = ["sl_exact", "cb_06875_n20", "tpms_schwarzp", "strut_bcc"]
W40_ORDER = ["sl_exact", "strut_bcc", "tpms_schwarzp", "cb_06875_n20"]
EPS_SCREEN = 1e-6


def _load_archived_adv_ks(case_name: str) -> list | None:
    cfg = FROZEN_CASES[case_name]
    p = Path(cfg["archived_cert_path"])
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["blocks"]["bloch"].get("adversarial", {}).get("ks")


def evaluate_comparator_set(ic: bloch.InertiaCounter, ks: np.ndarray, below_band: int,
                            claim: list[float], safe: list[float], set_name: str) -> dict:
    """Evaluate K21, K25, K37, or K37_archived_rounded with explicit claim+safe counts and screened edge search."""
    t0 = time.perf_counter()
    f_lo, f_hi = float(claim[0]), float(claim[1])
    s_lo, s_hi = float(safe[0]), float(safe[1])
    ks = np.asarray(ks, float)
    n_k = len(ks)

    fails_claim = []
    fails_safe_lo = []
    fails_safe_hi = []
    odd_claim = perturbed_claim = 0
    odd_safe = perturbed_safe = 0
    odd_screen = perturbed_screen = 0
    n_factorizations = 0

    for i, k in enumerate(ks):
        c_flo, c_fhi, c_slo, c_shi = ic.counts(k, [f_lo, f_hi, s_lo, s_hi])
        n_factorizations += 4
        odd_claim += int(c_flo["odd"] + c_fhi["odd"])
        perturbed_claim += int(c_flo["perturbed"] + c_fhi["perturbed"])
        odd_safe += int(c_slo["odd"] + c_shi["odd"])
        perturbed_safe += int(c_slo["perturbed"] + c_shi["perturbed"])
        if c_flo["below"] != below_band or c_fhi["below"] != below_band:
            fails_claim.append({
                "idx": int(i),
                "k_over_pi": (k / math.pi).tolist(),
                "below_f_lo": int(c_flo["below"]),
                "below_f_hi": int(c_fhi["below"]),
            })
        if c_slo["below"] != below_band:
            fails_safe_lo.append({
                "idx": int(i),
                "k_over_pi": (k / math.pi).tolist(),
                "below_s_lo": int(c_slo["below"]),
            })
        if c_shi["below"] != below_band:
            fails_safe_hi.append({
                "idx": int(i),
                "k_over_pi": (k / math.pi).tolist(),
                "below_s_hi": int(c_shi["below"]),
            })

    # Edge search seeded at high-symmetry vertices present in ks (G, X, M, R)
    hs_targets = [
        np.pi * np.array([0.0, 0.0, 0.0]),
        np.pi * np.array([1.0, 0.0, 0.0]),
        np.pi * np.array([1.0, 1.0, 0.0]),
        np.pi * np.array([1.0, 1.0, 1.0]),
    ]
    start_indices = []
    for ht in hs_targets:
        dists = np.linalg.norm(ks - ht[None, :], axis=1)
        idx_min = int(np.argmin(dists))
        if dists[idx_min] < 1e-10 and idx_min not in start_indices:
            start_indices.append(idx_min)
    if not start_indices:
        start_indices = [0]

    lo_vals = {}
    hi_vals = {}
    for idx in start_indices:
        lo_vals[idx] = fast_edge_value(ic, ks[idx], below_band, "below", f_lo, tol=1e-9)
        hi_vals[idx] = fast_edge_value(ic, ks[idx], below_band, "above", f_hi, tol=1e-9)

    e_lo = max(lo_vals.values())
    k_lo_idx = max(lo_vals, key=lo_vals.get)
    e_hi = min(hi_vals.values())
    k_hi_idx = min(hi_vals, key=hi_vals.get)

    for i in range(n_k):
        need_lo = i not in lo_vals
        need_hi = i not in hi_vals
        if not (need_lo or need_hi):
            continue
        shifts = []
        tags = []
        if need_lo:
            shifts.append(e_lo * (1.0 + EPS_SCREEN))
            tags.append("lo")
        if need_hi:
            shifts.append(e_hi * (1.0 - EPS_SCREEN))
            tags.append("hi")
        cs = ic.counts(ks[i], shifts)
        n_factorizations += len(shifts)
        for tag, c in zip(tags, cs):
            odd_screen += int(c["odd"])
            perturbed_screen += int(c["perturbed"])
            if tag == "lo" and (c["below"] < below_band or c["odd"] != 0 or c["perturbed"] != 0):
                v = fast_edge_value(ic, ks[i], below_band, "below", f_lo, tol=1e-9)
                lo_vals[i] = v
                if v > e_lo:
                    e_lo = v
                    k_lo_idx = i
            elif tag == "hi" and (c["below"] > below_band or c["odd"] != 0 or c["perturbed"] != 0):
                v = fast_edge_value(ic, ks[i], below_band, "above", f_hi, tol=1e-9)
                hi_vals[i] = v
                if v < e_hi:
                    e_hi = v
                    k_hi_idx = i

    # Tightened eigenpair + Parlett + certified inertia bracket at final extremizers
    ep_lo = solve_band_eigenpair(ic, ks[k_lo_idx], below_band, "below", f_lo, tol=1e-10, bracket_rel_halfwidth=1e-7)
    ep_hi = solve_band_eigenpair(ic, ks[k_hi_idx], below_band, "above", f_hi, tol=1e-10, bracket_rel_halfwidth=1e-7)
    e_lo_final = float(ep_lo["f_val"])
    e_hi_final = float(ep_hi["f_val"])
    brk_lo = compute_set_bracket(ep_lo, max(e_lo, e_lo_final), "below", EPS_SCREEN, exhaustive=(len(lo_vals) == n_k))
    brk_hi = compute_set_bracket(ep_hi, min(e_hi, e_hi_final), "above", EPS_SCREEN, exhaustive=(len(hi_vals) == n_k))

    odd_bracket = brk_lo["odd_total"] + brk_hi["odd_total"]
    perturbed_bracket = brk_lo["perturbed_total"] + brk_hi["perturbed_total"]
    odd_total = odd_claim + odd_safe + odd_screen + odd_bracket
    perturbed_total = perturbed_claim + perturbed_safe + perturbed_screen + perturbed_bracket

    return {
        "set_name": set_name,
        "n_k": int(n_k),
        "n_unique_k": int(len(np.unique(np.round(ks, 12), axis=0))),
        "n_fail_claim": int(len(fails_claim)),
        "fails_claim": fails_claim[:20],
        "n_fail_safe_lo": int(len(fails_safe_lo)),
        "fails_safe_lo": fails_safe_lo[:20],
        "n_fail_safe_hi": int(len(fails_safe_hi)),
        "fails_safe_hi": fails_safe_hi[:20],
        "odd_total": int(odd_total),
        "perturbed_total": int(perturbed_total),
        "flags_breakdown": {
            "claim": {"odd": int(odd_claim), "perturbed": int(perturbed_claim)},
            "safe": {"odd": int(odd_safe), "perturbed": int(perturbed_safe)},
            "screen": {"odd": int(odd_screen), "perturbed": int(perturbed_screen)},
            "bracket": {"odd": int(odd_bracket), "perturbed": int(perturbed_bracket)},
        },
        "n_factorizations": int(n_factorizations),
        "n_lanczos_lo": int(len(lo_vals)),
        "n_lanczos_hi": int(len(hi_vals)),
        "lower_edge": {
            "e": e_lo_final,
            "k_over_pi": (ks[k_lo_idx] / math.pi).tolist(),
            "k_idx": int(k_lo_idx),
            "L": brk_lo["L"],
            "U": brk_lo["U"],
            "u_solver": brk_lo["u_solver"],
            "u_solver_rel": brk_lo["u_solver_rel"],
            "parlett": ep_lo["parlett"],
            "bracket": ep_lo["bracket"],
        },
        "upper_edge": {
            "e": e_hi_final,
            "k_over_pi": (ks[k_hi_idx] / math.pi).tolist(),
            "k_idx": int(k_hi_idx),
            "L": brk_hi["L"],
            "U": brk_hi["U"],
            "u_solver": brk_hi["u_solver"],
            "u_solver_rel": brk_hi["u_solver_rel"],
            "parlett": ep_hi["parlett"],
            "bracket": ep_hi["bracket"],
        },
        "seconds": round(time.perf_counter() - t0, 3),
    }


def run_w10_and_w20_for_case(case_name: str) -> dict:
    """Run comparators (K21, K25, K37) and nested W10 -> W20 on one single CellMesh + InertiaCounter."""
    ckpt_path = CKPT_DIR / f"part2_w20_{case_name}.json"
    if ckpt_path.exists():
        print(f"[Part2 W20] Loading completed checkpoint for {case_name}: {ckpt_path}", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    t_case = time.perf_counter()
    cfg = FROZEN_CASES[case_name]
    spec = cfg["spec"]
    nu = float(cfg["nu"])
    n = int(cfg["n"])
    below_band = int(cfg["below_band"])
    claim = [float(x) for x in cfg["claim"]]
    safe = [float(x) for x in cfg["safe"]]
    f_lo, f_hi = claim
    s_lo, s_hi = safe

    print(f"\n=== [Part2 W20] Case {case_name} (n={n}, nu={nu}, below_band={below_band}) ===", flush=True)
    arch_adv = _load_archived_adv_ks(case_name)
    ksets = build_k_sets_part2(spec, nu, claim, archived_adv_ks=arch_adv)
    print(f"  K37 adversarial replay status: {ksets['replay_status']}", flush=True)

    mesh, info = certify._mesh(spec, n, nu, phase=0.0)
    ic = bloch.InertiaCounter(mesh)
    try:
        g_chk = gamma_acoustic_check(ic)
        print(f"  Mesh ndof={mesh.ndof}, ne={mesh.ne}, density={info['density']:.6f}, Gamma OK={g_chk['passed']}", flush=True)

        # 1) Comparators K21, K25, K37 (+ archived rounded if needed)
        comp = {}
        for sname in ("K21", "K25", "K37"):
            comp[sname] = evaluate_comparator_set(ic, ksets[sname], below_band, claim, safe, sname)
            print(f"  {sname}: e_lo={comp[sname]['lower_edge']['e']:.10f} at {np.round(comp[sname]['lower_edge']['k_over_pi'], 4)}, "
                  f"e_hi={comp[sname]['upper_edge']['e']:.10f} at {np.round(comp[sname]['upper_edge']['k_over_pi'], 4)}, "
                  f"fails={comp[sname]['n_fail_claim']}, s={comp[sname]['seconds']}s", flush=True)
        if ksets["K37_archived_rounded"] is not None:
            comp["K37_archived_rounded"] = evaluate_comparator_set(
                ic, ksets["K37_archived_rounded"], below_band, claim, safe, "K37_archived_rounded"
            )
            print(f"  K37_archived_rounded: e_lo={comp['K37_archived_rounded']['lower_edge']['e']:.10f}, "
                  f"e_hi={comp['K37_archived_rounded']['upper_edge']['e']:.10f}", flush=True)

        # 2) Nested W10 (286 pts) -> W20 (1771 pts, 1485 new pts)
        # Seed from {G, X, M, R} in W10
        hs_w10 = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (10, 10, 10)]
        hs_vals_lo = {}
        hs_vals_hi = {}
        for tup in hs_w10:
            kvec = (math.pi / 10.0) * np.array(tup, float)
            hs_vals_lo[tup] = fast_edge_value(ic, kvec, below_band, "below", f_lo, tol=1e-9)
            hs_vals_hi[tup] = fast_edge_value(ic, kvec, below_band, "above", f_hi, tol=1e-9)

        e_lo = max(hs_vals_lo.values())
        k_lo_tup = max(hs_vals_lo, key=hs_vals_lo.get)
        k_lo_vec = (math.pi / 10.0) * np.array(k_lo_tup, float)
        e_hi = min(hs_vals_hi.values())
        k_hi_tup = min(hs_vals_hi, key=hs_vals_hi.get)
        k_hi_vec = (math.pi / 10.0) * np.array(k_hi_tup, float)

        w10_pts = wedge_grid_int_tuples(10)
        w20_all = wedge_grid_int_tuples(20)
        w20_new = [pt for pt in w20_all if not (pt[0] % 2 == 0 and pt[1] % 2 == 0 and pt[2] % 2 == 0)]
        assert len(w10_pts) == 286 and len(w20_all) == 1771 and len(w20_new) == 1485

        def _scan_level(pts: list[tuple[int, int, int]], S: int, init_state: dict) -> tuple[dict, dict]:
            t_lvl = time.perf_counter()
            e_lo_cur = init_state["e_lo"]
            k_lo_cur = np.array(init_state["k_lo_vec"], float)
            e_hi_cur = init_state["e_hi"]
            k_hi_cur = np.array(init_state["k_hi_vec"], float)
            fails_claim = list(init_state["fails_claim"])
            odd_total = int(init_state["odd_total"])
            perturbed_total = int(init_state["perturbed_total"])
            n_lanczos_lo = int(init_state["n_lanczos_lo"])
            n_lanczos_hi = int(init_state["n_lanczos_hi"])
            sandwich_tested = 0
            sandwich_discrepancies = 0
            n_fact_lvl = 0
            t_fact_only = 0.0

            for idx_p, tup in enumerate(pts):
                kvec = (math.pi / float(S)) * np.array(tup, float)
                scr_lo = e_lo_cur * (1.0 + EPS_SCREEN)
                scr_hi = e_hi_cur * (1.0 - EPS_SCREEN)
                t_f0 = time.perf_counter()
                c_flo, c_fhi, c_slo, c_shi = ic.counts(kvec, [f_lo, f_hi, scr_lo, scr_hi])
                t_fact_only += time.perf_counter() - t_f0
                n_fact_lvl += 4

                for c in (c_flo, c_fhi, c_slo, c_shi):
                    odd_total += int(c["odd"])
                    perturbed_total += int(c["perturbed"])

                # Empirical sandwich equivalence verification (100% of W10 and W20)
                if scr_lo < f_lo and scr_hi > f_hi:
                    sandwich_tested += 1
                    sand_ok = (c_slo["below"] == below_band and c_slo["odd"] == 0 and c_slo["perturbed"] == 0
                               and c_shi["below"] == below_band and c_shi["odd"] == 0 and c_shi["perturbed"] == 0)
                    exp_ok = (c_flo["below"] == below_band and c_flo["odd"] == 0 and c_flo["perturbed"] == 0
                              and c_fhi["below"] == below_band and c_fhi["odd"] == 0 and c_fhi["perturbed"] == 0)
                    if sand_ok and not exp_ok:
                        sandwich_discrepancies += 1

                if c_flo["below"] != below_band or c_fhi["below"] != below_band:
                    fails_claim.append({
                        "k_over_pi": (kvec / math.pi).tolist(),
                        "below_f_lo": int(c_flo["below"]),
                        "below_f_hi": int(c_fhi["below"]),
                    })

                if c_slo["below"] < below_band or c_slo["odd"] != 0 or c_slo["perturbed"] != 0:
                    v = fast_edge_value(ic, kvec, below_band, "below", f_lo, tol=1e-9)
                    n_lanczos_lo += 1
                    if v > e_lo_cur:
                        e_lo_cur = v
                        k_lo_cur = kvec.copy()

                if c_shi["below"] > below_band or c_shi["odd"] != 0 or c_shi["perturbed"] != 0:
                    v = fast_edge_value(ic, kvec, below_band, "above", f_hi, tol=1e-9)
                    n_lanczos_hi += 1
                    if v < e_hi_cur:
                        e_hi_cur = v
                        k_hi_cur = kvec.copy()

                if (idx_p + 1) % 300 == 0 or (idx_p + 1) == len(pts):
                    elapsed = time.perf_counter() - t_lvl
                    print(f"    W{S} progress {idx_p + 1}/{len(pts)} ({elapsed:.1f}s) "
                          f"e_lo={e_lo_cur:.8f}, e_hi={e_hi_cur:.8f}, fails={len(fails_claim)}", flush=True)

            # Tighten extremizers + brackets + Parlett + exact safe counts at extremizers
            ep_lo = solve_band_eigenpair(ic, k_lo_cur, below_band, "below", f_lo, tol=1e-10, bracket_rel_halfwidth=1e-7)
            ep_hi = solve_band_eigenpair(ic, k_hi_cur, below_band, "above", f_hi, tol=1e-10, bracket_rel_halfwidth=1e-7)
            e_lo_fin = float(ep_lo["f_val"])
            e_hi_fin = float(ep_hi["f_val"])
            brk_lo = compute_set_bracket(ep_lo, e_lo_fin, "below", EPS_SCREEN, exhaustive=False)
            brk_hi = compute_set_bracket(ep_hi, e_hi_fin, "above", EPS_SCREEN, exhaustive=False)

            cnt_ext_lo = ic.counts(k_lo_cur, [f_lo, f_hi, s_lo, s_hi])
            cnt_ext_hi = ic.counts(k_hi_cur, [f_lo, f_hi, s_lo, s_hi])
            for c in cnt_ext_lo + cnt_ext_hi:
                odd_total += int(c["odd"])
                perturbed_total += int(c["perturbed"])
            odd_total += brk_lo["odd_total"] + brk_hi["odd_total"]
            perturbed_total += brk_lo["perturbed_total"] + brk_hi["perturbed_total"]

            secs = time.perf_counter() - t_lvl
            tau_fact = t_fact_only / max(n_fact_lvl, 1)
            level_res = {
                "S": S,
                "n_k_cumulative": 286 if S == 10 else 1771,
                "n_k_new": len(pts),
                "n_fail_claim": len(fails_claim),
                "fails_claim": fails_claim[:20],
                "odd_total": int(odd_total),
                "perturbed_total": int(perturbed_total),
                "n_factorizations_new": int(n_fact_lvl),
                "tau_fact_seconds": float(tau_fact),
                "n_lanczos_lo_cumulative": int(n_lanczos_lo),
                "n_lanczos_hi_cumulative": int(n_lanczos_hi),
                "sandwich_audit": {
                    "tested": int(sandwich_tested),
                    "discrepancies": int(sandwich_discrepancies),
                },
                "extremizer_safe_counts": {
                    "at_k_lo": cnt_ext_lo,
                    "at_k_hi": cnt_ext_hi,
                    "safe_lo_pass_at_k_lo": bool(cnt_ext_lo[2]["below"] == below_band),
                    "safe_hi_pass_at_k_hi": bool(cnt_ext_hi[3]["below"] == below_band),
                },
                "lower_edge": {
                    "e": e_lo_fin,
                    "k_over_pi": (k_lo_cur / math.pi).tolist(),
                    "L": brk_lo["L"],
                    "U": brk_lo["U"],
                    "u_solver": brk_lo["u_solver"],
                    "u_solver_rel": brk_lo["u_solver_rel"],
                    "parlett": ep_lo["parlett"],
                    "bracket": ep_lo["bracket"],
                },
                "upper_edge": {
                    "e": e_hi_fin,
                    "k_over_pi": (k_hi_cur / math.pi).tolist(),
                    "L": brk_hi["L"],
                    "U": brk_hi["U"],
                    "u_solver": brk_hi["u_solver"],
                    "u_solver_rel": brk_hi["u_solver_rel"],
                    "parlett": ep_hi["parlett"],
                    "bracket": ep_hi["bracket"],
                },
                "seconds_new": round(secs, 3),
                "fact_seconds_new": round(t_fact_only, 3),
            }
            next_state = {
                "e_lo": e_lo_fin,
                "k_lo_vec": k_lo_cur.tolist(),
                "e_hi": e_hi_fin,
                "k_hi_vec": k_hi_cur.tolist(),
                "fails_claim": fails_claim,
                "odd_total": odd_total,
                "perturbed_total": perturbed_total,
                "n_lanczos_lo": n_lanczos_lo,
                "n_lanczos_hi": n_lanczos_hi,
            }
            return level_res, next_state

        init_s = {
            "e_lo": e_lo,
            "k_lo_vec": k_lo_vec.tolist(),
            "e_hi": e_hi,
            "k_hi_vec": k_hi_vec.tolist(),
            "fails_claim": [],
            "odd_total": 0,
            "perturbed_total": 0,
            "n_lanczos_lo": 4,
            "n_lanczos_hi": 4,
        }
        w10_res, state_after_w10 = _scan_level(w10_pts, 10, init_s)
        save_json_atomic(CKPT_DIR / f"part2_w10_{case_name}.json", w10_res)

        # Pre-outcome S=40 feasibility forecast computed strictly from W10 tau_fact BEFORE W40
        tau_w10 = w10_res["tau_fact_seconds"]
        t_proj_w40 = 10570.0 * 2.0 * tau_w10 * 1.15
        peak_ram_mib = get_peak_ram_mib()
        s40_forecast = {
            "source_tau_fact_level": "W10",
            "tau_fact_seconds": tau_w10,
            "n_k_new_w40": 10570,
            "shifts_per_k_sandwich": 2,
            "overhead_factor": 1.15,
            "T_proj_seconds": round(t_proj_w40, 2),
            "T_proj_hours": round(t_proj_w40 / 3600.0, 3),
            "peak_ram_mib_at_w10": round(peak_ram_mib, 2),
            "meets_per_case_4p5h_limit": bool(t_proj_w40 <= 16200.0),
            "meets_16gib_ram_limit": bool(peak_ram_mib <= 16.0 * 1024.0),
        }
        print(f"  [Pre-Outcome S=40 Forecast from W10] tau_fact={tau_w10:.4f}s -> T_proj={t_proj_w40/3600:.2f}h, "
              f"RAM={peak_ram_mib:.1f} MiB", flush=True)

        w20_res, state_after_w20 = _scan_level(w20_new, 20, state_after_w10)
    finally:
        ic.free()

    # Compute margins on matched K37 and W10
    margins_k37 = compute_margins(comp["K37"]["lower_edge"]["e"], comp["K37"]["upper_edge"]["e"], claim, safe)
    margins_w10 = compute_margins(w10_res["lower_edge"]["e"], w10_res["upper_edge"]["e"], claim, safe)
    margins_w20 = compute_margins(w20_res["lower_edge"]["e"], w20_res["upper_edge"]["e"], claim, safe)

    out = {
        "case": case_name,
        "spec": spec,
        "nu": nu,
        "n": n,
        "phase": 0.0,
        "below_band": below_band,
        "claim": claim,
        "safe": safe,
        "ndof": int(mesh.ndof),
        "ne": int(mesh.ne),
        "density": float(info["density"]),
        "gamma_check": g_chk,
        "k37_construction": {
            "replay_status": ksets["replay_status"],
            "k_adv_unrounded_over_pi": ksets["k_adv_unrounded_over_pi"],
            "k_adv_rounded4_over_pi": ksets["k_adv_rounded4_over_pi"],
            "archived_adv_ks_over_pi": ksets["archived_adv_ks_over_pi"],
            "adversarial_search_edges": ksets["adversarial_search_edges"],
            "adversarial_below_band": ksets["adversarial_below_band"],
        },
        "comparators": comp,
        "W10": w10_res,
        "W20": w20_res,
        "state_after_W20": state_after_w20,
        "s40_pre_outcome_forecast": s40_forecast,
        "margins": {
            "K37": margins_k37,
            "W10": margins_w10,
            "W20": margins_w20,
        },
        "comparisons_preliminary": {
            "W10_to_W20_lower": compare_edges(w10_res["lower_edge"], w20_res["lower_edge"], margins_w10, "lower"),
            "W10_to_W20_upper": compare_edges(w10_res["upper_edge"], w20_res["upper_edge"], margins_w10, "upper"),
            "K37_to_W20_lower": compare_edges(comp["K37"]["lower_edge"], w20_res["lower_edge"], margins_k37, "lower"),
            "K37_to_W20_upper": compare_edges(comp["K37"]["upper_edge"], w20_res["upper_edge"], margins_k37, "upper"),
        },
        "peak_ram_mib": round(get_peak_ram_mib(), 2),
        "total_seconds": round(time.perf_counter() - t_case, 3),
    }
    save_json_atomic(ckpt_path, out)
    return out


def run_w40_for_case(case_name: str, cumulative_elapsed_s: float = 0.0) -> dict:
    """Run W40 \\ W20 (10,570 new points) with incremental 500-k checkpointing and pre-outcome feasibility gate."""
    final_ckpt = CKPT_DIR / f"part2_w40_{case_name}_final.json"
    if final_ckpt.exists():
        print(f"[Part2 W40] Loading completed final checkpoint for {case_name}: {final_ckpt}", flush=True)
        return json.loads(final_ckpt.read_text(encoding="utf-8"))

    w20_ckpt = CKPT_DIR / f"part2_w20_{case_name}.json"
    if not w20_ckpt.exists():
        raise FileNotFoundError(f"Missing W20 checkpoint {w20_ckpt}; run --stage w20 first.")
    w20_data = json.loads(w20_ckpt.read_text(encoding="utf-8"))

    # Evaluate pre-outcome S=40 feasibility gate per Section 5.2
    fc = w20_data["s40_pre_outcome_forecast"]
    t_proj = float(fc["T_proj_seconds"])
    peak_ram_mib = float(fc["peak_ram_mib_at_w10"])
    if peak_ram_mib < 0.0:
        peak_ram_mib = round(get_peak_ram_mib(), 2)
    gate = {
        "T_proj_seconds": t_proj,
        "per_case_limit_seconds": 16200.0,
        "cumulative_elapsed_before_s": float(cumulative_elapsed_s),
        "projected_total_elapsed_s": float(cumulative_elapsed_s + t_proj),
        "total_limit_seconds": 50400.0,
        "peak_ram_mib": peak_ram_mib,
        "ram_limit_mib": 16.0 * 1024.0,
        "pass_per_case": bool(t_proj <= 16200.0),
        "pass_cumulative": bool(cumulative_elapsed_s + t_proj <= 50400.0),
        "pass_ram": bool(peak_ram_mib <= 16.0 * 1024.0),
    }
    gate["proceed"] = bool(gate["pass_per_case"] and gate["pass_cumulative"] and gate["pass_ram"])
    print(f"\n=== [Part2 W40] Case {case_name} Pre-Outcome Gate: proceed={gate['proceed']} "
          f"(T_proj={t_proj/3600:.2f}h, cum+proj={(cumulative_elapsed_s+t_proj)/3600:.2f}h, RAM={peak_ram_mib:.1f} MiB) ===",
          flush=True)

    if not gate["proceed"]:
        res = {
            "case": case_name,
            "status": "untested_infeasible",
            "reason": "Failed pre-outcome S=40 feasibility gate",
            "feasibility_gate": gate,
        }
        save_json_atomic(final_ckpt, res)
        return res

    cfg = FROZEN_CASES[case_name]
    spec = cfg["spec"]
    nu = float(cfg["nu"])
    n = int(cfg["n"])
    below_band = int(cfg["below_band"])
    claim = [float(x) for x in cfg["claim"]]
    safe = [float(x) for x in cfg["safe"]]
    f_lo, f_hi = claim
    s_lo, s_hi = safe

    w40_all = wedge_grid_int_tuples(40)
    w40_new = [pt for pt in w40_all if not (pt[0] % 2 == 0 and pt[1] % 2 == 0 and pt[2] % 2 == 0)]
    assert len(w40_all) == 12341 and len(w40_new) == 10570

    # Fixed deterministic 50-point audit subset of W40 \ W20
    audit_indices = set(np.linspace(0, len(w40_new) - 1, 50, dtype=int).tolist())

    prog_ckpt = CKPT_DIR / f"part2_w40_{case_name}_progress.json"
    if prog_ckpt.exists():
        st = json.loads(prog_ckpt.read_text(encoding="utf-8"))
        start_idx = int(st["next_idx"])
        e_lo_cur = float(st["e_lo"])
        k_lo_cur = np.array(st["k_lo_vec"], float)
        e_hi_cur = float(st["e_hi"])
        k_hi_cur = np.array(st["k_hi_vec"], float)
        fails_claim = list(st["fails_claim"])
        odd_total = int(st["odd_total"])
        perturbed_total = int(st["perturbed_total"])
        n_lanczos_lo = int(st["n_lanczos_lo"])
        n_lanczos_hi = int(st["n_lanczos_hi"])
        n_fact_w40 = int(st["n_fact_w40"])
        n_explicit_fallback = int(st["n_explicit_fallback"])
        audit_tested = int(st["audit_tested"])
        audit_discrepancies = int(st["audit_discrepancies"])
        prior_seconds = float(st["elapsed_seconds"])
        print(f"  Resuming W40 for {case_name} from idx {start_idx}/{len(w40_new)} (prior {prior_seconds:.1f}s)", flush=True)
    else:
        s0 = w20_data["state_after_W20"]
        start_idx = 0
        e_lo_cur = float(s0["e_lo"])
        k_lo_cur = np.array(s0["k_lo_vec"], float)
        e_hi_cur = float(s0["e_hi"])
        k_hi_cur = np.array(s0["k_hi_vec"], float)
        fails_claim = list(s0["fails_claim"])
        odd_total = 0
        perturbed_total = 0
        n_lanczos_lo = int(s0["n_lanczos_lo"])
        n_lanczos_hi = int(s0["n_lanczos_hi"])
        n_fact_w40 = 0
        n_explicit_fallback = 0
        audit_tested = 0
        audit_discrepancies = 0
        prior_seconds = 0.0

    mesh, info = certify._mesh(spec, n, nu, phase=0.0)
    assert int(mesh.ndof) == int(w20_data["ndof"]) and int(mesh.ne) == int(w20_data["ne"])
    ic = bloch.InertiaCounter(mesh)
    t_run = time.perf_counter()
    overrun = False
    try:
        g_chk = gamma_acoustic_check(ic)
        if not g_chk["passed"]:
            raise RuntimeError(f"Gamma acoustic check failed on W40 mesh for {case_name}: {g_chk}")

        for idx in range(start_idx, len(w40_new)):
            elapsed_total = prior_seconds + (time.perf_counter() - t_run)
            if elapsed_total > 16200.0:
                overrun = True
                print(f"  [STOPPING RULE] Hard 4.5h wall hit at idx={idx}/{len(w40_new)} ({elapsed_total:.1f}s)", flush=True)
                break

            tup = w40_new[idx]
            kvec = (math.pi / 40.0) * np.array(tup, float)
            scr_lo = e_lo_cur * (1.0 + EPS_SCREEN)
            scr_hi = e_hi_cur * (1.0 - EPS_SCREEN)
            strict_sandwich = (scr_lo < f_lo) and (scr_hi > f_hi)
            is_audit_pt = idx in audit_indices

            if strict_sandwich and not is_audit_pt:
                c_slo, c_shi = ic.counts(kvec, [scr_lo, scr_hi])
                n_fact_w40 += 2
                odd_total += int(c_slo["odd"] + c_shi["odd"])
                perturbed_total += int(c_slo["perturbed"] + c_shi["perturbed"])

                lo_trig = (c_slo["below"] != below_band or c_slo["odd"] != 0 or c_slo["perturbed"] != 0)
                hi_trig = (c_shi["below"] != below_band or c_shi["odd"] != 0 or c_shi["perturbed"] != 0)
                if lo_trig or hi_trig:
                    n_explicit_fallback += 1
                    c_flo, c_fhi = ic.counts(kvec, [f_lo, f_hi])
                    n_fact_w40 += 2
                    odd_total += int(c_flo["odd"] + c_fhi["odd"])
                    perturbed_total += int(c_flo["perturbed"] + c_fhi["perturbed"])
                    if c_flo["below"] != below_band or c_fhi["below"] != below_band:
                        fails_claim.append({
                            "k_over_pi": (kvec / math.pi).tolist(),
                            "below_f_lo": int(c_flo["below"]),
                            "below_f_hi": int(c_fhi["below"]),
                        })
                    if c_slo["below"] < below_band or c_slo["odd"] != 0 or c_slo["perturbed"] != 0:
                        v = fast_edge_value(ic, kvec, below_band, "below", f_lo, tol=1e-9)
                        n_lanczos_lo += 1
                        if v > e_lo_cur:
                            e_lo_cur = v
                            k_lo_cur = kvec.copy()
                    if c_shi["below"] > below_band or c_shi["odd"] != 0 or c_shi["perturbed"] != 0:
                        v = fast_edge_value(ic, kvec, below_band, "above", f_hi, tol=1e-9)
                        n_lanczos_hi += 1
                        if v < e_hi_cur:
                            e_hi_cur = v
                            k_hi_cur = kvec.copy()
            else:
                # Explicit 4-shift evaluation (either audit point or non-strict sandwich)
                c_flo, c_fhi, c_slo, c_shi = ic.counts(kvec, [f_lo, f_hi, scr_lo, scr_hi])
                n_fact_w40 += 4
                for c in (c_flo, c_fhi, c_slo, c_shi):
                    odd_total += int(c["odd"])
                    perturbed_total += int(c["perturbed"])
                if not strict_sandwich:
                    n_explicit_fallback += 1
                if is_audit_pt and strict_sandwich:
                    audit_tested += 1
                    sand_ok = (c_slo["below"] == below_band and c_slo["odd"] == 0 and c_slo["perturbed"] == 0
                               and c_shi["below"] == below_band and c_shi["odd"] == 0 and c_shi["perturbed"] == 0)
                    exp_ok = (c_flo["below"] == below_band and c_flo["odd"] == 0 and c_flo["perturbed"] == 0
                              and c_fhi["below"] == below_band and c_fhi["odd"] == 0 and c_fhi["perturbed"] == 0)
                    if sand_ok and not exp_ok:
                        audit_discrepancies += 1
                if c_flo["below"] != below_band or c_fhi["below"] != below_band:
                    fails_claim.append({
                        "k_over_pi": (kvec / math.pi).tolist(),
                        "below_f_lo": int(c_flo["below"]),
                        "below_f_hi": int(c_fhi["below"]),
                    })
                if c_slo["below"] < below_band or c_slo["odd"] != 0 or c_slo["perturbed"] != 0:
                    v = fast_edge_value(ic, kvec, below_band, "below", f_lo, tol=1e-9)
                    n_lanczos_lo += 1
                    if v > e_lo_cur:
                        e_lo_cur = v
                        k_lo_cur = kvec.copy()
                if c_shi["below"] > below_band or c_shi["odd"] != 0 or c_shi["perturbed"] != 0:
                    v = fast_edge_value(ic, kvec, below_band, "above", f_hi, tol=1e-9)
                    n_lanczos_hi += 1
                    if v < e_hi_cur:
                        e_hi_cur = v
                        k_hi_cur = kvec.copy()

            if (idx + 1) % 500 == 0 or (idx + 1) == len(w40_new):
                elapsed_now = prior_seconds + (time.perf_counter() - t_run)
                rate = elapsed_now / (idx + 1)
                eta = rate * (len(w40_new) - (idx + 1))
                save_json_atomic(prog_ckpt, {
                    "case": case_name,
                    "next_idx": idx + 1,
                    "total_new": len(w40_new),
                    "e_lo": e_lo_cur,
                    "k_lo_vec": k_lo_cur.tolist(),
                    "e_hi": e_hi_cur,
                    "k_hi_vec": k_hi_cur.tolist(),
                    "fails_claim": fails_claim,
                    "odd_total": odd_total,
                    "perturbed_total": perturbed_total,
                    "n_lanczos_lo": n_lanczos_lo,
                    "n_lanczos_hi": n_lanczos_hi,
                    "n_fact_w40": n_fact_w40,
                    "n_explicit_fallback": n_explicit_fallback,
                    "audit_tested": audit_tested,
                    "audit_discrepancies": audit_discrepancies,
                    "elapsed_seconds": round(elapsed_now, 3),
                })
                print(f"    W40 {case_name}: {idx + 1}/{len(w40_new)} ({elapsed_now:.1f}s, ETA {eta/60:.1f}m) "
                      f"e_lo={e_lo_cur:.8f}, e_hi={e_hi_cur:.8f}, fails={len(fails_claim)}, "
                      f"lanczos=({n_lanczos_lo},{n_lanczos_hi})", flush=True)

        if overrun:
            res = {
                "case": case_name,
                "status": "untested_infeasible",
                "reason": "Exceeded hard 4.5h runtime wall on W40",
                "feasibility_gate": gate,
                "completed_points_before_stop": int(idx),
            }
            save_json_atomic(final_ckpt, res)
            return res

        # Tighten final extremizers + certified brackets + Parlett + safe counts
        ep_lo = solve_band_eigenpair(ic, k_lo_cur, below_band, "below", f_lo, tol=1e-10, bracket_rel_halfwidth=1e-7)
        ep_hi = solve_band_eigenpair(ic, k_hi_cur, below_band, "above", f_hi, tol=1e-10, bracket_rel_halfwidth=1e-7)
        e_lo_fin = float(ep_lo["f_val"])
        e_hi_fin = float(ep_hi["f_val"])
        brk_lo = compute_set_bracket(ep_lo, e_lo_fin, "below", EPS_SCREEN, exhaustive=False)
        brk_hi = compute_set_bracket(ep_hi, e_hi_fin, "above", EPS_SCREEN, exhaustive=False)

        cnt_ext_lo = ic.counts(k_lo_cur, [f_lo, f_hi, s_lo, s_hi])
        cnt_ext_hi = ic.counts(k_hi_cur, [f_lo, f_hi, s_lo, s_hi])
        odd_scan_and_bracket = odd_total + brk_lo["odd_total"] + brk_hi["odd_total"]
        pert_scan_and_bracket = perturbed_total + brk_lo["perturbed_total"] + brk_hi["perturbed_total"]
        odd_ext_safe = sum(int(c["odd"]) for c in cnt_ext_lo + cnt_ext_hi)
        pert_ext_safe = sum(int(c["perturbed"]) for c in cnt_ext_lo + cnt_ext_hi)
        odd_total = odd_scan_and_bracket + odd_ext_safe
        perturbed_total = pert_scan_and_bracket + pert_ext_safe
    finally:
        ic.free()

    total_w40_s = prior_seconds + (time.perf_counter() - t_run)
    w40_res = {
        "case": case_name,
        "status": "completed",
        "feasibility_gate": gate,
        "S": 40,
        "n_k_cumulative": 12341,
        "n_k_new": 10570,
        "n_fail_claim": len(fails_claim),
        "fails_claim": fails_claim[:20],
        "odd_total": int(odd_total),
        "perturbed_total": int(perturbed_total),
        "flags_breakdown": {
            "scan_and_bracket": {"odd": int(odd_scan_and_bracket), "perturbed": int(pert_scan_and_bracket)},
            "extremizer_safe_counts": {"odd": int(odd_ext_safe), "perturbed": int(pert_ext_safe)},
        },
        "n_factorizations_new": int(n_fact_w40),
        "n_explicit_fallback": int(n_explicit_fallback),
        "n_lanczos_lo_cumulative": int(n_lanczos_lo),
        "n_lanczos_hi_cumulative": int(n_lanczos_hi),
        "sandwich_audit": {
            "tested": int(audit_tested),
            "discrepancies": int(audit_discrepancies),
        },
        "extremizer_safe_counts": {
            "at_k_lo": cnt_ext_lo,
            "at_k_hi": cnt_ext_hi,
            "safe_lo_pass_at_k_lo": bool(cnt_ext_lo[2]["below"] == below_band),
            "safe_hi_pass_at_k_hi": bool(cnt_ext_hi[3]["below"] == below_band),
        },
        "lower_edge": {
            "e": e_lo_fin,
            "k_over_pi": (k_lo_cur / math.pi).tolist(),
            "L": brk_lo["L"],
            "U": brk_lo["U"],
            "u_solver": brk_lo["u_solver"],
            "u_solver_rel": brk_lo["u_solver_rel"],
            "parlett": ep_lo["parlett"],
            "bracket": ep_lo["bracket"],
        },
        "upper_edge": {
            "e": e_hi_fin,
            "k_over_pi": (k_hi_cur / math.pi).tolist(),
            "L": brk_hi["L"],
            "U": brk_hi["U"],
            "u_solver": brk_hi["u_solver"],
            "u_solver_rel": brk_hi["u_solver_rel"],
            "parlett": ep_hi["parlett"],
            "bracket": ep_hi["bracket"],
        },
        "peak_ram_mib": round(get_peak_ram_mib(), 2),
        "seconds_new": round(total_w40_s, 3),
    }

    # Add comparisons W20 -> W40 and K37 -> W40
    margins_w20 = w20_data["margins"]["W20"]
    margins_k37 = w20_data["margins"]["K37"]
    w40_res["comparisons"] = {
        "W20_to_W40_lower": compare_edges(w20_data["W20"]["lower_edge"], w40_res["lower_edge"], margins_w20, "lower"),
        "W20_to_W40_upper": compare_edges(w20_data["W20"]["upper_edge"], w40_res["upper_edge"], margins_w20, "upper"),
        "K37_to_W40_lower": compare_edges(w20_data["comparators"]["K37"]["lower_edge"], w40_res["lower_edge"], margins_k37, "lower"),
        "K37_to_W40_upper": compare_edges(w20_data["comparators"]["K37"]["upper_edge"], w40_res["upper_edge"], margins_k37, "upper"),
        "K21_to_W40_lower": compare_edges(w20_data["comparators"]["K21"]["lower_edge"], w40_res["lower_edge"], margins_k37, "lower"),
        "K21_to_W40_upper": compare_edges(w20_data["comparators"]["K21"]["upper_edge"], w40_res["upper_edge"], margins_k37, "upper"),
        "K25_to_W40_lower": compare_edges(w20_data["comparators"]["K25"]["lower_edge"], w40_res["lower_edge"], margins_k37, "lower"),
        "K25_to_W40_upper": compare_edges(w20_data["comparators"]["K25"]["upper_edge"], w40_res["upper_edge"], margins_k37, "upper"),
    }

    save_json_atomic(final_ckpt, w40_res)
    return w40_res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["w20", "w40"], required=True)
    parser.add_argument("--case", choices=PART2_CASES, default=None)
    parser.add_argument("--cumulative-elapsed-s", type=float, default=0.0)
    args = parser.parse_args()

    rt = get_runtime_info()
    print("Runtime:", rt, flush=True)

    if args.stage == "w20":
        t0 = time.perf_counter()
        cases = [args.case] if args.case else PART2_CASES
        results = {}
        for c in cases:
            results[c] = run_w10_and_w20_for_case(c)
        if args.case is None:
            save_json_atomic(T02_DIR / "part2_w20_all.json", {
                "runtime": rt,
                "total_seconds": round(time.perf_counter() - t0, 3),
                "cases": results,
            })
        print(f"Stage w20 finished in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        cases = [args.case] if args.case else W40_ORDER
        cum = float(args.cumulative_elapsed_s)
        results = {}
        for c in cases:
            t_c = time.perf_counter()
            results[c] = run_w40_for_case(c, cumulative_elapsed_s=cum)
            cum += time.perf_counter() - t_c
        if args.case is None:
            save_json_atomic(T02_DIR / "part2_w40_all.json", {
                "runtime": rt,
                "cases": results,
            })


if __name__ == "__main__":
    main()
