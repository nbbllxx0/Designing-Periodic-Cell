"""Part 1 of T02: Historical 12-Row Identity Reconciliation and Matched A.1 R-Point Control."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from t02_core import (
    CKPT_DIR,
    FROZEN_CASES,
    T02_DIR,
    VERIF_DIR,
    bloch,
    certify,
    gamma_acoustic_check,
    get_peak_ram_mib,
    get_runtime_info,
    save_json_atomic,
    solve_band_eigenpair,
)


def _float_eq(a: float | None, b: float | None, tol: float = 1e-12) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def _params_diff(p_scan: dict, p_up: dict, tol: float = 1e-12) -> list[dict]:
    diffs = []
    keys = sorted(set(p_scan.keys()) | set(p_up.keys()))
    for k in keys:
        if k not in p_scan or k not in p_up:
            diffs.append({"field": f"params.{k}", "scan": p_scan.get(k), "upstream": p_up.get(k)})
        else:
            v1, v2 = p_scan[k], p_up[k]
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                if not _float_eq(v1, v2, tol):
                    diffs.append({"field": f"params.{k}", "scan": v1, "upstream": v2, "abs_diff": abs(v1 - v2)})
            elif v1 != v2:
                diffs.append({"field": f"params.{k}", "scan": v1, "upstream": v2})
    return diffs


def reconcile_historical_12_rows() -> dict:
    v11 = json.loads((VERIF_DIR / "v11" / "kscan_n20_S20.json").read_text(encoding="utf-8"))
    v12 = json.loads((VERIF_DIR / "v12" / "kscan_power_n20_S20.json").read_text(encoding="utf-8"))
    audit = json.loads((VERIF_DIR / "v12" / "gap_guard_audit.json").read_text(encoding="utf-8"))
    v1b_cells = json.loads((VERIF_DIR / "v1b" / "cells.json").read_text(encoding="utf-8"))

    v12_by_case = {r["case"]: r for r in v12}
    audit_by_case = {r["case"]: r for r in audit}
    v1b_cells_by_id = {c["id"]: c for c in v1b_cells["cells"]}

    v6_cert_map = {
        "mount_PA12": VERIF_DIR / "v6" / "case1" / "session_design" / "certificates" / "7db650ec44d50a1d_08d26401ae0bf0dc.json",
        "filter_PA12": VERIF_DIR / "v6" / "case2" / "session_PA12" / "certificates" / "e5519f4fdbef64db_e212dc39bc22b626.json",
        "filter_316L": VERIF_DIR / "v6" / "case2" / "session_316L" / "certificates" / "f1d00ed043a926f1_0dc7c12bea6f73f4.json",
    }

    rows = []
    for r11 in v11:
        case = r11["case"]
        src = r11["src"]
        r12 = v12_by_case[case]
        raud = audit_by_case.get(case)

        # Load authoritative upstream record
        if src == "V1c":
            up_path = VERIF_DIR / "dolfinx" / f"{case}.json"
            up = json.loads(up_path.read_text(encoding="utf-8"))
            up_spec = up["spec"]
            up_nu = up["nu"]
            up_below = up["below_band"]
            up_claim = up["claim"]
            up_edges20 = up["amm_edges"]["20"]
            up_safe = up["amm_safe"]
            up_source_label = f"results/verification/dolfinx/{case}.json"
        elif src == "V1b":
            up_path = VERIF_DIR / "v1b" / f"{case}_amm.json"
            up = json.loads(up_path.read_text(encoding="utf-8"))
            cell_meta = v1b_cells_by_id[case]
            up_spec = up["spec"]
            assert up_spec == cell_meta["spec"], "v1b cert vs cells.json spec mismatch"
            up_nu = up["solver"]["nu"]
            b = up["blocks"]["bloch"]
            up_below = b["claim"]["below_band"]
            up_claim = [b["claim"]["f_lo"], b["claim"]["f_hi"]]
            up_edges20 = b["convergence"]["edges"]["20"]
            up_safe = b["convergence"]["safe_interval"]
            up_source_label = f"results/verification/v1b/{case}_amm.json (+ cells.json)"
        elif src == "V6":
            up_path = v6_cert_map[case]
            up = json.loads(up_path.read_text(encoding="utf-8"))
            up_spec = up["spec"]
            up_nu = up["solver"]["nu"]
            b = up["blocks"]["bloch"]
            up_below = b["claim"]["below_band"]
            up_claim = [b["claim"]["f_lo"], b["claim"]["f_hi"]]
            up_edges20 = b["convergence"]["edges"]["20"]
            up_safe = b["convergence"]["safe_interval"]
            up_source_label = str(up_path.relative_to(VERIF_DIR.parent.parent)).replace("\\", "/")
        else:
            raise ValueError(f"Unknown src: {src}")

        diffs = []
        scan_spec = r11["spec"]
        if scan_spec["family"] != up_spec["family"]:
            diffs.append({"field": "family", "scan": scan_spec["family"], "upstream": up_spec["family"]})
        if scan_spec["kind"] != up_spec["kind"]:
            diffs.append({"field": "kind", "scan": scan_spec["kind"], "upstream": up_spec["kind"]})
        diffs.extend(_params_diff(scan_spec["params"], up_spec["params"], tol=1e-12))

        if not _float_eq(r11["nu"], up_nu, 1e-12):
            diffs.append({"field": "nu", "scan": r11["nu"], "upstream": up_nu})
        if r11["below_band"] != up_below or r12["below_band"] != up_below:
            diffs.append({"field": "below_band", "scan_v11": r11["below_band"], "scan_v12": r12["below_band"], "upstream": up_below})
        for idx, cname in ((0, "claim_f_lo"), (1, "claim_f_hi")):
            if not _float_eq(r11["claim"][idx], up_claim[idx], 1e-12) or not _float_eq(r12["claim"][idx], up_claim[idx], 1e-12):
                diffs.append({"field": cname, "scan_v11": r11["claim"][idx], "scan_v12": r12["claim"][idx], "upstream": up_claim[idx]})
        if not _float_eq(r12["lo20_37pt"], up_edges20[0], 1e-12):
            diffs.append({"field": "lo20_37pt", "scan_v12": r12["lo20_37pt"], "upstream": up_edges20[0], "abs_diff": abs(r12["lo20_37pt"] - up_edges20[0])})
        if not _float_eq(r12["hi20_37pt"], up_edges20[1], 1e-12):
            diffs.append({"field": "hi20_37pt", "scan_v12": r12["hi20_37pt"], "upstream": up_edges20[1], "abs_diff": abs(r12["hi20_37pt"] - up_edges20[1])})
        for idx, sname in ((0, "safe_lo"), (1, "safe_hi")):
            if not _float_eq(r12["safe"][idx], up_safe[idx], 1e-12):
                diffs.append({"field": sname, "scan_v12": r12["safe"][idx], "upstream": up_safe[idx], "abs_diff": abs(r12["safe"][idx] - up_safe[idx])})

        # Released-rule feature check at finest Bloch edge resolution n=40 on upstream spec
        feat40 = certify.feature_check(up_spec, 40)
        cap2_certified = bool(raud["cap2"]["certified"]) if raud else None
        released_rule_certified = bool(cap2_certified and feat40["passed"]) if cap2_certified is not None else None

        status = "matched_identity" if len(diffs) == 0 else "mismatched_identity"
        rows.append({
            "case": case,
            "src": src,
            "upstream_source": up_source_label,
            "status": status,
            "diffs": diffs,
            "scan_spec": scan_spec,
            "upstream_spec": up_spec,
            "nu": up_nu,
            "below_band": up_below,
            "n_k": r11["n_k"],
            "n_fail_v11": r11["n_fail"],
            "numerical_flags_v11": r11["numerical_flags"],
            "n_miss_lo_v12": r12["n_miss_lo"],
            "n_miss_hi_v12": r12["n_miss_hi"],
            "excess_lo_pct_v12": r12["excess_lo_pct"],
            "excess_hi_pct_v12": r12["excess_hi_pct"],
            "beyond_safe_lo_v12": r12["beyond_safe_lo"],
            "beyond_safe_hi_v12": r12["beyond_safe_hi"],
            "gap_guard_audit_cap2_certified": cap2_certified,
            "feature_check_n40": feat40,
            "released_rule_certified_n40": released_rule_certified,
        })

    matched = [r for r in rows if r["status"] == "matched_identity"]
    mismatched = [r for r in rows if r["status"] != "matched_identity"]
    matched_released_cert = [r for r in matched if r["released_rule_certified_n40"]]
    matched_feature_failed = [r for r in matched if not r["feature_check_n40"]["passed"]]

    summary = {
        "total_historical_rows": len(rows),
        "matched_identity_count": len(matched),
        "mismatched_identity_count": len(mismatched),
        "mismatched_cases": [r["case"] for r in mismatched],
        "matched_total_k_points": sum(r["n_k"] for r in matched),
        "historical_pooled_k_points_including_mismatch": sum(r["n_k"] for r in rows),
        "matched_total_claim_failures": sum(r["n_fail_v11"] for r in matched),
        "matched_total_numerical_flags": sum(r["numerical_flags_v11"] for r in matched),
        "matched_total_miss_lo_v12": sum(r["n_miss_lo_v12"] for r in matched),
        "matched_total_miss_hi_v12": sum(r["n_miss_hi_v12"] for r in matched),
        "matched_max_excess_lo_pct_v12": max((r["excess_lo_pct_v12"] for r in matched), default=0.0),
        "matched_max_excess_hi_pct_v12": max((r["excess_hi_pct_v12"] for r in matched), default=0.0),
        "matched_released_rule_certified_count": len(matched_released_cert),
        "matched_feature_failed_n40_count": len(matched_feature_failed),
        "matched_feature_failed_n40_cases": [
            {"case": r["case"], "voxels_at_n40": r["feature_check_n40"]["voxels"], "size": r["feature_check_n40"]["size"]}
            for r in matched_feature_failed
        ],
        "matched_families": sorted({f"{r['upstream_spec']['family']}/{r['upstream_spec']['kind']}" for r in matched}),
    }
    return {"summary": summary, "rows": rows}


def run_matched_r_point_control() -> dict:
    """Part 1.2: Matched exact vs rounded R-point (and X-point) control at n=20, phase=0."""
    exact_cfg = FROZEN_CASES["sl_exact"]
    round_cfg = FROZEN_CASES["sl_rounded"]
    claim = exact_cfg["claim"]
    safe = exact_cfg["safe"]
    f_lo, f_hi = claim
    s_lo, s_hi = safe
    below_band = exact_cfg["below_band"]

    k_R = np.pi * np.array([1.0, 1.0, 1.0], float)
    k_X = np.pi * np.array([1.0, 0.0, 0.0], float)

    results = {}
    for name, cfg in (("sl_exact", exact_cfg), ("sl_rounded", round_cfg)):
        t0 = time.perf_counter()
        mesh, info = certify._mesh(cfg["spec"], cfg["n"], cfg["nu"], phase=0.0)
        ic = bloch.InertiaCounter(mesh)
        try:
            g_chk = gamma_acoustic_check(ic)
            # 1) Exact amm.bloch.InertiaCounter.edge reproduction (tol=1e-7, v0 seed 12345)
            f6_R_amm = ic.edge(k_R, f_lo, "below")
            f7_X_amm = ic.edge(k_X, f_hi, "above")

            # 2) Tightened Lanczos (tol=1e-10), Parlett M^-1 bound, and inertia bracket <= 1e-8 f*
            ep_R_b6 = solve_band_eigenpair(ic, k_R, below_band, "below", f_lo, tol=1e-10, bracket_rel_halfwidth=1e-8)
            ep_X_b7 = solve_band_eigenpair(ic, k_X, below_band, "above", f_hi, tol=1e-10, bracket_rel_halfwidth=1e-8)

            # 3) Explicit inertia counts at claim and safe guard endpoints at R and X
            counts_R = ic.counts(k_R, [f_lo, f_hi, s_lo, s_hi])
            counts_X = ic.counts(k_X, [f_lo, f_hi, s_lo, s_hi])
        finally:
            ic.free()

        results[name] = {
            "spec": cfg["spec"],
            "nu": cfg["nu"],
            "n": cfg["n"],
            "phase": 0.0,
            "ndof": int(mesh.ndof),
            "ne": int(mesh.ne),
            "density": float(info["density"]),
            "gamma_check": g_chk,
            "amm_edge_f6_R_tol1e7": float(f6_R_amm),
            "amm_edge_f7_X_tol1e7": float(f7_X_amm),
            "tight_f6_R": ep_R_b6,
            "tight_f7_X": ep_X_b7,
            "counts_R_claim_safe": counts_R,
            "counts_X_claim_safe": counts_X,
            "seconds": round(time.perf_counter() - t0, 3),
        }

    # Comparisons against archived baselines
    arch_lo = exact_cfg["archived_37pt_edges"][0]
    arch_hi = exact_cfg["archived_37pt_edges"][1]
    hist_round_R = round_cfg["historical_rounded_R"]
    hist_excess_pct = (hist_round_R - arch_lo) / arch_lo * 100.0

    ex_R = results["sl_exact"]["tight_f6_R"]["f_val"]
    rd_R = results["sl_rounded"]["tight_f6_R"]["f_val"]
    ex_R_amm = results["sl_exact"]["amm_edge_f6_R_tol1e7"]
    rd_R_amm = results["sl_rounded"]["amm_edge_f6_R_tol1e7"]
    ex_X = results["sl_exact"]["tight_f7_X"]["f_val"]
    ex_X_amm = results["sl_exact"]["amm_edge_f7_X_tol1e7"]

    u_ex_R = results["sl_exact"]["tight_f6_R"]["u_solver_point"]
    u_rd_R = results["sl_rounded"]["tight_f6_R"]["u_solver_point"]
    u_ex_X = results["sl_exact"]["tight_f7_X"]["u_solver_point"]

    diff_exact_vs_arch_lo = abs(ex_R - arch_lo)
    diff_exact_amm_vs_arch_lo = abs(ex_R_amm - arch_lo)
    diff_round_vs_hist_R = abs(rd_R - hist_round_R)
    diff_round_amm_vs_hist_R = abs(rd_R_amm - hist_round_R)
    diff_exact_vs_arch_hi = abs(ex_X - arch_hi)
    diff_exact_amm_vs_arch_hi = abs(ex_X_amm - arch_hi)

    delta_f6_R = rd_R - ex_R
    delta_f6_R_pct = delta_f6_R / ex_R * 100.0
    delta_f6_R_amm = rd_R_amm - ex_R_amm
    delta_f6_R_amm_pct = delta_f6_R_amm / ex_R_amm * 100.0
    attribution_fraction = delta_f6_R / (hist_round_R - arch_lo)

    # Qualification checks per Section 6.1
    qual_checks = {
        "gamma_exact_ok": results["sl_exact"]["gamma_check"]["passed"],
        "gamma_rounded_ok": results["sl_rounded"]["gamma_check"]["passed"],
        "zero_odd_perturbed": (
            results["sl_exact"]["tight_f6_R"]["bracket"]["odd_total"] == 0
            and results["sl_exact"]["tight_f6_R"]["bracket"]["perturbed_total"] == 0
            and results["sl_rounded"]["tight_f6_R"]["bracket"]["odd_total"] == 0
            and results["sl_rounded"]["tight_f6_R"]["bracket"]["perturbed_total"] == 0
            and results["sl_exact"]["tight_f7_X"]["bracket"]["odd_total"] == 0
            and results["sl_exact"]["tight_f7_X"]["bracket"]["perturbed_total"] == 0
            and all(c["odd"] == 0 and c["perturbed"] == 0 for c in results["sl_exact"]["counts_R_claim_safe"])
            and all(c["odd"] == 0 and c["perturbed"] == 0 for c in results["sl_rounded"]["counts_R_claim_safe"])
        ),
        "u_solver_exact_R_le_1e7_rel": (u_ex_R <= 1e-7 * ex_R),
        "u_solver_rounded_R_le_1e7_rel": (u_rd_R <= 1e-7 * rd_R),
        "u_solver_exact_X_le_1e7_rel": (u_ex_X <= 1e-7 * ex_X),
    }
    qualified = all(qual_checks.values())

    exact_matches_sparse = bool(diff_exact_vs_arch_lo <= u_ex_R)
    round_matches_hist = bool(diff_round_vs_hist_R <= u_rd_R)
    verdict = "supports" if (qualified and exact_matches_sparse and round_matches_hist and abs(delta_f6_R_pct - hist_excess_pct) < 1e-6) else (
        "inconclusive" if not qualified else "contradicts"
    )

    return {
        "meshes": results,
        "comparison": {
            "archived_exact_lo20_37pt": arch_lo,
            "archived_exact_hi20_37pt": arch_hi,
            "historical_rounded_dense_max_R": hist_round_R,
            "historical_reported_excess_pct": hist_excess_pct,
            "reproduced_exact_f6_R_tight": ex_R,
            "reproduced_exact_f6_R_amm_tol1e7": ex_R_amm,
            "abs_diff_exact_tight_vs_archived": diff_exact_vs_arch_lo,
            "abs_diff_exact_amm_vs_archived": diff_exact_amm_vs_arch_lo,
            "u_solver_exact_R": u_ex_R,
            "exact_matches_archived_within_u_solver": exact_matches_sparse,
            "reproduced_rounded_f6_R_tight": rd_R,
            "reproduced_rounded_f6_R_amm_tol1e7": rd_R_amm,
            "abs_diff_rounded_tight_vs_historical": diff_round_vs_hist_R,
            "abs_diff_rounded_amm_vs_historical": diff_round_amm_vs_hist_R,
            "u_solver_rounded_R": u_rd_R,
            "rounded_matches_historical_within_u_solver": round_matches_hist,
            "reproduced_exact_f7_X_tight": ex_X,
            "reproduced_exact_f7_X_amm_tol1e7": ex_X_amm,
            "abs_diff_exact_X_tight_vs_archived": diff_exact_vs_arch_hi,
            "abs_diff_exact_X_amm_vs_archived": diff_exact_amm_vs_arch_hi,
            "u_solver_exact_X": u_ex_X,
            "delta_f6_R_rounded_minus_exact": delta_f6_R,
            "delta_f6_R_rel_pct": delta_f6_R_pct,
            "delta_f6_R_amm_tol1e7": delta_f6_R_amm,
            "delta_f6_R_amm_rel_pct": delta_f6_R_amm_pct,
            "u_delta_R": u_ex_R + u_rd_R,
            "fraction_of_historical_exceedance_explained_at_R": attribution_fraction,
        },
        "qualification": {"checks": qual_checks, "qualified": qualified},
        "verdict_A1": verdict,
    }


def main() -> None:
    t0 = time.perf_counter()
    rt = get_runtime_info()
    print("Runtime:", rt, flush=True)

    print("Running 12-row historical reconciliation...", flush=True)
    reconcil = reconcile_historical_12_rows()
    save_json_atomic(CKPT_DIR / "part1_reconciliation.json", reconcil)
    print("Reconciliation summary:", json.dumps(reconcil["summary"], indent=2), flush=True)

    print("Running matched exact vs rounded R-point control...", flush=True)
    r_ctrl = run_matched_r_point_control()
    save_json_atomic(CKPT_DIR / "part1_r_control.json", r_ctrl)

    out = {
        "runtime": rt,
        "peak_ram_mib": get_peak_ram_mib(),
        "total_seconds": round(time.perf_counter() - t0, 3),
        "reconciliation": reconcil,
        "r_point_control": r_ctrl,
    }
    save_json_atomic(T02_DIR / "part1_results.json", out)
    print("Part 1 complete! Verdict A.1:", r_ctrl["verdict_A1"], flush=True)
    print("Comparison:", json.dumps(r_ctrl["comparison"], indent=2), flush=True)


if __name__ == "__main__":
    main()
