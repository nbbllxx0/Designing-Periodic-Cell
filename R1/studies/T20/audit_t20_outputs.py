"""Read-only verification & number-extraction audit script for Task T20 outputs."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

T20_DIR = Path(__file__).resolve().parent
PLAN_PATH = T20_DIR / "ANALYSIS_PLAN.md"
EXPECTED_SHA256 = "7d5da933adaf857a608a9270c7da32c8cfa787abf51540b62e2305b05536ba7d"

def main():
    sha = hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest()
    print(f"ANALYSIS_PLAN.md sha256: {sha} | match={sha == EXPECTED_SHA256}")
    assert sha == EXPECTED_SHA256

    s = json.load(open(T20_DIR / "t20_summary.json", encoding="utf-8"))
    l1 = json.load(open(T20_DIR / "fixed_k_shifts.json", encoding="utf-8"))["rows"]
    l2 = json.load(open(T20_DIR / "sampled_boundary_shifts.json", encoding="utf-8"))["rows"]
    l3 = json.load(open(T20_DIR / "verdict_effects.json", encoding="utf-8"))

    print("\n--- STAGE 0 ---")
    st0 = s["stage0"]
    print("all_passed:", st0["all_passed"], "base max_err_ref/safe:", st0["baseline_reproduction"]["max_err_ref"], st0["baseline_reproduction"]["max_err_safe"])
    for r in st0["real_vs_2n_equivalence"]:
        print("  real_vs_2n:", r["name"], "max_dlam=", f"{r['max_abs_dlam']:.3e}", "inertia_same=", r["inertia_identical"])
    print("  method_b_vs_a:", st0["method_b_vs_a_crosscheck"])

    print("\n--- STRATUM W1 (Q1 Identity) ---")
    w1_rows = [r for r in l1 if r["stratum"] == "W1" and not r["is_rigid"]]
    for case in ["cb_c0.8_w0.3_nu0.3", "strut_bcc_R0.27_r0.06_nu0.342", "cb_c0.6_w0.3_nu0.3"]:
        for src in ["dfx", "amm"]:
            sub = [r for r in w1_rows if r["case"] == case and r["archive_source"] == src]
            sealed = [r for r in sub if not r["prior_T15_qualification_overlap"]]
            ov = [r for r in sub if r["prior_T15_qualification_overlap"]]
            mx_all = max(sub, key=lambda r: abs(r["df_signed"]))
            mx_s = max(sealed, key=lambda r: abs(r["df_signed"]))
            mx_u = max(r["u_idx"] for r in sub)
            print(
                f"  {case:30s} {src}: all max|df|={abs(mx_all['df_signed']):.3e} (b{mx_all['band_1based']} k={mx_all['k_over_pi']} res_h={mx_all['rel_res_hist']:.3e}), "
                f"sealed max|df|={abs(mx_s['df_signed']):.3e}, max_u={mx_u:.3e}, n_ov_modes={len(ov)}"
            )
    # Specifically check worst historical Q1 DFX residual row (cb_c0.8_w0.3 Gamma b7) and worst AMM Q1 row (strut_bcc near-Gamma b1)
    for r in w1_rows:
        if r["case"] == "cb_c0.8_w0.3_nu0.3" and r["archive_source"] == "dfx" and r["k_over_pi"] == [0.0, 0.0, 0.0] and r["band_1based"] == 7:
            print("  Worst DFX Q1 (cb_c0.8 Gamma b7):", r["rel_res_hist"], "df_signed=", r["df_signed"], "u_idx=", r["u_idx"])
        if r["case"] == "strut_bcc_R0.27_r0.06_nu0.342" and r["archive_source"] == "amm" and r["band_1based"] == 1 and r["prior_T15_qualification_overlap"]:
            print("  Worst AMM Q1 (bcc near-G b1 [T15 overlap]):", r["rel_res_hist"], "df_signed=", r["df_signed"], "u_idx=", r["u_idx"])

    print("\n--- STRATUM W2 (BCC & Schwarz P Q2 maxima) ---")
    for r in s["w2_summary"]["rows"]:
        print(" ", r)

    print("\n--- LAYER 2: COMPETING-K OVERLAPS OR EXTREMIZER CHANGES ---")
    for r in l2:
        if r.get("extremizer_changed") or r.get("competing_k_overlap"):
            print(
                f"  {r['stratum']} {r['case']:30s} {r['model']:8s} n={r['level']:2d} {r['domain']:5s} {r['side']:2s}: "
                f"ext_chg={r['extremizer_changed']} overlap={r['competing_k_overlap']} "
                f"k_hist={r['k_hist_over_pi']} k_cert={r['k_cert_over_pi']} de={r['de_signed']:.3e} u={r['u_idx']:.3e}"
            )

    print("\n--- LAYER 2: MAX |de_signed| AND MAX u_idx BY MODEL ---")
    for mod in sorted({r["model"] for r in l2}):
        sub = [r for r in l2 if r["model"] == mod and r.get("de_signed") is not None]
        mx_de = max(sub, key=lambda r: abs(r["de_signed"]))
        mx_u = max(sub, key=lambda r: r["u_idx"])
        print(
            f"  {mod:10s}: n={len(sub):3d}, max|de|={abs(mx_de['de_signed']):.3e} ({mx_de['case']} n={mx_de['level']} ph={mx_de['phase']} {mx_de['domain']} {mx_de['side']}), "
            f"max_u={mx_u['u_idx']:.3e} ({mx_u['case']} n={mx_u['level']} ph={mx_u['phase']} {mx_u['domain']} {mx_u['side']})"
        )

    print("\n--- LAYER 1: FINEST-LEVEL Q2 EXTREMA WITH HIST RES > 1e-8 ---")
    for r in l1:
        if r["model"].startswith("q2") and r.get("rel_res_hist") is not None and r["rel_res_hist"] > 1e-8 and r["level"] in (20, 30):
            print(
                f"  {r['stratum']} {r['case']:30s} n={r['level']} b{r['band_1based']} k={r['k_over_pi']}: "
                f"res_h={r['rel_res_hist']:.3e} -> df={r['df_signed']:+.3e} +/- {r['u_idx']:.2e} (rel_K={r['rel_res_K']:.2e})"
            )

    print("\n--- LAYER 3: CLAIM DECISIONS ---")
    for r in l3["claim_decisions"]:
        print(
            f"  {r['stratum']} {r['case']:30s} {r['rule']:6s}: out={r['outcome']:12s} "
            f"cc=({r['claim_counts_passed_n1']},{r['claim_counts_passed_n2']}) "
            f"cir={r['claim_inside_ref_hist']}->{r['claim_inside_ref_corners']} "
            f"cifg={r['claim_inside_finest_gap_hist']}->{r['claim_inside_finest_gap_corners']} "
            f"pub={r['public_verdict_hist']}->{r['public_verdict_corners']} "
            f"max/tau={r.get('max_combined_over_tau'):.6e}"
        )

    print("\n--- LAYER 3: THRESHOLD RATIO MAXIMA ---")
    for k, v in s.get("threshold_ratio_maxima", {}).items():
        print(f"  {k:28s}: {v['max_combined_over_tau']:.6e} ({v['kind']} {v['case']} {v.get('side')} {v['rule']})")

    print("\n--- LAYER 3: COARSE REFERENCE CHECKS & MULTI-LEVEL RIGOROUS CONFORMING CHECKS ---")
    for r in l3["coarse_reference_checks"]:
        print(
            f"  coarse_ref {r['case']:25s} {r['side']:2s}: n_k={r['n_k_coarse']} res={r['resolved']} "
            f"ext_hist={r['ext_hist']:.10f} d_ext={r['d_ext_signed']:+.5e} +/- {r['u_idx_prop_ext']:.3e} "
            f"branch_inv={r['ref_branch_invariant']}"
        )
    for r in l3.get("upper_bounds_over_sampled_k", []):
        print(
            f"  ub_multi   {r['case']:30s}: n_k={r['n_k_union']} res={r['competing_k_resolved']} "
            f"ub_lo={r['ub_lo_hist']:.10f} ({r['dub_lo_signed']:+.3e}+/-{r['u_idx_ub_lo']:.2e}) "
            f"ub_hi={r['ub_hi_hist']:.10f} ({r['dub_hi_signed']:+.3e}+/-{r['u_idx_ub_hi']:.2e})"
        )
    for r in l3["edge_decisions"]:
        if r.get("rigorous_check"):
            rc = r["rigorous_check"]
            print(
                f"  rigorous {r['case']:30s} {r['side']} {r['rule']:6s} [{r['n_joint_corners']:3d}c]: "
                f"{rc['name']} hist={rc['hist']} corners={rc['cert_corners']} unchanged={rc['unchanged']} ub_hist={rc['ub_hist']:.10f}"
            )

    print("\n--- LAYER 1 HIST_PER_K_AVAILABLE COUNTS ---")
    n_h = sum(1 for r in l1 if r.get("hist_per_k_available"))
    n_a = sum(1 for r in l1 if not r.get("hist_per_k_available"))
    print(f"  total={len(l1)}, with_hist_per_k={n_h}, amm_certified_only={n_a}")

    print("\n--- EDGE CORNER COUNTS ---")
    from collections import Counter
    print("  n_joint_corners distribution:", dict(Counter(r.get("n_joint_corners") for r in l3["edge_decisions"])))

    # Count distinct physical pencils across all checkpoints (case-insensitive Windows glob excludes summary files)
    w1_ck = [p for p in (T20_DIR / "checkpoints" / "W1").glob("W1*.json") if p.name.lower() != "w1_summary.json"]
    w2_ck = [p for p in (T20_DIR / "checkpoints" / "W2").glob("W2*.json") if p.name.lower() != "w2_summary.json"]
    w3_q2 = list((T20_DIR / "checkpoints" / "W3" / "pencils_q2").glob("*.json"))
    w3_am = list((T20_DIR / "checkpoints" / "W3" / "pencils_amm").glob("*.json"))
    w4_q2 = list((T20_DIR / "checkpoints" / "W4" / "pencils_q2").glob("*.json"))
    w4_am = list((T20_DIR / "checkpoints" / "W4" / "pencils_amm").glob("*.json"))
    print(
        f"\nCheckpoint counts: W1={len(w1_ck)}, W2={len(w2_ck)}, "
        f"W3_q2={len(w3_q2)}, W3_amm={len(w3_am)}, W4_q2={len(w4_q2)}, W4_amm={len(w4_am)}, "
        f"TOTAL={len(w1_ck)+len(w2_ck)+len(w3_q2)+len(w3_am)+len(w4_q2)+len(w4_am)}"
    )
    # Count T15 overlaps & reused W2
    n_ov_pencils = 0
    for p in w1_ck + w2_ck + w3_q2 + w4_q2:
        d = json.load(open(p, encoding="utf-8"))
        if d.get("prior_T15_qualification_overlap") and not d.get("reused_from"):
            n_ov_pencils += 1
            print("  T15 overlap pencil:", p.relative_to(T20_DIR))
    print(f"Total unique prior_T15_qualification_overlap pencils (excluding reused copies): {n_ov_pencils}")

    print("\n--- METHOD B STIFFNESS-SPECTRUM AUDIT (ANALYSIS_PLAN.md:128) ---")
    mb_sum = s.get("method_b_stiffness_spectrum_summary")
    assert mb_sum is not None and mb_sum.get("all_method_b_passed") is True, f"Method B spectrum summary failed: {mb_sum}"
    print(
        f"  real_edge={mb_sum['n_method_b_real_passed']}/{mb_sum['n_method_b_real_pencils']} "
        f"(Gamma={mb_sum['n_method_b_real_gamma']}, non-Gamma={mb_sum['n_method_b_real_nongamma']}), "
        f"W2a_cplx={mb_sum['n_method_b_w2a_complex_passed']}/{mb_sum['n_method_b_w2a_complex_nongamma']}, "
        f"max|lam_rig|={mb_sum['max_gamma_rigid_abs_lambda']:.3e}"
    )
    # Direct per-checkpoint check across every Method B file in checkpoints/
    n_mb_chk = 0
    for p in sorted((T20_DIR / "checkpoints").rglob("*.json")):
        if "method_b_spectrum" in p.parts:
            continue
        d = json.load(open(p, encoding="utf-8"))
        if not isinstance(d, dict):
            continue
        m = d.get("method") or (d.get("solve") or {}).get("method")
        if m and "MethodB" in str(m):
            sa = d.get("stiffness_spectrum_audit") or (d.get("solve") or {}).get("stiffness_spectrum_audit")
            assert sa is not None and sa.get("passed") is True, f"Missing/failed stiffness_spectrum_audit in {p}"
            if sa["is_gamma"]:
                assert sa["negative_shift_inertia"]["n_neg_complex"] == 0
                assert sa["negative_shift_inertia"]["odd"] == 0 and sa["negative_shift_inertia"]["n_perturbed"] == 0
                assert sa["rigid_audit"]["n_rigid_found"] == 3
                assert sa["rigid_audit"]["max_rigid_abs_lambda"] <= 1e-11
                assert sa["above_rigid_shift_inertia"]["n_neg_complex"] == 3
                assert sa["above_rigid_shift_inertia"]["odd"] == 0 and sa["above_rigid_shift_inertia"]["n_perturbed"] == 0
            else:
                assert sa["zero_shift_inertia"]["n_neg_complex"] == 0
                assert sa["zero_shift_inertia"]["odd"] == 0 and sa["zero_shift_inertia"]["n_perturbed"] == 0
            n_mb_chk += 1
    print(f"  Direct checkpoint scan: {n_mb_chk}/27 Method B checkpoint files verified (24 unique + 3 reused W4 copies).")
    assert n_mb_chk == 27

    print("\n--- DENSITY SPREAD CHECK ON ALL CLAIM DECISIONS ---")
    max_ds = max(r["density_spread"] for r in l3["claim_decisions"] if r.get("density_spread") is not None)
    assert all(r.get("density_spread") is not None and r.get("density_spread_ok") is True for r in l3["claim_decisions"])
    print(f"  All {len(l3['claim_decisions'])} claim decisions have density_spread_ok=True (max density_spread={max_ds:.3e} <= 0.01).")


if __name__ == "__main__":
    main()
