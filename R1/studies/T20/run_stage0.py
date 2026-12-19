"""Stage 0 of Task T20: Same-pencil assembler identity audit, FCM occupancy export audit,
Real-Symmetric N x N vs Complex 2N equivalence verification across all three families,
and Method B vs Method A cross-check.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

T20_DIR = Path(__file__).resolve().parent
if str(T20_DIR) not in sys.path:
    sys.path.insert(0, str(T20_DIR))

import t20_archive as arch  # noqa: E402
import t20_core as core  # noqa: E402
import skfem_bloch as sb  # noqa: E402
import t15_solvers as t15  # noqa: E402


def verify_real_vs_2n(name: str, K, M, nev: int, nu: float, k_rad: np.ndarray, E_rig, vol: float) -> dict[str, Any]:
    res_real = core.solve_and_certify_method_a(
        K, M, nev=nev, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=vol, use_real_fastpath=True
    )
    res_cplx = core.solve_and_certify_method_a(
        K, M, nev=nev, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=vol, use_real_fastpath=False
    )
    mb_r = res_real["certification"]["mode_brackets"]
    mb_c = res_cplx["certification"]["mode_brackets"]
    assert len(mb_r) == len(mb_c), (len(mb_r), len(mb_c))
    lam_r = np.array([m["lam"] for m in mb_r], dtype=np.float64)
    lam_c = np.array([m["lam"] for m in mb_c], dtype=np.float64)
    max_dlam = float(np.max(np.abs(lam_r - lam_c)))
    in_r = [(x["expected_count"], x["n_neg_complex"], x["odd"], x["n_perturbed"]) for x in res_real["certification"]["inertia_audits"]]
    in_c = [(x["expected_count"], x["n_neg_complex"], x["odd"], x["n_perturbed"]) for x in res_cplx["certification"]["inertia_audits"]]
    inertia_identical = bool(in_r == in_c)
    passed = bool(
        res_real["qualified"]
        and res_cplx["qualified"]
        and max_dlam <= 1e-13
        and inertia_identical
    )
    print(
        f"  [Real vs 2N] {name:28s}: N={K.shape[0]:6d}, max|dlam|={max_dlam:.3e}, "
        f"inertia_same={inertia_identical}, real_t={res_real['timing_s']['total']:.2f}s "
        f"(mem {res_real['max_pardiso_peak_mib']:.1f} MiB) vs 2N_t={res_cplx['timing_s']['total']:.2f}s "
        f"(mem {res_cplx['max_pardiso_peak_mib']:.1f} MiB) -> pass={passed}",
        flush=True,
    )
    return {
        "name": name,
        "ndof": int(K.shape[0]),
        "nev_closed": len(mb_r),
        "max_abs_dlam": max_dlam,
        "inertia_identical": inertia_identical,
        "real_qualified": res_real["qualified"],
        "cplx_qualified": res_cplx["qualified"],
        "real_time_s": res_real["timing_s"]["total"],
        "cplx_time_s": res_cplx["timing_s"]["total"],
        "real_pardiso_mib": res_real["max_pardiso_peak_mib"],
        "cplx_pardiso_mib": res_cplx["max_pardiso_peak_mib"],
        "passed": passed,
    }


def main():
    t0 = time.perf_counter()
    print("=== Stage 0: Same-Pencil Assembler & Real-vs-2N Verification ===", flush=True)

    # 1. Baseline archive bit-for-bit reproduction
    base = arch.verify_baseline_reproduction()
    assert base["exact_bit_reproduction"], f"Baseline reproduction failed: {base}"
    print(f"[1] Baseline reproduction OK: max_err_ref={base['max_err_ref']:.3e}, max_err_safe={base['max_err_safe']:.3e}", flush=True)

    # 2. Export & verify FCM (cov, sub) for all FCM Q2 and W1 Q1 cases
    fcm_audits: list[dict[str, Any]] = []
    fcm_targets = [
        ("cb_c0.8_w0.3_nu0.3", [20]),
        ("cb_c0.6_w0.3_nu0.3", [20]),
        ("strut_bcc_R0.27_r0.06_nu0.342", [16, 20, 30]),
        ("tpms_schwarzp_d0.25_nu0.3", [16, 20, 30]),
        ("thin_sl_c0.402_w0.061_nu0.3", [16, 20, 30]),
    ]
    for case, ns in fcm_targets:
        a = arch.load_case_archive(case)
        for n in ns:
            _, _, meta = core.export_or_load_fcm_arrays(case, a["spec"], n, a["fcm_info"].get(str(n)))
            fcm_audits.append(meta)
            assert meta.get("exact_match_historical_fcm_info", False), f"FCM mismatch: {meta}"
    print(f"[2] FCM occupancy exports verified bit-for-bit: {len(fcm_audits)} arrays.", flush=True)

    # 3. Verify exact-box cube_bars_axes metadata (cells_per_axis, n_cells, h_max, h_min, ndof at n=15) across all exact-box cases
    exact_cases = [c for c in arch.V1C_CASES if c.startswith("cb_")] + [c for _, c, _ in arch.W3_CASES]
    exact_audits: list[dict[str, Any]] = []
    for case in exact_cases:
        a = arch.load_case_archive(case)
        g = a["geometry"]
        for n, raw in sorted(a["q2_levels"].items()):
            ax = core.cube_bars_axes_historical(g["c"], g["w"], n)
            ctr = 0.5 * (ax[:-1] + ax[1:]) - 0.5
            X, Y, Z = np.meshgrid(ctr, ctr, ctr, indexing="ij")
            A = [np.abs(X), np.abs(Y), np.abs(Z)]
            core_m = (A[0] <= g["c"] / 2.0) & (A[1] <= g["c"] / 2.0) & (A[2] <= g["c"] / 2.0)
            bars_m = (
                ((A[1] <= g["w"] / 2.0) & (A[2] <= g["w"] / 2.0))
                | ((A[0] <= g["w"] / 2.0) & (A[2] <= g["w"] / 2.0))
                | ((A[0] <= g["w"] / 2.0) & (A[1] <= g["w"] / 2.0))
            )
            n_cells = int((core_m | bars_m).sum())
            dh = np.diff(ax)
            m_hist = raw["mesh"]
            ok = (
                (len(ax) - 1) == int(m_hist["cells_per_axis"])
                and n_cells == int(m_hist["n_cells"])
                and abs(float(dh.max()) - float(m_hist["h_max"])) <= 1e-14
                and abs(float(dh.min()) - float(m_hist["h_min"])) <= 1e-14
            )
            assert ok, f"Exact-box geometry mismatch for {case} n={n}: got {(len(ax)-1, n_cells, dh.max(), dh.min())} vs {m_hist}"
            exact_audits.append(
                {
                    "case": case,
                    "n": n,
                    "cells_per_axis": len(ax) - 1,
                    "n_cells": n_cells,
                    "ndof_archived": int(raw["records"][0]["ndof"]),
                    "exact_geometry_match": True,
                }
            )
    print(f"[3] Exact-box Q2 geometry & mesh params matched identically across all {len(exact_audits)} archived levels.", flush=True)

    # 4. Real-Symmetric N x N vs Complex 2N equivalence on one medium-N pencil per family
    real_vs_2n_results: list[dict[str, Any]] = []

    # Family 1: Q2 exact box (cb_c0.6_w0.2_nu0.342 n=10 at R)
    a_cb = arch.load_case_archive("cb_c0.6_w0.2_nu0.342")
    m_cb = core.ExactBoxQ2Model(0.6, 0.2, 10, 0.342)
    assert m_cb.setup_info["n_dofs_reduced"] == int(a_cb["q2_levels"][10]["records"][0]["ndof"])
    k_R = np.array([np.pi, np.pi, np.pi], dtype=np.float64)
    K_cb, M_cb, _ = m_cb.reduced_matrices(k_R)
    real_vs_2n_results.append(
        verify_real_vs_2n("Q2_exact_cb06_02_n10_R", K_cb, M_cb, nev=10, nu=0.342, k_rad=k_R, E_rig=m_cb.rigid_translation_basis(), vol=m_cb.density)
    )

    # Also cross-check Method B vs Method A on the same pencil!
    rec_hist_R = next(r for r in a_cb["q2_levels"][10]["records"] if np.allclose(r["k"], k_R, atol=1e-9))
    res_a_cb = core.solve_and_certify_method_a(K_cb, M_cb, nev=10, nu=0.342, k_rad=k_R, E_rig=m_cb.rigid_translation_basis(), expected_rigid_mass_vol=m_cb.density, use_real_fastpath=True)
    f_lo_h, f_hi_h = float(rec_hist_R["f"][5]), float(rec_hist_R["f"][6])
    sig_mid = sb.f_star_to_sigma(0.5 * (f_lo_h + f_hi_h), 0.342)
    res_b_cb = core.solve_and_certify_method_b(
        K_cb,
        M_cb,
        nu=0.342,
        k_rad=k_R,
        targets=[
            {"band_1based": 6, "side": "below", "lam_hint": float(rec_hist_R["lam"][5]), "sigma_hint": sig_mid, "m_eff": 1.699e-3},
            {"band_1based": 7, "side": "above", "lam_hint": float(rec_hist_R["lam"][6]), "sigma_hint": sig_mid, "m_eff": 3.384e-3},
        ],
        use_real_fastpath=True,
        E_rig=m_cb.rigid_translation_basis(),
        expected_rigid_mass_vol=m_cb.density,
    )
    mb6_a = core.extract_mode_record(res_a_cb, 6)
    mb7_a = core.extract_mode_record(res_a_cb, 7)
    mb6_b = core.extract_mode_record(res_b_cb, 6)
    mb7_b = core.extract_mode_record(res_b_cb, 7)
    method_b_check = {
        "qualified": bool(res_b_cb["qualified"]),
        "dlam_b6": abs(mb6_a["lam"] - mb6_b["lam"]),
        "dlam_b7": abs(mb7_a["lam"] - mb7_b["lam"]),
        "b6_bracket_method": mb6_b.get("bracket_method"),
        "b7_bracket_method": mb7_b.get("bracket_method"),
        "passed": bool(res_b_cb["qualified"] and abs(mb6_a["lam"] - mb6_b["lam"]) <= 1e-13 and abs(mb7_a["lam"] - mb7_b["lam"]) <= 1e-13),
    }
    print(f"  [Method B vs A] Q2_exact_cb06_02_n10_R: dlam_b6={method_b_check['dlam_b6']:.3e}, dlam_b7={method_b_check['dlam_b7']:.3e}, pass={method_b_check['passed']}", flush=True)
    del m_cb, K_cb, M_cb
    core.free_gc()

    # Family 2: Q2 FCM (tpms_schwarzp_d0.25_nu0.3 n=16 at X)
    a_tp = arch.load_case_archive("tpms_schwarzp_d0.25_nu0.3")
    cov_tp, sub_tp, _ = core.export_or_load_fcm_arrays("tpms_schwarzp_d0.25_nu0.3", a_tp["spec"], 16, a_tp["fcm_info"]["16"])
    m_tp = t15.BccQ2FcmModel(cov_tp, sub_tp, nu=0.3, qsub=2)
    assert m_tp.setup_info["n_dofs_reduced"] == int(a_tp["q2_levels"][16]["records"][0]["ndof"])
    k_X = np.array([np.pi, 0.0, 0.0], dtype=np.float64)
    K_tp, M_tp, _ = m_tp.reduced_matrices(k_X)
    real_vs_2n_results.append(
        verify_real_vs_2n("Q2_fcm_schwarzp_n16_X", K_tp, M_tp, nev=10, nu=0.3, k_rad=k_X, E_rig=m_tp.rigid_translation_basis(), vol=m_tp.density)
    )
    del m_tp, K_tp, M_tp
    core.free_gc()

    # Family 3: AMM hex8i (cb_c0.6_w0.2_nu0.342 n=20 phase=0 at R)
    m_amm = core.AmmHex8iModel(a_cb["spec"], n=20, nu=0.342, phase=0.0)
    K_am, M_am, _ = m_amm.reduced_matrices(k_R)
    real_vs_2n_results.append(
        verify_real_vs_2n("AMM_hex8i_cb06_02_n20_R", K_am, M_am, nev=10, nu=0.342, k_rad=k_R, E_rig=m_amm.rigid_translation_basis(), vol=m_amm.density)
    )
    del m_amm, K_am, M_am
    core.free_gc()

    all_passed = bool(
        base["exact_bit_reproduction"]
        and all(r["passed"] for r in real_vs_2n_results)
        and method_b_check["passed"]
    )
    out = {
        "stage": "Stage0",
        "all_passed": all_passed,
        "baseline_reproduction": base,
        "fcm_occupancy_audits": fcm_audits,
        "exact_box_geometry_audits": exact_audits,
        "real_vs_2n_equivalence": real_vs_2n_results,
        "method_b_vs_a_crosscheck": method_b_check,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": core.memory_snapshot(),
    }
    out_path = T20_DIR / "checkpoints" / "stage0_verification.json"
    core.save_checkpoint_atomic(out_path, out)
    print(f"=== Stage 0 complete in {out['elapsed_s']:.1f}s | all_passed={all_passed} | saved {out_path} ===", flush=True)
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
