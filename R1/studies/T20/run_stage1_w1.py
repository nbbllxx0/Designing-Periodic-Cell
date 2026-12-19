"""Stage 1 of Task T20: Stratum W1 — Two worst Q1 identity rows + secondary completeness check.

Solves every unique archived k-point of q1id_n20.json on identical Q1 fcm_id pencils
(cb_c0.8_w0.3_nu0.3, strut_bcc_R0.27_r0.06_nu0.342, cb_c0.6_w0.3_nu0.3) via full Method A,
comparing against both archived DOLFINx (q1id_n20.json) and archived AMM (<case>_id_n20_ks_id.json).
Atomic per-pencil JSON checkpointing under tasks/T20/checkpoints/W1/.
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
import t15_solvers as t15  # noqa: E402


def is_t15_overlap_w1(case: str, k_rad: np.ndarray) -> bool:
    if case != "strut_bcc_R0.27_r0.06_nu0.342":
        return False
    k_t15 = np.array([0.031101767270538955, 0.020734511513692634, 0.010367255756846317], dtype=np.float64)
    return bool(np.allclose(k_rad, k_t15, atol=1e-9))


def main():
    t0 = time.perf_counter()
    ckpt_dir = T20_DIR / "checkpoints" / "W1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print("=== Stage 1: Stratum W1 (Q1 Identity Rows) ===", flush=True)

    summary_rows: list[dict[str, Any]] = []
    for sub_id, case, role in arch.W1_CASES:
        a = arch.load_case_archive(case)
        nb = int(a["below_band"])
        nu = float(a["nu"])
        nev = nb + 4
        q1_dfx = a["q1_dfx"]
        q1_amm = a["q1_amm"]
        assert q1_dfx is not None and q1_amm is not None

        cov, sub, fcm_meta = core.export_or_load_fcm_arrays(case, a["spec"], 20, a["fcm_info"]["20"])
        uniq_recs = arch.dedup_records(q1_dfx["records"])
        print(f"\n[{sub_id}] {case} ({role}): {len(uniq_recs)} unique k, nev={nev}", flush=True)

        for k_idx, rec_d in enumerate(uniq_recs):
            k_rad = np.asarray(rec_d["k"], dtype=np.float64)
            k_over_pi = (k_rad / np.pi).tolist()
            rec_a = next((q for q in q1_amm["records"] if np.allclose(q["k"], k_rad, atol=1e-9)), None)
            assert rec_a is not None, f"Missing AMM Q1 record for {case} k={k_over_pi}"

            ck_path = ckpt_dir / f"{sub_id}_{case}_k{k_idx:02d}.json"
            existing = core.load_checkpoint(ck_path)
            if existing is not None and existing.get("qualified"):
                print(f"  [RESUME] {ck_path.name} already qualified.", flush=True)
                summary_rows.append(existing["brief"])
                continue

            K, M, mat_info, E_rig = t15.build_bcc_q1_fcm_id_pencil(cov, sub, nu, k_rad)
            assert int(K.shape[0]) == int(rec_d["ndof"]) == int(q1_amm["ndof"]), (
                K.shape[0], rec_d["ndof"], q1_amm["ndof"]
            )
            res = core.solve_and_certify_method_a(
                K,
                M,
                nev=nev,
                nu=nu,
                k_rad=k_rad,
                E_rig=E_rig,
                expected_rigid_mass_vol=float(mat_info["density"]),
                use_real_fastpath=True,
            )

            # Build per-band comparison against both archived DOLFINx and AMM
            mbs = res["certification"]["mode_brackets"]
            band_diffs: list[dict[str, Any]] = []
            for b in range(1, nev + 1):
                mb = mbs[b - 1]
                f_d = float(rec_d["f"][b - 1])
                f_a = float(rec_a["f"][b - 1])
                lam_d = float(rec_d["lam"][b - 1])
                lam_a = float(rec_a["lam"][b - 1])
                rr_d = float(rec_d["rel_res"][b - 1])
                rr_a = float(rec_a["rel_res"][b - 1])
                f_c = float(mb["f_star"])
                f_lo = mb["certified_f_star_lo"]
                f_hi = float(mb["certified_f_star_hi"])
                band_diffs.append(
                    {
                        "band_1based": b,
                        "is_rigid": bool(mb["is_rigid"]),
                        "cluster_multiplicity": int(mb["cluster_multiplicity"]),
                        "f_cert": f_c,
                        "f_lo_cert": f_lo,
                        "f_hi_cert": f_hi,
                        "u_idx": mb["certified_f_star_halfwidth"],
                        "lam_cert": float(mb["lam"]),
                        "lam_lo_cert": float(mb["certified_lam_lo"]),
                        "lam_hi_cert": float(mb["certified_lam_hi"]),
                        "positive_lower_bound_validated": bool(mb["positive_lower_bound_validated"]),
                        "rel_res_K": float(mb["rel_res_K"]),
                        "backward_err": float(mb["backward_err"]),
                        "comp_backward_err": float(mb["comp_backward_err"]),
                        "float64_cancel_scale": float(mb["float64_cancel_scale"]),
                        "dfx": {
                            "f_hist": f_d,
                            "lam_hist": lam_d,
                            "rel_res_hist": rr_d,
                            "iters_hist": int(rec_d["iters_or_nconv"]),
                            "df_signed": f_c - f_d,
                            "df_abs_max": max(abs(f_hi - f_d), abs(f_lo - f_d)) if f_lo is not None else abs(f_hi - f_d),
                            "df_rel_hist_norm": (f_c - f_d) / max(f_d, 0.01),
                        },
                        "amm": {
                            "f_hist": f_a,
                            "lam_hist": lam_a,
                            "rel_res_hist": rr_a,
                            "iters_hist": int(rec_a["iters"]),
                            "df_signed": f_c - f_a,
                            "df_abs_max": max(abs(f_hi - f_a), abs(f_lo - f_a)) if f_lo is not None else abs(f_hi - f_a),
                            "df_rel_hist_norm": (f_c - f_a) / max(f_a, 0.01),
                        },
                    }
                )

            nr_bd = [x for x in band_diffs if not x["is_rigid"]]
            max_df_dfx = max(abs(x["dfx"]["df_signed"]) for x in nr_bd)
            max_df_amm = max(abs(x["amm"]["df_signed"]) for x in nr_bd)
            max_u_idx = max((x["u_idx"] or 0.0) for x in nr_bd)
            overlap = is_t15_overlap_w1(case, k_rad)

            brief = {
                "sub_id": sub_id,
                "case": case,
                "role": role,
                "k_idx": k_idx,
                "k_over_pi": [round(x, 6) for x in k_over_pi],
                "ndof": int(K.shape[0]),
                "method": res["method"],
                "qualified": bool(res["qualified"]),
                "prior_T15_qualification_overlap": overlap,
                "max_nr_df_vs_dfx": max_df_dfx,
                "max_nr_df_vs_amm": max_df_amm,
                "max_nr_u_idx": max_u_idx,
                "max_rel_res_K_nr": res["max_rel_res_K_nonrigid"],
                "time_s": res["timing_s"]["total"],
            }
            payload = {
                "stratum": "W1",
                "sub_id": sub_id,
                "case": case,
                "role": role,
                "model": "q1_fcm_id",
                "level": 20,
                "phase": 0.0,
                "nu": nu,
                "below_band": nb,
                "k_idx": k_idx,
                "k_rad": k_rad.tolist(),
                "k_over_pi": k_over_pi,
                "prior_T15_qualification_overlap": overlap,
                "mat_info": mat_info,
                "fcm_meta": fcm_meta,
                "qualified": bool(res["qualified"]),
                "solve": res,
                "band_diffs": band_diffs,
                "brief": brief,
            }
            core.save_checkpoint_atomic(ck_path, payload)
            summary_rows.append(brief)
            print(
                f"  k[{k_idx:02d}] {np.round(k_over_pi, 4).tolist()} ({res['method']}): "
                f"qual={res['qualified']}, max|df_dfx|={max_df_dfx:.3e}, max|df_amm|={max_df_amm:.3e}, "
                f"max_u={max_u_idx:.3e}, t={res['timing_s']['total']:.2f}s"
                + (" [T15_OVERLAP]" if overlap else ""),
                flush=True,
            )

    all_ok = all(r["qualified"] for r in summary_rows)
    out = {
        "stage": "Stage1_W1",
        "all_qualified": all_ok,
        "n_pencils": len(summary_rows),
        "n_novel_sealed": sum(1 for r in summary_rows if not r["prior_T15_qualification_overlap"]),
        "n_t15_overlap": sum(1 for r in summary_rows if r["prior_T15_qualification_overlap"]),
        "rows": summary_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    core.save_checkpoint_atomic(ckpt_dir / "w1_summary.json", out)
    print(f"\n=== Stage 1 (W1) complete in {out['elapsed_s']:.1f}s | all_qualified={all_ok} ===", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
