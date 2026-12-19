"""Task T21 Stage 1: Stratum P1a-d Matched-k Qualification (93 Carried Q2 Pencils).

Runs T15/T20 Method A (block_krylov_tight, tight piv_eps=13/14, exact two-sided Sylvester
inertia, block M^{-1}-norm inclusion radius with Cholesky backsolve bound, unconditional
canonical complex-2N formulation on all 93 pencils because the optional real-N fast path did
not clear the frozen Stage 0 |dlam| <= 1e-13 gate) on all 4 cells x 3 synchronized
(m_bar = 2, 3, 4) Q2 levels with atomic per-pencil JSON checkpointing.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T21_DIR = Path(__file__).resolve().parent
if str(T21_DIR) not in sys.path:
    sys.path.insert(0, str(T21_DIR))

import numpy as np  # noqa: E402
import t21_core as c21  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    c21.verify_plan_sha256()
    ck_dir = c21.T21_DIR / "checkpoints" / "stage1_p1_matched"
    ck_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    n_total = 0
    n_cached = 0
    n_solved_now = 0
    n_qualified = 0

    for case in c21.P1_CASES:
        spec = c21.load_p1_case_spec(case)
        sub_id = spec["sub_id"]
        c, w, nu, nb = spec["c"], spec["w"], spec["nu"], spec["below_band"]
        m_eff_lo = spec["m_eff_baseline"]["lo"]
        m_eff_hi = spec["m_eff_baseline"]["hi"]

        for m_bar in c21.P1_LADDER:
            t03_lvl = spec["raw_t03"]["levels"][str(m_bar)]
            t03_recs = t03_lvl["records"]
            ndof_t03 = int(t03_lvl["setup_info"]["n_dofs_reduced"])

            # Check which pencils still need solving
            need_idx = []
            for k_idx, rec03 in enumerate(t03_recs):
                k_rad = np.asarray(rec03["k"], dtype=np.float64)
                ck_p = ck_dir / f"{case}_m{m_bar}_k{k_idx:02d}_{c21.k_tag(k_rad)}.json"
                ex = c21.load_checkpoint(ck_p)
                if (
                    ex is not None
                    and ex.get("method") == "MethodA_complex_2N"
                    and (ex.get("qualified") or ex.get("status") == "unresolved_infeasible")
                ):
                    n_cached += 1
                else:
                    need_idx.append(k_idx)

            model = None
            if need_idx:
                print(
                    f"\n=== [{sub_id}] {case} m_bar={m_bar} (need {len(need_idx)}/{len(t03_recs)} carried pencils) ===",
                    flush=True,
                )
                model = c21.SyncBoxQ2Model(c, w, m_bar, nu)
                assert model.setup_info["n_dofs_reduced"] == ndof_t03, (
                    f"ndof mismatch {case} m={m_bar}: {model.setup_info['n_dofs_reduced']} vs {ndof_t03}"
                )
            else:
                print(
                    f"=== [{sub_id}] {case} m_bar={m_bar}: all {len(t03_recs)} carried pencils cached ===",
                    flush=True,
                )

            for k_idx, rec03 in enumerate(t03_recs):
                n_total += 1
                k_rad = np.asarray(rec03["k"], dtype=np.float64)
                k_lbl = str(rec03["label"])
                ck_p = ck_dir / f"{case}_m{m_bar}_k{k_idx:02d}_{c21.k_tag(k_rad)}.json"
                ex = c21.load_checkpoint(ck_p)
                if (
                    ex is None
                    or ex.get("method") != "MethodA_complex_2N"
                    or not (ex.get("qualified") or ex.get("status") == "unresolved_infeasible")
                ):
                    if time.perf_counter() - t0 > c21.OVERALL_COMPUTE_CAP_S:
                        raise RuntimeError("Stage 1 hit overall compute wall-time cap!")
                    assert model is not None
                    ex = c21.solve_and_package_pencil(
                        stratum=sub_id,
                        case=case,
                        model_name="sync_Q2_hex27",
                        level=m_bar,
                        phase=0.0,
                        sampling_mode=None,
                        s_val=None,
                        element="hex27",
                        k_rad=k_rad,
                        k_index=k_idx,
                        k_label_str=k_lbl,
                        nu=nu,
                        below_band=nb,
                        model=model,
                        t03_rec=rec03,
                        m_eff_lo=m_eff_lo,
                        m_eff_hi=m_eff_hi,
                        prior_t20_overlap=False,
                        use_real_fastpath=False,
                    )
                    c21.save_checkpoint_atomic(ck_p, ex)
                    n_solved_now += 1
                    print(
                        f"  [{sub_id} m={m_bar} k{k_idx:02d} {k_lbl:22s}] method={ex.get('method')} "
                        f"qual={ex.get('qualified')} df_lo={ex['lo']['df_signed']:+.2e} "
                        f"df_hi={ex['hi']['df_signed']:+.2e} u_hi={ex['hi']['u_idx']:.2e} "
                        f"rr_hi={ex['hi']['rel_res_K']:.2e} t={ex.get('time_s'):.1f}s",
                        flush=True,
                    )
                if ex.get("qualified"):
                    n_qualified += 1
                summary_rows.append(
                    {
                        "sub_id": sub_id,
                        "case": case,
                        "m_bar": m_bar,
                        "k_index": k_idx,
                        "k_label": k_lbl,
                        "method": ex.get("method"),
                        "qualified": bool(ex.get("qualified")),
                        "df_lo": ex.get("lo", {}).get("df_signed"),
                        "df_hi": ex.get("hi", {}).get("df_signed"),
                        "u_lo": ex.get("lo", {}).get("u_idx"),
                        "u_hi": ex.get("hi", {}).get("u_idx"),
                        "rel_res_K_lo": ex.get("lo", {}).get("rel_res_K"),
                        "rel_res_K_hi": ex.get("hi", {}).get("rel_res_K"),
                        "time_s": ex.get("time_s"),
                    }
                )

            if model is not None:
                del model
                c21.free_gc()

    summary = {
        "stage": "stage1_p1_matched",
        "n_total": n_total,
        "n_qualified": n_qualified,
        "n_cached": n_cached,
        "n_solved_now": n_solved_now,
        "max_abs_df_lo": float(max(abs(r["df_lo"]) for r in summary_rows if r["df_lo"] is not None)),
        "max_abs_df_hi": float(max(abs(r["df_hi"]) for r in summary_rows if r["df_hi"] is not None)),
        "max_u_lo": float(max(r["u_lo"] for r in summary_rows if r["u_lo"] is not None)),
        "max_u_hi": float(max(r["u_hi"] for r in summary_rows if r["u_hi"] is not None)),
        "max_rel_res_K": float(
            max(max(r["rel_res_K_lo"], r["rel_res_K_hi"]) for r in summary_rows if r["rel_res_K_lo"] is not None)
        ),
        "rows": summary_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": c21.memory_snapshot(),
    }
    c21.save_checkpoint_atomic(ck_dir / "stage1_summary.json", summary)
    print(
        f"\n=== Stage 1 COMPLETE: {n_qualified}/{n_total} qualified, "
        f"max|df_lo|={summary['max_abs_df_lo']:.3e}, max|df_hi|={summary['max_abs_df_hi']:.3e}, "
        f"max_u_hi={summary['max_u_hi']:.3e}, elapsed={summary['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
