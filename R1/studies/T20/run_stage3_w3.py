"""Stage 3 of Task T20: Stratum W3 — Old Thin-Bar Points (Historical Exact-Box Q2 + AMM Checker).

Executes in frozen priority order (Section 6.1):
  1. ho_cb_c0.6191_w0.0657_nu0.3 (Primary): Q2 n=15, 20, 30 + AMM n=20, 30, 40 & phases 0, 0.25, 0.5
  2. ho_cb_c0.639_w0.0667_nu0.3:            Q2 n=15, 20, 30 + AMM n=20, 30, 40 & phases 0, 0.25, 0.5
  3. ho_cb_c0.4759_w0.0613_nu0.3:           Q2 n=15, 20, 30 + AMM n=20, 30 claim-count audit
  4. eng_316L_cb_c0.787_w0.06:              Q2 n=15, 20 + AMM n=30, 40, 60 & phases 0, 0.25, 0.5 + Q2 n=30 (RAM-gated)

Atomic per-pencil and per-level JSON checkpointing under tasks/T20/checkpoints/W3/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T20_DIR = Path(__file__).resolve().parent
if str(T20_DIR) not in sys.path:
    sys.path.insert(0, str(T20_DIR))

import t20_archive as arch  # noqa: E402
import t20_core as core  # noqa: E402
import t20_domain_engine as dom  # noqa: E402


# Frozen baseline M_eff denominators from Section 5 of ANALYSIS_PLAN.md
W3_MEFF = {
    "ho_cb_c0.6191_w0.0657_nu0.3": (4.14718e-4, 1.54478e-2),
    "ho_cb_c0.639_w0.0667_nu0.3": (4.799e-4, 1.7836e-2),
    "ho_cb_c0.4759_w0.0613_nu0.3": (4.083e-4, 7.500e-3),
    "eng_316L_cb_c0.787_w0.06": (8.705e-4, 6.673e-5),
}


def main():
    t0 = time.perf_counter()
    ckpt_dir = T20_DIR / "checkpoints" / "W3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print("=== Stage 3: Stratum W3 (Old Thin-Bar Points & 316L) ===", flush=True)

    summary: dict[str, Any] = {}
    for sub_id, case, _ in arch.W3_CASES:
        a = arch.load_case_archive(case)
        m_lo, m_hi = W3_MEFF[case]
        print(f"\n[{sub_id}] {case} (levels_ref={a['levels_ref']}, amm_ns={a['amm_ns']})", flush=True)

        q2_res: dict[str, Any] = {}
        if case == "eng_316L_cb_c0.787_w0.06":
            # Follow Section 6.1 priority: Q2 n=15, 20 -> AMM n=30, 40, 60 -> Q2 n=30 (N=355,422 real R under RAM gate)
            for n in (15, 20):
                q2_res[str(n)] = dom.resolve_q2_level(a, n, m_lo, m_hi, stratum="W3", ckpt_dir=ckpt_dir)
            amm_res = dom.resolve_amm_checker(a, m_lo, m_hi, stratum="W3", ckpt_dir=ckpt_dir)
            q2_res["30"] = dom.resolve_q2_level(a, 30, m_lo, m_hi, stratum="W3", ckpt_dir=ckpt_dir)
        else:
            for n in a["levels_ref"]:
                q2_res[str(n)] = dom.resolve_q2_level(a, n, m_lo, m_hi, stratum="W3", ckpt_dir=ckpt_dir)
            amm_res = dom.resolve_amm_checker(a, m_lo, m_hi, stratum="W3", ckpt_dir=ckpt_dir)

        summary[case] = {
            "sub_id": sub_id,
            "q2_sref_resolved": {n: q2_res[n]["S_ref"]["competing_k_resolved"] for n in q2_res},
            "q2_sall_resolved": {n: q2_res[n]["S_all"]["competing_k_resolved"] for n in q2_res},
            "amm_levels_resolved": {
                k: v.get("competing_k_resolved", v.get("claim_counts", {}).get("passed"))
                for k, v in amm_res["levels"].items()
            },
            "amm_phases_resolved": {k: v.get("competing_k_resolved") for k, v in amm_res["phases"].items()},
        }

    out = {
        "stage": "Stage3_W3",
        "cases": summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": core.memory_snapshot(),
    }
    core.save_checkpoint_atomic(ckpt_dir / "w3_summary.json", out)
    print(f"\n=== Stage 3 (W3) complete in {out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
