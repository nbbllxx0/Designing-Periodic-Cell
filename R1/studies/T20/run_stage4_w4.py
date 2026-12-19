"""Stage 4 of Task T20: Stratum W4 — All 8 Historical V1c Comparison Cells
(All AMM checker levels & phases + all driving Q2 reference levels + coarse n=10 levels).

Reuses already-qualified W2 checkpoints cleanly (zero duplicate solves on BCC/SchwarzP).
Atomic per-pencil and per-level JSON checkpointing under tasks/T20/checkpoints/W4/.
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
W4_MEFF = {
    "cb_c0.6_w0.2_nu0.342": (1.699e-3, 3.384e-3),
    "cb_c0.8_w0.3_nu0.3": (1.784e-3, 6.446e-4),
    "cb_c0.5_w0.2_nu0.3": (3.461e-4, 3.188e-3),
    "cb_c0.6_w0.3_nu0.3": (2.262e-3, 1.450e-3),
    "cb_c0.7_w0.3_nu0.3": (3.119e-3, 1.273e-3),
    "tpms_schwarzp_d0.25_nu0.3": (9.413e-4, 8.573e-4),
    "strut_bcc_R0.27_r0.06_nu0.342": (2.125e-3, 1.0312e-2),
    "thin_sl_c0.402_w0.061_nu0.3": (3.722e-3, 1.590e-4),
}


def main():
    t0 = time.perf_counter()
    ckpt_dir = T20_DIR / "checkpoints" / "W4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    w2_dir = T20_DIR / "checkpoints" / "W2"
    print("=== Stage 4: Stratum W4 (All 8 Historical V1c Comparison Cells) ===", flush=True)

    summary: dict[str, Any] = {}

    # Part A: All 8 cells' AMM checker pencils (n=20, 30, 40 and phases 0, 0.25, 0.5 + K37 claim counts & screening)
    print("\n--- Part A: AMM hex8i Checker Levels & Phases (All 8 V1c Cells) ---", flush=True)
    amm_all: dict[str, Any] = {}
    for case in arch.V1C_CASES:
        a = arch.load_case_archive(case)
        m_lo, m_hi = W4_MEFF[case]
        print(f"\n[W4 AMM] {case}", flush=True)
        amm_all[case] = dom.resolve_amm_checker(a, m_lo, m_hi, stratum="W4", ckpt_dir=ckpt_dir)

    # Part B: All 8 cells' Q2 reference levels (sorted ascending in n, including n=10 coarse_reference on boxes)
    print("\n--- Part B: Q2 Reference Levels & Competing-k Exclusions (All 8 V1c Cells) ---", flush=True)
    for case in arch.V1C_CASES:
        a = arch.load_case_archive(case)
        m_lo, m_hi = W4_MEFF[case]
        all_levels = sorted(set(a["levels_ref"]) | set(a["levels_coarse"]))
        print(f"\n[W4 Q2] {case} (levels={all_levels}, ref={a['levels_ref']})", flush=True)
        q2_res: dict[str, Any] = {}
        for n in all_levels:
            q2_res[str(n)] = dom.resolve_q2_level(
                a, n, m_lo, m_hi, stratum="W4", ckpt_dir=ckpt_dir, prior_reuse_dirs=[w2_dir]
            )
        amm_res = amm_all[case]
        summary[case] = {
            "levels": all_levels,
            "levels_ref": a["levels_ref"],
            "q2_sref_resolved": {n: q2_res[n]["S_ref"]["competing_k_resolved"] for n in q2_res},
            "q2_sall_resolved": {n: q2_res[n]["S_all"]["competing_k_resolved"] for n in q2_res},
            "amm_levels_resolved": {k: v.get("competing_k_resolved") for k, v in amm_res["levels"].items()},
            "amm_phases_resolved": {k: v.get("competing_k_resolved") for k, v in amm_res["phases"].items()},
        }

    out = {
        "stage": "Stage4_W4",
        "cases": summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": core.memory_snapshot(),
    }
    core.save_checkpoint_atomic(ckpt_dir / "w4_summary.json", out)
    print(f"\n=== Stage 4 (W4) complete in {out['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
