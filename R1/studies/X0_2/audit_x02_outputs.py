"""Independent audit script for Task X0_2 outputs and workspace cleanliness."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

X02_DIR = Path(__file__).resolve().parent
WORK_DIR = X02_DIR.parent.parent
X01_DIR = WORK_DIR / "tasks" / "X0_1"
T08_DIR = WORK_DIR / "tasks" / "T08"


def main() -> None:
    s_x02 = json.loads((X02_DIR / "x02_summary.json").read_text(encoding="utf-8"))
    s_x01 = json.loads((X01_DIR / "x01_summary.json").read_text(encoding="utf-8"))
    s_t08 = json.loads((T08_DIR / "t08_summary.json").read_text(encoding="utf-8"))
    pc_rows = json.loads((X02_DIR / "threeway_per_claim_f01_f09.json").read_text(encoding="utf-8"))["rows"]
    cell_rows = json.loads((X02_DIR / "threeway_per_cell_f01_f09.json").read_text(encoding="utf-8"))["rows"]
    agg_rows = json.loads((X02_DIR / "threeway_aggregate_f01_f09.json").read_text(encoding="utf-8"))["rows"]
    hist = json.loads((X02_DIR / "historical_t08_p01_p12_reference.json").read_text(encoding="utf-8"))

    # 1. Check row counts
    assert len(pc_rows) == 54, f"Expected 54 per-claim rows (18x3), got {len(pc_rows)}"
    assert len(cell_rows) == 9, f"Expected 9 per-cell rows, got {len(cell_rows)}"
    assert len(agg_rows) == 3, f"Expected 3 aggregate rows, got {len(agg_rows)}"
    assert len(hist["t08_per_cell_rows"]) == 12, "Expected 12 historical T08 rows"

    # 2. Check all 18 live v020 checkpoints
    ck_dir = X02_DIR / "checkpoints" / "stage3_released_v020"
    v020_files = sorted(ck_dir.glob("released_v020_F*_*.json"))
    assert len(v020_files) == 18, f"Expected 18 v020 checkpoints, got {len(v020_files)}"
    for fp in v020_files:
        ck = json.loads(fp.read_text(encoding="utf-8"))
        assert ck["isolation_verified"] is True
        assert ck["checker_hash"] == "f99ce2b2f65d7630"
        assert ck["adversarial_ks_determinism_verified"] is True

    # 3. Check 3-way parity & cross-metric audit
    p = s_x02["three_way_raw_parity_f01_f09"]
    assert p["n_claims_verified"] == 18
    assert p["all_3way_raw_parity_ok"] is True
    assert p["all_3way_adversarial_ks_identical"] is True
    assert p["all_3way_resolutions_identical"] is True
    assert p["max_raw_edge_diff_3way_overall"] == 0.0
    assert p["n_novel_adversarial_ks_from_v020"] == 0

    cm = s_x02["released_v020_cross_metric_and_margin_audit"]
    assert cm["n_exposed_endpoints_audited"] == 18
    assert cm["all_metrics_agree_h_geom_vs_h_dof"] is True
    assert cm["all_q_margin_edge_ok"] is True
    assert cm["worst_edge_ratio_over_tau"] < 1e-4

    # 4. Check exact consistency between per_claim_rows and aggregates for all 3 rule sets
    for rname in ("released_v020", "revised_T22", "revised_X0_1"):
        sub = [r for r in pc_rows if r["rule_version"] == rname]
        assert len(sub) == 18
        agg = s_x02["f01_f09_three_way_aggregates"][rname]
        assert sum(1 for r in sub if r["false_acceptance"]) == agg["false_acceptances_total"]
        assert sum(
            (1 if r["lo_grade"] == "unsound" else 0) + (1 if r["hi_grade"] == "unsound" else 0)
            for r in sub
        ) == agg["continuum_unsound_endpoints_total"]
        assert sum(1 for r in sub if r["hi_m4_check"] == "unsound_for_certain") == agg["m4_unsound_for_certain_hi_total"]
        assert sum(
            (1 if r["safe_lo"] is not None else 0) + (1 if r["safe_hi"] is not None else 0)
            for r in sub
        ) == agg["exposed_endpoints_total"]

    # 5. Check exact match against X0_1 and T08 upstream summaries
    assert s_x02["f01_f09_acceptance_evaluation_revised_X0_1"] == s_x01["acceptance_evaluation"]
    assert s_x02["historical_t08_summary_unpooled"]["t08_outcome"] == s_t08["acceptance_evaluation"]["outcome"]
    assert s_x02["historical_t08_summary_unpooled"]["released_v020_feature_failed_exposed_endpoints"] == 10
    assert s_x02["historical_t08_summary_unpooled"]["revised_T22_m4_unsound_for_certain"] == 2

    # 6. Print key exact numbers for FOR_WRITER verification
    print("AUDIT_PASSED: all 6 assertion groups succeeded.")
    for row in cell_rows:
        print(
            f"{row['cell_id']} ({row['stratum']}, {row['w_times_40_vox']:.3f} vox): "
            f"v020={row['v020_P_verdict'][0].upper()}/{row['v020_F_verdict'][0].upper()} "
            f"[{row['v020_P_lo_grade']}/{row['v020_P_hi_grade']}, m4={row['v020_P_hi_m4_check']}] | "
            f"T22={row['T22_P_verdict'][0].upper()}/{row['T22_F_verdict'][0].upper()} "
            f"[{row['T22_P_lo_grade']}/{row['T22_P_hi_grade']}, m4={row['T22_P_hi_m4_check']}] | "
            f"X01={row['X01_P_verdict'][0].upper()}/{row['X01_F_verdict'][0].upper()} "
            f"[{row['X01_P_lo_grade']}/{row['X01_P_hi_grade']}, m4={row['X01_P_hi_m4_check']}]"
        )


if __name__ == "__main__":
    main()
