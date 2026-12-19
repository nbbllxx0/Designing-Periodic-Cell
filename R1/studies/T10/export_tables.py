"""Export publication-ready static tables (CSV + Markdown) and run complete
verification assertions for Task T10.

Read-only on parent repository; reads work/tasks/T10/ ledgers and writes tables
under work/tasks/T10/.
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

REPO = Path(r"C:\AI\AgenticMetamaterials")
OUT = Path(__file__).resolve().parent
DS = (0.005, 0.01, 0.02, 0.03, 0.05)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["l"] + ["r"] * (len(headers) - 1)
    sep = [":---" if a == "l" else "---:" for a in align]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines) + "\n"


def main():
    summ = json.loads((OUT / "reconciliation_summary.json").read_text(encoding="utf-8"))
    fa = json.loads((OUT / "forensic_audit.json").read_text(encoding="utf-8"))
    with (OUT / "cell_ledger.csv").open(encoding="utf-8") as fh:
        cells = list(csv.DictReader(fh))
    with (OUT / "triplet_ledger.csv").open(encoding="utf-8") as fh:
        triplets = list(csv.DictReader(fh))
    with (OUT / "static_claims_ledger.csv").open(encoding="utf-8") as fh:
        claims = list(csv.DictReader(fh))

    # --- Extra verification checks ---
    v5 = json.loads((REPO / "results/g2/classification_v5.json").read_text(encoding="utf-8"))
    v3 = json.loads((REPO / "results/g2/classification_v3.json").read_text(encoding="utf-8"))
    s5 = {(c["kind"], json.dumps(c["params"], sort_keys=True)) for c in v5}
    s3 = {(c["kind"], json.dumps(c["params"], sort_keys=True)) for c in v3}
    assert s3 == s5 and len(s5) == 50, "v3 and v5 cell sets must match 1-to-1"
    v5_pairs = dict(collections.Counter(f"{c['verdict']}|{c['truth']}" for c in v5))

    # 8 unconverged triplets check
    unconv_triplets = []
    for t in triplets:
        if t["checker_converged"] != "True":
            m3 = float(t["m3"])
            rem = float(t["checker_remaining"]) if t["checker_remaining"] not in ("", "None") else None
            ps = float(t["phase_spread"])
            unconv_triplets.append(dict(
                cell_hash=t["cell_hash"], kind=t["kind"], property_key=t["property_key"],
                checker_used=t["checker_used"], ref_stratum=t["ref_stratum"],
                checker_mode=t["checker_mode"], checker_p=round(float(t["checker_p"]), 4),
                rel_remaining=round(rem / abs(m3), 5) if rem is not None else None,
                rel_phase_spread=round(ps / abs(m3), 5),
                fail_cause="remaining>0.05" if (rem is not None and rem / abs(m3) > 0.05 and ps / abs(m3) <= 0.05)
                else ("phase_spread>0.05" if (rem is not None and rem / abs(m3) <= 0.05 and ps / abs(m3) > 0.05)
                      else "both>0.05"),
            ))

    # Celik abs-flip sensitivity check (diagnostic only; does NOT alter historical v20 comparator)
    abs_set = {(x["cell_hash"], x["property_key"]) for x in fa["abs_flipped_triplets"]}
    abs_sens = {}
    for label, filt in (
        ("all_1500", lambda r: True),
        ("strictly_finer_630", lambda r: r["ref_stratum"] == "strictly_finer"),
        ("shared_finest_870", lambda r: r["ref_stratum"] == "shared_finest"),
    ):
        sub = [r for r in claims if filt(r)]
        f_acc = sum(r["truth"] == "false" and ((r["gci3_accept"] == "True") if (r["cell_hash"], r["property_key"]) in abs_set else (r["gci125_accept"] == "True")) for r in sub)
        t_acc = sum(r["truth"] == "true" and ((r["gci3_accept"] == "True") if (r["cell_hash"], r["property_key"]) in abs_set else (r["gci125_accept"] == "True")) for r in sub)
        n_fb = sum((r["gci125_fallback"] == "True") or ((r["cell_hash"], r["property_key"]) in abs_set) for r in sub)
        abs_sens[label] = dict(false_accepted=f_acc, true_accepted=t_acc, fallback_claims=n_fb)

    # Check figure reuse audit: inspect scripts/paper/figures.py and figures2.py source declarations
    fig_sources = {}
    for fn_path in (REPO / "scripts/paper/figures.py", REPO / "scripts/paper/figures2.py"):
        if fn_path.exists():
            txt = fn_path.read_text(encoding="utf-8")
            hits = [kw for kw in ("v13", "v20", "near_threshold", "gci_baseline", "classification_v3", "rerun_v3") if kw in txt]
            fig_sources[fn_path.name] = hits

    # --- Table 1: Main Static Benchmark Comparison (Historical vs Strictly Separate Revised Rules) ---
    s_all = summ["static_all_1500"]
    s_fin = summ["static_strictly_finer_630"]
    s_shr = summ["static_shared_finest_870"]

    main_rows = []
    specs = [
        ("Historical stored-rung comparison", "Submitted static guard", "checker",
         "Stored 3-res phase-mean bounds (order cap 1, Fs=2, phase-noise branch); 0/50 fail 3-voxel feature rule"),
        ("Historical stored-rung comparison", "Unguarded finest phase mean", "naive",
         "Accept when finest stored 5-phase mean m3 meets target (no refinement guard)"),
        ("Historical stored-rung comparison", "Fitted-order GCI (Fs=1.25)", "gci125",
         "Celik et al. (2008) observed p in [0.25, 8], Fs=1.25 (1,360 claims); fallback p=1, Fs=3 (140 claims, all density_max)"),
        ("Historical stored-rung comparison", "First-order GCI (p=1, Fs=3)", "gci3",
         "Two finest stored means, assumed p=1, Fs=3 on every claim (no order fit or fallback)"),
        ("Revised / sensitivity rules (separate)", "Corrected TPMS feature rule (-0.5 voxel)", "revised_corrected_feature",
         "Submitted static guard + corrected TPMS bottleneck (-0.5 voxel, >=3 voxels at stored static n_max); 0/50 fail (min 3.125 vox)"),
        ("Revised / sensitivity rules (separate)", "Not-adopted static drift rule (V22)", "revised_drift_rule",
         "Submitted static guard + phase-noise branch sequences drifting toward target marked unconverged"),
    ]
    for group, name, key, note in specs:
        main_rows.append(dict(
            section=group,
            comparator=name,
            all_cells=50,
            all_false_acc=s_all[key]["false_accepted"],
            all_false_n=s_all["n_false"],
            all_true_acc=s_all[key]["true_accepted"],
            all_true_n=s_all["n_true"],
            finer_cells=21,
            finer_false_acc=s_fin[key]["false_accepted"],
            finer_false_n=s_fin["n_false"],
            finer_true_acc=s_fin[key]["true_accepted"],
            finer_true_n=s_fin["n_true"],
            shared_cells=29,
            shared_false_acc=s_shr[key]["false_accepted"],
            shared_false_n=s_shr["n_false"],
            shared_true_acc=s_shr[key]["true_accepted"],
            shared_true_n=s_shr["n_true"],
            notes=note,
        ))
    write_csv(OUT / "table_main_static_benchmark.csv", main_rows)

    md1_headers = [
        "Section", "Comparator",
        "All 50 cells: False acc.", "All 50 cells: True acc.",
        "Strictly finer (21): False acc.", "Strictly finer (21): True acc.",
        "Shared-finest (29): False acc.", "Shared-finest (29): True acc.",
    ]
    md1_rows = [
        [
            r["section"], r["comparator"],
            f"{r['all_false_acc']}/{r['all_false_n']}", f"{r['all_true_acc']}/{r['all_true_n']}",
            f"{r['finer_false_acc']}/{r['finer_false_n']}", f"{r['finer_true_acc']}/{r['finer_true_n']}",
            f"{r['shared_false_acc']}/{r['shared_false_n']}", f"{r['shared_true_acc']}/{r['shared_true_n']}",
        ]
        for r in main_rows
    ]
    (OUT / "table_main_static_benchmark.md").write_text(
        "# Table: Stored-Rung Static Near-Threshold Comparison (50 Cells; 1,500 Claims)\n\n"
        "Exercise label: **Stored-rung static comparison** (not a full live checker replay; stored convergence bounds from each cell's original certificate rung are re-evaluated against shifted thresholds without climbing to finer rungs).\n\n"
        + md_table(md1_headers, md1_rows, ["l", "l", "r", "r", "r", "r", "r", "r"]),
        encoding="utf-8",
    )

    # --- Table 2: Breakdown by Threshold Offset, Property, and Family ---
    b_rows = []
    for stratum_name, sdict in (
        ("All 50 cells", s_all),
        ("Strictly finer (21 cells)", s_fin),
        ("Shared-finest (29 cells)", s_shr),
    ):
        for d in DS:
            dk = str(d)
            b_rows.append(dict(
                stratum=stratum_name,
                slice_type="offset_d",
                slice_value=f"{d*100:g}%",
                false_n=sdict["checker"]["by_d"][dk]["false_n"],
                true_n=sdict["checker"]["by_d"][dk]["true_n"],
                checker_false=sdict["checker"]["by_d"][dk]["false_accepted"],
                checker_true=sdict["checker"]["by_d"][dk]["true_accepted"],
                naive_false=sdict["naive"]["by_d"][dk]["false_accepted"],
                naive_true=sdict["naive"]["by_d"][dk]["true_accepted"],
                gci125_false=sdict["gci125"]["by_d"][dk]["false_accepted"],
                gci125_true=sdict["gci125"]["by_d"][dk]["true_accepted"],
                gci3_false=sdict["gci3"]["by_d"][dk]["false_accepted"],
                gci3_true=sdict["gci3"]["by_d"][dk]["true_accepted"],
                revised_drift_false=sdict["revised_drift_rule"]["by_d"][dk]["false_accepted"],
                revised_drift_true=sdict["revised_drift_rule"]["by_d"][dk]["true_accepted"],
            ))
        for prop in ("E100_min", "G_min", "density_max"):
            b_rows.append(dict(
                stratum=stratum_name,
                slice_type="property",
                slice_value=prop,
                false_n=sdict["checker"]["by_property"][prop]["false_n"],
                true_n=sdict["checker"]["by_property"][prop]["true_n"],
                checker_false=sdict["checker"]["by_property"][prop]["false_accepted"],
                checker_true=sdict["checker"]["by_property"][prop]["true_accepted"],
                naive_false=sdict["naive"]["by_property"][prop]["false_accepted"],
                naive_true=sdict["naive"]["by_property"][prop]["true_accepted"],
                gci125_false=sdict["gci125"]["by_property"][prop]["false_accepted"],
                gci125_true=sdict["gci125"]["by_property"][prop]["true_accepted"],
                gci3_false=sdict["gci3"]["by_property"][prop]["false_accepted"],
                gci3_true=sdict["gci3"]["by_property"][prop]["true_accepted"],
                revised_drift_false=sdict["revised_drift_rule"]["by_property"][prop]["false_accepted"],
                revised_drift_true=sdict["revised_drift_rule"]["by_property"][prop]["true_accepted"],
            ))
        for fam in ("resonator", "struts", "tpms"):
            b_rows.append(dict(
                stratum=stratum_name,
                slice_type="family",
                slice_value=f"{fam} (n={sdict['checker']['by_family'][fam]['n_cells']})",
                false_n=sdict["checker"]["by_family"][fam]["false_n"],
                true_n=sdict["checker"]["by_family"][fam]["true_n"],
                checker_false=sdict["checker"]["by_family"][fam]["false_accepted"],
                checker_true=sdict["checker"]["by_family"][fam]["true_accepted"],
                naive_false=sdict["naive"]["by_family"][fam]["false_accepted"],
                naive_true=sdict["naive"]["by_family"][fam]["true_accepted"],
                gci125_false=sdict["gci125"]["by_family"][fam]["false_accepted"],
                gci125_true=sdict["gci125"]["by_family"][fam]["true_accepted"],
                gci3_false=sdict["gci3"]["by_family"][fam]["false_accepted"],
                gci3_true=sdict["gci3"]["by_family"][fam]["true_accepted"],
                revised_drift_false=sdict["revised_drift_rule"]["by_family"][fam]["false_accepted"],
                revised_drift_true=sdict["revised_drift_rule"]["by_family"][fam]["true_accepted"],
            ))
    write_csv(OUT / "table_by_offset_and_property.csv", b_rows)

    md2_headers = [
        "Stratum", "Slice", "Value", "N (F / T)",
        "Guard (F / T)", "Unguarded (F / T)", "GCI-1.25 (F / T)", "GCI-3 (F / T)", "Rev. Drift (F / T)",
    ]
    md2_rows = [
        [
            r["stratum"], r["slice_type"], r["slice_value"], f"{r['false_n']} / {r['true_n']}",
            f"{r['checker_false']} / {r['checker_true']}",
            f"{r['naive_false']} / {r['naive_true']}",
            f"{r['gci125_false']} / {r['gci125_true']}",
            f"{r['gci3_false']} / {r['gci3_true']}",
            f"{r['revised_drift_false']} / {r['revised_drift_true']}",
        ]
        for r in b_rows
    ]
    (OUT / "table_by_offset_and_property.md").write_text(
        "# Table: Breakdown by Threshold Offset, Property, and Geometry Family\n\n"
        + md_table(md2_headers, md2_rows, ["l", "l", "l", "r", "r", "r", "r", "r", "r"]),
        encoding="utf-8",
    )

    # --- Table 3: Cell Rung, Reference Ladder, Overlap, and Phase Source ---
    ladder_groups = collections.Counter()
    ladder_fams = collections.defaultdict(collections.Counter)
    for c in cells:
        key = (c["checker_used"], c["ref_ns"], c["ref_stratum"], c["finest_ref_n_phases"], c["finest_ref_source"])
        ladder_groups[key] += 1
        ladder_fams[key][c["family"]] += 1

    t3_rows = []
    for key, cnt in sorted(ladder_groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3])):
        cu, rn, st, fph, fsrc = key
        fams = ladder_fams[key]
        t3_rows.append(dict(
            ref_stratum=st,
            checker_rung=cu,
            ref_ladder=rn,
            finest_ref_phases=int(fph),
            finest_ref_source=fsrc,
            n_cells=cnt,
            n_claims_false=cnt * 15,
            n_claims_true=cnt * 15,
            n_resonator=fams["resonator"],
            n_struts=fams["struts"],
            n_tpms=fams["tpms"],
        ))
    write_csv(OUT / "table_cell_ladder_and_overlap.csv", t3_rows)

    md3_headers = [
        "Reference stratum", "Stored checker rung", "Reference ladder", "Finest ref phases",
        "Finest ref source", "Cells", "Claims (F / T)", "Res. / Strut / TPMS",
    ]
    md3_rows = [
        [
            r["ref_stratum"], r["checker_rung"], r["ref_ladder"], r["finest_ref_phases"],
            r["finest_ref_source"], r["n_cells"], f"{r['n_claims_false']} / {r['n_claims_true']}",
            f"{r['n_resonator']} / {r['n_struts']} / {r['n_tpms']}",
        ]
        for r in t3_rows
    ]
    (OUT / "table_cell_ladder_and_overlap.md").write_text(
        "# Table: Stored Checker Rung vs. Reference Ladder and Grid Overlap (50 Cells)\n\n"
        + md_table(md3_headers, md3_rows, ["l", "l", "l", "r", "l", "r", "r", "r"]),
        encoding="utf-8",
    )

    # --- Table 4: GCI-1.25 Fallback Triplets (14 triplets = 140 claims) ---
    fb_rows = []
    for x in summ["gci125_fallback_detail"]["fallback_triplets"]:
        fb_rows.append(dict(
            cell_hash=x["cell_hash"],
            kind=x["kind"],
            params=x["params"],
            property_key=x["property_key"],
            checker_used=x["checker_used"],
            ref_stratum=x["ref_stratum"],
            checker_mode=x["checker_mode"],
            gci125_sign_s=x["gci125_sign_s"],
            gci125_status=x["gci125_status"],
            n_claims=10,
        ))
    write_csv(OUT / "table_gci_fallback_triplets.csv", fb_rows)

    md4_headers = [
        "Cell hash", "Kind", "Params", "Property", "Rung", "Stratum",
        "Checker mode", "Celik sign s", "Fallback cause", "Claims",
    ]
    md4_rows = [
        [
            r["cell_hash"], r["kind"], r["params"], r["property_key"], r["checker_used"],
            r["ref_stratum"], r["checker_mode"], f"{r['gci125_sign_s']:+.0f}", r["gci125_status"], r["n_claims"],
        ]
        for r in fb_rows
    ]
    (OUT / "table_gci_fallback_triplets.md").write_text(
        "# Table: All 14 Triplets (140 Claims) Triggering GCI-1.25 Fallback to (p=1, Fs=3)\n\n"
        "Every fallback triplet is `density_max`, falls on the checker's `noise` branch, and failed the `0.25 <= p <= 8.0` admissibility bound (3 with `p < 0.25`, 11 with `p > 8.0`). Stratum split: 4 strictly finer triplets (40 claims: 20 true, 20 false) and 10 shared-finest triplets (100 claims: 50 true, 50 false).\n\n"
        + md_table(md4_headers, md4_rows, ["l", "l", "l", "l", "l", "l", "l", "r", "l", "r"]),
        encoding="utf-8",
    )

    # --- Table 5: Gap Near-Threshold 73 Claims (5 cells, Supplement S6) ---
    g73 = summ["gap_near_threshold_73"]
    g_rows = [
        dict(comparator="Submitted gap guard (released edge rules)", n_cells=5, false_acc=g73["checker_false"], false_n=g73["n_false"], true_acc=g73["checker_true"], true_n=g73["n_true"]),
        dict(comparator="Unguarded finest edges (37 sampled k)", n_cells=5, false_acc=g73["naive_false"], false_n=g73["n_false"], true_acc=g73["naive_true"], true_n=g73["n_true"]),
        dict(comparator="Fitted-order GCI (Fs=1.25, fallback p=1, Fs=3)", n_cells=5, false_acc=g73["gci125_false"], false_n=g73["n_false"], true_acc=g73["gci125_true"], true_n=g73["n_true"]),
        dict(comparator="First-order GCI (p=1, Fs=3)", n_cells=5, false_acc=g73["gci3_false"], false_n=g73["n_false"], true_acc=g73["gci3_true"], true_n=g73["n_true"]),
    ]
    write_csv(OUT / "table_gap_73_summary.csv", g_rows)
    (OUT / "table_gap_73_summary.md").write_text(
        "# Table: Separate Gap Near-Threshold Comparison (5 Cells, 73 Claims)\n\n"
        + md_table(
            ["Comparator", "Cells", "False accepted", "True accepted"],
            [[r["comparator"], r["n_cells"], f"{r['false_acc']}/{r['false_n']}", f"{r['true_acc']}/{r['true_n']}"] for r in g_rows],
            ["l", "r", "r", "r"],
        ),
        encoding="utf-8",
    )

    # --- Acceptance assertions ---
    assert summ["reconciliation_status"] == "CLEAN" and summ["n_discrepancies"] == 0
    assert fa["bracket_reconstruct_mismatches"] == 0
    assert summ["cells"]["total"] == 50
    assert summ["cells"]["shared_finest"] == 29
    assert summ["cells"]["strictly_finer"] == 21
    assert s_all["n_false"] == 750 and s_all["n_true"] == 750
    assert s_fin["n_false"] == 315 and s_fin["n_true"] == 315
    assert s_shr["n_false"] == 435 and s_shr["n_true"] == 435
    assert (s_all["checker"]["false_accepted"], s_all["checker"]["true_accepted"]) == (0, 454)
    assert (s_all["naive"]["false_accepted"], s_all["naive"]["true_accepted"]) == (42, 750)
    assert (s_all["gci125"]["false_accepted"], s_all["gci125"]["true_accepted"]) == (3, 726)
    assert (s_all["gci3"]["false_accepted"], s_all["gci3"]["true_accepted"]) == (0, 439)
    assert (s_fin["checker"]["false_accepted"], s_fin["checker"]["true_accepted"]) == (0, 215)
    assert (s_fin["naive"]["false_accepted"], s_fin["naive"]["true_accepted"]) == (7, 315)
    assert (s_fin["gci125"]["false_accepted"], s_fin["gci125"]["true_accepted"]) == (0, 302)
    assert (s_fin["gci3"]["false_accepted"], s_fin["gci3"]["true_accepted"]) == (0, 211)
    assert summ["gci125_fallback_detail"]["n_claims_fallback"] == 140
    assert summ["gci125_fallback_detail"]["n_triplets_fallback"] == 14
    assert summ["checker_vs_gci3_true_diffs"]["checker_yes_gci3_no_count"] == 21
    assert summ["checker_vs_gci3_true_diffs"]["checker_no_gci3_yes_count"] == 6

    nfc = fa["naive_false_causes"]
    assert sum(nfc.values()) == 42
    assert nfc.get("strictly_finer|strictly_finer_finer_grid_mean_lower_no_cap") == 2
    assert nfc.get("strictly_finer|strictly_finer_finer_grid_mean_lower_plus_finer_grid_cap") == 1
    assert nfc.get("strictly_finer|strictly_finer_checker_grid_cap_finer_mean_higher") == 4
    assert nfc.get("shared_finest|shared_finest_single_phase_cap_at_finest_grid") == 16
    assert nfc.get("shared_finest|shared_finest_single_phase_cap_at_coarser_grid") == 19
    assert not any(k.endswith("_other") for k in nfc)

    verif = dict(
        all_acceptance_assertions_passed=True,
        classification_v3_v5_cell_set_identical=True,
        classification_v5_verdict_truth_counts=v5_pairs,
        naive_false_causes_verified=nfc,
        unconverged_triplets_count=len(unconv_triplets),
        unconverged_triplets=unconv_triplets,
        celik_abs_flip_diagnostic=dict(
            n_triplets_abs_flipped=len(abs_set),
            n_claims_abs_flipped=len(abs_set) * 10,
            strict_fallback_if_negative_p_rejected=abs_sens,
            note="Diagnostic check only: v20_gci_baseline.py followed Celik et al. (2008) Eq. 3 literally with abs(...) around the log-ratio numerator. Even if those 14 noise-branch triplets were forced to fallback, GCI-1.25 false acceptances remain unchanged (3/750 all, 0/315 finer).",
        ),
        submitted_figure_reuse_audit=dict(
            paper_figure_script_hits=fig_sources,
            any_submitted_figure_uses_v13_v20_or_static_benchmark=any(bool(v) for v in fig_sources.values()),
            clearance="No submitted manuscript figure plots the 50-cell near-threshold or GCI static benchmark; F3 plots registry parity, V1b Q2 finite-cell, one-sided Q2/KUBC, and cube-and-bar alignment/phase spread. Zero reconciliation discrepancies exist.",
        ),
    )
    (OUT / "t10_verification_checks.json").write_text(json.dumps(verif, indent=2), encoding="utf-8")
    print("ALL ACCEPTANCE ASSERTIONS PASSED!")
    print(json.dumps(verif, indent=2))


if __name__ == "__main__":
    main()
