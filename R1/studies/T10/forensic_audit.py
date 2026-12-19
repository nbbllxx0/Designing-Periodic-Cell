"""Forensic audit script for Task T10: deep verification of reference brackets,
comparator formulas, GCI-1.25 fallbacks/oscillatory/negative-p behavior,
shared-finest cap effects, and cross-file consistency.

Read-only on parent repository; writes JSON report to tasks/T10/forensic_audit.json.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

REPO = Path(r"C:\AI\AgenticMetamaterials")
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent

import amm  # noqa: E402, F401
from amm import certify  # noqa: E402

FROM_ABOVE = ("E100", "G", "bulk")
STATIC_PROPS = {"E100_min": ("E100", "min"), "G_min": ("G", "min"), "density_max": ("density", "max")}


def order_fit_classify(ns, vs):
    (n1, n2, n3), (v1, v2, v3) = ns[-3:], vs[-3:]
    d12, d23 = v2 - v1, v3 - v2
    if d12 == 0 or d23 == 0 or d12 * d23 < 0 or abs(d23) >= abs(d12):
        return None
    h1, h2, h3 = 1 / n1, 1 / n2, 1 / n3
    g = lambda p: (h2 ** p - h3 ** p) / (h1 ** p - h2 ** p) - d23 / d12
    try:
        p = brentq(g, 0.25, 8.0)
    except ValueError:
        return None
    return dict(p=p, f0=v3 + d23 * h3 ** p / (h2 ** p - h3 ** p))


def bracket_classify(ns, vs):
    (n2, n3), (v2, v3) = ns[-2:], vs[-2:]
    cands = {"finest": v3, "O(h)": v3 + (v3 - v2) * (1 / n3) / (1 / n2 - 1 / n3)}
    fit = order_fit_classify(ns, vs) if len(ns) >= 3 else None
    if fit:
        cands[f"p={fit['p']:.2f}"] = fit["f0"]
    return dict(lo=min(cands.values()), hi=max(cands.values()), cands=cands)


def main():
    class_v3 = json.loads((REPO / "results/g2/classification_v3.json").read_text(encoding="utf-8"))
    truth_by_spec = {(r["kind"], json.dumps(r["params"], sort_keys=True)): r for r in class_v3}

    with (OUT / "triplet_ledger.csv").open(encoding="utf-8") as fh:
        triplets = list(csv.DictReader(fh))
    with (OUT / "cell_ledger.csv").open(encoding="utf-8") as fh:
        cells = list(csv.DictReader(fh))
    with (OUT / "static_claims_ledger.csv").open(encoding="utf-8") as fh:
        claims = list(csv.DictReader(fh))

    # 1. Reconstruct every reference bracket from rerun_v3/*.json and check cap binding
    bracket_mismatches = []
    cap_stats = collections.Counter()
    cap_stats_by_grid_level = collections.Counter()
    cap_bound_triplets = []
    cap_info = {}
    for f in sorted(glob.glob(str(REPO / "results/g2/rerun_v3/*.json"))):
        p = Path(f)
        h = p.stem
        r3 = json.loads(p.read_text(encoding="utf-8"))
        spec = r3["spec"]
        t = truth_by_spec[(spec["kind"], json.dumps(spec["params"], sort_keys=True))]
        rows = {**r3.get("prior", {}), **r3["rows"]}
        ph_at = {n: [k for k in rows if k.startswith(f"{n}@") and rows[k].get("E100") is not None] for n in (48, 64, 80, 96)}
        ns = [n for n in (48, 64, 80, 96) if ph_at[n]]
        used = sorted(r3["static"]["used"])
        chk_n_max = max(used)
        ref_n_max = max(ns)
        stratum = "shared_finest" if ref_n_max == chk_n_max else "strictly_finer"

        for prop_key, (q, kind) in STATIC_PROPS.items():
            means = [float(np.mean([rows[k][q] for k in ph_at[n]])) for n in ns]
            b = bracket_classify(ns, means)
            raw_hi = b["hi"]
            raw_lo = b["lo"]
            cap_applied = False
            cap_val = None
            cap_row_key = None
            cap_n = None
            cap_level = "not_applicable"
            if q in FROM_ABOVE:
                q_items = [(k, v[q]) for k, v in rows.items() if v.get(q) is not None]
                cap_row_key, cap_val = min(q_items, key=lambda kv: kv[1])
                cap_n = int(cap_row_key.split("@")[0])
                if cap_val < b["hi"] - 1e-12:
                    cap_applied = True
                    if cap_n > chk_n_max:
                        cap_level = "strictly_finer_grid"
                    elif cap_n == chk_n_max:
                        cap_level = "checker_finest_grid"
                    else:
                        cap_level = "coarser_checker_grid"
                else:
                    cap_level = "no_cap"
                b["hi"] = min(b["hi"], cap_val)
                b["lo"] = min(b["lo"], b["hi"])
                cap_stats_by_grid_level[(stratum, prop_key, cap_level)] += 1
            stored = t["claims"][prop_key]["bracket"]
            if abs(b["lo"] - stored[0]) > 1e-12 or abs(b["hi"] - stored[1]) > 1e-12:
                bracket_mismatches.append((h, prop_key, stored, [b["lo"], b["hi"]]))
            cap_stats[(stratum, prop_key, cap_applied)] += 1
            cap_info[(h, prop_key)] = dict(
                raw_lo=raw_lo,
                raw_hi=raw_hi,
                cap_applied=cap_applied,
                cap_val=cap_val,
                cap_row_key=cap_row_key,
                cap_n=cap_n,
                cap_level=cap_level,
                chk_n_max=chk_n_max,
                ref_n_max=ref_n_max,
                ref_finest_n_phases=len(ph_at[ref_n_max]),
            )
            if cap_applied:
                cap_bound_triplets.append(dict(
                    cell_hash=h, kind=spec["kind"], property_key=prop_key, stratum=stratum,
                    raw_hi=raw_hi, cap_val=cap_val, cap_row_key=cap_row_key, cap_n=cap_n,
                    cap_level=cap_level,
                    m3=float(r3["static"]["convergence"][q]["means"][-1]),
                    m3_gt_hi=bool(r3["static"]["convergence"][q]["means"][-1] > b["hi"]),
                ))

    # 2. Check the 1 cell with checker=[32,48,64], ref=[48,64,80], fin_ph=5 (checker_rows_only)
    special_cells = [c for c in cells if c["checker_used"] == "32,48,64" and c["finest_ref_source"] == "checker_rows_only"]
    special_cell_details = []
    for c in special_cells:
        r3 = json.loads((REPO / f"results/g2/rerun_v3/{c['cell_hash']}.json").read_text(encoding="utf-8"))
        special_cell_details.append(dict(
            cell_hash=c["cell_hash"], kind=c["kind"], params=c["params"],
            checker_used=c["checker_used"], ref_ns=c["ref_ns"],
            row_keys=sorted(r3["rows"].keys()),
            prior_keys=sorted(r3.get("prior", {}).keys()),
            ladder=r3["static"]["ladder"],
        ))

    # 3. Inspect the 17 triplets where gci125=observed p AND checker=noise
    diff17 = []
    for t in triplets:
        if t["gci125_fallback"] == "False" and t["checker_mode"] == "noise":
            ns = [int(x) for x in t["checker_used"].split(",")]
            m = [float(t["m1"]), float(t["m2"]), float(t["m3"])]
            d12, d23 = m[1] - m[0], m[2] - m[1]
            h = [1 / n for n in ns]
            r21, r32 = h[1] / h[2], h[0] / h[1]
            g_lo = (h[1] ** 0.25 - h[2] ** 0.25) / (h[0] ** 0.25 - h[1] ** 0.25)
            g_hi = (h[1] ** 8.0 - h[2] ** 8.0) / (h[0] ** 8.0 - h[1] ** 8.0)
            ratio = d23 / d12 if d12 != 0 else float("nan")
            # Check signed p in Celik's equation (without abs around numerator)
            s = float(t["gci125_sign_s"])
            p_abs = float(t["gci125_p"])
            q_at_p = math.log((r21 ** p_abs - s) / (r32 ** p_abs - s))
            signed_num = math.log(abs(d12 / d23)) + q_at_p
            # Check whether e32/e21 = d12/d23 < 1 (steps growing!)
            steps_growing = abs(d23) > abs(d12)
            # Check if true root of (h2^p - h3^p)/(h1^p - h2^p) = d23/d12 is negative (for monotone)
            true_root_sign = "oscillatory"
            if s > 0:
                if ratio > g_lo:
                    true_root_sign = "monotone_p_below_0.25_or_negative_abs_flipped"
                elif ratio < g_hi:
                    true_root_sign = "monotone_p_above_8"
                else:
                    true_root_sign = "unexpected_in_range"
            diff17.append(dict(
                cell_hash=t["cell_hash"], kind=t["kind"], property_key=t["property_key"],
                ns=ns, stratum=t["ref_stratum"], d12=d12, d23=d23,
                d23_over_d12=ratio, g_at_025=g_lo, g_at_8=g_hi,
                gci_s=s, gci_p=p_abs, signed_celik_num=signed_num,
                steps_growing=steps_growing,
                classification=true_root_sign,
            ))

    # 4. Also check ALL 136 non-fallback triplets in gci125 for signed_celik_num < 0 (abs flip!)
    abs_flipped_triplets = []
    for t in triplets:
        if t["gci125_fallback"] == "False":
            ns = [int(x) for x in t["checker_used"].split(",")]
            m = [float(t["m1"]), float(t["m2"]), float(t["m3"])]
            d12, d23 = m[1] - m[0], m[2] - m[1]
            h = [1 / n for n in ns]
            r21, r32 = h[1] / h[2], h[0] / h[1]
            s = float(t["gci125_sign_s"])
            p_abs = float(t["gci125_p"])
            q_at_p = math.log((r21 ** p_abs - s) / (r32 ** p_abs - s))
            signed_num = math.log(abs(d12 / d23)) + q_at_p
            if signed_num < 0:
                abs_flipped_triplets.append(dict(
                    cell_hash=t["cell_hash"], kind=t["kind"], property_key=t["property_key"],
                    ns=ns, stratum=t["ref_stratum"], checker_mode=t["checker_mode"],
                    d12=d12, d23=d23, gci_s=s, gci_p=p_abs, signed_num=signed_num,
                ))

    # 5. Classify exact mechanical cause of every unguarded (naive) false acceptance
    naive_false_causes = collections.Counter()
    naive_false_detail = []
    for r in claims:
        if r["truth"] == "false" and r["naive_accept"] == "True":
            tr = [x for x in triplets if x["cell_hash"] == r["cell_hash"] and x["property_key"] == r["property_key"]][0]
            ci = cap_info[(r["cell_hash"], r["property_key"])]
            cands = json.loads(tr["ref_cands"])
            m3 = float(tr["m3"])
            hi = float(tr["ref_bracket_hi"])
            finest_ref = cands["finest"]
            raw_max_cand = max(cands.values())
            d = float(r["offset_d"])
            cap_applied = ci["cap_applied"]
            cap_n = ci["cap_n"]
            chk_n_max = ci["chk_n_max"]
            finer_mean_lower = bool(finest_ref < m3 - 1e-12)
            would_accept_without_cap = bool(m3 >= raw_max_cand * (1.0 + d))
            would_accept_vs_finest_mean = bool(m3 >= finest_ref * (1.0 + d))

            if r["ref_stratum"] == "shared_finest":
                if cap_applied:
                    if cap_n == chk_n_max:
                        cause = "shared_finest_single_phase_cap_at_finest_grid"
                    else:
                        cause = "shared_finest_single_phase_cap_at_coarser_grid"
                else:
                    cause = "shared_finest_other"
            else:
                if finer_mean_lower and not cap_applied and would_accept_without_cap:
                    cause = "strictly_finer_finer_grid_mean_lower_no_cap"
                elif finer_mean_lower and cap_applied and cap_n > chk_n_max and not would_accept_without_cap:
                    cause = "strictly_finer_finer_grid_mean_lower_plus_finer_grid_cap"
                elif finer_mean_lower and cap_applied and cap_n > chk_n_max and would_accept_without_cap:
                    cause = "strictly_finer_finer_grid_mean_lower_with_redundant_finer_cap"
                elif (not finer_mean_lower) and cap_applied and cap_n <= chk_n_max:
                    cause = "strictly_finer_checker_grid_cap_finer_mean_higher"
                elif finer_mean_lower and cap_applied and cap_n <= chk_n_max:
                    cause = "strictly_finer_finer_grid_mean_lower_plus_checker_grid_cap"
                else:
                    cause = "strictly_finer_other"

            naive_false_causes[(r["ref_stratum"], cause)] += 1
            naive_false_detail.append(dict(
                cell_hash=r["cell_hash"], kind=r["kind"], params=r["params"],
                property_key=r["property_key"], offset_d=d, stratum=r["ref_stratum"],
                checker_used=r["checker_used"], ref_ns=r["ref_ns"],
                chk_n_max=chk_n_max, ref_n_max=ci["ref_n_max"],
                ref_finest_n_phases=ci["ref_finest_n_phases"],
                m3=m3, ref_finest_mean=finest_ref, raw_max_cand=raw_max_cand,
                ref_bracket_hi=hi, target=float(r["target"]),
                cap_applied=cap_applied, cap_row_key=ci["cap_row_key"],
                cap_n=cap_n, cap_val=ci["cap_val"], cap_level=ci["cap_level"],
                finer_mean_lower_than_m3=finer_mean_lower,
                would_accept_without_cap=would_accept_without_cap,
                would_accept_vs_finest_mean=would_accept_vs_finest_mean,
                cause=cause,
            ))

    # 6. Check the 3 GCI-1.25 false acceptances in full detail
    gci125_false_detail = []
    for r in claims:
        if r["truth"] == "false" and r["gci125_accept"] == "True":
            tr = [x for x in triplets if x["cell_hash"] == r["cell_hash"] and x["property_key"] == r["property_key"]][0]
            ci = cap_info[(r["cell_hash"], r["property_key"])]
            cands = json.loads(tr["ref_cands"])
            gci125_false_detail.append(dict(
                cell_hash=r["cell_hash"], kind=r["kind"], params=r["params"],
                property_key=r["property_key"], offset_d=float(r["offset_d"]),
                stratum=r["ref_stratum"], checker_used=r["checker_used"], ref_ns=r["ref_ns"],
                m1=float(tr["m1"]), m2=float(tr["m2"]), m3=float(tr["m3"]),
                cands=cands, ref_bracket_lo=float(tr["ref_bracket_lo"]), ref_bracket_hi=float(tr["ref_bracket_hi"]),
                target=float(r["target"]),
                gci125_p=float(tr["gci125_p"]), gci125_band=float(tr["gci125_band"]), gci125_bound=float(tr["gci125_bound"]),
                checker_bound=float(tr["checker_bound"]), gci3_bound=float(tr["gci3_bound"]),
                cap_lowered_hi=ci["cap_applied"],
                cap_row_key=ci["cap_row_key"],
                cap_n=ci["cap_n"],
                cap_level=ci["cap_level"],
            ))

    # 7. Check the 2 non-noise checker_yes_gci3_no and 6 checker_no_gci3_yes rows
    chk_vs_gci3_detail = []
    for r in claims:
        if r["truth"] == "true" and r["checker_accept"] != r["gci3_accept"]:
            tr = [x for x in triplets if x["cell_hash"] == r["cell_hash"] and x["property_key"] == r["property_key"]][0]
            chk_vs_gci3_detail.append(dict(
                direction="checker_yes_gci3_no" if r["checker_accept"] == "True" else "checker_no_gci3_yes",
                cell_hash=r["cell_hash"], kind=r["kind"], property_key=r["property_key"],
                offset_d=float(r["offset_d"]), stratum=r["ref_stratum"],
                checker_mode=tr["checker_mode"], checker_p=tr["checker_p"],
                m1=float(tr["m1"]), m2=float(tr["m2"]), m3=float(tr["m3"]),
                d12=float(tr["d12"]), d23=float(tr["d23"]),
                toward_target=tr["monotone_toward_target"], away_from_target=tr["monotone_away_from_target"],
                target=float(r["target"]),
                checker_bound=float(tr["checker_bound"]), gci3_bound=float(tr["gci3_bound"]),
            ))

    # 8. Check 50-cell feature check at Bloch n=40 (for context on gap claims) and check other g2 files
    bloch_feat_n40 = []
    for c in cells:
        spec = dict(family=c["family"], kind=c["kind"], params=json.loads(c["params"]))
        f40 = certify.feature_check(spec, 40, certify.FEATURE_MIN_VOXELS)
        if not f40["passed"]:
            bloch_feat_n40.append(dict(
                cell_hash=c["cell_hash"], kind=c["kind"], params=c["params"],
                has_three_res_gap=c["has_three_res_gap"],
                sub_size=f40["size"], sub_vox_40=f40["voxels"],
            ))

    # 9. Check v13/monotone_rule.json and g2/classification_v4,v5 for awareness
    mono_rule = json.loads((REPO / "results/verification/v13/monotone_rule.json").read_text(encoding="utf-8"))
    mono_summary = {k: v for k, v in mono_rule.items() if k != "rows"} if isinstance(mono_rule, dict) else f"list({len(mono_rule)})"
    v4 = json.loads((REPO / "results/g2/classification_v4.json").read_text(encoding="utf-8"))
    v5 = json.loads((REPO / "results/g2/classification_v5.json").read_text(encoding="utf-8"))

    # 10. Check submitted manuscript exact text numbers
    v13_sum = json.loads((REPO / "results/verification/v13/near_threshold.json").read_text(encoding="utf-8"))["summary"]
    v20_sum = json.loads((REPO / "results/verification/v20/gci_baseline.json").read_text(encoding="utf-8"))["summary"]

    # 11. Check fitted order range across the 150 static triplets (body.tex line 131 claims 0.33 to 6.8!)
    fitted_ps = [float(t["checker_p"]) for t in triplets if t["checker_p"] not in ("", "None")]
    p_range = dict(
        count=len(fitted_ps),
        min_p=min(fitted_ps),
        max_p=max(fitted_ps),
        lt_1=sum(p < 1.0 for p in fitted_ps),
        ge_1=sum(p >= 1.0 for p in fitted_ps),
    )

    report = dict(
        bracket_reconstruct_mismatches=len(bracket_mismatches),
        bracket_mismatches=bracket_mismatches,
        cap_stats={f"{k[0]}|{k[1]}|cap_applied={k[2]}": v for k, v in sorted(cap_stats.items())},
        cap_stats_by_grid_level={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(cap_stats_by_grid_level.items())},
        special_cell_details=special_cell_details,
        diff17_count=len(diff17),
        diff17_by_class=dict(collections.Counter(x["classification"] for x in diff17)),
        diff17=diff17,
        abs_flipped_count=len(abs_flipped_triplets),
        abs_flipped_triplets=abs_flipped_triplets,
        naive_false_causes={f"{k[0]}|{k[1]}": v for k, v in sorted(naive_false_causes.items())},
        naive_false_strictly_finer_detail=[x for x in naive_false_detail if x["stratum"] == "strictly_finer"],
        naive_false_detail=naive_false_detail,
        gci125_false_detail=gci125_false_detail,
        chk_vs_gci3_detail=chk_vs_gci3_detail,
        bloch_feat_n40_fails=bloch_feat_n40,
        fitted_p_range_150_triplets=p_range,
        v13_summary=v13_sum,
        v20_summary=v20_sum,
        v13_monotone_rule_keys=list(mono_rule.keys()) if isinstance(mono_rule, dict) else None,
        classification_v4_len=len(v4),
        classification_v5_len=len(v5),
    )

    (OUT / "forensic_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "bracket_reconstruct_mismatches": report["bracket_reconstruct_mismatches"],
        "cap_stats": report["cap_stats"],
        "cap_stats_by_grid_level": report["cap_stats_by_grid_level"],
        "special_cells": len(special_cell_details),
        "diff17_by_class": report["diff17_by_class"],
        "abs_flipped_count": report["abs_flipped_count"],
        "naive_false_causes": report["naive_false_causes"],
        "gci125_false_count": len(gci125_false_detail),
        "gci125_false_cap_keys": [x["cap_row_key"] for x in gci125_false_detail],
        "fitted_p_range_150_triplets": p_range,
        "bloch_feat_n40_fails_count": len(bloch_feat_n40),
        "bloch_feat_n40_fails_in_gap73": [x["cell_hash"] for x in bloch_feat_n40 if x["has_three_res_gap"] == "True"],
    }, indent=2))


if __name__ == "__main__":
    main()
