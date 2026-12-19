"""Task T10: Static benchmark reconciliation (stored-rung comparison).

Joins:
  - results/g2/classification_v3.json
  - results/g2/rerun_v3/*.json
  - results/g2/cells/*_m0.05.json
  - results/verification/v13/near_threshold.json
  - results/verification/v20/gci_baseline.json
  - results/verification/v22/sensitivity.json

Strictly read-only on parent repository; writes all outputs under work/tasks/T10/.
"""
from __future__ import annotations

import collections
import copy
import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(r"C:\AI\AgenticMetamaterials")
sys.path.insert(0, str(REPO))

import amm  # noqa: E402, F401
from amm import certify, geometry  # noqa: E402

OUT = Path(__file__).resolve().parent
DS = (0.005, 0.01, 0.02, 0.03, 0.05)
STATIC_PROPS = {
    "E100_min": ("E100", "min"),
    "G_min": ("G", "min"),
    "density_max": ("density", "max"),
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def corrected_bottleneck(solid: np.ndarray) -> float:
    """TPMS load-path bottleneck with corrected halfway-interface sign (vals[lo] - 0.5)."""
    n = solid.shape[0]
    pad = n // 4
    edt = ndimage.distance_transform_edt(np.pad(solid, pad, mode="wrap"))[(slice(pad, -pad),) * 3]
    vals = np.unique(edt[solid])
    if not len(vals) or not all(geometry.percolates(solid)):
        return 0.0
    lo, hi = 0, len(vals) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if all(geometry.percolates(edt >= vals[mid])):
            lo = mid
        else:
            hi = mid - 1
    return float(2.0 * max(vals[lo] - 0.5, 0.0) / n)


def corrected_thinnest_feature(spec: dict, n_grid: int = geometry.FEATURE_GRID) -> dict:
    fam, p = spec["family"], spec["params"]
    if fam == "resonator":
        return dict(size=float(p["w"]), method="parameter w (bar width)")
    if fam == "struts":
        return dict(size=float(2.0 * p["r"]), method="parameter 2r (strut diameter)")
    sub, _ = geometry._fine_coverage(fam, spec["kind"], n_grid, nf=n_grid, **p)
    return dict(
        size=corrected_bottleneck(sub >= 0.5),
        method=f"corrected load-path bottleneck (-0.5 voxel) on a {n_grid}^3 grid",
    )


def observed_order_celik(ns: list[int], f: list[float]) -> tuple[float | None, float | None, str]:
    """Celik et al. (2008) observed order p on n1 < n2 < n3 (h = 1/n).

    Returns (p_or_None, sign_s_or_None, status_reason).
    """
    h1, h2, h3 = (1.0 / n for n in ns)
    r21, r32 = h2 / h3, h1 / h2
    e21, e32 = f[2] - f[1], f[1] - f[0]
    if e21 == 0 or e32 == 0:
        return None, None, "zero_step"
    s = math.copysign(1.0, e32 / e21)
    p = 1.0
    for _ in range(200):
        try:
            arg = (r21 ** p - s) / (r32 ** p - s)
            if arg <= 0:
                return None, s, "domain_error"
            q = math.log(arg)
            pn = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        except (ValueError, ZeroDivisionError):
            return None, s, "domain_error"
        if abs(pn - p) < 1e-10:
            p = pn
            break
        p = pn
    else:
        return None, s, "no_convergence"
    if not (0.25 <= p <= 8.0):
        return None, s, f"p_out_of_range({p:.4f})"
    return p, s, "ok_oscillatory" if s < 0 else "ok_monotone"


def gci125_band(ns: list[int], f: list[float]):
    r21 = ns[2] / ns[1]
    p, s, reason = observed_order_celik(ns, f)
    if p is not None:
        b = 1.25 * abs(f[2] - f[1]) / (r21 ** p - 1.0)
        return b, "observed p, Fs 1.25", p, s, False, reason
    b = 3.0 * abs(f[2] - f[1]) / (r21 - 1.0)
    return b, "fallback p 1, Fs 3", None, s, True, reason


def gci3_band(ns: list[int], f: list[float]):
    r21 = ns[2] / ns[1]
    return 3.0 * abs(f[2] - f[1]) / (r21 - 1.0), "p 1, Fs 3"


def drift_variant_static_verdict(conv: dict | None, numerics_ok: bool, key: str, tgt: float) -> tuple[str, bool]:
    """V22 not-adopted static drift rule on a single static claim."""
    if not conv:
        return "undetermined", False
    q_name, kind = STATIC_PROPS[key]
    q_copy = copy.deepcopy(conv)
    b = q_copy[q_name]
    m = b.get("means")
    flagged = False
    if b.get("mode") == "noise" and m and len(m) >= 3:
        d12, d23 = m[1] - m[0], m[2] - m[1]
        toward = (d12 < 0 and d23 < 0) if kind == "min" else (d12 > 0 and d23 > 0)
        if toward:
            b["converged"] = False
            flagged = True
    v = certify.static_verdict(q_copy, {key: tgt}, bool(numerics_ok))["targets"][key]
    return v, flagged


def recompute_static_conv_from_rows(r3: dict) -> dict | None:
    st = r3["static"]
    used = st.get("used")
    if not used or not st.get("convergence"):
        return None
    rows = r3.get("rows", {})
    vals = {}
    for n in used:
        ph_rows = []
        for ph in (0.0,) + certify.STATIC_PHASES:
            k = f"{n}@{ph}"
            if k not in rows:
                return None
            ph_rows.append(rows[k])
        vals[n] = ph_rows
    return certify.static_convergence(vals, tol=0.05)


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


def main():
    class_v3 = load_json(REPO / "results/g2/classification_v3.json")
    v13 = load_json(REPO / "results/verification/v13/near_threshold.json")
    v20 = load_json(REPO / "results/verification/v20/gci_baseline.json")
    v22 = load_json(REPO / "results/verification/v22/sensitivity.json")

    truth_by_spec = {
        (r["kind"], json.dumps(r["params"], sort_keys=True)): r
        for r in class_v3
    }

    # Index v13 and v20 static rows by (cell, key, d, truth)
    v13_static = {
        (r["cell"], r["key"], round(float(r["d"]), 6), r["truth"]): r
        for r in v13["rows"]
        if r["block"] == "static"
    }
    v20_static = {
        (r["cell"], r["key"], round(float(r["d"]), 6), r["truth"]): r
        for r in v20["rows"]
        if r["block"] == "static"
    }
    v13_gap = [r for r in v13["rows"] if r["block"] == "gap"]
    v20_gap = [r for r in v20["rows"] if r["block"] == "gap"]

    # Map original cell spec files (m0.05) for provenance check
    orig_cells = {}
    for cf in sorted(glob.glob(str(REPO / "results/g2/cells/*_m0.05.json"))):
        d = load_json(Path(cf))
        h = certify.spec_hash(d["spec"])
        orig_cells[h] = (Path(cf).name, d)

    rerun_files = sorted(glob.glob(str(REPO / "results/g2/rerun_v3/*.json")))
    print(f"Found {len(class_v3)} classification_v3 entries, {len(rerun_files)} rerun_v3 files, {len(orig_cells)} m0.05 cell files.")
    print(f"v13 static rows: {len(v13_static)}, v20 static rows: {len(v20_static)}; v13 gap rows: {len(v13_gap)}, v20 gap rows: {len(v20_gap)}")

    cell_rows = []
    triplet_rows = []
    claim_rows = []
    discrepancies = []

    matched_hashes = set()
    unmatched_rerun = []

    for f in rerun_files:
        p = Path(f)
        cell_hash = p.stem
        r3 = load_json(p)
        spec = r3["spec"]
        sp_key = (spec["kind"], json.dumps(spec["params"], sort_keys=True))
        t = truth_by_spec.get(sp_key)
        if t is None:
            unmatched_rerun.append(cell_hash)
            continue
        matched_hashes.add(cell_hash)

        st = r3["static"]
        conv = st.get("convergence")
        used = sorted(st.get("used") or [])
        ladder_tried = st.get("ladder") or []
        checker_n_max = max(used) if used else None

        # Reference ladder from classification_v3 and rerun_v3 rows + prior
        ref_phases = {int(k): int(v) for k, v in t["ref_phases"].items()}
        ref_ns = sorted(ref_phases.keys())
        ref_n_max = max(ref_ns)
        shared_finest = (ref_n_max == checker_n_max)
        ref_stratum = "shared_finest" if shared_finest else "strictly_finer"
        overlap_ns = sorted(set(used) & set(ref_ns))
        extra_ref_ns = sorted(set(ref_ns) - set(used))

        # Verify ref_phases exact reconstruction from r3["rows"] and r3.get("prior", {})
        combined_rows = {**r3.get("prior", {}), **r3.get("rows", {})}
        rebuilt_ph = {
            n: [k for k in combined_rows if k.startswith(f"{n}@") and combined_rows[k].get("E100") is not None]
            for n in (48, 64, 80, 96)
        }
        rebuilt_ref_phases = {n: len(v) for n, v in rebuilt_ph.items() if v}
        if rebuilt_ref_phases != ref_phases:
            discrepancies.append(f"ref_phases mismatch on {cell_hash}: stored={ref_phases}, rebuilt={rebuilt_ref_phases}")

        # Determine source of finest reference level (checker rows vs prior)
        finest_in_checker_rows = [k for k in r3.get("rows", {}) if k.startswith(f"{ref_n_max}@") and r3["rows"][k].get("E100") is not None]
        finest_in_prior = [k for k in r3.get("prior", {}) if k.startswith(f"{ref_n_max}@") and r3["prior"][k].get("E100") is not None]
        if finest_in_checker_rows and not finest_in_prior:
            finest_ref_source = "checker_rows_only"
        elif finest_in_prior and not finest_in_checker_rows:
            finest_ref_source = "prior_only"
        elif finest_in_checker_rows and finest_in_prior:
            finest_ref_source = "checker_rows_overwriting_prior"
        else:
            finest_ref_source = "unknown"

        # Verify recomputed static_convergence against stored convergence
        recomp_conv = recompute_static_conv_from_rows(r3)
        conv_exact_match = True
        conv_max_diff = 0.0
        if conv and recomp_conv:
            for q in ("E100", "G", "density"):
                sc = conv[q]
                rc = recomp_conv["quantities"][q]
                if sc.get("mode") != rc.get("mode") or bool(sc.get("converged")) != bool(rc.get("converged")):
                    conv_exact_match = False
                    discrepancies.append(f"static_convergence mode/conv mismatch on {cell_hash} {q}: stored={sc.get('mode')}/{sc.get('converged')} vs recomp={rc.get('mode')}/{rc.get('converged')}")
                for fld in ("lower", "upper", "extrapolated", "phase_spread"):
                    if sc.get(fld) is not None and rc.get(fld) is not None:
                        diff = abs(float(sc[fld]) - float(rc[fld]))
                        conv_max_diff = max(conv_max_diff, diff)
                        if diff > 1e-11:
                            conv_exact_match = False
                            discrepancies.append(f"static_convergence {fld} diff {diff:.3e} on {cell_hash} {q}")
        elif conv is None:
            conv_exact_match = False

        # Feature filter checks: submitted (v0.2.0) vs corrected TPMS (-0.5 voxel)
        feat_sub = certify.feature_check(spec, checker_n_max, certify.FEATURE_MIN_VOXELS)
        feat_corr_info = corrected_thinnest_feature(spec)
        feat_corr_vox = feat_corr_info["size"] * checker_n_max
        feat_corr_passed = bool(feat_corr_vox >= certify.FEATURE_MIN_VOXELS)

        cell_rows.append(dict(
            cell_hash=cell_hash,
            family=spec["family"],
            kind=spec["kind"],
            params=json.dumps(spec["params"], sort_keys=True),
            orig_claim_truth=t["claim_truth"],
            orig_cls=t["cls"],
            orig_static_passed=bool(t["static_passed"]),
            orig_bloch_passed=t["bloch_passed"],
            orig_passed=bool(t["passed"]),
            numerics_ok=bool(st.get("numerics_ok")),
            has_conv=bool(conv is not None),
            conv_recomp_exact=conv_exact_match,
            conv_recomp_max_diff=conv_max_diff,
            checker_used=",".join(map(str, used)),
            checker_n_min=used[0] if used else None,
            checker_n_mid=used[1] if len(used) >= 2 else None,
            checker_n_max=checker_n_max,
            n_rungs_tried=len(ladder_tried),
            could_climb_ladder=bool(checker_n_max is not None and checker_n_max < 96),
            ref_ns=",".join(map(str, ref_ns)),
            ref_n_max=ref_n_max,
            ref_phases=json.dumps(ref_phases, sort_keys=True),
            finest_ref_n_phases=ref_phases[ref_n_max],
            finest_ref_source=finest_ref_source,
            overlap_ns=",".join(map(str, overlap_ns)),
            extra_ref_ns=",".join(map(str, extra_ref_ns)),
            shared_finest=shared_finest,
            ref_stratum=ref_stratum,
            submitted_feature_size=round(feat_sub["size"], 6),
            submitted_feature_method=feat_sub["method"],
            submitted_feature_voxels_at_nmax=round(feat_sub["voxels"], 4),
            submitted_feature_passed=bool(feat_sub["passed"]),
            corrected_feature_size=round(feat_corr_info["size"], 6),
            corrected_feature_voxels_at_nmax=round(feat_corr_vox, 4),
            corrected_feature_passed=feat_corr_passed,
            has_three_res_gap=bool(
                (r3.get("bloch") or {}).get("convergence") is not None
                and certify.rescore_bloch(r3["bloch"], spec).get("convergence", {}).get("mode") == "three-resolution"
                and t["claims"].get("gap") is not None
                and certify.rescore_bloch(r3["bloch"], spec).get("convergence", {}).get("safe_interval") is not None
            ),
        ))

        # Property-triplet and claim-level reconciliation
        ns3 = used[-3:]
        for prop_key, (q, direction) in STATIC_PROPS.items():
            cl = t["claims"].get(prop_key)
            if cl is None or cl.get("bracket") is None:
                discrepancies.append(f"Missing claim/bracket for {cell_hash} {prop_key}")
                continue
            lo, hi = float(cl["bracket"][0]), float(cl["bracket"][1])
            qconv = conv[q] if conv else None
            if qconv and len(ns3) == 3:
                m = [float(x) for x in qconv["means"]]
                d12, d23 = m[1] - m[0], m[2] - m[1]
                r21 = ns3[2] / ns3[1]
                r32 = ns3[1] / ns3[0]
                b125, gci125_rule, gci125_p, gci125_s, gci125_fb, gci125_reason = gci125_band(ns3, m)
                b3, gci3_rule = gci3_band(ns3, m)
                p_chk = qconv.get("p")
                p_chk_used = min(float(p_chk), certify.STATIC_P_MAX) if p_chk is not None else None
                checker_bound = float(qconv["lower"]) if direction == "min" else float(qconv["upper"])
                gci3_bound = m[2] - b3 if direction == "min" else m[2] + b3
                gci125_bound = m[2] - b125 if direction == "min" else m[2] + b125
                toward_target = bool((d12 < 0 and d23 < 0) if direction == "min" else (d12 > 0 and d23 > 0))
                away_from_target = bool((d12 > 0 and d23 > 0) if direction == "min" else (d12 < 0 and d23 < 0))
                # Check if checker bound equals gci3_bound
                bound_diff = checker_bound - gci3_bound  # positive means checker is less conservative for min, more conservative for max
                # Conservative advantage of checker over gci3:
                # For min: checker accepts more if checker_bound > gci3_bound
                # For max: checker accepts more if checker_bound < gci3_bound
                checker_tighter_than_gci3 = (checker_bound > gci3_bound + 1e-12) if direction == "min" else (checker_bound < gci3_bound - 1e-12)
                checker_wider_than_gci3 = (checker_bound < gci3_bound - 1e-12) if direction == "min" else (checker_bound > gci3_bound + 1e-12)
            else:
                m = [float("nan")] * 3
                d12 = d23 = r21 = r32 = float("nan")
                b125 = b3 = float("inf")
                gci125_rule = "no stored means"
                gci3_rule = "no stored means"
                gci125_p = gci125_s = None
                gci125_fb = True
                gci125_reason = "no_stored_means"
                p_chk = p_chk_used = None
                checker_bound = gci3_bound = gci125_bound = float("nan")
                toward_target = away_from_target = False
                bound_diff = float("nan")
                checker_tighter_than_gci3 = checker_wider_than_gci3 = False

            triplet_rows.append(dict(
                cell_hash=cell_hash,
                family=spec["family"],
                kind=spec["kind"],
                params=json.dumps(spec["params"], sort_keys=True),
                property_key=prop_key,
                quantity=q,
                direction=direction,
                checker_used=",".join(map(str, used)),
                checker_n_max=checker_n_max,
                ref_ns=",".join(map(str, ref_ns)),
                ref_n_max=ref_n_max,
                ref_stratum=ref_stratum,
                ref_bracket_lo=lo,
                ref_bracket_hi=hi,
                ref_cands=json.dumps(cl["cands"], sort_keys=True),
                m1=m[0],
                m2=m[1],
                m3=m[2],
                d12=d12,
                d23=d23,
                r21=r21,
                r32=r32,
                phase_spread=float(qconv["phase_spread"]) if qconv else float("nan"),
                checker_mode=qconv["mode"] if qconv else "none",
                checker_converged=bool(qconv["converged"]) if qconv else False,
                checker_p=p_chk,
                checker_p_used=p_chk_used,
                checker_extrapolated=float(qconv["extrapolated"]) if qconv else float("nan"),
                checker_remaining=qconv["remaining"] if qconv else None,
                checker_lower=float(qconv["lower"]) if qconv else float("nan"),
                checker_upper=float(qconv["upper"]) if qconv else float("nan"),
                checker_bound=checker_bound,
                monotone_toward_target=toward_target,
                monotone_away_from_target=away_from_target,
                gci125_rule=gci125_rule,
                gci125_p=gci125_p,
                gci125_sign_s=gci125_s,
                gci125_fallback=gci125_fb,
                gci125_status=gci125_reason,
                gci125_band=b125,
                gci125_bound=gci125_bound,
                gci3_band=b3,
                gci3_bound=gci3_bound,
                checker_tighter_than_gci3=checker_tighter_than_gci3,
                checker_wider_than_gci3=checker_wider_than_gci3,
                submitted_feature_passed=bool(feat_sub["passed"]),
                corrected_feature_passed=feat_corr_passed,
            ))

            for d in DS:
                for tr in ("true", "false"):
                    if direction == "min":
                        tgt = lo * (1.0 - d) if tr == "true" else hi * (1.0 + d)
                    else:
                        tgt = hi * (1.0 + d) if tr == "true" else lo * (1.0 - d)

                    if conv:
                        chk_verdict = certify.static_verdict(conv, {prop_key: tgt}, bool(st.get("numerics_ok")))["targets"][prop_key]
                        chk_acc = (chk_verdict == "certified")
                        naive_acc = bool(m[2] >= tgt if direction == "min" else m[2] <= tgt)
                        gci125_acc = bool(m[2] - b125 >= tgt if direction == "min" else m[2] + b125 <= tgt)
                        gci3_acc = bool(m[2] - b3 >= tgt if direction == "min" else m[2] + b3 <= tgt)
                        drift_v, drift_flagged = drift_variant_static_verdict(conv, bool(st.get("numerics_ok")), prop_key, tgt)
                        drift_acc = (drift_v == "certified")
                    else:
                        chk_verdict = "undetermined"
                        chk_acc = naive_acc = gci125_acc = gci3_acc = drift_acc = False
                        drift_v, drift_flagged = "undetermined", False

                    # Revised feature-filter check (strictly separate from historical stored-rung submitted rule)
                    chk_acc_sub_feat = bool(chk_acc and feat_sub["passed"])
                    chk_acc_corr_feat = bool(chk_acc and feat_corr_passed)

                    # Cross-check against stored v13 and v20 records
                    k_lookup = (cell_hash, prop_key, round(float(d), 6), tr)
                    r13 = v13_static.get(k_lookup)
                    r20 = v20_static.get(k_lookup)
                    if r13 is None:
                        discrepancies.append(f"Missing v13 row {k_lookup}")
                    if r20 is None:
                        discrepancies.append(f"Missing v20 row {k_lookup}")

                    m_v13_chk = (r13 is not None and r13["checker"] == chk_verdict)
                    m_v13_naive = (r13 is not None and (bool(r13["naive_accept"]) if r13["naive_accept"] is not None else False) == naive_acc)
                    m_v20_chk = (r20 is not None and bool(r20["checker"]) == chk_acc)
                    m_v20_naive = (r20 is not None and bool(r20["naive"]) == naive_acc)
                    m_v20_g125 = (r20 is not None and bool(r20["gci125"]) == gci125_acc)
                    m_v20_g3 = (r20 is not None and bool(r20["gci3"]) == gci3_acc)
                    m_v20_rule = (r20 is not None and r20["gci125_rule"] == gci125_rule)

                    if not all((m_v13_chk, m_v13_naive, m_v20_chk, m_v20_naive, m_v20_g125, m_v20_g3, m_v20_rule)):
                        discrepancies.append(
                            f"Row mismatch {k_lookup}: v13=({m_v13_chk},{m_v13_naive}) v20=({m_v20_chk},{m_v20_naive},{m_v20_g125},{m_v20_g3},{m_v20_rule})"
                        )

                    claim_rows.append(dict(
                        cell_hash=cell_hash,
                        family=spec["family"],
                        kind=spec["kind"],
                        params=json.dumps(spec["params"], sort_keys=True),
                        property_key=prop_key,
                        quantity=q,
                        direction=direction,
                        offset_d=d,
                        truth=tr,
                        target=tgt,
                        ref_bracket_lo=lo,
                        ref_bracket_hi=hi,
                        checker_used=",".join(map(str, used)),
                        checker_n_max=checker_n_max,
                        ref_ns=",".join(map(str, ref_ns)),
                        ref_n_max=ref_n_max,
                        ref_stratum=ref_stratum,
                        checker_mode=qconv["mode"] if qconv else "none",
                        checker_converged=bool(qconv["converged"]) if qconv else False,
                        checker_p=p_chk,
                        checker_verdict=chk_verdict,
                        checker_accept=chk_acc,
                        naive_accept=naive_acc,
                        gci125_accept=gci125_acc,
                        gci125_rule=gci125_rule,
                        gci125_fallback=gci125_fb,
                        gci125_p=gci125_p,
                        gci125_status=gci125_reason,
                        gci3_accept=gci3_acc,
                        submitted_feature_passed=bool(feat_sub["passed"]),
                        revised_drift_rule_verdict=drift_v,
                        revised_drift_rule_accept=drift_acc,
                        revised_drift_flagged=drift_flagged,
                        revised_corrected_feature_passed=feat_corr_passed,
                        revised_corrected_feature_accept=chk_acc_corr_feat,
                        exact_match_v13_v20=all((m_v13_chk, m_v13_naive, m_v20_chk, m_v20_naive, m_v20_g125, m_v20_g3, m_v20_rule)),
                    ))

    # Reconcile gap near-threshold rows (from v13 and v20)
    gap_rows = []
    v13_gap_idx = collections.Counter(
        (r["cell"], round(float(r["d"]), 6), r["truth"], r["checker"] == "certified", bool(r["naive_accept"]))
        for r in v13_gap
    )
    v20_gap_idx = collections.Counter(
        (r["cell"], round(float(r["d"]), 6), r["truth"], bool(r["checker"]), bool(r["naive"]))
        for r in v20_gap
    )
    if v13_gap_idx != v20_gap_idx:
        discrepancies.append("v13 and v20 gap rows differ!")
    for r in v20_gap:
        gap_rows.append(dict(
            cell_hash=r["cell"],
            offset_d=r["d"],
            truth=r["truth"],
            checker_accept=bool(r["checker"]),
            naive_accept=bool(r["naive"]),
            gci125_accept=bool(r["gci125"]),
            gci3_accept=bool(r["gci3"]),
        ))

    # Aggregate summaries
    def tally(rows_subset: list[dict]) -> dict:
        out = dict(
            n_claims=len(rows_subset),
            n_cells=len({r["cell_hash"] for r in rows_subset}),
            n_true=sum(r["truth"] == "true" for r in rows_subset),
            n_false=sum(r["truth"] == "false" for r in rows_subset),
            gci125_fallback_total=sum(r["gci125_fallback"] for r in rows_subset),
            gci125_fallback_true=sum(r["gci125_fallback"] and r["truth"] == "true" for r in rows_subset),
            gci125_fallback_false=sum(r["gci125_fallback"] and r["truth"] == "false" for r in rows_subset),
            gci125_observed_total=sum(not r["gci125_fallback"] for r in rows_subset),
        )
        for name, col in (
            ("checker", "checker_accept"),
            ("naive", "naive_accept"),
            ("gci125", "gci125_accept"),
            ("gci3", "gci3_accept"),
            ("revised_drift_rule", "revised_drift_rule_accept"),
            ("revised_corrected_feature", "revised_corrected_feature_accept"),
        ):
            out[name] = dict(
                false_accepted=sum(r["truth"] == "false" and r[col] for r in rows_subset),
                true_accepted=sum(r["truth"] == "true" and r[col] for r in rows_subset),
                by_d={
                    str(d): dict(
                        false_n=sum(r["truth"] == "false" and r["offset_d"] == d for r in rows_subset),
                        false_accepted=sum(r["truth"] == "false" and r["offset_d"] == d and r[col] for r in rows_subset),
                        true_n=sum(r["truth"] == "true" and r["offset_d"] == d for r in rows_subset),
                        true_accepted=sum(r["truth"] == "true" and r["offset_d"] == d and r[col] for r in rows_subset),
                    )
                    for d in DS
                },
                by_property={
                    k: dict(
                        false_n=sum(r["truth"] == "false" and r["property_key"] == k for r in rows_subset),
                        false_accepted=sum(r["truth"] == "false" and r["property_key"] == k and r[col] for r in rows_subset),
                        true_n=sum(r["truth"] == "true" and r["property_key"] == k for r in rows_subset),
                        true_accepted=sum(r["truth"] == "true" and r["property_key"] == k and r[col] for r in rows_subset),
                    )
                    for k in sorted(STATIC_PROPS)
                },
                by_family={
                    fam: dict(
                        n_cells=len({r["cell_hash"] for r in rows_subset if r["family"] == fam}),
                        false_n=sum(r["truth"] == "false" and r["family"] == fam for r in rows_subset),
                        false_accepted=sum(r["truth"] == "false" and r["family"] == fam and r[col] for r in rows_subset),
                        true_n=sum(r["truth"] == "true" and r["family"] == fam for r in rows_subset),
                        true_accepted=sum(r["truth"] == "true" and r["family"] == fam and r[col] for r in rows_subset),
                    )
                    for fam in sorted({r["family"] for r in rows_subset})
                },
            )
        return out

    # Analyze checker vs gci3 differences on true claims
    chk_yes_gci3_no = [r for r in claim_rows if r["truth"] == "true" and r["checker_accept"] and not r["gci3_accept"]]
    chk_no_gci3_yes = [r for r in claim_rows if r["truth"] == "true" and not r["checker_accept"] and r["gci3_accept"]]
    gci125_false_cases = [r for r in claim_rows if r["truth"] == "false" and r["gci125_accept"]]
    naive_false_cases = [r for r in claim_rows if r["truth"] == "false" and r["naive_accept"]]

    # Check static 50-cell overall classification counts (Section 5.1 paragraph 3)
    cls_counts = dict(collections.Counter(r["cls"] for r in class_v3))
    claim_truth_counts = dict(collections.Counter(r["claim_truth"] for r in class_v3))
    total_orig_claims = sum(len(r["claims"]) for r in class_v3)
    false_gap_orig = sum(1 for r in class_v3 if (r["claims"].get("gap") or {}).get("truth") == "false")

    # Check checker verdict breakdown on 1,500 claims (certified / refuted / undetermined)
    checker_3way = dict(collections.Counter(f"{r['truth']}/{r['checker_verdict']}" for r in claim_rows))
    checker_3way_finer = dict(collections.Counter(
        f"{r['truth']}/{r['checker_verdict']}" for r in claim_rows if r["ref_stratum"] == "strictly_finer"
    ))
    checker_3way_shared = dict(collections.Counter(
        f"{r['truth']}/{r['checker_verdict']}" for r in claim_rows if r["ref_stratum"] == "shared_finest"
    ))

    # Feature filter breakdown across 50 cells
    sub_feat_fail_cells = [c for c in cell_rows if not c["submitted_feature_passed"]]
    corr_feat_fail_cells = [c for c in cell_rows if not c["corrected_feature_passed"]]

    # Checker rung & reference ladder breakdown
    rung_vs_ref = dict(collections.Counter(
        f"checker=[{c['checker_used']}] | ref=[{c['ref_ns']}] | {c['ref_stratum']} | fin_ph={c['finest_ref_n_phases']} ({c['finest_ref_source']})"
        for c in cell_rows
    ))
    stratum_by_family = dict(collections.Counter((c["family"], c["ref_stratum"]) for c in cell_rows))
    stratum_by_family_str = {f"{k[0]}/{k[1]}": v for k, v in sorted(stratum_by_family.items())}

    # Fallback breakdown at triplet (150) and claim (1,500) levels
    fb_triplets = [t for t in triplet_rows if t["gci125_fallback"]]
    fb_by_status_triplets = dict(collections.Counter(t["gci125_status"] for t in triplet_rows))
    fb_by_status_claims = dict(collections.Counter(r["gci125_status"] for r in claim_rows))
    fb_by_checker_mode_triplets = dict(collections.Counter(
        (t["gci125_rule"], t["checker_mode"]) for t in triplet_rows
    ))
    fb_by_checker_mode_str = {f"{k[0]} | checker={k[1]}": v for k, v in sorted(fb_by_checker_mode_triplets.items())}

    # Drift-rule V22 cross-check
    drift_cnt = collections.Counter((r["truth"], r["checker_verdict"], r["revised_drift_rule_verdict"]) for r in claim_rows)
    drift_cnt_str = {f"{k[0]}: {k[1]} -> {k[2]}": v for k, v in sorted(drift_cnt.items())}
    v22_drift_1500 = v22["static_drift_rule"]["near_threshold_1500"]
    if drift_cnt_str != v22_drift_1500:
        discrepancies.append(f"V22 drift_1500 mismatch: recomp={drift_cnt_str} vs v22={v22_drift_1500}")

    summary = dict(
        exercise_label="Stored-rung static comparison (not a full live checker replay; stored convergence bounds from each cell's original certificate rung are re-evaluated against shifted thresholds without climbing to finer rungs).",
        reconciliation_status="CLEAN" if not discrepancies else "DISCREPANCIES_FOUND",
        n_discrepancies=len(discrepancies),
        discrepancies=discrepancies,
        unmatched_rerun_files=unmatched_rerun,
        cells=dict(
            total=len(cell_rows),
            shared_finest=sum(c["shared_finest"] for c in cell_rows),
            strictly_finer=sum(not c["shared_finest"] for c in cell_rows),
            by_family=dict(collections.Counter(c["family"] for c in cell_rows)),
            by_kind=dict(collections.Counter(c["kind"] for c in cell_rows)),
            stratum_by_family=stratum_by_family_str,
            checker_used_counts=dict(collections.Counter(c["checker_used"] for c in cell_rows)),
            could_climb_ladder=sum(c["could_climb_ladder"] for c in cell_rows),
            all_numerics_ok=all(c["numerics_ok"] for c in cell_rows),
            all_has_conv=all(c["has_conv"] for c in cell_rows),
            all_conv_recomp_exact=all(c["conv_recomp_exact"] for c in cell_rows),
            max_conv_recomp_diff=max(c["conv_recomp_max_diff"] for c in cell_rows),
            rung_vs_ref=rung_vs_ref,
        ),
        original_50cell_classification=dict(
            n_cells=len(class_v3),
            total_claims=total_orig_claims,
            false_gap_claims=false_gap_orig,
            claim_truth_counts=claim_truth_counts,
            cls_counts=cls_counts,
        ),
        feature_filter_scope=dict(
            v13_v20_invoked_feature_check=False,
            note="v13_near_threshold.py and v20_gci_baseline.py called amm.certify.static_verdict directly on stored convergence blocks without calling feature_check, because all 50 cells passed the submitted 3-voxel rule at their stored checker finest resolution.",
            submitted_min_voxels_observed=min(c["submitted_feature_voxels_at_nmax"] for c in cell_rows),
            submitted_fail_count=len(sub_feat_fail_cells),
            submitted_fail_cells=[c["cell_hash"] for c in sub_feat_fail_cells],
            corrected_tpms_min_voxels_observed=min(c["corrected_feature_voxels_at_nmax"] for c in cell_rows),
            corrected_tpms_fail_count=len(corr_feat_fail_cells),
            corrected_tpms_fail_cells=[
                dict(
                    cell_hash=c["cell_hash"],
                    kind=c["kind"],
                    params=c["params"],
                    checker_n_max=c["checker_n_max"],
                    submitted_size=c["submitted_feature_size"],
                    submitted_voxels=c["submitted_feature_voxels_at_nmax"],
                    corrected_size=c["corrected_feature_size"],
                    corrected_voxels=c["corrected_feature_voxels_at_nmax"],
                )
                for c in corr_feat_fail_cells
            ],
        ),
        static_all_1500=tally(claim_rows),
        static_strictly_finer_630=tally([r for r in claim_rows if r["ref_stratum"] == "strictly_finer"]),
        static_shared_finest_870=tally([r for r in claim_rows if r["ref_stratum"] == "shared_finest"]),
        checker_three_way=dict(
            all_1500=checker_3way,
            strictly_finer_630=checker_3way_finer,
            shared_finest_870=checker_3way_shared,
        ),
        gci125_fallback_detail=dict(
            n_triplets_total=len(triplet_rows),
            n_triplets_fallback=len(fb_triplets),
            n_claims_fallback=sum(r["gci125_fallback"] for r in claim_rows),
            n_claims_fallback_strictly_finer=sum(r["gci125_fallback"] and r["ref_stratum"] == "strictly_finer" for r in claim_rows),
            n_claims_fallback_shared_finest=sum(r["gci125_fallback"] and r["ref_stratum"] == "shared_finest" for r in claim_rows),
            by_status_triplets=fb_by_status_triplets,
            by_status_claims=fb_by_status_claims,
            by_checker_mode_triplets=fb_by_checker_mode_str,
            fallback_triplets=[
                dict(
                    cell_hash=t["cell_hash"],
                    kind=t["kind"],
                    params=t["params"],
                    property_key=t["property_key"],
                    checker_used=t["checker_used"],
                    ref_stratum=t["ref_stratum"],
                    checker_mode=t["checker_mode"],
                    checker_p=t["checker_p"],
                    gci125_status=t["gci125_status"],
                    gci125_sign_s=t["gci125_sign_s"],
                )
                for t in fb_triplets
            ],
        ),
        checker_vs_gci3_true_diffs=dict(
            checker_yes_gci3_no_count=len(chk_yes_gci3_no),
            checker_yes_gci3_no_by_mode=dict(collections.Counter(r["checker_mode"] for r in chk_yes_gci3_no)),
            checker_yes_gci3_no_by_stratum=dict(collections.Counter(r["ref_stratum"] for r in chk_yes_gci3_no)),
            checker_yes_gci3_no_non_noise_rows=[
                dict(
                    cell_hash=r["cell_hash"], kind=r["kind"], property_key=r["property_key"],
                    offset_d=r["offset_d"], checker_mode=r["checker_mode"], checker_p=r["checker_p"],
                    ref_stratum=r["ref_stratum"],
                )
                for r in chk_yes_gci3_no if r["checker_mode"] != "noise"
            ],
            checker_no_gci3_yes_count=len(chk_no_gci3_yes),
            checker_no_gci3_yes_by_mode=dict(collections.Counter(r["checker_mode"] for r in chk_no_gci3_yes)),
            checker_no_gci3_yes_by_stratum=dict(collections.Counter(r["ref_stratum"] for r in chk_no_gci3_yes)),
            checker_no_gci3_yes_rows=[
                dict(
                    cell_hash=r["cell_hash"], kind=r["kind"], property_key=r["property_key"],
                    offset_d=r["offset_d"], checker_mode=r["checker_mode"], checker_p=r["checker_p"],
                    ref_stratum=r["ref_stratum"],
                )
                for r in chk_no_gci3_yes
            ],
        ),
        gci125_false_acceptances=[
            dict(
                cell_hash=r["cell_hash"], family=r["family"], kind=r["kind"], params=r["params"],
                property_key=r["property_key"], offset_d=r["offset_d"], ref_stratum=r["ref_stratum"],
                checker_used=r["checker_used"], ref_ns=r["ref_ns"],
                gci125_p=r["gci125_p"], gci125_status=r["gci125_status"],
                checker_mode=r["checker_mode"], checker_p=r["checker_p"],
            )
            for r in gci125_false_cases
        ],
        naive_false_acceptances_summary=dict(
            total=len(naive_false_cases),
            by_stratum=dict(collections.Counter(r["ref_stratum"] for r in naive_false_cases)),
            by_property=dict(collections.Counter(r["property_key"] for r in naive_false_cases)),
            by_d=dict(collections.Counter(str(r["offset_d"]) for r in naive_false_cases)),
            by_stratum_and_d=dict(collections.Counter(f"{r['ref_stratum']}|d={r['offset_d']}" for r in naive_false_cases)),
            by_stratum_and_property=dict(collections.Counter(f"{r['ref_stratum']}|{r['property_key']}" for r in naive_false_cases)),
        ),
        revised_rules_separate=dict(
            v22_static_drift_rule_1500=drift_cnt_str,
            v22_static_drift_rule_strictly_finer=dict(collections.Counter(
                f"{r['truth']}: {r['checker_verdict']} -> {r['revised_drift_rule_verdict']}"
                for r in claim_rows if r["ref_stratum"] == "strictly_finer"
            )),
            v22_static_drift_rule_shared_finest=dict(collections.Counter(
                f"{r['truth']}: {r['checker_verdict']} -> {r['revised_drift_rule_verdict']}"
                for r in claim_rows if r["ref_stratum"] == "shared_finest"
            )),
        ),
        gap_near_threshold_73=dict(
            n_claims=len(gap_rows),
            n_cells=len({r["cell_hash"] for r in gap_rows}),
            cells=sorted({r["cell_hash"] for r in gap_rows}),
            n_true=sum(r["truth"] == "true" for r in gap_rows),
            n_false=sum(r["truth"] == "false" for r in gap_rows),
            checker_false=sum(r["truth"] == "false" and r["checker_accept"] for r in gap_rows),
            checker_true=sum(r["truth"] == "true" and r["checker_accept"] for r in gap_rows),
            naive_false=sum(r["truth"] == "false" and r["naive_accept"] for r in gap_rows),
            naive_true=sum(r["truth"] == "true" and r["naive_accept"] for r in gap_rows),
            gci125_false=sum(r["truth"] == "false" and r["gci125_accept"] for r in gap_rows),
            gci125_true=sum(r["truth"] == "true" and r["gci125_accept"] for r in gap_rows),
            gci3_false=sum(r["truth"] == "false" and r["gci3_accept"] for r in gap_rows),
            gci3_true=sum(r["truth"] == "true" and r["gci3_accept"] for r in gap_rows),
        ),
    )

    write_csv(OUT / "cell_ledger.csv", cell_rows)
    write_csv(OUT / "triplet_ledger.csv", triplet_rows)
    write_csv(OUT / "static_claims_ledger.csv", claim_rows)
    write_csv(OUT / "gap_claims_ledger.csv", gap_rows)
    (OUT / "reconciliation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== RECONCILIATION STATUS:", summary["reconciliation_status"], f"(discrepancies={summary['n_discrepancies']}) ===")
    if discrepancies:
        for d in discrepancies[:20]:
            print("  DISCREPANCY:", d)
    print(json.dumps({
        "cells": summary["cells"],
        "feature_filter_scope": summary["feature_filter_scope"],
        "all_1500": {k: (v["false_accepted"], v["true_accepted"]) for k, v in summary["static_all_1500"].items() if isinstance(v, dict) and "false_accepted" in v},
        "finer_630": {k: (v["false_accepted"], v["true_accepted"]) for k, v in summary["static_strictly_finer_630"].items() if isinstance(v, dict) and "false_accepted" in v},
        "shared_870": {k: (v["false_accepted"], v["true_accepted"]) for k, v in summary["static_shared_finest_870"].items() if isinstance(v, dict) and "false_accepted" in v},
        "fallback_claims": summary["gci125_fallback_detail"]["n_claims_fallback"],
        "checker_vs_gci3": {
            "chk_yes_gci3_no": summary["checker_vs_gci3_true_diffs"]["checker_yes_gci3_no_count"],
            "chk_no_gci3_yes": summary["checker_vs_gci3_true_diffs"]["checker_no_gci3_yes_count"],
        },
        "gap_73": summary["gap_near_threshold_73"],
    }, indent=2))


if __name__ == "__main__":
    main()
