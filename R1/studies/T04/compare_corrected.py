"""Run-local corrected copy of scripts/verify/dolfinx/compare.py for Task T04.

Reads ONLY from the read-only historical archive under results/verification/dolfinx/
and writes all corrected outputs strictly under work/tasks/T04/corrected_summary/.
Never modifies parent-repository files and does not generate figures (T04 is not a figure task).

Key corrections relative to scripts/verify/dolfinx/compare.py:
1. Residual aggregation loops over `alln` (all available Q2 levels, including added n=30
   box and any available n=40 shared-voxel levels) rather than `lv` alone.
   Historical `lv`-only maxima are retained separately for transparent diff comparison.
2. Per-level Q2 residual summaries distinguish all non-rigid modes (|lam| > 1e-9),
   acoustic modes (bands 1-3), optical modes (bands >= 4), bounding bands (nb, nb+1),
   and actual historical extrema (both level-wide and on the reference k-set).
3. Q1 identity gate reconciliation distinguishes frequency agreement (<= 1e-6) from the
   pre-registered residual criterion (<= 1e-8 on both sides) and records the literal
   pre-registered gate verdict ("weak").
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

# Read-only historical archive (never written to)
REPO_ROOT = Path(__file__).resolve().parents[5]
SRC_DIR = REPO_ROOT / "results" / "verification" / "dolfinx"
INP, RAW, AMM = SRC_DIR / "inputs", SRC_DIR / "raw", SRC_DIR / "amm"

# Run-local output directory
OUT_DIR = Path(__file__).resolve().parent / "corrected_summary"

ORDER = [
    "cb_c0.6_w0.2_nu0.342",
    "cb_c0.8_w0.3_nu0.3",
    "cb_c0.5_w0.2_nu0.3",
    "cb_c0.6_w0.3_nu0.3",
    "cb_c0.7_w0.3_nu0.3",
    "tpms_schwarzp_d0.25_nu0.3",
    "strut_bcc_R0.27_r0.06_nu0.342",
    "thin_sl_c0.402_w0.061_nu0.3",
]


def load(p: Path):
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def kin(k, ks) -> bool:
    return any(np.allclose(k, q, atol=1e-9) for q in ks)


def edges(recs, nb: int, ks=None):
    rr = [r for r in recs if ks is None or kin(r["k"], ks)]
    if not rr:
        return None, None, None, None
    lo = max(rr, key=lambda r: r["f"][nb - 1])
    hi = min(rr, key=lambda r: r["f"][nb])
    return lo["f"][nb - 1], hi["f"][nb], lo["k"], hi["k"]


def extrapolate(h, E):
    """Protocol: order fit through three levels (p clipped to [0.5, 4]) if monotone with shrinking steps."""
    from scipy.optimize import brentq

    d12, d23 = E[1] - E[0], E[2] - E[1]
    if d12 != 0 and d23 != 0 and d12 * d23 > 0 and abs(d23) < abs(d12):
        g = lambda p: (h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p) - d23 / d12
        try:
            p = brentq(g, 0.05, 12.0)
        except ValueError:
            p = None
        pu = None if p is None else float(np.clip(p, 0.5, 4.0))
        if pu is not None:
            r = h[2] ** pu / (h[1] ** pu - h[2] ** pu)
            return dict(
                mode="order-fit",
                p=p,
                p_used=pu,
                ext=E[2] + d23 * r,
                u=max(abs(d23) * r, 1e-4 * abs(E[2])),
                seq=E,
                h=h,
            )
    return dict(
        mode="non-monotone",
        p=None,
        p_used=None,
        ext=E[2],
        u=max(abs(d12), abs(d23), 1e-4 * abs(E[2])),
        seq=E,
        h=h,
    )


def classify_lo(s, ext, u) -> str:
    return "sound" if s >= ext + 2 * u else ("marginal" if s >= ext - 2 * u else "unsound")


def classify_hi(s, ext, u) -> str:
    return "sound" if s <= ext - 2 * u else ("marginal" if s <= ext + 2 * u else "unsound")


def nu_of(c) -> float:
    return c["nu"]


def identity(case: str, nb: int):
    dfx = load(RAW / case / "q1id_n20.json")
    am = load(AMM / f"{case}_id_n20_ks_id.json")
    if not dfx or not am:
        return None
    worst, strict, rigid, rows = 0.0, 0.0, 0.0, []
    seen_k = set()
    for r in dfx["records"]:
        a = next((q for q in am["records"] if np.allclose(q["k"], r["k"], atol=1e-9)), None)
        if a is None:
            continue
        kkey = tuple(np.round(r["k"], 9))
        is_dup = kkey in seen_k
        seen_k.add(kkey)
        fd, fa = np.array(r["f"][: nb + 4]), np.array(a["f"][: nb + 4])
        err_all = np.abs(fd - fa) / np.maximum(fa, 0.01)
        nz = np.abs(np.array(a["lam"][: nb + 4])) > 1e-9
        err = err_all[nz] if nz.any() else np.zeros(1)
        strict = max(strict, float(err_all.max()))
        rigid = max(rigid, float(np.abs(fd[~nz]).max(initial=0.0)), float(np.abs(fa[~nz]).max(initial=0.0)))
        rows.append(
            dict(
                k_over_pi=(np.array(r["k"]) / np.pi).round(4).tolist(),
                is_duplicate_k=is_dup,
                max_rel=float(err.max()),
                res_dfx=float(np.max(np.array(r["rel_res"][: nb + 4])[nz])) if nz.any() else 0.0,
                res_amm=float(np.max(np.array(a["rel_res"][: nb + 4])[nz])) if nz.any() else 0.0,
                iters_dfx=int(r["iters_or_nconv"]),
                iters_amm=int(a["iters"]),
            )
        )
        worst = max(worst, float(err.max()))
    freq_ok = bool(rows) and worst <= 1e-6
    res_ok = all(r["res_dfx"] <= 1e-8 and r["res_amm"] <= 1e-8 for r in rows)
    protocol_ok = bool(freq_ok and res_ok)
    res_max = dict(dfx=max(r["res_dfx"] for r in rows), amm=max(r["res_amm"] for r in rows)) if rows else None
    return dict(
        n=20,
        k_points=len(rows),
        unique_k_points=len(seen_k),
        max_rel_diff=worst,
        passed=freq_ok,  # original compare.py field (frequency-only)
        freq_passed=freq_ok,
        residuals_le_1e8=res_ok,
        protocol_passed=protocol_ok,
        rows=rows,
        strict_letter_max_rel_incl_rigid=strict,
        rigid_mode_max_f=rigid,
        residual_max=res_max,
        ndof_dfx=dfx["records"][0]["ndof"],
        ndof_amm=am["ndof"],
    )


def level_residual_summary(recs, nb: int, ks_ref=None):
    """Deduplicated per-level residual summary separating modal groups and extrema."""
    uniq = []
    seen = set()
    for r in recs:
        kkey = tuple(np.round(r["k"], 9))
        if kkey not in seen:
            seen.add(kkey)
            uniq.append(r)

    max_nr = max(
        float(np.array(r["rel_res"])[np.abs(np.array(r["lam"])) > 1e-9].max(initial=0.0))
        for r in uniq
    )
    max_ac = max(
        float(np.array(r["rel_res"][:3])[np.abs(np.array(r["lam"][:3])) > 1e-9].max(initial=0.0))
        for r in uniq
    )
    max_op = max(
        float(np.array(r["rel_res"][3:])[np.abs(np.array(r["lam"][3:])) > 1e-9].max(initial=0.0))
        for r in uniq
    )
    max_ed = max(max(float(r["rel_res"][nb - 1]), float(r["rel_res"][nb])) for r in uniq)

    lo_lvl = max(uniq, key=lambda r: r["f"][nb - 1])
    hi_lvl = min(uniq, key=lambda r: r["f"][nb])
    ext = dict(
        level_lo_res=float(lo_lvl["rel_res"][nb - 1]),
        level_lo_f=float(lo_lvl["f"][nb - 1]),
        level_lo_k_over_pi=(np.array(lo_lvl["k"]) / np.pi).round(6).tolist(),
        level_hi_res=float(hi_lvl["rel_res"][nb]),
        level_hi_f=float(hi_lvl["f"][nb]),
        level_hi_k_over_pi=(np.array(hi_lvl["k"]) / np.pi).round(6).tolist(),
    )
    if ks_ref is not None:
        rr = [r for r in uniq if kin(r["k"], ks_ref)]
        if rr:
            lo_r = max(rr, key=lambda r: r["f"][nb - 1])
            hi_r = min(rr, key=lambda r: r["f"][nb])
            ext["ref_kset_lo_res"] = float(lo_r["rel_res"][nb - 1])
            ext["ref_kset_lo_f"] = float(lo_r["f"][nb - 1])
            ext["ref_kset_lo_k_over_pi"] = (np.array(lo_r["k"]) / np.pi).round(6).tolist()
            ext["ref_kset_hi_res"] = float(hi_r["rel_res"][nb])
            ext["ref_kset_hi_f"] = float(hi_r["f"][nb])
            ext["ref_kset_hi_k_over_pi"] = (np.array(hi_r["k"]) / np.pi).round(6).tolist()

    return dict(
        n_records=len(recs),
        n_unique_k=len(uniq),
        max_rel_res_nonrigid=max_nr,
        max_rel_res_acoustic=max_ac,
        max_rel_res_optical=max_op,
        max_rel_res_bounding_bands=max_ed,
        max_rel_res_level_extrema=max(ext["level_lo_res"], ext["level_hi_res"]),
        extrema=ext,
    )


def analyse(case: str):
    c = load(INP / f"{case}.json")
    nb = c["below_band"]
    exact = c["geometry"] is not None
    lv = [10, 15, 20] if exact else [16, 20, 30]
    n4 = 30 if exact else 40
    L = {n: load(RAW / case / f"q2_n{n}.json") for n in lv + [n4]}
    if any(L[n] is None for n in lv):
        return None
    S_amm = c["ks"]["path"] + c["ks"]["interior"] + c["ks"]["adversarial"]

    def reference(levels, hdef="nominal"):
        ks = [r["k"] for r in L[levels[-1]]["records"]]
        h = [1.0 / n if hdef == "nominal" else L[n]["mesh"]["h_max"] for n in levels]
        E = {n: edges(L[n]["records"], nb, ks) for n in levels}
        return (
            extrapolate(h, [E[n][0] for n in levels]),
            extrapolate(h, [E[n][1] for n in levels]),
            E,
            h,
        )

    used = [lv[1], lv[2], n4] if L[n4] is not None else lv
    ref_lo, ref_hi, E, h = reference(used)
    c_lo3, c_hi3, _, _ = reference(lv)
    hm_lo, hm_hi, _, _ = reference(used, "hmax")
    s_lo, s_hi = c["amm"]["safe_interval"]
    f_lo, f_hi = c["claim"]
    v_lo = classify_lo(s_lo, ref_lo["ext"], ref_lo["u"])
    v_hi = classify_hi(s_hi, ref_hi["ext"], ref_hi["u"])
    fin_lo, fin_hi = E[used[-1]][0], E[used[-1]][1]
    alln = [n for n in lv + [n4] if L[n] is not None]

    if L[n4] is not None:
        n4_status = f"available (n={n4}, historically omitted by compare.py residual loop)"
    elif exact:
        n4_status = f"unavailable (n={n4} OOM killed at 40 GB container limit)"
    else:
        n4_status = f"unavailable (n={n4} never run for shared-voxel fcm)"

    ks_ref = [r["k"] for r in L[used[-1]]["records"]]

    out = dict(
        case=case,
        role=c["role"],
        spec=c["spec"],
        nu=nu_of(c),
        below_band=nb,
        model="exact" if exact else "fcm",
        levels=alln,
        levels_lv=lv,
        n4_expected=n4,
        n4_available=L[n4] is not None,
        n4_status=n4_status,
        levels_reference=used,
        h_reference=h,
        claim=c["claim"],
        amm_safe=[s_lo, s_hi],
        amm_edges=c["amm"]["edges"],
        amm_phase_edges=c["amm"]["phase_edges"],
        dolfinx_edges={
            str(n): dict(
                lo=edges(L[n]["records"], nb)[0],
                hi=edges(L[n]["records"], nb)[1],
                k_lo_over_pi=(np.array(edges(L[n]["records"], nb)[2]) / np.pi).round(4).tolist(),
                k_hi_over_pi=(np.array(edges(L[n]["records"], nb)[3]) / np.pi).round(4).tolist(),
                ndof=max(r["ndof"] for r in L[n]["records"]),
                n_k=len(L[n]["records"]),
                h_max=L[n]["mesh"]["h_max"],
            )
            for n in alln
        },
        ref_lo=ref_lo,
        ref_hi=ref_hi,
        verdict_lo=v_lo,
        verdict_hi=v_hi,
        hmax_reference=dict(
            ref_lo=hm_lo,
            ref_hi=hm_hi,
            verdict_lo=classify_lo(s_lo, hm_lo["ext"], hm_lo["u"]),
            verdict_hi=classify_hi(s_hi, hm_hi["ext"], hm_hi["u"]),
        ),
        coarse_reference=dict(
            levels=lv,
            ref_lo=c_lo3,
            ref_hi=c_hi3,
            verdict_lo=classify_lo(s_lo, c_lo3["ext"], c_lo3["u"]),
            verdict_hi=classify_hi(s_hi, c_hi3["ext"], c_hi3["u"]),
        ),
    )

    pk = {}
    for side, band, pick in (("lo", nb - 1, max), ("hi", nb, min)):
        exts = []
        for k in ks_ref:
            seq = [next(q["f"][band] for q in L[n]["records"] if np.allclose(q["k"], k, atol=1e-9)) for n in used]
            e = extrapolate(h, seq)
            exts.append((e["ext"], e["u"], (np.array(k) / np.pi).round(4).tolist(), e["p"]))
        best = pick(exts, key=lambda t: t[0])
        pk[side] = dict(ext=best[0], u=best[1], k_over_pi=best[2], p=best[3])
    pk["verdict_lo"] = classify_lo(s_lo, pk["lo"]["ext"], pk["lo"]["u"])
    pk["verdict_hi"] = classify_hi(s_hi, pk["hi"]["ext"], pk["hi"]["u"])
    out["per_k_reference"] = pk

    ub = {}
    for n in alln:
        for r in L[n]["records"]:
            key = tuple(np.round(r["k"], 9))
            lo_v, hi_v = r["f"][nb - 1], r["f"][nb]
            o = ub.get(key, (np.inf, np.inf))
            ub[key] = (min(o[0], lo_v), min(o[1], hi_v))
    ub_lo = max(v[0] for v in ub.values())
    ub_hi = min(v[1] for v in ub.values())
    out["upper_bounds_over_sampled_k"] = dict(lo=ub_lo, hi=ub_hi, n_k=len(ub))
    if exact:
        out["rigorous_lo_sound_at_sampled_k"] = bool(s_lo >= ub_lo)
        out["rigorous_hi_unsound"] = bool(s_hi > ub_hi)
    out["claim_inside_reference"] = bool(
        f_lo >= ref_lo["ext"] + 2 * ref_lo["u"] and f_hi <= ref_hi["ext"] - 2 * ref_hi["u"]
    )
    out["claim_inside_finest_gap"] = bool(f_lo > fin_lo and f_hi < fin_hi)
    gw = ref_hi["ext"] - ref_lo["ext"]
    out["conservatism"] = dict(
        c_lo=s_lo - ref_lo["ext"],
        c_hi=ref_hi["ext"] - s_hi,
        gap_ref=gw,
        gap_not_certified=1 - (s_hi - s_lo) / gw if gw > 0 else None,
        margin_over_2u_lo=(s_lo - ref_lo["ext"]) / (2 * ref_lo["u"]),
        margin_over_2u_hi=(ref_hi["ext"] - s_hi) / (2 * ref_hi["u"]),
    )
    out["amm_raw_vs_ref"] = {
        n: dict(lo_rel=(v[0] - ref_lo["ext"]) / ref_lo["ext"], hi_rel=(v[1] - ref_hi["ext"]) / ref_hi["ext"])
        for n, v in c["amm"]["edges"].items()
    }

    cov = {}
    for n in lv[:2]:
        ea = edges(L[n]["records"], nb, S_amm)
        ed = edges(L[n]["records"], nb, None)
        cov[str(n)] = dict(
            lo_Samm=ea[0],
            lo_all=ed[0],
            hi_Samm=ea[1],
            hi_all=ed[1],
            d_lo=ed[0] - ea[0],
            d_hi=ed[1] - ea[1],
            k_lo_all_over_pi=(np.array(ed[2]) / np.pi).round(4).tolist(),
            k_hi_all_over_pi=(np.array(ed[3]) / np.pi).round(4).tolist(),
        )
    srch = load(RAW / case / "search.json")
    if srch:
        cov["search_n10"] = dict(
            dense_edges=srch["dense_edges"],
            best_lo=srch["search"]["lo"]["best"],
            best_hi=srch["search"]["hi"]["best"],
            k_lo_over_pi=(np.array(srch["search"]["lo"]["best_k"]) / np.pi).round(4).tolist(),
            k_hi_over_pi=(np.array(srch["search"]["hi"]["best_k"]) / np.pi).round(4).tolist(),
            n_solves=len(srch["records"]),
        )
    am_cov = {}
    for n in (20, 30):
        a = load(AMM / f"{case}_cert_n{n}_ks_dfx.json")
        if a:
            lo = max(r["f"][nb - 1] for r in a["records"])
            hi = min(r["f"][nb] for r in a["records"])
            ce = c["amm"]["edges"][str(n)]
            am_cov[str(n)] = dict(
                lo_at_Sdfx=lo,
                hi_at_Sdfx=hi,
                cert_lo=ce[0],
                cert_hi=ce[1],
                beyond_lo=max(0.0, lo - ce[0]),
                beyond_hi=max(0.0, ce[1] - hi),
                beyond_safe=bool(lo > s_lo * (1 + 1e-12) or hi < s_hi * (1 - 1e-12)),
            )
    out["k_coverage"] = cov
    out["amm_model_at_dolfinx_k"] = am_cov
    out["k_beyond_safe"] = bool(
        any(v["lo_all"] > s_lo or v["hi_all"] < s_hi for k, v in cov.items() if k != "search_n10")
        or any(v["beyond_safe"] for v in am_cov.values())
    )
    out["identity"] = identity(case, nb)

    sl = load(RAW / case / f"q2_n{lv[1]}_slepc.json")
    if sl:
        worst = 0.0
        for r in sl["records"]:
            b = next((q for q in L[lv[1]]["records"] if np.allclose(q["k"], r["k"], atol=1e-9)), None)
            lam = np.array(r["lam"][: nb + 4])
            e = np.abs(np.array(r["f"][: nb + 4]) - np.array(b["f"][: nb + 4])) / np.maximum(
                np.array(b["f"][: nb + 4]), 0.01
            )
            worst = max(worst, float(e[np.abs(lam) > 1e-9].max()))
        out["solver_crosscheck"] = dict(
            level=lv[1],
            k_points=len(sl["records"]),
            max_rel_diff=worst,
            note="SLEPc subspace (shift-invert, MUMPS) on dolfinx_mpc.assemble_matrix vs block Krylov on the serial fast path",
        )
    else:
        out["solver_crosscheck"] = None

    # CORRECTED residual aggregation over ALL available Q2 levels (alln = lv + [n4] if present)
    per_level = {str(n): level_residual_summary(L[n]["records"], nb, ks_ref=ks_ref) for n in alln}
    out["per_level_residuals"] = per_level
    out["max_rel_res_edge_bands"] = max(per_level[str(n)]["max_rel_res_bounding_bands"] for n in alln)
    out["max_rel_res"] = max(per_level[str(n)]["max_rel_res_nonrigid"] for n in alln)
    out["max_rel_res_acoustic"] = max(per_level[str(n)]["max_rel_res_acoustic"] for n in alln)
    out["max_rel_res_optical"] = max(per_level[str(n)]["max_rel_res_optical"] for n in alln)
    out["max_rel_res_level_extrema"] = max(per_level[str(n)]["max_rel_res_level_extrema"] for n in alln)
    out["finest_level_residuals"] = per_level[str(alln[-1])]

    # Retain historical buggy lv-only values explicitly for audit diff
    out["historical_lv_only_max_rel_res_edge_bands"] = max(
        max(r["rel_res"][nb - 1], r["rel_res"][nb]) for n in lv for r in L[n]["records"]
    )
    out["historical_lv_only_max_rel_res"] = max(
        max(
            np.array(r["rel_res"])[np.abs(np.array(r["lam"])) > 1e-9].max(initial=0)
            for r in L[n]["records"]
        )
        for n in lv
    )
    out["omitted_finest_level_present"] = bool(L[n4] is not None)
    out["omitted_finest_level_changed_pooled_max"] = bool(
        out["max_rel_res"] != out["historical_lv_only_max_rel_res"]
        or out["max_rel_res_edge_bands"] != out["historical_lv_only_max_rel_res_edge_bands"]
    )
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in ORDER:
        r = analyse(case)
        if r is None:
            raise RuntimeError(f"Incomplete case: {case}")
        with open(OUT_DIR / f"{case}.json", "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2, default=float)
        rows.append(r)

    # Preserve all 29 original summary.csv columns verbatim, then append corrected/reconciled columns
    orig_keys = [
        "case", "role", "model", "below_band", "claim_lo", "claim_hi", "amm_safe_lo", "amm_safe_hi",
        "dfx_finest_lo", "dfx_finest_hi", "ref_lo", "u_lo", "ref_hi", "u_hi", "p_lo", "p_hi",
        "verdict_lo", "verdict_hi", "rigorous_lo_sound", "rigorous_hi_unsound", "claim_inside_ref",
        "c_lo", "c_hi", "gap_not_certified", "k_beyond_safe", "identity_max_rel", "identity_passed",
        "amm_n40_lo_rel", "amm_n40_hi_rel",
    ]
    extra_keys = [
        "levels_available", "n4_available", "n4_status",
        "hist_lv_only_max_rel_res", "hist_lv_only_max_rel_res_edge",
        "corr_alln_max_rel_res", "corr_alln_max_rel_res_acoustic",
        "corr_alln_max_rel_res_optical", "corr_alln_max_rel_res_edge",
        "corr_alln_max_rel_res_level_extrema",
        "finest_level_n", "finest_level_max_rel_res", "finest_level_max_rel_res_edge",
        "finest_level_ext_lo_res", "finest_level_ext_hi_res",
        "q1_dfx_max_res", "q1_amm_max_res", "q1_residuals_le_1e8", "q1_protocol_passed",
        "slepc_level", "slepc_k_points", "slepc_max_rel_diff",
    ]
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(orig_keys + extra_keys)
        for r in rows:
            lv_ref = r["levels_reference"]
            idt = r["identity"] or {}
            sl = r["solver_crosscheck"] or {}
            fin = r["finest_level_residuals"]
            w.writerow([
                r["case"], r["role"], r["model"], r["below_band"], *r["claim"], *r["amm_safe"],
                r["dolfinx_edges"][str(lv_ref[2])]["lo"], r["dolfinx_edges"][str(lv_ref[2])]["hi"],
                r["ref_lo"]["ext"], r["ref_lo"]["u"], r["ref_hi"]["ext"], r["ref_hi"]["u"],
                r["ref_lo"]["p"], r["ref_hi"]["p"], r["verdict_lo"], r["verdict_hi"],
                r.get("rigorous_lo_sound_at_sampled_k", ""), r.get("rigorous_hi_unsound", ""),
                r["claim_inside_reference"], r["conservatism"]["c_lo"], r["conservatism"]["c_hi"],
                r["conservatism"]["gap_not_certified"], r["k_beyond_safe"], idt.get("max_rel_diff", ""),
                idt.get("passed", ""), r["amm_raw_vs_ref"]["40"]["lo_rel"], r["amm_raw_vs_ref"]["40"]["hi_rel"],
                "-".join(map(str, r["levels"])), r["n4_available"], r["n4_status"],
                r["historical_lv_only_max_rel_res"], r["historical_lv_only_max_rel_res_edge_bands"],
                r["max_rel_res"], r["max_rel_res_acoustic"],
                r["max_rel_res_optical"], r["max_rel_res_edge_bands"],
                r["max_rel_res_level_extrema"],
                r["levels"][-1], fin["max_rel_res_nonrigid"], fin["max_rel_res_bounding_bands"],
                fin["extrema"]["level_lo_res"], fin["extrema"]["level_hi_res"],
                idt["residual_max"]["dfx"], idt["residual_max"]["amm"],
                idt["residuals_le_1e8"], idt["protocol_passed"],
                sl.get("level", ""), sl.get("k_points", ""), sl.get("max_rel_diff", ""),
            ])

    # Cross-check original 29 columns against stored results/verification/dolfinx/summary.csv
    orig_csv = list(csv.DictReader(open(SRC_DIR / "summary.csv", encoding="utf-8")))
    new_csv = list(csv.DictReader(open(OUT_DIR / "summary.csv", encoding="utf-8")))
    assert len(orig_csv) == len(new_csv) == 8
    for o, n in zip(orig_csv, new_csv):
        for k in orig_keys:
            if o[k] != n[k]:
                # Allow float string formatting equality
                try:
                    assert np.isclose(float(o[k]), float(n[k]), rtol=0, atol=1e-15), (o["case"], k, o[k], n[k])
                except ValueError:
                    raise AssertionError(f"Mismatch on {o['case']}.{k}: {o[k]} != {n[k]}")
    print("VERIFIED: all 29 original summary.csv columns match historical summary.csv exactly.")
    print(f"Wrote 8 corrected case JSONs and summary.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
