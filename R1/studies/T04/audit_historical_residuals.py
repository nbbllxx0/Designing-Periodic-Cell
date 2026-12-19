"""Comprehensive historical residual aggregation and audit for Task T04.

Reads strictly from the read-only historical archive under results/verification/dolfinx/
and writes all outputs strictly under work/tasks/T04/. No new FE solves are run.

Outputs:
  - historical_residual_audit.json       (complete machine-readable audit record)
  - table_q1_identity.csv                (Q1 identity residuals, stop evidence, grade reconciliation)
  - table_q2_levels.csv                  (all 28 available Q2 levels + 4 unavailable n4 rows)
  - table_actual_extrema.csv             (actual historical lower/upper extrema at every Q2 level)
  - table_cap_hits.csv                   (every unique iteration-cap hit across Q1 and Q2 levels)
  - table_supplemental_k.csv             (deduplicated inventory of search, AMM cert, per-k merges, dups)
  - table_alternate_solver_coverage.csv  (SLEPc cross-checks and explicit coverage-gap inventory)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
SRC_DIR = REPO_ROOT / "results" / "verification" / "dolfinx"
INP, RAW, AMM = SRC_DIR / "inputs", SRC_DIR / "raw", SRC_DIR / "amm"
OUT_DIR = Path(__file__).resolve().parent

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

SYM_LABELS = {
    (0.0, 0.0, 0.0): "Gamma",
    (1.0, 0.0, 0.0): "X",
    (1.0, 1.0, 0.0): "M",
    (1.0, 1.0, 1.0): "R",
}


def load_json(p: Path):
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def k_over_pi(k) -> list[float]:
    return [float(x) for x in (np.asarray(k, float) / np.pi)]


def k_str(k, digits: int = 6) -> str:
    kp = k_over_pi(k)
    return "[" + ", ".join(f"{x:.{digits}f}".rstrip("0").rstrip(".") or "0" for x in kp) + "]"


def label_k(k, inp: dict, s_dfx: list) -> str:
    kp = np.asarray(k, float) / np.pi
    for vec, name in SYM_LABELS.items():
        if np.allclose(kp, vec, atol=1e-9):
            return name
    knorm = float(np.linalg.norm(kp))
    tags = []
    if knorm < 0.05:
        tags.append("near-Gamma")
    if any(np.allclose(k, q, atol=1e-9) for q in inp["ks"]["path"]):
        tags.append("path")
    if any(np.allclose(k, q, atol=1e-9) for q in inp["ks"]["interior"]):
        tags.append("interior")
    if any(np.allclose(k, q, atol=1e-9) for q in inp["ks"]["adversarial"]):
        tags.append("adversarial")
    if s_dfx and any(np.allclose(k, q, atol=1e-9) for q in s_dfx):
        tags.append("S_dfx")
    return "+".join(tags) if tags else "search-only"


def cluster_info(lam, bi: int, rtol: float = 1e-4, atol: float = 1e-10) -> dict:
    """Identify degenerate/near-degenerate eigenvalue cluster containing 0-based index bi."""
    arr = np.asarray(lam, float)
    val = float(arr[bi])
    tol = max(atol, rtol * abs(val))
    members = [int(j + 1) for j, v in enumerate(arr) if abs(v - val) <= tol]
    outside = [abs(v - val) / max(abs(val), 1e-30) for j, v in enumerate(arr) if (j + 1) not in members]
    nearest_rel = float(min(outside)) if outside else float("nan")
    if len(members) == 1:
        desc = f"band {members[0]} (singlet)"
    else:
        kind = {2: "doublet", 3: "triplet", 4: "quadruplet"}.get(len(members), f"{len(members)}-plet")
        desc = f"band {bi + 1} in {kind} {members}"
    return dict(
        band=int(bi + 1),
        cluster_members=members,
        multiplicity=len(members),
        cluster_desc=desc,
        nearest_outside_rel_gap=nearest_rel,
    )


def classify_stop_dfx(rmax: float, iters: int) -> dict:
    """Classify DOLFINx block_eigs stop condition (rtol=1e-8, stag_cap=1e-7, it>=7, maxit=60)."""
    if rmax <= 1e-8:
        return dict(
            code="converged_rtol",
            direct_or_inferential="direct",
            detail=f"rmax <= 1e-8 at iters={iters} (direct convergence to rtol=1e-8)",
        )
    if iters == 60:
        if rmax > 1e-7:
            return dict(
                code="iteration_cap",
                direct_or_inferential="direct",
                detail="iters=60 == maxit and rmax > 1e-7 (neither rtol nor stagnation cap <=1e-7 reachable)",
            )
        return dict(
            code="ambiguous_cap_or_stagnation_at_maxit",
            direct_or_inferential="inferential",
            detail="iters=60 and 1e-8 < rmax <= 1e-7 (cannot distinguish maxit cap from stagnation on iter 60 without hist)",
        )
    if 7 <= iters < 60 and rmax <= 1e-7:
        return dict(
            code="consistent_with_relaxed_stagnation",
            direct_or_inferential="inferential",
            detail=(
                f"iters={iters} in [7, 59] with 1e-8 < rmax <= 1e-7; consistent with relaxed stagnation "
                "branch (len(hist)>6 and rmax<=1e-7 and rmax>0.7*hist[-4]), inferential because hist is not stored"
            ),
        )
    return dict(
        code="unexpected",
        direct_or_inferential="unexpected",
        detail=f"unexpected combination iters={iters}, rmax={rmax:.4e}",
    )


def classify_stop_amm(rmax: float, iters: int) -> dict:
    """Classify AMM subspace_eigs stop condition (rtol=1e-10, stag_cap=1e-8, it>=9, maxit=600)."""
    if rmax <= 1e-10:
        return dict(
            code="converged_rtol",
            direct_or_inferential="direct",
            detail=f"rmax <= 1e-10 at iters={iters} (direct convergence to rtol=1e-10)",
        )
    if iters == 600:
        if rmax > 1e-8:
            return dict(
                code="iteration_cap",
                direct_or_inferential="direct",
                detail="iters=600 == maxit and rmax > 1e-8 (neither rtol nor stagnation cap <=1e-8 reachable)",
            )
        return dict(
            code="ambiguous_cap_or_stagnation_at_maxit",
            direct_or_inferential="inferential",
            detail="iters=600 and 1e-10 < rmax <= 1e-8 (cannot distinguish maxit cap from stagnation on iter 600 without hist)",
        )
    if 9 <= iters < 600 and rmax <= 1e-8:
        return dict(
            code="consistent_with_amm_stagnation",
            direct_or_inferential="inferential",
            detail=(
                f"iters={iters} in [9, 599] with 1e-10 < rmax <= 1e-8; consistent with AMM stagnation "
                "branch (len(hist)>8 and rmax<=1e-8 and rmax>0.7*hist[-5]), inferential because hist is not stored"
            ),
        )
    return dict(
        code="unexpected",
        direct_or_inferential="unexpected",
        detail=f"unexpected combination iters={iters}, rmax={rmax:.4e}",
    )


def deduplicate_records(recs: list[dict]) -> tuple[list[dict], int, float]:
    """Return (unique_records, n_duplicates, max_abs_res_diff_across_dups)."""
    seen = {}
    uniq = []
    n_dup = 0
    max_diff = 0.0
    for r in recs:
        kkey = tuple(np.round(r["k"], 9))
        if kkey in seen:
            n_dup += 1
            prev = seen[kkey]
            d_res = float(np.max(np.abs(np.asarray(r["rel_res"]) - np.asarray(prev["rel_res"]))))
            d_f = float(np.max(np.abs(np.asarray(r["f"]) - np.asarray(prev["f"]))))
            max_diff = max(max_diff, d_res, d_f)
        else:
            seen[kkey] = r
            uniq.append(r)
    return uniq, n_dup, max_diff


def pick_mode_max(uniq_recs: list[dict], band_indices: list[int], inp: dict, s_dfx: list, stop_fn, iter_key: str):
    """Find max non-rigid (|lam| > 1e-9) residual over specified 0-based band indices."""
    best = None
    for r in uniq_recs:
        lam = np.asarray(r["lam"], float)
        res = np.asarray(r["rel_res"], float)
        fvals = np.asarray(r["f"], float)
        nz_all = np.abs(lam) > 1e-9
        rmax_rec = float(np.max(np.where(nz_all, res, 0.0)))
        it = int(r[iter_key])
        for bi in band_indices:
            if bi >= len(res) or not nz_all[bi]:
                continue
            val = float(res[bi])
            if best is None or val > best["rel_res"]:
                cl = cluster_info(lam, bi)
                st = stop_fn(rmax_rec, it)
                best = dict(
                    rel_res=val,
                    record_rmax_nonrigid=rmax_rec,
                    band=cl["band"],
                    cluster=cl["cluster_desc"],
                    cluster_members=cl["cluster_members"],
                    multiplicity=cl["multiplicity"],
                    nearest_outside_rel_gap=cl["nearest_outside_rel_gap"],
                    lam=float(lam[bi]),
                    f_star=float(fvals[bi]),
                    lam_times_res=float(lam[bi] * val),
                    k_over_pi=k_over_pi(r["k"]),
                    k_str=k_str(r["k"]),
                    k_label=label_k(r["k"], inp, s_dfx),
                    iters=it,
                    stop_code=st["code"],
                    stop_basis=st["direct_or_inferential"],
                    stop_detail=st["detail"],
                )
    return best


def main():
    q1_rows = []
    q2_rows = []
    ext_rows = []
    cap_rows = []
    supp_rows = []
    slepc_rows = []
    audit = dict(
        scope="Eight historical DOLFINx-vs-AMM comparison cells (results/verification/dolfinx/)",
        residual_metric_block_eigs="||K x - lam M x||_2 / max(||K x||_2, 1e-300), rigid-body filter |lam| > 1e-9",
        residual_metric_amm_subspace="||K x - lam M x||_2 / max(||K x||_2, 1e-300), rigid-body filter |lam| > 1e-9",
        residual_metric_slepc="SLEPc EPS.ErrorType.RELATIVE (computed via eps.computeError)",
        solver_stop_policies=dict(
            dolfinx_block_eigs=dict(
                rtol=1e-8,
                relaxed_stagnation="len(hist) > 6 (iters >= 7) and rmax <= 1e-7 and rmax > 0.7 * hist[-4]",
                maxit=60,
                sigma=-1e-2,
                extra_vectors=8,
                krylov_blocks_m=4,
                hist_stored_in_json=False,
            ),
            amm_subspace_eigs=dict(
                rtol=1e-10,
                stagnation="len(hist) > 8 (iters >= 9) and rmax <= 1e-8 and rmax > 0.7 * hist[-5]",
                maxit=600,
                sigma=-1e-2,
                extra_vectors=12,
                hist_stored_in_json=False,
            ),
            slepc_subspace=dict(
                rtol=1e-11,
                maxit=300,
                sigma=-1e-2,
                factor_solver="mumps",
            ),
        ),
        cases={},
    )

    # Track global sanity checks
    non_gamma_rigid_count = 0
    max_rigid_lam = 0.0
    min_nonrigid_lam = float("inf")
    global_q1_dfx_max = None
    global_q1_amm_max = None
    global_q2_nr_max = None
    global_q2_ed_max = None
    global_q2_ext_max = None
    global_q2_finest_ext_max = None

    for case in ORDER:
        inp = load_json(INP / f"{case}.json")
        hist_case = load_json(SRC_DIR / f"{case}.json")
        s_dfx = load_json(RAW / case / "ks_dfx.json") or []
        nb = int(inp["below_band"])
        nev = nb + 4
        exact = inp["geometry"] is not None
        model = "exact" if exact else "fcm"
        lv = [10, 15, 20] if exact else [16, 20, 30]
        n4 = 30 if exact else 40
        all_expected_q2 = lv + [n4]

        case_entry = dict(
            case=case,
            role=inp["role"],
            model=model,
            below_band=nb,
            nev=nev,
            lv=lv,
            n4=n4,
            q1={},
            q2_levels={},
            supplemental={},
            alternate_solver={},
        )

        # ---- 1. Q1 IDENTITY AUDIT (DOLFINx Q1 + AMM Q1 at n=20) ----
        dfx_q1 = load_json(RAW / case / "q1id_n20.json")
        amm_q1 = load_json(AMM / f"{case}_id_n20_ks_id.json")
        dfx_q1_uniq, dfx_q1_dups, dfx_q1_dupdiff = deduplicate_records(dfx_q1["records"])
        amm_q1_uniq, amm_q1_dups, amm_q1_dupdiff = deduplicate_records(amm_q1["records"])
        assert dfx_q1_dupdiff == 0.0 and amm_q1_dupdiff == 0.0

        # Frequency agreement across matched records
        max_rel_f_diff = 0.0
        max_rel_f_diff_k = None
        for r in dfx_q1_uniq:
            a = next(q for q in amm_q1_uniq if np.allclose(q["k"], r["k"], atol=1e-9))
            lam_a = np.asarray(a["lam"][:nev], float)
            nz = np.abs(lam_a) > 1e-9
            fd = np.asarray(r["f"][:nev], float)
            fa = np.asarray(a["f"][:nev], float)
            diff = np.abs(fd - fa) / np.maximum(fa, 0.01)
            dmax = float(diff[nz].max())
            if dmax > max_rel_f_diff:
                max_rel_f_diff = dmax
                max_rel_f_diff_k = k_str(r["k"])

        q1_dfx_nr = pick_mode_max(dfx_q1_uniq, list(range(nev)), inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
        q1_dfx_ed = pick_mode_max(dfx_q1_uniq, [nb - 1, nb], inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
        q1_amm_nr = pick_mode_max(amm_q1_uniq, list(range(nev)), inp, s_dfx, classify_stop_amm, "iters")
        q1_amm_ed = pick_mode_max(amm_q1_uniq, [nb - 1, nb], inp, s_dfx, classify_stop_amm, "iters")

        # Verify reproduction against stored results/verification/dolfinx/<case>.json
        assert np.isclose(q1_dfx_nr["rel_res"], hist_case["identity"]["residual_max"]["dfx"], rtol=0, atol=1e-18)
        assert np.isclose(q1_amm_nr["rel_res"], hist_case["identity"]["residual_max"]["amm"], rtol=0, atol=1e-18)
        assert np.isclose(max_rel_f_diff, hist_case["identity"]["max_rel_diff"], rtol=0, atol=1e-18)

        freq_pass = max_rel_f_diff <= 1e-6
        res_pass_dfx = q1_dfx_nr["rel_res"] <= 1e-8
        res_pass_amm = q1_amm_nr["rel_res"] <= 1e-8
        res_pass_both = res_pass_dfx and res_pass_amm
        protocol_pass = freq_pass and res_pass_both
        assert res_pass_both == hist_case["identity"]["residuals_le_1e8"]

        # Track global Q1 maxima
        if global_q1_dfx_max is None or q1_dfx_nr["rel_res"] > global_q1_dfx_max["rel_res"]:
            global_q1_dfx_max = dict(case=case, **q1_dfx_nr)
        if global_q1_amm_max is None or q1_amm_nr["rel_res"] > global_q1_amm_max["rel_res"]:
            global_q1_amm_max = dict(case=case, **q1_amm_nr)

        # Record Q1 cap hits (AMM or DFX)
        for side, uniq_r, ikey, sfn, cap_it in [
            ("Q1_DFX_n20", dfx_q1_uniq, "iters_or_nconv", classify_stop_dfx, 60),
            ("Q1_AMM_n20", amm_q1_uniq, "iters", classify_stop_amm, 600),
        ]:
            for r in uniq_r:
                if int(r[ikey]) == cap_it:
                    lam = np.asarray(r["lam"], float)
                    res = np.asarray(r["rel_res"], float)
                    nz = np.abs(lam) > 1e-9
                    bi = int(np.argmax(np.where(nz, res, -1.0)))
                    rmax = float(res[bi])
                    st = sfn(rmax, int(r[ikey]))
                    cl = cluster_info(lam, bi)
                    cap_rows.append(dict(
                        case=case, model=model, source=side, n=20,
                        k_over_pi=k_str(r["k"]), k_label=label_k(r["k"], inp, s_dfx),
                        iters=int(r[ikey]), maxit=cap_it,
                        max_band=cl["band"], cluster=cl["cluster_desc"],
                        lam=float(lam[bi]), f_star=float(r["f"][bi]),
                        max_rel_res=rmax, lam_times_res=float(lam[bi] * rmax),
                        bound_lo_band=nb, bound_lo_res=float(res[nb - 1]),
                        bound_hi_band=nb + 1, bound_hi_res=float(res[nb]),
                        stop_code=st["code"], stop_basis=st["direct_or_inferential"],
                    ))

        case_entry["q1"] = dict(
            n=20,
            n_records=len(dfx_q1["records"]),
            n_unique_k=len(dfx_q1_uniq),
            n_duplicate_k=dfx_q1_dups,
            max_rel_freq_diff=max_rel_f_diff,
            max_rel_freq_diff_k=max_rel_f_diff_k,
            freq_le_1e6=freq_pass,
            dfx_res_le_1e8=res_pass_dfx,
            amm_res_le_1e8=res_pass_amm,
            residuals_le_1e8=res_pass_both,
            compare_py_passed_field=hist_case["identity"]["passed"],
            protocol_identity_passed=protocol_pass,
            dfx_max_nonrigid=q1_dfx_nr,
            dfx_max_bounding=q1_dfx_ed,
            amm_max_nonrigid=q1_amm_nr,
            amm_max_bounding=q1_amm_ed,
        )

        for side_label, rec_nr, rec_ed, pass_side in [
            ("DOLFINx_Q1", q1_dfx_nr, q1_dfx_ed, res_pass_dfx),
            ("AMM_Q1", q1_amm_nr, q1_amm_ed, res_pass_amm),
        ]:
            q1_rows.append(dict(
                case=case, model=model, below_band=nb, side=side_label, n=20,
                n_records=len(dfx_q1["records"]), n_unique_k=len(dfx_q1_uniq),
                max_rel_freq_diff=max_rel_f_diff,
                all_nr_max_res=rec_nr["rel_res"],
                all_nr_k=rec_nr["k_str"], all_nr_k_label=rec_nr["k_label"],
                all_nr_band=rec_nr["band"], all_nr_cluster=rec_nr["cluster"],
                all_nr_lam=rec_nr["lam"], all_nr_f_star=rec_nr["f_star"],
                all_nr_iters=rec_nr["iters"],
                all_nr_stop_code=rec_nr["stop_code"], all_nr_stop_basis=rec_nr["stop_basis"],
                bound_max_res=rec_ed["rel_res"],
                bound_k=rec_ed["k_str"], bound_band=rec_ed["band"], bound_cluster=rec_ed["cluster"],
                side_res_le_1e8=pass_side,
                case_residuals_le_1e8=res_pass_both,
                compare_py_identity_passed=hist_case["identity"]["passed"],
                protocol_identity_passed=protocol_pass,
            ))

        # Record Q1 duplicate k as supplemental audit item if present
        if dfx_q1_dups > 0:
            supp_rows.append(dict(
                case=case, category="within_file_duplicate_k", file=f"raw/{case}/q1id_n20.json (+amm id)",
                level_n=20, n_records_raw=len(dfx_q1["records"]), n_unique_k=len(dfx_q1_uniq),
                n_duplicates_removed=dfx_q1_dups, max_dup_diff=dfx_q1_dupdiff,
                max_nr_res=q1_dfx_nr["rel_res"], max_ed_res=q1_dfx_ed["rel_res"],
                stop_summary="exact duplicate of X in adversarial[0]; deduplicated without double counting",
            ))

        # ---- 2. PER-K MERGE VERIFICATION (NO DOUBLE COUNTING) ----
        part_files = sorted((RAW / case).glob("q2_n*_k*.json"))
        by_tag = {}
        for pf in part_files:
            tag, kidx = pf.stem.rsplit("_k", 1)
            by_tag.setdefault(tag, []).append((int(kidx), pf))
        for tag, items in sorted(by_tag.items()):
            items.sort()
            merged = load_json(RAW / case / f"{tag}.json")
            assert merged is not None, f"Orphan per-k files for {case}/{tag}"
            part_recs = []
            for _, pf in items:
                part_recs.extend(load_json(pf)["records"])
            assert merged["records"] == part_recs, f"Mismatch between parts and merged {case}/{tag}"
            n_lvl = int(tag.split("_n")[1])
            supp_rows.append(dict(
                case=case, category="per_k_component_files", file=f"raw/{case}/{tag}_k0..k{len(items)-1}.json",
                level_n=n_lvl, n_records_raw=len(part_recs), n_unique_k=len(part_recs),
                n_duplicates_removed=len(part_recs), max_dup_diff=0.0,
                max_nr_res="", max_ed_res="",
                stop_summary=f"exact 1:1 match with merged {tag}.json; excluded from separate counting",
            ))

        # ---- 3. Q2 ALL AVAILABLE LEVELS (+ EXPLICIT UNAVAILABLE n4 ROWS) ----
        avail_q2 = [n for n in all_expected_q2 if (RAW / case / f"q2_n{n}.json").exists()]
        finest_n = avail_q2[-1]
        finest_d = load_json(RAW / case / f"q2_n{finest_n}.json")
        ks_ref = [r["k"] for r in finest_d["records"]]

        for n in all_expected_q2:
            p = RAW / case / f"q2_n{n}.json"
            in_hist_lv = n in lv
            is_n4 = n == n4
            if not p.exists():
                reason = (
                    "OOM killed (signal 9) at 40 GB container memory limit (logs/run_pass2.log)"
                    if exact
                    else "Never run for shared-voxel fcm (~500k Q2 unknowns; NOTES.md deviation 8)"
                )
                case_entry["q2_levels"][str(n)] = dict(
                    n=n, available=False, in_historical_compare_lv=in_hist_lv,
                    is_added_finest_level=is_n4, status=reason,
                )
                q2_rows.append(dict(
                    case=case, model=model, below_band=nb, level_n=n, available=False,
                    in_hist_lv=in_hist_lv, omitted_by_compare_py=False,
                    n_records_raw=0, n_unique_k=0, n_dup_k=0,
                    n_conv=0, n_stag=0, n_cap=0, n_ambig=0,
                    all_nr_max_res="", all_nr_k="", all_nr_k_label="",
                    all_nr_band="", all_nr_cluster="", all_nr_lam="", all_nr_f_star="",
                    all_nr_iters="", all_nr_stop_code="", all_nr_stop_basis="",
                    acoustic_max_res="", optical_max_res="",
                    bound_max_res="", bound_k="", bound_k_label="",
                    bound_band="", bound_cluster="", bound_lam="", bound_iters="", bound_stop_basis="",
                    ext_lo_f="", ext_lo_k="", ext_lo_res="", ext_lo_band="", ext_lo_cluster="", ext_lo_stop_basis="",
                    ext_hi_f="", ext_hi_k="", ext_hi_res="", ext_hi_band="", ext_hi_cluster="", ext_hi_stop_basis="",
                    ref_kset_ext_lo_res="", ref_kset_ext_hi_res="",
                    note=reason,
                ))
                continue

            d = load_json(p)
            uniq, n_dup, dup_diff = deduplicate_records(d["records"])
            assert dup_diff == 0.0

            # Rigid-body check + stop counts over unique k
            n_conv = n_stag = n_cap = n_ambig = 0
            for r in uniq:
                is_gamma = np.allclose(r["k"], [0, 0, 0], atol=1e-12)
                lam = np.asarray(r["lam"], float)
                res = np.asarray(r["rel_res"], float)
                for la in lam:
                    if abs(la) <= 1e-9:
                        if not is_gamma:
                            non_gamma_rigid_count += 1
                        max_rigid_lam = max(max_rigid_lam, abs(float(la)))
                    else:
                        min_nonrigid_lam = min(min_nonrigid_lam, abs(float(la)))
                nz = np.abs(lam) > 1e-9
                rmax = float(np.max(np.where(nz, res, 0.0)))
                it = int(r["iters_or_nconv"])
                st = classify_stop_dfx(rmax, it)
                assert st["direct_or_inferential"] != "unexpected", (case, n, st)
                if st["code"] == "converged_rtol":
                    n_conv += 1
                elif st["code"] == "iteration_cap":
                    n_cap += 1
                    bi = int(np.argmax(np.where(nz, res, -1.0)))
                    cl = cluster_info(lam, bi)
                    cap_rows.append(dict(
                        case=case, model=model, source=f"Q2_n{n}", n=n,
                        k_over_pi=k_str(r["k"]), k_label=label_k(r["k"], inp, s_dfx),
                        iters=it, maxit=60,
                        max_band=cl["band"], cluster=cl["cluster_desc"],
                        lam=float(lam[bi]), f_star=float(r["f"][bi]),
                        max_rel_res=rmax, lam_times_res=float(lam[bi] * rmax),
                        bound_lo_band=nb, bound_lo_res=float(res[nb - 1]),
                        bound_hi_band=nb + 1, bound_hi_res=float(res[nb]),
                        stop_code=st["code"], stop_basis=st["direct_or_inferential"],
                    ))
                elif st["code"] == "ambiguous_cap_or_stagnation_at_maxit":
                    n_ambig += 1
                else:
                    n_stag += 1

            m_nr = pick_mode_max(uniq, list(range(nev)), inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
            m_ac = pick_mode_max(uniq, [0, 1, 2], inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
            m_op = pick_mode_max(uniq, list(range(3, nev)), inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
            m_ed = pick_mode_max(uniq, [nb - 1, nb], inp, s_dfx, classify_stop_dfx, "iters_or_nconv")

            # Actual historical extrema (level-wide and reference-kset)
            lo_lvl = max(uniq, key=lambda r: r["f"][nb - 1])
            hi_lvl = min(uniq, key=lambda r: r["f"][nb])
            rr_ref = [r for r in uniq if any(np.allclose(r["k"], q, atol=1e-9) for q in ks_ref)]
            lo_ref = max(rr_ref, key=lambda r: r["f"][nb - 1])
            hi_ref = min(rr_ref, key=lambda r: r["f"][nb])

            def ext_pack(rec, bi, scope_name):
                lam = np.asarray(rec["lam"], float)
                res = np.asarray(rec["rel_res"], float)
                nz = np.abs(lam) > 1e-9
                rmax_rec = float(np.max(np.where(nz, res, 0.0)))
                it = int(rec["iters_or_nconv"])
                st = classify_stop_dfx(rmax_rec, it)
                cl = cluster_info(lam, bi)
                return dict(
                    scope=scope_name,
                    band=cl["band"],
                    cluster=cl["cluster_desc"],
                    cluster_members=cl["cluster_members"],
                    multiplicity=cl["multiplicity"],
                    f_star=float(rec["f"][bi]),
                    lam=float(lam[bi]),
                    rel_res=float(res[bi]),
                    record_rmax_nonrigid=rmax_rec,
                    k_over_pi=k_over_pi(rec["k"]),
                    k_str=k_str(rec["k"]),
                    k_label=label_k(rec["k"], inp, s_dfx),
                    iters=it,
                    stop_code=st["code"],
                    stop_basis=st["direct_or_inferential"],
                )

            el_lo = ext_pack(lo_lvl, nb - 1, "level_all_k")
            el_hi = ext_pack(hi_lvl, nb, "level_all_k")
            er_lo = ext_pack(lo_ref, nb - 1, "ref_kset")
            er_hi = ext_pack(hi_ref, nb, "ref_kset")

            for side_name, e_lvl, e_ref in [("lower", el_lo, er_lo), ("upper", el_hi, er_hi)]:
                ext_rows.append(dict(
                    case=case, model=model, level_n=n, is_finest_level=(n == finest_n),
                    omitted_by_compare_py=(not in_hist_lv), edge=side_name,
                    band=e_lvl["band"], cluster=e_lvl["cluster"],
                    lvl_f_star=e_lvl["f_star"], lvl_lam=e_lvl["lam"],
                    lvl_k=e_lvl["k_str"], lvl_k_label=e_lvl["k_label"],
                    lvl_rel_res=e_lvl["rel_res"], lvl_rec_rmax=e_lvl["record_rmax_nonrigid"],
                    lvl_iters=e_lvl["iters"], lvl_stop_code=e_lvl["stop_code"], lvl_stop_basis=e_lvl["stop_basis"],
                    ref_kset_same_k=(e_lvl["k_str"] == e_ref["k_str"]),
                    ref_kset_f_star=e_ref["f_star"], ref_kset_k=e_ref["k_str"],
                    ref_kset_k_label=e_ref["k_label"], ref_kset_rel_res=e_ref["rel_res"],
                    ref_kset_iters=e_ref["iters"], ref_kset_stop_code=e_ref["stop_code"],
                    ref_kset_stop_basis=e_ref["stop_basis"],
                ))

            # Update global Q2 maxima
            if global_q2_nr_max is None or m_nr["rel_res"] > global_q2_nr_max["rel_res"]:
                global_q2_nr_max = dict(case=case, level_n=n, omitted_by_compare_py=(not in_hist_lv), **m_nr)
            if global_q2_ed_max is None or m_ed["rel_res"] > global_q2_ed_max["rel_res"]:
                global_q2_ed_max = dict(case=case, level_n=n, omitted_by_compare_py=(not in_hist_lv), **m_ed)
            for eobj, ename in [(el_lo, "lower"), (el_hi, "upper")]:
                if global_q2_ext_max is None or eobj["rel_res"] > global_q2_ext_max["rel_res"]:
                    global_q2_ext_max = dict(case=case, level_n=n, edge=ename, omitted_by_compare_py=(not in_hist_lv), **eobj)
                if n == finest_n and (global_q2_finest_ext_max is None or eobj["rel_res"] > global_q2_finest_ext_max["rel_res"]):
                    global_q2_finest_ext_max = dict(case=case, level_n=n, edge=ename, omitted_by_compare_py=(not in_hist_lv), **eobj)

            case_entry["q2_levels"][str(n)] = dict(
                n=n,
                available=True,
                in_historical_compare_lv=in_hist_lv,
                omitted_by_compare_py=(not in_hist_lv),
                is_added_finest_level=is_n4,
                is_case_finest_level=(n == finest_n),
                n_records_raw=len(d["records"]),
                n_unique_k=len(uniq),
                n_duplicate_k=n_dup,
                stop_counts_unique_k=dict(converged=n_conv, stagnant_inferential=n_stag, iteration_cap=n_cap, ambiguous=n_ambig),
                all_nonrigid_max=m_nr,
                acoustic_max=m_ac,
                optical_max=m_op,
                bounding_band_max=m_ed,
                extrema_level=dict(lower=el_lo, upper=el_hi),
                extrema_ref_kset=dict(lower=er_lo, upper=er_hi),
            )

            q2_rows.append(dict(
                case=case, model=model, below_band=nb, level_n=n, available=True,
                in_hist_lv=in_hist_lv, omitted_by_compare_py=(not in_hist_lv),
                n_records_raw=len(d["records"]), n_unique_k=len(uniq), n_dup_k=n_dup,
                n_conv=n_conv, n_stag=n_stag, n_cap=n_cap, n_ambig=n_ambig,
                all_nr_max_res=m_nr["rel_res"], all_nr_k=m_nr["k_str"], all_nr_k_label=m_nr["k_label"],
                all_nr_band=m_nr["band"], all_nr_cluster=m_nr["cluster"], all_nr_lam=m_nr["lam"],
                all_nr_f_star=m_nr["f_star"], all_nr_iters=m_nr["iters"],
                all_nr_stop_code=m_nr["stop_code"], all_nr_stop_basis=m_nr["stop_basis"],
                acoustic_max_res=m_ac["rel_res"] if m_ac else "",
                optical_max_res=m_op["rel_res"] if m_op else "",
                bound_max_res=m_ed["rel_res"], bound_k=m_ed["k_str"], bound_k_label=m_ed["k_label"],
                bound_band=m_ed["band"], bound_cluster=m_ed["cluster"], bound_lam=m_ed["lam"],
                bound_iters=m_ed["iters"], bound_stop_basis=m_ed["stop_basis"],
                ext_lo_f=el_lo["f_star"], ext_lo_k=el_lo["k_str"], ext_lo_res=el_lo["rel_res"],
                ext_lo_band=el_lo["band"], ext_lo_cluster=el_lo["cluster"], ext_lo_stop_basis=el_lo["stop_basis"],
                ext_hi_f=el_hi["f_star"], ext_hi_k=el_hi["k_str"], ext_hi_res=el_hi["rel_res"],
                ext_hi_band=el_hi["band"], ext_hi_cluster=el_hi["cluster"], ext_hi_stop_basis=el_hi["stop_basis"],
                ref_kset_ext_lo_res=er_lo["rel_res"], ref_kset_ext_hi_res=er_hi["rel_res"],
                note=("OMITTED by compare.py lv loop" if not in_hist_lv else "included in compare.py lv loop"),
            ))

            if n_dup > 0:
                supp_rows.append(dict(
                    case=case, category="within_file_duplicate_k", file=f"raw/{case}/q2_n{n}.json",
                    level_n=n, n_records_raw=len(d["records"]), n_unique_k=len(uniq),
                    n_duplicates_removed=n_dup, max_dup_diff=dup_diff,
                    max_nr_res=m_nr["rel_res"], max_ed_res=m_ed["rel_res"],
                    stop_summary="repeated Gamma/X in path + S_amm/S_dfx overlap; bit-identical solves deduplicated",
                ))

        # ---- 4. SUPPLEMENTAL K RECORDS: search.json & AMM cert_n*_ks_dfx ----
        srch = load_json(RAW / case / "search.json")
        if srch:
            s_uniq, s_dups, s_dupdiff = deduplicate_records(srch["records"])
            assert s_dupdiff == 0.0
            sc = sn = sk = sa = 0
            for r in s_uniq:
                lam = np.asarray(r["lam"], float)
                res = np.asarray(r["rel_res"], float)
                rmax = float(np.max(np.where(np.abs(lam) > 1e-9, res, 0.0)))
                st = classify_stop_dfx(rmax, int(r["iters_or_nconv"]))
                if st["code"] == "converged_rtol": sc += 1
                elif st["code"] == "iteration_cap": sk += 1
                elif st["code"] == "ambiguous_cap_or_stagnation_at_maxit": sa += 1
                else: sn += 1
            s_nr = pick_mode_max(s_uniq, list(range(nev)), inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
            s_ed = pick_mode_max(s_uniq, [nb - 1, nb], inp, s_dfx, classify_stop_dfx, "iters_or_nconv")
            # Overlap with q2_n10 (for exact boxes only; fcm search uses qsub=1 at n=10, distinct from q2_n16/20/30)
            overlap_q2_l1 = 0
            if exact:
                l1_ks = {tuple(np.round(r["k"], 9)) for r in load_json(RAW / case / "q2_n10.json")["records"]}
                overlap_q2_l1 = sum(1 for r in s_uniq if tuple(np.round(r["k"], 9)) in l1_ks)
            case_entry["supplemental"]["search_n10"] = dict(
                n=srch["n"], qsub=srch["qsub"], model=srch["model"],
                n_records_raw=len(srch["records"]), n_unique_k=len(s_uniq), n_duplicate_k=s_dups,
                overlap_with_primary_q2_n10=overlap_q2_l1,
                stop_counts_unique_k=dict(converged=sc, stagnant_inferential=sn, iteration_cap=sk, ambiguous=sa),
                all_nonrigid_max=s_nr, bounding_band_max=s_ed,
            )
            supp_rows.append(dict(
                case=case, category="supplemental_k_search", file=f"raw/{case}/search.json",
                level_n=srch["n"], n_records_raw=len(srch["records"]), n_unique_k=len(s_uniq),
                n_duplicates_removed=s_dups, max_dup_diff=s_dupdiff,
                max_nr_res=s_nr["rel_res"], max_ed_res=s_ed["rel_res"],
                stop_summary=(
                    f"qsub={srch['qsub']}; uniq_k stops: conv={sc}, stag={sn}, cap={sk}, ambig={sa}; "
                    f"overlap_with_q2_n10={overlap_q2_l1} (separate from primary Q2 ladder)"
                ),
            ))

        for n_amm in (20, 30):
            ap = AMM / f"{case}_cert_n{n_amm}_ks_dfx.json"
            if not ap.exists():
                continue
            ad = load_json(ap)
            a_uniq, a_dups, a_dupdiff = deduplicate_records(ad["records"])
            assert a_dupdiff == 0.0
            ac = an = ak = aa = 0
            for r in a_uniq:
                lam = np.asarray(r["lam"], float)
                res = np.asarray(r["rel_res"], float)
                rmax = float(np.max(np.where(np.abs(lam) > 1e-9, res, 0.0)))
                st = classify_stop_amm(rmax, int(r["iters"]))
                if st["code"] == "converged_rtol": ac += 1
                elif st["code"] == "iteration_cap": ak += 1
                elif st["code"] == "ambiguous_cap_or_stagnation_at_maxit": aa += 1
                else: an += 1
            a_nr = pick_mode_max(a_uniq, list(range(nev)), inp, s_dfx, classify_stop_amm, "iters")
            a_ed = pick_mode_max(a_uniq, [nb - 1, nb], inp, s_dfx, classify_stop_amm, "iters")
            case_entry["supplemental"][f"amm_cert_n{n_amm}_ks_dfx"] = dict(
                n=n_amm, element=ad["element"],
                n_records_raw=len(ad["records"]), n_unique_k=len(a_uniq), n_duplicate_k=a_dups,
                stop_counts_unique_k=dict(converged=ac, stagnant_inferential=an, iteration_cap=ak, ambiguous=aa),
                all_nonrigid_max=a_nr, bounding_band_max=a_ed,
            )
            supp_rows.append(dict(
                case=case, category="supplemental_amm_cert_ks_dfx", file=f"amm/{ap.name}",
                level_n=n_amm, n_records_raw=len(ad["records"]), n_unique_k=len(a_uniq),
                n_duplicates_removed=a_dups, max_dup_diff=a_dupdiff,
                max_nr_res=a_nr["rel_res"], max_ed_res=a_ed["rel_res"],
                stop_summary=f"element={ad['element']}; uniq_k stops: conv={ac}, stag={an}, cap={ak}, ambig={aa}",
            ))

        # ---- 5. ALTERNATE-SOLVER (SLEPc) CROSS-CHECK & COVERAGE GAPS ----
        sl_path = RAW / case / f"q2_n{lv[1]}_slepc.json"
        if not sl_path.exists():
            gap_note = (
                f"MISSING completely (deviation 8 in NOTES.md); case has Q2 max_nr={case_entry['q2_levels'][str(avail_q2[-1])]['all_nonrigid_max']['rel_res']:.3e} "
                f"at n={avail_q2[-1]} and pooled Q2 max_nr={max(case_entry['q2_levels'][str(n)]['all_nonrigid_max']['rel_res'] for n in avail_q2):.3e}"
            )
            case_entry["alternate_solver"] = dict(
                slepc_present=False, level=None, k_points=0, records=[],
                coverage_gaps=[
                    "No SLEPc cross-check at any Q2 level or k-point",
                    "No SLEPc cross-check at near-Gamma iteration-cap wave vectors",
                    "No third-solver cross-check on Q1 identity pencil",
                ],
                note=gap_note,
            )
            slepc_rows.append(dict(
                case=case, model=model, slepc_present=False, slepc_level="",
                k_over_pi="", k_label="", slepc_nconv="",
                slepc_max_nr_res="", block_max_nr_res="", block_stop_code="",
                max_rel_f_diff_nr="", bound_lo_f_diff="", bound_hi_f_diff="",
                finest_level_checked=False, cap_hit_k_checked=False,
                gap_summary=gap_note,
            ))
        else:
            sl_d = load_json(sl_path)
            base_d = load_json(RAW / case / f"q2_n{lv[1]}.json")
            sl_recs = []
            for r in sl_d["records"]:
                b = next(q for q in base_d["records"] if np.allclose(q["k"], r["k"], atol=1e-9))
                lam = np.asarray(r["lam"][:nev], float)
                nz = np.abs(lam) > 1e-9
                fd, fb = np.asarray(r["f"][:nev], float), np.asarray(b["f"][:nev], float)
                rdiff = np.abs(fd - fb) / np.maximum(fb, 0.01)
                sl_max_res = float(np.asarray(r["rel_res"][:nev])[nz].max())
                bk_max_res = float(np.asarray(b["rel_res"][:nev])[nz].max())
                bk_st = classify_stop_dfx(bk_max_res, int(b["iters_or_nconv"]))
                rec_out = dict(
                    k_over_pi=k_over_pi(r["k"]),
                    k_str=k_str(r["k"]),
                    k_label=label_k(r["k"], inp, s_dfx),
                    slepc_nconv=int(r["iters_or_nconv"]),
                    slepc_max_nr_res=sl_max_res,
                    block_max_nr_res=bk_max_res,
                    block_iters=int(b["iters_or_nconv"]),
                    block_stop_code=bk_st["code"],
                    max_rel_f_diff_nr=float(rdiff[nz].max()),
                    bound_lo_f_diff=float(rdiff[nb - 1]),
                    bound_hi_f_diff=float(rdiff[nb]),
                )
                sl_recs.append(rec_out)
                slepc_rows.append(dict(
                    case=case, model=model, slepc_present=True, slepc_level=lv[1],
                    k_over_pi=rec_out["k_str"], k_label=rec_out["k_label"],
                    slepc_nconv=rec_out["slepc_nconv"],
                    slepc_max_nr_res=sl_max_res, block_max_nr_res=bk_max_res,
                    block_stop_code=bk_st["code"],
                    max_rel_f_diff_nr=rec_out["max_rel_f_diff_nr"],
                    bound_lo_f_diff=rec_out["bound_lo_f_diff"],
                    bound_hi_f_diff=rec_out["bound_hi_f_diff"],
                    finest_level_checked=False,
                    cap_hit_k_checked=False,
                    gap_summary=(
                        f"Checked only intermediate level n={lv[1]} at 2 edge k; "
                        f"finest level n={finest_n} (and any cap-hit k) unchecked"
                    ),
                ))
            case_entry["alternate_solver"] = dict(
                slepc_present=True,
                level=lv[1],
                k_points=len(sl_recs),
                max_rel_f_diff_nr=max(x["max_rel_f_diff_nr"] for x in sl_recs),
                n_checked_points_with_block_res_gt_1e8=sum(1 for x in sl_recs if x["block_max_nr_res"] > 1e-8),
                n_checked_points_with_block_cap_hit=sum(1 for x in sl_recs if x["block_stop_code"] == "iteration_cap"),
                records=sl_recs,
                coverage_gaps=[
                    f"Finest level n={finest_n} not checked by SLEPc",
                    f"Only 2 edge k-points checked at intermediate level n={lv[1]}",
                    "No near-Gamma cap-hit k-points checked by SLEPc",
                    "No SLEPc cross-check on Q1 identity pencil",
                ],
            )

        audit["cases"][case] = case_entry

    # Global summary & key reconciliations
    q1_dfx_fail_cases = [c for c in ORDER if not audit["cases"][c]["q1"]["dfx_res_le_1e8"]]
    q1_amm_fail_cases = [c for c in ORDER if not audit["cases"][c]["q1"]["amm_res_le_1e8"]]
    q1_pass_cases = [c for c in ORDER if audit["cases"][c]["q1"]["residuals_le_1e8"]]
    omitted_n30_cases = [c for c in ORDER if audit["cases"][c]["model"] == "exact" and audit["cases"][c]["q2_levels"]["30"]["available"]]
    slepc_present_cases = [c for c in ORDER if audit["cases"][c]["alternate_solver"]["slepc_present"]]
    slepc_missing_cases = [c for c in ORDER if not audit["cases"][c]["alternate_solver"]["slepc_present"]]

    audit["summary"] = dict(
        rigid_body_filter_check=dict(
            threshold_abs_lam=1e-9,
            non_gamma_rigid_modes_found=non_gamma_rigid_count,
            max_rigid_abs_lam=max_rigid_lam,
            min_nonrigid_abs_lam=min_nonrigid_lam,
            separation_factor=min_nonrigid_lam / max_rigid_lam if max_rigid_lam > 0 else float("inf"),
        ),
        q1_reconciliation=dict(
            criterion_freq="<= 1e-6 relative (bands 1..nb+4, rigid-body modes excluded)",
            criterion_res="<= 1e-8 on both DOLFINx and AMM sides",
            max_rel_freq_diff_overall=max(audit["cases"][c]["q1"]["max_rel_freq_diff"] for c in ORDER),
            all_freq_passed=all(audit["cases"][c]["q1"]["freq_le_1e6"] for c in ORDER),
            dfx_max=global_q1_dfx_max,
            amm_max=global_q1_amm_max,
            cases_failing_dfx_res_1e8=q1_dfx_fail_cases,
            cases_failing_amm_res_1e8=q1_amm_fail_cases,
            cases_passing_both_res_1e8=q1_pass_cases,
            compare_py_identity_passed_all_true=all(audit["cases"][c]["q1"]["compare_py_passed_field"] for c in ORDER),
            literal_preregistered_study_grade="weak",
            reason_for_weak_grade=(
                "Pre-registered identity gate required BOTH frequency agreement <= 1e-6 AND relative "
                "residuals <= 1e-8 on both sides. Six of eight cells exceed 1e-8 on DOLFINx Q1 (max "
                "9.670e-8 on cb_c0.8_w0.3_nu0.3 Gamma band 7, exit consistent with relaxed stagnation "
                "policy, inferential) and one cell exceeds 1e-8 on AMM Q1 (3.234e-8 on strut_bcc near-Gamma "
                "acoustic band 1, direct iteration cap at maxit=600). compare.py identity.passed checked "
                "frequency agreement only (<= 1.888e-9)."
            ),
        ),
        q2_inventory=dict(
            total_available_q2_levels=sum(
                1 for c in ORDER for v in audit["cases"][c]["q2_levels"].values() if v["available"]
            ),
            available_n30_box_levels_omitted_by_compare_py=omitted_n30_cases,
            unavailable_n30_box_levels=["cb_c0.8_w0.3_nu0.3"],
            available_n40_fcm_levels=[],
            unavailable_n40_fcm_levels=[
                "tpms_schwarzp_d0.25_nu0.3",
                "strut_bcc_R0.27_r0.06_nu0.342",
                "thin_sl_c0.402_w0.061_nu0.3",
            ],
            global_all_nonrigid_max=global_q2_nr_max,
            global_bounding_band_max=global_q2_ed_max,
            global_level_extrema_max=global_q2_ext_max,
            global_finest_level_extrema_max=global_q2_finest_ext_max,
            bcc_max_vs_omitted_level_distinction=(
                "The 4.807e-5 Q2 non-rigid maximum on strut_bcc_R0.27_r0.06_nu0.342 occurs at n=30, "
                "k/pi=[0.000953, 0.000953, 0], acoustic band 1 (lam=1.686e-7, direct maxit=60 cap). "
                "Because strut_bcc is a shared-voxel (fcm) cell with lv=[16, 20, 30], its n=30 level "
                "WAS ALREADY INCLUDED in compare.py's lv loop (and n=40 was never run). Thus 4.807e-5 "
                "was already present in strut_bcc_R0.27_r0.06_nu0.342.json (max_rel_res) vs 5.431e-8 on "
                "bounding bands (bands 12-13, max at n=20 k/pi=[0.25, 0.25, 0]) and 2.796e-10 on actual "
                "extrema at Gamma. Separately, compare.py lines 228-230 looped over lv instead of alln, "
                "omitting the four available added n=30 exact-box levels (cb_c0.6_w0.2, cb_c0.5_w0.2, "
                "cb_c0.6_w0.3, cb_c0.7_w0.3). Including n=30 leaves the pooled maxima unchanged on those "
                "four boxes (coarser levels had larger pooled maxima), but exposes finest-level actual "
                "extrema above 1e-8 on cb_c0.6_w0.2 n=30 lower edge at R (3.012e-8, iters=43, inferential "
                "stagnation) and cb_c0.7_w0.3 n=30 upper edge at R (1.402e-8, iters=15, inferential stagnation)."
            ),
        ),
        alternate_solver_coverage=dict(
            slepc_present_cases=slepc_present_cases,
            slepc_missing_cases=slepc_missing_cases,
            total_slepc_k_points=sum(audit["cases"][c]["alternate_solver"]["k_points"] for c in ORDER),
            checked_points_with_block_res_gt_1e8=sum(
                audit["cases"][c]["alternate_solver"].get("n_checked_points_with_block_res_gt_1e8", 0)
                for c in ORDER
            ),
            checked_points_with_block_cap_hit=sum(
                audit["cases"][c]["alternate_solver"].get("n_checked_points_with_block_cap_hit", 0)
                for c in ORDER
            ),
            checked_finest_levels=0,
            checked_q1_pencils=0,
            max_rel_f_diff_where_checked=max(
                audit["cases"][c]["alternate_solver"]["max_rel_f_diff_nr"]
                for c in slepc_present_cases
            ),
        ),
    )

    # Write JSON and CSV outputs
    with open(OUT_DIR / "historical_residual_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, default=float)

    def write_csv(filename: str, rows: list[dict]):
        if not rows:
            return
        with open(OUT_DIR / filename, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv("table_q1_identity.csv", q1_rows)
    write_csv("table_q2_levels.csv", q2_rows)
    write_csv("table_actual_extrema.csv", ext_rows)
    write_csv("table_cap_hits.csv", cap_rows)
    write_csv("table_supplemental_k.csv", supp_rows)
    write_csv("table_alternate_solver_coverage.csv", slepc_rows)

    print("AUDIT COMPLETE. Key verification checks:")
    print(f"  Q1 DFX max: {global_q1_dfx_max['case']} {global_q1_dfx_max['k_label']} {global_q1_dfx_max['cluster']} res={global_q1_dfx_max['rel_res']:.6e} it={global_q1_dfx_max['iters']} ({global_q1_dfx_max['stop_basis']})")
    print(f"  Q1 AMM max: {global_q1_amm_max['case']} {global_q1_amm_max['k_str']} {global_q1_amm_max['cluster']} res={global_q1_amm_max['rel_res']:.6e} it={global_q1_amm_max['iters']} ({global_q1_amm_max['stop_basis']})")
    print(f"  Q1 cases failing 1e-8 (DFX / AMM): {len(q1_dfx_fail_cases)}/8 / {len(q1_amm_fail_cases)}/8 -> literal grade: weak")
    print(f"  Q2 available levels: {audit['summary']['q2_inventory']['total_available_q2_levels']} (4 omitted n=30 box levels; 0 available n=40 fcm levels)")
    print(f"  Q2 global all-nonrigid max: {global_q2_nr_max['case']} n={global_q2_nr_max['level_n']} {global_q2_nr_max['k_str']} {global_q2_nr_max['cluster']} res={global_q2_nr_max['rel_res']:.6e} (omitted={global_q2_nr_max['omitted_by_compare_py']})")
    print(f"  Q2 global bounding-band max: {global_q2_ed_max['case']} n={global_q2_ed_max['level_n']} {global_q2_ed_max['k_str']} {global_q2_ed_max['cluster']} res={global_q2_ed_max['rel_res']:.6e}")
    print(f"  Q2 global level-extrema max: {global_q2_ext_max['case']} n={global_q2_ext_max['level_n']} {global_q2_ext_max['edge']} {global_q2_ext_max['k_str']} res={global_q2_ext_max['rel_res']:.6e}")
    print(f"  Q2 finest-level extrema max: {global_q2_finest_ext_max['case']} n={global_q2_finest_ext_max['level_n']} {global_q2_finest_ext_max['edge']} {global_q2_finest_ext_max['k_str']} res={global_q2_finest_ext_max['rel_res']:.6e} (omitted={global_q2_finest_ext_max['omitted_by_compare_py']})")
    print(f"  SLEPc coverage: {len(slepc_present_cases)}/8 cases ({audit['summary']['alternate_solver_coverage']['total_slepc_k_points']} k-pts), missing={slepc_missing_cases}, stagnant_checked={audit['summary']['alternate_solver_coverage']['checked_points_with_block_res_gt_1e8']}, cap_checked={audit['summary']['alternate_solver_coverage']['checked_points_with_block_cap_hit']}")
    print(f"  Rigid-body separation: non_gamma_rigid={non_gamma_rigid_count}, max_rigid={max_rigid_lam:.3e}, min_nr={min_nonrigid_lam:.3e}")
    print(f"  Cap hits tabulated: {len(cap_rows)} unique (case, level, k) records")
    print(f"  Supplemental items tabulated: {len(supp_rows)} entries")


if __name__ == "__main__":
    main()
