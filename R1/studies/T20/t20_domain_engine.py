"""Unified frozen-domain competing-k solver & Sylvester inertia exclusion engine for Task T20
(Stages 3 & 4: Q2 reference levels S_ref / S_all and AMM hex8i checker levels & phases).

Strictly implements Section 4.3 of tasks/T20/ANALYSIS_PLAN.md with atomic per-pencil JSON
checkpointing and zero edits outside work/tasks/T20/.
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
import skfem_bloch as sb  # noqa: E402
import t15_solvers as t15  # noqa: E402


METHOD_A_MAX_NDOF = 120000


def _build_q2_model(a: dict[str, Any], n: int):
    nu = float(a["nu"])
    if a["model"] == "exact":
        g = a["geometry"]
        return core.ExactBoxQ2Model(g["c"], g["w"], n, nu)
    cov, sub, _ = core.export_or_load_fcm_arrays(a["case"], a["spec"], n, a["fcm_info"].get(str(n)))
    return t15.BccQ2FcmModel(cov, sub, nu=nu, qsub=2)


def _solve_single_k_q2(
    model: Any,
    a: dict[str, Any],
    n: int,
    rec: dict[str, Any],
    m_eff_lo: float,
    m_eff_hi: float,
    stratum: str,
    ck_path: Path,
    prior_reuse_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Solve & certify one Q2 (case, n, k) pencil (Method A for N <= 120k, Method B for N > 120k),
    with atomic checkpointing and optional reuse of already-qualified W2 checkpoints."""
    ex = core.load_checkpoint(ck_path)
    if ex is not None and (ex.get("qualified") or ex.get("status") == "unresolved_infeasible"):
        return ex

    k_rad = np.asarray(rec["k"], dtype=np.float64)
    k_over_pi = (k_rad / np.pi).tolist()
    nb = int(a["below_band"])
    nu = float(a["nu"])
    ndof_hist = int(rec["ndof"])

    # Reuse already-qualified W2 checkpoint if identical (case, level, k)
    if prior_reuse_dirs:
        for d in prior_reuse_dirs:
            if not d.exists():
                continue
            for p in d.glob(f"*{a['case']}_n{n}_*.json"):
                cand = core.load_checkpoint(p)
                if cand and cand.get("qualified") and cand.get("k_rad") is not None:
                    if np.allclose(cand["k_rad"], k_rad, atol=1e-9):
                        mb_lo = core.extract_mode_record(cand["solve"], nb)
                        mb_hi = core.extract_mode_record(cand["solve"], nb + 1)
                        reused = _package_q2_k_record(
                            stratum=stratum,
                            case=a["case"],
                            model_kind=a["model"],
                            n=n,
                            nu=nu,
                            nb=nb,
                            rec_hist=rec,
                            res=cand["solve"],
                            mb_lo=mb_lo,
                            mb_hi=mb_hi,
                            prior_overlap=bool(cand.get("prior_T15_qualification_overlap", False)),
                            reused_from=str(p.relative_to(T20_DIR)).replace("\\", "/"),
                        )
                        core.save_checkpoint_atomic(ck_path, reused)
                        return reused

    ok_ram, snap = core.check_ram_gate(f"{a['case']}_n{n}_{arch.k_key_str(k_rad)}")
    if not ok_ram:
        inf_rec = {
            "stratum": stratum,
            "case": a["case"],
            "model": f"q2_{a['model']}",
            "level": n,
            "phase": 0.0,
            "k_rad": k_rad.tolist(),
            "k_over_pi": k_over_pi,
            "ndof": ndof_hist,
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": f"ram_gate:{snap}",
        }
        core.save_checkpoint_atomic(ck_path, inf_rec)
        return inf_rec

    K, M, mat_info = model.reduced_matrices(k_rad)
    assert int(K.shape[0]) == ndof_hist, f"ndof mismatch {a['case']} n={n}: {K.shape[0]} vs {ndof_hist}"

    if ndof_hist <= METHOD_A_MAX_NDOF:
        E_rig = model.rigid_translation_basis()
        res = core.solve_and_certify_method_a(
            K,
            M,
            nev=nb + 4,
            nu=nu,
            k_rad=k_rad,
            E_rig=E_rig,
            expected_rigid_mass_vol=float(mat_info["density"]),
            use_real_fastpath=True,
        )
    else:
        f_lo_h = float(rec["f"][nb - 1])
        f_hi_h = float(rec["f"][nb])
        f_mid = 0.5 * (f_lo_h + f_hi_h)
        sig_lo_t = sb.f_star_to_sigma(min(f_mid, f_lo_h * 1.15 + 0.01), nu)
        sig_hi_t = sb.f_star_to_sigma(max(f_mid, f_hi_h * 0.92), nu)
        targets = [
            {"band_1based": nb, "side": "below", "lam_hint": float(rec["lam"][nb - 1]), "sigma_hint": sig_lo_t, "m_eff": m_eff_lo},
            {"band_1based": nb + 1, "side": "above", "lam_hint": float(rec["lam"][nb]), "sigma_hint": sig_hi_t, "m_eff": m_eff_hi},
        ]
        E_rig = model.rigid_translation_basis()
        res = core.solve_and_certify_method_b(
            K,
            M,
            nu=nu,
            k_rad=k_rad,
            targets=targets,
            use_real_fastpath=True,
            use_b1_mass_solve=True,
            time_cap_s=core.PER_PENCIL_CAP_S,
            E_rig=E_rig,
            expected_rigid_mass_vol=float(mat_info["density"]),
        )

    del K, M
    core.free_gc()

    if res.get("status") == "unresolved_infeasible":
        inf_rec = {
            "stratum": stratum,
            "case": a["case"],
            "model": f"q2_{a['model']}",
            "level": n,
            "phase": 0.0,
            "k_rad": k_rad.tolist(),
            "k_over_pi": k_over_pi,
            "ndof": ndof_hist,
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": res.get("reason"),
            "solve": res,
        }
        core.save_checkpoint_atomic(ck_path, inf_rec)
        return inf_rec

    mb_lo = core.extract_mode_record(res, nb)
    mb_hi = core.extract_mode_record(res, nb + 1)
    prior_ov = bool(
        a["case"] == "strut_bcc_R0.27_r0.06_nu0.342"
        and n == 16
        and (
            np.allclose(k_over_pi, [0.0, 0.0, 0.0], atol=1e-9)
            or np.allclose(k_over_pi, [0.000953, 0.000953, 0.0], atol=1e-4)
        )
    )
    payload = _package_q2_k_record(
        stratum=stratum,
        case=a["case"],
        model_kind=a["model"],
        n=n,
        nu=nu,
        nb=nb,
        rec_hist=rec,
        res=res,
        mb_lo=mb_lo,
        mb_hi=mb_hi,
        prior_overlap=prior_ov,
        mat_info=mat_info,
    )
    core.save_checkpoint_atomic(ck_path, payload)
    return payload


def _package_q2_k_record(
    stratum: str,
    case: str,
    model_kind: str,
    n: int,
    nu: float,
    nb: int,
    rec_hist: dict[str, Any],
    res: dict[str, Any],
    mb_lo: dict[str, Any],
    mb_hi: dict[str, Any],
    prior_overlap: bool = False,
    mat_info: dict[str, Any] | None = None,
    reused_from: str | None = None,
) -> dict[str, Any]:
    k_rad = np.asarray(rec_hist["k"], dtype=np.float64)
    k_over_pi = (k_rad / np.pi).tolist()

    def _side_entry(b1: int, mb: dict[str, Any]) -> dict[str, Any]:
        f_h = float(rec_hist["f"][b1 - 1])
        lam_h = float(rec_hist["lam"][b1 - 1])
        rr_h = float(rec_hist["rel_res"][b1 - 1])
        f_c = float(mb["f_star"])
        f_lo = mb["certified_f_star_lo"]
        f_hi = float(mb["certified_f_star_hi"])
        return {
            "band_1based": b1,
            "cluster_multiplicity": int(mb["cluster_multiplicity"]),
            "f_hist": f_h,
            "lam_hist": lam_h,
            "rel_res_hist": rr_h,
            "iters_hist": int(rec_hist["iters_or_nconv"]),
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
            "df_signed": f_c - f_h,
            "df_abs_max": max(abs(f_hi - f_h), abs(f_lo - f_h)) if f_lo is not None else abs(f_hi - f_h),
            "df_rel_hist_norm": (f_c - f_h) / max(f_h, 0.01),
            "certified": bool(mb.get("certified", False)),
        }

    lo_e = _side_entry(nb, mb_lo)
    hi_e = _side_entry(nb + 1, mb_hi)
    # Note: for Method A on non-Gamma near-Gamma points, an acoustic mode may have pos_valid=True/False
    # while bounding bands nb, nb+1 are fully qualified. Check both overall solve qualification and bounding-band certification.
    spec_audit = res.get("stiffness_spectrum_audit")
    spec_ok = True if not str(res.get("method", "")).startswith("MethodB") else bool(spec_audit and spec_audit.get("passed"))
    bb_qual = bool(res.get("qualified") and spec_ok and lo_e["certified"] and hi_e["certified"])
    return {
        "stratum": stratum,
        "case": case,
        "model": f"q2_{model_kind}",
        "level": n,
        "phase": 0.0,
        "nu": nu,
        "below_band": nb,
        "ndof": int(rec_hist["ndof"]),
        "k_rad": k_rad.tolist(),
        "k_over_pi": k_over_pi,
        "prior_T15_qualification_overlap": prior_overlap,
        "reused_from": reused_from,
        "method": res.get("method"),
        "qualified": bb_qual,
        "solve_qualified_all_bands": bool(res.get("qualified")),
        "stiffness_spectrum_audit": spec_audit,
        "lo": lo_e,
        "hi": hi_e,
        "max_pardiso_peak_mib": res.get("max_pardiso_peak_mib"),
        "time_s": res.get("timing_s", {}).get("total"),
        "mat_info": mat_info,
    }


def resolve_q2_level(
    a: dict[str, Any],
    n: int,
    m_eff_lo: float,
    m_eff_hi: float,
    stratum: str,
    ckpt_dir: Path,
    prior_reuse_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Execute full Section 4.3 Step 1-3 protocol on a Q2 reference level (covering BOTH S_ref and S_all)."""
    lvl_ck = ckpt_dir / f"{a['case']}_q2_n{n}_domain.json"
    ex_lvl = core.load_checkpoint(lvl_ck)
    if ex_lvl is not None and ex_lvl.get("complete"):
        print(f"  [RESUME Q2] {a['case']} n={n}: already complete.", flush=True)
        return ex_lvl

    t0 = time.perf_counter()
    nb = int(a["below_band"])
    nu = float(a["nu"])
    recs_all = arch.dedup_records(a["q2_levels"][n]["records"])
    ks_ref = a["ks_ref"]
    in_sref = [arch.k_in_list(r["k"], ks_ref) for r in recs_all]
    sref_indices = [i for i, flag in enumerate(in_sref) if flag]

    # Step 1: Identify archived extremizers on S_all and S_ref
    idx_lo_all = max(range(len(recs_all)), key=lambda i: recs_all[i]["f"][nb - 1])
    idx_hi_all = min(range(len(recs_all)), key=lambda i: recs_all[i]["f"][nb])
    must_solve = {idx_lo_all, idx_hi_all}
    if sref_indices:
        idx_lo_ref = max(sref_indices, key=lambda i: recs_all[i]["f"][nb - 1])
        idx_hi_ref = min(sref_indices, key=lambda i: recs_all[i]["f"][nb])
        must_solve.update([idx_lo_ref, idx_hi_ref])
    else:
        idx_lo_ref, idx_hi_ref = None, None

    # Also mandatory residual trigger inside S_ref: rel_res_hist(nb or nb+1) > 1e-8
    for i in sref_indices:
        if max(float(recs_all[i]["rel_res"][nb - 1]), float(recs_all[i]["rel_res"][nb])) > 1e-8:
            must_solve.add(i)

    # Check if we need to instantiate the FE model at all (maybe all k are already cached)
    k_ck_dir = ckpt_dir / "pencils_q2"
    k_ck_dir.mkdir(parents=True, exist_ok=True)

    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = _build_q2_model(a, n)
        return model

    solved: dict[int, dict[str, Any]] = {}

    def ensure_solved(i: int) -> dict[str, Any]:
        if i in solved:
            return solved[i]
        rec = recs_all[i]
        k_tag = arch.k_key_str(rec["k"])
        ck_p = k_ck_dir / f"{a['case']}_n{n}_k{i:02d}_{k_tag}.json"
        ex_k = core.load_checkpoint(ck_p)
        if ex_k is not None and (ex_k.get("qualified") or ex_k.get("status") == "unresolved_infeasible"):
            solved[i] = ex_k
            return ex_k
        m = get_model()
        out = _solve_single_k_q2(m, a, n, rec, m_eff_lo, m_eff_hi, stratum, ck_p, prior_reuse_dirs=prior_reuse_dirs)
        solved[i] = out
        print(
            f"    [Q2 solve] {a['case']} n={n} k[{i:02d}] {np.round(np.array(rec['k'])/np.pi, 4).tolist()}: "
            f"qual={out.get('qualified')}, df_lo={out.get('lo',{}).get('df_signed', float('nan')):.2e}, "
            f"df_hi={out.get('hi',{}).get('df_signed', float('nan')):.2e}, t={out.get('time_s')}s",
            flush=True,
        )
        return out

    # Step 1 solves
    for i in sorted(must_solve):
        ensure_solved(i)

    # Step 2: Mandatory proximity trigger on BOTH S_ref and S_all
    def check_proximity_triggers(domain_indices: list[int], i_lo0: int, i_hi0: int) -> list[int]:
        s_lo0 = solved[i_lo0]
        s_hi0 = solved[i_hi0]
        if not (s_lo0.get("qualified") and s_hi0.get("qualified")):
            return []
        f_lo_cert_lo = float(s_lo0["lo"]["f_lo_cert"])
        f_hi_cert_hi = float(s_hi0["hi"]["f_hi_cert"])
        f_lo_scale = float(s_lo0["lo"]["f_cert"])
        f_hi_scale = float(s_hi0["hi"]["f_cert"])
        trig = []
        for i in domain_indices:
            if i in solved:
                continue
            r = recs_all[i]
            d_lo = max(1e-3 * f_lo_scale, 0.05 * m_eff_lo, 100.0 * float(r["rel_res"][nb - 1]) * float(r["f"][nb - 1]))
            d_hi = max(1e-3 * f_hi_scale, 0.05 * m_eff_hi, 100.0 * float(r["rel_res"][nb]) * float(r["f"][nb]))
            if (f_lo_cert_lo - float(r["f"][nb - 1]) <= d_lo) or (float(r["f"][nb]) - f_hi_cert_hi <= d_hi):
                trig.append(i)
        return trig

    trig_set = set(check_proximity_triggers(list(range(len(recs_all))), idx_lo_all, idx_hi_all))
    if sref_indices and idx_lo_ref is not None and idx_hi_ref is not None:
        trig_set.update(check_proximity_triggers(sref_indices, idx_lo_ref, idx_hi_ref))
    for i in sorted(trig_set):
        ensure_solved(i)

    # Step 3: Rigorous Sylvester inertia exclusion for ALL remaining k in S_all (and S_ref)
    exclusions: dict[int, dict[str, Any]] = {}
    remaining = [i for i in range(len(recs_all)) if i not in solved]

    if remaining:
        # Reusable tight PARDISO solvers across remaining k!
        ps_real = core.PardisoRealSymNTight(piv_eps=13, max_ir=2)
        ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
        try:
            for i in remaining:
                # Recompute current certified bounds e_lo^- and e_hi^+ across solved k in S_all
                qual_solved = [solved[j] for j in solved if solved[j].get("qualified")]
                if not qual_solved:
                    exclusions[i] = {"excluded_lo": False, "excluded_hi": False, "reason": "no_qualified_anchor"}
                    continue
                e_lo_minus = max(float(s["lo"]["f_lo_cert"]) for s in qual_solved)
                e_hi_plus = min(float(s["hi"]["f_hi_cert"]) for s in qual_solved)
                # If k is inside S_ref, we must exclude against S_ref bounds specifically!
                if in_sref[i]:
                    qual_sref = [solved[j] for j in solved if j in sref_indices and solved[j].get("qualified")]
                    if qual_sref:
                        e_lo_ref_minus = max(float(s["lo"]["f_lo_cert"]) for s in qual_sref)
                        e_hi_ref_plus = min(float(s["hi"]["f_hi_cert"]) for s in qual_sref)
                        e_lo_test = min(e_lo_minus, e_lo_ref_minus)
                        e_hi_test = max(e_hi_plus, e_hi_ref_plus)
                    else:
                        e_lo_test, e_hi_test = e_lo_minus, e_hi_plus
                else:
                    e_lo_test, e_hi_test = e_lo_minus, e_hi_plus

                ok_ram, snap = core.check_ram_gate(f"excl_{a['case']}_n{n}_k{i}")
                if not ok_ram:
                    exclusions[i] = {"excluded_lo": False, "excluded_hi": False, "reason": f"ram_gate:{snap}"}
                    continue

                rec = recs_all[i]
                k_rad = np.asarray(rec["k"], dtype=np.float64)
                m = get_model()
                K, M, _ = m.reduced_matrices(k_rad)
                sig_lo = sb.f_star_to_sigma(e_lo_test, nu)
                sig_hi = sb.f_star_to_sigma(e_hi_test, nu)
                in_res = core.sylvester_inertia_single_k(
                    K, M, [sig_lo, sig_hi], k_rad, ps_real=ps_real, ps_cplx=ps_cplx, use_real_fastpath=True, piv_eps=13
                )
                del K, M
                st_lo, st_hi = in_res[0], in_res[1]
                ex_lo = bool(st_lo["valid"] and st_lo["n_neg_complex"] == nb)
                ex_hi = bool(st_hi["valid"] and st_hi["n_neg_complex"] == nb)
                if (not ex_lo) or (not ex_hi):
                    # Live competitor (or invalid inertia) -> promote immediately to full certified solve!
                    print(
                        f"    [PROMOTE] {a['case']} n={n} k[{i:02d}]: n_neg=({st_lo['n_neg_complex']}, {st_hi['n_neg_complex']}) vs nb={nb}",
                        flush=True,
                    )
                    ensure_solved(i)
                else:
                    exclusions[i] = {
                        "k_over_pi": (k_rad / np.pi).tolist(),
                        "in_sref": bool(in_sref[i]),
                        "f_lo_test": e_lo_test,
                        "f_hi_test": e_hi_test,
                        "st_lo": st_lo,
                        "st_hi": st_hi,
                        "excluded_lo": True,
                        "excluded_hi": True,
                    }
        finally:
            ps_real.free()
            ps_cplx.free()

    if model is not None:
        del model
        core.free_gc()

    def summarize_domain(domain_indices: list[int], dom_name: str) -> dict[str, Any]:
        if not domain_indices:
            return {"domain": dom_name, "n_k": 0, "competing_k_resolved": False}
        dom_solved = [solved[i] for i in domain_indices if i in solved]
        dom_excl = [exclusions[i] for i in domain_indices if i in exclusions]
        all_solved_qual = all(s.get("qualified") for s in dom_solved)
        all_excl_ok = all(e.get("excluded_lo") and e.get("excluded_hi") for e in dom_excl)
        all_accounted = (len(dom_solved) + len(dom_excl)) == len(domain_indices)
        resolved = bool(dom_solved and all_solved_qual and all_excl_ok and all_accounted)

        # Archived boundary on domain
        i_lo_h = max(domain_indices, key=lambda i: recs_all[i]["f"][nb - 1])
        i_hi_h = min(domain_indices, key=lambda i: recs_all[i]["f"][nb])
        e_lo_hist = float(recs_all[i_lo_h]["f"][nb - 1])
        e_hi_hist = float(recs_all[i_hi_h]["f"][nb])
        k_lo_hist = (np.asarray(recs_all[i_lo_h]["k"]) / np.pi).tolist()
        k_hi_hist = (np.asarray(recs_all[i_hi_h]["k"]) / np.pi).tolist()

        if resolved:
            e_lo_minus = max(float(s["lo"]["f_lo_cert"]) for s in dom_solved)
            e_lo_plus = max(float(s["lo"]["f_hi_cert"]) for s in dom_solved)
            s_lo_best = max(dom_solved, key=lambda s: float(s["lo"]["f_cert"]))
            e_lo_cert = float(s_lo_best["lo"]["f_cert"])
            k_lo_cert = s_lo_best["k_over_pi"]
            lo_overlap = sum(1 for s in dom_solved if float(s["lo"]["f_hi_cert"]) >= e_lo_minus) > 1
            lo_ext_changed = not np.allclose(k_lo_cert, k_lo_hist, atol=1e-7)

            e_hi_minus = min(float(s["hi"]["f_lo_cert"]) for s in dom_solved)
            e_hi_plus = min(float(s["hi"]["f_hi_cert"]) for s in dom_solved)
            s_hi_best = min(dom_solved, key=lambda s: float(s["hi"]["f_cert"]))
            e_hi_cert = float(s_hi_best["hi"]["f_cert"])
            k_hi_cert = s_hi_best["k_over_pi"]
            hi_overlap = sum(1 for s in dom_solved if float(s["hi"]["f_lo_cert"]) <= e_hi_plus) > 1
            hi_ext_changed = not np.allclose(k_hi_cert, k_hi_hist, atol=1e-7)

            lo_block = {
                "e_hist": e_lo_hist,
                "k_hist_over_pi": k_lo_hist,
                "e_cert": e_lo_cert,
                "e_lo_cert": e_lo_minus,
                "e_hi_cert": e_lo_plus,
                "u_idx": 0.5 * (e_lo_plus - e_lo_minus),
                "k_cert_over_pi": k_lo_cert,
                "de_signed": e_lo_cert - e_lo_hist,
                "de_abs_max": max(abs(e_lo_plus - e_lo_hist), abs(e_lo_minus - e_lo_hist)),
                "extremizer_changed": bool(lo_ext_changed),
                "competing_k_overlap": bool(lo_overlap),
            }
            hi_block = {
                "e_hist": e_hi_hist,
                "k_hist_over_pi": k_hi_hist,
                "e_cert": e_hi_cert,
                "e_lo_cert": e_hi_minus,
                "e_hi_cert": e_hi_plus,
                "u_idx": 0.5 * (e_hi_plus - e_hi_minus),
                "k_cert_over_pi": k_hi_cert,
                "de_signed": e_hi_cert - e_hi_hist,
                "de_abs_max": max(abs(e_hi_plus - e_hi_hist), abs(e_hi_minus - e_hi_hist)),
                "extremizer_changed": bool(hi_ext_changed),
                "competing_k_overlap": bool(hi_overlap),
            }
        else:
            lo_block = {"e_hist": e_lo_hist, "k_hist_over_pi": k_lo_hist}
            hi_block = {"e_hist": e_hi_hist, "k_hist_over_pi": k_hi_hist}

        return {
            "domain": dom_name,
            "n_k": len(domain_indices),
            "n_solved": len(dom_solved),
            "n_solved_qualified": sum(1 for s in dom_solved if s.get("qualified")),
            "n_inertia_excluded": len(dom_excl),
            "competing_k_resolved": resolved,
            "lo": lo_block,
            "hi": hi_block,
        }

    out = {
        "stratum": stratum,
        "case": a["case"],
        "model": f"q2_{a['model']}",
        "level": n,
        "complete": True,
        "S_ref": summarize_domain(sref_indices, "S_ref"),
        "S_all": summarize_domain(list(range(len(recs_all))), "S_all"),
        "solved_k": {str(i): solved[i] for i in sorted(solved)},
        "excluded_k": {str(i): exclusions[i] for i in sorted(exclusions)},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    core.save_checkpoint_atomic(lvl_ck, out)
    print(
        f"  [Q2 DONE] {a['case']} n={n}: S_ref resolved={out['S_ref']['competing_k_resolved']} "
        f"({out['S_ref']['n_solved']} solved, {out['S_ref']['n_inertia_excluded']} excl), "
        f"S_all resolved={out['S_all']['competing_k_resolved']} "
        f"({out['S_all']['n_solved']} solved, {out['S_all']['n_inertia_excluded']} excl) in {out['elapsed_s']:.1f}s",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# AMM hex8i checker domain engine (claim counts + K37 screening + edge_k_kept + phases)
# ---------------------------------------------------------------------------
def _solve_amm_single_k(
    model: core.AmmHex8iModel,
    case: str,
    n: int,
    phase: float,
    nb: int,
    nu: float,
    k_rad: np.ndarray,
    f_lo_hint: float,
    f_hi_hint: float,
    m_eff_lo: float,
    m_eff_hi: float,
    ck_path: Path,
    sides: tuple[str, ...] = ("lo", "hi"),
) -> dict[str, Any]:
    ex = core.load_checkpoint(ck_path)
    if ex is not None and (ex.get("qualified") or ex.get("status") == "unresolved_infeasible"):
        return ex

    k_over_pi = (k_rad / np.pi).tolist()
    ndof = int(model.setup_info["n_dofs_reduced"])
    ok_ram, snap = core.check_ram_gate(f"amm_{case}_n{n}_ph{phase}_{arch.k_key_str(k_rad)}")
    if not ok_ram:
        inf_rec = {
            "case": case,
            "model": "amm_hex8i",
            "level": n,
            "phase": phase,
            "k_rad": k_rad.tolist(),
            "k_over_pi": k_over_pi,
            "ndof": ndof,
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": f"ram_gate:{snap}",
        }
        core.save_checkpoint_atomic(ck_path, inf_rec)
        return inf_rec

    K, M, mat_info = model.reduced_matrices(k_rad)
    # Use Method B for large AMM meshes (or when only gap-bounding bands nb, nb+1 are needed at N > 30,000 for speed!)
    # Wait: Section 4.2 says Method A for N <= 120k, Method B for N > 120k. Follow Section 4.2 strictly!
    if ndof <= METHOD_A_MAX_NDOF:
        E_rig = model.rigid_translation_basis()
        res = core.solve_and_certify_method_a(
            K,
            M,
            nev=nb + 4,
            nu=nu,
            k_rad=k_rad,
            E_rig=E_rig,
            expected_rigid_mass_vol=model.density,
            use_real_fastpath=True,
        )
    else:
        sig_mid = sb.f_star_to_sigma(0.5 * (f_lo_hint + f_hi_hint), nu)
        targets = []
        if "lo" in sides:
            targets.append(
                {"band_1based": nb, "side": "below", "lam_hint": sb.f_star_to_sigma(f_lo_hint, nu), "sigma_hint": sig_mid, "m_eff": m_eff_lo}
            )
        if "hi" in sides:
            targets.append(
                {"band_1based": nb + 1, "side": "above", "lam_hint": sb.f_star_to_sigma(f_hi_hint, nu), "sigma_hint": sig_mid, "m_eff": m_eff_hi}
            )
        E_rig = model.rigid_translation_basis()
        res = core.solve_and_certify_method_b(
            K,
            M,
            nu=nu,
            k_rad=k_rad,
            targets=targets,
            use_real_fastpath=True,
            use_b1_mass_solve=True,
            time_cap_s=core.PER_PENCIL_CAP_S,
            E_rig=E_rig,
            expected_rigid_mass_vol=model.density,
        )

    del K, M
    core.free_gc()

    if res.get("status") == "unresolved_infeasible":
        inf_rec = {
            "case": case,
            "model": "amm_hex8i",
            "level": n,
            "phase": phase,
            "k_rad": k_rad.tolist(),
            "k_over_pi": k_over_pi,
            "ndof": ndof,
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": res.get("reason"),
        }
        core.save_checkpoint_atomic(ck_path, inf_rec)
        return inf_rec

    def _extract_side(b1: int) -> dict[str, Any] | None:
        try:
            mb = core.extract_mode_record(res, b1)
        except KeyError:
            return None
        return {
            "band_1based": b1,
            "cluster_multiplicity": int(mb["cluster_multiplicity"]),
            "f_cert": float(mb["f_star"]),
            "f_lo_cert": mb["certified_f_star_lo"],
            "f_hi_cert": float(mb["certified_f_star_hi"]),
            "u_idx": mb["certified_f_star_halfwidth"],
            "lam_cert": float(mb["lam"]),
            "lam_lo_cert": float(mb["certified_lam_lo"]),
            "lam_hi_cert": float(mb["certified_lam_hi"]),
            "positive_lower_bound_validated": bool(mb["positive_lower_bound_validated"]),
            "rel_res_K": float(mb["rel_res_K"]),
            "backward_err": float(mb["backward_err"]),
            "comp_backward_err": float(mb["comp_backward_err"]),
            "float64_cancel_scale": float(mb["float64_cancel_scale"]),
            "certified": bool(mb.get("certified", False)),
        }

    lo_e = _extract_side(nb) if "lo" in sides else None
    hi_e = _extract_side(nb + 1) if "hi" in sides else None
    spec_audit = res.get("stiffness_spectrum_audit")
    spec_ok = True if not str(res.get("method", "")).startswith("MethodB") else bool(spec_audit and spec_audit.get("passed"))
    bb_qual = bool(
        res.get("qualified")
        and spec_ok
        and (lo_e is None or lo_e["certified"])
        and (hi_e is None or hi_e["certified"])
    )
    payload = {
        "case": case,
        "model": "amm_hex8i",
        "level": n,
        "phase": phase,
        "nu": nu,
        "below_band": nb,
        "ndof": ndof,
        "k_rad": k_rad.tolist(),
        "k_over_pi": k_over_pi,
        "method": res.get("method"),
        "qualified": bb_qual,
        "stiffness_spectrum_audit": spec_audit,
        "lo": lo_e,
        "hi": hi_e,
        "max_pardiso_peak_mib": res.get("max_pardiso_peak_mib"),
        "time_s": res.get("timing_s", {}).get("total"),
        "mat_info": mat_info,
    }
    core.save_checkpoint_atomic(ck_path, payload)
    return payload


def resolve_amm_checker(
    a: dict[str, Any],
    m_eff_lo: float,
    m_eff_hi: float,
    stratum: str,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Full Section 4.3 AMM hex8i checker re-verification for one case:
      - Claim-count tight PARDISO inertia re-verification over all 37 k at n1, n2
      - Certified gap edges + competing-k inertia exclusion over K37 at n1, n2
      - edge_k_kept stability audit at n2
      - Certified edges on edge_k_kept at n3 and at n2 phases 0.25, 0.5
    """
    case = a["case"]
    amm_ck = ckpt_dir / f"{case}_amm_checker.json"
    ex_amm = core.load_checkpoint(amm_ck)
    if ex_amm is not None and ex_amm.get("complete"):
        print(f"  [RESUME AMM] {case}: already complete.", flush=True)
        return ex_amm

    t0 = time.perf_counter()
    nb = int(a["below_band"])
    nu = float(a["nu"])
    f_lo_claim, f_hi_claim = float(a["claim"][0]), float(a["claim"][1])
    sig_zero = sb.f_star_to_sigma(1e-3, nu)
    sig_claim_lo = sb.f_star_to_sigma(f_lo_claim, nu)
    sig_claim_hi = sb.f_star_to_sigma(f_hi_claim, nu)

    ks_37 = core.reconstruct_k37(a)
    n1, n2, n3 = a["amm_ns"]
    n_ph = a["amm_phase_n"]
    amm_edges_hist = a["amm"].get("edges")
    amm_ph_hist = a["amm"].get("phase_edges")
    edge_k_kept = a["amm"].get("edge_k_kept")

    k_ck_dir = ckpt_dir / "pencils_amm"
    k_ck_dir.mkdir(parents=True, exist_ok=True)

    # Helper to find index in ks_37 matching k_over_pi
    def find_k37_indices(k_list_over_pi: list[list[float]]) -> list[int]:
        idxs = []
        for kp in k_list_over_pi:
            target = np.asarray(kp, dtype=np.float64) * np.pi
            dists = [float(np.linalg.norm(ks_37[i] - target)) for i in range(len(ks_37))]
            best_i = int(np.argmin(dists))
            if dists[best_i] > 1e-2:
                raise RuntimeError(f"Cannot locate kept k {kp} in K37 for {case} (min dist {dists[best_i]})")
            if best_i not in idxs:
                idxs.append(best_i)
        return idxs

    # High-symmetry vertex indices in K37 (G, X, M, R are always in kpath(4))
    sym_idxs = [i for i in range(len(ks_37)) if arch.is_real_vertex_k(ks_37[i])]
    # Deduplicate sym_idxs by k value
    uniq_sym_idxs: list[int] = []
    seen_sym: set[tuple[float, ...]] = set()
    for i in sym_idxs:
        kk = tuple(np.round(ks_37[i], 9).tolist())
        if kk not in seen_sym:
            seen_sym.add(kk)
            uniq_sym_idxs.append(i)

    # Deduplicate K37 indices (preserve first occurrence, since kpath(4) repeats G and X!)
    uniq_k37_idxs: list[int] = []
    seen_k37: set[tuple[float, ...]] = set()
    for i in range(len(ks_37)):
        kk = tuple(np.round(ks_37[i], 9).tolist())
        if kk not in seen_k37:
            seen_k37.add(kk)
            uniq_k37_idxs.append(i)

    level_results: dict[str, Any] = {}
    claim_counts_summary: dict[str, Any] = {}

    # --- Counted levels n1, n2 ---
    for n in (n1, n2):
        lvl_ck = ckpt_dir / f"{case}_amm_n{n}_ph0.json"
        ex_l = core.load_checkpoint(lvl_ck)
        if ex_l is not None and ex_l.get("complete"):
            print(f"  [RESUME AMM lvl] {case} n={n}", flush=True)
            level_results[str(n)] = ex_l
            claim_counts_summary[str(n)] = ex_l["claim_counts"]
            continue

        tl0 = time.perf_counter()
        model = core.AmmHex8iModel(a["spec"], n=n, nu=nu, phase=0.0)
        ndof = int(model.setup_info["n_dofs_reduced"])

        # Step 4a: Tight PARDISO claim-count re-verification across all unique K37
        ps_real = core.PardisoRealSymNTight(piv_eps=13, max_ir=2)
        ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
        n_fail_tight = 0
        all_counts_valid = True
        gamma_rigid_cnt = None
        fail_records: list[dict[str, Any]] = []
        try:
            for i in uniq_k37_idxs:
                k_rad = ks_37[i]
                K, M, _ = model.reduced_matrices(k_rad)
                sigs = [sig_zero, sig_claim_lo, sig_claim_hi] if sb.is_gamma_wavevector(k_rad) else [sig_claim_lo, sig_claim_hi]
                res_in = core.sylvester_inertia_single_k(
                    K, M, sigs, k_rad, ps_real=ps_real, ps_cplx=ps_cplx, use_real_fastpath=True, piv_eps=13
                )
                del K, M
                if sb.is_gamma_wavevector(k_rad):
                    g_st, lo_st, hi_st = res_in
                    gamma_rigid_cnt = int(g_st["n_neg_complex"])
                    all_counts_valid &= bool(g_st["valid"] and lo_st["valid"] and hi_st["valid"])
                    if gamma_rigid_cnt != 3:
                        n_fail_tight += 1
                        fail_records.append({"k_over_pi": (k_rad / np.pi).tolist(), "reason": f"gamma_rigid={gamma_rigid_cnt}"})
                else:
                    lo_st, hi_st = res_in
                    all_counts_valid &= bool(lo_st["valid"] and hi_st["valid"])
                if not (lo_st["n_neg_complex"] == nb and hi_st["n_neg_complex"] == nb):
                    n_fail_tight += 1
                    fail_records.append(
                        {
                            "k_over_pi": (k_rad / np.pi).tolist(),
                            "below_lo": int(lo_st["n_neg_complex"]),
                            "below_hi": int(hi_st["n_neg_complex"]),
                        }
                    )
        finally:
            ps_real.free()
            ps_cplx.free()

        cc_rec = {
            "n": n,
            "ndof": ndof,
            "n_unique_k": len(uniq_k37_idxs),
            "gamma_rigid_count": gamma_rigid_cnt,
            "all_counts_valid": all_counts_valid,
            "n_failures_unique_k": n_fail_tight,
            "passed": bool(all_counts_valid and n_fail_tight == 0),
            "failures_sample": fail_records[:10],
        }
        claim_counts_summary[str(n)] = cc_rec

        # Step 4b: Certified edges & competing-k exclusion over K37 (if archived edges exist)
        if amm_edges_hist is None or str(n) not in amm_edges_hist:
            lvl_out = {
                "case": case,
                "level": n,
                "phase": 0.0,
                "ndof": ndof,
                "complete": True,
                "claim_counts": cc_rec,
                "edges_computed": False,
                "elapsed_s": round(time.perf_counter() - tl0, 2),
            }
            core.save_checkpoint_atomic(lvl_ck, lvl_out)
            level_results[str(n)] = lvl_out
            del model
            core.free_gc()
            print(f"  [AMM lvl] {case} n={n}: claim_passed={cc_rec['passed']} (n_fail={n_fail_tight}, no edge search).", flush=True)
            continue

        e_lo_hist, e_hi_hist = float(amm_edges_hist[str(n)][0]), float(amm_edges_hist[str(n)][1])
        seed_idxs = set(uniq_sym_idxs)
        if edge_k_kept:
            seed_idxs.update(find_k37_indices(edge_k_kept.get("lo", [])))
            seed_idxs.update(find_k37_indices(edge_k_kept.get("hi", [])))

        solved_k: dict[int, dict[str, Any]] = {}
        for i in sorted(seed_idxs):
            ck_p = k_ck_dir / f"{case}_n{n}_ph0_k{i:02d}_{arch.k_key_str(ks_37[i])}.json"
            solved_k[i] = _solve_amm_single_k(
                model, case, n, 0.0, nb, nu, ks_37[i], e_lo_hist, e_hi_hist, m_eff_lo, m_eff_hi, ck_p
            )

        # Screen all remaining unique k in K37 via tight Sylvester inertia
        # Note: at n2, also check if any unsolved k could displace the 2nd-best k in edge_k_kept if len(kept)==2!
        excl_k: dict[int, dict[str, Any]] = {}
        rem_idxs = [i for i in uniq_k37_idxs if i not in solved_k]
        ps_real = core.PardisoRealSymNTight(piv_eps=13, max_ir=2)
        ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
        try:
            for i in rem_idxs:
                q_s = [solved_k[j] for j in solved_k if solved_k[j].get("qualified")]
                if not q_s:
                    excl_k[i] = {"excluded_lo": False, "excluded_hi": False, "reason": "no_anchor"}
                    continue
                e_lo_m = max(float(s["lo"]["f_lo_cert"]) for s in q_s)
                e_hi_p = min(float(s["hi"]["f_hi_cert"]) for s in q_s)
                K, M, _ = model.reduced_matrices(ks_37[i])
                st_lo, st_hi = core.sylvester_inertia_single_k(
                    K,
                    M,
                    [sb.f_star_to_sigma(e_lo_m, nu), sb.f_star_to_sigma(e_hi_p, nu)],
                    ks_37[i],
                    ps_real=ps_real,
                    ps_cplx=ps_cplx,
                    use_real_fastpath=True,
                    piv_eps=13,
                )
                del K, M
                ex_lo = bool(st_lo["valid"] and st_lo["n_neg_complex"] == nb)
                ex_hi = bool(st_hi["valid"] and st_hi["n_neg_complex"] == nb)
                if (not ex_lo) or (not ex_hi):
                    ck_p = k_ck_dir / f"{case}_n{n}_ph0_k{i:02d}_{arch.k_key_str(ks_37[i])}.json"
                    solved_k[i] = _solve_amm_single_k(
                        model, case, n, 0.0, nb, nu, ks_37[i], e_lo_hist, e_hi_hist, m_eff_lo, m_eff_hi, ck_p
                    )
                else:
                    excl_k[i] = {
                        "k_over_pi": (ks_37[i] / np.pi).tolist(),
                        "f_lo_test": e_lo_m,
                        "f_hi_test": e_hi_p,
                        "st_lo": st_lo,
                        "st_hi": st_hi,
                        "excluded_lo": True,
                        "excluded_hi": True,
                    }
        finally:
            ps_real.free()
            ps_cplx.free()

        del model
        core.free_gc()

        all_q = all(s.get("qualified") for s in solved_k.values())
        all_ex = all(e.get("excluded_lo") and e.get("excluded_hi") for e in excl_k.values())
        resolved = bool(solved_k and all_q and all_ex and (len(solved_k) + len(excl_k) == len(uniq_k37_idxs)))

        s_vals = list(solved_k.values())
        e_lo_m = max(float(s["lo"]["f_lo_cert"]) for s in s_vals) if resolved else None
        e_lo_p = max(float(s["lo"]["f_hi_cert"]) for s in s_vals) if resolved else None
        s_lo_best = max(s_vals, key=lambda s: float(s["lo"]["f_cert"])) if resolved else None
        e_hi_m = min(float(s["hi"]["f_lo_cert"]) for s in s_vals) if resolved else None
        e_hi_p = min(float(s["hi"]["f_hi_cert"]) for s in s_vals) if resolved else None
        s_hi_best = min(s_vals, key=lambda s: float(s["hi"]["f_cert"])) if resolved else None

        # edge_k_kept stability check at n == n2
        kept_stable = None
        if n == n2 and resolved and edge_k_kept:
            kept_lo_idxs = find_k37_indices(edge_k_kept.get("lo", []))
            kept_hi_idxs = find_k37_indices(edge_k_kept.get("hi", []))
            # Check that certified extremizer at n2 lies inside archived edge_k_kept (and no outside k overlaps its certified interval)
            lo_best_i = max(solved_k.keys(), key=lambda j: float(solved_k[j]["lo"]["f_cert"]))
            hi_best_i = min(solved_k.keys(), key=lambda j: float(solved_k[j]["hi"]["f_cert"]))
            lo_outside_overlap = any(
                float(solved_k[j]["lo"]["f_hi_cert"]) >= e_lo_m for j in solved_k if j not in kept_lo_idxs
            )
            hi_outside_overlap = any(
                float(solved_k[j]["hi"]["f_lo_cert"]) <= e_hi_p for j in solved_k if j not in kept_hi_idxs
            )
            kept_stable = {
                "lo_best_in_kept": bool(lo_best_i in kept_lo_idxs),
                "hi_best_in_kept": bool(hi_best_i in kept_hi_idxs),
                "lo_outside_overlap": bool(lo_outside_overlap),
                "hi_outside_overlap": bool(hi_outside_overlap),
                "stable": bool(
                    (lo_best_i in kept_lo_idxs)
                    and (hi_best_i in kept_hi_idxs)
                    and (not lo_outside_overlap)
                    and (not hi_outside_overlap)
                ),
            }

        lvl_out = {
            "case": case,
            "level": n,
            "phase": 0.0,
            "ndof": ndof,
            "complete": True,
            "claim_counts": cc_rec,
            "edges_computed": True,
            "n_k": len(uniq_k37_idxs),
            "n_solved": len(solved_k),
            "n_inertia_excluded": len(excl_k),
            "competing_k_resolved": resolved,
            "edge_k_kept_stability": kept_stable,
            "lo": {
                "e_hist": e_lo_hist,
                "e_cert": float(s_lo_best["lo"]["f_cert"]) if resolved else None,
                "e_lo_cert": e_lo_m,
                "e_hi_cert": e_lo_p,
                "u_idx": 0.5 * (e_lo_p - e_lo_m) if resolved else None,
                "k_cert_over_pi": s_lo_best["k_over_pi"] if resolved else None,
                "de_signed": (float(s_lo_best["lo"]["f_cert"]) - e_lo_hist) if resolved else None,
                "de_abs_max": max(abs(e_lo_p - e_lo_hist), abs(e_lo_m - e_lo_hist)) if resolved else None,
            },
            "hi": {
                "e_hist": e_hi_hist,
                "e_cert": float(s_hi_best["hi"]["f_cert"]) if resolved else None,
                "e_lo_cert": e_hi_m,
                "e_hi_cert": e_hi_p,
                "u_idx": 0.5 * (e_hi_p - e_hi_m) if resolved else None,
                "k_cert_over_pi": s_hi_best["k_over_pi"] if resolved else None,
                "de_signed": (float(s_hi_best["hi"]["f_cert"]) - e_hi_hist) if resolved else None,
                "de_abs_max": max(abs(e_hi_p - e_hi_hist), abs(e_hi_m - e_hi_hist)) if resolved else None,
            },
            "solved_k": {str(i): solved_k[i] for i in sorted(solved_k)},
            "excluded_k": {str(i): excl_k[i] for i in sorted(excl_k)},
            "elapsed_s": round(time.perf_counter() - tl0, 2),
        }
        core.save_checkpoint_atomic(lvl_ck, lvl_out)
        level_results[str(n)] = lvl_out
        print(
            f"  [AMM lvl] {case} n={n}: resolved={resolved}, de_lo={lvl_out['lo']['de_signed']:.2e}, "
            f"de_hi={lvl_out['hi']['de_signed']:.2e}, t={lvl_out['elapsed_s']:.1f}s",
            flush=True,
        )

    # --- Edge-only level n3 and phases 0.25, 0.5 at n_ph (if archived edges exist) ---
    phase_results: dict[str, Any] = {}
    if amm_edges_hist is not None and edge_k_kept is not None:
        kept_lo_idxs = find_k37_indices(edge_k_kept["lo"])
        kept_hi_idxs = find_k37_indices(edge_k_kept["hi"])
        kept_union = sorted(set(kept_lo_idxs) | set(kept_hi_idxs))

        def run_edge_only(n_val: int, ph_val: float, e_lo_h: float, e_hi_h: float, label: str) -> dict[str, Any]:
            e_ck = ckpt_dir / f"{case}_amm_{label}.json"
            ex_e = core.load_checkpoint(e_ck)
            if ex_e is not None and ex_e.get("complete"):
                print(f"  [RESUME AMM {label}] {case}", flush=True)
                return ex_e
            te0 = time.perf_counter()
            model = core.AmmHex8iModel(a["spec"], n=n_val, nu=nu, phase=ph_val)
            ndof = int(model.setup_info["n_dofs_reduced"])
            sols: dict[int, dict[str, Any]] = {}
            for i in kept_union:
                sides = tuple(s for s, lst in (("lo", kept_lo_idxs), ("hi", kept_hi_idxs)) if i in lst)
                ck_p = k_ck_dir / f"{case}_{label}_k{i:02d}_{arch.k_key_str(ks_37[i])}.json"
                sols[i] = _solve_amm_single_k(
                    model, case, n_val, ph_val, nb, nu, ks_37[i], e_lo_h, e_hi_h, m_eff_lo, m_eff_hi, ck_p, sides=sides
                )
            del model
            core.free_gc()

            lo_sols = [sols[i] for i in kept_lo_idxs]
            hi_sols = [sols[i] for i in kept_hi_idxs]
            ok_lo = all(s.get("qualified") and s.get("lo") is not None for s in lo_sols)
            ok_hi = all(s.get("qualified") and s.get("hi") is not None for s in hi_sols)
            resolved = bool(ok_lo and ok_hi)
            if resolved:
                e_lo_m = max(float(s["lo"]["f_lo_cert"]) for s in lo_sols)
                e_lo_p = max(float(s["lo"]["f_hi_cert"]) for s in lo_sols)
                s_lo_b = max(lo_sols, key=lambda s: float(s["lo"]["f_cert"]))
                e_hi_m = min(float(s["hi"]["f_lo_cert"]) for s in hi_sols)
                e_hi_p = min(float(s["hi"]["f_hi_cert"]) for s in hi_sols)
                s_hi_b = min(hi_sols, key=lambda s: float(s["hi"]["f_cert"]))
                lo_d = {
                    "e_hist": e_lo_h,
                    "e_cert": float(s_lo_b["lo"]["f_cert"]),
                    "e_lo_cert": e_lo_m,
                    "e_hi_cert": e_lo_p,
                    "u_idx": 0.5 * (e_lo_p - e_lo_m),
                    "k_cert_over_pi": s_lo_b["k_over_pi"],
                    "de_signed": float(s_lo_b["lo"]["f_cert"]) - e_lo_h,
                    "de_abs_max": max(abs(e_lo_p - e_lo_h), abs(e_lo_m - e_lo_h)),
                }
                hi_d = {
                    "e_hist": e_hi_h,
                    "e_cert": float(s_hi_b["hi"]["f_cert"]),
                    "e_lo_cert": e_hi_m,
                    "e_hi_cert": e_hi_p,
                    "u_idx": 0.5 * (e_hi_p - e_hi_m),
                    "k_cert_over_pi": s_hi_b["k_over_pi"],
                    "de_signed": float(s_hi_b["hi"]["f_cert"]) - e_hi_h,
                    "de_abs_max": max(abs(e_hi_p - e_hi_h), abs(e_hi_m - e_hi_h)),
                }
            else:
                lo_d = {"e_hist": e_lo_h}
                hi_d = {"e_hist": e_hi_h}
            out_e = {
                "case": case,
                "label": label,
                "level": n_val,
                "phase": ph_val,
                "ndof": ndof,
                "complete": True,
                "n_k": len(kept_union),
                "n_solved": len(sols),
                "n_inertia_excluded": 0,
                "competing_k_resolved": resolved,
                "lo": lo_d,
                "hi": hi_d,
                "solved_k": {str(i): sols[i] for i in sorted(sols)},
                "elapsed_s": round(time.perf_counter() - te0, 2),
            }
            core.save_checkpoint_atomic(e_ck, out_e)
            print(
                f"  [AMM {label}] {case} n={n_val} ph={ph_val}: resolved={resolved}, "
                f"de_lo={lo_d.get('de_signed', float('nan')):.2e}, de_hi={hi_d.get('de_signed', float('nan')):.2e}, "
                f"t={out_e['elapsed_s']:.1f}s",
                flush=True,
            )
            return out_e

        # n3 at phase 0.0
        level_results[str(n3)] = run_edge_only(
            n3, 0.0, float(amm_edges_hist[str(n3)][0]), float(amm_edges_hist[str(n3)][1]), f"n{n3}_ph0"
        )
        # phases 0.25 and 0.5 at n_ph (phase 0.0 is level_results[str(n_ph)])
        if amm_ph_hist and len(amm_ph_hist) >= 3:
            phase_results["0.25"] = run_edge_only(
                n_ph, 0.25, float(amm_ph_hist[1][0]), float(amm_ph_hist[1][1]), f"n{n_ph}_ph025"
            )
            phase_results["0.5"] = run_edge_only(
                n_ph, 0.5, float(amm_ph_hist[2][0]), float(amm_ph_hist[2][1]), f"n{n_ph}_ph050"
            )

    out_amm = {
        "stratum": stratum,
        "case": case,
        "complete": True,
        "amm_ns": [n1, n2, n3],
        "amm_phase_n": n_ph,
        "claim_counts": claim_counts_summary,
        "levels": level_results,
        "phases": phase_results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    core.save_checkpoint_atomic(amm_ck, out_amm)
    return out_amm
