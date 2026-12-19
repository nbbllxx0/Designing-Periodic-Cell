"""Task X0_1 Stage 1: Independent Synchronized (2,3,4) Conforming Q2 References on S_dense^(0).

Executes the exact T21 five-gate complex-2N reference protocol (ANALYSIS_PLAN.md Sections 5.1 & 7.1):
  - Unconditional complex-2N Hermitian formulation (PardisoHermitian2NTight piv_eps=13,
    PardisoHermitian2NSPD piv_eps=14, block_krylov_tight, real-symmetric fast path disabled).
  - Phase A (m_bar = 2 search): certify {Gamma, X, M, R} with nev=12 (verifying bands 1-12 gap),
    screen base pool kpath(8) union ibz_interior(40, 20261211) union ibz_interior(10, 0),
    run 3-round 26-direction local pattern search from top 3 distinct starts per edge (>= 0.05*pi),
    and form S_carried(c) and S_dense^(0)(c).
  - Phase B (3-level carried certification): certify all k in S_carried(c) across m_bar in {2, 3, 4}.
  - Phase C (3-level S_dense^(0) screening + promotion + 3-level back-eval): screen every
    remaining k in S_dense^(0)(c) \\ S_carried(c) across ALL 3 levels by tight complex-2N Sylvester
    inertia at e_lo^- - Delta_screen and e_hi^+ + Delta_screen, promoting and 3-level
    back-evaluating every unexcluded competitor.
  - 100% atomic per-pencil and per-screening checkpointing under tasks/T08/checkpoints/stage1_q2/.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

X01_DIR = Path(__file__).resolve().parent
if str(X01_DIR) not in sys.path:
    sys.path.insert(0, str(X01_DIR))

import numpy as np  # noqa: E402
import x01_core as c08  # noqa: E402
import skfem_bloch as sb  # noqa: E402
import t15_solvers as t15  # noqa: E402
import t20_core as core20  # noqa: E402
import fit_and_regrade as far03  # noqa: E402


CK_ROOT = c08.X01_DIR / "checkpoints" / "stage1_q2"


def solve_q2_pencil_certified(
    *,
    cell: dict[str, Any],
    m_bar: int,
    k_rad: np.ndarray,
    k_index: int,
    k_label_str: str,
    model: c08.SyncBoxQ2Model,
    nev: int,
    time_cap_s: float = c08.PER_PENCIL_CAP_S,
) -> dict[str, Any]:
    """Unconditional complex-2N Method A certified eigensolve matching T21 contract exactly."""
    cid = cell["cell_id"]
    nu = float(cell["nu"])
    nb = c08.BELOW_BAND

    ok_ram, snap = c08.check_ram_gate(f"Stage1_{cid}_m{m_bar}_k{k_index}")
    if not ok_ram:
        return {
            "cell_id": cid,
            "stratum": cell["stratum"],
            "model": "sync_Q2_hex27",
            "level": int(m_bar),
            "nu": nu,
            "below_band": nb,
            "k_index": int(k_index),
            "k_label": k_label_str,
            "k_rad": [float(x) for x in k_rad],
            "k_over_pi": [float(x / np.pi) for x in k_rad],
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": f"ram_gate:{snap}",
        }

    K, M, mat_info = model.reduced_matrices(k_rad)
    N = int(K.shape[0])
    k_herm_rel = float(mat_info["K_hermitian_raw"]["max_rel_err"])
    m_herm_rel = float(mat_info["M_hermitian_raw"]["max_rel_err"])
    herm_ok = bool(k_herm_rel <= 1e-14 and m_herm_rel <= 1e-14)
    E_rig = model.rigid_translation_basis()

    res = core20.solve_and_certify_method_a(
        K,
        M,
        nev=int(nev),
        nu=nu,
        k_rad=np.asarray(k_rad, dtype=np.float64),
        E_rig=E_rig,
        expected_rigid_mass_vol=float(mat_info["density"]),
        use_real_fastpath=False,  # Strictly unconditional complex-2N per T21 contract
        time_cap_s=time_cap_s,
    )
    del K, M
    c08.free_gc()

    if res.get("status") == "unresolved_infeasible":
        return {
            "cell_id": cid,
            "stratum": cell["stratum"],
            "model": "sync_Q2_hex27",
            "level": int(m_bar),
            "nu": nu,
            "below_band": nb,
            "ndof": N,
            "k_index": int(k_index),
            "k_label": k_label_str,
            "k_rad": [float(x) for x in k_rad],
            "k_over_pi": [float(x / np.pi) for x in k_rad],
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": res.get("reason"),
            "mat_info": mat_info,
        }

    mb_lo = core20.extract_mode_record(res, nb)
    mb_hi = core20.extract_mode_record(res, nb + 1)

    def _pack_side(b1: int, mb: dict[str, Any]) -> dict[str, Any]:
        f_lo = mb["certified_f_star_lo"]
        return {
            "band_1based": int(b1),
            "cluster_multiplicity": int(mb["cluster_multiplicity"]),
            "f_cert": float(mb["f_star"]),
            "f_lo_cert": float(f_lo) if f_lo is not None else None,
            "f_hi_cert": float(mb["certified_f_star_hi"]),
            "u_idx": float(mb["certified_f_star_halfwidth"]) if mb["certified_f_star_halfwidth"] is not None else None,
            "lam_cert": float(mb["lam"]),
            "lam_lo_cert": float(mb["certified_lam_lo"]),
            "lam_hi_cert": float(mb["certified_lam_hi"]),
            "positive_lower_bound_validated": bool(mb["positive_lower_bound_validated"]),
            "rel_res_K": float(mb["rel_res_K"]),
            "backward_err": float(mb["backward_err"]),
            "comp_backward_err": float(mb["comp_backward_err"]),
            "float64_cancel_scale": float(mb["float64_cancel_scale"]),
            "m_solve_rel_res": float(mb["m_solve_rel_res"]) if mb.get("m_solve_rel_res") is not None else None,
            "delta_lam_cert": float(mb["delta_lam_cert"]) if mb.get("delta_lam_cert") is not None else None,
            "certified": bool(mb.get("certified", False)),
        }

    lo_e = _pack_side(nb, mb_lo)
    hi_e = _pack_side(nb + 1, mb_hi)

    # Also record bands 1..nev summary at m_bar=2 so bands 1-12 fundamental gap is explicitly verified
    bands_summary = None
    if int(m_bar) == 2:
        bands_summary = []
        for b1 in range(1, int(nev) + 1):
            try:
                mb = core20.extract_mode_record(res, b1)
                bands_summary.append(
                    {
                        "band": b1,
                        "f_cert": float(mb["f_star"]),
                        "f_lo_cert": float(mb["certified_f_star_lo"]) if mb["certified_f_star_lo"] is not None else None,
                        "f_hi_cert": float(mb["certified_f_star_hi"]),
                        "certified": bool(mb.get("certified", False)),
                    }
                )
            except Exception:
                pass

    cert = res["certification"]
    spec_audit = {
        "is_gamma": bool(cert["rigid_audit"]["is_gamma"]),
        "passed": bool(res.get("gamma_rigid_ok") and cert["inertia_summary"]["all_shifts_exact"]),
        "rigid_audit": cert["rigid_audit"],
        "below_spectrum_inertia": cert["inertia_audits"][0],
    }
    spec_ok = bool(spec_audit["passed"])
    m_spd_ok = bool(cert["M_spd_inertia"]["is_spd"])
    n_odd = int(cert["inertia_summary"]["n_odd"])
    n_pert = int(cert["inertia_summary"]["n_perturbed_total"]) + int(cert["M_spd_inertia"]["n_perturbed"])
    all_inertia_exact = bool(cert["inertia_summary"]["all_shifts_exact"])

    qualified = bool(
        herm_ok
        and m_spd_ok
        and spec_ok
        and res.get("qualified")
        and lo_e["certified"]
        and hi_e["certified"]
        and lo_e["positive_lower_bound_validated"]
        and hi_e["positive_lower_bound_validated"]
        and n_odd == 0
        and n_pert == 0
    )

    return {
        "cell_id": cid,
        "stratum": cell["stratum"],
        "model": "sync_Q2_hex27",
        "level": int(m_bar),
        "nu": nu,
        "below_band": nb,
        "ndof": N,
        "k_index": int(k_index),
        "k_label": k_label_str,
        "k_rad": [float(x) for x in k_rad],
        "k_over_pi": [float(x / np.pi) for x in k_rad],
        "method": res.get("method"),
        "qualified": qualified,
        "herm_ok": herm_ok,
        "M_spd_ok": m_spd_ok,
        "stiffness_spectrum_ok": spec_ok,
        "all_inertia_exact": all_inertia_exact,
        "n_odd": n_odd,
        "n_perturbed": n_pert,
        "stiffness_spectrum_audit": spec_audit,
        "lo": lo_e,
        "hi": hi_e,
        "bands_1_to_nev": bands_summary,
        "max_pardiso_peak_mib": float(res.get("max_pardiso_peak_mib", 0.0)),
        "time_s": float(res.get("timing_s", {}).get("total", 0.0)),
        "mat_info": {
            "K_herm_rel_err": k_herm_rel,
            "M_herm_rel_err": m_herm_rel,
            "K_herm_post_rel_err": float(mat_info["K_hermitian_post"]["max_rel_err"]),
            "M_herm_post_rel_err": float(mat_info["M_hermitian_post"]["max_rel_err"]),
            "density": float(mat_info["density"]),
            "t_reduce_s": float(mat_info["t_reduce_s"]),
        },
        "mem_post": res.get("mem_post"),
    }


def _select_distinct_top(
    records: list[dict[str, Any]],
    side: str,
    n_top: int = 3,
    min_dist_rad: float = 0.05 * np.pi,
) -> list[dict[str, Any]]:
    ranked = sorted(
        records,
        key=(lambda r: -float(r["lo"]["f_cert"])) if side == "lo" else (lambda r: float(r["hi"]["f_cert"])),
    )
    chosen: list[dict[str, Any]] = []
    for r in ranked:
        kv = np.asarray(r["k_rad"], dtype=np.float64)
        if not any(np.linalg.norm(kv - np.asarray(c["k_rad"], dtype=np.float64)) < min_dist_rad for c in chosen):
            chosen.append(r)
        if len(chosen) >= n_top:
            break
    return chosen


def _m2_search_and_build_domains(
    cell: dict[str, Any],
    cell_dir: Path,
    base_pool: list[np.ndarray],
    t_global0: float,
) -> dict[str, Any]:
    """Phase A: m_bar = 2 search over base pool + 3-round 26-direction pattern search
    from top 3 distinct starts per edge (>= 0.05*pi), producing S_carried and S_dense^(0)."""
    search_summary_path = cell_dir / "m2_search_summary.json"
    ex = c08.load_checkpoint(search_summary_path)
    if ex is not None and ex.get("complete"):
        print(f"  [{cell['cell_id']}] Loaded completed m_bar=2 search ({len(ex['s_carried_rad'])} carried, {len(ex['s_dense0_rad'])} S_dense0)", flush=True)
        return ex

    t0 = time.perf_counter()
    cid = cell["cell_id"]
    c, w, nu = float(cell["c"]), float(cell["w"]), float(cell["nu"])
    nb = c08.BELOW_BAND

    print(f"\n=== [Stage 1 Phase A: m_bar=2 Search] {cid} ({cell['stratum']}, c={c}, w={w}, nu={nu}) ===", flush=True)
    model2 = c08.SyncBoxQ2Model(c, w, 2, nu)
    ps2 = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
    m2_solves_dir = cell_dir / "m2_search_solves"
    m2_solves_dir.mkdir(parents=True, exist_ok=True)

    solved_map: dict[str, dict[str, Any]] = {}
    km2_cache: dict[str, tuple[Any, Any]] = {}

    def _eval_m2(k_rad: np.ndarray, idx_hint: int) -> dict[str, Any]:
        tag = c08.k_tag(k_rad)
        if tag in solved_map:
            return solved_map[tag]
        p = m2_solves_dir / f"m2_{tag}.json"
        rec = c08.load_checkpoint(p)
        if rec is None or not rec.get("qualified"):
            rec = solve_q2_pencil_certified(
                cell=cell,
                m_bar=2,
                k_rad=k_rad,
                k_index=idx_hint,
                k_label_str=c08.k_label(k_rad),
                model=model2,
                nev=12,
            )
            c08.save_checkpoint_atomic(p, rec)
        if not rec.get("qualified"):
            raise RuntimeError(f"[{cid}] m_bar=2 solve failed qualification at {c08.k_label(k_rad)}: {rec.get('reason')}")
        solved_map[tag] = rec
        return rec

    def _inertia_m2(k_rad: np.ndarray, sigmas: list[float]) -> list[dict[str, Any]]:
        tag = c08.k_tag(k_rad)
        if tag in km2_cache:
            K, M = km2_cache[tag]
        else:
            K, M, _ = model2.reduced_matrices(k_rad)
            km2_cache[tag] = (K, M)
        res_in = core20.sylvester_inertia_single_k(
            K,
            M,
            sigmas,
            k_rad,
            ps_real=None,
            ps_cplx=ps2,
            use_real_fastpath=False,
            piv_eps=13,
        )
        for r in res_in:
            if not r["valid"]:
                raise RuntimeError(f"[{cid}] m_bar=2 inertia invalid (odd/perturbed) at {c08.k_label(k_rad)}: {r}")
        return res_in

    try:
        # 1. Certify 4 symmetry vertices first
        sym_ks = [np.pi * np.asarray(c08.SC_POINTS[s], dtype=np.float64) for s in ("G", "X", "M", "R")]
        for i, kv in enumerate(sym_ks):
            r = _eval_m2(kv, i)
            print(
                f"  [m2 vertex] {r['k_label']:8s} f6={r['lo']['f_cert']:.6f} f7={r['hi']['f_cert']:.6f} (t={r['time_s']:.1f}s)",
                flush=True,
            )

        f_lo_best = max(r["lo"]["f_cert"] for r in solved_map.values())
        f_hi_best = min(r["hi"]["f_cert"] for r in solved_map.values())

        # 2. Screen base pool (ordered by k_pattern_group for symbolic reuse)
        pool_ordered = sorted(enumerate(base_pool), key=lambda pair: (c08.k_pattern_group(pair[1]), pair[0]))
        n_pool_screened = 0
        n_pool_solved = 0
        for p_idx, kv in pool_ordered:
            tag = c08.k_tag(kv)
            if tag in solved_map:
                continue
            n_pool_screened += 1
            # Screen with generous 1.5% band around current extremes to catch all strong competitors for top-3 starts
            sig_lo = float(sb.f_star_to_sigma(f_lo_best * 0.985, nu))
            sig_hi = float(sb.f_star_to_sigma(f_hi_best * 1.015, nu))
            in_lo, in_hi = _inertia_m2(kv, [sig_lo, sig_hi])
            if in_lo["n_neg_complex"] < nb or in_hi["n_neg_complex"] > nb:
                r = _eval_m2(kv, 100 + p_idx)
                n_pool_solved += 1
                if r["lo"]["f_cert"] > f_lo_best:
                    f_lo_best = r["lo"]["f_cert"]
                if r["hi"]["f_cert"] < f_hi_best:
                    f_hi_best = r["hi"]["f_cert"]

        print(
            f"  [m2 base pool] screened={n_pool_screened}, solved={n_pool_solved}, "
            f"best_lo={f_lo_best:.6f}, best_hi={f_hi_best:.6f}",
            flush=True,
        )

        # 3. 3-round 26-direction local pattern search from top 3 distinct starts per edge (>= 0.05*pi)
        n_pat_screened = 0
        n_pat_improved = 0
        starts_used: dict[str, list[str]] = {"lo": [], "hi": []}
        pat_counter = 500
        for side in ("lo", "hi"):
            starts = _select_distinct_top(list(solved_map.values()), side, n_top=3, min_dist_rad=0.05 * np.pi)
            starts_used[side] = [r["k_label"] for r in starts]
            for s_rec in starts:
                cur_k = np.asarray(s_rec["k_rad"], dtype=np.float64)
                cur_val = float(s_rec[side]["f_cert"])
                step = 0.12 * np.pi
                for _rd in range(3):
                    trials = c08.dedup_ks([c08.to_ibz(cur_k + step * d) for d in c08.DIRS26], tol=1e-6)
                    trials_ord = sorted(trials, key=lambda kv: c08.k_pattern_group(kv))
                    best_k_rd, best_v_rd = cur_k, cur_val
                    for tk in trials_ord:
                        n_pat_screened += 1
                        if side == "lo":
                            probe = best_v_rd * (1.0 + 1e-6)
                            sig = float(sb.f_star_to_sigma(probe, nu))
                            cnt = _inertia_m2(tk, [sig])[0]["n_neg_complex"]
                            if cnt < nb:
                                tr = _eval_m2(tk, pat_counter)
                                pat_counter += 1
                                if tr["lo"]["f_cert"] > best_v_rd:
                                    best_v_rd = float(tr["lo"]["f_cert"])
                                    best_k_rd = tk
                                    n_pat_improved += 1
                        else:
                            probe = best_v_rd * (1.0 - 1e-6)
                            sig = float(sb.f_star_to_sigma(probe, nu))
                            cnt = _inertia_m2(tk, [sig])[0]["n_neg_complex"]
                            if cnt > nb:
                                tr = _eval_m2(tk, pat_counter)
                                pat_counter += 1
                                if tr["hi"]["f_cert"] < best_v_rd:
                                    best_v_rd = float(tr["hi"]["f_cert"])
                                    best_k_rd = tk
                                    n_pat_improved += 1
                    cur_k, cur_val = best_k_rd, best_v_rd
                    step *= 0.5

        # 4. Form S_carried(c) = {Gamma, X, M, R} union top 3 distinct lo and top 3 distinct hi competitors
        top3_lo = _select_distinct_top(list(solved_map.values()), "lo", n_top=3, min_dist_rad=1e-4)
        top3_hi = _select_distinct_top(list(solved_map.values()), "hi", n_top=3, min_dist_rad=1e-4)
        s_carried = c08.dedup_ks(
            sym_ks
            + [np.asarray(r["k_rad"], dtype=np.float64) for r in top3_lo]
            + [np.asarray(r["k_rad"], dtype=np.float64) for r in top3_hi],
            tol=1e-6,
        )
        # Ensure every point in S_carried is solved at m_bar=2
        for idx_c, kv in enumerate(s_carried):
            _eval_m2(kv, idx_c)

        # Build S_dense^(0)(c) with S_carried first, followed by base_pool
        s_dense0 = c08.dedup_ks(s_carried + list(base_pool), tol=1e-6)

        # Check bands 1-12 gap structure across all m_bar=2 solved points
        band_max = [max(r["bands_1_to_nev"][b]["f_cert"] for r in solved_map.values() if r.get("bands_1_to_nev")) for b in range(12)]
        band_min = [min(r["bands_1_to_nev"][b]["f_cert"] for r in solved_map.values() if r.get("bands_1_to_nev")) for b in range(12)]
        open_gaps_1_12 = []
        for b in range(11):
            if band_min[b + 1] > band_max[b]:
                open_gaps_1_12.append(
                    {
                        "below_band": b + 1,
                        "f_lo": float(band_max[b]),
                        "f_hi": float(band_min[b + 1]),
                        "rel_width": float(2.0 * (band_min[b + 1] - band_max[b]) / (band_min[b + 1] + band_max[b])),
                    }
                )

        summary = {
            "cell_id": cid,
            "complete": True,
            "n_pool_screened": n_pool_screened,
            "n_pool_solved": n_pool_solved,
            "pattern_starts": starts_used,
            "n_pat_screened": n_pat_screened,
            "n_pat_improved": n_pat_improved,
            "n_total_m2_solved": len(solved_map),
            "s_carried_rad": [[float(x) for x in k] for k in s_carried],
            "s_carried_labels": [c08.k_label(k) for k in s_carried],
            "s_dense0_rad": [[float(x) for x in k] for k in s_dense0],
            "n_carried": len(s_carried),
            "n_dense0": len(s_dense0),
            "n_extra": len(s_dense0) - len(s_carried),
            "open_gaps_bands_1_to_12_m2": open_gaps_1_12,
            "m2_best_lo_f6": float(max(r["lo"]["f_cert"] for r in solved_map.values())),
            "m2_best_hi_f7": float(min(r["hi"]["f_cert"] for r in solved_map.values())),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        c08.save_checkpoint_atomic(search_summary_path, summary)
        print(
            f"  [{cid} Phase A DONE in {summary['elapsed_s']:.1f}s] carried={len(s_carried)} {summary['s_carried_labels']} | "
            f"S_dense0={len(s_dense0)} | gaps(1..12)={[(g['below_band'], round(g['f_lo'],4), round(g['f_hi'],4)) for g in open_gaps_1_12]}",
            flush=True,
        )
        return summary
    finally:
        ps2.free()
        km2_cache.clear()
        del model2
        c08.free_gc()


def _carried_path(cell_dir: Path, m_bar: int, k_idx: int, k_rad: np.ndarray) -> Path:
    return cell_dir / "carried" / f"m{m_bar}_k{k_idx:02d}_{c08.k_tag(k_rad)}.json"


def _promoted_path(cell_dir: Path, m_bar: int, k_idx: int, k_rad: np.ndarray) -> Path:
    return cell_dir / "promoted" / f"m{m_bar}_k{k_idx:03d}_{c08.k_tag(k_rad)}.json"


def _prelim_m_eff_from_carried(cell_dir: Path, s_carried: list[np.ndarray]) -> tuple[float, float]:
    """Compute preliminary M_eff_lo, M_eff_hi = min(u_geom, u_dof) from certified 3-level S_carried."""
    e_lo = []
    e_hi = []
    ndofs = []
    for m_bar in c08.LADDER:
        recs = []
        for idx, kv in enumerate(s_carried):
            r = c08.load_checkpoint(_carried_path(cell_dir, m_bar, idx, kv))
            if r is None or not r.get("qualified"):
                return 0.0, 0.0
            recs.append(r)
        e_lo.append(max(float(r["lo"]["f_cert"]) for r in recs))
        e_hi.append(min(float(r["hi"]["f_cert"]) for r in recs))
        ndofs.append(int(recs[0]["ndof"]))

    h_geom = [1.0 / m for m in c08.LADDER]
    h_dof = [n ** (-1.0 / 3.0) for n in ndofs]
    u_lo_vals, u_hi_vals = [], []
    for h in (h_geom, h_dof):
        fl = far03.extrapolate_revised(h, e_lo, refinement_ok=True)
        fh = far03.extrapolate_revised(h, e_hi, refinement_ok=True)
        if fl.get("extrapolation_valid") and fl.get("u") is not None:
            u_lo_vals.append(float(fl["u"]))
        if fh.get("extrapolation_valid") and fh.get("u") is not None:
            u_hi_vals.append(float(fh["u"]))
    m_lo = float(min(u_lo_vals)) if u_lo_vals else 0.0
    m_hi = float(min(u_hi_vals)) if u_hi_vals else 0.0
    return m_lo, m_hi


def run_cell_stage1(cell: dict[str, Any], base_pool: list[np.ndarray], t_global0: float) -> dict[str, Any]:
    cid = cell["cell_id"]
    c, w, nu = float(cell["c"]), float(cell["w"]), float(cell["nu"])
    nb = c08.BELOW_BAND
    cell_dir = CK_ROOT / cid
    cell_dir.mkdir(parents=True, exist_ok=True)
    done_path = cell_dir / "stage1_cell_summary.json"
    ex_done = c08.load_checkpoint(done_path)
    if ex_done is not None and ex_done.get("complete"):
        print(f"=== [Stage 1] {cid} already complete -> skipping ===", flush=True)
        return ex_done

    t_cell0 = time.perf_counter()

    # Phase A: m_bar = 2 search & domain construction
    m2_sum = _m2_search_and_build_domains(cell, cell_dir, base_pool, t_global0)
    s_carried = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_carried_rad"]]
    s_dense0 = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_dense0_rad"]]
    n_carried = len(s_carried)

    # Phase B: Certify all k in S_carried across m_bar = 2, 3, 4
    print(f"\n=== [Stage 1 Phase B: 3-Level Carried Certification] {cid} ({n_carried} carried k) ===", flush=True)
    m2_solves_dir = cell_dir / "m2_search_solves"
    for m_bar in c08.LADDER:
        todo_c = []
        for idx, kv in enumerate(s_carried):
            cp = _carried_path(cell_dir, m_bar, idx, kv)
            ex = c08.load_checkpoint(cp)
            if ex is not None and (ex.get("qualified") or ex.get("status") == "unresolved_infeasible"):
                continue
            # Reuse Phase A certified m_bar=2 solve directly (exact same pencil, nev=12)
            if m_bar == 2:
                src = m2_solves_dir / f"m2_{c08.k_tag(kv)}.json"
                rec_m2 = c08.load_checkpoint(src)
                if rec_m2 is not None and rec_m2.get("qualified"):
                    rec_copy = dict(rec_m2)
                    rec_copy["k_index"] = int(idx)
                    c08.save_checkpoint_atomic(cp, rec_copy)
                    continue
            todo_c.append((idx, kv))

        if not todo_c:
            continue
        model = c08.SyncBoxQ2Model(c, w, m_bar, nu)
        try:
            for idx, kv in todo_c:
                if time.perf_counter() - t_global0 > c08.PER_CALL_CAP_S:
                    print(f"  [TIME CAP] Stopping Stage 1 cleanly during Phase B on {cid} m={m_bar} k={idx}", flush=True)
                    return {"cell_id": cid, "complete": False, "stopped_reason": "per_call_cap"}
                rec = solve_q2_pencil_certified(
                    cell=cell,
                    m_bar=m_bar,
                    k_rad=kv,
                    k_index=idx,
                    k_label_str=c08.k_label(kv),
                    model=model,
                    nev=12 if m_bar == 2 else (nb + 4),
                )
                c08.save_checkpoint_atomic(_carried_path(cell_dir, m_bar, idx, kv), rec)
                print(
                    f"  [CARRIED {cid} m={m_bar} k{idx:02d} {rec['k_label']:18s}] "
                    f"qual={rec.get('qualified')} f6={rec.get('lo',{}).get('f_cert')} "
                    f"f7={rec.get('hi',{}).get('f_cert')} t={rec.get('time_s', 0.0):.1f}s",
                    flush=True,
                )
        finally:
            del model
            c08.free_gc()

    # Preliminary M_eff for Delta_screen
    m_eff_lo, m_eff_hi = _prelim_m_eff_from_carried(cell_dir, s_carried)
    print(f"  [{cid}] Preliminary carried M_eff: lo={m_eff_lo:.6e}, hi={m_eff_hi:.6e}", flush=True)

    # Phase C: Screen all extra k in S_dense^(0) \ S_carried across ALL 3 levels m_bar = 2, 3, 4
    extra_indices = list(range(n_carried, len(s_dense0)))
    extra_ordered = sorted(extra_indices, key=lambda idx: (c08.k_pattern_group(s_dense0[idx]), idx))
    all_promoted_indices: set[int] = set()
    level_screen_status: dict[str, Any] = {}

    for m_bar in c08.LADDER:
        scr_path = cell_dir / f"screen_m{m_bar}.json"
        carried_recs = [c08.load_checkpoint(_carried_path(cell_dir, m_bar, i, s_carried[i])) for i in range(n_carried)]
        if any(r is None or not r.get("qualified") for r in carried_recs):
            print(f"  [{cid} m={m_bar}] Carried records incomplete/unqualified; skipping screening at m={m_bar}", flush=True)
            level_screen_status[str(m_bar)] = {"complete": False, "reason": "carried_unqualified"}
            continue

        e_lo_cur = float(max(r["lo"]["f_lo_cert"] for r in carried_recs))
        e_hi_cur = float(min(r["hi"]["f_hi_cert"] for r in carried_recs))

        ex_scr = c08.load_checkpoint(scr_path)
        screened_map: dict[str, dict[str, Any]] = dict(ex_scr.get("screened", {})) if ex_scr else {}
        for k_str, ent in screened_map.items():
            if ent.get("promoted"):
                k_idx = int(k_str)
                all_promoted_indices.add(k_idx)
                pr = c08.load_checkpoint(_promoted_path(cell_dir, m_bar, k_idx, s_dense0[k_idx]))
                if pr and pr.get("qualified"):
                    e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                    e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))

        todo = []
        for k_idx in extra_ordered:
            ent = screened_map.get(str(k_idx))
            if ent is None:
                todo.append(k_idx)
            elif ent.get("promoted"):
                pr = c08.load_checkpoint(_promoted_path(cell_dir, m_bar, k_idx, s_dense0[k_idx]))
                if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                    todo.append(k_idx)

        if not todo:
            print(f"  [Phase C {cid} m={m_bar}] All {len(extra_indices)} extra k already screened", flush=True)
            level_screen_status[str(m_bar)] = ex_scr
            continue

        print(
            f"\n=== [Stage 1 Phase C: S_dense^(0) Screen] {cid} m={m_bar}: {len(todo)}/{len(extra_indices)} extra k "
            f"(e_lo={e_lo_cur:.6f}, e_hi={e_hi_cur:.6f}) ===",
            flush=True,
        )
        t_lvl0 = time.perf_counter()
        model = c08.SyncBoxQ2Model(c, w, m_bar, nu)
        ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
        n_done_batch = 0
        stopped_time = False

        try:
            for k_idx in todo:
                if time.perf_counter() - t_global0 > c08.PER_CALL_CAP_S:
                    print(f"  [TIME CAP] Stopping Stage 1 cleanly during Phase C on {cid} m={m_bar} k={k_idx}", flush=True)
                    stopped_time = True
                    break

                k_rad = s_dense0[k_idx]
                k_lbl = c08.k_label(k_rad)
                ok_ram, snap = c08.check_ram_gate(f"Stage1C_{cid}_m{m_bar}_k{k_idx}")
                if not ok_ram:
                    screened_map[str(k_idx)] = {
                        "k_index": k_idx,
                        "k_label": k_lbl,
                        "k_over_pi": [float(x / np.pi) for x in k_rad],
                        "status": "unresolved_infeasible",
                        "reason": f"ram_gate:{snap}",
                        "promoted": False,
                    }
                    c08.save_checkpoint_atomic(
                        scr_path,
                        {
                            "cell_id": cid,
                            "m_bar": m_bar,
                            "n_carried": n_carried,
                            "n_dense0": len(s_dense0),
                            "n_extra": len(extra_indices),
                            "m_eff_used": {"lo": m_eff_lo, "hi": m_eff_hi},
                            "complete": False,
                            "screened": screened_map,
                        },
                    )
                    continue

                d_lo = c08.delta_screen(e_lo_cur, m_eff_lo)
                d_hi = c08.delta_screen(e_hi_cur, m_eff_hi)
                sig_lo = float(sb.f_star_to_sigma(e_lo_cur - d_lo, nu))
                sig_hi = float(sb.f_star_to_sigma(e_hi_cur + d_hi, nu))

                K, M, _ = model.reduced_matrices(k_rad)
                in_res = core20.sylvester_inertia_single_k(
                    K,
                    M,
                    [sig_lo, sig_hi],
                    k_rad,
                    ps_real=None,
                    ps_cplx=ps_cplx,
                    use_real_fastpath=False,
                    piv_eps=13,
                )
                del K, M
                in_lo, in_hi = in_res[0], in_res[1]

                valid_lo = bool(in_lo["valid"])
                valid_hi = bool(in_hi["valid"])
                excl_lo = bool(valid_lo and in_lo["n_neg_complex"] == nb)
                excl_hi = bool(valid_hi and in_hi["n_neg_complex"] == nb)
                prom_lo = bool(valid_lo and in_lo["n_neg_complex"] < nb)
                prom_hi = bool(valid_hi and in_hi["n_neg_complex"] > nb)
                promoted = bool(prom_lo or prom_hi)

                if not (valid_lo and valid_hi):
                    status = "unresolved_perturbed_or_odd"
                elif promoted:
                    status = "promoted"
                elif excl_lo and excl_hi:
                    status = "excluded"
                else:
                    promoted = True
                    status = "promoted_unexpected_count"

                entry = {
                    "k_index": k_idx,
                    "k_label": k_lbl,
                    "k_rad": [float(x) for x in k_rad],
                    "k_over_pi": [float(x / np.pi) for x in k_rad],
                    "e_lo_ref_at_screen": e_lo_cur,
                    "e_hi_ref_at_screen": e_hi_cur,
                    "delta_screen_lo": d_lo,
                    "delta_screen_hi": d_hi,
                    "sigma_lo_screen": sig_lo,
                    "sigma_hi_screen": sig_hi,
                    "inertia_lo": in_lo,
                    "inertia_hi": in_hi,
                    "excluded_lo": excl_lo,
                    "excluded_hi": excl_hi,
                    "promoted_lo": prom_lo,
                    "promoted_hi": prom_hi,
                    "promoted": promoted,
                    "status": status,
                }

                if promoted:
                    all_promoted_indices.add(k_idx)
                    pp = _promoted_path(cell_dir, m_bar, k_idx, k_rad)
                    pr = c08.load_checkpoint(pp)
                    if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                        # Reuse Phase A m_bar=2 solve if already certified
                        if m_bar == 2:
                            src2 = m2_solves_dir / f"m2_{c08.k_tag(k_rad)}.json"
                            rec2 = c08.load_checkpoint(src2)
                            if rec2 is not None and rec2.get("qualified"):
                                pr = dict(rec2)
                                pr["k_index"] = int(k_idx)
                                c08.save_checkpoint_atomic(pp, pr)
                        if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                            if m_bar >= 4:
                                ps_cplx.free()
                            pr = solve_q2_pencil_certified(
                                cell=cell,
                                m_bar=m_bar,
                                k_rad=k_rad,
                                k_index=k_idx,
                                k_label_str=k_lbl,
                                model=model,
                                nev=12 if m_bar == 2 else (nb + 4),
                            )
                            c08.save_checkpoint_atomic(pp, pr)
                    entry["promoted_qualified"] = bool(pr.get("qualified"))
                    entry["promoted_f_lo_cert"] = pr.get("lo", {}).get("f_cert")
                    entry["promoted_f_hi_cert"] = pr.get("hi", {}).get("f_cert")
                    if pr.get("qualified"):
                        e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                        e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))
                    print(
                        f"  [PROMOTED {cid} m={m_bar} k{k_idx:03d} {k_lbl}] lo={prom_lo} hi={prom_hi} "
                        f"qual={pr.get('qualified')} f6={pr.get('lo',{}).get('f_cert')} f7={pr.get('hi',{}).get('f_cert')}",
                        flush=True,
                    )

                screened_map[str(k_idx)] = entry
                n_done_batch += 1

                if promoted or (n_done_batch % 5 == 0) or (k_idx == todo[-1]):
                    all_done = len(screened_map) == len(extra_indices)
                    c08.save_checkpoint_atomic(
                        scr_path,
                        {
                            "cell_id": cid,
                            "m_bar": m_bar,
                            "n_carried": n_carried,
                            "n_dense0": len(s_dense0),
                            "n_extra": len(extra_indices),
                            "m_eff_used": {"lo": m_eff_lo, "hi": m_eff_hi},
                            "complete": all_done,
                            "e_lo_final_screen": e_lo_cur,
                            "e_hi_final_screen": e_hi_cur,
                            "screened": screened_map,
                            "elapsed_level_s": round(time.perf_counter() - t_lvl0, 2),
                        },
                    )
                    if n_done_batch % 15 == 0 or k_idx == todo[-1]:
                        n_ex = sum(1 for v in screened_map.values() if v.get("status") == "excluded")
                        n_pr = sum(1 for v in screened_map.values() if v.get("promoted"))
                        n_un = len(screened_map) - n_ex - n_pr
                        print(
                            f"    [{cid} m={m_bar}] {len(screened_map)}/{len(extra_indices)}: "
                            f"excl={n_ex}, prom={n_pr}, unres={n_un}, t={time.perf_counter()-t_lvl0:.1f}s",
                            flush=True,
                        )
        finally:
            ps_cplx.free()
            del model
            c08.free_gc()

        if stopped_time:
            return {"cell_id": cid, "complete": False, "stopped_reason": "per_call_cap"}
        level_screen_status[str(m_bar)] = c08.load_checkpoint(scr_path)

    # Mandatory 3-level back-evaluation of ALL promoted competitors across m_bar = 2, 3, 4
    if all_promoted_indices:
        print(f"\n=== [Stage 1 Back-Eval] {cid}: {len(all_promoted_indices)} promoted k across m=2,3,4 ===", flush=True)
        for m_bar in c08.LADDER:
            need_back = []
            for k_idx in sorted(all_promoted_indices):
                pp = _promoted_path(cell_dir, m_bar, k_idx, s_dense0[k_idx])
                pr = c08.load_checkpoint(pp)
                if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                    if m_bar == 2:
                        src2 = m2_solves_dir / f"m2_{c08.k_tag(s_dense0[k_idx])}.json"
                        rec2 = c08.load_checkpoint(src2)
                        if rec2 is not None and rec2.get("qualified"):
                            pr_copy = dict(rec2)
                            pr_copy["k_index"] = int(k_idx)
                            c08.save_checkpoint_atomic(pp, pr_copy)
                            continue
                    need_back.append(k_idx)
            if not need_back:
                continue
            model = c08.SyncBoxQ2Model(c, w, m_bar, nu)
            try:
                for k_idx in need_back:
                    if time.perf_counter() - t_global0 > c08.PER_CALL_CAP_S:
                        print(f"  [TIME CAP] Stopping Stage 1 cleanly during Back-Eval on {cid} m={m_bar} k={k_idx}", flush=True)
                        return {"cell_id": cid, "complete": False, "stopped_reason": "per_call_cap"}
                    k_rad = s_dense0[k_idx]
                    pr = solve_q2_pencil_certified(
                        cell=cell,
                        m_bar=m_bar,
                        k_rad=k_rad,
                        k_index=k_idx,
                        k_label_str=c08.k_label(k_rad),
                        model=model,
                        nev=12 if m_bar == 2 else (nb + 4),
                    )
                    c08.save_checkpoint_atomic(_promoted_path(cell_dir, m_bar, k_idx, k_rad), pr)
                    print(
                        f"  [BACK-EVAL {cid} m={m_bar} k{k_idx:03d} {pr['k_label']}] "
                        f"qual={pr.get('qualified')} f6={pr.get('lo',{}).get('f_cert')} f7={pr.get('hi',{}).get('f_cert')} t={pr.get('time_s',0.0):.1f}s",
                        flush=True,
                    )
            finally:
                del model
                c08.free_gc()

    all_levels_complete = all(
        bool((level_screen_status.get(str(m)) or {}).get("complete")) for m in c08.LADDER
    )
    cell_summary = {
        "cell_id": cid,
        "stratum": cell["stratum"],
        "c": c,
        "w": w,
        "nu": nu,
        "complete": all_levels_complete,
        "n_carried": n_carried,
        "n_dense0": len(s_dense0),
        "n_extra": len(extra_indices),
        "promoted_k_indices": sorted(all_promoted_indices),
        "n_promoted": len(all_promoted_indices),
        "m_eff_prelim": {"lo": m_eff_lo, "hi": m_eff_hi},
        "elapsed_cell_s": round(time.perf_counter() - t_cell0, 2),
    }
    if all_levels_complete:
        c08.save_checkpoint_atomic(done_path, cell_summary)
    print(f"=== [Stage 1 {cid} COMPLETE in {cell_summary['elapsed_cell_s']:.1f}s] promoted={len(all_promoted_indices)} ===", flush=True)
    return cell_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="X0_1 Stage 1: Independent Q2 references on S_dense^(0)")
    parser.add_argument("--stratum", type=str, default=None, choices=["S1_below", "S2_above", "S3_thick"])
    parser.add_argument("--cells", nargs="*", default=None, help="Explicit list of cell IDs (e.g. P01 P02)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    c08.verify_frozen_contracts()
    base_pool = c08.get_base_dense_pool()

    if args.cells:
        targets = [c08.COHORT_BY_ID[cid] for cid in args.cells]
    elif args.stratum:
        targets = [cell for cell in c08.COHORT if cell["stratum"] == args.stratum]
    else:
        targets = list(c08.COHORT)

    print(
        f"=== Task X0_1 Stage 1: running {len(targets)} cells {[c['cell_id'] for c in targets]} "
        f"(base_pool={len(base_pool)} k-pts) ===",
        flush=True,
    )
    results = []
    for cell in targets:
        res = run_cell_stage1(cell, base_pool, t0)
        results.append(res)
        if not res.get("complete"):
            print(f"[STOPPING BATCH] {cell['cell_id']} did not finish: {res.get('stopped_reason')}", flush=True)
            sys.exit(2)

    print(f"\n=== Stage 1 Batch COMPLETE ({len(results)} cells) in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
