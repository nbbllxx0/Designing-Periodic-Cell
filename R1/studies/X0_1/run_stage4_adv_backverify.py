"""Task X0_1 Stage 4: Post-Checker Adversarial-k Q2 Back-Verification Completing Full S_dense(c).

After Stage 3 live checker runs complete:
  - Unions each cell's exact float64 checker adversarial wave vectors K_adv(c, P) union K_adv(c, F)
    into S_dense^(0)(c) with dedup_1e-6 to complete S_dense(c).
  - Screens every novel k in S_dense(c) \\ S_dense^(0)(c) across ALL THREE levels m_bar in {2, 3, 4}
    by tight complex-2N Sylvester inertia (piv_eps=13, use_real_fastpath=False) at
    e_lo^- - Delta_screen and e_hi^+ + Delta_screen.
  - Promotes any unexcluded competitor immediately to a full Method A complex-2N certified solve
    and back-evaluates it across all three levels m_bar in {2, 3, 4}.
  - Never modifies Stage 2 frozen claims.
"""
from __future__ import annotations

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
from run_stage1_q2_refs import solve_q2_pencil_certified  # noqa: E402


S1_ROOT = c08.X01_DIR / "checkpoints" / "stage1_q2"
S3_ROOT = c08.X01_DIR / "checkpoints" / "stage3_checkers"
S4_ROOT = c08.X01_DIR / "checkpoints" / "stage4_adv"


def _s4_promoted_path(cell_dir: Path, m_bar: int, adv_idx: int, k_rad: np.ndarray) -> Path:
    return cell_dir / "promoted" / f"m{m_bar}_adv{adv_idx:02d}_{c08.k_tag(k_rad)}.json"


def _collect_stage1_bounds_for_cell(cid: str) -> tuple[list[np.ndarray], dict[int, tuple[float, float]], dict[str, float]]:
    c1_dir = S1_ROOT / cid
    m2_sum = c08.load_checkpoint(c1_dir / "m2_search_summary.json")
    s1_sum = c08.load_checkpoint(c1_dir / "stage1_cell_summary.json")
    if m2_sum is None or s1_sum is None or not s1_sum.get("complete"):
        raise RuntimeError(f"Stage 1 incomplete for {cid}")

    s_carried = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_carried_rad"]]
    s_dense0 = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_dense0_rad"]]
    prom = list(s1_sum.get("promoted_k_indices", []))

    bounds: dict[int, tuple[float, float]] = {}
    for m_bar in c08.LADDER:
        recs = []
        for idx, kv in enumerate(s_carried):
            r = c08.load_checkpoint(c1_dir / "carried" / f"m{m_bar}_k{idx:02d}_{c08.k_tag(kv)}.json")
            if r and r.get("qualified"):
                recs.append(r)
        for k_idx in prom:
            kv = s_dense0[k_idx]
            r = c08.load_checkpoint(c1_dir / "promoted" / f"m{m_bar}_k{k_idx:03d}_{c08.k_tag(kv)}.json")
            if r and r.get("qualified"):
                recs.append(r)
        e_lo = float(max(r["lo"]["f_lo_cert"] for r in recs))
        e_hi = float(min(r["hi"]["f_hi_cert"] for r in recs))
        bounds[m_bar] = (e_lo, e_hi)

    m_eff = s1_sum.get("m_eff_prelim") or {"lo": 0.0, "hi": 0.0}
    return s_dense0, bounds, m_eff


def _collect_novel_adv_ks(cid: str, s_dense0: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    raw_adv: list[np.ndarray] = []
    for ctype in ("P", "F"):
        for rname in ("revised_T22", "revised_X0_1"):
            p = S3_ROOT / f"{rname}_{cid}_{ctype}.json"
            rec = c08.load_checkpoint(p)
            if rec is None:
                continue
            ks = rec.get("adversarial_ks_rad_exact")
            if ks:
                for kv in ks:
                    raw_adv.append(np.asarray(kv, dtype=np.float64))
    adv_union = c08.dedup_ks(raw_adv, tol=1e-6)
    novel = [k for k in adv_union if not any(np.linalg.norm(k - q) <= 1e-6 for q in s_dense0)]
    return adv_union, novel


def run_cell_stage4(cell: dict[str, Any], t_global0: float) -> dict[str, Any]:
    cid = cell["cell_id"]
    c, w, nu = float(cell["c"]), float(cell["w"]), float(cell["nu"])
    nb = c08.BELOW_BAND
    c4_dir = S4_ROOT / cid
    c4_dir.mkdir(parents=True, exist_ok=True)
    done_path = c4_dir / "stage4_cell_summary.json"
    ex_done = c08.load_checkpoint(done_path)
    if ex_done is not None and ex_done.get("complete"):
        print(f"=== [Stage 4] {cid} already complete -> skipping ===", flush=True)
        return ex_done

    t_cell0 = time.perf_counter()
    s_dense0, s1_bounds, m_eff = _collect_stage1_bounds_for_cell(cid)
    adv_union, novel_ks = _collect_novel_adv_ks(cid, s_dense0)
    m_eff_lo = float(m_eff.get("lo", 0.0))
    m_eff_hi = float(m_eff.get("hi", 0.0))

    print(
        f"\n=== [Stage 4 Adv Back-Verify] {cid}: |K_adv_union|={len(adv_union)}, novel={len(novel_ks)} ===",
        flush=True,
    )

    all_promoted_adv: set[int] = set()
    level_complete = True

    if novel_ks:
        ordered_indices = sorted(range(len(novel_ks)), key=lambda idx: (c08.k_pattern_group(novel_ks[idx]), idx))
        for m_bar in c08.LADDER:
            scr_path = c4_dir / f"adv_screen_m{m_bar}.json"
            e_lo_cur, e_hi_cur = s1_bounds[m_bar]
            ex_scr = c08.load_checkpoint(scr_path)
            screened_map: dict[str, dict[str, Any]] = dict(ex_scr.get("screened", {})) if ex_scr else {}
            for k_str, ent in screened_map.items():
                if ent.get("promoted"):
                    ai = int(k_str)
                    all_promoted_adv.add(ai)
                    pr = c08.load_checkpoint(_s4_promoted_path(c4_dir, m_bar, ai, novel_ks[ai]))
                    if pr and pr.get("qualified"):
                        e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                        e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))

            todo = []
            for ai in ordered_indices:
                ent = screened_map.get(str(ai))
                if ent is None:
                    todo.append(ai)
                elif ent.get("promoted"):
                    pr = c08.load_checkpoint(_s4_promoted_path(c4_dir, m_bar, ai, novel_ks[ai]))
                    if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                        todo.append(ai)

            if not todo:
                continue

            model = c08.SyncBoxQ2Model(c, w, m_bar, nu)
            ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
            try:
                for ai in todo:
                    if time.perf_counter() - t_global0 > c08.PER_CALL_CAP_S:
                        return {"cell_id": cid, "complete": False, "stopped_reason": "per_call_cap"}

                    k_rad = novel_ks[ai]
                    k_lbl = c08.k_label(k_rad)
                    ok_ram, snap = c08.check_ram_gate(f"Stage4_{cid}_m{m_bar}_adv{ai}")
                    if not ok_ram:
                        screened_map[str(ai)] = {
                            "adv_index": ai,
                            "k_label": k_lbl,
                            "status": "unresolved_infeasible",
                            "reason": f"ram_gate:{snap}",
                            "promoted": False,
                        }
                        level_complete = False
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
                        "adv_index": ai,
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
                        all_promoted_adv.add(ai)
                        pp = _s4_promoted_path(c4_dir, m_bar, ai, k_rad)
                        pr = c08.load_checkpoint(pp)
                        if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                            if m_bar >= 4:
                                ps_cplx.free()
                            pr = solve_q2_pencil_certified(
                                cell=cell,
                                m_bar=m_bar,
                                k_rad=k_rad,
                                k_index=1000 + ai,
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
                            f"  [S4 PROMOTED {cid} m={m_bar} adv{ai:02d} {k_lbl}] lo={prom_lo} hi={prom_hi} "
                            f"qual={pr.get('qualified')} f6={pr.get('lo',{}).get('f_cert')} f7={pr.get('hi',{}).get('f_cert')}",
                            flush=True,
                        )

                    screened_map[str(ai)] = entry
                    c08.save_checkpoint_atomic(
                        scr_path,
                        {
                            "cell_id": cid,
                            "m_bar": m_bar,
                            "n_novel": len(novel_ks),
                            "complete": len(screened_map) == len(novel_ks),
                            "screened": screened_map,
                        },
                    )
            finally:
                ps_cplx.free()
                del model
                c08.free_gc()

        # 3-level back-eval of any promoted Stage 4 adversarial k
        if all_promoted_adv:
            for m_bar in c08.LADDER:
                need = []
                for ai in sorted(all_promoted_adv):
                    pp = _s4_promoted_path(c4_dir, m_bar, ai, novel_ks[ai])
                    pr = c08.load_checkpoint(pp)
                    if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                        need.append(ai)
                if not need:
                    continue
                model = c08.SyncBoxQ2Model(c, w, m_bar, nu)
                try:
                    for ai in need:
                        k_rad = novel_ks[ai]
                        pr = solve_q2_pencil_certified(
                            cell=cell,
                            m_bar=m_bar,
                            k_rad=k_rad,
                            k_index=1000 + ai,
                            k_label_str=c08.k_label(k_rad),
                            model=model,
                            nev=12 if m_bar == 2 else (nb + 4),
                        )
                        c08.save_checkpoint_atomic(_s4_promoted_path(c4_dir, m_bar, ai, k_rad), pr)
                finally:
                    del model
                    c08.free_gc()

    summary = {
        "cell_id": cid,
        "complete": level_complete,
        "n_s_dense0": len(s_dense0),
        "n_adv_union": len(adv_union),
        "n_novel_adv": len(novel_ks),
        "n_s_dense_final": len(s_dense0) + len(novel_ks),
        "novel_adv_rad": [[float(x) for x in k] for k in novel_ks],
        "promoted_adv_indices": sorted(all_promoted_adv),
        "n_promoted_adv": len(all_promoted_adv),
        "elapsed_s": round(time.perf_counter() - t_cell0, 2),
    }
    if level_complete:
        c08.save_checkpoint_atomic(done_path, summary)
    print(
        f"=== [Stage 4 {cid} COMPLETE in {summary['elapsed_s']:.1f}s] novel={len(novel_ks)}, promoted={len(all_promoted_adv)} ===",
        flush=True,
    )
    return summary


def main() -> None:
    t0 = time.perf_counter()
    c08.verify_frozen_contracts()
    S4_ROOT.mkdir(parents=True, exist_ok=True)
    print("=== Task X0_1 Stage 4: Post-Checker Adversarial-k Back-Verification (12 cells) ===", flush=True)
    rows = []
    for cell in c08.COHORT:
        res = run_cell_stage4(cell, t0)
        rows.append(res)
        if not res.get("complete"):
            print(f"[STOPPING STAGE 4] {cell['cell_id']} incomplete: {res.get('stopped_reason')}", flush=True)
            sys.exit(2)
    c08.save_checkpoint_atomic(
        S4_ROOT / "stage4_summary.json",
        {
            "stage": "Stage4_Adv_BackVerify",
            "n_cells": len(rows),
            "all_complete": all(r["complete"] for r in rows),
            "total_novel_adv_k": sum(r["n_novel_adv"] for r in rows),
            "total_promoted_adv_k": sum(r["n_promoted_adv"] for r in rows),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "cells": rows,
        },
    )
    print(f"=== Stage 4 COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
