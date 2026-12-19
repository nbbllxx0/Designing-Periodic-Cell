"""Task T21 Stage 2: Stratum P1a-d Predetermined S_dense(c) Competitor Screening Across All 3 Levels.

For every cell (4) and every synchronized Q2 level (m_bar = 2, 3, 4):
  1. Loads certified Stage 1 matched-k (S_carried) boundaries.
  2. Screens every extra k in S_dense(c) \\ S_carried(c) (90-91 wave vectors) by tight Sylvester
     inertia (piv_eps=13) at sigma_lo_screen = sigma(e_lo_cur^- - Delta_screen) and
     sigma_hi_screen = sigma(e_hi_cur^+ + Delta_screen), grouping k-points by nonzero-coordinate
     signature to maximize PARDISO symbolic pattern reuse.
  3. Promotes any unexcluded competitor (n_neg_lo < nb or n_neg_hi > nb) immediately to a full
     Method A certified solve and updates e_lo_cur^- / e_hi_cur^+.
  4. Back-evaluates every promoted competitor across ALL THREE levels m_bar in {2, 3, 4} so
     S_carried and S_dense extrapolations have complete 3-level certified records.
  5. Checkpoints atomically every 5 wave vectors and immediately on every promotion.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T21_DIR = Path(__file__).resolve().parent
if str(T21_DIR) not in sys.path:
    sys.path.insert(0, str(T21_DIR))

import numpy as np  # noqa: E402
import t21_core as c21  # noqa: E402
import skfem_bloch as sb  # noqa: E402
import t15_solvers as t15  # noqa: E402
import t20_core as core20  # noqa: E402


def _k_pattern_group(k_rad: np.ndarray) -> tuple[int, int, int]:
    """Group k-vectors by whether each coordinate is 0/pi (real phase) vs general (complex phase)
    to maximize PARDISO symbolic pattern reuse."""
    kp = np.asarray(k_rad, dtype=np.float64) / np.pi
    return tuple(0 if abs(x - round(x)) <= 1e-10 else 1 for x in kp)


def _load_stage1_carried(case: str, m_bar: int, spec: dict[str, Any]) -> list[dict[str, Any]]:
    s1_dir = c21.T21_DIR / "checkpoints" / "stage1_p1_matched"
    recs = []
    for k_idx, k_rad in enumerate(spec["ks_carried"]):
        p = s1_dir / f"{case}_m{m_bar}_k{k_idx:02d}_{c21.k_tag(k_rad)}.json"
        rec = c21.load_checkpoint(p)
        if rec is None or not rec.get("qualified"):
            raise RuntimeError(f"Missing or unqualified Stage 1 checkpoint: {p}")
        recs.append(rec)
    return recs


def _promoted_path(ck_dir: Path, case: str, m_bar: int, k_idx: int, k_rad: np.ndarray) -> Path:
    return ck_dir / "promoted" / f"{case}_m{m_bar}_k{k_idx:03d}_{c21.k_tag(k_rad)}.json"


def run_case_stage2(case: str, ck_dir: Path, t_global0: float) -> dict[str, Any]:
    spec = c21.load_p1_case_spec(case)
    sub_id = spec["sub_id"]
    c, w, nu, nb = spec["c"], spec["w"], spec["nu"], spec["below_band"]
    m_eff_lo = spec["m_eff_baseline"]["lo"]
    m_eff_hi = spec["m_eff_baseline"]["hi"]
    ks_dense = spec["ks_dense"]
    n_carried = spec["n_carried"]
    extra_indices = list(range(n_carried, len(ks_dense)))
    # Order extra indices by k-pattern group for maximal PARDISO symbolic reuse
    extra_indices_ordered = sorted(extra_indices, key=lambda idx: (_k_pattern_group(ks_dense[idx]), idx))

    level_screens: dict[int, dict[str, Any]] = {}
    all_promoted_k_indices: set[int] = set()

    for m_bar in c21.P1_LADDER:
        scr_path = ck_dir / f"screen_{case}_m{m_bar}.json"
        carried_recs = _load_stage1_carried(case, m_bar, spec)
        e_lo_cur = float(max(r["lo"]["f_lo_cert"] for r in carried_recs))
        e_hi_cur = float(min(r["hi"]["f_hi_cert"] for r in carried_recs))

        ex_scr = c21.load_checkpoint(scr_path)
        if ex_scr is not None:
            screened_map: dict[str, dict[str, Any]] = dict(ex_scr.get("screened", {}))
            # Update current bounds from any already-promoted solved checkpoints
            for k_str, entry in screened_map.items():
                if entry.get("promoted"):
                    k_idx = int(k_str)
                    all_promoted_k_indices.add(k_idx)
                    pp = _promoted_path(ck_dir, case, m_bar, k_idx, ks_dense[k_idx])
                    pr = c21.load_checkpoint(pp)
                    if pr and pr.get("qualified"):
                        e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                        e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))
        else:
            screened_map = {}

        # Determine which extra indices still need screening (or promoted solve)
        todo = []
        for k_idx in extra_indices_ordered:
            ent = screened_map.get(str(k_idx))
            if ent is None:
                todo.append(k_idx)
            elif ent.get("promoted"):
                pp = _promoted_path(ck_dir, case, m_bar, k_idx, ks_dense[k_idx])
                pr = c21.load_checkpoint(pp)
                if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                    todo.append(k_idx)

        if not todo:
            print(
                f"=== [Stage 2 {sub_id}] {case} m_bar={m_bar}: all {len(extra_indices)} extra k already screened ===",
                flush=True,
            )
            level_screens[m_bar] = ex_scr
            continue

        print(
            f"\n=== [Stage 2 {sub_id}] {case} m_bar={m_bar}: screening {len(todo)}/{len(extra_indices)} extra k "
            f"(e_lo={e_lo_cur:.6f}, e_hi={e_hi_cur:.6f}) ===",
            flush=True,
        )
        t_lvl0 = time.perf_counter()
        model = c21.SyncBoxQ2Model(c, w, m_bar, nu)
        ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
        ps_real = core20.PardisoRealSymNTight(piv_eps=13, max_ir=2)
        n_done_batch = 0

        try:
            for k_idx in todo:
                if time.perf_counter() - t_global0 > c21.OVERALL_COMPUTE_CAP_S:
                    print(f"  [TIME CAP] Stopping Stage 2 cleanly on {case} m={m_bar} k={k_idx}", flush=True)
                    break

                k_rad = ks_dense[k_idx]
                k_lbl = c21.k_label(k_rad)
                ok_ram, snap = c21.check_ram_gate(f"Stage2_{case}_m{m_bar}_k{k_idx}")
                if not ok_ram:
                    screened_map[str(k_idx)] = {
                        "k_index": k_idx,
                        "k_label": k_lbl,
                        "k_over_pi": [float(x / np.pi) for x in k_rad],
                        "status": "unresolved_infeasible",
                        "reason": f"ram_gate:{snap}",
                        "promoted": False,
                    }
                    c21.save_checkpoint_atomic(
                        scr_path,
                        {
                            "case": case,
                            "sub_id": sub_id,
                            "m_bar": m_bar,
                            "n_carried": n_carried,
                            "n_dense": len(ks_dense),
                            "n_extra": len(extra_indices),
                            "complete": False,
                            "screened": screened_map,
                        },
                    )
                    continue

                d_lo = c21.delta_screen(e_lo_cur, m_eff_lo)
                d_hi = c21.delta_screen(e_hi_cur, m_eff_hi)
                sig_lo = float(sb.f_star_to_sigma(e_lo_cur - d_lo, nu))
                sig_hi = float(sb.f_star_to_sigma(e_hi_cur + d_hi, nu))

                K, M, mat_info = model.reduced_matrices(k_rad)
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
                    # Unexpected n_neg_lo > nb or n_neg_hi < nb (would mean band ordering issue -> promote!)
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
                    all_promoted_k_indices.add(k_idx)
                    pp = _promoted_path(ck_dir, case, m_bar, k_idx, k_rad)
                    pr = c21.load_checkpoint(pp)
                    if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                        # Free screening solver temporarily on m_bar=4 to keep peak RSS very comfortable
                        if m_bar >= 4:
                            ps_cplx.free()
                        pr = c21.solve_and_package_pencil(
                            stratum=sub_id,
                            case=case,
                            model_name="sync_Q2_hex27",
                            level=m_bar,
                            phase=0.0,
                            sampling_mode=None,
                            s_val=None,
                            element="hex27",
                            k_rad=k_rad,
                            k_index=k_idx,
                            k_label_str=k_lbl,
                            nu=nu,
                            below_band=nb,
                            model=model,
                            t03_rec=None,
                            m_eff_lo=m_eff_lo,
                            m_eff_hi=m_eff_hi,
                            prior_t20_overlap=False,
                        )
                        c21.save_checkpoint_atomic(pp, pr)
                    entry["promoted_qualified"] = bool(pr.get("qualified"))
                    entry["promoted_f_lo_cert"] = pr.get("lo", {}).get("f_cert")
                    entry["promoted_f_hi_cert"] = pr.get("hi", {}).get("f_cert")
                    if pr.get("qualified"):
                        e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                        e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))
                    print(
                        f"  [PROMOTED {sub_id} m={m_bar} k{k_idx:03d} {k_lbl}] lo={prom_lo} hi={prom_hi} "
                        f"qual={pr.get('qualified')} f6={pr.get('lo',{}).get('f_cert')} f7={pr.get('hi',{}).get('f_cert')}",
                        flush=True,
                    )

                screened_map[str(k_idx)] = entry
                n_done_batch += 1

                if promoted or (n_done_batch % 5 == 0) or (k_idx == todo[-1]):
                    all_done = len(screened_map) == len(extra_indices)
                    c21.save_checkpoint_atomic(
                        scr_path,
                        {
                            "case": case,
                            "sub_id": sub_id,
                            "m_bar": m_bar,
                            "n_carried": n_carried,
                            "n_dense": len(ks_dense),
                            "n_extra": len(extra_indices),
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
                            f"    [{sub_id} m={m_bar}] progress {len(screened_map)}/{len(extra_indices)}: "
                            f"excl={n_ex}, prom={n_pr}, unres={n_un}, t={time.perf_counter()-t_lvl0:.1f}s",
                            flush=True,
                        )
        finally:
            ps_cplx.free()
            ps_real.free()
            del model
            c21.free_gc()

        level_screens[m_bar] = c21.load_checkpoint(scr_path)

    # Mandatory 3-level back-evaluation of ALL promoted competitors across m_bar = 2, 3, 4
    back_eval_count = 0
    if all_promoted_k_indices:
        print(
            f"\n=== [Stage 2 Back-Eval {sub_id}] {case}: {len(all_promoted_k_indices)} promoted k across all 3 levels ===",
            flush=True,
        )
        for m_bar in c21.P1_LADDER:
            need_back = []
            for k_idx in sorted(all_promoted_k_indices):
                pp = _promoted_path(ck_dir, case, m_bar, k_idx, ks_dense[k_idx])
                pr = c21.load_checkpoint(pp)
                if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                    need_back.append(k_idx)
            if not need_back:
                continue
            model = c21.SyncBoxQ2Model(c, w, m_bar, nu)
            try:
                for k_idx in need_back:
                    k_rad = ks_dense[k_idx]
                    k_lbl = c21.k_label(k_rad)
                    pp = _promoted_path(ck_dir, case, m_bar, k_idx, k_rad)
                    pr = c21.solve_and_package_pencil(
                        stratum=sub_id,
                        case=case,
                        model_name="sync_Q2_hex27",
                        level=m_bar,
                        phase=0.0,
                        sampling_mode=None,
                        s_val=None,
                        element="hex27",
                        k_rad=k_rad,
                        k_index=k_idx,
                        k_label_str=k_lbl,
                        nu=nu,
                        below_band=nb,
                        model=model,
                        t03_rec=None,
                        m_eff_lo=m_eff_lo,
                        m_eff_hi=m_eff_hi,
                        prior_t20_overlap=False,
                    )
                    c21.save_checkpoint_atomic(pp, pr)
                    back_eval_count += 1
                    print(
                        f"  [BACK-EVAL {sub_id} m={m_bar} k{k_idx:03d} {k_lbl}] qual={pr.get('qualified')} "
                        f"f6={pr.get('lo',{}).get('f_cert')} f7={pr.get('hi',{}).get('f_cert')} t={pr.get('time_s'):.1f}s",
                        flush=True,
                    )
            finally:
                del model
                c21.free_gc()

    return {
        "case": case,
        "sub_id": sub_id,
        "promoted_k_indices_union": sorted(all_promoted_k_indices),
        "n_promoted_union": len(all_promoted_k_indices),
        "back_eval_solved_now": back_eval_count,
        "levels": {
            str(m): {
                "complete": bool(level_screens[m].get("complete")),
                "n_screened": len(level_screens[m].get("screened", {})),
                "n_excluded": sum(1 for v in level_screens[m].get("screened", {}).values() if v.get("status") == "excluded"),
                "n_promoted": sum(1 for v in level_screens[m].get("screened", {}).values() if v.get("promoted")),
                "n_unresolved": sum(
                    1
                    for v in level_screens[m].get("screened", {}).values()
                    if v.get("status") not in ("excluded", "promoted", "promoted_unexpected_count")
                ),
            }
            for m in c21.P1_LADDER
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    c21.verify_plan_sha256()
    ck_dir = c21.T21_DIR / "checkpoints" / "stage2_p1_sdense"
    ck_dir.mkdir(parents=True, exist_ok=True)
    (ck_dir / "promoted").mkdir(parents=True, exist_ok=True)

    case_summaries = {}
    for case in c21.P1_CASES:
        case_summaries[case] = run_case_stage2(case, ck_dir, t0)

    payload = {
        "stage": "stage2_p1_sdense",
        "cases": case_summaries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": c21.memory_snapshot(),
    }
    c21.save_checkpoint_atomic(ck_dir / "stage2_summary.json", payload)
    print(f"\n=== Stage 2 COMPLETE in {payload['elapsed_s']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
