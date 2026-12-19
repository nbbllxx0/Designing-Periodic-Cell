"""Task T21 Stage 4: Stratum P2b Predetermined 39-Point S_vox Screening on Thin-Bar Ablation Meshes.

Screens all 35 non-vertex complex wave vectors of S_vox (K_amm,37 union S_carried_Q2 = 39 total)
by tight Sylvester inertia (piv_eps=13) and promotes every unexcluded competitor to a full certified
solve, executing strictly in priority order under Section 6.2 RAM/wall-time gates:
  - Priority 1: all 30 meshes at n in {20, 30, 40} (P2-n20, P2-n30, P2-n40)
  - Priority 2: all 4 guard-driving phase=0.0 meshes at n = 60 (P2-n60-ph0)
  - Priority 3: the 8 factorial-only phase in {0.25, 0.5} meshes at n = 60 (P2-n60-ph25_50)

Any mesh gated by RAM (RSS > 48 GiB or avail < 16 GiB) or overall compute time cap (14.5 h) is
cleanly recorded as `screen_gated_infeasible` so Stage 5 explicitly scopes it to matched-vertex
(`fixed_k_only`) without ever failing silently.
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
    kp = np.asarray(k_rad, dtype=np.float64) / np.pi
    return tuple(0 if abs(x - round(x)) <= 1e-10 else 1 for x in kp)


def _load_stage3_vertices(run_key: str) -> list[dict[str, Any]]:
    s3_dir = c21.T21_DIR / "checkpoints" / "stage3_p2a"
    recs = []
    for vname, _ in c21.VERTICES_4:
        p = s3_dir / f"{run_key}_{vname}.json"
        rec = c21.load_checkpoint(p)
        if rec is None or not rec.get("qualified"):
            raise RuntimeError(f"Missing or unqualified Stage 3 checkpoint: {p}")
        recs.append(rec)
    return recs


def _promoted_path(ck_dir: Path, run_key: str, k_idx: int, k_rad: np.ndarray) -> Path:
    return ck_dir / "promoted" / f"{run_key}_k{k_idx:02d}_{c21.k_tag(k_rad)}.json"


def _mesh_priority(r: dict[str, Any]) -> tuple[int, int, float, int, int]:
    n = int(r["n"])
    ph = float(r["phase"])
    sm = 0 if r["sampling_mode"] == "default" else 1
    el = 0 if r["element"] == "hex8i" else 1
    if n <= 40:
        prio = 1
    elif ph == 0.0:
        prio = 2
    else:
        prio = 3
    return (prio, n, ph, sm, el)


def screen_one_mesh(
    rinfo: dict[str, Any],
    ks_vox: list[np.ndarray],
    ks_vox_in_amm37: list[bool],
    ck_dir: Path,
    t_global0: float,
    overall_cap_s: float,
) -> dict[str, Any]:
    rk = rinfo["run_key"]
    n = int(rinfo["n"])
    ph = float(rinfo["phase"])
    smode = str(rinfo["sampling_mode"])
    s_val = int(rinfo["s"])
    elem = str(rinfo["element"])
    prio = _mesh_priority(rinfo)[0]
    sub_stratum = f"P2-n{n}" if n <= 40 else ("P2-n60-ph0" if ph == 0.0 else "P2-n60-ph25_50")
    nb = c21.THINBAR_NB
    nu = c21.THINBAR_NU
    m_eff_lo = c21.P2_SCREEN_MEFF["lo"]
    m_eff_hi = c21.P2_SCREEN_MEFF["hi"]

    scr_path = ck_dir / f"screen_{rk}.json"
    vert_recs = _load_stage3_vertices(rk)
    e_lo_cur = float(max(r["lo"]["f_lo_cert"] for r in vert_recs))
    e_hi_cur = float(min(r["hi"]["f_hi_cert"] for r in vert_recs))

    extra_indices = list(range(4, len(ks_vox)))  # 35 non-vertex complex wave vectors
    extra_ordered = sorted(extra_indices, key=lambda idx: (_k_pattern_group(ks_vox[idx]), idx))

    ex_scr = c21.load_checkpoint(scr_path)
    screened_map: dict[str, dict[str, Any]] = dict(ex_scr.get("screened", {})) if ex_scr is not None else {}

    # Restore tightened bounds from already-promoted solved checkpoints
    for k_str, entry in screened_map.items():
        if entry.get("promoted"):
            k_idx = int(k_str)
            pp = _promoted_path(ck_dir, rk, k_idx, ks_vox[k_idx])
            pr = c21.load_checkpoint(pp)
            if pr and pr.get("qualified"):
                e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))

    todo = []
    for k_idx in extra_ordered:
        ent = screened_map.get(str(k_idx))
        if ent is None:
            todo.append(k_idx)
        elif ent.get("promoted"):
            pp = _promoted_path(ck_dir, rk, k_idx, ks_vox[k_idx])
            pr = c21.load_checkpoint(pp)
            if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                todo.append(k_idx)

    if not todo:
        print(f"  [Prio {prio} CACHED] {rk:34s} (35/35 extra k done)", flush=True)
        return ex_scr

    # Pre-mesh time & RAM check
    elapsed_global = time.perf_counter() - t_global0
    if elapsed_global > overall_cap_s:
        payload = {
            "run_key": rk,
            "stratum": sub_stratum,
            "priority": prio,
            "n": n,
            "phase": ph,
            "sampling_mode": smode,
            "s": s_val,
            "element": elem,
            "n_extra": len(extra_indices),
            "complete": False,
            "gated_reason": f"time_cap_reached:{elapsed_global:.1f}s>{overall_cap_s:.1f}s",
            "e_lo_final_screen": e_lo_cur,
            "e_hi_final_screen": e_hi_cur,
            "screened": screened_map,
        }
        c21.save_checkpoint_atomic(scr_path, payload)
        print(f"  [Prio {prio} TIME-GATED] {rk:34s} ({payload['gated_reason']})", flush=True)
        return payload

    ok_ram, snap = c21.check_ram_gate(f"Stage4_pre_{rk}")
    if not ok_ram:
        payload = {
            "run_key": rk,
            "stratum": sub_stratum,
            "priority": prio,
            "n": n,
            "phase": ph,
            "sampling_mode": smode,
            "s": s_val,
            "element": elem,
            "n_extra": len(extra_indices),
            "complete": False,
            "gated_reason": f"ram_gate:{snap}",
            "e_lo_final_screen": e_lo_cur,
            "e_hi_final_screen": e_hi_cur,
            "screened": screened_map,
        }
        c21.save_checkpoint_atomic(scr_path, payload)
        print(f"  [Prio {prio} RAM-GATED] {rk:34s} ({payload['gated_reason']})", flush=True)
        return payload

    print(
        f"\n=== [Stage 4 Prio {prio} {sub_stratum}] {rk} (todo={len(todo)}/35, "
        f"e_lo={e_lo_cur:.6f}, e_hi={e_hi_cur:.6f}) ===",
        flush=True,
    )
    t_m0 = time.perf_counter()
    model = c21.ThinBarVoxelModel(n, ph, s_val, elem)
    c21.verify_voxel_identity_against_t03(model, rinfo["t03_run"])
    ps_cplx = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
    gated_reason = None
    n_done = 0

    try:
        for k_idx in todo:
            if time.perf_counter() - t_global0 > overall_cap_s:
                gated_reason = f"time_cap_reached:{time.perf_counter() - t_global0:.1f}s"
                print(f"  [TIME CAP] Stopping {rk} cleanly at k={k_idx}", flush=True)
                break

            ok_ram, snap = c21.check_ram_gate(f"Stage4_{rk}_k{k_idx}")
            if not ok_ram:
                gated_reason = f"ram_gate:{snap}"
                print(f"  [RAM GATE] Stopping {rk} cleanly at k={k_idx}", flush=True)
                break

            k_rad = ks_vox[k_idx]
            k_lbl = c21.k_label(k_rad)
            k_ov_pi = k_rad / np.pi
            t20_status = c21.classify_t20_w3_pencil_overlap(
                n, ph, smode, elem, k_ov_pi, coverage=p2_spec["t20_w3_coverage"]
            )
            is_ov_solved = bool(t20_status == "prior_t20_solved")
            is_ov_mesh_k37 = bool(rinfo["prior_T20_mesh_overlap"] and ks_vox_in_amm37[k_idx])

            d_lo = c21.delta_screen(e_lo_cur, m_eff_lo)
            d_hi = c21.delta_screen(e_hi_cur, m_eff_hi)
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
                "in_amm37": bool(ks_vox_in_amm37[k_idx]),
                "prior_T20_status": t20_status,
                "prior_T20_solved": is_ov_solved,
                "prior_T20_mesh_k37_membership": is_ov_mesh_k37,
                "prior_T20_checker_overlap": is_ov_solved,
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
                pp = _promoted_path(ck_dir, rk, k_idx, k_rad)
                pr = c21.load_checkpoint(pp)
                if pr is None or not (pr.get("qualified") or pr.get("status") == "unresolved_infeasible"):
                    # Free screening solver before full solve on large n>=40 meshes to keep RAM minimal
                    if n >= 40:
                        ps_cplx.free()
                        c21.free_gc()
                    pr = c21.solve_and_package_pencil(
                        stratum=sub_stratum,
                        case=rk,
                        model_name=f"amm_{elem}",
                        level=n,
                        phase=ph,
                        sampling_mode=smode,
                        s_val=s_val,
                        element=elem,
                        k_rad=k_rad,
                        k_index=k_idx,
                        k_label_str=k_lbl,
                        nu=nu,
                        below_band=nb,
                        model=model,
                        t03_rec=None,
                        m_eff_lo=m_eff_lo,
                        m_eff_hi=m_eff_hi,
                        prior_t20_overlap=is_ov_solved,
                        f_lo_hint=e_lo_cur,
                        f_hi_hint=e_hi_cur,
                    )
                    c21.save_checkpoint_atomic(pp, pr)
                entry["promoted_qualified"] = bool(pr.get("qualified"))
                entry["promoted_f_lo_cert"] = pr.get("lo", {}).get("f_cert")
                entry["promoted_f_hi_cert"] = pr.get("hi", {}).get("f_cert")
                if pr.get("qualified"):
                    e_lo_cur = max(e_lo_cur, float(pr["lo"]["f_lo_cert"]))
                    e_hi_cur = min(e_hi_cur, float(pr["hi"]["f_hi_cert"]))
                print(
                    f"  [PROM {rk} k{k_idx:02d} {k_lbl}] lo={prom_lo} hi={prom_hi} "
                    f"qual={pr.get('qualified')} f6={pr.get('lo',{}).get('f_cert')} "
                    f"f7={pr.get('hi',{}).get('f_cert')} t={pr.get('time_s')}s",
                    flush=True,
                )

            screened_map[str(k_idx)] = entry
            n_done += 1

            if promoted or (n_done % 5 == 0) or (k_idx == todo[-1]):
                all_done = (len(screened_map) == len(extra_indices)) and (gated_reason is None)
                c21.save_checkpoint_atomic(
                    scr_path,
                    {
                        "run_key": rk,
                        "stratum": sub_stratum,
                        "priority": prio,
                        "n": n,
                        "phase": ph,
                        "sampling_mode": smode,
                        "s": s_val,
                        "element": elem,
                        "n_extra": len(extra_indices),
                        "complete": all_done,
                        "gated_reason": gated_reason,
                        "e_lo_final_screen": e_lo_cur,
                        "e_hi_final_screen": e_hi_cur,
                        "screened": screened_map,
                        "elapsed_mesh_s": round(time.perf_counter() - t_m0, 2),
                    },
                )
    finally:
        ps_cplx.free()
        del model
        c21.free_gc()

    final_rec = c21.load_checkpoint(scr_path)
    if final_rec is None:
        final_rec = {
            "run_key": rk,
            "stratum": sub_stratum,
            "priority": prio,
            "n": n,
            "phase": ph,
            "sampling_mode": smode,
            "s": s_val,
            "element": elem,
            "n_extra": len(extra_indices),
            "complete": False,
            "gated_reason": gated_reason,
            "e_lo_final_screen": e_lo_cur,
            "e_hi_final_screen": e_hi_cur,
            "screened": screened_map,
            "elapsed_mesh_s": round(time.perf_counter() - t_m0, 2),
        }
        c21.save_checkpoint_atomic(scr_path, final_rec)

    n_ex = sum(1 for v in final_rec["screened"].values() if v.get("status") == "excluded")
    n_pr = sum(1 for v in final_rec["screened"].values() if v.get("promoted"))
    print(
        f"  [DONE {rk}] complete={final_rec['complete']} excl={n_ex} prom={n_pr} "
        f"t={time.perf_counter() - t_m0:.1f}s rss={c21.memory_snapshot()['rss_gib']:.2f}GiB",
        flush=True,
    )
    return final_rec


def main() -> None:
    t0 = time.perf_counter()
    c21.verify_plan_sha256()
    ck_dir = c21.T21_DIR / "checkpoints" / "stage4_p2b_svox"
    ck_dir.mkdir(parents=True, exist_ok=True)
    (ck_dir / "promoted").mkdir(parents=True, exist_ok=True)

    # Allow optional CLI arg for remaining global budget if invoked after earlier stages
    cap_s = c21.OVERALL_COMPUTE_CAP_S
    if len(sys.argv) > 1:
        cap_s = float(sys.argv[1])

    p2_spec = c21.load_p2_spec()
    ks_vox = p2_spec["ks_vox"]
    ks_vox_in_amm37 = p2_spec["ks_vox_in_amm37"]
    runs_ordered = sorted(p2_spec["runs"], key=_mesh_priority)

    mesh_summaries = {}
    for rinfo in runs_ordered:
        rec = screen_one_mesh(rinfo, ks_vox, ks_vox_in_amm37, ck_dir, t0, cap_s)
        sc = rec.get("screened", {})
        mesh_summaries[rinfo["run_key"]] = {
            "stratum": rec.get("stratum"),
            "priority": rec.get("priority"),
            "complete": bool(rec.get("complete")),
            "gated_reason": rec.get("gated_reason"),
            "n_screened": len(sc),
            "n_excluded": sum(1 for v in sc.values() if v.get("status") == "excluded"),
            "n_promoted": sum(1 for v in sc.values() if v.get("promoted")),
            "n_unresolved": sum(
                1 for v in sc.values() if v.get("status") not in ("excluded", "promoted", "promoted_unexpected_count")
            ),
        }

    payload = {
        "stage": "stage4_p2b_svox",
        "n_meshes_total": len(runs_ordered),
        "n_meshes_complete": sum(1 for v in mesh_summaries.values() if v["complete"]),
        "n_prio1_complete": sum(1 for v in mesh_summaries.values() if v["priority"] == 1 and v["complete"]),
        "n_prio2_complete": sum(1 for v in mesh_summaries.values() if v["priority"] == 2 and v["complete"]),
        "n_prio3_complete": sum(1 for v in mesh_summaries.values() if v["priority"] == 3 and v["complete"]),
        "meshes": mesh_summaries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": c21.memory_snapshot(),
    }
    c21.save_checkpoint_atomic(ck_dir / "stage4_summary.json", payload)
    print(
        f"\n=== Stage 4 COMPLETE: {payload['n_meshes_complete']}/{payload['n_meshes_total']} meshes complete "
        f"(P1={payload['n_prio1_complete']}/30, P2={payload['n_prio2_complete']}/4, P3={payload['n_prio3_complete']}/8), "
        f"elapsed={payload['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
