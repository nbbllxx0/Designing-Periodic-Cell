"""Stage 2 of Task T20: Stratum W2 — BCC and Schwarz P Q2 residual maxima.

Targets both pooled non-rigid near-Gamma iteration-cap maxima and bounding-band maxima on:
  - W2c: strut_bcc n=16 (N=37,302): near-Gamma [0.000953, 0.000953, 0] (prior_T15_overlap) & [0.25, 0.25, 0]
  - W2b: strut_bcc n=20 (N=66,846): near-Gamma [0.000953, 0.000953, 0] & [0.25, 0.25, 0]
  - W2e: tpms_schwarzp n=16 (N=38,922): [0.003125, 0, 0] & [1, 0.5, 0]
  - W2d: tpms_schwarzp n=20 (N=70,098): [0.003125, 0, 0], [0.75, 0, 0], plus optical max-residual k
  - W2a: strut_bcc n=30 (N=186,534, complex 2N=373,068): [0.000953, 0.000953, 0] (overall Q2 max 4.807e-5),
         plus [0.0031, 0, 0] and [0.003125, 0, 0] via Method B (bands 1, 2, 3, 12, 13) under the Sec. 6 RAM/time gate.

Atomic per-pencil JSON checkpointing under tasks/T20/checkpoints/W2/.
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


def find_archived_record(recs: list[dict[str, Any]], k_over_pi_approx: list[float], tol: float = 1e-3) -> dict[str, Any]:
    target = np.asarray(k_over_pi_approx, dtype=np.float64) * np.pi
    best = min(recs, key=lambda r: float(np.linalg.norm(np.asarray(r["k"], dtype=np.float64) - target)))
    dist = float(np.linalg.norm(np.asarray(best["k"], dtype=np.float64) - target))
    if dist > tol:
        raise RuntimeError(f"Could not find archived k near {k_over_pi_approx}; closest={np.array(best['k'])/np.pi}, dist={dist}")
    return best


def is_t15_overlap_w2(case: str, n: int, k_rad: np.ndarray) -> bool:
    if case != "strut_bcc_R0.27_r0.06_nu0.342" or n != 16:
        return False
    kp = k_rad / np.pi
    return bool(np.allclose(kp, [0.000953, 0.000953, 0.0], atol=1e-4) or np.allclose(kp, [0.0, 0.0, 0.0], atol=1e-9))


def build_band_diff_entries(res: dict[str, Any], rec_hist: dict[str, Any], bands_1based: list[int]) -> list[dict[str, Any]]:
    out = []
    for b in bands_1based:
        mb = core.extract_mode_record(res, b)
        f_h = float(rec_hist["f"][b - 1])
        lam_h = float(rec_hist["lam"][b - 1])
        rr_h = float(rec_hist["rel_res"][b - 1])
        f_c = float(mb["f_star"])
        f_lo = mb["certified_f_star_lo"]
        f_hi = float(mb["certified_f_star_hi"])
        out.append(
            {
                "band_1based": b,
                "is_rigid": bool(mb.get("is_rigid", False)),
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
            }
        )
    return out


def run_medium_level(sub_id: str, case: str, n: int, k_specs: list[tuple[str, list[float] | None]], ckpt_dir: Path) -> list[dict[str, Any]]:
    a = arch.load_case_archive(case)
    nb = int(a["below_band"])
    nu = float(a["nu"])
    nev = nb + 4
    recs = arch.dedup_records(a["q2_levels"][n]["records"])

    # Resolve target records (including dynamic optical max-residual k if requested)
    targets: list[tuple[str, dict[str, Any]]] = []
    seen_k: set[tuple[float, ...]] = set()
    for tag, kp in k_specs:
        if tag == "optical_max_res":
            best = max(recs, key=lambda r: float(max(r["rel_res"][3:])))
            rec = best
        else:
            assert kp is not None
            rec = find_archived_record(recs, kp)
        kkey = tuple(np.round(rec["k"], 9).tolist())
        if kkey in seen_k:
            continue
        seen_k.add(kkey)
        targets.append((tag, rec))

    # Check if all already done before building Q2 model
    briefs: list[dict[str, Any]] = []
    need_any = False
    for tag, rec in targets:
        ck = ckpt_dir / f"{sub_id}_{case}_n{n}_{tag}.json"
        ex = core.load_checkpoint(ck)
        if ex is not None and ex.get("qualified"):
            briefs.append(ex["brief"])
        else:
            need_any = True

    if not need_any:
        print(f"  [RESUME] {sub_id} {case} n={n}: all {len(targets)} checkpoints already qualified.", flush=True)
        return briefs

    cov, sub, _ = core.export_or_load_fcm_arrays(case, a["spec"], n, a["fcm_info"][str(n)])
    model = t15.BccQ2FcmModel(cov, sub, nu=nu, qsub=2)
    E_rig = model.rigid_translation_basis()
    print(f"\n[{sub_id}] {case} n={n}: N={model.setup_info['n_dofs_reduced']}, {len(targets)} targets", flush=True)

    briefs = []
    for tag, rec in targets:
        ck = ckpt_dir / f"{sub_id}_{case}_n{n}_{tag}.json"
        ex = core.load_checkpoint(ck)
        if ex is not None and ex.get("qualified"):
            print(f"  [RESUME] {ck.name}", flush=True)
            briefs.append(ex["brief"])
            continue

        k_rad = np.asarray(rec["k"], dtype=np.float64)
        k_over_pi = (k_rad / np.pi).tolist()
        K, M, mat_info = model.reduced_matrices(k_rad)
        assert int(K.shape[0]) == int(rec["ndof"]), (K.shape[0], rec["ndof"])
        res = core.solve_and_certify_method_a(
            K,
            M,
            nev=nev,
            nu=nu,
            k_rad=k_rad,
            E_rig=E_rig,
            expected_rigid_mass_vol=model.density,
            use_real_fastpath=True,
        )
        bdiffs = build_band_diff_entries(res, rec, list(range(1, nev + 1)))
        ac_max_df = max(abs(x["df_signed"]) for x in bdiffs[:3] if not x["is_rigid"]) if any(not x["is_rigid"] for x in bdiffs[:3]) else 0.0
        bb_max_df = max(abs(bdiffs[nb - 1]["df_signed"]), abs(bdiffs[nb]["df_signed"]))
        overlap = is_t15_overlap_w2(case, n, k_rad)

        brief = {
            "sub_id": sub_id,
            "case": case,
            "level": n,
            "tag": tag,
            "k_over_pi": [round(x, 6) for x in k_over_pi],
            "ndof": int(K.shape[0]),
            "method": res["method"],
            "qualified": bool(res["qualified"]),
            "prior_T15_qualification_overlap": overlap,
            "hist_max_res_nr": float(max(r for r, l in zip(rec["rel_res"], rec["lam"]) if abs(l) > 1e-9)),
            "hist_bb_max_res": float(max(rec["rel_res"][nb - 1], rec["rel_res"][nb])),
            "ac_max_abs_df": ac_max_df,
            "bb_max_abs_df": bb_max_df,
            "b_lo_df_signed": bdiffs[nb - 1]["df_signed"],
            "b_hi_df_signed": bdiffs[nb]["df_signed"],
            "b_lo_u_idx": bdiffs[nb - 1]["u_idx"],
            "b_hi_u_idx": bdiffs[nb]["u_idx"],
            "time_s": res["timing_s"]["total"],
        }
        payload = {
            "stratum": "W2",
            "sub_id": sub_id,
            "case": case,
            "model": "q2_fcm",
            "level": n,
            "phase": 0.0,
            "tag": tag,
            "nu": nu,
            "below_band": nb,
            "k_rad": k_rad.tolist(),
            "k_over_pi": k_over_pi,
            "prior_T15_qualification_overlap": overlap,
            "mat_info": mat_info,
            "qualified": bool(res["qualified"]),
            "solve": res,
            "band_diffs": bdiffs,
            "brief": brief,
        }
        core.save_checkpoint_atomic(ck, payload)
        briefs.append(brief)
        print(
            f"  [{tag:16s}] k/pi={np.round(k_over_pi, 6).tolist()}: qual={res['qualified']}, "
            f"ac_max|df|={ac_max_df:.3e}, bb_max|df|={bb_max_df:.3e}, "
            f"u_bb=({bdiffs[nb-1]['u_idx']:.2e}, {bdiffs[nb]['u_idx']:.2e}), t={res['timing_s']['total']:.1f}s"
            + (" [T15_OVERLAP]" if overlap else ""),
            flush=True,
        )

    del model
    core.free_gc()
    return briefs


def run_w2a_bcc_n30(ckpt_dir: Path) -> list[dict[str, Any]]:
    """W2a: strut_bcc n=30 (N=186,534, complex 2N=373,068) near-Gamma cap-hit points via Method B."""
    case = "strut_bcc_R0.27_r0.06_nu0.342"
    n = 30
    a = arch.load_case_archive(case)
    nb = int(a["below_band"])
    nu = float(a["nu"])
    recs = arch.dedup_records(a["q2_levels"][n]["records"])

    # Identify all 3 complex near-Gamma k in archived q2_n30 (ordered by max residual desc so 4.807e-5 runs FIRST!)
    cplx_recs = [r for r in recs if not arch.is_real_vertex_k(r["k"])]
    cplx_recs.sort(key=lambda r: float(max(r["rel_res"])), reverse=True)

    briefs: list[dict[str, Any]] = []
    need_any = False
    for idx, rec in enumerate(cplx_recs):
        ck = ckpt_dir / f"W2a_{case}_n30_cplx{idx:02d}.json"
        ex = core.load_checkpoint(ck)
        if ex is not None and (ex.get("qualified") or ex.get("status") == "unresolved_infeasible"):
            briefs.append(ex["brief"])
        else:
            need_any = True

    if not need_any:
        print(f"  [RESUME] W2a {case} n=30: all {len(cplx_recs)} complex checkpoints present.", flush=True)
        return briefs

    ok_ram, snap = core.check_ram_gate("W2a_bcc_n30_setup")
    if not ok_ram:
        print(f"  [SKIP RAM] W2a {case} n=30 blocked by RAM gate: {snap}", flush=True)
        return briefs

    cov, sub, _ = core.export_or_load_fcm_arrays(case, a["spec"], n, a["fcm_info"]["30"])
    model = t15.BccQ2FcmModel(cov, sub, nu=nu, qsub=2)
    print(f"\n[W2a] {case} n=30: N={model.setup_info['n_dofs_reduced']}, {len(cplx_recs)} complex near-Gamma k", flush=True)

    briefs = []
    for idx, rec in enumerate(cplx_recs):
        ck = ckpt_dir / f"W2a_{case}_n30_cplx{idx:02d}.json"
        ex = core.load_checkpoint(ck)
        if ex is not None and (ex.get("qualified") or ex.get("status") == "unresolved_infeasible"):
            print(f"  [RESUME] {ck.name}", flush=True)
            briefs.append(ex["brief"])
            continue

        k_rad = np.asarray(rec["k"], dtype=np.float64)
        k_over_pi = (k_rad / np.pi).tolist()
        ok_ram, snap = core.check_ram_gate(f"W2a_bcc_n30_k{idx}")
        if not ok_ram:
            brief = {
                "sub_id": "W2a",
                "case": case,
                "level": 30,
                "tag": f"cplx{idx:02d}",
                "k_over_pi": [round(x, 6) for x in k_over_pi],
                "ndof": int(rec["ndof"]),
                "qualified": False,
                "status": "unresolved_infeasible",
                "reason": f"ram_gate:{snap}",
            }
            core.save_checkpoint_atomic(ck, {"stratum": "W2", "sub_id": "W2a", "qualified": False, "status": "unresolved_infeasible", "brief": brief})
            briefs.append(brief)
            continue

        K, M, mat_info = model.reduced_matrices(k_rad)
        assert int(K.shape[0]) == int(rec["ndof"]), (K.shape[0], rec["ndof"])

        # Target bands: acoustic band 1 (shift sigma=0.0, side='above'), band 12 (side='below'), band 13 (side='above')
        f12_h = float(rec["f"][nb - 1])
        f13_h = float(rec["f"][nb])
        sig_gap = sb.f_star_to_sigma(0.5 * (f12_h + f13_h), nu)
        targets = [
            {"band_1based": 1, "side": "above", "lam_hint": float(rec["lam"][0]), "sigma_hint": 0.0, "m_eff": 2.125e-3},
            {"band_1based": nb, "side": "below", "lam_hint": float(rec["lam"][nb - 1]), "sigma_hint": sig_gap, "m_eff": 2.125e-3},
            {"band_1based": nb + 1, "side": "above", "lam_hint": float(rec["lam"][nb]), "sigma_hint": sig_gap, "m_eff": 1.031e-2},
        ]
        res = core.solve_and_certify_method_b(
            K,
            M,
            nu=nu,
            k_rad=k_rad,
            targets=targets,
            use_real_fastpath=False,
            use_b1_mass_solve=True,
            time_cap_s=core.PER_PENCIL_CAP_S,
            E_rig=model.rigid_translation_basis(),
            expected_rigid_mass_vol=model.density,
        )
        del K, M
        core.free_gc()

        if res.get("status") == "unresolved_infeasible":
            brief = {
                "sub_id": "W2a",
                "case": case,
                "level": 30,
                "tag": f"cplx{idx:02d}",
                "k_over_pi": [round(x, 6) for x in k_over_pi],
                "ndof": int(rec["ndof"]),
                "qualified": False,
                "status": "unresolved_infeasible",
                "reason": res.get("reason"),
            }
            core.save_checkpoint_atomic(ck, {"stratum": "W2", "sub_id": "W2a", "qualified": False, "status": "unresolved_infeasible", "solve": res, "brief": brief})
            briefs.append(brief)
            print(f"  [W2a cplx{idx:02d}] INFEASIBLE: {res.get('reason')}", flush=True)
            continue

        bdiffs = build_band_diff_entries(res, rec, [1, nb, nb + 1])
        brief = {
            "sub_id": "W2a",
            "case": case,
            "level": 30,
            "tag": f"cplx{idx:02d}",
            "k_over_pi": [round(x, 6) for x in k_over_pi],
            "ndof": int(rec["ndof"]),
            "method": res["method"],
            "qualified": bool(res["qualified"]),
            "prior_T15_qualification_overlap": False,
            "b1_hist_res": float(rec["rel_res"][0]),
            "b1_df_signed": bdiffs[0]["df_signed"],
            "b1_u_idx": bdiffs[0]["u_idx"],
            "b1_pos_valid": bdiffs[0]["positive_lower_bound_validated"],
            "b_lo_df_signed": bdiffs[1]["df_signed"],
            "b_hi_df_signed": bdiffs[2]["df_signed"],
            "b_lo_u_idx": bdiffs[1]["u_idx"],
            "b_hi_u_idx": bdiffs[2]["u_idx"],
            "max_pardiso_mib": res["max_pardiso_peak_mib"],
            "time_s": res["timing_s"]["total"],
        }
        payload = {
            "stratum": "W2",
            "sub_id": "W2a",
            "case": case,
            "model": "q2_fcm",
            "level": 30,
            "phase": 0.0,
            "tag": f"cplx{idx:02d}",
            "nu": nu,
            "below_band": nb,
            "k_rad": k_rad.tolist(),
            "k_over_pi": k_over_pi,
            "prior_T15_qualification_overlap": False,
            "mat_info": mat_info,
            "qualified": bool(res["qualified"]),
            "solve": res,
            "band_diffs": bdiffs,
            "brief": brief,
        }
        core.save_checkpoint_atomic(ck, payload)
        briefs.append(brief)
        print(
            f"  [W2a cplx{idx:02d}] k/pi={np.round(k_over_pi, 6).tolist()}: qual={res['qualified']}, "
            f"b1_df={bdiffs[0]['df_signed']:.3e} (pos_ok={bdiffs[0]['positive_lower_bound_validated']}), "
            f"b12_df={bdiffs[1]['df_signed']:.3e}, b13_df={bdiffs[2]['df_signed']:.3e}, "
            f"mem={res['max_pardiso_peak_mib']:.0f} MiB, t={res['timing_s']['total']:.1f}s",
            flush=True,
        )

    del model
    core.free_gc()
    return briefs


def main():
    t0 = time.perf_counter()
    ckpt_dir = T20_DIR / "checkpoints" / "W2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print("=== Stage 2: Stratum W2 (BCC & Schwarz P Q2 Residual Maxima) ===", flush=True)

    rows: list[dict[str, Any]] = []
    # Medium-N first (fast, guaranteed to succeed)
    rows.extend(
        run_medium_level(
            "W2c",
            "strut_bcc_R0.27_r0.06_nu0.342",
            16,
            [("near_gamma_cap", [0.000953, 0.000953, 0.0]), ("bb_max", [0.25, 0.25, 0.0])],
            ckpt_dir,
        )
    )
    rows.extend(
        run_medium_level(
            "W2b",
            "strut_bcc_R0.27_r0.06_nu0.342",
            20,
            [("near_gamma_cap", [0.000953, 0.000953, 0.0]), ("bb_max", [0.25, 0.25, 0.0])],
            ckpt_dir,
        )
    )
    rows.extend(
        run_medium_level(
            "W2e",
            "tpms_schwarzp_d0.25_nu0.3",
            16,
            [("near_gamma_cap", [0.003125, 0.0, 0.0]), ("bb_max", [1.0, 0.5, 0.0])],
            ckpt_dir,
        )
    )
    rows.extend(
        run_medium_level(
            "W2d",
            "tpms_schwarzp_d0.25_nu0.3",
            20,
            [("near_gamma_cap", [0.003125, 0.0, 0.0]), ("bb_max", [0.75, 0.0, 0.0]), ("optical_max_res", None)],
            ckpt_dir,
        )
    )
    # Large complex N=186,534 (W2a)
    rows.extend(run_w2a_bcc_n30(ckpt_dir))

    out = {
        "stage": "Stage2_W2",
        "n_pencils": len(rows),
        "n_qualified": sum(1 for r in rows if r.get("qualified")),
        "rows": rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    core.save_checkpoint_atomic(ckpt_dir / "w2_summary.json", out)
    print(f"\n=== Stage 2 (W2) complete in {out['elapsed_s']:.1f}s | qualified={out['n_qualified']}/{out['n_pencils']} ===", flush=True)


if __name__ == "__main__":
    main()
