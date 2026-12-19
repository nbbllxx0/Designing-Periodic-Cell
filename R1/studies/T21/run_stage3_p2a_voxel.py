"""Task T21 Stage 3: Stratum P2a Thin-Bar Voxel Matched-Vertex Qualification (42 Meshes x 4 Vertices = 168 Pencils).

For all 42 controlled voxel meshes of ho_cb_c0.6191_w0.0657_nu0.3:
  - Groups paired (hex8i, hex8) meshes on identical (n, phase, sampling_mode, s) voxelization.
  - Verifies exact identity against tasks/T03/thinbar_diagnosis.json (ndof, ne, density, full/partial/absent)
    and bit-identical partial-element matrices Ke/Me between hex8 and hex8i.
  - Runs canonical T15-qualified complex-2N tight Method A (n = 20, 30, 40; 120 pencils) and
    Method B (n = 60; 48 pencils, including mandatory Gamma/non-Gamma stiffness-spectrum verification),
    with use_real_fastpath=False because the optional real-N fast path did not clear the frozen
    Stage 0 |dlam| <= 1e-13 gate.
  - Explicitly tags the 20 pencils overlapping T20 Stratum W3a (`prior_T20_checker_overlap = True`).
  - Atomically checkpoints every pencil under work/tasks/T21/checkpoints/stage3_p2a/.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T21_DIR = Path(__file__).resolve().parent
if str(T21_DIR) not in sys.path:
    sys.path.insert(0, str(T21_DIR))

import numpy as np  # noqa: E402
import t21_core as c21  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    c21.verify_plan_sha256()
    ck_dir = c21.T21_DIR / "checkpoints" / "stage3_p2a"
    ck_dir.mkdir(parents=True, exist_ok=True)

    p2_spec = c21.load_p2_spec()
    # Group the 42 runs into 21 (n, phase, sampling_mode, s) pairs of (hex8i, hex8)
    groups: dict[tuple[int, float, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in p2_spec["runs"]:
        gkey = (r["n"], r["phase"], r["sampling_mode"], r["s"])
        groups[gkey][r["element"]] = r

    ordered_gkeys = sorted(groups.keys(), key=lambda x: (x[0], x[1], 0 if x[2] == "default" else 1, x[3]))

    summary_rows = []
    parity_records = {}
    n_total = 0
    n_qualified = 0
    n_overlap = 0
    n_solved_now = 0

    for gkey in ordered_gkeys:
        n, phase, smode, s_val = gkey
        pair = groups[gkey]
        assert "hex8i" in pair and "hex8" in pair, f"Missing element pair for {gkey}"
        parity_path = ck_dir / f"parity_n{n}_ph{phase}_{smode}_s{s_val}.json"

        # Check whether all 8 pencils + parity are already cached (strictly canonical complex_2N)
        need_any = not parity_path.exists()
        for elem in ("hex8i", "hex8"):
            rk = pair[elem]["run_key"]
            for vname, _ in c21.VERTICES_4:
                ex = c21.load_checkpoint(ck_dir / f"{rk}_{vname}.json")
                if (
                    ex is None
                    or ex.get("method") not in ("MethodA_complex_2N", "MethodB_complex_2N")
                    or not (ex.get("qualified") or ex.get("status") == "unresolved_infeasible")
                ):
                    need_any = True

        models = {}
        if need_any:
            print(f"\n=== [Stage 3 P2a] n={n} ph={phase} {smode} (s={s_val}) ===", flush=True)
            cov, sub6, info = c21.voxelize_thinbar(n, phase, s_val)
            m_8i = c21.ThinBarVoxelModel(n, phase, s_val, "hex8i", cov=cov, sub6=sub6, info=info)
            m_8 = c21.ThinBarVoxelModel(n, phase, s_val, "hex8", cov=cov, sub6=sub6, info=info)
            id_8i = c21.verify_voxel_identity_against_t03(m_8i, pair["hex8i"]["t03_run"])
            id_8 = c21.verify_voxel_identity_against_t03(m_8, pair["hex8"]["t03_run"])
            par = c21.verify_hex8_hex8i_partial_parity(m_8i, m_8)
            par_rec = {
                "n": n,
                "phase": phase,
                "sampling_mode": smode,
                "s": s_val,
                "hex8i_identity": id_8i,
                "hex8_identity": id_8,
                "partial_parity": par,
            }
            c21.save_checkpoint_atomic(parity_path, par_rec)
            parity_records[f"n{n}_ph{phase}_{smode}_s{s_val}"] = par_rec
            models = {"hex8i": m_8i, "hex8": m_8}
            del cov, sub6
        else:
            parity_records[f"n{n}_ph{phase}_{smode}_s{s_val}"] = c21.load_checkpoint(parity_path)

        try:
            for elem in ("hex8i", "hex8"):
                rinfo = pair[elem]
                rk = rinfo["run_key"]
                t03_kres = rinfo["t03_run"]["k_results"]
                is_ov = bool(rinfo["prior_T20_mesh_overlap"])
                sub_stratum = (
                    f"P2-n{n}"
                    if n <= 40
                    else ("P2-n60-ph0" if phase == 0.0 else "P2-n60-ph25_50")
                )

                for k_idx, (vname, k_rad) in enumerate(c21.VERTICES_4):
                    n_total += 1
                    if is_ov:
                        n_overlap += 1
                    ck_p = ck_dir / f"{rk}_{vname}.json"
                    ex = c21.load_checkpoint(ck_p)
                    if (
                        ex is None
                        or ex.get("method") not in ("MethodA_complex_2N", "MethodB_complex_2N")
                        or not (ex.get("qualified") or ex.get("status") == "unresolved_infeasible")
                    ):
                        if time.perf_counter() - t0 > c21.OVERALL_COMPUTE_CAP_S:
                            raise RuntimeError("Stage 3 hit overall compute wall-time cap!")
                        ex = c21.solve_and_package_pencil(
                            stratum=sub_stratum,
                            case=rk,
                            model_name=f"amm_{elem}",
                            level=n,
                            phase=phase,
                            sampling_mode=smode,
                            s_val=s_val,
                            element=elem,
                            k_rad=k_rad,
                            k_index=k_idx,
                            k_label_str=vname,
                            nu=c21.THINBAR_NU,
                            below_band=c21.THINBAR_NB,
                            model=models[elem],
                            t03_rec=t03_kres[vname],
                            m_eff_lo=c21.P2_SCREEN_MEFF["lo"],
                            m_eff_hi=c21.P2_SCREEN_MEFF["hi"],
                            prior_t20_overlap=is_ov,
                            use_real_fastpath=False,
                        )
                        c21.save_checkpoint_atomic(ck_p, ex)
                        n_solved_now += 1
                        print(
                            f"  [{rk:32s} {vname:5s}] {ex.get('method')} qual={ex.get('qualified')} "
                            f"df_lo={ex['lo']['df_signed']:+.2e} df_hi={ex['hi']['df_signed']:+.2e} "
                            f"u_hi={ex['hi']['u_idx']:.2e} ov={is_ov} t={ex.get('time_s'):.1f}s",
                            flush=True,
                        )

                    if ex.get("qualified"):
                        n_qualified += 1
                    summary_rows.append(
                        {
                            "stratum": sub_stratum,
                            "run_key": rk,
                            "n": n,
                            "phase": phase,
                            "sampling_mode": smode,
                            "s": s_val,
                            "element": elem,
                            "k_label": vname,
                            "prior_T20_checker_overlap": is_ov,
                            "method": ex.get("method"),
                            "qualified": bool(ex.get("qualified")),
                            "df_lo": ex.get("lo", {}).get("df_signed"),
                            "df_hi": ex.get("hi", {}).get("df_signed"),
                            "u_lo": ex.get("lo", {}).get("u_idx"),
                            "u_hi": ex.get("hi", {}).get("u_idx"),
                            "rel_res_K_lo": ex.get("lo", {}).get("rel_res_K"),
                            "rel_res_K_hi": ex.get("hi", {}).get("rel_res_K"),
                            "time_s": ex.get("time_s"),
                        }
                    )
        finally:
            models.clear()
            c21.free_gc()

    summary = {
        "stage": "stage3_p2a_voxel",
        "n_total": n_total,
        "n_qualified": n_qualified,
        "n_prior_T20_overlap": n_overlap,
        "n_novel_sealed": n_total - n_overlap,
        "n_solved_now": n_solved_now,
        "n_partial_parity_pairs_verified": len(parity_records),
        "all_partial_parity_bit_identical": bool(
            all(v["partial_parity"]["bit_identical"] for v in parity_records.values())
        ),
        "max_abs_df_lo": float(max(abs(r["df_lo"]) for r in summary_rows if r["df_lo"] is not None)),
        "max_abs_df_hi": float(max(abs(r["df_hi"]) for r in summary_rows if r["df_hi"] is not None)),
        "max_u_lo": float(max(r["u_lo"] for r in summary_rows if r["u_lo"] is not None)),
        "max_u_hi": float(max(r["u_hi"] for r in summary_rows if r["u_hi"] is not None)),
        "rows": summary_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": c21.memory_snapshot(),
    }
    c21.save_checkpoint_atomic(ck_dir / "stage3_summary.json", summary)
    print(
        f"\n=== Stage 3 COMPLETE: {n_qualified}/{n_total} qualified (overlap={n_overlap}, novel={n_total - n_overlap}), "
        f"max|df_lo|={summary['max_abs_df_lo']:.3e}, max|df_hi|={summary['max_abs_df_hi']:.3e}, "
        f"elapsed={summary['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
