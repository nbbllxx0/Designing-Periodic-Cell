"""Dense LAPACK cross-check (m_bar=1), m_bar=3 shifted-K_gen shift diagnostic, and residual breakdown for T14.

Demonstrates on exact cube_bars(c=0.6191, w=0.0657, nu=0.3) that the pre-specified all-mode
rel_res_K <= 1e-9 failure arises from two distinct mechanisms:
1. Soft low-frequency acoustic modes (lambda ~ 2.6e-3 at R, 7.0e-3 to 1.6e-2 at K_gen):
   Even exact dense LAPACK `scipy.linalg.eigh` on m_bar=1 at R gives rel_res_K = 2.15e-9 on band 2
   (backward_fro = 2.56e-16), 1.36e-9 on band 1 (1.62e-16), and 1.28e-9 on band 3 (1.51e-16),
   proving an irreducible float64 stiffness-cancellation floor of ||Ku - lam*Mu||_2 / ||Ku||_2.
2. Clustered upper bands 8, 9, and 11 at Q2_hex_mbar3_all_wraps K_gen (lambda ~ 4.95-5.06):
   At sigma = -0.25 with max_restarts = 60, bands 8, 9, and 11 reached rel_res_K = 1.57e-9, 1.33e-9,
   and 1.42e-9 due to slow single-shift Krylov convergence (NOT float64 cancellation). Re-solving
   the identical m_bar=3 all_wraps K_gen pencil with sigma = -1.0 drives bands 7-12 well below 1e-10
   while reproducing every eigenvalue of the original sigma = -0.25 run to O(1e-14) in f*, whereas
   band 1 remains above 1e-9 due to Mechanism 1.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

TASK_DIR = Path(__file__).resolve().parent
T01_DIR = TASK_DIR.parent / "T01"
for p in (str(TASK_DIR), str(T01_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import scipy.linalg as sla

import box_mesh as bm
import skfem_bloch as sb


def run_dense_crosscheck_m1(c: float = 0.6191, w: float = 0.0657, nu: float = 0.3, nev: int = 12) -> dict:
    t0 = time.perf_counter()
    mesh, sp_info = bm.make_cube_bars_mesh(c=c, w=w, m_bar=1, shift_mode="canonical")
    model = sb.SkfemBlochModel(mesh, element_kind="hex2", nu=nu, intorder=5)
    waves = {
        "Gamma": np.pi * np.array([0.0, 0.0, 0.0]),
        "R": np.pi * np.array([1.0, 1.0, 1.0]),
        "K_gen": np.pi * np.array([0.37, 0.21, 0.13]),
    }
    results = {}
    for wl, k_vec in waves.items():
        K, M, _ = model.reduced_matrices(k_vec)
        K_fro = float(np.linalg.norm(K.data))
        M_fro = float(np.linalg.norm(M.data))
        w_d, V_d = sla.eigh(K.toarray(), M.toarray())
        w_d = np.real(w_d[:nev])
        V_d = V_d[:, :nev]
        f_d = sb.lam_to_f_star(w_d, nu)

        KV = K @ V_d
        MV = M @ V_d
        R = KV - MV * w_d[None, :]
        nR = np.linalg.norm(R, axis=0)
        nKV = np.linalg.norm(KV, axis=0)
        nMV = np.linalg.norm(MV, axis=0)
        nV = np.linalg.norm(V_d, axis=0)
        dense_rel_K = nR / np.maximum(nKV, 1e-300)
        dense_abs_M = nR / np.maximum(nMV, 1e-300)
        dense_bk_fro = nR / np.maximum((K_fro + np.abs(w_d) * M_fro) * nV, 1e-300)

        sp_res = model.solve_bloch_modes(
            k=k_vec,
            nev=nev,
            sigma=-0.25,
            extra=12,
            m_krylov=5,
            rtol=1e-10,
            max_restarts=20,
            audit_f_stars=None,
            dense_crosscheck=False,
            seed=7,
            rigid_f_tol=1e-3,
        )
        lam_s = np.asarray(sp_res["lambda"], dtype=np.float64)
        f_s = np.asarray(sp_res["f_star"], dtype=np.float64)
        nr_mask = np.ones(nev, dtype=bool)
        if wl == "Gamma":
            nr_mask[:3] = False

        nr_idx = np.flatnonzero(nr_mask)
        dense_nr_max_local = int(nr_idx[int(np.argmax(dense_rel_K[nr_idx]))])
        sparse_rk_arr = np.asarray(sp_res["rel_res_K"], dtype=np.float64)
        sparse_nr_max_local = int(nr_idx[int(np.argmax(sparse_rk_arr[nr_idx]))])
        results[wl] = {
            "K_fro": K_fro,
            "M_fro": M_fro,
            "sparse_vs_dense_max_abs_lam_diff_all": float(np.max(np.abs(lam_s - w_d))),
            "sparse_vs_dense_max_abs_f_diff_nonrigid": float(np.max(np.abs(f_s[nr_mask] - f_d[nr_mask]))),
            "dense_max_rel_K_nonrigid": float(dense_rel_K[dense_nr_max_local]),
            "dense_max_rel_K_nonrigid_band_1based": int(dense_nr_max_local + 1),
            "dense_max_rel_K_nonrigid_backward_fro": float(dense_bk_fro[dense_nr_max_local]),
            "dense_band1_rel_K": float(dense_rel_K[0]),
            "dense_band1_backward_fro": float(dense_bk_fro[0]),
            "dense_band2_rel_K": float(dense_rel_K[1]),
            "dense_band2_backward_fro": float(dense_bk_fro[1]),
            "dense_band3_rel_K": float(dense_rel_K[2]),
            "dense_band3_backward_fro": float(dense_bk_fro[2]),
            "dense_band6_rel_K": float(dense_rel_K[5]),
            "dense_band7_rel_K": float(dense_rel_K[6]),
            "dense_max_backward_fro_all": float(np.max(dense_bk_fro)),
            "dense_max_abs_over_M_bands1to6": float(np.max(dense_abs_M[:6])),
            "sparse_max_rel_K_nonrigid": float(sp_res["max_rel_res_K_nonrigid"]),
            "sparse_max_rel_K_nonrigid_band_1based": int(sparse_nr_max_local + 1),
            "sparse_band6_rel_K": float(sp_res["rel_res_K"][5]),
            "sparse_band7_rel_K": float(sp_res["rel_res_K"][6]),
            "dense_per_band": [
                {
                    "band": i + 1,
                    "f_star": float(f_d[i]),
                    "lambda": float(w_d[i]),
                    "rel_K": float(dense_rel_K[i]),
                    "abs_over_M": float(dense_abs_M[i]),
                    "backward_fro": float(dense_bk_fro[i]),
                }
                for i in range(nev)
            ],
        }

    return {
        "m_bar": 1,
        "n_elements": int(mesh.nelements),
        "n_dofs_reduced": int(model.pairing.n_reduced),
        "volume_abs_err": float(sp_info["volume_abs_err"]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "wave_vectors": results,
    }


def run_mbar3_all_wraps_kgen_shift_diagnostic(
    c: float = 0.6191,
    w: float = 0.0657,
    nu: float = 0.3,
    nev: int = 12,
    sigma_diag: float = -1.0,
    max_restarts: int = 25,
) -> dict:
    """Re-solve the identical m_bar=3 all_wraps K_gen pencil at sigma=-1.0 to separate upper-band Krylov
    convergence (bands 8, 9, 11 at sigma=-0.25) from the soft-mode float64 cancellation floor (band 1)."""
    t0 = time.perf_counter()
    mesh, sp_info = bm.make_cube_bars_mesh(c=c, w=w, m_bar=3, shift_mode="all_wraps")
    model = sb.SkfemBlochModel(mesh, element_kind="hex2", nu=nu, intorder=5)
    k_vec = np.pi * np.array([0.37, 0.21, 0.13])
    res = model.solve_bloch_modes(
        k=k_vec,
        nev=nev,
        sigma=sigma_diag,
        extra=12,
        m_krylov=5,
        rtol=1e-10,
        max_restarts=max_restarts,
        audit_f_stars=None,
        dense_crosscheck=False,
        seed=7,
        rigid_f_tol=1e-3,
    )
    orig_sh = json.loads((TASK_DIR / "raw" / "Q2_hex_mbar3_all_wraps.json").read_text(encoding="utf-8"))["wave_results"]["K_gen"]
    orig_can = json.loads((TASK_DIR / "raw" / "Q2_hex_mbar3_canonical.json").read_text(encoding="utf-8"))["wave_results"]["K_gen"]

    f_diag = np.asarray(res["f_star"], dtype=np.float64)
    l_diag = np.asarray(res["lambda"], dtype=np.float64)
    rk_diag = np.asarray(res["rel_res_K"], dtype=np.float64)
    am_diag = np.asarray(res["abs_res_over_M"], dtype=np.float64)

    f_orig = np.asarray(orig_sh["f_star"], dtype=np.float64)
    l_orig = np.asarray(orig_sh["lambda"], dtype=np.float64)
    rk_orig = np.asarray(orig_sh["rel_res_K"], dtype=np.float64)
    f_can = np.asarray(orig_can["f_star"], dtype=np.float64)
    l_can = np.asarray(orig_can["lambda"], dtype=np.float64)

    return {
        "case": "Q2_hex_mbar3_all_wraps",
        "wave_vector": "K_gen",
        "k_over_pi": [0.37, 0.21, 0.13],
        "n_dofs_reduced": int(model.pairing.n_reduced),
        "sigma_diag": float(sigma_diag),
        "max_restarts": int(max_restarts),
        "restarts_executed": int(res["restarts"]),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "orig_sigma_minus0p25_max_rel_K_bands7to12": float(np.max(rk_orig[6:])),
        "diag_sigma_minus1p0_max_rel_K_bands7to12": float(np.max(rk_diag[6:])),
        "diag_sigma_minus1p0_band1_rel_K": float(rk_diag[0]),
        "diag_sigma_minus1p0_band6_rel_K": float(rk_diag[5]),
        "diag_sigma_minus1p0_band7_rel_K": float(rk_diag[6]),
        "diag_vs_orig_sh_max_abs_f_diff_all12": float(np.max(np.abs(f_diag - f_orig))),
        "diag_vs_orig_sh_max_abs_lam_diff_all12": float(np.max(np.abs(l_diag - l_orig))),
        "diag_vs_orig_sh_max_abs_f_diff_bands7to12": float(np.max(np.abs(f_diag[6:] - f_orig[6:]))),
        "diag_vs_orig_sh_max_abs_lam_diff_bands7to12": float(np.max(np.abs(l_diag[6:] - l_orig[6:]))),
        "diag_vs_orig_can_max_abs_f_diff_all12": float(np.max(np.abs(f_diag - f_can))),
        "diag_vs_orig_can_max_abs_lam_diff_all12": float(np.max(np.abs(l_diag - l_can))),
        "per_band": [
            {
                "band": i + 1,
                "f_star_diag": float(f_diag[i]),
                "lambda_diag": float(l_diag[i]),
                "rel_K_orig_sigma_m0p25": float(rk_orig[i]),
                "rel_K_diag_sigma_m1p0": float(rk_diag[i]),
                "abs_over_M_diag_sigma_m1p0": float(am_diag[i]),
                "abs_f_diff_vs_orig_sh": float(abs(f_diag[i] - f_orig[i])),
                "abs_lam_diff_vs_orig_sh": float(abs(l_diag[i] - l_orig[i])),
            }
            for i in range(nev)
        ],
    }


def summarize_gate_record_residuals(gate_record_path: Path) -> dict:
    rec = json.loads(gate_record_path.read_text(encoding="utf-8"))
    summary = {}
    exceedances_gt_1e9 = []
    all_cases = dict(rec["cases"])
    if rec.get("m6_probe") is not None:
        all_cases["Q2_hex_mbar6_canonical_probe"] = rec["m6_probe"]
    for cid, d in all_cases.items():
        per_w = {}
        for wl, wr in d["wave_results"].items():
            nr = np.ones(len(wr["f_star"]), dtype=bool)
            if wl == "Gamma":
                nr[:3] = False
            rk = np.asarray(wr["rel_res_K"], dtype=np.float64)
            am = np.asarray(wr["abs_res_over_M"], dtype=np.float64)
            lam = np.asarray(wr["lambda"], dtype=np.float64)
            fs = np.asarray(wr["f_star"], dtype=np.float64)
            nr_idx = np.flatnonzero(nr)
            mx_idx = int(nr_idx[int(np.argmax(rk[nr_idx]))])
            for i in nr_idx:
                if rk[i] > 1e-9:
                    cause = (
                        "soft_acoustic_float64_cancellation_floor"
                        if i < 6
                        else "upper_band_single_shift_krylov_convergence"
                    )
                    exceedances_gt_1e9.append(
                        {
                            "case_id": cid,
                            "wave_vector": wl,
                            "band_1based": int(i + 1),
                            "f_star": float(fs[i]),
                            "lambda": float(lam[i]),
                            "rel_res_K": float(rk[i]),
                            "abs_res_over_M": float(am[i]),
                            "cause_class": cause,
                        }
                    )
            per_w[wl] = {
                "band1_lambda": float(lam[0]),
                "band1_rel_K": float(rk[0]),
                "band2_rel_K": float(rk[1]),
                "band6_rel_K": float(rk[5]),
                "band7_rel_K": float(rk[6]),
                "max_rel_K_nonrigid": float(rk[mx_idx]),
                "max_rel_K_nonrigid_band_1based": int(mx_idx + 1),
                "max_rel_K_bands7to12": float(np.max(rk[6:])),
                "max_rel_K_bands7to12_band_1based": int(7 + int(np.argmax(rk[6:]))),
                "max_abs_over_M_bands1to6": float(np.max(am[:6])),
                "max_abs_over_M_all": float(np.max(am)),
                "restarts": int(wr["restarts"]),
            }
        summary[cid] = per_w
    return {"per_case": summary, "all_nonrigid_exceedances_gt_1e9": exceedances_gt_1e9}


def main() -> None:
    dense_m1 = run_dense_crosscheck_m1()
    m3_shift_diag = run_mbar3_all_wraps_kgen_shift_diagnostic()
    gate_path = TASK_DIR / "gate_record.json"
    res_summary = summarize_gate_record_residuals(gate_path) if gate_path.exists() else None
    out = {
        "task_id": "T14",
        "dense_lapack_mbar1_crosscheck": dense_m1,
        "mbar3_all_wraps_Kgen_shift_diagnostic": m3_shift_diag,
        "gate_record_residual_breakdown": res_summary,
    }
    out_path = TASK_DIR / "residual_verification.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[T14] Wrote {out_path}")
    for wl, d in dense_m1["wave_vectors"].items():
        print(
            f"  m1 {wl:5s}: sparse-vs-dense max|dlam|={d['sparse_vs_dense_max_abs_lam_diff_all']:.2e}, "
            f"max|df*(nr)|={d['sparse_vs_dense_max_abs_f_diff_nonrigid']:.2e}, "
            f"dense_max_rel_K(nr)={d['dense_max_rel_K_nonrigid']:.2e} (band {d['dense_max_rel_K_nonrigid_band_1based']}), "
            f"dense_bk_fro={d['dense_max_backward_fro_all']:.2e}"
        )
    print(
        f"  m3 all_wraps K_gen sigma=-1.0 diag ({m3_shift_diag['elapsed_s']:.1f}s): "
        f"max_rel_K(7-12) {m3_shift_diag['orig_sigma_minus0p25_max_rel_K_bands7to12']:.2e} -> "
        f"{m3_shift_diag['diag_sigma_minus1p0_max_rel_K_bands7to12']:.2e}, "
        f"band1={m3_shift_diag['diag_sigma_minus1p0_band1_rel_K']:.2e}, "
        f"max|df*| vs orig={m3_shift_diag['diag_vs_orig_sh_max_abs_f_diff_all12']:.2e}"
    )


if __name__ == "__main__":
    main()
