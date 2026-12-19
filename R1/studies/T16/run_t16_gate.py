"""Task T16 — PA12 curved geometry subgate runner.

Runs each curved Q2 hexahedral (MeshHex2) mesh case in a fresh isolated subprocess
with continuous host RAM and GPU VRAM monitoring, incremental per-case JSON checkpointing
under tasks/T16/raw/, deflated two-shift MKL PARDISO Bloch eigensolve + Sylvester inertia
indexing audits, full canonical vs half-cell shifted (all 7 wraps) unitary Floquet checks,
geometry-only L3 audits, empirical + 3D nested-dissection third-level resource forecasting,
and (if within pre-specified resource limits) a direct K_gen resource probe on L3_s3.

Outputs:
  tasks/T16/raw/<case_key>.json
  tasks/T16/gate_record.json
  tasks/T16/gate_summary.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

T16_DIR = Path(__file__).resolve().parent
T01_DIR = T16_DIR.parent / "T01"
RAW_DIR = T16_DIR / "raw"

sys.path.insert(0, str(T16_DIR))
sys.path.insert(0, str(T01_DIR))

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from pa12_mesh import (
    PA12_C,
    PA12_NU,
    PA12_W,
    PA12MeshParams,
    audit_pa12_mesh_geometry,
    build_pa12_curved_mesh,
    pa12_exact_geometry,
)
from skfem_bloch import (
    PardisoHermitian2N,
    ResourceMonitor,
    SkfemBlochModel,
    f_star_to_sigma,
    is_gamma_wavevector,
    lam_to_f_star,
    query_gpu_vram_mib,
    query_host_ram_mib,
)


# ---------------------------------------------------------------------------
# Phase-matrix explicit entry audit (all active wrap classes)
# ---------------------------------------------------------------------------
def audit_prolongation_phases(model: SkfemBlochModel, k_arr: np.ndarray) -> dict[str, Any]:
    """Verify every slave entry of P(k) matches exp(i k . w) to machine precision."""
    P = model.pairing.prolongation(k_arr)
    pairing = model.pairing
    expected_phases = np.exp(1j * (pairing.slave_wraps.astype(np.float64) @ k_arr))
    # Extract P[slave_dofs, slave_master_red]
    P_coo = P.tocoo()
    # Direct sparse lookup via CSR
    actual = np.asarray(P[pairing.slave_dofs, pairing.slave_master_red]).ravel()
    max_err = float(np.max(np.abs(actual - expected_phases))) if len(expected_phases) else 0.0
    # Check master diagonal entries are exactly 1.0
    red_idx = np.arange(pairing.n_reduced, dtype=np.int64)
    actual_m = np.asarray(P[pairing.master_dofs, red_idx]).ravel()
    max_m_err = float(np.max(np.abs(actual_m - 1.0))) if len(actual_m) else 0.0
    return {
        "n_slaves_checked": int(len(expected_phases)),
        "max_slave_phase_abs_err": max_err,
        "max_master_one_abs_err": max_m_err,
        "max_entry_abs_err": max(max_err, max_m_err),
    }


# ---------------------------------------------------------------------------
# Deflated two-shift MKL PARDISO block Krylov eigensolver with inertia audits
# ---------------------------------------------------------------------------
def solve_pa12_two_shift(
    model: SkfemBlochModel,
    k: np.ndarray,
    proto_eig: dict[str, Any],
    vol_mesh: float,
    cross_check_single_shift: bool = False,
) -> dict[str, Any]:
    """Solve lowest 12 Bloch modes via deflated two-shift MKL PARDISO block Krylov:
      Stage 1: sigma_low = -0.25 -> bands 1..6 (nev_low=6)
      Stage 2: sigma_gap = sigma(f*=0.50) -> check Sylvester inertia == 6, deflate V1, solve bands 7..12
    Followed by full Rayleigh-Ritz polish on [V1, V2], full undeflated residual audit,
    and Sylvester inertia completeness checks at sigma_neg, (f*=0.01 at Gamma), gap, and above band 7.
    """
    t_start = time.perf_counter()
    k_arr = np.asarray(k, dtype=np.float64)
    is_gamma = is_gamma_wavevector(k_arr)
    nu = model.nu

    nev_low = int(proto_eig["nev_low"])
    nev_hi = int(proto_eig["nev_hi"])
    nev_tot = nev_low + nev_hi
    extra = int(proto_eig["extra"])
    m_krylov = int(proto_eig["m_krylov"])
    sigma_low = float(proto_eig["sigma_low"])
    f_gap = float(proto_eig["f_star_gap_shift"])
    sigma_gap = f_star_to_sigma(f_gap, nu)
    rtol_stage = float(proto_eig["rtol_stage"])
    max_restarts = int(proto_eig["max_restarts"])
    seed_low = int(proto_eig["seed_low"])
    seed_hi = int(proto_eig["seed_hi"])
    rigid_f_tol = float(proto_eig["rigid_f_tol"])

    K, M, mat_info = model.reduced_matrices(k_arr)
    N = int(K.shape[0])
    phase_audit = audit_prolongation_phases(model, k_arr)
    mass_audit = model.check_mass_and_rigid_modes(k_arr, K, M)
    # On curved mesh, exact discrete rigid mass matrix is vol_mesh * I_3
    if is_gamma and "Gamma_rigid_body_check" in mass_audit:
        M_rig = np.asarray(mass_audit["Gamma_rigid_body_check"]["M_rigid_3x3"], dtype=np.float64)
        mass_audit["Gamma_rigid_body_check"]["V_mesh"] = float(vol_mesh)
        mass_audit["Gamma_rigid_body_check"]["M_rigid_max_abs_err_vs_V_mesh_I"] = float(
            np.max(np.abs(M_rig - vol_mesh * np.eye(3)))
        )

    def m_ortho(
        Z: np.ndarray,
        Qs: list[np.ndarray],
        MQs: list[np.ndarray],
        V_def: np.ndarray | None = None,
        MV_def: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(2):
            if V_def is not None and V_def.shape[1] > 0:
                Z = Z - V_def @ (MV_def.conj().T @ Z)
            for Qb, MQb in zip(Qs, MQs):
                Z = Z - Qb @ (MQb.conj().T @ Z)
        MZ = M @ Z
        G = Z.conj().T @ MZ
        G = 0.5 * (G + G.conj().T)
        g, U = sla.eigh(G)
        g_max = float(np.max(g)) if len(g) else 0.0
        keep = g > 1e-12 * max(g_max, 1e-300)
        if not np.any(keep):
            return np.zeros((N, 0), dtype=np.complex128), np.zeros((N, 0), dtype=np.complex128)
        W = U[:, keep] / np.sqrt(g[keep])[None, :]
        return Z @ W, MZ @ W

    def compute_residuals(V: np.ndarray, lam: np.ndarray):
        KV = K @ V
        MV = M @ V
        R = KV - MV * lam[None, :]
        nR = np.linalg.norm(R, axis=0)
        nKV = np.linalg.norm(KV, axis=0)
        nMV = np.linalg.norm(MV, axis=0)
        rel_K = nR / np.maximum(nKV, 1e-300)
        rel_sum = nR / np.maximum(nKV + np.abs(lam) * nMV, 1e-300)
        abs_over_M = nR / np.maximum(nMV, 1e-300)
        return rel_K, rel_sum, abs_over_M

    def run_krylov_stage(
        ps: PardisoHermitian2N,
        nev_stage: int,
        seed: int,
        allow_rigid_gate: bool,
        V_def: np.ndarray | None = None,
        MV_def: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        n_def = 0 if V_def is None else int(V_def.shape[1])
        p = min(nev_stage + extra, N - n_def)
        m_eff = max(1, min(m_krylov, (N - n_def) // max(p, 1)))
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))
        n_rhs = 0
        lam_cur = np.zeros(p, dtype=np.float64)
        rel_sum = np.ones(nev_stage, dtype=np.float64)
        abs_M = np.ones(nev_stage, dtype=np.float64)
        hist: list[float] = []

        for it in range(1, max_restarts + 1):
            Qb, MQb = m_ortho(X, [], [], V_def, MV_def)
            Qs, MQs = [Qb], [MQb]
            if it == 1:
                act_idx = np.arange(Qb.shape[1])
            else:
                f_prev = lam_to_f_star(lam_cur[:nev_stage], nu)
                nr_prev = (f_prev > rigid_f_tol) if (allow_rigid_gate and is_gamma) else np.ones(nev_stage, dtype=bool)
                need = np.flatnonzero(((rel_sum > rtol_stage * 0.2) | (abs_M > 2e-10)) & nr_prev)
                buf = np.arange(min(nev_stage, Qb.shape[1]), Qb.shape[1])
                act_idx = np.unique(np.concatenate([need, buf])).astype(int)
                if len(act_idx) == 0:
                    act_idx = np.arange(Qb.shape[1])

            cur_MQ = MQb[:, act_idx]
            for _ in range(m_eff - 1):
                if cur_MQ.shape[1] == 0:
                    break
                Y = ps.solve(cur_MQ)
                n_rhs += int(cur_MQ.shape[1])
                Z, MZ = m_ortho(Y, Qs, MQs, V_def, MV_def)
                if Z.shape[1] == 0:
                    break
                Qs.append(Z)
                MQs.append(MZ)
                cur_MQ = MZ

            Q = np.hstack(Qs)
            KQ = K @ Q
            H = Q.conj().T @ KQ
            H = 0.5 * (H + H.conj().T)
            lam_all, V_sub = sla.eigh(H)
            p_take = min(p, len(lam_all))
            lam_cur = np.real(lam_all[:p_take])
            X = Q @ V_sub[:, :p_take]

            rel_K, rel_sum, abs_M = compute_residuals(X[:, :nev_stage], lam_cur[:nev_stage])
            f_cur = lam_to_f_star(lam_cur[:nev_stage], nu)
            nr_mask = (f_cur > rigid_f_tol) if (allow_rigid_gate and is_gamma) else np.ones(nev_stage, dtype=bool)
            rmax_nr = float(np.max(rel_sum[nr_mask])) if np.any(nr_mask) else 0.0
            rmax_absM = float(np.max(abs_M[nr_mask])) if np.any(nr_mask) else 0.0
            rmax_rig = float(np.max(np.abs(lam_cur[:nev_stage][~nr_mask]))) if np.any(~nr_mask) else 0.0
            hist.append(max(rmax_nr, rmax_absM))
            if rmax_nr <= rtol_stage and rmax_absM <= 5e-10 and rmax_rig <= 1e-11:
                break
            # Detect genuine float64 floor stagnation once BOTH rel_res_sum and abs_res_over_M are safely <= 9e-10
            if (
                len(hist) >= 4
                and rmax_nr <= 9e-10
                and rmax_absM <= 9e-10
                and rmax_rig <= 1e-11
                and hist[-1] >= 0.92 * min(hist[-4:-1])
            ):
                break

        info = {
            "nev": nev_stage,
            "block_width": p,
            "m_krylov": m_eff,
            "restarts": int(it),
            "n_rhs_solves": int(n_rhs),
            "t_stage_s": round(time.perf_counter() - t0, 4),
        }
        return lam_cur[:nev_stage], X[:, :nev_stage], info

    ps = PardisoHermitian2N()

    # Stage 1: lower 6 modes from sigma_low = -0.25
    fac_low = ps.factor((K - sigma_low * M).tocsr())
    lam1, V1, st1_info = run_krylov_stage(ps, nev_low, seed_low, allow_rigid_gate=True)
    MV1 = M @ V1

    # Stage 2: factor at gap shift sigma_gap (reuses symbolic pattern!) and verify exact inertia == 6
    fac_gap = ps.factor((K - sigma_gap * M).tocsr())
    used_two_shift = False
    if (
        fac_gap["n_neg_complex"] == nev_low
        and fac_gap["odd"] == 0
        and fac_gap["n_perturbed"] == 0
        and float(np.max(lam1)) < sigma_gap
    ):
        used_two_shift = True
        lam2, V2, st2_info = run_krylov_stage(
            ps, nev_hi, seed_hi, allow_rigid_gate=False, V_def=V1, MV_def=MV1
        )
        # Combined Rayleigh-Ritz polish on full 12-vector subspace
        V_all, _ = m_ortho(np.hstack([V1, V2]), [], [])
        H_all = V_all.conj().T @ (K @ V_all)
        H_all = 0.5 * (H_all + H_all.conj().T)
        lam_all, U_all = sla.eigh(H_all)
        lam_out = np.real(lam_all[:nev_tot])
        V_out = V_all @ U_all[:, :nev_tot]
    else:
        # Safety fallback: single-shift from sigma_low if gap inertia were ever unexpected
        ps.free()
        fallback = model.solve_bloch_modes(
            k_arr, nev=nev_tot, sigma=sigma_low, extra=12, m_krylov=5, rtol=1e-10, max_restarts=80
        )
        fallback["used_two_shift"] = False
        fallback["phase_audit"] = phase_audit
        return fallback

    t_eig_total = round(st1_info["t_stage_s"] + st2_info["t_stage_s"], 4)
    rel_K, rel_sum, abs_over_M = compute_residuals(V_out, lam_out)
    f_out = lam_to_f_star(lam_out, nu)

    # Sylvester inertia completeness audits (reusing same PARDISO symbolic pattern!)
    t_aud0 = time.perf_counter()
    inertia_audits: list[dict[str, Any]] = []

    # 1. Negative shift sigma_neg = -0.01
    sigma_neg = float(proto_eig["inertia_audit_sigma_neg"])
    st_neg = ps.factor((K - sigma_neg * M).tocsr())
    comp_neg = int(np.sum(lam_out < sigma_neg))
    inertia_audits.append({
        "label": "below_spectrum_sigma_neg",
        "f_star_shift": None,
        "sigma": sigma_neg,
        "n_neg_complex": int(st_neg["n_neg_complex"]),
        "odd": int(st_neg["odd"]),
        "n_perturbed": int(st_neg["n_perturbed"]),
        "computed_below": comp_neg,
        "mismatch": int(st_neg["n_neg_complex"] - comp_neg),
        "t_factor_s": st_neg["t_total_s"],
    })

    # 2. At Gamma, rigid-mode separation shift f* = 0.01
    if is_gamma:
        f_rig = float(proto_eig["inertia_audit_gamma_rigid_f_star"])
        s_rig = f_star_to_sigma(f_rig, nu)
        st_rig = ps.factor((K - s_rig * M).tocsr())
        comp_rig = int(np.sum(lam_out < s_rig))
        inertia_audits.append({
            "label": f"gamma_rigid_f_star={f_rig}",
            "f_star_shift": f_rig,
            "sigma": float(s_rig),
            "n_neg_complex": int(st_rig["n_neg_complex"]),
            "odd": int(st_rig["odd"]),
            "n_perturbed": int(st_rig["n_perturbed"]),
            "computed_below": comp_rig,
            "mismatch": int(st_rig["n_neg_complex"] - comp_rig),
            "t_factor_s": st_rig["t_total_s"],
        })

    # 3. Mid-gap shift f* = 0.50 (already factored as fac_gap!)
    comp_gap = int(np.sum(lam_out < sigma_gap))
    inertia_audits.append({
        "label": f"gap_mid_f_star={f_gap}",
        "f_star_shift": f_gap,
        "sigma": float(sigma_gap),
        "n_neg_complex": int(fac_gap["n_neg_complex"]),
        "odd": int(fac_gap["odd"]),
        "n_perturbed": int(fac_gap["n_perturbed"]),
        "computed_below": comp_gap,
        "mismatch": int(fac_gap["n_neg_complex"] - comp_gap),
        "t_factor_s": fac_gap["t_total_s"],
    })

    # 4. Above-band-7 shift: first spectral gap >= 1e-3 starting at band 7 (0-based idx >= 6)
    f_above = None
    for idx in range(6, nev_tot - 1):
        if float(f_out[idx + 1] - f_out[idx]) >= 1e-3:
            f_above = 0.5 * float(f_out[idx] + f_out[idx + 1])
            break
    if f_above is None:
        f_above = float(f_out[-1]) + 0.01
    s_above = f_star_to_sigma(f_above, nu)
    st_abv = ps.factor((K - s_above * M).tocsr())
    comp_abv = int(np.sum(lam_out < s_above))
    inertia_audits.append({
        "label": f"above_band7_f_star={f_above:.6f}",
        "f_star_shift": float(f_above),
        "sigma": float(s_above),
        "n_neg_complex": int(st_abv["n_neg_complex"]),
        "odd": int(st_abv["odd"]),
        "n_perturbed": int(st_abv["n_perturbed"]),
        "computed_below": comp_abv,
        "mismatch": int(st_abv["n_neg_complex"] - comp_abv),
        "t_factor_s": st_abv["t_total_s"],
    })
    t_aud_total = round(time.perf_counter() - t_aud0, 4)

    # Track peak PARDISO memory across all factorizations
    pardiso_peak_mib = max(
        fac_low["pardiso_total_peak_mib"],
        fac_gap["pardiso_total_peak_mib"],
        st_neg["pardiso_total_peak_mib"],
        st_abv["pardiso_total_peak_mib"],
    )
    ps.free()

    # Record clean total solve time BEFORE optional diagnostic single-shift cross-check
    t_total_clean = round(time.perf_counter() - t_start, 4)

    # Optional cross-check against standard single-shift SkfemBlochModel.solve_bloch_modes
    single_shift_check = None
    if cross_check_single_shift:
        ref = model.solve_bloch_modes(
            k_arr, nev=nev_tot, sigma=-1.0, extra=12, m_krylov=5, rtol=1e-10, max_restarts=80
        )
        lam_ref = np.asarray(ref["lambda"], dtype=np.float64)
        f_ref = np.asarray(ref["f_star"], dtype=np.float64)
        nr_m = (f_out > rigid_f_tol) if is_gamma else np.ones(nev_tot, dtype=bool)
        single_shift_check = {
            "sigma_ref": -1.0,
            "max_abs_lam_diff_all": float(np.max(np.abs(lam_out - lam_ref))),
            "max_abs_f_diff_nonrigid": float(np.max(np.abs(f_out[nr_m] - f_ref[nr_m]))),
            "t_ref_total_s": ref["timing_s"]["total"],
        }

    nonrigid_mask = (f_out > rigid_f_tol) if is_gamma else np.ones(nev_tot, dtype=bool)
    rigid_mask = ~nonrigid_mask
    return {
        "k": k_arr.tolist(),
        "k_over_pi": (k_arr / np.pi).tolist(),
        "is_gamma": bool(is_gamma),
        "used_two_shift": bool(used_two_shift),
        "nev": int(nev_tot),
        "n_dofs_reduced": N,
        "sigma_low": sigma_low,
        "sigma_gap": float(sigma_gap),
        "stage_low": st1_info,
        "stage_hi": st2_info,
        "n_rhs_solves_total": int(st1_info["n_rhs_solves"] + st2_info["n_rhs_solves"]),
        "lambda": lam_out.tolist(),
        "f_star": f_out.tolist(),
        "rel_res_K": rel_K.tolist(),
        "rel_res_sum": rel_sum.tolist(),
        "abs_res_over_M": abs_over_M.tolist(),
        "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
        "max_rel_res_K_gap_bands_6_7": float(max(rel_K[5], rel_K[6])),
        "max_rel_res_sum_nonrigid": float(np.max(rel_sum[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
        "max_abs_res_over_M_nonrigid": float(np.max(abs_over_M[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
        "n_rigid_found": int(np.sum(rigid_mask)),
        "max_rigid_abs_lambda": float(np.max(np.abs(lam_out[rigid_mask]))) if np.any(rigid_mask) else None,
        "max_rigid_f_star": float(np.max(f_out[rigid_mask])) if np.any(rigid_mask) else None,
        "phase_audit": phase_audit,
        "matrix_info": mat_info,
        "mass_audit": mass_audit,
        "factor_low": fac_low,
        "factor_gap": fac_gap,
        "pardiso_peak_mib": float(pardiso_peak_mib),
        "inertia_audits": inertia_audits,
        "single_shift_crosscheck": single_shift_check,
        "timing_s": {
            "reduce": mat_info["t_reduce_s"],
            "factor_low": fac_low["t_total_s"],
            "factor_gap": fac_gap["t_total_s"],
            "eigensolve": t_eig_total,
            "inertia_audits": t_aud_total,
            "total": t_total_clean,
        },
    }


# ---------------------------------------------------------------------------
# Single-case worker (executed in an isolated subprocess per case!)
# ---------------------------------------------------------------------------
CASES: dict[str, dict[str, Any]] = {
    "L1_s1_canonical": {
        "tuple": (1, 1, 1, 1, 2),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": ["Gamma", "R", "K_gen"],
        "cross_check_single_shift": True,
        "mode": "full_solve",
    },
    "L1_s1_all_wraps": {
        "tuple": (1, 1, 1, 1, 2),
        "shift": (0.5, 0.5, 0.5),
        "wave_vectors": ["Gamma", "R", "K_gen"],
        "cross_check_single_shift": False,
        "mode": "full_solve",
    },
    "L_mid_canonical": {
        "tuple": (2, 1, 2, 1, 3),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": ["Gamma", "R", "K_gen"],
        "cross_check_single_shift": False,
        "mode": "full_solve",
    },
    "L2_s2_canonical": {
        "tuple": (2, 2, 2, 2, 4),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": ["Gamma", "R", "K_gen"],
        "cross_check_single_shift": False,
        "mode": "full_solve",
    },
    "L2_s2_all_wraps": {
        "tuple": (2, 2, 2, 2, 4),
        "shift": (0.5, 0.5, 0.5),
        "wave_vectors": ["Gamma", "R", "K_gen"],
        "cross_check_single_shift": False,
        "mode": "full_solve",
    },
    "L3_s3_geom_only": {
        "tuple": (3, 3, 3, 3, 6),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": [],
        "cross_check_single_shift": False,
        "mode": "geom_only",
    },
    "L3_compact_geom_only": {
        "tuple": (3, 2, 3, 2, 5),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": [],
        "cross_check_single_shift": False,
        "mode": "geom_only",
    },
    "L3_s3_Kgen_probe": {
        "tuple": (3, 3, 3, 3, 6),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": ["K_gen"],
        "cross_check_single_shift": False,
        "mode": "full_solve",
    },
    "L3_compact_Kgen_probe": {
        "tuple": (3, 2, 3, 2, 5),
        "shift": (0.0, 0.0, 0.0),
        "wave_vectors": ["K_gen"],
        "cross_check_single_shift": False,
        "mode": "full_solve",
    },
}


def run_single_case(case_name: str, proto: dict[str, Any]) -> dict[str, Any]:
    cfg = CASES[case_name]
    tup = cfg["tuple"]
    shift = tuple(cfg["shift"])
    mp = PA12MeshParams(m_h=tup[0], m_r=tup[1], m_1=tup[2], m_s=tup[3], m_lig=tup[4])
    nu = float(proto["cell_specification"]["nu"])
    intorder = int(proto["mesh_family"]["intorder"])
    wv_map = {w["label"]: np.pi * np.asarray(w["k_over_pi"], dtype=np.float64) for w in proto["wave_vectors"]}

    t_case0 = time.perf_counter()
    with ResourceMonitor(interval_s=0.02, poll_gpu=True) as mon:
        bundle = build_pa12_curved_mesh(mp, shift=shift)
        geom_audit = audit_pa12_mesh_geometry(bundle, intorder=intorder, surface_n_quad=7)
        vol_mesh = geom_audit["volume_discrepancy"]["volume_mesh"]
        mon.sample_now()

        if cfg["mode"] == "geom_only":
            # Also compute exact PeriodicPairing and sparse nnz count without factorization
            from skfem import Basis, ElementHex2, ElementVector
            from skfem_bloch import PeriodicPairing
            t_p0 = time.perf_counter()
            vb = Basis(bundle.mesh, ElementVector(ElementHex2()), intorder=intorder)
            pp = PeriodicPairing.from_basis(vb, tol=1e-10)
            t_p1 = time.perf_counter()
            # Estimate nnz(A_2N_up) by checking K0 sparsity pattern? Only build model if fast enough
            out: dict[str, Any] = {
                "case_name": case_name,
                "mode": "geom_only",
                "mesh_params": mp.to_dict(),
                "shift": list(shift),
                "build_stats": bundle.build_stats,
                "geometry_audit": geom_audit,
                "pairing_audit": pp.audit,
                "t_basis_pairing_s": round(t_p1 - t_p0, 4),
                "wave_vectors": {},
                "t_case_total_s": round(time.perf_counter() - t_case0, 4),
            }
        else:
            model = SkfemBlochModel(
                bundle.mesh,
                element_kind="hex2",
                nu=nu,
                intorder=intorder,
                pairing_tol=1e-10,
            )
            mon.sample_now()
            wv_results: dict[str, Any] = {}
            for wlabel in cfg["wave_vectors"]:
                k_vec = wv_map[wlabel]
                res = solve_pa12_two_shift(
                    model,
                    k_vec,
                    proto["eigensolver_settings"],
                    vol_mesh=vol_mesh,
                    cross_check_single_shift=bool(cfg["cross_check_single_shift"]),
                )
                mon.sample_now()
                wv_results[wlabel] = res
                print(
                    f"[{case_name}] {wlabel:5s}: f6={res['f_star'][5]:.6f}, f7={res['f_star'][6]:.6f}, "
                    f"res_sum={res['max_rel_res_sum_nonrigid']:.2e}, res_K_67={res['max_rel_res_K_gap_bands_6_7']:.2e}, "
                    f"n_rhs={res['n_rhs_solves_total']}, t={res['timing_s']['total']:.2f}s, "
                    f"pardiso_peak={res['pardiso_peak_mib']:.1f} MiB",
                    flush=True,
                )
            out = {
                "case_name": case_name,
                "mode": "full_solve",
                "mesh_params": mp.to_dict(),
                "shift": list(shift),
                "build_stats": bundle.build_stats,
                "geometry_audit": geom_audit,
                "setup_info": model.setup_info,
                "pairing_audit": model.pairing.audit,
                "wave_vectors": wv_results,
                "t_case_total_s": round(time.perf_counter() - t_case0, 4),
            }

    out["resources"] = mon.summary()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{case_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(
        f"[{case_name}] DONE in {out['t_case_total_s']:.2f}s | "
        f"peak_wset={out['resources']['host_ram']['peak_process_wset_mib']:.1f} MiB | "
        f"min_sys_avail={out['resources']['host_ram']['min_system_available_mib']:.1f} MiB | "
        f"proc_vram={out['resources']['device_vram']['process_peak_dedicated_vram_mib']} MiB",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Resource forecasting & full gate evaluation / report compilation
# ---------------------------------------------------------------------------
def _fit_power_law(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Fit y = a * x^b in log-log space; return (a, b)."""
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    b, log_a = np.polyfit(lx, ly, 1)
    return float(math.exp(log_a)), float(b)


def _forecast_level(
    target_N: int,
    anchor_cases: list[dict[str, Any]],
    ref_case: dict[str, Any],
) -> dict[str, Any]:
    """Forecast memory and K_gen solve times at target_N using both:
      (1) Empirical log-log power-law fit across measured canonical cases (L1, L_mid, L2)
      (2) Conservative 3D nested-dissection theoretical scaling anchored at ref_case (L2):
          nnz ~ N^1.0, memory ~ N^(4/3), factor time ~ N^2.0, back-solve ~ N^(4/3)."""
    Ns = [float(c["setup_info"]["n_dofs_reduced"]) for c in anchor_cases]
    nnzs = [float(c["wave_vectors"]["K_gen"]["factor_low"]["nnz_upper_2n"]) for c in anchor_cases]
    setups = [float(c["setup_info"]["t_setup_total_s"]) for c in anchor_cases]
    fac_lows = [float(c["wave_vectors"]["K_gen"]["factor_low"]["t_total_s"]) for c in anchor_cases]
    fac_gaps = [float(c["wave_vectors"]["K_gen"]["factor_gap"]["t_total_s"]) for c in anchor_cases]
    eigs = [float(c["wave_vectors"]["K_gen"]["timing_s"]["eigensolve"]) for c in anchor_cases]
    tots = [float(c["wave_vectors"]["K_gen"]["timing_s"]["total"]) for c in anchor_cases]
    pmems = [float(c["wave_vectors"]["K_gen"]["pardiso_peak_mib"]) for c in anchor_cases]
    wsets = [float(c["resources"]["host_ram"]["peak_process_wset_mib"]) for c in anchor_cases]

    fits = {
        "nnz_upper_2n": _fit_power_law(Ns, nnzs),
        "t_setup_s": _fit_power_law(Ns, setups),
        "t_factor_low_s": _fit_power_law(Ns, fac_lows),
        "t_factor_gap_s": _fit_power_law(Ns, fac_gaps),
        "t_eigensolve_Kgen_s": _fit_power_law(Ns, eigs),
        "t_total_Kgen_s": _fit_power_law(Ns, tots),
        "pardiso_peak_mib": _fit_power_law(Ns, pmems),
        "peak_host_wset_mib": _fit_power_law(Ns, wsets),
    }

    emp = {k: round(a * (target_N ** b), 2) for k, (a, b) in fits.items()}
    exps = {k: round(b, 4) for k, (_, b) in fits.items()}

    # Conservative 3D Nested Dissection scaling anchored at L2_s2_canonical
    N_ref = float(ref_case["setup_info"]["n_dofs_reduced"])
    r = float(target_N) / N_ref
    kv = ref_case["wave_vectors"]["K_gen"]
    t_fac_ref = float(kv["factor_low"]["t_total_s"]) + float(kv["factor_gap"]["t_total_s"]) + float(kv["timing_s"]["inertia_audits"])
    t_eig_ref = float(kv["timing_s"]["eigensolve"])
    t_red_ref = float(kv["timing_s"]["reduce"])
    nd3d = {
        "nnz_upper_2n": round(float(kv["factor_low"]["nnz_upper_2n"]) * r, 0),
        "t_factor_low_s": round(float(kv["factor_low"]["t_total_s"]) * (r ** 2.0), 2),
        "t_factor_gap_s": round(float(kv["factor_gap"]["t_total_s"]) * (r ** 2.0), 2),
        "t_eigensolve_Kgen_s": round(t_eig_ref * (r ** (4.0 / 3.0)), 2),
        "t_total_Kgen_s": round(t_red_ref * r + t_fac_ref * (r ** 2.0) + t_eig_ref * (r ** (4.0 / 3.0)), 2),
        "pardiso_peak_mib": round(float(kv["pardiso_peak_mib"]) * (r ** (4.0 / 3.0)), 2),
        "peak_host_wset_mib": round(float(ref_case["resources"]["host_ram"]["peak_process_wset_mib"]) * (r ** (4.0 / 3.0)), 2),
    }

    return {
        "target_n_dofs_reduced": int(target_N),
        "ratio_vs_L2": round(r, 4),
        "empirical_power_law": emp,
        "empirical_exponents": exps,
        "conservative_3d_nd": nd3d,
    }


def _invoke_case_subprocess(case_name: str) -> dict[str, Any]:
    out_path = RAW_DIR / f"{case_name}.json"
    if out_path.exists():
        print(f"[orchestrator] Reusing cached checkpoint: {out_path.name}", flush=True)
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--case", case_name]
    print(f"[orchestrator] Launching isolated subprocess for {case_name}...", flush=True)
    proc = subprocess.run(cmd, check=True)
    assert proc.returncode == 0 and out_path.exists()
    with open(out_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_and_compile(proto: dict[str, Any], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tols = proto["tolerances"]
    c1_tol = tols["C1_geometry_and_discrepancy_decay"]
    c2_tol = tols["C2_periodic_pairing_and_phases"]
    c3_tol = tols["C3_hermitian_and_mass"]
    c4_tol = tols["C4_gamma_rigid_and_band_indexing"]
    c5_tol = tols["C5_third_level_forecast_resource_only"]

    l1c = results["L1_s1_canonical"]
    l1s = results["L1_s1_all_wraps"]
    lmid = results["L_mid_canonical"]
    l2c = results["L2_s2_canonical"]
    l2s = results["L2_s2_all_wraps"]
    l3g = results["L3_s3_geom_only"]
    l3cg = results["L3_compact_geom_only"]
    solved_cases = [l1c, l1s, lmid, l2c, l2s]

    # ------------------------------------------------------------------
    # Gate C1: Geometry, Jacobians, Transverse Refinement & Discrepancy Decay
    # ------------------------------------------------------------------
    geom_cases = [l1c, l1s, lmid, l2c, l2s, l3g, l3cg]
    all_watertight = all(c["geometry_audit"]["watertight_boundary_facet_check"]["watertight_ok"] for c in geom_cases)
    max_node_mismatch = max(c["build_stats"]["max_shared_q2_node_mismatch"] for c in geom_cases)
    all_const_jac_sign = all(c["geometry_audit"]["jacobian"]["same_sign_everywhere"] for c in geom_cases)
    min_scaled_jac = min(c["geometry_audit"]["jacobian"]["scaled_jacobian_min"] for c in geom_cases)

    # Strict refinement L1 -> L2 -> L3
    t_l1 = l1c["mesh_params"]["n_transverse_ligament_hexes"]
    t_l2 = l2c["mesh_params"]["n_transverse_ligament_hexes"]
    t_l3 = l3g["mesh_params"]["n_transverse_ligament_hexes"]
    trans_strict = (t_l1 < t_l2 < t_l3) and (
        l1c["geometry_audit"]["ligament_and_mesh_spacings"]["h_lig_trans_max"]
        > l2c["geometry_audit"]["ligament_and_mesh_spacings"]["h_lig_trans_max"]
        > l3g["geometry_audit"]["ligament_and_mesh_spacings"]["h_lig_trans_max"]
    )

    v1 = l1c["geometry_audit"]["volume_discrepancy"]["rel_err"]
    v2 = l2c["geometry_audit"]["volume_discrepancy"]["rel_err"]
    v3 = l3g["geometry_audit"]["volume_discrepancy"]["rel_err"]
    vol_decay = (v1 > v2 > v3)

    a1 = l1c["geometry_audit"]["area_discrepancy"]["area_free_rel_err"]
    a2 = l2c["geometry_audit"]["area_discrepancy"]["area_free_rel_err"]
    a3 = l3g["geometry_audit"]["area_discrepancy"]["area_free_rel_err"]
    ap1 = l1c["geometry_audit"]["area_discrepancy"]["area_periodic_rel_err"]
    ap2 = l2c["geometry_audit"]["area_discrepancy"]["area_periodic_rel_err"]
    ap3 = l3g["geometry_audit"]["area_discrepancy"]["area_periodic_rel_err"]
    area_decay = (a1 > a2 > a3) and (ap1 > ap2 > ap3)

    im1 = l1c["geometry_audit"]["interface_discrepancy"]["max_free_surface_err"]
    im2 = l2c["geometry_audit"]["interface_discrepancy"]["max_free_surface_err"]
    im3 = l3g["geometry_audit"]["interface_discrepancy"]["max_free_surface_err"]
    ir1 = l1c["geometry_audit"]["interface_discrepancy"]["rms_free_surface_err"]
    ir2 = l2c["geometry_audit"]["interface_discrepancy"]["rms_free_surface_err"]
    ir3 = l3g["geometry_audit"]["interface_discrepancy"]["rms_free_surface_err"]
    cm1 = l1c["geometry_audit"]["interface_discrepancy"]["cylinder"]["max_surface_err"]
    cm2 = l2c["geometry_audit"]["interface_discrepancy"]["cylinder"]["max_surface_err"]
    cm3 = l3g["geometry_audit"]["interface_discrepancy"]["cylinder"]["max_surface_err"]
    sm1 = l1c["geometry_audit"]["interface_discrepancy"]["sphere"]["max_surface_err"]
    sm2 = l2c["geometry_audit"]["interface_discrepancy"]["sphere"]["max_surface_err"]
    sm3 = l3g["geometry_audit"]["interface_discrepancy"]["sphere"]["max_surface_err"]
    int_decay = (im1 > im2 > im3) and (ir1 > ir2 > ir3) and (cm1 > cm2 > cm3) and (sm1 > sm2 > sm3)

    c1_pass = bool(
        all_watertight
        and max_node_mismatch <= c1_tol["max_shared_q2_node_mismatch"]
        and all_const_jac_sign
        and min_scaled_jac >= c1_tol["min_scaled_jacobian"]
        and trans_strict
        and vol_decay
        and area_decay
        and int_decay
        and v2 <= c1_tol["max_L2_volume_rel_err"]
        and im2 <= c1_tol["max_L2_interface_max_err"]
    )
    gate_c1 = {
        "pass": c1_pass,
        "all_watertight": all_watertight,
        "max_shared_q2_node_mismatch": max_node_mismatch,
        "all_constant_jacobian_sign": all_const_jac_sign,
        "min_scaled_jacobian": min_scaled_jac,
        "transverse_ligament_hexes_L1_L2_L3": [t_l1, t_l2, t_l3],
        "transverse_refinement_strict": trans_strict,
        "volume_rel_err_L1_L2_L3": [v1, v2, v3],
        "volume_decay_ratios": [v1 / v2, v2 / v3],
        "area_free_rel_err_L1_L2_L3": [a1, a2, a3],
        "area_periodic_rel_err_L1_L2_L3": [ap1, ap2, ap3],
        "interface_max_err_L1_L2_L3": [im1, im2, im3],
        "interface_rms_err_L1_L2_L3": [ir1, ir2, ir3],
        "sphere_max_err_L1_L2_L3": [sm1, sm2, sm3],
        "cylinder_max_err_L1_L2_L3": [cm1, cm2, cm3],
        "volume_decay_strict": vol_decay,
        "area_decay_strict": area_decay,
        "interface_decay_strict": int_decay,
    }

    # ------------------------------------------------------------------
    # Gate C2: Periodic Pairing, All 7 Wraps & Unitary Spectral Equivalence
    # ------------------------------------------------------------------
    max_unmatched = max(c["pairing_audit"]["unmatched_slaves"] for c in geom_cases)
    max_ambiguous = max(c["pairing_audit"]["ambiguous_slaves"] for c in geom_cases)
    max_s2s = max(c["pairing_audit"]["slave_to_slave_count"] for c in geom_cases)
    max_pair_dist = max(c["pairing_audit"]["max_pairing_distance"] for c in geom_cases)
    all_bij = all(c["pairing_audit"]["boundary_bijection_ok"] for c in geom_cases)

    # Check active wraps on canonical (3/7) and shifted (7/7)
    exp_can = set(proto["mesh_family"]["periodic_wrap_verification"]["canonical_expected_active_wraps"])
    exp_sh = set(proto["mesh_family"]["periodic_wrap_verification"]["shifted_expected_active_wraps"])
    can_wraps_ok = all(
        {k for k, v in c["pairing_audit"]["wrap_slave_counts"].items() if v > 0} == exp_can
        for c in [l1c, lmid, l2c, l3g, l3cg]
    )
    sh_wraps_ok = all(
        {k for k, v in c["pairing_audit"]["wrap_slave_counts"].items() if v > 0} == exp_sh
        for c in [l1s, l2s]
    )
    max_phase_err = max(
        wv["phase_audit"]["max_entry_abs_err"]
        for c in solved_cases
        for wv in c["wave_vectors"].values()
    )

    # Canonical vs half-cell shifted unitary Floquet spectral equivalence on L1 and L2
    equiv_summary: dict[str, Any] = {}
    max_eq_f = 0.0
    max_eq_lam = 0.0
    for tag, cc, cs in [("L1_s1", l1c, l1s), ("L2_s2", l2c, l2s)]:
        same_nred = (cc["setup_info"]["n_dofs_reduced"] == cs["setup_info"]["n_dofs_reduced"])
        per_k = {}
        for wk in ["Gamma", "R", "K_gen"]:
            fc = np.asarray(cc["wave_vectors"][wk]["f_star"], dtype=np.float64)
            fs = np.asarray(cs["wave_vectors"][wk]["f_star"], dtype=np.float64)
            lc = np.asarray(cc["wave_vectors"][wk]["lambda"], dtype=np.float64)
            ls = np.asarray(cs["wave_vectors"][wk]["lambda"], dtype=np.float64)
            nr = (fc > 1e-3) if wk == "Gamma" else np.ones(len(fc), dtype=bool)
            df = float(np.max(np.abs(fc[nr] - fs[nr])))
            dl = float(np.max(np.abs(lc - ls)))
            max_eq_f = max(max_eq_f, df)
            max_eq_lam = max(max_eq_lam, dl)
            per_k[wk] = {"max_abs_f_diff_nonrigid": df, "max_abs_lam_diff_all": dl}
        equiv_summary[tag] = {"same_n_reduced": same_nred, "per_k": per_k}

    c2_pass = bool(
        max_unmatched == 0
        and max_ambiguous == 0
        and max_s2s == 0
        and max_pair_dist <= c2_tol["max_pairing_distance"]
        and all_bij
        and can_wraps_ok
        and sh_wraps_ok
        and max_phase_err <= c2_tol["phase_matrix_entry_max_abs_err"]
        and max_eq_f <= c2_tol["canonical_vs_shifted_nonrigid_max_abs_f_diff"]
        and max_eq_lam <= c2_tol["canonical_vs_shifted_all_mode_max_abs_lam_diff"]
        and all(v["same_n_reduced"] for v in equiv_summary.values())
    )
    gate_c2 = {
        "pass": c2_pass,
        "max_unmatched_slaves": max_unmatched,
        "max_ambiguous_slaves": max_ambiguous,
        "max_slave_to_slave": max_s2s,
        "max_pairing_distance": max_pair_dist,
        "all_boundary_bijection_ok": all_bij,
        "canonical_3_wraps_ok": can_wraps_ok,
        "shifted_all_7_wraps_ok": sh_wraps_ok,
        "max_phase_matrix_entry_err": max_phase_err,
        "canonical_vs_shifted_max_abs_f_diff_nonrigid": max_eq_f,
        "canonical_vs_shifted_max_abs_lam_diff_all": max_eq_lam,
        "canonical_vs_shifted_details": equiv_summary,
    }

    # ------------------------------------------------------------------
    # Gate C3: Hermitian Symmetry, SPD Mass, Gamma Rigid Translation Matrices
    # ------------------------------------------------------------------
    all_wvs = [(c["case_name"], wk, wv) for c in solved_cases for wk, wv in c["wave_vectors"].items()]
    max_hK = max(wv["matrix_info"]["K_hermitian_raw"]["max_rel_err"] for _, _, wv in all_wvs)
    max_hM = max(wv["matrix_info"]["M_hermitian_raw"]["max_rel_err"] for _, _, wv in all_wvs)
    all_M_spd = all(wv["mass_audit"]["M_spd_inertia"]["is_spd"] for _, _, wv in all_wvs)
    max_M_rig_err = max(
        wv["mass_audit"]["Gamma_rigid_body_check"]["M_rigid_max_abs_err_vs_V_mesh_I"]
        for _, wk, wv in all_wvs
        if wk == "Gamma"
    )
    max_K_rig_err = max(
        wv["mass_audit"]["Gamma_rigid_body_check"]["K_rigid_max_abs_err_vs_0"]
        for _, wk, wv in all_wvs
        if wk == "Gamma"
    )
    c3_pass = bool(
        max_hK <= c3_tol["K_hermitian_max_rel_err"]
        and max_hM <= c3_tol["M_hermitian_max_rel_err"]
        and all_M_spd
        and max_M_rig_err <= c3_tol["Gamma_rigid_mass_vs_V_mesh_max_abs_err"]
        and max_K_rig_err <= c3_tol["Gamma_rigid_stiffness_max_abs_err"]
    )
    gate_c3 = {
        "pass": c3_pass,
        "K_hermitian_max_rel_err": max_hK,
        "M_hermitian_max_rel_err": max_hM,
        "all_M_spd": all_M_spd,
        "Gamma_rigid_M_vs_V_mesh_max_abs_err": max_M_rig_err,
        "Gamma_rigid_K_max_abs_err": max_K_rig_err,
    }

    # ------------------------------------------------------------------
    # Gate C4: Gamma Rigid Modes, Indexed Bands 6-7, Inertia & Residuals
    # ------------------------------------------------------------------
    gamma_wvs = [(cn, wv) for cn, wk, wv in all_wvs if wk == "Gamma"]
    nongamma_wvs = [(cn, wk, wv) for cn, wk, wv in all_wvs if wk != "Gamma"]
    exact_3_rigid = all(wv["n_rigid_found"] == 3 for _, wv in gamma_wvs)
    zero_nongamma_rigid = all(wv["n_rigid_found"] == 0 for _, _, wv in nongamma_wvs)
    max_rig_f = max(wv["max_rigid_f_star"] for _, wv in gamma_wvs)
    max_rig_lam = max(wv["max_rigid_abs_lambda"] for _, wv in gamma_wvs)
    min_f4_gamma = min(wv["f_star"][3] for _, wv in gamma_wvs)

    all_inertia = [
        (cn, wk, ia)
        for cn, wk, wv in all_wvs
        for ia in wv["inertia_audits"]
    ]
    n_inertia_total = len(all_inertia)
    n_inertia_pass = sum(
        1 for _, _, ia in all_inertia
        if ia["mismatch"] == 0 and ia["odd"] == 0 and ia["n_perturbed"] == 0
    )
    neg_shift_ok = all(
        ia["n_neg_complex"] == 0
        for _, _, ia in all_inertia
        if ia["label"] == "below_spectrum_sigma_neg"
    )
    gap_shift_ok = all(
        ia["n_neg_complex"] == 6
        for _, _, ia in all_inertia
        if ia["label"].startswith("gap_mid_")
    )
    max_res_sum = max(wv["max_rel_res_sum_nonrigid"] for _, _, wv in all_wvs)
    max_abs_M = max(wv["max_abs_res_over_M_nonrigid"] for _, _, wv in all_wvs)
    max_res_K_67 = max(wv["max_rel_res_K_gap_bands_6_7"] for _, _, wv in all_wvs)
    max_res_K_all = max(wv["max_rel_res_K_nonrigid"] for _, _, wv in all_wvs)

    # Also summarize L1 single-shift cross-check
    ss_max_f = max(
        wv["single_shift_crosscheck"]["max_abs_f_diff_nonrigid"]
        for wv in l1c["wave_vectors"].values()
        if wv.get("single_shift_crosscheck")
    )
    ss_max_lam = max(
        wv["single_shift_crosscheck"]["max_abs_lam_diff_all"]
        for wv in l1c["wave_vectors"].values()
        if wv.get("single_shift_crosscheck")
    )

    c4_pass = bool(
        exact_3_rigid
        and zero_nongamma_rigid
        and max_rig_f <= c4_tol["gamma_max_rigid_f_star"]
        and max_rig_lam <= c4_tol["gamma_max_rigid_abs_lambda"]
        and min_f4_gamma >= c4_tol["gamma_min_fourth_mode_f_star"]
        and n_inertia_pass == n_inertia_total
        and neg_shift_ok
        and gap_shift_ok
        and max_res_sum <= c4_tol["max_rel_res_sum_all_nonrigid"]
        and max_abs_M <= c4_tol["max_abs_res_over_M_all_nonrigid"]
        and max_res_K_67 <= c4_tol["max_rel_res_K_gap_bands_6_7"]
    )
    gate_c4 = {
        "pass": c4_pass,
        "gamma_exact_3_rigid": exact_3_rigid,
        "nongamma_0_rigid": zero_nongamma_rigid,
        "gamma_max_rigid_f_star": max_rig_f,
        "gamma_max_rigid_abs_lambda": max_rig_lam,
        "gamma_min_f4": min_f4_gamma,
        "inertia_checks_passed": n_inertia_pass,
        "inertia_checks_total": n_inertia_total,
        "neg_shift_all_zero": neg_shift_ok,
        "gap_shift_all_6": gap_shift_ok,
        "max_rel_res_sum_nonrigid": max_res_sum,
        "max_abs_res_over_M_nonrigid": max_abs_M,
        "max_rel_res_K_gap_bands_6_7": max_res_K_67,
        "max_rel_res_K_all_nonrigid_disclosed": max_res_K_all,
        "L1_two_shift_vs_single_shift_max_abs_f_diff_nonrigid": ss_max_f,
        "L1_two_shift_vs_single_shift_max_abs_lam_diff_all": ss_max_lam,
    }

    # ------------------------------------------------------------------
    # Gate C5: Resource-Only Third-Level Forecast & Probe Verification
    # ------------------------------------------------------------------
    anchor_cases = [l1c, lmid, l2c]
    n_l3 = int(l3g["pairing_audit"]["n_reduced"])
    n_l3c = int(l3cg["pairing_audit"]["n_reduced"])
    fc_l3 = _forecast_level(n_l3, anchor_cases, l2c)
    fc_l3c = _forecast_level(n_l3c, anchor_cases, l2c)

    # Measured available host RAM baseline (minimum start available across solved cases)
    avail_ram_mib = min(c["resources"]["host_ram"]["start_system_available_mib"] for c in solved_cases)
    ram_limit_mib = c5_tol["max_host_ram_fraction_of_available"] * avail_ram_mib
    time_limit_s = c5_tol["max_single_k_complex_solve_time_s"]

    # Check CPU-only VRAM compliance across all runs (including probe if present)
    all_executed = list(results.values())
    max_proc_vram = max(
        (c["resources"]["device_vram"]["process_peak_dedicated_vram_mib"] or 0.0)
        for c in all_executed
    )
    any_gpu_ctx = any(
        c["resources"]["device_vram"]["process_gpu_context_detected"]
        for c in all_executed
    )

    l3_probe = results.get("L3_s3_Kgen_probe")
    l3c_probe = results.get("L3_compact_Kgen_probe")

    if l3_probe is not None:
        l3_meas_ram = l3_probe["resources"]["host_ram"]["peak_process_wset_mib"]
        l3_meas_time = l3_probe["wave_vectors"]["K_gen"]["timing_s"]["total"]
        l3_meas_pardiso = l3_probe["wave_vectors"]["K_gen"]["pardiso_peak_mib"]
        l3_probe_inertia_ok = all(
            ia["mismatch"] == 0 and ia["odd"] == 0 and ia["n_perturbed"] == 0
            for ia in l3_probe["wave_vectors"]["K_gen"]["inertia_audits"]
        )
        l3_probe_gap6 = any(
            ia["label"].startswith("gap_mid_") and ia["n_neg_complex"] == 6
            for ia in l3_probe["wave_vectors"]["K_gen"]["inertia_audits"]
        )
        l3_probe_res_ok = (
            l3_probe["wave_vectors"]["K_gen"]["max_rel_res_sum_nonrigid"] <= c4_tol["max_rel_res_sum_all_nonrigid"]
            and l3_probe["wave_vectors"]["K_gen"]["max_abs_res_over_M_nonrigid"] <= c4_tol["max_abs_res_over_M_all_nonrigid"]
            and l3_probe["wave_vectors"]["K_gen"]["max_rel_res_K_gap_bands_6_7"] <= c4_tol["max_rel_res_K_gap_bands_6_7"]
        )
        l3_ok = bool(
            l3_meas_ram <= ram_limit_mib
            and l3_meas_time <= time_limit_s
            and l3_probe_inertia_ok
            and l3_probe_gap6
            and l3_probe_res_ok
        )
    else:
        l3_meas_ram = None
        l3_meas_time = None
        l3_meas_pardiso = None
        l3_probe_inertia_ok = None
        l3_probe_gap6 = None
        l3_probe_res_ok = None
        l3_ok = bool(
            fc_l3["empirical_power_law"]["peak_host_wset_mib"] <= ram_limit_mib
            and fc_l3["empirical_power_law"]["t_total_Kgen_s"] <= time_limit_s
        )

    l3c_ok = False
    if l3c_probe is not None:
        l3c_kv = l3c_probe["wave_vectors"]["K_gen"]
        l3c_inertia_ok = all(
            ia["mismatch"] == 0 and ia["odd"] == 0 and ia["n_perturbed"] == 0
            for ia in l3c_kv["inertia_audits"]
        )
        l3c_gap6 = any(
            ia["label"].startswith("gap_mid_") and ia["n_neg_complex"] == 6
            for ia in l3c_kv["inertia_audits"]
        )
        l3c_res_ok = (
            l3c_kv["max_rel_res_sum_nonrigid"] <= c4_tol["max_rel_res_sum_all_nonrigid"]
            and l3c_kv["max_abs_res_over_M_nonrigid"] <= c4_tol["max_abs_res_over_M_all_nonrigid"]
            and l3c_kv["max_rel_res_K_gap_bands_6_7"] <= c4_tol["max_rel_res_K_gap_bands_6_7"]
        )
        l3c_ok = bool(
            l3c_probe["resources"]["host_ram"]["peak_process_wset_mib"] <= ram_limit_mib
            and l3c_kv["timing_s"]["total"] <= time_limit_s
            and l3c_inertia_ok
            and l3c_gap6
            and l3c_res_ok
        )

    if l3_ok:
        selected_ladder = "L1_s1 (1,1,1,1,2) -> L2_s2 (2,2,2,2,4) -> L3_s3 (3,3,3,3,6)"
        selected_levels = [[1, 1, 1, 1, 2], [2, 2, 2, 2, 4], [3, 3, 3, 3, 6]]
    elif l3c_ok:
        selected_ladder = "L1_s1 (1,1,1,1,2) -> L2_s2 (2,2,2,2,4) -> L3_compact (3,2,3,2,5)"
        selected_levels = [[1, 1, 1, 1, 2], [2, 2, 2, 2, 4], [3, 2, 3, 2, 5]]
    else:
        selected_ladder = "NONE_FEASIBLE"
        selected_levels = []

    c5_pass = bool(
        selected_ladder != "NONE_FEASIBLE"
        and max_proc_vram <= c5_tol["cpu_backend_max_process_vram_mib"]
        and (not any_gpu_ctx)
    )
    gate_c5 = {
        "pass": c5_pass,
        "selected_three_level_ladder": selected_ladder,
        "selected_level_tuples": selected_levels,
        "available_host_ram_baseline_mib": round(avail_ram_mib, 2),
        "host_ram_limit_mib_50pct": round(ram_limit_mib, 2),
        "single_k_time_limit_s": time_limit_s,
        "max_process_peak_vram_mib": round(max_proc_vram, 2),
        "any_process_gpu_context_detected": any_gpu_ctx,
        "forecast_L3_s3": fc_l3,
        "forecast_L3_compact": fc_l3c,
        "direct_probe_L3_s3_Kgen": None if l3_probe is None else {
            "n_dofs_reduced": l3_probe["setup_info"]["n_dofs_reduced"],
            "nnz_upper_2n": l3_probe["wave_vectors"]["K_gen"]["factor_low"]["nnz_upper_2n"],
            "t_setup_s": l3_probe["setup_info"]["t_setup_total_s"],
            "t_factor_low_s": l3_probe["wave_vectors"]["K_gen"]["factor_low"]["t_total_s"],
            "t_factor_gap_s": l3_probe["wave_vectors"]["K_gen"]["factor_gap"]["t_total_s"],
            "t_eigensolve_s": l3_probe["wave_vectors"]["K_gen"]["timing_s"]["eigensolve"],
            "t_total_Kgen_s": l3_meas_time,
            "pardiso_peak_mib": l3_meas_pardiso,
            "peak_host_wset_mib": l3_meas_ram,
            "min_sys_avail_mib": l3_probe["resources"]["host_ram"]["min_system_available_mib"],
            "f_star_band6": l3_probe["wave_vectors"]["K_gen"]["f_star"][5],
            "f_star_band7": l3_probe["wave_vectors"]["K_gen"]["f_star"][6],
            "max_rel_res_sum_nonrigid": l3_probe["wave_vectors"]["K_gen"]["max_rel_res_sum_nonrigid"],
            "max_rel_res_K_gap_bands_6_7": l3_probe["wave_vectors"]["K_gen"]["max_rel_res_K_gap_bands_6_7"],
            "inertia_all_passed": l3_probe_inertia_ok,
            "gap_shift_count_6": l3_probe_gap6,
        },
        "direct_probe_L3_compact_Kgen": None if l3c_probe is None else {
            "n_dofs_reduced": l3c_probe["setup_info"]["n_dofs_reduced"],
            "nnz_upper_2n": l3c_probe["wave_vectors"]["K_gen"]["factor_low"]["nnz_upper_2n"],
            "t_setup_s": l3c_probe["setup_info"]["t_setup_total_s"],
            "t_factor_low_s": l3c_probe["wave_vectors"]["K_gen"]["factor_low"]["t_total_s"],
            "t_factor_gap_s": l3c_probe["wave_vectors"]["K_gen"]["factor_gap"]["t_total_s"],
            "t_eigensolve_s": l3c_probe["wave_vectors"]["K_gen"]["timing_s"]["eigensolve"],
            "t_total_Kgen_s": l3c_probe["wave_vectors"]["K_gen"]["timing_s"]["total"],
            "pardiso_peak_mib": l3c_probe["wave_vectors"]["K_gen"]["pardiso_peak_mib"],
            "peak_host_wset_mib": l3c_probe["resources"]["host_ram"]["peak_process_wset_mib"],
            "min_sys_avail_mib": l3c_probe["resources"]["host_ram"]["min_system_available_mib"],
            "f_star_band6": l3c_probe["wave_vectors"]["K_gen"]["f_star"][5],
            "f_star_band7": l3c_probe["wave_vectors"]["K_gen"]["f_star"][6],
            "max_rel_res_sum_nonrigid": l3c_probe["wave_vectors"]["K_gen"]["max_rel_res_sum_nonrigid"],
            "max_abs_res_over_M_nonrigid": l3c_probe["wave_vectors"]["K_gen"]["max_abs_res_over_M_nonrigid"],
            "max_rel_res_K_gap_bands_6_7": l3c_probe["wave_vectors"]["K_gen"]["max_rel_res_K_gap_bands_6_7"],
            "inertia_all_passed": l3c_inertia_ok,
            "gap_shift_count_6": any(
                ia["label"].startswith("gap_mid_") and ia["n_neg_complex"] == 6
                for ia in l3c_probe["wave_vectors"]["K_gen"]["inertia_audits"]
            ),
        },
    }

    all_5_pass = bool(c1_pass and c2_pass and c3_pass and c4_pass and c5_pass)
    verdict = "T16_QUALIFIED_PA12_CURVED_Q2_THREE_LEVEL_PATH" if all_5_pass else "T16_NOT_QUALIFIED"

    record = {
        "task_id": "T16",
        "verdict": verdict,
        "all_5_prespecified_gates_pass": all_5_pass,
        "unlocks_downstream": ["T07", "T19"] if all_5_pass else [],
        "protocol_file": "tasks/T16/gate_protocol.json",
        "cell_specification": proto["cell_specification"],
        "gates": {
            "C1_geometry_and_discrepancy_decay": gate_c1,
            "C2_periodic_pairing_and_phases": gate_c2,
            "C3_hermitian_and_mass": gate_c3,
            "C4_gamma_rigid_and_band_indexing": gate_c4,
            "C5_third_level_forecast_resource_only": gate_c5,
        },
        "cases": results,
    }
    return record


def write_summary_md(record: dict[str, Any], path: Path) -> None:
    g = record["gates"]
    c1 = g["C1_geometry_and_discrepancy_decay"]
    c2 = g["C2_periodic_pairing_and_phases"]
    c3 = g["C3_hermitian_and_mass"]
    c4 = g["C4_gamma_rigid_and_band_indexing"]
    c5 = g["C5_third_level_forecast_resource_only"]
    cases = record["cases"]

    lines: list[str] = []
    lines.append("# Task T16 — PA12 Curved Geometry Subgate Summary (`c=0.356522, w=0.108696, nu=0.39`)")
    lines.append("")
    lines.append(f"**Overall Verdict:** `{record['verdict']}`")
    lines.append(f"**All 5 Pre-Specified Gates Pass:** `{record['all_5_prespecified_gates_pass']}`")
    lines.append(f"**Selected Credible 3-Level Curved Q2 Ladder:** `{c5['selected_three_level_ladder']}`")
    lines.append("**Geometry Construction:** Direct analytic equations of the central sphere (`r_s = c = 0.356522`) and three orthogonal circular cylinders (`r_l = w/2 = 0.054348`) via an `O_h`-symmetric 32-block-per-octant (256-block full cell) curved isoparametric `MeshHex2` (`ElementHex2`, `intorder=5`) in scikit-fem. Neither shared-voxel geometry nor exported STL is used.")
    lines.append("")
    lines.append("## 1. Pre-Specified Subgate Checks (`gate_protocol.json`)")
    lines.append("")
    lines.append("| Gate | Status | Key Measured Values |")
    lines.append("|---|---|---|")
    lines.append(
        f"| `C1_geometry_and_discrepancy_decay` | **{'PASS' if c1['pass'] else 'FAIL'}** | "
        f"watertight={c1['all_watertight']}, node_mismatch={c1['max_shared_q2_node_mismatch']:.2e}, "
        f"const_jac_sign={c1['all_constant_jacobian_sign']}, min_scaled_jac={c1['min_scaled_jacobian']:.4f}, "
        f"trans_lig={c1['transverse_ligament_hexes_L1_L2_L3']}, "
        f"vol_rel_err={c1['volume_rel_err_L1_L2_L3'][0]:.3e}->{c1['volume_rel_err_L1_L2_L3'][1]:.3e}->{c1['volume_rel_err_L1_L2_L3'][2]:.3e}, "
        f"int_max={c1['interface_max_err_L1_L2_L3'][0]:.3e}->{c1['interface_max_err_L1_L2_L3'][1]:.3e}->{c1['interface_max_err_L1_L2_L3'][2]:.3e} |"
    )
    lines.append(
        f"| `C2_periodic_pairing_and_phases` | **{'PASS' if c2['pass'] else 'FAIL'}** | "
        f"unmatched={c2['max_unmatched_slaves']}, s2s={c2['max_slave_to_slave']}, "
        f"max_dist={c2['max_pairing_distance']:.2e}, all_7_wraps_shifted={c2['shifted_all_7_wraps_ok']}, "
        f"phase_err={c2['max_phase_matrix_entry_err']:.2e}, "
        f"can_vs_shift max |Delta f*|={c2['canonical_vs_shifted_max_abs_f_diff_nonrigid']:.2e}, "
        f"max |Delta lam|={c2['canonical_vs_shifted_max_abs_lam_diff_all']:.2e} |"
    )
    lines.append(
        f"| `C3_hermitian_and_mass` | **{'PASS' if c3['pass'] else 'FAIL'}** | "
        f"herm(K)={c3['K_hermitian_max_rel_err']:.2e}, herm(M)={c3['M_hermitian_max_rel_err']:.2e}, "
        f"all_M_SPD={c3['all_M_spd']}, rigid_M_vs_Vmesh={c3['Gamma_rigid_M_vs_V_mesh_max_abs_err']:.2e}, "
        f"rigid_K={c3['Gamma_rigid_K_max_abs_err']:.2e} |"
    )
    lines.append(
        f"| `C4_gamma_rigid_and_band_indexing` | **{'PASS' if c4['pass'] else 'FAIL'}** | "
        f"3_Gamma_rigid={c4['gamma_exact_3_rigid']} (max f*={c4['gamma_max_rigid_f_star']:.2e}, max |lam|={c4['gamma_max_rigid_abs_lambda']:.2e}, min f4={c4['gamma_min_f4']:.6f}), "
        f"inertia={c4['inertia_checks_passed']}/{c4['inertia_checks_total']} (gap=6 all={c4['gap_shift_all_6']}), "
        f"max res_sum={c4['max_rel_res_sum_nonrigid']:.2e}, max abs_res_M={c4['max_abs_res_over_M_nonrigid']:.2e}, max res_K(6,7)={c4['max_rel_res_K_gap_bands_6_7']:.2e}, "
        f"L1 2shift_vs_1shift |Delta f*|={c4['L1_two_shift_vs_single_shift_max_abs_f_diff_nonrigid']:.2e} |"
    )
    p_l3 = c5["direct_probe_L3_s3_Kgen"]
    p_l3c = c5["direct_probe_L3_compact_Kgen"]
    p_parts = []
    if p_l3 is not None:
        p_parts.append(
            f"L3_s3 K_gen probe: RAM={p_l3['peak_host_wset_mib']:.1f} MiB (limit {c5['host_ram_limit_mib_50pct']:.1f}), "
            f"time={p_l3['t_total_Kgen_s']:.2f}s (limit {c5['single_k_time_limit_s']:.0f}s)"
        )
    if p_l3c is not None:
        p_parts.append(
            f"L3_compact K_gen probe: RAM={p_l3c['peak_host_wset_mib']:.1f} MiB, "
            f"time={p_l3c['t_total_Kgen_s']:.2f}s, inertia_ok={p_l3c['inertia_all_passed']}, gap6={p_l3c['gap_shift_count_6']}"
        )
    p_str = "; ".join(p_parts) if p_parts else (
        f"L3_s3 forecast: RAM={c5['forecast_L3_s3']['empirical_power_law']['peak_host_wset_mib']:.1f} MiB, "
        f"time={c5['forecast_L3_s3']['empirical_power_law']['t_total_Kgen_s']:.1f}s"
    )
    lines.append(f"| `C5_third_level_forecast_resource_only` | **{'PASS' if c5['pass'] else 'FAIL'}** | {p_str}; proc_vram={c5['max_process_peak_vram_mib']:.1f} MiB |")
    lines.append("")

    lines.append("## 2. Analytic-Domain vs Curved Q2 Mesh Discrepancy & Transverse Ligament Refinement")
    lines.append("")
    lines.append("| Level | `(m_h,m_r,m_1,m_s,m_lig)` | Elements | `N_red` | Trans Lig Hexes (Q2 Nodes) | Circ Arcs | Axial Hexes | `h_lig_trans_max` | `h_sph_max` | Min Scaled Jac | Vol Rel Err | Free Area Rel Err | Max Interface Err (Sph / Cyl) | RMS Interface Err |")
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for ck in ["L1_s1_canonical", "L_mid_canonical", "L2_s2_canonical", "L3_compact_geom_only", "L3_s3_geom_only"]:
        c = cases[ck]
        mp = c["mesh_params"]
        ga = c["geometry_audit"]
        sp = ga["ligament_and_mesh_spacings"]
        nred = c["setup_info"]["n_dofs_reduced"] if "setup_info" in c else c["pairing_audit"]["n_reduced"]
        tup = f"({mp['m_h']},{mp['m_r']},{mp['m_1']},{mp['m_s']},{mp['m_lig']})"
        lines.append(
            f"| `{ck}` | `{tup}` | {mp['n_elements_total']:,} | {nred:,} | "
            f"{sp['n_transverse_ligament_hexes']} ({sp['n_transverse_ligament_q2_nodes']}) | "
            f"{sp['n_circumferential_ligament_arcs']} | {sp['n_axial_exposed_ligament_hexes']} | "
            f"{sp['h_lig_trans_max']:.5f} | {sp['h_sphere_edge_max']:.5f} | "
            f"{ga['jacobian']['scaled_jacobian_min']:.4f} | "
            f"{ga['volume_discrepancy']['rel_err']:.3e} | "
            f"{ga['area_discrepancy']['area_free_rel_err']:.3e} | "
            f"{ga['interface_discrepancy']['max_free_surface_err']:.3e} "
            f"({ga['interface_discrepancy']['sphere']['max_surface_err']:.2e} / {ga['interface_discrepancy']['cylinder']['max_surface_err']:.2e}) | "
            f"{ga['interface_discrepancy']['rms_free_surface_err']:.3e} |"
        )
    lines.append("")

    lines.append("## 3. Periodic Pairing & Canonical-vs-Shifted Unitary Spectral Equivalence")
    lines.append("")
    lines.append("| Case | Active Wraps | Face Slaves (`w100/010/001`) | Edge Slaves (`w110/101/011`) | Corner (`w111`) | Max Pair Dist | Max Phase Err | Can-vs-Shift `|Delta f*|` (non-rigid) | Can-vs-Shift `|Delta lam|` |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for ck, tag in [("L1_s1_canonical", None), ("L1_s1_all_wraps", "L1_s1"), ("L2_s2_canonical", None), ("L2_s2_all_wraps", "L2_s2")]:
        c = cases[ck]
        wc = c["pairing_audit"]["wrap_slave_counts"]
        n_act = sum(1 for v in wc.values() if v > 0)
        fstr = f"{wc['w100']}/{wc['w010']}/{wc['w001']}"
        estr = f"{wc['w110']}/{wc['w101']}/{wc['w011']}"
        ph_e = max(wv["phase_audit"]["max_entry_abs_err"] for wv in c["wave_vectors"].values())
        if tag is None:
            eqf, eql = "-", "-"
        else:
            d = c2["canonical_vs_shifted_details"][tag]["per_k"]
            eqf = f"{max(v['max_abs_f_diff_nonrigid'] for v in d.values()):.2e}"
            eql = f"{max(v['max_abs_lam_diff_all'] for v in d.values()):.2e}"
        lines.append(
            f"| `{ck}` | {n_act}/7 | {fstr} | {estr} | {wc['w111']} | "
            f"{c['pairing_audit']['max_pairing_distance']:.2e} | {ph_e:.2e} | {eqf} | {eql} |"
        )
    lines.append("")

    lines.append("## 4. Indexed Bands 6 and 7 & Three Gamma Translations (T01 Wave Vectors)")
    lines.append("")
    lines.append("| Case | Wave Vector | Rigid Modes | `f*_4` | `f*_6` (Lower Gap Edge) | `f*_7` (Upper Gap Edge) | `res_K` (Band 6 / Band 7) | Max `res_sum` / `abs_res_M` | Gap Count (`f*=0.50`) | Above-Band-7 Count |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|")
    probe_list = []
    if p_l3c is not None:
        probe_list.append("L3_compact_Kgen_probe")
    if p_l3 is not None:
        probe_list.append("L3_s3_Kgen_probe")
    for ck in ["L1_s1_canonical", "L_mid_canonical", "L2_s2_canonical"] + probe_list:
        c = cases[ck]
        for wk, wv in c["wave_vectors"].items():
            gap_ia = [ia for ia in wv["inertia_audits"] if ia["label"].startswith("gap_mid_")][0]
            abv_ia = [ia for ia in wv["inertia_audits"] if ia["label"].startswith("above_band7_")][0]
            lines.append(
                f"| `{ck}` | `{wk}` | {wv['n_rigid_found']} | {wv['f_star'][3]:.6f} | "
                f"{wv['f_star'][5]:.6f} | {wv['f_star'][6]:.6f} | "
                f"{wv['rel_res_K'][5]:.2e} / {wv['rel_res_K'][6]:.2e} | "
                f"{wv['max_rel_res_sum_nonrigid']:.2e} / {wv['max_abs_res_over_M_nonrigid']:.2e} | "
                f"{gap_ia['n_neg_complex']} (mm={gap_ia['mismatch']}) | "
                f"{abv_ia['n_neg_complex']} at `f*={abv_ia['f_star_shift']:.4f}` (mm={abv_ia['mismatch']}) |"
            )
    lines.append("")

    lines.append("## 5. Resource Headroom & Third-Level Forecast (`K_gen` Complex Bloch Solve)")
    lines.append("")
    lines.append("| Case / Forecast | `N_red` | `nnz(A_2N_up)` | Setup (s) | Factor Low/Gap (s) | Eigensolve `K_gen` (s) | Total `K_gen` (s) | PARDISO Peak (MiB) | Peak Host `wset` (MiB) | Min Sys Avail (MiB) | Proc Peak VRAM (MiB) |")
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for ck in ["L1_s1_canonical", "L1_s1_all_wraps", "L_mid_canonical", "L2_s2_canonical", "L2_s2_all_wraps"]:
        c = cases[ck]
        kv = c["wave_vectors"]["K_gen"]
        hr = c["resources"]["host_ram"]
        dv = c["resources"]["device_vram"]
        lines.append(
            f"| `{ck}` (measured) | {c['setup_info']['n_dofs_reduced']:,} | {kv['factor_low']['nnz_upper_2n']:,} | "
            f"{c['setup_info']['t_setup_total_s']:.2f} | {kv['factor_low']['t_total_s']:.2f} / {kv['factor_gap']['t_total_s']:.2f} | "
            f"{kv['timing_s']['eigensolve']:.2f} | {kv['timing_s']['total']:.2f} | "
            f"{kv['pardiso_peak_mib']:.1f} | {hr['peak_process_wset_mib']:.1f} | {hr['min_system_available_mib']:.1f} | "
            f"{dv['process_peak_dedicated_vram_mib'] or 0.0:.1f} |"
        )
    fc3 = c5["forecast_L3_s3"]
    fc3c = c5["forecast_L3_compact"]
    lines.append(
        f"| `L3_compact` (forecast emp / 3D-ND) | {fc3c['target_n_dofs_reduced']:,} | "
        f"{int(fc3c['empirical_power_law']['nnz_upper_2n']):,} / {int(fc3c['conservative_3d_nd']['nnz_upper_2n']):,} | "
        f"{fc3c['empirical_power_law']['t_setup_s']:.1f} | "
        f"{fc3c['empirical_power_law']['t_factor_low_s']:.1f} / {fc3c['conservative_3d_nd']['t_factor_low_s']:.1f} | "
        f"{fc3c['empirical_power_law']['t_eigensolve_Kgen_s']:.1f} / {fc3c['conservative_3d_nd']['t_eigensolve_Kgen_s']:.1f} | "
        f"{fc3c['empirical_power_law']['t_total_Kgen_s']:.1f} / {fc3c['conservative_3d_nd']['t_total_Kgen_s']:.1f} | "
        f"{fc3c['empirical_power_law']['pardiso_peak_mib']:.1f} / {fc3c['conservative_3d_nd']['pardiso_peak_mib']:.1f} | "
        f"{fc3c['empirical_power_law']['peak_host_wset_mib']:.1f} / {fc3c['conservative_3d_nd']['peak_host_wset_mib']:.1f} | "
        f"limit {c5['host_ram_limit_mib_50pct']:.1f} | 0.0 |"
    )
    lines.append(
        f"| `L3_s3` (forecast emp / 3D-ND) | {fc3['target_n_dofs_reduced']:,} | "
        f"{int(fc3['empirical_power_law']['nnz_upper_2n']):,} / {int(fc3['conservative_3d_nd']['nnz_upper_2n']):,} | "
        f"{fc3['empirical_power_law']['t_setup_s']:.1f} | "
        f"{fc3['empirical_power_law']['t_factor_low_s']:.1f} / {fc3['conservative_3d_nd']['t_factor_low_s']:.1f} | "
        f"{fc3['empirical_power_law']['t_eigensolve_Kgen_s']:.1f} / {fc3['conservative_3d_nd']['t_eigensolve_Kgen_s']:.1f} | "
        f"{fc3['empirical_power_law']['t_total_Kgen_s']:.1f} / {fc3['conservative_3d_nd']['t_total_Kgen_s']:.1f} | "
        f"{fc3['empirical_power_law']['pardiso_peak_mib']:.1f} / {fc3['conservative_3d_nd']['pardiso_peak_mib']:.1f} | "
        f"{fc3['empirical_power_law']['peak_host_wset_mib']:.1f} / {fc3['conservative_3d_nd']['peak_host_wset_mib']:.1f} | "
        f"limit {c5['host_ram_limit_mib_50pct']:.1f} | 0.0 |"
    )
    for pkey, pobj in [("L3_compact_Kgen_probe", p_l3c), ("L3_s3_Kgen_probe", p_l3)]:
        if pobj is not None:
            c = cases[pkey]
            kv = c["wave_vectors"]["K_gen"]
            hr = c["resources"]["host_ram"]
            dv = c["resources"]["device_vram"]
            lines.append(
                f"| `{pkey}` (MEASURED) | {c['setup_info']['n_dofs_reduced']:,} | {kv['factor_low']['nnz_upper_2n']:,} | "
                f"{c['setup_info']['t_setup_total_s']:.2f} | {kv['factor_low']['t_total_s']:.2f} / {kv['factor_gap']['t_total_s']:.2f} | "
                f"{kv['timing_s']['eigensolve']:.2f} | {kv['timing_s']['total']:.2f} | "
                f"{kv['pardiso_peak_mib']:.1f} | {hr['peak_process_wset_mib']:.1f} | {hr['min_system_available_mib']:.1f} | "
                f"{dv['process_peak_dedicated_vram_mib'] or 0.0:.1f} |"
            )
    lines.append("")
    lines.append("### Fitted Empirical Power-Law Exponents vs `N_red` (Anchored on `L1_s1`, `L_mid`, `L2_s2` Canonical)")
    for k, v in fc3["empirical_exponents"].items():
        lines.append(f"- `{k}` exponent: `{v}`")
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=str, default=None, help="Run a single isolated case")
    parser.add_argument("--compile-only", action="store_true", help="Compile gate_record.json and gate_summary.md from raw/")
    args = parser.parse_args()

    proto_path = T16_DIR / "gate_protocol.json"
    with open(proto_path, "r", encoding="utf-8") as f:
        proto = json.load(f)

    if args.case is not None:
        run_single_case(args.case, proto)
        return

    # Orchestrator mode: run required cases in isolated subprocesses (resumable via raw/*.json)
    core_order = [
        "L1_s1_canonical",
        "L1_s1_all_wraps",
        "L_mid_canonical",
        "L2_s2_canonical",
        "L2_s2_all_wraps",
        "L3_s3_geom_only",
        "L3_compact_geom_only",
    ]
    results: dict[str, dict[str, Any]] = {}
    if args.compile_only:
        for p in sorted(RAW_DIR.glob("*.json")):
            with open(p, "r", encoding="utf-8") as f:
                results[p.stem] = json.load(f)
    else:
        for cname in core_order:
            results[cname] = _invoke_case_subprocess(cname)

        # Compute pre-probe forecast for L3_s3 to apply pre-specified C5 probe rule
        c5_tol = proto["tolerances"]["C5_third_level_forecast_resource_only"]
        fc_l3 = _forecast_level(
            int(results["L3_s3_geom_only"]["pairing_audit"]["n_reduced"]),
            [results["L1_s1_canonical"], results["L_mid_canonical"], results["L2_s2_canonical"]],
            results["L2_s2_canonical"],
        )
        proj_ram = fc_l3["empirical_power_law"]["peak_host_wset_mib"]
        proj_time = fc_l3["empirical_power_law"]["t_total_Kgen_s"]
        print(
            f"[orchestrator] L3_s3 empirical forecast: peak_wset={proj_ram:.1f} MiB, K_gen_total={proj_time:.1f} s "
            f"(3D-ND: RAM={fc_l3['conservative_3d_nd']['peak_host_wset_mib']:.1f} MiB, "
            f"time={fc_l3['conservative_3d_nd']['t_total_Kgen_s']:.1f} s)",
            flush=True,
        )
        if (
            proj_ram < float(c5_tol["direct_probe_L3_Kgen_if_projected_ram_mib_below"])
            and proj_time < float(c5_tol["direct_probe_L3_Kgen_if_projected_time_s_below"])
        ):
            print("[orchestrator] L3_s3 forecast clears pre-specified probe caps -> running direct K_gen probe...", flush=True)
            results["L3_s3_Kgen_probe"] = _invoke_case_subprocess("L3_s3_Kgen_probe")
            # Check if measured L3_s3 probe exceeded resource/time limits; if so, evaluate L3_compact fallback per protocol!
            avail_ram = min(
                results[ck]["resources"]["host_ram"]["start_system_available_mib"]
                for ck in ["L1_s1_canonical", "L1_s1_all_wraps", "L_mid_canonical", "L2_s2_canonical", "L2_s2_all_wraps"]
            )
            ram_lim = float(c5_tol["max_host_ram_fraction_of_available"]) * avail_ram
            time_lim = float(c5_tol["max_single_k_complex_solve_time_s"])
            p3 = results["L3_s3_Kgen_probe"]
            if (
                p3["resources"]["host_ram"]["peak_process_wset_mib"] > ram_lim
                or p3["wave_vectors"]["K_gen"]["timing_s"]["total"] > time_lim
            ):
                print(
                    f"[orchestrator] L3_s3 probe exceeded cap (RAM={p3['resources']['host_ram']['peak_process_wset_mib']:.1f} vs {ram_lim:.1f} MiB, "
                    f"time={p3['wave_vectors']['K_gen']['timing_s']['total']:.1f} vs {time_lim:.1f} s) -> "
                    f"running direct K_gen probe on L3_compact fallback...",
                    flush=True,
                )
                results["L3_compact_Kgen_probe"] = _invoke_case_subprocess("L3_compact_Kgen_probe")
        else:
            # Check if L3_compact clears probe caps
            fc_l3c = _forecast_level(
                int(results["L3_compact_geom_only"]["pairing_audit"]["n_reduced"]),
                [results["L1_s1_canonical"], results["L_mid_canonical"], results["L2_s2_canonical"]],
                results["L2_s2_canonical"],
            )
            if (
                fc_l3c["empirical_power_law"]["peak_host_wset_mib"] < float(c5_tol["direct_probe_L3_Kgen_if_projected_ram_mib_below"])
                and fc_l3c["empirical_power_law"]["t_total_Kgen_s"] < float(c5_tol["direct_probe_L3_Kgen_if_projected_time_s_below"])
            ):
                print("[orchestrator] L3_s3 exceeded probe cap; running direct K_gen probe on L3_compact...", flush=True)
                results["L3_compact_Kgen_probe"] = _invoke_case_subprocess("L3_compact_Kgen_probe")

    record = evaluate_and_compile(proto, results)
    rec_path = T16_DIR / "gate_record.json"
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    sum_path = T16_DIR / "gate_summary.md"
    write_summary_md(record, sum_path)
    print(f"\n=== T16 VERDICT: {record['verdict']} (all_5_pass={record['all_5_prespecified_gates_pass']}) ===", flush=True)
    print(f"Wrote {rec_path} and {sum_path}", flush=True)


if __name__ == "__main__":
    main()
