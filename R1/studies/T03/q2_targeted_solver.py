"""Fast, exact-indexed shift-invert eigensolver (ARPACK eigsh + Sylvester inertia verification +
block-Krylov fallback + exact M^{-1}-norm Parlett inclusion radii) for T01 SkfemBlochModel (Q2)
and amm CellMesh (voxel hex8/hex8i).

Strictly reuses T01/skfem_bloch.py and T14/box_mesh.py in read-only mode.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

T03_DIR = Path(__file__).resolve().parent
WORK_DIR = T03_DIR.parent.parent
T01_DIR = WORK_DIR / "tasks" / "T01"
T14_DIR = WORK_DIR / "tasks" / "T14"
for _p in (str(T01_DIR), str(T14_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skfem_bloch as sb  # noqa: E402


def compute_residuals(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    V: np.ndarray,
    lam: np.ndarray,
    ps_M: sb.PardisoHermitian2N | None = None,
) -> dict[str, np.ndarray]:
    KV = K @ V
    MV = M @ V
    R = KV - MV * lam[None, :]
    nR = np.linalg.norm(R, axis=0)
    nKV = np.linalg.norm(KV, axis=0)
    nMV = np.linalg.norm(MV, axis=0)
    rel_K = nR / np.maximum(nKV, 1e-300)
    rel_sum = nR / np.maximum(nKV + np.abs(lam) * nMV, 1e-300)
    abs_over_M = nR / np.maximum(nMV, 1e-300)
    out = {
        "rel_res_K": rel_K,
        "rel_res_sum": rel_sum,
        "abs_res_over_M": abs_over_M,
    }
    if ps_M is not None:
        Z = ps_M.solve(R)
        if Z.ndim == 1:
            Z = Z[:, None]
        vMv = np.real(np.sum(V.conj() * MV, axis=0))
        rMinvr = np.real(np.sum(R.conj() * Z, axis=0))
        rho_M = np.sqrt(np.clip(rMinvr, 0.0, None)) / np.sqrt(np.maximum(vMv, 1e-300))
        out["parlett_rho_M"] = rho_M
    return out


def _eigsh_near(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    ps: sb.PardisoHermitian2N,
    sigma: float,
    side: str,
    nev: int = 8,
    tol: float = 1e-12,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run complex Hermitian shift-invert ARPACK around `sigma`, returning (lam, V) on the requested side."""
    N = K.shape[0]
    Kc = K.astype(np.complex128, copy=False)
    Mc = M.astype(np.complex128, copy=False)
    mv_count = [0]

    def mv(x: np.ndarray) -> np.ndarray:
        mv_count[0] += 1
        return ps.solve(x)

    op = LinearOperator((N, N), matvec=mv, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    k_req = min(nev, N - 2)
    ncv = min(max(3 * k_req, 24), N - 1)
    w, V = eigsh(Kc, k=k_req, M=Mc, sigma=sigma, OPinv=op, which="LM", tol=tol, v0=v0, ncv=ncv)
    w = np.real(w)
    if side == "above":
        sel = np.flatnonzero(w > sigma)
        sel = sel[np.argsort(w[sel])]  # ascending: band 7, 8, 9, ...
    elif side == "below":
        sel = np.flatnonzero(w < sigma)
        sel = sel[np.argsort(w[sel])[::-1]]  # descending: band 6, 5, 4, ...
    else:
        raise ValueError(side)
    return w[sel], V[:, sel], mv_count[0]


def _block_krylov_near(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    ps: sb.PardisoHermitian2N,
    sigma: float,
    side: str,
    n_want: int = 5,
    p_block: int = 10,
    m_krylov: int = 4,
    rtol: float = 1e-10,
    max_restarts: int = 20,
    seed: int = 31,
) -> tuple[np.ndarray, np.ndarray, int]:
    """M-orthonormal block Krylov fallback (guaranteed to capture all copies of degenerate multiplets)."""
    N = K.shape[0]
    p = min(max(p_block, n_want + 4), N)
    m_eff = max(2, min(m_krylov, max(2, N // max(p, 1))))
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))
    n_rhs = 0

    def m_orth(Z, Qs, MQs):
        for _ in range(2):
            for Qb, MQb in zip(Qs, MQs):
                Z = Z - Qb @ (MQb.conj().T @ Z)
        MZ = M @ Z
        G = 0.5 * (Z.conj().T @ MZ + (Z.conj().T @ MZ).conj().T)
        g, U = sla.eigh(G)
        keep = g > 1e-12 * max(float(np.max(g)) if len(g) else 0.0, 1e-300)
        if not np.any(keep):
            return np.zeros((N, 0), dtype=np.complex128), np.zeros((N, 0), dtype=np.complex128)
        W = U[:, keep] / np.sqrt(g[keep])[None, :]
        return Z @ W, MZ @ W

    best_lam, best_V = np.zeros(0), np.zeros((N, 0), dtype=np.complex128)
    for _ in range(max_restarts):
        Qb, MQb = m_orth(X, [], [])
        Qs, MQs, Ys = [Qb], [MQb], []
        cur_MQ = MQb
        for _ in range(m_eff - 1):
            if cur_MQ.shape[1] == 0:
                break
            Y = ps.solve(cur_MQ)
            n_rhs += cur_MQ.shape[1]
            Ys.append(Y)
            Z, MZ = m_orth(Y, Qs, MQs)
            if Z.shape[1] == 0:
                break
            Qs.append(Z)
            MQs.append(MZ)
            cur_MQ = MZ
        # Solve only for the last block so we reuse Ys for the earlier blocks!
        Y_last = ps.solve(MQs[-1])
        n_rhs += MQs[-1].shape[1]
        Ys.append(Y_last)
        Q = np.hstack(Qs)
        MQ = np.hstack(MQs)
        YQ = np.hstack(Ys)
        S = 0.5 * (MQ.conj().T @ YQ + (MQ.conj().T @ YQ).conj().T)
        theta, U = sla.eigh(S)
        if side == "above":
            pos = np.flatnonzero(theta > 0.0)
            pos = pos[np.argsort(theta[pos])[::-1]]
            rem = np.setdiff1d(np.arange(len(theta)), pos)
            rem = rem[np.argsort(theta[rem])[::-1]]
            order = np.concatenate([pos, rem])[:p]
        else:
            neg = np.flatnonzero(theta < 0.0)
            neg = neg[np.argsort(theta[neg])]
            rem = np.setdiff1d(np.arange(len(theta)), neg)
            rem = rem[np.argsort(theta[rem])]
            order = np.concatenate([neg, rem])[:p]
        X = Q @ U[:, order]
        Vc, _ = m_orth(X[:, : min(n_want + 2, X.shape[1])], [], [])
        HK = 0.5 * (Vc.conj().T @ (K @ Vc) + (Vc.conj().T @ (K @ Vc)).conj().T)
        lc, Wc = sla.eigh(HK)
        Vc = Vc @ Wc
        sel = np.flatnonzero(lc > sigma) if side == "above" else np.flatnonzero(lc < sigma)
        sel = sel[np.argsort(lc[sel])] if side == "above" else sel[np.argsort(lc[sel])[::-1]]
        if len(sel) >= n_want:
            best_lam, best_V = np.real(lc[sel[:n_want]]), Vc[:, sel[:n_want]]
            res = compute_residuals(K, M, best_V, best_lam)
            if float(np.max(res["rel_res_K"][: min(3, n_want)])) <= rtol:
                break
    return best_lam, best_V, n_rhs


def solve_gap_edges_indexed(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nu: float,
    below_band: int,
    f_lo_hint: float,
    f_hi_hint: float,
    *,
    rtol: float = 1e-10,
    compute_parlett: bool = True,
    verify_brackets: bool = True,
    nev_side: int = 8,
    ps_reuse: sb.PardisoHermitian2N | None = None,
) -> dict[str, Any]:
    """Solve exact Sylvester-indexed bands `below_band` (lo) and `below_band + 1` (hi) with
    ARPACK shift-invert + inertia brackets + automatic block-Krylov fallback + exact M^{-1} Parlett radii.
    """
    t0 = time.perf_counter()
    ps = ps_reuse if ps_reuse is not None else sb.PardisoHermitian2N()
    own_ps = ps_reuse is None
    ct = sb.shear_wave_speed(nu)
    scale_lam = (2.0 * np.pi * ct) ** 2

    def factor_at_f(f_val: float) -> tuple[float, dict[str, Any]]:
        sig = sb.f_star_to_sigma(f_val, nu)
        st = ps.factor((K - sig * M).tocsr())
        return sig, st

    # 1. Verify gap midpoint shift has exact inertia == below_band
    f_mid = 0.5 * (f_lo_hint + f_hi_hint)
    sig_mid, st_mid = factor_at_f(f_mid)
    if st_mid["odd"] != 0 or st_mid["n_perturbed"] != 0 or st_mid["n_neg_complex"] != below_band:
        lo_b, hi_b = 0.01, max(f_hi_hint * 1.6, 1.2)
        found = False
        for _ in range(32):
            f_try = 0.5 * (lo_b + hi_b)
            sig_mid, st_mid = factor_at_f(f_try)
            if st_mid["odd"] == 0 and st_mid["n_perturbed"] == 0 and st_mid["n_neg_complex"] == below_band:
                f_mid = f_try
                found = True
                break
            if st_mid["n_neg_complex"] < below_band:
                lo_b = f_try
            else:
                hi_b = f_try
        if not found:
            if own_ps:
                ps.free()
            raise RuntimeError(f"Could not locate inertia=={below_band} gap shift; last={st_mid}")

    # 2. Targeted shift just above band `below_band`
    f_sh_lo = min(f_mid, max(f_lo_hint * 1.15, f_lo_hint + 0.015))
    sig_lo, st_lo = factor_at_f(f_sh_lo)
    for _ in range(12):
        if st_lo["odd"] == 0 and st_lo["n_perturbed"] == 0 and st_lo["n_neg_complex"] == below_band:
            break
        f_sh_lo = 0.5 * (f_sh_lo + f_mid)
        sig_lo, st_lo = factor_at_f(f_sh_lo)
    assert st_lo["n_neg_complex"] == below_band and st_lo["odd"] == 0 and st_lo["n_perturbed"] == 0

    t_lo0 = time.perf_counter()
    lam_lo_all, V_lo, mv_lo = _eigsh_near(K, M, ps, sig_lo, side="below", nev=nev_side, tol=1e-12, seed=12345)
    lo_method = "arpack_eigsh"
    if len(lam_lo_all) < 3:
        lam_lo_all, V_lo, mv_lo = _block_krylov_near(K, M, ps, sig_lo, side="below", n_want=4, rtol=rtol)
        lo_method = "block_krylov_fallback"
    t_lo = time.perf_counter() - t_lo0
    f_lo_all = sb.lam_to_f_star(lam_lo_all, nu)

    # 3. Targeted shift just below band `below_band + 1`
    f_sh_hi = max(f_mid, min(f_hi_hint * 0.94, f_hi_hint - 0.02))
    sig_hi, st_hi = factor_at_f(f_sh_hi)
    for _ in range(12):
        if st_hi["odd"] == 0 and st_hi["n_perturbed"] == 0 and st_hi["n_neg_complex"] == below_band:
            break
        f_sh_hi = 0.5 * (f_sh_hi + f_mid)
        sig_hi, st_hi = factor_at_f(f_sh_hi)
    assert st_hi["n_neg_complex"] == below_band and st_hi["odd"] == 0 and st_hi["n_perturbed"] == 0

    t_hi0 = time.perf_counter()
    lam_hi_all, V_hi, mv_hi = _eigsh_near(K, M, ps, sig_hi, side="above", nev=nev_side, tol=1e-12, seed=54321)
    hi_method = "arpack_eigsh"
    if len(lam_hi_all) < 3:
        lam_hi_all, V_hi, mv_hi = _block_krylov_near(K, M, ps, sig_hi, side="above", n_want=4, rtol=rtol)
        hi_method = "block_krylov_fallback"
    t_hi = time.perf_counter() - t_hi0
    f_hi_all = sb.lam_to_f_star(lam_hi_all, nu)

    # 4. Sylvester inertia brackets immediately below band 6 cluster and above band 7 cluster
    brackets = None
    indexing_verified = bool(
        st_lo["n_neg_complex"] == below_band
        and st_lo["odd"] == 0
        and st_lo["n_perturbed"] == 0
        and st_hi["n_neg_complex"] == below_band
        and st_hi["odd"] == 0
        and st_hi["n_perturbed"] == 0
    )

    if verify_brackets:
        # Check band 6 bracket
        f_band_lo = float(f_lo_all[0])
        mult_lo = int(np.sum(np.abs(f_lo_all - f_band_lo) <= 1e-4 * max(f_band_lo, 1e-3)))
        f_b6 = 0.5 * (float(f_lo_all[mult_lo - 1]) + float(f_lo_all[mult_lo])) if mult_lo < len(f_lo_all) else f_band_lo * 0.985
        _, st_b6 = factor_at_f(f_b6)
        exp_b6 = below_band - mult_lo
        if st_b6["n_neg_complex"] != exp_b6 or st_b6["odd"] != 0 or st_b6["n_perturbed"] != 0:
            # Fallback to block Krylov at sig_lo to resolve any missed degenerate copy
            _, _ = factor_at_f(f_sh_lo)
            lam_lo_all, V_lo, mv_lo2 = _block_krylov_near(K, M, ps, sig_lo, side="below", n_want=min(6, below_band), p_block=12, rtol=rtol)
            mv_lo += mv_lo2
            lo_method = "block_krylov_after_bracket_mismatch"
            f_lo_all = sb.lam_to_f_star(lam_lo_all, nu)
            f_band_lo = float(f_lo_all[0])
            mult_lo = int(np.sum(np.abs(f_lo_all - f_band_lo) <= 1e-4 * max(f_band_lo, 1e-3)))
            f_b6 = 0.5 * (float(f_lo_all[mult_lo - 1]) + float(f_lo_all[mult_lo])) if mult_lo < len(f_lo_all) else f_band_lo * 0.985
            _, st_b6 = factor_at_f(f_b6)
            exp_b6 = below_band - mult_lo

        f_ja6 = f_band_lo * (1.0 + 2e-4)
        if f_ja6 >= f_sh_lo:
            f_ja6, st_ja6 = f_sh_lo, st_lo
        else:
            _, st_ja6 = factor_at_f(f_ja6)

        # Check band 7 bracket
        f_band_hi = float(f_hi_all[0])
        mult_hi = int(np.sum(np.abs(f_hi_all - f_band_hi) <= 1e-4 * max(f_band_hi, 1e-3)))
        f_a7 = 0.5 * (float(f_hi_all[mult_hi - 1]) + float(f_hi_all[mult_hi])) if mult_hi < len(f_hi_all) else f_band_hi * 1.005
        _, st_a7 = factor_at_f(f_a7)
        exp_a7 = below_band + mult_hi
        if st_a7["n_neg_complex"] != exp_a7 or st_a7["odd"] != 0 or st_a7["n_perturbed"] != 0:
            _, _ = factor_at_f(f_sh_hi)
            lam_hi_all, V_hi, mv_hi2 = _block_krylov_near(K, M, ps, sig_hi, side="above", n_want=5, p_block=12, rtol=rtol)
            mv_hi += mv_hi2
            hi_method = "block_krylov_after_bracket_mismatch"
            f_hi_all = sb.lam_to_f_star(lam_hi_all, nu)
            f_band_hi = float(f_hi_all[0])
            mult_hi = int(np.sum(np.abs(f_hi_all - f_band_hi) <= 1e-4 * max(f_band_hi, 1e-3)))
            f_a7 = 0.5 * (float(f_hi_all[mult_hi - 1]) + float(f_hi_all[mult_hi])) if mult_hi < len(f_hi_all) else f_band_hi * 1.005
            _, st_a7 = factor_at_f(f_a7)
            exp_a7 = below_band + mult_hi

        f_jb7 = f_band_hi * (1.0 - 2e-4)
        if f_jb7 <= f_sh_hi:
            f_jb7, st_jb7 = f_sh_hi, st_hi
        else:
            _, st_jb7 = factor_at_f(f_jb7)

        brackets = {
            "just_below_band_lo": {"f_shift": float(f_b6), "n_neg": int(st_b6["n_neg_complex"]), "expected": int(exp_b6), "odd": int(st_b6["odd"]), "perturbed": int(st_b6["n_perturbed"])},
            "just_above_band_lo": {"f_shift": float(f_ja6), "n_neg": int(st_ja6["n_neg_complex"]), "expected": int(below_band), "odd": int(st_ja6["odd"]), "perturbed": int(st_ja6["n_perturbed"])},
            "just_below_band_hi": {"f_shift": float(f_jb7), "n_neg": int(st_jb7["n_neg_complex"]), "expected": int(below_band), "odd": int(st_jb7["odd"]), "perturbed": int(st_jb7["n_perturbed"])},
            "just_above_band_hi": {"f_shift": float(f_a7), "n_neg": int(st_a7["n_neg_complex"]), "expected": int(exp_a7), "odd": int(st_a7["odd"]), "perturbed": int(st_a7["n_perturbed"])},
        }
        indexing_verified &= bool(
            all(b["n_neg"] == b["expected"] and b["odd"] == 0 and b["perturbed"] == 0 for b in brackets.values())
        )
    else:
        f_band_lo = float(f_lo_all[0])
        f_band_hi = float(f_hi_all[0])
        mult_lo = int(np.sum(np.abs(f_lo_all - f_band_lo) <= 1e-4 * max(f_band_lo, 1e-3)))
        mult_hi = int(np.sum(np.abs(f_hi_all - f_band_hi) <= 1e-4 * max(f_band_hi, 1e-3)))

    if own_ps:
        ps.free()

    # Keep up to 4 modes on each side for clean residual reporting
    n_keep_lo = min(4, len(lam_lo_all))
    n_keep_hi = min(4, len(lam_hi_all))
    lam_lo_k, V_lo_k = lam_lo_all[:n_keep_lo], V_lo[:, :n_keep_lo]
    lam_hi_k, V_hi_k = lam_hi_all[:n_keep_hi], V_hi[:, :n_keep_hi]

    ps_M = None
    m_fac_s = None
    if compute_parlett:
        ps_M = sb.PardisoHermitian2N()
        m_st = ps_M.factor(M)
        m_fac_s = m_st["t_total_s"]

    r_lo = compute_residuals(K, M, V_lo_k, lam_lo_k, ps_M=ps_M)
    r_hi = compute_residuals(K, M, V_hi_k, lam_hi_k, ps_M=ps_M)
    if ps_M is not None:
        ps_M.free()

    def parlett_df(rho_lam: float, f_val: float) -> float:
        lam_v = scale_lam * (f_val**2)
        fl = np.sqrt(max(lam_v - rho_lam, 0.0)) / np.sqrt(scale_lam)
        fh = np.sqrt(lam_v + rho_lam) / np.sqrt(scale_lam)
        return float(max(f_val - fl, fh - f_val))

    return {
        "below_band": int(below_band),
        "f_band_lo": float(f_lo_all[0]),
        "lam_band_lo": float(lam_lo_k[0]),
        "f_band_hi": float(f_hi_all[0]),
        "lam_band_hi": float(lam_hi_k[0]),
        "bands_below_desc": [float(x) for x in f_lo_all[:n_keep_lo]],
        "bands_above_asc": [float(x) for x in f_hi_all[:n_keep_hi]],
        "mult_lo": int(mult_lo),
        "mult_hi": int(mult_hi),
        "residuals_lo": {
            "rel_res_K": [float(x) for x in r_lo["rel_res_K"]],
            "rel_res_sum": [float(x) for x in r_lo["rel_res_sum"]],
            "abs_res_over_M": [float(x) for x in r_lo["abs_res_over_M"]],
            "parlett_rho_M": [float(x) for x in r_lo["parlett_rho_M"]] if compute_parlett else None,
            "parlett_df_band_lo": parlett_df(float(r_lo["parlett_rho_M"][0]), float(f_lo_all[0])) if compute_parlett else None,
        },
        "residuals_hi": {
            "rel_res_K": [float(x) for x in r_hi["rel_res_K"]],
            "rel_res_sum": [float(x) for x in r_hi["rel_res_sum"]],
            "abs_res_over_M": [float(x) for x in r_hi["abs_res_over_M"]],
            "parlett_rho_M": [float(x) for x in r_hi["parlett_rho_M"]] if compute_parlett else None,
            "parlett_df_band_hi": parlett_df(float(r_hi["parlett_rho_M"][0]), float(f_hi_all[0])) if compute_parlett else None,
        },
        "inertia_brackets": brackets,
        "indexing_verified": bool(indexing_verified),
        "solver_stats": {
            "lo_method": lo_method,
            "hi_method": hi_method,
            "lo_mv": int(mv_lo),
            "hi_mv": int(mv_hi),
            "lo_s": round(t_lo, 4),
            "hi_s": round(t_hi, 4),
            "m_factor_s": m_fac_s,
            "total_s": round(time.perf_counter() - t0, 4),
        },
    }


def _self_test_against_t14() -> None:
    import json
    import box_mesh

    for m_bar, fn in [(2, "Q2_hex_mbar2_canonical.json"), (4, "Q2_hex_mbar4_canonical.json")]:
        t14 = json.loads((T14_DIR / "raw" / fn).read_text(encoding="utf-8"))
        mesh, _ = box_mesh.make_cube_bars_mesh(0.6191, 0.0657, m_bar, shift_mode="canonical")
        model = sb.SkfemBlochModel(mesh, element_kind="hex2", nu=0.3, intorder=5)
        ps = sb.PardisoHermitian2N()
        for label, k_pi in [("Gamma", [0, 0, 0]), ("R", [1, 1, 1])]:
            k = np.pi * np.asarray(k_pi, dtype=np.float64)
            K, M, _ = model.reduced_matrices(k)
            out = solve_gap_edges_indexed(
                K, M, 0.3, 6, 0.105, 0.565 if m_bar == 4 else 0.585, compute_parlett=True, verify_brackets=True, ps_reuse=ps
            )
            ref_f = t14["wave_results"][label]["f_star"]
            err_lo = abs(out["f_band_lo"] - ref_f[5])
            err_hi = abs(out["f_band_hi"] - ref_f[6])
            print(
                f"m_bar={m_bar} {label:5s}: idx_ok={out['indexing_verified']} ({out['solver_stats']['lo_method']}/{out['solver_stats']['hi_method']}) | "
                f"f6={out['f_band_lo']:.12f} (err={err_lo:.2e}, resK={out['residuals_lo']['rel_res_K'][0]:.2e}, df_P={out['residuals_lo']['parlett_df_band_lo']:.2e}) | "
                f"f7={out['f_band_hi']:.12f} (err={err_hi:.2e}, resK={out['residuals_hi']['rel_res_K'][0]:.2e}, df_P={out['residuals_hi']['parlett_df_band_hi']:.2e}) | "
                f"t={out['solver_stats']['total_s']:.2f}s"
            )
            assert out["indexing_verified"]
            assert err_lo <= 1e-12 and err_hi <= 1e-12
        ps.free()


if __name__ == "__main__":
    _self_test_against_t14()
