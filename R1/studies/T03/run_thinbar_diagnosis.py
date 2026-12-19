"""Task T03 Part E: Controlled voxel diagnosis on the historical thin-bar cell
(ho_cb_c0.6191_w0.0657_nu0.3: c=0.6191, w=0.0657, nu=0.3).

Strictly read-only import of parent repo `amm` (with sys.dont_write_bytecode = True).
Writes all outputs under work/tasks/T03/.

Controls executed:
  1. Resolutions n in {20, 30, 40, 60}, grid phases in {0.0, 0.25, 0.5}, edge-driving k points
     (Gamma, X, M, R + any additional competitor from amm 37-k screen or Q2 search).
  2. Default vs doubled subvoxel sampling at n = 40 (s=3 vs 6) and n = 60 (s=2 vs 4) [plus n=30 s=4 vs 8
     for a clean constant-nf=240 (30,40,60) sequence], recording full/partial/absent element counts,
     3x3 voxel transition matrices, bar-stub element transitions, density, and ndof.
  3. Ordinary (hex8) vs incompatible-mode (hex8i) full elements with IDENTICAL occupancy (cov, sub),
     IDENTICAL partial-element FCM matrices (asserted bit-identical), and IDENTICAL k.
  4. Exact Sylvester-indexed band 6 & band 7 tracking with tight residuals and exact M^{-1}-norm Parlett
     inclusion radii on every solve.
  5. Exact historical guard replay (amm.bloch.gap_convergence, safety=2, P_MAX=2, P_MIN=0.25, plus P_MAX=1)
     on every comparable 3-level sequence, saving raw, extrapolated, and guarded edges separately.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import pypardiso
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

T03_DIR = Path(__file__).resolve().parent
RAW_DIR = T03_DIR / "thinbar_raw"
WORK_DIR = T03_DIR.parent.parent
T01_DIR = WORK_DIR / "tasks" / "T01"
PARENT_REPO = Path(r"C:\AI\AgenticMetamaterials")
HIST_CERT_A = PARENT_REPO / "results" / "verification" / "v21_heldout" / "certs" / "ho_cb_c0.6191_w0.0657_nu0.3_A.json"
INP_FILE = PARENT_REPO / "results" / "verification" / "dolfinx" / "inputs" / "ho_cb_c0.6191_w0.0657_nu0.3.json"

for _p in (str(PARENT_REPO), str(T01_DIR), str(T03_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from amm import bloch as amm_bloch  # noqa: E402
from amm import fem as amm_fem  # noqa: E402
from amm import geometry as amm_geom  # noqa: E402
import skfem_bloch as sb  # noqa: E402
import q2_targeted_solver as qts  # noqa: E402


C_VAL = 0.6191
W_VAL = 0.0657
NU_VAL = 0.3
NB_VAL = 6
SPEC = {"family": "resonator", "kind": "cube_bars", "params": {"c": C_VAL, "w": W_VAL}}

BASE_KS = {
    "Gamma": np.pi * np.array([0.0, 0.0, 0.0], dtype=np.float64),
    "X": np.pi * np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "M": np.pi * np.array([1.0, 1.0, 0.0], dtype=np.float64),
    "R": np.pi * np.array([1.0, 1.0, 1.0], dtype=np.float64),
}


def voxelize_with_s(n: int, phase: float, s: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Call amm.geometry._fine_coverage and _finish with explicit subvoxel factor s."""
    nf = int(n * s)
    sub, s_ret = amm_geom._fine_coverage(
        SPEC["family"], SPEC["kind"], n, offset_voxels=0.0, nf=nf, shift=phase / n, **SPEC["params"]
    )
    assert int(s_ret) == int(s)
    cov, sub6, info = amm_geom._finish(sub, n)
    # Cross-check bit-identity against amm.geometry.design_cell when s == default
    if s == amm_geom.supersample(n):
        cov_ref, sub_ref, _ = amm_geom.design_cell(SPEC, n, phase=phase)
        assert np.array_equal(cov, cov_ref), f"cov mismatch vs design_cell at n={n}, phase={phase}"
        assert np.array_equal(sub6, sub_ref), f"sub mismatch vs design_cell at n={n}, phase={phase}"
    return cov, sub6, info


def classify_voxels(cov: np.ndarray, n: int, phase: float) -> dict[str, Any]:
    """Classify every voxel in the n^3 grid as absent (0), partial (1), or full (2),
    and partition the n^3 grid into mutually exclusive geometric regions using exact
    voxel-box overlap with the central c^3 core and the three w x w connector bars."""
    cls = np.zeros(cov.shape, dtype=np.int8)
    cls[(cov > 0.0) & (cov < 1.0 - 1e-12)] = 1
    cls[cov >= 1.0 - 1e-12] = 2

    # Voxel centers in physical coordinates (matching amm.geometry.grid(n, shift=phase/n))
    h = 1.0 / n
    pad = 0.5 * h + 1e-12
    X, Y, Z = (g - 0.5 for g in amm_geom.grid(n, shift=phase / n))
    ax, ay, az = np.abs(X), np.abs(Y), np.abs(Z)

    # Exact voxel-box [center - h/2, center + h/2]^3 overlap with core [-c/2, c/2]^3
    ov_core = (ax <= C_VAL / 2.0 + pad) & (ay <= C_VAL / 2.0 + pad) & (az <= C_VAL / 2.0 + pad)
    core_interior = (ax <= C_VAL / 2.0 - pad) & (ay <= C_VAL / 2.0 - pad) & (az <= C_VAL / 2.0 - pad)
    core_boundary = ov_core & (~core_interior)

    # Classify core-boundary voxels by how many axes lie in (c/2 - h/2, c/2 + h/2]:
    # 1 axis -> face, 2 axes -> edge, 3 axes -> corner
    near_cx = (ax > C_VAL / 2.0 - pad) & (ax <= C_VAL / 2.0 + pad)
    near_cy = (ay > C_VAL / 2.0 - pad) & (ay <= C_VAL / 2.0 + pad)
    near_cz = (az > C_VAL / 2.0 - pad) & (az <= C_VAL / 2.0 + pad)
    n_near_c = near_cx.astype(np.int8) + near_cy.astype(np.int8) + near_cz.astype(np.int8)

    # Exact voxel-box overlap with any of the three connector bar stubs outside the core
    ov_bar_x = (ay <= W_VAL / 2.0 + pad) & (az <= W_VAL / 2.0 + pad) & (ax >= C_VAL / 2.0 - pad)
    ov_bar_y = (ax <= W_VAL / 2.0 + pad) & (az <= W_VAL / 2.0 + pad) & (ay >= C_VAL / 2.0 - pad)
    ov_bar_z = (ax <= W_VAL / 2.0 + pad) & (ay <= W_VAL / 2.0 + pad) & (az >= C_VAL / 2.0 - pad)
    bar_stub_including_junction = ov_bar_x | ov_bar_y | ov_bar_z

    # Mutually exclusive partition of the entire n^3 grid:
    #   core_interior + core_bar_junction + core_boundary_only + bar_stub_only + exterior_void = all voxels
    core_bar_junction = core_boundary & bar_stub_including_junction
    core_boundary_only = core_boundary & (~bar_stub_including_junction)
    core_face_only = core_boundary_only & (n_near_c == 1)
    core_edge_only = core_boundary_only & (n_near_c == 2)
    core_corner_only = core_boundary_only & (n_near_c == 3)
    bar_stub_only = bar_stub_including_junction & (~ov_core)
    exterior_void = (~ov_core) & (~bar_stub_including_junction)

    part_sum = (
        core_interior.astype(np.int8)
        + core_bar_junction.astype(np.int8)
        + core_boundary_only.astype(np.int8)
        + bar_stub_only.astype(np.int8)
        + exterior_void.astype(np.int8)
    )
    assert np.all(part_sum == 1), "Geometric voxel partition is not mutually exclusive and exhaustive!"
    assert int(np.sum((cls > 0) & exterior_void)) == 0, "Unexpected active voxel in exterior_void!"

    def counts(mask_sub: np.ndarray | None = None) -> dict[str, int]:
        arr = cls if mask_sub is None else cls[mask_sub]
        return {
            "n_absent": int(np.sum(arr == 0)),
            "n_partial": int(np.sum(arr == 1)),
            "n_full": int(np.sum(arr == 2)),
            "n_active": int(np.sum(arr > 0)),
            "n_total": int(arr.size),
        }

    # Count full & partial voxels across a bar cross-section (midpoint of x-stub where |x| is maximal near 0.5)
    x1d = ((np.arange(n) + 0.5) / n + phase / n) % 1.0 - 0.5
    ix_mid_stub = int(np.argmax(np.abs(x1d)))
    slice_cls = cls[ix_mid_stub, :, :]
    bar_xsec_counts = {
        "slice_x_coord": float(x1d[ix_mid_stub] + 0.5),
        "n_full_in_bar_xsec": int(np.sum(slice_cls == 2)),
        "n_partial_in_bar_xsec": int(np.sum(slice_cls == 1)),
        "n_active_in_bar_xsec": int(np.sum(slice_cls > 0)),
        "cov_sum_in_bar_xsec": float(cov[ix_mid_stub, :, :].sum()),
        "eff_width_voxels_sqrt_area": float(np.sqrt(cov[ix_mid_stub, :, :].sum())),
    }

    region_masks = {
        "core_interior": core_interior,
        "core_bar_junction": core_bar_junction,
        "core_boundary_only": core_boundary_only,
        "core_face_only": core_face_only,
        "core_edge_only": core_edge_only,
        "core_corner_only": core_corner_only,
        "bar_stub_only": bar_stub_only,
        "bar_stub_including_junction": bar_stub_including_junction,
        "exterior_void": exterior_void,
    }

    return {
        "cls_array": cls,
        "region_masks": region_masks,
        "whole_cell": counts(None),
        "core_interior": counts(core_interior),
        "core_bar_junction": counts(core_bar_junction),
        "core_boundary_only": counts(core_boundary_only),
        "core_face_only": counts(core_face_only),
        "core_edge_only": counts(core_edge_only),
        "core_corner_only": counts(core_corner_only),
        "bar_stub_only": counts(bar_stub_only),
        "bar_stub_including_junction": counts(bar_stub_including_junction),
        "exterior_void": counts(exterior_void),
        "bar_xsec_mid_stub": bar_xsec_counts,
        "density": float(cov.mean()),
    }


def transition_matrix(cls_a: np.ndarray, cls_b: np.ndarray, cov_a: np.ndarray, cov_b: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    a = cls_a if mask is None else cls_a[mask]
    b = cls_b if mask is None else cls_b[mask]
    ca = cov_a if mask is None else cov_a[mask]
    cb = cov_b if mask is None else cov_b[mask]
    names = ["absent", "partial", "full"]
    mat = {}
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            mat[f"{ni}_to_{nj}"] = int(np.sum((a == i) & (b == j)))
    return {
        "transitions": mat,
        "n_reclassified": int(np.sum(a != b)),
        "max_abs_cov_diff": float(np.max(np.abs(cb - ca))),
        "mean_abs_cov_diff": float(np.mean(np.abs(cb - ca))),
        "delta_density": float(cb.mean() - ca.mean()),
    }


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _matrix_is_real(A: sp.csr_matrix, tol: float = 1e-13) -> bool:
    if not np.iscomplexobj(A.data):
        return True
    if A.nnz == 0:
        return True
    max_im = float(np.max(np.abs(A.data.imag)))
    max_re = float(np.max(np.abs(A.data.real)))
    return max_im <= tol * max(max_re, 1.0)


def _real_upper_csr(A: sp.csr_matrix) -> sp.csr_matrix:
    Ar = A.real.tocsr()
    Ar = (0.5 * (Ar + Ar.T)).tocsr()
    A_up = sp.triu(Ar, format="csr")
    diag_zero = sp.diags(np.zeros(Ar.shape[0], dtype=np.float64), format="csr")
    A_up = (A_up + diag_zero).tocsr()
    A_up.sort_indices()
    return A_up


class PardisoRealSym:
    """Direct factorization & multi-RHS solve for real symmetric N x N via MKL PARDISO mtype=-2 (or SPD mtype=2)."""

    def __init__(self, mtype: int = -2):
        self.mtype = int(mtype)
        self.solver = pypardiso.PyPardisoSolver(mtype=self.mtype)
        self.solver.set_statistical_info_off()
        self._A_up: sp.csr_matrix | None = None
        self._N: int = 0
        self._pattern: tuple[np.ndarray, np.ndarray] | None = None

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        A_up = _real_upper_csr(A)
        same_pat = (
            self._pattern is not None
            and len(self._pattern[0]) == len(A_up.indptr)
            and len(self._pattern[1]) == len(A_up.indices)
            and np.array_equal(self._pattern[0], A_up.indptr)
            and np.array_equal(self._pattern[1], A_up.indices)
        )
        dummy = np.zeros(self._N, dtype=np.float64)
        t_sym = 0.0
        if not same_pat:
            ts = time.perf_counter()
            self.solver.set_phase(11)
            self.solver._call_pardiso(A_up, dummy)
            t_sym = time.perf_counter() - ts
            self._pattern = (A_up.indptr.copy(), A_up.indices.copy())
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(A_up, dummy)
        t_num = time.perf_counter() - tn
        self._A_up = A_up

        n_pos = int(self.solver.get_iparm(22)) if self.mtype == -2 else self._N
        n_neg = int(self.solver.get_iparm(23)) if self.mtype == -2 else 0
        n_pert = int(self.solver.get_iparm(14))
        return {
            "n_real": self._N,
            "nnz_upper": int(A_up.nnz),
            "n_pos_complex": n_pos,
            "n_neg_complex": n_neg,
            "odd": 0,
            "n_perturbed": n_pert,
            "t_symbolic_s": round(t_sym, 4),
            "t_numeric_s": round(t_num, 4),
            "t_total_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        assert self._A_up is not None
        B_arr = np.asarray(B, dtype=np.float64)
        if B_arr.ndim == 1:
            self.solver.set_phase(33)
            return np.asarray(self.solver._call_pardiso(self._A_up, B_arr), dtype=np.float64).ravel()
        rhs = np.asfortranarray(B_arr, dtype=np.float64)
        self.solver.set_phase(33)
        return np.asarray(self.solver._call_pardiso(self._A_up, rhs), dtype=np.float64)

    def free(self) -> None:
        self.solver.free_memory(everything=True)
        self._A_up = None
        self._pattern = None


def _eigsh_near_real(
    K_r: sp.csr_matrix,
    M_r: sp.csr_matrix,
    ps: PardisoRealSym,
    sigma: float,
    side: str,
    nev: int = 8,
    tol: float = 1e-12,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray, int]:
    N = K_r.shape[0]
    mv_count = [0]

    def mv(x: np.ndarray) -> np.ndarray:
        mv_count[0] += 1
        return ps.solve(x)

    op = LinearOperator((N, N), matvec=mv, dtype=np.float64)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(N)
    k_req = min(nev, N - 2)
    ncv = min(max(3 * k_req, 24), N - 1)
    w, V = eigsh(K_r, k=k_req, M=M_r, sigma=sigma, OPinv=op, which="LM", tol=tol, v0=v0, ncv=ncv)
    w = np.real(w)
    if side == "above":
        sel = np.flatnonzero(w > sigma)
        sel = sel[np.argsort(w[sel])]
    elif side == "below":
        sel = np.flatnonzero(w < sigma)
        sel = sel[np.argsort(w[sel])[::-1]]
    else:
        raise ValueError(side)
    return w[sel], V[:, sel], mv_count[0]


def _block_krylov_near_real(
    K_r: sp.csr_matrix,
    M_r: sp.csr_matrix,
    ps: PardisoRealSym,
    sigma: float,
    side: str,
    n_want: int = 5,
    p_block: int = 10,
    m_krylov: int = 4,
    rtol: float = 1e-10,
    max_restarts: int = 20,
    seed: int = 31,
) -> tuple[np.ndarray, np.ndarray, int]:
    N = K_r.shape[0]
    p = min(max(p_block, n_want + 4), N)
    m_eff = max(2, min(m_krylov, max(2, N // max(p, 1))))
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, p))
    n_rhs = 0

    def m_orth(Z, Qs, MQs):
        for _ in range(2):
            for Qb, MQb in zip(Qs, MQs):
                Z = Z - Qb @ (MQb.T @ Z)
        MZ = M_r @ Z
        G = 0.5 * (Z.T @ MZ + (Z.T @ MZ).T)
        g, U = sla.eigh(G)
        keep = g > 1e-12 * max(float(np.max(g)) if len(g) else 0.0, 1e-300)
        if not np.any(keep):
            return np.zeros((N, 0), dtype=np.float64), np.zeros((N, 0), dtype=np.float64)
        W = U[:, keep] / np.sqrt(g[keep])[None, :]
        return Z @ W, MZ @ W

    best_lam, best_V = np.zeros(0), np.zeros((N, 0), dtype=np.float64)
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
        Y_last = ps.solve(MQs[-1])
        n_rhs += MQs[-1].shape[1]
        Ys.append(Y_last)
        Q = np.hstack(Qs)
        MQ = np.hstack(MQs)
        YQ = np.hstack(Ys)
        S = 0.5 * (MQ.T @ YQ + (MQ.T @ YQ).T)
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
        HK = 0.5 * (Vc.T @ (K_r @ Vc) + (Vc.T @ (K_r @ Vc)).T)
        lc, Wc = sla.eigh(HK)
        Vc = Vc @ Wc
        sel = np.flatnonzero(lc > sigma) if side == "above" else np.flatnonzero(lc < sigma)
        sel = sel[np.argsort(lc[sel])] if side == "above" else sel[np.argsort(lc[sel])[::-1]]
        if len(sel) >= n_want:
            best_lam, best_V = np.real(lc[sel[:n_want]]), Vc[:, sel[:n_want]]
            res = qts.compute_residuals(K_r, M_r, best_V, best_lam)
            if float(np.max(res["rel_res_K"][: min(3, n_want)])) <= rtol:
                break
    return best_lam, best_V, n_rhs


def solve_gap_edges_indexed_real(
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
    ps_reuse: PardisoRealSym | None = None,
    ps_M_reuse: PardisoRealSym | None = None,
) -> dict[str, Any]:
    """Exact real-symmetric N x N specialization of qts.solve_gap_edges_indexed for time-reversal
    invariant wave vectors (Gamma, X, M, R where K, M are real symmetric to machine precision).
    Computes residuals against the exact assembled (K, M) and exact M^{-1}-norm Parlett radii.
    """
    t0 = time.perf_counter()
    assert _matrix_is_real(K) and _matrix_is_real(M), "solve_gap_edges_indexed_real called on complex matrices"
    K_r = (0.5 * (K.real + K.real.T)).tocsr()
    M_r = (0.5 * (M.real + M.real.T)).tocsr()
    K_r.sort_indices()
    M_r.sort_indices()

    ps = ps_reuse if ps_reuse is not None else PardisoRealSym(mtype=-2)
    own_ps = ps_reuse is None
    ct = sb.shear_wave_speed(nu)
    scale_lam = (2.0 * np.pi * ct) ** 2

    def factor_at_f(f_val: float) -> tuple[float, dict[str, Any]]:
        sig = sb.f_star_to_sigma(f_val, nu)
        st = ps.factor((K_r - sig * M_r).tocsr())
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
    lam_lo_all, V_lo, mv_lo = _eigsh_near_real(K_r, M_r, ps, sig_lo, side="below", nev=nev_side, tol=1e-12, seed=12345)
    lo_method = "arpack_eigsh_real"
    if len(lam_lo_all) < 3:
        lam_lo_all, V_lo, mv_lo = _block_krylov_near_real(K_r, M_r, ps, sig_lo, side="below", n_want=4, rtol=rtol)
        lo_method = "block_krylov_fallback_real"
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
    lam_hi_all, V_hi, mv_hi = _eigsh_near_real(K_r, M_r, ps, sig_hi, side="above", nev=nev_side, tol=1e-12, seed=54321)
    hi_method = "arpack_eigsh_real"
    if len(lam_hi_all) < 3:
        lam_hi_all, V_hi, mv_hi = _block_krylov_near_real(K_r, M_r, ps, sig_hi, side="above", n_want=4, rtol=rtol)
        hi_method = "block_krylov_fallback_real"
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
        f_band_lo = float(f_lo_all[0])
        mult_lo = int(np.sum(np.abs(f_lo_all - f_band_lo) <= 1e-4 * max(f_band_lo, 1e-3)))
        f_b6 = 0.5 * (float(f_lo_all[mult_lo - 1]) + float(f_lo_all[mult_lo])) if mult_lo < len(f_lo_all) else f_band_lo * 0.985
        _, st_b6 = factor_at_f(f_b6)
        exp_b6 = below_band - mult_lo
        if st_b6["n_neg_complex"] != exp_b6 or st_b6["odd"] != 0 or st_b6["n_perturbed"] != 0:
            _, _ = factor_at_f(f_sh_lo)
            lam_lo_all, V_lo, mv_lo2 = _block_krylov_near_real(K_r, M_r, ps, sig_lo, side="below", n_want=min(6, below_band), p_block=12, rtol=rtol)
            mv_lo += mv_lo2
            lo_method = "block_krylov_after_bracket_mismatch_real"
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

        f_band_hi = float(f_hi_all[0])
        mult_hi = int(np.sum(np.abs(f_hi_all - f_band_hi) <= 1e-4 * max(f_band_hi, 1e-3)))
        f_a7 = 0.5 * (float(f_hi_all[mult_hi - 1]) + float(f_hi_all[mult_hi])) if mult_hi < len(f_hi_all) else f_band_hi * 1.005
        _, st_a7 = factor_at_f(f_a7)
        exp_a7 = below_band + mult_hi
        if st_a7["n_neg_complex"] != exp_a7 or st_a7["odd"] != 0 or st_a7["n_perturbed"] != 0:
            _, _ = factor_at_f(f_sh_hi)
            lam_hi_all, V_hi, mv_hi2 = _block_krylov_near_real(K_r, M_r, ps, sig_hi, side="above", n_want=5, p_block=12, rtol=rtol)
            mv_hi += mv_hi2
            hi_method = "block_krylov_after_bracket_mismatch_real"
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

    n_keep_lo = min(4, len(lam_lo_all))
    n_keep_hi = min(4, len(lam_hi_all))
    lam_lo_k, V_lo_k = lam_lo_all[:n_keep_lo], V_lo[:, :n_keep_lo]
    lam_hi_k, V_hi_k = lam_hi_all[:n_keep_hi], V_hi[:, :n_keep_hi]

    # Evaluate residuals directly against the EXACT assembled (K, M) and exact real SPD M^{-1}
    ps_M = ps_M_reuse
    own_ps_M = False
    m_fac_s = 0.0 if ps_M_reuse is not None else None
    if compute_parlett and ps_M is None:
        ps_M = PardisoRealSym(mtype=2)
        m_st = ps_M.factor(M_r)
        assert m_st["n_perturbed"] == 0, f"M SPD factor perturbed: {m_st}"
        m_fac_s = m_st["t_total_s"]
        own_ps_M = True

    def _res_with_exact_K_M(V_real: np.ndarray, lam_vec: np.ndarray) -> dict[str, np.ndarray]:
        KV = K @ V_real
        MV = M @ V_real
        R = KV - MV * lam_vec[None, :]
        nR = np.linalg.norm(R, axis=0)
        nKV = np.linalg.norm(KV, axis=0)
        nMV = np.linalg.norm(MV, axis=0)
        out_r = {
            "rel_res_K": nR / np.maximum(nKV, 1e-300),
            "rel_res_sum": nR / np.maximum(nKV + np.abs(lam_vec) * nMV, 1e-300),
            "abs_res_over_M": nR / np.maximum(nMV, 1e-300),
        }
        if ps_M is not None:
            # Solve M Z = R (real part + negligible imag part)
            Zr = ps_M.solve(R.real)
            if Zr.ndim == 1:
                Zr = Zr[:, None]
            if np.iscomplexobj(R) and float(np.max(np.abs(R.imag))) > 0.0:
                Zi = ps_M.solve(R.imag)
                if Zi.ndim == 1:
                    Zi = Zi[:, None]
                Z = Zr + 1j * Zi
            else:
                Z = Zr
            vMv = np.real(np.sum(V_real.conj() * MV, axis=0))
            rMinvr = np.real(np.sum(R.conj() * Z, axis=0))
            out_r["parlett_rho_M"] = np.sqrt(np.clip(rMinvr, 0.0, None)) / np.sqrt(np.maximum(vMv, 1e-300))
        return out_r

    r_lo = _res_with_exact_K_M(V_lo_k, lam_lo_k)
    r_hi = _res_with_exact_K_M(V_hi_k, lam_hi_k)
    if own_ps_M and ps_M is not None:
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


def solve_gap_edges_indexed_auto(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nu: float,
    below_band: int,
    f_lo_hint: float,
    f_hi_hint: float,
    *,
    compute_parlett: bool = True,
    verify_brackets: bool = True,
    nev_side: int = 8,
    ps_real: PardisoRealSym | None = None,
    ps_cplx: sb.PardisoHermitian2N | None = None,
    ps_M_real: PardisoRealSym | None = None,
) -> dict[str, Any]:
    if _matrix_is_real(K) and _matrix_is_real(M):
        return solve_gap_edges_indexed_real(
            K,
            M,
            nu,
            below_band,
            f_lo_hint,
            f_hi_hint,
            compute_parlett=compute_parlett,
            verify_brackets=verify_brackets,
            nev_side=nev_side,
            ps_reuse=ps_real,
            ps_M_reuse=ps_M_real,
        )
    return qts.solve_gap_edges_indexed(
        K,
        M,
        nu,
        below_band,
        f_lo_hint,
        f_hi_hint,
        compute_parlett=compute_parlett,
        verify_brackets=verify_brackets,
        nev_side=nev_side,
        ps_reuse=ps_cplx,
    )


def solve_voxel_mesh_at_ks(
    mesh: amm_fem.CellMesh,
    ks_dict: dict[str, np.ndarray],
    f_lo_hint: float,
    f_hi_hint: float,
    *,
    compute_parlett: bool = True,
    ps_M_cache: dict[str, PardisoRealSym] | None = None,
) -> dict[str, Any]:
    ps_real = PardisoRealSym(mtype=-2)
    ps_cplx: sb.PardisoHermitian2N | None = None
    out = {}
    for kname, kvec in ks_dict.items():
        K_raw = mesh.assemble("K", kvec).tocsr()
        M_raw = mesh.assemble("M", kvec).tocsr()
        K = (0.5 * (K_raw + K_raw.conj().T)).tocsr()
        M = (0.5 * (M_raw + M_raw.conj().T)).tocsr()
        K.sort_indices()
        M.sort_indices()
        is_r = _matrix_is_real(K) and _matrix_is_real(M)
        ps_M_use = None
        if compute_parlett and is_r and ps_M_cache is not None:
            if kname not in ps_M_cache:
                pm = PardisoRealSym(mtype=2)
                st_m = pm.factor(M)
                assert st_m["n_perturbed"] == 0, f"M SPD factor perturbed at k={kname}: {st_m}"
                ps_M_cache[kname] = pm
            ps_M_use = ps_M_cache[kname]
        if not is_r and ps_cplx is None:
            ps_cplx = sb.PardisoHermitian2N()
        res = solve_gap_edges_indexed_auto(
            K,
            M,
            NU_VAL,
            NB_VAL,
            f_lo_hint,
            f_hi_hint,
            compute_parlett=compute_parlett,
            verify_brackets=True,
            nev_side=8,
            ps_real=ps_real,
            ps_cplx=ps_cplx,
            ps_M_real=ps_M_use,
        )
        assert res["indexing_verified"], f"Voxel indexing failed at n={mesh.n}, k={kname}: {res['inertia_brackets']}"
        out[kname] = {
            "k": [float(x) for x in kvec],
            "k_over_pi": [float(x / np.pi) for x in kvec],
            **res,
        }
    ps_real.free()
    if ps_cplx is not None:
        ps_cplx.free()
    return out


def screen_all_37_amm_ks(n: int, phase: float = 0.0) -> dict[str, Any]:
    """Screen all 37 historical amm k-points at (n, phase=0, hex8i, default s) to confirm which k drive bands 6 & 7."""
    inp = json.loads(INP_FILE.read_text(encoding="utf-8"))
    ks37 = [np.asarray(k, dtype=np.float64) for k in (inp["ks"]["path"] + inp["ks"]["interior"] + inp["ks"]["adversarial"])]
    assert len(ks37) == 37
    s_def = amm_geom.supersample(n)
    cov, sub6, _ = voxelize_with_s(n, phase, s_def)
    mesh = amm_fem.build_mesh(cov, sub=sub6, nu=NU_VAL, element="hex8i")
    ps_real = PardisoRealSym(mtype=-2)
    ps = sb.PardisoHermitian2N()

    # First evaluate Gamma, X, M, R using exact real-symmetric N x N solver
    base_res = {}
    for nm, kv in BASE_KS.items():
        K = (0.5 * (mesh.assemble("K", kv) + mesh.assemble("K", kv).conj().T)).tocsr()
        M = (0.5 * (mesh.assemble("M", kv) + mesh.assemble("M", kv).conj().T)).tocsr()
        base_res[nm] = solve_gap_edges_indexed_auto(
            K, M, NU_VAL, NB_VAL, 0.11, 0.65, compute_parlett=False, verify_brackets=True, ps_real=ps_real, ps_cplx=ps
        )

    best_lo = max(r["f_band_lo"] for r in base_res.values())
    best_lo_k = max(base_res.items(), key=lambda kv: kv[1]["f_band_lo"])[0]
    best_hi = min(r["f_band_hi"] for r in base_res.values())
    best_hi_k = min(base_res.items(), key=lambda kv: kv[1]["f_band_hi"])[0]

    extra_beats = []
    for idx, kv in enumerate(ks37):
        if any(np.allclose(kv, bk, atol=1e-7) for bk in BASE_KS.values()):
            continue
        K = (0.5 * (mesh.assemble("K", kv) + mesh.assemble("K", kv).conj().T)).tocsr()
        M = (0.5 * (mesh.assemble("M", kv) + mesh.assemble("M", kv).conj().T)).tocsr()
        sig_lo = sb.f_star_to_sigma(best_lo * (1.0 + 1e-6), NU_VAL)
        sig_hi = sb.f_star_to_sigma(best_hi * (1.0 - 1e-6), NU_VAL)
        if _matrix_is_real(K) and _matrix_is_real(M):
            st_lo = ps_real.factor((K - sig_lo * M).tocsr())
            st_hi = ps_real.factor((K - sig_hi * M).tocsr())
        else:
            st_lo = ps.factor((K - sig_lo * M).tocsr())
            st_hi = ps.factor((K - sig_hi * M).tocsr())
        assert st_lo["odd"] == 0 and st_lo["n_perturbed"] == 0 and st_hi["odd"] == 0 and st_hi["n_perturbed"] == 0
        if st_lo["n_neg_complex"] < NB_VAL or st_hi["n_neg_complex"] > NB_VAL:
            r = solve_gap_edges_indexed_auto(
                K, M, NU_VAL, NB_VAL, best_lo, best_hi, compute_parlett=False, verify_brackets=True, ps_real=ps_real, ps_cplx=ps
            )
            extra_beats.append({"idx_37": idx, "k": kv.tolist(), "k_over_pi": (kv / np.pi).tolist(), "f6": r["f_band_lo"], "f7": r["f_band_hi"]})
            if r["f_band_lo"] > best_lo:
                best_lo, best_lo_k = r["f_band_lo"], f"amm37[{idx}]"
            if r["f_band_hi"] < best_hi:
                best_hi, best_hi_k = r["f_band_hi"], f"amm37[{idx}]"
    ps_real.free()
    ps.free()
    return {
        "n": n,
        "phase": phase,
        "n_k_screened": len(ks37),
        "base_f6": {k: v["f_band_lo"] for k, v in base_res.items()},
        "base_f7": {k: v["f_band_hi"] for k, v in base_res.items()},
        "best_lo": best_lo,
        "best_lo_k": best_lo_k,
        "best_hi": best_hi,
        "best_hi_k": best_hi_k,
        "non_vertex_beats": extra_beats,
    }


def crosscheck_real_vs_complex2n(n: int = 40, phase: float = 0.0) -> dict[str, Any]:
    """Verify exact equivalence between real-symmetric N x N PARDISO and complex-Hermitian 2N PARDISO
    on Gamma, X, M, R at n=40, phase=0, default s, hex8i."""
    s_def = amm_geom.supersample(n)
    cov, sub6, _ = voxelize_with_s(n, phase, s_def)
    mesh = amm_fem.build_mesh(cov, sub=sub6, nu=NU_VAL, element="hex8i")
    ps_r = PardisoRealSym(mtype=-2)
    ps_c = sb.PardisoHermitian2N()
    per_k = {}
    max_df_lo = 0.0
    max_df_hi = 0.0
    for nm, kv in BASE_KS.items():
        K = (0.5 * (mesh.assemble("K", kv) + mesh.assemble("K", kv).conj().T)).tocsr()
        M = (0.5 * (mesh.assemble("M", kv) + mesh.assemble("M", kv).conj().T)).tocsr()
        K.sort_indices()
        M.sort_indices()
        rr = solve_gap_edges_indexed_real(K, M, NU_VAL, NB_VAL, 0.11, 0.61, compute_parlett=True, verify_brackets=True, ps_reuse=ps_r)
        rc = qts.solve_gap_edges_indexed(K, M, NU_VAL, NB_VAL, 0.11, 0.61, compute_parlett=True, verify_brackets=True, ps_reuse=ps_c)
        dlo = abs(rr["f_band_lo"] - rc["f_band_lo"])
        dhi = abs(rr["f_band_hi"] - rc["f_band_hi"])
        max_df_lo = max(max_df_lo, dlo)
        max_df_hi = max(max_df_hi, dhi)
        assert dlo <= 1e-12 and dhi <= 1e-12, f"Real vs 2N mismatch at {nm}: dlo={dlo}, dhi={dhi}"
        assert rr["indexing_verified"] and rc["indexing_verified"]
        assert rr["mult_lo"] == rc["mult_lo"] and rr["mult_hi"] == rc["mult_hi"]
        per_k[nm] = {
            "f_lo_real": rr["f_band_lo"],
            "f_lo_cplx2n": rc["f_band_lo"],
            "abs_diff_lo": dlo,
            "f_hi_real": rr["f_band_hi"],
            "f_hi_cplx2n": rc["f_band_hi"],
            "abs_diff_hi": dhi,
            "parlett_df_lo_real": rr["residuals_lo"]["parlett_df_band_lo"],
            "parlett_df_lo_cplx2n": rc["residuals_lo"]["parlett_df_band_lo"],
            "parlett_df_hi_real": rr["residuals_hi"]["parlett_df_band_hi"],
            "parlett_df_hi_cplx2n": rc["residuals_hi"]["parlett_df_band_hi"],
            "time_real_s": rr["solver_stats"]["total_s"],
            "time_cplx2n_s": rc["solver_stats"]["total_s"],
        }
    ps_r.free()
    ps_c.free()
    return {
        "n": n,
        "phase": phase,
        "s": s_def,
        "element": "hex8i",
        "max_abs_diff_f_lo": max_df_lo,
        "max_abs_diff_f_hi": max_df_hi,
        "passed_1e_12": bool(max_df_lo <= 1e-12 and max_df_hi <= 1e-12),
        "per_k": per_k,
    }


def replay_guard_with_pmax(
    edges: dict[int, tuple[float, float]],
    phase_edges: list[tuple[float, float]] | None,
    f_lo_claim: float,
    f_hi_claim: float,
    p_max: float = 2.0,
    safety: float = 2.0,
) -> dict[str, Any]:
    """Replay exact amm.bloch.gap_convergence (optionally overriding P_MAX temporarily in local computation)."""
    if p_max == amm_bloch.P_MAX and safety == amm_bloch.CONVERGENCE_SAFETY:
        return amm_bloch.gap_convergence(edges, f_lo_claim, f_hi_claim, safety=safety, phase_edges=phase_edges)
    # Local exact replica of amm.bloch._edge_guard with custom p_max (never mutating amm module state)
    items = sorted(edges.items())[-3:]
    ns = [n for n, _ in items]
    h = [1.0 / n for n in ns]
    ph_lo = [e[0] for e in phase_edges] if phase_edges else []
    ph_hi = [e[1] for e in phase_edges] if phase_edges else []

    def _eg(f, ph, side):
        d12, d23 = f[1] - f[0], f[2] - f[1]
        P = max(ph) - min(ph) if ph else 0.0
        noise = P > 0 and abs(d12) <= safety * P and abs(d23) <= safety * P
        toward = d12 * d23 > 0 and (d23 > 0 if side == "lo" else d23 < 0)
        p = amm_bloch._order(h, f)
        if p is not None:
            pu = min(p, p_max)
            r = h[2] ** pu / (h[1] ** pu - h[2] ** pu)
            ext, err = f[2] + d23 * r, abs(d23) * r
        elif noise and not toward:
            ext, err = f[2], P
        elif noise:
            return None, dict(p=None, phase_spread=P, drift_toward_claim=True, reason="monotone drift toward the claim without an admissible convergence order")
        else:
            return None, dict(p=None, phase_spread=P, reason="edge sequence neither convergent nor within phase noise")
        sgn = 1 if side == "lo" else -1
        cands = list(f) + list(ph) + [ext + sgn * safety * err]
        safe = max(cands) if side == "lo" else min(cands)
        return float(safe), dict(p=p, p_used=min(p, p_max) if p else None, extrapolated=float(ext), remaining=float(err), phase_spread=float(P), noise=bool(noise), drift_toward_claim=bool(toward))

    lo_s, lo_i = _eg([e[0] for _, e in items], ph_lo, "lo")
    hi_s, hi_i = _eg([e[1] for _, e in items], ph_hi, "hi")
    ok = lo_s is not None and hi_s is not None and lo_s < hi_s and f_lo_claim >= lo_s and f_hi_claim <= hi_s
    return dict(
        edges={int(n): [float(lo), float(hi)] for n, (lo, hi) in edges.items()},
        mode="three-resolution",
        lower_edge=lo_i,
        upper_edge=hi_i,
        phase_edges=[[float(a), float(b)] for a, b in phase_edges] if phase_edges else None,
        safe_interval=[lo_s, hi_s],
        safety=safety,
        p_max=p_max,
        passed=bool(ok),
    )


def main() -> None:
    t_all0 = time.perf_counter()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    hist_cert = json.loads(HIST_CERT_A.read_text(encoding="utf-8"))
    f_lo_claim = float(hist_cert["targets"]["gap"]["f_lo"])
    f_hi_claim = float(hist_cert["targets"]["gap"]["f_hi"])
    hist_bloch = hist_cert["blocks"]["bloch"]

    # 0. Real-symmetric N x N vs Complex-Hermitian 2N solver equivalence cross-check at n=40
    xc_path = RAW_DIR / "crosscheck_n40.json"
    if xc_path.exists():
        xc = json.loads(xc_path.read_text(encoding="utf-8"))
        print(
            f"=== Loaded real-vs-2N cross-check: max|df_lo|={xc['max_abs_diff_f_lo']:.2e}, "
            f"max|df_hi|={xc['max_abs_diff_f_hi']:.2e} ===",
            flush=True,
        )
    else:
        print("=== Running real-vs-2N solver cross-check at n=40 (phase 0, hex8i) ===", flush=True)
        xc = crosscheck_real_vs_complex2n(n=40, phase=0.0)
        atomic_write_json(xc_path, xc)
        print(
            f"  Cross-check PASSED: max|df_lo|={xc['max_abs_diff_f_lo']:.2e}, "
            f"max|df_hi|={xc['max_abs_diff_f_hi']:.2e}",
            flush=True,
        )

    # 1. Screen all 37 historical amm k-points at n = 20, 30, 40 (phase 0, hex8i, default s)
    print("=== Screening all 37 historical amm k-points at n=20, 30, 40 (phase 0) ===", flush=True)
    screen_37 = {}
    ks_eval = dict(BASE_KS)
    for n in (20, 30, 40):
        sc_path = RAW_DIR / f"screen_37_n{n}.json"
        if sc_path.exists():
            sc = json.loads(sc_path.read_text(encoding="utf-8"))
            tag = "cached"
        else:
            sc = screen_all_37_amm_ks(n, phase=0.0)
            atomic_write_json(sc_path, sc)
            tag = "fresh"
        screen_37[str(n)] = sc
        print(
            f"  n={n} [{tag}]: best_lo={sc['best_lo']:.6f} ({sc['best_lo_k']}), "
            f"best_hi={sc['best_hi']:.6f} ({sc['best_hi_k']}), non_vertex_beats={len(sc['non_vertex_beats'])}",
            flush=True,
        )
        print(f"       base_f7={ {k: round(v, 6) for k, v in sc['base_f7'].items()} }", flush=True)
        for nb_rec in sc["non_vertex_beats"]:
            label = f"amm37_{nb_rec['idx_37']}"
            if label not in ks_eval:
                ks_eval[label] = np.asarray(nb_rec["k"], dtype=np.float64)

    # Also check if Q2 raw checkpoint for ho_cb_c0.6191_w0.0657_nu0.3 exists and had any non-vertex extremum
    q2_p = T03_DIR / "q2_raw" / "ho_cb_c0.6191_w0.0657_nu0.3.json"
    if q2_p.exists():
        q2_d = json.loads(q2_p.read_text(encoding="utf-8"))
        for side_key in ("k_lo", "k_hi"):
            kl = q2_d["finest_conforming_m4"][side_key]
            if kl not in ks_eval:
                # Find its vector in levels["4"]["records"]
                for r in q2_d["levels"]["4"]["records"]:
                    if r["label"] == kl:
                        ks_eval[kl] = np.asarray(r["k"], dtype=np.float64)
                        break

    print(f"Edge-driving k set ({len(ks_eval)}): {list(ks_eval.keys())}", flush=True)

    # 2. Full controlled factorial grid with per-run incremental JSON checkpointing:
    #    - n in {20, 30, 40, 60} x phase in {0.0, 0.25, 0.5} x default s x {hex8i, hex8}
    #    - n in {30, 40, 60}     x phase in {0.0, 0.25, 0.5} x doubled s x {hex8i, hex8}
    #      (n=40 & 60 required; n=30 doubled s=8 added for a clean constant-nf=240 (30,40,60) ladder!)
    runs: dict[str, Any] = {}
    sampling_comparisons: dict[str, Any] = {}
    ks_expected = set(ks_eval.keys())

    def _run_ckpt_valid(d: dict[str, Any]) -> bool:
        kr = d.get("k_results", {})
        return ks_expected.issubset(kr.keys()) and all(bool(kr[k].get("indexing_verified")) for k in ks_expected)

    VOXEL_SCHEMA_VERSION = 2
    COUNT_KEYS = (
        "whole_cell",
        "core_interior",
        "core_bar_junction",
        "core_boundary_only",
        "core_face_only",
        "core_edge_only",
        "core_corner_only",
        "bar_stub_only",
        "bar_stub_including_junction",
        "exterior_void",
        "bar_xsec_mid_stub",
    )

    for n in (20, 30, 40, 60):
        s_def = amm_geom.supersample(n)
        s_modes = [("default", s_def)] if n == 20 else [("default", s_def), ("doubled", 2 * s_def)]

        for phase in (0.0, 0.25, 0.5):
            # Check which checkpoints already exist for this (n, phase)
            samp_key = f"n{n}_ph{phase}"
            samp_path = RAW_DIR / f"sampling_{samp_key}.json"
            samp_cached = json.loads(samp_path.read_text(encoding="utf-8")) if samp_path.exists() else None
            need_sampling = ("doubled" in [sm for sm, _ in s_modes]) and (
                samp_cached is None or samp_cached.get("classification_schema_version") != VOXEL_SCHEMA_VERSION
            )
            need_modes = set()
            need_geom_refresh_modes = set()
            for smode, s_val in s_modes:
                for elem_name in ("hex8i", "hex8"):
                    key = f"n{n}_ph{phase}_{smode}_s{s_val}_{elem_name}"
                    rp = RAW_DIR / f"run_{key}.json"
                    if rp.exists():
                        cached = json.loads(rp.read_text(encoding="utf-8"))
                        if _run_ckpt_valid(cached):
                            runs[key] = cached
                            if cached.get("voxel_counts_schema_version") != VOXEL_SCHEMA_VERSION:
                                need_geom_refresh_modes.add(smode)
                            print(
                                f"  [{key:30s}] [cached] ndof={cached['ndof']:6d} "
                                f"f6={cached['k_results']['R']['f_band_lo']:.6f}(R) | "
                                f"min_f7={cached['envelope_hi']:.6f}@{cached['envelope_hi_k']}",
                                flush=True,
                            )
                            continue
                    need_modes.add(smode)

            if not need_sampling and not need_modes and not need_geom_refresh_modes:
                if samp_cached is not None:
                    sampling_comparisons[samp_key] = samp_cached
                continue

            # Build voxel geometries for needed modes (or both if sampling comparison needs to be computed)
            vox_by_mode = {}
            for smode, s_val in s_modes:
                if need_sampling or smode in need_modes or smode in need_geom_refresh_modes:
                    cov, sub6, info = voxelize_with_s(n, phase, s_val)
                    vc = classify_voxels(cov, n, phase)
                    vox_by_mode[smode] = (cov, sub6, info, vc, s_val)

            # Refresh pure-geometry voxel_counts on cached runs without touching solved eigenvalues/residuals
            for smode in need_geom_refresh_modes:
                if smode in need_modes:
                    continue
                _, _, _, vc, s_val = vox_by_mode[smode]
                for elem_name in ("hex8i", "hex8"):
                    key = f"n{n}_ph{phase}_{smode}_s{s_val}_{elem_name}"
                    if key in runs:
                        runs[key]["voxel_counts"] = {k: vc[k] for k in COUNT_KEYS}
                        runs[key]["voxel_counts_schema_version"] = VOXEL_SCHEMA_VERSION
                        atomic_write_json(RAW_DIR / f"run_{key}.json", runs[key])

            if "doubled" in [sm for sm, _ in s_modes]:
                if not need_sampling and samp_cached is not None:
                    sampling_comparisons[samp_key] = samp_cached
                else:
                    cov_d, _, _, vc_d, s_d = vox_by_mode["default"]
                    cov_2, _, _, vc_2, s_2 = vox_by_mode["doubled"]
                    rmasks = vc_d["region_masks"]
                    sc_rec = {
                        "classification_schema_version": VOXEL_SCHEMA_VERSION,
                        "n": n,
                        "phase": phase,
                        "s_default": s_d,
                        "nf_default": n * s_d,
                        "s_doubled": s_2,
                        "nf_doubled": n * s_2,
                        "default_counts": {k: vc_d[k] for k in (*COUNT_KEYS, "density")},
                        "doubled_counts": {k: vc_2[k] for k in (*COUNT_KEYS, "density")},
                        "whole_cell_transitions": transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=None),
                        "by_region_transitions": {
                            rname: transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=rmask)
                            for rname, rmask in rmasks.items()
                        },
                        "bar_stub_only_transitions": transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=rmasks["bar_stub_only"]),
                        "bar_stub_including_junction_transitions": transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=rmasks["bar_stub_including_junction"]),
                        "core_boundary_only_transitions": transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=rmasks["core_boundary_only"]),
                        "core_edge_only_transitions": transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=rmasks["core_edge_only"]),
                        "core_corner_only_transitions": transition_matrix(vc_d["cls_array"], vc_2["cls_array"], cov_d, cov_2, mask=rmasks["core_corner_only"]),
                    }
                    atomic_write_json(samp_path, sc_rec)
                    sampling_comparisons[samp_key] = sc_rec

            for smode, (cov, sub6, info, vc, s_val) in vox_by_mode.items():
                if smode not in need_modes:
                    continue
                # Build hex8i and hex8 from IDENTICAL (cov, sub6)
                m_8i = amm_fem.build_mesh(cov, sub=sub6, nu=NU_VAL, element="hex8i")
                m_8 = amm_fem.build_mesh(cov, sub=sub6, nu=NU_VAL, element="hex8")

                # Assert identical occupancy & bit-identical partial-element treatment
                assert np.array_equal(m_8i.mask, m_8.mask)
                assert np.array_equal(m_8i.weights, m_8.weights)
                assert m_8i.ndof == m_8.ndof and m_8i.ne == m_8.ne
                part_idx = np.flatnonzero(m_8i.weights < 1.0 - 1e-12)
                if len(part_idx):
                    assert float(np.max(np.abs(m_8i.Ke[part_idx] - m_8.Ke[part_idx]))) == 0.0
                    assert float(np.max(np.abs(m_8i.Me[part_idx] - m_8.Me[part_idx]))) == 0.0
                assert float(np.max(np.abs(m_8i.Me - m_8.Me))) == 0.0

                # Share real SPD M(k) Cholesky factorizations between hex8i and hex8 (bit-identical Me!)
                ps_M_cache: dict[str, PardisoRealSym] = {}
                try:
                    for elem_name, mesh_obj in [("hex8i", m_8i), ("hex8", m_8)]:
                        key = f"n{n}_ph{phase}_{smode}_s{s_val}_{elem_name}"
                        if key in runs:
                            continue
                        t0 = time.perf_counter()
                        f_hi_h = 0.72 if n == 20 else (0.64 if n == 30 else 0.61)
                        sol = solve_voxel_mesh_at_ks(
                            mesh_obj, ks_eval, 0.11, f_hi_h, compute_parlett=True, ps_M_cache=ps_M_cache
                        )
                        env_lo_k = max(sol.items(), key=lambda kv: kv[1]["f_band_lo"])[0]
                        env_hi_k = min(sol.items(), key=lambda kv: kv[1]["f_band_hi"])[0]
                        run_rec = {
                            "n": n,
                            "phase": phase,
                            "sampling_mode": smode,
                            "s": s_val,
                            "nf": n * s_val,
                            "element": elem_name,
                            "ndof": int(mesh_obj.ndof),
                            "ne": int(mesh_obj.ne),
                            "density": float(mesh_obj.density),
                            "percolates": info["percolates"],
                            "voxel_counts": {k: vc[k] for k in COUNT_KEYS},
                            "voxel_counts_schema_version": VOXEL_SCHEMA_VERSION,
                            "partial_elements_identical_hex8_vs_hex8i": True,
                            "k_results": sol,
                            "envelope_lo": float(sol[env_lo_k]["f_band_lo"]),
                            "envelope_lo_k": env_lo_k,
                            "envelope_hi": float(sol[env_hi_k]["f_band_hi"]),
                            "envelope_hi_k": env_hi_k,
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                        }
                        atomic_write_json(RAW_DIR / f"run_{key}.json", run_rec)
                        runs[key] = run_rec
                        print(
                            f"  [{key:30s}] ndof={mesh_obj.ndof:6d} "
                            f"f6={sol['R']['f_band_lo']:.6f}(R) | "
                            f"f7: G={sol['Gamma']['f_band_hi']:.6f} X={sol['X']['f_band_hi']:.6f} M={sol['M']['f_band_hi']:.6f} R={sol['R']['f_band_hi']:.6f} "
                            f"(min={run_rec['envelope_hi']:.6f}@{env_hi_k}) t={run_rec['elapsed_s']:.1f}s",
                            flush=True,
                        )
                finally:
                    for pm in ps_M_cache.values():
                        pm.free()
                    ps_M_cache.clear()

    # 3. Verify exact reproduction of historical certificate ho_cb_c0.6191_w0.0657_nu0.3_A.json
    def get_run(n: int, phase: float, smode: str, elem: str) -> dict[str, Any]:
        s_val = amm_geom.supersample(n) if smode == "default" else 2 * amm_geom.supersample(n)
        return runs[f"n{n}_ph{phase}_{smode}_s{s_val}_{elem}"]

    # Historical certificate kept k_lo = [R], k_hi = [Gamma, R] at n=40 and n=30 phases!
    hist_repro_edges = {
        20: (get_run(20, 0.0, "default", "hex8i")["k_results"]["R"]["f_band_lo"], min(get_run(20, 0.0, "default", "hex8i")["k_results"][k]["f_band_hi"] for k in ("Gamma", "X", "M", "R"))),
        30: (get_run(30, 0.0, "default", "hex8i")["k_results"]["R"]["f_band_lo"], min(get_run(30, 0.0, "default", "hex8i")["k_results"][k]["f_band_hi"] for k in ("Gamma", "X", "M", "R"))),
        40: (get_run(40, 0.0, "default", "hex8i")["k_results"]["R"]["f_band_lo"], min(get_run(40, 0.0, "default", "hex8i")["k_results"][k]["f_band_hi"] for k in ("Gamma", "R"))),
    }
    hist_repro_phases = [
        (get_run(30, ph, "default", "hex8i")["k_results"]["R"]["f_band_lo"], min(get_run(30, ph, "default", "hex8i")["k_results"][k]["f_band_hi"] for k in ("Gamma", "R")))
        for ph in (0.0, 0.25, 0.5)
    ]
    hist_repro_guard = replay_guard_with_pmax(hist_repro_edges, hist_repro_phases, f_lo_claim, f_hi_claim, p_max=2.0)
    stored_edges = hist_bloch["convergence"]["edges"]
    stored_safe = hist_bloch["convergence"]["safe_interval"]
    repro_edge_diffs = {
        str(n): {
            "lo_diff": abs(hist_repro_edges[n][0] - stored_edges[str(n)][0]),
            "hi_diff": abs(hist_repro_edges[n][1] - stored_edges[str(n)][1]),
        }
        for n in (20, 30, 40)
    }
    repro_safe_hi_diff = abs(hist_repro_guard["safe_interval"][1] - stored_safe[1])
    print(f"\nHistorical cert A reproduction: safe_hi={hist_repro_guard['safe_interval'][1]:.9f} vs stored {stored_safe[1]:.9f} (diff={repro_safe_hi_diff:.2e})", flush=True)

    # 4. Replay historical guard (P_MAX=2.0 and P_MAX=1.0) across ALL comparable 3-level edge sequences
    guard_replays: dict[str, Any] = {}

    def add_replay(name: str, ns_3: tuple[int, int, int], phase_n: int, smode: str, elem: str, k_selector: str):
        def pick_pair(r: dict[str, Any]) -> tuple[float, float]:
            if k_selector == "envelope_all":
                return r["envelope_lo"], r["envelope_hi"]
            if k_selector == "historical_kept_k_GR":
                return r["k_results"]["R"]["f_band_lo"], min(r["k_results"]["Gamma"]["f_band_hi"], r["k_results"]["R"]["f_band_hi"])
            # Fixed k (for lo: R, for hi: k_selector; also record fixed-k band 6 if needed)
            return r["k_results"]["R"]["f_band_lo"], r["k_results"][k_selector]["f_band_hi"]

        ed = {n: pick_pair(get_run(n, 0.0, smode, elem)) for n in ns_3}
        pe = [pick_pair(get_run(phase_n, ph, smode, elem)) for ph in (0.0, 0.25, 0.5)]
        g_p2 = replay_guard_with_pmax(ed, pe, f_lo_claim, f_hi_claim, p_max=2.0)
        g_p1 = replay_guard_with_pmax(ed, pe, f_lo_claim, f_hi_claim, p_max=1.0)
        feat = amm_cert_feature_check(max(ns_3))
        f_hi_seq = [ed[n][1] for n in ns_3]
        h_seq = [1.0 / n for n in ns_3]
        d12_hi = float(f_hi_seq[1] - f_hi_seq[0])
        d23_hi = float(f_hi_seq[2] - f_hi_seq[1])
        step_ratio_hi = float(d23_hi / d12_hi) if d12_hi != 0.0 else None
        p_unbounded_hi = None
        if d12_hi != 0.0 and d23_hi != 0.0 and d12_hi * d23_hi > 0.0:
            from scipy.optimize import brentq
            _g = lambda p: (h_seq[1] ** p - h_seq[2] ** p) / (h_seq[0] ** p - h_seq[1] ** p) - (d23_hi / d12_hi)
            try:
                p_unbounded_hi = float(brentq(_g, 1e-4, 30.0))
            except ValueError:
                p_unbounded_hi = None
        guard_replays[name] = {
            "ladder": list(ns_3),
            "phase_n": phase_n,
            "sampling_mode": smode,
            "element": elem,
            "k_selector": k_selector,
            "feature_check_at_finest": feat,
            "raw_edges_hi": {str(n): ed[n][1] for n in ns_3},
            "raw_edges_lo": {str(n): ed[n][0] for n in ns_3},
            "d12_hi": d12_hi,
            "d23_hi": d23_hi,
            "step_ratio_hi_d23_over_d12": step_ratio_hi,
            "guard_order_search_bounds": [float(amm_bloch.P_MIN), 8.0],
            "apparent_order_unbounded_hi": p_unbounded_hi,
            "phase_edges_hi": [p[1] for p in pe],
            "phase_edges_lo": [p[0] for p in pe],
            "guard_pmax2_historical": g_p2,
            "guard_pmax1_alt": g_p1,
        }

    def amm_cert_feature_check(n_max: int) -> dict[str, Any]:
        vox = W_VAL * n_max
        return {"w": W_VAL, "n": n_max, "voxels": float(vox), "min_voxels": 3.0, "passed": bool(vox >= 3.0)}

    # Comparable sequences on (20, 30, 40)
    for elem in ("hex8i", "hex8"):
        add_replay(f"n20_30_40_default_{elem}_kept_GR", (20, 30, 40), 30, "default", elem, "historical_kept_k_GR")
        add_replay(f"n20_30_40_default_{elem}_envelope", (20, 30, 40), 30, "default", elem, "envelope_all")
        for kfix in ("X", "Gamma", "R"):
            add_replay(f"n20_30_40_default_{elem}_fixed_{kfix}", (20, 30, 40), 30, "default", elem, kfix)

    # Comparable sequences on (30, 40, 60) — both default s (nf=120) and doubled s (nf=240)!
    for smode in ("default", "doubled"):
        for elem in ("hex8i", "hex8"):
            add_replay(f"n30_40_60_{smode}_{elem}_envelope", (30, 40, 60), 40, smode, elem, "envelope_all")
            for kfix in ("X", "Gamma", "R"):
                add_replay(f"n30_40_60_{smode}_{elem}_fixed_{kfix}", (30, 40, 60), 40, smode, elem, kfix)

    # 5. Factorial decomposition at n = 40 and n = 60 (across phases 0, 0.25, 0.5)
    factorial_decomp: dict[str, Any] = {}
    for n in (40, 60):
        for phase in (0.0, 0.25, 0.5):
            r_d_8 = get_run(n, phase, "default", "hex8")
            r_d_8i = get_run(n, phase, "default", "hex8i")
            r_2_8 = get_run(n, phase, "doubled", "hex8")
            r_2_8i = get_run(n, phase, "doubled", "hex8i")
            by_k = {}
            for kname in list(ks_eval.keys()) + ["envelope_hi"]:
                def val(r):
                    return r["envelope_hi"] if kname == "envelope_hi" else r["k_results"][kname]["f_band_hi"]

                v_d8, v_d8i, v_28, v_28i = val(r_d_8), val(r_d_8i), val(r_2_8), val(r_2_8i)
                by_k[kname] = {
                    "f7_default_hex8": v_d8,
                    "f7_default_hex8i": v_d8i,
                    "f7_doubled_hex8": v_28,
                    "f7_doubled_hex8i": v_28i,
                    "delta_element_at_default_s (hex8i - hex8)": v_d8i - v_d8,
                    "delta_element_at_doubled_s (hex8i - hex8)": v_28i - v_28,
                    "delta_sampling_at_hex8 (doubled - default)": v_28 - v_d8,
                    "delta_sampling_at_hex8i (doubled - default)": v_28i - v_d8i,
                    "interaction_sampling_x_element": (v_28i - v_28) - (v_d8i - v_d8),
                    "combined_shift (doubled_hex8i - default_hex8)": v_28i - v_d8,
                }
            factorial_decomp[f"n{n}_ph{phase}"] = by_k

    # 6. Summary of wave-vector shift (X vs Gamma vs R) and phase spread across n=20,30,40,60
    summary_table = []
    for n in (20, 30, 40, 60):
        for smode in (["default"] if n == 20 else ["default", "doubled"]):
            for elem in ("hex8i", "hex8"):
                ph_runs = [get_run(n, ph, smode, elem) for ph in (0.0, 0.25, 0.5)]
                f7_X = [r["k_results"]["X"]["f_band_hi"] for r in ph_runs]
                f7_G = [r["k_results"]["Gamma"]["f_band_hi"] for r in ph_runs]
                f7_R = [r["k_results"]["R"]["f_band_hi"] for r in ph_runs]
                f7_env = [r["envelope_hi"] for r in ph_runs]
                f6_R = [r["k_results"]["R"]["f_band_lo"] for r in ph_runs]
                summary_table.append(
                    {
                        "n": n,
                        "sampling_mode": smode,
                        "s": ph_runs[0]["s"],
                        "element": elem,
                        "f6_R_by_phase": f6_R,
                        "f7_Gamma_by_phase": f7_G,
                        "f7_X_by_phase": f7_X,
                        "f7_R_by_phase": f7_R,
                        "f7_env_by_phase": f7_env,
                        "f7_env_k_by_phase": [r["envelope_hi_k"] for r in ph_runs],
                        "phase_spread_f7_env": float(max(f7_env) - min(f7_env)),
                        "phase_spread_f7_X": float(max(f7_X) - min(f7_X)),
                        "phase_spread_f7_Gamma": float(max(f7_G) - min(f7_G)),
                    }
                )

    out_doc = {
        "cell": {"name": "ho_cb_c0.6191_w0.0657_nu0.3", "c": C_VAL, "w": W_VAL, "nu": NU_VAL, "below_band": NB_VAL},
        "real_vs_complex2n_crosscheck": xc,
        "historical_claim_A": {"f_lo": f_lo_claim, "f_hi": f_hi_claim, "stored_safe_interval": stored_safe},
        "historical_reproduction": {
            "reproduced_edges": {str(k): list(v) for k, v in hist_repro_edges.items()},
            "reproduced_phase_edges_n30": [list(p) for p in hist_repro_phases],
            "reproduced_safe_interval": hist_repro_guard["safe_interval"],
            "edge_abs_diffs_vs_stored": repro_edge_diffs,
            "safe_hi_abs_diff_vs_stored": repro_safe_hi_diff,
        },
        "screen_all_37_amm_ks": screen_37,
        "edge_driving_ks": {k: v.tolist() for k, v in ks_eval.items()},
        "sampling_element_transitions": sampling_comparisons,
        "factorial_decomposition_band7": factorial_decomp,
        "summary_by_n_sampling_element": summary_table,
        "guard_replays": guard_replays,
        "runs": runs,
        "elapsed_total_s": round(time.perf_counter() - t_all0, 2),
    }

    out_path = T03_DIR / "thinbar_diagnosis.json"
    atomic_write_json(out_path, out_doc)
    print(f"\nWrote {out_path} in {out_doc['elapsed_total_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
