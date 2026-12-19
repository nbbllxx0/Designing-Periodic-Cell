"""Standalone independent eigensolver and indexed Sylvester-inertia / mass-solve bracketing engine for Task T15.

Strictly isolated from `amm/`: zero imports from `amm`. Reuses T01's isolated `skfem_bloch`
mesh/periodic-pairing/resource-monitoring primitives (also zero `amm` imports).

Key numerical capabilities:
  1. `PardisoHermitian2NTight`: Intel MKL PARDISO mtype=-2 initialized via `pardisoinit`
     (iparm(1)=1, iparm(35)=0) with iparm(10)=13 (1e-13 pivot threshold; 14 for M inertia),
     iparm(11)=1 (scaling), iparm(13)=1 (weighted matching), iparm(8)=2 (iterative refinement).
     Eliminates the default mtype=-2 (1e-8) pivot-perturbation defect on ill-conditioned Q2
     finite-cell partial voxels while preserving exact Sylvester inertia counts.
  2. `PardisoHermitian2NSPD`: Intel MKL PARDISO mtype=2 (SPD Cholesky) on real 2N Hermitian M
     with iterative refinement for machine-precision mass solves M Z = R.
  3. Eigensolvers operating on identical sparse pencils (K, M):
     - `block_krylov_tight`: Tight adaptive active-column restarted M-orthonormal block Krylov
       with column-normalized 1-step shift-invert polish and explicit normwise + componentwise/unscaled
       stopping criteria (zero hidden stagnation exits); tested in primary (MKL PARDISO tight) and
       alternate configurations (independent shift, starting subspace, Krylov depth, and SciPy SuperLU
       complex LU on n=4 and BCC Q1 n=20).
     - `arpack_shift_invert`: Genuinely separate single-vector shift-invert Lanczos (`scipy.sparse.linalg.eigsh`)
       audited post-hoc by Sylvester inertia to detect any dropped high-multiplicity copies.
     - Dense LAPACK (`scipy.linalg.eigh`) exact algebraic reference on all n=4 pencils.
  4. `certify_indexed_brackets`: Full mathematical certification of Hermitian K & M,
     positive-definite M, mass-solve accuracy (including exact M^{-1}-norm bound on the
     mass-solve residual itself via a second triangular backsolve), rigid-mode / near-Gamma
     gating, two-sided Sylvester inertia counts around every cluster, and certified indexed
     Weyl / Parlett block M^{-1}-norm eigenvalue and frequency brackets (plus Kato-Temple
     quadratic bounds for isolated singlets).
"""
from __future__ import annotations

import ctypes
import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

import numpy as np
import pypardiso
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementHex2, ElementVector, MeshHex, asm
from skfem.helpers import ddot, dot, eye, sym_grad, trace

T01_DIR = Path(__file__).resolve().parent.parent / "T01"
if str(T01_DIR) not in sys.path:
    sys.path.insert(0, str(T01_DIR))

from skfem_bloch import (  # noqa: E402
    PeriodicPairing,
    ResourceMonitor,
    SkfemBlochModel,
    complex_hermitian_to_real2n_upper,
    f_star_to_sigma,
    is_gamma_wavevector,
    lam_to_f_star,
    make_graded_hex_mesh,
    make_uniform_hex_mesh,
    shear_wave_speed,
)


# ---------------------------------------------------------------------------
# Tight MKL PARDISO wrappers (pardisoinit + 1-based pypardiso indexing)
# ---------------------------------------------------------------------------
def _init_pardiso_solver(mtype: int, piv_eps: int = 13, max_ir: int = 2) -> pypardiso.PyPardisoSolver:
    ps = pypardiso.PyPardisoSolver(mtype=mtype)
    ps.set_statistical_info_off()
    init_fn = ps.libmkl.pardisoinit
    init_fn.argtypes = [
        ctypes.POINTER(ps._pt_type[0]),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    init_fn.restype = None
    mt = ctypes.c_int32(mtype)
    init_fn(
        ps.pt.ctypes.data_as(ctypes.POINTER(ps._pt_type[0])),
        ctypes.byref(mt),
        ps.iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    # pypardiso passes 1-based CSR indices -> keep iparm(35) == 0
    ps.set_iparm(35, 0)
    if mtype == -2:
        ps.set_iparm(10, int(piv_eps))  # 10^(-piv_eps) pivot perturbation threshold (default is 8 -> 1e-8)
        ps.set_iparm(11, 1)             # symmetric scaling
        ps.set_iparm(13, 1)             # weighted matching
    ps.set_iparm(8, int(max_ir))        # iterative refinement steps
    return ps


class PardisoHermitian2NTight:
    """Direct LDL^T factorization, exact Sylvester inertia, and multi-RHS solve for complex Hermitian N x N
    via MKL PARDISO real 2N mtype=-2 with tight pivoting/scaling."""

    def __init__(self, piv_eps: int = 13, max_ir: int = 2):
        self.piv_eps = int(piv_eps)
        self.max_ir = int(max_ir)
        self.solver = _init_pardiso_solver(mtype=-2, piv_eps=self.piv_eps, max_ir=self.max_ir)
        self._A2n: sp.csr_matrix | None = None
        self._N: int = 0
        self._pattern: tuple[np.ndarray, np.ndarray] | None = None

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        A2n = complex_hermitian_to_real2n_upper(A)
        same_pat = (
            self._pattern is not None
            and len(self._pattern[0]) == len(A2n.indptr)
            and len(self._pattern[1]) == len(A2n.indices)
            and np.array_equal(self._pattern[0], A2n.indptr)
            and np.array_equal(self._pattern[1], A2n.indices)
        )
        dummy = np.zeros(2 * self._N, dtype=np.float64)
        t_sym = 0.0
        if not same_pat:
            ts = time.perf_counter()
            self.solver.set_phase(11)
            self.solver._call_pardiso(A2n, dummy)
            t_sym = time.perf_counter() - ts
            self._pattern = (A2n.indptr.copy(), A2n.indices.copy())
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(A2n, dummy)
        t_num = time.perf_counter() - tn
        self._A2n = A2n

        n_pos_2n = int(self.solver.get_iparm(22))
        n_neg_2n = int(self.solver.get_iparm(23))
        n_pert = int(self.solver.get_iparm(14))
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "mtype": -2,
            "piv_eps_exp": self.piv_eps,
            "n_complex": self._N,
            "n_real2n": 2 * self._N,
            "nnz_upper_2n": int(A2n.nnz),
            "n_pos_2n": n_pos_2n,
            "n_neg_2n": n_neg_2n,
            "n_pos_complex": n_pos_2n // 2,
            "n_neg_complex": n_neg_2n // 2,
            "odd": int(n_neg_2n % 2),
            "n_perturbed": n_pert,
            "pardiso_peak_sym_mib": round(peak_sym_kb / 1024.0, 2),
            "pardiso_perm_sym_mib": round(perm_sym_kb / 1024.0, 2),
            "pardiso_num_factor_mib": round(num_mem_kb / 1024.0, 2),
            "pardiso_total_peak_mib": round(max(peak_sym_kb, perm_sym_kb + num_mem_kb) / 1024.0, 2),
            "t_symbolic_s": round(t_sym, 4),
            "t_numeric_s": round(t_num, 4),
            "t_total_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        assert self._A2n is not None
        B_arr = np.asarray(B, dtype=np.complex128)
        if B_arr.ndim == 1:
            rhs = np.concatenate([B_arr.real, B_arr.imag]).astype(np.float64, copy=False)
            self.solver.set_phase(33)
            y = np.asarray(self.solver._call_pardiso(self._A2n, rhs), dtype=np.float64).ravel()
            return y[: self._N] + 1j * y[self._N :]
        rhs = np.asfortranarray(np.vstack([B_arr.real, B_arr.imag]), dtype=np.float64)
        self.solver.set_phase(33)
        y = np.asarray(self.solver._call_pardiso(self._A2n, rhs), dtype=np.float64)
        return y[: self._N, :] + 1j * y[self._N :, :]

    def free(self):
        self.solver.free_memory(everything=True)
        self._A2n = None
        self._pattern = None


class PardisoHermitian2NSPD:
    """Direct SPD Cholesky factorization and multi-RHS solve for complex Hermitian PD matrices (e.g. M)
    via MKL PARDISO real 2N mtype=2 with iterative refinement."""

    def __init__(self, max_ir: int = 2):
        self.max_ir = int(max_ir)
        self.solver = _init_pardiso_solver(mtype=2, max_ir=self.max_ir)
        self._A2n: sp.csr_matrix | None = None
        self._N: int = 0

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        A2n = complex_hermitian_to_real2n_upper(A)
        dummy = np.zeros(2 * self._N, dtype=np.float64)
        ts = time.perf_counter()
        self.solver.set_phase(11)
        self.solver._call_pardiso(A2n, dummy)
        t_sym = time.perf_counter() - ts
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(A2n, dummy)
        t_num = time.perf_counter() - tn
        self._A2n = A2n
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "mtype": 2,
            "n_complex": self._N,
            "n_real2n": 2 * self._N,
            "nnz_upper_2n": int(A2n.nnz),
            "n_perturbed": int(self.solver.get_iparm(14)),
            "pardiso_total_peak_mib": round(max(peak_sym_kb, perm_sym_kb + num_mem_kb) / 1024.0, 2),
            "t_symbolic_s": round(t_sym, 4),
            "t_numeric_s": round(t_num, 4),
            "t_total_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        assert self._A2n is not None
        B_arr = np.asarray(B, dtype=np.complex128)
        if B_arr.ndim == 1:
            rhs = np.concatenate([B_arr.real, B_arr.imag]).astype(np.float64, copy=False)
            self.solver.set_phase(33)
            y = np.asarray(self.solver._call_pardiso(self._A2n, rhs), dtype=np.float64).ravel()
            return y[: self._N] + 1j * y[self._N :]
        rhs = np.asfortranarray(np.vstack([B_arr.real, B_arr.imag]), dtype=np.float64)
        self.solver.set_phase(33)
        y = np.asarray(self.solver._call_pardiso(self._A2n, rhs), dtype=np.float64)
        return y[: self._N, :] + 1j * y[self._N :, :]

    def free(self):
        self.solver.free_memory(everything=True)
        self._A2n = None


# ---------------------------------------------------------------------------
# Matrix Hermitian audit helper
# ---------------------------------------------------------------------------
def audit_hermitian(A: sp.csr_matrix) -> dict[str, float]:
    diff = (A - A.conj().T).tocsr()
    max_a = float(np.abs(A.data).max()) if A.nnz else 0.0
    max_d = float(np.abs(diff.data).max()) if diff.nnz else 0.0
    fro_a = float(np.linalg.norm(A.data)) if A.nnz else 0.0
    fro_d = float(np.linalg.norm(diff.data)) if diff.nnz else 0.0
    return {
        "max_rel_err": max_d / max(max_a, 1e-300),
        "fro_rel_err": fro_d / max(fro_a, 1e-300),
    }


def symmetrize_pencil(K_raw: sp.csr_matrix, M_raw: sp.csr_matrix) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any]]:
    hK_raw = audit_hermitian(K_raw)
    hM_raw = audit_hermitian(M_raw)
    K = (0.5 * (K_raw + K_raw.conj().T)).tocsr()
    M = (0.5 * (M_raw + M_raw.conj().T)).tocsr()
    K.sort_indices()
    M.sort_indices()
    hK_post = audit_hermitian(K)
    hM_post = audit_hermitian(M)
    info = {
        "n_dofs": int(K.shape[0]),
        "nnz_K": int(K.nnz),
        "nnz_M": int(M.nnz),
        "fro_K": float(np.linalg.norm(K.data)),
        "fro_M": float(np.linalg.norm(M.data)),
        "diag_K_min": float(np.min(K.diagonal().real)),
        "diag_K_max": float(np.max(K.diagonal().real)),
        "diag_M_min": float(np.min(M.diagonal().real)),
        "diag_M_max": float(np.max(M.diagonal().real)),
        "K_hermitian_raw": hK_raw,
        "M_hermitian_raw": hM_raw,
        "K_hermitian_post": hK_post,
        "M_hermitian_post": hM_post,
    }
    return K, M, info


# ---------------------------------------------------------------------------
# Standalone BCC Q1 (fcm_id) and Q2 (fcm, qsub=2) finite-cell pencil builders
# ---------------------------------------------------------------------------
def build_bcc_q1_fcm_id_pencil(
    cov: np.ndarray,
    sub: np.ndarray,
    nu: float,
    k_rad: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any], np.ndarray]:
    """Assemble Q1 hex8 + finite-cell midpoint Bloch pencil (zero amm imports) and rigid translation basis."""
    t0 = time.perf_counter()
    off = np.array([[(a >> 0) & 1, (a >> 1) & 1, (a >> 2) & 1] for a in range(8)], dtype=np.int64)
    sgn = 2 * off - 1
    mask = cov > 0
    n = mask.shape[0]
    h = 1.0 / n
    el = np.argwhere(mask)
    weights = cov[mask].astype(np.float64)

    lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    D = np.zeros((6, 6), dtype=np.float64)
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2.0 * mu
    D[3:, 3:] = mu * np.eye(3)

    def shape_N(p):
        return np.prod((1.0 + sgn * p) / 2.0, axis=1)

    def B_at(p):
        f = (1.0 + sgn * p) / 2.0
        dN = np.empty((3, 8), dtype=np.float64)
        for d in range(3):
            o = [j for j in range(3) if j != d]
            dN[d] = sgn[:, d] / 2.0 * f[:, o[0]] * f[:, o[1]] * (2.0 / h)
        B = np.zeros((6, 24), dtype=np.float64)
        for a in range(8):
            bx, by, bz = dN[:, a]
            B[0, 3 * a] = bx
            B[1, 3 * a + 1] = by
            B[2, 3 * a + 2] = bz
            B[3, 3 * a + 1] = bz
            B[3, 3 * a + 2] = by
            B[4, 3 * a] = bz
            B[4, 3 * a + 2] = bx
            B[5, 3 * a] = by
            B[5, 3 * a + 1] = bx
        return B

    g2 = [np.array(p, dtype=np.float64) for p in itertools.product(*[np.array([-1.0, 1.0]) / np.sqrt(3.0)] * 3)]
    w2 = (h / 2.0) ** 3
    ke_full = np.zeros((24, 24), dtype=np.float64)
    for p in g2:
        B = B_at(p)
        ke_full += (B.T @ D @ B) * w2
    ke_full = 0.5 * (ke_full + ke_full.T)
    dist = np.abs(off[:, None, :] - off[None, :, :]).sum(-1)
    me_full = np.kron((h ** 3 / 216.0) * (2.0 ** (3 - dist)), np.eye(3))

    Ke = np.broadcast_to(ke_full, (len(el), 24, 24)).copy()
    Me = np.broadcast_to(me_full, (len(el), 24, 24)).copy()

    part = np.flatnonzero(weights < 1.0 - 1e-12)
    s = int(sub.shape[1])
    c = -1.0 + (2.0 * np.arange(s) + 1.0) / s
    ws = (h / s) ** 3
    GK, GM = [], []
    for pt in itertools.product(c, c, c):
        p = np.array(pt, dtype=np.float64)
        B = B_at(p)
        N = shape_N(p)
        GK.append((B.T @ D @ B * ws).ravel())
        GM.append((np.kron(np.outer(N, N), np.eye(3)) * ws).ravel())
    GK = np.array(GK, dtype=np.float64)
    GM = np.array(GM, dtype=np.float64)
    pi, pj, pk = el[part].T
    chi = sub[pi, :, pj, :, pk, :].reshape(len(part), s ** 3)
    Ke[part] = (chi @ GK).reshape(-1, 24, 24)
    Me[part] = (chi @ GM).reshape(-1, 24, 24)

    nodes = el[:, None, :] + off[None, :, :]
    wrap = (nodes // n).astype(np.int8)
    pn = nodes % n
    pid = pn[..., 0] + n * (pn[..., 1] + n * pn[..., 2])
    used, inv = np.unique(pid, return_inverse=True)
    inv = inv.reshape(pid.shape)
    edof = (3 * inv[..., None] + np.arange(3)).reshape(len(el), 24)
    ndof = 3 * len(used)

    k_arr = np.asarray(k_rad, dtype=np.float64)
    if np.any(k_arr):
        ph = np.exp(1j * (wrap @ k_arr))
        ph = np.repeat(ph, 3, axis=1)
        Kvals = (np.conj(ph)[:, :, None] * Ke * ph[:, None, :]).ravel()
        Mvals = (np.conj(ph)[:, :, None] * Me * ph[:, None, :]).ravel()
    else:
        Kvals = Ke.ravel()
        Mvals = Me.ravel()

    rows = np.repeat(edof, 24, axis=1).ravel()
    cols = np.tile(edof, (1, 24)).ravel()
    K_raw = sp.coo_matrix((Kvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    M_raw = sp.coo_matrix((Mvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    K, M, mat_info = symmetrize_pencil(K_raw, M_raw)
    mat_info["density"] = float(weights.sum() / (n ** 3))
    mat_info["n_cells"] = int(len(el))
    mat_info["n_partial"] = int(len(part))
    mat_info["s"] = s
    mat_info["t_assemble_s"] = round(time.perf_counter() - t0, 4)

    E_rig = np.zeros((ndof, 3), dtype=np.float64)
    for comp in range(3):
        E_rig[comp::3, comp] = 1.0
    return K, M, mat_info, E_rig


class BccQ2FcmModel:
    """Standalone scikit-fem Q2 finite-cell model matching DOLFINx fcm (deg=2, qsub=2)."""

    def __init__(self, cov: np.ndarray, sub: np.ndarray, nu: float, qsub: int = 2, pairing_tol: float = 1e-10):
        t0 = time.perf_counter()
        self.nu = float(nu)
        self.n = int(cov.shape[0])
        self.s = int(sub.shape[1])
        self.qsub = int(qsub)
        h = 1.0 / self.n

        ax = np.linspace(0.0, 1.0, self.n + 1)
        self.mesh = make_graded_hex_mesh(ax, ax, ax, solid_mask=(cov > 0))
        self.basis = Basis(self.mesh, ElementVector(ElementHex2()), intorder=6)
        self.pairing = PeriodicPairing.from_basis(self.basis, tol=pairing_tol)

        m1 = MeshHex.init_tensor(np.array([0.0, h]), np.array([0.0, h]), np.array([0.0, h]))
        b1 = Basis(m1, ElementVector(ElementHex2()), intorder=6)
        lam_e = self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
        mu_e = 1.0 / (2.0 * (1.0 + self.nu))

        @BilinearForm
        def sf(u, v, w):
            e = sym_grad(u)
            return ddot(2.0 * mu_e * e + lam_e * eye(trace(e), 3), sym_grad(v))

        @BilinearForm
        def mf(u, v, w):
            return dot(u, v)

        ord1 = b1.element_dofs[:, 0]
        Ke_full = asm(sf, b1).toarray()[np.ix_(ord1, ord1)]
        Me_full = asm(mf, b1).toarray()[np.ix_(ord1, ord1)]

        # Sub-cube qsub x qsub x qsub Gauss tables indexed by physical sub-cube (pa, pb, pc)
        g1, gw = np.polynomial.legendre.leggauss(self.qsub)
        g1 = 0.5 * (g1 + 1.0)
        gw = 0.5 * gw
        Pq = np.array(list(itertools.product(range(self.qsub), repeat=3)))
        GK = np.empty((self.s ** 3, 81 * 81), dtype=np.float64)
        GM = np.empty((self.s ** 3, 81 * 81), dtype=np.float64)
        for ra, rb, rc in itertools.product(range(self.s), repeat=3):
            cx = (ra + g1) / self.s
            cy = (rb + g1) / self.s
            cz = (rc + g1) / self.s
            wx = gw / self.s
            pts = np.vstack([cx[Pq[:, 0]], cy[Pq[:, 1]], cz[Pq[:, 2]]])
            wts = wx[Pq[:, 0]] * wx[Pq[:, 1]] * wx[Pq[:, 2]]
            bq = Basis(m1, ElementVector(ElementHex2()), quadrature=(pts, wts))
            pa, pb, pc = np.floor((bq.global_coordinates().value.mean(axis=(1, 2)) / h) * self.s).astype(int)
            q_idx = (pa * self.s + pb) * self.s + pc
            oq = bq.element_dofs[:, 0]
            GK[q_idx] = asm(sf, bq).toarray()[np.ix_(oq, oq)].ravel()
            GM[q_idx] = asm(mf, bq).toarray()[np.ix_(oq, oq)].ravel()

        mid = self.mesh.p[:, self.mesh.t].mean(axis=1)
        ijk = np.clip(np.floor(mid.T * self.n).astype(np.int64), 0, self.n - 1)
        cell_cov = cov[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        is_full = cell_cov >= 1.0 - 1e-12
        ne = self.mesh.nelements
        edofs = self.basis.element_dofs.T

        # Verify identical local DOF geometry across all elements
        b1_loc = b1.doflocs[:, ord1]
        for e in range(ne):
            dl = self.basis.doflocs[:, self.basis.element_dofs[:, e]] - self.mesh.p[:, self.mesh.t[:, e]].min(
                axis=1, keepdims=True
            )
            if float(np.max(np.abs(dl - b1_loc))) > 1e-12:
                raise RuntimeError(f"Element {e} local DOF layout does not match reference hex")

        Ke_all = np.empty((ne, 81, 81), dtype=np.float64)
        Me_all = np.empty((ne, 81, 81), dtype=np.float64)
        Ke_all[is_full] = Ke_full
        Me_all[is_full] = Me_full
        part_idx = np.flatnonzero(~is_full)
        pi, pj, pk = ijk[part_idx].T
        chi = sub[pi, :, pj, :, pk, :].reshape(len(part_idx), self.s ** 3)
        Ke_all[part_idx] = (chi @ GK).reshape(-1, 81, 81)
        Me_all[part_idx] = (chi @ GM).reshape(-1, 81, 81)

        rows = np.repeat(edofs, 81, axis=1).ravel()
        cols = np.tile(edofs, (1, 81)).ravel()
        self.K0 = sp.coo_matrix((Ke_all.ravel(), (rows, cols)), shape=(self.basis.N, self.basis.N)).tocsr()
        self.M0 = sp.coo_matrix((Me_all.ravel(), (rows, cols)), shape=(self.basis.N, self.basis.N)).tocsr()
        self.density = float(cell_cov.sum() / (self.n ** 3))
        self.setup_info = {
            "n": self.n,
            "s": self.s,
            "qsub": self.qsub,
            "n_cells": int(ne),
            "n_partial": int(len(part_idx)),
            "n_dofs_unconstrained": int(self.basis.N),
            "n_dofs_reduced": int(self.pairing.n_reduced),
            "n_slaves": int(self.pairing.n_slaves),
            "density": self.density,
            "pairing_audit": self.pairing.audit,
            "t_setup_s": round(time.perf_counter() - t0, 4),
        }

    def rigid_translation_basis(self) -> np.ndarray:
        N_unc = self.basis.N
        N_red = self.pairing.n_reduced
        comp_unc = np.full(N_unc, -1, dtype=np.int8)
        for c, ix in enumerate(self.basis.split_indices()):
            comp_unc[ix] = c
        comp_red = comp_unc[self.pairing.master_dofs]
        E_rig = np.zeros((N_red, 3), dtype=np.float64)
        for c in range(3):
            E_rig[comp_red == c, c] = 1.0
        return E_rig

    def reduced_matrices(self, k_rad: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any]]:
        t0 = time.perf_counter()
        P = self.pairing.prolongation(np.asarray(k_rad, dtype=np.float64))
        PH = P.conj().T.tocsr()
        K_raw = (PH @ self.K0 @ P).tocsr()
        M_raw = (PH @ self.M0 @ P).tocsr()
        K, M, mat_info = symmetrize_pencil(K_raw, M_raw)
        mat_info["density"] = self.density
        mat_info["t_reduce_s"] = round(time.perf_counter() - t0, 4)
        return K, M, mat_info


def skfem_rigid_translation_basis(model: SkfemBlochModel) -> np.ndarray:
    N_unc = model.basis.N
    N_red = model.pairing.n_reduced
    comp_unc = np.full(N_unc, -1, dtype=np.int8)
    for c, ix in enumerate(model.basis.split_indices()):
        comp_unc[ix] = c
    comp_red = comp_unc[model.pairing.master_dofs]
    E_rig = np.zeros((N_red, 3), dtype=np.float64)
    for c in range(3):
        E_rig[comp_red == c, c] = 1.0
    return E_rig


# ---------------------------------------------------------------------------
# Residual & M-orthonormalization helpers
# ---------------------------------------------------------------------------
def compute_residual_metrics(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    V: np.ndarray,
    lam: np.ndarray,
    fro_K: float,
    fro_M: float,
    absK: sp.csr_matrix | None = None,
    absM: sp.csr_matrix | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    KV = K @ V
    MV = M @ V
    R = KV - MV * lam[None, :]
    nR = np.linalg.norm(R, axis=0)
    nKV = np.linalg.norm(KV, axis=0)
    nV = np.linalg.norm(V, axis=0)
    rel_K = nR / np.maximum(nKV, 1e-300)
    be = nR / np.maximum((fro_K + np.abs(lam) * fro_M) * nV, 1e-300)
    if absK is None:
        absK = abs(K)
    if absM is None:
        absM = abs(M)
    absV = np.abs(V)
    denom_comp = np.linalg.norm(absK @ absV, axis=0) + np.abs(lam) * np.linalg.norm(absM @ absV, axis=0)
    comp_be = nR / np.maximum(denom_comp, 1e-300)
    cancel_scale = np.finfo(np.float64).eps * denom_comp / np.maximum(nKV, 1e-300)
    return R, rel_K, be, comp_be, cancel_scale, MV


def m_orthonormalize(
    M: sp.csr_matrix,
    Z: np.ndarray,
    Qs: list[np.ndarray],
    MQs: list[np.ndarray],
    drop_tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    N = M.shape[0]
    for _ in range(2):
        for Qb, MQb in zip(Qs, MQs):
            Z = Z - Qb @ (MQb.conj().T @ Z)
    MZ = M @ Z
    G = Z.conj().T @ MZ
    G = 0.5 * (G + G.conj().T)
    g, U = sla.eigh(G)
    g_max = float(np.max(g)) if len(g) else 0.0
    keep = g > drop_tol * max(g_max, 1e-300)
    if not np.any(keep):
        return np.zeros((N, 0), dtype=np.complex128), np.zeros((N, 0), dtype=np.complex128)
    W = U[:, keep] / np.sqrt(g[keep])[None, :]
    return Z @ W, MZ @ W


# ---------------------------------------------------------------------------
# Solver 1 (primary & alternate config): Tight Adaptive Active-Column Restarted
# M-Orthonormal Block Krylov with column-normalized 1-step shift-invert polish
# and explicit normwise + componentwise/unscaled stopping criteria (zero hidden
# stagnation exits). Supports MKL PARDISO tight OR independent SuperLU complex LU.
# ---------------------------------------------------------------------------
def block_krylov_tight(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nev: int,
    nu: float,
    k_rad: np.ndarray,
    sigma: float = -0.01,
    linear_backend: str = "pardiso",
    solver_name: str = "BlockKrylovTight",
    extra: int | None = None,
    m_krylov_max: int = 12,
    subspace_cap: int = 260,
    rtol_rel_K: float = 1e-12,
    rtol_be: float = 1e-14,
    rtol_comp_be: float = 5e-15,
    max_restarts: int = 50,
    seed: int = 7,
    rigid_f_tol: float = 1e-3,
    piv_eps: int = 13,
    auto_close_top_cluster: bool = True,
    cluster_rel_gap_tol: float = 1e-4,
    cluster_abs_gap_tol: float = 1e-9,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = int(K.shape[0])
    is_gamma = is_gamma_wavevector(k_rad)
    fro_K = float(np.linalg.norm(K.data))
    fro_M = float(np.linalg.norm(M.data))
    absK = abs(K)
    absM = abs(M)

    A_shift = (K - sigma * M).tocsr()
    if linear_backend == "pardiso":
        ps = PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)
        fac_stats = ps.factor(A_shift)
        solve_fn = ps.solve
        cleanup_fn = ps.free
        lin_label = "MKL_PARDISO_mtype-2_tight"
    elif linear_backend == "superlu":
        tf0 = time.perf_counter()
        lu = spla.splu(A_shift.tocsc().astype(np.complex128))
        t_fac = round(time.perf_counter() - tf0, 4)
        fac_stats = {
            "backend": "SciPy_SuperLU_complex_LU",
            "nnz_L": int(lu.L.nnz),
            "nnz_U": int(lu.U.nnz),
            "t_total_s": t_fac,
        }
        solve_fn = lambda B: lu.solve(np.asarray(B, dtype=np.complex128))
        cleanup_fn = lambda: None
        lin_label = "SciPy_SuperLU_complex_LU"
    else:
        raise ValueError(f"Unknown linear_backend: {linear_backend}")

    if extra is None:
        extra = max(16, nev // 2)
    p = min(nev + extra, N)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))

    t_eig0 = time.perf_counter()
    # Initial column-normalized shift-invert filter into range((K - sigma M)^{-1})
    X = solve_fn(M @ X)
    X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)[None, :]
    n_rhs_solves = int(p)

    lam_cur = np.zeros(p, dtype=np.float64)
    nev_eff = int(nev)
    rel_K = np.ones(nev_eff, dtype=np.float64)
    be = np.ones(nev_eff, dtype=np.float64)
    comp_be = np.ones(nev_eff, dtype=np.float64)
    cancel_scale = np.zeros(nev_eff, dtype=np.float64)
    U_nev = np.zeros((N, nev_eff), dtype=np.complex128)
    lam_nev = np.zeros(nev_eff, dtype=np.float64)
    stop_reason = "max_restarts"

    for it in range(1, max_restarts + 1):
        Qb, MQb = m_orthonormalize(M, X, [], [], drop_tol=1e-13)
        Qs, MQs = [Qb], [MQb]
        if it == 1:
            act_idx = np.arange(Qb.shape[1])
            m_this = 3
        else:
            f_prev = lam_to_f_star(lam_cur[:nev_eff], nu)
            nonrigid_prev = (f_prev > rigid_f_tol) if is_gamma else np.ones(nev_eff, dtype=bool)
            mode_ok_prev = (be <= rtol_be) & ((rel_K <= rtol_rel_K) | (comp_be <= rtol_comp_be))
            need = np.flatnonzero((~mode_ok_prev) & nonrigid_prev)
            buf_w = min(12, max(6, Qb.shape[1] - nev_eff))
            buf = np.arange(min(nev_eff, Qb.shape[1]), min(nev_eff + buf_w, Qb.shape[1]))
            act_idx = np.unique(np.concatenate([need, buf])).astype(int)
            if len(act_idx) == 0:
                act_idx = buf if len(buf) else np.arange(min(8, Qb.shape[1]))
            avail_vecs = max(subspace_cap - Qb.shape[1], 4 * len(act_idx))
            m_this = max(4, min(m_krylov_max, avail_vecs // max(len(act_idx), 1)))
        if p == N:
            m_this = 0

        cur_MQ = MQb[:, act_idx]
        for _ in range(m_this):
            if cur_MQ.shape[1] == 0:
                break
            Y = solve_fn(cur_MQ)
            n_rhs_solves += cur_MQ.shape[1]
            Z, MZ = m_orthonormalize(M, Y, Qs, MQs, drop_tol=1e-13)
            if Z.shape[1] == 0:
                break
            Qs.append(Z)
            MQs.append(MZ)
            cur_MQ = MZ

        Q = np.hstack(Qs)
        H = Q.conj().T @ (K @ Q)
        H = 0.5 * (H + H.conj().T)
        lam_all, V_sub = sla.eigh(H)
        p_take = min(p, len(lam_all))
        lam_cur = np.real(lam_all[:p_take])
        X = Q @ V_sub[:, :p_take]

        # Automatically close the top cluster if nev truncates inside a degenerate multiplet
        if auto_close_top_cluster and it >= 2:
            nev_new = int(nev)
            while nev_new < p_take:
                scale = max(abs(float(lam_cur[nev_new - 1])), abs(float(lam_cur[nev_new])))
                gap = float(lam_cur[nev_new] - lam_cur[nev_new - 1])
                if gap <= max(cluster_rel_gap_tol * scale, cluster_abs_gap_tol):
                    nev_new += 1
                else:
                    break
            nev_eff = nev_new

        # Column-normalized 1-step shift-invert subspace polish on the closed target block
        # (damps high-frequency Krylov-buffer noise without letting Gamma rigid modes swamp upper bands)
        U_pol = solve_fn(M @ X[:, :nev_eff])
        n_rhs_solves += nev_eff
        U_pol = U_pol / np.maximum(np.linalg.norm(U_pol, axis=0), 1e-300)[None, :]
        U_pol, _ = m_orthonormalize(M, U_pol, [], [], drop_tol=1e-15)
        if U_pol.shape[1] == nev_eff:
            H_pol = U_pol.conj().T @ (K @ U_pol)
            H_pol = 0.5 * (H_pol + H_pol.conj().T)
            w_pol, V_pol = sla.eigh(H_pol)
            lam_nev = np.real(w_pol)
            U_nev = U_pol @ V_pol
        else:
            U_nev, _ = m_orthonormalize(M, X[:, :nev_eff], [], [], drop_tol=1e-15)
            H_fin = U_nev.conj().T @ (K @ U_nev)
            H_fin = 0.5 * (H_fin + H_fin.conj().T)
            w_fin, V_fin = sla.eigh(H_fin)
            lam_nev = np.real(w_fin)
            U_nev = U_nev @ V_fin

        _, rel_K, be, comp_be, cancel_scale, _ = compute_residual_metrics(
            K, M, U_nev, lam_nev, fro_K, fro_M, absK=absK, absM=absM
        )
        X[:, :nev_eff] = U_nev
        lam_cur[:nev_eff] = lam_nev

        f_cur = lam_to_f_star(lam_nev, nu)
        nonrigid = (f_cur > rigid_f_tol) if is_gamma else np.ones(nev_eff, dtype=bool)
        rmax_nr = float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0
        rmax_rig_lam = float(np.max(np.abs(lam_nev[~nonrigid]))) if np.any(~nonrigid) else 0.0
        mode_ok = (be <= rtol_be) & ((rel_K <= rtol_rel_K) | (comp_be <= rtol_comp_be))
        if rmax_rig_lam <= 1e-11 and (not np.any(nonrigid) or bool(np.all(mode_ok[nonrigid]))):
            if rmax_nr <= rtol_rel_K:
                stop_reason = "converged_rel_K_and_be"
            else:
                stop_reason = "converged_comp_be_and_be"
            break

    t_eig1 = time.perf_counter()
    cleanup_fn()

    f_nev = lam_to_f_star(lam_nev, nu)
    nonrigid = (f_nev > rigid_f_tol) if is_gamma else np.ones(nev_eff, dtype=bool)
    lam_next = float(lam_cur[nev_eff]) if len(lam_cur) > nev_eff else None

    return {
        "solver": solver_name,
        "linear_backend": lin_label,
        "sigma": float(sigma),
        "seed": int(seed),
        "nev_requested": int(nev),
        "nev_certified_closed": int(nev_eff),
        "top_cluster_extended": bool(nev_eff > nev),
        "block_width": int(p),
        "m_krylov_max": int(m_krylov_max),
        "restarts": int(it),
        "n_rhs_solves": int(n_rhs_solves),
        "stop_reason": stop_reason,
        "lambda": lam_nev,
        "lambda_next": lam_next,
        "U": U_nev,
        "f_star": f_nev,
        "rel_res_K": rel_K,
        "backward_err": be,
        "comp_backward_err": comp_be,
        "float64_cancel_scale": cancel_scale,
        "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_backward_err_nonrigid": float(np.max(be[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_comp_backward_err_nonrigid": float(np.max(comp_be[nonrigid])) if np.any(nonrigid) else 0.0,
        "factor_stats": fac_stats,
        "timing_s": {
            "factor": fac_stats["t_total_s"],
            "eigensolve": round(t_eig1 - t_eig0, 4),
            "total": round(time.perf_counter() - t0, 4),
        },
    }


# ---------------------------------------------------------------------------
# Solver 2: Independent Classic Shift-Invert Block Subspace Iteration
# (supports SuperLU complex LU OR tight MKL PARDISO)
# ---------------------------------------------------------------------------
def block_subspace_tight(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nev: int,
    nu: float,
    k_rad: np.ndarray,
    sigma: float = -0.01,
    linear_backend: str = "pardiso",
    extra: int | None = None,
    rtol_rel_K: float = 1e-11,
    rtol_be: float = 1e-14,
    max_iters: int = 120,
    seed: int = 19,
    rigid_f_tol: float = 1e-3,
    piv_eps: int = 13,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = int(K.shape[0])
    is_gamma = is_gamma_wavevector(k_rad)
    fro_K = float(np.linalg.norm(K.data))
    fro_M = float(np.linalg.norm(M.data))

    A_shift = (K - sigma * M).tocsr()
    if linear_backend == "superlu":
        tf0 = time.perf_counter()
        lu = spla.splu(A_shift.tocsc().astype(np.complex128))
        t_fac = round(time.perf_counter() - tf0, 4)
        fac_stats = {"backend": "SciPy_SuperLU_complex_LU", "nnz_L": int(lu.L.nnz), "nnz_U": int(lu.U.nnz), "t_total_s": t_fac}
        solve_fn = lambda B: lu.solve(np.asarray(B, dtype=np.complex128))
        cleanup_fn = lambda: None
    elif linear_backend == "pardiso":
        ps = PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)
        fac_stats = ps.factor(A_shift)
        solve_fn = ps.solve
        cleanup_fn = ps.free
    else:
        raise ValueError(f"Unknown linear_backend: {linear_backend}")

    if extra is None:
        extra = max(16, nev // 2)
    p = min(nev + extra, N)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))
    X, MX = m_orthonormalize(M, X, [], [])

    t_eig0 = time.perf_counter()
    n_rhs_solves = 0
    lam_cur = np.zeros(p, dtype=np.float64)
    rel_K = np.ones(nev, dtype=np.float64)
    be = np.ones(nev, dtype=np.float64)
    hist_rel_K: list[float] = []
    stop_reason = "max_iters"
    be_floor_streak = 0

    for it in range(1, max_iters + 1):
        Y = solve_fn(MX)
        n_rhs_solves += MX.shape[1]
        Q, MQ = m_orthonormalize(M, Y, [], [])
        H = Q.conj().T @ (K @ Q)
        H = 0.5 * (H + H.conj().T)
        lam_all, V_sub = sla.eigh(H)
        lam_cur = np.real(lam_all)
        X = Q @ V_sub
        MX = MQ @ V_sub

        _, rel_K, be, _, _, _ = compute_residual_metrics(K, M, X[:, :nev], lam_cur[:nev], fro_K, fro_M)
        f_cur = lam_to_f_star(lam_cur[:nev], nu)
        nonrigid = (f_cur > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
        rmax_nr = float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0
        bemax_nr = float(np.max(be[nonrigid])) if np.any(nonrigid) else 0.0
        rmax_rig_lam = float(np.max(np.abs(lam_cur[:nev][~nonrigid]))) if np.any(~nonrigid) else 0.0
        hist_rel_K.append(rmax_nr)

        if rmax_nr <= rtol_rel_K and rmax_rig_lam <= 1e-11:
            stop_reason = "converged_rel_K"
            break
        opt_mask = nonrigid & (lam_cur[:nev] >= 0.05)
        opt_ok = (not np.any(opt_mask)) or (float(np.max(rel_K[opt_mask])) <= rtol_rel_K)
        if opt_ok and bemax_nr <= rtol_be and rmax_rig_lam <= 1e-11:
            be_floor_streak += 1
            if it >= 12 and be_floor_streak >= 3 and rmax_nr >= 0.95 * min(hist_rel_K[-4:-1]):
                stop_reason = "converged_backward_err_floor"
                break
        else:
            be_floor_streak = 0

    t_eig1 = time.perf_counter()
    cleanup_fn()

    U_nev = X[:, :nev]
    lam_nev = lam_cur[:nev]
    f_nev = lam_to_f_star(lam_nev, nu)
    nonrigid = (f_nev > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
    return {
        "solver": "BlockSubspaceTight",
        "linear_backend": "SciPy_SuperLU_complex_LU" if linear_backend == "superlu" else "MKL_PARDISO_mtype-2_tight",
        "sigma": float(sigma),
        "seed": int(seed),
        "block_width": int(p),
        "iters": int(it),
        "n_rhs_solves": int(n_rhs_solves),
        "stop_reason": stop_reason,
        "lambda": lam_nev,
        "U": U_nev,
        "f_star": f_nev,
        "rel_res_K": rel_K,
        "backward_err": be,
        "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_backward_err_nonrigid": float(np.max(be[nonrigid])) if np.any(nonrigid) else 0.0,
        "factor_stats": fac_stats,
        "timing_s": {
            "factor": fac_stats["t_total_s"],
            "eigensolve": round(t_eig1 - t_eig0, 4),
            "total": round(time.perf_counter() - t0, 4),
        },
    }


# ---------------------------------------------------------------------------
# Solver 3: Independent Single-Vector Shift-Invert Lanczos (SciPy ARPACK eigsh)
# ---------------------------------------------------------------------------
def arpack_shift_invert(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nev: int,
    nu: float,
    k_rad: np.ndarray,
    sigma: float = -0.01,
    tol: float = 1e-13,
    seed: int = 13,
    rigid_f_tol: float = 1e-3,
    piv_eps: int = 13,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = int(K.shape[0])
    is_gamma = is_gamma_wavevector(k_rad)
    fro_K = float(np.linalg.norm(K.data))
    fro_M = float(np.linalg.norm(M.data))

    Kc = K.astype(np.complex128)
    Mc = M.astype(np.complex128)
    ps = PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)
    fac_stats = ps.factor((Kc - sigma * Mc).tocsr())
    n_matvec = [0]

    def solve_op(x):
        n_matvec[0] += 1
        return ps.solve(x)

    op = spla.LinearOperator((N, N), matvec=solve_op, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    ncv = min(N - 1, max(2 * nev + 24, 60))

    t_eig0 = time.perf_counter()
    w, V = spla.eigsh(Kc, k=nev, M=Mc, sigma=sigma, OPinv=op, which="LM", tol=tol, ncv=ncv, v0=v0)
    t_eig1 = time.perf_counter()
    ps.free()

    order = np.argsort(np.real(w))
    lam_nev = np.real(w[order])
    U_nev = V[:, order]
    # Normalize columns in M-norm
    vMv = np.real(np.sum(U_nev.conj() * (Mc @ U_nev), axis=0))
    U_nev = U_nev / np.sqrt(np.maximum(vMv, 1e-300))[None, :]

    _, rel_K, be, comp_be, cancel_scale, _ = compute_residual_metrics(Kc, Mc, U_nev, lam_nev, fro_K, fro_M)
    f_nev = lam_to_f_star(lam_nev, nu)
    nonrigid = (f_nev > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
    return {
        "solver": "ARPACKShiftInvert",
        "linear_backend": "MKL_PARDISO_mtype-2_tight",
        "sigma": float(sigma),
        "seed": int(seed),
        "tol": float(tol),
        "ncv": int(ncv),
        "n_op_solves": int(n_matvec[0]),
        "lambda": lam_nev,
        "U": U_nev,
        "f_star": f_nev,
        "rel_res_K": rel_K,
        "backward_err": be,
        "comp_backward_err": comp_be,
        "float64_cancel_scale": cancel_scale,
        "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_backward_err_nonrigid": float(np.max(be[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_comp_backward_err_nonrigid": float(np.max(comp_be[nonrigid])) if np.any(nonrigid) else 0.0,
        "factor_stats": fac_stats,
        "timing_s": {
            "factor": fac_stats["t_total_s"],
            "eigensolve": round(t_eig1 - t_eig0, 4),
            "total": round(time.perf_counter() - t0, 4),
        },
    }


# ---------------------------------------------------------------------------
# Certified Indexed Sylvester-Inertia & Mass-Solve Bracketing Engine
# ---------------------------------------------------------------------------
def partition_clusters(
    lam: np.ndarray,
    rel_gap_tol: float = 1e-4,
    abs_gap_tol: float = 1e-9,
) -> list[tuple[int, int]]:
    """Partition ascending eigenvalues into contiguous clusters [(i0, i1), ...] (0-based inclusive)."""
    nev = len(lam)
    if nev == 0:
        return []
    clusters: list[tuple[int, int]] = []
    start = 0
    for i in range(nev - 1):
        scale = max(abs(float(lam[i])), abs(float(lam[i + 1])))
        gap = float(lam[i + 1] - lam[i])
        if gap > max(rel_gap_tol * scale, abs_gap_tol):
            clusters.append((start, i))
            start = i + 1
    clusters.append((start, nev - 1))
    return clusters


def certify_indexed_brackets(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    lam_nev: np.ndarray,
    U_nev: np.ndarray,
    lam_next: float | None,
    nu: float,
    k_rad: np.ndarray,
    E_rig: np.ndarray | None = None,
    expected_rigid_mass_vol: float = 1.0,
    cluster_rel_gap_tol: float = 1e-4,
    cluster_abs_gap_tol: float = 1e-9,
    rigid_f_tol: float = 1e-3,
    dense_lam_ref: np.ndarray | None = None,
    dense_lam_raw: np.ndarray | None = None,
    arpack_lam: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full mathematical verification of M SPD, mass solves, rigid/near-Gamma gating,
    two-sided Sylvester inertia counts for every cluster, and certified indexed Weyl/Parlett
    block M^{-1}-norm eigenvalue & frequency brackets."""
    t0 = time.perf_counter()
    N = int(K.shape[0])
    nev = int(len(lam_nev))
    is_gamma = is_gamma_wavevector(k_rad)
    fro_K = float(np.linalg.norm(K.data))
    fro_M = float(np.linalg.norm(M.data))

    # 1. Verify M positive-definiteness via tight Sylvester inertia (mtype=-2, piv_eps=14)
    psM_ind = PardisoHermitian2NTight(piv_eps=14, max_ir=2)
    m_inertia = psM_ind.factor(M)
    psM_ind.free()
    m_spd_ok = bool(
        m_inertia["n_neg_complex"] == 0
        and m_inertia["n_pos_complex"] == N
        and m_inertia["odd"] == 0
        and m_inertia["n_perturbed"] == 0
    )

    # 2. Factor M via SPD Cholesky (mtype=2) for exact mass solves M Z = R and error-bound backsolve M W = E
    psM_spd = PardisoHermitian2NSPD(max_ir=2)
    m_spd_fac = psM_spd.factor(M)

    # Normalize U_nev in M-norm and compute exact residuals
    MU_raw = M @ U_nev
    vMv = np.real(np.sum(U_nev.conj() * MU_raw, axis=0))
    U = U_nev / np.sqrt(np.maximum(vMv, 1e-300))[None, :]
    R, rel_K, be, comp_be, cancel_scale, MU = compute_residual_metrics(K, M, U, lam_nev, fro_K, fro_M)

    tm0 = time.perf_counter()
    Z = psM_spd.solve(R)
    E = M @ Z - R
    W = psM_spd.solve(E)  # exact second backsolve bounding ||M^{-1/2} E||_2!
    t_mass_solve = round(time.perf_counter() - tm0, 4)
    psM_spd.free()

    nR = np.linalg.norm(R, axis=0)
    nE = np.linalg.norm(E, axis=0)
    m_solve_rel_res = nE / np.maximum(nR, 1e-300)
    rHz = np.real(np.sum(R.conj() * Z, axis=0))
    eHw = np.real(np.sum(E.conj() * W, axis=0))
    rho_single_raw = np.sqrt(np.maximum(rHz, 0.0))
    delta_M_single = np.sqrt(np.maximum(eHw, 0.0))
    rho_single_cert = rho_single_raw + delta_M_single

    # 3. Rigid-body check at Gamma (or strict non-Gamma acoustic gating)
    f_nev = lam_to_f_star(lam_nev, nu)
    nonrigid_mask = (f_nev > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
    rigid_mask = ~nonrigid_mask
    rigid_audit: dict[str, Any] = {
        "is_gamma": bool(is_gamma),
        "n_rigid_found": int(np.sum(rigid_mask)),
        "max_rigid_abs_lambda": float(np.max(np.abs(lam_nev[rigid_mask]))) if np.any(rigid_mask) else None,
        "max_rigid_f_star": float(np.max(f_nev[rigid_mask])) if np.any(rigid_mask) else None,
    }
    if is_gamma and E_rig is not None:
        M_rig = np.real(E_rig.T @ (M @ E_rig))
        K_rig = np.real(E_rig.T @ (K @ E_rig))
        rigid_audit["M_rigid_max_abs_err_vs_vol_I"] = float(np.max(np.abs(M_rig - expected_rigid_mass_vol * np.eye(3))))
        rigid_audit["K_rigid_max_abs_err_vs_0"] = float(np.max(np.abs(K_rig)))
        rigid_audit["expected_rigid_mass_vol"] = float(expected_rigid_mass_vol)

    # 4. Partition clusters and choose two-sided Sylvester inertia shifts
    clusters = partition_clusters(lam_nev, rel_gap_tol=cluster_rel_gap_tol, abs_gap_tol=cluster_abs_gap_tol)
    shifts: list[tuple[str, float, int]] = []
    if is_gamma:
        shifts.append(("below_spectrum_neg", -0.01, 0))
    else:
        shifts.append(("below_spectrum_zero", 0.0, 0))

    for c_idx in range(len(clusters) - 1):
        i_hi = clusters[c_idx][1]
        i_lo_next = clusters[c_idx + 1][0]
        mid = 0.5 * (float(lam_nev[i_hi]) + float(lam_nev[i_lo_next]))
        shifts.append((f"after_cluster_{c_idx + 1}_band_{i_hi + 1}", mid, i_hi + 1))

    # Top boundary above cluster L (band nev)
    if lam_next is not None and lam_next > float(lam_nev[-1]) * (1.0 + 1e-4) + 1e-8:
        top_shift = 0.5 * (float(lam_nev[-1]) + float(lam_next))
    else:
        top_shift = float(lam_nev[-1]) * (1.0 + 1e-3) + 1e-6
    shifts.append((f"above_nev_{nev}", top_shift, nev))

    # Execute all Sylvester inertia counts reusing a single PARDISO symbolic pattern!
    ti0 = time.perf_counter()
    ps_in = PardisoHermitian2NTight(piv_eps=13, max_ir=2)
    inertia_records: list[dict[str, Any]] = []
    max_pardiso_mem_mib = max(m_inertia["pardiso_total_peak_mib"], m_spd_fac["pardiso_total_peak_mib"])
    for label, sig_val, exp_cnt in shifts:
        st = ps_in.factor((K - sig_val * M).tocsr())
        max_pardiso_mem_mib = max(max_pardiso_mem_mib, st["pardiso_total_peak_mib"])
        comp_cnt = int(np.sum(lam_nev < sig_val))
        rec = {
            "label": label,
            "sigma": float(sig_val),
            "f_star_shift": float(lam_to_f_star(sig_val, nu)) if sig_val >= 0.0 else None,
            "expected_count": int(exp_cnt),
            "n_neg_complex": int(st["n_neg_complex"]),
            "odd": int(st["odd"]),
            "n_perturbed": int(st["n_perturbed"]),
            "computed_below": comp_cnt,
            "mismatch": int(st["n_neg_complex"] - exp_cnt),
            "t_factor_s": st["t_total_s"],
        }
        if arpack_lam is not None:
            rec["arpack_below"] = int(np.sum(arpack_lam < sig_val))
            rec["arpack_mismatch"] = int(st["n_neg_complex"] - rec["arpack_below"])
        inertia_records.append(rec)
    ps_in.free()
    t_inertia = round(time.perf_counter() - ti0, 4)

    # 5. Certify each cluster via Parlett/Weyl block M^{-1}-norm theorem + two-sided inertia containment
    cluster_brackets: list[dict[str, Any]] = []
    mode_brackets: list[dict[str, Any]] = []
    for c_idx, (i0, i1) in enumerate(clusters):
        mult = i1 - i0 + 1
        Uc = U[:, i0 : i1 + 1]
        MUc = MU[:, i0 : i1 + 1]
        Rc = R[:, i0 : i1 + 1]
        Zc = Z[:, i0 : i1 + 1]
        Ec = E[:, i0 : i1 + 1]
        Wc = W[:, i0 : i1 + 1]

        Gm = Uc.conj().T @ MUc
        Gm = 0.5 * (Gm + Gm.conj().T)
        orth_def = float(np.linalg.norm(Gm - np.eye(mult), ord=2))

        Gr = Rc.conj().T @ Zc
        Gr = 0.5 * (Gr + Gr.conj().T)
        Ge = Ec.conj().T @ Wc
        Ge = 0.5 * (Ge + Ge.conj().T)
        rho_block_raw = float(np.sqrt(max(float(np.max(sla.eigvalsh(Gr))), 0.0)))
        delta_M_block = float(np.sqrt(max(float(np.max(sla.eigvalsh(Ge))), 0.0)))
        rho_block_cert = (rho_block_raw + delta_M_block) / float(np.sqrt(max(1.0 - orth_def, 0.5))) * (1.0 + 1e-6)

        in_lo = inertia_records[c_idx]
        in_hi = inertia_records[c_idx + 1]
        sig_lo = float(in_lo["sigma"])
        sig_hi = float(in_hi["sigma"])
        inertia_exact = bool(
            in_lo["mismatch"] == 0
            and in_hi["mismatch"] == 0
            and in_lo["odd"] == 0
            and in_hi["odd"] == 0
            and in_lo["n_perturbed"] == 0
            and in_hi["n_perturbed"] == 0
            and (in_hi["n_neg_complex"] - in_lo["n_neg_complex"]) == mult
        )

        lam_c_min = float(lam_nev[i0])
        lam_c_max = float(lam_nev[i1])
        is_rigid_cluster = bool(is_gamma and np.all(rigid_mask[i0 : i1 + 1]))
        contained_in_inertia = bool(
            inertia_exact
            and (sig_lo < lam_c_min - rho_block_cert)
            and (lam_c_max + rho_block_cert < sig_hi)
        )

        # Kato-Temple quadratic half-width for isolated singlets
        kt_halfwidth = None
        if mult == 1 and contained_in_inertia and not is_rigid_cluster:
            gap_lo = lam_c_min - sig_lo
            gap_hi = sig_hi - lam_c_max
            min_gap = min(gap_lo, gap_hi)
            if min_gap > rho_block_cert:
                kt_halfwidth = float((rho_block_cert ** 2) / min_gap)

        cb = {
            "cluster_index": c_idx + 1,
            "bands_1based": [i0 + 1, i1 + 1],
            "multiplicity": int(mult),
            "is_rigid_cluster": is_rigid_cluster,
            "lam_min": lam_c_min,
            "lam_max": lam_c_max,
            "f_star_min": float(f_nev[i0]),
            "f_star_max": float(f_nev[i1]),
            "sigma_lo": sig_lo,
            "sigma_hi": sig_hi,
            "inertia_count_lo": int(in_lo["n_neg_complex"]),
            "inertia_count_hi": int(in_hi["n_neg_complex"]),
            "inertia_exact": inertia_exact,
            "m_orthogonality_defect": orth_def,
            "rho_block_raw": rho_block_raw,
            "delta_M_block": delta_M_block,
            "delta_lam_cert": float(rho_block_cert),
            "kato_temple_delta_lam": kt_halfwidth,
            "contained_in_inertia_interval": contained_in_inertia,
            "certified_lam_interval": [lam_c_min - rho_block_cert, lam_c_max + rho_block_cert],
            "certified_f_star_interval": [
                float(lam_to_f_star(max(lam_c_min - rho_block_cert, 0.0), nu)),
                float(lam_to_f_star(max(lam_c_max + rho_block_cert, 0.0), nu)),
            ],
        }
        cluster_brackets.append(cb)

        for idx in range(i0, i1 + 1):
            l_val = float(lam_nev[idx])
            l_lo = l_val - rho_block_cert
            l_hi = l_val + rho_block_cert
            f_lo = float(lam_to_f_star(max(l_lo, 0.0), nu))
            f_hi = float(lam_to_f_star(max(l_hi, 0.0), nu))
            f_half = 0.5 * (f_hi - f_lo)
            mb: dict[str, Any] = {
                "band_1based": idx + 1,
                "cluster_index": c_idx + 1,
                "cluster_multiplicity": int(mult),
                "is_rigid": bool(rigid_mask[idx]),
                "lam": l_val,
                "f_star": float(f_nev[idx]),
                "rel_res_K": float(rel_K[idx]),
                "backward_err": float(be[idx]),
                "comp_backward_err": float(comp_be[idx]),
                "float64_cancel_scale": float(cancel_scale[idx]),
                "m_solve_rel_res": float(m_solve_rel_res[idx]),
                "rho_single_Minv": float(rho_single_cert[idx]),
                "delta_lam_cert": float(rho_block_cert),
                "certified_lam_lo": l_lo,
                "certified_lam_hi": l_hi,
                "certified_f_star_lo": f_lo,
                "certified_f_star_hi": f_hi,
                "certified_f_star_halfwidth": float(f_half),
                "certified_f_star_rel_halfwidth": float(f_half / max(float(f_nev[idx]), 1e-300)) if not rigid_mask[idx] else None,
                "kato_temple_delta_lam": kt_halfwidth,
                "certified": bool(contained_in_inertia),
            }
            if dense_lam_ref is not None:
                l_ref = float(dense_lam_ref[idx])
                mb["dense_lam_rayleigh_ref"] = l_ref
                mb["abs_lam_err_vs_dense_rayleigh"] = abs(l_val - l_ref)
                mb["dense_rayleigh_inside_certified_bracket"] = bool(l_lo <= l_ref <= l_hi)
            if dense_lam_raw is not None:
                l_raw = float(dense_lam_raw[idx])
                mb["dense_lam_raw_dsygvd"] = l_raw
                mb["abs_lam_err_vs_dense_raw"] = abs(l_val - l_raw)
                mb["dense_raw_inside_certified_bracket"] = bool(l_lo <= l_raw <= l_hi)
            mode_brackets.append(mb)

    # Summary aggregates
    nr_clusters = [c for c in cluster_brackets if not c["is_rigid_cluster"]]
    opt_modes = [m for m in mode_brackets if (not m["is_rigid"]) and (m["lam"] >= 0.05)]
    ac_modes = [m for m in mode_brackets if (not m["is_rigid"]) and (m["lam"] < 0.05)]
    all_dense_rq_contained = (
        all(m["dense_rayleigh_inside_certified_bracket"] for m in mode_brackets) if dense_lam_ref is not None else None
    )
    nr_modes = [m for m in mode_brackets if not m["is_rigid"]]
    rig_modes = [m for m in mode_brackets if m["is_rigid"]]
    all_nr_dense_rq_contained = (
        all(m["dense_rayleigh_inside_certified_bracket"] for m in nr_modes) if dense_lam_ref is not None else None
    )
    n_raw_dense_outside = (
        int(sum(1 for m in mode_brackets if not m["dense_raw_inside_certified_bracket"]))
        if dense_lam_raw is not None
        else None
    )
    all_rigid_zero_contained = (
        all(m["certified_lam_lo"] <= 0.0 <= m["certified_lam_hi"] for m in rig_modes) if rig_modes else True
    )

    return {
        "M_spd_inertia": {
            **m_inertia,
            "is_spd": m_spd_ok,
        },
        "M_spd_cholesky_factor": m_spd_fac,
        "mass_solve_summary": {
            "max_rel_res": float(np.max(m_solve_rel_res)),
            "max_delta_M_single": float(np.max(delta_M_single)),
            "min_rHz": float(np.min(rHz)),
            "t_mass_solve_s": t_mass_solve,
        },
        "rigid_audit": rigid_audit,
        "inertia_audits": inertia_records,
        "inertia_summary": {
            "n_shifts": len(inertia_records),
            "max_abs_mismatch": int(max(abs(r["mismatch"]) for r in inertia_records)),
            "n_odd": int(sum(1 for r in inertia_records if r["odd"] != 0)),
            "n_perturbed_total": int(sum(r["n_perturbed"] for r in inertia_records)),
            "all_shifts_exact": bool(
                all(r["mismatch"] == 0 and r["odd"] == 0 and r["n_perturbed"] == 0 for r in inertia_records)
            ),
            "arpack_max_abs_mismatch": (
                int(max(abs(r["arpack_mismatch"]) for r in inertia_records)) if arpack_lam is not None else None
            ),
            "t_inertia_s": t_inertia,
        },
        "cluster_brackets": cluster_brackets,
        "mode_brackets": mode_brackets,
        "bracket_summary": {
            "n_clusters": len(cluster_brackets),
            "cluster_multiplicities": [c["multiplicity"] for c in cluster_brackets],
            "max_m_orthogonality_defect": float(max(c["m_orthogonality_defect"] for c in cluster_brackets)),
            "all_nonrigid_clusters_contained": bool(all(c["contained_in_inertia_interval"] for c in nr_clusters)),
            "all_clusters_contained": bool(all(c["contained_in_inertia_interval"] for c in cluster_brackets)),
            "max_rel_f_halfwidth_optical": (
                float(max(m["certified_f_star_rel_halfwidth"] for m in opt_modes)) if opt_modes else None
            ),
            "max_abs_f_halfwidth_acoustic": (
                float(max(m["certified_f_star_halfwidth"] for m in ac_modes)) if ac_modes else None
            ),
            "all_dense_rayleigh_modes_inside_certified_brackets": all_dense_rq_contained,
            "all_nonrigid_dense_rayleigh_modes_inside_certified_brackets": all_nr_dense_rq_contained,
            "n_dense_raw_dsygvd_outside_certified_brackets": n_raw_dense_outside,
            "all_rigid_zero_inside_certified_brackets": all_rigid_zero_contained,
        },
        "max_pardiso_peak_mib": float(max_pardiso_mem_mib),
        "t_certify_total_s": round(time.perf_counter() - t0, 4),
    }
