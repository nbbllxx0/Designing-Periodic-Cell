"""Core independent eigensolver, real-symmetric N x N fast path, same-pencil assemblers,
indexed Sylvester-inertia / mass-norm bracketing (Methods A & B), competing-k inertia
screening, RAM safety gate, and atomic checkpointing for Task T20.

Strictly isolated under work/tasks/T20/. Never writes outside work/tasks/T20/.
Imports T01/skfem_bloch.py and T15/t15_solvers.py read-only; imports amm.geometry & amm.fem
read-only with bytecode disabled strictly for same-pencil occupancy/hex8i reproduction.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import psutil
import scipy.linalg as sla
import scipy.sparse as sp

T20_DIR = Path(__file__).resolve().parent
WORK_DIR = T20_DIR.parent.parent
T01_DIR = WORK_DIR / "tasks" / "T01"
T15_DIR = WORK_DIR / "tasks" / "T15"
REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")

for _p in (str(T01_DIR), str(T15_DIR), str(T20_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skfem_bloch as sb  # noqa: E402
import t15_solvers as t15  # noqa: E402
from t20_archive import is_real_vertex_k  # noqa: E402


# ---------------------------------------------------------------------------
# Resource guard & atomic JSON checkpointing
# ---------------------------------------------------------------------------
RSS_CEILING_GIB = 48.0
MIN_FREE_RAM_GIB = 16.0
PER_PENCIL_CAP_S = 2700.0


def memory_snapshot() -> dict[str, float]:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    return {
        "rss_gib": round(mi.rss / (1024 ** 3), 3),
        "peak_wset_gib": round(getattr(mi, "peak_wset", mi.rss) / (1024 ** 3), 3),
        "sys_avail_gib": round(vm.available / (1024 ** 3), 3),
        "sys_total_gib": round(vm.total / (1024 ** 3), 3),
    }


def check_ram_gate(context: str = "") -> tuple[bool, dict[str, float]]:
    snap = memory_snapshot()
    ok = (snap["rss_gib"] < RSS_CEILING_GIB) and (snap["sys_avail_gib"] >= MIN_FREE_RAM_GIB)
    if not ok:
        print(
            f"[RAM GATE BLOCK] {context}: rss={snap['rss_gib']:.2f} GiB (cap {RSS_CEILING_GIB}), "
            f"avail={snap['sys_avail_gib']:.2f} GiB (min {MIN_FREE_RAM_GIB})",
            flush=True,
        )
    return ok, snap


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=_json_default)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Real-Symmetric N x N PARDISO wrappers (exact fast path for k in {0, pi}^3)
# ---------------------------------------------------------------------------
def real_sym_upper(A: sp.csr_matrix) -> sp.csr_matrix:
    """Upper triangular CSR of a strictly real-symmetric matrix with explicit diagonal."""
    N = int(A.shape[0])
    Ar = A.real.tocsr()
    Ar = (0.5 * (Ar + Ar.T)).tocsr()
    U = sp.triu(Ar, format="csr")
    # Ensure every diagonal entry is explicitly present in the CSR pattern for PARDISO
    diag_zero = sp.diags(np.zeros(N, dtype=np.float64), format="csr")
    U = (U + diag_zero).tocsr()
    U.sort_indices()
    return U


def is_strictly_real_pencil(K: sp.csr_matrix, M: sp.csr_matrix, tol: float = 1e-14) -> tuple[bool, float, float]:
    maxK = float(np.abs(K.data).max()) if K.nnz else 0.0
    maxM = float(np.abs(M.data).max()) if M.nnz else 0.0
    imK = float(np.abs(K.data.imag).max()) if (K.nnz and np.iscomplexobj(K.data)) else 0.0
    imM = float(np.abs(M.data.imag).max()) if (M.nnz and np.iscomplexobj(M.data)) else 0.0
    relK = imK / max(maxK, 1e-300)
    relM = imM / max(maxM, 1e-300)
    return bool(relK <= tol and relM <= tol), relK, relM


class PardisoRealSymNTight:
    """Direct LDL^T factorization, exact Sylvester inertia, and multi-RHS solve for real symmetric N x N
    via MKL PARDISO mtype=-2 with tight pivoting/scaling (~4x lower RAM/time than complex 2N)."""

    def __init__(self, piv_eps: int = 13, max_ir: int = 2):
        self.piv_eps = int(piv_eps)
        self.max_ir = int(max_ir)
        self.solver = t15._init_pardiso_solver(mtype=-2, piv_eps=self.piv_eps, max_ir=self.max_ir)
        self._U: sp.csr_matrix | None = None
        self._N: int = 0
        self._pattern: tuple[np.ndarray, np.ndarray] | None = None

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        U = real_sym_upper(A)
        same_pat = (
            self._pattern is not None
            and len(self._pattern[0]) == len(U.indptr)
            and len(self._pattern[1]) == len(U.indices)
            and np.array_equal(self._pattern[0], U.indptr)
            and np.array_equal(self._pattern[1], U.indices)
        )
        dummy = np.zeros(self._N, dtype=np.float64)
        t_sym = 0.0
        if not same_pat:
            ts = time.perf_counter()
            self.solver.set_phase(11)
            self.solver._call_pardiso(U, dummy)
            t_sym = time.perf_counter() - ts
            self._pattern = (U.indptr.copy(), U.indices.copy())
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(U, dummy)
        t_num = time.perf_counter() - tn
        self._U = U

        n_pos = int(self.solver.get_iparm(22))
        n_neg = int(self.solver.get_iparm(23))
        n_pert = int(self.solver.get_iparm(14))
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "mtype": -2,
            "mode": "real_sym_N",
            "piv_eps_exp": self.piv_eps,
            "n_complex": self._N,
            "n_real2n": self._N,
            "nnz_upper_2n": int(U.nnz),
            "n_pos_2n": n_pos,
            "n_neg_2n": n_neg,
            "n_pos_complex": n_pos,
            "n_neg_complex": n_neg,
            "odd": 0,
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
        assert self._U is not None
        B_arr = np.asarray(B)
        is_c = np.iscomplexobj(B_arr)
        self.solver.set_phase(33)
        if B_arr.ndim == 1:
            if not is_c:
                rhs = np.ascontiguousarray(B_arr, dtype=np.float64)
                return np.asarray(self.solver._call_pardiso(self._U, rhs), dtype=np.float64).ravel()
            yr = np.asarray(self.solver._call_pardiso(self._U, np.ascontiguousarray(B_arr.real, dtype=np.float64)), dtype=np.float64).ravel()
            yi = np.asarray(self.solver._call_pardiso(self._U, np.ascontiguousarray(B_arr.imag, dtype=np.float64)), dtype=np.float64).ravel()
            return yr + 1j * yi
        if not is_c:
            rhs = np.asfortranarray(B_arr, dtype=np.float64)
            return np.asarray(self.solver._call_pardiso(self._U, rhs), dtype=np.float64)
        yr = np.asarray(self.solver._call_pardiso(self._U, np.asfortranarray(B_arr.real, dtype=np.float64)), dtype=np.float64)
        yi = np.asarray(self.solver._call_pardiso(self._U, np.asfortranarray(B_arr.imag, dtype=np.float64)), dtype=np.float64)
        return yr + 1j * yi

    def free(self):
        self.solver.free_memory(everything=True)
        self._U = None
        self._pattern = None


class PardisoRealSymNSPD:
    """Direct SPD Cholesky factorization and multi-RHS solve for real SPD N x N via MKL PARDISO mtype=2."""

    def __init__(self, max_ir: int = 2):
        self.max_ir = int(max_ir)
        self.solver = t15._init_pardiso_solver(mtype=2, max_ir=self.max_ir)
        self._U: sp.csr_matrix | None = None
        self._N: int = 0

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        U = real_sym_upper(A)
        dummy = np.zeros(self._N, dtype=np.float64)
        ts = time.perf_counter()
        self.solver.set_phase(11)
        self.solver._call_pardiso(U, dummy)
        t_sym = time.perf_counter() - ts
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(U, dummy)
        t_num = time.perf_counter() - tn
        self._U = U
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "mtype": 2,
            "mode": "real_sym_N",
            "n_complex": self._N,
            "n_real2n": self._N,
            "nnz_upper_2n": int(U.nnz),
            "n_perturbed": int(self.solver.get_iparm(14)),
            "pardiso_total_peak_mib": round(max(peak_sym_kb, perm_sym_kb + num_mem_kb) / 1024.0, 2),
            "t_symbolic_s": round(t_sym, 4),
            "t_numeric_s": round(t_num, 4),
            "t_total_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        assert self._U is not None
        B_arr = np.asarray(B)
        is_c = np.iscomplexobj(B_arr)
        self.solver.set_phase(33)
        if B_arr.ndim == 1:
            if not is_c:
                return np.asarray(self.solver._call_pardiso(self._U, np.ascontiguousarray(B_arr, dtype=np.float64)), dtype=np.float64).ravel()
            yr = np.asarray(self.solver._call_pardiso(self._U, np.ascontiguousarray(B_arr.real, dtype=np.float64)), dtype=np.float64).ravel()
            yi = np.asarray(self.solver._call_pardiso(self._U, np.ascontiguousarray(B_arr.imag, dtype=np.float64)), dtype=np.float64).ravel()
            return yr + 1j * yi
        if not is_c:
            return np.asarray(self.solver._call_pardiso(self._U, np.asfortranarray(B_arr, dtype=np.float64)), dtype=np.float64)
        yr = np.asarray(self.solver._call_pardiso(self._U, np.asfortranarray(B_arr.real, dtype=np.float64)), dtype=np.float64)
        yi = np.asarray(self.solver._call_pardiso(self._U, np.asfortranarray(B_arr.imag, dtype=np.float64)), dtype=np.float64)
        return yr + 1j * yi

    def free(self):
        self.solver.free_memory(everything=True)
        self._U = None


# ---------------------------------------------------------------------------
# Same-pencil model builders (Exact-box Q2, Shared-voxel FCM Q2, Q1 fcm_id, AMM hex8i)
# ---------------------------------------------------------------------------
def cube_bars_axes_historical(c: float, w: float, n: int) -> np.ndarray:
    """Exact copy of scripts/verify/dolfinx/bloch_dolfinx.py:cube_bars_axes(c, w, n)."""
    b = np.unique(np.round([0.0, (1.0 - c) / 2.0, (1.0 - w) / 2.0, (1.0 + w) / 2.0, (1.0 + c) / 2.0, 1.0], 12))
    pts = [0.0]
    for a, bb in zip(b[:-1], b[1:]):
        m = max(1, int(round((bb - a) * n)))
        pts += list(np.linspace(a, bb, m + 1)[1:])
    ax = np.array(pts, dtype=np.float64)
    ax[0] = 0.0
    ax[-1] = 1.0
    return ax


class ExactBoxQ2Model:
    """Exact historical cube_bars_axes(c, w, n) Q2 hexahedral Bloch model matching DOLFINx exact."""

    def __init__(self, c: float, w: float, n: int, nu: float):
        t0 = time.perf_counter()
        self.c = float(c)
        self.w = float(w)
        self.n = int(n)
        self.nu = float(nu)
        ax = cube_bars_axes_historical(self.c, self.w, self.n)
        ctr = 0.5 * (ax[:-1] + ax[1:]) - 0.5
        X, Y, Z = np.meshgrid(ctr, ctr, ctr, indexing="ij")
        A = [np.abs(X), np.abs(Y), np.abs(Z)]
        core = (A[0] <= self.c / 2.0) & (A[1] <= self.c / 2.0) & (A[2] <= self.c / 2.0)
        bars = (
            ((A[1] <= self.w / 2.0) & (A[2] <= self.w / 2.0))
            | ((A[0] <= self.w / 2.0) & (A[2] <= self.w / 2.0))
            | ((A[0] <= self.w / 2.0) & (A[1] <= self.w / 2.0))
        )
        solid = core | bars
        self.axes = ax
        self.mesh = sb.make_graded_hex_mesh(ax, ax, ax, solid_mask=solid)
        self.model = sb.SkfemBlochModel(self.mesh, element_kind="hex2", nu=self.nu, intorder=6)
        dh = np.diff(ax)
        self.density = float(self.c ** 3 + 3.0 * (1.0 - self.c) * (self.w ** 2))
        self.setup_info = {
            "model": "exact_Q2",
            "c": self.c,
            "w": self.w,
            "n": self.n,
            "nu": self.nu,
            "cells_per_axis": int(len(ax) - 1),
            "n_cells": int(self.mesh.nelements),
            "h_max": float(dh.max()),
            "h_min": float(dh.min()),
            "n_dofs_unconstrained": int(self.model.basis.N),
            "n_dofs_reduced": int(self.model.pairing.n_reduced),
            "n_slaves": int(self.model.pairing.n_slaves),
            "density": self.density,
            "t_setup_s": round(time.perf_counter() - t0, 4),
        }

    def rigid_translation_basis(self) -> np.ndarray:
        return t15.skfem_rigid_translation_basis(self.model)

    def reduced_matrices(self, k_rad: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any]]:
        t0 = time.perf_counter()
        K, M, raw_info = self.model.reduced_matrices(np.asarray(k_rad, dtype=np.float64))
        mat_info = dict(raw_info)
        mat_info["density"] = self.density
        mat_info["t_reduce_s"] = round(time.perf_counter() - t0, 4)
        return K, M, mat_info


def export_or_load_fcm_arrays(case: str, spec: dict[str, Any], n: int, fcm_hist_info: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load cached (cov, sub) under tasks/T20/inputs/ or export strictly read-only from amm.geometry.design_cell."""
    inp_dir = T20_DIR / "inputs"
    inp_dir.mkdir(parents=True, exist_ok=True)
    npz_path = inp_dir / f"fcm_{case}_n{n}.npz"
    meta_path = inp_dir / f"fcm_{case}_n{n}.json"
    if npz_path.exists() and meta_path.exists():
        d = np.load(npz_path)
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        return d["cov"], d["sub"], meta

    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    from amm import geometry as amm_geometry  # noqa: E402

    cov, sub, info = amm_geometry.design_cell(spec, int(n))
    n_cells = int((cov > 0).sum())
    n_partial = int(((cov > 0) & (cov < 1.0 - 1e-12)).sum())
    s = int(sub.shape[1])
    density = float(info["density"])

    audit: dict[str, Any] = {
        "case": case,
        "n": int(n),
        "s": s,
        "n_cells": n_cells,
        "n_partial": n_partial,
        "density": density,
        "percolates": [bool(x) for x in info["percolates"]],
    }
    if fcm_hist_info is not None:
        d_diff = abs(density - float(fcm_hist_info["density"]))
        exact_match = bool(
            n_cells == int(fcm_hist_info["n_cells"])
            and n_partial == int(fcm_hist_info["n_partial"])
            and s == int(fcm_hist_info["s"])
            and d_diff <= 1e-14
        )
        audit["historical_fcm_info"] = fcm_hist_info
        audit["density_abs_diff"] = float(d_diff)
        audit["exact_match_historical_fcm_info"] = exact_match
        if not exact_match:
            raise RuntimeError(f"FCM occupancy mismatch for {case} n={n}: {audit}")

    np.savez_compressed(npz_path, cov=cov, sub=sub)
    save_checkpoint_atomic(meta_path, audit)
    return cov, sub, audit


class AmmHex8iModel:
    """Exact read-only wrapper around amm.certify._mesh(spec, n, nu, phase=phase) for checker pencils."""

    def __init__(self, spec: dict[str, Any], n: int, nu: float, phase: float = 0.0):
        t0 = time.perf_counter()
        if str(REPO_ROOT) not in sys.path:
            sys.path.append(str(REPO_ROOT))
        from amm import fem as amm_fem  # noqa: E402
        from amm import geometry as amm_geometry  # noqa: E402

        self.spec = spec
        self.n = int(n)
        self.nu = float(nu)
        self.phase = float(phase)
        cov, sub, info = amm_geometry.design_cell(spec, self.n, phase=self.phase)
        self.mesh = amm_fem.build_mesh(cov, sub=sub, nu=self.nu)
        self.density = float(info["density"])
        self.setup_info = {
            "model": "amm_hex8i",
            "n": self.n,
            "nu": self.nu,
            "phase": self.phase,
            "element": str(getattr(amm_fem, "ELEMENT", "hex8i")),
            "n_cells": int(self.mesh.ne),
            "n_dofs_reduced": int(self.mesh.ndof),
            "density": self.density,
            "t_setup_s": round(time.perf_counter() - t0, 4),
        }

    def rigid_translation_basis(self) -> np.ndarray:
        N = int(self.mesh.ndof)
        E_rig = np.zeros((N, 3), dtype=np.float64)
        for c in range(3):
            E_rig[c::3, c] = 1.0
        return E_rig

    def reduced_matrices(self, k_rad: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any]]:
        t0 = time.perf_counter()
        k_arr = np.asarray(k_rad, dtype=np.float64)
        K_raw = self.mesh.assemble("K", k_arr).tocsr()
        M_raw = self.mesh.assemble("M", k_arr).tocsr()
        K, M, mat_info = t15.symmetrize_pencil(K_raw, M_raw)
        mat_info["density"] = self.density
        mat_info["t_reduce_s"] = round(time.perf_counter() - t0, 4)
        return K, M, mat_info


def reconstruct_k37(arch: dict[str, Any]) -> np.ndarray:
    """Reconstruct the frozen archived 37-point checker k-set (path + interior + archived adversarial).

    Note: In the released checker (`amm/certify.py:396-400`), the 6 GPU-searched adversarial
    wave-vector coordinates were serialized rounded to four decimal places in `k/pi`
    (`np.round(adv["ks"] / np.pi, 4)`). Both `ks_37_exact` (from `dolfinx/inputs/<case>.json`)
    and `adversarial_ks_over_pi` (from archived certificates) reflect those archived 4-decimal
    coordinates; exact identity with transient unrounded search coordinates is not preserved
    in the archive.
    """
    if arch.get("ks_37_exact") is not None:
        return np.asarray(arch["ks_37_exact"], dtype=np.float64)
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    from amm import bloch as amm_bloch  # noqa: E402

    ks_path, _ = amm_bloch.kpath(4)
    ks_int = amm_bloch.ibz_interior(10, seed=0)
    adv_over_pi = arch["amm"].get("adversarial_ks_over_pi") or []
    parts = [ks_path, ks_int]
    if len(adv_over_pi) > 0:
        parts.append(np.asarray(adv_over_pi, dtype=np.float64) * np.pi)
    return np.vstack(parts)


# ---------------------------------------------------------------------------
# Residual & M-orthonormalization helpers (real & complex)
# ---------------------------------------------------------------------------
def _m_orth(
    M: sp.csr_matrix,
    Z: np.ndarray,
    Qs: list[np.ndarray],
    MQs: list[np.ndarray],
    drop_tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    N = M.shape[0]
    dt = Z.dtype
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
        return np.zeros((N, 0), dtype=dt), np.zeros((N, 0), dtype=dt)
    W = U[:, keep] / np.sqrt(g[keep])[None, :]
    return Z @ W, MZ @ W


def _mode_acceptance_mask(
    rel_K: np.ndarray,
    be: np.ndarray,
    comp_be: np.ndarray,
    cancel_scale: np.ndarray,
    rtol_rel_K_target: float = 1e-12,
    rtol_rel_K_accept: float = 1e-11,
    rtol_be: float = 1e-14,
    rtol_comp_be: float = 5e-15,
    strict_target: bool = True,
) -> np.ndarray:
    """Exact Section 4.2 acceptance criterion (zero hidden stagnation exits)."""
    meaningful = cancel_scale < rtol_rel_K_accept
    if strict_target:
        # Target 1e-12 when well above float64 cancel floor, else 2*cancel_scale capped at 5e-12
        rel_tol = np.minimum(0.5 * rtol_rel_K_accept, np.maximum(rtol_rel_K_target, 2.5 * cancel_scale))
    else:
        rel_tol = np.full_like(rel_K, rtol_rel_K_accept)
    ok_meaningful = (be <= rtol_be) & (rel_K <= rel_tol)
    ok_cancel_limited = (be <= rtol_be) & ((rel_K <= rtol_rel_K_accept) | (comp_be <= rtol_comp_be))
    return np.where(meaningful, ok_meaningful, ok_cancel_limited)


# ---------------------------------------------------------------------------
# Method A: Full-window tight block Krylov + two-sided Sylvester inertia + block M^{-1} radius
# Supports verified real-symmetric N x N fast path for real vertex k in {0, pi}^3
# ---------------------------------------------------------------------------
def solve_and_certify_method_a(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nev: int,
    nu: float,
    k_rad: np.ndarray,
    E_rig: np.ndarray | None = None,
    expected_rigid_mass_vol: float = 1.0,
    sigma: float = -0.01,
    use_real_fastpath: bool = True,
    max_restarts: int = 50,
    seed: int = 7,
    piv_eps: int = 13,
    rigid_f_tol: float = 1e-3,
    auto_close_top_cluster: bool = True,
    cluster_rel_gap_tol: float = 1e-4,
    cluster_abs_gap_tol: float = 1e-9,
    time_cap_s: float = PER_PENCIL_CAP_S,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    N = int(K.shape[0])
    is_gamma = sb.is_gamma_wavevector(k_rad)
    strictly_real, rel_im_K, rel_im_M = is_strictly_real_pencil(K, M)
    use_real = bool(use_real_fastpath and is_real_vertex_k(k_rad) and strictly_real)

    if use_real:
        Ks = (0.5 * (K.real + K.real.T)).tocsr()
        Ms = (0.5 * (M.real + M.real.T)).tocsr()
        Ks.sort_indices()
        Ms.sort_indices()
    else:
        Ks, Ms = K, M

    fro_K = float(np.linalg.norm(Ks.data))
    fro_M = float(np.linalg.norm(Ms.data))
    absK = abs(Ks)
    absM = abs(Ms)

    # Factor (K - sigma M)
    ps = PardisoRealSymNTight(piv_eps=piv_eps, max_ir=2) if use_real else t15.PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)
    fac_stats = ps.factor((Ks - sigma * Ms).tocsr())
    max_pardiso_mem_mib = float(fac_stats["pardiso_total_peak_mib"])

    extra = max(16, nev // 2)
    p = min(nev + extra, N)
    rng = np.random.default_rng(seed)
    if use_real:
        X = rng.standard_normal((N, p))
    else:
        X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))

    t_eig0 = time.perf_counter()
    X = ps.solve(Ms @ X)
    X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)[None, :]
    n_rhs_solves = int(p)

    lam_cur = np.zeros(p, dtype=np.float64)
    nev_eff = int(nev)
    rel_K = np.ones(nev_eff, dtype=np.float64)
    be = np.ones(nev_eff, dtype=np.float64)
    comp_be = np.ones(nev_eff, dtype=np.float64)
    cancel_scale = np.zeros(nev_eff, dtype=np.float64)
    U_nev = np.zeros((N, nev_eff), dtype=X.dtype)
    lam_nev = np.zeros(nev_eff, dtype=np.float64)
    stop_reason = "max_restarts"
    subspace_cap = 260
    m_krylov_max = 12

    for it in range(1, max_restarts + 1):
        if time.perf_counter() - t0 > time_cap_s:
            stop_reason = "time_cap_exceeded"
            break
        Qb, MQb = _m_orth(Ms, X, [], [], drop_tol=1e-13)
        Qs, MQs = [Qb], [MQb]
        if it == 1:
            act_idx = np.arange(Qb.shape[1])
            m_this = 3
        else:
            f_prev = sb.lam_to_f_star(lam_cur[:nev_eff], nu)
            nonrigid_prev = (f_prev > rigid_f_tol) if is_gamma else np.ones(nev_eff, dtype=bool)
            mode_ok_prev = _mode_acceptance_mask(rel_K, be, comp_be, cancel_scale, strict_target=True)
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
            Y = ps.solve(cur_MQ)
            n_rhs_solves += cur_MQ.shape[1]
            Z, MZ = _m_orth(Ms, Y, Qs, MQs, drop_tol=1e-13)
            if Z.shape[1] == 0:
                break
            Qs.append(Z)
            MQs.append(MZ)
            cur_MQ = MZ

        Q = np.hstack(Qs)
        H = Q.conj().T @ (Ks @ Q)
        H = 0.5 * (H + H.conj().T)
        lam_all, V_sub = sla.eigh(H)
        p_take = min(p, len(lam_all))
        lam_cur = np.real(lam_all[:p_take])
        X = Q @ V_sub[:, :p_take]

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

        # 1-step column-normalized shift-invert subspace polish
        U_pol = ps.solve(Ms @ X[:, :nev_eff])
        n_rhs_solves += nev_eff
        U_pol = U_pol / np.maximum(np.linalg.norm(U_pol, axis=0), 1e-300)[None, :]
        U_pol, _ = _m_orth(Ms, U_pol, [], [], drop_tol=1e-15)
        if U_pol.shape[1] == nev_eff:
            H_pol = U_pol.conj().T @ (Ks @ U_pol)
            H_pol = 0.5 * (H_pol + H_pol.conj().T)
            w_pol, V_pol = sla.eigh(H_pol)
            lam_nev = np.real(w_pol)
            U_nev = U_pol @ V_pol
        else:
            U_nev, _ = _m_orth(Ms, X[:, :nev_eff], [], [], drop_tol=1e-15)
            H_fin = U_nev.conj().T @ (Ks @ U_nev)
            H_fin = 0.5 * (H_fin + H_fin.conj().T)
            w_fin, V_fin = sla.eigh(H_fin)
            lam_nev = np.real(w_fin)
            U_nev = U_nev @ V_fin

        _, rel_K, be, comp_be, cancel_scale, _ = t15.compute_residual_metrics(
            Ks, Ms, U_nev, lam_nev, fro_K, fro_M, absK=absK, absM=absM
        )
        X[:, :nev_eff] = U_nev
        lam_cur[:nev_eff] = lam_nev

        f_cur = sb.lam_to_f_star(lam_nev, nu)
        nonrigid = (f_cur > rigid_f_tol) if is_gamma else np.ones(nev_eff, dtype=bool)
        rmax_rig_lam = float(np.max(np.abs(lam_nev[~nonrigid]))) if np.any(~nonrigid) else 0.0
        mode_ok = _mode_acceptance_mask(rel_K, be, comp_be, cancel_scale, strict_target=(it <= 12))
        if rmax_rig_lam <= 1e-11 and (not np.any(nonrigid) or bool(np.all(mode_ok[nonrigid]))):
            stop_reason = "converged_strict"
            break

    t_eig1 = time.perf_counter()
    ps.free()

    lam_next = float(lam_cur[nev_eff]) if len(lam_cur) > nev_eff else None
    cert = _certify_clusters_unified(
        Ks,
        Ms,
        lam_nev,
        U_nev,
        lam_next,
        nu=nu,
        k_rad=k_rad,
        use_real=use_real,
        E_rig=E_rig,
        expected_rigid_mass_vol=expected_rigid_mass_vol,
        cluster_rel_gap_tol=cluster_rel_gap_tol,
        cluster_abs_gap_tol=cluster_abs_gap_tol,
        rigid_f_tol=rigid_f_tol,
        piv_eps=piv_eps,
    )
    max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(cert["max_pardiso_peak_mib"]))

    f_nev = sb.lam_to_f_star(lam_nev, nu)
    nonrigid = (f_nev > rigid_f_tol) if is_gamma else np.ones(nev_eff, dtype=bool)
    mode_accept_all = _mode_acceptance_mask(rel_K, be, comp_be, cancel_scale, strict_target=False)
    all_nr_tol_ok = bool(np.all(mode_accept_all[nonrigid])) if np.any(nonrigid) else True
    gamma_rig_ok = (
        (cert["rigid_audit"]["n_rigid_found"] == 3 and (cert["rigid_audit"]["max_rigid_abs_lambda"] or 0.0) <= 1e-11)
        if is_gamma
        else (cert["rigid_audit"]["n_rigid_found"] == 0)
    )
    qualified = bool(
        stop_reason == "converged_strict"
        and all_nr_tol_ok
        and gamma_rig_ok
        and cert["M_spd_inertia"]["is_spd"]
        and cert["inertia_summary"]["all_shifts_exact"]
        and cert["bracket_summary"]["all_nonrigid_clusters_contained"]
    )

    return {
        "method": "MethodA_real_N" if use_real else "MethodA_complex_2N",
        "use_real_fastpath": use_real,
        "pencil_imag_rel_K": rel_im_K,
        "pencil_imag_rel_M": rel_im_M,
        "sigma": float(sigma),
        "nev_requested": int(nev),
        "nev_certified_closed": int(nev_eff),
        "restarts": int(it),
        "n_rhs_solves": int(n_rhs_solves),
        "stop_reason": stop_reason,
        "all_nonrigid_tol_ok": all_nr_tol_ok,
        "gamma_rigid_ok": gamma_rig_ok,
        "qualified": qualified,
        "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_backward_err_nonrigid": float(np.max(be[nonrigid])) if np.any(nonrigid) else 0.0,
        "max_comp_backward_err_nonrigid": float(np.max(comp_be[nonrigid])) if np.any(nonrigid) else 0.0,
        "factor_stats": fac_stats,
        "certification": cert,
        "max_pardiso_peak_mib": max_pardiso_mem_mib,
        "timing_s": {
            "factor": fac_stats["t_total_s"],
            "eigensolve": round(t_eig1 - t_eig0, 4),
            "certify": cert["t_certify_total_s"],
            "total": round(time.perf_counter() - t0, 4),
        },
        "mem_post": memory_snapshot(),
    }


def _certify_clusters_unified(
    Ks: sp.csr_matrix,
    Ms: sp.csr_matrix,
    lam_nev: np.ndarray,
    U_nev: np.ndarray,
    lam_next: float | None,
    nu: float,
    k_rad: np.ndarray,
    use_real: bool,
    E_rig: np.ndarray | None = None,
    expected_rigid_mass_vol: float = 1.0,
    cluster_rel_gap_tol: float = 1e-4,
    cluster_abs_gap_tol: float = 1e-9,
    rigid_f_tol: float = 1e-3,
    piv_eps: int = 13,
) -> dict[str, Any]:
    """Unified T15 certification (real N x N or complex 2N) + Section 4.2 positive-lower-bound validation."""
    t0 = time.perf_counter()
    N = int(Ks.shape[0])
    nev = int(len(lam_nev))
    is_gamma = sb.is_gamma_wavevector(k_rad)
    fro_K = float(np.linalg.norm(Ks.data))
    fro_M = float(np.linalg.norm(Ms.data))

    # 1. Verify M SPD via tight inertia (piv_eps=14)
    psM_ind = PardisoRealSymNTight(piv_eps=14, max_ir=2) if use_real else t15.PardisoHermitian2NTight(piv_eps=14, max_ir=2)
    m_inertia = psM_ind.factor(Ms)
    psM_ind.free()
    m_spd_ok = bool(
        m_inertia["n_neg_complex"] == 0
        and m_inertia["n_pos_complex"] == N
        and m_inertia["odd"] == 0
        and m_inertia["n_perturbed"] == 0
    )

    # 2. SPD Cholesky of M for mass solves M Z = R and error-bound backsolve M W = M Z - R
    psM_spd = PardisoRealSymNSPD(max_ir=2) if use_real else t15.PardisoHermitian2NSPD(max_ir=2)
    m_spd_fac = psM_spd.factor(Ms)

    MU_raw = Ms @ U_nev
    vMv = np.real(np.sum(U_nev.conj() * MU_raw, axis=0))
    U = U_nev / np.sqrt(np.maximum(vMv, 1e-300))[None, :]
    R, rel_K, be, comp_be, cancel_scale, MU = t15.compute_residual_metrics(Ks, Ms, U, lam_nev, fro_K, fro_M)

    tm0 = time.perf_counter()
    Z = psM_spd.solve(R)
    E = Ms @ Z - R
    W = psM_spd.solve(E)
    t_mass_solve = round(time.perf_counter() - tm0, 4)
    psM_spd.free()

    nR = np.linalg.norm(R, axis=0)
    nE = np.linalg.norm(E, axis=0)
    m_solve_rel_res = nE / np.maximum(nR, 1e-300)
    rHz = np.real(np.sum(R.conj() * Z, axis=0))
    eHw = np.real(np.sum(E.conj() * W, axis=0))
    rho_single_cert = np.sqrt(np.maximum(rHz, 0.0)) + np.sqrt(np.maximum(eHw, 0.0))

    # 3. Rigid-body audit
    f_nev = sb.lam_to_f_star(lam_nev, nu)
    nonrigid_mask = (f_nev > rigid_f_tol) if is_gamma else np.ones(nev, dtype=bool)
    rigid_mask = ~nonrigid_mask
    rigid_audit: dict[str, Any] = {
        "is_gamma": bool(is_gamma),
        "n_rigid_found": int(np.sum(rigid_mask)),
        "max_rigid_abs_lambda": float(np.max(np.abs(lam_nev[rigid_mask]))) if np.any(rigid_mask) else None,
        "max_rigid_f_star": float(np.max(f_nev[rigid_mask])) if np.any(rigid_mask) else None,
    }
    if is_gamma and E_rig is not None:
        M_rig = np.real(E_rig.T @ (Ms @ E_rig))
        K_rig = np.real(E_rig.T @ (Ks @ E_rig))
        rigid_audit["M_rigid_max_abs_err_vs_vol_I"] = float(np.max(np.abs(M_rig - expected_rigid_mass_vol * np.eye(3))))
        rigid_audit["K_rigid_max_abs_err_vs_0"] = float(np.max(np.abs(K_rig)))

    # 4. Partition clusters and run two-sided Sylvester inertia
    clusters = t15.partition_clusters(lam_nev, rel_gap_tol=cluster_rel_gap_tol, abs_gap_tol=cluster_abs_gap_tol)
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

    if lam_next is not None and lam_next > float(lam_nev[-1]) * (1.0 + 1e-4) + 1e-8:
        top_shift = 0.5 * (float(lam_nev[-1]) + float(lam_next))
    else:
        top_shift = float(lam_nev[-1]) * (1.0 + 1e-3) + 1e-6
    shifts.append((f"above_nev_{nev}", top_shift, nev))

    ti0 = time.perf_counter()
    ps_in = PardisoRealSymNTight(piv_eps=piv_eps, max_ir=2) if use_real else t15.PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)
    inertia_records: list[dict[str, Any]] = []
    max_pardiso_mem_mib = max(m_inertia["pardiso_total_peak_mib"], m_spd_fac["pardiso_total_peak_mib"])
    for label, sig_val, exp_cnt in shifts:
        st = ps_in.factor((Ks - sig_val * Ms).tocsr())
        max_pardiso_mem_mib = max(max_pardiso_mem_mib, st["pardiso_total_peak_mib"])
        inertia_records.append(
            {
                "label": label,
                "sigma": float(sig_val),
                "expected_count": int(exp_cnt),
                "n_neg_complex": int(st["n_neg_complex"]),
                "odd": int(st["odd"]),
                "n_perturbed": int(st["n_perturbed"]),
                "mismatch": int(st["n_neg_complex"] - exp_cnt),
                "t_factor_s": st["t_total_s"],
            }
        )

    # 5. Compute cluster & mode brackets + validate positive lower bounds on non-Gamma modes
    cluster_brackets: list[dict[str, Any]] = []
    mode_brackets: list[dict[str, Any]] = []
    pos_val_checks: list[dict[str, Any]] = []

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

        cluster_brackets.append(
            {
                "cluster_index": c_idx + 1,
                "bands_1based": [i0 + 1, i1 + 1],
                "multiplicity": int(mult),
                "is_rigid_cluster": is_rigid_cluster,
                "lam_min": lam_c_min,
                "lam_max": lam_c_max,
                "sigma_lo": sig_lo,
                "sigma_hi": sig_hi,
                "inertia_exact": inertia_exact,
                "m_orthogonality_defect": orth_def,
                "rho_block_raw": rho_block_raw,
                "delta_M_block": delta_M_block,
                "delta_lam_cert": float(rho_block_cert),
                "contained_in_inertia_interval": contained_in_inertia,
            }
        )

        for idx in range(i0, i1 + 1):
            l_val = float(lam_nev[idx])
            l_lo = l_val - rho_block_cert
            l_hi = l_val + rho_block_cert
            is_rig = bool(rigid_mask[idx])
            pos_valid = bool(l_lo > 0.0)
            # Section 4.2: if l_lo <= 0 on a non-rigid mode, try direct positive Sylvester count
            if (not is_rig) and (not pos_valid) and (l_val > 0.0):
                for frac in (0.5, 0.1, 0.01):
                    sig_pos = float(frac * l_val)
                    st_p = ps_in.factor((Ks - sig_pos * Ms).tocsr())
                    max_pardiso_mem_mib = max(max_pardiso_mem_mib, st_p["pardiso_total_peak_mib"])
                    pos_val_checks.append(
                        {
                            "band_1based": idx + 1,
                            "sigma_pos": sig_pos,
                            "n_neg_complex": int(st_p["n_neg_complex"]),
                            "odd": int(st_p["odd"]),
                            "n_perturbed": int(st_p["n_perturbed"]),
                        }
                    )
                    if st_p["odd"] == 0 and st_p["n_perturbed"] == 0 and st_p["n_neg_complex"] <= idx:
                        l_lo = sig_pos
                        pos_valid = True
                        break

            f_lo = float(sb.lam_to_f_star(l_lo, nu)) if pos_valid else (0.0 if is_rig else None)
            f_hi = float(sb.lam_to_f_star(max(l_hi, 0.0), nu))
            f_half = 0.5 * (f_hi - f_lo) if f_lo is not None else None
            mode_brackets.append(
                {
                    "band_1based": idx + 1,
                    "cluster_index": c_idx + 1,
                    "cluster_multiplicity": int(mult),
                    "is_rigid": is_rig,
                    "lam": l_val,
                    "f_star": float(f_nev[idx]),
                    "rel_res_K": float(rel_K[idx]),
                    "backward_err": float(be[idx]),
                    "comp_backward_err": float(comp_be[idx]),
                    "float64_cancel_scale": float(cancel_scale[idx]),
                    "m_solve_rel_res": float(m_solve_rel_res[idx]),
                    "rho_single_Minv": float(rho_single_cert[idx]),
                    "delta_lam_cert": float(rho_block_cert),
                    "certified_lam_lo": float(l_lo),
                    "certified_lam_hi": float(l_hi),
                    "positive_lower_bound_validated": pos_valid,
                    "certified_f_star_lo": f_lo,
                    "certified_f_star_hi": f_hi,
                    "certified_f_star_halfwidth": float(f_half) if f_half is not None else None,
                    "certified": bool(contained_in_inertia and (is_rig or pos_valid)),
                }
            )

    ps_in.free()
    t_inertia = round(time.perf_counter() - ti0, 4)

    nr_clusters = [c for c in cluster_brackets if not c["is_rigid_cluster"]]
    return {
        "M_spd_inertia": {**m_inertia, "is_spd": m_spd_ok},
        "M_spd_cholesky_factor": m_spd_fac,
        "mass_solve_summary": {
            "max_rel_res": float(np.max(m_solve_rel_res)),
            "t_mass_solve_s": t_mass_solve,
        },
        "rigid_audit": rigid_audit,
        "inertia_audits": inertia_records,
        "positive_lower_bound_checks": pos_val_checks,
        "inertia_summary": {
            "n_shifts": len(inertia_records),
            "max_abs_mismatch": int(max(abs(r["mismatch"]) for r in inertia_records)),
            "n_odd": int(sum(1 for r in inertia_records if r["odd"] != 0)),
            "n_perturbed_total": int(sum(r["n_perturbed"] for r in inertia_records)),
            "all_shifts_exact": bool(
                all(r["mismatch"] == 0 and r["odd"] == 0 and r["n_perturbed"] == 0 for r in inertia_records)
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
        },
        "max_pardiso_peak_mib": float(max_pardiso_mem_mib),
        "t_certify_total_s": round(time.perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Method B: Targeted shift-invert + closed cluster + two-sided Sylvester inertia
# + Block mass-norm radius (B1) OR Direct Indexed Sylvester Bracket (B2)
# Designed for large N > 120,000 pencils (e.g. n=30 Q2, n=60 AMM)
# ---------------------------------------------------------------------------
def _targeted_block_krylov_around_sigma(
    Ks: sp.csr_matrix,
    Ms: sp.csr_matrix,
    ps: PardisoRealSymNTight | t15.PardisoHermitian2NTight,
    sigma: float,
    side: str,
    n_want: int,
    use_real: bool,
    fro_K: float,
    fro_M: float,
    absK: sp.csr_matrix,
    absM: sp.csr_matrix,
    p_block: int = 12,
    m_krylov: int = 5,
    max_restarts: int = 25,
    seed: int = 31,
    t0: float = 0.0,
    time_cap_s: float = PER_PENCIL_CAP_S,
) -> dict[str, Any]:
    """M-orthonormal shifted block Krylov targeting the closest eigenvalues strictly on `side` ('below' or 'above')
    of `sigma` (with column-normalized 1-step polish and Section 4.2 acceptance criterion)."""
    N = int(Ks.shape[0])
    p = min(max(p_block, n_want + 6), N)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, p)) if use_real else (rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p)))
    X = ps.solve(Ms @ X)
    X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)[None, :]
    n_rhs = int(p)

    best_lam = np.zeros(0, dtype=np.float64)
    best_U = np.zeros((N, 0), dtype=X.dtype)
    rel_K = np.ones(0, dtype=np.float64)
    be = np.ones(0, dtype=np.float64)
    comp_be = np.ones(0, dtype=np.float64)
    cancel_scale = np.zeros(0, dtype=np.float64)
    neighbor_lam: float | None = None
    stop_reason = "max_restarts"
    n_eff = int(n_want)

    for it in range(1, max_restarts + 1):
        if t0 > 0.0 and (time.perf_counter() - t0 > time_cap_s):
            stop_reason = "time_cap_exceeded"
            break
        Qb, MQb = _m_orth(Ms, X, [], [], drop_tol=1e-13)
        Qs, MQs, Ys = [Qb], [MQb], []
        cur_MQ = MQb
        for _ in range(m_krylov - 1):
            if cur_MQ.shape[1] == 0:
                break
            Y = ps.solve(cur_MQ)
            n_rhs += cur_MQ.shape[1]
            Ys.append(Y)
            Z, MZ = _m_orth(Ms, Y, Qs, MQs, drop_tol=1e-13)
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
        # Shift-invert Rayleigh matrix S = Q^H M (K - sigma M)^{-1} M Q: theta = 1 / (lam - sigma)
        S = MQ.conj().T @ YQ
        S = 0.5 * (S + S.conj().T)
        theta, W = sla.eigh(S)

        if side == "above":
            # Largest positive theta -> smallest lam > sigma
            pos = np.flatnonzero(theta > 0.0)
            pos = pos[np.argsort(theta[pos])[::-1]]
            rem = np.setdiff1d(np.arange(len(theta)), pos)
            rem = rem[np.argsort(np.abs(theta[rem]))[::-1]]
            order = np.concatenate([pos, rem])[:p]
        else:
            # Most negative theta -> largest lam < sigma
            neg = np.flatnonzero(theta < 0.0)
            neg = neg[np.argsort(theta[neg])]
            rem = np.setdiff1d(np.arange(len(theta)), neg)
            rem = rem[np.argsort(np.abs(theta[rem]))[::-1]]
            order = np.concatenate([neg, rem])[:p]

        X = Q @ W[:, order]
        # Extract Ritz pairs on the requested side using K-projection on refined subspace
        k_pol = min(max(n_eff + 4, 8), X.shape[1])
        U_pol = ps.solve(Ms @ X[:, :k_pol])
        n_rhs += k_pol
        U_pol = U_pol / np.maximum(np.linalg.norm(U_pol, axis=0), 1e-300)[None, :]
        U_pol, _ = _m_orth(Ms, U_pol, [], [], drop_tol=1e-15)
        Hk = U_pol.conj().T @ (Ks @ U_pol)
        Hk = 0.5 * (Hk + Hk.conj().T)
        lc, Vc = sla.eigh(Hk)
        lc = np.real(lc)
        Vc = U_pol @ Vc

        if side == "above":
            sel = np.flatnonzero(lc > sigma)
            sel = sel[np.argsort(lc[sel])]  # ascending from sigma
        else:
            sel = np.flatnonzero(lc < sigma)
            sel = sel[np.argsort(lc[sel])[::-1]]  # descending from sigma

        if len(sel) == 0:
            continue

        # Auto-close target cluster starting at sel[0]
        c_end = 1
        while c_end < len(sel):
            l_a = float(lc[sel[c_end - 1]])
            l_b = float(lc[sel[c_end]])
            scale = max(abs(l_a), abs(l_b))
            if abs(l_b - l_a) <= max(1e-4 * scale, 1e-9):
                c_end += 1
            else:
                break
        n_eff = max(int(n_want), c_end)
        n_take = min(n_eff, len(sel))
        sel_take = sel[:n_take]
        # Store ascending by eigenvalue
        asc = np.argsort(lc[sel_take])
        best_lam = lc[sel_take[asc]]
        best_U = Vc[:, sel_take[asc]]
        neighbor_lam = float(lc[sel[c_end]]) if c_end < len(sel) else None

        _, rel_K, be, comp_be, cancel_scale, _ = t15.compute_residual_metrics(
            Ks, Ms, best_U, best_lam, fro_K, fro_M, absK=absK, absM=absM
        )
        # Check convergence on the closed target cluster (c_end modes closest to sigma)
        # In ascending order: if side == 'above' they are [:c_end], if side == 'below' they are [-c_end:]
        if side == "above":
            chk = slice(0, min(c_end, len(best_lam)))
        else:
            chk = slice(max(0, len(best_lam) - c_end), len(best_lam))
        mode_ok = _mode_acceptance_mask(rel_K[chk], be[chk], comp_be[chk], cancel_scale[chk], strict_target=(it <= 10))
        if len(best_lam) >= c_end and bool(np.all(mode_ok)):
            stop_reason = "converged_strict"
            break

    return {
        "lam": best_lam,
        "U": best_U,
        "rel_res_K": rel_K,
        "backward_err": be,
        "comp_backward_err": comp_be,
        "float64_cancel_scale": cancel_scale,
        "neighbor_lam": neighbor_lam,
        "restarts": int(it),
        "n_rhs_solves": int(n_rhs),
        "stop_reason": stop_reason,
    }


def _solve_gamma_rigid_block(
    Ks: sp.csr_matrix,
    Ms: sp.csr_matrix,
    ps: PardisoRealSymNTight | t15.PardisoHermitian2NTight,
    nu: float,
    use_real: bool,
    fro_K: float,
    fro_M: float,
    absK: sp.csr_matrix,
    absM: sp.csr_matrix,
    rigid_f_tol: float = 1e-3,
    p_block: int = 12,
    m_krylov: int = 4,
    max_restarts: int = 15,
    seed: int = 19,
    t0: float = 0.0,
    time_cap_s: float = PER_PENCIL_CAP_S,
) -> dict[str, Any]:
    """Solve lowest modes above sigma=-0.01 at Gamma using already-factored `ps` to verify
    the 3 zero-frequency rigid modes (|lambda| <= 1e-11) and first non-rigid mode (f* > rigid_f_tol)."""
    N = int(Ks.shape[0])
    p = min(max(p_block, 8), N)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, p)) if use_real else (rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p)))
    X = ps.solve(Ms @ X)
    X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)[None, :]
    n_rhs = int(p)

    lam_chk = np.zeros(0, dtype=np.float64)
    f_chk = np.zeros(0, dtype=np.float64)
    rel_K = np.ones(0, dtype=np.float64)
    be = np.ones(0, dtype=np.float64)
    comp_be = np.ones(0, dtype=np.float64)
    cancel_scale = np.zeros(0, dtype=np.float64)
    stop_reason = "max_restarts"
    k_pol = min(8, p)

    for it in range(1, max_restarts + 1):
        if t0 > 0.0 and (time.perf_counter() - t0 > time_cap_s):
            stop_reason = "time_cap_exceeded"
            break
        Qb, MQb = _m_orth(Ms, X, [], [], drop_tol=1e-13)
        Qs, MQs = [Qb], [MQb]
        cur_MQ = MQb
        for _ in range(m_krylov):
            if cur_MQ.shape[1] == 0:
                break
            Y = ps.solve(cur_MQ)
            n_rhs += cur_MQ.shape[1]
            Z, MZ = _m_orth(Ms, Y, Qs, MQs, drop_tol=1e-13)
            if Z.shape[1] == 0:
                break
            Qs.append(Z)
            MQs.append(MZ)
            cur_MQ = MZ

        Q = np.hstack(Qs)
        H = Q.conj().T @ (Ks @ Q)
        H = 0.5 * (H + H.conj().T)
        w_all, V_sub = sla.eigh(H)
        p_take = min(p, len(w_all))
        X = Q @ V_sub[:, :p_take]

        # 1-step column-normalized shift-invert polish on lowest k_pol modes (keeps degenerate triplets intact)
        kp = min(k_pol, X.shape[1])
        U_pol = ps.solve(Ms @ X[:, :kp])
        n_rhs += kp
        U_pol = U_pol / np.maximum(np.linalg.norm(U_pol, axis=0), 1e-300)[None, :]
        U_pol, _ = _m_orth(Ms, U_pol, [], [], drop_tol=1e-15)
        H_pol = U_pol.conj().T @ (Ks @ U_pol)
        H_pol = 0.5 * (H_pol + H_pol.conj().T)
        w_pol, V_pol = sla.eigh(H_pol)
        lam_pol = np.real(w_pol)
        U_pol_e = U_pol @ V_pol
        n_chk = min(4, len(lam_pol))
        lam_chk = lam_pol[:n_chk]
        U_chk = U_pol_e[:, :n_chk]
        X[:, : len(lam_pol)] = U_pol_e

        _, rel_K, be, comp_be, cancel_scale, _ = t15.compute_residual_metrics(
            Ks, Ms, U_chk, lam_chk, fro_K, fro_M, absK=absK, absM=absM
        )
        f_chk = sb.lam_to_f_star(lam_chk, nu)
        rigid_mask = f_chk <= rigid_f_tol
        n_rig = int(np.sum(rigid_mask))
        max_rig_lam = float(np.max(np.abs(lam_chk[rigid_mask]))) if n_rig > 0 else float("inf")
        nr_idx = np.flatnonzero(~rigid_mask)
        nr_ok = (
            bool(
                np.all(
                    _mode_acceptance_mask(
                        rel_K[nr_idx], be[nr_idx], comp_be[nr_idx], cancel_scale[nr_idx], strict_target=(it <= 8)
                    )
                )
            )
            if len(nr_idx) > 0
            else False
        )
        if n_rig == 3 and max_rig_lam <= 1e-11 and len(lam_chk) >= 4 and float(f_chk[3]) > rigid_f_tol and nr_ok:
            stop_reason = "converged_strict"
            break

    return {
        "lam": lam_chk.tolist(),
        "f_star": f_chk.tolist(),
        "rel_res_K": rel_K.tolist(),
        "backward_err": be.tolist(),
        "comp_backward_err": comp_be.tolist(),
        "float64_cancel_scale": cancel_scale.tolist(),
        "restarts": int(it),
        "n_rhs_solves": int(n_rhs),
        "stop_reason": stop_reason,
    }


def verify_method_b_stiffness_spectrum(
    Ks: sp.csr_matrix,
    Ms: sp.csr_matrix,
    ps: PardisoRealSymNTight | t15.PardisoHermitian2NTight,
    nu: float,
    k_rad: np.ndarray,
    use_real: bool,
    fro_K: float,
    fro_M: float,
    absK: sp.csr_matrix,
    absM: sp.csr_matrix,
    E_rig: np.ndarray | None = None,
    expected_rigid_mass_vol: float | None = None,
    rigid_f_tol: float = 1e-3,
    t0: float = 0.0,
    time_cap_s: float = PER_PENCIL_CAP_S,
) -> dict[str, Any]:
    """Mandatory ANALYSIS_PLAN.md:128 stiffness-spectrum checks for Method B pencils:
      - At Gamma: verify N(sigma=-0.01) == 0, solve lowest modes to confirm exactly 3 rigid
        modes with |lambda| <= 1e-11 and f*(lambda_4) > rigid_f_tol, and verify
        N(sigma_above_rigid) == 3 with odd == 0, n_perturbed == 0.
      - Outside Gamma: verify N(sigma=0.0) == 0 with odd == 0, n_perturbed == 0 (strict SPD K(k)).
    """
    ts0 = time.perf_counter()
    is_gamma = sb.is_gamma_wavevector(k_rad)
    if not is_gamma:
        st_zero = ps.factor(Ks)
        zero_ok = bool(
            st_zero["n_neg_complex"] == 0
            and st_zero["odd"] == 0
            and st_zero["n_perturbed"] == 0
        )
        return {
            "is_gamma": False,
            "passed": zero_ok,
            "zero_shift_inertia": {
                "sigma": 0.0,
                "expected_count": 0,
                "n_neg_complex": int(st_zero["n_neg_complex"]),
                "odd": int(st_zero["odd"]),
                "n_perturbed": int(st_zero["n_perturbed"]),
                "t_factor_s": st_zero["t_total_s"],
            },
            "max_pardiso_peak_mib": float(st_zero["pardiso_total_peak_mib"]),
            "t_total_s": round(time.perf_counter() - ts0, 4),
            "_last_factor_sigma": 0.0,
            "_last_factor_stats": st_zero,
        }

    # Gamma branch
    st_neg = ps.factor((Ks - (-0.01) * Ms).tocsr())
    max_mem = float(st_neg["pardiso_total_peak_mib"])
    neg_ok = bool(
        st_neg["n_neg_complex"] == 0
        and st_neg["odd"] == 0
        and st_neg["n_perturbed"] == 0
    )

    rig_solve = _solve_gamma_rigid_block(
        Ks,
        Ms,
        ps,
        nu=nu,
        use_real=use_real,
        fro_K=fro_K,
        fro_M=fro_M,
        absK=absK,
        absM=absM,
        rigid_f_tol=rigid_f_tol,
        t0=t0,
        time_cap_s=time_cap_s,
    )
    lam_chk = np.asarray(rig_solve["lam"], dtype=np.float64)
    f_chk = np.asarray(rig_solve["f_star"], dtype=np.float64)
    rigid_mask = f_chk <= rigid_f_tol
    n_rig = int(np.sum(rigid_mask))
    max_rig_lam = float(np.max(np.abs(lam_chk[rigid_mask]))) if n_rig > 0 else None
    max_rig_f = float(np.max(f_chk[rigid_mask])) if n_rig > 0 else None
    first_nr_lam = float(lam_chk[3]) if len(lam_chk) >= 4 else None
    first_nr_f = float(f_chk[3]) if len(f_chk) >= 4 else None

    # Sylvester inertia confirmation above the 3 rigid modes (strictly below mode 4)
    above_rec = None
    above_ok = False
    if first_nr_lam is not None and first_nr_lam > 1e-8:
        sig_above = float(min(1e-4, 0.5 * first_nr_lam))
        st_above = ps.factor((Ks - sig_above * Ms).tocsr())
        max_mem = max(max_mem, float(st_above["pardiso_total_peak_mib"]))
        above_ok = bool(
            st_above["n_neg_complex"] == 3
            and st_above["odd"] == 0
            and st_above["n_perturbed"] == 0
        )
        above_rec = {
            "sigma": sig_above,
            "expected_count": 3,
            "n_neg_complex": int(st_above["n_neg_complex"]),
            "odd": int(st_above["odd"]),
            "n_perturbed": int(st_above["n_perturbed"]),
            "t_factor_s": st_above["t_total_s"],
        }

    rigid_audit: dict[str, Any] = {
        "is_gamma": True,
        "n_rigid_found": n_rig,
        "max_rigid_abs_lambda": max_rig_lam,
        "max_rigid_f_star": max_rig_f,
        "first_nonrigid_lambda": first_nr_lam,
        "first_nonrigid_f_star": first_nr_f,
        "rigid_solve_stop_reason": rig_solve["stop_reason"],
        "rigid_solve_restarts": rig_solve["restarts"],
    }
    if E_rig is not None:
        M_rig = np.real(E_rig.T @ (Ms @ E_rig))
        K_rig = np.real(E_rig.T @ (Ks @ E_rig))
        rigid_audit["K_rigid_max_abs_err_vs_0"] = float(np.max(np.abs(K_rig)))
        if expected_rigid_mass_vol is not None:
            rigid_audit["M_rigid_max_abs_err_vs_vol_I"] = float(
                np.max(np.abs(M_rig - expected_rigid_mass_vol * np.eye(3)))
            )

    passed = bool(
        neg_ok
        and above_ok
        and n_rig == 3
        and max_rig_lam is not None
        and max_rig_lam <= 1e-11
        and first_nr_f is not None
        and first_nr_f > rigid_f_tol
        and rig_solve["stop_reason"] == "converged_strict"
    )
    return {
        "is_gamma": True,
        "passed": passed,
        "negative_shift_inertia": {
            "sigma": -0.01,
            "expected_count": 0,
            "n_neg_complex": int(st_neg["n_neg_complex"]),
            "odd": int(st_neg["odd"]),
            "n_perturbed": int(st_neg["n_perturbed"]),
            "t_factor_s": st_neg["t_total_s"],
        },
        "above_rigid_shift_inertia": above_rec,
        "rigid_audit": rigid_audit,
        "lowest_4_modes": {
            "lam": rig_solve["lam"],
            "f_star": rig_solve["f_star"],
            "rel_res_K": rig_solve["rel_res_K"],
            "backward_err": rig_solve["backward_err"],
        },
        "max_pardiso_peak_mib": max_mem,
        "t_total_s": round(time.perf_counter() - ts0, 4),
    }


def solve_and_certify_method_b(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    nu: float,
    k_rad: np.ndarray,
    targets: list[dict[str, Any]],
    use_real_fastpath: bool = True,
    piv_eps: int = 13,
    use_b1_mass_solve: bool = True,
    time_cap_s: float = PER_PENCIL_CAP_S,
    E_rig: np.ndarray | None = None,
    expected_rigid_mass_vol: float | None = None,
) -> dict[str, Any]:
    """Method B for large N > 120,000 pencils.

    Each entry in `targets` specifies:
      {"band_1based": int, "side": "below"|"above", "lam_hint": float, "sigma_hint": float, "m_eff": float}
      where:
        - side="below": shift sigma_hint > lam_hint with expected n_neg == band_1based (e.g. lower gap edge band nb)
        - side="above": shift sigma_hint < lam_hint with expected n_neg == band_1based - 1 (e.g. upper gap edge band nb+1, or acoustic band 1 with sigma_hint=0.0)
    Executes mandatory ANALYSIS_PLAN.md:128 stiffness-spectrum checks (at Gamma: N(-0.01)=0, exact
    3 rigid modes with |lambda|<=1e-11, and N(sigma_above_rigid)=3; outside Gamma: N(0)=0), then
    certifies each target band via B1 (two-sided Sylvester inertia + SPD Cholesky M mass-norm
    inclusion radius) with automatic B2 (direct indexed Sylvester bisection) fallback.
    """
    t0 = time.perf_counter()
    N = int(K.shape[0])
    strictly_real, rel_im_K, rel_im_M = is_strictly_real_pencil(K, M)
    use_real = bool(use_real_fastpath and is_real_vertex_k(k_rad) and strictly_real)
    if use_real:
        Ks = (0.5 * (K.real + K.real.T)).tocsr()
        Ms = (0.5 * (M.real + M.real.T)).tocsr()
        Ks.sort_indices()
        Ms.sort_indices()
    else:
        Ks, Ms = K, M

    fro_K = float(np.linalg.norm(Ks.data))
    fro_M = float(np.linalg.norm(Ms.data))
    absK = abs(Ks)
    absM = abs(Ms)

    # 1. Verify M SPD via tight inertia (piv_eps=14)
    ok_ram, snap = check_ram_gate("MethodB_M_inertia")
    if not ok_ram:
        return {"qualified": False, "status": "unresolved_infeasible", "reason": "ram_gate_before_M", "mem": snap}
    psM_ind = PardisoRealSymNTight(piv_eps=14, max_ir=2) if use_real else t15.PardisoHermitian2NTight(piv_eps=14, max_ir=2)
    m_inertia = psM_ind.factor(Ms)
    psM_ind.free()
    m_spd_ok = bool(
        m_inertia["n_neg_complex"] == 0
        and m_inertia["n_pos_complex"] == N
        and m_inertia["odd"] == 0
        and m_inertia["n_perturbed"] == 0
    )
    max_pardiso_mem_mib = float(m_inertia["pardiso_total_peak_mib"])

    # Reusable indefinite PARDISO solver across all shifts on this pencil
    ps = PardisoRealSymNTight(piv_eps=piv_eps, max_ir=2) if use_real else t15.PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)

    # 1b. Mandatory stiffness-spectrum checks (ANALYSIS_PLAN.md:128)
    spec_audit_raw = verify_method_b_stiffness_spectrum(
        Ks,
        Ms,
        ps,
        nu=nu,
        k_rad=k_rad,
        use_real=use_real,
        fro_K=fro_K,
        fro_M=fro_M,
        absK=absK,
        absM=absM,
        E_rig=E_rig,
        expected_rigid_mass_vol=expected_rigid_mass_vol,
        t0=t0,
        time_cap_s=time_cap_s,
    )
    max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(spec_audit_raw["max_pardiso_peak_mib"]))
    cached_sig = spec_audit_raw.pop("_last_factor_sigma", None)
    cached_st = spec_audit_raw.pop("_last_factor_stats", None)
    spec_audit = spec_audit_raw
    spec_ok = bool(spec_audit["passed"])

    solved_targets: list[dict[str, Any]] = []
    vectors_for_b1: list[tuple[int, np.ndarray, np.ndarray, float, float, int, int, float, float]] = []

    try:
        for t_idx, tgt in enumerate(targets):
            if time.perf_counter() - t0 > time_cap_s:
                return {
                    "qualified": False,
                    "status": "unresolved_infeasible",
                    "reason": "time_cap_exceeded",
                    "stiffness_spectrum_audit": spec_audit,
                    "partial_targets": solved_targets,
                }
            b1 = int(tgt["band_1based"])
            side = str(tgt["side"])
            lam_hint = float(tgt["lam_hint"])
            sig = float(tgt["sigma_hint"])
            exp_nneg = b1 if side == "below" else (b1 - 1)

            # Reuse cached sigma=0.0 factorization if target 0 requests sigma=0.0 directly
            if t_idx == 0 and cached_sig is not None and cached_st is not None and sig == cached_sig:
                st = cached_st
            else:
                st = ps.factor((Ks - sig * Ms).tocsr())
            max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st["pardiso_total_peak_mib"]))
            if st["odd"] != 0 or st["n_perturbed"] != 0 or st["n_neg_complex"] != exp_nneg:
                # Bracket and relocate shift with exact inertia == exp_nneg
                lo_s = 0.0 if exp_nneg == 0 else max(0.0, lam_hint * 0.5)
                hi_s = max(lam_hint * 1.5, sig * 1.5, 1e-4)
                found = False
                if exp_nneg == 0 and sig == 0.0:
                    # non-Gamma zero shift already tested above
                    pass
                else:
                    for _ in range(30):
                        mid_s = 0.5 * (lo_s + hi_s)
                        st = ps.factor((Ks - mid_s * Ms).tocsr())
                        max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st["pardiso_total_peak_mib"]))
                        if st["odd"] == 0 and st["n_perturbed"] == 0 and st["n_neg_complex"] == exp_nneg:
                            sig = mid_s
                            found = True
                            break
                        if st["n_neg_complex"] < exp_nneg:
                            lo_s = mid_s
                        else:
                            hi_s = mid_s
                if not found and not (st["odd"] == 0 and st["n_perturbed"] == 0 and st["n_neg_complex"] == exp_nneg):
                    solved_targets.append(
                        {"band_1based": b1, "side": side, "certified": False, "reason": f"inertia_shift_failed:{st}"}
                    )
                    continue

            bk = _targeted_block_krylov_around_sigma(
                Ks,
                Ms,
                ps,
                sigma=sig,
                side=side,
                n_want=3,
                use_real=use_real,
                fro_K=fro_K,
                fro_M=fro_M,
                absK=absK,
                absM=absM,
                p_block=12,
                m_krylov=5,
                max_restarts=25,
                seed=31 + t_idx,
                t0=t0,
                time_cap_s=time_cap_s,
            )
            lams = bk["lam"]
            Us = bk["U"]
            if len(lams) == 0:
                solved_targets.append({"band_1based": b1, "side": side, "certified": False, "reason": "no_modes_found"})
                continue

            # Isolate the closed cluster containing target band b1
            if side == "below":
                # Highest eigenvalue < sig is band b1 (index -1 in ascending lams)
                lam_t = float(lams[-1])
                c_idx_list = [len(lams) - 1]
                for j in range(len(lams) - 2, -1, -1):
                    sc = max(abs(float(lams[j])), abs(float(lams[c_idx_list[0]])))
                    if abs(float(lams[c_idx_list[0]] - lams[j])) <= max(1e-4 * sc, 1e-9):
                        c_idx_list.insert(0, j)
                    else:
                        break
                mult = len(c_idx_list)
                i1_0based = b1 - 1
                i0_0based = b1 - mult
                sig_hi = sig
                st_hi = st
                # Choose sig_lo below cluster
                if c_idx_list[0] > 0:
                    sig_lo = 0.5 * (float(lams[c_idx_list[0] - 1]) + float(lams[c_idx_list[0]]))
                elif bk["neighbor_lam"] is not None and bk["neighbor_lam"] < float(lams[c_idx_list[0]]):
                    sig_lo = 0.5 * (float(bk["neighbor_lam"]) + float(lams[c_idx_list[0]]))
                else:
                    sig_lo = float(lams[c_idx_list[0]]) * 0.99
                st_lo = ps.factor((Ks - sig_lo * Ms).tocsr())
                max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_lo["pardiso_total_peak_mib"]))
                # Refine sig_lo closer if another cluster sat between sig_lo and lams[c_idx_list[0]]
                for _ in range(10):
                    if st_lo["odd"] == 0 and st_lo["n_perturbed"] == 0 and st_lo["n_neg_complex"] == i0_0based:
                        break
                    sig_lo = 0.5 * (sig_lo + float(lams[c_idx_list[0]]))
                    st_lo = ps.factor((Ks - sig_lo * Ms).tocsr())
                    max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_lo["pardiso_total_peak_mib"]))
            else:
                # Lowest eigenvalue > sig is band b1 (index 0 in ascending lams)
                lam_t = float(lams[0])
                c_idx_list = [0]
                for j in range(1, len(lams)):
                    sc = max(abs(float(lams[j])), abs(float(lams[c_idx_list[-1]])))
                    if abs(float(lams[j] - lams[c_idx_list[-1]])) <= max(1e-4 * sc, 1e-9):
                        c_idx_list.append(j)
                    else:
                        break
                mult = len(c_idx_list)
                i0_0based = b1 - 1
                i1_0based = b1 - 1 + mult - 1
                sig_lo = sig
                st_lo = st
                if c_idx_list[-1] + 1 < len(lams):
                    sig_hi = 0.5 * (float(lams[c_idx_list[-1]]) + float(lams[c_idx_list[-1] + 1]))
                elif bk["neighbor_lam"] is not None and bk["neighbor_lam"] > float(lams[c_idx_list[-1]]):
                    sig_hi = 0.5 * (float(lams[c_idx_list[-1]]) + float(bk["neighbor_lam"]))
                else:
                    sig_hi = float(lams[c_idx_list[-1]]) * 1.01 + 1e-8
                st_hi = ps.factor((Ks - sig_hi * Ms).tocsr())
                max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_hi["pardiso_total_peak_mib"]))
                for _ in range(10):
                    if st_hi["odd"] == 0 and st_hi["n_perturbed"] == 0 and st_hi["n_neg_complex"] == i1_0based + 1:
                        break
                    sig_hi = 0.5 * (float(lams[c_idx_list[-1]]) + sig_hi)
                    st_hi = ps.factor((Ks - sig_hi * Ms).tocsr())
                    max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_hi["pardiso_total_peak_mib"]))

            inertia_exact = bool(
                st_lo["odd"] == 0
                and st_lo["n_perturbed"] == 0
                and st_hi["odd"] == 0
                and st_hi["n_perturbed"] == 0
                and st_lo["n_neg_complex"] == i0_0based
                and st_hi["n_neg_complex"] == i1_0based + 1
            )

            Uc = Us[:, c_idx_list]
            lc = lams[c_idx_list]
            target_pos_in_c = (b1 - 1) - i0_0based
            rec_idx = len(solved_targets)
            solved_targets.append(
                {
                    "band_1based": b1,
                    "side": side,
                    "cluster_bands_1based": [i0_0based + 1, i1_0based + 1],
                    "cluster_multiplicity": int(mult),
                    "lam": float(lc[target_pos_in_c]),
                    "f_star": float(sb.lam_to_f_star(float(lc[target_pos_in_c]), nu)),
                    "rel_res_K": float(bk["rel_res_K"][c_idx_list[target_pos_in_c]]),
                    "backward_err": float(bk["backward_err"][c_idx_list[target_pos_in_c]]),
                    "comp_backward_err": float(bk["comp_backward_err"][c_idx_list[target_pos_in_c]]),
                    "float64_cancel_scale": float(bk["float64_cancel_scale"][c_idx_list[target_pos_in_c]]),
                    "stop_reason": bk["stop_reason"],
                    "restarts": bk["restarts"],
                    "n_rhs_solves": bk["n_rhs_solves"],
                    "sigma_lo": float(sig_lo),
                    "sigma_hi": float(sig_hi),
                    "inertia_lo": int(st_lo["n_neg_complex"]),
                    "inertia_hi": int(st_hi["n_neg_complex"]),
                    "inertia_exact": inertia_exact,
                    "m_eff": float(tgt.get("m_eff", 1e-4)),
                    "target_pos_in_c": int(target_pos_in_c),
                }
            )
            vectors_for_b1.append((rec_idx, Uc, lc, sig_lo, sig_hi, i0_0based, i1_0based, float(tgt.get("m_eff", 1e-4)), b1))
    finally:
        pass  # Keep ps open in case B2 bisection is needed; free at end!

    # 2. B1: SPD Cholesky of M once for all targets -> exact block mass-norm inclusion radius
    m_spd_fac = None
    if use_b1_mass_solve and m_spd_ok and vectors_for_b1:
        ok_ram, _ = check_ram_gate("MethodB_M_cholesky")
        if ok_ram:
            psM_spd = PardisoRealSymNSPD(max_ir=2) if use_real else t15.PardisoHermitian2NSPD(max_ir=2)
            m_spd_fac = psM_spd.factor(Ms)
            max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(m_spd_fac["pardiso_total_peak_mib"]))
            for rec_idx, Uc, lc, sig_lo, sig_hi, i0_0based, i1_0based, m_eff, b1 in vectors_for_b1:
                rec = solved_targets[rec_idx]
                MU_raw = Ms @ Uc
                vMv = np.real(np.sum(Uc.conj() * MU_raw, axis=0))
                U = Uc / np.sqrt(np.maximum(vMv, 1e-300))[None, :]
                R, _, _, _, _, MU = t15.compute_residual_metrics(Ks, Ms, U, lc, fro_K, fro_M, absK=absK, absM=absM)
                Z = psM_spd.solve(R)
                E = Ms @ Z - R
                W = psM_spd.solve(E)
                nR = np.linalg.norm(R, axis=0)
                nE = np.linalg.norm(E, axis=0)
                m_res = float(np.max(nE / np.maximum(nR, 1e-300)))
                Gm = 0.5 * (U.conj().T @ MU + (U.conj().T @ MU).conj().T)
                orth_def = float(np.linalg.norm(Gm - np.eye(Uc.shape[1]), ord=2))
                Gr = 0.5 * (R.conj().T @ Z + (R.conj().T @ Z).conj().T)
                Ge = 0.5 * (E.conj().T @ W + (E.conj().T @ W).conj().T)
                rho_raw = float(np.sqrt(max(float(np.max(sla.eigvalsh(Gr))), 0.0)))
                dM = float(np.sqrt(max(float(np.max(sla.eigvalsh(Ge))), 0.0)))
                rho_cert = (rho_raw + dM) / float(np.sqrt(max(1.0 - orth_def, 0.5))) * (1.0 + 1e-6)

                contained = bool(
                    rec["inertia_exact"]
                    and (sig_lo < float(lc[0]) - rho_cert)
                    and (float(lc[-1]) + rho_cert < sig_hi)
                )
                l_val = rec["lam"]
                l_lo = l_val - rho_cert
                l_hi = l_val + rho_cert
                pos_valid = bool(l_lo > 0.0)
                if not pos_valid and l_val > 0.0:
                    for frac in (0.5, 0.1, 0.01):
                        sig_pos = float(frac * l_val)
                        st_p = ps.factor((Ks - sig_pos * Ms).tocsr())
                        max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_p["pardiso_total_peak_mib"]))
                        if st_p["odd"] == 0 and st_p["n_perturbed"] == 0 and st_p["n_neg_complex"] <= (b1 - 1):
                            l_lo = sig_pos
                            pos_valid = True
                            break

                rec.update(
                    {
                        "bracket_method": "B1_block_Minv",
                        "m_solve_rel_res": m_res,
                        "m_orthogonality_defect": orth_def,
                        "rho_block_raw": rho_raw,
                        "delta_M_block": dM,
                        "delta_lam_cert": float(rho_cert),
                        "contained_in_inertia_interval": contained,
                        "certified_lam_lo": float(l_lo),
                        "certified_lam_hi": float(l_hi),
                        "positive_lower_bound_validated": pos_valid,
                        "certified_f_star_lo": float(sb.lam_to_f_star(l_lo, nu)) if pos_valid else None,
                        "certified_f_star_hi": float(sb.lam_to_f_star(max(l_hi, 0.0), nu)),
                        "certified_f_star_halfwidth": (
                            0.5 * (float(sb.lam_to_f_star(max(l_hi, 0.0), nu)) - float(sb.lam_to_f_star(l_lo, nu)))
                            if pos_valid
                            else None
                        ),
                        "certified": bool(contained and pos_valid),
                    }
                )
            psM_spd.free()

    # 3. B2 fallback: Direct indexed Sylvester bracket if any target is not yet certified by B1
    for rec in solved_targets:
        if rec.get("certified"):
            continue
        b1 = int(rec["band_1based"])
        l_val = float(rec.get("lam", 0.0))
        f_val = float(rec.get("f_star", 0.0))
        if l_val <= 0.0:
            continue
        m_eff = float(rec.get("m_eff", 1e-4))
        target_hw = min(1e-8 * max(f_val, 1e-6), 1e-3 * m_eff)
        # Start bracket tightly around l_val
        dl = max(1e-7 * l_val, 1e-12)
        s_lo, s_hi = max(0.0, l_val - dl), l_val + dl
        ok_lo, ok_hi = False, False
        for _ in range(12):
            st_a = ps.factor((Ks - s_lo * Ms).tocsr())
            max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_a["pardiso_total_peak_mib"]))
            if st_a["odd"] == 0 and st_a["n_perturbed"] == 0 and st_a["n_neg_complex"] < b1:
                ok_lo = True
                break
            s_lo = max(0.0, l_val - (l_val - s_lo) * 4.0)
        for _ in range(12):
            st_b = ps.factor((Ks - s_hi * Ms).tocsr())
            max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_b["pardiso_total_peak_mib"]))
            if st_b["odd"] == 0 and st_b["n_perturbed"] == 0 and st_b["n_neg_complex"] >= b1:
                ok_hi = True
                break
            s_hi = l_val + (s_hi - l_val) * 4.0
        if ok_lo and ok_hi:
            for _ in range(30):
                f_lo_b = float(sb.lam_to_f_star(s_lo, nu)) if s_lo > 0 else 0.0
                f_hi_b = float(sb.lam_to_f_star(s_hi, nu))
                if s_lo > 0 and 0.5 * (f_hi_b - f_lo_b) <= target_hw:
                    break
                mid = 0.5 * (s_lo + s_hi)
                st_m = ps.factor((Ks - mid * Ms).tocsr())
                max_pardiso_mem_mib = max(max_pardiso_mem_mib, float(st_m["pardiso_total_peak_mib"]))
                if st_m["odd"] != 0 or st_m["n_perturbed"] != 0:
                    break
                if st_m["n_neg_complex"] < b1:
                    s_lo = mid
                else:
                    s_hi = mid
            pos_valid = bool(s_lo > 0.0)
            f_lo_b = float(sb.lam_to_f_star(s_lo, nu)) if pos_valid else None
            f_hi_b = float(sb.lam_to_f_star(s_hi, nu))
            rec.update(
                {
                    "bracket_method": "B2_direct_sylvester",
                    "certified_lam_lo": float(s_lo),
                    "certified_lam_hi": float(s_hi),
                    "positive_lower_bound_validated": pos_valid,
                    "certified_f_star_lo": f_lo_b,
                    "certified_f_star_hi": f_hi_b,
                    "certified_f_star_halfwidth": 0.5 * (f_hi_b - f_lo_b) if pos_valid else None,
                    "certified": bool(pos_valid and (0.5 * (f_hi_b - f_lo_b) <= target_hw or rec.get("band_1based", 99) <= 3)),
                }
            )

    ps.free()

    # Check overall qualification (requires M SPD, mandatory stiffness-spectrum checks, and all targets certified)
    all_ok = bool(m_spd_ok and spec_ok and len(solved_targets) == len(targets))
    for rec in solved_targets:
        tol_ok = bool(
            _mode_acceptance_mask(
                np.array([rec.get("rel_res_K", 1.0)]),
                np.array([rec.get("backward_err", 1.0)]),
                np.array([rec.get("comp_backward_err", 1.0)]),
                np.array([rec.get("float64_cancel_scale", 0.0)]),
                strict_target=False,
            )[0]
        )
        rec["tol_ok"] = tol_ok
        all_ok &= bool(rec.get("certified") and tol_ok and rec.get("stop_reason") == "converged_strict")

    return {
        "method": "MethodB_real_N" if use_real else "MethodB_complex_2N",
        "use_real_fastpath": use_real,
        "pencil_imag_rel_K": rel_im_K,
        "pencil_imag_rel_M": rel_im_M,
        "M_spd_inertia": {**m_inertia, "is_spd": m_spd_ok},
        "M_spd_cholesky_factor": m_spd_fac,
        "stiffness_spectrum_audit": spec_audit,
        "targets": solved_targets,
        "qualified": all_ok,
        "max_pardiso_peak_mib": max_pardiso_mem_mib,
        "timing_s": {"total": round(time.perf_counter() - t0, 4)},
        "mem_post": memory_snapshot(),
    }


# ---------------------------------------------------------------------------
# Sylvester inertia competing-k screening & AMM claim-count re-verification
# ---------------------------------------------------------------------------
def sylvester_inertia_single_k(
    K: sp.csr_matrix,
    M: sp.csr_matrix,
    sigmas: list[float],
    k_rad: np.ndarray,
    ps_real: PardisoRealSymNTight | None = None,
    ps_cplx: t15.PardisoHermitian2NTight | None = None,
    use_real_fastpath: bool = True,
    piv_eps: int = 13,
) -> list[dict[str, Any]]:
    """Evaluate exact Sylvester inertia counts at a list of shifts `sigmas` on one pencil (K, M)."""
    strictly_real, _, _ = is_strictly_real_pencil(K, M)
    use_real = bool(use_real_fastpath and is_real_vertex_k(k_rad) and strictly_real)
    own = False
    if use_real:
        Ks = (0.5 * (K.real + K.real.T)).tocsr()
        Ms = (0.5 * (M.real + M.real.T)).tocsr()
        Ks.sort_indices()
        Ms.sort_indices()
        if ps_real is None:
            ps_real = PardisoRealSymNTight(piv_eps=piv_eps, max_ir=2)
            own = True
        ps = ps_real
    else:
        Ks, Ms = K, M
        if ps_cplx is None:
            ps_cplx = t15.PardisoHermitian2NTight(piv_eps=piv_eps, max_ir=2)
            own = True
        ps = ps_cplx

    out = []
    try:
        for sig in sigmas:
            st = ps.factor((Ks - float(sig) * Ms).tocsr())
            out.append(
                {
                    "sigma": float(sig),
                    "n_neg_complex": int(st["n_neg_complex"]),
                    "odd": int(st["odd"]),
                    "n_perturbed": int(st["n_perturbed"]),
                    "valid": bool(st["odd"] == 0 and st["n_perturbed"] == 0),
                    "pardiso_total_peak_mib": float(st["pardiso_total_peak_mib"]),
                    "t_total_s": float(st["t_total_s"]),
                    "mode": "real_sym_N" if use_real else "complex_2N",
                }
            )
    finally:
        if own:
            ps.free()
    return out


def extract_mode_record(res: dict[str, Any], band_1based: int) -> dict[str, Any]:
    """Uniformly extract a single band's certified bracket dictionary from either Method A or Method B output."""
    if "certification" in res:
        for mb in res["certification"]["mode_brackets"]:
            if int(mb["band_1based"]) == int(band_1based):
                return mb
        raise KeyError(f"Band {band_1based} not in Method A result")
    for t in res.get("targets", []):
        if int(t["band_1based"]) == int(band_1based):
            return t
    raise KeyError(f"Band {band_1based} not in Method B result")


def free_gc() -> None:
    gc.collect()
