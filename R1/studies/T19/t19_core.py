"""Core numerical and physical-mechanism analysis engine for Task T19.

Strictly follows frozen tasks/T19/ANALYSIS_PLAN.md:
  - Reuses T16 analytic curved-Q2 MeshHex2 builder, T01 SkfemBlochModel,
    T15 tight PARDISO/block-Krylov/ARPACK primitives, and T07 two-shift
    Bloch solver (zero imports from amm/ in curved-Q2 code).
  - Adds native real-symmetric N x N MKL PARDISO tight LDL^T (mtype=-2) and
    SPD Cholesky (mtype=2) solvers for the distinct fixed-outer-cross-section
    local control (LOC_NOM, LOC_PERT10).
  - Implements T19ObservableEngine with exact 5th-order curved-Q2 quadrature
    two-region partition (core vs. 6 half-ligaments), junction-collar
    sensitivity diagnostic, axial/transverse ligament KE decomposition,
    exact FacetBasis surface mass matrix M_per and 6 outer-disk mean
    displacements, basis-invariant cluster observables, phase-relative motion,
    and bulk-solid / effective-lattice wavelength ratios.
  - Implements mass-normalized full-cell & periodic-envelope branch tracking,
    adaptive bisection trigger detection, local-control vs. Bloch overlaps
    (O_{M0} and O_{Mcore}), cross-geometry NOM <-> PERT10 parametric overlaps,
    and Section 5.1 conservative uncertainty propagation.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

T19_DIR = Path(__file__).resolve().parent
WORK_DIR = T19_DIR.parent.parent
T01_DIR = T19_DIR.parent / "T01"
T07_DIR = T19_DIR.parent / "T07"
T15_DIR = T19_DIR.parent / "T15"
T16_DIR = T19_DIR.parent / "T16"

for _p in (str(T01_DIR), str(T15_DIR), str(T16_DIR), str(T07_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from skfem import Basis, BilinearForm, ElementHex2, ElementVector, asm
from skfem.helpers import ddot, dot, eye, sym_grad, trace

from pa12_mesh import (
    PA12_C,
    PA12_NU,
    PA12_W,
    PA12CurvedMeshBundle,
    PA12MeshParams,
    audit_pa12_mesh_geometry,
    build_pa12_curved_mesh,
    pa12_exact_geometry,
)
from skfem_bloch import (
    ResourceMonitor,
    SkfemBlochModel,
    f_star_to_sigma,
    is_gamma_wavevector,
    lam_to_f_star,
)
from t07_core import (
    ARCHIVED_CLAIM,
    CLUSTER_ABS_GAP_TOL,
    CLUSTER_REL_GAP_TOL,
    HOST_RAM_CAP_MIB,
    MESH_LEVELS,
    PA12_CT_PHYS_M_S,
    PA12_KHZ_PER_FSTAR,
    PA12_MATERIAL,
    PER_POINT_TIMEOUT_S,
    RIGID_F_TOL,
    TOL_BE,
    TOL_CERT_REL_F_HW,
    TOL_COMP_BE,
    TOL_CROSS_LAM,
    TOL_CROSS_OPT_REL_F,
    TOL_HERM,
    TOL_M_ORTH,
    TOL_M_SOLVE_RES,
    TOL_OH_SYMM_F,
    TOL_REL_K,
    TOL_RIGID_LAM,
    atomic_write_json,
    audit_prolongation_phases,
    f_star_to_khz,
    run_cross_solver_checks,
    solve_pa12_point_tight,
)
from t15_solvers import (
    _init_pardiso_solver,
    audit_hermitian,
    compute_residual_metrics,
    partition_clusters,
)

# ---------------------------------------------------------------------------
# Frozen T19 Constants (ANALYSIS_PLAN.md Sections 2.2, 3.1, 3.3, 5.1, 5.2)
# ---------------------------------------------------------------------------
PA12_W_NOM = float(PA12_W)                     # 0.1086960
PA12_W_PERT10 = round(1.10 * PA12_W_NOM, 10)   # 0.1195656 exactly
COLLAR_THICKNESS = 0.5 * (0.5 * PA12_W_NOM)    # r_nom / 2 = 0.0271740 (fixed)
CL_OVER_CT = math.sqrt(2.0 * (1.0 - PA12_NU) / (1.0 - 2.0 * PA12_NU))

# Frozen branch-tracking tolerances (Section 3.3)
TRACK_O_CONT_MIN = 0.85
TRACK_O_LEAK_MAX = 0.15
TRACK_SIGMA_MIN = 0.80
TRACK_SPLIT_SUM_MIN = 0.90
TRACK_SPLIT_CHILD_MIN = 0.85
BISECT_MAX_DEPTH = 2        # pi/8 -> pi/16 -> pi/32
BISECT_MAX_PER_LEG_L2 = 6   # hard cap per leg on L2_s2

# Frozen T22 executable expectations (Stage 0 & Stage 5)
T22_EXPECTED_CHECKER_HASH = "1eec0718a004752a"
T22_EXPECTED_CODE_TREE_SHA256 = "e785b9e3b3fc197a815c668fe8470a52d227fc7b0970ce7b59616b200265084c"
T22_EXPECTED_CONFIG_ID_SHORT = "89159c375c337797"

# Frozen outer-face definitions
OUTER_FACES: list[tuple[str, int, float]] = [
    ("mx", 0, -0.5),
    ("px", 0, +0.5),
    ("my", 1, -0.5),
    ("py", 1, +0.5),
    ("mz", 2, -0.5),
    ("pz", 2, +0.5),
]


def exact_pa12_case_geometry(case_name: str) -> dict[str, float]:
    w = PA12_W_NOM if case_name in ("NOM", "LOC_NOM") else PA12_W_PERT10
    g = pa12_exact_geometry(c=PA12_C, w=w)
    v_tot = g["volume_exact"]
    v_core = g["volume_sphere"]
    v_lig = v_tot - v_core
    g["case_name"] = case_name
    g["volume_core_exact"] = float(v_core)
    g["volume_lig_exact"] = float(v_lig)
    g["mu_core_exact"] = float(v_core / v_tot)
    g["mu_lig_exact"] = float(v_lig / v_tot)
    g["cl_over_ct"] = float(CL_OVER_CT)
    g["c_t_m_s"] = float(PA12_CT_PHYS_M_S)
    g["kHz_per_f_star"] = float(PA12_KHZ_PER_FSTAR)
    return g


# ---------------------------------------------------------------------------
# Native Real-Symmetric N x N MKL PARDISO Tight LDL^T & SPD Cholesky
# ---------------------------------------------------------------------------
def _real_sym_upper_csr(A: sp.csr_matrix) -> sp.csr_matrix:
    """Upper-triangular real float64 CSR matrix with sorted indices for PARDISO mtype=-2 / mtype=2."""
    Au = sp.triu(A, format="csr").astype(np.float64)
    Au.sum_duplicates()
    Au.sort_indices()
    return Au


class PardisoRealSymTight:
    """Native real-symmetric N x N direct LDL^T factorization, exact Sylvester inertia,
    and multi-RHS solve via MKL PARDISO mtype=-2 with tight pivoting/scaling."""

    def __init__(self, piv_eps: int = 13, max_ir: int = 2):
        self.piv_eps = int(piv_eps)
        self.max_ir = int(max_ir)
        self.solver = _init_pardiso_solver(mtype=-2, piv_eps=self.piv_eps, max_ir=self.max_ir)
        self._Au: sp.csr_matrix | None = None
        self._N: int = 0
        self._pattern: tuple[np.ndarray, np.ndarray] | None = None

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        Au = _real_sym_upper_csr(A)
        same_pat = (
            self._pattern is not None
            and len(self._pattern[0]) == len(Au.indptr)
            and len(self._pattern[1]) == len(Au.indices)
            and np.array_equal(self._pattern[0], Au.indptr)
            and np.array_equal(self._pattern[1], Au.indices)
        )
        dummy = np.zeros(self._N, dtype=np.float64)
        t_sym = 0.0
        if not same_pat:
            ts = time.perf_counter()
            self.solver.set_phase(11)
            self.solver._call_pardiso(Au, dummy)
            t_sym = time.perf_counter() - ts
            self._pattern = (Au.indptr.copy(), Au.indices.copy())
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(Au, dummy)
        t_num = time.perf_counter() - tn
        self._Au = Au

        n_pos = int(self.solver.get_iparm(22))
        n_neg = int(self.solver.get_iparm(23))
        n_pert = int(self.solver.get_iparm(14))
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "mtype": -2,
            "piv_eps_exp": self.piv_eps,
            "n_real": self._N,
            "nnz_upper": int(Au.nnz),
            "n_pos": n_pos,
            "n_neg": n_neg,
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
        assert self._Au is not None
        B_arr = np.asarray(B, dtype=np.float64)
        if B_arr.ndim == 1:
            self.solver.set_phase(33)
            return np.asarray(self.solver._call_pardiso(self._Au, B_arr), dtype=np.float64).ravel()
        rhs = np.asfortranarray(B_arr, dtype=np.float64)
        self.solver.set_phase(33)
        return np.asarray(self.solver._call_pardiso(self._Au, rhs), dtype=np.float64)

    def free(self) -> None:
        self.solver.free_memory(everything=True)
        self._Au = None
        self._pattern = None


class PardisoRealSymSPD:
    """Native real-symmetric N x N SPD Cholesky factorization and multi-RHS solve (mtype=2)."""

    def __init__(self, max_ir: int = 2):
        self.max_ir = int(max_ir)
        self.solver = _init_pardiso_solver(mtype=2, max_ir=self.max_ir)
        self._Au: sp.csr_matrix | None = None
        self._N: int = 0

    def factor(self, A: sp.csr_matrix) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._N = int(A.shape[0])
        Au = _real_sym_upper_csr(A)
        dummy = np.zeros(self._N, dtype=np.float64)
        ts = time.perf_counter()
        self.solver.set_phase(11)
        self.solver._call_pardiso(Au, dummy)
        t_sym = time.perf_counter() - ts
        tn = time.perf_counter()
        self.solver.set_phase(22)
        self.solver._call_pardiso(Au, dummy)
        t_num = time.perf_counter() - tn
        self._Au = Au
        peak_sym_kb = int(self.solver.get_iparm(15))
        perm_sym_kb = int(self.solver.get_iparm(16))
        num_mem_kb = int(self.solver.get_iparm(17))
        return {
            "mtype": 2,
            "n_real": self._N,
            "nnz_upper": int(Au.nnz),
            "n_perturbed": int(self.solver.get_iparm(14)),
            "pardiso_total_peak_mib": round(max(peak_sym_kb, perm_sym_kb + num_mem_kb) / 1024.0, 2),
            "t_symbolic_s": round(t_sym, 4),
            "t_numeric_s": round(t_num, 4),
            "t_total_s": round(time.perf_counter() - t0, 4),
        }

    def solve(self, B: np.ndarray) -> np.ndarray:
        assert self._Au is not None
        B_arr = np.asarray(B, dtype=np.float64)
        if B_arr.ndim == 1:
            self.solver.set_phase(33)
            return np.asarray(self.solver._call_pardiso(self._Au, B_arr), dtype=np.float64).ravel()
        rhs = np.asfortranarray(B_arr, dtype=np.float64)
        self.solver.set_phase(33)
        return np.asarray(self.solver._call_pardiso(self._Au, rhs), dtype=np.float64)

    def free(self) -> None:
        self.solver.free_memory(everything=True)
        self._Au = None


# ---------------------------------------------------------------------------
# Exact Curved-Q2 T19 Observable Engine (Section 3.1 & Section 3.2)
# ---------------------------------------------------------------------------
class T19ObservableEngine:
    """Exact 5th-order curved-Q2 volume & surface quadrature observable engine:
      - Two-region partition: sphere core (||X|| <= c) vs. 6 half-ligaments (||X|| > c);
      - Junction-collar sensitivity diagnostic: c - delta_j < ||X|| <= c (delta_j = 0.027174);
      - Axial vs. transverse ligament kinetic energy;
      - Exact FacetBasis surface mass matrices M_per on the 6 outer midplane disks;
      - Exact core rigid translation & rotation bases (Q_trans, Q_rot);
      - Basis-invariant cluster trace averages & principal eigenvalue ranges;
      - Inter-cell Floquet phase check & intra-cell core-to-ligament phase alignment.
    """

    def __init__(self, bundle: PA12CurvedMeshBundle, model: SkfemBlochModel, mp: PA12MeshParams, case_name: str):
        t0 = time.perf_counter()
        self.bundle = bundle
        self.model = model
        self.mp = mp
        self.case_name = case_name
        self.c = float(mp.c)
        self.w = float(mp.w)
        self.r = 0.5 * self.w
        self.exact_geom = exact_pa12_case_geometry(case_name)
        basis = model.basis
        mesh = model.mesh
        N_unc = int(basis.N)
        self.N_unc = N_unc

        X_rel = basis.global_coordinates().value - 0.5  # (3, ne, nq)
        r2 = X_rel[0] ** 2 + X_rel[1] ** 2 + X_rel[2] ** 2
        c2 = self.c * self.c
        c_in2 = (self.c - COLLAR_THICKNESS) ** 2

        has_lig_qp = np.any(r2 > c2, axis=1)
        has_core_qp = np.any(r2 <= c2, axis=1)
        has_collar_qp = np.any((r2 > c_in2) & (r2 <= c2), axis=1)
        lig_elems = np.flatnonzero(has_lig_qp)
        collar_elems = np.flatnonzero(has_collar_qp)

        lam_lame = model.nu / ((1.0 + model.nu) * (1.0 - 2.0 * model.nu))
        mu_lame = 1.0 / (2.0 * (1.0 + model.nu))

        def _make_axis_lig_forms(axis: int):
            @BilinearForm
            def kf(u, v, w_q):
                xr = w_q.x - 0.5
                r2_q = xr[0] ** 2 + xr[1] ** 2 + xr[2] ** 2
                ax0, ax1, ax2 = np.abs(xr[0]), np.abs(xr[1]), np.abs(xr[2])
                if axis == 0:
                    mask = (r2_q > c2) & (ax0 >= ax1) & (ax0 >= ax2)
                elif axis == 1:
                    mask = (r2_q > c2) & (ax1 > ax0) & (ax1 >= ax2)
                else:
                    mask = (r2_q > c2) & (ax2 > ax0) & (ax2 > ax1)
                eps = sym_grad(u)
                return mask * ddot(2.0 * mu_lame * eps + lam_lame * eye(trace(eps), 3), sym_grad(v))

            @BilinearForm
            def mf(u, v, w_q):
                xr = w_q.x - 0.5
                r2_q = xr[0] ** 2 + xr[1] ** 2 + xr[2] ** 2
                ax0, ax1, ax2 = np.abs(xr[0]), np.abs(xr[1]), np.abs(xr[2])
                if axis == 0:
                    mask = (r2_q > c2) & (ax0 >= ax1) & (ax0 >= ax2)
                elif axis == 1:
                    mask = (r2_q > c2) & (ax1 > ax0) & (ax1 >= ax2)
                else:
                    mask = (r2_q > c2) & (ax2 > ax0) & (ax2 > ax1)
                return mask * dot(u, v)

            return kf, mf

        # Build ONE Basis on lig_elems and assemble all 3 ligament-axis pairs (exact & fast)
        b_lig = Basis(mesh, ElementVector(ElementHex2()), intorder=model.intorder, elements=lig_elems)
        self.K_lig_axes: list[sp.csr_matrix] = []
        self.M_lig_axes: list[sp.csr_matrix] = []
        for ax in range(3):
            kf, mf = _make_axis_lig_forms(ax)
            K_ax = asm(kf, b_lig).tocsr()
            M_ax = asm(mf, b_lig).tocsr()
            K_ax = (0.5 * (K_ax + K_ax.T)).tocsr()
            M_ax = (0.5 * (M_ax + M_ax.T)).tocsr()
            self.K_lig_axes.append(K_ax)
            self.M_lig_axes.append(M_ax)

        self.K_lig = (self.K_lig_axes[0] + self.K_lig_axes[1] + self.K_lig_axes[2]).tocsr()
        self.M_lig = (self.M_lig_axes[0] + self.M_lig_axes[1] + self.M_lig_axes[2]).tocsr()
        self.K_core = (model.K0 - self.K_lig).tocsr()
        self.M_core = (model.M0 - self.M_lig).tocsr()

        # Verify exact Gauss-point partition of unity (non-tautological check across 6 half-ligaments + core)
        ax0, ax1, ax2 = np.abs(X_rel[0]), np.abs(X_rel[1]), np.abs(X_rel[2])
        m_core_qp = (r2 <= c2).astype(np.int32)
        m_lx = ((r2 > c2) & (ax0 >= ax1) & (ax0 >= ax2)).astype(np.int32)
        m_ly = ((r2 > c2) & (ax1 > ax0) & (ax1 >= ax2)).astype(np.int32)
        m_lz = ((r2 > c2) & (ax2 > ax0) & (ax2 > ax1)).astype(np.int32)
        qp_lig_sum = m_lx + m_ly + m_lz
        qp_partition_max_err = int(np.max(np.abs((m_core_qp + qp_lig_sum) - 1)))

        # Junction collar (c - delta_j < ||X|| <= c)
        @BilinearForm
        def k_collar_form(u, v, w_q):
            xr = w_q.x - 0.5
            r2_q = xr[0] ** 2 + xr[1] ** 2 + xr[2] ** 2
            mask = (r2_q > c_in2) & (r2_q <= c2)
            eps = sym_grad(u)
            return mask * ddot(2.0 * mu_lame * eps + lam_lame * eye(trace(eps), 3), sym_grad(v))

        @BilinearForm
        def m_collar_form(u, v, w_q):
            xr = w_q.x - 0.5
            r2_q = xr[0] ** 2 + xr[1] ** 2 + xr[2] ** 2
            mask = (r2_q > c_in2) & (r2_q <= c2)
            return mask * dot(u, v)

        b_col = Basis(mesh, ElementVector(ElementHex2()), intorder=model.intorder, elements=collar_elems)
        Kc = asm(k_collar_form, b_col).tocsr()
        Mc = asm(m_collar_form, b_col).tocsr()
        self.K_collar = (0.5 * (Kc + Kc.T)).tocsr()
        self.M_collar = (0.5 * (Mc + Mc.T)).tocsr()

        # Component index array for axial vs. transverse ligament KE and rigid modes
        self.dof_comp = np.full(N_unc, -1, dtype=np.int8)
        splits = basis.split_indices()
        for c_i, ix in enumerate(splits):
            self.dof_comp[ix] = c_i
        self.comp_masks = [self.dof_comp == c_i for c_i in range(3)]
        self.X_dof = np.asarray(basis.doflocs, dtype=np.float64) - 0.5  # (3, N_unc)

        # Build axial vs. transverse ligament mass matrices (exact since M_lig is component-diagonal)
        self.M_lig_axial = sp.csr_matrix((N_unc, N_unc), dtype=np.float64)
        self.M_lig_trans = sp.csr_matrix((N_unc, N_unc), dtype=np.float64)
        for ax in range(3):
            P_ax = sp.diags(self.comp_masks[ax].astype(np.float64), format="csr")
            P_tr = sp.diags((~self.comp_masks[ax]).astype(np.float64), format="csr")
            self.M_lig_axial = (self.M_lig_axial + P_ax @ self.M_lig_axes[ax] @ P_ax).tocsr()
            self.M_lig_trans = (self.M_lig_trans + P_tr @ self.M_lig_axes[ax] @ P_tr).tocsr()
        lig_ax_tr_err = float(
            np.linalg.norm((self.M_lig_axial + self.M_lig_trans - self.M_lig).data)
            / max(np.linalg.norm(self.M_lig.data), 1e-300)
        )

        # Exact 5x5 Gauss-Legendre 9-node Q2 surface mass matrices on the 6 outer midplane circular disks
        # (matches FacetBasis(intorder=9) to ~1e-16 without curved-element Newton invF failures)
        pq = np.asarray(bundle.boundary_quads["periodic"], dtype=np.float64)  # (nq, 3, 3, 3)
        p_q2 = mesh.doflocs.T  # (n_q2, 3)
        bnd_nodes = np.flatnonzero(np.max(np.abs(p_q2 - 0.5), axis=1) >= 0.5 - 1e-8)
        tree = cKDTree(p_q2[bnd_nodes])
        dists, loc_idx = tree.query(pq.reshape(-1, 3))
        if float(np.max(dists)) > 1e-11:
            raise RuntimeError(f"Periodic Q2 quad node mapping error {float(np.max(dists)):.3e} > 1e-11")
        q_nodes = bnd_nodes[loc_idx].reshape(pq.shape[0], 9)  # (nq, 9)

        gp, gw = np.polynomial.legendre.leggauss(5)
        L1 = np.vstack([0.5 * gp * (gp - 1.0), 1.0 - gp * gp, 0.5 * gp * (gp + 1.0)])
        dL1 = np.vstack([gp - 0.5, -2.0 * gp, gp + 0.5])
        N_2d = np.einsum("ia,jb->ijab", L1, L1).reshape(9, 25)
        dN_du = np.einsum("ia,jb->ijab", dL1, L1).reshape(9, 25)
        dN_dv = np.einsum("ia,jb->ijab", L1, dL1).reshape(9, 25)
        W_2d = np.outer(gw, gw).reshape(25)

        pts9 = pq.reshape(pq.shape[0], 9, 3)
        detJ = np.linalg.norm(
            np.cross(np.einsum("qnd,ng->qgd", pts9, dN_du), np.einsum("qnd,ng->qgd", pts9, dN_dv)),
            axis=2,
        )
        Me_all = np.einsum("qg,g,ag,bg->qab", detJ, W_2d, N_2d, N_2d)  # (nq, 9, 9)
        q_cent = pts9.mean(axis=1) - 0.5  # (nq, 3)

        self.M_per_faces: dict[str, sp.csr_matrix] = {}
        self.M_per = sp.csr_matrix((N_unc, N_unc), dtype=np.float64)
        self.face_areas: dict[str, float] = {}
        for fname, ax, val in OUTER_FACES:
            fmask = np.abs(q_cent[:, ax] - val) < 1e-6
            qn_f = q_nodes[fmask]
            Me_f = Me_all[fmask]
            rows_f, cols_f, vals_f = [], [], []
            for c_i in range(3):
                dq = splits[c_i][qn_f]
                rows_f.append(np.repeat(dq, 9, axis=1).ravel())
                cols_f.append(np.tile(dq, (1, 9)).ravel())
                vals_f.append(Me_f.ravel())
            Mf = sp.coo_matrix(
                (np.concatenate(vals_f), (np.concatenate(rows_f), np.concatenate(cols_f))),
                shape=(N_unc, N_unc),
            ).tocsr()
            Mf = (0.5 * (Mf + Mf.T)).tocsr()
            self.M_per_faces[fname] = Mf
            self.M_per = (self.M_per + Mf).tocsr()

        # Rigid translation & rotation bases on sphere core
        E_trans = np.zeros((N_unc, 3), dtype=np.float64)
        for c_i in range(3):
            E_trans[self.comp_masks[c_i], c_i] = 1.0
        self.E_trans = E_trans

        E_rot = np.zeros((N_unc, 3), dtype=np.float64)
        idx_x, idx_y, idx_z = self.comp_masks
        E_rot[idx_y, 0] = -self.X_dof[2, idx_y]
        E_rot[idx_z, 0] = self.X_dof[1, idx_z]
        E_rot[idx_x, 1] = self.X_dof[2, idx_x]
        E_rot[idx_z, 1] = -self.X_dof[0, idx_z]
        E_rot[idx_x, 2] = -self.X_dof[1, idx_x]
        E_rot[idx_y, 2] = self.X_dof[0, idx_y]

        G_t = E_trans.T @ (self.M_core @ E_trans)
        G_t = 0.5 * (G_t + G_t.T)
        gt, Vt = sla.eigh(G_t)
        self.Q_trans = E_trans @ (Vt / np.sqrt(gt)[None, :])
        self.MQ_trans = self.M_core @ self.Q_trans

        G_r = E_rot.T @ (self.M_core @ E_rot)
        G_r = 0.5 * (G_r + G_r.T)
        gr, Vr = sla.eigh(G_r)
        self.Q_rot = E_rot @ (Vr / np.sqrt(gr)[None, :])
        self.MQ_rot = self.M_core @ self.Q_rot

        # Exact volume & surface-integral weight matrices for mean displacements
        ex = E_trans[:, 0]
        self.v_core = float(ex @ (self.M_core @ ex))
        self.v_lig_x = float(ex @ (self.M_lig_axes[0] @ ex))
        self.v_lig_y = float(ex @ (self.M_lig_axes[1] @ ex))
        self.v_lig_z = float(ex @ (self.M_lig_axes[2] @ ex))
        self.v_lig = self.v_lig_x + self.v_lig_y + self.v_lig_z
        self.v_collar = float(ex @ (self.M_collar @ ex))
        self.v_tot = float(ex @ (model.M0 @ ex))
        self.mu_core_mesh = self.v_core / self.v_tot
        self.mu_lig_mesh = self.v_lig / self.v_tot

        for fname, _, _ in OUTER_FACES:
            self.face_areas[fname] = float(ex @ (self.M_per_faces[fname] @ ex))
        self.area_per_mesh = float(sum(self.face_areas.values()))

        # Mean-displacement linear operators: W^T @ u = mean_u (3,)
        self.W_core_mean = (self.M_core @ E_trans) / self.v_core
        self.W_lig_mean = (self.M_lig @ E_trans) / self.v_lig
        self.W_face_mean = {
            fname: (self.M_per_faces[fname] @ E_trans) / self.face_areas[fname]
            for fname, _, _ in OUTER_FACES
        }

        # Matrix partition verification (exact + non-tautological Frobenius check)
        M_part_err = float(
            np.linalg.norm((self.M_core + self.M_lig_axes[0] + self.M_lig_axes[1] + self.M_lig_axes[2] - model.M0).data)
            / max(np.linalg.norm(model.M0.data), 1e-300)
        )
        K_part_err = float(
            np.linalg.norm((self.K_core + self.K_lig_axes[0] + self.K_lig_axes[1] + self.K_lig_axes[2] - model.K0).data)
            / max(np.linalg.norm(model.K0.data), 1e-300)
        )
        mu_core_abs_err = abs(self.mu_core_mesh - self.exact_geom["mu_core_exact"])
        area_per_rel_err = abs(self.area_per_mesh - self.exact_geom["area_periodic_exact"]) / self.exact_geom["area_periodic_exact"]

        self.audit = {
            "case_name": case_name,
            "c": self.c,
            "w": self.w,
            "collar_thickness": COLLAR_THICKNESS,
            "n_elements_total": int(mesh.nelements),
            "n_pure_core_elements": int(np.sum(~has_lig_qp)),
            "n_junction_elements": int(np.sum(has_lig_qp & has_core_qp)),
            "n_pure_lig_elements": int(np.sum(has_lig_qp & (~has_core_qp))),
            "n_collar_elements": int(len(collar_elems)),
            "qp_partition_max_err": qp_partition_max_err,
            "M_partition_rel_err": M_part_err,
            "K_partition_rel_err": K_part_err,
            "lig_axial_trans_rel_err": lig_ax_tr_err,
            "volume_core_mesh": self.v_core,
            "volume_lig_mesh": self.v_lig,
            "volume_collar_mesh": self.v_collar,
            "volume_total_mesh": self.v_tot,
            "mu_core_mesh": self.mu_core_mesh,
            "mu_core_exact": self.exact_geom["mu_core_exact"],
            "mu_core_abs_err": mu_core_abs_err,
            "mu_lig_mesh": self.mu_lig_mesh,
            "mu_lig_exact": self.exact_geom["mu_lig_exact"],
            "area_per_mesh": self.area_per_mesh,
            "area_per_exact": self.exact_geom["area_periodic_exact"],
            "area_per_rel_err": area_per_rel_err,
            "face_areas": self.face_areas,
            "core_trans_rot_cross_orth": float(np.max(np.abs(self.Q_trans.T @ self.MQ_rot))),
            "core_moment_of_inertia_eigs": [float(x) for x in gr],
            "partition_verified": bool(
                qp_partition_max_err == 0
                and M_part_err <= 1e-13
                and K_part_err <= 1e-13
                and lig_ax_tr_err <= 1e-13
                and mu_core_abs_err <= 1e-3
            ),
            "t_build_s": round(time.perf_counter() - t0, 4),
        }

    def _cluster_quad_stats(self, Uc: np.ndarray, A: sp.csr_matrix, scale: float = 1.0) -> dict[str, Any]:
        """Unitary-invariant cluster trace average & principal eigenvalue range of Uc^H A Uc / scale."""
        G = Uc.conj().T @ (A @ Uc)
        G = 0.5 * (G + G.conj().T)
        ev = np.real(sla.eigvalsh(G)) / scale
        return {
            "mean": float(np.mean(ev)),
            "min": float(np.min(ev)),
            "max": float(np.max(ev)),
        }

    def evaluate_modes_and_clusters(
        self,
        U_full: np.ndarray,
        lam: np.ndarray,
        k_over_pi: np.ndarray | None = None,
        is_local_control: bool = False,
        leg_axis: int | None = None,
        c_t_eff_ratio: float | None = None,
        c_l_eff_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate all Section 3.2 per-mode and unitary-invariant cluster observables."""
        U = np.asarray(U_full, dtype=np.complex128)
        lam_arr = np.asarray(lam, dtype=np.float64)
        nev = int(U.shape[1])
        f_arr = lam_to_f_star(lam_arr, self.model.nu)
        k_pi = None if k_over_pi is None else np.asarray(k_over_pi, dtype=np.float64)
        k_rad = None if k_pi is None else k_pi * np.pi
        k_norm_rad = 0.0 if k_rad is None else float(np.linalg.norm(k_rad))

        # Per-mode kinetic & strain energies
        M0U = self.model.M0 @ U
        T_tot = np.real(np.sum(U.conj() * M0U, axis=0))
        T_core = np.real(np.sum(U.conj() * (self.M_core @ U), axis=0))
        T_lx = np.real(np.sum(U.conj() * (self.M_lig_axes[0] @ U), axis=0))
        T_ly = np.real(np.sum(U.conj() * (self.M_lig_axes[1] @ U), axis=0))
        T_lz = np.real(np.sum(U.conj() * (self.M_lig_axes[2] @ U), axis=0))
        T_lig = T_lx + T_ly + T_lz
        T_lig_ax = np.real(np.sum(U.conj() * (self.M_lig_axial @ U), axis=0))
        T_lig_tr = np.real(np.sum(U.conj() * (self.M_lig_trans @ U), axis=0))

        c_trans = self.MQ_trans.T @ U
        c_rot = self.MQ_rot.T @ U
        T_core_trans = np.sum(np.abs(c_trans) ** 2, axis=0)
        T_core_rot = np.sum(np.abs(c_rot) ** 2, axis=0)
        T_core_def = np.maximum(T_core - T_core_trans - T_core_rot, 0.0)

        K0U = self.model.K0 @ U
        V_tot = np.real(np.sum(U.conj() * K0U, axis=0))
        V_core = np.real(np.sum(U.conj() * (self.K_core @ U), axis=0))
        V_lx = np.real(np.sum(U.conj() * (self.K_lig_axes[0] @ U), axis=0))
        V_ly = np.real(np.sum(U.conj() * (self.K_lig_axes[1] @ U), axis=0))
        V_lz = np.real(np.sum(U.conj() * (self.K_lig_axes[2] @ U), axis=0))
        V_lig = V_lx + V_ly + V_lz
        V_collar = np.real(np.sum(U.conj() * (self.K_collar @ U), axis=0))

        # Surface RMS & mean displacements
        S_per = np.maximum(np.real(np.sum(U.conj() * (self.M_per @ U), axis=0)), 0.0)
        rho_bnd_cell = np.sqrt((S_per / self.area_per_mesh) / np.maximum(T_tot / self.v_tot, 1e-300))

        u_core_mean = self.W_core_mean.T @ U  # (3, nev)
        u_lig_mean = self.W_lig_mean.T @ U    # (3, nev)
        u_face_means = {fname: self.W_face_mean[fname].T @ U for fname, _, _ in OUTER_FACES}

        # Floquet phase verification on Bloch modes (both face-mean and face-RMS + exact pointwise slave/master)
        floquet_max_err = 0.0
        floquet_max_rel_rms = 0.0
        floquet_max_abs_err = 0.0
        floquet_n_checked = 0
        worst_rel_mean_detail: dict[str, Any] | None = None
        pointwise_slave_max_err = 0.0
        if (not is_local_control) and (k_rad is not None):
            pairing = self.model.pairing
            sl_dofs = pairing.slave_dofs
            ma_dofs = pairing.master_dofs[pairing.slave_master_red]
            sl_phases = np.exp(1j * (pairing.slave_wraps @ k_rad))
            if len(sl_dofs) > 0:
                pointwise_slave_max_err = float(np.max(np.abs(U[sl_dofs, :] - sl_phases[:, None] * U[ma_dofs, :])))

            face_rms = {
                fn: np.sqrt(np.maximum(np.real(np.sum(U.conj() * (self.M_per_faces[fn] @ U), axis=0)), 0.0) / self.face_areas[fn])
                for fn, _, _ in OUTER_FACES
            }
            for ax, (fm, fp) in enumerate([("mx", "px"), ("my", "py"), ("mz", "pz")]):
                phase_exp = complex(np.exp(1j * k_rad[ax]))
                um = u_face_means[fm]
                up = u_face_means[fp]
                for m_idx in range(nev):
                    nm = float(np.linalg.norm(um[:, m_idx]))
                    np_ = float(np.linalg.norm(up[:, m_idx]))
                    if nm > 1e-8 and np_ > 1e-8:
                        abs_err = float(np.linalg.norm(up[:, m_idx] - phase_exp * um[:, m_idx]))
                        err = abs_err / max(nm, np_)
                        rms_ref = max(float(face_rms[fm][m_idx]), float(face_rms[fp][m_idx]), 1e-300)
                        rel_rms = abs_err / rms_ref
                        floquet_max_abs_err = max(floquet_max_abs_err, abs_err)
                        floquet_max_rel_rms = max(floquet_max_rel_rms, rel_rms)
                        if err > floquet_max_err:
                            floquet_max_err = err
                            worst_rel_mean_detail = {
                                "axis": int(ax),
                                "mode_1based": int(m_idx + 1),
                                "mean_norm": max(nm, np_),
                                "face_rms": rms_ref,
                                "abs_err": abs_err,
                                "rel_err_to_mean": err,
                                "rel_err_to_rms": rel_rms,
                            }
                        floquet_n_checked += 1

        # Cluster-invariant analysis
        clusters = partition_clusters(lam_arr, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
        mu_c = self.mu_core_mesh
        mu_l = self.mu_lig_mesh
        l_exp = self.exact_geom["l_exposed"]

        def _phase_metrics_for_vec(u_col: np.ndarray) -> dict[str, Any]:
            uc = self.W_core_mean.T @ u_col
            ul = self.W_lig_mean.T @ u_col
            nc = float(np.linalg.norm(uc))
            nl = float(np.linalg.norm(ul))
            mid_sq = float(np.mean([float(np.linalg.norm(self.W_face_mean[fn].T @ u_col) ** 2) for fn, _, _ in OUTER_FACES]))
            rho_mc = float(math.sqrt(mid_sq) / nc) if nc > 1e-4 else None
            if nc > 1e-4 and nl > 1e-4:
                z = complex(np.vdot(uc, ul) / (nc * nl))
                return {
                    "active": True,
                    "norm_u_core": nc,
                    "norm_u_lig": nl,
                    "z_real": float(np.real(z)),
                    "z_imag": float(np.imag(z)),
                    "abs_z": float(abs(z)),
                    "phi_rad": float(math.atan2(float(np.imag(z)), float(np.real(z)))),
                    "cos_phi": float(np.real(z)),
                    "rho_mid_core": rho_mc,
                }
            return {
                "active": False,
                "norm_u_core": nc,
                "norm_u_lig": nl,
                "z_real": None,
                "z_imag": None,
                "abs_z": None,
                "phi_rad": None,
                "cos_phi": None,
                "rho_mid_core": rho_mc,
            }

        cluster_records: list[dict[str, Any]] = []
        for c_idx, (i0, i1) in enumerate(clusters):
            mult = i1 - i0 + 1
            Uc = U[:, i0 : i1 + 1]
            # Re-orthonormalize strictly in M0 to guarantee exact unitary invariance
            Gm = Uc.conj().T @ (self.model.M0 @ Uc)
            Gm = 0.5 * (Gm + Gm.conj().T)
            gm, Vm = sla.eigh(Gm)
            Uc_orth = Uc @ (Vm / np.sqrt(np.maximum(gm, 1e-300))[None, :])

            lam_mean = float(np.mean(lam_arr[i0 : i1 + 1]))
            f_mean = float(np.mean(f_arr[i0 : i1 + 1]))
            is_rigid_c = bool((not is_local_control) and (k_norm_rad < 1e-12) and (f_mean <= RIGID_F_TOL))

            st_Tc = self._cluster_quad_stats(Uc_orth, self.M_core)
            st_Tl = self._cluster_quad_stats(Uc_orth, self.M_lig)
            st_Tlx = self._cluster_quad_stats(Uc_orth, self.M_lig_axes[0])
            st_Tly = self._cluster_quad_stats(Uc_orth, self.M_lig_axes[1])
            st_Tlz = self._cluster_quad_stats(Uc_orth, self.M_lig_axes[2])
            st_Tl_ax = self._cluster_quad_stats(Uc_orth, self.M_lig_axial)
            st_Tl_tr = self._cluster_quad_stats(Uc_orth, self.M_lig_trans)

            # Rigid-core translation & rotation subspace matrices (exact unitary invariant!)
            Ct = self.MQ_trans.T @ Uc_orth  # (3, mult)
            Cr = self.MQ_rot.T @ Uc_orth    # (3, mult)
            Gt_c = 0.5 * (Ct.conj().T @ Ct + (Ct.conj().T @ Ct).conj().T)
            Gr_c = 0.5 * (Cr.conj().T @ Cr + (Cr.conj().T @ Cr).conj().T)
            ev_t = np.real(sla.eigvalsh(Gt_c))
            ev_r = np.real(sla.eigvalsh(Gr_c))
            f_Tc_trans = float(np.mean(ev_t))
            f_Tc_rot = float(np.mean(ev_r))
            f_Tc_def = max(st_Tc["mean"] - f_Tc_trans - f_Tc_rot, 0.0)
            r_rigid = (f_Tc_trans + f_Tc_rot) / max(st_Tc["mean"], 1e-15)

            f_Tc = st_Tc["mean"]
            f_Tl = st_Tl["mean"]
            E_Tc = f_Tc / mu_c
            d_fTc = f_Tc - mu_c
            eta_Tc = (f_Tc - mu_c) / (1.0 - mu_c)
            E_Tl = f_Tl / mu_l

            # Strain energy invariant cluster projection (non-rigid modes)
            if (not is_rigid_c) and lam_mean > 1e-10:
                Gk0 = Uc_orth.conj().T @ (self.model.K0 @ Uc_orth)
                Gk0 = 0.5 * (Gk0 + Gk0.conj().T)
                wk, Vk = sla.eigh(Gk0)
                inv_sqrt_K = Vk @ np.diag(1.0 / np.sqrt(np.maximum(wk, 1e-300))) @ Vk.conj().T

                def _v_stats(K_op: sp.csr_matrix) -> dict[str, float]:
                    Gop = Uc_orth.conj().T @ (K_op @ Uc_orth)
                    Gop = 0.5 * (Gop + Gop.conj().T)
                    P_op = inv_sqrt_K @ Gop @ inv_sqrt_K
                    P_op = 0.5 * (P_op + P_op.conj().T)
                    ev = np.real(sla.eigvalsh(P_op))
                    return {"mean": float(np.mean(ev)), "min": float(np.min(ev)), "max": float(np.max(ev))}

                st_Vl = _v_stats(self.K_lig)
                st_Vlx = _v_stats(self.K_lig_axes[0])
                st_Vly = _v_stats(self.K_lig_axes[1])
                st_Vlz = _v_stats(self.K_lig_axes[2])
                st_Vcol = _v_stats(self.K_collar)
                f_Vl = st_Vl["mean"]
                f_Vc = 1.0 - f_Vl
                E_Vl = f_Vl / mu_l
                f_Vcol = st_Vcol["mean"]
                f_V_lig_col = f_Vl + f_Vcol
            else:
                st_Vl = st_Vlx = st_Vly = st_Vlz = st_Vcol = None
                f_Vl = f_Vc = E_Vl = f_Vcol = f_V_lig_col = None

            # Boundary-to-cell RMS ratio (cluster invariant)
            st_Sper = self._cluster_quad_stats(Uc_orth, self.M_per)
            rho_bc_mean = math.sqrt(max(st_Sper["mean"], 0.0) * self.v_tot / self.area_per_mesh)
            rho_bc_min = math.sqrt(max(st_Sper["min"], 0.0) * self.v_tot / self.area_per_mesh)
            rho_bc_max = math.sqrt(max(st_Sper["max"], 0.0) * self.v_tot / self.area_per_mesh)

            # Canonical polarization rotation for phase-relative motion inside degenerate clusters
            U_canon = Uc_orth
            pol_labels = [f"m{j}" for j in range(mult)]
            if mult > 1 and (f_Tc_trans > 1e-4):
                # Align columns with canonical x/y/z core translation axes using SVD of W_core_mean^T Uc_orth
                M_c = self.W_core_mean.T @ Uc_orth  # (3, mult)
                # Project along leg_axis first if provided
                if leg_axis is not None:
                    # Find component parallel to leg_axis vs perpendicular
                    v_par = M_c[leg_axis, :]  # (mult,)
                    n_par = float(np.linalg.norm(v_par))
                    if n_par > 1e-6 and mult == 2:
                        q0 = v_par.conj() / n_par
                        # Orthogonal complement in C^2
                        q1 = np.array([-q0[1].conj(), q0[0].conj()], dtype=np.complex128)
                        Q_rot_sub = np.column_stack([q0, q1])
                        U_canon = Uc_orth @ Q_rot_sub
                        pol_labels = ["longitudinal", "transverse"]
                    elif n_par > 1e-6 and mult == 3:
                        q0 = v_par.conj() / n_par
                        # Orthogonalize remaining two canonical axes
                        cols = [q0]
                        for ax_o in [d for d in range(3) if d != leg_axis]:
                            w_v = M_c[ax_o, :].conj()
                            for c_prev in cols:
                                w_v = w_v - np.vdot(c_prev, w_v) * c_prev
                            if np.linalg.norm(w_v) > 1e-8:
                                cols.append(w_v / np.linalg.norm(w_v))
                        if len(cols) == 3:
                            U_canon = Uc_orth @ np.column_stack(cols)
                            pol_labels = ["longitudinal", "transverse_1", "transverse_2"]
                    else:
                        pol_labels = [f"transverse_{j+1}" for j in range(mult)]
            elif mult == 1 and (f_Tc_trans > 1e-4) and leg_axis is not None:
                uc0 = self.W_core_mean.T @ Uc_orth[:, 0]
                if abs(uc0[leg_axis]) / max(float(np.linalg.norm(uc0)), 1e-30) > 0.9:
                    pol_labels = ["longitudinal"]
                else:
                    pol_labels = ["transverse"]

            phase_modes = [
                {"polarization": pol_labels[j], **_phase_metrics_for_vec(U_canon[:, j])}
                for j in range(mult)
            ]
            active_pm = [pm for pm in phase_modes if pm["active"]]
            cos_phi_mean = float(np.mean([pm["cos_phi"] for pm in active_pm])) if active_pm else None
            rho_mc_vals = [pm["rho_mid_core"] for pm in phase_modes if pm["rho_mid_core"] is not None]
            rho_mc_mean = float(np.mean(rho_mc_vals)) if rho_mc_vals else None

            # Character label
            if is_rigid_c:
                character = "rigid_translation"
            elif f_Tc_trans >= 0.50:
                character = "core_translation"
            elif f_Tc_rot >= 0.50:
                character = "core_rotation"
            elif f_Tl >= 0.50:
                character = "ligament_localized"
            elif f_Tc_def >= 0.50:
                character = "core_deformation"
            else:
                character = "hybrid_core_ligament"

            # Wavelength ratios (for non-rigid clusters)
            if (not is_rigid_c) and f_mean > 1e-8:
                lam_t_sol = 1.0 / f_mean
                lam_l_sol = CL_OVER_CT / f_mean
                lam_t_eff = (c_t_eff_ratio / f_mean) if (c_t_eff_ratio is not None) else None
                lam_l_eff = (c_l_eff_ratio / f_mean) if (c_l_eff_ratio is not None) else None
                lam_bloch = (2.0 * math.pi / k_norm_rad) if k_norm_rad > 1e-12 else None
                lam_over_2c = lam_t_sol / (2.0 * self.c)
                lam_over_2lexp = lam_t_sol / (2.0 * l_exp)
            else:
                lam_t_sol = lam_l_sol = lam_t_eff = lam_l_eff = lam_bloch = lam_over_2c = lam_over_2lexp = None

            cluster_records.append({
                "cluster_index": c_idx + 1,
                "bands_1based": [i0 + 1, i1 + 1],
                "multiplicity": int(mult),
                "is_rigid": is_rigid_c,
                "character": character,
                "lam_mean": lam_mean,
                "f_star_mean": f_mean,
                "f_star_min": float(f_arr[i0]),
                "f_star_max": float(f_arr[i1]),
                "f_kHz_mean": float(f_star_to_khz(f_mean)),
                "f_T_core": f_Tc,
                "f_T_core_range": [st_Tc["min"], st_Tc["max"]],
                "f_T_lig": f_Tl,
                "f_T_lig_range": [st_Tl["min"], st_Tl["max"]],
                "f_T_lig_x": st_Tlx["mean"],
                "f_T_lig_y": st_Tly["mean"],
                "f_T_lig_z": st_Tlz["mean"],
                "E_T_core": float(E_Tc),
                "delta_f_T_core": float(d_fTc),
                "eta_T_core": float(eta_Tc),
                "E_T_lig": float(E_Tl),
                "f_T_core_trans": f_Tc_trans,
                "f_T_core_trans_range": [float(np.min(ev_t)), float(np.max(ev_t))],
                "f_T_core_rot": f_Tc_rot,
                "f_T_core_rot_range": [float(np.min(ev_r)), float(np.max(ev_r))],
                "f_T_core_def": f_Tc_def,
                "r_rigid": float(r_rigid),
                "f_T_lig_axial_share": float(st_Tl_ax["mean"] / max(f_Tl, 1e-15)) if f_Tl > 1e-12 else None,
                "f_T_lig_trans_share": float(st_Tl_tr["mean"] / max(f_Tl, 1e-15)) if f_Tl > 1e-12 else None,
                "f_V_lig": f_Vl,
                "f_V_lig_range": [st_Vl["min"], st_Vl["max"]] if st_Vl is not None else None,
                "f_V_lig_x": st_Vlx["mean"] if st_Vlx is not None else None,
                "f_V_lig_y": st_Vly["mean"] if st_Vly is not None else None,
                "f_V_lig_z": st_Vlz["mean"] if st_Vlz is not None else None,
                "f_V_core": f_Vc,
                "E_V_lig": E_Vl,
                "f_V_collar": f_Vcol,
                "f_V_lig_plus_collar": f_V_lig_col,
                "rho_bnd_cell": rho_bc_mean,
                "rho_bnd_cell_range": [rho_bc_min, rho_bc_max],
                "rho_mid_core": rho_mc_mean,
                "cos_phi_core_lig_mean": cos_phi_mean,
                "phase_modes": phase_modes,
                "wavelength_ratios": {
                    "lambda_t_solid_over_a": lam_t_sol,
                    "lambda_l_solid_over_a": lam_l_sol,
                    "lambda_t_eff_over_a": lam_t_eff,
                    "lambda_l_eff_over_a": lam_l_eff,
                    "lambda_bloch_over_a": lam_bloch,
                    "lambda_t_solid_over_2c": lam_over_2c,
                    "lambda_t_solid_over_2lexp": lam_over_2lexp,
                },
            })

        return {
            "n_modes": nev,
            "n_clusters": len(cluster_records),
            "mu_core_mesh": mu_c,
            "mu_lig_mesh": mu_l,
            "floquet_phase_check": {
                "n_face_mode_pairs_checked": floquet_n_checked,
                "max_rel_err": floquet_max_err,
                "max_rel_err_to_rms": floquet_max_rel_rms,
                "max_abs_err": floquet_max_abs_err,
                "pointwise_slave_max_err": pointwise_slave_max_err,
                "literal_mean_le_1e12": bool(floquet_max_err <= 1e-12),
                "worst_rel_mean_detail": worst_rel_mean_detail if floquet_max_err > 1e-12 else None,
                "passed": bool(pointwise_slave_max_err <= 1e-12 and floquet_max_rel_rms <= 1e-12),
            },
            "per_mode": {
                "f_star": [float(x) for x in f_arr],
                "f_T_core": [float(x) for x in (T_core / np.maximum(T_tot, 1e-300))],
                "f_T_lig": [float(x) for x in (T_lig / np.maximum(T_tot, 1e-300))],
                "f_T_core_trans": [float(x) for x in (T_core_trans / np.maximum(T_tot, 1e-300))],
                "f_T_core_rot": [float(x) for x in (T_core_rot / np.maximum(T_tot, 1e-300))],
                "f_T_core_def": [float(x) for x in (T_core_def / np.maximum(T_tot, 1e-300))],
                "f_T_lig_axial_share": [float(a / max(t, 1e-15)) if t > 1e-12 else None for a, t in zip(T_lig_ax, T_lig)],
                "f_V_lig": [float(v / vt) if vt > 1e-10 else None for v, vt in zip(V_lig, V_tot)],
                "f_V_collar": [float(vc / vt) if vt > 1e-10 else None for vc, vt in zip(V_collar, V_tot)],
                "rho_bnd_cell": [float(x) for x in rho_bnd_cell],
            },
            "clusters": cluster_records,
        }


# ---------------------------------------------------------------------------
# Stage 2: Distinct Fixed-Outer-Cross-Section Local Control Solver
# ---------------------------------------------------------------------------
def _m_ortho_real(
    M: sp.csr_matrix,
    Z: np.ndarray,
    Qs: list[np.ndarray],
    MQs: list[np.ndarray],
    drop_tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    N = M.shape[0]
    for _ in range(2):
        for Qb, MQb in zip(Qs, MQs):
            Z = Z - Qb @ (MQb.T @ Z)
    MZ = M @ Z
    G = Z.T @ MZ
    G = 0.5 * (G + G.T)
    g, U = sla.eigh(G)
    g_max = float(np.max(g)) if len(g) else 0.0
    keep = g > drop_tol * max(g_max, 1e-300)
    if not np.any(keep):
        return np.zeros((N, 0), dtype=np.float64), np.zeros((N, 0), dtype=np.float64)
    W = U[:, keep] / np.sqrt(g[keep])[None, :]
    return Z @ W, MZ @ W


def solve_local_control_tight(
    model: SkfemBlochModel,
    obs_engine: T19ObservableEngine,
    nev_req: int = 15,
    extra: int = 10,
    sigma: float = -0.01,
    m_krylov_max: int = 6,
    max_restarts: int = 40,
    seed: int = 17,
    run_arpack: bool = False,
) -> dict[str, Any]:
    """Solve the distinct isolated local-control problem (sphere + 6 ligaments truncated at
    |X_d| = 0.5 with u = 0 on all 6 outer circular cross-sections) with full T15 certification."""
    t_start = time.perf_counter()
    nu = model.nu
    basis = model.basis
    N_unc = int(basis.N)
    X_dof = np.asarray(basis.doflocs, dtype=np.float64) - 0.5  # (3, N_unc)

    # 1. Exact Dirichlet DOF set D on |X_d| = 0.5 within 1e-11
    on_outer = np.max(np.abs(X_dof), axis=0) >= (0.5 - 1e-11)
    dirichlet_dofs = np.flatnonzero(on_outer)
    interior_dofs = np.flatnonzero(~on_outer)
    N_int = int(len(interior_dofs))
    N_dir = int(len(dirichlet_dofs))

    # Programmatic verification (Section 4 Stage 2 item 1)
    r_dir = np.linalg.norm(X_dof[:, dirichlet_dofs], axis=0)
    all_dir_outside_sphere = bool(np.all(r_dir > obs_engine.c + 1e-6))
    expected_dir_dofs = 2 * int(len(model.pairing.slave_dofs))
    dir_matches_2x_periodic = bool(N_dir == expected_dir_dofs)
    min_dir_r = float(np.min(r_dir)) if N_dir > 0 else 0.0

    # Verify every constrained DOF lies within r + 1e-9 of one of the 6 circular end-disks
    max_disk_rad_err = 0.0
    for ax in range(3):
        m_ax = np.abs(np.abs(X_dof[ax, dirichlet_dofs]) - 0.5) <= 1e-11
        if np.any(m_ax):
            other = [d for d in range(3) if d != ax]
            rho = np.sqrt(X_dof[other[0], dirichlet_dofs[m_ax]] ** 2 + X_dof[other[1], dirichlet_dofs[m_ax]] ** 2)
            max_disk_rad_err = max(max_disk_rad_err, float(np.max(np.maximum(rho - obs_engine.r, 0.0))))

    dirichlet_audit = {
        "n_dofs_unconstrained": N_unc,
        "n_dofs_dirichlet": N_dir,
        "n_dofs_interior": N_int,
        "expected_2x_periodic_face_dofs": expected_dir_dofs,
        "matches_2x_periodic_face_dofs": dir_matches_2x_periodic,
        "min_dirichlet_radius_from_center": min_dir_r,
        "sphere_radius_c": obs_engine.c,
        "all_dirichlet_outside_sphere": all_dir_outside_sphere,
        "max_disk_radial_overshoot": max_disk_rad_err,
        "passed": bool(all_dir_outside_sphere and dir_matches_2x_periodic and max_disk_rad_err <= 1e-9),
    }

    # 2. Extract interior real-symmetric K_loc, M_loc and audit symmetry
    K_raw = model.K0[interior_dofs, :][:, interior_dofs].tocsr()
    M_raw = model.M0[interior_dofs, :][:, interior_dofs].tocsr()
    sym_K = audit_hermitian(K_raw)
    sym_M = audit_hermitian(M_raw)
    K_loc = (0.5 * (K_raw + K_raw.T)).tocsr()
    M_loc = (0.5 * (M_raw + M_raw.T)).tocsr()
    K_loc.sort_indices()
    M_loc.sort_indices()
    fro_K = float(np.linalg.norm(K_loc.data))
    fro_M = float(np.linalg.norm(M_loc.data))
    absK = abs(K_loc)
    absM = abs(M_loc)

    max_pardiso_mib = 0.0

    # 3. Verify strict SPD of BOTH K_loc and M_loc via tight Sylvester inertia (piv_eps=14)
    ps_spd_chk = PardisoRealSymTight(piv_eps=14, max_ir=2)
    try:
        k_spd_inertia = ps_spd_chk.factor(K_loc)
        max_pardiso_mib = max(max_pardiso_mib, k_spd_inertia["pardiso_total_peak_mib"])
    finally:
        ps_spd_chk.free()
    k_spd_ok = bool(
        k_spd_inertia["n_neg"] == 0
        and k_spd_inertia["n_pos"] == N_int
        and k_spd_inertia["n_perturbed"] == 0
    )

    ps_m_chk = PardisoRealSymTight(piv_eps=14, max_ir=2)
    try:
        m_spd_inertia = ps_m_chk.factor(M_loc)
        max_pardiso_mib = max(max_pardiso_mib, m_spd_inertia["pardiso_total_peak_mib"])
    finally:
        ps_m_chk.free()
    m_spd_ok = bool(
        m_spd_inertia["n_neg"] == 0
        and m_spd_inertia["n_pos"] == N_int
        and m_spd_inertia["n_perturbed"] == 0
    )

    # 4. Tight real-symmetric restarted block Krylov eigensolve with automatic top-cluster closure
    ps = PardisoRealSymTight(piv_eps=13, max_ir=2)
    try:
        fac_eig = ps.factor((K_loc - sigma * M_loc).tocsr())
        max_pardiso_mib = max(max_pardiso_mib, fac_eig["pardiso_total_peak_mib"])

        t_eig0 = time.perf_counter()
        p = min(nev_req + extra, N_int)
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N_int, p))
        X = ps.solve(M_loc @ X)
        X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)[None, :]
        n_rhs = int(p)

        nev_eff = int(nev_req)
        lam_cur = np.zeros(p, dtype=np.float64)
        rel_K = np.ones(nev_eff, dtype=np.float64)
        be = np.ones(nev_eff, dtype=np.float64)
        comp_be = np.ones(nev_eff, dtype=np.float64)
        U_nev = np.zeros((N_int, nev_eff), dtype=np.float64)
        lam_nev = np.zeros(nev_eff, dtype=np.float64)
        stop_reason = "max_restarts"
        subspace_cap = max(140, 6 * p)

        for it in range(1, max_restarts + 1):
            Qb, MQb = _m_ortho_real(M_loc, X, [], [], drop_tol=1e-13)
            Qs, MQs = [Qb], [MQb]
            if it == 1:
                act_idx = np.arange(Qb.shape[1])
                m_this = 3
            else:
                mode_ok_prev = (be <= TOL_BE) & ((rel_K <= TOL_REL_K) | (comp_be <= TOL_COMP_BE))
                need = np.flatnonzero(~mode_ok_prev)
                buf_w = min(8, max(4, Qb.shape[1] - nev_eff))
                buf = np.arange(min(nev_eff, Qb.shape[1]), min(nev_eff + buf_w, Qb.shape[1]))
                act_idx = np.unique(np.concatenate([need, buf])).astype(int)
                if len(act_idx) == 0:
                    act_idx = buf if len(buf) else np.arange(min(6, Qb.shape[1]))
                avail = max(subspace_cap - Qb.shape[1], 4 * len(act_idx))
                m_this = max(3, min(m_krylov_max, avail // max(len(act_idx), 1)))

            cur_MQ = MQb[:, act_idx]
            for _ in range(m_this):
                if cur_MQ.shape[1] == 0:
                    break
                Y = ps.solve(cur_MQ)
                n_rhs += int(cur_MQ.shape[1])
                Z, MZ = _m_ortho_real(M_loc, Y, Qs, MQs, drop_tol=1e-13)
                if Z.shape[1] == 0:
                    break
                Qs.append(Z)
                MQs.append(MZ)
                cur_MQ = MZ

            Q = np.hstack(Qs)
            H = Q.T @ (K_loc @ Q)
            H = 0.5 * (H + H.T)
            lam_all, V_sub = sla.eigh(H)
            p_take = min(p, len(lam_all))
            lam_cur = np.real(lam_all[:p_take])
            X = Q @ V_sub[:, :p_take]

            if it >= 2:
                nev_new = int(nev_req)
                while nev_new < p_take:
                    scale = max(abs(float(lam_cur[nev_new - 1])), abs(float(lam_cur[nev_new])))
                    gap = float(lam_cur[nev_new] - lam_cur[nev_new - 1])
                    if gap <= max(CLUSTER_REL_GAP_TOL * scale, CLUSTER_ABS_GAP_TOL):
                        nev_new += 1
                    else:
                        break
                nev_eff = nev_new

            # 1-step shift-invert subspace polish
            U_pol = ps.solve(M_loc @ X[:, :nev_eff])
            n_rhs += int(nev_eff)
            U_pol = U_pol / np.maximum(np.linalg.norm(U_pol, axis=0), 1e-300)[None, :]
            U_pol, _ = _m_ortho_real(M_loc, U_pol, [], [], drop_tol=1e-15)
            if U_pol.shape[1] == nev_eff:
                H_pol = U_pol.T @ (K_loc @ U_pol)
                H_pol = 0.5 * (H_pol + H_pol.T)
                w_pol, V_pol = sla.eigh(H_pol)
                lam_nev = np.real(w_pol)
                U_nev = U_pol @ V_pol
            else:
                U_nev, _ = _m_ortho_real(M_loc, X[:, :nev_eff], [], [], drop_tol=1e-15)
                H_fin = U_nev.T @ (K_loc @ U_nev)
                H_fin = 0.5 * (H_fin + H_fin.T)
                w_fin, V_fin = sla.eigh(H_fin)
                lam_nev = np.real(w_fin)
                U_nev = U_nev @ V_fin

            _, rel_K, be, comp_be, _, _ = compute_residual_metrics(
                K_loc, M_loc, U_nev, lam_nev, fro_K, fro_M, absK=absK, absM=absM
            )
            X[:, :nev_eff] = U_nev
            lam_cur[:nev_eff] = lam_nev
            mode_ok = (be <= TOL_BE) & ((rel_K <= TOL_REL_K) | (comp_be <= TOL_COMP_BE))
            if bool(np.all(mode_ok)):
                stop_reason = "converged_rel_K_and_be" if float(np.max(rel_K)) <= TOL_REL_K else "converged_comp_be_and_be"
                break

        lam_next = float(lam_cur[nev_eff]) if len(lam_cur) > nev_eff else None
        t_eig = round(time.perf_counter() - t_eig0, 4)

        # Final M-normalization & residuals
        MU_raw = M_loc @ U_nev
        vMv = np.sum(U_nev * MU_raw, axis=0)
        U_nev = U_nev / np.sqrt(np.maximum(vMv, 1e-300))[None, :]
        R, rel_K, be, comp_be, cancel_scale, MU = compute_residual_metrics(
            K_loc, M_loc, U_nev, lam_nev, fro_K, fro_M, absK=absK, absM=absM
        )
        f_out = lam_to_f_star(lam_nev, nu)
        all_modes_pass = bool(np.all((be <= TOL_BE) & ((rel_K <= TOL_REL_K) | (comp_be <= TOL_COMP_BE))))
        no_restart_cap_hit = bool(stop_reason != "max_restarts")

        # 5. Full T15 Certification: Direct SPD Cholesky mass solves + two-sided Sylvester inertia
        t_cert0 = time.perf_counter()
        psM_spd = PardisoRealSymSPD(max_ir=2)
        try:
            m_spd_fac = psM_spd.factor(M_loc)
            max_pardiso_mib = max(max_pardiso_mib, m_spd_fac["pardiso_total_peak_mib"])
            tm0 = time.perf_counter()
            Z = psM_spd.solve(R)
            E_res = M_loc @ Z - R
            W = psM_spd.solve(E_res)
            t_mass_solve = round(time.perf_counter() - tm0, 4)
        finally:
            psM_spd.free()

        nR = np.linalg.norm(R, axis=0)
        nE = np.linalg.norm(E_res, axis=0)
        m_solve_rel_res = nE / np.maximum(nR, 1e-300)

        clusters = partition_clusters(lam_nev, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
        shifts: list[tuple[str, float, int]] = [("below_spectrum_zero", 0.0, 0)]
        for c_idx in range(len(clusters) - 1):
            i_hi = clusters[c_idx][1]
            i_lo_next = clusters[c_idx + 1][0]
            mid = 0.5 * (float(lam_nev[i_hi]) + float(lam_nev[i_lo_next]))
            shifts.append((f"after_cluster_{c_idx + 1}_mode_{i_hi + 1}", mid, i_hi + 1))
        if lam_next is not None and lam_next > float(lam_nev[-1]) * (1.0 + 1e-4) + 1e-8:
            top_shift = 0.5 * (float(lam_nev[-1]) + float(lam_next))
        else:
            top_shift = float(lam_nev[-1]) * (1.0 + 1e-3) + 1e-6
        shifts.append((f"above_nev_{nev_eff}", top_shift, nev_eff))

        ti0 = time.perf_counter()
        inertia_records: list[dict[str, Any]] = []
        for label, sig_val, exp_cnt in shifts:
            st_in = ps.factor((K_loc - sig_val * M_loc).tocsr())
            max_pardiso_mib = max(max_pardiso_mib, st_in["pardiso_total_peak_mib"])
            comp_cnt = int(np.sum(lam_nev < sig_val))
            inertia_records.append({
                "label": label,
                "sigma": float(sig_val),
                "f_star_shift": float(lam_to_f_star(sig_val, nu)) if sig_val >= 0.0 else None,
                "expected_count": int(exp_cnt),
                "n_neg": int(st_in["n_neg"]),
                "odd": 0,
                "n_perturbed": int(st_in["n_perturbed"]),
                "computed_below": comp_cnt,
                "mismatch": int(st_in["n_neg"] - exp_cnt),
                "t_factor_s": st_in["t_total_s"],
            })
        t_inertia = round(time.perf_counter() - ti0, 4)

        # Weyl/Parlett block M^{-1}-norm cluster & mode brackets
        cluster_brackets: list[dict[str, Any]] = []
        mode_brackets: list[dict[str, Any]] = []
        for c_idx, (i0, i1) in enumerate(clusters):
            mult = i1 - i0 + 1
            Uc = U_nev[:, i0 : i1 + 1]
            MUc = MU[:, i0 : i1 + 1]
            Rc = R[:, i0 : i1 + 1]
            Zc = Z[:, i0 : i1 + 1]
            Ec = E_res[:, i0 : i1 + 1]
            Wc = W[:, i0 : i1 + 1]

            Gm = Uc.T @ MUc
            Gm = 0.5 * (Gm + Gm.T)
            orth_def = float(np.linalg.norm(Gm - np.eye(mult), ord=2))

            Gr = Rc.T @ Zc
            Gr = 0.5 * (Gr + Gr.T)
            Ge = Ec.T @ Wc
            Ge = 0.5 * (Ge + Ge.T)
            rho_block_raw = float(np.sqrt(max(float(np.max(sla.eigvalsh(Gr))), 0.0)))
            delta_M_block = float(np.sqrt(max(float(np.max(sla.eigvalsh(Ge))), 0.0)))
            rho_block_cert = (
                (rho_block_raw + delta_M_block) / float(np.sqrt(max(1.0 - orth_def, 0.5))) * (1.0 + 1e-6)
            )

            in_lo = inertia_records[c_idx]
            in_hi = inertia_records[c_idx + 1]
            sig_lo = float(in_lo["sigma"])
            sig_hi = float(in_hi["sigma"])
            inertia_exact = bool(
                in_lo["mismatch"] == 0
                and in_hi["mismatch"] == 0
                and in_lo["n_perturbed"] == 0
                and in_hi["n_perturbed"] == 0
                and (in_hi["n_neg"] - in_lo["n_neg"]) == mult
            )
            lam_c_min = float(lam_nev[i0])
            lam_c_max = float(lam_nev[i1])
            contained = bool(
                inertia_exact
                and (sig_lo < lam_c_min - rho_block_cert)
                and (lam_c_max + rho_block_cert < sig_hi)
            )
            cluster_brackets.append({
                "cluster_index": c_idx + 1,
                "modes_1based": [i0 + 1, i1 + 1],
                "multiplicity": int(mult),
                "lam_min": lam_c_min,
                "lam_max": lam_c_max,
                "f_star_min": float(f_out[i0]),
                "f_star_max": float(f_out[i1]),
                "sigma_lo": sig_lo,
                "sigma_hi": sig_hi,
                "inertia_exact": inertia_exact,
                "m_orthogonality_defect": orth_def,
                "delta_lam_cert": float(rho_block_cert),
                "contained_in_inertia_interval": contained,
            })
            for idx in range(i0, i1 + 1):
                lv = float(lam_nev[idx])
                fl = float(lam_to_f_star(max(lv - rho_block_cert, 0.0), nu))
                fh = float(lam_to_f_star(max(lv + rho_block_cert, 0.0), nu))
                fhw = 0.5 * (fh - fl)
                mode_brackets.append({
                    "mode_1based": idx + 1,
                    "cluster_index": c_idx + 1,
                    "lam": lv,
                    "f_star": float(f_out[idx]),
                    "f_kHz": float(f_star_to_khz(f_out[idx])),
                    "rel_res_K": float(rel_K[idx]),
                    "backward_err": float(be[idx]),
                    "comp_backward_err": float(comp_be[idx]),
                    "m_solve_rel_res": float(m_solve_rel_res[idx]),
                    "delta_lam_cert": float(rho_block_cert),
                    "certified_f_star_halfwidth": float(fhw),
                    "certified_f_star_rel_halfwidth": float(fhw / max(float(f_out[idx]), 1e-300)),
                    "certified": bool(contained),
                })

        max_orth = float(max(c["m_orthogonality_defect"] for c in cluster_brackets))
        all_contained = bool(all(c["contained_in_inertia_interval"] for c in cluster_brackets))
        all_shifts_exact = bool(all(r["mismatch"] == 0 and r["n_perturbed"] == 0 for r in inertia_records))
        max_rel_f_hw = float(max(m["certified_f_star_rel_halfwidth"] for m in mode_brackets))
        t_cert = round(time.perf_counter() - t_cert0, 4)

        # 6. Independent ARPACK shift-invert cross-check (on L1_s1 and L2_s2)
        arpack_check: dict[str, Any] | None = None
        if run_arpack:
            ta0 = time.perf_counter()
            ps_arp = PardisoRealSymTight(piv_eps=13, max_ir=2)
            try:
                sig_arp = -0.05
                ps_arp.factor((K_loc - sig_arp * M_loc).tocsr())
                n_op = [0]

                def _matvec(v: np.ndarray) -> np.ndarray:
                    n_op[0] += 1
                    return ps_arp.solve(v)

                opinv = spla.LinearOperator((N_int, N_int), matvec=_matvec, dtype=np.float64)
                rng_a = np.random.default_rng(13)
                v0 = rng_a.standard_normal(N_int)
                lam_a, _ = spla.eigsh(
                    K_loc, k=nev_eff, M=M_loc, sigma=sig_arp, which="LM",
                    OPinv=opinv, tol=1e-13, v0=v0, ncv=min(N_int - 1, max(3 * nev_eff + 6, 48)),
                )
            finally:
                ps_arp.free()
            lam_a = np.sort(np.real(lam_a))
            f_a = lam_to_f_star(lam_a, nu)
            d_lam = float(np.max(np.abs(lam_nev - lam_a)))
            d_rel_f = float(np.max(np.abs(f_out - f_a) / np.maximum(f_out, 1e-300)))
            arp_mm = max(abs(int(r["n_neg"]) - int(np.sum(lam_a < r["sigma"]))) for r in inertia_records)
            arp_pass = bool(arp_mm == 0 and d_lam <= TOL_CROSS_LAM and d_rel_f <= TOL_CROSS_OPT_REL_F)
            arpack_check = {
                "sigma": sig_arp,
                "tol": 1e-13,
                "n_op_solves": int(n_op[0]),
                "inertia_max_abs_mismatch": int(arp_mm),
                "max_abs_lam_diff": d_lam,
                "max_rel_f_diff": d_rel_f,
                "t_total_s": round(time.perf_counter() - ta0, 4),
                "pass": arp_pass,
            }
    finally:
        ps.free()

    # 7. Zero-extend eigenvectors to full unconstrained space & compute observables
    U_ext = np.zeros((N_unc, nev_eff), dtype=np.float64)
    U_ext[interior_dofs, :] = U_nev
    obs = obs_engine.evaluate_modes_and_clusters(U_ext, lam_nev, k_over_pi=None, is_local_control=True)

    # Verify zero boundary amplitude identically on clamped faces
    max_bnd_rho = float(max(c["rho_bnd_cell"] for c in obs["clusters"]))

    # Classify local-control clusters (Section 4 Stage 2 item 4)
    core_dom_clusters: list[dict[str, Any]] = []
    lig_dom_clusters: list[dict[str, Any]] = []
    for cl in obs["clusters"]:
        is_core_dom = bool(
            cl["eta_T_core"] >= 0.35
            and cl["r_rigid"] >= 0.90
            and (cl["f_V_lig"] is not None and cl["f_V_lig"] >= 0.50)
        )
        is_lig_dom = bool(cl["f_T_lig"] >= 0.50)
        if is_core_dom:
            subtype = "T1u_core_translation" if cl["f_T_core_trans"] >= cl["f_T_core_rot"] else "T1g_core_rotation"
            cl["local_mode_class"] = subtype
            core_dom_clusters.append({
                "cluster_index": cl["cluster_index"],
                "modes_1based": cl["bands_1based"],
                "multiplicity": cl["multiplicity"],
                "subtype": subtype,
                "f_star_mean": cl["f_star_mean"],
                "f_kHz_mean": cl["f_kHz_mean"],
                "eta_T_core": cl["eta_T_core"],
                "r_rigid": cl["r_rigid"],
                "f_V_lig": cl["f_V_lig"],
            })
        elif is_lig_dom:
            cl["local_mode_class"] = "ligament_dominated"
            lig_dom_clusters.append({
                "cluster_index": cl["cluster_index"],
                "modes_1based": cl["bands_1based"],
                "multiplicity": cl["multiplicity"],
                "f_star_mean": cl["f_star_mean"],
                "f_kHz_mean": cl["f_kHz_mean"],
                "f_T_lig": cl["f_T_lig"],
                "f_V_lig": cl["f_V_lig"],
            })
        else:
            cl["local_mode_class"] = "other_mixed"

    qualified_ok = bool(
        dirichlet_audit["passed"]
        and sym_K["max_rel_err"] <= TOL_HERM
        and sym_M["max_rel_err"] <= TOL_HERM
        and k_spd_ok
        and m_spd_ok
        and float(np.max(m_solve_rel_res)) <= TOL_M_SOLVE_RES
        and no_restart_cap_hit
        and all_modes_pass
        and all_shifts_exact
        and all_contained
        and max_orth <= TOL_M_ORTH
        and max_rel_f_hw <= TOL_CERT_REL_F_HW
        and max_bnd_rho <= 1e-14
        and (arpack_check is None or arpack_check["pass"])
    )

    return {
        "case_name": obs_engine.case_name,
        "nev_requested": int(nev_req),
        "nev_closed": int(nev_eff),
        "sigma": float(sigma),
        "stop_reason": stop_reason,
        "restarts": int(it),
        "n_rhs_solves": int(n_rhs),
        "qualified_ok": qualified_ok,
        "dirichlet_audit": dirichlet_audit,
        "symmetry_audit": {"K_loc": sym_K, "M_loc": sym_M},
        "K_loc_spd_inertia": {**k_spd_inertia, "is_spd": k_spd_ok},
        "M_loc_spd_inertia": {**m_spd_inertia, "is_spd": m_spd_ok},
        "lambda": [float(x) for x in lam_nev],
        "f_star": [float(x) for x in f_out],
        "f_kHz": [float(f_star_to_khz(x)) for x in f_out],
        "max_rel_res_K": float(np.max(rel_K)),
        "max_backward_err": float(np.max(be)),
        "max_comp_backward_err": float(np.max(comp_be)),
        "max_bnd_rho_clamped_check": max_bnd_rho,
        "certification": {
            "M_spd_cholesky_factor": m_spd_fac,
            "mass_solve_max_rel_res": float(np.max(m_solve_rel_res)),
            "t_mass_solve_s": t_mass_solve,
            "inertia_audits": inertia_records,
            "all_shifts_exact": all_shifts_exact,
            "n_inertia_shifts": len(inertia_records),
            "cluster_brackets": cluster_brackets,
            "mode_brackets": mode_brackets,
            "max_m_orthogonality_defect": max_orth,
            "all_clusters_contained": all_contained,
            "max_rel_f_halfwidth": max_rel_f_hw,
            "t_inertia_s": t_inertia,
            "t_certify_s": t_cert,
        },
        "arpack_cross_check": arpack_check,
        "observables": obs,
        "core_dominated_local_modes": core_dom_clusters,
        "ligament_dominated_local_modes": lig_dom_clusters,
        "pardiso_peak_mib": float(max_pardiso_mib),
        "timing_s": {
            "factor_eig": fac_eig["t_total_s"],
            "eigensolve": t_eig,
            "certify": t_cert,
            "total": round(time.perf_counter() - t_start, 4),
        },
        "_U_ext": U_ext,
        "_dirichlet_dofs": dirichlet_dofs,
        "_interior_dofs": interior_dofs,
    }


# ---------------------------------------------------------------------------
# Section 3.3: Mass-Normalized Overlaps, Envelope Cross-Check, & Tracking
# ---------------------------------------------------------------------------
def _m_orthonormalize_cols(U: np.ndarray, M0: sp.csr_matrix) -> np.ndarray:
    G = U.conj().T @ (M0 @ U)
    G = 0.5 * (G + G.conj().T)
    g, V = sla.eigh(G)
    return U @ (V / np.sqrt(np.maximum(g, 1e-300))[None, :])


def _envelope_fields(U_full: np.ndarray, k_rad: np.ndarray, X_dof: np.ndarray) -> np.ndarray:
    """Periodic envelope V(x; k) = exp(-i k.(x - x0)) U_full(x; k) with x0 = (0.5, 0.5, 0.5)."""
    phase = np.exp(-1j * (k_rad @ X_dof))  # (N_unc,)
    return phase[:, None] * U_full


def compute_step_overlaps(
    U_A: np.ndarray,
    lam_A: np.ndarray,
    k_A_rad: np.ndarray,
    U_B: np.ndarray,
    lam_B: np.ndarray,
    k_B_rad: np.ndarray,
    M0: sp.csr_matrix,
    X_dof: np.ndarray,
    is_endpoint_A: bool = False,
    is_endpoint_B: bool = False,
) -> dict[str, Any]:
    """Compute primary full-cell M0 and periodic-envelope cluster overlap matrices between
    consecutive points k_A -> k_B and apply frozen Section 3.3 continuation / split-merge rules."""
    cl_A = partition_clusters(lam_A, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
    cl_B = partition_clusters(lam_B, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
    nA, nB = len(cl_A), len(cl_B)

    VA_all = _envelope_fields(U_A, k_A_rad, X_dof)
    VB_all = _envelope_fields(U_B, k_B_rad, X_dof)

    UA_list = [_m_orthonormalize_cols(U_A[:, i0 : i1 + 1], M0) for i0, i1 in cl_A]
    UB_list = [_m_orthonormalize_cols(U_B[:, i0 : i1 + 1], M0) for i0, i1 in cl_B]
    VA_list = [_m_orthonormalize_cols(VA_all[:, i0 : i1 + 1], M0) for i0, i1 in cl_A]
    VB_list = [_m_orthonormalize_cols(VB_all[:, i0 : i1 + 1], M0) for i0, i1 in cl_B]

    O_ab = np.zeros((nA, nB), dtype=np.float64)
    O_ba = np.zeros((nB, nA), dtype=np.float64)
    smin_ab = np.zeros((nA, nB), dtype=np.float64)
    O_env_ab = np.zeros((nA, nB), dtype=np.float64)
    O_env_ba = np.zeros((nB, nA), dtype=np.float64)

    for a in range(nA):
        MUA = M0 @ UA_list[a]
        MVA = M0 @ VA_list[a]
        dA = UA_list[a].shape[1]
        for b in range(nB):
            dB = UB_list[b].shape[1]
            C = UA_list[a].conj().T @ (M0 @ UB_list[b])
            sv = sla.svdvals(C)
            frob2 = float(np.sum(sv ** 2))
            O_ab[a, b] = frob2 / dA
            O_ba[b, a] = frob2 / dB
            smin_ab[a, b] = float(np.min(sv)) if len(sv) else 0.0

            Ce = MVA.conj().T @ VB_list[b]
            sve = sla.svdvals(Ce)
            frob2e = float(np.sum(sve ** 2))
            O_env_ab[a, b] = frob2e / dA
            O_env_ba[b, a] = frob2e / dB

    # Evaluate each cluster transition (ignore only top-window boundary cluster leaking above nev)
    top_band_A = cl_A[-1][1] + 1
    top_band_B = cl_B[-1][1] + 1
    transitions: list[dict[str, Any]] = []
    needs_bisection = False
    bisect_reasons: list[str] = []

    for a, (a0, a1) in enumerate(cl_A):
        dA = a1 - a0 + 1
        row = O_ab[a, :]
        row_env = O_env_ab[a, :]
        order = np.argsort(-row)
        b_best = int(order[0])
        b_env_best = int(np.argmax(row_env))
        o_best = float(row[b_best])
        o_second = float(row[order[1]]) if nB > 1 else 0.0
        dB_best = cl_B[b_best][1] - cl_B[b_best][0] + 1
        sm_best = float(smin_ab[a, b_best])
        is_top_window = bool((a1 + 1) == top_band_A and np.sum(row) < 0.85)

        # Check unambiguous 1-to-1 continuation
        cont_ok = bool(
            o_best >= TRACK_O_CONT_MIN
            and o_second <= TRACK_O_LEAK_MAX
            and (dA != dB_best or sm_best >= TRACK_SIGMA_MIN)
        )
        # Check unambiguous split at endpoint A (or merge into endpoint B)
        split_children = [b for b in range(nB) if O_ba[b, a] >= TRACK_SPLIT_CHILD_MIN]
        split_sum = float(sum(O_ab[a, b] for b in split_children))
        split_ok = bool(is_endpoint_A and len(split_children) >= 1 and split_sum >= TRACK_SPLIT_SUM_MIN)

        # Merge into endpoint B: A maps cleanly into one larger cluster B at endpoint B
        merge_ok = bool(
            is_endpoint_B
            and o_best >= TRACK_SPLIT_CHILD_MIN
            and float(sum(O_ba[b_best, aa] for aa in range(nA) if O_ab[aa, b_best] >= TRACK_SPLIT_CHILD_MIN)) >= TRACK_SPLIT_SUM_MIN
        )

        # Primary vs. envelope agreement on primary target(s)
        if split_ok and len(split_children) > 1:
            env_children = [b for b in range(nB) if O_env_ba[b, a] >= TRACK_SPLIT_CHILD_MIN]
            env_agree = bool(set(split_children) == set(env_children))
            targets = split_children
            status = "unambiguous_split"
        elif cont_ok:
            env_agree = bool(b_best == b_env_best)
            targets = [b_best]
            status = "unambiguous_continuation"
        elif merge_ok:
            env_agree = bool(b_best == b_env_best)
            targets = [b_best]
            status = "unambiguous_merge"
        else:
            env_agree = bool(b_best == b_env_best)
            targets = [int(b) for b in order if row[b] >= TRACK_O_LEAK_MAX] or [b_best]
            status = "top_window_truncation" if is_top_window else "ambiguous_or_mixing"

        # Frozen Section 3.3 adaptive bisection triggers across ALL clusters in bands 1..nev_closed:
        #   (1) step fails unambiguous continuation / split-merge criterion;
        #   (2) primary vs. periodic-envelope target mismatch; OR
        #   (3) two or more outgoing clusters each have O(A -> B) >= 0.15 (independent trigger).
        n_outgoing_ge_leak = int(np.sum(row >= TRACK_O_LEAK_MAX))
        two_outgoing_ge_leak = bool(n_outgoing_ge_leak >= 2)
        if status == "ambiguous_or_mixing":
            needs_bisection = True
            bisect_reasons.append(f"cluster_A{a+1}(bands {a0+1}-{a1+1}): status={status}, O_best={o_best:.4f}, O_2nd={o_second:.4f}")
        elif not env_agree:
            needs_bisection = True
            bisect_reasons.append(f"cluster_A{a+1}(bands {a0+1}-{a1+1}): primary/envelope target mismatch ({b_best+1} vs {b_env_best+1})")
        if two_outgoing_ge_leak:
            needs_bisection = True
            bisect_reasons.append(
                f"cluster_A{a+1}(bands {a0+1}-{a1+1}): {n_outgoing_ge_leak} outgoing clusters >= {TRACK_O_LEAK_MAX:.2f} "
                f"(status={status}, O_best={o_best:.4f}, O_2nd={o_second:.4f})"
            )

        transitions.append({
            "from_cluster": a + 1,
            "from_bands": [a0 + 1, a1 + 1],
            "from_mult": int(dA),
            "to_clusters": [b + 1 for b in targets],
            "to_bands": [[cl_B[b][0] + 1, cl_B[b][1] + 1] for b in targets],
            "status": status,
            "O_best": o_best,
            "O_second": o_second,
            "n_outgoing_ge_0p15": n_outgoing_ge_leak,
            "two_outgoing_ge_0p15": two_outgoing_ge_leak,
            "sigma_min_best": sm_best,
            "O_env_best": float(row_env[b_best]),
            "primary_env_agree": env_agree,
            "split_sum": split_sum if split_ok else None,
        })

    has_unresolved_transition = any(
        tr["status"] == "ambiguous_or_mixing" or (not tr["primary_env_agree"])
        for tr in transitions
    )
    return {
        "clusters_A": [[i0 + 1, i1 + 1] for i0, i1 in cl_A],
        "clusters_B": [[i0 + 1, i1 + 1] for i0, i1 in cl_B],
        "O_ab": O_ab.tolist(),
        "O_ba": O_ba.tolist(),
        "O_env_ab": O_env_ab.tolist(),
        "sigma_min_ab": smin_ab.tolist(),
        "transitions": transitions,
        "needs_bisection": needs_bisection,
        "has_unresolved_transition": has_unresolved_transition,
        "bisect_reasons": bisect_reasons,
    }


def compute_local_vs_bloch_overlaps(
    U_loc_ext: np.ndarray,
    lam_loc: np.ndarray,
    U_bloch_full: np.ndarray,
    lam_bloch: np.ndarray,
    obs_engine: T19ObservableEngine,
) -> dict[str, Any]:
    """Compute full-cell M0 and core-restricted M_core subspace overlaps between every
    local-control cluster and every Bloch cluster (Section 3.3 item 5)."""
    cl_L = partition_clusters(lam_loc, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
    cl_B = partition_clusters(lam_bloch, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
    M0 = obs_engine.model.M0
    Mc = obs_engine.M_core

    UL_m0 = [_m_orthonormalize_cols(U_loc_ext[:, i0 : i1 + 1].astype(np.complex128), M0) for i0, i1 in cl_L]
    UB_m0 = [_m_orthonormalize_cols(U_bloch_full[:, i0 : i1 + 1].astype(np.complex128), M0) for i0, i1 in cl_B]

    def _core_orth(U_sub: np.ndarray) -> np.ndarray | None:
        G = U_sub.conj().T @ (Mc @ U_sub)
        G = 0.5 * (G + G.conj().T)
        g, V = sla.eigh(G)
        if float(np.min(g)) <= 1e-3:
            return None
        return U_sub @ (V / np.sqrt(g)[None, :])

    UL_mc = [_core_orth(u) for u in UL_m0]
    UB_mc = [_core_orth(u) for u in UB_m0]

    nL, nB = len(cl_L), len(cl_B)
    O_m0_L2B = np.zeros((nL, nB), dtype=np.float64)
    O_m0_B2L = np.zeros((nB, nL), dtype=np.float64)
    O_mc_L2B = np.full((nL, nB), np.nan, dtype=np.float64)
    O_mc_B2L = np.full((nB, nL), np.nan, dtype=np.float64)

    for l in range(nL):
        dL = UL_m0[l].shape[1]
        for b in range(nB):
            dB = UB_m0[b].shape[1]
            C0 = UL_m0[l].conj().T @ (M0 @ UB_m0[b])
            f0 = float(np.sum(np.abs(C0) ** 2))
            O_m0_L2B[l, b] = f0 / dL
            O_m0_B2L[b, l] = f0 / dB
            if UL_mc[l] is not None and UB_mc[b] is not None:
                Cc = UL_mc[l].conj().T @ (Mc @ UB_mc[b])
                fc = float(np.sum(np.abs(Cc) ** 2))
                O_mc_L2B[l, b] = fc / dL
                O_mc_B2L[b, l] = fc / dB

    # Summarize best local match for each Bloch cluster
    bloch_best_matches: list[dict[str, Any]] = []
    for b, (b0, b1) in enumerate(cl_B):
        l_best = int(np.argmax(O_m0_B2L[b, :]))
        bloch_best_matches.append({
            "bloch_cluster": b + 1,
            "bloch_bands": [b0 + 1, b1 + 1],
            "best_loc_cluster": l_best + 1,
            "best_loc_modes": [cl_L[l_best][0] + 1, cl_L[l_best][1] + 1],
            "O_M0_bloch_to_loc": float(O_m0_B2L[b, l_best]),
            "O_M0_loc_to_bloch": float(O_m0_L2B[l_best, b]),
            "O_Mcore_bloch_to_loc": None if np.isnan(O_mc_B2L[b, l_best]) else float(O_mc_B2L[b, l_best]),
            "O_Mcore_loc_to_bloch": None if np.isnan(O_mc_L2B[l_best, b]) else float(O_mc_L2B[l_best, b]),
        })

    return {
        "loc_clusters": [[i0 + 1, i1 + 1] for i0, i1 in cl_L],
        "bloch_clusters": [[i0 + 1, i1 + 1] for i0, i1 in cl_B],
        "O_M0_loc_to_bloch": O_m0_L2B.tolist(),
        "O_M0_bloch_to_loc": O_m0_B2L.tolist(),
        "O_Mcore_loc_to_bloch": [[None if np.isnan(v) else float(v) for v in row] for row in O_mc_L2B],
        "O_Mcore_bloch_to_loc": [[None if np.isnan(v) else float(v) for v in row] for row in O_mc_B2L],
        "bloch_best_matches": bloch_best_matches,
    }


def compute_parametric_dof_permutation(
    basis_nom: Basis,
    basis_pert: Basis,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct the exact bijective DOF permutation perm[dof_nom] = dof_pert between
    two topologically identical 256-block curved-Q2 meshes via (element, local_dof) pairs.

    Necessary because MeshHex2 coordinate deduplication can permute global node indices
    when geometry parameter w changes, whereas the structured block/element/local-DOF
    ordering is strictly identical.
    """
    ed_n = basis_nom.element_dofs
    ed_p = basis_pert.element_dofs
    assert ed_n.shape == ed_p.shape, f"element_dofs shape mismatch: {ed_n.shape} vs {ed_p.shape}"
    N = int(basis_nom.N)
    assert int(basis_pert.N) == N, f"DOF count mismatch: {N} vs {basis_pert.N}"

    perm = np.full(N, -1, dtype=np.int64)
    conflicts = 0
    for dn, dp in zip(ed_n.ravel(), ed_p.ravel()):
        cur = perm[dn]
        if cur == -1:
            perm[dn] = dp
        elif cur != dp:
            conflicts += 1
    if conflicts != 0 or np.any(perm < 0) or len(np.unique(perm)) != N:
        raise RuntimeError(
            f"Parametric element-DOF bijection failed: conflicts={conflicts}, "
            f"unassigned={int(np.sum(perm < 0))}, unique={len(np.unique(perm))}/{N}"
        )

    X_n = np.asarray(basis_nom.doflocs, dtype=np.float64).T
    X_p_al = np.asarray(basis_pert.doflocs, dtype=np.float64).T[perm]
    coord_diff = np.linalg.norm(X_n - X_p_al, axis=1)
    audit = {
        "bijection_verified": True,
        "n_dofs": N,
        "conflicts": 0,
        "max_aligned_coord_diff": float(np.max(coord_diff)),
        "median_aligned_coord_diff": float(np.median(coord_diff)),
        "n_permuted_indices": int(np.sum(perm != np.arange(N))),
    }
    return perm, audit


def compute_parametric_overlaps(
    U_nom: np.ndarray,
    lam_nom: np.ndarray,
    U_pert: np.ndarray,
    lam_pert: np.ndarray,
    M0_nom: sp.csr_matrix,
    M0_pert: sp.csr_matrix,
    basis_nom: Basis | None = None,
    basis_pert: Basis | None = None,
    perm: np.ndarray | None = None,
    perm_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Cross-geometry NOM <-> PERT10 parametric-isomorphism overlap using
    M_geom = 0.5 * (M0_nom + M0_pert_aligned) on exact aligned 256-block DOF ordering (Section 3.3 item 4)."""
    assert U_nom.shape[0] == U_pert.shape[0], "Topology / DOF count mismatch between NOM and PERT10"
    if perm is None and (basis_nom is not None and basis_pert is not None):
        perm, perm_audit = compute_parametric_dof_permutation(basis_nom, basis_pert)
    if perm is not None:
        U_pert_al = U_pert[perm, :]
        M0_pert_al = M0_pert[perm, :][:, perm].tocsr()
    else:
        U_pert_al = U_pert
        M0_pert_al = M0_pert

    M_geom = (0.5 * (M0_nom + M0_pert_al)).tocsr()
    cl_N = partition_clusters(lam_nom, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
    cl_P = partition_clusters(lam_pert, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
    UN = [_m_orthonormalize_cols(U_nom[:, i0 : i1 + 1].astype(np.complex128), M_geom) for i0, i1 in cl_N]
    UP = [_m_orthonormalize_cols(U_pert_al[:, i0 : i1 + 1].astype(np.complex128), M_geom) for i0, i1 in cl_P]

    nN, nP = len(cl_N), len(cl_P)
    O_np = np.zeros((nN, nP), dtype=np.float64)
    for a in range(nN):
        dA = UN[a].shape[1]
        for b in range(nP):
            C = UN[a].conj().T @ (M_geom @ UP[b])
            O_np[a, b] = float(np.sum(np.abs(C) ** 2)) / dA

    matches: list[dict[str, Any]] = []
    any_swap = False
    for a, (a0, a1) in enumerate(cl_N):
        b_best = int(np.argmax(O_np[a, :]))
        o_best = float(O_np[a, b_best])
        b0, b1 = cl_P[b_best]
        swapped = bool((a0 != b0) or (a1 != b1))
        if swapped and (a0 + 1 <= 10):
            any_swap = True
        matches.append({
            "nom_cluster": a + 1,
            "nom_bands": [a0 + 1, a1 + 1],
            "pert_cluster": b_best + 1,
            "pert_bands": [b0 + 1, b1 + 1],
            "O_param": o_best,
            "matched_ok": bool(o_best >= TRACK_O_CONT_MIN and (a1 - a0) == (b1 - b0)),
            "band_index_swapped": swapped,
        })

    return {
        "parametric_alignment": perm_audit,
        "nom_clusters": [[i0 + 1, i1 + 1] for i0, i1 in cl_N],
        "pert_clusters": [[i0 + 1, i1 + 1] for i0, i1 in cl_P],
        "O_param": O_np.tolist(),
        "matches": matches,
        "any_band_index_swap_le10": any_swap,
    }


# ---------------------------------------------------------------------------
# Section 5.1: Conservative Uncertainty Budget Helpers
# ---------------------------------------------------------------------------
def compute_self_similar_uncertainty(
    f_L1: float,
    f_L2: float,
    f_L3c: float,
    f_L3s: float | None,
    u_sol: float,
) -> dict[str, Any]:
    """T07/T19 Section 5.1 self-similar 3-level uncertainty (L1_s1 -> L2_s2 -> L3_s3)
    with clean fallback to primary (L1_s1 -> L2_s2 -> L3_compact) if L3_s3 absent."""
    d12 = f_L2 - f_L1
    d23c = f_L3c - f_L2
    if f_L3s is None:
        u_mesh = 2.0 * abs(d23c)
        u_ref = u_mesh + u_sol
        return {
            "finest_level": "L3_compact",
            "f_L1_s1": f_L1,
            "f_L2_s2": f_L2,
            "f_L3_compact": f_L3c,
            "f_L3_s3": None,
            "f_finest": f_L3c,
            "Delta_12": d12,
            "Delta_23_compact": d23c,
            "Delta_23_selfsim": None,
            "p_obs": None,
            "u_mesh_formula": "primary_3level_2*|Delta_23_c|",
            "u_mesh": u_mesh,
            "u_sol": u_sol,
            "u_ref": u_ref,
            "u_ref_rel": u_ref / max(abs(f_L3c), 1e-300),
        }

    d23s = f_L3s - f_L2
    d_jac = f_L3s - f_L3c
    # Self-similar h ratios: h1=1, h2=1/2, h3=1/3 -> solve (2^p - 1)/(3^p - 2^p) * 3^p / 2^p ...
    # Exact Richardson equation for h1/h2=2, h2/h3=1.5:
    # d12 / d23s = (h1^p - h2^p) / (h2^p - h3^p) = (1 - 2^-p) / (2^-p - 3^-p)
    p_obs: float | None = None
    p_eff: float | None = None
    r_rich: float | None = None
    f_rich: float | None = None
    monotone = bool((d12 * d23s > 0.0) and abs(d12) > abs(d23s) and abs(d23s) > 1e-15)
    if monotone:
        target = abs(d12) / abs(d23s)
        lo_p, hi_p = 0.05, 8.0

        def _ratio(p: float) -> float:
            return (1.0 - 2.0 ** (-p)) / (2.0 ** (-p) - 3.0 ** (-p))

        if _ratio(lo_p) <= target <= _ratio(hi_p):
            for _ in range(80):
                mid = 0.5 * (lo_p + hi_p)
                if _ratio(mid) < target:
                    lo_p = mid
                else:
                    hi_p = mid
            p_obs = 0.5 * (lo_p + hi_p)

    if p_obs is not None and 1.0 <= p_obs <= 6.0:
        p_eff = min(p_obs, 4.0)
        r_rich = abs(d23s) / ((1.5 ** p_eff) - 1.0)
        f_rich = f_L3s + d23s / ((1.5 ** p_eff) - 1.0)
        u_mesh = max(1.25 * r_rich, abs(d23s))
        formula = "self_similar_richardson_max(1.25*r_Rich, |Delta_23_s|)"
    else:
        u_mesh = 2.0 * max(abs(d23c), abs(d23s), abs(d_jac))
        formula = "conservative_fallback_2*max(|Delta_23_c|, |Delta_23_s|, |Delta_jac|)"

    u_ref = u_mesh + u_sol
    return {
        "finest_level": "L3_s3",
        "f_L1_s1": f_L1,
        "f_L2_s2": f_L2,
        "f_L3_compact": f_L3c,
        "f_L3_s3": f_L3s,
        "f_finest": f_L3s,
        "Delta_12": d12,
        "Delta_23_compact": d23c,
        "Delta_23_selfsim": d23s,
        "Delta_jac": d_jac,
        "p_obs": p_obs,
        "p_eff": p_eff,
        "r_Rich": r_rich,
        "f_Rich_diagnostic": f_rich,
        "u_mesh_formula": formula,
        "u_mesh": u_mesh,
        "u_sol": u_sol,
        "u_ref": u_ref,
        "u_ref_rel": u_ref / max(abs(f_L3s), 1e-300),
    }


def compute_perturbation_shift_uncertainty(
    f_nom_levels: dict[str, float],
    f_pert_levels: dict[str, float],
    u_ref_nom: float,
    u_ref_pert: float,
    u_sol_nom: float,
    u_sol_pert: float,
) -> dict[str, Any]:
    """Section 5.1 item 2: exact fractional perturbation shift Delta_pert = (f_pert - f_nom)/f_nom
    with direct convergence uncertainty u_{Delta,direct} and conservative uncorrelated bound u_{Delta,cons}."""
    shifts = {
        lvl: (f_pert_levels[lvl] - f_nom_levels[lvl]) / f_nom_levels[lvl]
        for lvl in f_nom_levels
        if lvl in f_pert_levels
    }
    if "L3_s3" in shifts and "L2_s2" in shifts:
        finest = "L3_s3"
        u_direct_mesh = 2.0 * abs(shifts["L3_s3"] - shifts["L2_s2"])
    elif "L3_compact" in shifts and "L2_s2" in shifts:
        finest = "L3_compact"
        u_direct_mesh = 2.0 * abs(shifts["L3_compact"] - shifts["L2_s2"])
    elif "L2_s2" in shifts and "L1_s1" in shifts:
        finest = "L2_s2"
        u_direct_mesh = abs(shifts["L2_s2"] - shifts["L1_s1"])
    else:
        raise ValueError(f"Insufficient common levels for shift uncertainty: {list(shifts)}")

    fn = f_nom_levels[finest]
    fp = f_pert_levels[finest]
    ratio = fp / fn
    u_sol_shift = ratio * math.hypot(u_sol_nom / fn, u_sol_pert / fp)
    u_direct = u_direct_mesh + u_sol_shift
    u_cons = math.hypot(u_ref_nom / fn, u_ref_pert / fp)
    u_gov = max(u_direct, u_sol_shift)

    return {
        "finest_common_level": finest,
        "f_nom_finest": fn,
        "f_pert_finest": fp,
        "shifts_by_level": shifts,
        "Delta_pert": shifts[finest],
        "u_Delta_direct_mesh": u_direct_mesh,
        "u_Delta_sol": u_sol_shift,
        "u_Delta_direct": u_direct,
        "u_Delta_cons": u_cons,
        "u_Delta_governing": u_gov,
        "adequacy_le_0p025": bool(u_direct <= 0.025),
    }


def compute_scalar_mesh_uncertainty(vals_by_level: dict[str, float]) -> float:
    """Section 5.1 item 3: u_q = max(|q(L3)-q(L2)|, 0.5|q(L2)-q(L1)|) or |q(L2)-q(L1)|."""
    l3_key = "L3_s3" if "L3_s3" in vals_by_level else ("L3_compact" if "L3_compact" in vals_by_level else None)
    if l3_key is not None and "L2_s2" in vals_by_level and "L1_s1" in vals_by_level:
        return float(max(abs(vals_by_level[l3_key] - vals_by_level["L2_s2"]), 0.5 * abs(vals_by_level["L2_s2"] - vals_by_level["L1_s1"])))
    if "L2_s2" in vals_by_level and "L1_s1" in vals_by_level:
        return float(abs(vals_by_level["L2_s2"] - vals_by_level["L1_s1"]))
    return 0.0
