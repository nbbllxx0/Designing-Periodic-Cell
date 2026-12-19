"""Core numerical engine for Task T07: Independent Exact-Geometry Curved PA12 Reference.

Follows tasks/T07/ANALYSIS_PLAN.md strictly:
  - Uses T16's analytic curved Q2 MeshHex2 generator (no shared voxels, no STL).
  - Uses T15's tight MKL PARDISO (mtype=-2 piv_eps=13/14, mtype=2 SPD Cholesky),
    explicit per-mode stopping criterion (zero hidden stagnation exits), automatic
    top-cluster closure, two-sided Sylvester inertia counts + archived claim inertia
    checks, and Weyl/Parlett block M^{-1}-norm certified inclusion brackets.
  - Computes exact curved-Q2 element/quadrature-integrated sphere-core vs. x/y/z
    ligament kinetic and strain energy decompositions and rigid-core translation /
    rotation kinetic-energy fractions for downstream T19 handoff.
  - Saves atomic per-(level, k_id) JSON checkpoints and .npz modal fields.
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

T07_DIR = Path(__file__).resolve().parent
WORK_DIR = T07_DIR.parent.parent
T01_DIR = T07_DIR.parent / "T01"
T15_DIR = T07_DIR.parent / "T15"
T16_DIR = T07_DIR.parent / "T16"

for _p in (str(T01_DIR), str(T15_DIR), str(T16_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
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
    shear_wave_speed,
)
from t15_solvers import (
    PardisoHermitian2NSPD,
    PardisoHermitian2NTight,
    arpack_shift_invert,
    audit_hermitian,
    block_krylov_tight,
    compute_residual_metrics,
    m_orthonormalize,
    partition_clusters,
    skfem_rigid_translation_basis,
)

# ---------------------------------------------------------------------------
# Frozen Constants & Archived Baselines (from ANALYSIS_PLAN.md Section 2.2)
# ---------------------------------------------------------------------------
PA12_MATERIAL = {
    "name": "PA12",
    "E_Pa": 1.70e9,
    "nu": 0.39,
    "rho_kg_m3": 1010.0,
    "a_m": 0.010,  # 10 mm cell
}
PA12_CT_PHYS_M_S = math.sqrt(
    PA12_MATERIAL["E_Pa"] / (2.0 * (1.0 + PA12_MATERIAL["nu"])) / PA12_MATERIAL["rho_kg_m3"]
)
PA12_KHZ_PER_FSTAR = (PA12_CT_PHYS_M_S / PA12_MATERIAL["a_m"]) / 1000.0

ARCHIVED_CLAIM = {
    "below_band": 6,
    "f_lo": 0.44980747515562963,
    "f_hi": 0.5397689701867555,
    "f_lo_kHz": 35.0,
    "f_hi_kHz": 42.0,
}

ARCHIVED_BASELINES = {
    "v6_raw_edges": {
        "20": [0.20644487270419767, 0.9364646519194163],
        "30": [0.20717566917757396, 0.9346038519247432],
        "40": [0.2003748864472592, 0.9005244315136315],
    },
    "v6_original_safe_interval": [0.21222000998228135, 0.8499623573242151],
    "v6_released_safe_interval": [0.21222000998228135, None],
    "v15_raw_edges": {
        "30": [0.20717566917757396, 0.9346038519247432],
        "40": [0.2003748864472592, 0.9005244315136315],
        "60": [0.19893690771844072, 0.8902415600888972],
    },
    "v15_finer_safe_interval": [0.20717566917757396, 0.865562668669535],
    "adversarial_ks_over_pi": [
        [0.9929, 0.0054, 0.0054],
        [0.8344, 0.0, 0.0],
        [0.8427, 0.0347, 0.0238],
        [0.9879, 0.0027, 0.0027],
        [0.9879, 0.0027, 0.0027],
        [0.4844, 0.0, 0.0],
    ],
}

MESH_LEVELS: dict[str, tuple[int, int, int, int, int]] = {
    "L1_s1": (1, 1, 1, 1, 2),
    "L2_s2": (2, 2, 2, 2, 4),
    "L3_compact": (3, 2, 3, 2, 5),
    "L3_s3": (3, 3, 3, 3, 6),
}

# Hard resource caps from ANALYSIS_PLAN.md Section 6.2
HOST_RAM_CAP_MIB = 36537.6
TOTAL_WALL_CAP_S = 50400.0
PER_POINT_TIMEOUT_S = {
    "L1_s1": 600.0,
    "L2_s2": 1200.0,
    "L3_compact": 1800.0,
    "L3_s3": 2700.0,
}

# T15/T07 qualification tolerances
TOL_HERM = 1e-13
TOL_M_SOLVE_RES = 1e-11
TOL_M_ORTH = 1e-11
TOL_RIGID_LAM = 1e-11
TOL_BE = 1e-14
TOL_REL_K = 1e-12
TOL_COMP_BE = 5e-15
TOL_CERT_REL_F_HW = 1e-8
TOL_CROSS_LAM = 1e-9
TOL_CROSS_OPT_REL_F = 1e-10
TOL_OH_SYMM_F = 1e-11
CLUSTER_REL_GAP_TOL = 1e-4
CLUSTER_ABS_GAP_TOL = 1e-9
RIGID_F_TOL = 1e-3


def f_star_to_khz(f_star: float | np.ndarray) -> float | np.ndarray:
    return f_star * PA12_KHZ_PER_FSTAR


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Frozen Wave-Vector Sets & IBZ Utilities (ANALYSIS_PLAN.md Section 3.2)
# ---------------------------------------------------------------------------
SC_POINTS_OVER_PI = {
    "G": np.array([0.0, 0.0, 0.0], dtype=np.float64),
    "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "M": np.array([1.0, 1.0, 0.0], dtype=np.float64),
    "R": np.array([1.0, 1.0, 1.0], dtype=np.float64),
}
SC_PATH = ("G", "X", "M", "G", "R", "X")


def to_ibz_rad(k_rad: np.ndarray) -> np.ndarray:
    """Map wave vector(s) in radians into simple-cubic IBZ pi >= kx >= ky >= kz >= 0."""
    k = np.mod(np.asarray(k_rad, dtype=np.float64) + np.pi, 2.0 * np.pi) - np.pi
    return np.ascontiguousarray(np.sort(np.abs(k), axis=-1)[..., ::-1])


def to_ibz_over_pi(k_over_pi: np.ndarray) -> np.ndarray:
    return to_ibz_rad(np.asarray(k_over_pi, dtype=np.float64) * np.pi) / np.pi


def make_kpath_over_pi(npts_per_leg: int = 4) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    for a, b in zip(SC_PATH[:-1], SC_PATH[1:]):
        pa, pb = SC_POINTS_OVER_PI[a], SC_POINTS_OVER_PI[b]
        for idx in range(npts_per_leg):
            t = idx / float(npts_per_leg)
            lbl = a if idx == 0 else f"{a}_{b}_{idx}of{npts_per_leg}"
            out.append((lbl, pa + t * (pb - pa)))
    out.append((SC_PATH[-1], SC_POINTS_OVER_PI[SC_PATH[-1]].copy()))
    return out


def make_ibz_interior_over_pi(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k_rad = np.sort(rng.uniform(0.0, np.pi, size=(n, 3)), axis=1)[:, ::-1]
    return k_rad / np.pi


def make_14_pattern_directions() -> np.ndarray:
    """14 frozen unit directions: 6 coordinate axes (+/- e_x, e_y, e_z) + 8 body diagonals."""
    dirs = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    s3 = 1.0 / math.sqrt(3.0)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                dirs.append([sx * s3, sy * s3, sz * s3])
    return np.asarray(dirs, dtype=np.float64)


class WaveVectorRegistry:
    """Canonical deduplicated IBZ wave-vector registry preserving exact subset memberships."""

    def __init__(self, dedup_tol_over_pi: float = 1e-12):
        self.dedup_tol = float(dedup_tol_over_pi)
        self.entries: list[dict[str, Any]] = []
        self.id_to_idx: dict[str, int] = {}

    def find_match(self, k_over_pi: np.ndarray, tol: float | None = None) -> int | None:
        t = self.dedup_tol if tol is None else float(tol)
        k = np.asarray(k_over_pi, dtype=np.float64)
        for idx, e in enumerate(self.entries):
            if float(np.linalg.norm(k - np.asarray(e["k_over_pi"], dtype=np.float64))) <= t:
                return idx
        return None

    def add(self, k_over_pi: np.ndarray, k_id: str, tags: list[str] | tuple[str, ...]) -> tuple[str, bool]:
        k = np.asarray(k_over_pi, dtype=np.float64)
        match = self.find_match(k)
        if match is not None:
            e = self.entries[match]
            for tag in tags:
                if tag not in e["tags"]:
                    e["tags"].append(tag)
            return e["k_id"], False
        if k_id in self.id_to_idx:
            raise ValueError(f"Duplicate k_id {k_id} for distinct wave vector {k}")
        idx = len(self.entries)
        self.entries.append(
            {
                "k_id": k_id,
                "k_over_pi": [float(k[0]), float(k[1]), float(k[2])],
                "tags": list(dict.fromkeys(tags)),
            }
        )
        self.id_to_idx[k_id] = idx
        return k_id, True

    def get(self, k_id: str) -> dict[str, Any]:
        return self.entries[self.id_to_idx[k_id]]

    def by_tag(self, tag: str) -> list[dict[str, Any]]:
        return [e for e in self.entries if tag in e["tags"]]

    def to_dict(self) -> dict[str, Any]:
        return {"dedup_tol_over_pi": self.dedup_tol, "entries": self.entries}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WaveVectorRegistry":
        reg = cls(dedup_tol_over_pi=float(data.get("dedup_tol_over_pi", 1e-12)))
        for e in data["entries"]:
            idx = len(reg.entries)
            reg.entries.append(
                {
                    "k_id": str(e["k_id"]),
                    "k_over_pi": [float(x) for x in e["k_over_pi"]],
                    "tags": list(e["tags"]),
                }
            )
            reg.id_to_idx[str(e["k_id"])] = idx
        return reg


def build_frozen_initial_registry() -> tuple[WaveVectorRegistry, dict[str, list[str]]]:
    """Construct exact K_init (79 unique wave vectors) and preserve exact 37-entry K_37 mapping."""
    reg = WaveVectorRegistry(dedup_tol_over_pi=1e-12)
    k37_sequence: list[str] = []
    k21_sequence: list[str] = []

    # 1a. 21-point kpath(4) (19 unique)
    for idx, (lbl, k_pi) in enumerate(make_kpath_over_pi(4)):
        if lbl in ("G", "X", "M", "R"):
            k_id = {"G": "Gamma", "X": "X", "M": "M", "R": "R"}[lbl]
            extra_tags = ["vertex", "K21", "K37", "path_pi4"]
        else:
            k_id = f"P_{lbl}"
            extra_tags = ["K21", "K37", "path_pi4"]
        actual_id, _ = reg.add(k_pi, k_id, extra_tags)
        k21_sequence.append(actual_id)
        k37_sequence.append(actual_id)

    # 1b. 10-point ibz_interior(10, seed=0)
    k_int10 = make_ibz_interior_over_pi(10, seed=0)
    k_int10_ids: list[str] = []
    for idx, k_pi in enumerate(k_int10):
        actual_id, _ = reg.add(k_pi, f"INT10_{idx:02d}", ["K_int10", "K37"])
        k_int10_ids.append(actual_id)
        k37_sequence.append(actual_id)

    # 1c. 6 archived adversarial.ks (5 unique)
    k_adv6_ids: list[str] = []
    for idx, k_pi in enumerate(ARCHIVED_BASELINES["adversarial_ks_over_pi"]):
        actual_id, _ = reg.add(np.asarray(k_pi, dtype=np.float64), f"ADV_{idx:02d}", ["K_adv6", "K37"])
        k_adv6_ids.append(actual_id)
        k37_sequence.append(actual_id)

    assert len(k37_sequence) == 37
    assert len(reg.by_tag("K37")) == 34

    # 2. M-R leg (pi/8 steps -> 7 strictly new points; endpoints M, R already in K21)
    mr_ids: list[str] = ["M"]
    for step in range(1, 8):
        t = step / 8.0
        k_pi = np.array([1.0, 1.0, t], dtype=np.float64)
        tags = ["K_MR_pi8"]
        if step in (2, 4, 6):
            tags.extend(["K_MR_pi4", "path_pi4"])
        actual_id, is_new = reg.add(k_pi, f"MR_{step}of8", tags)
        assert is_new
        mr_ids.append(actual_id)
    mr_ids.append("R")

    # 3a. Nested pi/4 IBZ tetrahedron grid W_4 \ (K21 U K_{MR,pi/4}): 13 strictly new points
    n_w4_new = 0
    for i in range(5):
        for j in range(i + 1):
            for l in range(j + 1):
                k_pi = np.array([i / 4.0, j / 4.0, l / 4.0], dtype=np.float64)
                k_id = f"W4_{i}{j}{l}"
                _, is_new = reg.add(k_pi, k_id, ["W4", "K_seed"])
                if is_new:
                    n_w4_new += 1
    assert n_w4_new == 13, f"Expected 13 strictly new W4 points, got {n_w4_new}"

    # 3b. 24 deterministic interior points from default_rng(202607)
    k_int24 = make_ibz_interior_over_pi(24, seed=202607)
    n_int24_new = 0
    for idx, k_pi in enumerate(k_int24):
        _, is_new = reg.add(k_pi, f"SEED24_{idx:02d}", ["K_seed24", "K_seed"])
        if is_new:
            n_int24_new += 1
    assert n_int24_new == 24

    # 3c. T16 qualification anchor K_gen
    _, is_new_kgen = reg.add(np.array([0.37, 0.21, 0.13], dtype=np.float64), "K_gen", ["K_gen", "K_seed"])
    assert is_new_kgen

    for e in reg.entries:
        if "K_init" not in e["tags"]:
            e["tags"].append("K_init")

    assert len(reg.entries) == 79, f"Expected 79 unique K_init points, got {len(reg.entries)}"

    seq_map = {
        "K21_sequence": k21_sequence,
        "K37_sequence": k37_sequence,
        "K_int10_sequence": k_int10_ids,
        "K_adv6_sequence": k_adv6_ids,
        "K_MR_full_sequence": mr_ids,
    }
    return reg, seq_map


def greedy_select_distinct(
    candidates: list[tuple[str, np.ndarray, float]],
    n_pick: int,
    maximize: bool,
    min_sep_over_pi: float,
    already_picked_coords: list[np.ndarray] | None = None,
) -> list[str]:
    """Deterministic greedy selection of top distinct wave vectors separated by >= min_sep_over_pi."""
    ordered = sorted(
        candidates,
        key=lambda item: (-item[2] if maximize else item[2], item[0]),
    )
    picked_ids: list[str] = []
    picked_coords: list[np.ndarray] = list(already_picked_coords or [])
    for k_id, k_pi, _ in ordered:
        if len(picked_ids) >= n_pick:
            break
        if all(float(np.linalg.norm(k_pi - p)) >= min_sep_over_pi for p in picked_coords):
            picked_ids.append(k_id)
            picked_coords.append(k_pi)
    return picked_ids


# ---------------------------------------------------------------------------
# Phase-matrix explicit entry audit (same as T16)
# ---------------------------------------------------------------------------
def audit_prolongation_phases(model: SkfemBlochModel, k_arr: np.ndarray) -> dict[str, Any]:
    P = model.pairing.prolongation(k_arr)
    pairing = model.pairing
    expected_phases = np.exp(1j * (pairing.slave_wraps.astype(np.float64) @ k_arr))
    actual = np.asarray(P[pairing.slave_dofs, pairing.slave_master_red]).ravel()
    max_err = float(np.max(np.abs(actual - expected_phases))) if len(expected_phases) else 0.0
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
# Exact Curved-Q2 Sphere-Core vs. Ligament Energy Decomposition Engine (for T19)
# ---------------------------------------------------------------------------
class PA12EnergyDecomposer:
    """Exact curved-Q2 quadrature-integrated region energy decomposition:
    central sphere core (||X|| <= c) vs. x-, y-, z-ligaments (||X|| > c),
    plus exact sphere-core rigid-translation and rigid-rotation kinetic-energy projections."""

    def __init__(self, model: SkfemBlochModel, mp: PA12MeshParams):
        t0 = time.perf_counter()
        self.model = model
        self.mp = mp
        self.c = float(mp.c)
        self.r = 0.5 * float(mp.w)
        self.x_int = math.sqrt(self.c * self.c - self.r * self.r)
        basis = model.basis
        mesh = model.mesh

        # Identify element centroids relative to sphere center (0.5, 0.5, 0.5)
        # An element has ANY quadrature point with ||X|| > c iff at least one of its 27 Q2 nodes
        # (or Gauss points) has ||X|| > c. Checking Gauss points directly is exact!
        X_rel = basis.global_coordinates().value - 0.5  # (3, ne, nq)
        r2 = X_rel[0] ** 2 + X_rel[1] ** 2 + X_rel[2] ** 2  # (ne, nq)
        c2 = self.c * self.c
        has_lig_qp = np.any(r2 > c2, axis=1)  # (ne,)
        has_core_qp = np.any(r2 <= c2, axis=1)  # (ne,)
        lig_elems = np.flatnonzero(has_lig_qp)
        junction_elems = np.flatnonzero(has_lig_qp & has_core_qp)
        pure_core_elems = np.flatnonzero(~has_lig_qp)
        pure_lig_elems = np.flatnonzero(has_lig_qp & (~has_core_qp))

        # Element region IDs (by centroid): 0=core, 1=lig_x, 2=lig_y, 3=lig_z
        elem_cent = mesh.doflocs[:, mesh.dofs.element_dofs].mean(axis=1) - 0.5  # (3, ne)
        cent_r = np.linalg.norm(elem_cent, axis=0)
        elem_region = np.zeros(mesh.nelements, dtype=np.int8)
        abs_c = np.abs(elem_cent)
        out_mask = cent_r > self.c
        elem_region[out_mask & (abs_c[0] >= abs_c[1]) & (abs_c[0] >= abs_c[2])] = 1
        elem_region[out_mask & (abs_c[1] > abs_c[0]) & (abs_c[1] >= abs_c[2])] = 2
        elem_region[out_mask & (abs_c[2] > abs_c[0]) & (abs_c[2] > abs_c[1])] = 3
        self.elem_region = elem_region
        self.elem_is_junction = (has_lig_qp & has_core_qp).astype(np.int8)

        # Node region IDs (0=core ||X||<=c, 1=lig_x, 2=lig_y, 3=lig_z) & junction node flag
        node_rel = mesh.doflocs - 0.5  # (3, n_q2)
        node_r = np.linalg.norm(node_rel, axis=0)
        node_region = np.zeros(mesh.doflocs.shape[1], dtype=np.int8)
        an = np.abs(node_rel)
        nout = node_r > self.c
        node_region[nout & (an[0] >= an[1]) & (an[0] >= an[2])] = 1
        node_region[nout & (an[1] > an[0]) & (an[1] >= an[2])] = 2
        node_region[nout & (an[2] > an[0]) & (an[2] > an[1])] = 3
        self.node_region = node_region
        self.node_is_junction = (np.abs(node_r - self.c) <= 1e-3).astype(np.int8)

        # Assemble exact quadrature-indicator matrices ONLY on lig_elems (~20% of elements -> fast!)
        lam = model.nu / ((1.0 + model.nu) * (1.0 - 2.0 * model.nu))
        mu = 1.0 / (2.0 * (1.0 + model.nu))

        def _make_lig_forms(axis: int):
            @BilinearForm
            def k_lig_form(u, v, w):
                xr = w.x - 0.5
                r2_q = xr[0] ** 2 + xr[1] ** 2 + xr[2] ** 2
                ax0, ax1, ax2 = np.abs(xr[0]), np.abs(xr[1]), np.abs(xr[2])
                if axis == 0:
                    mask = (r2_q > c2) & (ax0 >= ax1) & (ax0 >= ax2)
                elif axis == 1:
                    mask = (r2_q > c2) & (ax1 > ax0) & (ax1 >= ax2)
                else:
                    mask = (r2_q > c2) & (ax2 > ax0) & (ax2 > ax1)
                eps = sym_grad(u)
                return mask * ddot(2.0 * mu * eps + lam * eye(trace(eps), 3), sym_grad(v))

            @BilinearForm
            def m_lig_form(u, v, w):
                xr = w.x - 0.5
                r2_q = xr[0] ** 2 + xr[1] ** 2 + xr[2] ** 2
                ax0, ax1, ax2 = np.abs(xr[0]), np.abs(xr[1]), np.abs(xr[2])
                if axis == 0:
                    mask = (r2_q > c2) & (ax0 >= ax1) & (ax0 >= ax2)
                elif axis == 1:
                    mask = (r2_q > c2) & (ax1 > ax0) & (ax1 >= ax2)
                else:
                    mask = (r2_q > c2) & (ax2 > ax0) & (ax2 > ax1)
                return mask * dot(u, v)

            return k_lig_form, m_lig_form

        # Restrict assembly to elements along each ligament axis for 3x speedup!
        lig_axis_elems = []
        for ax in range(3):
            # Elements with centroid along +/- axis
            other = [d for d in range(3) if d != ax]
            e_ax = lig_elems[
                (abs_c[ax, lig_elems] >= abs_c[other[0], lig_elems] - 1e-6)
                & (abs_c[ax, lig_elems] >= abs_c[other[1], lig_elems] - 1e-6)
            ]
            lig_axis_elems.append(e_ax)

        self.K_lig_axes: list[sp.csr_matrix] = []
        self.M_lig_axes: list[sp.csr_matrix] = []
        for ax in range(3):
            kf, mf = _make_lig_forms(ax)
            b_sub = Basis(mesh, ElementVector(ElementHex2()), intorder=model.intorder, elements=lig_axis_elems[ax])
            K_ax = asm(kf, b_sub).tocsr()
            M_ax = asm(mf, b_sub).tocsr()
            K_ax = (0.5 * (K_ax + K_ax.T)).tocsr()
            M_ax = (0.5 * (M_ax + M_ax.T)).tocsr()
            self.K_lig_axes.append(K_ax)
            self.M_lig_axes.append(M_ax)

        self.K_lig = (self.K_lig_axes[0] + self.K_lig_axes[1] + self.K_lig_axes[2]).tocsr()
        self.M_lig = (self.M_lig_axes[0] + self.M_lig_axes[1] + self.M_lig_axes[2]).tocsr()
        self.K_core = (model.K0 - self.K_lig).tocsr()
        self.M_core = (model.M0 - self.M_lig).tocsr()

        # Build exact sphere-core rigid translation (3 cols) & rigid rotation (3 cols) bases in unconstrained space
        N_unc = basis.N
        X_dof = np.asarray(basis.doflocs, dtype=np.float64) - 0.5  # (3, N_unc)
        comp = np.full(N_unc, -1, dtype=np.int8)
        for c_i, ix in enumerate(basis.split_indices()):
            comp[ix] = c_i

        E_trans = np.zeros((N_unc, 3), dtype=np.float64)
        for c_i in range(3):
            E_trans[comp == c_i, c_i] = 1.0

        # Infinitesimal rigid rotations about (0.5, 0.5, 0.5):
        # r_x = (0, -Z, Y), r_y = (Z, 0, -X), r_z = (-Y, X, 0)
        E_rot = np.zeros((N_unc, 3), dtype=np.float64)
        idx_x = comp == 0
        idx_y = comp == 1
        idx_z = comp == 2
        E_rot[idx_y, 0] = -X_dof[2, idx_y]
        E_rot[idx_z, 0] = X_dof[1, idx_z]
        E_rot[idx_x, 1] = X_dof[2, idx_x]
        E_rot[idx_z, 1] = -X_dof[0, idx_z]
        E_rot[idx_x, 2] = -X_dof[1, idx_x]
        E_rot[idx_y, 2] = X_dof[0, idx_y]

        # Orthonormalize E_trans and E_rot in M_core inner product
        Mt_E = self.M_core @ E_trans
        G_t = E_trans.T @ Mt_E
        G_t = 0.5 * (G_t + G_t.T)
        gt, Vt = sla.eigh(G_t)
        self.Q_trans = E_trans @ (Vt / np.sqrt(gt)[None, :])
        self.MQ_trans = self.M_core @ self.Q_trans

        Mr_E = self.M_core @ E_rot
        G_r = E_rot.T @ Mr_E
        G_r = 0.5 * (G_r + G_r.T)
        gr, Vr = sla.eigh(G_r)
        self.Q_rot = E_rot @ (Vr / np.sqrt(gr)[None, :])
        self.MQ_rot = self.M_core @ self.Q_rot

        # Cross-orthogonality check (should be ~0 by O_h symmetry)
        cross_tr = float(np.max(np.abs(self.Q_trans.T @ self.MQ_rot)))
        # Exact region volumes from unit translation vector e_x^T M_reg e_x
        ex = E_trans[:, 0]
        v_core = float(ex @ (self.M_core @ ex))
        v_lig_x = float(ex @ (self.M_lig_axes[0] @ ex))
        v_lig_y = float(ex @ (self.M_lig_axes[1] @ ex))
        v_lig_z = float(ex @ (self.M_lig_axes[2] @ ex))
        v_tot = float(ex @ (model.M0 @ ex))

        self.audit = {
            "n_elements_total": int(mesh.nelements),
            "n_pure_core_elements": int(len(pure_core_elems)),
            "n_junction_elements": int(len(junction_elems)),
            "n_pure_lig_elements": int(len(pure_lig_elems)),
            "volume_core_exact_quad": v_core,
            "volume_lig_x_exact_quad": v_lig_x,
            "volume_lig_y_exact_quad": v_lig_y,
            "volume_lig_z_exact_quad": v_lig_z,
            "volume_lig_total_exact_quad": v_lig_x + v_lig_y + v_lig_z,
            "volume_total_mesh": v_tot,
            "volume_partition_err": abs((v_core + v_lig_x + v_lig_y + v_lig_z) - v_tot),
            "core_trans_rot_cross_orth": cross_tr,
            "core_moment_of_inertia_eigs": [float(x) for x in gr],
            "t_build_s": round(time.perf_counter() - t0, 4),
        }

    def decompose_modes(self, U_full: np.ndarray, lam: np.ndarray) -> dict[str, Any]:
        """Compute exact per-mode energy fractions for all columns of U_full (N_unc, nev)."""
        MU_tot = self.model.M0 @ U_full
        T_tot = np.real(np.sum(U_full.conj() * MU_tot, axis=0))
        T_core = np.real(np.sum(U_full.conj() * (self.M_core @ U_full), axis=0))
        T_lx = np.real(np.sum(U_full.conj() * (self.M_lig_axes[0] @ U_full), axis=0))
        T_ly = np.real(np.sum(U_full.conj() * (self.M_lig_axes[1] @ U_full), axis=0))
        T_lz = np.real(np.sum(U_full.conj() * (self.M_lig_axes[2] @ U_full), axis=0))
        T_lig = T_lx + T_ly + T_lz

        KU_tot = self.model.K0 @ U_full
        V_tot = np.real(np.sum(U_full.conj() * KU_tot, axis=0))
        V_core = np.real(np.sum(U_full.conj() * (self.K_core @ U_full), axis=0))
        V_lx = np.real(np.sum(U_full.conj() * (self.K_lig_axes[0] @ U_full), axis=0))
        V_ly = np.real(np.sum(U_full.conj() * (self.K_lig_axes[1] @ U_full), axis=0))
        V_lz = np.real(np.sum(U_full.conj() * (self.K_lig_axes[2] @ U_full), axis=0))
        V_lig = V_lx + V_ly + V_lz

        # Core rigid-translation and rigid-rotation kinetic energies
        c_trans = self.MQ_trans.T @ U_full  # (3, nev)
        c_rot = self.MQ_rot.T @ U_full      # (3, nev)
        T_core_trans = np.sum(np.abs(c_trans) ** 2, axis=0)
        T_core_rot = np.sum(np.abs(c_rot) ** 2, axis=0)
        T_core_def = np.maximum(T_core - T_core_trans - T_core_rot, 0.0)

        T_denom = np.maximum(T_tot, 1e-300)
        V_denom = np.where(V_tot > 1e-10, V_tot, np.nan)

        def _safe_ratio(num: np.ndarray, den: np.ndarray) -> list[float | None]:
            out: list[float | None] = []
            for a, b in zip(num, den):
                if np.isnan(b) or abs(b) < 1e-300:
                    out.append(None)
                else:
                    out.append(float(a / b))
            return out

        return {
            "T_tot": [float(x) for x in T_tot],
            "T_core_frac": [float(x) for x in (T_core / T_denom)],
            "T_lig_frac": [float(x) for x in (T_lig / T_denom)],
            "T_lig_x_frac": [float(x) for x in (T_lx / T_denom)],
            "T_lig_y_frac": [float(x) for x in (T_ly / T_denom)],
            "T_lig_z_frac": [float(x) for x in (T_lz / T_denom)],
            "T_core_trans_frac": [float(x) for x in (T_core_trans / T_denom)],
            "T_core_rot_frac": [float(x) for x in (T_core_rot / T_denom)],
            "T_core_def_frac": [float(x) for x in (T_core_def / T_denom)],
            "T_core_trans_of_core": [float(x) for x in (T_core_trans / np.maximum(T_core, 1e-300))],
            "T_core_rot_of_core": [float(x) for x in (T_core_rot / np.maximum(T_core, 1e-300))],
            "V_tot": [float(x) for x in V_tot],
            "V_core_frac": _safe_ratio(V_core, V_denom),
            "V_lig_frac": _safe_ratio(V_lig, V_denom),
            "V_lig_x_frac": _safe_ratio(V_lx, V_denom),
            "V_lig_y_frac": _safe_ratio(V_ly, V_denom),
            "V_lig_z_frac": _safe_ratio(V_lz, V_denom),
            "max_T_partition_err": float(np.max(np.abs((T_core + T_lig) - T_tot))),
            "max_V_partition_err": float(np.max(np.abs((V_core + V_lig) - V_tot))),
            "max_rayleigh_lam_err": float(np.max(np.abs(V_tot / T_denom - lam))),
        }


# ---------------------------------------------------------------------------
# Upgraded Two-Shift Deflated Block Krylov Solver + T15 Full Certification
# ---------------------------------------------------------------------------
def _m_ortho_deflated(
    M: sp.csr_matrix,
    Z: np.ndarray,
    Qs: list[np.ndarray],
    MQs: list[np.ndarray],
    V_def: np.ndarray | None = None,
    MV_def: np.ndarray | None = None,
    drop_tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    N = M.shape[0]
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
    keep = g > drop_tol * max(g_max, 1e-300)
    if not np.any(keep):
        return np.zeros((N, 0), dtype=np.complex128), np.zeros((N, 0), dtype=np.complex128)
    W = U[:, keep] / np.sqrt(g[keep])[None, :]
    return Z @ W, MZ @ W


def solve_pa12_point_tight(
    model: SkfemBlochModel,
    k_over_pi: np.ndarray,
    vol_mesh: float,
    decomposer: PA12EnergyDecomposer | None = None,
    certify_full: bool = True,
    nev_low: int = 6,
    nev_hi: int = 6,
    sigma_low: float = -0.25,
    f_star_gap_shift: float = 0.50,
    extra_low: int = 8,
    extra_hi: int = 10,
    m_krylov_max: int = 5,
    max_restarts: int = 40,
    seed_low: int = 7,
    seed_hi: int = 23,
    return_vectors: bool = False,
) -> dict[str, Any]:
    """Solve PA12 curved-Q2 Bloch modes at k_over_pi with T15 tight PARDISO,
    explicit per-mode stopping criterion (zero hidden stagnation exits), auto-closed
    top cluster, Sylvester inertia at claim endpoints (f_lo, f_hi), and optional
    full T15 certified M^{-1}-norm cluster brackets."""
    t_start = time.perf_counter()
    k_pi = np.asarray(k_over_pi, dtype=np.float64)
    k_rad = k_pi * np.pi
    is_gamma = is_gamma_wavevector(k_rad)
    nu = model.nu

    # 1. Assemble reduced Bloch pencil K(k), M(k) & audit raw Hermitian asymmetry + phase entries
    K, M, mat_info = model.reduced_matrices(k_rad)
    N = int(K.shape[0])
    phase_audit = audit_prolongation_phases(model, k_rad)
    fro_K = float(np.linalg.norm(K.data))
    fro_M = float(np.linalg.norm(M.data))
    absK = abs(K)
    absM = abs(M)

    sigma_gap = f_star_to_sigma(f_star_gap_shift, nu)
    sigma_claim_lo = f_star_to_sigma(ARCHIVED_CLAIM["f_lo"], nu)
    sigma_claim_hi = f_star_to_sigma(ARCHIVED_CLAIM["f_hi"], nu)

    ps = PardisoHermitian2NTight(piv_eps=13, max_ir=2)
    max_pardiso_mib = 0.0

    def _run_stage(
        nev_req: int,
        extra: int,
        seed: int,
        allow_rigid_gate: bool,
        auto_close: bool,
        V_def: np.ndarray | None = None,
        MV_def: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float | None, dict[str, Any]]:
        t0 = time.perf_counter()
        n_def = 0 if V_def is None else int(V_def.shape[1])
        p = min(nev_req + extra, N - n_def)
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N, p)) + 1j * rng.standard_normal((N, p))

        # Initial column-normalized shift-invert filter into range((K - sigma M)^{-1})
        if V_def is not None and V_def.shape[1] > 0:
            X = X - V_def @ (MV_def.conj().T @ X)
        X = ps.solve(M @ X)
        if V_def is not None and V_def.shape[1] > 0:
            X = X - V_def @ (MV_def.conj().T @ X)
        X = X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)[None, :]
        n_rhs = int(p)

        nev_eff = int(nev_req)
        lam_cur = np.zeros(p, dtype=np.float64)
        rel_K = np.ones(nev_eff, dtype=np.float64)
        be = np.ones(nev_eff, dtype=np.float64)
        comp_be = np.ones(nev_eff, dtype=np.float64)
        U_nev = np.zeros((N, nev_eff), dtype=np.complex128)
        lam_nev = np.zeros(nev_eff, dtype=np.float64)
        stop_reason = "max_restarts"
        subspace_cap = max(120, 6 * p)

        for it in range(1, max_restarts + 1):
            Qb, MQb = _m_ortho_deflated(M, X, [], [], V_def, MV_def, drop_tol=1e-13)
            Qs, MQs = [Qb], [MQb]
            if it == 1:
                act_idx = np.arange(Qb.shape[1])
                m_this = 3
            else:
                f_prev = lam_to_f_star(lam_cur[:nev_eff], nu)
                nr_prev = (f_prev > RIGID_F_TOL) if (allow_rigid_gate and is_gamma) else np.ones(nev_eff, dtype=bool)
                mode_ok_prev = (be <= TOL_BE) & ((rel_K <= TOL_REL_K) | (comp_be <= TOL_COMP_BE))
                need = np.flatnonzero((~mode_ok_prev) & nr_prev)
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
                Z, MZ = _m_ortho_deflated(M, Y, Qs, MQs, V_def, MV_def, drop_tol=1e-13)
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

            if auto_close and it >= 2:
                nev_new = int(nev_req)
                while nev_new < p_take:
                    scale = max(abs(float(lam_cur[nev_new - 1])), abs(float(lam_cur[nev_new])))
                    gap = float(lam_cur[nev_new] - lam_cur[nev_new - 1])
                    if gap <= max(CLUSTER_REL_GAP_TOL * scale, CLUSTER_ABS_GAP_TOL):
                        nev_new += 1
                    else:
                        break
                nev_eff = nev_new

            # Column-normalized 1-step shift-invert subspace polish (T15 fix)
            U_pol = ps.solve(M @ X[:, :nev_eff])
            n_rhs += int(nev_eff)
            if V_def is not None and V_def.shape[1] > 0:
                U_pol = U_pol - V_def @ (MV_def.conj().T @ U_pol)
            U_pol = U_pol / np.maximum(np.linalg.norm(U_pol, axis=0), 1e-300)[None, :]
            U_pol, _ = _m_ortho_deflated(M, U_pol, [], [], V_def, MV_def, drop_tol=1e-15)
            if U_pol.shape[1] == nev_eff:
                H_pol = U_pol.conj().T @ (K @ U_pol)
                H_pol = 0.5 * (H_pol + H_pol.conj().T)
                w_pol, V_pol = sla.eigh(H_pol)
                lam_nev = np.real(w_pol)
                U_nev = U_pol @ V_pol
            else:
                U_nev, _ = _m_ortho_deflated(M, X[:, :nev_eff], [], [], V_def, MV_def, drop_tol=1e-15)
                H_fin = U_nev.conj().T @ (K @ U_nev)
                H_fin = 0.5 * (H_fin + H_fin.conj().T)
                w_fin, V_fin = sla.eigh(H_fin)
                lam_nev = np.real(w_fin)
                U_nev = U_nev @ V_fin

            _, rel_K, be, comp_be, _, _ = compute_residual_metrics(
                K, M, U_nev, lam_nev, fro_K, fro_M, absK=absK, absM=absM
            )
            X[:, :nev_eff] = U_nev
            lam_cur[:nev_eff] = lam_nev

            f_cur = lam_to_f_star(lam_nev, nu)
            nr_mask = (f_cur > RIGID_F_TOL) if (allow_rigid_gate and is_gamma) else np.ones(nev_eff, dtype=bool)
            rmax_nr = float(np.max(rel_K[nr_mask])) if np.any(nr_mask) else 0.0
            rmax_rig = float(np.max(np.abs(lam_nev[~nr_mask]))) if np.any(~nr_mask) else 0.0
            mode_ok = (be <= TOL_BE) & ((rel_K <= TOL_REL_K) | (comp_be <= TOL_COMP_BE))
            if rmax_rig <= TOL_RIGID_LAM and (not np.any(nr_mask) or bool(np.all(mode_ok[nr_mask]))):
                stop_reason = "converged_rel_K_and_be" if rmax_nr <= TOL_REL_K else "converged_comp_be_and_be"
                break

        lam_next = float(lam_cur[nev_eff]) if len(lam_cur) > nev_eff else None
        info = {
            "nev_requested": int(nev_req),
            "nev_closed": int(nev_eff),
            "block_width": int(p),
            "restarts": int(it),
            "n_rhs_solves": int(n_rhs),
            "stop_reason": stop_reason,
            "t_stage_s": round(time.perf_counter() - t0, 4),
        }
        return lam_nev, U_nev, lam_next, info

    try:
        # Stage 1: lower 6 modes from sigma_low = -0.25
        fac_low = ps.factor((K - sigma_low * M).tocsr())
        max_pardiso_mib = max(max_pardiso_mib, fac_low["pardiso_total_peak_mib"])
        lam1, V1, _, st1_info = _run_stage(
            nev_low, extra_low, seed_low, allow_rigid_gate=True, auto_close=False
        )
        MV1 = M @ V1

        # Stage 2: factor at sigma_gap (reuses symbolic pattern!) and verify inertia == 6
        fac_gap = ps.factor((K - sigma_gap * M).tocsr())
        max_pardiso_mib = max(max_pardiso_mib, fac_gap["pardiso_total_peak_mib"])
        used_two_shift = bool(
            fac_gap["n_neg_complex"] == nev_low
            and fac_gap["odd"] == 0
            and fac_gap["n_perturbed"] == 0
            and float(np.max(lam1)) < sigma_gap
        )
        if used_two_shift:
            lam2, V2, lam_next, st2_info = _run_stage(
                nev_hi, extra_hi, seed_hi, allow_rigid_gate=False, auto_close=True, V_def=V1, MV_def=MV1
            )
            # Combined Rayleigh-Ritz polish on full [V1, V2]
            V_all, _ = m_orthonormalize(M, np.hstack([V1, V2]), [], [], drop_tol=1e-15)
            H_all = V_all.conj().T @ (K @ V_all)
            H_all = 0.5 * (H_all + H_all.conj().T)
            lam_all, U_all = sla.eigh(H_all)
            nev_tot = int(V_all.shape[1])
            lam_out = np.real(lam_all)
            V_out = V_all @ U_all
        else:
            # Fallback to single-shift T15 block_krylov_tight if gap inertia ever unexpected
            ps.free()
            fb = block_krylov_tight(
                K, M, nev=nev_low + nev_hi, nu=nu, k_rad=k_rad, sigma=sigma_low,
                m_krylov_max=m_krylov_max, max_restarts=max_restarts, seed=seed_low,
                auto_close_top_cluster=True,
            )
            lam_out = fb["lambda"]
            V_out = fb["U"]
            lam_next = fb["lambda_next"]
            nev_tot = int(len(lam_out))
            st2_info = {"fallback_single_shift": True, "stop_reason": fb["stop_reason"], "restarts": fb["restarts"], "n_rhs_solves": fb["n_rhs_solves"], "t_stage_s": fb["timing_s"]["eigensolve"]}
            ps = PardisoHermitian2NTight(piv_eps=13, max_ir=2)

        t_eig_total = round(st1_info["t_stage_s"] + st2_info["t_stage_s"], 4)

        # Normalize V_out in M-norm and compute full T15 residual metrics
        MU_raw = M @ V_out
        vMv = np.real(np.sum(V_out.conj() * MU_raw, axis=0))
        V_out = V_out / np.sqrt(np.maximum(vMv, 1e-300))[None, :]
        R, rel_K, be, comp_be, cancel_scale, MU = compute_residual_metrics(
            K, M, V_out, lam_out, fro_K, fro_M, absK=absK, absM=absM
        )
        f_out = lam_to_f_star(lam_out, nu)
        nonrigid_mask = (f_out > RIGID_F_TOL) if is_gamma else np.ones(nev_tot, dtype=bool)
        rigid_mask = ~nonrigid_mask

        mode_pass_vec = (be <= TOL_BE) & ((rel_K <= TOL_REL_K) | (comp_be <= TOL_COMP_BE))
        all_nr_modes_pass = bool(np.all(mode_pass_vec[nonrigid_mask])) if np.any(nonrigid_mask) else True
        rigid_lam_ok = bool(
            (int(np.sum(rigid_mask)) == 3 and float(np.max(np.abs(lam_out[rigid_mask]))) <= TOL_RIGID_LAM and float(f_out[3]) >= 0.02)
            if is_gamma
            else (int(np.sum(rigid_mask)) == 0)
        )
        no_restart_cap_hit = bool(
            st1_info["stop_reason"] != "max_restarts" and st2_info["stop_reason"] != "max_restarts"
        )

        # Rigid body matrix audit at Gamma
        rigid_audit: dict[str, Any] = {
            "is_gamma": bool(is_gamma),
            "n_rigid_found": int(np.sum(rigid_mask)),
            "max_rigid_abs_lambda": float(np.max(np.abs(lam_out[rigid_mask]))) if np.any(rigid_mask) else None,
            "max_rigid_f_star": float(np.max(f_out[rigid_mask])) if np.any(rigid_mask) else None,
            "rigid_lam_ok": rigid_lam_ok,
        }
        if is_gamma:
            E_rig = skfem_rigid_translation_basis(model)
            M_rig = np.real(E_rig.T @ (M @ E_rig))
            K_rig = np.real(E_rig.T @ (K @ E_rig))
            rigid_audit["M_rigid_max_abs_err_vs_vol_I"] = float(np.max(np.abs(M_rig - vol_mesh * np.eye(3))))
            rigid_audit["K_rigid_max_abs_err_vs_0"] = float(np.max(np.abs(K_rig)))
            rigid_audit["expected_rigid_mass_vol"] = float(vol_mesh)

        # 2. Sylvester inertia audits & optional full T15 M^{-1}-norm certified brackets
        # Reuse already-initialized `ps` (same symbolic factorization of K - sigma M!)
        t_cert0 = time.perf_counter()
        claim_inertia: list[dict[str, Any]] = []
        for clbl, cf, csig in [
            ("claim_f_lo", ARCHIVED_CLAIM["f_lo"], sigma_claim_lo),
            ("claim_f_hi", ARCHIVED_CLAIM["f_hi"], sigma_claim_hi),
        ]:
            st_c = ps.factor((K - csig * M).tocsr())
            max_pardiso_mib = max(max_pardiso_mib, st_c["pardiso_total_peak_mib"])
            comp_c = int(np.sum(lam_out < csig))
            claim_inertia.append({
                "label": clbl,
                "f_star_shift": float(cf),
                "sigma": float(csig),
                "expected_below_band": ARCHIVED_CLAIM["below_band"],
                "n_neg_complex": int(st_c["n_neg_complex"]),
                "odd": int(st_c["odd"]),
                "n_perturbed": int(st_c["n_perturbed"]),
                "computed_below": comp_c,
                "mismatch_vs_computed": int(st_c["n_neg_complex"] - comp_c),
                "matches_claim_below_band": bool(
                    st_c["n_neg_complex"] == ARCHIVED_CLAIM["below_band"]
                    and st_c["odd"] == 0
                    and st_c["n_perturbed"] == 0
                ),
                "t_factor_s": st_c["t_total_s"],
            })

        certification: dict[str, Any]
        if certify_full:
            # 2a. Verify M positive-definiteness via tight Sylvester inertia (mtype=-2, piv_eps=14)
            psM_ind = PardisoHermitian2NTight(piv_eps=14, max_ir=2)
            m_inertia = psM_ind.factor(M)
            psM_ind.free()
            max_pardiso_mib = max(max_pardiso_mib, m_inertia["pardiso_total_peak_mib"])
            m_spd_ok = bool(
                m_inertia["n_neg_complex"] == 0
                and m_inertia["n_pos_complex"] == N
                and m_inertia["odd"] == 0
                and m_inertia["n_perturbed"] == 0
            )

            # 2b. Direct SPD Cholesky mass solves M Z = R + second-backsolve error bound M W = M Z - R
            psM_spd = PardisoHermitian2NSPD(max_ir=2)
            m_spd_fac = psM_spd.factor(M)
            max_pardiso_mib = max(max_pardiso_mib, m_spd_fac["pardiso_total_peak_mib"])
            tm0 = time.perf_counter()
            Z = psM_spd.solve(R)
            E_res = M @ Z - R
            W = psM_spd.solve(E_res)
            t_mass_solve = round(time.perf_counter() - tm0, 4)
            psM_spd.free()

            nR = np.linalg.norm(R, axis=0)
            nE = np.linalg.norm(E_res, axis=0)
            m_solve_rel_res = nE / np.maximum(nR, 1e-300)
            rHz = np.real(np.sum(R.conj() * Z, axis=0))
            eHw = np.real(np.sum(E_res.conj() * W, axis=0))
            rho_single_raw = np.sqrt(np.maximum(rHz, 0.0))
            delta_M_single = np.sqrt(np.maximum(eHw, 0.0))
            rho_single_cert = rho_single_raw + delta_M_single

            # 2c. Partition clusters & evaluate two-sided Sylvester inertia around EVERY cluster
            clusters = partition_clusters(lam_out, rel_gap_tol=CLUSTER_REL_GAP_TOL, abs_gap_tol=CLUSTER_ABS_GAP_TOL)
            shifts: list[tuple[str, float, int]] = []
            if is_gamma:
                shifts.append(("below_spectrum_neg", -0.01, 0))
            else:
                shifts.append(("below_spectrum_zero", 0.0, 0))
            for c_idx in range(len(clusters) - 1):
                i_hi = clusters[c_idx][1]
                i_lo_next = clusters[c_idx + 1][0]
                mid = 0.5 * (float(lam_out[i_hi]) + float(lam_out[i_lo_next]))
                shifts.append((f"after_cluster_{c_idx + 1}_band_{i_hi + 1}", mid, i_hi + 1))
            if lam_next is not None and lam_next > float(lam_out[-1]) * (1.0 + 1e-4) + 1e-8:
                top_shift = 0.5 * (float(lam_out[-1]) + float(lam_next))
            else:
                top_shift = float(lam_out[-1]) * (1.0 + 1e-3) + 1e-6
            shifts.append((f"above_nev_{nev_tot}", top_shift, nev_tot))

            ti0 = time.perf_counter()
            inertia_records: list[dict[str, Any]] = []
            for label, sig_val, exp_cnt in shifts:
                st_in = ps.factor((K - sig_val * M).tocsr())
                max_pardiso_mib = max(max_pardiso_mib, st_in["pardiso_total_peak_mib"])
                comp_cnt = int(np.sum(lam_out < sig_val))
                inertia_records.append({
                    "label": label,
                    "sigma": float(sig_val),
                    "f_star_shift": float(lam_to_f_star(sig_val, nu)) if sig_val >= 0.0 else None,
                    "expected_count": int(exp_cnt),
                    "n_neg_complex": int(st_in["n_neg_complex"]),
                    "odd": int(st_in["odd"]),
                    "n_perturbed": int(st_in["n_perturbed"]),
                    "computed_below": comp_cnt,
                    "mismatch": int(st_in["n_neg_complex"] - exp_cnt),
                    "t_factor_s": st_in["t_total_s"],
                })
            t_inertia = round(time.perf_counter() - ti0, 4)

            # 2d. Compute Weyl/Parlett block M^{-1}-norm cluster & mode brackets
            cluster_brackets: list[dict[str, Any]] = []
            mode_brackets: list[dict[str, Any]] = []
            for c_idx, (i0, i1) in enumerate(clusters):
                mult = i1 - i0 + 1
                Uc = V_out[:, i0 : i1 + 1]
                MUc = MU[:, i0 : i1 + 1]
                Rc = R[:, i0 : i1 + 1]
                Zc = Z[:, i0 : i1 + 1]
                Ec = E_res[:, i0 : i1 + 1]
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
                    and in_lo["odd"] == 0
                    and in_hi["odd"] == 0
                    and in_lo["n_perturbed"] == 0
                    and in_hi["n_perturbed"] == 0
                    and (in_hi["n_neg_complex"] - in_lo["n_neg_complex"]) == mult
                )
                lam_c_min = float(lam_out[i0])
                lam_c_max = float(lam_out[i1])
                is_rigid_cluster = bool(is_gamma and np.all(rigid_mask[i0 : i1 + 1]))
                contained = bool(
                    inertia_exact
                    and (sig_lo < lam_c_min - rho_block_cert)
                    and (lam_c_max + rho_block_cert < sig_hi)
                )
                kt_hw = None
                if mult == 1 and contained and not is_rigid_cluster:
                    min_gap = min(lam_c_min - sig_lo, sig_hi - lam_c_max)
                    if min_gap > rho_block_cert:
                        kt_hw = float((rho_block_cert ** 2) / min_gap)

                cluster_brackets.append({
                    "cluster_index": c_idx + 1,
                    "bands_1based": [i0 + 1, i1 + 1],
                    "multiplicity": int(mult),
                    "is_rigid_cluster": is_rigid_cluster,
                    "lam_min": lam_c_min,
                    "lam_max": lam_c_max,
                    "f_star_min": float(f_out[i0]),
                    "f_star_max": float(f_out[i1]),
                    "sigma_lo": sig_lo,
                    "sigma_hi": sig_hi,
                    "inertia_exact": inertia_exact,
                    "m_orthogonality_defect": orth_def,
                    "delta_lam_cert": float(rho_block_cert),
                    "kato_temple_delta_lam": kt_hw,
                    "contained_in_inertia_interval": contained,
                })
                for idx in range(i0, i1 + 1):
                    lv = float(lam_out[idx])
                    l_lo = lv - rho_block_cert
                    l_hi = lv + rho_block_cert
                    fl = float(lam_to_f_star(max(l_lo, 0.0), nu))
                    fh = float(lam_to_f_star(max(l_hi, 0.0), nu))
                    fhw = 0.5 * (fh - fl)
                    mode_brackets.append({
                        "band_1based": idx + 1,
                        "cluster_index": c_idx + 1,
                        "cluster_multiplicity": int(mult),
                        "is_rigid": bool(rigid_mask[idx]),
                        "lam": lv,
                        "f_star": float(f_out[idx]),
                        "rel_res_K": float(rel_K[idx]),
                        "backward_err": float(be[idx]),
                        "comp_backward_err": float(comp_be[idx]),
                        "float64_cancel_scale": float(cancel_scale[idx]),
                        "m_solve_rel_res": float(m_solve_rel_res[idx]),
                        "delta_lam_cert": float(rho_block_cert),
                        "certified_f_star_lo": fl,
                        "certified_f_star_hi": fh,
                        "certified_f_star_halfwidth": float(fhw),
                        "certified_f_star_rel_halfwidth": float(fhw / max(float(f_out[idx]), 1e-300)) if not rigid_mask[idx] else None,
                        "kato_temple_delta_lam": kt_hw,
                        "certified": bool(contained),
                    })

            rig_modes = [m for m in mode_brackets if m["is_rigid"]]
            rigid_zero_in = all(
                (m["lam"] - m["delta_lam_cert"]) <= 0.0 <= (m["lam"] + m["delta_lam_cert"])
                for m in rig_modes
            )
            max_orth = float(max(c["m_orthogonality_defect"] for c in cluster_brackets))
            all_contained = bool(all(c["contained_in_inertia_interval"] for c in cluster_brackets))
            all_shifts_exact = bool(
                all(r["mismatch"] == 0 and r["odd"] == 0 and r["n_perturbed"] == 0 for r in inertia_records)
                and all(r["mismatch_vs_computed"] == 0 and r["odd"] == 0 and r["n_perturbed"] == 0 for r in claim_inertia)
            )
            b6_mb = mode_brackets[5]
            b7_mb = mode_brackets[6]

            certification = {
                "mode": "full_t15_brackets",
                "M_spd_inertia": {**m_inertia, "is_spd": m_spd_ok},
                "M_spd_cholesky_factor": m_spd_fac,
                "mass_solve_summary": {
                    "max_rel_res": float(np.max(m_solve_rel_res)),
                    "max_delta_M_single": float(np.max(delta_M_single)),
                    "t_mass_solve_s": t_mass_solve,
                },
                "claim_inertia": claim_inertia,
                "inertia_audits": inertia_records,
                "inertia_summary": {
                    "n_cluster_shifts": len(inertia_records),
                    "n_claim_shifts": len(claim_inertia),
                    "max_abs_mismatch": int(max(abs(r["mismatch"]) for r in inertia_records)),
                    "n_odd": int(sum(1 for r in inertia_records + claim_inertia if r["odd"] != 0)),
                    "n_perturbed_total": int(sum(r["n_perturbed"] for r in inertia_records + claim_inertia)),
                    "all_shifts_exact": all_shifts_exact,
                    "all_claim_shifts_equal_6": bool(all(r["matches_claim_below_band"] for r in claim_inertia)),
                    "t_inertia_s": t_inertia,
                },
                "cluster_brackets": cluster_brackets,
                "mode_brackets": mode_brackets,
                "band6_bracket": {
                    "f_star": b6_mb["f_star"],
                    "f_star_lo": b6_mb["certified_f_star_lo"],
                    "f_star_hi": b6_mb["certified_f_star_hi"],
                    "f_star_halfwidth": b6_mb["certified_f_star_halfwidth"],
                    "rel_f_star_halfwidth": b6_mb["certified_f_star_rel_halfwidth"],
                    "delta_lam_cert": b6_mb["delta_lam_cert"],
                    "certified": b6_mb["certified"],
                },
                "band7_bracket": {
                    "f_star": b7_mb["f_star"],
                    "f_star_lo": b7_mb["certified_f_star_lo"],
                    "f_star_hi": b7_mb["certified_f_star_hi"],
                    "f_star_halfwidth": b7_mb["certified_f_star_halfwidth"],
                    "rel_f_star_halfwidth": b7_mb["certified_f_star_rel_halfwidth"],
                    "delta_lam_cert": b7_mb["delta_lam_cert"],
                    "certified": b7_mb["certified"],
                },
                "bracket_summary": {
                    "n_clusters": len(cluster_brackets),
                    "cluster_multiplicities": [c["multiplicity"] for c in cluster_brackets],
                    "max_m_orthogonality_defect": max_orth,
                    "all_clusters_contained": all_contained,
                    "all_rigid_zero_inside_brackets": bool(rigid_zero_in),
                    "max_band67_rel_f_halfwidth": float(
                        max(b6_mb["certified_f_star_rel_halfwidth"], b7_mb["certified_f_star_rel_halfwidth"])
                    ),
                },
                "t_certify_s": round(time.perf_counter() - t_cert0, 4),
            }
            qualified_ok = bool(
                mat_info["K_hermitian_raw"]["max_rel_err"] <= TOL_HERM
                and mat_info["M_hermitian_raw"]["max_rel_err"] <= TOL_HERM
                and phase_audit["max_entry_abs_err"] <= 1e-14
                and m_spd_ok
                and certification["mass_solve_summary"]["max_rel_res"] <= TOL_M_SOLVE_RES
                and no_restart_cap_hit
                and all_nr_modes_pass
                and rigid_lam_ok
                and all_shifts_exact
                and all_contained
                and rigid_zero_in
                and max_orth <= TOL_M_ORTH
                and certification["bracket_summary"]["max_band67_rel_f_halfwidth"] <= TOL_CERT_REL_F_HW
            )
        else:
            # Screening mode (L1_s1 exploration & non-extremal L2_s2 interior points):
            # Enforce Hermitian, T15 per-mode convergence, rigid gating, and Sylvester inertia
            # at sigma_neg/0, claim (f_lo, f_hi), and above band 7!
            ti0 = time.perf_counter()
            scr_shifts: list[tuple[str, float, int]] = []
            if is_gamma:
                scr_shifts.append(("below_spectrum_neg", -0.01, 0))
            else:
                scr_shifts.append(("below_spectrum_zero", 0.0, 0))
            # First spectral gap >= 1e-3 above band 7
            sig_abv = None
            exp_abv = nev_tot
            for idx in range(6, nev_tot - 1):
                scale = max(abs(float(lam_out[idx])), abs(float(lam_out[idx + 1])))
                if float(lam_out[idx + 1] - lam_out[idx]) > max(CLUSTER_REL_GAP_TOL * scale, CLUSTER_ABS_GAP_TOL):
                    sig_abv = 0.5 * (float(lam_out[idx]) + float(lam_out[idx + 1]))
                    exp_abv = idx + 1
                    break
            if sig_abv is None:
                sig_abv = (
                    0.5 * (float(lam_out[-1]) + float(lam_next))
                    if (lam_next is not None and lam_next > float(lam_out[-1]) * (1.0 + 1e-4) + 1e-8)
                    else float(lam_out[-1]) * (1.0 + 1e-3) + 1e-6
                )
            scr_shifts.append((f"above_band7_idx_{exp_abv}", float(sig_abv), int(exp_abv)))

            scr_records: list[dict[str, Any]] = []
            for label, sig_val, exp_cnt in scr_shifts:
                st_in = ps.factor((K - sig_val * M).tocsr())
                max_pardiso_mib = max(max_pardiso_mib, st_in["pardiso_total_peak_mib"])
                comp_cnt = int(np.sum(lam_out < sig_val))
                scr_records.append({
                    "label": label,
                    "sigma": float(sig_val),
                    "f_star_shift": float(lam_to_f_star(sig_val, nu)) if sig_val >= 0.0 else None,
                    "expected_count": int(exp_cnt),
                    "n_neg_complex": int(st_in["n_neg_complex"]),
                    "odd": int(st_in["odd"]),
                    "n_perturbed": int(st_in["n_perturbed"]),
                    "computed_below": comp_cnt,
                    "mismatch": int(st_in["n_neg_complex"] - exp_cnt),
                    "t_factor_s": st_in["t_total_s"],
                })
            t_inertia = round(time.perf_counter() - ti0, 4)

            Gm_all = V_out.conj().T @ MU
            orth_all = float(np.linalg.norm(Gm_all - np.eye(nev_tot), ord=2))
            all_shifts_exact = bool(
                all(r["mismatch"] == 0 and r["odd"] == 0 and r["n_perturbed"] == 0 for r in scr_records)
                and all(r["mismatch_vs_computed"] == 0 and r["odd"] == 0 and r["n_perturbed"] == 0 for r in claim_inertia)
            )
            certification = {
                "mode": "screening_inertia_and_t15_residuals",
                "claim_inertia": claim_inertia,
                "inertia_audits": scr_records,
                "inertia_summary": {
                    "n_screening_shifts": len(scr_records),
                    "n_claim_shifts": len(claim_inertia),
                    "max_abs_mismatch": int(max(abs(r["mismatch"]) for r in scr_records)),
                    "n_odd": int(sum(1 for r in scr_records + claim_inertia if r["odd"] != 0)),
                    "n_perturbed_total": int(sum(r["n_perturbed"] for r in scr_records + claim_inertia)),
                    "all_shifts_exact": all_shifts_exact,
                    "all_claim_shifts_equal_6": bool(all(r["matches_claim_below_band"] for r in claim_inertia)),
                    "t_inertia_s": t_inertia,
                },
                "m_orthogonality_defect": orth_all,
                "t_certify_s": round(time.perf_counter() - t_cert0, 4),
            }
            qualified_ok = bool(
                mat_info["K_hermitian_raw"]["max_rel_err"] <= TOL_HERM
                and mat_info["M_hermitian_raw"]["max_rel_err"] <= TOL_HERM
                and phase_audit["max_entry_abs_err"] <= 1e-14
                and no_restart_cap_hit
                and all_nr_modes_pass
                and rigid_lam_ok
                and all_shifts_exact
                and orth_all <= TOL_M_ORTH
            )
    finally:
        ps.free()

    # 3. Exact curved-Q2 sphere-core vs. ligament energy decomposition (always computed when decomposer given)
    P_k = model.pairing.prolongation(k_rad)
    U_full = P_k @ V_out
    energy_decomp = decomposer.decompose_modes(U_full, lam_out) if decomposer is not None else None

    result: dict[str, Any] = {
        "k_over_pi": [float(k_pi[0]), float(k_pi[1]), float(k_pi[2])],
        "k_rad": [float(k_rad[0]), float(k_rad[1]), float(k_rad[2])],
        "is_gamma": bool(is_gamma),
        "used_two_shift": bool(used_two_shift),
        "nev_closed": int(nev_tot),
        "n_dofs_reduced": N,
        "sigma_low": float(sigma_low),
        "sigma_gap": float(sigma_gap),
        "stage_low": st1_info,
        "stage_hi": st2_info,
        "n_rhs_solves_total": int(st1_info["n_rhs_solves"] + st2_info["n_rhs_solves"]),
        "no_restart_cap_hit": no_restart_cap_hit,
        "all_nonrigid_modes_pass_t15": all_nr_modes_pass,
        "qualified_ok": qualified_ok,
        "lambda": [float(x) for x in lam_out],
        "f_star": [float(x) for x in f_out],
        "f_kHz": [float(f_star_to_khz(x)) for x in f_out],
        "f6_star": float(f_out[5]),
        "f7_star": float(f_out[6]),
        "f6_kHz": float(f_star_to_khz(f_out[5])),
        "f7_kHz": float(f_star_to_khz(f_out[6])),
        "rel_res_K": [float(x) for x in rel_K],
        "backward_err": [float(x) for x in be],
        "comp_backward_err": [float(x) for x in comp_be],
        "float64_cancel_scale": [float(x) for x in cancel_scale],
        "max_rel_res_K_nonrigid": float(np.max(rel_K[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
        "max_backward_err_nonrigid": float(np.max(be[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
        "max_comp_backward_err_nonrigid": float(np.max(comp_be[nonrigid_mask])) if np.any(nonrigid_mask) else 0.0,
        "rigid_audit": rigid_audit,
        "phase_audit": phase_audit,
        "matrix_info": mat_info,
        "factor_low": fac_low,
        "factor_gap": fac_gap,
        "certification": certification,
        "energy_decomposition": energy_decomp,
        "pardiso_peak_mib": float(max_pardiso_mib),
        "timing_s": {
            "reduce": mat_info["t_reduce_s"],
            "factor_low": fac_low["t_total_s"],
            "factor_gap": fac_gap["t_total_s"],
            "eigensolve": t_eig_total,
            "certify": certification["t_certify_s"],
            "total": round(time.perf_counter() - t_start, 4),
        },
    }
    if return_vectors:
        result["_U_red"] = V_out
        result["_U_full"] = U_full
    return result


def save_level_mesh_metadata(
    level: str,
    bundle: PA12CurvedMeshBundle,
    model: SkfemBlochModel,
    decomposer: PA12EnergyDecomposer,
    out_dir: Path,
) -> Path:
    """Save mesh & DOF metadata and analytic sphere-core vs. ligament masks for T19."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{level}_mesh_meta.npz"
    mesh = bundle.mesh
    basis = model.basis
    pairing = model.pairing
    comp = np.full(basis.N, -1, dtype=np.int8)
    for c_i, ix in enumerate(basis.split_indices()):
        comp[ix] = c_i
    np.savez_compressed(
        path,
        p_q2=np.asarray(mesh.doflocs, dtype=np.float64),
        t_q2=np.asarray(mesh.dofs.element_dofs, dtype=np.int64),
        p_hex8=np.asarray(mesh.p, dtype=np.float64),
        t_hex8=np.asarray(mesh.t, dtype=np.int64),
        basis_doflocs=np.asarray(basis.doflocs, dtype=np.float64),
        basis_element_dofs=np.asarray(basis.element_dofs, dtype=np.int64),
        dof_component=comp,
        master_dofs=np.asarray(pairing.master_dofs, dtype=np.int64),
        slave_dofs=np.asarray(pairing.slave_dofs, dtype=np.int64),
        slave_master_red=np.asarray(pairing.slave_master_red, dtype=np.int64),
        slave_wraps=np.asarray(pairing.slave_wraps, dtype=np.int8),
        elem_region=decomposer.elem_region,
        elem_is_junction=decomposer.elem_is_junction,
        node_region=decomposer.node_region,
        node_is_junction=decomposer.node_is_junction,
        c=np.array([bundle.params.c], dtype=np.float64),
        w=np.array([bundle.params.w], dtype=np.float64),
        nu=np.array([model.nu], dtype=np.float64),
    )
    return path


def save_modal_field(
    level: str,
    k_id: str,
    res: dict[str, Any],
    U_red: np.ndarray,
    U_full: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    """Save M-orthonormal U_red and prolongated U_full (complex128) with sanity checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (np.all(np.isfinite(U_red)) and np.all(np.isfinite(U_full))):
        raise RuntimeError(f"Non-finite entries in modal field {level}/{k_id}")
    path = out_dir / f"{level}_{k_id}.npz"
    ed = res["energy_decomposition"]
    np.savez_compressed(
        path,
        k_over_pi=np.asarray(res["k_over_pi"], dtype=np.float64),
        k_rad=np.asarray(res["k_rad"], dtype=np.float64),
        lam=np.asarray(res["lambda"], dtype=np.float64),
        f_star=np.asarray(res["f_star"], dtype=np.float64),
        f_kHz=np.asarray(res["f_kHz"], dtype=np.float64),
        U_red=np.asarray(U_red, dtype=np.complex128),
        U_full=np.asarray(U_full, dtype=np.complex128),
        T_core_frac=np.asarray(ed["T_core_frac"], dtype=np.float64),
        T_lig_frac=np.asarray(ed["T_lig_frac"], dtype=np.float64),
        T_core_trans_frac=np.asarray(ed["T_core_trans_frac"], dtype=np.float64),
        T_core_rot_frac=np.asarray(ed["T_core_rot_frac"], dtype=np.float64),
        T_core_def_frac=np.asarray(ed["T_core_def_frac"], dtype=np.float64),
    )
    cert = res["certification"]
    orth_def = (
        cert["bracket_summary"]["max_m_orthogonality_defect"]
        if cert["mode"] == "full_t15_brackets"
        else cert["m_orthogonality_defect"]
    )
    return {
        "file": str(path.relative_to(WORK_DIR)).replace("\\", "/"),
        "level": level,
        "k_id": k_id,
        "k_over_pi": res["k_over_pi"],
        "nev_closed": int(res["nev_closed"]),
        "U_red_shape": list(U_red.shape),
        "U_full_shape": list(U_full.shape),
        "m_orthogonality_defect": float(orth_def),
        "all_finite": True,
        "size_bytes": int(path.stat().st_size),
    }


def run_cross_solver_checks(
    model: SkfemBlochModel,
    k_over_pi: np.ndarray,
    primary_res: dict[str, Any],
    run_arpack: bool = False,
) -> dict[str, Any]:
    """T15 Gate S6 independent cross-solver verification at k_over_pi:
      - Independent single-shift BlockKrylovTight config (sigma=-0.20, seed=19, m_krylov_max=8)
      - Optional genuinely separate single-vector ARPACKShiftInvert (tol=1e-13, audited by inertia)
    """
    k_rad = np.asarray(k_over_pi, dtype=np.float64) * np.pi
    is_gamma = is_gamma_wavevector(k_rad)
    K, M, _ = model.reduced_matrices(k_rad)
    nev = int(primary_res["nev_closed"])
    lam_p = np.asarray(primary_res["lambda"], dtype=np.float64)
    f_p = np.asarray(primary_res["f_star"], dtype=np.float64)
    nr = (f_p > RIGID_F_TOL) if is_gamma else np.ones(nev, dtype=bool)
    opt = nr & (lam_p >= 0.05)

    alt = block_krylov_tight(
        K, M, nev=nev, nu=model.nu, k_rad=k_rad,
        sigma=-0.20, solver_name="BlockShiftInvertAlt",
        m_krylov_max=8, max_restarts=50, seed=19,
        auto_close_top_cluster=False,
    )
    lam_a = np.asarray(alt["lambda"], dtype=np.float64)
    f_a = np.asarray(alt["f_star"], dtype=np.float64)
    d_lam_alt = float(np.max(np.abs(lam_p - lam_a)))
    d_opt_rel_f_alt = float(np.max(np.abs(f_p[opt] - f_a[opt]) / f_p[opt])) if np.any(opt) else 0.0
    alt_pass = bool(
        alt["stop_reason"] != "max_restarts"
        and d_lam_alt <= TOL_CROSS_LAM
        and d_opt_rel_f_alt <= TOL_CROSS_OPT_REL_F
    )
    out: dict[str, Any] = {
        "k_over_pi": [float(x) for x in k_over_pi],
        "nev": nev,
        "alt_block_krylov": {
            "sigma": -0.20,
            "seed": 19,
            "m_krylov_max": 8,
            "stop_reason": alt["stop_reason"],
            "restarts": int(alt["restarts"]),
            "n_rhs_solves": int(alt["n_rhs_solves"]),
            "max_abs_lam_diff": d_lam_alt,
            "max_opt_rel_f_diff": d_opt_rel_f_alt,
            "max_rel_res_K_nonrigid": float(alt["max_rel_res_K_nonrigid"]),
            "max_backward_err_nonrigid": float(alt["max_backward_err_nonrigid"]),
            "t_total_s": alt["timing_s"]["total"],
            "pass": alt_pass,
        },
    }

    if run_arpack:
        arp = arpack_shift_invert(
            K, M, nev=nev, nu=model.nu, k_rad=k_rad,
            sigma=-0.20, tol=1e-13, seed=13,
        )
        lam_r = np.asarray(arp["lambda"], dtype=np.float64)
        f_r = np.asarray(arp["f_star"], dtype=np.float64)
        # Audit ARPACK counts against primary inertia shifts if available
        arp_inertia_mm = 0
        cert = primary_res["certification"]
        for rec in cert.get("inertia_audits", []):
            cnt_arp = int(np.sum(lam_r < rec["sigma"]))
            arp_inertia_mm = max(arp_inertia_mm, abs(int(rec["n_neg_complex"]) - cnt_arp))
        d_lam_arp = float(np.max(np.abs(lam_p - lam_r)))
        d_opt_rel_f_arp = float(np.max(np.abs(f_p[opt] - f_r[opt]) / f_p[opt])) if np.any(opt) else 0.0
        arp_pass = bool(
            arp_inertia_mm == 0
            and d_lam_arp <= TOL_CROSS_LAM
            and d_opt_rel_f_arp <= TOL_CROSS_OPT_REL_F
        )
        out["arpack_shift_invert"] = {
            "sigma": -0.20,
            "seed": 13,
            "tol": 1e-13,
            "n_op_solves": int(arp["n_op_solves"]),
            "inertia_max_abs_mismatch": int(arp_inertia_mm),
            "max_abs_lam_diff": d_lam_arp,
            "max_opt_rel_f_diff": d_opt_rel_f_arp,
            "max_rel_res_K_nonrigid": float(arp["max_rel_res_K_nonrigid"]),
            "max_backward_err_nonrigid": float(arp["max_backward_err_nonrigid"]),
            "t_total_s": arp["timing_s"]["total"],
            "pass": arp_pass,
        }
    return out
