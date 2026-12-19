"""Core utilities, read-only model builders, predetermined domain constructors,
frozen margin tables, and canonical T21 pencil certification wrappers.

Strictly isolated under work/tasks/T21/. Never writes outside work/tasks/T21/.
Imports T01, T03, T14, T15, T20, and parent-repo `amm` strictly read-only with
bytecode writing disabled (`sys.dont_write_bytecode = True`).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import scipy.sparse as sp

T21_DIR = Path(__file__).resolve().parent
WORK_DIR = T21_DIR.parent.parent
T01_DIR = WORK_DIR / "tasks" / "T01"
T03_DIR = WORK_DIR / "tasks" / "T03"
T14_DIR = WORK_DIR / "tasks" / "T14"
T15_DIR = WORK_DIR / "tasks" / "T15"
T20_DIR = WORK_DIR / "tasks" / "T20"
REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")
INP_DIR = REPO_ROOT / "results" / "verification" / "dolfinx" / "inputs"
RAW_DFX_DIR = REPO_ROOT / "results" / "verification" / "dolfinx" / "raw"

for _p in (str(T01_DIR), str(T14_DIR), str(T15_DIR), str(T20_DIR), str(T03_DIR), str(T21_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skfem_bloch as sb  # noqa: E402
import box_mesh  # noqa: E402
import t15_solvers as t15  # noqa: E402
import t20_core as core20  # noqa: E402
import t20_archive as arch20  # noqa: E402
import run_q2_references as rqr03  # noqa: E402

PLAN_FILE = T21_DIR / "ANALYSIS_PLAN.md"
EXPECTED_PLAN_SHA256 = "526cc4d5e32287395d8cdfcc159dd5c4a8d129e1127676616188fed181c3d67f"

P1_CASES = [
    "ho_cb_c0.6191_w0.0657_nu0.3",
    "ho_cb_c0.639_w0.0667_nu0.3",
    "ho_cb_c0.4759_w0.0613_nu0.3",
    "eng_316L_cb_c0.787_w0.06",
]
P1_SUB_IDS = {
    "ho_cb_c0.6191_w0.0657_nu0.3": "P1a",
    "ho_cb_c0.639_w0.0667_nu0.3": "P1b",
    "ho_cb_c0.4759_w0.0613_nu0.3": "P1c",
    "eng_316L_cb_c0.787_w0.06": "P1d",
}
P1_LADDER = [2, 3, 4]

# Frozen Section 5 baseline M_eff (strictest across h_geom / h_dof) for screening threshold Delta_screen
P1_BASELINE_MEFF: dict[str, dict[str, float]] = {
    "ho_cb_c0.6191_w0.0657_nu0.3": {"lo": 0.001036, "hi": 0.017436},
    "ho_cb_c0.639_w0.0667_nu0.3": {"lo": 0.001118, "hi": 0.020128},
    "ho_cb_c0.4759_w0.0613_nu0.3": {"lo": 0.000698, "hi": 0.006070},
    "eng_316L_cb_c0.787_w0.06": {"lo": 0.002127, "hi": 8.257e-5},
}

# For P2 thin-bar voxel meshes, governing M_eff uses ho_cb_c0.6191 Q2 reference & tight pmax=1 m4 margin
P2_SCREEN_MEFF = {"lo": 0.001036, "hi": 0.003469}

THINBAR_CASE = "ho_cb_c0.6191_w0.0657_nu0.3"
THINBAR_SPEC = {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.6191, "w": 0.0657}}
THINBAR_NU = 0.3
THINBAR_NB = 6

VERTICES_4 = [
    ("Gamma", np.pi * np.array([0.0, 0.0, 0.0], dtype=np.float64)),
    ("X", np.pi * np.array([1.0, 0.0, 0.0], dtype=np.float64)),
    ("M", np.pi * np.array([1.0, 1.0, 0.0], dtype=np.float64)),
    ("R", np.pi * np.array([1.0, 1.0, 1.0], dtype=np.float64)),
]

OVERALL_COMPUTE_CAP_S = 52200.0  # 14.5 h
PER_PENCIL_CAP_S = 2700.0  # 45 min
METHOD_A_MAX_NDOF = 100000  # P1 m=4 is 69,474 (Method A); P2 n=40 <= 61,974 (Method A); P2 n=60 >= 182,682 (Method B)

# Re-export verified T20 helpers
save_checkpoint_atomic = core20.save_checkpoint_atomic
load_checkpoint = core20.load_checkpoint
memory_snapshot = core20.memory_snapshot
check_ram_gate = core20.check_ram_gate
free_gc = core20.free_gc


def verify_plan_sha256() -> str:
    h = hashlib.sha256(PLAN_FILE.read_bytes()).hexdigest()
    if h != EXPECTED_PLAN_SHA256:
        raise RuntimeError(f"ANALYSIS_PLAN.md sha256 mismatch: {h} != {EXPECTED_PLAN_SHA256}")
    return h


def k_label(k_rad: np.ndarray) -> str:
    return rqr03.k_label(np.asarray(k_rad, dtype=np.float64))


def k_tag(k_rad: np.ndarray) -> str:
    return arch20.k_key_str(np.asarray(k_rad, dtype=np.float64))


def is_real_vertex_k(k_rad: np.ndarray) -> bool:
    return arch20.is_real_vertex_k(np.asarray(k_rad, dtype=np.float64))


def delta_screen(f_val: float, m_eff: float) -> float:
    """Section 4.3 proximity margin: max(1e-5 * f*, 0.005 * M_eff)."""
    return float(max(1e-5 * abs(float(f_val)), 0.005 * float(m_eff)))


# ---------------------------------------------------------------------------
# Stratum P1: Synchronized (2,3,4) Conforming Q2 Box Reference Model & Domain
# ---------------------------------------------------------------------------
def load_p1_case_spec(case: str) -> dict[str, Any]:
    raw_t03 = json.loads((T03_DIR / "q2_raw" / f"{case}.json").read_text(encoding="utf-8"))
    inp = json.loads((INP_DIR / f"{case}.json").read_text(encoding="utf-8"))
    ks_amm = [np.asarray(k, dtype=np.float64) for k in (inp["ks"]["path"] + inp["ks"]["interior"] + inp["ks"]["adversarial"])]
    ks_dfx_search = [
        np.asarray(k, dtype=np.float64)
        for k in json.loads((RAW_DFX_DIR / case / "ks_dfx.json").read_text(encoding="utf-8"))
    ]
    ks_carried = [np.asarray(r["k"], dtype=np.float64) for r in raw_t03["levels"]["2"]["records"]]
    # Put S_carried first so indices 0..len(ks_carried)-1 match S_carried exactly,
    # followed by all unique remaining wave vectors in S_dense(c)
    s_dense = rqr03.dedup_ks(
        ks_carried
        + list(rqr03.kpath(8))
        + list(rqr03.ibz_interior(40, seed=20261211))
        + ks_amm
        + ks_dfx_search,
        tol=1e-6,
    )
    # Cross-check set cardinality against T03 ordering
    s_dense_alt = rqr03.dedup_ks(
        list(rqr03.kpath(8))
        + list(rqr03.ibz_interior(40, seed=20261211))
        + ks_amm
        + ks_dfx_search
        + ks_carried,
        tol=1e-6,
    )
    assert len(s_dense) == len(s_dense_alt), f"S_dense cardinality mismatch for {case}: {len(s_dense)} vs {len(s_dense_alt)}"

    return {
        "case": case,
        "sub_id": P1_SUB_IDS[case],
        "c": float(raw_t03["c"]),
        "w": float(raw_t03["w"]),
        "nu": float(raw_t03["nu"]),
        "below_band": int(raw_t03["below_band"]),
        "ks_carried": ks_carried,
        "ks_dense": s_dense,
        "n_carried": len(ks_carried),
        "n_dense": len(s_dense),
        "n_extra": len(s_dense) - len(ks_carried),
        "raw_t03": raw_t03,
        "m_eff_baseline": dict(P1_BASELINE_MEFF[case]),
    }


class SyncBoxQ2Model:
    """Exact synchronized canonical breakpoint-aligned Q2 hex27 Bloch model matching T03."""

    def __init__(self, c: float, w: float, m_bar: int, nu: float):
        t0 = time.perf_counter()
        self.c = float(c)
        self.w = float(w)
        self.m_bar = int(m_bar)
        self.nu = float(nu)
        self.mesh, self.spacings = box_mesh.make_cube_bars_mesh(self.c, self.w, self.m_bar, shift_mode="canonical")
        self.model = sb.SkfemBlochModel(self.mesh, element_kind="hex2", nu=self.nu, intorder=5)
        self.density = float(self.c ** 3 + 3.0 * (1.0 - self.c) * (self.w ** 2))
        self.setup_info = {
            "model": "sync_Q2_hex27",
            "c": self.c,
            "w": self.w,
            "m_bar": self.m_bar,
            "nu": self.nu,
            "n_elements_total": int(self.mesh.nelements),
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
        K_raw, M_raw, raw_info = self.model.reduced_matrices(np.asarray(k_rad, dtype=np.float64))
        K, M, sym_info = t15.symmetrize_pencil(K_raw, M_raw)
        mat_info = dict(raw_info)
        mat_info.update(sym_info)
        mat_info["density"] = self.density
        mat_info["t_reduce_s"] = round(time.perf_counter() - t0, 4)
        return K, M, mat_info


# ---------------------------------------------------------------------------
# Stratum P2: Controlled Thin-Bar Voxel Model & Predetermined S_vox Domain
# ---------------------------------------------------------------------------
def load_t20_w3_pencil_coverage() -> dict[tuple[int, float], dict[str, list[np.ndarray]]]:
    """Load exact per-pencil T20 W3a coverage (solved vs inertia-excluded wave vectors)
    from read-only tasks/T20/checkpoints/W3/ho_cb_c0.6191_w0.0657_nu0.3_amm_*.json."""
    w3_dir = T20_DIR / "checkpoints" / "W3"
    coverage: dict[tuple[int, float], dict[str, list[np.ndarray]]] = {}
    for p in sorted(w3_dir.glob(f"{THINBAR_CASE}_amm_n*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        n = int(d["level"])
        ph = float(d["phase"])
        sk = d.get("solved_k", {})
        ek = d.get("excluded_k", {})
        s_list = list(sk.values()) if isinstance(sk, dict) else list(sk)
        e_list = list(ek.values()) if isinstance(ek, dict) else list(ek)
        coverage[(n, ph)] = {
            "solved_k_over_pi": [np.asarray(x["k_over_pi"] if isinstance(x, dict) else x, dtype=np.float64) for x in s_list],
            "excluded_k_over_pi": [np.asarray(x["k_over_pi"] if isinstance(x, dict) else x, dtype=np.float64) for x in e_list],
        }
    return coverage


def classify_t20_w3_pencil_overlap(
    n: int,
    phase: float,
    sampling_mode: str | None,
    element: str,
    k_over_pi: np.ndarray | list[float],
    coverage: dict[tuple[int, float], dict[str, list[np.ndarray]]] | None = None,
    tol: float = 1e-6,
) -> str:
    """Classify a P2 thin-bar voxel pencil against actual T20 W3a checkpoints:
      - 'prior_t20_solved': eigensolved in T20 W3a
      - 'prior_t20_inertia_excluded': Sylvester inertia-excluded (never eigensolved) in T20 W3a
      - 'none': no prior T20 W3a coverage
    """
    if sampling_mode != "default" or element != "hex8i":
        return "none"
    if coverage is None:
        coverage = load_t20_w3_pencil_coverage()
    cov_entry = coverage.get((int(n), float(phase)))
    if cov_entry is None:
        return "none"
    k_arr = np.asarray(k_over_pi, dtype=np.float64)
    if any(float(np.linalg.norm(k_arr - q)) <= tol for q in cov_entry["solved_k_over_pi"]):
        return "prior_t20_solved"
    if any(float(np.linalg.norm(k_arr - q)) <= tol for q in cov_entry["excluded_k_over_pi"]):
        return "prior_t20_inertia_excluded"
    return "none"


def load_p2_spec() -> dict[str, Any]:
    tb = json.loads((T03_DIR / "thinbar_diagnosis.json").read_text(encoding="utf-8"))
    inp = json.loads((INP_DIR / f"{THINBAR_CASE}.json").read_text(encoding="utf-8"))
    ks_amm = [np.asarray(k, dtype=np.float64) for k in (inp["ks"]["path"] + inp["ks"]["interior"] + inp["ks"]["adversarial"])]
    q2_raw = json.loads((T03_DIR / "q2_raw" / f"{THINBAR_CASE}.json").read_text(encoding="utf-8"))
    ks_q2_carried = [np.asarray(r["k"], dtype=np.float64) for r in q2_raw["levels"]["2"]["records"]]

    vert_ks = [v for _, v in VERTICES_4]
    s_vox = rqr03.dedup_ks(vert_ks + ks_amm + ks_q2_carried, tol=1e-6)
    s_vox_alt = rqr03.dedup_ks(ks_amm + ks_q2_carried, tol=1e-6)
    assert len(s_vox) == len(s_vox_alt) == 39, f"S_vox cardinality mismatch: {len(s_vox)} vs {len(s_vox_alt)}"

    # Mark which k in S_vox belong to archived K_amm,37
    k37_flags = [any(np.linalg.norm(k - q) <= 1e-6 for q in ks_amm) for k in s_vox]
    t20_cov = load_t20_w3_pencil_coverage()

    runs_list = []
    for run_key, r in tb["runs"].items():
        n = int(r["n"])
        ph = float(r["phase"])
        smode = str(r["sampling_mode"])
        s_val = int(r["s"])
        elem = str(r["element"])
        # Mesh-level membership in T20 W3a (exact pencil coverage is checked per (n, phase, k) via t20_cov)
        is_t20_mesh_overlap = bool(smode == "default" and elem == "hex8i" and (n, ph) in t20_cov)
        runs_list.append(
            {
                "run_key": run_key,
                "n": n,
                "phase": ph,
                "sampling_mode": smode,
                "s": s_val,
                "nf": int(r["nf"]),
                "element": elem,
                "ndof": int(r["ndof"]),
                "ne": int(r["ne"]),
                "density": float(r["density"]),
                "voxel_counts": r["voxel_counts"],
                "prior_T20_mesh_overlap": is_t20_mesh_overlap,
                "t03_run": r,
            }
        )

    return {
        "case": THINBAR_CASE,
        "nu": THINBAR_NU,
        "below_band": THINBAR_NB,
        "ks_amm37": ks_amm,
        "ks_vox": s_vox,
        "ks_vox_in_amm37": k37_flags,
        "t20_w3_coverage": t20_cov,
        "runs": runs_list,
        "runs_by_key": {x["run_key"]: x for x in runs_list},
        "thinbar_t03": tb,
    }


def voxelize_thinbar(n: int, phase: float, s: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read-only exact replica of T03's voxelize_with_s on ho_cb_c0.6191_w0.0657_nu0.3."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    from amm import geometry as amm_geom  # noqa: E402

    nf = int(n * s)
    sub, s_ret = amm_geom._fine_coverage(
        THINBAR_SPEC["family"],
        THINBAR_SPEC["kind"],
        int(n),
        offset_voxels=0.0,
        nf=nf,
        shift=float(phase) / int(n),
        **THINBAR_SPEC["params"],
    )
    assert int(s_ret) == int(s)
    cov, sub6, info = amm_geom._finish(sub, int(n))
    if int(s) == int(amm_geom.supersample(int(n))):
        cov_ref, sub_ref, _ = amm_geom.design_cell(THINBAR_SPEC, int(n), phase=float(phase))
        assert np.array_equal(cov, cov_ref), f"cov mismatch vs design_cell at n={n}, phase={phase}"
        assert np.array_equal(sub6, sub_ref), f"sub mismatch vs design_cell at n={n}, phase={phase}"
    return cov, sub6, info


class ThinBarVoxelModel:
    """Exact read-only voxel Bloch model matching T03 run_thinbar_diagnosis.py."""

    def __init__(
        self,
        n: int,
        phase: float,
        s: int,
        element: str,
        cov: np.ndarray | None = None,
        sub6: np.ndarray | None = None,
        info: dict[str, Any] | None = None,
    ):
        t0 = time.perf_counter()
        if str(REPO_ROOT) not in sys.path:
            sys.path.append(str(REPO_ROOT))
        from amm import fem as amm_fem  # noqa: E402

        self.n = int(n)
        self.phase = float(phase)
        self.s = int(s)
        self.element = str(element)
        self.nu = THINBAR_NU
        if cov is None or sub6 is None:
            cov, sub6, info = voxelize_thinbar(self.n, self.phase, self.s)
        self.cov = cov
        self.sub6 = sub6
        self.mesh = amm_fem.build_mesh(cov, sub=sub6, nu=self.nu, element=self.element)
        self.density = float(self.mesh.density)
        self.n_full = int(np.sum(cov >= 1.0 - 1e-12))
        self.n_partial = int(np.sum((cov > 0.0) & (cov < 1.0 - 1e-12)))
        self.n_absent = int(np.sum(cov <= 0.0))
        self.setup_info = {
            "model": f"amm_{self.element}",
            "n": self.n,
            "phase": self.phase,
            "s": self.s,
            "element": self.element,
            "nu": self.nu,
            "ne": int(self.mesh.ne),
            "ndof": int(self.mesh.ndof),
            "density": self.density,
            "n_full": self.n_full,
            "n_partial": self.n_partial,
            "n_absent": self.n_absent,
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
        K, M, sym_info = t15.symmetrize_pencil(K_raw, M_raw)
        mat_info = dict(sym_info)
        mat_info["density"] = self.density
        mat_info["t_reduce_s"] = round(time.perf_counter() - t0, 4)
        return K, M, mat_info


def verify_voxel_identity_against_t03(model: ThinBarVoxelModel, t03_run: dict[str, Any]) -> dict[str, Any]:
    wc = t03_run["voxel_counts"]["whole_cell"]
    d_diff = abs(model.density - float(t03_run["density"]))
    ok = bool(
        model.mesh.ndof == int(t03_run["ndof"])
        and model.mesh.ne == int(t03_run["ne"])
        and model.n_full == int(wc["n_full"])
        and model.n_partial == int(wc["n_partial"])
        and model.n_absent == int(wc["n_absent"])
        and d_diff <= 1e-14
    )
    if not ok:
        raise RuntimeError(
            f"Voxel identity mismatch vs T03: ndof={model.mesh.ndof}/{t03_run['ndof']}, "
            f"ne={model.mesh.ne}/{t03_run['ne']}, full/part/abs=({model.n_full},{model.n_partial},{model.n_absent})/"
            f"({wc['n_full']},{wc['n_partial']},{wc['n_absent']}), d_diff={d_diff}"
        )
    return {"exact_match": True, "density_abs_diff": float(d_diff)}


def verify_hex8_hex8i_partial_parity(m_8i: ThinBarVoxelModel, m_8: ThinBarVoxelModel) -> dict[str, Any]:
    assert np.array_equal(m_8i.mesh.mask, m_8.mesh.mask)
    assert np.array_equal(m_8i.mesh.weights, m_8.mesh.weights)
    assert m_8i.mesh.ndof == m_8.mesh.ndof and m_8i.mesh.ne == m_8.mesh.ne
    part_idx = np.flatnonzero(m_8i.mesh.weights < 1.0 - 1e-12)
    max_dk_part = float(np.max(np.abs(m_8i.mesh.Ke[part_idx] - m_8.mesh.Ke[part_idx]))) if len(part_idx) else 0.0
    max_dm_part = float(np.max(np.abs(m_8i.mesh.Me[part_idx] - m_8.mesh.Me[part_idx]))) if len(part_idx) else 0.0
    max_dm_all = float(np.max(np.abs(m_8i.mesh.Me - m_8.mesh.Me)))
    assert max_dk_part == 0.0 and max_dm_part == 0.0 and max_dm_all == 0.0
    return {
        "n_partial_checked": int(len(part_idx)),
        "max_abs_diff_Ke_partial": max_dk_part,
        "max_abs_diff_Me_partial": max_dm_part,
        "max_abs_diff_Me_all": max_dm_all,
        "bit_identical": True,
    }


# ---------------------------------------------------------------------------
# Canonical T21 Pencil Solver & Record Packager
# ---------------------------------------------------------------------------
def _extract_t03_side(t03_rec: dict[str, Any] | None, side: str) -> dict[str, Any]:
    if t03_rec is None:
        return {"f_t03": None, "lam_t03": None, "rel_res_K_t03": None, "parlett_df_t03": None}
    res_block = t03_rec.get(f"residuals_{side}") or {}
    rr_list = res_block.get("rel_res_K") or []
    pd_list = res_block.get("parlett_df") or []
    return {
        "f_t03": float(t03_rec[f"f_band_{side}"]),
        "lam_t03": float(t03_rec[f"lam_band_{side}"]),
        "rel_res_K_t03": float(rr_list[0]) if rr_list else None,
        "parlett_df_t03": float(pd_list[0]) if pd_list else None,
    }


def solve_and_package_pencil(
    *,
    stratum: str,
    case: str,
    model_name: str,
    level: int,
    phase: float,
    sampling_mode: str | None,
    s_val: int | None,
    element: str,
    k_rad: np.ndarray,
    k_index: int,
    k_label_str: str,
    nu: float,
    below_band: int,
    model: Any,
    t03_rec: dict[str, Any] | None,
    m_eff_lo: float,
    m_eff_hi: float,
    prior_t20_overlap: bool = False,
    f_lo_hint: float | None = None,
    f_hi_hint: float | None = None,
    time_cap_s: float = PER_PENCIL_CAP_S,
    use_real_fastpath: bool = False,
) -> dict[str, Any]:
    """Assemble pencil, verify Hermitian symmetry <= 1e-14, solve via Method A (N<=100k) or Method B (N>100k),
    and return canonical T21 checkpoint record.

    Real-symmetric N x N fast path defaults strictly to False because the frozen Stage 0
    unscaled |dlam| <= 1e-13 prerequisite failed on 3/6 checks; all production solves therefore
    use the canonical T15-qualified complex-2N formulation unconditionally."""
    ok_ram, snap = check_ram_gate(f"{stratum}_{case}_L{level}_k{k_index}")
    if not ok_ram:
        return {
            "stratum": stratum,
            "case": case,
            "model": model_name,
            "level": int(level),
            "phase": float(phase),
            "sampling_mode": sampling_mode,
            "s": s_val,
            "element": element,
            "k_index": int(k_index),
            "k_label": k_label_str,
            "k_rad": [float(x) for x in k_rad],
            "k_over_pi": [float(x / np.pi) for x in k_rad],
            "prior_T20_checker_overlap": bool(prior_t20_overlap),
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": f"ram_gate:{snap}",
        }

    K, M, mat_info = model.reduced_matrices(k_rad)
    N = int(K.shape[0])
    k_herm_rel = float(mat_info["K_hermitian_raw"]["max_rel_err"])
    m_herm_rel = float(mat_info["M_hermitian_raw"]["max_rel_err"])
    herm_ok = bool(k_herm_rel <= 1e-14 and m_herm_rel <= 1e-14)
    E_rig = model.rigid_translation_basis()

    if N <= METHOD_A_MAX_NDOF:
        res = core20.solve_and_certify_method_a(
            K,
            M,
            nev=int(below_band) + 4,
            nu=float(nu),
            k_rad=np.asarray(k_rad, dtype=np.float64),
            E_rig=E_rig,
            expected_rigid_mass_vol=float(mat_info["density"]),
            use_real_fastpath=bool(use_real_fastpath),
            time_cap_s=time_cap_s,
        )
    else:
        # Method B for n=60 voxel meshes
        if t03_rec is not None:
            f_lo_h = float(t03_rec["f_band_lo"])
            f_hi_h = float(t03_rec["f_band_hi"])
            lam_lo_h = float(t03_rec["lam_band_lo"])
            lam_hi_h = float(t03_rec["lam_band_hi"])
        else:
            f_lo_h = float(f_lo_hint if f_lo_hint is not None else 0.11)
            f_hi_h = float(f_hi_hint if f_hi_hint is not None else 0.58)
            lam_lo_h = float(sb.f_star_to_sigma(f_lo_h, nu))
            lam_hi_h = float(sb.f_star_to_sigma(f_hi_h, nu))
        f_mid = 0.5 * (f_lo_h + f_hi_h)
        sig_lo_t = float(sb.f_star_to_sigma(min(f_mid, f_lo_h * 1.15 + 0.01), nu))
        sig_hi_t = float(sb.f_star_to_sigma(max(f_mid, f_hi_h * 0.92), nu))
        targets = [
            {
                "band_1based": int(below_band),
                "side": "below",
                "lam_hint": lam_lo_h,
                "sigma_hint": sig_lo_t,
                "m_eff": float(m_eff_lo),
            },
            {
                "band_1based": int(below_band) + 1,
                "side": "above",
                "lam_hint": lam_hi_h,
                "sigma_hint": sig_hi_t,
                "m_eff": float(m_eff_hi),
            },
        ]
        res = core20.solve_and_certify_method_b(
            K,
            M,
            nu=float(nu),
            k_rad=np.asarray(k_rad, dtype=np.float64),
            targets=targets,
            use_real_fastpath=bool(use_real_fastpath),
            use_b1_mass_solve=True,
            time_cap_s=time_cap_s,
            E_rig=E_rig,
            expected_rigid_mass_vol=float(mat_info["density"]),
        )

    del K, M
    free_gc()

    if res.get("status") == "unresolved_infeasible":
        return {
            "stratum": stratum,
            "case": case,
            "model": model_name,
            "level": int(level),
            "phase": float(phase),
            "sampling_mode": sampling_mode,
            "s": s_val,
            "element": element,
            "ndof": N,
            "k_index": int(k_index),
            "k_label": k_label_str,
            "k_rad": [float(x) for x in k_rad],
            "k_over_pi": [float(x / np.pi) for x in k_rad],
            "prior_T20_checker_overlap": bool(prior_t20_overlap),
            "qualified": False,
            "status": "unresolved_infeasible",
            "reason": res.get("reason"),
            "mat_info": mat_info,
        }

    mb_lo = core20.extract_mode_record(res, int(below_band))
    mb_hi = core20.extract_mode_record(res, int(below_band) + 1)

    def _side(side_name: str, b1: int, mb: dict[str, Any]) -> dict[str, Any]:
        t03_s = _extract_t03_side(t03_rec, side_name)
        f_c = float(mb["f_star"])
        f_lo = mb["certified_f_star_lo"]
        f_hi = float(mb["certified_f_star_hi"])
        f_t03 = t03_s["f_t03"]
        if f_t03 is not None:
            df_signed = float(f_c - f_t03)
            df_abs_max = float(max(abs(f_hi - f_t03), abs(f_lo - f_t03))) if f_lo is not None else float(abs(f_hi - f_t03))
        else:
            df_signed = None
            df_abs_max = None
        return {
            "band_1based": int(b1),
            "cluster_multiplicity": int(mb["cluster_multiplicity"]),
            "f_t03": f_t03,
            "lam_t03": t03_s["lam_t03"],
            "rel_res_K_t03": t03_s["rel_res_K_t03"],
            "parlett_df_t03": t03_s["parlett_df_t03"],
            "f_cert": f_c,
            "f_lo_cert": float(f_lo) if f_lo is not None else None,
            "f_hi_cert": f_hi,
            "u_idx": float(mb["certified_f_star_halfwidth"]) if mb["certified_f_star_halfwidth"] is not None else None,
            "lam_cert": float(mb["lam"]),
            "lam_lo_cert": float(mb["certified_lam_lo"]),
            "lam_hi_cert": float(mb["certified_lam_hi"]),
            "positive_lower_bound_validated": bool(mb["positive_lower_bound_validated"]),
            "rel_res_K": float(mb["rel_res_K"]),
            "backward_err": float(mb["backward_err"]),
            "comp_backward_err": float(mb["comp_backward_err"]),
            "float64_cancel_scale": float(mb["float64_cancel_scale"]),
            "m_solve_rel_res": float(mb["m_solve_rel_res"]) if mb.get("m_solve_rel_res") is not None else None,
            "delta_lam_cert": float(mb["delta_lam_cert"]) if mb.get("delta_lam_cert") is not None else None,
            "df_signed": df_signed,
            "df_abs_max": df_abs_max,
            "certified": bool(mb.get("certified", False)),
        }

    lo_e = _side("lo", int(below_band), mb_lo)
    hi_e = _side("hi", int(below_band) + 1, mb_hi)

    # Extract concise inertia & stiffness-spectrum audit summary
    is_method_b = str(res.get("method", "")).startswith("MethodB")
    if is_method_b:
        spec_audit = res.get("stiffness_spectrum_audit")
        spec_ok = bool(spec_audit and spec_audit.get("passed"))
        m_spd_ok = bool(res.get("M_spd_inertia", {}).get("is_spd"))
        n_odd = 0
        n_pert = int(res.get("M_spd_inertia", {}).get("n_perturbed", 0))
        all_inertia_exact = bool(all(t.get("inertia_exact", False) for t in res.get("targets", [])))
    else:
        cert = res["certification"]
        spec_audit = {
            "is_gamma": bool(cert["rigid_audit"]["is_gamma"]),
            "passed": bool(res.get("gamma_rigid_ok") and cert["inertia_summary"]["all_shifts_exact"]),
            "rigid_audit": cert["rigid_audit"],
            "below_spectrum_inertia": cert["inertia_audits"][0],
        }
        spec_ok = bool(spec_audit["passed"])
        m_spd_ok = bool(cert["M_spd_inertia"]["is_spd"])
        n_odd = int(cert["inertia_summary"]["n_odd"])
        n_pert = int(cert["inertia_summary"]["n_perturbed_total"]) + int(cert["M_spd_inertia"]["n_perturbed"])
        all_inertia_exact = bool(cert["inertia_summary"]["all_shifts_exact"])

    # Note: for Method A on general k, res["qualified"] already requires converged_strict, all_nr_tol_ok,
    # gamma_rigid_ok, M_spd_ok, all_shifts_exact, all_nonrigid_clusters_contained.
    qualified = bool(
        herm_ok
        and m_spd_ok
        and spec_ok
        and res.get("qualified")
        and lo_e["certified"]
        and hi_e["certified"]
        and n_odd == 0
        and n_pert == 0
    )

    return {
        "stratum": stratum,
        "case": case,
        "model": model_name,
        "level": int(level),
        "phase": float(phase),
        "sampling_mode": sampling_mode,
        "s": s_val,
        "element": element,
        "nu": float(nu),
        "below_band": int(below_band),
        "ndof": N,
        "k_index": int(k_index),
        "k_label": k_label_str,
        "k_rad": [float(x) for x in k_rad],
        "k_over_pi": [float(x / np.pi) for x in k_rad],
        "prior_T20_checker_overlap": bool(prior_t20_overlap),
        "method": res.get("method"),
        "qualified": qualified,
        "herm_ok": herm_ok,
        "M_spd_ok": m_spd_ok,
        "stiffness_spectrum_ok": spec_ok,
        "all_inertia_exact": all_inertia_exact,
        "n_odd": n_odd,
        "n_perturbed": n_pert,
        "stiffness_spectrum_audit": spec_audit,
        "lo": lo_e,
        "hi": hi_e,
        "max_pardiso_peak_mib": float(res.get("max_pardiso_peak_mib", 0.0)),
        "time_s": float(res.get("timing_s", {}).get("total", 0.0)),
        "mat_info": {
            "K_herm_rel_err": k_herm_rel,
            "M_herm_rel_err": m_herm_rel,
            "K_herm_post_rel_err": float(mat_info["K_hermitian_post"]["max_rel_err"]),
            "M_herm_post_rel_err": float(mat_info["M_hermitian_post"]["max_rel_err"]),
            "density": float(mat_info["density"]),
            "t_reduce_s": float(mat_info["t_reduce_s"]),
        },
        "mem_post": res.get("mem_post"),
    }
