"""Shared numerical utilities for T02 confirmatory wave-vector and shifted-grid audit.

Strictly read-only access to the parent repository C:/AI/AgenticMetamaterials/.
Uses amm.certify._mesh, amm.bloch.InertiaCounter, amm.bloch.f_to_sigma, amm.bloch.c_t.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure parent repo is importable read-only without modifying it
REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Set MKL defaults before importing amm / numpy / scipy / torch
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

import amm  # noqa: E402
from amm import _runtime, bloch, certify, fem, geometry  # noqa: E402
from amm.pardiso import Pardiso  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import LinearOperator, eigsh  # noqa: E402

T02_DIR = Path(r"C:\AI\AgenticMetamaterials\ADES_R1\revision_round1\work\tasks\T02")
CKPT_DIR = T02_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
VERIF_DIR = REPO_ROOT / "results" / "verification"

# Frozen full-precision specs and baselines from ANALYSIS_PLAN.md Section 2.2
FROZEN_CASES = {
    "sl_exact": {
        "spec": {"family": "resonator", "kind": "sphere_ligaments", "params": {"c": 0.356522, "w": 0.108696}},
        "nu": 0.3,
        "n": 20,
        "below_band": 6,
        "claim": [0.3915801274681585, 0.44515648293663895],
        "safe": [0.20246762777916202, 0.8227002446137643],
        "archived_37pt_edges": [0.196116915907685, 0.9193961451142513],
        "archived_cert_path": str(VERIF_DIR / "v1b" / "thin_sl_c0.357_w0.109_nu0.3_amm.json"),
    },
    "sl_rounded": {
        "spec": {"family": "resonator", "kind": "sphere_ligaments", "params": {"c": 0.357, "w": 0.109}},
        "nu": 0.3,
        "n": 20,
        "below_band": 6,
        "claim": [0.3915801274681585, 0.44515648293663895],
        "safe": None,
        "historical_rounded_R": 0.19670124702310876,
    },
    "cb_06875_n20": {
        "spec": {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.6875, "w": 0.2229}},
        "nu": 0.3,
        "n": 20,
        "below_band": 6,
        "claim": [0.49172850147591773, 0.6476513838281936],
        "safe": [0.34868834051520625, 0.6830589896687653],
        "archived_37pt_edges": [0.3353383811929378, 0.6964837841865792],
        "archived_cert_path": str(VERIF_DIR / "v21_heldout" / "certs" / "ho_cb_c0.6875_w0.2229_nu0.3_A.json"),
    },
    "tpms_schwarzp": {
        "spec": {"family": "tpms", "kind": "schwarz_p", "params": {"mode": "network", "density": 0.25}},
        "nu": 0.3,
        "n": 20,
        "below_band": 6,
        "claim": [0.4821542675645598, 0.787663739130882],
        "safe": [0.4798839383592626, 0.8278936223387547],
        "archived_37pt_edges": [0.4798839383592626, 0.8390312121376483],
        "archived_cert_path": str(VERIF_DIR / "v1b" / "tpms_schwarzp_d0.25_nu0.3_amm.json"),
    },
    "strut_bcc": {
        "spec": {"family": "struts", "kind": "bcc", "params": {"R": 0.27, "r": 0.06}},
        "nu": 0.342,
        "n": 20,
        "below_band": 12,
        "claim": [0.48873537983769566, 0.5585547198145093],
        "safe": [0.367719819208437, 0.6014606223017093],
        "archived_37pt_edges": [0.36311432408574884, 0.827410195436739],
        "archived_cert_path": str(VERIF_DIR / "v1b" / "strut_bcc_R0.27_r0.06_nu0.342_amm.json"),
    },
    "cb_06875_n30": {
        "spec": {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.6875, "w": 0.2229}},
        "nu": 0.3,
        "n": 30,
        "below_band": 6,
        "claim_A": [0.49172850147591773, 0.6476513838281936],
        "claim_B": [0.4293593485350074, 0.7100205367691039],
        "safe": [0.34868834051520625, 0.6830589896687653],
        "archived_37pt_edges_phase0": [0.34133217837521546, 0.6966270531289207],
        "archived_reusedk_edges_phase025": [0.33386617786357636, 0.6937038854772473],
        "archived_cert_A_path": str(VERIF_DIR / "v21_heldout" / "certs" / "ho_cb_c0.6875_w0.2229_nu0.3_A.json"),
        "archived_cert_B_path": str(VERIF_DIR / "v21_heldout" / "certs" / "ho_cb_c0.6875_w0.2229_nu0.3_B.json"),
    },
}


def save_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def get_runtime_info() -> dict:
    st = _runtime.ensure_mkl("t02_init")
    return {
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "mkl_cbwr_env": os.environ.get("MKL_CBWR"),
        "cbwr_status": st.get("cbwr_status"),
        "cbwr_auto_strict_ok": st.get("cbwr_status") == 65538,
    }


def get_peak_ram_mib() -> float:
    """Current process peak working set in MiB on Windows."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", mi.rss)
        return float(val) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def gamma_acoustic_check(ic: bloch.InertiaCounter, zero_tol_f: float = 1e-3) -> dict:
    c = ic.counts(np.zeros(3), [zero_tol_f])[0]
    passed = bool(c["below"] == 3 and c["odd"] == 0 and c["perturbed"] == 0)
    return {
        "f_tol": zero_tol_f,
        "below": int(c["below"]),
        "odd": int(c["odd"]),
        "perturbed": int(c["perturbed"]),
        "passed": passed,
    }


def _assemble_km(mesh: fem.CellMesh, k: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray, np.ndarray]:
    N = mesh.ndof
    Kd = mesh.csr_data(mesh.element_values("K", k)).astype(complex)
    Md = mesh.csr_data(mesh.element_values("M", k)).astype(complex)
    K = sp.csr_matrix((Kd, mesh.indices, mesh.indptr), shape=(N, N))
    M = sp.csr_matrix((Md, mesh.indices, mesh.indptr), shape=(N, N))
    return K, M, Kd, Md


def solve_m_inverse_parlett(mesh: fem.CellMesh, k: np.ndarray, K: sp.csr_matrix, M: sp.csr_matrix,
                            Md: np.ndarray, lam: float, u: np.ndarray) -> dict:
    """Compute standard relative residual and exact Parlett M^-1-norm bound via direct PARDISO solve of M y = r."""
    N = mesh.ndof
    nu = mesh.nu
    ct = bloch.c_t(nu=nu)
    Ku = K @ u
    Mu = M @ u
    r = Ku - lam * Mu
    r_norm = float(np.linalg.norm(r))
    denom = float(np.linalg.norm(Ku) + abs(lam) * np.linalg.norm(Mu))
    r_rel = r_norm / denom if denom > 0 else float("nan")

    # Direct Hermitian positive-definite solve M y = r in real 2N form
    solver_m = Pardiso(mtype=2)
    try:
        A_m = mesh.real2n_upper(Md)
        st = solver_m.factor(A_m)
        b = np.concatenate([r.real, r.imag])
        sol = solver_m.solve(b)
        y = sol[:N] + 1j * sol[N:]
    finally:
        solver_m.free()

    m_solve_rel_res = float(np.linalg.norm(M @ y - r) / max(r_norm, 1e-300))
    r_Minv_r = float(np.real(np.vdot(r, y)))
    u_M_u = float(np.real(np.vdot(u, Mu)))
    if r_Minv_r < 0.0 and abs(r_Minv_r) < 1e-26 * max(u_M_u, 1.0):
        r_Minv_r = 0.0
    if r_Minv_r < 0.0 or u_M_u <= 0.0:
        raise RuntimeError(f"Invalid Parlett quadratic forms: r^H M^-1 r={r_Minv_r}, u^H M u={u_M_u}")
    dlam_parlett = math.sqrt(r_Minv_r / u_M_u)
    f_star = math.sqrt(max(float(np.real(lam)), 0.0)) / (2.0 * math.pi * ct)
    df_parlett = dlam_parlett / (2.0 * ((2.0 * math.pi * ct) ** 2) * f_star) if f_star > 0 else float("nan")
    return {
        "lambda": float(np.real(lam)),
        "f_star": float(f_star),
        "r_rel": float(r_rel),
        "delta_lambda_parlett": float(dlam_parlett),
        "delta_f_parlett": float(df_parlett),
        "m_solve_rel_res": float(m_solve_rel_res),
        "m_factor_perturbed": int(st["n_perturbed"]),
    }


def inertia_bracket_band(ic: bloch.InertiaCounter, k: np.ndarray, below_band: int, side: str,
                         f_est: float, max_rel_halfwidth: float = 1e-7) -> dict:
    """Compute an index-certified inertia bracket [f_minus, f_plus] around band j ('below') or band j+1 ('above').

    For side=='below' (band j):
        N(k, f_minus) < j  and  N(k, f_plus) == j  (odd==0, perturbed==0).
    For side=='above' (band j+1):
        N(k, f_minus) == j and  N(k, f_plus) > j   (odd==0, perturbed==0).
    """
    m = ic.mesh
    Kd = m.csr_data(m.element_values("K", k)).astype(complex)
    Md = m.csr_data(m.element_values("M", k)).astype(complex)

    def _cnt(f: float) -> dict:
        s = bloch.f_to_sigma(f, m.nu)
        st = ic.solver.factor(m.real2n_upper(Kd - s * Md))
        return dict(f=float(f), below=int(st["n_neg"] // 2), odd=int(st["n_neg"] % 2),
                    perturbed=int(st["n_perturbed"]))

    def _is_low(c: dict) -> bool:
        if c["odd"] != 0 or c["perturbed"] != 0:
            return False
        return (c["below"] < below_band) if side == "below" else (c["below"] == below_band)

    def _is_high(c: dict) -> bool:
        if c["odd"] != 0 or c["perturbed"] != 0:
            return False
        return (c["below"] == below_band) if side == "below" else (c["below"] > below_band)

    # Start tight around f_est; expand if needed, then bisect to target relative half-width
    delta = max(max_rel_halfwidth * 0.5, 1e-11)
    f_lo_b = f_est * (1.0 - delta)
    f_hi_b = f_est * (1.0 + delta)
    c_lo = _cnt(f_lo_b)
    c_hi = _cnt(f_hi_b)

    # Expand outward if not yet bracketing
    step = max(delta, 1e-8)
    for _ in range(30):
        if _is_low(c_lo) and _is_high(c_hi):
            break
        if not _is_low(c_lo):
            if c_lo["odd"] == 0 and c_lo["perturbed"] == 0:
                if (side == "below" and c_lo["below"] >= below_band) or (side == "above" and c_lo["below"] > below_band):
                    f_hi_b, c_hi = f_lo_b, c_lo
                    f_lo_b = max(1e-6, f_lo_b * (1.0 - step))
                    c_lo = _cnt(f_lo_b)
                else:
                    # e.g., side=="above" and c_lo["below"] < below_band -> move up
                    f_lo_b = f_lo_b * (1.0 + step)
                    c_lo = _cnt(f_lo_b)
            else:
                f_lo_b = max(1e-6, f_lo_b * (1.0 - step))
                c_lo = _cnt(f_lo_b)
        if not _is_high(c_hi):
            if c_hi["odd"] == 0 and c_hi["perturbed"] == 0:
                if (side == "below" and c_hi["below"] < below_band) or (side == "above" and c_hi["below"] <= below_band):
                    f_lo_b, c_lo = f_hi_b, c_hi
                    f_hi_b = f_hi_b * (1.0 + step)
                    c_hi = _cnt(f_hi_b)
                else:
                    # side=="below" and c_hi["below"] > below_band -> move down
                    f_hi_b = 0.5 * (f_lo_b + f_hi_b)
                    c_hi = _cnt(f_hi_b)
            else:
                f_hi_b = f_hi_b * (1.0 + step)
                c_hi = _cnt(f_hi_b)
        step = min(step * 2.0, 0.25)

    # Bisect until half-width <= max_rel_halfwidth * f_mid
    for _ in range(60):
        f_mid = 0.5 * (f_lo_b + f_hi_b)
        if 0.5 * (f_hi_b - f_lo_b) <= max_rel_halfwidth * max(f_mid, 1e-12):
            if _is_low(c_lo) and _is_high(c_hi):
                break
        c_mid = _cnt(f_mid)
        if c_mid["odd"] != 0 or c_mid["perturbed"] != 0:
            # Perturb slightly off exact eigenvalue
            f_mid2 = f_lo_b + 0.37 * (f_hi_b - f_lo_b)
            c_mid = _cnt(f_mid2)
            f_mid = f_mid2
        if _is_low(c_mid):
            f_lo_b, c_lo = f_mid, c_mid
        elif _is_high(c_mid):
            f_hi_b, c_hi = f_mid, c_mid
        else:
            # Still outside valid range
            if side == "below" and c_mid["below"] > below_band:
                f_hi_b, c_hi = f_mid, c_mid
            elif side == "above" and c_mid["below"] < below_band:
                f_lo_b, c_lo = f_mid, c_mid
            else:
                break

    valid = bool(_is_low(c_lo) and _is_high(c_hi) and f_hi_b > f_lo_b)
    half_width = 0.5 * (f_hi_b - f_lo_b)
    return {
        "f_minus": float(f_lo_b),
        "f_plus": float(f_hi_b),
        "count_minus": c_lo,
        "count_plus": c_hi,
        "half_width": float(half_width),
        "rel_half_width": float(half_width / max(f_est, 1e-12)),
        "valid": valid,
        "odd_total": int(c_lo["odd"] + c_hi["odd"]),
        "perturbed_total": int(c_lo["perturbed"] + c_hi["perturbed"]),
    }


def solve_band_eigenpair(ic: bloch.InertiaCounter, k: np.ndarray, below_band: int, side: str,
                         f_shift_hint: float, tol: float = 1e-10, nev: int = 6,
                         bracket_rel_halfwidth: float = 1e-7) -> dict:
    """Extract the exact indexed band j ('below') or band j+1 ('above') eigenpair, Parlett bound, and inertia bracket.

    Uses inertia to guarantee the shift lies on the exact side of the target band (even if a mode crosses the claim).
    """
    m = ic.mesh
    N = m.ndof
    nu = m.nu
    ct = bloch.c_t(nu=nu)
    K, M, Kd, Md = _assemble_km(m, k)

    def _cnt(f: float) -> dict:
        s = bloch.f_to_sigma(f, nu)
        st = ic.solver.factor(m.real2n_upper(Kd - s * Md))
        return dict(f=float(f), below=int(st["n_neg"] // 2), odd=int(st["n_neg"] % 2),
                    perturbed=int(st["n_perturbed"]))

    # Find a shift f_s where count(f_s) == below_band (or if band j > band j+1 impossible, bisect to exact transition)
    f_s = float(f_shift_hint)
    c_s = _cnt(f_s)
    if not (c_s["below"] == below_band and c_s["odd"] == 0 and c_s["perturbed"] == 0):
        # Bracket the target band using inertia bisection!
        # Target: for side=='below' we want count == below_band (just above band j);
        # for side=='above' we want count == below_band (just below band j+1).
        # Wait: what if band j == band j+1 (degenerate, gap closed)? Then count jumps from < below_band to > below_band!
        f_low, f_high = 1e-3, max(f_s * 1.5, 1.5)
        while _cnt(f_low)["below"] >= below_band and f_low > 1e-5:
            f_low *= 0.5
        while _cnt(f_high)["below"] <= below_band:
            f_high *= 1.5
        for _ in range(40):
            f_mid = 0.5 * (f_low + f_high)
            cm = _cnt(f_mid)
            if cm["below"] == below_band and cm["odd"] == 0 and cm["perturbed"] == 0:
                f_s, c_s = f_mid, cm
                break
            if cm["below"] < below_band:
                f_low = f_mid
            else:
                f_high = f_mid
        else:
            # Degenerate closure between band j and j+1: shift right at midpoint
            f_s = 0.5 * (f_low + f_high)
            c_s = _cnt(f_s)

    s = bloch.f_to_sigma(f_s, nu)
    st_shift = ic.solver.factor(m.real2n_upper(Kd - s * Md))

    def inv(x):
        x = np.asarray(x).ravel()
        y = ic.solver.solve(np.concatenate([x.real, x.imag]))
        return y[:N] + 1j * y[N:]

    op = LinearOperator((N, N), matvec=inv, dtype=complex)
    rng = np.random.default_rng(12345)
    v0 = rng.standard_normal(N) + 1j * rng.standard_normal(N)

    k_nev = nev
    chosen_idx = None
    w_arr, V_arr, fw = None, None, None
    while True:
        w_arr, V_arr = eigsh(K, k=k_nev, M=M, sigma=s, OPinv=op, which="LM",
                             return_eigenvectors=True, tol=tol, v0=v0)
        w_real = np.real(w_arr)
        order = np.argsort(w_real)
        w_arr = w_real[order]
        V_arr = V_arr[:, order]
        fw = np.sqrt(np.clip(w_arr, 0.0, None)) / (2.0 * math.pi * ct)
        if c_s["below"] == below_band and c_s["odd"] == 0 and c_s["perturbed"] == 0:
            if side == "below":
                cand = np.flatnonzero(fw < f_s)
                if len(cand):
                    chosen_idx = int(cand[-1])
                    break
            else:
                cand = np.flatnonzero(fw > f_s)
                if len(cand):
                    chosen_idx = int(cand[0])
                    break
        else:
            # Degenerate closure fallback: pick eigenpair whose inertia bracket encloses it
            for idx_try in range(len(fw)):
                brk_try = inertia_bracket_band(ic, k, below_band, side, float(fw[idx_try]),
                                               max_rel_halfwidth=max(bracket_rel_halfwidth, 1e-6))
                if brk_try["valid"]:
                    chosen_idx = int(idx_try)
                    break
            if chosen_idx is not None:
                break
        if k_nev >= 24:
            raise RuntimeError(f"Could not find band eigenpair at k={k/np.pi} side={side} shift={f_s}")
        k_nev = min(24, k_nev * 2)

    lam = float(w_arr[chosen_idx])
    u = V_arr[:, chosen_idx]
    f_val = float(fw[chosen_idx])

    parlett = solve_m_inverse_parlett(m, k, K, M, Md, lam, u)
    bracket = inertia_bracket_band(ic, k, below_band, side, f_val, max_rel_halfwidth=bracket_rel_halfwidth)
    u_solver = max(bracket["half_width"], parlett["delta_f_parlett"])
    return {
        "k_over_pi": (np.asarray(k, float) / math.pi).tolist(),
        "f_val": f_val,
        "shift_used": float(f_s),
        "shift_count": c_s,
        "shift_perturbed": int(st_shift["n_perturbed"]),
        "tol": float(tol),
        "parlett": parlett,
        "bracket": bracket,
        "u_solver_point": float(u_solver),
    }


def fast_edge_value(ic: bloch.InertiaCounter, k: np.ndarray, below_band: int, side: str,
                    f_shift_hint: float, tol: float = 1e-9) -> float:
    """Fast shift-invert Lanczos solve for band j ('below') or band j+1 ('above') during grid screening.
    Verifies that count(f_shift) == below_band; if not, falls back to solve_band_eigenpair."""
    m = ic.mesh
    N = m.ndof
    nu = m.nu
    ct = bloch.c_t(nu=nu)
    Kd = m.csr_data(m.element_values("K", k)).astype(complex)
    Md = m.csr_data(m.element_values("M", k)).astype(complex)
    s = bloch.f_to_sigma(f_shift_hint, nu)
    st = ic.solver.factor(m.real2n_upper(Kd - s * Md))
    cnt = int(st["n_neg"] // 2)
    if cnt != below_band or (st["n_neg"] % 2) != 0 or st["n_perturbed"] != 0:
        res = solve_band_eigenpair(ic, k, below_band, side, f_shift_hint, tol=tol, bracket_rel_halfwidth=1e-7)
        return float(res["f_val"])

    K = sp.csr_matrix((Kd, m.indices, m.indptr), shape=(N, N))
    M = sp.csr_matrix((Md, m.indices, m.indptr), shape=(N, N))

    def inv(x):
        x = np.asarray(x).ravel()
        y = ic.solver.solve(np.concatenate([x.real, x.imag]))
        return y[:N] + 1j * y[N:]

    op = LinearOperator((N, N), matvec=inv, dtype=complex)
    rng = np.random.default_rng(12345)
    v0 = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    nev = 4
    while True:
        w = eigsh(K, k=nev, M=M, sigma=s, OPinv=op, which="LM", return_eigenvectors=False, tol=tol, v0=v0)
        fw = np.sqrt(np.clip(np.real(w), 0.0, None)) / (2.0 * math.pi * ct)
        sel = fw[fw < f_shift_hint] if side == "below" else fw[fw > f_shift_hint]
        if len(sel) or nev >= 24:
            break
        nev = min(24, nev * 2)
    if not len(sel):
        res = solve_band_eigenpair(ic, k, below_band, side, f_shift_hint, tol=tol, bracket_rel_halfwidth=1e-7)
        return float(res["f_val"])
    return float(sel.max() if side == "below" else sel.min())


def compute_set_bracket(ep_info: dict, e_val: float, side: str, eps_screen: float, exhaustive: bool) -> dict:
    """Compute set-wide index-certified bracket [L(G), U(G)] and u_solver(G) per Section 3.1."""
    brk = ep_info["bracket"]
    par = ep_info["parlett"]
    if side == "below":
        L = float(brk["f_minus"])
        U = float(brk["f_plus"]) if exhaustive else float(max(brk["f_plus"], e_val * (1.0 + eps_screen)))
    else:
        U = float(brk["f_plus"])
        L = float(brk["f_minus"]) if exhaustive else float(min(brk["f_minus"], e_val * (1.0 - eps_screen)))
    u_solver = max(0.5 * (U - L), float(par["delta_f_parlett"]))
    return {
        "L": L,
        "U": U,
        "half_width": float(0.5 * (U - L)),
        "delta_f_parlett": float(par["delta_f_parlett"]),
        "u_solver": float(u_solver),
        "u_solver_rel": float(u_solver / max(e_val, 1e-12)),
        "bracket_valid": bool(brk["valid"]),
        "odd_total": int(brk["odd_total"]),
        "perturbed_total": int(brk["perturbed_total"]),
    }


def compute_margins(e_lo: float, e_hi: float, claim: list[float], safe: list[float] | None) -> dict:
    """Compute lower and upper claim/guard margins and governing M_eff per Section 3.2."""
    f_lo, f_hi = float(claim[0]), float(claim[1])
    m_claim_lo = f_lo - e_lo
    m_claim_hi = e_hi - f_hi
    if safe is not None:
        s_lo, s_hi = float(safe[0]), float(safe[1])
        m_guard_lo = s_lo - e_lo
        m_guard_hi = e_hi - s_hi
    else:
        m_guard_lo, m_guard_hi = None, None

    def _side_summary(m_claim: float, m_guard: float | None) -> dict:
        missing_guard = (m_guard is None) or (m_guard <= 0.0)
        missing_claim = m_claim <= 0.0
        pos_vals = []
        if m_claim > 0.0:
            pos_vals.append(m_claim)
        if m_guard is not None and m_guard > 0.0:
            pos_vals.append(m_guard)
        m_eff = min(pos_vals) if pos_vals else None
        return {
            "M_claim": float(m_claim),
            "M_guard": float(m_guard) if m_guard is not None else None,
            "missing_guard_margin": bool(missing_guard),
            "missing_claim_margin": bool(missing_claim),
            "guard_status": "missing_zero_or_nonpositive" if (m_guard is not None and m_guard <= 0.0) else ("n/a" if m_guard is None else "positive"),
            "M_eff": float(m_eff) if m_eff is not None else None,
            "threshold_10pct": float(0.10 * m_eff) if m_eff is not None else None,
            "uncertainty_5pct_limit": float(0.05 * m_eff) if m_eff is not None else None,
        }

    return {
        "lower": _side_summary(m_claim_lo, m_guard_lo),
        "upper": _side_summary(m_claim_hi, m_guard_hi),
    }


def compare_edges(edge_A: dict, edge_B: dict, margins_A: dict, side: str) -> dict:
    """Compare set A (baseline) -> set B (finer/target) per Section 3.1 and 6.2.

    edge_A / edge_B: dicts with keys 'e', 'L', 'U', 'u_solver'.
    """
    eA, LA, UA, uA = float(edge_A["e"]), float(edge_A["L"]), float(edge_A["U"]), float(edge_A["u_solver"])
    eB, LB, UB, uB = float(edge_B["e"]), float(edge_B["L"]), float(edge_B["U"]), float(edge_B["u_solver"])
    delta_signed = eB - eA
    if side == "lower":
        delta_inward = eB - eA  # rising band j moves inward toward gap
        delta_worst = max(0.0, UB - LA)
    else:
        delta_inward = eA - eB  # falling band j+1 moves inward toward gap
        delta_worst = max(0.0, UA - LB)
    u_delta = uA + uB
    m_info = margins_A[side]
    m_eff = m_info["M_eff"]
    thr = m_info["threshold_10pct"]
    unc_lim = m_info["uncertainty_5pct_limit"]

    # Check against thresholds
    pct_of_meff = (delta_inward / m_eff * 100.0) if (m_eff and m_eff > 0) else None
    worst_pct_of_meff = (delta_worst / m_eff * 100.0) if (m_eff and m_eff > 0) else None
    u_delta_ok = (u_delta < unc_lim) if (unc_lim is not None) else False

    # Zero-slack guard crossing check
    zero_slack_crossed = False
    if m_info["guard_status"] == "missing_zero_or_nonpositive":
        # If M_guard == 0 (or <= 0), check if inward shift exceeds u_delta (or violates safe edge)
        if delta_inward > u_delta:
            zero_slack_crossed = True

    if m_eff is None or thr is None:
        status = "missing_positive_margin"
    elif zero_slack_crossed:
        status = "contradicts_zero_slack_guard"
    elif delta_inward >= thr:
        status = "contradicts_margin_10pct"
    elif delta_worst >= thr:
        status = "inconclusive_uncertainty_straddles_10pct"
    elif not u_delta_ok:
        status = "inconclusive_uncertainty_exceeds_5pct_margin"
    else:
        status = "supports_within_10pct"

    return {
        "e_A": eA,
        "e_B": eB,
        "delta_signed": float(delta_signed),
        "delta_inward": float(delta_inward),
        "delta_inward_pct_of_eA": float(delta_inward / max(eA, 1e-12) * 100.0),
        "u_delta": float(u_delta),
        "delta_worst": float(delta_worst),
        "M_eff": m_eff,
        "threshold_10pct": thr,
        "pct_of_M_eff": pct_of_meff,
        "worst_pct_of_M_eff": worst_pct_of_meff,
        "u_delta_lt_5pct_Meff": bool(u_delta_ok),
        "guard_status": m_info["guard_status"],
        "zero_slack_guard_crossed": bool(zero_slack_crossed),
        "status": status,
    }


def build_k_sets_part2(spec: dict, nu: float, claim: list[float], archived_adv_ks: list | None = None) -> dict:
    """Construct K21, K25, and K37 per Section 4 Part 2."""
    k21, _ = bloch.kpath(4, ("G", "X", "M", "G", "R", "X"))
    # M -> R at step pi/4: pi * (1, 1, t) for t in {0.25, 0.50, 0.75, 1.00}
    mr_leg = np.pi * np.array([[1.0, 1.0, 0.25], [1.0, 1.0, 0.50], [1.0, 1.0, 0.75], [1.0, 1.0, 1.00]], float)
    k25 = np.vstack([k21, mr_leg])

    k_int = bloch.ibz_interior(10, seed=0)
    m10, _ = certify._mesh(spec, 10, nu, phase=0.0)
    adv = bloch.adversarial_ks(m10, float(claim[0]), float(claim[1]))
    k_adv = np.asarray(adv["ks"], float)
    k37 = np.vstack([k21, k_int, k_adv])

    k_adv_rounded4 = np.round(k_adv / np.pi, 4).tolist()
    replay_status = "no_archived_comparison"
    archived_k37 = None
    if archived_adv_ks is not None:
        arr_new = np.round(k_adv / np.pi, 4)
        arr_old = np.asarray(archived_adv_ks, float)
        if arr_new.shape == arr_old.shape and np.allclose(arr_new, arr_old, atol=1e-4, rtol=0.0):
            # Check exact 4-decimal match
            exact_4dec = bool(np.allclose(arr_new, arr_old, atol=1e-9, rtol=0.0))
            replay_status = "exact_unrounded_replay" if exact_4dec else "reconstructed_unrounded"
        else:
            replay_status = "reconstructed_unrounded"
        if replay_status != "exact_unrounded_replay":
            archived_k37 = np.vstack([k21, k_int, np.pi * arr_old])

    return {
        "K21": k21,
        "K25": k25,
        "K37": k37,
        "k_adv_unrounded_over_pi": (k_adv / np.pi).tolist(),
        "k_adv_rounded4_over_pi": k_adv_rounded4,
        "archived_adv_ks_over_pi": archived_adv_ks,
        "adversarial_search_edges": adv.get("search_edges"),
        "adversarial_below_band": int(adv.get("below_band", -1)),
        "replay_status": replay_status,
        "K37_archived_rounded": archived_k37,
    }


def wedge_grid_int_tuples(S: int) -> list[tuple[int, int, int]]:
    """Canonical integer tuples (i, j, l) for W_S: 0 <= l <= j <= i <= S."""
    pts = []
    for i in range(S + 1):
        for j in range(i + 1):
            for l in range(j + 1):
                pts.append((i, j, l))
    return pts
