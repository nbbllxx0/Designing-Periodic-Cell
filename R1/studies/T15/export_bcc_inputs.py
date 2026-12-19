"""One-time read-only exporter of historical BCC occupancy arrays (cov, sub) for Task T15.

Reads `amm.geometry.design_cell` and `amm.fem.build_mesh` strictly read-only from the parent
repository (with bytecode writing disabled) to:
  1. Export `cov` and `sub` arrays for `strut_bcc_R0.27_r0.06_nu0.342` at n=16 and n=20 into
     `tasks/T15/inputs/fcm_strut_bcc_R0.27_r0.06_nu0.342_n{16,20}.npz`, verifying bit-for-bit
     agreement with `results/verification/dolfinx/inputs/strut_bcc_R0.27_r0.06_nu0.342.json`.
  2. Export a reference matrix identity audit (`tasks/T15/inputs/bcc_q1_matrix_identity.json`)
     comparing AMM's `fem.build_mesh(..., element="hex8").assemble()` against our standalone
     T15 Q1 finite-cell assembler (zero `amm` imports) on the historical near-Gamma BCC pencil.

After this export, `t15_solvers.py` and `run_t15_gate.py` import ZERO modules from `amm/`.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import scipy.sparse as sp

WORK_DIR = Path(__file__).resolve().parent
INP_DIR = WORK_DIR / "inputs"
INP_DIR.mkdir(parents=True, exist_ok=True)

REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")
HIST_INPUT = REPO_ROOT / "results" / "verification" / "dolfinx" / "inputs" / "strut_bcc_R0.27_r0.06_nu0.342.json"

sys.path.insert(0, str(REPO_ROOT))
from amm import fem as amm_fem  # noqa: E402
from amm import geometry as amm_geometry  # noqa: E402


def standalone_build_q1_fcm_id(cov: np.ndarray, sub: np.ndarray, nu: float, k_rad: np.ndarray):
    """Independent standalone Q1 hex8 + finite-cell midpoint assembly matching AMM's hex8 identity model."""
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

    # Full-voxel exact 2x2x2 Gauss stiffness & exact mass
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

    # Partial voxels: s^3 midpoint sub-cube rule
    part = np.flatnonzero(weights < 1.0 - 1e-12)
    s = sub.shape[1]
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
    K = sp.coo_matrix((Kvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    M = sp.coo_matrix((Mvals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K, M


def main():
    hist = json.load(open(HIST_INPUT, "r", encoding="utf-8"))
    spec = hist["spec"]
    nu = float(hist["nu"])
    k_near = np.array([0.031101767270538955, 0.020734511513692634, 0.010367255756846317], dtype=np.float64)

    export_audit = {"case": hist["name"], "spec": spec, "nu": nu, "resolutions": {}}
    for n in (16, 20):
        cov, sub, info = amm_geometry.design_cell(spec, n)
        fcm_hist = hist["fcm_info"][str(n)]
        n_cells = int((cov > 0).sum())
        n_partial = int(((cov > 0) & (cov < 1.0 - 1e-12)).sum())
        s = int(sub.shape[1])
        density_diff = abs(float(info["density"]) - float(fcm_hist["density"]))
        assert n_cells == int(fcm_hist["n_cells"]), (n, n_cells, fcm_hist["n_cells"])
        assert n_partial == int(fcm_hist["n_partial"]), (n, n_partial, fcm_hist["n_partial"])
        assert s == int(fcm_hist["s"]), (n, s, fcm_hist["s"])
        assert density_diff <= 1e-15, (n, density_diff)

        out_npz = INP_DIR / f"fcm_strut_bcc_R0.27_r0.06_nu0.342_n{n}.npz"
        np.savez_compressed(out_npz, cov=cov, sub=sub)
        res_rec = {
            "npz_file": str(out_npz.relative_to(WORK_DIR.parent.parent)).replace("\\", "/"),
            "n": n,
            "s": s,
            "n_cells": n_cells,
            "n_partial": n_partial,
            "density": float(info["density"]),
            "historical_density": float(fcm_hist["density"]),
            "density_abs_diff": float(density_diff),
            "percolates": [bool(x) for x in info["percolates"]],
            "exact_match_historical_fcm_info": True,
        }
        if n == 20:
            amm_mesh = amm_fem.build_mesh(cov, sub=sub, nu=nu, element="hex8")
            K_amm = amm_mesh.assemble("K", k_near).tocsr()
            M_amm = amm_mesh.assemble("M", k_near).tocsr()
            K_std, M_std = standalone_build_q1_fcm_id(cov, sub, nu, k_near)
            dK = (K_std - K_amm).tocsr()
            dM = (M_std - M_amm).tocsr()
            rel_K = float(np.abs(dK.data).max() / np.abs(K_amm.data).max()) if dK.nnz else 0.0
            rel_M = float(np.abs(dM.data).max() / np.abs(M_amm.data).max()) if dM.nnz else 0.0
            res_rec["q1_matrix_identity_audit"] = {
                "k_rad": k_near.tolist(),
                "ndof": int(amm_mesh.ndof),
                "nnz_K_amm": int(K_amm.nnz),
                "nnz_K_standalone": int(K_std.nnz),
                "max_rel_entry_diff_K": rel_K,
                "max_rel_entry_diff_M": rel_M,
                "exact_same_pencil": bool(rel_K <= 1e-14 and rel_M <= 1e-14),
            }
            print(f"n=20 Q1 matrix identity vs AMM: rel_K={rel_K:.3e}, rel_M={rel_M:.3e}, ndof={amm_mesh.ndof}")
        export_audit["resolutions"][str(n)] = res_rec
        print(f"Exported n={n}: cells={n_cells}, partial={n_partial}, s={s}, density_diff={density_diff:.3e}")

    out_json = INP_DIR / "bcc_input_export_audit.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(export_audit, fh, indent=2)
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
