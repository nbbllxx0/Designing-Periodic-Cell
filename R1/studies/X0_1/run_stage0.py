"""Task X0_1 Stage 0: Frozen Identity, Subprocess Isolation, 4-Tier Exclusion Audit (incl. T08), and Q-Mesh Audit."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
X01_DIR = Path(__file__).resolve().parent
if str(X01_DIR) not in sys.path:
    sys.path.insert(0, str(X01_DIR))

import numpy as np  # noqa: E402
import x01_core as cx  # noqa: E402
import draw_fresh_cohort as dfc  # noqa: E402
import box_mesh  # noqa: E402

PYTHON_EXE = sys.executable


def _verify_checker_subprocess(name: str, code_root: Path, expected_hash: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(code_root)
    env["MKL_CBWR"] = "AUTO,STRICT"
    probe = (
        f"import json, pathlib, sys; "
        f"sys.dont_write_bytecode = True; "
        f"sys.path.insert(0, {str(code_root)!r}); "
        f"import amm, amm.certify as cert; "
        f"mods = {{k: str(pathlib.Path(v.__file__).resolve()) for k, v in sys.modules.items() "
        f"if (k == 'amm' or k.startswith('amm.')) and getattr(v, '__file__', None)}}; "
        f"print(json.dumps({{'checker_hash': cert.checker_hash(), 'amm_file': str(pathlib.Path(amm.__file__).resolve()), 'modules': mods}}))"
    )
    proc = subprocess.run(
        [PYTHON_EXE, "-B", "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        cwd=str(X01_DIR),
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    if out["checker_hash"] != expected_hash:
        raise RuntimeError(f"[{name}] checker_hash mismatch: {out['checker_hash']} != {expected_hash}")
    expected_prefix = str((code_root / "amm").resolve()).lower()
    for mod_name, mod_path in out["modules"].items():
        if not mod_path.lower().startswith(expected_prefix):
            raise RuntimeError(f"[{name}] isolation breach for {mod_name}: {mod_path}")
    return {
        "name": name,
        "code_root": str(code_root.resolve()),
        "checker_hash": out["checker_hash"],
        "n_amm_modules_verified": len(out["modules"]),
        "isolation_verified": True,
    }


def _audit_exclusion_and_cohort() -> dict[str, Any]:
    u_cert, u_all, u_atlas, atlas_by_nu = dfc.load_catalogs_including_t08()
    grids = dfc.build_atlas_grid_lookup(atlas_by_nu)

    cell_audits = []
    for cell in cx.COHORT:
        c, w, nu = float(cell["c"]), float(cell["w"]), float(cell["nu"])
        assert 0.30 <= c <= 0.86 and 0.06 <= w <= 0.36 and w <= c - 0.04
        vox = w * cx.FINEST_CHECKER_N
        rho = vox / cx.FEATURE_MIN_VOXELS
        if cell["stratum"] == "S1_below":
            assert 0.80 <= rho <= 0.95 and vox < 3.0
        elif cell["stratum"] == "S2_above":
            assert 1.00 <= rho <= 1.15 and vox > 3.0
        elif cell["stratum"] == "S3_thick":
            assert 1.40 <= rho <= 2.80 and vox > 3.0
        t1_d = min(max(abs(c - c2), abs(w - w2)) for c2, w2 in u_cert)
        assert t1_d >= 0.020 - 1e-12
        t2_mult = min(max(abs(c - c2) / 0.015, abs(w - w2) / 0.004) for c2, w2 in u_all)
        assert t2_mult >= 1.0 - 1e-12
        t3_mult = min(max(abs(c - c2) / 0.003, abs(w - w2) / 0.002) for c2, w2 in u_atlas)
        assert t3_mult >= 1.0 - 1e-12
        rel = dfc.min_bracketing_atlas_rel(c, w, grids[nu])
        assert rel >= 0.45
        ar = dfc.ar_max(c, w)
        assert ar <= 5.5
        cell_audits.append({
            **cell,
            "w_times_40_vox": round(vox, 4),
            "rho_feat": round(rho, 4),
            "exact_vol": round(dfc.exact_vol(c, w), 6),
            "ar_max": round(ar, 4),
            "min_atlas_rel": round(rel, 4),
            "d_cert": round(t1_d, 6),
            "d_all_mult": round(t2_mult, 4),
            "d_atl_mult": round(t3_mult, 4),
        })

    # Tier 4 pairwise
    min_pair = float("inf")
    min_pair_ids = None
    for i in range(len(cx.COHORT)):
        for j in range(i + 1, len(cx.COHORT)):
            dc = abs(cx.COHORT[i]["c"] - cx.COHORT[j]["c"])
            dw = abs(cx.COHORT[i]["w"] - cx.COHORT[j]["w"])
            assert not (dc < 0.030 and dw < 0.006)
            sd = math.hypot(dc, 4.0 * dw)
            assert sd >= 0.040 - 1e-12
            if sd < min_pair:
                min_pair = sd
                min_pair_ids = (cx.COHORT[i]["cell_id"], cx.COHORT[j]["cell_id"])

    cohort_payload = {
        "n_cells": len(cell_audits),
        "catalog_sizes": {"U_cert": len(u_cert), "U_all": len(u_all), "U_atlas": len(u_atlas)},
        "min_pairwise_scaled_dist": round(min_pair, 6),
        "min_pairwise_ids": list(min_pair_ids),
        "cells": cell_audits,
    }
    cx.save_checkpoint_atomic(X01_DIR / "frozen_cohort.json", cohort_payload)
    return cohort_payload


def _audit_q_mesh() -> dict[str, Any]:
    rows = []
    max_bp_err = 0.0
    max_vol_err = 0.0
    max_ratio_err = 0.0
    max_axis_err = 0.0
    for cell in cx.COHORT:
        c, w = float(cell["c"]), float(cell["w"])
        lvls = {}
        for m_bar in cx.LADDER:
            mesh, sp_info = box_mesh.make_cube_bars_mesh(c, w, m_bar, shift_mode="canonical")
            p = np.asarray(mesh.p, dtype=np.float64)
            t = np.asarray(mesh.t, dtype=np.int64)
            coords = p[:, t]
            mins, maxs = coords.min(axis=1), coords.max(axis=1)
            assert np.all(maxs > mins)
            ax_err = float(max(
                np.minimum(np.abs(coords[d] - mins[d][None, :]), np.abs(coords[d] - maxs[d][None, :])).max()
                for d in range(3)
            ))
            assert ax_err <= 1e-14
            max_axis_err = max(max_axis_err, ax_err)
            analytic = box_mesh.analytic_q2_dof_counts(m_bar)
            assert int(mesh.nelements) == analytic["n_elements_total"]
            bp_err = float(sp_info["breakpoint_alignment_max_err"])
            vol_err = float(sp_info["volume_abs_err"])
            assert bp_err == 0.0 and vol_err <= 1e-14
            max_bp_err = max(max_bp_err, bp_err)
            max_vol_err = max(max_vol_err, vol_err)
            lvls[m_bar] = sp_info
            rows.append({"cell_id": cell["cell_id"], "m_bar": m_bar, "n_el": int(mesh.nelements), "vol_err": vol_err})
            del mesh
        for key in ("h_bar", "h_stub", "h_wing", "h_diag_max", "h_diag_rms", "h_vol_mean"):
            r23 = abs(lvls[2][key] / lvls[3][key] - 1.5)
            r34 = abs(lvls[3][key] / lvls[4][key] - 4.0 / 3.0)
            max_ratio_err = max(max_ratio_err, r23, r34)
            assert r23 <= 1e-12 and r34 <= 1e-12
    return {
        "n_meshes_verified": len(rows),
        "max_breakpoint_err": max_bp_err,
        "max_volume_abs_err": max_vol_err,
        "max_axis_alignment_err": max_axis_err,
        "max_spacing_ratio_err": max_ratio_err,
        "orthogonality_min_deg": 90.0,
        "skewness_max": 0.0,
        "scaled_jacobian_min": 1.0,
        "passed": True,
    }


def main():
    t0 = time.perf_counter()
    contracts = cx.verify_frozen_contracts()
    sub_t22 = _verify_checker_subprocess("revised_T22", cx.T22_FROZEN_CODE, cx.EXPECTED_T22_CHECKER_HASH)
    sub_x01 = _verify_checker_subprocess("revised_X0_1", cx.X01_FROZEN_CODE, cx.EXPECTED_X01_CHECKER_HASH)
    cohort = _audit_exclusion_and_cohort()
    qmesh = _audit_q_mesh()
    summary = {
        "passed": True,
        "contracts": contracts,
        "subprocesses": {"revised_T22": sub_t22, "revised_X0_1": sub_x01},
        "cohort_summary": {
            "n_cells": cohort["n_cells"],
            "catalog_sizes": cohort["catalog_sizes"],
            "min_pairwise_scaled_dist": cohort["min_pairwise_scaled_dist"],
            "min_pairwise_ids": cohort["min_pairwise_ids"],
        },
        "q_mesh": qmesh,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    cx.save_checkpoint_atomic(X01_DIR / "checkpoints" / "stage0_verification.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
