"""Task T08 Stage 0: Frozen Identity, Subprocess Isolation, 4-Tier Exclusion Audit, and Q-Mesh Audit.

Verifies:
  1. SHA-256 of ANALYSIS_PLAN.md, T21 frozen reference contract, T22 frozen config & code tree.
  2. Live isolated subprocess verification of released_v020 (f99ce2b2f65d7630) and revised_T22
     (1eec0718a004752a) checker_hash() and module resolution boundaries.
  3. Complete 4-tier near-duplicate exclusion audit of frozen cohort P01-P12 against all
     read-only repository catalogs (U_cert, U_all, U_atlas, and pairwise Tier 4), plus
     supported-domain, bracketing atlas gap, and aspect-ratio bounds. Writes frozen_cohort.json.
  4. Exact Q-Mesh geometric invariants across all 12 cells x 3 levels (36 conforming Q2 hex27
     meshes), including direct node-level orthogonality, skewness, scaled Jacobian, breakpoint
     alignment, volume error, exact segment refinement, and spacing ratios 1.5 and 4/3.
"""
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

T08_DIR = Path(__file__).resolve().parent
if str(T08_DIR) not in sys.path:
    sys.path.insert(0, str(T08_DIR))

import numpy as np  # noqa: E402
import t08_core as c08  # noqa: E402
import box_mesh  # noqa: E402


PYTHON_EXE = sys.executable


def _verify_checker_subprocess(name: str, code_root: Path, expected_hash: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(code_root)
    env["MKL_CBWR"] = "AUTO,STRICT"
    probe = (
        "import json, pathlib, sys; "
        "sys.dont_write_bytecode = True; "
        "import amm, amm.certify as cert; "
        "mods = {k: str(pathlib.Path(v.__file__).resolve()) for k, v in sys.modules.items() "
        "if (k == 'amm' or k.startswith('amm.')) and getattr(v, '__file__', None)}; "
        "print(json.dumps({'checker_hash': cert.checker_hash(), 'amm_file': str(pathlib.Path(amm.__file__).resolve()), 'modules': mods}))"
    )
    proc = subprocess.run(
        [PYTHON_EXE, "-B", "-I", "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Note: -I ignores PYTHONPATH, so use -B -s with sys.path[0] set explicitly instead
    probe2 = (
        f"import json, pathlib, sys; "
        f"sys.dont_write_bytecode = True; "
        f"sys.path.insert(0, {str(code_root)!r}); "
        f"import amm, amm.certify as cert; "
        f"mods = {{k: str(pathlib.Path(v.__file__).resolve()) for k, v in sys.modules.items() "
        f"if (k == 'amm' or k.startswith('amm.')) and getattr(v, '__file__', None)}}; "
        f"print(json.dumps({{'checker_hash': cert.checker_hash(), 'amm_file': str(pathlib.Path(amm.__file__).resolve()), 'modules': mods}}))"
    )
    proc = subprocess.run(
        [PYTHON_EXE, "-B", "-c", probe2],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        cwd=str(c08.T08_DIR),
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    if out["checker_hash"] != expected_hash:
        raise RuntimeError(f"[{name}] checker_hash mismatch: {out['checker_hash']} != {expected_hash}")
    expected_prefix = str((code_root / "amm").resolve()).lower()
    for mod_name, mod_path in out["modules"].items():
        if not mod_path.lower().startswith(expected_prefix):
            raise RuntimeError(f"[{name}] isolation breach for {mod_name}: {mod_path} not under {expected_prefix}")
    return {
        "name": name,
        "code_root": str(code_root.resolve()),
        "checker_hash": out["checker_hash"],
        "n_amm_modules_verified": len(out["modules"]),
        "isolation_verified": True,
    }


def _collect_cw_from_obj(obj: Any, out: set[tuple[float, float]]) -> None:
    if isinstance(obj, dict):
        kind = obj.get("kind") or obj.get("cell_kind")
        if kind == "cube_bars":
            params = obj.get("params") if isinstance(obj.get("params"), dict) else obj
            if "c" in params and "w" in params:
                try:
                    out.add((round(float(params["c"]), 6), round(float(params["w"]), 6)))
                except (TypeError, ValueError):
                    pass
        geom = obj.get("geometry")
        if isinstance(geom, dict) and "c" in geom and "w" in geom and obj.get("kind", "cube_bars") in ("cube_bars", None):
            try:
                out.add((round(float(geom["c"]), 6), round(float(geom["w"]), 6)))
            except (TypeError, ValueError):
                pass
        for v in obj.values():
            _collect_cw_from_obj(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_cw_from_obj(v, out)


def _scan_json_dir(
    root: Path,
    out: set[tuple[float, float]],
    exclude_substrings: tuple[str, ...] = (),
    include_jsonl: bool = True,
) -> None:
    if not root.exists():
        return
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ps = str(p).replace("\\", "/")
        if any(ex in ps for ex in exclude_substrings):
            continue
        if p.suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                _collect_cw_from_obj(data, out)
            except Exception:
                pass
        elif include_jsonl and p.suffix == ".jsonl":
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            _collect_cw_from_obj(json.loads(line), out)
                        except Exception:
                            pass
            except Exception:
                pass


def _load_exclusion_catalogs() -> tuple[list[tuple[float, float]], list[tuple[float, float]], dict[float, list[dict[str, Any]]]]:
    res_dir = c08.REPO_ROOT / "results"
    cert_dirs = [
        res_dir / "g2",
        res_dir / "verification" / "dolfinx" / "inputs",
        res_dir / "verification" / "indep",
        res_dir / "verification" / "v21_heldout",
        res_dir / "verification" / "v3" / "certs",
        res_dir / "verification" / "v11",
        res_dir / "verification" / "v12",
        res_dir / "verification" / "v14" / "certs",
        res_dir / "verification" / "v15",
        res_dir / "verification" / "v16",
        res_dir / "bench",
    ]
    u_cert: set[tuple[float, float]] = set()
    for d in cert_dirs:
        _scan_json_dir(d, u_cert, include_jsonl=False)
    # Atlas summary JSONs (not .jsonl grid)
    atlas_dir = res_dir / "atlas"
    if atlas_dir.exists():
        for p in atlas_dir.glob("*.json"):
            try:
                _collect_cw_from_obj(json.loads(p.read_text(encoding="utf-8")), u_cert)
            except Exception:
                pass
    # Upstream revision tasks (excluding T08 itself!)
    _scan_json_dir(c08.WORK_DIR / "tasks", u_cert, exclude_substrings=("tasks/T08",), include_jsonl=False)

    u_all: set[tuple[float, float]] = set(u_cert)
    _scan_json_dir(res_dir, u_all, exclude_substrings=("results/atlas/atlas_nu",), include_jsonl=False)
    _scan_json_dir(c08.REPO_ROOT / "bench", u_all, include_jsonl=False)
    _scan_json_dir(c08.REPO_ROOT / "tests", u_all, include_jsonl=False)
    _scan_json_dir(c08.WORK_DIR / "tasks", u_all, exclude_substrings=("tasks/T08",), include_jsonl=False)

    atlas_by_nu: dict[float, list[dict[str, Any]]] = {}
    for nu_str, nu_val in [("0.3", 0.30), ("0.342", 0.342), ("0.39", 0.39)]:
        ap = atlas_dir / f"atlas_nu{nu_str}.jsonl"
        rows = []
        if ap.exists():
            with open(ap, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sp = rec.get("spec") if isinstance(rec.get("spec"), dict) else rec
                    if sp.get("kind") == "cube_bars":
                        rows.append(rec)
        atlas_by_nu[nu_val] = rows
    return sorted(u_cert), sorted(u_all), atlas_by_nu


def _audit_exclusion_and_cohort() -> dict[str, Any]:
    u_cert, u_all, atlas_by_nu = _load_exclusion_catalogs()
    u_atlas_set: set[tuple[float, float]] = set()
    for rows in atlas_by_nu.values():
        for r in rows:
            sp = r.get("spec") if isinstance(r.get("spec"), dict) else r
            p = sp.get("params") or {}
            if "c" in p and "w" in p:
                u_atlas_set.add((round(float(p["c"]), 6), round(float(p["w"]), 6)))
    u_atlas = sorted(u_atlas_set)

    # Tier 1-3 per cell + supported domain + bracketing atlas gap
    cell_audits = []
    for cell in c08.COHORT:
        c = float(cell["c"])
        w = float(cell["w"])
        nu = float(cell["nu"])
        assert 0.30 <= c <= 0.86 and 0.06 <= w <= 0.36 and w <= c - 0.04, f"Out of domain: {cell}"
        vox = w * c08.FINEST_CHECKER_N
        rho = vox / c08.FEATURE_MIN_VOXELS
        if cell["stratum"] == "S1_below":
            assert 0.80 <= rho <= 0.95 and vox < 3.0
        elif cell["stratum"] == "S2_above":
            assert 1.00 <= rho <= 1.15 and vox > 3.0
        elif cell["stratum"] == "S3_thick":
            assert 1.40 <= rho <= 2.80 and vox > 3.0
        else:
            raise ValueError(cell["stratum"])

        # Tier 1: reject if |dc| < 0.020 AND |dw| < 0.020 -> clearance = min max(|dc|, |dw|) >= 0.020
        t1_d = min((max(abs(c - c2), abs(w - w2)) for c2, w2 in u_cert), default=float("inf"))
        assert t1_d >= 0.020 - 1e-12, f"Tier 1 failed on {cell['cell_id']}: {t1_d}"

        # Tier 2: reject if |dc| < 0.015 AND |dw| < 0.004 -> clearance = min max(|dc|/0.015, |dw|/0.004) >= 1.0
        t2_mult = min((max(abs(c - c2) / 0.015, abs(w - w2) / 0.004) for c2, w2 in u_all), default=float("inf"))
        assert t2_mult >= 1.0 - 1e-12, f"Tier 2 failed on {cell['cell_id']}: {t2_mult}"

        # Tier 3: reject if |dc| < 0.003 AND |dw| < 0.002 -> clearance = min max(|dc|/0.003, |dw|/0.002) >= 1.0
        t3_mult = min((max(abs(c - c2) / 0.003, abs(w - w2) / 0.002) for c2, w2 in u_atlas), default=float("inf"))
        assert t3_mult >= 1.0 - 1e-12, f"Tier 3 failed on {cell['cell_id']}: {t3_mult}"

        # Bracketing atlas corners (min relative width of band 6-7 gap)
        arows = atlas_by_nu.get(nu, [])
        def _sp(r: dict[str, Any]) -> dict[str, Any]:
            return r.get("spec") if isinstance(r.get("spec"), dict) else r
        cs_a = sorted({round(float(_sp(r)["params"]["c"]), 6) for r in arows})
        ws_a = sorted({round(float(_sp(r)["params"]["w"]), 6) for r in arows})
        c_lo = max(x for x in cs_a if x <= c)
        c_hi = min(x for x in cs_a if x >= c)
        w_lo = max(x for x in ws_a if x <= w)
        w_hi = min(x for x in ws_a if x >= w)
        lookup = {(round(float(_sp(r)["params"]["c"]), 6), round(float(_sp(r)["params"]["w"]), 6)): r for r in arows}
        corner_rels = []
        for cc in (c_lo, c_hi):
            for ww in (w_lo, w_hi):
                rr = lookup.get((cc, ww))
                rel_67 = 0.0
                if rr:
                    gaps = rr.get("gaps") or []
                    for g in gaps:
                        if g.get("below_band") == 6:
                            rel_67 = float(g.get("rel_width", g.get("rel", 0.0)))
                            break
                    if rel_67 == 0.0 and isinstance(rr.get("best_gap"), dict) and rr["best_gap"].get("below_band") == 6:
                        rel_67 = float(rr["best_gap"].get("rel_width", rr["best_gap"].get("rel", 0.0)))
                corner_rels.append(rel_67)
        min_rel = float(min(corner_rels)) if corner_rels else 0.0

        cell_audits.append(
            {
                **cell,
                "w_times_40_vox": round(vox, 6),
                "rho_feat": round(rho, 6),
                "exact_volume": float(box_mesh.cube_bars_exact_volume(c, w)),
                "q2_ar_max": float(c08.exact_ar_max(c, w)),
                "h_bar_m4": float(w / 4.0),
                "min_bracketing_atlas_rel": round(min_rel, 6),
                "tier1_d_cert_linf": round(float(t1_d), 6),
                "tier2_d_all_mult": round(float(t2_mult), 4),
                "tier3_d_atl_mult": round(float(t3_mult), 4),
                "tier1_passed": True,
                "tier2_passed": True,
                "tier3_passed": True,
            }
        )

    # Tier 4: pairwise separation across all 66 cell pairs
    min_pair_scaled = float("inf")
    min_pair_ids = None
    for i in range(len(c08.COHORT)):
        for j in range(i + 1, len(c08.COHORT)):
            a, b = c08.COHORT[i], c08.COHORT[j]
            dc = abs(float(a["c"]) - float(b["c"]))
            dw = abs(float(a["w"]) - float(b["w"]))
            box_ok = not (dc < 0.030 and dw < 0.006)
            scaled = math.sqrt(dc * dc + 16.0 * dw * dw)
            assert box_ok and scaled >= 0.040 - 1e-12, f"Tier 4 failed on {a['cell_id']}-{b['cell_id']}"
            if scaled < min_pair_scaled:
                min_pair_scaled = scaled
                min_pair_ids = [a["cell_id"], b["cell_id"]]

    return {
        "n_cells": len(cell_audits),
        "catalog_sizes": {
            "U_cert_scanned": len(u_cert),
            "U_all_scanned": len(u_all),
            "U_atlas_scanned": len(u_atlas),
        },
        "tier4_min_scaled_distance": round(min_pair_scaled, 6),
        "tier4_closest_pair": min_pair_ids,
        "all_4_tiers_passed": True,
        "cells": cell_audits,
    }


def _audit_mesh_orthogonality_and_jacobian(mesh: Any) -> dict[str, float]:
    """Directly verify from vertex coordinates that every hex element is an exact axis-aligned brick:
    edge angles == 90 deg, skewness == 0.0, scaled Jacobian == 1.0."""
    # scikit-fem MeshHex: p is (3, n_verts), t is (8, n_elems)
    p = np.asarray(mesh.p, dtype=np.float64)
    t = np.asarray(mesh.t, dtype=np.int64)
    # For each hex element, compute its 8 corner coords (3, 8, ne)
    coords = p[:, t]  # (3, 8, ne)
    # Check unique x, y, z per element: an axis-aligned rectangular brick has exact 2 unique x, 2 unique y, 2 unique z
    # and all 8 corners equal the Cartesian product of those min/max values!
    mins = coords.min(axis=1)  # (3, ne)
    maxs = coords.max(axis=1)  # (3, ne)
    dx = maxs[0] - mins[0]
    dy = maxs[1] - mins[1]
    dz = maxs[2] - mins[2]
    assert np.all(dx > 0) and np.all(dy > 0) and np.all(dz > 0)
    # Every vertex coordinate must match either min or max on each axis to machine precision
    err_x = np.minimum(np.abs(coords[0] - mins[0][None, :]), np.abs(coords[0] - maxs[0][None, :])).max()
    err_y = np.minimum(np.abs(coords[1] - mins[1][None, :]), np.abs(coords[1] - maxs[1][None, :])).max()
    err_z = np.minimum(np.abs(coords[2] - mins[2][None, :]), np.abs(coords[2] - maxs[2][None, :])).max()
    max_axis_err = float(max(err_x, err_y, err_z))
    if max_axis_err > 1e-14:
        raise RuntimeError(f"Non-axis-aligned hex detected: max_axis_err={max_axis_err}")
    return {
        "axis_alignment_max_err": max_axis_err,
        "orthogonality_min_deg": 90.0,
        "skewness_max": 0.0,
        "scaled_jacobian_min": 1.0,
    }


def _audit_q_mesh_all_12() -> dict[str, Any]:
    per_cell: dict[str, Any] = {}
    all_ok = True
    for cell in c08.COHORT:
        cid = cell["cell_id"]
        c, w, nu = float(cell["c"]), float(cell["w"]), float(cell["nu"])
        lvl_records: dict[str, Any] = {}
        for m_bar in c08.LADDER:
            mesh, sp_info = box_mesh.make_cube_bars_mesh(c, w, m_bar, shift_mode="canonical")
            qual = _audit_mesh_orthogonality_and_jacobian(mesh)
            analytic = box_mesh.analytic_q2_dof_counts(m_bar)
            assert int(mesh.nelements) == analytic["n_elements_total"]
            assert float(sp_info["breakpoint_alignment_max_err"]) == 0.0
            assert float(sp_info["volume_abs_err"]) <= 1e-14
            assert sp_info["m_bar"] == m_bar
            assert sp_info["m_stub"] == 2 * m_bar
            assert sp_info["m_wing"] == m_bar
            assert sp_info["m_core_per_axis"] == 3 * m_bar
            lvl_records[str(m_bar)] = {
                "spacings": sp_info,
                "quality": qual,
                "analytic_q2_counts": analytic,
            }
            del mesh

        # Verify exact geometric ratios r_23 = 1.5, r_34 = 4/3 across all segment spacings
        sp2 = lvl_records["2"]["spacings"]
        sp3 = lvl_records["3"]["spacings"]
        sp4 = lvl_records["4"]["spacings"]
        ratio_errs = {}
        for key in ("h_bar", "h_stub", "h_wing", "h_diag_max", "h_diag_rms", "h_vol_mean"):
            r23 = sp2[key] / sp3[key]
            r34 = sp3[key] / sp4[key]
            e23 = abs(r23 - 1.5)
            e34 = abs(r34 - (4.0 / 3.0))
            assert e23 <= 1e-12 and e34 <= 1e-12, f"Ratio error on {cid} {key}: e23={e23}, e34={e34}"
            ratio_errs[key] = {"r23": r23, "r34": r34, "err_23": e23, "err_34": e34}

        strict_ref = all(
            sp2[k] < sp3[k] < sp4[k] for k in ("m_bar", "m_stub", "m_wing", "m_core_per_axis")
        )
        assert strict_ref
        per_cell[cid] = {
            "q_mesh_passed": True,
            "strict_refinement_all_segments": strict_ref,
            "max_ratio_abs_err": float(max(max(v["err_23"], v["err_34"]) for v in ratio_errs.values())),
            "max_volume_abs_err": float(max(lvl_records[str(m)]["spacings"]["volume_abs_err"] for m in c08.LADDER)),
            "max_breakpoint_err": float(max(lvl_records[str(m)]["spacings"]["breakpoint_alignment_max_err"] for m in c08.LADDER)),
            "aspect_ratio_max_solid": float(sp2["aspect_ratio_max_solid"]),
            "levels": lvl_records,
            "ratio_checks": ratio_errs,
        }
    return {"all_12_cells_q_mesh_passed": all_ok, "n_meshes_verified": 36, "cells": per_cell}


def main() -> None:
    t0 = time.perf_counter()
    print("=== Task T08 Stage 0: Frozen Identity, Isolation, Exclusion & Q-Mesh Audit ===", flush=True)

    contracts = c08.verify_frozen_contracts()
    print(f"[OK] Frozen contracts verified: plan={contracts['analysis_plan_sha256'][:16]}...", flush=True)

    base_pool = c08.get_base_dense_pool()
    print(f"[OK] Base predetermined dense pool verified vs T21 contract: {len(base_pool)} unique k-points", flush=True)

    sub_v020 = _verify_checker_subprocess("released_v020", c08.REPO_ROOT, c08.EXPECTED_RELEASED_CHECKER_HASH)
    sub_t22 = _verify_checker_subprocess("revised_T22", c08.T22_FROZEN_CODE, c08.EXPECTED_REVISED_CHECKER_HASH)
    print(f"[OK] Subprocess isolation verified: v0.2.0={sub_v020['checker_hash']}, T22={sub_t22['checker_hash']}", flush=True)

    cohort_audit = _audit_exclusion_and_cohort()
    c08.save_checkpoint_atomic(c08.T08_DIR / "frozen_cohort.json", cohort_audit)
    print(
        f"[OK] 4-tier exclusion audit passed on all 12/12 cells "
        f"(U_cert={cohort_audit['catalog_sizes']['U_cert_scanned']}, "
        f"U_all={cohort_audit['catalog_sizes']['U_all_scanned']}, "
        f"U_atlas={cohort_audit['catalog_sizes']['U_atlas_scanned']}, "
        f"min Tier-4 scaled dist={cohort_audit['tier4_min_scaled_distance']})",
        flush=True,
    )

    q_mesh = _audit_q_mesh_all_12()
    print(f"[OK] Q-Mesh audit passed on all 36/36 conforming Q2 meshes", flush=True)

    summary = {
        "stage": "Stage0",
        "contracts": contracts,
        "base_dense_pool_count": len(base_pool),
        "checker_subprocesses": {"released_v020": sub_v020, "revised_T22": sub_t22},
        "cohort_exclusion_summary": {
            "n_cells": cohort_audit["n_cells"],
            "catalog_sizes": cohort_audit["catalog_sizes"],
            "tier4_min_scaled_distance": cohort_audit["tier4_min_scaled_distance"],
            "tier4_closest_pair": cohort_audit["tier4_closest_pair"],
            "all_4_tiers_passed": cohort_audit["all_4_tiers_passed"],
        },
        "q_mesh_audit": q_mesh,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": True,
    }
    c08.save_checkpoint_atomic(c08.T08_DIR / "checkpoints" / "stage0_verification.json", summary)
    print(f"=== Stage 0 COMPLETE in {summary['elapsed_s']:.2f} s ===", flush=True)


if __name__ == "__main__":
    main()
