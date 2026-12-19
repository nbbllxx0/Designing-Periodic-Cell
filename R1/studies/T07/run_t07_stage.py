"""Staged confirmatory execution runner for Task T07 (Independent Curved PA12 Reference).

Stages (each runs in a clean isolated process with continuous ResourceMonitor & atomic checkpointing):
  --stage geom       : Geometry, Jacobian, watertightness, periodic pairing across L1-L3_s3 + O_h check on L1_s1
  --stage L1         : Stage A on L1_s1 (79-pt K_init + 3x3 multistart K_ms + T15 cert + alt/ARPACK + modal fields)
  --stage L2         : Stage B on L2_s2 (34 K37 + M-R pi/4 + K_gen + carried L1 + local verif + T15 cert + alt + modals)
  --stage L3_compact : Stage C on L3_compact (8 anchors + top carried L2 competitors, 100% T15 cert + modals)
  --stage L3_s3      : Stage D on L3_s3 (3-5 points: Gamma, k_lo*, k_hi*, R/X if distinct, 100% T15 cert + modals)
  --stage amm        : Stage E matched AMM hex8i same-k reference table (n=20,30,40 full union; n=60 at extrema & R/X)
"""
from __future__ import annotations

import argparse
import gc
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
for _p in (T07_DIR, T07_DIR.parent / "T01", T07_DIR.parent / "T15", T07_DIR.parent / "T16"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, ElementHex2, ElementVector

from pa12_mesh import (
    PA12_C,
    PA12_NU,
    PA12_W,
    PA12MeshParams,
    audit_pa12_mesh_geometry,
    build_pa12_curved_mesh,
    pa12_exact_geometry,
)
from skfem_bloch import PeriodicPairing, ResourceMonitor, SkfemBlochModel
from t07_core import (
    ARCHIVED_BASELINES,
    ARCHIVED_CLAIM,
    HOST_RAM_CAP_MIB,
    MESH_LEVELS,
    PA12EnergyDecomposer,
    PER_POINT_TIMEOUT_S,
    TOL_OH_SYMM_F,
    WaveVectorRegistry,
    atomic_write_json,
    build_frozen_initial_registry,
    f_star_to_khz,
    greedy_select_distinct,
    make_14_pattern_directions,
    run_cross_solver_checks,
    save_level_mesh_metadata,
    save_modal_field,
    solve_pa12_point_tight,
    to_ibz_over_pi,
)

CKPT_DIR = T07_DIR / "checkpoints"
MODAL_DIR = T07_DIR / "modal_fields"
REG_PATH = CKPT_DIR / "registry.json"
SEQ_PATH = CKPT_DIR / "sequence_map.json"


def load_or_init_registry() -> tuple[WaveVectorRegistry, dict[str, list[str]]]:
    if REG_PATH.exists() and SEQ_PATH.exists():
        with open(REG_PATH, "r", encoding="utf-8") as f:
            reg = WaveVectorRegistry.from_dict(json.load(f))
        with open(SEQ_PATH, "r", encoding="utf-8") as f:
            seq = json.load(f)
        return reg, seq
    reg, seq = build_frozen_initial_registry()
    atomic_write_json(REG_PATH, reg.to_dict())
    atomic_write_json(SEQ_PATH, seq)
    return reg, seq


def save_registry(reg: WaveVectorRegistry) -> None:
    atomic_write_json(REG_PATH, reg.to_dict())


def ckpt_path(level: str, k_id: str) -> Path:
    return CKPT_DIR / level / f"{k_id}.json"


def load_ckpt(level: str, k_id: str) -> dict[str, Any] | None:
    p = ckpt_path(level, k_id)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def is_on_sc_path_or_mr(k_pi: np.ndarray, tol: float = 1e-6) -> str:
    """Classify IBZ point: 'vertex', 'MR_leg', 'SC_path', or 'off_path_interior'."""
    x, y, z = float(k_pi[0]), float(k_pi[1]), float(k_pi[2])
    verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)]
    for vx, vy, vz in verts:
        if math.sqrt((x - vx) ** 2 + (y - vy) ** 2 + (z - vz) ** 2) <= tol:
            return "vertex"
    # M-R leg: x=1, y=1, 0 < z < 1
    if abs(x - 1.0) <= tol and abs(y - 1.0) <= tol and tol < z < 1.0 - tol:
        return "MR_leg"
    # SC_PATH legs: G-X (y=0,z=0), X-M (x=1,z=0), M-G (x=y,z=0), G-R (x=y=z), R-X (x=1,y=z)
    on_gx = abs(y) <= tol and abs(z) <= tol
    on_xm = abs(x - 1.0) <= tol and abs(z) <= tol
    on_mg = abs(x - y) <= tol and abs(z) <= tol
    on_gr = abs(x - y) <= tol and abs(y - z) <= tol
    on_rx = abs(x - 1.0) <= tol and abs(y - z) <= tol
    if on_gx or on_xm or on_mg or on_gr or on_rx:
        return "SC_path"
    return "off_path_interior"


# ---------------------------------------------------------------------------
# Stage 1: Geometry, Periodic Pairing & O_h Discrete Bloch Symmetry Audit
# ---------------------------------------------------------------------------
def run_stage_geom() -> None:
    print("=== T07 Stage: geom (Geometry, Pairing & O_h Symmetry Audit) ===", flush=True)
    t0 = time.perf_counter()
    load_or_init_registry()
    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        levels_out: dict[str, Any] = {}
        l1_bundle = None
        for lvl, tup in MESH_LEVELS.items():
            mp = PA12MeshParams(*tup)
            bundle = build_pa12_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
            ga = audit_pa12_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
            vb = Basis(bundle.mesh, ElementVector(ElementHex2()), intorder=5)
            pp = PeriodicPairing.from_basis(vb, tol=1e-10)
            mon.sample_now()
            levels_out[lvl] = {
                "mesh_params": mp.to_dict(),
                "build_stats": bundle.build_stats,
                "geometry_audit": ga,
                "pairing_audit": pp.audit,
            }
            if lvl == "L1_s1":
                l1_bundle = bundle
            print(
                f"  [{lvl}] elems={bundle.build_stats['n_elements']}, N_red={pp.audit['n_reduced']}, "
                f"watertight={ga['watertight_boundary_facet_check']['watertight_ok']}, "
                f"min_sjac={ga['jacobian']['scaled_jacobian_min']:.4f}, "
                f"vol_err={ga['volume_discrepancy']['rel_err']:.3e}, "
                f"int_max={ga['interface_discrepancy']['max_free_surface_err']:.3e}, "
                f"unmatched={pp.audit['unmatched_slaves']}, max_pair_dist={pp.audit['max_pairing_distance']:.2e}",
                flush=True,
            )

        # Discrete O_h Bloch symmetry verification on L1_s1
        assert l1_bundle is not None
        vol_l1 = levels_out["L1_s1"]["geometry_audit"]["volume_discrepancy"]["volume_mesh"]
        m_l1 = SkfemBlochModel(l1_bundle.mesh, element_kind="hex2", nu=PA12_NU, intorder=5, pairing_tol=1e-10)
        oh_points = {
            "K_gen": np.array([0.37, 0.21, 0.13], dtype=np.float64),
            "perm_xy": np.array([0.21, 0.37, 0.13], dtype=np.float64),
            "mirror_x": np.array([-0.37, 0.21, 0.13], dtype=np.float64),
            "inversion": np.array([-0.37, -0.21, -0.13], dtype=np.float64),
        }
        oh_res: dict[str, Any] = {}
        for name, k_pi in oh_points.items():
            r = solve_pa12_point_tight(m_l1, k_pi, vol_l1, certify_full=False)
            oh_res[name] = {
                "k_over_pi": k_pi.tolist(),
                "f_star_12": r["f_star"][:12],
                "lambda_12": r["lambda"][:12],
                "qualified_ok": r["qualified_ok"],
                "max_rel_res_K": r["max_rel_res_K_nonrigid"],
                "max_backward_err": r["max_backward_err_nonrigid"],
            }
            mon.sample_now()

        f_ref = np.asarray(oh_res["K_gen"]["f_star_12"], dtype=np.float64)
        oh_diffs: dict[str, float] = {}
        for name in ("perm_xy", "mirror_x", "inversion"):
            f_cmp = np.asarray(oh_res[name]["f_star_12"], dtype=np.float64)
            oh_diffs[name] = float(np.max(np.abs(f_cmp - f_ref)))
        max_oh_diff = max(oh_diffs.values())
        oh_pass = bool(max_oh_diff <= TOL_OH_SYMM_F and all(v["qualified_ok"] for v in oh_res.values()))
        print(f"  [O_h symmetry L1_s1] max |Delta f*| across bands 1-12 = {max_oh_diff:.3e} (pass={oh_pass})", flush=True)

    # Check strict monotone decay across primary (L1 -> L2 -> L3_compact) and self-similar (L1 -> L2 -> L3_s3)
    def _check_ladder(l1, l2, l3, require_h_max_strict: bool) -> dict[str, Any]:
        g1, g2, g3 = l1["geometry_audit"], l2["geometry_audit"], l3["geometry_audit"]
        t_hex = [g1["ligament_and_mesh_spacings"]["n_transverse_ligament_hexes"],
                 g2["ligament_and_mesh_spacings"]["n_transverse_ligament_hexes"],
                 g3["ligament_and_mesh_spacings"]["n_transverse_ligament_hexes"]]
        circ = [g1["ligament_and_mesh_spacings"]["n_circumferential_ligament_arcs"],
                g2["ligament_and_mesh_spacings"]["n_circumferential_ligament_arcs"],
                g3["ligament_and_mesh_spacings"]["n_circumferential_ligament_arcs"]]
        axial = [g1["ligament_and_mesh_spacings"]["n_axial_exposed_ligament_hexes"],
                 g2["ligament_and_mesh_spacings"]["n_axial_exposed_ligament_hexes"],
                 g3["ligament_and_mesh_spacings"]["n_axial_exposed_ligament_hexes"]]
        vol = [g1["volume_discrepancy"]["rel_err"], g2["volume_discrepancy"]["rel_err"], g3["volume_discrepancy"]["rel_err"]]
        afree = [g1["area_discrepancy"]["area_free_rel_err"], g2["area_discrepancy"]["area_free_rel_err"], g3["area_discrepancy"]["area_free_rel_err"]]
        aper = [g1["area_discrepancy"]["area_periodic_rel_err"], g2["area_discrepancy"]["area_periodic_rel_err"], g3["area_discrepancy"]["area_periodic_rel_err"]]
        imax = [g1["interface_discrepancy"]["max_free_surface_err"], g2["interface_discrepancy"]["max_free_surface_err"], g3["interface_discrepancy"]["max_free_surface_err"]]
        irms = [g1["interface_discrepancy"]["rms_free_surface_err"], g2["interface_discrepancy"]["rms_free_surface_err"], g3["interface_discrepancy"]["rms_free_surface_err"]]
        h_core = [g1["ligament_and_mesh_spacings"]["h_lig_core_trans"], g2["ligament_and_mesh_spacings"]["h_lig_core_trans"], g3["ligament_and_mesh_spacings"]["h_lig_core_trans"]]
        h_max = [g1["ligament_and_mesh_spacings"]["h_lig_trans_max"], g2["ligament_and_mesh_spacings"]["h_lig_trans_max"], g3["ligament_and_mesh_spacings"]["h_lig_trans_max"]]
        ok = (
            (t_hex[0] < t_hex[1] < t_hex[2])
            and (circ[0] < circ[1] < circ[2])
            and (axial[0] < axial[1] < axial[2])
            and (h_core[0] > h_core[1] > h_core[2])
            and ((h_max[0] > h_max[1] > h_max[2]) if require_h_max_strict else (h_max[0] > h_max[1] >= h_max[2]))
            and (vol[0] > vol[1] > vol[2])
            and (afree[0] > afree[1] > afree[2])
            and (aper[0] > aper[1] > aper[2])
            and (imax[0] > imax[1] > imax[2])
            and (irms[0] > irms[1] > irms[2])
        )
        return {
            "pass": bool(ok),
            "transverse_lig_hexes": t_hex,
            "circ_arcs": circ,
            "axial_hexes": axial,
            "h_lig_core_trans": h_core,
            "h_lig_trans_max": h_max,
            "vol_rel_err": vol,
            "area_free_rel_err": afree,
            "area_periodic_rel_err": aper,
            "interface_max_err": imax,
            "interface_rms_err": irms,
        }

    primary_ladder = _check_ladder(levels_out["L1_s1"], levels_out["L2_s2"], levels_out["L3_compact"], require_h_max_strict=False)
    selfsim_ladder = _check_ladder(levels_out["L1_s1"], levels_out["L2_s2"], levels_out["L3_s3"], require_h_max_strict=True)
    all_geom_ok = bool(
        all(
            v["geometry_audit"]["watertight_boundary_facet_check"]["watertight_ok"]
            and v["build_stats"]["max_shared_q2_node_mismatch"] <= 1e-11
            and v["geometry_audit"]["jacobian"]["same_sign_everywhere"]
            and v["geometry_audit"]["jacobian"]["scaled_jacobian_min"] >= 0.50
            and v["pairing_audit"]["unmatched_slaves"] == 0
            and v["pairing_audit"]["ambiguous_slaves"] == 0
            and v["pairing_audit"]["slave_to_slave_count"] == 0
            and v["pairing_audit"]["max_pairing_distance"] <= 1e-10
            and v["pairing_audit"]["boundary_bijection_ok"]
            for v in levels_out.values()
        )
        and primary_ladder["pass"]
        and selfsim_ladder["pass"]
        and oh_pass
    )
    out = {
        "stage": "geom",
        "exact_pa12_geometry": pa12_exact_geometry(PA12_C, PA12_W),
        "levels": levels_out,
        "primary_ladder_check": primary_ladder,
        "self_similar_ladder_check": selfsim_ladder,
        "oh_symmetry_L1_s1": {
            "points": oh_res,
            "max_abs_f_diffs_vs_Kgen": oh_diffs,
            "max_abs_f_diff_overall": max_oh_diff,
            "tol": TOL_OH_SYMM_F,
            "pass": oh_pass,
        },
        "all_geom_and_oh_pass": all_geom_ok,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "geom" / "geom_and_oh_audit.json", out)
    print(f"=== geom DONE in {out['t_stage_s']:.2f}s | all_pass={all_geom_ok} ===", flush=True)


# ---------------------------------------------------------------------------
# Helper: Evaluate or Load One Point on a Given Curved Level
# ---------------------------------------------------------------------------
def eval_or_load_point(
    level: str,
    k_id: str,
    k_over_pi: np.ndarray,
    model: SkfemBlochModel,
    vol_mesh: float,
    decomposer: PA12EnergyDecomposer,
    certify_full: bool,
    save_modal: bool,
    mon: ResourceMonitor,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    existing = load_ckpt(level, k_id)
    modal_file = MODAL_DIR / f"{level}_{k_id}.npz"
    need_cert_upgrade = existing is not None and certify_full and existing["certification"]["mode"] != "full_t15_brackets"
    need_modal = save_modal and not modal_file.exists()

    if existing is not None and not need_cert_upgrade and not need_modal:
        modal_meta = None
        if save_modal and modal_file.exists():
            cert = existing["certification"]
            orth_def = (
                cert["bracket_summary"]["max_m_orthogonality_defect"]
                if cert["mode"] == "full_t15_brackets"
                else cert["m_orthogonality_defect"]
            )
            modal_meta = {
                "file": str(modal_file.relative_to(T07_DIR.parent.parent)).replace("\\", "/"),
                "level": level,
                "k_id": k_id,
                "k_over_pi": existing["k_over_pi"],
                "nev_closed": int(existing["nev_closed"]),
                "m_orthogonality_defect": float(orth_def),
                "all_finite": True,
                "size_bytes": int(modal_file.stat().st_size),
            }
        return existing, modal_meta

    res = solve_pa12_point_tight(
        model,
        k_over_pi,
        vol_mesh=vol_mesh,
        decomposer=decomposer,
        certify_full=certify_full,
        return_vectors=save_modal,
    )
    mon.sample_now()
    modal_meta = None
    if save_modal:
        U_red = res.pop("_U_red")
        U_full = res.pop("_U_full")
        modal_meta = save_modal_field(level, k_id, res, U_red, U_full, MODAL_DIR)
    res["level"] = level
    res["k_id"] = k_id
    atomic_write_json(ckpt_path(level, k_id), res)
    cert_tag = "FULL" if certify_full else "SCR "
    print(
        f"  [{level}|{cert_tag}] {k_id:18s} k/pi=({k_over_pi[0]:.4f},{k_over_pi[1]:.4f},{k_over_pi[2]:.4f}) "
        f"f6={res['f6_star']:.6f} f7={res['f7_star']:.6f} nev={res['nev_closed']} "
        f"qual={res['qualified_ok']} rhs={res['n_rhs_solves_total']} t={res['timing_s']['total']:.1f}s "
        f"pardiso={res['pardiso_peak_mib']:.0f}MiB",
        flush=True,
    )
    return res, modal_meta


# ---------------------------------------------------------------------------
# Stage A: L1_s1 Complete Exploration + Frozen Multistart Search + Cross-Checks
# ---------------------------------------------------------------------------
def run_stage_L1() -> None:
    print("=== T07 Stage A: L1_s1 Exploration, Multistart Search, Full Cert & Cross-Checks ===", flush=True)
    t0 = time.perf_counter()
    reg, seq = load_or_init_registry()
    mp = PA12MeshParams(*MESH_LEVELS["L1_s1"])

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_pa12_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_pa12_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=PA12_NU, intorder=5, pairing_tol=1e-10)
        decomposer = PA12EnergyDecomposer(model, mp)
        save_level_mesh_metadata("L1_s1", bundle, model, decomposer, MODAL_DIR)
        mon.sample_now()

        results: dict[str, dict[str, Any]] = {}
        modal_records: dict[str, dict[str, Any]] = {}

        # A1: Evaluate all 79 points of K_init (vertices get full cert immediately; path points save modals)
        k_init_entries = reg.by_tag("K_init")
        assert len(k_init_entries) == 79
        for e in k_init_entries:
            k_id = e["k_id"]
            k_pi = np.asarray(e["k_over_pi"], dtype=np.float64)
            is_vert = "vertex" in e["tags"]
            is_path_save = ("K21" in e["tags"]) or ("K_MR_pi8" in e["tags"])
            r, mm = eval_or_load_point("L1_s1", k_id, k_pi, model, vol_mesh, decomposer, certify_full=is_vert, save_modal=is_path_save, mon=mon)
            results[k_id] = r
            if mm is not None:
                modal_records[k_id] = mm

        # A2: Frozen multistart pattern search (K_ms)
        init_cands_b6 = [(e["k_id"], np.asarray(e["k_over_pi"], dtype=np.float64), results[e["k_id"]]["f6_star"]) for e in k_init_entries]
        init_cands_b7 = [(e["k_id"], np.asarray(e["k_over_pi"], dtype=np.float64), results[e["k_id"]]["f7_star"]) for e in k_init_entries]
        starts_b6 = greedy_select_distinct(init_cands_b6, n_pick=3, maximize=True, min_sep_over_pi=0.10)
        starts_b7 = greedy_select_distinct(init_cands_b7, n_pick=3, maximize=False, min_sep_over_pi=0.10)
        print(f"  [L1_s1 multistart] band-6 starts: {starts_b6} | band-7 starts: {starts_b7}", flush=True)

        dirs14 = make_14_pattern_directions()
        steps_over_pi = [0.08, 0.04, 0.02]
        ms_trajectories: dict[str, list[dict[str, Any]]] = {"band6": [], "band7": []}
        ms_counter = 0

        for band_key, starts, maximize in [("band6", starts_b6, True), ("band7", starts_b7, False)]:
            val_field = "f6_star" if maximize else "f7_star"
            for s_idx, start_id in enumerate(starts):
                cur_id = start_id
                cur_k = np.asarray(reg.get(cur_id)["k_over_pi"], dtype=np.float64)
                cur_val = float(results[cur_id][val_field])
                traj = {
                    "start_rank": s_idx + 1,
                    "start_k_id": start_id,
                    "start_k_over_pi": cur_k.tolist(),
                    "start_val": cur_val,
                    "rounds": [],
                }
                for rd_idx, step in enumerate(steps_over_pi):
                    best_id = cur_id
                    best_k = cur_k.copy()
                    best_val = cur_val
                    n_new_eval = 0
                    n_reused = 0
                    for d_idx, dvec in enumerate(dirs14):
                        trial_k = to_ibz_over_pi(cur_k + step * dvec)
                        match_idx = reg.find_match(trial_k, tol=1e-5)
                        if match_idx is not None:
                            t_id = reg.entries[match_idx]["k_id"]
                            if t_id not in results:
                                tk_exact = np.asarray(reg.entries[match_idx]["k_over_pi"], dtype=np.float64)
                                r, _ = eval_or_load_point("L1_s1", t_id, tk_exact, model, vol_mesh, decomposer, certify_full=False, save_modal=False, mon=mon)
                                results[t_id] = r
                            t_val = float(results[t_id][val_field])
                            n_reused += 1
                        else:
                            ms_counter += 1
                            new_id = f"MS_{band_key}_s{s_idx+1}_r{rd_idx+1}_d{d_idx:02d}"
                            t_id, _ = reg.add(trial_k, new_id, ["K_ms", f"K_ms_{band_key}"])
                            save_registry(reg)
                            r, _ = eval_or_load_point("L1_s1", t_id, trial_k, model, vol_mesh, decomposer, certify_full=False, save_modal=False, mon=mon)
                            results[t_id] = r
                            t_val = float(r[val_field])
                            n_new_eval += 1
                        improved = (t_val > best_val) if maximize else (t_val < best_val)
                        if improved:
                            best_val = t_val
                            best_id = t_id
                            best_k = np.asarray(reg.get(t_id)["k_over_pi"], dtype=np.float64)
                    traj["rounds"].append({
                        "round": rd_idx + 1,
                        "step_over_pi": step,
                        "n_new_eval": n_new_eval,
                        "n_reused": n_reused,
                        "advanced": bool(best_id != cur_id),
                        "end_k_id": best_id,
                        "end_k_over_pi": best_k.tolist(),
                        "end_val": best_val,
                    })
                    cur_id, cur_k, cur_val = best_id, best_k, best_val
                traj["final_k_id"] = cur_id
                traj["final_k_over_pi"] = cur_k.tolist()
                traj["final_val"] = cur_val
                ms_trajectories[band_key].append(traj)
                print(
                    f"  [L1_s1 ms {band_key} #{s_idx+1}] {start_id} ({traj['start_val']:.6f}) -> {cur_id} ({cur_val:.6f})",
                    flush=True,
                )

        # A3: Select carried competing edge sites for L2_s2 (Section 3.2 item 2.4)
        all_cands_b6 = [(k_id, np.asarray(reg.get(k_id)["k_over_pi"], dtype=np.float64), r["f6_star"]) for k_id, r in results.items()]
        all_cands_b7 = [(k_id, np.asarray(reg.get(k_id)["k_over_pi"], dtype=np.float64), r["f7_star"]) for k_id, r in results.items()]
        top5_b6 = greedy_select_distinct(all_cands_b6, n_pick=5, maximize=True, min_sep_over_pi=0.05)
        top5_b7 = greedy_select_distinct(all_cands_b7, n_pick=5, maximize=False, min_sep_over_pi=0.05)

        l1_max_f6 = max(r["f6_star"] for r in results.values())
        l1_min_f7 = min(r["f7_star"] for r in results.values())
        l1_win_b6 = max(results.keys(), key=lambda kid: results[kid]["f6_star"])
        l1_win_b7 = min(results.keys(), key=lambda kid: results[kid]["f7_star"])

        # Base L2 set: K37 U K_MR_pi4 U {K_gen} (+ best L1 M-R point per band if on pi/8)
        base_l2_ids = {e["k_id"] for e in reg.entries if ("K37" in e["tags"] or "K_MR_pi4" in e["tags"] or "K_gen" in e["tags"])}
        mr_ids = [e["k_id"] for e in reg.entries if ("K_MR_pi8" in e["tags"] or e["k_id"] in ("M", "R"))]
        best_mr_b6 = max(mr_ids, key=lambda kid: results[kid]["f6_star"])
        best_mr_b7 = min(mr_ids, key=lambda kid: results[kid]["f7_star"])
        base_l2_ids.add(best_mr_b6)
        base_l2_ids.add(best_mr_b7)

        # Add up to 2 additional distinct points within 2% of L1 band-6 max or band-7 min
        picked_b6_coords = [np.asarray(reg.get(k)["k_over_pi"], dtype=np.float64) for k in top5_b6]
        picked_b7_coords = [np.asarray(reg.get(k)["k_over_pi"], dtype=np.float64) for k in top5_b7]
        near_b6 = [c for c in all_cands_b6 if c[2] >= 0.98 * l1_max_f6 and c[0] not in top5_b6]
        near_b7 = [c for c in all_cands_b7 if c[2] <= 1.02 * l1_min_f7 and c[0] not in top5_b7]
        extra_near_b6 = greedy_select_distinct(near_b6, n_pick=2, maximize=True, min_sep_over_pi=0.05, already_picked_coords=picked_b6_coords)
        extra_near_b7 = greedy_select_distinct(near_b7, n_pick=2, maximize=False, min_sep_over_pi=0.05, already_picked_coords=picked_b7_coords)

        # Combine carried list while capping strictly new points beyond base_l2_ids at 12
        carry_candidates = list(dict.fromkeys(top5_b6 + top5_b7 + extra_near_b6 + extra_near_b7))
        carry_new_only: list[str] = []
        for kid in carry_candidates:
            if kid not in base_l2_ids and len(carry_new_only) < 12:
                carry_new_only.append(kid)
        carry_all_for_cert = list(dict.fromkeys(["Gamma", "X", "M", "R", l1_win_b6, l1_win_b7, best_mr_b6, best_mr_b7] + top5_b6 + top5_b7 + carry_new_only))

        # A4: Upgrade all vertices + winners + carried competitors to FULL T15 certification & save their modals
        print(f"  [L1_s1 full cert & modals] certifying {len(carry_all_for_cert)} key sites...", flush=True)
        for kid in carry_all_for_cert:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            r, mm = eval_or_load_point("L1_s1", kid, k_pi, model, vol_mesh, decomposer, certify_full=True, save_modal=True, mon=mon)
            results[kid] = r
            if mm is not None:
                modal_records[kid] = mm

        # A5: Independent cross-solver checks (BlockShiftInvertAlt + ARPACKShiftInvert) at Gamma, winners, R, X
        xcheck_ids = list(dict.fromkeys(["Gamma", l1_win_b6, l1_win_b7, "R", "X"]))
        cross_checks: dict[str, Any] = {}
        print(f"  [L1_s1 cross-solver] running Alt + ARPACK on {xcheck_ids}...", flush=True)
        for kid in xcheck_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            cc = run_cross_solver_checks(model, k_pi, results[kid], run_arpack=True)
            cross_checks[kid] = cc
            mon.sample_now()
            print(
                f"    {kid:10s}: alt_pass={cc['alt_block_krylov']['pass']} (dlam={cc['alt_block_krylov']['max_abs_lam_diff']:.2e}), "
                f"arpack_pass={cc['arpack_shift_invert']['pass']} (dlam={cc['arpack_shift_invert']['max_abs_lam_diff']:.2e}, mm={cc['arpack_shift_invert']['inertia_max_abs_mismatch']})",
                flush=True,
            )

    summary = {
        "stage": "L1_s1",
        "n_unique_evaluated": len(results),
        "n_k_init": len(k_init_entries),
        "n_k_ms_new": len(results) - len(k_init_entries),
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "all_claim_inertia_eq_6": bool(all(r["certification"]["inertia_summary"]["all_claim_shifts_equal_6"] for r in results.values())),
        "winner_band6": {"k_id": l1_win_b6, "k_over_pi": reg.get(l1_win_b6)["k_over_pi"], "f6_star": results[l1_win_b6]["f6_star"], "f6_kHz": results[l1_win_b6]["f6_kHz"]},
        "winner_band7": {"k_id": l1_win_b7, "k_over_pi": reg.get(l1_win_b7)["k_over_pi"], "f7_star": results[l1_win_b7]["f7_star"], "f7_kHz": results[l1_win_b7]["f7_kHz"]},
        "best_mr_band6": {"k_id": best_mr_b6, "f6_star": results[best_mr_b6]["f6_star"]},
        "best_mr_band7": {"k_id": best_mr_b7, "f7_star": results[best_mr_b7]["f7_star"]},
        "top5_band6_distinct": top5_b6,
        "top5_band7_distinct": top5_b7,
        "carried_new_ids_for_L2": carry_new_only,
        "full_certified_ids": carry_all_for_cert,
        "multistart_starts": {"band6": starts_b6, "band7": starts_b7},
        "multistart_trajectories": ms_trajectories,
        "cross_solver_checks": cross_checks,
        "all_cross_checks_pass": bool(
            all(v["alt_block_krylov"]["pass"] and v["arpack_shift_invert"]["pass"] for v in cross_checks.values())
        ),
        "modal_fields_saved": modal_records,
        "decomposer_audit": decomposer.audit,
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L1_s1" / "_stage_summary.json", summary)
    print(
        f"=== L1_s1 DONE in {summary['t_stage_s']:.1f}s | eval={len(results)} | "
        f"b6_max={l1_win_b6}:{results[l1_win_b6]['f6_star']:.6f} | b7_min={l1_win_b7}:{results[l1_win_b7]['f7_star']:.6f} | "
        f"all_qual={summary['all_evaluated_qualified']} xcheck={summary['all_cross_checks_pass']} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage B: L2_s2 Full Checker Set + M-R + Carried Competitors + Local Verif
# ---------------------------------------------------------------------------
def run_stage_L2() -> None:
    print("=== T07 Stage B: L2_s2 Full Checker Set, M-R, Carried Competitors & Cross-Checks ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L1_s1" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l1_sum = json.load(f)

    # Assemble frozen L2 evaluation list
    k37_ids = [e["k_id"] for e in reg.by_tag("K37")]
    mr_pi4_ids = [e["k_id"] for e in reg.by_tag("K_MR_pi4")]
    best_mr_l1 = [l1_sum["best_mr_band6"]["k_id"], l1_sum["best_mr_band7"]["k_id"]]
    carry_new = list(l1_sum["carried_new_ids_for_L2"])
    l2_eval_ids = list(dict.fromkeys(k37_ids + mr_pi4_ids + ["K_gen"] + best_mr_l1 + carry_new))
    cert_l2_set = set(["Gamma", "X", "M", "R"] + l1_sum["top5_band6_distinct"] + l1_sum["top5_band7_distinct"] + best_mr_l1 + carry_new)
    modal_l2_set = set([e["k_id"] for e in reg.by_tag("path_pi4")] + list(cert_l2_set))
    print(f"  [L2_s2 plan] {len(l2_eval_ids)} unique points ({len(cert_l2_set)} full T15 cert, {len(modal_l2_set)} modals)", flush=True)

    mp = PA12MeshParams(*MESH_LEVELS["L2_s2"])
    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_pa12_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_pa12_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=PA12_NU, intorder=5, pairing_tol=1e-10)
        decomposer = PA12EnergyDecomposer(model, mp)
        save_level_mesh_metadata("L2_s2", bundle, model, decomposer, MODAL_DIR)
        mon.sample_now()

        results: dict[str, dict[str, Any]] = {}
        modal_records: dict[str, dict[str, Any]] = {}
        for kid in l2_eval_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            r, mm = eval_or_load_point(
                "L2_s2", kid, k_pi, model, vol_mesh, decomposer,
                certify_full=(kid in cert_l2_set),
                save_modal=(kid in modal_l2_set),
                mon=mon,
            )
            results[kid] = r
            if mm is not None:
                modal_records[kid] = mm

        # Non-vertex 6-axial-neighbor local verification on L2_s2 (Section 3.2 item 2)
        l2_win_b6 = max(results.keys(), key=lambda kid: results[kid]["f6_star"])
        l2_win_b7 = min(results.keys(), key=lambda kid: results[kid]["f7_star"])
        axial6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
        local_verif_log: dict[str, Any] = {}
        for bkey, win_id, maximize in [("band6", l2_win_b6, True), ("band7", l2_win_b7, False)]:
            if win_id in ("Gamma", "X", "M", "R"):
                local_verif_log[bkey] = {"triggered": False, "winner_is_vertex": win_id}
                continue
            w_k = np.asarray(reg.get(win_id)["k_over_pi"], dtype=np.float64)
            val_field = "f6_star" if maximize else "f7_star"
            w_val = float(results[win_id][val_field])
            neighbors_log = []
            for d_idx, dvec in enumerate(axial6):
                tk = to_ibz_over_pi(w_k + 0.02 * dvec)
                m_idx = reg.find_match(tk, tol=1e-5)
                if m_idx is not None:
                    tid = reg.entries[m_idx]["k_id"]
                    if tid not in results:
                        tk_ex = np.asarray(reg.entries[m_idx]["k_over_pi"], dtype=np.float64)
                        r, mm = eval_or_load_point("L2_s2", tid, tk_ex, model, vol_mesh, decomposer, certify_full=True, save_modal=True, mon=mon)
                        results[tid] = r
                        if mm is not None:
                            modal_records[tid] = mm
                else:
                    tid, _ = reg.add(tk, f"L2VER_{bkey}_d{d_idx}", ["L2_local_verif"])
                    save_registry(reg)
                    r, mm = eval_or_load_point("L2_s2", tid, tk, model, vol_mesh, decomposer, certify_full=True, save_modal=True, mon=mon)
                    results[tid] = r
                    if mm is not None:
                        modal_records[tid] = mm
                neighbors_log.append({"k_id": tid, "k_over_pi": reg.get(tid)["k_over_pi"], "val": float(results[tid][val_field])})
            local_verif_log[bkey] = {"triggered": True, "center_k_id": win_id, "center_val": w_val, "neighbors": neighbors_log}

        # Recompute final L2 winners after optional local verification
        l2_win_b6 = max(results.keys(), key=lambda kid: results[kid]["f6_star"])
        l2_win_b7 = min(results.keys(), key=lambda kid: results[kid]["f7_star"])

        # Select L3_compact point set per Section 3.2 item 3
        mandatory_l3 = ["Gamma", "X", "M", "R", "MR_4of8", "P_X_M_2of4", "P_G_X_2of4", "K_gen"]
        all_l2_b6 = [(kid, np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64), r["f6_star"]) for kid, r in results.items()]
        all_l2_b7 = [(kid, np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64), r["f7_star"]) for kid, r in results.items()]

        mr_l2_ids = [kid for kid in results if is_on_sc_path_or_mr(np.asarray(reg.get(kid)["k_over_pi"])) == "MR_leg"]
        off_l2_ids = [kid for kid in results if is_on_sc_path_or_mr(np.asarray(reg.get(kid)["k_over_pi"])) == "off_path_interior"]
        best_mr_l2_b6 = max(mr_l2_ids, key=lambda kid: results[kid]["f6_star"])
        best_mr_l2_b7 = min(mr_l2_ids, key=lambda kid: results[kid]["f7_star"])
        best_off_l2_b6 = max(off_l2_ids, key=lambda kid: results[kid]["f6_star"])
        best_off_l2_b7 = min(off_l2_ids, key=lambda kid: results[kid]["f7_star"])

        top4_b6 = greedy_select_distinct(all_l2_b6, n_pick=4, maximize=True, min_sep_over_pi=0.05)
        top4_b7 = greedy_select_distinct(all_l2_b7, n_pick=4, maximize=False, min_sep_over_pi=0.05)
        # Ensure overall winner, best M-R, and best strictly off-path/interior competitor are explicitly carried!
        l3_compact_ids = list(
            dict.fromkeys(
                mandatory_l3
                + [l2_win_b6, best_mr_l2_b6, best_off_l2_b6]
                + top4_b6
                + [l2_win_b7, best_mr_l2_b7, best_off_l2_b7]
                + top4_b7
            )
        )

        # Ensure every point carried to L3_compact has FULL T15 certification and saved modal field on L2_s2
        for kid in l3_compact_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            r, mm = eval_or_load_point("L2_s2", kid, k_pi, model, vol_mesh, decomposer, certify_full=True, save_modal=True, mon=mon)
            results[kid] = r
            if mm is not None:
                modal_records[kid] = mm

        # Independent cross-solver checks (BlockShiftInvertAlt) on L2_s2 at Gamma, winners, R, X
        xcheck_ids = list(dict.fromkeys(["Gamma", l2_win_b6, l2_win_b7, "R", "X"]))
        cross_checks: dict[str, Any] = {}
        print(f"  [L2_s2 cross-solver] running Alt on {xcheck_ids}...", flush=True)
        for kid in xcheck_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            cc = run_cross_solver_checks(model, k_pi, results[kid], run_arpack=False)
            cross_checks[kid] = cc
            mon.sample_now()
            print(
                f"    {kid:10s}: alt_pass={cc['alt_block_krylov']['pass']} "
                f"(dlam={cc['alt_block_krylov']['max_abs_lam_diff']:.2e}, t={cc['alt_block_krylov']['t_total_s']:.1f}s)",
                flush=True,
            )

    summary = {
        "stage": "L2_s2",
        "n_unique_evaluated": len(results),
        "evaluated_ids": list(results.keys()),
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "all_claim_inertia_eq_6": bool(all(r["certification"]["inertia_summary"]["all_claim_shifts_equal_6"] for r in results.values())),
        "winner_band6": {"k_id": l2_win_b6, "k_over_pi": reg.get(l2_win_b6)["k_over_pi"], "f6_star": results[l2_win_b6]["f6_star"], "f6_kHz": results[l2_win_b6]["f6_kHz"]},
        "winner_band7": {"k_id": l2_win_b7, "k_over_pi": reg.get(l2_win_b7)["k_over_pi"], "f7_star": results[l2_win_b7]["f7_star"], "f7_kHz": results[l2_win_b7]["f7_kHz"]},
        "best_mr_band6": {"k_id": best_mr_l2_b6, "f6_star": results[best_mr_l2_b6]["f6_star"]},
        "best_mr_band7": {"k_id": best_mr_l2_b7, "f7_star": results[best_mr_l2_b7]["f7_star"]},
        "best_offpath_band6": {"k_id": best_off_l2_b6, "f6_star": results[best_off_l2_b6]["f6_star"]},
        "best_offpath_band7": {"k_id": best_off_l2_b7, "f7_star": results[best_off_l2_b7]["f7_star"]},
        "top4_band6_distinct": top4_b6,
        "top4_band7_distinct": top4_b7,
        "local_verification": local_verif_log,
        "carried_ids_for_L3_compact": l3_compact_ids,
        "cross_solver_checks": cross_checks,
        "all_cross_checks_pass": bool(all(v["alt_block_krylov"]["pass"] for v in cross_checks.values())),
        "modal_fields_saved": modal_records,
        "decomposer_audit": decomposer.audit,
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L2_s2" / "_stage_summary.json", summary)
    print(
        f"=== L2_s2 DONE in {summary['t_stage_s']:.1f}s | eval={len(results)} | L3_compact_plan={len(l3_compact_ids)} pts | "
        f"b6_max={l2_win_b6}:{results[l2_win_b6]['f6_star']:.6f} | b7_min={l2_win_b7}:{results[l2_win_b7]['f7_star']:.6f} | "
        f"all_qual={summary['all_evaluated_qualified']} xcheck={summary['all_cross_checks_pass']} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage C: L3_compact (100% Full T15 Certification + Modals)
# ---------------------------------------------------------------------------
def run_stage_L3_compact() -> None:
    print("=== T07 Stage C: L3_compact (Mandatory Anchors + Carried Competitors, 100% Full T15 Cert) ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L2_s2" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l2_sum = json.load(f)

    l3_ids = list(l2_sum["carried_ids_for_L3_compact"])
    print(f"  [L3_compact plan] {len(l3_ids)} points: {l3_ids}", flush=True)
    mp = PA12MeshParams(*MESH_LEVELS["L3_compact"])

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_pa12_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_pa12_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=PA12_NU, intorder=5, pairing_tol=1e-10)
        decomposer = PA12EnergyDecomposer(model, mp)
        save_level_mesh_metadata("L3_compact", bundle, model, decomposer, MODAL_DIR)
        mon.sample_now()

        results: dict[str, dict[str, Any]] = {}
        modal_records: dict[str, dict[str, Any]] = {}
        aborted_reason: str | None = None
        for kid in l3_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            r, mm = eval_or_load_point("L3_compact", kid, k_pi, model, vol_mesh, decomposer, certify_full=True, save_modal=True, mon=mon)
            results[kid] = r
            if mm is not None:
                modal_records[kid] = mm
            gc.collect()
            if mon.peak_wset_mib > HOST_RAM_CAP_MIB:
                aborted_reason = f"Host RAM cap exceeded: {mon.peak_wset_mib:.1f} MiB > {HOST_RAM_CAP_MIB:.1f} MiB"
                print(f"  [STOPPING RULE] {aborted_reason}", flush=True)
                break
            if r["timing_s"]["total"] > PER_POINT_TIMEOUT_S["L3_compact"]:
                aborted_reason = f"Per-point timeout exceeded on {kid}: {r['timing_s']['total']:.1f}s > {PER_POINT_TIMEOUT_S['L3_compact']}s"
                print(f"  [STOPPING RULE] {aborted_reason}", flush=True)
                break

        l3_win_b6 = max(results.keys(), key=lambda kid: results[kid]["f6_star"])
        l3_win_b7 = min(results.keys(), key=lambda kid: results[kid]["f7_star"])

        # Select 3-5 points for Stage D (L3_s3) per Section 3.2 item 4
        s3_ids = list(dict.fromkeys(["Gamma", l3_win_b6, l3_win_b7, "R", "X"]))
        # If fewer than 5 points, check if any distinct runner-up is within 1% of winning extremum
        if len(s3_ids) < 5:
            b6_max = results[l3_win_b6]["f6_star"]
            b7_min = results[l3_win_b7]["f7_star"]
            runners = []
            for kid, r in results.items():
                if kid in s3_ids:
                    continue
                gap6 = (b6_max - r["f6_star"]) / b6_max
                gap7 = (r["f7_star"] - b7_min) / b7_min
                if gap6 <= 0.01 or gap7 <= 0.01:
                    runners.append((min(gap6, gap7), kid))
            runners.sort()
            for _, kid in runners:
                if len(s3_ids) < 5:
                    s3_ids.append(kid)
        s3_ids = s3_ids[:5]

    summary = {
        "stage": "L3_compact",
        "planned_ids": l3_ids,
        "n_unique_evaluated": len(results),
        "complete": bool(aborted_reason is None and len(results) == len(l3_ids)),
        "aborted_reason": aborted_reason,
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "all_claim_inertia_eq_6": bool(all(r["certification"]["inertia_summary"]["all_claim_shifts_equal_6"] for r in results.values())),
        "winner_band6": {"k_id": l3_win_b6, "k_over_pi": reg.get(l3_win_b6)["k_over_pi"], "f6_star": results[l3_win_b6]["f6_star"], "f6_kHz": results[l3_win_b6]["f6_kHz"]},
        "winner_band7": {"k_id": l3_win_b7, "k_over_pi": reg.get(l3_win_b7)["k_over_pi"], "f7_star": results[l3_win_b7]["f7_star"], "f7_kHz": results[l3_win_b7]["f7_kHz"]},
        "planned_ids_for_L3_s3": s3_ids,
        "modal_fields_saved": modal_records,
        "decomposer_audit": decomposer.audit,
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L3_compact" / "_stage_summary.json", summary)
    print(
        f"=== L3_compact DONE in {summary['t_stage_s']:.1f}s | eval={len(results)}/{len(l3_ids)} | "
        f"b6_max={l3_win_b6}:{results[l3_win_b6]['f6_star']:.6f} | b7_min={l3_win_b7}:{results[l3_win_b7]['f7_star']:.6f} | "
        f"L3_s3_plan={s3_ids} | all_qual={summary['all_evaluated_qualified']} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage D: L3_s3 Strictly Self-Similar Companion (3-5 points, 100% Full T15 Cert)
# ---------------------------------------------------------------------------
def run_stage_L3_s3() -> None:
    print("=== T07 Stage D: L3_s3 Self-Similar Companion (100% Full T15 Cert + Modals) ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L3_compact" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l3c_sum = json.load(f)

    s3_ids = list(l3c_sum["planned_ids_for_L3_s3"])
    print(f"  [L3_s3 plan] {len(s3_ids)} points: {s3_ids}", flush=True)
    mp = PA12MeshParams(*MESH_LEVELS["L3_s3"])

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_pa12_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_pa12_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=PA12_NU, intorder=5, pairing_tol=1e-10)
        decomposer = PA12EnergyDecomposer(model, mp)
        save_level_mesh_metadata("L3_s3", bundle, model, decomposer, MODAL_DIR)
        mon.sample_now()

        results: dict[str, dict[str, Any]] = {}
        modal_records: dict[str, dict[str, Any]] = {}
        aborted_reason: str | None = None
        for kid in s3_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            r, mm = eval_or_load_point("L3_s3", kid, k_pi, model, vol_mesh, decomposer, certify_full=True, save_modal=True, mon=mon)
            results[kid] = r
            if mm is not None:
                modal_records[kid] = mm
            gc.collect()
            if mon.peak_wset_mib > HOST_RAM_CAP_MIB:
                aborted_reason = f"Host RAM cap exceeded: {mon.peak_wset_mib:.1f} MiB > {HOST_RAM_CAP_MIB:.1f} MiB"
                print(f"  [STOPPING RULE] {aborted_reason}", flush=True)
                break
            if r["timing_s"]["total"] > PER_POINT_TIMEOUT_S["L3_s3"]:
                aborted_reason = f"Per-point timeout exceeded on {kid}: {r['timing_s']['total']:.1f}s > {PER_POINT_TIMEOUT_S['L3_s3']}s"
                print(f"  [STOPPING RULE] {aborted_reason}", flush=True)
                break

    summary = {
        "stage": "L3_s3",
        "planned_ids": s3_ids,
        "n_unique_evaluated": len(results),
        "complete": bool(aborted_reason is None and len(results) == len(s3_ids)),
        "aborted_reason": aborted_reason,
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "all_claim_inertia_eq_6": bool(all(r["certification"]["inertia_summary"]["all_claim_shifts_equal_6"] for r in results.values())),
        "modal_fields_saved": modal_records,
        "decomposer_audit": decomposer.audit,
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L3_s3" / "_stage_summary.json", summary)
    print(
        f"=== L3_s3 DONE in {summary['t_stage_s']:.1f}s | eval={len(results)}/{len(s3_ids)} | "
        f"complete={summary['complete']} | all_qual={summary['all_evaluated_qualified']} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage E: Matched AMM hex8i Same-k Reference Table (n=20, 30, 40, 60)
# ---------------------------------------------------------------------------
def _amm_solve_band67_with_residuals(
    ic: Any,
    k_rad: np.ndarray,
    f_lo: float,
    f_hi: float,
    nu: float,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Using unmodified amm.bloch.InertiaCounter & CellMesh, compute exact inertia counts at
    (f_lo, f_hi), tightened shift-invert Lanczos bands 6 & 7 (tol=1e-10), and Parlett M^{-1}-norm
    residual bounds."""
    from amm.bloch import c_t, f_to_sigma

    t0 = time.perf_counter()
    m = ic.mesh
    N = m.ndof
    Kd = m.csr_data(m.element_values("K", k_rad)).astype(np.complex128)
    Md = m.csr_data(m.element_values("M", k_rad)).astype(np.complex128)
    K = sp.csr_matrix((Kd, m.indices, m.indptr), shape=(N, N))
    M = sp.csr_matrix((Md, m.indices, m.indptr), shape=(N, N))
    K = (0.5 * (K + K.conj().T)).tocsr()
    M = (0.5 * (M + M.conj().T)).tocsr()

    # Exact inertia counts at f_lo and f_hi
    c_lo, c_hi = ic.counts(k_rad, [f_lo, f_hi])

    # Solve bands 6 (largest below f_lo) and 7 (smallest above f_hi) with tightened tol=1e-10 + eigenvectors
    def _solve_side(f_shift: float, side: str) -> dict[str, Any]:
        s = f_to_sigma(f_shift, nu)
        st = ic.solver.factor(m.real2n_upper(Kd - s * Md))
        def inv(x):
            x = np.asarray(x).ravel()
            y = ic.solver.solve(np.concatenate([x.real, x.imag]))
            return y[:N] + 1j * y[N:]
        op = spla.LinearOperator((N, N), matvec=inv, dtype=np.complex128)
        rng = np.random.default_rng(12345)
        v0 = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        nev = 4
        while True:
            w, V = spla.eigsh(K, k=nev, M=M, sigma=s, OPinv=op, which="LM", return_eigenvectors=True, tol=tol, v0=v0)
            w = np.real(w)
            fw = np.sqrt(np.clip(w, 0.0, None)) / (2.0 * np.pi * c_t(nu=nu))
            mask = (fw < f_shift) if side == "below" else (fw > f_shift)
            if np.any(mask) or nev >= 24:
                break
            nev *= 2
        idx_cand = np.flatnonzero(mask)
        if len(idx_cand) == 0:
            raise RuntimeError(f"AMM Lanczos failed to find mode on side={side} of {f_shift}")
        pick = idx_cand[int(np.argmax(fw[idx_cand]))] if side == "below" else idx_cand[int(np.argmin(fw[idx_cand]))]
        lam_v = float(w[pick])
        f_v = float(fw[pick])
        u = V[:, pick]
        u = u / math.sqrt(max(float(np.real(np.vdot(u, M @ u))), 1e-300))
        Ku = K @ u
        Mu = M @ u
        r = Ku - lam_v * Mu
        rel_res_K = float(np.linalg.norm(r) / max(np.linalg.norm(Ku), 1e-300))
        # Exact M^{-1}-norm residual bound via SPD Cholesky of M (or CG with diag precond? Use PARDISO mtype=2?
        # Even simpler and exact: reuse t15_solvers.PardisoHermitian2NSPD? Wait: we only need it once per k!
        # Actually M is real-2N Hermitian SPD; solving M z = r via CG with Jacobi precond on M converges in ~15 iters to 1e-14!)
        diagM = np.maximum(np.real(M.diagonal()), 1e-30)
        Minv_pre = spla.LinearOperator((N, N), matvec=lambda x: x / diagM, dtype=np.complex128)
        z, info_cg = spla.cg(M, r, rtol=1e-13, atol=0.0, maxiter=200, M=Minv_pre)
        m_cg_res = float(np.linalg.norm(M @ z - r) / max(np.linalg.norm(r), 1e-300))
        rho_Minv = math.sqrt(max(float(np.real(np.vdot(r, z))), 0.0))
        f_lo_b = float(math.sqrt(max(lam_v - rho_Minv, 0.0)) / (2.0 * np.pi * c_t(nu=nu)))
        f_hi_b = float(math.sqrt(max(lam_v + rho_Minv, 0.0)) / (2.0 * np.pi * c_t(nu=nu)))
        f_hw = 0.5 * (f_hi_b - f_lo_b)
        return {
            "lambda": lam_v,
            "f_star": f_v,
            "f_kHz": float(f_star_to_khz(f_v)),
            "rel_res_K": rel_res_K,
            "rho_Minv_delta_lam": rho_Minv,
            "f_star_halfwidth_Minv": f_hw,
            "m_cg_rel_res": m_cg_res,
            "m_cg_info": int(info_cg),
            "factor_perturbed": int(st["n_perturbed"]),
        }

    b6 = _solve_side(f_lo, "below")
    b7 = _solve_side(f_hi, "above")
    return {
        "counts": {"f_lo": c_lo, "f_hi": c_hi},
        "inertia_ok": bool(
            c_lo["below"] == 6 and c_hi["below"] == 6
            and c_lo["odd"] == 0 and c_hi["odd"] == 0
            and c_lo["perturbed"] == 0 and c_hi["perturbed"] == 0
        ),
        "band6": b6,
        "band7": b7,
        "f6_star": b6["f_star"],
        "f7_star": b7["f_star"],
        "f6_kHz": b6["f_kHz"],
        "f7_kHz": b7["f_kHz"],
        "t_total_s": round(time.perf_counter() - t0, 4),
    }


def run_stage_amm() -> None:
    print("=== T07 Stage E: Matched AMM hex8i Same-k Reference Table (n=20, 30, 40, 60) ===", flush=True)
    t0 = time.perf_counter()
    parent_repo = Path("C:/AI/AgenticMetamaterials")
    if str(parent_repo) not in sys.path:
        sys.path.insert(0, str(parent_repo))
    from amm import bloch as amm_bloch, fem as amm_fem, geometry as amm_geom

    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L2_s2" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l2_sum = json.load(f)
    with open(CKPT_DIR / "L3_compact" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l3c_sum = json.load(f)

    # Full union: K37 U K_MR_pi8 U all L2 evaluated U all L3 carried
    union_ids = list(
        dict.fromkeys(
            [e["k_id"] for e in reg.by_tag("K37")]
            + [e["k_id"] for e in reg.by_tag("K_MR_pi8")]
            + list(l2_sum["evaluated_ids"])
            + list(l3c_sum["planned_ids"])
        )
    )
    n60_ids = list(
        dict.fromkeys([
            l3c_sum["winner_band6"]["k_id"],
            l3c_sum["winner_band7"]["k_id"],
            "R",
            "X",
            "Gamma",
            "M",
        ])
    )
    spec = {"family": "resonator", "kind": "sphere_ligaments", "params": {"c": PA12_C, "w": PA12_W}}
    f_lo, f_hi = ARCHIVED_CLAIM["f_lo"], ARCHIVED_CLAIM["f_hi"]
    print(f"  [AMM plan] n=20,30,40 on {len(union_ids)} unique k; n=60 on {n60_ids}", flush=True)

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        per_n_summary: dict[str, Any] = {}
        for n, kid_list in [(20, union_ids), (30, union_ids), (40, union_ids), (60, n60_ids)]:
            cov, sub, info = amm_geom.design_cell(spec, n, phase=0.0)
            mesh = amm_fem.build_mesh(cov, sub=sub, nu=PA12_NU)
            ic = amm_bloch.InertiaCounter(mesh)
            lvl_tag = f"amm_n{n}"
            n_res: dict[str, Any] = {}
            try:
                for kid in kid_list:
                    existing = load_ckpt(lvl_tag, kid)
                    if existing is not None:
                        n_res[kid] = existing
                        continue
                    k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
                    r = _amm_solve_band67_with_residuals(ic, k_pi * np.pi, f_lo, f_hi, PA12_NU, tol=1e-10)
                    r["n"] = int(n)
                    r["k_id"] = kid
                    r["k_over_pi"] = k_pi.tolist()
                    atomic_write_json(ckpt_path(lvl_tag, kid), r)
                    n_res[kid] = r
                    mon.sample_now()
            finally:
                ic.free()

            r_f6 = n_res["R"]["f6_star"]
            x_f7 = n_res["X"]["f7_star"]
            max_f6_id = max(n_res.keys(), key=lambda k: n_res[k]["f6_star"])
            min_f7_id = min(n_res.keys(), key=lambda k: n_res[k]["f7_star"])
            # Check reproduction of archived v6/v15 edges
            arch_edges = ARCHIVED_BASELINES["v6_raw_edges"].get(str(n)) or ARCHIVED_BASELINES["v15_raw_edges"].get(str(n))
            repro_lo = abs(r_f6 - arch_edges[0]) if arch_edges else None
            repro_hi = abs(x_f7 - arch_edges[1]) if arch_edges else None
            per_n_summary[str(n)] = {
                "n": int(n),
                "ndof": int(mesh.ndof),
                "density": float(info["density"]),
                "n_k_evaluated": len(n_res),
                "all_inertia_ok": bool(all(v["inertia_ok"] for v in n_res.values())),
                "max_rel_res_K": float(max(max(v["band6"]["rel_res_K"], v["band7"]["rel_res_K"]) for v in n_res.values())),
                "max_f_star_hw_Minv": float(max(max(v["band6"]["f_star_halfwidth_Minv"], v["band7"]["f_star_halfwidth_Minv"]) for v in n_res.values())),
                "R_f6_star": float(r_f6),
                "X_f7_star": float(x_f7),
                "max_f6_over_evaluated": {"k_id": max_f6_id, "f6_star": float(n_res[max_f6_id]["f6_star"])},
                "min_f7_over_evaluated": {"k_id": min_f7_id, "f7_star": float(n_res[min_f7_id]["f7_star"])},
                "archived_v6_v15_edges": arch_edges,
                "abs_diff_vs_archived_lo": repro_lo,
                "abs_diff_vs_archived_hi": repro_hi,
                "repro_within_1e-7": bool(repro_lo <= 1e-7 and repro_hi <= 1e-7) if arch_edges else None,
            }
            print(
                f"  [AMM n={n:2d}] ndof={mesh.ndof:6d} k={len(n_res):2d} R_f6={r_f6:.6f} (d_arch={repro_lo:.2e}) "
                f"X_f7={x_f7:.6f} (d_arch={repro_hi:.2e}) max_f6={max_f6_id}:{n_res[max_f6_id]['f6_star']:.6f} "
                f"min_f7={min_f7_id}:{n_res[min_f7_id]['f7_star']:.6f}",
                flush=True,
            )

    out = {
        "stage": "amm",
        "union_ids": union_ids,
        "n60_ids": n60_ids,
        "per_resolution": per_n_summary,
        "all_repro_within_1e-7": bool(all(v["repro_within_1e-7"] for v in per_n_summary.values())),
        "all_inertia_ok": bool(all(v["all_inertia_ok"] for v in per_n_summary.values())),
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "amm" / "_stage_summary.json", out)
    print(f"=== AMM DONE in {out['t_stage_s']:.1f}s | all_repro={out['all_repro_within_1e-7']} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["geom", "L1", "L2", "L3_compact", "L3_s3", "amm"])
    args = parser.parse_args()
    if args.stage == "geom":
        run_stage_geom()
    elif args.stage == "L1":
        run_stage_L1()
    elif args.stage == "L2":
        run_stage_L2()
    elif args.stage == "L3_compact":
        run_stage_L3_compact()
    elif args.stage == "L3_s3":
        run_stage_L3_s3()
    elif args.stage == "amm":
        run_stage_amm()


if __name__ == "__main__":
    main()
