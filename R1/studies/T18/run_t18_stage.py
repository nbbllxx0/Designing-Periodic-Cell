"""Staged confirmatory execution runner for Task T18 (Independent Curved BCC Reference).

Follows tasks/T18/ANALYSIS_PLAN.md strictly. Each stage runs in a clean isolated process
with continuous ResourceMonitor and atomic per-(level, k_id) JSON checkpointing:
  --stage geom       : Geometry, Jacobian, watertightness, periodic pairing (all 5 levels) + O_h check (L1_s1)
  --stage L1         : Stage A on L1_s1 (78-pt K_init + 3x3 multistart K_ms + T15 cert + bnd-sens + alt/ARPACK)
  --stage L2         : Stage B on L2_s2 (33 K37 + M-R + K_gen + carried L1 + local verif stencil + bnd-sens + L_mid + alt)
  --stage L3_s3      : Stage C on L3_s3 (9 mandatory anchors + carried L2 competitors, 100% full T15 cert)
  --stage L3_compact : Fixed-boundary radial-interior anchor at L3 winner(s) (or fallback third level if L3_s3 capped)
  --stage amm        : Stage D matched AMM hex8i same-k reference table (n=20,30,40 + n=30 grid phases)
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

T18_DIR = Path(__file__).resolve().parent
for _p in (T18_DIR, T18_DIR.parent / "T01", T18_DIR.parent / "T15", T18_DIR.parent / "T17"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, ElementHex2, ElementVector

from bcc_mesh import (
    BCC_NU,
    BCC_R,
    BCC_r,
    BCCMeshParams,
    audit_bcc_mesh_geometry,
    bcc_exact_geometry,
    build_bcc_curved_mesh,
)
from skfem_bloch import PeriodicPairing, ResourceMonitor, SkfemBlochModel
from t18_core import (
    ALL_7_CANONICAL_WRAPS,
    ARCHIVED_BASELINES,
    ARCHIVED_GUARDED_SAFE_INTERVAL,
    ARCHIVED_MARGINAL_CLAIM,
    ARCHIVED_NOMINAL_CLAIM,
    BELOW_BAND,
    BND_SENS_DELTA_R,
    BND_SENS_DELTA_r,
    HOST_RAM_CAP_MIB,
    MESH_LEVELS,
    PER_POINT_TIMEOUT_S,
    TOL_OH_SYMM_F,
    TOL_PHASE,
    WaveVectorRegistry,
    atomic_write_json,
    audit_prolongation_phases,
    build_frozen_initial_registry,
    f_star_to_khz,
    greedy_select_distinct,
    is_on_sc_path_or_mr,
    make_14_pattern_directions,
    run_cross_solver_checks,
    solve_bcc_point_tight,
    to_ibz_over_pi,
)

CKPT_DIR = T18_DIR / "checkpoints"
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


def eval_or_load_point(
    level: str,
    k_id: str,
    k_over_pi: np.ndarray,
    model: SkfemBlochModel,
    vol_mesh: float,
    certify_full: bool,
    mon: ResourceMonitor,
) -> dict[str, Any]:
    existing = load_ckpt(level, k_id)
    need_cert_upgrade = (
        existing is not None
        and certify_full
        and existing["certification"]["mode"] != "full_t15_brackets"
    )
    if existing is not None and not need_cert_upgrade:
        return existing

    res = solve_bcc_point_tight(
        model,
        k_over_pi,
        vol_mesh=vol_mesh,
        certify_full=certify_full,
    )
    mon.sample_now()
    res["level"] = level
    res["k_id"] = k_id
    atomic_write_json(ckpt_path(level, k_id), res)
    cert_tag = "FULL" if certify_full else "SCR "
    print(
        f"  [{level}|{cert_tag}] {k_id:20s} k/pi=({k_over_pi[0]:.4f},{k_over_pi[1]:.4f},{k_over_pi[2]:.4f}) "
        f"f12={res['f12_star']:.6f} f13={res['f13_star']:.6f} nev={res['nev_closed']} "
        f"qual={res['qualified_ok']} rhs={res['n_rhs_solves_total']} t={res['timing_s']['total']:.1f}s "
        f"pardiso={res['pardiso_peak_mib']:.0f}MiB",
        flush=True,
    )
    return res


def run_boundary_sensitivity_probes(
    level: str,
    mesh_tuple: tuple[int, int, int, int],
    target_kids: list[str],
    reg: WaveVectorRegistry,
    mon: ResourceMonitor,
) -> dict[str, Any]:
    """Run frozen symmetric finite-difference boundary-perturbation probes (R +/- 1e-3, r +/- 1e-3)
    at target_kids on `level`, with full geometry audit and full T15 certification."""
    probe_specs = [
        ("R_plus", "Rnode_plus", BCC_R + BND_SENS_DELTA_R, BCC_r),
        ("R_minus", "Rnode_minus", BCC_R - BND_SENS_DELTA_R, BCC_r),
        ("r_plus", "rstrut_plus", BCC_R, BCC_r + BND_SENS_DELTA_r),
        ("r_minus", "rstrut_minus", BCC_R, BCC_r - BND_SENS_DELTA_r),
    ]
    probes_out: dict[str, Any] = {}
    for pname, dir_tag, R_p, r_p in probe_specs:
        exact_p = bcc_exact_geometry(R_p, r_p)
        assert exact_p["all_intersections_clean_and_disjoint"], f"Perturbed BCC {pname} failed clean intersection check"
        mp = BCCMeshParams(*mesh_tuple, R=R_p, r=r_p)
        # Use case-distinct folder names (Windows NTFS is case-insensitive!)
        lvl_key = f"{level}_bnd_{dir_tag}"
        all_cached = all(
            (load_ckpt(lvl_key, kid) is not None and load_ckpt(lvl_key, kid)["certification"]["mode"] == "full_t15_brackets")
            for kid in target_kids
        )
        meta_path = CKPT_DIR / lvl_key / "_geom_meta.json"
        if all_cached and meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                geom_meta = json.load(f)
            pt_results = {kid: load_ckpt(lvl_key, kid) for kid in target_kids}
        else:
            bundle = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
            ga = audit_bcc_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
            vol_m = ga["volume_discrepancy"]["volume_mesh"]
            model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
            mon.sample_now()
            geom_meta = {
                "probe": pname,
                "R": float(R_p),
                "r": float(r_p),
                "exact_clean_and_disjoint": bool(exact_p["all_intersections_clean_and_disjoint"]),
                "watertight_ok": bool(ga["watertight_boundary_facet_check"]["watertight_ok"]),
                "same_sign_everywhere": bool(ga["jacobian"]["same_sign_everywhere"]),
                "scaled_jacobian_min": float(ga["jacobian"]["scaled_jacobian_min"]),
                "vol_rel_err": float(ga["volume_discrepancy"]["rel_err"]),
                "max_interface_err": float(ga["interface_discrepancy"]["max_free_surface_err"]),
                "pairing_unmatched": int(model.pairing.audit["unmatched_slaves"]),
                "pairing_max_dist": float(model.pairing.audit["max_pairing_distance"]),
            }
            atomic_write_json(meta_path, geom_meta)
            pt_results = {}
            for kid in target_kids:
                k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
                pt_results[kid] = eval_or_load_point(lvl_key, kid, k_pi, model, vol_m, certify_full=True, mon=mon)
            del model, bundle
            gc.collect()

        probes_out[pname] = {
            "R": float(R_p),
            "r": float(r_p),
            "geom_meta": geom_meta,
            "points": {
                kid: {
                    "f12_star": pt_results[kid]["f12_star"],
                    "f13_star": pt_results[kid]["f13_star"],
                    "qualified_ok": pt_results[kid]["qualified_ok"],
                    "band12_rel_hw": pt_results[kid]["certification"]["band12_bracket"]["rel_f_star_halfwidth"],
                    "band13_rel_hw": pt_results[kid]["certification"]["band13_bracket"]["rel_f_star_halfwidth"],
                }
                for kid in target_kids
            },
        }

    # Compute central finite-difference sensitivities S_R and S_r per target kid and band
    sensitivities: dict[str, Any] = {}
    for kid in target_kids:
        f12_Rp = probes_out["R_plus"]["points"][kid]["f12_star"]
        f12_Rm = probes_out["R_minus"]["points"][kid]["f12_star"]
        f12_rp = probes_out["r_plus"]["points"][kid]["f12_star"]
        f12_rm = probes_out["r_minus"]["points"][kid]["f12_star"]
        f13_Rp = probes_out["R_plus"]["points"][kid]["f13_star"]
        f13_Rm = probes_out["R_minus"]["points"][kid]["f13_star"]
        f13_rp = probes_out["r_plus"]["points"][kid]["f13_star"]
        f13_rm = probes_out["r_minus"]["points"][kid]["f13_star"]
        sensitivities[kid] = {
            "S_R_band12": (f12_Rp - f12_Rm) / (2.0 * BND_SENS_DELTA_R),
            "S_r_band12": (f12_rp - f12_rm) / (2.0 * BND_SENS_DELTA_r),
            "S_R_band13": (f13_Rp - f13_Rm) / (2.0 * BND_SENS_DELTA_R),
            "S_r_band13": (f13_rp - f13_rm) / (2.0 * BND_SENS_DELTA_r),
            "delta_R": BND_SENS_DELTA_R,
            "delta_r": BND_SENS_DELTA_r,
        }
    all_ok = bool(
        all(
            p["geom_meta"]["exact_clean_and_disjoint"]
            and p["geom_meta"]["watertight_ok"]
            and p["geom_meta"]["same_sign_everywhere"]
            and p["geom_meta"]["scaled_jacobian_min"] >= 0.50
            and p["geom_meta"]["pairing_unmatched"] == 0
            and all(pt["qualified_ok"] for pt in p["points"].values())
            for p in probes_out.values()
        )
    )
    return {
        "level": level,
        "target_kids": list(target_kids),
        "probes": probes_out,
        "sensitivities": sensitivities,
        "all_probes_qualified": all_ok,
    }


def run_local_verification_stencil(
    level: str,
    win_ids_by_band: dict[str, str],
    results: dict[str, dict[str, Any]],
    reg: WaveVectorRegistry,
    model: SkfemBlochModel,
    vol_mesh: float,
    mon: ResourceMonitor,
) -> dict[str, Any]:
    """Frozen local verification stencil (ANALYSIS_PLAN.md Section 3.2 item 2).
    - If winner is Gamma (or ||k||_2 <= 0.02*pi): evaluate along 3 irreducible cubic rays
      d_1=(1,0,0), d_2=(1,1,0)/sqrt(2), d_3=(1,1,1)/sqrt(3) from Gamma at t_1=0.005*pi, t_2=0.01*pi (6 pts).
    - If away from Gamma: evaluate along 6 axial directions +/-e_x, +/-e_y, +/-e_z at 0.01*pi
      (and 0.005*pi along inward-projecting rays if on an IBZ boundary face/edge/vertex), projected via to_ibz.
    """
    unique_centers = list(dict.fromkeys(win_ids_by_band.values()))
    stencils: dict[str, Any] = {}
    cubic_rays = [
        ("ray_100", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        ("ray_110", np.array([1.0, 1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)),
        ("ray_111", np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)),
    ]
    axial6 = [
        ("px", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        ("mx", np.array([-1.0, 0.0, 0.0], dtype=np.float64)),
        ("py", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
        ("my", np.array([0.0, -1.0, 0.0], dtype=np.float64)),
        ("pz", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
        ("mz", np.array([0.0, 0.0, -1.0], dtype=np.float64)),
    ]

    for center_id in unique_centers:
        c_k = np.asarray(reg.get(center_id)["k_over_pi"], dtype=np.float64)
        c_norm = float(np.linalg.norm(c_k))
        if c_norm <= 0.02:
            # Gamma / near-Gamma 3-ray x 2-radii stencil from Gamma
            origin = np.zeros(3, dtype=np.float64)
            rays_log: dict[str, Any] = {}
            for rname, dvec in cubic_rays:
                pts_log = []
                for t_lbl, t_val in [("t1_0p005", 0.005), ("t2_0p010", 0.010)]:
                    tk = to_ibz_over_pi(origin + t_val * dvec)
                    m_idx = reg.find_match(tk, tol=1e-12)
                    if m_idx is not None:
                        tid = reg.entries[m_idx]["k_id"]
                    else:
                        tid, _ = reg.add(tk, f"L2VER_G_{rname}_{t_lbl}", ["L2_local_verif"])
                        save_registry(reg)
                    if tid not in results or results[tid]["certification"]["mode"] != "full_t15_brackets":
                        r = eval_or_load_point(level, tid, np.asarray(reg.get(tid)["k_over_pi"], dtype=np.float64), model, vol_mesh, certify_full=True, mon=mon)
                        results[tid] = r
                    pts_log.append({
                        "t_over_pi": t_val,
                        "k_id": tid,
                        "k_over_pi": reg.get(tid)["k_over_pi"],
                        "f12_star": results[tid]["f12_star"],
                        "f13_star": results[tid]["f13_star"],
                        "qualified_ok": results[tid]["qualified_ok"],
                    })
                rays_log[rname] = pts_log
            stencils[center_id] = {
                "center_k_id": center_id,
                "center_k_over_pi": c_k.tolist(),
                "stencil_type": "gamma_3ray_2radii",
                "origin_k_id": "Gamma",
                "radii_over_pi": [0.005, 0.010],
                "rays": rays_log,
            }
        else:
            # Away from Gamma: 6 axial directions at 0.01*pi (plus 0.005*pi along inward-projecting rays if on boundary)
            on_bnd = (
                abs(c_k[0] - 1.0) < 1e-6
                or abs(c_k[2]) < 1e-6
                or abs(c_k[0] - c_k[1]) < 1e-6
                or abs(c_k[1] - c_k[2]) < 1e-6
            )
            axes_log: dict[str, Any] = {}
            for dname, dvec in axial6:
                steps = [0.005, 0.010] if on_bnd else [0.010]
                pts_log = []
                for step in steps:
                    tk = to_ibz_over_pi(c_k + step * dvec)
                    if float(np.linalg.norm(tk - c_k)) <= 1e-8:
                        continue
                    m_idx = reg.find_match(tk, tol=1e-7)
                    if m_idx is not None:
                        tid = reg.entries[m_idx]["k_id"]
                    else:
                        s_lbl = f"{int(round(step * 1000)):03d}"
                        tid, _ = reg.add(tk, f"L2VER_{center_id}_{dname}_{s_lbl}", ["L2_local_verif"])
                        save_registry(reg)
                    if tid not in results or results[tid]["certification"]["mode"] != "full_t15_brackets":
                        r = eval_or_load_point(level, tid, np.asarray(reg.get(tid)["k_over_pi"], dtype=np.float64), model, vol_mesh, certify_full=True, mon=mon)
                        results[tid] = r
                    pts_log.append({
                        "step_over_pi": step,
                        "k_id": tid,
                        "k_over_pi": reg.get(tid)["k_over_pi"],
                        "f12_star": results[tid]["f12_star"],
                        "f13_star": results[tid]["f13_star"],
                        "qualified_ok": results[tid]["qualified_ok"],
                    })
                axes_log[dname] = pts_log
            stencils[center_id] = {
                "center_k_id": center_id,
                "center_k_over_pi": c_k.tolist(),
                "stencil_type": "non_gamma_axial6",
                "on_ibz_boundary": bool(on_bnd),
                "axes": axes_log,
            }
    return {
        "win_ids_by_band_before_stencil": dict(win_ids_by_band),
        "stencils": stencils,
    }


# ---------------------------------------------------------------------------
# Stage 1: Geometry, Periodic Pairing & O_h Discrete Bloch Symmetry Audit
# ---------------------------------------------------------------------------
def run_stage_geom() -> None:
    print("=== T18 Stage 1: geom (Geometry, Periodic Pairing & O_h Symmetry Audit) ===", flush=True)
    t0 = time.perf_counter()
    load_or_init_registry()
    k_gen_rad = np.array([0.37, 0.21, 0.13], dtype=np.float64) * np.pi

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        levels_out: dict[str, Any] = {}
        l1_bundle = None
        for lvl, tup in MESH_LEVELS.items():
            mp = BCCMeshParams(*tup)
            bundle = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
            ga = audit_bcc_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
            vb = Basis(bundle.mesh, ElementVector(ElementHex2()), intorder=5)
            pp = PeriodicPairing.from_basis(vb, tol=1e-10)
            # Explicit prolongation phase entry check at K_gen (zero assembly needed!)
            P = pp.prolongation(k_gen_rad)
            expected_phases = np.exp(1j * (pp.slave_wraps.astype(np.float64) @ k_gen_rad))
            actual_s = np.asarray(P[pp.slave_dofs, pp.slave_master_red]).ravel()
            max_s_err = float(np.max(np.abs(actual_s - expected_phases))) if len(expected_phases) else 0.0
            actual_m = np.asarray(P[pp.master_dofs, np.arange(pp.n_reduced, dtype=np.int64)]).ravel()
            max_m_err = float(np.max(np.abs(actual_m - 1.0))) if len(actual_m) else 0.0
            phase_chk = {
                "n_slaves_checked": int(len(expected_phases)),
                "max_slave_phase_abs_err": max_s_err,
                "max_master_one_abs_err": max_m_err,
                "max_entry_abs_err": max(max_s_err, max_m_err),
            }
            wraps_counts = pp.audit.get("wrap_slave_counts", {})
            all_7_wraps_active = all(int(wraps_counts.get(w, 0)) > 0 for w in ALL_7_CANONICAL_WRAPS)
            mon.sample_now()

            levels_out[lvl] = {
                "mesh_params": mp.to_dict(),
                "build_stats": bundle.build_stats,
                "geometry_audit": ga,
                "pairing_audit": {**pp.audit, "all_7_canonical_wraps_active": all_7_wraps_active},
                "phase_check_Kgen": phase_chk,
            }
            if lvl == "L1_s1":
                l1_bundle = bundle
            print(
                f"  [{lvl:10s}] elems={bundle.build_stats['n_elements']:4d}, N_red={pp.audit['n_reduced']:6d}, "
                f"watertight={ga['watertight_boundary_facet_check']['watertight_ok']}, "
                f"min_sjac={ga['jacobian']['scaled_jacobian_min']:.4f}, "
                f"vol_err={ga['volume_discrepancy']['rel_err']:.3e}, "
                f"int_max={ga['interface_discrepancy']['max_free_surface_err']:.3e}, "
                f"unmatched={pp.audit['unmatched_slaves']}, 7wraps={all_7_wraps_active}, "
                f"phase_err={phase_chk['max_entry_abs_err']:.1e}",
                flush=True,
            )

        # Discrete O_h Bloch symmetry verification on L1_s1 across bands 1..18
        assert l1_bundle is not None
        vol_l1 = levels_out["L1_s1"]["geometry_audit"]["volume_discrepancy"]["volume_mesh"]
        m_l1 = SkfemBlochModel(l1_bundle.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
        oh_points = {
            "K_gen": np.array([0.37, 0.21, 0.13], dtype=np.float64),
            "perm_xy": np.array([0.21, 0.37, 0.13], dtype=np.float64),
            "mirror_x": np.array([-0.37, 0.21, 0.13], dtype=np.float64),
            "inversion": np.array([-0.37, -0.21, -0.13], dtype=np.float64),
        }
        oh_res: dict[str, Any] = {}
        for name, k_pi in oh_points.items():
            r = solve_bcc_point_tight(m_l1, k_pi, vol_l1, certify_full=False)
            oh_res[name] = {
                "k_over_pi": k_pi.tolist(),
                "nev_closed": int(r["nev_closed"]),
                "f_star_18": r["f_star"][:18],
                "lambda_18": r["lambda"][:18],
                "qualified_ok": r["qualified_ok"],
                "max_rel_res_K": r["max_rel_res_K_nonrigid"],
                "max_backward_err": r["max_backward_err_nonrigid"],
            }
            mon.sample_now()

        f_ref = np.asarray(oh_res["K_gen"]["f_star_18"], dtype=np.float64)
        oh_diffs: dict[str, float] = {}
        for name in ("perm_xy", "mirror_x", "inversion"):
            f_cmp = np.asarray(oh_res[name]["f_star_18"], dtype=np.float64)
            oh_diffs[name] = float(np.max(np.abs(f_cmp - f_ref)))
        max_oh_diff = max(oh_diffs.values())
        oh_pass = bool(max_oh_diff <= TOL_OH_SYMM_F and all(v["qualified_ok"] for v in oh_res.values()))
        print(f"  [O_h symmetry L1_s1] max |Delta f*| across bands 1-18 = {max_oh_diff:.3e} (pass={oh_pass})", flush=True)

    # Check strict monotone decay across primary self-similar ladder (L1_s1 -> L2_s2 -> L3_s3) and fallback (L1_s1 -> L2_s2 -> L3_compact)
    def _check_ladder(l1: dict[str, Any], l2: dict[str, Any], l3: dict[str, Any], require_h_max_strict: bool) -> dict[str, Any]:
        g1, g2, g3 = l1["geometry_audit"], l2["geometry_audit"], l3["geometry_audit"]
        s1, s2, s3 = g1["strut_and_mesh_spacings"], g2["strut_and_mesh_spacings"], g3["strut_and_mesh_spacings"]
        t_hex = [s1["n_transverse_strut_hexes"], s2["n_transverse_strut_hexes"], s3["n_transverse_strut_hexes"]]
        q2_nodes = [s1["n_transverse_strut_q2_nodes"], s2["n_transverse_strut_q2_nodes"], s3["n_transverse_strut_q2_nodes"]]
        circ = [s1["n_circumferential_strut_arcs"], s2["n_circumferential_strut_arcs"], s3["n_circumferential_strut_arcs"]]
        axial = [s1["n_axial_exposed_strut_jacket_hexes"], s2["n_axial_exposed_strut_jacket_hexes"], s3["n_axial_exposed_strut_jacket_hexes"]]
        h_core = [s1["h_strut_core_trans"], s2["h_strut_core_trans"], s3["h_strut_core_trans"]]
        h_max = [s1["h_strut_trans_max"], s2["h_strut_trans_max"], s3["h_strut_trans_max"]]
        vol = [g1["volume_discrepancy"]["rel_err"], g2["volume_discrepancy"]["rel_err"], g3["volume_discrepancy"]["rel_err"]]
        afree = [g1["area_discrepancy"]["area_free_rel_err"], g2["area_discrepancy"]["area_free_rel_err"], g3["area_discrepancy"]["area_free_rel_err"]]
        aper = [g1["area_discrepancy"]["area_periodic_rel_err"], g2["area_discrepancy"]["area_periodic_rel_err"], g3["area_discrepancy"]["area_periodic_rel_err"]]
        imax = [g1["interface_discrepancy"]["max_free_surface_err"], g2["interface_discrepancy"]["max_free_surface_err"], g3["interface_discrepancy"]["max_free_surface_err"]]
        irms = [g1["interface_discrepancy"]["rms_free_surface_err"], g2["interface_discrepancy"]["rms_free_surface_err"], g3["interface_discrepancy"]["rms_free_surface_err"]]
        ok = (
            (t_hex[0] < t_hex[1] < t_hex[2])
            and (q2_nodes[0] < q2_nodes[1] < q2_nodes[2])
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
            "transverse_strut_hexes": t_hex,
            "transverse_strut_q2_nodes": q2_nodes,
            "circ_arcs": circ,
            "axial_jacket_hexes": axial,
            "h_strut_core_trans": h_core,
            "h_strut_trans_max": h_max,
            "vol_rel_err": vol,
            "area_free_rel_err": afree,
            "area_periodic_rel_err": aper,
            "interface_max_err": imax,
            "interface_rms_err": irms,
        }

    primary_ladder = _check_ladder(levels_out["L1_s1"], levels_out["L2_s2"], levels_out["L3_s3"], require_h_max_strict=True)
    fallback_ladder = _check_ladder(levels_out["L1_s1"], levels_out["L2_s2"], levels_out["L3_compact"], require_h_max_strict=False)

    all_geom_ok = bool(
        all(
            v["geometry_audit"]["exact_reference"]["all_intersections_clean_and_disjoint"]
            and v["geometry_audit"]["watertight_boundary_facet_check"]["watertight_ok"]
            and v["build_stats"]["max_shared_q2_node_mismatch"] <= 1e-11
            and v["geometry_audit"]["jacobian"]["same_sign_everywhere"]
            and v["geometry_audit"]["jacobian"]["scaled_jacobian_min"] >= 0.50
            and v["pairing_audit"]["unmatched_slaves"] == 0
            and v["pairing_audit"]["ambiguous_slaves"] == 0
            and v["pairing_audit"]["slave_to_slave_count"] == 0
            and v["pairing_audit"]["max_pairing_distance"] <= 1e-10
            and v["pairing_audit"]["boundary_bijection_ok"]
            and v["pairing_audit"]["all_7_canonical_wraps_active"]
            and v["phase_check_Kgen"]["max_entry_abs_err"] <= TOL_PHASE
            for v in levels_out.values()
        )
        and primary_ladder["pass"]
        and fallback_ladder["pass"]
        and oh_pass
    )
    out = {
        "stage": "geom",
        "exact_bcc_geometry": bcc_exact_geometry(BCC_R, BCC_r),
        "levels": levels_out,
        "primary_self_similar_ladder_check": primary_ladder,
        "fallback_compact_ladder_check": fallback_ladder,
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
# Stage A: L1_s1 Complete Exploration + Frozen Multistart Search + Bnd-Sens + Cross-Checks
# ---------------------------------------------------------------------------
def run_stage_L1() -> None:
    print("=== T18 Stage A: L1_s1 Exploration, Multistart Search, Full Cert, Bnd-Sens & Cross-Checks ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    mp = BCCMeshParams(*MESH_LEVELS["L1_s1"])

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_bcc_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
        mon.sample_now()

        results: dict[str, dict[str, Any]] = {}

        # A1: Evaluate all 78 points of K_init (vertices + K_gen get full cert immediately)
        k_init_entries = reg.by_tag("K_init")
        assert len(k_init_entries) == 78
        for e in k_init_entries:
            k_id = e["k_id"]
            k_pi = np.asarray(e["k_over_pi"], dtype=np.float64)
            is_anchor = ("vertex" in e["tags"]) or (k_id == "K_gen")
            results[k_id] = eval_or_load_point("L1_s1", k_id, k_pi, model, vol_mesh, certify_full=is_anchor, mon=mon)

        # A2: Frozen multistart local pattern search (K_ms)
        init_cands_b12 = [(e["k_id"], np.asarray(e["k_over_pi"], dtype=np.float64), results[e["k_id"]]["f12_star"]) for e in k_init_entries]
        init_cands_b13 = [(e["k_id"], np.asarray(e["k_over_pi"], dtype=np.float64), results[e["k_id"]]["f13_star"]) for e in k_init_entries]
        starts_b12 = greedy_select_distinct(init_cands_b12, n_pick=3, maximize=True, min_sep_over_pi=0.10)
        starts_b13 = greedy_select_distinct(init_cands_b13, n_pick=3, maximize=False, min_sep_over_pi=0.10)
        print(f"  [L1_s1 multistart] band-12 starts: {starts_b12} | band-13 starts: {starts_b13}", flush=True)

        dirs14 = make_14_pattern_directions()
        steps_over_pi = [0.08, 0.04, 0.02]
        ms_trajectories: dict[str, list[dict[str, Any]]] = {"band12": [], "band13": []}

        # Track global best after each round across the 3 starts of each band
        for band_key, starts, maximize in [("band12", starts_b12, True), ("band13", starts_b13, False)]:
            val_field = "f12_star" if maximize else "f13_star"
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
                    start_round_val = cur_val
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
                                tk_ex = np.asarray(reg.entries[match_idx]["k_over_pi"], dtype=np.float64)
                                results[t_id] = eval_or_load_point("L1_s1", t_id, tk_ex, model, vol_mesh, certify_full=False, mon=mon)
                            t_val = float(results[t_id][val_field])
                            n_reused += 1
                        else:
                            new_id = f"MS_{band_key}_s{s_idx+1}_r{rd_idx+1}_d{d_idx:02d}"
                            t_id, _ = reg.add(trial_k, new_id, ["K_ms", f"K_ms_{band_key}"])
                            save_registry(reg)
                            results[t_id] = eval_or_load_point("L1_s1", t_id, trial_k, model, vol_mesh, certify_full=False, mon=mon)
                            t_val = float(results[t_id][val_field])
                            n_new_eval += 1
                        improved = (t_val > best_val) if maximize else (t_val < best_val)
                        if improved:
                            best_val = t_val
                            best_id = t_id
                            best_k = np.asarray(reg.get(t_id)["k_over_pi"], dtype=np.float64)
                    inward_imp = (best_val - start_round_val) if maximize else (start_round_val - best_val)
                    traj["rounds"].append({
                        "round": rd_idx + 1,
                        "step_over_pi": step,
                        "n_new_eval": n_new_eval,
                        "n_reused": n_reused,
                        "advanced": bool(best_id != cur_id),
                        "inward_improvement": float(max(0.0, inward_imp)),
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

        # Final-round inward improvement Delta_{ms,last,b} (round 3: 0.04*pi -> 0.02*pi)
        # Global best after round 2 vs after round 3 across all starts of that band (plus max per-start diagnostic)
        b12_r2_best = max(max(t["rounds"][1]["end_val"] for t in ms_trajectories["band12"]), max(results[e["k_id"]]["f12_star"] for e in k_init_entries))
        b12_r3_best = max(max(t["rounds"][2]["end_val"] for t in ms_trajectories["band12"]), b12_r2_best)
        delta_ms_last_b12_global = float(max(0.0, b12_r3_best - b12_r2_best))
        delta_ms_last_b12_per_start = float(max(t["rounds"][2]["inward_improvement"] for t in ms_trajectories["band12"]))

        b13_r2_best = min(min(t["rounds"][1]["end_val"] for t in ms_trajectories["band13"]), min(results[e["k_id"]]["f13_star"] for e in k_init_entries))
        b13_r3_best = min(min(t["rounds"][2]["end_val"] for t in ms_trajectories["band13"]), b13_r2_best)
        delta_ms_last_b13_global = float(max(0.0, b13_r2_best - b13_r3_best))
        delta_ms_last_b13_per_start = float(max(t["rounds"][2]["inward_improvement"] for t in ms_trajectories["band13"]))

        # A3: Select carried competing edge sites for L2_s2 (Section 3.2 item 2.4)
        all_cands_b12 = [(kid, np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64), r["f12_star"]) for kid, r in results.items()]
        all_cands_b13 = [(kid, np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64), r["f13_star"]) for kid, r in results.items()]
        top5_b12 = greedy_select_distinct(all_cands_b12, n_pick=5, maximize=True, min_sep_over_pi=0.05)
        top5_b13 = greedy_select_distinct(all_cands_b13, n_pick=5, maximize=False, min_sep_over_pi=0.05)

        l1_win_b12 = max(results.keys(), key=lambda kid: results[kid]["f12_star"])
        l1_win_b13 = min(results.keys(), key=lambda kid: results[kid]["f13_star"])
        l1_max_f12 = results[l1_win_b12]["f12_star"]
        l1_min_f13 = results[l1_win_b13]["f13_star"]

        base_l2_ids = {e["k_id"] for e in reg.entries if ("K37" in e["tags"] or "K_MR_pi4" in e["tags"] or "K_gen" in e["tags"])}
        mr_leg_ids = [e["k_id"] for e in reg.entries if "K_MR_pi8" in e["tags"]]
        best_mr_b12 = max(mr_leg_ids, key=lambda kid: results[kid]["f12_star"])
        best_mr_b13 = min(mr_leg_ids, key=lambda kid: results[kid]["f13_star"])
        base_l2_ids.add(best_mr_b12)
        base_l2_ids.add(best_mr_b13)

        picked_b12_coords = [np.asarray(reg.get(k)["k_over_pi"], dtype=np.float64) for k in top5_b12]
        picked_b13_coords = [np.asarray(reg.get(k)["k_over_pi"], dtype=np.float64) for k in top5_b13]
        near_b12 = [c for c in all_cands_b12 if c[2] >= 0.98 * l1_max_f12 and c[0] not in top5_b12]
        near_b13 = [c for c in all_cands_b13 if c[2] <= 1.02 * l1_min_f13 and c[0] not in top5_b13]
        extra_near_b12 = greedy_select_distinct(near_b12, n_pick=2, maximize=True, min_sep_over_pi=0.05, already_picked_coords=picked_b12_coords)
        extra_near_b13 = greedy_select_distinct(near_b13, n_pick=2, maximize=False, min_sep_over_pi=0.05, already_picked_coords=picked_b13_coords)

        carry_candidates = list(dict.fromkeys(top5_b12 + top5_b13 + extra_near_b12 + extra_near_b13))
        carry_new_only: list[str] = []
        for kid in carry_candidates:
            if kid not in base_l2_ids and len(carry_new_only) < 12:
                carry_new_only.append(kid)

        carry_all_for_cert = list(
            dict.fromkeys(["Gamma", "X", "M", "R", "K_gen", l1_win_b12, l1_win_b13, best_mr_b12, best_mr_b13] + top5_b12 + top5_b13 + carry_new_only)
        )

        # A4: Upgrade all vertices + K_gen + winners + carried competitors to FULL T15 certification
        print(f"  [L1_s1 full cert] certifying {len(carry_all_for_cert)} key sites...", flush=True)
        for kid in carry_all_for_cert:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            results[kid] = eval_or_load_point("L1_s1", kid, k_pi, model, vol_mesh, certify_full=True, mon=mon)

        # A5: Independent cross-solver checks (Alt + ARPACK) at winners and K_gen
        xcheck_ids = list(dict.fromkeys([l1_win_b12, l1_win_b13, "K_gen"]))
        cross_checks: dict[str, Any] = {}
        print(f"  [L1_s1 cross-solver] running Alt + ARPACK on {xcheck_ids}...", flush=True)
        for kid in xcheck_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            cc = run_cross_solver_checks(model, k_pi, results[kid], run_arpack=True)
            cross_checks[kid] = cc
            mon.sample_now()
            print(
                f"    {kid:12s}: alt_pass={cc['alt_block_krylov']['pass']} (dlam={cc['alt_block_krylov']['max_abs_lam_diff']:.2e}), "
                f"arpack_pass={cc['arpack_shift_invert']['pass']} (dlam={cc['arpack_shift_invert']['max_abs_lam_diff']:.2e}, "
                f"mm={cc['arpack_shift_invert']['inertia_max_abs_mismatch']})",
                flush=True,
            )

        # A6: Boundary-perturbation sensitivity cross-check on L1_s1 at unique winning extremizer(s)
        win_unique_l1 = list(dict.fromkeys([l1_win_b12, l1_win_b13]))
        print(f"  [L1_s1 bnd-sens] running 4 perturbed meshes at {win_unique_l1}...", flush=True)
        bnd_sens_l1 = run_boundary_sensitivity_probes("L1_s1", MESH_LEVELS["L1_s1"], win_unique_l1, reg, mon)
        for kid, sv in bnd_sens_l1["sensitivities"].items():
            print(
                f"    L1 bnd-sens {kid}: S_R(12)={sv['S_R_band12']:.4f}, S_r(12)={sv['S_r_band12']:.4f}, "
                f"S_R(13)={sv['S_R_band13']:.4f}, S_r(13)={sv['S_r_band13']:.4f}",
                flush=True,
            )

    summary = {
        "stage": "L1_s1",
        "n_unique_evaluated": len(results),
        "n_k_init": len(k_init_entries),
        "n_k_ms_new": len(results) - len(k_init_entries),
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "all_nominal_claim_inertia_eq_12": bool(
            all(r["certification"]["inertia_summary"]["all_nominal_claim_shifts_equal_12"] for r in results.values())
        ),
        "winner_band12": {
            "k_id": l1_win_b12,
            "k_over_pi": reg.get(l1_win_b12)["k_over_pi"],
            "f12_star": results[l1_win_b12]["f12_star"],
            "f12_kHz": results[l1_win_b12]["f12_kHz"],
        },
        "winner_band13": {
            "k_id": l1_win_b13,
            "k_over_pi": reg.get(l1_win_b13)["k_over_pi"],
            "f13_star": results[l1_win_b13]["f13_star"],
            "f13_kHz": results[l1_win_b13]["f13_kHz"],
        },
        "best_mr_band12": {"k_id": best_mr_b12, "f12_star": results[best_mr_b12]["f12_star"]},
        "best_mr_band13": {"k_id": best_mr_b13, "f13_star": results[best_mr_b13]["f13_star"]},
        "top5_band12_distinct": top5_b12,
        "top5_band13_distinct": top5_b13,
        "carried_new_ids_for_L2": carry_new_only,
        "full_certified_ids": carry_all_for_cert,
        "multistart_starts": {"band12": starts_b12, "band13": starts_b13},
        "multistart_trajectories": ms_trajectories,
        "delta_ms_last": {
            "band12_global": delta_ms_last_b12_global,
            "band12_max_per_start": delta_ms_last_b12_per_start,
            "band13_global": delta_ms_last_b13_global,
            "band13_max_per_start": delta_ms_last_b13_per_start,
        },
        "cross_solver_checks": cross_checks,
        "all_cross_checks_pass": bool(
            all(v["alt_block_krylov"]["pass"] and v["arpack_shift_invert"]["pass"] for v in cross_checks.values())
        ),
        "boundary_sensitivity_L1": bnd_sens_l1,
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L1_s1" / "_stage_summary.json", summary)
    print(
        f"=== L1_s1 DONE in {summary['t_stage_s']:.1f}s | eval={len(results)} | "
        f"b12_max={l1_win_b12}:{results[l1_win_b12]['f12_star']:.6f} | b13_min={l1_win_b13}:{results[l1_win_b13]['f13_star']:.6f} | "
        f"all_qual={summary['all_evaluated_qualified']} xcheck={summary['all_cross_checks_pass']} bnd_ok={bnd_sens_l1['all_probes_qualified']} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage B: L2_s2 Full Checker Set + M-R + Carried Competitors + Local Stencil + Bnd-Sens + L_mid + Alt
# ---------------------------------------------------------------------------
def run_stage_L2() -> None:
    print("=== T18 Stage B: L2_s2 Checker Set, M-R, Carried Competitors, Local Stencil, Bnd-Sens, L_mid & Cross-Checks ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L1_s1" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l1_sum = json.load(f)

    # Assemble frozen L2 evaluation list (Section 3.2 item 2)
    k37_ids = [e["k_id"] for e in reg.by_tag("K37")]
    mr_pi4_ids = [e["k_id"] for e in reg.by_tag("K_MR_pi4")]
    best_mr_l1 = [l1_sum["best_mr_band12"]["k_id"], l1_sum["best_mr_band13"]["k_id"]]
    carry_new = list(l1_sum["carried_new_ids_for_L2"])
    l2_eval_ids = list(dict.fromkeys(k37_ids + mr_pi4_ids + ["K_gen"] + best_mr_l1 + carry_new))
    cert_l2_set = set(
        ["Gamma", "X", "M", "R", "K_gen"]
        + l1_sum["top5_band12_distinct"]
        + l1_sum["top5_band13_distinct"]
        + best_mr_l1
        + carry_new
    )
    print(f"  [L2_s2 plan] {len(l2_eval_ids)} unique points ({len(cert_l2_set)} full T15 cert)", flush=True)

    mp = BCCMeshParams(*MESH_LEVELS["L2_s2"])
    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_bcc_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
        mon.sample_now()

        results: dict[str, dict[str, Any]] = {}
        for kid in l2_eval_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            results[kid] = eval_or_load_point("L2_s2", kid, k_pi, model, vol_mesh, certify_full=(kid in cert_l2_set), mon=mon)

        # Ensure initial winners are full-T15-certified
        l2_win_b12_pre = max(results.keys(), key=lambda kid: results[kid]["f12_star"])
        l2_win_b13_pre = min(results.keys(), key=lambda kid: results[kid]["f13_star"])
        for wid in list(dict.fromkeys([l2_win_b12_pre, l2_win_b13_pre])):
            if results[wid]["certification"]["mode"] != "full_t15_brackets":
                k_pi = np.asarray(reg.get(wid)["k_over_pi"], dtype=np.float64)
                results[wid] = eval_or_load_point("L2_s2", wid, k_pi, model, vol_mesh, certify_full=True, mon=mon)

        # Frozen local verification stencil around winning extremizer(s)
        print(f"  [L2_s2 local stencil] running around band12={l2_win_b12_pre}, band13={l2_win_b13_pre}...", flush=True)
        local_stencil = run_local_verification_stencil(
            "L2_s2",
            {"band12": l2_win_b12_pre, "band13": l2_win_b13_pre},
            results,
            reg,
            model,
            vol_mesh,
            mon,
        )

        # Final L2 winners after local verification stencil
        l2_win_b12 = max(results.keys(), key=lambda kid: results[kid]["f12_star"])
        l2_win_b13 = min(results.keys(), key=lambda kid: results[kid]["f13_star"])
        win_unique_l2 = list(dict.fromkeys([l2_win_b12, l2_win_b13]))
        for wid in win_unique_l2:
            if results[wid]["certification"]["mode"] != "full_t15_brackets":
                k_pi = np.asarray(reg.get(wid)["k_over_pi"], dtype=np.float64)
                results[wid] = eval_or_load_point("L2_s2", wid, k_pi, model, vol_mesh, certify_full=True, mon=mon)

        # Independent cross-solver Alt check on L2_s2 at winners and K_gen
        xcheck_ids = list(dict.fromkeys(win_unique_l2 + ["K_gen"]))
        cross_checks: dict[str, Any] = {}
        print(f"  [L2_s2 cross-solver] running Alt on {xcheck_ids}...", flush=True)
        for kid in xcheck_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            cc = run_cross_solver_checks(model, k_pi, results[kid], run_arpack=False)
            cross_checks[kid] = cc
            mon.sample_now()
            print(
                f"    {kid:12s}: alt_pass={cc['alt_block_krylov']['pass']} (dlam={cc['alt_block_krylov']['max_abs_lam_diff']:.2e}, "
                f"opt_rel_f={cc['alt_block_krylov']['max_opt_rel_f_diff']:.2e})",
                flush=True,
            )

        # Free L2_s2 primary model before building perturbed & L_mid meshes to keep RAM minimal
        l2_setup_info = model.setup_info
        del model, bundle
        gc.collect()

        # Frozen analytic boundary-perturbation sensitivity probes on L2_s2 at unique winning extremizer(s)
        print(f"  [L2_s2 bnd-sens] running 4 perturbed meshes at {win_unique_l2}...", flush=True)
        bnd_sens_l2 = run_boundary_sensitivity_probes("L2_s2", MESH_LEVELS["L2_s2"], win_unique_l2, reg, mon)
        for kid, sv in bnd_sens_l2["sensitivities"].items():
            print(
                f"    L2 bnd-sens {kid}: S_R(12)={sv['S_R_band12']:.4f}, S_r(12)={sv['S_r_band12']:.4f}, "
                f"S_R(13)={sv['S_R_band13']:.4f}, S_r(13)={sv['S_r_band13']:.4f}",
                flush=True,
            )

        # Fixed-boundary radial-interior anchor L_mid = (2, 1, 2, 2) at unique winning extremizer(s)
        print(f"  [L_mid radial anchor] running at {win_unique_l2}...", flush=True)
        mp_mid = BCCMeshParams(*MESH_LEVELS["L_mid"])
        b_mid = build_bcc_curved_mesh(mp_mid, shift=(0.0, 0.0, 0.0))
        ga_mid = audit_bcc_mesh_geometry(b_mid, intorder=5, surface_n_quad=7)
        vol_mid = ga_mid["volume_discrepancy"]["volume_mesh"]
        m_mid = SkfemBlochModel(b_mid.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
        l_mid_results: dict[str, Any] = {}
        for wid in win_unique_l2:
            k_pi = np.asarray(reg.get(wid)["k_over_pi"], dtype=np.float64)
            l_mid_results[wid] = eval_or_load_point("L_mid", wid, k_pi, m_mid, vol_mid, certify_full=True, mon=mon)
        l_mid_setup = m_mid.setup_info
        del m_mid, b_mid
        gc.collect()

    # Select frozen L3_s3 carry-forward list (Section 3.2 item 3)
    mandatory_l3 = ["Gamma", "X", "M", "R", "MR_4of8", "P_X_M_2of4", "P_G_X_2of4", "K_gen", "ADV_00"]
    all_l2_b12 = [(kid, np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64), r["f12_star"]) for kid, r in results.items()]
    all_l2_b13 = [(kid, np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64), r["f13_star"]) for kid, r in results.items()]

    mr_l2_ids = [kid for kid in results if is_on_sc_path_or_mr(np.asarray(reg.get(kid)["k_over_pi"])) == "MR_leg"]
    off_l2_ids = [kid for kid in results if is_on_sc_path_or_mr(np.asarray(reg.get(kid)["k_over_pi"])) == "off_path_interior"]
    best_mr_l2_b12 = max(mr_l2_ids, key=lambda kid: results[kid]["f12_star"])
    best_mr_l2_b13 = min(mr_l2_ids, key=lambda kid: results[kid]["f13_star"])
    best_off_l2_b12 = max(off_l2_ids, key=lambda kid: results[kid]["f12_star"])
    best_off_l2_b13 = min(off_l2_ids, key=lambda kid: results[kid]["f13_star"])

    top3_b12 = greedy_select_distinct(all_l2_b12, n_pick=3, maximize=True, min_sep_over_pi=0.05)
    top3_b13 = greedy_select_distinct(all_l2_b13, n_pick=3, maximize=False, min_sep_over_pi=0.05)

    # Combine mandatory anchors + top 3 distinct per band + explicitly required overall/M-R/off-path competitors
    # Cap at clean deduplicated union (expected 10-14 unique points)
    l3_s3_ids = list(
        dict.fromkeys(
            mandatory_l3
            + [l2_win_b12, best_mr_l2_b12, best_off_l2_b12]
            + [l2_win_b13, best_mr_l2_b13, best_off_l2_b13]
            + top3_b12
            + top3_b13
        )
    )

    summary = {
        "stage": "L2_s2",
        "n_unique_evaluated": len(results),
        "evaluated_ids": list(results.keys()),
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "all_nominal_claim_inertia_eq_12": bool(
            all(r["certification"]["inertia_summary"]["all_nominal_claim_shifts_equal_12"] for r in results.values())
        ),
        "winner_band12": {
            "k_id": l2_win_b12,
            "k_over_pi": reg.get(l2_win_b12)["k_over_pi"],
            "f12_star": results[l2_win_b12]["f12_star"],
            "f12_kHz": results[l2_win_b12]["f12_kHz"],
        },
        "winner_band13": {
            "k_id": l2_win_b13,
            "k_over_pi": reg.get(l2_win_b13)["k_over_pi"],
            "f13_star": results[l2_win_b13]["f13_star"],
            "f13_kHz": results[l2_win_b13]["f13_kHz"],
        },
        "best_mr_band12": {"k_id": best_mr_l2_b12, "f12_star": results[best_mr_l2_b12]["f12_star"]},
        "best_mr_band13": {"k_id": best_mr_l2_b13, "f13_star": results[best_mr_l2_b13]["f13_star"]},
        "best_off_path_band12": {"k_id": best_off_l2_b12, "f12_star": results[best_off_l2_b12]["f12_star"]},
        "best_off_path_band13": {"k_id": best_off_l2_b13, "f13_star": results[best_off_l2_b13]["f13_star"]},
        "top3_band12_distinct": top3_b12,
        "top3_band13_distinct": top3_b13,
        "local_verification_stencil": local_stencil,
        "boundary_sensitivity_L2": bnd_sens_l2,
        "L_mid_radial_anchor": {
            "target_kids": win_unique_l2,
            "all_qualified": bool(all(v["qualified_ok"] for v in l_mid_results.values())),
            "results_summary": {
                kid: {
                    "f12_star": l_mid_results[kid]["f12_star"],
                    "f13_star": l_mid_results[kid]["f13_star"],
                    "delta_rad_L2_b12": results[kid]["f12_star"] - l_mid_results[kid]["f12_star"],
                    "delta_rad_L2_b13": results[kid]["f13_star"] - l_mid_results[kid]["f13_star"],
                    "qualified_ok": l_mid_results[kid]["qualified_ok"],
                }
                for kid in win_unique_l2
            },
            "setup_info": l_mid_setup,
        },
        "cross_solver_checks": cross_checks,
        "all_cross_checks_pass": bool(all(v["alt_block_krylov"]["pass"] for v in cross_checks.values())),
        "planned_L3_s3_ids": l3_s3_ids,
        "setup_info": l2_setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L2_s2" / "_stage_summary.json", summary)
    print(
        f"=== L2_s2 DONE in {summary['t_stage_s']:.1f}s | eval={len(results)} | "
        f"b12_max={l2_win_b12}:{results[l2_win_b12]['f12_star']:.6f} | b13_min={l2_win_b13}:{results[l2_win_b13]['f13_star']:.6f} | "
        f"all_qual={summary['all_evaluated_qualified']} xcheck={summary['all_cross_checks_pass']} "
        f"bnd_ok={bnd_sens_l2['all_probes_qualified']} L3_plan={len(l3_s3_ids)} pts ({l3_s3_ids}) ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage C1: L3_s3 Strictly Self-Similar Third Level (100% full T15 cert)
# ---------------------------------------------------------------------------
def run_stage_L3_s3() -> None:
    print("=== T18 Stage C1: L3_s3 Strictly Self-Similar Third Level (100% Full T15 Cert) ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L2_s2" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l2_sum = json.load(f)

    l3_ids = list(l2_sum["planned_L3_s3_ids"])
    print(f"  [L3_s3 plan] {len(l3_ids)} unique points: {l3_ids}", flush=True)

    mp = BCCMeshParams(*MESH_LEVELS["L3_s3"])
    aborted_reason: str | None = None
    results: dict[str, dict[str, Any]] = {}

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_bcc_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
        mon.sample_now()

        for kid in l3_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            tp0 = time.perf_counter()
            r = eval_or_load_point("L3_s3", kid, k_pi, model, vol_mesh, certify_full=True, mon=mon)
            results[kid] = r
            dt_pt = time.perf_counter() - tp0
            cur_peak_ram = mon.summary()["host_ram"]["peak_process_rss_mib"]
            if cur_peak_ram > HOST_RAM_CAP_MIB:
                aborted_reason = f"host_ram_cap_exceeded:{cur_peak_ram:.1f}>{HOST_RAM_CAP_MIB}"
                print(f"  [L3_s3 STOP] {aborted_reason}", flush=True)
                break
            if r["timing_s"]["total"] > PER_POINT_TIMEOUT_S["L3_s3"]:
                aborted_reason = f"per_point_timeout:{kid}:{r['timing_s']['total']:.1f}s>{PER_POINT_TIMEOUT_S['L3_s3']}s"
                print(f"  [L3_s3 STOP] {aborted_reason}", flush=True)
                break
            if dt_pt > PER_POINT_TIMEOUT_S["L3_s3"] * 1.25:
                aborted_reason = f"wall_per_point_timeout:{kid}:{dt_pt:.1f}s"
                print(f"  [L3_s3 STOP] {aborted_reason}", flush=True)
                break

    l3_win_b12 = max(results.keys(), key=lambda kid: results[kid]["f12_star"]) if results else None
    l3_win_b13 = min(results.keys(), key=lambda kid: results[kid]["f13_star"]) if results else None
    complete = bool(aborted_reason is None and len(results) == len(l3_ids))

    overtook_b12 = bool(l3_win_b12 is not None and l3_win_b12 != l2_sum["winner_band12"]["k_id"])
    overtook_b13 = bool(l3_win_b13 is not None and l3_win_b13 != l2_sum["winner_band13"]["k_id"])

    summary = {
        "stage": "L3_s3",
        "planned_ids": l3_ids,
        "evaluated_ids": list(results.keys()),
        "complete": complete,
        "aborted_reason": aborted_reason,
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())) if results else False,
        "all_nominal_claim_inertia_eq_12": bool(
            all(r["certification"]["inertia_summary"]["all_nominal_claim_shifts_equal_12"] for r in results.values())
        ) if results else False,
        "all_marginal_claim_inertia_eq_12": bool(
            all(r["certification"]["inertia_summary"]["all_marginal_claim_shifts_equal_12"] for r in results.values())
        ) if results else False,
        "winner_band12": {
            "k_id": l3_win_b12,
            "k_over_pi": reg.get(l3_win_b12)["k_over_pi"],
            "f12_star": results[l3_win_b12]["f12_star"],
            "f12_kHz": results[l3_win_b12]["f12_kHz"],
        } if l3_win_b12 else None,
        "winner_band13": {
            "k_id": l3_win_b13,
            "k_over_pi": reg.get(l3_win_b13)["k_over_pi"],
            "f13_star": results[l3_win_b13]["f13_star"],
            "f13_kHz": results[l3_win_b13]["f13_kHz"],
        } if l3_win_b13 else None,
        "overtook_L2_winner": {"band12": overtook_b12, "band13": overtook_b13},
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L3_s3" / "_stage_summary.json", summary)
    print(
        f"=== L3_s3 DONE in {summary['t_stage_s']:.1f}s | eval={len(results)}/{len(l3_ids)} | "
        f"complete={complete} | all_qual={summary['all_evaluated_qualified']} | "
        f"b12={l3_win_b12}:{results[l3_win_b12]['f12_star']:.6f} b13={l3_win_b13}:{results[l3_win_b13]['f13_star']:.6f} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage C2: L3_compact Fixed-Boundary Radial-Interior Anchor (or Fallback Third Level)
# ---------------------------------------------------------------------------
def run_stage_L3_compact() -> None:
    print("=== T18 Stage C2: L3_compact Fixed-Boundary Radial Anchor ===", flush=True)
    t0 = time.perf_counter()
    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L2_s2" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l2_sum = json.load(f)
    l3s3_path = CKPT_DIR / "L3_s3" / "_stage_summary.json"
    with open(l3s3_path, "r", encoding="utf-8") as f:
        l3s3_sum = json.load(f)

    if l3s3_sum["complete"] and l3s3_sum["all_evaluated_qualified"]:
        mode = "radial_anchor_at_L3_winners"
        target_ids = list(dict.fromkeys([l3s3_sum["winner_band12"]["k_id"], l3s3_sum["winner_band13"]["k_id"]]))
    else:
        mode = "fallback_third_level"
        target_ids = list(l2_sum["planned_L3_s3_ids"])
    print(f"  [L3_compact mode={mode}] evaluating {len(target_ids)} points: {target_ids}", flush=True)

    mp = BCCMeshParams(*MESH_LEVELS["L3_compact"])
    results: dict[str, dict[str, Any]] = {}
    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        bundle = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        ga = audit_bcc_mesh_geometry(bundle, intorder=5, surface_n_quad=7)
        vol_mesh = ga["volume_discrepancy"]["volume_mesh"]
        model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=BCC_NU, intorder=5, pairing_tol=1e-10)
        mon.sample_now()
        for kid in target_ids:
            k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
            results[kid] = eval_or_load_point("L3_compact", kid, k_pi, model, vol_mesh, certify_full=True, mon=mon)

    radial_shifts: dict[str, Any] = {}
    if mode == "radial_anchor_at_L3_winners":
        for kid in target_ids:
            r_s3 = load_ckpt("L3_s3", kid)
            assert r_s3 is not None
            radial_shifts[kid] = {
                "L3_s3_f12_star": r_s3["f12_star"],
                "L3_compact_f12_star": results[kid]["f12_star"],
                "delta_rad_L3_b12": r_s3["f12_star"] - results[kid]["f12_star"],
                "L3_s3_f13_star": r_s3["f13_star"],
                "L3_compact_f13_star": results[kid]["f13_star"],
                "delta_rad_L3_b13": r_s3["f13_star"] - results[kid]["f13_star"],
            }

    summary = {
        "stage": "L3_compact",
        "mode": mode,
        "target_ids": target_ids,
        "all_evaluated_qualified": bool(all(r["qualified_ok"] for r in results.values())),
        "radial_shifts_vs_L3_s3": radial_shifts,
        "setup_info": model.setup_info,
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "L3_compact" / "_stage_summary.json", summary)
    print(
        f"=== L3_compact DONE in {summary['t_stage_s']:.1f}s | mode={mode} | "
        f"all_qual={summary['all_evaluated_qualified']} ===",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage D: Matched AMM hex8i Same-k Reference Table (n=20, 30, 40 + n=30 grid phases)
# ---------------------------------------------------------------------------
def _amm_solve_band12_13_with_residuals(
    ic: Any,
    k_rad: np.ndarray,
    nu: float,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Using unmodified amm.bloch.InertiaCounter & CellMesh, compute exact inertia counts at BOTH
    nominal claim (f_lo, f_hi) and marginal claim (f_lo_marg, f_hi_marg), tightened shift-invert
    Lanczos bands 12 & 13 (tol=1e-10), and Parlett M^{-1}-norm residual bounds."""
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

    f_nom_lo, f_nom_hi = ARCHIVED_NOMINAL_CLAIM["f_lo"], ARCHIVED_NOMINAL_CLAIM["f_hi"]
    f_marg_lo, f_marg_hi = ARCHIVED_MARGINAL_CLAIM["f_lo"], ARCHIVED_MARGINAL_CLAIM["f_hi"]

    c_nom_lo, c_nom_hi, c_marg_lo, c_marg_hi = ic.counts(k_rad, [f_nom_lo, f_nom_hi, f_marg_lo, f_marg_hi])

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
        nev = 6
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
        diagM = np.maximum(np.real(M.diagonal()), 1e-30)
        Minv_pre = spla.LinearOperator((N, N), matvec=lambda x: x / diagM, dtype=np.complex128)
        z, info_cg = spla.cg(M, r, rtol=1e-13, atol=0.0, maxiter=250, M=Minv_pre)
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

    b12 = _solve_side(f_nom_lo, "below")
    b13 = _solve_side(f_nom_hi, "above")
    all_counts = [c_nom_lo, c_nom_hi, c_marg_lo, c_marg_hi]
    return {
        "counts": {
            "nominal_f_lo": c_nom_lo,
            "nominal_f_hi": c_nom_hi,
            "marginal_f_lo": c_marg_lo,
            "marginal_f_hi": c_marg_hi,
        },
        "nominal_inertia_ok": bool(
            c_nom_lo["below"] == BELOW_BAND and c_nom_hi["below"] == BELOW_BAND
            and c_nom_lo["odd"] == 0 and c_nom_hi["odd"] == 0
            and c_nom_lo["perturbed"] == 0 and c_nom_hi["perturbed"] == 0
        ),
        "marginal_inertia_ok": bool(
            c_marg_lo["below"] == BELOW_BAND and c_marg_hi["below"] == BELOW_BAND
            and c_marg_lo["odd"] == 0 and c_marg_hi["odd"] == 0
            and c_marg_lo["perturbed"] == 0 and c_marg_hi["perturbed"] == 0
        ),
        "zero_odd_and_perturbed": bool(all(c["odd"] == 0 and c["perturbed"] == 0 for c in all_counts)),
        "band12": b12,
        "band13": b13,
        "f12_star": b12["f_star"],
        "f13_star": b13["f_star"],
        "f12_kHz": b12["f_kHz"],
        "f13_kHz": b13["f_kHz"],
        "t_total_s": round(time.perf_counter() - t0, 4),
    }


def run_stage_amm() -> None:
    print("=== T18 Stage D: Matched AMM hex8i Same-k Reference Table (n=20, 30, 40 + n=30 phases) ===", flush=True)
    t0 = time.perf_counter()
    parent_repo = Path("C:/AI/AgenticMetamaterials")
    if str(parent_repo) not in sys.path:
        sys.path.insert(0, str(parent_repo))
    from amm import bloch as amm_bloch, fem as amm_fem, geometry as amm_geom

    reg, _ = load_or_init_registry()
    with open(CKPT_DIR / "L2_s2" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l2_sum = json.load(f)
    with open(CKPT_DIR / "L3_s3" / "_stage_summary.json", "r", encoding="utf-8") as f:
        l3_sum = json.load(f)

    union_ids = list(
        dict.fromkeys(
            [e["k_id"] for e in reg.by_tag("K37")]
            + [e["k_id"] for e in reg.by_tag("K_MR_pi8")]
            + list(l2_sum["evaluated_ids"])
            + list(l3_sum["planned_ids"])
        )
    )
    phase_target_ids = list(
        dict.fromkeys(["Gamma", l3_sum["winner_band12"]["k_id"], l3_sum["winner_band13"]["k_id"]])
    )
    spec = {"family": "struts", "kind": "bcc", "params": {"R": BCC_R, "r": BCC_r}}
    print(f"  [AMM plan] n=20,30,40 on {len(union_ids)} unique k; n=30 phases {{0.0,0.25,0.5}} on {phase_target_ids}", flush=True)

    with ResourceMonitor(interval_s=0.05, poll_gpu=True) as mon:
        per_n_summary: dict[str, Any] = {}
        edges_for_guard: dict[int, tuple[float, float]] = {}

        for n in (20, 30, 40):
            cov, sub, info = amm_geom.design_cell(spec, n, phase=0.0)
            mesh = amm_fem.build_mesh(cov, sub=sub, nu=BCC_NU)
            ic = amm_bloch.InertiaCounter(mesh)
            lvl_tag = f"amm_n{n}"
            n_res: dict[str, Any] = {}
            try:
                for kid in union_ids:
                    existing = load_ckpt(lvl_tag, kid)
                    if existing is not None:
                        n_res[kid] = existing
                        continue
                    k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
                    r = _amm_solve_band12_13_with_residuals(ic, k_pi * np.pi, BCC_NU, tol=1e-10)
                    r["n"] = int(n)
                    r["phase"] = 0.0
                    r["k_id"] = kid
                    r["k_over_pi"] = k_pi.tolist()
                    atomic_write_json(ckpt_path(lvl_tag, kid), r)
                    n_res[kid] = r
                    mon.sample_now()
            finally:
                ic.free()

            g_f12 = n_res["Gamma"]["f12_star"]
            g_f13 = n_res["Gamma"]["f13_star"]
            max_f12_id = max(n_res.keys(), key=lambda k: n_res[k]["f12_star"])
            min_f13_id = min(n_res.keys(), key=lambda k: n_res[k]["f13_star"])
            edges_for_guard[n] = (n_res[max_f12_id]["f12_star"], n_res[min_f13_id]["f13_star"])

            arch_edges = ARCHIVED_BASELINES["amm_raw_edges"][str(n)]
            repro_lo = abs(g_f12 - arch_edges[0])
            repro_hi = abs(g_f13 - arch_edges[1])
            per_n_summary[str(n)] = {
                "n": int(n),
                "ndof": int(mesh.ndof),
                "density": float(info["density"]),
                "n_k_evaluated": len(n_res),
                "all_nominal_inertia_ok": bool(all(v["nominal_inertia_ok"] for v in n_res.values())),
                "all_marginal_inertia_ok": bool(all(v["marginal_inertia_ok"] for v in n_res.values())),
                "all_zero_odd_perturbed": bool(all(v["zero_odd_and_perturbed"] for v in n_res.values())),
                "max_rel_res_K": float(max(max(v["band12"]["rel_res_K"], v["band13"]["rel_res_K"]) for v in n_res.values())),
                "max_f_star_hw_Minv": float(max(max(v["band12"]["f_star_halfwidth_Minv"], v["band13"]["f_star_halfwidth_Minv"]) for v in n_res.values())),
                "Gamma_f12_star": float(g_f12),
                "Gamma_f13_star": float(g_f13),
                "max_f12_over_evaluated": {"k_id": max_f12_id, "f12_star": float(n_res[max_f12_id]["f12_star"])},
                "min_f13_over_evaluated": {"k_id": min_f13_id, "f13_star": float(n_res[min_f13_id]["f13_star"])},
                "archived_edges": arch_edges,
                "abs_diff_vs_archived_lo": repro_lo,
                "abs_diff_vs_archived_hi": repro_hi,
                "repro_within_1e-7": bool(repro_lo <= 1e-7 and repro_hi <= 1e-7),
            }
            print(
                f"  [AMM n={n:2d}] ndof={mesh.ndof:6d} k={len(n_res):2d} G_f12={g_f12:.6f} (d_arch={repro_lo:.2e}) "
                f"G_f13={g_f13:.6f} (d_arch={repro_hi:.2e}) max_f12={max_f12_id}:{n_res[max_f12_id]['f12_star']:.6f} "
                f"min_f13={min_f13_id}:{n_res[min_f13_id]['f13_star']:.6f}",
                flush=True,
            )

        # n=30 grid-phase reproduction (phases 0.0, 0.25, 0.5)
        phase_records: dict[str, Any] = {}
        phase_edges_list: list[list[float]] = []
        for ph in (0.0, 0.25, 0.5):
            ph_key = f"{ph}"
            cov, sub, info = amm_geom.design_cell(spec, 30, phase=ph)
            mesh = amm_fem.build_mesh(cov, sub=sub, nu=BCC_NU)
            ic = amm_bloch.InertiaCounter(mesh)
            lvl_tag = f"amm_n30_p{str(ph).replace('.', 'p')}"
            ph_pts: dict[str, Any] = {}
            try:
                for kid in phase_target_ids:
                    existing = load_ckpt(lvl_tag, kid)
                    if existing is not None:
                        ph_pts[kid] = existing
                        continue
                    k_pi = np.asarray(reg.get(kid)["k_over_pi"], dtype=np.float64)
                    r = _amm_solve_band12_13_with_residuals(ic, k_pi * np.pi, BCC_NU, tol=1e-10)
                    r["n"] = 30
                    r["phase"] = float(ph)
                    r["k_id"] = kid
                    r["k_over_pi"] = k_pi.tolist()
                    atomic_write_json(ckpt_path(lvl_tag, kid), r)
                    ph_pts[kid] = r
                    mon.sample_now()
            finally:
                ic.free()
            g_lo, g_hi = ph_pts["Gamma"]["f12_star"], ph_pts["Gamma"]["f13_star"]
            arch_ph = ARCHIVED_BASELINES["amm_n30_phase_edges"][ph_key]
            phase_edges_list.append([g_lo, g_hi])
            phase_records[ph_key] = {
                "phase": float(ph),
                "ndof": int(mesh.ndof),
                "density": float(info["density"]),
                "Gamma_f12_star": g_lo,
                "Gamma_f13_star": g_hi,
                "archived_phase_edges": arch_ph,
                "abs_diff_lo": abs(g_lo - arch_ph[0]),
                "abs_diff_hi": abs(g_hi - arch_ph[1]),
                "repro_within_1e-7": bool(abs(g_lo - arch_ph[0]) <= 1e-7 and abs(g_hi - arch_ph[1]) <= 1e-7),
                "points": {kid: {"f12_star": v["f12_star"], "f13_star": v["f13_star"]} for kid, v in ph_pts.items()},
            }
            print(
                f"  [AMM n=30 phase={ph:.2f}] G_f12={g_lo:.6f} (d={abs(g_lo-arch_ph[0]):.2e}) "
                f"G_f13={g_hi:.6f} (d={abs(g_hi-arch_ph[1]):.2e})",
                flush=True,
            )

        # Reproduce exact archived AMM guarded safe interval via unmodified amm.bloch.gap_convergence
        gamma_edges_dict = {n: (per_n_summary[str(n)]["Gamma_f12_star"], per_n_summary[str(n)]["Gamma_f13_star"]) for n in (20, 30, 40)}
        conv_repro = amm_bloch.gap_convergence(
            gamma_edges_dict,
            ARCHIVED_NOMINAL_CLAIM["f_lo"],
            ARCHIVED_NOMINAL_CLAIM["f_hi"],
            phase_edges=phase_edges_list,
        )
        s_lo_repro, s_hi_repro = conv_repro["safe_interval"]
        safe_repro_diff_lo = abs(s_lo_repro - ARCHIVED_GUARDED_SAFE_INTERVAL["s_lo"])
        safe_repro_diff_hi = abs(s_hi_repro - ARCHIVED_GUARDED_SAFE_INTERVAL["s_hi"])
        safe_repro_ok = bool(safe_repro_diff_lo <= 1e-7 and safe_repro_diff_hi <= 1e-7)
        print(
            f"  [AMM safe_interval repro] [{s_lo_repro:.10f}, {s_hi_repro:.10f}] "
            f"(d_lo={safe_repro_diff_lo:.2e}, d_hi={safe_repro_diff_hi:.2e}, ok={safe_repro_ok})",
            flush=True,
        )

    out = {
        "stage": "amm",
        "union_ids": union_ids,
        "phase_target_ids": phase_target_ids,
        "per_resolution": per_n_summary,
        "n30_phase_reproduction": phase_records,
        "gap_convergence_reproduction": {
            "safe_interval": conv_repro["safe_interval"],
            "lower_edge": conv_repro["lower_edge"],
            "upper_edge": conv_repro["upper_edge"],
            "passed_nominal_claim": conv_repro["passed"],
            "abs_diff_vs_archived_safe_lo": safe_repro_diff_lo,
            "abs_diff_vs_archived_safe_hi": safe_repro_diff_hi,
            "repro_within_1e-7": safe_repro_ok,
        },
        "all_repro_within_1e-7": bool(
            all(v["repro_within_1e-7"] for v in per_n_summary.values())
            and all(v["repro_within_1e-7"] for v in phase_records.values())
            and safe_repro_ok
        ),
        "all_nominal_inertia_ok": bool(all(v["all_nominal_inertia_ok"] for v in per_n_summary.values())),
        "all_marginal_inertia_ok": bool(all(v["all_marginal_inertia_ok"] for v in per_n_summary.values())),
        "all_zero_odd_perturbed": bool(all(v["all_zero_odd_perturbed"] for v in per_n_summary.values())),
        "resources": mon.summary(),
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "amm" / "_stage_summary.json", out)
    print(f"=== AMM DONE in {out['t_stage_s']:.1f}s | all_repro={out['all_repro_within_1e-7']} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["geom", "L1", "L2", "L3_s3", "L3_compact", "amm"])
    args = parser.parse_args()
    if args.stage == "geom":
        run_stage_geom()
    elif args.stage == "L1":
        run_stage_L1()
    elif args.stage == "L2":
        run_stage_L2()
    elif args.stage == "L3_s3":
        run_stage_L3_s3()
    elif args.stage == "L3_compact":
        run_stage_L3_compact()
    elif args.stage == "amm":
        run_stage_amm()


if __name__ == "__main__":
    main()
