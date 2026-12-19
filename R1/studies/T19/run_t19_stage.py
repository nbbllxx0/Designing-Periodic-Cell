"""Staged, incrementally checkpointed confirmatory runner for Task T19.

Usage:
    python -B tasks/T19/run_t19_stage.py --stage stage0
    python -B tasks/T19/run_t19_stage.py --stage stage1
    python -B tasks/T19/run_t19_stage.py --stage stage2
    python -B tasks/T19/run_t19_stage.py --stage stage3
    python -B tasks/T19/run_t19_stage.py --stage stage4
    python -B tasks/T19/run_t19_stage.py --stage stage5

Strictly follows tasks/T19/ANALYSIS_PLAN.md with atomic per-case checkpoints
and zero writes outside work/tasks/T19/.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
T07_DIR = T19_DIR.parent / "T07"
T22_DIR = T19_DIR.parent / "T22"
CKPT_DIR = T19_DIR / "checkpoints"

if str(T19_DIR) not in sys.path:
    sys.path.insert(0, str(T19_DIR))

import numpy as np

from t19_core import (
    ARCHIVED_CLAIM,
    BISECT_MAX_DEPTH,
    BISECT_MAX_PER_LEG_L2,
    HOST_RAM_CAP_MIB,
    MESH_LEVELS,
    PA12_C,
    PA12_NU,
    PA12_W_NOM,
    PA12_W_PERT10,
    PA12MeshParams,
    ResourceMonitor,
    SkfemBlochModel,
    T19ObservableEngine,
    T22_EXPECTED_CHECKER_HASH,
    T22_EXPECTED_CODE_TREE_SHA256,
    T22_EXPECTED_CONFIG_ID_SHORT,
    TOL_OH_SYMM_F,
    atomic_write_json,
    audit_pa12_mesh_geometry,
    build_pa12_curved_mesh,
    compute_local_vs_bloch_overlaps,
    compute_parametric_dof_permutation,
    compute_parametric_overlaps,
    compute_step_overlaps,
    exact_pa12_case_geometry,
    run_cross_solver_checks,
    solve_local_control_tight,
    solve_pa12_point_tight,
)

PLAN_EXPECTED_SHA256 = "85bd28ec9b37d499913a0179f4f2e6070f990df64bf417c90a9d7f5a69caf3b2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_only(case_name: str, level: str) -> tuple[Any, SkfemBlochModel, PA12MeshParams]:
    w = PA12_W_NOM if case_name in ("NOM", "LOC_NOM") else PA12_W_PERT10
    m_h, m_r, m_1, m_s, m_lig = MESH_LEVELS[level]
    mp = PA12MeshParams(c=PA12_C, w=w, m_h=m_h, m_r=m_r, m_1=m_1, m_s=m_s, m_lig=m_lig)
    bundle = build_pa12_curved_mesh(mp)
    model = SkfemBlochModel(bundle.mesh, element_kind="hex2", nu=PA12_NU, intorder=5, pairing_tol=1e-10)
    return bundle, model, mp


def build_model_and_engine(case_name: str, level: str) -> tuple[Any, SkfemBlochModel, T19ObservableEngine]:
    bundle, model, mp = build_model_only(case_name, level)
    engine = T19ObservableEngine(bundle, model, mp, case_name=case_name)
    return bundle, model, engine


def check_ram_cap(mon: ResourceMonitor, label: str) -> None:
    mon.sample_now()
    if mon.peak_wset_mib > HOST_RAM_CAP_MIB:
        raise RuntimeError(f"Host RAM cap exceeded at {label}: {mon.peak_wset_mib:.1f} > {HOST_RAM_CAP_MIB:.1f} MiB")


# ---------------------------------------------------------------------------
# Stage 0: Upstream Integrity Verification
# ---------------------------------------------------------------------------
def run_stage0() -> dict[str, Any]:
    t0 = time.perf_counter()
    plan_path = T19_DIR / "ANALYSIS_PLAN.md"
    plan_sha = sha256_file(plan_path)
    plan_ok = (plan_sha == PLAN_EXPECTED_SHA256)

    t07_res = json.loads((T07_DIR / "t07_results.json").read_text(encoding="utf-8"))
    t07_man = json.loads((T07_DIR / "modal_fields" / "manifest.json").read_text(encoding="utf-8"))
    t07_l2 = json.loads((T07_DIR / "checkpoints" / "L2_s2" / "_stage_summary.json").read_text(encoding="utf-8"))
    t07_l3 = json.loads((T07_DIR / "checkpoints" / "L3_compact" / "_stage_summary.json").read_text(encoding="utf-8"))
    t07_l3s = json.loads((T07_DIR / "checkpoints" / "L3_s3" / "_stage_summary.json").read_text(encoding="utf-8"))
    t07_reg = {
        e["k_id"]: e["k_over_pi"]
        for e in json.loads((T07_DIR / "checkpoints" / "registry.json").read_text(encoding="utf-8"))["entries"]
    }

    t07_ok = bool(
        t07_res["qualification_gate"]["qualified_overall"] is True
        and t07_man["handoff_qualified"] is True
        and t07_man["all_files_exist_and_finite"] is True
    )

    # Verify T22 frozen_code manifest, checker_hash, and code_tree_sha256 directly from disk
    t22_cfg = json.loads((T22_DIR / "frozen_production_config.json").read_text(encoding="utf-8"))
    t22_man = json.loads((T22_DIR / "frozen_code_manifest.json").read_text(encoding="utf-8"))
    fc_root = T22_DIR / "frozen_code"

    # Recompute code_tree_sha256 using T22's exact manifest format (dict: relpath -> {sha256, bytes})
    file_mismatches: list[str] = []
    entries = t22_man.get("files", {})
    for rel, info in entries.items():
        p = fc_root / rel
        if not p.exists() or sha256_file(p) != info["sha256"]:
            file_mismatches.append(rel)

    # Recompute checker_hash from frozen_code/amm
    checker_files_list = t22_cfg["executable_identity"]["checker_files"]
    h_chk = hashlib.sha256()
    for fname in sorted(checker_files_list):
        h_chk.update(fname.encode() + (fc_root / "amm" / fname).read_bytes())
    recomp_checker_hash = h_chk.hexdigest()[:16]

    t22_ok = bool(
        len(file_mismatches) == 0
        and len(entries) == 83
        and recomp_checker_hash == T22_EXPECTED_CHECKER_HASH
        and t22_cfg["executable_identity"]["checker_hash"] == T22_EXPECTED_CHECKER_HASH
        and t22_cfg["executable_identity"]["code_tree_sha256"] == T22_EXPECTED_CODE_TREE_SHA256
        and t22_cfg["config_identity_short16"] == T22_EXPECTED_CONFIG_ID_SHORT
    )

    carried_extrema = {
        "L2_top4_band6_distinct": t07_l2["top4_band6_distinct"],
        "L2_top4_band7_distinct": t07_l2["top4_band7_distinct"],
        "L3_compact_planned_ids": t07_l3["planned_ids"],
        "L3_s3_planned_ids": t07_l3s["planned_ids"],
        "coordinates": {kid: t07_reg[kid] for kid in t07_l3["planned_ids"]},
    }

    out = {
        "stage": "stage0_integrity",
        "passed": bool(plan_ok and t07_ok and t22_ok),
        "plan_sha256": plan_sha,
        "plan_sha256_matches": plan_ok,
        "t07_qualified": t07_ok,
        "t07_n_modal_files": t07_man["n_modal_field_files"],
        "t07_reference_edges": {
            "below_band": 6,
            "e_lo": t07_res["reference_uncertainty_budget"]["lower_edge_band6"]["e_finest"],
            "u_ref_lo": t07_res["reference_uncertainty_budget"]["lower_edge_band6"]["u_ref"],
            "e_hi": t07_res["reference_uncertainty_budget"]["upper_edge_band7"]["e_finest"],
            "u_ref_hi": t07_res["reference_uncertainty_budget"]["upper_edge_band7"]["u_ref"],
        },
        "t22_verified": t22_ok,
        "t22_n_frozen_files_checked": len(entries),
        "t22_file_mismatches": file_mismatches,
        "t22_recomputed_checker_hash": recomp_checker_hash,
        "t22_config_identity_short16": t22_cfg["config_identity_short16"],
        "carried_extrema_from_t07": carried_extrema,
        "exact_geometry": {
            "NOM": exact_pa12_case_geometry("NOM"),
            "PERT10": exact_pa12_case_geometry("PERT10"),
        },
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(CKPT_DIR / "stage0_integrity.json", out)
    print(f"[Stage 0] passed={out['passed']} plan_ok={plan_ok} t07_ok={t07_ok} t22_ok={t22_ok} ({out['t_stage_s']} s)")
    if not out["passed"]:
        raise RuntimeError("Stage 0 upstream integrity verification failed!")
    return out


# ---------------------------------------------------------------------------
# Stage 1: PERT10 Mesh Construction, C1-C3 Audits, Partition & O_h Symmetry
# ---------------------------------------------------------------------------
def run_stage1() -> dict[str, Any]:
    t0 = time.perf_counter()
    geom_dir = CKPT_DIR / "geom"
    geom_dir.mkdir(parents=True, exist_ok=True)
    with ResourceMonitor(poll_gpu=True) as mon:
        level_audits: dict[str, Any] = {}
        for lvl in ("L1_s1", "L2_s2", "L3_compact", "L3_s3"):
            ckpt = geom_dir / f"PERT10_{lvl}_geom.json"
            if ckpt.exists():
                rec = json.loads(ckpt.read_text(encoding="utf-8"))
                level_audits[lvl] = rec
                print(f"[Stage 1] Loaded cached PERT10 {lvl} geom audit: passed={rec['level_passed']}")
                continue

            tl = time.perf_counter()
            bundle, model, engine = build_model_and_engine("PERT10", lvl)
            check_ram_cap(mon, f"stage1_PERT10_{lvl}")
            ga = audit_pa12_mesh_geometry(bundle)
            bs = bundle.build_stats
            pa = model.pairing.audit
            k_gen = np.array([0.37, 0.21, 0.13], dtype=np.float64) * np.pi
            from t19_core import audit_prolongation_phases
            phase_chk = audit_prolongation_phases(model, k_gen)

            c1_c3_ok = bool(
                ga["watertight_boundary_facet_check"]["watertight_ok"]
                and bs["max_shared_q2_node_mismatch"] <= 1e-11
                and ga["jacobian"]["same_sign_everywhere"]
                and ga["jacobian"]["scaled_jacobian_min"] >= 0.50
                and pa["unmatched_slaves"] == 0
                and pa["ambiguous_slaves"] == 0
                and pa["slave_to_slave_count"] == 0
                and pa["max_pairing_distance"] <= 1e-10
                and phase_chk["max_entry_abs_err"] <= 1e-14
                and engine.audit["partition_verified"]
            )
            rec = {
                "case_name": "PERT10",
                "level": lvl,
                "mesh_params": list(MESH_LEVELS[lvl]),
                "n_elements": int(bundle.mesh.nelements),
                "n_dofs_unconstrained": int(model.basis.N),
                "n_dofs_reduced": int(model.pairing.n_reduced),
                "build_stats": bs,
                "geometry_audit": ga,
                "pairing_audit": pa,
                "phase_audit_K_gen": phase_chk,
                "observable_partition_audit": engine.audit,
                "level_passed": c1_c3_ok,
                "t_level_s": round(time.perf_counter() - tl, 4),
            }
            atomic_write_json(ckpt, rec)
            level_audits[lvl] = rec
            print(
                f"[Stage 1] PERT10 {lvl}: elems={rec['n_elements']} ndof_red={rec['n_dofs_reduced']} "
                f"jac_min={ga['jacobian']['scaled_jacobian_min']:.4f} "
                f"vol_err={ga['volume_discrepancy']['rel_err']:.3e} "
                f"area_err={ga['area_discrepancy']['area_free_rel_err']:.3e} "
                f"iface_max={ga['interface_discrepancy']['max_free_surface_err']:.3e} "
                f"passed={c1_c3_ok} ({rec['t_level_s']} s)"
            )
            del bundle, model, engine
            gc.collect()

        def _strictly_dec(vals: list[float]) -> bool:
            return all(vals[i + 1] < vals[i] for i in range(len(vals) - 1))

        lv3 = ("L1_s1", "L2_s2", "L3_compact")
        mono_checks = {
            "volume_rel_err_decreasing_primary": _strictly_dec([level_audits[l]["geometry_audit"]["volume_discrepancy"]["rel_err"] for l in lv3]),
            "area_free_rel_err_decreasing_primary": _strictly_dec([level_audits[l]["geometry_audit"]["area_discrepancy"]["area_free_rel_err"] for l in lv3]),
            "area_periodic_rel_err_decreasing_primary": _strictly_dec([level_audits[l]["geometry_audit"]["area_discrepancy"]["area_periodic_rel_err"] for l in lv3]),
            "curved_interface_max_err_decreasing_primary": _strictly_dec([level_audits[l]["geometry_audit"]["interface_discrepancy"]["max_free_surface_err"] for l in lv3]),
            "mu_core_err_decreasing_primary": _strictly_dec([level_audits[l]["observable_partition_audit"]["mu_core_abs_err"] for l in lv3]),
        }

        oh_ckpt = geom_dir / "PERT10_L1_s1_oh_symmetry.json"
        if oh_ckpt.exists():
            oh_res = json.loads(oh_ckpt.read_text(encoding="utf-8"))
            print(f"[Stage 1] Loaded cached PERT10 L1_s1 O_h symmetry: max_df={oh_res['max_abs_f_star_diff']:.3e}")
        else:
            bundle, model, engine = build_model_and_engine("PERT10", "L1_s1")
            vol_m = engine.v_tot
            oh_ks = {
                "base": np.array([0.37, 0.21, 0.13], dtype=np.float64),
                "perm_xy": np.array([0.21, 0.37, 0.13], dtype=np.float64),
                "mirror_x": np.array([-0.37, 0.21, 0.13], dtype=np.float64),
                "inversion": np.array([-0.37, -0.21, -0.13], dtype=np.float64),
            }
            oh_sols: dict[str, Any] = {}
            for lbl, k_pi in oh_ks.items():
                r = solve_pa12_point_tight(model, k_pi, vol_mesh=vol_m, decomposer=None, certify_full=False)
                oh_sols[lbl] = {"k_over_pi": k_pi.tolist(), "f_star": r["f_star"][:12], "qualified_ok": r["qualified_ok"]}
            f_base = np.asarray(oh_sols["base"]["f_star"], dtype=np.float64)
            diffs = {
                lbl: float(np.max(np.abs(np.asarray(oh_sols[lbl]["f_star"], dtype=np.float64) - f_base)))
                for lbl in ("perm_xy", "mirror_x", "inversion")
            }
            max_df = max(diffs.values())
            oh_res = {
                "level": "L1_s1",
                "case_name": "PERT10",
                "sols": oh_sols,
                "max_abs_f_star_diff_by_op": diffs,
                "max_abs_f_star_diff": max_df,
                "all_sols_qualified": all(v["qualified_ok"] for v in oh_sols.values()),
                "passed": bool(max_df <= TOL_OH_SYMM_F and all(v["qualified_ok"] for v in oh_sols.values())),
            }
            atomic_write_json(oh_ckpt, oh_res)
            print(f"[Stage 1] PERT10 L1_s1 O_h symmetry: max_df={max_df:.3e}, passed={oh_res['passed']}")
            del bundle, model, engine
            gc.collect()

    res_sum = mon.summary()
    out = {
        "stage": "stage1_pert10_geom_and_oh",
        "levels": level_audits,
        "monotonicity_checks": mono_checks,
        "oh_symmetry_L1": oh_res,
        "passed": bool(
            all(v["level_passed"] for v in level_audits.values())
            and all(mono_checks.values())
            and oh_res["passed"]
        ),
        "resources": res_sum,
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(geom_dir / "_stage1_summary.json", out)
    print(f"[Stage 1] Complete: passed={out['passed']} peak_ram={res_sum['host_ram']['peak_process_wset_mib']:.1f} MiB ({out['t_stage_s']} s)")
    if not out["passed"]:
        raise RuntimeError("Stage 1 PERT10 mesh/Oh qualification failed!")
    return out


# ---------------------------------------------------------------------------
# Stage 2: Distinct Fixed-Outer-Cross-Section Local Control (LOC_NOM & LOC_PERT10)
# ---------------------------------------------------------------------------
def run_stage2() -> dict[str, Any]:
    t0 = time.perf_counter()
    lc_dir = CKPT_DIR / "local_control"
    lc_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {"LOC_NOM": {}, "LOC_PERT10": {}}
    l3_s3_status: dict[str, str] = {}

    with ResourceMonitor(poll_gpu=True) as mon:
        for lvl in ("L1_s1", "L2_s2", "L3_compact", "L3_s3"):
            run_arp = lvl in ("L1_s1", "L2_s2")
            for case_name in ("LOC_NOM", "LOC_PERT10"):
                ckpt_json = lc_dir / f"{case_name}_{lvl}.json"
                ckpt_npz = lc_dir / f"{case_name}_{lvl}.npz"
                if ckpt_json.exists() and ckpt_npz.exists():
                    rec = json.loads(ckpt_json.read_text(encoding="utf-8"))
                    results[case_name][lvl] = rec
                    if lvl == "L3_s3":
                        l3_s3_status[case_name] = "completed"
                    print(
                        f"[Stage 2] Loaded cached {case_name} {lvl}: qualified={rec['qualified_ok']} "
                        f"core_modes={[(m['subtype'], round(m['f_star_mean'], 5)) for m in rec['core_dominated_local_modes']]}"
                    )
                    continue

                print(f"[Stage 2] Solving {case_name} on {lvl} (arpack={run_arp})...")
                try:
                    bundle, model, engine = build_model_and_engine(case_name, lvl)
                    check_ram_cap(mon, f"stage2_{case_name}_{lvl}_build")
                    res = solve_local_control_tight(
                        model, engine, nev_req=15, extra=10, sigma=-0.01,
                        m_krylov_max=6, max_restarts=40, seed=17, run_arpack=run_arp,
                    )
                    check_ram_cap(mon, f"stage2_{case_name}_{lvl}_solve")
                    U_ext = res.pop("_U_ext")
                    dir_dofs = res.pop("_dirichlet_dofs")
                    int_dofs = res.pop("_interior_dofs")
                    res["level"] = lvl
                    res["observable_partition_audit"] = engine.audit

                    tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
                    np.savez_compressed(
                        tmp_npz,
                        U_ext=np.asarray(U_ext, dtype=np.float64),
                        lam=np.asarray(res["lambda"], dtype=np.float64),
                        f_star=np.asarray(res["f_star"], dtype=np.float64),
                        dirichlet_dofs=dir_dofs,
                        interior_dofs=int_dofs,
                    )
                    os.replace(tmp_npz, ckpt_npz)
                    atomic_write_json(ckpt_json, res)
                    results[case_name][lvl] = res
                    if lvl == "L3_s3":
                        l3_s3_status[case_name] = "completed"
                    print(
                        f"[Stage 2] DONE {case_name} {lvl}: qualified={res['qualified_ok']} "
                        f"nev={res['nev_closed']} t={res['timing_s']['total']:.1f}s "
                        f"pardiso_peak={res['pardiso_peak_mib']:.1f} MiB "
                        f"core_modes={[(m['subtype'], round(m['f_star_mean'], 6)) for m in res['core_dominated_local_modes']]}"
                    )
                    del bundle, model, engine, U_ext
                    gc.collect()
                except Exception as e:
                    if lvl == "L3_s3":
                        l3_s3_status[case_name] = f"fallback_to_L3_compact: {e}"
                        print(f"[Stage 2] L3_s3 fallback triggered for {case_name}: {e}")
                        gc.collect()
                    else:
                        raise

        param_overlaps: dict[str, Any] = {}
        for lvl in ("L1_s1", "L2_s2", "L3_compact", "L3_s3"):
            if lvl not in results["LOC_NOM"] or lvl not in results["LOC_PERT10"]:
                continue
            p_ov = lc_dir / f"LOC_param_overlap_{lvl}.json"
            if p_ov.exists():
                cached_ov = json.loads(p_ov.read_text(encoding="utf-8"))
                if cached_ov.get("parametric_alignment", {}).get("bijection_verified"):
                    param_overlaps[lvl] = cached_ov
                    continue
            _, m_nom, _ = build_model_only("LOC_NOM", lvl)
            _, m_pert, _ = build_model_only("LOC_PERT10", lvl)
            d_n = np.load(lc_dir / f"LOC_NOM_{lvl}.npz")
            d_p = np.load(lc_dir / f"LOC_PERT10_{lvl}.npz")
            ov = compute_parametric_overlaps(
                d_n["U_ext"], d_n["lam"], d_p["U_ext"], d_p["lam"],
                m_nom.M0, m_pert.M0, basis_nom=m_nom.basis, basis_pert=m_pert.basis,
            )
            atomic_write_json(p_ov, ov)
            param_overlaps[lvl] = ov
            del m_nom, m_pert
            gc.collect()

    res_sum = mon.summary()
    all_qual = all(
        rec["qualified_ok"]
        for case_d in results.values()
        for rec in case_d.values()
    )
    out = {
        "stage": "stage2_local_control",
        "passed": bool(all_qual),
        "l3_s3_status": l3_s3_status,
        "cases": {
            cn: {
                lvl: {
                    "qualified_ok": r["qualified_ok"],
                    "nev_closed": r["nev_closed"],
                    "core_dominated_local_modes": r["core_dominated_local_modes"],
                    "ligament_dominated_local_modes": r["ligament_dominated_local_modes"],
                    "max_rel_f_halfwidth": r["certification"]["max_rel_f_halfwidth"],
                    "arpack_pass": None if r["arpack_cross_check"] is None else r["arpack_cross_check"]["pass"],
                    "pardiso_peak_mib": r["pardiso_peak_mib"],
                    "t_total_s": r["timing_s"]["total"],
                }
                for lvl, r in lvl_d.items()
            }
            for cn, lvl_d in results.items()
        },
        "loc_parametric_overlaps": param_overlaps,
        "resources": res_sum,
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(lc_dir / "_stage2_summary.json", out)
    print(f"[Stage 2] Complete: passed={out['passed']} peak_ram={res_sum['host_ram']['peak_process_wset_mib']:.1f} MiB ({out['t_stage_s']} s)")
    if not out["passed"]:
        raise RuntimeError("Stage 2 local-control qualification failed!")
    return out


# ---------------------------------------------------------------------------
# Helpers for Bloch Legs, Loading T07 Modal Fields, & Adaptive Bisection
# ---------------------------------------------------------------------------
def _leg_k_id(leg: str, t_frac: float) -> str:
    """Canonical k_id matching T07 naming where points coincide."""
    if leg == "GX":
        if abs(t_frac - 0.0) < 1e-12:
            return "Gamma"
        if abs(t_frac - 1.0) < 1e-12:
            return "X"
        for num in (1, 2, 3):
            if abs(t_frac - num / 4.0) < 1e-12:
                return f"P_G_X_{num}of4"
        for den in (8, 16, 32):
            num_r = round(t_frac * den)
            if abs(t_frac - num_r / den) < 1e-12:
                return f"GX_{num_r}of{den}"
        return f"GX_t{t_frac:.5f}".replace(".", "p")
    elif leg == "MR":
        if abs(t_frac - 0.0) < 1e-12:
            return "M"
        if abs(t_frac - 1.0) < 1e-12:
            return "R"
        for den in (8, 16, 32):
            num_r = round(t_frac * den)
            if abs(t_frac - num_r / den) < 1e-12:
                return f"MR_{num_r}of{den}"
        return f"MR_t{t_frac:.5f}".replace(".", "p")
    raise ValueError(f"Unknown leg: {leg}")


def _leg_k_over_pi(leg: str, t_frac: float) -> np.ndarray:
    if leg == "GX":
        return np.array([t_frac, 0.0, 0.0], dtype=np.float64)
    if leg == "MR":
        return np.array([1.0, 1.0, t_frac], dtype=np.float64)
    raise ValueError(f"Unknown leg: {leg}")


def _ensure_bloch_point(
    case_name: str,
    level: str,
    k_id: str,
    k_over_pi: np.ndarray,
    model: SkfemBlochModel,
    engine: T19ObservableEngine,
    out_dir: Path,
    mon: ResourceMonitor,
    certify_full: bool = True,
    reuse_t07: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Load from T07 (if NOM & present), or load cached T19 checkpoint, or solve and save atomically."""
    # 1. Reuse T07 verbatim if NOM and available
    if reuse_t07 and case_name == "NOM":
        t07_npz = T07_DIR / "modal_fields" / f"{level}_{k_id}.npz"
        t07_json = T07_DIR / "checkpoints" / level / f"{k_id}.json"
        if t07_npz.exists() and t07_json.exists():
            d = np.load(t07_npz)
            rec = json.loads(t07_json.read_text(encoding="utf-8"))
            rec["_source"] = f"T07:{level}/{k_id}"
            return rec, d["U_full"], d["lam"]

    # 2. Reuse T19 checkpoint if present, qualified, and meeting required certification level
    ckpt_json = out_dir / f"{level}_{k_id}.json"
    ckpt_npz = out_dir / f"{level}_{k_id}.npz"
    if ckpt_json.exists() and ckpt_npz.exists():
        rec = json.loads(ckpt_json.read_text(encoding="utf-8"))
        has_full = rec.get("certification", {}).get("mode") == "full_t15_brackets"
        if rec.get("qualified_ok", False) and ((not certify_full) or has_full):
            d = np.load(ckpt_npz)
            rec["_source"] = f"T19:{case_name}/{level}/{k_id}"
            return rec, d["U_full"], d["lam"]

    # 3. Solve with identical T07/T15 tight two-shift block Krylov solver
    # Use sigma_low = -0.05 for very small k (long-wavelength) to maximize spectral separation
    k_norm = float(np.linalg.norm(k_over_pi))
    sig_lo = -0.05 if (0.0 < k_norm < 0.05) else -0.25
    res = solve_pa12_point_tight(
        model, k_over_pi, vol_mesh=engine.v_tot, decomposer=None,
        certify_full=certify_full, sigma_low=sig_lo, return_vectors=True,
    )
    if (not res["qualified_ok"]) and (not res["all_nonrigid_modes_pass_t15"]):
        print(f"  [Retry deeper Krylov] {case_name} {level} {k_id} (borderline comp_be={res['max_comp_backward_err_nonrigid']:.3e})")
        res = solve_pa12_point_tight(
            model, k_over_pi, vol_mesh=engine.v_tot, decomposer=None,
            certify_full=certify_full, sigma_low=-0.10,
            extra_low=10, extra_hi=12, m_krylov_max=6,
            seed_low=11, seed_hi=29, return_vectors=True,
        )
    check_ram_cap(mon, f"{case_name}_{level}_{k_id}")
    U_red = res.pop("_U_red")
    U_full = res.pop("_U_full")
    lam = np.asarray(res["lambda"], dtype=np.float64)
    res["case_name"] = case_name
    res["level"] = level
    res["k_id"] = k_id
    res["_source"] = f"T19:{case_name}/{level}/{k_id}"

    tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        k_over_pi=np.asarray(k_over_pi, dtype=np.float64),
        k_rad=np.asarray(k_over_pi, dtype=np.float64) * np.pi,
        lam=lam,
        f_star=np.asarray(res["f_star"], dtype=np.float64),
        U_red=np.asarray(U_red, dtype=np.complex128),
        U_full=np.asarray(U_full, dtype=np.complex128),
    )
    os.replace(tmp_npz, ckpt_npz)
    atomic_write_json(ckpt_json, res)
    print(
        f"  [Solved] {case_name} {level} {k_id:20s} k={np.round(k_over_pi, 4).tolist()} "
        f"qual={res['qualified_ok']} f6={res['f6_star']:.6f} f7={res['f7_star']:.6f} "
        f"t={res['timing_s']['total']:.1f}s"
    )
    if not res["qualified_ok"]:
        raise RuntimeError(f"Unqualified Bloch solve at {case_name} {level} {k_id}!")
    return res, U_full, lam


def _track_leg_with_bisection(
    case_name: str,
    level: str,
    leg: str,
    model: SkfemBlochModel,
    engine: T19ObservableEngine,
    out_dir: Path,
    mon: ResourceMonitor,
    reuse_t07: bool,
    certify_bisect: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray]]]:
    """Track all clusters along leg (GX or MR) starting at pi/8, bisecting up to depth 2 (pi/32)
    whenever Section 3.3 continuation/split-merge or two-outgoing-overlaps criteria trigger,
    plus targeted crossing-point verification probes for every paired band-index crossing."""
    pts_t = [i / 8.0 for i in range(9)]
    loaded: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray]] = {}
    bisect_cap = BISECT_MAX_PER_LEG_L2 if level == "L2_s2" else 12
    n_bisects_done = 0

    def _get(t_val: float, is_bisect: bool = False) -> tuple[str, dict[str, Any], np.ndarray, np.ndarray]:
        kid = _leg_k_id(leg, t_val)
        if kid not in loaded:
            kpi = _leg_k_over_pi(leg, t_val)
            cert = (not is_bisect) and (level == "L1_s1" or t_val in (0.0, 1.0) or case_name == "NOM")
            if is_bisect:
                cert = certify_bisect
            loaded[kid] = _ensure_bloch_point(
                case_name, level, kid, kpi, model, engine, out_dir, mon,
                certify_full=cert, reuse_t07=reuse_t07,
            )
        r, U, lam = loaded[kid]
        return kid, r, U, lam

    # Pre-load initial pi/8 grid
    for tv in pts_t:
        _get(tv, is_bisect=False)

    # Adaptive bisection loop (frozen Section 3.3 triggers, depth up to pi/32, cap bisect_cap)
    for depth in range(BISECT_MAX_DEPTH):
        new_ts: list[float] = []
        for idx in range(len(pts_t) - 1):
            tA, tB = pts_t[idx], pts_t[idx + 1]
            kA, _, UA, lamA = _get(tA)
            kB, _, UB, lamB = _get(tB)
            step = compute_step_overlaps(
                UA, lamA, _leg_k_over_pi(leg, tA) * np.pi,
                UB, lamB, _leg_k_over_pi(leg, tB) * np.pi,
                model.M0, engine.X_dof,
                is_endpoint_A=(abs(tA) < 1e-12),
                is_endpoint_B=(abs(tB - 1.0) < 1e-12),
            )
            if step["needs_bisection"] and n_bisects_done < bisect_cap:
                t_mid = 0.5 * (tA + tB)
                print(
                    f"  [Bisect depth={depth+1}] {case_name} {level} {leg} "
                    f"{kA}->{kB} mid={t_mid:.5f}: {step['bisect_reasons'][:2]}"
                )
                _get(t_mid, is_bisect=True)
                new_ts.append(t_mid)
                n_bisects_done += 1
        if not new_ts:
            break
        pts_t = sorted(set(pts_t + new_ts))

    # Final step-by-step overlap pass on resolved dyadic grid
    point_list: list[dict[str, Any]] = []
    step_list: list[dict[str, Any]] = []
    for tv in pts_t:
        kid, r, _, _ = _get(tv)
        point_list.append({
            "t_frac": tv,
            "k_id": kid,
            "k_over_pi": _leg_k_over_pi(leg, tv).tolist(),
            "source": r.get("_source"),
            "f_star": r["f_star"],
        })
    for idx in range(len(pts_t) - 1):
        tA, tB = pts_t[idx], pts_t[idx + 1]
        kA, _, UA, lamA = _get(tA)
        kB, _, UB, lamB = _get(tB)
        step = compute_step_overlaps(
            UA, lamA, _leg_k_over_pi(leg, tA) * np.pi,
            UB, lamB, _leg_k_over_pi(leg, tB) * np.pi,
            model.M0, engine.X_dof,
            is_endpoint_A=(abs(tA) < 1e-12),
            is_endpoint_B=(abs(tB - 1.0) < 1e-12),
        )
        step["from_k_id"] = kA
        step["to_k_id"] = kB
        step["t_from"] = tA
        step["t_to"] = tB
        step_list.append(step)

    # Targeted crossing-point verification probes for every paired interior band-index swap
    # in bands 1..12, directly testing the Section 3.3 minimum-splitting (< 1e-3 f*) and
    # mixing criteria without disturbing the dyadic tracking grid.
    crossing_verifications: list[dict[str, Any]] = []
    for step in step_list:
        tA, tB = step["t_from"], step["t_to"]
        if abs(tA) < 1e-12 or abs(tB - 1.0) < 1e-12:
            continue
        kA, kB = step["from_k_id"], step["to_k_id"]
        _, rA, UA, lamA = _get(tA)
        _, rB, UB, lamB = _get(tB)
        fA_all = rA["f_star"]
        fB_all = rB["f_star"]
        clA = step["clusters_A"]
        clB = step["clusters_B"]
        cont_map: dict[int, int] = {}
        for tr in step["transitions"]:
            if tr["status"] == "unambiguous_continuation" and len(tr["to_clusters"]) == 1 and tr["from_bands"][0] <= 12:
                cont_map[tr["from_cluster"] - 1] = tr["to_clusters"][0] - 1
        c_keys = sorted(cont_map.keys())
        for ii in range(len(c_keys)):
            c1A = c_keys[ii]
            c1B = cont_map[c1A]
            for jj in range(ii + 1, len(c_keys)):
                c2A = c_keys[jj]
                c2B = cont_map[c2A]
                if c1B <= c2B:
                    continue
                b1A, b2A = clA[c1A], clA[c2A]
                b1B, b2B = clB[c1B], clB[c2B]
                m1 = b1A[1] - b1A[0] + 1
                m2 = b2A[1] - b2A[0] + 1
                f1A = float(np.mean(fA_all[b1A[0] - 1 : b1A[1]]))
                f2A = float(np.mean(fA_all[b2A[0] - 1 : b2A[1]]))
                f1B = float(np.mean(fB_all[b1B[0] - 1 : b1B[1]]))
                f2B = float(np.mean(fB_all[b2B[0] - 1 : b2B[1]]))
                # Secant/linear bracket refinement (up to 3 crossing-verification probes until rel_gap < 1e-3;
                # dyadic bisections above remain strictly capped at bisect_cap = 6 per leg on L2_s2)
                tl, tr_t = tA, tB
                fl1, fl2 = f1A, f2A
                fr1, fr2 = f1B, f2B
                probes: list[dict[str, Any]] = []
                best_rel_gap = min(
                    abs(f2A - f1A) / max(0.5 * (f1A + f2A), 1e-30),
                    abs(f2B - f1B) / max(0.5 * (f1B + f2B), 1e-30),
                )
                for p_idx in range(3):
                    if best_rel_gap < 1e-3:
                        break
                    denom = (fr1 - fl1) - (fr2 - fl2)
                    if abs(denom) <= 1e-15:
                        break
                    alpha = max(0.05, min(0.95, (fl2 - fl1) / denom))
                    t_est = round(tl + alpha * (tr_t - tl), 5)
                    if any(abs(t_est - t_old) < 1e-5 for t_old in [tl, tr_t]):
                        break
                    print(
                        f"  [Crossing-probe {p_idx+1}] {case_name} {level} {leg} "
                        f"[{tl:.5f},{tr_t:.5f}] bands {b1A}x{b2A} -> t_est={t_est:.5f}"
                    )
                    kP, rP, UP, lamP = _get(t_est, is_bisect=True)
                    # Measure overlap from branch 1 and branch 2 at tA onto the combined band slice at t_est
                    lo_b = min(b1A[0], b2A[0]) - 1
                    hi_b = max(b1A[1], b2A[1])
                    fP_slice = [float(x) for x in rP["f_star"][lo_b:hi_b]]
                    # Project branch-1 and branch-2 subspaces from tA onto UP[:, lo_b:hi_b] via M0
                    # Identify which eigenvalues in [lo_b:hi_b] belong to branch 1 vs branch 2
                    U1A = UA[:, b1A[0] - 1 : b1A[1]]
                    U2A = UA[:, b2A[0] - 1 : b2A[1]]
                    UP_sl = UP[:, lo_b:hi_b]
                    # Compute per-mode weight in branch 1 vs branch 2
                    MU1A = model.M0 @ U1A
                    MU2A = model.M0 @ U2A
                    w1 = np.sum(np.abs(MU1A.conj().T @ UP_sl) ** 2, axis=0)
                    w2 = np.sum(np.abs(MU2A.conj().T @ UP_sl) ** 2, axis=0)
                    # Check if clusters merged (accidental degeneracy) vs stayed distinct
                    st_AP = compute_step_overlaps(
                        UA, lamA, _leg_k_over_pi(leg, tA) * np.pi,
                        UP, lamP, _leg_k_over_pi(leg, t_est) * np.pi,
                        model.M0, engine.X_dof,
                        is_endpoint_A=False, is_endpoint_B=False,
                    )
                    # Assign modes by top-m1 w1 vs remaining m2
                    idx_1 = sorted(np.argsort(-w1)[:m1].tolist())
                    idx_2 = [q for q in range(m1 + m2) if q not in idx_1]
                    fp1 = float(np.mean([fP_slice[q] for q in idx_1]))
                    fp2 = float(np.mean([fP_slice[q] for q in idx_2]))
                    rel_gap_p = abs(fp2 - fp1) / max(0.5 * (fp1 + fp2), 1e-30)
                    # Also check raw max spread across the crossing slice
                    raw_span_rel = (max(fP_slice) - min(fP_slice)) / max(float(np.mean(fP_slice)), 1e-30)
                    # Compute direct M0-normalized subspace overlaps onto the two identified
                    # probe eigen-subspaces (idx_1, idx_2) whenever their eigenvalues are
                    # separated above numerical degeneracy (inter_rel_lam_gap > 1e-9), so
                    # merged accidental-degeneracy probes (< 1e-4 cluster tol) still receive
                    # a directly measured cross-mixing bound rather than an unmeasured 0.0.
                    merged_at_probe = bool(len([c for c in st_AP["clusters_B"] if c[0] >= lo_b + 1 and c[1] <= hi_b]) == 1)
                    lamP_sl = np.asarray(lamP[lo_b:hi_b], dtype=np.float64)
                    inter_lam_gap = float(
                        min(abs(float(lamP_sl[a]) - float(lamP_sl[b])) for a in idx_1 for b in idx_2)
                    )
                    inter_rel_lam_gap = inter_lam_gap / max(float(np.mean(lamP_sl)), 1e-30)
                    UP_1 = UP_sl[:, idx_1]
                    UP_2 = UP_sl[:, idx_2]
                    if inter_rel_lam_gap > 1e-9:
                        o_11 = float(np.sum(np.abs(MU1A.conj().T @ UP_1) ** 2) / m1)
                        o_22 = float(np.sum(np.abs(MU2A.conj().T @ UP_2) ** 2) / m2)
                        o_12 = float(np.sum(np.abs(MU1A.conj().T @ UP_2) ** 2) / m1)
                        o_21 = float(np.sum(np.abs(MU2A.conj().T @ UP_1) ** 2) / m2)
                        o_cross_p: float | None = float(max(o_12, o_21))
                        o_cross_measured = True
                    else:
                        # Truly degenerate within 1e-9: basis inside merged subspace is arbitrary;
                        # report subspace union preservation and leave cross-mixing unmeasured (None).
                        c_m = next(ci for ci, c in enumerate(st_AP["clusters_B"]) if c[0] == lo_b + 1 and c[1] == hi_b)
                        o_11 = float(st_AP["O_ab"][c1A][c_m])
                        o_22 = float(st_AP["O_ab"][c2A][c_m])
                        o_12 = None
                        o_21 = None
                        o_cross_p = None
                        o_cross_measured = False
                    probes.append({
                        "k_id": kP,
                        "t_frac": t_est,
                        "f_branch1": fp1,
                        "f_branch2": fp2,
                        "rel_splitting": rel_gap_p,
                        "slice_rel_span": raw_span_rel,
                        "inter_branch_rel_lam_gap": inter_rel_lam_gap,
                        "merged_accidental_degeneracy": merged_at_probe,
                        "O_branch1_from_tA": o_11,
                        "O_branch2_from_tA": o_22,
                        "O_cross_1A_to_2P": o_12,
                        "O_cross_2A_to_1P": o_21,
                        "O_cross_at_probe": o_cross_p,
                        "O_cross_measured": o_cross_measured,
                    })
                    best_rel_gap = min(best_rel_gap, rel_gap_p)
                    # Narrow bracket preserving sign change of (f2 - f1)
                    if (fp2 - fp1) * (fl2 - fl1) > 0.0:
                        tl, fl1, fl2 = t_est, fp1, fp2
                    else:
                        tr_t, fr1, fr2 = t_est, fp1, fp2

                crossing_verifications.append({
                    "step": f"{kA}->{kB}",
                    "t_interval": [tA, tB],
                    "branch1_from_bands": b1A,
                    "branch1_to_bands": b1B,
                    "branch2_from_bands": b2A,
                    "branch2_to_bands": b2B,
                    "O_swap_branch1": float(step["O_ab"][c1A][c1B]),
                    "O_swap_branch2": float(step["O_ab"][c2A][c2B]),
                    "O_cross_1A_to_2B": float(step["O_ab"][c1A][c2B]),
                    "O_cross_2A_to_1B": float(step["O_ab"][c2A][c1B]),
                    "probes": probes,
                    "min_verified_rel_splitting": float(best_rel_gap),
                    "min_splitting_lt_1e3": bool(best_rel_gap < 1e-3),
                })

    return point_list, step_list, crossing_verifications, loaded


def _compute_effective_wave_speeds(
    r_01: dict[str, Any],
    r_02: dict[str, Any],
) -> dict[str, Any]:
    """Section 3.2 item 4: homogenized effective-lattice acoustic wave speeds along [100]
    at k1/pi = (0.01, 0, 0), cross-checked at k2/pi = (0.02, 0, 0) (<= 0.5% agreement)."""
    f01 = r_01["f_star"]
    f02 = r_02["f_star"]
    # Transverse acoustic doublet (bands 1, 2) and longitudinal acoustic singlet (band 3)
    ct_01 = 2.0 * (0.5 * (f01[0] + f01[1])) / 0.01
    cl_01 = 2.0 * f01[2] / 0.01
    ct_02 = 2.0 * (0.5 * (f02[0] + f02[1])) / 0.02
    cl_02 = 2.0 * f02[2] / 0.02
    rel_diff_ct = abs(ct_01 - ct_02) / ct_01
    rel_diff_cl = abs(cl_01 - cl_02) / cl_01
    return {
        "c_t_eff_over_c_t": float(ct_01),
        "c_l_eff_over_c_t": float(cl_01),
        "c_t_eff_at_0p02": float(ct_02),
        "c_l_eff_at_0p02": float(cl_02),
        "rel_slope_diff_ct": float(rel_diff_ct),
        "rel_slope_diff_cl": float(rel_diff_cl),
        "doublet_split_0p01": float(abs(f01[1] - f01[0]) / max(f01[0], 1e-30)),
        "slope_crosscheck_le_0p5pct": bool(rel_diff_ct <= 0.005 and rel_diff_cl <= 0.005),
    }


# ---------------------------------------------------------------------------
# Stage 3: Nominal PA12 Branch Tracking, Observables, & Local-Control Overlaps
# ---------------------------------------------------------------------------
def run_stage3() -> dict[str, Any]:
    t0 = time.perf_counter()
    s0 = json.loads((CKPT_DIR / "stage0_integrity.json").read_text(encoding="utf-8"))
    carried_coords = s0["carried_extrema_from_t07"]["coordinates"]
    l3c_ids = s0["carried_extrema_from_t07"]["L3_compact_planned_ids"]
    l3s_ids = s0["carried_extrema_from_t07"]["L3_s3_planned_ids"]

    nom_dir = CKPT_DIR / "nom_bloch"
    lc_dir = CKPT_DIR / "local_control"
    nom_dir.mkdir(parents=True, exist_ok=True)

    stage3_levels: dict[str, Any] = {}
    mon = ResourceMonitor(poll_gpu=True)
    mon.__enter__()
    try:

        # Track & evaluate on L1_s1 and L2_s2
        for lvl in ("L1_s1", "L2_s2"):
            print(f"[Stage 3] Processing NOM on {lvl}...")
            bundle, model, engine = build_model_and_engine("NOM", lvl)
            check_ram_cap(mon, f"stage3_NOM_{lvl}_build")

            # Load LOC_NOM on this level
            d_loc = np.load(lc_dir / f"LOC_NOM_{lvl}.npz")
            U_loc, lam_loc = d_loc["U_ext"], d_loc["lam"]

            # Long-wavelength effective acoustic wave speeds
            r01, U01, l01 = _ensure_bloch_point(
                "NOM", lvl, "LW_0p01", np.array([0.01, 0.0, 0.0]), model, engine, nom_dir, mon, certify_full=True, reuse_t07=False
            )
            r02, U02, l02 = _ensure_bloch_point(
                "NOM", lvl, "LW_0p02", np.array([0.02, 0.0, 0.0]), model, engine, nom_dir, mon, certify_full=True, reuse_t07=False
            )
            eff_speeds = _compute_effective_wave_speeds(r01, r02)
            print(
                f"  [NOM {lvl}] c_t_eff/c_t={eff_speeds['c_t_eff_over_c_t']:.6f} "
                f"c_l_eff/c_t={eff_speeds['c_l_eff_over_c_t']:.6f} "
                f"(slope diff: t={eff_speeds['rel_slope_diff_ct']:.3e}, l={eff_speeds['rel_slope_diff_cl']:.3e})"
            )

            # Track GX and MR with adaptive bisection + crossing-point verification probes
            # ANALYSIS_PLAN.md:175 requires full T15 certification on ALL new NOM solves (including bisections & probes).
            gx_pts, gx_steps, gx_cross, gx_loaded = _track_leg_with_bisection(
                "NOM", lvl, "GX", model, engine, nom_dir, mon, reuse_t07=True, certify_bisect=True
            )
            mr_pts, mr_steps, mr_cross, mr_loaded = _track_leg_with_bisection(
                "NOM", lvl, "MR", model, engine, nom_dir, mon, reuse_t07=True, certify_bisect=True
            )

            # Also load all T07 carried competing extrema on this level
            all_pts: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray, int | None]] = {}
            for kid, (r, U, lam) in gx_loaded.items():
                all_pts[kid] = (r, U, lam, 0)
            for kid, (r, U, lam) in mr_loaded.items():
                all_pts[kid] = (r, U, lam, 2)
            all_pts["LW_0p01"] = (r01, U01, l01, 0)
            all_pts["LW_0p02"] = (r02, U02, l02, 0)
            for kid in l3c_ids:
                if kid not in all_pts:
                    kpi = np.asarray(carried_coords[kid], dtype=np.float64)
                    r, U, lam = _ensure_bloch_point(
                        "NOM", lvl, kid, kpi, model, engine, nom_dir, mon, certify_full=True, reuse_t07=True
                    )
                    all_pts[kid] = (r, U, lam, None)

            # Evaluate full observables and LOC_NOM overlaps for every site
            site_evals: dict[str, Any] = {}
            for kid, (r, U, lam, leg_ax) in all_pts.items():
                kpi = np.asarray(r["k_over_pi"], dtype=np.float64)
                obs = engine.evaluate_modes_and_clusters(
                    U, lam, k_over_pi=kpi, is_local_control=False, leg_axis=leg_ax,
                    c_t_eff_ratio=eff_speeds["c_t_eff_over_c_t"],
                    c_l_eff_ratio=eff_speeds["c_l_eff_over_c_t"],
                )
                loc_ov = compute_local_vs_bloch_overlaps(U_loc, lam_loc, U, lam, engine)
                site_evals[kid] = {
                    "k_id": kid,
                    "k_over_pi": kpi.tolist(),
                    "source": r.get("_source"),
                    "qualified_ok": bool(r.get("qualified_ok", True)),
                    "f6_star": float(r["f6_star"]),
                    "f7_star": float(r["f7_star"]),
                    "observables": obs,
                    "local_control_overlaps": loc_ov,
                }

            lvl_out = {
                "case_name": "NOM",
                "level": lvl,
                "partition_audit": engine.audit,
                "effective_wave_speeds": eff_speeds,
                "legs": {
                    "GX": {"points": gx_pts, "steps": gx_steps, "crossing_verifications": gx_cross},
                    "MR": {"points": mr_pts, "steps": mr_steps, "crossing_verifications": mr_cross},
                },
                "site_evaluations": site_evals,
            }
            atomic_write_json(nom_dir / f"NOM_{lvl}_analysis.json", lvl_out)
            stage3_levels[lvl] = {
                "n_sites": len(site_evals),
                "n_gx_points": len(gx_pts),
                "n_mr_points": len(mr_pts),
                "gx_any_bisection_trigger": any(s["needs_bisection"] for s in gx_steps),
                "mr_any_bisection_trigger": any(s["needs_bisection"] for s in mr_steps),
                "gx_any_unresolved_step": any(s.get("has_unresolved_transition", False) for s in gx_steps),
                "mr_any_unresolved_step": any(s.get("has_unresolved_transition", False) for s in mr_steps),
                "effective_wave_speeds": eff_speeds,
                "max_floquet_err": max(v["observables"]["floquet_phase_check"]["max_rel_err"] for v in site_evals.values()),
                "max_floquet_err_to_rms": max(v["observables"]["floquet_phase_check"]["max_rel_err_to_rms"] for v in site_evals.values()),
                "max_pointwise_floquet_err": max(v["observables"]["floquet_phase_check"]["pointwise_slave_max_err"] for v in site_evals.values()),
                "partition_verified": engine.audit["partition_verified"],
            }
            del bundle, model, engine, all_pts, gx_loaded, mr_loaded
            gc.collect()

        # Evaluate T07 carried sites on L3_compact and L3_s3 (zero new FE solves, reuse T07 modal fields verbatim!)
        eff_l2 = stage3_levels["L2_s2"]["effective_wave_speeds"]
        for lvl, site_ids in (("L3_compact", l3c_ids), ("L3_s3", l3s_ids)):
            print(f"[Stage 3] Evaluating T07 NOM modal fields & LOC_NOM overlaps on {lvl} ({len(site_ids)} sites)...")
            bundle, model, engine = build_model_and_engine("NOM", lvl)
            check_ram_cap(mon, f"stage3_NOM_{lvl}_build")
            loc_npz = lc_dir / f"LOC_NOM_{lvl}.npz"
            has_loc = loc_npz.exists()
            if has_loc:
                d_loc = np.load(loc_npz)
                U_loc, lam_loc = d_loc["U_ext"], d_loc["lam"]
            else:
                U_loc = lam_loc = None

            site_evals = {}
            for kid in site_ids:
                kpi = np.asarray(carried_coords[kid], dtype=np.float64)
                r, U, lam = _ensure_bloch_point(
                    "NOM", lvl, kid, kpi, model, engine, nom_dir, mon, certify_full=True, reuse_t07=True
                )
                leg_ax = 0 if kid in ("Gamma", "X", "P_G_X_2of4") else (2 if kid in ("M", "R", "MR_2of8", "MR_4of8") else None)
                obs = engine.evaluate_modes_and_clusters(
                    U, lam, k_over_pi=kpi, is_local_control=False, leg_axis=leg_ax,
                    c_t_eff_ratio=eff_l2["c_t_eff_over_c_t"],
                    c_l_eff_ratio=eff_l2["c_l_eff_over_c_t"],
                )
                loc_ov = compute_local_vs_bloch_overlaps(U_loc, lam_loc, U, lam, engine) if has_loc else None
                site_evals[kid] = {
                    "k_id": kid,
                    "k_over_pi": kpi.tolist(),
                    "source": r.get("_source"),
                    "qualified_ok": bool(r.get("qualified_ok", True)),
                    "f6_star": float(r["f6_star"]),
                    "f7_star": float(r["f7_star"]),
                    "observables": obs,
                    "local_control_overlaps": loc_ov,
                }

            lvl_out = {
                "case_name": "NOM",
                "level": lvl,
                "partition_audit": engine.audit,
                "effective_wave_speeds_used": eff_l2,
                "site_evaluations": site_evals,
            }
            atomic_write_json(nom_dir / f"NOM_{lvl}_analysis.json", lvl_out)
            stage3_levels[lvl] = {
                "n_sites": len(site_evals),
                "has_loc_overlaps": has_loc,
                "max_floquet_err": max(v["observables"]["floquet_phase_check"]["max_rel_err"] for v in site_evals.values()),
                "max_floquet_err_to_rms": max(v["observables"]["floquet_phase_check"]["max_rel_err_to_rms"] for v in site_evals.values()),
                "max_pointwise_floquet_err": max(v["observables"]["floquet_phase_check"]["pointwise_slave_max_err"] for v in site_evals.values()),
                "partition_verified": engine.audit["partition_verified"],
            }
            del bundle, model, engine
            gc.collect()
    finally:
        mon.__exit__(None, None, None)

    res_sum = mon.summary()
    out = {
        "stage": "stage3_nom_tracking_and_observables",
        "passed": bool(
            all(v["partition_verified"] for v in stage3_levels.values())
            and all(v["max_pointwise_floquet_err"] <= 1e-12 for v in stage3_levels.values())
            and all(v["max_floquet_err_to_rms"] <= 1e-12 for v in stage3_levels.values())
            and stage3_levels["L1_s1"]["effective_wave_speeds"]["slope_crosscheck_le_0p5pct"]
            and stage3_levels["L2_s2"]["effective_wave_speeds"]["slope_crosscheck_le_0p5pct"]
        ),
        "levels": stage3_levels,
        "resources": res_sum,
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(nom_dir / "_stage3_summary.json", out)
    print(f"[Stage 3] Complete: passed={out['passed']} peak_ram={res_sum['host_ram']['peak_process_wset_mib']:.1f} MiB ({out['t_stage_s']} s)")
    return out


# ---------------------------------------------------------------------------
# Stage 4: PERT10 Bloch Solves, Cross-Checks, Tracking, & NOM<->PERT10 Matching
# ---------------------------------------------------------------------------
def run_stage4() -> dict[str, Any]:
    t0 = time.perf_counter()
    s0 = json.loads((CKPT_DIR / "stage0_integrity.json").read_text(encoding="utf-8"))
    carried_coords = s0["carried_extrema_from_t07"]["coordinates"]
    l3c_ids = s0["carried_extrema_from_t07"]["L3_compact_planned_ids"]

    pert_dir = CKPT_DIR / "pert10_bloch"
    nom_dir = CKPT_DIR / "nom_bloch"
    lc_dir = CKPT_DIR / "local_control"
    pert_dir.mkdir(parents=True, exist_ok=True)

    # Distinct carried extrema outside GX & MR pi/8
    gx_mr_set = {"Gamma", "X", "M", "R", "P_G_X_2of4", "MR_2of8", "MR_4of8"}
    carried_extra_l1 = [kid for kid in l3c_ids if kid not in gx_mr_set]
    # Top 4 distinct carried competitors for L2_s2 (2 band-6 + 2 band-7)
    carried_extra_l2 = ["MS_band6_s2_r2_d00", "MS_band6_s1_r1_d00", "ADV_03", "MS_band7_s2_r3_d01"]

    stage4_levels: dict[str, Any] = {}
    cross_checks_l1: dict[str, Any] = {}
    mon = ResourceMonitor(poll_gpu=True)
    mon.__enter__()
    try:

        for lvl, extra_kids in (("L1_s1", carried_extra_l1), ("L2_s2", carried_extra_l2)):
            print(f"[Stage 4] Processing PERT10 on {lvl}...")
            bundle, model, engine = build_model_and_engine("PERT10", lvl)
            check_ram_cap(mon, f"stage4_PERT10_{lvl}_build")
            _, model_nom, _ = build_model_only("NOM", lvl)
            d_loc = np.load(lc_dir / f"LOC_PERT10_{lvl}.npz")
            U_loc, lam_loc = d_loc["U_ext"], d_loc["lam"]

            # Effective acoustic wave speeds
            r01, U01, l01 = _ensure_bloch_point(
                "PERT10", lvl, "LW_0p01", np.array([0.01, 0.0, 0.0]), model, engine, pert_dir, mon, certify_full=True
            )
            r02, U02, l02 = _ensure_bloch_point(
                "PERT10", lvl, "LW_0p02", np.array([0.02, 0.0, 0.0]), model, engine, pert_dir, mon, certify_full=True
            )
            eff_speeds = _compute_effective_wave_speeds(r01, r02)
            print(
                f"  [PERT10 {lvl}] c_t_eff/c_t={eff_speeds['c_t_eff_over_c_t']:.6f} "
                f"c_l_eff/c_t={eff_speeds['c_l_eff_over_c_t']:.6f} "
                f"(slope diff: t={eff_speeds['rel_slope_diff_ct']:.3e}, l={eff_speeds['rel_slope_diff_cl']:.3e})"
            )

            # Track GX and MR with adaptive bisection + crossing-point verification probes
            # Full T15 brackets on L1_s1 bisections/probes; L2_s2 keeps full T15 on vertices, extrema, LW & carried sites per ANALYSIS_PLAN.md:183.
            gx_pts, gx_steps, gx_cross, gx_loaded = _track_leg_with_bisection(
                "PERT10", lvl, "GX", model, engine, pert_dir, mon, reuse_t07=False, certify_bisect=(lvl == "L1_s1")
            )
            mr_pts, mr_steps, mr_cross, mr_loaded = _track_leg_with_bisection(
                "PERT10", lvl, "MR", model, engine, pert_dir, mon, reuse_t07=False, certify_bisect=(lvl == "L1_s1")
            )

            # Carried competing extrema (always full T15 certified!)
            all_pts: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray, int | None]] = {}
            for kid, (r, U, lam) in gx_loaded.items():
                all_pts[kid] = (r, U, lam, 0)
            for kid, (r, U, lam) in mr_loaded.items():
                all_pts[kid] = (r, U, lam, 2)
            all_pts["LW_0p01"] = (r01, U01, l01, 0)
            all_pts["LW_0p02"] = (r02, U02, l02, 0)
            for kid in extra_kids:
                kpi = np.asarray(carried_coords[kid], dtype=np.float64)
                r, U, lam = _ensure_bloch_point(
                    "PERT10", lvl, kid, kpi, model, engine, pert_dir, mon, certify_full=True
                )
                all_pts[kid] = (r, U, lam, None)

            # Independent cross-solver checks (Alt Block Krylov + ARPACK) on L1_s1 at Gamma, R, X
            if lvl == "L1_s1":
                cc_ckpt = pert_dir / "PERT10_L1_s1_cross_solver.json"
                if cc_ckpt.exists():
                    cross_checks_l1 = json.loads(cc_ckpt.read_text(encoding="utf-8"))
                else:
                    for kid in ("Gamma", "R", "X"):
                        r_p = all_pts[kid][0]
                        cc = run_cross_solver_checks(model, np.asarray(r_p["k_over_pi"]), r_p, run_arpack=True)
                        cross_checks_l1[kid] = cc
                        print(
                            f"  [Cross-check PERT10 L1 {kid}] alt_pass={cc['alt_block_krylov']['pass']} "
                            f"arp_pass={cc['arpack_shift_invert']['pass']} "
                            f"dlam_alt={cc['alt_block_krylov']['max_abs_lam_diff']:.2e} "
                            f"dlam_arp={cc['arpack_shift_invert']['max_abs_lam_diff']:.2e}"
                        )
                    atomic_write_json(cc_ckpt, cross_checks_l1)

            # Evaluate observables, LOC_PERT10 overlaps, and NOM <-> PERT10 parametric overlaps
            perm_lvl, perm_audit_lvl = compute_parametric_dof_permutation(model_nom.basis, model.basis)
            site_evals: dict[str, Any] = {}
            for kid, (r, U, lam, leg_ax) in all_pts.items():
                kpi = np.asarray(r["k_over_pi"], dtype=np.float64)
                obs = engine.evaluate_modes_and_clusters(
                    U, lam, k_over_pi=kpi, is_local_control=False, leg_axis=leg_ax,
                    c_t_eff_ratio=eff_speeds["c_t_eff_over_c_t"],
                    c_l_eff_ratio=eff_speeds["c_l_eff_over_c_t"],
                )
                loc_ov = compute_local_vs_bloch_overlaps(U_loc, lam_loc, U, lam, engine)

                # Check if NOM modal field exists at same (lvl, kid) for parametric overlap
                param_ov = None
                t07_npz = T07_DIR / "modal_fields" / f"{lvl}_{kid}.npz"
                t19_nom_npz = nom_dir / f"{lvl}_{kid}.npz"
                nom_npz = t07_npz if t07_npz.exists() else (t19_nom_npz if t19_nom_npz.exists() else None)
                if nom_npz is not None:
                    dn = np.load(nom_npz)
                    param_ov = compute_parametric_overlaps(
                        dn["U_full"], dn["lam"], U, lam, model_nom.M0, model.M0,
                        perm=perm_lvl, perm_audit=perm_audit_lvl,
                    )

                site_evals[kid] = {
                    "k_id": kid,
                    "k_over_pi": kpi.tolist(),
                    "qualified_ok": bool(r["qualified_ok"]),
                    "f6_star": float(r["f6_star"]),
                    "f7_star": float(r["f7_star"]),
                    "observables": obs,
                    "local_control_overlaps": loc_ov,
                    "nom_to_pert10_parametric_overlap": param_ov,
                }

            # Find PERT10 band-6 max & band-7 min on this level
            win_b6 = max(site_evals.items(), key=lambda kv: kv[1]["f6_star"])[0]
            win_b7 = min(site_evals.items(), key=lambda kv: kv[1]["f7_star"])[0]

            lvl_out = {
                "case_name": "PERT10",
                "level": lvl,
                "partition_audit": engine.audit,
                "parametric_alignment": perm_audit_lvl,
                "effective_wave_speeds": eff_speeds,
                "winner_band6": {"k_id": win_b6, "f6_star": site_evals[win_b6]["f6_star"]},
                "winner_band7": {"k_id": win_b7, "f7_star": site_evals[win_b7]["f7_star"]},
                "legs": {
                    "GX": {"points": gx_pts, "steps": gx_steps, "crossing_verifications": gx_cross},
                    "MR": {"points": mr_pts, "steps": mr_steps, "crossing_verifications": mr_cross},
                },
                "site_evaluations": site_evals,
            }
            atomic_write_json(pert_dir / f"PERT10_{lvl}_analysis.json", lvl_out)
            stage4_levels[lvl] = {
                "n_sites": len(site_evals),
                "winner_band6": lvl_out["winner_band6"],
                "winner_band7": lvl_out["winner_band7"],
                "n_gx_points": len(gx_pts),
                "n_mr_points": len(mr_pts),
                "gx_any_bisection_trigger": any(s["needs_bisection"] for s in gx_steps),
                "mr_any_bisection_trigger": any(s["needs_bisection"] for s in mr_steps),
                "gx_any_unresolved_step": any(s.get("has_unresolved_transition", False) for s in gx_steps),
                "mr_any_unresolved_step": any(s.get("has_unresolved_transition", False) for s in mr_steps),
                "effective_wave_speeds": eff_speeds,
                "max_floquet_err": max(v["observables"]["floquet_phase_check"]["max_rel_err"] for v in site_evals.values()),
                "max_floquet_err_to_rms": max(v["observables"]["floquet_phase_check"]["max_rel_err_to_rms"] for v in site_evals.values()),
                "max_pointwise_floquet_err": max(v["observables"]["floquet_phase_check"]["pointwise_slave_max_err"] for v in site_evals.values()),
                "partition_verified": engine.audit["partition_verified"],
                "parametric_alignment": perm_audit_lvl,
            }
            print(
                f"  [PERT10 {lvl}] win_b6={win_b6} ({site_evals[win_b6]['f6_star']:.6f}), "
                f"win_b7={win_b7} ({site_evals[win_b7]['f7_star']:.6f})"
            )
            del bundle, model, engine, model_nom, all_pts, gx_loaded, mr_loaded
            gc.collect()

        # L3_compact on PERT10: {Gamma, X, M, R, P_G_X_2of4} + any shifted L2 winner if distinct
        l3_kids = ["Gamma", "X", "M", "R", "P_G_X_2of4"]
        for wk in (stage4_levels["L2_s2"]["winner_band6"]["k_id"], stage4_levels["L2_s2"]["winner_band7"]["k_id"]):
            if wk not in l3_kids:
                l3_kids.append(wk)
        print(f"[Stage 4] Solving PERT10 on L3_compact ({len(l3_kids)} points: {l3_kids})...")
        bundle, model, engine = build_model_and_engine("PERT10", "L3_compact")
        check_ram_cap(mon, "stage4_PERT10_L3_compact_build")
        _, model_nom, _ = build_model_only("NOM", "L3_compact")
        d_loc = np.load(lc_dir / "LOC_PERT10_L3_compact.npz")
        U_loc, lam_loc = d_loc["U_ext"], d_loc["lam"]
        eff_l2 = stage4_levels["L2_s2"]["effective_wave_speeds"]

        l2_pert_sites = json.loads((pert_dir / "PERT10_L2_s2_analysis.json").read_text(encoding="utf-8"))["site_evaluations"]
        perm_l3, perm_audit_l3 = compute_parametric_dof_permutation(model_nom.basis, model.basis)
        l3_site_evals: dict[str, Any] = {}
        for kid in l3_kids:
            if kid in carried_coords:
                kpi = np.asarray(carried_coords[kid], dtype=np.float64)
            else:
                kpi = np.asarray(l2_pert_sites[kid]["k_over_pi"], dtype=np.float64)
            r, U, lam = _ensure_bloch_point(
                "PERT10", "L3_compact", kid, kpi, model, engine, pert_dir, mon, certify_full=True
            )
            leg_ax = 0 if kid in ("Gamma", "X", "P_G_X_2of4") else (2 if kid in ("M", "R") else None)
            obs = engine.evaluate_modes_and_clusters(
                U, lam, k_over_pi=kpi, is_local_control=False, leg_axis=leg_ax,
                c_t_eff_ratio=eff_l2["c_t_eff_over_c_t"],
                c_l_eff_ratio=eff_l2["c_l_eff_over_c_t"],
            )
            loc_ov = compute_local_vs_bloch_overlaps(U_loc, lam_loc, U, lam, engine)
            param_ov = None
            t07_npz = T07_DIR / "modal_fields" / f"L3_compact_{kid}.npz"
            if t07_npz.exists():
                dn = np.load(t07_npz)
                param_ov = compute_parametric_overlaps(
                    dn["U_full"], dn["lam"], U, lam, model_nom.M0, model.M0,
                    perm=perm_l3, perm_audit=perm_audit_l3,
                )
            l3_site_evals[kid] = {
                "k_id": kid,
                "k_over_pi": kpi.tolist(),
                "qualified_ok": bool(r["qualified_ok"]),
                "f6_star": float(r["f6_star"]),
                "f7_star": float(r["f7_star"]),
                "band6_u_sol": float(r["certification"]["band6_bracket"]["f_star_halfwidth"]),
                "band7_u_sol": float(r["certification"]["band7_bracket"]["f_star_halfwidth"]),
                "observables": obs,
                "local_control_overlaps": loc_ov,
                "nom_to_pert10_parametric_overlap": param_ov,
            }

        l3_out = {
            "case_name": "PERT10",
            "level": "L3_compact",
            "partition_audit": engine.audit,
            "parametric_alignment": perm_audit_l3,
            "effective_wave_speeds_used": eff_l2,
            "site_evaluations": l3_site_evals,
        }
        atomic_write_json(pert_dir / "PERT10_L3_compact_analysis.json", l3_out)
        stage4_levels["L3_compact"] = {
            "n_sites": len(l3_site_evals),
            "k_ids": l3_kids,
            "max_floquet_err": max(v["observables"]["floquet_phase_check"]["max_rel_err"] for v in l3_site_evals.values()),
            "max_floquet_err_to_rms": max(v["observables"]["floquet_phase_check"]["max_rel_err_to_rms"] for v in l3_site_evals.values()),
            "max_pointwise_floquet_err": max(v["observables"]["floquet_phase_check"]["pointwise_slave_max_err"] for v in l3_site_evals.values()),
            "partition_verified": engine.audit["partition_verified"],
            "parametric_alignment": perm_audit_l3,
        }
        del bundle, model, engine, model_nom
        gc.collect()
    finally:
        mon.__exit__(None, None, None)

    res_sum = mon.summary()
    all_cc_pass = all(
        cc["alt_block_krylov"]["pass"] and cc["arpack_shift_invert"]["pass"]
        for cc in cross_checks_l1.values()
    )
    out = {
        "stage": "stage4_pert10_bloch_and_matching",
        "passed": bool(
            all_cc_pass
            and all(v["partition_verified"] for v in stage4_levels.values())
            and all(v["max_pointwise_floquet_err"] <= 1e-12 for v in stage4_levels.values())
            and all(v["max_floquet_err_to_rms"] <= 1e-12 for v in stage4_levels.values())
            and stage4_levels["L1_s1"]["effective_wave_speeds"]["slope_crosscheck_le_0p5pct"]
            and stage4_levels["L2_s2"]["effective_wave_speeds"]["slope_crosscheck_le_0p5pct"]
        ),
        "cross_solver_checks_L1": cross_checks_l1,
        "levels": stage4_levels,
        "resources": res_sum,
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(pert_dir / "_stage4_summary.json", out)
    print(f"[Stage 4] Complete: passed={out['passed']} peak_ram={res_sum['host_ram']['peak_process_wset_mib']:.1f} MiB ({out['t_stage_s']} s)")
    return out


# ---------------------------------------------------------------------------
# Stage 5: Independent Live Run of Frozen T22 Checker (Schedule A & B)
# ---------------------------------------------------------------------------
def run_stage5() -> dict[str, Any]:
    """Run the locked T22 production checker strictly from tasks/T22/frozen_code/
    on nominal PA12 request at Schedule A (20,30,40) and Schedule B (30,40,60)."""
    t0 = time.perf_counter()
    chk_dir = CKPT_DIR / "checker"
    chk_dir.mkdir(parents=True, exist_ok=True)

    fc_root = (T22_DIR / "frozen_code").resolve()
    # Purge any pre-existing amm imports and insert frozen_code strictly at index 0
    for k in [m for m in list(sys.modules) if m == "amm" or m.startswith("amm.")]:
        del sys.modules[k]
    sys.path.insert(0, str(fc_root))

    import amm
    import amm.certify as frozen_certify

    # Verify strict workspace isolation of every loaded amm module
    loaded_amm_paths = {}
    isolation_violations = []
    for mname, mod in sorted(sys.modules.items()):
        if mname == "amm" or mname.startswith("amm."):
            mfile = getattr(mod, "__file__", None)
            loaded_amm_paths[mname] = str(mfile)
            if mfile is None or not Path(mfile).resolve().is_relative_to(fc_root):
                isolation_violations.append(f"{mname}: {mfile}")

    actual_hash = frozen_certify.checker_hash()
    if isolation_violations or actual_hash != T22_EXPECTED_CHECKER_HASH:
        raise RuntimeError(
            f"Frozen T22 checker isolation/hash check failed: hash={actual_hash}, violations={isolation_violations}"
        )

    spec = {"family": "resonator", "kind": "sphere_ligaments", "params": {"c": PA12_C, "w": PA12_W_NOM}}
    targets = {"gap": {"f_lo": ARCHIVED_CLAIM["f_lo"], "f_hi": ARCHIVED_CLAIM["f_hi"]}}

    schedules = [
        ("schedule_A_default_20_30_40", (20, 30), (40,)),
        ("schedule_B_finer_30_40_60", (30, 40), (60,)),
    ]
    runs: dict[str, Any] = {}
    for sched_name, res_bloch, edge_res in schedules:
        ckpt = chk_dir / f"{sched_name}.json"
        if ckpt.exists():
            cert = json.loads(ckpt.read_text(encoding="utf-8"))
            runs[sched_name] = cert
            bl = cert["blocks"]["bloch"]
            print(
                f"[Stage 5] Loaded cached {sched_name}: overall={cert['verdict']} "
                f"bloch={bl['verdict']['verdict']} edge_status={bl.get('edge_status')} "
                f"safe={bl.get('convergence', {}).get('safe_interval')}"
            )
            continue

        print(f"[Stage 5] Running frozen T22 checker ({actual_hash}) live: {sched_name} res={res_bloch} edge={edge_res}...")
        ts = time.perf_counter()
        cert = frozen_certify.certify(
            spec=spec,
            targets=targets,
            res_bloch=res_bloch,
            edge_res=edge_res,
            bloch_phases=(0.25, 0.5),
            nu=PA12_NU,
            as_built=False,
            feature_min_voxels=3.0,
        )
        cert["_live_wall_s"] = round(time.perf_counter() - ts, 2)
        cert["_schedule_name"] = sched_name
        cert["_schedule_params"] = {
            "res_bloch": list(res_bloch),
            "edge_res": list(edge_res),
            "bloch_phases": [0.25, 0.5],
            "feature_min_voxels": 3.0,
            "nu": PA12_NU,
        }
        atomic_write_json(ckpt, cert)
        runs[sched_name] = cert
        bl = cert["blocks"]["bloch"]
        print(
            f"[Stage 5] DONE {sched_name} ({cert['_live_wall_s']} s): "
            f"overall={cert['verdict']} bloch={bl['verdict']['verdict']} "
            f"edge_status={bl.get('edge_status')} "
            f"below_band={bl.get('claim', {}).get('below_band')} "
            f"safe={bl.get('convergence', {}).get('safe_interval')}"
        )

    out = {
        "stage": "stage5_frozen_t22_checker_live",
        "passed": True,
        "checker_hash": actual_hash,
        "isolation_violations": isolation_violations,
        "loaded_amm_modules": loaded_amm_paths,
        "schedules": {
            sname: {
                "overall_verdict": c["verdict"],
                "overall_passed": c["passed"],
                "static_verdict": c["blocks"]["static"]["verdict"]["verdict"],
                "bloch_verdict": c["blocks"]["bloch"]["verdict"],
                "bloch_passed": c["blocks"]["bloch"]["passed"],
                "edge_status": c["blocks"]["bloch"].get("edge_status"),
                "below_band": c["blocks"]["bloch"].get("claim", {}).get("below_band"),
                "feature": c["blocks"]["bloch"].get("feature"),
                "edge_k_kept": c["blocks"]["bloch"].get("edge_k_kept"),
                "raw_edges": c["blocks"]["bloch"].get("convergence", {}).get("edges"),
                "safe_interval": c["blocks"]["bloch"].get("convergence", {}).get("safe_interval"),
                "live_wall_s": c["_live_wall_s"],
            }
            for sname, c in runs.items()
        },
        "t_stage_s": round(time.perf_counter() - t0, 4),
    }
    atomic_write_json(chk_dir / "_stage5_summary.json", out)
    print(f"[Stage 5] Complete ({out['t_stage_s']} s)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Task T19 Staged Runner")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("stage0", "stage1", "stage2", "stage3", "stage4", "stage5"),
    )
    args = parser.parse_args()
    dispatch = {
        "stage0": run_stage0,
        "stage1": run_stage1,
        "stage2": run_stage2,
        "stage3": run_stage3,
        "stage4": run_stage4,
        "stage5": run_stage5,
    }
    dispatch[args.stage]()


if __name__ == "__main__":
    main()
