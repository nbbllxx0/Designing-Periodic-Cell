"""Freeze tasks/X0_1/frozen_code/, write manifest & frozen_rule_config.json, run 427-certificate
unmocked archive regression, and run live end-to-end smoke checks on development cells P12 & P01."""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import os
import pathlib
import sys
import time

WORK_DIR = pathlib.Path(__file__).resolve().parents[2]
X01_DIR = WORK_DIR / "tasks" / "X0_1"
FROZEN_CODE = X01_DIR / "frozen_code"
OUT_DIR = X01_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PARENT_REPO = WORK_DIR.parents[2]
RESULTS_DIR = PARENT_REPO / "results"

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["AMM_RESULTS_DIR"] = str(RESULTS_DIR)
os.environ["AMM_DATA_DIR"] = str(RESULTS_DIR / "atlas")
sys.dont_write_bytecode = True
sys.path.insert(0, str(FROZEN_CODE.resolve()))

import amm  # noqa: E402
from amm import bloch, certify, edge_projection  # noqa: E402
from app import outcomes as app_outcomes  # noqa: E402


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_manifest() -> dict:
    files = {}
    tree_hasher = hashlib.sha256()
    rel_paths = sorted(
        p.relative_to(FROZEN_CODE).as_posix()
        for p in FROZEN_CODE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    )
    for rel in rel_paths:
        p = FROZEN_CODE / rel
        h = sha256_file(p)
        files[rel] = {"sha256": h, "bytes": p.stat().st_size}
        tree_hasher.update(rel.encode("utf-8") + b"\x00" + h.encode("ascii") + b"\n")
    manifest = {
        "n_files": len(files),
        "code_tree_sha256": tree_hasher.hexdigest(),
        "checker_hash": certify.checker_hash(),
        "checker_files": list(certify.checker_files()),
        "files": files,
    }
    (X01_DIR / "frozen_code_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_rule_config(manifest: dict) -> dict:
    # Verify strict module isolation
    frozen_root_str = str(FROZEN_CODE.resolve()).lower()
    for mod_name, mod in list(sys.modules.items()):
        if mod_name == "amm" or mod_name.startswith("amm.") or mod_name == "app" or mod_name.startswith("app."):
            mfile = getattr(mod, "__file__", None)
            if mfile and not str(pathlib.Path(mfile).resolve()).lower().startswith(frozen_root_str):
                raise RuntimeError(f"Isolation violation: {mod_name} -> {mfile}")

    # Lockstep assertions
    assert edge_projection.FEATURE_MIN_VOXELS == certify.FEATURE_MIN_VOXELS == 3.0
    assert edge_projection.CONVERGENCE_SAFETY == bloch.CONVERGENCE_SAFETY == 2.0
    assert edge_projection.P_MAX == bloch.P_MAX == 2.0
    assert edge_projection.P_MIN == bloch.P_MIN == 0.25
    assert edge_projection.PHASE_GROWTH_FACTOR == bloch.PHASE_GROWTH_FACTOR == 3.0

    t21_path = WORK_DIR / "tasks" / "T21" / "t08_frozen_reference_thresholds.json"
    cfg = {
        "rule_id": "X0_1_phase_averaged_phase_spread_guarded_v1",
        "executable_identity": {
            "checker_hash": manifest["checker_hash"],
            "checker_files": manifest["checker_files"],
            "code_tree_sha256": manifest["code_tree_sha256"],
            "n_files": manifest["n_files"],
        },
        "feature_rule": {
            "FEATURE_MIN_VOXELS": float(certify.FEATURE_MIN_VOXELS),
            "tpms_bottleneck_convention": "-0.5 halfway-interface",
            "feature_prerequisite_for_public_endpoints_and_fit_verdicts": True,
            "independent_geometry_and_bound_refutations_preserved": True,
        },
        "bloch_gap_rule": {
            "counted_resolutions": [20, 30],
            "edge_only_resolutions": list(certify.BLOCH_EDGE_RES),
            "extra_grid_phases_all_resolutions": list(certify.BLOCH_PHASES),
            "phase_averaging_mode": "equal-weight mean over {0.0, 0.25, 0.5} at all 3 resolutions (mirroring static_convergence); legacy single-resolution fallback preserves phase-spread-inclusive guard",
            "wave_vector_set": "K37 (n_path=4 [21] + n_interior=10 [seed=0] + 6 GPU adversarial [n=10, seed=11])",
            "CONVERGENCE_SAFETY": float(bloch.CONVERGENCE_SAFETY),
            "P_MAX": float(bloch.P_MAX),
            "P_MIN": float(bloch.P_MIN),
            "P_UPPER_SEARCH": 8.0,
            "PHASE_GROWTH_FACTOR": float(bloch.PHASE_GROWTH_FACTOR),
            "fitted_order_remainder": "e_fit = max(|d23| * h3^pu / (h2^pu - h3^pu), |d13| * h3^pu / (h1^pu - h3^pu))",
            "fitted_order_error_allowance": "err = e_fit + P_guard, where P_guard = max(P2, P3) in 3-res mode (P2 in legacy)",
            "phase_noise_gate": "P_noise = P3 in 3-res mode (P2 in legacy); admitted only when not drifting monotonically toward claim and |d12|, |d23| <= safety * P_noise, with err = max(|d23|, P_guard)",
            "band_index_count_check_on_edge_and_phase_solves": True,
            "abstention_triggers": [
                "load-path feature < 3 voxels at finest resolution (central edge_projection)",
                "inertia count failure or density_spread > 0.01 at counted resolutions",
                "mode crossing claim endpoint (count != below_band, odd count, or perturbed pivot) on any edge or phase solve",
                "finest-mesh phase-spread growth P3 > 3.0 * max(P2, 1e-4 * max(|m3|, 1.0)) and P3 > |d23|",
                "monotone drift toward claim without admissible convergence order p in [0.25, 8.0]",
                "non-monotone or inconsistent refinement exceeding safety * P_noise",
                "crossed reliance limits (safe_lo >= safe_hi -> edge_status='empty', safe_interval=[null, null])",
            ],
            "diagnostic_vs_reliance_separation": {
                "diagnostics_only": [
                    "convergence.edges",
                    "convergence.phase_edges",
                    "convergence.phase_edges_by_res",
                    "convergence.edge_search",
                    "lower_edge/upper_edge phase_means, phase_spreads_by_res, p, extrapolated",
                    "adversarial.search_edges",
                ],
                "user_reliance_limits": [
                    "safe_interval (exposed only when feature, counts, band-index, and guard pass)",
                    "margins (exposed only when edge_status == 'resolved')",
                    "verdict (certified / refuted / undetermined)",
                ],
            },
        },
        "reference_contract_sha256": sha256_file(t21_path),
    }
    cfg_sha = canonical_json_sha256(cfg)
    cfg["config_identity_sha256"] = cfg_sha
    cfg["config_identity_short16"] = cfg_sha[:16]
    (X01_DIR / "frozen_rule_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def run_427_archive_regression() -> dict:
    # Load exact 427-certificate inventory from T05
    inv_path = WORK_DIR / "tasks" / "T05" / "outputs" / "certificate_impact_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    certs = inv["certificates"] if isinstance(inv, dict) and "certificates" in inv else inv
    assert len(certs) == 427, f"Expected 427 certificates, got {len(certs)}"

    leaks_rescore = 0
    leaks_view = 0
    view_vs_rescore_mismatches = 0
    edge_status_counts = {}
    diag_preserved = 0
    diag_total = 0

    for rec in certs:
        rel = rec["rel_path"] if isinstance(rec, dict) else rec
        p = RESULTS_DIR / rel
        raw = json.loads(p.read_text(encoding="utf-8"))
        # Skip non-standard wrappers if T05 recorded a sub-path
        cert_obj = raw.get("certificate", raw) if isinstance(raw, dict) and "blocks" not in raw else raw
        if not isinstance(cert_obj, dict) or "blocks" not in cert_obj:
            continue
        bl_raw = cert_obj["blocks"].get("bloch")
        if isinstance(bl_raw, dict) and isinstance((bl_raw.get("convergence") or {}).get("edges"), dict):
            diag_total += 1
        rescored = certify.rescore_certificate(cert_obj)
        bl_res = rescored["blocks"].get("bloch")
        if isinstance(bl_res, dict):
            st = bl_res.get("edge_status")
            edge_status_counts[str(st)] = edge_status_counts.get(str(st), 0) + 1
            feat = bl_res.get("feature")
            if isinstance(feat, dict) and feat.get("passed") is False:
                if bl_res.get("safe_interval") != [None, None] or bl_res.get("margins") is not None:
                    leaks_rescore += 1
            # Raw diagnostic frequencies preserved
            if isinstance(bl_raw, dict) and isinstance((bl_raw.get("convergence") or {}).get("edges"), dict):
                raw_e = {str(k): v for k, v in bl_raw["convergence"]["edges"].items()}
                res_e = {str(k): v for k, v in ((bl_res.get("convergence") or {}).get("edges") or {}).items()}
                if raw_e == res_e:
                    diag_preserved += 1
            # Compare pure-Python projection directly on raw cert vs rescore_certificate
            proj = edge_projection.project_gap_edges(bl_raw, spec=cert_obj.get("spec"), feature_eval=certify.feature_check)
            if proj["feature_failed"] and (proj["safe_interval"] != [None, None] or proj["margins"] is not None):
                leaks_view += 1
            # Compare safe_interval within 1e-12
            si_r = bl_res.get("safe_interval")
            si_p = proj.get("safe_interval")
            if (si_r is None) != (si_p is None):
                view_vs_rescore_mismatches += 1
            elif si_r is not None:
                for a, b in zip(si_r, si_p):
                    if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-12):
                        view_vs_rescore_mismatches += 1
                        break

    out = {
        "n_certificates": len(certs),
        "leaks_rescore": leaks_rescore,
        "leaks_view": leaks_view,
        "view_vs_rescore_mismatches": view_vs_rescore_mismatches,
        "edge_status_counts": edge_status_counts,
        "diag_preserved": diag_preserved,
        "diag_total": diag_total,
    }
    (OUT_DIR / "frozen_427_regression.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert leaks_rescore == 0 and leaks_view == 0 and view_vs_rescore_mismatches == 0
    assert diag_preserved == diag_total
    return out


def run_live_smoke() -> dict:
    # 1. Live smoke on T08 P12 (7.46-voxel thick bar that failed m4 in T08!)
    t0 = time.perf_counter()
    spec_p12 = {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.7379, "w": 0.1865}}
    gap_p12 = {"f_lo": 0.385598, "f_hi": 0.523089}
    rep_p12 = certify.bloch_block(spec_p12, gap_p12, nu=0.39)
    dt_p12 = round(time.perf_counter() - t0, 1)

    # 2. Live smoke on T08 P01 (2.688-voxel below-threshold cell -> must be strictly suppressed!)
    t1 = time.perf_counter()
    spec_p01 = {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.7334, "w": 0.0672}}
    gap_p01 = {"f_lo": 0.255875, "f_hi": 0.464055}
    rep_p01 = certify.bloch_block(spec_p01, gap_p01, nu=0.30)
    dt_p01 = round(time.perf_counter() - t1, 1)

    assert rep_p12["verdict"]["verdict"] == "certified"
    assert rep_p12["edge_status"] == "resolved"
    assert rep_p12["convergence"]["mode"] == "three-resolution-phase-averaged"
    assert rep_p12["safe_interval"][1] < 0.6292688944286711  # strictly below conforming Q2 m4 bound!
    assert rep_p12["safe_interval"][1] < 0.6262079012370586  # strictly sound vs Q2 ext - 2u!

    assert rep_p01["verdict"]["verdict"] == "undetermined"
    assert rep_p01["edge_status"] == "unresolved"
    assert rep_p01["safe_interval"] == [None, None]
    assert rep_p01["margins"] is None
    assert "phase_edges_by_res" in rep_p01["convergence"]

    out = {
        "P12_thick_resolved": {
            "verdict": rep_p12["verdict"],
            "edge_status": rep_p12["edge_status"],
            "mode": rep_p12["convergence"]["mode"],
            "safe_interval": rep_p12["safe_interval"],
            "margins": rep_p12["margins"],
            "q2_m4_hi": 0.6292688944286711,
            "clearance_below_m4": 0.6292688944286711 - rep_p12["safe_interval"][1],
            "upper_edge": rep_p12["convergence"]["upper_edge"],
            "lower_edge": rep_p12["convergence"]["lower_edge"],
            "elapsed_s": dt_p12,
        },
        "P01_below_threshold": {
            "verdict": rep_p01["verdict"],
            "edge_status": rep_p01["edge_status"],
            "safe_interval": rep_p01["safe_interval"],
            "margins": rep_p01["margins"],
            "has_phase_edges_by_res": "phase_edges_by_res" in rep_p01["convergence"],
            "elapsed_s": dt_p01,
        },
    }
    (OUT_DIR / "frozen_live_smoke.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    manifest = build_manifest()
    cfg = build_rule_config(manifest)
    print(f"Frozen checker_hash={manifest['checker_hash']} tree={manifest['code_tree_sha256'][:16]} cfg={cfg['config_identity_short16']} n_files={manifest['n_files']}", flush=True)
    reg = run_427_archive_regression()
    print("427-archive regression:", json.dumps(reg), flush=True)
    smoke = run_live_smoke()
    print("Live smoke P12:", smoke["P12_thick_resolved"]["verdict"], "safe=", smoke["P12_thick_resolved"]["safe_interval"], "d_m4=", round(smoke["P12_thick_resolved"]["clearance_below_m4"], 6), f"({smoke['P12_thick_resolved']['elapsed_s']}s)", flush=True)
    print("Live smoke P01:", smoke["P01_below_threshold"]["verdict"], "safe=", smoke["P01_below_threshold"]["safe_interval"], f"({smoke['P01_below_threshold']['elapsed_s']}s)", flush=True)
