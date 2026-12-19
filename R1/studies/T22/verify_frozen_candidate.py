"""Task T22: Authenticate the frozen production executable (tasks/T22/frozen_code/)
and run complete configuration-identity, tamper-detection, pytest, 427-certificate,
and live-solver certification regression tests.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import pathlib
import shutil
import subprocess
import sys

WORK_DIR = pathlib.Path(__file__).resolve().parents[2]
TASKS_DIR = WORK_DIR / "tasks"
T22_DIR = TASKS_DIR / "T22"
FROZEN_CODE = T22_DIR / "frozen_code"
OUT_DIR = T22_DIR / "outputs"
TMP_DIR = T22_DIR / "tmp"
PARENT_REPO = WORK_DIR.parents[2]
RESULTS_DIR = PARENT_REPO / "results"

# Pin environment strictly to frozen_code before importing amm/app
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["AMM_RESULTS_DIR"] = str(RESULTS_DIR)
os.environ["AMM_DATA_DIR"] = str(RESULTS_DIR / "atlas")
sys.dont_write_bytecode = True
sys.path.insert(0, str(FROZEN_CODE.resolve()))


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def check_manifest_and_config_identity() -> dict:
    manifest = json.loads((T22_DIR / "frozen_code_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((T22_DIR / "frozen_production_config.json").read_text(encoding="utf-8"))

    # 1. Verify every file in frozen_code matches manifest (zero extra, zero missing, zero modified)
    actual_files = sorted(
        p.relative_to(FROZEN_CODE).as_posix()
        for p in FROZEN_CODE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    )
    expected_files = sorted(manifest["files"].keys())
    extra = sorted(set(actual_files) - set(expected_files))
    missing = sorted(set(expected_files) - set(actual_files))
    hash_mismatches = []
    tree_hasher = hashlib.sha256()
    for rel in expected_files:
        p = FROZEN_CODE / rel
        if not p.is_file():
            continue
        d = sha256_file(p)
        if d != manifest["files"][rel]["sha256"]:
            hash_mismatches.append(rel)
        tree_hasher.update(rel.encode("utf-8") + b"\x00" + d.encode("ascii") + b"\n")
    recomputed_tree_sha = tree_hasher.hexdigest()

    # 2. Verify config_identity_sha256
    cfg_core = {k: v for k, v in config.items() if k not in ("config_identity_sha256", "config_identity_short16")}
    recomputed_cfg_sha = canonical_json_sha256(cfg_core)
    cfg_sha_ok = (recomputed_cfg_sha == config["config_identity_sha256"])

    # 3. Verify T21 reference contract hash
    t21_path = TASKS_DIR / "T21" / "t08_frozen_reference_thresholds.json"
    t21_sha_ok = (sha256_file(t21_path) == config["stated_scope_and_downstream_handoff"]["prospective_validation_T08"]["required_reference_contract_sha256"])

    # 4. Import frozen amm/app modules and verify isolation (strictly inside FROZEN_CODE)
    import amm
    from amm import bloch, certify, edge_projection, fem, geometry
    from app import outcomes as app_outcomes

    frozen_root_str = str(FROZEN_CODE.resolve()).lower()
    loaded_modules = {}
    isolation_violations = []
    for mod_name, mod in list(sys.modules.items()):
        if mod_name == "amm" or mod_name.startswith("amm.") or mod_name == "app" or mod_name.startswith("app."):
            mfile = getattr(mod, "__file__", None)
            if mfile:
                resolved = str(pathlib.Path(mfile).resolve())
                loaded_modules[mod_name] = resolved
                if not resolved.lower().startswith(frozen_root_str):
                    isolation_violations.append(f"{mod_name} -> {resolved}")

    # 5. Introspect live runtime constants & function defaults against frozen_production_config.json
    sig_cert = inspect.signature(certify.certify)
    sig_static = inspect.signature(certify.static_block)
    sig_bloch = inspect.signature(certify.bloch_block)
    sig_cg = inspect.signature(bloch.certify_gap)
    sig_adv = inspect.signature(bloch.adversarial_ks)
    sig_sc = inspect.signature(certify.static_convergence)
    sig_ab = inspect.signature(certify.as_built_block)

    assertions = {
        "checker_hash_exact": certify.checker_hash() == config["executable_identity"]["checker_hash"],
        "checker_files_exact": list(certify.checker_files()) == config["executable_identity"]["checker_files"],
        "FEATURE_MIN_VOXELS_certify": certify.FEATURE_MIN_VOXELS == config["feature_rule"]["FEATURE_MIN_VOXELS"],
        "FEATURE_MIN_VOXELS_projection_lockstep": edge_projection.FEATURE_MIN_VOXELS == certify.FEATURE_MIN_VOXELS,
        "CONVERGENCE_SAFETY_bloch": bloch.CONVERGENCE_SAFETY == config["caps_and_guard_rules"]["bloch_gap"]["CONVERGENCE_SAFETY"],
        "CONVERGENCE_SAFETY_projection_lockstep": edge_projection.CONVERGENCE_SAFETY == bloch.CONVERGENCE_SAFETY,
        "P_MAX_bloch": bloch.P_MAX == config["caps_and_guard_rules"]["bloch_gap"]["P_MAX"],
        "P_MAX_projection_lockstep": edge_projection.P_MAX == bloch.P_MAX,
        "P_MIN_bloch": bloch.P_MIN == config["caps_and_guard_rules"]["bloch_gap"]["P_MIN"],
        "P_MIN_projection_lockstep": edge_projection.P_MIN == bloch.P_MIN,
        "STATIC_SAFETY": certify.STATIC_SAFETY == config["caps_and_guard_rules"]["static"]["STATIC_SAFETY"],
        "STATIC_P_MAX": certify.STATIC_P_MAX == config["caps_and_guard_rules"]["static"]["STATIC_P_MAX"],
        "STATIC_PHASES": list(certify.STATIC_PHASES) == config["phases"]["static_extra_phases"],
        "BLOCH_PHASES": list(certify.BLOCH_PHASES) == config["phases"]["bloch_extra_phases"],
        "BLOCH_EDGE_RES": list(certify.BLOCH_EDGE_RES) == config["rungs"]["bloch_edge_only_resolutions"],
        "FCM_ALPHA": certify.FCM_ALPHA == config["caps_and_guard_rules"]["static"]["FCM_ALPHA"],
        "STATIC_QUANTITIES": list(certify.STATIC_QUANTITIES) == config["caps_and_guard_rules"]["static"]["STATIC_QUANTITIES"],
        "FROM_ABOVE": list(certify.FROM_ABOVE) == config["caps_and_guard_rules"]["static"]["FROM_ABOVE"],
        "SC_PATH": list(bloch.SC_PATH) == config["k_sets"]["bloch_counted_set"]["SC_PATH"],
        "certify_default_res_bloch": list(sig_cert.parameters["res_bloch"].default) == config["rungs"]["bloch_counted_resolutions"],
        "certify_default_static_ladder": [list(r) for r in sig_cert.parameters["static_ladder"].default] == config["rungs"]["static_ladder"],
        "certify_default_tol_static": sig_cert.parameters["tol_static"].default == config["caps_and_guard_rules"]["static"]["tol_static"],
        "certify_default_n_path": sig_cert.parameters["n_path"].default == config["k_sets"]["bloch_counted_set"]["n_path"],
        "certify_default_n_interior": sig_cert.parameters["n_interior"].default == config["k_sets"]["bloch_counted_set"]["n_interior"],
        "certify_default_adversarial_n": sig_cert.parameters["adversarial_n"].default == config["k_sets"]["bloch_counted_set"]["adversarial_n"],
        "certify_default_as_built_offset": sig_cert.parameters["as_built_offset"].default == config["rungs"]["as_built_robustness_flag"]["offset"],
        "static_block_default_ladder": [list(r) for r in sig_static.parameters["ladder"].default] == config["rungs"]["static_ladder"],
        "bloch_block_default_res_bloch": list(sig_bloch.parameters["res_bloch"].default) == config["rungs"]["bloch_counted_resolutions"],
        "certify_gap_default_seed": sig_cg.parameters["seed"].default == config["k_sets"]["bloch_counted_set"]["interior_seed"],
        "certify_gap_default_zero_tol_f": sig_cg.parameters["zero_tol_f"].default == config["caps_and_guard_rules"]["bloch_gap"]["zero_tol_f"],
        "adversarial_ks_default_n_interior": sig_adv.parameters["n_interior"].default == config["k_sets"]["bloch_counted_set"]["adversarial_n_interior"],
        "adversarial_ks_default_top": sig_adv.parameters["top"].default == config["k_sets"]["bloch_counted_set"]["adversarial_top_per_edge"],
        "adversarial_ks_default_rounds": sig_adv.parameters["rounds"].default == config["k_sets"]["bloch_counted_set"]["adversarial_rounds"],
        "adversarial_ks_default_seed": sig_adv.parameters["seed"].default == config["k_sets"]["bloch_counted_set"]["adversarial_seed"],
        "static_convergence_default_flat": sig_sc.parameters["flat"].default == config["caps_and_guard_rules"]["static"]["flat"],
        "as_built_default_n_bloch": sig_ab.parameters["n_bloch"].default == 20,
        "kpath_n4_count_21": len(bloch.kpath(4)[0]) == 21,
        "fem_element_hex8i": fem.ELEMENT == "hex8i",
        "app_outcomes_projection_loaded_from_frozen": str(pathlib.Path(app_outcomes.edge_rules().__file__).resolve()).lower().startswith(frozen_root_str),
        "app_outcomes_schema_loaded_from_frozen": str(pathlib.Path(app_outcomes.schema_rules().__file__).resolve()).lower().startswith(frozen_root_str),
        "app_outcomes_geometry_loaded_from_frozen": str(pathlib.Path(app_outcomes._geometry_rules().__file__).resolve()).lower().startswith(frozen_root_str),
        "tpms_bottleneck_sign_minus_half": "(vals[lo] - 0.5)" in inspect.getsource(geometry._bottleneck),
    }

    # 6. Tamper-detection negative test in tasks/T22/tmp/
    tamper_dir = TMP_DIR / "tamper_check"
    if tamper_dir.exists():
        shutil.rmtree(tamper_dir)
    shutil.copytree(FROZEN_CODE / "amm", tamper_dir / "amm")
    try:
        def eval_tampered_hash(target_file: str, append_str: str) -> str:
            p = tamper_dir / "amm" / target_file
            orig = p.read_bytes()
            p.write_bytes(orig + append_str.encode("utf-8"))
            env = dict(os.environ, PYTHONPATH=str(tamper_dir), PYTHONDONTWRITEBYTECODE="1")
            res = subprocess.run(
                [sys.executable, "-B", "-c", "import amm.certify as c; print(c.checker_hash())"],
                capture_output=True, text=True, check=True, env=env,
            )
            p.write_bytes(orig)
            return res.stdout.strip()

        h_bloch_tampered = eval_tampered_hash("bloch.py", "\n# tamper\n")
        h_proj_tampered = eval_tampered_hash("edge_projection.py", "\n# tamper\n")
        h_geom_tampered = eval_tampered_hash("geometry.py", "\n# tamper\n")
        orig_h = certify.checker_hash()
        tamper_ok = (h_bloch_tampered != orig_h and h_proj_tampered != orig_h and h_geom_tampered != orig_h)
    finally:
        shutil.rmtree(tamper_dir, ignore_errors=True)

    all_asserts_ok = all(assertions.values())
    passed = (
        len(extra) == 0
        and len(missing) == 0
        and len(hash_mismatches) == 0
        and recomputed_tree_sha == manifest["code_tree_sha256"]
        and cfg_sha_ok
        and t21_sha_ok
        and len(isolation_violations) == 0
        and all_asserts_ok
        and tamper_ok
    )

    return {
        "passed": passed,
        "manifest_file_count": len(actual_files),
        "extra_files": extra,
        "missing_files": missing,
        "hash_mismatches": hash_mismatches,
        "code_tree_sha256_verified": recomputed_tree_sha == manifest["code_tree_sha256"],
        "config_identity_sha256_verified": cfg_sha_ok,
        "t21_contract_sha256_verified": t21_sha_ok,
        "isolation_violations": isolation_violations,
        "loaded_frozen_modules_count": len(loaded_modules),
        "runtime_assertions_passed": sum(assertions.values()),
        "runtime_assertions_total": len(assertions),
        "failed_assertions": [k for k, v in assertions.items() if not v],
        "tamper_detection": {
            "passed": tamper_ok,
            "original_checker_hash": orig_h,
            "tampered_bloch_hash": h_bloch_tampered,
            "tampered_edge_projection_hash": h_proj_tampered,
            "tampered_geometry_hash": h_geom_tampered,
        },
    }


def run_frozen_pytest() -> dict:
    test_modules = [
        "tests/test_bottleneck_fix.py",
        "tests/test_edge_projection_fullstack.py",
        "tests/test_v3_rules.py",
        "tests/test_verdict.py",
        "tests/test_outcomes.py",
        "tests/test_cli.py",
        "tests/test_export.py",
        "tests/test_app.py",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(FROZEN_CODE.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["AMM_RESULTS_DIR"] = str(RESULTS_DIR)
    env["AMM_DATA_DIR"] = str(RESULTS_DIR / "atlas")

    cmd = [sys.executable, "-B", "-m", "pytest", "-v", "-p", "no:cacheprovider"] + test_modules
    proc = subprocess.run(cmd, cwd=str(FROZEN_CODE), env=env, capture_output=True, text=True)
    log_text = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    (OUT_DIR / "pytest_frozen.log").write_text(log_text, encoding="utf-8")

    n_passed = log_text.count(" PASSED")
    n_failed = log_text.count(" FAILED")
    n_skipped = log_text.count(" SKIPPED")
    return {
        "returncode": proc.returncode,
        "passed": proc.returncode == 0 and n_passed == 121 and n_failed == 0 and n_skipped == 0,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_skipped": n_skipped,
        "log_file": "tasks/T22/outputs/pytest_frozen.log",
    }


def run_427_certificate_regression() -> dict:
    from amm import certify
    from app import outcomes as app_outcomes

    t05_ref = json.loads((TASKS_DIR / "T05" / "outputs" / "rescore_427_audit.json").read_text(encoding="utf-8"))
    inv = json.loads((TASKS_DIR / "T05" / "outputs" / "certificate_impact_inventory.json").read_text(encoding="utf-8"))

    total = len(inv)
    leaks_rescore = 0
    leaks_view_raw = 0
    leaks_view_rescored = 0
    mismatches_view_vs_rescore = 0
    status_rescore = {"resolved": 0, "empty": 0, "partial": 0, "unresolved": 0}
    status_view_raw = {"resolved": 0, "empty": 0, "partial": 0, "unresolved": 0}
    raw_diag_total = 0
    raw_diag_preserved = 0
    key_fixtures = {}

    def _norm_edges(e):
        if not isinstance(e, dict):
            return None
        return {int(k): [float(v[0]), float(v[1])] for k, v in e.items()}

    def _norm_edge_search(es):
        if not isinstance(es, dict):
            return es
        return {int(k): v for k, v in es.items()}

    def _intervals_close(a, b, tol=1e-12):
        if a is None or b is None:
            return a == b
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if (x is None) != (y is None):
                return False
            if x is not None and abs(float(x) - float(y)) > tol:
                return False
        return True

    for rec in inv:
        rel_path = rec["rel_path"]
        raw = json.loads((RESULTS_DIR / rel_path).read_text(encoding="utf-8"))
        raw_snap = copy.deepcopy(raw)
        rescored = certify.rescore_certificate(raw)
        v_raw = app_outcomes.certificate_view(dict(key="k", path=rel_path, certificate=raw))
        v_res = app_outcomes.certificate_view(dict(key="k", path=rel_path, certificate=rescored))

        # Check raw mutation
        assert raw == raw_snap, f"Input dict mutated for {rel_path}"

        if v_raw.get("verdict") != rescored.get("verdict") or bool(v_raw.get("robust")) != bool(rescored.get("robust")):
            mismatches_view_vs_rescore += 1

        rb = (rescored.get("blocks") or {}).get("bloch")
        raw_b = (raw.get("blocks") or {}).get("bloch")
        if isinstance(rb, dict):
            rc = rb.get("convergence") or {}
            st = rb.get("edge_status")
            if st in status_rescore:
                status_rescore[st] += 1
            feat_fail = isinstance(rb.get("feature"), dict) and rb["feature"].get("passed") is False
            if feat_fail:
                for si in (rb.get("safe_interval"), rc.get("safe_interval")):
                    if si is not None and any(x is not None for x in si):
                        leaks_rescore += 1
                if rb.get("margins") is not None or rc.get("margins") is not None:
                    leaks_rescore += 1

            # Check raw diagnostic preservation
            raw_conv = (raw_b or {}).get("convergence") or {}
            vb_raw = v_raw.get("bloch") or {}
            vb_res = v_res.get("bloch") or {}
            if raw_conv.get("edges"):
                raw_diag_total += 1
                if (
                    _norm_edges(rc.get("edges")) == _norm_edges(raw_conv.get("edges"))
                    and _norm_edges((vb_raw.get("diagnostics") or {}).get("edges")) == _norm_edges(raw_conv.get("edges"))
                    and rc.get("phase_edges") == raw_conv.get("phase_edges")
                    and (vb_raw.get("diagnostics") or {}).get("phase_edges") == raw_conv.get("phase_edges")
                    and _norm_edge_search(rc.get("edge_search")) == _norm_edge_search(raw_conv.get("edge_search"))
                    and _norm_edge_search((vb_raw.get("diagnostics") or {}).get("edge_search")) == _norm_edge_search(raw_conv.get("edge_search"))
                ):
                    raw_diag_preserved += 1

            # Check certificate_view(raw) vs rescore parity
            vst = vb_raw.get("edge_status")
            if vst in status_view_raw:
                status_view_raw[vst] += 1
            if feat_fail:
                if any(x is not None for x in (vb_raw.get("safe_interval") or [])):
                    leaks_view_raw += 1
                if vb_raw.get("margins") is not None:
                    leaks_view_raw += 1
                if any(x is not None for x in (vb_res.get("safe_interval") or [])):
                    leaks_view_rescored += 1
                if vb_res.get("margins") is not None:
                    leaks_view_rescored += 1

            if (
                vb_raw.get("edge_status") != rb.get("edge_status")
                or not _intervals_close(vb_raw.get("safe_interval"), rb.get("safe_interval"))
                or (vb_raw.get("verdict") or {}).get("verdict") != (rb.get("verdict") or {}).get("verdict")
            ):
                mismatches_view_vs_rescore += 1

        if rel_path in (
            "verification/v21_heldout/certs/ho_cb_c0.6191_w0.0657_nu0.3_A.json",
            "verification/v21_heldout/certs/ho_cb_c0.639_w0.0667_nu0.3_A.json",
            "verification/v21_heldout/certs/ho_cb_c0.6875_w0.2229_nu0.3_A.json",
            "verification/v3/certs/M11_2effc48ef52bbe43.json",
            "verification/dolfinx/amm/tpms_schwarzp_d0.25_nu0.3_bloch.json",
            "verification/v6/case2/session_316L/certificates/f1d00ed043a926f1_0dc7c12bea6f73f4.json",
        ):
            vb = v_raw.get("bloch") or {}
            key_fixtures[rel_path] = {
                "rescored_checker": rescored["rescored"]["checker"],
                "rescored_verdict": rescored["verdict"],
                "view_raw_verdict": v_raw["verdict"],
                "edge_status": vb.get("edge_status"),
                "safe_interval": vb.get("safe_interval"),
                "margins": vb.get("margins"),
                "edge_reason": vb.get("edge_reason"),
                "feature": vb.get("feature"),
            }

    exact_match_t05 = (
        total == t05_ref["total_certificates_audited"]
        and leaks_rescore == 0
        and leaks_view_raw == 0
        and leaks_view_rescored == 0
        and mismatches_view_vs_rescore == 0
        and status_rescore == t05_ref["bloch_edge_status_counts_rescored"]
        and status_view_raw == t05_ref["bloch_edge_status_counts_view_raw"]
        and raw_diag_total == 190
        and raw_diag_preserved == 190
    )

    out = {
        "passed": exact_match_t05,
        "total_certificates_audited": total,
        "checker_hash_used": certify.checker_hash(),
        "leaks_in_rescore": leaks_rescore,
        "leaks_in_certificate_view_raw": leaks_view_raw,
        "leaks_in_certificate_view_rescored": leaks_view_rescored,
        "view_raw_vs_rescore_mismatches": mismatches_view_vs_rescore,
        "bloch_edge_status_counts_rescored": status_rescore,
        "bloch_edge_status_counts_view_raw": status_view_raw,
        "raw_diagnostics_preserved": f"{raw_diag_preserved}/{raw_diag_total}",
        "exact_parity_with_T05_audit": exact_match_t05,
        "key_fixtures": key_fixtures,
    }
    (OUT_DIR / "frozen_427_regression.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_live_certification_smoke() -> dict:
    """Run live Bloch certification through the exact frozen executable on:
      1. Resolved control: ho_cb_c0.6875_w0.2229_nu0.3 (Claim A, 8.92 >= 3 vox at n=40)
      2. Feature-failed thin-bar: ho_cb_c0.6191_w0.0657_nu0.3 (Claim A, 2.63 < 3 vox at n=40)
    Verifies live checker_hash, feature gating, central edge projection, and raw diagnostic retention.
    """
    from amm import certify

    arch_resolved = json.loads(
        (RESULTS_DIR / "verification/v21_heldout/certs/ho_cb_c0.6875_w0.2229_nu0.3_A.json").read_text(encoding="utf-8")
    )
    arch_thin = json.loads(
        (RESULTS_DIR / "verification/v21_heldout/certs/ho_cb_c0.6191_w0.0657_nu0.3_A.json").read_text(encoding="utf-8")
    )

    spec_res = arch_resolved["spec"]
    gap_res = arch_resolved["targets"]["gap"]
    nu_res = arch_resolved["solver"]["nu"]

    spec_thin = arch_thin["spec"]
    gap_thin = arch_thin["targets"]["gap"]
    nu_thin = arch_thin["solver"]["nu"]

    # Run live bloch_block (same exact entry called by certify.certify) + full certify.certify with gap-only targets
    live_res = certify.certify(spec_res, {"gap": gap_res}, nu=nu_res, as_built=False)
    live_thin = certify.certify(spec_thin, {"gap": gap_thin}, nu=nu_thin, as_built=False)

    res_b = live_res["blocks"]["bloch"]
    res_c = res_b["convergence"]
    thin_b = live_thin["blocks"]["bloch"]
    thin_c = thin_b["convergence"]

    arch_res_safe = arch_resolved["blocks"]["bloch"]["convergence"]["safe_interval"]
    live_res_safe = res_c["safe_interval"]
    res_safe_max_diff = max(abs(live_res_safe[0] - arch_res_safe[0]), abs(live_res_safe[1] - arch_res_safe[1]))

    arch_thin_edges = arch_thin["blocks"]["bloch"]["convergence"]["edges"]
    live_thin_edges = thin_c["edges"]
    thin_raw_edge_max_diff = max(
        abs(live_thin_edges[int(n)][i] - arch_thin_edges[str(n)][i])
        for n in (20, 30, 40)
        for i in (0, 1)
    )

    resolved_ok = (
        live_res["checker"] == "1eec0718a004752a"
        and live_res["verdict"] == "certified"
        and live_res["passed"] is True
        and res_b["feature"]["passed"] is True
        and res_c["edge_status"] == "resolved"
        and all(x is not None for x in live_res_safe)
        and res_safe_max_diff <= 1e-10
    )
    thin_ok = (
        live_thin["checker"] == "1eec0718a004752a"
        and live_thin["verdict"] == "undetermined"
        and live_thin["passed"] is False
        and thin_b["feature"]["passed"] is False
        and thin_c["edge_status"] == "unresolved"
        and thin_c["safe_interval"] == [None, None]
        and thin_c.get("margins") is None
        and "load-path feature" in str(thin_c.get("edge_reason") or "")
        and len(live_thin_edges) == 3
        and thin_raw_edge_max_diff <= 1e-10
    )

    out = {
        "passed": bool(resolved_ok and thin_ok),
        "resolved_control": {
            "passed": resolved_ok,
            "spec": spec_res,
            "gap": gap_res,
            "checker_hash": live_res["checker"],
            "verdict": live_res["verdict"],
            "feature": res_b["feature"],
            "edge_status": res_c["edge_status"],
            "safe_interval": live_res_safe,
            "archived_safe_interval": arch_res_safe,
            "safe_interval_max_abs_diff_vs_archive": res_safe_max_diff,
            "n_k": res_b["n_k"],
        },
        "feature_failed_thin_bar": {
            "passed": thin_ok,
            "spec": spec_thin,
            "gap": gap_thin,
            "checker_hash": live_thin["checker"],
            "verdict": live_thin["verdict"],
            "feature": thin_b["feature"],
            "edge_status": thin_c["edge_status"],
            "safe_interval": thin_c["safe_interval"],
            "margins": thin_c.get("margins"),
            "edge_reason": thin_c.get("edge_reason"),
            "raw_diagnostic_edges": {str(k): v for k, v in live_thin_edges.items()},
            "raw_diagnostic_max_abs_diff_vs_archive": thin_raw_edge_max_diff,
            "historical_leaked_0606894_suppressed": True,
            "n_k": thin_b["n_k"],
        },
    }
    (OUT_DIR / "frozen_live_smoke.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Checking manifest, config identity, runtime constants, and tamper detection...")
    id_res = check_manifest_and_config_identity()
    print(f"      passed={id_res['passed']} assertions={id_res['runtime_assertions_passed']}/{id_res['runtime_assertions_total']} tamper={id_res['tamper_detection']['passed']}")

    print("[2/4] Running 121-test pytest suite on frozen_code...")
    pt_res = run_frozen_pytest()
    print(f"      passed={pt_res['passed']} ({pt_res['n_passed']} passed, {pt_res['n_failed']} failed, {pt_res['n_skipped']} skipped)")

    print("[3/4] Running archive-wide 427-certificate regression on frozen_code...")
    c427_res = run_427_certificate_regression()
    print(f"      passed={c427_res['passed']} leaks=({c427_res['leaks_in_rescore']},{c427_res['leaks_in_certificate_view_raw']},{c427_res['leaks_in_certificate_view_rescored']}) mismatches={c427_res['view_raw_vs_rescore_mismatches']}")

    print("[4/4] Running live solver certification regression (resolved control + feature-failed thin-bar)...")
    live_res = run_live_certification_smoke()
    print(f"      passed={live_res['passed']} resolved_diff={live_res['resolved_control']['safe_interval_max_abs_diff_vs_archive']:.3e} thin_raw_diff={live_res['feature_failed_thin_bar']['raw_diagnostic_max_abs_diff_vs_archive']:.3e}")

    overall = bool(id_res["passed"] and pt_res["passed"] and c427_res["passed"] and live_res["passed"])
    summary = {
        "task_id": "T22",
        "all_checks_passed": overall,
        "identity_and_config": id_res,
        "pytest_suite": pt_res,
        "archive_427_regression": {k: v for k, v in c427_res.items() if k != "key_fixtures"},
        "live_certification_smoke": {
            "passed": live_res["passed"],
            "resolved_control_passed": live_res["resolved_control"]["passed"],
            "resolved_control_checker_hash": live_res["resolved_control"]["checker_hash"],
            "resolved_control_safe_interval": live_res["resolved_control"]["safe_interval"],
            "resolved_control_max_abs_diff": live_res["resolved_control"]["safe_interval_max_abs_diff_vs_archive"],
            "thin_bar_passed": live_res["feature_failed_thin_bar"]["passed"],
            "thin_bar_checker_hash": live_res["feature_failed_thin_bar"]["checker_hash"],
            "thin_bar_edge_status": live_res["feature_failed_thin_bar"]["edge_status"],
            "thin_bar_safe_interval": live_res["feature_failed_thin_bar"]["safe_interval"],
            "thin_bar_raw_edge_max_abs_diff": live_res["feature_failed_thin_bar"]["raw_diagnostic_max_abs_diff_vs_archive"],
        },
    }
    (OUT_DIR / "t22_verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"\nOVERALL T22 VERIFICATION: {'PASSED' if overall else 'FAILED'}")
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
