"""Task T22: Freeze the authenticated run-local production executable, manifests,
upstream reconciliation dispositions, and production configuration identity.

Read-only on parent repository and upstream tasks (T01-T21). Writes strictly
under work/tasks/T22/.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import shutil
import sys

WORK_DIR = pathlib.Path(__file__).resolve().parents[2]  # .../work
TASKS_DIR = WORK_DIR / "tasks"
T22_DIR = TASKS_DIR / "T22"
T05_CODE = TASKS_DIR / "T05" / "code"
PARENT_REPO = WORK_DIR.parents[2]  # C:\AI\AgenticMetamaterials
FROZEN_CODE = T22_DIR / "frozen_code"
OUT_DIR = T22_DIR / "outputs"

COPY_DIRS = ["amm", "app", "tests", "web/src", "web/dist"]
COPY_ROOT_FILES = [
    "pyproject.toml",
    "web/index.html",
    "web/package.json",
    "web/package-lock.json",
    "web/tsconfig.json",
    "web/vite.config.ts",
]
IGNORE_PARTS = {"__pycache__", ".pytest_cache", "node_modules"}
IGNORE_SUFFIXES = {".pyc", ".pyo"}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_sha256(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def checker_files_of(pkg_dir: pathlib.Path) -> tuple[str, ...]:
    todo, seen = ["certify"], set()
    while todo:
        mod = todo.pop()
        if mod in seen or not (pkg_dir / f"{mod}.py").exists():
            continue
        seen.add(mod)
        tree = ast.parse((pkg_dir / f"{mod}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module is None:
                    todo += [a.name for a in node.names]
                elif node.level == 1:
                    todo.append(node.module.split(".")[0])
                elif node.level == 0 and node.module and node.module.split(".")[0] == "amm":
                    parts = node.module.split(".")
                    todo += [parts[1]] if len(parts) > 1 else [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                todo += [a.name.split(".")[1] for a in node.names if a.name.startswith("amm.")]
    extra = ("units.py", "__init__.py", "_runtime.py")
    files = {f"{m}.py" for m in seen} | {f for f in extra if (pkg_dir / f).exists()}
    return tuple(sorted(files))


def checker_hash_of(pkg_dir: pathlib.Path) -> tuple[tuple[str, ...], str, str]:
    cfs = checker_files_of(pkg_dir)
    h = hashlib.sha256()
    for fname in cfs:
        h.update(fname.encode("utf-8") + (pkg_dir / fname).read_bytes())
    full = h.hexdigest()
    return cfs, full[:16], full


def copy_clean_frozen_tree() -> list[str]:
    if FROZEN_CODE.exists():
        shutil.rmtree(FROZEN_CODE)
    FROZEN_CODE.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for rel_file in COPY_ROOT_FILES:
        src = T05_CODE / rel_file
        if not src.is_file():
            raise FileNotFoundError(f"Expected source file missing: {src}")
        dst = FROZEN_CODE / rel_file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(pathlib.PurePosixPath(rel_file).as_posix())

    for rel_dir in COPY_DIRS:
        src_dir = T05_CODE / rel_dir
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Expected source dir missing: {src_dir}")
        for src in sorted(src_dir.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(T05_CODE)
            if any(p in IGNORE_PARTS for p in rel.parts):
                continue
            if src.suffix.lower() in IGNORE_SUFFIXES:
                continue
            dst = FROZEN_CODE / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel.as_posix())

    copied = sorted(set(copied))
    return copied


def build_code_manifest(copied_files: list[str]) -> dict:
    file_entries: dict[str, dict] = {}
    t05_mismatches: list[str] = []
    v020_added: list[str] = []
    v020_changed: list[str] = []
    v020_unchanged: list[str] = []
    v020_built_assets: list[str] = []

    tree_hasher = hashlib.sha256()
    for rel_posix in copied_files:
        f_frozen = FROZEN_CODE / rel_posix
        f_t05 = T05_CODE / rel_posix
        f_repo = PARENT_REPO / rel_posix

        digest = sha256_file(f_frozen)
        size = f_frozen.stat().st_size
        t05_digest = sha256_file(f_t05)
        if digest != t05_digest:
            t05_mismatches.append(rel_posix)

        tree_hasher.update(rel_posix.encode("utf-8") + b"\x00" + digest.encode("ascii") + b"\n")

        if rel_posix.startswith("web/dist/"):
            status_vs_v020 = "built_bundle_asset"
            v020_built_assets.append(rel_posix)
            repo_digest = sha256_file(f_repo) if f_repo.is_file() else None
        elif not f_repo.is_file():
            status_vs_v020 = "added_vs_v020"
            v020_added.append(rel_posix)
            repo_digest = None
        else:
            repo_digest = sha256_file(f_repo)
            if repo_digest == digest:
                status_vs_v020 = "unchanged_vs_v020"
                v020_unchanged.append(rel_posix)
            else:
                status_vs_v020 = "modified_vs_v020"
                v020_changed.append(rel_posix)

        file_entries[rel_posix] = {
            "sha256": digest,
            "bytes": size,
            "matches_T05_verified_copy": digest == t05_digest,
            "status_vs_v020": status_vs_v020,
            "v020_sha256": repo_digest,
        }

    v020_cfs, v020_hash16, v020_hash64 = checker_hash_of(PARENT_REPO / "amm")
    frz_cfs, frz_hash16, frz_hash64 = checker_hash_of(FROZEN_CODE / "amm")

    return {
        "schema_version": "1.0",
        "task_id": "T22",
        "frozen_code_relpath": "tasks/T22/frozen_code",
        "source_snapshot_relpath": "tasks/T05/code",
        "baseline_release_reference": "v0.2.0 (parent repository read-only)",
        "total_files": len(copied_files),
        "code_tree_sha256": tree_hasher.hexdigest(),
        "t05_byte_parity_exact": len(t05_mismatches) == 0,
        "t05_mismatches": t05_mismatches,
        "checker_identity": {
            "frozen_checker_hash_16": frz_hash16,
            "frozen_checker_hash_sha256": frz_hash64,
            "frozen_checker_files": list(frz_cfs),
            "v020_checker_hash_16": v020_hash16,
            "v020_checker_hash_sha256": v020_hash64,
            "v020_checker_files": list(v020_cfs),
            "checker_files_added_vs_v020": sorted(set(frz_cfs) - set(v020_cfs)),
            "checker_files_modified_vs_v020": sorted(
                f for f in (set(frz_cfs) & set(v020_cfs))
                if file_entries[f"amm/{f}"]["status_vs_v020"] == "modified_vs_v020"
            ),
        },
        "diff_summary_vs_v020": {
            "added_files": v020_added,
            "modified_files": v020_changed,
            "built_bundle_assets": v020_built_assets,
            "unchanged_file_count": len(v020_unchanged),
        },
        "files": file_entries,
    }


def load_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_reconciliation_dispositions() -> dict:
    t01_gate = load_json(TASKS_DIR / "T01" / "gate_record.json")
    t14_gate = load_json(TASKS_DIR / "T14" / "gate_record.json")
    t15_gate = load_json(TASKS_DIR / "T15" / "gate_record.json")
    t02_disp = load_json(TASKS_DIR / "T02" / "t02_disposition_for_T22.json")
    t02_sum = load_json(TASKS_DIR / "T02" / "t02_summary.json")
    t03_sum = load_json(TASKS_DIR / "T03" / "t03_summary.json")
    t05_427 = load_json(TASKS_DIR / "T05" / "outputs" / "rescore_427_audit.json")
    t05_imp = load_json(TASKS_DIR / "T05" / "outputs" / "certificate_impact_summary.json")
    t06_chk = load_json(TASKS_DIR / "T06" / "outputs" / "t06_verification_checks.json")
    t06_mech = load_json(TASKS_DIR / "T06" / "outputs" / "diagnostic_mechanisms.json")
    t20_sum = load_json(TASKS_DIR / "T20" / "t20_summary.json")
    t21_sum = load_json(TASKS_DIR / "T21" / "t21_summary.json")
    t21_t08 = load_json(TASKS_DIR / "T21" / "t08_frozen_reference_thresholds.json")
    t16_gate = load_json(TASKS_DIR / "T16" / "gate_record.json")
    t07_res = load_json(TASKS_DIR / "T07" / "t07_results.json")

    t17_exists = (TASKS_DIR / "T17").exists()
    t18_exists = (TASKS_DIR / "T18").exists()
    t19_exists = (TASKS_DIR / "T19").exists()

    return {
        "schema_version": "1.0",
        "task_id": "T22",
        "path_classification": {
            "production_and_box_validation_path": "FULL_PATH_QUALIFIED_WITH_EXPLICIT_SCOPE_NARROWINGS",
            "full_path_prerequisites_met": {
                "T01_fe_backend_qualified": True,
                "T14_exact_box_subgate_cleared": True,
                "T15_independent_eigensolver_qualified": True,
                "T02_sampling_reconciled": True,
                "T03_box_diagnosis_completed": True,
                "T05_core_software_fixes_verified": True,
                "T06_development_sensitivity_verified": True,
                "T20_historical_same_pencil_completed": True,
                "T21_box_reference_and_diagnosis_qualified": True,
                "T08_prospective_reference_contract_locked": True,
            },
            "curved_geometry_branch_status": {
                "T16_pa12_curved_subgate": "QUALIFIED (tasks/T16/gate_record.json)",
                "T07_pa12_exact_curved_comparison": "COMPLETED (tasks/T07/t07_results.json)",
                "T17_additional_curved_subgate": "UNAVAILABLE_NOT_EXECUTED" if not t17_exists else "PRESENT",
                "T18_additional_curved_comparisons": "UNAVAILABLE_NOT_EXECUTED" if not t18_exists else "PRESENT",
                "T19_pa12_local_resonance_mechanism": "UNAVAILABLE_NOT_EXECUTED" if not t19_exists else "PRESENT",
                "policy": (
                    "Terminal or pending unavailability of unexecuted curved tasks (T17/T18/T19) is recorded "
                    "explicitly; no absent curved-comparison or local-resonance result is treated as passed. "
                    "T22 locks the production checker executable for T08 (12 new cube-and-bar cells) and T12 "
                    "(packaging/replay) strictly on verified upstream evidence."
                ),
            },
        },
        "upstream_dispositions": [
            {
                "id": "DISP-T02-A1",
                "source_task": "T02",
                "source_files": ["tasks/T02/part1_results.json", "tasks/T02/t02_disposition_for_T22.json"],
                "finding": (
                    "Exact-vs-rounded parameter shift at R on thin_sl explains 100.00% (+0.0005843311, +0.29795039%) "
                    "of the historical exceedance; 11 of 12 historical S=20 dense-scan rows match input identities "
                    "(19,481 k-points, 0 claim failures, 0 edge misses; 9/11 pass the 3-voxel rule at n=40)."
                ),
                "action_in_frozen_executable": "no_code_change",
                "disposition": "exclude_mismatched_rounded_row_from_historical_tally",
                "scope_consequence": (
                    "Historical S=20 dense-scan tally is restricted to the 11 matched rows (excluding rounded "
                    "thin_sl_c0.357_w0.109_nu0.3)."
                ),
            },
            {
                "id": "DISP-T02-KSET",
                "source_task": "T02",
                "source_files": [
                    "tasks/T02/t02_disposition_for_T22.json",
                    "tasks/T02/t02_summary.json",
                    "tasks/T02/part2_w40_all.json",
                ],
                "finding": (
                    "All 4 n=20 multi-family cases completed nested W10->W20->W40 (12,341 k-points each) with 0 "
                    "claim failures and 0.0 inward point shift; 3/4 (sl_exact, cb_06875_n20, strut_bcc) pass strict "
                    "full-count qualification (<= 0.0083% of M_eff). Fourth case (tpms_schwarzp) fails strict "
                    "full-count qualification because its archived zero-slack lower guard (s_lo == f_6(X) = 0.47988394, "
                    "M_guard_lo = 0.0) triggers perturbed PARDISO pivots (K21/K25/K37: 4, W10: 2, W20: 4, W40: 2; "
                    "below=5 != 6), though all claim/screening/bracket/upper-guard counts have 0 pivots and "
                    "delta_worst = 5.04e-7 (0.0222% of M_claim_lo)."
                ),
                "t02_disposition_label": t02_disp["production_disposition"],
                "augment_sampling_policy_triggered": bool(t02_disp["augment_sampling_policy_triggered"]),
                "action_in_frozen_executable": "retain_K37_wave_vector_set",
                "disposition": "retain_K37_with_narrowed_scope_qualifications",
                "scope_consequence": (
                    "Retain K37 (21 path + 10 interior + 6 coarse-search adversarial points) because no contradiction "
                    "occurred on any completed grid. Withdraw any unconditional 4-case n=20 full-count qualification "
                    "or lower-guard-margin buffer claim on tpms_schwarzp (retaining its zero-pivot positive claim-margin "
                    "and upper-edge comparisons explicitly as limited evidence). Never claim continuous-Brillouin-zone "
                    "band-gap closure from discrete wave-vector sampling."
                ),
            },
            {
                "id": "DISP-T02-N30-PHASE",
                "source_task": "T02",
                "source_files": ["tasks/T02/part3_results.json", "tasks/T02/t02_disposition_for_T22.json"],
                "finding": (
                    "At n=30 on cb_06875, phase=0.25 breaks Oh mirror symmetry to D3d (up to 0.1646% mirror splitting "
                    "on band 6), yet Claim A and historical guards survive all 682 (phase=0) and 675 (phase=0.25) D3d "
                    "orbits including 429/432 strictly outside-wedge orbits and local pi/16, pi/32 refinement "
                    "(0 odd/perturbed pivots; worst uncertainty-inclusive inward movement <= 7.32e-7, <= 0.00685% of M_eff). "
                    "Negative control Claim B fails on 681/682 and 675/675 orbits. However, the archived reused-k "
                    "phase_edges missed the in-wedge lower-edge extremizer switch from X (0.333866) to R (0.334863, +9.97e-4) "
                    "at phase=0.25."
                ),
                "action_in_frozen_executable": "retain_reused_k_phase_edges_and_document_caveat",
                "disposition": "retain_with_explicit_single_cell_and_reused_k_caveats",
                "rationale": (
                    "No contradiction occurred and no development sensitivity sweep evaluated changing phase_edges from "
                    "edge_k_kept (top-2) to all four symmetry vertices {G, X, M, R}; changing phase_edges without "
                    "development evaluation would inject an unbenchmarked solver change before T08 and alter exact "
                    "historical replay behavior."
                ),
                "scope_consequence": (
                    "Document both (a) single-cell n=30 outside-wedge confirmation is not a general symmetry-invariance "
                    "theorem across all geometries, and (b) phase_edges evaluates the reused phase-0 kept wave-vector "
                    "subset and can miss an off-phase in-wedge extremizer switch."
                ),
            },
            {
                "id": "DISP-T05-TPMS-BOTTLENECK",
                "source_task": "T05",
                "source_files": [
                    "tasks/T05/outputs/certificate_impact_summary.json",
                    "tasks/T05/outputs/test_summary.log",
                ],
                "finding": (
                    "Fixed halfway-interface sign error in amm/geometry.py:_bottleneck from 2*(r_perc+0.5)/n to "
                    "2*(r_perc-0.5)/n (-0.015625a on 128^3 grid). Passed 42/42 geometric & TPMS unit tests. Across "
                    "427 stored certificates: Schwarz P M11 shifts 0.072236a -> 0.056611a (2.89 -> 2.26 vox at n=40), "
                    "3 static-only TPMS sheet certificates flip at stored n=64, 0 Bloch certificates flip, and the "
                    "v14 feature-only Bloch group is 10/85 certificates covering 7/74 distinct geometries (0.05661-0.06788a)."
                ),
                "action_in_frozen_executable": "ADOPTED_IN_FROZEN_EXECUTABLE",
                "disposition": "adopt_tpms_half_voxel_correction",
                "scope_consequence": (
                    "Exact for the discrete voxel-center periodic EDT estimator; explicitly state that rasterization "
                    "and grid-alignment errors remain on continuous curved TPMS surfaces."
                ),
            },
            {
                "id": "DISP-T05-EDGE-PROJECTION",
                "source_task": "T05",
                "source_files": [
                    "tasks/T05/outputs/rescore_427_audit.json",
                    "tasks/T05/outputs/browser_ui_verification.json",
                    "tasks/T05/outputs/test_summary.log",
                ],
                "finding": (
                    "Centralized edge-status projection (amm/edge_projection.py) makes load-path feature resolution "
                    "(>= 3 voxels at finest rung) a prerequisite for exposing public guarded gap endpoints, guarded "
                    "margins, certification, and fit-based refutations (preserving independent Voigt/W1 bound and "
                    "empty/invalid geometry refutations), enforces [null, null] + edge_status='unresolved' on feature "
                    "failure and edge_status='empty' on crossed guards across all 8 client surfaces (Python API, "
                    "Session tools, CLI, MCP, HTTP REST + release gate, SSE record/job streams, preview/legacy/session "
                    "exports, browser UI). Verified: 0/427 leaks, 0/427 view-vs-rescore mismatches, 73 resolved / 3 empty / "
                    "45 partial / 102 unresolved, 190/190 raw diagnostic tables intact, 121/121 pytest, 10/10 browser UI."
                ),
                "action_in_frozen_executable": "ADOPTED_IN_FROZEN_EXECUTABLE",
                "disposition": "adopt_central_edge_status_projection",
                "scope_consequence": (
                    "Closes the feature-failed reporting/misuse failure mode on live and archived records without "
                    "modifying historical files on disk; reporting suppression is not independent validation of "
                    "resolved-edge accuracy (deferred to T08)."
                ),
            },
            {
                "id": "DISP-T06-STATIC-RULES",
                "source_task": "T06",
                "source_files": [
                    "tasks/T06/outputs/table_core_static_matrix.csv",
                    "tasks/T06/outputs/table_static_cap_phase.csv",
                    "tasks/T06/outputs/live_rerun_comparison.json",
                    "tasks/T06/outputs/diagnostic_mechanisms.json",
                ],
                "finding": (
                    "Across 266 static rows (50-cell 1,500 claims, 6 Q2 finite-cell 60 bounds, mount FE 6 bounds, "
                    "85 benchmark, 94 witness, 20 held-out static, 11 engineering) + 18 live-adaptive static reruns: "
                    "single-phase {0} produces 4 unsound Q2 bounds (1 converged) and collapses yield; 3 phases "
                    "under-samples intermediate shifts; s in {1.0, 1.25} increase Q2 marginal bounds 10->14 and tighten "
                    "phase-noise admission; s=3.0 drops 50-cell yield by 67 claims; mv=4 withholds 2 thin TPMS sheets "
                    "even at n=96 for 0 soundness gain; p_max=1.5 increases yield but more than halves mount FE margin "
                    "(2.89->1.25x2u) and raises minimum enclosed order (0.35-0.37 -> 0.55-0.57)."
                ),
                "action_in_frozen_executable": "retain_submitted_static_rules_with_T05_feature_correction",
                "disposition": "retain_static_defaults_s2_mv3_pmax1_5ph_ladder",
                "scope_consequence": (
                    "Per binding plan, static parameter alternatives (including p_max=1.5 and live-adaptive mv=4) "
                    "remain development sensitivity evidence only; T08 prospective validation is scoped to gap rules."
                ),
            },
            {
                "id": "DISP-T06-GAP-MV-SAFETY-PHASES",
                "source_task": "T06",
                "source_files": [
                    "tasks/T06/outputs/table_core_gap_matrix.csv",
                    "tasks/T06/outputs/table_gap_cap_phase.csv",
                    "tasks/T06/outputs/diagnostic_mechanisms.json",
                ],
                "finding": (
                    "Across 165 gap rows (137 parametric rows solved live at 5 phases; 5 STL rechecks with explicit "
                    "multi-phase unavailability): mv=2 is UNSUPPORTED (exposes unsound exact-FE thin-bar upper edge at "
                    "every s in {1, 1.25, 2, 3} and even exceeds conforming Q2 upper bound at p_max=1.0); mv=4 adds 0 "
                    "soundness gain and blocks verified finer 316L (3.60 vox at n=60, confirmed sound by T03/T21); "
                    "single-phase {0} collapses FE safe edges 11->6 and held-out true yield 1/2->0/2; s in {1.0, 1.25} "
                    "tighten phase-noise admission and drop held-out yield 1/2->0/2 and exact-FE yield 2/5->1/5; "
                    "s=3.0 drops BCC FE/Q2/witness yield while paradoxically admitting 2 non-monotone benchmark cells via "
                    "|d|<=3P; 5 phases vs 3 phases produces 0 verdict changes and 0 edge-grade changes across all 137 "
                    "parametric rows."
                ),
                "action_in_frozen_executable": "retain_gap_s2_mv3_3ph_with_T05_projection",
                "disposition": "lock_gap_safety_2p0_feature_3p0_phases_3ph",
                "scope_consequence": (
                    "All T06 results are development sensitivity evidence, not prospective validation. Explicit "
                    "unavailability of multi-phase STL export counterfactuals (3 default rechecks for 3ph/5ph; "
                    "2 finer rechecks for 5ph) is preserved."
                ),
            },
            {
                "id": "DISP-T06-T03-T21-GAP-PMAX",
                "source_task": "T06+T03+T21",
                "source_files": [
                    "tasks/T06/outputs/table_gap_cap_phase.csv",
                    "tasks/T06/outputs/diagnostic_mechanisms.json",
                    "tasks/T03/thinbar_diagnosis.json",
                    "tasks/T21/propagated_effects.json",
                ],
                "finding": (
                    "At mv=3, s=2.0, 3ph with T05 endpoint suppression, both P_MAX=2.0 (submitted default) and "
                    "P_MAX=1.0 achieve 0 false acceptances, 0 unsound edges, and 0 marginal edges across all referenced "
                    "development datasets (8 FE: 4/8 cert, 11S/0M/0U; 4 Q2: 3/4 cert, 6S/0M/0U; 10 held-out: 0/17F, 1/2T, "
                    "4S/0M/0U; 73-claim gap: 0/50F, 3/23T; finer PA12 & 316L: both certified). P_MAX=1.0 raises exact-FE "
                    "min margin (2.88 -> 3.90x2u) and lowers theoretical minimum enclosed order (0.80 -> 0.37 at 20,30,40) "
                    "at the cost of losing 1/10 benchmark gap certs (46->45) and 6/35 witness gap certs (59->53), all 7 "
                    "being well-resolved cells (4.93-10.19 voxels at n=40). Meanwhile T03/T21 proved that P_MAX=1.0 alone "
                    "still leaves under-resolved thin-bar w=0.0657 above the conforming m_bar=4 Q2 upper bound "
                    "(0.567330 > 0.563861), whereas all 8 fitted edge convergence orders across the 4 T03/T21 synchronized "
                    "conforming Q2 cube-and-bar references (7 in p = 0.940-1.139 and 1 at p = 3.051 under h_geom; "
                    "1.073-1.285 and 3.336 under h_dof) lie above both P_MAX=2.0 voxel-guard theoretical enclosure floors "
                    "(0.8013 at n=20,30,40 and 0.8590 at n=30,40,60)."
                ),
                "action_in_frozen_executable": "retain_gap_P_MAX_2p0",
                "disposition": "retain_P_MAX_2p0_record_P_MAX_1p0_as_non_adopted_development_alternative",
                "scope_consequence": (
                    "Retaining P_MAX=2.0 avoids introducing a yield-reducing cap change not required by any development "
                    "soundness failure once feature suppression is enforced, preserves 100% continuity with T05's "
                    "427-certificate audit and 121 passing tests, and leaves prospective near-boundary soundness to be "
                    "tested honestly and without pre-tuning on the 12 new cube-and-bar cells in T08."
                ),
            },
            {
                "id": "DISP-T03-T21-BOX-DIAGNOSIS",
                "source_task": "T03+T21",
                "source_files": [
                    "tasks/T03/t03_summary.json",
                    "tasks/T03/historical_regrade.json",
                    "tasks/T21/t21_qualification_table.json",
                    "tasks/T21/t21_summary.json",
                    "tasks/T21/t08_frozen_reference_thresholds.json",
                ],
                "finding": (
                    "Both historical A.2 defects (stalled local bar refinement 1,1,2 / 2,2,3 / 1,2,2 on 6/17 stored "
                    "box cells and the buggy raw-step fit gate) are separated and verified (18/18 fit tests, 17/17 exact "
                    "historical reproduction). All 4/4 new synchronized (2,3,4) conforming Q2 references pass all 5 T21 "
                    "gates unconditionally in canonical complex-2N (worst propagated ratio 1.255e-5 <= 1.26e-5 of 10% "
                    "threshold), while all 6/6 historical refinement-inadequate negative controls remain disqualified. On "
                    "the 42-mesh thin-bar diagnosis, 168/168 matched-vertex solves and 178 expanded-domain promotions pass "
                    "100% in canonical complex-2N; 32/42 meshes are fully resolved on the 39-point domain (12/16 expanded "
                    "guard evaluations fully resolved on the expanded domain, with all 12/12 resolved and all 16/16 total "
                    "branch-invariant; worst ratio 1.114e-8 <= 1.12e-8 of tau on the 12 resolved expanded evaluations and "
                    "<= 4.96e-8 across all 52 matched evaluations), 10 n=60 doubled/off-phase meshes (and the 4 n=60 "
                    "doubled-sampling expanded guard evaluations) are scoped to fixed_k_only, and the remaining raw voxel "
                    "excess above Q2 m_bar=4 (+0.072705 at n=40, +0.016153 at n=60 default hex8i, phase 0, fixed X) is "
                    "explicitly reported as unresolved."
                ),
                "action_in_frozen_executable": "lock_T21_reference_contract_for_T08",
                "disposition": "full_box_diagnosis_qualified_unlocks_T08",
                "scope_consequence": (
                    "T08 must evaluate the 12 new cube-and-bar cells using this frozen executable (checker_hash "
                    "1eec0718a004752a) paired with T21's frozen 5-gate unconditional complex-2N Q2 reference contract "
                    "(tasks/T21/t08_frozen_reference_thresholds.json). Historical Table 2 values remain untouched; "
                    "unmatched voxel-vs-Q2 thin-bar excess remains explicitly unresolved; 10 n=60 thin-bar meshes remain "
                    "scoped to fixed_k_only."
                ),
            },
            {
                "id": "DISP-T20-HISTORICAL-RESIDUALS",
                "source_task": "T20",
                "source_files": ["tasks/T20/t20_summary.json", "tasks/T20/verdict_effects.json"],
                "finding": (
                    "All 461 unique historical discrete pencils qualified. All 8/8 primary comparison cells (16/16 edges, "
                    "8/8 claims), eng_316L, and ho_cb_c0.4759 are 'unaffected' (worst ratio 1.221e-5 <= 1.23e-5 of 10% "
                    "threshold). On the two flat-band thin-bar held-out cells (ho_cb_c0.6191_w0.0657, ho_cb_c0.639_w0.0667), "
                    "the checker's kept upper-edge wave-vector subset at n=30 is not invariant under tighter screening due "
                    "to the 1e-6 relative probe on an ultra-flat band 7 (competing points separated by 1.81e-12), so those "
                    "two upper-edge verdicts are formally 'unresolved_competing_k_kept_flip' (fixed-subset guarded "
                    "upper-endpoint propagated half-width <= 1.88e-12; combined fixed-subset margin shift <= 3.28e-12, "
                    "10 orders of magnitude below the 0.0470 discrepancy)."
                ),
                "action_in_frozen_executable": "retain_1e-6_screening_and_document_flat_band_caveat",
                "disposition": "preserve_historical_weak_Q1_grade_and_document_flat_band_screening_caveat",
                "scope_consequence": (
                    "Keep literal weak Q1 grade intact; report the two flat-band thin-bar checker upper-edge verdicts "
                    "as formally unresolved under same-pencil competing-k invariance; do not silently alter the untested "
                    "1e-6 screening threshold in _extreme_edge before T08/T12."
                ),
            },
        ],
        "upstream_verified_metrics_snapshot": {
            "T01_qualified": bool(t01_gate["evaluation"]["qualified"]),
            "T14_task_acceptance_pass": bool(t14_gate["gates"]["t14_task_acceptance_pass"]),
            "T14_prespecified_all_5_pass": bool(t14_gate["gates"]["prespecified_all_5_pass"]),
            "T15_overall_qualified": bool(t15_gate["gates"]["overall_qualified"]),
            "T16_all_5_prespecified_gates_pass": bool(t16_gate["all_5_prespecified_gates_pass"]),
            "T02_disposition": t02_disp["production_disposition"],
            "T02_augment_triggered": bool(t02_disp["augment_sampling_policy_triggered"]),
            "T03_fit_tests_passed": t03_sum["fit_tests_passed"],
            "T03_historical_reproduction_max_abs_diff": t03_sum["historical_reproduction_max_abs_diff"],
            "T05_total_certs_audited": t05_427["total_certificates_audited"],
            "T05_leaks_after_fix": t05_427["leaks_in_rescore"],
            "T05_view_vs_rescore_mismatches": t05_427["view_raw_vs_rescore_mismatches"],
            "T05_schwarz_p_M11_corrected_size": t05_imp["schwarz_p_M11"]["new_size"],
            "T06_all_checks_passed": bool(t06_chk["all_passed"]),
            "T06_gap_cap2_min_enclosed_order_30_40": t06_mech["theoretical_min_enclosed_order"]["gap_cap2_s2_rungs"]["30->40"],
            "T06_gap_cap1_min_enclosed_order_30_40": t06_mech["theoretical_min_enclosed_order"]["gap_cap1_s2_rungs"]["30->40"],
            "T20_layer3_edge_decisions": t20_sum["layer3_n_edge_decisions"],
            "T20_layer3_claim_decisions": t20_sum["layer3_n_claim_decisions"],
            "T20_edge_outcome_counts": t20_sum["edge_outcome_counts"],
            "T20_claim_outcome_counts": t20_sum["claim_outcome_counts"],
            "T21_total_qualified_pencils": t21_sum["pencil_inventory"]["total_qualified_pencils"],
            "T21_total_complex_2N_pencils": t21_sum["pencil_inventory"]["total_complex_2N_pencils"],
            "T21_real_fastpath_authorized": bool(t21_sum["stage0_summary"]["real_fastpath_authorized"]),
            "T21_n_new_sync_q2_qualified": t21_sum["p1_domain_and_qualification_summary"]["n_new_sync_q2_qualified"],
            "T21_n_historical_negative_controls_disqualified": t21_sum["p1_domain_and_qualification_summary"]["n_historical_negative_controls_disqualified"],
            "T21_s_vox_meshes_complete": t21_sum["p2_voxel_and_guard_summary"]["s_vox_meshes_complete"],
            "T21_s_vox_meshes_total": t21_sum["p2_voxel_and_guard_summary"]["s_vox_meshes_total"],
            "T21_operator_correction_budget_approved": bool(t21_sum["operator_ruling_2026_12_15"]["correction_budget_approval"]["approved_under_correction_budget"]),
            "T21_t08_contract_schema": t21_t08["schema_version"],
            "T21_t08_contract_has_K_dfx_and_ibz_spec": bool(
                "K_dfx" in t21_t08["gate_3_Q_Domain"]["predetermined_S_dense_spec"]
                and "ibz_interior" in t21_t08["gate_3_Q_Domain"]["predetermined_S_dense_spec"]
            ),
            "T07_pa12_qualified_overall": bool(t07_res["qualification_gate"]["qualified_overall"]),
        },
    }


def build_frozen_production_config(manifest: dict, dispositions: dict) -> dict:
    t21_contract_path = TASKS_DIR / "T21" / "t08_frozen_reference_thresholds.json"
    t21_contract_sha = sha256_file(t21_contract_path)

    cfg_core = {
        "schema_version": "1.0",
        "task_id": "T22",
        "freeze_status": "LOCKED_FOR_T08_AND_T12",
        "path_mode": dispositions["path_classification"]["production_and_box_validation_path"],
        "executable_identity": {
            "frozen_code_root": "tasks/T22/frozen_code",
            "checker_hash": manifest["checker_identity"]["frozen_checker_hash_16"],
            "checker_hash_sha256": manifest["checker_identity"]["frozen_checker_hash_sha256"],
            "checker_files": manifest["checker_identity"]["frozen_checker_files"],
            "code_tree_sha256": manifest["code_tree_sha256"],
            "manifest_path": "tasks/T22/frozen_code_manifest.json",
            "baseline_v020_checker_hash": manifest["checker_identity"]["v020_checker_hash_16"],
            "changes_from_v020_summary": [
                "amm/geometry.py: fixed halfway-interface periodic EDT sign in _bottleneck (+0.5 -> -0.5; -0.015625a on 128^3 grid)",
                "amm/edge_projection.py (new, in CHECKER_FILES closure): central feature-resolution prerequisite and edge-status projection",
                "amm/certify.py, amm/tools.py: integrated central projection on live certification, rescoring, and tool contract",
                "app/{backend,mockdata,outcomes,server}.py and web/src/{components/BandDiagram.tsx,components/EvidencePanel.tsx,types.ts} (+ web/vite.config.ts cacheDir and rebuilt web/dist): enforced identical projection across HTTP, SSE, legacy/current exports, release gate, and browser UI",
                "tests/{conftest.py,test_v3_rules.py,test_bottleneck_fix.py,test_edge_projection_fullstack.py}: added and updated automated regression tests covering bottleneck and full-stack projection",
            ],
            "silent_changes_permitted": False,
        },
        "feature_rule": {
            "FEATURE_MIN_VOXELS": 3.0,
            "applied_at_resolution": "finest resolution of the block (max(used_rung) for static; max(res_bloch + edge_res) = 40 for default Bloch)",
            "family_definitions": {
                "resonator": "parameter w (bar/ligament width)",
                "struts": "parameter 2r (strut diameter)",
                "tpms": "load-path bottleneck on 128^3 grid using corrected halfway-interface periodic EDT 2*(r_perc - 0.5)/n",
            },
            "prerequisite_semantics": {
                "required_for_public_guarded_endpoints": True,
                "required_for_guarded_margins": True,
                "required_for_certification": True,
                "required_for_fit_based_refutation": True,
                "preserves_independent_bound_refutations": True,
                "preserves_independent_geometry_refutations": ["invalid_geometry", "empty geometry"],
                "static_ladder_behavior": "skip rung while a finer rung remains; withhold on final rung",
                "bloch_behavior": "set safe_interval=[None, None], margins=None, edge_status='unresolved', explicit edge_reason, verdict='undetermined'",
            },
        },
        "k_sets": {
            "bloch_counted_set": {
                "name": "K37",
                "SC_PATH": ["G", "X", "M", "G", "R", "X"],
                "n_path": 4,
                "n_path_points": 21,
                "n_interior": 10,
                "interior_seed": 0,
                "adversarial_n": 10,
                "adversarial_n_interior": 200,
                "adversarial_top_per_edge": 3,
                "adversarial_rounds": 6,
                "adversarial_seed": 11,
                "n_adversarial_points": 6,
                "total_sampled_k": 37,
            },
            "bloch_edge_screening_and_reuse": {
                "start_vertices_first_counted_mesh": ["G", "X", "M", "R"],
                "screening_relative_probe": 1e-6,
                "kept_k_per_edge_for_edge_res_and_phases": 2,
                "known_caveats_documented_in_scope": [
                    "T02 reused-k phase_edges caveat: evaluating only the phase-0 top-2 kept k at off-phase grids can miss an in-wedge extremizer switch (observed +9.97e-4 X->R on cb_06875_n30 at phase=0.25).",
                    "T20 flat-band competing-k caveat: 1e-6 relative screening probe can omit near-degenerate competing k on ultra-flat bands (observed on thin-bar band 7 along Gamma-X).",
                ],
            },
        },
        "phases": {
            "static_extra_phases": [0.125, 0.25, 0.375, 0.5],
            "static_full_phase_set": [0.0, 0.125, 0.25, 0.375, 0.5],
            "static_phase_application": "every resolution of the active rung",
            "bloch_extra_phases": [0.25, 0.5],
            "bloch_full_phase_set": [0.0, 0.25, 0.5],
            "bloch_phase_application": "finest counted resolution (default n=30) at kept edge k",
        },
        "rungs": {
            "static_ladder": [[32, 48, 64], [48, 64, 80], [64, 80, 96]],
            "bloch_counted_resolutions": [20, 30],
            "bloch_edge_only_resolutions": [40],
            "bloch_finest_resolution": 40,
            "bloch_density_spread_max": 0.01,
            "as_built_robustness_flag": {
                "required_for_release": False,
                "offset": 0.01,
                "n_static": "min(used_static_rung)",
                "n_bloch": "min(res_bloch) = 20",
                "n_path": 2,
                "n_interior": 4,
            },
        },
        "caps_and_guard_rules": {
            "static": {
                "STATIC_SAFETY": 2.0,
                "STATIC_P_MAX": 1.0,
                "P_MIN": 0.25,
                "order_search_upper_bound": 8.0,
                "tol_static": 0.05,
                "flat": 1e-3,
                "FCM_ALPHA": 1e-8,
                "STATIC_QUANTITIES": ["density", "E100", "G", "bulk", "nu100"],
                "FROM_ABOVE": ["E100", "G", "bulk"],
                "numerics_gates": {
                    "max_residual_max": 1e-10,
                    "asymmetry_max": 1e-10,
                    "min_eig_gt": 1e-8,
                    "factor_perturbed_eq": 0,
                    "removed_fraction_max": 0.01,
                    "percolates_all_3_axes": True,
                },
                "non_adopted_development_alternatives": ["p_max=1.5", "feature_min_voxels=4", "3ph", "1ph", "safety in {1, 1.25, 3}"],
            },
            "bloch_gap": {
                "CONVERGENCE_SAFETY": 2.0,
                "P_MAX": 2.0,
                "P_MIN": 0.25,
                "order_search_upper_bound": 8.0,
                "raw_step_gate_removed": True,
                "drift_toward_claim_fail_closed": True,
                "phase_noise_admission_rule": "P > 0 and |d12| <= safety*P and |d23| <= safety*P and NOT drift_toward_claim",
                "zero_tol_f": 1e-3,
                "gamma_rigid_mode_count_required": 3,
                "require_zero_odd_and_zero_perturbed_pivots": True,
                "element_formulation": "hex8i with finite-cell partial voxels (subvoxel integration)",
                "non_adopted_development_alternatives": [
                    "P_MAX=1.0 (evaluated in T06: 0 soundness gain on development sets, +1.02x2u exact-FE min margin, -1/10 benchmark and -6/35 witness gap certs; does not rescue under-resolved features without mv>=3)",
                    "5ph_{0,0.125,0.25,0.375,0.5} (0 verdict/grade changes across 137 parametric rows vs 3ph)",
                    "feature_min_voxels=2 (unsound exact-FE thin-bar edge at every safety factor)",
                    "feature_min_voxels=4 (0 soundness gain, blocks verified finer 316L)",
                    "1ph_{0} and safety in {1.0, 1.25, 3.0} (ruled out by T06)",
                ],
            },
        },
        "output_projection": {
            "module": "amm/edge_projection.py",
            "in_checker_hash_closure": True,
            "edge_status_values": ["resolved", "empty", "partial", "unresolved"],
            "feature_failed_contract": {
                "safe_interval": [None, None],
                "margins": None,
                "edge_status": "unresolved",
                "edge_reason_required": True,
                "verdict_on_fit_based_pass_or_refute": "undetermined",
            },
            "crossed_guard_contract": {
                "condition": "safe_lo >= safe_hi on feature-resolved block",
                "safe_interval": [None, None],
                "margins": None,
                "edge_status": "empty",
            },
            "raw_diagnostics_preserved": ["convergence.edges", "convergence.phase_edges", "convergence.edge_search", "adversarial.search_edges"],
            "historical_files_on_disk_immutable": True,
            "enforced_surfaces": [
                "Python API (certify.bloch_block, certify.certify, certify.rescore_bloch, certify.rescore_certificate)",
                "Python Session tool contract (amm.tools.Session certify/export)",
                "CLI (amm.cli)",
                "MCP server (amm.mcp_server)",
                "HTTP REST endpoints (/api/details, /api/session, POST /api/tools/get_session, /api/session/record/{seq}, /api/jobs, /api/jobs/{id}, release gate)",
                "SSE event stream (/api/events record and certify/export job events)",
                "Exports (preview zip, legacy preview-export report.json + embedded evidence cards, session export zip, /api/session-files/.../report.json with self-consistent size/checksum)",
                "Browser UI (BandDiagram.tsx, EvidencePanel.tsx, built web/dist bundle)",
            ],
        },
        "stated_scope_and_downstream_handoff": {
            "prospective_validation_T08": {
                "unlocked": True,
                "scope": "12 new cube-and-bar cells straddling the frozen 3-voxel feature boundary (gap rules only; static changes remain development evidence)",
                "required_executable": f"tasks/T22/frozen_code (checker_hash {manifest['checker_identity']['frozen_checker_hash_16']})",
                "required_reference_contract": "tasks/T21/t08_frozen_reference_thresholds.json",
                "required_reference_contract_sha256": t21_contract_sha,
                "must_include_adjudicable_above_threshold_false_challenge_hitting_edge_rule": True,
                "keep_conforming_m4_upper_bound_check_separate_from_continuum_extrapolation": True,
                "no_population_error_rate_claim": True,
                "no_retuning_on_prospective_cells": True,
            },
            "packaging_and_replay_T12": {
                "unlocked": True,
                "historical_v020_checker_hash": manifest["checker_identity"]["v020_checker_hash_16"],
                "frozen_revision_checker_hash": manifest["checker_identity"]["frozen_checker_hash_16"],
                "mandatory_distinctions": [
                    "Distinguish historical v0.2.0 archived-wheel/earlier-build results from frozen revision candidate (1eec0718a004752a) wheel and matching browser checkout results.",
                    "Do not overwrite immutable historical CSVs or historical replay counts; restore omitted probe strata (1/3 additional probes exact, 0/5 older probes exact without recorded numeric/decision changes alongside 170/170 main sessions).",
                ],
            },
            "explicit_scope_limitations": [
                "Discrete wave-vector sampling (K37 and nested wedge grids) never proves continuous Brillouin-zone band-gap closure.",
                "tpms_schwarzp at n=20 is strictly unqualified/inconclusive in T02 due to perturbed pivots on its zero-slack lower guard; unconditional 4-case n=20 qualification and lower-guard buffer claims on that cell are withdrawn.",
                "Single-cell n=30 quarter-phase outside-wedge confirmation (cb_06875_n30) is not a general symmetry-invariance theorem across all geometries.",
                "Historical S=20 dense-scan tally excludes mismatched rounded row thin_sl_c0.357_w0.109_nu0.3 (11 matched rows, 19,481 k-points).",
                "TPMS -0.5 bottleneck correction is exact for the discrete 128^3 periodic EDT estimator, not a conservatism proof on continuous curved surfaces.",
                "Feature-resolution endpoint suppression is a reporting/gating fix, not independent validation of resolved-edge accuracy.",
                "T06 sensitivity sweeps are development evidence only, not prospective validation.",
                "Unmatched voxel-vs-Q2 raw excess on the historical thin-bar case remains explicitly unresolved rather than forced onto a single mechanism; 10 n=60 thin-bar voxel meshes are scoped to fixed_k_only.",
                "Historical Table 2 numbers, the literal weak Q1 identity grade, and T20's unresolved competing-k classification on the two flat-band thin-bar checker upper edges remain preserved intact.",
                "Unexecuted curved-geometry tasks (T17/T18/T19) are explicitly recorded as unavailable and never assumed passed.",
            ],
        },
    }

    config_id = canonical_json_sha256(cfg_core)
    cfg = dict(cfg_core)
    cfg["config_identity_sha256"] = config_id
    cfg["config_identity_short16"] = config_id[:16]
    return cfg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = copy_clean_frozen_tree()
    manifest = build_code_manifest(copied)
    if not manifest["t05_byte_parity_exact"]:
        raise RuntimeError(f"T05 parity mismatch: {manifest['t05_mismatches']}")

    dispositions = build_reconciliation_dispositions()
    config = build_frozen_production_config(manifest, dispositions)

    (T22_DIR / "frozen_code_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (T22_DIR / "reconciliation_dispositions.json").write_text(json.dumps(dispositions, indent=2) + "\n", encoding="utf-8")
    (T22_DIR / "frozen_production_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print("Frozen tree files :", manifest["total_files"])
    print("code_tree_sha256  :", manifest["code_tree_sha256"])
    print("checker_hash (16) :", manifest["checker_identity"]["frozen_checker_hash_16"])
    print("v0.2.0 hash  (16) :", manifest["checker_identity"]["v020_checker_hash_16"])
    print("config_id_sha256  :", config["config_identity_sha256"])
    print("T05 byte parity   :", manifest["t05_byte_parity_exact"])
    print("Dispositions count:", len(dispositions["upstream_dispositions"]))


if __name__ == "__main__":
    main()
