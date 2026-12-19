"""Core utilities, frozen 9-cell fresh cohort (F01-F09), contract verifiers, and canonical Q2 helpers for X0_1.

Strictly isolated under work/tasks/X0_1/. Never writes outside work/tasks/X0_1/.
Imports T01, T03, T14, T15, T20, T21 read-only with bytecode writing disabled.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np

X01_DIR = Path(__file__).resolve().parent
WORK_DIR = X01_DIR.parent.parent
T01_DIR = WORK_DIR / "tasks" / "T01"
T03_DIR = WORK_DIR / "tasks" / "T03"
T08_DIR = WORK_DIR / "tasks" / "T08"
T14_DIR = WORK_DIR / "tasks" / "T14"
T15_DIR = WORK_DIR / "tasks" / "T15"
T20_DIR = WORK_DIR / "tasks" / "T20"
T21_DIR = WORK_DIR / "tasks" / "T21"
T22_DIR = WORK_DIR / "tasks" / "T22"
REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")
T22_FROZEN_CODE = T22_DIR / "frozen_code"
X01_FROZEN_CODE = X01_DIR / "frozen_code"

for _p in (str(T01_DIR), str(T14_DIR), str(T15_DIR), str(T20_DIR), str(T03_DIR), str(T21_DIR), str(X01_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skfem_bloch as sb  # noqa: E402
import box_mesh  # noqa: E402
import t15_solvers as t15  # noqa: E402
import t20_core as core20  # noqa: E402
import t21_core as c21  # noqa: E402
import run_q2_references as rqr03  # noqa: E402
import fit_and_regrade as far03  # noqa: E402

PLAN_FILE = X01_DIR / "ANALYSIS_PLAN.md"
EXPECTED_PLAN_SHA256 = "6f24c4e5d4d1f82bf997416a1384cd479f284e50d250d1d279679a881e1ea8c9"
T21_CONTRACT_FILE = T21_DIR / "t08_frozen_reference_thresholds.json"
EXPECTED_T21_CONTRACT_SHA256 = "7de903a55a4116e878a2b0d83d4109b701302aed9073e0ca8a8e6130da2bd0c9"
T22_CONFIG_FILE = T22_DIR / "frozen_production_config.json"
EXPECTED_T22_CONFIG_IDENTITY_SHA256 = "89159c375c33779771a27f589eda9a024ddf7e0be32c5a2b2d381335115dbcf6"
T22_MANIFEST_FILE = T22_DIR / "frozen_code_manifest.json"
EXPECTED_T22_CODE_TREE_SHA256 = "e785b9e3b3fc197a815c668fe8470a52d227fc7b0970ce7b59616b200265084c"
EXPECTED_T22_CHECKER_HASH = "1eec0718a004752a"

X01_CONFIG_FILE = X01_DIR / "frozen_rule_config.json"
EXPECTED_X01_CONFIG_IDENTITY_SHA256 = "cf96ae22fd183480ff6e64f4ce25ffd1d9de6e739fb21983eb69c322535274da"
X01_MANIFEST_FILE = X01_DIR / "frozen_code_manifest.json"
EXPECTED_X01_CODE_TREE_SHA256 = "dd2fb32f18bb5fc7a9d46af86bf9c168ec34c98452f417d5fd21a96fbeb6e2e6"
EXPECTED_X01_CHECKER_HASH = "75450a6de4efa47a"

LADDER = [2, 3, 4]
BELOW_BAND = 6
FEATURE_MIN_VOXELS = 3.0
FINEST_CHECKER_N = 40
PER_CALL_CAP_S = 52200.0  # 14.5 h
PER_PENCIL_CAP_S = 2700.0  # 45 min

# Exact frozen 9-cell fresh independent prospective cohort (ANALYSIS_PLAN.md Section 3)
COHORT: list[dict[str, Any]] = [
    {"cell_id": "F01", "stratum": "S1_below", "c": 0.3639, "w": 0.0694, "nu": 0.30,  "material": "316L"},
    {"cell_id": "F02", "stratum": "S1_below", "c": 0.3406, "w": 0.0612, "nu": 0.342, "material": "Ti6Al4V"},
    {"cell_id": "F03", "stratum": "S1_below", "c": 0.4075, "w": 0.0708, "nu": 0.39,  "material": "PA12"},
    {"cell_id": "F04", "stratum": "S2_above", "c": 0.3520, "w": 0.0857, "nu": 0.30,  "material": "316L"},
    {"cell_id": "F05", "stratum": "S2_above", "c": 0.5272, "w": 0.0797, "nu": 0.342, "material": "Ti6Al4V"},
    {"cell_id": "F06", "stratum": "S2_above", "c": 0.3831, "w": 0.0790, "nu": 0.39,  "material": "PA12"},
    {"cell_id": "F07", "stratum": "S3_thick", "c": 0.6641, "w": 0.1950, "nu": 0.30,  "material": "316L"},
    {"cell_id": "F08", "stratum": "S3_thick", "c": 0.5210, "w": 0.1176, "nu": 0.342, "material": "Ti6Al4V"},
    {"cell_id": "F09", "stratum": "S3_thick", "c": 0.5409, "w": 0.1746, "nu": 0.39,  "material": "PA12"},
]

COHORT_BY_ID: dict[str, dict[str, Any]] = {row["cell_id"]: row for row in COHORT}

# Re-export verified helpers
save_checkpoint_atomic = core20.save_checkpoint_atomic
load_checkpoint = core20.load_checkpoint
memory_snapshot = core20.memory_snapshot
check_ram_gate = core20.check_ram_gate
free_gc = core20.free_gc
SyncBoxQ2Model = c21.SyncBoxQ2Model
solve_and_package_pencil = c21.solve_and_package_pencil
delta_screen = c21.delta_screen
k_label = c21.k_label
k_tag = c21.k_tag
kpath = rqr03.kpath
ibz_interior = rqr03.ibz_interior
to_ibz = rqr03.to_ibz
dedup_ks = rqr03.dedup_ks
DIRS26 = rqr03.DIRS26
SC_POINTS = rqr03.SC_POINTS


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_contracts() -> dict[str, Any]:
    plan_sha = sha256_file(PLAN_FILE)
    if plan_sha != EXPECTED_PLAN_SHA256:
        raise RuntimeError(f"ANALYSIS_PLAN.md SHA-256 mismatch: {plan_sha} != {EXPECTED_PLAN_SHA256}")

    t21_sha = sha256_file(T21_CONTRACT_FILE)
    if t21_sha != EXPECTED_T21_CONTRACT_SHA256:
        raise RuntimeError(f"T21 contract SHA-256 mismatch: {t21_sha} != {EXPECTED_T21_CONTRACT_SHA256}")

    # Verify T22 baseline
    cfg22 = json.loads(T22_CONFIG_FILE.read_text(encoding="utf-8"))
    if cfg22.get("config_identity_sha256") != EXPECTED_T22_CONFIG_IDENTITY_SHA256:
        raise RuntimeError("T22 config identity mismatch")
    man22 = json.loads(T22_MANIFEST_FILE.read_text(encoding="utf-8"))
    if man22.get("code_tree_sha256") != EXPECTED_T22_CODE_TREE_SHA256:
        raise RuntimeError("T22 code tree SHA-256 mismatch")

    # Verify X0_1 newly frozen code tree & config byte-for-byte
    cfg_x = json.loads(X01_CONFIG_FILE.read_text(encoding="utf-8"))
    cfg_x_core = {k: v for k, v in cfg_x.items() if k not in ("config_identity_sha256", "config_identity_short16")}
    recomp_cfg_x = hashlib.sha256(
        json.dumps(cfg_x_core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    if recomp_cfg_x != EXPECTED_X01_CONFIG_IDENTITY_SHA256 or cfg_x.get("config_identity_sha256") != EXPECTED_X01_CONFIG_IDENTITY_SHA256:
        raise RuntimeError(f"X0_1 config identity mismatch: {recomp_cfg_x}")

    man_x = json.loads(X01_MANIFEST_FILE.read_text(encoding="utf-8"))
    tree_hasher = hashlib.sha256()
    for rel in sorted(man_x["files"].keys()):
        p = X01_FROZEN_CODE / rel
        if not p.is_file():
            raise RuntimeError(f"Missing frozen file: {rel}")
        h = sha256_file(p)
        if h != man_x["files"][rel]["sha256"]:
            raise RuntimeError(f"Modified frozen file: {rel}")
        tree_hasher.update(rel.encode("utf-8") + b"\x00" + h.encode("ascii") + b"\n")
    if tree_hasher.hexdigest() != EXPECTED_X01_CODE_TREE_SHA256:
        raise RuntimeError("X0_1 code tree SHA-256 mismatch")

    return {
        "analysis_plan_sha256": plan_sha,
        "t21_contract_sha256": t21_sha,
        "t22_config_identity_sha256": EXPECTED_T22_CONFIG_IDENTITY_SHA256,
        "t22_code_tree_sha256": EXPECTED_T22_CODE_TREE_SHA256,
        "t22_checker_hash": EXPECTED_T22_CHECKER_HASH,
        "x01_config_identity_sha256": EXPECTED_X01_CONFIG_IDENTITY_SHA256,
        "x01_code_tree_sha256": EXPECTED_X01_CODE_TREE_SHA256,
        "x01_checker_hash": EXPECTED_X01_CHECKER_HASH,
        "verified": True,
    }


def k_pattern_group(k_rad: np.ndarray) -> tuple[int, int, int]:
    """Group wave vectors by whether each coordinate is 0/pi (real phase) vs general (complex phase)
    to maximize PARDISO symbolic pattern reuse."""
    kp = np.asarray(k_rad, dtype=np.float64) / np.pi
    return tuple(0 if abs(x - round(x)) <= 1e-10 else 1 for x in kp)


def cell_spec(cell: dict[str, Any]) -> dict[str, Any]:
    return {
        "family": "resonator",
        "kind": "cube_bars",
        "params": {"c": float(cell["c"]), "w": float(cell["w"])},
    }


def get_base_dense_pool() -> list[np.ndarray]:
    """Return deduplicated kpath(8) union ibz_interior(40, seed=20261211) union ibz_interior(10, seed=0).
    Verifies exact coordinate match with T21's exported ibz_interior(40, seed=20261211)."""
    t21_contract = json.loads(T21_CONTRACT_FILE.read_text(encoding="utf-8"))
    ibz40_contract = np.asarray(
        t21_contract["gate_3_Q_Domain"]["predetermined_S_dense_spec"]["ibz_interior"]["points_over_pi"],
        dtype=np.float64,
    ) * np.pi
    ibz40_gen = ibz_interior(40, seed=20261211)
    max_diff = float(np.max(np.abs(ibz40_gen - ibz40_contract)))
    if max_diff > 1e-14:
        raise RuntimeError(f"ibz_interior(40, 20261211) mismatch vs T21 contract: max_diff={max_diff}")
    ibz10 = ibz_interior(10, seed=0)
    kp8 = kpath(8)
    kp4 = kpath(4)
    for kv in kp4:
        if not any(np.linalg.norm(kv - q) <= 1e-12 for q in kp8):
            raise RuntimeError(f"kpath(4) point {kv} not found in kpath(8)")
    return dedup_ks(list(kp8) + list(ibz40_gen) + list(ibz10), tol=1e-6)


def exact_ar_max(c: float, w: float) -> float:
    hs = [w, 0.25 * (1.0 - c), 0.5 * (c - w)]
    return float(max(hs) / min(hs))


spec_for_cell = cell_spec
