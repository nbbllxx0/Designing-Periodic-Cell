"""Task X0_2 Stage 1: Live Isolated released_v020 Execution on Frozen F01-F09 Cohort (18 Claims).

Reuses X0_1's frozen 9-cell cohort (F01-F09), frozen 18 claims (tasks/X0_1/checkpoints/claims_frozen.json),
qualified 5-gate conforming Q2 references (tasks/X0_1/q2_references.json), and live revised_T22 / revised_X0_1
runs (tasks/X0_1/checkpoints/stage3_checkers/) with ZERO new Q2 FE solves (binding author scope directive
of 2026-12-18).

Runs all 18 frozen (cell, claim) pairs live through released_v020 (C:/AI/AgenticMetamaterials/,
checker_hash f99ce2b2f65d7630) strictly sequentially (1 GPU job at a time), checkpointing every run
atomically under tasks/X0_2/checkpoints/stage3_released_v020/, and verifies exact three-way phase-0 raw
parity across released_v020, revised_T22, and revised_X0_1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

X02_DIR = Path(__file__).resolve().parent
WORK_DIR = X02_DIR.parent.parent
X01_DIR = WORK_DIR / "tasks" / "X0_1"
T08_DIR = WORK_DIR / "tasks" / "T08"
REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")
EXPECTED_RELEASED_CHECKER_HASH = "f99ce2b2f65d7630"

if str(X01_DIR) not in sys.path:
    sys.path.insert(0, str(X01_DIR))

import x01_core as cx  # noqa: E402

CLAIMS_PATH = X01_DIR / "checkpoints" / "claims_frozen.json"
X01_S3_DIR = X01_DIR / "checkpoints" / "stage3_checkers"
CK_DIR = X02_DIR / "checkpoints" / "stage3_released_v020"
WORKER_SCRIPT = X02_DIR / "_checker_worker.py"
PYTHON_EXE = sys.executable


def _run_one_v020(
    cid: str,
    claim_type: str,
    spec: dict[str, Any],
    gap: dict[str, Any],
    nu: float,
) -> dict[str, Any]:
    out_path = CK_DIR / f"released_v020_{cid}_{claim_type}.json"
    ex = cx.load_checkpoint(out_path)
    if (
        ex is not None
        and ex.get("checker_hash") == EXPECTED_RELEASED_CHECKER_HASH
        and ex.get("isolation_verified")
    ):
        return ex

    payload = {
        "rule_set": "released_v020",
        "code_root": str(REPO_ROOT.resolve()),
        "expected_checker_hash": EXPECTED_RELEASED_CHECKER_HASH,
        "spec": spec,
        "gap": gap,
        "nu": float(nu),
    }
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MKL_CBWR"] = "AUTO,STRICT"
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [PYTHON_EXE, "-B", str(WORKER_SCRIPT)],
        input=json.dumps(payload),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        cwd=str(X02_DIR),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Checker worker failed for released_v020 {cid} {claim_type} (rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    rec = json.loads(proc.stdout)
    rec["cell_id"] = cid
    rec["claim_type"] = claim_type
    cx.save_checkpoint_atomic(out_path, rec)
    return rec


def _check_three_way_raw_parity(
    v020_rec: dict[str, Any],
    t22_rec: dict[str, Any],
    x01_rec: dict[str, Any],
) -> dict[str, Any]:
    r0 = v020_rec["report"]
    r1 = t22_rec["report"]
    r2 = x01_rec["report"]

    # 1. Exact resolutions parity across all three codebases
    res0 = r0.get("resolutions") or {}
    res1 = r1.get("resolutions") or {}
    res2 = r2.get("resolutions") or {}
    assert set(res0.keys()) == set(res1.keys()) == set(res2.keys()), (
        f"resolutions keys mismatch: {res0.keys()} vs {res1.keys()} vs {res2.keys()}"
    )
    for rk in res0:
        for fld in ("ndof", "passed", "n_failures", "numerically_sane"):
            assert res0[rk].get(fld) == res1[rk].get(fld) == res2[rk].get(fld), (
                f"resolution {rk} field {fld} mismatch across 3 codebases"
            )

    # 2. Exact adversarial k-points parity across all three codebases (proves zero novel k-points vs X0_1 Stage 4)
    adv0 = (r0.get("adversarial") or {}).get("ks")
    adv1 = (r1.get("adversarial") or {}).get("ks")
    adv2 = (r2.get("adversarial") or {}).get("ks")
    assert adv0 == adv1 == adv2, "adversarial rounded ks mismatch across 3 codebases"
    assert (
        v020_rec.get("adversarial_ks_rad_exact")
        == t22_rec.get("adversarial_ks_rad_exact")
        == x01_rec.get("adversarial_ks_rad_exact")
    ), "adversarial_ks_rad_exact mismatch across 3 codebases"

    # 3. Exact phase-0 edge parity (n=20, 30, 40) and n=30 phase_edges parity across all three codebases
    c0 = r0.get("convergence") or {}
    c1 = r1.get("convergence") or {}
    c2 = r2.get("convergence") or {}
    e0 = c0.get("edges") or {}
    e1 = c1.get("edges") or {}
    e2 = c2.get("edges") or {}
    assert set(e0.keys()) == set(e1.keys()) == set(e2.keys()), (
        f"edge resolution keys mismatch: {e0.keys()} vs {e1.keys()} vs {e2.keys()}"
    )

    max_diff_v020_t22 = 0.0
    max_diff_v020_x01 = 0.0
    max_diff_t22_x01 = 0.0
    x01_count_crossings: list[str] = []

    for ek in sorted(e0.keys(), key=lambda x: int(x)):
        for side_i in (0, 1):
            v0, v1, v2 = e0[ek][side_i], e1[ek][side_i], e2[ek][side_i]
            # v020 vs T22 must match strictly (both same raw solver)
            if v0 is None or v1 is None:
                assert v0 is None and v1 is None, f"None mismatch v020 vs T22 at n={ek} side={side_i}"
            else:
                max_diff_v020_t22 = max(max_diff_v020_t22, abs(float(v0) - float(v1)))

            # v020/T22 vs X0_1 phase-0 edges (and X0_1 phase_edges_by_res[ek][0])
            if v0 is not None and v2 is not None:
                max_diff_v020_x01 = max(max_diff_v020_x01, abs(float(v0) - float(v2)))
                max_diff_t22_x01 = max(max_diff_t22_x01, abs(float(v1) - float(v2)))
                # Also cross-check phase-0 slot of phase_edges_by_res if present
                pbr = (c2.get("phase_edges_by_res") or {}).get(str(ek))
                if pbr and len(pbr) >= 1 and pbr[0][side_i] is not None:
                    max_diff_v020_x01 = max(max_diff_v020_x01, abs(float(v0) - float(pbr[0][side_i])))
            elif v0 is not None and v2 is None:
                x01_count_crossings.append(f"n={ek}:side={side_i}")
            elif v0 is None and v2 is not None:
                raise RuntimeError(f"Unexpected None in v020 but non-None in X0_1 at n={ek} side={side_i}")

    pe0 = c0.get("phase_edges") or []
    pe1 = c1.get("phase_edges") or []
    pe2 = c2.get("phase_edges") or []
    assert len(pe0) == len(pe1) == len(pe2), f"phase_edges len mismatch: {len(pe0)}, {len(pe1)}, {len(pe2)}"
    for pi, (row0, row1, row2) in enumerate(zip(pe0, pe1, pe2)):
        for side_i in (0, 1):
            v0, v1, v2 = row0[side_i], row1[side_i], row2[side_i]
            if v0 is None or v1 is None:
                assert v0 is None and v1 is None, f"None mismatch v020 vs T22 at ph30[{pi}] side={side_i}"
            else:
                max_diff_v020_t22 = max(max_diff_v020_t22, abs(float(v0) - float(v1)))

            if v0 is not None and v2 is not None:
                max_diff_v020_x01 = max(max_diff_v020_x01, abs(float(v0) - float(v2)))
                max_diff_t22_x01 = max(max_diff_t22_x01, abs(float(v1) - float(v2)))
            elif v0 is not None and v2 is None:
                x01_count_crossings.append(f"ph30[{pi}]:side={side_i}")
            elif v0 is None and v2 is not None:
                raise RuntimeError(f"Unexpected None in v020 but non-None in X0_1 at ph30[{pi}] side={side_i}")

    max_all = max(max_diff_v020_t22, max_diff_v020_x01, max_diff_t22_x01)
    if max_all > 1e-12:
        raise RuntimeError(
            f"Three-way raw edge parity violation: max_all={max_all} "
            f"(v020-T22={max_diff_v020_t22}, v020-X01={max_diff_v020_x01}, T22-X01={max_diff_t22_x01})"
        )

    return {
        "parity_ok": True,
        "max_diff_v020_vs_T22": max_diff_v020_t22,
        "max_diff_v020_vs_X01": max_diff_v020_x01,
        "max_diff_T22_vs_X01": max_diff_t22_x01,
        "max_raw_edge_diff_3way": max_all,
        "x01_count_crossings_detected": x01_count_crossings,
        "identical_adversarial_ks_3way": True,
        "identical_resolutions_3way": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    cx.verify_frozen_contracts()
    claims_data = cx.load_checkpoint(CLAIMS_PATH)
    if claims_data is None:
        raise RuntimeError(f"Missing frozen claims file: {CLAIMS_PATH}")

    CK_DIR.mkdir(parents=True, exist_ok=True)
    print(
        "=== Task X0_2: Live Isolated released_v020 Execution on F01-F09 (18 bloch_block runs) ===",
        flush=True,
    )

    parity_rows = []
    n_runs = 0
    for cell in cx.COHORT:
        cid = cell["cell_id"]
        c_entry = claims_data["cells"][cid]
        spec = cx.cell_spec(cell)
        nu = float(cell["nu"])

        for ctype in ("P", "F"):
            claim = (c_entry.get("claims") or {}).get(ctype)
            if claim is None:
                raise RuntimeError(f"Missing frozen claim {cid} {ctype}")
            gap = {"f_lo": float(claim["f_lo"]), "f_hi": float(claim["f_hi"])}

            v020_rec = _run_one_v020(cid, ctype, spec, gap, nu)
            t22_rec = cx.load_checkpoint(X01_S3_DIR / f"revised_T22_{cid}_{ctype}.json")
            x01_rec = cx.load_checkpoint(X01_S3_DIR / f"revised_X0_1_{cid}_{ctype}.json")
            if t22_rec is None or x01_rec is None:
                raise RuntimeError(f"Missing X0_1 Stage 3 checkpoint for {cid} {ctype}")

            # Verify exact blinded inputs match X0_1 live runs
            assert v020_rec["blinded_inputs"] == t22_rec["blinded_inputs"] == x01_rec["blinded_inputs"], (
                f"Blinded input mismatch on {cid} {ctype}"
            )

            n_runs += 1
            rep = v020_rec["report"]
            v = (rep.get("verdict") or {}).get("verdict")
            si = (rep.get("convergence") or {}).get("safe_interval")
            feat_ok = (rep.get("feature") or {}).get("passed")
            res_pass = all(bool(rv.get("passed")) for rv in (rep.get("resolutions") or {}).values())
            print(
                f"  [{cid} {ctype} released_v020] verdict={str(v):<12} counts_ok={str(res_pass):<5} "
                f"feat={str(feat_ok):<5} safe={si} ({v020_rec['elapsed_s']:.1f}s)",
                flush=True,
            )

            pinfo = _check_three_way_raw_parity(v020_rec, t22_rec, x01_rec)
            parity_rows.append({"cell_id": cid, "claim_type": ctype, **pinfo})

    summary = {
        "n_runs_completed": n_runs,
        "released_v020_checker_hash": EXPECTED_RELEASED_CHECKER_HASH,
        "revised_T22_checker_hash": cx.EXPECTED_T22_CHECKER_HASH,
        "revised_X0_1_checker_hash": cx.EXPECTED_X01_CHECKER_HASH,
        "all_3way_raw_parity_ok": all(r["parity_ok"] for r in parity_rows),
        "all_3way_adversarial_ks_identical": all(r["identical_adversarial_ks_3way"] for r in parity_rows),
        "all_3way_resolutions_identical": all(r["identical_resolutions_3way"] for r in parity_rows),
        "max_diff_v020_vs_T22_overall": max(r["max_diff_v020_vs_T22"] for r in parity_rows),
        "max_diff_v020_vs_X01_overall": max(r["max_diff_v020_vs_X01"] for r in parity_rows),
        "max_diff_T22_vs_X01_overall": max(r["max_diff_T22_vs_X01"] for r in parity_rows),
        "max_raw_edge_diff_3way_overall": max(r["max_raw_edge_diff_3way"] for r in parity_rows),
        "parity_rows": parity_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    cx.save_checkpoint_atomic(CK_DIR / "stage3_released_v020_summary.json", summary)
    print(
        f"=== X0_2 Live released_v020 COMPLETE: {n_runs} runs, "
        f"all_3way_raw_parity_ok={summary['all_3way_raw_parity_ok']}, "
        f"max_3way_diff={summary['max_raw_edge_diff_3way_overall']:.2e}, "
        f"t={summary['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
