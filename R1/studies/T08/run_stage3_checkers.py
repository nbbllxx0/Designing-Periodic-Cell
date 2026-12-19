"""Task T08 Stage 3: Live Isolated Checker Execution (released_v020 vs revised_T22).

Runs all 24 frozen (cell, claim) pairs live through both:
  - released_v020 (C:/AI/AgenticMetamaterials/, checker_hash f99ce2b2f65d7630)
  - revised_T22   (tasks/T22/frozen_code/,       checker_hash 1eec0718a004752a)
strictly sequentially (1 GPU job at a time), passing ONLY blinded (spec, gap, nu) inputs,
checkpointing every individual run atomically, and verifying exact raw-solve parity between
the two rule sets on every (cell, claim) pair.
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

T08_DIR = Path(__file__).resolve().parent
if str(T08_DIR) not in sys.path:
    sys.path.insert(0, str(T08_DIR))

import numpy as np  # noqa: E402
import t08_core as c08  # noqa: E402


CLAIMS_PATH = c08.T08_DIR / "checkpoints" / "claims_frozen.json"
CK_DIR = c08.T08_DIR / "checkpoints" / "stage3_checkers"
WORKER_SCRIPT = c08.T08_DIR / "_checker_worker.py"
PYTHON_EXE = sys.executable

RULE_SETS = [
    ("released_v020", c08.REPO_ROOT, c08.EXPECTED_RELEASED_CHECKER_HASH),
    ("revised_T22", c08.T22_FROZEN_CODE, c08.EXPECTED_REVISED_CHECKER_HASH),
]


def _run_one_checker(
    rule_set: str,
    code_root: Path,
    expected_hash: str,
    cid: str,
    claim_type: str,
    spec: dict[str, Any],
    gap: dict[str, Any],
    nu: float,
) -> dict[str, Any]:
    out_path = CK_DIR / f"{rule_set}_{cid}_{claim_type}.json"
    ex = c08.load_checkpoint(out_path)
    if ex is not None and ex.get("checker_hash") == expected_hash and ex.get("isolation_verified"):
        return ex

    payload = {
        "rule_set": rule_set,
        "code_root": str(code_root.resolve()),
        "expected_checker_hash": expected_hash,
        "spec": spec,
        "gap": gap,
        "nu": float(nu),
    }
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MKL_CBWR"] = "AUTO,STRICT"
    # Clear PYTHONPATH so only worker's explicit sys.path.insert(0, code_root) controls amm resolution
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [PYTHON_EXE, "-B", str(WORKER_SCRIPT)],
        input=json.dumps(payload),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        cwd=str(c08.T08_DIR),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Checker worker failed for {rule_set} {cid} {claim_type} (rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    rec = json.loads(proc.stdout)
    rec["cell_id"] = cid
    rec["claim_type"] = claim_type
    c08.save_checkpoint_atomic(out_path, rec)
    return rec


def _check_raw_parity(rel_rec: dict[str, Any], rev_rec: dict[str, Any]) -> dict[str, Any]:
    r1 = rel_rec["report"]
    r2 = rev_rec["report"]

    # 1. Resolutions counts & failures parity
    res1 = r1.get("resolutions") or {}
    res2 = r2.get("resolutions") or {}
    assert set(res1.keys()) == set(res2.keys()), f"resolutions keys mismatch: {res1.keys()} vs {res2.keys()}"
    for rk in res1:
        assert res1[rk].get("ndof") == res2[rk].get("ndof")
        assert res1[rk].get("passed") == res2[rk].get("passed")
        assert res1[rk].get("n_failures") == res2[rk].get("n_failures")
        assert res1[rk].get("numerically_sane") == res2[rk].get("numerically_sane")

    # 2. Adversarial ks parity
    adv1 = (r1.get("adversarial") or {}).get("ks")
    adv2 = (r2.get("adversarial") or {}).get("ks")
    assert adv1 == adv2, f"adversarial ks mismatch: {adv1} vs {adv2}"
    assert rel_rec.get("adversarial_ks_rad_exact") == rev_rec.get("adversarial_ks_rad_exact")

    # 3. Raw convergence edges & phase_edges parity
    c1 = r1.get("convergence") or {}
    c2 = r2.get("convergence") or {}
    e1 = c1.get("edges") or {}
    e2 = c2.get("edges") or {}
    assert set(e1.keys()) == set(e2.keys()), f"edge resolutions mismatch: {e1.keys()} vs {e2.keys()}"
    max_edge_diff = 0.0
    for ek in e1:
        for side_i in (0, 1):
            v1, v2 = e1[ek][side_i], e2[ek][side_i]
            if v1 is not None or v2 is not None:
                diff = abs(float(v1) - float(v2))
                max_edge_diff = max(max_edge_diff, diff)
    pe1 = c1.get("phase_edges") or []
    pe2 = c2.get("phase_edges") or []
    assert len(pe1) == len(pe2)
    for row1, row2 in zip(pe1, pe2):
        for side_i in (0, 1):
            v1, v2 = row1[side_i], row2[side_i]
            if v1 is not None or v2 is not None:
                diff = abs(float(v1) - float(v2))
                max_edge_diff = max(max_edge_diff, diff)

    if max_edge_diff > 1e-12:
        raise RuntimeError(f"Raw edge parity violation: max_edge_diff={max_edge_diff}")
    return {
        "parity_ok": True,
        "max_raw_edge_diff": max_edge_diff,
        "identical_adversarial_ks": True,
        "identical_resolutions": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    c08.verify_frozen_contracts()
    claims_data = c08.load_checkpoint(CLAIMS_PATH)
    if claims_data is None:
        raise RuntimeError(f"Missing frozen claims file: {CLAIMS_PATH}")

    CK_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Task T08 Stage 3: Live Isolated Checker Execution (48 bloch_block runs) ===", flush=True)

    parity_rows = []
    n_runs = 0
    for cell in c08.COHORT:
        cid = cell["cell_id"]
        c_entry = claims_data["cells"][cid]
        spec = c08.cell_spec(cell)
        nu = float(cell["nu"])

        for ctype in ("P", "F"):
            claim = (c_entry.get("claims") or {}).get(ctype)
            if claim is None:
                print(f"  [{cid} {ctype}] No claim generated (no_open_gap) -> skipping", flush=True)
                continue
            gap = {"f_lo": float(claim["f_lo"]), "f_hi": float(claim["f_hi"])}

            recs = {}
            for rname, croot, ehash in RULE_SETS:
                rec = _run_one_checker(rname, croot, ehash, cid, ctype, spec, gap, nu)
                recs[rname] = rec
                n_runs += 1
                rep = rec["report"]
                v = (rep.get("verdict") or {}).get("verdict")
                si = (rep.get("convergence") or {}).get("safe_interval")
                es = rep.get("edge_status")
                feat_ok = (rep.get("feature") or {}).get("passed")
                res_pass = all(bool(rv.get("passed")) for rv in (rep.get("resolutions") or {}).values())
                print(
                    f"  [{cid} {ctype} {rname:13s}] verdict={str(v):12s} counts_ok={str(res_pass):5s} "
                    f"feat={str(feat_ok):5s} edge_status={str(es):10s} safe={si} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

            par = _check_raw_parity(recs["released_v020"], recs["revised_T22"])
            parity_rows.append({"cell_id": cid, "claim_type": ctype, **par})

    summary = {
        "stage": "Stage3_Live_Checkers",
        "n_runs_completed": n_runs,
        "all_raw_parity_ok": all(r["parity_ok"] for r in parity_rows),
        "max_raw_edge_diff_overall": max((r["max_raw_edge_diff"] for r in parity_rows), default=0.0),
        "parity_rows": parity_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    c08.save_checkpoint_atomic(CK_DIR / "stage3_summary.json", summary)
    print(
        f"=== Stage 3 COMPLETE: {n_runs} runs, all_raw_parity_ok={summary['all_raw_parity_ok']}, "
        f"max_edge_diff={summary['max_raw_edge_diff_overall']:.2e}, t={summary['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
