"""Task X0_1 Stage 3: Live Isolated Checker Execution (revised_T22 vs revised_X0_1).

Runs all 18 frozen (cell, claim) pairs live through both:
  - revised_T22  (tasks/T22/frozen_code/,  checker_hash 1eec0718a004752a)
  - revised_X0_1 (tasks/X0_1/frozen_code/, checker_hash 75450a6de4efa47a)
strictly sequentially (1 GPU job at a time), passing ONLY blinded (spec, gap, nu) inputs,
checkpointing every individual run atomically, and verifying exact raw-solve parity on
counted resolutions, adversarial k-points, and non-crossed edges.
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
X01_DIR = Path(__file__).resolve().parent
if str(X01_DIR) not in sys.path:
    sys.path.insert(0, str(X01_DIR))

import x01_core as cx  # noqa: E402

CLAIMS_PATH = cx.X01_DIR / "checkpoints" / "claims_frozen.json"
CK_DIR = cx.X01_DIR / "checkpoints" / "stage3_checkers"
WORKER_SCRIPT = cx.X01_DIR / "_checker_worker.py"
PYTHON_EXE = sys.executable

RULE_SETS = [
    ("revised_T22", cx.T22_FROZEN_CODE, cx.EXPECTED_T22_CHECKER_HASH),
    ("revised_X0_1", cx.X01_FROZEN_CODE, cx.EXPECTED_X01_CHECKER_HASH),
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
    ex = cx.load_checkpoint(out_path)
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
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [PYTHON_EXE, "-B", str(WORKER_SCRIPT)],
        input=json.dumps(payload),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        cwd=str(cx.X01_DIR),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Checker worker failed for {rule_set} {cid} {claim_type} (rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    rec = json.loads(proc.stdout)
    rec["cell_id"] = cid
    rec["claim_type"] = claim_type
    cx.save_checkpoint_atomic(out_path, rec)
    return rec


def _check_raw_parity(t22_rec: dict[str, Any], x01_rec: dict[str, Any]) -> dict[str, Any]:
    r1 = t22_rec["report"]
    r2 = x01_rec["report"]

    res1 = r1.get("resolutions") or {}
    res2 = r2.get("resolutions") or {}
    assert set(res1.keys()) == set(res2.keys()), f"resolutions keys mismatch: {res1.keys()} vs {res2.keys()}"
    for rk in res1:
        assert res1[rk].get("ndof") == res2[rk].get("ndof")
        assert res1[rk].get("passed") == res2[rk].get("passed")
        assert res1[rk].get("n_failures") == res2[rk].get("n_failures")
        assert res1[rk].get("numerically_sane") == res2[rk].get("numerically_sane")

    adv1 = (r1.get("adversarial") or {}).get("ks")
    adv2 = (r2.get("adversarial") or {}).get("ks")
    assert adv1 == adv2, f"adversarial ks mismatch: {adv1} vs {adv2}"
    assert t22_rec.get("adversarial_ks_rad_exact") == x01_rec.get("adversarial_ks_rad_exact")

    c1 = r1.get("convergence") or {}
    c2 = r2.get("convergence") or {}
    e1 = c1.get("edges") or {}
    e2 = c2.get("edges") or {}
    assert set(e1.keys()) == set(e2.keys()), f"edge resolutions mismatch: {e1.keys()} vs {e2.keys()}"
    max_edge_diff = 0.0
    x01_count_crossings = []
    for ek in e1:
        for side_i in (0, 1):
            v1, v2 = e1[ek][side_i], e2[ek][side_i]
            if v1 is not None and v2 is not None:
                max_edge_diff = max(max_edge_diff, abs(float(v1) - float(v2)))
            elif v1 is not None and v2 is None:
                x01_count_crossings.append(f"n={ek}:side={side_i}")
            elif v1 is None and v2 is not None:
                raise RuntimeError(f"Unexpected None in T22 but non-None in X0_1 at n={ek} side={side_i}")

    pe1 = c1.get("phase_edges") or []
    pe2 = c2.get("phase_edges") or []
    assert len(pe1) == len(pe2)
    for pi, (row1, row2) in enumerate(zip(pe1, pe2)):
        for side_i in (0, 1):
            v1, v2 = row1[side_i], row2[side_i]
            if v1 is not None and v2 is not None:
                max_edge_diff = max(max_edge_diff, abs(float(v1) - float(v2)))
            elif v1 is not None and v2 is None:
                x01_count_crossings.append(f"ph30[{pi}]:side={side_i}")

    if max_edge_diff > 1e-12:
        raise RuntimeError(f"Raw edge parity violation: max_edge_diff={max_edge_diff}")
    return {
        "parity_ok": True,
        "max_raw_edge_diff": max_edge_diff,
        "x01_count_crossings_detected": x01_count_crossings,
        "identical_adversarial_ks": True,
        "identical_resolutions": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    cx.verify_frozen_contracts()
    claims_data = cx.load_checkpoint(CLAIMS_PATH)
    if claims_data is None:
        raise RuntimeError(f"Missing frozen claims file: {CLAIMS_PATH}")

    CK_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Task X0_1 Stage 3: Live Isolated Checker Execution (36 bloch_block runs) ===", flush=True)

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
                print(f"  [{cid} {ctype}] No claim generated -> skipping", flush=True)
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
                    f"  [{cid} {ctype} {rname:<12}] verdict={str(v):<12} counts_ok={str(res_pass):<5} "
                    f"feat={str(feat_ok):<5} edge_status={str(es):<10} safe={si} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

            pinfo = _check_raw_parity(recs["revised_T22"], recs["revised_X0_1"])
            parity_rows.append({"cell_id": cid, "claim_type": ctype, **pinfo})

    summary = {
        "n_runs_completed": n_runs,
        "all_raw_parity_ok": all(r["parity_ok"] for r in parity_rows),
        "max_raw_edge_diff_overall": max((r["max_raw_edge_diff"] for r in parity_rows), default=0.0),
        "parity_rows": parity_rows,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    cx.save_checkpoint_atomic(CK_DIR / "stage3_summary.json", summary)
    print(
        f"=== Stage 3 COMPLETE: {n_runs} runs, all_raw_parity_ok={summary['all_raw_parity_ok']}, "
        f"max_edge_diff={summary['max_raw_edge_diff_overall']:.2e}, t={summary['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
