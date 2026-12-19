"""Compute 3-resolution phase edges {0.0, 0.25, 0.5} on all 11 resolved n=(20,30,40)
referenced development gap tasks (5 dfx_exact, 2 dfx_fcm/v1b, 1 v1b thin_sl, 3 resolved v21_ho),
with atomic per-task checkpointing under tasks/X0_1/dev_mp3_refs.json."""
from __future__ import annotations
import json
import os
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\AI\AgenticMetamaterials")
WORK = ROOT / "ADES_R1/revision_round1/work"
T22_CODE = WORK / "tasks/T22/frozen_code"
sys.path.insert(0, str(T22_CODE))
from amm import bloch, fem, geometry

TARGET_KEYS = [
    "10147194b6d8ac3b", # dfx_exact cb_c0.5_w0.2_nu0.3
    "a41b590f6ebfed05", # dfx_exact cb_c0.6_w0.2_nu0.342
    "de154afae14c854b", # dfx_exact cb_c0.6_w0.3_nu0.3
    "83fc845904ef21c1", # dfx_exact cb_c0.7_w0.3_nu0.3
    "5d3e527584e08c4e", # dfx_exact cb_c0.8_w0.3_nu0.3
    "a73c3d65139dd033", # dfx_fcm/v1b strut_bcc
    "655064457e4c1722", # dfx_fcm/v1b tpms_schwarzp
    "84fec42c09a37d9e", # v1b thin_sl_c0.357_w0.109
    "8846f4d658d37434", # v21_ho c0.5515_w0.2001
    "c97d7818ccef5e2e", # v21_ho c0.6853_w0.2222
    "8befc22b96027f2e", # v21_ho c0.6875_w0.2229
]

def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def main():
    ep = json.loads((WORK / "tasks/T06/outputs/gap_extra_phases_all.json").read_text())
    out_path = WORK / "tasks/X0_1/dev_mp3_refs.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    t0_all = time.perf_counter()
    for key in TARGET_KEYS:
        if key in results:
            print(f"[SKIP cached] {key} {ep[key]['row_labels'][0]}", flush=True)
            continue
        item = ep[key]
        spec = item["spec"]
        nu = float(item["nu"])
        claim = tuple(item["claim"])
        k_lo_list = [np.asarray(k, float) * np.pi for k in item["edge_k_kept"]["lo"]]
        k_hi_list = [np.asarray(k, float) * np.pi for k in item["edge_k_kept"]["hi"]]
        ks = np.vstack(k_lo_list + k_hi_list)
        idx_lo = list(range(len(k_lo_list)))
        idx_hi = list(range(len(k_lo_list), len(k_lo_list) + len(k_hi_list)))

        ns = (20, 30, 40)
        phases = (0.0, 0.25, 0.5)
        res = {}
        t0_c = time.perf_counter()
        for n in ns:
            res[str(n)] = {}
            for ph in phases:
                if n == 30:
                    # Use stored exact phase_edges_0_25_50 to save time and ensure exact parity!
                    idx_p = phases.index(ph)
                    pe = item["stored_phase_edges_0_25_50"][idx_p]
                    res[str(n)][str(ph)] = [float(pe[0]), float(pe[1]), 0.0]
                    continue
                t0 = time.perf_counter()
                cov, sub, _ = geometry.design_cell(spec, n, phase=ph)
                mesh = fem.build_mesh(cov, sub=sub, nu=nu)
                lo_e, hi_e = bloch._edges_at(mesh, ks, idx_lo, idx_hi, claim[0], claim[1])
                res[str(n)][str(ph)] = [float(lo_e), float(hi_e), round(time.perf_counter() - t0, 2)]

        results[key] = {
            "key": key, "row_labels": item["row_labels"], "spec": spec, "nu": nu,
            "claim": list(claim), "all_phases": res, "elapsed_s": round(time.perf_counter() - t0_c, 1),
        }
        atomic_write_json(out_path, results)
        lbl = item["row_labels"][0]
        for idx, side in [(0, "lo"), (1, "hi")]:
            ms = [float(np.mean([res[str(n)][str(p)][idx] for p in phases])) for n in ns]
            Ps = [float(max(res[str(n)][str(p)][idx] for p in phases) - min(res[str(n)][str(p)][idx] for p in phases)) for n in ns]
            d12, d23 = ms[1]-ms[0], ms[2]-ms[1]
            p_fit = bloch._order([1/20, 1/30, 1/40], ms)
            print(f"{lbl:<42} {side}: m={[round(x,5) for x in ms]} r={(d23/d12 if d12 else 0):+.3f} p={round(p_fit,2) if p_fit else None} P={[round(x,4) for x in Ps]}", flush=True)
    print(f"\nAll 11 tasks finished in {time.perf_counter()-t0_all:.1f}s -> {out_path}")

if __name__ == "__main__":
    main()
