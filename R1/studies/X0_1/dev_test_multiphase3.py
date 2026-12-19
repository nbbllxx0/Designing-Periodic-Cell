"""Quick diagnostic: compute phases {0, 0.25, 0.5} at ALL 3 resolutions n=(20,30,40)
on the 8 resolved T08 cells (P05-P12) and the 5 dfx_exact cells (strictly read-only
development data, output saved to tasks/X0_1/dev_multiphase3.json)."""
from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\AI\AgenticMetamaterials")
WORK = ROOT / "ADES_R1/revision_round1/work"
T22_CODE = WORK / "tasks/T22/frozen_code"
sys.path.insert(0, str(T22_CODE))
from amm import bloch, certify, fem, geometry

def edges_for_cell_all_phases(spec, nu, claim, ks, idx_lo, idx_hi, ns=(20, 30, 40), phases=(0.0, 0.25, 0.5)):
    out = {}
    for n in ns:
        out[str(n)] = {}
        for ph in phases:
            t0 = time.perf_counter()
            cov, sub, info = geometry.design_cell(spec, n, phase=ph)
            mesh = fem.build_mesh(cov, sub=sub, nu=nu)
            lo_e, hi_e = bloch._edges_at(mesh, ks, idx_lo, idx_hi, claim[0], claim[1])
            out[str(n)][str(ph)] = [lo_e, hi_e, round(time.perf_counter() - t0, 2)]
    return out

def get_k_indices(rep):
    """Reconstruct exact ks and top-2 k indices from stored T08 checker report."""
    # From bloch.certify_gap: ks = [kpath(4), ibz_interior(10, 0), extra_ks]
    ks_path, _ = bloch.kpath(4)
    extra = np.asarray(rep.get("adversarial", {}).get("ks", []), float)
    parts = [ks_path, bloch.ibz_interior(10, 0)]
    if len(extra):
        parts.append(extra)
    ks = np.vstack(parts)
    # Match stored edge_search k_lo, k_hi at n=30 (rounded to 4 decimals in units of pi)
    es30 = rep["convergence"]["edge_search"]["30"]
    k_lo_t = np.asarray(es30["k_lo"], float) * np.pi
    k_hi_t = np.asarray(es30["k_hi"], float) * np.pi
    i_lo = int(np.argmin(np.linalg.norm(ks - k_lo_t[None, :], axis=1)))
    i_hi = int(np.argmin(np.linalg.norm(ks - k_hi_t[None, :], axis=1)))
    # Also include Gamma, X, M, R just in case (actually exact top-2 is even better; let's check parity with stored phase_edges!)
    return ks, [i_lo], [i_hi]

def main():
    t0_all = time.perf_counter()
    t08_cells = json.loads((WORK / "tasks/T08/per_cell_summary.json").read_text())["rows"]
    results = {}
    for row in t08_cells:
        if not row["feature_passed"]:
            continue
        cid = row["cell_id"]
        rep = json.loads((WORK / f"tasks/T08/checkpoints/stage3_checkers/revised_T22_{cid}_P.json").read_text())["report"]
        spec = {"family": "resonator", "kind": "cube_bars", "params": {"c": row["c"], "w": row["w"]}}
        nu = float(row["nu"])
        claim = (row["claim_P_f_lo"], row["claim_P_f_hi"])
        ks, idx_lo, idx_hi = get_k_indices(rep)
        # Note: stored n=30 phase_edges used top-2 from n=30; let's check parity at n=30 phase=0 and 0.25!
        # Better: include the 4 symmetry vertices + idx_lo/idx_hi? Wait: at n=40, 2 k-points is fast.
        # Let's check stored phase_edges[0] vs our [i_lo]/[i_hi] at n=30 phase 0!
        res = edges_for_cell_all_phases(spec, nu, claim, ks, idx_lo, idx_hi, ns=(20, 30, 40), phases=(0.0, 0.25, 0.5))
        stored_e = rep["convergence"]["edges"]
        stored_ph = rep["convergence"]["phase_edges"]
        # Check parity with stored phase-0 at n=30 and n=40
        p30_err = max(abs(res["30"]["0.0"][0] - stored_e["30"][0]), abs(res["30"]["0.0"][1] - stored_e["30"][1]))
        p40_err = max(abs(res["40"]["0.0"][0] - stored_e["40"][0]), abs(res["40"]["0.0"][1] - stored_e["40"][1]))
        results[cid] = {
            "spec": spec, "nu": nu, "claim": claim,
            "q2_m4": [row["q2_m4_lo"], row["q2_m4_hi"]],
            "q2_ext": [row["q2_ext_lo_geom"], row["q2_ext_hi_geom"]],
            "q2_u": [row["q2_u_lo_geom"], row["q2_u_hi_geom"]],
            "stored_edges": stored_e, "stored_ph30": stored_ph,
            "all_phases": res, "parity_30": p30_err, "parity_40": p40_err,
        }
        # Print phase means at 20, 30, 40!
        for idx, side in [(0, "lo"), (1, "hi")]:
            ms = [float(np.mean([res[str(n)][str(p)][idx] for p in (0.0, 0.25, 0.5)])) for n in (20, 30, 40)]
            Ps = [float(max(res[str(n)][str(p)][idx] for p in (0.0, 0.25, 0.5)) - min(res[str(n)][str(p)][idx] for p in (0.0, 0.25, 0.5))) for n in (20, 30, 40)]
            d12, d23 = ms[1]-ms[0], ms[2]-ms[1]
            p_fit = bloch._order([1/20, 1/30, 1/40], ms)
            print(f"{cid} {side}: means={[round(x,6) for x in ms]} d23/d12={(d23/d12 if d12 else 0):.3f} p_mean={round(p_fit,3) if p_fit else None} "
                  f"P={[round(x,5) for x in Ps]} m4={row['q2_m4_'+side]:.6f} R={row['q2_ext_'+side+'_geom']:.6f} (par40={p40_err:.1e})", flush=True)

    out_path = WORK / "tasks/X0_1/dev_multiphase3.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter()-t0_all:.1f}s -> {out_path}")

if __name__ == "__main__":
    main()
