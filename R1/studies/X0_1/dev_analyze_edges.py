"""Inspect ALL development + T08 gap-edge sequences and their ground-truth references."""
from __future__ import annotations
import csv
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(r"C:\AI\AgenticMetamaterials")
WORK = ROOT / "ADES_R1/revision_round1/work"
T22_CODE = WORK / "tasks/T22/frozen_code"
sys.path.insert(0, str(T22_CODE))
from amm import bloch, certify, edge_projection

TPMS_CACHE = json.loads((WORK / "tasks/T06/outputs/tpms_feature_cache.json").read_text())

def fast_feat(spec, n, mv=3.0):
    sp = edge_projection.normalize_spec(spec)
    if sp.get("family") == "tpms":
        sz = float(TPMS_CACHE[certify.spec_hash(sp)]["new_size"])
        return dict(size=sz, n=n, voxels=sz*n, min_voxels=mv, passed=(sz*n >= mv))
    fc = edge_projection.parametric_feature_check(sp, n, mv)
    return fc if fc is not None else certify.feature_check(sp, n, mv)

def fit_p_unbounded(ns, f):
    h = [1.0/n for n in ns]
    d12, d23 = f[1]-f[0], f[2]-f[1]
    if d12 == 0 or d23 == 0 or d12 * d23 < 0:
        return None, None
    ratio = d23 / d12
    r0 = math.log(h[1]/h[2]) / math.log(h[0]/h[1])
    if ratio >= r0:
        return ratio, -1.0  # slower than log / accelerating
    # solve in [1e-4, 50]
    def g(p): return (h[1]**p - h[2]**p)/(h[0]**p - h[1]**p) - ratio
    lo, hi = 1e-4, 50.0
    glo, ghi = g(lo), g(hi)
    if glo * ghi > 0:
        return ratio, 99.0
    for _ in range(100):
        mid = 0.5*(lo+hi)
        gm = g(mid)
        if glo*gm > 0: lo, glo = mid, gm
        else: hi, ghi = mid, gm
    return ratio, 0.5*(lo+hi)

def collect_referenced_cases():
    cases = []
    # 1. T08 12 cells (all have Q2 m4 + Q2 ext)
    t08_cells = json.loads((WORK / "tasks/T08/per_cell_summary.json").read_text())["rows"]
    t08_q2 = json.loads((WORK / "tasks/T08/q2_references.json").read_text())
    for row in t08_cells:
        cid = row["cell_id"]
        rep = json.loads((WORK / f"tasks/T08/checkpoints/stage3_checkers/revised_T22_{cid}_P.json").read_text())["report"]
        conv = rep["convergence"]
        edges = {int(k): tuple(v) for k, v in conv["edges"].items()}
        ph = conv.get("phase_edges") or []
        spec = {"family": "resonator", "kind": "cube_bars", "params": {"c": row["c"], "w": row["w"]}}
        feat = fast_feat(spec, max(edges))
        # also get h_dof ext/u
        q2c = t08_q2["cells"][cid] if "cells" in t08_q2 else t08_q2[cid]
        cases.append({
            "group": "T08", "id": cid, "stratum": row["stratum"], "spec": spec,
            "voxels": feat["voxels"], "feat_passed": feat["passed"],
            "edges": edges, "phase_edges": ph,
            "claim_P": (row["claim_P_f_lo"], row["claim_P_f_hi"]),
            "claim_F": (row["claim_F_f_lo"], row["claim_F_f_hi"]),
            "ref_lo": row["q2_ext_lo_geom"], "u_lo": row["q2_u_lo_geom"], "m4_lo": row["q2_m4_lo"],
            "ref_hi": row["q2_ext_hi_geom"], "u_hi": row["q2_u_hi_geom"], "m4_hi": row["q2_m4_hi"],
            "ref_qualified": row["reference_qualified"],
        })

    # 2. T03 4 synchronized Q2 references (check which cells)
    t03_q2 = json.loads((WORK / "tasks/T03/q2_references.json").read_text())
    # 3. DOLFINx 8 FE cases (5 exact + 3 shared-voxel)
    for p in sorted((ROOT / "results/verification/dolfinx").glob("*.json")):
        d = json.loads(p.read_text())
        edges = {int(k): tuple(v) for k, v in d["amm_edges"].items()}
        feat = fast_feat(d["spec"], max(edges))
        cases.append({
            "group": f"dfx_{d['model']}", "id": d["case"], "stratum": d["model"], "spec": d["spec"],
            "voxels": feat["voxels"], "feat_passed": feat["passed"],
            "edges": edges, "phase_edges": d["amm_phase_edges"],
            "claim_P": tuple(d["claim"]), "claim_F": None,
            "ref_lo": d["ref_lo"].get("ext", d["ref_lo"].get("R")), "u_lo": d["ref_lo"]["u"], "m4_lo": None,
            "ref_hi": d["ref_hi"].get("ext", d["ref_hi"].get("R")), "u_hi": d["ref_hi"]["u"], "m4_hi": None,
            "ref_qualified": True,
        })

    # 4. v1b Q2 finite-cell 4 gap cases
    v1b_cells = json.loads((ROOT / "results/verification/v1b/cells.json").read_text())["cells"]
    for c in v1b_cells:
        cmp_d = json.loads((ROOT / f"results/verification/v1b/compare_{c['id']}.json").read_text())
        if "gap" not in cmp_d:
            continue
        gp = cmp_d["gap"]
        edges = {int(k): tuple(v) for k, v in gp["amm_edges"].items()}
        feat = fast_feat(c["spec"], max(edges))
        cases.append({
            "group": "v1b_q2", "id": c["id"], "stratum": c["spec"]["kind"], "spec": c["spec"],
            "voxels": feat["voxels"], "feat_passed": feat["passed"],
            "edges": edges, "phase_edges": gp["amm_phase_edges"],
            "claim_P": tuple(gp["claim"]), "claim_F": None,
            "ref_lo": gp["ref_lo"]["R"], "u_lo": gp["ref_lo"]["u"], "m4_lo": None,
            "ref_hi": gp["ref_hi"]["R"], "u_hi": gp["ref_hi"]["u"], "m4_hi": None,
            "ref_qualified": True,
        })

    # 5. V21 held-out 10 cells (those with edges) + replace with T03 sync Q2 where available!
    v21_res = json.loads((ROOT / "results/verification/v21_heldout/results.json").read_text())
    for cid, c in sorted(v21_res["cells"].items()):
        for cl_id in ("A", "B"):
            cert = json.loads((ROOT / f"results/verification/v21_heldout/certs/{cid}_{cl_id}.json").read_text())
            bl = cert["blocks"]["bloch"]
            conv = bl.get("convergence") or {}
            if len(conv.get("edges") or {}) < 3:
                continue
            edges = {int(k): tuple(v) for k, v in conv["edges"].items()}
            feat = fast_feat(c["spec"], max(edges))
            cases.append({
                "group": "v21_ho", "id": f"{cid}_{cl_id}", "stratum": c["claims"][cl_id]["truth"], "spec": c["spec"],
                "voxels": feat["voxels"], "feat_passed": feat["passed"],
                "edges": edges, "phase_edges": conv.get("phase_edges") or [],
                "claim_P": tuple(c["claims"][cl_id]["claim"]) if c["claims"][cl_id]["truth"] == "true" else None,
                "claim_F": tuple(c["claims"][cl_id]["claim"]) if c["claims"][cl_id]["truth"] == "false" else None,
                "ref_lo": c["ref_lo"]["ext"], "u_lo": c["ref_lo"]["u"], "m4_lo": None,
                "ref_hi": c["ref_hi"]["ext"], "u_hi": c["ref_hi"]["u"], "m4_hi": None,
                "ref_qualified": True,
            })

    # 6. T03 synchronized Q2 cells: check keys
    print("T03 q2_references keys:", list(t03_q2.keys()) if isinstance(t03_q2, dict) else type(t03_q2))
    if isinstance(t03_q2, dict) and "cells" in t03_q2:
        print("  T03 cells:", list(t03_q2["cells"].keys()))
    return cases

cases = collect_referenced_cases()
print(f"\nLoaded {len(cases)} referenced gap cases.")
print(f"{'Group':<10} {'ID':<14} {'vox':>5} {'side':>4} {'dir':>7} {'ratio':>7} {'p_unb':>6} {'|d12|/P':>7} {'|d23|/P':>7} {'f40-R':>9} {'f40-m4':>9} {'R':>8} {'2u':>8} {'P':>8} {'d23':>9}")
for c in cases:
    if not c["feat_passed"] and c["group"] != "v21_ho":
        continue
    ns = sorted(c["edges"])[-3:]
    for idx, side in [(0, "lo"), (1, "hi")]:
        f = [c["edges"][n][idx] for n in ns]
        ph = [e[idx] for e in c["phase_edges"]] if c["phase_edges"] else []
        P = max(ph) - min(ph) if ph else 0.0
        d12, d23 = f[1]-f[0], f[2]-f[1]
        toward = d12*d23 > 0 and (d23 > 0 if side == "lo" else d23 < 0)
        away = d12*d23 > 0 and not toward
        dstr = "TOWARD" if toward else ("AWAY" if away else "NONMONO")
        ratio, p_unb = fit_p_unbounded(ns, f)
        r_s = f"{ratio:.3f}" if ratio is not None else "  ---"
        p_s = f"{p_unb:.2f}" if p_unb is not None else "  ---"
        R = c[f"ref_{side}"]
        u = c[f"u_{side}"]
        m4 = c[f"m4_{side}"]
        m4_s = f"{f[2]-m4:+.6f}" if m4 is not None else "      ---"
        print(f"{c['group']:<10} {c['id']:<14} {c['voxels']:5.2f} {side:>4} {dstr:>7} {r_s:>7} {p_s:>6} "
              f"{(abs(d12)/P if P else 999):7.2f} {(abs(d23)/P if P else 999):7.2f} "
              f"{f[2]-R:+9.6f} {m4_s:>9} {R:8.5f} {2*u:8.5f} {P:8.5f} {d23:+9.6f}")
