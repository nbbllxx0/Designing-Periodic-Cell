"""Evaluate ALL 19 resolved exact-FE/Q2 cells (8 T08 + 5 dfx_exact + 2 dfx_fcm + 1 v1b + 3 v21_ho)
under 3-resolution phase-averaged gap-edge guard rules, comparing:
  - equal weights (1/3, 1/3, 1/3) vs periodic trapezoidal weights (1/4, 1/2, 1/4)
  - p_max in {1.0, 1.5, 2.0}
  - phase spread agg in {P_finest, P_max23, P_max_all}
  - span13_floor True vs False
  - abstention criteria for excessive phase sensitivity / inconsistent refinement
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\AI\AgenticMetamaterials")
WORK = ROOT / "ADES_R1/revision_round1/work"
sys.path.insert(0, str(WORK / "tasks/T22/frozen_code"))
from amm import bloch

t08_mp = json.loads((WORK / "tasks/X0_1/dev_multiphase3.json").read_text())
ref_mp = json.loads((WORK / "tasks/X0_1/dev_mp3_refs.json").read_text())
q2_all = json.loads((WORK / "tasks/T08/q2_references.json").read_text())
q2_cells = q2_all["cells"] if "cells" in q2_all else q2_all
per_cell = {r["cell_id"]: r for r in json.loads((WORK / "tasks/T08/per_cell_summary.json").read_text())["rows"]}

# Load reference values for the 11 dev_mp3_refs tasks
dfx_map = {d["case"]: d for d in (json.loads(p.read_text()) for p in (ROOT / "results/verification/dolfinx").glob("*.json"))}
v1b_cells = json.loads((ROOT / "results/verification/v1b/cells.json").read_text())["cells"]
v1b_map = {c["id"]: json.loads((ROOT / f"results/verification/v1b/compare_{c['id']}.json").read_text())["gap"]
           for c in v1b_cells if "gap" in json.loads((ROOT / f"results/verification/v1b/compare_{c['id']}.json").read_text())}
v21_res = json.loads((ROOT / "results/verification/v21_heldout/results.json").read_text())["cells"]

# Assemble unified 19-cell list
all_cases = []
for cid in sorted(t08_mp):
    c = t08_mp[cid]
    pc = per_cell[cid]
    q2f = q2_cells[cid]["fits"]
    all_cases.append({
        "group": "T08", "id": cid, "stratum": pc["stratum"],
        "claim_P": tuple(c["claim"]), "claim_F": (pc["claim_F_f_lo"], pc["claim_F_f_hi"]),
        "truth_P": "true",
        "all_phases": c["all_phases"],
        "m4_lo": c["q2_m4"][0], "m4_hi": c["q2_m4"][1],
        "refs_lo": [(q2f["h_geom"]["lo"]["central"]["ext"], q2f["h_geom"]["lo"]["central"]["u"]),
                    (q2f["h_dof"]["lo"]["central"]["ext"], q2f["h_dof"]["lo"]["central"]["u"])],
        "refs_hi": [(q2f["h_geom"]["hi"]["central"]["ext"], q2f["h_geom"]["hi"]["central"]["u"]),
                    (q2f["h_dof"]["hi"]["central"]["ext"], q2f["h_dof"]["hi"]["central"]["u"])],
    })

for key, item in ref_mp.items():
    lbl = item["row_labels"][0]
    grp, nm = lbl.split("::")
    if grp == "dolfinx_8_gap":
        d = dfx_map[nm]
        m4_hi = d.get("upper_bounds_over_sampled_k", {}).get("hi_upper_bound")
        all_cases.append({
            "group": f"dfx_{d['model']}", "id": nm, "stratum": d["model"],
            "claim_P": tuple(item["claim"]), "claim_F": None, "truth_P": "true",
            "all_phases": item["all_phases"], "m4_lo": None, "m4_hi": m4_hi,
            "refs_lo": [(d["ref_lo"].get("ext", d["ref_lo"].get("R")), d["ref_lo"]["u"])],
            "refs_hi": [(d["ref_hi"].get("ext", d["ref_hi"].get("R")), d["ref_hi"]["u"])],
        })
    elif grp == "finite_cell_v1b_gap":
        gp = v1b_map[nm]
        all_cases.append({
            "group": "v1b_q2", "id": nm, "stratum": "v1b",
            "claim_P": tuple(item["claim"]), "claim_F": None, "truth_P": "true",
            "all_phases": item["all_phases"], "m4_lo": None, "m4_hi": None,
            "refs_lo": [(gp["ref_lo"]["R"], gp["ref_lo"]["u"])],
            "refs_hi": [(gp["ref_hi"]["R"], gp["ref_hi"]["u"])],
        })
    elif grp == "heldout_10_gap":
        cid_ho = nm[:-2]
        cl_id = nm[-1]
        c = v21_res[cid_ho]
        truth = c["claims"][cl_id]["truth"]
        all_cases.append({
            "group": "v21_ho", "id": nm, "stratum": truth,
            "claim_P": tuple(item["claim"]) if truth == "true" else None,
            "claim_F": tuple(item["claim"]) if truth == "false" else None,
            "truth_P": truth,
            "all_phases": item["all_phases"], "m4_lo": None, "m4_hi": None,
            "refs_lo": [(c["ref_lo"]["ext"], c["ref_lo"]["u"])],
            "refs_hi": [(c["ref_hi"]["ext"], c["ref_hi"]["u"])],
        })

def guard_mp3(ns, per_n_vals, safety, side, weights=(0.25, 0.5, 0.25), p_max=1.0, span13=True, phase_agg="P_max23", p_min=0.25, p_upper=8.0, p_ratio_veto=None):
    h = [1.0 / n for n in ns]
    w = np.asarray(weights, float)
    w = w / w.sum()
    m = [float(np.dot(w, v)) for v in per_n_vals]
    Ps = [float(max(v) - min(v)) for v in per_n_vals]
    allv = [x for v in per_n_vals for x in v]
    P = Ps[-1] if phase_agg == "P_finest" else (max(Ps[1], Ps[2]) if phase_agg == "P_max23" else max(Ps))

    sgn = 1 if side == "lo" else -1
    d12, d23 = m[1] - m[0], m[2] - m[1]
    d13 = m[2] - m[0]
    toward = d12 * d23 > 0 and (d23 > 0 if side == "lo" else d23 < 0)
    noise = P > 0 and abs(d12) <= safety * P and abs(d23) <= safety * P

    # Optional phase-spread sanity veto (e.g. if P at finest exceeds some fraction of m, or P_finest > k * P_mid?)
    if p_ratio_veto is not None and Ps[1] > 0 and Ps[2] > p_ratio_veto * Ps[1] and abs(d23) < Ps[2]:
        return None, dict(p=None, P=P, branch="abstain_phase_growth")

    p = None
    if d12 != 0 and d23 != 0 and d12 * d23 > 0:
        ratio = d23 / d12
        g = lambda x: (h[1]**x - h[2]**x) / (h[0]**x - h[1]**x) - ratio
        glo, ghi = g(p_min), g(p_upper)
        if glo == 0: p = p_min
        elif ghi == 0: p = p_upper
        elif glo * ghi < 0:
            lo_b, hi_b = p_min, p_upper
            for _ in range(100):
                mid = 0.5 * (lo_b + hi_b)
                gm = g(mid)
                if gm == 0 or (hi_b - lo_b) <= 1e-14:
                    p = mid; break
                if glo * gm > 0: lo_b, glo = mid, gm
                else: hi_b, ghi = mid, gm
            else:
                p = 0.5 * (lo_b + hi_b)

    if p is not None:
        pu = min(p, p_max)
        r23 = h[2]**pu / (h[1]**pu - h[2]**pu)
        r13 = h[2]**pu / (h[0]**pu - h[2]**pu)
        e23 = abs(d23) * r23
        e13 = abs(d13) * r13
        e_fit = max(e23, e13) if span13 else e23
        ext = m[2] + (1 if d23 > 0 else -1) * e_fit
        err = e_fit + P
        branch = "order-fit"
    elif noise and not toward:
        ext, err = m[2], max(abs(d23), P)
        branch = "noise"
    elif noise:
        return None, dict(p=None, P=P, branch="abstain_toward_no_order")
    else:
        return None, dict(p=None, P=P, branch="abstain_not_convergent")

    cands = list(allv) + [ext + sgn * safety * err, m[2] + sgn * safety * P]
    safe = max(cands) if side == "lo" else min(cands)
    return safe, dict(p=p, pu=(min(p, p_max) if p else None), ext=ext, err=err, P=P, Ps=Ps, m=m, branch=branch)

def grade(s, R, u, side):
    if s is None: return "W"
    if side == "lo":
        return "S" if s >= R + 2*u else ("M" if s >= R - 2*u else "U")
    return "S" if s <= R - 2*u else ("M" if s <= R + 2*u else "U")

# First print comparison of equal vs trap weights on the 19 cases!
print("=== WEIGHTS COMPARISON: EQUAL (1/3,1/3,1/3) vs TRAP (1/4,1/2,1/4) ===")
for c in all_cases:
    for idx, side in [(0, "lo"), (1, "hi")]:
        per = [[c["all_phases"][str(n)][str(ph)][idx] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        me = [float(np.mean(v)) for v in per]
        mt = [float(0.25*v[0]+0.5*v[1]+0.25*v[2]) for v in per]
        pe = bloch._order([1/20, 1/30, 1/40], me)
        pt = bloch._order([1/20, 1/30, 1/40], mt)
        if (pe is None) != (pt is None) or c["group"] in ("T08", "v21_ho"):
            re = (me[2]-me[1])/(me[1]-me[0]) if me[1]!=me[0] else 0
            rt = (mt[2]-mt[1])/(mt[1]-mt[0]) if mt[1]!=mt[0] else 0
            print(f"  {c['group']:<9} {c['id']:<28} {side}: eq(r={re:+.3f}, p={round(pe,2) if pe else None}) | trap(r={rt:+.3f}, p={round(pt,2) if pt else None})")

print("\n=== FULL 19-CELL SUMMARY ACROSS CANDIDATE CONFIGS ===")
configs = [
    ("eq_p2_Pfin",    dict(weights=(1,1,1), p_max=2.0, phase_agg="P_finest", span13=True)),
    ("eq_p2_P23",     dict(weights=(1,1,1), p_max=2.0, phase_agg="P_max23",  span13=True)),
    ("eq_p1.5_P23",   dict(weights=(1,1,1), p_max=1.5, phase_agg="P_max23",  span13=True)),
    ("eq_p1_Pfin",    dict(weights=(1,1,1), p_max=1.0, phase_agg="P_finest", span13=True)),
    ("eq_p1_P23",     dict(weights=(1,1,1), p_max=1.0, phase_agg="P_max23",  span13=True)),
    ("trap_p2_Pfin",  dict(weights=(1,2,1), p_max=2.0, phase_agg="P_finest", span13=True)),
    ("trap_p2_P23",   dict(weights=(1,2,1), p_max=2.0, phase_agg="P_max23",  span13=True)),
    ("trap_p1.5_P23", dict(weights=(1,2,1), p_max=1.5, phase_agg="P_max23",  span13=True)),
    ("trap_p1_Pfin",  dict(weights=(1,2,1), p_max=1.0, phase_agg="P_finest", span13=True)),
    ("trap_p1_P23",   dict(weights=(1,2,1), p_max=1.0, phase_agg="P_max23",  span13=True)),
]

print(f"{'Config':<15} | {'m4U':>3} {'U/M/S':>9} {'min2u':>6} {'Facc':>4} | {'T08(S2)':>9} {'DFX_ex':>6} {'DFX_fc':>6} {'v1b':>4} {'v21T':>4}")
print("-" * 85)
for cname, kw in configs:
    m4U = 0; nU = 0; nM = 0; nS = 0; min2u = 1e9; Facc = 0
    yld = {"T08": 0, "S2": 0, "dfx_exact": 0, "dfx_fcm": 0, "v1b_q2": 0, "v21_ho": 0}
    for c in all_cases:
        per_lo = [[c["all_phases"][str(n)][str(ph)][0] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        per_hi = [[c["all_phases"][str(n)][str(ph)][1] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        sl, _ = guard_mp3([20, 30, 40], per_lo, 2.0, "lo", **kw)
        sh, _ = guard_mp3([20, 30, 40], per_hi, 2.0, "hi", **kw)
        if sl is not None and sh is not None and sl >= sh:
            sl, sh = None, None
        if sh is not None and c["m4_hi"] is not None and sh > c["m4_hi"]:
            m4U += 1
        lo_gs = [grade(sl, R, u, "lo") for R, u in c["refs_lo"]]
        hi_gs = [grade(sh, R, u, "hi") for R, u in c["refs_hi"]]
        for gs in (lo_gs, hi_gs):
            if "U" in gs: nU += 1
            elif "M" in gs: nM += 1
            elif all(g == "S" for g in gs): nS += 1
        if sl is not None:
            for R, u in c["refs_lo"]: min2u = min(min2u, (sl - R) / (2*u))
        if sh is not None:
            for R, u in c["refs_hi"]: min2u = min(min2u, (R - sh) / (2*u))
        if c["claim_F"] is not None and sl is not None and sh is not None:
            if c["claim_F"][0] >= sl and c["claim_F"][1] <= sh:
                Facc += 1
        if c["claim_P"] is not None and sl is not None and sh is not None:
            cert = (c["claim_P"][0] >= sl and c["claim_P"][1] <= sh)
            both_S = all(g == "S" for g in lo_gs + hi_gs) and (c["m4_hi"] is None or sh <= c["m4_hi"])
            if cert and both_S:
                yld[c["group"]] += 1
                if c["group"] == "T08" and c["stratum"] == "S2_above":
                    yld["S2"] += 1
    print(f"{cname:<15} | {m4U:3d} {nU:2d}/{nM:2d}/{nS:2d}  {min2u:6.2f} {Facc:4d} | "
          f"{yld['T08']}/8({yld['S2']}/4)  {yld['dfx_exact']}/5    {yld['dfx_fcm']}/2   {yld['v1b_q2']}/1  {yld['v21_ho']}/1")
