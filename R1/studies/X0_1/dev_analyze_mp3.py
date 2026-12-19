"""Analyze 3-resolution phase-averaged edge guard formulas on T08 resolved cells (P05-P12)."""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np

WORK = Path(r"C:\AI\AgenticMetamaterials\ADES_R1\revision_round1\work")
sys.path.insert(0, str(WORK / "tasks/T22/frozen_code"))
from amm import bloch

d = json.loads((WORK / "tasks/X0_1/dev_multiphase3.json").read_text())
q2_all = json.loads((WORK / "tasks/T08/q2_references.json").read_text())
q2_cells = q2_all["cells"] if "cells" in q2_all else q2_all
per_cell = {r["cell_id"]: r for r in json.loads((WORK / "tasks/T08/per_cell_summary.json").read_text())["rows"]}

def guard_mp3(ns, per_n_vals, safety, side, p_max=1.0, span13=True, phase_agg="P_finest", p_min=0.25, p_upper=8.0, away_ok=False):
    """Three-resolution phase-averaged gap edge guard.
    per_n_vals: list of 3 lists, one per resolution n1 < n2 < n3, each holding phase values.
    """
    h = [1.0 / n for n in ns]
    m = [float(np.mean(v)) for v in per_n_vals]
    Ps = [float(max(v) - min(v)) for v in per_n_vals]
    allv = [x for v in per_n_vals for x in v]
    if phase_agg == "P_finest":
        P = Ps[-1]
    elif phase_agg == "P_max23":
        P = max(Ps[1], Ps[2])
    elif phase_agg == "P_max_all":
        P = max(Ps)
    else:
        raise ValueError(phase_agg)

    sgn = 1 if side == "lo" else -1
    d12, d23 = m[1] - m[0], m[2] - m[1]
    d13 = m[2] - m[0]
    toward = d12 * d23 > 0 and (d23 > 0 if side == "lo" else d23 < 0)
    away = d12 * d23 > 0 and (d23 < 0 if side == "lo" else d23 > 0)
    noise = P > 0 and abs(d12) <= safety * P and abs(d23) <= safety * P

    # Fit order p in [p_min, p_upper] on phase means m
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
    elif away_ok and away:
        ext, err = m[2], max(abs(d23), P)
        branch = "away-monotone"
    elif noise:
        return None, dict(p=None, P=P, branch="abstain_toward_no_order")
    else:
        return None, dict(p=None, P=P, branch="abstain_not_convergent")

    cands = list(allv) + [ext + sgn * safety * err, m[2] + sgn * safety * P]
    safe = max(cands) if side == "lo" else min(cands)
    return safe, dict(p=p, pu=(min(p, p_max) if p else None), ext=ext, err=err, P=P, branch=branch)

def grade(s, R, u, side):
    if s is None: return "W"
    if side == "lo":
        return "S" if s >= R + 2*u else ("M" if s >= R - 2*u else "U")
    return "S" if s <= R - 2*u else ("M" if s <= R + 2*u else "U")

configs = [
    ("p2_Pfin_sp13",       dict(p_max=2.0, span13=True,  phase_agg="P_finest", away_ok=False)),
    ("p2_P23_sp13",        dict(p_max=2.0, span13=True,  phase_agg="P_max23",  away_ok=False)),
    ("p1_Pfin_sp13",       dict(p_max=1.0, span13=True,  phase_agg="P_finest", away_ok=False)),
    ("p1_P23_sp13",        dict(p_max=1.0, span13=True,  phase_agg="P_max23",  away_ok=False)),
    ("p1.5_P23_sp13",      dict(p_max=1.5, span13=True,  phase_agg="P_max23",  away_ok=False)),
    ("p1_P23_sp13_away",   dict(p_max=1.0, span13=True,  phase_agg="P_max23",  away_ok=True)),
    ("p2_P23_sp13_away",   dict(p_max=2.0, span13=True,  phase_agg="P_max23",  away_ok=True)),
]

for cname, kw in configs:
    m4_bad = 0; n_U = 0; n_M = 0; yld = []; yld_s2 = []; rows = []
    min_m2u = 1e9; min_m4_gap = 1e9
    for cid in sorted(d):
        c = d[cid]
        pc = per_cell[cid]
        q2f = q2_cells[cid]["fits"]
        g_lo = (q2f["h_geom"]["lo"]["central"]["ext"], q2f["h_geom"]["lo"]["central"]["u"])
        g_hi = (q2f["h_geom"]["hi"]["central"]["ext"], q2f["h_geom"]["hi"]["central"]["u"])
        d_lo = (q2f["h_dof"]["lo"]["central"]["ext"], q2f["h_dof"]["lo"]["central"]["u"])
        d_hi = (q2f["h_dof"]["hi"]["central"]["ext"], q2f["h_dof"]["hi"]["central"]["u"])
        per_lo = [[c["all_phases"][str(n)][str(ph)][0] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        per_hi = [[c["all_phases"][str(n)][str(ph)][1] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        sl, il = guard_mp3([20, 30, 40], per_lo, 2.0, "lo", **kw)
        sh, ih = guard_mp3([20, 30, 40], per_hi, 2.0, "hi", **kw)
        if sh is not None:
            min_m4_gap = min(min_m4_gap, c["q2_m4"][1] - sh)
            if sh > c["q2_m4"][1]: m4_bad += 1
        glg, gld = grade(sl, *g_lo, "lo"), grade(sl, *d_lo, "lo")
        ghg, ghd = grade(sh, *g_hi, "hi"), grade(sh, *d_hi, "hi")
        for gg, gd in ((glg, gld), (ghg, ghd)):
            if gg == "U" or gd == "U": n_U += 1
            elif gg == "M" or gd == "M": n_M += 1
        if sl is not None:
            min_m2u = min(min_m2u, (sl - g_lo[0]) / (2*g_lo[1]), (sl - d_lo[0]) / (2*d_lo[1]))
        if sh is not None:
            min_m2u = min(min_m2u, (g_hi[0] - sh) / (2*g_hi[1]), (d_hi[0] - sh) / (2*d_hi[1]))
        cert = (sl is not None and sh is not None and sl < sh and c["claim"][0] >= sl and c["claim"][1] <= sh)
        both_S = (glg == "S" and gld == "S" and ghg == "S" and ghd == "S" and sh <= c["q2_m4"][1])
        if cert and both_S:
            yld.append(cid)
            if pc["stratum"] == "S2_above": yld_s2.append(cid)
        rows.append(f"{cid}:{'C' if cert else 'U'}({glg}{gld},{ghg}{ghd})")
    print(f"{cname:<20} | m4U={m4_bad} U/M={n_U}/{n_M} yld={len(yld)}/8(S2={len(yld_s2)}/4) min_m2u={min_m2u:5.2f} min(m4-hi)={min_m4_gap:+.5f}")
    print("   " + " ".join(rows))
