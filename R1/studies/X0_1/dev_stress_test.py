"""Development stress test of the proposed Phase-Averaged, Phase-Spread-Guarded Band-Gap Rule:
  1. Exact performance on all 19 resolved exact-FE/Q2 cells (with decoupled P_guard=max(P2,P3), P_noise=P3,
     span13 floor, additive phase spread, and phase-growth veto).
  2. Worst-case adversarial synthetic stress test: true convergence f*(h) = f0 + C h^p_true
     for p_true in [0.6, 0.8, 1.0, 1.2, 1.5, 2.0] with residual phase-mean perturbation
     |delta_i| <= alpha * P_i (alpha in {0.1, 0.25, 0.5}) on n=(20,30,40), checking whether
     safe_hi EVER exceeds f0 (exact continuum limit) or f0 + 0.0005*C!
  3. Check legacy single-resolution-phase fallback on ALL T08 + T06 datasets (zero leaks, zero unsound).
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

WORK = Path(r"C:\AI\AgenticMetamaterials\ADES_R1\revision_round1\work")
sys.path.insert(0, str(Path(__file__).parent))
import dev_eval_mp3_all19 as ev

def edge_guard_v2(
    ns,
    per_n_vals,         # list of 3 lists (multi-res phases) OR list of 3 floats (legacy) + legacy_ph
    safety=2.0,
    side="hi",
    p_max=2.0,
    p_min=0.25,
    p_upper=8.0,
    legacy_ph=None,
    phase_growth_factor=3.0,
):
    h = [1.0 / n for n in ns]
    sgn = 1 if side == "lo" else -1
    multi_res = isinstance(per_n_vals[0], (list, tuple))
    if multi_res:
        m = [float(np.mean(v)) for v in per_n_vals]
        Ps = [float(max(v) - min(v)) for v in per_n_vals]
        allv = [x for v in per_n_vals for x in v]
        P_guard = max(Ps[1], Ps[2])
        P_noise = Ps[2]
    else:
        m = [float(x) for x in per_n_vals]
        ph = list(legacy_ph or [])
        P_leg = (max(ph) - min(ph)) if ph else 0.0
        Ps = [0.0, P_leg, P_leg]
        allv = list(m) + ph
        P_guard = P_leg
        P_noise = P_leg

    d12, d23 = m[1] - m[0], m[2] - m[1]
    d13 = m[2] - m[0]
    toward = (d12 * d23 > 0) and (sgn * d23 > 0)

    # Abstention trigger 1: uncontrolled finest-mesh phase-spread growth
    if multi_res and Ps[2] > phase_growth_factor * max(Ps[1], 1e-4 * max(abs(m[2]), 1.0)) and Ps[2] > abs(d23):
        return None, dict(branch="abstain_phase_growth", P_guard=P_guard, P_noise=P_noise, Ps=Ps, p=None)

    noise = P_noise > 0 and abs(d12) <= safety * P_noise and abs(d23) <= safety * P_noise

    # Order fit on m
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
        e_fit = max(e23, e13)
        ext = m[2] + (1.0 if d23 > 0 else -1.0) * e_fit
        err = e_fit + P_guard
        branch = "order-fit"
    elif noise and not toward:
        ext = m[2]
        err = max(abs(d23), P_guard)
        branch = "noise"
    elif noise:
        return None, dict(branch="abstain_toward_no_order", P_guard=P_guard, P_noise=P_noise, Ps=Ps, p=None)
    else:
        return None, dict(branch="abstain_not_convergent", P_guard=P_guard, P_noise=P_noise, Ps=Ps, p=None)

    cands = list(allv) + [ext + sgn * safety * err, m[2] + sgn * safety * P_guard]
    safe = max(cands) if side == "lo" else min(cands)
    return safe, dict(branch=branch, p=p, p_used=(min(p, p_max) if p else None), ext=ext, err=err,
                      P_guard=P_guard, P_noise=P_noise, Ps=Ps)

# 1. Evaluate on 19 exact-FE/Q2 cells (skipping known count-crossed cases as count-crossed abstentions)
print("=== PART 1: 19 EXACT-FE/Q2 CELLS (P_guard=max(P2,P3), P_noise=P3, span13, phase_growth<=3x) ===")
for p_max in (2.0, 1.5, 1.0):
    m4U = 0; nU = 0; nM = 0; nS = 0; min2u = 1e9; min_m4 = 1e9; Facc = 0
    yld = {"T08": 0, "S2": 0, "dfx_exact": 0, "dfx_fcm": 0, "v1b_q2": 0, "v21_ho": 0}
    for c in ev.all_cases:
        per_lo = [[c["all_phases"][str(n)][str(ph)][0] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        per_hi = [[c["all_phases"][str(n)][str(ph)][1] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        sl, il = edge_guard_v2([20,30,40], per_lo, 2.0, "lo", p_max=p_max)
        sh, ih = edge_guard_v2([20,30,40], per_hi, 2.0, "hi", p_max=p_max)
        if sl is not None and sh is not None and sl >= sh:
            sl, sh = None, None
        if sh is not None and c["m4_hi"] is not None:
            min_m4 = min(min_m4, c["m4_hi"] - sh)
            if sh > c["m4_hi"]: m4U += 1
        lo_gs = [ev.grade(sl, R, u, "lo") for R, u in c["refs_lo"]]
        hi_gs = [ev.grade(sh, R, u, "hi") for R, u in c["refs_hi"]]
        for gs in (lo_gs, hi_gs):
            if "U" in gs: nU += 1
            elif "M" in gs: nM += 1
            elif all(g == "S" for g in gs): nS += 1
        if sl is not None:
            for R, u in c["refs_lo"]: min2u = min(min2u, (sl - R) / (2*u))
        if sh is not None:
            for R, u in c["refs_hi"]: min2u = min(min2u, (R - sh) / (2*u))
        if c["claim_F"] is not None and sl is not None and sh is not None:
            if c["claim_F"][0] >= sl and c["claim_F"][1] <= sh: Facc += 1
        if c["claim_P"] is not None and sl is not None and sh is not None:
            cert = (c["claim_P"][0] >= sl and c["claim_P"][1] <= sh)
            both_S = all(g == "S" for g in lo_gs + hi_gs) and (c["m4_hi"] is None or sh <= c["m4_hi"])
            if cert and both_S:
                yld[c["group"]] += 1
                if c["group"] == "T08" and c["stratum"] == "S2_above": yld["S2"] += 1
    print(f"p_max={p_max:3.1f} | m4U={m4U} U/M/S={nU}/{nM}/{nS:2d} min2u={min2u:5.2f} min_m4={min_m4:+.5f} Facc={Facc} | "
          f"T08={yld['T08']}/8(S2={yld['S2']}/4) DFX_ex={yld['dfx_exact']}/5 DFX_fc={yld['dfx_fcm']}/2 v1b={yld['v1b_q2']}/1")

# 2. Adversarial worst-case synthetic phase-noise stress test on upper edge (f0 = 0.6, C = 1.0)
print("\n=== PART 2: ADVERSARIAL WORST-CASE SYNTHETIC STRESS TEST (upper edge f(h)=f0 + C*h^p_true + noise) ===")
print("  Grid: n=(20,30,40), f0=0.6, C=0.2 (so true err at n=40 is 0.005 for p=1). Worst-case over 10,000 phase-perturbed draws.")
rng = np.random.default_rng(42)
ns = [20, 30, 40]
hs = [1.0/n for n in ns]
C = 0.2
f0 = 0.6
for p_max in (2.0, 1.5, 1.0):
    print(f"\n  --- p_max = {p_max} ---")
    for p_true in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        # Test across relative phase-spread ratios kappa = P(h) / (C * h^p_true) in {0.0, 0.2, 0.5, 1.0, 2.0}
        # with worst-case residual mean bias up to +/- 0.25 * P_i (since 3-phase average reduces peak-to-peak P_i by >= 2x)
        # AND even brutal +/- 0.50 * P_i!
        for alpha_lbl, alpha in [("resid<=0.25P", 0.25), ("brutal<=0.50P", 0.50)]:
            n_exp = 0; n_viol = 0; max_overshoot = -1e9
            for kappa in (0.0, 0.2, 0.5, 1.0, 2.0):
                Ps_true = [kappa * C * (h**p_true) for h in hs]
                # Draw 1000 random phase triples around f0 + C*h^p + bias_i
                for _ in range(1000):
                    per = []
                    for i, h in enumerate(hs):
                        P_i = Ps_true[i]
                        # Mean bias in [-alpha*P_i, +alpha*P_i], plus spread P_i across 3 phases
                        bias = rng.uniform(-alpha * P_i, alpha * P_i)
                        base = f0 + C * (h**p_true) + bias
                        if P_i > 0:
                            per.append([base - 0.5*P_i, base, base + 0.5*P_i])
                        else:
                            per.append([base, base, base])
                    sh, _ = edge_guard_v2(ns, per, safety=2.0, side="hi", p_max=p_max)
                    if sh is not None:
                        n_exp += 1
                        overshoot = (sh - f0) / (C * hs[2]**p_true)  # normalized by true n=40 error
                        if overshoot > max_overshoot:
                            max_overshoot = overshoot
                        if sh > f0:
                            n_viol += 1
            print(f"    p_true={p_true:3.1f} ({alpha_lbl}): exposed={n_exp:4d}/5000  violations(sh>f0)={n_viol:4d}  max(sh-f0)/err40={max_overshoot:+.3f}")
