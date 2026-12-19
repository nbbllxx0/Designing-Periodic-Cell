"""Detailed per-cell inspection of eq_p2_Pfin vs eq_p2_P23 vs eq_p1.5_P23 across all 19 cells."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dev_eval_mp3_all19 as ev

for c in ev.all_cases:
    per_lo = [[c["all_phases"][str(n)][str(ph)][0] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
    per_hi = [[c["all_phases"][str(n)][str(ph)][1] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
    print(f"\n{c['group']:<9} {c['id']:<30} m4_hi={c['m4_hi']}")
    for side, per, refs, m4 in [("lo", per_lo, c["refs_lo"], c["m4_lo"]), ("hi", per_hi, c["refs_hi"], c["m4_hi"])]:
        sl_f, il_f = ev.guard_mp3([20,30,40], per, 2.0, side, weights=(1,1,1), p_max=2.0, phase_agg="P_finest", span13=True)
        sl_23, il_23 = ev.guard_mp3([20,30,40], per, 2.0, side, weights=(1,1,1), p_max=2.0, phase_agg="P_max23", span13=True)
        sl_1, il_1 = ev.guard_mp3([20,30,40], per, 2.0, side, weights=(1,1,1), p_max=1.0, phase_agg="P_max23", span13=True)
        R, u = refs[0]
        def fmt(s, info):
            if s is None: return f"NONE({info['branch']})"
            m2u = ((s - R) if side == "lo" else (R - s)) / (2*u)
            m4s = f" d_m4={m4-s:+.5f}" if (side == "hi" and m4 is not None) else ""
            return f"{s:.5f}({m2u:+.2f}x2u{m4s}, {info['branch']})"
        print(f"  {side}: p={round(il_23['p'],2) if il_23['p'] else None} Ps={[round(x,5) for x in il_23.get('Ps', [0,0,0])]}")
        print(f"      Pfin_p2: {fmt(sl_f, il_f)}")
        print(f"      P23_p2 : {fmt(sl_23, il_23)}")
        print(f"      P23_p1 : {fmt(sl_1, il_1)}")
