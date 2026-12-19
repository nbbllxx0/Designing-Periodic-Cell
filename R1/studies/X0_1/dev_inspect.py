import json
import math
from pathlib import Path

BASE = Path("C:/AI/AgenticMetamaterials/ADES_R1/revision_round1/work")
T08 = BASE / "tasks/T08"
T06 = BASE / "tasks/T06"

def order_fit(ns, f, p_min=0.25, p_max_search=8.0):
    h = [1.0 / n for n in ns]
    d12, d23 = f[1] - f[0], f[2] - f[1]
    if d12 == 0 or d23 == 0 or d12 * d23 < 0:
        return None
    ratio = d23 / d12
    def g(p):
        return (h[1]**p - h[2]**p) / (h[0]**p - h[1]**p) - ratio
    lo, hi = p_min, p_max_search
    glo, ghi = g(lo), g(hi)
    if glo * ghi > 0:
        return None
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if gm == 0.0 or (hi - lo) <= 1e-14:
            return mid
        if glo * gm > 0:
            lo, glo = mid, gm
        else:
            hi, ghi = mid, gm
    return 0.5 * (lo + hi)

def order_fit_unbounded(ns, f):
    h = [1.0 / n for n in ns]
    d12, d23 = f[1] - f[0], f[2] - f[1]
    if d12 == 0 or d23 == 0 or d12 * d23 < 0:
        return None, None
    ratio = d23 / d12
    # as p -> 0+, ratio -> (ln(h2/h3))/(ln(h1/h2)) = ln(4/3)/ln(3/2) = 0.70951
    # as p -> inf, ratio -> 0+
    r0 = math.log(h[1] / h[2]) / math.log(h[0] / h[1])
    if ratio >= r0:
        return ratio, "<0 (accel/slow)"
    # search wide [1e-4, 50]
    p = order_fit(ns, f, p_min=1e-4, p_max_search=50.0)
    return ratio, p

# Inspect T08 all 12 cells (Claim P, revised_T22)
per_cell = json.loads((T08 / "per_cell_summary.json").read_text())["rows"]
print("=== T08 12-CELL EDGE ANATOMY (Claim P) ===")
for row in per_cell:
    cid = row["cell_id"]
    rep = json.loads((T08 / f"checkpoints/stage3_checkers/revised_T22_{cid}_P.json").read_text())
    conv = rep["report"]["convergence"]
    edges = conv["edges"]
    ns = sorted(int(k) for k in edges)
    ph = conv.get("phase_edges") or []
    print(f"\n{cid} ({row['stratum']}, c={row['c']}, w={row['w']}, nu={row['nu']}, vox={row['w_times_40_vox']:.3f})")
    print(f"  Q2 m4=[{row['q2_m4_lo']:.6f}, {row['q2_m4_hi']:.6f}]  "
          f"Q2 ext=[{row['q2_ext_lo_geom']:.6f}+/-{row['q2_u_lo_geom']:.6f}, "
          f"{row['q2_ext_hi_geom']:.6f}+/-{row['q2_u_hi_geom']:.6f}]")
    for idx, side in [(0, "lo"), (1, "hi")]:
        f = [edges[str(n)][idx] for n in ns]
        ph_s = [e[idx] for e in ph]
        P = max(ph_s) - min(ph_s) if ph_s else 0.0
        d12, d23 = f[1] - f[0], f[2] - f[1]
        toward = (d12 * d23 > 0) and (d23 > 0 if side == "lo" else d23 < 0)
        away = (d12 * d23 > 0) and not toward
        nonmono = (d12 * d23 < 0)
        info = conv["lower_edge" if side == "lo" else "upper_edge"]
        ratio, p_unb = order_fit_unbounded(ns, f)
        r_str = f"{ratio:.4f}" if ratio is not None else "nonmono"
        p_str = f"{p_unb:.3f}" if isinstance(p_unb, float) else str(p_unb)
        m4 = row["q2_m4_lo"] if side == "lo" else row["q2_m4_hi"]
        ext_q2 = row["q2_ext_lo_geom"] if side == "lo" else row["q2_ext_hi_geom"]
        u_q2 = row["q2_u_lo_geom"] if side == "lo" else row["q2_u_hi_geom"]
        raw_err40 = (f[2] - ext_q2) if side == "lo" else (f[2] - ext_q2)
        print(f"  {side}: f={ [round(x,6) for x in f] }  d12={d12:+.6f}  d23={d23:+.6f}  "
              f"ph={[round(x,6) for x in ph_s]}  P={P:.6f}")
        print(f"      dir={'TOWARD' if toward else ('AWAY' if away else 'NONMONO')}  "
              f"d23/d12={r_str}  p_unb={p_str}  |d12|/P={(abs(d12)/P if P else 999):.2f}  "
              f"|d23|/P={(abs(d23)/P if P else 999):.2f}")
        print(f"      T22: p={info.get('p')}  ext={info.get('extrapolated')}  err={info.get('remaining')}  "
              f"noise={info.get('noise')}  reason={info.get('reason')}")
        print(f"      vs Q2: f40-ext={f[2]-ext_q2:+.6f}  f40-m4={f[2]-m4:+.6f}  "
              f"min/max(f,ph)={(max(f+ph_s) if side=='lo' else min(f+ph_s)):.6f}  "
              f"safe_T22={row['claim_P_T22_safe_'+side]}")
