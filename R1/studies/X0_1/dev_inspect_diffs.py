"""Inspect per-case details for A1/A3/B2/C1 on dfx_exact, v1b, v21, and T08."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import dev_rule_ablation as dra

data = dra.load_all()
rules = [
    ("T22", dra.rule_baseline_T22),
    ("A1_addP_p2", dra.make_rule(phase_mode="add", p_max=2.0)),
    ("A3_addP_sp13_p2", dra.make_rule(phase_mode="add", p_max=2.0, span13_floor=True)),
    ("B2_m2_addP_sp13_p2", dra.make_rule(phase_mode="add", p_max=2.0, span13_floor=True, use_ph_mean_n2=True)),
    ("C1_m2_addP_sp13_p2_aw", dra.make_rule(phase_mode="add", p_max=2.0, span13_floor=True, use_ph_mean_n2=True, away_monotone_ok=True)),
]

print("=== DFX EXACT 5 CELLS ===")
for c in data["dfx"]:
    if c["model"] != "exact": continue
    print(f"\n{c['id']} claim={c['claim']} R=[{c['R_lo']:.5f}+/-{2*c['u_lo']:.5f}, {c['R_hi']:.5f}+/-{2*c['u_hi']:.5f}]")
    print(f"  edges={c['edges']}  ph={c['ph']}")
    for rname, fn in rules:
        items = sorted(c["edges"].items())[-3:]
        ns = [n for n, _ in items]
        ph_lo = [e[0] for e in c["ph"]]; ph_hi = [e[1] for e in c["ph"]]
        sl, il = fn(ns, [e[0] for _, e in items], ph_lo, 2.0, "lo")
        sh, ih = fn(ns, [e[1] for _, e in items], ph_hi, 2.0, "hi")
        cert = sl is not None and sh is not None and c["claim"][0] >= sl and c["claim"][1] <= sh
        print(f"  {rname:<22}: cert={str(cert):<5} safe=[{str(round(sl,6)) if sl else 'None':>8}, {str(round(sh,6)) if sh else 'None':>8}] "
              f"lo_br={il.get('branch', il.get('reason'))} hi_br={ih.get('branch', ih.get('reason'))}")

print("\n=== V21 RESOLVED TRUE CELLS ===")
for c in data["v21"]:
    if c["truth"] != "true" or not c["edges"]: continue
    print(f"\n{c['id']} claim={c['claim']} R=[{c['R_lo']:.5f}+/-{2*c['u_lo']:.5f}, {c['R_hi']:.5f}+/-{2*c['u_hi']:.5f}]")
    print(f"  edges={c['edges']}  ph={c['ph']}")
    for rname, fn in rules:
        items = sorted(c["edges"].items())[-3:]
        ns = [n for n, _ in items]
        ph_lo = [e[0] for e in c["ph"]]; ph_hi = [e[1] for e in c["ph"]]
        sl, il = fn(ns, [e[0] for _, e in items], ph_lo, 2.0, "lo")
        sh, ih = fn(ns, [e[1] for _, e in items], ph_hi, 2.0, "hi")
        cert = sl is not None and sh is not None and c["claim"][0] >= sl and c["claim"][1] <= sh
        print(f"  {rname:<22}: cert={str(cert):<5} safe=[{str(round(sl,6)) if sl else 'None':>8}, {str(round(sh,6)) if sh else 'None':>8}] "
              f"lo_br={il.get('branch', il.get('reason'))} hi_br={ih.get('branch', ih.get('reason'))}")

print("\n=== T08 RESOLVED 8 CELLS ===")
for c in data["t08"]:
    if not c["feat_passed"]: continue
    print(f"\n{c['id']} ({c['stratum']}) claimP={c['claim_P']} m4=[{c['m4_lo']:.5f},{c['m4_hi']:.5f}] R=[{c['geom_lo'][0]:.5f},{c['geom_hi'][0]:.5f}]")
    for rname, fn in rules:
        items = sorted(c["edges_P"].items())[-3:]
        ns = [n for n, _ in items]
        ph_lo = [e[0] for e in c["ph_P"]]; ph_hi = [e[1] for e in c["ph_P"]]
        sl, il = fn(ns, [e[0] for _, e in items], ph_lo, 2.0, "lo")
        sh, ih = fn(ns, [e[1] for _, e in items], ph_hi, 2.0, "hi")
        cert = sl is not None and sh is not None and c["claim_P"][0] >= sl and c["claim_P"][1] <= sh
        gl = dra.grade(sl, *c["geom_lo"], "lo"); gh = dra.grade(sh, *c["geom_hi"], "hi")
        print(f"  {rname:<22}: cert={str(cert):<5} safe=[{str(round(sl,6)) if sl else 'None':>8}, {str(round(sh,6)) if sh else 'None':>8}] "
              f"g=({gl},{gh}) lo_p={il.get('p')} hi_p={ih.get('p')} lo_r={il.get('branch', il.get('reason'))} hi_r={ih.get('branch', ih.get('reason'))}")
