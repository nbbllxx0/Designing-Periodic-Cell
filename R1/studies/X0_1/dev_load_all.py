import json
from pathlib import Path

BASE = Path("C:/AI/AgenticMetamaterials/ADES_R1/revision_round1/work")
T06 = BASE / "tasks/T06/outputs"

u = json.loads((T06 / "full_row_universe.json").read_text())
print("full_row_universe type:", type(u))
if isinstance(u, dict):
    print("keys:", list(u.keys()))
    for k, v in u.items():
        if isinstance(v, list):
            print(f"  {k}: list len={len(v)}")
            if v:
                print("    sample keys:", list(v[0].keys()) if isinstance(v[0], dict) else type(v[0]))
elif isinstance(u, list):
    print("len:", len(u))
    print("sample keys:", list(u[0].keys()))
    # count datasets and blocks
    from collections import Counter
    print("dataset/block counts:", Counter((r.get("dataset"), r.get("block")) for r in u))

g = json.loads((T06 / "gap_cap_phase_sweep.json").read_text())
print("\ngap_cap_phase_sweep keys:", list(g.keys()) if isinstance(g, dict) else type(g))

ep = json.loads((T06 / "gap_extra_phases_all.json").read_text())
print("gap_extra_phases_all type:", type(ep), "len:", len(ep))
if isinstance(ep, dict):
    k0 = next(iter(ep))
    print("  sample key:", k0, "val keys:", list(ep[k0].keys()) if isinstance(ep[k0], dict) else type(ep[k0]))
