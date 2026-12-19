"""Extract exact per-cell guard diagnostics (branches, phase spreads, fitted orders, abstention triggers,
and conforming m4 clearances) from verified Stage 3 & Stage 5 files into
tasks/X0_1/outputs/prospective_guard_diagnostics.json."""
from __future__ import annotations

import json
from pathlib import Path

X01_DIR = Path(__file__).resolve().parent
S3_ROOT = X01_DIR / "checkpoints" / "stage3_checkers"
OUT_PATH = X01_DIR / "outputs" / "prospective_guard_diagnostics.json"

per_cell = json.loads((X01_DIR / "per_cell_summary.json").read_text(encoding="utf-8"))["rows"]
per_claim = json.loads((X01_DIR / "per_claim_results.json").read_text(encoding="utf-8"))["rows"]
q2_refs = json.loads((X01_DIR / "q2_references.json").read_text(encoding="utf-8"))

claim_index = {(r["cell_id"], r["claim_type"], r["rule_version"]): r for r in per_claim}

rows = []
for pc in per_cell:
    cid = pc["cell_id"]
    b4 = q2_refs[cid]["final_bounds"]["4"]
    fg_lo = q2_refs[cid]["fits"]["h_geom"]["lo"]["central"]
    fg_hi = q2_refs[cid]["fits"]["h_geom"]["hi"]["central"]
    entry = {
        "cell_id": cid,
        "stratum": pc["stratum"],
        "c": pc["c"],
        "w": pc["w"],
        "nu": pc["nu"],
        "material": pc["material"],
        "w_times_40_vox": pc["w_times_40_vox"],
        "q2_m4_lo": b4["lo_max_cert"],
        "q2_m4_hi": b4["hi_max_cert"],
        "q2_ext_lo_geom": fg_lo["ext"],
        "q2_u_lo_geom": fg_lo["u"],
        "q2_ext_hi_geom": fg_hi["ext"],
        "q2_u_hi_geom": fg_hi["u"],
        "rules": {},
    }
    for rname in ("revised_T22", "revised_X0_1"):
        ck_p = json.loads((S3_ROOT / f"{rname}_{cid}_P.json").read_text(encoding="utf-8"))
        ck_f = json.loads((S3_ROOT / f"{rname}_{cid}_F.json").read_text(encoding="utf-8"))
        rep_p = ck_p["report"]
        conv_p = rep_p.get("convergence") or {}
        row_p = claim_index[(cid, "P", rname)]
        row_f = claim_index[(cid, "F", rname)]
        le = conv_p.get("lower_edge") or {}
        ue = conv_p.get("upper_edge") or {}
        s_lo = row_p["safe_lo"]
        s_hi = row_p["safe_hi"]
        entry["rules"][rname] = {
            "P_verdict": row_p["verdict"],
            "F_verdict": row_f["verdict"],
            "edge_status": row_p["edge_status"],
            "edge_reason": row_p["edge_reason"],
            "safe_lo": s_lo,
            "safe_hi": s_hi,
            "lo_grade": row_p["lo_grade"],
            "hi_grade": row_p["hi_grade"],
            "hi_m4_check": row_p["hi_m4_check"],
            "hi_minus_m4": (s_hi - float(b4["hi_max_cert"])) if s_hi is not None else None,
            "lo_margin_over_2u_geom": row_p["lo_margin_over_2u_h_geom"],
            "hi_margin_over_2u_geom": row_p["hi_margin_over_2u_h_geom"],
            "lo_branch": le.get("branch"),
            "lo_p": le.get("p"),
            "lo_p_used": le.get("p_used"),
            "lo_phase_spread": le.get("phase_spread"),
            "lo_phase_spreads_by_res": le.get("phase_spreads_by_res"),
            "lo_fit_remaining": le.get("fit_remaining"),
            "lo_remaining": le.get("remaining"),
            "lo_reason": le.get("reason"),
            "hi_branch": ue.get("branch"),
            "hi_p": ue.get("p"),
            "hi_p_used": ue.get("p_used"),
            "hi_phase_spread": ue.get("phase_spread"),
            "hi_phase_spreads_by_res": ue.get("phase_spreads_by_res"),
            "hi_fit_remaining": ue.get("fit_remaining"),
            "hi_remaining": ue.get("remaining"),
            "hi_reason": ue.get("reason"),
            "hi_raw_safe_before_empty": ue.get("extrapolated"),
            "P_width_retention": row_p["gap_width_retention"],
            "P_claim_interval": [row_p["claim_f_lo"], row_p["claim_f_hi"]],
            "F_claim_interval": [row_f["claim_f_lo"], row_f["claim_f_hi"]],
        }
    rows.append(entry)

OUT_PATH.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
for e in rows:
    t22 = e["rules"]["revised_T22"]
    x01 = e["rules"]["revised_X0_1"]
    print(f"{e['cell_id']} ({e['stratum']}, {e['w_times_40_vox']:.2f} vox, {e['material']}):")
    print(f"  Q2 m4=[{e['q2_m4_lo']:.6f}, {e['q2_m4_hi']:.6f}]  ext_geom=[{e['q2_ext_lo_geom']:.6f}+/-2*{e['q2_u_lo_geom']:.6f}, {e['q2_ext_hi_geom']:.6f}+/-2*{e['q2_u_hi_geom']:.6f}]")
    print(f"  Claim P=[{x01['P_claim_interval'][0]:.6f}, {x01['P_claim_interval'][1]:.6f}]  Claim F=[{x01['F_claim_interval'][0]:.6f}, {x01['F_claim_interval'][1]:.6f}]")
    print(f"  T22 : P={t22['P_verdict']:<12} F={t22['F_verdict']:<12} safe=[{t22['safe_lo']}, {t22['safe_hi']}] grades=({t22['lo_grade']},{t22['hi_grade']}) hi-m4={t22['hi_minus_m4']}")
    print(f"  X0_1: P={x01['P_verdict']:<12} F={x01['F_verdict']:<12} st={x01['edge_status']:<10} safe=[{x01['safe_lo']}, {x01['safe_hi']}] grades=({x01['lo_grade']},{x01['hi_grade']}) hi-m4={x01['hi_minus_m4']}")
    print(f"        lo_br={x01['lo_branch']} p={x01['lo_p']} P={x01['lo_phase_spread']} Ps={x01['lo_phase_spreads_by_res']} rsn={x01['lo_reason']}")
    print(f"        hi_br={x01['hi_branch']} p={x01['hi_p']} P={x01['hi_phase_spread']} Ps={x01['hi_phase_spreads_by_res']} rsn={x01['hi_reason']}")
