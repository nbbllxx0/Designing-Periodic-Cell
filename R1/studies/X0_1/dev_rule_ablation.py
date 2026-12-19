"""Development ablation of candidate gap-edge guard rules across ALL existing
development + T08 datasets (strictly read-only; zero new FE solves).

Datasets evaluated:
  1. T08 (12 cube_bars cells: 4 S1_below, 4 S2_above, 4 S3_thick; exact Q2 m4 + h_geom/h_dof ext)
  2. DOLFINx 8 FE cases (5 exact cube_bars + 3 shared-voxel curved)
  3. v1b 4 Q2 finite-cell gap cases
  4. V21 10 historical held-out cube_bars cells (20 claims; + T03 sync Q2 for thin bars)
  5. g2 5-cell 73-claim near-threshold gap set
  6. Benchmark 85 (46 Bloch blocks)
  7. Witnesses 94 (66 Bloch blocks)
  8. Engineering nominal (9 Bloch) + finer filters (2 Bloch)
"""
from __future__ import annotations
import collections
import csv
import glob
import json
import math
import statistics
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

def fit_order(h, f, p_min=0.25, p_max_search=8.0):
    d12, d23 = f[1] - f[0], f[2] - f[1]
    if d12 == 0 or d23 == 0 or d12 * d23 < 0:
        return None
    ratio = d23 / d12
    def g(p):
        return (h[1]**p - h[2]**p) / (h[0]**p - h[1]**p) - ratio
    lo, hi = p_min, p_max_search
    glo, ghi = g(lo), g(hi)
    if glo == 0.0: return lo
    if ghi == 0.0: return hi
    if glo * ghi > 0:
        return None
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if gm == 0.0 or (hi - lo) <= 1e-14 * max(1.0, abs(mid)):
            return mid
        if glo * gm > 0: lo, glo = mid, gm
        else: hi, ghi = mid, gm
    return 0.5 * (lo + hi)

# ---------------------------------------------------------------------------
# Candidate edge-guard rules (all share exact signature (ns, f, ph, safety, side))
# ---------------------------------------------------------------------------
def rule_baseline_T22(ns, f, ph, safety, side):
    return bloch._edge_guard(ns, f, ph, safety, side)

def make_rule(
    phase_mode="add",        # "none", "max", "add", "quad"
    p_max=2.0,               # cap on fitted order
    span13_floor=False,      # floor remainder by |f3-f1|*r13(pu) when p > p_max (or always)
    use_ph_mean_n2=False,    # use mean(ph) at n2 for order fit
    away_monotone_ok=False,  # allow monotone drift AWAY from claim even if p fails (with boundedness check)
    phase_snr_gate=None,     # if not None, require |d23| >= phase_snr_gate * P on toward fitted branch, else...
    allow_o1_span_when_p_high=False, # if monotone toward and p > 8 (d23 tiny vs d12), use span13 at p_max + P?
    allow_o1_when_phase_perturbed_slow=False, # if monotone toward and p fails solely within phase perturbation?
):
    def _guard(ns, f, ph, safety, side):
        h = [1.0 / n for n in ns]
        P = (max(ph) - min(ph)) if ph else 0.0
        sgn = 1 if side == "lo" else -1
        f_fit = [f[0], (sum(ph) / len(ph) if (use_ph_mean_n2 and ph) else f[1]), f[2]]
        d12, d23 = f_fit[1] - f_fit[0], f_fit[2] - f_fit[1]
        d13 = f_fit[2] - f_fit[0]
        # Raw steps for noise check
        d12_r, d23_r = f[1] - f[0], f[2] - f[1]
        noise = P > 0 and abs(d12_r) <= safety * P and abs(d23_r) <= safety * P
        toward_fit = d12 * d23 > 0 and (d23 > 0 if side == "lo" else d23 < 0)
        away_fit = d12 * d23 > 0 and (d23 < 0 if side == "lo" else d23 > 0)
        toward_raw = d12_r * d23_r > 0 and (d23_r > 0 if side == "lo" else d23_r < 0)
        toward = toward_fit or (not use_ph_mean_n2 and toward_raw)
        p = fit_order(h, f_fit)

        def combine_err(e_fit, P_val):
            if phase_mode == "none": return e_fit
            if phase_mode == "max": return max(e_fit, P_val)
            if phase_mode == "add": return e_fit + P_val
            if phase_mode == "quad": return math.hypot(e_fit, P_val)
            raise ValueError(phase_mode)

        branch = None
        if p is not None:
            pu = min(p, p_max)
            r23 = h[2]**pu / (h[1]**pu - h[2]**pu)
            r13 = h[2]**pu / (h[0]**pu - h[2]**pu)
            e23 = abs(d23) * r23
            e13 = abs(d13) * r13
            if span13_floor:
                e_fit = max(e23, e13)
                # Move ext inward by e_fit if toward, or keep monotone direction
                ext = f_fit[2] + (d23 / abs(d23)) * e_fit
            else:
                e_fit = e23
                ext = f_fit[2] + d23 * r23
            if phase_snr_gate is not None and toward and P > 0 and abs(d23) < phase_snr_gate * P:
                return None, dict(p=p, phase_spread=P, reason="step buried in phase noise")
            err = combine_err(e_fit, P)
            branch = "order-fit"
        elif allow_o1_span_when_p_high and toward_fit and d12 != 0 and (d23 / d12) > 0 and (d23 / d12) < (h[1]**8 - h[2]**8) / (h[0]**8 - h[1]**8):
            # Super-fast / phase-cancelled d23: fall back to two-step span at p_max
            pu = p_max
            r13 = h[2]**pu / (h[0]**pu - h[2]**pu)
            e_fit = abs(d13) * r13
            ext = f_fit[2] + sgn * e_fit
            err = combine_err(e_fit, P)
            branch = "span-high-p"
        elif noise and not toward:
            ext, err = f[2], P
            branch = "noise"
        elif away_monotone_ok and away_fit:
            # Monotone drift strictly AWAY from claim: computed values f[0] (and ph) already bound it inward;
            # guard still adds s*P above f[2] (for lo) or below f[2] (for hi)
            ext, err = f[2], max(abs(d23), P)
            branch = "away-monotone"
        elif noise:
            return None, dict(p=None, phase_spread=P, drift_toward_claim=True,
                              reason="monotone drift toward claim without admissible order")
        else:
            return None, dict(p=None, phase_spread=P, reason="neither convergent nor within phase noise")

        cands = list(f) + list(ph) + [ext + sgn * safety * err]
        if phase_mode != "none" and P > 0:
            cands.append(f[2] + sgn * safety * P)
        safe = max(cands) if side == "lo" else min(cands)
        return safe, dict(p=p, p_used=(min(p, p_max) if p else None), extrapolated=ext,
                          remaining=err, phase_spread=P, branch=branch)
    return _guard

# ---------------------------------------------------------------------------
# Load all development + T08 datasets
# ---------------------------------------------------------------------------
def load_all():
    data = {}
    # 1. T08 12 cells
    t08_cells = json.loads((WORK / "tasks/T08/per_cell_summary.json").read_text())["rows"]
    t08_q2 = json.loads((WORK / "tasks/T08/q2_references.json").read_text())
    t08 = []
    for row in t08_cells:
        cid = row["cell_id"]
        repP = json.loads((WORK / f"tasks/T08/checkpoints/stage3_checkers/revised_T22_{cid}_P.json").read_text())["report"]
        repF = json.loads((WORK / f"tasks/T08/checkpoints/stage3_checkers/revised_T22_{cid}_F.json").read_text())["report"]
        q2c = t08_q2["cells"][cid] if "cells" in t08_q2 else t08_q2[cid]
        f_geom = q2c["fits"]["h_geom"]
        f_dof = q2c["fits"]["h_dof"]
        t08.append({
            "id": cid, "stratum": row["stratum"],
            "spec": {"family": "resonator", "kind": "cube_bars", "params": {"c": row["c"], "w": row["w"]}},
            "feat_passed": row["feature_passed"],
            "edges_P": {int(k): tuple(v) for k, v in repP["convergence"]["edges"].items()},
            "ph_P": repP["convergence"].get("phase_edges") or [],
            "edges_F": {int(k): tuple(v) for k, v in repF["convergence"]["edges"].items()},
            "ph_F": repF["convergence"].get("phase_edges") or [],
            "claim_P": (row["claim_P_f_lo"], row["claim_P_f_hi"]),
            "claim_F": (row["claim_F_f_lo"], row["claim_F_f_hi"]),
            "m4_lo": row["q2_m4_lo"], "m4_hi": row["q2_m4_hi"],
            "geom_lo": (row["q2_ext_lo_geom"], row["q2_u_lo_geom"]),
            "geom_hi": (row["q2_ext_hi_geom"], row["q2_u_hi_geom"]),
            "dof_lo": (f_dof["lo"]["central"]["ext"], f_dof["lo"]["central"]["u"]),
            "dof_hi": (f_dof["hi"]["central"]["ext"], f_dof["hi"]["central"]["u"]),
        })
    data["t08"] = t08

    # 2. DOLFINx 8
    dfx = []
    for p in sorted((ROOT / "results/verification/dolfinx").glob("*.json")):
        d = json.loads(p.read_text())
        dfx.append({
            "id": d["case"], "model": d["model"], "spec": d["spec"],
            "edges": {int(k): tuple(v) for k, v in d["amm_edges"].items()},
            "ph": d["amm_phase_edges"], "claim": tuple(d["claim"]),
            "R_lo": d["ref_lo"].get("ext", d["ref_lo"].get("R")), "u_lo": d["ref_lo"]["u"],
            "R_hi": d["ref_hi"].get("ext", d["ref_hi"].get("R")), "u_hi": d["ref_hi"]["u"],
        })
    data["dfx"] = dfx

    # 3. v1b Q2 4 gaps
    v1b_cells = json.loads((ROOT / "results/verification/v1b/cells.json").read_text())["cells"]
    v1b = []
    for c in v1b_cells:
        cmp_d = json.loads((ROOT / f"results/verification/v1b/compare_{c['id']}.json").read_text())
        if "gap" not in cmp_d: continue
        gp = cmp_d["gap"]
        v1b.append({
            "id": c["id"], "spec": c["spec"],
            "edges": {int(k): tuple(v) for k, v in gp["amm_edges"].items()},
            "ph": gp["amm_phase_edges"], "claim": tuple(gp["claim"]),
            "R_lo": gp["ref_lo"]["R"], "u_lo": gp["ref_lo"]["u"],
            "R_hi": gp["ref_hi"]["R"], "u_hi": gp["ref_hi"]["u"],
        })
    data["v1b"] = v1b

    # 4. V21 held-out 10 cells (20 claims)
    v21_res = json.loads((ROOT / "results/verification/v21_heldout/results.json").read_text())
    v21 = []
    for cid, c in sorted(v21_res["cells"].items()):
        for cl_id in ("A", "B"):
            cert = json.loads((ROOT / f"results/verification/v21_heldout/certs/{cid}_{cl_id}.json").read_text())
            bl = cert["blocks"]["bloch"]
            conv = bl.get("convergence") or {}
            ed = conv.get("edges") or {}
            v21.append({
                "id": f"{cid}_{cl_id}", "spec": c["spec"],
                "truth": c["claims"][cl_id]["truth"], "claim": tuple(c["claims"][cl_id]["claim"]),
                "edges": {int(k): tuple(v) for k, v in ed.items()} if len(ed) >= 3 else None,
                "ph": conv.get("phase_edges") or [],
                "counts_ok": all((r or {}).get("passed") for r in (bl.get("resolutions") or {}).values()) and not bl.get("edge_failure"),
                "ds_ok": bl.get("density_spread", 0.0) <= 0.01,
                "R_lo": c["ref_lo"]["ext"], "u_lo": c["ref_lo"]["u"],
                "R_hi": c["ref_hi"]["ext"], "u_hi": c["ref_hi"]["u"],
            })
    data["v21"] = v21

    # 5. g73 5-cell near-threshold
    g2_data = {Path(f).stem: json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(ROOT / "results/g2/rerun_v3/*.json")))}
    t10_gap_claims = list(csv.DictReader((WORK / "tasks/T10/gap_claims_ledger.csv").open(encoding="utf-8")))
    g2_truth = {(r["kind"], json.dumps(r["params"], sort_keys=True)): r for r in json.loads((ROOT / "results/g2/classification_v3.json").read_text())}
    g73 = []
    for ch in sorted({r["cell_hash"] for r in t10_gap_claims}):
        d = g2_data[ch]
        sp = d["spec"]
        t_row = g2_truth[(sp["kind"], json.dumps(sp["params"], sort_keys=True))]
        g_ref = t_row["claims"]["gap"]
        conv = d["bloch"]["convergence"]
        g73.append({
            "ch": ch, "spec": sp, "L": g_ref["lower_edge"], "U": g_ref["upper_edge"],
            "edges": {int(k): tuple(v) for k, v in conv["edges"].items()},
            "ph": conv.get("phase_edges") or [],
        })
    data["g73"] = g73

    # 6. Bench 85 (46 Bloch) & Witnesses 94 (66 Bloch) & Eng finer (2)
    bench = []
    for f in sorted(glob.glob(str(ROOT / "results/verification/v3/certs/*.json"))):
        if f.endswith(".summary.json"): continue
        c = json.loads(Path(f).read_text())
        bl = c["blocks"].get("bloch")
        if bl is None: continue
        conv = bl.get("convergence") or {}
        ed = conv.get("edges") or {}
        bench.append({
            "id": Path(f).stem, "spec": c["spec"], "claim": (bl["claim"]["f_lo"], bl["claim"]["f_hi"]),
            "edges": {int(k): tuple(v) for k, v in ed.items()} if len(ed) >= 3 else None,
            "ph": conv.get("phase_edges") or [],
            "counts_ok": all((r or {}).get("passed") for r in (bl.get("resolutions") or {}).values()) and not bl.get("edge_failure"),
            "ds_ok": bl.get("density_spread", 0.0) <= 0.01,
        })
    data["bench"] = bench

    wit = []
    for f in sorted(glob.glob(str(ROOT / "bench/v1/work/**/*.json"), recursive=True)):
        try: c = json.loads(Path(f).read_text())
        except Exception: continue
        if not (isinstance(c, dict) and "blocks" in c and "spec" in c): continue
        bl = c["blocks"].get("bloch")
        if bl is None: continue
        conv = bl.get("convergence") or {}
        ed = conv.get("edges") or {}
        wit.append({
            "id": Path(f).stem, "spec": c["spec"], "claim": (bl["claim"]["f_lo"], bl["claim"]["f_hi"]),
            "edges": {int(k): tuple(v) for k, v in ed.items()} if len(ed) >= 3 else None,
            "ph": conv.get("phase_edges") or [],
            "counts_ok": all((r or {}).get("passed") for r in (bl.get("resolutions") or {}).values()) and not bl.get("edge_failure"),
            "ds_ok": bl.get("density_spread", 0.0) <= 0.01,
        })
    data["wit"] = wit

    # Engineering finer 316L / PA12
    v15 = json.loads((ROOT / "results/verification/v15/filters.json").read_text())["cells"]
    eng_finer = []
    for name, d in v15.items():
        bl = d["bloch"]
        conv = bl["convergence"]
        eng_finer.append({
            "id": name, "spec": d["spec"], "claim": (bl["claim"]["f_lo"], bl["claim"]["f_hi"]),
            "edges": {int(k): tuple(v) for k, v in conv["edges"].items()},
            "ph": conv.get("phase_edges") or [],
        })
    data["eng_finer"] = eng_finer
    return data

def eval_interval(rule_fn, edges, ph, spec, safety=2.0, mv=3.0):
    items = sorted(edges.items())[-3:]
    ns = [n for n, _ in items]
    feat = fast_feat(spec, ns[-1], mv)
    if not feat["passed"]:
        return None, None, "unresolved_feat"
    ph_lo = [e[0] for e in ph] if ph else []
    ph_hi = [e[1] for e in ph] if ph else []
    s_lo, info_lo = rule_fn(ns, [e[0] for _, e in items], ph_lo, safety, "lo")
    s_hi, info_hi = rule_fn(ns, [e[1] for _, e in items], ph_hi, safety, "hi")
    if s_lo is not None and s_hi is not None and s_lo >= s_hi:
        return None, None, "empty"
    return s_lo, s_hi, "ok"

def grade(s, R, u, side):
    if s is None: return "W"
    if side == "lo":
        return "S" if s >= R + 2*u else ("M" if s >= R - 2*u else "U")
    return "S" if s <= R - 2*u else ("M" if s <= R + 2*u else "U")

def run_ablation(data):
    candidates = [
        ("T22_base", rule_baseline_T22),
        ("A1_addP_p2", make_rule(phase_mode="add", p_max=2.0)),
        ("A2_addP_p1", make_rule(phase_mode="add", p_max=1.0)),
        ("A3_addP_span13_p2", make_rule(phase_mode="add", p_max=2.0, span13_floor=True)),
        ("A4_addP_span13_p1", make_rule(phase_mode="add", p_max=1.0, span13_floor=True)),
        ("B1_mean2_addP_p2", make_rule(phase_mode="add", p_max=2.0, use_ph_mean_n2=True)),
        ("B2_mean2_addP_span13_p2", make_rule(phase_mode="add", p_max=2.0, span13_floor=True, use_ph_mean_n2=True)),
        ("B3_mean2_addP_span13_p1", make_rule(phase_mode="add", p_max=1.0, span13_floor=True, use_ph_mean_n2=True)),
        ("C1_mean2_addP_span13_p2_away", make_rule(phase_mode="add", p_max=2.0, span13_floor=True, use_ph_mean_n2=True, away_monotone_ok=True)),
        ("C2_mean2_addP_span13_p1_away", make_rule(phase_mode="add", p_max=1.0, span13_floor=True, use_ph_mean_n2=True, away_monotone_ok=True)),
        ("C3_mean2_addP_span13_p2_away_hiP", make_rule(phase_mode="add", p_max=2.0, span13_floor=True, use_ph_mean_n2=True, away_monotone_ok=True, allow_o1_span_when_p_high=True)),
        ("C4_mean2_addP_span13_p1_away_hiP", make_rule(phase_mode="add", p_max=1.0, span13_floor=True, use_ph_mean_n2=True, away_monotone_ok=True, allow_o1_span_when_p_high=True)),
        ("D1_addP_span13_p2_away", make_rule(phase_mode="add", p_max=2.0, span13_floor=True, use_ph_mean_n2=False, away_monotone_ok=True)),
        ("D2_addP_span13_p1_away", make_rule(phase_mode="add", p_max=1.0, span13_floor=True, use_ph_mean_n2=False, away_monotone_ok=True)),
    ]

    print(f"{'Rule':<32} | {'T08 m4U':>7} {'T08 U/M':>7} {'T08 F_acc':>9} {'T08 P_yld(S2)':>13} | {'DFX_ex':>10} {'DFX_fc':>8} {'v1b':>6} {'v21 F/T':>7} {'g73 F/T':>7} {'B46':>3} {'W66':>3} {'Eng2':>4}")
    print("-" * 138)
    for name, fn in candidates:
        # T08
        m4_bad = 0; t08_U = 0; t08_M = 0; t08_facc = 0
        t08_yld_all = []; t08_yld_s2 = []
        t08_details = []
        for c in data["t08"]:
            s_lo, s_hi, _ = eval_interval(fn, c["edges_P"], c["ph_P"], c["spec"])
            # check m4 upper bound
            if s_hi is not None and s_hi > c["m4_hi"]:
                m4_bad += 1
            # check grades on BOTH geom and dof
            g_lo_g = grade(s_lo, *c["geom_lo"], "lo")
            g_hi_g = grade(s_hi, *c["geom_hi"], "hi")
            g_lo_d = grade(s_lo, *c["dof_lo"], "lo")
            g_hi_d = grade(s_hi, *c["dof_hi"], "hi")
            for gg, gd in ((g_lo_g, g_lo_d), (g_hi_g, g_hi_d)):
                if gg == "U" or gd == "U": t08_U += 1
                elif gg == "M" or gd == "M": t08_M += 1
            cert_P = (s_lo is not None and s_hi is not None and c["claim_P"][0] >= s_lo and c["claim_P"][1] <= s_hi)
            # Claim F
            sf_lo, sf_hi, _ = eval_interval(fn, c["edges_F"], c["ph_F"], c["spec"])
            cert_F = (sf_lo is not None and sf_hi is not None and c["claim_F"][0] >= sf_lo and c["claim_F"][1] <= sf_hi)
            if cert_F: t08_facc += 1
            both_sound = (g_lo_g == "S" and g_lo_d == "S" and g_hi_g == "S" and g_hi_d == "S" and (s_hi is not None and s_hi <= c["m4_hi"]))
            if cert_P and both_sound and c["feat_passed"]:
                t08_yld_all.append(c["id"])
                if c["stratum"] == "S2_above":
                    t08_yld_s2.append(c["id"])
            if c["feat_passed"]:
                t08_details.append((c["id"], cert_P, f"{g_lo_g}/{g_lo_d}", f"{g_hi_g}/{g_hi_d}", s_hi is not None and s_hi > c["m4_hi"]))

        # DFX
        dfx_ex_c = 0; dfx_ex_U = 0; dfx_ex_M = 0; dfx_fc_c = 0; dfx_fc_U = 0
        for c in data["dfx"]:
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            cert = (s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi)
            gl = grade(s_lo, c["R_lo"], c["u_lo"], "lo"); gh = grade(s_hi, c["R_hi"], c["u_hi"], "hi")
            if c["model"] == "exact":
                dfx_ex_c += int(cert)
                dfx_ex_U += int(gl == "U") + int(gh == "U")
                dfx_ex_M += int(gl == "M") + int(gh == "M")
            else:
                dfx_fc_c += int(cert)
                dfx_fc_U += int(gl == "U") + int(gh == "U")

        # v1b
        v1b_c = 0; v1b_U = 0
        for c in data["v1b"]:
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            cert = (s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi)
            gl = grade(s_lo, c["R_lo"], c["u_lo"], "lo"); gh = grade(s_hi, c["R_hi"], c["u_hi"], "hi")
            v1b_c += int(cert); v1b_U += int(gl == "U") + int(gh == "U")

        # v21
        v21_F = 0; v21_T = 0; v21_U = 0
        for c in data["v21"]:
            if not (c["edges"] and c["counts_ok"] and c["ds_ok"]): continue
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            cert = (s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi)
            if cert and c["truth"] == "false": v21_F += 1
            if cert and c["truth"] == "true": v21_T += 1
            gl = grade(s_lo, c["R_lo"], c["u_lo"], "lo"); gh = grade(s_hi, c["R_hi"], c["u_hi"], "hi")
            v21_U += int(gl == "U") + int(gh == "U")

        # g73
        g73_F = 0; g73_T = 0
        for c in data["g73"]:
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            L, U = c["L"], c["U"]
            for off in (0.005, 0.01, 0.02, 0.03, 0.05):
                for tr, (a, z) in (("T", (L["hi"]*(1+off), U["lo"]*(1-off))),
                                   ("F", (L["lo"]*(1-off), U["lo"]*(1-off))),
                                   ("F", (L["hi"]*(1+off), U["hi"]*(1+off)))):
                    if a >= z: continue
                    acc = (s_lo is not None and s_hi is not None and a >= s_lo and z <= s_hi)
                    if acc:
                        if tr == "T": g73_T += 1
                        else: g73_F += 1

        # bench / wit / eng_finer
        b_c = 0
        for c in data["bench"]:
            if not (c["edges"] and c["counts_ok"] and c["ds_ok"]): continue
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            if s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi: b_c += 1
        w_c = 0
        for c in data["wit"]:
            if not (c["edges"] and c["counts_ok"] and c["ds_ok"]): continue
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            if s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi: w_c += 1
        e_c = 0
        for c in data["eng_finer"]:
            s_lo, s_hi, _ = eval_interval(fn, c["edges"], c["ph"], c["spec"])
            if s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi: e_c += 1

        print(f"{name:<32} | {m4_bad:7d} {t08_U:3d}/{t08_M:<3d} {t08_facc:9d} {len(t08_yld_all):2d}/8 ({len(t08_yld_s2)}/4)  | "
              f"{dfx_ex_c}/5 U{dfx_ex_U}M{dfx_ex_M}  {dfx_fc_c}/3 U{dfx_fc_U}  {v1b_c}/4U{v1b_U} "
              f"{v21_F}/{v21_T}U{v21_U}  {g73_F}/{g73_T:<4d} {b_c:3d} {w_c:3d}  {e_c}/2")
        if name in ("A3_addP_span13_p2", "B2_mean2_addP_span13_p2", "C1_mean2_addP_span13_p2_away", "C2_mean2_addP_span13_p1_away", "C3_mean2_addP_span13_p2_away_hiP"):
            print("    T08 resolved:", " ".join(f"{cid}:{'C' if cp else 'U'}({gl},{gh})" for cid, cp, gl, gh, _ in t08_details))

if __name__ == "__main__":
    data = load_all()
    run_ablation(data)
