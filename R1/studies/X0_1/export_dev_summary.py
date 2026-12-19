"""Export machine-readable development evaluation summary (strictly read-only on existing data)
into tasks/X0_1/outputs/development_summary.json using the exact frozen X0_1 _edge_guard."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

X01_DIR = Path(__file__).resolve().parent
WORK_DIR = X01_DIR.parents[1]
REPO_ROOT = WORK_DIR.parents[2]
FROZEN_CODE = X01_DIR / "frozen_code"

sys.dont_write_bytecode = True
sys.path.insert(0, str(FROZEN_CODE))
sys.path.insert(0, str(X01_DIR))

from amm import bloch  # noqa: E402
import dev_rule_ablation as dra  # noqa: E402


def _load_19_cases() -> list[dict]:
    t08_mp = json.loads((X01_DIR / "dev_multiphase3.json").read_text(encoding="utf-8"))
    ref_mp = json.loads((X01_DIR / "dev_mp3_refs.json").read_text(encoding="utf-8"))
    q2_all = json.loads((WORK_DIR / "tasks/T08/q2_references.json").read_text(encoding="utf-8"))
    q2_cells = q2_all["cells"] if "cells" in q2_all else q2_all
    per_cell = {r["cell_id"]: r for r in json.loads((WORK_DIR / "tasks/T08/per_cell_summary.json").read_text(encoding="utf-8"))["rows"]}
    dfx_map = {d["case"]: d for d in (json.loads(p.read_text(encoding="utf-8")) for p in (REPO_ROOT / "results/verification/dolfinx").glob("*.json"))}
    v1b_cells = json.loads((REPO_ROOT / "results/verification/v1b/cells.json").read_text(encoding="utf-8"))["cells"]
    v1b_map = {
        c["id"]: json.loads((REPO_ROOT / f"results/verification/v1b/compare_{c['id']}.json").read_text(encoding="utf-8"))["gap"]
        for c in v1b_cells
        if "gap" in json.loads((REPO_ROOT / f"results/verification/v1b/compare_{c['id']}.json").read_text(encoding="utf-8"))
    }
    v21_res = json.loads((REPO_ROOT / "results/verification/v21_heldout/results.json").read_text(encoding="utf-8"))["cells"]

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
    return all_cases


def _grade(s: float | None, R: float, u: float, side: str) -> str:
    if s is None:
        return "W"
    if side == "lo":
        return "S" if s >= R + 2.0 * u else ("M" if s >= R - 2.0 * u else "U")
    return "S" if s <= R - 2.0 * u else ("M" if s <= R + 2.0 * u else "U")


def eval_19_with_frozen_guard() -> dict:
    cases = _load_19_cases()
    m4_viol = 0
    n_u = 0
    n_m = 0
    n_s = 0
    n_w = 0
    min_margin_2u = 1e9
    min_m4_clearance = 1e9
    false_acc = 0
    by_group = {"T08": 0, "T08_S2": 0, "T08_S3": 0, "dfx_exact": 0, "dfx_fcm": 0, "v1b_q2": 0, "v21_ho": 0}
    per_case = []

    for c in cases:
        per_lo = [[c["all_phases"][str(n)][str(ph)][0] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        per_hi = [[c["all_phases"][str(n)][str(ph)][1] for ph in (0.0, 0.25, 0.5)] for n in (20, 30, 40)]
        f0_lo = [v[0] for v in per_lo]
        f0_hi = [v[0] for v in per_hi]

        sl, il = bloch._edge_guard([20, 30, 40], f0_lo, per_lo[1], bloch.CONVERGENCE_SAFETY, "lo", per_n_phases=per_lo)
        sh, ih = bloch._edge_guard([20, 30, 40], f0_hi, per_hi[1], bloch.CONVERGENCE_SAFETY, "hi", per_n_phases=per_hi)
        crossed = False
        if sl is not None and sh is not None and sl >= sh:
            sl, sh = None, None
            crossed = True

        m4_clear = None
        if sh is not None and c["m4_hi"] is not None:
            m4_clear = float(c["m4_hi"] - sh)
            min_m4_clearance = min(min_m4_clearance, m4_clear)
            if sh > c["m4_hi"]:
                m4_viol += 1

        lo_gs = [_grade(sl, R, u, "lo") for R, u in c["refs_lo"]]
        hi_gs = [_grade(sh, R, u, "hi") for R, u in c["refs_hi"]]
        lo_g = "W" if sl is None else ("U" if "U" in lo_gs else ("M" if "M" in lo_gs else "S"))
        hi_g = "W" if sh is None else ("U" if "U" in hi_gs else ("M" if "M" in hi_gs else "S"))

        for g in (lo_g, hi_g):
            if g == "U":
                n_u += 1
            elif g == "M":
                n_m += 1
            elif g == "S":
                n_s += 1
            else:
                n_w += 1

        lo_m2u = min((sl - R) / (2.0 * u) for R, u in c["refs_lo"]) if sl is not None else None
        hi_m2u = min((R - sh) / (2.0 * u) for R, u in c["refs_hi"]) if sh is not None else None
        if lo_m2u is not None:
            min_margin_2u = min(min_margin_2u, lo_m2u)
        if hi_m2u is not None:
            min_margin_2u = min(min_margin_2u, hi_m2u)

        f_acc = False
        if c["claim_F"] is not None and sl is not None and sh is not None:
            if c["claim_F"][0] >= sl and c["claim_F"][1] <= sh:
                false_acc += 1
                f_acc = True

        p_cert_both_sound = False
        if c["claim_P"] is not None and sl is not None and sh is not None:
            cert = c["claim_P"][0] >= sl and c["claim_P"][1] <= sh
            both_s = (lo_g == "S" and hi_g == "S") and (c["m4_hi"] is None or sh <= c["m4_hi"])
            if cert and both_s:
                p_cert_both_sound = True
                by_group[c["group"]] += 1
                if c["group"] == "T08" and c["stratum"] == "S2_above":
                    by_group["T08_S2"] += 1
                elif c["group"] == "T08" and c["stratum"] == "S3_thick":
                    by_group["T08_S3"] += 1

        per_case.append({
            "group": c["group"],
            "id": c["id"],
            "stratum": c["stratum"],
            "safe_lo": sl,
            "safe_hi": sh,
            "crossed_empty": crossed,
            "lo_branch": il.get("branch"),
            "hi_branch": ih.get("branch"),
            "lo_p": il.get("p"),
            "hi_p": ih.get("p"),
            "lo_grade": lo_g,
            "hi_grade": hi_g,
            "lo_margin_over_2u": lo_m2u,
            "hi_margin_over_2u": hi_m2u,
            "m4_hi_clearance": m4_clear,
            "claim_P_certified_both_sound": p_cert_both_sound,
            "claim_F_false_acceptance": f_acc,
        })

    return {
        "n_resolved_exact_fe_cells": len(cases),
        "m4_upper_bound_violations": m4_viol,
        "min_m4_upper_clearance": float(min_m4_clearance),
        "endpoint_grades": {"unsound": n_u, "marginal": n_m, "sound": n_s, "withheld": n_w},
        "min_exposed_margin_over_2u": float(min_margin_2u),
        "false_acceptances": false_acc,
        "certified_true_both_sound_by_group": by_group,
        "per_case": per_case,
    }


def eval_synthetic_stress_frozen() -> dict:
    rng = np.random.default_rng(42)
    ns = [20, 30, 40]
    hs = [1.0 / n for n in ns]
    C = 0.2
    f0 = 0.6
    rows = []
    for p_true in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0):
        for alpha_lbl, alpha in (("resid_le_0.25P", 0.25), ("brutal_le_0.50P", 0.50)):
            n_exp = 0
            n_viol = 0
            max_overshoot = -1e9
            for kappa in (0.0, 0.2, 0.5, 1.0, 2.0):
                Ps_true = [kappa * C * (h ** p_true) for h in hs]
                for _ in range(1000):
                    per = []
                    for i, h in enumerate(hs):
                        P_i = Ps_true[i]
                        bias = rng.uniform(-alpha * P_i, alpha * P_i)
                        base = f0 + C * (h ** p_true) + bias
                        if P_i > 0:
                            per.append([base - 0.5 * P_i, base, base + 0.5 * P_i])
                        else:
                            per.append([base, base, base])
                    f0_vals = [v[0] for v in per]
                    sh, _ = bloch._edge_guard(ns, f0_vals, per[1], bloch.CONVERGENCE_SAFETY, "hi", per_n_phases=per)
                    if sh is not None:
                        n_exp += 1
                        overshoot = (sh - f0) / (C * hs[2] ** p_true)
                        if overshoot > max_overshoot:
                            max_overshoot = overshoot
                        if sh > f0:
                            n_viol += 1
            rows.append({
                "p_true": p_true,
                "bias_regime": alpha_lbl,
                "alpha": alpha,
                "n_draws": 5000,
                "n_exposed": n_exp,
                "n_violations_sh_gt_f0": n_viol,
                "max_normalized_overshoot": float(max_overshoot),
            })
    return {"rows": rows}


def eval_legacy_single_res_comparison() -> dict:
    import importlib.util
    t22_bloch_path = WORK_DIR / "tasks" / "T22" / "frozen_code" / "amm" / "bloch.py"
    spec_t22 = importlib.util.spec_from_file_location("amm._t22_bloch_mod", str(t22_bloch_path))
    t22_bloch = importlib.util.module_from_spec(spec_t22)
    t22_bloch.__package__ = "amm"
    assert spec_t22 and spec_t22.loader
    spec_t22.loader.exec_module(t22_bloch)
    assert t22_bloch._edge_guard is not bloch._edge_guard

    data = dra.load_all()
    def _t22_base(ns, f, ph, safety, side):
        return t22_bloch._edge_guard(ns, f, ph, safety, side)
    def _legacy_x01(ns, f, ph, safety, side):
        return bloch._edge_guard(ns, f, ph, safety, side, per_n_phases=None)

    out = {}
    for name, fn in (("T22_baseline", _t22_base), ("X0_1_legacy_fallback", _legacy_x01)):
        m4_bad = 0; t08_U = 0; t08_M = 0; t08_facc = 0
        t08_yld_all = []; t08_yld_s2 = []
        for c in data["t08"]:
            s_lo, s_hi, _ = dra.eval_interval(fn, c["edges_P"], c["ph_P"], c["spec"])
            if s_hi is not None and s_hi > c["m4_hi"]:
                m4_bad += 1
            g_lo_g = dra.grade(s_lo, *c["geom_lo"], "lo")
            g_hi_g = dra.grade(s_hi, *c["geom_hi"], "hi")
            g_lo_d = dra.grade(s_lo, *c["dof_lo"], "lo")
            g_hi_d = dra.grade(s_hi, *c["dof_hi"], "hi")
            for gg, gd in ((g_lo_g, g_lo_d), (g_hi_g, g_hi_d)):
                if gg == "U" or gd == "U": t08_U += 1
                elif gg == "M" or gd == "M": t08_M += 1
            cert_P = (s_lo is not None and s_hi is not None and c["claim_P"][0] >= s_lo and c["claim_P"][1] <= s_hi)
            sf_lo, sf_hi, _ = dra.eval_interval(fn, c["edges_F"], c["ph_F"], c["spec"])
            if sf_lo is not None and sf_hi is not None and c["claim_F"][0] >= sf_lo and c["claim_F"][1] <= sf_hi:
                t08_facc += 1
            both_sound = (g_lo_g == "S" and g_lo_d == "S" and g_hi_g == "S" and g_hi_d == "S" and (s_hi is not None and s_hi <= c["m4_hi"]))
            if cert_P and both_sound and c["feat_passed"]:
                t08_yld_all.append(c["id"])
                if c["stratum"] == "S2_above":
                    t08_yld_s2.append(c["id"])

        dfx_ex_c = 0; dfx_ex_U = 0; dfx_ex_M = 0; dfx_fc_c = 0; dfx_fc_U = 0
        for c in data["dfx"]:
            s_lo, s_hi, _ = dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            cert = (s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi)
            gl = dra.grade(s_lo, c["R_lo"], c["u_lo"], "lo"); gh = dra.grade(s_hi, c["R_hi"], c["u_hi"], "hi")
            if c["model"] == "exact":
                dfx_ex_c += int(cert); dfx_ex_U += int(gl == "U") + int(gh == "U"); dfx_ex_M += int(gl == "M") + int(gh == "M")
            else:
                dfx_fc_c += int(cert); dfx_fc_U += int(gl == "U") + int(gh == "U")

        v1b_c = 0; v1b_U = 0
        for c in data["v1b"]:
            s_lo, s_hi, _ = dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            cert = (s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi)
            gl = dra.grade(s_lo, c["R_lo"], c["u_lo"], "lo"); gh = dra.grade(s_hi, c["R_hi"], c["u_hi"], "hi")
            v1b_c += int(cert); v1b_U += int(gl == "U") + int(gh == "U")

        v21_F = 0; v21_T = 0; v21_U = 0
        for c in data["v21"]:
            if not (c["edges"] and c["counts_ok"] and c["ds_ok"]):
                continue
            s_lo, s_hi, _ = dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            cert = (s_lo is not None and s_hi is not None and c["claim"][0] >= s_lo and c["claim"][1] <= s_hi)
            if cert and c["truth"] == "false": v21_F += 1
            if cert and c["truth"] == "true": v21_T += 1
            gl = dra.grade(s_lo, c["R_lo"], c["u_lo"], "lo"); gh = dra.grade(s_hi, c["R_hi"], c["u_hi"], "hi")
            v21_U += int(gl == "U") + int(gh == "U")

        g73_F = 0; g73_T = 0
        for c in data["g73"]:
            s_lo, s_hi, _ = dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            L, U = c["L"], c["U"]
            for off in (0.005, 0.01, 0.02, 0.03, 0.05):
                for tr, (a, z) in (("T", (L["hi"] * (1 + off), U["lo"] * (1 - off))),
                                   ("F", (L["lo"] * (1 - off), U["lo"] * (1 - off))),
                                   ("F", (L["hi"] * (1 + off), U["hi"] * (1 + off)))):
                    if a >= z: continue
                    if s_lo is not None and s_hi is not None and a >= s_lo and z <= s_hi:
                        if tr == "T": g73_T += 1
                        else: g73_F += 1

        b_c = sum(
            1 for c in data["bench"]
            if c["edges"] and c["counts_ok"] and c["ds_ok"]
            and (lambda r: r[0] is not None and r[1] is not None and c["claim"][0] >= r[0] and c["claim"][1] <= r[1])(
                dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            )
        )
        w_c = sum(
            1 for c in data["wit"]
            if c["edges"] and c["counts_ok"] and c["ds_ok"]
            and (lambda r: r[0] is not None and r[1] is not None and c["claim"][0] >= r[0] and c["claim"][1] <= r[1])(
                dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            )
        )
        e_c = sum(
            1 for c in data["eng_finer"]
            if (lambda r: r[0] is not None and r[1] is not None and c["claim"][0] >= r[0] and c["claim"][1] <= r[1])(
                dra.eval_interval(fn, c["edges"], c["ph"], c["spec"])
            )
        )
        out[name] = {
            "T08": {"m4_violations": m4_bad, "unsound": t08_U, "marginal": t08_M, "false_acceptances": t08_facc,
                    "resolved_certified_both_sound": len(t08_yld_all), "resolved_cells": t08_yld_all,
                    "S2_certified_both_sound": len(t08_yld_s2), "S2_cells": t08_yld_s2},
            "dolfinx_exact_5": {"certified": dfx_ex_c, "unsound": dfx_ex_U, "marginal": dfx_ex_M},
            "dolfinx_fcm_3": {"certified": dfx_fc_c, "unsound": dfx_fc_U},
            "v1b_4": {"certified": v1b_c, "unsound": v1b_U},
            "v21_heldout_20": {"false_acceptances": v21_F, "true_certified": v21_T, "unsound": v21_U},
            "g73": {"false_acceptances": g73_F, "true_certified": g73_T},
            "benchmark_46_certified": b_c,
            "witnesses_66_certified": w_c,
            "eng_finer_2_certified": e_c,
        }
    return out


def main() -> None:
    summary = {
        "rule_id": "X0_1_phase_averaged_phase_spread_guarded_v1",
        "exact_19_cell_three_res_phase_averaged": eval_19_with_frozen_guard(),
        "synthetic_adversarial_phase_stress": eval_synthetic_stress_frozen(),
        "legacy_single_res_fallback_ablation": eval_legacy_single_res_comparison(),
    }
    out_path = X01_DIR / "outputs" / "development_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    e19 = summary["exact_19_cell_three_res_phase_averaged"]
    print("19-cell exact-FE/Q2:", e19["m4_upper_bound_violations"], e19["endpoint_grades"], e19["certified_true_both_sound_by_group"], flush=True)
    print("Legacy comparison:", json.dumps(summary["legacy_single_res_fallback_ablation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
