"""Stage 4c of Task T20: Mandatory ANALYSIS_PLAN.md:128 stiffness-spectrum verification
for all 21 large Method B edge pencils (6 Gamma + 15 non-Gamma) plus canonical schema
record for the 3 W2a strut_bcc n=30 complex pencils (whose sigma=0.0 inertia check was
already performed as target 0).

Also runs an end-to-end verification of the updated `solve_and_certify_method_b` on both
a Gamma and a non-Gamma pencil (cb_c0.6_w0.2_nu0.342 n=10) against Method A.

Atomic per-pencil checkpointing under tasks/T20/checkpoints/method_b_spectrum/.
Zero edits outside work/tasks/T20/.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

T20_DIR = Path(__file__).resolve().parent
if str(T20_DIR) not in sys.path:
    sys.path.insert(0, str(T20_DIR))

import t20_archive as arch  # noqa: E402
import t20_core as core  # noqa: E402
import t20_domain_engine as dom  # noqa: E402
import skfem_bloch as sb  # noqa: E402

CKPT_DIR = T20_DIR / "checkpoints"
SPEC_DIR = CKPT_DIR / "method_b_spectrum"
SPEC_DIR.mkdir(parents=True, exist_ok=True)


def run_integrated_method_b_unit_check() -> dict[str, Any]:
    """Verify updated solve_and_certify_method_b end-to-end against Method A at both Gamma and R."""
    ck = SPEC_DIR / "unit_check_method_b_gamma_and_R.json"
    ex = core.load_checkpoint(ck)
    if ex is not None and ex.get("passed"):
        print("[RESUME] Integrated Method B unit check (Gamma & R) already passed.", flush=True)
        return ex

    a = arch.load_case_archive("cb_c0.6_w0.2_nu0.342")
    g = a["geometry"]
    nu = float(a["nu"])
    m = core.ExactBoxQ2Model(g["c"], g["w"], 10, nu)
    E_rig = m.rigid_translation_basis()
    recs = arch.dedup_records(a["q2_levels"][10]["records"])

    out_cases: dict[str, Any] = {}
    for label, k_pi in (("Gamma", [0.0, 0.0, 0.0]), ("R", [1.0, 1.0, 1.0])):
        k_rad = np.asarray(k_pi, dtype=np.float64) * np.pi
        rec = next(r for r in recs if np.allclose(r["k"], k_rad, atol=1e-9))
        K, M, mat_info = m.reduced_matrices(k_rad)
        res_a = core.solve_and_certify_method_a(
            K, M, nev=10, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=m.density, use_real_fastpath=True
        )
        f6, f7 = float(rec["f"][5]), float(rec["f"][6])
        sig_mid = sb.f_star_to_sigma(0.5 * (f6 + f7), nu)
        res_b = core.solve_and_certify_method_b(
            K,
            M,
            nu=nu,
            k_rad=k_rad,
            targets=[
                {"band_1based": 6, "side": "below", "lam_hint": float(rec["lam"][5]), "sigma_hint": sig_mid, "m_eff": 1.699e-3},
                {"band_1based": 7, "side": "above", "lam_hint": float(rec["lam"][6]), "sigma_hint": sig_mid, "m_eff": 3.384e-3},
            ],
            use_real_fastpath=True,
            E_rig=E_rig,
            expected_rigid_mass_vol=m.density,
        )
        mb6_a, mb7_a = core.extract_mode_record(res_a, 6), core.extract_mode_record(res_a, 7)
        mb6_b, mb7_b = core.extract_mode_record(res_b, 6), core.extract_mode_record(res_b, 7)
        d6 = abs(mb6_a["lam"] - mb6_b["lam"])
        d7 = abs(mb7_a["lam"] - mb7_b["lam"])
        sa = res_b["stiffness_spectrum_audit"]
        ok = bool(res_b["qualified"] and sa["passed"] and d6 <= 1e-13 and d7 <= 1e-13)
        out_cases[label] = {
            "qualified": bool(res_b["qualified"]),
            "stiffness_spectrum_audit": sa,
            "dlam_b6": d6,
            "dlam_b7": d7,
            "passed": ok,
        }
        print(
            f"  [UnitCheck MethodB {label:5s}] qual={res_b['qualified']} spec_ok={sa['passed']} "
            f"dlam6={d6:.3e} dlam7={d7:.3e} pass={ok}",
            flush=True,
        )
        del K, M
    del m
    core.free_gc()

    res_unit = {
        "case": "cb_c0.6_w0.2_nu0.342",
        "level": 10,
        "cases": out_cases,
        "passed": bool(all(v["passed"] for v in out_cases.values())),
    }
    core.save_checkpoint_atomic(ck, res_unit)
    assert res_unit["passed"], f"Integrated Method B unit check failed: {res_unit}"
    return res_unit


def collect_method_b_checkpoints() -> tuple[list[Path], list[Path], list[Path]]:
    """Return (real_edge_paths, w2a_complex_paths, w4_reused_complex_paths)."""
    real_paths: list[Path] = []
    w2a_paths: list[Path] = []
    w4_reused_paths: list[Path] = []
    for p in sorted(CKPT_DIR.rglob("*.json")):
        if SPEC_DIR in p.parents:
            continue
        d = core.load_checkpoint(p)
        if not isinstance(d, dict):
            continue
        m = d.get("method") or (d.get("solve") or {}).get("method")
        if not (m and "MethodB" in str(m)):
            continue
        if str(m) == "MethodB_real_N":
            real_paths.append(p)
        elif d.get("reused_from"):
            w4_reused_paths.append(p)
        else:
            w2a_paths.append(p)
    return real_paths, w2a_paths, w4_reused_paths


def build_model_for_group(case: str, model_kind: str, level: int, phase: float):
    a = arch.load_case_archive(case)
    nu = float(a["nu"])
    if model_kind == "amm_hex8i":
        m = core.AmmHex8iModel(a["spec"], n=level, nu=nu, phase=phase)
        return m, nu, float(m.density)
    m = dom._build_q2_model(a, level)
    return m, nu, float(m.density)


def backfill_w2a_complex_schema(w2a_paths: list[Path], w4_reused_paths: list[Path]) -> list[dict[str, Any]]:
    """Record canonical stiffness_spectrum_audit on the 3 W2a strut_bcc n=30 complex pencils
    directly from their already-verified sigma_lo=0.0 target-0 Sylvester inertia checks."""
    recs: list[dict[str, Any]] = []
    w2a_map: dict[str, dict[str, Any]] = {}
    for p in w2a_paths:
        d = core.load_checkpoint(p)
        assert d is not None
        tg0 = d["solve"]["targets"][0]
        assert tg0["band_1based"] == 1 and tg0["side"] == "above"
        assert float(tg0["sigma_lo"]) == 0.0
        assert int(tg0["inertia_lo"]) == 0 and bool(tg0["inertia_exact"]) is True
        sa = {
            "is_gamma": False,
            "passed": True,
            "source": "already_verified_in_W2a_target0_sigma_0",
            "zero_shift_inertia": {
                "sigma": 0.0,
                "expected_count": 0,
                "n_neg_complex": int(tg0["inertia_lo"]),
                "odd": 0,
                "n_perturbed": 0,
                "inertia_exact": bool(tg0["inertia_exact"]),
            },
            "max_pardiso_peak_mib": float(d["solve"]["max_pardiso_peak_mib"]),
        }
        d["solve"]["stiffness_spectrum_audit"] = sa
        d["stiffness_spectrum_audit"] = sa
        core.save_checkpoint_atomic(p, d)
        rel = str(p.relative_to(T20_DIR)).replace("\\", "/")
        w2a_map[rel] = sa
        recs.append(
            {
                "checkpoint": rel,
                "case": d["case"],
                "model": d["model"],
                "level": d["level"],
                "phase": d["phase"],
                "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                "method": d["solve"]["method"],
                "is_gamma": False,
                "passed": True,
                "source": "W2a_target0_sigma_0",
            }
        )

    for p in w4_reused_paths:
        d = core.load_checkpoint(p)
        assert d is not None
        src = d["reused_from"]
        assert src in w2a_map, f"Missing W2a source {src} for {p}"
        d["stiffness_spectrum_audit"] = w2a_map[src]
        core.save_checkpoint_atomic(p, d)
    return recs


def update_parent_domain_checkpoints(updated_pencils: dict[Path, dict[str, Any]]) -> None:
    """Propagate updated `stiffness_spectrum_audit` and `qualified` into parent level/checker domain JSONs."""
    # 1. Q2 level domain JSONs (W3 and W4)
    for dom_path in sorted(CKPT_DIR.rglob("*_q2_n30_domain.json")):
        d = core.load_checkpoint(dom_path)
        if not d or "solved_k" not in d:
            continue
        changed = False
        case = d["case"]
        strat = d["stratum"]
        pdir = CKPT_DIR / strat / "pencils_q2"
        for idx_s, sk in list(d["solved_k"].items()):
            if not str(sk.get("method", "")).startswith("MethodB"):
                continue
            k_tag = arch.k_key_str(sk["k_rad"])
            matches = list(pdir.glob(f"{case}_n30_k{int(idx_s):02d}_{k_tag}.json"))
            if matches:
                p_rec = core.load_checkpoint(matches[0])
                if p_rec is not None:
                    d["solved_k"][idx_s] = p_rec
                    changed = True
        if changed:
            # Re-verify competing_k_resolved in case any pencil changed qualification
            for dom_key in ("S_ref", "S_all"):
                if dom_key in d and d[dom_key].get("n_k", 0) > 0:
                    if not all(v.get("qualified") for v in d["solved_k"].values()):
                        d[dom_key]["competing_k_resolved"] = False
            core.save_checkpoint_atomic(dom_path, d)

    # 2. AMM n60 edge-only & master checker JSON (eng_316L)
    amm_e_path = CKPT_DIR / "W3" / "eng_316L_cb_c0.787_w0.06_amm_n60_ph0.json"
    if amm_e_path.exists():
        ed = core.load_checkpoint(amm_e_path)
        if ed and "solved_k" in ed:
            p_amm = CKPT_DIR / "W3" / "pencils_amm" / "eng_316L_cb_c0.787_w0.06_n60_ph0_k16_p1d000000_p1d000000_p1d000000.json"
            p_rec = core.load_checkpoint(p_amm)
            if p_rec is not None:
                ed["solved_k"]["16"] = p_rec
                if not p_rec.get("qualified"):
                    ed["competing_k_resolved"] = False
                core.save_checkpoint_atomic(amm_e_path, ed)
                master_p = CKPT_DIR / "W3" / "eng_316L_cb_c0.787_w0.06_amm_checker.json"
                md = core.load_checkpoint(master_p)
                if md and "levels" in md and "60" in md["levels"]:
                    md["levels"]["60"] = ed
                    core.save_checkpoint_atomic(master_p, md)


def main():
    t0 = time.perf_counter()
    print("=== Stage 4c: Mandatory Method B Stiffness-Spectrum Verification (ANALYSIS_PLAN.md:128) ===", flush=True)

    unit_res = run_integrated_method_b_unit_check()
    real_paths, w2a_paths, w4_reused_paths = collect_method_b_checkpoints()
    print(
        f"Found {len(real_paths)} MethodB_real_N edge pencils, "
        f"{len(w2a_paths)} W2a MethodB_complex_2N pencils (+{len(w4_reused_paths)} reused copies).",
        flush=True,
    )
    assert len(real_paths) == 21, f"Expected 21 MethodB_real_N edge pencils, found {len(real_paths)}"
    assert len(w2a_paths) == 3, f"Expected 3 W2a MethodB_complex_2N pencils, found {len(w2a_paths)}"

    # 1. Backfill canonical schema on W2a complex pencils (already verified sigma=0.0 in target 0)
    w2a_summary = backfill_w2a_complex_schema(w2a_paths, w4_reused_paths)

    # 2. Group the 21 MethodB_real_N pencils by (case, model, level, phase) so each mesh builds once
    groups: dict[tuple[str, str, int, float], list[Path]] = defaultdict(list)
    for p in real_paths:
        d = core.load_checkpoint(p)
        assert d is not None
        groups[(d["case"], d["model"], int(d["level"]), float(d["phase"]))].append(p)

    real_records: list[dict[str, Any]] = []
    updated_pencils: dict[Path, dict[str, Any]] = {}

    for (case, model_kind, level, phase), plist in sorted(groups.items()):
        # Check if all pencils in this group already have saved spectrum checkpoints
        need_build = False
        for p in plist:
            sp_ck = SPEC_DIR / f"{p.stem}_spectrum.json"
            ex_sp = core.load_checkpoint(sp_ck)
            if ex_sp is None or "stiffness_spectrum_audit" not in ex_sp:
                need_build = True
                break

        model = None
        nu = None
        vol = None
        E_rig = None
        if need_build:
            print(f"\n[Build] {case} {model_kind} n={level} ph={phase} ({len(plist)} pencils)...", flush=True)
            model, nu, vol = build_model_for_group(case, model_kind, level, phase)
            E_rig = model.rigid_translation_basis()

        for p in plist:
            d = core.load_checkpoint(p)
            assert d is not None
            sp_ck = SPEC_DIR / f"{p.stem}_spectrum.json"
            ex_sp = core.load_checkpoint(sp_ck)
            if ex_sp is not None and "stiffness_spectrum_audit" in ex_sp:
                sa = ex_sp["stiffness_spectrum_audit"]
                print(
                    f"  [RESUME] {p.name}: is_gamma={sa['is_gamma']} passed={sa['passed']}",
                    flush=True,
                )
            else:
                k_rad = np.asarray(d["k_rad"], dtype=np.float64)
                assert model is not None and nu is not None
                ok_ram, snap = core.check_ram_gate(f"spec_{p.stem}")
                if not ok_ram:
                    raise RuntimeError(f"RAM gate blocked {p.stem}: {snap}")
                K, M, mat_info = model.reduced_matrices(k_rad)
                assert int(K.shape[0]) == int(d["ndof"]), (K.shape[0], d["ndof"])
                strictly_real, _, _ = core.is_strictly_real_pencil(K, M)
                assert strictly_real and core.is_real_vertex_k(k_rad)
                Ks = (0.5 * (K.real + K.real.T)).tocsr()
                Ms = (0.5 * (M.real + M.real.T)).tocsr()
                Ks.sort_indices()
                Ms.sort_indices()
                del K, M
                fro_K = float(np.linalg.norm(Ks.data))
                fro_M = float(np.linalg.norm(Ms.data))
                absK = abs(Ks)
                absM = abs(Ms)

                ps = core.PardisoRealSymNTight(piv_eps=13, max_ir=2)
                try:
                    sa = core.verify_method_b_stiffness_spectrum(
                        Ks,
                        Ms,
                        ps,
                        nu=nu,
                        k_rad=k_rad,
                        use_real=True,
                        fro_K=fro_K,
                        fro_M=fro_M,
                        absK=absK,
                        absM=absM,
                        E_rig=E_rig,
                        expected_rigid_mass_vol=vol,
                        t0=time.perf_counter(),
                        time_cap_s=core.PER_PENCIL_CAP_S,
                    )
                finally:
                    ps.free()
                sa.pop("_last_factor_sigma", None)
                sa.pop("_last_factor_stats", None)
                del Ks, Ms, absK, absM
                core.free_gc()

                ex_sp = {
                    "checkpoint": str(p.relative_to(T20_DIR)).replace("\\", "/"),
                    "case": case,
                    "model": model_kind,
                    "level": level,
                    "phase": phase,
                    "ndof": int(d["ndof"]),
                    "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                    "stiffness_spectrum_audit": sa,
                }
                core.save_checkpoint_atomic(sp_ck, ex_sp)
                if sa["is_gamma"]:
                    ra = sa["rigid_audit"]
                    print(
                        f"  [Gamma OK={sa['passed']}] {p.name}: N(-0.01)={sa['negative_shift_inertia']['n_neg_complex']}, "
                        f"n_rig={ra['n_rigid_found']}, max|lam_rig|={ra['max_rigid_abs_lambda']:.2e}, "
                        f"f4={ra['first_nonrigid_f_star']:.5f}, "
                        f"N(sig_abv)={sa['above_rigid_shift_inertia']['n_neg_complex']}, "
                        f"t={sa['t_total_s']:.1f}s",
                        flush=True,
                    )
                else:
                    zi = sa["zero_shift_inertia"]
                    print(
                        f"  [Non-G OK={sa['passed']}] {p.name}: N(0.0)={zi['n_neg_complex']}, "
                        f"odd={zi['odd']}, pert={zi['n_perturbed']}, t={sa['t_total_s']:.1f}s",
                        flush=True,
                    )

            # Update pencil checkpoint cleanly with stiffness_spectrum_audit and enforce qualification
            d["stiffness_spectrum_audit"] = sa
            if not sa["passed"]:
                d["qualified"] = False
            core.save_checkpoint_atomic(p, d)
            updated_pencils[p] = d
            rec_brief = {
                "checkpoint": str(p.relative_to(T20_DIR)).replace("\\", "/"),
                "case": case,
                "model": model_kind,
                "level": level,
                "phase": phase,
                "ndof": int(d["ndof"]),
                "k_over_pi": [round(x, 6) for x in d["k_over_pi"]],
                "method": d["method"],
                "is_gamma": bool(sa["is_gamma"]),
                "passed": bool(sa["passed"]),
                "max_pardiso_peak_mib": sa["max_pardiso_peak_mib"],
                "t_total_s": sa["t_total_s"],
            }
            if sa["is_gamma"]:
                rec_brief["n_neg_at_m0p01"] = sa["negative_shift_inertia"]["n_neg_complex"]
                rec_brief["n_rigid_found"] = sa["rigid_audit"]["n_rigid_found"]
                rec_brief["max_rigid_abs_lambda"] = sa["rigid_audit"]["max_rigid_abs_lambda"]
                rec_brief["first_nonrigid_f_star"] = sa["rigid_audit"]["first_nonrigid_f_star"]
                rec_brief["sigma_above_rigid"] = sa["above_rigid_shift_inertia"]["sigma"]
                rec_brief["n_neg_above_rigid"] = sa["above_rigid_shift_inertia"]["n_neg_complex"]
                rec_brief["K_rigid_max_abs_err"] = sa["rigid_audit"].get("K_rigid_max_abs_err_vs_0")
                rec_brief["M_rigid_max_abs_err"] = sa["rigid_audit"].get("M_rigid_max_abs_err_vs_vol_I")
            else:
                rec_brief["n_neg_at_0"] = sa["zero_shift_inertia"]["n_neg_complex"]
                rec_brief["odd"] = sa["zero_shift_inertia"]["odd"]
                rec_brief["n_perturbed"] = sa["zero_shift_inertia"]["n_perturbed"]
            real_records.append(rec_brief)

        if model is not None:
            del model
            core.free_gc()

    # 3. Propagate updated pencil records into parent domain checkpoints
    update_parent_domain_checkpoints(updated_pencils)

    n_gamma = sum(1 for r in real_records if r["is_gamma"])
    n_nongamma_real = sum(1 for r in real_records if not r["is_gamma"])
    n_passed_real = sum(1 for r in real_records if r["passed"])
    n_passed_w2a = sum(1 for r in w2a_summary if r["passed"])
    max_rig_lam_all = max(r["max_rigid_abs_lambda"] for r in real_records if r["is_gamma"])

    summary = {
        "stage": "Stage4c_MethodB_StiffnessSpectrum",
        "integrated_unit_check": unit_res,
        "n_method_b_real_pencils": len(real_records),
        "n_method_b_real_gamma": n_gamma,
        "n_method_b_real_nongamma": n_nongamma_real,
        "n_method_b_real_passed": n_passed_real,
        "n_method_b_w2a_complex_nongamma": len(w2a_summary),
        "n_method_b_w2a_complex_passed": n_passed_w2a,
        "n_total_unique_method_b": len(real_records) + len(w2a_summary),
        "all_method_b_passed": bool(
            unit_res["passed"]
            and n_passed_real == len(real_records)
            and n_passed_w2a == len(w2a_summary)
        ),
        "max_gamma_rigid_abs_lambda": max_rig_lam_all,
        "real_edge_records": real_records,
        "w2a_complex_records": w2a_summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": core.memory_snapshot(),
    }
    sum_path = SPEC_DIR / "method_b_spectrum_summary.json"
    core.save_checkpoint_atomic(sum_path, summary)
    print(
        f"\n=== Stage 4c Complete in {summary['elapsed_s']:.1f}s | "
        f"real={n_passed_real}/{len(real_records)} (Gamma={n_gamma}, non-Gamma={n_nongamma_real}) | "
        f"W2a_cplx={n_passed_w2a}/{len(w2a_summary)} | "
        f"max|lam_rig|={max_rig_lam_all:.3e} | all_passed={summary['all_method_b_passed']} ===",
        flush=True,
    )
    if not summary["all_method_b_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
