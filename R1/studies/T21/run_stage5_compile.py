"""Task T21 Stage 5: Deterministic Propagation, Five-Gate Qualification Table,
Frozen T08 Reference Threshold Export, and Canonical Layer 1-4 Compilation.

Pure deterministic post-processing reading ONLY verified T21 checkpoints (Stages 0-4)
plus read-only T03 and T20 artifacts. Writes strictly under work/tasks/T21/:
  - fixed_k_shifts.{json,csv}
  - sampled_boundary_shifts.{json,csv}
  - propagated_effects.{json,csv}
  - t21_qualification_table.{json,csv}
  - t08_frozen_reference_thresholds.json
  - t21_summary.json
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T21_DIR = Path(__file__).resolve().parent
if str(T21_DIR) not in sys.path:
    sys.path.insert(0, str(T21_DIR))

import numpy as np  # noqa: E402
import t21_core as c21  # noqa: E402
import fit_and_regrade as far03  # noqa: E402
import run_thinbar_diagnosis as rtb03  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            flat = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, (list, dict)):
                    flat[k] = json.dumps(v)
                else:
                    flat[k] = v
            w.writerow(flat)
    import os
    os.replace(tmp, path)


def _guard_branch_signature(edge_info: dict[str, Any], safe_val: float | None, p_max: float) -> tuple:
    p = edge_info.get("p")
    p_used = edge_info.get("p_used")
    noise = bool(edge_info.get("noise", False))
    drift = bool(edge_info.get("drift_toward_claim", False))
    if p is not None:
        branch = "order_fit_capped" if (p_used is not None and p > p_max + 1e-12) else "order_fit"
    elif safe_val is not None and noise and not drift:
        branch = "noise"
    elif drift:
        branch = "drift_toward_claim"
    else:
        branch = "fail"
    return (branch, p is not None, bool(p is not None and p > p_max + 1e-12), safe_val is not None)


def _fit_branch_signature(fit: dict[str, Any], rel_floor: float = 1e-4) -> tuple:
    seq_cls = str(fit.get("sequence_class"))
    ext_valid = bool(fit.get("extrapolation_valid"))
    e_fin = abs(float(fit["seq"][-1]))
    u = fit.get("u")
    u_floor_active = bool(u is not None and abs(float(u) - rel_floor * e_fin) <= 1e-15 * max(1.0, e_fin))
    p_cap_active = bool(seq_cls == "admissible_order_capped")
    return (seq_cls, ext_valid, p_cap_active, u_floor_active)


def _eval_8_corners_fit(
    h: list[float],
    intervals: list[tuple[float, float]],
    central: list[float],
    refinement_ok: bool = True,
) -> dict[str, Any]:
    """Exact 8-corner propagation through fit_and_regrade.extrapolate_revised."""
    fit_c = far03.extrapolate_revised(h, central, refinement_ok=refinement_ok)
    sig_c = _fit_branch_signature(fit_c)

    corner_fits = []
    sigs = set()
    for bits in itertools.product((0, 1), repeat=3):
        seq = [float(intervals[i][bits[i]]) for i in range(3)]
        fc = far03.extrapolate_revised(h, seq, refinement_ok=refinement_ok)
        corner_fits.append(fc)
        sigs.add(_fit_branch_signature(fc))

    branch_inv = bool(len(sigs) == 1 and next(iter(sigs)) == sig_c)
    exts = [float(fc["ext"]) for fc in corner_fits if fc["ext"] is not None]
    us = [float(fc["u"]) for fc in corner_fits if fc["u"] is not None]
    ps = [float(fc["p_algebraic"]) for fc in corner_fits if fc["p_algebraic"] is not None]
    pus = [float(fc["p_used"]) for fc in corner_fits if fc["p_used"] is not None]

    return {
        "central": fit_c,
        "corners": corner_fits,
        "central_signature": list(sig_c),
        "n_distinct_signatures": len(sigs),
        "fit_branch_invariant": branch_inv,
        "ext_min": min(exts) if exts else None,
        "ext_max": max(exts) if exts else None,
        "u_idx_prop_ext": 0.5 * (max(exts) - min(exts)) if exts else None,
        "u_min": min(us) if us else None,
        "u_max": max(us) if us else None,
        "u_idx_prop_u": 0.5 * (max(us) - min(us)) if us else None,
        "p_min": min(ps) if ps else None,
        "p_max": max(ps) if ps else None,
        "p_used_min": min(pus) if pus else None,
        "p_used_max": max(pus) if pus else None,
    }


def _edge_grade_margin(s: float, side: str, ext: float, u: float) -> tuple[str, float]:
    """Return (grade, positive distance M_grade to nearest active ext +/- 2u boundary)."""
    if side == "lo":
        g = far03.classify_lo(s, ext, u)
        if g == "sound":
            m = s - (ext + 2.0 * u)
        elif g == "marginal":
            m = min((ext + 2.0 * u) - s, s - (ext - 2.0 * u))
        else:
            m = (ext - 2.0 * u) - s
    else:
        g = far03.classify_hi(s, ext, u)
        if g == "sound":
            m = (ext - 2.0 * u) - s
        elif g == "marginal":
            m = min(s - (ext - 2.0 * u), (ext + 2.0 * u) - s)
        else:
            m = s - (ext + 2.0 * u)
    return g, float(m)


def _claim_truth(f_lo_c: float, f_hi_c: float, ext_lo: float, u_lo: float, ext_hi: float, u_hi: float) -> tuple[str, float]:
    """Standard gap-claim truth against reference [ext_lo +/- 2u_lo, ext_hi +/- 2u_hi] + distance M_claim."""
    lo_in = f_lo_c >= ext_lo + 2.0 * u_lo
    hi_in = f_hi_c <= ext_hi - 2.0 * u_hi
    lo_out = f_lo_c < ext_lo - 2.0 * u_lo
    hi_out = f_hi_c > ext_hi + 2.0 * u_hi
    if lo_in and hi_in:
        m = min(f_lo_c - (ext_lo + 2.0 * u_lo), (ext_hi - 2.0 * u_hi) - f_hi_c)
        return "true", float(m)
    if lo_out or hi_out:
        dists = []
        if lo_out:
            dists.append((ext_lo - 2.0 * u_lo) - f_lo_c)
        if hi_out:
            dists.append(f_hi_c - (ext_hi + 2.0 * u_hi))
        return "false", float(max(dists))
    # Indeterminate: distance to leaving indeterminate region
    d_true = max((ext_lo + 2.0 * u_lo) - f_lo_c, f_hi_c - (ext_hi - 2.0 * u_hi))
    d_false = min(f_lo_c - (ext_lo - 2.0 * u_lo), (ext_hi + 2.0 * u_hi) - f_hi_c)
    return "indeterminate", float(min(d_true, d_false))


def _load_t20_checker_32_corners(case: str, rule: str) -> dict[str, Any] | None:
    """Reconstruct exact 32-corner certified checker guard endpoints for `case` from T20's
    verified sampled_boundary_shifts.json & verdict_effects.json."""
    t20_sbs = json.loads((c21.T20_DIR / "sampled_boundary_shifts.json").read_text(encoding="utf-8"))
    t20_ve = json.loads((c21.T20_DIR / "verdict_effects.json").read_text(encoding="utf-8"))
    rows = t20_sbs if isinstance(t20_sbs, list) else t20_sbs.get("rows", t20_sbs.get("boundaries", []))

    # Pull T20 verdict_effects rows for this (case, rule)
    ve_by_side = {}
    for r in t20_ve["edge_decisions"]:
        if r["case"] == case and r["rule"] == rule:
            ve_by_side[r["side"]] = r
    if not ve_by_side:
        return None

    # Pull exact T20 certified boundary intervals for amm_hex8i
    bmap: dict[tuple[int, float, str], tuple[float, float, float]] = {}
    for r in rows:
        if r.get("case") == case and r.get("model") == "amm_hex8i":
            bmap[(int(r["level"]), float(r["phase"]), str(r["side"]))] = (
                float(r["e_lo_cert"]),
                float(r["e_hi_cert"]),
                float(r["e_cert"]),
            )
    if not bmap:
        return None

    # Ladder and phase_n matching T20
    if case == "eng_316L_cb_c0.787_w0.06":
        ns = [30, 40, 60]
        ph_n = 40
        p_max = 1.0 if rule == "G-V15" else 2.0
    else:
        ns = [20, 30, 40]
        ph_n = 30
        p_max = 2.0

    # Check if all 5 levels/phases exist for both sides
    for side in ("lo", "hi"):
        for n in ns:
            if (n, 0.0, side) not in bmap:
                return None
        for ph in (0.25, 0.5):
            if (ph_n, ph, side) not in bmap:
                return None

    # Replay all 32 corners for each side independently using amm.bloch.gap_convergence logic
    out: dict[str, Any] = {"ns": ns, "ph_n": ph_n, "p_max": p_max, "sides": {}}
    for side in ("lo", "hi"):
        ve = ve_by_side.get(side, {})
        iv_n = [bmap[(n, 0.0, side)] for n in ns]
        iv_ph = [bmap[(ph_n, ph, side)] for ph in (0.25, 0.5)]
        ph_idx_in_ns = ns.index(ph_n)

        # Central
        def _eval_one(vals_n: list[float], vals_ph: list[float]) -> float | None:
            edges = {ns[i]: (vals_n[i], vals_n[i] + 1.0) if side == "lo" else (vals_n[i] - 1.0, vals_n[i]) for i in range(3)}
            pe_3 = [edges[ph_n]] + [(v, v + 1.0) if side == "lo" else (v - 1.0, v) for v in vals_ph]
            g = rtb03.replay_guard_with_pmax(edges, pe_3, 0.2, 0.5, p_max=p_max, safety=2.0)
            return g["safe_interval"][0] if side == "lo" else g["safe_interval"][1]

        s_cent = _eval_one([x[2] for x in iv_n], [x[2] for x in iv_ph])
        s_corners = []
        for bits in itertools.product((0, 1), repeat=5):
            vn = [iv_n[i][bits[i]] for i in range(3)]
            vp = [iv_ph[j][bits[3 + j]] for j in range(2)]
            s_corners.append(_eval_one(vn, vp))

        # Note: verify exact consistency with T20's s_cert when finite
        s_t20_cert = ve.get("s_cert")
        s_t20_hist = ve.get("s_hist")
        out["sides"][side] = {
            "t20_outcome": ve.get("outcome"),
            "t20_unresolved_reason": ve.get("unresolved_reason"),
            "s_hist": s_t20_hist,
            "s_t20_cert": s_t20_cert,
            "s_replay_central": s_cent,
            "s_corners_32": s_corners,
            "s_min": min(x for x in s_corners if x is not None) if any(x is not None for x in s_corners) else None,
            "s_max": max(x for x in s_corners if x is not None) if any(x is not None for x in s_corners) else None,
            "all_finite": all(x is not None for x in s_corners),
            "all_none": all(x is None for x in s_corners),
            "u_idx_prop_s": (
                0.5 * (max(s_corners) - min(s_corners))
                if all(x is not None for x in s_corners)
                else None
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Main Stage 5 Compilation
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.perf_counter()
    plan_sha = c21.verify_plan_sha256()
    print(f"=== T21 Stage 5: Deterministic Propagation, Qualification & T08 Export (plan={plan_sha[:12]}...) ===", flush=True)

    ck_root = c21.T21_DIR / "checkpoints"
    s0 = c21.load_checkpoint(ck_root / "stage0_verification.json")
    s1_sum = c21.load_checkpoint(ck_root / "stage1_p1_matched" / "stage1_summary.json")
    s2_sum = c21.load_checkpoint(ck_root / "stage2_p1_sdense" / "stage2_summary.json")
    s3_sum = c21.load_checkpoint(ck_root / "stage3_p2a" / "stage3_summary.json")
    s4_sum = c21.load_checkpoint(ck_root / "stage4_p2b_svox" / "stage4_summary.json")
    assert all(x is not None for x in (s0, s1_sum, s2_sum, s3_sum, s4_sum)), "Missing upstream stage summary checkpoint!"

    t03_gc = json.loads((c21.T03_DIR / "grading_comparison.json").read_text(encoding="utf-8"))
    t03_proto = json.loads((c21.T03_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    p2_spec = c21.load_p2_spec()
    tb_t03 = p2_spec["thinbar_t03"]

    # =========================================================================
    # LAYER 1: Fixed-k Shifts & Certified Brackets (all solved pencils)
    # =========================================================================
    layer1_rows: list[dict[str, Any]] = []
    # Also index solved pencils in memory for Layers 2 & 3
    p1_pencils: dict[tuple[str, int, int], dict[str, Any]] = {}  # (case, m_bar, k_idx) -> rec
    p2_pencils: dict[tuple[str, int], dict[str, Any]] = {}  # (run_key, k_idx) -> rec

    t20_w3_cov = p2_spec["t20_w3_coverage"]
    p2_runs_by_key = p2_spec["runs_by_key"]

    def _append_layer1(rec: dict[str, Any], source_stage: str) -> None:
        if source_stage.startswith("stage3") or source_stage.startswith("stage4"):
            t20_status = c21.classify_t20_w3_pencil_overlap(
                int(rec["level"]),
                float(rec["phase"]),
                rec.get("sampling_mode"),
                str(rec["element"]),
                rec["k_over_pi"],
                coverage=t20_w3_cov,
            )
            rinfo = p2_runs_by_key.get(str(rec["case"]))
            in_k37 = bool(
                any(
                    float(np.linalg.norm(np.asarray(rec["k_rad"], dtype=np.float64) - q)) <= 1e-6
                    for q in p2_spec["ks_amm37"]
                )
            )
            mesh_k37 = bool(rinfo is not None and rinfo["prior_T20_mesh_overlap"] and in_k37)
        else:
            t20_status = "none"
            mesh_k37 = False

        t20_solved = bool(t20_status == "prior_t20_solved")
        t20_excl = bool(t20_status == "prior_t20_inertia_excluded")
        t20_any = bool(t20_solved or t20_excl)

        for side_key in ("lo", "hi"):
            s = rec.get(side_key)
            if not s:
                continue
            cs_val = float(s["float64_cancel_scale"])
            rr_val = float(s["rel_res_K"])
            be_val = float(s["backward_err"])
            cbe_val = float(s["comp_backward_err"])
            res_regime = "cancel_limited" if cs_val >= 1e-11 else "meaningful"
            res_tol_ok = bool(
                (rr_val <= 1e-11 and be_val <= 1e-14)
                if res_regime == "meaningful"
                else (be_val <= 1e-14 and cbe_val <= 5e-15)
            )
            layer1_rows.append(
                {
                    "source_stage": source_stage,
                    "stratum": rec["stratum"],
                    "case": rec["case"],
                    "model": rec["model"],
                    "level": rec["level"],
                    "phase": rec["phase"],
                    "sampling_mode": rec.get("sampling_mode"),
                    "s": rec.get("s"),
                    "element": rec["element"],
                    "ndof": rec["ndof"],
                    "k_index": rec["k_index"],
                    "k_label": rec["k_label"],
                    "k_over_pi": rec["k_over_pi"],
                    "side": side_key,
                    "band_1based": s["band_1based"],
                    "cluster_multiplicity": s["cluster_multiplicity"],
                    "method": rec.get("method"),
                    "qualified": bool(rec.get("qualified")),
                    "prior_T20_status": t20_status,
                    "prior_T20_solved": t20_solved,
                    "prior_T20_inertia_excluded": t20_excl,
                    "prior_T20_any_coverage": t20_any,
                    "prior_T20_mesh_k37_membership": mesh_k37,
                    "prior_T20_checker_overlap": t20_solved,
                    "t03_baseline_available": s["f_t03"] is not None,
                    "f_t03": s["f_t03"],
                    "rel_res_K_t03": s["rel_res_K_t03"],
                    "parlett_df_t03": s["parlett_df_t03"],
                    "f_cert": s["f_cert"],
                    "f_lo_cert": s["f_lo_cert"],
                    "f_hi_cert": s["f_hi_cert"],
                    "u_idx": s["u_idx"],
                    "rel_res_K": rr_val,
                    "backward_err": be_val,
                    "comp_backward_err": cbe_val,
                    "float64_cancel_scale": cs_val,
                    "residual_regime": res_regime,
                    "residual_tol_ok": res_tol_ok,
                    "m_solve_rel_res": s["m_solve_rel_res"],
                    "positive_lower_bound_validated": s["positive_lower_bound_validated"],
                    "herm_ok": rec.get("herm_ok"),
                    "M_spd_ok": rec.get("M_spd_ok"),
                    "stiffness_spectrum_ok": rec.get("stiffness_spectrum_ok"),
                    "all_inertia_exact": rec.get("all_inertia_exact"),
                    "n_odd": rec.get("n_odd"),
                    "n_perturbed": rec.get("n_perturbed"),
                    "certified": s["certified"],
                    "df_signed": s["df_signed"],
                    "df_abs_max": s["df_abs_max"],
                }
            )

    # Load Stage 1 (P1 matched-k: 93 pencils)
    p1_specs = {case: c21.load_p1_case_spec(case) for case in c21.P1_CASES}
    s1_dir = ck_root / "stage1_p1_matched"
    for case in c21.P1_CASES:
        sp = p1_specs[case]
        for m in c21.P1_LADDER:
            for k_idx, k_rad in enumerate(sp["ks_carried"]):
                p = s1_dir / f"{case}_m{m}_k{k_idx:02d}_{c21.k_tag(k_rad)}.json"
                rec = c21.load_checkpoint(p)
                assert rec is not None, f"Missing Stage 1 checkpoint {p}"
                p1_pencils[(case, m, k_idx)] = rec
                _append_layer1(rec, "stage1_p1_matched")

    # Load Stage 2 (P1 promoted + back-eval)
    s2_dir = ck_root / "stage2_p1_sdense"
    p1_screens: dict[tuple[str, int], dict[str, Any]] = {}
    for case in c21.P1_CASES:
        sp = p1_specs[case]
        prom_union = s2_sum["cases"][case]["promoted_k_indices_union"]
        for m in c21.P1_LADDER:
            p1_screens[(case, m)] = c21.load_checkpoint(s2_dir / f"screen_{case}_m{m}.json")
            for k_idx in prom_union:
                k_rad = sp["ks_dense"][k_idx]
                p = s2_dir / "promoted" / f"{case}_m{m}_k{k_idx:03d}_{c21.k_tag(k_rad)}.json"
                rec = c21.load_checkpoint(p)
                assert rec is not None, f"Missing Stage 2 promoted checkpoint {p}"
                p1_pencils[(case, m, k_idx)] = rec
                _append_layer1(rec, "stage2_p1_sdense_promoted")

    # Load Stage 3 (P2a: 168 vertex pencils)
    s3_dir = ck_root / "stage3_p2a"
    for rinfo in p2_spec["runs"]:
        rk = rinfo["run_key"]
        for k_idx, (vname, _) in enumerate(c21.VERTICES_4):
            p = s3_dir / f"{rk}_{vname}.json"
            rec = c21.load_checkpoint(p)
            assert rec is not None, f"Missing Stage 3 checkpoint {p}"
            p2_pencils[(rk, k_idx)] = rec
            _append_layer1(rec, "stage3_p2a_vertex")

    # Load Stage 4 (P2b: S_vox screens & promoted pencils)
    s4_dir = ck_root / "stage4_p2b_svox"
    p2_screens: dict[str, dict[str, Any]] = {}
    for rinfo in p2_spec["runs"]:
        rk = rinfo["run_key"]
        sc = c21.load_checkpoint(s4_dir / f"screen_{rk}.json")
        p2_screens[rk] = sc
        if sc is not None:
            for k_str, ent in sorted(sc.get("screened", {}).items(), key=lambda kv: int(kv[0])):
                if ent.get("promoted"):
                    k_idx = int(k_str)
                    k_rad = p2_spec["ks_vox"][k_idx]
                    pp = s4_dir / "promoted" / f"{rk}_k{k_idx:02d}_{c21.k_tag(k_rad)}.json"
                    pr = c21.load_checkpoint(pp)
                    if pr is not None:
                        p2_pencils[(rk, k_idx)] = pr
                        _append_layer1(pr, "stage4_p2b_svox_promoted")

    lo_rows = [r for r in layer1_rows if r["side"] == "lo"]
    n_l1_pencils = len(lo_rows)
    n_l1_qual = sum(1 for r in lo_rows if r["qualified"])
    n_l1_t20_solved = sum(1 for r in lo_rows if r["prior_T20_solved"])
    n_l1_t20_excl = sum(1 for r in lo_rows if r["prior_T20_inertia_excluded"])
    n_l1_t20_any = sum(1 for r in lo_rows if r["prior_T20_any_coverage"])
    n_l1_t20_mesh_k37 = sum(1 for r in lo_rows if r["prior_T20_mesh_k37_membership"])
    n_l1_t20_mesh_k37_no_prior = sum(
        1 for r in lo_rows if r["prior_T20_mesh_k37_membership"] and not r["prior_T20_any_coverage"]
    )
    n_l1_t03_avail = sum(1 for r in lo_rows if r["t03_baseline_available"])

    meaningful_rows = [r for r in layer1_rows if r["residual_regime"] == "meaningful"]
    cancel_rows = [r for r in layer1_rows if r["residual_regime"] == "cancel_limited"]
    cancel_exc_rows = [r for r in cancel_rows if r["rel_res_K"] > 1e-11]
    residual_regime_summary = {
        "n_mode_rows_total": len(layer1_rows),
        "all_mode_rows_residual_tol_ok": all(r["residual_tol_ok"] for r in layer1_rows),
        "meaningful_regime": {
            "criterion": "float64_cancel_scale < 1e-11 -> require rel_res_K <= 1e-11 and backward_err <= 1e-14",
            "n_rows": len(meaningful_rows),
            "n_passed": sum(1 for r in meaningful_rows if r["residual_tol_ok"]),
            "max_rel_res_K": max(r["rel_res_K"] for r in meaningful_rows),
            "max_backward_err": max(r["backward_err"] for r in meaningful_rows),
            "max_comp_backward_err": max(r["comp_backward_err"] for r in meaningful_rows),
        },
        "cancel_limited_regime": {
            "criterion": "float64_cancel_scale >= 1e-11 -> require backward_err <= 1e-14 and comp_backward_err <= 5e-15",
            "n_rows": len(cancel_rows),
            "n_passed": sum(1 for r in cancel_rows if r["residual_tol_ok"]),
            "min_float64_cancel_scale": min(r["float64_cancel_scale"] for r in cancel_rows),
            "max_float64_cancel_scale": max(r["float64_cancel_scale"] for r in cancel_rows),
            "max_rel_res_K": max(r["rel_res_K"] for r in cancel_rows),
            "max_backward_err": max(r["backward_err"] for r in cancel_rows),
            "max_comp_backward_err": max(r["comp_backward_err"] for r in cancel_rows),
        },
        "cancel_limited_subset_exceeding_ordinary_rel_res_K_1e11": {
            "criterion": "float64_cancel_scale >= 1e-11 and rel_res_K > 1e-11",
            "n_rows": len(cancel_exc_rows),
            "n_passed": sum(1 for r in cancel_exc_rows if r["residual_tol_ok"]),
            "min_float64_cancel_scale": min(r["float64_cancel_scale"] for r in cancel_exc_rows),
            "max_rel_res_K": max(r["rel_res_K"] for r in cancel_exc_rows),
            "max_backward_err": max(r["backward_err"] for r in cancel_exc_rows),
            "max_comp_backward_err": max(r["comp_backward_err"] for r in cancel_exc_rows),
        },
    }

    t20_overlap_by_stage: dict[str, dict[str, int]] = {}
    for st_name in ("stage1_p1_matched", "stage2_p1_sdense_promoted", "stage3_p2a_vertex", "stage4_p2b_svox_promoted"):
        sr = [r for r in lo_rows if r["source_stage"] == st_name]
        t20_overlap_by_stage[st_name] = {
            "total": len(sr),
            "prior_t20_solved": sum(1 for r in sr if r["prior_T20_solved"]),
            "prior_t20_inertia_excluded": sum(1 for r in sr if r["prior_T20_inertia_excluded"]),
            "zero_prior_t20_coverage": sum(1 for r in sr if not r["prior_T20_any_coverage"]),
            "newly_eigensolved": sum(1 for r in sr if not r["prior_T20_solved"]),
            "mesh_k37_membership": sum(1 for r in sr if r["prior_T20_mesh_k37_membership"]),
        }

    # Verify 100% of all 592 solved pencils use canonical complex_2N (0 real_N fast-path uses)
    n_complex2n_pencils = sum(1 for r in lo_rows if r["method"] in ("MethodA_complex_2N", "MethodB_complex_2N"))
    n_realn_pencils = n_l1_pencils - n_complex2n_pencils
    assert n_realn_pencils == 0, f"Found {n_realn_pencils} real_N pencils despite disabled Stage 0 fast path!"

    print(
        f"[Layer 1] {n_l1_pencils} solved pencils ({len(layer1_rows)} mode rows): "
        f"{n_l1_qual}/{n_l1_pencils} qualified ({n_complex2n_pencils}/{n_l1_pencils} canonical complex_2N, {n_realn_pencils} real_N), "
        f"{n_l1_t20_solved} prior-T20-solved, "
        f"{n_l1_t20_excl} prior-T20-inertia-excluded, {n_l1_pencils - n_l1_t20_any} zero-prior-T20-coverage "
        f"({n_l1_pencils - n_l1_t20_solved} newly eigensolved; {n_l1_t20_mesh_k37} mesh+K37 membership), "
        f"{n_l1_t03_avail} with T03 baseline; residual regimes: {len(meaningful_rows)} meaningful + "
        f"{len(cancel_rows)} cancel-limited ({len(cancel_exc_rows)} rel_K>1e-11), all_ok={residual_regime_summary['all_mode_rows_residual_tol_ok']}.",
        flush=True,
    )

    l1_payload = {
        "layer": "Layer1_fixed_k_shifts",
        "n_pencils_total": n_l1_pencils,
        "n_pencils_qualified": n_l1_qual,
        "n_pencils_complex_2N": n_complex2n_pencils,
        "n_pencils_real_N": n_realn_pencils,
        "n_pencils_prior_T20_solved": n_l1_t20_solved,
        "n_pencils_prior_T20_inertia_excluded": n_l1_t20_excl,
        "n_pencils_prior_T20_any_coverage": n_l1_t20_any,
        "n_pencils_zero_prior_T20_coverage": n_l1_pencils - n_l1_t20_any,
        "n_pencils_newly_eigensolved": n_l1_pencils - n_l1_t20_solved,
        "n_pencils_prior_T20_mesh_k37_membership": n_l1_t20_mesh_k37,
        "n_pencils_prior_T20_mesh_k37_no_prior_coverage": n_l1_t20_mesh_k37_no_prior,
        "t20_overlap_by_stage": t20_overlap_by_stage,
        "n_pencils_with_t03_baseline": n_l1_t03_avail,
        "n_mode_rows": len(layer1_rows),
        "residual_regime_summary": residual_regime_summary,
        "rows": layer1_rows,
    }
    c21.save_checkpoint_atomic(c21.T21_DIR / "fixed_k_shifts.json", l1_payload)
    _write_csv(c21.T21_DIR / "fixed_k_shifts.csv", layer1_rows)

    # =========================================================================
    # LAYER 2: Sampled-Boundary Shifts (Matched-k vs Re-Searched Domain)
    # =========================================================================
    layer2_rows: list[dict[str, Any]] = []

    def _compute_boundary_from_pencils(
        recs: list[dict[str, Any]],
        side: str,
    ) -> dict[str, Any]:
        assert recs, "Empty pencil list for boundary calculation"
        if side == "lo":
            best = max(recs, key=lambda r: float(r["lo"]["f_cert"]))
            e_cert = float(best["lo"]["f_cert"])
            e_lo = float(max(r["lo"]["f_lo_cert"] for r in recs))
            e_hi = float(max(r["lo"]["f_hi_cert"] for r in recs))
            overlaps = [
                r["k_label"]
                for r in recs
                if r["k_index"] != best["k_index"] and float(r["lo"]["f_hi_cert"]) >= float(best["lo"]["f_lo_cert"])
            ]
        else:
            best = min(recs, key=lambda r: float(r["hi"]["f_cert"]))
            e_cert = float(best["hi"]["f_cert"])
            e_lo = float(min(r["hi"]["f_lo_cert"] for r in recs))
            e_hi = float(min(r["hi"]["f_hi_cert"] for r in recs))
            overlaps = [
                r["k_label"]
                for r in recs
                if r["k_index"] != best["k_index"] and float(r["hi"]["f_lo_cert"]) <= float(best["hi"]["f_hi_cert"])
            ]
        return {
            "e_cert": e_cert,
            "e_lo_cert": e_lo,
            "e_hi_cert": e_hi,
            "u_idx": 0.5 * (e_hi - e_lo),
            "extremizer_k_index": int(best["k_index"]),
            "extremizer_k_label": str(best["k_label"]),
            "extremizer_k_over_pi": list(best["k_over_pi"]),
            "competing_k_overlap": bool(len(overlaps) > 0),
            "n_overlapping_competitors": len(overlaps),
            "overlapping_k_labels": overlaps,
        }

    # Index P1 boundaries: p1_bmap[(case, m_bar, domain, side)] = row
    p1_bmap: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    p1_screen_shift_audit = {
        "n_excluded_checks_verified": 0,
        "all_complex_2N_and_strictly_valid": True,
        "min_lo_margin_f": float("inf"),
        "min_hi_margin_f": float("inf"),
    }
    for case in c21.P1_CASES:
        sp = p1_specs[case]
        prom_union = s2_sum["cases"][case]["promoted_k_indices_union"]
        prom_union_set = set(int(ki) for ki in prom_union)
        for m in c21.P1_LADDER:
            t03_recs = sp["raw_t03"]["levels"][str(m)]["records"]
            t03_lo_rec = max(t03_recs, key=lambda r: float(r["f_band_lo"]))
            t03_hi_rec = min(t03_recs, key=lambda r: float(r["f_band_hi"]))

            carried_recs = [p1_pencils[(case, m, ki)] for ki in range(sp["n_carried"])]
            dense_recs = carried_recs + [p1_pencils[(case, m, ki)] for ki in prom_union]
            scr = p1_screens[(case, m)]
            sc_map = scr.get("screened", {})
            # Keep solved vs inertia-excluded strictly disjoint so n_solved + n_inertia_excluded + n_unresolved == domain_size
            n_excl_disjoint = sum(
                1
                for k_str, v in sc_map.items()
                if v.get("status") == "excluded" and int(k_str) not in prom_union_set
            )
            n_excl_back_eval = sum(
                1
                for k_str, v in sc_map.items()
                if v.get("status") == "excluded" and int(k_str) in prom_union_set
            )
            n_unres_scr = sum(
                1
                for k_str, v in sc_map.items()
                if int(k_str) not in prom_union_set
                and v.get("status") not in ("excluded", "promoted", "promoted_unexpected_count")
            )
            all_carried_qual = all(r.get("qualified") and r.get("method") == "MethodA_complex_2N" for r in carried_recs)
            all_dense_qual = all(r.get("qualified") and r.get("method") == "MethodA_complex_2N" for r in dense_recs)

            b_den_lo = _compute_boundary_from_pencils(dense_recs, "lo")
            b_den_hi = _compute_boundary_from_pencils(dense_recs, "hi")
            # Re-verify every disjoint inertia-excluded wave vector strictly against the canonical complex_2N boundaries
            all_excl_shifts_valid = True
            for k_str, v in sc_map.items():
                if v.get("status") == "excluded" and int(k_str) not in prom_union_set:
                    in_lo = v.get("inertia_lo", {})
                    in_hi = v.get("inertia_hi", {})
                    f_sig_lo = float(c21.sb.lam_to_f_star(float(v["sigma_lo_screen"]), sp["nu"]))
                    f_sig_hi = float(c21.sb.lam_to_f_star(float(v["sigma_hi_screen"]), sp["nu"]))
                    m_lo = float(b_den_lo["e_lo_cert"] - f_sig_lo)
                    m_hi = float(f_sig_hi - b_den_hi["e_hi_cert"])
                    ok_ent = bool(
                        in_lo.get("mode") == "complex_2N"
                        and in_hi.get("mode") == "complex_2N"
                        and in_lo.get("odd") == 0
                        and in_lo.get("n_perturbed") == 0
                        and in_hi.get("odd") == 0
                        and in_hi.get("n_perturbed") == 0
                        and in_lo.get("n_neg_complex") == sp["below_band"]
                        and in_hi.get("n_neg_complex") == sp["below_band"]
                        and m_lo > 0.0
                        and m_hi > 0.0
                    )
                    if not ok_ent:
                        all_excl_shifts_valid = False
                    p1_screen_shift_audit["n_excluded_checks_verified"] += 1
                    p1_screen_shift_audit["min_lo_margin_f"] = min(p1_screen_shift_audit["min_lo_margin_f"], m_lo)
                    p1_screen_shift_audit["min_hi_margin_f"] = min(p1_screen_shift_audit["min_hi_margin_f"], m_hi)
            if not all_excl_shifts_valid:
                p1_screen_shift_audit["all_complex_2N_and_strictly_valid"] = False
            dense_resolved = bool(scr.get("complete") and n_unres_scr == 0 and all_dense_qual and all_excl_shifts_valid)

            for side in ("lo", "hi"):
                t03_e = float(t03_lo_rec["f_band_lo"] if side == "lo" else t03_hi_rec["f_band_hi"])
                t03_k = str(t03_lo_rec["label"] if side == "lo" else t03_hi_rec["label"])

                b_car = _compute_boundary_from_pencils(carried_recs, side)
                b_den = b_den_lo if side == "lo" else b_den_hi
                delta_dom = float(b_den["e_cert"] - b_car["e_cert"])
                delta_dom_abs_max = float(
                    max(abs(b_den["e_hi_cert"] - b_car["e_lo_cert"]), abs(b_den["e_lo_cert"] - b_car["e_hi_cert"]))
                )

                for dom_name, b, recs_used, resolved, n_ex, n_ex_be, n_un in [
                    ("S_carried", b_car, carried_recs, all_carried_qual, 0, 0, 0 if all_carried_qual else 1),
                    ("S_dense", b_den, dense_recs, dense_resolved, n_excl_disjoint, n_excl_back_eval, n_unres_scr),
                ]:
                    de_signed = float(b["e_cert"] - t03_e)
                    de_abs_max = float(max(abs(b["e_hi_cert"] - t03_e), abs(b["e_lo_cert"] - t03_e)))
                    dom_sz = sp["n_carried"] if dom_name == "S_carried" else sp["n_dense"]
                    assert len(recs_used) + n_ex + n_un == dom_sz, (
                        f"Disjoint partition mismatch on {case} m={m} {dom_name}: "
                        f"solved={len(recs_used)} + excl={n_ex} + unres={n_un} != {dom_sz}"
                    )
                    row = {
                        "stratum": sp["sub_id"],
                        "case": case,
                        "model": "sync_Q2_hex27",
                        "level": m,
                        "phase": 0.0,
                        "sampling_mode": None,
                        "element": "hex27",
                        "domain": dom_name,
                        "domain_size": dom_sz,
                        "side": side,
                        "band_1based": sp["below_band"] if side == "lo" else sp["below_band"] + 1,
                        "e_t03": t03_e,
                        "extremizer_k_t03": t03_k,
                        "e_cert": b["e_cert"],
                        "e_lo_cert": b["e_lo_cert"],
                        "e_hi_cert": b["e_hi_cert"],
                        "u_idx": b["u_idx"],
                        "de_signed_vs_t03": de_signed,
                        "de_abs_max_vs_t03": de_abs_max,
                        "delta_domain_vs_matched": 0.0 if dom_name == "S_carried" else delta_dom,
                        "delta_domain_abs_max": 0.0 if dom_name == "S_carried" else delta_dom_abs_max,
                        "extremizer_k_cert": b["extremizer_k_label"],
                        "extremizer_k_over_pi": b["extremizer_k_over_pi"],
                        "extremizer_changed_vs_t03": bool(b["extremizer_k_label"] != t03_k),
                        "extremizer_changed_by_domain": bool(b_den["extremizer_k_label"] != b_car["extremizer_k_label"])
                        if dom_name == "S_dense"
                        else False,
                        "competing_k_overlap": b["competing_k_overlap"],
                        "n_overlapping_competitors": b["n_overlapping_competitors"],
                        "overlapping_k_labels": b["overlapping_k_labels"],
                        "competing_k_resolved": resolved,
                        "n_solved": len(recs_used),
                        "n_inertia_excluded": n_ex,
                        "n_initially_excluded_then_back_evaluated": n_ex_be,
                        "n_unresolved": n_un,
                        "gated_reason": None,
                    }
                    layer2_rows.append(row)
                    p1_bmap[(case, m, dom_name, side)] = row

    # Index P2 boundaries: p2_bmap[(run_key, domain, side)] = row
    p2_bmap: dict[tuple[str, str, str], dict[str, Any]] = {}
    p2_screen_shift_audit = {
        "n_excluded_checks_verified": 0,
        "all_complex_2N_and_strictly_valid": True,
        "min_lo_margin_f": float("inf"),
        "min_hi_margin_f": float("inf"),
    }
    for rinfo in p2_spec["runs"]:
        rk = rinfo["run_key"]
        n = rinfo["n"]
        ph = rinfo["phase"]
        smode = rinfo["sampling_mode"]
        elem = rinfo["element"]
        sub_stratum = f"P2-n{n}" if n <= 40 else ("P2-n60-ph0" if ph == 0.0 else "P2-n60-ph25_50")
        t03_run = rinfo["t03_run"]

        vert_recs = [p2_pencils[(rk, ki)] for ki in range(4)]
        scr = p2_screens.get(rk)
        sc_map = scr.get("screened", {}) if scr else {}
        prom_recs = []
        prom_k_set = set()
        for k_str, ent in sorted(sc_map.items(), key=lambda kv: int(kv[0])):
            if ent.get("promoted") and (rk, int(k_str)) in p2_pencils:
                prom_recs.append(p2_pencils[(rk, int(k_str))])
                prom_k_set.add(int(k_str))
        vox_recs = vert_recs + prom_recs
        n_excl = sum(1 for k_str, v in sc_map.items() if v.get("status") == "excluded" and int(k_str) not in prom_k_set)
        n_unres_scr = (35 - len(sc_map)) + sum(
            1
            for k_str, v in sc_map.items()
            if int(k_str) not in prom_k_set
            and v.get("status") != "excluded"
        )
        all_vert_qual = all(
            r.get("qualified") and r.get("method") in ("MethodA_complex_2N", "MethodB_complex_2N") for r in vert_recs
        )
        all_vox_qual = all(
            r.get("qualified") and r.get("method") in ("MethodA_complex_2N", "MethodB_complex_2N") for r in vox_recs
        )
        b_x_lo = _compute_boundary_from_pencils(vox_recs, "lo")
        b_x_hi = _compute_boundary_from_pencils(vox_recs, "hi")
        all_vox_excl_valid = True
        if scr and scr.get("complete") and n_unres_scr == 0:
            for k_str, v in sc_map.items():
                if v.get("status") == "excluded" and int(k_str) not in prom_k_set:
                    in_lo = v.get("inertia_lo", {})
                    in_hi = v.get("inertia_hi", {})
                    f_sig_lo = float(c21.sb.lam_to_f_star(float(v["sigma_lo_screen"]), c21.THINBAR_NU))
                    f_sig_hi = float(c21.sb.lam_to_f_star(float(v["sigma_hi_screen"]), c21.THINBAR_NU))
                    m_lo = float(b_x_lo["e_lo_cert"] - f_sig_lo)
                    m_hi = float(f_sig_hi - b_x_hi["e_hi_cert"])
                    ok_ent = bool(
                        in_lo.get("mode") == "complex_2N"
                        and in_hi.get("mode") == "complex_2N"
                        and in_lo.get("odd") == 0
                        and in_lo.get("n_perturbed") == 0
                        and in_hi.get("odd") == 0
                        and in_hi.get("n_perturbed") == 0
                        and in_lo.get("n_neg_complex") == c21.THINBAR_NB
                        and in_hi.get("n_neg_complex") == c21.THINBAR_NB
                        and m_lo > 0.0
                        and m_hi > 0.0
                    )
                    if not ok_ent:
                        all_vox_excl_valid = False
                    p2_screen_shift_audit["n_excluded_checks_verified"] += 1
                    p2_screen_shift_audit["min_lo_margin_f"] = min(p2_screen_shift_audit["min_lo_margin_f"], m_lo)
                    p2_screen_shift_audit["min_hi_margin_f"] = min(p2_screen_shift_audit["min_hi_margin_f"], m_hi)
        if not all_vox_excl_valid:
            p2_screen_shift_audit["all_complex_2N_and_strictly_valid"] = False
        vox_complete = bool(scr and scr.get("complete") and n_unres_scr == 0 and all_vox_qual and all_vox_excl_valid)
        gated_reason = scr.get("gated_reason") if scr else "not_screened"

        for side in ("lo", "hi"):
            t03_e = float(t03_run["envelope_lo"] if side == "lo" else t03_run["envelope_hi"])
            t03_k = str(t03_run["envelope_lo_k"] if side == "lo" else t03_run["envelope_hi_k"])

            b_v = _compute_boundary_from_pencils(vert_recs, side)
            b_x = b_x_lo if side == "lo" else b_x_hi
            delta_dom = float(b_x["e_cert"] - b_v["e_cert"])
            delta_dom_abs_max = float(
                max(abs(b_x["e_hi_cert"] - b_v["e_lo_cert"]), abs(b_x["e_lo_cert"] - b_v["e_hi_cert"]))
            )

            for dom_name, b, recs_used, resolved, n_ex, n_un, gr in [
                ("S_vert", b_v, vert_recs, all_vert_qual, 0, 0 if all_vert_qual else 1, None),
                ("S_vox", b_x, vox_recs, vox_complete, n_excl, n_unres_scr, None if vox_complete else gated_reason),
            ]:
                de_signed = float(b["e_cert"] - t03_e)
                de_abs_max = float(max(abs(b["e_hi_cert"] - t03_e), abs(b["e_lo_cert"] - t03_e)))
                dom_sz = 4 if dom_name == "S_vert" else 39
                assert len(recs_used) + n_ex + n_un == dom_sz, (
                    f"Disjoint partition mismatch on {rk} {dom_name}: "
                    f"solved={len(recs_used)} + excl={n_ex} + unres={n_un} != {dom_sz}"
                )
                row = {
                    "stratum": sub_stratum,
                    "case": rk,
                    "model": f"amm_{elem}",
                    "level": n,
                    "phase": ph,
                    "sampling_mode": smode,
                    "element": elem,
                    "domain": dom_name,
                    "domain_size": dom_sz,
                    "side": side,
                    "band_1based": 6 if side == "lo" else 7,
                    "e_t03": t03_e,
                    "extremizer_k_t03": t03_k,
                    "e_cert": b["e_cert"],
                    "e_lo_cert": b["e_lo_cert"],
                    "e_hi_cert": b["e_hi_cert"],
                    "u_idx": b["u_idx"],
                    "de_signed_vs_t03": de_signed,
                    "de_abs_max_vs_t03": de_abs_max,
                    "delta_domain_vs_matched": 0.0 if dom_name == "S_vert" else delta_dom,
                    "delta_domain_abs_max": 0.0 if dom_name == "S_vert" else delta_dom_abs_max,
                    "extremizer_k_cert": b["extremizer_k_label"],
                    "extremizer_k_over_pi": b["extremizer_k_over_pi"],
                    "extremizer_changed_vs_t03": bool(b["extremizer_k_label"] != t03_k),
                    "extremizer_changed_by_domain": bool(b_x["extremizer_k_label"] != b_v["extremizer_k_label"])
                    if dom_name == "S_vox"
                    else False,
                    "competing_k_overlap": b["competing_k_overlap"],
                    "n_overlapping_competitors": b["n_overlapping_competitors"],
                    "overlapping_k_labels": b["overlapping_k_labels"],
                    "competing_k_resolved": resolved,
                    "n_solved": len(recs_used),
                    "n_inertia_excluded": n_ex,
                    "n_initially_excluded_then_back_evaluated": 0,
                    "n_unresolved": n_un,
                    "gated_reason": gr,
                }
                layer2_rows.append(row)
                p2_bmap[(rk, dom_name, side)] = row

            # Also add S_kept_GR ({Gamma, R}) for n=20,30,40 default meshes (matching T03 kept_GR replay)
            if n in (20, 30, 40) and smode == "default":
                gr_recs = [p2_pencils[(rk, 0)], p2_pencils[(rk, 3)]]  # Gamma, R
                b_gr = _compute_boundary_from_pencils(gr_recs, side)
                t03_gr = (
                    max(t03_run["k_results"]["Gamma"]["f_band_lo"], t03_run["k_results"]["R"]["f_band_lo"])
                    if side == "lo"
                    else min(t03_run["k_results"]["Gamma"]["f_band_hi"], t03_run["k_results"]["R"]["f_band_hi"])
                )
                row_gr = {
                    "stratum": sub_stratum,
                    "case": rk,
                    "model": f"amm_{elem}",
                    "level": n,
                    "phase": ph,
                    "sampling_mode": smode,
                    "element": elem,
                    "domain": "S_kept_GR",
                    "domain_size": 2,
                    "side": side,
                    "band_1based": 6 if side == "lo" else 7,
                    "e_t03": float(t03_gr),
                    "extremizer_k_t03": "R" if side == "lo" else ("R" if t03_run["k_results"]["R"]["f_band_hi"] < t03_run["k_results"]["Gamma"]["f_band_hi"] else "Gamma"),
                    "e_cert": b_gr["e_cert"],
                    "e_lo_cert": b_gr["e_lo_cert"],
                    "e_hi_cert": b_gr["e_hi_cert"],
                    "u_idx": b_gr["u_idx"],
                    "de_signed_vs_t03": float(b_gr["e_cert"] - t03_gr),
                    "de_abs_max_vs_t03": float(max(abs(b_gr["e_hi_cert"] - t03_gr), abs(b_gr["e_lo_cert"] - t03_gr))),
                    "delta_domain_vs_matched": float(b_gr["e_cert"] - b_v["e_cert"]),
                    "delta_domain_abs_max": float(max(abs(b_gr["e_hi_cert"] - b_v["e_lo_cert"]), abs(b_gr["e_lo_cert"] - b_v["e_hi_cert"]))),
                    "extremizer_k_cert": b_gr["extremizer_k_label"],
                    "extremizer_k_over_pi": b_gr["extremizer_k_over_pi"],
                    "extremizer_changed_vs_t03": False,
                    "extremizer_changed_by_domain": False,
                    "competing_k_overlap": b_gr["competing_k_overlap"],
                    "n_overlapping_competitors": b_gr["n_overlapping_competitors"],
                    "overlapping_k_labels": b_gr["overlapping_k_labels"],
                    "competing_k_resolved": all(r.get("qualified") for r in gr_recs),
                    "n_solved": 2,
                    "n_inertia_excluded": 0,
                    "n_initially_excluded_then_back_evaluated": 0,
                    "n_unresolved": 0,
                    "gated_reason": None,
                }
                layer2_rows.append(row_gr)
                p2_bmap[(rk, "S_kept_GR", side)] = row_gr

    print(
        f"[Layer 2] {len(layer2_rows)} sampled-boundary evaluations compiled; "
        f"re-verified {p1_screen_shift_audit['n_excluded_checks_verified']} P1 and "
        f"{p2_screen_shift_audit['n_excluded_checks_verified']} P2 inertia exclusions against complex_2N boundaries.",
        flush=True,
    )
    l2_payload = {
        "layer": "Layer2_sampled_boundary_shifts",
        "n_rows": len(layer2_rows),
        "p1_screening_shift_audit": p1_screen_shift_audit,
        "p2_screening_shift_audit": p2_screen_shift_audit,
        "p1_s_dense_all_resolved": all(
            p1_bmap[(c, m, "S_dense", s)]["competing_k_resolved"]
            for c in c21.P1_CASES
            for m in c21.P1_LADDER
            for s in ("lo", "hi")
        ),
        "p1_max_delta_domain_lo": float(
            max(abs(p1_bmap[(c, m, "S_dense", "lo")]["delta_domain_vs_matched"]) for c in c21.P1_CASES for m in c21.P1_LADDER)
        ),
        "p1_max_delta_domain_hi": float(
            max(abs(p1_bmap[(c, m, "S_dense", "hi")]["delta_domain_vs_matched"]) for c in c21.P1_CASES for m in c21.P1_LADDER)
        ),
        "p2_s_vox_complete_meshes": int(s4_sum["n_meshes_complete"]),
        "p2_s_vox_total_meshes": int(s4_sum["n_meshes_total"]),
        "rows": layer2_rows,
    }
    c21.save_checkpoint_atomic(c21.T21_DIR / "sampled_boundary_shifts.json", l2_payload)
    _write_csv(c21.T21_DIR / "sampled_boundary_shifts.csv", layer2_rows)

    # =========================================================================
    # LAYER 3A: P1 8-Corner Reference Fits & 256/8-Corner Joint Grading
    # =========================================================================
    p1_fit_rows: list[dict[str, Any]] = []
    p1_fit_index: dict[tuple[str, str, str, str], dict[str, Any]] = {}  # (case, dom, h_metric, side) -> fit_bundle
    p1_grade_rows: list[dict[str, Any]] = []
    p1_claim_rows: list[dict[str, Any]] = []

    for case in c21.P1_CASES:
        sp = p1_specs[case]
        raw = sp["raw_t03"]
        h_map = {"h_geom": list(raw["h_geom"]), "h_dof": list(raw["h_dof"])}
        t03_env = raw["envelope_fits"]

        for dom in ("S_carried", "S_dense"):
            for h_metric, h_vals in h_map.items():
                for side in ("lo", "hi"):
                    t03_fit = t03_env[f"fit_{side}_{h_metric}"]
                    b2 = p1_bmap[(case, 2, dom, side)]
                    b3 = p1_bmap[(case, 3, dom, side)]
                    b4 = p1_bmap[(case, 4, dom, side)]
                    ivs = [(b2["e_lo_cert"], b2["e_hi_cert"]), (b3["e_lo_cert"], b3["e_hi_cert"]), (b4["e_lo_cert"], b4["e_hi_cert"])]
                    cent = [b2["e_cert"], b3["e_cert"], b4["e_cert"]]
                    prop = _eval_8_corners_fit(h_vals, ivs, cent, refinement_ok=True)
                    p1_fit_index[(case, dom, h_metric, side)] = prop

                    fc = prop["central"]
                    ext_t03 = float(t03_fit["ext"])
                    u_t03 = float(t03_fit["u"])
                    ext_c = float(fc["ext"]) if fc["ext"] is not None else None
                    u_c = float(fc["u"]) if fc["u"] is not None else None
                    d_ext = (ext_c - ext_t03) if ext_c is not None else None
                    d_u = (u_c - u_t03) if u_c is not None else None
                    m_eff_ref = min(u_t03, u_c) if u_c is not None else u_t03
                    tau_ref = 0.10 * m_eff_ref
                    comb_ext = (abs(d_ext) + prop["u_idx_prop_ext"]) if (d_ext is not None and prop["u_idx_prop_ext"] is not None) else None
                    comb_u = (abs(d_u) + prop["u_idx_prop_u"]) if (d_u is not None and prop["u_idx_prop_u"] is not None) else None
                    comb_m4 = abs(b4["de_signed_vs_t03"]) + b4["u_idx"]
                    max_comb_ref = max(x for x in (comb_ext, comb_u, comb_m4) if x is not None)

                    p1_fit_rows.append(
                        {
                            "stratum": sp["sub_id"],
                            "case": case,
                            "domain": dom,
                            "h_metric": h_metric,
                            "side": side,
                            "sequence_class_t03": t03_fit["sequence_class"],
                            "sequence_class_cert": fc["sequence_class"],
                            "fit_branch_invariant": prop["fit_branch_invariant"],
                            "fit_branch_matches_t03": bool(fc["sequence_class"] == t03_fit["sequence_class"]),
                            "ext_t03": ext_t03,
                            "ext_cert": ext_c,
                            "ext_min": prop["ext_min"],
                            "ext_max": prop["ext_max"],
                            "d_ext_signed": d_ext,
                            "u_idx_prop_ext": prop["u_idx_prop_ext"],
                            "u_ref_t03": u_t03,
                            "u_ref_cert": u_c,
                            "u_ref_min": prop["u_min"],
                            "u_ref_max": prop["u_max"],
                            "d_u_signed": d_u,
                            "u_idx_prop_u": prop["u_idx_prop_u"],
                            "p_t03": t03_fit.get("p_algebraic"),
                            "p_cert": fc.get("p_algebraic"),
                            "p_min": prop["p_min"],
                            "p_max": prop["p_max"],
                            "p_used_cert": fc.get("p_used"),
                            "m4_t03": b4["e_t03"],
                            "m4_cert": b4["e_cert"],
                            "d_m4_signed": b4["de_signed_vs_t03"],
                            "u_idx_m4": b4["u_idx"],
                            "m_eff_ref": m_eff_ref,
                            "tau_ref_10pct": tau_ref,
                            "max_combined_ref_shift": max_comb_ref,
                            "max_combined_ref_over_tau": max_comb_ref / tau_ref,
                            "competing_k_resolved": bool(b2["competing_k_resolved"] and b3["competing_k_resolved"] and b4["competing_k_resolved"]),
                        }
                    )

        # Also evaluate matched fixed-k per-point fits at m4 extremizer vs S_dense envelope
        # Now evaluate active claims & checker edge grades for this cell
        gc_cell = t03_gc["new_synchronized_Q2_four_cells"][case]
        claim_specs: list[dict[str, Any]] = []
        if "claims" in gc_cell:
            t20_chk = _load_t20_checker_32_corners(case, "G-Rel")
            for cname, cv in gc_cell["claims"].items():
                claim_specs.append(
                    {
                        "claim_id": f"Claim_{cname}",
                        "t20_rule": "G-Rel" if cname == "A" else None,
                        "claim_interval": list(cv["claim"]),
                        "amm_safe_hist": list(cv["amm_safe"]),
                        "t20_chk": t20_chk if cname == "A" else None,
                        "t03_truth_h_geom": cv["new_synchronized_Q2_234"]["truth_h_geom"],
                        "t03_truth_h_dof": cv["new_synchronized_Q2_234"]["truth_h_dof"],
                        "t03_lo_h_geom": cv["new_synchronized_Q2_234"]["lo_h_geom"]["empirical_continuum_extrapolation"]["grade"],
                        "t03_hi_h_geom": cv["new_synchronized_Q2_234"]["hi_h_geom"]["empirical_continuum_extrapolation"]["grade"],
                        "t03_lo_h_dof": cv["new_synchronized_Q2_234"]["lo_h_dof"]["empirical_continuum_extrapolation"]["grade"],
                        "t03_hi_h_dof": cv["new_synchronized_Q2_234"]["hi_h_dof"]["empirical_continuum_extrapolation"]["grade"],
                    }
                )
        else:
            # eng_316L: V18 (G-V15) and V19 (G-Rel) share the exact same claim interval and synchronized Q2 reference.
            # Compute baseline T03 claim truth directly from T03's synchronized envelopes (avoiding defaulting missing
            # V18 metadata to 'indeterminate') and grade V18 h_dof directly against T03's h_dof envelopes.
            cl_lo_316, cl_hi_316 = float(gc_cell["claim"][0]), float(gc_cell["claim"][1])
            tr_316_geom, _ = _claim_truth(
                cl_lo_316,
                cl_hi_316,
                float(t03_env["fit_lo_h_geom"]["ext"]),
                float(t03_env["fit_lo_h_geom"]["u"]),
                float(t03_env["fit_hi_h_geom"]["ext"]),
                float(t03_env["fit_hi_h_geom"]["u"]),
            )
            tr_316_dof, _ = _claim_truth(
                cl_lo_316,
                cl_hi_316,
                float(t03_env["fit_lo_h_dof"]["ext"]),
                float(t03_env["fit_lo_h_dof"]["u"]),
                float(t03_env["fit_hi_h_dof"]["ext"]),
                float(t03_env["fit_hi_h_dof"]["u"]),
            )
            for tag, rule_name, gc_key in [("V18", "G-V15", "v18_pre_fix_safe"), ("V19", "G-Rel", "v19_released_safe")]:
                t20_chk = _load_t20_checker_32_corners(case, rule_name)
                sub_g = gc_cell[gc_key]
                g_geom = sub_g["new_synchronized_Q2_234_h_geom"]
                g_dof = sub_g.get("new_synchronized_Q2_234_h_dof")
                if "claim_inside_ref_2u" in g_geom:
                    assert bool(g_geom["claim_inside_ref_2u"]) == (tr_316_geom == "true")
                if g_dof is not None and "claim_inside_ref_2u" in g_dof:
                    assert bool(g_dof["claim_inside_ref_2u"]) == (tr_316_dof == "true")
                amm_s = list(sub_g["amm_safe"])
                if g_dof is not None:
                    t03_lo_dof = g_dof["lo"]["empirical_continuum_extrapolation"]["grade"]
                    t03_hi_dof = g_dof["hi"]["empirical_continuum_extrapolation"]["grade"]
                else:
                    t03_lo_dof = (
                        "no_safe_edge"
                        if amm_s[0] is None
                        else _edge_grade_margin(
                            float(amm_s[0]), "lo", float(t03_env["fit_lo_h_dof"]["ext"]), float(t03_env["fit_lo_h_dof"]["u"])
                        )[0]
                    )
                    t03_hi_dof = (
                        "no_safe_edge"
                        if amm_s[1] is None
                        else _edge_grade_margin(
                            float(amm_s[1]), "hi", float(t03_env["fit_hi_h_dof"]["ext"]), float(t03_env["fit_hi_h_dof"]["u"])
                        )[0]
                    )
                claim_specs.append(
                    {
                        "claim_id": tag,
                        "t20_rule": rule_name,
                        "claim_interval": list(gc_cell["claim"]),
                        "amm_safe_hist": amm_s,
                        "t20_chk": t20_chk,
                        "t03_truth_h_geom": tr_316_geom,
                        "t03_truth_h_dof": tr_316_dof,
                        "t03_lo_h_geom": g_geom["lo"]["empirical_continuum_extrapolation"]["grade"],
                        "t03_hi_h_geom": g_geom["hi"]["empirical_continuum_extrapolation"]["grade"],
                        "t03_lo_h_dof": t03_lo_dof,
                        "t03_hi_h_dof": t03_hi_dof,
                    }
                )

        for cs in claim_specs:
            f_lo_cl, f_hi_cl = float(cs["claim_interval"][0]), float(cs["claim_interval"][1])
            for dom in ("S_carried", "S_dense"):
                for h_metric in ("h_geom", "h_dof"):
                    fit_lo = p1_fit_index[(case, dom, h_metric, "lo")]
                    fit_hi = p1_fit_index[(case, dom, h_metric, "hi")]
                    b4_lo = p1_bmap[(case, 4, dom, "lo")]
                    b4_hi = p1_bmap[(case, 4, dom, "hi")]
                    t03_fit_lo = raw["envelope_fits"][f"fit_lo_{h_metric}"]
                    t03_fit_hi = raw["envelope_fits"][f"fit_hi_{h_metric}"]

                    # 8 x 8 = 64 reference corners for claim truth & claim margin (lo x hi)
                    truth_t03_calc, m_cl_t03 = _claim_truth(
                        f_lo_cl,
                        f_hi_cl,
                        float(t03_fit_lo["ext"]),
                        float(t03_fit_lo["u"]),
                        float(t03_fit_hi["ext"]),
                        float(t03_fit_hi["u"]),
                    )
                    assert truth_t03_calc == cs[f"t03_truth_{h_metric}"], (
                        f"T03 baseline claim truth mismatch for {case} {cs['claim_id']} {h_metric}: "
                        f"{truth_t03_calc} vs {cs[f't03_truth_{h_metric}']}"
                    )
                    truth_c, m_cl_c = _claim_truth(
                        f_lo_cl, f_hi_cl, fit_lo["central"]["ext"], fit_lo["central"]["u"], fit_hi["central"]["ext"], fit_hi["central"]["u"]
                    )
                    truths_64 = set()
                    m_cl_64 = []
                    for fl in fit_lo["corners"]:
                        for fh in fit_hi["corners"]:
                            tr, mc = _claim_truth(f_lo_cl, f_hi_cl, fl["ext"], fl["u"], fh["ext"], fh["u"])
                            truths_64.add(tr)
                            m_cl_64.append(mc)

                    m_cl_min = float(min(m_cl_64))
                    m_cl_max = float(max(m_cl_64))
                    u_prop_m_cl = 0.5 * (m_cl_max - m_cl_min)
                    d_m_cl_signed = float(m_cl_c - m_cl_t03)
                    m_eff_cl_t03 = float(min(m_cl_t03, float(t03_fit_lo["u"]), float(t03_fit_hi["u"])))
                    m_eff_cl_c = float(min(m_cl_c, float(fit_lo["central"]["u"]), float(fit_hi["central"]["u"])))
                    m_eff_cl_gov = float(min(m_eff_cl_t03, m_eff_cl_c))
                    tau_cl = 0.10 * m_eff_cl_gov

                    d_ext_lo = float(fit_lo["central"]["ext"]) - float(t03_fit_lo["ext"])
                    d_ext_hi = float(fit_hi["central"]["ext"]) - float(t03_fit_hi["ext"])
                    d_u_lo = float(fit_lo["central"]["u"]) - float(t03_fit_lo["u"])
                    d_u_hi = float(fit_hi["central"]["u"]) - float(t03_fit_hi["u"])
                    claim_max_comb = float(
                        max(
                            abs(d_m_cl_signed) + u_prop_m_cl,
                            abs(d_ext_lo) + float(fit_lo["u_idx_prop_ext"]),
                            abs(d_ext_hi) + float(fit_hi["u_idx_prop_ext"]),
                            abs(d_u_lo) + float(fit_lo["u_idx_prop_u"]),
                            abs(d_u_hi) + float(fit_hi["u_idx_prop_u"]),
                        )
                    )
                    claim_max_comb_over_tau = claim_max_comb / tau_cl
                    claim_truth_matches_t03 = bool(truth_c == truth_t03_calc)
                    claim_truth_inv_64 = bool(len(truths_64) == 1 and next(iter(truths_64)) == truth_c)

                    # Conforming m4 claim refutation check (f_hi_cl > m4_hi)
                    refuted_m4_lo = bool(f_hi_cl > b4_hi["e_hi_cert"])
                    refuted_m4_hi = bool(f_hi_cl > b4_hi["e_lo_cert"])
                    refuted_m4_inv = bool(refuted_m4_lo == refuted_m4_hi)
                    m4_claim_margin = float(f_hi_cl - b4_hi["e_cert"])

                    p1_claim_rows.append(
                        {
                            "stratum": sp["sub_id"],
                            "case": case,
                            "claim_id": cs["claim_id"],
                            "domain": dom,
                            "h_metric": h_metric,
                            "claim_lo": f_lo_cl,
                            "claim_hi": f_hi_cl,
                            "claim_truth_t03": truth_t03_calc,
                            "claim_truth_cert": truth_c,
                            "claim_truth_matches_t03": claim_truth_matches_t03,
                            "claim_truth_invariant_64_corners": claim_truth_inv_64,
                            "claim_refuted_by_m4": refuted_m4_lo,
                            "claim_refuted_by_m4_invariant": refuted_m4_inv,
                            "m4_claim_hi_excess": m4_claim_margin,
                            "m_claim_t03": m_cl_t03,
                            "m_claim_cert": m_cl_c,
                            "m_claim_min_64": m_cl_min,
                            "m_claim_max_64": m_cl_max,
                            "d_m_claim_signed": d_m_cl_signed,
                            "u_idx_prop_m_claim": u_prop_m_cl,
                            "u_ref_lo_cert": float(fit_lo["central"]["u"]),
                            "u_ref_hi_cert": float(fit_hi["central"]["u"]),
                            "m_eff_claim_gov": m_eff_cl_gov,
                            "tau_claim_10pct": tau_cl,
                            "claim_max_combined_shift": claim_max_comb,
                            "claim_max_combined_over_tau": claim_max_comb_over_tau,
                        }
                    )

                    for side_idx, side in enumerate(("lo", "hi")):
                        fit_s = fit_lo if side == "lo" else fit_hi
                        b4_s = b4_lo if side == "lo" else b4_hi
                        s_hist = cs["amm_safe_hist"][side_idx]
                        t03_grade = cs[f"t03_{side}_{h_metric}"]
                        t03_fit = raw["envelope_fits"][f"fit_{side}_{h_metric}"]

                        t20_side = cs["t20_chk"]["sides"][side] if cs["t20_chk"] is not None else None
                        if s_hist is None:
                            n_joint = 8
                            verdict_c = "no_safe_edge"
                            verdicts_all = {"no_safe_edge"}
                            m_grade_t03 = None
                            m_grade_c = None
                            m_grade_min = None
                            m_grade_max = None
                            u_prop_m = None
                            d_s_signed = None
                            u_prop_s = None
                            m_eff_t03 = float(t03_fit["u"])
                            m_eff_c = float(fit_s["central"]["u"])
                            conf_v_inv = True
                            conf_margin_c = None
                            t20_chk_unresolved = bool(t20_side and t20_side.get("t20_outcome") == "unresolved")
                            t20_chk_reason = t20_side.get("t20_unresolved_reason") if t20_side else None
                        else:
                            s_hist_f = float(s_hist)
                            _, m_grade_t03 = _edge_grade_margin(s_hist_f, side, float(t03_fit["ext"]), float(t03_fit["u"]))
                            if t20_side is not None and t20_side["all_finite"]:
                                s_c = float(t20_side["s_replay_central"])
                                s_list = [float(x) for x in t20_side["s_corners_32"]]
                                n_joint = 8 * len(s_list)  # 256 joint corners
                                d_s_signed = float(s_c - s_hist_f)
                                u_prop_s = float(t20_side["u_idx_prop_s"])
                            else:
                                s_c = s_hist_f
                                s_list = [s_hist_f]
                                n_joint = 8
                                d_s_signed = 0.0
                                u_prop_s = 0.0

                            verdict_c, m_grade_c = _edge_grade_margin(
                                s_c, side, float(fit_s["central"]["ext"]), float(fit_s["central"]["u"])
                            )
                            verdicts_all = set()
                            ms_all = []
                            for fc_ref in fit_s["corners"]:
                                for sv in s_list:
                                    gv, mv = _edge_grade_margin(sv, side, float(fc_ref["ext"]), float(fc_ref["u"]))
                                    verdicts_all.add(gv)
                                    ms_all.append(mv)
                            m_grade_min = min(ms_all)
                            m_grade_max = max(ms_all)
                            u_prop_m = 0.5 * (m_grade_max - m_grade_min)
                            m_eff_t03 = min(float(m_grade_t03), float(t03_fit["u"]))
                            m_eff_c = min(float(m_grade_c), float(fit_s["central"]["u"]))

                            # Conforming m4 upper-bound comparison across corners
                            conf_flags = set()
                            for sv in s_list:
                                for m4v in (b4_s["e_lo_cert"], b4_s["e_hi_cert"]):
                                    conf_flags.add(bool(sv >= m4v) if side == "lo" else bool(sv > m4v))
                            conf_v_inv = bool(len(conf_flags) == 1)
                            conf_margin_c = float(s_c - b4_s["e_cert"]) if side == "lo" else float(b4_s["e_cert"] - s_c)
                            t20_chk_unresolved = bool(t20_side and t20_side.get("t20_outcome") == "unresolved")
                            t20_chk_reason = t20_side.get("t20_unresolved_reason") if t20_side else None

                        m_eff_gov = min(m_eff_t03, m_eff_c)
                        tau = 0.10 * m_eff_gov

                        d_ext = float(fit_s["central"]["ext"]) - float(t03_fit["ext"])
                        d_u = float(fit_s["central"]["u"]) - float(t03_fit["u"])
                        comb_terms = [
                            abs(d_ext) + float(fit_s["u_idx_prop_ext"]),
                            abs(d_u) + float(fit_s["u_idx_prop_u"]),
                            abs(b4_s["de_signed_vs_t03"]) + float(b4_s["u_idx"]),
                        ]
                        if m_grade_c is not None and m_grade_t03 is not None and u_prop_m is not None:
                            comb_terms.append(abs(m_grade_c - m_grade_t03) + u_prop_m)
                        if d_s_signed is not None and u_prop_s is not None:
                            comb_terms.append(abs(d_s_signed) + u_prop_s)
                        max_comb = float(max(comb_terms))

                        p1_grade_rows.append(
                            {
                                "stratum": sp["sub_id"],
                                "case": case,
                                "claim_id": cs["claim_id"],
                                "domain": dom,
                                "h_metric": h_metric,
                                "side": side,
                                "n_joint_corners": n_joint,
                                "verdict_t03": t03_grade,
                                "verdict_cert": verdict_c,
                                "verdict_matches_t03": bool(verdict_c == t03_grade),
                                "verdict_invariant_all_corners": bool(len(verdicts_all) == 1 and next(iter(verdicts_all)) == verdict_c),
                                "conforming_m4_verdict_invariant": conf_v_inv,
                                "conforming_m4_margin": conf_margin_c,
                                "claim_truth_t03": truth_t03_calc,
                                "claim_truth_cert": truth_c,
                                "claim_truth_matches_t03": claim_truth_matches_t03,
                                "claim_truth_invariant_64_corners": claim_truth_inv_64,
                                "claim_refuted_by_m4_invariant": refuted_m4_inv,
                                "claim_refuted_by_m4": refuted_m4_lo,
                                "m_claim_t03": m_cl_t03,
                                "m_claim_cert": m_cl_c,
                                "u_idx_prop_m_claim": u_prop_m_cl,
                                "m_eff_claim_gov": m_eff_cl_gov,
                                "tau_claim_10pct": tau_cl,
                                "claim_max_combined_shift": claim_max_comb,
                                "claim_max_combined_over_tau": claim_max_comb_over_tau,
                                "s_hist": s_hist,
                                "d_s_signed": d_s_signed,
                                "u_idx_prop_s": u_prop_s,
                                "m_grade_t03": m_grade_t03,
                                "m_grade_cert": m_grade_c,
                                "u_idx_prop_m": u_prop_m,
                                "u_ref_t03": float(t03_fit["u"]),
                                "u_ref_cert": float(fit_s["central"]["u"]),
                                "m_eff_gov": m_eff_gov,
                                "tau_10pct": tau,
                                "max_combined_shift": max_comb,
                                "max_combined_over_tau": max_comb / tau,
                                "t20_checker_side_unresolved": t20_chk_unresolved,
                                "t20_checker_unresolved_reason": t20_chk_reason,
                            }
                        )

    # =========================================================================
    # LAYER 3B: P2 Phase Spreads, Factorial Contrasts, Unmatched Residuals & 52 Guard Replays
    # =========================================================================
    # Certified Q2 ho_cb_c0.6191 reference (S_dense)
    q2_6191_m4 = p1_bmap[(c21.THINBAR_CASE, 4, "S_dense", "hi")]
    q2_6191_fit_hi_geom = p1_fit_index[(c21.THINBAR_CASE, "S_dense", "h_geom", "hi")]
    q2_6191_fit_hi_dof = p1_fit_index[(c21.THINBAR_CASE, "S_dense", "h_dof", "hi")]
    q2_6191_fit_lo_geom = p1_fit_index[(c21.THINBAR_CASE, "S_dense", "h_geom", "lo")]
    q2_6191_fit_lo_dof = p1_fit_index[(c21.THINBAR_CASE, "S_dense", "h_dof", "lo")]

    # Helper to lookup run_key
    def _rk(n: int, ph: float, smode: str, elem: str) -> str:
        for r in p2_spec["runs"]:
            if r["n"] == n and r["phase"] == ph and r["sampling_mode"] == smode and r["element"] == elem:
                return r["run_key"]
        raise KeyError((n, ph, smode, elem))

    # 3B.1 Phase spreads P(n, s, elem) across {0.0, 0.25, 0.5}
    p2_phase_spread_rows: list[dict[str, Any]] = []
    for n in (20, 30, 40, 60):
        smodes = ["default"] if n == 20 else ["default", "doubled"]
        for smode in smodes:
            for elem in ("hex8i", "hex8"):
                rks = [_rk(n, ph, smode, elem) for ph in (0.0, 0.25, 0.5)]
                for dom in ("S_vert", "S_vox", "fixed_X"):
                    for side in ("lo", "hi"):
                        if dom == "fixed_X":
                            recs = [p2_pencils[(rk, 1)] for rk in rks]  # X is index 1
                            vals_c = [float(r[side]["f_cert"]) for r in recs]
                            ivs = [(float(r[side]["f_lo_cert"]), float(r[side]["f_hi_cert"])) for r in recs]
                            vals_t03 = [float(r[side]["f_t03"]) for r in recs]
                            resolved = all(r.get("qualified") for r in recs)
                        else:
                            bs = [p2_bmap[(rk, dom, side)] for rk in rks]
                            vals_c = [float(b["e_cert"]) for b in bs]
                            ivs = [(float(b["e_lo_cert"]), float(b["e_hi_cert"])) for b in bs]
                            vals_t03 = [float(b["e_t03"]) for b in bs]
                            resolved = all(b["competing_k_resolved"] for b in bs)

                        p_c = float(max(vals_c) - min(vals_c))
                        p_t03 = float(max(vals_t03) - min(vals_t03))
                        ps_8 = [
                            max(ivs[0][b0], ivs[1][b1], ivs[2][b2]) - min(ivs[0][b0], ivs[1][b1], ivs[2][b2])
                            for b0, b1, b2 in itertools.product((0, 1), repeat=3)
                        ]
                        p2_phase_spread_rows.append(
                            {
                                "n": n,
                                "sampling_mode": smode,
                                "element": elem,
                                "domain": dom,
                                "side": side,
                                "competing_k_resolved": resolved,
                                "P_t03": p_t03,
                                "P_cert": p_c,
                                "P_min": float(min(ps_8)),
                                "P_max": float(max(ps_8)),
                                "dP_signed": float(p_c - p_t03),
                                "u_idx_prop_P": 0.5 * float(max(ps_8) - min(ps_8)),
                            }
                        )

    # 3B.2 Factorial contrasts & unmatched residuals above Q2 (band 7 at n=30, 40, 60)
    p2_factorial_rows: list[dict[str, Any]] = []
    for n in (30, 40, 60):
        for ph in (0.0, 0.25, 0.5):
            for dom in ("fixed_X", "S_vert", "S_vox"):
                def _get_f7(smode: str, elem: str) -> tuple[float, float, float, float, bool]:
                    rk = _rk(n, ph, smode, elem)
                    if dom == "fixed_X":
                        r = p2_pencils[(rk, 1)]
                        return (
                            float(r["hi"]["f_cert"]),
                            float(r["hi"]["f_lo_cert"]),
                            float(r["hi"]["f_hi_cert"]),
                            float(r["hi"]["f_t03"]),
                            bool(r.get("qualified")),
                        )
                    b = p2_bmap[(rk, dom, "hi")]
                    return (
                        float(b["e_cert"]),
                        float(b["e_lo_cert"]),
                        float(b["e_hi_cert"]),
                        float(b["e_t03"]),
                        bool(b["competing_k_resolved"]),
                    )

                def_8i = _get_f7("default", "hex8i")
                dbl_8i = _get_f7("doubled", "hex8i")
                def_8 = _get_f7("default", "hex8")
                dbl_8 = _get_f7("doubled", "hex8")
                res_all = all(x[4] for x in (def_8i, dbl_8i, def_8, dbl_8))

                # Contrasts: d_s (doubled - default for hex8i), d_elem (hex8i - hex8 for default), interaction
                ds_8i_c = dbl_8i[0] - def_8i[0]
                ds_8i_lo = dbl_8i[1] - def_8i[2]
                ds_8i_hi = dbl_8i[2] - def_8i[1]
                delem_def_c = def_8i[0] - def_8[0]
                delem_def_lo = def_8i[1] - def_8[2]
                delem_def_hi = def_8i[2] - def_8[1]
                inter_c = (dbl_8i[0] - def_8i[0]) - (dbl_8[0] - def_8[0])
                inter_lo = (dbl_8i[1] - def_8i[2]) - (dbl_8[2] - def_8[1])
                inter_hi = (dbl_8i[2] - def_8i[1]) - (dbl_8[1] - def_8[2])

                # Unmatched residual excess above Q2 m_bar=4 (for default hex8i and doubled hex8i)
                exc_def_8i_m4_c = def_8i[0] - q2_6191_m4["e_cert"]
                exc_def_8i_m4_lo = def_8i[1] - q2_6191_m4["e_hi_cert"]
                exc_def_8i_m4_hi = def_8i[2] - q2_6191_m4["e_lo_cert"]
                exc_dbl_8i_m4_c = dbl_8i[0] - q2_6191_m4["e_cert"]
                exc_dbl_8i_m4_lo = dbl_8i[1] - q2_6191_m4["e_hi_cert"]
                exc_dbl_8i_m4_hi = dbl_8i[2] - q2_6191_m4["e_lo_cert"]

                # Doubled-sampling excess above Q2 continuum extrapolation (h_geom): central, solver-propagated interval, and +/-2u_ref interval
                exc_dbl_8i_ext_hgeom_c = dbl_8i[0] - float(q2_6191_fit_hi_geom["central"]["ext"])
                exc_dbl_8i_ext_hgeom_lo_solver = dbl_8i[1] - float(q2_6191_fit_hi_geom["ext_max"])
                exc_dbl_8i_ext_hgeom_hi_solver = dbl_8i[2] - float(q2_6191_fit_hi_geom["ext_min"])
                exc_dbl_8i_ext_hgeom_u_idx = 0.5 * (exc_dbl_8i_ext_hgeom_hi_solver - exc_dbl_8i_ext_hgeom_lo_solver)
                q2_ext_plus_2u_max = max(float(fc["ext"]) + 2.0 * float(fc["u"]) for fc in q2_6191_fit_hi_geom["corners"])
                q2_ext_minus_2u_min = min(float(fc["ext"]) - 2.0 * float(fc["u"]) for fc in q2_6191_fit_hi_geom["corners"])
                exc_dbl_8i_ext_hgeom_2u_ref_lo = dbl_8i[1] - q2_ext_plus_2u_max
                exc_dbl_8i_ext_hgeom_2u_ref_hi = dbl_8i[2] - q2_ext_minus_2u_min

                p2_factorial_rows.append(
                    {
                        "n": n,
                        "phase": ph,
                        "domain": dom,
                        "competing_k_resolved": res_all,
                        "f7_def_hex8i_cert": def_8i[0],
                        "f7_dbl_hex8i_cert": dbl_8i[0],
                        "f7_def_hex8_cert": def_8[0],
                        "f7_dbl_hex8_cert": dbl_8[0],
                        "delta_s_hex8i_cert": ds_8i_c,
                        "delta_s_hex8i_u_idx": 0.5 * (ds_8i_hi - ds_8i_lo),
                        "delta_elem_def_cert": delem_def_c,
                        "delta_elem_def_u_idx": 0.5 * (delem_def_hi - delem_def_lo),
                        "interaction_cert": inter_c,
                        "interaction_u_idx": 0.5 * (inter_hi - inter_lo),
                        "excess_def_hex8i_over_q2_m4_cert": exc_def_8i_m4_c,
                        "excess_def_hex8i_over_q2_m4_u_idx": 0.5 * (exc_def_8i_m4_hi - exc_def_8i_m4_lo),
                        "excess_dbl_hex8i_over_q2_m4_cert": exc_dbl_8i_m4_c,
                        "excess_dbl_hex8i_over_q2_m4_u_idx": 0.5 * (exc_dbl_8i_m4_hi - exc_dbl_8i_m4_lo),
                        "excess_dbl_hex8i_over_q2_ext_hgeom": exc_dbl_8i_ext_hgeom_c,
                        "excess_dbl_hex8i_over_q2_ext_hgeom_lo_solver": exc_dbl_8i_ext_hgeom_lo_solver,
                        "excess_dbl_hex8i_over_q2_ext_hgeom_hi_solver": exc_dbl_8i_ext_hgeom_hi_solver,
                        "excess_dbl_hex8i_over_q2_ext_hgeom_u_idx": exc_dbl_8i_ext_hgeom_u_idx,
                        "excess_dbl_hex8i_over_q2_ext_hgeom_2u_ref_lo": exc_dbl_8i_ext_hgeom_2u_ref_lo,
                        "excess_dbl_hex8i_over_q2_ext_hgeom_2u_ref_hi": exc_dbl_8i_ext_hgeom_2u_ref_hi,
                    }
                )

    # 3B.3 All 26 Frozen Guard Replays x 2 Order Caps (p_max = 2.0, 1.0) on matched selector AND S_vox
    f_lo_cl_6191 = float(tb_t03["historical_claim_A"]["f_lo"])
    f_hi_cl_6191 = float(tb_t03["historical_claim_A"]["f_hi"])
    p2_guard_rows: list[dict[str, Any]] = []

    vname_to_idx = {"Gamma": 0, "X": 1, "M": 2, "R": 3}

    for gkey, greq in tb_t03["guard_replays"].items():
        ladder = [int(x) for x in greq["ladder"]]
        ph_n = int(greq["phase_n"])
        smode = str(greq["sampling_mode"])
        elem = str(greq["element"])
        ksel = str(greq["k_selector"])
        feat_ok = bool(greq["feature_check_at_finest"]["passed"])

        # Compare matched selector vs S_vox (for envelope_all and historical_kept_k_GR)
        eval_modes = [("matched", ksel)]
        if ksel in ("envelope_all", "historical_kept_k_GR"):
            eval_modes.append(("S_vox", "S_vox"))

        for mode_label, eff_sel in eval_modes:
            def _fetch_edge_iv(n_val: int, ph_val: float, side: str) -> tuple[float, float, float, bool]:
                rk = _rk(n_val, ph_val, smode, elem)
                # In T03 fixed_X/Gamma/R replays, fixed-k applies to upper edge (band 7); lower edge is envelope (S_vert)
                if eff_sel in vname_to_idx:
                    if side == "lo":
                        b = p2_bmap[(rk, "S_vert", "lo")]
                        return float(b["e_lo_cert"]), float(b["e_hi_cert"]), float(b["e_cert"]), bool(b["competing_k_resolved"])
                    r = p2_pencils[(rk, vname_to_idx[eff_sel])]
                    return float(r[side]["f_lo_cert"]), float(r[side]["f_hi_cert"]), float(r[side]["f_cert"]), bool(r.get("qualified"))
                if eff_sel == "envelope_all":
                    b = p2_bmap[(rk, "S_vert", side)]
                    return float(b["e_lo_cert"]), float(b["e_hi_cert"]), float(b["e_cert"]), bool(b["competing_k_resolved"])
                if eff_sel == "historical_kept_k_GR":
                    b = p2_bmap[(rk, "S_kept_GR", side)]
                    return float(b["e_lo_cert"]), float(b["e_hi_cert"]), float(b["e_cert"]), bool(b["competing_k_resolved"])
                if eff_sel == "S_vox":
                    b = p2_bmap[(rk, "S_vox", side)]
                    return float(b["e_lo_cert"]), float(b["e_hi_cert"]), float(b["e_cert"]), bool(b["competing_k_resolved"])
                raise ValueError(eff_sel)

            iv_lo = [_fetch_edge_iv(nv, 0.0, "lo") for nv in ladder] + [_fetch_edge_iv(ph_n, pv, "lo") for pv in (0.25, 0.5)]
            iv_hi = [_fetch_edge_iv(nv, 0.0, "hi") for nv in ladder] + [_fetch_edge_iv(ph_n, pv, "hi") for pv in (0.25, 0.5)]
            all_dom_resolved = all(x[3] for x in iv_lo + iv_hi)

            for pmax_val, t03_gk in [(2.0, "guard_pmax2_historical"), (1.0, "guard_pmax1_alt")]:
                t03_g = greq[t03_gk]

                # Central replay (phase_edges includes ph=0.0 at ph_n plus ph=0.25, 0.5, matching amm.bloch.gap_convergence)
                edges_c = {ladder[i]: (iv_lo[i][2], iv_hi[i][2]) for i in range(3)}
                pe_c = [edges_c[ph_n]] + [(iv_lo[3 + j][2], iv_hi[3 + j][2]) for j in range(2)]
                g_c = rtb03.replay_guard_with_pmax(edges_c, pe_c, f_lo_cl_6191, f_hi_cl_6191, p_max=pmax_val, safety=2.0)

                # Exact 32 corners over the 5 independent inputs (e_n1, e_n2, e_n3, e_ph25, e_ph50)
                sig_lo_set = set()
                sig_hi_set = set()
                safe_lo_vals: list[float | None] = []
                safe_hi_vals: list[float | None] = []
                ext_hi_vals: list[float] = []
                ps_hi_vals: list[float] = []
                passed_vals: set[bool] = set()

                for bits in itertools.product((0, 1), repeat=5):
                    ed_b = {ladder[i]: (iv_lo[i][bits[i]], iv_hi[i][bits[i]]) for i in range(3)}
                    pe_b = [ed_b[ph_n]] + [(iv_lo[3 + j][bits[3 + j]], iv_hi[3 + j][bits[3 + j]]) for j in range(2)]
                    gb = rtb03.replay_guard_with_pmax(ed_b, pe_b, f_lo_cl_6191, f_hi_cl_6191, p_max=pmax_val, safety=2.0)
                    sl_b, sh_b = gb["safe_interval"]
                    safe_lo_vals.append(sl_b)
                    safe_hi_vals.append(sh_b)
                    sig_lo_set.add(_guard_branch_signature(gb["lower_edge"], sl_b, pmax_val))
                    sig_hi_set.add(_guard_branch_signature(gb["upper_edge"], sh_b, pmax_val))
                    if gb["upper_edge"].get("extrapolated") is not None:
                        ext_hi_vals.append(float(gb["upper_edge"]["extrapolated"]))
                    ps_hi_vals.append(float(gb["upper_edge"].get("phase_spread", 0.0)))
                    passed_vals.add(bool(gb["passed"]))

                sig_lo_c = _guard_branch_signature(g_c["lower_edge"], g_c["safe_interval"][0], pmax_val)
                sig_hi_c = _guard_branch_signature(g_c["upper_edge"], g_c["safe_interval"][1], pmax_val)
                sig_lo_t03 = _guard_branch_signature(t03_g["lower_edge"], t03_g["safe_interval"][0], pmax_val)
                sig_hi_t03 = _guard_branch_signature(t03_g["upper_edge"], t03_g["safe_interval"][1], pmax_val)

                lo_branch_inv = bool(len(sig_lo_set) == 1 and next(iter(sig_lo_set)) == sig_lo_c)
                hi_branch_inv = bool(len(sig_hi_set) == 1 and next(iter(sig_hi_set)) == sig_hi_c)

                s_lo_c, s_hi_c = g_c["safe_interval"]
                s_lo_t03, s_hi_t03 = t03_g["safe_interval"]

                s_lo_min = min(x for x in safe_lo_vals if x is not None) if all(x is not None for x in safe_lo_vals) else None
                s_lo_max = max(x for x in safe_lo_vals if x is not None) if all(x is not None for x in safe_lo_vals) else None
                s_hi_min = min(x for x in safe_hi_vals if x is not None) if all(x is not None for x in safe_hi_vals) else None
                s_hi_max = max(x for x in safe_hi_vals if x is not None) if all(x is not None for x in safe_hi_vals) else None

                # Joint grading of finite guarded endpoints against newly certified Q2 ho_cb_c0.6191 (S_dense)
                grade_lo_c, m_lo_c, grade_lo_inv = "no_safe_edge", None, True
                if s_lo_c is not None and s_lo_min is not None:
                    grade_lo_c, m_lo_c = _edge_grade_margin(
                        s_lo_c, "lo", float(q2_6191_fit_lo_geom["central"]["ext"]), float(q2_6191_fit_lo_geom["central"]["u"])
                    )
                    gset = set()
                    for fc_ref in q2_6191_fit_lo_geom["corners"]:
                        for sv in (s_lo_min, s_lo_max):
                            gset.add(_edge_grade_margin(sv, "lo", float(fc_ref["ext"]), float(fc_ref["u"]))[0])
                    grade_lo_inv = bool(len(gset) == 1 and next(iter(gset)) == grade_lo_c)

                grade_hi_c, m_hi_c, grade_hi_inv, m4_unsound_inv, m4_margin = "no_safe_edge", None, True, True, None
                if s_hi_c is not None and s_hi_min is not None:
                    grade_hi_c, m_hi_c = _edge_grade_margin(
                        s_hi_c, "hi", float(q2_6191_fit_hi_geom["central"]["ext"]), float(q2_6191_fit_hi_geom["central"]["u"])
                    )
                    gset = set()
                    for fc_ref in q2_6191_fit_hi_geom["corners"]:
                        for sv in (s_hi_min, s_hi_max):
                            gset.add(_edge_grade_margin(sv, "hi", float(fc_ref["ext"]), float(fc_ref["u"]))[0])
                    grade_hi_inv = bool(len(gset) == 1 and next(iter(gset)) == grade_hi_c)
                    m4_flags = {bool(sv > m4v) for sv in (s_hi_min, s_hi_max) for m4v in (q2_6191_m4["e_lo_cert"], q2_6191_m4["e_hi_cert"])}
                    m4_unsound_inv = bool(len(m4_flags) == 1)
                    m4_margin = float(s_hi_c - q2_6191_m4["e_cert"])

                # Margin ratio check (combined shift vs 10% tau)
                max_ratio_tau = None
                if s_hi_c is not None and s_hi_t03 is not None and s_hi_min is not None:
                    u_s_hi = 0.5 * (s_hi_max - s_hi_min)
                    d_s_hi = abs(s_hi_c - s_hi_t03)
                    m_eff_hi = min(abs(m4_margin) if m4_margin is not None else 1e9, m_hi_c if m_hi_c is not None else 1e9, float(q2_6191_fit_hi_dof["central"]["u"]))
                    max_ratio_tau = (d_s_hi + u_s_hi) / (0.10 * m_eff_hi)
                elif s_lo_c is not None and s_lo_t03 is not None and s_lo_min is not None:
                    u_s_lo = 0.5 * (s_lo_max - s_lo_min)
                    d_s_lo = abs(s_lo_c - s_lo_t03)
                    m_eff_lo = min(m_lo_c if m_lo_c is not None else 1e9, float(q2_6191_fit_lo_dof["central"]["u"]))
                    max_ratio_tau = (d_s_lo + u_s_lo) / (0.10 * m_eff_lo)

                # Abstention branch-threshold margins (distance to ratio_p0 & 2*P noise boundary)
                d12_hi = iv_hi[1][2] - iv_hi[0][2]
                d23_hi = iv_hi[2][2] - iv_hi[1][2]
                step_ratio_hi = (d23_hi / d12_hi) if d12_hi != 0 else None
                h_lad = [1.0 / nv for nv in ladder]
                ratio_p0_lad = float(math.log(h_lad[1] / h_lad[2]) / math.log(h_lad[0] / h_lad[1]))
                P_hi_c = float(g_c["upper_edge"].get("phase_spread", 0.0))
                dist_to_ratio_p0 = abs(step_ratio_hi - ratio_p0_lad) if step_ratio_hi is not None else None
                dist_to_noise_2P = min(abs(abs(d12_hi) - 2.0 * P_hi_c), abs(abs(d23_hi) - 2.0 * P_hi_c))

                p2_guard_rows.append(
                    {
                        "replay_key": gkey,
                        "domain_mode": mode_label,
                        "effective_selector": eff_sel,
                        "ladder": ladder,
                        "phase_n": ph_n,
                        "sampling_mode": smode,
                        "element": elem,
                        "p_max": pmax_val,
                        "feature_passed": feat_ok,
                        "released_rule_public_verdict": "undetermined_suppressed" if not feat_ok else ("certified" if g_c["passed"] else "undetermined"),
                        "competing_k_resolved": all_dom_resolved,
                        "lo_branch_t03": sig_lo_t03[0],
                        "lo_branch_cert": sig_lo_c[0],
                        "lo_branch_invariant_32": lo_branch_inv,
                        "lo_branch_matches_t03": bool(sig_lo_c == sig_lo_t03),
                        "hi_branch_t03": sig_hi_t03[0],
                        "hi_branch_cert": sig_hi_c[0],
                        "hi_branch_invariant_32": hi_branch_inv,
                        "hi_branch_matches_t03": bool(sig_hi_c == sig_hi_t03),
                        "guard_branch_invariant": bool(lo_branch_inv and hi_branch_inv),
                        "safe_lo_t03": s_lo_t03,
                        "safe_lo_cert": s_lo_c,
                        "safe_lo_min": s_lo_min,
                        "safe_lo_max": s_lo_max,
                        "d_safe_lo_signed": (s_lo_c - s_lo_t03) if (s_lo_c is not None and s_lo_t03 is not None) else None,
                        "u_idx_prop_safe_lo": 0.5 * (s_lo_max - s_lo_min) if (s_lo_min is not None and s_lo_max is not None) else None,
                        "safe_hi_t03": s_hi_t03,
                        "safe_hi_cert": s_hi_c,
                        "safe_hi_min": s_hi_min,
                        "safe_hi_max": s_hi_max,
                        "d_safe_hi_signed": (s_hi_c - s_hi_t03) if (s_hi_c is not None and s_hi_t03 is not None) else None,
                        "u_idx_prop_safe_hi": 0.5 * (s_hi_max - s_hi_min) if (s_hi_min is not None and s_hi_max is not None) else None,
                        "phase_spread_hi_cert": P_hi_c,
                        "phase_spread_hi_min": min(ps_hi_vals),
                        "phase_spread_hi_max": max(ps_hi_vals),
                        "step_ratio_hi": step_ratio_hi,
                        "ratio_p0_limit": ratio_p0_lad,
                        "dist_to_ratio_p0": dist_to_ratio_p0,
                        "dist_to_noise_2P": dist_to_noise_2P,
                        "grade_lo_vs_q2": grade_lo_c,
                        "grade_lo_invariant": grade_lo_inv,
                        "grade_hi_vs_q2": grade_hi_c,
                        "grade_hi_invariant": grade_hi_inv,
                        "m4_unsound_invariant": m4_unsound_inv,
                        "m4_excess_hi": m4_margin,
                        "max_combined_over_tau": max_ratio_tau,
                        "guard_passed_cert": bool(g_c["passed"]),
                        "guard_passed_invariant_32": bool(len(passed_vals) == 1),
                    }
                )

    print(
        f"[Layer 3] Compiled {len(p1_fit_rows)} P1 fits, {len(p1_claim_rows)} P1 claim decisions, "
        f"{len(p1_grade_rows)} P1 grade evaluations, {len(p2_phase_spread_rows)} P2 phase spreads, "
        f"{len(p2_factorial_rows)} P2 factorial contrasts, and {len(p2_guard_rows)} P2 guard-replay evaluations.",
        flush=True,
    )

    l3_payload = {
        "layer": "Layer3_propagated_effects",
        "p1_reference_fits": p1_fit_rows,
        "p1_claim_decisions": p1_claim_rows,
        "p1_joint_grading": p1_grade_rows,
        "p2_phase_spreads": p2_phase_spread_rows,
        "p2_factorial_contrasts": p2_factorial_rows,
        "p2_guard_replays": p2_guard_rows,
    }
    c21.save_checkpoint_atomic(c21.T21_DIR / "propagated_effects.json", l3_payload)
    # Emit flat CSVs covering P1 grading, claims, fits, and P2 guard replays cleanly
    _write_csv(c21.T21_DIR / "propagated_effects.csv", p1_grade_rows)
    _write_csv(c21.T21_DIR / "p1_claim_decisions.csv", p1_claim_rows)
    _write_csv(c21.T21_DIR / "p1_reference_fits.csv", p1_fit_rows)
    _write_csv(c21.T21_DIR / "p2_guard_replays.csv", p2_guard_rows)

    # =========================================================================
    # LAYER 4A: Five-Gate Qualification Table (4 New Sync Q2 + 6 Historical Negative Controls)
    # =========================================================================
    qual_rows: list[dict[str, Any]] = []
    for case in c21.P1_CASES:
        sp = p1_specs[case]
        q_mesh_ok = bool(s0["p1_q_mesh_audit"][case]["q_mesh_passed"])

        # Q-Solver: 100% of driving pencils (carried + promoted across all 3 levels) qualified
        # AND executed strictly on canonical complex_2N (zero reliance on unqualified real_N fast path)
        prom_union = s2_sum["cases"][case]["promoted_k_indices_union"]
        all_k_used = list(range(sp["n_carried"])) + list(prom_union)
        case_pencils = [p1_pencils[(case, m, ki)] for m in c21.P1_LADDER for ki in all_k_used]
        q_solver_ok = bool(all(r.get("qualified") and r.get("method") == "MethodA_complex_2N" for r in case_pencils))
        max_rr = max(max(r["lo"]["rel_res_K"], r["hi"]["rel_res_K"]) for r in case_pencils)
        max_be = max(max(r["lo"]["backward_err"], r["hi"]["backward_err"]) for r in case_pencils)
        max_u = max(max(r["lo"]["u_idx"], r["hi"]["u_idx"]) for r in case_pencils)

        # Q-Domain: 100% of S_dense resolved across all 3 levels
        q_domain_ok = all(
            p1_bmap[(case, m, "S_dense", s)]["competing_k_resolved"] for m in c21.P1_LADDER for s in ("lo", "hi")
        )
        max_dom_shift = max(
            abs(p1_bmap[(case, m, "S_dense", s)]["delta_domain_vs_matched"]) for m in c21.P1_LADDER for s in ("lo", "hi")
        )

        # Q-Fit: admissible_order or admissible_order_capped + fit_branch_invariant on BOTH h_geom & h_dof, BOTH edges, BOTH domains + h_geom/h_dof grade agreement
        c_fits = [r for r in p1_fit_rows if r["case"] == case]
        c_claims = [r for r in p1_claim_rows if r["case"] == case]
        c_grades = [r for r in p1_grade_rows if r["case"] == case]
        admissible_classes = {"admissible_order", "admissible_order_capped"}
        q_fit_ok = bool(
            all(r["sequence_class_cert"] in admissible_classes and r["fit_branch_invariant"] for r in c_fits)
        )
        # Check h_geom vs h_dof grade agreement across all (claim_id, domain, side)
        h_agree = True
        for cid in sorted({r["claim_id"] for r in c_grades}):
            for dom in ("S_carried", "S_dense"):
                for side in ("lo", "hi"):
                    g_g = next(r for r in c_grades if r["claim_id"] == cid and r["domain"] == dom and r["side"] == side and r["h_metric"] == "h_geom")
                    g_d = next(r for r in c_grades if r["claim_id"] == cid and r["domain"] == dom and r["side"] == side and r["h_metric"] == "h_dof")
                    if g_g["verdict_cert"] != g_d["verdict_cert"] or g_g["claim_truth_cert"] != g_d["claim_truth_cert"]:
                        h_agree = False
        q_fit_ok = bool(q_fit_ok and h_agree)

        # Q-Margin: all max_combined_over_tau <= 1.0 (fit, edge grade, AND claim decision) AND all verdicts/truths/m4-checks invariant across all corners & match T03
        max_ratio_fit = max(r["max_combined_ref_over_tau"] for r in c_fits)
        max_ratio_grade = max(r["max_combined_over_tau"] for r in c_grades)
        max_ratio_claim = max(r["claim_max_combined_over_tau"] for r in c_claims)
        max_ratio_all = max(max_ratio_fit, max_ratio_grade, max_ratio_claim)
        all_verdicts_inv = all(
            r["verdict_invariant_all_corners"]
            and r["verdict_matches_t03"]
            and r["conforming_m4_verdict_invariant"]
            and r["claim_truth_invariant_64_corners"]
            and r["claim_truth_matches_t03"]
            and r["claim_refuted_by_m4_invariant"]
            for r in c_grades
        ) and all(
            r["claim_truth_invariant_64_corners"]
            and r["claim_truth_matches_t03"]
            and r["claim_refuted_by_m4_invariant"]
            for r in c_claims
        )
        q_margin_ok = bool(max_ratio_all <= 1.0 and all_verdicts_inv)

        if q_mesh_ok and q_solver_ok and q_domain_ok and q_fit_ok and q_margin_ok:
            q_status = "qualified"
            reason = "all_five_gates_passed"
        elif not q_mesh_ok:
            q_status = "disqualified_refinement_inadequate"
            reason = "failed_Q_Mesh"
        elif not q_solver_ok:
            q_status = "unresolved"
            reason = "unresolved_indexing_or_solver"
        elif not q_domain_ok:
            q_status = "unresolved"
            reason = "unresolved_competing_k"
        elif not q_fit_ok:
            q_status = "unqualified_verdict_or_branch_changed"
            reason = "failed_Q_Fit"
        else:
            q_status = "unqualified_margin_exceeded"
            reason = "failed_Q_Margin"

        # Pull S_dense certified m4 and h_geom/h_dof ext+/-2u for table readability
        f_lo_g = p1_fit_index[(case, "S_dense", "h_geom", "lo")]["central"]
        f_hi_g = p1_fit_index[(case, "S_dense", "h_geom", "hi")]["central"]
        f_lo_d = p1_fit_index[(case, "S_dense", "h_dof", "lo")]["central"]
        f_hi_d = p1_fit_index[(case, "S_dense", "h_dof", "hi")]["central"]

        qual_rows.append(
            {
                "category": "new_synchronized_Q2_234",
                "stratum": sp["sub_id"],
                "case": case,
                "ladder": "m_bar=(2,3,4), m_stub=(4,6,8), m_wing=(2,3,4), m_core=(6,9,12)",
                "Q_Mesh": q_mesh_ok,
                "Q_Solver": q_solver_ok,
                "Q_Domain": q_domain_ok,
                "Q_Fit": q_fit_ok,
                "Q_Margin": q_margin_ok,
                "h_geom_vs_h_dof_agree": h_agree,
                "qualification_status": q_status,
                "reason_code": reason,
                "n_pencils_certified": len(case_pencils),
                "n_s_dense_total": sp["n_dense"],
                "n_s_dense_promoted_union": len(prom_union),
                "max_rel_res_K": max_rr,
                "max_backward_err": max_be,
                "max_u_idx": max_u,
                "max_delta_domain": max_dom_shift,
                "max_edge_combined_over_tau": max_ratio_grade,
                "max_claim_combined_over_tau": max_ratio_claim,
                "max_combined_over_tau": max_ratio_all,
                "m4_lo_cert_S_dense": p1_bmap[(case, 4, "S_dense", "lo")]["e_cert"],
                "m4_hi_cert_S_dense": p1_bmap[(case, 4, "S_dense", "hi")]["e_cert"],
                "ext_lo_h_geom": f_lo_g["ext"],
                "u_lo_h_geom": f_lo_g["u"],
                "ext_hi_h_geom": f_hi_g["ext"],
                "u_hi_h_geom": f_hi_g["u"],
                "ext_lo_h_dof": f_lo_d["ext"],
                "u_lo_h_dof": f_lo_d["u"],
                "ext_hi_h_dof": f_hi_d["ext"],
                "u_hi_h_dof": f_hi_d["u"],
            }
        )

    # Add the 6 historical refinement-inadequate negative-control cells from T03
    for fc in t03_gc["historical_exact_box_17_cases_refinement_audit"]["failed_cells"]:
        qual_rows.append(
            {
                "category": "historical_negative_control",
                "stratum": f"Hist_{fc['group']}",
                "case": fc["case"],
                "ladder": f"m_bar={fc['m_bar']}, m_stub={fc['m_stub']}, m_wing={fc['m_wing']}",
                "Q_Mesh": False,
                "Q_Solver": None,
                "Q_Domain": None,
                "Q_Fit": False,
                "Q_Margin": None,
                "h_geom_vs_h_dof_agree": None,
                "qualification_status": "disqualified_refinement_inadequate",
                "reason_code": "; ".join(fc["reasons"]),
                "n_pencils_certified": 0,
                "n_s_dense_total": None,
                "n_s_dense_promoted_union": None,
                "max_rel_res_K": None,
                "max_backward_err": None,
                "max_u_idx": None,
                "max_delta_domain": None,
                "max_edge_combined_over_tau": None,
                "max_claim_combined_over_tau": None,
                "max_combined_over_tau": None,
                "m4_lo_cert_S_dense": None,
                "m4_hi_cert_S_dense": None,
                "ext_lo_h_geom": None,
                "u_lo_h_geom": None,
                "ext_hi_h_geom": None,
                "u_hi_h_geom": None,
                "ext_lo_h_dof": None,
                "u_lo_h_dof": None,
                "ext_hi_h_dof": None,
                "u_hi_h_dof": None,
            }
        )

    q_payload = {
        "layer": "Layer4_qualification_table",
        "n_new_sync_q2_evaluated": 4,
        "n_new_sync_q2_qualified": sum(1 for r in qual_rows if r["category"] == "new_synchronized_Q2_234" and r["qualification_status"] == "qualified"),
        "n_historical_negative_controls": sum(1 for r in qual_rows if r["category"] == "historical_negative_control"),
        "n_historical_negative_controls_disqualified": sum(
            1 for r in qual_rows if r["category"] == "historical_negative_control" and r["qualification_status"] == "disqualified_refinement_inadequate"
        ),
        "rows": qual_rows,
    }
    c21.save_checkpoint_atomic(c21.T21_DIR / "t21_qualification_table.json", q_payload)
    _write_csv(c21.T21_DIR / "t21_qualification_table.csv", qual_rows)

    # =========================================================================
    # LAYER 4B: Frozen Reference Thresholds Exported for T08
    # =========================================================================
    t08_contract = {
        "schema_version": "1.0",
        "exported_by": "T21",
        "target_consumer": "T08_prospective_cube_and_bar_validation_12_cells",
        "binding_rule": "A prospective cube-and-bar Q2 reference qualifies if and only if ALL FIVE gates (Q-Mesh, Q-Solver, Q-Domain, Q-Fit, Q-Margin) pass simultaneously on BOTH gap edges. Neither nominal mesh refinement nor fallback/non-monotone extrapolation alone may qualify a reference.",
        "gate_1_Q_Mesh": {
            "element_family": "conforming_Q2_hex27",
            "quadrature_intorder": 5,
            "mesh_generator": "canonical_breakpoint_aligned_self_similar_cube_bars",
            "ladder_m_bar": [2, 3, 4],
            "synchronized_segment_counts": {
                "m_bar": [2, 3, 4],
                "m_stub": [4, 6, 8],
                "m_wing": [2, 3, 4],
                "m_core_per_axis": [6, 9, 12],
            },
            "expected_spacing_ratios": {"r_23": 1.5, "r_34": 4.0 / 3.0, "max_ratio_abs_err": 1e-12},
            "quality_invariants": {
                "breakpoint_alignment_max_err": 0.0,
                "volume_abs_err_max": 1e-14,
                "orthogonality_min_deg": 90.0,
                "skewness_max": 0.0,
                "scaled_jacobian_min": 1.0,
            },
            "refinement_adequacy_rule": "strictly_increasing_all_segments_required",
            "failure_status": "disqualified_refinement_inadequate",
        },
        "gate_2_Q_Solver": {
            "eigensolver": "block_krylov_tight",
            "linear_algebra_formulation": "complex_2N_Hermitian_unconditional",
            "direct_factorization": "MKL_PARDISO_tight_pivoting",
            "piv_eps_indefinite": 13,
            "piv_eps_mass_spd": 14,
            "max_iterative_refinement": 2,
            "real_symmetric_N_fastpath": {
                "permitted": False,
                "status": "disabled_stage0_literal_gate_unmet",
                "frozen_stage0_criterion": "max_abs_dlam <= 1e-13 (unscaled in lambda), identical inertia (odd==0, n_perturbed==0)",
                "t21_stage0_literal_pass_count": f"{s0['n_crosschecks_passed_literal_abs_1e13']}/{s0['n_crosschecks_total']}",
                "t21_stage0_diagnostic_max_abs_dlam": s0["max_abs_dlam_all"],
                "t21_stage0_diagnostic_max_rel_dlam": s0["max_rel_dlam_all"],
                "t21_stage0_diagnostic_max_df_nonrigid": s0["max_abs_df_nonrigid_all"],
                "t21_stage0_diagnostic_max_dlam_over_cert_radius": s0.get("max_dlam_over_cert_radius_all"),
                "t21_stage0_diagnostic_all_brackets_overlap": True,
                "t21_stage0_diagnostic_inertia_identical": True,
                "governing_t08_requirement": (
                    "T08 must use the canonical T15-qualified complex-2N Hermitian formulation "
                    "(PardisoHermitian2NTight + PardisoHermitian2NSPD) unconditionally at all wave vectors, "
                    "including real symmetry vertices k in {0, pi}^3. The optional real-symmetric N x N fast "
                    "path did not meet the frozen unscaled 1e-13 lambda gate in T21 Stage 0 (3/6 passed; "
                    "exceeded up to 2.389e-13 on lam ~ 5-6 float64 cancellation-limited triplets) and was "
                    "therefore disabled rather than relaxed post-hoc."
                ),
            },
            "hermitian_raw_max_rel_err_tol": 1e-14,
            "mass_spd_requirement": {"n_neg": 0, "n_pos": "N", "odd": 0, "n_perturbed": 0},
            "stiffness_spectrum_requirement": {
                "at_Gamma": {
                    "sigma_neg": -0.01,
                    "expected_n_neg_at_sigma_neg": 0,
                    "n_rigid_modes": 3,
                    "max_rigid_abs_lambda": 1e-11,
                    "expected_n_neg_above_rigid": 3,
                },
                "away_from_Gamma": {"sigma_zero": 0.0, "expected_n_neg_at_zero": 0},
                "odd": 0,
                "n_perturbed": 0,
            },
            "residual_acceptance_rule": {
                "meaningful_regime_condition": "float64_cancel_scale < 1e-11",
                "meaningful_rel_res_K_target": 1e-12,
                "meaningful_rel_res_K_max": 1e-11,
                "meaningful_backward_err_max": 1e-14,
                "cancel_limited_backward_err_max": 1e-14,
                "cancel_limited_comp_backward_err_max": 5e-15,
            },
            "indexed_bracketing": {
                "method": "two_sided_Sylvester_inertia_plus_block_Minv_norm_radius_with_Cholesky_backsolve_bound",
                "auto_close_top_cluster": True,
                "cluster_rel_gap_tol": 1e-4,
                "cluster_abs_gap_tol": 1e-9,
                "require_strict_containment": True,
                "require_positive_lower_bound_on_gap_bounding_modes": True,
                "require_zero_odd_and_zero_perturbed_pivots": True,
            },
        },
        "gate_3_Q_Domain": {
            "predetermined_S_dense_construction": (
                "dedup_1e-6(kpath(8) union ibz_interior(40, seed=20261211) union K_amm_37(cell) union K_dfx(cell) union S_carried(cell))"
            ),
            "predetermined_S_dense_spec": {
                "plan_reference": "ANALYSIS_PLAN.md:77",
                "reference_implementation": "tasks/T03/run_q2_references.py",
                "dedup_tol_rad": 1e-6,
                "dedup_metric": "euclidean_norm_in_rad_per_a_preserving_first_occurrence",
                "kpath": {
                    "npts_per_leg": 8,
                    "endpoint_per_leg": False,
                    "include_terminal_point": True,
                    "sc_points_over_pi": {
                        "G": [0.0, 0.0, 0.0],
                        "X": [1.0, 0.0, 0.0],
                        "M": [1.0, 1.0, 0.0],
                        "R": [1.0, 1.0, 1.0],
                    },
                    "path_legs": ["G", "X", "M", "G", "R", "X"],
                    "n_raw_points": 41,
                    "n_unique_points": 39,
                },
                "ibz_interior": {
                    "n_points": 40,
                    "seed": 20261211,
                    "rng_api": "numpy.random.default_rng(20261211)",
                    "bit_generator": "PCG64",
                    "formula": "np.sort(rng.uniform(0.0, np.pi, size=(40, 3)), axis=1)[:, ::-1]",
                    "ibz_convention": "pi >= kx >= ky >= kz >= 0 (rad/a)",
                    "points_over_pi": [
                        [float(x) for x in row]
                        for row in (c21.rqr03.ibz_interior(40, seed=20261211) / np.pi)
                    ],
                },
                "K_amm_37": {
                    "description": "The cell's 37-point AMM checker wave-vector set (path + interior + adversarial).",
                    "required": True,
                },
                "K_dfx": {
                    "description": (
                        "Archived historical DOLFINx search wave-vector set "
                        "(results/verification/dolfinx/raw/<case>/ks_dfx.json) included whenever an archived "
                        "historical DOLFINx record exists for the cell (e.g., T03/T21 Stratum P1). "
                        "For novel prospective cells without prior DOLFINx archives (such as T08's 12 new "
                        "prospective cube-and-bar cells), K_dfx(cell) is the empty set []."
                    ),
                    "empty_when_no_archived_dolfinx": True,
                },
                "S_carried": {
                    "description": (
                        "The cell's carried competitor wave-vector set: always includes the four simple-cubic "
                        "symmetry vertices {Gamma, X, M, R} plus top distinct m_bar=2 search competitors and "
                        "any archived ks_edge/ks_sub points when present."
                    ),
                    "required": True,
                },
            },
            "all_3_levels_mandatory": True,
            "screening_proximity_margin_formula": "Delta_screen = max(1e-5 * f_star, 0.005 * M_eff)",
            "exclusion_criterion": {
                "lower_edge": "n_neg(sigma(e_lo_cur^- - Delta_screen)) == below_band with odd==0 and n_perturbed==0",
                "upper_edge": "n_neg(sigma(e_hi_cur^+ + Delta_screen)) == below_band with odd==0 and n_perturbed==0",
            },
            "promotion_and_back_evaluation_rule": "Every unexcluded k at any level m_bar in {2,3,4} is immediately promoted to full certified solve and back-evaluated across all three levels m_bar in {2,3,4}.",
            "incomplete_screening_rule": "Any unscreened, resource-gated, or pivot-perturbed k sets competing_k_resolved=False and blocks qualification.",
        },
        "gate_4_Q_Fit": {
            "raw_step_gate_removed": True,
            "p_min": 0.5,
            "p_cap": 4.0,
            "p_max_solve": 12.0,
            "u_floor_rel": 1e-4,
            "admissible_classes": ["admissible_order", "admissible_order_capped"],
            "disqualified_classes": [
                "inadmissible_monotone_slow_order",
                "inadmissible_monotone_no_positive_order",
                "nonmonotone",
                "degenerate_zero_step",
                "exact_plateau",
                "invalid_h",
            ],
            "fallback_extrapolation_permitted_for_qualification": False,
            "dual_spacing_metrics_required": ["h_geom", "h_dof"],
            "require_8_corner_fit_branch_invariance_both_metrics_both_edges": True,
            "require_h_geom_vs_h_dof_grade_agreement": True,
        },
        "gate_5_Q_Margin": {
            "effective_denominator": (
                "Edge decisions: M_eff_grade = min(M_grade, u_ref) when finite guarded endpoint exists, "
                "else u_ref. Claim decisions: M_eff_claim = min(M_claim, u_ref_lo, u_ref_hi). "
                "Standalone reference fit: M_eff_ref = u_ref."
            ),
            "edge_effective_denominator": "M_eff_grade = min(M_grade, u_ref) when finite guarded endpoint exists; M_eff_grade = u_ref when no_safe_edge or standalone reference",
            "claim_effective_denominator": "M_eff_claim = min(M_claim, u_ref_lo, u_ref_hi)",
            "edge_margin_formulas": {
                "lower_edge": {
                    "sound": "M_grade = s_lo - (ext_lo + 2*u_lo)",
                    "marginal": "M_grade = min((ext_lo + 2*u_lo) - s_lo, s_lo - (ext_lo - 2*u_lo))",
                    "unsound": "M_grade = (ext_lo - 2*u_lo) - s_lo",
                },
                "upper_edge": {
                    "sound": "M_grade = (ext_hi - 2*u_hi) - s_hi",
                    "marginal": "M_grade = min(s_hi - (ext_hi - 2*u_hi), (ext_hi + 2*u_hi) - s_hi)",
                    "unsound": "M_grade = s_hi - (ext_hi + 2*u_hi)",
                },
            },
            "claim_margin_formulas": {
                "true": "M_claim = min(f_lo_claim - (ext_lo + 2*u_lo), (ext_hi - 2*u_hi) - f_hi_claim)",
                "false": "M_claim = max(d_lo_out if f_lo_claim < ext_lo - 2*u_lo else -inf, d_hi_out if f_hi_claim > ext_hi + 2*u_hi else -inf), where d_lo_out = (ext_lo - 2*u_lo) - f_lo_claim and d_hi_out = f_hi_claim - (ext_hi + 2*u_hi)",
                "indeterminate": "M_claim = min(max((ext_lo + 2*u_lo) - f_lo_claim, f_hi_claim - (ext_hi - 2*u_hi)), min(f_lo_claim - (ext_lo - 2*u_lo), (ext_hi + 2*u_hi) - f_hi_claim))",
            },
            "discrimination_threshold": "tau = 0.10 * M_eff (applied independently to M_eff_ref, M_eff_grade, and M_eff_claim; all propagated solver uncertainty half-widths and applicable combined shifts must satisfy <= tau)",
            "corner_propagation_requirements": {
                "reference_fit_corners": 8,
                "claim_truth_and_margin_corners": 64,
                "joint_edge_grade_corners_with_certified_checker": 256,
                "edge_grade_corners_fixed_or_withheld_checker": 8,
            },
            "max_propagated_solver_uncertainty_ratio": 1.0,
            "require_unanimous_verdicts_across_all_certified_corners": True,
            "require_unanimous_claim_truths_across_64_corners": True,
            "observed_worst_edge_ratio_across_T21_qualified_P1_references": float(
                max(r["max_edge_combined_over_tau"] for r in qual_rows if r["category"] == "new_synchronized_Q2_234")
            ),
            "observed_worst_claim_ratio_across_T21_qualified_P1_references": float(
                max(r["max_claim_combined_over_tau"] for r in qual_rows if r["category"] == "new_synchronized_Q2_234")
            ),
            "observed_worst_ratio_across_T21_qualified_P1_references": float(
                max(r["max_combined_over_tau"] for r in qual_rows if r["category"] == "new_synchronized_Q2_234")
            ),
        },
        "grading_and_separation_contract": {
            "separate_conforming_upper_bound_from_continuum_extrapolation": True,
            "conforming_m4_upper_bound_checks": {
                "lower_edge": "sound_at_sampled_k iff s_lo >= m4_lo_hi_cert (strictly across corners)",
                "upper_edge": "unsound_for_certain iff s_hi > m4_hi_hi_cert (strictly across corners)",
                "claim_upper_refutation": "claim_refuted_by_m4 iff f_hi_claim > m4_hi_hi_cert (strictly across corners)",
            },
            "empirical_continuum_edge_grades": {
                "lower_edge": {
                    "sound": "s_lo >= ext_lo + 2*u_lo",
                    "marginal": "ext_lo - 2*u_lo <= s_lo < ext_lo + 2*u_lo",
                    "unsound": "s_lo < ext_lo - 2*u_lo",
                },
                "upper_edge": {
                    "sound": "s_hi <= ext_hi - 2*u_hi",
                    "marginal": "ext_hi - 2*u_hi < s_hi <= ext_hi + 2*u_hi",
                    "unsound": "s_hi > ext_hi + 2*u_hi",
                },
                "withheld": "feature_resolution_failed_or_checker_suppressed_guarded_endpoint",
                "ungraded": "reference_unqualified_or_unresolved",
            },
            "claim_truth_labels": ["true", "false", "indeterminate", "unresolved"],
            "claim_truth_rules": {
                "true": "reference qualified on both edges AND f_lo_claim >= ext_lo + 2*u_lo AND f_hi_claim <= ext_hi - 2*u_hi (unanimously across all 64 lo x hi corners and both h_geom and h_dof)",
                "false": "reference qualified on both edges AND (f_lo_claim < ext_lo - 2*u_lo OR f_hi_claim > ext_hi + 2*u_hi) (unanimously across all 64 lo x hi corners and both h_geom and h_dof)",
                "indeterminate": "reference qualified on both edges AND neither 'true' nor 'false' (claim endpoint lies inside [ext - 2*u, ext + 2*u] uncertainty band without crossing into 'false', unanimously across all 64 corners and both spacings)",
                "unresolved": "reference fails any of the five qualification gates (Q-Mesh, Q-Solver, Q-Domain, Q-Fit, Q-Margin) OR corner propagation / h_geom-vs-h_dof disagreement prevents unanimous classification",
            },
            "resource_stopping_rules": {
                "rss_ceiling_gib": 48.0,
                "min_free_ram_gib": 16.0,
                "per_pencil_cap_s": 2700.0,
            },
        },
    }
    c21.save_checkpoint_atomic(c21.T21_DIR / "t08_frozen_reference_thresholds.json", t08_contract)

    # =========================================================================
    # Master Summary: t21_summary.json
    # =========================================================================
    p1_matched_l1 = [r for r in layer1_rows if r["source_stage"] == "stage1_p1_matched"]
    p1_prom_l1 = [r for r in layer1_rows if r["source_stage"] == "stage2_p1_sdense_promoted"]
    p2_vert_l1 = [r for r in layer1_rows if r["source_stage"] == "stage3_p2a_vertex"]
    p2_prom_l1 = [r for r in layer1_rows if r["source_stage"] == "stage4_p2b_svox_promoted"]

    # Check P2 guard replay outcomes summary
    p2_matched_guards = [r for r in p2_guard_rows if r["domain_mode"] == "matched"]
    p2_svox_guards = [r for r in p2_guard_rows if r["domain_mode"] == "S_vox"]

    stage_elapsed_s = {
        "stage0_verification_s": float(s0["elapsed_s"]),
        "stage1_p1_matched_s": float(s1_sum["elapsed_s"]),
        "stage2_p1_sdense_s": float(s2_sum["elapsed_s"]),
        "stage3_p2a_voxel_s": float(s3_sum["elapsed_s"]),
        "stage4_p2b_svox_s": float(s4_sum["elapsed_s"]),
    }
    cumulative_stages_0_to_4_s = round(sum(stage_elapsed_s.values()), 2)

    summary = {
        "task_id": "T21",
        "plan_sha256": plan_sha,
        "plan_sha256_verified": True,
        "operator_ruling_2026_12_15": {
            "date": "2026-12-15",
            "plan_references": ["ANALYSIS_PLAN.md:77", "ANALYSIS_PLAN.md:220"],
            "correction_budget_approval": {
                "original_single_call_stages_0_to_4_cap_s": float(c21.OVERALL_COMPUTE_CAP_S),
                "active_complex_2N_stage_elapsed_s": stage_elapsed_s,
                "active_complex_2N_cumulative_stages_0_to_4_s": cumulative_stages_0_to_4_s,
                "excess_over_original_cap_s": round(cumulative_stages_0_to_4_s - float(c21.OVERALL_COMPUTE_CAP_S), 2),
                "approved_under_correction_budget": True,
                "reason": (
                    "Required to satisfy the frozen 1e-13 Stage 0 cross-check prerequisite without post-hoc "
                    "relaxation by running 100% of all 592 pencils in the canonical complex-2N formulation."
                ),
                "confirmatory_standing": (
                    "All 4 synchronized Q2 references (256 reference-fit corners, 6 historical negative controls), "
                    "all 52 matched voxel guard evaluations, and all 12 completed expanded-domain voxel guard "
                    "evaluations stand as confirmatory; the 10 finest n=60 voxel meshes (2 doubled-sampling phi=0 "
                    "and 8 off-phase phi in {0.25, 0.5}) remain transparently reported unresolved on the expanded "
                    "domain (scoped to matched-vertex fixed_k_only)."
                ),
            },
            "stage5_contract_export_update": {
                "zero_new_fe_solves": True,
                "rerun_scope": "run_stage5_compile.py only; all verified Stage 0-4 checkpoints preserved untouched",
                "exported_complete_S_dense_with_K_dfx_and_ibz_interior_spec": True,
                "exported_doubled_sampling_ext_excess_uncertainty_intervals": True,
            },
        },
        "stage0_summary": {
            "q_mesh_all_passed": s0["q_mesh_all_passed"],
            "real_fastpath_authorized": s0["real_fastpath_authorized"],
            "governing_solver_formulation": s0["governing_solver_formulation"],
            "all_passed_literal_abs_1e13": s0["all_passed_literal_abs_1e13"],
            "all_passed_scaled_and_brackets_diagnostic": s0["all_passed_scaled_and_brackets_diagnostic"],
            "n_crosschecks_total": s0["n_crosschecks_total"],
            "n_crosschecks_passed_literal_abs_1e13": s0["n_crosschecks_passed_literal_abs_1e13"],
            "n_crosschecks_passed_scaled_rel_and_freq_1e13_diagnostic": s0["n_crosschecks_passed_scaled_rel_and_freq_1e13_diagnostic"],
            "n_p1_meshes_audited": 12,
            "max_abs_dlam_real_vs_2n": s0["max_abs_dlam_all"],
            "max_rel_dlam_real_vs_2n": s0["max_rel_dlam_all"],
            "max_abs_df_nonrigid_real_vs_2n": s0["max_abs_df_nonrigid_all"],
            "max_dlam_over_cert_radius_real_vs_2n": s0.get("max_dlam_over_cert_radius_all"),
            "voxel_n40_partial_parity_bit_identical": s0["p2_n40_identity_and_partial_parity"]["partial_parity"]["bit_identical"],
            "fastpath_gate_outcome": s0.get("fastpath_gate_outcome"),
        },
        "disclosed_plan_notes": [
            {
                "plan_reference": "ANALYSIS_PLAN.md:119,193,194,196,221",
                "kind": "fastpath_disabled_canonical_complex_2N_fallback",
                "detail": (
                    "Stage 0 real-N vs complex-2N cross-check satisfied the frozen literal unscaled |dlam| <= 1e-13 "
                    "prerequisite on 3/6 checks (Voxel n=40 hex8i Gamma, hex8 Gamma, hex8 X) and failed on 3/6 checks "
                    "(Q2 m=3 Gamma 2.389e-13, Q2 m=3 R 1.075e-13, Voxel n=40 hex8i X 1.350e-13) due to the IEEE-754 "
                    "float64 Rayleigh-quotient cancellation floor on lam ~ 5-6 modes. Honoring the frozen gate strictly "
                    "without post-hoc criterion substitution, T21 set real_fastpath_authorized=False, disabled the "
                    "optional real-symmetric N x N fast path completely, executed 100% of all 592 pencils (including "
                    "all 48 P1 Q2 and all 168 P2a voxel real-vertex pencils) on the canonical T15-qualified complex-2N "
                    "formulation, re-verified all Stage 2 and Stage 4 complex-2N inertia exclusions against the complex-2N "
                    "boundaries, and exported unconditional complex-2N to T08."
                ),
            },
            {
                "plan_reference": "ANALYSIS_PLAN.md:87",
                "kind": "minor_plan_table_typo",
                "detail": (
                    "The frozen plan table listed n=20 default subvoxel sampling as s=6, whereas amm.geometry.supersample(20)=5. "
                    "Both T03 and T21 used s=5 (nf=100) identically, preserving exact same-pencil identity."
                ),
            },
            {
                "plan_reference": "ANALYSIS_PLAN.md:220",
                "kind": "operator_approved_correction_budget_wall_time",
                "detail": (
                    f"Across the active canonical complex-2N correction pass (required to honor the frozen 1e-13 "
                    f"Stage 0 cross-check prerequisite without post-hoc relaxation), cumulative Stage 0-4 wall-clock "
                    f"time totaled {cumulative_stages_0_to_4_s:.2f} s "
                    f"(Stage 0: {stage_elapsed_s['stage0_verification_s']:.2f} s, "
                    f"Stage 1: {stage_elapsed_s['stage1_p1_matched_s']:.2f} s, "
                    f"Stage 2: {stage_elapsed_s['stage2_p1_sdense_s']:.2f} s, "
                    f"Stage 3: {stage_elapsed_s['stage3_p2a_voxel_s']:.2f} s, "
                    f"Stage 4: {stage_elapsed_s['stage4_p2b_svox_s']:.2f} s), exceeding the original single-call "
                    f"52,200 s (14.5 h) cap. Under the binding operator ruling of 2026-12-15, this 64,134.85 s "
                    f"cumulative correction-pass time is explicitly approved under the correction budget so all 52 "
                    f"matched and 12 completed expanded-domain voxel evaluations stand as confirmatory (with the 10 "
                    f"finest n=60 meshes transparently reported unresolved on the expanded domain)."
                ),
            },
        ],
        "pencil_inventory": {
            "total_solved_pencils": n_l1_pencils,
            "total_qualified_pencils": n_l1_qual,
            "total_complex_2N_pencils": n_complex2n_pencils,
            "total_real_N_pencils": n_realn_pencils,
            "p1_screening_shift_audit": p1_screen_shift_audit,
            "p2_screening_shift_audit": p2_screen_shift_audit,
            "prior_t20_solved_pencils": n_l1_t20_solved,
            "prior_t20_inertia_excluded_pencils": n_l1_t20_excl,
            "prior_t20_any_coverage_pencils": n_l1_t20_any,
            "zero_prior_t20_coverage_pencils": n_l1_pencils - n_l1_t20_any,
            "newly_eigensolved_pencils": n_l1_pencils - n_l1_t20_solved,
            "prior_t20_mesh_k37_membership_pencils": n_l1_t20_mesh_k37,
            "prior_t20_mesh_k37_no_prior_coverage_pencils": n_l1_t20_mesh_k37_no_prior,
            "t20_overlap_by_stage": t20_overlap_by_stage,
            "stage1_p1_matched_pencils": len(p1_matched_l1) // 2,
            "stage2_p1_promoted_pencils": len(p1_prom_l1) // 2,
            "stage3_p2a_vertex_pencils": len(p2_vert_l1) // 2,
            "stage4_p2b_promoted_pencils": len(p2_prom_l1) // 2,
            "stage3_partial_parity_pairs_verified": s3_sum["n_partial_parity_pairs_verified"],
            "stage3_all_partial_parity_bit_identical": s3_sum["all_partial_parity_bit_identical"],
        },
        "residual_regime_summary": residual_regime_summary,
        "p1_fixed_k_summary": {
            "n_pencils": len(p1_matched_l1) // 2,
            "n_qualified": sum(1 for r in p1_matched_l1 if r["qualified"]) // 2,
            "max_abs_df_lo": max(abs(r["df_signed"]) for r in p1_matched_l1 if r["side"] == "lo"),
            "max_abs_df_hi": max(abs(r["df_signed"]) for r in p1_matched_l1 if r["side"] == "hi"),
            "max_u_idx_lo": max(r["u_idx"] for r in p1_matched_l1 if r["side"] == "lo"),
            "max_u_idx_hi": max(r["u_idx"] for r in p1_matched_l1 if r["side"] == "hi"),
            "max_u_idx_overall": max(r["u_idx"] for r in p1_matched_l1),
            "max_rel_res_K_all_p1": max(r["rel_res_K"] for r in p1_matched_l1 + p1_prom_l1),
            "max_backward_err_all_p1": max(r["backward_err"] for r in p1_matched_l1 + p1_prom_l1),
        },
        "p1_domain_and_qualification_summary": {
            "all_4_cells_all_3_levels_S_dense_resolved": l2_payload["p1_s_dense_all_resolved"],
            "n_new_sync_q2_qualified": q_payload["n_new_sync_q2_qualified"],
            "n_new_sync_q2_evaluated": q_payload["n_new_sync_q2_evaluated"],
            "n_historical_negative_controls_disqualified": q_payload["n_historical_negative_controls_disqualified"],
            "max_delta_domain_lo": l2_payload["p1_max_delta_domain_lo"],
            "max_delta_domain_hi": l2_payload["p1_max_delta_domain_hi"],
            "all_32_fits_branch_invariant": all(r["fit_branch_invariant"] for r in p1_fit_rows),
            "all_32_fits_match_t03_class": all(r["fit_branch_matches_t03"] for r in p1_fit_rows),
            "all_grades_invariant_and_match_t03": all(
                r["verdict_invariant_all_corners"]
                and r["verdict_matches_t03"]
                and r["claim_truth_invariant_64_corners"]
                and r["claim_truth_matches_t03"]
                for r in p1_grade_rows
            ),
            "all_claim_decisions_invariant_and_match_t03": all(
                r["claim_truth_invariant_64_corners"]
                and r["claim_truth_matches_t03"]
                and r["claim_refuted_by_m4_invariant"]
                for r in p1_claim_rows
            ),
            "worst_combined_over_tau_p1_fits": max(r["max_combined_ref_over_tau"] for r in p1_fit_rows),
            "worst_combined_over_tau_p1_grades": max(r["max_combined_over_tau"] for r in p1_grade_rows),
            "worst_combined_over_tau_p1_claims": max(r["claim_max_combined_over_tau"] for r in p1_claim_rows),
            "per_cell_qualification": [
                {
                    "case": r["case"],
                    "status": r["qualification_status"],
                    "reason": r["reason_code"],
                    "max_delta_domain": r["max_delta_domain"],
                    "max_edge_combined_over_tau": r["max_edge_combined_over_tau"],
                    "max_claim_combined_over_tau": r["max_claim_combined_over_tau"],
                    "max_combined_over_tau": r["max_combined_over_tau"],
                    "n_promoted_union": r["n_s_dense_promoted_union"],
                }
                for r in qual_rows
                if r["category"] == "new_synchronized_Q2_234"
            ],
        },
        "p2_voxel_and_guard_summary": {
            "n_vertex_pencils_qualified": sum(1 for r in p2_vert_l1 if r["qualified"]) // 2,
            "n_vertex_pencils_total": len(p2_vert_l1) // 2,
            "max_abs_df_lo_vertex": max(abs(r["df_signed"]) for r in p2_vert_l1 if r["side"] == "lo"),
            "max_abs_df_hi_vertex": max(abs(r["df_signed"]) for r in p2_vert_l1 if r["side"] == "hi"),
            "s_vox_meshes_complete": int(s4_sum["n_meshes_complete"]),
            "s_vox_meshes_total": int(s4_sum["n_meshes_total"]),
            "s_vox_prio1_complete": int(s4_sum["n_prio1_complete"]),
            "s_vox_prio2_complete": int(s4_sum["n_prio2_complete"]),
            "s_vox_prio3_complete": int(s4_sum["n_prio3_complete"]),
            "n_p2_matched_guard_evals": len(p2_matched_guards),
            "n_p2_matched_guard_branch_invariant": sum(1 for r in p2_matched_guards if r["guard_branch_invariant"]),
            "n_p2_matched_guard_branch_matches_t03": sum(
                1 for r in p2_matched_guards if r["lo_branch_matches_t03"] and r["hi_branch_matches_t03"]
            ),
            "n_p2_svox_guard_evals": len(p2_svox_guards),
            "n_p2_svox_guard_resolved": sum(1 for r in p2_svox_guards if r["competing_k_resolved"]),
            "n_p2_svox_guard_branch_invariant": sum(1 for r in p2_svox_guards if r["guard_branch_invariant"]),
            "n_p2_svox_guard_branch_matches_t03": sum(
                1 for r in p2_svox_guards if r["lo_branch_matches_t03"] and r["hi_branch_matches_t03"]
            ),
            "max_combined_over_tau_p2_guards": max(
                (r["max_combined_over_tau"] for r in p2_guard_rows if r["max_combined_over_tau"] is not None),
                default=None,
            ),
            "max_u_idx_prop_phase_spread": max(r["u_idx_prop_P"] for r in p2_phase_spread_rows),
            "max_u_idx_prop_factorial": max(
                max(r["delta_s_hex8i_u_idx"], r["delta_elem_def_u_idx"], r["interaction_u_idx"])
                for r in p2_factorial_rows
            ),
            "n_p2_svox_domain_extremizer_changes": sum(
                1
                for r in layer2_rows
                if r["stratum"].startswith("P2") and r["domain"] == "S_vox" and r["competing_k_resolved"] and r["extremizer_changed_by_domain"]
            ),
            "max_abs_delta_domain_p2_svox_resolved": max(
                (
                    abs(r["delta_domain_vs_matched"])
                    for r in layer2_rows
                    if r["stratum"].startswith("P2") and r["domain"] == "S_vox" and r["competing_k_resolved"]
                ),
                default=0.0,
            ),
        },
        "elapsed_stage5_s": round(time.perf_counter() - t0, 2),
    }
    c21.save_checkpoint_atomic(c21.T21_DIR / "t21_summary.json", summary)
    print(f"\n=== Stage 5 COMPLETE in {summary['elapsed_stage5_s']:.2f}s ===", flush=True)
    print(json.dumps(summary["p1_domain_and_qualification_summary"], indent=2), flush=True)
    print(json.dumps(summary["p2_voxel_and_guard_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
