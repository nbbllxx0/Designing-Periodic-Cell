"""Task T08 Stage 2: Deterministic Claim P and Claim F Construction from Stage 1 Q2 References.

Reads ONLY verified Stage 1 Q2 reference checkpoints (before any checker run).
Applies the exact frozen recipes in ANALYSIS_PLAN.md Section 5.2:
  - Evaluates 5-gate qualification (Q-Mesh, Q-Solver, Q-Domain on S_dense^(0), Q-Fit 8-corner
    branch invariance on h_geom and h_dof, Q-Margin standalone reference discrimination).
  - Constructs deterministic Claim P (central 40% of uncertainty-narrowed gap [L_+, U_-])
    and Claim F (f_lo = L_+ + 0.45*W_in, f_hi = U_+ + 0.50*u_hi_ref), rounded to 6 decimals.
  - Uses deterministic m_bar=4 fallback ONLY if Stage 1 fails qualification or W_in <= 0
    (never replacing any cell).
  - Locks tasks/T08/checkpoints/claims_frozen.json atomically before Stage 3 begins.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

T08_DIR = Path(__file__).resolve().parent
if str(T08_DIR) not in sys.path:
    sys.path.insert(0, str(T08_DIR))

import numpy as np  # noqa: E402
import t08_core as c08  # noqa: E402
import fit_and_regrade as far03  # noqa: E402


STAGE1_ROOT = c08.T08_DIR / "checkpoints" / "stage1_q2"
STAGE0_PATH = c08.T08_DIR / "checkpoints" / "stage0_verification.json"
CLAIMS_PATH = c08.T08_DIR / "checkpoints" / "claims_frozen.json"


def fit_branch_signature(fit: dict[str, Any], rel_floor: float = 1e-4) -> tuple:
    seq_cls = str(fit.get("sequence_class"))
    ext_valid = bool(fit.get("extrapolation_valid"))
    e_fin = abs(float(fit["seq"][-1]))
    u = fit.get("u")
    u_floor_active = bool(u is not None and abs(float(u) - rel_floor * e_fin) <= 1e-15 * max(1.0, e_fin))
    p_cap_active = bool(seq_cls == "admissible_order_capped")
    return (seq_cls, ext_valid, p_cap_active, u_floor_active)


def eval_8_corners_fit(
    h: list[float],
    intervals: list[tuple[float, float]],
    central: list[float],
    refinement_ok: bool = True,
) -> dict[str, Any]:
    fit_c = far03.extrapolate_revised(h, central, refinement_ok=refinement_ok)
    sig_c = fit_branch_signature(fit_c)

    corner_fits = []
    sigs = set()
    for bits in itertools.product((0, 1), repeat=3):
        seq = [float(intervals[i][bits[i]]) for i in range(3)]
        fc = far03.extrapolate_revised(h, seq, refinement_ok=refinement_ok)
        corner_fits.append(fc)
        sigs.add(fit_branch_signature(fc))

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


def load_stage1_cell_reference(cid: str, stage0: dict[str, Any]) -> dict[str, Any]:
    cell_dir = STAGE1_ROOT / cid
    s1_sum = c08.load_checkpoint(cell_dir / "stage1_cell_summary.json")
    m2_sum = c08.load_checkpoint(cell_dir / "m2_search_summary.json")
    if s1_sum is None or not s1_sum.get("complete") or m2_sum is None:
        raise RuntimeError(f"Stage 1 incomplete for {cid}")

    s_carried = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_carried_rad"]]
    s_dense0 = [np.asarray(k, dtype=np.float64) for k in m2_sum["s_dense0_rad"]]
    promoted_indices = list(s1_sum.get("promoted_k_indices", []))

    q_mesh_ok = bool(stage0["q_mesh_audit"]["cells"][cid]["q_mesh_passed"])
    q_solver_ok = True
    q_domain_ok = True
    level_bounds: dict[int, dict[str, Any]] = {}
    ndofs = []

    for m_bar in c08.LADDER:
        recs = []
        for idx, kv in enumerate(s_carried):
            p = cell_dir / "carried" / f"m{m_bar}_k{idx:02d}_{c08.k_tag(kv)}.json"
            r = c08.load_checkpoint(p)
            if r is None or not r.get("qualified"):
                q_solver_ok = False
            else:
                recs.append(r)

        for k_idx in promoted_indices:
            kv = s_dense0[k_idx]
            p = cell_dir / "promoted" / f"m{m_bar}_k{k_idx:03d}_{c08.k_tag(kv)}.json"
            r = c08.load_checkpoint(p)
            if r is None or not r.get("qualified"):
                q_solver_ok = False
                q_domain_ok = False
            else:
                recs.append(r)

        scr = c08.load_checkpoint(cell_dir / f"screen_m{m_bar}.json")
        if scr is None or not scr.get("complete"):
            q_domain_ok = False
        else:
            for ent in (scr.get("screened") or {}).values():
                st = ent.get("status")
                if st not in ("excluded", "promoted", "promoted_unexpected_count"):
                    q_domain_ok = False
                if ent.get("promoted") and not ent.get("promoted_qualified"):
                    q_domain_ok = False

        if not recs:
            raise RuntimeError(f"No qualified records for {cid} m_bar={m_bar}")
        ndofs.append(int(recs[0]["ndof"]))

        lo_best = max(recs, key=lambda r: float(r["lo"]["f_cert"]))
        hi_best = min(recs, key=lambda r: float(r["hi"]["f_cert"]))
        level_bounds[m_bar] = {
            "ndof": int(recs[0]["ndof"]),
            "n_certified_k": len(recs),
            "lo_central": float(max(r["lo"]["f_cert"] for r in recs)),
            "lo_min_cert": float(max(r["lo"]["f_lo_cert"] for r in recs)),
            "lo_max_cert": float(max(r["lo"]["f_hi_cert"] for r in recs)),
            "lo_k_label": lo_best["k_label"],
            "hi_central": float(min(r["hi"]["f_cert"] for r in recs)),
            "hi_min_cert": float(min(r["hi"]["f_lo_cert"] for r in recs)),
            "hi_max_cert": float(min(r["hi"]["f_hi_cert"] for r in recs)),
            "hi_k_label": hi_best["k_label"],
        }

    h_geom = [1.0 / m for m in c08.LADDER]
    h_dof = [n ** (-1.0 / 3.0) for n in ndofs]
    fits: dict[str, dict[str, Any]] = {}
    q_fit_ok = True
    q_margin_ok = True

    for metric, h in (("h_geom", h_geom), ("h_dof", h_dof)):
        fits[metric] = {}
        for side in ("lo", "hi"):
            central = [level_bounds[m][f"{side}_central"] for m in c08.LADDER]
            intervals = [(level_bounds[m][f"{side}_min_cert"], level_bounds[m][f"{side}_max_cert"]) for m in c08.LADDER]
            f8 = eval_8_corners_fit(h, intervals, central, refinement_ok=q_mesh_ok)
            fits[metric][side] = f8
            fc = f8["central"]
            if not (
                fc["extrapolation_valid"]
                and fc["sequence_class"] in ("admissible_order", "admissible_order_capped")
                and f8["fit_branch_invariant"]
            ):
                q_fit_ok = False
            if fc["extrapolation_valid"] and fc["u"] is not None:
                tau_ref = 0.10 * float(fc["u"])
                if (f8["u_idx_prop_ext"] or 0.0) > tau_ref or (f8["u_idx_prop_u"] or 0.0) > tau_ref:
                    q_margin_ok = False
            else:
                q_margin_ok = False

    stage1_qualified = bool(q_mesh_ok and q_solver_ok and q_domain_ok and q_fit_ok and q_margin_ok)
    return {
        "cell_id": cid,
        "q_mesh_ok": q_mesh_ok,
        "q_solver_ok": q_solver_ok,
        "q_domain_ok": q_domain_ok,
        "q_fit_ok": q_fit_ok,
        "q_margin_ok": q_margin_ok,
        "stage1_qualified": stage1_qualified,
        "level_bounds": {str(k): v for k, v in level_bounds.items()},
        "fits": fits,
    }


def main() -> None:
    t0 = time.perf_counter()
    c08.verify_frozen_contracts()
    stage0 = c08.load_checkpoint(STAGE0_PATH)
    if stage0 is None or not stage0.get("passed"):
        raise RuntimeError("Stage 0 verification missing or failed")

    claims_out: dict[str, Any] = {
        "stage": "Stage2_Deterministic_Claims_Frozen",
        "analysis_plan_sha256": c08.EXPECTED_PLAN_SHA256,
        "n_cells": len(c08.COHORT),
        "n_claims": 0,
        "cells": {},
    }

    print("=== Task T08 Stage 2: Deterministic Claim P & Claim F Construction ===", flush=True)
    for cell in c08.COHORT:
        cid = cell["cell_id"]
        ref = load_stage1_cell_reference(cid, stage0)
        b4 = ref["level_bounds"]["4"]
        e4_lo = float(b4["lo_central"])
        e4_hi = float(b4["hi_central"])

        if ref["stage1_qualified"]:
            fg_lo, fg_hi = ref["fits"]["h_geom"]["lo"]["central"], ref["fits"]["h_geom"]["hi"]["central"]
            fd_lo, fd_hi = ref["fits"]["h_dof"]["lo"]["central"], ref["fits"]["h_dof"]["hi"]["central"]
            L_plus = max(fg_lo["ext"] + 2.0 * fg_lo["u"], fd_lo["ext"] + 2.0 * fd_lo["u"])
            U_minus = min(fg_hi["ext"] - 2.0 * fg_hi["u"], fd_hi["ext"] - 2.0 * fd_hi["u"])
            U_plus = max(fg_hi["ext"] + 2.0 * fg_hi["u"], fd_hi["ext"] + 2.0 * fd_hi["u"])
            W_in = float(U_minus - L_plus)
            u_hi_ref = float(max(fg_hi["u"], fd_hi["u"]))
        else:
            L_plus = U_minus = U_plus = W_in = u_hi_ref = None

        if ref["stage1_qualified"] and W_in is not None and W_in > 0.0:
            claim_source = "qualified_stage1_continuum"
            claim_p = {
                "claim_type": "P",
                "f_lo": round(L_plus + 0.30 * W_in, 6),
                "f_hi": round(U_minus - 0.30 * W_in, 6),
            }
            claim_f = {
                "claim_type": "F",
                "f_lo": round(L_plus + 0.45 * W_in, 6),
                "f_hi": round(U_plus + 0.50 * u_hi_ref, 6),
            }
            assert claim_p["f_hi"] > claim_p["f_lo"] > 0.001
            assert claim_f["f_hi"] > claim_f["f_lo"] > 0.001
            has_claims = True
        elif e4_hi > e4_lo > 0.002:
            claim_source = "fallback_m4_exploratory"
            w4 = e4_hi - e4_lo
            claim_p = {
                "claim_type": "P",
                "f_lo": round(e4_lo + 0.30 * w4, 6),
                "f_hi": round(e4_hi - 0.30 * w4, 6),
            }
            claim_f = {
                "claim_type": "F",
                "f_lo": round(e4_lo + 0.45 * w4, 6),
                "f_hi": round(e4_hi + 0.01 * w4, 6),
            }
            has_claims = True
        else:
            claim_source = "no_open_gap"
            claim_p = None
            claim_f = None
            has_claims = False

        if has_claims:
            claims_out["n_claims"] += 2

        claims_out["cells"][cid] = {
            "cell": cell,
            "stage1_gates": {
                "q_mesh_ok": ref["q_mesh_ok"],
                "q_solver_ok": ref["q_solver_ok"],
                "q_domain_ok": ref["q_domain_ok"],
                "q_fit_ok": ref["q_fit_ok"],
                "q_margin_ok": ref["q_margin_ok"],
                "stage1_qualified": ref["stage1_qualified"],
            },
            "stage1_level_bounds": ref["level_bounds"],
            "stage1_continuum_summary": {
                "h_geom_lo": {k: ref["fits"]["h_geom"]["lo"]["central"][k] for k in ("status", "p_algebraic", "p_used", "ext", "u")},
                "h_geom_hi": {k: ref["fits"]["h_geom"]["hi"]["central"][k] for k in ("status", "p_algebraic", "p_used", "ext", "u")},
                "h_dof_lo": {k: ref["fits"]["h_dof"]["lo"]["central"][k] for k in ("status", "p_algebraic", "p_used", "ext", "u")},
                "h_dof_hi": {k: ref["fits"]["h_dof"]["hi"]["central"][k] for k in ("status", "p_algebraic", "p_used", "ext", "u")},
                "L_plus": L_plus,
                "U_minus": U_minus,
                "U_plus": U_plus,
                "W_in": W_in,
                "u_hi_ref": u_hi_ref,
            },
            "claim_source": claim_source,
            "claims": {"P": claim_p, "F": claim_f},
        }
        print(
            f"  [{cid} {cell['stratum']:8s}] s1_qual={ref['stage1_qualified']} src={claim_source} | "
            f"P=[{claim_p['f_lo']:.6f}, {claim_p['f_hi']:.6f}] | F=[{claim_f['f_lo']:.6f}, {claim_f['f_hi']:.6f}]"
            if has_claims
            else f"  [{cid} {cell['stratum']:8s}] NO OPEN GAP",
            flush=True,
        )

    claims_out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    c08.save_checkpoint_atomic(CLAIMS_PATH, claims_out)
    print(f"=== Stage 2 COMPLETE: locked {claims_out['n_claims']} claims in {CLAIMS_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
