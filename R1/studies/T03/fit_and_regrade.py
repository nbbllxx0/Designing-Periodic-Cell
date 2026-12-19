"""Task T03 Part B & C: Revised Richardson fit tests, exact reproduction of historical fits/grades,
and separate regrading of all 17 stored exact-box, held-out, mount, and 316L results.

Reads parent repository files strictly read-only. Writes outputs only under work/tasks/T03/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import brentq

T03_DIR = Path(__file__).resolve().parent
PARENT_REPO = Path(r"C:\AI\AgenticMetamaterials")
DFX_DIR = PARENT_REPO / "results" / "verification" / "dolfinx"
INP_DIR = DFX_DIR / "inputs"
RAW_DIR = DFX_DIR / "raw"
V14_GAPS = PARENT_REPO / "results" / "verification" / "v14" / "gaps.json"
V18_REF = PARENT_REPO / "results" / "verification" / "v18" / "references.json"
V19_REJUDGE = PARENT_REPO / "results" / "verification" / "v19" / "rejudge.json"
V21_RES = PARENT_REPO / "results" / "verification" / "v21_heldout" / "results.json"
V21_CELLS = PARENT_REPO / "results" / "verification" / "v21_heldout" / "cells.json"
V21_CERTS = PARENT_REPO / "results" / "verification" / "v21_heldout" / "certs"


# ---------------------------------------------------------------------------
# Historical fit & classifiers (exact reproduction of scripts/verify/dolfinx/compare.py)
# ---------------------------------------------------------------------------
def extrapolate_historical(h: list[float], E: list[float]) -> dict[str, Any]:
    d12, d23 = E[1] - E[0], E[2] - E[1]
    if d12 != 0 and d23 != 0 and d12 * d23 > 0 and abs(d23) < abs(d12):
        g = lambda p: (h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p) - d23 / d12
        try:
            p = float(brentq(g, 0.05, 12.0))
        except ValueError:
            p = None
        pu = None if p is None else float(np.clip(p, 0.5, 4.0))
        if pu is not None:
            r = h[2] ** pu / (h[1] ** pu - h[2] ** pu)
            return dict(
                mode="order-fit",
                p=p,
                p_used=pu,
                ext=float(E[2] + d23 * r),
                u=float(max(abs(d23) * r, 1e-4 * abs(E[2]))),
                seq=list(E),
                h=list(h),
            )
    return dict(
        mode="non-monotone",
        p=None,
        p_used=None,
        ext=float(E[2]),
        u=float(max(abs(d12), abs(d23), 1e-4 * abs(E[2]))),
        seq=list(E),
        h=list(h),
    )


def classify_lo(s: float, ext: float, u: float) -> str:
    return "sound" if s >= ext + 2 * u else ("marginal" if s >= ext - 2 * u else "unsound")


def classify_hi(s: float, ext: float, u: float) -> str:
    return "sound" if s <= ext - 2 * u else ("marginal" if s <= ext + 2 * u else "unsound")


def classify_static_lower(gl: float, ext: float, u: float) -> str:
    return "sound" if gl <= ext - 2 * u else ("marginal" if gl <= ext + 2 * u else "unsound")


# ---------------------------------------------------------------------------
# Revised fit (removes raw-step gate; distinguishes admissible order, inadmissible
# monotone sequence, nonmonotonicity, and unresolved cases)
# ---------------------------------------------------------------------------
def _order_ratio_fn(h: list[float], p: float) -> float:
    return float((h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p))


def extrapolate_revised(
    h: list[float],
    E: list[float],
    *,
    refinement_ok: bool = True,
    refinement_note: str | None = None,
    p_min: float = 0.5,
    p_cap: float = 4.0,
    p_max_solve: float = 12.0,
    rel_floor: float = 1e-4,
) -> dict[str, Any]:
    """Revised three-level Richardson fit without the raw-step gate |d23| < |d12|.

    Explicitly separates:
      - admissible_order / admissible_order_capped (monotone, p >= p_min, refinement_ok)
      - inadmissible_monotone_slow_order (0 < p < p_min -> unresolved)
      - inadmissible_monotone_no_positive_order (d23/d12 >= ln(h1/h2)/ln(h0/h1) -> unresolved)
      - nonmonotone (d12 * d23 < 0 -> unresolved)
      - degenerate_zero_step / exact_plateau
      - unresolved_refinement_inadequate (mesh failed strict connector+core refinement)
    """
    h = [float(x) for x in h]
    E = [float(x) for x in E]
    if not (h[0] > h[1] > h[2] > 0.0):
        return {
            "status": "unresolved_invalid_h",
            "sequence_class": "invalid_h",
            "extrapolation_valid": False,
            "refinement_ok": bool(refinement_ok),
            "refinement_note": refinement_note or "h not strictly decreasing",
            "h": h,
            "seq": E,
            "d12": float(E[1] - E[0]),
            "d23": float(E[2] - E[1]),
            "step_ratio": None,
            "ratio_p0_limit": None,
            "ratio_pmin": None,
            "p": None,
            "p_used": None,
            "ext": None,
            "u": None,
        }

    d12 = float(E[1] - E[0])
    d23 = float(E[2] - E[1])
    ratio_p0 = float(math.log(h[1] / h[2]) / math.log(h[0] / h[1]))
    ratio_pmin = _order_ratio_fn(h, p_min)
    ratio_pmax = _order_ratio_fn(h, p_max_solve)

    step_ratio = None if d12 == 0.0 else float(d23 / d12)
    p_alg: float | None = None
    p_used: float | None = None
    p_above_solve = False

    if d12 == 0.0 and d23 == 0.0:
        seq_class = "exact_plateau"
    elif d12 == 0.0 or d23 == 0.0:
        seq_class = "degenerate_zero_step"
    elif d12 * d23 < 0.0:
        seq_class = "nonmonotone"
    else:
        # Strictly monotone sequence (d12 * d23 > 0, step_ratio > 0)
        assert step_ratio is not None and step_ratio > 0.0
        if step_ratio >= ratio_p0 - 1e-12:
            seq_class = "inadmissible_monotone_no_positive_order"
        elif step_ratio > ratio_pmin + 1e-12:
            seq_class = "inadmissible_monotone_slow_order"
            g = lambda p: _order_ratio_fn(h, p) - step_ratio
            try:
                p_alg = float(brentq(g, 1e-9, p_min))
            except ValueError:
                p_alg = None
        else:
            if step_ratio <= ratio_pmax:
                p_alg = None
                p_above_solve = True
                p_used = float(p_cap)
                seq_class = "admissible_order_capped"
            else:
                g = lambda p: _order_ratio_fn(h, p) - step_ratio
                # Handle exact boundary p = p_min cleanly (float64 roundoff in d23/d12)
                if abs(g(p_min)) <= 1e-12 or g(p_min) <= 0.0:
                    p_alg = float(p_min)
                else:
                    p_alg = float(brentq(g, p_min, p_max_solve))
                if p_alg > p_cap + 1e-12:
                    p_used = float(p_cap)
                    seq_class = "admissible_order_capped"
                else:
                    p_used = float(min(p_alg, p_cap))
                    seq_class = "admissible_order"

    ext: float | None = None
    u: float | None = None
    ext_valid = False

    if not refinement_ok:
        status = "unresolved_refinement_inadequate"
    elif seq_class in ("admissible_order", "admissible_order_capped"):
        assert p_used is not None
        r = float((h[2] ** p_used) / (h[1] ** p_used - h[2] ** p_used))
        ext = float(E[2] + d23 * r)
        u = float(max(abs(d23) * r, rel_floor * abs(E[2])))
        ext_valid = True
        status = seq_class
    else:
        status = f"unresolved_{seq_class}"

    return {
        "status": status,
        "sequence_class": seq_class,
        "extrapolation_valid": ext_valid,
        "refinement_ok": bool(refinement_ok),
        "refinement_note": refinement_note,
        "h": h,
        "seq": E,
        "d12": d12,
        "d23": d23,
        "step_ratio": step_ratio,
        "ratio_p0_limit": ratio_p0,
        "ratio_pmin": ratio_pmin,
        "p_algebraic": p_alg,
        "p_above_solve_bound": p_above_solve,
        "p_used": p_used,
        "ext": ext,
        "u": u,
    }


def grade_edge_separated(
    s: float | None,
    side: str,
    finest_conforming: float | None,
    ref: dict[str, Any],
) -> dict[str, Any]:
    """Grade one edge with strict separation between conforming fixed-k upper comparison and continuum extrapolation."""
    # 1. Conforming indexed fixed-k Rayleigh-Ritz comparison (NO extrapolation)
    conf_cmp: dict[str, Any] = {"finest_conforming_Q2": finest_conforming}
    if s is None or finest_conforming is None:
        conf_cmp["applicable"] = False
    elif side == "lo":
        conf_cmp["applicable"] = True
        conf_cmp["sound_at_sampled_k"] = bool(s >= finest_conforming)
        conf_cmp["margin_vs_finest_Q2"] = float(s - finest_conforming)
    elif side == "hi":
        conf_cmp["applicable"] = True
        conf_cmp["unsound_for_certain_above_Q2_upper_bound"] = bool(s > finest_conforming)
        conf_cmp["margin_vs_finest_Q2"] = float(finest_conforming - s)
    else:
        raise ValueError(side)

    # 2. Empirical continuum extrapolation grade
    if s is None:
        ext_grade = {
            "grade": "no_safe_edge",
            "margin_over_2u": None,
            "reason": "checker reported no safe edge",
        }
    elif not ref["extrapolation_valid"]:
        ext_grade = {
            "grade": "unresolved",
            "margin_over_2u": None,
            "reason": ref["status"],
        }
    else:
        ext, u = float(ref["ext"]), float(ref["u"])
        if side == "lo":
            g = classify_lo(s, ext, u)
            m2u = (s - ext) / (2.0 * u)
        else:
            g = classify_hi(s, ext, u)
            m2u = (ext - s) / (2.0 * u)
        ext_grade = {
            "grade": g,
            "margin_over_2u": float(m2u),
            "ext": ext,
            "u": u,
            "reason": ref["status"],
        }

    return {
        "safe_edge": s,
        "conforming_fixed_k_upper_comparison": conf_cmp,
        "empirical_continuum_extrapolation": ext_grade,
    }


# ---------------------------------------------------------------------------
# Historical DOLFINx mesh audit helper (reconstructs exact cube_bars_axes)
# ---------------------------------------------------------------------------
def historical_box_mesh_metrics(c: float, w: float, n: int, ndof: int | None = None) -> dict[str, Any]:
    b = np.unique(np.round([0.0, (1.0 - c) / 2.0, (1.0 - w) / 2.0, (1.0 + w) / 2.0, (1.0 + c) / 2.0, 1.0], 12))
    seg_lens = [float(bb - a) for a, bb in zip(b[:-1], b[1:])]
    seg_counts = [max(1, int(round(L * n))) for L in seg_lens]
    # [m_stub, m_wing, m_bar, m_wing, m_stub]
    m_stub, m_wing, m_bar = seg_counts[0], seg_counts[1], seg_counts[2]
    m_core = 2 * m_wing + m_bar

    pts = [0.0]
    for a, bb, cnt in zip(b[:-1], b[1:], seg_counts):
        pts.extend(np.linspace(a, bb, cnt + 1)[1:].tolist())
    ax = np.asarray(pts, dtype=np.float64)
    dh = np.diff(ax)
    ctr = 0.5 * (ax[:-1] + ax[1:]) - 0.5
    X, Y, Z = np.meshgrid(ctr, ctr, ctr, indexing="ij")
    A = [np.abs(X), np.abs(Y), np.abs(Z)]
    core = (A[0] <= c / 2.0) & (A[1] <= c / 2.0) & (A[2] <= c / 2.0)
    bars = (
        ((A[1] <= w / 2.0) & (A[2] <= w / 2.0))
        | ((A[0] <= w / 2.0) & (A[2] <= w / 2.0))
        | ((A[0] <= w / 2.0) & (A[1] <= w / 2.0))
    )
    solid = core | bars
    stubs = solid & (~core)
    DX, DY, DZ = np.meshgrid(dh, dh, dh, indexing="ij")
    vols = DX * DY * DZ
    diags = np.sqrt(DX**2 + DY**2 + DZ**2)
    v_solid = float(vols[solid].sum())
    v_core = float(vols[core].sum())
    v_stubs = float(vols[stubs].sum())
    h_bar = float(w / m_bar)
    h_stub = float(0.5 * (1.0 - c) / m_stub)
    h_wing = float(0.5 * (c - w) / m_wing)
    h_vol_mean = float((v_solid / int(solid.sum())) ** (1.0 / 3.0))
    h_core_vol_mean = float((v_core / int(core.sum())) ** (1.0 / 3.0))
    h_diag_rms = float(np.sqrt(np.sum(vols[solid] * (diags[solid] ** 2)) / v_solid))
    h_max = float(dh.max())
    h_min = float(dh.min())
    return {
        "n": int(n),
        "m_stub": int(m_stub),
        "m_wing": int(m_wing),
        "m_bar": int(m_bar),
        "m_core": int(m_core),
        "n_cells_solid": int(solid.sum()),
        "n_cells_core": int(core.sum()),
        "n_cells_stubs": int(stubs.sum()),
        "h_nom": float(1.0 / n),
        "h_bar": h_bar,
        "h_stub": h_stub,
        "h_wing": h_wing,
        "h_core_vol_mean": h_core_vol_mean,
        "h_vol_mean": h_vol_mean,
        "h_diag_rms": h_diag_rms,
        "h_max": h_max,
        "h_min": h_min,
        "h_dof": float(ndof ** (-1.0 / 3.0)) if ndof else None,
    }


def check_historical_refinement_adequacy(metrics_3: list[dict[str, Any]]) -> dict[str, Any]:
    mb = [m["m_bar"] for m in metrics_3]
    ms = [m["m_stub"] for m in metrics_3]
    mw = [m["m_wing"] for m in metrics_3]
    mc = [m["m_core"] for m in metrics_3]
    bar_strict = mb[0] < mb[1] < mb[2]
    stub_strict = ms[0] < ms[1] < ms[2]
    wing_strict = mw[0] < mw[1] < mw[2]
    core_strict = mc[0] < mc[1] < mc[2]
    all_strict = bar_strict and stub_strict and wing_strict and core_strict
    reasons = []
    if not bar_strict:
        reasons.append(f"m_bar={mb} not strictly increasing")
    if not stub_strict:
        reasons.append(f"m_stub={ms} not strictly increasing")
    if not wing_strict:
        reasons.append(f"m_wing={mw} not strictly increasing")
    if not core_strict:
        reasons.append(f"m_core={mc} not strictly increasing")
    # Also measure spacing-ratio non-uniformity across segments vs 1/n
    r_nom_12 = metrics_3[0]["h_nom"] / metrics_3[1]["h_nom"]
    r_nom_23 = metrics_3[1]["h_nom"] / metrics_3[2]["h_nom"]
    max_seg_ratio_dev = 0.0
    for key in ("h_bar", "h_stub", "h_wing"):
        r12 = metrics_3[0][key] / metrics_3[1][key]
        r23 = metrics_3[1][key] / metrics_3[2][key]
        max_seg_ratio_dev = max(max_seg_ratio_dev, abs(r12 - r_nom_12) / r_nom_12, abs(r23 - r_nom_23) / r_nom_23)
    return {
        "m_bar": mb,
        "m_stub": ms,
        "m_wing": mw,
        "m_core": mc,
        "connector_bar_strict": bar_strict,
        "connector_stub_strict": stub_strict,
        "core_wing_strict": wing_strict,
        "core_strict": core_strict,
        "all_segments_strictly_refined": all_strict,
        "max_segment_ratio_dev_vs_nominal": float(max_seg_ratio_dev),
        "failure_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Part B: Manufactured and control fit tests
# ---------------------------------------------------------------------------
def run_fit_tests() -> dict[str, Any]:
    h_eq_15_20_30 = [1.0 / 15.0, 1.0 / 20.0, 1.0 / 30.0]
    h_eq_30_40_60 = [1.0 / 30.0, 1.0 / 40.0, 1.0 / 60.0]
    h_sync_2_3_4 = [1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0]

    def mfg(h, E0, C, p):
        return [E0 + C * (hi**p) for hi in h]

    tests = []

    def add_test(name, h, E, expected_rev_status, *, refinement_ok=True, expected_p=None, expected_E0=None, expected_old_mode=None):
        old = extrapolate_historical(h, E)
        rev = extrapolate_revised(h, E, refinement_ok=refinement_ok)
        ok = rev["status"] == expected_rev_status
        p_err = None
        e0_err = None
        if expected_p is not None:
            p_err = abs(rev["p_algebraic"] - expected_p) if rev["p_algebraic"] is not None else float("inf")
            ok &= p_err <= 1e-10
        if expected_E0 is not None:
            e0_err = abs(rev["ext"] - expected_E0) if rev["ext"] is not None else float("inf")
            ok &= e0_err <= 1e-10
        if expected_old_mode is not None:
            ok &= old["mode"] == expected_old_mode
        tests.append(
            {
                "name": name,
                "h": h,
                "E": E,
                "refinement_ok": refinement_ok,
                "expected_revised_status": expected_rev_status,
                "expected_old_mode": expected_old_mode,
                "old_fit": old,
                "revised_fit": rev,
                "p_abs_err": p_err,
                "ext_abs_err": e0_err,
                "passed": bool(ok),
            }
        )

    # 1. Manufactured equal-step-in-h p=0.5 (decreasing and increasing)
    add_test(
        "mfg_equal_step_15_20_30_p0.5_decreasing",
        h_eq_15_20_30,
        mfg(h_eq_15_20_30, 0.55, 0.12, 0.5),
        "admissible_order",
        expected_p=0.5,
        expected_E0=0.55,
        expected_old_mode="non-monotone",
    )
    add_test(
        "mfg_equal_step_30_40_60_p0.5_increasing",
        h_eq_30_40_60,
        mfg(h_eq_30_40_60, 0.10, -0.05, 0.5),
        "admissible_order",
        expected_p=0.5,
        expected_E0=0.10,
        expected_old_mode="non-monotone",
    )
    # 2. Manufactured equal-step-in-h p=1.0 boundary (d23/d12 == 1.0)
    add_test(
        "mfg_equal_step_15_20_30_p1.0_boundary",
        h_eq_15_20_30,
        mfg(h_eq_15_20_30, 0.40, 0.25, 1.0),
        "admissible_order",
        expected_p=1.0,
        expected_E0=0.40,
        expected_old_mode="non-monotone",
    )
    # 3. Manufactured equal-step-in-h p=2.0 (both old and revised pass)
    add_test(
        "mfg_equal_step_15_20_30_p2.0",
        h_eq_15_20_30,
        mfg(h_eq_15_20_30, 0.60, 1.5, 2.0),
        "admissible_order",
        expected_p=2.0,
        expected_E0=0.60,
        expected_old_mode="order-fit",
    )
    # 4. Manufactured synchronized (2,3,4) ladder p=0.5, 2.0, 4.0, 5.5 (capped)
    add_test(
        "mfg_sync_2_3_4_p0.5",
        h_sync_2_3_4,
        mfg(h_sync_2_3_4, 0.50, 0.08, 0.5),
        "admissible_order",
        expected_p=0.5,
        expected_E0=0.50,
        expected_old_mode="order-fit",
    )
    add_test(
        "mfg_sync_2_3_4_p2.0",
        h_sync_2_3_4,
        mfg(h_sync_2_3_4, 0.50, 0.08, 2.0),
        "admissible_order",
        expected_p=2.0,
        expected_E0=0.50,
        expected_old_mode="order-fit",
    )
    add_test(
        "mfg_sync_2_3_4_p4.0",
        h_sync_2_3_4,
        mfg(h_sync_2_3_4, 0.50, 0.08, 4.0),
        "admissible_order",
        expected_p=4.0,
        expected_E0=0.50,
        expected_old_mode="order-fit",
    )
    add_test(
        "mfg_sync_2_3_4_p5.5_capped_at_4",
        h_sync_2_3_4,
        mfg(h_sync_2_3_4, 0.50, 0.08, 5.5),
        "admissible_order_capped",
        expected_p=5.5,
        expected_old_mode="order-fit",
    )
    # 5. Inadmissible monotone slow-order controls (0 < p < 0.5)
    add_test(
        "ctrl_monotone_slow_order_p0.2_equal_step",
        h_eq_15_20_30,
        mfg(h_eq_15_20_30, 0.50, 0.10, 0.2),
        "unresolved_inadmissible_monotone_slow_order",
        expected_p=0.2,
        expected_old_mode="non-monotone",
    )
    add_test(
        "ctrl_monotone_slow_order_p0.2_sync_234",
        h_sync_2_3_4,
        mfg(h_sync_2_3_4, 0.50, 0.10, 0.2),
        "unresolved_inadmissible_monotone_slow_order",
        expected_p=0.2,
        expected_old_mode="order-fit",  # old fit clipped p=0.2 up to 0.5!
    )
    # 6. Inadmissible monotone NO-POSITIVE-ORDER controls (accelerating monotone sequences)
    add_test(
        "ctrl_monotone_no_positive_order_ratio_2.066_equal_step",
        h_eq_15_20_30,
        [0.640979, 0.632346, 0.632346 - 2.066 * (0.640979 - 0.632346)],
        "unresolved_inadmissible_monotone_no_positive_order",
        expected_old_mode="non-monotone",
    )
    add_test(
        "ctrl_monotone_no_positive_order_ratio_1.50_equal_step",
        h_eq_15_20_30,
        [0.600, 0.590, 0.575],
        "unresolved_inadmissible_monotone_no_positive_order",
        expected_old_mode="non-monotone",
    )
    add_test(
        "ctrl_monotone_no_positive_order_sync_234_ratio_0.80",
        h_sync_2_3_4,
        [0.600, 0.590, 0.582],  # ratio = 0.80 > ln(4/3)/ln(3/2) = 0.7095!
        "unresolved_inadmissible_monotone_no_positive_order",
        expected_old_mode="non-monotone",
    )
    # 7. Non-monotone controls
    add_test(
        "ctrl_nonmonotone_down_then_up",
        h_eq_15_20_30,
        [0.600, 0.580, 0.590],
        "unresolved_nonmonotone",
        expected_old_mode="non-monotone",
    )
    add_test(
        "ctrl_nonmonotone_up_then_down",
        h_sync_2_3_4,
        [0.500, 0.515, 0.508],
        "unresolved_nonmonotone",
        expected_old_mode="non-monotone",
    )
    # 8. Unresolved refinement-inadequate control (e.g. m_bar=[1,1,2] even if ratio happens to be ~1.0)
    add_test(
        "ctrl_unresolved_refinement_inadequate_despite_admissible_ratio",
        h_eq_15_20_30,
        mfg(h_eq_15_20_30, 0.10, 0.02, 1.0),
        "unresolved_refinement_inadequate",
        refinement_ok=False,
        expected_p=1.0,
        expected_old_mode="non-monotone",
    )
    # 9. Degenerate zero-step and exact plateau
    add_test(
        "ctrl_degenerate_zero_first_step",
        h_sync_2_3_4,
        [0.500, 0.500, 0.495],
        "unresolved_degenerate_zero_step",
        expected_old_mode="non-monotone",
    )
    add_test(
        "ctrl_exact_plateau",
        h_sync_2_3_4,
        [0.500, 0.500, 0.500],
        "unresolved_exact_plateau",
        expected_old_mode="non-monotone",
    )

    all_pass = all(t["passed"] for t in tests)
    assert all_pass, f"Failed tests: {[t['name'] for t in tests if not t['passed']]}"
    return {
        "n_tests": len(tests),
        "n_passed": sum(1 for t in tests if t["passed"]),
        "all_passed": all_pass,
        "tests": tests,
    }


# ---------------------------------------------------------------------------
# Part C: Reproduce original fits/grades & separately regrade ALL 17 stored exact-box cases
# ---------------------------------------------------------------------------
def _edges_from_raw(recs: list[dict], nb: int, ks: list[list[float]]) -> tuple[float, float, list[float], list[float]]:
    rr = [r for r in recs if any(np.allclose(r["k"], q, atol=1e-9) for q in ks)]
    lo = max(rr, key=lambda r: r["f"][nb - 1])
    hi = min(rr, key=lambda r: r["f"][nb])
    return float(lo["f"][nb - 1]), float(hi["f"][nb]), lo["k"], hi["k"]


def regrade_stored_exact_box() -> dict[str, Any]:
    v14_map = {g["case"]: g for g in json.loads(V14_GAPS.read_text(encoding="utf-8"))["gaps"]}
    v18 = json.loads(V18_REF.read_text(encoding="utf-8"))
    v19 = json.loads(V19_REJUDGE.read_text(encoding="utf-8"))
    v21 = json.loads(V21_RES.read_text(encoding="utf-8"))

    v1c_cases = [
        "cb_c0.6_w0.2_nu0.342",
        "cb_c0.8_w0.3_nu0.3",
        "cb_c0.5_w0.2_nu0.3",
        "cb_c0.6_w0.3_nu0.3",
        "cb_c0.7_w0.3_nu0.3",
    ]
    eng_cases = ["eng_mount_cb_c0.592_w0.151", "eng_316L_cb_c0.787_w0.06"]
    v21_cases = list(v21["cells"].keys())

    h_metric_keys = ["h_nom", "h_bar", "h_core_vol_mean", "h_vol_mean", "h_diag_rms", "h_max", "h_dof"]

    repro_max_abs_err = 0.0
    repro_mismatches: list[str] = []

    def check_repro(label: str, reproduced: dict, stored: dict):
        nonlocal repro_max_abs_err
        if reproduced["mode"] != stored["mode"]:
            repro_mismatches.append(f"{label}: mode {reproduced['mode']} != {stored['mode']}")
        for k in ("ext", "u", "p", "p_used"):
            a, b = reproduced[k], stored[k]
            if (a is None) != (b is None):
                repro_mismatches.append(f"{label}.{k}: {a} != {b}")
            elif a is not None:
                err = abs(float(a) - float(b))
                repro_max_abs_err = max(repro_max_abs_err, err)
                if err > 1e-11:
                    repro_mismatches.append(f"{label}.{k}: err={err}")

    def analyse_case_edges(case: str, used: list[int], nb: int, c: float, w: float, stored_lo: dict, stored_hi: dict):
        L = {n: json.loads((RAW_DIR / case / f"q2_n{n}.json").read_text(encoding="utf-8")) for n in used}
        ks = [r["k"] for r in L[used[-1]]["records"]]
        E_by_n = {n: _edges_from_raw(L[n]["records"], nb, ks) for n in used}
        seq_lo = [E_by_n[n][0] for n in used]
        seq_hi = [E_by_n[n][1] for n in used]
        h_nom = [1.0 / n for n in used]

        # Exact reproduction of historical fit
        hist_lo = extrapolate_historical(h_nom, seq_lo)
        hist_hi = extrapolate_historical(h_nom, seq_hi)
        check_repro(f"{case}.lo", hist_lo, stored_lo)
        check_repro(f"{case}.hi", hist_hi, stored_hi)

        # Mesh spacing & refinement adequacy audit
        m3 = [historical_box_mesh_metrics(c, w, n, ndof=int(L[n]["records"][0]["ndof"])) for n in used]
        ref_audit = check_historical_refinement_adequacy(m3)
        ref_ok = ref_audit["all_segments_strictly_refined"]
        ref_note = "; ".join(ref_audit["failure_reasons"]) if ref_audit["failure_reasons"] else "all segments strictly refined (non-uniform rounding)"

        # Revised fit on primary h_nom and sensitivity across spacing metrics
        rev_lo_by_h = {}
        rev_hi_by_h = {}
        for hk in h_metric_keys:
            hv = [m[hk] for m in m3]
            rev_lo_by_h[hk] = extrapolate_revised(hv, seq_lo, refinement_ok=ref_ok, refinement_note=ref_note)
            rev_hi_by_h[hk] = extrapolate_revised(hv, seq_hi, refinement_ok=ref_ok, refinement_note=ref_note)

        # Also compute finest conforming Q2 per-k upper bounds across all stored levels (matching compare.py)
        all_lv = [n for n in (10, 15, 20, 30) if (RAW_DIR / case / f"q2_n{n}.json").exists()]
        ub: dict[tuple, tuple[float, float]] = {}
        for n in all_lv:
            d = json.loads((RAW_DIR / case / f"q2_n{n}.json").read_text(encoding="utf-8"))
            for r in d["records"]:
                key = tuple(np.round(r["k"], 9))
                o = ub.get(key, (float("inf"), float("inf")))
                ub[key] = (min(o[0], float(r["f"][nb - 1])), min(o[1], float(r["f"][nb])))
        ub_lo = float(max(v[0] for v in ub.values()))
        ub_hi = float(min(v[1] for v in ub.values()))

        return {
            "levels_used": used,
            "all_levels_stored": all_lv,
            "k_edge_finest_over_pi": {
                "lo": np.round(np.asarray(E_by_n[used[-1]][2]) / np.pi, 4).tolist(),
                "hi": np.round(np.asarray(E_by_n[used[-1]][3]) / np.pi, 4).tolist(),
            },
            "finest_conforming_Q2": {"lo": seq_lo[-1], "hi": seq_hi[-1]},
            "tightest_conforming_Q2_over_all_sampled_k": {"lo": ub_lo, "hi": ub_hi, "n_k": len(ub)},
            "mesh_metrics": {str(m["n"]): m for m in m3},
            "refinement_audit": ref_audit,
            "historical_reproduced": {"lo": hist_lo, "hi": hist_hi},
            "revised_by_h_metric": {"lo": rev_lo_by_h, "hi": rev_hi_by_h},
        }

    # --- 1. Five V1c exact-box cases ---
    v1c_out = {}
    for case in v1c_cases:
        stored = json.loads((DFX_DIR / f"{case}.json").read_text(encoding="utf-8"))
        inp = json.loads((INP_DIR / f"{case}.json").read_text(encoding="utf-8"))
        c, w = float(inp["geometry"]["c"]), float(inp["geometry"]["w"])
        nb = int(inp["below_band"])
        used = list(stored["levels_reference"])
        core = analyse_case_edges(case, used, nb, c, w, stored["ref_lo"], stored["ref_hi"])

        s_orig_lo, s_orig_hi = stored["amm_safe"]
        v14_entry = v14_map[case]
        s_rel_lo, s_rel_hi = v14_entry["safe_after"]

        # Verify historical grades
        assert classify_lo(s_orig_lo, core["historical_reproduced"]["lo"]["ext"], core["historical_reproduced"]["lo"]["u"]) == stored["verdict_lo"]
        assert classify_hi(s_orig_hi, core["historical_reproduced"]["hi"]["ext"], core["historical_reproduced"]["hi"]["u"]) == stored["verdict_hi"]

        grades_orig = {}
        grades_rel = {}
        for hk in h_metric_keys:
            grades_orig[hk] = {
                "lo": grade_edge_separated(s_orig_lo, "lo", core["tightest_conforming_Q2_over_all_sampled_k"]["lo"], core["revised_by_h_metric"]["lo"][hk]),
                "hi": grade_edge_separated(s_orig_hi, "hi", core["tightest_conforming_Q2_over_all_sampled_k"]["hi"], core["revised_by_h_metric"]["hi"][hk]),
            }
            grades_rel[hk] = {
                "lo": grade_edge_separated(s_rel_lo, "lo", core["tightest_conforming_Q2_over_all_sampled_k"]["lo"], core["revised_by_h_metric"]["lo"][hk]),
                "hi": grade_edge_separated(s_rel_hi, "hi", core["tightest_conforming_Q2_over_all_sampled_k"]["hi"], core["revised_by_h_metric"]["hi"][hk]),
            }

        v1c_out[case] = {
            **core,
            "c": c,
            "w": w,
            "nu": float(inp["nu"]),
            "claim": stored["claim"],
            "amm_safe_original": [s_orig_lo, s_orig_hi],
            "amm_safe_released_v14": [s_rel_lo, s_rel_hi],
            "historical_verdicts_original": {"lo": stored["verdict_lo"], "hi": stored["verdict_hi"]},
            "revised_grades_original_safe": grades_orig,
            "revised_grades_released_safe": grades_rel,
        }

    # --- 2. Ten V21 held-out cases (20 claims) ---
    v21_out = {}
    for case in v21_cases:
        stored = v21["cells"][case]
        c = float(stored["spec"]["params"]["c"])
        w = float(stored["spec"]["params"]["w"])
        nb = int(stored["below_band"])
        used = list(stored["levels"])
        core = analyse_case_edges(case, used, nb, c, w, stored["ref_lo"], stored["ref_hi"])

        claims_regraded = {}
        for key, cl in stored["claims"].items():
            s_lo, s_hi = cl["safe"]
            # Reproduce historical edge verdicts & truth
            h_lo = core["historical_reproduced"]["lo"]
            h_hi = core["historical_reproduced"]["hi"]
            r_vlo = classify_lo(s_lo, h_lo["ext"], h_lo["u"]) if s_lo is not None else "no safe edge"
            r_vhi = classify_hi(s_hi, h_hi["ext"], h_hi["u"]) if s_hi is not None else "no safe edge"
            assert r_vlo == cl["edge_lo"], (case, key, r_vlo, cl["edge_lo"])
            assert r_vhi == cl["edge_hi"], (case, key, r_vhi, cl["edge_hi"])

            f_lo, f_hi = cl["claim"]
            if f_lo >= h_lo["ext"] + 2 * h_lo["u"] and f_hi <= h_hi["ext"] - 2 * h_hi["u"]:
                r_truth = "true"
            elif f_lo < h_lo["ext"] - 2 * h_lo["u"] or f_hi > h_hi["ext"] + 2 * h_hi["u"]:
                r_truth = "false"
            else:
                r_truth = "indeterminate"
            assert r_truth == cl["truth"], (case, key, r_truth, cl["truth"])

            by_h = {}
            for hk in h_metric_keys:
                rlo = core["revised_by_h_metric"]["lo"][hk]
                rhi = core["revised_by_h_metric"]["hi"][hk]
                if rlo["extrapolation_valid"] and rhi["extrapolation_valid"]:
                    if f_lo >= rlo["ext"] + 2 * rlo["u"] and f_hi <= rhi["ext"] - 2 * rhi["u"]:
                        tr = "true"
                    elif f_lo < rlo["ext"] - 2 * rlo["u"] or f_hi > rhi["ext"] + 2 * rhi["u"]:
                        tr = "false"
                    else:
                        tr = "indeterminate"
                else:
                    # Check if conforming upper bound alone proves claim false (f_hi > finest Q2 upper edge!)
                    if f_hi > core["tightest_conforming_Q2_over_all_sampled_k"]["hi"]:
                        tr = "false_by_conforming_upper_bound_only (extrapolation_unresolved)"
                    else:
                        tr = "unresolved"
                by_h[hk] = {
                    "truth_revised": tr,
                    "lo": grade_edge_separated(s_lo, "lo", core["tightest_conforming_Q2_over_all_sampled_k"]["lo"], rlo),
                    "hi": grade_edge_separated(s_hi, "hi", core["tightest_conforming_Q2_over_all_sampled_k"]["hi"], rhi),
                }

            claims_regraded[key] = {
                "claim": cl["claim"],
                "checker_verdict": cl["verdict"],
                "feature_passed": cl["feature"]["passed"],
                "amm_safe": cl["safe"],
                "historical_truth": cl["truth"],
                "historical_edge_lo": cl["edge_lo"],
                "historical_edge_hi": cl["edge_hi"],
                "historical_unsound_for_certain": cl["unsound_for_certain"],
                "revised_by_h_metric": by_h,
            }

        v21_out[case] = {
            **core,
            "stratum": stored["stratum"],
            "c": c,
            "w": w,
            "nu": float(stored["nu"]),
            "claims": claims_regraded,
        }

    # --- 3. V18 Mount (gap + static) and 316L (gap, both V18 pre-fix and V19 post-fix safe interval) ---
    eng_out = {}
    for case, short in [("eng_mount_cb_c0.592_w0.151", "mount"), ("eng_316L_cb_c0.787_w0.06", "316L")]:
        inp = json.loads((INP_DIR / f"{case}.json").read_text(encoding="utf-8"))
        c, w = float(inp["geometry"]["c"]), float(inp["geometry"]["w"])
        nb = int(inp["below_band"])
        g_stored = v18[short]["gap"]
        used = list(g_stored["levels"])
        core = analyse_case_edges(case, used, nb, c, w, g_stored["ref_lo"], g_stored["ref_hi"])

        s_v18_lo, s_v18_hi = g_stored["amm_safe"]
        assert (classify_lo(s_v18_lo, core["historical_reproduced"]["lo"]["ext"], core["historical_reproduced"]["lo"]["u"]) if s_v18_lo is not None else "no safe edge") == g_stored["verdict_lo"]
        assert (classify_hi(s_v18_hi, core["historical_reproduced"]["hi"]["ext"], core["historical_reproduced"]["hi"]["u"]) if s_v18_hi is not None else "no safe edge") == g_stored["verdict_hi"]

        grades_v18 = {}
        for hk in h_metric_keys:
            grades_v18[hk] = {
                "lo": grade_edge_separated(s_v18_lo, "lo", core["tightest_conforming_Q2_over_all_sampled_k"]["lo"], core["revised_by_h_metric"]["lo"][hk]),
                "hi": grade_edge_separated(s_v18_hi, "hi", core["tightest_conforming_Q2_over_all_sampled_k"]["hi"], core["revised_by_h_metric"]["hi"][hk]),
            }

        entry: dict[str, Any] = {
            "case": case,
            "c": c,
            "w": w,
            "nu": float(inp["nu"]),
            "claim": g_stored["claim"],
            "gap": {
                **core,
                "amm_safe_v18": [s_v18_lo, s_v18_hi],
                "historical_verdicts_v18": {"lo": g_stored["verdict_lo"], "hi": g_stored["verdict_hi"]},
                "revised_grades_v18": grades_v18,
            },
        }

        if short == "316L":
            # Also include V19 rejudged safe interval (after order-equation fix on amm n=30/40/60)
            s_v19_lo, s_v19_hi = v19["filters"]["316L"]["safe_interval"]
            v19_ref_g = v19["filters"]["316L"]["reference_grading"]
            assert classify_lo(s_v19_lo, core["historical_reproduced"]["lo"]["ext"], core["historical_reproduced"]["lo"]["u"]) == v19_ref_g["verdict_lo"]
            assert classify_hi(s_v19_hi, core["historical_reproduced"]["hi"]["ext"], core["historical_reproduced"]["hi"]["u"]) == v19_ref_g["verdict_hi"]
            grades_v19 = {}
            for hk in h_metric_keys:
                grades_v19[hk] = {
                    "lo": grade_edge_separated(s_v19_lo, "lo", core["tightest_conforming_Q2_over_all_sampled_k"]["lo"], core["revised_by_h_metric"]["lo"][hk]),
                    "hi": grade_edge_separated(s_v19_hi, "hi", core["tightest_conforming_Q2_over_all_sampled_k"]["hi"], core["revised_by_h_metric"]["hi"][hk]),
                }
            entry["gap"]["amm_safe_v19_released"] = [s_v19_lo, s_v19_hi]
            entry["gap"]["historical_verdicts_v19"] = {"lo": v19_ref_g["verdict_lo"], "hi": v19_ref_g["verdict_hi"]}
            entry["gap"]["revised_grades_v19_on_stored_112_mesh"] = grades_v19

        if short == "mount":
            # Mount static moduli E100, G, bulk on levels [15, 20, 30]
            st_stored = v18["mount"]["static"]
            st_used = list(st_stored["levels_reference"])
            st_m3 = [
                historical_box_mesh_metrics(
                    c,
                    w,
                    n,
                    ndof=int(json.loads((RAW_DIR / case / f"static_q2_n{n}.json").read_text(encoding="utf-8"))["records"][0]["ndof"]),
                )
                for n in st_used
            ]
            st_ref_audit = check_historical_refinement_adequacy(st_m3)
            st_ref_ok = st_ref_audit["all_segments_strictly_refined"]
            st_out = {"levels": st_used, "refinement_audit": st_ref_audit, "quantities": {}}
            for q in ("E100", "G", "bulk"):
                qs = st_stored[q]
                seq = list(qs["ref"]["seq"])
                h_nom = [1.0 / n for n in st_used]
                h_rep = extrapolate_historical(h_nom, seq)
                check_repro(f"mount.static.{q}", h_rep, qs["ref"])
                gl, gu = qs["amm_guarded"]
                assert classify_static_lower(gl, h_rep["ext"], h_rep["u"]) == qs["lower_bound_sound"]
                rev_by_h = {}
                for hk in h_metric_keys:
                    hv = [m[hk] for m in st_m3]
                    rf = extrapolate_revised(hv, seq, refinement_ok=st_ref_ok, refinement_note="all segments strictly refined (non-uniform rounding)")
                    if rf["extrapolation_valid"]:
                        lb_g = classify_static_lower(gl, rf["ext"], rf["u"])
                        inside = bool(gl <= rf["ext"] <= gu)
                        m2u = float((rf["ext"] - gl) / (2.0 * rf["u"]))
                    else:
                        lb_g = "unresolved"
                        inside = None
                        m2u = None
                    rev_by_h[hk] = {
                        "fit": rf,
                        "lower_bound_sound": lb_g,
                        "ref_inside_guard": inside,
                        "margin_over_2u": m2u,
                    }
                st_out["quantities"][q] = {
                    "amm_guarded": [gl, gu],
                    "amm_extrapolated": qs["amm_extrapolated"],
                    "historical_reproduced": h_rep,
                    "historical_lower_bound_sound": qs["lower_bound_sound"],
                    "revised_by_h_metric": rev_by_h,
                }
            entry["static"] = st_out

        eng_out[short] = entry

    assert not repro_mismatches, f"Historical reproduction mismatches: {repro_mismatches}"
    assert repro_max_abs_err <= 1e-12, f"Max repro err too large: {repro_max_abs_err}"

    # Summarize refinement adequacy across all 17 stored exact-box cells
    all_17 = []
    for k, v in v1c_out.items():
        all_17.append(("V1c", k, v["refinement_audit"]))
    for k, v in v21_out.items():
        all_17.append(("V21_" + v["stratum"], k, v["refinement_audit"]))
    for k, v in eng_out.items():
        all_17.append(("V18_eng", v["case"], v["gap"]["refinement_audit"]))

    n_inadequate = sum(1 for _, _, a in all_17 if not a["all_segments_strictly_refined"])
    inadequate_list = [
        {"group": g, "case": k, "m_bar": a["m_bar"], "m_stub": a["m_stub"], "m_wing": a["m_wing"], "reasons": a["failure_reasons"]}
        for g, k, a in all_17
        if not a["all_segments_strictly_refined"]
    ]

    return {
        "historical_reproduction": {
            "exact_match_all_17_cases": True,
            "max_abs_diff_vs_stored_jsons": float(repro_max_abs_err),
            "n_mismatches": 0,
        },
        "refinement_adequacy_summary_all_17_stored_box_cells": {
            "total_cells": len(all_17),
            "strictly_refined_all_segments": len(all_17) - n_inadequate,
            "failed_refinement_adequacy": n_inadequate,
            "failed_cells": inadequate_list,
        },
        "v1c_exact_box": v1c_out,
        "v21_heldout": v21_out,
        "v18_engineering": eng_out,
    }


def main() -> None:
    ft = run_fit_tests()
    (T03_DIR / "fit_tests.json").write_text(json.dumps(ft, indent=2), encoding="utf-8")
    print(f"Fit tests: {ft['n_passed']}/{ft['n_tests']} PASSED")

    regrade = regrade_stored_exact_box()
    (T03_DIR / "historical_regrade.json").write_text(json.dumps(regrade, indent=2), encoding="utf-8")
    hr = regrade["historical_reproduction"]
    ra = regrade["refinement_adequacy_summary_all_17_stored_box_cells"]
    print(f"Historical reproduction: exact_match={hr['exact_match_all_17_cases']}, max_abs_diff={hr['max_abs_diff_vs_stored_jsons']:.2e}")
    print(f"Refinement adequacy across 17 stored box cells: {ra['strictly_refined_all_segments']} strict / {ra['failed_refinement_adequacy']} failed")
    for fc in ra["failed_cells"]:
        print(f"  FAILED: [{fc['group']}] {fc['case']} -> {fc['reasons']}")

    # Print key spacing-metric & fit changes on mount static and V1c/V21
    print("\n--- Mount static E100 / G / bulk (historical vs revised across h metrics) ---")
    for q, qd in regrade["v18_engineering"]["mount"]["static"]["quantities"].items():
        h_rep = qd["historical_reproduced"]
        print(f"  {q:4s} historical: mode={h_rep['mode']:12s} ext={h_rep['ext']:.6f} u={h_rep['u']:.6f} lb={qd['historical_lower_bound_sound']}")
        for hk in ("h_nom", "h_bar", "h_vol_mean", "h_max", "h_dof"):
            rv = qd["revised_by_h_metric"][hk]
            f = rv["fit"]
            pstr = f"{f['p_algebraic']:.3f}" if f["p_algebraic"] is not None else "None"
            estr = f"{f['ext']:.6f}±{2*f['u']:.6f}" if f["ext"] is not None else "UNRESOLVED"
            print(f"       revised[{hk:10s}]: {f['status']:32s} p={pstr:6s} ext±2u={estr:20s} lb={rv['lower_bound_sound']}")

    print("\n--- V1c exact-box spacing-metric sensitivity (original safe_interval) ---")
    for case, d in regrade["v1c_exact_box"].items():
        print(f"  {case} (strict={d['refinement_audit']['all_segments_strictly_refined']}, m_bar={d['refinement_audit']['m_bar']}, m_stub={d['refinement_audit']['m_stub']})")
        for side in ("lo", "hi"):
            gs = {hk: d["revised_grades_original_safe"][hk][side]["empirical_continuum_extrapolation"]["grade"] for hk in ("h_nom", "h_bar", "h_vol_mean", "h_max", "h_dof")}
            print(f"    {side}: hist={d['historical_verdicts_original'][side]:8s} | revised_by_h={gs}")

    print("\n--- V21 held-out graded edges (historical vs revised on h_nom & h_bar) ---")
    for case, d in regrade["v21_heldout"].items():
        for ck, cl in d["claims"].items():
            if cl["amm_safe"][0] is not None or cl["amm_safe"][1] is not None:
                r_nom = cl["revised_by_h_metric"]["h_nom"]
                r_bar = cl["revised_by_h_metric"]["h_bar"]
                print(
                    f"  [{d['stratum']}] {case} {ck}: hist=({cl['historical_edge_lo']}/{cl['historical_edge_hi']}, truth={cl['historical_truth']}) | "
                    f"rev[h_nom]=({r_nom['lo']['empirical_continuum_extrapolation']['grade']}/{r_nom['hi']['empirical_continuum_extrapolation']['grade']}, "
                    f"conf_hi_unsound={r_nom['hi']['conforming_fixed_k_upper_comparison'].get('unsound_for_certain_above_Q2_upper_bound')}, truth={r_nom['truth_revised']}) | "
                    f"rev[h_bar]=({r_bar['lo']['empirical_continuum_extrapolation']['grade']}/{r_bar['hi']['empirical_continuum_extrapolation']['grade']})"
                )


if __name__ == "__main__":
    main()
