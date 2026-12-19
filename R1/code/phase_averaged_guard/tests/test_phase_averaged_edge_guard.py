"""Unit and lockstep parity tests for the phase-averaged, phase-spread-guarded Bloch edge rule."""
from __future__ import annotations

import math
import pytest

from amm import bloch, certify, edge_projection


def test_p12_legacy_single_phase_fixes_conforming_bound_violation():
    """On T08 cell P12's legacy single-phase edges, adding phase spread and span-13 floor
    moves the guarded upper endpoint strictly below the conforming Q2 upper bound (0.629269)."""
    edges = {
        20: (0.299368, 0.636489),
        30: (0.286612, 0.632530),
        40: (0.285130, 0.632000),
    }
    phase_edges = [
        (0.286612, 0.632530),
        (0.289108, 0.633541),
        (0.290954, 0.634855),
    ]
    c_bloch = bloch.gap_convergence(edges, 0.385598, 0.523089, phase_edges=phase_edges)
    c_pure = edge_projection.evaluate_gap_convergence(edges, 0.385598, 0.523089, phase_edges=phase_edges)
    assert c_bloch["mode"] == "three-resolution"
    assert c_pure["mode"] == "three-resolution"
    assert c_bloch["passed"] is True
    assert c_pure["passed"] is True
    assert c_bloch["safe_interval"][1] < 0.629269
    assert c_bloch["safe_interval"][1] < 0.626208  # sound vs Q2 R - 2u
    assert abs(c_bloch["safe_interval"][0] - c_pure["safe_interval"][0]) < 1e-13
    assert abs(c_bloch["safe_interval"][1] - c_pure["safe_interval"][1]) < 1e-13
    # Verify phase spread entered remaining error on fitted-order branch
    hi = c_bloch["upper_edge"]
    assert hi["branch"] == "order-fit"
    assert math.isclose(hi["remaining"], hi["fit_remaining"] + hi["phase_spread"], rel_tol=1e-12)


def test_three_resolution_phase_averaged_mode_and_lockstep():
    """Three-resolution phase averaging recovers monotone O(h) order on P06 upper edge and
    produces identical reliance limits in `bloch` and pure-Python `edge_projection`."""
    edges = {20: (0.133746, 0.684091), 30: (0.129593, 0.682445), 40: (0.128579, 0.681079)}
    by_res = {
        20: [(0.133746, 0.684091), (0.139020, 0.685900), (0.133113, 0.684568)],
        30: [(0.129593, 0.682445), (0.128940, 0.681813), (0.130280, 0.682107)],
        40: [(0.128579, 0.681079), (0.127130, 0.680340), (0.128348, 0.680963)],
    }
    c_bloch = bloch.gap_convergence(edges, 0.292095, 0.513074, phase_edges=by_res[30], phase_edges_by_res=by_res)
    c_pure = edge_projection.evaluate_gap_convergence(
        edges, 0.292095, 0.513074, phase_edges=by_res[30], phase_edges_by_res=by_res
    )
    assert c_bloch["mode"] == "three-resolution-phase-averaged"
    assert c_pure["mode"] == "three-resolution-phase-averaged"
    assert c_bloch["passed"] is True
    assert c_bloch["upper_edge"]["branch"] == "order-fit"
    assert c_bloch["safe_interval"][1] < 0.679437
    for i in (0, 1):
        assert abs(c_bloch["safe_interval"][i] - c_pure["safe_interval"][i]) < 1e-13


def test_abstain_on_count_crossed_phase_or_finer_mesh():
    """A None entry from a count-crossed phase/edge solve forces abstention on that side."""
    edges = {20: (0.20, 0.60), 30: (0.19, 0.59), 40: (0.185, None)}
    by_res = {
        20: [(0.20, 0.60), (0.201, 0.601), (0.199, 0.599)],
        30: [(0.19, 0.59), (0.191, 0.591), (0.189, 0.589)],
        40: [(0.185, None), (0.186, 0.586), (0.184, 0.584)],
    }
    c_bloch = bloch.gap_convergence(edges, 0.25, 0.50, phase_edges=by_res[30], phase_edges_by_res=by_res)
    c_pure = edge_projection.evaluate_gap_convergence(
        edges, 0.25, 0.50, phase_edges=by_res[30], phase_edges_by_res=by_res
    )
    assert c_bloch["passed"] is False
    assert c_bloch["safe_interval"][0] is not None
    assert c_bloch["safe_interval"][1] is None
    assert c_bloch["upper_edge"]["count_crossed"] is True
    assert c_bloch["upper_edge"]["branch"] == "abstain_count_crossed"
    assert c_pure["safe_interval"][1] is None
    assert c_pure["upper_edge"]["branch"] == "abstain_count_crossed"


def test_abstain_on_phase_spread_growth_veto():
    """Sharp finest-mesh phase-spread growth (P3 > 3 * P2 and P3 > |d23|) forces abstention."""
    edges = {20: (0.35, 0.67), 30: (0.34, 0.656), 40: (0.338, 0.698)}
    by_res = {
        20: [(0.348, 0.672), (0.360, 0.685), (0.349, 0.670)],
        30: [(0.338, 0.650), (0.341, 0.659), (0.341, 0.660)],
        40: [(0.335, 0.698), (0.340, 0.653), (0.341, 0.658)],  # P3=0.045 > 3*0.0105
    }
    c_bloch = bloch.gap_convergence(edges, 0.40, 0.55, phase_edges=by_res[30], phase_edges_by_res=by_res)
    c_pure = edge_projection.evaluate_gap_convergence(
        edges, 0.40, 0.55, phase_edges=by_res[30], phase_edges_by_res=by_res
    )
    assert c_bloch["passed"] is False
    assert c_bloch["safe_interval"][1] is None
    assert c_bloch["upper_edge"]["phase_growth_veto"] is True
    assert c_pure["safe_interval"][1] is None
    assert c_pure["upper_edge"]["phase_growth_veto"] is True


def test_abstain_on_monotone_drift_toward_claim_without_order():
    """Accelerating/sub-0.25 monotone drift toward claim always abstains even within phase noise."""
    edges = {20: (0.20, 0.616), 30: (0.19, 0.613), 40: (0.185, 0.610)}
    by_res = {
        20: [(0.20, 0.616), (0.201, 0.617), (0.199, 0.615)],
        30: [(0.19, 0.613), (0.191, 0.615), (0.189, 0.611)],
        40: [(0.185, 0.610), (0.186, 0.612), (0.184, 0.608)],  # d23/d12 = 1.0 > r(0.25)
    }
    c_bloch = bloch.gap_convergence(edges, 0.25, 0.50, phase_edges=by_res[30], phase_edges_by_res=by_res)
    c_pure = edge_projection.evaluate_gap_convergence(
        edges, 0.25, 0.50, phase_edges=by_res[30], phase_edges_by_res=by_res
    )
    assert c_bloch["safe_interval"][1] is None
    assert c_bloch["upper_edge"]["branch"] == "abstain_toward_no_order"
    assert c_pure["safe_interval"][1] is None
    assert c_pure["upper_edge"]["branch"] == "abstain_toward_no_order"


def test_span13_floor_prevents_phase_cancelled_d23_collapse():
    """When p > P_MAX because d23 is tiny relative to d12, e_fit equals the two-step span
    remainder |d13| * r13(P_MAX) rather than the collapsed |d23| * r23(P_MAX)."""
    ns = [20, 30, 40]
    f = [0.6410, 0.6363, 0.6361]  # d12 = -0.0047, d23 = -0.0002 -> p > 2
    ph = [0.6363, 0.6372, 0.6370]
    safe, info = bloch._edge_guard(ns, f, ph, safety=2.0, side="hi")
    assert info["branch"] == "order-fit"
    assert info["p"] > bloch.P_MAX
    h1, h3 = 1 / 20, 1 / 40
    expected_e13 = abs(f[2] - f[0]) * (h3**2 / (h1**2 - h3**2))
    assert math.isclose(info["fit_remaining"], expected_e13, rel_tol=1e-12)
    assert safe < f[2] - expected_e13 - 2.0 * (expected_e13 + info["phase_spread"]) + 1e-15


def test_diagnostics_preserved_when_feature_fails():
    """Feature failure suppresses public safe_interval and verdict while keeping raw diagnostics."""
    spec = {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.65, "w": 0.065}}  # 2.6 vox at n=40
    by_res = {
        20: [(0.11, 0.63), (0.111, 0.631), (0.109, 0.629)],
        30: [(0.105, 0.625), (0.106, 0.626), (0.104, 0.624)],
        40: [(0.103, 0.623), (0.1035, 0.6235), (0.1025, 0.6225)],
    }
    edges = {n: by_res[n][0] for n in (20, 30, 40)}
    conv = bloch.gap_convergence(edges, 0.20, 0.50, phase_edges=by_res[30], phase_edges_by_res=by_res)
    rep = {
        "claim": {"f_lo": 0.20, "f_hi": 0.50, "below_band": 6},
        "resolutions": {"20": {"passed": True, "n_failures": 0}, "30": {"passed": True, "n_failures": 0}},
        "density_spread": 0.001,
        "convergence": conv,
        "passed": conv["passed"],
    }
    proj = edge_projection.apply_bloch_projection(rep, spec=spec, inplace=False)
    assert proj["passed"] is False
    assert proj["verdict"]["verdict"] == "undetermined"
    assert proj["edge_status"] == "unresolved"
    assert proj["convergence"]["safe_interval"] == [None, None]
    assert proj["convergence"]["phase_edges_by_res"] is not None
    assert proj["convergence"]["edges"] is not None
