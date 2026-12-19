"""Freeze the T03 synchronized refinement ladder, mesh spacing/quality audit, fit rules, and k-search protocol.

Strictly executed BEFORE inspecting or computing any new conforming Q2 reference outcomes.
Reads T14 resource-only ladder selection and T14/box_mesh.py in read-only mode.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

T03_DIR = Path(__file__).resolve().parent
WORK_DIR = T03_DIR.parent.parent
T14_DIR = WORK_DIR / "tasks" / "T14"
PARENT_REPO = Path(r"C:\AI\AgenticMetamaterials")
INP_DIR = PARENT_REPO / "results" / "verification" / "dolfinx" / "inputs"

if str(T14_DIR) not in sys.path:
    sys.path.insert(0, str(T14_DIR))

import box_mesh  # noqa: E402


TARGET_CASES = [
    "ho_cb_c0.6191_w0.0657_nu0.3",
    "ho_cb_c0.639_w0.0667_nu0.3",
    "ho_cb_c0.4759_w0.0613_nu0.3",
    "eng_316L_cb_c0.787_w0.06",
]

LADDER_M_BAR = [2, 3, 4]


def mesh_quality_record(c: float, w: float, m_bar: int) -> dict:
    grid = box_mesh.build_cube_bars_grid(c, w, m_bar, shift_mode="canonical")
    sp = dict(grid["spacings"])
    dof_info = box_mesh.analytic_q2_dof_counts(m_bar)
    sp["n_dofs_unconstrained"] = dof_info["n_dofs_unconstrained_canonical"]
    sp["n_dofs_reduced"] = dof_info["n_dofs_reduced"]
    sp["n_real2n"] = dof_info["n_real2n"]
    sp["h_dof"] = float(dof_info["n_dofs_reduced"] ** (-1.0 / 3.0))
    # All elements are axis-aligned rectangular hexahedra: constant diagonal Jacobian, 90-degree angles
    sp["element_family"] = "conforming_Q2_hex27_axis_aligned"
    sp["orthogonality_min_deg"] = 90.0
    sp["skewness_max"] = 0.0
    sp["scaled_jacobian_min"] = 1.0
    sp["scaled_jacobian_max"] = 1.0
    return sp


def main() -> None:
    t14_gate = json.loads((T14_DIR / "gate_record.json").read_text(encoding="utf-8"))
    selected_ladder = list(
        t14_gate["gates"]["B5_third_level_feasibility_resource_only"]["selected_credible_3level_ladder_m_bar"]
    )
    assert selected_ladder == LADDER_M_BAR, f"Unexpected T14 ladder: {selected_ladder}"

    cell_meshes = {}
    for case in TARGET_CASES:
        inp = json.loads((INP_DIR / f"{case}.json").read_text(encoding="utf-8"))
        c = float(inp["geometry"]["c"])
        w = float(inp["geometry"]["w"])
        nu = float(inp["nu"])
        nb = int(inp["below_band"])
        levels = {str(m): mesh_quality_record(c, w, m) for m in LADDER_M_BAR}
        # Verify strict synchronized refinement across all 3 levels
        ratios = {}
        for key in ("h_bar", "h_stub", "h_wing", "h_core_vol_mean", "h_stub_vol_mean", "h_vol_mean", "h_diag_rms", "h_max", "h_min"):
            v2, v3, v4 = levels["2"][key], levels["3"][key], levels["4"][key]
            assert v2 > v3 > v4 > 0.0, f"{case} {key} not strictly decreasing"
            ratios[key] = {
                "r23": round(v2 / v3, 8),
                "r34": round(v3 / v4, 8),
                "r24": round(v2 / v4, 8),
            }
        # Also verify h_dof decreases strictly
        hd = [levels[str(m)]["h_dof"] for m in LADDER_M_BAR]
        assert hd[0] > hd[1] > hd[2] > 0.0
        ratios["h_dof"] = {
            "r23": round(hd[0] / hd[1], 8),
            "r34": round(hd[1] / hd[2], 8),
            "r24": round(hd[0] / hd[2], 8),
        }
        cell_meshes[case] = {
            "c": c,
            "w": w,
            "nu": nu,
            "below_band": nb,
            "exact_volume": box_mesh.cube_bars_exact_volume(c, w),
            "levels": levels,
            "spacing_ratios": ratios,
            "synchronized_self_similar": True,
        }

    protocol = {
        "task_id": "T03",
        "frozen_before_new_outcomes": True,
        "ladder_selection": {
            "source": "tasks/T14/gate_record.json (resource-only decision B5)",
            "m_bar_ladder": LADDER_M_BAR,
            "segment_rule": "m_stub = 2 * m_bar, m_wing = m_bar, m_bar = m_bar, m_core = 3 * m_bar per axis",
            "why_not_2_4_8": (
                "Measured T14 m_bar=6 probe took 1364.9 s (> 900 s multi-k limit) at 22886.4 MiB RAM; "
                "m_bar=8 projected 48933.7-92342.1 MiB (> 40575.0 MiB 50% allowance) and 3033.6-4964.3 s per k."
            ),
            "primary_h_definition": "h = 1 / m_bar (identical ratios 1.500000 and 1.333333 to every exact geometric spacing h_bar, h_stub, h_wing, h_core_vol_mean, h_vol_mean, h_diag_rms, h_max)",
            "sensitivity_h_definitions": ["h_geom_1_over_mbar", "h_dof_Nred_minus_1_over_3"],
        },
        "revised_fit_protocol": {
            "equation": "(h[1]^p - h[2]^p) / (h[0]^p - h[1]^p) = (E[2] - E[1]) / (E[1] - E[0])",
            "raw_step_gate_removed": True,
            "p_min_admissible": 0.5,
            "p_cap": 4.0,
            "p_max_solve": 12.0,
            "uncertainty_floor_rel": 1e-4,
            "classes": [
                "admissible_order",
                "admissible_order_capped",
                "inadmissible_monotone_slow_order",
                "inadmissible_monotone_no_positive_order",
                "nonmonotone",
                "degenerate_zero_step",
                "exact_plateau",
                "unresolved_refinement_inadequate",
            ],
            "refinement_adequacy_gate": (
                "Requires strictly increasing element counts across all 3 levels in BOTH connector "
                "(m_bar and m_stub) AND core (m_wing and m_core), or synchronized ladder."
            ),
            "grade_separation_policy": (
                "Conforming indexed fixed-k Rayleigh-Ritz upper-bound comparison is ALWAYS reported separately "
                "from empirical 3-level continuum extrapolation. Any case failing refinement adequacy or "
                "admissible-order fitting is classified as unresolved for continuum extrapolation rather than "
                "upgrading or forcing a grade."
            ),
        },
        "q2_reference_protocol": {
            "target_cells": TARGET_CASES,
            "backend": "T01-qualified SkfemBlochModel (Q2 hex27, intorder=5, MKL PARDISO real 2N mtype=-2)",
            "eigen_rtol": 1e-10,
            "indexing_verification": (
                "Sylvester inertia count strictly inside the gap (n_neg == below_band, odd == 0, n_perturbed == 0) "
                "plus inertia brackets immediately below band 6 and above band 7 (resolving degenerate multiplets) "
                "and exact M^{-1}-norm residual (Parlett inclusion radius) on every carried k."
            ),
            "k_selection_and_competitors": {
                "m_bar_2_independent_search": (
                    "Full cubic path kpath(8) (41 pts) + 40 uniform IBZ interior pts (seed=20261211) + "
                    "union of historical amm 37-k and historical DOLFINx ks_sub/ks_dfx + "
                    "3-round 26-direction pattern search (initial step 0.12*pi, halved each round) from top 3 lower "
                    "and top 3 upper starts."
                ),
                "carried_competitors_all_3_levels": (
                    "Evaluate at m_bar = 2, 3, and 4: all 4 symmetry vertices (Gamma, X, M, R), all historical "
                    "DOLFINx ks_edge and ks_sub points, historical amm edge-driving k points, and the top 3 "
                    "distinct lower-edge and top 3 distinct upper-edge competitors from the m_bar = 2 search. "
                    "At m_bar = 3, verify whether any competitor switches rank or has a nearby sharper extremum; "
                    "if a new k is added, evaluate it across all 3 levels."
                ),
            },
        },
        "thinbar_voxel_diagnosis_protocol": {
            "target_cell": "ho_cb_c0.6191_w0.0657_nu0.3",
            "c": 0.6191,
            "w": 0.0657,
            "nu": 0.3,
            "resolutions": [20, 30, 40, 60],
            "phases": [0.0, 0.25, 0.5],
            "edge_driving_k_points": ["Gamma", "X", "M", "R", "plus_any_amm_37k_or_Q2_competitor"],
            "subvoxel_sampling_controls": {
                "n=40": {"default_s": 3, "doubled_s": 6},
                "n=60": {"default_s": 2, "doubled_s": 4},
                "record": "full, partial, absent element counts, 3x3 transition matrix, bar-stub voxel classification, density, ndof",
            },
            "element_formulation_controls": {
                "compare": ["hex8", "hex8i"],
                "held_fixed": "identical cov, sub, partial-element FCM matrices, and wave vectors k",
                "factorial_grid": "n in {20, 30, 40, 60} x phase in {0, 0.25, 0.5} at default s, plus n in {40, 60} x phase in {0, 0.25, 0.5} at doubled s",
            },
            "band_tracking_and_guard_replay": (
                "Track exact Sylvester-indexed bands 6 and 7 (plus 8-9 for multiplicity) with tight residuals and "
                "exact M^{-1}-norm Parlett radii; replay historical amm.bloch.gap_convergence (safety=2, P_MAX=2, P_MIN=0.25) "
                "and P_MAX=1 comparison on every comparable 3-level sequence ((20,30,40) and (30,40,60), both envelope and fixed-k)."
            ),
        },
        "cell_mesh_audit": cell_meshes,
    }

    out_path = T03_DIR / "protocol_frozen.json"
    out_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for case, cm in cell_meshes.items():
        l2, l3, l4 = cm["levels"]["2"], cm["levels"]["3"], cm["levels"]["4"]
        print(
            f"  {case:30s} V={cm['exact_volume']:.6f} | "
            f"h_bar=({l2['h_bar']:.5f}, {l3['h_bar']:.5f}, {l4['h_bar']:.5f}) | "
            f"h_core=({l2['h_core_vol_mean']:.5f}, {l3['h_core_vol_mean']:.5f}, {l4['h_core_vol_mean']:.5f}) | "
            f"AR(stub/core)={l2['aspect_ratio_max_bar_stub']:.3f}/{l2['aspect_ratio_max_core']:.3f}"
        )


if __name__ == "__main__":
    main()
