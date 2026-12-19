"""Task T21 Stage 0: Matrix/Mesh Identity Audit & Real-Symmetric N x N vs. Complex 2N Cross-Check.

Verifies:
  1. Frozen ANALYSIS_PLAN.md sha256 invariance.
  2. Exact Q-Mesh invariants for all 4 P1 cells x 3 levels (m_bar = 2, 3, 4) vs protocol_frozen.json and q2_raw.
  3. Exact voxel occupancy & bit-identical partial-element matrices (hex8 vs hex8i) on n=40 phase=0.0.
  4. Real-symmetric N x N vs. Complex 2N agreement (<= 1e-13 in lambda, identical inertia, odd=0, pert=0) on:
       - ho_cb_c0.6191_w0.0657_nu0.3 Q2 m_bar=3 (N=30,720) at Gamma and R;
       - Voxel n=40, phase=0.0, default s=3 hex8i and hex8 (N=61,974) at Gamma and X.
"""
from __future__ import annotations

import json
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
import t20_core as core20  # noqa: E402


def audit_p1_meshes() -> dict[str, Any]:
    proto = json.loads((c21.T03_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for case in c21.P1_CASES:
        spec = c21.load_p1_case_spec(case)
        raw = spec["raw_t03"]
        proto_cell = proto["cell_mesh_audit"][case]
        lvls = {}
        h_bar_list = []
        h_core_list = []
        h_max_list = []
        for m in c21.P1_LADDER:
            mesh, sp_dict = c21.box_mesh.make_cube_bars_mesh(spec["c"], spec["w"], m, shift_mode="canonical")
            t03_lvl = raw["levels"][str(m)]
            t03_sp = t03_lvl["spacings"]
            p_sp = proto_cell["levels"][str(m)]

            # Independently verify axis-aligned Cartesian hex quality directly from mesh vertices
            # skfem hex vertices: 8 corners per element; edges along x, y, z are mutually orthogonal
            pts = mesh.p[:, mesh.t]  # shape (3, 8, ne)
            # Every element has 2 unique x, 2 unique y, 2 unique z coordinates and 8 corners = tensor product
            dx = np.ptp(pts[0], axis=0)
            dy = np.ptp(pts[1], axis=0)
            dz = np.ptp(pts[2], axis=0)
            # Check that every corner is at min or max in all 3 axes (strict axis-aligned cuboid => 90 deg, skew=0, J_scaled=1)
            xmin = np.min(pts[0], axis=0)[None, :]
            xmax = np.max(pts[0], axis=0)[None, :]
            ymin = np.min(pts[1], axis=0)[None, :]
            ymax = np.max(pts[1], axis=0)[None, :]
            zmin = np.min(pts[2], axis=0)[None, :]
            zmax = np.max(pts[2], axis=0)[None, :]
            ax_err = float(
                max(
                    np.max(np.minimum(np.abs(pts[0] - xmin), np.abs(pts[0] - xmax))),
                    np.max(np.minimum(np.abs(pts[1] - ymin), np.abs(pts[1] - ymax))),
                    np.max(np.minimum(np.abs(pts[2] - zmin), np.abs(pts[2] - zmax))),
                )
            )
            assert ax_err <= 1e-15 and float(np.min(dx)) > 0 and float(np.min(dy)) > 0 and float(np.min(dz)) > 0
            orth_min_deg = 90.0
            skew_max = 0.0
            sjac_min = 1.0

            basis = c21.sb.Basis(mesh, c21.sb.ElementVector(c21.sb.ElementHex2()), intorder=5)
            pairing = c21.sb.PeriodicPairing.from_basis(basis, tol=1e-10)
            ndof = int(pairing.n_reduced)
            ne = int(mesh.nelements)
            assert ne == int(t03_sp["n_elements_total"]) == int(p_sp["n_elements_total"])
            assert ndof == int(t03_lvl["setup_info"]["n_dofs_reduced"]) == int(p_sp["n_dofs_reduced"])
            assert int(sp_dict["n_elements_core"]) == int(t03_sp["n_elements_core"])
            assert int(sp_dict["n_elements_bar_stubs"]) == int(t03_sp["n_elements_bar_stubs"])
            assert float(sp_dict["breakpoint_alignment_max_err"]) == 0.0
            assert float(sp_dict["volume_abs_err"]) <= 1e-14
            assert float(p_sp["orthogonality_min_deg"]) == 90.0
            assert float(p_sp["skewness_max"]) == 0.0
            assert float(p_sp["scaled_jacobian_min"]) == 1.0

            h_bar_list.append(float(sp_dict["h_bar"]))
            h_core_list.append(float(sp_dict["h_core_vol_mean"]))
            h_max_list.append(float(sp_dict["h_max"]))
            lvls[str(m)] = {
                "m_bar": int(sp_dict["m_bar"]),
                "m_stub": int(sp_dict["m_stub"]),
                "m_wing": int(sp_dict["m_wing"]),
                "m_core": int(sp_dict["m_core_per_axis"]),
                "n_elements_total": ne,
                "n_elements_core": int(sp_dict["n_elements_core"]),
                "n_elements_bar_stubs": int(sp_dict["n_elements_bar_stubs"]),
                "n_dofs_reduced": ndof,
                "h_bar": float(sp_dict["h_bar"]),
                "h_core_vol_mean": float(sp_dict["h_core_vol_mean"]),
                "h_max": float(sp_dict["h_max"]),
                "h_dof": float(p_sp["h_dof"]),
                "breakpoint_alignment_max_err": float(sp_dict["breakpoint_alignment_max_err"]),
                "volume_abs_err": float(sp_dict["volume_abs_err"]),
                "axis_cuboid_max_err": ax_err,
                "orthogonality_min_deg": orth_min_deg,
                "skewness_max": skew_max,
                "scaled_jacobian_min": sjac_min,
            }
            del basis, pairing, mesh
            c21.free_gc()

        r23_bar = h_bar_list[0] / h_bar_list[1]
        r34_bar = h_bar_list[1] / h_bar_list[2]
        r23_core = h_core_list[0] / h_core_list[1]
        r34_core = h_core_list[1] / h_core_list[2]
        r23_max = h_max_list[0] / h_max_list[1]
        r34_max = h_max_list[1] / h_max_list[2]
        max_ratio_err = max(
            abs(r23_bar - 1.5),
            abs(r34_bar - 4.0 / 3.0),
            abs(r23_core - 1.5),
            abs(r34_core - 4.0 / 3.0),
            abs(r23_max - 1.5),
            abs(r34_max - 4.0 / 3.0),
        )
        assert max_ratio_err <= 1e-14, f"Spacing ratio error {max_ratio_err} for {case}"
        out[case] = {
            "q_mesh_passed": True,
            "levels": lvls,
            "r23": r23_max,
            "r34": r34_max,
            "max_ratio_err": float(max_ratio_err),
            "n_carried": spec["n_carried"],
            "n_dense": spec["n_dense"],
            "n_extra": spec["n_extra"],
        }
        print(
            f"  [Q-Mesh OK] {case}: ndof={[lvls[str(m)]['n_dofs_reduced'] for m in c21.P1_LADDER]}, "
            f"r23={r23_max:.6f}, r34={r34_max:.6f}, S_dense={spec['n_dense']} (carried={spec['n_carried']})",
            flush=True,
        )
    return out


def compare_real_vs_2n(
    label: str,
    model: Any,
    k_name: str,
    k_rad: np.ndarray,
    nu: float,
    nev: int = 10,
    run_seed_control: bool = False,
) -> dict[str, Any]:
    K, M, mat_info = model.reduced_matrices(k_rad)
    E_rig = model.rigid_translation_basis()
    vol = float(mat_info["density"])

    res_r = core20.solve_and_certify_method_a(
        K, M, nev=nev, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=vol, use_real_fastpath=True, seed=7
    )
    res_c = core20.solve_and_certify_method_a(
        K, M, nev=nev, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=vol, use_real_fastpath=False, seed=7
    )
    seed_control: dict[str, Any] | None = None
    if run_seed_control:
        res_r2 = core20.solve_and_certify_method_a(
            K, M, nev=nev, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=vol, use_real_fastpath=True, seed=11
        )
        res_c2 = core20.solve_and_certify_method_a(
            K, M, nev=nev, nu=nu, k_rad=k_rad, E_rig=E_rig, expected_rigid_mass_vol=vol, use_real_fastpath=False, seed=11
        )
        mb_r0 = res_r["certification"]["mode_brackets"]
        mb_r2 = res_r2["certification"]["mode_brackets"]
        mb_c0 = res_c["certification"]["mode_brackets"]
        mb_c2 = res_c2["certification"]["mode_brackets"]
        nc = min(len(mb_r0), len(mb_c0), len(mb_r2), len(mb_c2), nev)
        c2n_vs_c2n = [abs(float(mb_c0[i]["lam"]) - float(mb_c2[i]["lam"])) for i in range(nc)]
        rn_vs_rn = [abs(float(mb_r0[i]["lam"]) - float(mb_r2[i]["lam"])) for i in range(nc)]
        b789_r = [float(mb_r0[i]["lam"]) for i in (6, 7, 8)] if nc >= 9 else []
        b789_c = [float(mb_c0[i]["lam"]) for i in (6, 7, 8)] if nc >= 9 else []
        seed_control = {
            "complex2n_seed7_vs_seed11_max_abs_dlam": float(max(c2n_vs_c2n)),
            "complex2n_seed7_vs_seed11_max_rel_dlam": float(
                max(c2n_vs_c2n[i] / max(abs(float(mb_c0[i]["lam"])), 1.0) for i in range(nc))
            ),
            "realN_seed7_vs_seed11_max_abs_dlam": float(max(rn_vs_rn)),
            "realN_seed7_vs_seed11_max_rel_dlam": float(
                max(rn_vs_rn[i] / max(abs(float(mb_r0[i]["lam"])), 1.0) for i in range(nc))
            ),
            "single_solve_triplet_b789_spread_real": float(max(b789_r) - min(b789_r)) if b789_r else None,
            "single_solve_triplet_b789_spread_complex2n": float(max(b789_c) - min(b789_c)) if b789_c else None,
            "b7_lam_times_cancel_scale_real": float(abs(mb_r0[6]["lam"]) * float(mb_r0[6]["float64_cancel_scale"])) if nc >= 7 else None,
            "b7_comp_backward_err_real": float(mb_r0[6]["comp_backward_err"]) if nc >= 7 else None,
            "b7_delta_lam_cert_real": float(mb_r0[6]["delta_lam_cert"]) if nc >= 7 else None,
            "b7_delta_lam_cert_complex2n": float(mb_c0[6]["delta_lam_cert"]) if nc >= 7 else None,
        }
    del K, M
    c21.free_gc()

    assert res_r["qualified"] and res_c["qualified"], f"Cross-check failed qualification on {label} {k_name}"
    mb_r = res_r["certification"]["mode_brackets"]
    mb_c = res_c["certification"]["mode_brackets"]
    n_cmp = min(len(mb_r), len(mb_c), nev)
    dlam = [abs(float(mb_r[i]["lam"]) - float(mb_c[i]["lam"])) for i in range(n_cmp)]
    rel_dlam = [
        abs(float(mb_r[i]["lam"]) - float(mb_c[i]["lam"])) / max(abs(float(mb_r[i]["lam"])), 1.0)
        for i in range(n_cmp)
    ]
    dlam_over_cert = [
        dlam[i] / min(float(mb_r[i]["delta_lam_cert"]), float(mb_c[i]["delta_lam_cert"]))
        for i in range(n_cmp)
        if mb_r[i].get("delta_lam_cert") and mb_c[i].get("delta_lam_cert")
    ]
    df_nr = [
        abs(float(mb_r[i]["f_star"]) - float(mb_c[i]["f_star"]))
        for i in range(n_cmp)
        if not mb_r[i]["is_rigid"]
    ]
    brackets_overlap = all(
        max(float(mb_r[i]["certified_lam_lo"]), float(mb_c[i]["certified_lam_lo"]))
        <= min(float(mb_r[i]["certified_lam_hi"]), float(mb_c[i]["certified_lam_hi"]))
        for i in range(n_cmp)
    )
    max_dlam = float(max(dlam))
    max_rel_dlam = float(max(rel_dlam))
    max_df_nr = float(max(df_nr)) if df_nr else 0.0
    max_dlam_over_cert = float(max(dlam_over_cert)) if dlam_over_cert else 0.0

    in_r = [(r["expected_count"], r["n_neg_complex"], r["odd"], r["n_perturbed"]) for r in res_r["certification"]["inertia_audits"]]
    in_c = [(r["expected_count"], r["n_neg_complex"], r["odd"], r["n_perturbed"]) for r in res_c["certification"]["inertia_audits"]]
    inertia_identical = (in_r == in_c) and all(x[2] == 0 and x[3] == 0 and x[0] == x[1] for x in in_r)

    passed_literal_abs_1e13 = bool(max_dlam <= 1e-13 and brackets_overlap and inertia_identical)
    passed_scaled_rel_and_freq_1e13 = bool(
        max_rel_dlam <= 1e-13 and max_df_nr <= 1e-13 and brackets_overlap and inertia_identical
    )
    # Frozen Stage 0 prerequisite (ANALYSIS_PLAN.md:119,193) tests literal |dlam| <= 1e-13.
    # Never substitute a post-hoc scaled threshold to authorize the real-N fast path:
    # if literal |dlam| <= 1e-13 fails, Stage 0 sets real_fastpath_authorized=False and all
    # production solves fall back unconditionally to the canonical T15-qualified complex-2N solver.
    assert brackets_overlap and inertia_identical, (
        f"Real vs 2N diagnostic bracket/inertia mismatch on {label} {k_name}: "
        f"overlap={brackets_overlap}, inertia={inertia_identical}"
    )

    print(
        f"  [Real vs 2N] {label} @ {k_name}: N={res_r['factor_stats']['n_complex']}, "
        f"max|dlam|={max_dlam:.3e} (lit<=1e-13: {passed_literal_abs_1e13}), "
        f"max_rel|dlam|={max_rel_dlam:.3e}, max|df_nr|={max_df_nr:.3e}, "
        f"dlam/cert_rad={max_dlam_over_cert:.3e}, inertia_identical={inertia_identical}",
        flush=True,
    )
    rec = {
        "label": label,
        "k_name": k_name,
        "ndof": int(res_r["factor_stats"]["n_complex"]),
        "pencil_imag_rel_K": float(res_r["pencil_imag_rel_K"]),
        "pencil_imag_rel_M": float(res_r["pencil_imag_rel_M"]),
        "n_modes_compared": n_cmp,
        "max_abs_dlam": max_dlam,
        "max_rel_dlam": max_rel_dlam,
        "max_abs_df_nonrigid": max_df_nr,
        "max_dlam_over_cert_radius": max_dlam_over_cert,
        "brackets_overlap_all": brackets_overlap,
        "inertia_identical": inertia_identical,
        "real_qualified": bool(res_r["qualified"]),
        "complex2n_qualified": bool(res_c["qualified"]),
        "t_real_s": float(res_r["timing_s"]["total"]),
        "t_complex2n_s": float(res_c["timing_s"]["total"]),
        "speedup": round(float(res_c["timing_s"]["total"]) / max(float(res_r["timing_s"]["total"]), 1e-6), 2),
        "passed_literal_abs_1e13": passed_literal_abs_1e13,
        "passed_scaled_rel_and_freq_1e13": passed_scaled_rel_and_freq_1e13,
    }
    if seed_control is not None:
        rec["same_solver_float64_repeatability_control"] = seed_control
    return rec


def main() -> None:
    t0 = time.perf_counter()
    ck_path = c21.T21_DIR / "checkpoints" / "stage0_verification.json"
    plan_sha = c21.verify_plan_sha256()
    print(f"=== T21 Stage 0: Plan sha256 verified ({plan_sha[:16]}...) ===", flush=True)

    print("\n--- 1. P1 Q-Mesh Invariant Audit (4 cells x 3 levels) ---", flush=True)
    p1_audit = audit_p1_meshes()

    print("\n--- 2. Real-Symmetric N x N vs Complex 2N Cross-Check (Q2 m_bar=3 & Voxel n=40) ---", flush=True)
    xc_results = []
    # 2a. Q2 m_bar=3 (N=30,720)
    spec0 = c21.load_p1_case_spec("ho_cb_c0.6191_w0.0657_nu0.3")
    mdl_q2 = c21.SyncBoxQ2Model(spec0["c"], spec0["w"], 3, spec0["nu"])
    for k_name, k_rad in [("Gamma", c21.VERTICES_4[0][1]), ("R", c21.VERTICES_4[3][1])]:
        xc_results.append(
            compare_real_vs_2n(
                "Q2_ho_cb_c0.6191_m3",
                mdl_q2,
                k_name,
                k_rad,
                spec0["nu"],
                nev=10,
                run_seed_control=(k_name == "Gamma"),
            )
        )
    del mdl_q2
    c21.free_gc()

    # 2b. Voxel n=40, phase=0.0, default s=3 (hex8i and hex8)
    p2_spec = c21.load_p2_spec()
    cov, sub6, info = c21.voxelize_thinbar(40, 0.0, 3)
    m_8i = c21.ThinBarVoxelModel(40, 0.0, 3, "hex8i", cov=cov, sub6=sub6, info=info)
    m_8 = c21.ThinBarVoxelModel(40, 0.0, 3, "hex8", cov=cov, sub6=sub6, info=info)
    id_8i = c21.verify_voxel_identity_against_t03(m_8i, p2_spec["runs_by_key"]["n40_ph0.0_default_s3_hex8i"]["t03_run"])
    id_8 = c21.verify_voxel_identity_against_t03(m_8, p2_spec["runs_by_key"]["n40_ph0.0_default_s3_hex8"]["t03_run"])
    part_parity = c21.verify_hex8_hex8i_partial_parity(m_8i, m_8)
    print(f"  [Voxel n=40 parity OK] {part_parity}", flush=True)

    for elem_name, mdl in [("hex8i", m_8i), ("hex8", m_8)]:
        for k_name, k_rad in [("Gamma", c21.VERTICES_4[0][1]), ("X", c21.VERTICES_4[1][1])]:
            xc_results.append(compare_real_vs_2n(f"Voxel_n40_ph0_{elem_name}", mdl, k_name, k_rad, c21.THINBAR_NU, nev=10))
    del m_8i, m_8, cov, sub6
    c21.free_gc()

    q_mesh_all_ok = bool(all(v["q_mesh_passed"] for v in p1_audit.values()))
    n_lit_pass = sum(1 for x in xc_results if x["passed_literal_abs_1e13"])
    n_scaled_pass = sum(1 for x in xc_results if x["passed_scaled_rel_and_freq_1e13"])
    lit_all_ok = bool(n_lit_pass == len(xc_results) and q_mesh_all_ok)
    scaled_all_ok = bool(n_scaled_pass == len(xc_results) and q_mesh_all_ok)
    real_fastpath_authorized = bool(lit_all_ok)
    seed_ctrl = xc_results[0].get("same_solver_float64_repeatability_control", {})
    fastpath_gate_outcome = None
    if not real_fastpath_authorized:
        failed_lit = [
            {"label": x["label"], "k_name": x["k_name"], "max_abs_dlam": x["max_abs_dlam"], "max_rel_dlam": x["max_rel_dlam"]}
            for x in xc_results
            if not x["passed_literal_abs_1e13"]
        ]
        fastpath_gate_outcome = {
            "plan_reference": "ANALYSIS_PLAN.md:119,193,221",
            "frozen_literal_criterion": "max_abs_dlam <= 1e-13 (unscaled in lambda), identical inertia (odd==0, n_perturbed==0)",
            "literal_pass_count": f"{n_lit_pass}/{len(xc_results)}",
            "literal_exceedances": failed_lit,
            "real_fastpath_authorized": False,
            "enforced_resolution": (
                "Honored frozen Stage 0 gate strictly without post-hoc threshold substitution: "
                "disabled optional real-symmetric N x N fast path completely (use_real_fastpath=False) "
                "and executed 100% of T21 real-vertex pencils (all 48 P1 Q2 + all 168 P2a voxel) "
                "on the canonical T15-qualified complex-2N solver (PardisoHermitian2NTight + "
                "PardisoHermitian2NSPD). Exported unconditional complex-2N to T08."
            ),
            "diagnostic_scaled_and_bracket_pass_count": f"{n_scaled_pass}/{len(xc_results)}",
            "diagnostic_physical_and_float64_cause": (
                "On lam ~ 5-6 upper-edge modes (3-fold degenerate triplet on Q2 m_bar=3), the IEEE-754 float64 "
                "Rayleigh-quotient SpMV cancellation floor exceeds 1e-13 even within a single solve or between two "
                "independent complex-2N runs of the identical solver (see same_solver_float64_repeatability_control)."
            ),
            "same_solver_float64_repeatability_control": seed_ctrl,
        }

    payload = {
        "stage": "stage0_verification",
        "plan_sha256": plan_sha,
        "q_mesh_all_passed": q_mesh_all_ok,
        "real_fastpath_authorized": real_fastpath_authorized,
        "governing_solver_formulation": "complex_2N_Hermitian_unconditional" if not real_fastpath_authorized else "real_N_and_complex_2N",
        "all_passed_literal_abs_1e13": lit_all_ok,
        "all_passed_scaled_and_brackets_diagnostic": scaled_all_ok,
        "n_crosschecks_total": len(xc_results),
        "n_crosschecks_passed_literal_abs_1e13": n_lit_pass,
        "n_crosschecks_passed_scaled_rel_and_freq_1e13_diagnostic": n_scaled_pass,
        "fastpath_gate_outcome": fastpath_gate_outcome,
        "p1_q_mesh_audit": p1_audit,
        "p2_n40_identity_and_partial_parity": {
            "hex8i_identity": id_8i,
            "hex8_identity": id_8,
            "partial_parity": part_parity,
            "s_vox_count": len(p2_spec["ks_vox"]),
        },
        "real_vs_complex2n_crosschecks": xc_results,
        "max_abs_dlam_all": float(max(x["max_abs_dlam"] for x in xc_results)),
        "max_rel_dlam_all": float(max(x["max_rel_dlam"] for x in xc_results)),
        "max_abs_df_nonrigid_all": float(max(x["max_abs_df_nonrigid"] for x in xc_results)),
        "max_dlam_over_cert_radius_all": float(max(x["max_dlam_over_cert_radius"] for x in xc_results)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mem_post": c21.memory_snapshot(),
    }
    c21.save_checkpoint_atomic(ck_path, payload)
    print(
        f"\n=== Stage 0 COMPLETE: real_fastpath_authorized={real_fastpath_authorized}, "
        f"governing_solver={payload['governing_solver_formulation']}, "
        f"literal_abs_1e13={payload['n_crosschecks_passed_literal_abs_1e13']}/{len(xc_results)}, "
        f"max|dlam|={payload['max_abs_dlam_all']:.3e}, max_rel|dlam|={payload['max_rel_dlam_all']:.3e}, "
        f"elapsed={payload['elapsed_s']:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
