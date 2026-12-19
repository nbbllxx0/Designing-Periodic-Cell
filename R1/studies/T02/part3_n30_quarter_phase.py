"""Part 3 of T02: Matched Quarter-Phase Outside-Wedge Audit on cb_06875_n30 (n=30, phase 0.0 vs 0.25).

Follows ANALYSIS_PLAN.md Section 4 Part 3 and Section 6.2(4) with incremental checkpointing.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

from t02_core import (
    CKPT_DIR,
    FROZEN_CASES,
    T02_DIR,
    bloch,
    build_k_sets_part2,
    certify,
    compare_edges,
    compute_margins,
    compute_set_bracket,
    fast_edge_value,
    gamma_acoustic_check,
    geometry,
    get_peak_ram_mib,
    get_runtime_info,
    save_json_atomic,
    solve_band_eigenpair,
)

EPS_SCREEN = 1e-6


def wrap_k_over_pi(k_over_pi: np.ndarray) -> np.ndarray:
    """Wrap coordinates (in units of pi) strictly into (-1, 1], identifying -1 == +1."""
    v = np.mod(np.asarray(k_over_pi, float) + 1.0, 2.0) - 1.0
    # Snap values within 1e-12 of -1.0 to +1.0, and within 1e-12 of 0.0 to 0.0
    v = np.where(np.isclose(v, -1.0, atol=1e-12), 1.0, v)
    v = np.where(np.isclose(v, 1.0, atol=1e-12), 1.0, v)
    v = np.where(np.isclose(v, 0.0, atol=1e-12), 0.0, v)
    return v


def canonicalize_k_over_pi(k_over_pi: np.ndarray, subgroup: str = "D3d") -> tuple[tuple[float, float, float], np.ndarray, bool]:
    """Canonicalize k/pi in (-1, 1]^3 modulo verified subgroup ('D3d' = S3 x {+/-I}, or 'inv' = {+/-I}).

    Returns (round10_key, canonical_k_over_pi_fp64, is_in_Oh_wedge_orbit).
    An orbit is in the Oh cubic wedge iff it contains a representative with 1 >= kx >= ky >= kz >= 0.
    """
    v = wrap_k_over_pi(k_over_pi)
    perms = list(itertools.permutations((0, 1, 2))) if subgroup == "D3d" else [(0, 1, 2)]
    signs = (1.0, -1.0)
    reps = []
    for sgn in signs:
        vs = wrap_k_over_pi(sgn * v)
        for p in perms:
            reps.append(np.array([vs[p[0]], vs[p[1]], vs[p[2]]], float))

    # Check if any representative lies in the standard 1/48 cubic wedge: 1 >= x >= y >= z >= 0
    wedge_reps = [r for r in reps if (r[2] >= -1e-12 and r[1] >= r[2] - 1e-12 and r[0] >= r[1] - 1e-12 and r[0] <= 1.0 + 1e-12)]
    in_wedge = len(wedge_reps) > 0
    pool = wedge_reps if in_wedge else reps

    # Choose lexicographically largest rounded representative for deterministic canonical key
    best_r = max(pool, key=lambda r: tuple(np.round(r, 10).tolist()))
    best_r = np.where(np.isclose(best_r, 0.0, atol=1e-12), 0.0, best_r)
    key = tuple(round(float(x), 10) for x in best_r)
    return key, best_r, in_wedge


def check_discrete_mesh_symmetry(spec: dict, n: int, phase: float) -> dict:
    """Verify Oh (48 ops) and S3 (6 ops) invariance on cov (n,n,n) and sub6 (n,s,n,s,n,s)."""
    cov, sub6, info = geometry.design_cell(spec, n, phase=phase)
    s3_max_cov = 0.0
    s3_max_sub = 0.0
    oh_max_cov = 0.0
    oh_max_sub = 0.0
    mirror_direct = {}
    mirror_best_roll = {}

    for perm in itertools.permutations((0, 1, 2)):
        c_p = np.transpose(cov, perm)
        sub_perm = (2 * perm[0], 2 * perm[0] + 1, 2 * perm[1], 2 * perm[1] + 1, 2 * perm[2], 2 * perm[2] + 1)
        s_p = np.transpose(sub6, sub_perm)
        d_c = float(np.max(np.abs(c_p - cov)))
        d_s = float(np.max(np.abs(s_p - sub6)))
        s3_max_cov = max(s3_max_cov, d_c)
        s3_max_sub = max(s3_max_sub, d_s)

        for flips in itertools.product((False, True), repeat=3):
            cf = c_p
            sf = s_p
            for d, fl in enumerate(flips):
                if fl:
                    cf = np.flip(cf, axis=d)
                    sf = np.flip(sf, axis=(2 * d, 2 * d + 1))
            oh_max_cov = max(oh_max_cov, float(np.max(np.abs(cf - cov))))
            oh_max_sub = max(oh_max_sub, float(np.max(np.abs(sf - sub6))))

    # Explicit single-axis mirror check (direct and best periodic integer-voxel roll)
    for d, axname in ((0, "x"), (1, "y"), (2, "z")):
        cf = np.flip(cov, axis=d)
        sf = np.flip(sub6, axis=(2 * d, 2 * d + 1))
        mirror_direct[axname] = {
            "cov_max_diff": float(np.max(np.abs(cf - cov))),
            "sub6_max_diff": float(np.max(np.abs(sf - sub6))),
        }
        best_c = min(float(np.max(np.abs(np.roll(cf, sh, axis=d) - cov))) for sh in range(n))
        best_s = min(float(np.max(np.abs(np.roll(sf, sh, axis=2 * d) - sub6))) for sh in range(n))
        mirror_best_roll[axname] = {"cov_min_roll_diff": best_c, "sub6_min_roll_diff": best_s}

    return {
        "phase": phase,
        "density": float(info["density"]),
        "s3_max_diff_cov": s3_max_cov,
        "s3_max_diff_sub6": s3_max_sub,
        "s3_invariant_1e14": bool(s3_max_cov <= 1e-14 and s3_max_sub <= 1e-14),
        "oh_max_diff_cov": oh_max_cov,
        "oh_max_diff_sub6": oh_max_sub,
        "oh_invariant_1e14": bool(oh_max_cov <= 1e-14 and oh_max_sub <= 1e-14),
        "single_axis_mirrors_direct": mirror_direct,
        "single_axis_mirrors_best_integer_roll": mirror_best_roll,
    }


def run_symmetry_verification_gate() -> dict:
    """Part 3.1: Discrete mesh symmetry + direct Bloch spectrum check at k_sym = pi*(0.75, 0.50, 0.25)."""
    ckpt = CKPT_DIR / "part3_symmetry_gate.json"
    if ckpt.exists():
        print(f"[Part3] Loading completed symmetry gate checkpoint: {ckpt}", flush=True)
        return json.loads(ckpt.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    cfg = FROZEN_CASES["cb_06875_n30"]
    spec = cfg["spec"]
    nu = float(cfg["nu"])
    n = int(cfg["n"])
    below_band = int(cfg["below_band"])
    f_lo_A, f_hi_A = [float(x) for x in cfg["claim_A"]]

    print("\n=== [Part3.1] Pre-Scan Symmetry Verification Gate (n=30) ===", flush=True)
    mesh_sym = {
        "phase_0.0": check_discrete_mesh_symmetry(spec, n, 0.0),
        "phase_0.25": check_discrete_mesh_symmetry(spec, n, 0.25),
    }
    print("  Discrete mesh symmetry:", json.dumps({
        k: {"S3_inv": v["s3_invariant_1e14"], "Oh_inv": v["oh_invariant_1e14"],
            "mirror_x_roll_sub6": v["single_axis_mirrors_best_integer_roll"]["x"]["sub6_min_roll_diff"]}
        for k, v in mesh_sym.items()
    }), flush=True)

    k_base = np.array([0.75, 0.50, 0.25], float)
    s3_ks = {f"perm_{p}": np.array([k_base[p[0]], k_base[p[1]], k_base[p[2]]], float)
             for p in itertools.permutations((0, 1, 2))}
    inv_k = -k_base
    mirror_ks = {
        "mirror_x": np.array([-0.75, 0.50, 0.25], float),
        "mirror_y": np.array([0.75, -0.50, 0.25], float),
        "mirror_z": np.array([0.75, 0.50, -0.25], float),
    }

    bloch_sym = {}
    for phase in (0.0, 0.25):
        pkey = f"phase_{phase}"
        mesh, info = certify._mesh(spec, n, nu, phase=phase)
        ic = bloch.InertiaCounter(mesh)
        try:
            g_chk = gamma_acoustic_check(ic)
            # Evaluate base, 5 other S3 perms, -k, and 3 single-sign-flip mirrors
            evals = {}
            all_pts = dict(s3_ks)
            all_pts["inversion"] = inv_k
            all_pts.update(mirror_ks)
            for label, kop in all_pts.items():
                kvec = math.pi * kop
                ep6 = solve_band_eigenpair(ic, kvec, below_band, "below", f_lo_A, tol=1e-10, bracket_rel_halfwidth=1e-7)
                ep7 = solve_band_eigenpair(ic, kvec, below_band, "above", f_hi_A, tol=1e-10, bracket_rel_halfwidth=1e-7)
                evals[label] = {
                    "k_over_pi": kop.tolist(),
                    "f6": ep6["f_val"],
                    "f7": ep7["f_val"],
                    "u_f6": ep6["u_solver_point"],
                    "u_f7": ep7["u_solver_point"],
                    "odd": ep6["bracket"]["odd_total"] + ep7["bracket"]["odd_total"],
                    "perturbed": ep6["bracket"]["perturbed_total"] + ep7["bracket"]["perturbed_total"],
                }
        finally:
            ic.free()

        base6 = evals["perm_(0, 1, 2)"]["f6"]
        base7 = evals["perm_(0, 1, 2)"]["f7"]
        s3_rel_max_6 = max(abs(evals[lbl]["f6"] - base6) / base6 for lbl in s3_ks)
        s3_rel_max_7 = max(abs(evals[lbl]["f7"] - base7) / base7 for lbl in s3_ks)
        inv_rel_6 = abs(evals["inversion"]["f6"] - base6) / base6
        inv_rel_7 = abs(evals["inversion"]["f7"] - base7) / base7
        mirror_diffs = {
            lbl: {
                "abs_df6": evals[lbl]["f6"] - base6,
                "rel_df6": abs(evals[lbl]["f6"] - base6) / base6,
                "abs_df7": evals[lbl]["f7"] - base7,
                "rel_df7": abs(evals[lbl]["f7"] - base7) / base7,
            }
            for lbl in mirror_ks
        }
        s3_ok = bool(max(s3_rel_max_6, s3_rel_max_7) <= 1e-7)
        inv_ok = bool(max(inv_rel_6, inv_rel_7) <= 1e-7)
        bloch_sym[pkey] = {
            "phase": phase,
            "ndof": int(mesh.ndof),
            "ne": int(mesh.ne),
            "density": float(info["density"]),
            "gamma_check": g_chk,
            "base_f6": base6,
            "base_f7": base7,
            "s3_max_rel_diff_b6": s3_rel_max_6,
            "s3_max_rel_diff_b7": s3_rel_max_7,
            "s3_pass_1e7": s3_ok,
            "inv_rel_diff_b6": inv_rel_6,
            "inv_rel_diff_b7": inv_rel_7,
            "inv_pass_1e7": inv_ok,
            "d3d_pass_1e7": bool(s3_ok and inv_ok),
            "mirror_diffs": mirror_diffs,
            "mirror_max_rel_diff_b6": max(v["rel_df6"] for v in mirror_diffs.values()),
            "mirror_max_rel_diff_b7": max(v["rel_df7"] for v in mirror_diffs.values()),
            "evaluations": evals,
        }
        print(f"  Bloch {pkey}: S3 max rel=({s3_rel_max_6:.2e}, {s3_rel_max_7:.2e}), "
              f"-I rel=({inv_rel_6:.2e}, {inv_rel_7:.2e}), "
              f"mirror max rel=({bloch_sym[pkey]['mirror_max_rel_diff_b6']:.2e}, {bloch_sym[pkey]['mirror_max_rel_diff_b7']:.2e})",
              flush=True)

    d3d_verified = bool(bloch_sym["phase_0.0"]["d3d_pass_1e7"] and bloch_sym["phase_0.25"]["d3d_pass_1e7"])
    inv_verified = bool(bloch_sym["phase_0.0"]["inv_pass_1e7"] and bloch_sym["phase_0.25"]["inv_pass_1e7"])
    verified_subgroup = "D3d" if d3d_verified else ("inv" if inv_verified else "none")

    out = {
        "k_sym_over_pi": k_base.tolist(),
        "mesh_symmetry": mesh_sym,
        "bloch_symmetry": bloch_sym,
        "d3d_verified_both_phases": d3d_verified,
        "verified_subgroup": verified_subgroup,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    save_json_atomic(ckpt, out)
    return out


def build_part3_domains(subgroup: str = "D3d") -> dict:
    """Build deduplicated matched domains G_{pi/4}^signed, G_{pi/8}^signed, and K_{37}^signed."""
    cfg = FROZEN_CASES["cb_06875_n30"]
    arch_A = json.loads(Path(cfg["archived_cert_A_path"]).read_text(encoding="utf-8"))
    arch_adv_ks = arch_A["blocks"]["bloch"]["adversarial"]["ks"]
    ksets = build_k_sets_part2(cfg["spec"], float(cfg["nu"]), cfg["claim_A"], archived_adv_ks=arch_adv_ks)
    k37_over_pi = ksets["K37"] / math.pi

    def _grid_orbits(S: int) -> dict[tuple, dict]:
        vals = [x / float(S) for x in range(-S + 1, S + 1)]
        orbits = {}
        for pt in itertools.product(vals, repeat=3):
            key, rep, in_w = canonicalize_k_over_pi(np.array(pt, float), subgroup=subgroup)
            if key not in orbits:
                orbits[key] = {"k_over_pi": rep.tolist(), "in_wedge": bool(in_w), "multiplicity": 1}
            else:
                orbits[key]["multiplicity"] += 1
        return orbits

    g4 = _grid_orbits(4)
    g8 = _grid_orbits(8)
    # Verify nesting G4 subset G8
    assert set(g4.keys()).issubset(set(g8.keys())), "G_{pi/4} not nested in G_{pi/8}!"

    # K37^signed: all 8 sign images of each point in unrounded K37
    k37_in_keys = {}
    k37_all = {}
    for kop in k37_over_pi:
        k0, r0, w0 = canonicalize_k_over_pi(kop, subgroup=subgroup)
        assert w0, f"K37 point not in wedge: {kop}"
        k37_in_keys[k0] = {"k_over_pi": r0.tolist(), "in_wedge": True}
        for sgn_vec in itertools.product((1.0, -1.0), repeat=3):
            img = kop * np.array(sgn_vec, float)
            ki, ri, wi = canonicalize_k_over_pi(img, subgroup=subgroup)
            if ki not in k37_all:
                k37_all[ki] = {"k_over_pi": ri.tolist(), "in_wedge": bool(wi)}

    # Partition K37_signed into in-wedge baseline vs strictly outside-wedge signed images
    k37_in = {k: v for k, v in k37_all.items() if v["in_wedge"]}
    k37_out = {k: v for k, v in k37_all.items() if not v["in_wedge"]}
    # Confirm k37_in == k37_in_keys
    assert set(k37_in.keys()) == set(k37_in_keys.keys()), "Sign images generated unexpected in-wedge K37 point!"

    return {
        "subgroup": subgroup,
        "k37_construction": {
            "replay_status": ksets["replay_status"],
            "k_adv_unrounded_over_pi": ksets["k_adv_unrounded_over_pi"],
            "k_adv_rounded4_over_pi": ksets["k_adv_rounded4_over_pi"],
            "archived_adv_ks_over_pi": ksets["archived_adv_ks_over_pi"],
        },
        "G_pi4": g4,
        "G_pi8": g8,
        "G_pi8_new_beyond_pi4": {k: v for k, v in g8.items() if k not in g4},
        "K37_signed": k37_all,
        "K37_in_wedge": k37_in,
        "K37_out_wedge": k37_out,
    }


def run_phase_audit(phase: float, domains: dict) -> dict:
    """Run full matched audit (G_pi4, K37_signed, G_pi8, L_refine) for one phase (0.0 or 0.25) at n=30."""
    ptag = f"p{str(phase).replace('.', '')}"
    final_ckpt = CKPT_DIR / f"part3_n30_{ptag}_final.json"
    if final_ckpt.exists():
        print(f"[Part3] Loading completed phase={phase} checkpoint: {final_ckpt}", flush=True)
        return json.loads(final_ckpt.read_text(encoding="utf-8"))

    cfg = FROZEN_CASES["cb_06875_n30"]
    spec = cfg["spec"]
    nu = float(cfg["nu"])
    n = int(cfg["n"])
    below_band = int(cfg["below_band"])
    f_lo_A, f_hi_A = [float(x) for x in cfg["claim_A"]]
    f_lo_B, f_hi_B = [float(x) for x in cfg["claim_B"]]
    s_lo, s_hi = [float(x) for x in cfg["safe"]]
    subgroup = domains["subgroup"]

    print(f"\n=== [Part3] Running n=30 audit for phase={phase} (subgroup={subgroup}) ===", flush=True)
    mesh, info = certify._mesh(spec, n, nu, phase=phase)
    ic = bloch.InertiaCounter(mesh)
    t_phase = time.perf_counter()

    # Maintain incremental point-evaluation cache keyed by stringified canonical key so overlapping sets
    # (G_pi4, K37_signed, G_pi8, L_refine) reuse exact counts without redundant factorizations!
    cache_ckpt = CKPT_DIR / f"part3_n30_{ptag}_eval_cache.json"
    if cache_ckpt.exists():
        eval_cache = json.loads(cache_ckpt.read_text(encoding="utf-8"))
        print(f"  Loaded {len(eval_cache)} cached n=30 point evaluations for phase={phase}", flush=True)
    else:
        eval_cache = {}

    def _kstr(key_tuple: tuple) -> str:
        return ",".join(f"{x:.10f}" for x in key_tuple)

    def _eval_probes_at_point(key_tuple: tuple, kop: list[float], in_wedge: bool,
                              force_explicit_f_lo_B: bool = False) -> dict:
        ks_id = _kstr(key_tuple)
        if ks_id in eval_cache and (not force_explicit_f_lo_B or eval_cache[ks_id].get("f_lo_B_explicit", False)):
            return eval_cache[ks_id]
        kvec = math.pi * np.array(kop, float)
        # Always evaluate explicit Claim A, guards s_lo/s_hi, and Claim B upper f_hi_B
        shifts = [s_lo, f_lo_A, f_hi_A, s_hi, f_hi_B]
        if force_explicit_f_lo_B:
            shifts.append(f_lo_B)
        cs = ic.counts(kvec, shifts)
        c_slo, c_floA, c_fhiA, c_shi, c_fhiB = cs[0], cs[1], cs[2], cs[3], cs[4]
        if force_explicit_f_lo_B:
            c_floB = cs[5]
            floB_explicit = True
        else:
            # Strict monotonicity: s_lo < f_lo_B < f_lo_A
            if (c_slo["below"] == below_band and c_floA["below"] == below_band
                    and c_slo["odd"] == 0 and c_slo["perturbed"] == 0
                    and c_floA["odd"] == 0 and c_floA["perturbed"] == 0):
                c_floB = {"f": f_lo_B, "below": below_band, "odd": 0, "perturbed": 0}
                floB_explicit = False
            else:
                c_floB = ic.counts(kvec, [f_lo_B])[0]
                floB_explicit = True

        rec = {
            "k_over_pi": list(kop),
            "in_wedge": bool(in_wedge),
            "c_f_lo_A": c_floA,
            "c_f_hi_A": c_fhiA,
            "c_s_lo": c_slo,
            "c_s_hi": c_shi,
            "c_f_lo_B": c_floB,
            "c_f_hi_B": c_fhiB,
            "f_lo_B_explicit": bool(floB_explicit),
            "f6": eval_cache.get(ks_id, {}).get("f6"),
            "f7": eval_cache.get(ks_id, {}).get("f7"),
        }
        eval_cache[ks_id] = rec
        return rec

    def _summarize_domain(domain_dict: dict[tuple, dict], dom_name: str,
                          force_explicit_f_lo_B: bool = False,
                          prior_edge_state: dict | None = None) -> tuple[dict, dict]:
        """Evaluate all points in domain_dict (using cache), track in-wedge, out-wedge, and overall edges."""
        t_dom = time.perf_counter()
        keys_sorted = sorted(domain_dict.keys())

        # Initialize edge trackers
        if prior_edge_state is not None:
            st = json.loads(json.dumps(prior_edge_state))
        else:
            st = {
                "in": {"e_lo": -1.0, "k_lo": None, "e_hi": 1e9, "k_hi": None, "n_lanczos_lo": 0, "n_lanczos_hi": 0},
                "out": {"e_lo": -1.0, "k_lo": None, "e_hi": 1e9, "k_hi": None, "n_lanczos_lo": 0, "n_lanczos_hi": 0},
                "odd_screen": 0,
                "perturbed_screen": 0,
            }

        # Seed in-wedge from G, X, M, R if present and unseeded, and out-wedge from first out-wedge point if unseeded
        seed_in_targets = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
        for kt in keys_sorted:
            info_k = domain_dict[kt]
            if info_k["in_wedge"] and st["in"]["k_lo"] is None:
                # Seed at high-symmetry vertices or first in-wedge point
                if any(np.allclose(info_k["k_over_pi"], t, atol=1e-9) for t in seed_in_targets):
                    ks_id = _kstr(kt)
                    rec = _eval_probes_at_point(kt, info_k["k_over_pi"], True, force_explicit_f_lo_B)
                    kvec = math.pi * np.array(info_k["k_over_pi"], float)
                    if rec["f6"] is None:
                        rec["f6"] = fast_edge_value(ic, kvec, below_band, "below", f_lo_A, tol=1e-9)
                        st["in"]["n_lanczos_lo"] += 1
                    if rec["f7"] is None:
                        rec["f7"] = fast_edge_value(ic, kvec, below_band, "above", f_hi_A, tol=1e-9)
                        st["in"]["n_lanczos_hi"] += 1
                    if rec["f6"] > st["in"]["e_lo"]:
                        st["in"]["e_lo"], st["in"]["k_lo"] = float(rec["f6"]), list(info_k["k_over_pi"])
                    if rec["f7"] < st["in"]["e_hi"]:
                        st["in"]["e_hi"], st["in"]["k_hi"] = float(rec["f7"]), list(info_k["k_over_pi"])

        # Make sure both subsets present in domain_dict have initial seeds
        for sub_flag, sub_name in ((True, "in"), (False, "out")):
            sub_keys = [kt for kt in keys_sorted if domain_dict[kt]["in_wedge"] == sub_flag]
            if sub_keys and st[sub_name]["k_lo"] is None:
                kt0 = sub_keys[0]
                info0 = domain_dict[kt0]
                rec = _eval_probes_at_point(kt0, info0["k_over_pi"], sub_flag, force_explicit_f_lo_B)
                kvec = math.pi * np.array(info0["k_over_pi"], float)
                if rec["f6"] is None:
                    rec["f6"] = fast_edge_value(ic, kvec, below_band, "below", f_lo_A, tol=1e-9)
                    st[sub_name]["n_lanczos_lo"] += 1
                if rec["f7"] is None:
                    rec["f7"] = fast_edge_value(ic, kvec, below_band, "above", f_hi_A, tol=1e-9)
                    st[sub_name]["n_lanczos_hi"] += 1
                st[sub_name]["e_lo"], st[sub_name]["k_lo"] = float(rec["f6"]), list(info0["k_over_pi"])
                st[sub_name]["e_hi"], st[sub_name]["k_hi"] = float(rec["f7"]), list(info0["k_over_pi"])

        # Main loop over all points in domain_dict
        n_new_evals = 0
        for idx_k, kt in enumerate(keys_sorted):
            info_k = domain_dict[kt]
            sub_name = "in" if info_k["in_wedge"] else "out"
            ks_id = _kstr(kt)
            was_cached = ks_id in eval_cache
            rec = _eval_probes_at_point(kt, info_k["k_over_pi"], info_k["in_wedge"], force_explicit_f_lo_B)
            if not was_cached:
                n_new_evals += 1

            kvec = math.pi * np.array(info_k["k_over_pi"], float)
            # Check lower edge screening
            if rec["f6"] is not None:
                if rec["f6"] > st[sub_name]["e_lo"]:
                    st[sub_name]["e_lo"], st[sub_name]["k_lo"] = float(rec["f6"]), list(info_k["k_over_pi"])
            else:
                scr_lo = st[sub_name]["e_lo"] * (1.0 + EPS_SCREEN)
                c_scr_lo = ic.counts(kvec, [scr_lo])[0]
                st["odd_screen"] += int(c_scr_lo["odd"])
                st["perturbed_screen"] += int(c_scr_lo["perturbed"])
                if c_scr_lo["below"] < below_band or c_scr_lo["odd"] != 0 or c_scr_lo["perturbed"] != 0:
                    v6 = fast_edge_value(ic, kvec, below_band, "below", f_lo_A, tol=1e-9)
                    rec["f6"] = float(v6)
                    st[sub_name]["n_lanczos_lo"] += 1
                    if v6 > st[sub_name]["e_lo"]:
                        st[sub_name]["e_lo"], st[sub_name]["k_lo"] = float(v6), list(info_k["k_over_pi"])

            # Check upper edge screening
            if rec["f7"] is not None:
                if rec["f7"] < st[sub_name]["e_hi"]:
                    st[sub_name]["e_hi"], st[sub_name]["k_hi"] = float(rec["f7"]), list(info_k["k_over_pi"])
            else:
                scr_hi = st[sub_name]["e_hi"] * (1.0 - EPS_SCREEN)
                c_scr_hi = ic.counts(kvec, [scr_hi])[0]
                st["odd_screen"] += int(c_scr_hi["odd"])
                st["perturbed_screen"] += int(c_scr_hi["perturbed"])
                if c_scr_hi["below"] > below_band or c_scr_hi["odd"] != 0 or c_scr_hi["perturbed"] != 0:
                    v7 = fast_edge_value(ic, kvec, below_band, "above", f_hi_A, tol=1e-9)
                    rec["f7"] = float(v7)
                    st[sub_name]["n_lanczos_hi"] += 1
                    if v7 < st[sub_name]["e_hi"]:
                        st[sub_name]["e_hi"], st[sub_name]["k_hi"] = float(v7), list(info_k["k_over_pi"])

            if (idx_k + 1) % 25 == 0 or (idx_k + 1) == len(keys_sorted):
                save_json_atomic(cache_ckpt, eval_cache)
                print(f"    [{dom_name} phase={phase}] {idx_k + 1}/{len(keys_sorted)} ({time.perf_counter()-t_dom:.1f}s) "
                      f"in=({st['in']['e_lo']:.6f}, {st['in']['e_hi']:.6f}) "
                      f"out=({st['out']['e_lo']:.6f}, {st['out']['e_hi']:.6f})", flush=True)

        # Aggregate probe counts across domain_dict (split overall / in_wedge / out_wedge)
        def _agg(subset_keys: list[tuple]) -> dict:
            fail_A, fail_s_lo, fail_s_hi, fail_B = [], [], [], []
            odd_p, pert_p = 0, 0
            for kt in subset_keys:
                r = eval_cache[_kstr(kt)]
                for fld in ("c_f_lo_A", "c_f_hi_A", "c_s_lo", "c_s_hi", "c_f_lo_B", "c_f_hi_B"):
                    odd_p += int(r[fld]["odd"])
                    pert_p += int(r[fld]["perturbed"])
                if r["c_f_lo_A"]["below"] != below_band or r["c_f_hi_A"]["below"] != below_band:
                    fail_A.append({"k_over_pi": r["k_over_pi"], "below_lo": r["c_f_lo_A"]["below"], "below_hi": r["c_f_hi_A"]["below"]})
                if r["c_s_lo"]["below"] != below_band:
                    fail_s_lo.append({"k_over_pi": r["k_over_pi"], "below_s_lo": r["c_s_lo"]["below"]})
                if r["c_s_hi"]["below"] != below_band:
                    fail_s_hi.append({"k_over_pi": r["k_over_pi"], "below_s_hi": r["c_s_hi"]["below"]})
                if r["c_f_lo_B"]["below"] != below_band or r["c_f_hi_B"]["below"] != below_band:
                    fail_B.append({"k_over_pi": r["k_over_pi"], "below_lo": r["c_f_lo_B"]["below"], "below_hi": r["c_f_hi_B"]["below"]})
            return {
                "n_k": len(subset_keys),
                "claim_A_n_fail": len(fail_A),
                "claim_A_fails": fail_A[:20],
                "safe_lo_n_fail": len(fail_s_lo),
                "safe_lo_fails": fail_s_lo[:20],
                "safe_hi_n_fail": len(fail_s_hi),
                "safe_hi_fails": fail_s_hi[:20],
                "claim_B_n_fail": len(fail_B),
                "claim_B_fails_sample": fail_B[:10],
                "odd_probes": int(odd_p),
                "perturbed_probes": int(pert_p),
            }

        in_keys = [kt for kt in keys_sorted if domain_dict[kt]["in_wedge"]]
        out_keys = [kt for kt in keys_sorted if not domain_dict[kt]["in_wedge"]]

        # Tighten extremizers + certified brackets + Parlett for in, out, and overall
        def _tighten_subset(sub_name: str) -> dict | None:
            if st[sub_name]["k_lo"] is None:
                return None
            klo = math.pi * np.array(st[sub_name]["k_lo"], float)
            khi = math.pi * np.array(st[sub_name]["k_hi"], float)
            ep_lo = solve_band_eigenpair(ic, klo, below_band, "below", f_lo_A, tol=1e-10, bracket_rel_halfwidth=1e-7)
            ep_hi = solve_band_eigenpair(ic, khi, below_band, "above", f_hi_A, tol=1e-10, bracket_rel_halfwidth=1e-7)
            e_lo_f = float(ep_lo["f_val"])
            e_hi_f = float(ep_hi["f_val"])
            brk_lo = compute_set_bracket(ep_lo, max(st[sub_name]["e_lo"], e_lo_f), "below", EPS_SCREEN, exhaustive=False)
            brk_hi = compute_set_bracket(ep_hi, min(st[sub_name]["e_hi"], e_hi_f), "above", EPS_SCREEN, exhaustive=False)
            st[sub_name]["e_lo"] = e_lo_f
            st[sub_name]["e_hi"] = e_hi_f
            return {
                "lower_edge": {
                    "e": e_lo_f,
                    "k_over_pi": list(st[sub_name]["k_lo"]),
                    "in_wedge": (sub_name == "in"),
                    "L": brk_lo["L"],
                    "U": brk_lo["U"],
                    "u_solver": brk_lo["u_solver"],
                    "u_solver_rel": brk_lo["u_solver_rel"],
                    "parlett": ep_lo["parlett"],
                    "bracket": ep_lo["bracket"],
                },
                "upper_edge": {
                    "e": e_hi_f,
                    "k_over_pi": list(st[sub_name]["k_hi"]),
                    "in_wedge": (sub_name == "in"),
                    "L": brk_hi["L"],
                    "U": brk_hi["U"],
                    "u_solver": brk_hi["u_solver"],
                    "u_solver_rel": brk_hi["u_solver_rel"],
                    "parlett": ep_hi["parlett"],
                    "bracket": ep_hi["bracket"],
                },
            }

        edges_in = _tighten_subset("in") if in_keys else None
        edges_out = _tighten_subset("out") if out_keys else None

        # Overall extremizer is the tighter of in and out
        if edges_in and edges_out:
            ov_lo = edges_in["lower_edge"] if edges_in["lower_edge"]["e"] >= edges_out["lower_edge"]["e"] else edges_out["lower_edge"]
            ov_hi = edges_in["upper_edge"] if edges_in["upper_edge"]["e"] <= edges_out["upper_edge"]["e"] else edges_out["upper_edge"]
        elif edges_in:
            ov_lo, ov_hi = edges_in["lower_edge"], edges_in["upper_edge"]
        else:
            ov_lo, ov_hi = edges_out["lower_edge"], edges_out["upper_edge"]

        odd_brk = sum((x["lower_edge"]["bracket"]["odd_total"] + x["upper_edge"]["bracket"]["odd_total"])
                      for x in (edges_in, edges_out) if x is not None)
        pert_brk = sum((x["lower_edge"]["bracket"]["perturbed_total"] + x["upper_edge"]["bracket"]["perturbed_total"])
                       for x in (edges_in, edges_out) if x is not None)

        agg_all = _agg(keys_sorted)
        dom_res = {
            "domain": dom_name,
            "counts_overall": agg_all,
            "counts_in_wedge": _agg(in_keys),
            "counts_out_wedge": _agg(out_keys),
            "edges_overall": {"lower_edge": ov_lo, "upper_edge": ov_hi},
            "edges_in_wedge": edges_in,
            "edges_out_wedge": edges_out,
            "odd_total": int(agg_all["odd_probes"] + st["odd_screen"] + odd_brk),
            "perturbed_total": int(agg_all["perturbed_probes"] + st["perturbed_screen"] + pert_brk),
            "n_lanczos_in": {"lo": st["in"]["n_lanczos_lo"], "hi": st["in"]["n_lanczos_hi"]},
            "n_lanczos_out": {"lo": st["out"]["n_lanczos_lo"], "hi": st["out"]["n_lanczos_hi"]},
            "seconds": round(time.perf_counter() - t_dom, 3),
        }
        return dom_res, st

    try:
        g_chk = gamma_acoustic_check(ic)
        print(f"  Mesh ndof={mesh.ndof}, ne={mesh.ne}, density={info['density']:.6f}, Gamma OK={g_chk['passed']}", flush=True)

        # 1) G_{pi/4}^signed (65 orbits, explicit f_lo_B on all 65)
        res_g4, st_g4 = _summarize_domain(domains["G_pi4"], "G_pi4_signed", force_explicit_f_lo_B=True)
        save_json_atomic(CKPT_DIR / f"part3_n30_{ptag}_G_pi4.json", res_g4)

        # 2) K_{37}^signed (evaluated independently so K37 in-wedge vs out-wedge baseline is exact)
        res_k37, st_k37 = _summarize_domain(domains["K37_signed"], "K37_signed", force_explicit_f_lo_B=False)
        save_json_atomic(CKPT_DIR / f"part3_n30_{ptag}_K37_signed.json", res_k37)

        # 3) G_{pi/8}^signed (417 orbits, strictly nested superset of G_{pi/4}^signed)
        res_g8, st_g8 = _summarize_domain(domains["G_pi8"], "G_pi8_signed", force_explicit_f_lo_B=False, prior_edge_state=st_g4)
        save_json_atomic(CKPT_DIR / f"part3_n30_{ptag}_G_pi8.json", res_g8)

        # 4) Local Competitor Refinement L_refine per Section 4 Part 3.3
        # Pool: G_{pi/8}^signed U K_{37}^signed
        t_ref = time.perf_counter()
        pool = dict(domains["G_pi8"])
        pool.update(domains["K37_signed"])

        # Overall/in/out extrema over the union pool
        def _best_edge_from_two(e1: dict, e2: dict, side: str) -> dict:
            if side == "lower":
                return e1 if e1["e"] >= e2["e"] else e2
            return e1 if e1["e"] <= e2["e"] else e2

        lo_in_best = _best_edge_from_two(res_g8["edges_in_wedge"]["lower_edge"], res_k37["edges_in_wedge"]["lower_edge"], "lower")
        lo_out_best = _best_edge_from_two(res_g8["edges_out_wedge"]["lower_edge"], res_k37["edges_out_wedge"]["lower_edge"], "lower")
        lo_all_best = _best_edge_from_two(lo_in_best, lo_out_best, "lower")

        hi_in_best = _best_edge_from_two(res_g8["edges_in_wedge"]["upper_edge"], res_k37["edges_in_wedge"]["upper_edge"], "upper")
        hi_out_best = _best_edge_from_two(res_g8["edges_out_wedge"]["upper_edge"], res_k37["edges_out_wedge"]["upper_edge"], "upper")
        hi_all_best = _best_edge_from_two(hi_in_best, hi_out_best, "upper")

        # Competitor-window screen at e_lo*(1 - 0.02) and e_hi*(1 + 0.02), capped at 12 Lanczos solves per side
        win_lo_thr = lo_all_best["e"] * 0.98
        win_hi_thr = hi_all_best["e"] * 1.02
        base_lo_keys = {
            canonicalize_k_over_pi(np.array(lo_all_best["k_over_pi"]), subgroup)[0],
            canonicalize_k_over_pi(np.array(lo_in_best["k_over_pi"]), subgroup)[0],
            canonicalize_k_over_pi(np.array(lo_out_best["k_over_pi"]), subgroup)[0],
        }
        base_hi_keys = {
            canonicalize_k_over_pi(np.array(hi_all_best["k_over_pi"]), subgroup)[0],
            canonicalize_k_over_pi(np.array(hi_in_best["k_over_pi"]), subgroup)[0],
            canonicalize_k_over_pi(np.array(hi_out_best["k_over_pi"]), subgroup)[0],
        }
        runner_lo_cands = []
        runner_hi_cands = []
        n_win_lanczos_lo = 0
        n_win_lanczos_hi = 0
        odd_win = pert_win = 0

        print(f"  [L_refine phase={phase}] Running 2% competitor-window screen on {len(pool)} union points...", flush=True)
        for kt in sorted(pool.keys()):
            rec = eval_cache[_kstr(kt)]
            kvec = math.pi * np.array(rec["k_over_pi"], float)
            need_lo_win = (kt not in base_lo_keys) and (rec["f6"] is None) and (n_win_lanczos_lo < 12)
            need_hi_win = (kt not in base_hi_keys) and (rec["f7"] is None) and (n_win_lanczos_hi < 12)

            if kt not in base_lo_keys and rec["f6"] is not None and rec["f6"] >= win_lo_thr:
                runner_lo_cands.append((float(rec["f6"]), kt, rec["k_over_pi"]))
            if kt not in base_hi_keys and rec["f7"] is not None and rec["f7"] <= win_hi_thr:
                runner_hi_cands.append((float(rec["f7"]), kt, rec["k_over_pi"]))

            shifts_w = []
            tags_w = []
            if need_lo_win:
                shifts_w.append(win_lo_thr)
                tags_w.append("lo")
            if need_hi_win:
                shifts_w.append(win_hi_thr)
                tags_w.append("hi")
            if shifts_w:
                cws = ic.counts(kvec, shifts_w)
                for tag, cw in zip(tags_w, cws):
                    odd_win += int(cw["odd"])
                    pert_win += int(cw["perturbed"])
                    if tag == "lo" and cw["below"] < below_band:
                        v6 = fast_edge_value(ic, kvec, below_band, "below", f_lo_A, tol=1e-9)
                        rec["f6"] = float(v6)
                        n_win_lanczos_lo += 1
                        if v6 >= win_lo_thr:
                            runner_lo_cands.append((float(v6), kt, rec["k_over_pi"]))
                    elif tag == "hi" and cw["below"] > below_band:
                        v7 = fast_edge_value(ic, kvec, below_band, "above", f_hi_A, tol=1e-9)
                        rec["f7"] = float(v7)
                        n_win_lanczos_hi += 1
                        if v7 <= win_hi_thr:
                            runner_hi_cands.append((float(v7), kt, rec["k_over_pi"]))
        save_json_atomic(cache_ckpt, eval_cache)

        # Assemble up to 4 unique seeds per edge
        seeds_lo = []
        seen_lo = set()
        for kop in [lo_all_best["k_over_pi"], lo_in_best["k_over_pi"], lo_out_best["k_over_pi"]]:
            kt, rep, in_w = canonicalize_k_over_pi(np.array(kop), subgroup)
            if kt not in seen_lo:
                seen_lo.add(kt)
                seeds_lo.append({"key": kt, "k_over_pi": rep.tolist(), "in_wedge": bool(in_w)})
        if runner_lo_cands:
            runner_lo_cands.sort(key=lambda x: -x[0])
            for val, kt, kop in runner_lo_cands:
                if kt not in seen_lo and len(seeds_lo) < 4:
                    seen_lo.add(kt)
                    _, rep, in_w = canonicalize_k_over_pi(np.array(kop), subgroup)
                    seeds_lo.append({"key": kt, "k_over_pi": rep.tolist(), "in_wedge": bool(in_w), "runner_up_val": val})
                    break

        seeds_hi = []
        seen_hi = set()
        for kop in [hi_all_best["k_over_pi"], hi_in_best["k_over_pi"], hi_out_best["k_over_pi"]]:
            kt, rep, in_w = canonicalize_k_over_pi(np.array(kop), subgroup)
            if kt not in seen_hi:
                seen_hi.add(kt)
                seeds_hi.append({"key": kt, "k_over_pi": rep.tolist(), "in_wedge": bool(in_w)})
        if runner_hi_cands:
            runner_hi_cands.sort(key=lambda x: x[0])
            for val, kt, kop in runner_hi_cands:
                if kt not in seen_hi and len(seeds_hi) < 4:
                    seen_hi.add(kt)
                    _, rep, in_w = canonicalize_k_over_pi(np.array(kop), subgroup)
                    seeds_hi.append({"key": kt, "k_over_pi": rep.tolist(), "in_wedge": bool(in_w), "runner_up_val": val})
                    break

        print(f"  [L_refine phase={phase}] Seeds lo={len(seeds_lo)}, hi={len(seeds_hi)} "
              f"(win lanczos: lo={n_win_lanczos_lo}, hi={n_win_lanczos_hi})", flush=True)

        # Two nested rounds of 26-neighbor cube-stencil refinement: Delta_1 = pi/16, Delta_2 = pi/32
        dirs26 = [d for d in itertools.product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]
        refine_all_pts = {}

        def _stencil_round(seeds: list[dict], step_over_pi: float, side: str) -> tuple[list[dict], dict]:
            round_pts = {}
            seed_neighbors = []
            for sd in seeds:
                base_kop = np.array(sd["k_over_pi"], float)
                nbr_keys = [sd["key"]]
                for d in dirs26:
                    cand = base_kop + step_over_pi * np.array(d, float)
                    kt, rep, in_w = canonicalize_k_over_pi(cand, subgroup)
                    nbr_keys.append(kt)
                    if kt not in round_pts:
                        round_pts[kt] = {"k_over_pi": rep.tolist(), "in_wedge": bool(in_w)}
                    if kt not in refine_all_pts:
                        refine_all_pts[kt] = {"k_over_pi": rep.tolist(), "in_wedge": bool(in_w)}
                seed_neighbors.append((sd, nbr_keys))

            # Evaluate all points in round_pts (probes + exact target band value to pick stencil extremizer!)
            for kt in sorted(round_pts.keys()):
                info_k = round_pts[kt]
                rec = _eval_probes_at_point(kt, info_k["k_over_pi"], info_k["in_wedge"], force_explicit_f_lo_B=False)
                kvec = math.pi * np.array(info_k["k_over_pi"], float)
                if side == "lower" and rec["f6"] is None:
                    rec["f6"] = float(fast_edge_value(ic, kvec, below_band, "below", f_lo_A, tol=1e-9))
                elif side == "upper" and rec["f7"] is None:
                    rec["f7"] = float(fast_edge_value(ic, kvec, below_band, "above", f_hi_A, tol=1e-9))
            save_json_atomic(cache_ckpt, eval_cache)

            # Update each seed to stencil extremizer if improved
            updated_seeds = []
            for sd, nbr_keys in seed_neighbors:
                best_kt = sd["key"]
                rec0 = eval_cache[_kstr(best_kt)]
                best_val = rec0["f6"] if side == "lower" else rec0["f7"]
                for nk in nbr_keys:
                    rn = eval_cache[_kstr(nk)]
                    vn = rn["f6"] if side == "lower" else rn["f7"]
                    if (side == "lower" and vn > best_val) or (side == "upper" and vn < best_val):
                        best_val = vn
                        best_kt = nk
                rb = eval_cache[_kstr(best_kt)]
                updated_seeds.append({"key": best_kt, "k_over_pi": rb["k_over_pi"], "in_wedge": rb["in_wedge"], "val": float(best_val)})
            return updated_seeds, round_pts

        seeds_lo_r1, r1_lo_pts = _stencil_round(seeds_lo, 1.0 / 16.0, "lower")
        seeds_hi_r1, r1_hi_pts = _stencil_round(seeds_hi, 1.0 / 16.0, "upper")
        seeds_lo_r2, r2_lo_pts = _stencil_round(seeds_lo_r1, 1.0 / 32.0, "lower")
        seeds_hi_r2, r2_hi_pts = _stencil_round(seeds_hi_r1, 1.0 / 32.0, "upper")

        # Also run full summary over the complete union (G_pi8 U K37_signed U L_refine) so both edges are certified
        # over the entire refinement set as well as L_refine itself!
        union_all = dict(pool)
        union_all.update(refine_all_pts)

        # Prepare prior edge state from union of G_pi8 and K37_signed
        init_ref_st = {
            "in": {
                "e_lo": lo_in_best["e"], "k_lo": lo_in_best["k_over_pi"],
                "e_hi": hi_in_best["e"], "k_hi": hi_in_best["k_over_pi"],
                "n_lanczos_lo": 0, "n_lanczos_hi": 0,
            },
            "out": {
                "e_lo": lo_out_best["e"], "k_lo": lo_out_best["k_over_pi"],
                "e_hi": hi_out_best["e"], "k_hi": hi_out_best["k_over_pi"],
                "n_lanczos_lo": 0, "n_lanczos_hi": 0,
            },
            "odd_screen": odd_win,
            "perturbed_screen": pert_win,
        }
        res_union_final, _ = _summarize_domain(union_all, "G_pi8_U_K37_U_L_refine", force_explicit_f_lo_B=False, prior_edge_state=init_ref_st)
        res_lref_only, _ = _summarize_domain(refine_all_pts, "L_refine_only", force_explicit_f_lo_B=False)

        refinement_meta = {
            "seeds_lo_initial": [{"k_over_pi": s["k_over_pi"], "in_wedge": s["in_wedge"]} for s in seeds_lo],
            "seeds_hi_initial": [{"k_over_pi": s["k_over_pi"], "in_wedge": s["in_wedge"]} for s in seeds_hi],
            "seeds_lo_after_r1_pi16": [{"k_over_pi": s["k_over_pi"], "in_wedge": s["in_wedge"], "val": s["val"]} for s in seeds_lo_r1],
            "seeds_hi_after_r1_pi16": [{"k_over_pi": s["k_over_pi"], "in_wedge": s["in_wedge"], "val": s["val"]} for s in seeds_hi_r1],
            "seeds_lo_after_r2_pi32": [{"k_over_pi": s["k_over_pi"], "in_wedge": s["in_wedge"], "val": s["val"]} for s in seeds_lo_r2],
            "seeds_hi_after_r2_pi32": [{"k_over_pi": s["k_over_pi"], "in_wedge": s["in_wedge"], "val": s["val"]} for s in seeds_hi_r2],
            "n_unique_L_refine_points": len(refine_all_pts),
            "n_unique_L_refine_new_beyond_union": len([k for k in refine_all_pts if k not in pool]),
            "n_win_lanczos_lo": n_win_lanczos_lo,
            "n_win_lanczos_hi": n_win_lanczos_hi,
            "seconds": round(time.perf_counter() - t_ref, 3),
        }
    finally:
        ic.free()

    # Compute margins against matched in-wedge baselines
    margins_k37_in = compute_margins(
        res_k37["edges_in_wedge"]["lower_edge"]["e"],
        res_k37["edges_in_wedge"]["upper_edge"]["e"],
        cfg["claim_A"],
        cfg["safe"],
    )
    margins_g4_all = compute_margins(
        res_g4["edges_overall"]["lower_edge"]["e"],
        res_g4["edges_overall"]["upper_edge"]["e"],
        cfg["claim_A"],
        cfg["safe"],
    )
    margins_g8_all = compute_margins(
        res_g8["edges_overall"]["lower_edge"]["e"],
        res_g8["edges_overall"]["upper_edge"]["e"],
        cfg["claim_A"],
        cfg["safe"],
    )
    margins_union_in = compute_margins(
        res_union_final["edges_in_wedge"]["lower_edge"]["e"],
        res_union_final["edges_in_wedge"]["upper_edge"]["e"],
        cfg["claim_A"],
        cfg["safe"],
    )

    comparisons = {
        "G_pi4_to_G_pi8_lower": compare_edges(res_g4["edges_overall"]["lower_edge"], res_g8["edges_overall"]["lower_edge"], margins_g4_all, "lower"),
        "G_pi4_to_G_pi8_upper": compare_edges(res_g4["edges_overall"]["upper_edge"], res_g8["edges_overall"]["upper_edge"], margins_g4_all, "upper"),
        "G_pi8_to_union_Lref_lower": compare_edges(res_g8["edges_overall"]["lower_edge"], res_union_final["edges_overall"]["lower_edge"], margins_g8_all, "lower"),
        "G_pi8_to_union_Lref_upper": compare_edges(res_g8["edges_overall"]["upper_edge"], res_union_final["edges_overall"]["upper_edge"], margins_g8_all, "upper"),
        "K37_in_to_K37_out_lower": compare_edges(res_k37["edges_in_wedge"]["lower_edge"], res_k37["edges_out_wedge"]["lower_edge"], margins_k37_in, "lower"),
        "K37_in_to_K37_out_upper": compare_edges(res_k37["edges_in_wedge"]["upper_edge"], res_k37["edges_out_wedge"]["upper_edge"], margins_k37_in, "upper"),
        "K37_in_to_union_all_lower": compare_edges(res_k37["edges_in_wedge"]["lower_edge"], res_union_final["edges_overall"]["lower_edge"], margins_k37_in, "lower"),
        "K37_in_to_union_all_upper": compare_edges(res_k37["edges_in_wedge"]["upper_edge"], res_union_final["edges_overall"]["upper_edge"], margins_k37_in, "upper"),
        "union_in_to_union_out_lower": compare_edges(res_union_final["edges_in_wedge"]["lower_edge"], res_union_final["edges_out_wedge"]["lower_edge"], margins_union_in, "lower"),
        "union_in_to_union_out_upper": compare_edges(res_union_final["edges_in_wedge"]["upper_edge"], res_union_final["edges_out_wedge"]["upper_edge"], margins_union_in, "upper"),
    }

    out = {
        "phase": phase,
        "ndof": int(mesh.ndof),
        "ne": int(mesh.ne),
        "density": float(info["density"]),
        "gamma_check": g_chk,
        "G_pi4_signed": res_g4,
        "K37_signed": res_k37,
        "G_pi8_signed": res_g8,
        "L_refine_only": res_lref_only,
        "union_final": res_union_final,
        "refinement_meta": refinement_meta,
        "margins": {
            "K37_in": margins_k37_in,
            "G_pi4_overall": margins_g4_all,
            "G_pi8_overall": margins_g8_all,
            "union_in": margins_union_in,
        },
        "comparisons": comparisons,
        "peak_ram_mib": round(get_peak_ram_mib(), 2),
        "total_seconds": round(time.perf_counter() - t_phase, 3),
    }
    save_json_atomic(final_ckpt, out)
    return out


def main() -> None:
    t0 = time.perf_counter()
    rt = get_runtime_info()
    print("Runtime:", rt, flush=True)

    sym_gate = run_symmetry_verification_gate()
    subgroup = sym_gate["verified_subgroup"]
    if subgroup == "none":
        raise RuntimeError("No discrete symmetry subgroup verified at n=30!")

    domains = build_part3_domains(subgroup=subgroup)
    print(f"Domains built ({subgroup}): G_pi4={len(domains['G_pi4'])}, G_pi8={len(domains['G_pi8'])}, "
          f"K37_signed={len(domains['K37_signed'])} (in={len(domains['K37_in_wedge'])}, out={len(domains['K37_out_wedge'])})",
          flush=True)

    res_p0 = run_phase_audit(0.0, domains)
    res_p025 = run_phase_audit(0.25, domains)

    out = {
        "runtime": rt,
        "symmetry_gate": sym_gate,
        "domain_counts": {
            "subgroup": subgroup,
            "G_pi4_total": len(domains["G_pi4"]),
            "G_pi4_in": sum(1 for v in domains["G_pi4"].values() if v["in_wedge"]),
            "G_pi4_out": sum(1 for v in domains["G_pi4"].values() if not v["in_wedge"]),
            "G_pi8_total": len(domains["G_pi8"]),
            "G_pi8_in": sum(1 for v in domains["G_pi8"].values() if v["in_wedge"]),
            "G_pi8_out": sum(1 for v in domains["G_pi8"].values() if not v["in_wedge"]),
            "K37_signed_total": len(domains["K37_signed"]),
            "K37_in": len(domains["K37_in_wedge"]),
            "K37_out": len(domains["K37_out_wedge"]),
            "k37_construction": domains["k37_construction"],
        },
        "phase_0.0": res_p0,
        "phase_0.25": res_p025,
        "peak_ram_mib": round(get_peak_ram_mib(), 2),
        "total_seconds": round(time.perf_counter() - t0, 3),
    }
    save_json_atomic(T02_DIR / "part3_results.json", out)
    print(f"Part 3 complete in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
