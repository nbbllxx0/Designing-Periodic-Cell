"""Stage 4b of Task T20: Exact multi-level Sylvester-inertia certification of
`upper_bounds_over_sampled_k` (matching scripts/verify/dolfinx/compare.py:159-171)
for all 9 exact-box cells (5 V1c + 4 W3).

Definition (compare.py:159-171):
  For each unique wave vector k in union_{n in alln} S_all(n) (rounded to 9 decimals):
    u_lo(k) = min_{n in N(k)} f_{nb}^{(n)}(k)
    u_hi(k) = min_{n in N(k)} f_{nb+1}^{(n)}(k)
  Then:
    U_lo = max_k u_lo(k)
    U_hi = min_k u_hi(k) = min_{n in alln} e_hi(S_all(n)).

For U_lo, every wave vector k is either:
  (a) certified across all n in N(k) (via existing qualified checkpoints or promoted solves),
  (b) excluded because an already-solved level n in N(k) satisfies f_{nb}^{(n),+}(k) < U_lo^-, or
  (c) rigorously excluded by a tight Sylvester inertia count (piv_eps=13, odd==0, n_perturbed==0)
      at its lowest-frequency level n*(k) in N(k) proving f_{nb}^{(n*)}(k) < U_lo^-.

Writes atomic per-case JSON checkpoints under work/tasks/T20/checkpoints/ub_multilevel/.
"""
from __future__ import annotations

import json
import sys
import time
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
import t15_solvers as t15  # noqa: E402

CKPT_DIR = T20_DIR / "checkpoints"
UB_DIR = CKPT_DIR / "ub_multilevel"


def _load_existing_solved_map(strat: str, case: str, a: dict[str, Any], alln: list[int]) -> dict[tuple[int, tuple[float, ...]], dict[str, Any]]:
    pdir = CKPT_DIR / strat / "pencils_q2"
    solved_map: dict[tuple[int, tuple[float, ...]], dict[str, Any]] = {}
    for n in alln:
        recs = arch.dedup_records(a["q2_levels"][n]["records"])
        for i, r in enumerate(recs):
            k_tag = arch.k_key_str(r["k"])
            ckp = pdir / f"{case}_n{n}_k{i:02d}_{k_tag}.json"
            if ckp.exists():
                d = core.load_checkpoint(ckp)
                if d and d.get("qualified"):
                    key = tuple(np.round(r["k"], 9).tolist())
                    solved_map[(n, key)] = d
    return solved_map


def certify_case_ub(strat: str, case: str) -> dict[str, Any]:
    out_path = UB_DIR / f"{case}_ub.json"
    ex = core.load_checkpoint(out_path)
    if ex is not None and ex.get("complete"):
        print(f"  [RESUME UB] {case}: already complete.", flush=True)
        return ex

    t0 = time.perf_counter()
    a = arch.load_case_archive(case)
    assert a["model"] == "exact", f"Expected exact-box case, got {case}"
    nb = int(a["below_band"])
    nu = float(a["nu"])
    alln = sorted(set(a["levels_ref"]) | set(a["levels_coarse"]))
    sdir = CKPT_DIR / strat
    pdir = sdir / "pencils_q2"

    # Load level domain checkpoints (already 100% resolved on S_all)
    dom_map: dict[int, dict[str, Any]] = {}
    for n in alln:
        d = core.load_checkpoint(sdir / f"{case}_q2_n{n}_domain.json")
        assert d is not None and d["S_all"]["competing_k_resolved"], f"Missing resolved S_all for {case} n={n}"
        dom_map[n] = d

    # 1. Upper-edge conforming bound U_hi = min_{n in alln} e_hi(S_all(n))
    ub_hi_hist = min(float(dom_map[n]["S_all"]["hi"]["e_hist"]) for n in alln)
    ub_hi_cert = min(float(dom_map[n]["S_all"]["hi"]["e_cert"]) for n in alln)
    ub_hi_lo = min(float(dom_map[n]["S_all"]["hi"]["e_lo_cert"]) for n in alln)
    ub_hi_hi = min(float(dom_map[n]["S_all"]["hi"]["e_hi_cert"]) for n in alln)
    ub_hi_src_n = min(alln, key=lambda n: float(dom_map[n]["S_all"]["hi"]["e_cert"]))

    # 2. Build union_k table identical to compare.py:159-168
    k_entries: dict[tuple[float, ...], list[tuple[int, int, dict[str, Any]]]] = {}
    k_raw: dict[tuple[float, ...], list[float]] = {}
    for n in alln:
        recs = arch.dedup_records(a["q2_levels"][n]["records"])
        for i, r in enumerate(recs):
            key = tuple(np.round(r["k"], 9).tolist())
            k_entries.setdefault(key, []).append((n, i, r))
            if key not in k_raw:
                k_raw[key] = [float(x) for x in r["k"]]

    # Archived U_lo (exact compare.py)
    ub_lo_by_k_hist: dict[tuple[float, ...], tuple[float, int]] = {}
    for key, lst in k_entries.items():
        best_n, _, best_r = min(lst, key=lambda t: float(t[2]["f"][nb - 1]))
        ub_lo_by_k_hist[key] = (float(best_r["f"][nb - 1]), best_n)
    hist_best_key = max(ub_lo_by_k_hist.keys(), key=lambda k: ub_lo_by_k_hist[k][0])
    ub_lo_hist, ub_lo_hist_n = ub_lo_by_k_hist[hist_best_key]

    # Cross-check against stored dolfinx/<case>.json on V1c cells
    if strat == "W4":
        sj = arch.load_json(arch.DFX_DIR / f"{case}.json")
        stored_ub = sj["upper_bounds_over_sampled_k"]
        assert len(k_entries) == int(stored_ub["n_k"]), f"n_k mismatch on {case}"
        assert abs(ub_lo_hist - float(stored_ub["lo"])) <= 1e-15, f"ub_lo mismatch on {case}: {ub_lo_hist} vs {stored_ub['lo']}"
        assert abs(ub_hi_hist - float(stored_ub["hi"])) <= 1e-15, f"ub_hi mismatch on {case}: {ub_hi_hist} vs {stored_ub['hi']}"

    solved_map = _load_existing_solved_map(strat, case, a, alln)

    # Lazy FE models and reusable PARDISO solvers per level n
    models: dict[int, Any] = {}
    ps_real_by_n: dict[int, core.PardisoRealSymNTight] = {}
    ps_cplx_by_n: dict[int, t15.PardisoHermitian2NTight] = {}

    def get_model(n: int):
        if n not in models:
            models[n] = dom._build_q2_model(a, n)
        return models[n]

    def ensure_solved(n: int, rec_idx: int, rec: dict[str, Any], key: tuple[float, ...]) -> dict[str, Any]:
        if (n, key) in solved_map:
            return solved_map[(n, key)]
        k_tag = arch.k_key_str(rec["k"])
        ckp = pdir / f"{case}_n{n}_k{rec_idx:02d}_{k_tag}.json"
        m = get_model(n)
        out = dom._solve_single_k_q2(m, a, n, rec, 1e-4, 1e-4, strat, ckp)
        if out.get("qualified"):
            solved_map[(n, key)] = out
        return out

    # Step 1: Ensure the archived U_lo maximizer is solved at all n in N(k*)
    for n, rec_idx, rec in k_entries[hist_best_key]:
        out = ensure_solved(n, rec_idx, rec, hist_best_key)
        assert out.get("qualified"), f"Failed to qualify U_lo maximizer on {case} n={n}"

    # Step 2: Evaluate certified intervals for all k currently solved across all n in N(k),
    # then exclude or promote all remaining k in union_k.
    inertia_exclusions: dict[str, dict[str, Any]] = {}
    solve_exclusions: dict[str, dict[str, Any]] = {}
    promoted_solves: list[dict[str, Any]] = []

    try:
        while True:
            # Gather all k with all n in N(k) solved
            full_k: dict[tuple[float, ...], tuple[float, float, float, int]] = {}
            for key, lst in k_entries.items():
                if all((n, key) in solved_map for n, _, _ in lst):
                    u_pt = min(float(solved_map[(n, key)]["lo"]["f_cert"]) for n, _, _ in lst)
                    u_lo = min(float(solved_map[(n, key)]["lo"]["f_lo_cert"]) for n, _, _ in lst)
                    u_hi = min(float(solved_map[(n, key)]["lo"]["f_hi_cert"]) for n, _, _ in lst)
                    bn = min((n for n, _, _ in lst), key=lambda n: float(solved_map[(n, key)]["lo"]["f_cert"]))
                    full_k[key] = (u_pt, u_lo, u_hi, bn)

            u_lo_minus = max(v[1] for v in full_k.values())
            sigma_thresh = sb.f_star_to_sigma(u_lo_minus, nu)

            # Check every k not in full_k
            any_promoted = False
            all_excluded = True
            # Group inertia checks by target level n to maximize PARDISO symbolic pattern reuse
            pending_inertia: list[tuple[int, int, dict[str, Any], tuple[float, ...]]] = []

            for key, lst in k_entries.items():
                if key in full_k:
                    continue
                k_str = arch.k_key_str(k_raw[key])
                # Check Case A: already excluded by an existing solved level n in N(k)
                excl_by_solve = None
                for n, _, _ in lst:
                    if (n, key) in solved_map:
                        f_hi_n = float(solved_map[(n, key)]["lo"]["f_hi_cert"])
                        if f_hi_n < u_lo_minus:
                            excl_by_solve = (n, f_hi_n)
                            break
                if excl_by_solve is not None:
                    solve_exclusions[k_str] = {
                        "k_over_pi": (np.asarray(k_raw[key]) / np.pi).tolist(),
                        "excluded_at_level": excl_by_solve[0],
                        "f_hi_cert": excl_by_solve[1],
                        "threshold_u_lo_minus": u_lo_minus,
                    }
                    continue

                # Check if already inertia-excluded at a shift <= u_lo_minus (since monotone: f < thresh_old <= u_lo_minus)
                prev_in = inertia_exclusions.get(k_str)
                if prev_in is not None and prev_in.get("excluded") and float(prev_in["threshold_u_lo_minus"]) <= u_lo_minus + 1e-16:
                    continue

                # Pick lowest-frequency level n*(k)
                n_best, idx_best, r_best = min(lst, key=lambda t: float(t[2]["f"][nb - 1]))
                if (n_best, key) in solved_map:
                    # Solved at best level and NOT < u_lo_minus -> live competitor; solve all remaining levels in N(k)
                    for n, rec_idx, rec in lst:
                        if (n, key) not in solved_map:
                            out = ensure_solved(n, rec_idx, rec, key)
                            assert out.get("qualified"), f"Failed promoted solve on {case} n={n}"
                            promoted_solves.append({"level": n, "k_over_pi": (np.asarray(rec["k"]) / np.pi).tolist()})
                    any_promoted = True
                else:
                    pending_inertia.append((n_best, idx_best, r_best, key))

            if any_promoted:
                continue

            # Run Sylvester inertia exclusions grouped by level n_best
            for n_lvl in sorted({t[0] for t in pending_inertia}):
                m = get_model(n_lvl)
                if n_lvl not in ps_real_by_n:
                    ps_real_by_n[n_lvl] = core.PardisoRealSymNTight(piv_eps=13, max_ir=2)
                    ps_cplx_by_n[n_lvl] = t15.PardisoHermitian2NTight(piv_eps=13, max_ir=2)
                ps_r = ps_real_by_n[n_lvl]
                ps_c = ps_cplx_by_n[n_lvl]

                for n_b, idx_b, r_b, key in [t for t in pending_inertia if t[0] == n_lvl]:
                    k_rad = np.asarray(r_b["k"], dtype=np.float64)
                    k_str = arch.k_key_str(k_rad)
                    K, M, _ = m.reduced_matrices(k_rad)
                    in_res = core.sylvester_inertia_single_k(
                        K, M, [sigma_thresh], k_rad, ps_real=ps_r, ps_cplx=ps_c, use_real_fastpath=True, piv_eps=13
                    )
                    del K, M
                    st = in_res[0]
                    n_neg = int(st["n_neg_complex"])
                    ok_in = bool(st["valid"])

                    if ok_in and n_neg == nb:
                        inertia_exclusions[k_str] = {
                            "k_over_pi": (k_rad / np.pi).tolist(),
                            "excluded": True,
                            "excluded_at_level": n_lvl,
                            "n_neg": n_neg,
                            "odd": int(st.get("odd", 0)),
                            "n_perturbed": int(st.get("n_perturbed", 0)),
                            "threshold_u_lo_minus": u_lo_minus,
                        }
                    else:
                        # Not excluded -> promote to full certified solve across all n in N(k)
                        print(
                            f"    [PROMOTE UB] {case} n={n_lvl} k/pi={np.round(k_rad/np.pi, 4).tolist()} "
                            f"(n_neg={n_neg}, ok={ok_in})",
                            flush=True,
                        )
                        for n_all, rec_idx, rec in k_entries[key]:
                            if (n_all, key) not in solved_map:
                                out = ensure_solved(n_all, rec_idx, rec, key)
                                assert out.get("qualified"), f"Failed promoted solve on {case} n={n_all}"
                                promoted_solves.append({"level": n_all, "k_over_pi": (np.asarray(rec["k"]) / np.pi).tolist()})
                        any_promoted = True
                        break
                if any_promoted:
                    break

            if not any_promoted:
                # Verify every k in k_entries is accounted for
                for key in k_entries:
                    k_str = arch.k_key_str(k_raw[key])
                    if key in full_k:
                        continue
                    if k_str in solve_exclusions:
                        continue
                    if k_str in inertia_exclusions and inertia_exclusions[k_str]["excluded"]:
                        continue
                    all_excluded = False
                    break
                break
    finally:
        for ps in ps_real_by_n.values():
            ps.free()
        for ps in ps_cplx_by_n.values():
            ps.free()
        models.clear()
        core.free_gc()

    assert all_excluded, f"Unresolved k remained in U_lo for {case}"

    # Final certified U_lo interval across all fully-certified candidates
    ub_lo_cert_key = max(full_k.keys(), key=lambda k: full_k[k][0])
    ub_lo_cert = full_k[ub_lo_cert_key][0]
    ub_lo_cert_n = full_k[ub_lo_cert_key][3]
    ub_lo_lo = max(v[1] for v in full_k.values())
    ub_lo_hi = max(v[2] for v in full_k.values())
    extremizer_changed_lo = not np.allclose(k_raw[ub_lo_cert_key], k_raw[hist_best_key], atol=1e-9)
    competing_overlap_lo = any(
        (k != ub_lo_cert_key) and (v[2] >= ub_lo_lo)
        for k, v in full_k.items()
    )

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "stratum": strat,
        "case": case,
        "model": "q2_exact",
        "levels": alln,
        "n_k_union": len(k_entries),
        "complete": True,
        "competing_k_resolved": True,
        "n_full_certified_k": len(full_k),
        "n_excluded_by_existing_solve": len(solve_exclusions),
        "n_excluded_by_sylvester_inertia": len(inertia_exclusions),
        "n_promoted_solves": len(promoted_solves),
        "lo": {
            "ub_hist": ub_lo_hist,
            "hist_level": ub_lo_hist_n,
            "k_hist_over_pi": (np.asarray(k_raw[hist_best_key]) / np.pi).tolist(),
            "ub_cert": ub_lo_cert,
            "cert_level": ub_lo_cert_n,
            "k_cert_over_pi": (np.asarray(k_raw[ub_lo_cert_key]) / np.pi).tolist(),
            "ub_lo_cert": ub_lo_lo,
            "ub_hi_cert": ub_lo_hi,
            "u_idx": 0.5 * (ub_lo_hi - ub_lo_lo),
            "dub_signed": ub_lo_cert - ub_lo_hist,
            "dub_abs_max": max(abs(ub_lo_hi - ub_lo_hist), abs(ub_lo_lo - ub_lo_hist)),
            "extremizer_changed": extremizer_changed_lo,
            "competing_k_overlap": competing_overlap_lo,
        },
        "hi": {
            "ub_hist": ub_hi_hist,
            "ub_cert": ub_hi_cert,
            "cert_level": ub_hi_src_n,
            "ub_lo_cert": ub_hi_lo,
            "ub_hi_cert": ub_hi_hi,
            "u_idx": 0.5 * (ub_hi_hi - ub_hi_lo),
            "dub_signed": ub_hi_cert - ub_hi_hist,
            "dub_abs_max": max(abs(ub_hi_hi - ub_hi_hist), abs(ub_hi_lo - ub_hi_hist)),
        },
        "solve_exclusions": solve_exclusions,
        "inertia_exclusions": inertia_exclusions,
        "promoted_solves": promoted_solves,
        "elapsed_s": elapsed,
    }
    core.save_checkpoint_atomic(out_path, payload)
    print(
        f"  [DONE UB] {case:30s}: n_k={len(k_entries)} (full={len(full_k)}, s_excl={len(solve_exclusions)}, "
        f"in_excl={len(inertia_exclusions)}, prom={len(promoted_solves)}) | "
        f"U_lo={ub_lo_hist:.10f} (du={payload['lo']['dub_signed']:+.2e} +/- {payload['lo']['u_idx']:.2e}) | "
        f"U_hi={ub_hi_hist:.10f} (du={payload['hi']['dub_signed']:+.2e} +/- {payload['hi']['u_idx']:.2e}) | t={elapsed:.1f}s",
        flush=True,
    )
    return payload


def main():
    t0 = time.perf_counter()
    UB_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Stage 4b: Exact Multi-Level Conforming Upper-Bound Certification ===", flush=True)
    exact_cases: list[tuple[str, str]] = []
    for c in arch.V1C_CASES:
        if arch.load_case_archive(c)["model"] == "exact":
            exact_cases.append(("W4", c))
    for _, c, _ in arch.W3_CASES:
        if arch.load_case_archive(c)["model"] == "exact":
            exact_cases.append(("W3", c))

    results = {}
    for strat, case in exact_cases:
        results[case] = certify_case_ub(strat, case)

    summary = {
        "stage": "Stage4b_UB_Multilevel",
        "n_cases": len(results),
        "all_resolved": all(r["competing_k_resolved"] for r in results.values()),
        "total_inertia_exclusions": sum(r["n_excluded_by_sylvester_inertia"] for r in results.values()),
        "total_promoted_solves": sum(r["n_promoted_solves"] for r in results.values()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cases": {
            c: {
                "n_k_union": r["n_k_union"],
                "ub_lo_hist": r["lo"]["ub_hist"],
                "ub_lo_cert": r["lo"]["ub_cert"],
                "dub_lo_signed": r["lo"]["dub_signed"],
                "u_idx_lo": r["lo"]["u_idx"],
                "ub_hi_hist": r["hi"]["ub_hist"],
                "ub_hi_cert": r["hi"]["ub_cert"],
                "dub_hi_signed": r["hi"]["dub_signed"],
                "u_idx_hi": r["hi"]["u_idx"],
                "n_inertia_excluded": r["n_excluded_by_sylvester_inertia"],
                "n_promoted": r["n_promoted_solves"],
            }
            for c, r in results.items()
        },
    }
    core.save_checkpoint_atomic(UB_DIR / "ub_multilevel_summary.json", summary)
    print(f"\n=== Stage 4b complete in {summary['elapsed_s']:.1f}s (all_resolved={summary['all_resolved']}) ===", flush=True)


if __name__ == "__main__":
    main()
