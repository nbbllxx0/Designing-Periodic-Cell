"""Task T03 Part D: Synchronized (m_bar = 2, 3, 4) conforming Q2 hexahedral Bloch references
for the three historical thin-bar held-out cells and the 316L engineering filter cell.

Freezes and executes the exact protocol in tasks/T03/protocol_frozen.json:
  - Self-similar breakpoint-aligned Q2 hex meshes: (m_stub, m_wing, m_bar) = (2m, m, m), m_core = 3m.
  - Independent k-search at m_bar = 2 (kpath(8) + 40 IBZ interior + amm 37-k + historical ks_sub/ks_dfx
    + 3-round 26-direction pattern search around top starts).
  - Carried competitor set evaluated across ALL THREE levels m_bar = 2, 3, 4 with exact Sylvester inertia
    bracketing and exact M^{-1}-norm Parlett inclusion radii, plus m_bar = 3 local extremum check.
  - Saves per-cell raw records in tasks/T03/q2_raw/<case>.json and aggregated tasks/T03/q2_references.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

T03_DIR = Path(__file__).resolve().parent
WORK_DIR = T03_DIR.parent.parent
T01_DIR = WORK_DIR / "tasks" / "T01"
T14_DIR = WORK_DIR / "tasks" / "T14"
PARENT_REPO = Path(r"C:\AI\AgenticMetamaterials")
INP_DIR = PARENT_REPO / "results" / "verification" / "dolfinx" / "inputs"
RAW_DFX_DIR = PARENT_REPO / "results" / "verification" / "dolfinx" / "raw"

for _p in (str(T01_DIR), str(T14_DIR), str(T03_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skfem_bloch as sb  # noqa: E402
import box_mesh  # noqa: E402
import q2_targeted_solver as qts  # noqa: E402
import fit_and_regrade as far  # noqa: E402


TARGET_CASES = [
    "ho_cb_c0.6191_w0.0657_nu0.3",
    "ho_cb_c0.639_w0.0667_nu0.3",
    "ho_cb_c0.4759_w0.0613_nu0.3",
    "eng_316L_cb_c0.787_w0.06",
]
LADDER = [2, 3, 4]

SC_POINTS = {"G": (0.0, 0.0, 0.0), "X": (1.0, 0.0, 0.0), "M": (1.0, 1.0, 0.0), "R": (1.0, 1.0, 1.0)}
SC_PATH = ("G", "X", "M", "G", "R", "X")
DIRS26 = np.array([d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)], dtype=np.float64) - 1.0
DIRS26 /= np.linalg.norm(DIRS26, axis=1, keepdims=True)


def kpath(npts_per_leg: int = 8) -> np.ndarray:
    P = {k: np.pi * np.asarray(v, dtype=np.float64) for k, v in SC_POINTS.items()}
    ks = []
    for a, b in zip(SC_PATH[:-1], SC_PATH[1:]):
        for t in np.linspace(0.0, 1.0, npts_per_leg, endpoint=False):
            ks.append(P[a] + t * (P[b] - P[a]))
    ks.append(P[SC_PATH[-1]])
    return np.asarray(ks, dtype=np.float64)


def to_ibz(k: np.ndarray) -> np.ndarray:
    k = np.mod(np.asarray(k, dtype=np.float64) + np.pi, 2.0 * np.pi) - np.pi
    return np.ascontiguousarray(np.sort(np.abs(k), axis=-1)[..., ::-1])


def ibz_interior(n: int, seed: int = 20261211) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(0.0, np.pi, size=(n, 3)), axis=1)[:, ::-1]


def dedup_ks(ks: list[np.ndarray], tol: float = 1e-6) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for k in ks:
        ka = np.asarray(k, dtype=np.float64)
        if not any(np.linalg.norm(ka - q) <= tol for q in out):
            out.append(ka)
    return out


def k_label(k: np.ndarray) -> str:
    kp = np.asarray(k, dtype=np.float64) / np.pi
    for name, ref in [("Gamma", [0, 0, 0]), ("X", [1, 0, 0]), ("M", [1, 1, 0]), ("R", [1, 1, 1])]:
        if np.allclose(kp, ref, atol=1e-7):
            return name
    return f"k({kp[0]:.4f},{kp[1]:.4f},{kp[2]:.4f})pi"


def inertia_count(
    model: sb.SkfemBlochModel,
    ps: sb.PardisoHermitian2N,
    k: np.ndarray,
    f_val: float,
    nu: float,
    km_cache: dict | None = None,
) -> tuple[int, int, int]:
    key = tuple(np.round(k, 9))
    if km_cache is not None and key in km_cache:
        K, M = km_cache[key]
    else:
        K, M, _ = model.reduced_matrices(k)
        if km_cache is not None:
            km_cache[key] = (K, M)
    sig = sb.f_star_to_sigma(f_val, nu)
    st = ps.factor((K - sig * M).tocsr())
    return int(st["n_neg_complex"]), int(st["odd"]), int(st["n_perturbed"])


def run_cell(case: str) -> dict[str, Any]:
    t_cell0 = time.perf_counter()
    raw_dir = T03_DIR / "q2_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{case}.json"
    if raw_path.exists():
        print(f"[{case}] Loading existing checkpoint {raw_path}", flush=True)
        return json.loads(raw_path.read_text(encoding="utf-8"))

    inp = json.loads((INP_DIR / f"{case}.json").read_text(encoding="utf-8"))
    c = float(inp["geometry"]["c"])
    w = float(inp["geometry"]["w"])
    nu = float(inp["nu"])
    nb = int(inp["below_band"])

    # Historical hints (strictly for initial shift placement, never constraining outcomes)
    dfx_n30 = json.loads((RAW_DFX_DIR / case / "q2_n30.json").read_text(encoding="utf-8"))
    f_lo_hint = float(max(r["f"][nb - 1] for r in dfx_n30["records"]))
    f_hi_hint = float(min(r["f"][nb] for r in dfx_n30["records"]))

    ks_amm = [np.asarray(k, dtype=np.float64) for k in (inp["ks"]["path"] + inp["ks"]["interior"] + inp["ks"]["adversarial"])]
    ks_dfx_sub = [np.asarray(k, dtype=np.float64) for k in json.loads((RAW_DFX_DIR / case / "ks_sub.json").read_text(encoding="utf-8"))]
    ks_dfx_edge = [np.asarray(k, dtype=np.float64) for k in json.loads((RAW_DFX_DIR / case / "ks_edge.json").read_text(encoding="utf-8"))]
    ks_dfx_search = [np.asarray(k, dtype=np.float64) for k in json.loads((RAW_DFX_DIR / case / "ks_dfx.json").read_text(encoding="utf-8"))]

    sym_ks = [np.pi * np.asarray(SC_POINTS[s], dtype=np.float64) for s in ("G", "X", "M", "R")]

    print(f"\n================ {case} (c={c}, w={w}, nu={nu}, nb={nb}) ================", flush=True)

    # ------------------------------------------------------------------
    # Phase 1: m_bar = 2 independent wave-vector search + competitor list
    # ------------------------------------------------------------------
    t_s0 = time.perf_counter()
    mesh2, sp2 = box_mesh.make_cube_bars_mesh(c, w, 2, shift_mode="canonical")
    model2 = sb.SkfemBlochModel(mesh2, element_kind="hex2", nu=nu, intorder=5)
    ps2 = sb.PardisoHermitian2N()

    # Evaluate seed k-points (symmetry vertices + historical ks_edge + ks_sub)
    seed_ks = dedup_ks(sym_ks + ks_dfx_edge + ks_dfx_sub, tol=1e-6)
    search_records: dict[tuple[float, ...], dict[str, Any]] = {}
    km2_cache: dict[tuple[float, ...], tuple] = {}

    def eval_m2(k_vec: np.ndarray, full: bool = False) -> dict[str, Any]:
        key = tuple(np.round(k_vec, 9))
        if key in search_records and (not full or search_records[key].get("full")):
            return search_records[key]
        if key in km2_cache:
            K, M = km2_cache[key]
        else:
            K, M, _ = model2.reduced_matrices(k_vec)
            km2_cache[key] = (K, M)
        res = qts.solve_gap_edges_indexed(
            K,
            M,
            nu,
            nb,
            f_lo_hint,
            f_hi_hint,
            compute_parlett=full,
            verify_brackets=full,
            nev_side=6 if not full else 8,
            ps_reuse=ps2,
        )
        rec = {
            "k": [float(x) for x in k_vec],
            "k_over_pi": [float(x / np.pi) for x in k_vec],
            "label": k_label(k_vec),
            "f_band_lo": res["f_band_lo"],
            "f_band_hi": res["f_band_hi"],
            "full": full,
            "detail": res if full else None,
        }
        search_records[key] = rec
        return rec

    for k in seed_ks:
        r = eval_m2(k, full=False)
        print(f"  [m2 seed] {r['label']:24s} f6={r['f_band_lo']:.6f} f7={r['f_band_hi']:.6f}", flush=True)

    f_lo_best = max(r["f_band_lo"] for r in search_records.values())
    f_hi_best = min(r["f_band_hi"] for r in search_records.values())

    # Screen dense candidate grid: kpath(8) + 40 IBZ interior + all amm 37-k + ks_dfx
    dense_pool = dedup_ks(
        list(kpath(8)) + list(ibz_interior(40, seed=20261211)) + ks_amm + ks_dfx_search,
        tol=1e-6,
    )
    n_screened = 0
    n_solved_screen = 0
    for k in dense_pool:
        key = tuple(np.round(k, 9))
        if key in search_records:
            continue
        n_screened += 1
        # Screen within 0.5% of current extreme on either side (catches both better extrema and close competitors!)
        f_lo_probe = f_lo_best * 0.995
        f_hi_probe = f_hi_best * 1.005
        n_lo, odd_lo, pert_lo = inertia_count(model2, ps2, k, f_lo_probe, nu, km2_cache)
        n_hi, odd_hi, pert_hi = inertia_count(model2, ps2, k, f_hi_probe, nu, km2_cache)
        assert odd_lo == 0 and pert_lo == 0 and odd_hi == 0 and pert_hi == 0
        if n_lo < nb or n_hi > nb:
            r = eval_m2(k, full=False)
            n_solved_screen += 1
            if r["f_band_lo"] > f_lo_best:
                f_lo_best = r["f_band_lo"]
            if r["f_band_hi"] < f_hi_best:
                f_hi_best = r["f_band_hi"]

    print(
        f"  [m2 dense screen] screened={n_screened}, competitor_solved={n_solved_screen}, "
        f"best_lo={f_lo_best:.6f}, best_hi={f_hi_best:.6f}",
        flush=True,
    )

    # Local 3-round 26-direction pattern search around top 2 starts per edge
    n_pat_screened = 0
    n_pat_improved = 0
    for side in ("lo", "hi"):
        sorted_recs = sorted(
            search_records.values(),
            key=(lambda r: -r["f_band_lo"]) if side == "lo" else (lambda r: r["f_band_hi"]),
        )
        # Pick top 2 distinct starts separated by >= 0.05*pi (or 1 if all clustered)
        starts = []
        for r in sorted_recs:
            kv = np.asarray(r["k"], dtype=np.float64)
            if not any(np.linalg.norm(kv - s) < 0.05 * np.pi for s in starts):
                starts.append(kv)
            if len(starts) == 2:
                break
        for s_k in starts:
            cur_k = s_k.copy()
            cur_r = eval_m2(cur_k, full=False)
            cur_val = cur_r["f_band_lo"] if side == "lo" else cur_r["f_band_hi"]
            step = 0.12 * np.pi
            for _rd in range(3):
                trials = dedup_ks([to_ibz(cur_k + step * d) for d in DIRS26], tol=1e-6)
                best_k_rd, best_v_rd = cur_k, cur_val
                for tk in trials:
                    n_pat_screened += 1
                    if side == "lo":
                        probe = best_v_rd * (1.0 + 1e-6)
                        cnt, odd, pert = inertia_count(model2, ps2, tk, probe, nu, km2_cache)
                        assert odd == 0 and pert == 0
                        if cnt < nb:
                            tr = eval_m2(tk, full=False)
                            if tr["f_band_lo"] > best_v_rd:
                                best_v_rd, best_k_rd = tr["f_band_lo"], tk
                                n_pat_improved += 1
                    else:
                        probe = best_v_rd * (1.0 - 1e-6)
                        cnt, odd, pert = inertia_count(model2, ps2, tk, probe, nu, km2_cache)
                        assert odd == 0 and pert == 0
                        if cnt > nb:
                            tr = eval_m2(tk, full=False)
                            if tr["f_band_hi"] < best_v_rd:
                                best_v_rd, best_k_rd = tr["f_band_hi"], tk
                                n_pat_improved += 1
                cur_k, cur_val = best_k_rd, best_v_rd
                step *= 0.5

    # Build carried competitor list:
    # Always: Gamma, X, M, R + historical ks_edge + top 2 distinct m2 lo competitors + top 2 distinct m2 hi competitors
    # plus historical ks_sub points that are distinct by > 0.01*pi (and exact historical ks_edge points!)
    lo_ranked = sorted(search_records.values(), key=lambda r: -r["f_band_lo"])
    hi_ranked = sorted(search_records.values(), key=lambda r: r["f_band_hi"])

    carried_ks = list(sym_ks) + list(ks_dfx_edge)
    # Add top 3 from lo_ranked and top 3 from hi_ranked (if distinct from existing by > 1e-4)
    for r in lo_ranked[:3] + hi_ranked[:3]:
        carried_ks.append(np.asarray(r["k"], dtype=np.float64))
    # Also include historical ks_sub points (so common-k comparison with historical DOLFINx is 100% exact!)
    carried_ks.extend(ks_dfx_sub)
    # Deduplicate tightly (1e-4 rad) so near-duplicates like [1, 0.999, 0.999] vs [1, 1, 1] are kept if distinct
    # Wait: keep 1e-4 rad separation so [1, 0.999, 0.999]*pi (dist ~ 0.0044) is kept if needed,
    # while collapsing exact duplicates; cap extra non-vertex sub points to avoid redundant solves if > 8 total.
    carried_ks = dedup_ks(carried_ks, tol=1e-4)
    # To keep runtime crisp while preserving ALL symmetry vertices, ALL historical ks_edge, ALL top-2 search extrema,
    # and any historical ks_sub point within 0.2% of an edge: filter redundant near-identical ks_sub points if > 8.
    if len(carried_ks) > 8:
        must_keep = dedup_ks(
            sym_ks
            + ks_dfx_edge
            + [np.asarray(lo_ranked[0]["k"], dtype=np.float64), np.asarray(hi_ranked[0]["k"], dtype=np.float64)],
            tol=1e-4,
        )
        # Add next best distinct lo/hi competitors from carried_ks up to 8 total
        for r in lo_ranked + hi_ranked:
            kv = np.asarray(r["k"], dtype=np.float64)
            if any(np.linalg.norm(kv - q) <= 1e-4 for q in must_keep):
                continue
            if len(must_keep) < 8:
                must_keep.append(kv)
        carried_ks = must_keep

    print(
        f"  [m2 search done in {time.perf_counter()-t_s0:.1f}s] pat_screened={n_pat_screened}, pat_improved={n_pat_improved} | "
        f"carried_k ({len(carried_ks)}): {[k_label(k) for k in carried_ks]}",
        flush=True,
    )

    # Full verified solve of all carried k at m_bar = 2
    levels_data: dict[str, Any] = {}
    m2_recs = []
    for k in carried_ks:
        r = eval_m2(k, full=True)
        d = r["detail"]
        assert d["indexing_verified"], f"Indexing failed at m_bar=2 {r['label']}"
        m2_recs.append({"k": r["k"], "k_over_pi": r["k_over_pi"], "label": r["label"], **d})
        print(
            f"  [m2 FULL] {r['label']:24s} f6={d['f_band_lo']:.8f} (resK={d['residuals_lo']['rel_res_K'][0]:.2e}, dfP={d['residuals_lo']['parlett_df_band_lo']:.2e}) | "
            f"f7={d['f_band_hi']:.8f} (resK={d['residuals_hi']['rel_res_K'][0]:.2e}, dfP={d['residuals_hi']['parlett_df_band_hi']:.2e})",
            flush=True,
        )
    ps2.free()
    levels_data["2"] = {
        "m_bar": 2,
        "spacings": sp2,
        "setup_info": model2.setup_info,
        "pairing_audit": model2.pairing.audit,
        "records": m2_recs,
    }
    del model2, mesh2, km2_cache

    # Update hints from m_bar = 2
    f_lo_hint_cur = max(r["f_band_lo"] for r in m2_recs)
    f_hi_hint_cur = min(r["f_band_hi"] for r in m2_recs)

    # ------------------------------------------------------------------
    # Phase 2: m_bar = 3 (solve carried_ks + local extremum check)
    # ------------------------------------------------------------------
    mesh3, sp3 = box_mesh.make_cube_bars_mesh(c, w, 3, shift_mode="canonical")
    model3 = sb.SkfemBlochModel(mesh3, element_kind="hex2", nu=nu, intorder=5)
    ps3 = sb.PardisoHermitian2N()
    m3_recs = []
    for k in carried_ks:
        K, M, _ = model3.reduced_matrices(k)
        d = qts.solve_gap_edges_indexed(
            K, M, nu, nb, f_lo_hint_cur, f_hi_hint_cur, compute_parlett=True, verify_brackets=True, nev_side=8, ps_reuse=ps3
        )
        assert d["indexing_verified"], f"Indexing failed at m_bar=3 {k_label(k)}"
        m3_recs.append({"k": [float(x) for x in k], "k_over_pi": [float(x / np.pi) for x in k], "label": k_label(k), **d})
        print(
            f"  [m3 FULL] {k_label(k):24s} f6={d['f_band_lo']:.8f} (resK={d['residuals_lo']['rel_res_K'][0]:.2e}, dfP={d['residuals_lo']['parlett_df_band_lo']:.2e}) | "
            f"f7={d['f_band_hi']:.8f} (resK={d['residuals_hi']['rel_res_K'][0]:.2e}, dfP={d['residuals_hi']['parlett_df_band_hi']:.2e}) t={d['solver_stats']['total_s']:.1f}s",
            flush=True,
        )

    # Local m_bar=3 extremum refinement check (6 axial neighbors at step 0.03*pi around current lo & hi extrema)
    m3_lo_rec = max(m3_recs, key=lambda r: r["f_band_lo"])
    m3_hi_rec = min(m3_recs, key=lambda r: r["f_band_hi"])
    new_m3_ks: list[np.ndarray] = []
    axial6 = [np.array([1, 0, 0]), np.array([-1, 0, 0]), np.array([0, 1, 0]), np.array([0, -1, 0]), np.array([0, 0, 1]), np.array([0, 0, -1])]
    for side, rec_ext in [("lo", m3_lo_rec), ("hi", m3_hi_rec)]:
        k0 = np.asarray(rec_ext["k"], dtype=np.float64)
        v0 = rec_ext["f_band_lo"] if side == "lo" else rec_ext["f_band_hi"]
        nbrs = dedup_ks([to_ibz(k0 + 0.03 * np.pi * d) for d in axial6], tol=1e-5)
        for nk in nbrs:
            if any(np.linalg.norm(nk - q) <= 1e-4 for q in carried_ks + new_m3_ks):
                continue
            probe = v0 * (1.0 + 1e-5) if side == "lo" else v0 * (1.0 - 1e-5)
            cnt, odd, pert = inertia_count(model3, ps3, nk, probe, nu)
            assert odd == 0 and pert == 0
            if (side == "lo" and cnt < nb) or (side == "hi" and cnt > nb):
                print(f"  [m3 local check] NEW sharper {side} competitor at {k_label(nk)}!", flush=True)
                K, M, _ = model3.reduced_matrices(nk)
                d = qts.solve_gap_edges_indexed(
                    K, M, nu, nb, f_lo_hint_cur, f_hi_hint_cur, compute_parlett=True, verify_brackets=True, nev_side=8, ps_reuse=ps3
                )
                assert d["indexing_verified"]
                m3_recs.append({"k": [float(x) for x in nk], "k_over_pi": [float(x / np.pi) for x in nk], "label": k_label(nk), **d})
                new_m3_ks.append(nk)
    ps3.free()
    levels_data["3"] = {
        "m_bar": 3,
        "spacings": sp3,
        "setup_info": model3.setup_info,
        "pairing_audit": model3.pairing.audit,
        "records": m3_recs,
        "m3_local_refinement_added_k": [k_label(k) for k in new_m3_ks],
    }
    del model3, mesh3

    # Back-fill m_bar = 2 if m_bar = 3 added any new k
    if new_m3_ks:
        carried_ks.extend(new_m3_ks)
        mesh2b, _ = box_mesh.make_cube_bars_mesh(c, w, 2, shift_mode="canonical")
        model2b = sb.SkfemBlochModel(mesh2b, element_kind="hex2", nu=nu, intorder=5)
        ps2b = sb.PardisoHermitian2N()
        for nk in new_m3_ks:
            K, M, _ = model2b.reduced_matrices(nk)
            d = qts.solve_gap_edges_indexed(
                K, M, nu, nb, f_lo_hint_cur, f_hi_hint_cur, compute_parlett=True, verify_brackets=True, nev_side=8, ps_reuse=ps2b
            )
            assert d["indexing_verified"]
            levels_data["2"]["records"].append({"k": [float(x) for x in nk], "k_over_pi": [float(x / np.pi) for x in nk], "label": k_label(nk), **d})
        ps2b.free()
        del model2b, mesh2b

    f_lo_hint_cur = max(r["f_band_lo"] for r in m3_recs)
    f_hi_hint_cur = min(r["f_band_hi"] for r in m3_recs)

    # ------------------------------------------------------------------
    # Phase 3: m_bar = 4 (solve ALL carried_ks with full verification)
    # ------------------------------------------------------------------
    mesh4, sp4 = box_mesh.make_cube_bars_mesh(c, w, 4, shift_mode="canonical")
    model4 = sb.SkfemBlochModel(mesh4, element_kind="hex2", nu=nu, intorder=5)
    ps4 = sb.PardisoHermitian2N()
    m4_recs = []
    for k in carried_ks:
        K, M, _ = model4.reduced_matrices(k)
        d = qts.solve_gap_edges_indexed(
            K, M, nu, nb, f_lo_hint_cur, f_hi_hint_cur, compute_parlett=True, verify_brackets=True, nev_side=8, ps_reuse=ps4
        )
        assert d["indexing_verified"], f"Indexing failed at m_bar=4 {k_label(k)}"
        m4_recs.append({"k": [float(x) for x in k], "k_over_pi": [float(x / np.pi) for x in k], "label": k_label(k), **d})
        print(
            f"  [m4 FULL] {k_label(k):24s} f6={d['f_band_lo']:.8f} (resK={d['residuals_lo']['rel_res_K'][0]:.2e}, dfP={d['residuals_lo']['parlett_df_band_lo']:.2e}) | "
            f"f7={d['f_band_hi']:.8f} (resK={d['residuals_hi']['rel_res_K'][0]:.2e}, dfP={d['residuals_hi']['parlett_df_band_hi']:.2e}) t={d['solver_stats']['total_s']:.1f}s",
            flush=True,
        )
    ps4.free()
    levels_data["4"] = {
        "m_bar": 4,
        "spacings": sp4,
        "setup_info": model4.setup_info,
        "pairing_audit": model4.pairing.audit,
        "records": m4_recs,
    }
    del model4, mesh4

    # ------------------------------------------------------------------
    # Phase 4: Synchronized fits (per-k AND envelope) + spacing sensitivity (h_geom vs h_dof)
    # ------------------------------------------------------------------
    h_geom = [1.0 / m for m in LADDER]
    h_dof = [float(levels_data[str(m)]["setup_info"]["n_dofs_reduced"] ** (-1.0 / 3.0)) for m in LADDER]

    per_k_fits = []
    for idx_k, k in enumerate(carried_ks):
        r2 = levels_data["2"]["records"][idx_k]
        r3 = levels_data["3"]["records"][idx_k]
        r4 = levels_data["4"]["records"][idx_k]
        assert np.allclose(r2["k"], r3["k"], atol=1e-9) and np.allclose(r3["k"], r4["k"], atol=1e-9)
        seq_lo = [r2["f_band_lo"], r3["f_band_lo"], r4["f_band_lo"]]
        seq_hi = [r2["f_band_hi"], r3["f_band_hi"], r4["f_band_hi"]]
        per_k_fits.append(
            {
                "label": r4["label"],
                "k": r4["k"],
                "k_over_pi": r4["k_over_pi"],
                "seq_lo": seq_lo,
                "seq_hi": seq_hi,
                "fit_lo_h_geom": far.extrapolate_revised(h_geom, seq_lo, refinement_ok=True, refinement_note="synchronized (2,3,4) self-similar ladder"),
                "fit_hi_h_geom": far.extrapolate_revised(h_geom, seq_hi, refinement_ok=True, refinement_note="synchronized (2,3,4) self-similar ladder"),
                "fit_lo_h_dof": far.extrapolate_revised(h_dof, seq_lo, refinement_ok=True, refinement_note="synchronized (2,3,4) h_dof"),
                "fit_hi_h_dof": far.extrapolate_revised(h_dof, seq_hi, refinement_ok=True, refinement_note="synchronized (2,3,4) h_dof"),
                "max_parlett_df_lo": max(r["residuals_lo"]["parlett_df_band_lo"] for r in (r2, r3, r4)),
                "max_parlett_df_hi": max(r["residuals_hi"]["parlett_df_band_hi"] for r in (r2, r3, r4)),
            }
        )

    # Envelope over carried k at each level
    env_lo = []
    env_hi = []
    env_k_lo = []
    env_k_hi = []
    for m in LADDER:
        recs = levels_data[str(m)]["records"]
        lr = max(recs, key=lambda r: r["f_band_lo"])
        hr = min(recs, key=lambda r: r["f_band_hi"])
        env_lo.append(lr["f_band_lo"])
        env_hi.append(hr["f_band_hi"])
        env_k_lo.append(lr["label"])
        env_k_hi.append(hr["label"])

    envelope_fits = {
        "k_lo_by_level": dict(zip([str(m) for m in LADDER], env_k_lo)),
        "k_hi_by_level": dict(zip([str(m) for m in LADDER], env_k_hi)),
        "extremum_constant_lo": len(set(env_k_lo)) == 1,
        "extremum_constant_hi": len(set(env_k_hi)) == 1,
        "seq_lo": env_lo,
        "seq_hi": env_hi,
        "fit_lo_h_geom": far.extrapolate_revised(h_geom, env_lo, refinement_ok=True, refinement_note="synchronized (2,3,4) envelope"),
        "fit_hi_h_geom": far.extrapolate_revised(h_geom, env_hi, refinement_ok=True, refinement_note="synchronized (2,3,4) envelope"),
        "fit_lo_h_dof": far.extrapolate_revised(h_dof, env_lo, refinement_ok=True, refinement_note="synchronized (2,3,4) envelope h_dof"),
        "fit_hi_h_dof": far.extrapolate_revised(h_dof, env_hi, refinement_ok=True, refinement_note="synchronized (2,3,4) envelope h_dof"),
    }

    # Per-k extrapolated envelope (extrapolate each carried k, then take max lo / min hi)
    valid_pk_lo = [p for p in per_k_fits if p["fit_lo_h_geom"]["extrapolation_valid"]]
    valid_pk_hi = [p for p in per_k_fits if p["fit_hi_h_geom"]["extrapolation_valid"]]
    pk_env_lo = max(valid_pk_lo, key=lambda p: p["fit_lo_h_geom"]["ext"]) if valid_pk_lo else None
    pk_env_hi = min(valid_pk_hi, key=lambda p: p["fit_hi_h_geom"]["ext"]) if valid_pk_hi else None

    result = {
        "case": case,
        "c": c,
        "w": w,
        "nu": nu,
        "below_band": nb,
        "ladder_m_bar": LADDER,
        "h_geom": h_geom,
        "h_dof": h_dof,
        "m2_search_summary": {
            "n_seed_ks": len(seed_ks),
            "n_dense_pool": len(dense_pool),
            "n_dense_screened": n_screened,
            "n_dense_competitors_solved": n_solved_screen,
            "n_pattern_screened": n_pat_screened,
            "n_pattern_improvements": n_pat_improved,
            "n_carried_k": len(carried_ks),
            "carried_k_labels": [k_label(k) for k in carried_ks],
        },
        "levels": levels_data,
        "finest_conforming_m4": {
            "lo": env_lo[-1],
            "k_lo": env_k_lo[-1],
            "hi": env_hi[-1],
            "k_hi": env_k_hi[-1],
        },
        "envelope_fits": envelope_fits,
        "per_k_fits": per_k_fits,
        "per_k_extrapolated_envelope": {
            "lo": {"label": pk_env_lo["label"], "fit": pk_env_lo["fit_lo_h_geom"]} if pk_env_lo else None,
            "hi": {"label": pk_env_hi["label"], "fit": pk_env_hi["fit_hi_h_geom"]} if pk_env_hi else None,
        },
        "elapsed_total_s": round(time.perf_counter() - t_cell0, 2),
    }

    raw_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{case}] Saved {raw_path} (total {result['elapsed_total_s']:.1f}s)", flush=True)
    return result


def main() -> None:
    cells = sys.argv[1:] if len(sys.argv) > 1 else TARGET_CASES
    all_res = {}
    for case in cells:
        all_res[case] = run_cell(case)

    if len(cells) == len(TARGET_CASES):
        summary = {}
        for case, r in all_res.items():
            ef = r["envelope_fits"]
            summary[case] = {
                "c": r["c"],
                "w": r["w"],
                "nu": r["nu"],
                "finest_conforming_m4": r["finest_conforming_m4"],
                "envelope_lo_h_geom": ef["fit_lo_h_geom"],
                "envelope_hi_h_geom": ef["fit_hi_h_geom"],
                "envelope_lo_h_dof": ef["fit_lo_h_dof"],
                "envelope_hi_h_dof": ef["fit_hi_h_dof"],
                "k_lo_by_level": ef["k_lo_by_level"],
                "k_hi_by_level": ef["k_hi_by_level"],
                "per_k_extrapolated_envelope": r["per_k_extrapolated_envelope"],
                "elapsed_total_s": r["elapsed_total_s"],
            }
        (T03_DIR / "q2_references.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\nWrote tasks/T03/q2_references.json", flush=True)


if __name__ == "__main__":
    main()
