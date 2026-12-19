"""Pre-outcome deterministic sampler for the fresh 9-cell prospective cube-and-bar cohort (F01-F09).

Strictly excludes ALL prior certified/FE/held-out/engineering/T08 cells (Tier 1), ALL prior
repository/task cells including T08 (Tier 2), ALL 554 coarse atlas grid points (Tier 3), and
maintains Tier 4 pairwise separation among F01-F09. Zero FE or checker outcomes are computed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

WORK_DIR = Path(__file__).resolve().parents[2]
T08_DIR = WORK_DIR / "tasks" / "T08"
X01_DIR = WORK_DIR / "tasks" / "X0_1"
REPO_ROOT = WORK_DIR.parents[2]

sys.path.insert(0, str(T08_DIR))
import run_stage0 as s0_t08  # noqa: E402


def load_catalogs_including_t08():
    res_dir = REPO_ROOT / "results"
    cert_dirs = [
        res_dir / "g2",
        res_dir / "verification" / "dolfinx" / "inputs",
        res_dir / "verification" / "indep",
        res_dir / "verification" / "v21_heldout",
        res_dir / "verification" / "v3" / "certs",
        res_dir / "verification" / "v11",
        res_dir / "verification" / "v12",
        res_dir / "verification" / "v14" / "certs",
        res_dir / "verification" / "v15",
        res_dir / "verification" / "v16",
        res_dir / "bench",
    ]
    u_cert: set[tuple[float, float]] = set()
    for d in cert_dirs:
        s0_t08._scan_json_dir(d, u_cert, include_jsonl=False)
    atlas_dir = res_dir / "atlas"
    if atlas_dir.exists():
        for p in atlas_dir.glob("*.json"):
            try:
                s0_t08._collect_cw_from_obj(json.loads(p.read_text(encoding="utf-8")), u_cert)
            except Exception:
                pass
    # Include ALL upstream tasks INCLUDING T08, excluding ONLY X0_1 itself!
    s0_t08._scan_json_dir(WORK_DIR / "tasks", u_cert, exclude_substrings=("tasks/X0_1",), include_jsonl=False)

    u_all: set[tuple[float, float]] = set(u_cert)
    s0_t08._scan_json_dir(res_dir, u_all, exclude_substrings=("results/atlas/atlas_nu",), include_jsonl=False)
    s0_t08._scan_json_dir(REPO_ROOT / "bench", u_all, include_jsonl=False)
    s0_t08._scan_json_dir(REPO_ROOT / "tests", u_all, include_jsonl=False)
    s0_t08._scan_json_dir(WORK_DIR / "tasks", u_all, exclude_substrings=("tasks/X0_1",), include_jsonl=False)

    atlas_by_nu: dict[float, list[dict[str, Any]]] = {}
    u_atlas_set: set[tuple[float, float]] = set()
    for nu_str, nu_val in [("0.3", 0.30), ("0.342", 0.342), ("0.39", 0.39)]:
        ap = atlas_dir / f"atlas_nu{nu_str}.jsonl"
        rows = []
        if ap.exists():
            with open(ap, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sp = rec.get("spec") if isinstance(rec.get("spec"), dict) else rec
                    if sp.get("kind") == "cube_bars":
                        rows.append(rec)
                        p = sp.get("params") or {}
                        if "c" in p and "w" in p:
                            u_atlas_set.add((round(float(p["c"]), 6), round(float(p["w"]), 6)))
        atlas_by_nu[nu_val] = rows
    return sorted(u_cert), sorted(u_all), sorted(u_atlas_set), atlas_by_nu


def build_atlas_grid_lookup(atlas_by_nu):
    grids = {}
    for nu, rows in atlas_by_nu.items():
        pts = {}
        cs, ws = set(), set()
        for r in rows:
            sp = r.get("spec") if isinstance(r.get("spec"), dict) else r
            p = sp.get("params") or {}
            c, w = round(float(p["c"]), 6), round(float(p["w"]), 6)
            cs.add(c); ws.add(w)
            # Extract band 6-7 relative gap width from atlas row
            rel = 0.0
            gaps = r.get("gaps") or []
            for g in gaps:
                if g.get("below_band") == 6:
                    rel = max(rel, float(g.get("rel", g.get("rel_width", 0.0))))
            if rel == 0.0 and r.get("best_gap") and r["best_gap"].get("below_band") == 6:
                rel = float(r["best_gap"].get("rel_width", 0.0))
            pts[(c, w)] = rel
        grids[nu] = (sorted(cs), sorted(ws), pts)
    return grids


def min_bracketing_atlas_rel(c: float, w: float, grid_tuple) -> float:
    cs, ws, pts = grid_tuple
    c_lo = max((x for x in cs if x <= c), default=None)
    c_hi = min((x for x in cs if x >= c), default=None)
    w_lo = max((x for x in ws if x <= w), default=None)
    w_hi = min((x for x in ws if x >= w), default=None)
    if None in (c_lo, c_hi, w_lo, w_hi):
        return 0.0
    corners = [(c_lo, w_lo), (c_lo, w_hi), (c_hi, w_lo), (c_hi, w_hi)]
    return min(pts.get(pt, 0.0) for pt in corners)


def ar_max(c: float, w: float) -> float:
    segs = [w, (1.0 - c) / 4.0, (c - w) / 2.0]
    if min(segs) <= 0:
        return 999.0
    return max(segs) / min(segs)


def exact_vol(c: float, w: float) -> float:
    return c**3 + 3.0 * (w**2) * (1.0 - c)


def main():
    u_cert, u_all, u_atlas, atlas_by_nu = load_catalogs_including_t08()
    grids = build_atlas_grid_lookup(atlas_by_nu)
    print(f"Exclusion catalogs loaded: |U_cert|={len(u_cert)}, |U_all|={len(u_all)}, |U_atlas|={len(u_atlas)}")

    rng = np.random.default_rng(20261218)
    slots = [
        ("F01", "S1_below", (0.0605, 0.0710), 0.30,  "316L"),
        ("F02", "S1_below", (0.0605, 0.0710), 0.342, "Ti6Al4V"),
        ("F03", "S1_below", (0.0605, 0.0710), 0.39,  "PA12"),
        ("F04", "S2_above", (0.0755, 0.0860), 0.30,  "316L"),
        ("F05", "S2_above", (0.0755, 0.0860), 0.342, "Ti6Al4V"),
        ("F06", "S2_above", (0.0755, 0.0860), 0.39,  "PA12"),
        ("F07", "S3_thick", (0.1055, 0.2095), 0.30,  "316L"),
        ("F08", "S3_thick", (0.1055, 0.2095), 0.342, "Ti6Al4V"),
        ("F09", "S3_thick", (0.1055, 0.2095), 0.39,  "PA12"),
    ]
    selected = []
    for cid, strat, (w_lo, w_hi), nu, mat in slots:
        found = None
        for _ in range(200000):
            c = round(float(rng.uniform(0.34, 0.80)), 4)
            w = round(float(rng.uniform(w_lo, w_hi)), 4)
            if not (w <= c - 0.04):
                continue
            ar = ar_max(c, w)
            if ar > 5.5:
                continue
            rel = min_bracketing_atlas_rel(c, w, grids[nu])
            if rel < 0.45:
                continue
            # Tier 1
            d_cert = min(max(abs(c - c2), abs(w - w2)) for c2, w2 in u_cert)
            if d_cert < 0.020:
                continue
            # Tier 2
            d_all = min(max(abs(c - c2) / 0.015, abs(w - w2) / 0.004) for c2, w2 in u_all)
            if d_all < 1.0:
                continue
            # Tier 3
            d_atl = min(max(abs(c - c2) / 0.003, abs(w - w2) / 0.002) for c2, w2 in u_atlas)
            if d_atl < 1.0:
                continue
            # Tier 4 pairwise among selected
            ok4 = True
            for s in selected:
                dc, dw = abs(c - s["c"]), abs(w - s["w"])
                if (dc < 0.030 and dw < 0.006) or math.hypot(dc, 4.0 * dw) < 0.040:
                    ok4 = False
                    break
            if not ok4:
                continue
            found = {
                "cell_id": cid, "stratum": strat, "c": c, "w": w, "nu": nu, "material": mat,
                "w_times_40_vox": round(w * 40.0, 4), "rho_feat": round(w * 40.0 / 3.0, 4),
                "exact_vol": round(exact_vol(c, w), 5), "ar_max": round(ar, 2),
                "h_bar_m4": round(w / 4.0, 5), "min_atlas_rel": round(rel, 3),
                "d_cert": round(d_cert, 4), "d_all_mult": round(d_all, 2), "d_atl_mult": round(d_atl, 2),
            }
            break
        if found is None:
            raise RuntimeError(f"Could not find feasible slot for {cid} ({strat}, {mat})")
        selected.append(found)

    min_pair = min(
        math.hypot(selected[i]["c"] - selected[j]["c"], 4.0 * (selected[i]["w"] - selected[j]["w"]))
        for i in range(len(selected)) for j in range(i + 1, len(selected))
    )
    print(f"\nSelected 9/9 fresh cells (zero infeasibilities; min pairwise scaled dist = {min_pair:.4f}):")
    for s in selected:
        print(f"  {s['cell_id']} ({s['stratum']:<8}): c={s['c']:.4f} w={s['w']:.4f} nu={s['nu']:<5} ({s['material']:<7}) "
              f"vox={s['w_times_40_vox']:.3f} rho={s['rho_feat']:.4f} AR={s['ar_max']:.2f} "
              f"rel={s['min_atlas_rel']:.3f} d_cert={s['d_cert']:.4f} d_all={s['d_all_mult']:.2f}x d_atl={s['d_atl_mult']:.2f}x")
    out = {
        "n_cells": len(selected),
        "rng_seed": 20261218,
        "catalog_sizes": {"U_cert": len(u_cert), "U_all": len(u_all), "U_atlas": len(u_atlas)},
        "min_pairwise_scaled_dist": round(min_pair, 6),
        "cells": selected,
    }
    (X01_DIR / "fresh_cohort_preview.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
