"""Task T11 confirmatory execution script: Physical-Unit Scaling, Cutoff, and Similarity Verification.

Follows work/tasks/T11/ANALYSIS_PLAN.md (frozen) strictly, read-only against amm v0.2.0 and results/.
Run strictly with:
  PYTHONDONTWRITEBYTECODE=1
  PYTHONPATH=C:/AI/AgenticMetamaterials
  AMM_DATA_DIR=C:/AI/AgenticMetamaterials/results/atlas
  C:/Users/nbbll/anaconda3/envs/amm/python.exe -B run_t11.py
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

# Enforce read-only repository paths and no bytecode
sys.dont_write_bytecode = True
REPO_ROOT = Path("C:/AI/AgenticMetamaterials")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("AMM_DATA_DIR", str(REPO_ROOT / "results" / "atlas"))

TASK_DIR = Path(__file__).resolve().parent
CKPT_DIR = TASK_DIR / "checkpoints"
SESS_DIR = TASK_DIR / "sessions"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SESS_DIR.mkdir(parents=True, exist_ok=True)

import amm  # noqa: E402, F401
from amm import bloch, bounds, certify as cf, geometry, tools, units  # noqa: E402

# Fixed baseline parameters from ANALYSIS_PLAN.md
DESIGN = {"kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}}
SPEC = {"family": "resonator", "kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}}
MATERIAL_NAME = "PA12"
MAT = units.MATERIALS[MATERIAL_NAME]
NU_S = float(MAT["nu"])
E_S = float(MAT["E"])
RHO_S = float(MAT["rho"])
C_T_PA12 = float(units.c_t(MAT))
E100_MIN_MPA = 60.0
ZERO_TOL_F = 1e-3
G_ACCEL = 9.80665
W_FIXED_N = 1800.0
DELTA_MAX_M = 0.25e-3
TILES = (6, 6, 6)
SIGMA_0_PA = W_FIXED_N / ((6 * 0.02) ** 2)


def log(msg: str) -> None:
    print(f"[T11 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def float64_ordered_int(v: float) -> int:
    bits = struct.unpack(">Q", struct.pack(">d", float(v)))[0]
    if bits & (1 << 63):
        return -(bits & ((1 << 63) - 1))
    return bits


def ulp_distance(x: float, ref: float) -> int:
    return float64_ordered_int(x) - float64_ordered_int(ref)


def rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


def fresh_session_dir(name: str) -> Path:
    d = SESS_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def extract_edges_with_physical(cert_full: dict, a_m: float) -> dict:
    bl = cert_full["blocks"]["bloch"]
    cv = bl["convergence"]
    out = {}

    def _pair(lo_star: float, hi_star: float) -> dict:
        phys_tp = units.to_physical({"f_lo": lo_star, "f_hi": hi_star}, MAT, a_m)
        lo_hz = lo_star * C_T_PA12 / a_m
        hi_hz = hi_star * C_T_PA12 / a_m
        assert abs(lo_hz - phys_tp["f_lo_Hz"]) == 0.0
        assert abs(hi_hz - phys_tp["f_hi_Hz"]) == 0.0
        return {
            "f_star": [float(lo_star), float(hi_star)],
            "f_Hz": [float(lo_hz), float(hi_hz)],
            "f_kHz": [float(lo_hz / 1e3), float(hi_hz / 1e3)],
        }

    out["safe_interval"] = _pair(cv["safe_interval"][0], cv["safe_interval"][1])
    out["extrapolated"] = _pair(
        cv["lower_edge"]["extrapolated"],
        cv["upper_edge"]["extrapolated"],
    )
    out["resolutions"] = {
        str(n): _pair(vals[0], vals[1])
        for n, vals in sorted(cv["edges"].items(), key=lambda kv: int(kv[0]))
    }
    phase_labels = ["0.0", "0.25", "0.5"]
    out["phase_edges_n30"] = {
        phase_labels[i]: _pair(vals[0], vals[1])
        for i, vals in enumerate(cv["phase_edges"])
    }
    return out


# ==============================================================================
# SPLIT A: Scale-Equivalence Pair + Unit-Prefix Parity
# ==============================================================================
def run_split_a() -> dict:
    log("=== Starting Split A: Scale Equivalence ===")

    # A1b_20mm_Hz_parity
    ckpt_a1b = CKPT_DIR / "A1b_20mm_Hz_parity.json"
    if ckpt_a1b.exists():
        log("Loading checkpoint A1b_20mm_Hz_parity")
        a1b = load_json(ckpt_a1b)
    else:
        req_a1b = {
            "material": MATERIAL_NAME,
            "cell_size": [20.0, "mm"],
            "E100_min": [E100_MIN_MPA, "MPa"],
            "gap": {"f_lo": [11500.0, "Hz"], "f_hi": [14950.0, "Hz"]},
        }
        norm_a1b, miss_a1b, ctx_a1b = units.normalize(req_a1b)
        a1b = {
            "case_id": "A1b_20mm_Hz_parity",
            "request": req_a1b,
            "normalized": norm_a1b,
            "missing": miss_a1b,
            "context": {k: v for k, v in ctx_a1b.items() if k != "material"},
            "f_lo_repr": repr(norm_a1b["gap"]["f_lo"]),
            "f_hi_repr": repr(norm_a1b["gap"]["f_hi"]),
            "f_lo_hex": float(norm_a1b["gap"]["f_lo"]).hex(),
            "f_hi_hex": float(norm_a1b["gap"]["f_hi"]).hex(),
        }
        save_json(ckpt_a1b, a1b)
        log("Saved checkpoint A1b_20mm_Hz_parity")

    split_a_specs = [
        {
            "case_id": "A1_20mm_kHz",
            "cell_size": 20.0,
            "cell_size_unit": "mm",
            "cell_size_m": 0.02,
            "gap": {"f_lo": 11.50, "f_hi": 14.95, "unit": "kHz"},
        },
        {
            "case_id": "A2_2m_Hz",
            "cell_size": 2.0,
            "cell_size_unit": "m",
            "cell_size_m": 2.0,
            "gap": {"f_lo": 115.0, "f_hi": 149.5, "unit": "Hz"},
        },
    ]

    cases = {}
    for cfg in split_a_specs:
        cid = cfg["case_id"]
        ckpt = CKPT_DIR / f"{cid}.json"
        if ckpt.exists():
            log(f"Loading checkpoint {cid}")
            cases[cid] = load_json(ckpt)
            continue

        log(f"Running full Profile C session for {cid}...")
        sdir = fresh_session_dir(cid)
        sess = tools.Session(root=sdir, profile="C")
        r_mat = sess.call("set_material", {"name": MATERIAL_NAME})
        r_con = sess.call(
            "set_constraints",
            {"cell_size": cfg["cell_size"], "cell_size_unit": cfg["cell_size_unit"]},
        )
        r_tgt = sess.call(
            "set_target",
            {
                "E100_min": {"value": E100_MIN_MPA, "unit": "MPa"},
                "gap": cfg["gap"],
                "gap_type": "complete",
            },
        )
        r_bnd = sess.call("check_bounds", {})
        r_atl = sess.call("atlas_suggest", {"top": 5})
        log(f"  Running certify for {cid}...")
        t0 = time.perf_counter()
        r_crt = sess.call("certify", {"design": DESIGN})
        dt = time.perf_counter() - t0
        log(f"  Completed certify for {cid} in {dt:.1f}s -> verdict={r_crt['result']['verdict']}")

        cert_files = sorted((sdir / "certificates").glob("*.json"))
        assert len(cert_files) == 1, f"Expected 1 cert file, got {len(cert_files)}"
        cert_full = load_json(cert_files[0])

        edges_phys = extract_edges_with_physical(cert_full, cfg["cell_size_m"])
        st_q = cert_full["blocks"]["static"]["convergence"]["quantities"]
        static_summary = {}
        for qname in ("E100", "G", "bulk", "density", "nu100"):
            qv = st_q[qname]
            entry = {
                "lower": float(qv["lower"]),
                "upper": float(qv["upper"]),
                "extrapolated": float(qv["extrapolated"]),
                "converged": bool(qv["converged"]),
                "mode": qv["mode"],
                "p": qv["p"],
                "phase_spread": float(qv["phase_spread"]),
                "remaining": qv["remaining"],
            }
            if qname in ("E100", "G", "bulk"):
                entry["lower_Pa"] = float(units.to_physical({qname: qv["lower"]}, MAT)[qname + "_Pa"])
                entry["upper_Pa"] = float(units.to_physical({qname: qv["upper"]}, MAT)[qname + "_Pa"])
                entry["extrapolated_Pa"] = float(units.to_physical({qname: qv["extrapolated"]}, MAT)[qname + "_Pa"])
                entry["lower_MPa"] = entry["lower_Pa"] / 1e6
                entry["upper_MPa"] = entry["upper_Pa"] / 1e6
                entry["extrapolated_MPa"] = entry["extrapolated_Pa"] / 1e6
            static_summary[qname] = entry

        ab_offset_frac = float(cert_full["blocks"]["as_built"]["offset"])
        rec = {
            "case_id": cid,
            "config": cfg,
            "session_dir": str(sdir),
            "certificate_file": str(cert_files[0]),
            "calls": {
                "set_material": r_mat,
                "set_constraints": r_con,
                "set_target": r_tgt,
                "check_bounds": r_bnd,
                "atlas_suggest": r_atl,
                "certify": r_crt,
            },
            "normalized_targets_exact": {
                "E100_min": {
                    "value": float(r_tgt["result"]["normalized"]["E100_min"]),
                    "repr": repr(r_tgt["result"]["normalized"]["E100_min"]),
                    "hex": float(r_tgt["result"]["normalized"]["E100_min"]).hex(),
                },
                "f_lo": {
                    "value": float(r_tgt["result"]["normalized"]["gap"]["f_lo"]),
                    "repr": repr(r_tgt["result"]["normalized"]["gap"]["f_lo"]),
                    "hex": float(r_tgt["result"]["normalized"]["gap"]["f_lo"]).hex(),
                },
                "f_hi": {
                    "value": float(r_tgt["result"]["normalized"]["gap"]["f_hi"]),
                    "repr": repr(r_tgt["result"]["normalized"]["gap"]["f_hi"]),
                    "hex": float(r_tgt["result"]["normalized"]["gap"]["f_hi"]).hex(),
                },
            },
            "static_summary": static_summary,
            "bloch_edges": edges_phys,
            "bloch_feature": cert_full["blocks"]["bloch"]["feature"],
            "static_feature": cert_full["blocks"]["static"]["feature"],
            "bloch_claim": cert_full["blocks"]["bloch"]["claim"],
            "bloch_n_k": cert_full["blocks"]["bloch"]["n_k"],
            "bloch_resolutions_meta": cert_full["blocks"]["bloch"]["resolutions"],
            "as_built_summary": {
                "passed": bool(cert_full["blocks"]["as_built"]["passed"]),
                "offset_frac": ab_offset_frac,
                "offset_mm": float(ab_offset_frac * cfg["cell_size_m"] * 1e3),
                "cases": cert_full["blocks"]["as_built"]["cases"],
            },
            "certify_wall_s": round(dt, 2),
        }
        save_json(ckpt, rec)
        cases[cid] = rec
        log(f"Saved checkpoint {cid}")

    # Compute E1, E2, E3 comparisons and S1 V5 parity
    a1 = cases["A1_20mm_kHz"]
    a2 = cases["A2_2m_Hz"]

    # E1: target normalization comparison
    e1_a1_vs_a2 = {}
    for k in ("E100_min", "f_lo", "f_hi"):
        v1 = a1["normalized_targets_exact"][k]["value"]
        v2 = a2["normalized_targets_exact"][k]["value"]
        ad = abs(v1 - v2)
        rd = rel_diff(v1, v2)
        e1_a1_vs_a2[k] = {
            "A1": v1,
            "A2": v2,
            "abs_diff": ad,
            "rel_diff": rd,
            "ulp_diff": ulp_distance(v1, v2),
            "pass": bool(ad <= 1e-15 and rd <= 1e-14),
        }

    e1_a1_vs_a1b = {}
    for k, getter in (
        ("E100_min", lambda d: d["E100_min"]),
        ("f_lo", lambda d: d["gap"]["f_lo"]),
        ("f_hi", lambda d: d["gap"]["f_hi"]),
    ):
        v1 = a1["normalized_targets_exact"][k]["value"]
        vb = float(getter(a1b["normalized"]))
        ad = abs(v1 - vb)
        rd = rel_diff(v1, vb)
        e1_a1_vs_a1b[k] = {
            "A1_kHz": v1,
            "A1b_Hz": vb,
            "abs_diff": ad,
            "rel_diff": rd,
            "ulp_diff": ulp_distance(v1, vb),
            "pass": bool(ad <= 1e-15 and rd <= 1e-14),
        }
    e1_pass = all(x["pass"] for x in e1_a1_vs_a2.values()) and all(x["pass"] for x in e1_a1_vs_a1b.values())

    # E2: decision & solver agreement
    b1, b2 = a1["calls"]["check_bounds"]["result"], a2["calls"]["check_bounds"]["result"]
    s1, s2 = a1["calls"]["atlas_suggest"]["result"], a2["calls"]["atlas_suggest"]["result"]
    c1, c2 = a1["calls"]["certify"]["result"], a2["calls"]["certify"]["result"]

    top5_1 = [x["design"] for x in s1["best"]]
    top5_2 = [x["design"] for x in s2["best"]]

    exact_checks = {
        "bounds_verdict": b1["bounds_verdict"] == b2["bounds_verdict"] == "NOT_REFUTED",
        "bounds_violated": b1["violated"] == b2["violated"] == [],
        "atlas_verdict": b1["atlas"]["verdict"] == b2["atlas"]["verdict"],
        "check_bounds_verdict": b1["verdict"] == b2["verdict"],
        "atlas_suggest_top5_order": top5_1 == top5_2,
        "static_verdict": c1["static"]["verdict"] == c2["static"]["verdict"],
        "static_rung": c1["static"]["rung"] == c2["static"]["rung"],
        "gap_verdict": c1["gap"]["verdict"] == c2["gap"]["verdict"],
        "overall_verdict_certified": (c1["verdict"] == c2["verdict"] == "certified"),
        "outcome_certified_candidate": (c1["outcome"] == c2["outcome"] == "certified_candidate"),
        "as_built_booleans": c1["as_built"] == c2["as_built"],
    }

    static_rel_diffs = {}
    for qname in ("E100", "G", "bulk", "density", "nu100"):
        for field in ("lower", "upper", "extrapolated"):
            v1 = a1["static_summary"][qname][field]
            v2 = a2["static_summary"][qname][field]
            rd = rel_diff(v1, v2)
            static_rel_diffs[f"{qname}.{field}"] = {
                "A1": v1,
                "A2": v2,
                "rel_diff": rd,
                "pass": bool(rd <= 1e-12),
            }

    edge_keys = [
        ("safe_interval", lambda e: e["safe_interval"]),
        ("extrapolated", lambda e: e["extrapolated"]),
        ("n20", lambda e: e["resolutions"]["20"]),
        ("n30", lambda e: e["resolutions"]["30"]),
        ("n40", lambda e: e["resolutions"]["40"]),
        ("phase_n30_0.0", lambda e: e["phase_edges_n30"]["0.0"]),
        ("phase_n30_0.25", lambda e: e["phase_edges_n30"]["0.25"]),
        ("phase_n30_0.5", lambda e: e["phase_edges_n30"]["0.5"]),
    ]

    bloch_norm_diffs = {}
    e3_ratios = {}
    for label, fn in edge_keys:
        e1_pair = fn(a1["bloch_edges"])
        e2_pair = fn(a2["bloch_edges"])
        for idx, side in ((0, "lo"), (1, "hi")):
            key = f"{label}.{side}"
            fs1, fs2 = e1_pair["f_star"][idx], e2_pair["f_star"][idx]
            rd_fs = rel_diff(fs1, fs2)
            bloch_norm_diffs[key] = {
                "A1_f_star": fs1,
                "A2_f_star": fs2,
                "rel_diff": rd_fs,
                "pass": bool(rd_fs <= 1e-12),
            }
            hz1, hz2 = e1_pair["f_Hz"][idx], e2_pair["f_Hz"][idx]
            ratio = hz1 / hz2
            ratio_rel_err = abs(ratio - 100.0) / 100.0
            e3_ratios[key] = {
                "A1_Hz": hz1,
                "A2_Hz": hz2,
                "ratio_A1_over_A2": ratio,
                "rel_err_from_100": ratio_rel_err,
                "pass": bool(ratio_rel_err <= 1e-12),
            }

    e2_pass = (
        all(exact_checks.values())
        and all(x["pass"] for x in static_rel_diffs.values())
        and all(x["pass"] for x in bloch_norm_diffs.values())
    )
    e3_pass = all(x["pass"] for x in e3_ratios.values())

    # S1: Parity with archived V5 mount certificate
    v5_summary = load_json(REPO_ROOT / "results/verification/v6/case1/session_design/summary.json")
    v5_cert_summary = v5_summary["certificate_summary"]
    v5_parity = {
        "static_bounds_rel_diff": {},
        "safe_interval_rel_diff": {},
        "verdict_match": (a1["calls"]["certify"]["result"]["verdict"] == v5_cert_summary["verdict"]),
        "as_built_match": (a1["calls"]["certify"]["result"]["as_built"] == v5_cert_summary["as_built"]),
    }
    for qname in ("E100", "G", "bulk", "density", "nu100"):
        for side in ("lower", "upper"):
            v_new = a1["static_summary"][qname][side]
            v_v5 = v5_cert_summary["static"]["bounds"][qname][side]
            v5_parity["static_bounds_rel_diff"][f"{qname}.{side}"] = {
                "A1_new": v_new,
                "V5_archived": v_v5,
                "rel_diff": rel_diff(v_new, v_v5),
            }
    for idx, side in ((0, "lo"), (1, "hi")):
        v_new = a1["bloch_edges"]["safe_interval"]["f_star"][idx]
        v_v5 = v5_cert_summary["gap"]["safe_interval"][idx]
        v5_parity["safe_interval_rel_diff"][side] = {
            "A1_new": v_new,
            "V5_archived": v_v5,
            "rel_diff": rel_diff(v_new, v_v5),
        }

    return {
        "A1b_20mm_Hz_parity": a1b,
        "A1_20mm_kHz": a1,
        "A2_2m_Hz": a2,
        "gates": {
            "E1": {
                "passed": bool(e1_pass),
                "A1_vs_A2": e1_a1_vs_a2,
                "A1_vs_A1b": e1_a1_vs_a1b,
            },
            "E2": {
                "passed": bool(e2_pass),
                "exact_checks": exact_checks,
                "max_static_rel_diff": max(x["rel_diff"] for x in static_rel_diffs.values()),
                "max_bloch_norm_rel_diff": max(x["rel_diff"] for x in bloch_norm_diffs.values()),
                "static_rel_diffs": static_rel_diffs,
                "bloch_norm_diffs": bloch_norm_diffs,
            },
            "E3": {
                "passed": bool(e3_pass),
                "max_ratio_rel_err": max(x["rel_err_from_100"] for x in e3_ratios.values()),
                "edges": e3_ratios,
            },
        },
        "secondary": {
            "S1_V5_parity": v5_parity,
            "S4_as_built_physical_offset_mm": {
                "A1_20mm": a1["as_built_summary"]["offset_mm"],
                "A2_2m": a2["as_built_summary"]["offset_mm"],
                "ratio": a2["as_built_summary"]["offset_mm"] / a1["as_built_summary"]["offset_mm"],
            },
        },
    }


# ==============================================================================
# SPLIT B: Cutoff, Floating-Point Round-Trip, and Bounds-Control Matrix
# ==============================================================================
def run_split_b(a1_static_bounds: dict) -> dict:
    log("=== Starting Split B: Cutoff, Round-Trip, and Bounds Controls ===")
    a_m = 0.02

    def f_hz(f_star: float) -> float:
        return float(f_star * C_T_PA12 / a_m)

    f_hi_nom = 0.0020
    f_hi_hz = f_hz(f_hi_nom)

    b_specs = [
        {
            "case_id": "B1_pos_0009_Hz",
            "category": "positive_below_cutoff",
            "f_lo_nom": 0.0009,
            "f_hi_nom": f_hi_nom,
            "unit": "Hz",
            "f_lo_in": f_hz(0.0009),
            "f_hi_in": f_hi_hz,
        },
        {
            "case_id": "B2_pos_0010_Hz",
            "category": "positive_nominal_cutoff_roundtrip",
            "f_lo_nom": 0.0010,
            "f_hi_nom": f_hi_nom,
            "unit": "Hz",
            "f_lo_in": f_hz(0.0010),
            "f_hi_in": f_hi_hz,
        },
        {
            "case_id": "B3_pos_0011_Hz",
            "category": "positive_above_cutoff",
            "f_lo_nom": 0.0011,
            "f_hi_nom": f_hi_nom,
            "unit": "Hz",
            "f_lo_in": f_hz(0.0011),
            "f_hi_in": f_hi_hz,
        },
        {
            "case_id": "B4_exact_0010_fstar",
            "category": "exact_normalized_cutoff_control",
            "f_lo_nom": 0.001,
            "f_hi_nom": 0.002,
            "unit": "f*",
            "f_lo_in": 0.001,
            "f_hi_in": 0.002,
        },
        {
            "case_id": "B5_zero_Hz",
            "category": "zero_bounds_control",
            "f_lo_nom": 0.0,
            "f_hi_nom": f_hi_nom,
            "unit": "Hz",
            "f_lo_in": 0.0,
            "f_hi_in": f_hi_hz,
        },
        {
            "case_id": "B6_neg_Hz",
            "category": "malformed_negative_control",
            "f_lo_nom": -0.0010,
            "f_hi_nom": f_hi_nom,
            "unit": "Hz",
            "f_lo_in": -f_hz(0.0010),
            "f_hi_in": f_hi_hz,
        },
        {
            "case_id": "B7_equal_Hz",
            "category": "malformed_equal_control",
            "f_lo_nom": f_hi_nom,
            "f_hi_nom": f_hi_nom,
            "unit": "Hz",
            "f_lo_in": f_hi_hz,
            "f_hi_in": f_hi_hz,
        },
        {
            "case_id": "B8_reversed_Hz",
            "category": "malformed_reversed_control",
            "f_lo_nom": f_hi_nom,
            "f_hi_nom": 0.0011,
            "unit": "Hz",
            "f_lo_in": f_hi_hz,
            "f_hi_in": f_hz(0.0011),
        },
    ]

    # Build reusable read-only meshes at n=20, 30 only if any case lacks a checkpoint
    meshes_20_30 = None
    if any(not (CKPT_DIR / f"{s['case_id']}.json").exists() for s in b_specs):
        log("Building shared n=20 and n=30 Bloch meshes for Split B Stage 3...")
        m20, info20 = cf._mesh(SPEC, 20, NU_S)
        m30, info30 = cf._mesh(SPEC, 30, NU_S)
        meshes_20_30 = {20: m20, 30: m30}
        log(f"  Meshes built: n=20 ndof={m20.ndof} dens={info20['density']:.6f}; n=30 ndof={m30.ndof} dens={info30['density']:.6f}")

    cases = {}
    for cfg in b_specs:
        cid = cfg["case_id"]
        ckpt = CKPT_DIR / f"{cid}.json"
        if ckpt.exists():
            log(f"Loading checkpoint {cid}")
            cases[cid] = load_json(ckpt)
            continue

        log(f"Running Split B case {cid} (unit={cfg['unit']}, f_lo_in={cfg['f_lo_in']!r}, f_hi_in={cfg['f_hi_in']!r})...")

        # Build amm.units / amm.bounds request
        if cfg["unit"] == "f*":
            gap_req = {"f_lo": cfg["f_lo_in"], "f_hi": cfg["f_hi_in"]}
        else:
            gap_req = {"f_lo": [cfg["f_lo_in"], cfg["unit"]], "f_hi": [cfg["f_hi_in"], cfg["unit"]]}
        req = {
            "material": MATERIAL_NAME,
            "cell_size": [20.0, "mm"],
            "E100_min": [E100_MIN_MPA, "MPa"],
            "gap": gap_req,
        }

        # --- Stage 1: Request conversion & input validation ---
        norm, missing, ctx = units.normalize(req)
        f_lo_actual = float(norm["gap"]["f_lo"])
        f_hi_actual = float(norm["gap"]["f_hi"])
        delta_cut = f_lo_actual - ZERO_TOL_F
        ulps_cut = ulp_distance(f_lo_actual, ZERO_TOL_F)
        if abs(ulps_cut) <= 10:
            # Cross-verify ULP distance with math.nextafter
            cur = ZERO_TOL_F
            step_dir = math.inf if ulps_cut > 0 else -math.inf
            for _ in range(abs(ulps_cut)):
                cur = math.nextafter(cur, step_dir)
            assert cur == f_lo_actual, f"ULP verification mismatch: {cur!r} vs {f_lo_actual!r}"

        sdir = fresh_session_dir(cid)
        sess = tools.Session(root=sdir, profile="C")
        sess.call("set_material", {"name": MATERIAL_NAME})
        sess.call("set_constraints", {"cell_size": 20.0, "cell_size_unit": "mm"})
        r_tgt = sess.call(
            "set_target",
            {
                "E100_min": {"value": E100_MIN_MPA, "unit": "MPa"},
                "gap": {"f_lo": cfg["f_lo_in"], "f_hi": cfg["f_hi_in"], "unit": cfg["unit"]},
                "gap_type": "complete",
            },
        )
        stage1 = {
            "units_normalize": {
                "normalized": norm,
                "missing": missing,
                "f_lo_actual": f_lo_actual,
                "f_hi_actual": f_hi_actual,
                "f_lo_repr": repr(f_lo_actual),
                "f_hi_repr": repr(f_hi_actual),
                "f_lo_hex": f_lo_actual.hex(),
                "f_hi_hex": f_hi_actual.hex(),
                "delta_cut": delta_cut,
                "delta_cut_repr": repr(delta_cut),
                "delta_cut_over_ulp_001": delta_cut / math.ulp(ZERO_TOL_F),
                "ulp_distance_from_001": ulps_cut,
                "predicates": {
                    "f_lo_gt_0": bool(f_lo_actual > 0.0),
                    "f_hi_gt_f_lo": bool(f_hi_actual > f_lo_actual),
                    "f_lo_gt_zero_tol_f": bool(f_lo_actual > ZERO_TOL_F),
                    "f_lo_eq_zero_tol_f": bool(f_lo_actual == ZERO_TOL_F),
                },
            },
            "session_set_target": {
                "ok": bool(r_tgt["ok"]),
                "error": r_tgt.get("error"),
                "normalized": (r_tgt.get("result") or {}).get("normalized"),
                "session_evidence_after_set_target": list(sess.evidence),
            },
        }
        log(
            f"  Stage 1: f_lo_actual={f_lo_actual!r} (delta_cut={delta_cut:+.3e}, ulp={ulps_cut}), "
            f"set_target ok={r_tgt['ok']}"
        )

        # --- Stage 2: Analytic bounds ---
        bnd_direct = bounds.check_request(req)
        if r_tgt["ok"]:
            r_cb = sess.call("check_bounds", {})
            sess_cb = {
                "ok": bool(r_cb["ok"]),
                "bounds_verdict": r_cb["result"]["bounds_verdict"],
                "violated": r_cb["result"]["violated"],
                "advisory": r_cb["result"]["advisory"],
                "atlas": {
                    "verdict": r_cb["result"]["atlas"]["verdict"],
                    "n_cells": r_cb["result"]["atlas"].get("n_cells"),
                    "n_clear": r_cb["result"]["atlas"].get("n_clear"),
                    "n_possible": r_cb["result"]["atlas"].get("n_possible"),
                    "note": r_cb["result"]["atlas"].get("note"),
                },
                "top_level_verdict": r_cb["result"]["verdict"],
            }
        else:
            sess_cb = {"status": "not_reached_blocked_at_set_target"}

        stage2 = {
            "bounds_check_request_direct": {
                "verdict": bnd_direct["verdict"],
                "violated": bnd_direct["violated"],
                "advisory": bnd_direct["advisory"],
                "margins": bnd_direct["margins"],
                "targets": bnd_direct["targets"],
            },
            "session_check_bounds": sess_cb,
        }
        log(
            f"  Stage 2: direct bounds={bnd_direct['verdict']} (violated={[v['bound'] for v in bnd_direct['violated']]})"
            + (f", session atlas={sess_cb['atlas']['verdict']}" if "atlas" in sess_cb else "")
        )

        # --- Stage 3: Numerical admissibility — Bloch checker directly ---
        t_s3 = time.perf_counter()
        try:
            rep = bloch.certify_gap(meshes_20_30, f_lo_actual, f_hi_actual, n_path=4, n_interior=10)
            direct_bloch = {
                "admissible": True,
                "exception_type": None,
                "exception_message": None,
                "passed": bool(rep["passed"]),
                "claim": rep["claim"],
                "n_k": int(rep["n_k"]),
                "resolutions": {
                    str(n): {
                        "ndof": int(rv["ndof"]),
                        "passed": bool(rv["passed"]),
                        "numerically_sane": bool(rv["numerically_sane"]),
                        "n_failures": int(rv["n_failures"]),
                        "failures_sample": rv["failures"][:5],
                    }
                    for n, rv in rep["resolutions"].items()
                },
                "has_convergence": "convergence" in rep,
                "convergence": rep.get("convergence"),
                "gap_verdict": cf.gap_verdict(rep),
            }
        except ValueError as exc:
            direct_bloch = {
                "admissible": False,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "passed": False,
                "resolutions": {},
                "has_convergence": False,
            }

        bb = cf.bloch_block(SPEC, norm["gap"], nu=NU_S)
        bb_res = bb.get("resolutions") or {}
        direct_bloch_block = {
            "passed": bool(bb["passed"]),
            "reason": bb.get("reason"),
            "verdict": bb.get("verdict"),
            "feature": bb.get("feature"),
            "claim": bb.get("claim"),
            "n_k": bb.get("n_k"),
            "resolution_keys": sorted(str(k) for k in bb_res.keys()),
            "resolutions": {
                str(n): {
                    "ndof": int(rv["ndof"]),
                    "passed": bool(rv["passed"]),
                    "numerically_sane": bool(rv["numerically_sane"]),
                    "n_failures": int(rv["n_failures"]),
                    "failures_sample": rv["failures"][:5],
                }
                for n, rv in bb_res.items()
            },
            "has_convergence": "convergence" in bb,
            "safe_interval": (bb.get("convergence") or {}).get("safe_interval"),
        }
        stage3 = {
            "bloch_certify_gap_direct": direct_bloch,
            "certify_bloch_block_direct": direct_bloch_block,
            "wall_s": round(time.perf_counter() - t_s3, 2),
        }
        log(
            f"  Stage 3 ({stage3['wall_s']:.1f}s): admissible={direct_bloch['admissible']}, "
            f"bloch_block verdict={direct_bloch_block['verdict']}"
        )

        # --- Stage 4: Full certificate verdict via tool contract ---
        if r_tgt["ok"]:
            log(f"  Stage 4: running Session.certify for {cid}...")
            t_s4 = time.perf_counter()
            r_crt = sess.call("certify", {"design": DESIGN})
            dt_s4 = time.perf_counter() - t_s4
            cert_files = sorted((sdir / "certificates").glob("*.json"))
            assert len(cert_files) == 1
            cert_full = load_json(cert_files[0])
            bl_full = cert_full["blocks"]["bloch"]
            bl_full_res = bl_full.get("resolutions") or {}
            stage4 = {
                "status": "executed",
                "wall_s": round(dt_s4, 2),
                "certificate_file": str(cert_files[0]),
                "ok": bool(r_crt["ok"]),
                "verdict": r_crt["result"]["verdict"],
                "outcome": r_crt["result"]["outcome"],
                "robust": bool(r_crt["result"]["robust"]),
                "static": r_crt["result"]["static"],
                "gap": r_crt["result"]["gap"],
                "as_built": r_crt["result"].get("as_built"),
                "full_bloch_block": {
                    "passed": bool(bl_full["passed"]),
                    "reason": bl_full.get("reason"),
                    "verdict": bl_full.get("verdict"),
                    "feature": bl_full.get("feature"),
                    "claim": bl_full.get("claim"),
                    "n_k": bl_full.get("n_k"),
                    "resolution_keys": sorted(str(k) for k in bl_full_res.keys()),
                    "resolutions": {
                        str(n): {
                            "ndof": int(rv["ndof"]),
                            "passed": bool(rv["passed"]),
                            "numerically_sane": bool(rv["numerically_sane"]),
                            "n_failures": int(rv["n_failures"]),
                        }
                        for n, rv in bl_full_res.items()
                    },
                    "has_convergence": "convergence" in bl_full,
                    "safe_interval": (bl_full.get("convergence") or {}).get("safe_interval"),
                },
            }
            log(
                f"  Stage 4 ({dt_s4:.1f}s): verdict={stage4['verdict']}, outcome={stage4['outcome']}, "
                f"static={stage4['static']['verdict']['verdict']}, gap={stage4['gap']['verdict']}"
            )
        else:
            stage4 = {
                "status": "not_reached_blocked_at_set_target",
                "direct_stage3_note": {
                    "bloch_certify_gap_admissible": direct_bloch["admissible"],
                    "bloch_certify_gap_exception": direct_bloch["exception_message"],
                    "bloch_block_verdict": direct_bloch_block["verdict"],
                },
            }
            log(f"  Stage 4: blocked at set_target (direct Stage 3 admissible={direct_bloch['admissible']})")

        rec = {
            "case_id": cid,
            "config": cfg,
            "session_dir": str(sdir),
            "stage1_conversion_validation": stage1,
            "stage2_analytic_bounds": stage2,
            "stage3_numerical_admissibility": stage3,
            "stage4_certificate_verdict": stage4,
        }
        save_json(ckpt, rec)
        cases[cid] = rec
        log(f"Saved checkpoint {cid}")

    # Evaluate Gate E4
    e4_checks = {}
    for cid in ("B5_zero_Hz", "B6_neg_Hz", "B7_equal_Hz", "B8_reversed_Hz"):
        c = cases[cid]
        st1 = c["stage1_conversion_validation"]["session_set_target"]
        st2 = c["stage2_analytic_bounds"]["bounds_check_request_direct"]
        viol_bounds = [v["bound"] for v in st2["violated"]]
        viol_stmts = " | ".join(v["statement"] for v in st2["violated"])
        if cid in ("B5_zero_Hz", "B6_neg_Hz"):
            stmt_ok = "f = 0" in viol_stmts
        else:
            stmt_ok = "upper edge not above lower edge" in viol_stmts
        e4_checks[cid] = {
            "set_target_rejected": (st1["ok"] is False and bool(st1["error"])),
            "bounds_proven_infeasible": (st2["verdict"] == "PROVEN_INFEASIBLE"),
            "violated_W1": ("W1" in viol_bounds and stmt_ok),
            "pass": bool((st1["ok"] is False) and (st2["verdict"] == "PROVEN_INFEASIBLE") and ("W1" in viol_bounds) and stmt_ok),
        }
    for cid in ("B1_pos_0009_Hz", "B2_pos_0010_Hz", "B3_pos_0011_Hz", "B4_exact_0010_fstar"):
        c = cases[cid]
        st1 = c["stage1_conversion_validation"]["session_set_target"]
        st2_dir = c["stage2_analytic_bounds"]["bounds_check_request_direct"]
        st2_ses = c["stage2_analytic_bounds"]["session_check_bounds"]
        e4_checks[cid] = {
            "set_target_accepted": (st1["ok"] is True),
            "direct_bounds_not_refuted": (st2_dir["verdict"] == "NOT_REFUTED" and st2_dir["violated"] == []),
            "session_bounds_not_refuted": (st2_ses["bounds_verdict"] == "NOT_REFUTED" and st2_ses["violated"] == []),
            "pass": bool(
                st1["ok"] is True
                and st2_dir["verdict"] == "NOT_REFUTED"
                and st2_dir["violated"] == []
                and st2_ses["bounds_verdict"] == "NOT_REFUTED"
                and st2_ses["violated"] == []
            ),
        }
    e4_pass = all(x["pass"] for x in e4_checks.values())

    # Evaluate Gate E5
    def check_ineligible(c: dict) -> dict:
        s3g = c["stage3_numerical_admissibility"]["bloch_certify_gap_direct"]
        s3b = c["stage3_numerical_admissibility"]["certify_bloch_block_direct"]
        s4 = c["stage4_certificate_verdict"]
        s4b = s4["full_bloch_block"]
        checks = {
            "direct_raises_ValueError": (
                s3g["admissible"] is False
                and s3g["exception_type"] == "ValueError"
                and "need f_hi > f_lo > zero_tol_f" in (s3g["exception_message"] or "")
            ),
            "bloch_block_ineligible": (
                s3b["passed"] is False
                and s3b["verdict"]["verdict"] == "undetermined"
                and "need f_hi > f_lo > zero_tol_f" in (s3b["reason"] or "")
                and len(s3b["resolution_keys"]) == 0
            ),
            "certify_fail_closed": (
                s4["verdict"] == "undetermined"
                and s4["outcome"] == "numerically_undetermined"
                and s4["gap"]["verdict"]["verdict"] == "undetermined"
                and s4["gap"]["safe_interval"] is None
                and "need f_hi > f_lo > zero_tol_f" in (s4b["reason"] or "")
                and len(s4b["resolution_keys"]) == 0
            ),
        }
        checks["pass"] = all(checks.values())
        return checks

    def check_eligible_rejected_gap(c: dict) -> dict:
        s3g = c["stage3_numerical_admissibility"]["bloch_certify_gap_direct"]
        s3b = c["stage3_numerical_admissibility"]["certify_bloch_block_direct"]
        s4 = c["stage4_certificate_verdict"]
        s4b = s4["full_bloch_block"]
        checks = {
            "direct_admissible_no_ValueError": (s3g["admissible"] is True and s3g["exception_type"] is None),
            "direct_counts_n20_n30_failed": (
                set(s3g["resolutions"].keys()) == {"20", "30"}
                and s3g["resolutions"]["20"]["n_failures"] > 0
                and s3g["resolutions"]["30"]["n_failures"] > 0
                and s3g["passed"] is False
            ),
            "bloch_block_eligible_failed_against": (
                s3b["passed"] is False
                and s3b["verdict"]["verdict"] == "undetermined"
                and s3b["verdict"].get("evidence") == "against"
                and set(s3b["resolution_keys"]) == {"20", "30"}
                and s3b["resolutions"]["20"]["n_failures"] > 0
                and s3b["resolutions"]["30"]["n_failures"] > 0
                and s3b["safe_interval"] is None
            ),
            "certify_undetermined_against_37k": (
                s4["verdict"] == "undetermined"
                and s4["outcome"] == "numerically_undetermined"
                and s4["gap"]["verdict"]["verdict"] == "undetermined"
                and s4["gap"]["verdict"].get("evidence") == "against"
                and s4["gap"]["safe_interval"] is None
                and set(s4b["resolution_keys"]) == {"20", "30"}
                and s4b["n_k"] == 37
                and s4b["resolutions"]["20"]["n_failures"] > 0
                and s4b["resolutions"]["30"]["n_failures"] > 0
            ),
        }
        checks["pass"] = all(checks.values())
        return checks

    b1_f = cases["B1_pos_0009_Hz"]["stage1_conversion_validation"]["units_normalize"]["f_lo_actual"]
    b2_f = cases["B2_pos_0010_Hz"]["stage1_conversion_validation"]["units_normalize"]["f_lo_actual"]
    b3_f = cases["B3_pos_0011_Hz"]["stage1_conversion_validation"]["units_normalize"]["f_lo_actual"]
    b4_f = cases["B4_exact_0010_fstar"]["stage1_conversion_validation"]["units_normalize"]["f_lo_actual"]

    b2_branch = "roundtrip_gt_cutoff_eligible" if b2_f > ZERO_TOL_F else "roundtrip_le_cutoff_ineligible"
    e5_checks = {
        "B1_pos_0009_Hz": {
            "f_lo_actual": b1_f,
            "lt_cutoff": bool(b1_f < ZERO_TOL_F),
            **check_ineligible(cases["B1_pos_0009_Hz"]),
        },
        "B4_exact_0010_fstar": {
            "f_lo_actual": b4_f,
            "eq_cutoff": bool(b4_f == ZERO_TOL_F),
            **check_ineligible(cases["B4_exact_0010_fstar"]),
        },
        "B2_pos_0010_Hz": {
            "f_lo_actual": b2_f,
            "delta_cut": b2_f - ZERO_TOL_F,
            "ulp_distance_from_001": ulp_distance(b2_f, ZERO_TOL_F),
            "observed_branch": b2_branch,
            **(
                check_eligible_rejected_gap(cases["B2_pos_0010_Hz"])
                if b2_f > ZERO_TOL_F
                else check_ineligible(cases["B2_pos_0010_Hz"])
            ),
        },
        "B3_pos_0011_Hz": {
            "f_lo_actual": b3_f,
            "gt_cutoff": bool(b3_f > ZERO_TOL_F),
            **check_eligible_rejected_gap(cases["B3_pos_0011_Hz"]),
        },
    }
    e5_checks["B1_pos_0009_Hz"]["pass"] = bool(e5_checks["B1_pos_0009_Hz"]["pass"] and e5_checks["B1_pos_0009_Hz"]["lt_cutoff"])
    e5_checks["B4_exact_0010_fstar"]["pass"] = bool(e5_checks["B4_exact_0010_fstar"]["pass"] and e5_checks["B4_exact_0010_fstar"]["eq_cutoff"])
    e5_checks["B3_pos_0011_Hz"]["pass"] = bool(e5_checks["B3_pos_0011_Hz"]["pass"] and e5_checks["B3_pos_0011_Hz"]["gt_cutoff"])
    e5_pass = all(v["pass"] for v in e5_checks.values())

    # Secondary S2 (atlas vs bounds separation) & S3 (static consistency)
    s2_atlas_vs_bounds = {}
    s3_static_consistency = {}
    for cid in ("B1_pos_0009_Hz", "B2_pos_0010_Hz", "B3_pos_0011_Hz", "B4_exact_0010_fstar"):
        scb = cases[cid]["stage2_analytic_bounds"]["session_check_bounds"]
        s2_atlas_vs_bounds[cid] = {
            "bounds_verdict": scb["bounds_verdict"],
            "violated": scb["violated"],
            "atlas_verdict": scb["atlas"]["verdict"],
            "atlas_n_cells": scb["atlas"]["n_cells"],
            "atlas_n_possible": scb["atlas"]["n_possible"],
            "top_level_verdict": scb["top_level_verdict"],
        }
        st = cases[cid]["stage4_certificate_verdict"]["static"]
        max_rd = 0.0
        for qname in ("E100", "G", "bulk", "density", "nu100"):
            for side in ("lower", "upper"):
                max_rd = max(max_rd, rel_diff(st["bounds"][qname][side], a1_static_bounds[qname][side]))
        s3_static_consistency[cid] = {
            "static_verdict": st["verdict"],
            "static_rung": st["rung"],
            "checks_failed": st["checks_failed"],
            "max_rel_diff_vs_A1": max_rd,
            "matches_A1": bool(
                st["verdict"]["verdict"] == "certified"
                and st["rung"] == [32, 48, 64]
                and max_rd <= 1e-12
            ),
        }

    return {
        "c_t_PA12_m_per_s": C_T_PA12,
        "a_m": a_m,
        "zero_tol_f": ZERO_TOL_F,
        "f_hi_nom": f_hi_nom,
        "f_hi_Hz": f_hi_hz,
        "cases": cases,
        "gates": {
            "E4": {"passed": bool(e4_pass), "checks": e4_checks},
            "E5": {"passed": bool(e5_pass), "checks": e5_checks},
        },
        "secondary": {
            "S2_atlas_vs_bounds": s2_atlas_vs_bounds,
            "S3_static_consistency": {
                "all_match_A1": all(v["matches_A1"] for v in s3_static_consistency.values()),
                "cases": s3_static_consistency,
            },
        },
    }


# ==============================================================================
# SPLIT C: Geometrically Similar 6x6x6 Block Scaling Verification
# ==============================================================================
def run_split_c(split_a: dict) -> dict:
    log("=== Starting Split C: Geometrically Similar 6x6x6 Block Scaling ===")
    ckpt = CKPT_DIR / "C_block_scaling.json"
    if ckpt.exists():
        log("Loading checkpoint C_block_scaling")
        return load_json(ckpt)

    v6_dir = str(REPO_ROOT / "scripts" / "verify" / "v6")
    if v6_dir not in sys.path:
        sys.path.insert(0, v6_dir)
    import finite_fe as ff  # noqa: E402

    scales = {}
    for cid, a_m in (("A1_20mm_kHz", 0.02), ("A2_2m_Hz", 2.0)):
        st = split_a[cid]["static_summary"]
        E_lo = st["E100"]["lower"]
        G_lo = st["G"]["lower"]
        K_lo = st["bulk"]["lower"]
        nu_lo = st["nu100"]["lower"]
        nu_hi = st["nu100"]["upper"]
        phi_lo = st["density"]["lower"]
        phi_ext = st["density"]["extrapolated"]
        phi_hi = st["density"]["upper"]

        log(f"  Solving homogenized 6x6x6 block (m=8) for {cid} (a={a_m} m)...")
        rows = {}
        for tag, nu_val in (("nu_lower", nu_lo), ("nu_upper", nu_hi)):
            r = ff.homogenized_block(ff.cubic_C(E_lo, nu_val, G_lo), tiles=TILES, m=8)
            k_phys = float(r["k"] * E_S * a_m)
            rows[tag] = {
                "nu100_used": float(nu_val),
                "k_star": float(r["k"]),
                "k_N_per_m": k_phys,
                "k_kN_per_mm": k_phys / 1e6,
                "residual": float(r["residual"]),
                "ndof": int(r["ndof"]),
                "seconds": float(r["seconds"]),
            }
        worst_tag = min(rows.keys(), key=lambda t: rows[t]["k_N_per_m"])
        worst = rows[worst_tag]
        k_block = worst["k_N_per_m"]
        H = 6.0 * a_m
        A_area = (6.0 * a_m) ** 2
        V_env = (6.0 * a_m) ** 3
        k_uniax = float(E_lo * E_S * A_area / H)

        delta_fixed_W = W_FIXED_N / k_block
        delta_fixed_W_uniax = W_FIXED_N / k_uniax
        W_fixed_sigma = SIGMA_0_PA * A_area
        delta_fixed_sigma = W_fixed_sigma / k_block
        strain_fixed_sigma = delta_fixed_sigma / H

        cell_vol = a_m ** 3
        cell_mass = {
            "guarded_lower_kg": float(phi_lo * RHO_S * cell_vol),
            "extrapolated_kg": float(phi_ext * RHO_S * cell_vol),
            "guarded_upper_kg": float(phi_hi * RHO_S * cell_vol),
        }
        block_mass = {
            "guarded_lower_kg": float(216.0 * phi_lo * RHO_S * cell_vol),
            "extrapolated_kg": float(216.0 * phi_ext * RHO_S * cell_vol),
            "guarded_upper_kg": float(216.0 * phi_hi * RHO_S * cell_vol),
        }

        safe_hz = split_a[cid]["bloch_edges"]["safe_interval"]["f_Hz"]
        req_hz = (
            [11500.0, 14950.0] if cid == "A1_20mm_kHz" else [115.0, 149.5]
        )

        scales[cid] = {
            "cell_size_m": a_m,
            "envelope": {"H_m": H, "area_m2": A_area, "volume_m3": V_env},
            "frequency": {
                "requested_Hz": req_hz,
                "safe_interval_Hz": safe_hz,
                "safe_interval_f_star": split_a[cid]["bloch_edges"]["safe_interval"]["f_star"],
            },
            "effective_moduli_guarded_lower": {
                "E100_Pa": float(E_lo * E_S),
                "E100_MPa": float(E_lo * E_S / 1e6),
                "G_Pa": float(G_lo * E_S),
                "G_MPa": float(G_lo * E_S / 1e6),
                "bulk_Pa": float(K_lo * E_S),
                "bulk_MPa": float(K_lo * E_S / 1e6),
                "nu100_bounds": [float(nu_lo), float(nu_hi)],
                "density_bounds": [float(phi_lo), float(phi_hi)],
                "density_extrapolated": float(phi_ext),
            },
            "homogenized_6x6x6_m8": {
                "rows": rows,
                "worst_tag": worst_tag,
                "worst": worst,
            },
            "uniaxial_estimate": {
                "k_N_per_m": k_uniax,
                "k_kN_per_mm": k_uniax / 1e6,
            },
            "deflection": {
                "fixed_load_1800N": {
                    "load_N": W_FIXED_N,
                    "delta_block_m": delta_fixed_W,
                    "delta_block_mm": delta_fixed_W * 1e3,
                    "delta_uniax_mm": delta_fixed_W_uniax * 1e3,
                },
                "fixed_nominal_stress_125kPa": {
                    "sigma_0_Pa": SIGMA_0_PA,
                    "load_N": W_fixed_sigma,
                    "delta_block_m": delta_fixed_sigma,
                    "delta_block_mm": delta_fixed_sigma * 1e3,
                    "axial_strain": strain_fixed_sigma,
                },
            },
            "mass": {
                "single_cell": cell_mass,
                "block_6x6x6": block_mass,
                "block_6x6x6_metric_tonnes_extrapolated": block_mass["extrapolated_kg"] / 1000.0,
            },
            "non_scaling_factors": {
                "self_weight_stress_solid_Pa": float(RHO_S * G_ACCEL * H),
                "self_weight_stress_effective_Pa": float(phi_ext * RHO_S * G_ACCEL * H),
                "bar_width_mm": float(DESIGN["params"]["w"] * a_m * 1e3),
                "as_built_offset_0p01a_mm": float(0.01 * a_m * 1e3),
                "PA12_SLS_min_feature_mm": float(MAT["min_feature"] * 1e3),
                "PA12_SLS_tolerance_mm": float(MAT["tolerance"] * 1e3),
            },
        }

    s1, s2 = scales["A1_20mm_kHz"], scales["A2_2m_Hz"]
    lam = s2["cell_size_m"] / s1["cell_size_m"]  # 100.0

    def check_ratio(name: str, val2: float, val1: float, expected: float) -> dict:
        r = val2 / val1
        err = abs(r - expected) / abs(expected)
        return {
            "quantity": name,
            "val_20mm": val1,
            "val_2m": val2,
            "ratio_2m_over_20mm": r,
            "expected_ratio": expected,
            "rel_err": err,
            "pass": bool(err <= 1e-12),
        }

    scaling_checks = {
        "frequency_safe_lo": check_ratio(
            "safe_lower_edge_Hz",
            s2["frequency"]["safe_interval_Hz"][0],
            s1["frequency"]["safe_interval_Hz"][0],
            lam ** -1,
        ),
        "frequency_safe_hi": check_ratio(
            "safe_upper_edge_Hz",
            s2["frequency"]["safe_interval_Hz"][1],
            s1["frequency"]["safe_interval_Hz"][1],
            lam ** -1,
        ),
        "effective_E100": check_ratio(
            "E100_lower_Pa",
            s2["effective_moduli_guarded_lower"]["E100_Pa"],
            s1["effective_moduli_guarded_lower"]["E100_Pa"],
            1.0,
        ),
        "effective_G": check_ratio(
            "G_lower_Pa",
            s2["effective_moduli_guarded_lower"]["G_Pa"],
            s1["effective_moduli_guarded_lower"]["G_Pa"],
            1.0,
        ),
        "effective_bulk": check_ratio(
            "bulk_lower_Pa",
            s2["effective_moduli_guarded_lower"]["bulk_Pa"],
            s1["effective_moduli_guarded_lower"]["bulk_Pa"],
            1.0,
        ),
        "effective_nu100_lo": check_ratio(
            "nu100_lower",
            s2["effective_moduli_guarded_lower"]["nu100_bounds"][0],
            s1["effective_moduli_guarded_lower"]["nu100_bounds"][0],
            1.0,
        ),
        "effective_phi_ext": check_ratio(
            "density_extrapolated",
            s2["effective_moduli_guarded_lower"]["density_extrapolated"],
            s1["effective_moduli_guarded_lower"]["density_extrapolated"],
            1.0,
        ),
        "block_stiffness_FE_m8": check_ratio(
            "k_block_FE_m8_N_per_m",
            s2["homogenized_6x6x6_m8"]["worst"]["k_N_per_m"],
            s1["homogenized_6x6x6_m8"]["worst"]["k_N_per_m"],
            lam ** 1,
        ),
        "block_stiffness_uniaxial": check_ratio(
            "k_uniaxial_N_per_m",
            s2["uniaxial_estimate"]["k_N_per_m"],
            s1["uniaxial_estimate"]["k_N_per_m"],
            lam ** 1,
        ),
        "deflection_fixed_1800N": check_ratio(
            "delta_fixed_1800N_m",
            s2["deflection"]["fixed_load_1800N"]["delta_block_m"],
            s1["deflection"]["fixed_load_1800N"]["delta_block_m"],
            lam ** -1,
        ),
        "deflection_fixed_stress": check_ratio(
            "delta_fixed_stress_m",
            s2["deflection"]["fixed_nominal_stress_125kPa"]["delta_block_m"],
            s1["deflection"]["fixed_nominal_stress_125kPa"]["delta_block_m"],
            lam ** 1,
        ),
        "single_cell_mass_ext": check_ratio(
            "single_cell_mass_extrapolated_kg",
            s2["mass"]["single_cell"]["extrapolated_kg"],
            s1["mass"]["single_cell"]["extrapolated_kg"],
            lam ** 3,
        ),
        "block_mass_lower": check_ratio(
            "block_6x6x6_mass_guarded_lower_kg",
            s2["mass"]["block_6x6x6"]["guarded_lower_kg"],
            s1["mass"]["block_6x6x6"]["guarded_lower_kg"],
            lam ** 3,
        ),
        "block_mass_ext": check_ratio(
            "block_6x6x6_mass_extrapolated_kg",
            s2["mass"]["block_6x6x6"]["extrapolated_kg"],
            s1["mass"]["block_6x6x6"]["extrapolated_kg"],
            lam ** 3,
        ),
        "block_mass_upper": check_ratio(
            "block_6x6x6_mass_guarded_upper_kg",
            s2["mass"]["block_6x6x6"]["guarded_upper_kg"],
            s1["mass"]["block_6x6x6"]["guarded_upper_kg"],
            lam ** 3,
        ),
        "self_weight_stress_effective": check_ratio(
            "self_weight_stress_effective_Pa",
            s2["non_scaling_factors"]["self_weight_stress_effective_Pa"],
            s1["non_scaling_factors"]["self_weight_stress_effective_Pa"],
            lam ** 1,
        ),
    }

    # Sanity check against archived V5 macro_design.json
    macro_v5 = load_json(REPO_ROOT / "results/verification/v6/case1/macro_design.json")
    v5_k = macro_v5["homogenized_6x6x6"]["m8"]["worst"]["k_N_per_m"]
    v5_k_rel_diff = rel_diff(s1["homogenized_6x6x6_m8"]["worst"]["k_N_per_m"], v5_k)

    e6_pass = all(v["pass"] for v in scaling_checks.values())
    out = {
        "lambda": lam,
        "scales": scales,
        "scaling_checks": scaling_checks,
        "v5_macro_m8_sanity": {
            "A1_k_N_per_m": s1["homogenized_6x6x6_m8"]["worst"]["k_N_per_m"],
            "V5_macro_design_k_N_per_m": v5_k,
            "rel_diff": v5_k_rel_diff,
        },
        "gates": {
            "E6": {
                "passed": bool(e6_pass),
                "max_rel_err": max(v["rel_err"] for v in scaling_checks.values()),
            }
        },
    }
    save_json(ckpt, out)
    log(f"Saved checkpoint C_block_scaling (E6 passed={e6_pass}, max_rel_err={out['gates']['E6']['max_rel_err']:.3e})")
    return out


def main() -> int:
    t_start = time.perf_counter()
    log(f"Starting Task T11 confirmatory run (PA12 c_t = {C_T_PA12:.12f} m/s)")

    split_a = run_split_a()
    split_b = run_split_b(split_a["A1_20mm_kHz"]["static_summary"])
    split_c = run_split_c(split_a)

    gate_summary = {
        "E1": split_a["gates"]["E1"]["passed"],
        "E2": split_a["gates"]["E2"]["passed"],
        "E3": split_a["gates"]["E3"]["passed"],
        "E4": split_b["gates"]["E4"]["passed"],
        "E5": split_b["gates"]["E5"]["passed"],
        "E6": split_c["gates"]["E6"]["passed"],
    }
    all_passed = all(gate_summary.values())
    outcome = "supports" if all_passed else "contradicts"

    results = {
        "task_id": "T11",
        "serves": ["R4.1"],
        "baseline": {
            "design": DESIGN,
            "spec": SPEC,
            "material_name": MATERIAL_NAME,
            "material": MAT,
            "c_t_m_per_s": C_T_PA12,
            "E100_min_MPa": E100_MIN_MPA,
            "zero_tol_f": ZERO_TOL_F,
            "tiles": list(TILES),
            "load_fixed_N": W_FIXED_N,
            "delta_max_m": DELTA_MAX_M,
            "sigma_0_Pa": SIGMA_0_PA,
            "g_m_per_s2": G_ACCEL,
        },
        "split_a": split_a,
        "split_b": split_b,
        "split_c": split_c,
        "gate_summary": gate_summary,
        "all_primary_gates_passed": all_passed,
        "outcome": outcome,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
    }

    out_path = TASK_DIR / "t11_results.json"
    save_json(out_path, results)
    log(f"Wrote {out_path}")
    log(f"Gate summary: {gate_summary} -> outcome={outcome} (total_wall_s={results['total_wall_s']})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
