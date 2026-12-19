"""Read-only loader for all historical T20 archived records, baseline margin denominators,
and exact reproductions of the historical (G-Hist) and released v0.2.0 (G-Rel) guard rules.

Strictly read-only on C:/AI/AgenticMetamaterials/results/verification/ and work/tasks/T04/.
Never edits any parent-repo or upstream file.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import brentq

T20_DIR = Path(__file__).resolve().parent
WORK_DIR = T20_DIR.parent.parent
T04_DIR = WORK_DIR / "tasks" / "T04"
T15_DIR = WORK_DIR / "tasks" / "T15"
REPO_ROOT = Path(r"C:\AI\AgenticMetamaterials")
VERIF_DIR = REPO_ROOT / "results" / "verification"
DFX_DIR = VERIF_DIR / "dolfinx"
DFX_INP = DFX_DIR / "inputs"
DFX_RAW = DFX_DIR / "raw"
DFX_AMM = DFX_DIR / "amm"
V21_DIR = VERIF_DIR / "v21_heldout"
V15_FILE = VERIF_DIR / "v15" / "filters.json"
V18_FILE = VERIF_DIR / "v18" / "references.json"
V19_FILE = VERIF_DIR / "v19" / "rejudge.json"

V1C_CASES = [
    "cb_c0.6_w0.2_nu0.342",
    "cb_c0.8_w0.3_nu0.3",
    "cb_c0.5_w0.2_nu0.3",
    "cb_c0.6_w0.3_nu0.3",
    "cb_c0.7_w0.3_nu0.3",
    "tpms_schwarzp_d0.25_nu0.3",
    "strut_bcc_R0.27_r0.06_nu0.342",
    "thin_sl_c0.402_w0.061_nu0.3",
]

W1_CASES = [
    ("W1a", "cb_c0.8_w0.3_nu0.3", "primary_worst_dfx"),
    ("W1b", "strut_bcc_R0.27_r0.06_nu0.342", "primary_worst_amm_dual"),
    ("W1c", "cb_c0.6_w0.3_nu0.3", "secondary_completeness"),
]

W3_CASES = [
    ("W3a", "ho_cb_c0.6191_w0.0657_nu0.3", "heldout_A"),
    ("W3b", "ho_cb_c0.639_w0.0667_nu0.3", "heldout_A"),
    ("W3c", "ho_cb_c0.4759_w0.0613_nu0.3", "heldout_A"),
    ("W3d", "eng_316L_cb_c0.787_w0.06", "eng_316L"),
]


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dedup_records(recs: list[dict[str, Any]], decimals: int = 9) -> list[dict[str, Any]]:
    """Deduplicate archived k-point records preserving first occurrence order."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[float, ...]] = set()
    for r in recs:
        key = tuple(np.round(np.asarray(r["k"], dtype=np.float64), decimals).tolist())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def k_in_list(k: np.ndarray | list[float], ks: list[list[float]] | np.ndarray, atol: float = 1e-9) -> bool:
    ka = np.asarray(k, dtype=np.float64)
    return any(np.allclose(ka, np.asarray(q, dtype=np.float64), atol=atol) for q in ks)


def k_key_str(k: np.ndarray | list[float]) -> str:
    kp = np.asarray(k, dtype=np.float64) / np.pi
    return "_".join(f"{x:+.6f}".replace("+", "p").replace("-", "m").replace(".", "d") for x in kp)


def is_real_vertex_k(k: np.ndarray | list[float], tol: float = 1e-12) -> bool:
    """True iff k / pi is an integer triple (e.g. Gamma, X, M, R), so exp(i k.w) in {+1, -1}."""
    kp = np.asarray(k, dtype=np.float64) / np.pi
    return bool(np.linalg.norm(kp - np.round(kp)) <= tol)


# ---------------------------------------------------------------------------
# Reference extrapolation & grading (exact compare.py semantics)
# ---------------------------------------------------------------------------
def extrapolate_ref(h: list[float], E: list[float]) -> dict[str, Any]:
    """Exact compare.py / T04 reference extrapolation rule."""
    d12, d23 = float(E[1] - E[0]), float(E[2] - E[1])
    if d12 != 0.0 and d23 != 0.0 and d12 * d23 > 0.0 and abs(d23) < abs(d12):
        g = lambda p: (h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p) - d23 / d12
        try:
            p = float(brentq(g, 0.05, 12.0))
        except ValueError:
            p = None
        pu = None if p is None else float(np.clip(p, 0.5, 4.0))
        if pu is not None:
            r = (h[2] ** pu) / (h[1] ** pu - h[2] ** pu)
            p_clip = "clipped_low" if p < 0.5 else ("clipped_high" if p > 4.0 else "unclipped")
            return dict(
                mode="order-fit",
                p=p,
                p_used=pu,
                p_clip=p_clip,
                ext=float(E[2] + d23 * r),
                u=float(max(abs(d23) * r, 1e-4 * abs(E[2]))),
                seq=[float(x) for x in E],
                h=[float(x) for x in h],
            )
    return dict(
        mode="non-monotone",
        p=None,
        p_used=None,
        p_clip="none",
        ext=float(E[2]),
        u=float(max(abs(d12), abs(d23), 1e-4 * abs(E[2]))),
        seq=[float(x) for x in E],
        h=[float(x) for x in h],
    )


def classify_lo(s: float | None, ext: float, u: float) -> str:
    if s is None:
        return "no_safe_edge"
    return "sound" if s >= ext + 2.0 * u else ("marginal" if s >= ext - 2.0 * u else "unsound")


def classify_hi(s: float | None, ext: float, u: float) -> str:
    if s is None:
        return "no_safe_edge"
    return "sound" if s <= ext - 2.0 * u else ("marginal" if s <= ext + 2.0 * u else "unsound")


def grading_margin(side: str, s: float | None, ext: float, u: float) -> tuple[str, float | None]:
    """Positive distance of guarded endpoint s to nearest active grading boundary (ext +/- 2u)."""
    if side == "lo":
        v = classify_lo(s, ext, u)
        if s is None:
            return v, None
        if v == "sound":
            return v, float(s - (ext + 2.0 * u))
        if v == "marginal":
            return v, float(min((ext + 2.0 * u) - s, s - (ext - 2.0 * u)))
        return v, float((ext - 2.0 * u) - s)
    else:
        v = classify_hi(s, ext, u)
        if s is None:
            return v, None
        if v == "sound":
            return v, float((ext - 2.0 * u) - s)
        if v == "marginal":
            return v, float(min((ext + 2.0 * u) - s, s - (ext - 2.0 * u)))
        return v, float(s - (ext + 2.0 * u))


# ---------------------------------------------------------------------------
# Checker convergence guard: G-Hist (archived V1c/v15) and G-Rel (released v0.2.0)
# ---------------------------------------------------------------------------
CONVERGENCE_SAFETY = 2.0
P_MAX = 2.0
P_MIN = 0.25


def _order_fit(h: list[float], f: list[float], require_shrinking_step: bool = False) -> float | None:
    d12, d23 = float(f[1] - f[0]), float(f[2] - f[1])
    if d12 == 0.0 or d23 == 0.0 or d12 * d23 < 0.0:
        return None
    if require_shrinking_step and not (abs(d23) < abs(d12)):
        return None
    g = lambda p: (h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p) - d23 / d12
    try:
        return float(brentq(g, P_MIN, 8.0))
    except ValueError:
        return None


def edge_guard_eval(
    ns: list[int],
    f: list[float],
    ph: list[float],
    side: str,
    rule: str,
    safety: float = CONVERGENCE_SAFETY,
) -> tuple[float | None, dict[str, Any]]:
    """Evaluate single-edge guard under:
      - rule == 'G-Hist': archived V1c/E4 guard (raw-step test + allows monotone drift inside phase noise)
      - rule == 'G-V15':  archived v15/v21 pre-confirm guard (raw-step test + drift_toward_claim veto)
      - rule == 'G-Rel':  released v0.2.0 guard (order equation without raw-step test + drift_toward_claim veto)
    """
    h = [1.0 / n for n in ns]
    d12, d23 = float(f[1] - f[0]), float(f[2] - f[1])
    P = float(max(ph) - min(ph)) if ph else 0.0
    noise = bool(P > 0.0 and abs(d12) <= safety * P and abs(d23) <= safety * P)
    toward = bool(d12 * d23 > 0.0 and (d23 > 0.0 if side == "lo" else d23 < 0.0))

    req_shrink = rule in ("G-Hist", "G-V15")
    veto_toward = rule in ("G-V15", "G-Rel")

    p = _order_fit(h, f, require_shrinking_step=req_shrink)
    if p is not None:
        pu = min(p, P_MAX)
        r = (h[2] ** pu) / (h[1] ** pu - h[2] ** pu)
        ext, err = float(f[2] + d23 * r), float(abs(d23) * r)
        branch = "order-fit"
        p_cap = "capped_pmax" if p > P_MAX else "uncapped"
    elif noise and (not veto_toward or not toward):
        ext, err = float(f[2]), P
        branch = "noise"
        p_cap = "none"
    elif noise and veto_toward and toward:
        return None, dict(
            branch="drift_toward_claim",
            p=None,
            p_used=None,
            p_cap="none",
            extrapolated=None,
            remaining=None,
            phase_spread=P,
            noise=True,
            drift_toward_claim=True,
            reason="monotone drift toward the claim without an admissible convergence order",
        )
    else:
        return None, dict(
            branch="fail",
            p=None,
            p_used=None,
            p_cap="none",
            extrapolated=None,
            remaining=None,
            phase_spread=P,
            noise=False,
            drift_toward_claim=toward,
            reason="edge sequence neither convergent nor within phase noise",
        )

    sgn = 1.0 if side == "lo" else -1.0
    cands = [float(x) for x in f] + [float(x) for x in ph] + [ext + sgn * safety * err]
    safe = float(max(cands) if side == "lo" else min(cands))
    return safe, dict(
        branch=branch,
        p=p,
        p_used=min(p, P_MAX) if p is not None else None,
        p_cap=p_cap,
        extrapolated=ext,
        remaining=err,
        phase_spread=P,
        noise=noise,
        drift_toward_claim=toward,
    )


def gap_convergence_eval(
    edges: dict[int, tuple[float, float]],
    phase_edges: list[tuple[float, float]],
    f_lo: float,
    f_hi: float,
    rule: str,
    safety: float = CONVERGENCE_SAFETY,
) -> dict[str, Any]:
    items = sorted((int(k), v) for k, v in edges.items())[-3:]
    ns = [k for k, _ in items]
    lo_seq = [float(v[0]) for _, v in items]
    hi_seq = [float(v[1]) for _, v in items]
    ph_lo = [float(e[0]) for e in phase_edges]
    ph_hi = [float(e[1]) for e in phase_edges]

    lo_safe, lo_info = edge_guard_eval(ns, lo_seq, ph_lo, "lo", rule=rule, safety=safety)
    hi_safe, hi_info = edge_guard_eval(ns, hi_seq, ph_hi, "hi", rule=rule, safety=safety)
    passed = bool(
        lo_safe is not None
        and hi_safe is not None
        and lo_safe < hi_safe
        and f_lo >= lo_safe
        and f_hi <= hi_safe
    )
    return dict(
        rule=rule,
        ns=ns,
        lower_edge=lo_info,
        upper_edge=hi_info,
        safe_interval=[lo_safe, hi_safe],
        passed=passed,
    )


def checker_public_verdict(
    conv: dict[str, Any],
    claim: tuple[float, float],
    all_counts_passed: bool,
    feature_passed: bool | None = None,
    edges_all: list[tuple[float, float]] | None = None,
    safety: float = CONVERGENCE_SAFETY,
    density_spread: float | None = None,
    max_density_spread: float = 0.01,
) -> str:
    """Reproduce amm.certify.gap_verdict + density_spread <= 0.01 + optional feature withholding."""
    f_lo, f_hi = float(claim[0]), float(claim[1])
    density_ok = True if density_spread is None else bool(float(density_spread) <= max_density_spread)
    passed = bool(all_counts_passed and conv["passed"] and density_ok)
    if passed:
        v = "certified"
    else:
        lo_i, hi_i = conv["lower_edge"], conv["upper_edge"]
        if lo_i.get("extrapolated") is not None and hi_i.get("extrapolated") is not None and edges_all:
            lo_e = lo_i.get("remaining") or 0.0
            hi_e = hi_i.get("remaining") or 0.0
            lo_lower = min([e[0] for e in edges_all] + [lo_i["extrapolated"] - safety * lo_e])
            hi_upper = max([e[1] for e in edges_all] + [hi_i["extrapolated"] + safety * hi_e])
            if lo_lower > f_lo or hi_upper < f_hi:
                v = "refuted"
            else:
                v = "undetermined"
        else:
            v = "undetermined"
    if feature_passed is False and v == "certified":
        v = "undetermined"
    return v


# ---------------------------------------------------------------------------
# Case specification & archived data loader
# ---------------------------------------------------------------------------
def load_case_archive(case: str) -> dict[str, Any]:
    """Load complete immutable archive metadata for any V1c, W3 held-out, or 316L case."""
    inp = load_json(DFX_INP / f"{case}.json")
    nb = int(inp["below_band"])
    nu = float(inp["nu"])
    exact = inp["geometry"] is not None

    raw_dir = DFX_RAW / case
    q2_levels: dict[int, dict[str, Any]] = {}
    for p in sorted(raw_dir.glob("q2_n*.json")):
        n_str = p.stem.replace("q2_n", "")
        if n_str.isdigit():
            q2_levels[int(n_str)] = load_json(p)

    q1_dfx = load_json(raw_dir / "q1id_n20.json") if (raw_dir / "q1id_n20.json").exists() else None
    q1_amm = load_json(DFX_AMM / f"{case}_id_n20_ks_id.json") if (DFX_AMM / f"{case}_id_n20_ks_id.json").exists() else None

    # Determine reference levels matching historical protocol
    if case in V1C_CASES:
        lv = [10, 15, 20] if exact else [16, 20, 30]
        n4 = 30 if exact else 40
        levels_ref = [lv[1], lv[2], n4] if n4 in q2_levels else lv
        levels_coarse = lv
        amm_block = dict(inp["amm"])
        amm_ns = sorted(int(k) for k in amm_block["edges"].keys())
        amm_phase_n = amm_ns[1]
        # Reconstruct exact K_37 from inp["ks"]
        ks_37 = (
            list(inp["ks"]["path"])
            + list(inp["ks"]["interior"])
            + list(inp["ks"]["adversarial"])
        )
        source_kind = "v1c"
        hist_rule = "G-Hist"
        cert_raw = None
    elif case.startswith("ho_cb_"):
        levels_ref = [15, 20, 30]
        levels_coarse = [15, 20, 30]
        cert_raw = load_json(V21_DIR / "certs" / f"{case}_A.json")
        b = cert_raw["blocks"]["bloch"]
        conv = b.get("convergence")
        amm_ns = [20, 30, 40]
        amm_phase_n = 30
        # Reconstruct K_37 from amm.bloch.kpath(4) + ibz_interior(10, seed=0) + adversarial["ks"] * pi
        ks_37 = None  # reconstructed cleanly via amm.bloch when needed
        amm_block = {
            "edges": conv["edges"] if conv else None,
            "phase_edges": conv["phase_edges"] if conv else None,
            "safe_interval": conv["safe_interval"] if conv else [None, None],
            "edge_k_kept": b.get("edge_k_kept"),
            "adversarial_ks_over_pi": (b.get("adversarial") or {}).get("ks"),
            "resolutions": b.get("resolutions"),
            "verdict": b.get("verdict"),
            "feature": b.get("feature"),
            "passed": b.get("passed"),
            "density_spread": b.get("density_spread"),
        }
        source_kind = "heldout_A"
        hist_rule = "G-Rel"
    elif case == "eng_316L_cb_c0.787_w0.06":
        levels_ref = [15, 20, 30]
        levels_coarse = [15, 20, 30]
        v15 = load_json(V15_FILE)["cells"]["316L"]
        v19 = load_json(V19_FILE)["filters"]["316L"]
        b = v15["bloch"]
        amm_ns = [30, 40, 60]
        amm_phase_n = 40
        ks_37 = None
        amm_block = {
            "edges": b["convergence"]["edges"],
            "phase_edges": b["convergence"]["phase_edges"],
            "safe_interval_v15": b["convergence"]["safe_interval"],
            "safe_interval_v19": v19["safe_interval"],
            "safe_interval": v19["safe_interval"],
            "edge_k_kept": b.get("edge_k_kept"),
            "adversarial_ks_over_pi": (b.get("adversarial") or {}).get("ks"),
            "resolutions": b.get("resolutions"),
            "verdict_v15": b.get("verdict"),
            "verdict_v19": v19.get("gap_verdict"),
            "feature": b.get("feature"),
            "passed_v15": b.get("passed"),
            "passed_v19": v19["after"] == "certified",
            "density_spread": b.get("density_spread"),
        }
        source_kind = "eng_316L"
        hist_rule = "G-Rel"
        cert_raw = {"v15": v15, "v19": v19}
    else:
        raise ValueError(f"Unknown case: {case}")

    ks_ref = [r["k"] for r in dedup_records(q2_levels[levels_ref[-1]]["records"])]
    ks_coarse = [r["k"] for r in dedup_records(q2_levels[levels_coarse[-1]]["records"])]

    claim_pair = [float(inp["claim"][0]), float(inp["claim"][1])]
    if source_kind == "heldout_A" and cert_raw is not None:
        bc = cert_raw["blocks"]["bloch"]["claim"]
        claim_pair = [float(bc["f_lo"]), float(bc["f_hi"])]

    return {
        "case": case,
        "source_kind": source_kind,
        "hist_rule": hist_rule,
        "spec": inp["spec"],
        "geometry": inp["geometry"],
        "nu": nu,
        "below_band": nb,
        "model": "exact" if exact else "fcm",
        "claim": claim_pair,
        "fcm_info": inp.get("fcm_info") or {},
        "q2_levels": q2_levels,
        "q1_dfx": q1_dfx,
        "q1_amm": q1_amm,
        "levels_ref": levels_ref,
        "levels_coarse": levels_coarse,
        "ks_ref": ks_ref,
        "ks_coarse": ks_coarse,
        "amm": amm_block,
        "amm_ns": amm_ns,
        "amm_phase_n": amm_phase_n,
        "ks_37_exact": ks_37,
        "cert_raw": cert_raw,
    }


def verify_baseline_reproduction() -> dict[str, Any]:
    """Self-test: reproduce archived summary.csv, G-Hist, G-Rel, and Section 5 margin denominators."""
    with open(DFX_DIR / "summary.csv", "r", encoding="utf-8") as fh:
        summary_rows = {r["case"]: r for r in csv.DictReader(fh)}

    v21_res = load_json(V21_DIR / "results.json")["cells"]
    v18 = load_json(V18_FILE)["316L"]["gap"]
    v19 = load_json(V19_FILE)["filters"]["316L"]

    report: list[dict[str, Any]] = []
    max_err_ref = 0.0
    max_err_safe = 0.0

    for case in V1C_CASES + [c for _, c, _ in W3_CASES]:
        arch = load_case_archive(case)
        nb = arch["below_band"]
        levels = arch["levels_ref"]
        ks_ref = arch["ks_ref"]
        h = [1.0 / n for n in levels]
        E_lo, E_hi = [], []
        for n in levels:
            recs = [r for r in dedup_records(arch["q2_levels"][n]["records"]) if k_in_list(r["k"], ks_ref)]
            E_lo.append(max(r["f"][nb - 1] for r in recs))
            E_hi.append(min(r["f"][nb] for r in recs))
        ref_lo = extrapolate_ref(h, E_lo)
        ref_hi = extrapolate_ref(h, E_hi)

        # Check against historical archived summary
        if case in summary_rows:
            sr = summary_rows[case]
            sj = load_json(DFX_DIR / f"{case}.json")
            max_err_ref = max(
                max_err_ref,
                abs(ref_lo["ext"] - float(sr["ref_lo"])),
                abs(ref_lo["u"] - float(sr["u_lo"])),
                abs(ref_hi["ext"] - float(sr["ref_hi"])),
                abs(ref_hi["u"] - float(sr["u_hi"])),
            )
            # Also verify coarse_reference on ks_coarse = L[levels_coarse[-1]] bit-for-bit
            lv_c = arch["levels_coarse"]
            ks_c = arch["ks_coarse"]
            h_c = [1.0 / n for n in lv_c]
            Ec_lo, Ec_hi = [], []
            for n in lv_c:
                rc_n = [r for r in dedup_records(arch["q2_levels"][n]["records"]) if k_in_list(r["k"], ks_c)]
                Ec_lo.append(max(r["f"][nb - 1] for r in rc_n))
                Ec_hi.append(min(r["f"][nb] for r in rc_n))
            cref_lo = extrapolate_ref(h_c, Ec_lo)
            cref_hi = extrapolate_ref(h_c, Ec_hi)
            max_err_ref = max(
                max_err_ref,
                abs(cref_lo["ext"] - float(sj["coarse_reference"]["ref_lo"]["ext"])),
                abs(cref_lo["u"] - float(sj["coarse_reference"]["ref_lo"]["u"])),
                abs(cref_hi["ext"] - float(sj["coarse_reference"]["ref_hi"]["ext"])),
                abs(cref_hi["u"] - float(sj["coarse_reference"]["ref_hi"]["u"])),
            )
            edges = {int(k): tuple(v) for k, v in arch["amm"]["edges"].items()}
            ph = [tuple(x) for x in arch["amm"]["phase_edges"]]
            g_hist = gap_convergence_eval(edges, ph, arch["claim"][0], arch["claim"][1], rule="G-Hist")
            g_rel = gap_convergence_eval(edges, ph, arch["claim"][0], arch["claim"][1], rule="G-Rel")
            s_lo_hist, s_hi_hist = arch["amm"]["safe_interval"]
            max_err_safe = max(
                max_err_safe,
                abs(g_hist["safe_interval"][0] - s_lo_hist),
                abs(g_hist["safe_interval"][1] - s_hi_hist),
            )
            s_lo, s_hi = g_hist["safe_interval"]
        elif case in v21_res:
            vr = v21_res[case]
            max_err_ref = max(
                max_err_ref,
                abs(ref_lo["ext"] - float(vr["ref_lo"]["ext"])),
                abs(ref_hi["ext"] - float(vr["ref_hi"]["ext"])),
            )
            if arch["amm"]["edges"] is not None:
                edges = {int(k): tuple(v) for k, v in arch["amm"]["edges"].items()}
                ph = [tuple(x) for x in arch["amm"]["phase_edges"]]
                g_rel = gap_convergence_eval(edges, ph, arch["claim"][0], arch["claim"][1], rule="G-Rel")
                s_lo, s_hi = g_rel["safe_interval"]
                arch_s = arch["amm"]["safe_interval"]
                for a, b in zip(g_rel["safe_interval"], arch_s):
                    assert (a is None) == (b is None), (case, a, b)
                    if a is not None:
                        max_err_safe = max(max_err_safe, abs(a - b))
            else:
                s_lo, s_hi = None, None
        else:
            # 316L
            max_err_ref = max(
                max_err_ref,
                abs(ref_lo["ext"] - float(v18["ref_lo"]["ext"])),
                abs(ref_hi["ext"] - float(v18["ref_hi"]["ext"])),
            )
            edges = {int(k): tuple(v) for k, v in arch["amm"]["edges"].items()}
            ph = [tuple(x) for x in arch["amm"]["phase_edges"]]
            g_v15 = gap_convergence_eval(edges, ph, arch["claim"][0], arch["claim"][1], rule="G-V15")
            g_rel = gap_convergence_eval(edges, ph, arch["claim"][0], arch["claim"][1], rule="G-Rel")
            assert g_v15["safe_interval"][1] is None
            max_err_safe = max(
                max_err_safe,
                abs(g_rel["safe_interval"][0] - v19["safe_interval"][0]),
                abs(g_rel["safe_interval"][1] - v19["safe_interval"][1]),
            )
            s_lo, s_hi = g_rel["safe_interval"]

        v_lo, m_lo = grading_margin("lo", s_lo, ref_lo["ext"], ref_lo["u"])
        v_hi, m_hi = grading_margin("hi", s_hi, ref_hi["ext"], ref_hi["u"])
        m_eff_lo = min(m_lo, ref_lo["u"]) if (m_lo is not None and m_lo > 0) else ref_lo["u"]
        m_eff_hi = min(m_hi, ref_hi["u"]) if (m_hi is not None and m_hi > 0) else ref_hi["u"]
        report.append(
            dict(
                case=case,
                v_lo=v_lo,
                m_lo=m_lo,
                u_lo=ref_lo["u"],
                tau_lo=0.10 * m_eff_lo,
                v_hi=v_hi,
                m_hi=m_hi,
                u_hi=ref_hi["u"],
                tau_hi=0.10 * m_eff_hi,
            )
        )

    return dict(
        max_err_ref=max_err_ref,
        max_err_safe=max_err_safe,
        exact_bit_reproduction=bool(max_err_ref <= 1e-14 and max_err_safe <= 1e-14),
        rows=report,
    )


if __name__ == "__main__":
    res = verify_baseline_reproduction()
    print(f"max_err_ref = {res['max_err_ref']:.3e}, max_err_safe = {res['max_err_safe']:.3e}, ok = {res['exact_bit_reproduction']}")
    for r in res["rows"]:
        print(
            f"  {r['case']:32s} | lo: {r['v_lo']:12s} tau={r['tau_lo']:.3e} | hi: {r['v_hi']:12s} tau={r['tau_hi']:.3e}"
        )
