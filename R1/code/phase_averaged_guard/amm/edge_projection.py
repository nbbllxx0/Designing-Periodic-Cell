"""Central edge-status projection and feature-resolution gate for Bloch gap results.

Zero-dependency pure-Python module (stdlib only) so it is imported directly by
`amm.certify` and `amm.tools` (automatically entering `amm.certify.CHECKER_FILES`)
and loaded from source by `app.outcomes` without importing `amm`, MKL, PARDISO, or torch.

Contract:
  - Feature resolution is a prerequisite for exposing any public guarded gap endpoint
    (`safe_interval`), guarded margin (`margins`), fit-based certification, or fit-based
    refutation.
  - Independent bound refutations (`amm.bounds`) and independent geometry refutations
    (`invalid_geometry`, `empty geometry`) are preserved unchanged.
  - Raw diagnostic frequencies (`convergence.edges`, `convergence.phase_edges`,
    `convergence.edge_search`, `adversarial.search_edges`) remain untouched and distinct
    from public guarded acceptance fields.
  - On feature failure, both public guarded endpoints are `[None, None]`, `margins` is
    `None`, `edge_status` is `"unresolved"`, and `edge_reason` states the feature failure.
"""
from __future__ import annotations

import copy
from typing import Any, Callable

FEATURE_MIN_VOXELS = 3.0
CONVERGENCE_SAFETY = 2.0
P_MAX = 2.0
P_MIN = 0.25
PHASE_GROWTH_FACTOR = 3.0
INDEPENDENT_GEOMETRY_REASONS = ("invalid_geometry", "empty geometry")
_RESONATOR_KINDS = ("cube_bars", "sphere_ligaments")
_STRUT_KINDS = ("sc", "bcc", "octet")
_TPMS_KINDS = ("gyroid", "schwarz_p", "diamond", "iwp")
FAMILY_OF = {
    **{k: "tpms" for k in _TPMS_KINDS},
    **{k: "struts" for k in _STRUT_KINDS},
    **{k: "resonator" for k in _RESONATOR_KINDS},
}


def normalize_spec(spec: dict | None) -> dict | None:
    """Ensure a design/spec dict carries its `family` key when `kind` is recognized."""
    if not isinstance(spec, dict):
        return None
    if spec.get("family"):
        return spec
    kind = spec.get("kind")
    if kind in FAMILY_OF:
        return dict(spec, family=FAMILY_OF[kind])
    return spec


def feature_unresolved_reason(feat: dict) -> str:
    return (
        f"load-path feature {feat['size']:.4g} a spans {feat['voxels']:.2f} voxels at "
        f"n = {feat['n']} (< {feat['min_voxels']:g}): raise the resolution"
    )


def is_independent_geometry_refutation(verdict: dict | None, report: dict | None = None) -> bool:
    """True for refutations that stem purely from invalid/empty geometry (not from a convergence fit)."""
    if not isinstance(verdict, dict) or verdict.get("verdict") != "refuted":
        return False
    reason = str(verdict.get("reason") or "").strip().lower()
    if reason in INDEPENDENT_GEOMETRY_REASONS:
        return True
    if isinstance(report, dict):
        rep_reason = str(report.get("reason") or "").strip().lower()
        if rep_reason in INDEPENDENT_GEOMETRY_REASONS:
            return True
    return False


def parametric_feature_check(spec: dict | None, n: int, min_voxels: float = FEATURE_MIN_VOXELS) -> dict | None:
    """Exact pure-Python feature check for parametric families (resonator, struts); None for TPMS."""
    if not isinstance(spec, dict) or n is None or n <= 0:
        return None
    kind = spec.get("kind")
    fam = spec.get("family")
    params = spec.get("params") or {}
    if fam == "resonator" or kind in _RESONATOR_KINDS:
        if "w" not in params:
            return None
        size = float(params["w"])
        method = "parameter w (bar width)"
    elif fam == "struts" or kind in _STRUT_KINDS:
        if "r" not in params:
            return None
        size = float(2.0 * float(params["r"]))
        method = "parameter 2r (strut diameter)"
    else:
        return None
    vox = size * int(n)
    return dict(
        size=size,
        method=method,
        n=int(n),
        voxels=float(vox),
        min_voxels=float(min_voxels),
        passed=bool(vox >= min_voxels),
    )


def _bloch_max_n(bloch: dict | None, default_n: int | None = None) -> int | None:
    if not isinstance(bloch, dict):
        return int(default_n) if default_n is not None else None
    conv = bloch.get("convergence")
    if isinstance(conv, dict) and isinstance(conv.get("edges"), dict) and conv["edges"]:
        try:
            return max(int(k) for k in conv["edges"])
        except (TypeError, ValueError):
            pass
    res = bloch.get("resolutions")
    if isinstance(res, dict) and res:
        try:
            return max(int(k) for k in res)
        except (TypeError, ValueError):
            pass
    feat = bloch.get("feature") or ((bloch.get("verdict") or {}).get("feature") if isinstance(bloch.get("verdict"), dict) else None)
    if isinstance(feat, dict) and feat.get("n") is not None:
        return int(feat["n"])
    return int(default_n) if default_n is not None else None


def resolve_bloch_feature(
    bloch: dict | None,
    spec: dict | None = None,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    static_feature_size: float | None = None,
    default_n: int | None = None,
) -> dict | None:
    """Resolve the load-path feature check dict for a live, rescored, or legacy Bloch block."""
    spec = normalize_spec(spec)
    n_max = _bloch_max_n(bloch, default_n=default_n)
    if feature_eval is not None and isinstance(spec, dict) and spec.get("family") and n_max is not None:
        return feature_eval(spec, n_max, feature_min_voxels)
    stored = None
    if isinstance(bloch, dict):
        stored = bloch.get("feature")
        if not isinstance(stored, dict) and isinstance(bloch.get("verdict"), dict):
            stored = bloch["verdict"].get("feature")
    if isinstance(stored, dict) and "passed" in stored and "size" in stored:
        if stored.get("min_voxels") == feature_min_voxels:
            return dict(stored)
        n_use = int(stored.get("n") or n_max or 0)
        if n_use > 0:
            vox = float(stored["size"]) * n_use
            return dict(
                size=float(stored["size"]),
                method=stored.get("method", "stored feature size"),
                n=n_use,
                voxels=vox,
                min_voxels=float(feature_min_voxels),
                passed=bool(vox >= feature_min_voxels),
            )
    if spec is not None and n_max is not None:
        p = parametric_feature_check(spec, n_max, feature_min_voxels)
        if p is not None:
            return p
        if static_feature_size is not None:
            vox = float(static_feature_size) * n_max
            return dict(
                size=float(static_feature_size),
                method="stored feature size",
                n=int(n_max),
                voxels=vox,
                min_voxels=float(feature_min_voxels),
                passed=bool(vox >= feature_min_voxels),
            )
    return None


def withhold_verdict(verdict: dict | None, feat: dict, report: dict | None = None) -> dict:
    """Withhold fit-based certification AND fit-based refutation when load-path feature fails.

    Independent geometry refutations (`invalid_geometry`, `empty geometry`) are preserved.
    """
    why = feature_unresolved_reason(feat)
    out = dict(verdict) if isinstance(verdict, dict) else dict(verdict="undetermined")
    if is_independent_geometry_refutation(out, report):
        out["feature"] = dict(feat)
        return out
    if isinstance(out.get("targets"), dict):
        out["targets"] = {
            k: ("undetermined" if v in ("certified", "refuted") else v)
            for k, v in out["targets"].items()
        }
    v = out.get("verdict")
    if v in ("certified", "refuted"):
        if v == "refuted":
            out["suppressed_fit_refutation"] = True
        out.update(verdict="undetermined", reason=why)
    elif v == "undetermined":
        prev = out.get("reason")
        if not prev:
            out["reason"] = why
        elif "load-path feature" not in str(prev):
            out["reason"] = f"{why} ({prev})"
    else:
        out.update(verdict="undetermined", reason=why)
    out["feature"] = dict(feat)
    return out


def _claim_bounds(bloch: dict | None) -> tuple[float | None, float | None]:
    if not isinstance(bloch, dict):
        return None, None
    claim = bloch.get("claim")
    if isinstance(claim, dict) and claim.get("f_lo") is not None and claim.get("f_hi") is not None:
        return float(claim["f_lo"]), float(claim["f_hi"])
    if isinstance(claim, (list, tuple)) and len(claim) == 2 and claim[0] is not None and claim[1] is not None:
        return float(claim[0]), float(claim[1])
    return None, None


def _numeric_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _fit_order(h: list[float], f: list[float]) -> float | None:
    """Pure-Python order equation solver matching `amm.bloch._order`: fitted order p in [P_MIN, 8]
    of f = f0 + C h^p through three points (h1 > h2 > h3), or None if non-monotone or out of range."""
    d12, d23 = f[1] - f[0], f[2] - f[1]
    if d12 == 0 or d23 == 0 or d12 * d23 < 0:
        return None
    ratio = d23 / d12

    def g(p: float) -> float:
        return (h[1] ** p - h[2] ** p) / (h[0] ** p - h[1] ** p) - ratio

    lo, hi = P_MIN, 8.0
    glo, ghi = g(lo), g(hi)
    if glo == 0.0:
        return lo
    if ghi == 0.0:
        return hi
    if glo * ghi > 0:
        return None
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if gm == 0.0 or (hi - lo) <= 1e-14 * max(1.0, abs(mid)):
            return mid
        if (glo > 0 and gm > 0) or (glo < 0 and gm < 0):
            lo, glo = mid, gm
        else:
            hi, ghi = mid, gm
    return 0.5 * (lo + hi)


def _edge_guard_pure(
    ns: list[int],
    f: list[float | None],
    ph: list[float | None],
    safety: float,
    side: str,
    per_n_phases: list[list[float | None]] | None = None,
) -> tuple[float | None, dict]:
    """Pure-Python equivalent of `amm.bloch._edge_guard` (phase-averaged, phase-spread-guarded rule)."""
    h = [1.0 / n for n in ns]
    sgn = 1 if side == "lo" else -1
    multi_res = (
        per_n_phases is not None
        and len(per_n_phases) == 3
        and all(isinstance(v, (list, tuple)) and len(v) >= 2 for v in per_n_phases)
    )
    if multi_res:
        if any(x is None for v in per_n_phases for x in v):
            return None, dict(
                p=None,
                count_crossed=True,
                branch="abstain_count_crossed",
                reason="mode crossed claim endpoint on a finer mesh or grid phase",
            )
        m = [float(sum(v) / len(v)) for v in per_n_phases]
        Ps = [float(max(v) - min(v)) for v in per_n_phases]
        allv = [float(x) for v in per_n_phases for x in v]
        P_guard = max(Ps[1], Ps[2])
        P_noise = Ps[2]
    else:
        if any(x is None for x in f) or (ph and any(x is None for x in ph)):
            return None, dict(
                p=None,
                count_crossed=True,
                branch="abstain_count_crossed",
                reason="mode crossed claim endpoint on a finer mesh or grid phase",
            )
        m = [float(x) for x in f]
        Ps = None
        allv = list(m) + [float(x) for x in (ph or [])]
        P_leg = (max(ph) - min(ph)) if ph else 0.0
        P_guard = float(P_leg)
        P_noise = float(P_leg)

    d12, d23 = m[1] - m[0], m[2] - m[1]
    d13 = m[2] - m[0]
    toward = d12 * d23 > 0 and (d23 > 0 if side == "lo" else d23 < 0)

    if multi_res and Ps[2] > PHASE_GROWTH_FACTOR * max(Ps[1], 1e-4 * max(abs(m[2]), 1.0)) and Ps[2] > abs(d23):
        return None, dict(
            p=None,
            phase_spread=P_guard,
            phase_spread_noise=P_noise,
            phase_spreads_by_res=Ps,
            phase_means=m,
            phase_growth_veto=True,
            branch="abstain_phase_growth",
            reason="grid-phase spread grew sharply on the finest mesh, indicating unresolved phase sensitivity or mode crossing",
        )

    noise = P_noise > 0 and abs(d12) <= safety * P_noise and abs(d23) <= safety * P_noise
    p = _fit_order(h, m)
    if p is not None:
        pu = min(p, P_MAX)
        r23 = h[2] ** pu / (h[1] ** pu - h[2] ** pu)
        r13 = h[2] ** pu / (h[0] ** pu - h[2] ** pu)
        e_fit = max(abs(d23) * r23, abs(d13) * r13)
        ext = m[2] + (1.0 if d23 > 0 else -1.0) * e_fit
        err = e_fit + P_guard
        branch = "order-fit"
    elif noise and not toward:
        e_fit = abs(d23)
        ext = m[2]
        err = max(abs(d23), P_guard)
        branch = "noise"
    elif noise:
        return None, dict(
            p=None,
            phase_spread=P_guard,
            phase_spread_noise=P_noise,
            phase_spreads_by_res=Ps,
            phase_means=m,
            drift_toward_claim=True,
            branch="abstain_toward_no_order",
            reason="monotone drift toward the claim without an admissible convergence order",
        )
    else:
        return None, dict(
            p=None,
            phase_spread=P_guard,
            phase_spread_noise=P_noise,
            phase_spreads_by_res=Ps,
            phase_means=m,
            branch="abstain_not_convergent",
            reason="edge sequence neither convergent nor within phase noise",
        )

    cands = list(allv) + [ext + sgn * safety * err, m[2] + sgn * safety * P_guard]
    safe = max(cands) if side == "lo" else min(cands)
    return safe, dict(
        p=p,
        p_used=min(p, P_MAX) if p is not None else None,
        extrapolated=ext,
        remaining=err,
        fit_remaining=e_fit,
        phase_spread=P_guard,
        phase_spread_noise=P_noise,
        phase_spreads_by_res=Ps,
        phase_means=m,
        branch=branch,
        noise=bool(noise),
        drift_toward_claim=bool(toward),
    )


def evaluate_gap_convergence(
    edges: dict,
    f_lo: float,
    f_hi: float,
    safety: float = CONVERGENCE_SAFETY,
    phase_edges: list | None = None,
    phase_edges_by_res: dict | None = None,
) -> dict:
    """Pure-Python equivalent of `amm.bloch.gap_convergence` (zero amm/scipy/torch dependency)."""
    norm_edges = {int(n): [_numeric_or_none(v[0]), _numeric_or_none(v[1])] for n, v in edges.items()}
    ph_lo = [_numeric_or_none(e[0]) for e in phase_edges] if phase_edges else []
    ph_hi = [_numeric_or_none(e[1]) for e in phase_edges] if phase_edges else []
    norm_by_res = (
        {int(n): [[_numeric_or_none(e[0]), _numeric_or_none(e[1])] for e in vals] for n, vals in phase_edges_by_res.items()}
        if phase_edges_by_res
        else None
    )
    if len(norm_edges) >= 3:
        items = sorted(norm_edges.items())[-3:]
        ns = [n for n, _ in items]
        use_multi = norm_by_res is not None and all(n in norm_by_res and len(norm_by_res[n]) >= 2 for n in ns)
        per_lo = [[e[0] for e in norm_by_res[n]] for n in ns] if use_multi else None
        per_hi = [[e[1] for e in norm_by_res[n]] for n in ns] if use_multi else None
        lo_safe, lo_info = _edge_guard_pure(ns, [e[0] for _, e in items], ph_lo, safety, "lo", per_n_phases=per_lo)
        hi_safe, hi_info = _edge_guard_pure(ns, [e[1] for _, e in items], ph_hi, safety, "hi", per_n_phases=per_hi)
        ok = lo_safe is not None and hi_safe is not None and lo_safe < hi_safe and f_lo >= lo_safe and f_hi <= hi_safe
        out = dict(
            edges=norm_edges,
            mode="three-resolution-phase-averaged" if use_multi else "three-resolution",
            lower_edge=lo_info,
            upper_edge=hi_info,
            phase_edges=copy.deepcopy(phase_edges),
            safe_interval=[lo_safe, hi_safe],
            safety=safety,
            passed=bool(ok),
        )
        if norm_by_res is not None:
            out["phase_edges_by_res"] = norm_by_res
        return out
    (n1, (lo1, hi1)), (n2, (lo2, hi2)) = sorted(norm_edges.items())[-2:]
    if None in (lo1, hi1, lo2, hi2) or any(x is None for x in ph_lo + ph_hi):
        return dict(
            edges=norm_edges,
            mode="two-resolution O(h)",
            phase_edges=copy.deepcopy(phase_edges),
            safe_interval=[None, None],
            safety=safety,
            passed=False,
        )
    r = (1.0 / n2) / (1.0 / n1 - 1.0 / n2)
    lo_ext, hi_ext = lo2 + (lo2 - lo1) * r, hi2 + (hi2 - hi1) * r
    lo_safe = max(
        lo1,
        lo2,
        lo_ext + safety * abs(lo2 - lo1),
        *ph_lo,
        *([max(ph_lo) + safety * (max(ph_lo) - min(ph_lo))] if ph_lo else []),
    )
    hi_safe = min(
        hi1,
        hi2,
        hi_ext - safety * abs(hi2 - hi1),
        *ph_hi,
        *([min(ph_hi) - safety * (max(ph_hi) - min(ph_hi))] if ph_hi else []),
    )
    return dict(
        edges=norm_edges,
        mode="two-resolution O(h)",
        extrapolated=[lo_ext, hi_ext],
        phase_edges=copy.deepcopy(phase_edges),
        safe_interval=[lo_safe, hi_safe],
        safety=safety,
        passed=bool(lo_safe < hi_safe and f_lo >= lo_safe and f_hi <= hi_safe),
    )


def evaluate_gap_verdict(report: dict) -> dict:
    """Pure-Python equivalent of `amm.certify.gap_verdict`."""
    feat = report.get("feature")
    feat_failed = isinstance(feat, dict) and feat.get("passed") is False
    if report.get("passed") and not feat_failed:
        return dict(verdict="certified")
    c = report.get("convergence")
    claim = report.get("claim") or {}
    if (
        not feat_failed
        and c
        and claim
        and (c.get("lower_edge") or {}).get("extrapolated") is not None
        and (c.get("upper_edge") or {}).get("extrapolated") is not None
    ):
        s = c.get("safety", CONVERGENCE_SAFETY)
        edges_raw = list((c.get("edges") or {}).values()) + list(c.get("phase_edges") or [])
        for vals in (c.get("phase_edges_by_res") or {}).values():
            edges_raw.extend(vals or [])
        lo_vals = [e[0] for e in edges_raw if e and e[0] is not None]
        hi_vals = [e[1] for e in edges_raw if e and e[1] is not None]
        lo, hi = c["lower_edge"], c["upper_edge"]
        lo_e = lo.get("remaining") or 0.0
        hi_e = hi.get("remaining") or 0.0
        lo_lower = min(lo_vals + [lo["extrapolated"] - s * lo_e])
        hi_upper = max(hi_vals + [hi["extrapolated"] + s * hi_e])
        if lo_lower > claim["f_lo"]:
            return dict(verdict="refuted", reason=f"lower edge >= {lo_lower:.5g} > f_lo {claim['f_lo']:.5g}")
        if hi_upper < claim["f_hi"]:
            return dict(verdict="refuted", reason=f"upper edge <= {hi_upper:.5g} < f_hi {claim['f_hi']:.5g}")
    res = report.get("resolutions") or {}
    for side, name in (("lower_edge", "lower"), ("upper_edge", "upper")):
        e = (c or {}).get(side) or {}
        if e.get("reason") and not any((r or {}).get("n_failures") for r in res.values()):
            return dict(verdict="undetermined", reason=f"no safe {name} edge: {e['reason']}")
    if res and all((r or {}).get("n_failures") for r in res.values()):
        return dict(
            verdict="undetermined",
            evidence="against",
            reason="modes inside the claimed interval at every resolution (likely false, not provable)",
        )
    return dict(
        verdict="undetermined",
        reason=report.get("reason")
        or report.get("edge_failure")
        or (
            "count failures"
            if any((r or {}).get("n_failures") for r in (report.get("resolutions") or {}).values())
            else "claim inside the edge guard band"
        ),
    )


def project_gap_edges(
    bloch: dict | None,
    spec: dict | None = None,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    static_feature_size: float | None = None,
    default_n: int | None = None,
) -> dict:
    """Single central edge-status projection for a Bloch block or summary gap dict.

    When raw convergence edges (`convergence.edges`, len >= 2) and claim bounds are present on a
    full Bloch block, re-evaluates the current edge guard (`evaluate_gap_convergence`) and gap
    verdict (`evaluate_gap_verdict`) before applying the feature-resolution gate so archived
    records viewed directly match `rescore_bloch` identically while preserving raw diagnostics.

    Returns:
      {
        safe_interval: [float | None, float | None],
        edge_status: "resolved" | "empty" | "partial" | "unresolved",
        edge_reason: str | None,
        margins: {"lower": float, "upper": float} | None,
        feature: dict | None,
        feature_failed: bool,
        passed: bool | None,
        verdict: dict | None,
        convergence: dict | None,
        diagnostics: {"edges": ..., "phase_edges": ..., "edge_search": ...},
      }
    """
    if not isinstance(bloch, dict):
        return dict(
            safe_interval=[None, None],
            edge_status="unresolved",
            edge_reason="no Bloch gap data",
            margins=None,
            feature=None,
            feature_failed=False,
            passed=None,
            verdict=None,
            convergence=None,
            diagnostics=dict(edges=None, phase_edges=None, edge_search=None),
        )

    raw_conv = bloch.get("convergence") if isinstance(bloch.get("convergence"), dict) else None
    conv = copy.deepcopy(raw_conv) if raw_conv is not None else None
    diagnostics = dict(
        edges=copy.deepcopy(raw_conv.get("edges")) if raw_conv else None,
        phase_edges=copy.deepcopy(raw_conv.get("phase_edges")) if raw_conv else None,
        phase_edges_by_res=copy.deepcopy(raw_conv.get("phase_edges_by_res")) if raw_conv else None,
        edge_search=copy.deepcopy(raw_conv.get("edge_search")) if raw_conv else None,
    )
    raw_verdict = copy.deepcopy(bloch.get("verdict")) if isinstance(bloch.get("verdict"), dict) else None
    eval_passed = bloch.get("passed")

    # Re-evaluate the current edge guard when raw edges and claim bounds are available (matches rescore_bloch!)
    f_lo_claim, f_hi_claim = _claim_bounds(bloch)
    res_map = bloch.get("resolutions") if isinstance(bloch.get("resolutions"), dict) else None
    if conv is not None and isinstance(conv.get("edges"), dict) and len(conv["edges"]) >= 2 and f_lo_claim is not None and f_hi_claim is not None:
        counts_ok = bool(res_map) and all((r or {}).get("passed") for r in res_map.values()) and not bloch.get("edge_failure")
        re_conv = evaluate_gap_convergence(
            conv["edges"],
            f_lo_claim,
            f_hi_claim,
            safety=conv.get("safety", CONVERGENCE_SAFETY),
            phase_edges=conv.get("phase_edges"),
            phase_edges_by_res=conv.get("phase_edges_by_res"),
        )
        if "edge_search" in conv:
            re_conv["edge_search"] = copy.deepcopy(conv["edge_search"])
        conv = re_conv
        if res_map:
            eval_passed = bool(counts_ok and re_conv["passed"] and bloch.get("density_spread", 0.0) <= 0.01)
            tmp_report = dict(bloch, convergence=conv, passed=eval_passed)
            tmp_report.pop("feature", None)
            raw_verdict = evaluate_gap_verdict(tmp_report)
    elif res_map and raw_verdict is None:
        tmp_report = dict(bloch)
        tmp_report.pop("feature", None)
        raw_verdict = evaluate_gap_verdict(tmp_report)

    feat = resolve_bloch_feature(
        bloch,
        spec=spec,
        feature_min_voxels=feature_min_voxels,
        feature_eval=feature_eval,
        static_feature_size=static_feature_size,
        default_n=default_n,
    )
    feature_failed = bool(feat is not None and not feat.get("passed"))

    # Feature resolution is prerequisite for guarded endpoints and fit-based verdicts/refutations
    if feature_failed:
        why = feature_unresolved_reason(feat)
        proj_verdict = withhold_verdict(raw_verdict, feat, report=bloch) if raw_verdict is not None else None
        if isinstance(proj_verdict, dict):
            proj_verdict["edge_status"] = "unresolved"
            proj_verdict["edge_reason"] = why
        if isinstance(conv, dict):
            conv["safe_interval"] = [None, None]
            conv["edge_status"] = "unresolved"
            conv["edge_reason"] = why
            conv["passed"] = False
        return dict(
            safe_interval=[None, None],
            edge_status="unresolved",
            edge_reason=why,
            margins=None,
            feature=feat,
            feature_failed=True,
            passed=False,
            verdict=proj_verdict,
            convergence=conv,
            diagnostics=diagnostics,
        )

    # Feature passed (or not applicable): inspect guarded interval from (re-evaluated) convergence or summary
    raw_si = conv.get("safe_interval") if conv is not None else bloch.get("safe_interval")
    lo = hi = None
    if isinstance(raw_si, (list, tuple)) and len(raw_si) == 2:
        lo, hi = _numeric_or_none(raw_si[0]), _numeric_or_none(raw_si[1])

    if lo is not None and hi is not None:
        if lo < hi:
            margins = dict(lower=f_lo_claim - lo, upper=hi - f_hi_claim) if (f_lo_claim is not None and f_hi_claim is not None) else None
            if isinstance(conv, dict):
                conv["safe_interval"] = [lo, hi]
                conv["edge_status"] = "resolved"
                conv["edge_reason"] = None
            return dict(
                safe_interval=[lo, hi],
                edge_status="resolved",
                edge_reason=None,
                margins=margins,
                feature=feat,
                feature_failed=False,
                passed=eval_passed,
                verdict=raw_verdict,
                convergence=conv,
                diagnostics=diagnostics,
            )
        # Inward edge guards crossed (lo >= hi): no nonempty guarded interval exists
        reason_empty = f"empty guarded interval (inward guards crossed: safe lower {lo:.4g} >= safe upper {hi:.4g})"
        if isinstance(conv, dict):
            conv["safe_interval"] = [None, None]
            conv["edge_status"] = "empty"
            conv["edge_reason"] = reason_empty
            conv["passed"] = False
        return dict(
            safe_interval=[None, None],
            edge_status="empty",
            edge_reason=reason_empty,
            margins=None,
            feature=feat,
            feature_failed=False,
            passed=False if eval_passed is not None else None,
            verdict=raw_verdict,
            convergence=conv,
            diagnostics=diagnostics,
        )

    # Idempotency: preserve an already-projected "empty" status when safe_interval is [None, None]
    prior_status = (conv.get("edge_status") if conv is not None else None) or bloch.get("edge_status")
    if lo is None and hi is None and prior_status == "empty":
        prior_reason = (
            (conv.get("edge_reason") if conv is not None else None)
            or bloch.get("edge_reason")
            or "empty guarded interval (inward guards crossed)"
        )
        if isinstance(conv, dict):
            conv["safe_interval"] = [None, None]
            conv["edge_status"] = "empty"
            conv["edge_reason"] = str(prior_reason)
            conv["passed"] = False
        return dict(
            safe_interval=[None, None],
            edge_status="empty",
            edge_reason=str(prior_reason),
            margins=None,
            feature=feat,
            feature_failed=False,
            passed=False if eval_passed is not None else None,
            verdict=raw_verdict,
            convergence=conv,
            diagnostics=diagnostics,
        )

    # Partial (one-sided) on a feature-resolved cell, or completely unresolved (missing convergence / both sides failed)
    reasons = []
    if conv is not None:
        for side, label in (("lower_edge", "lower"), ("upper_edge", "upper")):
            info = conv.get(side)
            if isinstance(info, dict) and info.get("reason"):
                reasons.append(f"no safe {label} edge: {info['reason']}")
    if not reasons:
        for candidate in (
            bloch.get("edge_reason"),
            bloch.get("edge_failure"),
            bloch.get("reason"),
            raw_verdict.get("reason") if isinstance(raw_verdict, dict) else None,
        ):
            if candidate:
                reasons.append(str(candidate))
                break
    if not reasons:
        reasons.append("convergence data unavailable" if conv is None else "guarded edges unresolved")
    reason_text = "; ".join(dict.fromkeys(reasons))

    if (lo is None) != (hi is None):
        if isinstance(conv, dict):
            conv["safe_interval"] = [lo, hi]
            conv["edge_status"] = "partial"
            conv["edge_reason"] = reason_text
        return dict(
            safe_interval=[lo, hi],
            edge_status="partial",
            edge_reason=reason_text,
            margins=None,
            feature=feat,
            feature_failed=False,
            passed=eval_passed,
            verdict=raw_verdict,
            convergence=conv,
            diagnostics=diagnostics,
        )

    if isinstance(conv, dict):
        conv["safe_interval"] = [None, None]
        conv["edge_status"] = "unresolved"
        conv["edge_reason"] = reason_text
    return dict(
        safe_interval=[None, None],
        edge_status="unresolved",
        edge_reason=reason_text,
        margins=None,
        feature=feat,
        feature_failed=False,
        passed=eval_passed,
        verdict=raw_verdict,
        convergence=conv,
        diagnostics=diagnostics,
    )


def apply_bloch_projection(
    bloch: dict,
    spec: dict | None = None,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    static_feature_size: float | None = None,
    default_n: int | None = None,
    inplace: bool = False,
) -> dict:
    """Apply the central edge-status projection to a Bloch block (live, rescored, or stored)."""
    out = bloch if inplace else copy.deepcopy(bloch)
    proj = project_gap_edges(
        out,
        spec=spec,
        feature_min_voxels=feature_min_voxels,
        feature_eval=feature_eval,
        static_feature_size=static_feature_size,
        default_n=default_n,
    )
    if proj["feature"] is not None:
        out["feature"] = proj["feature"]
    out["safe_interval"] = proj["safe_interval"]
    out["edge_status"] = proj["edge_status"]
    out["edge_reason"] = proj["edge_reason"]
    out["margins"] = proj["margins"]
    if isinstance(proj["convergence"], dict):
        out["convergence"] = proj["convergence"]
    elif isinstance(out.get("convergence"), dict):
        out["convergence"]["safe_interval"] = list(proj["safe_interval"])
        out["convergence"]["edge_status"] = proj["edge_status"]
        out["convergence"]["edge_reason"] = proj["edge_reason"]
        if proj["feature_failed"] or proj["edge_status"] == "empty":
            out["convergence"]["passed"] = False
    if proj["passed"] is not None:
        out["passed"] = bool(proj["passed"])
    elif proj["feature_failed"]:
        out["passed"] = False
    if proj["verdict"] is not None:
        out["verdict"] = proj["verdict"]
    return out


def project_certificate(
    cert: dict,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
) -> dict:
    """Return a projected copy of a full certificate dict (never mutates historical input).

    Supports static-only, static+bloch, and bloch-only certificates. When `feature_eval` is
    supplied, both static and Bloch feature checks are re-evaluated with the current estimator
    (catching missing or stale legacy TPMS feature metadata).
    """
    out = copy.deepcopy(cert)
    blocks = out.get("blocks")
    if not isinstance(blocks, dict):
        return out
    spec = normalize_spec(out.get("spec"))
    st = blocks.get("static")
    st_feat_size = None
    if isinstance(st, dict):
        sf = None
        if st.get("used"):
            st_n = max(int(x) for x in st["used"])
            if feature_eval is not None and isinstance(spec, dict) and spec.get("family"):
                sf = feature_eval(spec, st_n, feature_min_voxels)
            elif not (isinstance(st.get("feature"), dict) and st["feature"].get("size") is not None):
                sf = parametric_feature_check(spec, st_n, feature_min_voxels)
        if sf is not None:
            st["feature"] = sf
            st_feat_size = float(sf["size"])
            if not sf["passed"]:
                st["passed"] = False
                st["verdict"] = withhold_verdict(st.get("verdict"), sf, report=st)
        elif isinstance(st.get("feature"), dict) and st["feature"].get("size") is not None:
            st_feat_size = float(st["feature"]["size"])
            if not st["feature"].get("passed", True):
                st["passed"] = False
                st["verdict"] = withhold_verdict(st.get("verdict"), st["feature"], report=st)
    bl = blocks.get("bloch")
    if isinstance(bl, dict):
        blocks["bloch"] = apply_bloch_projection(
            bl,
            spec=spec,
            feature_min_voxels=feature_min_voxels,
            feature_eval=feature_eval,
            static_feature_size=st_feat_size,
            inplace=False,
        )
    # Recompute top-level verdict / passed / robust consistently (including Bloch-only certificates)
    vs = []
    passed = True
    if isinstance(st, dict):
        passed = passed and bool(st.get("passed"))
        vs.append((st.get("verdict") or {}).get("verdict"))
    if isinstance(blocks.get("bloch"), dict):
        passed = passed and bool(blocks["bloch"].get("passed"))
        vs.append((blocks["bloch"].get("verdict") or {}).get("verdict"))
    if vs:
        out["passed"] = passed
        out["verdict"] = "certified" if passed else ("refuted" if "refuted" in vs else "undetermined")
        out["robust"] = bool(passed and (blocks.get("as_built") or {}).get("passed", False))
    return out


def _project_compact_cert(
    rec: dict,
    spec: dict | None,
    cert: dict | None = None,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    default_bloch_n: int = 40,
) -> dict:
    """Project a compact certificate summary dict carrying `static` and/or `gap` (certify result or export report)."""
    out = copy.deepcopy(rec)
    spec = normalize_spec(spec)
    st_full = (cert.get("blocks") or {}).get("static") if isinstance(cert, dict) else None
    bl_full = (cert.get("blocks") or {}).get("bloch") if isinstance(cert, dict) else None

    # Static feature check if static rung is present
    static_failed = False
    st_feat_size = None
    st_blk = out.get("static")
    if isinstance(st_blk, dict):
        rung = st_blk.get("rung") or (st_full.get("used") if isinstance(st_full, dict) else None)
        if rung:
            st_n = max(int(x) for x in rung)
            sf = None
            if feature_eval is not None and isinstance(spec, dict) and spec.get("family"):
                sf = feature_eval(spec, st_n, feature_min_voxels)
            else:
                sf = parametric_feature_check(spec, st_n, feature_min_voxels)
            if sf is not None:
                st_blk["feature"] = sf
                st_feat_size = float(sf["size"])
                if not sf["passed"]:
                    static_failed = True
                    st_blk["verdict"] = withhold_verdict(st_blk.get("verdict"), sf, report=st_blk)
    if st_feat_size is None and isinstance(st_full, dict) and isinstance(st_full.get("feature"), dict) and st_full["feature"].get("size") is not None:
        st_feat_size = float(st_full["feature"]["size"])

    gap = out.get("gap")
    bloch_failed = False
    bloch_verdict_changed = False
    if isinstance(gap, dict):
        prev_bl_v = (gap.get("verdict") or {}).get("verdict") if isinstance(gap.get("verdict"), dict) else None
        src_bloch = bl_full if isinstance(bl_full, dict) else gap
        proj = project_gap_edges(
            src_bloch,
            spec=spec,
            feature_min_voxels=feature_min_voxels,
            feature_eval=feature_eval,
            static_feature_size=st_feat_size,
            default_n=default_bloch_n,
        )
        gap["safe_interval"] = proj["safe_interval"]
        gap["edge_status"] = proj["edge_status"]
        gap["edge_reason"] = proj["edge_reason"]
        gap["margins"] = proj["margins"]
        if proj["feature"] is not None:
            gap["feature"] = proj["feature"]
        if proj["verdict"] is not None:
            gap["verdict"] = proj["verdict"]
        new_bl_v = (gap.get("verdict") or {}).get("verdict") if isinstance(gap.get("verdict"), dict) else None
        bloch_failed = bool(proj["feature_failed"])
        bloch_verdict_changed = bool(new_bl_v is not None and new_bl_v != prev_bl_v)

    if static_failed or bloch_failed or bloch_verdict_changed:
        st_v = ((out.get("static") or {}).get("verdict") or {}).get("verdict") if isinstance(out.get("static"), dict) else None
        bl_v = ((out.get("gap") or {}).get("verdict") or {}).get("verdict") if isinstance(out.get("gap"), dict) else None
        vs = [v for v in (st_v, bl_v) if v is not None]
        if vs:
            new_v = "certified" if all(v == "certified" for v in vs) else ("refuted" if "refuted" in vs else "undetermined")
            if new_v != out.get("verdict"):
                out["verdict"] = new_v
                if new_v != "certified":
                    out["robust"] = False
                if "outcome" in out:
                    out["outcome"] = {
                        "certified": "certified_candidate",
                        "refuted": "refuted_candidate",
                        "undetermined": "numerically_undetermined",
                    }.get(new_v, out["outcome"])
    return out


def project_certify_result(
    result: dict | None,
    cert: dict | None = None,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    default_bloch_n: int = 40,
) -> dict | None:
    """Project a compact `certify` tool result (log record / API payload / SSE event).

    Uses the full `cert` if supplied (for exact resolution and feature info), falling back
    to the compact result's `design` + `gap` (catching legacy feature-failed records even without
    the full certificate file).
    """
    if not isinstance(result, dict):
        return result
    if not isinstance(result.get("gap"), dict) and not isinstance(result.get("static"), dict):
        return copy.deepcopy(result)
    spec = (cert.get("spec") if isinstance(cert, dict) else None) or result.get("design")
    return _project_compact_cert(
        result,
        spec=spec,
        cert=cert,
        feature_min_voxels=feature_min_voxels,
        feature_eval=feature_eval,
        default_bloch_n=default_bloch_n,
    )


_GUARDED_CARD_LABELS = ("safe interval", "guarded edges", "guarded edges (partial)", "guarded interval")


def _fmt_card_num(x: Any, nd: int = 4) -> str:
    return f"{x:.{nd}g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _same_design(a: dict | None, b: dict | None) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if a.get("kind") != b.get("kind") or not a.get("kind"):
        return False
    pa = a.get("params") or {}
    pb = b.get("params") or {}
    if not isinstance(pa, dict) or not isinstance(pb, dict) or set(pa) != set(pb):
        return False
    for k in pa:
        va, vb = pa[k], pb[k]
        if isinstance(va, (int, float)) and not isinstance(va, bool) and isinstance(vb, (int, float)) and not isinstance(vb, bool):
            if abs(float(va) - float(vb)) > 1e-12:
                return False
        elif va != vb:
            return False
    return True


def _format_guarded_card_item(bl: dict) -> dict:
    """Format the guarded-edge evidence-card line identically to `app.outcomes.cards`."""
    gv = bl.get("verdict") if isinstance(bl.get("verdict"), dict) else {}
    si_raw = bl.get("safe_interval")
    si = list(si_raw) if isinstance(si_raw, (list, tuple)) and len(si_raw) == 2 else [None, None]
    estatus = bl.get("edge_status")
    ereason = bl.get("edge_reason") or gv.get("reason")
    v = gv.get("verdict")
    if estatus == "empty":
        return dict(
            label="guarded interval",
            value=f"empty ({ereason})" if ereason else "empty",
            verdict=v,
        )
    if estatus == "unresolved" or (si[0] is None and si[1] is None):
        return dict(
            label="guarded edges",
            value=f"unresolved ({ereason})" if ereason else "unresolved",
            verdict=v,
        )
    if estatus == "partial" or (si[0] is None) != (si[1] is None):
        side = (
            f"lower {_fmt_card_num(si[0])} f*, upper unresolved"
            if si[0] is not None
            else f"lower unresolved, upper {_fmt_card_num(si[1])} f*"
        )
        return dict(
            label="guarded edges (partial)",
            value=f"{side}: {v}" + (f" ({ereason})" if ereason else ""),
            verdict=v,
        )
    if si[0] < si[1]:
        return dict(
            label="safe interval",
            value=f"[{_fmt_card_num(si[0])}, {_fmt_card_num(si[1])}] f*: {v}"
            + (f" ({gv['reason']})" if gv.get("reason") else ""),
            verdict=v,
        )
    return dict(
        label="guarded interval",
        value=f"empty ({ereason})" if ereason else "empty",
        verdict=v,
    )


def _project_evidence_cards(
    ev_obj: dict,
    out: dict,
    c_rep: dict | None,
    report_design: dict | None,
    report_targets: dict,
    new_verdict: str | None,
    *,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    default_bloch_n: int = 40,
    cert_resolver: Callable[[dict, dict], dict | None] | None = None,
) -> None:
    """Project embedded GUI evidence cards (`amm-gui-export/0`) in place on `ev_obj`."""
    cards_list = ev_obj.get("cards")
    if not isinstance(cards_list, list):
        return
    cards_by_id = {c["id"]: c for c in cards_list if isinstance(c, dict) and c.get("id")}
    moves: list[tuple[str, str, dict]] = []

    for card in cards_list:
        if not isinstance(card, dict) or not isinstance(card.get("records"), list):
            continue
        cid = card.get("id")
        kept = []
        moved_out = 0
        for rec in card["records"]:
            if not isinstance(rec, dict) or (rec.get("ref") or {}).get("tool") != "certify":
                kept.append(rec)
                continue
            rec_design = rec.get("design")
            proj_v = None
            proj_bl = None
            if isinstance(c_rep, dict) and (_same_design(rec_design, report_design) or rec_design is None):
                proj_v = c_rep.get("verdict")
                proj_bl = c_rep.get("bloch") if isinstance(c_rep.get("bloch"), dict) else c_rep.get("gap")
            elif isinstance(rec_design, dict):
                rc = cert_resolver(rec_design, report_targets) if cert_resolver is not None else None
                if isinstance(rc, dict):
                    pc = project_certificate(rc, feature_min_voxels=feature_min_voxels, feature_eval=feature_eval)
                    proj_v = pc.get("verdict")
                    proj_bl = (pc.get("blocks") or {}).get("bloch")
                else:
                    items = rec.get("items") or []
                    has_gap = any(
                        isinstance(it, dict) and it.get("label") in ("gap claim",) + _GUARDED_CARD_LABELS
                        for it in items
                    )
                    if has_gap:
                        rec_spec = normalize_spec(rec_design)
                        if feature_eval is not None and isinstance(rec_spec, dict) and rec_spec.get("family"):
                            feat = feature_eval(rec_spec, default_bloch_n, feature_min_voxels)
                        else:
                            feat = parametric_feature_check(rec_spec, default_bloch_n, feature_min_voxels)
                        if isinstance(feat, dict) and not feat.get("passed"):
                            why = feature_unresolved_reason(feat)
                            proj_v = "undetermined"
                            proj_bl = dict(
                                edge_status="unresolved",
                                safe_interval=[None, None],
                                edge_reason=why,
                                verdict=dict(verdict="undetermined", reason=why),
                            )

            if isinstance(proj_bl, dict) and isinstance(rec.get("items"), list):
                new_item = _format_guarded_card_item(proj_bl)
                rec["items"] = [
                    copy.deepcopy(new_item)
                    if isinstance(it, dict) and it.get("label") in _GUARDED_CARD_LABELS
                    else it
                    for it in rec["items"]
                ]

            if proj_v in cards_by_id and proj_v != cid:
                moves.append((cid, proj_v, rec))
                moved_out += 1
            else:
                kept.append(rec)

        if moved_out:
            card["records"] = kept
            if isinstance(card.get("n_records"), int):
                card["n_records"] = max(len(kept), card["n_records"] - moved_out)

    for _, dst_id, rec in moves:
        dst = cards_by_id[dst_id]
        dst_recs = dst.setdefault("records", [])
        seq = (rec.get("ref") or {}).get("seq")
        if seq is None or not any((r.get("ref") or {}).get("seq") == seq for r in dst_recs if isinstance(r, dict)):
            dst_recs.append(rec)
            if isinstance(dst.get("n_records"), int):
                dst["n_records"] += 1
            else:
                dst["n_records"] = len(dst_recs)

    sub = out.get("submission")
    if isinstance(sub, dict) and sub.get("decision") == "release":
        sub_cert_v = (sub.get("certificate") or {}).get("verdict") if isinstance(sub.get("certificate"), dict) else None
        sub_out = sub.get("outcome")
        if sub_out == "numerically_undetermined" or sub_cert_v == "undetermined":
            sub_card = "undetermined"
        elif sub_out == "refuted_candidate" or sub_cert_v == "refuted":
            sub_card = "refuted"
        else:
            sub_card = "certified"
        ev_obj["submitted_outcome"] = sub_card
        if isinstance(ev_obj.get("submission"), dict):
            if "outcome" in sub:
                ev_obj["submission"]["outcome"] = sub["outcome"]
            if sub.get("superseded_by_projection"):
                ev_obj["submission"]["superseded_by_projection"] = True
    elif ev_obj.get("submitted_outcome") == "certified" and new_verdict in ("undetermined", "refuted"):
        ev_obj["submitted_outcome"] = new_verdict
        if isinstance(ev_obj.get("submission"), dict):
            ev_obj["submission"]["outcome"] = (
                "numerically_undetermined" if new_verdict == "undetermined" else "refuted_candidate"
            )
            ev_obj["submission"]["superseded_by_projection"] = True

    sub_card = ev_obj.get("submitted_outcome")
    for card in cards_list:
        if not isinstance(card, dict):
            continue
        cid = card.get("id")
        nrec = card.get("n_records")
        has_rec = (nrec > 0) if isinstance(nrec, int) else bool(card.get("records"))
        card["status"] = "submitted" if cid == sub_card else ("evidence" if has_rec else "none")

    if (
        sub_card in cards_by_id
        and isinstance(ev_obj.get("consistency"), str)
        and "holds no supporting record" in ev_obj["consistency"]
        and (cards_by_id[sub_card].get("n_records") or 0) > 0
    ):
        ev_obj["consistency"] = None


def project_export_report(
    report: dict | None,
    cert: dict | None = None,
    feature_min_voxels: float = FEATURE_MIN_VOXELS,
    feature_eval: Callable[[dict, int, float], dict] | None = None,
    default_bloch_n: int = 40,
    cert_resolver: Callable[[dict, dict], dict | None] | None = None,
) -> dict | None:
    """Project an exported `report.json` (both `amm-export/1` and `amm-gui-export/0` schemas) on read/bundle.

    Never mutates the input dict or the file on disk. Ensures legacy feature-failed reports never
    leak numeric guarded endpoints, margins, stale evidence cards, or a `certified` /
    `certified_candidate` verdict/outcome.
    """
    if not isinstance(report, dict):
        return report
    out = copy.deepcopy(report)
    c_rep = out.get("certificate")
    spec = normalize_spec(
        (cert.get("spec") if isinstance(cert, dict) else None)
        or out.get("design")
        or (c_rep.get("spec") if isinstance(c_rep, dict) else None)
    )
    prev_verdict = c_rep.get("verdict") if isinstance(c_rep, dict) else None
    if isinstance(c_rep, dict):
        if isinstance(c_rep.get("gap"), dict) or (isinstance(c_rep.get("static"), dict) and "bloch" not in c_rep):
            c_rep = _project_compact_cert(
                c_rep,
                spec=spec,
                cert=cert,
                feature_min_voxels=feature_min_voxels,
                feature_eval=feature_eval,
                default_bloch_n=default_bloch_n,
            )
            out["certificate"] = c_rep
        elif isinstance(c_rep.get("bloch"), dict):
            st_feat_size = None
            st_failed = False
            st_rep = c_rep.get("static")
            if isinstance(st_rep, dict):
                st_full = (cert.get("blocks") or {}).get("static") if isinstance(cert, dict) else None
                rung = st_rep.get("resolutions") or (st_full.get("used") if isinstance(st_full, dict) else None)
                if rung:
                    st_n = max(int(x) for x in rung)
                    if feature_eval is not None and isinstance(spec, dict) and spec.get("family"):
                        sf = feature_eval(spec, st_n, feature_min_voxels)
                    else:
                        sf = parametric_feature_check(spec, st_n, feature_min_voxels)
                    if sf is not None:
                        st_rep["feature"] = sf
                        st_feat_size = float(sf["size"])
                        if not sf["passed"]:
                            st_failed = True
                            st_rep["verdict"] = withhold_verdict(st_rep.get("verdict"), sf, report=st_rep)
                if st_feat_size is None and isinstance(st_rep.get("feature"), dict) and st_rep["feature"].get("size") is not None:
                    st_feat_size = float(st_rep["feature"]["size"])
            bl = c_rep["bloch"]
            bl_src = ((cert.get("blocks") or {}).get("bloch") if isinstance(cert, dict) else None) or bl
            proj = project_gap_edges(
                bl_src,
                spec=spec,
                feature_min_voxels=feature_min_voxels,
                feature_eval=feature_eval,
                static_feature_size=st_feat_size,
                default_n=default_bloch_n,
            )
            bl["safe_interval"] = proj["safe_interval"]
            bl["edge_status"] = proj["edge_status"]
            bl["edge_reason"] = proj["edge_reason"]
            bl["margins"] = proj["margins"]
            if proj["feature"] is not None:
                bl["feature"] = proj["feature"]
            if proj["verdict"] is not None:
                bl["verdict"] = proj["verdict"]
            if proj["feature_failed"]:
                bl["lower_edge"] = None
                bl["upper_edge"] = None
            elif isinstance(proj["convergence"], dict):
                bl["lower_edge"] = proj["convergence"].get("lower_edge")
                bl["upper_edge"] = proj["convergence"].get("upper_edge")
            bl_v = (bl.get("verdict") or {}).get("verdict") if isinstance(bl.get("verdict"), dict) else None
            if st_failed or proj["feature_failed"] or (bl_v is not None and bl_v != "certified"):
                if c_rep.get("verdict") == "certified" or ((st_failed or proj["feature_failed"]) and c_rep.get("verdict") == "refuted"):
                    c_rep["verdict"] = bl_v if bl_v in ("undetermined", "refuted") else "undetermined"
                    c_rep["robust"] = False

    new_verdict = c_rep.get("verdict") if isinstance(c_rep, dict) else None
    if new_verdict == "undetermined":
        design = out.get("design") or {}
        d_desc = f"{design.get('kind')} {design.get('params')}" if design else ""
        # Keep outcome card consistent with projected certificate verdict
        oc = out.get("outcome")
        if isinstance(oc, dict) and (
            oc.get("outcome") == "certified_candidate"
            or (prev_verdict != new_verdict and oc.get("outcome") == "refuted_candidate")
        ):
            oc["outcome"] = "numerically_undetermined"
            oc["title"] = "Numerically undetermined"
            oc["definition"] = (
                "a target lies inside the guard band or the check abstained; "
                "neither proven nor disproven at the certificate resolutions"
            )
            if oc.get("decision") == "release":
                oc["superseded_by_projection"] = True
            if isinstance(oc.get("evidence"), list):
                for ev in oc["evidence"]:
                    if isinstance(ev, dict) and ev.get("tool") == "certify":
                        ev["kind"] = "certificate_undetermined"
                        ev["outcome"] = "numerically_undetermined"
                        if d_desc:
                            ev["summary"] = f"certificate undetermined: {d_desc}"
        # Keep embedded submission summary consistent when it released this feature-failed design
        sub = out.get("submission")
        if isinstance(sub, dict) and sub.get("decision") == "release":
            sub_matches = sub.get("design") is None or _same_design(sub.get("design"), out.get("design") or spec)
            if sub_matches:
                downgraded = False
                if isinstance(sub.get("certificate"), dict) and (
                    sub["certificate"].get("verdict") == "certified"
                    or (prev_verdict != new_verdict and sub["certificate"].get("verdict") == "refuted")
                ):
                    sub["certificate"]["verdict"] = "undetermined"
                    sub["certificate"]["robust"] = False
                    downgraded = True
                if sub.get("outcome") == "certified_candidate" or (
                    prev_verdict != new_verdict and sub.get("outcome") == "refuted_candidate"
                ):
                    sub["outcome"] = "numerically_undetermined"
                    downgraded = True
                if downgraded:
                    sub["superseded_by_projection"] = True
                    if isinstance(sub.get("evidence"), list):
                        for ev in sub["evidence"]:
                            if isinstance(ev, dict) and ev.get("tool") == "certify":
                                ev["kind"] = "certificate_undetermined"

    # Project embedded GUI evidence cards (`amm-gui-export/0`) so stale safe intervals never leak
    ev_obj = out.get("evidence")
    if isinstance(ev_obj, dict) and isinstance(ev_obj.get("cards"), list):
        report_targets = (
            out.get("normalized_targets")
            or (c_rep.get("targets") if isinstance(c_rep, dict) else None)
            or {}
        )
        _project_evidence_cards(
            ev_obj,
            out,
            c_rep if isinstance(c_rep, dict) else None,
            out.get("design") or spec,
            report_targets if isinstance(report_targets, dict) else {},
            new_verdict,
            feature_min_voxels=feature_min_voxels,
            feature_eval=feature_eval,
            default_bloch_n=default_bloch_n,
            cert_resolver=cert_resolver,
        )
    return out
