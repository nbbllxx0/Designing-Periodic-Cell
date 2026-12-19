"""Central read-time projection for manufacturing screening records (X0_3 / R3.6 & N0.7).

Enforces the five-check manufacturing screening contract (`amm-screen/2`) across legacy
`amm-screen/1` and schema-less archived screening records in the session API, exported
`report.json` / ZIP archives, job/SSE payloads, and browser views without mutating historical
files on disk:

  1. Preserves the exact original manufacturing record separately under `historical_record`
     (and compact metadata under `historical_summary`).
  2. Normalizes all five independent required checks (`solid`, `connector`, `void`,
     `tiled_connectivity`, `watertight`):
       - Missing required checks (e.g. `connector` absent in `amm-screen/1`) are explicitly
         marked `status="unresolved"`, `passed=None`, `resolved=False`, `present=False`,
         `historical_missing=True`.
       - `void` failures recorded under `min_feature.void_passed == False` are enforced
         (`status="fail"`, `passed=False`) even if the legacy record reported `passed=True`.
       - `watertight` requires BOTH `cell` and `tiled` surfaces to be present and watertight:
         * When both `cell` and `tiled` are explicitly `True` (whether booleans in compact
           legacy export summaries or `{watertight: true}` dicts in `report.json`),
           `watertight` resolves cleanly to `status="pass"`, `passed=True`, `resolved=True`
           (fixing the legacy compact-object UI mismatch where `cell pass, tiled pass` was
           shown alongside `unresolved`).
         * When either `cell` or `tiled` is missing/non-boolean (and neither is `False`),
           `watertight` is explicitly `status="unresolved"`, `passed=None`, `resolved=False`
           so a single-surface record can never pass.
         * When either `cell` or `tiled` is `False`, `watertight` fails (`status="fail"`,
           `passed=False`).
  3. Never allows a legacy or incomplete record with any missing/unresolved or failed required
     check to present a current complete pass (`passed=True` or `complete=True`). Instead it
     assigns an explicit historical/unassessed current status (`status="unresolved"` or `"fail"`,
     `passed=False`, `complete=False`, `assessment_status="historical_unassessed"` or
     `"historical_failed"`, `projected_from_legacy=True`, `superseded_by_projection=True` when
     downgraded from a historical pass).
  4. Leaves current valid `amm-screen/2` records completely unchanged and is strictly idempotent:
     `project_screening_record(project_screening_record(x)) == project_screening_record(x)`.

Pure Python stdlib only (no numpy/scipy/torch/MKL imports) so `app/outcomes.py` can load it in
mock mode without importing `amm`.
"""
from __future__ import annotations

import copy
from typing import Any

SCREEN_SCHEMA_V2 = "amm-screen/2"
REQUIRED_CHECKS = ("solid", "connector", "void", "tiled_connectivity", "watertight")

SCREEN_DISCLAIMER = (
    "manufacturing screening only, NOT a printability claim: five independent checks (bulk solid opening, "
    "connector-span thickness with junction check, bulk void/channel opening, tiled connectivity and watertight "
    "surfaces) are required for a complete pass; missing or unresolved checks are not a pass; support, powder "
    "removal, residual stress, roughness and process parameters are not checked"
)


def _surface_wt(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, dict) and isinstance(val.get("watertight"), bool):
        return val["watertight"]
    return None


def _norm_status(passed: bool | None, resolved: bool) -> str:
    if resolved and passed is True:
        return "pass"
    if resolved and passed is False:
        return "fail"
    return "unresolved"


def _norm_solid(orig: dict) -> dict:
    mf = orig.get("min_feature") if isinstance(orig.get("min_feature"), dict) else {}
    raw = orig.get("solid")
    if isinstance(raw, dict):
        out = copy.deepcopy(raw)
        passed = out.get("passed") if isinstance(out.get("passed"), bool) else None
        resolved = (out.get("resolved") is not False) and (passed is not None)
        out["passed"] = passed
        out["resolved"] = resolved
        out["status"] = _norm_status(passed, resolved)
        return out
    if mf:
        passed = mf.get("passed") if isinstance(mf.get("passed"), bool) else None
        resolved = passed is not None
        out = dict(
            metric="bulk morphological opening (1% volume tolerance)",
            tolerance=mf.get("tolerance"),
            est_cell_units=mf.get("solid_est_cell_units"),
            est_mm=mf.get("solid_est_mm"),
            printer_limit_mm=mf.get("printer_limit_mm"),
            limit_source=mf.get("limit_source"),
            passed=passed,
            resolved=resolved,
            status=_norm_status(passed, resolved),
        )
        if "limit_voxels" in mf:
            out["limit_voxels"] = mf["limit_voxels"]
        if "solid_thinner_than_limit" in mf:
            out["thinner_than_limit"] = mf["solid_thinner_than_limit"]
        if "note" in mf:
            out["note"] = mf["note"]
        return out
    return dict(
        present=False,
        passed=None,
        resolved=False,
        status="unresolved",
        historical_missing=True,
        reason="bulk solid opening check not recorded in historical screening record",
    )


def _norm_void(orig: dict) -> dict:
    mf = orig.get("min_feature") if isinstance(orig.get("min_feature"), dict) else {}
    raw = orig.get("void")
    if isinstance(raw, dict):
        out = copy.deepcopy(raw)
        passed = out.get("passed") if isinstance(out.get("passed"), bool) else None
        resolved = (out.get("resolved") is not False) and (passed is not None)
        out["passed"] = passed
        out["resolved"] = resolved
        out["status"] = _norm_status(passed, resolved)
        return out
    if mf:
        passed = mf.get("void_passed") if isinstance(mf.get("void_passed"), bool) else None
        resolved = passed is not None
        out = dict(
            metric="bulk void/channel morphological opening (1% volume tolerance)",
            tolerance=mf.get("tolerance"),
            est_cell_units=mf.get("void_est_cell_units"),
            est_mm=mf.get("void_est_mm"),
            printer_limit_mm=mf.get("printer_limit_mm"),
            limit_source=mf.get("limit_source"),
            passed=passed,
            resolved=resolved,
            status=_norm_status(passed, resolved),
        )
        if "limit_voxels" in mf:
            out["limit_voxels"] = mf["limit_voxels"]
        if "void_narrower_than_limit" in mf:
            out["narrower_than_limit"] = mf["void_narrower_than_limit"]
        if "note" in mf:
            out["note"] = mf["note"]
        return out
    return dict(
        present=False,
        passed=None,
        resolved=False,
        status="unresolved",
        historical_missing=True,
        reason="bulk void/channel opening check not recorded in historical screening record",
    )


def _norm_connector(orig: dict) -> dict:
    raw = orig.get("connector")
    if isinstance(raw, dict):
        out = copy.deepcopy(raw)
        passed = out.get("passed") if isinstance(out.get("passed"), bool) else None
        resolved = (out.get("resolved") is not False) and (passed is not None)
        out["passed"] = passed
        out["resolved"] = resolved
        out["status"] = _norm_status(passed, resolved)
        return out
    return dict(
        present=False,
        passed=None,
        resolved=False,
        status="unresolved",
        historical_missing=True,
        reason=(
            "not assessed in historical screening record "
            "(connector-span check not recorded; re-run screening under the five-check contract)"
        ),
    )


def _norm_tiled_connectivity(orig: dict) -> dict:
    raw = orig.get("tiled_connectivity")
    if isinstance(raw, dict):
        out = copy.deepcopy(raw)
        if isinstance(out.get("passed"), bool):
            passed: bool | None = out["passed"]
        elif (
            isinstance(out.get("n_components"), int)
            and isinstance(out.get("spans"), list)
            and len(out["spans"]) == 3
            and all(isinstance(x, bool) for x in out["spans"])
        ):
            passed = bool(out["n_components"] == 1 and all(out["spans"]))
        else:
            passed = None
        resolved = (out.get("resolved") is not False) and (passed is not None)
        out["passed"] = passed
        out["resolved"] = resolved
        out["status"] = _norm_status(passed, resolved)
        return out
    return dict(
        present=False,
        passed=None,
        resolved=False,
        status="unresolved",
        historical_missing=True,
        reason="tiled connectivity check not recorded in historical screening record",
    )


def _norm_watertight(orig: dict) -> dict:
    raw = orig.get("watertight")
    if isinstance(raw, dict):
        out = copy.deepcopy(raw)
        cell_wt = _surface_wt(out.get("cell"))
        tiled_wt = _surface_wt(out.get("tiled"))
        missing = [name for name, val in (("cell", cell_wt), ("tiled", tiled_wt)) if val is None]
        if cell_wt is True and tiled_wt is True:
            passed: bool | None = True
            resolved = True
            status = "pass"
        elif cell_wt is False or tiled_wt is False:
            passed = False
            resolved = len(missing) == 0
            status = "fail"
            if missing:
                out["missing_surfaces"] = missing
                out["reason"] = f"watertight surface failed ({', '.join(missing)} surface missing)"
        else:
            passed = None
            resolved = False
            status = "unresolved"
            out["missing_surfaces"] = missing
            out["reason"] = f"watertight surface incomplete ({', '.join(missing)} surface missing/unresolved)"
        out["passed"] = passed
        out["resolved"] = resolved
        out["status"] = status
        return out
    return dict(
        present=False,
        passed=None,
        resolved=False,
        status="unresolved",
        historical_missing=True,
        missing_surfaces=["cell", "tiled"],
        reason="watertight surface check not recorded in historical screening record",
    )


def _aggregate(checks_map: dict[str, dict]) -> dict:
    failed: list[str] = []
    unresolved: list[str] = []
    for name in REQUIRED_CHECKS:
        chk = checks_map.get(name)
        if not isinstance(chk, dict):
            unresolved.append(name)
            continue
        chk_passed = chk.get("passed")
        chk_resolved = chk.get("resolved")
        if chk_passed is False:
            failed.append(name)
        if chk_passed is None or chk_resolved is False or chk_passed not in (True, False):
            unresolved.append(name)
    complete = len(unresolved) == 0
    passed = bool(complete and len(failed) == 0)
    if failed:
        status = "fail"
    elif not complete:
        status = "unresolved"
    else:
        status = "pass"
    return dict(
        passed=passed,
        complete=complete,
        status=status,
        failed_checks=failed,
        unresolved_checks=unresolved,
    )


def _is_valid_current_v2(scr: dict) -> bool:
    """Return True iff `scr` is already a self-consistent current `amm-screen/2` record."""
    if scr.get("projected_from_legacy"):
        return False
    if scr.get("schema_version") != SCREEN_SCHEMA_V2:
        return False
    for name in REQUIRED_CHECKS:
        if not isinstance(scr.get(name), dict):
            return False
    checks_map = dict(
        solid=_norm_solid(scr),
        connector=_norm_connector(scr),
        void=_norm_void(scr),
        tiled_connectivity=_norm_tiled_connectivity(scr),
        watertight=_norm_watertight(scr),
    )
    agg = _aggregate(checks_map)
    if scr.get("passed") is not agg["passed"]:
        return False
    if scr.get("complete") is not agg["complete"]:
        return False
    if scr.get("status") != agg["status"]:
        return False
    if scr.get("failed_checks") != agg["failed_checks"]:
        return False
    if scr.get("unresolved_checks") != agg["unresolved_checks"]:
        return False
    expected_checks = {
        k: dict(status=v["status"], passed=v["passed"], resolved=v["resolved"])
        for k, v in checks_map.items()
    }
    if scr.get("checks") != expected_checks:
        return False
    return True


def project_screening_record(scr: dict | None) -> dict | None:
    """Return a public-safe copy of a manufacturing screening record under the five-check contract.

    Current valid `amm-screen/2` records are returned as unchanged deep copies. Legacy `amm-screen/1`
    or schema-less records (or any record with missing/unresolved required checks) preserve their
    exact original payload under `historical_record` while presenting an explicit historical /
    unassessed (or failed) current status that can never claim a current complete pass.

    Strictly non-mutating and idempotent.
    """
    if not isinstance(scr, dict):
        return scr
    if _is_valid_current_v2(scr):
        return copy.deepcopy(scr)

    if scr.get("projected_from_legacy") and isinstance(scr.get("historical_record"), dict):
        orig = copy.deepcopy(scr["historical_record"])
    else:
        orig = copy.deepcopy(scr)

    checks_map = dict(
        solid=_norm_solid(orig),
        connector=_norm_connector(orig),
        void=_norm_void(orig),
        tiled_connectivity=_norm_tiled_connectivity(orig),
        watertight=_norm_watertight(orig),
    )
    agg = _aggregate(checks_map)
    failed = agg["failed_checks"]
    unresolved = agg["unresolved_checks"]
    passed = agg["passed"]
    complete = agg["complete"]
    status = agg["status"]

    missing_checks = [k for k in REQUIRED_CHECKS if checks_map[k].get("historical_missing")]

    if failed and unresolved:
        assessment_status = "historical_failed"
        verdict = f"historical record: screen failed (unassessed: {', '.join(unresolved)})"
    elif failed:
        assessment_status = "historical_failed"
        verdict = "historical record: screen failed"
    elif unresolved:
        assessment_status = "historical_unassessed"
        if all(k in missing_checks for k in unresolved):
            verdict = f"historical record: unassessed under current screen ({', '.join(unresolved)} missing)"
        else:
            verdict = f"historical record: unassessed under current screen ({', '.join(unresolved)} unresolved)"
    else:
        assessment_status = "current"
        verdict = "screen passed"

    superseded = bool(
        orig.get("passed") is not passed
        or orig.get("complete") is not complete
        or orig.get("status") != status
    )

    out = copy.deepcopy(orig)
    out["schema_version"] = SCREEN_SCHEMA_V2
    out["solid"] = checks_map["solid"]
    out["connector"] = checks_map["connector"]
    out["void"] = checks_map["void"]
    out["tiled_connectivity"] = checks_map["tiled_connectivity"]
    out["watertight"] = checks_map["watertight"]
    out["checks"] = {
        k: dict(status=v["status"], passed=v["passed"], resolved=v["resolved"])
        for k, v in checks_map.items()
    }
    out["passed"] = passed
    out["complete"] = complete
    out["status"] = status
    out["verdict"] = verdict
    out["failed_checks"] = failed
    out["unresolved_checks"] = unresolved
    out["disclaimer"] = SCREEN_DISCLAIMER
    out["projected_from_legacy"] = True
    out["assessment_status"] = assessment_status
    out["superseded_by_projection"] = superseded
    out["historical_summary"] = dict(
        schema_version=orig.get("schema_version") or "legacy",
        verdict=orig.get("verdict"),
        passed=orig.get("passed"),
        complete=orig.get("complete"),
    )
    out["historical_record"] = orig
    return out
