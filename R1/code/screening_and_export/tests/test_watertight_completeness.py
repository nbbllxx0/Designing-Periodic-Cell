"""Regression tests for two-surface watertightness completeness (Task X0_7 / N0.8).

Verifies that `amm.export.screen` requires BOTH expected surface keys (`cell` and `tiled`)
before marking watertightness resolved (`resolved=True`), preventing any single-surface or
empty supplied mesh dictionary from bypassing the completeness requirement while preserving
ordinary two-surface export and screening behavior across:
  1. `amm.export.screen` direct calls (missing `cell`, missing `tiled`, `None` entries,
     empty `{}`, unknown keys, failing single surface, and ordinary two-surface pass/fail).
  2. `amm.export.aggregate_screening` and `amm.screening_projection.project_screening_record`.
  3. `amm.tools.Session.screen_manufacturing`, `Session.export`, `report.json`, and
     `app.live.LiveBackend` HTTP API (`/api/tools/export`, `/api/session`,
     `/api/session-files/.../report.json`, and `/api/export-zip/...`).
"""
from __future__ import annotations

import io
import json
import zipfile

import pytest
from starlette.testclient import TestClient

from amm import certify, export as ex, screening_projection as sp, tools

MOUNT_SPEC = dict(family="resonator", kind="cube_bars", params=dict(c=0.592174, w=0.151304))
MOUNT_DESIGN = dict(kind="cube_bars", params=dict(c=0.592174, w=0.151304))


def _mk_session(tmp_path, name: str = "s"):
    s = tools.Session(tmp_path / name, profile="C")
    assert s.call("set_material", {"name": "PA12"})["ok"]
    assert s.call("set_constraints", {"cell_size": 20.0, "cell_size_unit": "mm"})["ok"]
    return s


@pytest.fixture(scope="module")
def mount_meshes():
    meshes, info = ex.build(MOUNT_SPEC, tiles=2, resolution=48, tile_resolution=24)
    assert set(meshes.keys()) == {"cell", "tiled"}
    return meshes, info


def test_required_surfaces_constant_and_ordinary_two_surface_pass(mount_meshes):
    meshes, _ = mount_meshes
    assert ex.REQUIRED_SURFACES == ("cell", "tiled")

    # Explicit two-surface pass
    r = ex.screen(MOUNT_SPEC, 20e-3, 0.8e-3, "test", tiles=2, resolution=48, tile_resolution=24, meshes=meshes)
    assert r["passed"] is True and r["complete"] is True and r["status"] == "pass"
    assert r["verdict"] == "screen passed"
    assert r["failed_checks"] == [] and r["unresolved_checks"] == []
    wt = r["watertight"]
    assert wt["passed"] is True and wt["resolved"] is True and wt["status"] == "pass"
    assert wt["cell"]["watertight"] is True and wt["tiled"]["watertight"] is True
    assert "missing_surfaces" not in wt and "reason" not in wt
    assert r["checks"]["watertight"] == {"status": "pass", "passed": True, "resolved": True}
    assert sp.project_screening_record(r) == r
    assert "projected_from_legacy" not in sp.project_screening_record(r)

    # Default meshes=None builds both surfaces and passes identically
    r_def = ex.screen(MOUNT_SPEC, 20e-3, 0.8e-3, "test", tiles=2, resolution=48, tile_resolution=24)
    assert r_def["passed"] is True and r_def["complete"] is True and r_def["watertight"]["resolved"] is True
    assert r_def["watertight"]["cell"]["watertight"] is True and r_def["watertight"]["tiled"]["watertight"] is True


@pytest.mark.parametrize("present_key,missing_key", [("tiled", "cell"), ("cell", "tiled")])
def test_missing_single_surface_prevents_watertight_resolution_and_pass(mount_meshes, present_key, missing_key):
    meshes, _ = mount_meshes
    partial = {present_key: meshes[present_key]}
    r = ex.screen(MOUNT_SPEC, 20e-3, 0.8e-3, "test", tiles=2, resolution=48, tile_resolution=24, meshes=partial)

    # All four other checks still pass cleanly
    for k in ("solid", "connector", "void", "tiled_connectivity"):
        assert r[k]["passed"] is True and r[k]["resolved"] is True and r[k]["status"] == "pass"

    wt = r["watertight"]
    assert wt[present_key]["watertight"] is True
    assert missing_key not in wt
    assert wt["passed"] is None
    assert wt["resolved"] is False
    assert wt["status"] == "unresolved"
    assert wt["missing_surfaces"] == [missing_key]
    assert missing_key in wt["reason"]

    # Top-level aggregation marks the screen incomplete and never passed
    assert r["passed"] is False
    assert r["complete"] is False
    assert r["status"] == "unresolved"
    assert r["failed_checks"] == []
    assert r["unresolved_checks"] == ["watertight"]
    assert r["verdict"] == "screen incomplete (watertight unresolved)"
    assert r["checks"]["watertight"] == {"status": "unresolved", "passed": None, "resolved": False}

    # Exported contour only runs when cell mesh is supplied
    if missing_key == "cell":
        assert r["exported_contour_connector"] is None
    else:
        assert r["exported_contour_connector"]["resolved"] is True

    # Projection recognizes this as a valid current amm-screen/2 record without misclassifying as legacy
    proj = sp.project_screening_record(r)
    assert proj == r
    assert "projected_from_legacy" not in proj


def test_null_empty_and_unknown_mesh_dicts_never_bypass_completeness(mount_meshes):
    meshes, _ = mount_meshes

    # Explicit None for tiled or cell
    for missing_key, payload in (
        ("tiled", {"cell": meshes["cell"], "tiled": None}),
        ("cell", {"cell": None, "tiled": meshes["tiled"]}),
    ):
        r = ex.screen(MOUNT_SPEC, 20e-3, 0.8e-3, "test", tiles=2, resolution=48, tile_resolution=24, meshes=payload)
        assert r["watertight"]["resolved"] is False
        assert r["watertight"]["passed"] is None
        assert r["watertight"]["status"] == "unresolved"
        assert r["watertight"]["missing_surfaces"] == [missing_key]
        assert r["passed"] is False and r["complete"] is False and r["unresolved_checks"] == ["watertight"]
        assert sp.project_screening_record(r) == r

    # Explicit empty dict must NOT silently fall back to build()
    r_empty = ex.screen(MOUNT_SPEC, 20e-3, 0.8e-3, "test", tiles=2, resolution=48, tile_resolution=24, meshes={})
    assert r_empty["watertight"]["resolved"] is False
    assert r_empty["watertight"]["passed"] is None
    assert r_empty["watertight"]["status"] == "unresolved"
    assert r_empty["watertight"]["missing_surfaces"] == ["cell", "tiled"]
    assert r_empty["passed"] is False and r_empty["complete"] is False and r_empty["unresolved_checks"] == ["watertight"]
    assert sp.project_screening_record(r_empty) == r_empty

    # Unknown surface key alone cannot satisfy cell + tiled
    r_extra = ex.screen(
        MOUNT_SPEC,
        20e-3,
        0.8e-3,
        "test",
        tiles=2,
        resolution=48,
        tile_resolution=24,
        meshes={"other": meshes["cell"]},
    )
    assert r_extra["watertight"]["resolved"] is False
    assert r_extra["watertight"]["passed"] is None
    assert r_extra["watertight"]["status"] == "unresolved"
    assert r_extra["watertight"]["missing_surfaces"] == ["cell", "tiled"]
    assert r_extra["passed"] is False and r_extra["complete"] is False and r_extra["unresolved_checks"] == ["watertight"]
    assert sp.project_screening_record(r_extra) == r_extra


@pytest.mark.parametrize("present_key,missing_key", [("cell", "tiled"), ("tiled", "cell")])
def test_failing_single_surface_with_missing_partner_is_failed_and_incomplete(mount_meshes, present_key, missing_key):
    meshes, _ = mount_meshes
    V, F, m = meshes[present_key]
    open_mesh = (V, F[:-1], m)  # drop one triangle -> open boundary edges
    r = ex.screen(
        MOUNT_SPEC,
        20e-3,
        0.8e-3,
        "test",
        tiles=2,
        resolution=48,
        tile_resolution=24,
        meshes={present_key: open_mesh},
    )
    wt = r["watertight"]
    assert wt[present_key]["watertight"] is False
    assert missing_key not in wt
    assert wt["passed"] is False
    assert wt["resolved"] is False  # both expected keys required before marking resolved
    assert wt["status"] == "fail"
    assert wt["missing_surfaces"] == [missing_key]
    assert missing_key in wt["reason"]

    # Aggregation surfaces BOTH the known failure and the incompleteness
    assert r["passed"] is False
    assert r["complete"] is False
    assert r["status"] == "fail"
    assert r["failed_checks"] == ["watertight"]
    assert r["unresolved_checks"] == ["watertight"]
    assert r["verdict"] == "screen failed (incomplete: watertight unresolved)"
    assert r["checks"]["watertight"] == {"status": "fail", "passed": False, "resolved": False}
    assert sp.project_screening_record(r) == r


def test_two_surface_tiled_failure_remains_resolved_fail(mount_meshes):
    meshes, _ = mount_meshes
    Vt, Ft, mt = meshes["tiled"]
    r = ex.screen(
        MOUNT_SPEC,
        20e-3,
        0.8e-3,
        "test",
        tiles=2,
        resolution=48,
        tile_resolution=24,
        meshes={"cell": meshes["cell"], "tiled": (Vt, Ft[:-1], mt)},
    )
    wt = r["watertight"]
    assert wt["cell"]["watertight"] is True and wt["tiled"]["watertight"] is False
    assert wt["passed"] is False and wt["resolved"] is True and wt["status"] == "fail"
    assert "missing_surfaces" not in wt
    assert r["passed"] is False and r["complete"] is True and r["status"] == "fail"
    assert r["failed_checks"] == ["watertight"] and r["unresolved_checks"] == []
    assert r["verdict"] == "screen failed"
    assert sp.project_screening_record(r) == r


def test_aggregation_handles_failed_and_unresolved_combinations():
    full = {k: {"status": "pass", "passed": True, "resolved": True} for k in ex.REQUIRED_CHECKS}

    # Failed + unresolved on the same check -> fail AND incomplete
    c1 = dict(full, watertight={"status": "fail", "passed": False, "resolved": False})
    a1 = ex.aggregate_screening(c1)
    assert a1["passed"] is False and a1["complete"] is False and a1["status"] == "fail"
    assert a1["failed_checks"] == ["watertight"] and a1["unresolved_checks"] == ["watertight"]
    assert a1["verdict"] == "screen failed (incomplete: watertight unresolved)"

    # Passed=True with resolved=False -> unresolved, never passed
    c2 = dict(full, watertight={"status": "unresolved", "passed": True, "resolved": False})
    a2 = ex.aggregate_screening(c2)
    assert a2["passed"] is False and a2["complete"] is False and a2["status"] == "unresolved"
    assert a2["failed_checks"] == [] and a2["unresolved_checks"] == ["watertight"]


@pytest.mark.parametrize("drop_key", ["cell", "tiled"])
def test_session_export_and_live_http_api_propagate_missing_surface_incompleteness(tmp_path, monkeypatch, drop_key):
    from app import live, server

    orig_build = ex.build

    def _partial_build(spec, tiles=3, resolution=64, tile_resolution=32, method="auto"):
        meshes, info = orig_build(spec, tiles, resolution, tile_resolution, method)
        meshes = {k: v for k, v in meshes.items() if k != drop_key}
        return meshes, info

    monkeypatch.setattr(ex, "build", _partial_build)

    # 1. Direct Session.export + report.json
    s = _mk_session(tmp_path, f"sess_drop_{drop_key}")
    out = s.call("export", {"design": MOUNT_DESIGN, "tiles": 2, "resolution": 48, "tile_resolution": 24})
    assert out["ok"], out
    res = out["result"]
    scr = res["screening"]
    assert scr["passed"] is False and scr["complete"] is False and scr["status"] == "unresolved"
    assert scr["failed_checks"] == [] and scr["unresolved_checks"] == ["watertight"]
    assert scr["watertight"]["passed"] is None and scr["watertight"]["resolved"] is False
    assert scr["watertight"]["status"] == "unresolved"
    assert scr["watertight"]["missing_surfaces"] == [drop_key]
    assert drop_key not in scr["watertight"]

    rep = json.loads((tmp_path / f"sess_drop_{drop_key}" / res["files"]["report"]["path"]).read_text(encoding="utf-8"))
    rep_scr = rep["screening"]
    assert rep_scr["passed"] is False and rep_scr["complete"] is False and rep_scr["status"] == "unresolved"
    assert rep_scr["unresolved_checks"] == ["watertight"]
    assert rep_scr["watertight"]["resolved"] is False and rep_scr["watertight"]["missing_surfaces"] == [drop_key]

    # 2. LiveBackend HTTP API + /api/session + report download + ZIP archive
    be = live.LiveBackend(tmp_path / f"gui_drop_{drop_key}", lock_path=tmp_path / f"gpu_{drop_key}.lock")
    app = server.create_app(be)
    try:
        with TestClient(app, base_url="http://127.0.0.1:8767") as cli:
            assert cli.post("/api/tools/set_material", json={"args": {"name": "PA12"}}).json()["ok"]
            assert cli.post("/api/tools/set_constraints", json={"args": {"cell_size": 20.0, "cell_size_unit": "mm"}}).json()["ok"]
            job = cli.post(
                "/api/tools/export",
                json={"args": {"design": MOUNT_DESIGN, "tiles": 2, "resolution": 48, "tile_resolution": 24}, "wait": True},
            ).json()["job"]
            assert job["status"] == "done" and job["output"]["ok"]
            api_scr = job["output"]["result"]["screening"]
            assert api_scr["passed"] is False and api_scr["complete"] is False and api_scr["status"] == "unresolved"
            assert api_scr["unresolved_checks"] == ["watertight"]
            assert api_scr["watertight"]["resolved"] is False and api_scr["watertight"]["missing_surfaces"] == [drop_key]

            sess = cli.get("/api/session").json()
            sess_scr = sess["exports"][0]["result"]["screening"]
            assert sess_scr["passed"] is False and sess_scr["complete"] is False and sess_scr["status"] == "unresolved"
            assert sess_scr["watertight"]["resolved"] is False and sess_scr["watertight"]["missing_surfaces"] == [drop_key]

            dl_rep = cli.get(sess["exports"][0]["files"]["report"]["url"]).json()
            assert dl_rep["screening"]["passed"] is False and dl_rep["screening"]["complete"] is False
            assert dl_rep["screening"]["watertight"]["resolved"] is False
            assert dl_rep["screening"]["watertight"]["missing_surfaces"] == [drop_key]

            zip_bytes = cli.get(sess["exports"][0]["zip_url"]).content
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                rep_name = [nm for nm in zf.namelist() if nm.endswith("report.json")][0]
                zip_rep = json.loads(zf.read(rep_name).decode("utf-8"))
            assert zip_rep["screening"]["watertight"]["resolved"] is False
            assert zip_rep["screening"]["watertight"]["missing_surfaces"] == [drop_key]
            assert zip_rep["screening"]["passed"] is False and zip_rep["screening"]["complete"] is False
    finally:
        be.shutdown()


def test_ordinary_two_surface_export_path_end_to_end_and_checker_hash(tmp_path):
    assert certify.checker_hash() == "1eec0718a004752a"
    s = _mk_session(tmp_path, "ordinary_export")
    out = s.call("export", {"design": MOUNT_DESIGN, "tiles": 2, "resolution": 48, "tile_resolution": 24})
    assert out["ok"], out
    res = out["result"]
    assert set(res["files"].keys()) == {"cell", "tiled", "report"}
    scr = res["screening"]
    assert scr["passed"] is True and scr["complete"] is True and scr["status"] == "pass"
    assert scr["watertight"] == {"cell": True, "tiled": True, "passed": True, "resolved": True, "status": "pass"}
    rep = json.loads((tmp_path / "ordinary_export" / res["files"]["report"]["path"]).read_text(encoding="utf-8"))
    assert rep["screening"]["passed"] is True and rep["screening"]["complete"] is True
    assert rep["screening"]["watertight"]["passed"] is True and rep["screening"]["watertight"]["resolved"] is True
    assert rep["screening"]["watertight"]["cell"]["watertight"] is True
    assert rep["screening"]["watertight"]["tiled"]["watertight"] is True
