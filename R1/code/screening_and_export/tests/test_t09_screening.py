"""Comprehensive unit and integration tests for Task T09 (connector-span & void screening correction).

Covers:
  1. Analytic straight square & round connector measurement accuracy and defect detection.
  2. Independent 5-check aggregation invariants (`solid`, `connector`, `void`, `tiled_connectivity`, `watertight`),
     including `passed=True` iff `complete=True` and all 5 checks present, resolved, and passing.
  3. Void-only failure, connector-only failure, connectivity-only failure, watertightness-only failure,
     straddling connector envelope (unresolved), curved TPMS (unresolved), missing cell_size, missing printer_limit.
  4. Live production `Session` (`screen_manufacturing` and `export`), CLI, exported `report.json`,
     and HTTP API parity (`LiveBackend` + Starlette `TestClient`).
  5. Exported marching-cubes contour measurement explicitly labeled as a distinct representation.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest
from starlette.testclient import TestClient

from amm import connector as conn, export as ex, tools


def _mk_session(tmp_path, name="s", material="PA12", cell_mm=20.0):
    s = tools.Session(tmp_path / name, profile="C")
    if material is not None:
        if isinstance(material, str):
            assert s.call("set_material", {"name": material})["ok"]
        else:
            assert s.call("set_material", material)["ok"]
    if cell_mm is not None:
        assert s.call("set_constraints", {"cell_size": cell_mm, "cell_size_unit": "mm"})["ok"]
    return s


# ---------------------------------------------------------------------------------------------------------------
# 1. Aggregation invariants (all combinations of pass / fail / unresolved / missing)
# ---------------------------------------------------------------------------------------------------------------
def _ok():
    return dict(status="pass", passed=True, resolved=True)


def _fail():
    return dict(status="fail", passed=False, resolved=True)


def _unres():
    return dict(status="unresolved", passed=None, resolved=False)


def test_aggregation_requires_all_five_present_resolved_and_passing():
    full_pass = {k: _ok() for k in ex.REQUIRED_CHECKS}
    a = ex.aggregate_screening(full_pass)
    assert a["passed"] is True and a["complete"] is True and a["status"] == "pass" and a["verdict"] == "screen passed"
    assert a["failed_checks"] == [] and a["unresolved_checks"] == []

    # Missing any single required check -> incomplete and NEVER passed
    for k in ex.REQUIRED_CHECKS:
        c = dict(full_pass)
        c.pop(k)
        r = ex.aggregate_screening(c)
        assert r["passed"] is False and r["complete"] is False and r["status"] == "unresolved"
        assert r["unresolved_checks"] == [k]

    # Any single check unresolved -> incomplete and NEVER passed
    for k in ex.REQUIRED_CHECKS:
        c = dict(full_pass)
        c[k] = _unres()
        r = ex.aggregate_screening(c)
        assert r["passed"] is False and r["complete"] is False and r["status"] == "unresolved"
        assert r["unresolved_checks"] == [k]

    # Any single check failing (including void-only, connectivity-only, watertight-only, connector-only) -> fail
    for k in ex.REQUIRED_CHECKS:
        c = dict(full_pass)
        c[k] = _fail()
        r = ex.aggregate_screening(c)
        assert r["passed"] is False and r["complete"] is True and r["status"] == "fail"
        assert r["failed_checks"] == [k] and r["verdict"] == "screen failed"

    # Mixed fail + unresolved -> status="fail", passed=False, complete=False
    c = dict(full_pass)
    c["void"] = _fail()
    c["connector"] = _unres()
    r = ex.aggregate_screening(c)
    assert r["passed"] is False and r["complete"] is False and r["status"] == "fail"
    assert r["failed_checks"] == ["void"] and r["unresolved_checks"] == ["connector"]


# ---------------------------------------------------------------------------------------------------------------
# 2. Analytic connector measurement & defect detection
# ---------------------------------------------------------------------------------------------------------------
def test_exact_2d_inscribed_diam_exact_for_odd_and_even_squares():
    for k in (1, 2, 3, 4, 5, 6, 8):
        d = conn.exact_2d_inscribed_diam_vox(np.ones((k, k), dtype=bool))
        assert d == pytest.approx(float(k), abs=1e-2)
    # Rectangle 3 x 7 -> min side 3
    assert conn.exact_2d_inscribed_diam_vox(np.ones((3, 7), dtype=bool)) == pytest.approx(3.0, abs=1e-2)


def test_sub1pct_square_and_round_controls_and_defect_detection():
    # Sub-1% square bar control
    sq = dict(family="resonator", kind="cube_bars", params=dict(c=0.80, w=0.065))
    f, _ = conn.solid_field_phase(sq, 64, 0.0)
    solid = f >= 0.5
    m = conn.measure_voxel_span(solid, sq, 64, 0.0)
    assert m["resolved"] and m["span_connected"] and m["junction"]["connected"] and m["junction"]["no_necking"]
    assert abs(m["d_eff_a"] - 0.065) <= 1.0 / 64.0 + 1e-6

    # Break midspan -> detected as 0 and disconnected
    s_brk = solid.copy()
    s_brk[0, :, :] = False
    mb = conn.measure_voxel_span(s_brk, sq, 64, 0.0)
    assert mb["d_eff_a"] == 0.0 and mb["span_connected"] is False

    # Sub-1% round ligament control
    rd = dict(family="resonator", kind="sphere_ligaments", params=dict(c=0.45, w=0.070))
    fr, _ = conn.solid_field_phase(rd, 64, 0.0)
    mr = conn.measure_voxel_span(fr >= 0.5, rd, 64, 0.0)
    assert mr["resolved"] and mr["span_connected"] and mr["junction"]["connected"]
    assert abs(mr["d_eff_a"] - 0.070) <= 1.4 / 64.0 + 1e-6


# ---------------------------------------------------------------------------------------------------------------
# 3. Live screening scenarios: pass, void-only fail, connector-only fail, straddling, TPMS, missing inputs,
#    connectivity fail, watertightness fail
# ---------------------------------------------------------------------------------------------------------------
def test_live_complete_pass_and_distinct_exported_contour(tmp_path):
    s = _mk_session(tmp_path, "pass", "PA12", 20.0)
    d = {"kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}}
    r = s.call("screen_manufacturing", {"design": d, "tiles": 2, "resolution": 48})["result"]
    assert r["schema_version"] == "amm-screen/2"
    assert r["passed"] is True and r["complete"] is True and r["status"] == "pass" and r["verdict"] == "screen passed"
    for k in ex.REQUIRED_CHECKS:
        assert r[k]["passed"] is True and r[k]["resolved"] is True and r[k]["status"] == "pass"
    ec = r["exported_contour_connector"]
    assert ec["resolved"] is True and "different geometric representation" in ec["note"]
    assert ec["span_min_mm"] == pytest.approx(3.026, abs=0.18)


def test_live_void_only_failure_fails_screen(tmp_path):
    # Dense cube_bars (in-box): solid (1.72 mm) and connector ([3.39, 3.96] mm) pass 1.4 mm,
    # while void channel (1.09 mm) fails -> STRICT void-only failure!
    s = _mk_session(tmp_path, "void_fail", "PA12", 10.0)
    d = {"kind": "cube_bars", "params": {"c": 0.86, "w": 0.36}}
    r = s.call(
        "screen_manufacturing",
        {"design": d, "tiles": 2, "resolution": 64, "printer_min_feature_mm": 1.4},
    )["result"]
    assert r["solid"]["passed"] is True
    assert r["connector"]["passed"] is True
    assert r["tiled_connectivity"]["passed"] is True
    assert r["watertight"]["passed"] is True
    assert r["void"]["passed"] is False and r["void"]["status"] == "fail"
    assert r["min_feature"]["void_passed"] is False
    assert r["passed"] is False and r["complete"] is True and r["status"] == "fail"
    assert r["failed_checks"] == ["void"] and r["verdict"] == "screen failed"


def test_live_connector_only_failure_on_sub1pct_bars(tmp_path):
    # 316L cell (w=0.06, bar <1% solid) at n=96 against 0.85 mm limit: bulk solid opening ~0.938 mm PASSES,
    # while connector envelope [0.521, 0.729] mm lies wholly below 0.85 mm -> connector-only FAIL!
    s = _mk_session(tmp_path, "conn_fail", "316L", 10.0)
    d = {"kind": "cube_bars", "params": {"c": 0.786957, "w": 0.06}}
    r = s.call(
        "screen_manufacturing",
        {"design": d, "tiles": 2, "resolution": 96, "printer_min_feature_mm": 0.85},
    )["result"]
    assert r["solid"]["passed"] is True
    assert r["void"]["passed"] is True
    assert r["tiled_connectivity"]["passed"] is True
    assert r["watertight"]["passed"] is True
    assert r["connector"]["passed"] is False and r["connector"]["status"] == "fail"
    assert r["connector"]["envelope_mm"][1] < 0.85
    assert r["passed"] is False and r["complete"] is True and r["status"] == "fail"
    assert r["failed_checks"] == ["connector"]


def test_live_straddling_connector_is_unresolved_not_pass(tmp_path):
    # 316L cell at n=64 against 0.3 mm or 0.5 mm: envelope [0.260, 0.990] straddles both limits -> unresolved!
    s = _mk_session(tmp_path, "straddle", "316L", 10.0)
    d = {"kind": "cube_bars", "params": {"c": 0.786957, "w": 0.06}}
    for lim in (0.3, 0.5):
        r = s.call(
            "screen_manufacturing",
            {"design": d, "tiles": 2, "resolution": 64, "printer_min_feature_mm": lim},
        )["result"]
        assert r["solid"]["passed"] is True and r["void"]["passed"] is True
        assert r["connector"]["passed"] is None and r["connector"]["status"] == "unresolved"
        assert r["passed"] is False and r["complete"] is False and r["status"] == "unresolved"
        assert r["unresolved_checks"] == ["connector"]


def test_live_tpms_connector_unresolved_cannot_pass(tmp_path):
    s = _mk_session(tmp_path, "tpms", "PA12", 20.0)
    d = {"kind": "gyroid", "params": {"density": 0.35, "mode": "network"}}
    r = s.call("screen_manufacturing", {"design": d, "tiles": 2, "resolution": 32})["result"]
    assert r["connector"]["passed"] is None and r["connector"]["status"] == "unresolved"
    assert r["passed"] is False and r["complete"] is False and r["status"] == "unresolved"
    assert "connector" in r["unresolved_checks"]


def test_live_missing_cell_size_and_missing_printer_limit_are_unresolved_not_pass(tmp_path):
    d = {"kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}}
    # Missing cell size
    s1 = _mk_session(tmp_path, "no_cell", "PA12", cell_mm=None)
    r1 = s1.call("screen_manufacturing", {"design": d, "tiles": 2, "resolution": 32})["result"]
    assert r1["passed"] is False and r1["complete"] is False and r1["status"] == "unresolved"
    assert set(r1["unresolved_checks"]) == {"solid", "connector", "void"}

    # Missing printer limit (custom material without default min_feature)
    s2 = _mk_session(tmp_path, "no_lim", {"E_Pa": 2e9, "nu": 0.35, "rho_kg_m3": 1100.0}, cell_mm=20.0)
    r2 = s2.call("screen_manufacturing", {"design": d, "tiles": 2, "resolution": 32})["result"]
    assert r2["passed"] is False and r2["complete"] is False and r2["status"] == "unresolved"
    assert set(r2["unresolved_checks"]) == {"solid", "connector", "void"}


def test_connectivity_failure_and_watertight_failure():
    # Connectivity failure: non-percolating Schwarz P network at low density (0.12)
    spec_disc = dict(family="tpms", kind="schwarz_p", params=dict(density=0.12, mode="network"))
    r_conn = ex.screen(spec_disc, 20e-3, 0.8e-3, "test", tiles=2, resolution=32, tile_resolution=16)
    assert r_conn["tiled_connectivity"]["passed"] is False and r_conn["tiled_connectivity"]["status"] == "fail"
    assert r_conn["passed"] is False and r_conn["status"] == "fail"
    assert "tiled_connectivity" in r_conn["failed_checks"]

    # Watertightness-only failure: mount_PA12 with 1 triangle removed from cell mesh -> open boundary edges
    spec_ok = dict(family="resonator", kind="cube_bars", params=dict(c=0.592174, w=0.151304))
    meshes, _ = ex.build(spec_ok, tiles=2, resolution=48, tile_resolution=24)
    Vc, Fc, mc = meshes["cell"]
    meshes_open = {"cell": (Vc, Fc[:-1], mc), "tiled": meshes["tiled"]}
    r_wt = ex.screen(spec_ok, 20e-3, 0.8e-3, "test", tiles=2, resolution=48, tile_resolution=24, meshes=meshes_open)
    assert r_wt["solid"]["passed"] is True and r_wt["connector"]["passed"] is True and r_wt["void"]["passed"] is True
    assert r_wt["tiled_connectivity"]["passed"] is True
    assert r_wt["watertight"]["passed"] is False and r_wt["watertight"]["status"] == "fail"
    assert r_wt["watertight"]["cell"]["watertight"] is False and r_wt["watertight"]["cell"]["boundary_edges"] > 0
    assert r_wt["passed"] is False and r_wt["complete"] is True and r_wt["status"] == "fail"
    assert r_wt["failed_checks"] == ["watertight"]


# ---------------------------------------------------------------------------------------------------------------
# 4. End-to-end LiveBackend HTTP API + exported report.json + ZIP archive parity
# ---------------------------------------------------------------------------------------------------------------
def test_live_api_and_export_report_parity(tmp_path):
    from app import live, server
    be = live.LiveBackend(tmp_path / "gui_root", lock_path=tmp_path / "gpu.lock")
    app = server.create_app(be)
    with TestClient(app, base_url="http://127.0.0.1:8767") as cli:
        assert cli.post("/api/tools/set_material", json={"args": {"name": "PA12"}}).json()["ok"]
        assert cli.post("/api/tools/set_constraints", json={"args": {"cell_size": 10.0, "cell_size_unit": "mm"}}).json()["ok"]

        # Strict void-only failure via HTTP API export
        d_void = {"kind": "cube_bars", "params": {"c": 0.86, "w": 0.36}}
        job = cli.post(
            "/api/tools/export",
            json={
                "args": {
                    "design": d_void,
                    "tiles": 2,
                    "resolution": 64,
                    "tile_resolution": 24,
                    "printer_min_feature_mm": 1.4,
                },
                "wait": True,
            },
        ).json()["job"]
        assert job["status"] == "done" and job["output"]["ok"]
        exp_res = job["output"]["result"]
        api_scr = exp_res["screening"]
        assert api_scr["passed"] is False and api_scr["complete"] is True and api_scr["status"] == "fail"
        assert api_scr["failed_checks"] == ["void"]

        # Verify /api/session agrees
        sess = cli.get("/api/session").json()
        sess_scr = sess["exports"][0]["result"]["screening"]
        assert sess_scr["passed"] == api_scr["passed"]
        assert sess_scr["complete"] == api_scr["complete"]
        assert sess_scr["status"] == api_scr["status"]
        assert sess_scr["checks"] == api_scr["checks"]

        # Verify downloaded report.json agrees
        rep_url = sess["exports"][0]["files"]["report"]["url"]
        rep = cli.get(rep_url).json()
        rep_scr = rep["screening"]
        assert rep_scr["passed"] == api_scr["passed"]
        assert rep_scr["complete"] == api_scr["complete"]
        assert rep_scr["status"] == api_scr["status"]
        assert rep_scr["failed_checks"] == ["void"]
        assert rep_scr["exported_contour_connector"]["resolved"] is True

        # Verify export ZIP contains identical report.json
        zip_bytes = cli.get(sess["exports"][0]["zip_url"]).content
        import io
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            rep_name = [nm for nm in zf.namelist() if nm.endswith("report.json")][0]
            rep_zip = json.loads(zf.read(rep_name).decode("utf-8"))
        assert rep_zip["screening"]["checks"] == api_scr["checks"]
        assert rep_zip["screening"]["passed"] is False and rep_zip["screening"]["complete"] is True
    be.shutdown()
