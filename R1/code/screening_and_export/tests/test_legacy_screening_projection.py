"""Regression tests for legacy manufacturing screening projection (X0_3 / R3.6 & N0.7).

Ensures that:
  1. Legacy `amm-screen/1` and schema-less screening records with missing required checks
     (such as missing `connector`, missing `tiled` watertight surface, or unenforced `void`
     failure) can NEVER present a current complete pass (`passed=True` or `complete=True`)
     across Python projection, session API, record API, export report downloads, export ZIP
     archives, job endpoints, and SSE events.
  2. The original archived manufacturing record is preserved separately under `historical_record`
     (with `historical_summary`), and historical files on disk remain strictly unmodified.
  3. Compact legacy watertight records (`{"cell": true, "tiled": true}`) resolve consistently
     to `watertight.status == "pass"` (fixing the `cell pass, tiled pass` vs `unresolved`
     mismatch), while genuinely incomplete watertight records (missing `cell` or `tiled`)
     are flagged `watertight.status == "unresolved"` and prevent a pass.
  4. Current valid `amm-screen/2` records pass through completely unchanged, and projection
     is strictly idempotent and preserves `checker_hash()` untouched.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest

REPO_RESULTS = Path(r"C:\AI\AgenticMetamaterials\results")
os.environ.setdefault("AMM_RESULTS_DIR", str(REPO_RESULTS))
os.environ.setdefault("AMM_DATA_DIR", str(REPO_RESULTS / "atlas"))

from amm import certify, export as ex, screening_projection as sp, tools  # noqa: E402
from app import backend as bk, outcomes as app_outcomes, server as srv  # noqa: E402

FIX_LEGACY_316L_CERT = REPO_RESULTS / "verification/v6/case2/session_316L/certificates/f1d00ed043a926f1_0dc7c12bea6f73f4.json"
FIX_LEGACY_316L_EXPORT = REPO_RESULTS / "verification/v6/case2/session_316L/exports/cube_bars_f1d00ed0_0dc7c1"
FIX_LEGACY_316L_LOG = REPO_RESULTS / "verification/v6/case2/session_316L/session.jsonl"
FIX_GUI_8729_LOG = REPO_RESULTS / "gui/sessions/live-20261108-060337-8729/session.jsonl"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _free_port() -> int:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def _http_get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_post(base: str, path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


@pytest.fixture
def http_server(tmp_path):
    import uvicorn

    be = srv.build_backend("mock", tmp_path / "mock_gui")
    port = _free_port()
    us = uvicorn.Server(uvicorn.Config(srv.create_app(be), host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=us.run, daemon=True)
    th.start()
    for _ in range(200):
        if us.started:
            break
        time.sleep(0.05)
    assert us.started
    try:
        yield f"http://127.0.0.1:{port}", be
    finally:
        us.should_exit = True
        th.join(5)


def _load_archived_316l_session(be: bk.MockBackend, tag: str = "v6_316L_x03") -> tuple[Path, str]:
    raw_lines = [json.loads(ln) for ln in FIX_LEGACY_316L_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    head = next(r for r in raw_lines if r.get("type") == "session")
    s = bk.MockSession(
        be._session_root(tag),
        profile=head["profile"],
        index=be.index,
        schema=head.get("schema_version") or head.get("schema"),
    )
    cdir = s.root / "certificates"
    cdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIX_LEGACY_316L_CERT, cdir / FIX_LEGACY_316L_CERT.name)
    dst_exp = s.root / "exports" / FIX_LEGACY_316L_EXPORT.name
    dst_exp.mkdir(parents=True, exist_ok=True)
    dst_report = dst_exp / "report.json"
    shutil.copyfile(FIX_LEGACY_316L_EXPORT / "report.json", dst_report)
    (dst_exp / "cell.stl").write_bytes(b"solid cell\nendsolid cell\n")
    (dst_exp / "tiled_3x3x3.stl").write_bytes(b"solid tiled\nendsolid tiled\n")
    orig_report_sha = _sha256(dst_report)
    for rec in raw_lines:
        if rec.get("type") == "call":
            s.apply_recorded(rec)
    be.session = s
    be.session_meta = dict(kind="recorded", id="v6/case2/session_316L", profile=head["profile"])
    return dst_report, orig_report_sha


# ---------------------------------------------------------------------------------------------------------------
# 1. Pure projection invariants
# ---------------------------------------------------------------------------------------------------------------
def test_archived_316l_compact_and_report_screening_projection():
    raw_lines = [json.loads(ln) for ln in FIX_LEGACY_316L_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    exp_rec = next(r for r in raw_lines if r.get("type") == "call" and r.get("tool") == "export")
    compact_orig = copy.deepcopy(exp_rec["result"]["screening"])
    compact_before = copy.deepcopy(compact_orig)

    proj = sp.project_screening_record(compact_orig)
    assert compact_orig == compact_before  # non-mutating
    assert proj["schema_version"] == "amm-screen/2"
    assert proj["passed"] is False
    assert proj["complete"] is False
    assert proj["status"] == "unresolved"
    assert proj["failed_checks"] == []
    assert proj["unresolved_checks"] == ["connector"]
    assert proj["projected_from_legacy"] is True
    assert proj["assessment_status"] == "historical_unassessed"
    assert proj["superseded_by_projection"] is True
    assert proj["verdict"] != "screen passed"
    assert "historical record" in proj["verdict"] and "connector" in proj["verdict"]
    # Individual checks: solid, void, tiled_connectivity, watertight all resolved pass; connector unresolved
    assert proj["checks"]["solid"] == {"status": "pass", "passed": True, "resolved": True}
    assert proj["checks"]["void"] == {"status": "pass", "passed": True, "resolved": True}
    assert proj["checks"]["tiled_connectivity"] == {"status": "pass", "passed": True, "resolved": True}
    assert proj["checks"]["watertight"] == {"status": "pass", "passed": True, "resolved": True}
    assert proj["watertight"]["passed"] is True and proj["watertight"]["resolved"] is True and proj["watertight"]["status"] == "pass"
    assert proj["checks"]["connector"] == {"status": "unresolved", "passed": None, "resolved": False}
    assert proj["connector"]["present"] is False and proj["connector"]["historical_missing"] is True
    # Original record preserved separately
    assert proj["historical_record"] == compact_before
    assert proj["historical_summary"] == {
        "schema_version": "legacy",
        "verdict": "screen passed",
        "passed": True,
        "complete": True,
    }
    # Strict idempotency
    assert sp.project_screening_record(proj) == proj

    # Full report.json amm-screen/1 record
    rep = json.loads((FIX_LEGACY_316L_EXPORT / "report.json").read_text(encoding="utf-8"))
    rep_scr_orig = copy.deepcopy(rep["screening"])
    proj_rep = sp.project_screening_record(rep_scr_orig)
    assert proj_rep["passed"] is False and proj_rep["complete"] is False and proj_rep["status"] == "unresolved"
    assert proj_rep["unresolved_checks"] == ["connector"] and proj_rep["failed_checks"] == []
    assert proj_rep["checks"]["watertight"] == {"status": "pass", "passed": True, "resolved": True}
    assert proj_rep["historical_record"] == rep["screening"]
    assert proj_rep["historical_summary"] == {
        "schema_version": "amm-screen/1",
        "verdict": "screen passed",
        "passed": True,
        "complete": True,
    }
    assert sp.project_screening_record(proj_rep) == proj_rep


def test_watertight_surface_completeness_and_legacy_void_enforcement():
    base_legacy = {
        "complete": True,
        "passed": True,
        "verdict": "screen passed",
        "min_feature": {
            "passed": True,
            "void_passed": True,
            "solid_est_mm": 1.4,
            "void_est_mm": 2.0,
            "printer_limit_mm": 0.3,
        },
        "tiled_connectivity": {"tiles": 3, "n_components": 1, "largest_fraction": 1.0, "spans": [True, True, True], "passed": True},
        "watertight": {"cell": True, "tiled": True},
    }

    # Missing tiled surface -> watertight unresolved, never a pass
    miss_tiled = copy.deepcopy(base_legacy)
    miss_tiled["watertight"] = {"cell": True}
    p_mt = sp.project_screening_record(miss_tiled)
    assert p_mt["passed"] is False and p_mt["complete"] is False and p_mt["status"] == "unresolved"
    assert p_mt["watertight"]["status"] == "unresolved" and p_mt["watertight"]["passed"] is None
    assert p_mt["watertight"]["missing_surfaces"] == ["tiled"]
    assert p_mt["unresolved_checks"] == ["connector", "watertight"]
    assert p_mt["historical_record"] == miss_tiled

    # Explicit null tiled surface with stale passed=True -> still unresolved
    null_tiled = copy.deepcopy(base_legacy)
    null_tiled["watertight"] = {"cell": {"watertight": True}, "tiled": None, "passed": True}
    p_nt = sp.project_screening_record(null_tiled)
    assert p_nt["watertight"]["status"] == "unresolved" and p_nt["watertight"]["passed"] is None
    assert "watertight" in p_nt["unresolved_checks"]

    # Tiled surface failed -> watertight fail
    bad_tiled = copy.deepcopy(base_legacy)
    bad_tiled["watertight"] = {"cell": True, "tiled": False}
    p_bt = sp.project_screening_record(bad_tiled)
    assert p_bt["watertight"]["status"] == "fail" and p_bt["watertight"]["passed"] is False
    assert p_bt["status"] == "fail" and p_bt["passed"] is False and p_bt["complete"] is False
    assert p_bt["failed_checks"] == ["watertight"] and p_bt["unresolved_checks"] == ["connector"]

    # Legacy void-only failure that historically reported passed=True -> projected status="fail"
    void_fail = copy.deepcopy(base_legacy)
    void_fail["min_feature"]["void_passed"] = False
    p_vf = sp.project_screening_record(void_fail)
    assert p_vf["passed"] is False and p_vf["complete"] is False and p_vf["status"] == "fail"
    assert p_vf["assessment_status"] == "historical_failed"
    assert p_vf["failed_checks"] == ["void"] and p_vf["unresolved_checks"] == ["connector"]
    assert p_vf["superseded_by_projection"] is True
    assert p_vf["historical_record"]["passed"] is True
    assert sp.project_screening_record(p_vf) == p_vf


def test_current_v2_records_unchanged_and_malformed_v2_blocked():
    # Valid live amm-screen/2 complete pass is returned untouched
    valid_v2 = {
        "schema_version": "amm-screen/2",
        "solid": {"status": "pass", "passed": True, "resolved": True, "est_mm": 2.97},
        "connector": {"status": "pass", "passed": True, "resolved": True, "envelope_mm": [1.67, 4.58]},
        "void": {"status": "pass", "passed": True, "resolved": True, "est_mm": 5.47},
        "tiled_connectivity": {"status": "pass", "passed": True, "resolved": True, "tiles": 2, "n_components": 1, "spans": [True, True, True]},
        "watertight": {"cell": True, "tiled": True, "status": "pass", "passed": True, "resolved": True},
        "checks": {k: {"status": "pass", "passed": True, "resolved": True} for k in ex.REQUIRED_CHECKS},
        "passed": True,
        "complete": True,
        "status": "pass",
        "verdict": "screen passed",
        "failed_checks": [],
        "unresolved_checks": [],
    }
    p_ok = sp.project_screening_record(valid_v2)
    assert p_ok == valid_v2
    assert "historical_record" not in p_ok and "projected_from_legacy" not in p_ok

    # Malformed v2 claiming passed=True with missing connector -> blocked!
    malformed = copy.deepcopy(valid_v2)
    malformed.pop("connector")
    p_bad = sp.project_screening_record(malformed)
    assert p_bad["passed"] is False and p_bad["complete"] is False and p_bad["status"] == "unresolved"
    assert p_bad["unresolved_checks"] == ["connector"]
    assert p_bad["historical_record"] == malformed


def test_corpus_wide_archived_reports_and_logs_zero_false_passes():
    report_paths = sorted(REPO_RESULTS.rglob("report.json"))
    log_paths = sorted(REPO_RESULTS.rglob("session.jsonl"))
    n_rep = 0
    for p in report_paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        scr = d.get("screening")
        if not isinstance(scr, dict):
            continue
        n_rep += 1
        proj = sp.project_screening_record(scr)
        assert proj["passed"] is False, (p, proj)
        assert proj["complete"] is False, (p, proj)
        assert "connector" in proj["unresolved_checks"], (p, proj)
        assert proj["historical_record"] == scr
        assert sp.project_screening_record(proj) == proj
    assert n_rep >= 20

    n_log = 0
    for p in log_paths:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec.get("type") == "call" and rec.get("ok") and rec.get("tool") in ("export", "screen_manufacturing"):
                res = rec.get("result") or {}
                scr = res.get("screening") if rec["tool"] == "export" else res
                if not isinstance(scr, dict):
                    continue
                n_log += 1
                proj = sp.project_screening_record(scr)
                assert proj["passed"] is False, (p, rec.get("seq"), proj)
                assert proj["complete"] is False, (p, rec.get("seq"), proj)
                assert "connector" in proj["unresolved_checks"], (p, rec.get("seq"), proj)
                assert proj["historical_record"] == scr
                assert sp.project_screening_record(proj) == proj
    assert n_log >= 40


# ---------------------------------------------------------------------------------------------------------------
# 2. Full-stack HTTP API, report download, export ZIP, job & SSE projection on archived 316L + legacy records
# ---------------------------------------------------------------------------------------------------------------
def test_archived_316l_fullstack_session_api_export_zip_and_sse(http_server):
    base, be = http_server
    dst_report, orig_report_sha = _load_archived_316l_session(be)
    export_name = FIX_LEGACY_316L_EXPORT.name

    def _assert_316l_projected_screen(scr: dict, label: str, expect_hist_schema: str):
        assert scr["schema_version"] == "amm-screen/2", (label, scr)
        assert scr["passed"] is False, (label, scr)
        assert scr["complete"] is False, (label, scr)
        assert scr["status"] == "unresolved", (label, scr)
        assert scr["failed_checks"] == [], (label, scr)
        assert scr["unresolved_checks"] == ["connector"], (label, scr)
        assert scr["projected_from_legacy"] is True, (label, scr)
        assert scr["assessment_status"] == "historical_unassessed", (label, scr)
        assert scr["superseded_by_projection"] is True, (label, scr)
        assert scr["verdict"] != "screen passed" and "historical record" in scr["verdict"], (label, scr)
        assert scr["checks"]["watertight"] == {"status": "pass", "passed": True, "resolved": True}, (label, scr)
        assert scr["checks"]["connector"] == {"status": "unresolved", "passed": None, "resolved": False}, (label, scr)
        assert scr["historical_record"]["passed"] is True, (label, scr)
        assert scr["historical_record"]["complete"] is True, (label, scr)
        assert scr["historical_record"]["verdict"] == "screen passed", (label, scr)
        assert scr["historical_summary"]["schema_version"] == expect_hist_schema, (label, scr)

    # 1. GET /api/session (contains both seq 13 export and seq 12 screen_manufacturing)
    sess = _http_get(base, "/api/session")
    assert len(sess["exports"]) == 2
    assert sess["exports"][0]["tool"] == "export" and sess["exports"][0]["seq"] == 13
    assert sess["exports"][1]["tool"] == "screen_manufacturing" and sess["exports"][1]["seq"] == 12
    _assert_316l_projected_screen(sess["exports"][0]["result"]["screening"], "GET /api/session export#13", "legacy")
    _assert_316l_projected_screen(sess["exports"][1]["result"], "GET /api/session screen_manufacturing#12", "amm-screen/1")

    # 2. GET /api/session/record/12 and /13 (both screen_manufacturing and export records)
    rec12 = _http_get(base, "/api/session/record/12")
    assert rec12["tool"] == "screen_manufacturing"
    _assert_316l_projected_screen(rec12["result"], "GET /api/session/record/12", "amm-screen/1")
    assert rec12["result_hash"] == tools.result_hash(rec12["result"])

    rec13 = _http_get(base, "/api/session/record/13")
    assert rec13["tool"] == "export"
    _assert_316l_projected_screen(rec13["result"]["screening"], "GET /api/session/record/13", "legacy")
    assert rec13["result_hash"] == tools.result_hash(rec13["result"])

    # 3. GET /api/session-files/.../report.json
    with urllib.request.urlopen(base + f"/api/session-files/exports/{export_name}/report.json", timeout=15) as r:
        dl_rep_bytes = r.read()
    dl_rep = json.loads(dl_rep_bytes.decode("utf-8"))
    _assert_316l_projected_screen(dl_rep["screening"], "GET /api/session-files report.json", "amm-screen/1")
    assert dl_rep["certificate"]["verdict"] == "undetermined"
    assert dl_rep["outcome"]["outcome"] == "numerically_undetermined"
    # Advertised bytes/sha256 in GET /api/session match downloaded projected report.json
    dl_sha = hashlib.sha256(dl_rep_bytes).hexdigest()
    assert sess["exports"][0]["result"]["files"]["report"]["bytes"] == len(dl_rep_bytes)
    assert sess["exports"][0]["result"]["files"]["report"]["sha256"] == dl_sha

    # 4. GET /api/export-zip/{name}
    with urllib.request.urlopen(base + f"/api/export-zip/{export_name}", timeout=15) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    zip_rep_bytes = zf.read(f"{export_name}/report.json")
    assert zip_rep_bytes == dl_rep_bytes
    zip_log_lines = [json.loads(ln) for ln in zf.read(f"{export_name}/session.jsonl").decode("utf-8").splitlines() if ln.strip()]
    zip_exp = next(r for r in zip_log_lines if r.get("type") == "call" and r.get("tool") == "export")
    _assert_316l_projected_screen(zip_exp["result"]["screening"], "ZIP session.jsonl", "legacy")
    assert zip_exp["result_hash"] == tools.result_hash(zip_exp["result"])

    # 5. Replayed POST /api/tools/export + GET /api/jobs + GET /api/jobs/{id} + SSE
    raw_lines = [json.loads(ln) for ln in FIX_LEGACY_316L_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    orig_exp = next(r for r in raw_lines if r.get("type") == "call" and r.get("tool") == "export")
    exp_args = copy.deepcopy(orig_exp["args"])
    be.index[be.session.lookup_key("export", exp_args)] = dict(session="v6/case2/session_316L", record=copy.deepcopy(orig_exp))

    sse_events = []

    def listen():
        with urllib.request.urlopen(base + "/api/events", timeout=20) as resp:
            for line in resp:
                txt = line.decode("utf-8").strip()
                if txt.startswith("data: "):
                    ev = json.loads(txt[6:])
                    sse_events.append(ev)
                    if ev.get("type") == "job" and ev["job"].get("tool") == "export" and ev["job"].get("status") == "done":
                        return

    th = threading.Thread(target=listen, daemon=True)
    th.start()
    time.sleep(0.3)
    st, exp_out = _http_post(base, "/api/tools/export", {"args": exp_args, "wait": True})
    assert st == 200
    th.join(15)

    job = exp_out["job"]
    _assert_316l_projected_screen(job["output"]["result"]["screening"], "POST /api/tools/export", "legacy")
    job_one = _http_get(base, f"/api/jobs/{job['id']}")
    _assert_316l_projected_screen(job_one["output"]["result"]["screening"], "GET /api/jobs/{id}", "legacy")
    sse_job = [e["job"] for e in sse_events if e.get("type") == "job" and e["job"].get("id") == job["id"] and e["job"].get("status") == "done"][-1]
    _assert_316l_projected_screen(sse_job["output"]["result"]["screening"], "SSE job event", "legacy")

    # 6. Replayed POST /api/tools/screen_manufacturing with legacy amm-screen/1 record
    leg_scr = json.loads((FIX_LEGACY_316L_EXPORT / "report.json").read_text(encoding="utf-8"))["screening"]
    scr_args = dict(design=exp_args["design"], tiles=3, resolution=64)
    scr_rec = dict(seq=99, ok=True, tool="screen_manufacturing", args=scr_args, result=leg_scr, dt_s=0.1)
    be.index[be.session.lookup_key("screen_manufacturing", scr_args)] = dict(session="v6/case2/session_316L", record=scr_rec)
    st2, scr_out = _http_post(base, "/api/tools/screen_manufacturing", {"args": scr_args, "wait": True})
    assert st2 == 200
    _assert_316l_projected_screen(scr_out["job"]["output"]["result"], "POST /api/tools/screen_manufacturing", "amm-screen/1")
    job_scr = _http_get(base, f"/api/jobs/{scr_out['job']['id']}")
    _assert_316l_projected_screen(job_scr["output"]["result"], "GET /api/jobs/{id} screen_manufacturing", "amm-screen/1")

    # On-disk report.json remained completely unmodified
    assert _sha256(dst_report) == orig_report_sha


def test_checker_hash_unchanged_and_mock_zero_amm_import():
    # All 11 CHECKER_FILES remain byte-identical to T22 / T12
    assert certify.checker_hash() == "1eec0718a004752a"

    # Loading app.outcomes.screening_rules() in a clean subprocess never imports `amm`
    code_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(code_root)
    p = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys; from app import outcomes; "
            "r = outcomes.screening_rules().project_screening_record({'passed': True, 'complete': True, 'verdict': 'screen passed', 'watertight': {'cell': True, 'tiled': True}}); "
            "assert r['passed'] is False and r['complete'] is False and r['watertight']['status'] == 'pass'; "
            "assert 'amm' not in sys.modules, list(k for k in sys.modules if k.startswith('amm')); "
            "print('OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert p.stdout.strip() == "OK"
