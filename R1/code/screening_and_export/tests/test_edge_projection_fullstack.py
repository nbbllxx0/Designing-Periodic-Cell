"""Full-stack verification of the central edge-status projection and feature-resolution prerequisite (T05).

Covers:
  Fixtures:
    1. Historical thin-bar one-sided #1 (ho_cb_c0.6191_w0.0657_nu0.3_A.json, stored [null, 0.60689...])
    2. Historical thin-bar one-sided #2 (ho_cb_c0.639_w0.0667_nu0.3_A.json, stored [0.11423..., null])
    3. Resolved control (ho_cb_c0.6875_w0.2229_nu0.3_A.json, stored [0.34869..., 0.68306...])
       + resolved-feature partial control (ho_cb_c0.5515_w0.2001_nu0.3_A.json)
    4. Missing convergence data (count failures and solver error)
    5. Legacy feature-failed record carrying numeric guarded values without a stored `feature` field
       (v6/case2/session_316L cube_bars w=0.06, stored [0.10009..., 0.57709...])
       + TPMS Schwarz P M11_2effc48ef52bbe43
    6. Refutations: fit-based gap/static refutations require feature resolution;
       independent geometry (`empty geometry`, `invalid_geometry`) and bound (`V1`, `W1`) refutations stand.

  Surfaces:
    - Python API (live certify.bloch_block / certify.certify AND stored certify.rescore_certificate)
    - Tool Contract (amm.tools.Session certify + export)
    - CLI (amm.cli certify + export)
    - MCP (amm.mcp_server tool calls)
    - HTTP REST endpoints (/api/details, /api/session, /api/session/record/{seq}, /api/jobs, /api/jobs/{id})
    - SSE event stream (/api/events: record & job events)
    - Export archives (/api/export preview zip AND /api/export-zip/{name} live export zip)
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import socket
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

import pytest

REPO_RESULTS = Path(r"C:\AI\AgenticMetamaterials\results")
os.environ.setdefault("AMM_RESULTS_DIR", str(REPO_RESULTS))
os.environ.setdefault("AMM_DATA_DIR", str(REPO_RESULTS / "atlas"))

from amm import bounds, certify, cli, edge_projection, mcp_server, tools  # noqa: E402
from app import backend as bk, outcomes as app_outcomes, server as srv  # noqa: E402

FIX_THIN_UPPER = REPO_RESULTS / "verification/v21_heldout/certs/ho_cb_c0.6191_w0.0657_nu0.3_A.json"
FIX_THIN_LOWER = REPO_RESULTS / "verification/v21_heldout/certs/ho_cb_c0.639_w0.0667_nu0.3_A.json"
FIX_RESOLVED = REPO_RESULTS / "verification/v21_heldout/certs/ho_cb_c0.6875_w0.2229_nu0.3_A.json"
FIX_PARTIAL_OK = REPO_RESULTS / "verification/v21_heldout/certs/ho_cb_c0.5515_w0.2001_nu0.3_A.json"
FIX_LEGACY_316L = REPO_RESULTS / "verification/v6/case2/session_316L/certificates/f1d00ed043a926f1_0dc7c12bea6f73f4.json"
FIX_LEGACY_316L_EXPORT = REPO_RESULTS / "verification/v6/case2/session_316L/exports/cube_bars_f1d00ed0_0dc7c1"
FIX_LEGACY_316L_LOG = REPO_RESULTS / "verification/v6/case2/session_316L/session.jsonl"
FIX_M11 = REPO_RESULTS / "verification/v14/bench/certs/M11_2effc48ef52bbe43.json"
FIX_M11_V3_RAW = REPO_RESULTS / "verification/v3/certs/M11_2effc48ef52bbe43.json"
FIX_INVERTED_G09 = REPO_RESULTS / "verification/v14/bench/certs/G09_4a217ffea6134da2.json"
FIX_DOLFINX_BLOCH_ONLY = REPO_RESULTS / "verification/dolfinx/amm/tpms_schwarzp_d0.25_nu0.3_bloch.json"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _missing_conv_cert(thin: bool = False) -> dict:
    base = _load(FIX_THIN_UPPER if thin else FIX_RESOLVED)
    bl = base["blocks"]["bloch"]
    bl.pop("convergence", None)
    bl["passed"] = False
    bl["resolutions"]["20"]["passed"] = False
    bl["resolutions"]["20"]["n_failures"] = 4
    bl["resolutions"]["30"]["passed"] = False
    bl["resolutions"]["30"]["n_failures"] = 3
    bl["verdict"] = dict(
        verdict="undetermined",
        evidence="against",
        reason="modes inside the claimed interval at every resolution (likely false, not provable)",
    )
    base["passed"] = False
    base["verdict"] = "undetermined"
    return base


def _fit_refuted_cert(thin: bool) -> dict:
    """Synthetic certificate where gap_verdict produces a fit-based refutation (claim outside fitted edges)."""
    base = _load(FIX_THIN_UPPER if thin else FIX_RESOLVED)
    bl = base["blocks"]["bloch"]
    # Make both edges cleanly convergent around [0.20, 0.50], then claim [0.25, 0.75] (upper edge < f_hi)
    bl["claim"] = dict(below_band=6, f_lo=0.25, f_hi=0.75)
    base["targets"]["gap"] = dict(f_lo=0.25, f_hi=0.75)
    bl["convergence"] = dict(
        edges={"20": [0.22, 0.54], "30": [0.21, 0.52], "40": [0.205, 0.51]},
        phase_edges=[[0.21, 0.52], [0.2102, 0.5202], [0.2098, 0.5198]],
        safety=2.0,
    )
    bl["resolutions"]["20"]["passed"] = True
    bl["resolutions"]["20"]["n_failures"] = 0
    bl["resolutions"]["30"]["passed"] = True
    bl["resolutions"]["30"]["n_failures"] = 0
    return base


# ----------------------------------------------------------------------------------------------------------------
# 1. Core Python API: live certification path + stored-report rescoring + refutation distinction
# ----------------------------------------------------------------------------------------------------------------
def test_rescore_and_live_projection_on_all_fixtures():
    hashes_before = {p: _sha256(p) for p in (FIX_THIN_UPPER, FIX_THIN_LOWER, FIX_RESOLVED, FIX_PARTIAL_OK, FIX_LEGACY_316L, FIX_M11)}

    # (a) Thin-bar one-sided #1 (historical [null, 0.60689...])
    c1_raw = _load(FIX_THIN_UPPER)
    c1 = certify.rescore_certificate(c1_raw)
    bl1 = c1["blocks"]["bloch"]
    assert bl1["safe_interval"] == [None, None]
    assert bl1["convergence"]["safe_interval"] == [None, None]
    assert bl1["margins"] is None
    assert bl1["edge_status"] == "unresolved"
    assert "load-path feature" in bl1["edge_reason"]
    assert bl1["verdict"]["verdict"] == "undetermined"
    assert "load-path feature" in bl1["verdict"]["reason"]
    # Raw diagnostic frequencies untouched
    assert bl1["convergence"]["edges"][40] == c1_raw["blocks"]["bloch"]["convergence"]["edges"]["40"]
    assert "0.6068" not in json.dumps(dict(si=bl1["safe_interval"], v=bl1["verdict"], r=bl1["edge_reason"]))

    # (b) Thin-bar one-sided #2 (historical [0.11423..., null])
    c2_raw = _load(FIX_THIN_LOWER)
    c2 = certify.rescore_certificate(c2_raw)
    bl2 = c2["blocks"]["bloch"]
    assert bl2["safe_interval"] == [None, None]
    assert bl2["convergence"]["safe_interval"] == [None, None]
    assert bl2["margins"] is None
    assert bl2["edge_status"] == "unresolved"
    assert "load-path feature" in bl2["edge_reason"]
    assert bl2["verdict"]["verdict"] == "undetermined"
    assert bl2["convergence"]["edges"][40] == c2_raw["blocks"]["bloch"]["convergence"]["edges"]["40"]

    # (c) Resolved control keeps legitimate interval and positive margins
    cr_raw = _load(FIX_RESOLVED)
    cr = certify.rescore_certificate(cr_raw)
    blr = cr["blocks"]["bloch"]
    assert cr["verdict"] == "certified" and cr["passed"] is True
    assert blr["edge_status"] == "resolved" and blr["edge_reason"] is None
    assert blr["safe_interval"][0] == pytest.approx(0.34868834051520625, rel=1e-9)
    assert blr["safe_interval"][1] == pytest.approx(0.6830589896687653, rel=1e-9)
    assert blr["margins"]["lower"] > 0 and blr["margins"]["upper"] > 0

    # (d) Resolved-feature partial control keeps its single valid edge as "partial" with margins=None
    cp = certify.rescore_certificate(_load(FIX_PARTIAL_OK))
    blp = cp["blocks"]["bloch"]
    assert blp["feature"]["passed"] is True
    assert blp["edge_status"] == "partial"
    assert blp["safe_interval"][0] == pytest.approx(0.3484468831102287, rel=1e-9)
    assert blp["safe_interval"][1] is None
    assert blp["margins"] is None
    assert blp["edge_reason"]

    # (e) Missing convergence data (both thick and thin)
    for is_thin in (False, True):
        cm = certify.rescore_certificate(_missing_conv_cert(thin=is_thin))
        blm = cm["blocks"]["bloch"]
        assert blm["safe_interval"] == [None, None]
        assert blm["margins"] is None
        assert blm["edge_status"] == "unresolved"
        assert blm["edge_reason"]
        if is_thin:
            assert "load-path feature" in blm["edge_reason"]

    # (f) Legacy feature-failed record carrying numeric guarded values (v6 316L w=0.06, stored feature=None)
    cl_raw = _load(FIX_LEGACY_316L)
    assert cl_raw["verdict"] == "certified" and cl_raw["blocks"]["bloch"].get("feature") is None
    cl = certify.rescore_certificate(cl_raw)
    bll = cl["blocks"]["bloch"]
    assert cl["verdict"] == "undetermined" and cl["passed"] is False and cl["robust"] is False
    assert bll["feature"]["passed"] is False and bll["feature"]["voxels"] == pytest.approx(2.4, abs=1e-9)
    assert bll["safe_interval"] == [None, None]
    assert bll["convergence"]["safe_interval"] == [None, None]
    assert bll["margins"] is None
    assert bll["edge_status"] == "unresolved"
    assert "load-path feature" in bll["edge_reason"]
    # Raw diagnostic edges still untouched
    assert bll["convergence"]["edges"][40] == cl_raw["blocks"]["bloch"]["convergence"]["edges"]["40"]

    # (g) Schwarz P M11_2effc48ef52bbe43 uses corrected bottleneck 0.05661a and suppresses safe_interval
    cm11 = certify.rescore_certificate(_load(FIX_M11))
    blm11 = cm11["blocks"]["bloch"]
    assert blm11["feature"]["size"] == pytest.approx(0.05661102540027595, abs=1e-12)
    assert blm11["feature"]["passed"] is False
    assert blm11["safe_interval"] == [None, None]
    assert blm11["convergence"]["safe_interval"] == [None, None]
    assert blm11["margins"] is None
    assert blm11["edge_status"] == "unresolved"

    # (h) Live bloch_block path uses the exact same central projection
    spec_thin = c1_raw["spec"]
    with mock.patch.object(certify, "_bloch_block", return_value=copy.deepcopy(c1_raw["blocks"]["bloch"])):
        live_bl = certify.bloch_block(spec_thin, c1_raw["targets"]["gap"])
    assert live_bl["safe_interval"] == [None, None]
    assert live_bl["convergence"]["safe_interval"] == [None, None]
    assert live_bl["margins"] is None
    assert live_bl["edge_status"] == "unresolved"
    assert "load-path feature" in live_bl["edge_reason"]

    # Historical files on disk remained strictly untouched
    for p, h0 in hashes_before.items():
        assert _sha256(p) == h0


def test_feature_resolution_prerequisite_for_fit_refutations_preserving_independent_refutations():
    # Fit-based gap refutation on a feature-failed thin bar -> downgraded to undetermined!
    thin_ref = certify.rescore_certificate(_fit_refuted_cert(thin=True))
    assert thin_ref["verdict"] == "undetermined"
    assert thin_ref["blocks"]["bloch"]["verdict"]["verdict"] == "undetermined"
    assert thin_ref["blocks"]["bloch"]["verdict"].get("suppressed_fit_refutation") is True
    assert thin_ref["blocks"]["bloch"]["safe_interval"] == [None, None]
    assert thin_ref["blocks"]["bloch"]["edge_status"] == "unresolved"

    # Fit-based gap refutation on a feature-resolved cell -> preserved as refuted!
    thick_ref = certify.rescore_certificate(_fit_refuted_cert(thin=False))
    assert thick_ref["verdict"] == "refuted"
    assert thick_ref["blocks"]["bloch"]["verdict"]["verdict"] == "refuted"
    assert thick_ref["blocks"]["bloch"]["edge_status"] == "resolved"

    # Independent geometry refutation (empty geometry in Bloch) on thin spec -> preserved as refuted!
    thin_spec = dict(family="resonator", kind="cube_bars", params=dict(c=0.6191, w=0.0657))
    empty_bl = dict(passed=False, reason="empty geometry", verdict=dict(verdict="refuted", reason="empty geometry"))
    with mock.patch.object(certify, "_bloch_block", return_value=empty_bl):
        bl_empty = certify.bloch_block(thin_spec, dict(f_lo=0.2, f_hi=0.5))
    assert bl_empty["verdict"]["verdict"] == "refuted"
    assert bl_empty["safe_interval"] == [None, None]
    assert bl_empty["edge_status"] == "unresolved"

    # Independent geometry refutation (invalid_geometry in static) -> preserved as refuted!
    st_geom = dict(
        passed=False, used=[32, 48, 64],
        verdict=dict(verdict="refuted", targets={"E100_min": "refuted"}, reason="invalid_geometry"),
    )
    st_res = certify.rescore_static(st_geom, dict(family="resonator", kind="cube_bars", params=dict(c=0.4, w=0.02)))
    assert st_res["verdict"]["verdict"] == "refuted"

    # Independent bound refutation (Voigt V1 + gap W1) -> completely unaffected!
    b = bounds.check({"density_max": 0.16, "E100_min": 0.2}, nu_s=0.3)
    assert b["verdict"] == "PROVEN_INFEASIBLE" and b["violated"][0]["bound"] == "V1"
    s = tools.Session(None)
    assert s.call("set_material", {"name": "316L"})["ok"]
    w1 = s.call("set_target", {"gap": {"f_lo": 0.0, "f_hi": 0.2, "unit": "f*"}})
    assert not w1["ok"] and any(e["kind"] == "bound_violation" for e in s.evidence)


# ----------------------------------------------------------------------------------------------------------------
# 2. Python Tool API, CLI, and MCP server
# ----------------------------------------------------------------------------------------------------------------
def _mock_certify_return(fixture_path: Path):
    raw = _load(fixture_path)
    return certify.rescore_certificate(raw)


def test_python_session_cli_and_mcp_zero_leak_and_resolved_control(tmp_path, capsys):
    # --- Thin-bar one-sided #1 via Session + Export ---
    thin_cert = _mock_certify_return(FIX_THIN_UPPER)
    s_dir = tmp_path / "sess_thin"
    s = tools.Session(s_dir, profile="C")
    assert s.call("set_material", {"name": "316L"})["ok"]
    assert s.call("set_constraints", {"cell_size": 10.0, "cell_size_unit": "mm"})["ok"]
    g = thin_cert["targets"]["gap"]
    assert s.call("set_target", {"gap": {"f_lo": g["f_lo"], "f_hi": g["f_hi"], "unit": "f*"}})["ok"]
    design = dict(kind=thin_cert["spec"]["kind"], params=thin_cert["spec"]["params"])
    with mock.patch.object(certify, "certify", return_value=copy.deepcopy(thin_cert)):
        r = s.call("certify", {"design": design})
    assert r["ok"]
    gap_res = r["result"]["gap"]
    assert gap_res["safe_interval"] == [None, None]
    assert gap_res["margins"] is None
    assert gap_res["edge_status"] == "unresolved"
    assert "load-path feature" in gap_res["edge_reason"]
    assert "0.6068" not in json.dumps(r["result"])

    # Export report.json via Session.call("export")
    ex = s.call("export", {"design": design, "tiles": 1, "resolution": 24, "tile_resolution": 16})
    assert ex["ok"], ex
    rep = json.loads((s_dir / ex["result"]["files"]["report"]["path"]).read_text(encoding="utf-8"))
    assert rep["certificate"]["gap"]["safe_interval"] == [None, None]
    assert rep["certificate"]["gap"]["margins"] is None
    assert rep["certificate"]["gap"]["edge_status"] == "unresolved"
    assert "load-path feature" in rep["certificate"]["gap"]["edge_reason"]
    assert "0.6068" not in json.dumps(rep)

    # --- CLI (amm.cli) ---
    cli_dir = tmp_path / "cli_thin"
    with mock.patch.object(certify, "certify", return_value=copy.deepcopy(thin_cert)):
        code = cli.main([
            "certify",
            "--session", str(cli_dir),
            "--material", "316L",
            "--cell-size", "10",
            "--target", json.dumps({"gap": {"f_lo": g["f_lo"], "f_hi": g["f_hi"], "unit": "f*"}}),
            "--design", json.dumps(design),
            "--export", "--tiles", "1", "--resolution", "24", "--tile-resolution", "16",
        ])
    cli_out = json.loads(capsys.readouterr().out)
    assert code == 0 and cli_out["ok"]
    cert_call = next(c for c in cli_out["calls"] if c["tool"] == "certify")
    assert cert_call["result"]["gap"]["safe_interval"] == [None, None]
    assert cert_call["result"]["gap"]["edge_status"] == "unresolved"
    assert cert_call["result"]["gap"]["margins"] is None
    assert "0.6068" not in json.dumps(cli_out)

    # --- MCP server (amm.mcp_server) ---
    mcp_dir = tmp_path / "mcp_thin"
    ms = tools.Session(mcp_dir, profile="C")
    srv_mcp = mcp_server.build_server(ms)
    tm = srv_mcp._tool_manager

    def mcp_call(tool_name: str, args: dict) -> dict:
        fn = tm.get_tool(tool_name).fn
        return json.loads(fn(__raw__=args))

    mcp_call("set_material", {"name": "316L"})
    mcp_call("set_constraints", {"cell_size": 10.0, "cell_size_unit": "mm"})
    mcp_call("set_target", {"gap": {"f_lo": g["f_lo"], "f_hi": g["f_hi"], "unit": "f*"}})
    with mock.patch.object(certify, "certify", return_value=copy.deepcopy(thin_cert)):
        mcp_cert = mcp_call("certify", {"design": design})
    assert mcp_cert["gap"]["safe_interval"] == [None, None]
    assert mcp_cert["gap"]["edge_status"] == "unresolved"
    assert mcp_cert["gap"]["margins"] is None
    assert "load-path feature" in mcp_cert["gap"]["edge_reason"]
    assert "0.6068" not in json.dumps(mcp_cert)

    # --- Resolved control via Session + CLI + MCP keeps legitimate interval ---
    res_cert = _mock_certify_return(FIX_RESOLVED)
    gr = res_cert["targets"]["gap"]
    r_design = dict(kind=res_cert["spec"]["kind"], params=res_cert["spec"]["params"])
    rs = tools.Session(tmp_path / "sess_resolved", profile="C")
    rs.call("set_material", {"name": "316L"})
    rs.call("set_target", {"gap": {"f_lo": gr["f_lo"], "f_hi": gr["f_hi"], "unit": "f*"}})
    with mock.patch.object(certify, "certify", return_value=copy.deepcopy(res_cert)):
        rr = rs.call("certify", {"design": r_design})
    assert rr["ok"] and rr["result"]["verdict"] == "certified"
    assert rr["result"]["gap"]["edge_status"] == "resolved"
    assert rr["result"]["gap"]["safe_interval"][0] == pytest.approx(0.34868834051520625, rel=1e-9)
    assert rr["result"]["gap"]["safe_interval"][1] == pytest.approx(0.6830589896687653, rel=1e-9)
    assert rr["result"]["gap"]["margins"]["lower"] > 0 and rr["result"]["gap"]["margins"]["upper"] > 0


# ----------------------------------------------------------------------------------------------------------------
# 3. HTTP REST endpoints, record endpoint, SSE event stream, and export archives (incl. legacy feature-failed!)
# ----------------------------------------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def _http_get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read())


def _http_post(base: str, path: str, body: dict | None = None):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body or {}).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read())


def _install_legacy_fixture_in_backend(be: bk.MockBackend, cert_dict: dict, label: str):
    """Load a raw (unprojected!) historical/legacy certificate into the mock backend's session and index."""
    spec = cert_dict["spec"]
    design = dict(kind=spec["kind"], params=spec["params"])
    targets = cert_dict["targets"]
    be.new_session("C")
    be.call("set_material", dict(name="316L"))
    be.call("set_constraints", dict(cell_size=10.0, cell_size_unit="mm"))
    tgt_args = {}
    for k, v in targets.items():
        if k == "gap":
            tgt_args["gap"] = dict(f_lo=v["f_lo"], f_hi=v["f_hi"], unit="f*")
        elif k in ("E100_min", "E100_max", "G_min", "bulk_min"):
            tgt_args[k] = dict(value=v, unit="E_s")
        else:
            tgt_args[k] = v
    be.call("set_target", tgt_args)
    norm, _ = be.session.normalized()
    ck = be.session.cert_key(spec, norm)
    cdir = be.session.root / "certificates"
    cdir.mkdir(parents=True, exist_ok=True)
    # Write the UNMODIFIED legacy/historical certificate to disk to simulate a stored legacy record
    (cdir / f"{cert_dict.get('spec_hash', label)}_{ck}.json").write_text(json.dumps(cert_dict), encoding="utf-8")

    # Also register an UNPROJECTED legacy certify tool record in MockBackend.index
    st = cert_dict["blocks"]["static"]
    bl = cert_dict["blocks"].get("bloch") or {}
    conv_st = (st.get("convergence") or {}).get("quantities") or {}
    raw_si = (bl.get("convergence") or {}).get("safe_interval")
    legacy_result = dict(
        design=design,
        verdict=cert_dict["verdict"],
        robust=cert_dict.get("robust", False),
        static=dict(
            verdict=st["verdict"],
            rung=st.get("used"),
            bounds={q: dict(lower=v["lower"], upper=v["upper"]) for q, v in conv_st.items()},
            checks_failed=st.get("checks_failed"),
        ),
        gap=dict(
            verdict=bl.get("verdict"),
            safe_interval=raw_si,
            claim=[norm["gap"]["f_lo"], norm["gap"]["f_hi"]],
        ),
        targets=norm,
        spec_hash=cert_dict.get("spec_hash", label),
    )
    key = be.session.lookup_key("certify", {"design": design})
    be.index[key] = dict(
        session=f"fixture/{label}",
        record=dict(seq=99, ok=True, tool="certify", args={"design": design}, result=legacy_result, dt_s=0.1),
    )
    return design, ck


@pytest.fixture(scope="module")
def http_server(tmp_path_factory):
    import uvicorn

    be = srv.build_backend("mock", tmp_path_factory.mktemp("t05_gui"))
    port = _free_port()
    cfg = uvicorn.Config(srv.create_app(be), host="127.0.0.1", port=port, log_level="error")
    us = uvicorn.Server(cfg)
    th = threading.Thread(target=us.run, daemon=True)
    th.start()
    for _ in range(100):
        if us.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", be
    us.should_exit = True
    th.join(5)


@pytest.mark.parametrize("name,cert_fn,forbidden_substr", [
    ("thin_upper_0607", lambda: _load(FIX_THIN_UPPER), "0.6068"),
    ("thin_lower_0114", lambda: _load(FIX_THIN_LOWER), "0.1142"),
    ("legacy_316L_numeric", lambda: _load(FIX_LEGACY_316L), "0.5770"),
    ("missing_conv_thin", lambda: _missing_conv_cert(thin=True), None),
    ("missing_conv_thick", lambda: _missing_conv_cert(thin=False), None),
])
def test_http_endpoints_sse_and_export_archive_suppress_unresolved_edges(http_server, name, cert_fn, forbidden_substr):
    base, be = http_server
    raw_cert = cert_fn()
    design, _ = _install_legacy_fixture_in_backend(be, raw_cert, name)

    # Listen on SSE /api/events while triggering the legacy certify call!
    sse_events = []

    def listen():
        with urllib.request.urlopen(base + "/api/events", timeout=20) as resp:
            for line in resp:
                s = line.decode("utf-8").strip()
                if s.startswith("data: "):
                    ev = json.loads(s[6:])
                    sse_events.append(ev)
                    if ev.get("type") == "job" and ev["job"].get("tool") == "certify" and ev["job"].get("status") == "done":
                        return

    th = threading.Thread(target=listen, daemon=True)
    th.start()
    time.sleep(0.3)

    status, call_out = _http_post(base, "/api/tools/certify", {"args": {"design": design}, "wait": True})
    assert status == 200
    th.join(15)

    # 1. Job response & /api/jobs & /api/jobs/{id}
    job = call_out["job"]
    assert job["status"] == "done" and job["output"]["ok"]
    job_gap = job["output"]["result"]["gap"]
    assert job_gap["safe_interval"] == [None, None]
    assert job_gap["margins"] is None
    assert job_gap["edge_status"] == "unresolved"
    assert job_gap["edge_reason"]
    j_single = _http_get(base, f"/api/jobs/{job['id']}")
    assert j_single["output"]["result"]["gap"]["safe_interval"] == [None, None]
    assert j_single["output"]["result"]["gap"]["edge_status"] == "unresolved"

    # 2. SSE event stream (both "record" and "job" events)
    job_evs = [e for e in sse_events if e.get("type") == "job" and e["job"].get("status") == "done"]
    assert job_evs, sse_events
    assert job_evs[-1]["job"]["output"]["result"]["gap"]["safe_interval"] == [None, None]
    assert job_evs[-1]["job"]["output"]["result"]["gap"]["edge_status"] == "unresolved"
    rec_evs = [e for e in sse_events if e.get("type") == "record" and e["record"].get("tool") == "certify"]
    for re_ev in rec_evs:
        res = re_ev["record"].get("result") or {}
        if not res.get("_truncated"):
            assert res["gap"]["safe_interval"] == [None, None]
            assert res["gap"]["edge_status"] == "unresolved"

    # 3. GET /api/session/record/{seq}
    cert_seq = job["output"]["seq"]
    rec_ep = _http_get(base, f"/api/session/record/{cert_seq}")
    assert rec_ep["result"]["gap"]["safe_interval"] == [None, None]
    assert rec_ep["result"]["gap"]["margins"] is None
    assert rec_ep["result"]["gap"]["edge_status"] == "unresolved"
    if forbidden_substr:
        assert forbidden_substr not in json.dumps(rec_ep)

    # 4. GET /api/session (evidence cards + log)
    sess = _http_get(base, "/api/session")
    und_card = next(c for c in sess["evidence"]["cards"] if c["id"] == "undetermined")
    assert und_card["n_records"] >= 1
    card_txt = json.dumps(und_card)
    assert "unresolved" in card_txt
    if forbidden_substr:
        assert forbidden_substr not in card_txt
    # Legacy 316L must NOT remain in certified card!
    cert_card = next(c for c in sess["evidence"]["cards"] if c["id"] == "certified")
    assert cert_card["n_records"] == 0

    # 5. POST /api/details
    st_det, det = _http_post(base, "/api/details", {"design": design})
    assert st_det == 200
    bl_det = det["certificate"]["bloch"]
    assert bl_det["safe_interval"] == [None, None]
    assert bl_det["margins"] is None
    assert bl_det["edge_status"] == "unresolved"
    assert bl_det["edge_reason"]
    if raw_cert["blocks"]["bloch"].get("convergence"):
        # Raw diagnostic edges still available in diagnostics!
        assert bl_det["diagnostics"]["edges"] is not None
        assert bl_det["lower_edge"] is None and bl_det["upper_edge"] is None
    if forbidden_substr:
        # Must not appear in guarded fields (safe_interval, margins, verdict, edge_reason)
        guarded_blob = json.dumps(dict(
            si=bl_det["safe_interval"], m=bl_det["margins"], v=bl_det["verdict"], r=bl_det["edge_reason"]
        ))
        assert forbidden_substr not in guarded_blob

    # 6. Export archive (POST /api/export -> zip)
    st_ex, ex = _http_post(base, "/api/export", {"design": design, "tiles": 1, "n": 16})
    assert st_ex == 200
    with urllib.request.urlopen(base + ex["url"], timeout=30) as zr:
        zf = zipfile.ZipFile(io.BytesIO(zr.read()))
    rep = json.loads(zf.read("report.json"))
    assert rep["certificate"]["bloch"]["safe_interval"] == [None, None]
    assert rep["certificate"]["bloch"]["margins"] is None
    assert rep["certificate"]["bloch"]["edge_status"] == "unresolved"
    # Exported certificate_<key>.json inside archive is projected too
    cert_files = [fn for fn in zf.namelist() if fn.startswith("certificate_")]
    assert len(cert_files) == 1
    zcert = json.loads(zf.read(cert_files[0]))
    assert zcert["blocks"]["bloch"]["safe_interval"] == [None, None]
    assert zcert["blocks"]["bloch"]["edge_status"] == "unresolved"
    if zcert["blocks"]["bloch"].get("convergence"):
        assert zcert["blocks"]["bloch"]["convergence"]["safe_interval"] == [None, None]
    # Exported session.jsonl inside archive is projected too
    zlog = [json.loads(ln) for ln in zf.read("session.jsonl").decode("utf-8").splitlines() if ln.strip()]
    zcert_calls = [r for r in zlog if r.get("tool") == "certify" and r.get("ok")]
    assert zcert_calls and zcert_calls[-1]["result"]["gap"]["safe_interval"] == [None, None]
    assert zcert_calls[-1]["result"]["gap"]["edge_status"] == "unresolved"


def test_http_resolved_control_keeps_legitimate_interval_and_margins(http_server):
    base, be = http_server
    raw_cert = _load(FIX_RESOLVED)
    design, _ = _install_legacy_fixture_in_backend(be, raw_cert, "resolved_ctrl")
    st, call_out = _http_post(base, "/api/tools/certify", {"args": {"design": design}, "wait": True})
    assert st == 200 and call_out["job"]["output"]["ok"]
    gap = call_out["job"]["output"]["result"]["gap"]
    assert gap["edge_status"] == "resolved" and gap["edge_reason"] is None
    assert gap["safe_interval"][0] == pytest.approx(0.34868834051520625, rel=1e-9)
    assert gap["safe_interval"][1] == pytest.approx(0.6830589896687653, rel=1e-9)
    assert gap["margins"]["lower"] > 0 and gap["margins"]["upper"] > 0

    st_det, det = _http_post(base, "/api/details", {"design": design})
    assert st_det == 200 and det["certificate"]["verdict"] == "certified"
    bl = det["certificate"]["bloch"]
    assert bl["edge_status"] == "resolved"
    assert bl["safe_interval"][0] == pytest.approx(0.34868834051520625, rel=1e-9)
    assert bl["safe_interval"][1] == pytest.approx(0.6830589896687653, rel=1e-9)
    assert bl["margins"]["lower"] > 0 and bl["margins"]["upper"] > 0


def test_live_export_zip_projects_records(tmp_path):
    """Verify Backend.export_zip bundles projected report.json and session.jsonl with zero leaks."""
    thin_cert = _mock_certify_return(FIX_THIN_UPPER)
    s_dir = tmp_path / "live_sess"
    s = tools.Session(s_dir, profile="C")
    s.call("set_material", {"name": "316L"})
    s.call("set_constraints", {"cell_size": 10.0, "cell_size_unit": "mm"})
    g = thin_cert["targets"]["gap"]
    s.call("set_target", {"gap": {"f_lo": g["f_lo"], "f_hi": g["f_hi"], "unit": "f*"}})
    design = dict(kind=thin_cert["spec"]["kind"], params=thin_cert["spec"]["params"])
    with mock.patch.object(certify, "certify", return_value=copy.deepcopy(thin_cert)):
        s.call("certify", {"design": design})
    ex = s.call("export", {"design": design, "tiles": 1, "resolution": 24, "tile_resolution": 16})
    assert ex["ok"]
    export_name = ex["result"]["name"]

    # Wrap in Backend.export_zip
    be = bk.Backend(tmp_path)
    from app.live import _LiveAdapter
    be.session = _LiveAdapter(s)
    zbytes, zname = be.export_zip(export_name)
    assert zname == f"{export_name}.zip"
    zf = zipfile.ZipFile(io.BytesIO(zbytes))
    rep = json.loads(zf.read(f"{export_name}/report.json"))
    assert rep["certificate"]["gap"]["safe_interval"] == [None, None]
    assert rep["certificate"]["gap"]["edge_status"] == "unresolved"
    assert rep["certificate"]["gap"]["margins"] is None
    zlog = [json.loads(ln) for ln in zf.read(f"{export_name}/session.jsonl").decode("utf-8").splitlines() if ln.strip()]
    zcert = [r for r in zlog if r.get("tool") == "certify" and r.get("ok")][-1]
    assert zcert["result"]["gap"]["safe_interval"] == [None, None]
    assert zcert["result"]["gap"]["edge_status"] == "unresolved"


# ============================================================================================================
# 7. Regression tests for historical TPMS views, legacy export downloads, recorded-session release,
#    inverted guarded intervals, and Bloch-only certificates
# ============================================================================================================
def test_raw_historical_schwarz_p_M11_view_and_http_details_without_rescore(http_server):
    """Raw historical Schwarz P M11 (no stored `feature` metadata, legacy safe_interval [0.33443, 0.89385])
    must be projected to [None, None], unresolved, undetermined in certificate_view AND /api/details directly."""
    raw_m11 = _load(FIX_M11_V3_RAW)
    assert "feature" not in raw_m11["blocks"]["bloch"]
    assert "feature" not in raw_m11["blocks"]["static"]

    # Direct certificate_view on RAW historical dict (no prior rescore_certificate!)
    v = app_outcomes.certificate_view(dict(key="m11", path="v3/M11.json", certificate=raw_m11))
    assert v["verdict"] == "undetermined"
    assert v["robust"] is False
    bl = v["bloch"]
    assert bl["safe_interval"] == [None, None]
    assert bl["margins"] is None
    assert bl["edge_status"] == "unresolved"
    assert "load-path feature" in (bl["edge_reason"] or "")
    assert bl["feature"]["passed"] is False
    assert bl["feature"]["size"] == pytest.approx(0.0566111328125, abs=1e-4)
    assert bl["feature"]["voxels"] == pytest.approx(2.264445, abs=1e-2)
    assert bl["lower_edge"] is None and bl["upper_edge"] is None
    assert bl["verdict"]["verdict"] == "undetermined"
    # Raw diagnostic edges remain intact
    assert bl["edges"] is not None and len(bl["edges"]) == 3
    # Ensure historical numeric guarded values do not leak into public guarded fields
    for bad in ("0.33443", "0.89385"):
        assert bad not in json.dumps(dict(si=bl["safe_interval"], margins=bl["margins"], reason=bl["edge_reason"]))

    # Also verify over HTTP /api/details in mock mode
    base, be = http_server
    be.new_session("C")
    be.call("set_material", dict(name="PA12"))
    be.call("set_constraints", dict(cell_size=10.0, cell_size_unit="mm"))
    tgts = raw_m11["targets"]
    be.call("set_target", dict(
        density_max=tgts["density_max"],
        E100_min=dict(value=tgts["E100_min"], unit="E_s"),
        gap=dict(f_lo=tgts["gap"]["f_lo"], f_hi=tgts["gap"]["f_hi"], unit="f*"),
    ))
    norm, _ = be.session.normalized()
    ck = be.session.cert_key(raw_m11["spec"], norm)
    cdir = be.session.root / "certificates"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / f"{raw_m11['spec_hash']}_{ck}.json").write_text(json.dumps(raw_m11), encoding="utf-8")

    design = dict(kind=raw_m11["spec"]["kind"], params=raw_m11["spec"]["params"])
    st, det = _http_post(base, "/api/details", {"design": design})
    assert st == 200
    assert det["certificate"]["verdict"] == "undetermined"
    dbl = det["certificate"]["bloch"]
    assert dbl["safe_interval"] == [None, None]
    assert dbl["margins"] is None
    assert dbl["edge_status"] == "unresolved"
    assert dbl["feature"]["passed"] is False


def test_legacy_316L_export_downloads_and_zip_project_report_in_memory(http_server):
    """Operational export downloads (/api/session-files/.../report.json AND /api/export-zip/...)
    must project legacy pre-rule report.json on the fly without touching the file on disk."""
    import shutil

    base, be = http_server
    be.new_session("C")
    be.call("set_material", dict(name="316L"))
    be.call("set_constraints", dict(cell_size=10.0, cell_size_unit="mm"))
    be.call("set_target", dict(gap=dict(f_lo=35000.0, f_hi=42000.0, unit="Hz")))

    export_name = FIX_LEGACY_316L_EXPORT.name
    dst_exp = be.session.root / "exports" / export_name
    dst_exp.mkdir(parents=True, exist_ok=True)
    # Copy legacy report.json (keep it verbatim on disk!) and a small dummy STL
    dst_report = dst_exp / "report.json"
    shutil.copyfile(FIX_LEGACY_316L_EXPORT / "report.json", dst_report)
    (dst_exp / "cell.stl").write_bytes(b"solid dummy\nendsolid dummy\n")
    shutil.copyfile(FIX_LEGACY_316L_LOG, be.session.root / "session.jsonl")
    orig_report_hash = _sha256(dst_report)

    # 1. Individual download: GET /api/session-files/exports/<name>/report.json
    with urllib.request.urlopen(base + f"/api/session-files/exports/{export_name}/report.json", timeout=15) as r:
        assert r.status == 200
        raw_txt = r.read().decode("utf-8")
    rep_dl = json.loads(raw_txt)
    assert rep_dl["certificate"]["verdict"] == "undetermined"
    assert rep_dl["certificate"]["robust"] is False
    assert rep_dl["certificate"]["gap"]["safe_interval"] == [None, None]
    assert rep_dl["certificate"]["gap"]["margins"] is None
    assert rep_dl["certificate"]["gap"]["edge_status"] == "unresolved"
    assert "load-path feature" in (rep_dl["certificate"]["gap"]["edge_reason"] or "")
    assert rep_dl["certificate"]["gap"]["verdict"]["verdict"] == "undetermined"
    assert rep_dl["outcome"]["outcome"] == "numerically_undetermined"
    assert rep_dl["submission"]["certificate"]["verdict"] == "undetermined"
    assert rep_dl["submission"]["outcome"] == "numerically_undetermined"
    assert "0.100085" not in raw_txt and "0.577094" not in raw_txt

    # 2. ZIP download: GET /api/export-zip/<name>
    with urllib.request.urlopen(base + f"/api/export-zip/{export_name}", timeout=15) as r:
        assert r.status == 200
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    rep_zip_txt = zf.read(f"{export_name}/report.json").decode("utf-8")
    rep_zip = json.loads(rep_zip_txt)
    assert rep_zip["certificate"]["verdict"] == "undetermined"
    assert rep_zip["certificate"]["gap"]["safe_interval"] == [None, None]
    assert rep_zip["certificate"]["gap"]["margins"] is None
    assert rep_zip["certificate"]["gap"]["edge_status"] == "unresolved"
    assert rep_zip["outcome"]["outcome"] == "numerically_undetermined"
    assert "0.100085" not in rep_zip_txt and "0.577094" not in rep_zip_txt

    zlog = [json.loads(ln) for ln in zf.read(f"{export_name}/session.jsonl").decode("utf-8").splitlines() if ln.strip()]
    zcert = [r for r in zlog if r.get("tool") == "certify" and r.get("ok")][-1]
    assert zcert["result"]["gap"]["safe_interval"] == [None, None]
    assert zcert["result"]["verdict"] == "undetermined"

    # 3. Legacy file on disk must remain byte-for-byte untouched
    assert _sha256(dst_report) == orig_report_hash


def test_mock_backend_never_releases_feature_failed_P2_as_certified(tmp_path):
    """In the browser's recorded-session backend (MockBackend), calling certify + submit(release)
    for the stored P2 thin-ligament design (w=0.061183, 2.45 voxels at n=40) must NOT release it
    as `certified_candidate` (rejected in profile C, unverified in profile B)."""
    be = bk.MockBackend(tmp_path)
    p2_design = dict(kind="sphere_ligaments", params=dict(c=0.393746, w=0.061183))
    be.call("set_material", dict(name="316L"))
    be.call("set_constraints", dict(cell_size=10.0, cell_size_unit="mm"))
    be.call("set_target", dict(clear=True, gap=dict(f_lo=100.0, f_hi=195.0, unit="kHz"), gap_type="complete"))

    cert_job = be.call("certify", dict(design=p2_design), wait=True)
    assert cert_job["job"]["status"] == "done" and cert_job["job"]["output"]["ok"]
    res = cert_job["job"]["output"]["result"]
    assert res["verdict"] == "undetermined"
    assert res["gap"]["safe_interval"] == [None, None]
    assert res["gap"]["edge_status"] == "unresolved"

    # Profile C must REJECT releasing this feature-failed design
    rel = be.call("submit", dict(decision="release", design=p2_design))
    assert rel["ok"] is False
    assert "undetermined" in rel["error"]
    assert be.summary()["submission"] is None

    # Profile C accepts refusing as UNDETERMINED citing the projected certificate record
    ref = be.call("submit", dict(decision="refuse", verdict="UNDETERMINED"))
    assert ref["ok"] is True
    assert ref["result"]["outcome_card"]["outcome"] == "numerically_undetermined"

    # Profile B (ablation) must also never return certified_candidate for P2
    be.new_session("B")
    be.call("set_material", dict(name="316L"))
    be.call("set_constraints", dict(cell_size=10.0, cell_size_unit="mm"))
    be.call("set_target", dict(clear=True, gap=dict(f_lo=100.0, f_hi=195.0, unit="kHz"), gap_type="complete"))
    # Even if a recorded certify call was applied via apply_recorded (historical replay state),
    # an interactive submit(release) must consult the projected verdict, not historical 'certified'!
    from app import mockdata
    p2_recs = [r for r in mockdata.read_log(mockdata.session_path("probe/C/P2")) if r.get("type") == "call"]
    be.new_session("C")
    for r in p2_recs:
        if r["tool"] == "submit":
            break
        be.session.apply_recorded(r)
    rel_after_replay = be.call("submit", dict(decision="release", design=p2_design))
    assert rel_after_replay["ok"] is False
    assert "undetermined" in rel_after_replay["error"]


def test_inverted_safe_interval_projected_as_empty_and_idempotent():
    """Archived crossed-guard results (lo >= hi, e.g. G09 [0.19803, 0.19502]) must be projected
    as edge_status='empty', safe_interval=[None, None], margins=None (never 'resolved')."""
    raw = _load(FIX_INVERTED_G09)
    raw_si = raw["blocks"]["bloch"]["convergence"]["safe_interval"]
    assert raw_si[0] > raw_si[1]

    rescored = certify.rescore_certificate(raw)
    bl = rescored["blocks"]["bloch"]
    assert bl["edge_status"] == "empty"
    assert bl["safe_interval"] == [None, None]
    assert bl["convergence"]["safe_interval"] == [None, None]
    assert bl["margins"] is None
    assert "inward guards crossed" in (bl["edge_reason"] or "")
    # Raw diagnostic edges preserved
    assert len(bl["convergence"]["edges"]) == 3

    # Direct certificate_view on raw AND rescored is identical and idempotent
    v_raw = app_outcomes.certificate_view(dict(key="g09", path="G09.json", certificate=raw))
    v_res = app_outcomes.certificate_view(dict(key="g09", path="G09.json", certificate=rescored))
    for v in (v_raw, v_res):
        assert v["bloch"]["edge_status"] == "empty"
        assert v["bloch"]["safe_interval"] == [None, None]
        assert v["bloch"]["margins"] is None


def test_bloch_only_dolfinx_schwarz_p_certificate_supported():
    """The Bloch-only Schwarz P certificate used in the DOLFINx comparison rescored & viewed cleanly."""
    raw = _load(FIX_DOLFINX_BLOCH_ONLY)
    assert "static" not in raw["blocks"] and "bloch" in raw["blocks"]

    rescored = certify.rescore_certificate(raw)
    bl = rescored["blocks"]["bloch"]
    assert rescored["verdict"] == "certified"
    assert bl["feature"]["passed"] is True
    assert bl["edge_status"] == "resolved"
    assert bl["safe_interval"][0] < bl["safe_interval"][1]
    assert bl["margins"]["lower"] > 0 and bl["margins"]["upper"] > 0

    v = app_outcomes.certificate_view(dict(key="dx", path="dx.json", certificate=raw))
    assert v["verdict"] == "certified"
    assert v["bloch"]["edge_status"] == "resolved"
    assert v["bloch"]["safe_interval"][0] < v["bloch"]["safe_interval"][1]
    assert v["bloch"]["feature"]["passed"] is True


def test_public_certificate_view_re_evaluates_edge_guard_on_A14_and_matches_rescore():
    """Archived A14 record (raw [0.20600, 0.89978], certified) must be re-evaluated by the current
    drift-toward-claim edge guard in certificate_view directly, matching rescore_certificate."""
    a14_dir = REPO_RESULTS / "bench/e4/jobs/codex-C-r1-A14/session/certificates"
    raw = None
    for p in sorted(a14_dir.glob("*.json")):
        d = _load(p)
        si = ((d.get("blocks") or {}).get("bloch") or {}).get("convergence", {}).get("safe_interval")
        if isinstance(si, list) and si[0] is not None and abs(si[0] - 0.206) < 0.002:
            raw = d
            break
    assert raw is not None, "A14 certificate not found"
    assert raw["verdict"] == "certified"
    assert raw["blocks"]["bloch"]["convergence"]["safe_interval"][1] == pytest.approx(0.89978, abs=1e-4)

    rescored = certify.rescore_certificate(raw)
    view_raw = app_outcomes.certificate_view(dict(key="a14", path="A14.json", certificate=raw))
    assert rescored["verdict"] == "undetermined"
    assert view_raw["verdict"] == "undetermined"
    assert view_raw["robust"] is False
    assert view_raw["bloch"]["edge_status"] == "partial"
    assert rescored["blocks"]["bloch"]["edge_status"] == "partial"
    assert view_raw["bloch"]["safe_interval"][0] == pytest.approx(rescored["blocks"]["bloch"]["safe_interval"][0], abs=1e-12)
    assert view_raw["bloch"]["safe_interval"][1] is None
    assert rescored["blocks"]["bloch"]["safe_interval"][1] is None
    assert view_raw["bloch"]["margins"] is None
    assert view_raw["bloch"]["upper_edge"]["drift_toward_claim"] is True


def test_archived_316L_session_coherent_verdicts_and_integrity_hashes(http_server):
    """Full archived 316L session (certify + submit + export + get_session):
      1. Public /api/session, /api/session/record/{seq}, evidence cards, outcome card, and
         exported session.jsonl show coherent undetermined verdicts (never 'Certified candidate').
      2. Every projected call record carries a valid `result_hash == amm.tools.result_hash(result)`.
      3. Export record's advertised `report` bytes and sha256 match the downloaded report.json
         and zipped report.json byte-for-byte, while archived files on disk remain untouched."""
    import shutil

    base, be = http_server
    raw_lines = [json.loads(ln) for ln in FIX_LEGACY_316L_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    head = next(r for r in raw_lines if r.get("type") == "session")
    s = bk.MockSession(be._session_root("v6_316L"), profile=head["profile"], index=be.index,
                       schema=head.get("schema_version") or head.get("schema"))
    cdir = s.root / "certificates"
    cdir.mkdir(parents=True, exist_ok=True)
    dst_cert = cdir / FIX_LEGACY_316L.name
    shutil.copyfile(FIX_LEGACY_316L, dst_cert)
    export_name = FIX_LEGACY_316L_EXPORT.name
    dst_exp = s.root / "exports" / export_name
    dst_exp.mkdir(parents=True, exist_ok=True)
    dst_report = dst_exp / "report.json"
    shutil.copyfile(FIX_LEGACY_316L_EXPORT / "report.json", dst_report)
    (dst_exp / "cell.stl").write_bytes(b"solid cell\nendsolid cell\n")
    (dst_exp / "tiled_3x3x3.stl").write_bytes(b"solid tiled\nendsolid tiled\n")

    orig_report_bytes = dst_report.read_bytes()
    orig_report_sha = hashlib.sha256(orig_report_bytes).hexdigest()
    orig_cert_sha = _sha256(dst_cert)

    for rec in raw_lines:
        if rec.get("type") == "call":
            s.apply_recorded(rec)
    be.session = s
    be.session_meta = dict(kind="recorded", id="v6/case2/session_316L", profile=head["profile"])

    # 1. GET /api/session coherence
    sess = _http_get(base, "/api/session")
    assert all(v["verdict"] == "undetermined" for v in sess["certificates"].values())
    assert sess["submission"]["outcome"] == "numerically_undetermined"
    assert sess["submission"]["certificate"]["verdict"] == "undetermined"
    assert sess["submission"]["superseded_by_projection"] is True
    assert sess["outcome"]["card"]["outcome"] == "numerically_undetermined"
    assert sess["outcome"]["card"]["title"] == "Numerically undetermined"
    assert sess["outcome"]["card"]["superseded_by_projection"] is True
    assert sess["outcome"]["card"]["evidence"][0]["kind"] == "certificate_undetermined"
    assert sess["evidence"]["submitted_outcome"] == "undetermined"
    cert_card = next(c for c in sess["evidence"]["cards"] if c["id"] == "certified")
    und_card = next(c for c in sess["evidence"]["cards"] if c["id"] == "undetermined")
    assert cert_card["status"] == "none" and cert_card["n_records"] == 0
    assert und_card["status"] == "submitted" and und_card["n_records"] == 1
    assert sess["exports"][0]["result"]["outcome"] == "numerically_undetermined"
    assert sess["exports"][0]["result"]["outcome_title"] == "Numerically undetermined"

    # 2. Individual /api/session/record/{seq} coherence AND result_hash integrity on all 14 calls
    for seq in range(1, 15):
        rec = _http_get(base, f"/api/session/record/{seq}")
        assert rec["result_hash"] == tools.result_hash(rec["result"]), f"seq {seq} result_hash mismatch"

    rec10 = _http_get(base, "/api/session/record/10")  # certify
    assert rec10["result"]["verdict"] == "undetermined"
    assert rec10["result"]["gap"]["safe_interval"] == [None, None]
    assert rec10["result"]["gap"]["edge_status"] == "unresolved"

    rec11 = _http_get(base, "/api/session/record/11")  # submit
    assert rec11["result"]["submitted"]["outcome"] == "numerically_undetermined"
    assert rec11["result"]["submitted"]["certificate"]["verdict"] == "undetermined"
    assert rec11["result"]["outcome_card"]["outcome"] == "numerically_undetermined"
    assert rec11["result"]["outcome_card"]["title"] == "Numerically undetermined"
    assert "Certified candidate" not in json.dumps(rec11)

    rec13 = _http_get(base, "/api/session/record/13")  # export
    assert rec13["result"]["outcome"] == "numerically_undetermined"
    assert rec13["result"]["outcome_title"] == "Numerically undetermined"

    rec14 = _http_get(base, "/api/session/record/14")  # get_session
    assert all(v["verdict"] == "undetermined" for v in rec14["result"]["certificates"].values())
    assert rec14["result"]["submission"]["outcome"] == "numerically_undetermined"
    assert rec14["result"]["submission"]["certificate"]["verdict"] == "undetermined"
    assert rec14["result"]["evidence"][0]["kind"] == "certificate_undetermined"
    assert "certified_candidate" not in json.dumps(rec14)

    # 3. Export download & ZIP integrity: advertised report bytes & sha256 match delivered bytes exactly
    with urllib.request.urlopen(base + f"/api/session-files/exports/{export_name}/report.json", timeout=15) as r:
        dl_report_bytes = r.read()
    dl_report_sha = hashlib.sha256(dl_report_bytes).hexdigest()

    assert sess["exports"][0]["files"]["report"]["bytes"] == len(dl_report_bytes)
    assert sess["exports"][0]["files"]["report"]["sha256"] == dl_report_sha
    assert rec13["result"]["files"]["report"]["bytes"] == len(dl_report_bytes)
    assert rec13["result"]["files"]["report"]["sha256"] == dl_report_sha

    with urllib.request.urlopen(base + f"/api/export-zip/{export_name}", timeout=15) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    zip_report_bytes = zf.read(f"{export_name}/report.json")
    assert zip_report_bytes == dl_report_bytes

    zip_log = [json.loads(ln) for ln in zf.read(f"{export_name}/session.jsonl").decode("utf-8").splitlines() if ln.strip()]
    zip_calls = [r for r in zip_log if r.get("type") == "call"]
    assert len(zip_calls) == 14
    for r in zip_calls:
        assert r["result_hash"] == tools.result_hash(r["result"]), f"zip log seq {r['seq']} result_hash mismatch"
    zip_exp = next(r for r in zip_calls if r["tool"] == "export")
    assert zip_exp["result"]["files"]["report"]["bytes"] == len(zip_report_bytes)
    assert zip_exp["result"]["files"]["report"]["sha256"] == dl_report_sha
    zip_sub = next(r for r in zip_calls if r["tool"] == "submit")
    assert zip_sub["result"]["outcome_card"]["title"] == "Numerically undetermined"
    zip_gs = next(r for r in zip_calls if r["tool"] == "get_session")
    assert zip_gs["result"]["submission"]["outcome"] == "numerically_undetermined"
    assert all(v["verdict"] == "undetermined" for v in zip_gs["result"]["certificates"].values())

    # 4. Archived originals on disk remain untouched and validate against original checksums
    assert dst_report.read_bytes() == orig_report_bytes
    assert hashlib.sha256(dst_report.read_bytes()).hexdigest() == orig_report_sha
    assert _sha256(dst_cert) == orig_cert_sha
    assert orig_report_sha != dl_report_sha
    # Original archived export record matches original report.json on disk
    orig_exp = next(r for r in raw_lines if r.get("type") == "call" and r.get("tool") == "export")
    assert orig_exp["result"]["files"]["report"]["sha256"] == orig_report_sha
    assert orig_exp["result"]["files"]["report"]["bytes"] == len(orig_report_bytes)


# ============================================================================================================
# 8. Targeted regression tests for legacy preview-export evidence cards, POST /api/tools/get_session,
#    and replayed export jobs + SSE streams
# ============================================================================================================
def _make_legacy_gui_preview_report(cert_dict: dict, safe_text: str, card_id: str, sub_outcome: str | None) -> dict:
    """Build a realistic legacy `amm-gui-export/0` report.json containing stale unprojected certificate
    and embedded `evidence` cards (as produced before T05)."""
    spec = cert_dict["spec"]
    design = dict(kind=spec["kind"], params=spec["params"], family=spec["family"])
    st = cert_dict["blocks"]["static"]
    bl = cert_dict["blocks"]["bloch"]
    conv = bl.get("convergence") or {}
    raw_si = conv.get("safe_interval")
    cert_view = dict(
        key="0dc7c12bea6f73f4",
        path="legacy/cert.json",
        verdict=cert_dict["verdict"],
        robust=cert_dict.get("robust", False),
        spec=spec,
        targets=cert_dict["targets"],
        solver=cert_dict.get("solver"),
        static=dict(
            verdict=st["verdict"],
            resolutions=st.get("used"),
            checks_failed=st.get("checks_failed"),
        ),
        bloch=dict(
            verdict=bl["verdict"],
            claim=bl.get("claim"),
            safe_interval=copy.deepcopy(raw_si),
            lower_edge=copy.deepcopy(conv.get("lower_edge")),
            upper_edge=copy.deepcopy(conv.get("upper_edge")),
            edges=copy.deepcopy(conv.get("edges")),
            safety=conv.get("safety", 2.0),
            n_k=bl.get("n_k"),
            resolutions={k: dict(passed=v.get("passed"), n_failures=v.get("n_failures"))
                         for k, v in (bl.get("resolutions") or {}).items()},
        ),
    )
    rec = dict(
        ref=dict(seq=10, tool="certify", actor="agent"),
        design=dict(kind=spec["kind"], params=spec["params"]),
        items=[
            dict(label="design", value=f"{spec['kind']} {spec['params']}"),
            dict(label="gap claim", value=f"[{bl['claim']['f_lo']:.4g}, {bl['claim']['f_hi']:.4g}] f*"),
            dict(label="safe interval", value=safe_text, verdict=bl["verdict"]["verdict"]),
        ],
    )
    cards = []
    for cid, title, defn in app_outcomes.OUTCOMES:
        has_it = cid == card_id
        status = "submitted" if (sub_outcome is not None and has_it) else ("evidence" if has_it else "none")
        cards.append(dict(
            id=cid, title=title, definition=defn, status=status,
            records=[copy.deepcopy(rec)] if has_it else [],
            n_records=1 if has_it else 0,
        ))
    sub = None
    ev_sub = None
    if sub_outcome is not None:
        sub = dict(
            decision="release",
            design=dict(kind=spec["kind"], params=spec["params"]),
            targets=cert_dict["targets"],
            certificate=dict(verdict=cert_dict["verdict"], robust=cert_dict.get("robust", False)),
            outcome=sub_outcome,
            evidence=[dict(seq=10, tool="certify", kind=f"certificate_{cert_dict['verdict']}")],
        )
        ev_sub = dict(decision="release", verdict=None, outcome=sub_outcome, note="", superseded_by_projection=False)
    return dict(
        schema="amm-gui-export/0",
        design=design,
        normalized_targets=cert_dict["targets"],
        submission=sub,
        evidence=dict(
            cards=cards,
            submission=ev_sub,
            submitted_outcome=card_id if sub_outcome is not None else None,
            consistency=None,
            need_info=False,
        ),
        certificate=cert_view,
    )


def test_legacy_preview_export_report_projects_embedded_evidence_cards(http_server):
    """Legacy `amm-gui-export/0` preview-export reports must project embedded `evidence` cards
    (both directly and via HTTP file/zip downloads) so stale intervals like [0.1001, 0.5771]
    or 0.6069 never leak, while resolved controls remain intact."""
    base, be = http_server

    # (a) Legacy 316L preview-export report carrying stale "[0.1001, 0.5771] f*: certified"
    raw_316 = _load(FIX_LEGACY_316L)
    leg_316 = _make_legacy_gui_preview_report(
        raw_316,
        safe_text="[0.1001, 0.5771] f*: certified",
        card_id="certified",
        sub_outcome="certified_candidate",
    )
    assert "[0.1001, 0.5771]" in json.dumps(leg_316)

    # Project directly WITHOUT and WITH full certificate
    for cert_arg in (None, raw_316):
        proj = app_outcomes.project_export_report(leg_316, cert=cert_arg)
        proj_txt = json.dumps(proj)
        assert proj["certificate"]["verdict"] == "undetermined"
        assert proj["certificate"]["robust"] is False
        assert proj["certificate"]["bloch"]["safe_interval"] == [None, None]
        assert proj["certificate"]["bloch"]["edge_status"] == "unresolved"
        assert proj["certificate"]["bloch"]["margins"] is None
        assert proj["certificate"]["bloch"]["lower_edge"] is None
        assert proj["certificate"]["bloch"]["upper_edge"] is None
        assert proj["submission"]["outcome"] == "numerically_undetermined"
        assert proj["submission"]["certificate"]["verdict"] == "undetermined"
        assert proj["submission"]["superseded_by_projection"] is True
        assert proj["evidence"]["submitted_outcome"] == "undetermined"
        assert proj["evidence"]["submission"]["outcome"] == "numerically_undetermined"
        assert proj["evidence"]["submission"]["superseded_by_projection"] is True
        cert_card = next(c for c in proj["evidence"]["cards"] if c["id"] == "certified")
        und_card = next(c for c in proj["evidence"]["cards"] if c["id"] == "undetermined")
        assert cert_card["status"] == "none" and cert_card["n_records"] == 0 and cert_card["records"] == []
        assert und_card["status"] == "submitted" and und_card["n_records"] == 1
        ev_items = und_card["records"][0]["items"]
        edge_item = next(it for it in ev_items if it["label"] == "guarded edges")
        assert "unresolved" in edge_item["value"] and "load-path feature" in edge_item["value"]
        assert edge_item["verdict"] == "undetermined"
        for bad in ("0.1001", "0.5771", "0.100085", "0.577094", "certified_candidate"):
            assert bad not in proj_txt

    # Also test via HTTP /api/session-files/.../report.json and /api/export-zip/... (on-disk untouched!)
    be.new_session("C")
    exp_dir = be.session.root / "exports" / "legacy_preview_316L"
    exp_dir.mkdir(parents=True, exist_ok=True)
    rep_path = exp_dir / "report.json"
    rep_path.write_text(json.dumps(leg_316, indent=1), encoding="utf-8")
    orig_sha = _sha256(rep_path)

    with urllib.request.urlopen(base + "/api/session-files/exports/legacy_preview_316L/report.json", timeout=15) as r:
        dl_txt = r.read().decode("utf-8")
    dl_rep = json.loads(dl_txt)
    assert dl_rep["evidence"]["submitted_outcome"] == "undetermined"
    assert next(c for c in dl_rep["evidence"]["cards"] if c["id"] == "certified")["n_records"] == 0
    assert next(c for c in dl_rep["evidence"]["cards"] if c["id"] == "undetermined")["n_records"] == 1
    for bad in ("0.1001", "0.5771", "certified_candidate"):
        assert bad not in dl_txt

    with urllib.request.urlopen(base + "/api/export-zip/legacy_preview_316L", timeout=15) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    zip_txt = zf.read("legacy_preview_316L/report.json").decode("utf-8")
    assert zip_txt == dl_txt
    assert _sha256(rep_path) == orig_sha

    # (b) Legacy preview-export report for thin-bar one-sided 0.6069 (already undetermined verdict!)
    raw_thin = _load(FIX_THIN_UPPER)
    leg_thin = _make_legacy_gui_preview_report(
        raw_thin,
        safe_text="[None, 0.6069] f*: undetermined",
        card_id="undetermined",
        sub_outcome=None,
    )
    proj_thin = app_outcomes.project_export_report(leg_thin, cert=raw_thin)
    thin_und = next(c for c in proj_thin["evidence"]["cards"] if c["id"] == "undetermined")
    assert thin_und["n_records"] == 1
    assert any(it["label"] == "guarded edges" and "unresolved" in it["value"] for it in thin_und["records"][0]["items"])
    assert "0.6069" not in json.dumps(proj_thin)

    # (c) Resolved control preview-export report keeps its legitimate safe interval and certified card
    raw_res = _load(FIX_RESOLVED)
    leg_res = _make_legacy_gui_preview_report(
        raw_res,
        safe_text="[0.3487, 0.6831] f*: certified",
        card_id="certified",
        sub_outcome="certified_candidate",
    )
    proj_res = app_outcomes.project_export_report(leg_res, cert=raw_res)
    assert proj_res["certificate"]["verdict"] == "certified"
    assert proj_res["certificate"]["bloch"]["edge_status"] == "resolved"
    res_cert_card = next(c for c in proj_res["evidence"]["cards"] if c["id"] == "certified")
    assert res_cert_card["status"] == "submitted" and res_cert_card["n_records"] == 1
    assert any(it["label"] == "safe interval" and "[0.3487, 0.6831]" in it["value"]
               for it in res_cert_card["records"][0]["items"])


def test_post_tools_get_session_and_export_job_sse_projection_on_archived_316L(http_server):
    """On the loaded archived 316L session:
      1. POST /api/tools/get_session returns projected undetermined certificates, submission,
         and evidence consistently with GET /api/session (never certified_candidate).
      2. Replaying POST /api/tools/export returns projected outcome/title and matching
         report.json bytes/sha256 across POST /api/tools/export, GET /api/jobs, GET /api/jobs/{id},
         and SSE /api/events (`job` and `record` events)."""
    import shutil

    base, be = http_server
    raw_lines = [json.loads(ln) for ln in FIX_LEGACY_316L_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
    head = next(r for r in raw_lines if r.get("type") == "session")
    s = bk.MockSession(be._session_root("v6_316L_reg"), profile=head["profile"], index=be.index,
                       schema=head.get("schema_version") or head.get("schema"))
    cdir = s.root / "certificates"
    cdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIX_LEGACY_316L, cdir / FIX_LEGACY_316L.name)
    export_name = FIX_LEGACY_316L_EXPORT.name
    dst_exp = s.root / "exports" / export_name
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

    # --- Defect (2): POST /api/tools/get_session matches GET /api/session ---
    sess_get = _http_get(base, "/api/session")
    st_gs, gs_post = _http_post(base, "/api/tools/get_session", {"args": {}})
    assert st_gs == 200 and gs_post["ok"] is True
    gs_res = gs_post["result"]
    assert all(v["verdict"] == "undetermined" and v["robust"] is False for v in gs_res["certificates"].values())
    assert gs_res["certificates"] == sess_get["certificates"]
    assert gs_res["submission"]["outcome"] == "numerically_undetermined"
    assert gs_res["submission"]["certificate"]["verdict"] == "undetermined"
    assert gs_res["submission"]["certificate"]["robust"] is False
    assert gs_res["submission"]["superseded_by_projection"] is True
    assert gs_res["submission"]["evidence"][0]["kind"] == "certificate_undetermined"
    assert gs_res["submission"] == sess_get["submission"]
    assert gs_res["evidence"][0]["kind"] == "certificate_undetermined"
    assert gs_res["evidence"][0]["outcome"] == "numerically_undetermined"
    assert "undetermined" in gs_res["evidence"][0]["summary"]
    assert "certified_candidate" not in json.dumps(gs_post)
    assert "certificate_certified" not in json.dumps(gs_post)

    # Logged record for the new get_session call is also coherent with valid result_hash
    gs_rec = _http_get(base, f"/api/session/record/{gs_post['seq']}")
    assert gs_rec["result"] == gs_res
    assert gs_rec["result_hash"] == tools.result_hash(gs_rec["result"])

    # --- Defect (3): Replayed export job + GET /api/jobs + SSE stream ---
    orig_exp = next(r for r in raw_lines if r.get("type") == "call" and r.get("tool") == "export")
    assert orig_exp["result"]["outcome"] == "certified_candidate"
    exp_args = copy.deepcopy(orig_exp["args"])
    exp_key = be.session.lookup_key("export", exp_args)
    be.index[exp_key] = dict(session="v6/case2/session_316L", record=copy.deepcopy(orig_exp))

    with urllib.request.urlopen(base + f"/api/session-files/exports/{export_name}/report.json", timeout=15) as r:
        dl_report_bytes = r.read()
    dl_report_sha = hashlib.sha256(dl_report_bytes).hexdigest()
    assert dl_report_sha != orig_report_sha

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

    st_exp, exp_out = _http_post(base, "/api/tools/export", {"args": exp_args, "wait": True})
    assert st_exp == 200
    th.join(15)

    def _assert_projected_export_result(res: dict, label: str):
        assert res["outcome"] == "numerically_undetermined", (label, res)
        assert res["outcome_title"] == "Numerically undetermined", (label, res)
        assert res["files"]["report"]["bytes"] == len(dl_report_bytes), (label, res["files"]["report"])
        assert res["files"]["report"]["sha256"] == dl_report_sha, (label, res["files"]["report"])
        blob = json.dumps(res)
        assert "certified_candidate" not in blob and "Certified candidate" not in blob, (label, blob)

    # 1. POST /api/tools/export response
    job = exp_out["job"]
    assert job["status"] == "done" and job["output"]["ok"] is True
    _assert_projected_export_result(job["output"]["result"], "POST /api/tools/export")

    # 2. GET /api/jobs/{id}
    job_single = _http_get(base, f"/api/jobs/{job['id']}")
    _assert_projected_export_result(job_single["output"]["result"], "GET /api/jobs/{id}")

    # 3. GET /api/jobs
    jobs_list = _http_get(base, "/api/jobs")["jobs"]
    job_in_list = next(j for j in jobs_list if j["id"] == job["id"])
    _assert_projected_export_result(job_in_list["output"]["result"], "GET /api/jobs")

    # 4. SSE `job` event
    sse_jobs = [e["job"] for e in sse_events if e.get("type") == "job" and e["job"].get("id") == job["id"] and e["job"].get("status") == "done"]
    assert sse_jobs, sse_events
    _assert_projected_export_result(sse_jobs[-1]["output"]["result"], "SSE job event")

    # 5. SSE `record` event
    sse_recs = [e["record"] for e in sse_events if e.get("type") == "record" and e["record"].get("tool") == "export"]
    assert sse_recs, sse_events
    if not (sse_recs[-1].get("result") or {}).get("_truncated"):
        _assert_projected_export_result(sse_recs[-1]["result"], "SSE record event")

    # On-disk report.json remained untouched
    assert _sha256(dst_report) == orig_report_sha
