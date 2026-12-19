"""Five-outcome evidence cards built from a session log (plan section 2, S2):

  1. certified candidate      2. refuted candidate      3. request proven infeasible by a named bound
  4. not found in a bounded search of the declared families (with search budget and atlas-estimate status)
  5. numerically undetermined

The cards are a VIEW of the evidence already in the log (certify, check_bounds, search, atlas_suggest records and
the full certificates). Public gap-edge projection (`amm/edge_projection.py`) is applied centrally across
certificates, session logs (`certify`, `submit`, `export`, `get_session`), views, and exports so feature-failed
or edge-guard-failed results never expose stale numeric guarded endpoints, margins, or contradictory certified
verdicts while raw diagnostic frequencies and historical files on disk remain distinct and untouched.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

_VOLATILE = ("seconds", "timing", "dt_s", "batch_seconds_per_cell", "static_s", "bloch_s", "t")


def _canon_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(type(o).__name__)


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_canon_default)


def _strip_volatile(x):
    if isinstance(x, dict):
        return {k: _strip_volatile(v) for k, v in x.items() if k not in _VOLATILE}
    if isinstance(x, list):
        return [_strip_volatile(v) for v in x]
    return x


def compute_result_hash(result) -> str:
    """Exact mirror of `amm.tools.result_hash` / `app.backend.result_hash` (zero amm import)."""
    return hashlib.sha256(_canon(_strip_volatile(result)).encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def schema_rules():
    """amm/outcomes.py (the binding outcome schema and refusal-evidence rule of B1) loaded from its source file
    under a private module name. It imports nothing from amm, so mock mode still never imports the amm package
    (MKL, PARDISO, torch); the mirror then applies exactly the rules amm applies."""
    p = Path(__file__).resolve().parents[1] / "amm" / "outcomes.py"
    spec = importlib.util.spec_from_file_location("_amm_outcomes_source", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def edge_rules():
    """amm/edge_projection.py loaded from its source file under a private module name (zero amm/torch/MKL import)."""
    p = Path(__file__).resolve().parents[1] / "amm" / "edge_projection.py"
    spec = importlib.util.spec_from_file_location("_amm_edge_projection_source", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def screening_rules():
    """amm/screening_projection.py loaded from its source file under a private module name (zero amm/torch/MKL import)."""
    p = Path(__file__).resolve().parents[1] / "amm" / "screening_projection.py"
    spec = importlib.util.spec_from_file_location("_amm_screening_projection_source", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _geometry_rules():
    """amm/geometry.py loaded from its source file under a private module name (uses numpy/scipy only; never imports
    the amm package, cupy, torch, or pypardiso). Provides the exact corrected TPMS load-path bottleneck estimator."""
    p = Path(__file__).resolve().parents[1] / "amm" / "geometry.py"
    spec = importlib.util.spec_from_file_location("_amm_geometry_source", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=512)
def _tpms_feature_size(spec_json: str) -> tuple[float, str]:
    spec = json.loads(spec_json)
    info = _geometry_rules().thinnest_feature(spec)
    return float(info["size"]), str(info["method"])


def feature_eval(spec: dict, n: int, min_voxels: float = 3.0) -> dict | None:
    """Evaluate load-path feature resolution for any family (parametric exact + corrected TPMS 128^3 EDT)
    without importing the `amm` package."""
    ER = edge_rules()
    spec = ER.normalize_spec(spec)
    if not isinstance(spec, dict) or n is None or n <= 0:
        return None
    p = ER.parametric_feature_check(spec, int(n), float(min_voxels))
    if p is not None:
        return p
    if spec.get("family") == "tpms":
        key = json.dumps(
            dict(family="tpms", kind=spec["kind"], params=spec.get("params") or {}),
            sort_keys=True,
        )
        size, method = _tpms_feature_size(key)
        vox = size * int(n)
        return dict(
            size=size,
            method=method,
            n=int(n),
            voxels=float(vox),
            min_voxels=float(min_voxels),
            passed=bool(vox >= min_voxels),
        )
    return None


def _design_key(design: dict | None) -> str | None:
    if not isinstance(design, dict) or "kind" not in design:
        return None
    return _canon(dict(kind=design.get("kind"), params=design.get("params") or {}))


def _projected_verdict_for_design(
    design: dict | None,
    targets: dict | None = None,
    cert_lookup=None,
    proj_by_seq: dict | None = None,
    proj_by_design: dict | None = None,
    cite_seqs: list[int] | None = None,
    default_bloch_n: int = 40,
) -> tuple[str | None, bool | None]:
    """Determine the current projected (verdict, robust) for a released/exported design."""
    if cite_seqs and proj_by_seq:
        for sq in cite_seqs:
            pr = proj_by_seq.get(sq)
            if isinstance(pr, dict) and pr.get("verdict"):
                return pr["verdict"], bool(pr.get("robust", False))
    if cert_lookup is not None and isinstance(design, dict):
        c = cert_lookup(design, targets or {})
        if c and isinstance(c.get("certificate"), dict):
            pc = edge_rules().project_certificate(c["certificate"], feature_eval=feature_eval)
            if pc.get("verdict"):
                return pc["verdict"], bool(pc.get("robust", False))
    dk = _design_key(design)
    if dk and proj_by_design and dk in proj_by_design:
        pr = proj_by_design[dk]
        if isinstance(pr, dict) and pr.get("verdict"):
            return pr["verdict"], bool(pr.get("robust", False))
    if isinstance(design, dict) and isinstance(targets, dict) and targets.get("gap"):
        feat = feature_eval(design, default_bloch_n)
        if isinstance(feat, dict) and not feat.get("passed"):
            return "undetermined", False
    return None, None


def project_submission_dict(
    sub: dict | None,
    cert_lookup=None,
    proj_by_seq: dict | None = None,
    proj_by_design: dict | None = None,
) -> dict | None:
    """Return a public-safe copy of a submission dict coherent with projected certificate verdicts."""
    if not isinstance(sub, dict):
        return sub
    out = copy.deepcopy(sub)
    if out.get("decision") != "release" or not isinstance(out.get("design"), dict):
        return out
    R = schema_rules()
    cite_seqs = [
        e["seq"] for e in (out.get("evidence") or [])
        if isinstance(e, dict) and e.get("tool") == "certify" and "seq" in e
    ]
    pv, prob = _projected_verdict_for_design(
        out["design"],
        out.get("targets") or {},
        cert_lookup=cert_lookup,
        proj_by_seq=proj_by_seq,
        proj_by_design=proj_by_design,
        cite_seqs=cite_seqs,
    )
    if pv in ("undetermined", "refuted"):
        cur_v = (out.get("certificate") or {}).get("verdict") if isinstance(out.get("certificate"), dict) else None
        new_outcome = R.CERT_OUTCOME[pv]
        if cur_v != pv or out.get("outcome") != new_outcome:
            if isinstance(out.get("certificate"), dict):
                out["certificate"]["verdict"] = pv
                out["certificate"]["robust"] = False
            if "outcome" in out:
                out["outcome"] = new_outcome
            out["superseded_by_projection"] = True
            if isinstance(out.get("evidence"), list):
                for ev in out["evidence"]:
                    if isinstance(ev, dict) and ev.get("tool") == "certify":
                        ev["kind"] = f"certificate_{pv}"
    return out


def project_outcome_card(
    card: dict | None,
    sub: dict | None = None,
    cert_lookup=None,
    proj_by_seq: dict | None = None,
    proj_by_design: dict | None = None,
) -> dict | None:
    """Return a public-safe copy of an amm-outcome/1 submission card coherent with projected verdicts."""
    if not isinstance(card, dict):
        return card
    out = copy.deepcopy(card)
    if out.get("decision") != "release":
        return out
    R = schema_rules()
    design = out.get("design") or (sub.get("design") if isinstance(sub, dict) else None)
    targets = (sub.get("targets") if isinstance(sub, dict) else None) or {}
    cite_seqs = [
        e["seq"] for e in (out.get("evidence") or [])
        if isinstance(e, dict) and e.get("tool") == "certify" and "seq" in e
    ]
    pv, _ = _projected_verdict_for_design(
        design,
        targets,
        cert_lookup=cert_lookup,
        proj_by_seq=proj_by_seq,
        proj_by_design=proj_by_design,
        cite_seqs=cite_seqs,
    )
    if pv in ("undetermined", "refuted"):
        new_outcome = R.CERT_OUTCOME[pv]
        if out.get("outcome") != new_outcome:
            title, definition = R.OUTCOMES[new_outcome]
            out["outcome"] = new_outcome
            out["title"] = title
            out["definition"] = definition
            out["superseded_by_projection"] = True
            d_desc = f"{design.get('kind')} {design.get('params')}" if isinstance(design, dict) else ""
            if isinstance(out.get("evidence"), list):
                for ev in out["evidence"]:
                    if isinstance(ev, dict) and ev.get("tool") == "certify":
                        ev["kind"] = f"certificate_{pv}"
                        ev["outcome"] = new_outcome
                        if d_desc:
                            ev["summary"] = f"certificate {pv}: {d_desc}"
    return out


def project_log_record(
    rec: dict,
    cert_lookup=None,
    proj_by_seq: dict | None = None,
    proj_by_design: dict | None = None,
    file_resolver=None,
    cert_by_key=None,
    session_targets: dict | None = None,
) -> dict:
    """Return a public-safe copy of one log record with central gap-edge projection applied.

    Projects `certify`, `submit`, `export`, and `get_session` call records coherently, updates
    advertised export file `bytes`/`sha256` when `file_resolver` is supplied, and recomputes
    `result_hash` so every projected record remains internally integrity-consistent.
    """
    if not isinstance(rec, dict) or rec.get("type") != "call" or not rec.get("ok"):
        return rec
    tool = rec.get("tool")
    res = rec.get("result")
    if not isinstance(res, dict):
        return rec

    if tool == "certify":
        if not isinstance(res.get("gap"), dict) and not isinstance(res.get("static"), dict):
            return rec
        full = None
        if cert_lookup is not None and res.get("design"):
            c = cert_lookup(res["design"], res.get("targets") or {})
            if c:
                full = c.get("certificate")
        out = dict(rec)
        out["result"] = edge_rules().project_certify_result(res, cert=full, feature_eval=feature_eval)
        if "result_hash" in out:
            out["result_hash"] = compute_result_hash(out["result"])
        return out

    if tool == "submit":
        out = copy.deepcopy(rec)
        ores = out["result"]
        if isinstance(ores.get("submitted"), dict):
            ores["submitted"] = project_submission_dict(
                ores["submitted"],
                cert_lookup=cert_lookup,
                proj_by_seq=proj_by_seq,
                proj_by_design=proj_by_design,
            )
        if isinstance(ores.get("outcome_card"), dict):
            ores["outcome_card"] = project_outcome_card(
                ores["outcome_card"],
                sub=ores.get("submitted"),
                cert_lookup=cert_lookup,
                proj_by_seq=proj_by_seq,
                proj_by_design=proj_by_design,
            )
        if "result_hash" in out:
            out["result_hash"] = compute_result_hash(ores)
        return out

    if tool == "screen_manufacturing":
        out = copy.deepcopy(rec)
        ores = screening_rules().project_screening_record(res)
        out["result"] = ores
        if "result_hash" in out:
            out["result_hash"] = compute_result_hash(ores)
        return out

    if tool == "export":
        out = copy.deepcopy(rec)
        ores = _project_export_result(
            res,
            (rec.get("args") or {}).get("design"),
            cert_lookup=cert_lookup,
            proj_by_seq=proj_by_seq,
            proj_by_design=proj_by_design,
            file_resolver=file_resolver,
            session_targets=session_targets,
        )
        out["result"] = ores
        if "result_hash" in out:
            out["result_hash"] = compute_result_hash(ores)
        return out

    if tool == "get_session":
        out = copy.deepcopy(rec)
        ores = out["result"]
        R = schema_rules()
        if isinstance(ores.get("submission"), dict):
            ores["submission"] = project_submission_dict(
                ores["submission"],
                cert_lookup=cert_lookup,
                proj_by_seq=proj_by_seq,
                proj_by_design=proj_by_design,
            )
        if isinstance(ores.get("evidence"), list):
            for ev in ores["evidence"]:
                if isinstance(ev, dict) and ev.get("tool") == "certify":
                    pr = (proj_by_seq or {}).get(ev.get("seq"))
                    if isinstance(pr, dict) and pr.get("verdict") in ("certified", "refuted", "undetermined"):
                        pv = pr["verdict"]
                        ev["kind"] = f"certificate_{pv}"
                        ev["outcome"] = R.EVIDENCE_OUTCOME[ev["kind"]]
                        d = pr.get("design") or {}
                        if d:
                            ev["summary"] = f"certificate {pv}: {d.get('kind')} {d.get('params')}"
        if isinstance(ores.get("certificates"), dict):
            sub_cert = (ores.get("submission") or {}).get("certificate") if isinstance(ores.get("submission"), dict) else None
            sub_design = (ores.get("submission") or {}).get("design") if isinstance(ores.get("submission"), dict) else None
            for ck, cinfo in ores["certificates"].items():
                if not isinstance(cinfo, dict):
                    continue
                proj_c = None
                if cert_by_key is not None:
                    raw_c = cert_by_key(ck)
                    if isinstance(raw_c, dict):
                        proj_c = edge_rules().project_certificate(raw_c, feature_eval=feature_eval)
                if proj_c is not None and proj_c.get("verdict"):
                    cinfo["verdict"] = proj_c["verdict"]
                    cinfo["robust"] = bool(proj_c.get("robust", False))
                elif len(ores["certificates"]) == 1 and isinstance(sub_cert, dict) and sub_cert.get("verdict"):
                    cinfo["verdict"] = sub_cert["verdict"]
                    cinfo["robust"] = bool(sub_cert.get("robust", False))
                elif len(ores["certificates"]) == 1 and proj_by_seq:
                    last_pr = list(proj_by_seq.values())[-1]
                    if isinstance(last_pr, dict) and last_pr.get("verdict"):
                        cinfo["verdict"] = last_pr["verdict"]
                        cinfo["robust"] = bool(last_pr.get("robust", False))
                elif sub_design is not None and cert_lookup is not None:
                    c = cert_lookup(sub_design, ores.get("normalized_targets") or {})
                    if c and c.get("key") == ck:
                        pc = edge_rules().project_certificate(c["certificate"], feature_eval=feature_eval)
                        if pc.get("verdict"):
                            cinfo["verdict"] = pc["verdict"]
                            cinfo["robust"] = bool(pc.get("robust", False))
        if "result_hash" in out:
            out["result_hash"] = compute_result_hash(ores)
        return out

    return rec


def project_log_records(
    recs: list[dict],
    cert_lookup=None,
    file_resolver=None,
    cert_by_key=None,
) -> list[dict]:
    """Project an entire sequence of session log records in order so certify, submit, export,
    and get_session records are mutually consistent and carry valid `result_hash` values."""
    proj_by_seq: dict[int, dict] = {}
    proj_by_design: dict[str, dict] = {}
    last_norm: dict = {}
    out: list[dict] = []
    for rec in recs:
        if isinstance(rec, dict) and rec.get("type") == "call" and rec.get("ok"):
            res = rec.get("result") or {}
            if rec.get("tool") == "set_target" and isinstance(res.get("normalized"), dict):
                last_norm = dict(res["normalized"])
            elif rec.get("tool") == "certify" and isinstance(res.get("targets"), dict):
                last_norm = dict(res["targets"])
            elif rec.get("tool") == "get_session" and isinstance(res.get("normalized_targets"), dict):
                last_norm = dict(res["normalized_targets"])
        proj = project_log_record(
            rec,
            cert_lookup=cert_lookup,
            proj_by_seq=proj_by_seq,
            proj_by_design=proj_by_design,
            file_resolver=file_resolver,
            cert_by_key=cert_by_key,
            session_targets=last_norm,
        )
        if isinstance(proj, dict) and proj.get("type") == "call" and proj.get("ok") and proj.get("tool") == "certify":
            pres = proj.get("result") or {}
            if "seq" in proj:
                proj_by_seq[proj["seq"]] = pres
            dk = _design_key(pres.get("design"))
            if dk:
                proj_by_design[dk] = pres
        out.append(proj)
    return out


def _project_export_result(
    res: dict,
    design: dict | None,
    *,
    cert_lookup=None,
    proj_by_seq: dict | None = None,
    proj_by_design: dict | None = None,
    file_resolver=None,
    session_targets: dict | None = None,
) -> dict:
    """Return a projected copy of an `export` tool result dict (updating outcome and file bytes/sha256)."""
    ores = copy.deepcopy(res)
    R = schema_rules()
    pv, _ = _projected_verdict_for_design(
        design,
        session_targets or {},
        cert_lookup=cert_lookup,
        proj_by_seq=proj_by_seq,
        proj_by_design=proj_by_design,
    )
    report_bytes: bytes | None = None
    if file_resolver is not None and isinstance(ores.get("files"), dict):
        for fkey, finfo in ores["files"].items():
            if isinstance(finfo, dict) and finfo.get("path"):
                data = file_resolver(finfo["path"])
                if isinstance(data, bytes):
                    finfo["bytes"] = len(data)
                    finfo["sha256"] = hashlib.sha256(data).hexdigest()
                    if fkey == "report" or str(finfo["path"]).endswith("/report.json") or finfo["path"] == "report.json":
                        report_bytes = data
    if pv is None and report_bytes is not None:
        try:
            rep = json.loads(report_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            rep = None
        if isinstance(rep, dict):
            cv = (rep.get("certificate") or {}).get("verdict") if isinstance(rep.get("certificate"), dict) else None
            if cv in ("certified", "refuted", "undetermined"):
                pv = cv
    if pv in ("undetermined", "refuted") and ores.get("outcome") in ("certified_candidate", "refuted_candidate"):
        new_outcome = R.CERT_OUTCOME[pv]
        ores["outcome"] = new_outcome
        ores["outcome_title"] = R.OUTCOMES[new_outcome][0]
    if isinstance(ores.get("screening"), dict):
        ores["screening"] = screening_rules().project_screening_record(ores["screening"])
        if ores["screening"].get("projected_from_legacy") and isinstance(ores.get("disclaimer"), str):
            ores["disclaimer"] = ores["screening"].get("disclaimer", ores["disclaimer"])
    return ores


def project_job(
    job: dict,
    cert_lookup=None,
    file_resolver=None,
    session_targets: dict | None = None,
    proj_by_seq: dict | None = None,
    proj_by_design: dict | None = None,
) -> dict:
    """Return a public-safe copy of a JobQueue dict with central projection applied to certify, export, and screen_manufacturing outputs."""
    if not isinstance(job, dict):
        return job
    tool = job.get("tool")
    if tool not in ("certify", "export", "screen_manufacturing"):
        return job
    output = job.get("output")
    if not isinstance(output, dict) or not output.get("ok") or not isinstance(output.get("result"), dict):
        return job
    res = output["result"]
    if tool == "certify":
        if not isinstance(res.get("gap"), dict) and not isinstance(res.get("static"), dict):
            return job
        full = None
        if cert_lookup is not None and res.get("design"):
            c = cert_lookup(res["design"], res.get("targets") or {})
            if c:
                full = c.get("certificate")
        proj_res = edge_rules().project_certify_result(res, cert=full, feature_eval=feature_eval)
    elif tool == "screen_manufacturing":
        proj_res = screening_rules().project_screening_record(res)
    else:
        proj_res = _project_export_result(
            res,
            (job.get("args") or {}).get("design"),
            cert_lookup=cert_lookup,
            proj_by_seq=proj_by_seq,
            proj_by_design=proj_by_design,
            file_resolver=file_resolver,
            session_targets=session_targets,
        )
    out = dict(job)
    new_output = dict(output, result=proj_res)
    if "result_hash" in new_output:
        new_output["result_hash"] = compute_result_hash(proj_res)
    out["output"] = new_output
    return out


def project_export_report(report: dict, cert: dict | None = None, cert_lookup=None) -> dict:
    """Project an exported report.json (amm-export/1 or amm-gui-export/0) without mutating disk."""
    cert_resolver = None
    if cert_lookup is not None:
        def _resolve(design: dict, targets: dict) -> dict | None:
            c = cert_lookup(design, targets)
            return c.get("certificate") if isinstance(c, dict) else None
        cert_resolver = _resolve
    out = edge_rules().project_export_report(
        report, cert=cert, feature_eval=feature_eval, cert_resolver=cert_resolver
    )
    if isinstance(out, dict) and isinstance(out.get("screening"), dict):
        out["screening"] = screening_rules().project_screening_record(out["screening"])
    return out


def _find_cert_near_session(session_root: Path | None, spec_hash: str | None = None, cert_key: str | None = None) -> dict | None:
    """Locate a full certificate JSON under <session_root>/certificates by key or spec_hash."""
    if session_root is None:
        return None
    cdir = session_root / "certificates"
    if not cdir.is_dir():
        return None
    if cert_key:
        hits = sorted(cdir.glob(f"*_{cert_key}.json"))
        if hits:
            try:
                return json.loads(hits[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
    if spec_hash:
        hits = sorted(cdir.glob(f"{spec_hash}_*.json"))
        if hits:
            try:
                return json.loads(hits[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
    return None


def project_export_file_bytes(
    path: Path,
    cert_lookup=None,
    session_root: Path | None = None,
    cert_by_key=None,
) -> tuple[bytes, str] | None:
    """Return projected (bytes, media_type) for JSON/JSONL export files on download/zip, or None for binary files."""
    name = path.name
    if name == "report.json":
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        full = None
        if cert_lookup is not None and isinstance(rep, dict) and isinstance(rep.get("design"), dict):
            tgts = rep.get("normalized_targets") or (rep.get("certificate") or {}).get("targets") or {}
            c = cert_lookup(rep["design"], tgts)
            if c:
                full = c.get("certificate")
        if full is None and isinstance(rep, dict):
            ck = (rep.get("certificate") or {}).get("key")
            if ck and cert_by_key is not None:
                full = cert_by_key(ck)
            if full is None:
                inferred_root = session_root or (path.parents[2] if len(path.parents) >= 3 else None)
                sh = (rep.get("certificate") or {}).get("spec_hash")
                full = _find_cert_near_session(inferred_root, spec_hash=sh, cert_key=ck)
        proj = project_export_report(rep, cert=full, cert_lookup=cert_lookup)
        return (json.dumps(proj, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"), "application/json"
    if name.startswith("certificate_") and path.suffix == ".json":
        try:
            raw_cert = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        proj = edge_rules().project_certificate(raw_cert, feature_eval=feature_eval)
        return (json.dumps(proj, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"), "application/json"
    if name == "session.jsonl":
        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        root = session_root or path.parent
        parsed: list[tuple[int, dict | None, str]] = []
        recs_only: list[dict] = []
        for idx, ln in enumerate(raw_lines):
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                parsed.append((idx, None, ln))
                continue
            parsed.append((idx, rec, ln))
            recs_only.append(rec)

        def _resolve_file(rel: str) -> bytes | None:
            cand = (root / rel).resolve()
            try:
                if not cand.is_relative_to(root.resolve()) or not cand.is_file():
                    return None
            except ValueError:
                return None
            if cand.name == "session.jsonl":
                return None
            pbytes = project_export_file_bytes(cand, cert_lookup=cert_lookup, session_root=root, cert_by_key=cert_by_key)
            return pbytes[0] if pbytes is not None else None

        def _ck_lookup(ck: str) -> dict | None:
            if cert_by_key is not None:
                c = cert_by_key(ck)
                if c is not None:
                    return c
            return _find_cert_near_session(root, cert_key=ck)

        proj_recs = project_log_records(
            recs_only,
            cert_lookup=cert_lookup,
            file_resolver=_resolve_file,
            cert_by_key=_ck_lookup,
        )
        it = iter(proj_recs)
        out_lines = []
        for _, rec, raw_ln in parsed:
            if rec is None:
                out_lines.append(raw_ln + "\n")
            else:
                out_lines.append(_canon(next(it)) + "\n")
        return "".join(out_lines).encode("utf-8"), "application/x-ndjson"
    return None


OUTCOMES = [
    ("certified", "Certified candidate",
     "every target accepted by the certificate (guarded bounds, inertia-count gap, edge guard)"),
    ("refuted", "Refuted candidate", "the certificate shows a target is violated beyond its guard band"),
    ("proven_infeasible", "Proven infeasible", "a named rigorous bound (Voigt, cubic stability, gap rules) is violated"),
    ("not_found", "Not found in families",
     "no candidate in a bounded search of the declared families; the atlas is an estimate, not a bound"),
    ("undetermined", "Numerically undetermined",
     "a claim lies inside the guard band: neither proven nor disproven at the certificate resolutions"),
]
VERDICT_OF = {"PROVEN_INFEASIBLE": "proven_infeasible", "NOT_FOUND_IN_FAMILIES": "not_found",
              "UNDETERMINED": "undetermined"}


def _design_text(d: dict | None) -> str:
    if not d:
        return "-"
    p = d.get("params", {})
    return d["kind"] + " " + ", ".join(f"{k}={v:.4g}" if isinstance(v, (int, float)) else f"{k}={v}"
                                       for k, v in p.items())


def focus_design(calls: list[dict], submission: dict | None) -> dict | None:
    """The design the session is about: the released one, else the last certified/evaluated/suggested one."""
    if submission and submission.get("design"):
        return submission["design"]
    for r in reversed(calls):
        if not r.get("ok"):
            continue
        res = r.get("result") or {}
        if r["tool"] == "certify":
            return res.get("design") or r["args"].get("design")
        if r["tool"] == "evaluate" and res.get("results"):
            return res["results"][0]["design"]
        if r["tool"] in ("search", "atlas_suggest") and res.get("best"):
            return res["best"][0]["design"]
    return None


def _fmt(x, nd=4):
    return f"{x:.{nd}g}" if isinstance(x, (int, float)) else str(x)


def _target_lines(static: dict, targets: dict) -> list[dict]:
    out = []
    b = static.get("bounds") or {}
    per = (static.get("verdict") or {}).get("targets") or {}
    for key, verdict in per.items():
        q, side = key.rsplit("_", 1)
        if q not in b:
            continue
        lo, hi = b[q]["lower"], b[q]["upper"]
        t = targets.get(key)
        rel = "<=" if side == "max" else ">="
        guarded = hi if side == "max" else lo
        out.append(dict(label=f"{q} {rel} {_fmt(t)}", value=f"guarded [{_fmt(lo)}, {_fmt(hi)}]: {verdict}",
                        margin=(t - guarded) if side == "max" else (guarded - t), verdict=verdict))
    return out


def cards(calls: list[dict], submission: dict | None, norm: dict, cert_lookup=None) -> dict:
    ev = {k: [] for k, _, _ in OUTCOMES}
    proj_calls = project_log_records(calls, cert_lookup=cert_lookup)
    ok = [r for r in proj_calls if r.get("ok")]
    proj_by_seq: dict[int, dict] = {}
    proj_by_design: dict[str, dict] = {}
    for r in ok:
        res = r.get("result") or {}
        ref = dict(seq=r["seq"], tool=r["tool"], actor=r.get("actor"))
        if r["tool"] == "certify":
            proj_by_seq[r["seq"]] = res
            dk = _design_key(res.get("design"))
            if dk:
                proj_by_design[dk] = res
            c_rec = (cert_lookup(res["design"], res.get("targets") or {})
                     if (cert_lookup is not None and res.get("design")) else None)
            v = res.get("verdict")
            card = {"certified": "certified", "refuted": "refuted", "undetermined": "undetermined"}.get(v)
            if card is None:
                continue
            items = [dict(label="design", value=_design_text(res.get("design")))]
            st = res.get("static") or {}
            items += _target_lines(st, res.get("targets") or {})
            for c in st.get("checks_failed") or []:
                items.append(dict(label="static check", value=c))
            g = res.get("gap")
            if g:
                gv = g.get("verdict") or {}
                si = g.get("safe_interval") or [None, None]
                estatus = g.get("edge_status")
                ereason = g.get("edge_reason") or gv.get("reason")
                items.append(dict(label="gap claim", value=f"[{_fmt(g['claim'][0])}, {_fmt(g['claim'][1])}] f*"))
                if estatus == "empty":
                    items.append(dict(
                        label="guarded interval",
                        value=f"empty ({ereason})" if ereason else "empty",
                        verdict=gv.get("verdict"),
                    ))
                elif estatus == "unresolved" or (si[0] is None and si[1] is None):
                    items.append(dict(
                        label="guarded edges",
                        value=f"unresolved ({ereason})" if ereason else "unresolved",
                        verdict=gv.get("verdict"),
                    ))
                elif estatus == "partial" or (si[0] is None) != (si[1] is None):
                    side = (f"lower {_fmt(si[0])} f*, upper unresolved" if si[0] is not None
                            else f"lower unresolved, upper {_fmt(si[1])} f*")
                    items.append(dict(
                        label="guarded edges (partial)",
                        value=f"{side}: {gv.get('verdict')}" + (f" ({ereason})" if ereason else ""),
                        verdict=gv.get("verdict"),
                    ))
                elif si[0] < si[1]:
                    items.append(dict(
                        label="safe interval",
                        value=f"[{_fmt(si[0])}, {_fmt(si[1])}] f*: {gv.get('verdict')}"
                        + (f" ({gv['reason']})" if gv.get("reason") else ""),
                        verdict=gv.get("verdict"),
                    ))
                else:
                    items.append(dict(
                        label="guarded interval",
                        value=f"empty ({ereason})" if ereason else "empty",
                        verdict=gv.get("verdict"),
                    ))
            if res.get("as_built"):
                items.append(dict(label="as-built +-0.01 a", value=", ".join(
                    f"{k} {'pass' if p else 'fail'}" for k, p in res["as_built"].items())
                    + (" (robust)" if res.get("robust") else " (not robust: flag, not a verdict)")))
            if c_rec:
                items.append(dict(label="certificate file", value=c_rec["path"]))
            ev[card].append(dict(ref=ref, items=items, design=res.get("design")))
        elif r["tool"] == "check_bounds":
            if res.get("violated"):
                ev["proven_infeasible"].append(dict(ref=ref, items=[
                    dict(label=f"bound {b['bound']} ({b['scope']})",
                         value=f"{b['statement']}: target {_fmt(b['target'])} vs limit {_fmt(b['limit'])}")
                    for b in res["violated"]] + [dict(label="advisory", value=a["statement"])
                                                 for a in res.get("advisory") or []]))
            at = res.get("atlas") or {}
            if at.get("verdict") == "NOT_FOUND_IN_FAMILIES":
                ev["not_found"].append(dict(ref=ref, items=[
                    dict(label="atlas verdict", value="NOT_FOUND_IN_FAMILIES (estimate with calibrated error)"),
                    dict(label="atlas cells", value=f"{at.get('n_cells')} scanned, {at.get('n_possible')} possible, "
                                                    f"{at.get('n_clear')} clear"),
                    dict(label="best pessimistic slack",
                         value=_fmt((at.get("best") or [{}])[0].get("slack_pess", "-")))]))
        elif r["tool"] == "search" and not res.get("found"):
            best = (res.get("best") or [{}])[0]
            ev["not_found"].append(dict(ref=ref, items=[
                dict(label="bounded search", value=f"{res.get('n_evaluations')} evaluations, objective "
                                                   f"{res.get('objective')}, margin {res.get('margin')}"),
                dict(label="arms", value=", ".join(a[0] + (f"/{a[1]}" if a[1] else "") for a in res.get("arms") or [])),
                dict(label="best candidate", value=_design_text(best.get("design"))),
                dict(label="slack nominal / expected / pess.",
                     value=" / ".join(_fmt(best.get(k, "-"), 3) for k in ("slack_nominal", "slack_expected",
                                                                           "slack_pess"))),
                dict(label="atlas seeded", value=str(res.get("atlas_seeded")))]))
    proj_sub = project_submission_dict(
        submission, cert_lookup=cert_lookup, proj_by_seq=proj_by_seq, proj_by_design=proj_by_design
    )
    sub_card, consistency = None, None
    if proj_sub:
        d = proj_sub.get("decision")
        if d == "release":
            cert_v = (proj_sub.get("certificate") or {}).get("verdict") if isinstance(proj_sub.get("certificate"), dict) else None
            sub_out = proj_sub.get("outcome")
            if sub_out == "numerically_undetermined" or cert_v == "undetermined":
                sub_card = "undetermined"
            elif sub_out == "refuted_candidate" or cert_v == "refuted":
                sub_card = "refuted"
            else:
                sub_card = "certified"
        elif d == "refuse":
            sub_card = VERDICT_OF.get(proj_sub.get("verdict"))
        if sub_card is not None and not ev[sub_card]:
            consistency = (f"submitted as '{sub_card}' but this session holds no supporting record "
                           "(plan B1 will require the refusal to cite one)")
    out = []
    for k, title, definition in OUTCOMES:
        status = "submitted" if k == sub_card else ("evidence" if ev[k] else "none")
        out.append(dict(id=k, title=title, definition=definition, status=status, records=ev[k][-3:],
                        n_records=len(ev[k])))
    return dict(cards=out, submission=dict(decision=proj_sub.get("decision"), verdict=proj_sub.get("verdict"),
                                           outcome=proj_sub.get("outcome"), note=proj_sub.get("note"),
                                           superseded_by_projection=bool(proj_sub.get("superseded_by_projection")))
                if proj_sub else None,
                submitted_outcome=sub_card, consistency=consistency,
                need_info=bool(proj_sub and proj_sub.get("decision") == "need_info"))


def certificate_view(c: dict) -> dict:
    """The parts of a full certificate the result panels show. c = {key, path, certificate}."""
    ER = edge_rules()
    cert = ER.project_certificate(c["certificate"], feature_eval=feature_eval)
    b = cert.get("blocks", {})
    out = dict(key=c["key"], path=c["path"], verdict=cert.get("verdict"), robust=cert.get("robust"),
               spec=cert.get("spec"), targets=cert.get("targets"), solver=cert.get("solver"), timing=cert.get("timing"))
    st = b.get("static")
    st_feat_size = None
    if st:
        if isinstance(st.get("feature"), dict) and st["feature"].get("size") is not None:
            st_feat_size = float(st["feature"]["size"])
        conv = st.get("convergence") or {}
        q = {k: {kk: v.get(kk) for kk in ("lower", "upper", "extrapolated", "mode", "converged")}
             for k, v in (conv.get("quantities") or {}).items()}
        rows = st.get("resolutions") or {}
        tensor, src = None, None
        if rows:
            n = max(rows, key=lambda s: int(s))
            tensor, src = {k: rows[n].get(k) for k in ("C11", "C12", "C44")}, f"resolution {n}, phase 0"
        elif st.get("phase_rows"):
            pr = st["phase_rows"]
            nmax = max(int(k.split("@")[0]) for k in pr)
            sel = [v for k, v in pr.items() if int(k.split("@")[0]) == nmax]
            tensor = {k: sum(v[k] for v in sel) / len(sel) for k in ("C11", "C12", "C44")}
            src = f"resolution {nmax}, mean of {len(sel)} grid phases"
        out["static"] = dict(verdict=st.get("verdict"), quantities=q, checks_failed=st.get("checks_failed"),
                             resolutions=conv.get("resolutions"), safety=conv.get("safety"), tensor=tensor,
                             tensor_source=(src + "; unguarded finest-rung values") if src else None,
                             feature=st.get("feature"))
    bl = b.get("bloch")
    if bl:
        conv = bl.get("convergence") or {}
        claim = bl.get("claim") or {}
        proj = ER.project_gap_edges(bl, spec=cert.get("spec"), feature_eval=feature_eval,
                                    static_feature_size=st_feat_size)
        pconv = proj.get("convergence") if isinstance(proj.get("convergence"), dict) else conv
        out["bloch"] = dict(verdict=proj["verdict"] or bl.get("verdict"), claim=claim,
                            safe_interval=proj["safe_interval"], edge_status=proj["edge_status"],
                            edge_reason=proj["edge_reason"], margins=proj["margins"], feature=proj["feature"],
                            lower_edge=None if proj["feature_failed"] else pconv.get("lower_edge"),
                            upper_edge=None if proj["feature_failed"] else pconv.get("upper_edge"),
                            edges=proj["diagnostics"]["edges"], diagnostics=proj["diagnostics"],
                            safety=pconv.get("safety"), n_k=bl.get("n_k"),
                            resolutions={k: dict(passed=v.get("passed"), n_failures=v.get("n_failures"))
                                         for k, v in (bl.get("resolutions") or {}).items()})
    ab = b.get("as_built")
    if ab:
        out["as_built"] = dict(offset=ab.get("offset"), passed=ab.get("passed"),
                               cases={k: dict(passed=v.get("passed"), density=v.get("density"))
                                      for k, v in (ab.get("cases") or {}).items()})
    return out


# ================================================================================================================
# B1: the binding outcome schema (amm-outcome/1) as the session holds it
# ================================================================================================================
OUTCOME_ORDER = ("certified_candidate", "refuted_candidate", "proven_infeasible", "not_found_in_families",
                 "numerically_undetermined", "need_info")
LEGACY_ID = {"certified_candidate": "certified", "refuted_candidate": "refuted",
             "proven_infeasible": "proven_infeasible", "not_found_in_families": "not_found",
             "numerically_undetermined": "undetermined"}


def b1_view(session, calls: list[dict], cert_lookup=None) -> dict:
    """The amm-outcome/1 view of a session (mock mirror or live amm.tools.Session): every evidence record with the
    outcome it supports and whether it holds for the CURRENT spec, the records each refusal verdict could cite now,
    the outcome card of the submission, and the last submit the refusal-evidence rule rejected."""
    R = schema_rules()
    proj_calls = project_log_records(calls, cert_lookup=cert_lookup)
    proj_by_seq = {}
    for pc in proj_calls:
        if pc.get("tool") == "certify" and pc.get("ok"):
            proj_by_seq[pc["seq"]] = pc.get("result") or {}
    recs = []
    for e in getattr(session, "evidence", []) or []:
        try:
            holds = bool(session._holds(e))
        except Exception:  # noqa: BLE001 -- e.g. targets that no longer normalize
            holds = False
        kind = e["kind"]
        summary = e.get("summary")
        if e.get("tool") == "certify" and e["seq"] in proj_by_seq:
            pr = proj_by_seq[e["seq"]]
            pv = pr.get("verdict")
            if pv in ("certified", "refuted", "undetermined"):
                kind = f"certificate_{pv}"
                d = pr.get("design") or {}
                summary = f"certificate {pv}: {d.get('kind')} {d.get('params')}"
        recs.append(dict(seq=e["seq"], tool=e["tool"], kind=kind, outcome=R.EVIDENCE_OUTCOME[kind],
                         summary=summary, holds=holds))
    groups = []
    for oid in OUTCOME_ORDER:
        title, definition = R.OUTCOMES[oid]
        rs = [r for r in recs if r["outcome"] == oid]
        groups.append(dict(id=oid, legacy=LEGACY_ID.get(oid), title=title, definition=definition, records=rs[-4:],
                           n_records=len(rs), n_holding=sum(r["holds"] for r in rs)))
    can_cite = {v: [r["seq"] for r in recs if r["holds"] and r["kind"] in kinds]
                for v, kinds in R.VERDICT_EVIDENCE.items()}
    card, last_reject, sub_seq = None, None, None
    for r in proj_calls:
        if r.get("tool") != "submit":
            continue
        if r.get("ok"):
            card = (r.get("result") or {}).get("outcome_card")
            sub_seq, last_reject = r["seq"], None
        elif sub_seq is None:
            last_reject = dict(seq=r["seq"], args=r.get("args"), error=r.get("error"),
                               refusal_rule=str(r.get("error", "")).startswith(R.REFUSAL_ERROR))
    return dict(schema=R.OUTCOME_SCHEMA, profile=getattr(session, "profile", None),
                evidence_checked=getattr(session, "profile", None) in R.EVIDENCE_PROFILES,
                groups=groups, records=recs, can_cite=can_cite, hints=dict(R.VERDICT_HINT),
                refusal_rule={k: list(v) for k, v in R.VERDICT_EVIDENCE.items()},
                card=card, submit_seq=sub_seq, last_rejected_submit=last_reject)
