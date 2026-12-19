"""Task X0_4 execution script: S13.1 Stiffness-Label Audit + Practical Hz-Range Custom Material Demo.

Serves Reviewer 4 Comment 1 (R4.1).
Runs strictly read-only against:
  - frozen revised_X0_1 codebase: work/tasks/X0_1/frozen_code
  - atlas data: C:/AI/AgenticMetamaterials/results/atlas
  - homogenized 6x6x6 FE solver: C:/AI/AgenticMetamaterials/scripts/verify/v6/finite_fe.py
  - T11 verified results: work/tasks/T11/t11_results.json
  - revised supplement (read-only audit): revision/manuscript/supp_body.tex

Run strictly with:
  PYTHONDONTWRITEBYTECODE=1
  C:/Users/nbbll/anaconda3/envs/amm/python.exe -B run_x04.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

TASK_DIR = Path(__file__).resolve().parent
WORK_DIR = TASK_DIR.parent.parent
RUN_DIR = WORK_DIR.parent
REPO_ROOT = Path("C:/AI/AgenticMetamaterials")
X01_CODE = WORK_DIR / "tasks" / "X0_1" / "frozen_code"
T11_JSON = WORK_DIR / "tasks" / "T11" / "t11_results.json"
SUPP_BODY = RUN_DIR / "revision" / "manuscript" / "supp_body.tex"

# Enforce isolated frozen revised_X0_1 codebase before any amm import
sys.path.insert(0, str(X01_CODE))
os.environ["AMM_DATA_DIR"] = str(REPO_ROOT / "results" / "atlas")

CKPT_DIR = TASK_DIR / "checkpoints"
SESS_DIR = TASK_DIR / "sessions"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SESS_DIR.mkdir(parents=True, exist_ok=True)

import amm  # noqa: E402, F401
from amm import certify as cf, edge_projection, tools, units  # noqa: E402

# Verify strict isolation of amm imports to X0_1/frozen_code
_x01_resolved = X01_CODE.resolve()
_amm_paths = {}
for _mod_name, _mod in list(sys.modules.items()):
    if (_mod_name == "amm" or _mod_name.startswith("amm.")) and getattr(_mod, "__file__", None):
        _p = Path(_mod.__file__).resolve()
        if not str(_p).startswith(str(_x01_resolved)):
            raise RuntimeError(f"Isolation violation: {_mod_name} loaded from {_p}, expected under {_x01_resolved}")
        _amm_paths[_mod_name] = str(_p)

G_ACCEL = 9.80665
TILES = (6, 6, 6)
LOADS_N = (200.0, 500.0)


def log(msg: str) -> None:
    print(f"[X0_4 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fresh_session_dir(name: str) -> Path:
    d = SESS_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_finite_fe():
    """Load scripts/verify/v6/finite_fe.py directly without adding repo root to sys.path."""
    ff_path = REPO_ROOT / "scripts" / "verify" / "v6" / "finite_fe.py"
    spec = importlib.util.spec_from_file_location("v6_finite_fe", ff_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_v020_units():
    """Load released v0.2.0 amm/units.py in isolation to verify unit-conversion parity."""
    u_path = REPO_ROOT / "amm" / "units.py"
    spec = importlib.util.spec_from_file_location("v020_units", u_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# PART 1: Audit Supplementary Section S13.1 (supp_body.tex:893) vs T11 results
# ==============================================================================
def run_part1_s13_1_audit() -> dict:
    log("=== Part 1: Auditing Supplementary Section S13.1 stiffness label ===")
    t11 = load_json(T11_JSON)
    s1 = t11["split_c"]["scales"]["A1_20mm_kHz"]
    s2 = t11["split_c"]["scales"]["A2_2m_Hz"]

    fe_20mm = float(s1["homogenized_6x6x6_m8"]["worst"]["k_kN_per_mm"])
    fe_2m = float(s2["homogenized_6x6x6_m8"]["worst"]["k_kN_per_mm"])
    uniax_20mm = float(s1["uniaxial_estimate"]["k_kN_per_mm"])
    uniax_2m = float(s2["uniaxial_estimate"]["k_kN_per_mm"])
    rel_fe_vs_uniax = (fe_20mm - uniax_20mm) / uniax_20mm

    lines = SUPP_BODY.read_text(encoding="utf-8").splitlines()
    # Locate the Frequency conversion paragraph (nominally line 893) without
    # requiring the erroneous wording to remain present after the writer fixes it.
    target_idx = None
    for idx, txt in enumerate(lines):
        if "With $c_t=778.11$~m/s" in txt or "765.394" in txt:
            target_idx = idx
            break
    if target_idx is None:
        target_idx = min(892, len(lines) - 1)
    audited_line_number = target_idx + 1
    audited_line_text = lines[target_idx]

    has_erroneous_label = (
        "uniaxial estimate increases from 7.654 to 765.394" in audited_line_text
    )
    has_corrected_label = (
        ("7.654 to 765.394" in audited_line_text)
        and ("7.651 to 765.108" in audited_line_text)
        and not has_erroneous_label
    )
    if has_corrected_label:
        supp_status = "applied"
    elif has_erroneous_label:
        supp_status = "pending_writer_application"
    else:
        supp_status = "other_text_present"

    out = {
        "source_t11_json": "work/tasks/T11/t11_results.json",
        "audited_file": "revision/manuscript/supp_body.tex",
        "audited_line_number": audited_line_number,
        "audited_line_text": audited_line_text,
        "mislabel_present_in_working_copy": has_erroneous_label,
        "correction_status": supp_status,
        "edit_boundary_note": (
            "Experiment tasks are strictly prohibited from editing revision/manuscript/*.tex "
            "(any direct edit is reverted by the pipeline as a violation). The exact verified "
            "replacement wording is delivered in tasks/X0_4/FOR_WRITER.md for application in "
            "the next writer pass."
        ),
        "t11_verified_values": {
            "E100_guarded_lower_MPa": float(s1["effective_moduli_guarded_lower"]["E100_MPa"]),
            "G_guarded_lower_MPa": float(s1["effective_moduli_guarded_lower"]["G_MPa"]),
            "nu100_used_worst": float(s1["homogenized_6x6x6_m8"]["worst"]["nu100_used"]),
            "fe_3d_homogenized_6x6x6_20mm_kN_per_mm": fe_20mm,
            "fe_3d_homogenized_6x6x6_2m_kN_per_mm": fe_2m,
            "fe_3d_ratio_2m_over_20mm": fe_2m / fe_20mm,
            "uniaxial_6E100a_20mm_kN_per_mm": uniax_20mm,
            "uniaxial_6E100a_2m_kN_per_mm": uniax_2m,
            "uniaxial_ratio_2m_over_20mm": uniax_2m / uniax_20mm,
            "fe_minus_uniax_rel_pct": rel_fe_vs_uniax * 100.0,
            "block_mass_20mm_kg": float(s1["mass"]["block_6x6x6"]["extrapolated_kg"]),
            "block_mass_2m_tonnes": float(s2["mass"]["block_6x6x6_metric_tonnes_extrapolated"]),
        },
        "correction_summary": (
            "7.654 to 765.394 kN/mm is the 3D homogenized FE 6x6x6 block axial stiffness under bonded rigid "
            "plates and traction-free sides (worst guarded nu100 = 0.041502, m = 8 elements/cell); "
            "the uniaxial estimate 6 * E100 * a is 7.651 to 765.108 kN/mm (+0.0375% stiffer in 3D FE due to "
            "lateral Poisson restraint at the bonded plates)."
        ),
    }
    log(
        f"  Audited supp_body.tex:{audited_line_number} (status={supp_status}) -> "
        f"3D FE = {fe_20mm:.3f} to {fe_2m:.3f} kN/mm, "
        f"uniaxial = {uniax_20mm:.3f} to {uniax_2m:.3f} kN/mm"
    )
    return out


# ==============================================================================
# PART 2: Practical-Size Hz-Range Custom Isotropic Material Demonstrations
# ==============================================================================
def extract_bloch_physical(cert_full: dict, mat: dict, a_m: float) -> dict:
    bl = cert_full["blocks"]["bloch"]
    cv = bl["convergence"]
    proj = edge_projection.project_gap_edges(bl, spec=cert_full.get("spec"), feature_eval=cf.feature_check)
    ct = units.c_t(mat)

    def _pair(lo_star, hi_star):
        lo_hz = None if lo_star is None else float(lo_star * ct / a_m)
        hi_hz = None if hi_star is None else float(hi_star * ct / a_m)
        return {
            "f_star": [None if lo_star is None else float(lo_star), None if hi_star is None else float(hi_star)],
            "f_Hz": [lo_hz, hi_hz],
        }

    si = proj["safe_interval"]
    lo_ext = cv["lower_edge"].get("extrapolated")
    hi_ext = cv["upper_edge"].get("extrapolated")

    out = {
        "mode": cv.get("mode"),
        "verdict": proj["verdict"] or bl.get("verdict"),
        "edge_status": proj["edge_status"],
        "edge_reason": proj["edge_reason"],
        "margins_f_star": proj["margins"],
        "margins_Hz": (
            None
            if proj["margins"] is None
            else {k: float(v * ct / a_m) for k, v in proj["margins"].items()}
        ),
        "feature": proj["feature"],
        "safe_interval": _pair(si[0], si[1]),
        "extrapolated": _pair(lo_ext, hi_ext),
        "lower_edge": cv["lower_edge"],
        "upper_edge": cv["upper_edge"],
        "edges_by_res": {
            str(n): _pair(vals[0], vals[1])
            for n, vals in sorted(cv["edges"].items(), key=lambda kv: int(kv[0]))
        },
        "n_k": int(bl.get("n_k", 37)),
        "claim": bl.get("claim"),
        "resolutions_meta": {
            str(n): {
                "passed": bool(v.get("passed")),
                "numerically_sane": bool(v.get("numerically_sane")),
                "n_failures": int(len(v.get("failures", []))),
                "ndof": int(v.get("ndof", 0)),
            }
            for n, v in bl.get("resolutions", {}).items()
        },
    }
    return out


def run_custom_hz_case(cfg: dict, ff_mod, v020_units) -> dict:
    cid = cfg["case_id"]
    ckpt = CKPT_DIR / f"{cid}.json"
    if ckpt.exists():
        log(f"Loading checkpoint {cid}")
        rec = load_json(ckpt)
        if rec.get("label") != cfg["label"]:
            rec["label"] = cfg["label"]
            save_json(ckpt, rec)
        return rec

    log(f"=== Running custom Hz-range case {cid}: {cfg['label']} ===")
    mat_args = cfg["material"]
    mat_dict = dict(E=mat_args["E_Pa"], nu=mat_args["nu"], rho=mat_args["rho_kg_m3"])
    a_m = cfg["cell_size_mm"] * 1e-3
    ct_x01 = float(units.c_t(mat_dict))
    ct_v020 = float(v020_units.c_t(mat_dict))
    assert abs(ct_x01 - ct_v020) == 0.0, f"c_t mismatch between X0_1 and v020: {ct_x01} vs {ct_v020}"

    # Verify normalize parity between X0_1 and released v0.2.0
    req_raw = {
        "material": mat_dict,
        "cell_size": [cfg["cell_size_mm"], "mm"],
        "E100_min": [cfg["E100_min_MPa"], "MPa"],
        "gap": {"f_lo": [cfg["f_lo_Hz"], "Hz"], "f_hi": [cfg["f_hi_Hz"], "Hz"]},
    }
    norm_x01, miss_x01, _ = units.normalize(req_raw)
    norm_v020, miss_v020, _ = v020_units.normalize(req_raw)
    assert miss_x01 == [] and miss_v020 == []
    assert norm_x01 == norm_v020, f"normalize mismatch: {norm_x01} vs {norm_v020}"

    sdir = fresh_session_dir(cid)
    sess = tools.Session(root=sdir, profile="C")
    r_mat = sess.call("set_material", mat_args)
    r_con = sess.call("set_constraints", {"cell_size": cfg["cell_size_mm"], "cell_size_unit": "mm"})
    r_tgt = sess.call(
        "set_target",
        {
            "E100_min": {"value": cfg["E100_min_MPa"], "unit": "MPa"},
            "gap": {"f_lo": cfg["f_lo_Hz"], "f_hi": cfg["f_hi_Hz"], "unit": "Hz"},
            "gap_type": "complete",
        },
    )
    r_bnd = sess.call("check_bounds", {})

    r_atl = None
    if r_mat["result"]["atlas_available"]:
        r_atl = sess.call("atlas_suggest", {"top": 5})
        chosen_design = r_atl["result"]["best"][0]["design"]
        selection_source = "atlas_suggest rank-1"
    else:
        chosen_design = cfg["fallback_design"]
        selection_source = "pre-specified candidate (no atlas at this nu_s)"

    log(f"  Design ({selection_source}): {chosen_design}")
    r_ev = sess.call("evaluate", {"designs": [chosen_design]})

    log(f"  Running live revised_X0_1 certify for {cid}...")
    t0 = time.perf_counter()
    r_crt = sess.call("certify", {"design": chosen_design})
    dt_cert = time.perf_counter() - t0
    log(
        f"  Completed certify for {cid} in {dt_cert:.1f}s -> verdict={r_crt['result']['verdict']} "
        f"edge_status={r_crt['result']['gap']['edge_status']} "
        f"safe_f*={r_crt['result']['gap']['safe_interval']}"
    )

    cert_files = sorted((sdir / "certificates").glob("*.json"))
    assert len(cert_files) == 1, f"Expected 1 cert file, got {len(cert_files)}"
    cert_full = load_json(cert_files[0])

    # Static physical summary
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
            entry["lower_Pa"] = float(qv["lower"] * mat_dict["E"])
            entry["upper_Pa"] = float(qv["upper"] * mat_dict["E"])
            entry["extrapolated_Pa"] = float(qv["extrapolated"] * mat_dict["E"])
            entry["lower_MPa"] = entry["lower_Pa"] / 1e6
            entry["upper_MPa"] = entry["upper_Pa"] / 1e6
            entry["extrapolated_MPa"] = entry["extrapolated_Pa"] / 1e6
        static_summary[qname] = entry

    bloch_summary = extract_bloch_physical(cert_full, mat_dict, a_m)

    # 3D homogenized 6x6x6 FE block stiffness (matching T11 m=8 bonded rigid plates)
    E_lo = static_summary["E100"]["lower"]
    G_lo = static_summary["G"]["lower"]
    nu_lo = static_summary["nu100"]["lower"]
    nu_hi = static_summary["nu100"]["upper"]
    phi_lo = static_summary["density"]["lower"]
    phi_ext = static_summary["density"]["extrapolated"]
    phi_hi = static_summary["density"]["upper"]

    log(f"  Solving homogenized 6x6x6 block (m=8) for {cid}...")
    fe_rows = {}
    for tag, nu_val in (("nu_lower", nu_lo), ("nu_upper", nu_hi)):
        r_fe = ff_mod.homogenized_block(ff_mod.cubic_C(E_lo, nu_val, G_lo), tiles=TILES, m=8)
        k_phys = float(r_fe["k"] * mat_dict["E"] * a_m)
        fe_rows[tag] = {
            "nu100_used": float(nu_val),
            "k_star": float(r_fe["k"]),
            "k_N_per_m": k_phys,
            "k_kN_per_mm": k_phys / 1e6,
            "k_N_per_mm": k_phys / 1e3,
            "residual": float(r_fe["residual"]),
            "ndof": int(r_fe["ndof"]),
        }
    worst_tag = min(fe_rows.keys(), key=lambda t: fe_rows[t]["k_N_per_m"])
    worst_fe = fe_rows[worst_tag]
    k_block = worst_fe["k_N_per_m"]

    H = 6.0 * a_m
    A_area = (6.0 * a_m) ** 2
    V_env = (6.0 * a_m) ** 3
    k_uniax = float(E_lo * mat_dict["E"] * A_area / H)

    deflections = {}
    for load_n in LOADS_N:
        d_m = load_n / k_block
        d_uniax_m = load_n / k_uniax
        deflections[f"load_{int(load_n)}N"] = {
            "load_N": load_n,
            "equivalent_mass_kg": load_n / G_ACCEL,
            "nominal_stress_kPa": (load_n / A_area) / 1e3,
            "delta_block_mm": d_m * 1e3,
            "delta_uniax_mm": d_uniax_m * 1e3,
            "axial_strain_pct": (d_m / H) * 100.0,
        }

    cell_vol = a_m ** 3
    mass_info = {
        "single_cell_kg": {
            "guarded_lower": float(phi_lo * mat_dict["rho"] * cell_vol),
            "extrapolated": float(phi_ext * mat_dict["rho"] * cell_vol),
            "guarded_upper": float(phi_hi * mat_dict["rho"] * cell_vol),
        },
        "block_6x6x6_kg": {
            "guarded_lower": float(216.0 * phi_lo * mat_dict["rho"] * cell_vol),
            "extrapolated": float(216.0 * phi_ext * mat_dict["rho"] * cell_vol),
            "guarded_upper": float(216.0 * phi_hi * mat_dict["rho"] * cell_vol),
        },
    }

    self_weight_eff_Pa = float(phi_ext * mat_dict["rho"] * G_ACCEL * H)
    self_weight_solid_Pa = float(mat_dict["rho"] * G_ACCEL * H)
    # Uniform-body-force axial compression under self-weight is (1/2) * (phi*rho*g*H) / E100
    self_weight_avg_strain_pct = float(0.5 * self_weight_eff_Pa / (E_lo * mat_dict["E"]) * 100.0)
    self_weight_bottom_strain_pct = float(self_weight_eff_Pa / (E_lo * mat_dict["E"]) * 100.0)

    # Material modulus sensitivity window (exact analog of Section 7.1 PA12 modulus window)
    E_s_min_static_MPa = float(cfg["E100_min_MPa"] / E_lo)
    E_s_min_ratio = float(E_s_min_static_MPa / (mat_dict["E"] / 1e6))
    si_hz = bloch_summary["safe_interval"]["f_Hz"]
    if si_hz[0] is not None and si_hz[1] is not None:
        # f scales as sqrt(E_s): keeping f_lo_safe <= f_lo_req requires E_s <= E_s_nom * (f_lo_req / f_lo_safe)^2;
        # keeping f_hi_safe >= f_hi_req requires E_s >= E_s_nom * (f_hi_req / f_hi_safe)^2.
        E_s_max_dyn_MPa = float((mat_dict["E"] / 1e6) * (cfg["f_lo_Hz"] / si_hz[0]) ** 2)
        E_s_min_dyn_MPa = float((mat_dict["E"] / 1e6) * (cfg["f_hi_Hz"] / si_hz[1]) ** 2)
        dyn_window = {
            "E_s_min_for_upper_gap_MPa": E_s_min_dyn_MPa,
            "E_s_min_for_upper_gap_ratio": E_s_min_dyn_MPa / (mat_dict["E"] / 1e6),
            "E_s_max_for_lower_gap_MPa": E_s_max_dyn_MPa,
            "E_s_max_for_lower_gap_ratio": E_s_max_dyn_MPa / (mat_dict["E"] / 1e6),
        }
    else:
        dyn_window = None

    ab_blk = cert_full["blocks"].get("as_built", {})
    as_built_summary = {
        "passed": bool(ab_blk.get("passed", False)),
        "offset_frac": float(ab_blk.get("offset", 0.01)),
        "offset_mm": float(ab_blk.get("offset", 0.01) * a_m * 1e3),
        "cases": {
            k: {
                "passed": bool(v.get("passed")),
                "static_ok": bool(v.get("static_ok")),
                "gap_ok": bool(v.get("gap_ok")),
                "E100_star": float(v["E100"]) if v.get("E100") is not None else None,
                "E100_MPa": float(v["E100"] * mat_dict["E"] / 1e6) if v.get("E100") is not None else None,
                "density": float(v["density"]) if v.get("density") is not None else None,
                "static_failed": v.get("static_failed", []),
            }
            for k, v in (ab_blk.get("cases") or {}).items()
        },
    }

    rec = {
        "case_id": cid,
        "label": cfg["label"],
        "codebase": "revised_X0_1 (work/tasks/X0_1/frozen_code)",
        "checker_hash": cert_full.get("checker"),
        "material": {
            "E_Pa": mat_dict["E"],
            "E_MPa": mat_dict["E"] / 1e6,
            "nu": mat_dict["nu"],
            "rho_kg_m3": mat_dict["rho"],
            "c_t_m_per_s": ct_x01,
            "c_t_parity_vs_v020_abs_diff": abs(ct_x01 - ct_v020),
            "normalize_parity_vs_v020_exact": True,
        },
        "request": {
            "cell_size_mm": cfg["cell_size_mm"],
            "cell_size_m": a_m,
            "E100_min_MPa": cfg["E100_min_MPa"],
            "gap_Hz": [cfg["f_lo_Hz"], cfg["f_hi_Hz"]],
            "normalized": norm_x01,
        },
        "selection_source": selection_source,
        "design": chosen_design,
        "geometry_physical": {
            "core_width_mm": float(chosen_design["params"]["c"] * cfg["cell_size_mm"]),
            "bar_width_mm": float(chosen_design["params"]["w"] * cfg["cell_size_mm"]),
            "bar_voxels_n40": float(chosen_design["params"]["w"] * 40.0),
            "bar_voxels_n64": float(chosen_design["params"]["w"] * 64.0),
        },
        "session_calls": {
            "set_material": r_mat["result"],
            "set_constraints": r_con["result"],
            "set_target": r_tgt["result"],
            "check_bounds": r_bnd["result"],
            "atlas_suggest_top3": None if r_atl is None else r_atl["result"]["best"][:3],
            "evaluate": r_ev["result"]["results"][0],
            "certify": r_crt["result"],
        },
        "certificate_file": str(cert_files[0]),
        "static_summary": static_summary,
        "bloch_summary": bloch_summary,
        "as_built_summary": as_built_summary,
        "block_6x6x6": {
            "envelope": {"H_m": H, "H_mm": H * 1e3, "area_m2": A_area, "volume_m3": V_env},
            "homogenized_fe_m8": {
                "rows": fe_rows,
                "worst_tag": worst_tag,
                "worst": worst_fe,
            },
            "uniaxial_estimate": {
                "k_N_per_m": k_uniax,
                "k_kN_per_mm": k_uniax / 1e6,
                "k_N_per_mm": k_uniax / 1e3,
            },
            "fe_minus_uniax_rel_pct": (k_block - k_uniax) / k_uniax * 100.0,
            "mass": mass_info,
            "deflections": deflections,
            "self_weight": {
                "stress_effective_Pa": self_weight_eff_Pa,
                "stress_effective_kPa": self_weight_eff_Pa / 1e3,
                "stress_solid_Pa": self_weight_solid_Pa,
                "stress_solid_kPa": self_weight_solid_Pa / 1e3,
                "avg_axial_strain_pct": self_weight_avg_strain_pct,
                "bottom_axial_strain_pct": self_weight_bottom_strain_pct,
            },
        },
        "modulus_window": {
            "E_s_min_static_MPa": E_s_min_static_MPa,
            "E_s_min_static_ratio": E_s_min_ratio,
            "dynamic_gap_window": dyn_window,
        },
        "certify_wall_s": round(dt_cert, 2),
    }

    save_json(ckpt, rec)
    log(f"Saved checkpoint {ckpt.name}")
    return rec


def main() -> None:
    t_start = time.perf_counter()
    part1 = run_part1_s13_1_audit()

    ff_mod = load_finite_fe()
    v020_units = load_v020_units()

    cases_cfg = [
        {
            "case_id": "H1_custom_elastomer_nu039",
            "label": "Hypothetical compliant, high-density isotropic solid (nu=0.39, atlas-supported)",
            "material": {"E_Pa": 15.0e6, "nu": 0.39, "rho_kg_m3": 3000.0},
            "cell_size_mm": 50.0,
            "E100_min_MPa": 0.50,
            "f_lo_Hz": 250.0,
            "f_hi_Hz": 350.0,
            "fallback_design": {"kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}},
        },
        {
            "case_id": "H2_custom_elastomer_nu045",
            "label": "Hypothetical compliant, high-density isotropic solid (nu=0.45, non-atlas custom Poisson ratio)",
            "material": {"E_Pa": 15.0e6, "nu": 0.45, "rho_kg_m3": 3000.0},
            "cell_size_mm": 50.0,
            "E100_min_MPa": 0.50,
            "f_lo_Hz": 250.0,
            "f_hi_Hz": 350.0,
            "fallback_design": {"kind": "cube_bars", "params": {"c": 0.592174, "w": 0.151304}},
        },
    ]

    part2 = {}
    for cfg in cases_cfg:
        part2[cfg["case_id"]] = run_custom_hz_case(cfg, ff_mod, v020_units)

    # Cross-comparison with T11 2m PA12 block
    t11 = load_json(T11_JSON)
    pa12_20mm = t11["split_c"]["scales"]["A1_20mm_kHz"]
    pa12_2m = t11["split_c"]["scales"]["A2_2m_Hz"]
    h1 = part2["H1_custom_elastomer_nu039"]
    h2 = part2["H2_custom_elastomer_nu045"]

    comparison = {
        "PA12_20mm_kHz": {
            "c_t_m_per_s": float(t11["baseline"]["c_t_m_per_s"]),
            "cell_size_mm": 20.0,
            "block_edge_m": 0.12,
            "block_mass_kg": float(pa12_20mm["mass"]["block_6x6x6"]["extrapolated_kg"]),
            "E100_guarded_MPa": float(pa12_20mm["effective_moduli_guarded_lower"]["E100_MPa"]),
            "k_block_FE_kN_per_mm": float(pa12_20mm["homogenized_6x6x6_m8"]["worst"]["k_kN_per_mm"]),
            "k_uniax_kN_per_mm": float(pa12_20mm["uniaxial_estimate"]["k_kN_per_mm"]),
            "req_gap_Hz": pa12_20mm["frequency"]["requested_Hz"],
            "safe_gap_Hz": pa12_20mm["frequency"]["safe_interval_Hz"],
        },
        "PA12_2m_Hz_scaled": {
            "c_t_m_per_s": float(t11["baseline"]["c_t_m_per_s"]),
            "cell_size_mm": 2000.0,
            "block_edge_m": 12.0,
            "block_mass_kg": float(pa12_2m["mass"]["block_6x6x6"]["extrapolated_kg"]),
            "E100_guarded_MPa": float(pa12_2m["effective_moduli_guarded_lower"]["E100_MPa"]),
            "k_block_FE_kN_per_mm": float(pa12_2m["homogenized_6x6x6_m8"]["worst"]["k_kN_per_mm"]),
            "k_uniax_kN_per_mm": float(pa12_2m["uniaxial_estimate"]["k_kN_per_mm"]),
            "req_gap_Hz": pa12_2m["frequency"]["requested_Hz"],
            "safe_gap_Hz": pa12_2m["frequency"]["safe_interval_Hz"],
        },
        "H1_custom_elastomer_nu039": {
            "c_t_m_per_s": h1["material"]["c_t_m_per_s"],
            "cell_size_mm": 50.0,
            "block_edge_m": 0.30,
            "block_mass_kg": h1["block_6x6x6"]["mass"]["block_6x6x6_kg"]["extrapolated"],
            "E100_guarded_MPa": h1["static_summary"]["E100"]["lower_MPa"],
            "k_block_FE_kN_per_mm": h1["block_6x6x6"]["homogenized_fe_m8"]["worst"]["k_kN_per_mm"],
            "k_uniax_kN_per_mm": h1["block_6x6x6"]["uniaxial_estimate"]["k_kN_per_mm"],
            "req_gap_Hz": h1["request"]["gap_Hz"],
            "safe_gap_Hz": h1["bloch_summary"]["safe_interval"]["f_Hz"],
            "verdict": h1["session_calls"]["certify"]["verdict"],
            "mass_reduction_vs_PA12_2m_factor": float(
                pa12_2m["mass"]["block_6x6x6"]["extrapolated_kg"]
                / h1["block_6x6x6"]["mass"]["block_6x6x6_kg"]["extrapolated"]
            ),
            "linear_size_reduction_vs_PA12_2m_factor": 12.0 / 0.30,
        },
        "H2_custom_elastomer_nu045": {
            "c_t_m_per_s": h2["material"]["c_t_m_per_s"],
            "cell_size_mm": 50.0,
            "block_edge_m": 0.30,
            "block_mass_kg": h2["block_6x6x6"]["mass"]["block_6x6x6_kg"]["extrapolated"],
            "E100_guarded_MPa": h2["static_summary"]["E100"]["lower_MPa"],
            "k_block_FE_kN_per_mm": h2["block_6x6x6"]["homogenized_fe_m8"]["worst"]["k_kN_per_mm"],
            "k_uniax_kN_per_mm": h2["block_6x6x6"]["uniaxial_estimate"]["k_kN_per_mm"],
            "req_gap_Hz": h2["request"]["gap_Hz"],
            "safe_gap_Hz": h2["bloch_summary"]["safe_interval"]["f_Hz"],
            "verdict": h2["session_calls"]["certify"]["verdict"],
            "mass_reduction_vs_PA12_2m_factor": float(
                pa12_2m["mass"]["block_6x6x6"]["extrapolated_kg"]
                / h2["block_6x6x6"]["mass"]["block_6x6x6_kg"]["extrapolated"]
            ),
            "linear_size_reduction_vs_PA12_2m_factor": 12.0 / 0.30,
        },
        "scaling_ratios_H1_vs_PA12": {
            "note": (
                "PA12 scaled targets 115.0-149.5 Hz whereas H1/H2 target 250-350 Hz (different target "
                "frequency intervals). At fixed dimensionless geometry and Poisson ratio, c_t scales as "
                "sqrt(E_s / rho_s), frequency scales as c_t / a, effective modulus E100 scales linearly "
                "with E_s, and six-cell block axial stiffness k_block scales with E_s * a."
            ),
            "E_s_ratio_PA12_over_custom": float(1.70e9 / 15.0e6),
            "rho_s_ratio_custom_over_PA12": float(3000.0 / 1010.0),
            "c_t_ratio_PA12_over_H1": float(t11["baseline"]["c_t_m_per_s"] / h1["material"]["c_t_m_per_s"]),
            "cell_size_ratio_H1_over_PA12_20mm": 50.0 / 20.0,
            "cell_size_ratio_PA12_2m_over_H1": 2000.0 / 50.0,
            "E100_guarded_ratio_PA12_over_H1": float(
                pa12_20mm["effective_moduli_guarded_lower"]["E100_MPa"]
                / h1["static_summary"]["E100"]["lower_MPa"]
            ),
            "k_block_FE_ratio_PA12_20mm_over_H1": float(
                pa12_20mm["homogenized_6x6x6_m8"]["worst"]["k_kN_per_mm"]
                / h1["block_6x6x6"]["homogenized_fe_m8"]["worst"]["k_kN_per_mm"]
            ),
            "k_block_FE_ratio_PA12_2m_over_H1": float(
                pa12_2m["homogenized_6x6x6_m8"]["worst"]["k_kN_per_mm"]
                / h1["block_6x6x6"]["homogenized_fe_m8"]["worst"]["k_kN_per_mm"]
            ),
            "different_target_frequency_intervals": True,
        },
    }

    results = {
        "task_id": "X0_4",
        "serves": ["R4.1"],
        "isolation": {
            "amm_code_root": str(X01_CODE),
            "n_amm_modules_verified": len(_amm_paths),
            "all_under_x01_frozen": True,
        },
        "part1_s13_1_label_audit": part1,
        "part2_custom_hz_demo": part2,
        "comparison_table": comparison,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
    }

    out_path = TASK_DIR / "x04_results.json"
    save_json(out_path, results)
    log(f"Wrote {out_path} in {results['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
