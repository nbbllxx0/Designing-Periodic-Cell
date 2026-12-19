"""Breakpoint-aligned conforming Q2 hexahedral mesh builder and geometric auditor for exact cube-and-bars cells.

Strictly independent of `amm/`. Reuses the T01-qualified `skfem_bloch` backend in read-only mode.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np

T01_DIR = Path(__file__).resolve().parents[1] / "T01"
if str(T01_DIR) not in sys.path:
    sys.path.insert(0, str(T01_DIR))

import skfem_bloch as sb  # noqa: E402


def cube_bars_exact_volume(c: float, w: float) -> float:
    """Exact analytic solid volume fraction of cube_bars(c, w) on [0, 1]^3."""
    return float(c**3 + 3.0 * (1.0 - c) * (w**2))


def cube_bars_breakpoints(c: float, w: float) -> np.ndarray:
    """Exact sorted 1D geometric breakpoints on [0, 1] for centered cube_bars(c, w)."""
    b = np.array(
        [
            0.0,
            0.5 * (1.0 - c),
            0.5 * (1.0 - w),
            0.5 * (1.0 + w),
            0.5 * (1.0 + c),
            1.0,
        ],
        dtype=np.float64,
    )
    if not np.all(np.diff(b) > 0):
        raise ValueError(f"Invalid cube_bars parameters (c={c}, w={w}): breakpoints not strictly increasing: {b}")
    return b


def build_cube_bars_grid(
    c: float,
    w: float,
    m_bar: int,
    m_stub: int | None = None,
    m_wing: int | None = None,
    shift_mode: str = "canonical",
) -> dict[str, Any]:
    """Build exact breakpoint-aligned 1D axes and 3D solid mask for cube_bars(c, w).

    Default controlled self-similar family:
      m_stub = 2 * m_bar, m_wing = m_bar, m_bar = m_bar
    so core has m_core = 2 * m_wing + m_bar = 3 * m_bar elements per axis, and every
    geometric spacing scales strictly as 1 / m_bar.

    shift_mode:
      - 'canonical': centered at (0.5, 0.5, 0.5). Solid crosses only the 6 faces (bar ends).
      - 'all_wraps': periodically shifted by an exact canonical mesh node strictly inside both the
        solid core and bar, s = bp[2] + (m_bar // 2) * (w / m_bar) (s = 0.5 for even m_bar;
        s = 0.5 - w / (2 * m_bar) for odd m_bar), so all 7 non-zero periodic wrap classes
        (3 faces, 3 edges, 1 corner) are populated with exact symmetric boundary bijection while
        preserving the exact discrete space.
    """
    m_bar = int(m_bar)
    m_stub = int(2 * m_bar if m_stub is None else m_stub)
    m_wing = int(m_bar if m_wing is None else m_wing)
    if min(m_bar, m_stub, m_wing) < 1:
        raise ValueError(f"Segment counts must be >= 1, got {(m_stub, m_wing, m_bar)}")

    bp = cube_bars_breakpoints(c, w)
    seg_counts = [m_stub, m_wing, m_bar, m_wing, m_stub]
    pts = [0.0]
    for a, b, cnt in zip(bp[:-1], bp[1:], seg_counts):
        pts.extend(np.linspace(a, b, cnt + 1)[1:].tolist())
    ax_can = np.asarray(pts, dtype=np.float64)
    ax_can[0] = 0.0
    ax_can[-1] = 1.0

    # Verify exact breakpoint alignment
    bp_err = float(max(np.min(np.abs(ax_can - bv)) for bv in bp))
    if bp_err > 1e-14:
        raise RuntimeError(f"Breakpoint alignment error {bp_err} > 1e-14")

    # Classify each 1D cell index into stub / wing / bar
    n1 = len(ax_can) - 1
    ctr = 0.5 * (ax_can[:-1] + ax_can[1:])
    in_core_1d = (ctr > bp[1]) & (ctr < bp[4])
    in_bar_1d = (ctr > bp[2]) & (ctr < bp[3])

    core_mask = in_core_1d[:, None, None] & in_core_1d[None, :, None] & in_core_1d[None, None, :]
    bar_x = in_bar_1d[None, :, None] & in_bar_1d[None, None, :]
    bar_y = in_bar_1d[:, None, None] & in_bar_1d[None, None, :]
    bar_z = in_bar_1d[:, None, None] & in_bar_1d[None, :, None]
    bars_mask = np.broadcast_to(bar_x, (n1, n1, n1)) | np.broadcast_to(bar_y, (n1, n1, n1)) | np.broadcast_to(bar_z, (n1, n1, n1))
    solid_can = core_mask | bars_mask
    stubs_only_mask = solid_can & (~core_mask)

    if shift_mode == "canonical":
        ax = ax_can
        solid = solid_can
        core_m = core_mask
        stubs_m = stubs_only_mask
        shift_val = 0.0
        shift_idx = 0
    elif shift_mode == "all_wraps":
        # Pick an exact canonical mesh node strictly inside BOTH the solid core AND the bar:
        #   bp[2] + (m_bar // 2) * (w / m_bar)
        #   - even m_bar (2, 4, 6) -> 0.5 (exact cell center, preserving cubic reflection symmetry)
        #   - odd  m_bar (3, 5)    -> 0.5 - h_bar/2 (strictly inside bar and core, avoiding bar-wall cut)
        # This ensures all 7 non-zero wraps (3 faces, 3 edges, 1 corner) are populated AND exact
        # symmetric boundary bijection holds on every face/edge/corner.
        target_s = float(bp[2] + (m_bar // 2) * (w / m_bar))
        dists = np.abs(ax_can - target_s)
        shift_idx = int(np.argmin(dists))
        if dists[shift_idx] > 1e-14:
            raise RuntimeError(f"Shift target {target_s} is not an exact mesh node (min dist {dists[shift_idx]})")
        shift_val = float(ax_can[shift_idx])
        dh_can = np.diff(ax_can)
        dh_s = np.roll(dh_can, -shift_idx)
        ax = np.concatenate([[0.0], np.cumsum(dh_s)])
        ax[0] = 0.0
        ax[-1] = 1.0
        solid = np.roll(np.roll(np.roll(solid_can, -shift_idx, axis=0), -shift_idx, axis=1), -shift_idx, axis=2)
        core_m = np.roll(np.roll(np.roll(core_mask, -shift_idx, axis=0), -shift_idx, axis=1), -shift_idx, axis=2)
        stubs_m = np.roll(np.roll(np.roll(stubs_only_mask, -shift_idx, axis=0), -shift_idx, axis=1), -shift_idx, axis=2)
    else:
        raise ValueError(f"Unknown shift_mode: {shift_mode}")

    # Exact spacing and volume metrics computed directly on the solid elements
    dh = np.diff(ax)
    DX, DY, DZ = np.meshgrid(dh, dh, dh, indexing="ij")
    vols = DX * DY * DZ
    diags = np.sqrt(DX**2 + DY**2 + DZ**2)

    solid_vols = vols[solid]
    solid_diags = diags[solid]
    core_vols = vols[core_m]
    stub_vols = vols[stubs_m]

    v_mesh = float(np.sum(solid_vols))
    v_exact = cube_bars_exact_volume(c, w)
    v_core_mesh = float(np.sum(core_vols))
    v_stubs_mesh = float(np.sum(stub_vols))

    L_stub = 0.5 * (1.0 - c)
    L_wing = 0.5 * (c - w)
    L_bar = w
    h_bar = L_bar / m_bar
    h_stub = L_stub / m_stub
    h_wing = L_wing / m_wing
    h_min = float(np.min(dh))
    h_max = float(np.max(dh))
    h_diag_max = float(np.max(solid_diags))
    h_diag_min = float(np.min(solid_diags))
    h_diag_rms = float(np.sqrt(np.sum(solid_vols * (solid_diags**2)) / v_mesh))
    h_vol_mean = float((v_mesh / int(np.sum(solid))) ** (1.0 / 3.0))
    h_core_vol_mean = float((v_core_mesh / int(np.sum(core_m))) ** (1.0 / 3.0))
    h_stub_vol_mean = float((v_stubs_mesh / int(np.sum(stubs_m))) ** (1.0 / 3.0))

    # Element-wise aspect ratio across all solid elements
    side_max = np.maximum(np.maximum(DX[solid], DY[solid]), DZ[solid])
    side_min = np.minimum(np.minimum(DX[solid], DY[solid]), DZ[solid])
    ar_all = side_max / side_min
    ar_stub_max = float(
        np.max(
            np.maximum(np.maximum(DX[stubs_m], DY[stubs_m]), DZ[stubs_m])
            / np.minimum(np.minimum(DX[stubs_m], DY[stubs_m]), DZ[stubs_m])
        )
    )
    ar_core_max = float(
        np.max(
            np.maximum(np.maximum(DX[core_m], DY[core_m]), DZ[core_m])
            / np.minimum(np.minimum(DX[core_m], DY[core_m]), DZ[core_m])
        )
    )

    m_core = 2 * m_wing + m_bar
    spacings = {
        "m_bar": m_bar,
        "m_stub": m_stub,
        "m_wing": m_wing,
        "m_core_per_axis": m_core,
        "cells_per_axis_full_grid": int(n1),
        "n_elements_total": int(np.sum(solid)),
        "n_elements_core": int(np.sum(core_m)),
        "n_elements_bar_stubs": int(np.sum(stubs_m)),
        "h_bar": float(h_bar),
        "h_stub": float(h_stub),
        "h_wing": float(h_wing),
        "h_min": h_min,
        "h_max": h_max,
        "h_diag_min": h_diag_min,
        "h_diag_max": h_diag_max,
        "h_diag_rms": h_diag_rms,
        "h_vol_mean": h_vol_mean,
        "h_core_vol_mean": h_core_vol_mean,
        "h_stub_vol_mean": h_stub_vol_mean,
        "aspect_ratio_max_solid": float(np.max(ar_all)),
        "aspect_ratio_max_bar_stub": ar_stub_max,
        "aspect_ratio_max_core": ar_core_max,
        "breakpoint_alignment_max_err": bp_err,
        "volume_mesh": v_mesh,
        "volume_exact": v_exact,
        "volume_abs_err": float(abs(v_mesh - v_exact)),
        "volume_core_exact": float(c**3),
        "volume_core_mesh": v_core_mesh,
        "volume_stubs_exact": float(3.0 * (1.0 - c) * (w**2)),
        "volume_stubs_mesh": v_stubs_mesh,
        "shift_mode": shift_mode,
        "shift_coord": shift_val,
        "shift_axis_index": shift_idx,
    }
    return {
        "axes": ax,
        "solid_mask": solid,
        "spacings": spacings,
    }


def make_cube_bars_mesh(
    c: float,
    w: float,
    m_bar: int,
    m_stub: int | None = None,
    m_wing: int | None = None,
    shift_mode: str = "canonical",
) -> tuple[Any, dict[str, Any]]:
    """Construct the conforming scikit-fem MeshHex of solid elements plus full spacing audit."""
    grid = build_cube_bars_grid(c, w, m_bar, m_stub=m_stub, m_wing=m_wing, shift_mode=shift_mode)
    mesh = sb.make_graded_hex_mesh(grid["axes"], solid_mask=grid["solid_mask"])
    assert int(mesh.nelements) == int(grid["spacings"]["n_elements_total"])
    return mesh, grid["spacings"]


def audit_floquet_phases(pairing: sb.PeriodicPairing, k: np.ndarray) -> dict[str, Any]:
    """Verify every face, edge, and corner wrap entry in the Floquet prolongation matrix P(k)."""
    k_arr = np.asarray(k, dtype=np.float64)
    P = pairing.prolongation(k_arr)
    P_dok = P.todok()

    wrap_classes: dict[str, str] = {
        "w100": "face",
        "w010": "face",
        "w001": "face",
        "w110": "edge",
        "w101": "edge",
        "w011": "edge",
        "w111": "corner",
    }

    per_wrap: dict[str, Any] = {}
    max_phase_err = 0.0
    total_slaves_checked = 0
    active_wraps: list[str] = []

    for w in itertools.product((0, 1), repeat=3):
        if not any(w):
            continue
        w_arr = np.asarray(w, dtype=np.int8)
        key = f"w{w[0]}{w[1]}{w[2]}"
        expected = complex(np.exp(1j * float(w_arr.astype(np.float64) @ k_arr)))
        idx = np.flatnonzero(np.all(pairing.slave_wraps == w_arr, axis=1))
        cnt = int(len(idx))
        if cnt == 0:
            per_wrap[key] = {
                "kind": wrap_classes[key],
                "slave_dofs": 0,
                "expected_phase_re": float(expected.real),
                "expected_phase_im": float(expected.imag),
                "max_abs_err": 0.0,
            }
            continue
        active_wraps.append(key)
        s_dofs = pairing.slave_dofs[idx]
        m_reds = pairing.slave_master_red[idx]
        errs = [abs(complex(P_dok[int(sd), int(mr)]) - expected) for sd, mr in zip(s_dofs, m_reds)]
        w_err = float(max(errs))
        max_phase_err = max(max_phase_err, w_err)
        total_slaves_checked += cnt
        per_wrap[key] = {
            "kind": wrap_classes[key],
            "slave_dofs": cnt,
            "expected_phase_re": float(expected.real),
            "expected_phase_im": float(expected.imag),
            "max_abs_err": w_err,
        }

    # Also verify every master row has exact +1.0 on (master_dof, red_idx) and P has exact nnz = N_unc
    n_master_checked = pairing.n_reduced
    nnz_expected = pairing.n_unconstrained
    nnz_actual = int(P.nnz)
    master_max_err = float(
        max(abs(complex(P_dok[int(md), int(ri)]) - 1.0) for ri, md in enumerate(pairing.master_dofs))
    )

    return {
        "active_wraps": active_wraps,
        "n_active_wraps": len(active_wraps),
        "all_7_wraps_active": len(active_wraps) == 7,
        "total_slaves_checked": int(total_slaves_checked),
        "n_masters_checked": int(n_master_checked),
        "nnz_P_actual": nnz_actual,
        "nnz_P_expected": int(nnz_expected),
        "nnz_match": bool(nnz_actual == nnz_expected),
        "master_identity_max_abs_err": master_max_err,
        "slave_phase_max_abs_err": float(max_phase_err),
        "per_wrap": per_wrap,
    }


def analytic_q2_dof_counts(m_bar: int, m_stub: int | None = None, m_wing: int | None = None) -> dict[str, int]:
    """Exact closed-form Q2 element and reduced periodic DOF counts for cube_bars(c, w) (independent of c, w)."""
    m_bar = int(m_bar)
    m_stub = int(2 * m_bar if m_stub is None else m_stub)
    m_wing = int(m_bar if m_wing is None else m_wing)
    m_core = 2 * m_wing + m_bar
    ne_core = m_core**3
    ne_stubs = 6 * m_stub * (m_bar**2)
    ne_total = ne_core + ne_stubs
    # Scalar Q2 nodes (27-node hexes):
    #   core cube has (2*m_core + 1)^3 nodes
    #   each of 6 stubs adds (2*m_stub) * (2*m_bar + 1)^2 nodes beyond the core face
    #   periodic identification removes 3 opposite bar end faces of (2*m_bar + 1)^2 nodes
    n_nodes_unc = (2 * m_core + 1) ** 3 + 6 * (2 * m_stub) * ((2 * m_bar + 1) ** 2)
    n_nodes_slaves_can = 3 * ((2 * m_bar + 1) ** 2)
    n_nodes_red = n_nodes_unc - n_nodes_slaves_can
    return {
        "m_bar": m_bar,
        "m_stub": m_stub,
        "m_wing": m_wing,
        "m_core": m_core,
        "n_elements_core": int(ne_core),
        "n_elements_bar_stubs": int(ne_stubs),
        "n_elements_total": int(ne_total),
        "n_dofs_unconstrained_canonical": int(3 * n_nodes_unc),
        "n_dofs_slaves_canonical": int(3 * n_nodes_slaves_can),
        "n_dofs_reduced": int(3 * n_nodes_red),
        "n_real2n": int(6 * n_nodes_red),
    }
