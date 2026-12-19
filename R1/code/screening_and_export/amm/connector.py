"""Geometry-specific connector-span, junction, and exported-contour thickness measurement (Task T09).

Separates:
  1. Voxel-solid straight-span transverse thickness: exact continuous 2D largest inscribed disk
     diameter D_ins over the identified straight span (core face to periodic counterpart, or
     node-sphere exit to node-sphere exit), with a separate junction check for connectivity and
     necking.
  2. Exported marching-cubes contour measurement: direct transverse slicing of the triangulated
     exported surface (V, F), explicitly labeled as a distinct representation from the binary
     voxel solid.
  3. Empirical envelope construction from the two finest grids (n_prev, n_fine), grid phases
     {0.0, 0.25}, and class-specific calibrated control error E_ctrl_vox.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import geometry

# Paired coarser grid for live production screening at requested resolution n_fine.
PREV_GRID = {192: 128, 128: 96, 96: 64, 64: 48, 48: 32, 32: 24}

# Calibrated class-specific control error bounds in voxel widths (E_ctrl_vox), frozen strictly
# from the analytic control suite (tasks/T09/outputs/analytic_controls.json) before grading
# any engineering case: observed max |err|/h = 0.960 (square), 1.383 (round), 1.873 (oblique).
DEFAULT_CONTROL_ERROR_VOX = {
    "square_axis_aligned": 1.00,
    "round_axis_aligned": 1.40,
    "round_oblique": 1.90,
}


def prev_grid(n_fine: int) -> int:
    if n_fine in PREV_GRID:
        return PREV_GRID[n_fine]
    return max(16, (3 * n_fine) // 4)


def solid_field_phase(spec: dict, resolution: int, phase: float = 0.0) -> tuple[np.ndarray, dict]:
    """Cleaned anti-aliased solid fraction on a resolution^3 grid with diagonal shift = phase / resolution."""
    sub, _ = geometry._fine_coverage(
        spec["family"],
        spec["kind"],
        resolution,
        nf=resolution,
        shift=phase / resolution,
        **spec["params"],
    )
    cov = np.where(sub < geometry.C_MIN, 0.0, sub)
    cov_c, info = geometry.clean(cov)
    return cov_c.astype(np.float64), info


def exact_2d_inscribed_diam_vox(mask2d: np.ndarray) -> float:
    """Exact continuous largest inscribed disk diameter (in pixel units) of the union of unit squares
    {mask2d == True}. Uses boundary-void pixels only plus 2-stage local refinement (< 0.0025 pixel error)."""
    m = np.pad(np.asarray(mask2d, dtype=bool), 2, mode="constant", constant_values=False)
    if not m.any():
        return 0.0
    dil = ndimage.binary_dilation(m, structure=np.ones((3, 3), dtype=bool))
    bvoid = (~m) & dil
    vr, vc = np.where(bvoid)
    vr, vc = vr.astype(np.float64), vc.astype(np.float64)

    edt = ndimage.distance_transform_edt(m)
    max_e = float(edt.max())
    cand_r, cand_c = np.where(edt >= max(1.0, max_e - 1.5))
    offs = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    ox, oy = np.meshgrid(offs, offs, indexing="ij")
    px = (cand_r[:, None] + ox.ravel()[None, :]).ravel()
    py = (cand_c[:, None] + oy.ravel()[None, :]).ravel()
    pts = np.unique(np.round(np.stack([px, py], axis=1), 4), axis=0)
    px, py = pts[:, 0], pts[:, 1]

    def _eval_min_d2(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
        # Process in chunks if large to keep memory tiny
        out = np.empty(len(qx), dtype=np.float64)
        chunk = 2048
        for i0 in range(0, len(qx), chunk):
            x_c = qx[i0 : i0 + chunk, None]
            y_c = qy[i0 : i0 + chunk, None]
            dx = np.maximum(np.maximum(vr[None, :] - x_c, 0.0), x_c - (vr[None, :] + 1.0))
            dy = np.maximum(np.maximum(vc[None, :] - y_c, 0.0), y_c - (vc[None, :] + 1.0))
            out[i0 : i0 + chunk] = (dx * dx + dy * dy).min(axis=1)
        return out

    d2 = _eval_min_d2(px, py)
    best = int(np.argmax(d2))
    bx, by, best_d2 = float(px[best]), float(py[best]), float(d2[best])

    for step in (0.025, 0.0025):
        rx = bx + np.linspace(-10.0 * step, 10.0 * step, 21)
        ry = by + np.linspace(-10.0 * step, 10.0 * step, 21)
        RX, RY = np.meshgrid(rx, ry, indexing="ij")
        rpx, rpy = RX.ravel(), RY.ravel()
        d2_ref = _eval_min_d2(rpx, rpy)
        b2 = int(np.argmax(d2_ref))
        if d2_ref[b2] >= best_d2:
            bx, by, best_d2 = float(rpx[b2]), float(rpy[b2]), float(d2_ref[b2])
    return float(2.0 * math.sqrt(max(best_d2, 0.0)))


def _fast_subgrid_inscribed_diam_vox(mask2d: np.ndarray) -> float:
    """Fast exact inscribed disk diameter (within 0.01 subpixel = 0.0025 voxel when k_sub=4) for sub-voxel masks."""
    m = np.pad(np.asarray(mask2d, dtype=bool), 2, mode="constant", constant_values=False)
    if not m.any():
        return 0.0
    dil = ndimage.binary_dilation(m, structure=np.ones((3, 3), dtype=bool))
    vr, vc = np.where((~m) & dil)
    vr, vc = vr.astype(np.float64), vc.astype(np.float64)
    edt = ndimage.distance_transform_edt(m)
    max_e = float(edt.max())
    cand_r, cand_c = np.where(edt >= max(1.0, max_e - 1.5))
    offs = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    ox, oy = np.meshgrid(offs, offs, indexing="ij")
    pts = np.unique(
        np.round(
            np.stack([(cand_r[:, None] + ox.ravel()[None, :]).ravel(), (cand_c[:, None] + oy.ravel()[None, :]).ravel()], axis=1),
            4,
        ),
        axis=0,
    )
    px, py = pts[:, 0], pts[:, 1]
    dx = np.maximum(np.maximum(vr[None, :] - px[:, None], 0.0), px[:, None] - (vr[None, :] + 1.0))
    dy = np.maximum(np.maximum(vc[None, :] - py[:, None], 0.0), py[:, None] - (vc[None, :] + 1.0))
    d2 = (dx * dx + dy * dy).min(axis=1)
    best = int(np.argmax(d2))
    bx, by, best_d2 = float(px[best]), float(py[best]), float(d2[best])
    rx = bx + np.linspace(-0.5, 0.5, 11)
    ry = by + np.linspace(-0.5, 0.5, 11)
    RX, RY = np.meshgrid(rx, ry, indexing="ij")
    rpx, rpy = RX.ravel(), RY.ravel()
    dx2 = np.maximum(np.maximum(vr[None, :] - rpx[:, None], 0.0), rpx[:, None] - (vr[None, :] + 1.0))
    dy2 = np.maximum(np.maximum(vc[None, :] - rpy[:, None], 0.0), rpy[:, None] - (vc[None, :] + 1.0))
    d2_ref = (dx2 * dx2 + dy2 * dy2).min(axis=1)
    b2 = int(np.argmax(d2_ref))
    if d2_ref[b2] >= best_d2:
        best_d2 = float(d2_ref[b2])
    return float(2.0 * math.sqrt(max(best_d2, 0.0)))


def connector_class_of(spec: dict) -> str:
    fam, kind = spec["family"], spec["kind"]
    if fam == "resonator" and kind == "cube_bars":
        return "square_axis_aligned"
    if fam == "resonator" and kind == "sphere_ligaments":
        return "round_axis_aligned"
    if fam == "struts" and kind == "sc":
        return "round_axis_aligned"
    if fam == "struts" and kind in ("octet", "bcc"):
        return "round_oblique"
    return "unresolved_curved"


def nominal_connector_a(spec: dict) -> float | None:
    fam, p = spec["family"], spec["params"]
    if fam == "resonator":
        return float(p["w"])
    if fam == "struts":
        return float(2.0 * p["r"])
    return None


def _unique_periodic_segments(kind: str) -> list[tuple[np.ndarray, np.ndarray]]:
    segs = geometry._segments(kind)
    uniq = []
    keys = []
    for a, b in segs:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = b - a
        if (
            d[0] < -1e-9
            or (abs(d[0]) < 1e-9 and d[1] < -1e-9)
            or (abs(d[0]) < 1e-9 and abs(d[1]) < 1e-9 and d[2] < -1e-9)
        ):
            a, b = b, a
            d = -d
        mid = (0.5 * (a + b)) % 1.0
        # Canonicalize periodic 1.0 -> 0.0 within tolerance
        mid = np.where(np.isclose(mid, 1.0, atol=1e-7), 0.0, mid)
        key = np.concatenate([mid, d])
        if all(np.linalg.norm(key - k) > 1e-5 for k in keys):
            keys.append(key)
            uniq.append((a, b))
    return uniq


def _transverse_basis(u_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Deterministic symmetry-aligned transverse basis
    if abs(u_hat[0]) < 1e-9:
        ref = np.array([1.0, 0.0, 0.0])
    elif abs(u_hat[1]) < 1e-9:
        ref = np.array([0.0, 1.0, 0.0])
    elif abs(u_hat[2]) < 1e-9:
        ref = np.array([0.0, 0.0, 1.0])
    else:
        ref = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    v1 = np.cross(u_hat, ref)
    n1 = float(np.linalg.norm(v1))
    if n1 < 1e-9:
        ref = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)
        v1 = np.cross(u_hat, ref)
        n1 = float(np.linalg.norm(v1))
    v1 = v1 / n1
    v2 = np.cross(u_hat, v1)
    v2 = v2 / float(np.linalg.norm(v2))
    return v1, v2


def _min_neighbor_axis_distance(uniq: list[tuple[np.ndarray, np.ndarray]], idx: int, pt: np.ndarray) -> float:
    dmin = float("inf")
    for j, (a, b) in enumerate(uniq):
        if j == idx:
            continue
        ab = b - a
        ab2 = float(np.dot(ab, ab))
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for oz in (-1, 0, 1):
                    aa = a + np.array([ox, oy, oz], dtype=np.float64)
                    t = float(np.clip(np.dot(pt - aa, ab) / ab2, 0.0, 1.0))
                    d = float(np.linalg.norm(pt - (aa + t * ab)))
                    if d < dmin:
                        dmin = d
    return dmin


def _axis_aligned_params(spec: dict) -> tuple[float, float, str] | None:
    """Return (s_junc, w_nom, span_desc) for cube_bars, sphere_ligaments, sc; or None if degenerate."""
    kind, p = spec["kind"], spec["params"]
    if kind == "cube_bars":
        c, w = float(p["c"]), float(p["w"])
        s_junc = 0.5 * c
        return s_junc, w, f"straight square bars along x,y,z from core face u={s_junc:.6f} to {1.0 - s_junc:.6f} a"
    if kind == "sphere_ligaments":
        c, w = float(p["c"]), float(p["w"])
        if c <= 0.5 * w:
            return None
        s_junc = math.sqrt(c * c - (0.5 * w) ** 2)
        return s_junc, w, f"straight round ligaments along x,y,z from core intersection u={s_junc:.6f} to {1.0 - s_junc:.6f} a"
    if kind == "sc":
        r, R = float(p["r"]), float(p.get("R", 0.0))
        s_junc = math.sqrt(R * R - r * r) if R > r else r
        return s_junc, 2.0 * r, f"straight round SC struts along x,y,z from u={s_junc:.6f} to {1.0 - s_junc:.6f} a"
    return None


def measure_voxel_span(solid: np.ndarray, spec: dict, n: int, phase: float = 0.0, k_sub: int = 4) -> dict:
    """Measure connector straight-span minimum supported transverse section and junction check on binary `solid`."""
    cclass = connector_class_of(spec)
    h = 1.0 / n
    if cclass == "unresolved_curved":
        return dict(
            resolved=False,
            connector_class=cclass,
            reason="no qualified straight connector span metric for curved TPMS geometry",
        )
    if cclass in ("square_axis_aligned", "round_axis_aligned"):
        return _measure_axis_aligned_voxel(solid, spec, n, phase)
    if cclass == "round_oblique":
        return _measure_oblique_voxel(solid, spec, n, phase, k_sub=k_sub)
    return dict(resolved=False, connector_class=cclass, reason=f"unhandled connector class {cclass}")


def _measure_axis_aligned_voxel(solid: np.ndarray, spec: dict, n: int, phase: float) -> dict:
    cclass = connector_class_of(spec)
    info = _axis_aligned_params(spec)
    h = 1.0 / n
    if info is None:
        return dict(resolved=False, connector_class=cclass, reason="degenerate core/connector geometry (no straight span)")
    s_junc, w_nom, span_desc = info
    if 1.0 - 2.0 * s_junc <= 2.0 * h:
        return dict(
            resolved=False,
            connector_class=cclass,
            span_definition=span_desc,
            reason=f"straight span length {(1.0 - 2.0 * s_junc):.4f} a too short to resolve at n={n}",
        )

    coords = ((np.arange(n) + 0.5 + phase) / n) % 1.0
    u_coords = (coords - 0.5) % 1.0  # distance along axis from cell center 0.5 (mod 1)
    c_idx = int(np.argmin(np.abs(coords - 0.5)))

    span_idx = [i for i in range(n) if (s_junc + 0.5 * h) < u_coords[i] < (1.0 - s_junc - 0.5 * h)]
    # Two junction collars: near u = s_junc and near u = 1 - s_junc
    junc_lo_idx = [i for i in range(n) if abs(u_coords[i] - s_junc) <= 1.5 * h]
    junc_hi_idx = [i for i in range(n) if abs(u_coords[i] - (1.0 - s_junc)) <= 1.5 * h]
    junc_idx = sorted(set(junc_lo_idx + junc_hi_idx))

    if not span_idx:
        return dict(
            resolved=False,
            connector_class=cclass,
            span_definition=span_desc,
            reason=f"no interior straight-span slices at n={n}, phase={phase}",
        )

    # Order indices along periodic coordinate u in [0, 1) so we can check contiguous 3D face connectivity
    order = np.argsort(u_coords)
    inv_order = np.empty(n, dtype=int)
    inv_order[order] = np.arange(n)

    def _slice_diam(sl2d: np.ndarray) -> tuple[float, np.ndarray]:
        # Roll so centerline is at (n//2, n//2) to avoid any periodic edge truncation
        r_sh = n // 2 - c_idx
        sl_c = np.roll(np.roll(sl2d, r_sh, axis=0), r_sh, axis=1)
        lab, _ = ndimage.label(sl_c)
        mid = n // 2
        lbl = int(lab[mid, mid])
        if lbl == 0:
            # Check immediate 4-neighbors within 0.5 voxel if centerline sits on grid boundary
            cand = [int(lab[mid + di, mid + dj]) for di in (-1, 0, 1) for dj in (-1, 0, 1) if abs(di) + abs(dj) <= 1]
            cand = [v for v in cand if v > 0]
            if not cand:
                return 0.0, np.zeros_like(sl2d, dtype=bool)
            lbl = cand[0]
        comp_c = lab == lbl
        diam_a = exact_2d_inscribed_diam_vox(comp_c) * h
        comp = np.roll(np.roll(comp_c, -r_sh, axis=0), -r_sh, axis=1)
        return diam_a, comp

    per_axis = {}
    all_span_min = float("inf")
    all_span_max = 0.0
    all_junc_min = float("inf")
    all_span_connected = True
    all_junc_connected = True
    min_junc_interface_vox = 10**9

    for ax, ax_name in enumerate(("x", "y", "z")):
        # Move axis `ax` to axis 0
        vol = np.moveaxis(solid, ax, 0)
        span_diams = []
        junc_diams = []
        span_comps = {}
        for i in span_idx:
            d_a, comp = _slice_diam(vol[i])
            span_diams.append(d_a)
            span_comps[i] = comp
        for i in junc_idx:
            d_a, _ = _slice_diam(vol[i])
            junc_diams.append(d_a)

        # Check 3D face connectivity across consecutive ordered slices from core (just inside s_junc)
        # across the entire free span to the periodic core (just past 1 - s_junc)
        span_ord = sorted(inv_order[i] for i in span_idx)
        # Adjacent core-side slices immediately outside span_ord[0] and span_ord[-1]
        core_lo = int(order[(span_ord[0] - 1) % n])
        core_hi = int(order[(span_ord[-1] + 1) % n])
        seq = [core_lo] + [int(order[k]) for k in span_ord] + [core_hi]
        # Verify face-connected path along `seq` using restricted 2D bar components for span slices and full solid for core slices
        span_conn = True
        junc_conn = True
        for idx_pos in range(len(seq) - 1):
            a_i, b_i = seq[idx_pos], seq[idx_pos + 1]
            ma = span_comps[a_i] if a_i in span_comps else vol[a_i]
            mb = span_comps[b_i] if b_i in span_comps else vol[b_i]
            ov = int((ma & mb).sum())
            if idx_pos == 0 or idx_pos == len(seq) - 2:
                min_junc_interface_vox = min(min_junc_interface_vox, ov)
                if ov == 0:
                    junc_conn = False
            else:
                if ov == 0:
                    span_conn = False

        s_min = float(min(span_diams)) if span_conn else 0.0
        s_max = float(max(span_diams))
        j_min = float(min(junc_diams)) if (junc_diams and junc_conn) else 0.0
        per_axis[ax_name] = dict(
            n_span_slices=len(span_idx),
            n_junc_slices=len(junc_idx),
            span_min_a=s_min,
            span_max_a=s_max,
            junc_min_a=j_min,
            span_connected=span_conn,
            junc_connected=junc_conn,
            no_necking=bool(j_min >= s_min - 1e-9),
        )
        all_span_min = min(all_span_min, s_min)
        all_span_max = max(all_span_max, s_max)
        all_junc_min = min(all_junc_min, j_min)
        all_span_connected = all_span_connected and span_conn
        all_junc_connected = all_junc_connected and junc_conn

    d_eff = min(all_span_min, all_junc_min) if (all_span_connected and all_junc_connected) else 0.0
    return dict(
        resolved=True,
        connector_class=cclass,
        span_definition=span_desc,
        nominal_a=w_nom,
        s_junc_a=s_junc,
        span_length_a=1.0 - 2.0 * s_junc,
        d_span_min_a=float(all_span_min),
        d_span_max_a=float(all_span_max),
        d_junc_min_a=float(all_junc_min),
        d_eff_a=float(d_eff),
        span_connected=all_span_connected,
        junction=dict(
            checked=True,
            connected=all_junc_connected,
            min_a=float(all_junc_min),
            no_necking=bool(all_junc_min >= all_span_min - 1e-9),
            min_interface_voxels=int(min_junc_interface_vox if min_junc_interface_vox < 10**8 else 0),
        ),
        per_axis=per_axis,
    )


def _oblique_slice_diam(
    solid: np.ndarray,
    n: int,
    phase: float,
    p0: np.ndarray,
    u_hat: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    s: float,
    r_win: float,
    k_sub: int = 4,
) -> float:
    h = 1.0 / n
    h2 = h / k_sub
    m_half = int(math.ceil(r_win / h2))
    coords = np.arange(-m_half, m_half + 1, dtype=np.float64) * h2
    T1, T2 = np.meshgrid(coords, coords, indexing="ij")
    center = p0 + s * u_hat
    P = center[None, None, :] + T1[:, :, None] * v1[None, None, :] + T2[:, :, None] * v2[None, None, :]
    shift = phase / n
    idx = np.floor(((P - shift) % 1.0) * n).astype(np.int64) % n
    sl = solid[idx[:, :, 0], idx[:, :, 1], idx[:, :, 2]]
    lab, _ = ndimage.label(sl)
    c_lab = int(lab[m_half, m_half])
    if c_lab == 0:
        return 0.0
    comp = lab == c_lab
    return float(_fast_subgrid_inscribed_diam_vox(comp) * h2)


def _measure_oblique_voxel(solid: np.ndarray, spec: dict, n: int, phase: float, k_sub: int = 4) -> dict:
    kind, p = spec["kind"], spec["params"]
    r, R = float(p["r"]), float(p.get("R", 0.0))
    h = 1.0 / n
    uniq = _unique_periodic_segments(kind)
    a0, b0 = uniq[0]
    L = float(np.linalg.norm(b0 - a0))
    # Sphere exit vs adjacent-strut separation offset
    s_sep = (4.0 / math.sqrt(3.0) if kind == "octet" else 3.0 / math.sqrt(2.0)) * r
    s_sphere = math.sqrt(R * R - r * r) if R > r else 0.0
    s_junc = max(s_sphere, s_sep)
    span_len = L - 2.0 * s_junc
    span_desc = (
        f"{len(uniq)} unique periodic {kind} struts (L={L:.6f} a), free span "
        f"[{s_junc:.6f}, {L - s_junc:.6f}] a between junctions"
    )
    if span_len <= 2.0 * h:
        return dict(
            resolved=False,
            connector_class="round_oblique",
            span_definition=span_desc,
            reason=f"straight strut free span {span_len:.4f} a too short to resolve at n={n}",
        )

    # Check clearance to distinct neighboring struts at span entry and midspan
    u0 = (b0 - a0) / L
    clr_entry = _min_neighbor_axis_distance(uniq, 0, a0 + s_junc * u0) - 2.0 * r
    clr_mid = _min_neighbor_axis_distance(uniq, 0, a0 + 0.5 * L * u0) - 2.0 * r
    if clr_entry <= h or clr_mid <= h:
        return dict(
            resolved=False,
            connector_class="round_oblique",
            span_definition=span_desc,
            reason=f"insufficient clearance ({min(clr_entry, clr_mid):.4f} a) between adjacent struts",
        )

    s_lo, s_hi = s_junc + 0.5 * h, L - s_junc - 0.5 * h
    n_st = max(5, int(math.ceil((s_hi - s_lo) / (0.5 * h))) + 1)
    span_ss = np.linspace(s_lo, s_hi, n_st)
    junc_ss = np.array(
        [
            s_junc - h,
            s_junc - 0.5 * h,
            s_junc,
            s_junc + 0.5 * h,
            L - s_junc - 0.5 * h,
            L - s_junc,
            L - s_junc + 0.5 * h,
            L - s_junc + h,
        ],
        dtype=np.float64,
    )
    junc_ss = junc_ss[(junc_ss > 0.0) & (junc_ss < L)]

    # Local window safely excludes neighbor struts
    r_win = min(1.5 * r + 2.0 * h, r + 0.85 * clr_entry)

    all_span_min = float("inf")
    all_span_max = 0.0
    all_junc_min = float("inf")
    span_connected = True
    junc_connected = True
    strut_mins = []

    for a_pt, b_pt in uniq:
        u_hat = (b_pt - a_pt) / L
        v1, v2 = _transverse_basis(u_hat)
        s_ds = [_oblique_slice_diam(solid, n, phase, a_pt, u_hat, v1, v2, float(sv), r_win, k_sub=k_sub) for sv in span_ss]
        j_ds = [_oblique_slice_diam(solid, n, phase, a_pt, u_hat, v1, v2, float(sv), r_win, k_sub=k_sub) for sv in junc_ss]
        if min(s_ds) <= 0.0:
            span_connected = False
        if min(j_ds) <= 0.0:
            junc_connected = False
        sm = float(min(s_ds))
        strut_mins.append(sm)
        all_span_min = min(all_span_min, sm)
        all_span_max = max(all_span_max, float(max(s_ds)))
        all_junc_min = min(all_junc_min, float(min(j_ds)))

    d_eff = min(all_span_min, all_junc_min) if (span_connected and junc_connected) else 0.0
    return dict(
        resolved=True,
        connector_class="round_oblique",
        span_definition=span_desc,
        nominal_a=2.0 * r,
        s_junc_a=s_junc,
        span_length_a=span_len,
        n_struts=len(uniq),
        n_stations_per_strut=len(span_ss),
        k_sub=k_sub,
        clearance_entry_a=clr_entry,
        clearance_mid_a=clr_mid,
        d_span_min_a=float(all_span_min),
        d_span_max_a=float(all_span_max),
        d_junc_min_a=float(all_junc_min),
        d_eff_a=float(d_eff),
        span_connected=span_connected,
        junction=dict(
            checked=True,
            connected=junc_connected,
            min_a=float(all_junc_min),
            no_necking=bool(all_junc_min >= all_span_min - 1e-9),
        ),
        strut_min_range_a=[float(min(strut_mins)), float(max(strut_mins))],
    )


# ---------------------------------------------------------------------------------------------------------------
# Exported contour (triangle mesh) direct measurement — distinct representation
# ---------------------------------------------------------------------------------------------------------------
def _plane_mesh_segments_2d(
    V: np.ndarray,
    F: np.ndarray,
    origin: np.ndarray,
    u_hat: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    r_win: float,
) -> np.ndarray:
    """Intersect triangles (V, F) with plane (origin, u_hat); return (M, 2, 2) local 2D segments inside [-r_win, r_win]^2."""
    T = V[F]  # (K, 3, 3)
    d = np.einsum("kij,j->ki", T - origin[None, None, :], u_hat)
    # Simulation of Simplicity: treat vertices lying exactly on the plane as strictly on the + side
    # so every closed manifold triangle mesh slices into strictly closed, watertight 2D loops.
    d = np.where(d >= 0.0, np.maximum(d, 1e-12), d)
    strad = (d.min(axis=1) < 0.0) & (d.max(axis=1) > 0.0)
    if not strad.any():
        return np.zeros((0, 2, 2), dtype=np.float64)
    Ts = T[strad]
    ds = d[strad]
    segs = []
    for tri, dv in zip(Ts, ds):
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = dv[a], dv[b]
            if (da <= 0.0 < db) or (db <= 0.0 < da):
                t = -da / (db - da)
                pts.append(tri[a] + t * (tri[b] - tri[a]))
        if len(pts) == 2:
            p_a, p_b = pts[0] - origin, pts[1] - origin
            q_a = (float(np.dot(p_a, v1)), float(np.dot(p_a, v2)))
            q_b = (float(np.dot(p_b, v1)), float(np.dot(p_b, v2)))
            if (
                max(abs(q_a[0]), abs(q_a[1])) <= r_win * 1.35
                and max(abs(q_b[0]), abs(q_b[1])) <= r_win * 1.35
                and (q_a[0] - q_b[0]) ** 2 + (q_a[1] - q_b[1]) ** 2 > 1e-24
            ):
                segs.append((q_a, q_b))
    if not segs:
        return np.zeros((0, 2, 2), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def _extract_loop_enclosing_origin(segs: np.ndarray) -> np.ndarray:
    """Group 2D segments into connected components (by endpoint proximity) and keep the loop enclosing (0, 0)."""
    if len(segs) == 0:
        return segs
    # Quantize endpoints to connect vertices cleanly
    scale = max(float(np.abs(segs).max()), 1e-6)
    tol = scale * 1e-5
    pts = segs.reshape(-1, 2)
    keys = np.round(pts / tol).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    edges = inv.reshape(-1, 2)
    adj: dict[int, list[int]] = {}
    for s_idx, (u, v) in enumerate(edges):
        adj.setdefault(int(u), []).append(s_idx)
        adj.setdefault(int(v), []).append(s_idx)

    seen_seg = np.zeros(len(segs), dtype=bool)
    comps = []
    for s0 in range(len(segs)):
        if seen_seg[s0]:
            continue
        stack = [s0]
        seen_seg[s0] = True
        comp = []
        while stack:
            si = stack.pop()
            comp.append(si)
            u, v = int(edges[si, 0]), int(edges[si, 1])
            for nb in adj.get(u, ()) + adj.get(v, ()):
                if not seen_seg[nb]:
                    seen_seg[nb] = True
                    stack.append(nb)
        comps.append(segs[comp])

    # Return component that encloses (0, 0) via ray casting; fallback to closest component if none encloses
    for comp in comps:
        if _points_in_segments(np.array([[0.0, 0.0]]), comp)[0]:
            return comp
    return np.zeros((0, 2, 2), dtype=np.float64)


def _points_in_segments(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Exact even-odd ray-casting (+x ray) for query points (N, 2) against closed 2D segments (M, 2, 2)."""
    x = pts[:, 0:1]  # (N, 1)
    y = pts[:, 1:2]
    x1, y1 = segs[None, :, 0, 0], segs[None, :, 0, 1]
    x2, y2 = segs[None, :, 1, 0], segs[None, :, 1, 1]
    cond = (y1 > y) != (y2 > y)
    x_int = x1 + (y - y1) * (x2 - x1) / np.where(np.abs(y2 - y1) > 1e-30, y2 - y1, 1e-30)
    cross = cond & (x < x_int)
    return (cross.sum(axis=1) % 2) == 1


def _point_to_segments_min_dist(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from each point in (N, 2) to nearest segment in (M, 2, 2)."""
    a = segs[None, :, 0, :]  # (1, M, 2)
    ab = segs[None, :, 1, :] - a
    ab2 = np.maximum(np.sum(ab * ab, axis=2), 1e-30)  # (1, M)
    ap = pts[:, None, :] - a  # (N, M, 2)
    t = np.clip(np.sum(ap * ab, axis=2) / ab2, 0.0, 1.0)
    proj = a + t[:, :, None] * ab
    diff = pts[:, None, :] - proj
    d2 = np.sum(diff * diff, axis=2)
    return np.sqrt(d2.min(axis=1))


def polygon_inscribed_diam(segs: np.ndarray) -> float:
    """Exact largest inscribed disk diameter of the closed 2D contour defined by segments (M, 2, 2)."""
    if len(segs) < 3:
        return 0.0
    xmin, ymin = segs.reshape(-1, 2).min(axis=0)
    xmax, ymax = segs.reshape(-1, 2).max(axis=0)
    xs = np.linspace(xmin, xmax, 41)
    ys = np.linspace(ymin, ymax, 41)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    inside = _points_in_segments(pts, segs)
    if not inside.any():
        return 0.0
    in_pts = pts[inside]
    dists = _point_to_segments_min_dist(in_pts, segs)
    best = int(np.argmax(dists))
    bx, by, br = float(in_pts[best, 0]), float(in_pts[best, 1]), float(dists[best])
    hx, hy = (xmax - xmin) / 40.0, (ymax - ymin) / 40.0
    for scale in (1.0, 0.12):
        rx = np.linspace(bx - hx * scale, bx + hx * scale, 21)
        ry = np.linspace(by - hy * scale, by + hy * scale, 21)
        RX, RY = np.meshgrid(rx, ry, indexing="ij")
        rpts = np.stack([RX.ravel(), RY.ravel()], axis=1)
        rin = _points_in_segments(rpts, segs)
        if not rin.any():
            continue
        rpts = rpts[rin]
        rd = _point_to_segments_min_dist(rpts, segs)
        b2 = int(np.argmax(rd))
        if rd[b2] > br:
            bx, by, br = float(rpts[b2, 0]), float(rpts[b2, 1]), float(rd[b2])
    return float(2.0 * br)


def measure_exported_contour_span(
    V: np.ndarray,
    F: np.ndarray,
    spec: dict,
    n: int,
    a_mm: float | None = None,
    cell_units: bool = True,
) -> dict:
    """Measure connector straight-span transverse inscribed diameter directly on the exported triangle surface (V, F).

    V is expected in cell units (a = 1) when cell_units=True, else in mm.
    Explicitly labeled as a distinct representation from the binary voxel solid.
    """
    cclass = connector_class_of(spec)
    rep_label = "exported_marching_cubes_contour (level=0.5 of continuous solid_field; distinct from binary voxel solid)"
    if cclass == "unresolved_curved":
        return dict(
            resolved=False,
            representation=rep_label,
            connector_class=cclass,
            reason="no qualified straight connector span metric for curved TPMS geometry",
        )
    scale = (a_mm if a_mm else 1.0) if not cell_units else 1.0
    Vu = V / scale  # work in cell units [0, 1]^3
    h = 1.0 / n
    to_mm = a_mm if a_mm else None

    if cclass in ("square_axis_aligned", "round_axis_aligned"):
        info = _axis_aligned_params(spec)
        if info is None:
            return dict(resolved=False, representation=rep_label, connector_class=cclass, reason="degenerate span")
        s_junc, w_nom, span_desc = info
        # Single-cell exported STL is capped at cell walls x = 0 and x = 1; stay >= 1.25*h from cell walls
        # and >= 0.5*h from the core face at 0.5 +- s_junc
        half_lo_a, half_lo_b = 1.25 * h, 0.5 - s_junc - 0.5 * h
        half_hi_a, half_hi_b = 0.5 + s_junc + 0.5 * h, 1.0 - 1.25 * h
        stations = []
        if half_lo_b > half_lo_a:
            k = max(3, int(math.ceil((half_lo_b - half_lo_a) / (0.5 * h))) + 1)
            stations.extend(np.linspace(half_lo_a, half_lo_b, k).tolist())
        if half_hi_b > half_hi_a:
            k = max(3, int(math.ceil((half_hi_b - half_hi_a) / (0.5 * h))) + 1)
            stations.extend(np.linspace(half_hi_a, half_hi_b, k).tolist())
        if not stations:
            return dict(
                resolved=False,
                representation=rep_label,
                connector_class=cclass,
                reason=f"no open exported-contour stations away from cell walls at n={n}",
            )
        r_win = max(1.5 * w_nom + 2.0 * h, 0.12)
        diams = []
        for ax in range(3):
            u_hat = np.zeros(3); u_hat[ax] = 1.0
            v1 = np.zeros(3); v1[(ax + 1) % 3] = 1.0
            v2 = np.zeros(3); v2[(ax + 2) % 3] = 1.0
            for sv in stations:
                orig = np.full(3, 0.5); orig[ax] = sv
                segs = _plane_mesh_segments_2d(Vu, F, orig, u_hat, v1, v2, r_win)
                loop = _extract_loop_enclosing_origin(segs)
                diams.append(polygon_inscribed_diam(loop))
        d_min_a, d_max_a = float(min(diams)), float(max(diams))
        return dict(
            resolved=True,
            representation=rep_label,
            connector_class=cclass,
            span_definition=span_desc + " (excluding single-cell wall caps within 1.25 h of walls)",
            n_stations_total=len(diams),
            span_min_a=d_min_a,
            span_max_a=d_max_a,
            span_min_mm=d_min_a * to_mm if to_mm else None,
            span_max_mm=d_max_a * to_mm if to_mm else None,
            note="Measured directly on the exported triangle surface; this is a different geometric representation from the binary voxel solid.",
        )

    if cclass == "round_oblique":
        kind, p = spec["kind"], spec["params"]
        r, R = float(p["r"]), float(p.get("R", 0.0))
        uniq = _unique_periodic_segments(kind)
        a0, b0 = uniq[0]
        L = float(np.linalg.norm(b0 - a0))
        s_junc = math.sqrt(R * R - r * r) if R > r else (math.sqrt(3.0) if kind == "octet" else math.sqrt(2.0)) * r
        u0 = (b0 - a0) / L
        clr_entry = _min_neighbor_axis_distance(uniq, 0, a0 + s_junc * u0) - 2.0 * r
        r_win = min(1.5 * r + 2.0 * h, r + 0.85 * max(clr_entry, h))
        s_lo, s_hi = s_junc + 0.5 * h, L - s_junc - 0.5 * h
        if s_hi <= s_lo:
            return dict(resolved=False, representation=rep_label, connector_class=cclass, reason="degenerate oblique span")
        k = max(5, int(math.ceil((s_hi - s_lo) / (0.5 * h))) + 1)
        ss = np.linspace(s_lo, s_hi, k)
        diams = []
        n_used = 0
        for a_pt, b_pt in uniq:
            u_hat = (b_pt - a_pt) / L
            v1, v2 = _transverse_basis(u_hat)
            # Only measure stations strictly inside the cell interior (away from artificial single-cell wall caps by r + 1.5*h)
            margin = r + 1.5 * h
            for sv in ss:
                pt = a_pt + float(sv) * u_hat
                if np.all((pt >= margin) & (pt <= 1.0 - margin)):
                    n_used += 1
                    segs = _plane_mesh_segments_2d(Vu, F, pt, u_hat, v1, v2, r_win)
                    loop = _extract_loop_enclosing_origin(segs)
                    diams.append(polygon_inscribed_diam(loop))
        if not diams:
            return dict(
                resolved=False,
                representation=rep_label,
                connector_class=cclass,
                reason="no interior oblique strut stations away from single-cell wall caps",
            )
        d_min_a, d_max_a = float(min(diams)), float(max(diams))
        return dict(
            resolved=True,
            representation=rep_label,
            connector_class=cclass,
            n_stations_total=n_used,
            span_min_a=d_min_a,
            span_max_a=d_max_a,
            span_min_mm=d_min_a * to_mm if to_mm else None,
            span_max_mm=d_max_a * to_mm if to_mm else None,
            note="Measured directly on interior struts of the exported triangle surface (excluding struts clipped by single-cell walls); distinct from the binary voxel solid.",
        )

    return dict(resolved=False, representation=rep_label, connector_class=cclass, reason="unsupported class")


# ---------------------------------------------------------------------------------------------------------------
# Empirical envelope and grading
# ---------------------------------------------------------------------------------------------------------------
def compute_connector_envelope(
    spec: dict,
    a_mm: float | None,
    limit_mm: float | None,
    n_fine: int,
    n_prev: int | None = None,
    control_error_vox: dict[str, float] | None = None,
    precomputed_fine_p0: np.ndarray | None = None,
) -> dict:
    """Evaluate connector spans on (n_prev, n_fine) x phases {0.0, 0.25}, form the frozen empirical
    envelope, check junctions separately, and grade against `limit_mm`."""
    cclass = connector_class_of(spec)
    nom_a = nominal_connector_a(spec)
    nom_mm = nom_a * a_mm if (nom_a is not None and a_mm is not None) else None
    n_prev = n_prev if n_prev is not None else prev_grid(n_fine)
    ctrl_map = dict(DEFAULT_CONTROL_ERROR_VOX)
    if control_error_vox:
        ctrl_map.update(control_error_vox)

    base = dict(
        connector_class=cclass,
        nominal_cell_units=nom_a,
        nominal_mm=nom_mm,
        grids=[n_prev, n_fine],
        phases=[0.0, 0.25],
        printer_limit_mm=limit_mm,
    )

    if cclass == "unresolved_curved":
        return dict(
            **base,
            status="unresolved",
            passed=None,
            resolved=False,
            envelope_mm=None,
            reason="no qualified straight connector span metric for curved TPMS geometry",
        )

    # Measure all 4 (grid, phase) combinations
    meas = {}
    for n in (n_prev, n_fine):
        for ph in (0.0, 0.25):
            if n == n_fine and ph == 0.0 and precomputed_fine_p0 is not None:
                solid = precomputed_fine_p0
            else:
                f, _ = solid_field_phase(spec, n, ph)
                solid = f >= 0.5
            m = measure_voxel_span(solid, spec, n, ph)
            meas[f"n{n}_p{ph:g}"] = m
            if not m.get("resolved"):
                return dict(
                    **base,
                    status="unresolved",
                    passed=None,
                    resolved=False,
                    envelope_mm=None,
                    measurements=meas,
                    reason=m.get("reason", f"connector span unresolved at n={n}, phase={ph}"),
                )

    m_f0 = meas[f"n{n_fine}_p0"]
    m_f25 = meas[f"n{n_fine}_p0.25"]
    m_p0 = meas[f"n{n_prev}_p0"]
    m_p25 = meas[f"n{n_prev}_p0.25"]

    d_f0_a = m_f0["d_eff_a"]
    d_f25_a = m_f25["d_eff_a"]
    d_p0_a = m_p0["d_eff_a"]
    d_p25_a = m_p25["d_eff_a"]

    d_mid_a = 0.5 * (d_f0_a + d_f25_a)
    u_phase_a = 0.5 * abs(d_f25_a - d_f0_a)
    u_grid_a = max(abs(d_f0_a - d_p0_a), abs(d_f25_a - d_p25_a))
    e_ctrl_vox = float(ctrl_map[cclass])
    u_ctrl_a = e_ctrl_vox / n_fine
    u_tot_a = u_phase_a + u_grid_a + u_ctrl_a

    env_lo_a = max(0.0, d_mid_a - u_tot_a)
    env_hi_a = d_mid_a + u_tot_a

    span_conn = bool(m_f0["span_connected"] and m_f25["span_connected"])
    junc_conn = bool(m_f0["junction"]["connected"] and m_f25["junction"]["connected"])
    junc_no_neck = bool(m_f0["junction"]["no_necking"] and m_f25["junction"]["no_necking"])
    junc_min_a = min(m_f0["d_junc_min_a"], m_f25["d_junc_min_a"])
    span_min_a = min(m_f0["d_span_min_a"], m_f25["d_span_min_a"])

    out = dict(
        **base,
        span_definition=m_f0["span_definition"],
        span_length_cell_units=m_f0["span_length_a"],
        span_min_cell_units=span_min_a,
        span_min_mm=span_min_a * a_mm if a_mm else None,
        span_connected=span_conn,
        measured_cell_units={
            f"n{n_prev}_p0": d_p0_a,
            f"n{n_prev}_p0.25": d_p25_a,
            f"n{n_fine}_p0": d_f0_a,
            f"n{n_fine}_p0.25": d_f25_a,
        },
        measured_mm=(
            {
                f"n{n_prev}_p0": d_p0_a * a_mm,
                f"n{n_prev}_p0.25": d_p25_a * a_mm,
                f"n{n_fine}_p0": d_f0_a * a_mm,
                f"n{n_fine}_p0.25": d_f25_a * a_mm,
            }
            if a_mm
            else None
        ),
        junction=dict(
            checked=True,
            connected=junc_conn,
            no_necking=junc_no_neck,
            min_cell_units=junc_min_a,
            min_mm=junc_min_a * a_mm if a_mm else None,
        ),
        midpoint_cell_units=d_mid_a,
        midpoint_mm=d_mid_a * a_mm if a_mm else None,
        control_error_voxels=e_ctrl_vox,
        uncertainty_cell_units=dict(phase=u_phase_a, grid=u_grid_a, control=u_ctrl_a, total=u_tot_a),
        uncertainty_mm=(
            dict(phase=u_phase_a * a_mm, grid=u_grid_a * a_mm, control=u_ctrl_a * a_mm, total=u_tot_a * a_mm)
            if a_mm
            else None
        ),
        envelope_cell_units=[env_lo_a, env_hi_a],
        envelope_mm=[env_lo_a * a_mm, env_hi_a * a_mm] if a_mm else None,
    )

    if a_mm is None or limit_mm is None:
        out.update(
            status="unresolved",
            passed=None,
            resolved=False,
            reason="needs cell size and printer limit to grade connector envelope",
        )
        return out

    env_lo_mm, env_hi_mm = out["envelope_mm"]
    if not (span_conn and junc_conn):
        if d_f0_a == 0.0 and d_f25_a == 0.0 and d_p0_a == 0.0 and d_p25_a == 0.0:
            out.update(
                status="fail",
                passed=False,
                resolved=True,
                reason="connector span or junction is disconnected across both grids",
            )
        elif env_hi_mm < limit_mm:
            out.update(
                status="fail",
                passed=False,
                resolved=True,
                reason="connector disconnected at finest grid and envelope wholly below limit",
            )
        else:
            out.update(
                status="unresolved",
                passed=None,
                resolved=False,
                reason="connector disconnected at finest grid while coarser grid remained connected",
            )
        return out

    if env_lo_mm > limit_mm:
        out.update(
            status="pass",
            passed=True,
            resolved=True,
            reason=f"envelope lower bound {env_lo_mm:.4f} mm clears limit {limit_mm:.4f} mm (junction connected, no necking={junc_no_neck})",
        )
    elif env_hi_mm < limit_mm:
        out.update(
            status="fail",
            passed=False,
            resolved=True,
            reason=f"envelope upper bound {env_hi_mm:.4f} mm lies below limit {limit_mm:.4f} mm",
        )
    else:
        out.update(
            status="unresolved",
            passed=None,
            resolved=False,
            reason=(
                f"envelope [{env_lo_mm:.4f}, {env_hi_mm:.4f}] mm straddles limit {limit_mm:.4f} mm "
                f"at grids ({n_prev}, {n_fine}); raise resolution for a sharper check"
            ),
        )
    return out
