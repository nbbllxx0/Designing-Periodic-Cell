"""Exact analytic curved quadratic hexahedral (MeshHex2 / Q2) mesh generator for the PA12
periodic sphere-and-ligaments unit cell (c=0.356522, w=0.108696, nu=0.39).

Built directly from the analytic geometry equations of:
  - Central sphere:  (x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2 <= c^2
  - Three orthogonal circular cylinders (ligaments) of diameter w (radius r = w / 2):
      (y - 0.5)^2 + (z - 0.5)^2 <= r^2,
      (x - 0.5)^2 + (z - 0.5)^2 <= r^2,
      (x - 0.5)^2 + (y - 0.5)^2 <= r^2.

Uses neither shared-voxel geometry nor exported STL surfaces.
Constructs an O_h-symmetric (48-fold cubic symmetric), 100% conforming 32-block-per-octant
(256-block full cell) multi-block curved Q2 hexahedral MeshHex2 in scikit-fem:
  - Every curved boundary face on the sphere has all 9 Q2 nodes on the exact sphere ||X|| = c.
  - Every curved boundary face on the ligaments has all 9 Q2 nodes on the exact cylinder rho = r.
  - Every sphere-cylinder intersection edge lies on the exact circle |X_d| = sqrt(c^2 - r^2), rho = r.
  - Every periodic face on x, y, z in {0, 1} is an identical circular O-grid disk of radius r.
  - Also supports the exact half-cell periodic shift s = (0.5, 0.5, 0.5) mod 1 (moving the 8 octants
    to the 8 corners of [0, 1]^3 without cutting any element) to exercise all 7 periodic wrap classes.
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from dataclasses import dataclass
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from skfem import Basis, BilinearForm, ElementHex2, ElementVector, MeshHex, MeshHex2, asm

# Default PA12 parameters (from manuscript / amm/geometry.py sphere_ligaments)
PA12_C = 0.356522
PA12_W = 0.108696
PA12_NU = 0.39


# ---------------------------------------------------------------------------
# Exact analytic PA12 geometry formulas (volume, area, signed distance)
# ---------------------------------------------------------------------------
def pa12_exact_geometry(c: float = PA12_C, w: float = PA12_W) -> dict[str, float]:
    """Closed-form exact volume, free surface area, and periodic face area of sphere_ligaments."""
    r = 0.5 * w
    if not (0.0 < r < c < 0.5):
        raise ValueError(f"Require 0 < w/2 < c < 0.5; got c={c}, w={w}")
    # Check cylinders do not intersect outside the sphere: r * sqrt(2) < c
    if r * math.sqrt(2.0) >= c:
        raise ValueError(f"Cylinders intersect outside sphere for c={c}, r={r}")

    x_int = math.sqrt(c * c - r * r)
    h_cap = c - x_int
    l_exposed = 0.5 - x_int

    v_sphere = (4.0 / 3.0) * math.pi * (c ** 3)
    v_cap = math.pi * (h_cap ** 2) * (3.0 * c - h_cap) / 3.0
    v_cyl6 = 6.0 * math.pi * (r ** 2) * l_exposed
    v_exact = v_sphere + v_cyl6 - 6.0 * v_cap

    a_sphere = 4.0 * math.pi * (c ** 2) - 6.0 * (2.0 * math.pi * c * h_cap)
    a_cyl = 6.0 * (2.0 * math.pi * r * l_exposed)
    a_free = a_sphere + a_cyl
    a_per = 6.0 * math.pi * (r ** 2)

    return {
        "c": float(c),
        "w": float(w),
        "r": float(r),
        "x_int": float(x_int),
        "h_cap": float(h_cap),
        "l_exposed": float(l_exposed),
        "volume_exact": float(v_exact),
        "volume_sphere": float(v_sphere),
        "volume_6_cylinders": float(v_cyl6),
        "volume_6_caps": float(6.0 * v_cap),
        "area_sphere_exact": float(a_sphere),
        "area_cylinders_exact": float(a_cyl),
        "area_free_exact": float(a_free),
        "area_periodic_exact": float(a_per),
    }


def pa12_signed_distance(pts: np.ndarray, c: float = PA12_C, w: float = PA12_W, shift: float = 0.0) -> np.ndarray:
    """Exact analytic signed distance phi(x) <= 0 inside solid for points (N, 3) in [0, 1]^3.

    Matches amm/geometry.py sphere_ligaments:
      core = sqrt(X^2 + Y^2 + Z^2) - c
      bars = min(sqrt(Y^2+Z^2), sqrt(X^2+Z^2), sqrt(X^2+Y^2)) - w/2
      phi  = min(core, bars)
    where X, Y, Z in [-0.5, 0.5] are periodic coordinates relative to the sphere center.
    """
    r = 0.5 * w
    # Map points to [-0.5, 0.5]^3 centered on the sphere center (0.5 - shift) mod 1
    P = ((np.asarray(pts, dtype=np.float64) + shift) % 1.0) - 0.5
    X, Y, Z = P[:, 0], P[:, 1], P[:, 2]
    d_sphere = np.sqrt(X * X + Y * Y + Z * Z) - c
    d_cx = np.sqrt(Y * Y + Z * Z) - r
    d_cy = np.sqrt(X * X + Z * Z) - r
    d_cz = np.sqrt(X * X + Y * Y) - r
    d_bars = np.minimum(np.minimum(d_cx, d_cy), d_cz)
    return np.minimum(d_sphere, d_bars)


# ---------------------------------------------------------------------------
# Geometric interpolation helpers (SLERP, 2D Coons TFI, 3D TFI)
# ---------------------------------------------------------------------------
def _slerp(A: np.ndarray, B: np.ndarray, t: np.ndarray, radius: float) -> np.ndarray:
    """Exact great-circle SLERP between points A, B on sphere of given radius for t in [0, 1]."""
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    ua = a / na
    ub = b / nb
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    omega = math.acos(dot)
    t_arr = np.asarray(t, dtype=np.float64)
    if omega < 1e-12:
        pts = (1.0 - t_arr[..., None]) * ua + t_arr[..., None] * ub
        pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
        return radius * pts
    s = math.sin(omega)
    w0 = np.sin((1.0 - t_arr) * omega) / s
    w1 = np.sin(t_arr * omega) / s
    return radius * (w0[..., None] * ua + w1[..., None] * ub)


def _tfi_2d(
    u: np.ndarray,
    v: np.ndarray,
    c_u0: np.ndarray,  # curve along u at v=0, shape (nu, 3)
    c_u1: np.ndarray,  # curve along u at v=1, shape (nu, 3)
    c_v0: np.ndarray,  # curve along v at u=0, shape (nv, 3)
    c_v1: np.ndarray,  # curve along v at u=1, shape (nv, 3)
) -> np.ndarray:
    """2D Coons transfinite interpolation returning shape (nu, nv, 3)."""
    U = u[:, None, None]  # (nu, 1, 1)
    V = v[None, :, None]  # (1, nv, 1)
    p00 = c_u0[0]
    p10 = c_u0[-1]
    p01 = c_u1[0]
    p11 = c_u1[-1]
    # Consistency check on corners
    assert np.linalg.norm(p00 - c_v0[0]) < 1e-12
    assert np.linalg.norm(p10 - c_v1[0]) < 1e-12
    assert np.linalg.norm(p01 - c_v0[-1]) < 1e-12
    assert np.linalg.norm(p11 - c_v1[-1]) < 1e-12

    Pu = (1.0 - U) * c_v0[None, :, :] + U * c_v1[None, :, :]
    Pv = (1.0 - V) * c_u0[:, None, :] + V * c_u1[:, None, :]
    Puv = (
        (1.0 - U) * (1.0 - V) * p00
        + U * (1.0 - V) * p10
        + (1.0 - U) * V * p01
        + U * V * p11
    )
    return Pu + Pv - Puv


def _tfi_2d_sphere(
    u: np.ndarray,
    v: np.ndarray,
    c_u0: np.ndarray,
    c_u1: np.ndarray,
    c_v0: np.ndarray,
    c_v1: np.ndarray,
    radius: float,
) -> np.ndarray:
    """2D Coons TFI followed by exact radial projection onto the sphere ||x|| = radius.

    Since all 4 boundary curves already satisfy ||x|| = radius, projection preserves all
    boundary curves identically while placing every interior point on the exact sphere.
    """
    F = _tfi_2d(u, v, c_u0, c_u1, c_v0, c_v1)
    nrm = np.linalg.norm(F, axis=-1, keepdims=True)
    return radius * (F / nrm)


def _tfi_3d(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    F_u0: np.ndarray,  # (nv, nw, 3) at u=0
    F_u1: np.ndarray,  # (nv, nw, 3) at u=1
    F_v0: np.ndarray,  # (nu, nw, 3) at v=0
    F_v1: np.ndarray,  # (nu, nw, 3) at v=1
    F_w0: np.ndarray,  # (nu, nv, 3) at w=0
    F_w1: np.ndarray,  # (nu, nv, 3) at w=1
) -> np.ndarray:
    """3D Gordon-Coons transfinite interpolation returning shape (nu, nv, nw, 3)."""
    U = u[:, None, None, None]
    V = v[None, :, None, None]
    W = w[None, None, :, None]

    # Face-pair compatibility checks on all 12 edges
    assert np.max(np.abs(F_u0[0, :, :] - F_v0[0, :, :])) < 1e-12
    assert np.max(np.abs(F_u0[-1, :, :] - F_v1[0, :, :])) < 1e-12
    assert np.max(np.abs(F_u1[0, :, :] - F_v0[-1, :, :])) < 1e-12
    assert np.max(np.abs(F_u1[-1, :, :] - F_v1[-1, :, :])) < 1e-12
    assert np.max(np.abs(F_u0[:, 0, :] - F_w0[0, :, :])) < 1e-12
    assert np.max(np.abs(F_u0[:, -1, :] - F_w1[0, :, :])) < 1e-12
    assert np.max(np.abs(F_u1[:, 0, :] - F_w0[-1, :, :])) < 1e-12
    assert np.max(np.abs(F_u1[:, -1, :] - F_w1[-1, :, :])) < 1e-12
    assert np.max(np.abs(F_v0[:, 0, :] - F_w0[:, 0, :])) < 1e-12
    assert np.max(np.abs(F_v0[:, -1, :] - F_w1[:, 0, :])) < 1e-12
    assert np.max(np.abs(F_v1[:, 0, :] - F_w0[:, -1, :])) < 1e-12
    assert np.max(np.abs(F_v1[:, -1, :] - F_w1[:, -1, :])) < 1e-12

    Pu = (1.0 - U) * F_u0[None, :, :, :] + U * F_u1[None, :, :, :]
    Pv = (1.0 - V) * F_v0[:, None, :, :] + V * F_v1[:, None, :, :]
    Pw = (1.0 - W) * F_w0[:, :, None, :] + W * F_w1[:, :, None, :]

    # 12 edges
    E_00w = F_u0[0, :, :]   # (nw, 3)
    E_10w = F_u1[0, :, :]
    E_01w = F_u0[-1, :, :]
    E_11w = F_u1[-1, :, :]

    E_0v0 = F_u0[:, 0, :]   # (nv, 3)
    E_1v0 = F_u1[:, 0, :]
    E_0v1 = F_u0[:, -1, :]
    E_1v1 = F_u1[:, -1, :]

    E_u00 = F_v0[:, 0, :]   # (nu, 3)
    E_u10 = F_v1[:, 0, :]
    E_u01 = F_v0[:, -1, :]
    E_u11 = F_v1[:, -1, :]

    Puv = (
        (1.0 - U) * (1.0 - V) * E_00w[None, None, :, :]
        + U * (1.0 - V) * E_10w[None, None, :, :]
        + (1.0 - U) * V * E_01w[None, None, :, :]
        + U * V * E_11w[None, None, :, :]
    )
    Puw = (
        (1.0 - U) * (1.0 - W) * E_0v0[None, :, None, :]
        + U * (1.0 - W) * E_1v0[None, :, None, :]
        + (1.0 - U) * W * E_0v1[None, :, None, :]
        + U * W * E_1v1[None, :, None, :]
    )
    Pvw = (
        (1.0 - V) * (1.0 - W) * E_u00[:, None, None, :]
        + V * (1.0 - W) * E_u10[:, None, None, :]
        + (1.0 - V) * W * E_u01[:, None, None, :]
        + V * W * E_u11[:, None, None, :]
    )

    # 8 corners
    C000 = F_u0[0, 0]
    C100 = F_u1[0, 0]
    C010 = F_u0[-1, 0]
    C110 = F_u1[-1, 0]
    C001 = F_u0[0, -1]
    C101 = F_u1[0, -1]
    C011 = F_u0[-1, -1]
    C111 = F_u1[-1, -1]

    Puvw = (
        (1.0 - U) * (1.0 - V) * (1.0 - W) * C000
        + U * (1.0 - V) * (1.0 - W) * C100
        + (1.0 - U) * V * (1.0 - W) * C010
        + U * V * (1.0 - W) * C110
        + (1.0 - U) * (1.0 - V) * W * C001
        + U * (1.0 - V) * W * C101
        + (1.0 - U) * V * W * C011
        + U * V * W * C111
    )

    return Pu + Pv + Pw - Puv - Puw - Pvw + Puvw


def _permute_block(G: np.ndarray, perm: tuple[int, int, int]) -> np.ndarray:
    """Apply coordinate permutation (x, y, z) -> (coord[perm[0]], coord[perm[1]], coord[perm[2]])
    to a structured 3D grid G of shape (nu, nv, nw, 3)."""
    return G[..., list(perm)].copy()


# ---------------------------------------------------------------------------
# 29-block positive octant builder (exact analytic Q2 nodes)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PA12MeshParams:
    m_h: int      # half-subdivisions of ligament square core (core = 2*m_h x 2*m_h)
    m_r: int      # radial layers in ligament circular O-ring jacket (transverse = 2*(m_h + m_r))
    m_1: int      # inner sphere-octant subdivisions (and sphere surface grid on octant caps)
    m_s: int      # outer sphere-cap radial layers
    m_lig: int    # axial subdivisions along exposed circular ligament [x_int, 0.5]
    c: float = PA12_C
    w: float = PA12_W
    # Fixed dimensionless skeleton parameters (chosen once for high mesh quality, independent of level)
    core_ratio: float = 0.42       # a = core_ratio * r (minimizes diagonal jacket aspect ratio)
    tau_in: float = 0.50           # split fraction along interior cylinder wall
    pm_z0: float = 0.165           # interior Steiner point on z=0 diagonal (pm_z0, pm_z0, 0)
    pm_top: float = 0.155          # top of Steiner edge on x=y (pm_top, pm_top, zm_top)
    zm_top: float = 0.055
    zs_sphere: float = 0.095       # z-coordinate of V_ss0 on sphere & x=y
    qm_body: float = 0.135         # body-diagonal interior corner V_mmm = (qm, qm, qm)

    @property
    def n_transverse_ligament(self) -> int:
        """Exact number of Q2 hexahedral elements across a circular ligament diameter."""
        return 2 * (self.m_h + self.m_r)

    @property
    def n_circumferential_ligament(self) -> int:
        """Exact number of Q2 circular arcs around a full ligament circumference."""
        return 8 * self.m_h

    @property
    def n_elements_per_octant(self) -> int:
        mh, mr, m1, ms, ml = self.m_h, self.m_r, self.m_1, self.m_s, self.m_lig
        m_in = m1 + ms
        return (
            mh ** 3
            + 3 * m_in * (mh ** 2)
            + 3 * ml * (mh ** 2)
            + 6 * m_in * mr * mh
            + 6 * ml * mr * mh
            + 3 * (m1 ** 2) * mh
            + 6 * m1 * ms * mh
            + m1 ** 3
            + 3 * (m1 ** 2) * ms
        )

    @property
    def n_elements_total(self) -> int:
        return 8 * self.n_elements_per_octant

    def to_dict(self) -> dict[str, Any]:
        return {
            "m_h": self.m_h,
            "m_r": self.m_r,
            "m_1": self.m_1,
            "m_s": self.m_s,
            "m_lig": self.m_lig,
            "c": self.c,
            "w": self.w,
            "core_ratio": self.core_ratio,
            "tau_in": self.tau_in,
            "pm_z0": self.pm_z0,
            "pm_top": self.pm_top,
            "zm_top": self.zm_top,
            "zs_sphere": self.zs_sphere,
            "qm_body": self.qm_body,
            "n_transverse_ligament_hexes": self.n_transverse_ligament,
            "n_transverse_ligament_q2_nodes": 2 * self.n_transverse_ligament + 1,
            "n_circumferential_ligament_arcs": self.n_circumferential_ligament,
            "n_axial_exposed_ligament_hexes": self.m_lig,
            "n_elements_per_octant": self.n_elements_per_octant,
            "n_elements_total": self.n_elements_total,
        }


def _build_positive_octant_blocks(mp: PA12MeshParams) -> list[tuple[str, np.ndarray, dict[str, str]]]:
    """Build the 29 structured Q2 node blocks in the positive octant X, Y, Z >= 0.

    Each block returns:
      (name, G, boundary_tags)
    where G has shape (2*nu + 1, 2*nv + 1, 2*nw + 1, 3) giving exact coordinates of all vertices,
    edge midpoints, face centers, and cell centers, and boundary_tags maps face keys
    ('u0', 'u1', 'v0', 'v1', 'w0', 'w1') to 'sphere', 'cylinder', or 'periodic'.
    """
    c = mp.c
    r = 0.5 * mp.w
    x_int = math.sqrt(c * c - r * r)
    a = mp.core_ratio * r
    tau = mp.tau_in

    mh, mr, m1, ms, ml = mp.m_h, mp.m_r, mp.m_1, mp.m_s, mp.m_lig

    # 1D Q2 grids on [0, 1] (include half-nodes!)
    uh = np.linspace(0.0, 1.0, 2 * mh + 1)
    ur = np.linspace(0.0, 1.0, 2 * mr + 1)
    u1 = np.linspace(0.0, 1.0, 2 * m1 + 1)
    us = np.linspace(0.0, 1.0, 2 * ms + 1)
    ul = np.linspace(0.0, 1.0, 2 * ml + 1)
    # Composite inner-cylinder axial parameter u_in in [0, 1] matching m1 on [0, tau] and ms on [tau, 1]
    u_in = np.concatenate([tau * u1[:-1], tau + (1.0 - tau) * us])
    assert len(u_in) == 2 * (m1 + ms) + 1

    phi_h = (0.25 * math.pi) * uh  # azimuthal angle [0, pi/4]

    blocks: list[tuple[str, np.ndarray, dict[str, str]]] = []

    # ------------------------------------------------------------------
    # 1. Center core cube B0: [0, a]^3, grid (mh, mh, mh)
    # ------------------------------------------------------------------
    X0, Y0, Z0 = np.meshgrid(a * uh, a * uh, a * uh, indexing="ij")
    G_B0 = np.stack([X0, Y0, Z0], axis=-1)
    blocks.append(("B0", G_B0, {}))

    # ------------------------------------------------------------------
    # 2. Inner cylinder core C_x_in: x in [a, x_int], y,z in [0, a], grid (m1+ms, mh, mh)
    # ------------------------------------------------------------------
    x_core_in = a + u_in * (x_int - a)
    Xc, Yc, Zc = np.meshgrid(x_core_in, a * uh, a * uh, indexing="ij")
    G_Cx_in = np.stack([Xc, Yc, Zc], axis=-1)
    blocks.append(("Cx_in", G_Cx_in, {}))
    blocks.append(("Cy_in", _permute_block(G_Cx_in, (1, 0, 2)), {}))
    blocks.append(("Cz_in", _permute_block(G_Cx_in, (2, 1, 0)), {}))

    # ------------------------------------------------------------------
    # 3. Exposed cylinder core C_x_ext: x in [x_int, 0.5], y,z in [0, a], grid (ml, mh, mh)
    # ------------------------------------------------------------------
    x_core_ext = x_int + ul * (0.5 - x_int)
    Xe, Ye, Ze = np.meshgrid(x_core_ext, a * uh, a * uh, indexing="ij")
    G_Cx_ext = np.stack([Xe, Ye, Ze], axis=-1)
    blocks.append(("Cx_ext", G_Cx_ext, {"u1": "periodic"}))
    blocks.append(("Cy_ext", _permute_block(G_Cx_ext, (1, 0, 2)), {"u1": "periodic"}))
    blocks.append(("Cz_ext", _permute_block(G_Cx_ext, (2, 1, 0)), {"u1": "periodic"}))

    # ------------------------------------------------------------------
    # 4. Inner cylinder O-ring jacket J_xy_in (y >= z >= 0), grid (m1+ms, mr, mh)
    # ------------------------------------------------------------------
    # p_C(u, v) on core face y=a, z=a*v
    # p_J(u, v) on exact cylinder wall y=r*cos(phi), z=r*sin(phi), x from r*cos(phi) to x_int
    U_in = u_in[:, None]          # (n_in, 1)
    PHI = phi_h[None, :]          # (1, n_h)
    VH = uh[None, :]              # (1, n_h)
    r_cos = r * np.cos(PHI)
    r_sin = r * np.sin(PHI)

    pC = np.stack([
        a + U_in * (x_int - a) + 0.0 * VH,
        np.full((len(u_in), len(uh)), a),
        a * VH + 0.0 * U_in,
    ], axis=-1)  # (n_in, n_h, 3)

    pJ = np.stack([
        r_cos + U_in * (x_int - r_cos),
        np.broadcast_to(r_cos, (len(u_in), len(uh))),
        np.broadcast_to(r_sin, (len(u_in), len(uh))),
    ], axis=-1)  # (n_in, n_h, 3)

    S = ur[None, :, None, None]  # (1, n_r, 1, 1)
    G_Jxy_in = (1.0 - S) * pC[:, None, :, :] + S * pJ[:, None, :, :]  # (n_in, n_r, n_h, 3)

    # All 6 permutations of (x, y, z) give the 6 inner jacket blocks J_xy, J_xz, J_yx, J_yz, J_zx, J_zy
    for perm_name, perm in [
        ("Jxy_in", (0, 1, 2)),
        ("Jxz_in", (0, 2, 1)),
        ("Jyx_in", (1, 0, 2)),
        ("Jyz_in", (2, 0, 1)),
        ("Jzx_in", (1, 2, 0)),
        ("Jzy_in", (2, 1, 0)),
    ]:
        blocks.append((perm_name, _permute_block(G_Jxy_in, perm), {}))

    # ------------------------------------------------------------------
    # 5. Exposed cylinder O-ring jacket J_xy_ext (x in [x_int, 0.5]), grid (ml, mr, mh)
    # ------------------------------------------------------------------
    # Cross-section at x=x_int is G_Jxy_in[-1] (shape (n_r, n_h, 3))
    sec_yz = G_Jxy_in[-1, :, :, 1:3]  # (n_r, n_h, 2)
    G_Jxy_ext = np.empty((len(ul), len(ur), len(uh), 3), dtype=np.float64)
    G_Jxy_ext[..., 0] = x_core_ext[:, None, None]
    G_Jxy_ext[..., 1:3] = sec_yz[None, :, :, :]

    for perm_name, perm in [
        ("Jxy_ext", (0, 1, 2)),
        ("Jxz_ext", (0, 2, 1)),
        ("Jyx_ext", (1, 0, 2)),
        ("Jyz_ext", (2, 0, 1)),
        ("Jzx_ext", (1, 2, 0)),
        ("Jzy_ext", (2, 1, 0)),
    ]:
        blocks.append((perm_name, _permute_block(G_Jxy_ext, perm), {"u1": "periodic", "v1": "cylinder"}))

    # ------------------------------------------------------------------
    # 6. Outer sphere-octant skeleton points & canonical curves
    # ------------------------------------------------------------------
    r_d = r / math.sqrt(2.0)
    x_m_top = r_d + tau * (x_int - r_d)
    zs = mp.zs_sphere
    xs = math.sqrt(0.5 * (c * c - zs * zs))
    theta_s = math.asin(zs / c)

    V000 = np.array([r_d, r_d, r_d])
    Vm00 = np.array([x_m_top, r_d, r_d])
    V0m0 = np.array([r_d, x_m_top, r_d])
    V00m = np.array([r_d, r_d, x_m_top])

    Vs00 = np.array([x_int, r_d, r_d])
    V0s0 = np.array([r_d, x_int, r_d])
    V00s = np.array([r_d, r_d, x_int])

    Vmm0 = np.array([mp.pm_top, mp.pm_top, mp.zm_top])
    Vm0m = np.array([mp.pm_top, mp.zm_top, mp.pm_top])
    V0mm = np.array([mp.zm_top, mp.pm_top, mp.pm_top])

    Vss0 = np.array([xs, xs, zs])
    Vs0s = np.array([xs, zs, xs])
    V0ss = np.array([zs, xs, xs])

    Vmmm = np.array([mp.qm_body, mp.qm_body, mp.qm_body])
    Vsss = np.array([c / math.sqrt(3.0)] * 3)

    # Key curves in S_z (v runs along z-height with grid uh, length 2*mh+1)
    # pJ has shape (2*(m1+ms)+1, 2*mh+1, 3): indices [0 : 2*m1+1] are m1-segment, [2*m1 :] are ms-segment
    n1 = 2 * m1 + 1
    e_st = pJ[0]         # (n_h, 3) Steinmetz curve on x=y from (r,r,0) to V000
    e_mx = pJ[n1 - 1]    # (n_h, 3) split line on x-cylinder from (x_m(0), r, 0) to Vm00
    e_sx = pJ[-1]        # (n_h, 3) intersection circle on x-cylinder from (x_int, r, 0) to Vs00
    e_my = e_mx[:, [1, 0, 2]]
    e_sy = e_sx[:, [1, 0, 2]]

    Pm_z0 = np.array([mp.pm_z0, mp.pm_z0, 0.0])
    e_pm = (1.0 - uh[:, None]) * Pm_z0[None, :] + uh[:, None] * Vmm0[None, :]  # (n_h, 3)
    e_ms = np.stack([
        c * np.cos(uh * theta_s) / math.sqrt(2.0),
        c * np.cos(uh * theta_s) / math.sqrt(2.0),
        c * np.sin(uh * theta_s),
    ], axis=-1)  # (n_h, 3), exact on sphere & x=y

    # Helper for straight segment between A and B sampled at parameter t
    def _seg(A: np.ndarray, B: np.ndarray, t: np.ndarray) -> np.ndarray:
        return (1.0 - t[:, None]) * A[None, :] + t[:, None] * B[None, :]

    # ------------------------------------------------------------------
    # 7. Sector blocks S_z1 (grid m1 x m1 x mh) and S_zx, S_zy (ms x m1 x mh and m1 x ms x mh)
    # ------------------------------------------------------------------
    # S_z1: xi along x-wall (u1), eta along y-wall (u1), zeta along z (uh)
    # Faces of S_z1:
    #   eta=0: pJ[:n1] (shape (n1, nh, 3)) — exact x-cylinder wall [0, tau]
    #   xi=0:  pJ[:n1][..., [1, 0, 2]] (shape (n1, nh, 3)) — exact y-cylinder wall [0, tau]
    #   xi=1:  2D TFI between e_mx (eta=0) and e_pm (eta=1), linear in eta
    F_sz1_xi0 = pJ[:n1, :, :][..., [1, 0, 2]]  # (n1, nh, 3)
    F_sz1_et0 = pJ[:n1, :, :]                   # (n1, nh, 3)
    F_sz1_xi1 = (1.0 - u1[:, None, None]) * e_mx[None, :, :] + u1[:, None, None] * e_pm[None, :, :]
    F_sz1_et1 = (1.0 - u1[:, None, None]) * e_my[None, :, :] + u1[:, None, None] * e_pm[None, :, :]
    #   zeta=0 (z=0 plane): 2D TFI of 4 curves on z=0
    F_sz1_z0 = _tfi_2d(u1, u1, F_sz1_et0[:, 0, :], F_sz1_et1[:, 0, :], F_sz1_xi0[:, 0, :], F_sz1_xi1[:, 0, :])
    #   zeta=1 (top interface matching K_in zeta=0): bilinear patch (V000, Vm00, V0m0, Vmm0)
    F_sz1_z1 = _tfi_2d(u1, u1, F_sz1_et0[:, -1, :], F_sz1_et1[:, -1, :], F_sz1_xi0[:, -1, :], F_sz1_xi1[:, -1, :])

    G_Sz1 = _tfi_3d(u1, u1, uh, F_sz1_xi0, F_sz1_xi1, F_sz1_et0, F_sz1_et1, F_sz1_z0, F_sz1_z1)
    blocks.append(("Sz1", G_Sz1, {}))
    blocks.append(("Sx1", _permute_block(G_Sz1, (2, 0, 1)), {}))
    blocks.append(("Sy1", _permute_block(G_Sz1, (1, 2, 0)), {}))

    # S_zx: xi from split to sphere (us, length ns), eta from x-wall to x=y diagonal (u1, length n1), zeta along z (uh)
    # Faces of S_zx:
    #   xi=0:  F_sz1_xi1 (shape (n1, nh, 3))
    #   eta=0: pJ[n1-1:] (shape (ns, nh, 3)) — exact x-cylinder wall [tau, 1]
    #   eta=1: diagonal plane x=y between e_pm (xi=0) and e_ms (xi=1), linear in xi
    F_szx_xi0 = F_sz1_xi1
    F_szx_et0 = pJ[n1 - 1:, :, :]  # (ns, nh, 3)
    F_szx_et1 = (1.0 - us[:, None, None]) * e_pm[None, :, :] + us[:, None, None] * e_ms[None, :, :]
    #   xi=1: EXACT SPHERE FACE!
    #     eta=0 curve: e_sx (nh, 3)
    #     eta=1 curve: e_ms (nh, 3)
    #     zeta=0 curve: SLERP on z=0 from e_sx[0] to e_ms[0]
    #     zeta=1 curve: SLERP from Vs00 (=e_sx[-1]) to Vss0 (=e_ms[-1])
    c_szx_sph_z0 = _slerp(e_sx[0], e_ms[0], u1, c)
    c_szx_sph_z1 = _slerp(Vs00, Vss0, u1, c)
    F_szx_xi1 = _tfi_2d_sphere(u1, uh, c_szx_sph_z0, c_szx_sph_z1, e_sx, e_ms, c)  # (n1, nh, 3)
    #   zeta=0 (z=0 plane): 2D TFI
    F_szx_z0 = _tfi_2d(us, u1, F_szx_et0[:, 0, :], F_szx_et1[:, 0, :], F_szx_xi0[:, 0, :], F_szx_xi1[:, 0, :])
    #   zeta=1 (top interface matching P_x zeta=0): 2D TFI
    F_szx_z1 = _tfi_2d(us, u1, F_szx_et0[:, -1, :], F_szx_et1[:, -1, :], F_szx_xi0[:, -1, :], F_szx_xi1[:, -1, :])

    G_Szx = _tfi_3d(us, u1, uh, F_szx_xi0, F_szx_xi1, F_szx_et0, F_szx_et1, F_szx_z0, F_szx_z1)
    # All 6 permutations of S_zx give S_zx, S_zy, S_xy, S_xz, S_yz, S_yx
    for perm_name, perm in [
        ("Szx", (0, 1, 2)),
        ("Szy", (1, 0, 2)),
        ("Sxy", (2, 0, 1)),
        ("Sxz", (2, 1, 0)),
        ("Syz", (1, 2, 0)),
        ("Syx", (0, 2, 1)),
    ]:
        blocks.append((perm_name, _permute_block(G_Szx, perm), {"u1": "sphere"}))

    # ------------------------------------------------------------------
    # 8. Octant interior core K_in (grid m1 x m1 x m1)
    # ------------------------------------------------------------------
    # Trilinear hexahedron with corners V000, Vm00, V0m0, Vmm0, V00m, Vm0m, V0mm, Vmmm
    # Note: every face of K_in is bilinear, matching F_sz1_z1 (and its cyclic copies)!
    K_corners = np.array([
        [[V000, V00m], [V0m0, V0mm]],
        [[Vm00, Vm0m], [Vmm0, Vmmm]],
    ])  # shape (2, 2, 2, 3)
    U1 = u1[:, None, None, None]
    V1 = u1[None, :, None, None]
    W1 = u1[None, None, :, None]
    G_Kin = (
        (1 - U1) * (1 - V1) * (1 - W1) * K_corners[0, 0, 0]
        + U1 * (1 - V1) * (1 - W1) * K_corners[1, 0, 0]
        + (1 - U1) * V1 * (1 - W1) * K_corners[0, 1, 0]
        + U1 * V1 * (1 - W1) * K_corners[1, 1, 0]
        + (1 - U1) * (1 - V1) * W1 * K_corners[0, 0, 1]
        + U1 * (1 - V1) * W1 * K_corners[1, 0, 1]
        + (1 - U1) * V1 * W1 * K_corners[0, 1, 1]
        + U1 * V1 * W1 * K_corners[1, 1, 1]
    )
    blocks.append(("K_in", G_Kin, {}))

    # ------------------------------------------------------------------
    # 9. Three octant sphere cap blocks P_x, P_y, P_z (grid ms x m1 x m1)
    # ------------------------------------------------------------------
    # P_x: xi from K_in (0) to sphere (1) [us], eta from y-low (0) to y-high (1) [u1], zeta from z-low (0) to z-high (1) [u1]
    #   xi=0:  G_Kin[-1] (shape (n1, n1, 3)): corners (Vm00, Vmm0, Vm0m, Vmmm)
    #   xi=1:  EXACT SPHERE PATCH with corners (Vs00, Vss0, Vs0s, Vsss)
    F_px_xi0 = G_Kin[-1, :, :, :]  # (n1, n1, 3)
    c_px_e0 = _slerp(Vs00, Vss0, u1, c)   # zeta=0 (matches c_szx_sph_z1!)
    c_px_e1 = _slerp(Vs0s, Vsss, u1, c)   # zeta=1 (on x=z symmetry plane)
    c_px_z0 = _slerp(Vs00, Vs0s, u1, c)   # eta=0  (matches S_yx!)
    c_px_z1 = _slerp(Vss0, Vsss, u1, c)   # eta=1  (on x=y symmetry plane)
    F_px_xi1 = _tfi_2d_sphere(u1, u1, c_px_e0, c_px_e1, c_px_z0, c_px_z1, c)

    #   zeta=0: matches F_szx_z1 (shape (ns, n1, 3))!
    F_px_w0 = F_szx_z1
    #   eta=0:  matches S_yx's eta=1 face = F_szx_z1 with y<->z swapped!
    F_px_v0 = F_szx_z1[..., [0, 2, 1]]
    #   eta=1 (on x=y symmetry plane): 2D TFI of 4 curves (Vmm0->Vss0, Vmmm->Vsss, Vmm0->Vmmm, Vss0->Vsss)
    F_px_v1 = _tfi_2d(
        us, u1,
        _seg(Vmm0, Vss0, us),
        _seg(Vmmm, Vsss, us),
        _seg(Vmm0, Vmmm, u1),
        c_px_z1,
    )
    #   zeta=1 (on x=z symmetry plane): exact y<->z mirror of F_px_v1
    F_px_w1 = F_px_v1[..., [0, 2, 1]]

    G_Px = _tfi_3d(us, u1, u1, F_px_xi0, F_px_xi1, F_px_v0, F_px_v1, F_px_w0, F_px_w1)
    blocks.append(("Px", G_Px, {"u1": "sphere"}))
    blocks.append(("Py", _permute_block(G_Px, (1, 0, 2)), {"u1": "sphere"}))
    blocks.append(("Pz", _permute_block(G_Px, (2, 1, 0)), {"u1": "sphere"}))

    assert len(blocks) == 32
    return blocks


# ---------------------------------------------------------------------------
# Full 8-octant MeshHex2 assembly and geometry verification
# ---------------------------------------------------------------------------
# skfem ElementHex2 local 27-node ordering in reference cube (u, v, w) in {0, 1, 2}^3
# (verified against MeshHex2.from_mesh(MeshHex.init_tensor([0,1],[0,1],[0,1])))
_HEX8_CORNERS = [
    (0, 0, 0),  # 0
    (0, 2, 0),  # 1
    (2, 0, 0),  # 2
    (0, 0, 2),  # 3
    (2, 2, 0),  # 4
    (0, 2, 2),  # 5
    (2, 0, 2),  # 6
    (2, 2, 2),  # 7
]

# Precompute the exact mapping from skfem's ElementHex2 local DOF index (0..26)
# to (iu, iv, iw) in {0, 1, 2}^3 on a 3x3x3 element node stencil.
def _get_hex2_local_stencil() -> list[tuple[int, int, int]]:
    m1 = MeshHex.init_tensor(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    m2 = MeshHex2.from_mesh(m1)
    ed = m2.dofs.element_dofs[:, 0]
    stencil = []
    for loc in range(27):
        xyz = m2.doflocs[:, ed[loc]]
        ijk = tuple(int(round(2.0 * float(c))) for c in xyz)
        stencil.append(ijk)
    return stencil


_HEX2_STENCIL = _get_hex2_local_stencil()


def _dedup_coords(pts: np.ndarray, round_decimals: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate 3D point cloud (N, 3) using exact quantized hashing + verification."""
    # Snap near-zero / near-0.5 / near-1.0 values to avoid signed-zero hash splits
    P = np.asarray(pts, dtype=np.float64)
    Q = np.round(P, decimals=round_decimals)
    Q[Q == 0.0] = 0.0
    # Use structured view for fast exact lexicographic unique
    Q_contig = np.ascontiguousarray(Q)
    view = Q_contig.view(np.dtype((np.void, Q_contig.dtype.itemsize * 3))).ravel()
    _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
    # Average duplicate coordinates? No, take canonical first_idx and verify max spread < 1e-12!
    uniq_pts = P[first_idx]
    max_spread = float(np.max(np.abs(P - uniq_pts[inv])))
    if max_spread > 1e-11:
        raise RuntimeError(f"Coordinate deduplication spread too large: {max_spread:.3e}")
    return uniq_pts, inv


@dataclass
class PA12CurvedMeshBundle:
    mesh: MeshHex2
    params: PA12MeshParams
    shift: tuple[float, float, float]
    boundary_quads: dict[str, np.ndarray]  # tag -> (n_faces, 3, 3, 3) Q2 surface node coords
    build_stats: dict[str, Any]


def _ensure_positive_block(G: np.ndarray, btags: dict[str, str]) -> tuple[np.ndarray, dict[str, str]]:
    """Ensure every block's parametric orientation has consistent positive Jacobian sign
    det([dG/du, dG/dv, dG/dw]) > 0 (reversing axis 0 and swapping u0<->u1 tags if negative)."""
    du = G[-1, 0, 0] - G[0, 0, 0]
    dv = G[0, -1, 0] - G[0, 0, 0]
    dw = G[0, 0, -1] - G[0, 0, 0]
    if float(np.linalg.det(np.column_stack([du, dv, dw]))) < 0.0:
        G_out = G[::-1, :, :, :].copy()
        new_tags: dict[str, str] = {}
        for k, v in btags.items():
            if k == "u0":
                new_tags["u1"] = v
            elif k == "u1":
                new_tags["u0"] = v
            else:
                new_tags[k] = v
        return G_out, new_tags
    return G, dict(btags)


def build_pa12_curved_mesh(
    mp: PA12MeshParams,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> PA12CurvedMeshBundle:
    """Build the full periodic curved Q2 MeshHex2 of the PA12 sphere-and-ligaments cell.

    shift:
      (0.0, 0.0, 0.0): canonical cell centered at (0.5, 0.5, 0.5) [3 face wraps active]
      (0.5, 0.5, 0.5): half-cell shifted cell with sphere center at corners (0/1, 0/1, 0/1)
                       [all 7 non-zero wraps active, zero cut elements, exact unitary Floquet equivalence]
    """
    t0 = time.perf_counter()
    sx_sh, sy_sh, sz_sh = (float(shift[0]), float(shift[1]), float(shift[2]))
    is_canonical = (abs(sx_sh) < 1e-14 and abs(sy_sh) < 1e-14 and abs(sz_sh) < 1e-14)
    is_half_shift = (abs(sx_sh - 0.5) < 1e-14 and abs(sy_sh - 0.5) < 1e-14 and abs(sz_sh - 0.5) < 1e-14)
    if not (is_canonical or is_half_shift):
        raise ValueError("shift must be (0, 0, 0) or (0.5, 0.5, 0.5) for uncut exact periodic blocks")

    oct_blocks = _build_positive_octant_blocks(mp)

    all_hex8_pts = []     # list of (n_e, 8, 3)
    all_hex27_pts = []    # list of (n_e, 27, 3)
    bnd_quads: dict[str, list[np.ndarray]] = {"sphere": [], "cylinder": [], "periodic": []}

    # Reflect the positive octant into all 8 octants (signs in {-1, +1}^3)
    for signs in itertools.product((-1.0, 1.0), repeat=3):
        sgn = np.array(signs, dtype=np.float64)
        flip_parity = (signs[0] * signs[1] * signs[2]) < 0
        # For half-cell shift: octant with sgn_d > 0 sits near 0.0 (coord = +X in [0, 0.5]),
        # octant with sgn_d < 0 sits near 1.0 (coord = 1.0 - X in [0.5, 1.0])!
        if is_canonical:
            offset = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        else:
            offset = np.array([0.0 if s > 0 else 1.0 for s in signs], dtype=np.float64)

        for bname, G_pos, btags in oct_blocks:
            G = G_pos * sgn[None, None, None, :] + offset[None, None, None, :]
            # Enforce consistent positive parametric Jacobian orientation across all blocks & octants
            G, eff_btags = _ensure_positive_block(G, btags)

            nu = (G.shape[0] - 1) // 2
            nv = (G.shape[1] - 1) // 2
            nw = (G.shape[2] - 1) // 2

            # Vectorized extraction of all (nu * nv * nw) elements' 8 corners and 27 Q2 nodes
            iu = 2 * np.arange(nu)
            iv = 2 * np.arange(nv)
            iw = 2 * np.arange(nw)
            IU, IV, IW = np.meshgrid(iu, iv, iw, indexing="ij")
            IU, IV, IW = IU.ravel(), IV.ravel(), IW.ravel()
            ne = len(IU)

            h8 = np.empty((ne, 8, 3), dtype=np.float64)
            for k, (du, dv, dw) in enumerate(_HEX8_CORNERS):
                h8[:, k, :] = G[IU + du, IV + dv, IW + dw, :]
            all_hex8_pts.append(h8)

            h27 = np.empty((ne, 27, 3), dtype=np.float64)
            for k, (du, dv, dw) in enumerate(_HEX2_STENCIL):
                h27[:, k, :] = G[IU + du, IV + dv, IW + dw, :]
            all_hex27_pts.append(h27)

            # Extract curved boundary Q2 quad faces (3x3 nodes each) for geometric discrepancy audits
            for eff_key, tag in eff_btags.items():
                if eff_key == "u0":
                    F = G[0, :, :, :]       # (2*nv+1, 2*nw+1, 3)
                elif eff_key == "u1":
                    F = G[-1, :, :, :]
                elif eff_key == "v0":
                    F = G[:, 0, :, :]       # (2*nu+1, 2*nw+1, 3)
                elif eff_key == "v1":
                    F = G[:, -1, :, :]
                elif eff_key == "w0":
                    F = G[:, :, 0, :]       # (2*nu+1, 2*nv+1, 3)
                elif eff_key == "w1":
                    F = G[:, :, -1, :]
                else:
                    raise ValueError(eff_key)
                na = (F.shape[0] - 1) // 2
                nb = (F.shape[1] - 1) // 2
                quads = np.empty((na * nb, 3, 3, 3), dtype=np.float64)
                idx = 0
                for ia in range(na):
                    for ib in range(nb):
                        quads[idx] = F[2 * ia : 2 * ia + 3, 2 * ib : 2 * ib + 3, :]
                        idx += 1
                bnd_quads[tag].append(quads)

    H8 = np.concatenate(all_hex8_pts, axis=0)    # (NE, 8, 3)
    H27 = np.concatenate(all_hex27_pts, axis=0)  # (NE, 27, 3)
    ne_total = H8.shape[0]
    assert ne_total == mp.n_elements_total

    # Build linear MeshHex from deduplicated corner vertices
    uniq_p8, inv8 = _dedup_coords(H8.reshape(-1, 3), round_decimals=10)
    t8 = inv8.reshape(ne_total, 8).T.astype(np.int64)
    m_lin = MeshHex(uniq_p8.T.copy(), t8)

    # Promote to MeshHex2 to get exact skfem topological Q2 DOF connectivity
    m2_lin = MeshHex2.from_mesh(m_lin)
    ed = m2_lin.dofs.element_dofs  # (27, ne_total)
    n_q2_nodes = m2_lin.doflocs.shape[1]

    # Populate exact curved Q2 coordinates and verify 100% conformity across all shared nodes
    doflocs = np.full((3, n_q2_nodes), np.nan, dtype=np.float64)
    assigned = np.zeros(n_q2_nodes, dtype=bool)
    max_node_mismatch = 0.0
    for loc in range(27):
        gids = ed[loc]          # (ne_total,)
        coords = H27[:, loc, :] # (ne_total, 3)
        # First pass for unassigned nodes
        first_mask = ~assigned[gids]
        if np.any(first_mask):
            # In case same gid appears multiple times in first_mask, numpy assigns last;
            # second pass verifies every occurrence matches to machine precision.
            doflocs[:, gids[first_mask]] = coords[first_mask].T
            assigned[gids[first_mask]] = True
        diff = np.max(np.abs(doflocs[:, gids].T - coords))
        if diff > max_node_mismatch:
            max_node_mismatch = float(diff)

    if not np.all(assigned):
        raise RuntimeError("Some MeshHex2 nodes were never assigned curved coordinates")
    if max_node_mismatch > 1e-11:
        raise RuntimeError(f"Curved Q2 node conformity mismatch: {max_node_mismatch:.3e}")

    # Snap periodic boundary coordinates exactly to 0.0 and 1.0 within 1e-13
    doflocs[np.abs(doflocs) < 1e-13] = 0.0
    doflocs[np.abs(doflocs - 1.0) < 1e-13] = 1.0

    mesh_q2 = MeshHex2(doflocs=doflocs, t=m2_lin.t)

    bnd_dict = {k: np.concatenate(v, axis=0) for k, v in bnd_quads.items()}
    stats = {
        "n_elements": int(mesh_q2.nelements),
        "n_vertices_hex8": int(uniq_p8.shape[0]),
        "n_nodes_q2": int(n_q2_nodes),
        "max_shared_q2_node_mismatch": float(max_node_mismatch),
        "n_boundary_quads_sphere": int(bnd_dict["sphere"].shape[0]),
        "n_boundary_quads_cylinder": int(bnd_dict["cylinder"].shape[0]),
        "n_boundary_quads_periodic": int(bnd_dict["periodic"].shape[0]),
        "t_build_s": round(time.perf_counter() - t0, 4),
    }
    return PA12CurvedMeshBundle(
        mesh=mesh_q2,
        params=mp,
        shift=shift,
        boundary_quads=bnd_dict,
        build_stats=stats,
    )


# ---------------------------------------------------------------------------
# Comprehensive geometric & Jacobian audit (analytic vs curved Q2 mesh)
# ---------------------------------------------------------------------------
def _lagrange_q2_1d(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quadratic 1D Lagrange basis on [0, 1] with nodes {0, 0.5, 1} and derivatives."""
    L0 = (1.0 - t) * (1.0 - 2.0 * t)
    L1 = 4.0 * t * (1.0 - t)
    L2 = t * (2.0 * t - 1.0)
    dL0 = 4.0 * t - 3.0
    dL1 = 4.0 - 8.0 * t
    dL2 = 4.0 * t - 1.0
    return np.stack([L0, L1, L2], axis=-1), np.stack([dL0, dL1, dL2], axis=-1)


def audit_pa12_mesh_geometry(
    bundle: PA12CurvedMeshBundle,
    intorder: int = 5,
    surface_n_quad: int = 7,
) -> dict[str, Any]:
    """Audit Jacobian positivity, exact volume/area discrepancy, dense interior-face analytic
    surface discrepancy (sphere & cylinder), and actual transverse/axial/sphere element sizes."""
    t0 = time.perf_counter()
    mesh = bundle.mesh
    mp = bundle.params
    exact = pa12_exact_geometry(mp.c, mp.w)
    shift_val = float(bundle.shift[0])  # 0.0 or 0.5 (isotropic shift)

    # 1. Jacobian audit at all volume quadrature points via skfem Basis
    sbasis = Basis(mesh, ElementHex2(), intorder=intorder)
    DF = sbasis.mapping.DF(sbasis.X)      # (3, 3, ne, nq)
    detDF = sbasis.mapping.detDF(sbasis.X)  # (ne, nq)
    # Check strictly constant sign across all elements and quadrature points
    det_min = float(detDF.min())
    det_max = float(detDF.max())
    same_sign = bool((det_min > 0.0) or (det_max < 0.0))
    abs_det = np.abs(detDF)
    # Scaled Jacobian = |det(DF)| / (||col0|| * ||col1|| * ||col2||) in (0, 1]
    col_norms = np.linalg.norm(DF, axis=0)  # (3, ne, nq)
    col_prod = col_norms[0] * col_norms[1] * col_norms[2]
    scaled_jac = abs_det / np.maximum(col_prod, 1e-300)

    # Element volumes via exact Gaussian integration of 1
    elem_vols = np.sum(sbasis.dx, axis=1)  # (ne,)
    vol_mesh = float(np.sum(elem_vols))
    vol_abs_err = abs(vol_mesh - exact["volume_exact"])
    vol_rel_err = vol_abs_err / exact["volume_exact"]

    # 2. Dense Gauss-Legendre integration & max pointwise discrepancy on curved Q2 boundary faces
    gl_xi, gl_wt = np.polynomial.legendre.leggauss(surface_n_quad)
    t_gl = 0.5 * (gl_xi + 1.0)
    w_gl = 0.5 * gl_wt
    L_gl, dL_gl = _lagrange_q2_1d(t_gl)  # (nq, 3)

    # Also dense uniform sampling (including interior points) for max pointwise discrepancy
    t_unif = np.linspace(0.0, 1.0, 11)
    L_unif, _ = _lagrange_q2_1d(t_unif)  # (11, 3)

    def eval_surface_tag(quads: np.ndarray, kind: str) -> dict[str, float]:
        # quads: (nf, 3, 3, 3)
        # Evaluate at Gauss-Legendre grid (nq x nq) for area & L2 surface discrepancy
        # P(a, b) = sum_{i,j} L_i(a) L_j(b) Q_{i,j}
        pts_gl = np.einsum("ai,bj,fijd->fabd", L_gl, L_gl, quads)
        dP_da = np.einsum("ai,bj,fijd->fabd", dL_gl, L_gl, quads)
        dP_db = np.einsum("ai,bj,fijd->fabd", L_gl, dL_gl, quads)
        cross = np.cross(dP_da, dP_db)
        jac_s = np.linalg.norm(cross, axis=-1)  # (nf, nq, nq)
        w2 = w_gl[:, None] * w_gl[None, :]
        dA = jac_s * w2[None, :, :]
        area = float(np.sum(dA))

        # Exact analytic surface error at quadrature points
        # Map periodically into [-0.5, 0.5]^3 centered on sphere center
        P_rel = ((pts_gl + shift_val) % 1.0) - 0.5
        if kind == "sphere":
            err_gl = np.sqrt(np.sum(P_rel ** 2, axis=-1)) - mp.c
        elif kind == "cylinder":
            # Distance to the closest of the 3 cylinders of radius r
            r = 0.5 * mp.w
            d1 = np.abs(np.sqrt(P_rel[..., 1] ** 2 + P_rel[..., 2] ** 2) - r)
            d2 = np.abs(np.sqrt(P_rel[..., 0] ** 2 + P_rel[..., 2] ** 2) - r)
            d3 = np.abs(np.sqrt(P_rel[..., 0] ** 2 + P_rel[..., 1] ** 2) - r)
            err_gl = np.minimum(np.minimum(d1, d2), d3)
        else:
            err_gl = np.zeros_like(jac_s)

        l2_err = math.sqrt(float(np.sum((err_gl ** 2) * dA)) / max(area, 1e-300))

        # Dense 11x11 uniform grid for max pointwise discrepancy (includes interior, NOT just nodes!)
        pts_u = np.einsum("ai,bj,fijd->fabd", L_unif, L_unif, quads)
        P_u = ((pts_u + shift_val) % 1.0) - 0.5
        if kind == "sphere":
            err_u = np.abs(np.sqrt(np.sum(P_u ** 2, axis=-1)) - mp.c)
        elif kind == "cylinder":
            r = 0.5 * mp.w
            d1 = np.abs(np.sqrt(P_u[..., 1] ** 2 + P_u[..., 2] ** 2) - r)
            d2 = np.abs(np.sqrt(P_u[..., 0] ** 2 + P_u[..., 2] ** 2) - r)
            d3 = np.abs(np.sqrt(P_u[..., 0] ** 2 + P_u[..., 1] ** 2) - r)
            err_u = np.minimum(np.minimum(d1, d2), d3)
        else:
            err_u = np.zeros(pts_u.shape[:-1])

        # Also check exact signed distance phi(x) on dense grid
        phi_u = np.abs(pa12_signed_distance(pts_u.reshape(-1, 3), mp.c, mp.w, shift=shift_val))

        # Face edge lengths (characteristic surface element size)
        e1 = np.linalg.norm(quads[:, 2, 0, :] - quads[:, 0, 0, :], axis=-1)
        e2 = np.linalg.norm(quads[:, 2, 2, :] - quads[:, 0, 2, :], axis=-1)
        e3 = np.linalg.norm(quads[:, 0, 2, :] - quads[:, 0, 0, :], axis=-1)
        e4 = np.linalg.norm(quads[:, 2, 2, :] - quads[:, 2, 0, :], axis=-1)
        edges = np.concatenate([e1, e2, e3, e4])

        return {
            "n_quads": int(quads.shape[0]),
            "area": area,
            "max_surface_err": float(np.max(err_u)),
            "rms_surface_err": float(l2_err),
            "max_signed_dist_err": float(np.max(phi_u)),
            "h_edge_min": float(np.min(edges)),
            "h_edge_mean": float(np.mean(edges)),
            "h_edge_max": float(np.max(edges)),
        }

    sph_audit = eval_surface_tag(bundle.boundary_quads["sphere"], "sphere")
    cyl_audit = eval_surface_tag(bundle.boundary_quads["cylinder"], "cylinder")
    per_audit = eval_surface_tag(bundle.boundary_quads["periodic"], "periodic")

    area_free_mesh = sph_audit["area"] + cyl_audit["area"]
    area_free_abs_err = abs(area_free_mesh - exact["area_free_exact"])
    area_free_rel_err = area_free_abs_err / exact["area_free_exact"]
    area_sph_abs_err = abs(sph_audit["area"] - exact["area_sphere_exact"])
    area_cyl_abs_err = abs(cyl_audit["area"] - exact["area_cylinders_exact"])
    area_per_abs_err = abs(per_audit["area"] - exact["area_periodic_exact"])

    # Combined free-surface interface discrepancy
    max_interface_err = max(sph_audit["max_surface_err"], cyl_audit["max_surface_err"])
    rms_interface_err = math.sqrt(
        (sph_audit["rms_surface_err"] ** 2 * sph_audit["area"] + cyl_audit["rms_surface_err"] ** 2 * cyl_audit["area"])
        / max(area_free_mesh, 1e-300)
    )

    # 3. Actual transverse ligament refinement & global element size metrics
    r = 0.5 * mp.w
    a = mp.core_ratio * r
    h_lig_core_trans = a / mp.m_h
    h_lig_jacket_rad_axis = (r - a) / mp.m_r
    h_lig_jacket_rad_diag = (r - math.sqrt(2.0) * a) / mp.m_r
    h_lig_circum_arc = (2.0 * math.pi * r) / (8 * mp.m_h)
    h_lig_axial = exact["l_exposed"] / mp.m_lig
    h_vol_mean = float(np.mean(elem_vols ** (1.0 / 3.0)))
    h_vol_max = float(np.max(elem_vols ** (1.0 / 3.0)))

    # Watertightness check: every mesh facet has either 1 adjacent element (boundary) or 2 (interior).
    # For canonical shift (0,0,0), tagged boundary quads (sphere + cylinder + periodic) equal all boundary facets.
    # For half-cell shift (0.5,0.5,0.5), periodic facets lie on x,y,z in {0,1} (the cut symmetry planes)
    # while the old x,y,z=0.5 faces are interior, so we verify that all non-periodic boundary facets equal
    # sphere + cylinder quads.
    f2t = mesh.f2t
    bnd_fids = np.flatnonzero(f2t[1] == -1)
    n_bnd_facets = int(len(bnd_fids))
    # Count how many mesh boundary facets lie on the periodic cube boundary x,y,z in {0, 1}
    f_centers = mesh.p[:, mesh.facets[:, bnd_fids]].mean(axis=1)  # (3, n_bnd)
    on_cube_bnd = np.any((np.abs(f_centers) < 1e-10) | (np.abs(f_centers - 1.0) < 1e-10), axis=0)
    n_bnd_periodic_mesh = int(np.sum(on_cube_bnd))
    n_bnd_free_mesh = int(n_bnd_facets - n_bnd_periodic_mesh)
    expected_free_facets = sph_audit["n_quads"] + cyl_audit["n_quads"]
    if abs(shift_val) < 1e-14:
        expected_bnd_facets = expected_free_facets + per_audit["n_quads"]
        watertight_ok = bool(
            n_bnd_facets == expected_bnd_facets
            and n_bnd_free_mesh == expected_free_facets
            and n_bnd_periodic_mesh == per_audit["n_quads"]
        )
    else:
        expected_bnd_facets = expected_free_facets + n_bnd_periodic_mesh
        watertight_ok = bool(n_bnd_free_mesh == expected_free_facets and n_bnd_periodic_mesh > 0)

    # Per-element edge aspect ratio from 8 corner vertices
    p_v, t_v = mesh.p, mesh.t
    edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]
    e_lens = np.stack([np.linalg.norm(p_v[:, t_v[i]] - p_v[:, t_v[j]], axis=0) for i, j in edge_pairs], axis=0)
    elem_ar = e_lens.max(axis=0) / np.maximum(e_lens.min(axis=0), 1e-30)

    return {
        "exact_reference": exact,
        "watertight_boundary_facet_check": {
            "n_boundary_facets_mesh": n_bnd_facets,
            "n_free_boundary_facets_mesh": n_bnd_free_mesh,
            "n_periodic_boundary_facets_mesh": n_bnd_periodic_mesh,
            "n_expected_free_quads": expected_free_facets,
            "n_expected_tagged_quads": expected_bnd_facets,
            "watertight_ok": watertight_ok,
        },
        "aspect_ratio": {
            "max": float(elem_ar.max()),
            "p95": float(np.percentile(elem_ar, 95.0)),
            "median": float(np.median(elem_ar)),
            "mean": float(np.mean(elem_ar)),
        },
        "jacobian": {
            "intorder": int(intorder),
            "same_sign_everywhere": same_sign,
            "detDF_min": det_min,
            "detDF_max": det_max,
            "abs_detDF_min": float(abs_det.min()),
            "abs_detDF_max": float(abs_det.max()),
            "scaled_jacobian_min": float(scaled_jac.min()),
            "scaled_jacobian_p01": float(np.percentile(scaled_jac, 1.0)),
            "scaled_jacobian_mean": float(scaled_jac.mean()),
        },
        "volume_discrepancy": {
            "volume_exact": exact["volume_exact"],
            "volume_mesh": vol_mesh,
            "abs_err": vol_abs_err,
            "rel_err": vol_rel_err,
        },
        "area_discrepancy": {
            "area_free_exact": exact["area_free_exact"],
            "area_free_mesh": area_free_mesh,
            "area_free_abs_err": area_free_abs_err,
            "area_free_rel_err": area_free_rel_err,
            "area_sphere_abs_err": area_sph_abs_err,
            "area_sphere_rel_err": area_sph_abs_err / exact["area_sphere_exact"],
            "area_cylinders_abs_err": area_cyl_abs_err,
            "area_cylinders_rel_err": area_cyl_abs_err / exact["area_cylinders_exact"],
            "area_periodic_exact": exact["area_periodic_exact"],
            "area_periodic_mesh": per_audit["area"],
            "area_periodic_abs_err": area_per_abs_err,
            "area_periodic_rel_err": area_per_abs_err / exact["area_periodic_exact"],
        },
        "interface_discrepancy": {
            "max_free_surface_err": max_interface_err,
            "rms_free_surface_err": rms_interface_err,
            "sphere": sph_audit,
            "cylinder": cyl_audit,
            "periodic": per_audit,
        },
        "ligament_and_mesh_spacings": {
            "n_transverse_ligament_hexes": mp.n_transverse_ligament,
            "n_transverse_ligament_q2_nodes": 2 * mp.n_transverse_ligament + 1,
            "n_circumferential_ligament_arcs": mp.n_circumferential_ligament,
            "n_axial_exposed_ligament_hexes": mp.m_lig,
            "h_lig_core_trans": float(h_lig_core_trans),
            "h_lig_jacket_rad_axis": float(h_lig_jacket_rad_axis),
            "h_lig_jacket_rad_diag": float(h_lig_jacket_rad_diag),
            "h_lig_trans_max": float(max(h_lig_core_trans, h_lig_jacket_rad_axis)),
            "h_lig_circum_arc": float(h_lig_circum_arc),
            "h_lig_axial": float(h_lig_axial),
            "h_sphere_edge_mean": sph_audit["h_edge_mean"],
            "h_sphere_edge_max": sph_audit["h_edge_max"],
            "h_vol_mean": h_vol_mean,
            "h_vol_max": h_vol_max,
        },
        "t_audit_s": round(time.perf_counter() - t0, 4),
    }


if __name__ == "__main__":
    # Quick standalone geometry verification across 3 candidate levels
    levels = [
        ("L1_s1", PA12MeshParams(m_h=1, m_r=1, m_1=1, m_s=1, m_lig=2)),
        ("L2_s2", PA12MeshParams(m_h=2, m_r=2, m_1=2, m_s=2, m_lig=4)),
        ("L3_s3", PA12MeshParams(m_h=3, m_r=3, m_1=3, m_s=3, m_lig=6)),
    ]
    for label, mp in levels:
        b = build_pa12_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        aud = audit_pa12_mesh_geometry(b, intorder=5, surface_n_quad=7)
        print(f"=== {label}: elems={b.build_stats['n_elements']}, q2_nodes={b.build_stats['n_nodes_q2']}, "
              f"build={b.build_stats['t_build_s']}s ===")
        print(f"  watertight={aud['watertight_boundary_facet_check']['watertight_ok']} "
              f"({aud['watertight_boundary_facet_check']['n_boundary_facets_mesh']}/"
              f"{aud['watertight_boundary_facet_check']['n_expected_tagged_quads']}), "
              f"node_mismatch={b.build_stats['max_shared_q2_node_mismatch']:.3e}")
        print(f"  jacobian: same_sign={aud['jacobian']['same_sign_everywhere']}, "
              f"scaled_jac_min={aud['jacobian']['scaled_jacobian_min']:.4f}, "
              f"p01={aud['jacobian']['scaled_jacobian_p01']:.4f}, "
              f"mean={aud['jacobian']['scaled_jacobian_mean']:.4f}")
        print(f"  vol_rel_err={aud['volume_discrepancy']['rel_err']:.3e} "
              f"(abs={aud['volume_discrepancy']['abs_err']:.3e}), "
              f"area_free_rel_err={aud['area_discrepancy']['area_free_rel_err']:.3e}, "
              f"area_per_rel_err={aud['area_discrepancy']['area_periodic_rel_err']:.3e}")
        print(f"  interface max_err={aud['interface_discrepancy']['max_free_surface_err']:.3e} "
              f"(sph={aud['interface_discrepancy']['sphere']['max_surface_err']:.3e}, "
              f"cyl={aud['interface_discrepancy']['cylinder']['max_surface_err']:.3e}), "
              f"rms_err={aud['interface_discrepancy']['rms_free_surface_err']:.3e}")
        sp = aud["ligament_and_mesh_spacings"]
        print(f"  ligament: trans_hex={sp['n_transverse_ligament_hexes']} "
              f"(q2_nodes={sp['n_transverse_ligament_q2_nodes']}), "
              f"circ_arcs={sp['n_circumferential_ligament_arcs']}, "
              f"axial={sp['n_axial_exposed_ligament_hexes']}, "
              f"h_trans_max={sp['h_lig_trans_max']:.5f}, h_sph_max={sp['h_sphere_edge_max']:.5f}")
