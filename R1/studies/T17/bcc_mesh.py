"""Exact analytic curved quadratic hexahedral (MeshHex2 / Q2) mesh generator for the BCC
rounded-node strut unit cell (R=0.27, r=0.06, nu=0.342).

Built directly from the analytic geometry equations of amm/geometry.py (family='struts', kind='bcc'):
  - Nine nodal spheres of radius R = 0.27:
      center sphere at (0.5, 0.5, 0.5) and eight corner spheres at {0, 1}^3
      (two full spheres per unit cell [0, 1]^3).
  - Four capped body-diagonal cylindrical struts of radius r = 0.06 connecting opposite corners
    through (0.5, 0.5, 0.5) (eight exposed full struts / sixteen sphere-cylinder intersection circles).

Uses neither shared-voxel geometry nor exported STL surfaces.
Constructs an O_h-symmetric (48-fold cubic symmetric) and BCC body-centering-symmetric, 100%
conforming 39-block-per-octant (312-block full cell) multi-block curved Q2 hexahedral MeshHex2 in
scikit-fem:
  - Every curved boundary face on the nodal spheres has all 9 Q2 nodes on the exact sphere ||x - c|| = R.
  - Every curved boundary face on the struts has all 9 Q2 nodes on the exact cylinder rho = r.
  - Every sphere-cylinder intersection edge lies on the exact circle s = sqrt(R^2 - r^2), rho = r.
  - Each strut cross-section uses a 3-quad Y-core + 6-quad circular O-grid jacket bridged smoothly
    at the strut midpoint (0.25, 0.25, 0.25) by a D_{3d}-symmetric central cube K_mid (exact
    inversion symmetry between the corner-sphere and center-sphere halves of each octant).
  - Canonical shift (0, 0, 0) naturally exercises all 7 non-zero periodic wrap classes
    (3 faces, 3 edges, 1 corner). Also supports exact half-cell shift (0.5, 0.0, 0.0) mod 1
    without cutting any element to verify unitary Floquet spectral invariance across distinct
    periodic boundary pairings.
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
from skfem import Basis, ElementHex2, MeshHex, MeshHex2

# Default BCC rounded-node parameters (R=0.27, r=0.06, nu=0.342)
BCC_R = 0.27
BCC_r = 0.06
BCC_NU = 0.342


# ---------------------------------------------------------------------------
# Exact analytic BCC geometry formulas (intersections, volume, area, SDF)
# ---------------------------------------------------------------------------
def bcc_exact_geometry(R: float = BCC_R, r: float = BCC_r) -> dict[str, Any]:
    """Closed-form exact geometry, intersection verification, volume, and surface areas
    for the periodic BCC capped-strut and rounded-node union in [0, 1]^3."""
    if not (0.0 < r < R < 0.5):
        raise ValueError(f"Require 0 < r < R < 0.5; got R={R}, r={r}")

    d_center_corner = 0.5 * math.sqrt(3.0)
    if 2.0 * R >= d_center_corner:
        raise ValueError(f"Center and corner spheres overlap: 2R={2*R} >= sqrt(3)/2={d_center_corner}")
    if r * math.sqrt(3.0) >= R:
        raise ValueError(f"Struts intersect outside spheres or cross periodic faces: r*sqrt(3)={r*math.sqrt(3)} >= R={R}")

    s_int = math.sqrt(R * R - r * r)
    h_cap = R - s_int
    l_exposed_full = d_center_corner - 2.0 * s_int
    l_exposed_half = 0.5 * l_exposed_full

    # Geometric intersection clearances
    theta_bcc_rad = math.acos(1.0 / 3.0)
    alpha_strut_rad = math.asin(r / R)
    angular_clearance_rad = theta_bcc_rad - 2.0 * alpha_strut_rad
    # Minimum coordinate on a corner-sphere intersection circle: s_int/sqrt(3) - r*sqrt(2/3)
    x_min_int_circle = s_int / math.sqrt(3.0) - r * math.sqrt(2.0 / 3.0)
    # Periodic-image strut ellipse semi-major axis on a unit-cube face: r * sqrt(3)
    periodic_image_strut_max_radius_on_face = r * math.sqrt(3.0)
    center_sphere_face_clearance = 0.5 - R
    corner_sphere_neighbor_clearance = 1.0 - 2.0 * R
    center_corner_sphere_clearance = d_center_corner - 2.0 * R
    endcap_inside_corner_sphere_margin = R - r
    strut_to_strut_node_margin = R - r * math.sqrt(3.0)

    intersections_valid = bool(
        center_sphere_face_clearance > 0.0
        and corner_sphere_neighbor_clearance > 0.0
        and center_corner_sphere_clearance > 0.0
        and endcap_inside_corner_sphere_margin > 0.0
        and strut_to_strut_node_margin > 0.0
        and angular_clearance_rad > 0.0
        and x_min_int_circle > 0.0
        and l_exposed_full > 0.0
    )
    if not intersections_valid:
        raise ValueError("BCC design intersection assumptions violated for given (R, r)")

    # Exact solid volume: 2 full spheres + 8 exposed cylinders - 16 spherical caps
    v_spheres = 2.0 * (4.0 / 3.0) * math.pi * (R ** 3)
    v_cyls = 8.0 * math.pi * (r ** 2) * l_exposed_full
    v_cap_one = math.pi * (h_cap ** 2) * (3.0 * R - h_cap) / 3.0
    v_caps16 = 16.0 * v_cap_one
    v_exact = v_spheres + v_cyls - v_caps16

    # Exact free surface area: 2 spheres minus 16 spherical caps + 8 cylindrical lateral walls
    a_spheres = 2.0 * (4.0 * math.pi * R * R) - 16.0 * (2.0 * math.pi * R * h_cap)
    a_cyls = 8.0 * (2.0 * math.pi * r * l_exposed_full)
    a_free = a_spheres + a_cyls
    # Exact periodic face cross-section area across all 6 faces of [0, 1]^3:
    # Each face intersects 4 corner sphere octants (4 quarter-disks = 1 full disk of area pi*R^2)
    a_per = 6.0 * math.pi * (R ** 2)

    return {
        "R": float(R),
        "r": float(r),
        "d_center_corner": float(d_center_corner),
        "s_int": float(s_int),
        "h_cap": float(h_cap),
        "l_exposed_full": float(l_exposed_full),
        "l_exposed_half": float(l_exposed_half),
        "theta_bcc_deg": float(math.degrees(theta_bcc_rad)),
        "alpha_strut_cone_deg": float(math.degrees(alpha_strut_rad)),
        "angular_clearance_between_struts_deg": float(math.degrees(angular_clearance_rad)),
        "x_min_int_circle": float(x_min_int_circle),
        "periodic_image_strut_max_radius_on_face": float(periodic_image_strut_max_radius_on_face),
        "center_sphere_face_clearance": float(center_sphere_face_clearance),
        "corner_sphere_neighbor_clearance": float(corner_sphere_neighbor_clearance),
        "center_corner_sphere_clearance": float(center_corner_sphere_clearance),
        "endcap_inside_corner_sphere_margin": float(endcap_inside_corner_sphere_margin),
        "strut_to_strut_node_margin": float(strut_to_strut_node_margin),
        "all_intersections_clean_and_disjoint": intersections_valid,
        "volume_exact": float(v_exact),
        "volume_2_spheres": float(v_spheres),
        "volume_8_cylinders": float(v_cyls),
        "volume_16_caps": float(v_caps16),
        "area_spheres_exact": float(a_spheres),
        "area_cylinders_exact": float(a_cyls),
        "area_free_exact": float(a_free),
        "area_periodic_exact": float(a_per),
    }


def _bcc_segments() -> np.ndarray:
    return np.array(
        [
            ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
            ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0)),
            ((0.0, 1.0, 0.0), (1.0, 0.0, 1.0)),
            ((0.0, 0.0, 1.0), (1.0, 1.0, 0.0)),
        ],
        dtype=np.float64,
    )


def _bcc_nodes() -> np.ndarray:
    return np.array(
        [[0.5, 0.5, 0.5]] + [list(p) for p in itertools.product((0.0, 1.0), repeat=3)],
        dtype=np.float64,
    )


def bcc_signed_distance(
    pts: np.ndarray,
    R: float = BCC_R,
    r: float = BCC_r,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Exact analytic signed distance phi(x) <= 0 inside solid for points (N, 3) in [0, 1]^3.

    Matches amm/geometry.py (family='struts', kind='bcc') identically:
      phi = min(dist_to_4_body_diagonal_segments - r, dist_to_9_bcc_nodes - R).
    If the mesh was shifted by +shift mod 1 relative to the canonical cell, evaluate at
    P_can = (pts - shift) mod 1.
    """
    s_arr = np.asarray(shift, dtype=np.float64)
    P = (np.asarray(pts, dtype=np.float64) - s_arr[None, :]) % 1.0
    segs = _bcc_segments()
    d2 = np.full(len(P), np.inf, dtype=np.float64)
    for a, b in segs:
        ab = b - a
        t = np.clip(((P - a) @ ab) / float(ab @ ab), 0.0, 1.0)
        q = P - a - t[:, None] * ab[None, :]
        d2 = np.minimum(d2, np.einsum("ij,ij->i", q, q))
    phi_s = np.sqrt(d2) - r
    nodes = _bcc_nodes()
    dn = np.min(np.linalg.norm(P[:, None, :] - nodes[None, :, :], axis=2), axis=1) - R
    return np.minimum(phi_s, dn)


# ---------------------------------------------------------------------------
# Geometric interpolation helpers (SLERP, 2D Coons TFI, 3D Gordon-Coons TFI)
# ---------------------------------------------------------------------------
def _slerp(A: np.ndarray, B: np.ndarray, t: np.ndarray, radius: float) -> np.ndarray:
    a = np.asarray(A, dtype=np.float64)
    b = np.asarray(B, dtype=np.float64)
    ua = a / np.linalg.norm(a)
    ub = b / np.linalg.norm(b)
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
    c_u0: np.ndarray,
    c_u1: np.ndarray,
    c_v0: np.ndarray,
    c_v1: np.ndarray,
) -> np.ndarray:
    U = u[:, None, None]
    V = v[None, :, None]
    p00, p10 = c_u0[0], c_u0[-1]
    p01, p11 = c_u1[0], c_u1[-1]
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
    F = _tfi_2d(u, v, c_u0, c_u1, c_v0, c_v1)
    nrm = np.linalg.norm(F, axis=-1, keepdims=True)
    return radius * (F / nrm)


def _tfi_3d(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    F_u0: np.ndarray,
    F_u1: np.ndarray,
    F_v0: np.ndarray,
    F_v1: np.ndarray,
    F_w0: np.ndarray,
    F_w1: np.ndarray,
) -> np.ndarray:
    U = u[:, None, None, None]
    V = v[None, :, None, None]
    W = w[None, None, :, None]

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

    E_00w, E_10w, E_01w, E_11w = F_u0[0, :, :], F_u1[0, :, :], F_u0[-1, :, :], F_u1[-1, :, :]
    E_0v0, E_1v0, E_0v1, E_1v1 = F_u0[:, 0, :], F_u1[:, 0, :], F_u0[:, -1, :], F_u1[:, -1, :]
    E_u00, E_u10, E_u01, E_u11 = F_v0[:, 0, :], F_v1[:, 0, :], F_v0[:, -1, :], F_v1[:, -1, :]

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

    C000, C100 = F_u0[0, 0], F_u1[0, 0]
    C010, C110 = F_u0[-1, 0], F_u1[-1, 0]
    C001, C101 = F_u0[0, -1], F_u1[0, -1]
    C011, C111 = F_u0[-1, -1], F_u1[-1, -1]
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


def _seg(A: np.ndarray, B: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (1.0 - t[:, None]) * A[None, :] + t[:, None] * B[None, :]


def _permute_block(G: np.ndarray, perm: tuple[int, int, int]) -> np.ndarray:
    return G[..., list(perm)].copy()


# ---------------------------------------------------------------------------
# 39-block octant builder (19 corner-sphere + 19 center-sphere + 1 K_mid)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BCCMeshParams:
    m_c: int      # Y-core subdivisions per strut sector (and inner cube B0 / bridge cube K_mid)
    m_r: int      # radial layers in strut circular O-ring jacket & outer sphere radial shell
    m_in: int     # meridional/axial subdivisions from B0 to sphere-cylinder intersection
    m_ax: int     # axial subdivisions per half-strut between sphere cap and K_mid
    R: float = BCC_R
    r: float = BCC_r
    # Fixed dimensionless skeleton parameters (tuned once for high scaled Jacobian, level-independent)
    a1_ratio: float = 0.45     # A_x = (a1_ratio * R, 0, 0)
    a2_ratio: float = 0.33     # A_xy = (a2_ratio * R, a2_ratio * R, 0)
    q_ratio: float = 0.265     # Q = (q_ratio * R, q_ratio * R, q_ratio * R)
    beta_core: float = 0.49    # inner strut-cap core radius / r at both I_xy and I_x
    beta_mid: float = 0.51     # K_mid equatorial ring radius / r
    s_p_drop: float = 0.037    # axial drop of cap pole P below s_int
    s_i1_drop: float = 0.023   # axial drop of cap meridian I_xy below s_int
    s_i2_drop: float = 0.013   # axial drop of cap bisector I_x below s_int
    mid_axial_stretch: float = 0.67  # axial stretch factor of K_mid
    outer_zig_ratio: float = 0.61    # fraction of K_mid zigzag applied on outer cylinder ring

    @property
    def n_transverse_strut(self) -> int:
        """Exact number of Q2 hexahedral elements across a circular strut diameter."""
        return 2 * (self.m_c + self.m_r)

    @property
    def n_circumferential_strut(self) -> int:
        """Exact number of Q2 circular arcs around a full strut circumference."""
        return 6 * self.m_c

    @property
    def n_axial_exposed_strut(self) -> int:
        """Exact number of Q2 elements along a full exposed strut (two halves + bridge core)."""
        return 2 * self.m_ax

    @property
    def n_elements_per_octant(self) -> int:
        mc, mr, mi, ma = self.m_c, self.m_r, self.m_in, self.m_ax
        half = mc ** 3 + 3 * mi * (mc ** 2) + 6 * mi * mr * mc + 3 * ma * (mc ** 2) + 6 * ma * mr * mc
        return 2 * half + mc ** 3

    @property
    def n_elements_total(self) -> int:
        return 8 * self.n_elements_per_octant

    def to_dict(self) -> dict[str, Any]:
        return {
            "m_c": self.m_c,
            "m_r": self.m_r,
            "m_in": self.m_in,
            "m_ax": self.m_ax,
            "R": self.R,
            "r": self.r,
            "a1_ratio": self.a1_ratio,
            "a2_ratio": self.a2_ratio,
            "q_ratio": self.q_ratio,
            "beta_core": self.beta_core,
            "beta_mid": self.beta_mid,
            "s_p_drop": self.s_p_drop,
            "s_i1_drop": self.s_i1_drop,
            "s_i2_drop": self.s_i2_drop,
            "mid_axial_stretch": self.mid_axial_stretch,
            "outer_zig_ratio": self.outer_zig_ratio,
            "n_transverse_strut_hexes": self.n_transverse_strut,
            "n_transverse_strut_q2_nodes": 2 * self.n_transverse_strut + 1,
            "n_circumferential_strut_arcs": self.n_circumferential_strut,
            "n_axial_exposed_strut_jacket_hexes": self.n_axial_exposed_strut,
            "n_axial_exposed_strut_core_hexes": 2 * self.m_ax + self.m_c,
            "n_elements_per_octant": self.n_elements_per_octant,
            "n_elements_total": self.n_elements_total,
        }


def _build_octant_blocks(mp: BCCMeshParams) -> list[tuple[str, np.ndarray, dict[str, str]]]:
    """Build all 39 structured Q2 node blocks in the primary octant [0, 0.5]^3:
      - 19 blocks in the corner-sphere half (around (0, 0, 0) + lower half-strut)
      - 19 blocks in the center-sphere half (exact point inversion across (0.25, 0.25, 0.25))
      - 1 central strut bridge cube K_mid centered at (0.25, 0.25, 0.25).
    """
    R = mp.R
    r = mp.r
    s_int = math.sqrt(R * R - r * r)
    s_mid = 0.25 * math.sqrt(3.0)

    mc, mr, mi, ma = mp.m_c, mp.m_r, mp.m_in, mp.m_ax
    uc = np.linspace(0.0, 1.0, 2 * mc + 1)
    ur = np.linspace(0.0, 1.0, 2 * mr + 1)
    ui = np.linspace(0.0, 1.0, 2 * mi + 1)
    ua = np.linspace(0.0, 1.0, 2 * ma + 1)

    # Orthonormal basis around body diagonal n_hat = (1, 1, 1) / sqrt(3)
    n_hat = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    e_xy = np.array([1.0, 1.0, -2.0], dtype=np.float64) / math.sqrt(6.0)
    e_yz = np.array([-2.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(6.0)
    e_zx = np.array([1.0, -2.0, 1.0], dtype=np.float64) / math.sqrt(6.0)
    e_x = np.array([2.0, -1.0, -1.0], dtype=np.float64) / math.sqrt(6.0)
    t_x1 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)

    # 60-degree unit circular arc from e_xy (w=0) to e_x (w=1)
    ang = (math.pi / 3.0) * uc  # (nc,)
    u_arc = np.cos(ang)[:, None] * e_xy[None, :] + np.sin(ang)[:, None] * t_x1[None, :]  # (nc, 3)

    # 1. Inner cube B0 at origin (0, 0, 0)
    a1 = mp.a1_ratio * R
    a2 = mp.a2_ratio * R
    qv = mp.q_ratio * R
    O = np.array([0.0, 0.0, 0.0])
    Ax = np.array([a1, 0.0, 0.0])
    Ay = np.array([0.0, a1, 0.0])
    Az = np.array([0.0, 0.0, a1])
    Axy = np.array([a2, a2, 0.0])
    Ayz = np.array([0.0, a2, a2])
    Azx = np.array([a2, 0.0, a2])
    Q = np.array([qv, qv, qv])

    B0_c = np.array([
        [[O, Az], [Ay, Ayz]],
        [[Ax, Azx], [Axy, Q]],
    ], dtype=np.float64)  # (2, 2, 2, 3)
    Uc = uc[:, None, None, None]
    Vc = uc[None, :, None, None]
    Wc = uc[None, None, :, None]
    G_B0 = (
        (1 - Uc) * (1 - Vc) * (1 - Wc) * B0_c[0, 0, 0]
        + Uc * (1 - Vc) * (1 - Wc) * B0_c[1, 0, 0]
        + (1 - Uc) * Vc * (1 - Wc) * B0_c[0, 1, 0]
        + Uc * Vc * (1 - Wc) * B0_c[1, 1, 0]
        + (1 - Uc) * (1 - Vc) * Wc * B0_c[0, 0, 1]
        + Uc * (1 - Vc) * Wc * B0_c[1, 0, 1]
        + (1 - Uc) * Vc * Wc * B0_c[0, 1, 1]
        + Uc * Vc * Wc * B0_c[1, 1, 1]
    )

    # 2. Strut-cap interface vertices & exact sphere/circle boundary curves
    P = (s_int - mp.s_p_drop) * n_hat
    I_xy = (s_int - mp.s_i1_drop) * n_hat + (mp.beta_core * r) * e_xy
    I_zx = (s_int - mp.s_i1_drop) * n_hat + (mp.beta_core * r) * e_zx
    I_x = (s_int - mp.s_i2_drop) * n_hat + (mp.beta_core * r) * e_x

    C_xy = s_int * n_hat + r * e_xy
    C_x = s_int * n_hat + r * e_x
    c_int_arc = s_int * n_hat[None, :] + r * u_arc  # (nc, 3) exact sphere & cylinder intersection

    Vx = np.array([R, 0.0, 0.0])
    Mxy = np.array([R / math.sqrt(2.0), R / math.sqrt(2.0), 0.0])

    # 3. Central bridge cube K_mid centered at M = (0.25, 0.25, 0.25)
    M_mid = np.array([0.25, 0.25, 0.25], dtype=np.float64)
    rho_m = mp.beta_mid * r
    d_m = rho_m * math.sqrt(1.5)
    az = mp.mid_axial_stretch
    b1 = d_m * ((az / math.sqrt(3.0)) * n_hat + math.sqrt(2.0 / 3.0) * e_xy)
    b2 = d_m * ((az / math.sqrt(3.0)) * n_hat + math.sqrt(2.0 / 3.0) * e_yz)
    b3 = d_m * ((az / math.sqrt(3.0)) * n_hat + math.sqrt(2.0 / 3.0) * e_zx)
    delta_s_mid = (az * d_m) / (2.0 * math.sqrt(3.0))
    delta_s_out = mp.outer_zig_ratio * delta_s_mid

    def W_mid(ii: float, jj: float, kk: float) -> np.ndarray:
        return M_mid + (ii - 0.5) * b1 + (jj - 0.5) * b2 + (kk - 0.5) * b3

    # Build K_mid grid (uc, uc, uc)
    G_Kmid = (
        M_mid[None, None, None, :]
        + (Uc - 0.5) * b1[None, None, None, :]
        + (Vc - 0.5) * b2[None, None, None, :]
        + (Wc - 0.5) * b3[None, None, None, :]
    )

    # Bottom face j=0 of K_mid matches Sector X of lower half-strut:
    # u_c along b1 (W000 -> W100 at e_xy), w_c along b3 (W000 -> W001 at e_zx)
    # Wait: let's match (v, w) orientation with Core_in_X:
    # In Core_in_X: u in [0,1] from B0 to cap; v in [0,1] along (Q->Axy) & (P->I_xy); w in [0,1] along (Q->Azx) & (P->I_zx)
    # So at (v=0,w=0): Q -> P -> W000
    # At (v=1,w=0): Axy -> I_xy -> W100
    # At (v=0,w=1): Azx -> I_zx -> W001
    # At (v=1,w=1): Ax -> I_x -> W101!
    W000 = W_mid(0.0, 0.0, 0.0)
    W100 = W_mid(1.0, 0.0, 0.0)
    W001 = W_mid(0.0, 0.0, 1.0)
    W101 = W_mid(1.0, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Corner-sphere half blocks (19 blocks)
    # ------------------------------------------------------------------
    corner_blocks: list[tuple[str, np.ndarray, dict[str, str]]] = []

    # (a) B0: periodic faces at u0 (x=0), v0 (y=0), w0 (z=0)
    corner_blocks.append(("B0", G_B0, {"u0": "periodic", "v0": "periodic", "w0": "periodic"}))

    # (b) Core_in_X: trilinear block from Face X of B0 (Q, Axy, Azx, Ax) to cap (P, I_xy, I_zx, I_x)
    # Indexed (u in ui, v in uc, w in uc):
    #   u=0: G_B0[-1, ::-1, ::-1] -> check!
    #     G_B0[-1, -1, -1] = Q  -> (v=0, w=0)
    #     G_B0[-1, -1,  0] = Axy -> (v=1, w=0)? No: G_B0[i=1, j=1, k=0] = Axy, G_B0[i=1, j=0, k=1] = Azx, G_B0[i=1, j=0, k=0] = Ax!
    #     So F_b0_x[v, w] = G_B0[-1, len(uc)-1 - w_idx, len(uc)-1 - v_idx]
    #     Let's verify:
    #       v=0 (idx 0), w=0 (idx 0) -> j=1, k=1 -> Q
    #       v=1 (idx -1), w=0 (idx 0) -> j=1, k=0 -> Axy! (Wait: j is 2nd axis, k is 3rd axis! So v flips k, w flips j!)
    F_core_u0 = G_B0[-1, ::-1, ::-1].transpose(1, 0, 2)  # (v, w, 3): (0,0)=Q, (1,0)=Axy, (0,1)=Azx, (1,1)=Ax
    assert np.linalg.norm(F_core_u0[0, 0] - Q) < 1e-14
    assert np.linalg.norm(F_core_u0[-1, 0] - Axy) < 1e-14
    assert np.linalg.norm(F_core_u0[0, -1] - Azx) < 1e-14
    assert np.linalg.norm(F_core_u0[-1, -1] - Ax) < 1e-14

    F_core_u1 = (
        (1 - uc[:, None, None]) * (1 - uc[None, :, None]) * P
        + uc[:, None, None] * (1 - uc[None, :, None]) * I_xy
        + (1 - uc[:, None, None]) * uc[None, :, None] * I_zx
        + uc[:, None, None] * uc[None, :, None] * I_x
    )
    G_Core_in_X = (1 - ui[:, None, None, None]) * F_core_u0[None, :, :, :] + ui[:, None, None, None] * F_core_u1[None, :, :, :]

    for pname, perm in [("Core_in_X", (0, 1, 2)), ("Core_in_Y", (2, 0, 1)), ("Core_in_Z", (1, 2, 0))]:
        corner_blocks.append((pname, _permute_block(G_Core_in_X, perm), {}))

    # (c) Sph_X1: connects Side 1 of Core_in_X (v=1 face of Core_in_X: Axy->Ax at u=0, I_xy->I_x at u=1)
    #     outward to exact sphere face (Mxy->Vx at u=0, C_xy->C_x at u=1)!
    #     Grid: (u in ui, v in ur, w in uc):
    #       u=0: coordinate plane z=0 (periodic face!)
    #       u=1: cap O-ring base (matches StrutRing_bot_X1 u=0!)
    #       v=0: matches G_Core_in_X[:, -1, :, :] (shape (ni, nc, 3))
    #       v=1: EXACT SPHERE FACE (shape (ni, nc, 3))
    #       w=0: plane x=y (matches Sph_Y2)
    #       w=1: plane y=z (matches Sph_X2)
    F_sph_v0 = G_Core_in_X[:, -1, :, :]  # (ni, nc, 3): u=0: Axy->Ax, u=1: I_xy->I_x
    c_sph_u0 = _slerp(Mxy, Vx, uc, R)    # (nc, 3) on z=0 and sphere
    c_sph_u1 = c_int_arc                  # (nc, 3) on intersection circle
    c_sph_w0 = _slerp(Mxy, C_xy, ui, R)  # (ni, 3) on x=y and sphere
    c_sph_w1 = _slerp(Vx, C_x, ui, R)    # (ni, 3) on y=z and sphere
    F_sph_v1 = _tfi_2d_sphere(ui, uc, c_sph_w0, c_sph_w1, c_sph_u0, c_sph_u1, R)  # (ni, nc, 3)

    # Bottom face u=0 (on z=0): linear in v between F_sph_v0[0] (Axy->Ax) and c_sph_u0 (Mxy->Vx)
    F_sph_u0 = (1 - ur[:, None, None]) * F_sph_v0[0, None, :, :] + ur[:, None, None] * c_sph_u0[None, :, :]
    # Top face u=1 (cap O-ring): linear in v between F_sph_v0[-1] (I_xy->I_x) and c_sph_u1 (C_xy->C_x)
    F_sph_u1 = (1 - ur[:, None, None]) * F_sph_v0[-1, None, :, :] + ur[:, None, None] * c_sph_u1[None, :, :]
    # Side face w=0 (plane x=y): linear in v between F_sph_v0[:, 0] (Axy->I_xy) and c_sph_w0 (Mxy->C_xy)
    F_sph_w0 = (1 - ur[None, :, None]) * F_sph_v0[:, None, 0, :] + ur[None, :, None] * c_sph_w0[:, None, :]
    # Side face w=1 (plane y=z): linear in v between F_sph_v0[:, -1] (Ax->I_x) and c_sph_w1 (Vx->C_x)
    F_sph_w1 = (1 - ur[None, :, None]) * F_sph_v0[:, None, -1, :] + ur[None, :, None] * c_sph_w1[:, None, :]

    G_Sph_X1 = _tfi_3d(ui, ur, uc, F_sph_u0, F_sph_u1, F_sph_v0, F_sph_v1, F_sph_w0, F_sph_w1)

    for pname, perm in [
        ("Sph_X1", (0, 1, 2)),
        ("Sph_X2", (0, 2, 1)),
        ("Sph_Y1", (2, 0, 1)),
        ("Sph_Y2", (1, 0, 2)),
        ("Sph_Z1", (1, 2, 0)),
        ("Sph_Z2", (2, 1, 0)),
    ]:
        corner_blocks.append((pname, _permute_block(G_Sph_X1, perm), {"u0": "periodic", "v1": "sphere"}))

    # (d) StrutCore_bot_X: connects cap core F_core_u1 (P, I_xy, I_zx, I_x) to K_mid bottom face j=0 (W000, W100, W001, W101)
    F_kmid_j0 = G_Kmid[:, 0, :, :]  # (v=i, w=k, 3): (0,0)=W000, (1,0)=W100, (0,1)=W001, (1,1)=W101
    assert np.linalg.norm(F_kmid_j0[0, 0] - W000) < 1e-14
    assert np.linalg.norm(F_kmid_j0[-1, 0] - W100) < 1e-14
    assert np.linalg.norm(F_kmid_j0[0, -1] - W001) < 1e-14
    assert np.linalg.norm(F_kmid_j0[-1, -1] - W101) < 1e-14

    G_StrutCore_X = (1 - ua[:, None, None, None]) * F_core_u1[None, :, :, :] + ua[:, None, None, None] * F_kmid_j0[None, :, :, :]
    for pname, perm in [("StrutCore_X", (0, 1, 2)), ("StrutCore_Y", (2, 0, 1)), ("StrutCore_Z", (1, 2, 0))]:
        corner_blocks.append((pname, _permute_block(G_StrutCore_X, perm), {}))

    # (e) StrutRing_bot_X1: connects cap O-ring F_sph_u1 to equatorial zigzag ring around K_mid,
    #     with outer face v=1 lying 100% on the exact circular cylinder rho = r!
    #     Grid: (u in ua, v in ur, w in uc):
    #       v=0: Side 1 of StrutCore_bot_X = G_StrutCore_X[:, -1, :, :] (shape (na, nc, 3))
    #       v=1: EXACT CYLINDER FACE s(u, w) * n_hat + r * u_arc(w)
    F_sr_v0 = G_StrutCore_X[:, -1, :, :]  # (na, nc, 3)
    s_zig_w = s_mid + (2.0 * uc - 1.0) * delta_s_out  # (nc,): at w=0 (e_xy) -> s_mid - d, at w=1 (e_x) -> s_mid + d
    s_cyl_uw = (1.0 - ua[:, None]) * s_int + ua[:, None] * s_zig_w[None, :]  # (na, nc)
    F_sr_v1 = s_cyl_uw[:, :, None] * n_hat[None, None, :] + r * u_arc[None, :, :]  # (na, nc, 3)
    # Linear in radial parameter v in ur between inner core face F_sr_v0 and exact cylinder F_sr_v1!
    # Check: at u=0, F_sr_v0[0] == F_sph_v0[-1] and F_sr_v1[0] == c_int_arc, so linear in v matches F_sph_u1 IDENTICALLY!
    G_StrutRing_X1 = (1.0 - ur[None, :, None, None]) * F_sr_v0[:, None, :, :] + ur[None, :, None, None] * F_sr_v1[:, None, :, :]
    assert np.max(np.abs(G_StrutRing_X1[0] - F_sph_u1)) < 1e-13

    for pname, perm in [
        ("StrutRing_X1", (0, 1, 2)),
        ("StrutRing_X2", (0, 2, 1)),
        ("StrutRing_Y1", (2, 0, 1)),
        ("StrutRing_Y2", (1, 0, 2)),
        ("StrutRing_Z1", (1, 2, 0)),
        ("StrutRing_Z2", (2, 1, 0)),
    ]:
        corner_blocks.append((pname, _permute_block(G_StrutRing_X1, perm), {"v1": "cylinder"}))

    # ------------------------------------------------------------------
    # Assemble full 39-block octant [0, 0.5]^3:
    #   19 corner-sphere blocks + 19 inverted center-sphere blocks + K_mid
    # Note: the inverted center-sphere blocks' u0/v0/w0 faces lie on x,y,z = 0.5
    # (interior symmetry planes of the full unit cell [0,1]^3, NOT periodic boundaries!).
    # ------------------------------------------------------------------
    octant_blocks: list[tuple[str, np.ndarray, dict[str, str]]] = []
    for bname, G, btags in corner_blocks:
        octant_blocks.append((f"corner_{bname}", G, dict(btags)))

    for bname, G, btags in corner_blocks:
        G_inv = 0.5 - G
        # Remove 'periodic' tag on center-sphere symmetry planes x,y,z=0.5 (interior in canonical [0,1]^3)
        inv_tags = {k: v for k, v in btags.items() if v != "periodic"}
        octant_blocks.append((f"center_{bname}", G_inv, inv_tags))

    octant_blocks.append(("K_mid", G_Kmid, {}))
    assert len(octant_blocks) == 39
    return octant_blocks


# ---------------------------------------------------------------------------
# Full 8-octant curved MeshHex2 assembly (matches skfem_bloch / pa12_mesh)
# ---------------------------------------------------------------------------
def _get_hex_stencils() -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Query skfem's exact local 8-corner and 27-node ElementHex2 stencils on {0, 1, 2}^3."""
    m1 = MeshHex.init_tensor(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    m2 = MeshHex2.from_mesh(m1)
    corners = [
        tuple(int(round(2.0 * float(c))) for c in m1.p[:, m1.t[k, 0]])
        for k in range(8)
    ]
    ed = m2.dofs.element_dofs[:, 0]
    stencil27 = [
        tuple(int(round(2.0 * float(c))) for c in m2.doflocs[:, ed[loc]])
        for loc in range(27)
    ]
    return corners, stencil27


_HEX8_CORNERS, _HEX2_STENCIL = _get_hex_stencils()


def _ensure_positive_block(G: np.ndarray, btags: dict[str, str]) -> tuple[np.ndarray, dict[str, str]]:
    du = G[1, 0, 0] - G[0, 0, 0]
    dv = G[0, 1, 0] - G[0, 0, 0]
    dw = G[0, 0, 1] - G[0, 0, 0]
    if float(np.dot(np.cross(du, dv), dw)) < 0.0:
        G_new = G[::-1, :, :, :].copy()
        swap = {"u0": "u1", "u1": "u0", "v0": "v0", "v1": "v1", "w0": "w0", "w1": "w1"}
        return G_new, {swap[k]: v for k, v in btags.items()}
    return G, dict(btags)


def _dedup_coords(coords: np.ndarray, round_decimals: int = 10) -> tuple[np.ndarray, np.ndarray]:
    key = np.round(coords, decimals=round_decimals)
    key[key == 0.0] = 0.0
    dt = np.dtype((np.void, key.dtype.itemsize * 3))
    key_view = np.ascontiguousarray(key).view(dt).ravel()
    _, first_idx, inv = np.unique(key_view, return_index=True, return_inverse=True)
    return coords[first_idx].copy(), inv


@dataclass
class BCCCurvedMeshBundle:
    mesh: MeshHex2
    params: BCCMeshParams
    shift: tuple[float, float, float]
    boundary_quads: dict[str, np.ndarray]
    build_stats: dict[str, Any]


def build_bcc_curved_mesh(
    mp: BCCMeshParams,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> BCCCurvedMeshBundle:
    """Build the full 8-octant periodic curved Q2 MeshHex2 for the BCC unit cell in [0, 1]^3.

    shift:
      - (0.0, 0.0, 0.0): canonical BCC centering (center sphere at (0.5, 0.5, 0.5), corner
        spheres at {0, 1}^3 — exercises all 7 non-zero periodic wrap classes).
      - (0.5, 0.0, 0.0): exact half-cell x-shift without cutting any element (moves center sphere
        to x in {0, 1} faces and corner spheres to x = 0.5 edges for non-trivial Floquet invariance).
      - Any component in {0.0, 0.5} is supported cleanly without cutting elements.
    """
    t0 = time.perf_counter()
    for s in shift:
        if abs(s) > 1e-14 and abs(s - 0.5) > 1e-14:
            raise ValueError(f"Only shift components in {{0.0, 0.5}} preserve uncut octant elements; got {shift}")

    oct_blocks = _build_octant_blocks(mp)

    all_hex8_pts: list[np.ndarray] = []
    all_hex27_pts: list[np.ndarray] = []
    bnd_quads: dict[str, list[np.ndarray]] = {"sphere": [], "cylinder": [], "periodic": []}

    # Reflect the primary octant [0, 0.5]^3 across x=0.5, y=0.5, z=0.5 for the 8 octants:
    # For oct_idx (ix, iy, iz) in {0, 1}^3:
    #   coord_d = G_d if i_d == 0 else (1.0 - G_d)
    # Then apply uncut half-cell shift per axis: if s_d == 0.5, swap [0, 0.5] <-> [0.5, 1.0].
    for ix, iy, iz in itertools.product((0, 1), repeat=3):
        idx_vec = (ix, iy, iz)
        for bname, G_oct, btags in oct_blocks:
            G = G_oct.copy()
            for d, bit in enumerate(idx_vec):
                if bit == 1:
                    G[..., d] = 1.0 - G[..., d]
                if abs(shift[d] - 0.5) < 1e-14:
                    # Octant lies strictly in [0, 0.5] (bit==0) or [0.5, 1.0] (bit==1)
                    G[..., d] = G[..., d] + (0.5 if bit == 0 else -0.5)

            # Determine periodic tags accurately after any half-cell shift
            # Keep sphere/cylinder tags; detect periodic faces directly on x,y,z in {0, 1}
            clean_tags = {k: v for k, v in btags.items() if v in ("sphere", "cylinder")}
            G, eff_btags = _ensure_positive_block(G, clean_tags)

            nu = (G.shape[0] - 1) // 2
            nv = (G.shape[1] - 1) // 2
            nw = (G.shape[2] - 1) // 2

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

            # Extract tagged sphere / cylinder quads and detect periodic cube-boundary quads
            face_slices = {
                "u0": G[0, :, :, :],
                "u1": G[-1, :, :, :],
                "v0": G[:, 0, :, :],
                "v1": G[:, -1, :, :],
                "w0": G[:, :, 0, :],
                "w1": G[:, :, -1, :],
            }
            for fkey, F in face_slices.items():
                tag = eff_btags.get(fkey)
                if tag is None:
                    # Check if entire face lies on a unit-cube boundary plane x_d in {0, 1}
                    if (
                        np.all(np.abs(F[..., 0]) < 1e-11)
                        or np.all(np.abs(F[..., 0] - 1.0) < 1e-11)
                        or np.all(np.abs(F[..., 1]) < 1e-11)
                        or np.all(np.abs(F[..., 1] - 1.0) < 1e-11)
                        or np.all(np.abs(F[..., 2]) < 1e-11)
                        or np.all(np.abs(F[..., 2] - 1.0) < 1e-11)
                    ):
                        tag = "periodic"
                if tag is not None:
                    na = (F.shape[0] - 1) // 2
                    nb = (F.shape[1] - 1) // 2
                    quads = np.empty((na * nb, 3, 3, 3), dtype=np.float64)
                    idx = 0
                    for ia in range(na):
                        for ib in range(nb):
                            quads[idx] = F[2 * ia : 2 * ia + 3, 2 * ib : 2 * ib + 3, :]
                            idx += 1
                    bnd_quads[tag].append(quads)

    H8 = np.concatenate(all_hex8_pts, axis=0)
    H27 = np.concatenate(all_hex27_pts, axis=0)
    ne_total = H8.shape[0]
    assert ne_total == mp.n_elements_total

    uniq_p8, inv8 = _dedup_coords(H8.reshape(-1, 3), round_decimals=10)
    t8 = inv8.reshape(ne_total, 8).T.astype(np.int64)
    m_lin = MeshHex(uniq_p8.T.copy(), t8)

    m2_lin = MeshHex2.from_mesh(m_lin)
    ed = m2_lin.dofs.element_dofs  # (27, ne_total)
    n_q2_nodes = m2_lin.doflocs.shape[1]

    doflocs = np.full((3, n_q2_nodes), np.nan, dtype=np.float64)
    assigned = np.zeros(n_q2_nodes, dtype=bool)
    max_node_mismatch = 0.0
    for loc in range(27):
        gids = ed[loc]
        coords = H27[:, loc, :]
        first_mask = ~assigned[gids]
        if np.any(first_mask):
            doflocs[:, gids[first_mask]] = coords[first_mask].T
            assigned[gids[first_mask]] = True
        diff = float(np.max(np.abs(doflocs[:, gids].T - coords)))
        if diff > max_node_mismatch:
            max_node_mismatch = diff

    if not np.all(assigned):
        raise RuntimeError("Some MeshHex2 nodes were never assigned curved coordinates")
    if max_node_mismatch > 1e-11:
        raise RuntimeError(f"Curved Q2 node conformity mismatch: {max_node_mismatch:.3e}")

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
    return BCCCurvedMeshBundle(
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
    L0 = (1.0 - t) * (1.0 - 2.0 * t)
    L1 = 4.0 * t * (1.0 - t)
    L2 = t * (2.0 * t - 1.0)
    dL0 = 4.0 * t - 3.0
    dL1 = 4.0 - 8.0 * t
    dL2 = 4.0 * t - 1.0
    return np.stack([L0, L1, L2], axis=-1), np.stack([dL0, dL1, dL2], axis=-1)


def audit_bcc_mesh_geometry(
    bundle: BCCCurvedMeshBundle,
    intorder: int = 5,
    surface_n_quad: int = 7,
) -> dict[str, Any]:
    """Audit Jacobian positivity, exact volume/area discrepancy, dense interior-face analytic
    surface discrepancy (sphere & cylinder), and actual transverse/axial/sphere element sizes."""
    t0 = time.perf_counter()
    mesh = bundle.mesh
    mp = bundle.params
    exact = bcc_exact_geometry(mp.R, mp.r)
    shift_arr = np.asarray(bundle.shift, dtype=np.float64)
    nodes = _bcc_nodes()
    segs = _bcc_segments()

    # 1. Volume Jacobian audit at all volume quadrature points
    sbasis = Basis(mesh, ElementHex2(), intorder=intorder)
    DF = sbasis.mapping.DF(sbasis.X)       # (3, 3, ne, nq)
    detDF = sbasis.mapping.detDF(sbasis.X) # (ne, nq)
    det_min = float(detDF.min())
    det_max = float(detDF.max())
    same_sign = bool((det_min > 0.0) or (det_max < 0.0))
    abs_det = np.abs(detDF)
    col_norms = np.linalg.norm(DF, axis=0)
    col_prod = col_norms[0] * col_norms[1] * col_norms[2]
    scaled_jac = abs_det / np.maximum(col_prod, 1e-300)

    elem_vols = np.sum(sbasis.dx, axis=1)
    vol_mesh = float(np.sum(elem_vols))
    vol_abs_err = abs(vol_mesh - exact["volume_exact"])
    vol_rel_err = vol_abs_err / exact["volume_exact"]

    # 2. Dense Gauss-Legendre & 11x11 uniform interior-face discrepancy checks
    gl_xi, gl_wt = np.polynomial.legendre.leggauss(surface_n_quad)
    t_gl = 0.5 * (gl_xi + 1.0)
    w_gl = 0.5 * gl_wt
    L_gl, dL_gl = _lagrange_q2_1d(t_gl)

    t_unif = np.linspace(0.0, 1.0, 11)
    L_unif, _ = _lagrange_q2_1d(t_unif)

    def _surface_err(pts_flat: np.ndarray, kind: str) -> np.ndarray:
        P_can = (pts_flat - shift_arr[None, :]) % 1.0
        if kind == "sphere":
            dn = np.min(np.linalg.norm(P_can[:, None, :] - nodes[None, :, :], axis=2), axis=1)
            return np.abs(dn - mp.R)
        if kind == "cylinder":
            d2 = np.full(len(P_can), np.inf, dtype=np.float64)
            for a, b in segs:
                ab = b - a
                t = np.clip(((P_can - a) @ ab) / float(ab @ ab), 0.0, 1.0)
                q = P_can - a - t[:, None] * ab[None, :]
                d2 = np.minimum(d2, np.einsum("ij,ij->i", q, q))
            return np.abs(np.sqrt(d2) - mp.r)
        return np.zeros(len(P_can), dtype=np.float64)

    def eval_surface_tag(quads: np.ndarray, kind: str) -> dict[str, float]:
        pts_gl = np.einsum("ai,bj,fijd->fabd", L_gl, L_gl, quads)
        dP_da = np.einsum("ai,bj,fijd->fabd", dL_gl, L_gl, quads)
        dP_db = np.einsum("ai,bj,fijd->fabd", L_gl, dL_gl, quads)
        jac_s = np.linalg.norm(np.cross(dP_da, dP_db), axis=-1)
        w2 = w_gl[:, None] * w_gl[None, :]
        dA = jac_s * w2[None, :, :]
        area = float(np.sum(dA))

        err_gl = _surface_err(pts_gl.reshape(-1, 3), kind).reshape(jac_s.shape)
        l2_err = math.sqrt(float(np.sum((err_gl ** 2) * dA)) / max(area, 1e-300))

        pts_u = np.einsum("ai,bj,fijd->fabd", L_unif, L_unif, quads)
        err_u = _surface_err(pts_u.reshape(-1, 3), kind)
        phi_u = np.abs(bcc_signed_distance(pts_u.reshape(-1, 3), mp.R, mp.r, shift=bundle.shift))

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
    area_sph_abs_err = abs(sph_audit["area"] - exact["area_spheres_exact"])
    area_cyl_abs_err = abs(cyl_audit["area"] - exact["area_cylinders_exact"])
    area_per_abs_err = abs(per_audit["area"] - exact["area_periodic_exact"])

    max_interface_err = max(sph_audit["max_surface_err"], cyl_audit["max_surface_err"])
    rms_interface_err = math.sqrt(
        (sph_audit["rms_surface_err"] ** 2 * sph_audit["area"] + cyl_audit["rms_surface_err"] ** 2 * cyl_audit["area"])
        / max(area_free_mesh, 1e-300)
    )

    # 3. Watertightness check
    f2t = mesh.f2t
    bnd_fids = np.flatnonzero(f2t[1] == -1)
    n_bnd_facets = int(len(bnd_fids))
    f_centers = mesh.p[:, mesh.facets[:, bnd_fids]].mean(axis=1)
    on_cube_bnd = np.any((np.abs(f_centers) < 1e-10) | (np.abs(f_centers - 1.0) < 1e-10), axis=0)
    n_bnd_periodic_mesh = int(np.sum(on_cube_bnd))
    n_bnd_free_mesh = int(n_bnd_facets - n_bnd_periodic_mesh)
    expected_free_facets = sph_audit["n_quads"] + cyl_audit["n_quads"]
    expected_bnd_facets = expected_free_facets + per_audit["n_quads"]
    watertight_ok = bool(
        n_bnd_facets == expected_bnd_facets
        and n_bnd_free_mesh == expected_free_facets
        and n_bnd_periodic_mesh == per_audit["n_quads"]
    )

    # 4. Strut & global spacing metrics
    r_core = mp.beta_core * mp.r
    h_strut_core_trans = r_core / mp.m_c
    h_strut_jacket_rad = (mp.r - r_core) / mp.m_r
    h_strut_circum_arc = (2.0 * math.pi * mp.r) / (6 * mp.m_c)
    h_strut_axial_half = exact["l_exposed_half"] / mp.m_ax
    h_vol_mean = float(np.mean(elem_vols ** (1.0 / 3.0)))
    h_vol_max = float(np.max(elem_vols ** (1.0 / 3.0)))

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
            "area_spheres_abs_err": area_sph_abs_err,
            "area_spheres_rel_err": area_sph_abs_err / exact["area_spheres_exact"],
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
        "strut_and_mesh_spacings": {
            "n_transverse_strut_hexes": mp.n_transverse_strut,
            "n_transverse_strut_q2_nodes": 2 * mp.n_transverse_strut + 1,
            "n_circumferential_strut_arcs": mp.n_circumferential_strut,
            "n_axial_exposed_strut_jacket_hexes": mp.n_axial_exposed_strut,
            "h_strut_core_trans": float(h_strut_core_trans),
            "h_strut_jacket_rad": float(h_strut_jacket_rad),
            "h_strut_trans_max": float(max(h_strut_core_trans, h_strut_jacket_rad)),
            "h_strut_circum_arc": float(h_strut_circum_arc),
            "h_strut_axial_half": float(h_strut_axial_half),
            "h_sphere_edge_mean": sph_audit["h_edge_mean"],
            "h_sphere_edge_max": sph_audit["h_edge_max"],
            "h_vol_mean": h_vol_mean,
            "h_vol_max": h_vol_max,
        },
        "t_audit_s": round(time.perf_counter() - t0, 4),
    }


if __name__ == "__main__":
    levels = [
        ("L1_s1", BCCMeshParams(m_c=1, m_r=1, m_in=1, m_ax=1)),
        ("L1_s1_ax2", BCCMeshParams(m_c=1, m_r=1, m_in=1, m_ax=2)),
        ("L2_s2", BCCMeshParams(m_c=2, m_r=2, m_in=2, m_ax=2)),
        ("L3_s3", BCCMeshParams(m_c=3, m_r=3, m_in=3, m_ax=3)),
    ]
    for label, mp in levels:
        b = build_bcc_curved_mesh(mp, shift=(0.0, 0.0, 0.0))
        aud = audit_bcc_mesh_geometry(b, intorder=5, surface_n_quad=7)
        print(f"=== {label}: elems={b.build_stats['n_elements']}, q2_nodes={b.build_stats['n_nodes_q2']}, "
              f"build={b.build_stats['t_build_s']}s ===")
        print(f"  watertight={aud['watertight_boundary_facet_check']['watertight_ok']} "
              f"({aud['watertight_boundary_facet_check']['n_boundary_facets_mesh']}/"
              f"{aud['watertight_boundary_facet_check']['n_expected_tagged_quads']}), "
              f"node_mismatch={b.build_stats['max_shared_q2_node_mismatch']:.3e}")
        print(f"  jacobian: same_sign={aud['jacobian']['same_sign_everywhere']}, "
              f"scaled_jac_min={aud['jacobian']['scaled_jacobian_min']:.4f}, "
              f"p01={aud['jacobian']['scaled_jacobian_p01']:.4f}, "
              f"mean={aud['jacobian']['scaled_jacobian_mean']:.4f}, "
              f"ar_max={aud['aspect_ratio']['max']:.2f}")
        print(f"  vol_rel_err={aud['volume_discrepancy']['rel_err']:.3e} "
              f"(abs={aud['volume_discrepancy']['abs_err']:.3e}), "
              f"area_free_rel_err={aud['area_discrepancy']['area_free_rel_err']:.3e}, "
              f"area_per_rel_err={aud['area_discrepancy']['area_periodic_rel_err']:.3e}")
        print(f"  interface max_err={aud['interface_discrepancy']['max_free_surface_err']:.3e} "
              f"(sph={aud['interface_discrepancy']['sphere']['max_surface_err']:.3e}, "
              f"cyl={aud['interface_discrepancy']['cylinder']['max_surface_err']:.3e}), "
              f"rms_err={aud['interface_discrepancy']['rms_free_surface_err']:.3e}")
        sp = aud["strut_and_mesh_spacings"]
        print(f"  strut: trans_hex={sp['n_transverse_strut_hexes']} "
              f"(q2_nodes={sp['n_transverse_strut_q2_nodes']}), "
              f"circ_arcs={sp['n_circumferential_strut_arcs']}, "
              f"axial_full={sp['n_axial_exposed_strut_jacket_hexes']}, "
              f"h_trans_max={sp['h_strut_trans_max']:.5f}, h_sph_max={sp['h_sphere_edge_max']:.5f}")
