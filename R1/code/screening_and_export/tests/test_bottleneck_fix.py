"""Unit tests for the corrected halfway-interface sign in amm.geometry._bottleneck (A.3).

Covers:
  - periodic orthogonal slabs (odd and even voxel thicknesses),
  - straight axis-aligned connectors with and without a central core cube,
  - periodic voxel translations (including boundary-straddling shifts),
  - non-percolating solids,
  - all four TPMS kinds (gyroid, schwarz_p, diamond, iwp) in network and sheet modes,
  - Schwarz P benchmark case M11_2effc48ef52bbe43 (density=0.221072, network),
  - threshold-straddling feature decisions at n=40 and n=64.
"""
from __future__ import annotations

import numpy as np
import pytest

from amm import certify, geometry as G


def _flat_slab_with_z_pillar(n: int, k: int, shift: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Flat periodic slab of thickness k along z plus one z-pillar of width k+2:
    percolates in x, y, z; any x/y load path must cross the pure flat slab of thickness k."""
    idx = np.arange(n)
    slab = (idx < k)[None, None, :]
    p_w = min(n // 2, k + 2)
    c = n // 2 - p_w // 2
    px = ((idx - c) % n) < p_w
    py = ((idx - c) % n) < p_w
    solid = slab | (px[:, None, None] & py[None, :, None])
    return np.roll(solid, shift=shift, axis=(0, 1, 2))


def _orthogonal_slabs(n: int, k: int, shift: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Three orthogonal periodic slabs of thickness k voxels: load paths follow the 3 slab intersections."""
    idx = np.arange(n)
    x = ((idx - shift[0]) % n) < k
    y = ((idx - shift[1]) % n) < k
    z = ((idx - shift[2]) % n) < k
    return x[:, None, None] | y[None, :, None] | z[None, None, :]


def _straight_connectors(n: int, k: int, core: int = 0, shift: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Three orthogonal square bars of width k voxels (optional central cube core of edge `core` voxels)."""
    c = n // 2 - k // 2
    idx = np.arange(n)
    bx = ((idx - c) % n) < k
    by = ((idx - c) % n) < k
    bz = ((idx - c) % n) < k
    solid = (
        (by[None, :, None] & bz[None, None, :])
        | (bx[:, None, None] & bz[None, None, :])
        | (bx[:, None, None] & by[None, :, None])
    )
    if core > 0:
        cc = n // 2 - core // 2
        cx = ((idx - cc) % n) < core
        solid = solid | (cx[:, None, None] & cx[None, :, None] & cx[None, None, :])
    return np.roll(solid, shift=shift, axis=(0, 1, 2))


@pytest.mark.parametrize("n", [32, 64])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7])
def test_slabs_exact_for_odd_and_conservative_for_even(n: int, k: int):
    # Pure flat slab thickness: exact k/n for odd k, (k-1)/n for even k (never overestimates)
    solid = _flat_slab_with_z_pillar(n, k)
    est = G._bottleneck(solid)
    expected = (k if k % 2 == 1 else k - 1) / n
    assert est == pytest.approx(expected, abs=1e-12)
    assert est <= k / n + 1e-12

    # Orthogonal slab intersections: exact Euclidean distance to void corner = sqrt(2) * ceil(k/2)
    box = _orthogonal_slabs(n, k)
    r_corner = np.hypot((k + 1) // 2, (k + 1) // 2)
    assert G._bottleneck(box) == pytest.approx(2.0 * (r_corner - 0.5) / n, abs=1e-12)


@pytest.mark.parametrize("n", [32, 64])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 7])
def test_straight_connectors_with_and_without_core(n: int, k: int):
    expected = (k if k % 2 == 1 else k - 1) / n
    bare = _straight_connectors(n, k, core=0)
    with_core = _straight_connectors(n, k, core=min(n // 2, k + 10))
    assert G._bottleneck(bare) == pytest.approx(expected, abs=1e-12)
    assert G._bottleneck(with_core) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("shift", [(0, 0, 0), (1, 0, 0), (3, 7, 11), (31, 31, 31), (16, 15, 29)])
def test_periodic_translation_invariance(shift: tuple[int, int, int]):
    n, k = 32, 5
    ref_flat = G._bottleneck(_flat_slab_with_z_pillar(n, k))
    ref_slab = G._bottleneck(_orthogonal_slabs(n, k))
    ref_bar = G._bottleneck(_straight_connectors(n, k, core=12))
    assert G._bottleneck(_flat_slab_with_z_pillar(n, k, shift=shift)) == pytest.approx(ref_flat, abs=1e-12)
    assert G._bottleneck(_orthogonal_slabs(n, k, shift=shift)) == pytest.approx(ref_slab, abs=1e-12)
    assert G._bottleneck(_straight_connectors(n, k, core=12, shift=shift)) == pytest.approx(ref_bar, abs=1e-12)


def test_non_percolating_solid_returns_zero():
    n = 32
    cube = np.zeros((n, n, n), dtype=bool)
    cube[10:22, 10:22, 10:22] = True
    assert G._bottleneck(cube) == 0.0
    assert G._bottleneck(np.zeros((n, n, n), dtype=bool)) == 0.0


def _legacy_bottleneck_plus_half(solid: np.ndarray) -> float:
    """Direct evaluation of the pre-fix (+0.5) periodic EDT bottleneck formula for independent comparison."""
    from scipy import ndimage

    n = solid.shape[0]
    pad = n // 4
    edt = ndimage.distance_transform_edt(np.pad(solid, pad, mode="wrap"))[(slice(pad, -pad),) * 3]
    vals = np.unique(edt[solid])
    if not len(vals) or not all(G.percolates(solid)):
        return 0.0
    lo, hi = 0, len(vals) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if all(G.percolates(edt >= vals[mid])):
            lo = mid
        else:
            hi = mid - 1
    return float(2.0 * (vals[lo] + 0.5) / n)


@pytest.mark.parametrize("kind", G.TPMS)
@pytest.mark.parametrize("mode", ["network", "sheet"])
def test_all_four_tpms_kinds_monotone_and_exact_halfway_shift(kind: str, mode: str):
    n_grid = 64
    sizes = []
    for dens in (0.25, 0.40):
        sub, _ = G._fine_coverage("tpms", kind, n_grid, nf=n_grid, density=dens, mode=mode)
        solid = sub >= 0.5
        sz = G._bottleneck(solid)
        legacy_sz = _legacy_bottleneck_plus_half(solid)
        assert sz > 0.0
        assert legacy_sz - sz == pytest.approx(2.0 / n_grid, abs=1e-12)
        # Periodic translation invariance on the TPMS solid itself
        rolled = np.roll(solid, shift=(7, 19, 31), axis=(0, 1, 2))
        assert G._bottleneck(rolled) == pytest.approx(sz, abs=1e-12)
        sizes.append(sz)
    assert sizes[1] >= sizes[0]


def test_schwarz_p_M11_2effc48ef52bbe43():
    spec = dict(family="tpms", kind="schwarz_p", params=dict(density=0.221072, mode="network"))
    feat = G.thinnest_feature(spec, n_grid=128)
    assert feat["size"] == pytest.approx(0.05661102540027595, abs=1e-12)
    # Legacy +0.5 value was 0.07223602540027595 = corrected + 2/128
    assert feat["size"] + 2.0 / 128 == pytest.approx(0.07223602540027595, abs=1e-12)
    # At n=40 (Bloch), still fails (< 3 voxels: 2.2644 vs legacy 2.8894)
    fc40 = certify.feature_check(spec, 40, _cache={})
    assert not fc40["passed"]
    assert fc40["voxels"] == pytest.approx(0.05661102540027595 * 40, abs=1e-12)
    # At n=64 (static first rung), passes (>= 3 voxels: 3.6231)
    fc64 = certify.feature_check(spec, 64, _cache={})
    assert fc64["passed"]
    assert fc64["voxels"] == pytest.approx(0.05661102540027595 * 64, abs=1e-12)


def test_threshold_straddling_tpms_decision():
    """Real TPMS designs whose bottleneck straddles 3/n: passed under legacy +0.5, fail under corrected -0.5."""
    # Static n=64 straddlers (flip stored static-only certificates from pass to fail at n=64):
    for spec in (
        dict(family="tpms", kind="schwarz_p", params=dict(density=0.1, mode="sheet")),
        dict(family="tpms", kind="diamond", params=dict(density=0.1695, mode="sheet")),
    ):
        fc64 = certify.feature_check(spec, 64, _cache={})
        old_vox = (fc64["size"] + 2.0 / G.FEATURE_GRID) * 64
        assert old_vox >= 3.0 and not fc64["passed"] and fc64["voxels"] < 3.0

    # Bloch n=40 straddlers (pass under legacy +0.5 at n=40, fail under corrected -0.5 at n=40):
    for spec in (
        dict(family="tpms", kind="schwarz_p", params=dict(density=0.16, mode="sheet")),
        dict(family="tpms", kind="diamond", params=dict(density=0.3124, mode="sheet")),
    ):
        fc40 = certify.feature_check(spec, 40, _cache={})
        old_vox = (fc40["size"] + 2.0 / G.FEATURE_GRID) * 40
        assert old_vox >= 3.0 and not fc40["passed"] and fc40["voxels"] < 3.0
