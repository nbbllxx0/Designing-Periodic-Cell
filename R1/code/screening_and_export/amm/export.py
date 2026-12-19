"""Geometry export (single-cell and tiled STL) and manufacturing screening (plan item B2; T09 revision).

Geometry. The exported solid is the design's level set as the certificate sees it: the anti-aliased solid fraction
of `geometry` sampled on an n^3 grid per cell (`resolution`), cleaned to its largest periodic face-connected
component (`geometry.clean`, as every certificate solve is), and contoured at solid fraction 0.5. With scikit-image
the surface is extracted by marching cubes (Lewiner); without it, the boundary faces of the voxels with solid
fraction >= 0.5 are written (a stair-stepped surface; `method` says which). The single cell is closed at the cell
walls; the tiled block is the periodic field repeated tiles^3 times and contoured once, so neighbouring cells merge
into one solid. Lengths are in mm when the cell size is known, else in cell units (a = 1).

Manufacturing screening (NOT a printability claim). Five independent required checks:
  * solid (bulk morphological opening): fraction of solid volume removed by opening with a ball of diameter L <= 1 %.
  * connector (geometry-specific straight-span transverse thickness + separate junction check): empirical envelope
    from (n_prev, n_fine) and grid phases {0, 0.25} plus calibrated control error. Envelope lower bound > limit
    passes; envelope upper bound < limit fails; straddling envelope, missing inputs, or unqualified geometry (e.g.
    curved TPMS) is unresolved.
  * void (bulk void/channel morphological opening): fraction of void volume narrower than the limit <= 1 %. Enforced
    in the top-level verdict (a failed void check cannot coexist with a pass).
  * tiled connectivity: the tiles^3 block (finite printed part) is one face-connected piece spanning x, y and z.
  * watertight surface: cell and tiled triangle meshes are closed, manifold and consistently oriented.

Top-level semantics: `complete = True` iff all five required checks are present and resolved; `passed = True` iff
`complete = True` and all five required checks pass. Missing or unresolved checks are never a pass. Where an
exported mesh is available, its contour connector thickness is measured directly and explicitly labeled as a
different geometric representation from the binary voxel solid.
"""
from __future__ import annotations

import hashlib
import struct

import numpy as np
from scipy import ndimage

from . import connector, geometry
from .screening_projection import project_screening_record

EXPORT_SCHEMA = "amm-export/1"
SCREEN_SCHEMA = "amm-screen/2"
FEATURE_TOL = 0.01
REQUIRED_CHECKS = ("solid", "connector", "void", "tiled_connectivity", "watertight")
REQUIRED_SURFACES = ("cell", "tiled")

SCREEN_DISCLAIMER = (
    "manufacturing screening only, NOT a printability claim: five independent checks (bulk solid opening, "
    "connector-span thickness with junction check, bulk void/channel opening, tiled connectivity and watertight "
    "surfaces) are required for a complete pass; missing or unresolved checks are not a pass; support, powder "
    "removal, residual stress, roughness and process parameters are not checked"
)
REPORT_DISCLAIMERS = [
    SCREEN_DISCLAIMER,
    "certificates are acceptance under stated discretization, sampling and guard assumptions, not continuum "
    "theorems; a gap is certified for the infinite periodic lattice, not for a finite printed block",
    "search-tier values (evaluate, search, atlas) are estimates, biased stiff and high in frequency, NOT certificates",
    "material values are typical datasheet inputs of the request, not measured properties of a printed part",
    "the as-built check is a robustness flag (surface offset +-offset a), not a tolerance analysis",
]


# ---------------------------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------------------------
def solid_field(spec: dict, resolution: int, phase: float = 0.0) -> tuple[np.ndarray, dict]:
    """Cleaned solid fraction on a resolution^3 grid of one cell (one sample per voxel)."""
    sub, _ = geometry._fine_coverage(
        spec["family"], spec["kind"], resolution, nf=resolution, shift=phase / resolution, **spec["params"]
    )
    cov = np.where(sub < geometry.C_MIN, 0.0, sub)
    cov_c, info = geometry.clean(cov)
    return cov_c.astype(np.float64), info


def _weld(V: np.ndarray, F: np.ndarray, decimals: int = 9) -> tuple[np.ndarray, np.ndarray]:
    key = np.round(V, decimals)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    F = inv.reshape(-1)[F]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return U, F[keep]


def _voxel_faces(m: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Boundary faces of a binary voxel set (zero outside), outward-oriented, vertices welded."""
    pad = np.pad(m, 1)
    corner = {
        (0, 1): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
        (0, -1): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
        (1, 1): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
        (1, -1): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        (2, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        (2, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
    }
    core = pad[1:-1, 1:-1, 1:-1]
    verts, faces, base = [], [], 0
    for (ax, sg), cs in corner.items():
        sl = [slice(1, -1)] * 3
        sl[ax] = slice(1 + sg, pad.shape[ax] - 1 + sg)
        idx = np.argwhere(core & ~pad[tuple(sl)])
        if not len(idx):
            continue
        q = (idx[:, None, :] + np.array(cs)[None]).reshape(-1, 3).astype(float) * h
        k = np.arange(len(idx)) * 4 + base
        verts.append(q)
        faces.append(np.stack([np.stack([k, k + 1, k + 2], 1), np.stack([k, k + 2, k + 3], 1)], 1).reshape(-1, 3))
        base += len(q)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return _weld(np.concatenate(verts), np.concatenate(faces))


def surface(field: np.ndarray, h: float, method: str = "auto") -> tuple[np.ndarray, np.ndarray, str]:
    """Closed surface of {field >= 0.5} (field zero outside the array), vertices in the units of h, origin at the
    lower array corner. Returns (V, F, method)."""
    if method in ("auto", "marching_cubes"):
        try:
            from skimage.measure import marching_cubes
        except ImportError:
            if method == "marching_cubes":
                raise ImportError("marching-cubes export needs scikit-image: pip install amm[export]") from None
            method = "voxel_faces"
        else:
            pad = np.pad(field, 1)
            V, F, _, _ = marching_cubes(pad, level=0.5, spacing=(h, h, h), allow_degenerate=False, method="lewiner")
            V = V - 0.5 * h  # voxel i (padded i+1) has its centre at (i + 1/2) h
            V, F = _weld(V.astype(np.float64), F[:, ::-1].astype(np.int64))
            return V, F, "marching_cubes"
    V, F = _voxel_faces(field >= 0.5, h)
    return V, F, "voxel_faces"


def mesh_check(V: np.ndarray, F: np.ndarray) -> dict:
    """Closed / manifold / oriented test, enclosed volume and number of shells (connected surface pieces)."""
    if len(F) == 0:
        return dict(
            n_triangles=0,
            watertight=False,
            boundary_edges=0,
            nonmanifold_edges=0,
            orientation_ok=False,
            volume=0.0,
            n_shells=0,
        )
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    boundary, nonman = int((cnt == 1).sum()), int((cnt > 2).sum())
    orient = bool((dcnt == 1).all())
    tri = V[F]
    vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    import scipy.sparse as sp

    nv = len(V)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    used = np.unique(F)
    ncomp, lab = sp.csgraph.connected_components(A, directed=False)
    n_shells = int(len(np.unique(lab[used])))
    return dict(
        n_triangles=int(len(F)),
        watertight=bool(boundary == 0 and nonman == 0 and orient),
        boundary_edges=boundary,
        nonmanifold_edges=nonman,
        orientation_ok=orient,
        volume=vol,
        n_shells=n_shells,
    )


def stl_bytes(V: np.ndarray, F: np.ndarray, name: str = "amm") -> bytes:
    """Binary STL (little-endian float32), facet normals from the right-hand rule."""
    tri = V[F].astype(np.float64)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    head = name.encode("ascii", "replace")[:80].ljust(80, b" ")
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, tri
    return head + struct.pack("<I", len(tri)) + rec.tobytes()


# ---------------------------------------------------------------------------------------------------------------
# screening
# ---------------------------------------------------------------------------------------------------------------
def _opening_removed(phase: np.ndarray, L_vox: float, pad: int) -> float:
    """Fraction of `phase` (periodic binary cell) in features thinner than L_vox voxels."""
    if phase.sum() == 0:
        return 0.0
    P = np.pad(phase, pad, mode="wrap")
    r = 0.5 * L_vox + 0.5
    eroded = ndimage.distance_transform_edt(P) > r
    if not eroded.any():
        return 1.0
    opened = ndimage.distance_transform_edt(~eroded) <= r + 1.0
    c = (slice(pad, -pad),) * 3
    kept = (opened & P)[c]
    return float(1.0 - kept.sum() / phase.sum())


def min_feature(phase: np.ndarray, tol: float = FEATURE_TOL, step: float = 0.25) -> dict:
    """Estimated thinnest feature of a periodic binary phase, in voxels."""
    n = phase.shape[0]
    pad = n // 2 + 2
    curve = {}

    def rem(L):
        L = round(L, 4)
        if L not in curve:
            curve[L] = _opening_removed(phase, L, pad)
        return curve[L]

    lo, hi = 0.0, float(n)
    if rem(hi) <= tol:
        return dict(voxels=hi, removed=curve)
    while hi - lo > step:
        mid = 0.5 * (lo + hi)
        if rem(mid) <= tol:
            lo = mid
        else:
            hi = mid
    return dict(voxels=hi, removed=curve)


def _components(m: np.ndarray) -> dict:
    lab, n = ndimage.label(m)
    if n == 0:
        return dict(n_components=0, largest_fraction=0.0, spans=[False] * 3)
    vol = np.bincount(lab.ravel())[1:]
    big = int(np.argmax(vol)) + 1
    spans = [bool((np.take(lab, 0, axis=d) == big).any() and (np.take(lab, -1, axis=d) == big).any()) for d in range(3)]
    return dict(n_components=int(n), largest_fraction=float(vol.max() / vol.sum()), spans=spans)


def aggregate_screening(checks: dict[str, dict | None]) -> dict:
    """Authoritative aggregation of the five independent required checks.

    Rules:
      * Every required check in REQUIRED_CHECKS must be present and resolved (`passed is not None` and
        `resolved is not False`) for `complete = True`.
      * `passed = True` iff `complete = True` and all five required checks have `passed = True`.
      * `status` is 'fail' if any check failed, else 'unresolved' if any check is missing/unresolved, else 'pass'.
    """
    failed: list[str] = []
    unresolved: list[str] = []
    for name in REQUIRED_CHECKS:
        chk = checks.get(name)
        if not isinstance(chk, dict):
            unresolved.append(name)
            continue
        chk_passed = chk.get("passed")
        chk_resolved = chk.get("resolved")
        if chk_passed is False:
            failed.append(name)
        if chk_passed is None or chk_resolved is False or chk_passed not in (True, False):
            unresolved.append(name)
    complete = len(unresolved) == 0
    passed = bool(complete and len(failed) == 0)
    if failed:
        status = "fail"
        verdict = "screen failed" if complete else f"screen failed (incomplete: {', '.join(unresolved)} unresolved)"
    elif not complete:
        status = "unresolved"
        verdict = f"screen incomplete ({', '.join(unresolved)} unresolved)"
    else:
        status = "pass"
        verdict = "screen passed"
    return dict(
        passed=passed,
        complete=complete,
        status=status,
        verdict=verdict,
        failed_checks=failed,
        unresolved_checks=unresolved,
    )


def screen(
    spec: dict,
    cell_size_m: float | None,
    printer_limit_m: float | None,
    limit_source: str,
    tiles: int = 3,
    resolution: int = 64,
    tile_resolution: int = 32,
    method: str = "auto",
    meshes: dict | None = None,
    include_exported_contour: bool = True,
) -> dict:
    """Manufacturing screening of one design with five independent required checks."""
    field, info = solid_field(spec, resolution)
    solid = field >= 0.5
    h = 1.0 / resolution
    a_mm = cell_size_m * 1e3 if cell_size_m else None
    lim_mm = printer_limit_m * 1e3 if printer_limit_m else None

    out = dict(
        schema_version=SCREEN_SCHEMA,
        design=dict(kind=spec["kind"], params=spec["params"]),
        resolution=resolution,
        voxel=dict(cell_units=h, mm=a_mm * h if a_mm else None),
        cell_size_mm=a_mm,
        removed_islands_fraction=info["removed_fraction"],
        disclaimer=SCREEN_DISCLAIMER,
    )

    # 1 & 3. Bulk solid and void morphological opening checks
    ms, mv = min_feature(solid), min_feature(~solid)
    solid_est_a, void_est_a = float(ms["voxels"] * h), float(mv["voxels"] * h)
    solid_est_mm = solid_est_a * a_mm if a_mm else None
    void_est_mm = void_est_a * a_mm if a_mm else None

    solid_chk = dict(
        metric="bulk morphological opening (1% volume tolerance)",
        tolerance=FEATURE_TOL,
        est_cell_units=solid_est_a,
        est_mm=solid_est_mm,
        printer_limit_mm=lim_mm,
        limit_source=limit_source,
    )
    void_chk = dict(
        metric="bulk void/channel morphological opening (1% volume tolerance)",
        tolerance=FEATURE_TOL,
        est_cell_units=void_est_a,
        est_mm=void_est_mm,
        printer_limit_mm=lim_mm,
        limit_source=limit_source,
    )

    if a_mm and lim_mm:
        L_vox = lim_mm / (a_mm * h)
        pad = resolution // 2 + 2
        rem_s = _opening_removed(solid, L_vox, pad)
        rem_v = _opening_removed(~solid, L_vox, pad)
        s_pass = bool(rem_s <= FEATURE_TOL)
        v_pass = bool(rem_v <= FEATURE_TOL)
        solid_chk.update(
            limit_voxels=L_vox,
            thinner_than_limit=rem_s,
            passed=s_pass,
            resolved=True,
            status="pass" if s_pass else "fail",
        )
        void_chk.update(
            limit_voxels=L_vox,
            narrower_than_limit=rem_v,
            passed=v_pass,
            resolved=True,
            status="pass" if v_pass else "fail",
        )
        if L_vox < 2:
            note = "printer limit below two voxels at this resolution: raise `resolution` for a sharper check"
            solid_chk["note"] = note
            void_chk["note"] = note
    else:
        missing_note = "needs the cell size and a printer limit (set_constraints cell_size; material or argument)"
        solid_chk.update(passed=None, resolved=False, status="unresolved", note=missing_note)
        void_chk.update(passed=None, resolved=False, status="unresolved", note=missing_note)

    # 2. Geometry-specific connector-span thickness + junction check (with empirical envelope)
    conn_chk = connector.compute_connector_envelope(
        spec,
        a_mm=a_mm,
        limit_mm=lim_mm,
        n_fine=resolution,
        precomputed_fine_p0=solid,
    )

    # Legacy-compatible min_feature summary view (strictly mirrors solid and void)
    feat = dict(
        tolerance=FEATURE_TOL,
        solid_est_cell_units=solid_est_a,
        void_est_cell_units=void_est_a,
        solid_est_mm=solid_est_mm,
        void_est_mm=void_est_mm,
        printer_limit_mm=lim_mm,
        limit_source=limit_source,
        passed=solid_chk["passed"],
        void_passed=void_chk["passed"],
    )
    if "limit_voxels" in solid_chk:
        feat["limit_voxels"] = solid_chk["limit_voxels"]
        feat["solid_thinner_than_limit"] = solid_chk["thinner_than_limit"]
        feat["void_narrower_than_limit"] = void_chk["narrower_than_limit"]
    if "note" in solid_chk:
        feat["note"] = solid_chk["note"]

    # 4. Tiled connectivity (finite block, not periodic)
    blk = np.tile(solid, (tiles,) * 3)
    comp = _components(blk)
    tc_pass = bool(comp["n_components"] == 1 and all(comp["spans"]))
    tc_chk = dict(
        tiles=tiles,
        **comp,
        passed=tc_pass,
        resolved=True,
        status="pass" if tc_pass else "fail",
    )
    cell_comp = _components(solid)

    # 5. Watertight surfaces (both expected surface keys: single-cell and tiled)
    if meshes is None:
        meshes = build(spec, tiles, resolution, tile_resolution, method)[0]
    wt = {}
    for k, mesh in meshes.items():
        if mesh is None:
            continue
        V, F, meth = mesh
        chk = mesh_check(V, F)
        n_cells = 1 if k == "cell" else tiles ** 3
        vox_vol = float(solid.mean()) * n_cells
        chk.update(
            method=meth,
            voxel_volume_cell_units=vox_vol,
            volume_rel_diff=(chk["volume"] - vox_vol) / vox_vol if vox_vol else None,
        )
        wt[k] = chk
    missing_surfaces = [k for k in REQUIRED_SURFACES if k not in wt]
    any_failed = any(not v["watertight"] for v in wt.values())
    if not missing_surfaces and not any_failed:
        wt_chk = dict(**wt, passed=True, resolved=True, status="pass")
    elif any_failed:
        wt_chk = dict(**wt, passed=False, resolved=(len(missing_surfaces) == 0), status="fail")
        if missing_surfaces:
            wt_chk["missing_surfaces"] = missing_surfaces
            wt_chk["reason"] = f"watertight surface failed ({', '.join(missing_surfaces)} surface missing)"
    else:
        wt_chk = dict(
            **wt,
            passed=None,
            resolved=False,
            status="unresolved",
            missing_surfaces=missing_surfaces,
            reason=f"watertight surface incomplete ({', '.join(missing_surfaces)} surface missing)",
        )

    # Separate exported-contour measurement (different representation from binary voxel solid)
    exp_contour = None
    if include_exported_contour and meshes.get("cell") is not None:
        Vc, Fc, mc_meth = meshes["cell"]
        if len(Fc) > 0:
            exp_contour = connector.measure_exported_contour_span(Vc, Fc, spec, resolution, a_mm=a_mm, cell_units=True)
            exp_contour["surface_method"] = mc_meth

    checks_map = dict(
        solid=solid_chk,
        connector=conn_chk,
        void=void_chk,
        tiled_connectivity=tc_chk,
        watertight=wt_chk,
    )
    agg = aggregate_screening(checks_map)

    out["solid"] = solid_chk
    out["connector"] = conn_chk
    out["void"] = void_chk
    out["min_feature"] = feat
    out["tiled_connectivity"] = tc_chk
    out["cell_connectivity"] = dict(**cell_comp, note="one cell cut at its walls, as a single printed cell")
    out["watertight"] = wt_chk
    out["exported_contour_connector"] = exp_contour
    out["checks"] = {
        k: dict(status=v["status"], passed=v["passed"], resolved=v["resolved"]) for k, v in checks_map.items()
    }
    out.update(agg)
    return out


def build(spec: dict, tiles: int = 3, resolution: int = 64, tile_resolution: int = 32, method: str = "auto"):
    """Surfaces in cell units: ({"cell": (V, F, method), "tiled": (V, F, method)}, cleaning info)."""
    field, info = solid_field(spec, resolution)
    Vc, Fc, mc = surface(field, 1.0 / resolution, method)
    if tile_resolution == resolution:
        ft = field
    else:
        ft, _ = solid_field(spec, tile_resolution)
    Vt, Ft, mt = surface(np.tile(ft, (tiles,) * 3), 1.0 / tile_resolution, method)
    return {"cell": (Vc, Fc, mc), "tiled": (Vt, Ft, mt)}, info


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
