"""Static-template-residual MegaCam PSF interpolator adapter for `narcissus.images.psf`.

Bridges the 40-CCD MegaCam static optical template + per-CCD residual interpolation
(`static_res_deg1` and `static_res_rbf`, plus cross-CCD focal-plane `static_res_rbf_fp`)
directly into Cail's :mod:`narcissus.images.psf.benchmark` and
:mod:`narcissus.images.psf.scoring` harness.

All public `fit_predict_*` functions follow the exact ``benchmark(fit_predict, key)``
contract: taking ``(train_stars, test_positions)`` dicts and returning predicted
unweighted moments ``[T, M1, M2]`` [arcsec^2] of shape ``(n_test, 3)``.

Not differentiable (NumPy/linear-algebra fits).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from jaxtyping import ArrayLike, Float, Int
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .atmosphere_gp import Gp8Hyperparams, matern_5_6
from .scoring import moments_to_et

__all__ = [
    "StaticPsfTemplate",
    "build_static_template_from_stars",
    "eval_static_template",
    "fit_gp8_hyperparams_fast",
    "fit_predict_static_res_deg1",
    "fit_predict_static_res_gp8",
    "fit_predict_static_res_gp8_eb",
    "fit_predict_static_res_gp8_warm",
    "fit_predict_static_res_rbf",
    "fit_predict_static_res_rbf_fp",
    "fit_predict_static_residual",
    "load_static_template",
]


@dataclass(frozen=True)
class StaticPsfTemplate:
    """Per-CCD static optical PSF template ``(dT_static, de1_static, de2_static)``.

    Attributes
    ----------
    grid : np.ndarray
        Template values of shape ``(n_ccds, ny, nx, 3)`` storing
        ``[dT_static, de1_static, de2_static]``.
    counts : np.ndarray
        Effective star counts per cell of shape ``(n_ccds, ny, nx)``.
    n_ccds : int
        Number of CCDs in the focal plane.
    nx, ny : int
        Number of spatial grid cells along chip x and y.
    ccd_nx, ccd_ny : float
        Nominal chip dimensions in pixels (MegaCam default: ``2048 x 4612``).
    shrink_n0 : float
        Empirical-Bayes shrinkage count ``n / (n + shrink_n0)``.
    t_mode : str
        ``"additive"`` (``dT = T - T_exp``) or ``"fractional"`` (``dT = T / T_exp - 1``).
    metadata : dict | None
        Optional artifact provenance metadata.
    """

    grid: Float[np.ndarray, "n_ccds ny nx 3"]
    counts: Float[np.ndarray, "n_ccds ny nx"]
    n_ccds: int = 40
    nx: int = 8
    ny: int = 16
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0
    shrink_n0: float = 20.0
    t_mode: str = "additive"
    metadata: dict[str, Any] | None = None


def _sha256_arrays(grid: np.ndarray, counts: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(grid, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(counts, dtype="<f8").tobytes())
    return h.hexdigest()


def load_static_template(
    path: str | Path,
    *,
    verify_sha256: bool = True,
) -> StaticPsfTemplate:
    """Load an exported MegaCam static PSF template from ``.npz``, ``.fits``, or directory."""
    p = Path(path)
    if p.is_dir():
        npz_cands = sorted(p.glob("*.npz"))
        fits_cands = sorted(p.glob("*.fits"))
        if npz_cands:
            p = npz_cands[0]
        elif fits_cands:
            p = fits_cands[0]
        else:
            raise FileNotFoundError(f"No .npz or .fits template artifact found in {p}")

    suffix = p.suffix.lower()
    meta: dict[str, Any] = {}
    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as d:
            grid = np.asarray(d["grid"], dtype=np.float64)
            counts = np.asarray(d["counts"], dtype=np.float64)
            if "metadata_json" in d.files:
                meta = json.loads(str(d["metadata_json"].item()))
        n_ccds = int(meta.get("n_ccds", grid.shape[0]))
        ny = int(meta.get("ny", grid.shape[1]))
        nx = int(meta.get("nx", grid.shape[2]))
        ccd_nx = float(meta.get("ccd_nx", 2048.0))
        ccd_ny = float(meta.get("ccd_ny", 4612.0))
        shrink_n0 = float(meta.get("shrink_n0", 20.0))
        t_mode = str(meta.get("t_mode", "additive"))
    elif suffix in (".fits", ".fit", ".fts"):
        from astropy.io import fits

        with fits.open(p) as hdul:
            hdr = hdul[0].header
            grid = np.asarray(hdul["TEMPLATE"].data, dtype=np.float64)
            counts = np.asarray(hdul["COUNTS"].data, dtype=np.float64)
            n_ccds = int(hdr.get("NCCDS", grid.shape[0]))
            ny = int(hdr.get("NYCELL", grid.shape[1]))
            nx = int(hdr.get("NXCELL", grid.shape[2]))
            ccd_nx = float(hdr.get("CCDNX", 2048.0))
            ccd_ny = float(hdr.get("CCDNY", 4612.0))
            shrink_n0 = float(hdr.get("SHRNKN0", 20.0))
            t_mode = str(hdr.get("TMODE", "additive"))
            meta = {
                "schema_version": str(hdr.get("SCHEMAV", "")),
                "instrument": str(hdr.get("INSTRUME", "")),
                "survey": str(hdr.get("SURVEY", "")),
                "template_sha256": str(hdr.get("TPLSHA25", "")) + str(hdr.get("TPLSHA2B", "")),
                "n_exposures": int(hdr.get("NEXP", 0)),
                "n_stars": int(hdr.get("NSTARS", 0)),
                "n_nights": int(hdr.get("NNIGHTS", 0)),
                "date_min": str(hdr.get("DATEMIN", "")),
                "date_max": str(hdr.get("DATEMAX", "")),
                "t_mode": t_mode,
            }
    else:
        raise ValueError(f"Unsupported template artifact format: {p}")

    expected_sha = str(meta.get("template_sha256", "")).strip()
    if verify_sha256 and expected_sha:
        actual_sha = _sha256_arrays(grid, counts)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Template SHA-256 mismatch for {p}: expected {expected_sha}, got {actual_sha}"
            )

    return StaticPsfTemplate(
        grid=grid,
        counts=counts,
        n_ccds=n_ccds,
        nx=nx,
        ny=ny,
        ccd_nx=ccd_nx,
        ccd_ny=ccd_ny,
        shrink_n0=shrink_n0,
        t_mode=t_mode,
        metadata=meta,
    )


def eval_static_template(
    template: StaticPsfTemplate,
    ccd: Int[ArrayLike, "n"] | int,
    u_norm: Float[ArrayLike, "n"],
    v_norm: Float[ArrayLike, "n"],
    *,
    bilinear: bool = True,
) -> Float[np.ndarray, "n 3"]:
    """Evaluate ``(dT_static, de1_static, de2_static)`` at chip-normalized coordinates in ``[0, 1]``."""
    u_arr = np.asarray(u_norm, dtype=np.float64)
    v_arr = np.asarray(v_norm, dtype=np.float64)
    if np.ndim(ccd) == 0:
        c_arr = np.full(len(u_arr), int(ccd), dtype=np.int64)
    else:
        c_arr = np.asarray(ccd, dtype=np.int64)
    c_arr = np.clip(c_arr, 0, template.n_ccds - 1)

    if not bilinear:
        ix = np.clip(np.floor(u_arr * template.nx).astype(np.int64), 0, template.nx - 1)
        iy = np.clip(np.floor(v_arr * template.ny).astype(np.int64), 0, template.ny - 1)
        return template.grid[c_arr, iy, ix]

    gx = np.clip(u_arr * template.nx - 0.5, 0.0, float(template.nx - 1))
    gy = np.clip(v_arr * template.ny - 0.5, 0.0, float(template.ny - 1))

    ix0 = np.floor(gx).astype(np.int64)
    iy0 = np.floor(gy).astype(np.int64)
    ix1 = np.minimum(ix0 + 1, template.nx - 1)
    iy1 = np.minimum(iy0 + 1, template.ny - 1)
    wx = (gx - ix0)[:, None]
    wy = (gy - iy0)[:, None]

    g = template.grid
    v00 = g[c_arr, iy0, ix0]
    v10 = g[c_arr, iy0, ix1]
    v01 = g[c_arr, iy1, ix0]
    v11 = g[c_arr, iy1, ix1]
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11)


def build_static_template_from_stars(
    exp_idx: Int[ArrayLike, "n"],
    ccd: Int[ArrayLike, "n"],
    u_norm: Float[ArrayLike, "n"],
    v_norm: Float[ArrayLike, "n"],
    moments: Float[ArrayLike, "n 3"],
    *,
    snr: Float[ArrayLike, "n"] | None = None,
    n_ccds: int | None = None,
    nx: int = 2,
    ny: int = 4,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 5.0,
    t_mode: str = "additive",
) -> StaticPsfTemplate:
    """Learn a shrunk per-CCD static optical template from multi-exposure training stars.

    Subtracts each exposure's S/N-weighted mean ``(T, e1, e2)`` before binning into
    ``(n_ccds, ny, nx)`` cells and applying empirical-Bayes shrinkage ``w / (w + shrink_n0)``.
    """
    if t_mode not in ("additive", "fractional"):
        raise ValueError(f"t_mode must be 'additive' or 'fractional', got {t_mode!r}")

    e_arr = np.asarray(exp_idx, dtype=np.int64)
    c_arr = np.asarray(ccd, dtype=np.int64)
    u_arr = np.asarray(u_norm, dtype=np.float64)
    v_arr = np.asarray(v_norm, dtype=np.float64)
    et = moments_to_et(np.asarray(moments, dtype=np.float64))

    nc = int(n_ccds) if n_ccds is not None else (int(c_arr.max()) + 1 if c_arr.size else 1)
    n_exp = int(e_arr.max()) + 1 if e_arr.size else 0

    if snr is None:
        w = np.ones(len(e_arr), dtype=np.float64)
    else:
        s = np.asarray(snr, dtype=np.float64)
        w = np.maximum(np.where(np.isfinite(s), s, 1.0), 1.0) ** 2
        w_med = float(np.median(w)) if w.size else 1.0
        w = np.clip(w / max(w_med, 1e-12), 0.05, 10.0)

    # Subtract per-exposure weighted mean so seeing/jitter do not leak into the static map.
    # Vectorized via bincount so 10^7-star / 10^4-exposure surveys run in < 1s.
    w_exp = np.bincount(e_arr, weights=w, minlength=n_exp).astype(np.float64)
    w_exp_safe = np.where(w_exp > 0.0, w_exp, 1.0)
    mean_exp = np.column_stack(
        [np.bincount(e_arr, weights=w * et[:, k], minlength=n_exp) / w_exp_safe for k in range(3)]
    )
    mean_per_star = mean_exp[e_arr]
    delta = np.empty_like(et)
    if t_mode == "additive":
        delta[:, 0] = et[:, 0] - mean_per_star[:, 0]
    else:
        delta[:, 0] = et[:, 0] / np.maximum(mean_per_star[:, 0], 1e-6) - 1.0
    delta[:, 1] = et[:, 1] - mean_per_star[:, 1]
    delta[:, 2] = et[:, 2] - mean_per_star[:, 2]

    ix = np.clip(np.floor(u_arr * nx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor(v_arr * ny).astype(np.int64), 0, ny - 1)
    c_clip = np.clip(c_arr, 0, nc - 1)
    cell = (c_clip * ny + iy) * nx + ix
    n_cells = nc * ny * nx

    w_cell = np.bincount(cell, weights=w, minlength=n_cells).astype(np.float64)
    n_cell = np.bincount(cell, minlength=n_cells).astype(np.float64)
    grid_flat = np.zeros((n_cells, 3), dtype=np.float64)
    shrink = n_cell / (n_cell + max(float(shrink_n0), 0.0))
    for k in range(3):
        s_k = np.bincount(cell, weights=w * delta[:, k], minlength=n_cells)
        raw_mean = np.where(w_cell > 0.0, s_k / np.where(w_cell > 0.0, w_cell, 1.0), 0.0)
        grid_flat[:, k] = raw_mean * shrink

    return StaticPsfTemplate(
        grid=grid_flat.reshape(nc, ny, nx, 3),
        counts=n_cell.reshape(nc, ny, nx),
        n_ccds=nc,
        nx=int(nx),
        ny=int(ny),
        ccd_nx=float(ccd_nx),
        ccd_ny=float(ccd_ny),
        shrink_n0=float(shrink_n0),
        t_mode=t_mode,
        metadata={"source": "learned_from_train_stars", "n_exposures": n_exp, "n_stars": len(e_arr)},
    )


def _chip_normalized_uv(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    pixel_scale_arcsec: float = 0.187,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute chip-normalized ``[0, 1]`` coordinates ``(u_norm, v_norm)`` for train and test."""
    if "x_px" in train and "y_px" in train and "x_px" in test and "y_px" in test:
        ccd_shape = train.get("ccd_shape_px", (2048, 4612))
        nx_px, ny_px = float(ccd_shape[0]), float(ccd_shape[1])
        # Support both 0-based and 1-based pixel coordinates cleanly in [0, 1].
        tr_u = np.clip((np.asarray(train["x_px"], dtype=np.float64) - 1.0) / nx_px, 0.0, 1.0)
        tr_v = np.clip((np.asarray(train["y_px"], dtype=np.float64) - 1.0) / ny_px, 0.0, 1.0)
        te_u = np.clip((np.asarray(test["x_px"], dtype=np.float64) - 1.0) / nx_px, 0.0, 1.0)
        te_v = np.clip((np.asarray(test["y_px"], dtype=np.float64) - 1.0) / ny_px, 0.0, 1.0)
        return tr_u, tr_v, te_u, te_v

    tr_ccd = np.asarray(train["ccd"], dtype=np.int64)
    te_ccd = np.asarray(test["ccd"], dtype=np.int64)
    tr_u_am = np.asarray(train["u_arcmin"], dtype=np.float64)
    tr_v_am = np.asarray(train["v_arcmin"], dtype=np.float64)
    te_u_am = np.asarray(test["u_arcmin"], dtype=np.float64)
    te_v_am = np.asarray(test["v_arcmin"], dtype=np.float64)

    if "ccd_centers_arcmin" in train and "ccd_shape_px" in train:
        centers = np.asarray(train["ccd_centers_arcmin"], dtype=np.float64)
        ccd_shape = train["ccd_shape_px"]
        width_am = float(ccd_shape[0]) * float(pixel_scale_arcsec) / 60.0
        height_am = float(ccd_shape[1]) * float(pixel_scale_arcsec) / 60.0
        tr_u = np.clip((tr_u_am - centers[tr_ccd, 0]) / width_am + 0.5, 0.0, 1.0)
        tr_v = np.clip((tr_v_am - centers[tr_ccd, 1]) / height_am + 0.5, 0.0, 1.0)
        te_u = np.clip((te_u_am - centers[te_ccd, 0]) / width_am + 0.5, 0.0, 1.0)
        te_v = np.clip((te_v_am - centers[te_ccd, 1]) / height_am + 0.5, 0.0, 1.0)
        return tr_u, tr_v, te_u, te_v

    # Fallback: per-CCD bounding box from training stars.
    n_ccd = max(int(tr_ccd.max()) if tr_ccd.size else 0, int(te_ccd.max()) if te_ccd.size else 0) + 1
    tr_u = np.zeros_like(tr_u_am)
    tr_v = np.zeros_like(tr_v_am)
    te_u = np.zeros_like(te_u_am)
    te_v = np.zeros_like(te_v_am)
    for c in range(n_ccd):
        mtr = tr_ccd == c
        mte = te_ccd == c
        if not np.any(mtr):
            continue
        u0, u1 = float(tr_u_am[mtr].min()), float(tr_u_am[mtr].max())
        v0, v1 = float(tr_v_am[mtr].min()), float(tr_v_am[mtr].max())
        du = max(u1 - u0, 1e-6)
        dv = max(v1 - v0, 1e-6)
        tr_u[mtr] = np.clip((tr_u_am[mtr] - u0) / du, 0.0, 1.0)
        tr_v[mtr] = np.clip((tr_v_am[mtr] - v0) / dv, 0.0, 1.0)
        if np.any(mte):
            te_u[mte] = np.clip((te_u_am[mte] - u0) / du, 0.0, 1.0)
            te_v[mte] = np.clip((te_v_am[mte] - v0) / dv, 0.0, 1.0)
    return tr_u, tr_v, te_u, te_v


def _poly2d_design_norm(u_norm: np.ndarray, v_norm: np.ndarray, degree: int) -> np.ndarray:
    u = 2.0 * u_norm - 1.0
    v = 2.0 * v_norm - 1.0
    cols = []
    for total in range(int(degree) + 1):
        for b in range(total + 1):
            a = total - b
            cols.append((u**a) * (v**b))
    return np.column_stack(cols)


def _matern32_kernel(
    u1: np.ndarray,
    v1: np.ndarray,
    u2: np.ndarray,
    v2: np.ndarray,
    length_scale_arcmin: float,
) -> np.ndarray:
    dx = u1[:, None] - u2[None, :]
    dy = v1[:, None] - v2[None, :]
    r = np.hypot(dx, dy) / max(float(length_scale_arcmin), 1e-4)
    s = np.sqrt(3.0) * r
    return (1.0 + s) * np.exp(-s)


def _snr_weights(snr: np.ndarray) -> np.ndarray:
    w = np.where(np.isfinite(snr) & (snr > 0.0), snr**2, 1.0)
    w_mean = float(np.mean(w)) if w.size else 1.0
    return w / max(w_mean, 1e-12)


def _fit_predict_poly_residual(
    u_tr: np.ndarray,
    v_tr: np.ndarray,
    res_tr: np.ndarray,
    w_tr: np.ndarray,
    u_te: np.ndarray,
    v_te: np.ndarray,
    *,
    degree: int,
    ridge: float,
) -> np.ndarray:
    n_train = len(u_tr)
    eff_deg = int(degree)
    if ridge <= 0.0:
        while eff_deg > 0 and (eff_deg + 1) * (eff_deg + 2) // 2 > n_train:
            eff_deg -= 1
    a_tr = _poly2d_design_norm(u_tr, v_tr, eff_deg)
    a_te = _poly2d_design_norm(u_te, v_te, eff_deg)
    sw = np.sqrt(w_tr)[:, None]
    aw = a_tr * sw
    yw = res_tr * sw
    if ridge > 0.0:
        ata = aw.T @ aw
        pen = np.eye(a_tr.shape[1], dtype=np.float64) * float(ridge)
        pen[0, 0] = 0.0
        coeffs = np.linalg.solve(ata + pen, aw.T @ yw)
    else:
        coeffs, *_ = np.linalg.lstsq(aw, yw, rcond=None)
    return a_te @ coeffs


def _fit_predict_rbf_residual(
    u_tr: np.ndarray,
    v_tr: np.ndarray,
    res_tr: np.ndarray,
    w_tr: np.ndarray,
    u_te: np.ndarray,
    v_te: np.ndarray,
    *,
    length_scale_arcmin: float,
    noise_var: float,
) -> np.ndarray:
    w_sum = float(np.sum(w_tr))
    mean_res = np.sum(res_tr * w_tr[:, None], axis=0) / max(w_sum, 1e-12)
    centered = res_tr - mean_res[None, :]
    k_mat = _matern32_kernel(u_tr, v_tr, u_tr, v_tr, length_scale_arcmin)
    k_mat[np.diag_indices_from(k_mat)] += float(noise_var) / np.clip(w_tr, 0.1, 10.0)
    alpha = np.linalg.solve(k_mat, centered)
    k_star = _matern32_kernel(u_te, v_te, u_tr, v_tr, length_scale_arcmin)
    return mean_res[None, :] + k_star @ alpha


def fit_predict_static_residual(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    method: str = "rbf",
    degree: int = 1,
    ridge: float = 1e-2,
    rbf_length_scale_arcmin: float = 3.74,
    rbf_noise_var: float = 0.05,
    template: StaticPsfTemplate | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
    t_mode: str = "additive",
    bilinear_template: bool = True,
    cross_ccd: bool = False,
    pixel_scale_arcsec: float = 0.187,
) -> Float[np.ndarray, "n_test 3"]:
    """Static-template-residual PSF interpolator conforming to ``psf.benchmark``'s contract.

    Parameters
    ----------
    train, test : Mapping[str, Any]
        Public observable dicts from :func:`narcissus.images.psf.benchmark.generate_benchmark_case`
        (or real-star catalogs with matching keys).
    method : {"poly", "rbf"}
        Residual interpolator applied after subtracting the static focal-plane optical template.
    degree : int
        Polynomial degree for ``method="poly"`` (default ``1`` for ``static_res_deg1``).
    ridge : float
        Ridge penalty on non-constant polynomial terms for ``method="poly"``.
    rbf_length_scale_arcmin : float
        Matérn-3/2 correlation length in arcminutes (``3.74'`` = ``1200 px`` at MegaCam ``0.187"/px``).
    rbf_noise_var : float
        Diagonal nugget variance for Matérn-3/2 RBF (scaled inversely with normalized S/N^2 weights).
    template : StaticPsfTemplate | None
        Optional pre-built static optical template (e.g. from :func:`load_static_template`).
        When ``None``, learns the static template directly from ``train`` across exposures.
    nx_grid, ny_grid : int | None
        Per-CCD grid resolution when learning the template from ``train``. Defaults to
        ``(2, 4)`` when ``n_exp < 50`` and ``(8, 16)`` for large multi-exposure surveys.
    shrink_n0 : float
        Empirical-Bayes shrinkage count for self-learned static templates.
    t_mode : {"additive", "fractional"}
        Size-template subtraction mode when learning the template from ``train``.
    bilinear_template : bool
        Whether to bilinearly interpolate the static template between cell centers.
    cross_ccd : bool
        When ``True`` and ``method="rbf"``, fits the Matérn-3/2 residual GP across the entire
        focal plane ``(u_arcmin, v_arcmin)`` per exposure, preserving cross-CCD atmospheric
        continuity after the discontinuous static chip-edge optical template has been removed.
    """
    if method not in ("poly", "rbf"):
        raise ValueError(f"method must be 'poly' or 'rbf', got {method!r}")

    tr_exp = np.asarray(train["exp_idx"], dtype=np.int64)
    tr_ccd = np.asarray(train["ccd"], dtype=np.int64)
    tr_u_am = np.asarray(train["u_arcmin"], dtype=np.float64)
    tr_v_am = np.asarray(train["v_arcmin"], dtype=np.float64)
    tr_snr = np.asarray(train["snr"], dtype=np.float64) if "snr" in train else np.ones(len(tr_exp))
    tr_m = np.asarray(train["measured"], dtype=np.float64)

    te_exp = np.asarray(test["exp_idx"], dtype=np.int64)
    te_ccd = np.asarray(test["ccd"], dtype=np.int64)
    te_u_am = np.asarray(test["u_arcmin"], dtype=np.float64)
    te_v_am = np.asarray(test["v_arcmin"], dtype=np.float64)

    n_test = len(te_exp)
    if n_test == 0:
        return np.zeros((0, 3), dtype=np.float64)

    tr_u_norm, tr_v_norm, te_u_norm, te_v_norm = _chip_normalized_uv(
        train, test, pixel_scale_arcsec=pixel_scale_arcsec
    )
    n_exp = max(int(tr_exp.max()) if tr_exp.size else -1, int(te_exp.max()) if te_exp.size else -1) + 1
    n_ccd = max(int(tr_ccd.max()) if tr_ccd.size else -1, int(te_ccd.max()) if te_ccd.size else -1) + 1

    if template is None:
        nx = int(nx_grid) if nx_grid is not None else (8 if n_exp >= 50 else 2)
        ny = int(ny_grid) if ny_grid is not None else (16 if n_exp >= 50 else 4)
        ccd_shape = train.get("ccd_shape_px", (2048, 4612))
        tpl = build_static_template_from_stars(
            tr_exp,
            tr_ccd,
            tr_u_norm,
            tr_v_norm,
            tr_m,
            snr=tr_snr,
            n_ccds=n_ccd,
            nx=nx,
            ny=ny,
            ccd_nx=float(ccd_shape[0]),
            ccd_ny=float(ccd_shape[1]),
            shrink_n0=shrink_n0,
            t_mode=t_mode,
        )
    else:
        tpl = template

    tr_et = moments_to_et(tr_m)
    tr_tpl = eval_static_template(tpl, tr_ccd, tr_u_norm, tr_v_norm, bilinear=bilinear_template)
    te_tpl = eval_static_template(tpl, te_ccd, te_u_norm, te_v_norm, bilinear=bilinear_template)

    if tpl.t_mode == "additive":
        res_t = tr_et[:, 0] - tr_tpl[:, 0]
    else:
        res_t = tr_et[:, 0] / np.clip(1.0 + tr_tpl[:, 0], 0.5, 1.5)
    tr_res = np.column_stack([res_t, tr_et[:, 1] - tr_tpl[:, 1], tr_et[:, 2] - tr_tpl[:, 2]])

    pred_et = np.zeros((n_test, 3), dtype=np.float64)

    for e in range(n_exp):
        em_tr = tr_exp == e
        em_te = te_exp == e
        if not np.any(em_te):
            continue
        if not np.any(em_tr):
            continue

        w_exp = _snr_weights(tr_snr[em_tr])
        exp_res_fallback = np.sum(tr_res[em_tr] * w_exp[:, None], axis=0) / max(float(w_exp.sum()), 1e-12)

        if cross_ccd and method == "rbf":
            res_pred = _fit_predict_rbf_residual(
                tr_u_am[em_tr],
                tr_v_am[em_tr],
                tr_res[em_tr],
                w_exp,
                te_u_am[em_te],
                te_v_am[em_te],
                length_scale_arcmin=rbf_length_scale_arcmin,
                noise_var=rbf_noise_var,
            )
            if tpl.t_mode == "additive":
                t_out = np.maximum(res_pred[:, 0] + te_tpl[em_te, 0], 1e-6)
            else:
                t_out = np.maximum(res_pred[:, 0] * np.clip(1.0 + te_tpl[em_te, 0], 0.5, 1.5), 1e-6)
            pred_et[em_te, 0] = t_out
            pred_et[em_te, 1] = res_pred[:, 1] + te_tpl[em_te, 1]
            pred_et[em_te, 2] = res_pred[:, 2] + te_tpl[em_te, 2]
            continue

        for c in range(n_ccd):
            m_te = em_te & (te_ccd == c)
            if not np.any(m_te):
                continue
            m_tr = em_tr & (tr_ccd == c)
            if not np.any(m_tr):
                res_pred = np.broadcast_to(exp_res_fallback, (int(m_te.sum()), 3)).copy()
            else:
                w_c = _snr_weights(tr_snr[m_tr])
                if method == "poly":
                    res_pred = _fit_predict_poly_residual(
                        tr_u_norm[m_tr],
                        tr_v_norm[m_tr],
                        tr_res[m_tr],
                        w_c,
                        te_u_norm[m_te],
                        te_v_norm[m_te],
                        degree=degree,
                        ridge=ridge,
                    )
                else:
                    res_pred = _fit_predict_rbf_residual(
                        tr_u_am[m_tr],
                        tr_v_am[m_tr],
                        tr_res[m_tr],
                        w_c,
                        te_u_am[m_te],
                        te_v_am[m_te],
                        length_scale_arcmin=rbf_length_scale_arcmin,
                        noise_var=rbf_noise_var,
                    )

            if tpl.t_mode == "additive":
                t_out = np.maximum(res_pred[:, 0] + te_tpl[m_te, 0], 1e-6)
            else:
                t_out = np.maximum(res_pred[:, 0] * np.clip(1.0 + te_tpl[m_te, 0], 0.5, 1.5), 1e-6)
            pred_et[m_te, 0] = t_out
            pred_et[m_te, 1] = res_pred[:, 1] + te_tpl[m_te, 1]
            pred_et[m_te, 2] = res_pred[:, 2] + te_tpl[m_te, 2]

    t_final = pred_et[:, 0]
    return np.column_stack([t_final, pred_et[:, 1] * t_final, pred_et[:, 2] * t_final])


def fit_predict_static_res_deg1(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    ridge: float = 1e-2,
    template: StaticPsfTemplate | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
) -> Float[np.ndarray, "n_test 3"]:
    """Convenience ``benchmark`` adapter for ``static_res_deg1`` (static template + ridge deg-1 poly)."""
    return fit_predict_static_residual(
        train,
        test,
        method="poly",
        degree=1,
        ridge=ridge,
        template=template,
        nx_grid=nx_grid,
        ny_grid=ny_grid,
        shrink_n0=shrink_n0,
    )


def fit_predict_static_res_rbf(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    rbf_length_scale_arcmin: float = 3.74,
    rbf_noise_var: float = 0.05,
    template: StaticPsfTemplate | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
) -> Float[np.ndarray, "n_test 3"]:
    """Convenience ``benchmark`` adapter for ``static_res_rbf`` (static template + per-CCD Matérn-3/2)."""
    return fit_predict_static_residual(
        train,
        test,
        method="rbf",
        rbf_length_scale_arcmin=rbf_length_scale_arcmin,
        rbf_noise_var=rbf_noise_var,
        template=template,
        nx_grid=nx_grid,
        ny_grid=ny_grid,
        shrink_n0=shrink_n0,
        cross_ccd=False,
    )


def fit_predict_static_res_rbf_fp(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    rbf_length_scale_arcmin: float = 3.74,
    rbf_noise_var: float = 0.05,
    template: StaticPsfTemplate | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
) -> Float[np.ndarray, "n_test 3"]:
    """Convenience ``benchmark`` adapter for cross-CCD ``static_res_rbf_fp`` (static template + focal-plane Matérn-3/2)."""
    return fit_predict_static_residual(
        train,
        test,
        method="rbf",
        rbf_length_scale_arcmin=rbf_length_scale_arcmin,
        rbf_noise_var=rbf_noise_var,
        template=template,
        nx_grid=nx_grid,
        ny_grid=ny_grid,
        shrink_n0=shrink_n0,
        cross_ccd=True,
    )


def _gp8_geom_matrices(
    uv_a: np.ndarray,
    ccd_a: np.ndarray,
    uv_b: np.ndarray,
    ccd_b: np.ndarray,
    ccd_centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute pairwise distance, same-CCD indicator, and centered-gradient dot products."""
    ua = np.asarray(uv_a, dtype=np.float64)
    ub = np.asarray(uv_b, dtype=np.float64)
    ca = np.asarray(ccd_a, dtype=np.int64)
    cb = np.asarray(ccd_b, dtype=np.int64)
    diff = ua[:, None, :] - ub[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    same_ccd = (ca[:, None] == cb[None, :]).astype(np.float64)
    du_a = ua - ccd_centers[ca]
    du_b = ub - ccd_centers[cb]
    grad_dot = same_ccd * (du_a @ du_b.T)
    return dist, same_ccd, grad_dot


def _gp8_base_kernel_from_geom(
    dist: np.ndarray,
    same_ccd: np.ndarray,
    grad_dot: np.ndarray,
    params: Gp8Hyperparams,
) -> np.ndarray:
    return (
        params.s_spatial * matern_5_6(dist / params.l_spatial)
        + params.s_ccd * same_ccd
        + params.s_grad * grad_dot
    )


def _gp8_params_to_log6(params: Gp8Hyperparams) -> np.ndarray:
    return np.log(
        np.array(
            [
                params.s_spatial,
                params.l_spatial,
                params.s_ccd,
                params.s_grad,
                params.s_noise0,
                params.s_noise_snr,
            ],
            dtype=np.float64,
        )
    )


def _gp8_params_from_log6(log6: np.ndarray) -> Gp8Hyperparams:
    vals = np.exp(np.asarray(log6, dtype=np.float64))
    return Gp8Hyperparams(
        s_spatial=float(vals[0]),
        l_spatial=float(vals[1]),
        s_ccd=float(vals[2]),
        s_grad=float(vals[3]),
        s_mode=1.0,
        s_noise0=float(vals[4]),
        s_noise_snr=float(vals[5]),
    )


def _gp8_nll_from_geom(
    log6: np.ndarray,
    blocks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Exact block-diagonal GP8 negative log marginal likelihood summed over exposure blocks.

    For `field="e"` (2 components) with no low-rank `wmodes`, `gp8_kernel` is block-diagonal
    `I_2 kron K_base`, so factoring the single `N x N` block `K_base + D` once and solving for
    both columns simultaneously is algebraically identical to factoring the `2N x 2N` matrix
    at 1/8th the Cholesky cost.
    """
    p = _gp8_params_from_log6(log6)
    total_nll = 0.0
    for dist, same_ccd, grad_dot, q_norm, y_2d in blocks:
        k_mat = _gp8_base_kernel_from_geom(dist, same_ccd, grad_dot, p)
        diag_idx = np.diag_indices(k_mat.shape[0])
        k_mat[diag_idx] += (p.s_noise0 + p.s_noise_snr * q_norm) + 1e-12
        try:
            cf = cho_factor(k_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30
        alpha = cho_solve(cf, y_2d, check_finite=False)
        logdet_1 = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        n_comp = y_2d.shape[1]
        total_nll += 0.5 * (float(np.sum(y_2d * alpha)) + n_comp * logdet_1)
    return total_nll


def fit_gp8_hyperparams_fast(
    uv: Float[ArrayLike, "n_stars 2"],
    ccd: Int[ArrayLike, "n_stars"],
    y: Float[ArrayLike, "..."],
    snr: Float[ArrayLike, "n_stars"],
    *,
    ccd_centers: Float[ArrayLike, "n_ccd 2"],
    field: Literal["e", "t"] = "e",
    init: Gp8Hyperparams | None = None,
    maxiter: int = 30,
    min_length: float = 1.5,
    min_noise_snr: float | None = None,
) -> Gp8Hyperparams:
    """Fit `gp8` hyperparameters via exact precomputed-geometry block-diagonal Cholesky.

    Algebraically identical to :func:`narcissus.images.psf.fit_gp8_hyperparams` when
    ``mode_vectors is None``, while avoiding redundant `2N x 2N` factorizations and
    repeated pairwise distance evaluations inside L-BFGS-B.
    """
    uv_arr = np.asarray(uv, dtype=np.float64)
    ccd_arr = np.asarray(ccd, dtype=np.int64)
    centers_arr = np.asarray(ccd_centers, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if field == "e":
        if y_arr.ndim != 2 or y_arr.shape[1] != 2:
            raise ValueError("y must have shape (N, 2) for field='e'.")
    else:
        y_arr = y_arr.reshape(-1, 1)

    q_raw = 1.0 / np.maximum(np.asarray(snr, dtype=np.float64), 1.0) ** 2
    q_med = max(float(np.median(q_raw)), 1e-30)
    q_norm = q_raw / q_med
    dist, same_ccd, grad_dot = _gp8_geom_matrices(uv_arr, ccd_arr, uv_arr, ccd_arr, centers_arr)
    blocks = [(dist, same_ccd, grad_dot, q_norm, y_arr)]

    log_min_noise_snr = (
        float(np.log(max(float(min_noise_snr), 1e-12))) if min_noise_snr is not None else -20.0
    )
    x0 = _gp8_params_to_log6(Gp8Hyperparams() if init is None else init)
    x0[1] = max(x0[1], float(np.log(min_length)))
    x0[5] = max(x0[5], log_min_noise_snr)
    bounds = [
        (-20.0, 2.0),
        (float(np.log(min_length)), 6.0),
        (-20.0, 2.0),
        (-20.0, 2.0),
        (-20.0, 2.0),
        (log_min_noise_snr, 2.0),
    ]
    res = minimize(
        _gp8_nll_from_geom,
        x0,
        args=(blocks,),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(maxiter)},
    )
    return _gp8_params_from_log6(res.x)


def _predict_gp8_block_diag(
    uv_tr: np.ndarray,
    ccd_tr: np.ndarray,
    q_tr: np.ndarray,
    y_c: np.ndarray,
    mean_res: np.ndarray,
    uv_te: np.ndarray,
    ccd_te: np.ndarray,
    ccd_centers: np.ndarray,
    params_e: Gp8Hyperparams,
    params_t: Gp8Hyperparams,
) -> np.ndarray:
    """Exact block-diagonal `gp8` prediction returning `(n_te, 3)` for `(e1_res, e2_res, 1 + dT/T)`."""
    dist_tt, same_tt, grad_tt = _gp8_geom_matrices(uv_tr, ccd_tr, uv_tr, ccd_tr, ccd_centers)
    dist_qt, same_qt, grad_qt = _gp8_geom_matrices(uv_te, ccd_te, uv_tr, ccd_tr, ccd_centers)
    n_te = uv_te.shape[0]
    pred = np.zeros((n_te, 3), dtype=np.float64)

    for cols, params in (([0, 1], params_e), ([2], params_t)):
        k_tt = _gp8_base_kernel_from_geom(dist_tt, same_tt, grad_tt, params)
        diag_idx = np.diag_indices(k_tt.shape[0])
        k_tt[diag_idx] += (params.s_noise0 + params.s_noise_snr * q_tr) + 1e-12
        cf = cho_factor(k_tt, lower=True, check_finite=False)
        k_qt = _gp8_base_kernel_from_geom(dist_qt, same_qt, grad_qt, params)
        pred[:, cols] = k_qt @ cho_solve(cf, y_c[:, cols], check_finite=False)

    total = mean_res[None, :] + pred
    return np.column_stack([total[:, 0], total[:, 1], total[:, 2] + 1.0])


def fit_predict_static_res_gp8(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    template: StaticPsfTemplate | None = None,
    ccd_centers_arcmin: Float[ArrayLike, "n_ccd 2"] | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
    t_mode: str = "additive",
    min_length_arcmin: float = 1.5,
    maxiter: int = 30,
    maxiter_warm: int = 8,
    n_hyper: int = 250,
    hyper_mode: str = "per_exposure",
    n_calib_exps: int = 3,
    sky_floor_nugget: bool = False,
    clip_sigma: float | None = None,
    seed: int = 0,
) -> Float[np.ndarray, "n_test 3"]:
    """Hybrid 40-CCD static optical template + `gp8` cross-CCD atmospheric GP PSF interpolator.

    Subtracts a pre-built (e.g., 9-year 10.5M-star MegaCam) or multi-exposure learned
    :class:`StaticPsfTemplate` to zero the repeating focal-plane optical floor in ``< 1 ms``,
    then fits Cail's Matérn-5/6 + per-CCD constant/gradient + S/N-weighted ``gp8`` GP directly
    to the per-exposure residuals — eliminating ``fp6_gp8``'s multi-exposure ``fp6`` fit.

    Parameters
    ----------
    hyper_mode : {"per_exposure", "warm_start", "empirical_bayes"}
        Hyperparameter optimization strategy:
        - ``"per_exposure"``: full exact L-BFGS-B optimization per exposure (``maxiter``).
        - ``"warm_start"``: full optimization on the first exposure, then warm-started
          ``maxiter_warm`` L-BFGS-B refinement on subsequent exposures.
        - ``"empirical_bayes"``: pools the marginal likelihood across ``n_calib_exps``
          exposures once and reuses the shared `(params_e, params_t)` for all exposures.
    """
    if hyper_mode not in ("per_exposure", "warm_start", "empirical_bayes"):
        raise ValueError(
            f"hyper_mode must be 'per_exposure', 'warm_start', or 'empirical_bayes', got {hyper_mode!r}"
        )

    tr_exp = np.asarray(train["exp_idx"], dtype=np.int64)
    tr_ccd = np.asarray(train["ccd"], dtype=np.int64)
    tr_uv = np.column_stack([train["u_arcmin"], train["v_arcmin"]]).astype(np.float64)
    tr_snr = np.asarray(train["snr"], dtype=np.float64)
    tr_m = np.asarray(train["measured"], dtype=np.float64)

    te_exp = np.asarray(test["exp_idx"], dtype=np.int64)
    te_ccd = np.asarray(test["ccd"], dtype=np.int64)
    te_uv = np.column_stack([test["u_arcmin"], test["v_arcmin"]]).astype(np.float64)

    if ccd_centers_arcmin is None:
        if "ccd_centers_arcmin" in train:
            centers = np.asarray(train["ccd_centers_arcmin"], dtype=np.float64)
        else:
            nc_tmp = max(int(tr_ccd.max()) if tr_ccd.size else 0, int(te_ccd.max()) if te_ccd.size else 0) + 1
            centers = np.array(
                [tr_uv[tr_ccd == c].mean(axis=0) if np.any(tr_ccd == c) else [0.0, 0.0] for c in range(nc_tmp)],
                dtype=np.float64,
            )
    else:
        centers = np.asarray(ccd_centers_arcmin, dtype=np.float64)

    n_ccd = max(
        int(centers.shape[0]),
        int(tr_ccd.max()) + 1 if tr_ccd.size else 1,
        int(te_ccd.max()) + 1 if te_ccd.size else 1,
    )
    n_exp = max(int(tr_exp.max()) if tr_exp.size else -1, int(te_exp.max()) if te_exp.size else -1) + 1
    tr_u_norm, tr_v_norm, te_u_norm, te_v_norm = _chip_normalized_uv(train, test)

    if template is None:
        n_unique_exp = int(len(np.unique(tr_exp)))
        gx = int(nx_grid) if nx_grid is not None else (8 if n_unique_exp >= 20 else 2)
        gy = int(ny_grid) if ny_grid is not None else (16 if n_unique_exp >= 20 else 4)
        ccd_shape = train.get("ccd_shape_px", (2048, 4612))
        tpl = build_static_template_from_stars(
            tr_exp,
            tr_ccd,
            tr_u_norm,
            tr_v_norm,
            tr_m,
            snr=tr_snr,
            n_ccds=n_ccd,
            nx=gx,
            ny=gy,
            ccd_nx=float(ccd_shape[0]),
            ccd_ny=float(ccd_shape[1]),
            shrink_n0=shrink_n0,
            t_mode=t_mode,
        )
    else:
        tpl = template

    tr_et = moments_to_et(tr_m)
    tr_tpl = eval_static_template(tpl, tr_ccd, tr_u_norm, tr_v_norm)
    te_tpl = eval_static_template(tpl, te_ccd, te_u_norm, te_v_norm)

    # Remove static optical template from training star moments.
    tr_notpl_t = (
        np.maximum(tr_et[:, 0] - tr_tpl[:, 0], 1e-6)
        if tpl.t_mode == "additive"
        else tr_et[:, 0] / np.clip(1.0 + tr_tpl[:, 0], 0.5, 1.5)
    )
    tr_notpl_e1 = tr_et[:, 1] - tr_tpl[:, 1]
    tr_notpl_e2 = tr_et[:, 2] - tr_tpl[:, 2]

    rng = np.random.default_rng(seed)

    # Pre-package per-exposure residuals so empirical_bayes can pool cleanly.
    comp_noise_scale = np.array([1.0, 1.0, np.sqrt(2.0)], dtype=np.float64)
    exp_data: dict[int, dict[str, Any]] = {}
    for e in range(n_exp):
        em_tr = tr_exp == e
        if not np.any(em_tr):
            continue
        uv_e = tr_uv[em_tr]
        ccd_e = tr_ccd[em_tr]
        snr_e = tr_snr[em_tr]
        notpl_t_e = tr_notpl_t[em_tr]
        notpl_e1_e = tr_notpl_e1[em_tr]
        notpl_e2_e = tr_notpl_e2[em_tr]

        w_e = np.maximum(np.where(np.isfinite(snr_e), snr_e, 1.0), 1.0) ** 2
        t_exp = max(float(np.sum(w_e * notpl_t_e) / max(float(np.sum(w_e)), 1e-12)), 1e-6)
        res_dt = (notpl_t_e - t_exp) / t_exp
        y_res = np.column_stack([notpl_e1_e, notpl_e2_e, res_dt])

        if clip_sigma is not None and float(clip_sigma) > 0.0 and len(snr_e) >= 12:
            med_res = np.median(y_res, axis=0)
            r_init = y_res - med_res[None, :]
            mad = 1.4826 * np.median(np.abs(r_init), axis=0)
            sig_star = (1.0 / np.maximum(snr_e, 1.0))[:, None] * comp_noise_scale[None, :]
            thresh = float(clip_sigma) * np.maximum(mad[None, :], sig_star)
            cand = np.all(np.abs(r_init) <= thresh, axis=1)
            if int(cand.sum()) >= max(6, len(snr_e) // 2):
                uv_e = uv_e[cand]
                ccd_e = ccd_e[cand]
                snr_e = snr_e[cand]
                notpl_t_e = notpl_t_e[cand]
                notpl_e1_e = notpl_e1_e[cand]
                notpl_e2_e = notpl_e2_e[cand]
                w_e = np.maximum(np.where(np.isfinite(snr_e), snr_e, 1.0), 1.0) ** 2
                t_exp = max(float(np.sum(w_e * notpl_t_e) / max(float(np.sum(w_e)), 1e-12)), 1e-6)
                res_dt = (notpl_t_e - t_exp) / t_exp
                y_res = np.column_stack([notpl_e1_e, notpl_e2_e, res_dt])

        mean_res = y_res.mean(axis=0)
        y_c = y_res - mean_res
        q_raw = 1.0 / np.maximum(snr_e, 1.0) ** 2
        q_med = max(float(np.median(q_raw)), 1e-30)
        q_norm = q_raw / q_med
        exp_data[e] = {
            "uv": uv_e,
            "ccd": ccd_e,
            "snr": snr_e,
            "q_med": q_med,
            "q_norm": q_norm,
            "y_c": y_c,
            "mean_res": mean_res,
            "t_exp": t_exp,
        }

    # Optional empirical-Bayes pooled hyperparameter fit across calibration exposures.
    shared_pe: Gp8Hyperparams | None = None
    shared_pt: Gp8Hyperparams | None = None
    if hyper_mode == "empirical_bayes" and exp_data:
        active_exps = sorted(exp_data.keys())
        n_cal = min(max(int(n_calib_exps), 1), len(active_exps))
        calib_idx = np.linspace(0, len(active_exps) - 1, n_cal, dtype=int)
        calib_exps = [active_exps[i] for i in np.unique(calib_idx)]
        blocks_e = []
        blocks_t = []
        q_meds = []
        for ce in calib_exps:
            ed = exp_data[ce]
            n_e = len(ed["y_c"])
            sub = (
                rng.choice(n_e, size=min(int(n_hyper), n_e), replace=False)
                if n_e > n_hyper
                else np.arange(n_e)
            )
            dist, same_ccd, grad_dot = _gp8_geom_matrices(
                ed["uv"][sub], ed["ccd"][sub], ed["uv"][sub], ed["ccd"][sub], centers
            )
            q_sub_raw = 1.0 / np.maximum(ed["snr"][sub], 1.0) ** 2
            q_sub_med = max(float(np.median(q_sub_raw)), 1e-30)
            q_sub = q_sub_raw / q_sub_med
            q_meds.append(q_sub_med)
            blocks_e.append((dist, same_ccd, grad_dot, q_sub, ed["y_c"][sub, :2]))
            blocks_t.append((dist, same_ccd, grad_dot, q_sub, ed["y_c"][sub, 2:3]))

        log_min_e = float(np.log(max(0.5 * float(np.median(q_meds)), 1e-12))) if sky_floor_nugget else -20.0
        log_min_t = float(np.log(max(1.0 * float(np.median(q_meds)), 1e-12))) if sky_floor_nugget else -20.0
        x0_e = _gp8_params_to_log6(Gp8Hyperparams())
        x0_e[1] = max(x0_e[1], float(np.log(min_length_arcmin)))
        x0_e[5] = max(x0_e[5], log_min_e)
        x0_t = _gp8_params_to_log6(Gp8Hyperparams())
        x0_t[1] = max(x0_t[1], float(np.log(min_length_arcmin)))
        x0_t[5] = max(x0_t[5], log_min_t)
        bounds_e = [
            (-20.0, 2.0),
            (float(np.log(min_length_arcmin)), 6.0),
            (-20.0, 2.0),
            (-20.0, 2.0),
            (-20.0, 2.0),
            (log_min_e, 2.0),
        ]
        bounds_t = [
            (-20.0, 2.0),
            (float(np.log(min_length_arcmin)), 6.0),
            (-20.0, 2.0),
            (-20.0, 2.0),
            (-20.0, 2.0),
            (log_min_t, 2.0),
        ]
        res_e = minimize(
            _gp8_nll_from_geom,
            x0_e,
            args=(blocks_e,),
            method="L-BFGS-B",
            bounds=bounds_e,
            options={"maxiter": int(maxiter)},
        )
        res_t = minimize(
            _gp8_nll_from_geom,
            x0_t,
            args=(blocks_t,),
            method="L-BFGS-B",
            bounds=bounds_t,
            options={"maxiter": int(maxiter)},
        )
        shared_pe = _gp8_params_from_log6(res_e.x)
        shared_pt = _gp8_params_from_log6(res_t.x)

    pred = np.zeros((len(te_exp), 3), dtype=np.float64)
    prev_pe: Gp8Hyperparams | None = None
    prev_pt: Gp8Hyperparams | None = None

    for e in range(n_exp):
        em_te = te_exp == e
        if not np.any(em_te):
            continue
        if e not in exp_data:
            t_fb = np.maximum(0.31 + te_tpl[em_te, 0], 1e-6) if tpl.t_mode == "additive" else np.full(int(em_te.sum()), 0.31)
            pred[em_te] = np.column_stack([t_fb, te_tpl[em_te, 1] * t_fb, te_tpl[em_te, 2] * t_fb])
            continue

        ed = exp_data[e]
        if hyper_mode == "empirical_bayes":
            assert shared_pe is not None and shared_pt is not None
            pe, pt = shared_pe, shared_pt
        else:
            n_e = len(ed["y_c"])
            sub = (
                rng.choice(n_e, size=min(int(n_hyper), n_e), replace=False)
                if n_e > n_hyper
                else np.arange(n_e)
            )
            use_warm = hyper_mode == "warm_start" and prev_pe is not None and prev_pt is not None
            it_lim = int(maxiter_warm) if use_warm else int(maxiter)
            min_n_e = 0.5 * ed["q_med"] if sky_floor_nugget else None
            min_n_t = 1.0 * ed["q_med"] if sky_floor_nugget else None
            pe = fit_gp8_hyperparams_fast(
                ed["uv"][sub],
                ed["ccd"][sub],
                ed["y_c"][sub, :2],
                ed["snr"][sub],
                ccd_centers=centers,
                field="e",
                init=prev_pe if use_warm else None,
                maxiter=it_lim,
                min_length=min_length_arcmin,
                min_noise_snr=min_n_e,
            )
            pt = fit_gp8_hyperparams_fast(
                ed["uv"][sub],
                ed["ccd"][sub],
                ed["y_c"][sub, 2],
                ed["snr"][sub],
                ccd_centers=centers,
                field="t",
                init=prev_pt if use_warm else None,
                maxiter=it_lim,
                min_length=min_length_arcmin,
                min_noise_snr=min_n_t,
            )
            prev_pe, prev_pt = pe, pt

        gp_pred = _predict_gp8_block_diag(
            ed["uv"],
            ed["ccd"],
            ed["q_norm"],
            ed["y_c"],
            ed["mean_res"],
            te_uv[em_te],
            te_ccd[em_te],
            centers,
            pe,
            pt,
        )
        t_notpl = np.maximum(ed["t_exp"] * gp_pred[:, 2], 1e-6)
        if tpl.t_mode == "additive":
            t_out = np.maximum(t_notpl + te_tpl[em_te, 0], 1e-6)
        else:
            t_out = np.maximum(t_notpl * np.clip(1.0 + te_tpl[em_te, 0], 0.5, 1.5), 1e-6)
        e1_out = gp_pred[:, 0] + te_tpl[em_te, 1]
        e2_out = gp_pred[:, 1] + te_tpl[em_te, 2]
        pred[em_te] = np.column_stack([t_out, e1_out * t_out, e2_out * t_out])

    return pred


def fit_predict_static_res_gp8_warm(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    template: StaticPsfTemplate | None = None,
    ccd_centers_arcmin: Float[ArrayLike, "n_ccd 2"] | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
    min_length_arcmin: float = 1.5,
    maxiter: int = 30,
    maxiter_warm: int = 8,
    n_hyper: int = 250,
    sky_floor_nugget: bool = False,
    clip_sigma: float | None = None,
    seed: int = 0,
) -> Float[np.ndarray, "n_test 3"]:
    """Warm-started hybrid ``static_res_gp8_warm`` (full fit on exp 0, warm-started refinement thereafter)."""
    return fit_predict_static_res_gp8(
        train,
        test,
        template=template,
        ccd_centers_arcmin=ccd_centers_arcmin,
        nx_grid=nx_grid,
        ny_grid=ny_grid,
        shrink_n0=shrink_n0,
        min_length_arcmin=min_length_arcmin,
        maxiter=maxiter,
        maxiter_warm=maxiter_warm,
        n_hyper=n_hyper,
        hyper_mode="warm_start",
        sky_floor_nugget=sky_floor_nugget,
        clip_sigma=clip_sigma,
        seed=seed,
    )


def fit_predict_static_res_gp8_eb(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    template: StaticPsfTemplate | None = None,
    ccd_centers_arcmin: Float[ArrayLike, "n_ccd 2"] | None = None,
    nx_grid: int | None = None,
    ny_grid: int | None = None,
    shrink_n0: float = 5.0,
    min_length_arcmin: float = 1.5,
    maxiter: int = 30,
    n_hyper: int = 250,
    n_calib_exps: int = 3,
    sky_floor_nugget: bool = False,
    clip_sigma: float | None = None,
    seed: int = 0,
) -> Float[np.ndarray, "n_test 3"]:
    """Empirical-Bayes amortized ``static_res_gp8_eb`` (pooled GP8 hyperparams + fast per-exposure Cholesky)."""
    return fit_predict_static_res_gp8(
        train,
        test,
        template=template,
        ccd_centers_arcmin=ccd_centers_arcmin,
        nx_grid=nx_grid,
        ny_grid=ny_grid,
        shrink_n0=shrink_n0,
        min_length_arcmin=min_length_arcmin,
        maxiter=maxiter,
        n_hyper=n_hyper,
        hyper_mode="empirical_bayes",
        n_calib_exps=n_calib_exps,
        sky_floor_nugget=sky_floor_nugget,
        clip_sigma=clip_sigma,
        seed=seed,
    )
