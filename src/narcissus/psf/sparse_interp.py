"""Static-template-residual MegaCam PSF interpolation for sparse-star & sharp-seeing regimes.

Delta Burst 7 showed that the genuine 3.5-3.8 sigma sub-5' UNIONS v2.0.0 B-mode peaks at
R = 3-4' (MegaCam CCD/amplifier scale) and scales 2.7x stronger in sparse-star fields and
2.4x stronger in high PSF |dT/T| regions, while River 1 Wave 4 and the sharp-seeing star
selection study showed how sparse star counts (N_stars < 20/CCD) and sharp seeing (< 0.55")
destabilize standard per-CCD degree-2/3 PSFEx polynomial interpolation (Runge edge overshoot
and variance amplification).

This module provides:
1. `StaticOpticalTemplate`: Empirical-Bayes shrunk 40-CCD static optical template
   `(dT_static, de1_static, de2_static)` relative to per-exposure medians, with smooth
   bilinear evaluation inside each CCD.
2. `fit_ccd_poly_psf` / `predict_ccd_poly_psf`: Standard per-CCD degree-d (PSFEx-like)
   weighted polynomial baseline with optional ridge regularization.
3. `fit_static_template_residual_psf` / `predict_static_template_residual_psf`: Subtracts
   the static 40-CCD optical template before fitting a low-order polynomial or Matérn-3/2
   RBF-GP residual per CCD, then adds the static template back.
4. `ccd_edge_fraction` and `compute_rowe_stats_and_bmodes`: Diagnostic helpers for CCD-edge
   overshoot, Rowe statistics `rho_1..rho_5`, and pure B-mode PSF-residual `<M_x^2(R)>`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "CcdPolyPsfFit",
    "StaticOpticalTemplate",
    "StaticResidualPsfFit",
    "ccd_edge_fraction",
    "compute_rowe_stats_and_bmodes",
    "eval_static_optical_template",
    "fit_ccd_poly_psf",
    "fit_static_optical_template",
    "fit_static_template_residual_psf",
    "poly2d_design_matrix",
    "predict_ccd_poly_psf",
    "predict_static_template_residual_psf",
]


@dataclass(frozen=True)
class StaticOpticalTemplate:
    """Empirical-Bayes shrunk 40-CCD static optical template `(dT_static, de1_static, de2_static)`."""

    grid: np.ndarray  # shape (n_ccds, ny, nx, 3): [dT_static, de1_static, de2_static]
    counts: np.ndarray  # shape (n_ccds, ny, nx)
    n_ccds: int = 40
    nx: int = 8
    ny: int = 16
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0
    shrink_n0: float = 20.0
    t_mode: str = "additive"  # "additive" (T - T_exp_med) or "fractional" ((T - T_exp_med) / T_exp_med)


@dataclass(frozen=True)
class CcdPolyPsfFit:
    """Fitted per-CCD 2D polynomial PSF moment model."""

    degree: int
    coeffs: np.ndarray  # shape (n_terms, K)
    n_train: int
    ridge: float
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0


@dataclass(frozen=True)
class StaticResidualPsfFit:
    """Fitted static-template-residual per-CCD PSF interpolator (polynomial or Matérn-3/2 RBF)."""

    ccd: int
    method: str  # "poly" or "rbf"
    n_train: int
    t_mode: str = "additive"
    poly_fit: CcdPolyPsfFit | None = None
    # RBF-GP fields (populated when method == "rbf")
    train_x: np.ndarray | None = None
    train_y: np.ndarray | None = None
    rbf_mean: np.ndarray | None = None  # shape (3,)
    rbf_alpha: np.ndarray | None = None  # shape (n_train, 3)
    rbf_length_scale_px: float = 1200.0
    rbf_noise_var: float = 1e-4


def ccd_edge_fraction(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
) -> np.ndarray:
    """Return normalized distance to the nearest CCD boundary in `[0, 0.5]`."""
    fx = np.clip((np.asarray(x, dtype=np.float64) - 1.0) / float(ccd_nx), 0.0, 1.0)
    fy = np.clip((np.asarray(y, dtype=np.float64) - 1.0) / float(ccd_ny), 0.0, 1.0)
    return np.minimum(np.minimum(fx, 1.0 - fx), np.minimum(fy, 1.0 - fy))


def _cell_indices(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    nx: int,
    ny: int,
    ccd_nx: float,
    ccd_ny: float,
) -> np.ndarray:
    c = np.asarray(ccd, dtype=np.int64)
    ix = np.clip(np.floor((np.asarray(x, dtype=np.float64) - 1.0) / ccd_nx * nx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((np.asarray(y, dtype=np.float64) - 1.0) / ccd_ny * ny).astype(np.int64), 0, ny - 1)
    return (c * ny + iy) * nx + ix


def fit_static_optical_template(
    exp_id: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    T: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 20.0,
    t_mode: str = "additive",
) -> StaticOpticalTemplate:
    """Fit a 40-CCD static optical template `(dT_static, de1_static, de2_static)` across exposures.

    Subtracts each exposure's focal-plane median `(T_med, e1_med, e2_med)` before Empirical-Bayes
    averaging in `(ccd, ny, nx)` cells so atmospheric seeing and coherent per-exposure tracking
    ellipticity cancel out, leaving pure static MegaCam optics.
    """
    if t_mode not in ("additive", "fractional"):
        raise ValueError(f"t_mode must be 'additive' or 'fractional', got {t_mode!r}")

    exp_arr = np.asarray(exp_id, dtype=np.int64)
    ccd_arr = np.asarray(ccd, dtype=np.int64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    e1_arr = np.asarray(e1, dtype=np.float64)
    e2_arr = np.asarray(e2, dtype=np.float64)

    n_obj = len(exp_arr)
    order = np.argsort(exp_arr, kind="stable")
    exp_sorted = exp_arr[order]
    _, starts = np.unique(exp_sorted, return_index=True)
    ends = np.append(starts[1:], n_obj)

    dT_rel = np.empty(n_obj, dtype=np.float64)
    de1_rel = np.empty(n_obj, dtype=np.float64)
    de2_rel = np.empty(n_obj, dtype=np.float64)

    for st, en in zip(starts, ends):
        sel = order[st:en]
        t_med = float(np.nanmedian(T_arr[sel]))
        e1_med = float(np.nanmedian(e1_arr[sel]))
        e2_med = float(np.nanmedian(e2_arr[sel]))
        if t_mode == "additive":
            dT_rel[sel] = T_arr[sel] - t_med
        else:
            dT_rel[sel] = (T_arr[sel] - t_med) / max(t_med, 1e-6)
        de1_rel[sel] = e1_arr[sel] - e1_med
        de2_rel[sel] = e2_arr[sel] - e2_med

    valid = (
        np.isfinite(dT_rel) & np.isfinite(de1_rel) & np.isfinite(de2_rel)
        & (ccd_arr >= 0) & (ccd_arr < n_ccds)
    )
    vals = np.column_stack([dT_rel[valid], de1_rel[valid], de2_rel[valid]])
    cell = _cell_indices(
        ccd_arr[valid], x_arr[valid], y_arr[valid],
        nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny,
    )
    n_cells = int(n_ccds) * int(ny) * int(nx)
    cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    sums = np.column_stack([np.bincount(cell, weights=vals[:, k], minlength=n_cells) for k in range(3)])
    grid = (sums / (cnt[:, None] + float(shrink_n0))).reshape(n_ccds, ny, nx, 3)

    return StaticOpticalTemplate(
        grid=grid,
        counts=cnt.reshape(n_ccds, ny, nx),
        n_ccds=int(n_ccds),
        nx=int(nx),
        ny=int(ny),
        ccd_nx=float(ccd_nx),
        ccd_ny=float(ccd_ny),
        shrink_n0=float(shrink_n0),
        t_mode=t_mode,
    )


def eval_static_optical_template(
    template: StaticOpticalTemplate,
    ccd: np.ndarray | int,
    x: np.ndarray,
    y: np.ndarray,
    *,
    bilinear: bool = True,
) -> np.ndarray:
    """Evaluate a `StaticOpticalTemplate` at `(ccd, x, y)`, returning shape `(N, 3)`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.ndim(ccd) == 0:
        c_arr = np.full(len(x_arr), int(ccd), dtype=np.int64)
    else:
        c_arr = np.asarray(ccd, dtype=np.int64)

    c_arr = np.clip(c_arr, 0, template.n_ccds - 1)
    if not bilinear:
        cell = _cell_indices(
            c_arr, x_arr, y_arr,
            nx=template.nx, ny=template.ny,
            ccd_nx=template.ccd_nx, ccd_ny=template.ccd_ny,
        )
        return template.grid.reshape(-1, 3)[cell]

    # Bilinear interpolation between cell centers in [0, nx-1] x [0, ny-1]
    gx = (x_arr - 1.0) / template.ccd_nx * template.nx - 0.5
    gy = (y_arr - 1.0) / template.ccd_ny * template.ny - 0.5
    gx = np.clip(gx, 0.0, float(template.nx - 1))
    gy = np.clip(gy, 0.0, float(template.ny - 1))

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


def poly2d_design_matrix(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
    *,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
) -> np.ndarray:
    """2D polynomial design matrix on normalized CCD coordinates `u, v in [-1, 1]`."""
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    u = 2.0 * (np.asarray(x, dtype=np.float64) - 1.0) / float(ccd_nx) - 1.0
    v = 2.0 * (np.asarray(y, dtype=np.float64) - 1.0) / float(ccd_ny) - 1.0
    cols = []
    for total in range(int(degree) + 1):
        for b in range(total + 1):
            a = total - b
            cols.append((u ** a) * (v ** b))
    return np.column_stack(cols)


def fit_ccd_poly_psf(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    degree: int = 2,
    weights: np.ndarray | None = None,
    ridge: float = 0.0,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
) -> CcdPolyPsfFit:
    """Fit a per-CCD 2D polynomial (PSFEx-like baseline) to PSF moments `(N, K)` or `(N,)`.

    When `n_train` is smaller than `(degree+1)*(degree+2)//2` and `ridge == 0`, automatically
    steps down `degree` so the system remains well-posed.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    n_train = len(x_arr)
    if n_train == 0:
        raise ValueError("Cannot fit polynomial PSF with 0 stars")

    eff_deg = int(degree)
    if ridge <= 0.0:
        while eff_deg > 0 and (eff_deg + 1) * (eff_deg + 2) // 2 > n_train:
            eff_deg -= 1

    A = poly2d_design_matrix(x_arr, y_arr, eff_deg, ccd_nx=ccd_nx, ccd_ny=ccd_ny)
    n_terms = A.shape[1]
    if weights is None:
        w = np.ones(n_train, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        w_mean = float(np.mean(w))
        if w_mean > 0.0:
            w = w / w_mean
        else:
            w = np.ones(n_train, dtype=np.float64)

    sw = np.sqrt(w)[:, None]
    Aw = A * sw
    Yw = vals * sw

    if ridge > 0.0:
        ata = Aw.T @ Aw
        pen = np.eye(n_terms, dtype=np.float64) * float(ridge)
        pen[0, 0] = 0.0  # Leave constant intercept unpenalized
        coeffs = np.linalg.solve(ata + pen, Aw.T @ Yw)
    else:
        coeffs, *_ = np.linalg.lstsq(Aw, Yw, rcond=None)

    return CcdPolyPsfFit(
        degree=eff_deg,
        coeffs=coeffs,
        n_train=n_train,
        ridge=float(ridge),
        ccd_nx=float(ccd_nx),
        ccd_ny=float(ccd_ny),
    )


def predict_ccd_poly_psf(
    fit: CcdPolyPsfFit,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Evaluate a fitted `CcdPolyPsfFit` at `(x, y)`."""
    A = poly2d_design_matrix(x, y, fit.degree, ccd_nx=fit.ccd_nx, ccd_ny=fit.ccd_ny)
    out = A @ fit.coeffs
    return out[:, 0] if out.shape[1] == 1 else out


def _matern32_kernel(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    length_scale_px: float,
) -> np.ndarray:
    dx = x1[:, None] - x2[None, :]
    dy = y1[:, None] - y2[None, :]
    r = np.hypot(dx, dy) / max(float(length_scale_px), 1.0)
    s = np.sqrt(3.0) * r
    return (1.0 + s) * np.exp(-s)


def fit_static_template_residual_psf(
    ccd: int,
    x: np.ndarray,
    y: np.ndarray,
    T: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    template: StaticOpticalTemplate,
    *,
    method: str = "poly",
    degree: int = 1,
    weights: np.ndarray | None = None,
    ridge: float = 1e-2,
    rbf_length_scale_px: float = 1200.0,
    rbf_noise_var: float = 0.05,
    bilinear_template: bool = True,
) -> StaticResidualPsfFit:
    """Subtract static 40-CCD optical template and fit a low-order polynomial or Matérn-3/2 RBF residual.

    Parameters
    ----------
    ccd : int
        MegaCam CCD index in `[0, template.n_ccds)`.
    x, y : 1D arrays
        1-based pixel coordinates of training stars on this CCD.
    T, e1, e2 : 1D arrays
        Measured PSF moments of training stars.
    template : StaticOpticalTemplate
        Out-of-sample static 40-CCD optical template.
    method : {"poly", "rbf"}
        Residual interpolator type after template subtraction.
    degree : int
        Polynomial degree when `method == "poly"` (default 1: 3 parameters/CCD).
    ridge : float
        Ridge penalty on non-constant polynomial terms when `method == "poly"`.
    rbf_length_scale_px : float
        Matérn-3/2 correlation length in pixels when `method == "rbf"` (default 1200 px ~ 3.7').
    rbf_noise_var : float
        Relative noise-to-signal variance ratio `sigma_n^2 / sigma_f^2` on the GP diagonal.
    """
    if method not in ("poly", "rbf"):
        raise ValueError(f"method must be 'poly' or 'rbf', got {method!r}")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    e1_arr = np.asarray(e1, dtype=np.float64)
    e2_arr = np.asarray(e2, dtype=np.float64)

    tpl = eval_static_optical_template(template, int(ccd), x_arr, y_arr, bilinear=bilinear_template)
    if template.t_mode == "additive":
        res_T = T_arr - tpl[:, 0]
    else:
        res_T = T_arr / np.clip(1.0 + tpl[:, 0], 0.5, 1.5)
    res_e1 = e1_arr - tpl[:, 1]
    res_e2 = e2_arr - tpl[:, 2]
    res = np.column_stack([res_T, res_e1, res_e2])

    if method == "poly":
        pfit = fit_ccd_poly_psf(
            x_arr, y_arr, res,
            degree=degree, weights=weights, ridge=ridge,
            ccd_nx=template.ccd_nx, ccd_ny=template.ccd_ny,
        )
        return StaticResidualPsfFit(
            ccd=int(ccd),
            method="poly",
            n_train=len(x_arr),
            t_mode=template.t_mode,
            poly_fit=pfit,
        )

    # Matérn-3/2 GP/RBF residual around weighted mean
    if weights is None:
        w = np.ones(len(x_arr), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 1.0)
        w = w / float(np.mean(w))

    mean_res = np.sum(res * w[:, None], axis=0) / float(np.sum(w))
    centered = res - mean_res[None, :]
    K = _matern32_kernel(x_arr, y_arr, x_arr, y_arr, rbf_length_scale_px)
    diag_noise = float(rbf_noise_var) / np.clip(w, 0.1, 10.0)
    K[np.diag_indices_from(K)] += diag_noise
    alpha = np.linalg.solve(K, centered)

    return StaticResidualPsfFit(
        ccd=int(ccd),
        method="rbf",
        n_train=len(x_arr),
        t_mode=template.t_mode,
        train_x=x_arr.copy(),
        train_y=y_arr.copy(),
        rbf_mean=mean_res,
        rbf_alpha=alpha,
        rbf_length_scale_px=float(rbf_length_scale_px),
        rbf_noise_var=float(rbf_noise_var),
    )


def predict_static_template_residual_psf(
    fit: StaticResidualPsfFit,
    template: StaticOpticalTemplate,
    x: np.ndarray,
    y: np.ndarray,
    *,
    bilinear_template: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict `(T, e1, e2)` at `(x, y)` by adding back the static 40-CCD optical template."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    tpl = eval_static_optical_template(template, fit.ccd, x_arr, y_arr, bilinear=bilinear_template)

    if fit.method == "poly":
        assert fit.poly_fit is not None
        res_pred = predict_ccd_poly_psf(fit.poly_fit, x_arr, y_arr)
    else:
        assert fit.train_x is not None and fit.train_y is not None
        assert fit.rbf_mean is not None and fit.rbf_alpha is not None
        K_star = _matern32_kernel(x_arr, y_arr, fit.train_x, fit.train_y, fit.rbf_length_scale_px)
        res_pred = fit.rbf_mean[None, :] + K_star @ fit.rbf_alpha

    if fit.t_mode == "additive":
        T_pred = res_pred[:, 0] + tpl[:, 0]
    else:
        T_pred = res_pred[:, 0] * np.clip(1.0 + tpl[:, 0], 0.5, 1.5)
    e1_pred = res_pred[:, 1] + tpl[:, 1]
    e2_pred = res_pred[:, 2] + tpl[:, 2]
    return T_pred, e1_pred, e2_pred


def compute_rowe_stats_and_bmodes(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    e1_mod: np.ndarray,
    e2_mod: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    dT_over_T: np.ndarray,
    *,
    theta_min_arcmin: float = 0.5,
    theta_max_arcmin: float = 100.0,
    nbins: int = 15,
    r_ap_arcmin: np.ndarray | None = None,
    bin_slop: float = 0.5,
    num_threads: int = 4,
) -> dict[str, object]:
    """Compute Rowe statistics `rho_1..rho_5` and pure B-mode `<M_x^2(R)>` for star/PSF residuals.

    Strictly star/PSF diagnostic (never touches galaxy shear).
    Uses `treecorr.GGCorrelation` with `sep_units='arcmin'` for Rowe `rho_1..rho_5`, and
    fine-binned `GGCorrelation.calculateMapSq(m2_uform='Schneider')` for pure B-mode `<M_x^2(R)>`
    of `de` (`rho1_mx2`) and `e_p * dT/T` (`rho3_mx2`).
    """
    import treecorr

    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    p1 = np.asarray(e1_mod, dtype=np.float64)
    p2 = np.asarray(e2_mod, dtype=np.float64)
    q1 = np.asarray(de1, dtype=np.float64)
    q2 = np.asarray(de2, dtype=np.float64)
    w1 = p1 * np.asarray(dT_over_T, dtype=np.float64)
    w2 = p2 * np.asarray(dT_over_T, dtype=np.float64)

    cat_p = treecorr.Catalog(ra=ra, dec=dec, g1=p1, g2=p2, ra_units="deg", dec_units="deg")
    cat_q = treecorr.Catalog(ra=ra, dec=dec, g1=q1, g2=q2, ra_units="deg", dec_units="deg")
    cat_w = treecorr.Catalog(ra=ra, dec=dec, g1=w1, g2=w2, ra_units="deg", dec_units="deg")

    cfg = dict(
        min_sep=float(theta_min_arcmin),
        max_sep=float(theta_max_arcmin),
        nbins=int(nbins),
        sep_units="arcmin",
        bin_slop=float(bin_slop),
        num_threads=int(num_threads),
    )

    def _run(c1, c2=None):
        gg = treecorr.GGCorrelation(**cfg)
        if c2 is None:
            gg.process(c1)
        else:
            gg.process(c1, c2)
        return gg

    g1 = _run(cat_q)
    g2 = _run(cat_p, cat_q)
    g3 = _run(cat_w)
    g4 = _run(cat_q, cat_w)
    g5 = _run(cat_p, cat_w)

    out: dict[str, object] = {
        "theta_arcmin": [float(v) for v in g1.meanr],
        "rho1_xip": [float(v) for v in g1.xip],
        "rho1_xim": [float(v) for v in g1.xim],
        "rho1_err": [float(v) for v in np.sqrt(np.maximum(g1.varxip, 0.0))],
        "rho2_xip": [float(v) for v in g2.xip],
        "rho2_err": [float(v) for v in np.sqrt(np.maximum(g2.varxip, 0.0))],
        "rho3_xip": [float(v) for v in g3.xip],
        "rho3_err": [float(v) for v in np.sqrt(np.maximum(g3.varxip, 0.0))],
        "rho4_xip": [float(v) for v in g4.xip],
        "rho4_err": [float(v) for v in np.sqrt(np.maximum(g4.varxip, 0.0))],
        "rho5_xip": [float(v) for v in g5.xip],
        "rho5_err": [float(v) for v in np.sqrt(np.maximum(g5.varxip, 0.0))],
    }

    # Fine-binned pure B-mode aperture-mass <M_x^2(R)> for de and e_p * dT/T
    if r_ap_arcmin is None:
        r_ap = np.geomspace(1.0, 20.0, 12)
    else:
        r_ap = np.asarray(r_ap_arcmin, dtype=np.float64)

    fine_cfg = dict(
        min_sep=max(0.1, float(np.min(r_ap)) / 10.0),
        max_sep=float(np.max(r_ap)) * 2.5,
        bin_size=0.05,
        sep_units="arcmin",
        bin_slop=float(bin_slop),
        num_threads=int(num_threads),
    )
    gg_q_fine = treecorr.GGCorrelation(**fine_cfg)
    gg_q_fine.process(cat_q)
    _, _, mx2_q, _, var_q = gg_q_fine.calculateMapSq(R=r_ap, m2_uform="Schneider")

    gg_w_fine = treecorr.GGCorrelation(**fine_cfg)
    gg_w_fine.process(cat_w)
    _, _, mx2_w, _, var_w = gg_w_fine.calculateMapSq(R=r_ap, m2_uform="Schneider")

    out["r_ap_arcmin"] = [float(v) for v in r_ap]
    out["de_mx2"] = [float(v) for v in mx2_q]
    out["de_mx2_err"] = [float(v) for v in np.sqrt(np.maximum(var_q, 0.0))]
    out["ep_dT_mx2"] = [float(v) for v in mx2_w]
    out["ep_dT_mx2_err"] = [float(v) for v in np.sqrt(np.maximum(var_w, 0.0))]
    return out
