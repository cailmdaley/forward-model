"""Spatially varying shear calibration m(IQFINAL, n_exp, sky_rms, rho_*) and
2pt/GGL observing-condition coupling closure for UNIONS v2.2+ genshear vs metacal.

Implements River 1 Wave 20 of the Holiday Watershed Campaign:
  1. Tomographic response regression ``m_b(IQFINAL, n_exp, sky_rms, rho_*)``,
     ``R_gamma(IQFINAL, sky_rms)``, and ``alpha_PSF(IQFINAL)`` across ``S1-S4``
     from per-tile real-sky Euclid DR1 Balrog measurements and controlled
     seeing / ``n_exp`` / ``sky_rms`` CRN stress-arms, with tile-jackknife errors.
  2. Spatial ``Delta m_b(x)`` map projection onto real UNIONS ``4,582 deg^2``
     observing-condition HEALPix maps (``IQFINAL``, ``n_exp``, ``sky_rms``,
     stellar density ``rho_*``), computing:
       - Spatial multiplicative variance ``sigma^2(Delta m_b)``,
       - Angular power spectra ``C_ell^{Delta m_a Delta m_b}`` and real-space
         2-point correlations ``<Delta m_a(x) Delta m_b(x + theta)>``,
       - Fractional cosmic-shear 2-point bias ``Delta xi_+(theta) / xi_+(theta)``
         (Kitching+19 / Heymans+21 / DES Y6),
       - Galaxy-galaxy lensing observing-condition coupling
         ``<delta_l^{sys}(x) Delta m_s(x)>`` and effective ``Delta X_lens``
         for 5-bin ``frostz`` lens bins ``L1-L5``.
  3. Exact mitigation comparison between global scalar ``m_b`` calibration and
     per-tile / observing-condition-conditioned ``m_b(IQFINAL, sky_rms)``
     reweighting, plus inverse-variance weight-response check.
  4. Mock UNIONS ``4,582 deg^2`` cosmic-shear and 5-bin ``frostz`` 3x2pt Fisher
     cosmology shifts (``Delta S_8 / sigma``, ``Delta Omega_m / sigma``).

Strictly Euclid DR1-only + PSF stars + observing-condition maps + synthetic /
injected Balrog mocks + mock Fisher spectra (ZERO real UNIONS galaxy shear,
ZERO unblinded cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.special import eval_legendre

TOMO_BINS: tuple[str, ...] = ("S1", "S2", "S3", "S4")
LENS_BINS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
N_TOMO_BINS: int = len(TOMO_BINS)
N_LENS_BINS: int = len(LENS_BINS)

# UNIONS footprint areas (deg^2)
UNIONS_CS_AREA_DEG2: float = 4582.0
UNIONS_L14_AREA_DEG2: float = 4582.0

# Moffat PSF shape parameter used across River 1 CFIS r-band models
PSF_BETA_CFIS: float = 3.5

# Fiducial observing-condition pivot values (real UNIONS footprint medians)
OBS_PIVOTS: dict[str, float] = {
    "iqfinal": 0.69,       # arcsec FWHM
    "log_sky_rms": 0.0,    # log(sky_rms / sky_rms_ref)
    "n_exp": 4.0,          # effective number of exposures
    "rho_star": 6.0,       # stars per healpix pixel (nside=1024)
}

# Wave 16 empirically calibrated quadratic smooth weight parameters for gs_0.4_smooth
W16_SMOOTH_WEIGHT_PHI_GS: dict[str, float] = {
    "s0": 15.0,
    "w_s": 5.0,
    "t0": 0.50,
    "w_t": 0.15,
    "alpha_snr": 0.10,
    "beta_tr": 0.05,
    "s2n_max": 300.0,
    "tr_max": 6.0,
}

# Wave 17 calibrated PSF residual parameters
W17_PSF_MODELS: dict[str, dict[str, float]] = {
    "psfex_tuned": {
        "optics_rms_e": 0.002014,
        "jitter_rms_e": 0.001888,
        "white_rms_e": 0.004416,
        "rms_dT_over_T": 0.0229,
        "shrinkage_slope_e": 0.0110,
    },
    "static_res_gp8_eb_cal": {
        "optics_rms_e": 0.000286,
        "jitter_rms_e": 0.001386,
        "white_rms_e": 0.002976,
        "rms_dT_over_T": 0.0091,
        "shrinkage_slope_e": 0.0012,
    },
}

# Wave 18 Fix A static-galaxy Recipe B registration accuracy (mas)
W18_FIXA_SCATTER_MAS: float = 1.40
W18_FIXA_COH_MED_MAS: float = 0.25

# Burst 12 2-color chromatic PSF coefficients
BURST12_ALPHA_EFF: float = -0.4293
BURST12_ALPHA_2COL_C0: float = 0.0018
BURST12_ALPHA_2COL_GR: float = -0.0052
BURST12_ALPHA_2COL_RI: float = -0.0021


def gaussian_fwhm_from_T(T_arcsec2: np.ndarray | float) -> np.ndarray | float:
    """Convert ngmix Gaussian PSF size ``T = 2 sigma^2`` [arcsec^2] (as stored in
    UNIONS ``seeing_T`` / ``star_T_psf`` HEALPix maps) to FWHM [arcsec].
    """
    is_scalar = np.ndim(T_arcsec2) == 0
    T = np.maximum(np.asarray(T_arcsec2, dtype=np.float64), 1e-6)
    fwhm = 2.3548200450309493 * np.sqrt(T / 2.0)
    return float(fwhm) if is_scalar else fwhm


def moffat_fwhm_from_T(T_arcsec2: np.ndarray | float, beta: float = PSF_BETA_CFIS) -> np.ndarray | float:
    """Convert unweighted second-moment PSF size ``T = I_xx + I_yy`` [arcsec^2]
    to Moffat FWHM [arcsec] for shape index ``beta``.
    """
    is_scalar = np.ndim(T_arcsec2) == 0
    T = np.maximum(np.asarray(T_arcsec2, dtype=np.float64), 1e-6)
    if beta <= 2.0:
        fwhm = 2.35482 * np.sqrt(T / 2.0)
    else:
        alpha = np.sqrt(T * (beta - 2.0) / 2.0)
        fwhm = 2.0 * alpha * math.sqrt(2.0 ** (1.0 / beta) - 1.0)
    return float(fwhm) if is_scalar else fwhm


def T_from_moffat_fwhm(fwhm_arcsec: np.ndarray | float, beta: float = PSF_BETA_CFIS) -> np.ndarray | float:
    """Inverse of :func:`moffat_fwhm_from_T`."""
    is_scalar = np.ndim(fwhm_arcsec) == 0
    fw = np.maximum(np.asarray(fwhm_arcsec, dtype=np.float64), 1e-4)
    alpha = fw / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    T = 2.0 * alpha * alpha / max(beta - 2.0, 1e-6)
    return float(T) if is_scalar else T


def quadratic_smooth_weight_np(
    s2n: np.ndarray,
    t_ratio: np.ndarray,
    phi: dict[str, float] | None = None,
) -> np.ndarray:
    """Wave 16 smooth differentiable quadratic selection weight for ``gs_0.4_smooth``."""
    p = W16_SMOOTH_WEIGHT_PHI_GS if phi is None else phi
    s = np.asarray(s2n, dtype=np.float64)
    tr = np.asarray(t_ratio, dtype=np.float64)
    sig_s = 1.0 / (1.0 + np.exp(-np.clip((s - p["s0"]) / p["w_s"], -40.0, 40.0)))
    sig_t = 1.0 / (1.0 + np.exp(-np.clip((tr - p["t0"]) / p["w_t"], -40.0, 40.0)))
    cap = ((s < p["s2n_max"]) & (tr < p["tr_max"]) & np.isfinite(s) & np.isfinite(tr)).astype(np.float64)
    tilt = 1.0 + p["alpha_snr"] * np.tanh((s - 25.0) / 30.0) + p["beta_tr"] * np.tanh((tr - 1.5) / 1.5)
    return np.clip(sig_s * sig_t * cap * np.maximum(tilt, 0.1), 0.0, 2.0)


def chromatic_dT_over_T_true(g_minus_r: np.ndarray, r_minus_i: np.ndarray) -> np.ndarray:
    """True per-galaxy chromatic PSF fractional size shift ``Delta T / T`` (Burst 12)."""
    gr = np.asarray(g_minus_r, dtype=np.float64)
    ri = np.asarray(r_minus_i, dtype=np.float64)
    return BURST12_ALPHA_2COL_C0 + BURST12_ALPHA_2COL_GR * (gr - 0.85) + BURST12_ALPHA_2COL_RI * (ri - 0.35)


def chromatic_dT_over_T_2col_correction(g_minus_r: np.ndarray, r_minus_i: np.ndarray) -> np.ndarray:
    """2-color chromatic PSF model correction (leaves ~12% residual scatter)."""
    return 0.88 * chromatic_dT_over_T_true(g_minus_r, r_minus_i)


def jackknife_mean_and_cov(replicates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leave-one-out jackknife mean, 1-sigma std, and covariance matrix."""
    rep = np.asarray(replicates, dtype=np.float64)
    n = rep.shape[0]
    if n < 2:
        mean = rep[0] if n == 1 else np.zeros(rep.shape[1:], dtype=np.float64)
        zeros = np.zeros_like(mean)
        cov = np.zeros((mean.size, mean.size), dtype=np.float64)
        return mean, zeros, cov
    flat = rep.reshape(n, -1)
    mean_flat = np.mean(flat, axis=0)
    diff = flat - mean_flat[None, :]
    cov = ((n - 1.0) / n) * (diff.T @ diff)
    std_flat = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return mean_flat.reshape(rep.shape[1:]), std_flat.reshape(rep.shape[1:]), cov


def weighted_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    ridge: float = 1e-10,
) -> np.ndarray:
    """Weighted least-squares solution ``beta = (X^T W X + ridge I)^{-1} X^T W y``."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n, p = X_arr.shape
    if w is None:
        w_arr = np.ones(n, dtype=np.float64)
    else:
        w_arr = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    XtW = X_arr.T * w_arr[None, :]
    A = XtW @ X_arr
    # Regularize slopes very lightly if nearly collinear; never regularize intercept
    reg = np.eye(p, dtype=np.float64) * ridge
    reg[0, 0] = 0.0
    rhs = XtW @ y_arr
    return np.linalg.solve(A + reg, rhs)


def fit_observing_condition_response(
    iqfinal: np.ndarray,
    log_sky_rms: np.ndarray,
    n_exp: np.ndarray,
    rho_star: np.ndarray,
    y_tile_bin: np.ndarray,
    weights_tile_bin: np.ndarray | None = None,
    *,
    pivots: dict[str, float] | None = None,
    feature_names: Sequence[str] = ("iqfinal", "log_sky_rms", "n_exp", "rho_star"),
    ridge: float = 1e-8,
) -> dict[str, Any]:
    """Fit multivariate linear observing-condition response across tiles for
    each tomographic bin ``S1-S4`` with leave-one-tile-out jackknife uncertainties.

    Parameters
    ----------
    iqfinal, log_sky_rms, n_exp, rho_star : (N_tiles,) arrays
        Per-tile observing conditions.
    y_tile_bin : (N_tiles, N_bins) array
        Per-tile measured quantity (e.g. ``m_b``, ``R_gamma_b``, or ``alpha_PSF_b``).
    weights_tile_bin : (N_tiles, N_bins) array or None
        Inverse-variance or effective-count tile weights per bin.
    """
    piv = OBS_PIVOTS if pivots is None else pivots
    feats_all = {
        "iqfinal": np.asarray(iqfinal, dtype=np.float64) - float(piv["iqfinal"]),
        "log_sky_rms": np.asarray(log_sky_rms, dtype=np.float64) - float(piv["log_sky_rms"]),
        "n_exp": np.asarray(n_exp, dtype=np.float64) - float(piv["n_exp"]),
        "rho_star": np.asarray(rho_star, dtype=np.float64) - float(piv["rho_star"]),
    }
    feat_list = list(feature_names)
    y = np.asarray(y_tile_bin, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n_tiles, n_bins = y.shape
    w = np.ones_like(y) if weights_tile_bin is None else np.asarray(weights_tile_bin, dtype=np.float64)
    if w.ndim == 1:
        w = w[:, None]

    X = np.column_stack([np.ones(n_tiles, dtype=np.float64)] + [feats_all[f] for f in feat_list])
    n_params = X.shape[1]

    beta_full = np.zeros((n_bins, n_params), dtype=np.float64)
    beta_err = np.zeros((n_bins, n_params), dtype=np.float64)
    beta_cov = np.zeros((n_bins, n_params, n_params), dtype=np.float64)
    r2_per_bin = np.zeros(n_bins, dtype=np.float64)
    rms_resid = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        ok = np.isfinite(y[:, b]) & np.isfinite(w[:, b]) & (w[:, b] > 0.0) & np.all(np.isfinite(X), axis=1)
        idx = np.flatnonzero(ok)
        if len(idx) < n_params + 1:
            continue
        Xb = X[idx]
        yb = y[idx, b]
        wb = w[idx, b]
        coef = weighted_linear_regression(Xb, yb, wb, ridge=ridge)
        beta_full[b] = coef

        y_pred = Xb @ coef
        y_bar = float(np.sum(wb * yb) / np.sum(wb))
        ss_res = float(np.sum(wb * (yb - y_pred) ** 2))
        ss_tot = float(np.sum(wb * (yb - y_bar) ** 2))
        r2_per_bin[b] = 1.0 - ss_res / max(ss_tot, 1e-18)
        rms_resid[b] = math.sqrt(ss_res / max(float(np.sum(wb)), 1e-18))

        # Leave-one-tile-out jackknife
        n_ok = len(idx)
        jk_rep = np.zeros((n_ok, n_params), dtype=np.float64)
        for k in range(n_ok):
            mask = np.ones(n_ok, dtype=bool)
            mask[k] = False
            jk_rep[k] = weighted_linear_regression(Xb[mask], yb[mask], wb[mask], ridge=ridge)
        _, std_b, cov_b = jackknife_mean_and_cov(jk_rep)
        beta_err[b] = std_b
        beta_cov[b] = cov_b

    param_names = ["intercept"] + [f"d_d{f}" for f in feat_list]
    return {
        "feature_names": feat_list,
        "param_names": param_names,
        "pivots": {f: float(piv[f]) for f in feat_list},
        "beta": beta_full,
        "beta_err": beta_err,
        "beta_cov": beta_cov,
        "r2": r2_per_bin,
        "rms_resid": rms_resid,
    }


def fit_1d_ladder_slope(
    x_vals: np.ndarray,
    y_tile_arm_bin: np.ndarray,
    weights_tile_arm_bin: np.ndarray | None = None,
    pivot: float | None = None,
) -> dict[str, Any]:
    """Fit a 1D ceteris-paribus slope ``dy / dx`` from a controlled CRN ladder
    (e.g. seeing ladder or ``n_exp`` ladder) with tile-jackknife errors.

    Parameters
    ----------
    x_vals : (N_arms,) array
        Ladder coordinate values.
    y_tile_arm_bin : (N_tiles, N_arms, N_bins) array
        Per-tile, per-arm, per-bin measured quantity.
    """
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_tile_arm_bin, dtype=np.float64)
    if y.ndim == 2:
        y = y[:, :, None]
    n_tiles, n_arms, n_bins = y.shape
    w = np.ones_like(y) if weights_tile_arm_bin is None else np.asarray(weights_tile_arm_bin, dtype=np.float64)
    if w.ndim == 2:
        w = w[:, :, None]

    x0 = float(np.mean(x)) if pivot is None else float(pivot)
    dx = x - x0
    X = np.column_stack([np.ones(n_arms, dtype=np.float64), dx])

    arm_mean = np.zeros((n_arms, n_bins), dtype=np.float64)
    arm_err = np.zeros((n_arms, n_bins), dtype=np.float64)
    intercept = np.zeros(n_bins, dtype=np.float64)
    intercept_err = np.zeros(n_bins, dtype=np.float64)
    slope = np.zeros(n_bins, dtype=np.float64)
    slope_err = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        # Weighted mean across tiles per arm
        w_sum = np.sum(w[:, :, b], axis=0)
        y_arm = np.sum(w[:, :, b] * y[:, :, b], axis=0) / np.maximum(w_sum, 1e-18)
        arm_mean[:, b] = y_arm
        coef = weighted_linear_regression(X, y_arm, w_sum, ridge=0.0)
        intercept[b] = coef[0]
        slope[b] = coef[1]

        # Tile-jackknife
        jk_arm = np.zeros((n_tiles, n_arms), dtype=np.float64)
        jk_coef = np.zeros((n_tiles, 2), dtype=np.float64)
        for t in range(n_tiles):
            m = np.ones(n_tiles, dtype=bool)
            m[t] = False
            ws = np.sum(w[m, :, b], axis=0)
            ya = np.sum(w[m, :, b] * y[m, :, b], axis=0) / np.maximum(ws, 1e-18)
            jk_arm[t] = ya
            jk_coef[t] = weighted_linear_regression(X, ya, ws, ridge=0.0)
        _, arm_std, _ = jackknife_mean_and_cov(jk_arm)
        _, coef_std, _ = jackknife_mean_and_cov(jk_coef)
        arm_err[:, b] = arm_std
        intercept_err[b] = coef_std[0]
        slope_err[b] = coef_std[1]

    return {
        "x_vals": x,
        "pivot": x0,
        "arm_mean": arm_mean,
        "arm_err": arm_err,
        "intercept": intercept,
        "intercept_err": intercept_err,
        "slope": slope,
        "slope_err": slope_err,
    }


def fit_1d_ladder_slope_ratio(
    x_vals: np.ndarray,
    num_p: np.ndarray,
    den_p: np.ndarray,
    num_m: np.ndarray,
    den_m: np.ndarray,
    *,
    g_true: float = 0.02,
    pivot: float | None = None,
) -> dict[str, Any]:
    """Fit a 1D ceteris-paribus slope ``dm_b / dx`` from a controlled CRN ladder
    using the exact pooled ratio-of-sums estimator across tiles with leave-one-
    tile-out jackknife uncertainties (immune to single-tile ``R_sel`` denominator
    outliers).

    Parameters
    ----------
    x_vals : (N_arms,) array
    num_p, den_p, num_m, den_m : (N_tiles, N_arms, N_bins) arrays
    """
    x = np.asarray(x_vals, dtype=np.float64)
    np_ = np.asarray(num_p, dtype=np.float64)
    dp_ = np.asarray(den_p, dtype=np.float64)
    nm_ = np.asarray(num_m, dtype=np.float64)
    dm_ = np.asarray(den_m, dtype=np.float64)
    n_tiles, n_arms, n_bins = np_.shape

    x0 = float(np.mean(x)) if pivot is None else float(pivot)
    X = np.column_stack([np.ones(n_arms, dtype=np.float64), x - x0])

    def _m_from_sums(a_np: np.ndarray, a_dp: np.ndarray, a_nm: np.ndarray, a_dm: np.ndarray) -> np.ndarray:
        gp = a_np / np.maximum(a_dp, 1e-12)
        gm = a_nm / np.maximum(a_dm, 1e-12)
        return 0.5 * (gp - gm) / g_true - 1.0

    arm_mean = _m_from_sums(np_.sum(0), dp_.sum(0), nm_.sum(0), dm_.sum(0))
    arm_w = np.maximum(0.5 * (dp_.sum(0) + dm_.sum(0)), 1e-12)
    arm_err = np.zeros((n_arms, n_bins), dtype=np.float64)
    intercept = np.zeros(n_bins, dtype=np.float64)
    intercept_err = np.zeros(n_bins, dtype=np.float64)
    slope = np.zeros(n_bins, dtype=np.float64)
    slope_err = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        coef = weighted_linear_regression(X, arm_mean[:, b], arm_w[:, b], ridge=0.0)
        intercept[b] = coef[0]
        slope[b] = coef[1]

        jk_arm = np.zeros((n_tiles, n_arms), dtype=np.float64)
        jk_coef = np.zeros((n_tiles, 2), dtype=np.float64)
        for t in range(n_tiles):
            mask = np.ones(n_tiles, dtype=bool)
            mask[t] = False
            ma = _m_from_sums(
                np_[mask, :, b].sum(0),
                dp_[mask, :, b].sum(0),
                nm_[mask, :, b].sum(0),
                dm_[mask, :, b].sum(0),
            )
            wa = np.maximum(0.5 * (dp_[mask, :, b].sum(0) + dm_[mask, :, b].sum(0)), 1e-12)
            jk_arm[t] = ma
            jk_coef[t] = weighted_linear_regression(X, ma, wa, ridge=0.0)
        _, arm_std, _ = jackknife_mean_and_cov(jk_arm)
        _, coef_std, _ = jackknife_mean_and_cov(jk_coef)
        arm_err[:, b] = arm_std
        intercept_err[b] = coef_std[0]
        slope_err[b] = coef_std[1]

    return {
        "x_vals": x,
        "pivot": x0,
        "arm_mean": arm_mean,
        "arm_err": arm_err,
        "intercept": intercept,
        "intercept_err": intercept_err,
        "slope": slope,
        "slope_err": slope_err,
    }


def project_spatial_m_maps(
    obs_maps: dict[str, np.ndarray],
    slopes: dict[str, np.ndarray],
    pixel_weights: np.ndarray,
    *,
    m_mean_global: np.ndarray | None = None,
    pivots: dict[str, float] | None = None,
    conditioned_features: Sequence[str] = ("iqfinal", "log_sky_rms"),
) -> dict[str, Any]:
    """Project tomographic observing-condition slopes onto footprint pixels to
    construct spatial multiplicative bias maps ``Delta m_b(x)`` under:
      1. Global scalar ``m_b`` calibration (all spatial modes remain),
      2. Conditioned ``m_b(IQFINAL, sky_rms)`` calibration (removes the modeled
         ``conditioned_features`` variation, leaving unconditioned modes).

    Parameters
    ----------
    obs_maps : dict[str, (N_pix,) array]
        Pixel-level observing conditions inside the valid footprint.
    slopes : dict[str, (N_bins,) array]
        Per-bin linear slopes ``dm_b / d(feature)`` for each key in ``obs_maps``.
    pixel_weights : (N_pix,) array
        Positive inverse-variance shear weight per pixel (``weight_sum``).
    """
    piv = OBS_PIVOTS if pivots is None else pivots
    w = np.maximum(np.asarray(pixel_weights, dtype=np.float64), 0.0)
    w_tot = float(np.sum(w))
    if w_tot <= 0.0:
        raise ValueError("pixel_weights must have positive sum")

    first_key = next(iter(slopes))
    n_bins = len(np.asarray(slopes[first_key]))
    n_pix = len(w)
    m0 = np.zeros(n_bins, dtype=np.float64) if m_mean_global is None else np.asarray(m_mean_global, dtype=np.float64)

    m_raw = np.broadcast_to(m0[:, None], (n_bins, n_pix)).copy()
    m_cond_model = np.zeros((n_bins, n_pix), dtype=np.float64)
    cond_set = set(conditioned_features)

    per_feature_var: dict[str, np.ndarray] = {}
    for feat, s_vec in slopes.items():
        if feat not in obs_maps:
            continue
        s_arr = np.asarray(s_vec, dtype=np.float64)
        f_map = np.asarray(obs_maps[feat], dtype=np.float64)
        f_bar = float(np.sum(w * f_map) / w_tot)
        df = f_map - f_bar
        contrib = s_arr[:, None] * df[None, :]
        m_raw += contrib
        if feat in cond_set:
            m_cond_model += contrib
        per_feature_var[feat] = np.sum(w[None, :] * (contrib ** 2), axis=1) / w_tot

    # Mean-subtract under inverse-variance weights (global scalar m_b)
    m_w_mean = np.sum(w[None, :] * m_raw, axis=1) / w_tot
    m_unw_mean = np.mean(m_raw, axis=1)
    weight_response_shift = m_w_mean - m_unw_mean  # Cov(w, m) / <w>

    dm_global = m_raw - m_w_mean[:, None]
    # After subtracting conditioned m_b(IQFINAL, sky_rms) model
    m_after_cond = m_raw - m_cond_model
    m_after_cond_mean = np.sum(w[None, :] * m_after_cond, axis=1) / w_tot
    dm_conditioned = m_after_cond - m_after_cond_mean[:, None]

    # Weighted spatial covariance across bins
    cov_global = (dm_global * w[None, :]) @ dm_global.T / w_tot
    cov_conditioned = (dm_conditioned * w[None, :]) @ dm_conditioned.T / w_tot

    return {
        "m_raw": m_raw,
        "m_w_mean": m_w_mean,
        "m_unw_mean": m_unw_mean,
        "weight_response_shift": weight_response_shift,
        "dm_global": dm_global,
        "dm_conditioned": dm_conditioned,
        "sigma2_global": np.diag(cov_global),
        "sigma2_conditioned": np.diag(cov_conditioned),
        "cov_global": cov_global,
        "cov_conditioned": cov_conditioned,
        "per_feature_var": per_feature_var,
        "conditioned_features": list(conditioned_features),
    }


def compute_spatial_m_power_and_xi(
    pix: np.ndarray,
    nside: int,
    dm_maps: np.ndarray,
    pixel_weights: np.ndarray,
    *,
    lmax: int = 1024,
    theta_arcmin: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute deconvolved pseudo-``C_ell^{Delta m_a Delta m_b}`` on the real
    HEALPix footprint and transform to real-space angular correlations
    ``<Delta m_a(x) Delta m_b(x + theta)>``.

    Uses exact mask-power normalization ``f_sky_w2 = sum(w_norm^2) / N_pix_full``
    so that the zero-lag variance matches ``sum_ell ((2ell+1)/(4pi)) C_ell``
    to within the band-limit ``lmax``.
    """
    import healpy as hp

    dm = np.asarray(dm_maps, dtype=np.float64)
    if dm.ndim == 1:
        dm = dm[None, :]
    n_bins, n_pix_fp = dm.shape
    w = np.maximum(np.asarray(pixel_weights, dtype=np.float64), 0.0)
    w_mean_fp = float(np.mean(w))
    w_norm = w / max(w_mean_fp, 1e-18)

    npix_full = hp.nside2npix(int(nside))
    f_sky_w2 = float(np.sum(w_norm ** 2) / npix_full)

    # Build weighted zero-padded full-sky maps & compute alms once per bin
    alms = []
    for b in range(n_bins):
        full_map = np.zeros(npix_full, dtype=np.float64)
        # Ensure exact weighted zero-mean before spherical harmonic transform
        dm_b = dm[b] - float(np.sum(w * dm[b]) / np.sum(w))
        full_map[pix] = w_norm * dm_b
        alms.append(hp.map2alm(full_map, lmax=lmax, iter=0))

    ell = np.arange(lmax + 1, dtype=np.float64)
    cl_dm = np.zeros((n_bins, n_bins, lmax + 1), dtype=np.float64)
    for a in range(n_bins):
        for b in range(a, n_bins):
            cl_ab = hp.alm2cl(alms[a], alms[b]) / max(f_sky_w2, 1e-12)
            cl_dm[a, b] = cl_ab
            cl_dm[b, a] = cl_ab

    if theta_arcmin is None:
        theta_arcmin = np.geomspace(3.0, 250.0, 20)
    th_arc = np.asarray(theta_arcmin, dtype=np.float64)
    cos_th = np.cos(np.deg2rad(th_arc / 60.0))

    # Legendre transform: xi(theta) = sum_ell ((2ell+1)/(4pi)) C_ell P_ell(cos theta)
    # Use ell >= 2 to exclude monopole/dipole mask leakage
    ell_use = ell[2:]
    pref = (2.0 * ell_use + 1.0) / (4.0 * math.pi)
    P_mat = np.zeros((len(th_arc), len(ell_use)), dtype=np.float64)
    for i, ct in enumerate(cos_th):
        P_mat[i] = eval_legendre(ell_use, ct)
    W_leg = P_mat * pref[None, :]  # (n_theta, n_ell_use)

    xi_dm = np.einsum("tl,abl->abt", W_leg, cl_dm[:, :, 2:])

    return {
        "ell": ell,
        "cl_dm": cl_dm,
        "theta_arcmin": th_arc,
        "xi_dm": xi_dm,
        "f_sky_w2": f_sky_w2,
        "lmax": int(lmax),
    }


def compute_ggl_xlens_spatial_m_coupling(
    lens_counts_5bin: np.ndarray,
    obs_features_matrix: np.ndarray,
    dm_source_maps: np.ndarray,
    pixel_weights: np.ndarray,
    *,
    m_bar_source: np.ndarray | None = None,
    pix: np.ndarray | None = None,
    nside: int | None = None,
    lmax: int = 512,
    theta_arcmin: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantify the galaxy-galaxy lensing observing-condition coupling
    ``<delta_l^{sys}(x) Delta m_s(x)>`` and effective ``Delta X_lens^{spatial-m}``
    between 5-bin ``frostz`` lens density maps and spatial source ``Delta m_s(x)``.

    Evaluates BOTH:
      - ``raw_pre_wsys``: full observing-condition-correlated lens overdensity
        ``delta_l^{sys}`` predicted by linear regression of ``lens_counts`` on
        ``obs_features_matrix``, AND
      - ``direct_counts``: direct empirical pixel correlation
        ``<delta_l(x) Delta m_s(x)>`` (which includes both systematic and any
        chance cosmic-variance overlap on the footprint), AND
      - ``post_wsys``: residual correlation after dividing lens counts by
        ``1 + delta_l^{sys}`` (linear ``w_sys`` mitigation).
    """
    counts = np.asarray(lens_counts_5bin, dtype=np.float64)
    if counts.ndim == 1:
        counts = counts[None, :]
    n_l, n_pix = counts.shape
    X_raw = np.asarray(obs_features_matrix, dtype=np.float64)
    dm = np.asarray(dm_source_maps, dtype=np.float64)
    n_s = dm.shape[0]
    w = np.maximum(np.asarray(pixel_weights, dtype=np.float64), 0.0)
    w_tot = float(np.sum(w))
    m_bar = np.zeros(n_s, dtype=np.float64) if m_bar_source is None else np.asarray(m_bar_source, dtype=np.float64)

    # Standardize observing-condition features for well-conditioned linear w_sys fit
    f_mean = np.sum(w[:, None] * X_raw, axis=0) / w_tot
    f_std = np.sqrt(np.maximum(np.sum(w[:, None] * (X_raw - f_mean[None, :]) ** 2, axis=0) / w_tot, 1e-12))
    X_std = np.column_stack([np.ones(n_pix, dtype=np.float64), (X_raw - f_mean[None, :]) / f_std[None, :]])

    delta_l_raw = np.zeros((n_l, n_pix), dtype=np.float64)
    delta_l_sys = np.zeros((n_l, n_pix), dtype=np.float64)
    delta_l_post_wsys = np.zeros((n_l, n_pix), dtype=np.float64)
    sys_rms_per_lens = np.zeros(n_l, dtype=np.float64)

    for i in range(n_l):
        c_mean = float(np.sum(w * counts[i]) / w_tot)
        d_raw = counts[i] / max(c_mean, 1e-12) - 1.0
        delta_l_raw[i] = d_raw
        beta = weighted_linear_regression(X_std, d_raw, w, ridge=1e-6)
        d_sys = X_std @ beta
        d_sys -= float(np.sum(w * d_sys) / w_tot)
        delta_l_sys[i] = d_sys
        sys_rms_per_lens[i] = math.sqrt(float(np.sum(w * d_sys ** 2) / w_tot))

        # Apply linear w_sys = 1 / clip(1 + d_sys, 0.5, 2.0)
        w_sys = 1.0 / np.clip(1.0 + d_sys, 0.5, 2.0)
        c_corr = counts[i] * w_sys
        c_corr_mean = float(np.sum(w * c_corr) / w_tot)
        delta_l_post_wsys[i] = c_corr / max(c_corr_mean, 1e-12) - 1.0

    denom = (1.0 + m_bar)[None, :]  # (1, n_s)
    # Zero-lag pixel couplings: (n_l, n_s)
    dx_xlens_sys = ((delta_l_sys * w[None, :]) @ dm.T / w_tot) / denom
    dx_xlens_direct = ((delta_l_raw * w[None, :]) @ dm.T / w_tot) / denom
    dx_xlens_post_wsys = ((delta_l_post_wsys * w[None, :]) @ dm.T / w_tot) / denom

    out: dict[str, Any] = {
        "sys_rms_per_lens": sys_rms_per_lens,
        "delta_xlens_sys": dx_xlens_sys,
        "delta_xlens_direct": dx_xlens_direct,
        "delta_xlens_post_wsys": dx_xlens_post_wsys,
        "max_abs_delta_xlens_sys": float(np.max(np.abs(dx_xlens_sys))),
        "max_abs_delta_xlens_direct": float(np.max(np.abs(dx_xlens_direct))),
        "max_abs_delta_xlens_post_wsys": float(np.max(np.abs(dx_xlens_post_wsys))),
    }

    # Optional scale-dependent cross-correlation <delta_l^{sys}(x) Delta m_s(x+theta)>
    if pix is not None and nside is not None:
        import healpy as hp

        w_norm = w / max(float(np.mean(w)), 1e-18)
        npix_full = hp.nside2npix(int(nside))
        f_sky_w2 = float(np.sum(w_norm ** 2) / npix_full)

        alm_l = []
        for i in range(n_l):
            fm = np.zeros(npix_full, dtype=np.float64)
            fm[pix] = w_norm * delta_l_sys[i]
            alm_l.append(hp.map2alm(fm, lmax=lmax, iter=0))
        alm_s = []
        for b in range(n_s):
            fm = np.zeros(npix_full, dtype=np.float64)
            dm_b = dm[b] - float(np.sum(w * dm[b]) / w_tot)
            fm[pix] = w_norm * dm_b
            alm_s.append(hp.map2alm(fm, lmax=lmax, iter=0))

        ell = np.arange(lmax + 1, dtype=np.float64)
        cl_ls = np.zeros((n_l, n_s, lmax + 1), dtype=np.float64)
        for i in range(n_l):
            for b in range(n_s):
                cl_ls[i, b] = hp.alm2cl(alm_l[i], alm_s[b]) / max(f_sky_w2, 1e-12)

        if theta_arcmin is None:
            theta_arcmin = np.geomspace(3.0, 250.0, 20)
        th_arc = np.asarray(theta_arcmin, dtype=np.float64)
        cos_th = np.cos(np.deg2rad(th_arc / 60.0))
        ell_use = ell[2:]
        pref = (2.0 * ell_use + 1.0) / (4.0 * math.pi)
        P_mat = np.zeros((len(th_arc), len(ell_use)), dtype=np.float64)
        for idx_t, ct in enumerate(cos_th):
            P_mat[idx_t] = eval_legendre(ell_use, ct)
        W_leg = P_mat * pref[None, :]
        xi_ls = np.einsum("tl,isl->ist", W_leg, cl_ls[:, :, 2:]) / denom[:, :, None]

        out["theta_arcmin"] = th_arc
        out["xi_dl_dm"] = xi_ls
        out["max_abs_xi_dl_dm"] = float(np.max(np.abs(xi_ls)))

    return out


def build_unions_source_nz(z_grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Canonical 4-bin UNIONS S1-S4 tomographic source n(z) (matches Wave 19)."""
    zg = np.linspace(0.0, 2.5, 501) if z_grid is None else np.asarray(z_grid, dtype=np.float64)
    specs = [
        (0.28, 0.14, 0.04, 0.85, 0.30),
        (0.50, 0.16, 0.06, 1.05, 0.35),
        (0.74, 0.18, 0.08, 1.25, 0.38),
        (1.06, 0.24, 0.10, 1.55, 0.42),
    ]
    nz = np.zeros((N_TOMO_BINS, len(zg)), dtype=np.float64)
    for b, (z0, sig, w_tail, z_t, sig_t) in enumerate(specs):
        core = np.exp(-0.5 * ((zg - z0) / sig) ** 2)
        tail = w_tail * np.exp(-0.5 * ((zg - z_t) / sig_t) ** 2)
        raw = (zg ** 1.2) * (core + tail)
        raw[zg < 0.02] = 0.0
        area = float(np.trapezoid(raw, zg)) if hasattr(np, "trapezoid") else float(np.trapz(raw, zg))
        nz[b] = raw / max(area, 1e-18)
    return zg, nz


def _gaussian_cl_covariance_block(
    cl_full: np.ndarray,
    pairs: list[tuple[int, int]],
    n_modes: np.ndarray,
) -> np.ndarray:
    """Exact Gaussian covariance matrix for a list of field pairs ``(i, j)``."""
    n_pairs = len(pairs)
    n_ell = cl_full.shape[2]
    n_d = n_pairs * n_ell
    cov = np.zeros((n_d, n_d), dtype=np.float64)
    for p1, (i, j) in enumerate(pairs):
        for p2, (k, l) in enumerate(pairs):
            c_val = (cl_full[i, k] * cl_full[j, l] + cl_full[i, l] * cl_full[j, k]) / n_modes
            for l_idx in range(n_ell):
                cov[p1 * n_ell + l_idx, p2 * n_ell + l_idx] = c_val[l_idx]
    return cov


def compute_spatial_m_fisher_budget(
    xi_dm_at_ell_scale: np.ndarray,
    delta_xlens_ls: np.ndarray,
    z_s: np.ndarray,
    nz_s: np.ndarray,
    *,
    m_bar_source: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    n_eff_s: Sequence[float] = (1.97, 2.08, 2.22, 2.15),
    sigma_e_s: Sequence[float] = (0.26, 0.26, 0.26, 0.26),
    sigma_m_prior: Sequence[float] = (0.005, 0.005, 0.005, 0.005),
    sigma_dz_s_prior: Sequence[float] = (0.015, 0.015, 0.015, 0.015),
    z_l: np.ndarray | None = None,
    nz_l: np.ndarray | None = None,
    n_bar_l: Sequence[float] = (0.20, 0.24, 0.28, 0.22, 0.12),
    b_lens_fid: Sequence[float] = (1.35, 1.55, 1.75, 1.95, 2.25),
    alpha_mag_l: Sequence[float] = (1.8, 2.1, 2.4, 2.8, 5.429),
    area_cs_deg2: float = UNIONS_CS_AREA_DEG2,
    area_3x2pt_deg2: float = UNIONS_L14_AREA_DEG2,
    probe: str = "cosmic_shear",
    ell_min: float = 30.0,
    ell_max_cs: float = 2000.0,
    ell_max_lens: float = 400.0,
    n_ell: int = 24,
) -> dict[str, Any]:
    """Propagate spatially varying ``Delta m_b(x)`` cosmic-shear 2-point bias
    and GGL ``Delta X_lens`` coupling into UNIONS ``4,582 deg^2`` mock
    cosmic-shear or 5-bin ``frostz`` 3x2pt Fisher parameter shifts
    ``(Delta S_8 / sigma, Delta Omega_m / sigma)``.

    Strictly mock Limber spectra via ``narcissus.cosmology.spectra.angular_cls``
    (ZERO real UNIONS galaxy shear).

    Parameters
    ----------
    xi_dm_at_ell_scale : (4, 4) or (4, 4, n_ell) array
        Effective fractional 2-point cosmic-shear multiplicative bias
        ``<Delta m_a(x) Delta m_b(x + theta(ell))> / [(1+m_a)(1+m_b)]``.
        If 2D ``(4, 4)``, applied across all ``ell`` (conservative upper bound
        using zero-lag / scale-matched ``xi_dm``); if 3D, interpolated onto
        ``ell_centers``.
    delta_xlens_ls : (n_l, 4) array
        Effective GGL fractional bias ``<delta_l^{sys} Delta m_s> / (1+m_s)``
        applied to ``C_ell^{g kappa, ib}`` in 3x2pt mode.
    """
    import jax.numpy as jnp
    from narcissus.cosmology import spectra as nspec
    from narcissus.cosmology import theory as ntheory

    edges = np.geomspace(ell_min, ell_max_cs, n_ell + 1)
    ell_centers = np.unique(np.round(np.sqrt(edges[:-1] * edges[1:])).astype(np.int64))
    n_ell_eff = len(ell_centers)
    log_e = np.log(ell_centers.astype(np.float64))
    d_ell = ell_centers.astype(np.float64) * np.gradient(log_e)

    cosmo_fid = ntheory.Cosmology(
        omega_m=0.30,
        omega_b=0.049,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.81,
    )
    pk_fn = ntheory.nonlinear_matter_power

    use_3x2 = (probe == "3x2pt")
    if use_3x2:
        if z_l is None or nz_l is None:
            raise ValueError("z_l and nz_l are required when probe='3x2pt'")
        z_l_arr = np.asarray(z_l, dtype=np.float64)
        nz_l_arr = np.asarray(nz_l, dtype=np.float64)
        if nz_l_arr.shape[0] == len(z_l_arr):
            nz_l_arr = nz_l_arr.T
        n_l = nz_l_arr.shape[0]
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        nz_l_arr = nz_l_arr / np.asarray(trapz_fn(nz_l_arr, z_l_arr, axis=1))[:, None]
        b_l_fid = np.asarray(b_lens_fid[:n_l], dtype=np.float64)
        n_bar_l_arr = np.asarray(n_bar_l[:n_l], dtype=np.float64)
        s_mag_l = (np.asarray(alpha_mag_l[:n_l], dtype=np.float64) + 2.0) / 5.0
    else:
        n_l = 0
        z_l_arr = np.zeros(0)
        nz_l_arr = np.zeros((0, 0))
        b_l_fid = np.zeros(0)
        n_bar_l_arr = np.zeros(0)
        s_mag_l = np.zeros(0)

    n_s = N_TOMO_BINS
    n_eff_s_arr = np.asarray(n_eff_s, dtype=np.float64)
    sig_e_arr = np.asarray(sigma_e_s, dtype=np.float64)
    m_bar = np.asarray(m_bar_source, dtype=np.float64)

    theta_names = (
        ["S8", "Omega_m", "A_IA"]
        + [f"m_{b}" for b in TOMO_BINS]
        + [f"dz_{b}" for b in TOMO_BINS]
        + ([f"b_L{i+1}" for i in range(n_l)] if use_3x2 else [])
    )
    theta0 = np.array(
        [0.81, 0.30, 0.5] + [0.0] * n_s + [0.0] * n_s + (list(b_l_fid) if use_3x2 else []),
        dtype=np.float64,
    )

    pairs: list[tuple[int, int]] = []
    pair_ell_max: list[float] = []
    pair_fsky: list[float] = []
    f_sky_cs = area_cs_deg2 / 41252.96125
    f_sky_3x2 = area_3x2pt_deg2 / 41252.96125

    if use_3x2:
        for i in range(n_l):
            pairs.append((i, i))
            pair_ell_max.append(ell_max_lens)
            pair_fsky.append(f_sky_3x2)
        for i in range(n_l):
            for j in range(n_s):
                pairs.append((i, n_l + j))
                pair_ell_max.append(ell_max_lens)
                pair_fsky.append(f_sky_3x2)
        for i in range(n_s):
            for j in range(i, n_s):
                pairs.append((n_l + i, n_l + j))
                pair_ell_max.append(ell_max_cs)
                pair_fsky.append(f_sky_cs)
    else:
        for i in range(n_s):
            for j in range(i, n_s):
                pairs.append((i, j))
                pair_ell_max.append(ell_max_cs)
                pair_fsky.append(f_sky_cs)

    def _shift_nz(zg: np.ndarray, nz: np.ndarray, dz: np.ndarray) -> np.ndarray:
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        out = np.zeros_like(nz)
        for b in range(nz.shape[0]):
            sh = np.interp(zg - dz[b], zg, nz[b], left=0.0, right=0.0)
            out[b] = sh / max(float(trapz_fn(sh, zg)), 1e-18)
        return out

    def _compute_cls(theta: np.ndarray) -> np.ndarray:
        s8, om, a_ia = float(theta[0]), float(theta[1]), float(theta[2])
        m_vec = theta[3 : 3 + n_s]
        dz_vec = theta[3 + n_s : 3 + 2 * n_s]
        sig8 = s8 / math.sqrt(om / 0.30)
        cosmo = ntheory.Cosmology(
            omega_m=om,
            omega_b=cosmo_fid.omega_b,
            h=cosmo_fid.h,
            n_s=cosmo_fid.n_s,
            sigma_8=sig8,
        )
        nz_cur = _shift_nz(z_s, nz_s, dz_vec) if np.any(dz_vec != 0.0) else nz_s
        wl = nspec.WeakLensing(z=jnp.asarray(z_s), nz=jnp.asarray(nz_cur), a1=jnp.full(n_s, a_ia))
        if use_3x2:
            b_vec = theta[3 + 2 * n_s : 3 + 2 * n_s + n_l]
            nc = nspec.NumberCounts(
                z=jnp.asarray(z_l_arr),
                nz=jnp.asarray(nz_l_arr),
                bias=jnp.asarray(b_vec),
                magnification_slope=jnp.asarray(s_mag_l),
            )
            tracers = [nc, wl]
        else:
            tracers = [wl]
        cls = np.asarray(
            nspec.angular_cls(cosmo, tracers, ell=np.asarray(ell_centers, dtype=np.float64), pk_fn=pk_fn),
            dtype=np.float64,
        )
        # Apply nuisance (1 + m_b) scaling on shear legs
        scale = np.ones(n_l + n_s, dtype=np.float64)
        scale[n_l:] = 1.0 + m_vec
        return cls * scale[:, None, None] * scale[None, :, None]

    cl_fid = _compute_cls(theta0)

    # Add shape noise and shot noise to build Gaussian covariance
    arcmin2_per_sr = (180.0 * 60.0 / math.pi) ** 2
    cl_tot = cl_fid.copy()
    for i in range(n_l):
        cl_tot[i, i, :] += 1.0 / (n_bar_l_arr[i] * arcmin2_per_sr)
    for b in range(n_s):
        cl_tot[n_l + b, n_l + b, :] += (sig_e_arr[b] ** 2) / (n_eff_s_arr[b] * arcmin2_per_sr)

    f_sky_cov = f_sky_3x2 if use_3x2 else f_sky_cs
    n_modes = (2.0 * ell_centers.astype(np.float64) + 1.0) * d_ell * f_sky_cov
    cov_full = _gaussian_cl_covariance_block(cl_tot, pairs, n_modes)

    # Scale-cut mask
    keep = np.zeros(len(pairs) * n_ell_eff, dtype=bool)
    for p_idx, lmax_p in enumerate(pair_ell_max):
        keep[p_idx * n_ell_eff : (p_idx + 1) * n_ell_eff] = (ell_centers <= lmax_p)

    def _pack(cl_mat: np.ndarray) -> np.ndarray:
        v = np.concatenate([cl_mat[i, j] for (i, j) in pairs])
        return v[keep]

    cov = cov_full[np.ix_(keep, keep)]
    cov_inv = np.linalg.inv(cov)

    # Numerical Jacobian J = d(data_vec) / d(theta)
    n_par = len(theta0)
    steps = np.full(n_par, 1e-3, dtype=np.float64)
    steps[0] = 0.005  # S8
    steps[1] = 0.005  # Om
    steps[2] = 0.05   # A_IA
    steps[3 : 3 + n_s] = 0.005
    steps[3 + n_s : 3 + 2 * n_s] = 0.005
    if use_3x2:
        steps[3 + 2 * n_s :] = 0.02

    J = np.zeros((int(np.sum(keep)), n_par), dtype=np.float64)
    for k in range(n_par):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[k] += steps[k]
        tm[k] -= steps[k]
        J[:, k] = (_pack(_compute_cls(tp)) - _pack(_compute_cls(tm))) / (2.0 * steps[k])

    F = J.T @ cov_inv @ J
    # Gaussian priors on nuisance m_b, dz_b, and loose prior on A_IA
    P = np.zeros_like(F)
    P[2, 2] = 1.0 / (2.0 ** 2)
    for b in range(n_s):
        P[3 + b, 3 + b] = 1.0 / (float(sigma_m_prior[b]) ** 2)
        P[3 + n_s + b, 3 + n_s + b] = 1.0 / (float(sigma_dz_s_prior[b]) ** 2)
    F_tot = F + P
    cov_theta = np.linalg.inv(F_tot)
    sig_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))

    # Build systematic data-vector perturbation Delta C_ell from spatial m(x) and GGL coupling
    xi_arr = np.asarray(xi_dm_at_ell_scale, dtype=np.float64)
    if xi_arr.ndim == 2:
        xi_ell = np.broadcast_to(xi_arr[:, :, None], (n_s, n_s, n_ell_eff)).copy()
    elif xi_arr.ndim == 3 and xi_arr.shape[2] == n_ell_eff:
        xi_ell = xi_arr.copy()
    else:
        raise ValueError(f"xi_dm_at_ell_scale must have shape (4,4) or (4,4,{n_ell_eff}), got {xi_arr.shape}")

    dx_ls = np.asarray(delta_xlens_ls, dtype=np.float64)
    dcl = np.zeros_like(cl_fid)
    # Cosmic shear 2pt spatial-m bias: Delta C_ell^{EE, ab} = xi_{dm, ab}(ell) / [(1+m_a)(1+m_b)] * C_ell^{EE, ab}
    for a in range(n_s):
        for b in range(n_s):
            denom_ab = (1.0 + m_bar[a]) * (1.0 + m_bar[b])
            dcl[n_l + a, n_l + b] = (xi_ell[a, b] / denom_ab) * cl_fid[n_l + a, n_l + b]

    # GGL observing-condition coupling: Delta C_ell^{g kappa, ib} = delta_xlens_{ib} * C_ell^{g kappa, ib}
    if use_3x2:
        for i in range(n_l):
            for b in range(n_s):
                dcl[i, n_l + b] = dx_ls[i, b] * cl_fid[i, n_l + b]
                dcl[n_l + b, i] = dcl[i, n_l + b]

    delta_d = _pack(dcl)
    delta_theta = cov_theta @ (J.T @ (cov_inv @ delta_d))
    chi2_sys = float(delta_d @ (cov_inv @ delta_d))
    snr_sys = math.sqrt(max(chi2_sys, 0.0))

    fom_s8_om = float(1.0 / math.sqrt(max(float(np.linalg.det(cov_theta[:2, :2])), 1e-30)))

    return {
        "probe": probe,
        "ell_centers": ell_centers.tolist(),
        "theta_names": theta_names,
        "sigma_S8": float(sig_theta[0]),
        "sigma_Omega_m": float(sig_theta[1]),
        "FoM_S8_Om": fom_s8_om,
        "delta_S8": float(delta_theta[0]),
        "delta_Omega_m": float(delta_theta[1]),
        "delta_S8_over_sigma": float(delta_theta[0] / sig_theta[0]),
        "delta_Omega_m_over_sigma": float(delta_theta[1] / sig_theta[1]),
        "chi2_sys": chi2_sys,
        "snr_sys": snr_sys,
    }
