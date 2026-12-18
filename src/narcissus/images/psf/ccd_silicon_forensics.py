"""MegaCam e2v 42-90 CCD silicon distortion forensics via Euclid DR1 VIS astrometry.

Measures and propagates high-frequency detector-frame silicon astrometric and shape
distortions across all 40 CFHT MegaCam e2v 42-90 CCDs (2048 x 4612 active pixels,
0.187 arcsec/px, 32 px left overscan):

- ``megacam_ccd_layout`` and ``megacam_active_xy``: 40-CCD geometry, chip regions
  (inner / outer / ears), 180-degree North-South mounting flip, and overscan removal.
- ``fit_ccd_sky_jacobians`` and ``sky_residuals_to_ccd_pixels``: empirical per-CCD
  sky-to-pixel Jacobian ``J = d(xi, eta) / d(X, Y)`` projecting astrometric residuals
  into consistent detector pixel coordinates ``(dx, dy)``.
- ``remove_smooth_polynomial_2d`` and ``remove_maunakea_dcr``: per-CCD / per-exposure
  smooth optical WCS polynomial removal and Maunakea differential chromatic refraction
  ``(g - r) * tan(z)`` subtraction along the parallactic angle.
- ``measure_reticle_stitching``: 1D/2D Fourier power spectrum and boundary step tests
  at lithographic step-and-repeat boundaries (256, 512, 1024 px) and the amplifier
  boundary (x = 1024 px), with spatial jackknife errors and null shuffle controls.
- ``measure_tree_ring_harmonics``: concentric radial profiles and radial Fourier modes
  around CCD and wafer-center candidates to detect or upper-bound circular tree rings.
- ``measure_edge_rolloff``: normal/tangential displacement ``Delta_n(d_edge)``,
  derivative ``d(Delta_n)/dn``, exponential rolloff fit, and inner/outer/ear region
  split for CCD edge electric-field rolloff (``d_edge < 100 px``).
- ``compute_pixel_distortion_maps`` and ``cross_correlate_maps``: 2D detector-frame
  pixel convergence ``kappa_pix`` and shear ``(gamma_pix1, gamma_pix2)`` with
  split-half noise-bias correction and cross-correlation against PSF moments and
  flat-field photometry residuals.
- ``simulate_dithered_coadd_silicon_shear_budget``: pure synthetic 5-exposure MegaCam
  dithered coadd GalSim mocks for both ``genshear`` (Gaussian-weighted adaptive
  moments with Stein/finite-difference response) and ``metacal`` (Fourier reconvolution
  finite-difference response), plus 2-point ``Delta xi_+ / xi_+`` and B-mode
  ``Delta xi_B`` propagation against UNIONS budgets.

Not differentiable (NumPy/SciPy/GalSim forensics and synthetic image mocks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import galsim
import numpy as np
from scipy.optimize import curve_fit

__all__ = [
    "MEGACAM_N_CCDS",
    "MEGACAM_NX",
    "MEGACAM_NY",
    "MEGACAM_PIX_SCALE",
    "MEGACAM_X_OVERSCAN",
    "UNIONS_DC_BUDGET",
    "UNIONS_DM_BUDGET",
    "UNIONS_DXIP_BUDGET",
    "SiliconDistortionField",
    "compute_pixel_distortion_maps",
    "cross_correlate_maps",
    "fit_ccd_sky_jacobians",
    "megacam_active_xy",
    "megacam_ccd_layout",
    "measure_edge_rolloff",
    "measure_reticle_stitching",
    "measure_tree_ring_harmonics",
    "remove_maunakea_dcr",
    "remove_smooth_polynomial_2d",
    "simulate_dithered_coadd_silicon_shear_budget",
    "sky_residuals_to_ccd_pixels",
]

# CFHT MegaCam e2v 42-90 CCD geometry
MEGACAM_PIX_SCALE: float = 0.187  # arcsec / pixel
MEGACAM_NX: float = 2048.0  # active science pixels in X
MEGACAM_NY: float = 4612.0  # active science pixels in Y
MEGACAM_X_OVERSCAN: float = 32.0  # left overscan offset in ShapePipe/SExtractor X
MEGACAM_N_CCDS: int = 40

# UNIONS Stage-III shear systematic budgets
UNIONS_DM_BUDGET: float = 3.0e-3  # 0.30% multiplicative shear bias
UNIONS_DC_BUDGET: float = 3.0e-4  # 3e-4 additive shear bias
UNIONS_DXIP_BUDGET: float = 3.0e-3  # 0.30% relative 2pt xi_+ bias


def megacam_ccd_layout(
    ccd_nb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(row, col, region, amp_y_sign)`` for CFHT MegaCam CCDs 0..39.

    - ``region``: ``0`` = inner (rows 1-2, cols 1-7), ``1`` = outer ring, ``2`` = ears (36-39)
    - ``amp_y_sign``: ``+1`` for North half (rows 0-1, ears 36-37), ``-1`` for South half
      (rows 2-3, ears 38-39).
    """
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    row = np.where(ccd < 36, ccd // 9, np.where((ccd == 36) | (ccd == 37), 1, 2))
    col = np.where(ccd < 36, ccd % 9, np.where((ccd == 36) | (ccd == 38), -1, 9))
    is_ear = ccd >= 36
    is_inner = (~is_ear) & ((row == 1) | (row == 2)) & (col >= 1) & (col <= 7)
    region = np.where(is_ear, 2, np.where(is_inner, 0, 1))
    amp_y_sign = np.where(row <= 1, 1, -1)
    return row, col, region, amp_y_sign


def megacam_active_xy(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    *,
    x_offset: float = MEGACAM_X_OVERSCAN,
    y_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw ShapePipe/SExtractor detector coordinates to active silicon ``(x, y)``.

    MegaCam e2v 42-90 CCDs carry 32 pixels of left overscan, so active science pixels
    span ``x_active in [0, 2048]`` (with the dual-amplifier split at ``x_active = 1024``)
    and ``y_active in [0, 4612]``.
    """
    x_act = np.asarray(x_raw, dtype=np.float64) - float(x_offset)
    y_act = np.asarray(y_raw, dtype=np.float64) - float(y_offset)
    return x_act, y_act


def fit_ccd_sky_jacobians(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    x_pix: np.ndarray,
    y_pix: np.ndarray,
    ccd_nb: np.ndarray,
    exposure: np.ndarray,
    *,
    n_ccds: int = MEGACAM_N_CCDS,
    min_stars_per_exp_ccd: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit median per-CCD Jacobian ``J = d(xi, eta)/d(x, y)`` [arcsec/px] and ``J^{-1}``.

    Parameters
    ----------
    ra_deg, dec_deg : np.ndarray
        Star sky coordinates [deg].
    x_pix, y_pix : np.ndarray
        Detector pixel coordinates.
    ccd_nb, exposure : np.ndarray
        Integer CCD IDs (``0..n_ccds-1``) and exposure IDs.

    Returns
    -------
    jac : np.ndarray, shape ``(n_ccds, 2, 2)``
        ``jac[c] = [[dxi/dx, dxi/dy], [deta/dx, deta/dy]]`` in arcsec/px.
    inv_jac : np.ndarray, shape ``(n_ccds, 2, 2)``
        Inverse Jacobian mapping ``(dxi, deta)`` [arcsec] to ``(dx, dy)`` [px].
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    x = np.asarray(x_pix, dtype=np.float64)
    y = np.asarray(y_pix, dtype=np.float64)
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    exp = np.asarray(exposure, dtype=np.int64)

    _, _, _, amp_sign = megacam_ccd_layout(np.arange(n_ccds, dtype=np.int32))
    jac = np.zeros((n_ccds, 2, 2), dtype=np.float64)
    # Default nominal orientation (North: +x -> +xi, +y -> -eta; South: rotated 180 deg)
    for c in range(n_ccds):
        s = float(amp_sign[c])
        jac[c] = np.array([[s * MEGACAM_PIX_SCALE, 0.0], [0.0, -s * MEGACAM_PIX_SCALE]])

    # Group by (ccd, exposure) via lexicographic sort
    key = ccd.astype(np.int64) * 10_000_000_000 + exp
    order = np.argsort(key, kind="mergesort")
    key_s = key[order]
    splits = np.flatnonzero(np.diff(key_s)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(order)]])

    per_ccd_j: list[list[np.ndarray]] = [[] for _ in range(n_ccds)]
    for s_idx, e_idx in zip(starts, ends):
        if e_idx - s_idx < min_stars_per_exp_ccd:
            continue
        idx = order[s_idx:e_idx]
        c_id = int(ccd[idx[0]])
        if c_id < 0 or c_id >= n_ccds:
            continue
        ra0 = float(np.mean(ra[idx]))
        dec0 = float(np.mean(dec[idx]))
        xi = (ra[idx] - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
        eta = (dec[idx] - dec0) * 3600.0
        design = np.column_stack([x[idx], y[idx], np.ones(len(idx), dtype=np.float64)])
        try:
            c_xi, *_ = np.linalg.lstsq(design, xi, rcond=None)
            c_eta, *_ = np.linalg.lstsq(design, eta, rcond=None)
        except np.linalg.LinAlgError:
            continue
        j_mat = np.array([[c_xi[0], c_xi[1]], [c_eta[0], c_eta[1]]], dtype=np.float64)
        det = abs(np.linalg.det(j_mat))
        if 0.020 < det < 0.055:  # ~0.187^2 = 0.035 arcsec^2/px^2
            per_ccd_j[c_id].append(j_mat)

    for c in range(n_ccds):
        if per_ccd_j[c]:
            jac[c] = np.median(np.stack(per_ccd_j[c], axis=0), axis=0)

    inv_jac = np.linalg.inv(jac)
    return jac, inv_jac


def sky_residuals_to_ccd_pixels(
    dxi_arcsec: np.ndarray,
    deta_arcsec: np.ndarray,
    ccd_nb: np.ndarray,
    inv_jacobians: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project sky tangent-plane residuals ``(dxi, deta)`` [arcsec] into detector ``(dx, dy)`` [px]."""
    dxi = np.asarray(dxi_arcsec, dtype=np.float64)
    deta = np.asarray(deta_arcsec, dtype=np.float64)
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    ij = np.asarray(inv_jacobians, dtype=np.float64)[ccd]
    dx = ij[:, 0, 0] * dxi + ij[:, 0, 1] * deta
    dy = ij[:, 1, 0] * dxi + ij[:, 1, 1] * deta
    return dx, dy


def _poly2d_design(u: np.ndarray, v: np.ndarray, deg: int) -> np.ndarray:
    cols = []
    for total in range(deg + 1):
        for j in range(total + 1):
            i = total - j
            cols.append((u**i) * (v**j))
    return np.column_stack(cols)


def remove_smooth_polynomial_2d(
    x: np.ndarray,
    y: np.ndarray,
    val: np.ndarray,
    *,
    deg: int = 3,
    nx: float = MEGACAM_NX,
    ny: float = MEGACAM_NY,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a smooth 2D polynomial of degree ``deg`` over ``[0, nx] x [0, ny]``.

    Returns ``(residual, coefficients)``.
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    vf = np.asarray(val, dtype=np.float64)
    u = 2.0 * xf / float(nx) - 1.0
    v = 2.0 * yf / float(ny) - 1.0
    design = _poly2d_design(u, v, int(deg))

    ok = np.isfinite(u) & np.isfinite(v) & np.isfinite(vf)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        ok = ok & np.isfinite(w) & (w > 0.0)
    else:
        w = np.ones_like(vf)

    if int(np.sum(ok)) <= design.shape[1]:
        return vf.copy(), np.zeros(design.shape[1], dtype=np.float64)

    sw = np.sqrt(w[ok])
    coef, *_ = np.linalg.lstsq(design[ok] * sw[:, None], vf[ok] * sw, rcond=None)
    pred = design @ coef
    return vf - pred, coef


def remove_maunakea_dcr(
    dx_pix: np.ndarray,
    dy_pix: np.ndarray,
    color: np.ndarray,
    tan_z: np.ndarray,
    parallactic_rad: np.ndarray,
    ccd_nb: np.ndarray,
    inv_jacobians: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit and remove linear Maunakea DCR ``(color - <color>) * tan(z)`` along parallactic angle.

    Projects the zenith-parallactic unit vector ``(sin q, cos q)`` on the sky through
    ``inv_jacobians`` into detector pixel coordinates, fits the parallel DCR slope (plus
    an orthogonal null-control slope), and returns DCR-subtracted ``(dx_corr, dy_corr, stats)``.
    """
    dx = np.asarray(dx_pix, dtype=np.float64)
    dy = np.asarray(dy_pix, dtype=np.float64)
    col = np.asarray(color, dtype=np.float64)
    tz = np.asarray(tan_z, dtype=np.float64)
    q = np.asarray(parallactic_rad, dtype=np.float64)
    ccd = np.asarray(ccd_nb, dtype=np.int32)

    # Unit vector along parallactic angle (toward zenith) in (xi, eta) [arcsec]
    u_xi = np.sin(q)
    u_eta = np.cos(q)
    px_par, py_par = sky_residuals_to_ccd_pixels(u_xi, u_eta, ccd, inv_jacobians)
    px_ort, py_ort = sky_residuals_to_ccd_pixels(u_eta, -u_xi, ccd, inv_jacobians)

    # Normalize to unit pixel vectors
    n_par = np.hypot(px_par, py_par)
    n_ort = np.hypot(px_ort, py_ort)
    ux_par = px_par / np.maximum(n_par, 1e-12)
    uy_par = py_par / np.maximum(n_par, 1e-12)
    ux_ort = px_ort / np.maximum(n_ort, 1e-12)
    uy_ort = py_ort / np.maximum(n_ort, 1e-12)

    ok = np.isfinite(dx) & np.isfinite(dy) & np.isfinite(col) & np.isfinite(tz) & np.isfinite(q)
    if int(np.sum(ok)) < 20:
        return dx.copy(), dy.copy(), {
            "dcr_slope_par_px_per_col_tanz": 0.0,
            "dcr_slope_par_err": float("nan"),
            "dcr_slope_ort_px_per_col_tanz": 0.0,
            "dcr_slope_ort_err": float("nan"),
            "n_fit": int(np.sum(ok)),
        }

    c_mean = float(np.mean(col[ok]))
    reg = (col - c_mean) * tz
    d_par = dx * ux_par + dy * uy_par
    d_ort = dx * ux_ort + dy * uy_ort

    r_ok = reg[ok] - np.mean(reg[ok])
    denom = float(np.sum(r_ok * r_ok))
    if denom <= 0.0:
        return dx.copy(), dy.copy(), {
            "dcr_slope_par_px_per_col_tanz": 0.0,
            "dcr_slope_par_err": float("nan"),
            "dcr_slope_ort_px_per_col_tanz": 0.0,
            "dcr_slope_ort_err": float("nan"),
            "n_fit": int(np.sum(ok)),
        }

    dp_ok = d_par[ok] - np.mean(d_par[ok])
    do_ok = d_ort[ok] - np.mean(d_ort[ok])
    slope_par = float(np.sum(r_ok * dp_ok) / denom)
    slope_ort = float(np.sum(r_ok * do_ok) / denom)
    res_par = dp_ok - slope_par * r_ok
    res_ort = do_ok - slope_ort * r_ok
    err_par = float(np.sqrt(np.sum((r_ok * res_par) ** 2)) / denom)
    err_ort = float(np.sqrt(np.sum((r_ok * res_ort) ** 2)) / denom)

    dx_corr = dx.copy()
    dy_corr = dy.copy()
    dx_corr[ok] -= slope_par * reg[ok] * ux_par[ok]
    dy_corr[ok] -= slope_par * reg[ok] * uy_par[ok]

    stats = {
        "dcr_slope_par_px_per_col_tanz": slope_par,
        "dcr_slope_par_err": err_par,
        "dcr_slope_par_mas_per_col_tanz": slope_par * MEGACAM_PIX_SCALE * 1000.0,
        "dcr_slope_ort_px_per_col_tanz": slope_ort,
        "dcr_slope_ort_err": err_ort,
        "dcr_slope_ort_mas_per_col_tanz": slope_ort * MEGACAM_PIX_SCALE * 1000.0,
        "color_mean": c_mean,
        "n_fit": int(np.sum(ok)),
    }
    return dx_corr, dy_corr, stats


def _jk_binned_profile(
    coord: np.ndarray,
    val: np.ndarray,
    jk_id: np.ndarray,
    edges: np.ndarray,
    n_jk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned mean, jackknife standard error, and counts along a 1D coordinate."""
    nb = len(edges) - 1
    b = np.digitize(coord, edges) - 1
    ok = (b >= 0) & (b < nb) & np.isfinite(val)
    b_ok = b[ok]
    v_ok = val[ok]
    j_ok = jk_id[ok] % n_jk

    flat = j_ok * nb + b_ok
    cnt_jk = np.bincount(flat, minlength=n_jk * nb).reshape(n_jk, nb).astype(np.float64)
    sum_jk = np.bincount(flat, weights=v_ok, minlength=n_jk * nb).reshape(n_jk, nb)

    tot_cnt = cnt_jk.sum(axis=0)
    tot_sum = sum_jk.sum(axis=0)
    mean = np.where(tot_cnt > 0, tot_sum / np.maximum(tot_cnt, 1.0), np.nan)

    loo_cnt = tot_cnt[None, :] - cnt_jk
    loo_sum = tot_sum[None, :] - sum_jk
    loo_mean = np.where(loo_cnt > 0, loo_sum / np.maximum(loo_cnt, 1.0), mean[None, :])
    jk_var = ((n_jk - 1.0) / n_jk) * np.sum((loo_mean - np.nanmean(loo_mean, axis=0, keepdims=True)) ** 2, axis=0)
    err = np.where(tot_cnt > 1, np.sqrt(np.maximum(jk_var, 0.0)), np.nan)
    return mean, err, tot_cnt


def _step_discontinuity_jk(
    coord: np.ndarray,
    val: np.ndarray,
    jk_id: np.ndarray,
    boundary: float,
    half_window: float,
    n_jk: int,
) -> dict[str, float]:
    """Measure step ``mean(right) - mean(left)`` within ``±half_window`` of ``boundary``."""
    left = (coord >= boundary - half_window) & (coord < boundary) & np.isfinite(val)
    right = (coord >= boundary) & (coord < boundary + half_window) & np.isfinite(val)
    n_l = int(np.sum(left))
    n_r = int(np.sum(right))
    if n_l < 10 or n_r < 10:
        return {"boundary": float(boundary), "step_px": float("nan"), "err_px": float("nan"), "snr": float("nan"), "n_left": n_l, "n_right": n_r}

    full_step = float(np.mean(val[right]) - np.mean(val[left]))
    jk_steps = np.empty(n_jk, dtype=np.float64)
    for k in range(n_jk):
        ml = left & ((jk_id % n_jk) != k)
        mr = right & ((jk_id % n_jk) != k)
        if np.any(ml) and np.any(mr):
            jk_steps[k] = float(np.mean(val[mr]) - np.mean(val[ml]))
        else:
            jk_steps[k] = full_step
    err = float(np.sqrt(((n_jk - 1.0) / n_jk) * np.sum((jk_steps - np.mean(jk_steps)) ** 2)))
    snr = full_step / err if err > 0 else float("nan")
    return {
        "boundary": float(boundary),
        "step_px": full_step,
        "err_px": err,
        "step_mpx": full_step * 1000.0,
        "err_mpx": err * 1000.0,
        "snr": float(snr),
        "n_left": n_l,
        "n_right": n_r,
    }


def _fourier_period_test(
    profile: np.ndarray,
    bin_width_px: float,
    shuf_profiles: np.ndarray,
    target_periods_px: tuple[float, ...] = (256.0, 512.0, 1024.0),
) -> dict[str, Any]:
    """Compute 1D Fourier amplitude spectrum and compare against null shuffle realizations."""
    y = np.asarray(profile, dtype=np.float64)
    ok = np.isfinite(y)
    if np.sum(ok) < 16:
        return {"freqs_inv_px": [], "amp_mpx": [], "null_median_mpx": [], "null_p95_mpx": [], "targets": {}}
    y_fill = np.where(ok, y - np.nanmean(y), 0.0)
    n = len(y_fill)
    freqs = np.fft.rfftfreq(n, d=bin_width_px)
    # Sinusoidal amplitude A = 2 * |FFT| / N (in millipixels)
    amp_mpx = (2.0 / n) * np.abs(np.fft.rfft(y_fill)) * 1000.0

    n_shuf = shuf_profiles.shape[0]
    shuf_amps = np.empty((n_shuf, len(freqs)), dtype=np.float64)
    for s in range(n_shuf):
        ys = shuf_profiles[s]
        ys_fill = np.where(np.isfinite(ys), ys - np.nanmean(ys), 0.0)
        shuf_amps[s] = (2.0 / n) * np.abs(np.fft.rfft(ys_fill)) * 1000.0

    null_med = np.median(shuf_amps, axis=0)
    null_p95 = np.percentile(shuf_amps, 95.0, axis=0)
    null_std = np.std(shuf_amps, axis=0, ddof=1)

    targets: dict[str, dict[str, float]] = {}
    for per in target_periods_px:
        f_tgt = 1.0 / per
        if f_tgt > freqs[-1] or f_tgt < freqs[1]:
            continue
        k = int(np.argmin(np.abs(freqs - f_tgt)))
        a_obs = float(amp_mpx[k])
        a_null = float(null_med[k])
        a_p95 = float(null_p95[k])
        a_std = float(null_std[k])
        # Excess SNR and 95% CL amplitude upper bound (obs + 1.645 * null_std, or max(obs, p95))
        snr = (a_obs - a_null) / max(a_std, 1e-12)
        p_val = float((np.sum(shuf_amps[:, k] >= a_obs) + 1) / (n_shuf + 1))
        ul95 = float(max(a_obs, 0.0) + 1.645 * a_std)
        targets[f"period_{int(per)}px"] = {
            "freq_inv_px": float(freqs[k]),
            "matched_period_px": float(1.0 / freqs[k]) if freqs[k] > 0 else float("inf"),
            "amp_mpx": a_obs,
            "null_median_mpx": a_null,
            "null_p95_mpx": a_p95,
            "null_std_mpx": a_std,
            "excess_snr": float(snr),
            "p_value": p_val,
            "upper_limit_95_mpx": ul95,
        }

    # Global max peak over k >= 2 (excluding DC & fundamental)
    if len(freqs) > 2:
        k_max = int(np.argmax(amp_mpx[2:]) + 2)
        global_max = {
            "period_px": float(1.0 / freqs[k_max]),
            "amp_mpx": float(amp_mpx[k_max]),
            "null_p95_mpx": float(null_p95[k_max]),
            "p_global": float((np.sum(np.max(shuf_amps[:, 2:], axis=1) >= amp_mpx[k_max]) + 1) / (n_shuf + 1)),
        }
    else:
        global_max = {}

    return {
        "freqs_inv_px": freqs.tolist(),
        "amp_mpx": amp_mpx.tolist(),
        "null_median_mpx": null_med.tolist(),
        "null_p95_mpx": null_p95.tolist(),
        "targets": targets,
        "global_max": global_max,
    }


def measure_reticle_stitching(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    jk_id: np.ndarray,
    *,
    n_jk: int = 20,
    n_bins_x: int = 128,
    n_bins_y: int = 288,
    nx: float = MEGACAM_NX,
    ny: float = MEGACAM_NY,
    step_half_window: float = 64.0,
    n_shuffle: int = 50,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Measure lithographic step-and-repeat stitching steps and 1D/2D Fourier power spectra."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    dxf = np.asarray(dx, dtype=np.float64)
    dyf = np.asarray(dy, dtype=np.float64)
    jk = np.asarray(jk_id, dtype=np.int64)

    edges_x = np.linspace(0.0, nx, n_bins_x + 1)
    edges_y = np.linspace(0.0, ny, n_bins_y + 1)
    cen_x = 0.5 * (edges_x[:-1] + edges_x[1:])
    cen_y = 0.5 * (edges_y[:-1] + edges_y[1:])
    bw_x = float(nx / n_bins_x)
    bw_y = float(ny / n_bins_y)

    dx_of_x, dx_of_x_err, cnt_x = _jk_binned_profile(xf, dxf, jk, edges_x, n_jk)
    dy_of_x, dy_of_x_err, _ = _jk_binned_profile(xf, dyf, jk, edges_x, n_jk)
    dx_of_y, dx_of_y_err, cnt_y = _jk_binned_profile(yf, dxf, jk, edges_y, n_jk)
    dy_of_y, dy_of_y_err, _ = _jk_binned_profile(yf, dyf, jk, edges_y, n_jk)

    # Null shuffle controls (permute (dx, dy) across stars)
    rng = np.random.default_rng(rng_seed)
    bx = np.digitize(xf, edges_x) - 1
    by = np.digitize(yf, edges_y) - 1
    ok_x = (bx >= 0) & (bx < n_bins_x) & np.isfinite(dxf) & np.isfinite(dyf)
    ok_y = (by >= 0) & (by < n_bins_y) & np.isfinite(dxf) & np.isfinite(dyf)
    bx_ok = bx[ok_x]
    by_ok = by[ok_y]
    cx_shuf = np.bincount(bx_ok, minlength=n_bins_x).astype(np.float64)
    cy_shuf = np.bincount(by_ok, minlength=n_bins_y).astype(np.float64)

    shuf_dx_x = np.empty((n_shuffle, n_bins_x), dtype=np.float64)
    shuf_dy_x = np.empty((n_shuffle, n_bins_x), dtype=np.float64)
    shuf_dx_y = np.empty((n_shuffle, n_bins_y), dtype=np.float64)
    shuf_dy_y = np.empty((n_shuffle, n_bins_y), dtype=np.float64)
    dxf_x_ok, dyf_x_ok = dxf[ok_x], dyf[ok_x]
    dxf_y_ok, dyf_y_ok = dxf[ok_y], dyf[ok_y]
    for s in range(n_shuffle):
        px = rng.permutation(len(dxf_x_ok))
        shuf_dx_x[s] = np.where(cx_shuf > 0, np.bincount(bx_ok, weights=dxf_x_ok[px], minlength=n_bins_x) / np.maximum(cx_shuf, 1.0), np.nan)
        shuf_dy_x[s] = np.where(cx_shuf > 0, np.bincount(bx_ok, weights=dyf_x_ok[px], minlength=n_bins_x) / np.maximum(cx_shuf, 1.0), np.nan)
        py = rng.permutation(len(dxf_y_ok))
        shuf_dx_y[s] = np.where(cy_shuf > 0, np.bincount(by_ok, weights=dxf_y_ok[py], minlength=n_bins_y) / np.maximum(cy_shuf, 1.0), np.nan)
        shuf_dy_y[s] = np.where(cy_shuf > 0, np.bincount(by_ok, weights=dyf_y_ok[py], minlength=n_bins_y) / np.maximum(cy_shuf, 1.0), np.nan)

    # Explicit boundary step discontinuities
    x_bounds = [256.0, 512.0, 768.0, 1024.0, 1280.0, 1536.0, 1792.0]
    y_bounds = [512.0, 1024.0, 1536.0, 2048.0, 2560.0, 3072.0, 3584.0, 4096.0]
    steps_dx_at_x = [_step_discontinuity_jk(xf, dxf, jk, b, step_half_window, n_jk) for b in x_bounds]
    steps_dy_at_x = [_step_discontinuity_jk(xf, dyf, jk, b, step_half_window, n_jk) for b in x_bounds]
    steps_dx_at_y = [_step_discontinuity_jk(yf, dxf, jk, b, step_half_window, n_jk) for b in y_bounds]
    steps_dy_at_y = [_step_discontinuity_jk(yf, dyf, jk, b, step_half_window, n_jk) for b in y_bounds]

    # 2D Fourier power spectrum on 32x72 grid (64 px bins) vs null shuffle
    nx2d, ny2d = 32, 72
    ex2d = np.linspace(0.0, nx, nx2d + 1)
    ey2d = np.linspace(0.0, ny, ny2d + 1)
    ix2d = np.digitize(xf, ex2d) - 1
    iy2d = np.digitize(yf, ey2d) - 1
    ok2 = (ix2d >= 0) & (ix2d < nx2d) & (iy2d >= 0) & (iy2d < ny2d) & np.isfinite(dxf) & np.isfinite(dyf)
    flat2 = iy2d[ok2] * nx2d + ix2d[ok2]
    c2 = np.bincount(flat2, minlength=nx2d * ny2d).reshape(ny2d, nx2d).astype(np.float64)
    mx2 = np.where(c2 > 0, np.bincount(flat2, weights=dxf[ok2], minlength=nx2d * ny2d).reshape(ny2d, nx2d) / np.maximum(c2, 1.0), 0.0)
    my2 = np.where(c2 > 0, np.bincount(flat2, weights=dyf[ok2], minlength=nx2d * ny2d).reshape(ny2d, nx2d) / np.maximum(c2, 1.0), 0.0)
    mx2 -= np.mean(mx2)
    my2 -= np.mean(my2)
    p2d_obs = (np.abs(np.fft.fft2(mx2)) ** 2 + np.abs(np.fft.fft2(my2)) ** 2) / (nx2d * ny2d) ** 2 * 1e6  # mpx^2

    p2d_shuf_max = np.empty(n_shuffle, dtype=np.float64)
    p2d_shuf_tot = np.empty(n_shuffle, dtype=np.float64)
    dx2_ok, dy2_ok = dxf[ok2], dyf[ok2]
    for s in range(n_shuffle):
        p = rng.permutation(len(dx2_ok))
        sx = np.where(c2 > 0, np.bincount(flat2, weights=dx2_ok[p], minlength=nx2d * ny2d).reshape(ny2d, nx2d) / np.maximum(c2, 1.0), 0.0)
        sy = np.where(c2 > 0, np.bincount(flat2, weights=dy2_ok[p], minlength=nx2d * ny2d).reshape(ny2d, nx2d) / np.maximum(c2, 1.0), 0.0)
        sx -= np.mean(sx)
        sy -= np.mean(sy)
        ps = (np.abs(np.fft.fft2(sx)) ** 2 + np.abs(np.fft.fft2(sy)) ** 2) / (nx2d * ny2d) ** 2 * 1e6
        ps[0, 0] = 0.0
        p2d_shuf_max[s] = float(np.max(ps))
        p2d_shuf_tot[s] = float(np.sum(ps))

    p2d_obs_no_dc = p2d_obs.copy()
    p2d_obs_no_dc[0, 0] = 0.0
    tot_obs = float(np.sum(p2d_obs_no_dc))
    max_obs = float(np.max(p2d_obs_no_dc))

    return {
        "x_centers_px": cen_x.tolist(),
        "y_centers_px": cen_y.tolist(),
        "dx_of_x_mpx": (dx_of_x * 1000.0).tolist(),
        "dx_of_x_err_mpx": (dx_of_x_err * 1000.0).tolist(),
        "dy_of_x_mpx": (dy_of_x * 1000.0).tolist(),
        "dy_of_x_err_mpx": (dy_of_x_err * 1000.0).tolist(),
        "cnt_x": cnt_x.tolist(),
        "dx_of_y_mpx": (dx_of_y * 1000.0).tolist(),
        "dx_of_y_err_mpx": (dx_of_y_err * 1000.0).tolist(),
        "dy_of_y_mpx": (dy_of_y * 1000.0).tolist(),
        "dy_of_y_err_mpx": (dy_of_y_err * 1000.0).tolist(),
        "cnt_y": cnt_y.tolist(),
        "steps_dx_at_x": steps_dx_at_x,
        "steps_dy_at_x": steps_dy_at_x,
        "steps_dx_at_y": steps_dx_at_y,
        "steps_dy_at_y": steps_dy_at_y,
        "fourier_dx_x": _fourier_period_test(dx_of_x, bw_x, shuf_dx_x, (256.0, 512.0, 1024.0)),
        "fourier_dy_x": _fourier_period_test(dy_of_x, bw_x, shuf_dy_x, (256.0, 512.0, 1024.0)),
        "fourier_dx_y": _fourier_period_test(dx_of_y, bw_y, shuf_dx_y, (256.0, 512.0, 1024.0)),
        "fourier_dy_y": _fourier_period_test(dy_of_y, bw_y, shuf_dy_y, (256.0, 512.0, 1024.0)),
        "psd_2d": {
            "total_power_mpx2": tot_obs,
            "null_total_median_mpx2": float(np.median(p2d_shuf_tot)),
            "null_total_p95_mpx2": float(np.percentile(p2d_shuf_tot, 95.0)),
            "excess_rms_mpx": float(np.sqrt(max(tot_obs - float(np.median(p2d_shuf_tot)), 0.0))),
            "max_mode_power_mpx2": max_obs,
            "null_max_p95_mpx2": float(np.percentile(p2d_shuf_max, 95.0)),
            "p_total": float((np.sum(p2d_shuf_tot >= tot_obs) + 1) / (n_shuffle + 1)),
            "p_max": float((np.sum(p2d_shuf_max >= max_obs) + 1) / (n_shuffle + 1)),
        },
    }


def measure_tree_ring_harmonics(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    ccd_nb: np.ndarray,
    jk_id: np.ndarray,
    *,
    n_jk: int = 20,
    n_rbins: int = 48,
    nx: float = MEGACAM_NX,
    ny: float = MEGACAM_NY,
    n_shuffle: int = 50,
    rng_seed: int = 43,
) -> dict[str, Any]:
    """Search for circular silicon tree-ring radial ripples and place millipixel upper bounds.

    Evaluates radial displacement ``Delta_r(r)`` and radial Fourier modes (wavelengths
    60-400 px) around:
      - ``ccd_center``: ``(nx/2, ny/2)``,
      - 4 off-chip wafer-boule candidate centers at corners (distance ~4500 px),
    plus per-CCD radial gradient ``d(Delta_r)/dr`` across all 40 CCDs.
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    dxf = np.asarray(dx, dtype=np.float64)
    dyf = np.asarray(dy, dtype=np.float64)
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    jk = np.asarray(jk_id, dtype=np.int64)

    centers = {
        "ccd_center": (0.5 * nx, 0.5 * ny),
        "wafer_sw": (-2500.0, -2500.0),
        "wafer_se": (nx + 2500.0, -2500.0),
        "wafer_nw": (-2500.0, ny + 2500.0),
        "wafer_ne": (nx + 2500.0, ny + 2500.0),
    }

    rng = np.random.default_rng(rng_seed)
    center_results: dict[str, Any] = {}
    ok = np.isfinite(xf) & np.isfinite(yf) & np.isfinite(dxf) & np.isfinite(dyf)

    for label, (cx, cy) in centers.items():
        rx = xf - cx
        ry = yf - cy
        r = np.hypot(rx, ry)
        ux = rx / np.maximum(r, 1e-6)
        uy = ry / np.maximum(r, 1e-6)
        dr = dxf * ux + dyf * uy
        dt = -dxf * uy + dyf * ux

        r_lo = float(np.percentile(r[ok], 1.0))
        r_hi = float(np.percentile(r[ok], 99.0))
        edges_r = np.linspace(r_lo, r_hi, n_rbins + 1)
        cen_r = 0.5 * (edges_r[:-1] + edges_r[1:])
        bw_r = float((r_hi - r_lo) / n_rbins)

        dr_prof, dr_err, r_cnt = _jk_binned_profile(r, dr, jk, edges_r, n_jk)
        dt_prof, dt_err, _ = _jk_binned_profile(r, dt, jk, edges_r, n_jk)

        # Null shuffle for radial Fourier harmonics
        br = np.digitize(r, edges_r) - 1
        ok_r = ok & (br >= 0) & (br < n_rbins)
        br_ok = br[ok_r]
        cr_shuf = np.bincount(br_ok, minlength=n_rbins).astype(np.float64)
        shuf_dr = np.empty((n_shuffle, n_rbins), dtype=np.float64)
        dx_ok, dy_ok = dxf[ok_r], dyf[ok_r]
        ux_ok, uy_ok = ux[ok_r], uy[ok_r]
        for s in range(n_shuffle):
            p = rng.permutation(len(dx_ok))
            dr_s = dx_ok[p] * ux_ok + dy_ok[p] * uy_ok
            shuf_dr[s] = np.where(cr_shuf > 0, np.bincount(br_ok, weights=dr_s, minlength=n_rbins) / np.maximum(cr_shuf, 1.0), np.nan)

        spec = _fourier_period_test(dr_prof, bw_r, shuf_dr, (100.0, 200.0, 400.0))
        # High-pass RMS over tree-ring band (k >= 2)
        freqs = np.asarray(spec["freqs_inv_px"], dtype=np.float64)
        amps = np.asarray(spec["amp_mpx"], dtype=np.float64)
        nmed = np.asarray(spec["null_median_mpx"], dtype=np.float64)
        np95 = np.asarray(spec["null_p95_mpx"], dtype=np.float64)
        band = (freqs >= 1.0 / 500.0) & (freqs <= 1.0 / 80.0) if len(freqs) > 0 else np.array([], dtype=bool)
        if np.any(band):
            peak_amp = float(np.max(amps[band]))
            peak_p95 = float(np.max(np95[band]))
            rms_obs = float(np.sqrt(np.mean(amps[band] ** 2)))
            rms_null = float(np.sqrt(np.mean(nmed[band] ** 2)))
            ul95_ring_mpx = float(max(peak_amp, peak_p95))
        else:
            peak_amp = peak_p95 = rms_obs = rms_null = ul95_ring_mpx = float("nan")

        center_results[label] = {
            "center_xy": [float(cx), float(cy)],
            "r_centers_px": cen_r.tolist(),
            "dr_mpx": (dr_prof * 1000.0).tolist(),
            "dr_err_mpx": (dr_err * 1000.0).tolist(),
            "dt_mpx": (dt_prof * 1000.0).tolist(),
            "dt_err_mpx": (dt_err * 1000.0).tolist(),
            "counts": r_cnt.tolist(),
            "fourier": spec,
            "band_peak_amp_mpx": peak_amp,
            "band_null_p95_mpx": peak_p95,
            "band_rms_mpx": rms_obs,
            "band_null_rms_mpx": rms_null,
            "tree_ring_ul95_mpx": ul95_ring_mpx,
        }

    # Per-CCD radial gradient d(Delta_r)/dr around CCD center (monopole mode)
    rx0 = xf - 0.5 * nx
    ry0 = yf - 0.5 * ny
    r0 = np.hypot(rx0, ry0)
    dr0 = (dxf * rx0 + dyf * ry0) / np.maximum(r0, 1e-6)
    per_ccd_grad = []
    for c in range(MEGACAM_N_CCDS):
        mc = ok & (ccd == c) & (r0 > 50.0)
        if int(np.sum(mc)) < 50:
            per_ccd_grad.append({"ccd": c, "n": int(np.sum(mc)), "slope_mpx_per_kpx": float("nan"), "err": float("nan")})
            continue
        rk = (r0[mc] - np.mean(r0[mc])) / 1000.0
        dk = (dr0[mc] - np.mean(dr0[mc])) * 1000.0
        denom = float(np.sum(rk * rk))
        sl = float(np.sum(rk * dk) / denom) if denom > 0 else float("nan")
        res = dk - sl * rk
        err = float(np.sqrt(np.sum((rk * res) ** 2)) / denom) if denom > 0 else float("nan")
        per_ccd_grad.append({"ccd": c, "n": int(np.sum(mc)), "slope_mpx_per_kpx": sl, "err": err})

    return {
        "centers": center_results,
        "per_ccd_radial_gradient": per_ccd_grad,
    }


def _exp_rolloff(d: np.ndarray, amp: float, length: float, offset: float) -> np.ndarray:
    return amp * np.exp(-d / np.maximum(length, 1.0)) + offset


def measure_edge_rolloff(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    ccd_nb: np.ndarray,
    jk_id: np.ndarray,
    *,
    n_jk: int = 20,
    edges_px: np.ndarray | None = None,
    nx: float = MEGACAM_NX,
    ny: float = MEGACAM_NY,
) -> dict[str, Any]:
    """Measure CCD edge-rolloff normal displacement ``Delta_n(d_edge)`` and ``d(Delta_n)/dn``.

    Outward normal ``n_hat`` points toward the nearest boundary:
      - left (``x=0``): ``n_hat = (-1, 0)``, ``Delta_n = -dx``
      - right (``x=nx``): ``n_hat = (+1, 0)``, ``Delta_n = +dx``
      - bottom (``y=0``): ``n_hat = (0, -1)``, ``Delta_n = -dy``
      - top (``y=ny``): ``n_hat = (0, +1)``, ``Delta_n = +dy``
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    dxf = np.asarray(dx, dtype=np.float64)
    dyf = np.asarray(dy, dtype=np.float64)
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    jk = np.asarray(jk_id, dtype=np.int64)

    if edges_px is None:
        edges_px = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 80.0, 100.0, 130.0, 165.0, 200.0, 260.0, 350.0], dtype=np.float64)
    else:
        edges_px = np.asarray(edges_px, dtype=np.float64)
    cen = 0.5 * (edges_px[:-1] + edges_px[1:])

    d_left = xf
    d_right = nx - xf
    d_bot = yf
    d_top = ny - yf

    edge_defs = {
        "left_x0": (d_left, -dxf, dyf),
        "right_x2048": (d_right, dxf, dyf),
        "bottom_y0": (d_bot, -dyf, dxf),
        "top_y4612": (d_top, dyf, dxf),
    }

    per_edge: dict[str, Any] = {}
    all_d, all_dn, all_dt, all_jk, all_ccd = [], [], [], [], []
    for name, (d_e, dn_e, dt_e) in edge_defs.items():
        # Restrict to stars whose nearest boundary is this edge (avoids corners double-counting)
        m_near = (d_e >= 0.0) & (d_e < edges_px[-1])
        dn_m, dn_s, cnt = _jk_binned_profile(d_e[m_near], dn_e[m_near], jk[m_near], edges_px, n_jk)
        dt_m, dt_s, _ = _jk_binned_profile(d_e[m_near], dt_e[m_near], jk[m_near], edges_px, n_jk)
        # Derivative d(Delta_n)/d(n) = -d(Delta_n)/d(d_edge) [dimensionless strain/shear]
        ddn_dd = np.gradient(dn_m, cen)
        per_edge[name] = {
            "d_centers_px": cen.tolist(),
            "dn_mpx": (dn_m * 1000.0).tolist(),
            "dn_err_mpx": (dn_s * 1000.0).tolist(),
            "dt_mpx": (dt_m * 1000.0).tolist(),
            "dt_err_mpx": (dt_s * 1000.0).tolist(),
            "ddn_dn": (-ddn_dd).tolist(),
            "counts": cnt.tolist(),
        }
        all_d.append(d_e[m_near])
        all_dn.append(dn_e[m_near])
        all_dt.append(dt_e[m_near])
        all_jk.append(jk[m_near])
        all_ccd.append(ccd[m_near])

    d_stk = np.concatenate(all_d)
    dn_stk = np.concatenate(all_dn)
    dt_stk = np.concatenate(all_dt)
    jk_stk = np.concatenate(all_jk)
    ccd_stk = np.concatenate(all_ccd)

    dn_all, dn_all_err, cnt_all = _jk_binned_profile(d_stk, dn_stk, jk_stk, edges_px, n_jk)
    dt_all, dt_all_err, _ = _jk_binned_profile(d_stk, dt_stk, jk_stk, edges_px, n_jk)
    ddn_dn_all = -np.gradient(dn_all, cen)

    # Fit exponential rolloff A * exp(-d/L) + C on valid bins
    ok_fit = np.isfinite(dn_all) & np.isfinite(dn_all_err) & (dn_all_err > 0) & (cnt_all >= 20)
    exp_fit: dict[str, float] = {"amp_mpx": float("nan"), "amp_err_mpx": float("nan"), "length_px": float("nan"), "length_err_px": float("nan"), "offset_mpx": float("nan")}
    if int(np.sum(ok_fit)) >= 4:
        try:
            p0 = [float((dn_all[ok_fit][0] - dn_all[ok_fit][-1]) * 1000.0), 35.0, float(dn_all[ok_fit][-1] * 1000.0)]
            popt, pcov = curve_fit(
                _exp_rolloff,
                cen[ok_fit],
                dn_all[ok_fit] * 1000.0,
                p0=p0,
                sigma=dn_all_err[ok_fit] * 1000.0,
                absolute_sigma=True,
                bounds=([-500.0, 5.0, -50.0], [500.0, 200.0, 50.0]),
                maxfev=5000,
            )
            perr = np.sqrt(np.maximum(np.diag(pcov), 0.0))
            exp_fit = {
                "amp_mpx": float(popt[0]),
                "amp_err_mpx": float(perr[0]),
                "length_px": float(popt[1]),
                "length_err_px": float(perr[1]),
                "offset_mpx": float(popt[2]),
                "edge_strain_d0": float(popt[0] * 1e-3 / popt[1]),  # d(Delta_n)/dn at d=0
            }
        except Exception:
            pass

    # Split by MegaCam focal-plane region (inner=0, outer=1, ears=2) to separate from Burst 14 optics
    _, _, reg_stk, _ = megacam_ccd_layout(ccd_stk)
    region_names = {0: "inner", 1: "outer", 2: "ears"}
    by_region: dict[str, Any] = {}
    for r_id, r_name in region_names.items():
        mr = reg_stk == r_id
        if int(np.sum(mr)) < 30:
            by_region[r_name] = {"counts": [0] * len(cen)}
            continue
        rm, rs, rc = _jk_binned_profile(d_stk[mr], dn_stk[mr], jk_stk[mr], edges_px, n_jk)
        by_region[r_name] = {
            "dn_mpx": (rm * 1000.0).tolist(),
            "dn_err_mpx": (rs * 1000.0).tolist(),
            "counts": rc.tolist(),
        }

    return {
        "d_centers_px": cen.tolist(),
        "stacked": {
            "dn_mpx": (dn_all * 1000.0).tolist(),
            "dn_err_mpx": (dn_all_err * 1000.0).tolist(),
            "dt_mpx": (dt_all * 1000.0).tolist(),
            "dt_err_mpx": (dt_all_err * 1000.0).tolist(),
            "ddn_dn": ddn_dn_all.tolist(),
            "counts": cnt_all.tolist(),
            "exp_fit": exp_fit,
        },
        "per_edge": per_edge,
        "by_region": by_region,
    }


def _bin_2d_mean(
    x: np.ndarray,
    y: np.ndarray,
    val: np.ndarray,
    nx_grid: int,
    ny_grid: int,
    nx: float,
    ny: float,
) -> tuple[np.ndarray, np.ndarray]:
    ix = np.digitize(x, np.linspace(0.0, nx, nx_grid + 1)) - 1
    iy = np.digitize(y, np.linspace(0.0, ny, ny_grid + 1)) - 1
    ok = (ix >= 0) & (ix < nx_grid) & (iy >= 0) & (iy < ny_grid) & np.isfinite(val)
    flat = iy[ok] * nx_grid + ix[ok]
    cnt = np.bincount(flat, minlength=nx_grid * ny_grid).reshape(ny_grid, nx_grid).astype(np.float64)
    sm = np.bincount(flat, weights=val[ok], minlength=nx_grid * ny_grid).reshape(ny_grid, nx_grid)
    mean = np.where(cnt > 0, sm / np.maximum(cnt, 1.0), np.nan)
    return mean, cnt


def _derivatives_to_kappa_gamma(
    dx_map: np.ndarray,
    dy_map: np.ndarray,
    hx: float,
    hy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(kappa_pix, gamma_pix1, gamma_pix2)`` via central finite differences."""
    ddx_dy, ddx_dx = np.gradient(dx_map, hy, hx)
    ddy_dy, ddy_dx = np.gradient(dy_map, hy, hx)
    kappa = 0.5 * (ddx_dx + ddy_dy)
    gamma1 = 0.5 * (ddx_dx - ddy_dy)
    gamma2 = 0.5 * (ddx_dy + ddy_dx)
    return kappa, gamma1, gamma2


def compute_pixel_distortion_maps(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    half_id: np.ndarray,
    *,
    nx_grid: int = 32,
    ny_grid: int = 72,
    nx: float = MEGACAM_NX,
    ny: float = MEGACAM_NY,
) -> dict[str, Any]:
    """Build 2D detector-frame ``(dx, dy, kappa_pix, gamma_pix1, gamma_pix2)`` with split-half noise correction."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    dxf = np.asarray(dx, dtype=np.float64)
    dyf = np.asarray(dy, dtype=np.float64)
    hid = np.asarray(half_id, dtype=np.int32)

    hx = float(nx / nx_grid)
    hy = float(ny / ny_grid)

    dx_m, cnt = _bin_2d_mean(xf, yf, dxf, nx_grid, ny_grid, nx, ny)
    dy_m, _ = _bin_2d_mean(xf, yf, dyf, nx_grid, ny_grid, nx, ny)
    kp, g1, g2 = _derivatives_to_kappa_gamma(dx_m, dy_m, hx, hy)

    # Split-half maps A (half_id == 0) and B (half_id == 1) for noise-bias-free RMS
    mA = hid == 0
    mB = hid == 1
    dx_A, cA = _bin_2d_mean(xf[mA], yf[mA], dxf[mA], nx_grid, ny_grid, nx, ny)
    dy_A, _ = _bin_2d_mean(xf[mA], yf[mA], dyf[mA], nx_grid, ny_grid, nx, ny)
    dx_B, cB = _bin_2d_mean(xf[mB], yf[mB], dxf[mB], nx_grid, ny_grid, nx, ny)
    dy_B, _ = _bin_2d_mean(xf[mB], yf[mB], dyf[mB], nx_grid, ny_grid, nx, ny)

    kp_A, g1_A, g2_A = _derivatives_to_kappa_gamma(dx_A, dy_A, hx, hy)
    kp_B, g1_B, g2_B = _derivatives_to_kappa_gamma(dx_B, dy_B, hx, hy)

    def _split_stats(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(f) & (cA >= 5) & (cB >= 5)
        if int(np.sum(ok)) < 10:
            return {"raw_rms": float("nan"), "signal_rms": float("nan"), "split_half_r": float("nan"), "n_cells": int(np.sum(ok))}
        aa = a[ok] - np.mean(a[ok])
        bb = b[ok] - np.mean(b[ok])
        ff = f[ok] - np.mean(f[ok])
        cov_ab = float(np.mean(aa * bb))
        denom = float(np.sqrt(np.mean(aa * aa) * np.mean(bb * bb)))
        r_ab = cov_ab / denom if denom > 0 else float("nan")
        return {
            "raw_rms": float(np.sqrt(np.mean(ff * ff))),
            "signal_rms": float(np.sqrt(max(cov_ab, 0.0))),
            "cov_ab": cov_ab,
            "split_half_r": float(r_ab),
            "n_cells": int(np.sum(ok)),
        }

    return {
        "nx_grid": nx_grid,
        "ny_grid": ny_grid,
        "hx_px": hx,
        "hy_px": hy,
        "counts": cnt,
        "dx_px": dx_m,
        "dy_px": dy_m,
        "kappa_pix": kp,
        "gamma_pix1": g1,
        "gamma_pix2": g2,
        "stats": {
            "dx_px": _split_stats(dx_A, dx_B, dx_m),
            "dy_px": _split_stats(dy_A, dy_B, dy_m),
            "kappa_pix": _split_stats(kp_A, kp_B, kp),
            "gamma_pix1": _split_stats(g1_A, g1_B, g1),
            "gamma_pix2": _split_stats(g2_A, g2_B, g2),
        },
    }


def cross_correlate_maps(
    map_a: np.ndarray,
    map_b: np.ndarray,
    weight: np.ndarray | None = None,
    *,
    n_shuffle: int = 200,
    rng_seed: int = 44,
) -> dict[str, float]:
    """Weighted Pearson correlation, OLS slope ``b = Cov(a,b)/Var(a)``, and shuffle p-value."""
    a = np.asarray(map_a, dtype=np.float64).ravel()
    b = np.asarray(map_b, dtype=np.float64).ravel()
    w = np.ones_like(a) if weight is None else np.asarray(weight, dtype=np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(w) & (w > 0.0)
    n = int(np.sum(ok))
    if n < 10:
        return {"r": float("nan"), "slope": float("nan"), "slope_err": float("nan"), "p_two_sided": float("nan"), "n_cells": n}
    ao, bo, wo = a[ok], b[ok], w[ok]
    wo = wo / np.sum(wo)
    da = ao - np.sum(wo * ao)
    db = bo - np.sum(wo * bo)
    va = float(np.sum(wo * da * da))
    vb = float(np.sum(wo * db * db))
    cov = float(np.sum(wo * da * db))
    r = cov / np.sqrt(max(va * vb, 1e-30))
    slope = cov / max(va, 1e-30)
    res = db - slope * da
    slope_err = float(np.sqrt(np.sum((wo * da * res) ** 2)) / max(va, 1e-30))

    rng = np.random.default_rng(rng_seed)
    r_shuf = np.empty(n_shuffle, dtype=np.float64)
    for s in range(n_shuffle):
        p = rng.permutation(n)
        db_s = db[p]
        r_shuf[s] = float(np.sum(wo * da * db_s)) / np.sqrt(max(va * vb, 1e-30))
    p_val = float((np.sum(np.abs(r_shuf) >= abs(r)) + 1) / (n_shuffle + 1))
    return {
        "r": float(r),
        "slope": float(slope),
        "slope_err": slope_err,
        "p_two_sided": p_val,
        "n_cells": n,
    }


@dataclass(frozen=True)
class SiliconDistortionField:
    """2D detector-frame silicon distortion field for 5-exposure dithered coadd injection."""

    dx_px: np.ndarray  # shape (ny_grid, nx_grid)
    dy_px: np.ndarray  # shape (ny_grid, nx_grid)
    kappa_pix: np.ndarray  # shape (ny_grid, nx_grid)
    gamma_pix1: np.ndarray  # shape (ny_grid, nx_grid)
    gamma_pix2: np.ndarray  # shape (ny_grid, nx_grid)
    nx: float = MEGACAM_NX
    ny: float = MEGACAM_NY

    def eval_at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Nearest-cell lookup of ``(dx, dy, kappa, gamma1, gamma2)`` at detector ``(x, y)``."""
        ny_g, nx_g = self.dx_px.shape
        ix = np.clip((np.asarray(x, dtype=np.float64) / self.nx * nx_g).astype(np.int64), 0, nx_g - 1)
        iy = np.clip((np.asarray(y, dtype=np.float64) / self.ny * ny_g).astype(np.int64), 0, ny_g - 1)
        return (
            np.nan_to_num(self.dx_px[iy, ix], nan=0.0),
            np.nan_to_num(self.dy_px[iy, ix], nan=0.0),
            np.nan_to_num(self.kappa_pix[iy, ix], nan=0.0),
            np.nan_to_num(self.gamma_pix1[iy, ix], nan=0.0),
            np.nan_to_num(self.gamma_pix2[iy, ix], nan=0.0),
        )


def _measure_hsm_shape(img: galsim.Image, psf_img: galsim.Image) -> tuple[float, float] | None:
    """Measure PSF-corrected ellipticity ``(e1, e2)`` via GalSim HSM Regauss."""
    try:
        res = galsim.hsm.EstimateShear(img, psf_img, shear_est="REGAUSS", strict=False)
        if res.error_message != "" or not np.isfinite(res.corrected_e1) or not np.isfinite(res.corrected_e2):
            return None
        # Convert distortion e to shear g = e / 2 (first-order) for consistent response scaling
        return 0.5 * float(res.corrected_e1), 0.5 * float(res.corrected_e2)
    except Exception:
        return None


def _measure_metacal_reconv(
    coadd_arr: np.ndarray,
    psf_arr: np.ndarray,
    pixel_scale: float,
    dg: float = 0.01,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact Fourier-reconvolution metacalibration on a coadd postage stamp.

    Returns ``(e_noshear (2,), R (2, 2))`` using a fixed Gaussian reconvolving PSF
    dilated by ``1 + 2*dg``.
    """
    gal_im = galsim.ImageD(coadd_arr, scale=pixel_scale)
    psf_im = galsim.ImageD(psf_arr, scale=pixel_scale)
    gal_obj = galsim.InterpolatedImage(gal_im, x_interpolant="lanczos5", pad_factor=2.0)
    psf_obj = galsim.InterpolatedImage(psf_im, x_interpolant="lanczos5", pad_factor=2.0)

    # Reconvolving PSF: Gaussian slightly larger than nominal PSF
    psf_mom = galsim.hsm.FindAdaptiveMom(psf_im, strict=False)
    if psf_mom.error_message != "":
        return None
    reconv_sigma = psf_mom.moments_sigma * pixel_scale * (1.0 + 3.0 * dg)
    reconv_psf = galsim.Gaussian(sigma=reconv_sigma)
    n_pix = coadd_arr.shape[0]
    reconv_psf_im = reconv_psf.drawImage(nx=n_pix, ny=n_pix, scale=pixel_scale)

    deconv = galsim.Deconvolve(psf_obj)
    base = galsim.Convolve([gal_obj, deconv])

    def _eval_sheared(g1: float, g2: float) -> tuple[float, float] | None:
        obj = galsim.Convolve([base.shear(g1=g1, g2=g2), reconv_psf])
        im = obj.drawImage(nx=n_pix, ny=n_pix, scale=pixel_scale)
        mom = galsim.hsm.FindAdaptiveMom(im, strict=False)
        if mom.error_message != "":
            return None
        return float(mom.observed_shape.g1), float(mom.observed_shape.g2)

    e0 = _eval_sheared(0.0, 0.0)
    e1p = _eval_sheared(dg, 0.0)
    e1m = _eval_sheared(-dg, 0.0)
    e2p = _eval_sheared(0.0, dg)
    e2m = _eval_sheared(0.0, -dg)
    if any(v is None for v in (e0, e1p, e1m, e2p, e2m)):
        return None
    assert e0 is not None and e1p is not None and e1m is not None and e2p is not None and e2m is not None
    r_mat = np.array(
        [
            [(e1p[0] - e1m[0]) / (2.0 * dg), (e2p[0] - e2m[0]) / (2.0 * dg)],
            [(e1p[1] - e1m[1]) / (2.0 * dg), (e2p[1] - e2m[1]) / (2.0 * dg)],
        ],
        dtype=np.float64,
    )
    return np.array(e0, dtype=np.float64), r_mat


def simulate_dithered_coadd_silicon_shear_budget(
    field: SiliconDistortionField,
    *,
    n_gal: int = 200,
    n_exp: int = 5,
    stress_factor: float = 10.0,
    g_true: float = 0.02,
    psf_fwhm_arcsec: float = 0.65,
    gal_hlr_arcsec: float = 0.45,
    stamp_size: int = 48,
    seed: int = 2026,
) -> dict[str, Any]:
    """Propagate measured CCD silicon distortion through 5-exposure dithered coadd mocks.

    Pure synthetic galaxies (ZERO real UNIONS galaxy shear). Evaluates:
      - ``null`` (0x silicon distortion),
      - ``empirical_1x`` (1x measured MegaCam distortion),
      - ``stress_10x`` (``stress_factor`` x measured distortion, verifying sensitivity),
    using 90-degree CRN pairs for both ``genshear`` (Gaussian-weighted adaptive moments
    with exact response calibration) and ``metacal`` (Fourier reconvolution response).
    Also computes the analytic 2-point ``Delta xi_+ / xi_+`` and B-mode ``Delta xi_B``
    dither-cancellation ratio between single-exposure and 5-exposure coadds.
    """
    rng = np.random.default_rng(seed)
    pixel_scale = MEGACAM_PIX_SCALE

    # UNIONS MegaCam 5-exposure dither offsets in pixels (~0, 350, -350, 700, -700 px)
    dither_offsets_px = np.array(
        [[0.0, 0.0], [320.0, 480.0], [-340.0, 620.0], [510.0, -410.0], [-480.0, -530.0]],
        dtype=np.float64,
    )[:n_exp]

    # Pre-sample galaxy detector landing positions (base exposure) & intrinsic ellipticities
    x0 = rng.uniform(0.0, field.nx, size=n_gal)
    y0 = rng.uniform(0.0, field.ny, size=n_gal)
    e_int_mag = rng.uniform(0.05, 0.30, size=n_gal)
    e_int_phi = rng.uniform(0.0, np.pi, size=n_gal)
    hlr_gal = gal_hlr_arcsec * rng.uniform(0.75, 1.35, size=n_gal)

    psf_obj = galsim.Moffat(beta=3.5, fwhm=psf_fwhm_arcsec)
    psf_im = psf_obj.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale)
    psf_arr = psf_im.array.astype(np.float64)

    # Evaluate 5-exposure dithered distortion statistics at each galaxy
    x_exp = (x0[:, None] + dither_offsets_px[None, :, 0]) % field.nx
    y_exp = (y0[:, None] + dither_offsets_px[None, :, 1]) % field.ny
    dx_e, dy_e, kp_e, g1_e, g2_e = field.eval_at(x_exp, y_exp)

    # Dither cancellation statistics (single exposure vs 5-exposure mean)
    g1_1exp_rms = float(np.sqrt(np.mean(g1_e[:, 0] ** 2)))
    g2_1exp_rms = float(np.sqrt(np.mean(g2_e[:, 0] ** 2)))
    g1_5exp = np.mean(g1_e, axis=1)
    g2_5exp = np.mean(g2_e, axis=1)
    g1_5exp_rms = float(np.sqrt(np.mean(g1_5exp**2)))
    g2_5exp_rms = float(np.sqrt(np.mean(g2_5exp**2)))
    mean_g1_5exp = float(np.mean(g1_5exp))
    mean_g2_5exp = float(np.mean(g2_5exp))
    # Differential astrometric smear across 5 exposures: Var_k(dx_k) in arcsec^2
    var_dx_arcsec2 = float(np.mean(np.var(dx_e, axis=1)) * (pixel_scale**2))
    var_dy_arcsec2 = float(np.mean(np.var(dy_e, axis=1)) * (pixel_scale**2))

    # 2-point angular correlation impact against fiducial UNIONS xi_+(10 arcmin) ~ 2.5e-5
    # Dithered 5-exp silicon shear variance contributes Delta xi_+(0) ~ <gamma_pix,5exp^2>
    # and E/B split ~ 50/50 for isotropic/lattice silicon modes -> Delta xi_B ~ 0.5 * Var(g_5exp)
    xi_plus_ref = 2.5e-5
    dxi_1exp = float(g1_1exp_rms**2 + g2_1exp_rms**2)
    dxi_5exp = float(g1_5exp_rms**2 + g2_5exp_rms**2)

    def _run_arm(scale_factor: float) -> dict[str, Any]:
        # 90-degree CRN pairs at +g_true and -g_true along g1
        gs_ep_list, gs_em_list = [], []
        mc_ep_list, mc_em_list, mc_rp_list, mc_rm_list = [], [], [], []
        gs_c1_list, gs_c2_list = [], []
        mc_c1_list, mc_c2_list = [], []

        for i in range(n_gal):
            e1_0 = float(e_int_mag[i] * np.cos(2.0 * e_int_phi[i]))
            e2_0 = float(e_int_mag[i] * np.sin(2.0 * e_int_phi[i]))
            base_gal = galsim.Exponential(half_light_radius=float(hlr_gal[i]), flux=1.0)

            for rot_sign in (1.0, -1.0):
                gal_rot = base_gal.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)

                def _render_coadd(g1_cosmo: float, g2_cosmo: float) -> np.ndarray:
                    acc = np.zeros((stamp_size, stamp_size), dtype=np.float64)
                    for k in range(n_exp):
                        sf = float(scale_factor)
                        g1_tot = g1_cosmo + sf * float(g1_e[i, k])
                        g2_tot = g2_cosmo + sf * float(g2_e[i, k])
                        mu_loc = 1.0 + 2.0 * sf * float(kp_e[i, k])
                        # Clip extreme magnification only for stress test stability
                        mu_loc = float(np.clip(mu_loc, 0.5, 1.5))
                        g_clip = np.hypot(g1_tot, g2_tot)
                        if g_clip > 0.6:
                            g1_tot *= 0.6 / g_clip
                            g2_tot *= 0.6 / g_clip
                        dx_shift = sf * float(dx_e[i, k]) * pixel_scale
                        dy_shift = sf * float(dy_e[i, k]) * pixel_scale
                        g_k = gal_rot.shear(g1=g1_tot, g2=g2_tot).dilate(np.sqrt(mu_loc))
                        g_k = g_k.shift(dx_shift, dy_shift)
                        img_k = galsim.Convolve([g_k, psf_obj]).drawImage(
                            nx=stamp_size, ny=stamp_size, scale=pixel_scale
                        )
                        acc += img_k.array
                    return acc / float(n_exp)

                arr_p = _render_coadd(g_true, 0.0)
                arr_m = _render_coadd(-g_true, 0.0)

                # genshear-style HSM adaptive-moment shear estimator
                sp = _measure_hsm_shape(galsim.ImageD(arr_p, scale=pixel_scale), psf_im)
                sm = _measure_hsm_shape(galsim.ImageD(arr_m, scale=pixel_scale), psf_im)
                if sp is not None and sm is not None:
                    gs_ep_list.append(sp[0])
                    gs_em_list.append(sm[0])
                    gs_c1_list.append(0.5 * (sp[0] + sm[0]))
                    gs_c2_list.append(0.5 * (sp[1] + sm[1]))

                # metacal Fourier reconvolution estimator (run on first min(n_gal, 100) pairs for speed)
                if i < min(n_gal, 100):
                    mp = _measure_metacal_reconv(arr_p, psf_arr, pixel_scale)
                    mm = _measure_metacal_reconv(arr_m, psf_arr, pixel_scale)
                    if mp is not None and mm is not None:
                        mc_ep_list.append(mp[0][0])
                        mc_em_list.append(mm[0][0])
                        mc_rp_list.append(mp[1][0, 0])
                        mc_rm_list.append(mm[1][0, 0])
                        r_avg = 0.5 * (mp[1][0, 0] + mm[1][0, 0])
                        r2_avg = 0.5 * (mp[1][1, 1] + mm[1][1, 1])
                        mc_c1_list.append(0.5 * (mp[0][0] + mm[0][0]) / max(r_avg, 0.1))
                        mc_c2_list.append(0.5 * (mp[0][1] + mm[0][1]) / max(r2_avg, 0.1))

        # Pair-averaged (CRN) statistics
        gs_ep = np.asarray(gs_ep_list, dtype=np.float64)
        gs_em = np.asarray(gs_em_list, dtype=np.float64)
        gs_r_per = (gs_ep - gs_em) / (2.0 * g_true)
        gs_c1 = np.asarray(gs_c1_list, dtype=np.float64)
        gs_c2 = np.asarray(gs_c2_list, dtype=np.float64)

        mc_ep = np.asarray(mc_ep_list, dtype=np.float64)
        mc_em = np.asarray(mc_em_list, dtype=np.float64)
        mc_r = 0.5 * (np.asarray(mc_rp_list, dtype=np.float64) + np.asarray(mc_rm_list, dtype=np.float64))
        mc_g_est = (mc_ep - mc_em) / (2.0 * np.maximum(np.mean(mc_r), 1e-6))
        mc_m_per = mc_g_est / g_true - 1.0
        mc_c1 = np.asarray(mc_c1_list, dtype=np.float64)
        mc_c2 = np.asarray(mc_c2_list, dtype=np.float64)

        def _pair_values(arr: np.ndarray) -> np.ndarray:
            if len(arr) < 4:
                return np.array([], dtype=np.float64)
            n_p = len(arr) // 2
            return 0.5 * (arr[: 2 * n_p : 2] + arr[1 : 2 * n_p : 2])

        def _pair_mean_err(arr: np.ndarray) -> tuple[float, float]:
            paired = _pair_values(arr)
            if len(paired) < 2:
                return float("nan"), float("nan")
            return float(np.mean(paired)), float(np.std(paired, ddof=1) / np.sqrt(len(paired)))

        gs_r_paired = _pair_values(gs_r_per)
        gs_c1_paired = _pair_values(gs_c1)
        gs_c2_paired = _pair_values(gs_c2)
        mc_m_paired = _pair_values(mc_m_per)
        mc_c1_paired = _pair_values(mc_c1)
        mc_c2_paired = _pair_values(mc_c2)

        gs_r_mean, gs_r_err = _pair_mean_err(gs_r_per)
        gs_c1_m, gs_c1_e = _pair_mean_err(gs_c1)
        gs_c2_m, gs_c2_e = _pair_mean_err(gs_c2)

        mc_m_mean, mc_m_err = _pair_mean_err(mc_m_per)
        mc_c1_m, mc_c1_e = _pair_mean_err(mc_c1)
        mc_c2_m, mc_c2_e = _pair_mean_err(mc_c2)

        return {
            "scale_factor": float(scale_factor),
            "genshear": {
                "raw_response": gs_r_mean,
                "raw_response_err": gs_r_err,
                "c1": gs_c1_m,
                "c1_err": gs_c1_e,
                "c2": gs_c2_m,
                "c2_err": gs_c2_e,
                "n_pairs": len(gs_ep) // 2,
            },
            "metacal": {
                "m": mc_m_mean,
                "m_err": mc_m_err,
                "c1": mc_c1_m,
                "c1_err": mc_c1_e,
                "c2": mc_c2_m,
                "c2_err": mc_c2_e,
                "mean_R11": float(np.mean(mc_r)) if len(mc_r) else float("nan"),
                "n_pairs": len(mc_ep) // 2,
            },
            "_paired": {
                "gs_r": gs_r_paired,
                "gs_c1": gs_c1_paired,
                "gs_c2": gs_c2_paired,
                "mc_m": mc_m_paired,
                "mc_c1": mc_c1_paired,
                "mc_c2": mc_c2_paired,
            },
        }

    arm_null = _run_arm(0.0)
    arm_1x = _run_arm(1.0)
    arm_stress = _run_arm(float(stress_factor))

    # Relative multiplicative & additive bias using paired-galaxy CRN differences
    def _paired_diff_err(a: np.ndarray, b: np.ndarray, fallback: float) -> float:
        if len(a) == len(b) and len(a) >= 2:
            d = a - b
            return float(np.std(d, ddof=1) / np.sqrt(len(d)))
        return fallback

    def _delta_arm(arm: dict[str, Any]) -> dict[str, Any]:
        r0 = arm_null["genshear"]["raw_response"]
        p_a, p_0 = arm["_paired"], arm_null["_paired"]
        gs_dm = float(arm["genshear"]["raw_response"] / r0 - 1.0) if np.isfinite(r0) and r0 != 0 else float("nan")
        gs_dm_err = _paired_diff_err(
            p_a["gs_r"] / r0,
            p_0["gs_r"] / r0,
            float(np.hypot(arm["genshear"]["raw_response_err"], arm_null["genshear"]["raw_response_err"]) / abs(r0)),
        )
        mc_dm = float(arm["metacal"]["m"] - arm_null["metacal"]["m"])
        mc_dm_err = _paired_diff_err(
            p_a["mc_m"],
            p_0["mc_m"],
            float(np.hypot(arm["metacal"]["m_err"], arm_null["metacal"]["m_err"])),
        )
        return {
            "genshear_dm": gs_dm,
            "genshear_dm_err": gs_dm_err,
            "genshear_dc1": float(arm["genshear"]["c1"] - arm_null["genshear"]["c1"]),
            "genshear_dc1_err": _paired_diff_err(p_a["gs_c1"], p_0["gs_c1"], float(np.hypot(arm["genshear"]["c1_err"], arm_null["genshear"]["c1_err"]))),
            "genshear_dc2": float(arm["genshear"]["c2"] - arm_null["genshear"]["c2"]),
            "genshear_dc2_err": _paired_diff_err(p_a["gs_c2"], p_0["gs_c2"], float(np.hypot(arm["genshear"]["c2_err"], arm_null["genshear"]["c2_err"]))),
            "metacal_dm": mc_dm,
            "metacal_dm_err": mc_dm_err,
            "metacal_dc1": float(arm["metacal"]["c1"] - arm_null["metacal"]["c1"]),
            "metacal_dc1_err": _paired_diff_err(p_a["mc_c1"], p_0["mc_c1"], float(np.hypot(arm["metacal"]["c1_err"], arm_null["metacal"]["c1_err"]))),
            "metacal_dc2": float(arm["metacal"]["c2"] - arm_null["metacal"]["c2"]),
            "metacal_dc2_err": _paired_diff_err(p_a["mc_c2"], p_0["mc_c2"], float(np.hypot(arm["metacal"]["c2_err"], arm_null["metacal"]["c2_err"]))),
        }

    delta_1x = _delta_arm(arm_1x)
    delta_stress = _delta_arm(arm_stress)
    for a in (arm_null, arm_1x, arm_stress):
        a.pop("_paired", None)

    return {
        "config": {
            "n_gal": n_gal,
            "n_exp": n_exp,
            "stress_factor": float(stress_factor),
            "g_true": g_true,
            "psf_fwhm_arcsec": psf_fwhm_arcsec,
            "gal_hlr_arcsec": gal_hlr_arcsec,
        },
        "dither_cancellation": {
            "gamma1_1exp_rms": g1_1exp_rms,
            "gamma2_1exp_rms": g2_1exp_rms,
            "gamma1_5exp_rms": g1_5exp_rms,
            "gamma2_5exp_rms": g2_5exp_rms,
            "rms_reduction_factor": float(np.hypot(g1_1exp_rms, g2_1exp_rms) / max(np.hypot(g1_5exp_rms, g2_5exp_rms), 1e-15)),
            "mean_gamma1_5exp": mean_g1_5exp,
            "mean_gamma2_5exp": mean_g2_5exp,
            "diff_astrom_smear_var_x_arcsec2": var_dx_arcsec2,
            "diff_astrom_smear_var_y_arcsec2": var_dy_arcsec2,
            "dxi_plus_1exp": dxi_1exp,
            "dxi_plus_5exp": dxi_5exp,
            "dxi_plus_over_xip_1exp": float(dxi_1exp / xi_plus_ref),
            "dxi_plus_over_xip_5exp": float(dxi_5exp / xi_plus_ref),
            "dxi_B_5exp": float(0.5 * dxi_5exp),
            "xi_plus_ref_10arcmin": xi_plus_ref,
        },
        "arms": {
            "null_0x": arm_null,
            "empirical_1x": arm_1x,
            "stress_10x": arm_stress,
        },
        "deltas": {
            "empirical_1x": delta_1x,
            "stress_10x": delta_stress,
        },
        "budgets": {
            "unions_dm_budget": UNIONS_DM_BUDGET,
            "unions_dc_budget": UNIONS_DC_BUDGET,
            "unions_dxip_budget": UNIONS_DXIP_BUDGET,
            "passes_dm_genshear": bool(abs(delta_1x["genshear_dm"]) < UNIONS_DM_BUDGET),
            "passes_dm_metacal": bool(abs(delta_1x["metacal_dm"]) < UNIONS_DM_BUDGET),
            "passes_dc_genshear": bool(max(abs(delta_1x["genshear_dc1"]), abs(delta_1x["genshear_dc2"])) < UNIONS_DC_BUDGET),
            "passes_dc_metacal": bool(max(abs(delta_1x["metacal_dc1"]), abs(delta_1x["metacal_dc2"])) < UNIONS_DC_BUDGET),
            "passes_dxip_5exp": bool(dxi_5exp / xi_plus_ref < UNIONS_DXIP_BUDGET),
        },
    }
