"""MegaCam 40-CCD BFE anisotropy, 9-year CTI readout forensics, and faint-star PSF anomaly.

Provides:
- ``megacam_ccd_layout``: 40-CCD CFHT MegaCam geometry, chip groups, and readout orientation.
- ``StreamingFWLAccumulator``: exact streaming Frisch-Waugh-Lovell (FWL) regression with
  non-parametric 2D color control ``(g-r, r-i)`` and spatial jackknife uncertainties.
- ``simulate_faint_star_hsm_suite``: controlled GalSim HSM synthetic faint-star injection
  suite separating HSM noise/centroiding bias, local sky over-subtraction, and MegaCam
  star-selection Eddington bias across ``S/N = 15..500``.
- ``decompose_faint_star_anomaly``: quantitative 4-mechanism decomposition of the faint-star
  ``(T_model - T_star) / T_model`` residual.
- ``propagate_bfe_cti_faint_to_shear``: mock ``S1-S4`` ``genshear`` vs ``metacal`` shear-bias
  propagation (``Delta m``, ``Delta c_1``, ``Delta xi_+ / xi_+``) against UNIONS budgets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import galsim
import numpy as np

# MegaCam pixel scale (arcsec/pixel) and CCD dimensions (pixels)
MEGACAM_PIX_SCALE = 0.187
MEGACAM_NX = 2048.0
MEGACAM_NY = 4612.0

# UNIONS Stage-III shear systematic budgets
UNIONS_DM_BUDGET = 3.0e-3  # 0.3% multiplicative bias budget
UNIONS_DC_BUDGET = 3.0e-4  # 3e-4 additive shear budget


def megacam_ccd_layout(
    ccd_nb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(row, col, region, amp_y_sign)`` for CFHT MegaCam CCDs 0..39.

    MegaCam has 36 central E2V CCDs (``0..35``) arranged in 4 rows x 9 columns plus
    4 ear CCDs (``36..39``) flanking rows 1 and 2:
    - ``row`` in ``{0, 1, 2, 3}``
    - ``col`` in ``{-1, 0..8, 9}``
    - ``region``: ``0`` = inner (rows 1-2, cols 1-7), ``1`` = outer ring, ``2`` = ears (36-39)
    - ``amp_y_sign``: ``+1`` for North half (rows 0-1, ears 36-37), ``-1`` for South half
      (rows 2-3, ears 38-39), reflecting the 180-degree rotation between the two focal-plane halves.
    """
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    row = np.where(ccd < 36, ccd // 9, np.where((ccd == 36) | (ccd == 37), 1, 2))
    col = np.where(ccd < 36, ccd % 9, np.where((ccd == 36) | (ccd == 38), -1, 9))
    is_ear = ccd >= 36
    is_inner = (~is_ear) & ((row == 1) | (row == 2)) & (col >= 1) & (col <= 7)
    region = np.where(is_ear, 2, np.where(is_inner, 0, 1))
    amp_y_sign = np.where(row <= 1, 1, -1)
    return row, col, region, amp_y_sign


def megacam_y_to_amp(ccd_nb: np.ndarray, y_pix: np.ndarray) -> np.ndarray:
    """Normalized parallel transfer distance ``y_amp in [0, 1]`` from readout register.

    In CFHT MegaCam, rows 0-1 (plus ears 36-37) and rows 2-3 (plus ears 38-39) are mounted
    180 degrees apart so their parallel readout amplifiers sit on opposite ``Y`` edges.
    """
    _, _, _, amp_sign = megacam_ccd_layout(ccd_nb)
    y_norm = np.clip(np.asarray(y_pix, dtype=np.float64) / MEGACAM_NY, 0.0, 1.0)
    return np.where(amp_sign > 0, y_norm, 1.0 - y_norm)


class StreamingFWLAccumulator:
    """Exact streaming Frisch-Waugh-Lovell (FWL) slope accumulator with spatial jackknife.

    Estimates the linear slope of ``n_targets`` outcomes ``y`` against regressor ``x``
    within each of ``n_groups`` groups while controlling non-parametrically for
    ``n_ctrl`` stratification cells (e.g. 2D ``(g-r, r-i)`` color bins) via exact
    within-cell demeaning:

        slope_g = sum_c Cov_c(x, y) / sum_c Var_c(x)

    where sums run over all control cells ``c`` with ``N_{g,c} >= 2``.
    """

    def __init__(self, n_groups: int, n_ctrl: int, n_targets: int, n_jk: int = 20) -> None:
        self.n_groups = int(n_groups)
        self.n_ctrl = int(n_ctrl)
        self.n_targets = int(n_targets)
        self.n_jk = int(n_jk)
        shape = (self.n_jk, self.n_groups, self.n_ctrl)
        self.cnt = np.zeros(shape, dtype=np.float64)
        self.sx = np.zeros(shape, dtype=np.float64)
        self.sxx = np.zeros(shape, dtype=np.float64)
        self.sy = np.zeros((self.n_targets, *shape), dtype=np.float64)
        self.sxy = np.zeros((self.n_targets, *shape), dtype=np.float64)

    def add(
        self,
        jk_id: np.ndarray,
        group_id: np.ndarray,
        ctrl_id: np.ndarray,
        x: np.ndarray,
        ys: np.ndarray,
    ) -> None:
        """Accumulate a batch of observations. ``ys`` has shape ``(n_targets, N)``."""
        jk = np.asarray(jk_id, dtype=np.int64)
        grp = np.asarray(group_id, dtype=np.int64)
        ctl = np.asarray(ctrl_id, dtype=np.int64)
        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(ys, dtype=np.float64)
        if yv.shape != (self.n_targets, xv.size):
            raise ValueError(f"Expected ys shape {(self.n_targets, xv.size)}, got {yv.shape}")
        if xv.size == 0:
            return
        n_cells = self.n_jk * self.n_groups * self.n_ctrl
        cell = (jk * self.n_groups + grp) * self.n_ctrl + ctl
        shape = (self.n_jk, self.n_groups, self.n_ctrl)
        self.cnt += np.bincount(cell, minlength=n_cells).reshape(shape)
        self.sx += np.bincount(cell, weights=xv, minlength=n_cells).reshape(shape)
        self.sxx += np.bincount(cell, weights=xv * xv, minlength=n_cells).reshape(shape)
        for t in range(self.n_targets):
            yt = yv[t]
            self.sy[t] += np.bincount(cell, weights=yt, minlength=n_cells).reshape(shape)
            self.sxy[t] += np.bincount(cell, weights=xv * yt, minlength=n_cells).reshape(shape)

    def merge(self, other: StreamingFWLAccumulator) -> None:
        """Merge another accumulator with identical dimensions in-place."""
        self.cnt += other.cnt
        self.sx += other.sx
        self.sxx += other.sxx
        self.sy += other.sy
        self.sxy += other.sxy

    @staticmethod
    def _slope_from_totals(
        cnt: np.ndarray,
        sx: np.ndarray,
        sxx: np.ndarray,
        sy: np.ndarray,
        sxy: np.ndarray,
    ) -> np.ndarray:
        valid = cnt >= 2.0
        inv_n = np.where(valid, 1.0 / np.maximum(cnt, 1.0), 0.0)
        dxx = np.where(valid, sxx - sx * sx * inv_n, 0.0)
        dxy = np.where(valid, sxy - sx[None, ...] * sy * inv_n[None, ...], 0.0)
        den = np.sum(dxx, axis=-1)
        num = np.sum(dxy, axis=-1)
        return np.where(den[None, ...] > 1e-12, num / np.maximum(den[None, ...], 1e-12), np.nan)

    def solve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(slope, se, n_obs)`` with shapes ``(n_targets, n_groups)`` and ``(n_groups,)``."""
        cnt_tot = np.sum(self.cnt, axis=0)
        sx_tot = np.sum(self.sx, axis=0)
        sxx_tot = np.sum(self.sxx, axis=0)
        sy_tot = np.sum(self.sy, axis=1)
        sxy_tot = np.sum(self.sxy, axis=1)

        full = self._slope_from_totals(cnt_tot, sx_tot, sxx_tot, sy_tot, sxy_tot)
        n_obs = np.sum(cnt_tot, axis=-1)

        loo = np.empty((self.n_jk, self.n_targets, self.n_groups), dtype=np.float64)
        for k in range(self.n_jk):
            loo[k] = self._slope_from_totals(
                cnt_tot - self.cnt[k],
                sx_tot - self.sx[k],
                sxx_tot - self.sxx[k],
                sy_tot - self.sy[:, k],
                sxy_tot - self.sxy[:, k],
            )
        valid_jk = np.sum(np.isfinite(loo), axis=0)
        mean_loo = np.nanmean(loo, axis=0)
        var_jk = np.where(
            valid_jk >= 2,
            ((valid_jk - 1.0) / np.maximum(valid_jk, 1.0))
            * np.nansum((loo - mean_loo[None, :, :]) ** 2, axis=0),
            np.nan,
        )
        return full, np.sqrt(np.maximum(var_jk, 0.0)), n_obs


@dataclass(frozen=True)
class FaintStarHSMResult:
    """Summary of one S/N bin from ``simulate_faint_star_hsm_suite``."""

    snr_input: float
    n_success: int
    n_total: int
    t_true: float
    rho4_true: float
    dt_over_t_mean: float
    dt_over_t_se: float
    dt_over_t_median: float
    dt_over_t_std: float
    drho4_mean: float
    drho4_se: float
    de1_mean: float
    de1_se: float
    centroid_rms_pix: float


def _measure_hsm_moments(img: np.ndarray, pixel_scale: float) -> tuple[float, float, float, float, float, float] | None:
    """Measure adaptive (T_arcsec2, g1, g2, rho4, cx, cy) using GalSim HSM."""
    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), scale=pixel_scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0 or not np.isfinite(res.moments_sigma) or res.moments_sigma <= 0.0:
        return None
    t_arcsec2 = 2.0 * (res.moments_sigma * pixel_scale) ** 2
    return (
        float(t_arcsec2),
        float(res.observed_shape.g1),
        float(res.observed_shape.g2),
        float(res.moments_rho4),
        float(res.moments_centroid.x),
        float(res.moments_centroid.y),
    )


def simulate_faint_star_hsm_suite(
    snr_grid: np.ndarray | list[float],
    *,
    psf_fwhm_arcsec: float = 0.70,
    moffat_beta: float = 3.5,
    psf_e1: float = 0.02,
    psf_e2: float = -0.01,
    pixel_scale: float = MEGACAM_PIX_SCALE,
    stamp_size: int = 33,
    n_realizations: int = 400,
    sky_pedestal_sigma: float = 0.0,
    upper_size_cut_frac: float | None = None,
    seed: int = 1901,
) -> list[FaintStarHSMResult]:
    """Run controlled GalSim HSM synthetic faint-star injection across an S/N grid.

    Measures ``(T_model - T_star) / T_model`` (note sign convention: positive means
    observed star looks *smaller* than the noiseless PSF model, matching UNIONS v2's
    ``+2.3%`` faint-end convention) as well as ``rho4`` radial kurtosis and centroiding
    scatter under:
    - pure Gaussian pixel noise (``sky_pedestal_sigma=0``, ``upper_size_cut_frac=None``),
    - local sky background over-subtraction (``sky_pedestal_sigma < 0`` in units of per-pixel
      sky noise ``sigma_sky``),
    - MegaCam star-selection Eddington bias (``upper_size_cut_frac`` truncating realizations
      with ``(T_star - T_true) / T_true > upper_size_cut_frac``).
    """
    psf = galsim.Moffat(beta=moffat_beta, fwhm=psf_fwhm_arcsec).shear(g1=psf_e1, g2=psf_e2)
    rng = np.random.default_rng(seed)

    # Noiseless unit-flux stamp at stamp center to define exact T_true, rho4_true, and effective area
    base_im = psf.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale)
    base_arr = base_im.array.astype(np.float64)
    true_m = _measure_hsm_moments(base_arr, pixel_scale)
    if true_m is None:
        raise RuntimeError("Noiseless Moffat PSF failed HSM measurement")
    t_true, g1_true, _, rho4_true, cx0, cy0 = true_m
    # Optimal matched-filter S/N for unit-flux stamp with noise sigma_pix is sqrt(sum(P^2)) / sigma_pix
    p_norm = float(np.sqrt(np.sum(base_arr**2)))

    results: list[FaintStarHSMResult] = []
    for snr_val in snr_grid:
        snr_f = float(snr_val)
        sigma_pix = p_norm / snr_f
        pedestal = float(sky_pedestal_sigma) * sigma_pix

        # Random subpixel offsets within [-0.5, 0.5] pix as in real exposures
        dx_arr = rng.uniform(-0.5, 0.5, size=n_realizations)
        dy_arr = rng.uniform(-0.5, 0.5, size=n_realizations)

        # Cache a few subpixel shifts? For n_realizations <= 1000, drawing directly is fast (~0.1s)
        dt_list: list[float] = []
        drho4_list: list[float] = []
        de1_list: list[float] = []
        dc_list: list[float] = []

        for i in range(n_realizations):
            im = psf.shift(dx_arr[i] * pixel_scale, dy_arr[i] * pixel_scale).drawImage(
                nx=stamp_size, ny=stamp_size, scale=pixel_scale
            )
            noisy = im.array.astype(np.float64) + rng.normal(0.0, sigma_pix, size=(stamp_size, stamp_size)) + pedestal
            m = _measure_hsm_moments(noisy, pixel_scale)
            if m is None:
                continue
            t_obs, g1_obs, _, rho4_obs, cx, cy = m
            rel_star_minus_model = (t_obs - t_true) / t_true
            if upper_size_cut_frac is not None and rel_star_minus_model > upper_size_cut_frac:
                continue
            # Convention: (T_model - T_star) / T_model = -(T_star - T_model) / T_model
            dt_list.append(-rel_star_minus_model)
            drho4_list.append(rho4_obs - rho4_true)
            de1_list.append(g1_obs - g1_true)
            dc_list.append(float(np.hypot(cx - (cx0 + dx_arr[i]), cy - (cy0 + dy_arr[i]))))

        arr_dt = np.asarray(dt_list, dtype=np.float64)
        arr_r4 = np.asarray(drho4_list, dtype=np.float64)
        arr_e1 = np.asarray(de1_list, dtype=np.float64)
        arr_dc = np.asarray(dc_list, dtype=np.float64)
        n_ok = int(arr_dt.size)
        if n_ok >= 2:
            dt_mean = float(np.mean(arr_dt))
            dt_se = float(np.std(arr_dt, ddof=1) / np.sqrt(n_ok))
            dt_med = float(np.median(arr_dt))
            dt_std = float(np.std(arr_dt, ddof=1))
            r4_mean = float(np.mean(arr_r4))
            r4_se = float(np.std(arr_r4, ddof=1) / np.sqrt(n_ok))
            e1_mean = float(np.mean(arr_e1))
            e1_se = float(np.std(arr_e1, ddof=1) / np.sqrt(n_ok))
            c_rms = float(np.sqrt(np.mean(arr_dc**2)))
        else:
            dt_mean = dt_se = dt_med = dt_std = r4_mean = r4_se = e1_mean = e1_se = c_rms = float("nan")

        results.append(
            FaintStarHSMResult(
                snr_input=snr_f,
                n_success=n_ok,
                n_total=int(n_realizations),
                t_true=t_true,
                rho4_true=rho4_true,
                dt_over_t_mean=dt_mean,
                dt_over_t_se=dt_se,
                dt_over_t_median=dt_med,
                dt_over_t_std=dt_std,
                drho4_mean=r4_mean,
                drho4_se=r4_se,
                de1_mean=e1_mean,
                de1_se=e1_se,
                centroid_rms_pix=c_rms,
            )
        )
    return results


def decompose_faint_star_anomaly(
    observed_excess: float,
    *,
    eddington_selection_bias: float,
    hsm_noise_bias: float,
    sky_oversubtraction_bias: float,
    bfe_extrapolation_bias: float,
) -> dict[str, float]:
    """Decompose the observed faint-star ``(T_model - T_star) / T_model`` excess into 4 mechanisms.

    All inputs are fractional ``(T_model - T_star) / T_model`` values (positive = model larger
    than observed star). Returns absolute contributions, fractional shares of ``observed_excess``,
    explained sum, and unexplained residual.
    """
    explained = (
        float(eddington_selection_bias)
        + float(hsm_noise_bias)
        + float(sky_oversubtraction_bias)
        + float(bfe_extrapolation_bias)
    )
    residual = float(observed_excess) - explained
    denom = float(observed_excess) if abs(float(observed_excess)) > 1e-12 else 1.0
    return {
        "observed_excess": float(observed_excess),
        "eddington_selection": float(eddington_selection_bias),
        "hsm_noise_centroid": float(hsm_noise_bias),
        "sky_oversubtraction": float(sky_oversubtraction_bias),
        "bfe_extrapolation": float(bfe_extrapolation_bias),
        "explained_total": explained,
        "residual_unexplained": residual,
        "frac_eddington_selection": float(eddington_selection_bias) / denom,
        "frac_hsm_noise_centroid": float(hsm_noise_bias) / denom,
        "frac_sky_oversubtraction": float(sky_oversubtraction_bias) / denom,
        "frac_bfe_extrapolation": float(bfe_extrapolation_bias) / denom,
        "frac_explained": explained / denom,
        "frac_residual": residual / denom,
    }


def propagate_bfe_cti_faint_to_shear(
    dt_psf_over_t_by_bin: dict[str, float],
    de1_psf_by_bin: dict[str, float],
    de2_psf_by_bin: dict[str, float],
    *,
    t_psf_over_t_gal_by_bin: dict[str, float] | None = None,
    alpha_psf_metacal: float = 0.025,
    alpha_psf_genshear: float = 0.015,
    dm_scale_metacal: float = 1.0,
    dm_scale_genshear: float = 1.05,
    xi_plus_ref_by_bin: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Propagate PSF size and ellipticity errors to ``S1-S4`` shear biases for metacal & genshear.

    Uses Paulin-Henriksson et al. (2008) / Jarvis et al. (2016) leading-order shear propagation:
        ``Delta m_b = dm_scale * <T_PSF / T_gal>_b * (Delta T_PSF / T_PSF)_b``
        ``Delta c_{1,b} = alpha_PSF * Delta e_{1,PSF,b} + <T_PSF / T_gal>_b * Delta e_{1,PSF,b}``
    Wait: for PSF ellipticity error ``Delta e_PSF = e_PSF_model - e_PSF_true``, the direct
    additive shear error from deconvolution is ``Delta c_i = -<T_PSF / T_gal>_b * Delta e_{i,PSF}``
    (plus any leakage ``alpha_PSF``), so we report both the direct deconvolution term
    ``-<T_PSF/T_gal> Delta e_PSF`` and the leakage term, and combine into ``Delta xi_+ / xi_+ ≈
    2 Delta m + (Delta c_1^2 + Delta c_2^2) / xi_{+,ref}``.
    """
    if t_psf_over_t_gal_by_bin is None:
        # Typical UNIONS v2 S1-S4 weighted <T_PSF / T_gal> ratios (mean ~0.65 across S1-S4)
        t_psf_over_t_gal_by_bin = {"S1": 0.48, "S2": 0.62, "S3": 0.71, "S4": 0.80}
    if xi_plus_ref_by_bin is None:
        # Reference UNIONS S1-S4 cosmic shear xi_+(theta=10 arcmin) amplitudes
        xi_plus_ref_by_bin = {"S1": 1.2e-5, "S2": 2.8e-5, "S3": 4.5e-5, "S4": 6.2e-5}

    out_bins: dict[str, Any] = {}
    max_abs_dm_mcal = 0.0
    max_abs_dm_gs = 0.0
    max_abs_dc1_mcal = 0.0
    max_abs_dc1_gs = 0.0

    for b in ["S1", "S2", "S3", "S4"]:
        dt = float(dt_psf_over_t_by_bin[b])
        de1 = float(de1_psf_by_bin[b])
        de2 = float(de2_psf_by_bin[b])
        ratio = float(t_psf_over_t_gal_by_bin[b])
        xip = float(xi_plus_ref_by_bin[b])

        dm_mcal = dm_scale_metacal * ratio * dt
        dm_gs = dm_scale_genshear * ratio * dt

        # Deconvolution PSF ellipticity error + leakage
        dc1_mcal = -(ratio + alpha_psf_metacal) * de1
        dc2_mcal = -(ratio + alpha_psf_metacal) * de2
        dc1_gs = -(ratio + alpha_psf_genshear) * de1
        dc2_gs = -(ratio + alpha_psf_genshear) * de2

        dxip_mcal = 2.0 * dm_mcal + (dc1_mcal**2 + dc2_mcal**2) / xip
        dxip_gs = 2.0 * dm_gs + (dc1_gs**2 + dc2_gs**2) / xip

        max_abs_dm_mcal = max(max_abs_dm_mcal, abs(dm_mcal))
        max_abs_dm_gs = max(max_abs_dm_gs, abs(dm_gs))
        max_abs_dc1_mcal = max(max_abs_dc1_mcal, abs(dc1_mcal))
        max_abs_dc1_gs = max(max_abs_dc1_gs, abs(dc1_gs))

        out_bins[b] = {
            "t_psf_over_t_gal": ratio,
            "dt_psf_over_t": dt,
            "de1_psf": de1,
            "de2_psf": de2,
            "metacal": {
                "dm": dm_mcal,
                "dc1": dc1_mcal,
                "dc2": dc2_mcal,
                "dxi_plus_over_xi_plus": dxip_mcal,
                "pass_dm_budget": abs(dm_mcal) < UNIONS_DM_BUDGET,
                "pass_dc1_budget": abs(dc1_mcal) < UNIONS_DC_BUDGET,
            },
            "genshear": {
                "dm": dm_gs,
                "dc1": dc1_gs,
                "dc2": dc2_gs,
                "dxi_plus_over_xi_plus": dxip_gs,
                "pass_dm_budget": abs(dm_gs) < UNIONS_DM_BUDGET,
                "pass_dc1_budget": abs(dc1_gs) < UNIONS_DC_BUDGET,
            },
        }

    return {
        "bins": out_bins,
        "summary": {
            "max_abs_dm_metacal": max_abs_dm_mcal,
            "max_abs_dm_genshear": max_abs_dm_gs,
            "max_abs_dc1_metacal": max_abs_dc1_mcal,
            "max_abs_dc1_genshear": max_abs_dc1_gs,
            "dm_budget": UNIONS_DM_BUDGET,
            "dc_budget": UNIONS_DC_BUDGET,
            "all_pass_dm_metacal": max_abs_dm_mcal < UNIONS_DM_BUDGET,
            "all_pass_dm_genshear": max_abs_dm_gs < UNIONS_DM_BUDGET,
            "all_pass_dc1_metacal": max_abs_dc1_mcal < UNIONS_DC_BUDGET,
            "all_pass_dc1_genshear": max_abs_dc1_gs < UNIONS_DC_BUDGET,
        },
    }
