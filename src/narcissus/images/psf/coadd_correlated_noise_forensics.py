"""UNIONS MegaCam coadd SWarp Lanczos-3 correlated sky noise and WCS shear forensics.

Provides reusable, tested utilities for:
1. Extracting strictly object-masked empty sky patches from real UNIONS CFIS MegaCam
   coadd tiles (with weight-uniformity and source-dilation guards) — ZERO real galaxy
   shear is ever loaded or measured.
2. Measuring the empirical 2D sky-noise power spectrum `P_noise(k_x, k_y)` (normalized
   in pixel-variance units so white noise has `P(k_x, k_y) == sigma_pix^2`), radial
   profile `P(k)`, pixel-pixel spatial autocorrelation `xi_noise(dx, dy)` for
   `dx, dy in [-max_lag, +max_lag]`, and directional anisotropy
   `e_noise = (P_x - P_y) / (P_x + P_y)` and `e_noise_2 = (P_+45 - P_-45) / (P_+45 + P_-45)`.
3. Computing the exact effective noise-variance ratio `sigma_eff^2 / sigma_white^2`
   weighted by Fourier-space `genshear` (`gs_0.4_smooth`) reconvolved moment kernels
   versus real-space `metacal` (`mcal_0.707`) Gaussian aperture kernels.
4. Computing local WCS tangent-plane Jacobian pixel scale and distortion shear
   `(g1_wcs, g2_wcs)` directly from coadd FITS WCS headers.
5. Synthesizing exact stationary correlated Gaussian noise realizations matching any
   empirical 2D `P_noise(k_x, k_y)` spectrum (both isotropic and anisotropic) at exact
   single-pixel or large-aperture variance, plus paired CRN bias & FoM comparison stats.

HARD BLINDING WALL: Strictly empty sky patches, coadd WCS headers, and injected mock
galaxies ONLY. Never loads, computes, logs, or plots real UNIONS galaxy shear (`e1`,
`e2`) or unblinded cosmology. Strictly Euclid DR1 MER/VIS morphology (zero Euclid Q1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from astropy.wcs import WCS
from scipy import ndimage

from narcissus.images.psf.coadd_boundary_forensics import MEGAMCAM_PIXEL_SCALE_ARCSEC

__all__ = [
    "EffectiveNoiseVarianceRatio",
    "NoisePowerAndACF",
    "WcsJacobianShearSummary",
    "compute_effective_noise_variance_ratio",
    "compute_paired_diff_and_fom",
    "compute_wcs_tangent_jacobian_shear",
    "extract_empty_sky_patches",
    "measure_2d_noise_power_and_acf",
    "resize_power_spectrum_2d",
    "synthesize_correlated_noise_batch",
    "synthesize_correlated_noise_field",
]


@dataclass(frozen=True)
class NoisePowerAndACF:
    """Empirical 2D sky-noise power spectrum and spatial autocorrelation summary."""

    n_patches: int
    patch_size: int
    sigma_pix: float
    sigma_pix_var: float
    kx: np.ndarray
    ky: np.ndarray
    p2d_ratio: np.ndarray
    k_radial_bins: np.ndarray
    p_radial_ratio: np.ndarray
    acf_lags: np.ndarray
    acf_2d: np.ndarray
    rho_10: float
    rho_01: float
    rho_11: float
    rho_m11: float
    rho_20: float
    rho_02: float
    p_lowk_ratio: float
    p_highk_ratio: float
    e_noise_1: float
    e_noise_2: float
    e_noise_1_midk: float
    e_noise_2_midk: float
    excess_kurtosis: float
    skewness: float


@dataclass(frozen=True)
class EffectiveNoiseVarianceRatio:
    """Effective noise variance ratio `sigma_eff^2 / sigma_white^2` inside estimator weights."""

    gs_moment_b_ratio: float
    gs_moment_a1_ratio: float
    gs_moment_a2_ratio: float
    gs_flux_ratio: float
    gs_aniso_a1_vs_a2: float
    mcal_aperture_ratio: float
    mcal_reconv_ratio: float
    mcal_aniso_x_vs_y: float
    p_lowk_ratio: float
    psf_fwhm_arcsec: float
    gs_size_arcsec: float
    mcal_sigma_arcsec: float


@dataclass(frozen=True)
class WcsJacobianShearSummary:
    """WCS tangent-plane Jacobian pixel scale and optical/projection shear across a tile."""

    crval1_deg: float
    crval2_deg: float
    pixel_scale_center_arcsec: float
    pixel_scale_rms_frac: float
    g1_center: float
    g2_center: float
    g1_corner_max_abs: float
    g2_corner_max_abs: float
    g_tot_corner_max: float
    kappa_corner_max_abs: float
    has_sip_or_pv: bool


def _robust_sigma(x: np.ndarray) -> float:
    """MAD-based Gaussian-consistent standard deviation."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 10:
        return float("nan")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return 1.4826 * mad


def extract_empty_sky_patches(
    image: np.ndarray,
    weight: np.ndarray,
    *,
    patch_size: int = 128,
    n_patches: int = 64,
    detect_sigma: float = 4.0,
    smooth_sigma_px: float = 1.5,
    dilate_radius_px: int = 7,
    min_source_pixels: int = 4,
    max_weight_rel_spread: float = 0.08,
    max_abs_pixel_sigma: float = 5.5,
    min_valid_weight_frac: float = 0.2,
    border_margin_px: int = 128,
    seed: int = 20261216,
    weight_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract strictly object-masked, uniform-weight empty sky patches from a coadd.

    Parameters
    ----------
    image : np.ndarray
        2D coadd science image `(ny, nx)`.
    weight : np.ndarray
        2D coadd inverse-variance weight map `(ny, nx)`.
    patch_size : int
        Square patch side length in pixels.
    n_patches : int
        Maximum number of non-overlapping empty sky patches to return.
    detect_sigma : float
        Threshold (in smoothed-sky sigma) above which pixels are flagged as sources.
    smooth_sigma_px : float
        Gaussian smoothing sigma (px) for conservative faint-source detection.
    dilate_radius_px : int
        Circular dilation radius (px) around every detected source or bad pixel.
    max_weight_rel_spread : float
        Maximum allowed `(w_max - w_min) / w_med` inside a patch to reject `N_exp` steps.
    max_abs_pixel_sigma : float
        Reject any patch containing a `|pix - med| > max_abs_pixel_sigma * sigma_tile` outlier.
    min_valid_weight_frac : float
        Minimum `w / w_tile_med` to exclude low-exposure edges.
    border_margin_px : int
        Tile border margin (px) excluded from patch centers.
    seed : int
        Deterministic RNG seed for candidate shuffling.
    weight_range : tuple[float, float] | None
        Optional `(w_lo, w_hi)` filter on patch median weight (e.g. to isolate `N_exp` tiers).

    Returns
    -------
    patches : np.ndarray
        Array of shape `(n_found, patch_size, patch_size)` (float64), each patch
        locally median-subtracted (plane-subtracted optional; constant background removed).
    meta : dict[str, Any]
        Diagnostic metadata: tile sky sigma, median weight, acceptance counts, patch centers,
        and per-patch local weight-map sigma `1 / sqrt(w_med)`.
    """
    img = np.asarray(image, dtype=np.float64)
    wgt = np.asarray(weight, dtype=np.float64)
    if img.shape != wgt.shape or img.ndim != 2:
        raise ValueError(f"image and weight must be matching 2D arrays, got {img.shape} vs {wgt.shape}")

    ny, nx = img.shape
    valid_w = np.isfinite(img) & np.isfinite(wgt) & (wgt > 0.0)
    if not np.any(valid_w):
        return np.empty((0, patch_size, patch_size), dtype=np.float64), {
            "n_found": 0,
            "tile_sigma_mad": float("nan"),
            "tile_median_weight": float("nan"),
        }

    w_med_tile = float(np.median(wgt[valid_w]))
    # Robust global sky level & sigma on a strided subsample for speed on 10k x 10k tiles
    stride = max(1, min(ny, nx) // 2000)
    sub_ok = valid_w[::stride, ::stride] & (wgt[::stride, ::stride] >= min_valid_weight_frac * w_med_tile)
    if np.sum(sub_ok) < 100:
        sub_ok = valid_w[::stride, ::stride]
    sky_med = float(np.median(img[::stride, ::stride][sub_ok]))
    sigma_tile = _robust_sigma(img[::stride, ::stride][sub_ok] - sky_med)
    if not (np.isfinite(sigma_tile) and sigma_tile > 0.0):
        return np.empty((0, patch_size, patch_size), dtype=np.float64), {
            "n_found": 0,
            "tile_sigma_mad": float("nan"),
            "tile_median_weight": w_med_tile,
        }

    # Build non-overlapping candidate grid
    y0_min = max(0, min(border_margin_px, ny - patch_size))
    x0_min = max(0, min(border_margin_px, nx - patch_size))
    y0_max = max(y0_min + 1, ny - border_margin_px - patch_size + 1)
    x0_max = max(x0_min + 1, nx - border_margin_px - patch_size + 1)

    ys = np.arange(y0_min, y0_max, patch_size)
    xs = np.arange(x0_min, x0_max, patch_size)
    candidates = [(int(y), int(x)) for y in ys for x in xs]
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)

    # Circular dilation kernel for local cutout screening (much faster than full 10k x 10k conv)
    pad = max(12, dilate_radius_px + int(np.ceil(3.0 * smooth_sigma_px)))
    yy, xx = np.mgrid[-dilate_radius_px : dilate_radius_px + 1, -dilate_radius_px : dilate_radius_px + 1]
    struct = (yy * yy + xx * xx) <= (dilate_radius_px * dilate_radius_px)
    sm_sig_factor = 1.0 / (2.0 * np.sqrt(np.pi) * max(smooth_sigma_px, 0.5))

    patches: list[np.ndarray] = []
    centers: list[tuple[int, int]] = []
    patch_wgt_sigma: list[float] = []
    patch_wgt_med: list[float] = []
    n_checked = 0

    for y0, x0 in candidates:
        if len(patches) >= n_patches:
            break
        n_checked += 1
        y_lo = max(0, y0 - pad)
        x_lo = max(0, x0 - pad)
        y_hi = min(ny, y0 + patch_size + pad)
        x_hi = min(nx, x0 + patch_size + pad)
        if (y_hi - y_lo) < patch_size or (x_hi - x_lo) < patch_size:
            continue

        w_cut = wgt[y0 : y0 + patch_size, x0 : x0 + patch_size]
        if not np.all(np.isfinite(w_cut)) or np.any(w_cut <= 0.0):
            continue
        w_med = float(np.median(w_cut))
        if w_med < min_valid_weight_frac * w_med_tile:
            continue
        if weight_range is not None and not (weight_range[0] <= w_med <= weight_range[1]):
            continue
        w_spread = (float(np.max(w_cut)) - float(np.min(w_cut))) / max(w_med, 1e-30)
        if w_spread > max_weight_rel_spread:
            continue

        im_pad = img[y_lo:y_hi, x_lo:x_hi]
        w_pad = wgt[y_lo:y_hi, x_lo:x_hi]
        if not np.all(np.isfinite(im_pad)):
            continue
        local_med = float(np.median(im_pad))
        sub_pad = im_pad - local_med
        local_sig = _robust_sigma(sub_pad)
        if not (np.isfinite(local_sig) and 0.25 * sigma_tile <= local_sig <= 4.0 * sigma_tile):
            continue

        # Conservative source + bad-pixel detection on padded cutout.
        # Use empirical MAD sigma of the smoothed cutout (floored by the white-noise
        # analytical value) so Lanczos-3 correlated sky noise is not misflagged as sources.
        sm = ndimage.gaussian_filter(sub_pad, sigma=smooth_sigma_px)
        sm_sig_emp = _robust_sigma(sm)
        sm_sig_white = local_sig * sm_sig_factor
        sm_sig = max(sm_sig_emp, sm_sig_white) if np.isfinite(sm_sig_emp) else sm_sig_white
        src_det = sm > (detect_sigma * sm_sig)
        if min_source_pixels > 1 and np.any(src_det):
            labeled, n_lab = ndimage.label(src_det)
            if n_lab > 0:
                sizes = np.bincount(labeled.ravel())
                keep = sizes >= min_source_pixels
                keep[0] = False
                src_det = keep[labeled]
        det = src_det | (np.abs(sub_pad) > (max_abs_pixel_sigma * local_sig)) | (w_pad <= 0.0)
        if dilate_radius_px > 0 and np.any(det):
            det = ndimage.binary_dilation(det, structure=struct)

        dy0 = y0 - y_lo
        dx0 = x0 - x_lo
        det_inner = det[dy0 : dy0 + patch_size, dx0 : dx0 + patch_size]
        if np.any(det_inner):
            continue

        patch = sub_pad[dy0 : dy0 + patch_size, dx0 : dx0 + patch_size]
        # Remove residual constant mean inside the clean patch
        patch = patch - float(np.mean(patch))
        patches.append(patch.astype(np.float64))
        centers.append((y0 + patch_size // 2, x0 + patch_size // 2))
        patch_wgt_sigma.append(float(1.0 / np.sqrt(w_med)))
        patch_wgt_med.append(w_med)

    arr_out = np.asarray(patches, dtype=np.float64) if patches else np.empty((0, patch_size, patch_size), dtype=np.float64)
    meta = {
        "n_found": int(len(patches)),
        "n_checked": int(n_checked),
        "tile_sigma_mad": float(sigma_tile),
        "tile_median_weight": float(w_med_tile),
        "centers_yx": centers,
        "patch_wgt_sigma": patch_wgt_sigma,
        "patch_wgt_med": patch_wgt_med,
    }
    return arr_out, meta


def measure_2d_noise_power_and_acf(
    patches: np.ndarray,
    *,
    max_lag: int = 4,
    apodize: bool = True,
    n_radial_bins: int = 24,
) -> NoisePowerAndACF:
    """Measure empirical 2D noise power spectrum `P_noise(k_x, k_y)` and spatial ACF.

    Normalizes `P_noise(k_x, k_y)` in pixel-variance units so pure white noise has
    `P_2d_ratio(k_x, k_y) == 1.0` everywhere and `mean(P_2d_ratio) == 1.0`.
    """
    arr = np.asarray(patches, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"Expected patches of shape (N, M, M), got {arr.shape}")

    n_p, m, _ = arr.shape
    # Subtract per-patch mean to prevent DC leakage
    centered = arr - np.mean(arr, axis=(-2, -1), keepdims=True)
    # Single-pixel variance (unbiased across all pixels)
    sigma_pix_var = float(np.mean(centered * centered))
    if not (np.isfinite(sigma_pix_var) and sigma_pix_var > 0.0):
        raise ValueError("Patches have zero or non-finite variance.")
    sigma_pix = float(np.sqrt(sigma_pix_var))

    # Higher-order 1-point non-Gaussianity moments (skewness, excess kurtosis)
    z = centered / sigma_pix
    skewness = float(np.mean(z ** 3))
    excess_kurtosis = float(np.mean(z ** 4) - 3.0)

    # 2D power spectrum with optional 2D Hann apodization (exact window-power normalized)
    if apodize:
        w1d = np.hanning(m)
        win = np.outer(w1d, w1d)
    else:
        win = np.ones((m, m), dtype=np.float64)
    win_pow = float(np.sum(win * win))

    # Windowed patches (re-zero weighted mean to avoid DC bias under apodization)
    w_mean = np.sum(centered * win[None, :, :], axis=(-2, -1), keepdims=True) / float(np.sum(win))
    w_patches = (centered - w_mean) * win[None, :, :]
    fft_p = np.fft.fft2(w_patches, axes=(-2, -1))
    p2d_raw = np.mean(np.abs(fft_p) ** 2, axis=0) / win_pow  # pixel-variance units!
    p2d_shift = np.fft.fftshift(p2d_raw)

    # Exact Parseval normalization relative to sigma_pix_var (ignoring DC bin which is zeroed by mean-sub)
    kx = np.fft.fftshift(np.fft.fftfreq(m)) * (2.0 * np.pi)
    ky = np.fft.fftshift(np.fft.fftfreq(m)) * (2.0 * np.pi)
    kxx, kyy = np.meshgrid(kx, ky)
    kr = np.hypot(kxx, kyy)

    non_dc = kr > 0.0
    # Normalize ratio so mean over all non-DC modes equals 1.0 (matches sigma_pix_var)
    p2d_ratio = p2d_shift / float(np.mean(p2d_shift[non_dc]))
    # Fill DC bin smoothly from nearest 4 neighbors (since per-patch mean subtraction sets DC=0)
    c = m // 2
    p2d_ratio[c, c] = 0.25 * (
        p2d_ratio[c - 1, c] + p2d_ratio[c + 1, c] + p2d_ratio[c, c - 1] + p2d_ratio[c, c + 1]
    )

    # Radial profile P(k) / sigma_pix^2
    k_edges = np.linspace(0.0, np.pi * np.sqrt(2.0), n_radial_bins + 1)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    p_rad = np.full(n_radial_bins, np.nan, dtype=np.float64)
    for bi in range(n_radial_bins):
        sel = non_dc & (kr >= k_edges[bi]) & (kr < k_edges[bi + 1])
        if np.any(sel):
            p_rad[bi] = float(np.mean(p2d_ratio[sel]))

    # Low-k (galaxy-scale: 0.08*pi <= |k| <= 0.35*pi) and high-k (|k| >= 0.75*pi) averages
    lowk_mask = (kr >= 0.08 * np.pi) & (kr <= 0.35 * np.pi)
    highk_mask = (kr >= 0.75 * np.pi) & (kr <= np.pi)
    p_lowk = float(np.mean(p2d_ratio[lowk_mask])) if np.any(lowk_mask) else float(p2d_ratio[c, c])
    p_highk = float(np.mean(p2d_ratio[highk_mask])) if np.any(highk_mask) else float("nan")

    # Directional anisotropy e_noise = (P_x - P_y) / (P_x + P_y)
    # Using exact cos(2*phi) / sin(2*phi) quadrupole projection AND wedge ratio on |k| <= pi
    in_disk = non_dc & (kr <= np.pi)
    mid_ring = (kr >= 0.25 * np.pi) & (kr <= 0.90 * np.pi)

    def _aniso_in_mask(mask: np.ndarray) -> tuple[float, float]:
        # Wedge comparison: |kx| > |ky| vs |ky| > |kx| (plus/cross axes)
        x_dom = mask & (np.abs(kxx) > np.abs(kyy))
        y_dom = mask & (np.abs(kyy) > np.abs(kxx))
        px = float(np.mean(p2d_ratio[x_dom]))
        py = float(np.mean(p2d_ratio[y_dom]))
        e1 = (px - py) / max(px + py, 1e-30)

        # 45-degree wedges: kx*ky > 0 vs kx*ky < 0
        p45_dom = mask & ((kxx * kyy) > 0.0)
        m45_dom = mask & ((kxx * kyy) < 0.0)
        pp = float(np.mean(p2d_ratio[p45_dom]))
        pm = float(np.mean(p2d_ratio[m45_dom]))
        e2 = (pp - pm) / max(pp + pm, 1e-30)
        return float(e1), float(e2)

    e1_all, e2_all = _aniso_in_mask(in_disk)
    e1_mid, e2_mid = _aniso_in_mask(mid_ring)

    # Direct pixel-space spatial autocorrelation xi_noise(dx, dy) / xi(0, 0) (zero window bias!)
    lags = np.arange(-max_lag, max_lag + 1, dtype=int)
    acf = np.zeros((len(lags), len(lags)), dtype=np.float64)
    for iy, dy in enumerate(lags):
        for ix, dx in enumerate(lags):
            if dy >= 0:
                a = centered[:, dy:, :]
                b = centered[:, : m - dy, :]
            else:
                a = centered[:, : m + dy, :]
                b = centered[:, -dy:, :]
            if dx >= 0:
                a = a[:, :, dx:]
                b = b[:, :, : m - dx]
            else:
                a = a[:, :, : m + dx]
                b = b[:, :, -dx:]
            acf[iy, ix] = float(np.mean(a * b)) / sigma_pix_var

    def _lag(dy: int, dx: int) -> float:
        return float(acf[dy + max_lag, dx + max_lag])

    return NoisePowerAndACF(
        n_patches=int(n_p),
        patch_size=int(m),
        sigma_pix=sigma_pix,
        sigma_pix_var=sigma_pix_var,
        kx=kx,
        ky=ky,
        p2d_ratio=p2d_ratio,
        k_radial_bins=k_centers,
        p_radial_ratio=p_rad,
        acf_lags=lags,
        acf_2d=acf,
        rho_10=_lag(0, 1) if max_lag >= 1 else float("nan"),
        rho_01=_lag(1, 0) if max_lag >= 1 else float("nan"),
        rho_11=_lag(1, 1) if max_lag >= 1 else float("nan"),
        rho_m11=_lag(1, -1) if max_lag >= 1 else float("nan"),
        rho_20=_lag(0, 2) if max_lag >= 2 else float("nan"),
        rho_02=_lag(2, 0) if max_lag >= 2 else float("nan"),
        p_lowk_ratio=p_lowk,
        p_highk_ratio=p_highk,
        e_noise_1=e1_all,
        e_noise_2=e2_all,
        e_noise_1_midk=e1_mid,
        e_noise_2_midk=e2_mid,
        excess_kurtosis=excess_kurtosis,
        skewness=skewness,
    )


def compute_effective_noise_variance_ratio(
    p2d_ratio: np.ndarray,
    *,
    pixel_scale_arcsec: float = MEGAMCAM_PIXEL_SCALE_ARCSEC,
    psf_fwhm_arcsec: float = 0.70,
    gs_size_arcsec: float = 0.40,
    gs_reconv_dilate: float = 1.15,
    mcal_sigma_arcsec: float = 0.50,
    mcal_reconv_dilate: float = 1.05,
) -> EffectiveNoiseVarianceRatio:
    """Compute exact effective noise variance ratio `sigma_eff^2 / sigma_white^2`
    inside `gs_0.4_smooth` Fourier moment weights vs real-space `mcal_0.707` weights.

    Parameters
    ----------
    p2d_ratio : np.ndarray
        2D shifted power spectrum ratio `P_noise(k_x, k_y) / sigma_pix^2`, shape `(M, M)`.
    pixel_scale_arcsec : float
        Pixel scale in arcsec/pixel (MegaCam default `0.18577`).
    psf_fwhm_arcsec : float
        Typical MegaCam seeing FWHM in arcsec (`0.70"`).
    gs_size_arcsec : float
        `genshear` Moments typical galaxy size scale (`0.40"` for `gs_0.4_smooth`).
    gs_reconv_dilate : float
        Reconvolution Gaussian dilation factor relative to PSF sigma.
    mcal_sigma_arcsec : float
        Typical `mcal_0.707` Gaussian fit weight sigma in arcsec.
    mcal_reconv_dilate : float
        Metacal reconvolution PSF dilation factor.
    """
    p = np.asarray(p2d_ratio, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1]:
        raise ValueError(f"Expected square 2D p2d_ratio, got {p.shape}")
    m = p.shape[0]

    # Angular frequencies in rad / arcsec (fftshifted to match p2d_ratio)
    kx_px = np.fft.fftshift(np.fft.fftfreq(m)) * (2.0 * np.pi)
    ky_px = np.fft.fftshift(np.fft.fftfreq(m)) * (2.0 * np.pi)
    kx = kx_px / pixel_scale_arcsec
    ky = ky_px / pixel_scale_arcsec
    kxx, kyy = np.meshgrid(kx, ky)
    k2 = kxx * kxx + kyy * kyy
    kr_px = np.hypot(*np.meshgrid(kx_px, ky_px))

    # PSF Fourier transform (Gaussian approximation to MegaCam PSF core)
    sig_psf = psf_fwhm_arcsec / 2.354820045
    sig_gamma_gs = sig_psf * gs_reconv_dilate
    # Reconvolution kernel K(k) = Gamma(k) / P_PSF(k) = exp(-0.5 * (sig_gamma^2 - sig_psf^2) * k^2)
    k_reconv_gs = np.exp(-0.5 * max(sig_gamma_gs ** 2 - sig_psf ** 2, 0.0) * k2)

    # genshear Moments weight variance: sig2_w = sig_gamma^2 + gs_size^2 (exact from genshear/estimators/moments.py)
    sig2_w = sig_gamma_gs ** 2 + gs_size_arcsec ** 2
    # Fourier transforms of Gaussian-weighted moments:
    #   W(u) = exp(-u^2 / (2 sig2_w)) -> W_tilde(k) proportional to exp(-0.5 * sig2_w * k^2)
    #   (u^2 - v^2) W(u) -> proportional to (kx^2 - ky^2) * W_tilde(k)
    #   (2 u v) W(u)     -> proportional to (2 kx ky) * W_tilde(k)
    #   (u^2 + v^2) W(u) -> proportional to (2 - sig2_w * k^2) * W_tilde(k)
    w_tilde = np.exp(-0.5 * sig2_w * k2)
    kern_f = np.abs(k_reconv_gs * w_tilde) ** 2
    kern_b = np.abs(k_reconv_gs * (2.0 - sig2_w * k2) * w_tilde) ** 2
    kern_a1 = np.abs(k_reconv_gs * (kxx * kxx - kyy * kyy) * w_tilde) ** 2
    kern_a2 = np.abs(k_reconv_gs * (2.0 * kxx * kyy) * w_tilde) ** 2

    # Real-space Metacal Gaussian aperture weight + reconvolved Metacal weight
    sig_gamma_mc = sig_psf * mcal_reconv_dilate
    k_reconv_mc = np.exp(-0.5 * max(sig_gamma_mc ** 2 - sig_psf ** 2, 0.0) * k2)
    w_mc = np.exp(-0.5 * (mcal_sigma_arcsec ** 2) * k2)
    kern_mc_aper = np.abs(w_mc) ** 2
    kern_mc_reconv = np.abs(k_reconv_mc * w_mc) ** 2
    kern_mc_x = kern_mc_reconv * (kxx * kxx)
    kern_mc_y = kern_mc_reconv * (kyy * kyy)

    def _wmean(w: np.ndarray) -> float:
        denom = float(np.sum(w))
        if denom <= 0.0:
            return float("nan")
        return float(np.sum(p * w) / denom)

    r_b = _wmean(kern_b)
    r_a1 = _wmean(kern_a1)
    r_a2 = _wmean(kern_a2)
    r_f = _wmean(kern_f)
    r_mc_aper = _wmean(kern_mc_aper)
    r_mc_rec = _wmean(kern_mc_reconv)
    r_mc_x = _wmean(kern_mc_x)
    r_mc_y = _wmean(kern_mc_y)

    lowk_mask = (kr_px >= 0.08 * np.pi) & (kr_px <= 0.35 * np.pi)
    p_lowk = float(np.mean(p[lowk_mask])) if np.any(lowk_mask) else float(p[m // 2, m // 2])

    return EffectiveNoiseVarianceRatio(
        gs_moment_b_ratio=r_b,
        gs_moment_a1_ratio=r_a1,
        gs_moment_a2_ratio=r_a2,
        gs_flux_ratio=r_f,
        gs_aniso_a1_vs_a2=float((r_a1 - r_a2) / max(r_a1 + r_a2, 1e-30)),
        mcal_aperture_ratio=r_mc_aper,
        mcal_reconv_ratio=r_mc_rec,
        mcal_aniso_x_vs_y=float((r_mc_x - r_mc_y) / max(r_mc_x + r_mc_y, 1e-30)),
        p_lowk_ratio=p_lowk,
        psf_fwhm_arcsec=float(psf_fwhm_arcsec),
        gs_size_arcsec=float(gs_size_arcsec),
        mcal_sigma_arcsec=float(mcal_sigma_arcsec),
    )


def compute_wcs_tangent_jacobian_shear(
    header: Mapping[str, Any],
    *,
    n_grid: int = 5,
) -> WcsJacobianShearSummary:
    """Compute local pixel-scale Jacobian and WCS tangent-plane shear across a coadd tile.

    Uses finite-difference spherical sky offsets `(dRA * cos(Dec), dDec)` with respect to
    `(x, y)` from the FITS `WCS` so both tangent-plane (gnomonic TAN) distortion and any
    polynomial `PV`/`SIP` terms are captured exactly.
    """
    wcs = WCS(header)
    nx = int(header.get("NAXIS1", 10000))
    ny = int(header.get("NAXIS2", 10000))
    crval1 = float(header.get("CRVAL1", np.nan))
    crval2 = float(header.get("CRVAL2", np.nan))
    has_sip_or_pv = any(
        str(k).startswith(("PV1_", "PV2_", "A_", "B_"))
        for k in header.keys()
    )

    xs = np.linspace(0.05 * nx, 0.95 * nx, n_grid)
    ys = np.linspace(0.05 * ny, 0.95 * ny, n_grid)

    def _local_jac_shear(x0: float, y0: float, eps: float = 1.0) -> tuple[float, float, float]:
        pts = np.array([
            [x0, y0],
            [x0 + eps, y0],
            [x0 - eps, y0],
            [x0, y0 + eps],
            [x0, y0 - eps],
        ], dtype=np.float64)
        world = wcs.all_pix2world(pts, 0)
        ra0, dec0 = world[0, 0], world[0, 1]
        cosd = np.cos(np.deg2rad(dec0))

        def _dra(ra_a: float, ra_b: float) -> float:
            d = ra_a - ra_b
            if d > 180.0:
                d -= 360.0
            elif d < -180.0:
                d += 360.0
            return d * cosd * 3600.0

        du_dx = _dra(world[1, 0], world[2, 0]) / (2.0 * eps)
        dv_dx = (world[1, 1] - world[2, 1]) * 3600.0 / (2.0 * eps)
        du_dy = _dra(world[3, 0], world[4, 0]) / (2.0 * eps)
        dv_dy = (world[3, 1] - world[4, 1]) * 3600.0 / (2.0 * eps)

        # Jacobian J mapping pixel (dx, dy) -> tangent sky (du, dv) in arcsec.
        # Remove East-left parity flip (det < 0 -> flip u sign) before extracting shear.
        det = du_dx * dv_dy - du_dy * dv_dx
        if det < 0.0:
            du_dx, du_dy = -du_dx, -du_dy
            det = -det
        scale = float(np.sqrt(max(det, 1e-30)))
        # Symmetric polar-like distortion components from J^T J (rotation-invariant!)
        m11 = (du_dx * du_dx + dv_dx * dv_dx) / max(det, 1e-30)
        m22 = (du_dy * du_dy + dv_dy * dv_dy) / max(det, 1e-30)
        m12 = (du_dx * du_dy + dv_dx * dv_dy) / max(det, 1e-30)
        # For small shear g, M = J^T J / det ≈ [[1+2g1, 2g2], [2g2, 1-2g1]] -> g1 = (m11-m22)/(m11+m22+2)
        denom = m11 + m22 + 2.0
        g1 = float((m11 - m22) / denom)
        g2 = float((2.0 * m12) / denom)
        return scale, g1, g2

    s_cen, g1_cen, g2_cen = _local_jac_shear(0.5 * nx, 0.5 * ny)
    scales, g1s, g2s = [], [], []
    for y in ys:
        for x in xs:
            sc, g1, g2 = _local_jac_shear(float(x), float(y))
            scales.append(sc)
            g1s.append(g1)
            g2s.append(g2)

    scales_arr = np.asarray(scales, dtype=np.float64)
    g1_arr = np.asarray(g1s, dtype=np.float64)
    g2_arr = np.asarray(g2s, dtype=np.float64)
    kappas = (scales_arr - s_cen) / max(s_cen, 1e-30)

    return WcsJacobianShearSummary(
        crval1_deg=crval1,
        crval2_deg=crval2,
        pixel_scale_center_arcsec=s_cen,
        pixel_scale_rms_frac=float(np.std(scales_arr) / max(s_cen, 1e-30)),
        g1_center=g1_cen,
        g2_center=g2_cen,
        g1_corner_max_abs=float(np.max(np.abs(g1_arr))),
        g2_corner_max_abs=float(np.max(np.abs(g2_arr))),
        g_tot_corner_max=float(np.max(np.hypot(g1_arr, g2_arr))),
        kappa_corner_max_abs=float(np.max(np.abs(kappas))),
        has_sip_or_pv=has_sip_or_pv,
    )


def resize_power_spectrum_2d(
    p2d_ratio_shifted: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Interpolate a shifted 2D power-spectrum ratio to `target_shape` (unshifted FFT order).

    Guarantees non-negativity, exact Hermitian symmetry (`P(-k) == P(k)`), and unit
    mean (`mean(P) == 1.0`) so Parseval single-pixel variance is exact.
    """
    p_in = np.asarray(p2d_ratio_shifted, dtype=np.float64)
    if p_in.ndim != 2:
        raise ValueError(f"Expected 2D power spectrum, got {p_in.shape}")
    my_in, mx_in = p_in.shape
    ny, nx = int(target_shape[0]), int(target_shape[1])

    # Source k-grid in [-pi, pi) (fftshifted)
    ky_in = np.fft.fftshift(np.fft.fftfreq(my_in)) * (2.0 * np.pi)
    kx_in = np.fft.fftshift(np.fft.fftfreq(mx_in)) * (2.0 * np.pi)
    # Target k-grid in unshifted FFT order
    ky_out = np.fft.fftfreq(ny) * (2.0 * np.pi)
    kx_out = np.fft.fftfreq(nx) * (2.0 * np.pi)

    # Map target k to fractional source indices for bilinear interpolation
    fy = np.interp(ky_out, ky_in, np.arange(my_in, dtype=np.float64))
    fx = np.interp(kx_out, kx_in, np.arange(mx_in, dtype=np.float64))
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    p_out = ndimage.map_coordinates(p_in, [fyy, fxx], order=1, mode="nearest")
    p_out = np.maximum(p_out, 0.0)

    # Enforce exact Hermitian symmetry P(k) = P(-k) in unshifted FFT indexing
    iy_neg = (-np.arange(ny)) % ny
    ix_neg = (-np.arange(nx)) % nx
    p_out = 0.5 * (p_out + p_out[np.ix_(iy_neg, ix_neg)])

    mean_p = float(np.mean(p_out))
    if mean_p <= 0.0:
        return np.ones((ny, nx), dtype=np.float64)
    return p_out / mean_p


def synthesize_correlated_noise_field(
    p2d_ratio_shifted: np.ndarray,
    sigma_pix: float,
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one stationary real Gaussian noise field with exact 2D spectrum `sigma_pix^2 * P(k)`."""
    p_unshifted = resize_power_spectrum_2d(p2d_ratio_shifted, shape)
    z = rng.standard_normal(shape)
    fk = np.fft.fft2(z) * np.sqrt(p_unshifted)
    field = np.fft.ifft2(fk).real
    return (sigma_pix * field).astype(np.float64)


def synthesize_correlated_noise_batch(
    p2d_ratio_shifted: np.ndarray,
    sigma_pix: float | np.ndarray,
    n_stamps: int,
    stamp_size: int,
    rng: np.random.Generator,
    *,
    unit_white: np.ndarray | None = None,
) -> np.ndarray:
    """Draw a batch `(n_stamps, stamp_size, stamp_size)` of stationary correlated Gaussian noise.

    If `unit_white` (shape `(n_stamps, stamp_size, stamp_size)`) is provided, applies the
    exact Fourier filter `sqrt(P(k))` to the SAME underlying white-noise draws for
    common-random-number (CRN) noise-spectrum comparisons!
    """
    p_unshifted = resize_power_spectrum_2d(p2d_ratio_shifted, (stamp_size, stamp_size))
    sqrt_p = np.sqrt(p_unshifted)[None, :, :]
    if unit_white is None:
        z = rng.standard_normal((n_stamps, stamp_size, stamp_size))
    else:
        z = np.asarray(unit_white, dtype=np.float64)
        if z.shape != (n_stamps, stamp_size, stamp_size):
            raise ValueError(f"unit_white shape {z.shape} != {(n_stamps, stamp_size, stamp_size)}")
    fields = np.fft.ifft2(np.fft.fft2(z, axes=(-2, -1)) * sqrt_p, axes=(-2, -1)).real
    sig = np.asarray(sigma_pix, dtype=np.float64)
    if sig.ndim == 0:
        return (float(sig) * fields).astype(np.float64)
    return (sig[:, None, None] * fields).astype(np.float64)


def compute_paired_diff_and_fom(
    res_arm: Mapping[str, Any],
    res_ref: Mapping[str, Any],
) -> dict[str, float]:
    """Compute differential `(dm1, dm2, dm_aniso, de1, de2)` and relative `sigma_e` / `FoM` shift.

    Expects `res_arm` and `res_ref` dicts containing `m1, m1_err, m2, m2_err, c1, c1_err,
    c2, c2_err, sigma_e, det_frac, fom_per_pair` (and optionally jackknife vectors
    `jk_m1, jk_m2, jk_c1, jk_c2` for exact CRN-cancelled differential errors).
    """
    dm1 = float(res_arm["m1"] - res_ref["m1"])
    dm2 = float(res_arm["m2"] - res_ref["m2"])
    dm_aniso = float(dm1 - dm2)
    de1 = float(res_arm["c1"] - res_ref["c1"])
    de2 = float(res_arm["c2"] - res_ref["c2"])

    if (
        "jk_m1" in res_arm and "jk_m1" in res_ref
        and len(res_arm["jk_m1"]) == len(res_ref["jk_m1"])
        and len(res_arm["jk_m1"]) > 1
    ):
        nj = len(res_arm["jk_m1"])
        fac = np.sqrt((nj - 1.0) / nj)
        j_dm1 = np.asarray(res_arm["jk_m1"]) - np.asarray(res_ref["jk_m1"])
        j_dm2 = np.asarray(res_arm["jk_m2"]) - np.asarray(res_ref["jk_m2"])
        j_aniso = j_dm1 - j_dm2
        j_de1 = np.asarray(res_arm["jk_c1"]) - np.asarray(res_ref["jk_c1"])
        j_de2 = np.asarray(res_arm["jk_c2"]) - np.asarray(res_ref["jk_c2"])
        dm1_err = float(fac * np.sqrt(np.sum((j_dm1 - np.mean(j_dm1)) ** 2)))
        dm2_err = float(fac * np.sqrt(np.sum((j_dm2 - np.mean(j_dm2)) ** 2)))
        dm_aniso_err = float(fac * np.sqrt(np.sum((j_aniso - np.mean(j_aniso)) ** 2)))
        de1_err = float(fac * np.sqrt(np.sum((j_de1 - np.mean(j_de1)) ** 2)))
        de2_err = float(fac * np.sqrt(np.sum((j_de2 - np.mean(j_de2)) ** 2)))
    else:
        dm1_err = float(np.hypot(res_arm["m1_err"], res_ref["m1_err"]))
        dm2_err = float(np.hypot(res_arm["m2_err"], res_ref["m2_err"]))
        dm_aniso_err = float(np.hypot(dm1_err, dm2_err))
        de1_err = float(np.hypot(res_arm["c1_err"], res_ref["c1_err"]))
        de2_err = float(np.hypot(res_arm["c2_err"], res_ref["c2_err"]))

    se_arm = float(res_arm.get("sigma_e", np.nan))
    se_ref = float(res_ref.get("sigma_e", np.nan))
    fom_arm = float(res_arm.get("fom_per_pair", np.nan))
    fom_ref = float(res_ref.get("fom_per_pair", np.nan))
    det_arm = float(res_arm.get("det_frac", np.nan))
    det_ref = float(res_ref.get("det_frac", np.nan))

    return {
        "dm1": dm1,
        "dm1_err": dm1_err,
        "dm2": dm2,
        "dm2_err": dm2_err,
        "dm_iso": 0.5 * (dm1 + dm2),
        "dm_iso_err": 0.5 * float(np.hypot(dm1_err, dm2_err)),
        "dm_aniso": dm_aniso,
        "dm_aniso_err": dm_aniso_err,
        "de1": de1,
        "de1_err": de1_err,
        "de2": de2,
        "de2_err": de2_err,
        "sigma_e": se_arm,
        "sigma_e_rel_diff": float((se_arm - se_ref) / max(se_ref, 1e-30)) if np.isfinite(se_ref) else float("nan"),
        "det_frac": det_arm,
        "det_frac_diff": float(det_arm - det_ref) if np.isfinite(det_ref) else float("nan"),
        "fom_per_pair": fom_arm,
        "fom_rel_diff": float((fom_arm - fom_ref) / max(fom_ref, 1e-30)) if np.isfinite(fom_ref) else float("nan"),
    }
