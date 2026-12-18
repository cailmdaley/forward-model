"""Real-sky astrometric registration, DCR, and color-knot centroid-offset
forensics for decoupled UNIONS `genshear` centroiding.

Provides reusable, strictly blind utilities for:
  1. Decomposing sky-plane centroid residuals ``(dx, dy)`` between MegaCam ``r``
     and external imaging bands (Euclid DR1 VIS, Legacy DR9N g/r/z, etc.) into:
       - global & per-tile coherent WCS offsets ``(mu_x, mu_y)`` and random
         scatter ``(sigma_x, sigma_y)``,
       - per-tile star-anchored translation and 6-parameter affine alignment
         (with held-out star validation),
       - coherent N-S differential chromatic refraction (DCR) slopes vs
         ``color * tan(z)`` and physical Maunakea atmospheric refraction
         predictions across optical bands (``u, g, r, i, z, VIS``), and
       - intrinsic galaxy morphological color-knot centroid offset excess
         over star astrometric floor + photon-noise centroid error.
  2. Generating empirical anisotropic / coherent-DCR + per-galaxy color-knot
     external-band centroid offsets for 90-deg CRN + ``+-e_PSF`` real-sky
     Balrog ``genshear`` stress tests.

HARD BLINDING WALL: Strictly sky positions, photometry, morphology, and
injected-mock Balrog calibration utilities. Never touches real galaxy shear
(``e1, e2``) or unblinded cosmology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

__all__ = [
    "AffineTileSolution",
    "AstrometricResidualStats",
    "ColorKnotExcessSummary",
    "DcrFitResult",
    "EmpiricalOffsetModel",
    "MAUNAKEA_LAT_DEG",
    "PairedContrast",
    "PairedGenshearMetrics",
    "apply_tile_affine",
    "compute_centroid_residuals_arcsec",
    "compute_paired_contrast",
    "compute_xi_plus_budget_frac",
    "decompose_color_knot_excess",
    "fit_dcr_linear_model",
    "fit_tile_affine",
    "maunakea_refraction_arcsec_per_tanz",
    "meridian_tan_z",
    "predict_band_dcr_shift_arcsec",
    "sample_empirical_centroid_offsets_px",
    "score_paired_genshear",
    "summarize_astrometric_residuals",
]

MAUNAKEA_LAT_DEG: float = 19.825
# Standard dry-air pressure/temperature at Maunakea (4200 m): P ~ 615 mbar, T ~ 2 C
MAUNAKEA_PRESSURE_MBAR: float = 615.0
MAUNAKEA_TEMP_C: float = 2.0

# Effective wavelengths (nm) for UNIONS + Euclid VIS bands
BAND_EFFECTIVE_WAVELENGTH_NM: dict[str, float] = {
    "u": 374.0,
    "g": 481.0,
    "r": 625.0,
    "i": 754.0,
    "z": 891.0,
    "VIS": 715.0,
    "legacy_grz": 635.0,
}


@dataclass(frozen=True)
class AstrometricResidualStats:
    """Summary statistics of 2D sky-plane centroid residuals (arcsec)."""

    n: int
    mu_x: float
    mu_y: float
    med_x: float
    med_y: float
    std_x: float
    std_y: float
    mad_x: float
    mad_y: float
    rms_1d: float
    mad_1d: float
    radial_med: float
    radial_p68: float
    radial_p95: float


@dataclass(frozen=True)
class AffineTileSolution:
    """Per-tile 2D affine alignment mapping (u, v) in arcmin -> (dx, dy) in arcsec."""

    tile_id: str
    n_stars: int
    u0_deg: float
    v0_deg: float
    cos_dec0: float
    coeff_x: tuple[float, float, float]  # (a0, a1, a2)
    coeff_y: tuple[float, float, float]  # (b0, b1, b2)
    mode: str  # "affine" or "shift"


@dataclass(frozen=True)
class DcrFitResult:
    """Linear N-S (and null E-W) DCR slope fit vs ``(color - color_ref) * tan(z)``."""

    n: int
    color_ref: float
    slope_y: float  # arcsec per [mag * tan(z)]
    slope_y_err: float
    intercept_y: float
    slope_x: float  # null E-W control, arcsec per [mag * tan(z)]
    slope_x_err: float
    intercept_x: float
    rms_y_before: float
    rms_y_after: float


@dataclass(frozen=True)
class ColorKnotExcessSummary:
    """Quadrature decomposition of galaxy centroid scatter into astrom + phot + color-knot."""

    n: int
    sigma_gal_1d: float
    sigma_star_1d: float
    sigma_phot_1d: float
    sigma_color_knot_1d: float
    sigma_color_knot_x: float
    sigma_color_knot_y: float
    excess_var_1d: float


@dataclass(frozen=True)
class EmpiricalOffsetModel:
    """Empirical external-band centroid offset model for Balrog ``genshear`` stress tests.

    All linear quantities are in arcsec (converted to pixels via ``pixel_scale``).
    """

    name: str
    # Tile-to-tile coherent WCS offset scatter (arcsec per axis)
    tile_mu_sigma_x: float
    tile_mu_sigma_y: float
    # Global constant offset (arcsec)
    global_mu_x: float
    global_mu_y: float
    # Random per-object isotropic/anisotropic astrometric + color-knot scatter (arcsec/axis)
    sigma_rand_x: float
    sigma_rand_y: float
    # Coherent N-S DCR slope in arcsec per [mag * tan(z)], applied as
    #   dy_dcr = dcr_slope_y * (color - color_ref) * tan(z)
    dcr_slope_y: float
    color_ref: float = 0.85
    # Optional additive constant N-S DCR offset (arcsec) for fixed-airmass stress tests
    fixed_dcr_y: float = 0.0
    # External-band SNR ratio relative to MegaCam r (0.0 disables extra photon noise)
    ext_snr_ratio: float = 5.0
    # Non-Gaussian outlier tail fraction and tail sigma (arcsec) to capture real-sky wings
    outlier_frac: float = 0.0
    outlier_sigma: float = 0.0


def compute_centroid_residuals_arcsec(
    ra_ref_deg: np.ndarray,
    dec_ref_deg: np.ndarray,
    ra_ext_deg: np.ndarray,
    dec_ext_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return tangent-plane ``(dx, dy)`` in arcsec for ``ext - ref``.

    ``dx = (ra_ext - ra_ref) * cos(dec_ref) * 3600`` (East positive),
    ``dy = (dec_ext - dec_ref) * 3600`` (North positive), wrapping RA across 0/360.
    """
    ra_ref = np.asarray(ra_ref_deg, dtype=np.float64)
    dec_ref = np.asarray(dec_ref_deg, dtype=np.float64)
    ra_ext = np.asarray(ra_ext_deg, dtype=np.float64)
    dec_ext = np.asarray(dec_ext_deg, dtype=np.float64)

    dra = ((ra_ext - ra_ref + 180.0) % 360.0) - 180.0
    dx = dra * np.cos(np.radians(dec_ref)) * 3600.0
    dy = (dec_ext - dec_ref) * 3600.0
    return dx, dy


def summarize_astrometric_residuals(
    dx_arcsec: np.ndarray,
    dy_arcsec: np.ndarray,
    clip_arcsec: float = 0.50,
) -> AstrometricResidualStats:
    """Compute mean, median, std, robust MAD-sigma, and radial percentiles."""
    dx = np.asarray(dx_arcsec, dtype=np.float64)
    dy = np.asarray(dy_arcsec, dtype=np.float64)
    ok = np.isfinite(dx) & np.isfinite(dy)
    if clip_arcsec > 0.0:
        ok &= np.hypot(dx, dy) <= clip_arcsec
    dx = dx[ok]
    dy = dy[ok]
    n = int(dx.size)
    if n == 0:
        nan = float("nan")
        return AstrometricResidualStats(
            n=0,
            mu_x=nan,
            mu_y=nan,
            med_x=nan,
            med_y=nan,
            std_x=nan,
            std_y=nan,
            mad_x=nan,
            mad_y=nan,
            rms_1d=nan,
            mad_1d=nan,
            radial_med=nan,
            radial_p68=nan,
            radial_p95=nan,
        )

    med_x = float(np.median(dx))
    med_y = float(np.median(dy))
    mad_x = float(1.4826 * np.median(np.abs(dx - med_x)))
    mad_y = float(1.4826 * np.median(np.abs(dy - med_y)))
    std_x = float(np.std(dx, ddof=1)) if n > 1 else 0.0
    std_y = float(np.std(dy, ddof=1)) if n > 1 else 0.0
    rad = np.hypot(dx, dy)
    return AstrometricResidualStats(
        n=n,
        mu_x=float(np.mean(dx)),
        mu_y=float(np.mean(dy)),
        med_x=med_x,
        med_y=med_y,
        std_x=std_x,
        std_y=std_y,
        mad_x=mad_x,
        mad_y=mad_y,
        rms_1d=float(np.sqrt(0.5 * (std_x**2 + std_y**2))),
        mad_1d=float(np.sqrt(0.5 * (mad_x**2 + mad_y**2))),
        radial_med=float(np.median(rad)),
        radial_p68=float(np.percentile(rad, 68.27)),
        radial_p95=float(np.percentile(rad, 95.0)),
    )


def fit_tile_affine(
    tile_id: str,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    dx_arcsec: np.ndarray,
    dy_arcsec: np.ndarray,
    mode: str = "affine",
    min_stars_affine: int = 12,
    clip_sigma: float = 3.5,
) -> AffineTileSolution:
    """Fit a robust per-tile translation or 6-parameter affine alignment on stars.

    Falls back cleanly to constant shift when ``n_stars < min_stars_affine`` or
    the design matrix is poorly conditioned.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    dx = np.asarray(dx_arcsec, dtype=np.float64)
    dy = np.asarray(dy_arcsec, dtype=np.float64)
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(dx) & np.isfinite(dy)
    ra, dec, dx, dy = ra[ok], dec[ok], dx[ok], dy[ok]
    n = int(ra.size)
    if n == 0:
        return AffineTileSolution(
            tile_id=str(tile_id),
            n_stars=0,
            u0_deg=0.0,
            v0_deg=0.0,
            cos_dec0=1.0,
            coeff_x=(0.0, 0.0, 0.0),
            coeff_y=(0.0, 0.0, 0.0),
            mode="shift",
        )

    u0 = float(np.median(ra))
    v0 = float(np.median(dec))
    cos_dec0 = float(np.cos(np.radians(v0)))
    # Local coordinates in arcmin
    u = (((ra - u0 + 180.0) % 360.0) - 180.0) * cos_dec0 * 60.0
    v = (dec - v0) * 60.0

    # Sigma-clip outliers around median
    mx, my = float(np.median(dx)), float(np.median(dy))
    sx = max(float(1.4826 * np.median(np.abs(dx - mx))), 1e-4)
    sy = max(float(1.4826 * np.median(np.abs(dy - my))), 1e-4)
    inlier = (np.abs(dx - mx) <= clip_sigma * sx) & (np.abs(dy - my) <= clip_sigma * sy)
    if int(np.sum(inlier)) >= 5:
        u, v, dx, dy = u[inlier], v[inlier], dx[inlier], dy[inlier]
        n = int(u.size)

    if mode == "shift" or n < min_stars_affine:
        return AffineTileSolution(
            tile_id=str(tile_id),
            n_stars=n,
            u0_deg=u0,
            v0_deg=v0,
            cos_dec0=cos_dec0,
            coeff_x=(float(np.median(dx)), 0.0, 0.0),
            coeff_y=(float(np.median(dy)), 0.0, 0.0),
            mode="shift",
        )

    X = np.column_stack([np.ones(n, dtype=np.float64), u, v])
    # Check condition number to avoid degenerate linear fits on narrow strips
    svals = np.linalg.svd(X, compute_uv=False)
    if svals[-1] <= 0.0 or (svals[0] / svals[-1]) > 1e5:
        return AffineTileSolution(
            tile_id=str(tile_id),
            n_stars=n,
            u0_deg=u0,
            v0_deg=v0,
            cos_dec0=cos_dec0,
            coeff_x=(float(np.median(dx)), 0.0, 0.0),
            coeff_y=(float(np.median(dy)), 0.0, 0.0),
            mode="shift",
        )

    # One-step Huber-like reweighted least squares
    cx, _, _, _ = np.linalg.lstsq(X, dx, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
    rx = dx - X @ cx
    ry = dy - X @ cy
    sig_r = max(float(1.4826 * np.median(np.hypot(rx, ry))), 1e-4)
    w = 1.0 / np.maximum(1.0, np.hypot(rx, ry) / (2.0 * sig_r))
    Xw = X * w[:, None]
    cx, _, _, _ = np.linalg.lstsq(Xw, dx * w, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(Xw, dy * w, rcond=None)
    return AffineTileSolution(
        tile_id=str(tile_id),
        n_stars=n,
        u0_deg=u0,
        v0_deg=v0,
        cos_dec0=cos_dec0,
        coeff_x=(float(cx[0]), float(cx[1]), float(cx[2])),
        coeff_y=(float(cy[0]), float(cy[1]), float(cy[2])),
        mode="affine",
    )


def apply_tile_affine(
    sol: AffineTileSolution,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    dx_arcsec: np.ndarray,
    dy_arcsec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract fitted per-tile affine offset from ``(dx, dy)``."""
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    u = (((ra - sol.u0_deg + 180.0) % 360.0) - 180.0) * sol.cos_dec0 * 60.0
    v = (dec - sol.v0_deg) * 60.0
    a0, a1, a2 = sol.coeff_x
    b0, b1, b2 = sol.coeff_y
    dx_corr = np.asarray(dx_arcsec, dtype=np.float64) - (a0 + a1 * u + a2 * v)
    dy_corr = np.asarray(dy_arcsec, dtype=np.float64) - (b0 + b1 * u + b2 * v)
    return dx_corr, dy_corr


def meridian_tan_z(dec_deg: np.ndarray, site_lat_deg: float = MAUNAKEA_LAT_DEG) -> np.ndarray:
    """Meridian zenith-angle tangent ``tan(dec - lat)`` (signed: >0 North of zenith)."""
    z_rad = np.radians(np.asarray(dec_deg, dtype=np.float64) - float(site_lat_deg))
    return np.tan(z_rad)


def maunakea_refraction_arcsec_per_tanz(
    wavelength_nm: float | np.floating | np.ndarray,
    pressure_mbar: float = MAUNAKEA_PRESSURE_MBAR,
    temp_c: float = MAUNAKEA_TEMP_C,
) -> float | np.floating | np.ndarray:
    """Atmospheric refraction constant ``R0(lambda)`` in arcsec per ``tan(z)``.

    Uses Edlen (1966) / Filippenko (1982) dispersion formula scaled to
    Maunakea pressure (615 mbar) and temperature (2 C).
    """
    lam_um = np.asarray(wavelength_nm, dtype=np.float64) / 1000.0
    inv_lam2 = 1.0 / np.maximum(lam_um, 0.20) ** 2
    # (n - 1) * 1e6 at standard dry air (1013.25 mbar, 15 C)
    n_minus_1_std = 64.328 + 29498.1 / (146.0 - inv_lam2) + 255.4 / (41.0 - inv_lam2)
    # Pressure/temperature scaling (Filippenko 1982)
    p_mmhg = pressure_mbar * 0.75006168
    scale = (
        p_mmhg
        * (1.0 + (1.049 - 0.0157 * temp_c) * 1e-6 * p_mmhg)
        / (720.883 * (1.0 + 0.003661 * temp_c))
    )
    n_minus_1 = (n_minus_1_std * 1e-6) * scale
    return n_minus_1 * 206264.80624709636


def predict_band_dcr_shift_arcsec(
    band: str,
    delta_lam_nm: float,
    tan_z: float | np.floating | np.ndarray,
    ref_band: str = "r",
    ref_delta_lam_nm: float = 0.0,
) -> float | np.floating | np.ndarray:
    """Predict differential DCR shift (arcsec) for a bandpass effective-wavelength shift.

    Returns ``(R0(lam_band + delta_lam_nm) - R0(lam_band)) * tan_z`` minus the
    reference-band shift (zero for space-based ``VIS``).
    """
    tz = np.asarray(tan_z, dtype=np.float64)
    if band == "VIS":
        shift_b = np.zeros_like(tz, dtype=np.float64)
    else:
        lam_b = BAND_EFFECTIVE_WAVELENGTH_NM[band]
        shift_b = (
            maunakea_refraction_arcsec_per_tanz(lam_b + delta_lam_nm)
            - maunakea_refraction_arcsec_per_tanz(lam_b)
        ) * tz
    if ref_band == "VIS" or ref_delta_lam_nm == 0.0:
        shift_r = np.zeros_like(tz, dtype=np.float64)
    else:
        lam_r = BAND_EFFECTIVE_WAVELENGTH_NM[ref_band]
        shift_r = (
            maunakea_refraction_arcsec_per_tanz(lam_r + ref_delta_lam_nm)
            - maunakea_refraction_arcsec_per_tanz(lam_r)
        ) * tz
    return shift_b - shift_r


def fit_dcr_linear_model(
    color: np.ndarray,
    tan_z: np.ndarray,
    dx_arcsec: np.ndarray,
    dy_arcsec: np.ndarray,
    color_ref: float | None = None,
    clip_arcsec: float = 0.35,
) -> DcrFitResult:
    """Fit linear N-S DCR slope ``dy = a + b * (color - color_ref) * tan_z`` and E-W null."""
    c = np.asarray(color, dtype=np.float64)
    tz = np.asarray(tan_z, dtype=np.float64)
    dx = np.asarray(dx_arcsec, dtype=np.float64)
    dy = np.asarray(dy_arcsec, dtype=np.float64)
    ok = (
        np.isfinite(c)
        & np.isfinite(tz)
        & np.isfinite(dx)
        & np.isfinite(dy)
        & (np.abs(dx) <= clip_arcsec)
        & (np.abs(dy) <= clip_arcsec)
    )
    c, tz, dx, dy = c[ok], tz[ok], dx[ok], dy[ok]
    n = int(c.size)
    if n < 10:
        nan = float("nan")
        return DcrFitResult(
            n=n,
            color_ref=float(color_ref) if color_ref is not None else nan,
            slope_y=nan,
            slope_y_err=nan,
            intercept_y=nan,
            slope_x=nan,
            slope_x_err=nan,
            intercept_x=nan,
            rms_y_before=nan,
            rms_y_after=nan,
        )

    c_ref = float(np.median(c)) if color_ref is None else float(color_ref)
    x = (c - c_ref) * tz
    X = np.column_stack([np.ones(n, dtype=np.float64), x])
    XtX_inv = np.linalg.inv(X.T @ X)

    by = XtX_inv @ (X.T @ dy)
    ry = dy - X @ by
    s2_y = float(np.sum(ry**2) / max(n - 2, 1))
    cov_y = s2_y * XtX_inv

    bx = XtX_inv @ (X.T @ dx)
    rx = dx - X @ bx
    s2_x = float(np.sum(rx**2) / max(n - 2, 1))
    cov_x = s2_x * XtX_inv

    return DcrFitResult(
        n=n,
        color_ref=c_ref,
        slope_y=float(by[1]),
        slope_y_err=float(np.sqrt(max(cov_y[1, 1], 0.0))),
        intercept_y=float(by[0]),
        slope_x=float(bx[1]),
        slope_x_err=float(np.sqrt(max(cov_x[1, 1], 0.0))),
        intercept_x=float(bx[0]),
        rms_y_before=float(np.std(dy, ddof=1)),
        rms_y_after=float(np.std(ry, ddof=1)),
    )


def decompose_color_knot_excess(
    dx_gal_arcsec: np.ndarray,
    dy_gal_arcsec: np.ndarray,
    sigma_star_x: float,
    sigma_star_y: float,
    sigma_phot_1d: float,
    clip_arcsec: float = 0.50,
    use_mad: bool = True,
) -> ColorKnotExcessSummary:
    """Decompose galaxy centroid scatter into star floor + photon noise + color-knot excess."""
    st = summarize_astrometric_residuals(dx_gal_arcsec, dy_gal_arcsec, clip_arcsec=clip_arcsec)
    if st.n == 0:
        nan = float("nan")
        return ColorKnotExcessSummary(0, nan, nan, float(sigma_phot_1d), nan, nan, nan, nan)

    sg_x = st.mad_x if use_mad else st.std_x
    sg_y = st.mad_y if use_mad else st.std_y
    sg_1d = float(np.sqrt(0.5 * (sg_x**2 + sg_y**2)))
    ss_1d = float(np.sqrt(0.5 * (sigma_star_x**2 + sigma_star_y**2)))

    ex_x = sg_x**2 - sigma_star_x**2 - sigma_phot_1d**2
    ex_y = sg_y**2 - sigma_star_y**2 - sigma_phot_1d**2
    ex_1d = 0.5 * (ex_x + ex_y)
    return ColorKnotExcessSummary(
        n=st.n,
        sigma_gal_1d=sg_1d,
        sigma_star_1d=ss_1d,
        sigma_phot_1d=float(sigma_phot_1d),
        sigma_color_knot_1d=float(np.sqrt(max(ex_1d, 0.0))),
        sigma_color_knot_x=float(np.sqrt(max(ex_x, 0.0))),
        sigma_color_knot_y=float(np.sqrt(max(ex_y, 0.0))),
        excess_var_1d=float(ex_1d),
    )


def sample_empirical_centroid_offsets_px(
    model: EmpiricalOffsetModel,
    n_objects: int,
    pixel_scale_arcsec: float,
    rng: np.random.Generator,
    colors: np.ndarray | None = None,
    tan_z: np.ndarray | None = None,
    tile_mu_x_arcsec: float = 0.0,
    tile_mu_y_arcsec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample per-object external-band centroid offsets ``(dx_px, dy_px)`` in pixels.

    Combines:
      - global + per-tile coherent WCS offset,
      - coherent N-S DCR offset ``dcr_slope_y * (color - color_ref) * tan_z + fixed_dcr_y``,
      - random anisotropic astrometric + color-knot Gaussian scatter, and
      - optional heavy-tail outlier mixture (for real-sky non-Gaussian wings).
    """
    dx = np.full(n_objects, model.global_mu_x + tile_mu_x_arcsec, dtype=np.float64)
    dy = np.full(n_objects, model.global_mu_y + tile_mu_y_arcsec + model.fixed_dcr_y, dtype=np.float64)

    if model.dcr_slope_y != 0.0 and colors is not None and tan_z is not None:
        c = np.asarray(colors, dtype=np.float64)
        tz = np.asarray(tan_z, dtype=np.float64)
        dy = dy + model.dcr_slope_y * (c - model.color_ref) * tz

    if model.sigma_rand_x > 0.0:
        dx = dx + rng.normal(0.0, model.sigma_rand_x, size=n_objects)
    if model.sigma_rand_y > 0.0:
        dy = dy + rng.normal(0.0, model.sigma_rand_y, size=n_objects)

    if model.outlier_frac > 0.0 and model.outlier_sigma > 0.0:
        is_out = rng.random(n_objects) < model.outlier_frac
        n_out = int(np.sum(is_out))
        if n_out > 0:
            dx[is_out] += rng.normal(0.0, model.outlier_sigma, size=n_out)
            dy[is_out] += rng.normal(0.0, model.outlier_sigma, size=n_out)

    return dx / float(pixel_scale_arcsec), dy / float(pixel_scale_arcsec)


@dataclass(frozen=True)
class PairedGenshearMetrics:
    """Tile-jackknife 90-deg CRN + ``+-g`` + ``+-e_PSF`` genshear calibration & leakage."""

    m: float
    m_err: float
    c1: float
    c1_err: float
    c2: float
    c2_err: float
    alpha_psf: float
    alpha_psf_err: float
    alpha_same: float
    alpha_same_err: float
    alpha_sel: float
    alpha_sel_err: float
    mean_R11: float
    fom_per_pair: float
    fom_per_pair_err: float
    sigma_e_eff: float
    det_frac: float
    n_pairs: int
    jk_m: tuple[float, ...] = ()
    jk_c1: tuple[float, ...] = ()
    jk_c2: tuple[float, ...] = ()
    jk_alpha: tuple[float, ...] = ()
    jk_fom: tuple[float, ...] = ()


@dataclass(frozen=True)
class PairedContrast:
    """Correlated tile-jackknife contrast ``arm - ref`` (and ``fom_ratio = arm / ref``)."""

    delta_m: float
    delta_m_err: float
    delta_c1: float
    delta_c1_err: float
    delta_c2: float
    delta_c2_err: float
    delta_alpha: float
    delta_alpha_err: float
    z_alpha: float
    fom_ratio: float
    fom_ratio_err: float


def _jk_se(vals: np.ndarray) -> float:
    ok = np.isfinite(vals)
    v = vals[ok]
    n = int(v.size)
    if n < 2:
        return float("nan")
    return float(np.sqrt((n - 1.0) / n * np.sum((v - np.mean(v)) ** 2)))


def score_paired_genshear(
    gs_ep: Mapping[str, np.ndarray],
    gs_em: Mapping[str, np.ndarray],
    gs_gp: Mapping[str, np.ndarray],
    gs_gm: Mapping[str, np.ndarray],
    pair_id: np.ndarray,
    tile_id: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    g_true: float = 0.02,
) -> PairedGenshearMetrics:
    """Exact paired ``+-e_PSF`` leakage + ``+-g`` shear calibration with tile jackknife."""
    _, inv = np.unique(pair_id, return_inverse=True)
    n_p = int(np.max(inv)) + 1
    tile_per_pair = np.empty(n_p, dtype=np.int64)
    tile_per_pair[inv] = tile_id
    _, blocks = np.unique(tile_per_pair, return_inverse=True)
    n_jk = int(np.max(blocks)) + 1

    def _valid(d: Mapping[str, np.ndarray]) -> np.ndarray:
        return (
            (d["flags"] == 0)
            & np.isfinite(d["w"])
            & (d["w"] > 0.0)
            & np.isfinite(d["e1"])
            & np.isfinite(d["e2"])
            & np.isfinite(d["Rw11"])
            & np.isfinite(d["Rw22"])
        )

    # +-g shear calibration
    ok_gp, ok_gm = _valid(gs_gp), _valid(gs_gm)
    w_gp = np.where(ok_gp, gs_gp["w"], 0.0)
    w_gm = np.where(ok_gm, gs_gm["w"], 0.0)
    we1_gp = np.where(ok_gp, w_gp * gs_gp["e1"], 0.0)
    we1_gm = np.where(ok_gm, w_gm * gs_gm["e1"], 0.0)
    we2_gp = np.where(ok_gp, w_gp * gs_gp["e2"], 0.0)
    we2_gm = np.where(ok_gm, w_gm * gs_gm["e2"], 0.0)
    r11_gp = np.where(ok_gp, gs_gp["Rw11"], 0.0)
    r11_gm = np.where(ok_gm, gs_gm["Rw11"], 0.0)
    r22_gp = np.where(ok_gp, gs_gp["Rw22"], 0.0)
    r22_gm = np.where(ok_gm, gs_gm["Rw22"], 0.0)

    p_we1_diff = np.bincount(inv, weights=0.5 * (we1_gp - we1_gm), minlength=n_p)
    p_we1_avg = np.bincount(inv, weights=0.5 * (we1_gp + we1_gm), minlength=n_p)
    p_we2_avg = np.bincount(inv, weights=0.5 * (we2_gp + we2_gm), minlength=n_p)
    p_r11 = np.bincount(inv, weights=0.5 * (r11_gp + r11_gm), minlength=n_p)
    p_r22 = np.bincount(inv, weights=0.5 * (r22_gp + r22_gm), minlength=n_p)
    p_w = np.bincount(inv, weights=0.5 * (w_gp + w_gm), minlength=n_p)
    p_wesq = np.bincount(inv, weights=0.5 * (we1_gp**2 + we1_gm**2), minlength=n_p)
    p_ndet = np.bincount(inv, weights=0.5 * ((w_gp > 0.05).astype(float) + (w_gm > 0.05).astype(float)), minlength=n_p)

    # +-e_PSF leakage with exact algebraic same + sel decomposition
    ok_ep, ok_em = _valid(gs_ep), _valid(gs_em)
    w_ep = np.where(ok_ep, gs_ep["w"], 0.0)
    w_em = np.where(ok_em, gs_em["w"], 0.0)
    e1_ep = np.where(ok_ep, gs_ep["e1"], 0.0)
    e1_em = np.where(ok_em, gs_em["e1"], 0.0)
    e2_ep = np.where(ok_ep, gs_ep["e2"], 0.0)
    e2_em = np.where(ok_em, gs_em["e2"], 0.0)
    r11_e = 0.5 * (np.where(ok_ep, gs_ep["Rw11"], 0.0) + np.where(ok_em, gs_em["Rw11"], 0.0))
    r22_e = 0.5 * (np.where(ok_ep, gs_ep["Rw22"], 0.0) + np.where(ok_em, gs_em["Rw22"], 0.0))

    same1 = 0.25 * (w_ep + w_em) * (e1_ep - e1_em)
    sel1 = 0.25 * (w_ep - w_em) * (e1_ep + e1_em)
    same2 = 0.25 * (w_ep + w_em) * (e2_ep - e2_em)
    sel2 = 0.25 * (w_ep - w_em) * (e2_ep + e2_em)

    p_nsame = np.bincount(inv, weights=e1_psf * same1 + e2_psf * same2, minlength=n_p)
    p_nsel = np.bincount(inv, weights=e1_psf * sel1 + e2_psf * sel2, minlength=n_p)
    p_den = np.bincount(inv, weights=(e1_psf**2) * r11_e + (e2_psf**2) * r22_e, minlength=n_p)

    def _eval(mask: np.ndarray) -> tuple[float, ...]:
        n_m = int(np.sum(mask))
        r11 = float(np.sum(p_r11[mask]))
        r22 = float(np.sum(p_r22[mask]))
        wsum = float(np.sum(p_w[mask]))
        den = float(np.sum(p_den[mask]))
        if n_m == 0 or abs(r11) <= 1e-12 or abs(den) <= 1e-18:
            return (float("nan"),) * 8
        m_v = float(np.sum(p_we1_diff[mask]) / (r11 * g_true) - 1.0)
        c1_v = float(np.sum(p_we1_avg[mask]) / r11)
        c2_v = float(np.sum(p_we2_avg[mask]) / r22) if abs(r22) > 1e-12 else float("nan")
        a_same = float(np.sum(p_nsame[mask]) / den)
        a_sel = float(np.sum(p_nsel[mask]) / den)
        a_tot = a_same + a_sel
        mean_r11 = float(r11 / max(wsum, 1e-12))
        fom_pp = float((r11 * r11) / max(float(np.sum(p_wesq[mask])), 1e-12) / n_m)
        return m_v, c1_v, c2_v, a_tot, a_same, a_sel, mean_r11, fom_pp

    full = _eval(np.ones(n_p, dtype=bool))
    jk = np.empty((n_jk, 8), dtype=np.float64)
    for b in range(n_jk):
        jk[b] = _eval(blocks != b)

    n_eff = float(np.sum(p_ndet))
    det_frac = float(n_eff / max(2.0 * n_p, 1.0))
    fom_tot = full[7] * n_p
    sig_e = float(np.sqrt(n_eff / max(fom_tot, 1e-12))) if np.isfinite(fom_tot) else float("nan")

    return PairedGenshearMetrics(
        m=float(full[0]),
        m_err=_jk_se(jk[:, 0]),
        c1=float(full[1]),
        c1_err=_jk_se(jk[:, 1]),
        c2=float(full[2]),
        c2_err=_jk_se(jk[:, 2]),
        alpha_psf=float(full[3]),
        alpha_psf_err=_jk_se(jk[:, 3]),
        alpha_same=float(full[4]),
        alpha_same_err=_jk_se(jk[:, 4]),
        alpha_sel=float(full[5]),
        alpha_sel_err=_jk_se(jk[:, 5]),
        mean_R11=float(full[6]),
        fom_per_pair=float(full[7]),
        fom_per_pair_err=_jk_se(jk[:, 7]),
        sigma_e_eff=sig_e,
        det_frac=det_frac,
        n_pairs=n_p,
        jk_m=tuple(float(x) for x in jk[:, 0]),
        jk_c1=tuple(float(x) for x in jk[:, 1]),
        jk_c2=tuple(float(x) for x in jk[:, 2]),
        jk_alpha=tuple(float(x) for x in jk[:, 3]),
        jk_fom=tuple(float(x) for x in jk[:, 7]),
    )


def compute_paired_contrast(
    arm: PairedGenshearMetrics, ref: PairedGenshearMetrics
) -> PairedContrast:
    """Correlated tile-jackknife difference/ratio between two CRN arms."""
    dm = float(arm.m - ref.m)
    dc1 = float(arm.c1 - ref.c1)
    dc2 = float(arm.c2 - ref.c2)
    da = float(arm.alpha_psf - ref.alpha_psf)
    fr = float(arm.fom_per_pair / ref.fom_per_pair) if abs(ref.fom_per_pair) > 1e-12 else float("nan")

    dm_err = _jk_se(np.asarray(arm.jk_m) - np.asarray(ref.jk_m))
    dc1_err = _jk_se(np.asarray(arm.jk_c1) - np.asarray(ref.jk_c1))
    dc2_err = _jk_se(np.asarray(arm.jk_c2) - np.asarray(ref.jk_c2))
    da_err = _jk_se(np.asarray(arm.jk_alpha) - np.asarray(ref.jk_alpha))
    fr_err = _jk_se(np.asarray(arm.jk_fom) / np.maximum(np.asarray(ref.jk_fom), 1e-12))
    z_a = float(da / da_err) if np.isfinite(da_err) and da_err > 1e-15 else float("nan")
    return PairedContrast(
        delta_m=dm,
        delta_m_err=dm_err,
        delta_c1=dc1,
        delta_c1_err=dc1_err,
        delta_c2=dc2,
        delta_c2_err=dc2_err,
        delta_alpha=da,
        delta_alpha_err=da_err,
        z_alpha=z_a,
        fom_ratio=fr,
        fom_ratio_err=fr_err,
    )


def compute_xi_plus_budget_frac(
    alpha_psf: float,
    rho0_xip: np.ndarray,
    rho1_xip: np.ndarray,
    rho2_xip: np.ndarray,
    xi_plus_fid: np.ndarray,
    *,
    beta: float = 1.0,
    budget_frac: float = 0.003,
) -> dict[str, object]:
    """Propagate ``alpha_PSF`` through star-only MegaCam ``rho_0, rho_1, rho_2``."""
    a = float(alpha_psf)
    b = float(beta)
    r0 = np.asarray(rho0_xip, dtype=np.float64)
    r1 = np.asarray(rho1_xip, dtype=np.float64)
    r2 = np.asarray(rho2_xip, dtype=np.float64)
    xi = np.asarray(xi_plus_fid, dtype=np.float64)
    dxi_leak = (a * a) * r0 + (2.0 * a * b) * r2
    dxi_tot = dxi_leak + (b * b) * r1
    max_leak = float(np.nanmax(np.abs(dxi_leak / xi)))
    max_tot = float(np.nanmax(np.abs(dxi_tot / xi)))
    return {
        "max_abs_frac_leakage_pct": 100.0 * max_leak,
        "max_abs_frac_total_pct": 100.0 * max_tot,
        "passes_0p3_pct_leakage": bool(max_leak <= budget_frac),
        "passes_0p3_pct_total": bool(max_tot <= budget_frac),
    }
