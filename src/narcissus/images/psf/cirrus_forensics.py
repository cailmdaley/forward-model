"""Galactic cirrus filamentary sky-gradient, curvature, shear, and lens forensics.

Provides reusable, tested utilities for Curiosity Delta Burst 21 on UNIONS/CFIS
MegaCam `r`-band coadds and 5-bin `frostz` (`L1–L4` + `L5_unwise_bright`) lenses:

1. Local 2D polynomial background fitting on strictly object-masked empty-sky
   coadd patches to measure linear sky gradients `(g_x, g_y)`, isotropic Laplacian
   curvature `nabla^2 B = h_xx + h_yy`, and anisotropic spin-2 quadrupole curvature
   `(q_1, q_2) = (h_xx - h_yy, 2 h_xy)` plus low-k sky power excess.
2. External Galactic dust/cirrus filament orientation (`phi_cirrus`) and gradient
   magnitude (`|grad I_dust|`) extraction in local tangent-plane coordinates, and
   spin-2 quadrupole alignment projections `(q_parallel, q_cross)`.
3. Synthetic cirrus background stamp generation (linear gradient, anisotropic
   quadrupole curvature, isotropic Laplacian curvature, and anisotropic power-law
   filamentary cirrus `P(k) ~ k^-alpha`) for controlled CRN shear-bias ladders.
4. Filament-frame shear residual decomposition `(Delta c_parallel, Delta c_perp)`
   and propagation into UNIONS cosmic-shear budgets (`|Delta m| < 3e-3`,
   `|Delta c| < 3e-4`, `Delta xi_+ / xi_+ < 0.30%`, spin-2 E/B-mode `Delta xi_B`).
5. Angular cross-correlation (`C_ell`, `w(theta)`), `E(B-V)`-decile trend, and
   linearized Fisher cosmology-bias propagation (`Delta S_8, Delta Omega_m`) for
   5-bin `frostz` 3x2pt lenses.

HARD BLINDING WALL: Strictly empty sky patches, external dust maps, injected
Euclid DR1-morphology mocks (zero Euclid Q1), and 3x2pt lens density systematics
ONLY. Never loads, computes, logs, or plots real UNIONS galaxy shear (`e1`, `e2`)
or unblinded cosmology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from narcissus.images.psf.coadd_boundary_forensics import MEGAMCAM_PIXEL_SCALE_ARCSEC

__all__ = [
    "CirrusBudgetThresholds",
    "PatchCirrusMetrics",
    "TileCirrusSummary",
    "compute_cirrus_additive_xi_impact",
    "compute_dust_tangent_gradient_and_orientation",
    "compute_ebv_decile_density_trend",
    "decompose_filament_aligned_shear",
    "fit_patch_background_polynomial",
    "make_cirrus_background_stamp",
    "measure_patch_cirrus_metrics",
    "project_cirrus_clustering_fisher_bias",
    "rotate_spin2_to_filament_frame",
    "summarize_tile_cirrus_patches",
]


@dataclass(frozen=True)
class CirrusBudgetThresholds:
    """UNIONS cosmic-shear and 3x2pt systematics budget thresholds."""

    max_abs_dm: float = 3.0e-3
    max_abs_dc: float = 3.0e-4
    max_frac_dxi_plus: float = 3.0e-3  # 0.30%
    max_sigma_cosmo_shift: float = 0.30


@dataclass(frozen=True)
class PatchCirrusMetrics:
    """Background gradient, quadratic curvature, and low-k excess on one empty patch."""

    c0: float
    gx_per_arcsec: float
    gy_per_arcsec: float
    grad_mag_per_arcsec: float
    grad_angle_rad: float
    hxx_per_arcsec2: float
    hxy_per_arcsec2: float
    hyy_per_arcsec2: float
    laplacian_per_arcsec2: float
    q1_per_arcsec2: float
    q2_per_arcsec2: float
    q_mag_per_arcsec2: float
    sigma_pix: float
    grad_mag_norm: float
    q_mag_norm: float
    laplacian_norm: float
    lowk_power_ratio: float


@dataclass(frozen=True)
class TileCirrusSummary:
    """Aggregated empty-sky cirrus metrics and filament alignment for one coadd tile."""

    n_patches: int
    sigma_pix_med: float
    grad_rms_per_arcsec: float
    grad_rms_norm: float
    q_rms_per_arcsec2: float
    q_rms_norm: float
    laplacian_rms_per_arcsec2: float
    laplacian_rms_norm: float
    lowk_power_ratio_med: float
    q_parallel_mean: float
    q_parallel_err: float
    q_cross_mean: float
    q_cross_err: float
    grad_parallel_mean: float
    grad_parallel_err: float
    grad_perp_mean: float
    grad_perp_err: float


def fit_patch_background_polynomial(
    patch: np.ndarray,
    pixel_scale_arcsec: float = MEGAMCAM_PIXEL_SCALE_ARCSEC,
) -> dict[str, float]:
    """Fit a 2D quadratic surface `B(x, y)` to a 2D empty-sky image patch.

    Model in tangent-plane arcsec coordinates `(x, y)` centered on the patch:
        B(x, y) = c0 + gx * x + gy * y + 0.5 * hxx * x^2 + hxy * x * y + 0.5 * hyy * y^2

    Returns the fitted coefficients plus Hessian invariants:
        - `laplacian = hxx + hyy` (spin-0 isotropic curvature)
        - `q1 = hxx - hyy`, `q2 = 2 * hxy` (spin-2 anisotropic quadrupole curvature)
    """
    arr = np.asarray(patch, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) < 5:
        raise ValueError(f"Expected 2D patch with shape >= (5, 5), got {arr.shape}")
    if pixel_scale_arcsec <= 0.0:
        raise ValueError("pixel_scale_arcsec must be positive")

    ny, nx = arr.shape
    y = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * float(pixel_scale_arcsec)
    x = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * float(pixel_scale_arcsec)
    xx, yy = np.meshgrid(x, y)

    xf = xx.ravel()
    yf = yy.ravel()
    zf = arr.ravel()
    good = np.isfinite(zf)
    if int(np.sum(good)) < 12:
        raise ValueError("Too few finite pixels in patch for 2D quadratic fit")

    xg = xf[good]
    yg = yf[good]
    zg = zf[good]

    design = np.column_stack(
        [
            np.ones_like(xg),
            xg,
            yg,
            0.5 * xg * xg,
            xg * yg,
            0.5 * yg * yg,
        ]
    )
    coeff, _, _, _ = np.linalg.lstsq(design, zg, rcond=None)
    c0, gx, gy, hxx, hxy, hyy = [float(v) for v in coeff]

    grad_mag = float(np.hypot(gx, gy))
    grad_angle = float(np.arctan2(gy, gx))
    laplacian = float(hxx + hyy)
    q1 = float(hxx - hyy)
    q2 = float(2.0 * hxy)
    q_mag = float(np.hypot(q1, q2))

    return {
        "c0": c0,
        "gx_per_arcsec": gx,
        "gy_per_arcsec": gy,
        "grad_mag_per_arcsec": grad_mag,
        "grad_angle_rad": grad_angle,
        "hxx_per_arcsec2": hxx,
        "hxy_per_arcsec2": hxy,
        "hyy_per_arcsec2": hyy,
        "laplacian_per_arcsec2": laplacian,
        "q1_per_arcsec2": q1,
        "q2_per_arcsec2": q2,
        "q_mag_per_arcsec2": q_mag,
    }


def measure_patch_cirrus_metrics(
    patch: np.ndarray,
    pixel_scale_arcsec: float = MEGAMCAM_PIXEL_SCALE_ARCSEC,
    lowk_cut_cycles_per_pix: float = 0.08,
) -> PatchCirrusMetrics:
    """Measure local gradient, quadratic curvature, and low-k power excess on a patch.

    `lowk_power_ratio` is the ratio of mean 2D FFT power in `0 < |k| <= lowk_cut`
    to the single-pixel variance `sigma_pix^2` (1.0 for pure white Gaussian noise;
    elevated above ~1.31 Lanczos-3 baseline when coherent cirrus structure is present).
    """
    arr = np.asarray(patch, dtype=np.float64)
    fit = fit_patch_background_polynomial(arr, pixel_scale_arcsec=pixel_scale_arcsec)

    med = float(np.nanmedian(arr))
    mad = float(np.nanmedian(np.abs(arr - med)))
    sigma_pix = float(1.4826 * mad) if mad > 0.0 else float(np.nanstd(arr))
    sigma_safe = max(sigma_pix, 1e-12)

    centered = np.where(np.isfinite(arr), arr - float(np.nanmean(arr)), 0.0)
    ny, nx = centered.shape
    p2d = np.abs(np.fft.fft2(centered)) ** 2 / float(ny * nx)
    ky = np.fft.fftfreq(ny)
    kx = np.fft.fftfreq(nx)
    kxx, kyy = np.meshgrid(kx, ky)
    kr = np.hypot(kxx, kyy)
    lowk_mask = (kr > 0.0) & (kr <= float(lowk_cut_cycles_per_pix))
    if np.any(lowk_mask):
        lowk_ratio = float(np.mean(p2d[lowk_mask]) / (sigma_safe**2))
    else:
        lowk_ratio = 1.0

    return PatchCirrusMetrics(
        c0=fit["c0"],
        gx_per_arcsec=fit["gx_per_arcsec"],
        gy_per_arcsec=fit["gy_per_arcsec"],
        grad_mag_per_arcsec=fit["grad_mag_per_arcsec"],
        grad_angle_rad=fit["grad_angle_rad"],
        hxx_per_arcsec2=fit["hxx_per_arcsec2"],
        hxy_per_arcsec2=fit["hxy_per_arcsec2"],
        hyy_per_arcsec2=fit["hyy_per_arcsec2"],
        laplacian_per_arcsec2=fit["laplacian_per_arcsec2"],
        q1_per_arcsec2=fit["q1_per_arcsec2"],
        q2_per_arcsec2=fit["q2_per_arcsec2"],
        q_mag_per_arcsec2=fit["q_mag_per_arcsec2"],
        sigma_pix=sigma_pix,
        grad_mag_norm=float(fit["grad_mag_per_arcsec"] / sigma_safe),
        q_mag_norm=float(fit["q_mag_per_arcsec2"] / sigma_safe),
        laplacian_norm=float(fit["laplacian_per_arcsec2"] / sigma_safe),
        lowk_power_ratio=lowk_ratio,
    )


def rotate_spin2_to_filament_frame(
    s1: np.ndarray | float,
    s2: np.ndarray | float,
    phi_rad: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a spin-2 quantity `(s1, s2)` into a filament frame at angle `phi_rad`.

    Returns `(s_parallel, s_cross)`:
        s_parallel =  s1 * cos(2*phi) + s2 * sin(2*phi)
        s_cross    = -s1 * sin(2*phi) + s2 * cos(2*phi)
    """
    a1 = np.asarray(s1, dtype=np.float64)
    a2 = np.asarray(s2, dtype=np.float64)
    ph = np.asarray(phi_rad, dtype=np.float64)
    c2 = np.cos(2.0 * ph)
    s2p = np.sin(2.0 * ph)
    s_par = a1 * c2 + a2 * s2p
    s_crs = -a1 * s2p + a2 * c2
    return np.asarray(s_par, dtype=np.float64), np.asarray(s_crs, dtype=np.float64)


def compute_dust_tangent_gradient_and_orientation(
    dust_grid: np.ndarray,
    grid_step_arcmin: float,
) -> dict[str, float]:
    """Compute local dust gradient, Hessian quadrupole, and filament angle on a tangent grid.

    Given a 2D tangent-plane cutout of an external dust/cirrus intensity or `E(B-V)` map
    (with x increasing West/East along image +x and y increasing North along image +y),
    fits a quadratic surface and defines the filament orientation `phi_cirrus`:
      - The dust gradient points perpendicular to a ridge/filament, so the ridge axis
        lies at `phi_grad_perp = arctan2(gy, gx) + pi/2`.
      - The Hessian quadrupole `(q1, q2) = (hxx - hyy, 2 hxy)` defines the principal
        curvature axis `phi_quad = 0.5 * arctan2(q2, q1)` (for a ridge along x,
        `hyy < 0` and `hxx ~ 0`, so `q1 > 0` and `phi_quad = 0`).
    """
    arr = np.asarray(dust_grid, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) < 5:
        raise ValueError(f"Expected 2D dust grid >= (5, 5), got {arr.shape}")
    fit = fit_patch_background_polynomial(arr, pixel_scale_arcsec=float(grid_step_arcmin))
    gx = fit["gx_per_arcsec"]  # per arcmin since step is arcmin
    gy = fit["gy_per_arcsec"]
    q1 = fit["q1_per_arcsec2"]
    q2 = fit["q2_per_arcsec2"]
    phi_grad = float(np.arctan2(gy, gx))
    phi_ridge_from_grad = float((phi_grad + 0.5 * np.pi) % np.pi)
    phi_ridge_from_hess = float((0.5 * np.arctan2(q2, q1)) % np.pi)
    return {
        "mean_dust": float(np.nanmean(arr)),
        "std_dust": float(np.nanstd(arr)),
        "gx_per_arcmin": gx,
        "gy_per_arcmin": gy,
        "grad_mag_per_arcmin": float(np.hypot(gx, gy)),
        "phi_grad_rad": phi_grad,
        "phi_ridge_from_grad_rad": phi_ridge_from_grad,
        "q1_per_arcmin2": q1,
        "q2_per_arcmin2": q2,
        "q_mag_per_arcmin2": float(np.hypot(q1, q2)),
        "phi_ridge_from_hess_rad": phi_ridge_from_hess,
    }


def summarize_tile_cirrus_patches(
    metrics_list: list[PatchCirrusMetrics],
    phi_cirrus_rad: float,
) -> TileCirrusSummary:
    """Aggregate per-patch cirrus metrics and test alignment with external `phi_cirrus_rad`."""
    n = len(metrics_list)
    if n == 0:
        raise ValueError("metrics_list must be non-empty")

    sig = np.array([m.sigma_pix for m in metrics_list], dtype=np.float64)
    gx = np.array([m.gx_per_arcsec for m in metrics_list], dtype=np.float64)
    gy = np.array([m.gy_per_arcsec for m in metrics_list], dtype=np.float64)
    gmag = np.array([m.grad_mag_per_arcsec for m in metrics_list], dtype=np.float64)
    gnorm = np.array([m.grad_mag_norm for m in metrics_list], dtype=np.float64)
    q1 = np.array([m.q1_per_arcsec2 for m in metrics_list], dtype=np.float64)
    q2 = np.array([m.q2_per_arcsec2 for m in metrics_list], dtype=np.float64)
    qmag = np.array([m.q_mag_per_arcsec2 for m in metrics_list], dtype=np.float64)
    qnorm = np.array([m.q_mag_norm for m in metrics_list], dtype=np.float64)
    lap = np.array([m.laplacian_per_arcsec2 for m in metrics_list], dtype=np.float64)
    lap_norm = np.array([m.laplacian_norm for m in metrics_list], dtype=np.float64)
    lowk = np.array([m.lowk_power_ratio for m in metrics_list], dtype=np.float64)

    q_par, q_crs = rotate_spin2_to_filament_frame(q1 / np.maximum(sig, 1e-12), q2 / np.maximum(sig, 1e-12), phi_cirrus_rad)
    c1 = float(np.cos(phi_cirrus_rad))
    s1 = float(np.sin(phi_cirrus_rad))
    g_par = (gx * c1 + gy * s1) / np.maximum(sig, 1e-12)
    g_perp = (-gx * s1 + gy * c1) / np.maximum(sig, 1e-12)

    denom = np.sqrt(float(max(n, 1)))
    return TileCirrusSummary(
        n_patches=n,
        sigma_pix_med=float(np.median(sig)),
        grad_rms_per_arcsec=float(np.sqrt(np.mean(gmag**2))),
        grad_rms_norm=float(np.sqrt(np.mean(gnorm**2))),
        q_rms_per_arcsec2=float(np.sqrt(np.mean(qmag**2))),
        q_rms_norm=float(np.sqrt(np.mean(qnorm**2))),
        laplacian_rms_per_arcsec2=float(np.sqrt(np.mean(lap**2))),
        laplacian_rms_norm=float(np.sqrt(np.mean(lap_norm**2))),
        lowk_power_ratio_med=float(np.median(lowk)),
        q_parallel_mean=float(np.mean(q_par)),
        q_parallel_err=float(np.std(q_par, ddof=1) / denom) if n > 1 else 0.0,
        q_cross_mean=float(np.mean(q_crs)),
        q_cross_err=float(np.std(q_crs, ddof=1) / denom) if n > 1 else 0.0,
        grad_parallel_mean=float(np.mean(g_par)),
        grad_parallel_err=float(np.std(g_par, ddof=1) / denom) if n > 1 else 0.0,
        grad_perp_mean=float(np.mean(g_perp)),
        grad_perp_err=float(np.std(g_perp, ddof=1) / denom) if n > 1 else 0.0,
    )


def make_cirrus_background_stamp(
    size: int,
    pixel_scale_arcsec: float = MEGAMCAM_PIXEL_SCALE_ARCSEC,
    grad_amp_per_arcsec: float = 0.0,
    grad_angle_rad: float = 0.0,
    q1_per_arcsec2: float = 0.0,
    q2_per_arcsec2: float = 0.0,
    laplacian_per_arcsec2: float = 0.0,
    filament_rms: float = 0.0,
    filament_alpha: float = 2.9,
    filament_angle_rad: float = 0.0,
    filament_anisotropy: float = 3.0,
    seed: int = 0,
) -> np.ndarray:
    """Generate a controlled 2D Galactic cirrus background stamp (zero-mean at center).

    Combines deterministic polynomial components:
      - linear gradient `(gx, gy) = grad_amp * (cos(theta), sin(theta))`
      - quadratic Hessian from `(laplacian, q1, q2)`:
          `hxx = 0.5 * (laplacian + q1)`, `hyy = 0.5 * (laplacian - q1)`, `hxy = 0.5 * q2`
    and an optional stochastic anisotropic power-law filamentary cirrus field with
    `P(k_par, k_perp) ~ (k_par^2 * aniso^2 + k_perp^2)^(-alpha/2)`, normalized to
    exact RMS `filament_rms` across the stamp.
    """
    if size < 5:
        raise ValueError(f"size must be >= 5, got {size}")
    coords = (np.arange(size, dtype=np.float64) - 0.5 * (size - 1)) * float(pixel_scale_arcsec)
    xx, yy = np.meshgrid(coords, coords)

    gx = float(grad_amp_per_arcsec) * float(np.cos(grad_angle_rad))
    gy = float(grad_amp_per_arcsec) * float(np.sin(grad_angle_rad))
    hxx = 0.5 * (float(laplacian_per_arcsec2) + float(q1_per_arcsec2))
    hyy = 0.5 * (float(laplacian_per_arcsec2) - float(q1_per_arcsec2))
    hxy = 0.5 * float(q2_per_arcsec2)

    bg = gx * xx + gy * yy + 0.5 * hxx * xx * xx + hxy * xx * yy + 0.5 * hyy * yy * yy

    if filament_rms > 0.0:
        rng = np.random.default_rng(int(seed))
        white = rng.standard_normal((size, size))
        ky = np.fft.fftfreq(size)
        kx = np.fft.fftfreq(size)
        kxx, kyy = np.meshgrid(kx, ky)
        ca = float(np.cos(filament_angle_rad))
        sa = float(np.sin(filament_angle_rad))
        # k_par along filament axis gets compressed (larger correlation length along filament)
        k_par = kxx * ca + kyy * sa
        k_perp = -kxx * sa + kyy * ca
        aniso = max(float(filament_anisotropy), 1.0)
        k_eff = np.hypot(aniso * k_par, k_perp)
        k_min = 1.0 / float(size)
        amp = np.where(k_eff > 0.0, (np.maximum(k_eff, k_min)) ** (-0.5 * float(filament_alpha)), 0.0)
        field = np.fft.ifft2(np.fft.fft2(white) * amp).real
        field -= float(np.mean(field))
        std = float(np.std(field))
        if std > 0.0:
            field *= float(filament_rms) / std
        bg = bg + field

    return np.asarray(bg, dtype=np.float64)


def decompose_filament_aligned_shear(
    c1: np.ndarray | float,
    c2: np.ndarray | float,
    phi_cirrus_rad: np.ndarray | float,
) -> dict[str, float]:
    """Project additive shear bias `(c1, c2)` onto cirrus filament frame `(c_par, c_perp)`.

    Here `c_par` is the spin-2 component aligned with/perpendicular to the filament axis
    (`cos(2 phi)` / `sin(2 phi)`) and `c_perp` is the 45-degree B-mode cross component.
    """
    c_par, c_crs = rotate_spin2_to_filament_frame(c1, c2, phi_cirrus_rad)
    c_par_arr = np.atleast_1d(c_par)
    c_crs_arr = np.atleast_1d(c_crs)
    n = int(c_par_arr.size)
    denom = np.sqrt(float(max(n, 1)))
    return {
        "c_parallel_mean": float(np.mean(c_par_arr)),
        "c_parallel_err": float(np.std(c_par_arr, ddof=1) / denom) if n > 1 else 0.0,
        "c_cross_mean": float(np.mean(c_crs_arr)),
        "c_cross_err": float(np.std(c_crs_arr, ddof=1) / denom) if n > 1 else 0.0,
    }


def compute_cirrus_additive_xi_impact(
    dc_parallel: float,
    dc_cross: float,
    dm_mean: float,
    cirrus_q_xi_plus: np.ndarray,
    cirrus_q_xi_minus: np.ndarray,
    cirrus_q_var: float,
    xi_plus_fiducial: np.ndarray,
) -> dict[str, Any]:
    """Propagate filament-aligned additive & multiplicative cirrus shear bias to `xi_+/-, xi_B`.

    Given:
      - `dc_parallel, dc_cross`: additive shear bias at the reference cirrus quadrupole RMS
      - `dm_mean`: multiplicative shear bias
      - `cirrus_q_xi_plus(theta), cirrus_q_xi_minus(theta)`: spin-2 spatial autocorrelation
        of the normalized cirrus quadrupole field across the UNIONS footprint
      - `cirrus_q_var`: zero-lag variance of that cirrus quadrupole field
      - `xi_plus_fiducial(theta)`: fiducial UNIONS cosmic-shear `xi_+(theta)`

    Computes:
      - Additive `Delta xi_+^add(theta) = (dc_par^2 + dc_crs^2) * (xi_+^q(theta) / var_q)`
      - Additive `Delta xi_-^add(theta) = (dc_par^2 + dc_crs^2) * (xi_-^q(theta) / var_q)`
      - Multiplicative `Delta xi_+^mult(theta) = (2 dm + dm^2) * xi_+^fid(theta)`
      - Total fractional `|Delta xi_+ / xi_+^fid|` (max and median across theta)
      - Approximate B-mode proxy `Delta xi_B(theta) = 0.5 * (Delta xi_+^add - Delta xi_-^add)`
        (exact upper bound for locally aligned filamentary curl power).
    """
    q_xip = np.asarray(cirrus_q_xi_plus, dtype=np.float64)
    q_xim = np.asarray(cirrus_q_xi_minus, dtype=np.float64)
    xip_fid = np.asarray(xi_plus_fiducial, dtype=np.float64)
    if not (q_xip.shape == q_xim.shape == xip_fid.shape):
        raise ValueError("Input correlation arrays must have identical shape")

    var_safe = max(float(cirrus_q_var), 1e-30)
    c2_tot = float(dc_parallel) ** 2 + float(dc_cross) ** 2
    dxi_p_add = c2_tot * (q_xip / var_safe)
    dxi_m_add = c2_tot * (q_xim / var_safe)
    dxi_p_mult = (2.0 * float(dm_mean) + float(dm_mean) ** 2) * xip_fid
    dxi_p_tot = dxi_p_add + dxi_p_mult

    frac_add = np.abs(dxi_p_add) / np.maximum(np.abs(xip_fid), 1e-15)
    frac_tot = np.abs(dxi_p_tot) / np.maximum(np.abs(xip_fid), 1e-15)
    dxi_b_proxy = 0.5 * (dxi_p_add - dxi_m_add)

    return {
        "dxi_plus_add": dxi_p_add.tolist(),
        "dxi_minus_add": dxi_m_add.tolist(),
        "dxi_plus_mult": dxi_p_mult.tolist(),
        "dxi_plus_tot": dxi_p_tot.tolist(),
        "dxi_b_proxy": dxi_b_proxy.tolist(),
        "max_abs_frac_dxi_plus_add": float(np.max(frac_add)),
        "max_abs_frac_dxi_plus_tot": float(np.max(frac_tot)),
        "med_abs_frac_dxi_plus_tot": float(np.median(frac_tot)),
        "max_abs_dxi_b_proxy": float(np.max(np.abs(dxi_b_proxy))),
    }


def compute_ebv_decile_density_trend(
    counts: np.ndarray,
    weights: np.ndarray,
    ebv: np.ndarray,
    completeness: np.ndarray,
    n_bins: int = 10,
    jackknife_regions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute fractional lens overdensity `delta_g` vs `E(B-V)` deciles with errors.

    For each `E(B-V)` quantile bin `b`, computes:
        n_b = sum_{i in b} (counts_i * weights_i) / sum_{i in b} completeness_i
        delta_b = n_b / n_bar - 1
    with optional delete-one spatial jackknife covariance/errors when `jackknife_regions`
    is provided, plus linear slope `d(delta_g) / dE(B-V)` and chi2 null test.
    """
    cnt = np.asarray(counts, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    e = np.asarray(ebv, dtype=np.float64)
    comp = np.asarray(completeness, dtype=np.float64)
    valid = np.isfinite(cnt) & np.isfinite(w) & np.isfinite(e) & np.isfinite(comp) & (comp > 0.0)
    cnt, w, e, comp = cnt[valid], w[valid], e[valid], comp[valid]
    if cnt.size < n_bins * 5:
        raise ValueError("Too few valid pixels for E(B-V) decile trend")

    edges = np.quantile(e, np.linspace(0.0, 1.0, int(n_bins) + 1))
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    bidx = np.clip(np.searchsorted(edges[1:-1], e, side="right"), 0, int(n_bins) - 1)

    wcnt = cnt * w
    nbar = float(np.sum(wcnt) / np.sum(comp))
    ebv_mean = np.zeros(n_bins, dtype=np.float64)
    delta = np.zeros(n_bins, dtype=np.float64)
    sigma = np.zeros(n_bins, dtype=np.float64)

    for b in range(n_bins):
        m = bidx == b
        ebv_mean[b] = float(np.mean(e[m]))
        nb = float(np.sum(wcnt[m]) / max(float(np.sum(comp[m])), 1e-12))
        delta[b] = nb / max(nbar, 1e-12) - 1.0
        # Poisson fallback
        sigma[b] = float(np.sqrt(max(float(np.sum(cnt[m] * (w[m] ** 2))), 1.0)) / max(float(np.sum(comp[m])) * nbar, 1e-12))

    if jackknife_regions is not None:
        jk = np.asarray(jackknife_regions)[valid]
        uniq = np.unique(jk)
        if uniq.size >= 4:
            n_jk = int(uniq.size)
            del_jk = np.zeros((n_jk, n_bins), dtype=np.float64)
            for j, reg in enumerate(uniq):
                keep = jk != reg
                nbar_j = float(np.sum(wcnt[keep]) / max(float(np.sum(comp[keep])), 1e-12))
                for b in range(n_bins):
                    m = keep & (bidx == b)
                    if np.any(m):
                        nb_j = float(np.sum(wcnt[m]) / max(float(np.sum(comp[m])), 1e-12))
                        del_jk[j, b] = nb_j / max(nbar_j, 1e-12) - 1.0
                    else:
                        del_jk[j, b] = delta[b]
            mean_jk = np.mean(del_jk, axis=0)
            var_jk = (n_jk - 1.0) / float(n_jk) * np.sum((del_jk - mean_jk[None, :]) ** 2, axis=0)
            sigma = np.maximum(np.sqrt(var_jk), 1e-6)

    # Weighted linear fit delta = a + slope * (E(B-V) - mean(E(B-V)))
    inv_v = 1.0 / np.maximum(sigma**2, 1e-12)
    x = ebv_mean - float(np.sum(inv_v * ebv_mean) / np.sum(inv_v))
    slope = float(np.sum(inv_v * x * delta) / max(float(np.sum(inv_v * x * x)), 1e-18))
    slope_err = float(1.0 / np.sqrt(max(float(np.sum(inv_v * x * x)), 1e-18)))
    chi2_null = float(np.sum((delta / np.maximum(sigma, 1e-12)) ** 2))
    ptp = float(np.max(delta) - np.min(delta))

    return {
        "ebv_mean": ebv_mean.tolist(),
        "delta_g": delta.tolist(),
        "sigma_delta_g": sigma.tolist(),
        "slope_per_mag": slope,
        "slope_err_per_mag": slope_err,
        "slope_snr": float(slope / max(slope_err, 1e-12)),
        "ptp_delta_g": ptp,
        "chi2_null": chi2_null,
        "dof": int(n_bins - 1),
        "rchi2_null": float(chi2_null / max(n_bins - 1, 1)),
    }


def project_cirrus_clustering_fisher_bias(
    delta_dv: np.ndarray,
    jacobian: np.ndarray,
    cov: np.ndarray,
    prior_prec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Linearized Fisher bias propagation `Delta theta = F^-1 J^T C^-1 Delta d`.

    Strictly operates on mock/Fisher derivatives and covariance (zero unblinding).
    Returns parameter biases `delta_theta`, 1-sigma marginalized errors `sigma_theta`,
    and shifts in sigma units `delta_theta_sigma`.
    """
    dd = np.asarray(delta_dv, dtype=np.float64).ravel()
    J = np.asarray(jacobian, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64)
    if J.ndim != 2 or J.shape[0] != dd.size or C.shape != (dd.size, dd.size):
        raise ValueError(
            f"Incompatible shapes: dd={dd.shape}, J={J.shape}, C={C.shape}"
        )

    C_sym = 0.5 * (C + C.T)
    C_inv_J = np.linalg.solve(C_sym, J)
    C_inv_dd = np.linalg.solve(C_sym, dd)
    fisher = J.T @ C_inv_J
    if prior_prec is not None:
        P = np.asarray(prior_prec, dtype=np.float64)
        if P.shape != fisher.shape:
            raise ValueError(f"prior_prec shape {P.shape} != fisher shape {fisher.shape}")
        fisher = fisher + P

    fisher_sym = 0.5 * (fisher + fisher.T)
    cov_theta = np.linalg.inv(fisher_sym)
    delta_theta = cov_theta @ (J.T @ C_inv_dd)
    sigma_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
    delta_sigma = delta_theta / np.maximum(sigma_theta, 1e-15)
    dchi2 = float(dd @ C_inv_dd)

    return {
        "delta_theta": delta_theta.tolist(),
        "sigma_theta": sigma_theta.tolist(),
        "delta_theta_sigma": delta_sigma.tolist(),
        "delta_chi2_dv": dchi2,
    }
