"""Unit tests for `narcissus.images.psf.cirrus_forensics` (Delta Burst 21)."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.cirrus_forensics import (
    CirrusBudgetThresholds,
    compute_cirrus_additive_xi_impact,
    compute_dust_tangent_gradient_and_orientation,
    compute_ebv_decile_density_trend,
    decompose_filament_aligned_shear,
    fit_patch_background_polynomial,
    make_cirrus_background_stamp,
    measure_patch_cirrus_metrics,
    project_cirrus_clustering_fisher_bias,
    rotate_spin2_to_filament_frame,
    summarize_tile_cirrus_patches,
)


def test_fit_patch_background_polynomial_exact_recovery() -> None:
    """Exact recovery of linear gradient, Laplacian, and spin-2 quadrupole on noiseless patch."""
    px = 0.1857
    stamp = make_cirrus_background_stamp(
        size=64,
        pixel_scale_arcsec=px,
        grad_amp_per_arcsec=0.25,
        grad_angle_rad=0.6,
        q1_per_arcsec2=0.04,
        q2_per_arcsec2=-0.03,
        laplacian_per_arcsec2=0.02,
    ) + 1.5

    fit = fit_patch_background_polynomial(stamp, pixel_scale_arcsec=px)
    assert np.isclose(fit["c0"], 1.5, atol=1e-10)
    assert np.isclose(fit["gx_per_arcsec"], 0.25 * np.cos(0.6), atol=1e-10)
    assert np.isclose(fit["gy_per_arcsec"], 0.25 * np.sin(0.6), atol=1e-10)
    assert np.isclose(fit["laplacian_per_arcsec2"], 0.02, atol=1e-10)
    assert np.isclose(fit["q1_per_arcsec2"], 0.04, atol=1e-10)
    assert np.isclose(fit["q2_per_arcsec2"], -0.03, atol=1e-10)
    assert np.isclose(fit["q_mag_per_arcsec2"], 0.05, atol=1e-10)

    # Also works cleanly when 20% of pixels are NaN-masked (simulating source masks)
    rng = np.random.default_rng(42)
    masked = stamp.copy()
    masked[rng.random(masked.shape) < 0.20] = np.nan
    fit_m = fit_patch_background_polynomial(masked, pixel_scale_arcsec=px)
    assert np.isclose(fit_m["q1_per_arcsec2"], 0.04, atol=1e-10)
    assert np.isclose(fit_m["q2_per_arcsec2"], -0.03, atol=1e-10)


def test_measure_patch_cirrus_metrics_lowk_excess_and_white_baseline() -> None:
    """White noise has low-k ratio ~ 1, while filamentary cirrus elevates low-k power."""
    rng = np.random.default_rng(123)
    white = rng.standard_normal((64, 64))
    m_white = measure_patch_cirrus_metrics(white, pixel_scale_arcsec=0.1857)
    assert 0.5 < m_white.lowk_power_ratio < 1.8
    assert np.isfinite(m_white.grad_mag_norm)
    assert np.isfinite(m_white.q_mag_norm)

    cirrus = make_cirrus_background_stamp(
        size=64,
        pixel_scale_arcsec=0.1857,
        filament_rms=1.2,
        filament_alpha=2.9,
        filament_angle_rad=0.4,
        filament_anisotropy=3.0,
        seed=7,
    )
    m_cirrus = measure_patch_cirrus_metrics(white + cirrus, pixel_scale_arcsec=0.1857)
    assert m_cirrus.lowk_power_ratio > 3.0 * m_white.lowk_power_ratio
    assert m_cirrus.grad_mag_norm > m_white.grad_mag_norm


def test_spin2_rotation_and_dust_filament_orientation() -> None:
    """Spin-2 rotation preserves norm and aligns ridge curvature with external dust angle."""
    phi = 0.35
    # Ridge along phi has negative curvature perpendicular to phi -> q_par > 0, q_crs = 0
    q1 = 0.08 * np.cos(2.0 * phi)
    q2 = 0.08 * np.sin(2.0 * phi)
    q_par, q_crs = rotate_spin2_to_filament_frame(q1, q2, phi)
    assert np.isclose(float(q_par), 0.08, atol=1e-12)
    assert np.isclose(float(q_crs), 0.0, atol=1e-12)

    # Synthetic ridge in a 2D dust grid along x (y-curvature < 0)
    coords = (np.arange(15, dtype=np.float64) - 7.0) * 1.0
    xx, yy = np.meshgrid(coords, coords)
    dust_ridge_x = 0.10 - 0.002 * (yy**2) + 0.001 * yy
    info = compute_dust_tangent_gradient_and_orientation(dust_ridge_x, grid_step_arcmin=1.0)
    assert info["q1_per_arcmin2"] > 0.0
    assert abs(np.sin(info["phi_ridge_from_hess_rad"])) < 1e-10
    assert abs(np.sin(info["phi_ridge_from_grad_rad"])) < 1e-10


def test_summarize_tile_cirrus_patches_alignment() -> None:
    """Tile summary detects coherent quadrupole alignment along phi_cirrus."""
    rng = np.random.default_rng(99)
    phi = 0.5
    q1 = 0.03 * np.cos(2.0 * phi)
    q2 = 0.03 * np.sin(2.0 * phi)
    metrics = []
    for _ in range(30):
        patch = rng.standard_normal((64, 64)) + make_cirrus_background_stamp(
            size=64, pixel_scale_arcsec=0.1857, q1_per_arcsec2=q1, q2_per_arcsec2=q2
        )
        metrics.append(measure_patch_cirrus_metrics(patch, pixel_scale_arcsec=0.1857))

    summary = summarize_tile_cirrus_patches(metrics, phi_cirrus_rad=phi)
    assert summary.n_patches == 30
    assert summary.q_parallel_mean > 0.02
    assert abs(summary.q_cross_mean) < 3.0 * summary.q_cross_err + 0.005


def test_decompose_filament_shear_and_xi_impact() -> None:
    """Filament-frame shear decomposition and xi_+ / xi_B propagation behave as expected."""
    phi = np.array([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0])
    c_true = 2.0e-4
    c1 = c_true * np.cos(2.0 * phi)
    c2 = c_true * np.sin(2.0 * phi)
    dec = decompose_filament_aligned_shear(c1, c2, phi)
    assert np.isclose(dec["c_parallel_mean"], c_true, atol=1e-12)
    assert np.isclose(dec["c_cross_mean"], 0.0, atol=1e-12)

    xip_fid = np.array([5e-5, 2e-5, 8e-6, 3e-6])
    q_xip = np.array([0.8, 0.5, 0.3, 0.1])
    q_xim = np.array([0.4, 0.2, 0.1, 0.02])
    imp = compute_cirrus_additive_xi_impact(
        dc_parallel=1.0e-4,
        dc_cross=0.0,
        dm_mean=5.0e-4,
        cirrus_q_xi_plus=q_xip,
        cirrus_q_xi_minus=q_xim,
        cirrus_q_var=1.0,
        xi_plus_fiducial=xip_fid,
    )
    budgets = CirrusBudgetThresholds()
    assert imp["max_abs_frac_dxi_plus_tot"] < budgets.max_frac_dxi_plus
    assert imp["max_abs_dxi_b_proxy"] > 0.0


def test_ebv_decile_trend_and_fisher_bias_projection() -> None:
    """E(B-V) decile trend recovers injected linear contamination and Fisher projects bias."""
    rng = np.random.default_rng(77)
    n_pix = 5000
    ebv = rng.uniform(0.01, 0.11, size=n_pix)
    comp = np.ones(n_pix)
    jk = rng.integers(0, 10, size=n_pix)
    true_slope = -1.5  # -15% over delta_ebv = 0.1
    lam = 20.0 * (1.0 + true_slope * (ebv - np.mean(ebv)))
    counts = rng.poisson(np.clip(lam, 1.0, None)).astype(np.float64)

    res_raw = compute_ebv_decile_density_trend(
        counts, np.ones(n_pix), ebv, comp, n_bins=10, jackknife_regions=jk
    )
    assert abs(res_raw["slope_per_mag"] - true_slope) < 3.0 * res_raw["slope_err_per_mag"]

    # After exact inverse weighting, slope should vanish
    w_exact = 20.0 / lam
    res_corr = compute_ebv_decile_density_trend(
        counts, w_exact, ebv, comp, n_bins=10, jackknife_regions=jk
    )
    assert abs(res_corr["slope_snr"]) < 3.5

    # Fisher projection exact check
    J = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    C = np.diag([0.01, 0.04, 0.02])
    true_shift = np.array([0.05, -0.02])
    dd = J @ true_shift
    fb = project_cirrus_clustering_fisher_bias(dd, J, C)
    assert np.allclose(fb["delta_theta"], true_shift, atol=1e-10)
    assert fb["delta_chi2_dv"] > 0.0


def test_validation_errors() -> None:
    """Invalid inputs raise clear ValueError exceptions."""
    with pytest.raises(ValueError):
        fit_patch_background_polynomial(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        make_cirrus_background_stamp(size=3)
    with pytest.raises(ValueError):
        project_cirrus_clustering_fisher_bias(np.zeros(3), np.zeros((2, 2)), np.eye(3))
