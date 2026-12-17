"""Unit tests for `narcissus.images.psf.coadd_correlated_noise_forensics`."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from narcissus.images.psf.coadd_correlated_noise_forensics import (
    compute_effective_noise_variance_ratio,
    compute_paired_diff_and_fom,
    compute_wcs_tangent_jacobian_shear,
    extract_empty_sky_patches,
    measure_2d_noise_power_and_acf,
    resize_power_spectrum_2d,
    synthesize_correlated_noise_batch,
    synthesize_correlated_noise_field,
)


def test_extract_empty_sky_patches_rejects_sources_and_weight_steps() -> None:
    rng = np.random.default_rng(42)
    ny, nx = 512, 512
    sigma_true = 2.5
    img = rng.normal(10.0, sigma_true, size=(ny, nx))
    wgt = np.full((ny, nx), 1.0 / (sigma_true ** 2), dtype=np.float64)

    # Inject a sharp N_exp weight step across the left half (x < 256)
    wgt[:, :256] *= 0.6
    # Inject a bright source in the bottom-right quadrant
    img[320:340, 320:340] += 50.0

    patches, meta = extract_empty_sky_patches(
        img,
        wgt,
        patch_size=64,
        n_patches=12,
        detect_sigma=4.0,
        dilate_radius_px=5,
        max_weight_rel_spread=0.05,
        border_margin_px=16,
        seed=7,
    )
    assert patches.shape[0] >= 4
    assert patches.shape[1:] == (64, 64)
    assert abs(meta["tile_sigma_mad"] - sigma_true) / sigma_true < 0.08
    # None of the accepted patches should contain the bright source
    assert float(np.max(np.abs(patches))) < 15.0


def test_measure_2d_noise_power_and_acf_white_noise_is_flat() -> None:
    rng = np.random.default_rng(123)
    sigma_true = 1.75
    patches = rng.normal(0.0, sigma_true, size=(200, 64, 64))
    res = measure_2d_noise_power_and_acf(patches, max_lag=4, apodize=True)

    assert res.n_patches == 200
    assert abs(res.sigma_pix - sigma_true) / sigma_true < 0.02
    assert abs(res.p_lowk_ratio - 1.0) < 0.06
    assert abs(res.p_highk_ratio - 1.0) < 0.06
    assert abs(res.rho_10) < 0.015
    assert abs(res.rho_01) < 0.015
    assert abs(res.rho_11) < 0.015
    assert abs(res.e_noise_1) < 0.02
    assert abs(res.e_noise_2) < 0.02
    assert abs(res.excess_kurtosis) < 0.05


def test_measure_2d_noise_power_and_acf_detects_lowpass_and_anisotropy() -> None:
    rng = np.random.default_rng(321)
    raw = rng.normal(0.0, 1.0, size=(240, 64, 64))
    # Stronger smoothing along x than y -> lower power at high kx -> P_x < P_y -> e_noise_1 < 0, rho_10 > rho_01
    corr = np.empty_like(raw)
    for i in range(len(raw)):
        corr[i] = ndimage.gaussian_filter(raw[i], sigma=(0.35, 0.75))

    res = measure_2d_noise_power_and_acf(corr, max_lag=4, apodize=True)
    assert res.p_lowk_ratio > 2.0
    assert res.p_highk_ratio < 0.85
    assert res.rho_10 > res.rho_01 + 0.15
    assert res.e_noise_1 < -0.10
    assert res.e_noise_1_midk < -0.20
    assert abs(res.e_noise_2) < 0.04


def test_effective_noise_variance_ratio_white_and_lowpass() -> None:
    m = 64
    white = np.ones((m, m), dtype=np.float64)
    r_white = compute_effective_noise_variance_ratio(white)
    assert r_white.gs_moment_b_ratio == pytest.approx(1.0, abs=1e-12)
    assert r_white.gs_moment_a1_ratio == pytest.approx(1.0, abs=1e-12)
    assert r_white.gs_moment_a2_ratio == pytest.approx(1.0, abs=1e-12)
    assert r_white.gs_flux_ratio == pytest.approx(1.0, abs=1e-12)
    assert r_white.mcal_aperture_ratio == pytest.approx(1.0, abs=1e-12)
    assert r_white.mcal_reconv_ratio == pytest.approx(1.0, abs=1e-12)
    assert abs(r_white.gs_aniso_a1_vs_a2) < 1e-12
    assert abs(r_white.mcal_aniso_x_vs_y) < 1e-12

    # Low-pass Lanczos-like spectrum: P(k) = exp(-0.18 * (kx^2 + ky^2)) normalized to unit mean
    k = np.fft.fftshift(np.fft.fftfreq(m)) * (2.0 * np.pi)
    kx, ky = np.meshgrid(k, k)
    p = np.exp(-0.18 * (kx * kx + ky * ky))
    p /= np.mean(p)
    r_lp = compute_effective_noise_variance_ratio(p)
    assert r_lp.gs_moment_b_ratio > 1.3
    assert r_lp.mcal_aperture_ratio > 1.3
    assert r_lp.gs_flux_ratio > r_lp.gs_moment_a1_ratio  # flux kernel is more low-k concentrated than quadrupole


def test_wcs_tangent_jacobian_shear_recovers_scale_and_sheared_cd() -> None:
    scale_deg = 0.18577 / 3600.0
    h = fits.Header()
    h["NAXIS"] = 2
    h["NAXIS1"] = 10000
    h["NAXIS2"] = 10000
    h["CTYPE1"] = "RA---TAN"
    h["CTYPE2"] = "DEC--TAN"
    h["CRVAL1"] = 200.0
    h["CRVAL2"] = 60.0
    h["CRPIX1"] = 5000.0
    h["CRPIX2"] = 5000.0
    h["CD1_1"] = -scale_deg
    h["CD1_2"] = 0.0
    h["CD2_1"] = 0.0
    h["CD2_2"] = scale_deg

    s_nom = compute_wcs_tangent_jacobian_shear(h, n_grid=3)
    assert s_nom.pixel_scale_center_arcsec == pytest.approx(0.18577, rel=1e-4)
    assert abs(s_nom.g1_center) < 1e-5
    assert abs(s_nom.g2_center) < 1e-5
    assert s_nom.g_tot_corner_max < 1e-4  # 0.5 deg TAN tile has tiny ~1e-5 tangent distortion
    assert not s_nom.has_sip_or_pv

    # Now apply a known shear (g1 = +0.02, g2 = -0.01) to the CD matrix
    g1_in, g2_in = 0.02, -0.01
    norm = np.sqrt(1.0 - g1_in ** 2 - g2_in ** 2)
    h["CD1_1"] = -scale_deg * (1.0 + g1_in) / norm
    h["CD1_2"] = -scale_deg * g2_in / norm
    h["CD2_1"] = scale_deg * g2_in / norm
    h["CD2_2"] = scale_deg * (1.0 - g1_in) / norm

    s_sh = compute_wcs_tangent_jacobian_shear(h, n_grid=3)
    assert s_sh.g1_center == pytest.approx(g1_in, abs=2e-4)
    assert s_sh.g2_center == pytest.approx(g2_in, abs=2e-4)


def test_synthesize_correlated_noise_matches_target_spectrum_and_variance() -> None:
    m_in = 64
    k = np.fft.fftshift(np.fft.fftfreq(m_in)) * (2.0 * np.pi)
    kx, ky = np.meshgrid(k, k)
    p_target = np.exp(-0.25 * (kx * kx) - 0.08 * (ky * ky))
    p_target /= np.mean(p_target)

    p_resized = resize_power_spectrum_2d(p_target, (63, 63))
    assert p_resized.shape == (63, 63)
    assert np.mean(p_resized) == pytest.approx(1.0, abs=1e-12)

    rng = np.random.default_rng(999)
    sigma_in = 3.2
    batch = synthesize_correlated_noise_batch(p_target, sigma_in, n_stamps=250, stamp_size=63, rng=rng)
    assert batch.shape == (250, 63, 63)

    # Single-field API smoke check
    one = synthesize_correlated_noise_field(p_target, sigma_in, (63, 63), rng)
    assert one.shape == (63, 63)

    meas = measure_2d_noise_power_and_acf(batch, max_lag=3, apodize=False)
    assert abs(meas.sigma_pix - sigma_in) / sigma_in < 0.025
    assert meas.p_lowk_ratio > 1.5
    assert meas.e_noise_1 < -0.10


def test_compute_paired_diff_and_fom_jackknife_cancellation() -> None:
    jk_ref = np.array([0.01, -0.01, 0.02, -0.02, 0.0, 0.01, -0.01, 0.0])
    # Arm differs by a constant +0.005 on every jackknife block -> CRN diff error should be ~0!
    jk_arm = jk_ref + 0.005
    res_ref = {
        "m1": 0.0, "m1_err": 0.01, "m2": 0.0, "m2_err": 0.01,
        "c1": 0.0, "c1_err": 1e-3, "c2": 0.0, "c2_err": 1e-3,
        "sigma_e": 0.25, "det_frac": 0.90, "fom_per_pair": 14.4,
        "jk_m1": jk_ref, "jk_m2": jk_ref, "jk_c1": jk_ref * 0.1, "jk_c2": jk_ref * 0.1,
    }
    res_arm = {
        "m1": 0.005, "m1_err": 0.01, "m2": 0.001, "m2_err": 0.01,
        "c1": 2e-4, "c1_err": 1e-3, "c2": -1e-4, "c2_err": 1e-3,
        "sigma_e": 0.275, "det_frac": 0.855, "fom_per_pair": 11.3,
        "jk_m1": jk_arm, "jk_m2": jk_ref + 0.001, "jk_c1": jk_ref * 0.1 + 2e-4, "jk_c2": jk_ref * 0.1 - 1e-4,
    }
    diff = compute_paired_diff_and_fom(res_arm, res_ref)
    assert diff["dm1"] == pytest.approx(0.005)
    assert diff["dm2"] == pytest.approx(0.001)
    assert diff["dm_aniso"] == pytest.approx(0.004)
    assert diff["dm1_err"] < 1e-12
    assert diff["dm_aniso_err"] < 1e-12
    assert diff["sigma_e_rel_diff"] == pytest.approx(0.10)
    assert diff["det_frac_diff"] == pytest.approx(-0.045)
