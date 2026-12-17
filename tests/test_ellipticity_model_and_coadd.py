"""Unit tests for MegaCam PSF ellipticity closure (`ellipticity_model`) and multi-exposure coadd stacking (`coadd`)."""

from __future__ import annotations

import galsim
import numpy as np
import pytest

from narcissus.images.psf import (
    MegaCamDitherPattern,
    PsfEllipticityModel,
    apply_ellipticity_shear_to_stamp,
    build_default_megacam_dither,
    coadd_coverage_mask,
    decompose_megacam_psf_ellipticity,
    fit_psf_ellipticity_model,
    predict_psf_ellipticity,
    sample_tracking_ellipticity,
    stack_coadd_galaxy_stamps,
    stack_coadd_psf_stamps,
)


def _hsm_moments(stamp: np.ndarray, pixel_scale: float = 0.187) -> tuple[float, float, float]:
    im = galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=pixel_scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    assert res.moments_status == 0
    return (
        float(res.observed_shape.g1),
        float(res.observed_shape.g2),
        float(2.0 * (res.moments_sigma * pixel_scale) ** 2),
    )


def test_fit_psf_ellipticity_model_recovers_static_zenith_and_tracking():
    """Night-grouped CV recovers static focal-plane, zenith DCR, and coherent tracking variance."""
    rng = np.random.default_rng(12345)
    n_exp = 60
    n_stars_per_exp = 80
    n_ccds = 4

    exp_airmass = rng.uniform(1.02, 1.65, size=n_exp)
    exp_phi_zen = rng.uniform(0.0, np.pi, size=n_exp)
    exp_wind_speed = rng.uniform(2.0, 12.0, size=n_exp)
    exp_phi_wind = rng.uniform(0.0, np.pi, size=n_exp)
    exp_dome_az = rng.uniform(0.0, 360.0, size=n_exp)
    exp_night = np.arange(n_exp, dtype=np.int64) // 2  # 15 distinct nights

    # True physical components
    ccd_static_e1 = np.array([+0.025, -0.020, +0.015, -0.022])
    ccd_static_e2 = np.array([-0.018, +0.022, -0.012, +0.019])
    true_c_zen = 0.012
    true_sig_track = 0.020
    track_e1 = rng.normal(0.0, true_sig_track, size=n_exp)
    track_e2 = rng.normal(0.0, true_sig_track, size=n_exp)

    exp_idx = np.repeat(np.arange(n_exp, dtype=np.int64), n_stars_per_exp)
    night_id = exp_night[exp_idx]
    ccd = rng.integers(0, n_ccds, size=len(exp_idx))
    x = rng.uniform(1.0, 2048.0, size=len(exp_idx))
    y = rng.uniform(1.0, 4612.0, size=len(exp_idx))

    tan2z = exp_airmass[exp_idx] ** 2 - 1.0
    e1 = (
        ccd_static_e1[ccd]
        + true_c_zen * tan2z * np.cos(2.0 * exp_phi_zen[exp_idx])
        + track_e1[exp_idx]
        + rng.normal(0.0, 0.010, size=len(exp_idx))
    )
    e2 = (
        ccd_static_e2[ccd]
        + true_c_zen * tan2z * np.sin(2.0 * exp_phi_zen[exp_idx])
        + track_e2[exp_idx]
        + rng.normal(0.0, 0.010, size=len(exp_idx))
    )

    model, cv, fold_models, fold_ids = fit_psf_ellipticity_model(
        exp_idx, night_id, ccd, x, y, e1, e2,
        exp_airmass=exp_airmass, exp_phi_zen=exp_phi_zen,
        exp_wind_speed=exp_wind_speed, exp_phi_wind=exp_phi_wind,
        exp_dome_az=exp_dome_az,
        n_folds=5, n_ccds=n_ccds, nx=2, ny=2, shrink_n0=5.0, ridge=1.0,
    )
    assert isinstance(model, PsfEllipticityModel)
    assert len(fold_models) == 5
    assert np.all((fold_ids >= 0) & (fold_ids < 5))
    # Verify strict night grouping: every night appears in exactly one fold
    for n in np.unique(night_id):
        assert len(np.unique(fold_ids[night_id == n])) == 1

    assert cv["oof_r2_full_deterministic"] > 0.30
    assert cv["oof_corr_e1"] > 0.55
    assert cv["oof_corr_e2"] > 0.55
    assert abs(model.zenith_e_coeff_tan2z - true_c_zen) < 0.008
    assert 0.010 < model.sigma_track_e1 < 0.035
    assert 0.010 < model.sigma_track_e2 < 0.035

    decomp = decompose_megacam_psf_ellipticity(
        exp_idx, ccd, x, y, e1, e2,
        exp_airmass=exp_airmass, exp_phi_zen=exp_phi_zen,
        exp_wind_speed=exp_wind_speed, exp_phi_wind=exp_phi_wind,
        exp_dome_az=exp_dome_az, model=model,
    )
    assert decomp["e_rms_total"] > 0.03
    assert decomp["frac_var_static_fp"] > 0.25
    assert decomp["frac_var_coherent_tracking_resid"] > 0.15

    # Stochastic tracking sampler reproduces target variance
    s1, s2 = sample_tracking_ellipticity(model, 5000, np.random.default_rng(7))
    assert abs(np.std(s1) - model.sigma_track_e1) < 0.002
    assert abs(np.std(s2) - model.sigma_track_e2) < 0.002

    # Summary dict serialization
    summ = model.to_summary_dict()
    assert summ["n_ccds"] == n_ccds
    assert summ["static_e_rms"] > 0.015


def test_apply_ellipticity_shear_to_stamp_shifts_e_and_preserves_flux():
    """Applying physical shear `(de1, de2)` shifts HSM ellipticity accurately and keeps unit sum."""
    psf = galsim.Moffat(beta=3.5, fwhm=0.70)
    stamp = psf.drawImage(nx=33, ny=33, scale=0.187).array.astype(np.float64)
    stamp /= float(stamp.sum())
    e1_0, e2_0, t_0 = _hsm_moments(stamp)

    sheared = apply_ellipticity_shear_to_stamp(stamp, 0.035, -0.025, pixel_scale=0.187)
    assert abs(float(sheared.sum()) - 1.0) < 1e-10
    e1_1, e2_1, t_1 = _hsm_moments(sheared)
    assert abs((e1_1 - e1_0) - 0.035) < 0.003
    assert abs((e2_1 - e2_0) - (-0.025)) < 0.003
    assert abs(t_1 / t_0 - 1.0) < 0.015


def test_megacam_dither_coverage_and_coadd_stacking():
    """5-exp dither produces realistic chip-gap coverage drops and accurate coadd PSF stacking."""
    pattern = build_default_megacam_dither(n_exp=5)
    assert isinstance(pattern, MegaCamDitherPattern)
    assert pattern.n_exp == 5
    assert abs(sum(pattern.exp_weights) - 1.0) < 1e-12

    rng = np.random.default_rng(99)
    u = rng.uniform(-900.0, 900.0, size=5000)
    v = rng.uniform(-900.0, 900.0, size=5000)
    cov = coadd_coverage_mask(u, v, pattern)
    assert cov.shape == (5000, 5)
    n_eff = cov.sum(axis=1)
    # Most positions covered by all 5 exposures, ~15-25% hit a chip gap on >=1 exposure
    frac_gap = float(np.mean(n_eff < 5))
    assert 0.05 < frac_gap < 0.40

    # Stack 5 distinct Moffat PSFs and verify coadd PSF moments match weighted mixture
    fwhms = [0.58, 0.65, 0.72, 0.79, 0.86]
    e1s = [0.03, -0.02, 0.01, -0.03, 0.02]
    stamps = []
    for fw, e1 in zip(fwhms, e1s):
        im = galsim.Moffat(beta=3.5, fwhm=fw).shear(g1=e1, g2=0.0).drawImage(nx=41, ny=41, scale=0.187).array
        stamps.append(im / float(im.sum()))
    w = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    coadd_psf = stack_coadd_psf_stamps(stamps, w, pixel_scale=0.187)
    assert abs(float(coadd_psf.sum()) - 1.0) < 1e-10
    e1_c, e2_c, t_c = _hsm_moments(coadd_psf)
    assert abs(e2_c) < 1e-3
    assert 0.12 < t_c < 0.30

    # Dropping exposure 0 (sharpest, +0.03) shifts coadd size upward and e1 downward
    cov_drop0 = np.array([False, True, True, True, True])
    coadd_drop0 = stack_coadd_psf_stamps(stamps, w, coverage=cov_drop0, pixel_scale=0.187)
    e1_d, _, t_d = _hsm_moments(coadd_drop0)
    assert t_d > t_c
    assert e1_d < e1_c

    # Galaxy stamp stacking preserves total flux
    gal_stack = stack_coadd_galaxy_stamps(
        [10.0 * s for s in stamps], w, coverage=cov_drop0, pixel_scale=0.187
    )
    assert abs(float(gal_stack.sum()) - 10.0) < 1e-6
