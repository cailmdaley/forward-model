"""Unit tests for River 1 Wave 21 multi-epoch vs coadd decoupled genshear closure."""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.observe.unions_multiepoch_genshear import (
    DELTA_IQ_LADDER_ARCSEC,
    N_TOMO_BINS,
    T_from_gaussian_fwhm,
    UNIONS_N_EFF_FID,
    UNIONS_SIGMA_E_FID,
    build_controlled_heterogeneity_stack,
    coadd_exposure_stamps,
    compute_coadd_weights,
    estimate_star_sky_noise_proxy,
    extract_unions_exposure_stacks,
    gaussian_fwhm_from_T,
    lanczos3_noise_variance_factor,
    lanczos3_shift_2d,
    pooled_shear_metrics,
    propagate_multiepoch_to_unions_fisher,
    select_stratified_stacks,
    summarize_tile_heterogeneity,
)


def test_psf_size_and_sky_noise_proxy() -> None:
    fwhm = np.array([0.50, 0.70, 0.95])
    T = T_from_gaussian_fwhm(fwhm)
    np.testing.assert_allclose(gaussian_fwhm_from_T(T), fwhm, rtol=1e-12)
    assert math.isclose(float(gaussian_fwhm_from_T(0.1875)), 0.721, abs_tol=0.005)

    # Doubling SNR at fixed mag & T should halve sky noise proxy
    mag = np.full(10, 21.0)
    Tp = np.full(10, 0.18)
    sig1 = estimate_star_sky_noise_proxy(mag, np.full(10, 20.0), Tp)
    sig2 = estimate_star_sky_noise_proxy(mag, np.full(10, 40.0), Tp)
    np.testing.assert_allclose(sig1 / sig2, 2.0, rtol=1e-12)


def test_extract_unions_exposure_stacks_and_summary() -> None:
    rng = np.random.default_rng(12345)
    # Build 12 synthetic tiles with n_exp in {3, 4, 5}, 25 stars per (tile, exp)
    exp_list, ra_list, dec_list, p1_list, p2_list, tp_list, snr_list, mag_list = (
        [], [], [], [], [], [], [], []
    )
    exp_names = []
    e_counter = 0
    ra_step = 0.5 / math.cos(math.radians(35.25))
    for ti in range(12):
        n_ep = 3 + (ti % 3)
        ra0 = ra_step * (200 + 2 * ti + 0.5)
        dec0 = 35.25
        for k in range(n_ep):
            exp_names.append(f"E{e_counter:05d}")
            iq_k = 0.55 + (0.08 + 0.01 * ti) * k
            sig_factor = 1.0 + 0.25 * k
            n_st = 25
            exp_list.append(np.full(n_st, e_counter, dtype=np.int64))
            ra_list.append(ra0 + rng.uniform(-0.15, 0.15, n_st))
            dec_list.append(dec0 + rng.uniform(-0.15, 0.15, n_st))
            p1_list.append(np.full(n_st, 0.02 * (k - 1)) + rng.normal(0, 0.002, n_st))
            p2_list.append(np.full(n_st, -0.015 * k) + rng.normal(0, 0.002, n_st))
            tp_k = float(T_from_gaussian_fwhm(iq_k))
            tp_list.append(np.full(n_st, tp_k))
            mags = rng.uniform(20.6, 21.8, n_st)
            mag_list.append(mags)
            flux_rel = 10.0 ** (-0.4 * (mags - 21.0))
            snr_list.append(flux_rel / (0.02 * sig_factor * math.sqrt(tp_k)))
            e_counter += 1

    stacks = extract_unions_exposure_stacks(
        np.concatenate(exp_list),
        np.concatenate(ra_list),
        np.concatenate(dec_list),
        np.concatenate(p1_list),
        np.concatenate(p2_list),
        np.concatenate(tp_list),
        np.concatenate(snr_list),
        np.concatenate(mag_list),
        exp_names,
        min_stars_per_tile_exp=15,
    )
    assert len(stacks) == 12
    for st in stacks:
        assert st["n_exp"] in (3, 4, 5)
        assert st["delta_iq"] > 0.15
        assert st["w_ratio"] > 1.5
        assert math.isclose(sum(st["w_ivar"]), 1.0, abs_tol=1e-12)
        assert math.isclose(sum(st["w_seeing"]), 1.0, abs_tol=1e-12)

    summ = summarize_tile_heterogeneity(stacks)
    assert summ["n_tiles_total"] == 12
    assert set(summ["quartiles"].keys()) == {"Q1", "Q2", "Q3", "Q4", "P95_extreme"}

    sel = select_stratified_stacks(stacks, n_per_quartile=2, n_p95=1, seed=7)
    assert len(sel) >= 8


def test_controlled_heterogeneity_ladder_monotonic() -> None:
    diqs = []
    for diq in DELTA_IQ_LADDER_ARCSEC:
        st = build_controlled_heterogeneity_stack(diq, n_exp=4, iq_center=0.70, seed=42)
        assert st["n_exp"] == 4
        assert math.isclose(st["delta_iq"], diq, abs_tol=1e-6)
        assert math.isclose(sum(st["w_ivar"]), 1.0, abs_tol=1e-12)
        assert math.isclose(sum(st["w_seeing"]), 1.0, abs_tol=1e-12)
        diqs.append(st["delta_iq"])
    assert diqs == sorted(diqs)


def test_lanczos3_shift_flux_and_variance_conservation() -> None:
    # Smooth 2D Gaussian centered at (16, 16)
    y, x = np.mgrid[:33, :33].astype(np.float64)
    sig = 2.5
    img = np.exp(-0.5 * (((x - 16.0) ** 2 + (y - 16.0) ** 2) / (sig * sig)))
    img /= np.sum(img)

    dx, dy = 0.37, -0.28
    shifted = lanczos3_shift_2d(img, dx, dy)
    assert math.isclose(float(np.sum(shifted)), 1.0, abs_tol=1e-5)

    cx = float(np.sum(x * shifted) / np.sum(shifted))
    cy = float(np.sum(y * shifted) / np.sum(shifted))
    # Lanczos-3 windowed sinc has a known ~0.013 px first-moment ripple at fractional shift 0.37
    assert abs(cx - (16.0 + dx)) < 0.02
    assert abs(cy - (16.0 + dy)) < 0.02
    # At exact half-pixel shift, Lanczos-3 is symmetric and centroid-exact
    sh_half = lanczos3_shift_2d(img, 0.5, -0.5)
    assert abs(float(np.sum(x * sh_half) / np.sum(sh_half)) - 16.5) < 1e-6

    # Verify analytic noise variance attenuation factor against Monte Carlo white noise
    rng = np.random.default_rng(99)
    noise = rng.normal(0.0, 1.0, size=(200, 200))
    sh_noise = lanczos3_shift_2d(noise, dx, dy)
    emp_var = float(np.var(sh_noise[10:-10, 10:-10]))
    ana_var = lanczos3_noise_variance_factor(dx, dy)
    assert abs(emp_var - ana_var) / ana_var < 0.03


def test_coadd_weights_and_psf_weighting_bug() -> None:
    sigs = np.array([0.8, 1.0, 1.4, 1.8])
    iqs = np.array([0.55, 0.65, 0.80, 0.95])
    w_iv = compute_coadd_weights(sigs, iqs, mode="ivar")
    w_see = compute_coadd_weights(sigs, iqs, mode="seeing_ivar")
    # Seeing-weighted coadd puts strictly MORE weight on the sharpest exposure
    assert w_see[0] > w_iv[0]
    assert w_see[-1] < w_iv[-1]

    # Build 4 PSF stamps of differing width
    y, x = np.mgrid[:31, :31].astype(np.float64) - 15.0
    psfs = np.zeros((4, 31, 31), dtype=np.float64)
    for k, iq in enumerate(iqs):
        sp = iq / (2.35482 * 0.18577)
        p = np.exp(-0.5 * (x * x + y * y) / (sp * sp))
        psfs[k] = p / np.sum(p)

    imgs = psfs.copy()
    _, psf_exact, sig_exact = coadd_exposure_stamps(
        imgs, psfs, sigs, np.zeros(4), np.zeros(4), iqs,
        image_weight_mode="ivar", psf_weight_mode="matched", resample_lanczos3=False,
    )
    _, psf_naive, sig_naive = coadd_exposure_stamps(
        imgs, psfs, sigs, np.zeros(4), np.zeros(4), iqs,
        image_weight_mode="ivar", psf_weight_mode="unweighted", resample_lanczos3=False,
    )
    # Exact noise propagation for ivar coadd: 1 / sqrt(sum 1/sig^2)
    expected_sig = 1.0 / math.sqrt(float(np.sum(1.0 / (sigs * sigs))))
    assert math.isclose(sig_exact, expected_sig, rel_tol=1e-12)
    assert math.isclose(sig_naive, expected_sig, rel_tol=1e-12)
    # Naive PSF is broader (lower central peak) than exact ivar-weighted PSF because
    # high-noise bad-seeing exposures are over-weighted in the naive PSF average
    assert psf_naive[15, 15] < psf_exact[15, 15]


def test_pooled_ratio_of_sums_shear_and_jackknife() -> None:
    rng = np.random.default_rng(2026)
    n_stacks = 10
    n_per = 100
    n_tot = n_stacks * n_per
    sids = np.repeat(np.arange(n_stacks), n_per)
    g_true = 0.02
    m_inj = -0.004
    c_inj = 2.0e-4
    alpha_inj = 0.015

    w = rng.uniform(0.5, 1.5, n_tot)
    R = 0.85 * w
    noise = rng.normal(0.0, 1e-4, n_tot)
    e1_p = 0.85 * ((1.0 + m_inj) * g_true + c_inj) + noise
    e1_m = 0.85 * (-(1.0 + m_inj) * g_true + c_inj) + noise

    e_psf_eff = np.repeat(rng.choice([-0.03, 0.03], size=n_stacks), n_per)
    e1_psf_p = 0.85 * (alpha_inj * e_psf_eff) + noise
    e1_psf_m = 0.85 * (-alpha_inj * e_psf_eff) + noise

    e1_ns = rng.normal(0.0, 0.25 * 0.85, n_tot)
    e2_ns = rng.normal(0.0, 0.25 * 0.85, n_tot)

    res = pooled_shear_metrics(
        e1_p, e1_m, w, w, R, R, g_true, sids,
        e1_psf_pos=e1_psf_p, e1_psf_neg=e1_psf_m,
        w_psf_pos=w, w_psf_neg=w, R11_psf_pos=R, R11_psf_neg=R,
        e1_psf_eff=e_psf_eff,
        e1_ns=e1_ns, e2_ns=e2_ns, w_ns=w, R_ns=R,
    )
    assert abs(res["m"] - m_inj) < 1e-4
    assert abs(res["c"] - c_inj) < 1e-4
    assert abs(res["alpha_psf"] - alpha_inj) < 2e-3
    assert np.isfinite(res["m_err"]) and res["m_err"] >= 0.0
    assert 0.20 < res["sigma_e"] < 0.30
    assert 0.5 < res["n_eff_frac"] <= 1.0


def test_propagate_multiepoch_to_unions_fisher() -> None:
    zero = [0.0] * N_TOMO_BINS
    r0 = propagate_multiepoch_to_unions_fisher(
        zero, zero, UNIONS_N_EFF_FID, UNIONS_SIGMA_E_FID, n_ell=10
    )
    assert r0["FoM_S8_Om"] > 0.0
    assert r0["sigma_S8"] > 0.0
    assert abs(r0["delta_S8_over_sigma"]) < 1e-12

    # Injecting +1% multiplicative bias should shift S_8 positively and significantly
    r1 = propagate_multiepoch_to_unions_fisher(
        [0.01] * N_TOMO_BINS, zero, UNIONS_N_EFF_FID, UNIONS_SIGMA_E_FID, n_ell=10
    )
    assert r1["delta_S8_over_sigma"] > 0.2

    # Higher n_eff strictly increases FoM(S_8, Omega_m)
    r_hi = propagate_multiepoch_to_unions_fisher(
        zero, zero, [1.2 * n for n in UNIONS_N_EFF_FID], UNIONS_SIGMA_E_FID, n_ell=10
    )
    assert r_hi["FoM_S8_Om"] > r0["FoM_S8_Om"]
