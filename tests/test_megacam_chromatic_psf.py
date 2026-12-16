"""Tests for real MegaCam chromatic PSF (Pickles + kcorrect SEDs, delta_T_PSF(g-r) correction)
and UNIONS ngmix-faithful positive-R_sel selection-response closure."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.megacam_chromatic_psf import (
    NgmixSelectionCuts,
    equatorial_to_galactic_b,
    fit_chromatic_psf_size_correction,
    fit_two_color_chromatic_psf_correction,
    load_megacam_sed_library,
    make_sed_chromatic_megacam_r_psf,
    measure_ngmix_like_moments,
    simulate_positive_rsel_blend_response,
    simulate_positive_rsel_morphology_bias,
    simulate_realistic_chromatic_psf_bias,
)


def test_equatorial_to_galactic_b_poles_and_plane():
    # North Galactic Pole (192.85948, +27.12825) -> b = +90 deg
    b_ngp = equatorial_to_galactic_b(np.array([192.85948]), np.array([27.12825]))[0]
    assert abs(b_ngp - 90.0) < 1e-3
    # South Galactic Pole (12.85948, -27.12825) -> b = -90 deg
    b_sgp = equatorial_to_galactic_b(np.array([12.85948]), np.array([-27.12825]))[0]
    assert abs(b_sgp + 90.0) < 1e-3
    # Galactic Center (266.405, -28.936) -> b ~ 0 deg
    b_gc = equatorial_to_galactic_b(np.array([266.405]), np.array([-28.936]))[0]
    assert abs(b_gc) < 0.1


def test_megacam_sed_library_monotonic_and_chromatic_moments():
    lib = load_megacam_sed_library(n_lam=21)
    assert len(lib.star_names) == 28
    assert lib.gal_flam.shape[0] == 5

    # Redder Pickles star has longer effective wavelength and smaller Kolmogorov seeing PSF size
    w_blue = lib.star_photon_weights_from_gr(0.30)
    w_red = lib.star_photon_weights_from_gr(1.30)
    assert abs(np.sum(w_blue) - 1.0) < 1e-12
    assert abs(np.sum(w_red) - 1.0) < 1e-12

    m_blue = lib.chromatic_psf_moments(w_blue, kolmogorov_alpha=-0.2, zenith_deg=35.0)
    m_red = lib.chromatic_psf_moments(w_red, kolmogorov_alpha=-0.2, zenith_deg=35.0)
    assert m_red["lam_eff_nm"] > m_blue["lam_eff_nm"] + 5.0
    assert m_red["seeing_t_rel"] < m_blue["seeing_t_rel"]

    # Redshifted kcorrect galaxy matching red vs blue colors also shifts lam_eff monotonically
    wg_b = lib.galaxy_photon_weights_from_colors(0.30, 0.20, z=0.55)
    wg_r = lib.galaxy_photon_weights_from_colors(1.50, 0.70, z=0.55)
    mg_b = lib.chromatic_psf_moments(wg_b, kolmogorov_alpha=-0.2, zenith_deg=35.0)
    mg_r = lib.chromatic_psf_moments(wg_r, kolmogorov_alpha=-0.2, zenith_deg=35.0)
    assert mg_r["lam_eff_nm"] > mg_b["lam_eff_nm"]


def test_fit_chromatic_psf_size_correction_reduces_rms():
    lib = load_megacam_sed_library(n_lam=15)
    grs = np.linspace(0.3, 1.5, 13)
    t_rels = np.array(
        [lib.chromatic_psf_moments(lib.star_photon_weights_from_gr(float(c)))["total_t_rel"] for c in grs]
    )
    t_ref = lib.chromatic_psf_moments(lib.star_photon_weights_from_gr(0.8))["total_t_rel"]
    fit = fit_chromatic_psf_size_correction(grs, t_rels, gr_ref=0.8, t_rel_ref=t_ref)
    assert fit.c1 < 0.0  # redder object -> smaller seeing PSF
    assert fit.rms_residual_after < 0.45 * fit.rms_residual_before
    assert fit.rms_residual_after < 1.0e-3

    # Two-color fit reduces RMS even further when both (g-r) and (r-i) carry chromatic information
    ris = np.linspace(0.05, 0.90, 13)
    fit2 = fit_two_color_chromatic_psf_correction(grs, ris, t_rels, gr_ref=0.8, ri_ref=0.35, t_rel_ref=t_ref)
    assert fit2.rms_residual_after <= fit.rms_residual_after + 1e-12
    pred = fit2.predict_delta_t_over_t(grs, ris)
    assert pred.shape == grs.shape


def test_realistic_chromatic_psf_bias_and_correction_cancels_bias():
    lib = load_megacam_sed_library(n_lam=15)
    n = 30
    rng = np.random.default_rng(11)
    # Deliberately offset blue galaxies (g-r ~ 0.35) vs red stars (g-r ~ 1.30) to test correction
    res = simulate_realistic_chromatic_psf_bias(
        hlr_arcsec=np.full(n, 0.40),
        sersic_n=np.full(n, 1.2),
        e_mag=rng.uniform(0.05, 0.35, n),
        gal_gr_color=rng.normal(0.35, 0.10, n),
        gal_ri_color=rng.normal(0.25, 0.08, n),
        gal_z=rng.uniform(0.3, 0.6, n),
        star_gr_samples=np.full(50, 1.30),
        snr=80.0,
        sed_lib=lib,
        seed=42,
    )
    assert res.n_measured >= 20
    # Uncorrected blue galaxies vs red stars have negative dm_chrom; correction dramatically reduces |dm|
    assert res.dm_chrom_realistic < -1.0e-3
    assert abs(res.dm_chrom_corrected) < 0.35 * abs(res.dm_chrom_realistic)


def test_ngmix_positive_rsel_blend_and_morphology_smoke():
    import galsim

    # Verify trace-T moment measurement returns positive t_ratio and finite g1 without e_max clipping
    psf = galsim.Moffat(beta=3.5, fwhm=0.70)
    psf_im = psf.drawImage(nx=48, ny=48, scale=0.187)
    m_psf = galsim.hsm.FindAdaptiveMom(psf_im)
    t_psf = 2.0 * m_psf.moments_sigma**2
    q_psf = np.array([0.5 * t_psf, 0.5 * t_psf, 0.0])
    gal = galsim.Exponential(half_light_radius=0.45, flux=1.0).shear(g1=0.55, g2=0.0)
    arr = galsim.Convolve(gal, psf).drawImage(nx=48, ny=48, scale=0.187).array
    passed, g1, g2, snr, tr = measure_ngmix_like_moments(
        arr, t_psf, q_psf, 1e-4, 0.187, galsim, NgmixSelectionCuts(snr_min=10.0, t_ratio_min=0.50)
    )
    assert passed
    assert abs(g1 - 0.55) < 0.08
    assert tr > 0.50

    # Smoke test blend & morphology positive-R_sel simulators
    rng = np.random.default_rng(7)
    n = 32
    b_res = simulate_positive_rsel_blend_response(
        sep_arcsec=rng.uniform(0.4, 1.4, n),
        flux_ratio=rng.uniform(0.15, 0.6, n),
        hlr_primary_arcsec=np.full(n, 0.30),
        hlr_secondary_arcsec=np.full(n, 0.25),
        snr_primary=np.full(n, 25.0),
        cuts=NgmixSelectionCuts(snr_min=10.0, t_ratio_min=0.65),
        seed=99,
    )
    assert np.isfinite(b_res.iso.R_tot)
    assert abs(b_res.dm_coshear["dm_tot"] - (b_res.dm_coshear["dm_shear"] + b_res.dm_coshear["dm_sel"])) < 1e-12

    m_res = simulate_positive_rsel_morphology_bias(
        hlr_narcissus=rng.uniform(0.22, 0.50, n),
        sersic_n_narcissus=np.full(n, 1.5),
        e_mag_narcissus=rng.uniform(0.1, 0.45, n),
        hlr_dr1=rng.uniform(0.25, 0.55, n),
        sersic_n_dr1=np.full(n, 1.1),
        e_mag_dr1=rng.uniform(0.1, 0.40, n),
        snr=np.full(n, 25.0),
        cuts=NgmixSelectionCuts(snr_min=10.0, t_ratio_min=0.65),
        seed=101,
    )
    assert np.isfinite(m_res.dr1_sersic.R_tot)
    assert (
        abs(
            m_res.dm_dr1_sersic_vs_narcissus["dm_tot"]
            - (m_res.dm_dr1_sersic_vs_narcissus["dm_shear"] + m_res.dm_dr1_sersic_vs_narcissus["dm_sel"])
        )
        < 1e-12
    )
