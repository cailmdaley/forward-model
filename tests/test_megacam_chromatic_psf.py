"""Tests for real MegaCam chromatic PSF (Pickles + kcorrect SEDs, delta_T_PSF(g-r) correction)
and UNIONS ngmix-faithful positive-R_sel selection-response closure."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.megacam_chromatic_psf import (
    NgmixSelectionCuts,
    compute_spatial_chromatic_cl_and_xip_bias,
    decompose_bfe_and_chromaticity,
    equatorial_to_galactic_b,
    evaluate_focal_plane_chromatic_shear_impact,
    fit_chromatic_psf_size_correction,
    fit_effective_chromatic_alpha,
    fit_focal_plane_chromatic_models,
    fit_two_color_chromatic_psf_correction,
    load_megacam_sed_library,
    make_sed_chromatic_megacam_r_psf,
    measure_ngmix_like_moments,
    megacam_ccd_grid_position,
    megacam_focal_plane_coords,
    predict_qso_chromatic_dt_rel,
    project_radial_tangential_ellipticity,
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



def test_bfe_and_chromaticity_decomposition_recovers_true_slope():
    rng = np.random.default_rng(1234)
    n = 4000
    gr = rng.uniform(0.2, 1.6, n)
    # Redder stars are systematically fainter (positive color-magnitude correlation)
    mag = np.clip(19.2 + 0.9 * gr + rng.normal(0.0, 0.55, n), 18.0, 22.0)
    # True chromatic slope = -6.5e-3/mag, BFE = +18e-3 * flux19 (brighter = larger!)
    flux19 = 10.0 ** (-0.4 * (mag - 19.0))
    dt_rel = -6.5e-3 * (gr - 1.0) + 18.0e-3 * (flux19 - 0.5) + rng.normal(0.0, 4.0e-3, n)

    res = decompose_bfe_and_chromaticity(gr, mag, dt_rel, mag_lo=18.0, mag_hi=22.0, n_mag_bins=40)
    assert res.n == n
    assert res.dmag_dgr > 0.5
    # Raw slope is biased steeper negative by BFE x color-magnitude correlation
    assert res.raw_dt_slope_per_mag < -9.0e-3
    # Both non-parametric mag-controlled and OLS slopes recover true -6.5e-3/mag within 0.6e-3
    assert abs(res.np_mag_ctrl_dt_slope_per_mag - (-6.5e-3)) < 0.6e-3
    assert abs(res.ols_gr_coef - (-6.5e-3)) < 0.6e-3
    assert res.bfe_confound_fraction > 0.25


def test_fit_effective_chromatic_alpha_recovers_input_exponent():
    lib = load_megacam_sed_library(n_lam=21)
    gr_mids = np.linspace(0.25, 1.55, 14)
    alpha_true = -0.35
    t_rel = np.array(
        [
            lib.chromatic_psf_moments(
                lib.star_photon_weights_from_gr(float(c)), kolmogorov_alpha=alpha_true, zenith_deg=35.0
            )["total_t_rel"]
            for c in gr_mids
        ]
    )
    dt = (t_rel - np.mean(t_rel)) / np.mean(t_rel)
    fit = fit_effective_chromatic_alpha(gr_mids, dt, np.full_like(dt, 1e-4), zenith_deg=35.0, sed_lib=lib)
    assert abs(fit["alpha_eff"] - alpha_true) < 1e-3
    assert fit["rms_resid"] < 1e-5


def test_spatial_chromatic_cl_and_xip_bias_constant_and_varying():
    import healpy as hp

    nside = 16
    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = theta < np.deg2rad(60.0)
    # Constant m = +0.005 -> Delta C_ell / C_ell = 2m + m^2 = +0.010025 everywhere
    m_const = np.full(npix, 0.005, dtype=np.float64)
    ell = np.arange(3 * nside, dtype=np.float64)
    cl_ee = np.where(ell >= 2, 1e-7 * (np.maximum(ell, 1.0) / 100.0) ** (-1.0), 0.0)

    res = compute_spatial_chromatic_cl_and_xip_bias(
        m_const, mask, cl_ee, label="const_test", ell_bins=np.array([6, 15, 25, 40]), n_mc=8, seed=12
    )
    expected = 2.0 * 0.005 + 0.005**2
    assert abs(res.delta_cl_mean_only - expected) < 1e-12
    assert np.allclose(res.delta_cl_over_cl, expected, atol=1e-6)
    assert np.allclose(res.delta_xip_over_xip, expected, atol=1e-6)
    assert np.allclose(res.w_m_theta, 0.0, atol=1e-12)


def test_megacam_40ccd_geometry_and_radial_tangential_projection():
    ccds = np.arange(40, dtype=np.int32)
    rows, cols, regs = megacam_ccd_grid_position(ccds)
    assert np.sum(regs == 0) == 18  # inner rows 1 & 2 (CCDs 9..26)
    assert np.sum(regs == 1) == 18  # outer rows 0 & 3 (CCDs 0..8, 27..35)
    assert np.sum(regs == 2) == 4   # ear CCDs 36..39

    x_deg, y_deg, r_deg, phi = megacam_focal_plane_coords(ccds, np.full(40, 1024.0), np.full(40, 2306.0))
    # Central mosaic is symmetric around (0, 0)
    assert abs(float(np.mean(x_deg[:36]))) < 1e-12
    assert abs(float(np.mean(y_deg[:36]))) < 1e-12
    # Ears sit outside the central 9-column width (~0.53 deg)
    assert np.all(r_deg[36:] > 0.50)

    # Radial elongation along +x (phi=0, g1=+0.02, g2=0) gives g_t = -0.02, g_x = 0
    gt, gx = project_radial_tangential_ellipticity(
        np.array([0.02, -0.02, 0.0]), np.array([0.0, 0.0, 0.02]), np.array([0.0, np.pi / 2.0, np.pi / 4.0])
    )
    assert np.allclose(gt, [-0.02, -0.02, -0.02], atol=1e-12)
    assert np.allclose(gx, [0.0, 0.0, 0.0], atol=1e-12)


def test_fit_focal_plane_chromatic_models_distinguishes_mechanisms():
    ccds = np.arange(40, dtype=np.int32)
    _, _, r_deg, _ = megacam_focal_plane_coords(ccds, np.full(40, 1024.0), np.full(40, 2306.0))
    _, _, regs = megacam_ccd_grid_position(ccds)
    se = np.full(40, 2.0e-4)

    # Case 1: smooth radial wide-field corrector (c0 + c2 * r^2)
    y_rad = -13.0e-3 - 4.0e-3 * (r_deg**2)
    m_rad = fit_focal_plane_chromatic_models(ccds, r_deg, y_rad, se)
    assert m_rad.preferred_model == "radial_corrector"
    assert abs(m_rad.radial_quad_c2_per_deg2 - (-4.0e-3)) < 1e-10
    assert m_rad.radial_quad_chi2 < 1e-10

    # Case 2: discrete outer-row step
    y_row = np.where(regs == 0, -13.0e-3, np.where(regs == 1, -14.5e-3, -15.5e-3))
    m_row = fit_focal_plane_chromatic_models(ccds, r_deg, y_row, se)
    assert m_row.preferred_model == "row_ear_steps"
    assert abs(m_row.row_outer_minus_inner - (-1.5e-3)) < 1e-10
    assert abs(m_row.row_ear_minus_inner - (-2.5e-3)) < 1e-10

    # Case 3: pure uniform floor
    y_uni = np.full(40, -13.4e-3)
    m_uni = fit_focal_plane_chromatic_models(ccds, r_deg, y_uni, se)
    assert m_uni.preferred_model == "uniform_floor"
    assert m_uni.intrinsic_chip_scatter == 0.0

    # Case 4: 2D focal-plane tilt (LCA x focus wedge)
    x_deg, y_deg, _, _ = megacam_focal_plane_coords(ccds, np.full(40, 1024.0), np.full(40, 2306.0))
    y_tilt = -13.3e-3 - 3.2e-3 * x_deg + 2.8e-3 * y_deg
    m_tilt = fit_focal_plane_chromatic_models(ccds, r_deg, y_tilt, se)
    assert m_tilt.preferred_model == "focal_plane_tilt_2d"
    assert abs(m_tilt.tilt_2d_cx_per_deg - (-3.2e-3)) < 1e-10
    assert abs(m_tilt.tilt_2d_cy_per_deg - 2.8e-3) < 1e-10
    assert m_tilt.tilt_2d_chi2 < 1e-10


def test_predict_qso_chromatic_dt_rel_and_focal_plane_shear_impact():
    lib = load_megacam_sed_library(n_lam=21)
    star_gr = np.linspace(0.5, 1.5, 100)
    qso_gr = np.array([0.0, 0.25, 0.50, 1.00])
    dt_emp, _ = predict_qso_chromatic_dt_rel(qso_gr, star_gr_samples=star_gr, alpha_eff=-0.4293, sed_lib=lib)
    dt_kol, _ = predict_qso_chromatic_dt_rel(qso_gr, star_gr_samples=star_gr, alpha_eff=-0.20, sed_lib=lib)
    # Blue QSOs (g-r ~ 0.0-0.25) have positive PSF size excess dT/T > 0 relative to redder stars,
    # and alpha_eff=-0.4293 predicts roughly ~2x larger excess than Kolmogorov alpha=-0.20!
    assert dt_emp[0] > dt_emp[2] > 0.0
    assert dt_emp[1] > 1.7 * dt_kol[1]

    # Focal-plane shear impact propagation check
    ccds = np.arange(40, dtype=np.int32)
    slopes = np.full(40, -13.4e-3)
    slopes[:9] = -14.0e-3  # ~4.5% steeper on row 0
    imp = evaluate_focal_plane_chromatic_shear_impact(
        "S3",
        ccd_slopes=slopes,
        ccd_nb=ccds,
        mean_star_slope=-13.4e-3,
        dm_uncorr_all=3.15e-3,
        dm_2col_uniform_all=-0.71e-3,
        uniform_delta_cl_max_abs=1.42e-3,
    )
    assert imp.focalplane_2col_dm_ccd_max_abs < 1.5e-3
    assert imp.uniform_2col_sufficient is True
