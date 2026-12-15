"""Unit tests for Euclid DR1 selection-response (R_shear + R_sel) and bulge-disk color-gradient bias."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.euclid_dr1_selection_colorgrad import (
    SelectionCuts,
    build_megacam_r_bandpass_grid,
    combine_dr1_blend_selection_bias,
    compute_selection_response_from_branches,
    estimate_gaap_aperture_dilution,
    fit_color_vs_bulge_fraction,
    make_chromatic_megacam_r_psf,
    sed_from_gr_color,
    simulate_color_gradient_shear_bias,
    simulate_morphology_selection_and_shear_bias,
    simulate_selection_and_shear_blend_response,
    summarize_color_gradient_stratum,
)


def test_color_gradient_stratum_and_bt_regression() -> None:
    rng = np.random.default_rng(7)
    n_obj = 2000
    n_vis = rng.uniform(0.6, 4.5, size=n_obj)
    bt = np.clip(np.log(np.clip(n_vis, 1.0, 4.0)) / np.log(4.0), 0.0, 1.0)
    gr = 0.45 + 0.55 * bt + rng.normal(0.0, 0.08, size=n_obj)
    d_gr = 0.025 + rng.normal(0.0, 0.01, size=n_obj)
    n_nir = n_vis + 0.25 + rng.normal(0.0, 0.05, size=n_obj)
    w = rng.uniform(0.5, 2.0, size=n_obj)

    summ = summarize_color_gradient_stratum(
        np.ones(n_obj, dtype=bool),
        weights=w,
        g_minus_r=gr,
        d_gr_07_10=d_gr,
        n_vis=n_vis,
        n_nir=n_nir,
    )
    assert summ["n_total"] == n_obj
    assert abs(summ["d_gr_07_10"]["mean_w"] - 0.025) < 0.002
    assert abs(summ["dn_nir_minus_vis"]["mean_w"] - 0.25) < 0.01

    reg = fit_color_vs_bulge_fraction(n_vis, gr, w)
    assert abs(reg["c_disk_intercept"] - 0.45) < 0.02
    assert abs(reg["delta_c_bd_slope"] - 0.55) < 0.02
    assert reg["delta_c_bulge_minus_disk"] > 0.35


def test_gaap_aperture_dilution_monotonicity() -> None:
    assert estimate_gaap_aperture_dilution(0.55, 0.0) == 0.0
    assert estimate_gaap_aperture_dilution(0.55, 1.0) == 0.0
    k_small = estimate_gaap_aperture_dilution(0.25, 0.5)
    k_large = estimate_gaap_aperture_dilution(0.75, 0.5)
    assert 0.0 < k_small < k_large < 0.3


def test_chromatic_megacam_r_psf_physics() -> None:
    galsim = pytest.importorskip("galsim")
    lam, trans = build_megacam_r_bandpass_grid(n_lam=15)
    assert len(lam) == 15
    assert np.isclose(np.trapezoid(trans, lam), 1.0, rtol=1e-3)

    sed_blue = sed_from_gr_color(lam, 0.2)
    sed_red = sed_from_gr_color(lam, 1.2)
    assert (sed_red[-1] / sed_red[0]) > (sed_blue[-1] / sed_blue[0])

    # Under Kolmogorov alpha = -0.2, redder SED has smaller effective PSF FWHM
    p_blue = make_chromatic_megacam_r_psf(galsim, 0.1, include_seeing_chrom=True, include_dcr=False)
    p_red = make_chromatic_megacam_r_psf(galsim, 1.3, include_seeing_chrom=True, include_dcr=False)
    im_b = p_blue.drawImage(nx=48, ny=48, scale=0.187)
    im_r = p_red.drawImage(nx=48, ny=48, scale=0.187)
    sig_b = galsim.hsm.FindAdaptiveMom(im_b).moments_sigma
    sig_r = galsim.hsm.FindAdaptiveMom(im_r).moments_sigma
    assert sig_r < sig_b

    # With DCR at zenith=40 deg, parallactic_rad=0, blue centroid shifts further than red along +x
    p_b_dcr = make_chromatic_megacam_r_psf(
        galsim, 0.1, zenith_deg=40.0, parallactic_rad=0.0, include_seeing_chrom=False, include_dcr=True
    )
    p_r_dcr = make_chromatic_megacam_r_psf(
        galsim, 1.3, zenith_deg=40.0, parallactic_rad=0.0, include_seeing_chrom=False, include_dcr=True
    )
    cx_b = galsim.hsm.FindAdaptiveMom(p_b_dcr.drawImage(nx=48, ny=48, scale=0.187)).moments_centroid.x
    cx_r = galsim.hsm.FindAdaptiveMom(p_r_dcr.drawImage(nx=48, ny=48, scale=0.187)).moments_centroid.x
    assert cx_b > cx_r


def test_compute_selection_response_from_branches_exact_closure() -> None:
    rng = np.random.default_rng(11)
    n = 400
    g = 0.02
    e_int = rng.normal(0.0, 0.25, size=n)
    e0 = np.column_stack([e_int, -e_int])
    r_true = 0.85
    ep = e0 + r_true * g
    em = e0 - r_true * g
    # Selection cut that depends on sheared ellipticity: e < 0.35
    s0 = e0 < 0.35
    sp = ep < 0.35
    sm = em < 0.35

    res = compute_selection_response_from_branches(e0, ep, em, s0, sp, sm, g, n_jk_blocks=20)
    assert np.isclose(res.R_shear, r_true, atol=1e-6)
    assert res.R_sel < 0.0  # Upper cut on e1 removes +e1 objects under +g -> negative R_sel
    assert np.isclose(res.R_tot, res.R_shear + res.R_sel, atol=1e-12)
    assert abs(res.closure_diff) < 0.02


def test_combine_dr1_blend_selection_bias_exact_identity() -> None:
    dm_co = {"dm_tot": -0.05, "dm_tot_err": 0.01, "dm_shear": -0.06, "dm_shear_err": 0.008, "dm_sel": +0.01, "dm_sel_err": 0.006}
    dm_pr = {"dm_tot": -0.35, "dm_tot_err": 0.02, "dm_shear": -0.30, "dm_shear_err": 0.015, "dm_sel": -0.05, "dm_sel_err": 0.012}
    dm_gs = {"dm_tot": -0.40, "dm_tot_err": 0.03, "dm_shear": -0.35, "dm_shear_err": 0.02, "dm_sel": -0.05, "dm_sel_err": 0.02}
    out = combine_dr1_blend_selection_bias(0.15, 0.001, 0.45, 0.30, 0.25, dm_co, dm_pr, dm_gs)
    assert np.isclose(out["pop_dr1_dm_tot"], out["pop_dr1_dm_shear"] + out["pop_dr1_dm_sel"], atol=1e-12)
    assert out["coshear_mitigation_tot"] > 0.4


def test_simulate_selection_blend_and_morphology_smoke() -> None:
    pytest.importorskip("galsim")
    n = 16
    sep = np.full(n, 1.1)
    fr = np.full(n, 0.45)
    cuts = SelectionCuts(snr_min=10.0, t_ratio_min=0.50, e_max=0.80, detect_peak_snr_min=4.5)
    res1 = simulate_selection_and_shear_blend_response(
        sep, fr, hlr_primary_arcsec=0.45, hlr_secondary_arcsec=0.35, snr_primary=25.0, cuts=cuts, seed=99
    )
    res2 = simulate_selection_and_shear_blend_response(
        sep, fr, hlr_primary_arcsec=0.45, hlr_secondary_arcsec=0.35, snr_primary=25.0, cuts=cuts, seed=99
    )
    assert np.isfinite(res1.iso.R_tot) and np.isfinite(res1.coshear.R_tot) and np.isfinite(res1.primary.R_tot)
    assert np.isclose(res1.coshear.R_tot, res2.coshear.R_tot, atol=1e-12)
    assert np.isclose(
        res1.dm_coshear["dm_tot"], res1.dm_coshear["dm_shear"] + res1.dm_coshear["dm_sel"], atol=1e-12
    )
    assert abs(res1.dm_coshear["dm_tot"]) < abs(res1.dm_primary["dm_tot"])

    mres = simulate_morphology_selection_and_shear_bias(
        np.full(n, 0.42), np.full(n, 1.8), np.full(n, 0.28),
        np.full(n, 0.52), np.full(n, 1.0), np.full(n, 0.22),
        snr=25.0, cuts=cuts, seed=55,
    )
    assert np.isfinite(mres.dm_dr1_sersic_vs_narcissus["dm_tot"])
    assert np.isclose(
        mres.dm_dr1_sersic_vs_narcissus["dm_tot"],
        mres.dm_dr1_sersic_vs_narcissus["dm_shear"] + mres.dm_dr1_sersic_vs_narcissus["dm_sel"],
        atol=1e-12,
    )


def test_simulate_color_gradient_zero_null_and_nonzero_response() -> None:
    pytest.importorskip("galsim")
    n = 16
    hlr = np.full(n, 0.50)
    n_ser = np.full(n, 2.0)  # B/T = 0.5
    e_mag = np.full(n, 0.22)
    gr = np.full(n, 0.65)

    # Exact null: delta_gr_bd = 0.0 -> bulge and disk have identical SED -> dm_colorgrad == 0!
    res0 = simulate_color_gradient_shear_bias(
        hlr, n_ser, e_mag, gr, delta_gr_bd=0.0, star_gr_ref=0.65, snr=40.0, seed=17
    )
    assert res0.n_measured >= 10
    assert abs(res0.dm_colorgrad_seeing) < 1e-6
    assert abs(res0.dm_colorgrad_dcr_single) < 1e-6
    assert abs(res0.dm_colorgrad_full_coadd) < 1e-6

    # Non-zero bulge-disk color gradient -> finite measurable signal
    res1 = simulate_color_gradient_shear_bias(
        hlr, n_ser, e_mag, gr, delta_gr_bd=0.60, star_gr_ref=0.65, snr=40.0, seed=17
    )
    assert res1.n_measured >= 10
    assert np.isfinite(res1.dm_colorgrad_seeing)
    assert np.isfinite(res1.dm_colorgrad_full_coadd)
    assert np.isclose(
        res1.dm_chrom_total_coadd, res1.dm_colorgrad_full_coadd + res1.dm_gal_star_color, atol=1e-12
    )
