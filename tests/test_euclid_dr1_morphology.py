"""Tests for narcissus.euclid_dr1_morphology (strictly blind DR1 morphology, pair census, and CRN sims)."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.euclid_dr1_morphology import (
    classify_photoz_blend_pairs,
    combine_dr1_blend_bias,
    dr1_sersic_to_intrinsic_morphology,
    match_unrecognized_blend_pairs,
    sersic_n_to_bulge_fraction,
    simulate_coshear_blend_response,
    simulate_morphology_shear_bias,
    summarize_morphology_stratum,
)


def test_dr1_sersic_conversion_and_summary():
    r_maj = np.array([0.5, 0.8, 0.4, -99.0, 0.6])
    q = np.array([0.64, 0.25, 1.0, 0.5, 0.01])  # last fails q_min=0.05
    n_ser = np.array([1.0, 4.0, 2.0, 1.0, 1.5])
    r_flux = np.array([4.0, 4.0, 4.0, 4.0, 4.0])
    r_kron = np.array([12.0, 20.0, 16.0, 10.0, 10.0])

    m = dr1_sersic_to_intrinsic_morphology(r_maj, q, n_ser, r_flux, r_kron)
    assert np.array_equal(m.valid, np.array([True, True, True, False, False]))
    # Circularized hlr = r_maj * sqrt(q)
    assert np.isclose(m.hlr_circ_arcsec[0], 0.5 * 0.8)
    assert np.isclose(m.hlr_circ_arcsec[1], 0.8 * 0.5)
    assert np.isclose(m.hlr_circ_arcsec[2], 0.4)
    # Shear-type ellipticity |e| = (1-q)/(1+q)
    assert np.isclose(m.e_abs[0], 0.36 / 1.64)
    assert np.isclose(m.e_abs[1], 0.75 / 1.25)
    assert np.isclose(m.e_abs[2], 0.0)
    assert np.isclose(m.concentration[0], 3.0)

    # Repeat 5x so summary has >= 10 objects
    h = np.tile(m.hlr_circ_arcsec[:3], 5)
    e = np.tile(m.e_abs[:3], 5)
    n = np.tile(m.sersic_n[:3], 5)
    s = summarize_morphology_stratum(np.ones(len(h), dtype=bool), h, e, n)
    assert s["n"] == 15
    assert np.isclose(s["f_disk_lt1p5_w"], 1.0 / 3.0)
    assert np.isclose(s["f_composite_1p5_2p5_w"], 1.0 / 3.0)
    assert np.isclose(s["f_bulge_ge2p5_w"], 1.0 / 3.0)
    assert np.isclose(s["sigma_e_unw"], np.sqrt(0.5 * np.mean(e**2)))


def test_match_unrecognized_blend_pairs_and_alignment():
    # Two ground objects:
    # obj 0 at (180.0, 60.0) has an unrecognized companion 1.0" due East (+RA, pa=0)
    # obj 1 at (180.1, 60.0) has a companion 1.0" due North (+Dec, pa=pi/2) that IS deblended
    dec0 = 60.0
    cosd = np.cos(np.radians(dec0))
    ra_g = np.array([180.0, 180.1])
    dec_g = np.array([dec0, dec0])

    # Truth catalog: primaries 0 & 1, companions 2 (East of 0) & 3 (North of 1)
    ra_t = np.array([180.0, 180.1, 180.0 + (1.0 / 3600.0) / cosd, 180.1])
    dec_t = np.array([dec0, dec0, dec0, dec0 + 1.0 / 3600.0])
    flux_t = np.array([10.0, 10.0, 4.0, 4.0])
    cls_t = np.array([0, 0, 0, 0], dtype=np.int8)

    # Full ground catalog includes a separate detection at companion 3 (so obj 1 is deblended)
    ra_all_g = np.array([180.0, 180.1, 180.1])
    dec_all_g = np.array([dec0, dec0, dec0 + 1.0 / 3600.0])

    res = match_unrecognized_blend_pairs(
        ra_g, dec_g, ra_t, dec_t, flux_t, cls_t, ra_all_ground=ra_all_g, dec_all_ground=dec_all_g, workers=1
    )
    assert res.matched[0] and res.matched[1]
    assert res.n_unrec_005[0] == 1
    assert res.dom_unrec_idx[0] == 2
    assert np.isclose(res.dom_unrec_sep_arcsec[0], 1.0, atol=1e-3)
    assert np.isclose(res.dom_unrec_flux_ratio[0], 0.4, atol=1e-6)
    assert np.isclose(res.dom_unrec_pa_rad[0], 0.0, atol=1e-3)
    # Companion 3 was separately detected in ra_all_g -> recognized, NOT unrecognized
    assert res.n_unrec_005[1] == 0
    assert res.dom_unrec_idx[1] == -1


def test_classify_photoz_blend_pairs_and_alignment_sign():
    n = 30
    z1 = np.full(n, 0.5)
    # 10 phys (dz=0.01), 10 mid (dz=0.10*(1+z1)), 10 proj (dz=0.50)
    z2 = np.concatenate([np.full(10, 0.51), np.full(10, 0.65), np.full(10, 1.0)])
    sep = np.full(n, 1.0)
    fr = np.full(n, 0.4)
    pa = np.zeros(n)  # pair along x-axis -> cos(2*pa)=1, sin(2*pa)=0
    e1 = np.full(n, 0.25)  # stretched along pair axis -> e_radial = +0.25
    e2 = np.zeros(n)  # e_cross = 0

    out = classify_photoz_blend_pairs(z1, z2, sep, fr, pa, e1, e2)
    assert out["n_pairs"] == 30
    assert np.isclose(out["f_phys_w"], 1.0 / 3.0)
    assert np.isclose(out["f_mid_w"], 1.0 / 3.0)
    assert np.isclose(out["f_proj_w"], 1.0 / 3.0)
    assert np.isclose(out["phys"]["e_radial_mean_w"], 0.25)
    assert np.isclose(out["phys"]["e_cross_mean_w"], 0.0)


def test_sersic_n_to_bulge_fraction_bounds():
    bt = sersic_n_to_bulge_fraction(np.array([0.3, 1.0, 2.0, 4.0, 8.0]))
    assert np.isclose(bt[0], 0.0)
    assert np.isclose(bt[1], 0.0)
    assert np.isclose(bt[2], 0.5)
    assert np.isclose(bt[3], 1.0)
    assert np.isclose(bt[4], 1.0)


def test_combine_dr1_blend_bias_mitigation():
    # Physical pairs have much smaller |dm_coshear| than |dm_primary| -> mitigation > 0
    c = combine_dr1_blend_bias(
        f_unrec_gg=0.10,
        f_unrec_gs=0.002,
        f_phys=0.45,
        f_mid=0.20,
        f_proj=0.35,
        dm_coshear=-0.05,
        dm_primary=-0.40,
        dm_resp_weighted=-0.20,
        dm_gal_star=-0.45,
    )
    assert c["dm_naive_proj"] < c["dm_dr1_primary"] < c["dm_all_coshear"] < 0.0
    assert c["coshear_mitigation_fraction"] > 0.40
    assert c["dm_dr1_mid_as_proj"] < c["dm_dr1_primary"] < c["dm_dr1_mid_as_phys"]


def test_simulate_coshear_blend_response_physics():
    pytest.importorskip("galsim")
    # Small deterministic run verifying physical ordering: |dm_coshear| << |dm_primary| and R_companion > 0
    sep = np.full(16, 1.0)
    fr = np.full(16, 0.5)
    res = simulate_coshear_blend_response(
        sep, fr, hlr_primary_arcsec=0.35, hlr_secondary_arcsec=0.30, snr_primary=50.0, seed=7
    )
    assert res.n_pairs_measured >= 10
    assert res.delta_m_primary < -0.15
    assert res.delta_m_coshear > res.delta_m_primary + 0.15
    assert res.R_companion > 0.05
    # Independent-shear mean response should match primary-only response within 3 sigma
    assert abs(res.delta_m_independent - res.delta_m_primary) < 0.08


def test_simulate_morphology_shear_bias_runs():
    pytest.importorskip("galsim")
    rng = np.random.default_rng(11)
    n = 12
    h = rng.uniform(0.30, 0.55, size=n)
    ns_narc = rng.uniform(1.0, 2.5, size=n)
    ns_dr1 = rng.uniform(0.8, 3.5, size=n)
    e = rng.uniform(0.05, 0.35, size=n)
    res = simulate_morphology_shear_bias(h, ns_narc, e, h, ns_dr1, e, snr=40.0, shear_est="REGAUSS", seed=12)
    assert res.n_measured >= 8
    assert np.isfinite(res.dm_dr1_bd_vs_narcissus)
    assert abs(res.m_exponential) < 0.15
