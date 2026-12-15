"""Unit tests for narcissus.euclid_blends (strictly blind blend forensics & CRN image sims)."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.euclid_blends import (
    arcsec_from_chord,
    chord_from_arcsec,
    classify_euclid_sources,
    estimate_single_object_psf_leakage,
    find_unrecognized_blends,
    paired_psf_leakage_difference,
    poisson_blend_expectation,
    radec_to_unit_xyz,
    simulate_blend_shear_bias,
    summarize_blend_stratum,
)


def test_spherical_chord_roundtrip():
    angles = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 30.0])
    chords = np.array([chord_from_arcsec(a) for a in angles])
    recovered = arcsec_from_chord(chords)
    np.testing.assert_allclose(recovered, angles, atol=1e-9, rtol=1e-9)

    xyz = radec_to_unit_xyz(np.array([10.0, 10.0]), np.array([0.0, 1.0 / 3600.0]))
    sep = arcsec_from_chord(np.linalg.norm(xyz[1] - xyz[0]))
    np.testing.assert_allclose(sep, 1.0, atol=1e-6)


def test_classify_euclid_sources():
    plp = np.array([0.95, 0.05, 0.50, 0.99])
    extp = np.array([0.05, 0.95, 0.50, 0.01])
    plf = np.array([1, 0, 0, 1])
    extf = np.array([0, 1, 0, 0])
    spur = np.array([0, 0, 0, 1])
    cls = classify_euclid_sources(plp, extp, plf, extf, spur)
    np.testing.assert_array_equal(cls, np.array([1, 0, 2, -1], dtype=np.int8))


def test_find_unrecognized_blends_and_deblending():
    # Three ground galaxies at dec=0:
    # 0: isolated single truth galaxy
    # 1: unrecognized blend (truth primary + truth companion at 0.8", f2/f1=0.3, no 2nd ground det)
    # 2: recognized/deblended pair (truth primary + truth companion at 1.4", f2/f1=0.5, WITH 2nd ground det)
    # Plus ground centroid of #1 pulled +0.12" toward its companion to verify centroid pull!
    deg = 1.0 / 3600.0
    ra_g = np.array([10.0, 10.01 + 0.12 * deg, 10.02])
    dec_g = np.array([0.0, 0.0, 0.0])

    # Full ground catalog includes a separate detection right on top of #2's companion
    ra_all_g = np.array([10.0, 10.01 + 0.12 * deg, 10.02, 10.02 + 1.4 * deg])
    dec_all_g = np.array([0.0, 0.0, 0.0, 0.0])

    ra_t = np.array([
        10.0,                # primary 0
        10.01,               # primary 1
        10.01 + 0.8 * deg,   # unrecognized companion of 1 (star!)
        10.02,               # primary 2
        10.02 + 1.4 * deg,   # recognized companion of 2 (galaxy)
    ])
    dec_t = np.zeros_like(ra_t)
    flux_t = np.array([100.0, 100.0, 30.0, 100.0, 50.0])
    cls_t = np.array([0, 0, 1, 0, 0], dtype=np.int8)

    res = find_unrecognized_blends(
        ra_g, dec_g, ra_t, dec_t, flux_t, cls_t,
        ra_all_ground=ra_all_g, dec_all_ground=dec_all_g,
        workers=1,
    )
    assert np.all(res.matched)
    # Galaxy 0: isolated
    assert res.n_unrec_005[0] == 0 and res.n_raw_005[0] == 0
    # Galaxy 1: unrecognized galaxy-star blend with f2/f1 = 0.30, sep = 0.8", centroid pull = +0.12"
    assert res.n_unrec_005[1] == 1 and res.n_unrec_025[1] == 1
    assert res.dom_unrec_cls[1] == 1
    np.testing.assert_allclose(res.dom_unrec_sep_arcsec[1], 0.8, atol=1e-3)
    np.testing.assert_allclose(res.dom_unrec_flux_ratio[1], 0.3, atol=1e-6)
    np.testing.assert_allclose(res.centroid_pull_proj_arcsec[1], 0.12, atol=1e-3)
    # Galaxy 2: raw companion present, but RECOGNIZED (deblended) -> n_unrec == 0!
    assert res.n_raw_025[2] == 1
    assert res.n_unrec_005[2] == 0

    summary = summarize_blend_stratum(np.ones(3, dtype=bool), np.ones(3), res)
    np.testing.assert_allclose(summary["f_unrec_005_w"], 1.0 / 3.0, atol=1e-6)
    np.testing.assert_allclose(summary["f_raw_005_w"], 2.0 / 3.0, atol=1e-6)
    np.testing.assert_allclose(summary["f_unrec_005_galstar_w"], 1.0 / 3.0, atol=1e-6)


def test_single_object_psf_leakage_and_paired_diff():
    rng = np.random.default_rng(123)
    n = 4000
    patches = rng.integers(0, 16, size=n)
    p1 = rng.normal(0.0, 0.02, size=n)
    p2 = rng.normal(0.0, 0.02, size=n)
    w = rng.uniform(1.0, 5.0, size=n)

    is_blend = np.arange(n) < 1000
    alpha_true = np.where(is_blend, 0.08, 0.01)
    e1 = alpha_true * p1 + rng.normal(0.0, 0.02, size=n)
    e2 = alpha_true * p2 + rng.normal(0.0, 0.02, size=n)

    est_b = estimate_single_object_psf_leakage(
        e1[is_blend], e2[is_blend], p1[is_blend], p2[is_blend], w[is_blend], patches[is_blend]
    )
    est_i = estimate_single_object_psf_leakage(
        e1[~is_blend], e2[~is_blend], p1[~is_blend], p2[~is_blend], w[~is_blend], patches[~is_blend]
    )
    assert est_b.n_patches == 16
    assert abs(est_b.alpha - 0.08) < 3.0 * est_b.alpha_err
    assert abs(est_i.alpha - 0.01) < 3.0 * est_i.alpha_err

    diff = paired_psf_leakage_difference(e1, e2, p1, p2, w, is_blend, ~is_blend, patches)
    assert abs(diff["delta_alpha"] - 0.07) < 3.5 * diff["delta_alpha_err"]
    assert diff["z_score"] > 2.5


def test_poisson_blend_expectation_exact():
    # Uniform catalog of 10,000 objects all with flux=10 in area=100,000 arcsec^2 -> density=0.1/arcsec^2
    # Annulus 0.2" to 2.0" has area = pi * (4 - 0.04) = 12.4407 arcsec^2 -> lambda = 1.24407
    f_cat = np.full(10_000, 10.0)
    f_prim = np.full(100, 10.0)
    res = poisson_blend_expectation(f_prim, f_cat, area_arcsec2=100_000.0)
    lam_expected = np.pi * (2.0**2 - 0.2**2) * 0.1
    p_expected = 1.0 - np.exp(-lam_expected)
    np.testing.assert_allclose(res["f_poisson_005_w"], p_expected, rtol=1e-6)
    np.testing.assert_allclose(res["f_poisson_025_w"], p_expected, rtol=1e-6)


def test_simulate_blend_shear_bias_sign_and_control():
    # Fast smoke test with 40 high-SNR pairs:
    # - diff_z (uncoupled companion at 0.7", f2/f1=0.4) must produce strongly negative delta_m
    # - same_z (both sheared) must produce much smaller |delta_m| than diff_z
    sep = np.full(40, 0.75)
    fr = np.full(40, 0.40)
    res_diff = simulate_blend_shear_bias(
        sep, fr, regime="diff_z", snr_primary=100.0, seed=7
    )
    res_same = simulate_blend_shear_bias(
        sep, fr, regime="same_z", snr_primary=100.0, seed=7
    )
    assert res_diff.n_pairs_measured >= 30
    assert res_same.n_pairs_measured >= 30
    # Uncoupled companion dilutes the shear response -> negative delta_m
    assert res_diff.delta_m < -0.05
    # Same-z pair has much smaller dilution than diff_z
    assert res_same.delta_m > res_diff.delta_m + 0.05
    # Isolated control should be near zero
    assert abs(res_diff.m_iso) < 0.05
