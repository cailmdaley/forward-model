"""Unit tests for narcissus.redshift.lens_blending_forensics."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.redshift import lens_blending_forensics as lbf


def test_spherical_geometry_and_chord():
    xyz0 = lbf.sky_to_unit_xyz(np.array([150.0]), np.array([70.0]))
    # Move 1.0 arcsec north in Dec
    xyz1 = lbf.sky_to_unit_xyz(np.array([150.0]), np.array([70.0 + 1.0 / 3600.0]))
    sep = lbf.angular_sep_arcsec(xyz0, xyz1)[0]
    assert np.isclose(sep, 1.0, atol=1e-6)
    chord = lbf.chord_from_arcsec(6.0)
    assert np.isclose(chord, 6.0 / lbf.ARCSEC_PER_RAD, rtol=1e-6)


def test_classify_lens_blending_and_crowding_synthetic():
    # Three lenses at Dec=65 deg:
    # Lens 0: isolated galaxy (no neighbors)
    # Lens 1: optical blend at 0.8'' (f_ratio=0.20, same z) + no 6'' neighbor
    # Lens 2: point-like star + bright 6'' NIR neighbor at 3.0'' (f_vis_ratio=0.10, f_nir_ratio=0.80, different z)
    cos_d = np.cos(np.deg2rad(65.0))
    lens_ra = np.array([150.0, 151.0, 152.0])
    lens_dec = np.array([65.0, 65.0, 65.0])

    dr1_ra = np.array([
        150.0 + 0.05 / (3600.0 * cos_d),  # primary 0
        151.0,                             # primary 1
        151.0 + 0.8 / (3600.0 * cos_d),   # opt blend for 1 (0.8'')
        152.0,                             # primary 2
        152.0 + 3.0 / (3600.0 * cos_d),   # 6'' WISE neighbor for 2 (3.0'')
    ])
    dr1_dec = np.array([65.0, 65.0, 65.0, 65.0, 65.0])
    dr1_f_vis = np.array([10.0, 10.0, 2.0, 10.0, 1.0])
    dr1_f_nir = np.array([10.0, 10.0, 2.0, 10.0, 8.0])
    dr1_pl = np.array([0.05, 0.10, 0.05, 0.92, 0.10])
    dr1_st = np.array([0.01, 0.02, 0.01, 0.88, 0.02])
    dr1_phz = np.array([0.40, 0.50, 0.51, 0.90, 0.30])

    res = lbf.classify_lens_blending_and_crowding(
        lens_ra,
        lens_dec,
        dr1_ra,
        dr1_dec,
        dr1_f_vis,
        dr1_flux_nir=dr1_f_nir,
        dr1_point_like_prob=dr1_pl,
        dr1_star_prob=dr1_st,
        dr1_phz=dr1_phz,
    )

    assert np.all(res.matched)
    assert np.isclose(res.primary_sep_arcsec[0], 0.05, atol=1e-3)
    assert list(res.is_point_like) == [False, False, True]
    assert list(res.is_star_phz) == [False, False, True]

    # Optical blend checks
    assert list(res.n_opt_nb) == [0, 1, 0]
    assert np.isclose(res.max_opt_vis_ratio[1], 0.20, atol=1e-6)
    assert np.isclose(res.min_opt_sep_arcsec[1], 0.80, atol=1e-3)
    assert np.isclose(res.opt_pair_dz_rel[1], 0.01 / 1.50, atol=1e-6)

    # 6'' WISE crowding checks
    assert list(res.n_wise_nb) == [0, 0, 1]
    assert np.isclose(res.max_wise_vis_ratio[2], 0.10, atol=1e-6)
    assert np.isclose(res.max_wise_nir_ratio[2], 0.80, atol=1e-6)
    expected_beam_w = np.exp(-0.5 * (3.0 / lbf.WISE_W1_SIGMA_ARCSEC) ** 2)
    assert np.isclose(res.w1_beam_nir_contam[2], 0.80 * expected_beam_w, rtol=1e-4)
    assert np.isclose(res.wise_pair_dz_rel[2], 0.60 / 1.90, atol=1e-6)

    summ = lbf.summarize_bin_blending(res)
    assert summ["n_matched"] == 3
    assert np.isclose(summ["f_point_like"], 1.0 / 3.0)
    assert np.isclose(summ["f_blend_opt"]["ge_10pct"], 1.0 / 3.0)
    assert np.isclose(summ["f_crowd_wise_nir"]["ge_050pct"], 1.0 / 3.0)
    assert np.isclose(summ["opt_pair_phz_decomp"]["f_same_z_lt005"], 1.0)
    assert np.isclose(summ["wise_pair_phz_decomp"]["f_proj_gt015"], 1.0)


def test_shifted_randoms_annulus_bounds():
    ra = np.full(500, 150.0)
    dec = np.full(500, 70.0)
    ra_r, dec_r = lbf.generate_shifted_randoms(ra, dec, r_min_arcsec=30.0, r_max_arcsec=120.0, seed=42)
    seps = lbf.angular_sep_arcsec(lbf.sky_to_unit_xyz(ra, dec), lbf.sky_to_unit_xyz(ra_r, dec_r))
    assert np.all(seps >= 29.9)
    assert np.all(seps <= 120.1)


def test_photoz_stratified_forensics_population_shift():
    # 1000 galaxies: 800 isolated at z_spec=0.90, 100 opt-blended at z_spec=0.80, 100 wise-crowded at z_spec=0.60
    z_phot = np.full(1000, 0.90)
    z_spec = np.concatenate([np.full(800, 0.90), np.full(100, 0.80), np.full(100, 0.60)])
    is_opt = np.zeros(1000, dtype=bool)
    is_opt[800:900] = True
    is_wise = np.zeros(1000, dtype=bool)
    is_wise[900:1000] = True

    res = lbf.compute_photoz_stratified_forensics(z_phot, z_spec, is_opt, is_wise, lowz_cut=0.65)
    assert np.isclose(res["isolated"]["mean_z_spec"], 0.90)
    assert np.isclose(res["wise_crowded_only"]["f_lowz_interloper"], 1.0)
    assert np.isclose(res["wise_crowded_only"]["f_outlier"], 1.0)  # |0.9-0.6|/1.6 = 0.1875 > 0.15
    ps = res["population_shifts"]
    assert np.isclose(ps["net_pop_dz_from_opt"], -0.01, atol=1e-12)
    assert np.isclose(ps["net_pop_dz_from_wise"], -0.03, atol=1e-12)
    assert np.isclose(ps["net_pop_dz_total_all_minus_iso"], -0.04, atol=1e-12)


def test_crowding_systematics_correlations():
    rng = np.random.default_rng(7)
    crowd = rng.uniform(0.0, 0.5, size=400)
    w_sys = 1.0 + 0.4 * crowd + rng.normal(0.0, 0.02, size=400)
    uncorr = rng.normal(0.0, 1.0, size=400)
    out = lbf.crowding_systematics_correlations(crowd, {"w_sys": w_sys, "uncorr": uncorr})
    assert out["w_sys"]["spearman_r"] > 0.85
    assert abs(out["uncorr"]["spearman_r"]) < 0.2


def test_propagate_fisher_bias_exact_linear_recovery():
    # If delta_d = J @ true_shift with no prior, Fisher recovers true_shift exactly.
    J = np.array([[2.0, 0.5], [1.0, -1.5], [0.5, 2.0], [-1.0, 1.0]])
    C = np.diag([0.1, 0.2, 0.15, 0.25])
    true_shift = np.array([0.03, -0.02])
    delta_d = J @ true_shift
    res = lbf.propagate_fisher_bias(J, C, delta_d, param_names=["S_8", "Omega_m"])
    assert np.isclose(res["delta_theta"]["S_8"], 0.03, atol=1e-12)
    assert np.isclose(res["delta_theta"]["Omega_m"], -0.02, atol=1e-12)
    assert res["chi2_sys"] > 0.0
    assert res["fom_2d_first_two"] > 0.0


def test_propagate_fisher_bias_shape_validation():
    with pytest.raises(ValueError, match="Incompatible shapes"):
        lbf.propagate_fisher_bias(np.ones((4, 2)), np.eye(3), np.ones(4))
