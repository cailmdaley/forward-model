"""Unit tests for DESI quasar chromatic bandpass tomography & seeing-scaling forensics."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.quasar_chromatic_forensics import (
    build_qso_composite_sed,
    chord_from_arcsec,
    compute_qso_bandpass_tomography,
    compute_star_powerlaw_lam_eff,
    fit_seeing_scaling_decomposition,
    igm_lya_transmission,
    object_clustered_mean_se,
    predict_chromatic_dt_from_lam_eff,
    radec_to_unit_xyz,
)


def test_qso_composite_sed_has_emission_lines_and_positive_flux() -> None:
    w_nm, f_lines = build_qso_composite_sed(ew_scale=1.0)
    _, f_cont = build_qso_composite_sed(ew_scale=0.0)
    assert np.all(np.isfinite(f_lines))
    assert np.all(f_lines > 0.0)
    assert np.all(f_lines >= f_cont - 1e-12)
    # C IV 154.9 nm and Mg II 279.9 nm must clearly exceed continuum
    civ_idx = int(np.argmin(np.abs(w_nm - 154.906)))
    mgii_idx = int(np.argmin(np.abs(w_nm - 279.875)))
    assert f_lines[civ_idx] > 1.4 * f_cont[civ_idx]
    assert f_lines[mgii_idx] > 1.4 * f_cont[mgii_idx]


def test_igm_lya_transmission_behavior() -> None:
    w_obs_a = np.array([4000.0, 5200.0, 6200.0, 7500.0])
    # At z=4.0, Ly-alpha is at 6078 A, Lyman limit at 4560 A
    t = igm_lya_transmission(w_obs_a, z=4.0)
    assert t[0] < 1e-5  # below Lyman limit
    assert 0.05 < t[1] < 0.85  # inside Ly-alpha forest
    assert np.isclose(t[2], 1.0)  # redward of Ly-alpha
    assert np.isclose(t[3], 1.0)


def test_bandpass_tomography_emission_line_sawtooth_at_civ_and_mgii() -> None:
    # Check C IV (1549 A) crossing MegaCam r (~5600-7000 A):
    # z=2.70 -> C IV at 5731 A (blue edge of r -> delta_lam_line < 0 -> dt_line_jump > 0)
    # z=3.40 -> C IV at 6816 A (red edge of r  -> delta_lam_line > 0 -> dt_line_jump < 0)
    z_test = np.array([1.05, 1.45, 2.00, 2.55, 2.70, 3.40])
    tomo = compute_qso_bandpass_tomography(z_test, alpha_eff=-0.4293, lam_star_ref_nm=640.0)

    assert tomo["delta_lam_line_nm"][4] < -1.0  # C IV on blue edge shifts lam_eff blueward
    assert tomo["delta_lam_line_nm"][5] > +1.0  # C IV on red edge shifts lam_eff redward
    assert tomo["dt_line_jump"][4] > 0.0  # Bluer lam_eff => larger PSF for alpha_eff < 0
    assert tomo["dt_line_jump"][5] < 0.0
    # Same sign flip for Mg II (2799 A) across z=1.05 (blue edge) -> z=1.45 (red edge)
    assert tomo["delta_lam_line_nm"][0] < 0.0
    assert tomo["delta_lam_line_nm"][1] > 0.0


def test_star_powerlaw_lam_eff_monotonic_with_color() -> None:
    gr = np.array([-0.2, 0.2, 0.6, 1.0, 1.4])
    lams = compute_star_powerlaw_lam_eff(gr)
    assert np.all(np.diff(lams) > 0.0)
    # Blue star has larger chromatic PSF than red star when alpha_eff < 0
    dt = predict_chromatic_dt_from_lam_eff(lams, lam_ref_nm=lams[3], alpha_eff=-0.4293)
    assert dt[0] > dt[2] > 0.0 > dt[4]
    assert np.isclose(dt[3], 0.0)


def test_seeing_scaling_decomposition_recovers_fixed_halo_and_multiplicative() -> None:
    t_psf = np.array([0.11, 0.14, 0.17, 0.21, 0.26, 0.32])
    se = np.full_like(t_psf, 2e-4)

    # Pure fixed-angular-size halo: T_host = 1.5e-3 arcsec^2
    y_halo = 0.0015 / t_psf
    fit_h = fit_seeing_scaling_decomposition(t_psf, y_halo, se)
    assert np.isclose(fit_h.t_host_arcsec2, 0.0015, atol=1e-6)
    assert np.isclose(fit_h.a_mult, 0.0, atol=1e-6)
    assert fit_h.delta_chi2_halo_vs_mult > 100.0
    assert np.isclose(fit_h.fwhm_equiv_halo_only_arcsec, np.sqrt(4.0 * np.log(2.0) * 0.0015), rtol=1e-5)

    # Pure multiplicative chromatic term: a_mult = 0.007
    y_mult = np.full_like(t_psf, 0.007)
    fit_m = fit_seeing_scaling_decomposition(t_psf, y_mult, se)
    assert np.isclose(fit_m.a_mult, 0.007, atol=1e-6)
    assert np.isclose(fit_m.t_host_arcsec2, 0.0, atol=1e-6)
    assert fit_m.delta_chi2_halo_vs_mult < -100.0


def test_object_clustered_mean_se_accounts_for_repeats() -> None:
    rng = np.random.default_rng(42)
    obj_means = rng.normal(0.01, 0.005, size=200)
    # Repeat every object 4 times identically -> clustered SE must equal 1-per-object SE
    y_rep = np.repeat(obj_means, 4)
    oid_rep = np.repeat(np.arange(200), 4)
    mu_rep, se_rep, n_o, n_u = object_clustered_mean_se(y_rep, oid_rep)
    mu_1, se_1, _, _ = object_clustered_mean_se(obj_means, np.arange(200))
    assert n_o == 800 and n_u == 200
    assert np.isclose(mu_rep, mu_1, rtol=1e-12)
    assert np.isclose(se_rep, se_1, rtol=1e-12)


def test_geometry_helpers() -> None:
    xyz = radec_to_unit_xyz(np.array([0.0, 90.0]), np.array([0.0, 0.0]))
    assert np.allclose(np.linalg.norm(xyz, axis=1), 1.0)
    assert np.isclose(chord_from_arcsec(3600.0), 2.0 * np.sin(np.deg2rad(0.5)))
