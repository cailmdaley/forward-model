"""Unit tests for narcissus.images.psf.proper_motion_forensics."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.proper_motion_forensics import (
    EUCLID_DR1_EPOCH_YR,
    MJD_J2000,
    SOLAR_APEX_THICK_DISK_GAL,
    ProperMotionBudgetInputs,
    compute_multiepoch_baseline_map,
    compute_pm_coadd_smearing_moments,
    dcr_displacement_arcsec,
    estimate_fake_galaxy_leakage,
    fit_proper_motion_dipole_3d,
    icrs_to_galactic_lb,
    mjd_to_julian_year,
    simulate_pm_and_epoch_mismatch_shear_budget,
    simulate_pm_star_coadd_smearing_grid,
    solar_antapex_tangent_projection,
)


def test_mjd_to_julian_year() -> None:
    assert np.isclose(mjd_to_julian_year(MJD_J2000), 2000.0, atol=1.0e-10)
    assert np.isclose(mjd_to_julian_year(MJD_J2000 + 24.5 * 365.25), EUCLID_DR1_EPOCH_YR, atol=1.0e-10)


def test_icrs_to_galactic_ngp_and_gc() -> None:
    # North Galactic Pole: (192.85948, +27.12825) -> b = +90 deg
    _, b_ngp = icrs_to_galactic_lb(np.array([192.85948]), np.array([27.12825]))
    assert np.isclose(b_ngp[0], 90.0, atol=1.0e-2)

    # Galactic Center: (266.405, -28.936) -> (l ~ 0, b ~ 0)
    l_gc, b_gc = icrs_to_galactic_lb(np.array([266.405]), np.array([-28.936]))
    l_wrap = ((l_gc[0] + 180.0) % 360.0) - 180.0
    assert abs(l_wrap) < 0.1
    assert abs(b_gc[0]) < 0.1


def test_solar_antapex_tangent_projection_geometry() -> None:
    rng = np.random.default_rng(1)
    ra = rng.uniform(0.0, 360.0, size=500)
    dec = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, size=500)))
    p_ra, p_dec, sin_lam, pa = solar_antapex_tangent_projection(ra, dec)
    assert np.all((sin_lam >= 0.0) & (sin_lam <= 1.0 + 1.0e-12))
    assert np.allclose(np.hypot(p_ra, p_dec), sin_lam, atol=1.0e-12)
    assert np.allclose(np.arctan2(p_dec, p_ra), pa, atol=1.0e-12)


def test_dcr_displacement_sign_and_zero() -> None:
    # At ref_color=1.26, DCR shift is zero
    dra0, ddec0 = dcr_displacement_arcsec(np.array([1.26]), np.array([1.0]), np.array([0.5]))
    assert np.isclose(dra0[0], 0.0, atol=1.0e-15)
    assert np.isclose(ddec0[0], 0.0, atol=1.0e-15)

    # Red star (g-r = 2.26, +1 mag redder than ref) at tan_z=1, q=0 (zenith North):
    # slope = -18 mas -> shifts -0.018" in Dec, 0 in RA
    dra, ddec = dcr_displacement_arcsec(np.array([2.26]), np.array([1.0]), np.array([0.0]))
    assert np.isclose(dra[0], 0.0, atol=1.0e-12)
    assert np.isclose(ddec[0], -0.018, atol=1.0e-12)


def test_fit_proper_motion_dipole_3d_recovery_and_null() -> None:
    rng = np.random.default_rng(42)
    n = 4000
    ra = rng.uniform(100.0, 260.0, size=n)
    dec = rng.uniform(25.0, 75.0, size=n)
    jk = np.arange(n) % 20

    # Inject a 12 mas/yr solar-reflex antapex dipole + isotropic noise
    p_ra, p_dec, _, _ = solar_antapex_tangent_projection(ra, dec, v_apex_gal=SOLAR_APEX_THICK_DISK_GAL)
    mu_ra = 12.0 * p_ra + rng.normal(0.0, 5.0, size=n)
    mu_dec = 12.0 * p_dec + rng.normal(0.0, 5.0, size=n)

    res = fit_proper_motion_dipole_3d(ra, dec, mu_ra, mu_dec, jk_ids=jk, v_apex_gal=SOLAR_APEX_THICK_DISK_GAL)
    assert res["valid"] is True
    assert res["mu_par_snr"] > 30.0
    assert abs(res["mu_orth_snr"]) < 3.5
    assert np.isclose(res["dipole_amp_mas_yr"], 12.0, atol=0.5)
    assert res["angle_to_ref_antapex_deg"] < 3.0

    # Pure noise null control
    mu_ra_0 = rng.normal(0.0, 5.0, size=n)
    mu_dec_0 = rng.normal(0.0, 5.0, size=n)
    res0 = fit_proper_motion_dipole_3d(ra, dec, mu_ra_0, mu_dec_0, jk_ids=jk, v_apex_gal=SOLAR_APEX_THICK_DISK_GAL)
    assert abs(res0["mu_par_snr"]) < 3.5
    assert abs(res0["mu_orth_snr"]) < 3.5


def test_compute_multiepoch_baseline_map_exact_stack() -> None:
    # 5 exposures at the exact same pointing spanning 2018.0 to 2022.0 (1 yr spacing)
    years = np.array([2018.0, 2019.0, 2020.0, 2021.0, 2022.0])
    mjds = MJD_J2000 + (years - 2000.0) * 365.25
    ra0 = np.full(5, 180.0)
    dec0 = np.full(5, 45.0)
    out = compute_multiepoch_baseline_map(ra0, dec0, mjds, nside=128)
    assert out["area_covered_deg2"] > 0.3
    assert np.isclose(out["summary"]["dt_span_yr_multi"]["p50"], 4.0, atol=1.0e-6)
    assert np.isclose(out["summary"]["sigma_t_yr_multi"]["p50"], np.sqrt(2.0), atol=1.0e-6)
    assert np.isclose(out["summary"]["abs_dt_euclid_yr"]["p50"], EUCLID_DR1_EPOCH_YR - 2020.0, atol=1.0e-6)


def test_pm_coadd_smearing_moments_rank1_identity() -> None:
    # Motion along East (mu_ra=50 mas/yr, mu_dec=0), sigma_t=2 yr -> drift_rms = 0.1"
    m = compute_pm_coadd_smearing_moments(np.array([50.0, 0.0, 35.355339]), np.array([0.0, 50.0, 35.355339]), 2.0, t_psf_arcsec2=0.20)
    # delta_T = (0.1)^2 = 0.01 arcsec^2 -> dT/T = 0.05
    assert np.allclose(m["delta_T_over_T"], 0.05, rtol=1.0e-5)
    # Rank-1 identity: |de_dist| == dT/T
    assert np.allclose(np.hypot(m["delta_e1_dist"], m["delta_e2_dist"]), m["delta_T_over_T"], rtol=1.0e-12)
    # East -> +e1, North -> -e1, 45 deg -> +e2
    assert np.isclose(m["delta_e1_dist"][0], +0.05, rtol=1.0e-5)
    assert np.isclose(m["delta_e1_dist"][1], -0.05, rtol=1.0e-5)
    assert np.isclose(m["delta_e2_dist"][2], +0.05, rtol=1.0e-5)
    assert np.allclose(m["delta_g1"], 0.5 * m["delta_e1_dist"], atol=1.0e-12)


def test_smearing_grid_and_fake_galaxy_leakage() -> None:
    grid = simulate_pm_star_coadd_smearing_grid(
        drift_arcsec_grid=np.array([0.0, 0.2, 0.5, 1.0]), psf_fwhm_arcsec=0.68, stamp_size=40
    )
    reg_u = grid["regimes"]["mean_uniform"]
    assert abs(reg_u["T_excess_over_Tpsf"][0]) < 1.0e-4
    assert reg_u["T_excess_over_Tpsf"][-1] > 0.5
    assert reg_u["abs_g"][-1] > 0.15

    # Median coadd of bimodal 3+2 split selects the 3-epoch majority, suppressing double-lobe smearing
    reg_med = grid["regimes"]["median_bimodal_3_2"]
    reg_mbi = grid["regimes"]["mean_bimodal_3_2"]
    assert reg_mbi["T_excess_over_Tpsf"][-1] > 0.5
    assert abs(reg_med["T_excess_over_Tpsf"][-1]) < 0.05

    # Zero proper motion -> zero fake-galaxy leakage; high PM -> positive leakage
    leak0 = estimate_fake_galaxy_leakage(np.zeros(100), np.full(100, 4.0), grid, seed=1)
    assert leak0["regimes"]["mean_uniform"]["frac_T_excess_gt_0p15"] == 0.0
    leak_hi = estimate_fake_galaxy_leakage(np.full(100, 200.0), np.full(100, 4.0), grid, seed=1)
    assert leak_hi["regimes"]["mean_uniform"]["frac_T_excess_gt_0p15"] == 1.0


def test_synthetic_coadd_shear_budget_closure_and_stress() -> None:
    inputs = ProperMotionBudgetInputs(
        epoch_dx_arcsec=0.02,  # 20 mas coherent offset
        epoch_dy_arcsec=0.0,
        pm_delta_T_over_T=0.002,
        pm_delta_g1=0.0005,
        pm_delta_g2=0.0,
    )
    res = simulate_pm_and_epoch_mismatch_shear_budget(inputs, n_gal=12, n_exp=3, stress_factor=5.0, stamp_size=40, seed=99)

    # Null arm must be identically zero (by construction of paired CRN subtraction)
    assert abs(res["arms"]["null"]["gs_0.4_smooth"]["delta_m"]) < 1.0e-12
    assert abs(res["arms"]["null"]["gs_0.4_smooth"]["abs_delta_c"]) < 1.0e-12
    assert abs(res["arms"]["null"]["mcal_0.707"]["delta_m"]) < 1.0e-12
    assert abs(res["arms"]["null"]["mcal_0.707"]["abs_delta_c"]) < 1.0e-12

    # Self-centered mcal_0.707 must be immune to static epoch centroid offset alone
    assert res["arms"]["epoch_mismatch_1x"]["mcal_0.707"]["abs_delta_c"] < 1.0e-5
    # Fixed-centroid gs_0.4_smooth responds to centroid offset, and stress_5x amplifies strongly
    dc_1x = res["arms"]["epoch_mismatch_1x"]["gs_0.4_smooth"]["abs_delta_c"]
    dc_5x = res["arms"]["stress_10x"]["gs_0.4_smooth"]["abs_delta_c"]
    assert dc_1x > 0.0
    assert dc_5x > 5.0 * dc_1x
