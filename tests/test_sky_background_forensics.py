"""Unit tests for `narcissus.images.psf.sky_background_forensics`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.images.psf.sky_background_forensics import (
    build_uberseg_noise_replaced_stamp,
    compute_fisher_bias,
    compute_lower_tail_sky_sigma,
    estimate_blank_sky_mesh,
    make_sky_perturbation_stamp,
    measure_radial_empty_sky_profile,
    propagate_global_sky_offset_to_tomo_dm,
    propagate_radial_moat_to_gammat_and_xlens,
    radial_moat_derivatives,
    summarize_gradient_curvature_response,
    summarize_paired_pedestal_slope,
)


def test_lower_tail_sky_sigma_resists_positive_source_wings() -> None:
    rng = np.random.default_rng(42)
    sky = rng.normal(3.5, 2.0, size=50_000)
    # Add 5% positive faint-source wing contamination
    sky[:2500] += rng.exponential(8.0, size=2500)
    med, sig = compute_lower_tail_sky_sigma(sky)
    assert abs(med - 3.5) < 0.2
    assert abs(sig - 2.0) < 0.15


def test_sky_perturbation_stamp_exact_moments_and_sign() -> None:
    nx, ny = 51, 51
    sig = 10.0
    sc = 0.2
    st_ped = make_sky_perturbation_stamp(nx, ny, sig, pedestal_sigma=0.05, pixel_scale=sc)
    assert np.allclose(st_ped, 0.5)

    st_grad = make_sky_perturbation_stamp(nx, ny, sig, grad_x_sigma_per_arcsec=0.1, pixel_scale=sc)
    assert abs(float(np.mean(st_grad))) < 1e-12
    assert st_grad[25, 35] > 0.0 and np.isclose(st_grad[25, 35], -st_grad[25, 15])

    st_quad = make_sky_perturbation_stamp(nx, ny, sig, quad_e1_sigma_per_arcsec2=0.02, pixel_scale=sc)
    # Quadrupole (x^2 - y^2) is positive on x-axis, negative on y-axis, zero mean on square stamp
    assert abs(float(np.mean(st_quad))) < 1e-12
    assert st_quad[25, 40] > 0.0 and np.isclose(st_quad[25, 40], -st_quad[40, 25])


def test_uberseg_noise_replaced_stamp_masks_neighbor_only() -> None:
    rng = np.random.default_rng(7)
    stamp = rng.normal(0.0, 1.0, size=(65, 65))
    # Inject bright neighbor 18 px away from center (32, 32)
    yy, xx = np.mgrid[0:65, 0:65]
    stamp += 25.0 * np.exp(-0.5 * ((xx - 50.0) ** 2 + (yy - 32.0) ** 2) / 2.5 ** 2)
    cleaned, has_nb = build_uberseg_noise_replaced_stamp(stamp, 1.0, rng)
    assert has_nb is True
    assert cleaned.shape == (65, 65)
    assert abs(float(cleaned[32, 50])) < 6.0  # neighbor replaced by sky noise


def test_paired_pedestal_slope_recovers_exact_linear_and_quadratic_terms() -> None:
    levels = (-0.05, -0.02, 0.0, 0.02, 0.05)
    x = np.asarray(levels, dtype=np.float64)
    n_tiles = 10
    rng = np.random.default_rng(123)
    tile_offsets = rng.normal(0.0, 0.01, size=(n_tiles, 1))
    slope_true = 0.080
    curv_true = 0.40
    m_jk = tile_offsets + slope_true * x[None, :] + 0.5 * curv_true * (x[None, :] ** 2)
    r_gamma_jk = np.exp(-2.0 * x[None, :]) * np.ones((n_tiles, 1))
    r_sel_jk = 0.05 - 0.5 * x[None, :] * np.ones((n_tiles, 1))
    r_tot_jk = r_gamma_jk + r_sel_jk
    n_eff_jk = 1000.0 * np.exp(4.0 * x[None, :]) * np.ones((n_tiles, 1))

    res = summarize_paired_pedestal_slope(m_jk, r_tot_jk, r_gamma_jk, r_sel_jk, n_eff_jk, levels)
    assert np.isclose(res.dm_db_slope, slope_true, atol=1e-10)
    assert np.isclose(res.d2m_db2_curv, curv_true, atol=1e-10)
    assert np.isclose(res.dln_neff_db, 4.0, atol=1e-10)
    assert np.isclose(res.dln_rgamma_db, -2.0, atol=1e-10)
    assert np.isclose(res.drsel_db, -0.5, atol=1e-10)
    assert res.dm_db_slope_err < 1e-10  # common tile offset cancels exactly


def test_gradient_curvature_response_parity_separation() -> None:
    n_tiles = 8
    z = np.zeros(n_tiles)
    res = summarize_gradient_curvature_response(
        gt_zero_jk=z,
        m_zero_jk=z,
        gt_grad_pos_jk=np.full(n_tiles, 0.002),
        gt_grad_neg_jk=np.full(n_tiles, 0.002),
        m_grad_pos_jk=np.full(n_tiles, -0.001),
        m_grad_neg_jk=np.full(n_tiles, -0.001),
        grad_amp=0.1,
        gt_quad_pos_jk=np.full(n_tiles, 0.005),
        gt_quad_neg_jk=np.full(n_tiles, -0.005),
        m_quad_pos_jk=z,
        m_quad_neg_jk=z,
        quad_amp=0.01,
        gt_iso_pos_jk=z,
        gt_iso_neg_jk=z,
        m_iso_pos_jk=np.full(n_tiles, 0.003),
        m_iso_neg_jk=np.full(n_tiles, -0.003),
        iso_amp=0.01,
    )
    assert np.isclose(res.dgt_dcq, 0.5)
    assert np.isclose(res.dgt_dgx_linear, 0.0)
    assert np.isclose(res.dgt_dgx2, 0.2)
    assert np.isclose(res.dm_dciso, 0.3)


def test_blank_sky_mesh_and_radial_moat_recovery() -> None:
    rng = np.random.default_rng(99)
    ny, nx = 512, 512
    yy, xx = np.mgrid[0:ny, 0:nx]
    # Smooth sky ramp + noise
    true_bg = 0.2 * (xx / nx) - 0.1 * (yy / ny)
    img = true_bg + rng.normal(0.0, 1.0, size=(ny, nx))
    empty = np.ones((ny, nx), dtype=bool)
    mesh = estimate_blank_sky_mesh(img, empty, cell_size=128)
    assert abs(mesh.lower_tail_sigma - 1.0) < 0.05
    assert float(np.std(mesh.mesh_bg - true_bg)) < 0.05

    # Inject a known negative radial moat around (256, 256)
    r_arc = np.hypot(xx - 256.0, yy - 256.0) * 0.2
    moat = -0.10 * np.exp(-0.5 * ((r_arc - 20.0) / 8.0) ** 2)
    res_sigma = moat + rng.normal(0.0, 0.01, size=(ny, nx))
    edges = np.array([5.0, 15.0, 25.0, 35.0, 45.0])
    sum_b, _, n_pix = measure_radial_empty_sky_profile(
        res_sigma, empty, np.array([256.0]), np.array([256.0]), edges, pixel_scale=0.2
    )
    prof = sum_b / np.maximum(n_pix, 1)
    assert prof[1] < -0.07  # 15-25 arcsec bin hits moat trough at 20 arcsec
    assert abs(prof[3]) < 0.015  # 35-45 arcsec bin recovers to ~0


def test_sign_convention_and_radial_moat_propagation_and_fisher() -> None:
    # Over-subtraction (+0.04 sigma) leaves -0.04 sigma in image -> negative dm for positive slope
    dm = propagate_global_sky_offset_to_tomo_dm({"S1": 0.08}, {"S1": 0.01}, delta_b_model_sigma=0.04)
    assert np.isclose(dm["S1"][0], -0.0032)

    r_arc = np.linspace(5.0, 180.0, 50)
    # Quadratic radial test b(r) = -0.02 * exp(-r/30)
    b_sig = -0.02 * np.exp(-r_arc / 30.0)
    derivs = radial_moat_derivatives(r_arc, b_sig)
    assert derivs.db_dr_sigma_per_arcsec[10] > 0.0  # rising from negative moat toward 0

    theta_arcmin = np.array([0.2, 0.5, 1.5, 5.0, 15.0, 40.0])
    gt_th = 1e-3 * (theta_arcmin ** -0.8)
    prop = propagate_radial_moat_to_gammat_and_xlens(
        theta_arcmin,
        chi_lens_mpc_h=1200.0,
        moat_r_arcsec=r_arc,
        moat_b_sigma=b_sig,
        dm_db_slope=0.08,
        dgt_dcq_slope=0.1,
        dgt_dgx2_slope=0.01,
        gammat_theory=gt_th,
        r_min_mpc_h=6.0,
    )
    # Production scales (theta >= 17.2' at chi=1200 Mpc/h) are well beyond 180"=3' moat -> zero shift
    assert abs(float(prop["delta_xlens_prod"])) < 1e-12
    assert float(prop["delta_xlens_small"]) != 0.0

    # Fisher bias exact check: delta_dv = J @ true_shift -> recovers true_shift exactly
    J = np.array([[1.0, 0.2], [0.0, 1.5], [0.5, -0.5]], dtype=np.float64)
    cinv = np.diag([100.0, 50.0, 80.0])
    true_shift = np.array([0.004, -0.006])
    fs = compute_fisher_bias(J @ true_shift, J, cinv, s8_idx=0, om_idx=1)
    assert np.isclose(fs.delta_s8, 0.004, atol=1e-12)
    assert np.isclose(fs.delta_om, -0.006, atol=1e-12)
    assert fs.delta_chi2 > 0.0
