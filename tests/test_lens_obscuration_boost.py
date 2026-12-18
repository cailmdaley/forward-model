"""Unit tests for narcissus.measure.lens_obscuration_boost."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.measure.lens_obscuration_boost import (
    compute_fisher_cosmology_and_xlens_shift,
    compute_jackknife_boost_decomposition,
    project_tangential_cross_shear,
    propagate_boost_obscuration_to_gammat,
    summarize_balrog_lens_halo_response,
)


def test_jackknife_boost_decomposition_exact_recovery() -> None:
    """Exact decomposition into physical boost and ground obscuration with jackknife errors."""
    rng = np.random.default_rng(42)
    n_patch, n_bins = 20, 6
    theta = np.geomspace(0.1, 20.0, n_bins)

    b_space_true = 1.0 + 0.4 * (theta / 0.1) ** -0.8
    obs_true = 0.25 * np.exp(-theta / 0.3)
    b_ground_true = b_space_true * (1.0 - obs_true)

    dr_s = np.full((n_patch, n_bins), 1000.0)
    dr_g = np.full((n_patch, n_bins), 800.0)
    noise_s = rng.normal(0.0, 0.005, size=(n_patch, n_bins))
    noise_g = rng.normal(0.0, 0.005, size=(n_patch, n_bins))

    dd_s = dr_s * (b_space_true[None, :] + noise_s)
    dd_g = dr_g * (b_ground_true[None, :] + noise_g)

    res = compute_jackknife_boost_decomposition(theta, dd_g, dr_g, dd_s, dr_s)

    np.testing.assert_allclose(res.b_space, b_space_true, atol=0.01)
    np.testing.assert_allclose(res.b_ground, b_ground_true, atol=0.01)
    np.testing.assert_allclose(res.physical_boost, b_space_true - 1.0, atol=0.01)
    np.testing.assert_allclose(res.obscuration, obs_true, atol=0.01)
    np.testing.assert_allclose(res.obscuration + res.ratio_ground_to_space, 1.0, atol=1e-12)
    assert np.all(res.obscuration_err > 0.0)
    assert res.cov_obscuration.shape == (n_bins, n_bins)


def test_project_tangential_cross_shear_rotation_invariance() -> None:
    """Tangential shear is strictly positive for pure tangential signal at any angle."""
    phi = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    gamma_t_true = 0.035
    gamma_x_true = -0.012

    # Inverse of e_t = -(e1 cos 2phi + e2 sin 2phi), e_x = e1 sin 2phi - e2 cos 2phi
    e1 = -gamma_t_true * np.cos(2.0 * phi) + gamma_x_true * np.sin(2.0 * phi)
    e2 = -gamma_t_true * np.sin(2.0 * phi) - gamma_x_true * np.cos(2.0 * phi)

    e_t, e_x = project_tangential_cross_shear(e1, e2, phi)
    np.testing.assert_allclose(e_t, gamma_t_true, atol=1e-14)
    np.testing.assert_allclose(e_x, gamma_x_true, atol=1e-14)


def test_summarize_balrog_lens_halo_response_recovers_biases() -> None:
    """Recovers radial completeness drop, Delta m_halo, and additive Delta gamma_t."""
    rng = np.random.default_rng(7)
    n_tiles, n_r, n_pairs, n_rand = 12, 4, 80, 120
    theta = np.array([2.0, 5.0, 15.0, 60.0])
    g_step = 0.02

    m_rand_true = -0.01
    dm_true = np.array([-0.08, -0.03, -0.005, 0.0])
    dgt_true = np.array([-0.006, -0.002, -0.0002, 0.0])
    f_rand_true = 0.90
    f_halo_true = np.array([0.45, 0.78, 0.89, 0.90])

    det_rand = rng.random((n_tiles, n_rand)) < f_rand_true
    gp_rand = (1.0 + m_rand_true) * g_step + rng.normal(0.0, 0.001, size=(n_tiles, n_rand))
    gm_rand = -(1.0 + m_rand_true) * g_step + rng.normal(0.0, 0.001, size=(n_tiles, n_rand))

    det_halo = np.zeros((n_tiles, n_r, n_pairs), dtype=bool)
    gp_halo = np.zeros((n_tiles, n_r, n_pairs))
    gm_halo = np.zeros((n_tiles, n_r, n_pairs))
    gt0_halo = np.zeros((n_tiles, n_r, n_pairs))
    gx0_halo = np.zeros((n_tiles, n_r, n_pairs))
    for ir in range(n_r):
        det_halo[:, ir, :] = rng.random((n_tiles, n_pairs)) < f_halo_true[ir]
        m_tot = m_rand_true + dm_true[ir]
        gp_halo[:, ir, :] = (1.0 + m_tot) * g_step + rng.normal(0.0, 0.001, size=(n_tiles, n_pairs))
        gm_halo[:, ir, :] = -(1.0 + m_tot) * g_step + rng.normal(0.0, 0.001, size=(n_tiles, n_pairs))
        gt0_halo[:, ir, :] = dgt_true[ir] + rng.normal(0.0, 0.0005, size=(n_tiles, n_pairs))
        gx0_halo[:, ir, :] = rng.normal(0.0, 0.0005, size=(n_tiles, n_pairs))

    summary = summarize_balrog_lens_halo_response(
        theta,
        det_halo,
        det_rand,
        gp_halo,
        gm_halo,
        gt0_halo,
        gx0_halo,
        gp_rand,
        gm_rand,
        g_step=g_step,
    )

    np.testing.assert_allclose(summary.dm_halo, dm_true, atol=0.005)
    np.testing.assert_allclose(summary.dgammat_add, dgt_true, atol=0.0005)
    np.testing.assert_allclose(summary.f_det_rel, f_halo_true / f_rand_true, atol=0.08)
    assert np.all(summary.dm_halo_err > 0.0)


def test_propagate_boost_obscuration_modes() -> None:
    """Verify exact sign and amplitude of all boost/obscuration/halo propagation modes."""
    gt = np.array([1e-3, 5e-4, 2e-4])
    b_space = np.array([1.25, 1.10, 1.02])
    b_ground = np.array([1.00, 1.05, 1.02])  # 20% obscuration in bin 0
    dm = np.array([-0.05, -0.01, 0.0])
    dg = np.array([-1e-4, -1e-5, 0.0])

    d_uncorr = propagate_boost_obscuration_to_gammat(gt, b_space, b_ground, mode="uncorrected_boost")
    np.testing.assert_allclose(d_uncorr, gt * (1.0 / b_space - 1.0))
    assert np.all(d_uncorr < 0.0)

    d_obs = propagate_boost_obscuration_to_gammat(gt, b_space, b_ground, mode="obscuration_biased_boost")
    np.testing.assert_allclose(d_obs, gt * (b_ground / b_space - 1.0))
    assert d_obs[0] < 0.0 and np.isclose(d_obs[2], 0.0)

    d_halo = propagate_boost_obscuration_to_gammat(gt, b_space, b_ground, dm_halo=dm, dgammat_add=dg, mode="balrog_halo_shear")
    np.testing.assert_allclose(d_halo, dm * gt + dg)

    d_comb = propagate_boost_obscuration_to_gammat(
        gt, b_space, b_ground, dm_halo=dm, dgammat_add=dg, mode="combined_obscuration_and_halo"
    )
    np.testing.assert_allclose(d_comb, gt * ((1.0 + dm) * (b_ground / b_space) - 1.0) + dg)


def test_fisher_xlens_exact_recovery() -> None:
    """A pure multiplicative shift eps * gamma_t recovers exact Delta X_lens = eps."""
    # 10 data points: 4 cosmic shear, 3 gamma_t, 3 w(theta)
    dv_fid = np.array([1.0, 0.8, 0.6, 0.4, 2.0, 1.5, 1.0, 3.0, 2.0, 1.0])
    gt_mask = np.array([False, False, False, False, True, True, True, False, False, False])
    # 2 parameters: S_8 (scales all), b_1 (scales gamma_t linearly, w quadratically)
    j_s8 = np.array([2.0, 1.6, 1.2, 0.8, 4.0, 3.0, 2.0, 6.0, 4.0, 2.0])
    j_b1 = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 1.5, 1.0, 6.0, 4.0, 2.0])
    jac = np.column_stack([j_s8, j_b1])
    inv_cov = np.diag(np.full(10, 100.0))

    eps = -0.05
    delta_dv = np.where(gt_mask, eps * dv_fid, 0.0)
    budget = compute_fisher_cosmology_and_xlens_shift(delta_dv, jac, inv_cov, gt_mask, dv_fid)

    assert np.isclose(budget.delta_xlens_fixed_cosmo, eps, atol=1e-12)
    assert np.isclose(budget.delta_xlens_marginalized, eps, atol=1e-10)
    assert budget.delta_chi2 > 0.0
    assert budget.sigma_xlens_marginalized >= budget.sigma_xlens_fixed_cosmo - 1e-12


def test_balrog_summary_rejects_single_tile() -> None:
    """Require at least 2 tiles for leave-one-tile-out jackknife."""
    with pytest.raises(ValueError, match="at least 2 tiles"):
        summarize_balrog_lens_halo_response(
            np.array([2.0]),
            np.ones((1, 1, 4), dtype=bool),
            np.ones((1, 4), dtype=bool),
            np.zeros((1, 1, 4)),
            np.zeros((1, 1, 4)),
            np.zeros((1, 1, 4)),
            np.zeros((1, 1, 4)),
            np.zeros((1, 4)),
            np.zeros((1, 4)),
        )
