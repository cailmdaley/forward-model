"""Unit and statistical calibration tests for `narcissus.sbi_mirror`."""

from __future__ import annotations

import numpy as np

from narcissus import sbi_mirror as sm


def test_moped_preserves_full_fisher_and_whitens_covariance() -> None:
    rng = np.random.default_rng(7)
    n_d, n_p = 25, 3
    a = rng.normal(0.0, 1.0, size=(n_d, n_d))
    cov = a @ a.T + 2.0 * np.eye(n_d)
    prec = np.linalg.inv(cov)
    jac = rng.normal(0.0, 1.0, size=(n_d, n_p))

    b_mat, frac = sm.moped_compression_matrix(jac, prec, cov=cov)
    assert b_mat.shape == (n_p, n_d)
    np.testing.assert_allclose(frac, np.ones(n_p), rtol=1e-10)
    np.testing.assert_allclose(b_mat @ cov @ b_mat.T, np.eye(n_p), atol=1e-10)
    f_full = jac.T @ prec @ jac
    f_comp = (b_mat @ jac).T @ (b_mat @ jac)
    np.testing.assert_allclose(f_comp, f_full, rtol=1e-10, atol=1e-10)


def test_sbc_and_tarp_detect_calibrated_vs_overconfident_posteriors() -> None:
    rng = np.random.default_rng(123)
    n_test, n_samp, d = 500, 600, 2
    truth = rng.uniform(0.15, 0.85, size=(n_test, d))
    sigma_true = 0.04
    obs_mean = truth + rng.normal(0.0, sigma_true, size=(n_test, d))

    # Calibrated posterior: width matches noise
    samps_cal = obs_mean[:, None, :] + rng.normal(0.0, sigma_true, size=(n_test, n_samp, d))
    # Overconfident (under-covering) posterior: width is 0.45x true noise
    samps_overconf = obs_mean[:, None, :] + rng.normal(0.0, 0.45 * sigma_true, size=(n_test, n_samp, d))

    sbc_cal = sm.sbc_rank_test(samps_cal, truth, ("S_8", "Omega_m"))
    tarp_cal = sm.tarp_coverage_test(samps_cal, truth, seed=42)
    tarp_bad = sm.tarp_coverage_test(samps_overconf, truth, seed=42)

    assert abs(sbc_cal["per_param"]["S_8"]["coverage_68"] - 0.6827) < 0.08
    assert abs(tarp_cal["ecp_68"] - 0.6827) < 0.08
    assert tarp_cal["integrated_abs_error"] < 0.06
    # Overconfident posterior must clearly under-cover in TARP at high credibility
    assert tarp_bad["ecp_95"] < 0.85
    assert tarp_bad["signed_coverage_deviation"] < -0.04
    assert tarp_bad["integrated_abs_error"] > 0.08


def test_mdn_npe_vs_gaussian_on_synthetic_heteroscedastic_2d() -> None:
    """Verify ConditionalMDNEnsemble + gridded Gaussian posterior recover truth with calibrated TARP."""
    rng = np.random.default_rng(2026)
    bounds = ((0.70, 0.88), (0.24, 0.40))
    n_tr, n_val, n_te = 600, 100, 100

    def _sim(n):
        s8 = rng.uniform(*bounds[0], size=n)
        om = rng.uniform(*bounds[1], size=n)
        th = np.stack([s8, om], axis=-1)
        # Weakly nonlinear mean + cosmology-dependent noise (mild heteroscedasticity)
        mu = np.stack([
            2.5 * (s8 - 0.79) + 0.6 * (om - 0.315) + 3.0 * (s8 - 0.79) ** 2,
            -0.8 * (s8 - 0.79) + 2.2 * (om - 0.315),
            1.4 * (s8 - 0.79) * (om - 0.315),
        ], axis=-1)
        sig = 0.035 * (1.0 + 1.5 * (s8 - 0.79))[:, None]
        d = mu + rng.normal(0.0, 1.0, size=(n, 3)) * sig
        return th, d

    th_tr, d_tr = _sim(n_tr)
    th_val, d_val = _sim(n_val)
    th_te, d_te = _sim(n_te)

    # Fiducial covariance at center
    _, d_fid = _sim(1)
    # Use constant noise covariance at fiducial for matched Gaussian likelihood
    cov_fid = (0.035**2) * np.eye(3)
    prec_fid = np.linalg.inv(cov_fid)
    emu = sm.PolynomialMeanEmulator.fit(th_tr, d_tr, degree=2)

    gau = sm.gaussian_posterior_grid_2d(d_te, emu, prec_fid, bounds, n_grid=80, n_samples=500, seed=1)
    mdn = sm.ConditionalMDNEnsemble.train(
        d_tr, th_tr, d_val, th_val, bounds,
        n_ensemble=2, n_comp=4, hidden_dims=(32, 32), n_epochs=180, batch_size=64, patience=30, seed=1,
    )
    sbi_samps = mdn.sample(d_te, n_samples=500, seed=2)
    comp = sm.compare_sbi_vs_gaussian(sbi_samps, gau["samples"], th_te, ("S_8", "Omega_m"), seed=3)

    assert abs(comp["sbi_sbc"]["per_param"]["S_8"]["mean_bias_sigma"]) < 0.35
    assert 0.50 < comp["sbi_tarp"]["ecp_68"] < 0.85
    assert 0.50 < comp["gaussian_tarp"]["ecp_68"] < 0.85
    assert 0.5 < comp["width_ratio_sbi_over_gaussian"]["S_8"] < 1.8
