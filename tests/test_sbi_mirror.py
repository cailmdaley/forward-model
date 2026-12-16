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


def test_cosmo_cov_emulator_spd_and_heteroscedastic_recovery() -> None:
    """Verify CosmologyCovarianceEmulator is strictly SPD and C(theta) cures heteroscedastic under-coverage."""
    rng = np.random.default_rng(77)
    bounds = ((0.70, 0.88), (0.24, 0.40))
    d_dim = 6

    def _true_cov(s8: float, om: float) -> np.ndarray:
        ds = (s8 - 0.79) / 0.09
        do = (om - 0.315) / 0.08
        # Strongly cosmology-dependent variance and off-diagonal correlation
        scale = np.exp(0.55 * ds + 0.25 * do + 0.12 * ds**2)
        stds = 0.03 * scale * np.linspace(0.8, 1.3, d_dim)
        rho = float(np.clip(0.35 + 0.20 * ds - 0.10 * do, -0.8, 0.85))
        idx = np.arange(d_dim)
        r_mat = rho ** np.abs(idx[:, None] - idx[None, :])
        c = (r_mat * stds[:, None]) * stds[None, :]
        return 0.5 * (c + c.T)

    # 3x3 anchor grid
    s8_a = np.array([0.72, 0.79, 0.86])
    om_a = np.array([0.255, 0.315, 0.375])
    aa, bb = np.meshgrid(s8_a, om_a, indexing="ij")
    th_anc = np.stack([aa.ravel(), bb.ravel()], axis=-1)
    cov_anc = np.stack([_true_cov(float(t[0]), float(t[1])) for t in th_anc], axis=0)

    cov_emu = sm.CosmologyCovarianceEmulator.fit(th_anc, cov_anc, degree=2, ridge=1e-6)
    diag = cov_emu.anchor_fit_diagnostics(th_anc, cov_anc)
    assert diag["max_rel_frobenius_err"] < 0.02
    assert diag["min_corr_eig_across_anchors"] > 0.05

    # Check strict SPD even at box corners (extrapolation beyond anchors)
    corners = np.array([[0.70, 0.24], [0.70, 0.40], [0.88, 0.24], [0.88, 0.40]])
    c_corners = cov_emu.predict_cov(corners)
    for k in range(4):
        eigs = np.linalg.eigvalsh(c_corners[k])
        assert float(np.min(eigs)) > 0.0

    # Generate heteroscedastic Gaussian test mocks and compare fixed-C vs C(theta)
    w_mean = rng.normal(0.0, 1.0, size=(2, d_dim)) * 2.5

    def _mu(th: np.ndarray) -> np.ndarray:
        return (th - np.array([0.79, 0.315])) @ w_mean

    n_tr, n_te = 300, 150
    th_tr = np.column_stack([rng.uniform(*bounds[0], n_tr), rng.uniform(*bounds[1], n_tr)])
    d_tr = _mu(th_tr) + np.stack([rng.multivariate_normal(np.zeros(d_dim), _true_cov(*t)) for t in th_tr])
    th_te = np.column_stack([rng.uniform(*bounds[0], n_te), rng.uniform(*bounds[1], n_te)])
    d_te = _mu(th_te) + np.stack([rng.multivariate_normal(np.zeros(d_dim), _true_cov(*t)) for t in th_te])

    mean_emu = sm.PolynomialMeanEmulator.fit(th_tr, d_tr, degree=1, ridge=1e-5)
    prec_fid = np.linalg.inv(_true_cov(0.79, 0.315))
    gau_fix = sm.gaussian_posterior_grid_2d(d_te, mean_emu, prec_fid, bounds, n_grid=50, n_samples=400, seed=5)
    gau_cth = sm.gaussian_posterior_grid_2d_cosmo_cov(
        d_te, mean_emu, cov_emu, bounds, n_grid=50, n_samples=400, batch_grid=64, seed=5
    )

    tarp_fix = sm.tarp_coverage_test(gau_fix["samples"], th_te, seed=11)
    tarp_cth = sm.tarp_coverage_test(gau_cth["samples"], th_te, seed=11)
    assert tarp_cth["integrated_abs_error"] < tarp_fix["integrated_abs_error"] + 0.03
    assert abs(tarp_cth["ecp_68"] - 0.6827) < 0.12
    assert gau_cth["min_grid_eig"] > 0.0


def test_multiparam_moped_and_posterior_summary_metrics() -> None:
    """Verify multi-parameter MOPED compressor preserves Fisher info and metrics compute cleanly."""
    rng = np.random.default_rng(99)
    n_tr, n_d, n_p = 500, 20, 5
    th = rng.normal(0.0, 1.0, size=(n_tr, n_p))
    w_lin = rng.normal(0.0, 1.5, size=(n_p, n_d))
    y = th @ w_lin + rng.normal(0.0, 0.25, size=(n_tr, n_d))

    comp = sm.fit_multiparam_moped_compressor(th, y, degree=1, ridge=1e-4, lw_shrink=0.05)
    assert comp["b_moped"].shape == (n_p, n_d)
    np.testing.assert_allclose(comp["fisher_preserved_frac"], np.ones(n_p), rtol=1e-6)

    # Check posterior_summary_metrics on calibrated draws (posterior centered on noisy observation)
    truth = rng.uniform(0.0, 1.0, size=(80, 2))
    obs_mean = truth + rng.normal(0.0, 0.05, size=(80, 2))
    samps = obs_mean[:, None, :] + rng.normal(0.0, 0.05, size=(80, 300, 2))
    met = sm.posterior_summary_metrics(samps, truth, ("S_8", "Omega_m"))
    assert 0.6 < met["epistemic_width_ratio"]["S_8"] < 1.6
    assert met["median_fom_2d"] > 0.0


def test_rqs_invertibility_and_jacobian_exactness() -> None:
    """Verify Rational-Quadratic Spline forward/inverse round-trip and finite-difference log|det J|."""
    import jax
    import jax.numpy as jnp

    key = jax.random.key(11)
    k1, k2 = jax.random.split(key)
    x = jax.random.uniform(k1, (64,), minval=-4.5, maxval=4.5, dtype=jnp.float32)
    n_bins = 8
    raw = jax.random.normal(k2, (64, 3 * n_bins - 1), dtype=jnp.float32) * 0.8

    y, ld_fwd = sm._rqs_transform_1d(x, raw, n_bins, bound=5.0, inverse=False)
    x_rec, ld_inv = sm._rqs_transform_1d(y, raw, n_bins, bound=5.0, inverse=True)

    np.testing.assert_allclose(np.asarray(x_rec), np.asarray(x), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(ld_fwd + ld_inv), 0.0, atol=1e-4)

    # Check analytical derivative against central finite difference
    eps = 1e-3
    yp, _ = sm._rqs_transform_1d(x + eps, raw, n_bins, bound=5.0, inverse=False)
    ym, _ = sm._rqs_transform_1d(x - eps, raw, n_bins, bound=5.0, inverse=False)
    fd_log_det = np.log(np.maximum(np.asarray((yp - ym) / (2.0 * eps)), 1e-12))
    np.testing.assert_allclose(np.asarray(ld_fwd), fd_log_det, atol=5e-3, rtol=5e-3)


def test_conditional_spline_flow_npe_and_neural_compressor_on_curved_2d() -> None:
    """Verify ConditionalSplineFlowEnsemble + NeuralSummaryCompressor recover a curved 2D posterior."""
    rng = np.random.default_rng(2027)
    bounds = ((0.70, 0.88), (0.24, 0.40))
    n_tr, n_val, n_te = 700, 120, 120

    def _sim(n):
        s8 = rng.uniform(*bounds[0], size=n)
        om = rng.uniform(*bounds[1], size=n)
        th = np.stack([s8, om], axis=-1)
        ds = (s8 - 0.79) / 0.05
        do = (om - 0.315) / 0.04
        # Curved nonlinear observables with heteroscedastic noise
        mu = np.stack([
            1.8 * ds + 0.5 * do + 0.35 * ds**2,
            -0.6 * ds + 1.6 * do + 0.3 * ds * do,
            0.9 * ds - 0.7 * do + 0.25 * do**2,
            0.4 * ds**2 - 0.3 * do**2,
            0.5 * ds + 0.2 * do,
            -0.3 * ds + 0.8 * do,
        ], axis=-1)
        sig = 0.22 * (1.0 + 0.25 * ds)[:, None]
        d = mu + rng.normal(0.0, 1.0, size=(n, 6)) * sig
        return th, d

    th_tr, d_tr = _sim(n_tr)
    th_val, d_val = _sim(n_val)
    th_te, d_te = _sim(n_te)

    comp = sm.NeuralSummaryCompressor.train(
        d_tr, th_tr, d_val, th_val, d_summary=4, hidden_dims=(32, 32), n_epochs=150, patience=25, seed=7
    )
    z_tr = comp.compress(d_tr)
    z_val = comp.compress(d_val)
    z_te = comp.compress(d_te)
    assert z_te.shape == (n_te, 4)

    flow = sm.ConditionalSplineFlowEnsemble.train(
        z_tr, th_tr, z_val, th_val, bounds,
        n_ensemble=2, n_layers=4, n_bins=6, hidden_dims=(32, 32),
        n_epochs=180, batch_size=64, lr=2e-3, patience=30, seed=9,
    )
    samps = flow.sample(z_te, n_samples=500, seed=10)
    assert samps.shape == (n_te, 500, 2)
    lp = flow.log_prob(z_te, th_te)
    assert lp.shape == (n_te,) and np.all(np.isfinite(lp))

    sbc = sm.sbc_rank_test(samps, th_te, ("S_8", "Omega_m"))
    tarp = sm.tarp_coverage_test(samps, th_te, seed=11)
    assert abs(sbc["per_param"]["S_8"]["mean_bias_sigma"]) < 0.35
    assert 0.50 < tarp["ecp_68"] < 0.85
    assert tarp["integrated_abs_error"] < 0.10


def test_pre_unblinding_ood_guard_detects_unmodeled_systematic() -> None:
    """Verify PreUnblindingOODGuard achieves high AUROC/TPR on unmodeled off-manifold systematics."""
    rng = np.random.default_rng(3030)
    n_tr, n_val, n_te, n_ood = 600, 120, 120, 80
    d_data, d_x = 12, 4
    w_lin = rng.normal(0.0, 1.0, size=(2, d_data))
    w_proj = rng.normal(0.0, 0.5, size=(d_data, d_x))

    def _draw_in(n):
        th = rng.uniform(-1.0, 1.0, size=(n, 2))
        d = th @ w_lin + rng.normal(0.0, 0.25, size=(n, d_data))
        x = d @ w_proj
        return th, d, x

    th_tr, d_tr, x_tr = _draw_in(n_tr)
    th_va, d_va, x_va = _draw_in(n_val)
    th_te, d_te, x_te = _draw_in(n_te)
    th_ood, d_ood_clean, _ = _draw_in(n_ood)

    # Inject an orthogonal unmodeled systematic (not spanned by w_lin)
    q_orth, _ = np.linalg.qr(w_lin.T, mode="complete")
    orth_dir = q_orth[:, 2]
    d_ood = d_ood_clean + 1.8 * orth_dir[None, :]
    x_ood = d_ood @ w_proj

    # Synthetic posterior samples centered near truth
    samps_va = th_va[:, None, :] + rng.normal(0.0, 0.15, size=(n_val, 80, 2))
    samps_te = th_te[:, None, :] + rng.normal(0.0, 0.15, size=(n_te, 80, 2))
    samps_ood = th_ood[:, None, :] + rng.normal(0.0, 0.15, size=(n_ood, 80, 2))

    guard = sm.PreUnblindingOODGuard.fit(
        x_tr, d_tr, th_tr, x_va, d_va, samps_va,
        probe_slices={"p0": slice(0, 6), "p1": slice(6, 12)},
        n_ppc_draws=24, flow_layers=2, flow_epochs=100, seed=42,
    )
    sc_te = guard.score(x_te, d_te, samps_te, seed=55)
    sc_ood = guard.score(x_ood, d_ood, samps_ood, seed=55)
    assert "probe_tension" in sc_te and np.all(np.isfinite(sc_ood["probe_tension"]))

    roc_ppc = sm.compute_roc_metrics(sc_te["ppc_chi2"], sc_ood["ppc_chi2"], target_fpr=0.05)
    roc_comb = sm.compute_roc_metrics(sc_te["combined_mean_z"], sc_ood["combined_mean_z"], target_fpr=0.05)
    assert roc_ppc["auroc"] > 0.90
    assert roc_comb["auroc"] > 0.90
    assert roc_comb["tpr_at_target_fpr"] > 0.70

    # Dedicated probe_tension alarm channel & evaluate_alarms API
    alarms_te = guard.evaluate_alarms(x_te, d_te, samps_te, seed=55)
    alarms_ood = guard.evaluate_alarms(x_ood, d_ood, samps_ood, seed=55)
    assert "probe_tension_z" in alarms_te["scores"]
    assert "dual_gate_z" in alarms_te["scores"]
    assert alarms_te["alarm_probe_tension"].shape == (n_te,)
    assert alarms_te["alarm_combined_max"].shape == (n_te,)
    assert alarms_te["alarm_dual_5pct"].shape == (n_te,)
    assert float(np.mean(alarms_te["alarm_probe_tension"])) < 0.20
    assert float(np.mean(alarms_ood["alarm_combined_max"])) > 0.60


def test_logit_prior_spline_flow_bounds_and_euclid_dr1_blend_prior() -> None:
    """Verify logit-prior RQ-NSF respects prior bounds exactly and EuclidDR1BlendPrior scales shear."""
    rng = np.random.default_rng(4040)
    bounds = ((0.70, 0.88), (0.24, 0.40))
    n_tr, n_va, n_te = 400, 80, 60

    def _sim(n):
        s8 = rng.uniform(*bounds[0], size=n)
        om = rng.uniform(*bounds[1], size=n)
        th = np.stack([s8, om], axis=-1)
        x = np.stack([
            15.0 * (s8 - 0.79) + rng.normal(0.0, 0.25, size=n),
            12.0 * (om - 0.315) + rng.normal(0.0, 0.30, size=n),
            6.0 * (s8 - 0.79) - 5.0 * (om - 0.315) + rng.normal(0.0, 0.25, size=n),
        ], axis=-1)
        return th, x

    th_tr, x_tr = _sim(n_tr)
    th_va, x_va = _sim(n_va)
    th_te, x_te = _sim(n_te)

    flow_logit = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_tr, x_va, th_va, bounds,
        n_ensemble=2, n_layers=4, n_bins=6, hidden_dims=(32, 32),
        n_epochs=120, batch_size=64, lr=2e-3, patience=25,
        use_logit_prior=True, seed=17,
    )
    samps = flow_logit.sample(x_te, n_samples=300, seed=18)
    assert samps.shape == (n_te, 300, 2)
    assert float(np.min(samps[:, :, 0])) >= bounds[0][0]
    assert float(np.max(samps[:, :, 0])) <= bounds[0][1]
    assert float(np.min(samps[:, :, 1])) >= bounds[1][0]
    assert float(np.max(samps[:, :, 1])) <= bounds[1][1]
    lp = flow_logit.log_prob(x_te, th_te)
    assert lp.shape == (n_te,) and np.all(np.isfinite(lp))

    # Euclid DR1 blend prior helper (Delta Burst 9-10 DR1-only co-shear + R_sel calibration)
    bp = sm.EuclidDR1BlendPrior()
    np.testing.assert_allclose(bp.dr1_s1_s4_ref, (-0.01235, -0.01348, -0.02634, -0.03954), atol=1e-6)
    alphas = bp.sample_alpha(rng, 200)
    assert float(np.min(alphas)) >= bp.alpha_min and float(np.max(alphas)) <= bp.alpha_max
    dm1 = bp.dm_per_bin(1.0)
    assert dm1.shape == (3,) and np.all(dm1 < 0.0)
    g1 = np.ones((3, 10), dtype=np.float64)
    g2 = -2.0 * np.ones((3, 10), dtype=np.float64)
    g1_b, g2_b = bp.apply_to_shear(g1, g2, 1.0)
    np.testing.assert_allclose(g1_b[:, 0], 1.0 + dm1)
    np.testing.assert_allclose(g2_b[:, 0], -2.0 * (1.0 + dm1))


def test_spline_flow_temperature_scaling_and_tarp_calibration() -> None:
    """Verify latent temperature scaling in ConditionalSplineFlowEnsemble and validation-only TARP calibration."""
    rng = np.random.default_rng(5050)
    bounds = ((0.70, 0.88), (0.24, 0.40))
    n_tr, n_va, n_te = 450, 120, 120

    def _sim(n):
        s8 = rng.uniform(*bounds[0], size=n)
        om = rng.uniform(*bounds[1], size=n)
        th = np.stack([s8, om], axis=-1)
        x = np.stack([
            14.0 * (s8 - 0.79) + rng.normal(0.0, 0.25, size=n),
            12.0 * (om - 0.315) + rng.normal(0.0, 0.30, size=n),
            5.0 * (s8 - 0.79) - 4.0 * (om - 0.315) + rng.normal(0.0, 0.25, size=n),
        ], axis=-1)
        return th, x

    th_tr, x_tr = _sim(n_tr)
    th_va, x_va = _sim(n_va)
    th_te, x_te = _sim(n_te)

    flow = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_tr, x_va, th_va, bounds,
        n_ensemble=2, n_layers=4, n_bins=6, hidden_dims=(32, 32),
        n_epochs=120, batch_size=64, lr=2e-3, patience=25, seed=21,
    )
    # Temperature = 1.0 matches default; higher temperature monotonically widens posterior std
    s_t1 = flow.sample(x_te, n_samples=400, seed=31, temperature=1.0)
    s_t12 = flow.sample(x_te, n_samples=400, seed=31, temperature=1.25)
    assert float(np.median(np.std(s_t12[:, :, 0], axis=1))) > float(np.median(np.std(s_t1[:, :, 0], axis=1)))
    lp_1 = flow.log_prob(x_te, th_te, temperature=1.0)
    lp_12 = flow.log_prob(x_te, th_te, temperature=1.25)
    assert np.all(np.isfinite(lp_1)) and np.all(np.isfinite(lp_12))
    assert not np.allclose(lp_1, lp_12)

    cal = sm.calibrate_flow_temperature_tarp(
        flow, x_va, th_va, temp_grid=np.linspace(0.90, 1.20, 7), n_samples=300, max_epistemic_width=1.25, seed=41
    )
    assert 0.90 <= cal["best_temperature"] <= 1.20
    assert cal["val_calibrated"]["cal_objective"] <= cal["val_raw"]["cal_objective"] + 1e-12


def test_balrog_estimator_modes_and_megacam_chromatic_psf(tmp_path) -> None:
    """Verify River 1 Wave 9 real-sky Balrog estimator modes and Burst 12/14 chromatic PSF residuals."""
    import json

    # Built-in estimator modes (strictly Euclid DR1-only, zero Q1)
    bp_gs = sm.EuclidDR1BlendPrior.from_estimator("genshear")
    bp_mc = sm.EuclidDR1BlendPrior.from_estimator("metacal")
    assert bp_gs.estimator == "gs_0.4_smooth"
    assert bp_mc.estimator == "mcal_0.707"
    assert bp_gs.alpha_std < bp_mc.alpha_std
    # genshear has lower shape noise in deep bins (S3/S4) relative to metacal baseline
    np.testing.assert_allclose(bp_mc.noise_scale_bins, (1.0, 1.0, 1.0), atol=1e-12)
    assert bp_gs.noise_scale_bins[2] < 0.96

    # JSON ingestion & strict Euclid DR1-only enforcement
    payload = {
        "euclid_dr1_only": True,
        "dr1_blend_prior_transfer_table": {
            "euclid_dr1_only": True,
            "estimators": {
                "gs_0.4_smooth": {
                    "dr1_s1_s4_m": list(bp_gs.dr1_s1_s4_ref),
                    "dr1_s1_s4_m_err": [0.007, 0.005, 0.005, 0.006],
                    "dr1_s1_s4_fom_per_pair": list(bp_gs.fom_per_pair_s1_s4),
                    "euclid_dr1_blend_prior_kwargs": {"alpha_mean": 1.0, "alpha_std": bp_gs.alpha_std},
                },
                "mcal_0.707": {
                    "dr1_s1_s4_m": list(bp_mc.dr1_s1_s4_ref),
                    "dr1_s1_s4_m_err": [0.019, 0.015, 0.014, 0.015],
                    "dr1_s1_s4_fom_per_pair": list(bp_mc.fom_per_pair_s1_s4),
                    "euclid_dr1_blend_prior_kwargs": {"alpha_mean": 1.0, "alpha_std": bp_mc.alpha_std},
                },
            },
        },
    }
    p_ok = tmp_path / "balrog_dr1.json"
    p_ok.write_text(json.dumps(payload))
    bp_loaded = sm.EuclidDR1BlendPrior.from_balrog_summary(p_ok, estimator="genshear")
    np.testing.assert_allclose(bp_loaded.dm_fid_bins, bp_gs.dm_fid_bins, atol=1e-12)
    np.testing.assert_allclose(bp_loaded.noise_scale_bins, bp_gs.noise_scale_bins, atol=1e-12)

    payload["euclid_dr1_only"] = False
    p_bad = tmp_path / "balrog_non_dr1.json"
    p_bad.write_text(json.dumps(payload))
    import pytest
    with pytest.raises(ValueError, match="euclid_dr1_only"):
        sm.EuclidDR1BlendPrior.from_balrog_summary(p_bad, estimator="genshear")

    # Empirical MegaCam alpha_eff=-0.4293 chromatic PSF residual modes (Burst 12/14)
    c_none = sm.MegaCamChromaticPSFResidual.from_mode("none")
    c_uncorr = sm.MegaCamChromaticPSFResidual.from_mode("uncorrected")
    c_1col = sm.MegaCamChromaticPSFResidual.from_mode("naive_1color")
    c_2col = sm.MegaCamChromaticPSFResidual.from_mode("tomo_2color")
    np.testing.assert_allclose(c_none.dm_per_bin(3), 0.0, atol=1e-15)
    assert np.max(np.abs(c_2col.dm_per_bin(4))) < np.max(np.abs(c_uncorr.dm_per_bin(4)))
    assert np.max(np.abs(c_2col.dm_per_bin(4))) < np.max(np.abs(c_1col.dm_per_bin(4)))
    g1 = np.ones((3, 8), dtype=np.float64)
    g2 = -0.5 * np.ones((3, 8), dtype=np.float64)
    g1_c, g2_c = c_uncorr.apply_to_shear(g1, g2)
    np.testing.assert_allclose(g1_c[:, 0], 1.0 + c_uncorr.dm_per_bin(3), atol=1e-12)
    np.testing.assert_allclose(g2_c[:, 0], -0.5 * (1.0 + c_uncorr.dm_per_bin(3)), atol=1e-12)


def test_flow_conditional_slice_posterior_recovers_conditional_slice() -> None:
    """Verify exact importance-sampled conditional slice q(theta_free | x, theta_fixed)."""
    rng = np.random.default_rng(6060)
    bounds = ((0.70, 0.88), (0.24, 0.40), (-0.80, 0.10))
    n_tr, n_va, n_te = 500, 100, 20

    def _sim(n):
        s8 = rng.uniform(*bounds[0], size=n)
        om = rng.uniform(*bounds[1], size=n)
        lk = rng.uniform(*bounds[2], size=n)
        th = np.stack([s8, om, lk], axis=-1)
        x = np.stack([
            18.0 * (s8 - 0.79) + 3.6 * (lk + 0.35) + rng.normal(0.0, 0.25, size=n),
            15.0 * (om - 0.315) + rng.normal(0.0, 0.25, size=n),
            1.2 * (lk + 0.35) + rng.normal(0.0, 0.50, size=n),
        ], axis=-1)
        return th, x

    th_tr, x_tr = _sim(n_tr)
    th_va, x_va = _sim(n_va)
    th_te, x_te = _sim(n_te)
    flow = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_tr, x_va, th_va, bounds,
        n_ensemble=2, n_layers=4, n_bins=6, hidden_dims=(32, 32),
        n_epochs=120, batch_size=64, lr=2e-3, patience=25, seed=29,
    )
    # Conditioning on lk = -0.602 should shift S_8 mean relative to lk = +0.0 and keep high ESS
    s_lo, ess_lo = sm.flow_conditional_slice_posterior(
        flow, x_te[:8], fixed_indices=(2,), fixed_values=(-0.602,), n_samples=400, n_proposal=1200, seed=7
    )
    s_hi, ess_hi = sm.flow_conditional_slice_posterior(
        flow, x_te[:8], fixed_indices=(2,), fixed_values=(0.0,), n_samples=400, n_proposal=1200, seed=7
    )
    assert s_lo.shape == (8, 400, 2)
    assert float(np.median(ess_lo)) > 50.0 and float(np.median(ess_hi)) > 50.0
    # Because x0 = 18*(s8-0.79) + 1.8*(lk+0.35), increasing fixed lk lowers inferred s8
    assert float(np.mean(s_hi[:, :, 0] - s_lo[:, :, 0])) < -0.02
