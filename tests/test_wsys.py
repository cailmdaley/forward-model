"""Unit tests for narcissus.wsys (multi-band imaging-systematics weights)."""

from __future__ import annotations

import numpy as np

from narcissus import wsys


def test_standardize_and_ridge_recovers_linear_systematics():
    rng = np.random.default_rng(123)
    n_pix = 4000
    X_raw = rng.normal(size=(n_pix, 4))
    X_raw[0, 1] = np.nan
    X, _, _ = wsys.standardize_features(X_raw)
    assert np.all(np.isfinite(X))

    true_rel = np.clip(1.0 + 0.15 * X[:, 0] - 0.10 * X[:, 2], 0.5, 2.0)
    counts = rng.poisson(20.0 * true_rel).astype(np.float64)

    res = wsys.fit_ridge_wsys(counts, X, l2=10.0)
    assert res["r2"] > 0.25
    assert np.isclose(np.mean(res["weights"]), 1.0, atol=1e-6)
    # Weighted counts should flatten the trend with X[:, 0]
    corr_raw = np.corrcoef(counts, X[:, 0])[0, 1]
    corr_w = np.corrcoef(counts * res["weights"], X[:, 0])[0, 1]
    assert abs(corr_w) < 0.15 * abs(corr_raw)


def test_poly_and_mlp_cv_recover_nonlinear_systematics():
    rng = np.random.default_rng(456)
    n_pix = 3000
    X = rng.normal(size=(n_pix, 3))
    fold_id = rng.integers(0, 5, size=n_pix)
    # Strong nonlinear quadratic + interaction modulation
    true_rel = np.exp(0.18 * X[:, 0] - 0.12 * (X[:, 1] ** 2 - 1.0) + 0.14 * X[:, 0] * X[:, 2])
    true_rel = np.clip(true_rel, 0.5, 2.0)
    counts = rng.poisson(30.0 * true_rel).astype(np.float64)

    res_lin = wsys.fit_ridge_wsys(counts, X, l2=10.0)
    res_poly = wsys.fit_poly_ridge_wsys(counts, X, fold_id, l2_grid=(10.0, 50.0, 200.0))
    res_mlp = wsys.fit_mlp_sysnet_wsys(
        counts, X, fold_id, hidden_dims=(16, 8), l2=1e-3, lr=1e-2, n_epochs=40, batch_size=512, n_ensemble=1, seed=7
    )

    assert res_poly["r2_oof"] > res_lin["r2"] + 0.05
    assert res_mlp["r2_oof"] > res_lin["r2"] + 0.05
    assert res_poly["poisson_deviance_oof"] < res_lin["poisson_deviance"]
    assert res_mlp["poisson_deviance_oof"] < res_lin["poisson_deviance"]


def test_diagnose_property_importance_ranks_driver_first():
    rng = np.random.default_rng(789)
    X = rng.normal(size=(2000, 3))
    counts = rng.poisson(25.0 * np.clip(1.0 + 0.25 * X[:, 2], 0.5, 2.0))
    diag = wsys.diagnose_property_importance(counts, X, ["noise_a", "noise_b", "driver_z"])
    assert diag["ranked_features"][0]["feature"] == "driver_z"
    assert diag["ranked_features"][0]["r2_single"] > 0.3
