"""Unit tests for narcissus.psf.temporal_coherence."""

from __future__ import annotations

import numpy as np

from narcissus.psf.temporal_coherence import (
    causal_temporal_prior,
    condition_on_metadata,
    split_half_field_temporal_acf,
    split_half_temporal_acf,
)


def _simulate_ou_process(t_hr: np.ndarray, tau_hr: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Ornstein-Uhlenbeck process with unit stationary variance and e-folding time tau_hr."""
    x = np.empty(len(t_hr), dtype=np.float64)
    x[0] = rng.normal()
    for i in range(1, len(t_hr)):
        phi = np.exp(-(t_hr[i] - t_hr[i - 1]) / tau_hr)
        x[i] = phi * x[i - 1] + np.sqrt(max(1.0 - phi**2, 0.0)) * rng.normal()
    return x


def test_split_half_temporal_acf_recovers_ou_decay_under_noise():
    rng = np.random.default_rng(7)
    # 150 nights, 8 exposures/night spaced 30 min apart -> 1200 exposures
    t_list = []
    nights = []
    for n in range(150):
        base = n * 24.0
        for k in range(8):
            t_list.append(base + 0.5 * k)
            nights.append(n)
    t_hr = np.array(t_list)
    mjd = 60000.0 + t_hr / 24.0
    tau = 4.0
    signal = _simulate_ou_process(t_hr, tau, rng)
    # Add heavy independent measurement noise (SNR ~ 1 per half)
    a = signal + rng.normal(0.0, 1.0, len(t_hr))
    b = signal + rng.normal(0.0, 1.0, len(t_hr))

    edges = (0.25, 0.75, 1.5, 3.0, 6.0, 16.0, 36.0)
    res = split_half_temporal_acf(a, b, mjd, lag_edges_hr=edges, night_ids=np.array(nights), n_boot=40, seed=1)

    # Noise-free signal_frac should be ~0.5 (signal var 1, noise var 1)
    assert 0.42 < res.signal_frac < 0.58
    # Compare against analytic exp(-dt / tau) at 0.5h (~0.88), 2h (~0.61), 24h (~0.0025)
    assert abs(res.corr[0] - np.exp(-res.dt_med_hr[0] / tau)) < 0.07
    assert abs(res.corr[2] - np.exp(-res.dt_med_hr[2] / tau)) < 0.10
    assert abs(res.corr[-1]) < 0.10


def test_condition_on_metadata_cross_half_unbiased():
    rng = np.random.default_rng(11)
    n = 1000
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # Signal = 0.8 * x1 - 0.6 * x2 + residual (var 1.0) -> total signal var = 2.0, R^2 = 0.5
    sig = 0.8 * x1 - 0.6 * x2 + rng.normal(size=n)
    a = sig + rng.normal(0.0, 0.7, size=n)
    b = sig + rng.normal(0.0, 0.7, size=n)

    ra, rb, ok, r2 = condition_on_metadata(a, b, np.column_stack([x1, x2]))
    assert ok.all()
    assert 0.42 < r2 < 0.58
    # On pure unrelated noise features, cross-half R^2 should stay near 0 (not inflate!)
    _, _, _, r2_null = condition_on_metadata(a, b, rng.normal(size=(n, 15)))
    assert abs(r2_null) < 0.05


def test_field_acf_and_causal_prior_variance_reduction():
    rng = np.random.default_rng(19)
    n_exp = 300
    n_cells = 30
    t_hr = np.arange(n_exp, dtype=np.float64) * 0.25  # 15-min cadence
    mjd = 60000.0 + t_hr / 24.0
    # Spatially correlated slow mode (tau = 2h) across 30 cells
    mode = _simulate_ou_process(t_hr, tau_hr=2.0, rng=rng)
    pattern = rng.normal(size=(n_cells, 2))
    sig = mode[:, None, None] * pattern[None, :, :]
    fa = sig + rng.normal(0.0, 0.5, size=sig.shape)
    fb = sig + rng.normal(0.0, 0.5, size=sig.shape)
    valid = np.ones((n_exp, n_cells), dtype=bool)

    acf = split_half_field_temporal_acf(
        fa, fb, valid, mjd, lag_edges_hr=(0.1, 0.4, 1.0, 3.0, 10.0), n_boot=30, seed=2
    )
    assert acf.corr[0] > 0.75
    assert acf.corr[0] > acf.corr[2] > acf.corr[3]

    prior_short = causal_temporal_prior(fa, fb, valid, mjd, tau_hr=0.35, max_lag_hr=2.0)
    prior_long = causal_temporal_prior(fa, fb, valid, mjd, tau_hr=4.0, max_lag_hr=12.0)
    assert prior_short.n_eval > 200
    assert prior_short.frac_sig_var_reduced > 0.55
    assert prior_short.frac_tot_var_reduced > 0.40
    assert prior_short.frac_sig_var_reduced > prior_long.frac_sig_var_reduced
