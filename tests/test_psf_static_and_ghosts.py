"""Unit tests for static focal-plane PSF templates and bright-star halo stackers."""

from __future__ import annotations

import numpy as np

from narcissus.psf.bright_star_halo import stack_bright_star_azimuthal
from narcissus.psf.static_template import (
    causal_static_psf_predictions,
    fit_static_psf_template,
    lono_static_psf_predictions,
    predict_static_psf_template,
    split_half_coherent_variance,
)


def test_lono_static_template_recovers_signal_without_leakage():
    rng = np.random.default_rng(123)
    n_ccds = 2
    n_nights = 20
    n_stars = 8000
    ccd = rng.integers(0, n_ccds, size=n_stars)
    night = rng.integers(0, n_nights, size=n_stars)
    x = rng.uniform(32.0, 2080.0, size=n_stars)
    y = rng.uniform(9.0, 4610.0, size=n_stars)

    xn = 2.0 * (x - 32.0) / (2080.0 - 32.0) - 1.0
    yn = 2.0 * (y - 9.0) / (4610.0 - 9.0) - 1.0
    sig1 = np.where(ccd == 0, 0.004 * xn**2 - 0.002 * yn, -0.003 * xn * yn + 0.001)
    sig2 = np.where(ccd == 0, 0.002 * xn + 0.003 * yn**2, 0.002 * (xn**2 - yn**2))
    noise = rng.normal(0.0, 0.001, size=(n_stars, 2))
    Y = np.column_stack([sig1, sig2]) + noise

    pred = lono_static_psf_predictions(
        ccd, night, x, y, Y, n_ccds=n_ccds, poly_deg=2, nx=4, ny=8, use_grid=True
    )
    res_var = np.var(Y - pred, axis=0)
    raw_var = np.var(Y, axis=0)
    # Must remove >95% of true signal variance and land within 10% of the noise floor (1e-6)
    noise_var = np.var(noise, axis=0)
    assert np.all(res_var < 1.10 * noise_var)
    assert np.all((res_var - noise_var) < 0.05 * (raw_var - noise_var))

    # Pure-noise night-specific spike must NOT leak into its own LONO prediction
    Y_noise = rng.normal(0.0, 0.01, size=(n_stars, 2))
    Y_noise[night == 0] += 0.5
    pred_n = lono_static_psf_predictions(
        ccd, night, x, y, Y_noise, n_ccds=n_ccds, poly_deg=2, use_grid=False
    )
    # Night 0 prediction must be near 0 (not biased toward +0.5)
    assert abs(np.mean(pred_n[night == 0])) < 0.02


def test_causal_static_template_and_fit_predict():
    rng = np.random.default_rng(7)
    n_ccds = 1
    n_nights = 40
    n_stars = 12000
    ccd = np.zeros(n_stars, dtype=np.int64)
    night = rng.integers(0, n_nights, size=n_stars)
    night_mjd = 59000.0 + np.arange(n_nights, dtype=np.float64) * 5.0
    x = rng.uniform(32.0, 2080.0, size=n_stars)
    y = rng.uniform(9.0, 4610.0, size=n_stars)
    xn = 2.0 * (x - 32.0) / (2080.0 - 32.0) - 1.0
    Y = (0.005 * xn)[:, None] + rng.normal(0.0, 0.001, size=(n_stars, 1))

    pred_c, ev = causal_static_psf_predictions(
        ccd, night, night_mjd, x, y, Y, n_ccds=n_ccds, nx=4, ny=4, min_prior_nights=10
    )
    assert np.all(ev == (night >= 10))
    assert np.var(Y[ev] - pred_c[ev]) < 0.25 * np.var(Y[ev])

    tmpl = fit_static_psf_template(ccd, x, y, Y, n_ccds=n_ccds, poly_deg=2, nx=4, ny=4)
    pred_f = predict_static_psf_template(tmpl, ccd, x, y)
    assert pred_f.shape == Y.shape
    assert np.var(Y - pred_f) < 0.25 * np.var(Y)

    cell = np.clip(np.floor((x - 32.0) / (2080.0 - 32.0) * 4).astype(int), 0, 3)
    coh_raw = split_half_coherent_variance(cell, (night % 2) == 0, Y, n_cells=4)
    coh_after = split_half_coherent_variance(cell, (night % 2) == 0, Y - pred_f, n_cells=4)
    assert coh_after[0] < 0.05 * coh_raw[0]


def test_bright_star_azimuthal_detects_ring_and_spikes():
    rng = np.random.default_rng(99)
    # 50 stars well-separated on the sky
    s_ra = rng.uniform(10.0, 40.0, size=50)
    s_dec = rng.uniform(35.0, 50.0, size=50)

    # Generate galaxies around each star in [0.5', 10'] with:
    #   (a) tangential shear +0.05 in a ghost ring at r in [4', 6']
    #   (b) +30% density modulation along cos(4*phi) (0/90 deg diffraction spikes) at r in [1', 3']
    g_ra, g_dec, g_e1, g_e2 = [], [], [], []
    for ra0, dec0 in zip(s_ra, s_dec):
        n_g = 400
        r = np.sqrt(rng.uniform(0.5**2, 10.0**2, size=n_g))
        phi = rng.uniform(0.0, 2.0 * np.pi, size=n_g)
        # Rejection-like spike modulation at r in [1', 3']
        keep = np.ones(n_g, dtype=bool)
        in_sp = (r >= 1.0) & (r < 3.0)
        keep[in_sp] = rng.uniform(0.0, 1.0, size=in_sp.sum()) < (0.5 + 0.3 * np.cos(4.0 * phi[in_sp]))
        r, phi = r[keep], phi[keep]

        dx = r * np.cos(phi) / 60.0 / np.cos(np.deg2rad(dec0))
        dy = r * np.sin(phi) / 60.0
        g_ra.append(ra0 + dx)
        g_dec.append(dec0 + dy)

        gt_true = np.where((r >= 4.0) & (r < 6.0), 0.05, 0.0)
        e1 = -gt_true * np.cos(2.0 * phi) + rng.normal(0.0, 0.02, size=len(r))
        e2 = -gt_true * np.sin(2.0 * phi) + rng.normal(0.0, 0.02, size=len(r))
        g_e1.append(e1)
        g_e2.append(e2)

    g_ra = np.concatenate(g_ra)
    g_dec = np.concatenate(g_dec)
    g_e1 = np.concatenate(g_e1)
    g_e2 = np.concatenate(g_e2)
    g_w = np.ones_like(g_ra)

    res = stack_bright_star_azimuthal(
        s_ra, s_dec, g_ra, g_dec, g_e1, g_e2, g_w, rmax_arcmin=10.0, n_rbins=10, n_grid=20, n_jk=10
    )
    # Ghost ring at r in [4', 6'] -> bins 4, 5
    assert np.mean(res.gt_m0[4:6]) > 0.04
    assert abs(np.mean(res.gt_m0[7:9])) < 0.01
    # Diffraction spike cos(4*phi) at r in [1', 3'] -> bins 1, 2
    assert np.mean(res.c4_dens[1:3]) > 0.20
    assert abs(np.mean(res.s4_dens[1:3])) < 0.08
