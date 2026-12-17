"""Unit tests for static-template-residual MegaCam PSF interpolation (River 1 Wave 5)."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf import (
    ccd_edge_fraction,
    compute_rowe_stats_and_bmodes,
    eval_static_optical_template,
    fit_ccd_poly_psf,
    fit_static_optical_template,
    fit_static_template_residual_psf,
    poly2d_design_matrix,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
)


def _synthetic_megacam_dataset(
    n_exp: int = 30,
    n_ccds: int = 4,
    n_stars_per_ccd: int = 60,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    exp_list, ccd_list, x_list, y_list = [], [], [], []
    T_list, e1_list, e2_list = [], [], []
    for ie in range(n_exp):
        T_exp = 0.16 + 0.04 * rng.standard_normal()
        e1_exp = 0.025 * rng.standard_normal()
        e2_exp = 0.025 * rng.standard_normal()
        grad_x = 0.004 * rng.standard_normal()
        grad_y = 0.004 * rng.standard_normal()
        for c in range(n_ccds):
            x = rng.uniform(1.0, 2048.0, size=n_stars_per_ccd)
            y = rng.uniform(1.0, 4612.0, size=n_stars_per_ccd)
            u = 2.0 * (x - 1.0) / 2048.0 - 1.0
            v = 2.0 * (y - 1.0) / 4612.0 - 1.0
            # Sharp non-polynomial static optical edge/corner pattern per CCD
            dT_opt = 0.015 * (u**4 + v**4) + 0.008 * np.sin(np.pi * u + c)
            de1_opt = 0.020 * (u**3 - 0.5 * v**2) + 0.012 * np.cos(np.pi * v + c)
            de2_opt = 0.018 * (u * v**2) - 0.010 * np.sin(np.pi * u - c)

            T = T_exp + dT_opt + 0.003 * u + 0.0015 * rng.standard_normal(n_stars_per_ccd)
            e1 = e1_exp + de1_opt + grad_x * u + grad_y * v + 0.003 * rng.standard_normal(n_stars_per_ccd)
            e2 = e2_exp + de2_opt - grad_y * u + grad_x * v + 0.003 * rng.standard_normal(n_stars_per_ccd)

            exp_list.append(np.full(n_stars_per_ccd, ie, dtype=np.int64))
            ccd_list.append(np.full(n_stars_per_ccd, c, dtype=np.int64))
            x_list.append(x)
            y_list.append(y)
            T_list.append(T)
            e1_list.append(e1)
            e2_list.append(e2)
    return (
        np.concatenate(exp_list),
        np.concatenate(ccd_list),
        np.concatenate(x_list),
        np.concatenate(y_list),
        np.concatenate(T_list),
        np.concatenate(e1_list),
        np.concatenate(e2_list),
    )


def test_poly2d_design_matrix_and_exact_recovery():
    rng = np.random.default_rng(7)
    x = rng.uniform(1.0, 2048.0, size=50)
    y = rng.uniform(1.0, 4612.0, size=50)
    assert poly2d_design_matrix(x, y, 0).shape == (50, 1)
    assert poly2d_design_matrix(x, y, 1).shape == (50, 3)
    assert poly2d_design_matrix(x, y, 2).shape == (50, 6)
    assert poly2d_design_matrix(x, y, 3).shape == (50, 10)

    u = 2.0 * (x - 1.0) / 2048.0 - 1.0
    v = 2.0 * (y - 1.0) / 4612.0 - 1.0
    vals = np.column_stack([0.2 + 0.03 * u - 0.02 * v + 0.01 * u * v, -0.01 + 0.02 * u**2])
    fit = fit_ccd_poly_psf(x, y, vals, degree=2, ridge=0.0)
    pred = predict_ccd_poly_psf(fit, x, y)
    np.testing.assert_allclose(pred, vals, atol=1e-12)


def test_poly_steps_down_gracefully_on_ultra_sparse_ccd():
    rng = np.random.default_rng(11)
    x = rng.uniform(1.0, 2048.0, size=4)
    y = rng.uniform(1.0, 4612.0, size=4)
    vals = np.column_stack([np.full(4, 0.2), np.zeros(4), np.zeros(4)])
    fit = fit_ccd_poly_psf(x, y, vals, degree=3, ridge=0.0)
    assert fit.degree == 1
    pred = predict_ccd_poly_psf(fit, x, y)
    assert np.all(np.isfinite(pred))


def test_static_template_residual_crushes_sparse_star_errors():
    exp, ccd, x, y, T, e1, e2 = _synthetic_megacam_dataset(n_exp=40, n_ccds=2, n_stars_per_ccd=60, seed=123)
    # Train static template on first 30 exposures, test on last 10 exposures with only 12 training stars/CCD
    m_tpl = exp < 30
    tpl = fit_static_optical_template(
        exp[m_tpl], ccd[m_tpl], x[m_tpl], y[m_tpl], T[m_tpl], e1[m_tpl], e2[m_tpl],
        n_ccds=2, nx=8, ny=16, shrink_n0=10.0, t_mode="additive",
    )
    assert tpl.grid.shape == (2, 16, 8, 3)

    # Check bilinear evaluation smoothness and finiteness
    ev = eval_static_optical_template(tpl, 0, np.array([1.0, 1024.0, 2048.0]), np.array([1.0, 2306.0, 4612.0]))
    assert ev.shape == (3, 3) and np.all(np.isfinite(ev))

    err_poly3, err_str_poly1, err_str_rbf = [], [], []
    for ie in range(30, 40):
        for c in range(2):
            m = (exp == ie) & (ccd == c)
            idx = np.flatnonzero(m)
            tr, te = idx[:12], idx[12:]  # Sparse 12 training stars, 48 held-out test stars

            p3 = fit_ccd_poly_psf(x[tr], y[tr], np.column_stack([T[tr], e1[tr], e2[tr]]), degree=3)
            pr3 = predict_ccd_poly_psf(p3, x[te], y[te])
            err_poly3.append(np.hypot(e1[te] - pr3[:, 1], e2[te] - pr3[:, 2]))

            sp1 = fit_static_template_residual_psf(
                c, x[tr], y[tr], T[tr], e1[tr], e2[tr], tpl, method="poly", degree=1, ridge=0.05
            )
            _, pe1, pe2 = predict_static_template_residual_psf(sp1, tpl, x[te], y[te])
            err_str_poly1.append(np.hypot(e1[te] - pe1, e2[te] - pe2))

            srbf = fit_static_template_residual_psf(
                c, x[tr], y[tr], T[tr], e1[tr], e2[tr], tpl, method="rbf", rbf_length_scale_px=1200.0, rbf_noise_var=0.05
            )
            _, re1, re2 = predict_static_template_residual_psf(srbf, tpl, x[te], y[te])
            err_str_rbf.append(np.hypot(e1[te] - re1, e2[te] - re2))

    rms_p3 = float(np.sqrt(np.mean(np.concatenate(err_poly3) ** 2)))
    rms_sp1 = float(np.sqrt(np.mean(np.concatenate(err_str_poly1) ** 2)))
    rms_srbf = float(np.sqrt(np.mean(np.concatenate(err_str_rbf) ** 2)))
    # Static-template-residual must beat degree-3 PSFEx polynomial by a huge margin on 12 stars/CCD
    assert rms_sp1 < 0.4 * rms_p3
    assert rms_srbf < 0.4 * rms_p3


def test_ccd_edge_fraction_and_rowe_stats_smoke():
    ef = ccd_edge_fraction(np.array([1.0, 1025.0, 2048.0]), np.array([2306.0, 2306.0, 1.0]))
    assert ef[0] == pytest.approx(0.0, abs=1e-3)
    assert ef[1] == pytest.approx(0.5, abs=1e-3)
    assert ef[2] == pytest.approx(0.0, abs=1e-3)

    rng = np.random.default_rng(99)
    n = 1500
    ra = rng.uniform(0.0, 1.0, size=n)
    dec = rng.uniform(0.0, 1.0, size=n)
    res = compute_rowe_stats_and_bmodes(
        ra, dec,
        0.03 * rng.standard_normal(n), 0.03 * rng.standard_normal(n),
        0.005 * rng.standard_normal(n), 0.005 * rng.standard_normal(n),
        0.01 * rng.standard_normal(n),
        theta_min_arcmin=1.0, theta_max_arcmin=30.0, nbins=6,
        r_ap_arcmin=np.array([2.0, 4.0, 8.0]), num_threads=2,
    )
    assert len(res["rho1_xip"]) == 6
    assert len(res["de_mx2"]) == 3
    assert np.all(np.isfinite(res["rho1_xip"]))
    assert np.all(np.isfinite(res["de_mx2"]))
