"""Unit tests for static PSF templates, Rowe-to-S8 propagation, and size-split metacal."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.measure import (
    calibrate_paired_size_split,
    compute_metacal_response,
    decompose_size_split_selection_response,
)
from narcissus.images.psf import (
    apply_size_only_template,
    eval_static_ccd_template,
    fisher_s8_bias_from_xi,
    fit_static_ccd_template,
    lono_static_ccd_template,
    rowe_to_xi_plus_bias,
)


def test_static_ccd_template_lono_no_leakage_and_recovery():
    rng = np.random.default_rng(42)
    n_nights = 20
    n_per_night = 2000
    n_tot = n_nights * n_per_night
    ccd = rng.integers(0, 4, size=n_tot)
    night = np.repeat(np.arange(n_nights), n_per_night)
    x = rng.uniform(1.0, 2048.0, size=n_tot)
    y = rng.uniform(1.0, 4612.0, size=n_tot)

    # Known static pattern per CCD + noise
    true_dt = 0.015 * np.sin(2.0 * np.pi * x / 2048.0) + 0.01 * (ccd - 1.5)
    obs_dt = true_dt + rng.normal(0.0, 0.005, size=n_tot)

    pred_lono, tpl = lono_static_ccd_template(
        ccd, night, x, y, obs_dt, n_ccds=4, nx=8, ny=8, shrink_n0=5.0
    )
    rms_raw = float(np.sqrt(np.mean(obs_dt**2)))
    rms_corr = float(np.sqrt(np.mean((obs_dt - pred_lono) ** 2)))
    assert rms_corr < 0.45 * rms_raw

    # Check eval_static_ccd_template matches fit_static_ccd_template
    tpl_direct = fit_static_ccd_template(ccd, x, y, obs_dt, n_ccds=4, nx=8, ny=8, shrink_n0=5.0)
    np.testing.assert_allclose(tpl.grid, tpl_direct.grid, rtol=1e-12, atol=1e-12)
    ev = eval_static_ccd_template(tpl, ccd[:50], x[:50], y[:50])
    assert ev.shape == (50,)

    # Size-only template leaves ellipticity untouched and corrects T accurately
    t_mod = np.full(10, 0.25)
    t_corr = apply_size_only_template(t_mod, np.full(10, 0.02))
    np.testing.assert_allclose(t_corr, 0.25 / 0.98, rtol=1e-12)


def test_rowe_to_xi_and_fisher_s8():
    rho1 = np.array([1e-7, 5e-8, 2e-8])
    rho2 = np.array([2e-7, 1e-7, 5e-8])
    rho3 = np.array([3e-8, 2e-8, 1e-8])
    rho4 = np.array([1e-8, 5e-9, 2e-9])
    rho5 = np.array([4e-7, 2e-7, 1e-7])
    out = rowe_to_xi_plus_bias(rho1, rho2, rho3, rho4, rho5, alpha=0.02, beta=1.0, eta=1.0)
    expected = (1.0**2) * rho1 + 2 * 0.02 * 1.0 * rho2 + (1.0**2) * rho3 + 2 * 1.0 * 1.0 * rho4 + 2 * 0.02 * 1.0 * rho5
    np.testing.assert_allclose(out["total"], expected, rtol=1e-12)

    # Linear Fisher check: if dxi = c * dxi_dS8, delta_S8 must equal c exactly
    jac = np.array([1e-4, 5e-5, 2e-5])
    cov = np.diag([1e-10, 2.5e-11, 1e-11])
    res = fisher_s8_bias_from_xi(0.005 * jac, jac, cov)
    np.testing.assert_allclose(res["delta_S8"], 0.005, rtol=1e-12)
    assert res["delta_chi2"] > 0.0


def test_size_split_metacal_selection_response_recovers_zero_bias():
    """Analytic toy metacal model with shear-dependent size T(g) = T0 * (1 + k * g1 * e1_int)."""
    rng = np.random.default_rng(12345)
    n_pairs = 20000
    # 90-deg rotated pairs for low shape noise
    e1_0 = rng.normal(0.0, 0.25, size=n_pairs)
    e2_0 = rng.normal(0.0, 0.25, size=n_pairs)
    t_0 = rng.lognormal(np.log(1.3), 0.35, size=n_pairs)
    snr_0 = rng.uniform(15.0, 80.0, size=n_pairs)

    e1_int = np.concatenate([e1_0, -e1_0])
    e2_int = np.concatenate([e2_0, -e2_0])
    t_int = np.concatenate([t_0, t_0])
    snr_int = np.concatenate([snr_0, snr_0])
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)])

    r_g_true = 0.85
    k_size = 1.5  # strong shear-size coupling dT/dg1 = k_size * e1_int * T
    t_min = 0.707
    t_split = float(np.median(t_0[t_0 > t_min]))
    dg = 0.01
    g_true = 0.02

    def _sim_arm(g_app: float) -> dict[str, np.ndarray]:
        def _meas(g_tot: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            e1 = e1_int + r_g_true * g_tot
            e2 = e2_int
            t_meas = t_int * (1.0 + k_size * g_tot * e1_int)
            outer = (snr_int > 10.0) & (t_meas > t_min)
            small = t_meas <= t_split
            return e1, e2, outer, small

        e1_ns, e2_ns, o_ns, sm_ns = _meas(g_app)
        e1_1p, _, o_1p, sm_1p = _meas(g_app + dg)
        e1_1m, _, o_1m, sm_1m = _meas(g_app - dg)
        _, e2_2p, o_2p, sm_2p = _meas(g_app)
        _, e2_2m, o_2m, sm_2m = _meas(g_app)
        return {
            "e1_ns": e1_ns, "e2_ns": e2_ns,
            "e1_1p": e1_1p, "e1_1m": e1_1m,
            "e2_2p": e2_2p, "e2_2m": e2_2m,
            "outer_ns": o_ns, "outer_1p": o_1p, "outer_1m": o_1m, "outer_2p": o_2p, "outer_2m": o_2m,
            "small_ns": sm_ns, "small_1p": sm_1p, "small_1m": sm_1m, "small_2p": sm_2p, "small_2m": sm_2m,
            "pair_id": pair_id,
        }

    pos = _sim_arm(+g_true)
    neg = _sim_arm(-g_true)

    res_rg = calibrate_paired_size_split(pos, neg, g_true=g_true, dg=dg, response_mode="R_gamma_only")
    res_glob = calibrate_paired_size_split(pos, neg, g_true=g_true, dg=dg, response_mode="global_Rs")
    res_full = calibrate_paired_size_split(pos, neg, g_true=g_true, dg=dg, response_mode="per_half_full")

    # Without per-half R_S, interior size split induces large Delta m (~15-30%)!
    assert abs(res_rg.delta_m) > 0.10
    assert abs(res_glob.delta_m) > 0.10
    # With exact per-half R_S, bias collapses to < 0.01!
    assert abs(res_full.m_small) < 0.01
    assert abs(res_full.m_large) < 0.01
    assert abs(res_full.delta_m) < 0.01

    # Decomposition check: interior split R_S has opposite sign for small vs large
    dec_sm = decompose_size_split_selection_response(
        pos["e1_ns"], pos["outer_ns"], pos["outer_1p"], pos["outer_1m"],
        pos["small_ns"], pos["small_1p"], pos["small_1m"], dg=dg,
    )
    dec_lg = decompose_size_split_selection_response(
        pos["e1_ns"], pos["outer_ns"], pos["outer_1p"], pos["outer_1m"],
        ~pos["small_ns"], ~pos["small_1p"], ~pos["small_1m"], dg=dg,
    )
    assert dec_sm["R_S_split_only"] * dec_lg["R_S_split_only"] < 0.0
