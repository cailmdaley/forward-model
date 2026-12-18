"""Unit tests for narcissus.observe.edge_on_tail_forensics (Curiosity Delta Burst 27)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.observe.edge_on_tail_forensics import (
    compute_paired_crn_tail_metrics,
    compute_unions_fisher_s8_fom_and_bias,
    dr1_sersic_to_ellipticity_and_size,
    evaluate_clipping_and_weight_sweep,
    shape_noise_kurtosis_covariance_impact,
    summarize_dr1_ellipticity_tail,
    weighted_quantiles,
    weighted_shape_noise_and_kurtosis,
)


def test_dr1_sersic_conversion_and_filtering() -> None:
    r_maj = np.array([0.5, 0.8, 0.01, 0.4, np.nan])
    q = np.array([0.25, 1.0, 0.5, 0.01, 0.6])
    n_ser = np.array([1.0, 4.0, 1.0, 1.0, 2.0])

    out = dr1_sersic_to_ellipticity_and_size(r_maj, q, n_ser)
    assert out["valid"].tolist() == [True, True, False, False, False]
    assert math.isclose(float(out["e_abs"][0]), 0.6, rel_tol=1e-12)
    assert math.isclose(float(out["hlr_circ_arcsec"][0]), 0.25, rel_tol=1e-12)
    assert math.isclose(float(out["e_abs"][1]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(out["hlr_circ_arcsec"][1]), 0.8, rel_tol=1e-12)


def test_summarize_dr1_rayleigh_zero_kurtosis_and_edge_on_tail() -> None:
    rng = np.random.default_rng(20261218)
    n = 120_000
    # 2D Gaussian -> Rayleigh |e| has exact intrinsic excess kurtosis = 0
    sigma = 0.26
    e1 = rng.normal(0.0, sigma, size=n)
    e2 = rng.normal(0.0, sigma, size=n)
    e_abs = np.hypot(e1, e2)
    sersic_n = np.where(e_abs > 0.7, 1.0, 2.5)
    hlr = np.full(n, 0.35, dtype=np.float64)

    summary = summarize_dr1_ellipticity_tail(e_abs, sersic_n, hlr)
    assert summary["n"] == n
    assert abs(summary["sigma_e_intrinsic"] - sigma) < 0.003
    assert abs(summary["kurtosis_excess_intrinsic"]) < 0.04
    assert summary["f_edge_on_disk"] == pytest.approx(summary["f_e_gt_0p7"], abs=1e-12)
    assert summary["f_high_e_bulge"] == pytest.approx(0.0, abs=1e-12)


def test_summarize_dr1_mer_mismatch_irregular_proxy() -> None:
    e_abs = np.array([0.1, 0.2, 0.75, 0.85, 0.30])
    sersic_n = np.array([3.5, 3.0, 1.0, 0.6, 1.2])
    hlr = np.array([0.4, 0.5, 0.6, 0.7, 0.45])
    # m_ellipticity = 1 - q; exact shear-type match is m_e = 2e / (1 + e)
    mer_e = 2.0 * e_abs / (1.0 + e_abs)
    # Perturb index 3 (irregular proxy) so |e_mer_g - e_abs| > 0.15
    mer_e[3] = 0.20

    summary = summarize_dr1_ellipticity_tail(e_abs, sersic_n, hlr, mer_ellipticity=mer_e)
    assert summary["f_edge_on_disk"] == pytest.approx(0.4, abs=1e-12)
    assert summary["f_round_bulge"] == pytest.approx(0.4, abs=1e-12)
    assert summary["f_irregular_mer_mismatch"] == pytest.approx(0.2, abs=1e-12)
    assert summary["f_low_n_irregular"] == pytest.approx(0.2, abs=1e-12)


def test_weighted_shape_noise_and_kurtosis_gaussian_vs_heavy_tail() -> None:
    rng = np.random.default_rng(42)
    n = 80_000
    e1_g = rng.normal(0.0, 0.28, size=n)
    e2_g = rng.normal(0.0, 0.28, size=n)
    w = np.ones(n, dtype=np.float64)
    sn_g = weighted_shape_noise_and_kurtosis(e1_g, e2_g, w, r_total=0.8)
    assert abs(sn_g["sigma_e"] - 0.28) < 0.004
    assert abs(sn_g["sigma_g_eff"] - 0.35) < 0.005
    assert abs(sn_g["kurtosis_mean"]) < 0.05
    assert sn_g["kish_efficiency"] == pytest.approx(1.0, abs=1e-12)

    # Heavy-tailed Student-t (df=5) has theoretical excess kurtosis = 6/(5-4) = 6.0
    e1_t = rng.standard_t(df=5, size=n) * 0.2
    e2_t = rng.standard_t(df=5, size=n) * 0.2
    sn_t = weighted_shape_noise_and_kurtosis(e1_t, e2_t, w, r_total=1.0)
    assert sn_t["kurtosis_mean"] > 3.5


def test_clipping_bias_naive_vs_rsel_corrected_exact_closure() -> None:
    """Verify that hard |e_obs| < e_max clipping injects a negative naive m-bias
    that exact sheared-arm R_sel cancels cleanly on 90-deg CRN pairs.
    """
    rng = np.random.default_rng(777)
    n_pairs = 25_000
    phi = rng.uniform(0.0, np.pi, size=n_pairs)
    # Include a substantial edge-on tail extending past 0.8
    e_mag = np.clip(rng.beta(2.0, 2.5, size=n_pairs) * 0.98, 0.01, 0.96)
    e1_a = e_mag * np.cos(2.0 * phi)
    e2_a = e_mag * np.sin(2.0 * phi)
    # 90-deg rotated partner has exact opposite (e1, e2)
    e1_ns = np.empty(2 * n_pairs, dtype=np.float64)
    e2_ns = np.empty(2 * n_pairs, dtype=np.float64)
    e1_ns[0::2], e1_ns[1::2] = e1_a, -e1_a
    e2_ns[0::2], e2_ns[1::2] = e2_a, -e2_a

    g_step = 0.02
    r_true = 0.85
    e1_1p = e1_ns + r_true * g_step
    e1_1m = e1_ns - r_true * g_step
    e2_1p = e2_ns.copy()
    e2_1m = e2_ns.copy()
    r_shear = np.full(2 * n_pairs, r_true, dtype=np.float64)
    sel = np.ones(2 * n_pairs, dtype=bool)
    w = np.ones(2 * n_pairs, dtype=np.float64)

    sweep = evaluate_clipping_and_weight_sweep(
        e1_ns=e1_ns,
        e2_ns=e2_ns,
        e1_1p=e1_1p,
        e2_1p=e2_1p,
        e1_1m=e1_1m,
        e2_1m=e2_1m,
        r_shear_ns=r_shear,
        sel_ns=sel,
        sel_1p=sel,
        sel_1m=sel,
        w_ns=w,
        w_1p=w,
        w_1m=w,
        e_max_grid=(0.8, 0.9, float("inf")),
        w_cap_quantiles=(0.95, 1.0),
        g_step=g_step,
    )
    inf_m = sweep["e_max_sweep"]["inf"]
    clip_08 = sweep["e_max_sweep"]["0.8"]

    assert abs(inf_m["m"]) < 1e-6
    assert abs(inf_m["R_sel"]) < 1e-6
    # Clipping at |e| < 0.8 creates a strongly negative R_sel and naive m_no_rsel
    assert clip_08["R_sel"] < -0.05
    assert clip_08["m_no_rsel"] < -0.05
    # Exact R_sel restores |m| near zero
    assert abs(clip_08["m"]) < 0.01


def test_fisher_bias_and_kurtosis_covariance_impact() -> None:
    neff = np.array([1.2, 1.4, 1.5, 1.7])
    sige = np.array([0.26, 0.27, 0.28, 0.30])
    rtot = np.array([0.82, 0.80, 0.78, 0.75])

    base = compute_unions_fisher_s8_fom_and_bias(neff, sige, rtot)
    assert base["sigma_s8"] > 0.0
    assert base["fom_s8_om"] > 0.0
    assert base["delta_s8"] == 0.0

    # A +1% multiplicative bias across all bins should push Delta S_8 positive
    biased = compute_unions_fisher_s8_fom_and_bias(
        neff, sige, rtot, delta_m=np.array([0.01, 0.01, 0.01, 0.01])
    )
    assert biased["delta_s8"] > 0.0
    assert biased["delta_s8_over_sigma"] > 0.0

    cov_imp = shape_noise_kurtosis_covariance_impact(kurtosis_mean=1.5, n_eff_arcmin2=6.0)
    assert cov_imp["cl_trispectrum_var_frac"] < 1e-7
    assert cov_imp["map_pixel_excess_kurtosis"] == pytest.approx(1.5 / 6.0, rel=1e-12)


def test_weighted_quantiles_basic() -> None:
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    q = weighted_quantiles(vals, w, (0.5,))
    assert math.isclose(float(q[0]), 2.5, rel_tol=1e-12)
