"""Unit tests for narcissus.frostz_pdf_tomography."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.frostz_pdf_tomography import (
    SR_TO_ARCMIN2,
    correlated_shot_noise_matrix,
    fisher_forecast_and_bias,
    flux_perturbed_alpha_mag,
    gaussian_summary_soft_weights,
    hard_bin_weights,
    inverse_variance_soft_weights,
    knox_3x2pt_covariance,
    normalize_pz,
    pack_3x2pt_vector,
    posterior_calibration_metrics,
    shift_stretch_nz,
    smooth_radial_basis_weights,
    soft_pz_integral_weights,
    weighted_nz_diagnostics,
)


def test_hard_bin_weights_and_diagonal_shot_noise_identity():
    """Hard disjoint bins must yield strictly diagonal N_shot with N_bb = Omega / N_b."""
    rng = np.random.default_rng(42)
    z50 = rng.uniform(0.1, 0.95, size=10_000)
    edges = [0.20, 0.36, 0.52, 0.68, 0.85]
    mask = z50 > 0.15
    w = hard_bin_weights(z50, edges, mask=mask)
    assert w.shape == (10_000, 4)
    # Disjointness: at most one 1 per galaxy
    assert np.all(np.sum(w, axis=1) <= 1.0 + 1e-12)
    assert np.all((w == 0.0) | (w == 1.0))

    omega_sr = 1.5
    sn = correlated_shot_noise_matrix(w, omega_sr)
    counts = np.sum(w, axis=0)
    np.testing.assert_allclose(np.diag(sn.n_shot_sr), omega_sr / counts, rtol=1e-12)
    # Off-diagonals must be identically zero
    off = sn.n_shot_sr - np.diag(np.diag(sn.n_shot_sr))
    np.testing.assert_allclose(off, 0.0, atol=1e-15)
    assert sn.max_offdiag_corr == 0.0
    np.testing.assert_allclose(sn.n_eff_sr, counts / omega_sr, rtol=1e-12)
    np.testing.assert_allclose(sn.n_eff_arcmin2, (counts / omega_sr) / SR_TO_ARCMIN2, rtol=1e-12)


def test_correlated_shot_noise_exact_analytic_two_bin():
    """Verify exact N_{bb'}^{shot} = (sum w_b w_{b'}) / (sum w_b sum w_{b'}) * Omega on analytic case."""
    # 2 galaxies: gal 0 has (1, 0), gal 1 has (0.5, 0.5), gal 2 has (0, 1)
    w = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float64)
    omega = 2.0
    sn = correlated_shot_noise_matrix(w, omega)
    # sum_w = [1.5, 1.5], gram = [[1.25, 0.25], [0.25, 1.25]]
    expected_n = np.array([[1.25, 0.25], [0.25, 1.25]]) / (1.5 * 1.5) * omega
    np.testing.assert_allclose(sn.n_shot_sr, expected_n, rtol=1e-14)
    np.testing.assert_allclose(sn.corr_matrix, np.array([[1.0, 0.2], [0.2, 1.0]]), rtol=1e-14)
    assert sn.max_offdiag_corr == pytest.approx(0.2, rel=1e-14)
    # PSD check
    eigvals = np.linalg.eigvalsh(sn.n_shot_sr)
    assert np.all(eigvals > 0.0)


def test_soft_pz_converges_to_hard_limit_and_matches_gaussian():
    """Narrow Gaussians must converge to hard binning; broad Gaussians must match erf formula."""
    z_grid = np.linspace(0.0, 1.2, 1201)
    edges = [0.20, 0.40, 0.60, 0.80]
    zc = np.array([0.25, 0.45, 0.65, 0.39, 0.61])

    # 1. Narrow limit -> hard binning parity
    sig_narrow = np.full_like(zc, 0.002)
    pz_narrow = np.exp(-0.5 * ((z_grid[None, :] - zc[:, None]) / sig_narrow[:, None]) ** 2)
    w_soft_narrow = soft_pz_integral_weights(pz_narrow, z_grid, edges)
    w_hard = hard_bin_weights(zc, edges)
    np.testing.assert_allclose(w_soft_narrow, w_hard, atol=1e-4)

    # 2. Broad Gaussian -> exact match to gaussian_summary_soft_weights
    sig_broad = np.array([0.04, 0.06, 0.08, 0.05, 0.07])
    pz_broad = np.exp(-0.5 * ((z_grid[None, :] - zc[:, None]) / sig_broad[:, None]) ** 2)
    w_soft_broad = soft_pz_integral_weights(pz_broad, z_grid, edges)
    w_gauss = gaussian_summary_soft_weights(zc, sig_broad, edges)
    np.testing.assert_allclose(w_soft_broad, w_gauss, atol=2e-4)

    # Partition check: sum over bins <= 1 and equals integral over [0.20, 0.80]
    w_total = soft_pz_integral_weights(pz_broad, z_grid, [0.20, 0.80])[:, 0]
    np.testing.assert_allclose(np.sum(w_soft_broad, axis=1), w_total, atol=1e-12)


def test_inverse_variance_weights_gamma_zero_and_monotonicity():
    """gamma=0 recovers base weights; gamma>0 upweights sharper galaxies."""
    base = np.array([[0.8, 0.2], [0.8, 0.2]])
    sig = np.array([0.01, 0.08])
    z_ref = np.array([0.5, 0.5])
    w0 = inverse_variance_soft_weights(base, sig, sigma_0=0.02, gamma=0.0, z_ref=z_ref)
    np.testing.assert_allclose(w0, base)

    w1 = inverse_variance_soft_weights(base, sig, sigma_0=0.02, gamma=1.0, z_ref=z_ref)
    # Galaxy 0 (sharper) must receive strictly larger weight than galaxy 1
    assert w1[0, 0] > w1[1, 0]
    assert np.isclose(w1[0, 0] / w1[0, 1], base[0, 0] / base[0, 1])


def test_bspline_and_kl_radial_basis_weights():
    """B-spline modes form a non-negative partition of unity on [z_min, z_max]; KL runs cleanly."""
    z_grid = np.linspace(0.0, 1.2, 241)
    rng = np.random.default_rng(7)
    zc = rng.uniform(0.25, 0.80, size=200)
    sig = rng.uniform(0.02, 0.06, size=200)
    pz = np.exp(-0.5 * ((z_grid[None, :] - zc[:, None]) / sig[:, None]) ** 2)

    w_bs, phi_bs = smooth_radial_basis_weights(pz, z_grid, 0.20, 0.85, 4, basis="bspline")
    assert w_bs.shape == (200, 4)
    assert np.all(w_bs >= 0.0)
    in_r = (z_grid >= 0.20) & (z_grid <= 0.85)
    np.testing.assert_allclose(np.sum(phi_bs[:, in_r], axis=0), 1.0, atol=1e-12)

    w_kl, phi_kl = smooth_radial_basis_weights(pz, z_grid, 0.20, 0.85, 4, basis="kl")
    assert w_kl.shape == (200, 4)
    assert phi_kl.shape == (4, len(z_grid))


def test_posterior_calibration_well_calibrated_gaussian():
    """Draws from true Gaussian posteriors must yield PIT mean~0.5, std~1/sqrt(12), cov68~0.683."""
    rng = np.random.default_rng(123)
    z_grid = np.linspace(0.0, 1.5, 301)
    n_gal = 4000
    mu = rng.uniform(0.3, 0.9, size=n_gal)
    sig = np.full(n_gal, 0.05)
    z_true = mu + rng.normal(0.0, sig)
    pz = np.exp(-0.5 * ((z_grid[None, :] - mu[:, None]) / sig[:, None]) ** 2)

    cal = posterior_calibration_metrics(pz, z_grid, z_true)
    assert abs(cal["pit_mean"] - 0.5) < 0.015
    assert abs(cal["pit_std"] - 1.0 / np.sqrt(12.0)) < 0.015
    assert abs(cal["cov68"] - 0.6827) < 0.02
    assert cal["pit_ks"] < 0.03
    # Analytic CRPS of N(0, sigma^2) is sigma / sqrt(pi) ~ 0.02821
    assert abs(cal["crps_mean"] - 0.05 / np.sqrt(np.pi)) < 0.002


def test_flux_perturbed_alpha_mag_power_law():
    """Power-law cumulative count W(kappa) = W0 * (1 + 2*kappa)^alpha recovers alpha_mag = alpha."""
    alpha_true = np.array([1.2, 2.5, 3.1])
    dk = 0.005
    w0 = np.array([[100.0, 200.0, 300.0]])
    wp = w0 * (1.0 + 2.0 * dk) ** alpha_true[None, :]
    wm = w0 * (1.0 - 2.0 * dk) ** alpha_true[None, :]
    am = flux_perturbed_alpha_mag(w0, wp, wm, dk)
    np.testing.assert_allclose(am, alpha_true, rtol=1e-4)


def test_knox_3x2pt_covariance_and_fisher_bias():
    """Knox 3x2pt covariance must be symmetric PSD and reflect off-diagonal shot noise cleanly."""
    n_l, n_s, n_ell = 2, 2, 5
    ell = np.array([50.0, 100.0, 200.0, 400.0, 800.0])
    dell = np.array([30.0, 50.0, 100.0, 200.0, 400.0])

    # Build positive-definite synthetic spectra
    cl_gg = np.zeros((n_l, n_l, n_ell))
    cl_gg[0, 0] = 1e-4
    cl_gg[1, 1] = 1e-4
    cl_gg[0, 1] = cl_gg[1, 0] = 2e-5
    cl_gk = np.full((n_l, n_s, n_ell), 1e-6)
    cl_kk = np.zeros((n_s, n_s, n_ell))
    cl_kk[0, 0] = cl_kk[1, 1] = 1e-7
    cl_kk[0, 1] = cl_kk[1, 0] = 5e-8

    n_shot_gg = np.array([[5e-5, 2e-5], [2e-5, 5e-5]])
    n_shot_kk = np.array([1e-7, 1e-7])

    cov_full, pairs = knox_3x2pt_covariance(
        cl_gg, cl_gk, cl_kk, n_shot_gg, n_shot_kk, ell, dell, f_sky=0.1, include_offdiag_shot=True
    )
    cov_diag, _ = knox_3x2pt_covariance(
        cl_gg, cl_gk, cl_kk, n_shot_gg, n_shot_kk, ell, dell, f_sky=0.1, include_offdiag_shot=False
    )
    vec = pack_3x2pt_vector(cl_gg, cl_gk, cl_kk, pairs)
    assert cov_full.shape == (len(vec), len(vec))
    np.testing.assert_allclose(cov_full, cov_full.T, atol=1e-20)
    assert np.all(np.linalg.eigvalsh(cov_full) > 0.0)
    assert np.all(np.linalg.eigvalsh(cov_diag) > 0.0)
    # Off-diagonal shot noise strictly increases cross-bin variance of C_ell^{g0 g1}
    # Pair index 1 is ("gg", 0, 1)
    assert pairs[1] == ("gg", 0, 1)
    s1 = 1 * n_ell
    assert np.all(np.diag(cov_full)[s1 : s1 + n_ell] > np.diag(cov_diag)[s1 : s1 + n_ell])

    # Fisher + bias recovery
    J = np.column_stack([vec, np.linspace(1.0, 2.0, len(vec)) * vec])
    true_shift = np.array([0.05, -0.02])
    dmu = J @ true_shift
    res = fisher_forecast_and_bias(J, cov_full, delta_data=dmu)
    np.testing.assert_allclose(res["bias"], true_shift, rtol=1e-10)
    assert res["fom"] > 0.0


def test_shift_stretch_nz_and_weighted_nz_diagnostics():
    """shift_stretch_nz shifts mean by dz and scales std by stretch; diagnostics recover moments."""
    z = np.linspace(0.0, 1.5, 301)
    nz = np.exp(-0.5 * ((z - 0.5) / 0.08) ** 2)
    nz_s = shift_stretch_nz(z, nz, dz=0.03, stretch=1.25)
    assert np.trapezoid(nz_s, z) == pytest.approx(1.0, rel=1e-6)
    mu_s = float(np.trapezoid(z * nz_s, z))
    sd_s = float(np.sqrt(np.trapezoid((z - mu_s) ** 2 * nz_s, z)))
    assert mu_s == pytest.approx(0.53, abs=1e-3)
    assert sd_s == pytest.approx(0.10, abs=2e-3)

    rng = np.random.default_rng(99)
    zt = np.clip(rng.normal(0.5, 0.05, size=2000), 0.05, 1.4)
    w = np.ones((2000, 1))
    diag = weighted_nz_diagnostics(w, zt, np.linspace(0.02, 1.48, 147), bin_edges=[0.4, 0.6], n_bootstrap=50)
    assert abs(diag["z_mean"][0] - 0.5) < 0.01
    assert abs(diag["z_std"][0] - 0.05) < 0.005
    assert diag["sigma_dz_boot"][0] > 0.0
