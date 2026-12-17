"""Unit tests for `narcissus.galaxies.lagrangian_closure`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import spectra, theory
from narcissus.galaxies import lagrangian_closure as lc


def _fiducial_cosmo() -> theory.Cosmology:
    return theory.Cosmology(
        omega_m=0.3153,
        omega_b=0.0493,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.8111,
        A_s=None,
        w0=-1.0,
        m_nu=0.06,
    )


def _toy_nz() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.linspace(0.0, 1.5, 151)
    means_l = [0.30, 0.55, 0.85]
    nz_l = np.stack([np.exp(-0.5 * ((z - m) / 0.08) ** 2) for m in means_l], axis=1)
    nz_l /= np.trapezoid(nz_l, z, axis=0)
    means_s = [0.45, 0.90]
    nz_s = np.stack([np.exp(-0.5 * ((z - m) / 0.15) ** 2) for m in means_s], axis=1)
    nz_s /= np.trapezoid(nz_s, z, axis=0)
    return z, nz_l, z, nz_s


def test_lagrangian_to_eulerian_coevolution_identities():
    b1_L = np.array([0.45, 0.53, 0.64, 0.74, 0.84])
    b2_L = np.array([-0.2, 0.0, 0.2, 0.4, 0.6])
    bs_L = np.zeros(5)
    bn_L = np.array([-0.3, -0.4, -0.5, -0.6, -0.7])
    p = lc.LagrangianBiasParams(b1_L=b1_L, b2_L=b2_L, bs_L=bs_L, bnabla_L=bn_L)
    eul = p.to_eulerian()

    np.testing.assert_allclose(eul["b1"], 1.0 + b1_L, rtol=1e-12)
    np.testing.assert_allclose(eul["b2"], b2_L + (8.0 / 21.0) * b1_L, rtol=1e-12)
    bs_coev, b3nl_coev = spectra.coevolution_bias(jnp.asarray(eul["b1"]))
    np.testing.assert_allclose(eul["bs"], np.asarray(bs_coev), rtol=1e-12)
    np.testing.assert_allclose(eul["b3nl"], np.asarray(b3nl_coev), rtol=1e-12)
    np.testing.assert_allclose(eul["bk2"], -bn_L, rtol=1e-12)


def test_bk2_equals_minus_bnabla_sign_convention():
    """Verify `bk2 = -bnabla` matches `nbody.lagrangian_fields` (`-k^2 delta_k`) and `spectra.NumberCounts` (`+bk2 k^2 P_lin`)."""
    from narcissus.fields import nbody

    # 1. Single-mode plane wave delta(x) = cos(k_x x): nabla^2 delta = -k_x^2 delta
    n = 16
    box_size = 100.0
    x = np.arange(n, dtype=np.float64) * (box_size / n)
    k_mode = 2.0 * np.pi / box_size
    delta = jnp.asarray(np.broadcast_to(np.cos(k_mode * x)[:, None, None], (n, n, n)))
    fields = nbody.lagrangian_fields(delta, box_size, operators=("delta", "nabla2delta"))
    nabla2_delta = np.asarray(fields[..., 1])
    np.testing.assert_allclose(nabla2_delta, -(k_mode**2) * np.asarray(delta), atol=1e-10)

    # 2. Positive bnabla_L -> negative bk2_E -> suppressed high-ell C_ell^gg in spectra.NumberCounts
    p_pos = lc.LagrangianBiasParams(
        b1_L=np.array([0.5, 0.5, 0.5]),
        b2_L=np.zeros(3),
        bs_L=np.zeros(3),
        bnabla_L=np.array([1.0, 1.0, 1.0]),
    )
    eul = p_pos.to_eulerian()
    np.testing.assert_allclose(eul["bk2"], -p_pos.bnabla_L, rtol=1e-12)

    cosmo = _fiducial_cosmo()
    z_l, nz_l, z_s, nz_s = _toy_nz()
    alpha = np.ones(3)
    theta_edges_deg = np.geomspace(2.5, 250.0, 11) / 60.0
    model = lc.ThreeByTwoTheoryModel(
        cosmo, z_l, nz_l, z_s, nz_s, alpha, theta_edges_deg, lmax=300, n_ell_grid=28
    )
    fid_om = float(cosmo.omega_m)
    fid_s8 = float(cosmo.sigma_8) * np.sqrt(fid_om / 0.3)
    b1 = jnp.asarray(eul["b1"])
    cls_0 = model.predict_cls(jnp.asarray(fid_om), jnp.asarray(fid_s8), b1)
    cls_bk2 = model.predict_cls(
        jnp.asarray(fid_om),
        jnp.asarray(fid_s8),
        b1,
        bk2=jnp.asarray(eul["bk2"]),
    )
    # With bnabla_L > 0 -> bk2_E < 0, the +2 b1 bk2 k^2 P_lin term suppresses high-ell clustering
    assert float(cls_bk2["cl_gg"][0, -1]) < float(cls_0["cl_gg"][0, -1])


def test_alpha_mag_conversion_matches_unions_convention():
    alpha = np.asarray(lc.UNIONS_FROSTZ_5BIN_ALPHA_MAG)
    s = lc.alpha_mag_to_s(alpha)
    c_mag = lc.alpha_mag_to_cmag(alpha)
    np.testing.assert_allclose(5.0 * s - 2.0, c_mag, rtol=1e-12)
    # L5_unwise_bright: alpha_mag = 5.42883 -> C_mag = +8.85766
    np.testing.assert_allclose(c_mag[-1], 8.85766, atol=1e-5)


def test_scale_mask_geometry():
    theta = np.geomspace(2.834, 225.505, 20)
    chi_h = np.array([835.2, 1169.8, 1538.7, 1847.4, 2127.9])
    m8 = lc.build_3x2pt_scale_mask(theta, chi_h, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    m4 = lc.build_3x2pt_scale_mask(theta, chi_h, r_min_gg_mpch=4.0, r_min_gk_mpch=3.0)
    m2x2 = lc.build_3x2pt_scale_mask(theta, chi_h, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0, include_cosmic_shear=False)

    assert m8["flat"].shape == (900,)
    assert np.sum(m4["flat"]) > np.sum(m8["flat"])
    assert np.sum(m2x2["xi_p"]) == 0 and np.sum(m2x2["xi_m"]) == 0
    assert np.sum(m2x2["w"]) == np.sum(m8["w"])
    # Upper lens scale cut theta <= 100 arcmin
    assert np.all(theta[m8["w"][0]] <= 100.0)


def test_tiny_crn_lightcone_and_matter_null_closure():
    cosmo = _fiducial_cosmo()
    z_l, nz_l, z_s, nz_s = _toy_nz()
    op_spec = lc.paint_paired_crn_operator_spectra(
        cosmo,
        z_l,
        nz_l,
        z_s,
        nz_s,
        seeds=(7,),
        n_mesh=16,
        box_size_mpc=600.0,
        chi_edges_mpc=np.linspace(0.0, 3600.0, 6),
        nside=16,
        lmax=31,
        n_steps_init=2,
        mesh_factor=1,
        n_blocks=2,
        nthreads=1,
    )
    assert op_spec["cl_ll_basis"].shape == (3, 6, 6, 32)
    assert op_spec["cl_ls_basis"].shape == (3, 2, 6, 32)
    assert op_spec["cl_ss"].shape == (2, 2, 32)

    # Unbiased matter limit: b_eff == 1, r_cc == 1 identically
    zero_b = lc.LagrangianBiasParams(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
    cls_0 = lc.synthesize_lagrangian_3x2pt_cls(op_spec, zero_b, np.ones(3), include_magnification=False)
    stats_0 = lc.measure_beff_and_rcc(cls_0, observed=False, ell_edges=np.array([4, 12, 24, 31]))
    np.testing.assert_allclose(stats_0["b_eff"], 1.0, atol=1e-12)
    np.testing.assert_allclose(stats_0["r_cc"], 1.0, atol=1e-12)

    # Nonzero Lagrangian bias: |r_cc| <= 1 + eps (Cauchy-Schwarz)
    b_nz = lc.LagrangianBiasParams(
        b1_L=np.array([0.4, 0.6, 0.8]),
        b2_L=np.array([0.2, 0.3, 0.5]),
        bs_L=np.array([-0.2, -0.3, -0.4]),
        bnabla_L=np.array([-0.3, -0.4, -0.5]),
    )
    cls_nz = lc.synthesize_lagrangian_3x2pt_cls(op_spec, b_nz, np.array([1.0, 2.0, 5.4]), include_magnification=True)
    stats_nz = lc.measure_beff_and_rcc(cls_nz, observed=False, ell_edges=np.array([4, 12, 24, 31]))
    assert np.all(np.isfinite(stats_nz["b_eff"]))
    assert np.all(np.abs(stats_nz["r_cc"]) <= 1.0 + 1e-10)


def test_noiseless_theory_zero_bias_recovery():
    cosmo = _fiducial_cosmo()
    z_l, nz_l, z_s, nz_s = _toy_nz()
    alpha = np.array([1.0, 2.0, 5.4])
    theta_edges_deg = np.geomspace(2.5, 250.0, 11) / 60.0
    theta_arcmin = np.sqrt(theta_edges_deg[:-1] * theta_edges_deg[1:]) * 60.0

    model = lc.ThreeByTwoTheoryModel(
        cosmo, z_l, nz_l, z_s, nz_s, alpha, theta_edges_deg, lmax=300, n_ell_grid=28
    )
    fid_om = float(cosmo.omega_m)
    fid_s8 = float(cosmo.sigma_8) * np.sqrt(fid_om / 0.3)
    b1_true = np.array([1.4, 1.6, 1.8])
    dv_true = np.asarray(model.predict_dv(jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.asarray(b1_true)))

    # Diagonal toy covariance (5% relative error)
    cov = np.diag((0.05 * np.maximum(np.abs(dv_true), 1e-6)) ** 2)
    chi_h = np.array([835.0, 1400.0, 2000.0])
    mask = lc.build_3x2pt_scale_mask(theta_arcmin, chi_h, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0, n_source=2)

    fit = lc.fit_3x2pt_map_and_laplace(
        model, dv_true, cov, mask["flat"], bias_mode="linear", b1_init=b1_true + 0.05
    )
    assert fit["success"]
    assert abs(fit["d_S_8_sigma"]) < 1e-3
    assert abs(fit["d_omega_m_sigma"]) < 1e-3
    assert fit["chi2_map"] < 1e-8
