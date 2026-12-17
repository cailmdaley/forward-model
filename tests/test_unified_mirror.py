"""Unit tests for `narcissus.unified_mirror` (3D PM multipoles, 3D-2D cross-cov, SSC, joint Fisher)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus import unified_mirror as um
from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.fullshape import joint


def _fid_cosmo() -> theory.Cosmology:
    return theory.Cosmology(
        omega_m=0.31,
        omega_b=0.049,
        h=0.68,
        n_s=0.965,
        sigma_8=0.80 / np.sqrt(0.31 / 0.30),
        A_s=None,
    )


def test_pm_redshift_space_multipoles_kaiser_signal():
    """PM redshift-space P_0(k), P_2(k) should give positive P_0 and positive Kaiser P_2 on linear scales."""
    cosmo = _fid_cosmo()
    k_lin = jnp.geomspace(1e-4, 10.0, 256)
    pk_lin = theory.linear_matter_power(cosmo, k_lin, 0.0)
    k_edges = np.linspace(0.02, 0.14, 7)

    p0_acc = np.zeros(6)
    p2_acc = np.zeros(6)
    n_avg = 4
    for s in range(n_avg):
        lat = jax.random.normal(jax.random.key(100 + s), (32, 32, 32), dtype=jnp.float32)
        delta = nbody.linear_field(lat, 800.0, k_lin, pk_lin)
        kc, p0, p2 = um.pm_redshift_space_multipoles(
            cosmo,
            delta,
            box_size=800.0,
            z_eff=0.5,
            los_vec=(0.0, 0.0, 1.0),
            b1=1.8,
            k_edges=k_edges,
            nbar_3d=None,
            n_steps=4,
            mesh_factor=2,
        )
        p0_acc += np.asarray(p0) / n_avg
        p2_acc += np.asarray(p2) / n_avg

    assert np.all(np.isfinite(p0_acc)) and np.all(np.isfinite(p2_acc))
    assert np.all(p0_acc > 0.0), f"Expected positive P_0(k), got {p0_acc}"
    # Linear Kaiser quadrupole P_2 / P_0 > 0 on large scales (k < 0.12 Mpc^-1)
    assert np.mean(p2_acc[:4]) > 0.0, f"Expected positive Kaiser P_2 on linear scales, got {p2_acc}"


def test_analytic_cross_cov_pk3d_cl2d_sign_and_ratio():
    """Analytic transverse (k_par=0) cross-cov must satisfy P_0 > 0, P_2 < 0, and P_2/P_0 = -2.5."""
    cosmo = _fid_cosmo()
    jp = joint.JointParams(
        cosmo=cosmo,
        bias=joint.GalaxyBiasParams.coevolution(b1=1.8, b2=-0.3),
        photoz=joint.PhotoZSmearingParams(sigma_z0=0.0, f_out=0.0),
    )
    z_grid = np.linspace(0.05, 1.8, 120)
    nz_src = np.vstack([
        np.exp(-0.5 * ((z_grid - 0.5) / 0.15) ** 2),
        np.exp(-0.5 * ((z_grid - 1.0) / 0.20) ** 2),
    ])
    k_edges = np.linspace(0.02, 0.20, 10)
    ell_gk = np.array([30.0, 100.0, 220.0, 400.0])
    ell_kk = np.array([30.0, 150.0, 400.0])

    cov_gk, cov_kk = um.analytic_cross_cov_pk3d_cl2d(
        jp,
        k_edges=k_edges,
        ell_edges_gk=ell_gk,
        ell_edges_kk=ell_kk,
        z_eff=0.52,
        z_lo=0.40,
        z_hi=0.65,
        z_grid=z_grid,
        nz_src_bins=nz_src,
        area_3d_deg2=3500.0,
        area_2d_src_deg2=5400.0,
        area_overlap_deg2=3500.0,
        nbar_3d=2.5e-4,
        ells_3d=(0, 2),
    )
    nk = len(k_edges) - 1
    assert cov_gk.shape == (2 * nk, 2 * (len(ell_gk) - 1))
    assert cov_kk.shape == (2 * nk, 3 * (len(ell_kk) - 1))

    p0_gk = cov_gk[:nk]
    p2_gk = cov_gk[nk:]
    nz_mask = np.abs(p0_gk) > 0
    assert np.any(nz_mask), "Expected non-zero band overlap between k and ell/chi"
    assert np.all(p0_gk[nz_mask] > 0.0)
    assert np.all(p2_gk[nz_mask] < 0.0)
    np.testing.assert_allclose(p2_gk[nz_mask] / p0_gk[nz_mask], -2.5, rtol=1e-12)

    p0_kk = cov_kk[:nk]
    p2_kk = cov_kk[nk:]
    nz_kk = np.abs(p0_kk) > 0
    assert np.any(nz_kk)
    assert np.all(p0_kk[nz_kk] > 0.0)
    np.testing.assert_allclose(p2_kk[nz_kk] / p0_kk[nz_kk], -2.5, rtol=1e-12)


def test_ssc_and_joint_covariance_psd():
    """Assembled joint 3D+2D covariances across all modes must be symmetric and strictly PSD."""
    cosmo = _fid_cosmo()
    sig_b2 = um.ssc_variance_sphere(cosmo, v_eff_mpc3=3.5e9, z_eff=0.52)
    assert 1e-6 < sig_b2 < 1e-3, f"Unexpected sigma_b^2 = {sig_b2}"

    rng = np.random.default_rng(7)
    n_mocks, n_2d, n_3d = 80, 12, 8
    shared = rng.normal(size=(n_mocks, 4))
    m_2d = shared @ rng.normal(size=(4, n_2d)) * 0.2 + rng.normal(size=(n_mocks, n_2d))
    m_3d = shared @ rng.normal(size=(4, n_3d)) * 0.2 + rng.normal(size=(n_mocks, n_3d))
    cov_3d_an = np.eye(n_3d) * 1.1
    cov_cross_an = np.zeros((n_2d, n_3d))
    cov_cross_an[0, 0] = 0.15
    cov_ssc = um.ssc_covariance_3d2d(
        np.ones(n_2d), np.ones(n_3d), sigma_b2=sig_b2, b2pt_slice=slice(6, 12)
    )

    for mode in ("block_diag", "analytic_gauss", "empirical_lw", "empirical_lw_ssc", "shuffled_null"):
        res = um.assemble_joint_3d2d_covariance(
            m_2d,
            m_3d,
            cov_3d_an,
            mode=mode,
            cov_cross_analytic=cov_cross_an,
            cov_ssc=cov_ssc,
            use_hartlap_2d=(mode in ("block_diag", "analytic_gauss")),
        )
        assert res.cov.shape == (n_2d + n_3d, n_2d + n_3d)
        assert res.min_eig > 0.0, f"Non-PSD covariance for {mode}: min_eig={res.min_eig}"
        np.testing.assert_allclose(res.cov, res.cov.T, atol=1e-12)
        np.testing.assert_allclose(res.prec, res.prec.T, atol=1e-12)


def test_joint_fisher_and_bias_exact():
    """Joint Fisher bias must recover exact parameter shift for a noiseless linear injection."""
    jac = np.array([[2.0, 0.5], [-0.3, 1.5], [0.8, 0.9]], dtype=np.float64)
    prec = np.diag([10.0, 20.0, 5.0])
    dtheta_true = np.array([0.03, -0.02], dtype=np.float64)
    dd = jac @ dtheta_true
    res = um.joint_fisher_and_bias(
        jac, prec, param_names=("S_8", "Omega_m"), priors={"S_8": None, "Omega_m": None}, delta_d=dd
    )
    np.testing.assert_allclose(res["bias"]["S_8"], dtheta_true[0], atol=1e-12)
    np.testing.assert_allclose(res["bias"]["Omega_m"], dtheta_true[1], atol=1e-12)
    assert res["fom_s8_om"] > 0.0
