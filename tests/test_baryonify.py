"""Tests for `narcissus.fields.baryonify` (S25 profiles, kSZ, and linear-theory velocity)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import lognormal, sht

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9649, sigma_8=0.834, A_s=None, m_nu=0.0)


def test_halo_table_s25_shapes_and_unknown_model():
    z = jnp.array([0.2, 0.5])
    M = jnp.array([1e14, 5e14])
    c = jnp.array([3.5, 4.5])
    r = np.geomspace(1e-2, 50.0, 64)
    tab = bfy.halo_table(bfy.S25_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="s25", r=r, n_grid=1024)
    assert tab.displacement.shape == (2, 2, 2, 64)
    assert tab.y.shape == (2, 2, 2, 64)
    assert tab.tau.shape == (2, 2, 2, 64)
    assert np.all(np.isfinite(np.asarray(tab.displacement)))
    assert np.all(np.asarray(tab.y) >= 0)
    assert np.all(np.asarray(tab.tau) >= 0)
    # Hot gas pushed outward: displacement is positive inside R200c
    assert float(tab.displacement[0, 0, 0, 20]) > 0.0
    with pytest.raises(ValueError, match="Unknown profile model"):
        bfy.halo_table(bfy.S25_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="bogus", r=r, n_grid=256)


def test_paint_ksz_sign_linearity_and_gradients():
    nside = 64
    z = jnp.array([0.25, 0.25])
    M = jnp.array([3e14, 5e14])
    c = jnp.array([4.0, 3.8])
    theta = np.array([1.2, 1.8])
    phi = np.array([0.5, 3.5])
    r = np.geomspace(1e-2, 50.0, 128)
    params = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S25_PARAMS.items()}
    tab = bfy.halo_table(params, COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
                         proj_cutoff=40.0, model="s25", r=r, n_grid=1024)
    pairs = bfy.halo_pairs(COSMO, nside, theta, phi, np.asarray(z), np.asarray(M), epsilon_max=10.0, min_pixels=0)

    # Constant positive velocity (receding) gives -T_cmb * (v / c) * tau
    v_const = jnp.array([300.0, 300.0])
    tau_map = bfy.paint_shell(pairs, tab, z, M, c, field="tau")
    ksz_map = bfy.paint_ksz(pairs, tab, z, M, c, v_const)
    np.testing.assert_allclose(ksz_map, -bfy.T_CMB_UK * (300.0 / theory.C_KMS) * tau_map, rtol=1e-12)
    assert float(jnp.min(ksz_map)) < 0.0

    # Sign reversal and gradient w.r.t. v_los and a profile parameter
    v_signed = jnp.array([250.0, -400.0])
    ksz_pos = bfy.paint_ksz(pairs, tab, z, M, c, v_signed)
    ksz_neg = bfy.paint_ksz(pairs, tab, z, M, c, -v_signed)
    np.testing.assert_allclose(ksz_pos, -ksz_neg, rtol=1e-12)

    def loss_v(v):
        return jnp.sum(bfy.paint_ksz(pairs, tab, z, M, c, v) ** 2)

    gv = jax.grad(loss_v)(v_signed)
    eps = 1e-2
    fd_v = jnp.array([(loss_v(v_signed + eps * jnp.eye(2)[i]) - loss_v(v_signed - eps * jnp.eye(2)[i])) / (2 * eps)
                      for i in range(2)])
    np.testing.assert_allclose(gv, fd_v, rtol=1e-6)

    def loss_p(tc):
        p = dict(params, theta_c=tc)
        t = bfy.halo_table(p, COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
                           proj_cutoff=40.0, model="s25", r=r, n_grid=1024)
        return jnp.sum(bfy.paint_ksz(pairs, t, z, M, c, v_signed) ** 2)

    gp = jax.grad(loss_p)(params["theta_c"])
    fd_p = (loss_p(params["theta_c"] + 1e-5) - loss_p(params["theta_c"] - 1e-5)) / 2e-5
    np.testing.assert_allclose(gp, fd_p, rtol=1e-4)


def test_linear_velocity_cls_and_shells():
    windows = theory.tophat_windows(np.array([0.2, 0.35, 0.5, 0.65]))
    lmax = 32
    nside = 32
    cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(COSMO, windows, lmax, n_k=1024)
    assert cl_dd.shape == (3, 3, lmax + 1)
    assert cl_vd.shape == (3, 3, lmax + 1)
    assert cl_vv.shape == (3, 3, lmax + 1)
    # Symmetry and monopole zero
    np.testing.assert_allclose(cl_dd, np.swapaxes(cl_dd, 0, 1), atol=1e-15)
    np.testing.assert_allclose(cl_vv, np.swapaxes(cl_vv, 0, 1), atol=1e-15)
    assert np.all(np.asarray(cl_vv[:, :, 0]) == 0.0)
    # Matter closer to observer (shell 0) falls away (v > 0) into overdensity behind it (shell 1)
    assert float(np.mean(cl_vd[0, 1, 2:15])) > 0.0
    assert float(np.mean(cl_vd[1, 0, 2:15])) < 0.0
    # Matches theory.shell_cls linear diagonal
    ref_dd = np.asarray(theory.shell_cls(COSMO, windows, lmax, nonlinear=False))
    np.testing.assert_allclose(
        np.diagonal(np.asarray(cl_dd), axis1=0, axis2=1)[1:],
        np.diagonal(ref_dd, axis1=0, axis2=1)[1:],
        rtol=2e-2,
    )
    # Joint (delta, v) covariance is positive semi-definite at every ell
    for l in range(1, lmax + 1):
        blk = np.block([[cl_dd[:, :, l], cl_vd[:, :, l].T], [cl_vd[:, :, l], cl_vv[:, :, l]]])
        assert np.min(np.linalg.eigvalsh(blk)) >= -1e-6 * np.max(np.diag(blk))

    # Conditioning returns finite maps and halo_velocities interpolates them
    key = jax.random.key(0)
    lat_d = lognormal.white_noise_latents(key, lmax, (3,))
    d_alms = lognormal.correlate_latents(cl_dd, lat_d, lmax)
    d_maps = jnp.stack([sht.alm2map(d_alms[i], nside, lmax=lmax) for i in range(3)], axis=0)
    v_mean = bfy.linear_velocity_shells(d_maps, cl_dd, cl_vd, cl_vv, None, lmax=lmax)
    v_draw = bfy.linear_velocity_shells(d_maps, cl_dd, cl_vd, cl_vv, lognormal.white_noise_latents(jax.random.key(1), lmax, (3,)), lmax=lmax)
    assert v_mean.shape == (3, 12 * nside**2)
    assert v_draw.shape == (3, 12 * nside**2)
    assert np.all(np.isfinite(np.asarray(v_draw)))
    # Wiener mean has strictly less variance than full constrained draw
    assert float(jnp.var(v_mean[1])) < float(jnp.var(v_draw[1]))
    vh = bfy.halo_velocities(v_draw[1], jnp.array([1.0, 2.0]), jnp.array([0.5, 1.5]))
    assert vh.shape == (2,)
