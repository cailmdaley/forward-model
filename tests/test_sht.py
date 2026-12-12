"""Tests for differentiable ducc0/jaxbind HEALPix SHT primitives."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus import sht

jax.config.update("jax_enable_x64", True)


def _random_alm(rng: np.random.Generator, lmax: int, spin: int = 0) -> np.ndarray:
    size = sht.nalm(lmax)
    ncomp = 1 if spin == 0 else 2
    re = rng.standard_normal((ncomp, size))
    im = rng.standard_normal((ncomp, size))
    im[:, : lmax + 1] = 0.0
    alm = re + 1j * im
    if spin == 2:
        ell, _ = sht.alm_ell_m(lmax)
        alm[:, ell < 2] = 0.0
    return alm[0] if spin == 0 else alm


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("niter", [0, 3])
def test_agreement_with_healpy(spin: int, niter: int):
    nside, lmax = 32, 64
    rng = np.random.default_rng(100 + spin * 10 + niter)
    alm = _random_alm(rng, lmax, spin=spin)

    # alm2map agreement
    m_jax = np.asarray(jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=spin))(jnp.asarray(alm)))
    if spin == 0:
        m_hp = hp.alm2map(alm, nside, lmax=lmax, pol=False)
    else:
        m_hp = np.stack(hp.alm2map_spin([alm[0], alm[1]], nside, 2, lmax))
    np.testing.assert_allclose(m_jax, m_hp, rtol=1e-12, atol=1e-12)

    # map2alm agreement (uniform weights, same niter)
    a_jax = np.asarray(
        jax.jit(lambda m: sht.map2alm(m, lmax, spin=spin, niter=niter))(jnp.asarray(m_hp))
    )
    if spin == 0:
        a_hp = hp.map2alm(m_hp, lmax=lmax, iter=niter, pol=False)
    else:
        zeros = np.zeros_like(m_hp[0])
        _, e_hp, b_hp = hp.map2alm([zeros, m_hp[0], m_hp[1]], lmax=lmax, iter=niter, pol=True)
        a_hp = np.stack([e_hp, b_hp])
    np.testing.assert_allclose(a_jax, a_hp, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spin", [0, 2])
def test_alm2map_adjoint_identity(spin: int):
    nside, lmax = 32, 64
    rng = np.random.default_rng(200 + spin)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    npix = sht.nside2npix(nside)
    m_shape = (npix,) if spin == 0 else (2, npix)
    m = jnp.asarray(rng.standard_normal(m_shape))

    lhs = jnp.sum(sht.alm2map(alm, nside, lmax=lmax, spin=spin) * m)
    adj = sht.adjoint_alm2map(m, lmax, spin=spin)
    rhs = sht.alm_inner_product(alm, adj, lmax=lmax)
    np.testing.assert_allclose(float(lhs), float(rhs), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("niter", [0, 3])
def test_map2alm_adjoint_identity(spin: int, niter: int):
    nside, lmax = 16, 32
    rng = np.random.default_rng(300 + spin * 10 + niter)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=spin))
    npix = sht.nside2npix(nside)
    m_shape = (npix,) if spin == 0 else (2, npix)
    m = jnp.asarray(rng.standard_normal(m_shape))
    # Test with non-uniform positive quadrature weights as well
    weights = jnp.asarray((4.0 * np.pi / npix) * (1.0 + 0.05 * rng.standard_normal(npix)))

    lhs = sht.alm_inner_product(
        sht.map2alm(m, lmax, spin=spin, niter=niter, weights=weights), alm, lmax=lmax
    )
    adj = sht.adjoint_map2alm(alm, nside, lmax=lmax, spin=spin, niter=niter, weights=weights)
    rhs = jnp.sum(m * adj)
    np.testing.assert_allclose(float(lhs), float(rhs), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("niter", [0, 3])
def test_grad_alm2map_nonlinearity_map2alm_vs_fd(spin: int, niter: int):
    """Verify jax.grad and jax.jvp through alm2map -> nonlinearity -> map2alm against FD."""
    nside, lmax = 16, 24
    rng = np.random.default_rng(400 + spin * 10 + niter)
    # Parameterize via real isometric alm so finite differences stay on the real-map manifold
    ncomp = 1 if spin == 0 else 2
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    x0 = jnp.asarray(0.1 * rng.standard_normal((ncomp, n_real)))
    target_weights = jnp.asarray(rng.standard_normal(lmax + 1))

    def loss(real_x):
        alm = sht.real_to_complex_alm(real_x, lmax)
        if spin == 0:
            alm = alm[0]
        m = sht.alm2map(alm, nside, lmax=lmax, spin=spin)
        # Smooth pixel-space nonlinearity
        m_nl = jnp.tanh(m) + 0.3 * m**2
        alm_out = sht.map2alm(m_nl, lmax, spin=spin, niter=niter)
        if spin == 0:
            cl = sht.alm2cl(alm_out, lmax=lmax)
            return jnp.sum(target_weights * cl)
        cl_e = sht.alm2cl(alm_out[0], lmax=lmax)
        cl_b = sht.alm2cl(alm_out[1], lmax=lmax)
        return jnp.sum(target_weights * (cl_e + 0.5 * cl_b))

    loss_jit = jax.jit(loss)
    grad_jit = jax.jit(jax.grad(loss))
    g = grad_jit(x0)

    # Check directional derivative along 5 random directions (JVP, VJP/grad, and central FD)
    eps = 1e-6
    for k in range(5):
        v = jnp.asarray(rng.standard_normal(x0.shape))
        v = v / jnp.linalg.norm(v)
        _, jvp_val = jax.jvp(loss_jit, (x0,), (v,))
        grad_dir = jnp.sum(g * v)
        fd_val = (loss_jit(x0 + eps * v) - loss_jit(x0 - eps * v)) / (2.0 * eps)
        np.testing.assert_allclose(float(jvp_val), float(grad_dir), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(float(grad_dir), float(fd_val), rtol=1e-7, atol=1e-9)


def test_alm2cl_matches_healpy():
    lmax = 64
    rng = np.random.default_rng(500)
    a1 = _random_alm(rng, lmax, spin=0)
    a2 = _random_alm(rng, lmax, spin=0)
    cl_auto_jax = np.asarray(sht.alm2cl(jnp.asarray(a1), lmax=lmax))
    cl_auto_hp = hp.alm2cl(a1, lmax=lmax)
    np.testing.assert_allclose(cl_auto_jax, cl_auto_hp, rtol=1e-13, atol=1e-13)

    cl_cross_jax = np.asarray(sht.alm2cl(jnp.asarray(a1), jnp.asarray(a2), lmax=lmax))
    cl_cross_hp = hp.alm2cl(a1, a2, lmax=lmax)
    np.testing.assert_allclose(cl_cross_jax, cl_cross_hp, rtol=1e-13, atol=1e-13)


def test_quadrature_non_exactness_effect():
    """Verify bandlimited roundtrip residual drops across iterations (uniform weights)."""
    nside, lmax = 32, 64
    rng = np.random.default_rng(600)
    alm = jnp.asarray(_random_alm(rng, lmax, spin=0))
    m = sht.alm2map(alm, nside, lmax=lmax, spin=0)

    a0 = sht.map2alm(m, lmax, spin=0, niter=0)
    a3 = sht.map2alm(m, lmax, spin=0, niter=3)
    err0 = float(jnp.linalg.norm(a0 - alm) / jnp.linalg.norm(alm))
    err3 = float(jnp.linalg.norm(a3 - alm) / jnp.linalg.norm(alm))
    assert err0 > 1e-5, f"Expected non-zero iter=0 quadrature error, got {err0}"
    assert err3 < err0 * 1e-2, f"Expected iter=3 ({err3}) << iter=0 ({err0})"
