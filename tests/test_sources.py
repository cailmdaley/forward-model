"""Tests for the number-weighted shear of a source sample (`narcissus.galaxies.sources`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.galaxies import sources

jax.config.update("jax_enable_x64", True)

S, B, NPIX = 4, 2, 50
RNG = np.random.default_rng(0)
KAPPA = jnp.asarray(RNG.normal(0, 0.02, (S, NPIX)))
GAMMA = jnp.asarray(RNG.normal(0, 0.02, (S, 2, NPIX)))
DELTA = jnp.asarray(np.expm1(RNG.normal(0, 0.5, (S, NPIX))))
P = jnp.asarray(RNG.uniform(0, 1, (B, S)))
P = P / P.sum(1, keepdims=True)


def test_no_effects_is_projected_shear():
    out = sources.source_shear_maps(KAPPA, GAMMA, P, reduced_shear=False).mean
    np.testing.assert_allclose(out, jnp.einsum("bs,scp->bcp", P, GAMMA), atol=1e-15)


def test_each_effect_matches_direct_weighting():
    alpha, bias = 2.5, 1.3
    out, number = sources.source_shear_maps(KAPPA, GAMMA, P, delta_shells=DELTA, bias=bias, mag_alpha=alpha)
    g = np.asarray(GAMMA) / (1 - np.asarray(KAPPA))[:, None]
    n = (np.asarray(P)[:, :, None] * np.maximum(1 + bias * np.asarray(DELTA), 0)[None]
         * np.maximum(1 + 2 * (alpha - 1) * np.asarray(KAPPA), 0)[None])
    ref = np.einsum("bsp,scp->bcp", n, g) / n.sum(1)[:, None]
    np.testing.assert_allclose(out, ref, rtol=1e-12)
    np.testing.assert_allclose(number, n.sum(1), rtol=1e-12)


def test_intrinsic_shells_add_to_lensing_and_gradient():
    ia = jnp.asarray(RNG.normal(0, 0.01, (S, 2, NPIX)))
    out = sources.source_shear_maps(KAPPA, GAMMA, P, reduced_shear=False, intrinsic_shells=ia).mean
    np.testing.assert_allclose(out, jnp.einsum("bs,scp->bcp", P, GAMMA + ia), atol=1e-15)

    f = lambda b: jnp.sum(sources.source_shear_maps(KAPPA, GAMMA, P, delta_shells=0.1 * DELTA, bias=b).mean ** 2)
    fd = (f(1.0 + 1e-6) - f(1.0 - 1e-6)) / 2e-6
    np.testing.assert_allclose(jax.grad(f)(1.0), fd, rtol=1e-6)


def test_shear_bias_scales_shapes_and_leaves_counts():
    x = jnp.asarray(RNG.normal(0, 0.3, NPIX))
    ia = jnp.asarray(RNG.normal(0, 0.01, (S, 2, NPIX)))
    kw = dict(delta_shells=DELTA, bias=1.0, intrinsic_shells=ia)
    plain = sources.source_shear_maps(KAPPA, GAMMA, P, **kw)
    out = sources.source_shear_maps(KAPPA, GAMMA, P, shear_bias=-0.02 + 0.1 * x, **kw)
    np.testing.assert_allclose(out.mean, (0.98 + 0.1 * x) * plain.mean, rtol=1e-12)
    np.testing.assert_array_equal(out.number, plain.number)

    per_shell = jnp.asarray(RNG.normal(0, 0.1, (B, S)))
    out = sources.source_shear_maps(KAPPA, GAMMA, P, reduced_shear=False, shear_bias=per_shell[:, :, None]).mean
    np.testing.assert_allclose(out, jnp.einsum("bs,scp->bcp", P * (1 + per_shell), GAMMA), atol=1e-15)

    f = lambda m1: jnp.sum(sources.source_shear_maps(KAPPA, GAMMA, P, shear_bias=m1 * x).mean ** 2)
    fd = (f(0.1 + 1e-6) - f(0.1 - 1e-6)) / 2e-6
    np.testing.assert_allclose(jax.grad(f)(0.1), fd, rtol=1e-6)
