"""Tests for differentiable lognormal shell synthesis and Gaussian-spectrum solver."""

from __future__ import annotations

import glass
import glass.grf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import transformcl

from narcissus import lognormal, sht

jax.config.update("jax_enable_x64", True)


def _toy_shell_cls(n_shells: int, lmax: int) -> np.ndarray:
    """Smooth positive-definite cosmological-like shell C_ell matrix with zero monopole."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.15 * i
        for j in range(n_shells):
            amp_j = 1.0 + 0.15 * j
            lag = abs(i - j)
            corr = np.exp(-0.7 * lag) * np.exp(-lag * ell / (3.0 * lmax))
            cls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return cls


def test_gl_legendre_roundtrip_and_transformcl_agreement():
    n = 128
    pad = 2 * n
    ell = np.arange(n, dtype=np.float64)
    cl = np.zeros(n)
    cl[1:] = 5e-4 / (ell[1:] + 15.0) ** 1.4

    xi = lognormal.cl2corr(jnp.asarray(cl))
    cl_back = lognormal.corr2cl(xi)
    np.testing.assert_allclose(np.asarray(cl_back), cl, rtol=1e-13, atol=1e-18)

    # Compare lognormal forward map C_ell = L^{-1}(expm1(L(pad(G)))) against transformcl
    cl_pad = np.pad(cl, (0, pad))
    rl_ours = np.asarray(lognormal.corr2cl(jnp.expm1(lognormal.cl2corr(jnp.asarray(cl_pad)))))[:n]
    rl_tcl = transformcl.corrtocl(np.expm1(transformcl.cltocorr(cl_pad)))[:n]
    np.testing.assert_allclose(rl_ours, rl_tcl, rtol=1e-12, atol=1e-16)


@pytest.mark.parametrize("shift1,shift2", [(1.0, 1.0), (0.8, 1.2)])
@pytest.mark.parametrize("fix_monopole", [True, False])
def test_solve_gaussian_spectrum_matches_glass(shift1: float, shift2: float, fix_monopole: bool):
    lmax = 96
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl = np.zeros(lmax + 1)
    cl[1:] = 3e-4 / (ell[1:] + 15.0) ** 1.3
    if not fix_monopole:
        cl[0] = 1e-5

    t1 = glass.grf.Lognormal(shift1)
    t2 = glass.grf.Lognormal(shift2)
    gl_glass, _, info = glass.grf.solve(
        cl,
        t1,
        t2,
        pad=2 * len(cl),
        cltol=1e-10,
        gltol=1e-10,
        maxiter=30,
        monopole=0.0 if fix_monopole else None,
    )
    assert info > 0

    gl_ours = np.asarray(
        jax.jit(
            lambda c: lognormal.solve_gaussian_spectrum(
                c, shift1, shift2, cltol=1e-10, fix_monopole=fix_monopole
            )
        )(jnp.asarray(cl))
    )
    np.testing.assert_allclose(gl_ours, gl_glass, rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("fix_monopole", [True, False])
def test_solve_gaussian_spectrum_jvp_and_grad_vs_fd(fix_monopole: bool):
    lmax = 48
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl0 = np.zeros(lmax + 1)
    cl0[1:] = 4e-4 / (ell[1:] + 10.0) ** 1.2
    if not fix_monopole:
        cl0[0] = 5e-5
    cl0_j = jnp.asarray(cl0)
    s0 = jnp.asarray(1.1)

    rng = np.random.default_rng(77)
    w_loss = jnp.asarray(rng.standard_normal(lmax + 1))

    def loss(cl, s):
        gl = lognormal.solve_gaussian_spectrum(
            cl, s, 1.0, cltol=1e-12, fix_monopole=fix_monopole
        )
        return jnp.sum(w_loss * gl)

    loss_jit = jax.jit(loss)
    grad_cl, grad_s = jax.jit(jax.grad(loss, argnums=(0, 1)))(cl0_j, s0)

    # Check gradient w.r.t. shift
    eps_s = 1e-6
    fd_s = (loss_jit(cl0_j, s0 + eps_s) - loss_jit(cl0_j, s0 - eps_s)) / (2.0 * eps_s)
    np.testing.assert_allclose(float(grad_s), float(fd_s), rtol=1e-7, atol=1e-10)

    # Check directional derivatives w.r.t. cl (JVP, VJP/grad, and central FD)
    eps_c = 1e-7
    for _ in range(4):
        v = rng.standard_normal(lmax + 1) * np.maximum(np.abs(cl0), 1e-5)
        v = jnp.asarray(v / np.linalg.norm(v))
        _, jvp_val = jax.jvp(lambda c: loss_jit(c, s0), (cl0_j,), (v,))
        grad_dir = jnp.sum(grad_cl * v)
        fd_val = (loss_jit(cl0_j + eps_c * v, s0) - loss_jit(cl0_j - eps_c * v, s0)) / (2.0 * eps_c)
        np.testing.assert_allclose(float(jvp_val), float(grad_dir), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(float(grad_dir), float(fd_val), rtol=1e-6, atol=1e-9)

    if fix_monopole:
        assert float(grad_cl[0]) == 0.0


def test_iternorm_weights_match_glass():
    n_shells, lmax, ncorr = 5, 32, 2
    cls = _toy_shell_cls(n_shells, lmax)
    # Build GLASS-ordered spectra list
    glass_cls = [
        cls[i, j] if (i - j) <= ncorr else np.array([])
        for i in range(n_shells)
        for j in range(i, -1, -1)
    ]
    cov_gen = glass.cls2cov(glass_cls, lmax + 1, n_shells, ncorr)
    # glass.cls2cov divides by 2 (for complex Re/Im); undo sqrt(2) factor to compare
    glass_w = [np.sqrt(2.0) * np.array(w) for w in glass.iternorm(cov_gen)]
    ours_w = [np.asarray(w) for w in lognormal._iternorm_weights(jnp.asarray(cls), ncorr)]

    for i in range(n_shells):
        n_used = min(i, ncorr) + 1
        np.testing.assert_allclose(ours_w[i], glass_w[i][:, -n_used:], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("ncorr", [None, 2])
def test_end_to_end_lognormal_shells_grad_vs_fd(ncorr: int | None):
    n_shells, nside, lmax = 3, 16, 24
    cls0 = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(123)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    pix_w = jnp.asarray(rng.standard_normal((n_shells, sht.nside2npix(nside))))

    def loss(amp, z):
        shells = lognormal.lognormal_shells(
            amp * cls0, z, nside, lmax=lmax, ncorr=ncorr, cltol=1e-12
        )
        return jnp.sum(pix_w * shells**2)

    loss_jit = jax.jit(loss)
    g_amp, g_z = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(1.0), z0)

    # Finite difference w.r.t. amplitude of input C_ell (flows through solver + Cholesky/iternorm + SHT + exp)
    eps_a = 1e-6
    fd_a = (loss_jit(1.0 + eps_a, z0) - loss_jit(1.0 - eps_a, z0)) / (2.0 * eps_a)
    np.testing.assert_allclose(float(g_amp), float(fd_a), rtol=1e-6, atol=1e-9)

    # Finite difference w.r.t. latents along random direction
    v = jnp.asarray(rng.standard_normal(z0.shape))
    v = v / jnp.linalg.norm(v)
    eps_z = 1e-6
    fd_z = (loss_jit(1.0, z0 + eps_z * v) - loss_jit(1.0, z0 - eps_z * v)) / (2.0 * eps_z)
    np.testing.assert_allclose(float(jnp.sum(g_z * v)), float(fd_z), rtol=1e-6, atol=1e-9)


def test_gaussian_to_lognormal_spectrum_roundtrip_and_public_iternorm():
    """Verify forward gaussian_to_lognormal_spectrum inverts solve_gaussian_spectrum."""
    ell = np.arange(65, dtype=np.float64)
    cl = np.where(ell >= 2, 1e-4 / (ell + 10.0) ** 2, 0.0)
    gl = lognormal.solve_gaussian_spectrum(jnp.asarray(cl), shift1=1.0, shift2=1.0, fix_monopole=True)
    rl = lognormal.gaussian_to_lognormal_spectrum(gl, shift1=1.0, shift2=1.0)
    np.testing.assert_allclose(np.asarray(rl)[1:], cl[1:], rtol=1e-9, atol=1e-15)
    # Public iternorm_weights matches private alias
    gls = jnp.stack([jnp.stack([gl, 0.3 * gl], axis=0), jnp.stack([0.3 * gl, gl], axis=0)], axis=0)
    ws = lognormal.iternorm_weights(gls, ncorr=1)
    assert len(ws) == 2 and ws[1].shape == (65, 2)


def test_ensure_positive_definite_repairs_only_invalid_multipoles_and_differentiates():
    """Verify PD regularization matches sp_validation#543 and passes float64 JVP/VJP/FD checks."""
    auto = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    neighbour = auto * np.array([0.0, 0.3, 0.3, 0.9], dtype=np.float64)
    # 3 shells: neighbour corr 0.9 with 0 next-neighbour corr has lambda_min = 1 - 0.9*sqrt(2) < 0 at ell=3.
    gls = np.zeros((3, 3, 4), dtype=np.float64)
    for i in range(3):
        gls[i, i] = auto
    gls[0, 1] = gls[1, 0] = neighbour
    gls[1, 2] = gls[2, 1] = neighbour

    gls_j = jnp.asarray(gls)
    gls_pd, factor = jax.jit(lognormal.ensure_positive_definite)(gls_j)
    np.testing.assert_allclose(np.asarray(factor[:3]), 1.0, rtol=1e-14, atol=1e-14)
    # Diagonal auto-spectra never change.
    for i in range(3):
        np.testing.assert_array_equal(np.asarray(gls_pd[i, i]), auto)
    # Off-diagonal at ell=3 shrunk so smallest correlation eigenvalue == CORRELATION_FLOOR.
    c = float(gls_pd[0, 1, 3] / 3.0)
    smallest = np.linalg.eigvalsh([[1.0, c, 0.0], [c, 1.0, c], [0.0, c, 1.0]])[0]
    np.testing.assert_allclose(smallest, lognormal.CORRELATION_FLOOR, rtol=1e-13, atol=1e-14)

    # Differentiability gate (float64 JVP, VJP, central FD to 1e-10)
    rng = np.random.default_rng(314)
    w_loss = jnp.asarray(rng.standard_normal(gls.shape))

    def loss(x):
        pd, _ = lognormal.ensure_positive_definite(x)
        return jnp.sum(w_loss * pd)

    loss_jit = jax.jit(loss)
    grad_x = jax.jit(jax.grad(loss))(gls_j)
    # Symmetric perturbation on active multipoles; a 1e-5 step stays far from the kink at
    # smallest == floor and keeps central-FD roundoff below the tolerance.
    v = rng.standard_normal(gls.shape)
    v = 0.5 * (v + np.swapaxes(v, 0, 1))
    v[:, :, 0] = 0.0
    v_j = jnp.asarray(v)
    _, jvp_val = jax.jvp(loss_jit, (gls_j,), (v_j,))
    vjp_val = jnp.sum(grad_x * v_j)
    eps = 1e-5
    fd_val = (loss_jit(gls_j + eps * v_j) - loss_jit(gls_j - eps * v_j)) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_val), float(vjp_val), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(vjp_val), float(fd_val), rtol=1e-8, atol=1e-10)


def test_solve_gaussian_spectra_parallel_matches_serial_and_autodiff():
    """Multi-threaded eager solve matches serial bit-for-bit, skips zero pairs, and preserves autodiff."""
    lmax = 32
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = 1e-3 / (ell + 5.0) ** 1.6
    base[0] = 0.0
    n_shells = 4
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        cls[i, i] = (1.0 + 0.15 * i) * base
        if i > 0:
            cls[i, i - 1] = cls[i - 1, i] = 0.35 * np.sqrt(cls[i, i] * cls[i - 1, i - 1])
    # Leave |i - j| == 2 identically zero inside ncorr=2 to exercise zero-pair skipping
    shifts = jnp.asarray([1.0, 1.1, 0.95, 1.05], dtype=jnp.float64)

    gls_1 = lognormal.solve_gaussian_spectra(jnp.asarray(cls), shifts=shifts, ncorr=2, nthreads=1)
    gls_4 = lognormal.solve_gaussian_spectra(jnp.asarray(cls), shifts=shifts, ncorr=2, nthreads=4)
    np.testing.assert_allclose(np.asarray(gls_4), np.asarray(gls_1), rtol=1e-14, atol=1e-16)
    np.testing.assert_array_equal(np.asarray(gls_4[2, 0]), np.zeros(lmax + 1))

    # Traced / differentiable path with nthreads > 1 must still differentiate cleanly
    def loss_fn(c):
        g = lognormal.solve_gaussian_spectra(c, shifts=shifts, ncorr=1, nthreads=4)
        return jnp.sum(g * g)

    grad_4 = jax.jit(jax.grad(loss_fn))(jnp.asarray(cls))
    grad_1 = jax.jit(jax.grad(lambda c: jnp.sum(lognormal.solve_gaussian_spectra(c, shifts=shifts, ncorr=1, nthreads=1) ** 2)))(jnp.asarray(cls))
    np.testing.assert_allclose(np.asarray(grad_4), np.asarray(grad_1), rtol=1e-12, atol=1e-15)
