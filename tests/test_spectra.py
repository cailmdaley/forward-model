"""Tests for tomographic angular power spectra and their real-space transforms (`narcissus.spectra`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import eval_jacobi, eval_legendre, lpmv, spherical_jn

from narcissus import spectra, theory

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(m_nu=0.0)
Z = np.linspace(0.0, 3.0, 301)
NZ_LENS = np.exp(-0.5 * ((Z - 0.5) / 0.05) ** 2)[None]
NZ_SRC = np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2)[None]


def _pk_lin(cosmo, k, z):
    return theory.linear_matter_power(cosmo, k, z)


def _pk_nl(cosmo, k, z):
    return theory.nonlinear_matter_power(cosmo, k, z)


def _tracers(**kw):
    return [
        spectra.NumberCounts(Z, NZ_LENS, bias=1.5, rsd=True, magnification_slope=0.6, **kw),
        spectra.WeakLensing(Z, NZ_SRC, ia_amplitude=1.0),
        spectra.CMBLensing(),
    ]


def _bessel(ell, x, der):
    j = spherical_jn(ell, x)
    if der == 0:
        return j
    if der == -1:
        return j / x**2
    return -2.0 / x * spherical_jn(ell, x, derivative=True) - (1.0 - ell * (ell + 1) / x**2) * j


def test_nonlimber_matches_brute_force_projection():
    """With a separable linear spectrum the FFTLog path is the exact projection."""
    ells = np.array([2, 10, 40])
    cl = np.asarray(spectra.angular_cls(COSMO, _tracers(), ells, _pk_lin, pk_lin_fn=_pk_lin, ell_limber=100))

    bg = spectra._background(COSMO, spectra._z_grid(4.0, 801, spectra.Z_CMB))
    tables = spectra._kernel_tables(_tracers(), bg)
    chi = np.linspace(0.5, 14500.0, 14500)
    k = np.geomspace(1e-5, 0.6, 2000)
    p0 = np.asarray(_pk_lin(COSMO, jnp.asarray(k), 0.0))
    for il, ell in enumerate(ells):
        transfer = np.zeros((3, k.size))
        for name, table in tables.items():
            f = np.stack([np.asarray(spectra._interp_cubic(chi, bg.chi, row * bg.growth)) for row in table])
            factor = spectra._ell_factor(name, np.array([ell]))[0]
            for i0 in range(0, k.size, 500):
                j = _bessel(ell, np.outer(k[i0 : i0 + 500], chi), spectra._DER[name])
                transfer[:, i0 : i0 + 500] += factor * (f @ j.T) * (chi[1] - chi[0])
        ref = (2.0 / np.pi) * np.trapezoid(k**2 * p0 * transfer[:, None] * transfer[None], k, axis=-1)
        scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
        assert np.all(np.abs(cl[:, :, il] - ref) <= 2e-3 * np.abs(ref) + 1e-3 * scale), (ell, cl[:, :, il] / ref - 1)


def test_limber_converges_to_exact_at_high_ell():
    ells = np.array([150, 200])
    exact = spectra.angular_cls(COSMO, _tracers(), ells, _pk_lin, pk_lin_fn=_pk_lin, ell_limber=300)
    limber = spectra.angular_cls(COSMO, _tracers(), ells, _pk_lin)
    np.testing.assert_allclose(limber, exact, rtol=2e-2)


def test_spectra_symmetric_and_shaped():
    ells = np.arange(2, 60)
    cl = np.asarray(spectra.angular_cls(COSMO, _tracers(), ells, _pk_nl, pk_lin_fn=_pk_lin))
    assert cl.shape == (3, 3, ells.size)
    np.testing.assert_allclose(cl, np.swapaxes(cl, 0, 1), rtol=1e-12)
    assert np.all(np.diagonal(cl, axis1=0, axis2=1) > 0)


def test_node_interpolation_matches_direct_evaluation():
    ells = np.arange(2, 3001)
    dense = np.asarray(spectra.angular_cls(COSMO, _tracers(), ells, _pk_nl))
    pick = np.array([2, 7, 33, 101, 517, 1234, 2999])
    direct = np.asarray(spectra.angular_cls(COSMO, _tracers(), pick, _pk_nl))
    np.testing.assert_allclose(dense[:, :, pick - 2], direct, rtol=2e-4)


def test_lensing_efficiency_of_a_single_source_plane():
    """A delta-function n(z) gives q = 3/2 Om (H0/c)^2 chi (chi_s - chi) / (a chi_s)."""
    z = np.linspace(0.0, 3.0, 3001)
    zs = 1.2
    nz = np.exp(-0.5 * ((z - zs) / 0.003) ** 2)[None]
    bg = spectra._background(COSMO, spectra._z_grid(3.0, 3001, None))
    q = np.asarray(spectra._lensing_efficiency(spectra._nz_on_grid(z, nz, bg.z), bg))[0]
    chi = np.asarray(bg.chi)
    chi_s = np.interp(zs, bg.z, chi)
    ref = np.asarray(bg.lens) * (1.0 + bg.z) * chi * np.clip(chi_s - chi, 0.0, None) / chi_s
    sel = bg.z < 1.1
    np.testing.assert_allclose(q[sel], ref[sel], rtol=1e-3, atol=1e-3 * ref.max())


def test_gradients_match_finite_differences():
    ells = np.array([5, 50, 300])

    def model(om, bias, dz, a_ia):
        cosmo = theory.Cosmology(omega_m=om, m_nu=0.0)
        tracers = [
            spectra.NumberCounts(Z + dz, NZ_LENS, bias=bias, rsd=True),
            spectra.WeakLensing(Z, NZ_SRC, ia_amplitude=a_ia),
        ]
        return spectra.angular_cls(cosmo, tracers, ells, _pk_nl, pk_lin_fn=_pk_lin)

    args = (0.31, 1.5, 0.02, 0.8)
    reference = model(*args)

    def total(*a):
        return jnp.sum(model(*a) / reference)

    grads = jax.grad(total, argnums=(0, 1, 2, 3))(*args)
    for i, step in enumerate([1e-4, 1e-4, 1e-4, 1e-4]):
        up = list(args)
        dn = list(args)
        up[i] += step
        dn[i] -= step
        fd = (total(*up) - total(*dn)) / (2 * step)
        np.testing.assert_allclose(grads[i], fd, rtol=2e-3, atol=1e-6)


def test_shift_stretch_nz_preserves_normalisation_and_moves_mean():
    out = np.asarray(spectra.shift_stretch_nz(Z, NZ_SRC, shift=0.05, stretch=1.2))
    norm = np.trapezoid(out, Z, axis=-1)
    mean = np.trapezoid(out * Z, Z, axis=-1) / norm
    mean0 = np.trapezoid(NZ_SRC * Z, Z, axis=-1) / np.trapezoid(NZ_SRC, Z, axis=-1)
    np.testing.assert_allclose(norm, np.trapezoid(NZ_SRC, Z, axis=-1), rtol=1e-3)
    np.testing.assert_allclose(mean, mean0 + 0.05, atol=1e-3)


def test_correlation_matrices_match_closed_forms():
    edges = np.array([0.1, 0.5, 2.0])
    lmax = 400
    x = np.cos(np.radians(edges))
    ell = np.arange(lmax + 1)

    # w(theta): exact bin average of P_ell over d cos(theta)
    m_w = spectra._correlation_matrix(tuple(edges), lmax, "w")
    antiderivative = np.array([eval_legendre(ell + 1, xx) - eval_legendre(np.abs(ell - 1), xx) for xx in x])
    antiderivative /= 2 * ell + 1
    antiderivative[:, 0] = x  # the antiderivative of P_0 is x
    average = (antiderivative[:-1] - antiderivative[1:]) / (x[:-1] - x[1:])[:, None]
    ref = (2 * ell + 1) / (4 * np.pi) * average
    np.testing.assert_allclose(m_w, ref, rtol=1e-8, atol=1e-12)

    # d^ell_20 = sqrt((ell-2)! / (ell+2)!) P_ell^2 on a very narrow bin
    narrow = np.array([1.0, 1.0001])
    m_g = spectra._correlation_matrix(tuple(narrow), 60, "gamma_t")[0]
    xc = np.cos(np.radians(1.00005))
    l = np.arange(2, 61)
    d20 = np.sqrt(1.0 / ((l + 2.0) * (l + 1.0) * l * (l - 1.0))) * lpmv(2, l, xc)
    np.testing.assert_allclose(m_g[2:], (2 * l + 1) / (4 * np.pi) * d20, rtol=1e-4)

    # d^ell_{2, +-2} = ((1 +- x) / 2)^2 P^{(0, 4) or (4, 0)}_{ell - 2}(x), Jacobi polynomials
    for kind, (a, b), half in [("xi_plus", (0, 4), (1 + xc) / 2), ("xi_minus", (4, 0), (1 - xc) / 2)]:
        m = spectra._correlation_matrix(tuple(narrow), 60, kind)[0]
        d = half**2 * eval_jacobi(l - 2, a, b, xc)
        np.testing.assert_allclose(m[2:], (2 * l + 1) / (4 * np.pi) * d, rtol=1e-4, atol=1e-12)


def test_bandpower_windows_average_flat_spectrum():
    windows = spectra.bandpower_windows(np.array([2, 10, 50, 100]), 120)
    np.testing.assert_allclose(windows.sum(axis=1), 1.0)
    np.testing.assert_allclose(np.ones(121) @ windows.T, 1.0)
