"""Unit and float64 autodiff/FD gradient tests for `narcissus.beyond2pt`."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus import beyond2pt, lensing, sht


def _fd_grad_1d(fn, x0: float, eps: float = 1e-6) -> float:
    return float((fn(x0 + eps) - fn(x0 - eps)) / (2.0 * eps))


def test_soft_histogram_converges_and_differentiates() -> None:
    rng = np.random.default_rng(42)
    vals = jnp.asarray(rng.normal(0.0, 1.0, size=2000), dtype=jnp.float64)
    edges = jnp.array([-3.0, -1.5, -0.5, 0.5, 1.5, 3.0], dtype=jnp.float64)

    hard, _ = np.histogram(np.asarray(vals), bins=np.asarray(edges))
    soft_sharp = np.asarray(beyond2pt.soft_histogram(vals, edges, bandwidth=1e-3))
    np.testing.assert_allclose(soft_sharp, hard, atol=2.0)

    # Autodiff vs finite differences for scale parameter `a`
    weights = jnp.arange(1, 6, dtype=jnp.float64)

    def loss(a):
        return jnp.sum(weights * beyond2pt.soft_histogram(a * vals, edges, bandwidth=0.2))

    g_ad = float(jax.grad(loss)(1.0))
    g_fd = _fd_grad_1d(loss, 1.0)
    assert np.isclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)


def test_soft_peaks_match_hard_oracle_and_differentiate() -> None:
    nside = 16
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(7)
    # Hemisphere mask
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    fp = np.flatnonzero(theta < np.pi / 2.0)
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp)
    assert int_pix.size > 0
    assert nbrs.shape == (int_pix.size, 8)

    field = jnp.asarray(rng.normal(0.0, 1.0, size=npix), dtype=jnp.float64)
    edges = jnp.array([-1.0, 0.0, 1.0, 2.0, 4.0], dtype=jnp.float64)

    hard = beyond2pt.hard_peak_counts(field, int_pix, nbrs, edges, sigma_ref=1.0)
    soft_sharp = np.asarray(
        beyond2pt.soft_peak_counts(
            field, int_pix, nbrs, edges, sigma_ref=1.0, temperature=1e-3, bandwidth=1e-3
        )
    )
    np.testing.assert_allclose(soft_sharp, hard, atol=2.0)

    # Autodiff vs FD on smooth peak counts
    w = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)

    def loss(a):
        pc = beyond2pt.soft_peak_counts(
            a * field, int_pix, nbrs, edges, sigma_ref=1.0, temperature=0.1, bandwidth=0.2
        )
        return jnp.sum(w * pc)

    g_ad = float(jax.grad(loss)(1.0))
    g_fd = _fd_grad_1d(loss, 1.0)
    assert np.isclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)


def test_one_point_moments_and_pdf_differentiate() -> None:
    rng = np.random.default_rng(123)
    raw = rng.normal(0.0, 1.0, size=4096)
    # Non-Gaussian shifted lognormal sample
    field = jnp.asarray(np.exp(0.35 * raw) - np.exp(0.5 * 0.35**2), dtype=jnp.float64)
    pix = np.arange(field.size, dtype=np.int32)

    mom = np.asarray(beyond2pt.one_point_moments(field, pix))
    assert abs(mom[0]) < 0.05
    assert mom[1] > 0.1
    assert mom[2] > 0.5  # positive skewness
    assert mom[3] > 0.5  # positive excess kurtosis

    edges = jnp.array([-3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 5.0], dtype=jnp.float64)
    w_m = jnp.array([0.5, 1.0, 1.5, 2.0], dtype=jnp.float64)
    w_p = jnp.arange(1, 7, dtype=jnp.float64)

    def loss(a):
        m = beyond2pt.one_point_moments(a * field + 0.05 * a * a * field**2, pix)
        p = beyond2pt.one_point_pdf(a * field, pix, edges, sigma_ref=0.4, bandwidth=0.2)
        return jnp.sum(w_m * m) + jnp.sum(w_p * p)

    g_ad = float(jax.grad(loss)(1.0))
    g_fd = _fd_grad_1d(loss, 1.0)
    assert np.isclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)


def test_shear_to_kappa_e_roundtrip() -> None:
    nside = 32
    lmax = 32
    rng = np.random.default_rng(99)
    # Band-limited kappa map with ell >= 2
    ell_idx, _ = hp.Alm.getlm(lmax)
    alm_in = rng.normal(0.0, 1.0, size=ell_idx.size) + 1j * rng.normal(0.0, 1.0, size=ell_idx.size)
    alm_in[ell_idx < 2] = 0.0
    # Ensure m=0 is real
    _, m_idx = hp.Alm.getlm(lmax)
    alm_in[m_idx == 0] = np.real(alm_in[m_idx == 0])

    kappa_true = sht.alm2map(jnp.asarray(alm_in), nside=nside, lmax=lmax, spin=0)
    shear_alm = lensing.kappa_alm_to_shear_alm(jnp.asarray(alm_in), lmax=lmax)
    qu = sht.alm2map(shear_alm, nside=nside, lmax=lmax, spin=2)
    kappa_rec = beyond2pt.shear_to_kappa_e(qu[0], qu[1], nside=nside, lmax=lmax)

    np.testing.assert_allclose(np.asarray(kappa_rec), np.asarray(kappa_true), rtol=1e-4, atol=1e-5)


def test_spherical_scattering_and_summary_autodiff_and_nongaussianity() -> None:
    nside = 16
    lmax = 32
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(11)

    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask_np = (theta < 0.7 * np.pi).astype(np.float64)
    fp = np.flatnonzero(mask_np > 0.5)
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp)
    mask = jnp.asarray(mask_np, dtype=jnp.float64)

    # Build a smooth Gaussian field and a matched-variance lognormal field
    g_raw = jnp.asarray(rng.normal(0.0, 1.0, size=npix), dtype=jnp.float64)
    g_smooth = beyond2pt.smooth_healpix_map(
        g_raw, nside=nside, lmax=lmax, beam=beyond2pt.gaussian_beam(lmax, 180.0)
    )
    g_smooth = g_smooth / jnp.std(g_smooth[int_pix])
    ln_field = jnp.exp(0.6 * g_smooth) - jnp.mean(jnp.exp(0.6 * g_smooth))
    ln_field = ln_field / jnp.std(ln_field[int_pix])

    scales = (120.0, 240.0, 480.0)
    ell_edges = (4, 10, 18, 28)

    sum_g = beyond2pt.beyond2pt_summary(
        g_smooth,
        nside=nside,
        lmax=lmax,
        interior_pixels=int_pix,
        neighbor_indices=nbrs,
        mask=mask,
        theta_scales_arcmin=scales,
        ell_edges=ell_edges,
        sigma_refs=(0.4, 0.4, 0.4),
    )
    sum_ln = beyond2pt.beyond2pt_summary(
        ln_field,
        nside=nside,
        lmax=lmax,
        interior_pixels=int_pix,
        neighbor_indices=nbrs,
        mask=mask,
        theta_scales_arcmin=scales,
        ell_edges=ell_edges,
        sigma_refs=(0.4, 0.4, 0.4),
    )

    # Lognormal field has higher skewness than Gaussian field at fine scale
    assert float(sum_ln.moments[0, 2]) > float(sum_g.moments[0, 2]) + 0.2
    # S1 and S2 are strictly positive and finite
    assert np.all(np.isfinite(np.asarray(sum_ln.as_vector())))
    assert np.all(np.asarray(sum_ln.st_s1) > 0.0)
    assert np.all(np.asarray(sum_ln.st_s2) > 0.0)

    # Mass-sheet (monopole) invariance of aperture-mass filter on full sky
    b_map = beyond2pt.aperture_mass_beam(lmax, 180.0)
    assert float(b_map[0]) == pytest.approx(0.0, abs=1e-15)

    # End-to-end float64 autodiff vs central finite differences through full Beyond2ptSummary
    vec_len = int(sum_ln.as_vector().size)
    w_vec = jnp.linspace(0.5, 1.5, vec_len, dtype=jnp.float64)

    def total_loss(a):
        s = beyond2pt.beyond2pt_summary(
            a * ln_field,
            nside=nside,
            lmax=lmax,
            interior_pixels=int_pix,
            neighbor_indices=nbrs,
            mask=mask,
            theta_scales_arcmin=scales,
            ell_edges=ell_edges,
            sigma_refs=(0.4, 0.4, 0.4),
        )
        return jnp.sum(w_vec * s.as_vector())

    g_ad = float(jax.grad(total_loss)(1.0))
    g_fd = _fd_grad_1d(total_loss, 1.0, eps=1e-6)
    assert np.isclose(g_ad, g_fd, rtol=1e-5, atol=1e-7)


def test_flat_sky_scattering_transform_autodiff() -> None:
    rng = np.random.default_rng(314)
    patch = jnp.asarray(rng.normal(0.0, 1.0, size=(32, 32)), dtype=jnp.float64)
    bank = beyond2pt.flat_sky_morlet_bank(32, 32, n_scales=3, n_orientations=4)

    s1, s2 = beyond2pt.flat_sky_scattering_transform(patch, wavelet_bank=bank)
    assert s1.shape == (3,)
    assert s2.shape == (3,)
    assert np.all(np.asarray(s1) > 0.0)
    assert np.all(np.asarray(s2) > 0.0)

    def loss(a):
        a_s1, a_s2 = beyond2pt.flat_sky_scattering_transform(
            a * patch + 0.1 * a * a * (patch**2 - 1.0), wavelet_bank=bank
        )
        return jnp.sum(a_s1) + 2.0 * jnp.sum(a_s2)

    g_ad = float(jax.grad(loss)(1.0))
    g_fd = _fd_grad_1d(loss, 1.0)
    assert np.isclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)
