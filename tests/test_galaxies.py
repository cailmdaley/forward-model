"""Unit tests for narcissus.galaxies."""

from __future__ import annotations

import ducc0
import glass
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus import galaxies, lensing, lognormal, sht, theory

jax.config.update("jax_enable_x64", True)


def test_healpix_subpixel_roundtrip_and_uniformity():
    nside = 32
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    rng = np.random.default_rng(123)
    ipix = np.repeat(np.arange(npix, dtype=np.int64), 4)
    ra, dec = galaxies._healpix_pix_rand_radec(nside, ipix, rng)
    theta = np.radians(90.0 - dec)
    phi = np.radians(ra)
    pix_back = hb.ang2pix(np.column_stack([theta, phi]))
    assert np.array_equal(pix_back, ipix)
    # Check uniform cos(theta) and ra moments
    assert abs(np.mean(np.sin(np.radians(dec)))) < 5e-3
    assert abs(np.mean(ra) - 180.0) < 1.5


def test_sample_redshifts_exact_moments():
    # Triangular window on [0.2, 0.5, 0.9]: exact mean = (0.2 + 0.5 + 0.9)/3
    z_grid = np.array([0.2, 0.5, 0.9])
    nz = np.array([0.0, 1.0, 0.0])
    key = jax.random.key(7)
    z_draw = galaxies.sample_redshifts(200_000, z_grid, nz, key)
    assert np.all((z_draw >= 0.2) & (z_draw <= 0.9))
    mean_exact = (0.2 + 0.5 + 0.9) / 3.0
    var_exact = (0.2**2 + 0.5**2 + 0.9**2 - 0.2 * 0.5 - 0.2 * 0.9 - 0.5 * 0.9) / 18.0
    assert abs(np.mean(z_draw) - mean_exact) < 5.0 * np.sqrt(var_exact / len(z_draw))
    assert abs(np.var(z_draw) - var_exact) < 5e-4


def test_restrict_and_effective_bias_match_glass():
    zb = np.linspace(0.0, 1.2, 7)
    shells = theory.linear_windows(zb)
    z = np.linspace(0.0, 1.5, 300)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.2) ** 2)
    bz = 1.0 + 0.8 * z

    for sh in shells:
        gw = glass.RadialWindow(np.asarray(sh.za), np.asarray(sh.wa), float(sh.zeff))
        zg, fg = glass.restrict(z, nz, gw)
        zn, fn = galaxies.restrict_nz(z, nz, sh)
        assert np.allclose(np.trapezoid(fn, zn), np.trapezoid(fg, zg), rtol=1e-12, atol=1e-14)
        b_glass = float(glass.effective_bias(z, bz, gw))
        b_narc = galaxies.effective_bias(z, bz, sh)
        assert np.isclose(b_narc, b_glass, rtol=1e-12, atol=1e-14)


def test_sample_galaxies_determinism_and_visibility():
    nside = 32
    npix = 12 * nside * nside
    zb = np.array([0.0, 0.3, 0.6, 0.9, 1.2])
    shells = theory.linear_windows(zb)
    deltas = np.zeros((len(shells), npix), dtype=np.float64)
    z = np.linspace(0.0, 1.2, 200)
    nz = np.exp(-0.5 * ((z - 0.6) / 0.15) ** 2)

    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = hb.pix2ang(np.arange(npix, dtype=np.int64))
    vis = (ang[:, 0] < np.radians(60.0)).astype(np.float64)

    key = jax.random.key(42)
    cat1 = galaxies.sample_galaxies(deltas, shells, z, nz, ngal=0.05, key=key, visibility=vis)
    cat2 = galaxies.sample_galaxies(deltas, shells, z, nz, ngal=0.05, key=key, visibility=vis)
    assert np.array_equal(cat1.ra, cat2.ra)
    assert np.array_equal(cat1.dec, cat2.dec)
    assert np.array_equal(cat1.z, cat2.z)
    assert np.array_equal(cat1.shell_counts, cat2.shell_counts)

    # Every galaxy must lie inside the northern cap visibility mask
    theta = np.radians(90.0 - cat1.dec)
    pix = hb.ang2pix(np.column_stack([theta, np.radians(cat1.ra)]))
    assert np.all(vis[pix] > 0.5)
    # Total count close to expected ngal * f_sky * ARCMIN2_SPHERE
    f_sky = float(np.mean(vis))
    n_exp = 0.05 * f_sky * galaxies.ARCMIN2_SPHERE
    assert abs(cat1.size - n_exp) < 5.0 * np.sqrt(n_exp)


def test_sample_galaxies_clustering_and_magnification():
    nside = 64
    lmax = 96
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    zb = theory.distance_grid(cosmo, 0.0, 1.2, num=5)
    shells = theory.linear_windows(zb)
    cls = theory.shell_cls(cosmo, shells, lmax=lmax)

    latents = jax.random.normal(jax.random.key(10), (len(shells), 2 * sht.nalm(lmax) - (lmax + 1)))
    deltas = np.asarray(lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=3))

    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    h_over_h0 = theory.hubble_e(cosmo, z_eff)
    kappa = np.asarray(
        lensing.born_convergence(jnp.asarray(deltas), z_eff, w_lens, chi, h_over_h0, cosmo.omega_m)
    )

    # Foreground sample in shell 0, background sample in shell 3 with strong positive magnification
    b_fg = 1.6
    alpha_bg = 3.0  # C_mag = 2*(3 - 1) = +4
    ngal = 0.25
    ra_fg, dec_fg = galaxies.sample_positions_from_delta(
        deltas[0], ngal, jax.random.key(11), bias=b_fg, bias_model="loglinear"
    )
    # Background sample in shell 3 with strong positive magnification:
    # Subtract the overlapping-shell intrinsic clustering b_bg * deltas[3] so only
    # the magnification response 2*(alpha_bg - 1) * kappa[3] remains.
    b_bg = 1.2
    ra_bg, dec_bg = galaxies.sample_positions_from_delta(
        deltas[3],
        ngal,
        jax.random.key(12),
        bias=b_bg,
        bias_model="linear",
        kappa=kappa[3],
        mag_alpha=alpha_bg,
    )

    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    pix_fg = hb.ang2pix(np.column_stack([np.radians(90.0 - dec_fg), np.radians(ra_fg)]))
    pix_bg = hb.ang2pix(np.column_stack([np.radians(90.0 - dec_bg), np.radians(ra_bg)]))
    m_fg = np.bincount(pix_fg, minlength=npix).astype(np.float64)
    m_bg = np.bincount(pix_bg, minlength=npix).astype(np.float64)
    d_fg = m_fg / np.mean(m_fg) - 1.0
    d_bg = m_bg / np.mean(m_bg) - 1.0

    # Cross-correlate galaxy maps with underlying delta[0] and kappa[3]
    b_meas = float(np.mean(d_fg * deltas[0]) / np.mean(deltas[0] ** 2))
    assert abs(b_meas - b_fg) < 0.15

    c_mag_meas = float(np.mean((d_bg - b_bg * deltas[3]) * kappa[3]) / np.mean(kappa[3] ** 2))
    c_mag_true = 2.0 * (alpha_bg - 1.0)
    assert abs(c_mag_meas - c_mag_true) < 0.4


def test_sample_uniform_randoms():
    ra, dec, z = galaxies.sample_uniform_randoms(
        0.02, jax.random.key(99), z_nz=np.array([0.1, 0.5, 0.9]), nz=np.array([0.0, 1.0, 0.0])
    )
    assert ra.shape == dec.shape == z.shape
    assert ra.size > 1000
    assert np.all((ra >= 0.0) & (ra < 360.0))
    assert np.all((dec >= -90.0) & (dec <= 90.0))
    assert np.all((z >= 0.1) & (z <= 0.9))
