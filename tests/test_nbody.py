"""Tests for the 2LPT and particle-mesh lightcone shells."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from narcissus.cosmology import theory
from narcissus.fields import nbody

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.3, omega_b=0.045, h=0.7, n_s=0.96, sigma_8=0.8, A_s=None, m_nu=0.0)


def _toy_pk():
    k = np.logspace(-4, 2, 400)
    return k, 2e4 * k / (1.0 + (k / 0.02) ** 2) ** 1.4


@pytest.mark.parametrize("nside", [4, 16, 64])
def test_healpix_interp_weights_match_healpy(nside):
    rng = np.random.default_rng(nside)
    theta = np.arccos(rng.uniform(-1, 1, 500))
    phi = rng.uniform(0, 2 * np.pi, 500)
    theta = np.concatenate([theta, [1e-4, np.pi - 1e-4, 0.5 * np.pi]])
    phi = np.concatenate([phi, [0.1, 6.2, 0.0]])
    pix, w = nbody.healpix_interp_weights(jnp.asarray(theta), jnp.asarray(phi), nside)
    hpix, hw = hp.get_interp_weights(nside, theta, phi)
    npix = 12 * nside**2
    rows = np.repeat(np.arange(len(theta)), 4)
    ours = np.zeros((len(theta), npix))
    ref = np.zeros((len(theta), npix))
    np.add.at(ours, (rows, np.asarray(pix).ravel()), np.asarray(w).ravel())
    np.add.at(ref, (rows, hpix.T.ravel()), hw.T.ravel())
    np.testing.assert_allclose(ours, ref, atol=1e-9)


def test_background_matches_theory():
    bg = nbody.background(COSMO)
    z = jnp.asarray([0.0, 0.5, 1.0, 2.0, 5.0])
    a = 1.0 / (1.0 + z)
    d1 = bg.at(bg.d1, a)
    # Exact LCDM growth: D(a) proportional to E(a) * integral_0^a da' / (a' E(a'))^3.
    e = lambda x: np.sqrt(0.3 / x**3 + 0.7)  # noqa: E731
    growth = [e(x) * quad(lambda y: (y * e(y)) ** -3, 0, x, epsabs=0, epsrel=1e-12)[0] for x in np.asarray(a)]
    np.testing.assert_allclose(d1, np.asarray(growth) / growth[0], rtol=1e-6)
    # theory's distance includes radiation (about 1e-4 at z = 5).
    chi = bg.at(bg.chi, a)
    np.testing.assert_allclose(chi, theory.comoving_distance(COSMO, z), rtol=5e-4, atol=1e-6)
    # Second-order growth: D2 ~ -3/7 Omega_m(a)^(-1/143) D1^2 (Bouchet et al. 1995).
    om_a = 0.3 * (1 + z) ** 3 / (0.3 * (1 + z) ** 3 + 0.7)
    np.testing.assert_allclose(bg.at(bg.d2, a), -3 / 7 * om_a ** (-1 / 143) * d1**2, rtol=3e-3)
    np.testing.assert_allclose(bg.a_of_chi(chi[1:]), a[1:], rtol=1e-6)


def test_lpt_two_plane_waves():
    n, box = 32, 100.0
    kf = 2 * np.pi / box
    g = np.arange(n) * box / n
    xx, yy, _ = np.meshgrid(g, g, g, indexing="ij")
    amp_a, amp_b, m = 0.3, 0.2, 2
    k = m * kf
    delta = amp_a * np.cos(k * xx) + amp_b * np.cos(k * yy)
    psi1, psi2 = nbody.lpt(jnp.asarray(delta), box)
    # psi1 = -grad(phi1) with phi1 = -delta / k^2.
    np.testing.assert_allclose(psi1[..., 0], -amp_a * np.sin(k * xx) / k, atol=1e-12)
    np.testing.assert_allclose(psi1[..., 1], -amp_b * np.sin(k * yy) / k, atol=1e-12)
    # 2LPT source = phi1_xx phi1_yy = amp_a amp_b cos(k x) cos(k y); phi2 = -source / (2 k^2).
    np.testing.assert_allclose(psi2[..., 0], amp_a * amp_b * np.sin(k * xx) * np.cos(k * yy) / (2 * k), atol=1e-12)
    np.testing.assert_allclose(psi2[..., 1], amp_a * amp_b * np.cos(k * xx) * np.sin(k * yy) / (2 * k), atol=1e-12)
    np.testing.assert_allclose(psi2[..., 2], 0.0, atol=1e-12)


def test_linear_field_power():
    n, box = 64, 500.0
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(1), (n, n, n))
    delta = np.asarray(nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk)))
    dk = np.fft.rfftn(delta) * (box / n) ** 3
    kf = 2 * np.pi / box
    kx = np.fft.fftfreq(n, 1 / n) * kf
    kz = np.fft.rfftfreq(n, 1 / n) * kf
    kk = np.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)
    sel = (kk > 0.05) & (kk < 0.2)
    measured = np.mean(np.abs(dk[sel]) ** 2) / box**3
    expected = np.mean(np.interp(kk[sel], k, pk))
    assert abs(measured / expected - 1) < 0.03


def test_pm_reproduces_linear_growth():
    """FastPM step factors keep the large-scale displacement at D1(a) psi1 for few steps."""
    n, box = 64, 4000.0
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(2), (n, n, n))
    delta = 1e-3 * nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
    x, _ = nbody.pm_particles(COSMO, delta, box_size=box, a_final=1.0, a_init=0.1, n_steps=3, mesh_factor=2)
    psi1, _ = nbody.lpt(delta, box)
    q = np.stack(np.meshgrid(*[np.arange(n) * box / n] * 3, indexing="ij"), -1).reshape(-1, 3)
    # Compare at the fundamental mode, where the mesh window and lattice discreteness,
    # both of order (k / k_Nyquist)^2, bias the particle-mesh force by less than 1e-3.
    disp_k = np.fft.rfftn((np.asarray(x) - q).reshape(n, n, n, 3), axes=(0, 1, 2))
    psi_k = np.fft.rfftn(np.asarray(psi1), axes=(0, 1, 2))
    m = np.fft.fftfreq(n, 1 / n)
    mm = np.sqrt(m[:, None, None] ** 2 + m[None, :, None] ** 2 + np.fft.rfftfreq(n, 1 / n)[None, None, :] ** 2)
    sel = (mm > 0) & (mm < 1.1)
    rel = np.linalg.norm(disp_k[sel] - psi_k[sel]) / np.linalg.norm(psi_k[sel])
    assert rel < 3e-3


def _small_lightcone(steps):
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(3), (n, n, n))
    edges = np.array([100.0, 300.0, 600.0])

    def shells(latents, omega_m):
        cosmo = theory.Cosmology(omega_m=omega_m, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
        if steps is None:
            return nbody.lpt_shells(cosmo, delta, box_size=box, chi_edges=edges, nside=nside, n_blocks=2, margin=40.0)
        return nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=edges, nside=nside, n_steps_init=steps,
                               mesh_factor=1, n_blocks=2, margin=40.0)

    return latents, shells


@pytest.mark.parametrize("steps", [None, 2])
def test_shells_mass_and_gradients(steps):
    latents, shells = _small_lightcone(steps)
    out = shells(latents, 0.3)
    assert out.shape == (2, 12 * 8**2)
    # Counts are normalised by the mean density: shell means vanish up to lattice discreteness.
    assert np.all(np.abs(np.asarray(out).mean(axis=1)) < 0.03)
    assert np.std(np.asarray(out)) > 0.05

    weights = jax.random.normal(jax.random.key(4), out.shape)
    loss = lambda lat, om: jnp.sum(weights * shells(lat, om))  # noqa: E731
    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(5), latents.shape)
    eps = 1e-4
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=2e-2)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=2e-2)


def test_pm_particles_gradient():
    """Reverse mode through the reversible integrator matches finite differences."""
    n, box = 16, 300.0
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(6), (n, n, n))
    weights = jax.random.normal(jax.random.key(7), (n**3, 3))

    def loss(lat, om):
        cosmo = theory.Cosmology(omega_m=om, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(lat, box, jnp.asarray(k), jnp.asarray(pk))
        x, p = nbody.pm_particles(cosmo, delta, box_size=box, n_steps=5, mesh_factor=1)
        return jnp.sum(weights * x) + 1e-3 * jnp.sum(weights * p)

    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(8), latents.shape)
    eps = 1e-5
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=1e-4)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=1e-4)


def test_pm_force_adjoint():
    """The hand-written force adjoint agrees with finite differences of the force."""
    n_mesh, box = 16, 100.0
    x = jax.random.uniform(jax.random.key(9), (500, 3), maxval=box)
    w = jax.random.normal(jax.random.key(10), (500, 3))
    loss = lambda x: jnp.sum(w * nbody._pm_force(x, n_mesh, box))  # noqa: E731
    g = jax.grad(loss)(x)
    d = jax.random.normal(jax.random.key(11), x.shape)
    eps = 1e-6
    fd = (loss(x + eps * d) - loss(x - eps * d)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g, d), fd, rtol=1e-6)


def test_lagrangian_fields_plane_wave():
    """Tidal tensor, its square and the Laplacian of one plane wave, against the analytic values."""
    n, box = 16, 100.0
    k = 2 * 2 * np.pi / box
    g = np.arange(n) * box / n
    xx = np.meshgrid(g, g, g, indexing="ij")[0]
    delta = 0.1 * np.cos(k * xx)
    f = np.asarray(nbody.lagrangian_fields(jnp.asarray(delta), box))
    np.testing.assert_allclose(f[..., 0], delta, atol=1e-12)
    np.testing.assert_allclose(f[..., 3], -k**2 * delta, atol=1e-12)
    np.testing.assert_allclose(f[..., 4], 2 / 3 * delta, atol=1e-12)  # s_xx
    np.testing.assert_allclose(f[..., 5], -1 / 3 * delta, atol=1e-12)  # s_yy
    np.testing.assert_allclose(f[..., 6:], 0.0, atol=1e-12)
    s2 = (4 / 9 + 1 / 9 + 1 / 9) * delta**2
    np.testing.assert_allclose(f[..., 2], s2 - s2.mean(), atol=1e-12)


@pytest.mark.parametrize("steps", [None, 2])
def test_operator_shells_and_gradients(steps):
    """The "1" basis shell is the matter shell, and gradients through every operator match finite differences."""
    n, box, nside = 16, 400.0, 8
    k, pk = _toy_pk()
    latents = jax.random.normal(jax.random.key(3), (n, n, n))
    edges = np.array([100.0, 300.0, 600.0])
    ops = nbody.SCALAR_OPERATORS + nbody.SPIN2_OPERATORS

    def shells(latents, omega_m, operators):
        cosmo = theory.Cosmology(omega_m=omega_m, h=0.7, sigma_8=0.8, A_s=None, m_nu=0.0)
        delta = nbody.linear_field(latents, box, jnp.asarray(k), jnp.asarray(pk))
        kw = dict(box_size=box, chi_edges=edges, nside=nside, n_blocks=2, margin=40.0, operators=operators)
        if steps is None:
            return nbody.lpt_shells(cosmo, delta, **kw)
        return nbody.pm_shells(cosmo, delta, n_steps_init=steps, mesh_factor=1, **kw)

    basis = shells(latents, 0.3, ops)
    np.testing.assert_allclose(basis["1"] - 1.0, shells(latents, 0.3, None), atol=1e-6)
    assert basis["s"].shape == (2, 2, 12 * nside**2)
    weights = {o: jax.random.normal(jax.random.key(20 + i), v.shape) for i, (o, v) in enumerate(basis.items())}
    loss = lambda lat, om: sum(jnp.sum(weights[o] * v) for o, v in shells(lat, om, ops).items())  # noqa: E731
    g_lat, g_om = jax.grad(loss, argnums=(0, 1))(latents, 0.3)
    direction = jax.random.normal(jax.random.key(5), latents.shape)
    eps = 1e-4
    fd = (loss(latents + eps * direction, 0.3) - loss(latents - eps * direction, 0.3)) / (2 * eps)
    np.testing.assert_allclose(jnp.vdot(g_lat, direction), fd, rtol=2e-2)
    fd_om = (loss(latents, 0.3 + eps) - loss(latents, 0.3 - eps)) / (2 * eps)
    np.testing.assert_allclose(g_om, fd_om, rtol=2e-2)
