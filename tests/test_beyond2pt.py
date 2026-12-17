"""Unit and float64 autodiff/FD gradient tests for `narcissus.beyond2pt`."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus import beyond2pt
from narcissus.fields import lensing, sht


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


def test_balrog_crowding_identity_bounds_and_autodiff() -> None:
    rng = np.random.default_rng(77)
    n_pix = 512
    g1 = jnp.asarray(rng.normal(0.0, 0.02, size=n_pix), dtype=jnp.float64)
    g2 = jnp.asarray(rng.normal(0.0, 0.02, size=n_pix), dtype=jnp.float64)
    n1 = jnp.asarray(rng.normal(0.0, 0.05, size=n_pix), dtype=jnp.float64)
    n2 = jnp.asarray(rng.normal(0.0, 0.05, size=n_pix), dtype=jnp.float64)
    proxy = jnp.asarray(rng.normal(0.0, 1.0, size=n_pix), dtype=jnp.float64)
    proxy = proxy.at[0].set(15.0).at[1].set(-15.0)

    # Exact identity at c_m = 0, c_n = 0
    e1_id, e2_id = beyond2pt.apply_balrog_crowding(
        g1, g2, n1, n2, proxy, beyond2pt.BalrogCrowdingParams(c_m=0.0, c_n=0.0), crowding_std=1.0
    )
    np.testing.assert_allclose(np.asarray(e1_id), np.asarray(g1 + n1), atol=1e-15)
    np.testing.assert_allclose(np.asarray(e2_id), np.asarray(g2 + n2), atol=1e-15)

    # Finite outputs and exact gradients even with extreme +-15 sigma spikes
    def loss(cm, cn):
        e1, e2 = beyond2pt.apply_balrog_crowding(
            g1, g2, n1, n2, proxy, beyond2pt.BalrogCrowdingParams(c_m=cm, c_n=cn), crowding_std=1.0
        )
        return jnp.sum(e1**2 + 1.5 * e2**2 + 0.2 * e1**3)

    cm0, cn0 = -0.015, 0.08
    g_cm_ad, g_cn_ad = jax.grad(loss, argnums=(0, 1))(cm0, cn0)
    g_cm_fd = _fd_grad_1d(lambda x: loss(x, cn0), cm0, eps=1e-6)
    g_cn_fd = _fd_grad_1d(lambda x: loss(cm0, x), cn0, eps=1e-6)
    assert np.isfinite(float(g_cm_ad)) and np.isfinite(float(g_cn_ad))
    assert np.isclose(float(g_cm_ad), g_cm_fd, rtol=1e-6, atol=1e-9)
    assert np.isclose(float(g_cn_ad), g_cn_fd, rtol=1e-6, atol=1e-9)


def test_nbody_tomographic_convergence_and_beyond2pt_autodiff() -> None:
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    nside = 16
    lmax = 32
    cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.80, A_s=None, m_nu=0.0)
    k = jnp.geomspace(1e-4, 10.0, 256)
    pk = theory.linear_matter_power(cosmo, k, 0.0)
    latents = jax.random.normal(jax.random.key(11), (16, 16, 16), dtype=jnp.float32)
    delta = nbody.linear_field(latents, 600.0, k, pk)
    chi_edges = np.linspace(100.0, 2500.0, 6)
    shells = nbody.lpt_shells(cosmo, delta, box_size=600.0, chi_edges=chi_edges, nside=nside, n_blocks=2)

    z_grid = np.linspace(0.05, 1.5, 80)
    nz_bins = np.stack(
        [
            np.exp(-0.5 * ((z_grid - 0.35) / 0.12) ** 2),
            np.exp(-0.5 * ((z_grid - 0.65) / 0.15) ** 2),
            np.exp(-0.5 * ((z_grid - 0.95) / 0.18) ** 2),
        ],
        axis=0,
    )

    kaps, delta_fg = beyond2pt.nbody_tomographic_convergence(
        cosmo, shells, chi_edges, z_grid, nz_bins, a_ia=0.5, a_bar=0.2, nside=nside, lmax=lmax
    )
    assert kaps.shape == (3, hp.nside2npix(nside))
    assert delta_fg.shape == (hp.nside2npix(nside),)
    assert np.all(np.isfinite(np.asarray(kaps)))
    assert np.all(np.isfinite(np.asarray(delta_fg)))

    # Tomographic beyond-2pt summary + Balrog crowding end-to-end autodiff
    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    fp = np.flatnonzero(theta < np.deg2rad(60.0))
    mask = jnp.asarray((theta < np.deg2rad(60.0)).astype(np.float64))
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp)
    del fp
    scales = (120.0, 240.0)
    ell_edges = (4, 12, 24, 32)
    sigma_refs = [[0.01, 0.008], [0.015, 0.012], [0.02, 0.015]]

    kaps64 = kaps.astype(jnp.float64)
    fg64 = delta_fg.astype(jnp.float64)
    rng = np.random.default_rng(123)
    noise_k = jnp.asarray(rng.normal(0.0, 0.005, size=kaps64.shape), dtype=jnp.float64)

    summ = beyond2pt.tomographic_beyond2pt_summary(
        kaps64,
        nside=nside,
        lmax=lmax,
        interior_pixels=int_pix,
        neighbor_indices=nbrs,
        mask=mask,
        theta_scales_arcmin=scales,
        ell_edges=ell_edges,
        sigma_refs=sigma_refs,
    )
    assert summ.cl_binned.shape == (6, 3)  # 3*(3+1)/2 = 6 pairs, 3 ell bins
    assert summ.peak_counts.shape == (3, 2, 6)
    assert summ.cross_moments.shape == (3, 2, 2)  # 3 cross pairs, 2 scales, 2 moments
    assert summ.cross_st_s1.shape == (3, 2)
    assert np.all(np.isfinite(np.asarray(summ.as_vector())))

    def crowding_loss(cm, cn):
        obs, _ = beyond2pt.apply_balrog_crowding(
            kaps64,
            jnp.zeros_like(kaps64),
            noise_k,
            jnp.zeros_like(kaps64),
            fg64[None, :],
            beyond2pt.BalrogCrowdingParams(c_m=cm, c_n=cn),
            crowding_std=1.0,
        )
        s = beyond2pt.tomographic_beyond2pt_summary(
            obs,
            nside=nside,
            lmax=lmax,
            interior_pixels=int_pix,
            neighbor_indices=nbrs,
            mask=mask,
            theta_scales_arcmin=scales,
            ell_edges=ell_edges,
            sigma_refs=sigma_refs,
        )
        return jnp.sum(s.as_vector())

    g_cm_ad, g_cn_ad = jax.grad(crowding_loss, argnums=(0, 1))(-0.015, 0.08)
    g_cm_fd = _fd_grad_1d(lambda x: crowding_loss(x, 0.08), -0.015, eps=1e-5)
    g_cn_fd = _fd_grad_1d(lambda x: crowding_loss(-0.015, x), 0.08, eps=1e-5)
    assert np.isclose(float(g_cm_ad), g_cm_fd, rtol=1e-4, atol=1e-7)
    assert np.isclose(float(g_cn_ad), g_cn_fd, rtol=1e-4, atol=1e-7)


def test_nbody_lens_3x2pt_and_fullshape_fisher_composition():
    """Verify differentiable nbody lens projection, 3x2pt spectra, and fullshape Fisher bridge."""
    from narcissus.cosmology import theory
    from narcissus.fields import nbody
    from narcissus.fullshape import joint

    nside = 16
    lmax = 32
    cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)
    k_lin = jnp.geomspace(1e-3, 10.0, 256)
    pk_lin = theory.linear_matter_power(cosmo, k_lin, 0.0)
    lat = jax.random.normal(jax.random.key(99), (16, 16, 16), dtype=jnp.float32)
    delta0 = nbody.linear_field(lat, 800.0, k_lin, pk_lin)
    chi_edges = np.linspace(200.0, 3400.0, 6)
    shells = nbody.lpt_shells(cosmo, delta0, box_size=800.0, chi_edges=chi_edges, nside=nside, n_blocks=2)

    z = np.linspace(0.05, 1.4, 80)
    nz_src = np.stack([np.exp(-0.5 * ((z - zc) / 0.14) ** 2) for zc in (0.45, 0.85)], axis=0)
    nz_lens = np.stack([np.exp(-0.5 * ((z - zc) / 0.07) ** 2) for zc in (0.30, 0.55)], axis=0)

    kaps, _ = beyond2pt.nbody_tomographic_convergence(cosmo, shells, chi_edges, z, nz_src, a_ia=0.5)
    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = jnp.asarray((theta < np.deg2rad(65.0)).astype(np.float64))

    def _loss_b1(b1_0):
        dgs = beyond2pt.nbody_lens_overdensity(
            cosmo, shells.astype(jnp.float64), chi_edges, z, nz_lens, b1=jnp.array([b1_0, 1.8])
        )
        cl_gg, cl_gk = beyond2pt.tomographic_3x2pt_spectra(
            kaps.astype(jnp.float64),
            dgs,
            lmax=lmax,
            mask_lens=mask,
            mask_src=mask,
            ell_edges_gg=(4, 12, 24, 32),
            ell_edges_gk=(4, 12, 24, 32),
        )
        assert cl_gg.shape == (2, 3)
        assert cl_gk.shape == (2, 2, 3)
        return jnp.sum(cl_gg) + jnp.sum(cl_gk)

    g_ad = float(jax.grad(_loss_b1)(1.5))
    g_fd = _fd_grad_1d(_loss_b1, 1.5, eps=1e-4)
    assert np.isclose(g_ad, g_fd, rtol=1e-4, atol=1e-7)

    # Compose a 3D full-shape P_ell(k) Fisher block from narcissus.fullshape.joint with a 2D block
    jp = joint.JointParams(cosmo=cosmo, bias=joint.GalaxyBiasParams.coevolution(b1=1.8, b2=-0.3))
    k_bins = np.linspace(0.03, 0.18, 12)
    cov_3d = joint.cov_pk_multipoles_3d(jp, k_bins, dk=k_bins[1] - k_bins[0], z_eff=0.50, nbar_3d=3e-4, v_eff=1.5e9, ells=(0, 2))
    prec_3d = np.linalg.inv(cov_3d)
    pk_d = joint.pk_multipoles_3d(jp, jnp.asarray(k_bins), 0.50, ells=(0, 2))
    p0 = np.concatenate([np.asarray(pk_d[0]), np.asarray(pk_d[2])])
    assert p0.shape == (24,) and np.all(np.isfinite(p0))

    # Simple synthetic 2-param Jacobian test for compose_fullshape_3x2pt_beyond2pt_fisher
    f_2d = np.array([[4000.0, -800.0], [-800.0, 1200.0]])
    f_3d = np.array([[2500.0, 900.0], [900.0, 1800.0]])
    out = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        ["S_8", "Omega_m", "c_m"],
        {"2d": (["S_8", "Omega_m"], f_2d), "3d": (["S_8", "Omega_m"], f_3d)},
        prior_sigmas={"c_m": 0.01},
        bias_blocks={"test_shift": (["S_8", "Omega_m"], np.array([10.0, -5.0]))},
    )
    assert out["fom_s8_om"] > 0.0
    assert np.isclose(out["sigmas"]["c_m"], 0.01, rtol=1e-10)
    assert out["sigmas"]["S_8"] < 1.0 / np.sqrt(f_2d[0, 0])
    assert "test_shift" in out["biases"]


def test_quadratic_balrog_crowding_identity_and_autodiff() -> None:
    """Verify 4-parameter quadratic Balrog crowding reduces to identity and differentiates cleanly."""
    rng = np.random.default_rng(2026)
    n_pix = 512
    g1 = jnp.asarray(rng.normal(0.0, 0.02, size=(2, n_pix)), dtype=jnp.float64)
    g2 = jnp.asarray(rng.normal(0.0, 0.02, size=(2, n_pix)), dtype=jnp.float64)
    n1 = jnp.asarray(rng.normal(0.0, 0.05, size=(2, n_pix)), dtype=jnp.float64)
    n2 = jnp.asarray(rng.normal(0.0, 0.05, size=(2, n_pix)), dtype=jnp.float64)
    proxy = jnp.asarray(rng.normal(0.0, 1.0, size=(1, n_pix)), dtype=jnp.float64)

    # Exact identity when all 4 params are 0
    e1_0, e2_0 = beyond2pt.apply_balrog_crowding(
        g1, g2, n1, n2, proxy, beyond2pt.BalrogCrowdingParams(0.0, 0.0, 0.0, 0.0), crowding_std=1.0
    )
    np.testing.assert_allclose(np.asarray(e1_0), np.asarray(g1 + n1), atol=1e-14)
    np.testing.assert_allclose(np.asarray(e2_0), np.asarray(g2 + n2), atol=1e-14)

    # Backward compatibility: 2-arg call matches explicit c_m2=0, c_n2=0
    e1_lin, e2_lin = beyond2pt.apply_balrog_crowding(
        g1, g2, n1, n2, proxy, beyond2pt.BalrogCrowdingParams(0.012, -0.25), crowding_std=1.0
    )
    e1_lin4, e2_lin4 = beyond2pt.apply_balrog_crowding(
        g1, g2, n1, n2, proxy, beyond2pt.BalrogCrowdingParams(0.012, -0.25, 0.0, 0.0), crowding_std=1.0
    )
    np.testing.assert_allclose(np.asarray(e1_lin), np.asarray(e1_lin4), atol=1e-15)
    np.testing.assert_allclose(np.asarray(e2_lin), np.asarray(e2_lin4), atol=1e-15)

    # Autodiff vs FD for all 4 parameters
    def loss(cm, cn, cm2, cn2):
        e1, e2 = beyond2pt.apply_balrog_crowding(
            g1, g2, n1, n2, proxy, beyond2pt.BalrogCrowdingParams(cm, cn, cm2, cn2), crowding_std=1.0
        )
        return jnp.sum(e1**2 + 0.7 * e2**2)

    p0 = (0.012, -0.25, 0.004, -0.04)
    grads_ad = jax.grad(loss, argnums=(0, 1, 2, 3))(*p0)
    for idx in range(4):
        def _f(v):
            args = list(p0)
            args[idx] = v
            return loss(*args)
        g_fd = _fd_grad_1d(_f, p0[idx], eps=1e-6)
        assert np.isclose(float(grads_ad[idx]), g_fd, rtol=1e-6, atol=1e-10)


def test_soft_wavelet_l1_norm_and_baryon_profile_power() -> None:
    """Verify soft_wavelet_l1_norm matches hard L1-norm & differentiates cleanly, and bar_power alters suppression."""
    rng = np.random.default_rng(5150)
    n_pix = 2048
    field = jnp.asarray(rng.normal(0.0, 0.02, size=n_pix), dtype=jnp.float64)
    pixels = np.arange(n_pix, dtype=np.int32)
    edges = np.array([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=np.float64)
    sigma_ref = 0.02

    l1_soft = beyond2pt.soft_wavelet_l1_norm(
        field, pixels, edges, sigma_ref=sigma_ref, bandwidth=0.05, eps_rel=1e-4
    )
    assert l1_soft.shape == (4,)
    assert np.all(np.asarray(l1_soft) > 0.0)

    # Compare against exact hard binned L1-norm
    snr = np.asarray(field) / sigma_ref
    l1_hard = np.array([
        np.sum(np.abs(snr[(snr >= a) & (snr < b)])) / n_pix
        for a, b in zip(edges[:-1], edges[1:])
    ])
    np.testing.assert_allclose(np.asarray(l1_soft), l1_hard, rtol=0.10, atol=0.02)

    # Exact autodiff vs finite difference
    def loss(scale):
        v = beyond2pt.soft_wavelet_l1_norm(
            scale * field, pixels, edges, sigma_ref=sigma_ref, bandwidth=0.15, eps_rel=1e-3
        )
        return jnp.sum(v * jnp.array([1.0, 2.0, 3.0, 4.0]))

    g_ad = float(jax.grad(loss)(1.0))
    g_fd = _fd_grad_1d(loss, 1.0, eps=1e-6)
    assert np.isclose(g_ad, g_fd, rtol=1e-5, atol=1e-7)

    # Verify bar_power alters small-scale suppression profile cleanly
    from narcissus.cosmology import theory
    from narcissus.fields import nbody

    nside = 16
    lmax = 32
    cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.80, A_s=None, m_nu=0.0)
    k = jnp.geomspace(1e-4, 10.0, 256)
    pk = theory.linear_matter_power(cosmo, k, 0.0)
    lat = jax.random.normal(jax.random.key(29), (16, 16, 16), dtype=jnp.float32)
    delta = nbody.linear_field(lat, 600.0, k, pk)
    chi_edges = np.linspace(100.0, 2500.0, 6)
    shells = nbody.lpt_shells(cosmo, delta, box_size=600.0, chi_edges=chi_edges, nside=nside, n_blocks=2)
    z_grid = np.linspace(0.05, 1.5, 80)
    nz = np.exp(-0.5 * ((z_grid - 0.65) / 0.15) ** 2)[None, :]

    kap_p2, _ = beyond2pt.nbody_tomographic_convergence(
        cosmo, shells, chi_edges, z_grid, nz, a_bar=0.5, k_bar_hmpc=0.05, bar_power=2.0, nside=nside, lmax=lmax
    )
    kap_p4, _ = beyond2pt.nbody_tomographic_convergence(
        cosmo, shells, chi_edges, z_grid, nz, a_bar=0.5, k_bar_hmpc=0.05, bar_power=4.0, nside=nside, lmax=lmax
    )
    assert np.all(np.isfinite(np.asarray(kap_p4)))
    assert float(np.max(np.abs(np.asarray(kap_p2 - kap_p4)))) > 1e-6

    # Verify JAX autodiff wrt k_bar_hmpc and bar_rebound (2-parameter baryon profile + hydro rebound)
    def _loss_kbar(kb):
        kp, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo, shells, chi_edges, z_grid, nz, a_bar=0.45, k_bar_hmpc=kb, bar_power=2.0, nside=nside, lmax=lmax
        )
        return jnp.sum(kp * kp)

    g_kb_ad = float(jax.grad(_loss_kbar)(0.05))
    g_kb_fd = _fd_grad_1d(_loss_kbar, 0.05, eps=1e-5)
    assert np.isclose(g_kb_ad, g_kb_fd, rtol=1e-4, atol=1e-10)

    kap_reb, _ = beyond2pt.nbody_tomographic_convergence(
        cosmo, shells, chi_edges, z_grid, nz, a_bar=0.5, k_bar_hmpc=0.05, bar_power=2.0,
        bar_rebound=0.35, k_rebound_hmpc=0.08, nside=nside, lmax=lmax,
    )
    assert np.all(np.isfinite(np.asarray(kap_reb)))
    assert float(np.max(np.abs(np.asarray(kap_reb - kap_p2)))) > 1e-6
