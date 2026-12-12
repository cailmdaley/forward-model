"""Tests for Born multi-plane convergence and spherical kappa -> shear transforms."""

from __future__ import annotations

import os

from astropy.io import fits
import camb
from cosmology.compat.camb import Cosmology
import glass
import glass.ext.camb
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fwdmodel import lensing, sht

jax.config.update("jax_enable_x64", True)


def _camb_cosmo_and_shells(n_shells: int = 5):
    pars = camb.set_params(
        H0=67.4, ombh2=0.0224, omch2=0.120, mnu=0.06, omk=0.0, ns=0.965, As=2.1e-9
    )
    cosmo = Cosmology(camb.get_background(pars))
    zb = glass.distance_grid(cosmo, 0.0, 1.5, num=n_shells + 1)
    shells = glass.linear_windows(zb)
    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array(
        [float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells],
        dtype=np.float64,
    )
    chi = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff],
        dtype=np.float64,
    )
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff], dtype=np.float64)
    return cosmo, shells, z_eff, w_lens, chi, h_over_h0


def test_born_convergence_and_matrix_match_glass():
    cosmo, shells, z_eff, w_lens, chi, h_over_h0 = _camb_cosmo_and_shells(n_shells=6)
    rng = np.random.default_rng(42)
    npix = sht.nside2npix(16)
    delta = rng.standard_normal((len(shells), npix))

    # GLASS MultiPlaneConvergence
    mpc = glass.MultiPlaneConvergence(cosmo)
    kappas_glass = []
    for d, w in zip(delta, shells, strict=True):
        mpc.add_window(d.copy(), w)
        kappas_glass.append(mpc.kappa.copy())
    kappas_glass = np.stack(kappas_glass, axis=0)

    # fwdmodel born_convergence
    kappas_ours = np.asarray(
        jax.jit(lensing.born_convergence)(
            jnp.asarray(delta),
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            cosmo.Omega_m0,
        )
    )
    # Matches to ~1e-12 (CAMB's angular_diameter_distance2 spline vs flat chi(z2) - chi(z1))
    np.testing.assert_allclose(kappas_ours, kappas_glass, rtol=1e-11, atol=1e-11)

    # Matrix form matches glass.multi_plane_matrix and recurrence
    wmat_glass = np.asarray(glass.multi_plane_matrix(shells, cosmo))
    wmat_ours = np.asarray(
        lensing.born_weights_matrix(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            cosmo.Omega_m0,
        )
    )
    np.testing.assert_allclose(wmat_ours, wmat_glass, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(wmat_ours @ delta, kappas_ours, rtol=1e-13, atol=1e-14)


def test_flat_lcdm_background_matches_camb():
    pars = camb.set_params(H0=70.0, ombh2=0.0245, omch2=0.1225, mnu=0.0, omk=0.0)
    # Remove radiation by comparing at low-z or checking agreement within radiation contribution
    cosmo = Cosmology(camb.get_background(pars))
    z = np.array([0.1, 0.5, 1.0, 2.0])
    chi_ours, e_ours = lensing.flat_lcdm_background(jnp.asarray(z), cosmo.Omega_m0)
    chi_camb = np.array([cosmo.transverse_comoving_distance(zi) / cosmo.hubble_distance for zi in z])
    e_camb = np.array([cosmo.H_over_H0(zi) for zi in z])
    # Flat LCDM without radiation agrees with CAMB (which includes photons/neutrinos) to ~1e-4 at z<=2
    np.testing.assert_allclose(np.asarray(chi_ours), chi_camb, rtol=5e-4)
    np.testing.assert_allclose(np.asarray(e_ours), e_camb, rtol=5e-4)


@pytest.mark.parametrize("discretized", [False, True])
def test_kappa_to_shear_matches_glass(discretized: bool):
    """Compare kappa_to_shear against glass.from_convergence on a bandlimited map."""
    nside = 32
    lmax = 2 * nside
    rng = np.random.default_rng(7)
    nalm = sht.nalm(lmax)
    alm = rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)
    alm[: lmax + 1] = alm[: lmax + 1].real
    ell, _ = sht.alm_ell_m(lmax)
    # Realistic smooth power spectrum so map is smooth
    alm = alm / (ell + 5.0) ** 1.5
    alm[0] = 0.0
    kappa = hp.alm2map(alm, nside, lmax=lmax, pol=False)

    (gamma_glass,) = glass.from_convergence(
        kappa, lmax=lmax, shear=True, discretized=discretized
    )
    g1_glass, g2_glass = gamma_glass.real, gamma_glass.imag

    pw_ratio = None
    if discretized:
        pw0, pw2 = hp.pixwin(nside, lmax=lmax, pol=True, datapath=os.environ.get("HEALPY_DATAPATH"))
        pw_ratio = jnp.asarray(pw2 / pw0)

    # Exact match against GLASS when using the same pixel weights (or uniform
    # iter=3 fallback if healpy pixel weights are unavailable offline).
    dp = os.environ.get("HEALPY_DATAPATH")
    pw_path = (
        os.path.join(dp, "full_weights", f"healpix_full_weights_nside_{nside:04d}.fits")
        if dp
        else None
    )
    if pw_path is None or not os.path.exists(pw_path):
        from astropy.utils import data as astropy_data

        try:
            with (
                astropy_data.conf.set_temp("dataurl", hp.sphtfunc.DATAURL),
                astropy_data.conf.set_temp("dataurl_mirror", hp.sphtfunc.DATAURL_MIRROR),
                astropy_data.conf.set_temp("remote_timeout", 30),
            ):
                pw_path = astropy_data.get_pkg_data_filename(
                    f"full_weights/healpix_full_weights_nside_{nside:04d}.fits",
                    package="healpy",
                )
        except Exception:
            pw_path = None

    if pw_path is not None and os.path.exists(pw_path):
        with fits.open(pw_path) as hdul:
            pw_comp = np.asarray(hdul[1].data.field(0), dtype=np.float64).ravel()
        w_pix = jnp.asarray(sht.expand_pixel_weights(nside, pw_comp))
        niter_match = 0
    else:
        w_pix = None
        niter_match = 3
    gamma_matched = np.asarray(
        jax.jit(
            lambda k: lensing.kappa_to_shear(
                k, lmax=lmax, niter=niter_match, weights=w_pix, pixwin_ratio=pw_ratio
            )
        )(jnp.asarray(kappa))
    )
    np.testing.assert_allclose(gamma_matched[0], g1_glass, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(gamma_matched[1], g2_glass, rtol=1e-12, atol=1e-13)

    # Uniform-weight niter=3 map->shear recovers exact ground-truth shear of the bandlimited map
    # much more accurately than single-pass pixel weights at lmax = 2 * nside.
    gamma_true = np.asarray(
        sht.alm2map(
            lensing.kappa_alm_to_shear_alm(jnp.asarray(alm), lmax=lmax, pixwin_ratio=pw_ratio),
            nside,
            lmax=lmax,
            spin=2,
        )
    )
    gamma_ours = np.asarray(
        jax.jit(
            lambda k: lensing.kappa_to_shear(
                k, lmax=lmax, niter=3, pixwin_ratio=pw_ratio
            )
        )(jnp.asarray(kappa))
    )
    rms_true = np.sqrt(np.mean(gamma_true**2))
    rel_err_ours = np.sqrt(np.mean((gamma_ours - gamma_true) ** 2)) / rms_true
    assert rel_err_ours < 1e-5, f"Expected <1e-5 RMS error vs exact truth, got {rel_err_ours}"


def test_lensing_end_to_end_grad_vs_fd():
    """Verify gradients through Born convergence -> kappa_to_shear -> masked bandpower."""
    nside, lmax, n_shells = 16, 24, 4
    npix = sht.nside2npix(nside)
    rng = np.random.default_rng(99)
    delta0 = jnp.asarray(0.1 * rng.standard_normal((n_shells, npix)))
    z_eff = jnp.asarray([0.2, 0.5, 0.8, 1.2])
    w_lens = jnp.asarray([0.3, 0.3, 0.35, 0.4])
    om0 = jnp.asarray(0.31)
    # Southern-cap sky mask
    mask = jnp.asarray((np.arange(npix) < npix // 2).astype(np.float64))
    ell = np.arange(lmax + 1)
    band = jnp.asarray(((ell >= 6) & (ell <= 18)).astype(np.float64))

    def bandpower(delta, omega_m0):
        chi, h_over_h0 = lensing.flat_lcdm_background(z_eff, omega_m0)
        kappas = lensing.born_convergence(delta, z_eff, w_lens, chi, h_over_h0, omega_m0)
        gamma = lensing.kappa_to_shear(kappas[-1], lmax=lmax, niter=3)
        masked_gamma = gamma * mask[None, :]
        g_alm = sht.map2alm(masked_gamma, lmax, spin=2, niter=3)
        cl_ee = sht.alm2cl(g_alm[0], lmax=lmax)
        return jnp.sum(band * cl_ee) / jnp.sum(band)

    f_jit = jax.jit(bandpower)
    g_delta, g_om = jax.jit(jax.grad(bandpower, argnums=(0, 1)))(delta0, om0)

    eps_om = 1e-6
    fd_om = (f_jit(delta0, om0 + eps_om) - f_jit(delta0, om0 - eps_om)) / (2.0 * eps_om)
    np.testing.assert_allclose(float(g_om), float(fd_om), rtol=1e-6, atol=1e-10)

    v = jnp.asarray(rng.standard_normal(delta0.shape))
    v = v / jnp.linalg.norm(v)
    eps_d = 1e-6
    fd_d = (f_jit(delta0 + eps_d * v, om0) - f_jit(delta0 - eps_d * v, om0)) / (2.0 * eps_d)
    np.testing.assert_allclose(float(jnp.sum(g_delta * v)), float(fd_d), rtol=1e-6, atol=1e-10)


def test_camb_matter_shell_cls_total_matter_removes_cdm_and_neutrino_bias():
    """Verify camb_matter_shell_cls(target='delta_tot') corrects CAMB counts' CDM-only excess."""
    lmax = 600
    pars = camb.set_params(
        H0=67.66,
        ombh2=0.02242,
        omch2=0.11933,
        mnu=0.06,
        num_massive_neutrinos=1,
        omk=0.0,
        ns=0.9665,
        As=2.105e-9,
        NonLinear=camb.model.NonLinear_both,
        halofit_version="mead2020",
    )
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, 1.2, num=7)
    shells = glass.linear_windows(zb)

    # target="delta_cdm" matches glass.ext.camb.matter_cls identically
    cls_cdm = lensing.camb_matter_shell_cls(pars, lmax, shells, target="delta_cdm", limber=True)
    cls_glass = glass.ext.camb.matter_cls(pars, lmax, shells, limber=True)
    for i, j, cl in glass.enumerate_spectra(cls_glass):
        np.testing.assert_allclose(cls_cdm[i, j], cl[: lmax + 1], rtol=1e-12, atol=1e-15)

    # target="delta_tot" matches Limber delta_tot on an interior shell (removing ~0.92% nu + ~0.2% baryon lag)
    cls_tot = lensing.camb_matter_shell_cls(pars, lmax, shells, target="delta_tot", limber=True)
    pk_tot = camb.get_matter_power_interpolator(
        pars,
        nonlinear=True,
        hubble_units=False,
        k_hunit=False,
        kmax=20.0,
        zmax=1.5,
        var1="delta_tot",
        var2="delta_tot",
    )
    shell_idx = 2
    w = shells[shell_idx]
    z_grid = np.linspace(float(w.za[0]), float(w.za[-1]), 300)
    w_grid = np.interp(z_grid, w.za, w.wa)
    w_grid /= np.trapezoid(w_grid, z_grid)
    chi = np.asarray(bg.comoving_radial_distance(z_grid), dtype=np.float64)
    hz_c = np.asarray(bg.hubble_parameter(z_grid), dtype=np.float64) / 299792.458
    ells = np.arange(350, lmax + 1, dtype=np.float64)
    cl_lim_tot = np.array(
        [
            np.trapezoid(hz_c * (w_grid**2) / (chi**2) * pk_tot.P(z_grid, (el + 0.5) / chi, grid=False), z_grid)
            for el in ells
        ]
    )
    ratio_raw = float(np.mean(cls_cdm[shell_idx, shell_idx, 350 : lmax + 1] / cl_lim_tot))
    ratio_tot = float(np.mean(cls_tot[shell_idx, shell_idx, 350 : lmax + 1] / cl_lim_tot))
    # Raw CAMB counts sits ~+1.1% above delta_tot; corrected delta_tot agrees within 0.05%
    assert 1.009 < ratio_raw < 1.013, f"Expected raw counts ~1.011x delta_tot, got {ratio_raw}"
    assert abs(ratio_tot - 1.0) < 5e-4, f"Expected corrected delta_tot within 0.05%, got {ratio_tot}"


@pytest.mark.parametrize("grid", ["healpix", "GL"])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_stream_born_lensing_matches_stacked_and_grads(grid: str, dtype):
    """Verify checkpointed streaming Born matches stacked born_lensing in value and gradients."""
    from fwdmodel import lognormal

    n_shells, nside, lmax = 4, 16, 24
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    gls_np = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            gls_np[i, j] = np.exp(-0.6 * abs(i - j)) * base

    gls = jnp.asarray(gls_np, dtype=jnp.float64)
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T).astype(dtype)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(1234)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=dtype)
    z_eff = jnp.asarray([0.2, 0.5, 0.85, 1.3], dtype=jnp.float64)
    w_lens = jnp.asarray([0.25, 0.3, 0.35, 0.4], dtype=jnp.float64)
    om0 = jnp.asarray(0.31, dtype=jnp.float64)
    chi, h_over_h0 = lensing.flat_lcdm_background(z_eff, om0)
    chi_cmb, _ = lensing.flat_lcdm_background(jnp.asarray(1090.0), om0)
    nz_bins = jnp.asarray(
        [
            [0.0, 0.2, 0.5, 0.3],
            [0.0, 0.0, 0.3, 0.7],
        ],
        dtype=jnp.float64,
    )

    def stacked(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, grid=grid
        )
        return lensing.born_lensing(
            deltas,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            nz_weights=nz_bins,
            chi_cmb=chi_cmb,
            return_shells=False,
        )

    def streamed(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(
            alms,
            variances,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            om0,
            nside=nside,
            lmax=lmax,
            grid=grid,
            nz_weights=nz_bins,
            chi_cmb=chi_cmb,
            checkpoint=True,
        )

    res_ref = jax.jit(stacked)(z0)
    res_str = jax.jit(streamed)(z0)
    assert res_str.kappa_shells is None
    assert res_str.kappa_sources.dtype == dtype
    assert res_str.kappa_cmb.dtype == dtype

    rtol = 1e-12 if dtype == jnp.float64 else 1e-5
    atol = 1e-13 if dtype == jnp.float64 else 1e-6
    np.testing.assert_allclose(
        np.asarray(res_str.kappa_sources), np.asarray(res_ref.kappa_sources), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(res_str.kappa_cmb), np.asarray(res_ref.kappa_cmb), rtol=rtol, atol=atol
    )

    # Also test default single last-shell mode (nz_weights=None, chi_cmb=None)
    def streamed_last(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(
            alms, variances, z_eff, w_lens, chi, h_over_h0, om0, nside=nside, lmax=lmax, grid=grid
        ).kappa_sources

    def stacked_last(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, grid=grid
        )
        return lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, om0)[-1]

    np.testing.assert_allclose(
        np.asarray(jax.jit(streamed_last)(z0)), np.asarray(jax.jit(stacked_last)(z0)), rtol=rtol, atol=atol
    )

    # Gradients match identically between stacked and checkpointed streaming
    def loss_ref(z):
        r = stacked(z)
        return 0.5 * jnp.mean(r.kappa_sources**2) + 0.3 * jnp.mean(r.kappa_cmb**2)

    def loss_str(z):
        r = streamed(z)
        return 0.5 * jnp.mean(r.kappa_sources**2) + 0.3 * jnp.mean(r.kappa_cmb**2)

    g_ref = np.asarray(jax.jit(jax.grad(loss_ref))(z0))
    g_str = np.asarray(jax.jit(jax.grad(loss_str))(z0))
    np.testing.assert_allclose(g_str, g_ref, rtol=rtol, atol=atol)
    assert g_str.dtype == np.dtype(dtype)


def test_born_quadrature_weights_thick_shells_and_grads():
    """Verify 16-node truncated-support GL Born weights match 512-node reference and differentiate."""
    om0 = jnp.asarray(0.30966)
    or0 = jnp.asarray(9.2e-5)
    # 4 very thick shells (~1600 Mpc each) spanning z in [0, 3]
    chi_max, _ = lensing.flat_lcdm_background(jnp.asarray(3.0), om0, omega_r0=or0)
    chi_edges = jnp.linspace(0.0, chi_max, 5)
    chi_pairs = jnp.stack([chi_edges[:-1], chi_edges[1:]], axis=-1)
    chi_cmb, _ = lensing.flat_lcdm_background(jnp.asarray(1090.0), om0, omega_r0=or0)

    # Source distances crossing inside shells (kink), on exact edges, beyond shells, and at CMB
    chi_src = jnp.asarray(
        [0.0, 0.12, float(chi_edges[1]), 0.48, float(chi_edges[2]), 1.12, float(chi_max), float(chi_cmb)]
    )

    w16 = lensing.born_quadrature_weights(chi_edges, chi_src, om0, omega_r0=or0, n_quad=16)
    w16_pairs = lensing.born_quadrature_weights(chi_pairs, chi_src, om0, omega_r0=or0, n_quad=16)
    w512 = lensing.born_quadrature_weights(chi_edges, chi_src, om0, omega_r0=or0, n_quad=512)
    np.testing.assert_allclose(np.asarray(w16), np.asarray(w16_pairs), rtol=1e-15, atol=1e-16)
    np.testing.assert_allclose(np.asarray(w16), np.asarray(w512), rtol=1e-12, atol=1e-15)

    # Zero weight for shells at or behind source, strictly positive self-lensing inside shell
    assert float(jnp.max(jnp.abs(w16[0]))) == 0.0
    assert float(w16[1, 0]) > 0.0 and float(jnp.max(jnp.abs(w16[1, 1:]))) == 0.0
    assert float(w16[3, 1]) > 0.0 and float(jnp.max(jnp.abs(w16[3, 2:]))) == 0.0

    # Curved-space check (omega_k0 != 0) against 512-node reference
    for ok0 in (-0.02, 0.02):
        w16_k = lensing.born_quadrature_weights(
            chi_edges, chi_src, om0, omega_k0=ok0, omega_r0=or0, n_quad=16
        )
        w512_k = lensing.born_quadrature_weights(
            chi_edges, chi_src, om0, omega_k0=ok0, omega_r0=or0, n_quad=512
        )
        np.testing.assert_allclose(np.asarray(w16_k), np.asarray(w512_k), rtol=1e-12, atol=1e-15)

    # Continuous n(z) source bins via born_source_weights and CMB plane via born_cmb_weights
    z_grid = jnp.linspace(0.05, 2.8, 80)
    chi_grid, _ = lensing.flat_lcdm_background(z_grid, om0, omega_r0=or0)
    nz_bins = jnp.stack(
        [
            jnp.exp(-0.5 * ((z_grid - 0.5) / 0.18) ** 2),
            jnp.exp(-0.5 * ((z_grid - 1.4) / 0.35) ** 2),
        ],
        axis=0,
    )
    w_src_16 = lensing.born_source_weights(
        nz_bins, None, None, None, None, om0, chi_edges=chi_edges, chi_sources=chi_grid, omega_r0=or0, n_quad=16
    )
    w_src_512 = lensing.born_source_weights(
        nz_bins, None, None, None, None, om0, chi_edges=chi_edges, chi_sources=chi_grid, omega_r0=or0, n_quad=512
    )
    np.testing.assert_allclose(np.asarray(w_src_16), np.asarray(w_src_512), rtol=1e-12, atol=1e-15)

    w_cmb_16 = lensing.born_cmb_weights(
        None, None, None, None, chi_cmb, om0, chi_edges=chi_edges, omega_r0=or0, n_quad=16
    )
    w_cmb_512 = lensing.born_cmb_weights(
        None, None, None, None, chi_cmb, om0, chi_edges=chi_edges, omega_r0=or0, n_quad=512
    )
    np.testing.assert_allclose(np.asarray(w_cmb_16), np.asarray(w_cmb_512), rtol=1e-12, atol=1e-15)

    # Custom z_of_chi from CAMB background matches 512-node reference and thin-shell limit matches GLASS tophat
    cosmo, _, _, _, _, _ = _camb_cosmo_and_shells(n_shells=5)
    z_tab = np.linspace(0.0, 2.0, 2000)
    chi_tab = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_tab])
    chi_tab_j = jnp.asarray(chi_tab)
    z_tab_j = jnp.asarray(z_tab)
    z_of_chi_camb = lambda x: jnp.interp(x, chi_tab_j, z_tab_j)
    zb_thin = glass.distance_grid(cosmo, 0.0, 1.5, num=20)
    th_shells = glass.tophat_windows(zb_thin)
    chi_edges_thin = jnp.asarray(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in zb_thin]
    )
    chi_cmb_camb = float(cosmo.transverse_comoving_distance(1090.0) / cosmo.hubble_distance)
    w_cmb_quad_camb = lensing.born_cmb_weights(
        None, None, None, None, chi_cmb_camb, cosmo.Omega_m0, chi_edges=chi_edges_thin, z_of_chi=z_of_chi_camb
    )
    w_cmb_quad_512 = lensing.born_cmb_weights(
        None, None, None, None, chi_cmb_camb, cosmo.Omega_m0, chi_edges=chi_edges_thin, z_of_chi=z_of_chi_camb, n_quad=512
    )
    # Piecewise-linear jnp.interp table (dz=1e-3) has ~1e-8 spline kink error between 16-pt and 512-pt GL
    np.testing.assert_allclose(np.asarray(w_cmb_quad_camb), np.asarray(w_cmb_quad_512), rtol=1e-7, atol=1e-10)
    z_eff_th = np.array([w.zeff for w in th_shells])
    w_lens_th = np.array([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in th_shells])
    chi_th = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff_th])
    h_th = np.array([cosmo.H_over_H0(z) for z in z_eff_th])
    w_cmb_pt = lensing.born_cmb_weights(z_eff_th, w_lens_th, chi_th, h_th, chi_cmb_camb, cosmo.Omega_m0)
    np.testing.assert_allclose(np.asarray(w_cmb_quad_camb)[1:], np.asarray(w_cmb_pt)[1:], rtol=5e-3)

    # Differentiability: JVP == VJP == central FD w.r.t. (omega_m0, chi_edges, chi_src, nz_bins)
    def loss_fn(om, edges, c_src, nw):
        ws = lensing.born_source_weights(
            nw, None, None, None, None, om, chi_edges=edges, chi_sources=c_src, omega_r0=or0, n_quad=16
        )
        wc = lensing.born_cmb_weights(
            None, None, None, None, chi_cmb, om, chi_edges=edges, omega_r0=or0, n_quad=16
        )
        return jnp.sum(ws**2) + jnp.sum(wc**2)

    loss_jit = jax.jit(loss_fn)
    primals = (om0, chi_edges, chi_grid, nz_bins)
    grads = jax.jit(jax.grad(loss_fn, argnums=(0, 1, 2, 3)))(*primals)
    rng = np.random.default_rng(321)
    eps = 1e-6
    for idx, (p, g) in enumerate(zip(primals, grads, strict=True)):
        v_np = rng.standard_normal(p.shape) if p.ndim > 0 else float(rng.standard_normal())
        v = jnp.asarray(v_np, dtype=p.dtype)
        if p.ndim > 0:
            v = v / jnp.linalg.norm(v)
        tangents = [jnp.zeros_like(x) for x in primals]
        tangents[idx] = v
        _, jvp_val = jax.jvp(loss_jit, primals, tuple(tangents))
        vjp_val = float(jnp.sum(g * v))
        np.testing.assert_allclose(float(jvp_val), vjp_val, rtol=1e-12, atol=1e-13)

        p_plus = list(primals)
        p_minus = list(primals)
        p_plus[idx] = p + eps * v
        p_minus[idx] = p - eps * v
        fd_val = (float(loss_jit(*p_plus)) - float(loss_jit(*p_minus))) / (2.0 * eps)
        np.testing.assert_allclose(vjp_val, fd_val, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_born_quadrature_stacked_vs_streaming_both_grids(grid: str):
    """Verify truncated-support Born weights match across stacked, streaming, HEALPix, and GL."""
    from fwdmodel import lognormal

    n_shells, nside, lmax = 4, 16, 24
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    gls = jnp.asarray(
        [[np.exp(-0.5 * abs(i - j)) * base for j in range(n_shells)] for i in range(n_shells)]
    )
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(555)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))

    om0 = jnp.asarray(0.31)
    chi_max, _ = lensing.flat_lcdm_background(jnp.asarray(2.0), om0)
    chi_edges = jnp.linspace(0.0, chi_max, n_shells + 1)
    chi_mid = 0.5 * (chi_edges[:-1] + chi_edges[1:])
    chi_cmb, _ = lensing.flat_lcdm_background(jnp.asarray(1090.0), om0)
    chi_src_grid = jnp.linspace(0.05, float(chi_max) * 0.98, 25)
    nz_bins = jnp.stack(
        [
            jnp.exp(-0.5 * ((chi_src_grid - 0.35 * chi_max) / (0.15 * chi_max)) ** 2),
            jnp.exp(-0.5 * ((chi_src_grid - 0.75 * chi_max) / (0.20 * chi_max)) ** 2),
        ],
        axis=0,
    )

    def stacked(z, return_shells=True):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax, grid=grid)
        return lensing.born_lensing(
            deltas,
            None,
            None,
            chi_mid,
            None,
            om0,
            chi_edges=chi_edges,
            chi_sources=chi_src_grid,
            nz_weights=nz_bins,
            chi_cmb=chi_cmb,
            return_shells=return_shells,
        )

    def streamed(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(
            alms,
            variances,
            None,
            None,
            chi_mid,
            None,
            om0,
            nside=nside,
            lmax=lmax,
            grid=grid,
            chi_edges=chi_edges,
            chi_sources=chi_src_grid,
            nz_weights=nz_bins,
            chi_cmb=chi_cmb,
            checkpoint=True,
        )

    r_stk = jax.jit(lambda z: stacked(z, True))(z0)
    r_stk_ns = jax.jit(lambda z: stacked(z, False))(z0)
    r_str = jax.jit(streamed)(z0)
    np.testing.assert_allclose(np.asarray(r_str.kappa_sources), np.asarray(r_stk.kappa_sources), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(r_stk_ns.kappa_sources), np.asarray(r_stk.kappa_sources), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(r_str.kappa_cmb), np.asarray(r_stk.kappa_cmb), rtol=1e-12, atol=1e-14)

    # Last-shell-only streaming must include nonzero intra-shell self-lensing from shell S-1
    def streamed_last(z):
        alms = lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=2)
        return lensing.stream_born_lensing(
            alms, variances, None, None, chi_mid, None, om0, nside=nside, lmax=lmax, grid=grid, chi_edges=chi_edges
        ).kappa_sources

    np.testing.assert_allclose(
        np.asarray(jax.jit(streamed_last)(z0)), np.asarray(r_stk.kappa_shells[-1]), rtol=1e-12, atol=1e-14
    )

    # Gradients match identically between stacked and checkpointed streaming, including last shell!
    g_stk = np.asarray(
        jax.jit(jax.grad(lambda z: jnp.mean(stacked(z, False).kappa_sources ** 2)))(z0)
    )
    g_str = np.asarray(
        jax.jit(jax.grad(lambda z: jnp.mean(streamed(z).kappa_sources ** 2)))(z0)
    )
    np.testing.assert_allclose(g_str, g_stk, rtol=1e-12, atol=1e-13)
    assert float(np.linalg.norm(g_str[-1])) > 0.0

