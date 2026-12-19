"""Unit tests for ``narcissus.field_level_stress`` (strictly mock-based)."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody
from narcissus import field_level_stress as fls

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(
    omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.80, A_s=None, m_nu=0.06
)


def _make_mock_shells(nside: int = 64, n_shells: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    npix = hp.nside2npix(nside)
    # Create smooth lognormal-like overdensity shells with clear collapsed peaks
    shells = np.empty((n_shells, npix), dtype=np.float64)
    ell = np.arange(2 * nside + 1, dtype=np.float64)
    cl = 1e-2 / (1.0 + (ell / 25.0) ** 2)
    cl[0] = 0.0
    for s in range(n_shells):
        g = hp.synfast(cl, nside, new=True)
        ln = np.exp(g / max(np.std(g), 1e-6) * 0.7 - 0.245) - 1.0
        shells[s] = ln - np.mean(ln)
    chi_edges = np.linspace(400.0, 2200.0, n_shells + 1)
    # Mock northern cap footprint (~20% of sky)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    fp = np.flatnonzero(theta < np.radians(52.0)).astype(np.int64)
    return shells, chi_edges, fp


def test_sheth_tormen_hmf_monotonic_and_positive():
    lgm = np.linspace(13.0, 15.0, 25)
    dn_lo = fls.sheth_tormen_hmf(COSMO, 0.3, lgm)
    dn_hi = fls.sheth_tormen_hmf(COSMO, 1.0, lgm)
    assert np.all(np.isfinite(dn_lo)) and np.all(dn_lo > 0.0)
    # Strictly decreasing with halo mass
    assert np.all(np.diff(dn_lo) < 0.0)
    # High-mass clusters are rarer at higher redshift
    assert dn_hi[-1] < dn_lo[-1]


def test_peak_halos_and_baryonify_mass_conservation_and_ordering():
    nside = 64
    shells, chi_edges, fp = _make_mock_shells(nside=nside, n_shells=2, seed=7)
    fp_buf = fls.buffered_footprint_pixels(nside, fp, buffer_deg=3.0)
    assert fp_buf.size >= fp.size

    halos = fls.sample_lightcone_halos_from_shells(
        COSMO, shells, chi_edges, nside=nside, fp_buf=fp_buf,
        log10_m_min=13.8, log10_m_max=15.2, max_halos_per_shell=400, seed=11,
    )
    assert len(halos) == 2
    for s, hc in enumerate(halos):
        assert hc.mass.size > 0
        # Every halo sits on a positive overdensity of the shell
        assert float(np.min(shells[s][hc.pix])) > 0.15
        # Masses are sorted descending (abundance-matched to peak height)
        assert np.all(np.diff(hc.mass) <= 1e-12)

    z_nodes = np.array([0.1, 0.4, 0.8])
    m_nodes = np.geomspace(1e13, 2e15, 8)
    c_nodes = np.linspace(2.0, 10.0, 4)
    r_grid = np.geomspace(1e-2, 40.0, 48)
    tables = {
        name: fls.build_s19_regime_table(
            COSMO, fls.S19_REGIMES[name], z_nodes=z_nodes, m_nodes=m_nodes,
            c_nodes=c_nodes, r_grid=r_grid, proj_cutoff=120.0, n_grid=256,
        )
        for name in ("baryonify_weak", "baryonify_strong")
    }
    bary = fls.baryonify_lightcone_shells(
        COSMO, shells, halos, tables, nside=nside, epsilon_max=12.0, chunk=1 << 16,
    )

    for name in ("baryonify_weak", "baryonify_strong"):
        assert bary[name].shape == shells.shape
        assert np.all(np.isfinite(bary[name]))
        # Exact total mass conservation: mean(1 + delta) == 1
        np.testing.assert_allclose(np.mean(bary[name], axis=1), 0.0, atol=1e-10)

    # Strong feedback produces larger RMS displacement/difference from DMO than weak feedback
    rms_weak = float(np.std(bary["baryonify_weak"][:, fp] - shells[:, fp]))
    rms_strong = float(np.std(bary["baryonify_strong"][:, fp] - shells[:, fp]))
    assert rms_weak > 0.0
    assert rms_strong > rms_weak


def test_ia_modes_finite_and_physical_signs():
    nside = 64
    lmax = 2 * nside
    shells, chi_edges, fp = _make_mock_shells(nside=nside, n_shells=3, seed=19)
    fp_buf = fls.buffered_footprint_pixels(nside, fp, buffer_deg=2.0)
    halos = fls.sample_lightcone_halos_from_shells(
        COSMO, shells, chi_edges, nside=nside, fp_buf=fp_buf,
        log10_m_min=13.8, log10_m_max=15.2, max_halos_per_shell=300, seed=21,
    )
    z_grid = np.linspace(0.05, 1.2, 60)
    nz_src = np.stack([
        np.exp(-0.5 * ((z_grid - 0.35) / 0.12) ** 2),
        np.exp(-0.5 * ((z_grid - 0.65) / 0.15) ** 2),
    ], axis=0)

    # Check delta_nla with bias_ta=0 reduces exactly to linear NLA
    g1_nla, g2_nla = fls.compute_ia_shear_maps(
        COSMO, shells, chi_edges, z_grid, nz_src, halos,
        nside=nside, lmax=lmax, fp_pixels=fp, mode="nla", a1=0.50,
    )
    g1_d0, g2_d0 = fls.compute_ia_shear_maps(
        COSMO, shells, chi_edges, z_grid, nz_src, halos,
        nside=nside, lmax=lmax, fp_pixels=fp, mode="delta_nla", a1=0.50, bias_ta=0.0,
    )
    np.testing.assert_allclose(g1_d0, g1_nla, atol=1e-10)
    np.testing.assert_allclose(g2_d0, g2_nla, atol=1e-10)

    for mode in ("delta_nla", "infusion_tatt", "tatt_1loop", "halo_cen_sat"):
        g1, g2 = fls.compute_ia_shear_maps(
            COSMO, shells, chi_edges, z_grid, nz_src, halos,
            nside=nside, lmax=lmax, fp_pixels=fp, mode=mode, a1=0.50, bias_ta=1.0, a2=-0.75, seed=31,
        )
        assert g1.shape == (2, hp.nside2npix(nside))
        assert g2.shape == (2, hp.nside2npix(nside))
        assert np.all(np.isfinite(g1)) and np.all(np.isfinite(g2))
        assert 0.0 < float(np.std(g1[:, fp])) < 1.0

    # Verify deterministic central alignment matches tidal_central_unit expectation in BOTH g1 and g2
    from narcissus.galaxies import halo_alignments as ha
    g1_t, g2_t = jnp.full(200_000, 0.6), jnp.full(200_000, -0.8)
    u1_mc, u2_mc = ha.tidal_central_unit(g1_t, g2_t, 0.30, 0.45, jax.random.PRNGKey(0))
    g_mag = jnp.sqrt(g1_t**2 + g2_t**2 + 1e-12)
    np.testing.assert_allclose(float(jnp.mean(u1_mc)), float(0.30 * 0.45 * (-0.6 / float(g_mag[0]))), atol=3e-3)
    np.testing.assert_allclose(float(jnp.mean(u2_mc)), float(0.30 * 0.45 * (0.8 / float(g_mag[0]))), atol=3e-3)

    with pytest.raises(ValueError, match="Unknown IA stress mode"):
        fls.compute_ia_shear_maps(
            COSMO, shells, chi_edges, z_grid, nz_src, halos,
            nside=nside, lmax=lmax, fp_pixels=fp, mode="bogus_ia",
        )


def test_summarize_observable_residuals():
    rng = np.random.default_rng(5)
    vc = rng.normal(1.0, 0.1, size=(20, 248))
    vs = vc.copy()
    vs[:, 0:42] *= 0.90  # -10% C_ell shift
    vs[:, 74:110] += 0.05
    res = fls.summarize_observable_residuals(vs, vc)
    assert res["cl_kk"]["mean_frac_shift"] < -0.05
    assert res["kappa_peaks"]["mean_frac_shift"] > 0.02
    assert res["wavelet_l1"]["single_mock_snr"] == pytest.approx(0.0, abs=1e-12)


def test_s19_table_grid_interpolation_and_s25_table():
    z_nodes = np.array([0.1, 0.5, 1.0])
    m_nodes = np.geomspace(1e13, 2e15, 6)
    c_nodes = np.linspace(2.0, 10.0, 3)
    r_grid = np.geomspace(1e-2, 40.0, 32)

    grid = fls.build_s19_table_grid(
        COSMO,
        omega_m_nodes=np.array([0.26, 0.36]),
        log10_mc_nodes=np.array([13.0, 14.0, 15.0]),
        theta_ej_nodes=np.array([2.5, 5.0]),
        z_nodes=z_nodes,
        m_nodes=m_nodes,
        c_nodes=c_nodes,
        r_grid=r_grid,
        proj_cutoff=120.0,
        n_grid=256,
    )
    assert grid.displacement_grid.shape == (2, 3, 2, 3, 6, 3, 32)
    assert np.all(np.isfinite(grid.displacement_grid))

    # Round-trip serialization
    grid_rt = fls.S19TableGrid.from_npz(grid.to_npz_dict())
    np.testing.assert_allclose(grid_rt.displacement_grid, grid.displacement_grid, atol=1e-7)

    # Interpolate at interior point and compare against exact build_s19_regime_table
    tab_interp = grid_rt.interpolate(0.315, 13.8, 4.2)
    tab_exact = fls.build_s19_regime_table(
        COSMO,
        fls.S19_REGIMES["baryonify_fiducial"],
        z_nodes=z_nodes,
        m_nodes=m_nodes,
        c_nodes=c_nodes,
        r_grid=r_grid,
        proj_cutoff=120.0,
        n_grid=256,
    )
    d_i = np.asarray(tab_interp.displacement, dtype=np.float64)
    d_e = np.asarray(tab_exact.displacement, dtype=np.float64)
    rel_rms = float(np.sqrt(np.mean((d_i - d_e) ** 2)) / max(float(np.sqrt(np.mean(d_e**2))), 1e-12))
    assert rel_rms < 0.08

    # Verify native S25 out-of-family table builds cleanly and differs from S19
    tab_s25 = fls.build_s25_table(
        COSMO,
        z_nodes=z_nodes,
        m_nodes=m_nodes,
        c_nodes=c_nodes,
        r_grid=r_grid,
        proj_cutoff=120.0,
        n_grid=256,
    )
    d_s25 = np.asarray(tab_s25.displacement, dtype=np.float64)
    assert np.all(np.isfinite(d_s25))
    assert float(np.sqrt(np.mean((d_s25 - d_e) ** 2))) > 1e-3


def test_pgd_prior_and_jax_baryonify_parity():
    prior = fls.PgdPrior()
    pgd_j = prior.make_pgd(1.0, prior.mu_fid, as_jax=True)
    pgd_f = prior.make_pgd(1.0, prior.mu_fid, as_jax=False)
    assert float(pgd_j.alpha) == pytest.approx(float(fls.PGD_TAKAHASHI_FIDUCIAL.alpha))
    assert float(pgd_f.mu) == pytest.approx(float(fls.PGD_TAKAHASHI_FIDUCIAL.mu))

    nside = 64
    shells, chi_edges, fp = _make_mock_shells(nside=nside, n_shells=2, seed=13)
    fp_buf = fls.buffered_footprint_pixels(nside, fp, buffer_deg=3.0)
    halos = fls.sample_lightcone_halos_from_shells(
        COSMO, shells, chi_edges, nside=nside, fp_buf=fp_buf,
        log10_m_min=13.8, log10_m_max=15.2, max_halos_per_shell=250, seed=14,
    )
    tab = fls.build_s19_regime_table(
        COSMO, fls.S19_REGIMES["baryonify_fiducial"],
        z_nodes=np.array([0.1, 0.4, 0.8]), m_nodes=np.geomspace(1e13, 2e15, 6),
        c_nodes=np.linspace(2.0, 10.0, 3), r_grid=np.geomspace(1e-2, 40.0, 32),
        proj_cutoff=120.0, n_grid=256,
    )
    b_np = fls.baryonify_lightcone_shells(
        COSMO, shells, halos, {"fid": tab}, nside=nside, epsilon_max=12.0, chunk=1 << 16, return_jax=False,
    )["fid"]
    b_jax = fls.baryonify_lightcone_shells(
        COSMO, jnp.asarray(shells), halos, {"fid": tab}, nside=nside, epsilon_max=12.0, chunk=1 << 16, return_jax=True,
    )["fid"]
    assert isinstance(b_jax, jax.Array)
    np.testing.assert_allclose(np.asarray(b_jax), b_np, atol=1e-12, rtol=1e-12)


def test_empirical_dr1_desi_halo_ia_prior_and_unit_linearity():
    prior = fls.EmpiricalDR1DESIHaloIAPrior()
    assert prior.a_s_eff_95_abs == pytest.approx(0.0030)
    assert prior.a_s_eff_bounds == (-0.0030, 0.0030)

    nside = 64
    lmax = 2 * nside
    shells, chi_edges, fp = _make_mock_shells(nside=nside, n_shells=3, seed=23)
    fp_buf = fls.buffered_footprint_pixels(nside, fp, buffer_deg=2.0)
    halos = fls.sample_lightcone_halos_from_shells(
        COSMO, shells, chi_edges, nside=nside, fp_buf=fp_buf,
        log10_m_min=13.8, log10_m_max=15.2, max_halos_per_shell=250, seed=24,
    )
    z_grid = np.linspace(0.05, 1.2, 60)
    nz_src = np.stack([
        np.exp(-0.5 * ((z_grid - 0.35) / 0.12) ** 2),
        np.exp(-0.5 * ((z_grid - 0.65) / 0.15) ** 2),
    ], axis=0)

    g1_u, g2_u = fls.compute_unit_satellite_ia_maps(
        COSMO, chi_edges, z_grid, nz_src, halos, nside=nside, fp_pixels=fp, f_sat=prior.f_sat, seed=99,
    )
    assert np.all(np.isfinite(g1_u)) and float(np.std(g1_u[:, fp])) > 0.0

    g1_nla, g2_nla = fls.compute_ia_shear_maps(
        COSMO, shells, chi_edges, z_grid, nz_src, halos,
        nside=nside, lmax=lmax, fp_pixels=fp, mode="nla", a1=0.50,
    )
    g1_emp, g2_emp = fls.compute_ia_shear_maps(
        COSMO, shells, chi_edges, z_grid, nz_src, halos,
        nside=nside, lmax=lmax, fp_pixels=fp, mode="halo_dr1_desi_empirical",
        a1=0.50, f_red=0.25, f_sat=prior.f_sat, a_s_red=0.0030, a_s_blue=0.0030, seed=99,
    )
    np.testing.assert_allclose(g1_emp, g1_nla + 0.0030 * g1_u, atol=1e-12)
    np.testing.assert_allclose(g2_emp, g2_nla + 0.0030 * g2_u, atol=1e-12)

