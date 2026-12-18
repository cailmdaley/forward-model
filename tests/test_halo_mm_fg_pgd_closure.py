"""Unit tests for Websky-calibrated halo mm-foreground & PGD sub-grid 6x2pt closure."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy, extragalactic as eg, nbody
from narcissus.galaxies import halo_mm_fg_pgd_closure as hmc


@pytest.fixture(scope="module")
def fid_cosmo() -> theory.Cosmology:
    return theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, m_nu=0.0)


def test_battaglia_halo_table_and_painting(fid_cosmo: theory.Cosmology) -> None:
    """Battaglia+12 tSZ and Battaglia+16 kSZ table builds and paints cleanly via baryonify."""
    zg = np.array([0.2, 0.6, 1.0])
    mg = np.geomspace(1e13, 1e15, 5)
    cg = np.array([2.5, 4.5])
    table = hmc.build_battaglia_halo_table(fid_cosmo, zg, mg, cg, r_grid=np.geomspace(0.05, 10.0, 32), cut_r200=5.0)
    assert table.y.shape == (3, 5, 2, 32)
    assert table.tau.shape == (3, 5, 2, 32)
    # Physical peak Compton-y for a 1e14 Msun cluster at z=0.2 is O(1e-5 - 1e-4)
    y_peak = float(table.y[0, 2, 0, 0])
    tau_peak = float(table.tau[0, 2, 0, 0])
    assert 1e-6 < y_peak < 1e-3
    assert 1e-4 < tau_peak < 5e-2
    # Monotonically non-increasing with radius
    assert np.all(np.diff(np.asarray(table.y[0, 2, 0])) <= 1e-12)

    # Paint one cluster onto nside=256 so pixels resolve 5*R200c
    th = np.array([0.5])
    ph = np.array([1.0])
    z = np.array([0.25])
    M = np.array([3e14])
    c = np.array([3.5])
    pairs = bfy.halo_pairs(fid_cosmo, 256, th, ph, z, M, epsilon_max=5.0, min_pixels=0)
    y_map = np.asarray(bfy.paint_shell(pairs, table, jnp.asarray(z), jnp.asarray(M), jnp.asarray(c), field="y"))
    ksz_map = np.asarray(
        bfy.paint_ksz(pairs, table, jnp.asarray(z), jnp.asarray(M), jnp.asarray(c), jnp.array([300.0]))
    )
    assert y_map.max() > 0.0
    assert ksz_map.min() < 0.0  # positive receding velocity gives negative kSZ decrement


def test_multifreq_ilc_constraints() -> None:
    """90/150/220 GHz harmonic ILC weights satisfy exact CMB preservation and tSZ/CIB nulling."""
    lmax = 64
    cl_cmb = hmc.fiducial_primary_cmb_cls(lmax)["tt"]
    a_tsz = np.asarray(eg.tsz_spectrum(np.asarray(hmc.FREQS_GHZ)), dtype=np.float64)
    a_cib = hmc._cib_effective_sed_cmb_uK(hmc.FREQS_GHZ, z_eff=1.5)

    # Synthetic 3x3 foreground covariance: tSZ + CIB + small radio
    cl_fg_cov = (
        10.0 * np.outer(a_tsz, a_tsz)[:, :, None] * np.ones((1, 1, lmax + 1))
        + 20.0 * np.outer(a_cib, a_cib)[:, :, None] * np.ones((1, 1, lmax + 1))
        + 0.5 * np.eye(3)[:, :, None]
    )
    nl_deconv = np.stack([np.full(lmax + 1, v) for v in (1e-4, 0.8e-4, 4e-4)], axis=0)
    ilc = hmc.compute_multifreq_ilc_weights(cl_cmb, cl_fg_cov, nl_deconv, hmc.FREQS_GHZ)

    ell_check = slice(2, lmax + 1)
    # Unit CMB response for all ILC variants
    for key in ("w_mv", "w_tsz_deproj", "w_cib_deproj", "w_tsz_cib_deproj"):
        resp_cmb = np.einsum("i,il->l", ilc["a_cmb"], ilc[key][:, ell_check])
        np.testing.assert_allclose(resp_cmb, 1.0, atol=1e-10)

    # Exact tSZ nulling
    np.testing.assert_allclose(np.einsum("i,il->l", ilc["a_tsz"], ilc["w_tsz_deproj"][:, ell_check]), 0.0, atol=1e-10)
    # Exact CIB nulling
    np.testing.assert_allclose(np.einsum("i,il->l", ilc["a_cib"], ilc["w_cib_deproj"][:, ell_check]), 0.0, atol=1e-10)
    # Exact simultaneous tSZ + CIB nulling
    np.testing.assert_allclose(np.einsum("i,il->l", ilc["a_tsz"], ilc["w_tsz_cib_deproj"][:, ell_check]), 0.0, atol=1e-10)
    np.testing.assert_allclose(np.einsum("i,il->l", ilc["a_cib"], ilc["w_tsz_cib_deproj"][:, ell_check]), 0.0, atol=1e-10)

    # Variance ordering: MV <= tSZ-deproj <= doubly-deproj
    assert np.all(ilc["cl_tot_mv"][ell_check] <= ilc["cl_tot_tsz_deproj"][ell_check] + 1e-12)
    assert np.all(ilc["cl_tot_tsz_deproj"][ell_check] <= ilc["cl_tot_tsz_cib_deproj"][ell_check] + 1e-12)


def test_paint_shell_halo_mm_foregrounds_smoke(fid_cosmo: theory.Cosmology) -> None:
    """Single-shell native extragalactic + Battaglia tSZ/kSZ painting respects physical signs and flux cuts."""
    nside = 64
    npix = 12 * nside**2
    zb = theory.distance_grid(fid_cosmo, 0.2, 0.5, num=2)
    win = theory.linear_windows(zb)[0]
    delta = np.zeros(npix, dtype=np.float32)

    # Small 12-degree polar cap for fast unit test
    import healpy as hp

    theta_p, _ = hp.pix2ang(nside, np.arange(npix))
    vis = (theta_p < np.radians(12.0)).astype(np.float64)

    z_halo = np.linspace(0.15, 0.55, 9)
    log10_m = np.arange(12.5, 15.2, 0.3)
    dens, bias = hmc.tinker_halo_tables(fid_cosmo, log10_m, z_halo)
    table = hmc.build_battaglia_halo_table(
        fid_cosmo, np.array([0.15, 0.35, 0.55]), np.geomspace(1e13, 2e15, 4), np.array([2.0, 5.0]),
        r_grid=np.geomspace(0.05, 8.0, 20), cut_r200=5.0,
    )

    out = hmc.paint_shell_halo_mm_foregrounds(
        fid_cosmo, delta, win, nside, jax.random.key(42), vis,
        z_halo=z_halo, log10_m200m=log10_m, tinker_dens=dens, tinker_bias=bias,
        battaglia_table=table, chunk_halos=50_000, nthreads=2,
    )
    assert out["n_halo"] > 0
    assert out["cib"].shape == (3, npix)
    assert out["tsz"].shape == (3, npix)
    assert out["ksz"].shape == (npix,)

    # CIB increases with frequency from 90 -> 150 -> 220 GHz in uK
    cib_mean = [float(out["cib"][i][vis > 0].mean()) for i in range(3)]
    assert 0.0 < cib_mean[0] < cib_mean[1] < cib_mean[2]

    # tSZ is negative at 90 & 150 GHz and positive at 220 GHz (above 217.5 GHz null)
    if out["n_tsz_halos"] > 0:
        assert float(out["tsz"][0].min()) < 0.0
        assert float(out["tsz"][1].min()) < 0.0
        assert float(out["tsz"][2].max()) > 0.0

    # Radio flux cuts are monotonic: sum(1 mJy) <= sum(5 mJy) <= sum(10 mJy)
    r1 = float(out["radio"][1e-3][1].sum())
    r5 = float(out["radio"][5e-3][1].sum())
    r10 = float(out["radio"][10e-3][1].sum())
    assert 0.0 <= r1 <= r5 + 1e-9 <= r10 + 1e-9


def test_paired_crn_pgd_matter_power_boost(fid_cosmo: theory.Cosmology) -> None:
    """PGD sub-grid correction boosts small-scale matter power on identical CRN PM lightcones."""
    z_l = np.linspace(0.05, 1.0, 60)
    nz_l = np.stack([np.exp(-0.5 * ((z_l - 0.35) / 0.08) ** 2), np.exp(-0.5 * ((z_l - 0.65) / 0.10) ** 2)], axis=1)
    nz_l /= np.trapezoid(nz_l, z_l, axis=0)[None, :]
    z_s = np.linspace(0.05, 1.2, 60)
    nz_s = np.exp(-0.5 * ((z_s - 0.75) / 0.15) ** 2)[:, None]
    nz_s /= np.trapezoid(nz_s, z_s, axis=0)[None, :]

    kw = dict(
        seeds=(7,), paired_phases=False, fixed_amplitude=True,
        n_mesh=16, box_size_mpc=240.0, n_shells=4, chi_max_mpc=1600.0,
        nside=32, lmax=64, n_steps_init=2, shells_per_step=1, mesh_factor=2, n_blocks=2, nthreads=2,
    )
    sp_pm = hmc.paint_paired_crn_pgd_6x2pt_spectra(fid_cosmo, z_l, nz_l, z_s, nz_s, pgd=None, **kw)
    sp_pgd = hmc.paint_paired_crn_pgd_6x2pt_spectra(fid_cosmo, z_l, nz_l, z_s, nz_s, pgd=hmc.VALIDATED_PGD_FREE, **kw)

    assert sp_pm["cl_ll_basis"].shape == (2, 6, 6, 65)
    assert sp_pgd["cl_ll_basis"].shape == (2, 6, 6, 65)
    # PGD must differ from PM and enhance matter power on intermediate/small scales
    mm_pm = sp_pm["cl_ll_basis"][:, 0, 0, 20:60]
    mm_pgd = sp_pgd["cl_ll_basis"][:, 0, 0, 20:60]
    assert float(np.mean(mm_pgd / np.maximum(mm_pm, 1e-30))) > 1.01


def test_six_by_two_fisher_and_fg_propagation(fid_cosmo: theory.Cosmology) -> None:
    """Zero-bias MAP recovers fiducial cosmology and Fisher foreground shift matches exact MAP shift."""
    z_l = np.linspace(0.05, 1.1, 80)
    nz_l = np.stack([np.exp(-0.5 * ((z_l - z0) / 0.09) ** 2) for z0 in (0.3, 0.55, 0.8)], axis=1)
    nz_l /= np.trapezoid(nz_l, z_l, axis=0)[None, :]
    z_s = np.linspace(0.05, 1.5, 80)
    nz_s = np.stack([np.exp(-0.5 * ((z_s - z0) / 0.15) ** 2) for z0 in (0.6, 1.0)], axis=1)
    nz_s /= np.trapezoid(nz_s, z_s, axis=0)[None, :]
    alpha_mag = np.array([1.0, 2.0, 4.0])
    theta_edges_deg = np.geomspace(5.0, 120.0, 7) / 60.0
    theta_arcmin = np.sqrt(theta_edges_deg[:-1] * theta_edges_deg[1:]) * 60.0
    chi_l_mpch = np.array([800.0, 1400.0, 1900.0])

    model = hmc.SixByTwoTheoryModel(
        fid_cosmo, z_l, nz_l, z_s, nz_s, alpha_mag, theta_edges_deg,
        lmax=600, n_ell_grid=32,
        ell_edges_kg=np.array([40, 150, 300, 450, 600], dtype=np.float64),
        ell_edges_sk=np.array([40, 200, 400, 600], dtype=np.float64),
        ell_edges_kk=np.array([40, 200, 400, 600], dtype=np.float64),
    )
    fid_om = float(fid_cosmo.omega_m)
    fid_s8 = float(fid_cosmo.sigma_8) * np.sqrt(fid_om / 0.3)
    b1 = np.array([1.4, 1.6, 1.8])
    dv_fid = np.asarray(model.predict_dv(jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.asarray(b1)), dtype=np.float64)
    cov_3x2 = np.diag(np.maximum(0.05 * np.abs(dv_fid[: model.n_3x2]), 1e-6) ** 2)
    n0 = np.full(601, 2e-7)
    cov_full = hmc.build_6x2pt_covariance(
        model, cov_3x2, n0, b1_fid=b1, n_gal_lens_arcmin2=(0.4, 0.4, 0.3), n_gal_src_arcmin2=(1.8, 1.8)
    )
    mask_3x2 = hmc.build_3x2pt_scale_mask(theta_arcmin, chi_l_mpch, n_s=2)
    mask_6x2 = model.build_probe_mask(mask_3x2, probe="6x2pt", lmax_kg=450.0, lmax_sk=600.0, lmax_kk=600.0)

    fit0 = hmc.fit_6x2pt_map_and_laplace(model, dv_fid, cov_full, mask_6x2, bias_model="linear", b1_init=b1)
    assert fit0["success"]
    assert abs(fit0["delta_s8_sigma"]) < 1e-3
    assert abs(fit0["delta_omega_m_sigma"]) < 1e-3

    # Inject a tiny foreground shift in C_L^{kg} and verify Fisher matches MAP shift
    cls_fid = model.predict_cls(jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.asarray(b1))
    dkg = -0.01 * np.asarray(cls_fid["cl_gk"], dtype=np.float64)
    fish_shift = hmc.propagate_fg_bias_to_cosmology(model, fit0, cov_full, mask_6x2, delta_cl_kg=dkg)

    ddv = np.asarray(
        model.cls_to_dv(
            jnp.zeros((3, 601)), jnp.zeros((3, 2, 601)), jnp.zeros((2, 2, 601)),
            jnp.asarray(dkg), jnp.zeros((2, 601)), jnp.zeros(601),
        ),
        dtype=np.float64,
    )
    fit1 = hmc.fit_6x2pt_map_and_laplace(model, dv_fid + ddv, cov_full, mask_6x2, bias_model="linear", b1_init=b1)
    assert abs(fish_shift["delta_s8_sigma"] - fit1["delta_s8_sigma"]) < 0.05
    assert abs(fish_shift["delta_omega_m_sigma"] - fit1["delta_omega_m_sigma"]) < 0.05
