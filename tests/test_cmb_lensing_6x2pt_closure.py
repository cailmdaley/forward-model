"""Unit tests for 5-bin frostz x CMB lensing (5x2pt/6x2pt) closure and QE foreground hardening."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import spectra, theory
from narcissus.fields import cmb, sht
from narcissus.galaxies import cmb_lensing_closure as clc


def _mini_geometry(n_l: int = 2, n_s: int = 2) -> tuple[theory.Cosmology, dict[str, np.ndarray]]:
    cosmo = theory.Cosmology(
        omega_m=0.31, omega_b=0.049, h=0.68, n_s=0.965, sigma_8=0.81, A_s=None, w0=-1.0, m_nu=0.06
    )
    z_l = np.linspace(0.05, 1.35, 120)
    nz_l = np.zeros((len(z_l), n_l), dtype=np.float64)
    centers_l = np.linspace(0.35, 0.90, n_l)
    for i, zc in enumerate(centers_l):
        g = np.exp(-0.5 * ((z_l - zc) / 0.10) ** 2)
        nz_l[:, i] = g / np.trapezoid(g, z_l)

    z_s = np.linspace(0.05, 2.0, 120)
    nz_s = np.zeros((len(z_s), n_s), dtype=np.float64)
    centers_s = np.linspace(0.55, 1.15, n_s)
    for j, zc in enumerate(centers_s):
        g = np.exp(-0.5 * ((z_s - zc) / 0.18) ** 2)
        nz_s[:, j] = g / np.trapezoid(g, z_s)

    alpha_mag = np.linspace(1.2, 5.42883, n_l)
    theta_edges_deg = np.geomspace(2.5, 250.0, 11) / 60.0
    theta_arcmin = np.sqrt(theta_edges_deg[:-1] * theta_edges_deg[1:]) * 60.0
    chi_l_mpch = np.array([float(theory.comoving_distance(cosmo, zc)) * float(cosmo.h) for zc in centers_l])
    return cosmo, {
        "z_l": z_l,
        "nz_l": nz_l,
        "z_s": z_s,
        "nz_s": nz_s,
        "alpha_mag": alpha_mag,
        "theta_edges_deg": theta_edges_deg,
        "theta_arcmin": theta_arcmin,
        "chi_l_mpch": chi_l_mpch,
    }


def test_bk2_sign_convention_9792725():
    """Verify commit 9792725's exact sign convention: bk2 = -bnabla."""
    p = clc.LagrangianBiasParams(
        b1_L=np.array([0.45, 0.84]),
        b2_L=np.array([-0.25, 0.45]),
        bs_L=np.array([-0.35, -0.60]),
        bnabla_L=np.array([-0.30, -0.70]),
    )
    eul = p.to_eulerian()
    np.testing.assert_allclose(eul["b1"], 1.0 + p.b1_L)
    np.testing.assert_allclose(eul["b2"], p.b2_L + (8.0 / 21.0) * p.b1_L)
    np.testing.assert_allclose(eul["bs"], 2.0 * p.bs_L - (4.0 / 7.0) * p.b1_L)
    np.testing.assert_allclose(eul["b3nl"], (32.0 / 315.0) * p.b1_L)
    # 9792725: O_nabla2delta = -k^2 delta_L, while spectra.NumberCounts has +bk2 k^2 P_lin
    np.testing.assert_allclose(eul["bk2"], -p.bnabla_L)
    assert np.all(eul["bk2"] > 0.0)
    # Also verify Born CMB lensing shell weights have physical O(0.1-0.5) cumulative norm
    cosmo, _ = _mini_geometry(n_l=2, n_s=2)
    from narcissus.fields import nbody
    wins = nbody.shell_windows(cosmo, np.linspace(0.0, 4500.0, 11))
    w_cmb = clc._cmb_shell_lensing_weights(cosmo, wins)
    assert 0.1 < float(np.sum(w_cmb)) < 0.6


def test_6x2pt_covariance_spd_and_cross_blocks():
    """Verify build_6x2pt_covariance is strictly SPD with physical 3x2pt x CMB cross-blocks."""
    cosmo, g = _mini_geometry(n_l=2, n_s=2)
    model = clc.SixByTwoTheoryModel(
        cosmo,
        g["z_l"],
        g["nz_l"],
        g["z_s"],
        g["nz_s"],
        g["alpha_mag"],
        g["theta_edges_deg"],
        lmax=600,
        n_ell_grid=40,
        ell_edges_kg=np.array([40, 120, 250, 400], dtype=np.float64),
        ell_edges_sk=np.array([40, 150, 400], dtype=np.float64),
        ell_edges_kk=np.array([40, 150, 400], dtype=np.float64),
    )
    b1_fid = np.array([1.45, 1.84])
    dv_fid = np.asarray(model.predict_dv(jnp.asarray(0.31), jnp.asarray(0.81 * np.sqrt(0.31 / 0.3)), jnp.asarray(b1_fid)))
    # Synthetic diagonal 3x2pt covariance large enough to dominate cosmic variance at f_sky=0.085
    diag_3x2 = np.maximum((0.50 * np.abs(dv_fid[: model.n_3x2])) ** 2, 1e-6)
    cov_3x2 = np.diag(diag_3x2)
    n0_kappa = np.full(601, 5e-8, dtype=np.float64)
    n0_kappa[:2] = 0.0

    cov_full = clc.build_6x2pt_covariance(
        model,
        cov_3x2,
        n0_kappa,
        f_sky_overlap=0.085,
        f_sky_cmb=0.67,
        f_sky_unions=0.085,
        b1_fid=b1_fid,
        n_gal_lens_arcmin2=(0.4, 0.25),
        n_gal_src_arcmin2=(1.8, 1.8),
    )
    assert cov_full.shape == (model.n_total, model.n_total)
    np.testing.assert_allclose(cov_full, cov_full.T, atol=1e-15)
    eigvals = np.linalg.eigvalsh(cov_full)
    assert float(eigvals[0]) > 0.0
    # Cross-block between 3x2pt and CMB lensing is genuinely non-zero
    cross = cov_full[: model.n_3x2, model.n_3x2 :]
    assert float(np.max(np.abs(cross))) > 0.0


def test_6x2pt_zero_bias_recovery_and_fom_gain():
    """Verify exact fiducial recovery and strict FoM(6x2pt) > FoM(5x2pt) > FoM(3x2pt)."""
    cosmo, g = _mini_geometry(n_l=2, n_s=2)
    model = clc.SixByTwoTheoryModel(
        cosmo,
        g["z_l"],
        g["nz_l"],
        g["z_s"],
        g["nz_s"],
        g["alpha_mag"],
        g["theta_edges_deg"],
        lmax=600,
        n_ell_grid=40,
        ell_edges_kg=np.array([40, 120, 250, 400], dtype=np.float64),
        ell_edges_sk=np.array([40, 150, 400], dtype=np.float64),
        ell_edges_kk=np.array([40, 150, 400], dtype=np.float64),
    )
    fid_om = float(cosmo.omega_m)
    fid_s8 = float(cosmo.sigma_8) * np.sqrt(fid_om / 0.3)
    b1_fid = np.array([1.45, 1.84])
    bs_coev = -(4.0 / 7.0) * (b1_fid - 1.0)
    b3nl_coev = (32.0 / 315.0) * (b1_fid - 1.0)
    dv_fid = np.asarray(
        model.predict_dv(
            jnp.asarray(fid_om),
            jnp.asarray(fid_s8),
            jnp.asarray(b1_fid),
            b2=jnp.zeros_like(b1_fid),
            bs=jnp.asarray(bs_coev),
            b3nl=jnp.asarray(b3nl_coev),
        )
    )

    diag_3x2 = np.maximum((0.06 * np.abs(dv_fid[: model.n_3x2])) ** 2, 1e-12)
    cov_3x2 = np.diag(diag_3x2)
    n0_kappa = np.full(601, 4e-8, dtype=np.float64)
    n0_kappa[:2] = 0.0
    cov_full = clc.build_6x2pt_covariance(
        model,
        cov_3x2,
        n0_kappa,
        f_sky_overlap=0.085,
        f_sky_cmb=0.67,
        f_sky_unions=0.085,
        b1_fid=b1_fid,
        n_gal_lens_arcmin2=(0.4, 0.25),
        n_gal_src_arcmin2=(1.8, 1.8),
    )
    mask_3x2 = clc.build_3x2pt_scale_mask(g["theta_arcmin"], g["chi_l_mpch"], n_s=2)

    fits = {}
    for probe in ("3x2pt", "5x2pt", "6x2pt"):
        m = model.build_probe_mask(mask_3x2, probe=probe, lmax_kg=400.0, lmax_sk=400.0, lmax_kk=400.0)
        fits[probe] = clc.fit_6x2pt_map_and_laplace(
            model, dv_fid, cov_full, m, bias_mode="eft_b1_b2_coev", b1_init=b1_fid
        )
        assert fits[probe]["success"]
        assert abs(fits[probe]["delta_S_8_sigma"]) < 1e-3
        assert abs(fits[probe]["delta_omega_m_sigma"]) < 1e-3

    assert fits["5x2pt"]["fom"] > fits["3x2pt"]["fom"]
    assert fits["6x2pt"]["fom"] > fits["5x2pt"]["fom"]


def test_alpha5_self_calibration_with_cmb_lensing():
    """Verify kappa_CMB x g_l tightens sigma(alpha_5) under a wide uninformative prior."""
    cosmo, g = _mini_geometry(n_l=2, n_s=2)
    model = clc.SixByTwoTheoryModel(
        cosmo,
        g["z_l"],
        g["nz_l"],
        g["z_s"],
        g["nz_s"],
        g["alpha_mag"],
        g["theta_edges_deg"],
        lmax=600,
        n_ell_grid=40,
        ell_edges_kg=np.array([40, 120, 250, 400], dtype=np.float64),
        ell_edges_sk=np.array([40, 150, 400], dtype=np.float64),
        ell_edges_kk=np.array([40, 150, 400], dtype=np.float64),
    )
    fid_om = float(cosmo.omega_m)
    fid_s8 = float(cosmo.sigma_8) * np.sqrt(fid_om / 0.3)
    b1_fid = np.array([1.45, 1.84])
    bs_coev = -(4.0 / 7.0) * (b1_fid - 1.0)
    b3nl_coev = (32.0 / 315.0) * (b1_fid - 1.0)
    dv_fid = np.asarray(
        model.predict_dv(
            jnp.asarray(fid_om),
            jnp.asarray(fid_s8),
            jnp.asarray(b1_fid),
            b2=jnp.zeros_like(b1_fid),
            bs=jnp.asarray(bs_coev),
            b3nl=jnp.asarray(b3nl_coev),
        )
    )
    diag_3x2 = np.maximum((0.06 * np.abs(dv_fid[: model.n_3x2])) ** 2, 1e-12)
    cov_3x2 = np.diag(diag_3x2)
    n0_kappa = np.full(601, 2e-8, dtype=np.float64)
    n0_kappa[:2] = 0.0
    cov_full = clc.build_6x2pt_covariance(
        model,
        cov_3x2,
        n0_kappa,
        f_sky_overlap=0.085,
        f_sky_cmb=0.23,
        f_sky_unions=0.085,
        b1_fid=b1_fid,
        n_gal_lens_arcmin2=(0.4, 0.25),
        n_gal_src_arcmin2=(1.8, 1.8),
    )
    mask_3x2 = clc.build_3x2pt_scale_mask(g["theta_arcmin"], g["chi_l_mpch"], n_s=2)
    m3 = model.build_probe_mask(mask_3x2, probe="3x2pt")
    m6 = model.build_probe_mask(mask_3x2, probe="6x2pt", lmax_kg=400.0, lmax_sk=400.0, lmax_kk=400.0)

    f3 = clc.fit_6x2pt_map_and_laplace(
        model, dv_fid, cov_full, m3, bias_mode="eft_free_bs", b1_init=b1_fid,
        free_alpha5=True, alpha5_prior=(5.42883, 3.0),
    )
    f6 = clc.fit_6x2pt_map_and_laplace(
        model, dv_fid, cov_full, m6, bias_mode="eft_free_bs", b1_init=b1_fid,
        free_alpha5=True, alpha5_prior=(5.42883, 3.0),
    )
    assert f6["sigma_params"]["alpha_5"] < f3["sigma_params"]["alpha_5"]
    assert f6["sigma_params"]["dbs_2"] < f3["sigma_params"]["dbs_2"]


def test_cmb_qe_hardening_foreground_suppression():
    """Verify bias-hardened and gradient-cleaned TT QEs suppress correlated foreground bias."""
    nside = 64
    lmax_c = 128
    lmax_o = 64
    lmin_c = 10
    npix = sht.nside2npix(nside)

    # Smooth toy correlated matter/galaxy and kappa_CMB field on nside=64
    ls = np.arange(lmax_c + 1, dtype=np.float64)
    cl_m = np.where(ls >= 2, 1e-4 / (ls + 10.0) ** 1.5, 0.0)
    k0, k1 = jax.random.split(jax.random.key(42))
    delta_m = np.asarray(cmb.gaussian_map(jnp.asarray(cl_m), nside, key=k0, lmax=lmax_c))
    delta_m = delta_m / max(float(np.std(delta_m)), 1e-12) * 0.25
    kappa_shells = 0.08 * delta_m
    lens_maps = np.stack([1.5 * delta_m], axis=0)
    src_alm = np.asarray(sht.map2alm(jnp.asarray(0.05 * delta_m), lmax_o, niter=1))[None, :]
    cl_kk_th = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(kappa_shells), lmax_c, niter=1))) * 1.2

    res = clc.run_qe_foreground_closure(
        delta_m[None, :],
        kappa_shells,
        lens_maps,
        src_alm,
        np.array([0.85]),
        cl_kk_th,
        nside=nside,
        lmax_cmb=lmax_c,
        lmin_cmb=lmin_c,
        lmax_out=lmax_o,
        nlev_t_uk_arcmin=10.0,
        nlev_grad_uk_arcmin=20.0,
        fwhm_arcmin=30.0,
        tsz_rms_uk=40.0,
        cib_rms_uk=30.0,
        n_cmb_sims=3,
        seed=123,
        nthreads=1,
    )
    sel = (res["ell"] >= 10) & (res["ell"] <= 50)
    w_ell = 2.0 * res["ell"][sel] + 1.0
    # Signed band-averaged bias (cancels zero-mean <T_len * fg * g> variance in small n_cmb_sims)
    bias_plain = abs(float(np.sum(w_ell * res["delta_kg_mean"]["tsz"]["plain"][0, sel]) / np.sum(w_ell)))
    bias_psh = abs(float(np.sum(w_ell * res["delta_kg_mean"]["tsz"]["psh"][0, sel]) / np.sum(w_ell)))
    bias_prh = abs(float(np.sum(w_ell * res["delta_kg_mean"]["tsz"]["prh"][0, sel]) / np.sum(w_ell)))
    bias_gc = abs(float(np.sum(w_ell * res["delta_kg_mean"]["tsz"]["gc"][0, sel]) / np.sum(w_ell)))

    # Hardening and gradient-cleaning must strongly suppress the systematic correlated foreground bias
    assert bias_plain > 0.0
    assert bias_psh < bias_plain
    assert bias_prh < bias_plain
    assert bias_gc < bias_plain
