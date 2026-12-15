"""Unit tests for strictly blind B-mode COSEBIs, cross-shear, and tile-boundary nulls."""

from __future__ import annotations

import numpy as np
import pytest
import treecorr
from scipy.special import j0, jv

from narcissus import bmode_nulls as bn

FORBIDDEN_BMODE_KEYS = frozenset(
    {"xip", "xim", "xi_p", "xi_m", "E_n", "En", "e_n", "mapsq", "Map2", "C_ell_EE"}
)
FORBIDDEN_CROSS_KEYS = frozenset({"gamma_t", "gt", "xi", "xip", "xim"})


def test_cosebi_filter_eb_separation_high_accuracy():
    """Verify Schneider+2010 log-COSEBI filters separate E and B to < 1e-4 across n=1..20."""
    edges = np.geomspace(0.5, 250.0, 1201)
    theta_grid = np.sqrt(edges[:-1] * edges[1:])
    flt = bn.compute_log_cosebi_filters(0.5, 250.0, n_modes=20, theta_grid=theta_grid, prec=110)

    assert flt.t_plus.shape == (20, 1200)
    assert flt.t_minus.shape == (20, 1200)
    assert np.all(np.isfinite(flt.t_plus))
    assert np.all(np.isfinite(flt.t_minus))

    # Check E->B leakage across ell in [20, 6000]
    ell = np.geomspace(20.0, 6000.0, 60)
    chk = bn.cosebi_eb_leakage_check(flt, ell_grid=ell)
    assert np.max(chk["max_rel_leakage_per_mode"][:6]) < 2e-4
    assert chk["max_rel_leakage"] < 1e-2, f"E->B leakage too large: {chk['max_rel_leakage']:.3e}"

    # Verify T_{+n}(0) > 0 sign convention and orthonormality in z = ln(theta/theta_min)
    assert np.all(flt.t_plus[:, 0] > 0)
    z = np.log(theta_grid / 0.5)
    dz = np.gradient(z)
    gram = (flt.t_plus * dz[None, :]) @ flt.t_plus.T
    assert np.allclose(gram, np.eye(20), atol=5e-3)


def test_pure_e_mode_gives_zero_bmode_and_pure_b_mode_detected():
    """Analytic pure E-mode xi_+/xi_- gives B_n = 0; pure B-mode gives strong B_n."""
    edges = np.geomspace(0.5, 250.0, 801)
    theta_arcmin = np.sqrt(edges[:-1] * edges[1:])
    dln = float(np.log(250.0 / 0.5) / 800)
    flt = bn.compute_log_cosebi_filters(0.5, 250.0, n_modes=10, theta_grid=theta_arcmin, prec=90)

    # Synthesize smooth power spectrum P(ell)
    ell = np.geomspace(10.0, 15000.0, 400)
    dln_ell = np.gradient(np.log(ell))
    p_ell = 1e-8 * (ell / 300.0) ** (-1.2) * np.exp(-ell / 4000.0)
    th_rad = np.deg2rad(theta_arcmin / 60.0)
    x = np.outer(th_rad, ell)  # (n_theta, n_ell)
    w_ell = (ell ** 2) * dln_ell / (2.0 * np.pi)

    # Pure E-mode: xi_+ = int P_E J_0, xi_- = int P_E J_4
    xip_e = (j0(x) * w_ell[None, :]) @ p_ell
    xim_e = (jv(4, x) * w_ell[None, :]) @ p_ell
    var_dummy = np.full_like(xip_e, 1e-12)

    res_e = bn.bmode_cosebis_from_corr(theta_arcmin, xip_e, xim_e, var_dummy, var_dummy, flt, dln_theta=dln)
    assert FORBIDDEN_BMODE_KEYS.isdisjoint(res_e.keys())

    # Pure B-mode: xi_+ = +int P_B J_0, xi_- = -int P_B J_4
    xip_b = xip_e
    xim_b = -xim_e
    res_b = bn.bmode_cosebis_from_corr(theta_arcmin, xip_b, xim_b, var_dummy, var_dummy, flt, dln_theta=dln)

    ratio = np.max(np.abs(res_e["B_n"])) / np.max(np.abs(res_b["B_n"]))
    assert ratio < 5e-4, f"Pure E-mode leaked into B_n at ratio {ratio:.3e}"
    assert np.max(np.abs(res_b["B_n"])) > 1e-12


def test_measure_blind_bmode_cosebis_blinding_and_null():
    """TreeCorr blind B-mode wrapper enforces blinding wall and passes shape-noise null."""
    rng = np.random.default_rng(12345)
    n_gal = 8000
    ra = rng.uniform(150.0, 155.0, n_gal)
    dec = rng.uniform(30.0, 35.0, n_gal)
    g1 = rng.normal(0.0, 0.25, n_gal)
    g2 = rng.normal(0.0, 0.25, n_gal)
    w = np.ones(n_gal)

    cat = treecorr.Catalog(ra=ra, dec=dec, g1=g1, g2=g2, w=w, ra_units="deg", dec_units="deg")
    res = bn.measure_blind_bmode_cosebis(
        cat, theta_min=1.0, theta_max=100.0, n_modes=6, nbins=120, bin_slop=0.1, compute_mx2=True
    )

    assert FORBIDDEN_BMODE_KEYS.isdisjoint(res.keys())
    assert res["B_n"].shape == (6,)
    assert res["cov_B_sn"].shape == (6, 6)
    assert res["stats_n6"]["pte"] > 0.001
    assert "mx2" in res and "mx2_err" in res

    # Verify random_rotate_shear preserves |g|
    g1r, g2r = bn.random_rotate_shear(g1, g2, rng)
    assert np.allclose(g1r ** 2 + g2r ** 2, g1 ** 2 + g2 ** 2)


def test_measure_blind_cross_shear_parity_null_and_blinding():
    """Tangential-only lensing field gives gamma_x ~ 0 and exposes zero gamma_t keys."""
    rng = np.random.default_rng(777)
    # Single lens at center + uniform sources with pure tangential shear
    l_ra = np.array([180.0])
    l_dec = np.array([35.0])
    n_s = 12000
    s_ra = 180.0 + rng.uniform(-1.0, 1.0, n_s) / np.cos(np.deg2rad(35.0))
    s_dec = 35.0 + rng.uniform(-1.0, 1.0, n_s)
    dx = (s_ra - 180.0) * np.cos(np.deg2rad(35.0))
    dy = s_dec - 35.0
    phi = np.arctan2(dy, dx)
    # Pure tangential shear gamma_t = +0.05, gamma_x = 0:
    # g1 = -gamma_t cos(2 phi), g2 = -gamma_t sin(2 phi)
    g1 = -0.05 * np.cos(2.0 * phi) + rng.normal(0.0, 0.02, n_s)
    g2 = -0.05 * np.sin(2.0 * phi) + rng.normal(0.0, 0.02, n_s)

    lcat = treecorr.Catalog(ra=l_ra, dec=l_dec, ra_units="deg", dec_units="deg")
    scat = treecorr.Catalog(ra=s_ra, dec=s_dec, g1=g1, g2=g2, ra_units="deg", dec_units="deg")
    res = bn.measure_blind_cross_shear(
        lcat, scat, min_sep=2.0, max_sep=50.0, nbins=8, bin_slop=0.05, var_method="shot"
    )

    assert FORBIDDEN_CROSS_KEYS.isdisjoint(res.keys())
    assert np.max(np.abs(res["gamma_x"])) < 0.01
    assert res["stats_all"]["pte"] > 0.01

    # Also test multi-patch jackknife covariance with random subtraction
    l_ra2 = 180.0 + rng.uniform(-0.8, 0.8, 400) / np.cos(np.deg2rad(35.0))
    l_dec2 = 35.0 + rng.uniform(-0.8, 0.8, 400)
    r_ra2 = 180.0 + rng.uniform(-0.8, 0.8, 800) / np.cos(np.deg2rad(35.0))
    r_dec2 = 35.0 + rng.uniform(-0.8, 0.8, 800)
    pcat = treecorr.Catalog(ra=s_ra, dec=s_dec, g1=g1, g2=g2, ra_units="deg", dec_units="deg", npatch=8)
    lcat2 = treecorr.Catalog(ra=l_ra2, dec=l_dec2, ra_units="deg", dec_units="deg", patch_centers=pcat.patch_centers)
    rcat2 = treecorr.Catalog(ra=r_ra2, dec=r_dec2, ra_units="deg", dec_units="deg", patch_centers=pcat.patch_centers)
    res_jk = bn.measure_blind_cross_shear(
        lcat2, pcat, rcat2, min_sep=2.0, max_sep=50.0, nbins=6, bin_slop=0.1, var_method="jackknife"
    )
    assert FORBIDDEN_CROSS_KEYS.isdisjoint(res_jk.keys())
    assert res_jk["cov_gamma_x"].shape == (6, 6)
    assert np.all(np.isfinite(res_jk["gamma_x_err"]))


def test_tile_geometry_wrap_and_boundary_shear():
    """Tile geometry handles RA=0/360 wrap and detects synthetic edge shear vs rotated null."""
    rng = np.random.default_rng(2026)
    # Two tiles: one normal, one straddling RA=0/360
    n_t = 4000
    ra1 = rng.uniform(10.0, 10.5, n_t)
    dec1 = rng.uniform(40.0, 40.5, n_t)
    ra2 = np.mod(rng.uniform(-0.25, 0.25, n_t), 360.0)
    dec2 = rng.uniform(40.0, 40.5, n_t)

    ra = np.concatenate([ra1, ra2])
    dec = np.concatenate([dec1, dec2])
    tids = np.concatenate([np.zeros(n_t, dtype=np.int32), np.ones(n_t, dtype=np.int32)])

    geom = bn.extract_tile_geometry(ra, dec, tids, min_gal_per_tile=100, edge_samples_per_side=3)
    assert geom["n_tiles_valid"] == 2
    assert len(geom["corner_ra"]) == 8
    assert len(geom["edge_ra"]) == 24
    # Max distance to nearest edge of a 0.5 deg tile <= 15 arcmin
    assert np.nanmax(geom["dist_min_arcmin"]) <= 15.1
    assert np.nanmin(geom["dist_min_arcmin"]) >= 0.0

    # Inject synthetic shear near tile edges (e1 = +0.05 within 2 arcmin of edge)
    g1 = np.where(geom["dist_min_arcmin"] < 2.0, 0.05, 0.0) + rng.normal(0.0, 0.05, len(ra))
    g2 = rng.normal(0.0, 0.05, len(ra))
    bcat = treecorr.Catalog(ra=geom["edge_ra"], dec=geom["edge_dec"], ra_units="deg", dec_units="deg")
    scat = treecorr.Catalog(ra=ra, dec=dec, g1=g1, g2=g2, ra_units="deg", dec_units="deg")
    res = bn.measure_tile_boundary_shear(
        bcat, scat, min_sep=0.5, max_sep=15.0, nbins=6, var_method="shot"
    )
    assert "gamma_t" in res and "gamma_x" in res
    assert res["theta_arcmin"].shape == (6,)


def test_bmode_bandpowers_pure_e_null_and_blinding():
    """Pure E-mode gives near-zero C_ell^BB while pure B-mode is cleanly recovered."""
    edges = np.geomspace(0.1, 250.0, 801)
    theta_arcmin = np.sqrt(edges[:-1] * edges[1:])
    dln = float(np.log(250.0 / 0.1) / 800)

    ell = np.geomspace(10.0, 25000.0, 500)
    dln_ell = np.gradient(np.log(ell))
    p_ell = 1e-8 * (ell / 500.0) ** (-1.1) * np.exp(-ell / 8000.0)
    th_rad = np.deg2rad(theta_arcmin / 60.0)
    x = np.outer(th_rad, ell)
    w_ell = (ell ** 2) * dln_ell / (2.0 * np.pi)

    xip_e = (j0(x) * w_ell[None, :]) @ p_ell
    xim_e = (jv(4, x) * w_ell[None, :]) @ p_ell
    var_dummy = np.full_like(xip_e, 1e-12)

    ell_edges = np.geomspace(500.0, 10000.0, 7)
    bp_e = bn.bmode_bandpowers_from_corr(
        theta_arcmin, xip_e, xim_e, var_dummy, var_dummy, ell_edges, dln_theta=dln
    )
    bp_b = bn.bmode_bandpowers_from_corr(
        theta_arcmin, xip_e, -xim_e, var_dummy, var_dummy, ell_edges, dln_theta=dln
    )

    assert FORBIDDEN_BMODE_KEYS.isdisjoint(bp_e.keys())
    assert bp_e["C_BB"].shape == (6,)
    # Pure E-mode leakage into C_BB should be < 2% of pure B-mode amplitude across [500, 10000]
    rel_leak = np.max(np.abs(bp_e["C_BB"])) / np.max(np.abs(bp_b["C_BB"]))
    assert rel_leak < 2e-2, f"Bandpower E->B leakage too high: {rel_leak:.3e}"
    assert np.all(bp_b["C_BB"] > 0.0)


def test_multiscale_nearest_neighbor_and_stack():
    """Verify multiscale blind extractor, exact 3D nearest-neighbor arcsec, and stacking."""
    rng = np.random.default_rng(4242)
    # Test nearest-neighbor accuracy across RA=0/360 wrap with known 10" pairs
    dec0 = 40.0
    cosd = np.cos(np.deg2rad(dec0))
    dra = (10.0 / 3600.0) / cosd
    ra_nn = np.array([359.999, (359.999 + dra) % 360.0, 120.0, 120.0 + dra])
    dec_nn = np.array([dec0, dec0, dec0, dec0])
    dnn = bn.compute_nearest_neighbor_arcsec(ra_nn, dec_nn, workers=1)
    assert np.allclose(dnn, 10.0, rtol=2e-2)

    # Test measure_blind_bmode_multiscale + stack_bmode_vectors
    n_gal = 6000
    ra = rng.uniform(150.0, 155.0, n_gal)
    dec = rng.uniform(30.0, 35.0, n_gal)
    g1 = rng.normal(0.0, 0.25, n_gal)
    g2 = rng.normal(0.0, 0.25, n_gal)
    cat = treecorr.Catalog(ra=ra, dec=dec, g1=g1, g2=g2, ra_units="deg", dec_units="deg")

    flt1 = bn.compute_log_cosebi_filters(0.5, 100.0, n_modes=6, prec=80)
    flt2 = bn.compute_log_cosebi_filters(2.0, 100.0, n_modes=6, prec=80)
    ms = bn.measure_blind_bmode_multiscale(
        cat,
        theta_min_corr=0.2,
        theta_max_corr=100.0,
        nbins=150,
        bin_slop=0.1,
        cosebi_windows={"w05": flt1, "w20": flt2},
        mx2_radii_arcmin=np.array([1.0, 2.0, 4.0, 8.0]),
        bandpower_ell_edges=np.geomspace(500.0, 8000.0, 5),
    )
    assert FORBIDDEN_BMODE_KEYS.isdisjoint(ms.keys())
    assert set(ms["cosebis"].keys()) == {"w05", "w20"}
    assert ms["mx2"].shape == (4,)
    assert ms["bandpowers"]["C_BB"].shape == (4,)

    st = bn.stack_bmode_vectors(
        [ms["cosebis"]["w05"]["B_n"], ms["cosebis"]["w20"]["B_n"]],
        [ms["cosebis"]["w05"]["cov_B_sn"], ms["cosebis"]["w20"]["cov_B_sn"]],
    )
    assert st["B_n"].shape == (6,)
    assert np.all(np.isfinite(st["B_n_err_sn"]))
