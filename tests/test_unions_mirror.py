"""Unit tests for UNIONS SkyConditions and 3x2pt systematics-injected mocks."""

from __future__ import annotations

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.contracts.conditions import SkyConditions, Spin2Convention
from narcissus.surveys.unions_sky import HealpixSkyConditions
from narcissus.unions_mocks import (
    LensBinSpec,
    PsfSystematicsParams,
    apply_photoz_scatter_to_shells,
    healpix_pixel_aspect_ratios,
    synthesize_unions_3x2pt_mock,
    wiener_filter_spin2_map,
)


def _make_toy_sky(nside: int = 32) -> HealpixSkyConditions:
    npix = hp.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    fp = (theta < np.deg2rad(60.0)).astype(np.float32)
    rng = np.random.default_rng(11)
    maps = {
        "psf_e1": (rng.normal(0.0, 0.02, size=npix) * fp).astype(np.float32),
        "psf_e2": (rng.normal(0.0, 0.02, size=npix) * fp).astype(np.float32),
        "star_dg1": (rng.normal(0.0, 0.005, size=npix) * fp).astype(np.float32),
        "star_dg2": (rng.normal(0.0, 0.005, size=npix) * fp).astype(np.float32),
        "psf_q1": (rng.normal(0.0, 0.002, size=npix) * fp).astype(np.float32),
        "psf_q2": (rng.normal(0.0, 0.002, size=npix) * fp).astype(np.float32),
        "star_m41_psf": (rng.normal(0.0, 0.01, size=npix) * fp).astype(np.float32),
        "star_m42_psf": (rng.normal(0.0, 0.01, size=npix) * fp).astype(np.float32),
        "ebv_dust": (rng.uniform(0.01, 0.06, size=npix) * fp).astype(np.float32),
        "sigma_e1_pix": np.where(fp > 0, 0.01, 0.0).astype(np.float32),
        "sigma_e2_pix": np.where(fp > 0, 0.01, 0.0).astype(np.float32),
    }
    return HealpixSkyConditions(
        nside=nside, spin2=Spin2Convention.IAU, footprint_mask=fp, maps=maps
    )


def test_healpix_sky_conditions_protocol_and_query() -> None:
    sky = _make_toy_sky(nside=32)
    assert isinstance(sky, SkyConditions)
    assert sky.area_deg2 > 0.0
    q = sky.query(np.array([10.0, 20.0]), np.array([70.0, -70.0]), ["footprint_mask", "psf_e1"])
    assert q["footprint_mask"][0] == 1.0
    assert q["footprint_mask"][1] == 0.0
    assert q["psf_e1"].shape == (2,)


def test_photoz_scatter_preserves_normalization() -> None:
    z = np.linspace(0.1, 1.1, 11)
    nz = np.zeros_like(z)
    nz[5] = 1.0
    broad = apply_photoz_scatter_to_shells(z, nz, sigma_z0=0.05)
    np.testing.assert_allclose(np.sum(broad), 1.0, atol=1e-12)
    assert broad[5] < 1.0 and broad[4] > 0.0 and broad[6] > 0.0


def test_synthesize_unions_3x2pt_mock_injects_psf_and_lenses() -> None:
    nside = 32
    lmax = 64
    npix = hp.nside2npix(nside)
    sky = _make_toy_sky(nside=nside)

    rng = np.random.default_rng(42)
    deltas = rng.normal(0.0, 0.1, size=(3, npix))
    kappa = np.zeros((1, npix), dtype=np.float64)

    psf_sys = PsfSystematicsParams(alpha=0.05, beta=1.2, eta=0.3, noise_var_scale=0.0)
    lens_spec = LensBinSpec(
        name="frostz_0",
        nz_shells=np.array([0.2, 0.6, 0.2]),
        bias=1.6,
        alpha_mag=0.4,
        nbar_arcmin2=1.0,
        sp_coeffs={"ebv_dust": -0.05},
    )
    mock = synthesize_unions_3x2pt_mock(
        deltas,
        kappa,
        sky,
        lens_bins=[lens_spec],
        psf_sys=psf_sys,
        lmax=lmax,
        seed=7,
    )
    fp = sky.footprint_pixels
    expected_e1 = (
        0.05 * sky.maps["psf_e1"][fp]
        + 1.2 * sky.maps["star_dg1"][fp]
        + 0.3 * sky.maps["psf_q1"][fp]
    )
    np.testing.assert_allclose(mock.e1_fp[0], expected_e1, atol=1e-6)
    assert mock.lens_delta_fp.shape == (1, fp.size)
    assert np.all(np.isfinite(mock.lens_delta_fp))


def test_wiener_filter_spin2_suppresses_white_noise_and_preserves_signal() -> None:
    nside = 32
    lmax = 64
    npix = hp.nside2npix(nside)
    sky = _make_toy_sky(nside=nside)
    fp = sky.footprint_pixels
    rng = np.random.default_rng(123)

    # Pure white noise should be strongly suppressed
    n1 = rng.normal(0.0, 0.01, size=fp.size)
    n2 = rng.normal(0.0, 0.01, size=fp.size)
    res_noise = wiener_filter_spin2_map(
        n1, n2, fp, nside=nside, lmax=lmax, noise_ell_range=(35, 60), smooth_width=7
    )
    assert res_noise.var_wiener < 0.25 * res_noise.var_raw

    # Low-ell physical E-mode signal + white noise: Wiener preserves signal and improves MSE
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl_sig = np.where((ell >= 2) & (ell <= 20), 1e-4 / np.maximum(ell, 1.0) ** 2, 0.0)
    n_alm = hp.Alm.getsize(lmax)
    ell_alm, m_alm = hp.Alm.getlm(lmax)
    sig_alm = np.sqrt(cl_sig[ell_alm])
    alm_e = np.where(
        m_alm == 0,
        sig_alm * rng.normal(size=n_alm),
        sig_alm * (rng.normal(size=n_alm) + 1j * rng.normal(size=n_alm)) / np.sqrt(2.0),
    )
    q_s, u_s = hp.alm2map_spin([alm_e, np.zeros_like(alm_e)], nside, 2, lmax)
    s1_true, s2_true = -q_s[fp], u_s[fp]
    obs1 = s1_true + rng.normal(0.0, 0.002, size=fp.size)
    obs2 = s2_true + rng.normal(0.0, 0.002, size=fp.size)

    res_sig = wiener_filter_spin2_map(
        obs1, obs2, fp, nside=nside, lmax=lmax, noise_ell_range=(35, 60), smooth_width=7
    )
    mse_raw = float(np.mean((obs1 - s1_true) ** 2 + (obs2 - s2_true) ** 2))
    mse_w = float(np.mean((res_sig.e1_wiener - s1_true) ** 2 + (res_sig.e2_wiener - s2_true) ** 2))
    assert mse_w < 0.5 * mse_raw
    assert 0.0 < res_sig.signal_var_fraction < 1.0


def test_anisotropic_m4_and_wiener_star_dg_injection() -> None:
    nside = 32
    lmax = 64
    npix = hp.nside2npix(nside)
    sky = _make_toy_sky(nside=nside)
    fp = sky.footprint_pixels
    sky.maps["star_dg1_wiener"] = 0.2 * sky.maps["star_dg1"]
    sky.maps["star_dg2_wiener"] = 0.2 * sky.maps["star_dg2"]

    psf_sys = PsfSystematicsParams(
        beta=0.737,
        gamma_m41=-0.02,
        gamma_m42=-0.06,
        use_wiener_star_dg=True,
        noise_var_scale=0.0,
    )
    mock = synthesize_unions_3x2pt_mock(
        np.zeros((1, npix)), np.zeros((1, npix)), sky, psf_sys=psf_sys, lmax=lmax, seed=9
    )
    exp1 = 0.737 * 0.2 * sky.maps["star_dg1"][fp] - 0.02 * sky.maps["star_m41_psf"][fp]
    exp2 = 0.737 * 0.2 * sky.maps["star_dg2"][fp] - 0.06 * sky.maps["star_m42_psf"][fp]
    np.testing.assert_allclose(mock.e1_fp[0], exp1, atol=1e-6)
    np.testing.assert_allclose(mock.e2_fp[0], exp2, atol=1e-6)


def test_healpix_pixel_aspect_ratios_polar_elongation() -> None:
    nside = 64
    # Mid-high latitude pixel (Dec ~ 45 deg) should be N-S elongated (aspect > 1)
    pix_mid = np.array([hp.ang2pix(nside, np.deg2rad(45.0), 0.0)])
    pix_eq = np.array([hp.ang2pix(nside, np.deg2rad(90.0), 0.0)])
    _, _, r_mid = healpix_pixel_aspect_ratios(nside, pix_mid)
    _, _, r_eq = healpix_pixel_aspect_ratios(nside, pix_eq)
    assert r_mid[0] > 1.15
    assert r_eq[0] < 1.05
