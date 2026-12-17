"""Unit tests for multi-epoch DCR coadd broadening and astrometric E/B anisoplanatism."""

from __future__ import annotations

import galsim
import numpy as np
import pytest

from narcissus.images.psf.multiepoch_dcr_aniso import (
    MAUNAKEA_LAT_DEG,
    MAUNAKEA_LON_DEG,
    UNIONS_K_DCR_ARCSEC,
    anisoplanatism_coadd_shear_impact,
    astrometric_vector_2pt,
    coadd_dcr_moment_shift,
    dcr_dispersion_tensor,
    decompose_vector_eb_modes,
    exposure_zenith_and_parallactic,
    propagate_multiepoch_dcr_to_shear,
    simulate_multiepoch_dcr_coadd_vs_joint,
)


def _mjd_for_lst(lst_deg: float, lon_deg: float = MAUNAKEA_LON_DEG) -> float:
    """Return an MJD near 59000 whose LST at lon_deg matches lst_deg."""
    # GMST(d) = 280.46061837 + 360.98564736629 * d
    gmst_target = (lst_deg - lon_deg) % 360.0
    d0 = 59000.0 - 51544.5
    gmst0 = (280.46061837 + 360.98564736629 * d0) % 360.0
    delta_deg = (gmst_target - gmst0) % 360.0
    return 59000.0 + delta_deg / 360.98564736629


def test_exposure_zenith_and_parallactic_meridian_and_west() -> None:
    """Verify exact zenith angle, parallactic angle sign, and airmass at Maunakea."""
    ra = 180.0
    # 1. Meridian transit north of zenith (dec = 50 > lat = 19.8253) -> zenith is due South (q = pi)
    mjd_merid = _mjd_for_lst(ra)
    g_north = exposure_zenith_and_parallactic([ra], [50.0], [mjd_merid])
    assert np.isclose(np.rad2deg(g_north["z_rad"][0]), 50.0 - MAUNAKEA_LAT_DEG, atol=1e-4)
    assert np.isclose(g_north["tanz_sinq"][0], 0.0, atol=1e-5)
    assert g_north["tanz_cosq"][0] < 0.0  # South
    assert np.isclose(g_north["tanz_cosq"][0], -np.tan(np.deg2rad(50.0 - MAUNAKEA_LAT_DEG)), atol=1e-4)

    # 2. Meridian transit south of zenith (dec = 0 < lat = 19.8253) -> zenith is due North (q = 0)
    g_south = exposure_zenith_and_parallactic([ra], [0.0], [mjd_merid])
    assert np.isclose(np.rad2deg(g_south["z_rad"][0]), MAUNAKEA_LAT_DEG, atol=1e-4)
    assert np.isclose(g_south["tanz_sinq"][0], 0.0, atol=1e-5)
    assert g_south["tanz_cosq"][0] > 0.0  # North

    # 3. Object 2 hours West of meridian (HA = +30 deg) -> zenith is East of object (tanz_sinq > 0)
    mjd_west = _mjd_for_lst((ra + 30.0) % 360.0)
    g_west = exposure_zenith_and_parallactic([ra], [50.0], [mjd_west])
    assert g_west["ha_rad"][0] > 0.0
    assert g_west["tanz_sinq"][0] > 0.0
    assert np.isclose(
        np.hypot(g_west["tanz_sinq"][0], g_west["tanz_cosq"][0]),
        g_west["tan_z"][0],
        rtol=1e-10,
    )


def test_parallel_axis_theorem_matches_galsim_coadd_moments() -> None:
    """Verify coadd_dcr_moment_shift matches exact second moments of a 5-exposure GalSim coadd."""
    vx = np.array([-0.6, -0.2, 0.1, 0.4, 0.7])
    vy = np.array([-0.9, -0.5, -0.6, -0.7, -1.1])
    delta_gr = -1.0
    k_dcr = 0.05  # exaggerated for clean numerical verification
    sigma_psf = 0.30
    t_psf = 2.0 * sigma_psf ** 2

    sxx, syy, sxy = dcr_dispersion_tensor(vx, vy)
    pred = coadd_dcr_moment_shift(sxx, syy, sxy, delta_gr=delta_gr, k_dcr=k_dcr, t_psf=t_psf)

    # Render exact 5-exposure Gaussian coadd on fine grid and measure unweighted second moments
    pix_scale = 0.05
    nx = 128
    base = galsim.Gaussian(sigma=sigma_psf)
    dx_k = -k_dcr * delta_gr * (vx - np.mean(vx))
    dy_k = -k_dcr * delta_gr * (vy - np.mean(vy))
    coadd = np.zeros((nx, nx), dtype=np.float64)
    for dx, dy in zip(dx_k, dy_k):
        img = base.shift(dx=float(dx), dy=float(dy)).drawImage(nx=nx, ny=nx, scale=pix_scale, method="no_pixel")
        coadd += img.array / len(vx)
    coadd /= np.sum(coadd)

    grid = (np.arange(nx) - (nx - 1) / 2.0) * pix_scale
    xx, yy = np.meshgrid(grid, grid)
    mx = np.sum(coadd * xx)
    my = np.sum(coadd * yy)
    m_xx = np.sum(coadd * (xx - mx) ** 2)
    m_yy = np.sum(coadd * (yy - my) ** 2)
    m_xy = np.sum(coadd * (xx - mx) * (yy - my))

    dt_num = (m_xx + m_yy) - t_psf
    de1_num = (m_xx - m_yy) / t_psf
    de2_num = (2.0 * m_xy) / t_psf

    assert np.isclose(dt_num, float(pred.delta_t_arcsec2), rtol=1e-2)
    assert np.isclose(de1_num, float(pred.delta_e1), rtol=2e-2)
    assert np.isclose(de2_num, float(pred.delta_e2), rtol=2e-2)


def test_dcr_dispersion_tensor_single_exposure_is_zero() -> None:
    """A single exposure has identically zero multi-epoch dispersion."""
    assert dcr_dispersion_tensor(np.array([0.4]), np.array([-0.8])) == (0.0, 0.0, 0.0)


def _generate_pure_eb_vector_field(
    mode: str,
    n_grid: int = 128,
    box_arcmin: float = 60.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic pure E-mode (grad Phi) or pure B-mode (curl Psi) 2D vector field."""
    rng = np.random.default_rng(seed)
    kx = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=box_arcmin / n_grid)
    ky = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=box_arcmin / n_grid)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY
    # Gaussian-filtered random scalar potential with correlation length ~4 arcmin
    white = np.fft.fftn(rng.standard_normal((n_grid, n_grid)))
    filt = np.exp(-0.5 * K2 * (3.5 ** 2))
    phi_k = white * filt

    if mode == "E":
        vx_k = 1j * KX * phi_k
        vy_k = 1j * KY * phi_k
    elif mode == "B":
        vx_k = -1j * KY * phi_k
        vy_k = 1j * KX * phi_k
    else:
        raise ValueError(mode)

    vx = np.fft.ifftn(vx_k).real
    vy = np.fft.ifftn(vy_k).real
    # Normalize RMS to 1.0
    rms = np.sqrt(0.5 * (np.var(vx) + np.var(vy)))
    vx /= rms
    vy /= rms

    # Subsample 900 random points in interior to avoid periodic wrap artifacts
    idx_x = rng.integers(8, n_grid - 8, size=900)
    idx_y = rng.integers(8, n_grid - 8, size=900)
    x_pos = idx_x * (box_arcmin / n_grid)
    y_pos = idx_y * (box_arcmin / n_grid)
    return x_pos, y_pos, vx[idx_x, idx_y], vy[idx_x, idx_y]


@pytest.mark.parametrize("mode", ["E", "B"])
def test_decompose_vector_eb_modes_recovers_pure_fields(mode: str) -> None:
    """Verify exact spin-1 E/B decomposition separates pure curl-free E and pure div-free B."""
    x, y, vx, vy = _generate_pure_eb_vector_field(mode=mode, seed=101 if mode == "E" else 202)
    edges = np.geomspace(1.0, 22.0, 13)
    res = astrometric_vector_2pt(x, y, vx, vy, edges)
    xi_e, xi_b = decompose_vector_eb_modes(res["theta_arcmin"], res["xi_par"], res["xi_perp"])

    # At small scales (first 3 bins, theta ~ 1-3 arcmin), signal should be >85% in the true mode
    e_sig = float(np.nanmean(xi_e[:3]))
    b_sig = float(np.nanmean(xi_b[:3]))
    if mode == "E":
        assert e_sig > 0.3
        assert abs(b_sig) < 0.15 * e_sig
    else:
        assert b_sig > 0.3
        assert abs(e_sig) < 0.15 * b_sig


def test_anisoplanatism_coadd_shear_impact_scaling() -> None:
    """Verify N_exp=1 null and quadratic/quartic scaling of anisoplanatism shear impact."""
    xi_e = np.array([1.0e-4, 5.0e-5, 1.0e-5])  # (10 mas)^2 = 1e-4 arcsec^2
    xi_b = np.zeros_like(xi_e)

    r1 = anisoplanatism_coadd_shear_impact(xi_e, xi_b, sigma_atmo_axis_arcsec=0.010, n_exp=1.0)
    assert r1["delta_t_aniso_arcsec2"] == 0.0
    assert r1["max_delta_xi_b"] == 0.0

    r5 = anisoplanatism_coadd_shear_impact(xi_e, xi_b, sigma_atmo_axis_arcsec=0.010, n_exp=5.0)
    r5_2x = anisoplanatism_coadd_shear_impact(4.0 * xi_e, xi_b, sigma_atmo_axis_arcsec=0.020, n_exp=5.0)
    assert np.isclose(r5_2x["delta_t_aniso_arcsec2"] / r5["delta_t_aniso_arcsec2"], 4.0)
    assert np.isclose(r5_2x["max_delta_xi_b"] / r5["max_delta_xi_b"], 16.0)
    # 10 mas per axis gives tiny Delta xi_B ~ 1e-8 << 1e-5
    assert r5["max_delta_xi_b"] < 1.0e-7


def test_propagate_multiepoch_dcr_to_shear_and_galsim_smoke() -> None:
    """Verify propagation structure and fast paired-CRN 5-exposure GalSim verification."""
    bin_stats = {
        "S1": {"mean_gr": 0.65, "std_gr": 0.30, "dm_per_dt_over_t_mcal": -0.80, "t_psf_over_t_gal": 0.70},
        "S4": {"mean_gr": 0.50, "std_gr": 0.35, "dm_per_dt_over_t_mcal": -1.35, "t_psf_over_t_gal": 1.15},
    }
    prop = propagate_multiepoch_dcr_to_shear(0.08, 0.04, 0.01, bin_stats)
    assert prop["passes_all_unions_budgets"]
    assert prop["bins"]["S4"]["dm_metacal"] < 0.0
    assert prop["bins"]["S4"]["dc1_metacal"] > 0.0  # sigma_xx > sigma_yy -> +e1 elongation

    # Fast GalSim 5-exposure smoke test with exaggerated E-W dispersion to verify sign and recovery
    sim = simulate_multiepoch_dcr_coadd_vs_joint(
        tanz_sinq_epochs=np.array([-1.2, -0.6, 0.0, 0.6, 1.2]),
        tanz_cosq_epochs=np.array([-0.5, -0.5, -0.5, -0.5, -0.5]),
        delta_gr=-1.0,
        k_dcr=0.04,
        n_pairs=16,
        seed=7,
    )
    naive = sim["modes"]["coadd_naive"]
    joint = sim["modes"]["joint_single_epoch"]
    # Naive coadd with pure E-W DCR smearing has negative Delta m and positive Delta c1
    assert naive["delta_m_vs_dcr_shifted"] < -1.0e-3
    assert naive["delta_c1_vs_dcr_shifted"] > 1.0e-3
    # Joint single-epoch fit suppresses both biases to sub-pixel HSM floor (< 5e-4)
    assert abs(joint["delta_m_vs_dcr_shifted"]) < 5.0e-4
    assert abs(joint["delta_c1_vs_dcr_shifted"]) < 1.0e-4
    assert abs(joint["delta_m_vs_dcr_shifted"]) < 0.2 * abs(naive["delta_m_vs_dcr_shifted"])
