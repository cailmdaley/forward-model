"""Unit tests for MegaCam e2v CCD silicon distortion forensics."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.ccd_silicon_forensics import (
    MEGACAM_NX,
    MEGACAM_NY,
    MEGACAM_PIX_SCALE,
    SiliconDistortionField,
    compute_pixel_distortion_maps,
    cross_correlate_maps,
    fit_ccd_sky_jacobians,
    measure_edge_rolloff,
    measure_reticle_stitching,
    measure_tree_ring_harmonics,
    megacam_active_xy,
    megacam_ccd_layout,
    remove_maunakea_dcr,
    remove_smooth_polynomial_2d,
    simulate_dithered_coadd_silicon_shear_budget,
    sky_residuals_to_ccd_pixels,
)


def test_megacam_layout_and_active_xy() -> None:
    ccds = np.arange(40, dtype=np.int32)
    row, col, region, amp_sign = megacam_ccd_layout(ccds)
    assert np.all(amp_sign[:18] == 1)
    assert np.all(amp_sign[18:36] == -1)
    assert amp_sign[36] == 1 and amp_sign[37] == 1
    assert amp_sign[38] == -1 and amp_sign[39] == -1
    assert int(np.sum(region == 2)) == 4  # 4 ear CCDs
    assert int(np.sum(region == 0)) == 14  # 2 inner rows x 7 inner cols

    x_act, y_act = megacam_active_xy(np.array([32.0, 1056.0, 2080.0]), np.array([0.0, 2306.0, 4612.0]))
    np.testing.assert_allclose(x_act, [0.0, 1024.0, 2048.0])
    np.testing.assert_allclose(y_act, [0.0, 2306.0, 4612.0])


def test_fit_ccd_sky_jacobians_north_south_flip() -> None:
    rng = np.random.default_rng(101)
    n_per = 40
    xs, ys, ras, decs, ccds, exps = [], [], [], [], [], []
    for c in (0, 25):
        s = 1.0 if c < 18 else -1.0
        for e in (1001, 1002, 1003):
            x = rng.uniform(50.0, 2000.0, n_per)
            y = rng.uniform(50.0, 4550.0, n_per)
            ra0, dec0 = 210.0, 50.0
            dxi = s * 0.186 * (x - 1024.0) + 0.002 * (y - 2306.0)
            deta = -0.001 * (x - 1024.0) - s * 0.186 * (y - 2306.0)
            ra = ra0 + dxi / (3600.0 * np.cos(np.deg2rad(dec0)))
            dec = dec0 + deta / 3600.0
            xs.append(x)
            ys.append(y)
            ras.append(ra)
            decs.append(dec)
            ccds.append(np.full(n_per, c, dtype=np.int32))
            exps.append(np.full(n_per, e, dtype=np.int64))

    jac, inv_jac = fit_ccd_sky_jacobians(
        np.concatenate(ras),
        np.concatenate(decs),
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(ccds),
        np.concatenate(exps),
    )
    assert jac[0, 0, 0] == pytest.approx(0.186, abs=1e-4)
    assert jac[0, 1, 1] == pytest.approx(-0.186, abs=1e-4)
    assert jac[25, 0, 0] == pytest.approx(-0.186, abs=1e-4)
    assert jac[25, 1, 1] == pytest.approx(0.186, abs=1e-4)

    # Round-trip sky residual -> detector pixel residual
    dx_in, dy_in = np.array([0.05, -0.03]), np.array([-0.02, 0.04])
    c_test = np.array([0, 25], dtype=np.int32)
    dxi = np.array([jac[c, 0, 0] * dx_in[i] + jac[c, 0, 1] * dy_in[i] for i, c in enumerate(c_test)])
    deta = np.array([jac[c, 1, 0] * dx_in[i] + jac[c, 1, 1] * dy_in[i] for i, c in enumerate(c_test)])
    dx_out, dy_out = sky_residuals_to_ccd_pixels(dxi, deta, c_test, inv_jac)
    np.testing.assert_allclose(dx_out, dx_in, atol=1e-5)
    np.testing.assert_allclose(dy_out, dy_in, atol=1e-5)


def test_remove_smooth_poly_and_dcr() -> None:
    rng = np.random.default_rng(102)
    n = 4000
    x = rng.uniform(0.0, MEGACAM_NX, n)
    y = rng.uniform(0.0, MEGACAM_NY, n)
    u = 2.0 * x / MEGACAM_NX - 1.0
    v = 2.0 * y / MEGACAM_NY - 1.0
    smooth = 0.05 * u - 0.03 * v + 0.02 * u**2 - 0.01 * u * v + 0.015 * v**3
    hf_true = 0.008 * np.sin(2.0 * np.pi * x / 512.0)
    res, _ = remove_smooth_polynomial_2d(x, y, smooth + hf_true, deg=3)
    # A degree-3 polynomial removes smooth completely and leaves only a ~0.002 projection of sin(4*pi*u)
    assert np.std(res - hf_true) < 2.5e-3
    assert np.std(res - hf_true) < 0.08 * np.std(smooth)

    # Test Maunakea DCR recovery
    ccd = np.zeros(n, dtype=np.int32)
    jac = np.repeat(np.array([[[MEGACAM_PIX_SCALE, 0.0], [0.0, -MEGACAM_PIX_SCALE]]]), 40, axis=0)
    inv_jac = np.linalg.inv(jac)
    color = rng.normal(0.8, 0.3, n)
    tan_z = rng.uniform(0.1, 1.0, n)
    q = rng.uniform(-np.pi, np.pi, n)
    true_slope = 0.12  # px per (mag * tan_z)
    dx = true_slope * (color - np.mean(color)) * tan_z * np.sin(q) + rng.normal(0.0, 0.01, n)
    dy = -true_slope * (color - np.mean(color)) * tan_z * np.cos(q) + rng.normal(0.0, 0.01, n)
    dx_c, dy_c, stats = remove_maunakea_dcr(dx, dy, color, tan_z, q, ccd, inv_jac)
    assert stats["dcr_slope_par_px_per_col_tanz"] == pytest.approx(true_slope, abs=0.005)
    assert abs(stats["dcr_slope_ort_px_per_col_tanz"]) < 0.005
    assert np.std(dx_c) < 0.012 and np.std(dy_c) < 0.012


def test_reticle_stitching_injection_recovery() -> None:
    rng = np.random.default_rng(103)
    n = 40000
    x = rng.uniform(0.0, MEGACAM_NX, n)
    y = rng.uniform(0.0, MEGACAM_NY, n)
    jk = rng.integers(0, 20, size=n)
    # Inject a 15 mpx step at x=1024 AND a 12 mpx 512-px periodic ripple
    dx = (
        np.where(x >= 1024.0, 0.015, 0.0)
        + 0.012 * np.sin(2.0 * np.pi * x / 512.0)
        + rng.normal(0.0, 0.02, n)
    )
    dy = rng.normal(0.0, 0.02, n)
    out = measure_reticle_stitching(x, y, dx, dy, jk, n_shuffle=30, rng_seed=7)
    step_1024 = [s for s in out["steps_dx_at_x"] if s["boundary"] == 1024.0][0]
    assert step_1024["step_mpx"] > 10.0
    assert step_1024["snr"] > 8.0
    per512 = out["fourier_dx_x"]["targets"]["period_512px"]
    assert per512["amp_mpx"] > 9.0
    assert per512["excess_snr"] > 5.0


def test_tree_ring_and_edge_rolloff_recovery() -> None:
    rng = np.random.default_rng(104)
    n = 50000
    x = rng.uniform(0.0, MEGACAM_NX, n)
    y = rng.uniform(0.0, MEGACAM_NY, n)
    ccd = rng.integers(0, 40, size=n, dtype=np.int32)
    jk = rng.integers(0, 20, size=n)

    # Inject 10 mpx circular tree ring around CCD center with period 200 px
    rx = x - 0.5 * MEGACAM_NX
    ry = y - 0.5 * MEGACAM_NY
    r = np.hypot(rx, ry)
    ux = rx / np.maximum(r, 1e-6)
    uy = ry / np.maximum(r, 1e-6)
    dr_inj = 0.010 * np.sin(2.0 * np.pi * r / 200.0)
    dx = dr_inj * ux + rng.normal(0.0, 0.015, n)
    dy = dr_inj * uy + rng.normal(0.0, 0.015, n)

    tr = measure_tree_ring_harmonics(x, y, dx, dy, ccd, jk, n_shuffle=25, rng_seed=9)
    cen = tr["centers"]["ccd_center"]
    assert cen["band_peak_amp_mpx"] > 6.0
    assert cen["band_peak_amp_mpx"] > 2.0 * cen["band_null_p95_mpx"]

    # Inject 40 mpx exponential edge rolloff (L=35 px) at all 4 edges
    dx_e = rng.normal(0.0, 0.02, n)
    dy_e = rng.normal(0.0, 0.02, n)
    dx_e += -0.040 * np.exp(-x / 35.0) + 0.040 * np.exp(-(MEGACAM_NX - x) / 35.0)
    dy_e += -0.040 * np.exp(-y / 35.0) + 0.040 * np.exp(-(MEGACAM_NY - y) / 35.0)
    er = measure_edge_rolloff(x, y, dx_e, dy_e, ccd, jk)
    fit = er["stacked"]["exp_fit"]
    assert fit["amp_mpx"] == pytest.approx(40.0, abs=6.0)
    assert fit["length_px"] == pytest.approx(35.0, abs=8.0)


def test_pixel_distortion_maps_and_cross_correlation() -> None:
    rng = np.random.default_rng(105)
    n = 60000
    x = rng.uniform(0.0, MEGACAM_NX, n)
    y = rng.uniform(0.0, MEGACAM_NY, n)
    half = rng.integers(0, 2, size=n, dtype=np.int32)
    # Known constant shear g1 = +0.005, kappa = +0.002 -> dx = (kappa+g1)*x, dy = (kappa-g1)*y
    dx = 0.007 * (x - 1024.0) + rng.normal(0.0, 0.05, n)
    dy = -0.003 * (y - 2306.0) + rng.normal(0.0, 0.05, n)
    maps = compute_pixel_distortion_maps(x, y, dx, dy, half, nx_grid=16, ny_grid=32)
    assert np.nanmedian(maps["kappa_pix"][2:-2, 2:-2]) == pytest.approx(0.002, abs=5e-4)
    assert np.nanmedian(maps["gamma_pix1"][2:-2, 2:-2]) == pytest.approx(0.005, abs=5e-4)
    assert abs(np.nanmedian(maps["gamma_pix2"][2:-2, 2:-2])) < 5e-4

    # Cross-correlation recovery
    a = rng.normal(0.0, 1.0, (20, 20))
    b = 2.0 * a + rng.normal(0.0, 0.2, (20, 20))
    cc = cross_correlate_maps(a, b, n_shuffle=100, rng_seed=11)
    assert cc["r"] > 0.95
    assert cc["slope"] == pytest.approx(2.0, abs=0.1)
    assert cc["p_two_sided"] < 0.05


def test_dithered_coadd_silicon_shear_budget_smoke() -> None:
    # Synthetic silicon distortion field with known additive gamma1 = +0.001 + periodic ripple
    ny_g, nx_g = 36, 16
    yy, xx = np.meshgrid(np.linspace(0, MEGACAM_NY, ny_g), np.linspace(0, MEGACAM_NX, nx_g), indexing="ij")
    dx_map = 0.003 * np.sin(2.0 * np.pi * xx / 512.0)
    dy_map = 0.002 * np.cos(2.0 * np.pi * yy / 512.0)
    g1_map = np.full((ny_g, nx_g), 0.0005, dtype=np.float64) + 0.001 * np.cos(2.0 * np.pi * xx / 512.0)
    g2_map = 0.001 * np.sin(2.0 * np.pi * yy / 512.0)
    kp_map = np.zeros((ny_g, nx_g), dtype=np.float64)
    field = SiliconDistortionField(dx_px=dx_map, dy_px=dy_map, kappa_pix=kp_map, gamma_pix1=g1_map, gamma_pix2=g2_map)
    res = simulate_dithered_coadd_silicon_shear_budget(field, n_gal=12, n_exp=5, stress_factor=10.0, seed=123)
    # 5-exp dithering must reduce RMS of periodic component
    assert res["dither_cancellation"]["rms_reduction_factor"] > 1.2
    # 10x stress test must show clear additive c1 ~ 10 * 0.0005 = 0.005
    assert res["deltas"]["stress_10x"]["metacal_dc1"] == pytest.approx(0.005, abs=0.0015)
    assert res["deltas"]["stress_10x"]["genshear_dc1"] > 0.002
