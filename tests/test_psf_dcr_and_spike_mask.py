"""Unit tests for `narcissus.psf.dcr_anisotropy` and `narcissus.psf.spike_mask`."""
from __future__ import annotations

import numpy as np

from narcissus.psf.dcr_anisotropy import (
    fit_dcr_bilinear_slope,
    lono_conditioned_focal_plane_template,
    rotate_to_parallactic_frame,
    rotate_to_spin2_vector,
)
from narcissus.psf.spike_mask import (
    DEFAULT_UNIONS_SPIKE_BLUEPRINT,
    detect_collinear_streaks,
    flag_bright_star_spikes_and_ghosts,
)


def test_parallactic_rotation_invariance_and_null() -> None:
    rng = np.random.default_rng(1)
    n = 5000
    phi = rng.uniform(-np.pi, np.pi, size=n)
    # Purely zenith-aligned signal of amplitude +0.02
    amp = 0.02
    e1 = amp * np.cos(2.0 * phi)
    e2 = amp * np.sin(2.0 * phi)
    e_par, e_perp = rotate_to_parallactic_frame(e1, e2, phi)
    assert np.allclose(e_par, amp, atol=1e-12)
    assert np.allclose(e_perp, 0.0, atol=1e-12)

    # Spin-2 vector rotation matches exact angle rotation
    tan2z = rng.uniform(0.1, 2.0, size=n)
    ep2, ex2, zamp = rotate_to_spin2_vector(e1, e2, tan2z * np.cos(2 * phi), tan2z * np.sin(2 * phi))
    assert np.allclose(ep2, amp, atol=1e-12)
    assert np.allclose(ex2, 0.0, atol=1e-12)
    assert np.allclose(zamp, tan2z, atol=1e-12)


def test_dcr_bilinear_slope_recovery_and_45deg_null() -> None:
    rng = np.random.default_rng(2)
    n = 40000
    color = rng.normal(1.0, 0.5, size=n)
    z_amp = rng.uniform(0.1, 1.5, size=n)
    phi = rng.uniform(-np.pi, np.pi, size=n)
    R = 0.8
    true_b_dcr = 0.004
    true_b_z = -0.002
    sig_par = R * (true_b_z * z_amp + true_b_dcr * color * z_amp)
    noise1 = rng.normal(0.0, 0.05, size=n)
    noise2 = rng.normal(0.0, 0.05, size=n)
    e1 = sig_par * np.cos(2 * phi) + noise1
    e2 = sig_par * np.sin(2 * phi) + noise2
    e_par, e_perp = rotate_to_parallactic_frame(e1, e2, phi)
    jk = np.arange(n) % 16

    fit_par = fit_dcr_bilinear_slope(e_par, color, z_amp, jk_id=jk, response=R)
    fit_perp = fit_dcr_bilinear_slope(e_perp, color, z_amp, jk_id=jk, response=R)
    assert abs(fit_par["b_dcr"] - true_b_dcr) < 3.0 * fit_par["b_dcr_err"]
    assert abs(fit_par["b_zamp"] - true_b_z) < 3.0 * fit_par["b_zamp_err"]
    assert abs(fit_perp["b_dcr_snr"]) < 3.5


def test_lono_conditioned_template_no_same_night_leakage() -> None:
    rng = np.random.default_rng(3)
    n_nights = 20
    n_per_night = 200
    n = n_nights * n_per_night
    night_id = np.repeat(np.arange(n_nights), n_per_night)
    ccd = np.zeros(n, dtype=np.int32)
    xn = rng.uniform(-1.0, 1.0, size=n)
    yn = rng.uniform(-1.0, 1.0, size=n)
    ix = np.clip(((xn + 1.0) * 4.0).astype(np.int32), 0, 7)
    iy = np.clip(((yn + 1.0) * 8.0).astype(np.int32), 0, 15)
    cell = ix * 16 + iy
    airmass = rng.uniform(1.0, 1.8, size=n)

    # Pure static + airmass-dependent signal plus huge spike on night 0 ONLY
    y_true = 0.01 * xn**2 + 0.005 * (airmass - 1.4) * yn
    y = y_true + rng.normal(0.0, 0.001, size=n)
    y_spiked = y.copy()
    y_spiked[night_id == 0] += 10.0  # massive night-0 outlier

    pred_clean = lono_conditioned_focal_plane_template(
        ccd, night_id, xn, yn, cell, y, extra_features=((airmass - 1.4) * yn)[:, None],
        deg=2, n_ccds=1, n_cells=128,
    )[:, 0]
    pred_spiked = lono_conditioned_focal_plane_template(
        ccd, night_id, xn, yn, cell, y_spiked, extra_features=((airmass - 1.4) * yn)[:, None],
        deg=2, n_ccds=1, n_cells=128,
    )[:, 0]
    # Exact LONO: night-0 prediction MUST be bit-for-bit identical despite +10 spike on night 0!
    assert np.allclose(pred_clean[night_id == 0], pred_spiked[night_id == 0], atol=1e-12)
    assert np.sqrt(np.mean((y_true - pred_clean) ** 2)) < 0.0015


def test_bright_star_spike_and_ghost_ring_masking() -> None:
    s_ra = np.array([150.0])
    s_dec = np.array([30.0])
    s_g = np.array([6.5])
    cosd = np.cos(np.deg2rad(30.0))

    # Points: (0) on N-S spike at dy=5', (1) on E-W spike at dx=4',
    # (2) in 6.5' ghost ring at 45 deg, (3) far outside at 15'
    pts_ra = np.array([
        150.0,
        150.0 + (4.0 / 60.0) / cosd,
        150.0 + (6.5 * np.cos(np.pi / 4) / 60.0) / cosd,
        150.0 + (15.0 / 60.0) / cosd,
    ])
    pts_dec = np.array([
        30.0 + 5.0 / 60.0,
        30.0,
        30.0 + (6.5 * np.sin(np.pi / 4) / 60.0),
        30.0,
    ])
    sp, gh = flag_bright_star_spikes_and_ghosts(
        pts_ra, pts_dec, s_ra, s_dec, s_g, DEFAULT_UNIONS_SPIKE_BLUEPRINT,
    )
    assert sp.tolist() == [True, True, False, False]
    assert gh.tolist() == [False, False, True, False]


def test_collinear_streak_detector_recovery_and_null() -> None:
    rng = np.random.default_rng(4)
    # Background of 60 random high-|e| objects in a 30'x30' tile
    x_bg = rng.uniform(-15.0, 15.0, size=60)
    y_bg = rng.uniform(-15.0, 15.0, size=60)
    ang_bg = rng.uniform(0.0, np.pi, size=60)
    e1_bg = 0.8 * np.cos(2.0 * ang_bg)
    e2_bg = 0.8 * np.sin(2.0 * ang_bg)

    # Pure random background -> 0 streaks
    assert len(detect_collinear_streaks(x_bg, y_bg, e1_bg, e2_bg)) == 0

    # Inject a 35-deg oblique satellite trail of 10 coherent high-|e| objects over 4 arcmin
    pa_true = np.deg2rad(35.0)
    s = np.linspace(-2.0, 2.0, 10)
    x_st = 3.0 + s * np.cos(pa_true) + rng.normal(0.0, 0.01, size=10)
    y_st = -2.0 + s * np.sin(pa_true) + rng.normal(0.0, 0.01, size=10)
    e1_st = np.full(10, 0.85 * np.cos(2.0 * pa_true))
    e2_st = np.full(10, 0.85 * np.sin(2.0 * pa_true))

    found = detect_collinear_streaks(
        np.concatenate([x_bg, x_st]),
        np.concatenate([y_bg, y_st]),
        np.concatenate([e1_bg, e1_st]),
        np.concatenate([e2_bg, e2_st]),
    )
    assert len(found) == 1
    assert found[0]["n_obj"] >= 9
    assert abs(found[0]["pa_deg"] - 35.0) <= 3.0
