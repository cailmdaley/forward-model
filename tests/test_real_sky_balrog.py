"""Unit tests for multi-tile real-sky Balrog calibration utilities (`narcissus.psf.real_sky_balrog`)."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.psf import (
    BalrogArmDelta,
    RealSkyBalrogSummary,
    UbersegResult,
    build_uberseg_mask,
    calibrate_genshear_real_sky,
    calibrate_metacal_real_sky,
    compute_balrog_arm_delta,
)


def _gauss_2d(ny: int, nx: int, cy: float, cx: float, sigma: float, amp: float) -> np.ndarray:
    yy, xx = np.mgrid[:ny, :nx]
    return amp * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / (sigma**2))


def test_uberseg_isolated_source_leaves_stamp_unmasked():
    rng = np.random.default_rng(101)
    ny = nx = 65
    sigma_sky = 2.0
    img = rng.normal(0.0, sigma_sky, size=(ny, nx))
    img += _gauss_2d(ny, nx, 32.0, 32.0, sigma=2.2, amp=40.0)
    res = build_uberseg_mask(img, sigma_sky=sigma_sky)
    assert isinstance(res, UbersegResult)
    assert res.has_neighbor is False
    assert res.n_neighbor_segments == 0
    assert res.frac_masked == pytest.approx(0.0)
    assert not np.any(res.mask)


def test_uberseg_masks_neighbor_and_preserves_target_core():
    rng = np.random.default_rng(202)
    ny = nx = 65
    sigma_sky = 2.0
    # Include a non-zero sky pedestal to test border subtraction
    img = 15.0 + rng.normal(0.0, sigma_sky, size=(ny, nx))
    img += _gauss_2d(ny, nx, 32.0, 32.0, sigma=2.2, amp=50.0)
    img += _gauss_2d(ny, nx, 32.0, 48.0, sigma=2.5, amp=80.0)

    base_mask = np.zeros((ny, nx), dtype=bool)
    base_mask[0, 0] = True
    res = build_uberseg_mask(img, sigma_sky=sigma_sky, base_mask=base_mask)
    assert res.has_neighbor is True
    assert res.n_neighbor_segments == 1
    assert res.mask[0, 0]  # preserves base mask
    assert not res.mask[32, 32]  # central target core unmasked
    assert res.mask[32, 48]  # neighbor core masked
    assert res.mask[32, 55]  # pixels on far side of neighbor masked
    assert not res.mask[32, 20]  # pixels on far side of target unmasked
    assert 5.0 < res.nearest_neighbor_px < 16.0


def test_calibrate_genshear_real_sky_exact_recovery_and_tile_jk():
    rng = np.random.default_rng(303)
    n_tiles = 10
    pairs_per_tile = 40
    n_pairs = n_tiles * pairs_per_tile
    n_obj = 2 * n_pairs
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)])
    tile_id = np.concatenate([np.repeat(np.arange(n_tiles), pairs_per_tile)] * 2)

    g_true = 0.02
    m_small_true = 0.015
    m_large_true = -0.005
    m_all_true = 0.5 * (m_small_true + m_large_true)
    alpha_true = -0.03

    e_int1 = rng.normal(0.0, 0.22, size=n_pairs)
    e_int2 = rng.normal(0.0, 0.22, size=n_pairs)
    e1_0 = np.concatenate([e_int1, -e_int1])
    e2_0 = np.concatenate([e_int2, -e_int2])

    ep1_p = rng.normal(0.0, 0.04, size=n_pairs)
    ep2_p = rng.normal(0.0, 0.04, size=n_pairs)
    ep1 = np.concatenate([ep1_p, ep1_p])
    ep2 = np.concatenate([ep2_p, ep2_p])

    R_val = 0.80
    w_all = np.ones(n_obj)
    w_sm = np.where((pair_id % 2) == 0, 1.0, 0.0)
    w_lg = np.where((pair_id % 2) == 1, 1.0, 0.0)
    m_obj = np.where((pair_id % 2) == 0, m_small_true, m_large_true)

    def _make_arm(g_val: float) -> dict[str, dict[str, np.ndarray]]:
        e1 = e1_0 + R_val * ((1.0 + m_obj) * g_val + alpha_true * ep1)
        e2 = e2_0 + R_val * (alpha_true * ep2)
        out = {}
        for k, w in (("all", w_all), ("small", w_sm), ("large", w_lg)):
            out[k] = {
                "e1": e1,
                "e2": e2,
                "w": w,
                "Rw11": w * R_val,
                "Rw22": w * R_val,
                "flags": np.zeros(n_obj, dtype=np.int32),
            }
        return out

    s = calibrate_genshear_real_sky(
        _make_arm(+g_true),
        _make_arm(-g_true),
        pair_id,
        e1_psf=ep1,
        e2_psf=ep2,
        tile_id=tile_id,
        g_true=g_true,
    )
    assert isinstance(s, RealSkyBalrogSummary)
    assert s.m == pytest.approx(m_all_true, abs=1e-10)
    assert s.alpha_psf == pytest.approx(alpha_true, abs=1e-10)
    assert s.delta_m_size == pytest.approx(m_small_true - m_large_true, abs=1e-10)
    assert s.mean_R11 == pytest.approx(R_val, abs=1e-10)
    assert s.fom_per_pair > 0.0
    assert len(s.jk_m) == n_tiles


def test_calibrate_metacal_real_sky_exact_recovery_and_correlated_delta():
    rng = np.random.default_rng(404)
    n_tiles = 8
    pairs_per_tile = 50
    n_pairs = n_tiles * pairs_per_tile
    n_obj = 2 * n_pairs
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)])
    tile_id = np.concatenate([np.repeat(np.arange(n_tiles), pairs_per_tile)] * 2)

    g_true = 0.02
    m_true = -0.012
    alpha_true = 0.025
    R_val = 0.72
    step = 0.01

    e_int1 = rng.normal(0.0, 0.24, size=n_pairs)
    e_int2 = rng.normal(0.0, 0.24, size=n_pairs)
    e1_0 = np.concatenate([e_int1, -e_int1])
    e2_0 = np.concatenate([e_int2, -e_int2])
    ep1_p = rng.normal(0.0, 0.04, size=n_pairs)
    ep2_p = rng.normal(0.0, 0.04, size=n_pairs)
    ep1 = np.concatenate([ep1_p, ep1_p])
    ep2 = np.concatenate([ep2_p, ep2_p])
    tr_p = rng.uniform(0.5, 2.5, size=n_pairs)
    tr = np.concatenate([tr_p, tr_p])
    snr = np.full(n_obj, 30.0)
    tile_noise = rng.normal(0.0, 0.004, size=n_tiles)

    def _make_mc(g_val: float, extra_m: float = 0.0, shared_tile_shift: bool = True) -> dict[str, np.ndarray]:
        t_shift = tile_noise[tile_id] if shared_tile_shift else 0.0
        e1 = e1_0 + R_val * ((1.0 + m_true + extra_m + t_shift) * g_val + alpha_true * ep1)
        e2 = e2_0 + R_val * (alpha_true * ep2)
        return {
            "flags": np.zeros(n_obj, dtype=np.int32),
            "e1": e1,
            "e2": e2,
            "e_err": np.full(n_obj, 0.05),
            "e1_1p": e1 + R_val * step,
            "e1_1m": e1 - R_val * step,
            "e2_2p": e2 + R_val * step,
            "e2_2m": e2 - R_val * step,
            "snr": snr,
            "snr_1p": snr,
            "snr_1m": snr,
            "snr_2p": snr,
            "snr_2m": snr,
            "Tratio": tr,
            "Tratio_1p": tr,
            "Tratio_1m": tr,
            "Tratio_2p": tr,
            "Tratio_2m": tr,
        }

    s_a = calibrate_metacal_real_sky(
        _make_mc(+g_true, extra_m=0.008),
        _make_mc(-g_true, extra_m=0.008),
        pair_id,
        size_cut=0.4,
        e1_psf=ep1,
        e2_psf=ep2,
        tile_id=tile_id,
        g_true=g_true,
    )
    s_b = calibrate_metacal_real_sky(
        _make_mc(+g_true, extra_m=0.0),
        _make_mc(-g_true, extra_m=0.0),
        pair_id,
        size_cut=0.4,
        e1_psf=ep1,
        e2_psf=ep2,
        tile_id=tile_id,
        g_true=g_true,
    )
    assert s_b.m == pytest.approx(m_true + float(np.mean(tile_noise)), abs=1e-10)
    assert s_b.alpha_psf == pytest.approx(alpha_true, abs=1e-10)
    assert s_b.R_shear == pytest.approx(R_val, abs=1e-10)

    delta = compute_balrog_arm_delta(s_a, s_b)
    assert isinstance(delta, BalrogArmDelta)
    assert delta.delta_m == pytest.approx(0.008, abs=1e-10)
    # Correlated tile noise cancels exactly in the jackknife difference!
    assert delta.delta_m_err < 1e-10
    assert delta.fom_ratio == pytest.approx(1.0, abs=1e-3)
