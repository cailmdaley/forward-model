"""Unit tests for multi-tile real-sky Balrog calibration utilities (`narcissus.psf.real_sky_balrog`)."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.psf import (
    BalrogArmDelta,
    ChromaticPsfShiftSpec,
    CoShearMitigationSummary,
    RealSkyBalrogSummary,
    UbersegResult,
    apply_chromatic_psf_size_shift,
    apply_coshear_offset,
    build_dr1_blend_prior_transfer_table,
    build_uberseg_mask,
    calibrate_genshear_real_sky,
    calibrate_metacal_real_sky,
    compute_balrog_arm_delta,
    compute_coshear_mitigation,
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


def test_uberseg_dilation_expands_neighbor_mask_without_erasing_target():
    rng = np.random.default_rng(505)
    ny = nx = 65
    sigma_sky = 2.0
    img = rng.normal(0.0, sigma_sky, size=(ny, nx))
    img += _gauss_2d(ny, nx, 32.0, 32.0, sigma=2.2, amp=50.0)
    img += _gauss_2d(ny, nx, 32.0, 48.0, sigma=2.2, amp=75.0)
    res0 = build_uberseg_mask(img, sigma_sky=sigma_sky, dilate_px=0)
    res2 = build_uberseg_mask(img, sigma_sky=sigma_sky, dilate_px=2)
    assert res2.frac_masked > res0.frac_masked
    assert not res2.mask[32, 32]
    assert res2.mask[32, 48]


def test_apply_coshear_offset_area_preserving_and_invertible():
    dx, dy = np.array([1.2, -0.5]), np.array([0.4, 0.9])
    g1, g2 = 0.02, -0.01
    dx_s, dy_s = apply_coshear_offset(dx, dy, g1=g1, g2=g2)
    # Inverse reduced shear (-g1, -g2) recovers original vector to machine precision
    dx_back, dy_back = apply_coshear_offset(dx_s, dy_s, g1=-g1, g2=-g2)
    np.testing.assert_allclose(dx_back, dx, atol=1e-14)
    np.testing.assert_allclose(dy_back, dy, atol=1e-14)
    # Determinant of shear matrix is unity (area-preserving)
    ex_s = apply_coshear_offset(1.0, 0.0, g1=g1, g2=g2)
    ey_s = apply_coshear_offset(0.0, 1.0, g1=g1, g2=g2)
    det = ex_s[0] * ey_s[1] - ex_s[1] * ey_s[0]
    assert det == pytest.approx(1.0, abs=1e-14)


def test_apply_chromatic_psf_size_shift_and_spec():
    spec = ChromaticPsfShiftSpec(
        name="unmitigated_4000A",
        mean_dt_over_t={"S1": 0.00206, "S3": -0.00217},
        rms_dt_over_t={"S1": 0.00266, "S3": 0.00381},
    )
    T0 = np.array([0.18, 0.25])
    T_sh = apply_chromatic_psf_size_shift(T0, spec.mean_dt_over_t["S3"])
    np.testing.assert_allclose(T_sh, T0 * (1.0 - 0.00217), rtol=1e-12)


def test_compute_coshear_mitigation_and_transfer_table():
    def _dummy(m_val: float, jk_vals: tuple[float, ...], m_err: float = 0.003) -> RealSkyBalrogSummary:
        return RealSkyBalrogSummary(
            m=m_val, m_err=m_err, c1=0.0, c1_err=0.001, c2=0.0, c2_err=0.001,
            alpha_psf=-0.01, alpha_psf_err=0.005, delta_m_size=0.004, delta_m_size_err=0.005,
            delta_e_size=0.0, delta_e_size_err=0.001, m_small=m_val + 0.002, m_large=m_val - 0.002,
            mean_R11=0.40, R_shear=0.40, R_sel=0.0, fom_total=1e4, fom_per_pair=25.0,
            fom_per_pair_err=0.3, n_eff=1000.0, n_pairs_total=600, det_frac=0.97,
            jk_m=jk_vals,
        )

    # Correlated tile noise cancels exactly in jk mitigation fraction
    base_jk = (-0.010, -0.012, -0.008, -0.011)
    s_nom = _dummy(-0.010, base_jk)
    s_un = _dummy(-0.110, tuple(x - 0.100 for x in base_jk))
    s_co = _dummy(-0.060, tuple(x - 0.050 for x in base_jk))
    mit = compute_coshear_mitigation(s_nom, s_un, s_co)
    assert isinstance(mit, CoShearMitigationSummary)
    assert mit.dm_unsheared == pytest.approx(-0.100, abs=1e-12)
    assert mit.dm_coshear == pytest.approx(-0.050, abs=1e-12)
    assert mit.dm_mitigation == pytest.approx(+0.050, abs=1e-12)
    assert mit.mitigation_frac == pytest.approx(0.50, abs=1e-12)
    assert mit.mitigation_frac_err < 1e-10

    per_bin_s = {b: {"gs_0.4_smooth": s_co, "mcal_0.707": s_un} for b in ("S1", "S2", "S3", "S4")}
    per_bin_m = {b: {"gs_0.4_smooth": mit, "mcal_0.707": mit} for b in ("S1", "S2", "S3", "S4")}
    tbl = build_dr1_blend_prior_transfer_table(
        per_bin_s, per_bin_m, estimators=("gs_0.4_smooth", "mcal_0.707")
    )
    assert tbl["euclid_dr1_only"] is True
    assert len(tbl["estimators"]["gs_0.4_smooth"]["dr1_s1_s4_m"]) == 4
    assert tbl["estimators"]["gs_0.4_smooth"]["euclid_dr1_blend_prior_kwargs"]["dr1_s1_s4_ref"] == [-0.06] * 4
