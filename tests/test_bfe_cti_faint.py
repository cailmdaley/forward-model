"""Unit tests for MegaCam 40-CCD BFE, CTI, and faint-star PSF anomaly forensics."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.bfe_cti_faint import (
    UNIONS_DC_BUDGET,
    UNIONS_DM_BUDGET,
    StreamingFWLAccumulator,
    decompose_faint_star_anomaly,
    megacam_ccd_layout,
    megacam_y_to_amp,
    propagate_bfe_cti_faint_to_shear,
    simulate_faint_star_hsm_suite,
)


def test_megacam_ccd_layout_and_amp_orientation() -> None:
    ccds = np.arange(40, dtype=np.int32)
    row, col, region, amp_sign = megacam_ccd_layout(ccds)
    assert row.shape == (40,)
    assert np.sum(region == 0) == 14  # 2 inner rows x 7 inner cols
    assert np.sum(region == 1) == 22  # 36 - 14 outer ring CCDs
    assert np.sum(region == 2) == 4  # 4 ear CCDs (36..39)
    # North half (rows 0-1 + ears 36-37) has +1; South half (rows 2-3 + ears 38-39) has -1
    assert np.all(amp_sign[:18] == 1)
    assert np.all(amp_sign[18:36] == -1)
    assert np.all(amp_sign[[36, 37]] == 1)
    assert np.all(amp_sign[[38, 39]] == -1)

    y_amp = megacam_y_to_amp(np.array([0, 20]), np.array([461.2, 461.2]))
    assert np.isclose(y_amp[0], 0.1, atol=1e-6)
    assert np.isclose(y_amp[1], 0.9, atol=1e-6)


def test_streaming_fwl_removes_color_confounding() -> None:
    rng = np.random.default_rng(42)
    n = 40_000
    n_ctrl = 10
    n_groups = 2
    n_jk = 10
    jk = rng.integers(0, n_jk, size=n)
    grp = rng.integers(0, n_groups, size=n)
    ctrl = rng.integers(0, n_ctrl, size=n)

    # Strongly correlated color & mag: redder color cells are fainter
    mag = 18.0 + 0.35 * ctrl + rng.normal(0.0, 0.5, size=n)
    # True chromatic offset per color cell is large (-0.015 * ctrl),
    # while true BFE slope vs mag is -0.0020 (grp 0) and -0.0040 (grp 1)
    true_slopes = np.array([-0.0020, -0.0040])
    y0 = -0.015 * ctrl + true_slopes[grp] * mag + rng.normal(0.0, 0.005, size=n)
    y1 = 0.001 * ctrl + 0.0005 * mag + rng.normal(0.0, 0.002, size=n)

    acc1 = StreamingFWLAccumulator(n_groups=n_groups, n_ctrl=n_ctrl, n_targets=2, n_jk=n_jk)
    acc2 = StreamingFWLAccumulator(n_groups=n_groups, n_ctrl=n_ctrl, n_targets=2, n_jk=n_jk)
    acc1.add(jk[: n // 2], grp[: n // 2], ctrl[: n // 2], mag[: n // 2], np.vstack([y0[: n // 2], y1[: n // 2]]))
    acc2.add(jk[n // 2 :], grp[n // 2 :], ctrl[n // 2 :], mag[n // 2 :], np.vstack([y0[n // 2 :], y1[n // 2 :]]))
    acc1.merge(acc2)

    slopes, se, n_obs = acc1.solve()
    assert np.sum(n_obs) == n
    assert np.all(np.isfinite(se))
    assert np.isclose(slopes[0, 0], -0.0020, atol=4.0 * se[0, 0])
    assert np.isclose(slopes[0, 1], -0.0040, atol=4.0 * se[0, 1])
    assert np.isclose(slopes[1, 0], 0.0005, atol=4.0 * se[1, 0])


def test_simulate_faint_star_hsm_sky_and_eddington_signs() -> None:
    # Fast smoke test with 80 realizations at S/N=40 and S/N=200
    clean = simulate_faint_star_hsm_suite(
        [40.0, 200.0], n_realizations=80, sky_pedestal_sigma=0.0, upper_size_cut_frac=None, seed=7
    )
    oversub = simulate_faint_star_hsm_suite(
        [40.0, 200.0], n_realizations=80, sky_pedestal_sigma=-0.10, upper_size_cut_frac=None, seed=7
    )
    eddington = simulate_faint_star_hsm_suite(
        [40.0, 200.0], n_realizations=80, sky_pedestal_sigma=0.0, upper_size_cut_frac=0.04, seed=7
    )
    assert len(clean) == 2
    assert clean[0].n_success >= 70
    # Negative sky pedestal shrinks observed star T_star => positive (T_model - T_star)/T_model
    assert oversub[0].dt_over_t_mean > clean[0].dt_over_t_mean + 0.01
    # Upper size truncation removes noisy-large stars => positive (T_model - T_star)/T_model
    assert eddington[0].dt_over_t_mean > clean[0].dt_over_t_mean + 0.005


def test_decompose_and_propagate_shear_budgets() -> None:
    dec = decompose_faint_star_anomaly(
        0.023,
        eddington_selection_bias=0.012,
        hsm_noise_bias=0.001,
        sky_oversubtraction_bias=0.008,
        bfe_extrapolation_bias=0.002,
    )
    assert np.isclose(dec["explained_total"], 0.023, atol=1e-12)
    assert np.isclose(dec["residual_unexplained"], 0.0, atol=1e-12)
    assert np.isclose(dec["frac_explained"], 1.0, atol=1e-12)

    prop = propagate_bfe_cti_faint_to_shear(
        {"S1": 0.001, "S2": 0.001, "S3": 0.001, "S4": 0.001},
        {"S1": 1e-4, "S2": 1e-4, "S3": 1e-4, "S4": 1e-4},
        {"S1": 0.0, "S2": 0.0, "S3": 0.0, "S4": 0.0},
    )
    assert prop["summary"]["dm_budget"] == pytest.approx(UNIONS_DM_BUDGET)
    assert prop["summary"]["dc_budget"] == pytest.approx(UNIONS_DC_BUDGET)
    assert prop["summary"]["all_pass_dm_metacal"] is True
    assert prop["summary"]["all_pass_dc1_metacal"] is True
    assert prop["bins"]["S4"]["metacal"]["dm"] > prop["bins"]["S1"]["metacal"]["dm"]
