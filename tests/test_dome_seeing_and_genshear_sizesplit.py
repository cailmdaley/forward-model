"""Unit tests for `narcissus.images.psf.dome_seeing` and smooth `genshear` size-split calibration."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.measure import (
    GenshearSizeSplitResult,
    SmoothSizeSplitSpec,
    calibrate_genshear_paired_size_split,
    evaluate_smooth_size_split_weights,
    smooth_window_weight,
)
from narcissus.images.psf import (
    DomeSeeingModel,
    PhysicalPsfConfig,
    build_conditioned_physical_psf_config,
    fit_dome_seeing_model,
    predict_dome_seeing_fwhm,
    predict_exposure_T_arcsec2,
)


def test_smooth_window_weight_bounds_and_partition() -> None:
    x = np.geomspace(0.5, 10.0, 200)
    w_all = smooth_window_weight(x, 0.707, 9.0, delta=0.075)
    assert np.all((w_all >= 0.0) & (w_all <= 1.0))
    # Interior well away from boundaries should be ~1.0
    assert smooth_window_weight(np.array([2.0]), 0.707, 9.0, delta=0.075)[0] > 0.999
    # Non-positive inputs return 0.0
    assert smooth_window_weight(np.array([-1.0, 0.0, np.nan]), 0.707, 9.0)[0] == 0.0
    # Smooth partition of unity at interior split boundary
    spec = SmoothSizeSplitSpec(t_min=0.707, t_split=1.74, t_max=9.0, delta_size=0.075)
    ws = evaluate_smooth_size_split_weights(np.full_like(x, 50.0), x, spec)
    # Near the split boundary, w_small + w_large == w_all to ~1e-3 (exact sigmoid symmetry)
    mid = (x > 1.0) & (x < 5.0)
    np.testing.assert_allclose(ws["small"][mid] + ws["large"][mid], ws["all"][mid], atol=1e-3)
    # Round-trip JSON dict
    spec2 = SmoothSizeSplitSpec.from_dict(spec.to_dict())
    assert spec2 == spec


def test_calibrate_genshear_paired_size_split_exact_recovery() -> None:
    rng = np.random.default_rng(42)
    n_pairs = 200
    n_obj = 2 * n_pairs
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)])
    g_true = 0.02
    # Exact 90-deg shape noise cancellation with known m_sm=-0.002, m_lg=+0.003, c1_sm=+0.001, c1_lg=-0.0005
    e_int = rng.normal(0.0, 0.2, size=n_pairs)
    e_int_all = np.concatenate([e_int, -e_int])
    R_sm, R_lg = 0.35, 0.42
    w_sm = rng.uniform(0.5, 1.0, size=n_obj)
    w_lg = rng.uniform(0.5, 1.0, size=n_obj)

    def _make_arm(g: float) -> dict[str, dict[str, np.ndarray]]:
        # Construct exact weighted sums with m and c1, c2
        m_sm_true, m_lg_true = -0.002, 0.003
        c1_sm_true, c1_lg_true = 0.001, -0.0005
        c2_sm_true, c2_lg_true = -0.0004, 0.0002
        e1_sm = e_int_all + R_sm * ((1.0 + m_sm_true) * g + c1_sm_true)
        e1_lg = e_int_all + R_lg * ((1.0 + m_lg_true) * g + c1_lg_true)
        e2_sm = -e_int_all + R_sm * c2_sm_true
        e2_lg = -e_int_all + R_lg * c2_lg_true
        # Make w symmetric across 90-deg pairs for exact shape-noise cancellation
        w_s = np.concatenate([w_sm[:n_pairs], w_sm[:n_pairs]])
        w_l = np.concatenate([w_lg[:n_pairs], w_lg[:n_pairs]])
        zeros = np.zeros(n_obj, dtype=np.int32)
        return {
            "all": {"e1": 0.5 * (e1_sm + e1_lg), "e2": 0.5 * (e2_sm + e2_lg), "w": np.ones(n_obj), "Rw11": np.full(n_obj, 0.5 * (R_sm + R_lg)), "Rw22": np.full(n_obj, 0.5 * (R_sm + R_lg)), "flags": zeros},
            "small": {"e1": e1_sm, "e2": e2_sm, "w": w_s, "Rw11": w_s * R_sm, "Rw22": w_s * R_sm, "flags": zeros},
            "large": {"e1": e1_lg, "e2": e2_lg, "w": w_l, "Rw11": w_l * R_lg, "Rw22": w_l * R_lg, "flags": zeros},
        }

    res = calibrate_genshear_paired_size_split(_make_arm(+g_true), _make_arm(-g_true), pair_id, g_true=g_true)
    assert isinstance(res, GenshearSizeSplitResult)
    assert res.m_small == pytest.approx(-0.002, abs=1e-10)
    assert res.m_large == pytest.approx(0.003, abs=1e-10)
    assert res.delta_m == pytest.approx(0.005, abs=1e-10)
    assert res.c1_small == pytest.approx(0.001, abs=1e-10)
    assert res.c1_large == pytest.approx(-0.0005, abs=1e-10)
    assert res.c2_small == pytest.approx(-0.0004, abs=1e-10)
    assert res.c2_large == pytest.approx(0.0002, abs=1e-10)


def test_fit_dome_seeing_model_recovers_synthetic_truth_and_cv() -> None:
    rng = np.random.default_rng(123)
    n_exp = 60
    night_id = np.repeat(np.arange(15), 4)
    dimm = rng.uniform(0.40, 1.05, size=n_exp)
    airmass = rng.uniform(1.02, 1.70, size=n_exp)
    t_atm = 0.36 * (dimm ** 2) * (airmass ** 1.2)
    true_model = DomeSeeingModel(atm_scale=0.52, t_dome0_arcsec2=0.075, coeff_airmass_arcsec2=0.045)
    t_true = predict_exposure_T_arcsec2(t_atm, dimm, airmass, true_model)
    t_obs = t_true * (1.0 + rng.normal(0.0, 0.03, size=n_exp))

    fitted, diag = fit_dome_seeing_model(dimm, airmass, t_obs, t_atm, night_id=night_id, n_folds=5)
    assert fitted.atm_scale == pytest.approx(0.52, abs=0.06)
    assert fitted.t_dome0_arcsec2 == pytest.approx(0.075, abs=0.015)
    assert fitted.coeff_airmass_arcsec2 == pytest.approx(0.045, abs=0.015)
    assert abs(diag["median_ratio_oof"] - 1.0) < 0.03
    assert diag["rms_frac_err_oof"] < 0.05
    # Round-trip dict & PhysicalPsfConfig builder
    assert DomeSeeingModel.from_dict(fitted.to_dict()) == fitted
    cfg = build_conditioned_physical_psf_config(
        150.0, 30.0, dimm_arcsec=0.65, mass_arcsec=0.30, airmass=1.2, alt_deg=56.4, az_deg=180.0, dome_model=fitted
    )
    assert isinstance(cfg, PhysicalPsfConfig)
    assert cfg.j_dome > 0.0
    assert 0.1 < cfg.atmosphere.atm_scale < 1.5
    assert predict_dome_seeing_fwhm(0.65, 1.2, fitted) > 0.2
