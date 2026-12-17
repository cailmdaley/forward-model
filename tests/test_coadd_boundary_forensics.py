"""Unit tests for `narcissus.images.psf.coadd_boundary_forensics`."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.coadd_boundary_forensics import (
    compute_crn_shear_bias,
    compute_star_edge_profile,
    detect_weight_map_steps,
    fit_cv_poly2d,
    project_bias_over_footprint,
    synthesize_stepped_weight_stamp,
)


def test_detect_weight_map_steps_vertical_and_horizontal() -> None:
    """Synthetic weight map with one vertical 5->4 step and one horizontal 5->3 step."""
    w = np.full((200, 200), 5.0, dtype=np.float32)
    w[:, 100:] = 4.0  # vertical step: |Δw|/max = 0.20 > 0.15
    w[150:, :] *= 0.6  # horizontal step: |Δw|/max = 0.40 > 0.15
    # Add an isolated 1-px cosmic-ray defect that median_size=7 + min_segment_px=15 must reject
    w[40, 40] = 1.0

    geom = detect_weight_map_steps(
        w, step_threshold=0.15, median_size=7, min_segment_px=15, pixel_scale_arcsec=0.2
    )
    assert geom.edge_pixel_frac_vert > 0.0
    assert geom.edge_pixel_frac_horiz > 0.0
    assert np.isclose(geom.median_step_amp_vert, 0.20, atol=0.02)
    assert np.isclose(geom.median_step_amp_horiz, 0.40, atol=0.02)
    # Isolated CR defect at (40, 40) must NOT be flagged as a macro edge
    assert not geom.edge_any[40, 40]
    # Vertical edge at col 99 should have dist_vert == 0
    assert geom.dist_vert_arcsec[50, 99] == 0.0
    # Horizontal edge at row 149 should have dist_horiz == 0
    assert geom.dist_horiz_arcsec[149, 50] == 0.0
    # Disjoint nearest-edge histograms must sum to 1.0
    assert np.isclose(np.sum(geom.hist_vert_dom) + np.sum(geom.hist_horiz_dom), 1.0, atol=1e-6)
    # Cumulative area fractions must be non-decreasing
    fvals = [geom.frac_any[r] for r in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0)]
    assert all(fvals[i] <= fvals[i + 1] + 1e-12 for i in range(len(fvals) - 1))


def test_detect_weight_map_steps_uniform_has_zero_edges() -> None:
    """A flat weight map with small smooth gradient (<1%) yields zero edges."""
    yy, xx = np.mgrid[0:100, 0:100]
    w = (5.0 + 0.001 * xx + 0.001 * yy).astype(np.float32)
    geom = detect_weight_map_steps(w, step_threshold=0.15, median_size=5, min_segment_px=11)
    assert geom.edge_pixel_frac_any == 0.0
    assert geom.frac_any[10.0] == 0.0


def test_fit_cv_poly2d_recovers_smooth_field() -> None:
    """Out-of-fold 2D cubic polynomial recovers a noiseless cubic PSF field to machine precision."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 10000.0, size=200)
    y = rng.uniform(0.0, 10000.0, size=200)
    u = (x - 5000.0) / 5000.0
    v = (y - 5000.0) / 5000.0
    z = 0.20 + 0.01 * u - 0.02 * v + 0.005 * u * v + 0.003 * u**3 - 0.002 * v**2
    pred = fit_cv_poly2d(x, y, z, degree=3, n_folds=5, seed=1)
    assert np.max(np.abs(pred - z)) < 1e-7


def test_compute_star_edge_profile_bins_and_orientations() -> None:
    """Star edge profile accurately separates vertical vs horizontal and near vs far bins."""
    d = np.array([0.5, 0.5, 1.5, 1.5, 12.0, 12.0])
    vdom = np.array([True, False, True, False, True, False])
    dt = np.array([0.02, -0.02, 0.01, -0.01, 0.0, 0.0])
    de1 = np.array([0.004, -0.004, 0.002, -0.002, 0.0, 0.0])
    de2 = np.zeros_like(dt)

    profs = compute_star_edge_profile(d, vdom, dt, de1, de2, bin_edges_arcsec=(0.0, 1.0, 3.0, 20.0))
    by_key = {(p.orientation, p.d_lo_arcsec): p for p in profs}
    assert by_key[("vertical", 0.0)].n_stars == 1
    assert np.isclose(by_key[("vertical", 0.0)].mean_de1, 0.004)
    assert np.isclose(by_key[("horizontal", 0.0)].mean_de1, -0.004)
    assert np.isclose(by_key[("all", 0.0)].mean_de1, 0.0)
    assert np.isclose(by_key[("all", 0.0)].rms_de1, 0.004)


def test_synthesize_stepped_weight_stamp_geometry() -> None:
    """Verify 5->4 and 5->3 noise-RMS ratios and vertical/horizontal symmetry."""
    s_v, m_v = synthesize_stepped_weight_stamp(64, 0.0, "vertical", nexp_high=5, nexp_low=4, sigma_high=2.0)
    s_h, m_h = synthesize_stepped_weight_stamp(64, 0.0, "horizontal", nexp_high=5, nexp_low=4, sigma_high=2.0)
    assert np.array_equal(m_v, m_h.T)
    assert np.allclose(s_v, s_h.T)
    assert np.isclose(s_v[0, 0], 2.0)
    assert np.isclose(s_v[0, -1], 2.0 * np.sqrt(5.0 / 4.0))

    with pytest.raises(ValueError):
        synthesize_stepped_weight_stamp(64, 0.0, "diagonal")


def test_compute_crn_shear_bias_exact_recovery() -> None:
    """90-deg CRN shear estimator recovers exact injected (m, c1, c2) with tiny SE."""
    rng = np.random.default_rng(123)
    n_pairs = 100
    g_true = 0.02
    m_inj = -0.015
    c1_inj = 0.002
    c2_inj = -0.001
    R = 0.85

    phi = rng.uniform(0.0, np.pi, size=n_pairs)
    e_int = rng.uniform(0.1, 0.4, size=n_pairs)
    e1_0 = np.empty(2 * n_pairs)
    e2_0 = np.empty(2 * n_pairs)
    e1_0[0::2] = e_int * np.cos(2 * phi)
    e1_0[1::2] = -e1_0[0::2]
    e2_0[0::2] = e_int * np.sin(2 * phi)
    e2_0[1::2] = -e2_0[0::2]

    R_arr = np.full(2 * n_pairs, R)
    pid = np.repeat(np.arange(n_pairs), 2)
    e1_p = e1_0 + R * ((1.0 + m_inj) * g_true + c1_inj)
    e1_m = e1_0 + R * (-(1.0 + m_inj) * g_true + c1_inj)
    e2_p = e2_0 + R * c2_inj
    e2_m = e2_0 + R * c2_inj

    res = compute_crn_shear_bias(e1_p, e1_m, e2_p, e2_m, R_arr, R_arr, R_arr, R_arr, pid, g_true=g_true, axis=1)
    assert np.isclose(res["m"], m_inj, atol=1e-10)
    assert np.isclose(res["c1"], c1_inj, atol=1e-10)
    assert np.isclose(res["c2"], c2_inj, atol=1e-10)
    assert res["m_err"] < 1e-10


def test_project_bias_over_footprint_exact_integral() -> None:
    """Footprint projection accurately integrates step-weighted bias and flags thresholds."""
    d_grid = [0.0, 2.0, 5.0]
    edges = np.array([0.0, 2.0, 5.0, 100.0])
    # 20% in [0, 2]" vertical, 10% in [0, 2]" horizontal, rest far (>5")
    hv = np.array([0.20, 0.0, 0.50])
    hh = np.array([0.10, 0.0, 0.20])
    # Constant +0.01 (+1%) dm1 inside [0, 2]" (mid=1.0 -> interp=0.01) -> 0.30 * 0.01 = 0.003 (0.3% > 0.1%)
    dm_v = [0.01, 0.01, 0.0]
    dm_h = [0.01, 0.01, 0.0]
    zeros = [0.0, 0.0, 0.0]
    se = [0.001, 0.001, 0.001]

    proj = project_bias_over_footprint(
        "mcal_0.707", "test_arm", d_grid,
        zeros, se, zeros, se, zeros, se, zeros, se,
        dm_v, se, dm_h, se, zeros, se, zeros, se,
        edges, hv, hh,
    )
    assert np.isclose(proj.mean_dm1, 0.003, atol=1e-9)
    assert proj.exceeds_0p1pct is True
    assert proj.is_clean_null_0p05pct is False
