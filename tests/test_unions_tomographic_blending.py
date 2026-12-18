"""Unit tests for River 1 Wave 19 tomographic 4x4 shear-response matrix M_ab,
MacCrann+22 effective n_eff(z) / Delta z_blend, and mock UNIONS Fisher propagation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.observe.unions_tomographic_blending import (
    DR1_F_UNREC,
    DR1_P_PHYS,
    N_TOMO_BINS,
    TOMO_BINS,
    UNIONS_SOM_MEAN_Z,
    apply_selective_shear_to_companion,
    build_companion_bin_probability_matrix,
    build_unions_source_nz,
    chromatic_dT_over_T_2col_correction,
    chromatic_dT_over_T_true,
    compute_effective_nz_and_dz_blend,
    compute_mock_unions_fisher_budget,
    extract_tomographic_response_matrix,
    quadratic_smooth_weight_np,
    shift_nz_array,
)


def test_companion_population_matrix_normalization_and_zero_diag():
    pop = build_companion_bin_probability_matrix()
    assert pop.p_iso.shape == (4,)
    assert pop.p_phys.shape == (4,)
    assert pop.p_proj_mat.shape == (4, 4)

    # Diagonal of chance-projection matrix must be identically zero
    np.testing.assert_allclose(np.diag(pop.p_proj_mat), 0.0, atol=1e-15)

    # Exact probability conservation per primary bin
    row_totals = pop.p_iso + pop.p_phys + pop.p_proj_total
    np.testing.assert_allclose(row_totals, 1.0, atol=1e-12)

    for a, bname in enumerate(TOMO_BINS):
        assert math.isclose(pop.p_phys[a], DR1_P_PHYS[bname], rel_tol=1e-12)
        assert math.isclose(pop.p_phys[a] + pop.p_proj_total[a], DR1_F_UNREC[bname], rel_tol=1e-12)


def test_selective_shear_geometry_physical_vs_projected_vs_isolated():
    gamma_s2 = [0.0, 0.02, 0.0, 0.0]

    # Isolated galaxy in S1 when only S2 is sheared -> completely unchanged
    iso = apply_selective_shear_to_companion(0, -1, False, 0.0, 0.0, gamma_s2)
    assert not iso.changed_from_noshear
    assert iso.primary_g1 == 0.0
    assert iso.comp_g1 == 0.0

    # Same-z physical pair in S2 when S2 is sheared -> profile AND separation co-sheared
    phys = apply_selective_shear_to_companion(1, 1, True, 1.5, math.pi / 4.0, gamma_s2)
    assert phys.changed_from_noshear
    assert phys.primary_g1 == pytest.approx(0.02)
    assert phys.comp_g1 == pytest.approx(0.02)
    dx0 = 1.5 * math.cos(math.pi / 4.0)
    dy0 = 1.5 * math.sin(math.pi / 4.0)
    assert phys.dx_comp_arcsec == pytest.approx(dx0 * 1.02)
    assert phys.dy_comp_arcsec == pytest.approx(dy0 * 0.98)

    # Chance projection: primary in S1, companion in S2 when S2 is sheared
    # -> primary unsheared, companion profile sheared, separation vector NOT co-sheared
    proj = apply_selective_shear_to_companion(0, 1, False, 1.5, math.pi / 4.0, gamma_s2)
    assert proj.changed_from_noshear
    assert proj.primary_g1 == 0.0
    assert proj.comp_g1 == pytest.approx(0.02)
    assert proj.dx_comp_arcsec == pytest.approx(dx0)
    assert proj.dy_comp_arcsec == pytest.approx(dy0)

    # Chance projection: primary in S1, companion in S3 when S2 is sheared -> unchanged
    proj_other = apply_selective_shear_to_companion(0, 2, False, 1.5, 0.3, gamma_s2)
    assert not proj_other.changed_from_noshear


def test_extract_tomographic_response_matrix_exact_recovery_and_linearity():
    rng = np.random.default_rng(42)
    n_tiles = 20
    g_step = 0.02

    M_true = np.array(
        [
            [0.980, 0.008, 0.006, 0.004],
            [0.005, 0.975, 0.009, 0.005],
            [0.004, 0.007, 0.968, 0.008],
            [0.003, 0.005, 0.009, 0.960],
        ],
        dtype=np.float64,
    )

    den = np.full((n_tiles, 4, 4), 100.0)
    noise = rng.normal(0.0, 0.0005, size=(n_tiles, 4, 4))
    # Tile-wise linear response around M_true
    M_tiles = M_true[None, :, :] + noise
    num_p = den * (M_tiles * g_step)
    num_m = den * (-M_tiles * g_step)

    # Uniform-shear arm = exact row sum of M_tiles
    unif_den = np.full((n_tiles, 4), 100.0)
    R_unif_tiles = np.sum(M_tiles, axis=2)
    unif_num_p = unif_den * (R_unif_tiles * g_step)
    unif_num_m = unif_den * (-R_unif_tiles * g_step)

    res = extract_tomographic_response_matrix(
        num_p, den, num_m, den, unif_num_p, unif_den, unif_num_m, unif_den, g_step=g_step
    )
    assert res["M_ab"].shape == (4, 4)
    assert res["M_ab_cov"].shape == (16, 16)
    np.testing.assert_allclose(res["M_ab"], np.mean(M_tiles, axis=0), atol=1e-12)
    np.testing.assert_allclose(res["linearity_residual"], 0.0, atol=1e-12)
    assert res["passes_linearity_2sigma"] is True

    # Covariance must be symmetric positive semi-definite
    eigvals = np.linalg.eigvalsh(res["M_ab_cov"])
    assert np.min(eigvals) >= -1e-14
    assert np.all(res["M_ab_err"] > 0.0)


def test_extract_tomographic_response_matrix_isolated_control_zero_offdiag():
    n_tiles = 10
    g_step = 0.02
    M_iso = np.diag([0.992, 0.988, 0.985, 0.980])
    den = np.full((n_tiles, 4, 4), 50.0)
    num_p = den * (M_iso[None, :, :] * g_step)
    num_m = -num_p
    unif_den = np.full((n_tiles, 4), 50.0)
    unif_num_p = unif_den * (np.diag(M_iso)[None, :] * g_step)
    unif_num_m = -unif_num_p

    res = extract_tomographic_response_matrix(
        num_p, den, num_m, den, unif_num_p, unif_den, unif_num_m, unif_den, g_step=g_step
    )
    assert res["offdiag_frob"] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(res["offdiag_sum"], 0.0, atol=1e-15)


def test_effective_nz_and_dz_blend_analytical_identity():
    zg, nz = build_unions_source_nz()
    assert nz.shape == (N_TOMO_BINS, len(zg))

    # Identity matrix -> zero dz_blend and identical n_eff(z)
    eff_id = compute_effective_nz_and_dz_blend(np.eye(4), zg, nz)
    np.testing.assert_allclose(eff_id["z_mean_base"], UNIONS_SOM_MEAN_Z, atol=2e-4)
    np.testing.assert_allclose(eff_id["dz_blend"], 0.0, atol=1e-12)
    np.testing.assert_allclose(eff_id["nz_eff"], eff_id["nz_base"], atol=1e-12)

    # Positive off-diagonal blending -> S1 shifts UP (+), S4 shifts DOWN (-)
    M = np.array(
        [
            [0.98, 0.01, 0.01, 0.01],
            [0.01, 0.97, 0.01, 0.01],
            [0.01, 0.01, 0.96, 0.01],
            [0.01, 0.01, 0.01, 0.95],
        ]
    )
    rng = np.random.default_rng(7)
    M_jk = M[None, :, :] + rng.normal(0.0, 0.001, size=(12, 4, 4))
    eff = compute_effective_nz_and_dz_blend(M, zg, nz, M_ab_jk=M_jk)

    # Exact analytical check: dz_a = sum_{b!=a} M_ab (<z>_b - <z>_a) / sum_b M_ab
    zm = eff["z_mean_base"]
    expected_dz = np.array(
        [sum(M[a, b] * (zm[b] - zm[a]) for b in range(4)) / np.sum(M[a]) for a in range(4)]
    )
    np.testing.assert_allclose(eff["dz_blend"], expected_dz, atol=1e-10)
    assert eff["dz_blend"][0] > 0.0  # S1 shifts higher
    assert eff["dz_blend"][3] < 0.0  # S4 shifts lower
    assert np.all(eff["dz_blend_err"] > 0.0)
    assert np.min(np.linalg.eigvalsh(eff["dz_blend_cov"])) >= -1e-14


def test_smooth_weight_and_chromatic_helpers():
    w = quadratic_smooth_weight_np(np.array([15.0, 40.0, 100.0]), np.array([0.5, 1.0, 2.5]))
    assert np.all((w > 0.0) & (w < 1.0))

    gr = np.array([0.8, 1.2, 1.6])
    ri = np.array([0.3, 0.5, 0.7])
    dt_corr = chromatic_dT_over_T_2col_correction(gr, ri, "S3")
    dt_true = chromatic_dT_over_T_true(gr, ri, "S3", rng=np.random.default_rng(1))
    assert dt_corr.shape == (3,)
    assert dt_true.shape == (3,)
    assert not np.allclose(dt_corr, dt_true)


def test_mock_unions_fisher_budget_cosmic_shear_and_3x2pt():
    zg, nz_s = build_unions_source_nz()
    # Simple synthetic 5-bin lens n(z) for unit test
    z_l = np.linspace(0.0, 1.5, 151)
    lens_means = (0.25, 0.42, 0.58, 0.72, 0.90)
    nz_l = np.array([np.exp(-0.5 * ((z_l - zm) / 0.08) ** 2) for zm in lens_means])

    M_blend = np.array(
        [
            [0.985, 0.008, 0.006, 0.004],
            [0.005, 0.980, 0.008, 0.005],
            [0.004, 0.007, 0.972, 0.008],
            [0.003, 0.005, 0.009, 0.960],
        ]
    )

    cs = compute_mock_unions_fisher_budget(M_blend, zg, nz_s, probe="cosmic_shear", n_ell=12)
    assert cs["sigma_s8"] > 0.0 and cs["sigma_om"] > 0.0 and cs["fom_s8_om"] > 0.0
    assert cs["scenarios"]["exact_neff_closure"]["delta_S8_sigma"] == pytest.approx(0.0, abs=1e-12)
    assert abs(cs["scenarios"]["naive_unif_m_only"]["delta_S8_sigma"]) > 0.01

    x3 = compute_mock_unions_fisher_budget(
        M_blend, zg, nz_s, z_l=z_l, nz_l=nz_l, probe="3x2pt", n_ell=12
    )
    assert x3["fom_s8_om"] > cs["fom_s8_om"]  # 3x2pt beats cosmic shear alone
    assert x3["scenarios"]["exact_neff_closure"]["delta_S8_sigma"] == pytest.approx(0.0, abs=1e-12)
    assert abs(x3["scenarios"]["naive_unif_m_only"]["delta_S8_sigma"]) > 0.01

    # Shift utility sanity check
    shifted = shift_nz_array(zg, nz_s, np.array([0.02, -0.01, 0.01, -0.02]))
    assert shifted.shape == nz_s.shape
