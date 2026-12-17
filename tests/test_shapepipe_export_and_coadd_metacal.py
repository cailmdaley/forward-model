"""Unit tests for ShapePipe static PSF template export and coupled coadd Metacal calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from narcissus.images.psf import (
    CoaddMetacalSummary,
    ShapePipeTemplateMetadata,
    StaticOpticalTemplate,
    calibrate_coupled_coadd_metacal,
    compute_psf_morphology_interaction,
    compute_template_sha256,
    export_shapepipe_static_template,
    load_shapepipe_static_template,
    moffat_fwhm_from_T,
    verify_standalone_evaluator_parity,
)


def _make_synthetic_template(seed: int = 12345) -> StaticOpticalTemplate:
    rng = np.random.default_rng(seed)
    grid = np.zeros((40, 16, 8, 3), dtype=np.float64)
    grid[:, :, :, 0] = rng.normal(0.0, 0.012, size=(40, 16, 8))
    grid[:, :, :, 1] = rng.normal(0.0, 0.018, size=(40, 16, 8))
    grid[:, :, :, 2] = rng.normal(0.0, 0.018, size=(40, 16, 8))
    counts = rng.integers(50, 500, size=(40, 16, 8)).astype(np.float64)
    return StaticOpticalTemplate(
        grid=grid,
        counts=counts,
        n_ccds=40,
        nx=8,
        ny=16,
        ccd_nx=2048.0,
        ccd_ny=4612.0,
        shrink_n0=20.0,
        t_mode="additive",
    )


def test_shapepipe_export_roundtrip_and_standalone_parity(tmp_path: Path) -> None:
    tpl = _make_synthetic_template()
    meta = ShapePipeTemplateMetadata(
        n_exposures=16872,
        n_stars=11191664,
        n_nights=433,
        date_min="2017-01-01",
        date_max="2025-12-31",
        source_git_sha="deadbeef",
    )
    written = export_shapepipe_static_template(tpl, tmp_path, metadata=meta)
    assert set(written.keys()) == {"npz", "fits", "parquet", "schema", "evaluator", "readme"}
    for p in written.values():
        assert p.exists() and p.stat().st_size > 0

    schema = json.loads(written["schema"].read_text())
    assert schema["template_sha256"] == compute_template_sha256(tpl.grid, tpl.counts)
    assert schema["n_exposures"] == 16872

    # Round-trip both FITS and NPZ via narcissus loader
    for fmt in ("fits", "npz"):
        loaded, lmeta = load_shapepipe_static_template(written[fmt], verify_sha256=True)
        np.testing.assert_allclose(loaded.grid, tpl.grid, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(loaded.counts, tpl.counts, rtol=0.0, atol=1e-15)
        assert lmeta["n_exposures"] == 16872

    # Exact (< 1e-12) parity between standalone pure-NumPy evaluator and narcissus.images.psf
    parity = verify_standalone_evaluator_parity(tmp_path, rng_seed=99, n_test_points=250)
    assert parity["overall_max_abs_diff"] < 1e-12


def test_shapepipe_sha256_tamper_detection(tmp_path: Path) -> None:
    tpl = _make_synthetic_template(seed=7)
    written = export_shapepipe_static_template(tpl, tmp_path, write_fits=False, write_parquet=False)
    d = dict(np.load(written["npz"], allow_pickle=False))
    tampered_grid = d["grid"].copy()
    tampered_grid[0, 0, 0, 0] += 1e-3
    d["grid"] = tampered_grid
    bad_path = tmp_path / "tampered.npz"
    np.savez(bad_path, **d)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_shapepipe_static_template(bad_path, verify_sha256=True)


def test_coupled_coadd_metacal_calibration_and_interaction() -> None:
    rng = np.random.default_rng(2026)
    n_pairs = 400
    g_true = 0.02
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)])

    e1_psf = rng.normal(0.0, 0.04, size=n_pairs)
    e2_psf = rng.normal(0.0, 0.04, size=n_pairs)
    de1_psf = rng.normal(0.0, 0.01, size=n_pairs)
    de2_psf = rng.normal(0.0, 0.01, size=n_pairs)

    e1_psf_2 = np.concatenate([e1_psf, e1_psf])
    e2_psf_2 = np.concatenate([e2_psf, e2_psf])
    de1_psf_2 = np.concatenate([de1_psf, de1_psf])
    de2_psf_2 = np.concatenate([de2_psf, de2_psf])

    # Shared intrinsic shape noise that cancels under 90-deg pairing
    e1_int = rng.normal(0.0, 0.25, size=n_pairs)
    e2_int = rng.normal(0.0, 0.25, size=n_pairs)
    e1_int_2 = np.concatenate([e1_int, -e1_int])
    e2_int_2 = np.concatenate([e2_int, -e2_int])

    def _make_cell(m_true: float, alpha_true: float, beta_true: float, dm_sz_true: float) -> CoaddMetacalSummary:
        R = 0.80
        e1_p = e1_int_2 + R * ((1.0 + m_true) * (+g_true) + alpha_true * e1_psf_2 + beta_true * de1_psf_2)
        e1_m = e1_int_2 + R * ((1.0 + m_true) * (-g_true) + alpha_true * e1_psf_2 + beta_true * de1_psf_2)
        e2_p = e2_int_2 + R * (alpha_true * e2_psf_2 + beta_true * de2_psf_2)
        e2_m = e2_int_2 + R * (alpha_true * e2_psf_2 + beta_true * de2_psf_2)

        def _half(dm_shift: float, sign_g: float) -> dict[str, np.ndarray]:
            e1_h = e1_int_2 + R * ((1.0 + m_true + dm_shift) * sign_g + alpha_true * e1_psf_2 + beta_true * de1_psf_2)
            return {
                "e1": e1_h,
                "e2": e2_p if sign_g > 0 else e2_m,
                "w": np.ones(2 * n_pairs),
                "Rw11": np.full(2 * n_pairs, R),
                "Rw22": np.full(2 * n_pairs, R),
                "flags": np.zeros(2 * n_pairs, dtype=np.int32),
            }

        gs_pos = {"all": _half(0.0, +g_true), "small": _half(0.5 * dm_sz_true, +g_true), "large": _half(-0.5 * dm_sz_true, +g_true)}
        gs_neg = {"all": _half(0.0, -g_true), "small": _half(0.5 * dm_sz_true, -g_true), "large": _half(-0.5 * dm_sz_true, -g_true)}
        return calibrate_coupled_coadd_metacal(
            gs_pos, gs_neg, pair_id,
            e1_psf_true=e1_psf_2, e2_psf_true=e2_psf_2,
            de1_psf=de1_psf_2, de2_psf=de2_psf_2,
            g_true=g_true, n_jackknife=20,
        )

    eb = _make_cell(m_true=0.000, alpha_true=0.010, beta_true=0.0, dm_sz_true=0.000)
    mb = _make_cell(m_true=-0.010, alpha_true=0.025, beta_true=0.2, dm_sz_true=-0.005)
    ed = _make_cell(m_true=-0.030, alpha_true=0.012, beta_true=0.0, dm_sz_true=0.002)
    md = _make_cell(m_true=-0.048, alpha_true=0.032, beta_true=0.2, dm_sz_true=-0.007)

    assert abs(eb.alpha_psf - 0.010) < 1e-12
    assert abs(mb.m_all - (-0.010)) < 1e-12
    assert abs(mb.alpha_psf - 0.025) < 3.0 * max(mb.alpha_psf_err, 1e-3)
    assert abs(mb.beta_dpsf - 0.20) < 3.0 * max(mb.beta_dpsf_err, 1e-2)
    assert abs(mb.delta_m_size - (-0.005)) < 1e-12

    inter = compute_psf_morphology_interaction(eb, mb, ed, md)
    assert abs(inter.delta_m_psf_base - (-0.010)) < 1e-12
    assert abs(inter.delta_m_psf_dr1 - (-0.018)) < 1e-12
    assert abs(inter.delta_m_morph_exact - (-0.030)) < 1e-12
    assert abs(inter.delta_m_interaction - (-0.008)) < 1e-12


def test_moffat_fwhm_from_T() -> None:
    f = moffat_fwhm_from_T(0.432 * (0.70 ** 2), beta=3.5)
    assert abs(f - 0.70) < 1e-4
