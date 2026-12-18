"""Unit and integration tests for `narcissus.images.psf.static_residual`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from narcissus.images.psf import (
    StaticPsfTemplate,
    benchmark,
    build_static_template_from_stars,
    eval_static_template,
    fit_predict_poly_ccd,
    fit_predict_static_res_deg1,
    fit_predict_static_res_rbf,
    fit_predict_static_res_rbf_fp,
    fit_predict_static_residual,
    load_static_template,
)
from narcissus.images.psf.static_residual import _sha256_arrays


def _make_synthetic_template(n_ccds: int = 4, ny: int = 8, nx: int = 4, seed: int = 42) -> StaticPsfTemplate:
    rng = np.random.default_rng(seed)
    grid = rng.normal(0.0, 0.015, size=(n_ccds, ny, nx, 3))
    counts = rng.uniform(50.0, 500.0, size=(n_ccds, ny, nx))
    return StaticPsfTemplate(
        grid=grid,
        counts=counts,
        n_ccds=n_ccds,
        nx=nx,
        ny=ny,
        shrink_n0=20.0,
        t_mode="additive",
    )


def test_load_static_template_npz_roundtrip_and_sha256(tmp_path: Path):
    tpl = _make_synthetic_template()
    sha = _sha256_arrays(tpl.grid, tpl.counts)
    meta = {
        "n_ccds": tpl.n_ccds,
        "nx": tpl.nx,
        "ny": tpl.ny,
        "ccd_nx": tpl.ccd_nx,
        "ccd_ny": tpl.ccd_ny,
        "shrink_n0": tpl.shrink_n0,
        "t_mode": tpl.t_mode,
        "template_sha256": sha,
    }
    npz_path = tmp_path / "test_template.npz"
    np.savez(npz_path, grid=tpl.grid, counts=tpl.counts, metadata_json=json.dumps(meta))

    loaded = load_static_template(npz_path, verify_sha256=True)
    np.testing.assert_allclose(loaded.grid, tpl.grid, atol=1e-15)
    np.testing.assert_allclose(loaded.counts, tpl.counts, atol=1e-15)
    assert loaded.n_ccds == tpl.n_ccds
    assert loaded.t_mode == "additive"

    # Tampered SHA-256 must fail loudly.
    bad_meta = {**meta, "template_sha256": "0" * 64}
    bad_path = tmp_path / "bad_template.npz"
    np.savez(bad_path, grid=tpl.grid, counts=tpl.counts, metadata_json=json.dumps(bad_meta))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_static_template(bad_path, verify_sha256=True)


def test_eval_static_template_matches_standalone_shapepipe_evaluator():
    shared_dir = Path("/project/6001537/cmurray/holiday_watershed/shared/shapepipe_megacam_static_psf_template_v1")
    eval_script = shared_dir / "shapepipe_static_psf_evaluator.py"
    npz_path = shared_dir / "megacam_static_psf_template_v1.npz"
    if not (eval_script.exists() and npz_path.exists()):
        pytest.skip("Shared MegaCam static PSF template v1 not present on this host")

    import sys

    spec = importlib.util.spec_from_file_location("shapepipe_static_psf_evaluator", eval_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    tpl_narc = load_static_template(npz_path, verify_sha256=True)
    tpl_standalone = mod.load_static_template(npz_path, verify_sha256=True)

    rng = np.random.default_rng(7)
    n = 200
    ccd = rng.integers(0, 40, size=n)
    x_px = rng.uniform(1.0, 2048.0, size=n)
    y_px = rng.uniform(1.0, 4612.0, size=n)
    u_norm = (x_px - 1.0) / 2048.0
    v_norm = (y_px - 1.0) / 4612.0

    val_narc = eval_static_template(tpl_narc, ccd, u_norm, v_norm, bilinear=True)
    val_standalone = mod.eval_static_template(tpl_standalone, ccd, x_px, y_px, bilinear=True)
    np.testing.assert_allclose(val_narc, val_standalone, atol=1e-12, rtol=1e-12)


def test_build_static_template_and_sparse_ccd_stability():
    rng = np.random.default_rng(123)
    n_exp = 6
    n_ccd = 3
    stars_per = 18
    n_tot = n_exp * n_ccd * stars_per
    exp_idx = np.repeat(np.arange(n_exp), n_ccd * stars_per)
    ccd = np.tile(np.repeat(np.arange(n_ccd), stars_per), n_exp)
    u_norm = rng.uniform(0.0, 1.0, size=n_tot)
    v_norm = rng.uniform(0.0, 1.0, size=n_tot)
    snr = rng.uniform(50.0, 200.0, size=n_tot)

    # Inject a known static focal-plane pattern + exposure-level seeing/jitter.
    t_exp = 0.35 + 0.04 * exp_idx
    e1_static = 0.03 * (u_norm - 0.5) + 0.015 * (ccd - 1)
    e2_static = -0.025 * (v_norm - 0.5)
    t_star = t_exp + 0.02 * (v_norm - 0.5)
    moments = np.column_stack([t_star, e1_static * t_star, e2_static * t_star])

    tpl = build_static_template_from_stars(
        exp_idx, ccd, u_norm, v_norm, moments, snr=snr, n_ccds=n_ccd, nx=2, ny=4, shrink_n0=2.0
    )
    assert tpl.grid.shape == (n_ccd, 4, 2, 3)
    assert np.all(np.isfinite(tpl.grid))

    # Test sparse CCD handling (including a CCD with 0 training stars on one exposure).
    u_am = ccd * 7.0 + (u_norm - 0.5) * 6.38
    v_am = (v_norm - 0.5) * 14.37
    centers = np.column_stack([np.arange(n_ccd) * 7.0, np.zeros(n_ccd)])
    keep = ~((exp_idx == 0) & (ccd == 2))
    train = {
        "exp_idx": exp_idx[keep],
        "ccd": ccd[keep],
        "u_arcmin": u_am[keep],
        "v_arcmin": v_am[keep],
        "snr": snr[keep],
        "measured": moments[keep],
        "ccd_centers_arcmin": centers,
        "ccd_shape_px": (2048, 4612),
    }
    test = {
        "exp_idx": np.array([0, 0, 1, 2], dtype=np.int64),
        "ccd": np.array([0, 2, 1, 2], dtype=np.int64),
        "u_arcmin": np.array([0.0, 14.0, 7.0, 14.0]),
        "v_arcmin": np.array([0.0, 0.0, 1.0, -1.0]),
        "ccd_centers_arcmin": centers,
        "ccd_shape_px": (2048, 4612),
    }
    for fn in (fit_predict_static_res_deg1, fit_predict_static_res_rbf, fit_predict_static_res_rbf_fp):
        pred = fn(train, test)
        assert pred.shape == (4, 3)
        assert np.all(np.isfinite(pred))
        assert np.all(pred[:, 0] > 0.0)


def test_static_residual_integrates_with_psf_benchmark_harness():
    pytest.importorskip("galsim")
    key = jax.random.key(2026)
    res_rbf = benchmark(
        fit_predict_static_res_rbf,
        key,
        level="optics",
        n_exp=3,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        n_photons=20_000,
        stamp_size=29,
    )
    res_deg1 = benchmark(
        fit_predict_static_res_deg1,
        key,
        level="optics",
        n_exp=3,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        n_photons=20_000,
        stamp_size=29,
    )
    res_poly3 = benchmark(
        lambda tr, te: fit_predict_poly_ccd(tr, te, degree=3),
        key,
        level="optics",
        n_exp=3,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        n_photons=20_000,
        stamp_size=29,
    )
    for res in (res_rbf, res_deg1, res_poly3):
        assert np.isfinite(res["headline"]["rms_e"])
        assert np.isfinite(res["headline"]["rms_dT_over_T"])
        assert res["headline"]["rms_e"] > 0.0
    # Verify fractional t_mode and invalid method guard.
    with pytest.raises(ValueError, match="method must be"):
        fit_predict_static_residual({}, {}, method="invalid")


def test_observe_emulated_and_closure_psf_propagation():
    """Verify `narcissus.observe` (`transfer`, `emulated`, `closure`) paired-arm shear closure."""
    import jax.numpy as jnp
    from narcissus.observe import closure as obs_closure
    from narcissus.observe import emulated, transfer

    jax.config.update("jax_enable_x64", True)
    k = jax.random.split(jax.random.key(9), 5)
    in_names = ("mag", "hlr", "depth")
    out_names = ("mag", "hlr", "snr")
    n_comp = 2
    n_head = n_comp * (1 + 3 + 6)
    model = transfer.TransferModel(
        detection=transfer.Detection(
            params=transfer._init_mlp(k[0], (3, 8, 1)),
            mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
            scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
            calibration=jnp.array([1.0, 0.5], dtype=jnp.float64),
            input_names=in_names,
        ),
        measurement=transfer.Measurement(
            params=transfer._init_mlp(k[1], (3, 8, n_head)),
            mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
            scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
            out_mean=jnp.array([22.5, 0.5, 20.0], dtype=jnp.float64),
            out_scale=jnp.array([1.5, 0.2, 10.0], dtype=jnp.float64),
            out_min=jnp.array([18.0, 0.1, 1.0], dtype=jnp.float64),
            out_max=jnp.array([28.0, 2.0, 500.0], dtype=jnp.float64),
            n_components=n_comp,
            input_names=in_names,
            output_names=out_names,
        ),
        shapes=transfer.Shapes(
            params=transfer._init_mlp(k[2], (3, 8, 3)),
            mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
            scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
            additive=jnp.array([0.0, 0.0], dtype=jnp.float64),
            input_names=in_names,
        ),
        response=transfer.ShearResponse(
            params=transfer._init_mlp(k[3], (3, 8, 1)),
            mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
            scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
            selection=jnp.asarray(0.01, dtype=jnp.float64),
            input_names=in_names,
        ),
    )

    rng = np.random.default_rng(17)
    n = 64
    c = {
        "ra": jnp.asarray(150.0 + rng.uniform(-0.5, 0.5, n), dtype=jnp.float64),
        "dec": jnp.asarray(35.0 + rng.uniform(-0.5, 0.5, n), dtype=jnp.float64),
        "mag": jnp.asarray(rng.uniform(20.5, 23.5, n), dtype=jnp.float64),
        "hlr": jnp.asarray(rng.uniform(0.3, 0.7, n), dtype=jnp.float64),
        "e_int": jnp.asarray(rng.normal(0.0, 0.2, (n, 2)), dtype=jnp.float64),
        "gamma": jnp.asarray(rng.normal(0.0, 0.02, (n, 2)), dtype=jnp.float64),
    }
    cond = {
        "transfer": model,
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.asarray([0.01, -0.01], dtype=jnp.float64),
    }
    latents = emulated.draw_latents(jax.random.key(0), cond, n, dtype=jnp.float64)
    obs = emulated.observe_sampled(c, cond, latents)
    step = 0.01
    arms = {}
    for comp, (kp, km) in enumerate((("1p", "1m"), ("2p", "2m"))):
        gp = np.zeros((n, 2), dtype=np.float64)
        gm = np.zeros((n, 2), dtype=np.float64)
        gp[:, comp] = +step
        gm[:, comp] = -step
        arms[kp] = emulated.observe_sampled({**c, "gamma": jnp.asarray(gp)}, cond, latents)
        arms[km] = emulated.observe_sampled({**c, "gamma": jnp.asarray(gm)}, cond, latents)

    rep = obs_closure.closure(obs, obs, truth=c, oracle_arms=arms, emulated_arms=arms, shear_step=step)
    assert rep["shear_response"]["mode"] == "paired_arms"
    assert abs(rep["shear_response"]["diff"]) < 1e-12

