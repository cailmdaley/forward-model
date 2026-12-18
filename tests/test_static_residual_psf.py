"""Unit and integration tests for `narcissus.images.psf.static_residual`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from narcissus.images.psf import (
    Gp8Hyperparams,
    Gp8Model,
    StaticPsfTemplate,
    benchmark,
    build_static_template_from_stars,
    eval_static_template,
    fit_gp8_hyperparams_fast,
    fit_predict_poly_ccd,
    fit_predict_static_res_deg1,
    fit_predict_static_res_gp8,
    fit_predict_static_res_gp8_eb,
    fit_predict_static_res_gp8_warm,
    fit_predict_static_res_rbf,
    fit_predict_static_res_rbf_fp,
    fit_predict_static_residual,
    load_static_template,
    moments_to_et,
    predict_gp8,
)
from narcissus.images.psf.static_residual import _predict_gp8_block_diag, _sha256_arrays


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
        n_keys=1,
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
        n_keys=1,
        n_exp=3,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        n_photons=20_000,
        stamp_size=29,
    )
    res_gp8 = benchmark(
        lambda tr, te: fit_predict_static_res_gp8(tr, te, maxiter=15, n_hyper=100),
        key,
        level="optics",
        n_keys=1,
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
        n_keys=1,
        n_exp=3,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        n_photons=20_000,
        stamp_size=29,
    )
    for res in (res_rbf, res_deg1, res_gp8, res_poly3):
        assert np.isfinite(res["headline"]["rms_e"])
        assert np.isfinite(res["headline"]["rms_dT_over_T"])
        assert res["headline"]["rms_e"] > 0.0
    # Verify invalid method and hyper_mode guards.
    with pytest.raises(ValueError, match="method must be"):
        fit_predict_static_residual({}, {}, method="invalid")
    with pytest.raises(ValueError, match="hyper_mode must be"):
        fit_predict_static_res_gp8({}, {}, hyper_mode="invalid")


def test_block_diag_gp8_matches_reference_predict_gp8():
    """Block-diagonal GP8 prediction matches `atmosphere_gp.predict_gp8` to machine precision."""
    rng = np.random.default_rng(77)
    n_tr, n_te, n_ccd = 60, 25, 4
    centers = np.array([[-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0]], dtype=np.float64)
    ccd_tr = rng.integers(0, n_ccd, size=n_tr)
    ccd_te = rng.integers(0, n_ccd, size=n_te)
    uv_tr = centers[ccd_tr] + rng.uniform(-3.0, 3.0, size=(n_tr, 2))
    uv_te = centers[ccd_te] + rng.uniform(-3.0, 3.0, size=(n_te, 2))
    snr_tr = rng.uniform(50.0, 200.0, size=n_tr)
    q_raw = 1.0 / snr_tr**2
    q_norm = q_raw / float(np.median(q_raw))
    y_c = rng.normal(0.0, 0.02, size=(n_tr, 3))
    mean_res = np.array([0.005, -0.003, 0.01], dtype=np.float64)
    pe = Gp8Hyperparams(s_spatial=2e-4, l_spatial=6.5, s_ccd=1e-5, s_grad=2e-6, s_noise0=1e-5, s_noise_snr=5e-5)
    pt = Gp8Hyperparams(s_spatial=5e-4, l_spatial=8.0, s_ccd=2e-5, s_grad=1e-6, s_noise0=2e-5, s_noise_snr=8e-5)

    ref_model = Gp8Model(
        uv_train=uv_tr,
        ccd_train=ccd_tr,
        fine_train=None,
        q_train=q_norm,
        residuals_train=y_c,
        mean_offset=mean_res,
        t_median=1.0,
        ccd_centers=centers,
        params_e=pe,
        params_t=pt,
    )
    ref_pred = predict_gp8(ref_model, uv_te, ccd_te)
    fast_pred = _predict_gp8_block_diag(uv_tr, ccd_tr, q_norm, y_c, mean_res, uv_te, ccd_te, centers, pe, pt)
    np.testing.assert_allclose(fast_pred, ref_pred, rtol=1e-11, atol=1e-12)


def test_static_res_gp8_variants_recover_static_plus_atmosphere():
    """`static_res_gp8`, `_warm`, and `_eb` beat `psfex_deg3` and recover static+atmosphere fields."""
    rng = np.random.default_rng(13)
    n_exp, n_ccds, n_tr_ccd, n_te_ccd = 5, 4, 10, 6
    centers = np.array([[-5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [5.0, 5.0]], dtype=np.float64)
    tpl = _make_synthetic_template(n_ccds=n_ccds, ny=4, nx=2, seed=19)

    def _sample_split(n_per_ccd: int, add_noise: bool):
        exp_l, ccd_l, u_l, v_l, un_l, vn_l, snr_l, mom_l, et_l = [], [], [], [], [], [], [], [], []
        for e in range(n_exp):
            t_exp = 0.30 + 0.02 * e
            ang = 0.7 * e
            for c in range(n_ccds):
                un = rng.uniform(0.05, 0.95, size=n_per_ccd)
                vn = rng.uniform(0.05, 0.95, size=n_per_ccd)
                u = centers[c, 0] + (un - 0.5) * 6.4
                v = centers[c, 1] + (vn - 0.5) * 14.4
                cc = np.full(n_per_ccd, c, dtype=np.int64)
                st = eval_static_template(tpl, cc, u_norm=un, v_norm=vn)
                # Smooth cross-CCD atmospheric field
                atmo_e1 = 0.015 * np.sin(0.15 * u + ang) * np.cos(0.12 * v)
                atmo_e2 = 0.015 * np.cos(0.14 * u - ang) * np.sin(0.11 * v)
                atmo_t = t_exp * (1.0 + 0.02 * np.sin(0.1 * u + 0.1 * v + ang))
                t_val = np.maximum(atmo_t + st[:, 0], 0.1)
                e1 = atmo_e1 + st[:, 1]
                e2 = atmo_e2 + st[:, 2]
                snr = rng.uniform(80.0, 220.0, size=n_per_ccd)
                if add_noise:
                    e1 = e1 + rng.normal(0.0, 0.002, size=n_per_ccd)
                    e2 = e2 + rng.normal(0.0, 0.002, size=n_per_ccd)
                    t_val = np.maximum(t_val + rng.normal(0.0, 0.002, size=n_per_ccd), 0.1)
                exp_l.append(np.full(n_per_ccd, e, dtype=np.int64))
                ccd_l.append(cc)
                u_l.append(u)
                v_l.append(v)
                un_l.append(un)
                vn_l.append(vn)
                snr_l.append(snr)
                et_l.append(np.column_stack([t_val, e1, e2]))
                mom_l.append(np.column_stack([t_val, e1 * t_val, e2 * t_val]))
        d = {
            "exp_idx": np.concatenate(exp_l),
            "ccd": np.concatenate(ccd_l),
            "u_arcmin": np.concatenate(u_l),
            "v_arcmin": np.concatenate(v_l),
            "x_px": np.concatenate(un_l) * 2048.0 + 1.0,
            "y_px": np.concatenate(vn_l) * 4612.0 + 1.0,
            "snr": np.concatenate(snr_l),
            "measured": np.concatenate(mom_l),
            "ccd_centers_arcmin": centers,
            "ccd_shape_px": (2048, 4612),
        }
        return d, np.concatenate(et_l)

    train, _ = _sample_split(n_tr_ccd, add_noise=True)
    test, truth_et = _sample_split(n_te_ccd, add_noise=False)

    pred_poly3 = fit_predict_poly_ccd(train, test, degree=3)
    pred_gp8 = fit_predict_static_res_gp8(train, test, template=tpl, maxiter=20, n_hyper=150, seed=0)
    pred_warm = fit_predict_static_res_gp8_warm(train, test, template=tpl, maxiter=20, maxiter_warm=6, n_hyper=150, seed=0)
    pred_eb = fit_predict_static_res_gp8_eb(train, test, template=tpl, maxiter=20, n_hyper=150, n_calib_exps=2, seed=0)

    def _rms_e(pred: np.ndarray) -> float:
        et = moments_to_et(pred)
        return float(np.sqrt(0.5 * np.mean((et[:, 1] - truth_et[:, 1]) ** 2 + (et[:, 2] - truth_et[:, 2]) ** 2)))

    rms_poly3 = _rms_e(pred_poly3)
    for pred in (pred_gp8, pred_warm, pred_eb):
        assert pred.shape == (len(test["ccd"]), 3)
        assert np.all(np.isfinite(pred))
        assert np.all(pred[:, 0] > 0.0)
        assert _rms_e(pred) < rms_poly3

    # Verify fast hyperparam fitter returns positive finite Gp8Hyperparams.
    uv = np.column_stack([train["u_arcmin"][:40], train["v_arcmin"][:40]])
    pe = fit_gp8_hyperparams_fast(
        uv,
        train["ccd"][:40],
        np.zeros((40, 2), dtype=np.float64),
        train["snr"][:40],
        ccd_centers=train["ccd_centers_arcmin"],
        field="e",
        maxiter=5,
    )
    assert pe.l_spatial >= 1.5 - 1e-9
    assert pe.s_spatial > 0.0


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


def test_gp8_sky_floor_nugget_enforces_lower_bound():
    """Verify `min_noise_snr` enforces a physical lower bound on `s_noise_snr`."""
    from narcissus.images.psf import fit_gp8_hyperparams_fast, megacam_layout

    layout, centers_as = megacam_layout(nx_ccd=3, ny_ccd=2)
    centers = np.array([centers_as[c] for c in range(layout.n_ccd)], dtype=np.float64) / 60.0
    rng = np.random.default_rng(77)
    n = 90
    ccd = rng.integers(0, layout.n_ccd, size=n)
    uv = centers[ccd] + rng.uniform(-2.0, 2.0, size=(n, 2))
    snr = rng.uniform(40.0, 200.0, size=n)
    # Nearly noiseless smooth field that would otherwise collapse s_noise_snr to exp(-20).
    y_e = np.column_stack([0.005 * np.sin(0.2 * uv[:, 0]), 0.005 * np.cos(0.2 * uv[:, 1])])
    floor = 0.5 * float(np.median(1.0 / snr**2))
    params = fit_gp8_hyperparams_fast(
        uv, ccd, y_e, snr, ccd_centers=centers, field="e", maxiter=15, min_noise_snr=floor
    )
    assert params.s_noise_snr >= floor * (1.0 - 1e-9)


def test_static_res_gp8_clip_sigma_rejects_binary_outliers():
    """Verify sky-floor nugget + MAD sigma-clipping protects `static_res_gp8` against binary outliers."""
    from narcissus.images.psf import (
        fit_predict_static_res_gp8_eb,
        fit_predict_static_res_gp8_warm,
        generate_benchmark_case,
        moments_to_et,
    )

    case = generate_benchmark_case(
        jax.random.key(42), level="atmosphere", n_exp=3, nx_ccd=3, ny_ccd=2, test_per_ccd=10
    )
    train = dict(case["train_stars"])
    meas = np.array(train["measured"], copy=True)
    # Inject 5% extreme binary outliers into training stars.
    rng = np.random.default_rng(123)
    n_tr = len(meas)
    out_idx = rng.choice(n_tr, size=max(1, n_tr // 20), replace=False)
    meas[out_idx, 1] += 0.25 * meas[out_idx, 0]
    meas[out_idx, 2] -= 0.20 * meas[out_idx, 0]
    train["measured"] = meas

    pred_unclipped = fit_predict_static_res_gp8_warm(
        train, case["test_positions"], maxiter=15, maxiter_warm=6, seed=0
    )
    pred_warm_cal = fit_predict_static_res_gp8_warm(
        train, case["test_positions"], maxiter=15, maxiter_warm=6, sky_floor_nugget=True, clip_sigma=3.5, seed=0
    )
    pred_eb_cal = fit_predict_static_res_gp8_eb(
        train, case["test_positions"], maxiter=15, sky_floor_nugget=True, clip_sigma=3.5, seed=0
    )

    true_et = moments_to_et(case["test_truth"]["total"])
    rms_unclipped = float(np.sqrt(0.5 * np.mean((moments_to_et(pred_unclipped)[:, 1:] - true_et[:, 1:]) ** 2)))
    rms_warm_cal = float(np.sqrt(0.5 * np.mean((moments_to_et(pred_warm_cal)[:, 1:] - true_et[:, 1:]) ** 2)))
    rms_eb_cal = float(np.sqrt(0.5 * np.mean((moments_to_et(pred_eb_cal)[:, 1:] - true_et[:, 1:]) ** 2)))

    assert np.all(np.isfinite(pred_warm_cal))
    assert np.all(np.isfinite(pred_eb_cal))
    assert rms_warm_cal < rms_unclipped
    assert rms_eb_cal < rms_unclipped


