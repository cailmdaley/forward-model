"""Unit and gradient tests for the 5-stage ShapePipe transfer emulator primitives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from narcissus.observe import closure, emulated, selection, transfer
from narcissus.redshift import frostz

pytestmark = [
    pytest.mark.decision("observe_and_transfer.transfer_emulator_architecture"),
    pytest.mark.decision("observe_and_transfer.observation_layer"),
    pytest.mark.decision("redshift_calibration.photometric_nz_method"),
]

jax.config.update("jax_enable_x64", True)


def _sixband_toy_model(seed: int = 0) -> transfer.TransferModel:
    """Deterministic multi-band 5-stage TransferModel with 5+ measured outputs and coupling."""
    k = jax.random.split(jax.random.key(seed), 10)
    in_names = ("mag_u", "mag_g", "mag_r", "mag_i", "mag_z", "mag_z2", "hlr", "r_near", "faint_bg_sb", "e_abs")
    out_names = (
        "dmag_u", "dmag_g", "dmag_r", "dmag_i", "dmag_z", "dmag_z2",
        "log_fluxerr_u", "log_fluxerr_g", "log_fluxerr_r", "log_fluxerr_i", "log_fluxerr_z", "log_fluxerr_z2",
        "log_s2n", "log_t_ratio", "log_rchisq_r", "fracflux_r_t", "log_e_score", "rg_metacal", "dz_phot",
    )
    d, k_out, n_comp = len(in_names), len(out_names), 2
    n_head = n_comp * (1 + k_out + k_out * (k_out + 1) // 2)

    mean_in = jnp.array([24.0, 23.5, 22.8, 22.3, 22.0, 22.0, 0.45, 3.0, 0.1, 0.25], dtype=jnp.float64)
    scale_in = jnp.array([1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 0.25, 1.5, 0.2, 0.15], dtype=jnp.float64)

    out_mean = jnp.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.6, -0.7, -0.6, -0.5, -0.4, 1.1, -0.2, 0.05, 0.3, -1.3, 0.78, 0.0],
        dtype=jnp.float64,
    )
    out_scale = jnp.array(
        [0.2, 0.15, 0.1, 0.1, 0.15, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.4, 0.3, 0.15, 0.5, 0.3, 0.12, 0.06],
        dtype=jnp.float64,
    )

    det = transfer.Detection(
        params=transfer._init_mlp(k[0], (d, 16, 1)),
        mean=mean_in,
        scale=scale_in,
        calibration=jnp.array([1.0, 0.4], dtype=jnp.float64),
        input_names=in_names,
    )
    meas = transfer.Measurement(
        params=transfer._init_mlp(k[1], (d, 24, n_head)),
        mean=mean_in,
        scale=scale_in,
        out_mean=out_mean,
        out_scale=out_scale,
        out_min=out_mean - 5.0 * out_scale,
        out_max=out_mean + 5.0 * out_scale,
        n_components=n_comp,
        input_names=in_names,
        output_names=out_names,
    )
    shapes = transfer.Shapes(
        params=transfer._init_mlp(k[2], (d, 16, 3)),
        mean=mean_in,
        scale=scale_in,
        additive=jnp.array([1e-3, -1e-3], dtype=jnp.float64),
        input_names=in_names,
    )
    rp = transfer._init_mlp(k[3], (d, 16, 1))
    rp[-1] = (rp[-1][0] * 0.1, rp[-1][1] + 0.75)
    resp = transfer.ShearResponse(
        params=rp,
        mean=mean_in,
        scale=scale_in,
        selection=jnp.asarray(0.0, dtype=jnp.float64),
        input_names=in_names,
    )
    cp_obs = transfer._init_mlp(k[4], (d, 12, 6))
    cp_obs[-1] = (cp_obs[-1][0] * 0.05, cp_obs[-1][1] + 0.02)
    coupling = transfer.ShearCoupling(
        mean=mean_in,
        scale=scale_in,
        input_names=in_names,
        obs_params=cp_obs,
        obs_output_names=("log_s2n", "log_t_ratio", "log_rchisq_r", "fracflux_r_t", "log_e_score", "dz_phot"),
    )
    return transfer.TransferModel(det, meas, shapes, resp, coupling=coupling)


def test_crowding_features_separates_bright_blends_and_faint_background():
    ra = np.array([10.0, 20.0, 30.0])
    dec = np.zeros(3)
    mag = np.array([23.0, 23.0, 23.0])
    # Object 0: bright close neighbour at 1.0" (mag 22) + faint background at 2.0" (mag 25.5)
    # Object 1: only faint background at 1.2" (mag 25.0)
    # Object 2: isolated
    nra = np.array([10.0 + 1.0 / 3600.0, 10.0 + 2.0 / 3600.0, 20.0 + 1.2 / 3600.0])
    ndec = np.zeros(3)
    nmag = np.array([22.0, 25.5, 25.0])

    cf = transfer.crowding_features(ra, dec, mag, nra, ndec, nmag, radius_arcsec=5.0, faint_mag_cut=24.0)
    nf = transfer.neighbour_features(ra, dec, mag, nra, ndec, nmag, radius_arcsec=5.0)
    for key in ("blend_flux", "blend_dmag", "blend_dist"):
        np.testing.assert_allclose(cf[key], nf[key], rtol=1e-12, atol=1e-12)

    np.testing.assert_allclose(cf["r_near"], [1.0, 5.0, 5.0], rtol=1e-5)
    np.testing.assert_allclose(cf["f_near"], [10.0 ** 0.4, 0.0, 0.0], rtol=1e-5)
    np.testing.assert_allclose(cf["n_blend_true"], [1.0, 0.0, 0.0])
    assert cf["faint_bg_sb"][1] > cf["faint_bg_sb"][0] > 0.0
    assert cf["faint_bg_sb"][2] == 0.0
    assert cf["blend_prox"][0] > cf["blend_prox"][1]


def test_high_dim_qmc_box_prob_and_expectation_match_mc_and_grads():
    model = _sixband_toy_model(seed=1)
    rng = np.random.default_rng(12)
    n = 8
    inp = {
        k: jnp.asarray(
            rng.normal(float(model.detection.mean[i]), 0.3 * float(model.detection.scale[i]), n),
            dtype=jnp.float64,
        )
        for i, k in enumerate(model.detection.input_names)
    }
    cols5 = ("log_s2n", "log_t_ratio", "log_rchisq_r", "fracflux_r_t", "log_e_score")

    # 8192 Monte Carlo samples for reference
    keys = jax.random.split(jax.random.key(9), 8192)
    k_out = len(model.measurement.output_names)

    def draw_one(k):
        ku, kz = jax.random.split(k)
        return transfer.sample_measurement(
            model.measurement,
            inp,
            jax.random.uniform(ku, (n,), dtype=jnp.float64),
            jax.random.normal(kz, (n, k_out), dtype=jnp.float64),
        )

    draws = jax.vmap(draw_one)(keys)
    bounds5 = {
        "log_s2n": (jnp.asarray(0.8, dtype=jnp.float64), None),
        "log_t_ratio": (jnp.asarray(-0.5, dtype=jnp.float64), None),
        "log_rchisq_r": (None, jnp.asarray(0.3, dtype=jnp.float64)),
        "fracflux_r_t": (None, jnp.asarray(0.9, dtype=jnp.float64)),
        "log_e_score": (None, jnp.asarray(-0.9, dtype=jnp.float64)),
    }
    p_qmc = transfer.measurement_box_prob(model.measurement, inp, bounds5, n_qmc=256)
    keep_mc = (
        (draws["log_s2n"] >= 0.8)
        & (draws["log_t_ratio"] >= -0.5)
        & (draws["log_rchisq_r"] <= 0.3)
        & (draws["fracflux_r_t"] <= 0.9)
        & (draws["log_e_score"] <= -0.9)
    )
    p_mc = jnp.mean(keep_mc, axis=0)
    np.testing.assert_allclose(np.asarray(p_qmc), np.asarray(p_mc), atol=0.035)

    def smooth_w(y):
        return jax.nn.sigmoid(y["log_s2n"] - 1.0) * jax.nn.sigmoid(-y["fracflux_r_t"] + 0.4) * (1.0 + 0.2 * y["log_t_ratio"])

    ew_qmc = transfer.measurement_expectation(model.measurement, inp, smooth_w, outputs=cols5, n_qmc=128)
    ew_mc = jnp.mean(smooth_w({k: draws[k] for k in cols5}), axis=0)
    np.testing.assert_allclose(np.asarray(ew_qmc), np.asarray(ew_mc), atol=0.025)

    # Gradients wrt a bound and input pass check_grads.
    def obj(s2n_lo, r_near):
        b = {**bounds5, "log_s2n": (s2n_lo, None)}
        inp2 = {**inp, "r_near": r_near}
        return jnp.sum(transfer.measurement_expectation(model.measurement, inp2, smooth_w, outputs=cols5, bounds=b, n_qmc=64))

    check_grads(obj, (jnp.asarray(0.8, dtype=jnp.float64), inp["r_near"]), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3)


def test_emulated_log_density_multiband_magnify_and_frostz_passthrough():
    model = _sixband_toy_model(seed=3)
    rng = np.random.default_rng(7)
    n = 10
    bands = ("u", "g", "r", "i", "z", "z2")
    c = {
        **{f"mag_{b}": jnp.asarray(rng.uniform(21.5, 24.0, n), dtype=jnp.float64) for b in bands},
        "hlr": jnp.asarray(rng.uniform(0.25, 0.7, n), dtype=jnp.float64),
        "r_near": jnp.asarray(rng.uniform(0.6, 4.5, n), dtype=jnp.float64),
        "faint_bg_sb": jnp.asarray(rng.uniform(0.0, 0.3, n), dtype=jnp.float64),
        "e_abs": jnp.asarray(rng.uniform(0.05, 0.45, n), dtype=jnp.float64),
        "e_int": jnp.asarray(rng.normal(0.0, 0.2, (n, 2)), dtype=jnp.float64),
        "gamma": jnp.asarray(rng.normal(0.0, 0.02, (n, 2)), dtype=jnp.float64),
        "kappa": jnp.asarray(rng.normal(0.0, 0.02, n), dtype=jnp.float64),
    }

    # Build a small 6-band FrostzGrid + chromatic moments table.
    wave_um = np.geomspace(0.10, 1.18, 120)
    t0 = np.stack([wave_um ** (-1.5), np.ones_like(wave_um), wave_um ** 1.5], axis=0)
    centers = [0.37, 0.48, 0.64, 0.75, 0.89, 0.87]
    filters = [(wave_um, np.exp(-0.5 * ((wave_um - c0) / 0.06) ** 2)) for c0 in centers]
    zg = np.linspace(0.05, 1.8, 36)
    grid = frostz.build_grid(wave_um, t0, filters, zg=zg, n_groups=3, dtype=jnp.float64)
    params = frostz.FrostzParams.zeros(grid.n_templates, grid.n_knots, grid.n_bands, grid.n_groups, dtype=jnp.float64)
    b_ln_zk, v_dcr_zk = frostz.tabulate_chromatic_moments(
        wave_um, t0, zg, filters[2][0], filters[2][1], lam_ref_nm=644.20, dtype=np.float64
    )
    assert np.all(np.isfinite(b_ln_zk)) and np.all(v_dcr_zk > 0.0)

    cond = {
        "transfer": model,
        "e_psf": jnp.array([0.01, -0.01], dtype=jnp.float64),
        "frostz": {
            "grid": grid,
            "params": params,
            "bands": bands,
            "prior": "flat",
            "b_ln_zk": jnp.asarray(b_ln_zk),
            "v_dcr_zk": jnp.asarray(v_dcr_zk),
            "bin_edges": jnp.array([0.1, 0.4, 0.7, 1.0, 1.5], dtype=jnp.float64),
        },
    }
    lat = emulated.draw_latents(jax.random.key(0), cond, n, dtype=jnp.float64)
    c_hat = emulated.observe(c, cond, lat)
    for col in ("z_phot", "z_sigma", "odds", "b_ln", "v_dcr", "bin_prob"):
        assert col in c_hat and bool(jnp.all(jnp.isfinite(c_hat[col])))
    assert c_hat["bin_prob"].shape == (n, 4)

    # Check gradients through frostz pass-through wrt mag_r and kappa.
    def frostz_loss(mag_r, kappa):
        out = emulated.observe({**c, "mag_r": mag_r, "kappa": kappa}, cond, lat)
        return jnp.sum(out["z_mean"] + out["b_ln"] + out["bin_prob"][:, 1])

    check_grads(frostz_loss, (c["mag_r"], c["kappa"]), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3)

    # Check log_density is finite and AD-safe even with NaNs in undetected rows.
    c_hat_s = emulated.observe_sampled(c, cond, lat)
    det_mask = c_hat_s["weight"] > 0.5
    c_hat_nan = dict(c_hat_s)
    c_hat_nan["dmag_r"] = jnp.where(det_mask, c_hat_s["dmag_r"], jnp.nan)
    c_hat_nan["e"] = jnp.where(det_mask[:, None], c_hat_s["e"], jnp.nan)
    lp = emulated.log_density(c, c_hat_nan, cond)
    assert lp.shape == (n,) and bool(jnp.all(jnp.isfinite(lp)))
    g_mag = jax.grad(lambda m: jnp.sum(emulated.log_density({**c, "mag_r": m}, c_hat_nan, cond)))(c["mag_r"])
    assert bool(jnp.all(jnp.isfinite(g_mag)))


def test_selected_sample_high_dim_and_dynamic_tomographic_shear_response():
    model = _sixband_toy_model(seed=5)
    rng = np.random.default_rng(21)
    n = 32
    z_true = rng.uniform(0.15, 1.35, n)
    pop = {
        **{
            k: jnp.asarray(
                rng.normal(float(model.detection.mean[i]), 0.35 * float(model.detection.scale[i]), n),
                dtype=jnp.float64,
            )
            for i, k in enumerate(model.detection.input_names)
        },
        "z": jnp.asarray(z_true, dtype=jnp.float64),
        "pop_weight": jnp.ones(n, dtype=jnp.float64),
    }
    outputs = ("log_s2n", "log_t_ratio", "log_rchisq_r", "fracflux_r_t", "log_e_score", "dz_phot")
    bin_edges = jnp.array([0.1, 0.5, 0.9, 1.5], dtype=jnp.float64)

    def weight_fn(y, phi, inp):
        return jax.nn.sigmoid(phi[0] * (y["log_s2n"] - 0.9) - phi[1] * y["fracflux_r_t"] - phi[2] * y["log_rchisq_r"])

    def bin_prob_fn(y, inp):
        # Smooth chunk-safe tomographic assignment (shear shifts dz_phot via ShearCoupling!).
        z_p = (0.15 + 0.12 * (inp["mag_r"] - 20.0))[:, None, None] + y["dz_phot"]
        lo = bin_edges[:-1][None, None, None, :]
        hi = bin_edges[1:][None, None, None, :]
        return jax.nn.sigmoid((z_p[..., None] - lo) / 0.08) - jax.nn.sigmoid((z_p[..., None] - hi) / 0.08)

    cond = {
        "z_edges": jnp.linspace(0.0, 1.8, 19, dtype=jnp.float64),
        "outputs": outputs,
        "weight_fn": weight_fn,
        "bin_prob_fn": bin_prob_fn,
        "n_bins": 3,
        "n_qmc": 32,
        "summary_fn": lambda y, inp: {"fracflux": y["fracflux_r_t"]},
    }
    phi0 = jnp.array([1.2, 0.8, 0.5], dtype=jnp.float64)
    res = selection.selected_sample(phi0, model, pop, cond)
    assert res["R_sel"].shape == (3,)
    assert res["nz"].shape == (3, 18)
    assert res["alpha_psf"].shape == (3,) and res["alpha_psf_rms"].shape == (3,)
    # Nonzero shear-through-flux tomographic selection response from dz_phot ShearCoupling!
    assert bool(jnp.all(jnp.isfinite(res["R_sel"]))) and float(jnp.max(jnp.abs(res["R_sel"]))) > 1e-4

    # Differentiate jointly wrt selection weights AND a broadcasted conditioning knob (e.g. counter_psf_strength / r_near)
    pop_no_r = {k: v for k, v in pop.items() if k != "r_near"}

    def obj(phi, r_knob):
        s = selection.selected_sample(phi, model, pop_no_r, {**cond, "r_near": r_knob})
        return jnp.sum(s["R_total"] + s["n_eff"] + s["alpha_psf"] ** 2 + s["moments"]["fracflux"])

    check_grads(obj, (phi0, jnp.asarray(2.0, dtype=jnp.float64)), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3)


def test_regime_shear_closure_recovers_exact_m_and_pulls():
    rng = np.random.default_rng(42)
    n = 2000
    step = 0.02
    r_near = np.where(np.arange(n) < 400, 0.8, 3.5)
    rm = np.full(n, 0.80, dtype=np.float64)
    # Close blends have m = -0.40 (R_true = 0.48), isolated have m = -0.02 (R_true = 0.784).
    r_true = np.where(r_near < 1.5, 0.48, 0.784)
    e_int = rng.normal(0.0, 0.20, (n, 2))
    noise = rng.normal(0.0, 0.01, (n, 2))
    arms_o, arms_e = {}, {}
    for arm, gvec in (("1p", [step, 0.0]), ("1m", [-step, 0.0]), ("2p", [0.0, step]), ("2m", [0.0, -step])):
        g = np.asarray(gvec)[None, :]
        arms_o[arm] = {"e": e_int + r_true[:, None] * g + noise, "weight": np.ones(n)}
        arms_e[arm] = {"e": e_int + (r_true[:, None] + 0.001) * g + noise, "weight": np.ones(n)}

    rep = closure.regime_shear_closure(
        arms_o,
        arms_e,
        shear_step=step,
        regimes={"all": np.ones(n, dtype=bool), "close_blend": r_near < 1.5, "isolated": r_near >= 1.5},
        metacal_r_oracle=rm,
        metacal_r_emulated=rm,
    )
    assert abs(rep["close_blend"]["oracle_m"] - (-0.40)) < 0.01
    assert abs(rep["isolated"]["oracle_m"] - (-0.02)) < 0.01
    assert abs(rep["close_blend"]["diff_m"] - 0.001 / 0.80) < 1e-4


def test_platt_recalibration_stays_bounded_on_sharp_detection():
    # Sharp transition where undamped float32 Newton diverges to 1e10
    rng = np.random.default_rng(11)
    n = 4000
    x = rng.uniform(-4.0, 4.0, n).astype(np.float32)
    p = 1.0 / (1.0 + np.exp(-6.0 * x))
    y = rng.random(n) < p
    det = transfer.fit_detection(
        {"x": jnp.asarray(x)},
        jnp.asarray(y),
        key=jax.random.key(5),
        hidden=(32, 32),
        steps=600,
        batch_size=512,
    )
    a, b = float(det.calibration[0]), float(det.calibration[1])
    assert 0.05 <= a <= 10.0 and -10.0 <= b <= 10.0
    p_hat = np.asarray(transfer.detection_probability(det, {"x": jnp.asarray(x)}))
    assert float(np.mean(np.abs(p_hat - p))) < 0.04


def test_float32_genz_qmc_tail_bounds_and_log_density_ellipticity_slope():
    # Extreme 8-sigma tail bounds in float32 must stay finite without 0 * inf -> NaN
    mu = jnp.zeros((1, 2, 4), dtype=jnp.float32)
    chol = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, None], (1, 2, 4, 4))
    bounds = {f"y{i}": (jnp.array([8.0], dtype=jnp.float32), None) for i in range(4)}
    y_dict, comp_w = transfer._genz_qmc_samples(
        mu, chol, ("y0", "y1", "y2", "y3"), bounds=bounds, n_qmc=16, dtype=jnp.float32
    )
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in y_dict.values())
    assert bool(jnp.all(jnp.isfinite(comp_w)))

    # Undetected rows in emulated.log_density must marginalize e (e=None), ignoring ellipticity_slope shift at e=0
    model = _sixband_toy_model(seed=13)
    det_sloped = transfer.Detection(
        params=model.detection.params,
        mean=model.detection.mean,
        scale=model.detection.scale,
        calibration=model.detection.calibration,
        input_names=model.detection.input_names,
        ellipticity_slope=jnp.array([-2.0, 0.15, 0.30], dtype=jnp.float64),
    )
    model_s = transfer.TransferModel(
        detection=det_sloped, measurement=model.measurement, shapes=model.shapes, response=model.response
    )
    n = 8
    c = {
        **{k: jnp.full(n, float(model.detection.mean[i]), dtype=jnp.float64) for i, k in enumerate(model.detection.input_names)},
        "e_int": jnp.zeros((n, 2), dtype=jnp.float64),
        "gamma": jnp.zeros((n, 2), dtype=jnp.float64),
        "kappa": jnp.zeros(n, dtype=jnp.float64),
    }
    cond = {"transfer": model_s, "e_psf": jnp.zeros((n, 2), dtype=jnp.float64)}
    lat = emulated.draw_latents(jax.random.key(0), cond, n, dtype=jnp.float64)
    c_hat = emulated.observe_sampled(c, cond, lat)
    c_hat_miss = {**c_hat, "weight": jnp.zeros(n, dtype=jnp.float64), "e": jnp.full((n, 2), jnp.nan, dtype=jnp.float64)}
    lp_miss = emulated.log_density(c, c_hat_miss, cond)
    inp = {k: c[k] for k in model_s.detection.input_names}
    p_marg = transfer.detection_probability(det_sloped, inp, e=None)
    np.testing.assert_allclose(np.asarray(lp_miss), np.asarray(jnp.log1p(-p_marg)), rtol=1e-5, atol=1e-5)
