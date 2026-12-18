"""Unit tests for `narcissus.observe.unions_selection` (jaxtyping + beartype)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from narcissus.observe import transfer, unions_selection as usel

jax.config.update("jax_enable_x64", True)


def _toy_unions_model(seed: int = 0) -> transfer.TransferModel:
    """Small deterministic UNIONS r-band TransferModel with (mag_r, log_s2n, log_T_ratio) MDN."""
    k = jax.random.split(jax.random.key(seed), 6)
    in_names = ("mag_r", "hlr", "e_abs", "psf_fwhm", "depth")
    out_names = ("mag_r", "log_s2n", "log_T_ratio")
    d, k_out, n_comp = len(in_names), len(out_names), 2
    n_head = n_comp * (1 + k_out + k_out * (k_out + 1) // 2)

    mean_in = jnp.array([23.0, 0.35, 0.25, 0.70, 24.8], dtype=jnp.float64)
    scale_in = jnp.array([1.2, 0.20, 0.15, 0.10, 0.30], dtype=jnp.float64)

    det = transfer.Detection(
        params=transfer._init_mlp(k[0], (d, 16, 1)),
        mean=mean_in,
        scale=scale_in,
        calibration=jnp.array([1.1, 0.4], dtype=jnp.float64),
        input_names=in_names,
    )
    meas = transfer.Measurement(
        params=transfer._init_mlp(k[1], (d, 16, n_head)),
        mean=mean_in,
        scale=scale_in,
        out_mean=jnp.array([23.0, 1.35, 0.05], dtype=jnp.float64),
        out_scale=jnp.array([1.1, 0.35, 0.25], dtype=jnp.float64),
        out_min=jnp.array([17.0, 0.3, -1.0], dtype=jnp.float64),
        out_max=jnp.array([28.0, 3.5, 1.5], dtype=jnp.float64),
        n_components=n_comp,
        input_names=in_names,
        output_names=out_names,
    )
    shapes = transfer.Shapes(
        params=transfer._init_mlp(k[2], (d, 16, 3)),
        mean=mean_in,
        scale=scale_in,
        additive=jnp.array([0.0, 0.0], dtype=jnp.float64),
        input_names=in_names,
    )
    resp_params = transfer._init_mlp(k[3], (d, 16, 1))
    w_last, b_last = resp_params[-1]
    resp = transfer.ShearResponse(
        params=[*resp_params[:-1], (w_last * 0.1, b_last + 0.82)],
        mean=mean_in,
        scale=scale_in,
        selection=jnp.asarray(0.0, dtype=jnp.float64),
        input_names=in_names,
    )
    return transfer.TransferModel(detection=det, measurement=meas, shapes=shapes, response=resp)


def _toy_unions_population(n: int = 48, seed: int = 13) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    bin_id = rng.integers(0, 4, size=n)
    z_centers = np.array(usel.UNIONS_FIDUCIAL_ZMEAN)
    z = np.clip(z_centers[bin_id] + rng.normal(0.0, 0.12, size=n), 0.05, 1.8)
    bin_prob = np.eye(4, dtype=np.float64)[bin_id]
    mag_r = np.clip(21.4 + 0.7 * bin_id + rng.normal(0.0, 0.65, size=n), 19.5, 24.8)
    hlr = np.clip(0.55 - 0.08 * bin_id + rng.normal(0.0, 0.12, size=n), 0.12, 1.2)
    e_int = rng.normal(0.0, 0.22, size=(n, 2))
    e_abs = np.sqrt(np.sum(e_int**2, axis=-1) + 1e-12)
    return {
        "mag_r": jnp.asarray(mag_r, dtype=jnp.float64),
        "hlr": jnp.asarray(hlr, dtype=jnp.float64),
        "e_abs": jnp.asarray(e_abs, dtype=jnp.float64),
        "e_int": jnp.asarray(e_int, dtype=jnp.float64),
        "psf_fwhm": jnp.asarray(rng.uniform(0.60, 0.85, size=n), dtype=jnp.float64),
        "depth": jnp.asarray(rng.uniform(24.5, 25.1, size=n), dtype=jnp.float64),
        "z": jnp.asarray(z, dtype=jnp.float64),
        "bin_prob": jnp.asarray(bin_prob, dtype=jnp.float64),
        "pop_weight": jnp.ones(n, dtype=jnp.float64),
    }


def test_unions_priors_and_fisher_monotonicity():
    """`gs_0.4_smooth` has tighter calibration priors than `mcal_0.707`, and Fisher FoM scales monotonically."""
    p_gs = usel.unions_prior_for_estimator("gs_0.4_smooth")
    p_mc = usel.unions_prior_for_estimator("mcal_0.707")
    assert p_gs.c_snr < p_mc.c_snr
    assert p_gs.c_psf < p_mc.c_psf
    with pytest.raises(ValueError, match="Unknown UNIONS estimator"):
        usel.unions_prior_for_estimator("bad_estimator")

    z_mid = jnp.linspace(0.05, 1.95, 20, dtype=jnp.float64)
    nz = jnp.stack(
        [
            jnp.exp(-0.5 * ((z_mid - zm) / 0.15) ** 2)
            for zm in usel.UNIONS_FIDUCIAL_ZMEAN
        ],
        axis=0,
    )
    nz = nz / jnp.sum(nz * (z_mid[1] - z_mid[0]), axis=-1, keepdims=True)
    spec = usel.default_unions_fisher_spec(n_ell=6)

    f1 = usel.unions_fisher_metrics(
        z_mid,
        nz,
        jnp.array(usel.UNIONS_FIDUCIAL_NEFF, dtype=jnp.float64),
        jnp.full(4, 0.28, dtype=jnp.float64),
        jnp.full(4, 0.80, dtype=jnp.float64),
        jnp.full(4, 0.015, dtype=jnp.float64),
        jnp.full(4, 0.010, dtype=jnp.float64),
        spec=spec,
    )
    f2 = usel.unions_fisher_metrics(
        z_mid,
        nz,
        1.5 * jnp.array(usel.UNIONS_FIDUCIAL_NEFF, dtype=jnp.float64),
        jnp.full(4, 0.28, dtype=jnp.float64),
        jnp.full(4, 0.80, dtype=jnp.float64),
        jnp.full(4, 0.015, dtype=jnp.float64),
        jnp.full(4, 0.005, dtype=jnp.float64),
        spec=spec,
    )
    assert float(f2["sigma_s8"]) < float(f1["sigma_s8"])
    assert float(f2["fom_s8_om"]) > float(f1["fom_s8_om"])
    assert f1["fisher"].shape == (15, 15)


def test_unions_selection_objective_gradients_cuts_and_weights():
    """Exact `jax.grad` of UNIONS `sigma(S_8)` matches finite differences for cuts and 9-param weights."""
    model = _toy_unions_model(seed=4)
    pop = _toy_unions_population(n=32, seed=9)
    prior = usel.unions_prior_for_estimator("gs_0.4_smooth")
    spec = usel.default_unions_fisher_spec(n_ell=4)
    cond_base = {
        "z_edges": jnp.linspace(0.0, 2.0, 17, dtype=jnp.float64),
        "density_scale": jnp.asarray(5.0, dtype=jnp.float64),
        "e_psf": jnp.array([0.015, -0.010], dtype=jnp.float64),
        "chunk_size": 32,
    }

    loss_cuts, eval_cuts = usel.build_selection_objective(
        model, pop, cond_base, prior, mode="cuts", fisher_spec=spec, n_quad=3
    )
    phi_c = jnp.array([23.6, 14.0, 0.65], dtype=jnp.float64)
    ev_c = eval_cuts(phi_c)
    assert np.isfinite(float(ev_c["sigma_s8"])) and float(ev_c["sigma_s8"]) > 0.0
    assert float(ev_c["fom_s8_om"]) > 0.0
    check_grads(loss_cuts, (phi_c,), order=1, modes=("rev",), eps=1e-4, rtol=1e-3)

    loss_w, eval_w = usel.build_selection_objective(
        model, pop, cond_base, prior, mode="weights", fisher_spec=spec, n_quad=3
    )
    phi_w = jnp.array([-0.2, 0.4, 0.2, -0.05, -0.1, -0.05, 0.02, 0.01, -0.02], dtype=jnp.float64)
    ev_w = eval_w(phi_w)
    assert np.isfinite(float(ev_w["sigma_s8"])) and float(ev_w["sigma_s8"]) > 0.0
    check_grads(loss_w, (phi_w,), order=1, modes=("rev",), eps=1e-4, rtol=1e-3)


def test_optimisers_and_balrog_oracle_evaluator():
    """Global-cut / weight optimisers improve sigma(S8) and Balrog oracle evaluator returns jackknife errors."""
    model = _toy_unions_model(seed=11)
    pop = _toy_unions_population(n=36, seed=12)
    prior = usel.unions_prior_for_estimator("mcal_0.707")
    spec = usel.default_unions_fisher_spec(n_ell=4)
    cond_base = {
        "z_edges": jnp.linspace(0.0, 2.0, 17, dtype=jnp.float64),
        "density_scale": jnp.asarray(5.0, dtype=jnp.float64),
        "e_psf": jnp.array([0.01, -0.01], dtype=jnp.float64),
        "chunk_size": 36,
    }

    res_c = usel.optimise_global_cuts(
        model, pop, cond_base, prior, [23.5, 16.0, 0.80], fisher_spec=spec, maxiter=5, n_quad=3
    )
    assert res_c["summary"]["sigma_s8"] <= res_c["history"][0]["sigma_s8"] + 1e-8

    res_w = usel.optimise_smooth_weights(
        model, pop, cond_base, prior, fisher_spec=spec, maxiter=5, n_quad=3
    )
    assert res_w["summary"]["sigma_s8"] <= res_w["history"][0]["sigma_s8"] + 1e-8

    # Synthetic 4-tile Balrog oracle check
    rng = np.random.default_rng(77)
    n = 400
    bin_id = np.repeat(np.arange(4), n // 4)
    tile_id = np.tile(np.arange(4), n // 4)
    z = np.clip(np.array(usel.UNIONS_FIDUCIAL_ZMEAN)[bin_id] + rng.normal(0.0, 0.10, size=n), 0.05, 1.8)
    mag_r = np.clip(22.0 + 0.5 * bin_id + rng.normal(0.0, 0.5, size=n), 19.5, 24.7)
    s2n = np.clip(40.0 * 10.0 ** (-0.3 * (mag_r - 22.0)) * rng.lognormal(0.0, 0.15, size=n), 6.0, 300.0)
    t_ratio = np.clip(1.2 * rng.lognormal(0.0, 0.25, size=n), 0.25, 4.0)
    e1 = rng.normal(0.0, 0.25, size=n)
    e2 = rng.normal(0.0, 0.25, size=n)
    det = s2n > 8.0

    oracle = {
        "bin_id": bin_id,
        "tile_id": tile_id,
        "z": z,
        "pop_weight": np.ones(n),
        "det_ns": det,
        "mag_r_ns": mag_r,
        "s2n_ns": s2n,
        "t_ratio_ns": t_ratio,
        "e1_ns": e1,
        "e2_ns": e2,
        "r_gamma_ns": np.full(n, 0.80),
        "det_1p": det,
        "mag_r_1p": mag_r,
        "s2n_1p": s2n * (1.0 + 0.04 * e1),
        "t_ratio_1p": t_ratio * (1.0 + 0.04 * e1),
        "det_1m": det,
        "mag_r_1m": mag_r,
        "s2n_1m": s2n * (1.0 - 0.04 * e1),
        "t_ratio_1m": t_ratio * (1.0 - 0.04 * e1),
        "det_2p": det,
        "mag_r_2p": mag_r,
        "s2n_2p": s2n * (1.0 + 0.04 * e2),
        "t_ratio_2p": t_ratio * (1.0 + 0.04 * e2),
        "det_2m": det,
        "mag_r_2m": mag_r,
        "s2n_2m": s2n * (1.0 - 0.04 * e2),
        "t_ratio_2m": t_ratio * (1.0 - 0.04 * e2),
        "det_kp": det,
        "mag_r_kp": mag_r - 0.043,
        "s2n_kp": s2n * 1.04,
        "t_ratio_kp": t_ratio * 1.04,
        "det_km": det,
        "mag_r_km": mag_r + 0.043,
        "s2n_km": s2n * 0.96,
        "t_ratio_km": t_ratio * 0.96,
    }

    def cut_w(d, m, s, t):
        return ((d > 0.5) & (m <= 24.2) & (s >= 12.0) & (t >= 0.707)).astype(np.float64)

    out = usel.evaluate_balrog_oracle(
        oracle,
        cut_w,
        prior,
        z_edges=np.linspace(0.0, 2.0, 17),
        density_scale=5.0,
        fisher_spec=spec,
    )
    assert out["n_tiles"] == 4
    assert np.all(out["full"]["n_eff"] > 0.0)
    assert np.all(np.isfinite(out["full"]["R_sel"]))
    assert np.all(np.isfinite(out["full"]["magnification_slope"]))
    assert np.isfinite(out["jk_err"]["sigma_s8"]) and out["jk_err"]["sigma_s8"] > 0.0


def test_area_preserving_lensing_and_empirical_susceptibility():
    """Area-preserving lensing keeps `hlr` shear-invariant; empirical susceptibility calibrates `R_sel`."""
    inp = {
        "mag_r": jnp.array([22.0, 23.5], dtype=jnp.float64),
        "hlr": jnp.array([0.30, 0.50], dtype=jnp.float64),
        "e_abs": jnp.array([0.20, 0.40], dtype=jnp.float64),
    }
    out_shr = usel.area_preserving_lensing(
        inp,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.02, dtype=jnp.float64),
        inp["e_abs"],
    )
    np.testing.assert_allclose(out_shr["hlr"], inp["hlr"], rtol=1e-12)
    np.testing.assert_allclose(out_shr["mag_r"], inp["mag_r"], rtol=1e-12)
    np.testing.assert_allclose(out_shr["e_abs"], inp["e_abs"] + 0.02 * (1.0 - inp["e_abs"] ** 2), rtol=1e-12)

    out_kap = usel.area_preserving_lensing(
        inp,
        jnp.asarray(0.01, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        inp["e_abs"],
    )
    np.testing.assert_allclose(out_kap["hlr"], inp["hlr"] / 0.99, rtol=1e-12)

    # Fit empirical susceptibility on synthetic paired sheared arms
    model = _toy_unions_model(seed=21)
    rng = np.random.default_rng(101)
    n = 256
    mag_t = rng.uniform(20.5, 24.2, size=n)
    hlr_t = rng.uniform(0.18, 0.85, size=n)
    psf = rng.uniform(0.60, 0.85, size=n)
    depth = rng.uniform(24.5, 25.1, size=n)
    e1_t = rng.normal(0.0, 0.22, size=n)
    e2_t = rng.normal(0.0, 0.22, size=n)
    e_abs = np.sqrt(e1_t**2 + e2_t**2 + 1e-12)
    g_step = 0.02

    # Inject known shear susceptibility in log10(T_ratio): d log10(T)/dg1 = 0.30 * 4 e1 / (1 + e^2)
    s2n_ns = 30.0 * 10.0 ** (-0.3 * (mag_t - 22.0))
    tr_ns = 1.2 * (hlr_t / 0.35) ** 1.5
    geom1 = 4.0 * e1_t / (1.0 + e_abs**2)
    geom2 = 4.0 * e2_t / (1.0 + e_abs**2)
    train_cat = {
        "mag_r_true": mag_t,
        "hlr_true": hlr_t,
        "e_abs_true": e_abs,
        "e1_true": e1_t,
        "e2_true": e2_t,
        "psf_fwhm": psf,
        "depth": depth,
        "pop_weight": np.ones(n),
        "det_ns": np.ones(n, dtype=bool),
        "mag_r_ns": mag_t,
        "s2n_ns": s2n_ns,
        "t_ratio_ns": tr_ns,
        "e1_ns": 0.8 * e1_t,
        "e2_ns": 0.8 * e2_t,
        "det_1p": np.ones(n, dtype=bool),
        "mag_r_1p": mag_t + g_step * 0.05 * geom1,
        "s2n_1p": s2n_ns * 10.0 ** (-g_step * 0.08 * geom1),
        "t_ratio_1p": tr_ns * 10.0 ** (g_step * 0.30 * geom1),
        "det_1m": np.ones(n, dtype=bool),
        "mag_r_1m": mag_t - g_step * 0.05 * geom1,
        "s2n_1m": s2n_ns * 10.0 ** (g_step * 0.08 * geom1),
        "t_ratio_1m": tr_ns * 10.0 ** (-g_step * 0.30 * geom1),
        "det_2p": np.ones(n, dtype=bool),
        "mag_r_2p": mag_t + g_step * 0.05 * geom2,
        "s2n_2p": s2n_ns * 10.0 ** (-g_step * 0.08 * geom2),
        "t_ratio_2p": tr_ns * 10.0 ** (g_step * 0.30 * geom2),
        "det_2m": np.ones(n, dtype=bool),
        "mag_r_2m": mag_t - g_step * 0.05 * geom2,
        "s2n_2m": s2n_ns * 10.0 ** (g_step * 0.08 * geom2),
        "t_ratio_2m": tr_ns * 10.0 ** (-g_step * 0.30 * geom2),
    }

    susc = usel.fit_empirical_shear_susceptibility(
        train_cat, model, estimator="gs_0.4_smooth", g_step=g_step
    )
    assert susc.coeffs.shape == (3, 3)
    assert susc.n_objects > 0
    assert np.all(np.isfinite(susc.coeffs))
    assert susc.mean_emp_cov[2] > 0.0  # positive T/T_PSF shear susceptibility
    assert susc.mean_emp_cov[1] < 0.0  # negative S/N shear susceptibility

    # Verify calibrated objective exact jax.grad parity (< 1e-4) for weights and joint cuts+weights
    pop = _toy_unions_population(n=32, seed=29)
    prior = usel.unions_prior_for_estimator("gs_0.4_smooth")
    spec = usel.default_unions_fisher_spec(n_ell=4)
    cond_base = {
        "z_edges": jnp.linspace(0.0, 2.0, 17, dtype=jnp.float64),
        "density_scale": jnp.asarray(5.0, dtype=jnp.float64),
        "e_psf": jnp.array([0.012, -0.008], dtype=jnp.float64),
        "chunk_size": 32,
    }

    loss_w, eval_w = usel.build_selection_objective(
        model, pop, cond_base, prior, mode="weights", fisher_spec=spec, n_quad=3, susceptibility=susc
    )
    phi_w = jnp.array([-0.15, 0.35, 0.25, -0.04, -0.08, -0.05, 0.02, 0.01, -0.01], dtype=jnp.float64)
    ev_w = eval_w(phi_w)
    assert np.isfinite(float(ev_w["sigma_s8"])) and np.all(np.isfinite(ev_w["R_sel"]))
    g_jax_w = np.asarray(jax.grad(loss_w)(phi_w))
    g_fd_w = np.zeros_like(g_jax_w)
    eps = 1e-5
    for i in range(len(phi_w)):
        dp = np.zeros(len(phi_w), dtype=np.float64)
        dp[i] = eps
        g_fd_w[i] = float(loss_w(phi_w + dp) - loss_w(phi_w - dp)) / (2.0 * eps)
    rel_err_w = np.linalg.norm(g_jax_w - g_fd_w) / max(np.linalg.norm(g_fd_w), 1e-12)
    assert rel_err_w < 1e-4

    loss_j, eval_j = usel.build_selection_objective(
        model, pop, cond_base, prior, mode="joint", fisher_spec=spec, n_quad=3, susceptibility=susc
    )
    phi_j = jnp.concatenate([jnp.array([23.6, 13.5, 0.60], dtype=jnp.float64), phi_w])
    ev_j = eval_j(phi_j)
    assert np.isfinite(float(ev_j["sigma_s8"])) and np.all(np.isfinite(ev_j["R_sel"]))
    g_jax_j = np.asarray(jax.grad(loss_j)(phi_j))
    g_fd_j = np.zeros_like(g_jax_j)
    for i in range(len(phi_j)):
        dp = np.zeros(len(phi_j), dtype=np.float64)
        dp[i] = eps
        g_fd_j[i] = float(loss_j(phi_j + dp) - loss_j(phi_j - dp)) / (2.0 * eps)
    rel_err_j = np.linalg.norm(g_jax_j - g_fd_j) / max(np.linalg.norm(g_fd_j), 1e-12)
    assert rel_err_j < 1e-4

    # Verify joint optimiser reduces sigma_s8
    res_j = usel.optimise_joint_cuts_and_weights(
        model, pop, cond_base, prior, cuts_init=[23.6, 14.0, 0.65], fisher_spec=spec, maxiter=4, n_quad=3, susceptibility=susc
    )
    assert len(res_j["cuts_opt"]) == 3 and len(res_j["weights_opt"]) == 9
    assert res_j["summary"]["sigma_s8"] <= res_j["history"][0]["sigma_s8"] + 1e-8
