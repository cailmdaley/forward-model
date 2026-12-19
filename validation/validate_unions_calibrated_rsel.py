#!/usr/bin/env python3
"""River 1 Wave 16: Empirical sheared-arm R_sel calibration & disjoint 10-tile
Balrog oracle closure for differentiable UNIONS MegaCam `genshear` vs `metacal`
selection & weight optimisation.

Stages:
  1. Diagnose `_default_lensing`'s ~3x R_sel overestimate on the 10 training tiles
     (decomposing `hlr` vs `e_abs` JVP double-counting, PSF-convolution dilution
     as a function of resolution R, and noise-shear coupling).
  2. Fit response-aware `EmpiricalShearSusceptibility` on the 10 training tiles
     for both decoupled `gs_0.4_smooth` and `mcal_0.707`.
  3. Verify exact `jax.grad` vs central finite-difference parity (< 1e-4) for
     calibrated 9-param smooth weights and 12-param joint cuts+weights.
  4. Validate R_sel closure on the strictly disjoint 10-tile Balrog oracle across
     a steepness ladder of T/T_PSF and S/N smooth weight profiles (comparing
     uncalibrated Wave 15 `_default_lensing`, `area_preserving_lensing`, and
     empirically calibrated `prepare_calibrated_sample_cache`).
  5. Re-run calibrated L-BFGS-B optimisation (global cuts, 9-param smooth weights,
     and 12-param joint cuts+weights) and evaluate full emulator-vs-oracle closure
     (with 10-tile sky jackknife errors and paired delta-sigma(S8) / delta-FoM).
  6. Generate 2 publication-grade PNG figures (`r1_w16_*.png`) in
     `/project/6001537/cmurray/holiday_watershed/figures/`.

HARD BLINDING WALL: Strictly synthetic/injected Balrog + Euclid DR1 morphology +
`narcissus` Fisher forecasts. ZERO real UNIONS galaxy shear, ZERO unblinded
cosmology, ZERO Euclid Q1!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.observe import selection, transfer, unions_selection as usel

DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
CATALOG_PATH = DATA_DIR / "r1_w15_unions_balrog_catalog.npz"
W15_JSON = DATA_DIR / "r1_w15_unions_selection_optimisation.json"
OUT_JSON = DATA_DIR / "r1_w16_calibrated_rsel_selection_opt.json"

Z_EDGES = np.linspace(0.0, 2.4, 49)
N_BINS = 4
ESTIMATORS = ("gs_0.4_smooth", "mcal_0.707")
PREFIX = {"gs_0.4_smooth": "gs", "mcal_0.707": "mc"}
G_STEP_ORACLE = {"gs_0.4_smooth": 0.02, "mcal_0.707": 0.01}


def log(*args: object) -> None:
    print(f"[r1w16-cal {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _build_inputs(cat: np.lib.npyio.NpzFile, split: str) -> dict[str, np.ndarray]:
    p = f"{split}_"
    return {
        "mag_r": np.asarray(cat[f"{p}mag_r_true"], dtype=np.float64),
        "hlr": np.asarray(cat[f"{p}hlr_true"], dtype=np.float64),
        "e_abs": np.asarray(cat[f"{p}e_abs_true"], dtype=np.float64),
        "psf_fwhm": np.asarray(cat[f"{p}psf_fwhm"], dtype=np.float64),
        "depth": np.asarray(cat[f"{p}depth"], dtype=np.float64),
    }


def _build_population(cat: np.lib.npyio.NpzFile, split: str) -> dict[str, jax.Array]:
    p = f"{split}_"
    inp = _build_inputs(cat, split)
    bin_id = np.asarray(cat[f"{p}bin_id"], dtype=np.int64)
    bin_prob = np.eye(N_BINS, dtype=np.float64)[bin_id]
    e_int = np.stack(
        [np.asarray(cat[f"{p}e1_true"], dtype=np.float64), np.asarray(cat[f"{p}e2_true"], dtype=np.float64)],
        axis=-1,
    )
    e_psf = np.stack(
        [np.asarray(cat[f"{p}e1_psf"], dtype=np.float64), np.asarray(cat[f"{p}e2_psf"], dtype=np.float64)],
        axis=-1,
    )
    return {
        **{k: jnp.asarray(v, dtype=jnp.float64) for k, v in inp.items()},
        "e_int": jnp.asarray(e_int, dtype=jnp.float64),
        "e_psf": jnp.asarray(e_psf, dtype=jnp.float64),
        "z": jnp.asarray(cat[f"{p}z"], dtype=jnp.float64),
        "bin_prob": jnp.asarray(bin_prob, dtype=jnp.float64),
        "pop_weight": jnp.asarray(cat[f"{p}pop_weight"], dtype=jnp.float64),
    }


def _train_catalog_dict(cat: np.lib.npyio.NpzFile, estimator: str) -> dict[str, np.ndarray]:
    ep = PREFIX[estimator]
    d: dict[str, np.ndarray] = {
        "mag_r_true": np.asarray(cat["tr_mag_r_true"], dtype=np.float64),
        "hlr_true": np.asarray(cat["tr_hlr_true"], dtype=np.float64),
        "e_abs_true": np.asarray(cat["tr_e_abs_true"], dtype=np.float64),
        "e1_true": np.asarray(cat["tr_e1_true"], dtype=np.float64),
        "e2_true": np.asarray(cat["tr_e2_true"], dtype=np.float64),
        "psf_fwhm": np.asarray(cat["tr_psf_fwhm"], dtype=np.float64),
        "depth": np.asarray(cat["tr_depth"], dtype=np.float64),
        "pop_weight": np.asarray(cat["tr_pop_weight"], dtype=np.float64),
        "bin_id": np.asarray(cat["tr_bin_id"], dtype=np.int64),
    }
    arms = ("ns", "1p", "1m", "2p", "2m") if f"tr_{ep}_det_2p" in cat else ("ns", "1p", "1m")
    for arm in arms:
        d[f"det_{arm}"] = np.asarray(cat[f"tr_{ep}_det_{arm}"], dtype=bool)
        d[f"mag_r_{arm}"] = np.asarray(cat[f"tr_{ep}_mag_r_{arm}"], dtype=np.float64)
        d[f"s2n_{arm}"] = np.asarray(cat[f"tr_{ep}_s2n_{arm}"], dtype=np.float64)
        d[f"t_ratio_{arm}"] = np.asarray(cat[f"tr_{ep}_t_ratio_{arm}"], dtype=np.float64)
        d[f"e1_{arm}"] = np.asarray(cat[f"tr_{ep}_e1_{arm}"], dtype=np.float64)
        d[f"e2_{arm}"] = np.asarray(cat[f"tr_{ep}_e2_{arm}"], dtype=np.float64)
    return d


def _oracle_dict(cat: np.lib.npyio.NpzFile, estimator: str) -> dict[str, np.ndarray]:
    ep = PREFIX[estimator]
    d: dict[str, np.ndarray] = {
        "tile_id": np.asarray(cat["or_tile_id"], dtype=np.int64),
        "bin_id": np.asarray(cat["or_bin_id"], dtype=np.int64),
        "pop_weight": np.asarray(cat["or_pop_weight"], dtype=np.float64),
        "z": np.asarray(cat["or_z"], dtype=np.float64),
        "r_gamma_ns": np.asarray(cat[f"or_{ep}_r_gamma_ns"], dtype=np.float64),
    }
    for arm in ("ns", "1p", "1m", "2p", "2m"):
        d[f"det_{arm}"] = np.asarray(cat[f"or_{ep}_det_{arm}"], dtype=bool)
        d[f"mag_r_{arm}"] = np.asarray(cat[f"or_{ep}_mag_r_{arm}"], dtype=np.float64)
        d[f"s2n_{arm}"] = np.asarray(cat[f"or_{ep}_s2n_{arm}"], dtype=np.float64)
        d[f"t_ratio_{arm}"] = np.asarray(cat[f"or_{ep}_t_ratio_{arm}"], dtype=np.float64)
        d[f"e1_{arm}"] = np.asarray(cat[f"or_{ep}_e1_{arm}"], dtype=np.float64)
        d[f"e2_{arm}"] = np.asarray(cat[f"or_{ep}_e2_{arm}"], dtype=np.float64)
    for arm in ("kp", "km"):
        d[f"det_{arm}"] = np.asarray(cat[f"or_{ep}_det_{arm}"], dtype=bool)
        d[f"mag_r_{arm}"] = np.asarray(cat[f"or_{ep}_mag_r_{arm}"], dtype=np.float64)
        d[f"s2n_{arm}"] = np.asarray(cat[f"or_{ep}_s2n_{arm}"], dtype=np.float64)
        d[f"t_ratio_{arm}"] = np.asarray(cat[f"or_{ep}_t_ratio_{arm}"], dtype=np.float64)
    return d


def _cut_weight(det, mag_r, s2n, t_ratio, cuts):
    r_max, s_min, t_min = cuts
    ok = (
        (det > 0.5)
        & np.isfinite(mag_r)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & (mag_r <= r_max)
        & (s2n >= s_min)
        & (t_ratio >= t_min)
    )
    return ok.astype(np.float64)


def _inv_var_weight(det, mag_r, s2n, t_ratio, base_cuts):
    r_max, s_min, t_min = base_cuts
    ok = (
        (det > 0.5)
        & np.isfinite(mag_r)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & (mag_r <= r_max)
        & (s2n >= s_min)
        & (t_ratio >= t_min)
    )
    sig_meas = 0.26 * (10.0 / np.maximum(np.nan_to_num(s2n, nan=10.0), 1.0))
    w = 1.0 / (0.26**2 + sig_meas**2)
    return np.where(ok, w, 0.0)


def _smooth_weight(det, mag_r, s2n, t_ratio, phi_w, base_cuts, *, t_ratio_max: float | None = None):
    r_max, s_min, t_min = base_cuts
    ok = (
        (det > 0.5)
        & np.isfinite(mag_r)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & (mag_r <= r_max)
        & (s2n >= s_min)
        & (t_ratio >= t_min)
    )
    if t_ratio_max is not None:
        ok = ok & (t_ratio <= t_ratio_max)
    u0 = np.nan_to_num(mag_r, nan=23.0) - 23.0
    u1 = np.log10(np.maximum(np.nan_to_num(s2n, nan=20.0), 1.0)) - math.log10(20.0)
    u2 = np.log10(np.maximum(np.nan_to_num(t_ratio, nan=1.0), 0.1))
    p = np.asarray(phi_w, dtype=np.float64)
    raw = (
        p[0] * u0
        + p[1] * u1
        + p[2] * u2
        + p[3] * u0 * u0
        + p[4] * u1 * u1
        + p[5] * u2 * u2
        + p[6] * u0 * u1
        + p[7] * u0 * u2
        + p[8] * u1 * u2
    )
    w = np.exp(6.0 * np.tanh(raw / 6.0))
    return np.where(ok, w, 0.0)


def _diagnose_train_susceptibility(
    train_cat: dict[str, np.ndarray],
    model: transfer.TransferModel,
    g_step: float,
) -> dict:
    """Measure empirical vs `_default_lensing` vs `area_preserving_lensing` shear derivatives on 10 training tiles."""
    ok = train_cat["det_ns"] & train_cat["det_1p"] & train_cat["det_1m"]
    for arm in ("ns", "1p", "1m"):
        ok &= np.isfinite(train_cat[f"mag_r_{arm}"])
        ok &= np.isfinite(train_cat[f"s2n_{arm}"]) & (train_cat[f"s2n_{arm}"] > 2.0)
        ok &= np.isfinite(train_cat[f"t_ratio_{arm}"]) & (train_cat[f"t_ratio_{arm}"] > 0.1) & (train_cat[f"t_ratio_{arm}"] < 15.0)
    ok &= np.isfinite(train_cat["e1_ns"]) & (np.abs(train_cat["e1_ns"]) < 1.5)

    e1_t = train_cat["e1_true"][ok]
    e_abs = train_cat["e_abs_true"][ok]
    e1_ns = train_cat["e1_ns"][ok]
    hlr = train_cat["hlr_true"][ok]
    psf = train_cat["psf_fwhm"][ok]
    pw = train_cat["pop_weight"][ok]
    geom = 4.0 * e1_t / (1.0 + e_abs**2)
    cos2t = e1_t / np.maximum(e_abs, 1e-8)

    d_lnt = (np.log(train_cat["t_ratio_1p"][ok]) - np.log(train_cat["t_ratio_1m"][ok])) / (2.0 * g_step)
    d_lns = (np.log(train_cat["s2n_1p"][ok]) - np.log(train_cat["s2n_1m"][ok])) / (2.0 * g_step)
    d_mag = (train_cat["mag_r_1p"][ok] - train_cat["mag_r_1m"][ok]) / (2.0 * g_step)

    def _wslope(y, x, w):
        m = np.isfinite(y) & np.isfinite(x) & (np.abs(y) < 50.0)
        return float(np.sum(w[m] * x[m] * y[m]) / max(np.sum(w[m] * x[m] ** 2), 1e-30))

    inp = {
        "mag_r": jnp.asarray(train_cat["mag_r_true"][ok], dtype=jnp.float64),
        "hlr": jnp.asarray(hlr, dtype=jnp.float64),
        "e_abs": jnp.asarray(e_abs, dtype=jnp.float64),
        "psf_fwhm": jnp.asarray(psf, dtype=jnp.float64),
        "depth": jnp.asarray(train_cat["depth"][ok], dtype=jnp.float64),
    }

    def _jvp_slopes(scale_hlr: float, scale_e: float):
        def _mean_y(shu):
            shear_t = 1.0 + scale_hlr * shu * (4.0 * jnp.asarray(e_abs) / (1.0 + jnp.asarray(e_abs) ** 2))
            inp_l = dict(inp)
            inp_l["hlr"] = inp["hlr"] * jnp.sqrt(shear_t)
            inp_l["e_abs"] = inp["e_abs"] + scale_e * shu * (1.0 - inp["e_abs"] ** 2)
            w_m, mu_m, _ = transfer._sub_gaussian(model.measurement, inp_l, ("mag_r", "log_s2n", "log_T_ratio"))
            return jnp.sum(w_m[:, :, None] * mu_m, axis=1)

        _, dy = jax.jvp(_mean_y, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
        dy_np = np.asarray(dy, dtype=np.float64)
        return {
            "dlnT_geom": _wslope(np.log(10.0) * dy_np[:, 2] * cos2t, geom, pw),
            "dlnS_geom": _wslope(np.log(10.0) * dy_np[:, 1] * cos2t, geom, pw),
            "dmag_geom": _wslope(dy_np[:, 0] * cos2t, geom, pw),
        }

    # Resolution quartile bins
    res_r = (hlr / (0.5 * psf)) ** 2 / (1.0 + (hlr / (0.5 * psf)) ** 2)
    r_edges = [0.0, 0.35, 0.55, 0.75, 1.0]
    res_bins = []
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        m = (res_r >= lo) & (res_r < hi)
        res_bins.append(
            {
                "r_lo": lo,
                "r_hi": hi,
                "r_mid": float(np.average(res_r[m], weights=pw[m])) if m.sum() > 0 else 0.5 * (lo + hi),
                "n": int(m.sum()),
                "dlnT_geom": _wslope(d_lnt[m], geom[m], pw[m]),
                "dlnS_geom": _wslope(d_lns[m], geom[m], pw[m]),
                "dmag_geom": _wslope(d_mag[m], geom[m], pw[m]),
            }
        )

    # Response-aware covariance <e1_ns * d ln T / dg1>
    xsh = (transfer._stack(inp, model.shapes.input_names) - model.shapes.mean) / model.shapes.scale
    a_obj, _, _ = transfer._shape_coefficients(model.shapes.params, xsh)
    a_obj_np = np.asarray(a_obj, dtype=np.float64)
    _, dy_def = jax.jvp(
        lambda s: jnp.sum(
            transfer._sub_gaussian(
                model.measurement,
                selection._default_lensing(inp, jnp.asarray(0.0), s, jnp.asarray(e_abs)),
                ("mag_r", "log_s2n", "log_T_ratio"),
            )[0][:, :, None]
            * transfer._sub_gaussian(
                model.measurement,
                selection._default_lensing(inp, jnp.asarray(0.0), s, jnp.asarray(e_abs)),
                ("mag_r", "log_s2n", "log_T_ratio"),
            )[1],
            axis=1,
        ),
        (jnp.asarray(0.0),),
        (jnp.asarray(1.0),),
    )
    dy_def_np = np.asarray(dy_def, dtype=np.float64)
    m_c = np.isfinite(d_lnt) & (np.abs(d_lnt) < 50.0)
    emp_cov_t = float(np.average(e1_ns[m_c] * d_lnt[m_c], weights=pw[m_c]))
    def_cov_t = float(np.average(0.5 * a_obj_np[m_c] * e_abs[m_c] * np.log(10.0) * dy_def_np[m_c, 2], weights=pw[m_c]))

    return {
        "n_both_det": int(ok.sum()),
        "empirical": {
            "dlnT_geom": _wslope(d_lnt, geom, pw),
            "dlnS_geom": _wslope(d_lns, geom, pw),
            "dmag_geom": _wslope(d_mag, geom, pw),
            "cov_e1_dlnT": emp_cov_t,
        },
        "default_lensing": {
            **_jvp_slopes(1.0, 1.0),
            "cov_e1_dlnT": def_cov_t,
            "ratio_def_over_emp_cov_T": def_cov_t / max(abs(emp_cov_t), 1e-12),
        },
        "hlr_only_jvp": _jvp_slopes(1.0, 0.0),
        "e_only_area_preserving": _jvp_slopes(0.0, 1.0),
        "resolution_bins": res_bins,
    }


def _oracle_rsel_only(
    oracle_data: dict[str, np.ndarray],
    wfn,
    g_step: float,
) -> tuple[list[float], list[float]]:
    """Fast pure-NumPy R_sel + 10-tile jackknife error for the steepness ladder (no Fisher calls)."""
    bin_id = oracle_data["bin_id"]
    tile_id = oracle_data["tile_id"]
    pop_w = oracle_data["pop_weight"]
    e1_ns = np.nan_to_num(oracle_data["e1_ns"], nan=0.0)
    e2_ns = np.nan_to_num(oracle_data["e2_ns"], nan=0.0)
    w_1p = wfn(oracle_data["det_1p"], oracle_data["mag_r_1p"], oracle_data["s2n_1p"], oracle_data["t_ratio_1p"])
    w_1m = wfn(oracle_data["det_1m"], oracle_data["mag_r_1m"], oracle_data["s2n_1m"], oracle_data["t_ratio_1m"])
    w_2p = wfn(oracle_data["det_2p"], oracle_data["mag_r_2p"], oracle_data["s2n_2p"], oracle_data["t_ratio_2p"])
    w_2m = wfn(oracle_data["det_2m"], oracle_data["mag_r_2m"], oracle_data["s2n_2m"], oracle_data["t_ratio_2m"])

    def _eval(mask: np.ndarray) -> np.ndarray:
        pw = pop_w * mask
        out = np.zeros(N_BINS, dtype=np.float64)
        for b in range(N_BINS):
            mb = (bin_id == b) & mask
            w1p, w1m = pw[mb] * w_1p[mb], pw[mb] * w_1m[mb]
            w2p, w2m = pw[mb] * w_2p[mb], pw[mb] * w_2m[mb]
            e1p = float(np.sum(w1p * e1_ns[mb])) / max(float(np.sum(w1p)), 1e-30)
            e1m = float(np.sum(w1m * e1_ns[mb])) / max(float(np.sum(w1m)), 1e-30)
            e2p = float(np.sum(w2p * e2_ns[mb])) / max(float(np.sum(w2p)), 1e-30)
            e2m = float(np.sum(w2m * e2_ns[mb])) / max(float(np.sum(w2m)), 1e-30)
            out[b] = 0.5 * ((e1p - e1m) / (2.0 * g_step) + (e2p - e2m) / (2.0 * g_step))
        return out

    full = _eval(np.ones(len(bin_id), dtype=bool))
    tiles = np.unique(tile_id)
    n_t = len(tiles)
    jk = np.array([_eval(tile_id != t) for t in tiles], dtype=np.float64)
    err = np.sqrt((n_t - 1.0) / n_t * np.sum((jk - np.mean(jk, axis=0)) ** 2, axis=0))
    return full.tolist(), err.tolist()


def _paired_jk_delta(
    oracle_data: dict[str, np.ndarray],
    wfn_a,
    wfn_b,
    prior: usel.UnionsCalibrationPrior,
    density_scale: float,
    g_step: float,
    spec: usel.UnionsFisherSpec,
) -> dict[str, float]:
    """Paired 10-tile delete-one-tile jackknife for (selection B - selection A) sigma(S8) and FoM."""
    tiles = np.unique(oracle_data["tile_id"])
    n_t = len(tiles)
    ds8_jk = np.zeros(n_t, dtype=np.float64)
    dfom_jk = np.zeros(n_t, dtype=np.float64)

    def _subset_no_jk(d, mask):
        # Pass constant tile_id=0 so evaluate_balrog_oracle skips nested jackknife!
        out = {k: v[mask] for k, v in d.items()}
        out["tile_id"] = np.zeros(int(np.sum(mask)), dtype=np.int64)
        return out

    ra = usel.evaluate_balrog_oracle(
        _subset_no_jk(oracle_data, np.ones(len(oracle_data["z"]), dtype=bool)),
        wfn_a, prior, z_edges=Z_EDGES, density_scale=density_scale, g_step=g_step, dkappa=0.02, fisher_spec=spec
    )["full"]
    rb = usel.evaluate_balrog_oracle(
        _subset_no_jk(oracle_data, np.ones(len(oracle_data["z"]), dtype=bool)),
        wfn_b, prior, z_edges=Z_EDGES, density_scale=density_scale, g_step=g_step, dkappa=0.02, fisher_spec=spec
    )["full"]
    ds8_full = float(rb["sigma_s8"] - ra["sigma_s8"])
    dfom_full = float(rb["fom_s8_om"] - ra["fom_s8_om"])

    for i, t in enumerate(tiles):
        sub = _subset_no_jk(oracle_data, oracle_data["tile_id"] != t)
        sa = usel.evaluate_balrog_oracle(
            sub, wfn_a, prior, z_edges=Z_EDGES, density_scale=density_scale, g_step=g_step, dkappa=0.02, fisher_spec=spec
        )["full"]
        sb = usel.evaluate_balrog_oracle(
            sub, wfn_b, prior, z_edges=Z_EDGES, density_scale=density_scale, g_step=g_step, dkappa=0.02, fisher_spec=spec
        )["full"]
        ds8_jk[i] = float(sb["sigma_s8"] - sa["sigma_s8"])
        dfom_jk[i] = float(sb["fom_s8_om"] - sa["fom_s8_om"])

    err_ds8 = float(np.sqrt((n_t - 1.0) / n_t * np.sum((ds8_jk - np.mean(ds8_jk)) ** 2)))
    err_dfom = float(np.sqrt((n_t - 1.0) / n_t * np.sum((dfom_jk - np.mean(dfom_jk)) ** 2)))
    return {
        "delta_sigma_s8": ds8_full,
        "delta_sigma_s8_err": err_ds8,
        "pct_sigma_s8": 100.0 * ds8_full / max(ra["sigma_s8"], 1e-12),
        "pct_sigma_s8_err": 100.0 * err_ds8 / max(ra["sigma_s8"], 1e-12),
        "delta_fom": dfom_full,
        "delta_fom_err": err_dfom,
        "pct_fom": 100.0 * dfom_full / max(ra["fom_s8_om"], 1e-12),
        "pct_fom_err": 100.0 * err_dfom / max(ra["fom_s8_om"], 1e-12),
    }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _make_figures(results: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "figure.dpi": 180,
        }
    )
    colors = {"gs_0.4_smooth": "#0b6e4f", "mcal_0.707": "#c84b31"}

    # ------------------------------------------------------------------
    # Figure 1: Physical diagnosis of ~3x R_sel overestimate & disjoint ladder closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)

    # (a) Decomposition of d ln(T/T_PSF) / d gamma_geom
    ax = axes[0, 0]
    cats = ["Empirical\n(10-tile Balrog)", "Default JVP\n(hlr + e_abs)", "hlr-only JVP\n(spurious)", "e_abs-only\n(area-pres.)"]
    x = np.arange(len(cats))
    w_bar = 0.34
    for i, est in enumerate(ESTIMATORS):
        dg = results["estimators"][est]["diagnosis"]
        vals = [
            dg["empirical"]["dlnT_geom"],
            dg["default_lensing"]["dlnT_geom"],
            dg["hlr_only_jvp"]["dlnT_geom"],
            dg["e_only_area_preserving"]["dlnT_geom"],
        ]
        bars = ax.bar(x + (i - 0.5) * w_bar, vals, width=w_bar, color=colors[est], alpha=0.88, label=est)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(1.0, color="gray", ls="--", lw=1.0, label="Unconvolved geometric (=1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel(r"Slope $\partial \ln(T/T_{\rm PSF}) / \partial [4 e_1 \gamma_1 / (1+e^2)]$")
    ax.set_title("(a) Root cause of Wave 15 ~3x R_sel overestimate: hlr + e_abs double-counting")
    ax.set_ylim(0.0, 1.95)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, frameon=True)

    # (b) Resolution R dependence of d ln(T/T_PSF)/d gamma_geom (train tiles + fitted model)
    ax = axes[0, 1]
    r_grid = np.linspace(0.15, 0.92, 60)
    for est in ESTIMATORS:
        c = colors[est]
        dg = results["estimators"][est]["diagnosis"]
        rb = dg["resolution_bins"]
        rm = [b["r_mid"] for b in rb]
        yt = [b["dlnT_geom"] for b in rb]
        ys = [b["dlnS_geom"] for b in rb]
        ax.plot(rm, yt, "o-", color=c, lw=1.8, ms=6.0, label=f"{est}: emp d ln(T/T_PSF)/dg")
        ax.plot(rm, ys, "s--", color=c, lw=1.3, ms=5.0, alpha=0.65, label=f"{est}: emp d ln(S/N)/dg")
        # Fitted response-aware curve at mag=23
        cf = np.asarray(results["estimators"][est]["susceptibility"]["coeffs"])
        fit_t = math.log(10.0) * (cf[0, 2] + cf[1, 2] * r_grid)
        ax.plot(r_grid, fit_t, ":", color=c, lw=2.0, alpha=0.9, label=f"{est}: fitted T model (r=23)")
    ax.axhline(0.0, color="gray", ls="-", lw=0.8)
    ax.set_xlabel(r"Resolution $R = r_{\rm hlr}^2 / [r_{\rm hlr}^2 + (\mathrm{FWHM}_{\rm PSF}/2)^2]$")
    ax.set_ylabel(r"Shear susceptibility vs $4 e_1 \gamma_1 / (1 + e^2)$")
    ax.set_title("(b) Resolution dependence of empirical shear susceptibility (10 train tiles)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, frameon=True)

    # (c) & (d) Disjoint 10-tile Balrog oracle R_sel steepness ladder (T/T_PSF slope phi_2)
    for panel_idx, est in enumerate(ESTIMATORS):
        ax = axes[1, panel_idx]
        c = colors[est]
        lad = [row for row in results["estimators"][est]["oracle_ladder"] if row["axis"] == "T_ratio"]
        slopes = [row["slope"] for row in lad]
        or_mean = [float(np.mean(row["oracle_R_sel"])) for row in lad]
        or_err = [float(np.sqrt(np.mean(np.square(row["oracle_R_sel_err"])))) / math.sqrt(4.0) for row in lad]
        def_mean = [float(np.mean(row["default_R_sel"])) for row in lad]
        ap_mean = [float(np.mean(row["area_pres_R_sel"])) for row in lad]
        cal_mean = [float(np.mean(row["calibrated_R_sel"])) for row in lad]

        ax.errorbar(slopes, or_mean, yerr=or_err, fmt="o", color="black", capsize=3.5, ms=6.5, zorder=6, label="Disjoint 10-tile Balrog oracle")
        ax.plot(slopes, def_mean, "--^", color="#b03a2e", lw=1.8, ms=5.0, alpha=0.85, label="Uncalibrated W15 (_default_lensing)")
        ax.plot(slopes, ap_mean, "-.s", color="#2e86c1", lw=1.6, ms=4.5, alpha=0.8, label="Area-preserving lensing only")
        ax.plot(slopes, cal_mean, "-", color=c, lw=2.4, zorder=5, label="Calibrated empirical R_sel (W16)")
        ax.axhline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel(r"Smooth weight $T/T_{\rm PSF}$ slope $\phi_2$")
        ax.set_ylabel(r"Mean S1–S4 selection response $\langle R_{\rm sel} \rangle$")
        lbl_letter = "(c)" if panel_idx == 0 else "(d)"
        ax.set_title(f"{lbl_letter} Disjoint 10-tile oracle R_sel ladder: `{est}`")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.0, frameon=True)

    fig.suptitle("Empirical Sheared-Arm R_sel Diagnosis & Disjoint 10-Tile Balrog Oracle Ladder Closure", fontsize=13, fontweight="bold")
    f1 = FIG_DIR / "r1_w16_empirical_rsel_calibration_and_ladder.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)
    log(f"Wrote {f1}")

    # ------------------------------------------------------------------
    # Figure 2: Calibrated optimisation & disjoint 10-tile oracle closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)

    # (a) Marginalized sigma(S8) closure across selections
    ax = axes[0, 0]
    sel_order = ["fiducial_uniform", "inv_var", "opt_weights_uncal_w15", "opt_cuts_cal", "opt_weights_cal", "opt_joint_cal"]
    sel_lbls = ["Fid.\nunif.", "Inv-\nvar", "Uncal W15\nweights", "Cal W16\ncuts", "Cal W16\nweights", "Cal W16\njoint"]
    x_sel = np.arange(len(sel_order))
    for est, dx in (("gs_0.4_smooth", -0.16), ("mcal_0.707", +0.16)):
        c = colors[est]
        cl = results["estimators"][est]["closure"]
        y_or = [cl[k]["oracle"]["full"]["sigma_s8"] for k in sel_order]
        e_or = [cl[k]["oracle"]["jk_err"]["sigma_s8"] for k in sel_order]
        ax.errorbar(x_sel + dx, y_or, yerr=e_or, fmt="o", color=c, capsize=3.5, ms=6.0, label=f"{est} (disjoint oracle)")
        y_em = [cl[k]["emulator"]["sigma_s8"] if cl[k]["emulator"] is not None else np.nan for k in sel_order]
        ax.scatter(
            x_sel + dx, y_em, marker="D", s=42, facecolors="none", edgecolors="k", lw=1.3, zorder=6,
            label="Emulator prediction" if est == "gs_0.4_smooth" else None,
        )
    ax.set_xticks(x_sel)
    ax.set_xticklabels(sel_lbls, fontsize=8.5)
    ax.set_ylabel(r"Marginalised $\sigma(S_8)$")
    ax.set_title(r"(a) Disjoint 10-tile $\sigma(S_8)$ closure: W15 uncalibrated vs W16 calibrated")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, frameon=True)

    # (b) Per-bin S1-S4 R_sel closure: W15 uncalibrated weights vs W16 calibrated weights
    ax = axes[0, 1]
    bins_x = np.arange(1, 5)
    for est, dx in (("gs_0.4_smooth", -0.15), ("mcal_0.707", +0.15)):
        c = colors[est]
        cl_u = results["estimators"][est]["closure"]["opt_weights_uncal_w15"]
        cl_c = results["estimators"][est]["closure"]["opt_weights_cal"]
        ax.errorbar(
            bins_x + dx - 0.04, cl_u["oracle"]["full"]["R_sel"], yerr=cl_u["oracle"]["jk_err"]["R_sel"],
            fmt="^", color=c, alpha=0.45, capsize=3, ms=5.5, label=f"{est} W15 uncal wt (oracle)",
        )
        ax.scatter(bins_x + dx - 0.04, cl_u["emulator"]["R_sel"], marker="x", s=55, color="#b03a2e", zorder=6)
        ax.errorbar(
            bins_x + dx + 0.04, cl_c["oracle"]["full"]["R_sel"], yerr=cl_c["oracle"]["jk_err"]["R_sel"],
            fmt="o", color=c, alpha=0.95, capsize=3, ms=6.0, label=f"{est} W16 cal wt (oracle)",
        )
        ax.scatter(bins_x + dx + 0.04, cl_c["emulator"]["R_sel"], marker="D", s=40, facecolors="none", edgecolors="k", lw=1.3, zorder=6)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xticks(bins_x)
    ax.set_xticklabels(["S1", "S2", "S3", "S4"])
    ax.set_ylabel(r"Selection response $R_{\rm sel}$")
    ax.set_title(r"(b) Per-bin $R_{\rm sel}$ closure ($\times$ = W15 uncal emul, $\diamond$ = W16 cal emul)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, frameon=True)

    # (c) & (d) Learned calibrated smooth weight surfaces log10(w / w_med) at r=23.0
    snr_g = np.geomspace(10.0, 200.0, 80)
    tr_g = np.geomspace(0.40, 4.0, 80)
    SS, TT = np.meshgrid(snr_g, tr_g)

    def _eval_surface(phi_w):
        u0 = np.zeros_like(SS)
        u1 = np.log10(SS) - math.log10(20.0)
        u2 = np.log10(TT)
        p = np.asarray(phi_w)
        raw = (
            p[0] * u0 + p[1] * u1 + p[2] * u2
            + p[3] * u0**2 + p[4] * u1**2 + p[5] * u2**2
            + p[6] * u0 * u1 + p[7] * u0 * u2 + p[8] * u1 * u2
        )
        lw = 6.0 * np.tanh(raw / 6.0) / math.log(10.0)
        return lw - np.median(lw)

    w_gs = _eval_surface(results["estimators"]["gs_0.4_smooth"]["opt_weights_cal"]["phi_opt"])
    w_mc = _eval_surface(results["estimators"]["mcal_0.707"]["opt_weights_cal"]["phi_opt"])
    vmax = max(np.max(np.abs(w_gs)), np.max(np.abs(w_mc)), 0.4)

    for idx_e, (est, w_surf, lbl) in enumerate(
        [("gs_0.4_smooth", w_gs, "(c) Calibrated W16 weight surface: `gs_0.4_smooth` (r=23)"),
         ("mcal_0.707", w_mc, "(d) Calibrated W16 weight surface: `mcal_0.707` (r=23)")]
    ):
        ax = axes[1, idx_e]
        im = ax.pcolormesh(SS, TT, w_surf, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(0.707, color="k", ls="--", lw=1.0, label=r"Metacal $T/T_{\rm PSF}=0.707$")
        ax.set_xlabel("Measured S/N")
        ax.set_ylabel(r"Measured $T / T_{\rm PSF}$")
        ax.set_title(lbl)
        ax.legend(loc="lower right", fontsize=8.0)
        fig.colorbar(im, ax=ax, label=r"$\log_{10}(w / w_{\rm med})$")

    fig.suptitle("Calibrated Differentiable Selection/Weight Optimisation & Disjoint Balrog Oracle Closure", fontsize=13, fontweight="bold")
    f2 = FIG_DIR / "r1_w16_calibrated_opt_and_oracle_closure.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)
    log(f"Wrote {f2}")


def main() -> None:
    t0 = time.perf_counter()
    cat = np.load(CATALOG_PATH)
    with open(W15_JSON) as f:
        w15_data = json.load(f)
    log(f"Loaded {CATALOG_PATH} (train={len(cat['tr_z']):,}, oracle={len(cat['or_z']):,})")

    pop_tr = _build_population(cat, "tr")
    pop_or = _build_population(cat, "or")
    spec = usel.default_unions_fisher_spec(n_ell=20)
    density_scale = float(w15_data["parent_density_scale_arcmin2"])
    log(f"Using Wave 15 calibrated parent density_scale = {density_scale:.3f} arcmin^-2")

    results: dict = {
        "schema_version": "r1_w16_v1",
        "blinding_guardrail": (
            "Strictly synthetic/injected Balrog + Euclid DR1 Wide North morphology + Fisher forecasts; "
            "ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1."
        ),
        "n_tiles_train": 10,
        "n_tiles_oracle": 10,
        "n_train": int(len(cat["tr_z"])),
        "n_oracle": int(len(cat["or_z"])),
        "unions_area_deg2": usel.UNIONS_AREA_DEG2,
        "parent_density_scale_arcmin2": density_scale,
        "estimators": {},
    }

    for est in ESTIMATORS:
        t_e = time.perf_counter()
        ep = PREFIX[est]
        g_step = G_STEP_ORACLE[est]
        prior = usel.unions_prior_for_estimator(est)
        model = transfer.load(DATA_DIR / f"r1_w15_transfer_{ep}.npz")
        train_cat = _train_catalog_dict(cat, est)
        oracle_data = _oracle_dict(cat, est)

        # 1. Diagnose Wave 15 ~3x R_sel overestimate on 10 training tiles
        diag = _diagnose_train_susceptibility(train_cat, model, g_step)
        log(
            f"[{est}] Train diagnosis: emp dlnT/geom={diag['empirical']['dlnT_geom']:.3f}, "
            f"default={diag['default_lensing']['dlnT_geom']:.3f} (cov ratio={diag['default_lensing']['ratio_def_over_emp_cov_T']:.2f}x), "
            f"hlr_only={diag['hlr_only_jvp']['dlnT_geom']:.3f}, e_only={diag['e_only_area_preserving']['dlnT_geom']:.3f}"
        )

        # 2. Fit empirical response-aware shear susceptibility on 10 training tiles
        susc = usel.fit_empirical_shear_susceptibility(
            train_cat, model, estimator=est, g_step=g_step, t_ratio_max=15.0, ridge=1e-6
        )
        log(
            f"[{est}] Fitted EmpiricalShearSusceptibility (N={susc.n_objects:,}): "
            f"mean_emp_cov={np.round(susc.mean_emp_cov, 5)}, mean_true_cov={np.round(susc.mean_true_cov, 5)}"
        )

        # Build caches (uncalibrated default, area-preserving, empirically calibrated)
        cond_tr_base = {
            "z_edges": jnp.asarray(Z_EDGES, dtype=jnp.float64),
            "density_scale": jnp.asarray(density_scale, dtype=jnp.float64),
            "outputs": ("mag_r", "log_s2n", "log_T_ratio"),
            "chunk_size": 2048,
        }
        cond_or_base = dict(cond_tr_base)

        cache_tr_cal = usel.prepare_calibrated_sample_cache(model, pop_tr, cond_tr_base, susceptibility=susc)
        cache_or_def = selection.prepare_sample_cache(model, pop_or, cond_or_base)
        cache_or_ap = usel.prepare_calibrated_sample_cache(model, pop_or, cond_or_base, susceptibility=None, area_preserving=True)
        cache_or_cal = usel.prepare_calibrated_sample_cache(model, pop_or, cond_or_base, susceptibility=susc)

        cond_tr_cal = {**cond_tr_base, "cache": cache_tr_cal}
        cond_or_def = {**cond_or_base, "cache": cache_or_def}
        cond_or_ap = {**cond_or_base, "cache": cache_or_ap}
        cond_or_cal = {**cond_or_base, "cache": cache_or_cal}

        # 3. Exact jax.grad vs central finite-difference verification (< 1e-4)
        loss_w_tr, _ = usel.build_selection_objective(
            model, pop_tr, cond_tr_cal, prior, mode="weights", base_cuts=prior.fiducial_cuts, fisher_spec=spec, n_quad=4
        )
        loss_j_tr, _ = usel.build_selection_objective(
            model, pop_tr, cond_tr_cal, prior, mode="joint", fisher_spec=spec, n_quad=4
        )
        vg_w = jax.jit(jax.value_and_grad(loss_w_tr))
        vg_j = jax.jit(jax.value_and_grad(loss_j_tr))

        phi_w_test = np.array([-0.15, 0.30, 0.25, -0.04, -0.08, -0.05, 0.02, 0.01, -0.02], dtype=np.float64)
        _, gw_jax = vg_w(jnp.asarray(phi_w_test))
        gw_jax_np = np.asarray(gw_jax, dtype=np.float64)
        gw_fd = np.zeros_like(gw_jax_np)
        eps_w = 1e-5
        for i in range(len(phi_w_test)):
            pp, pm = phi_w_test.copy(), phi_w_test.copy()
            pp[i] += eps_w
            pm[i] -= eps_w
            gw_fd[i] = float(vg_w(jnp.asarray(pp))[0] - vg_w(jnp.asarray(pm))[0]) / (2.0 * eps_w)
        rel_l2_w = float(np.linalg.norm(gw_jax_np - gw_fd) / max(np.linalg.norm(gw_fd), 1e-12))

        phi_j_test = np.concatenate([np.array([23.8, 12.5, 0.75], dtype=np.float64), phi_w_test])
        _, gj_jax = vg_j(jnp.asarray(phi_j_test))
        gj_jax_np = np.asarray(gj_jax, dtype=np.float64)
        gj_fd = np.zeros_like(gj_jax_np)
        for i in range(len(phi_j_test)):
            eps_i = 1e-4 if i < 3 else 1e-5
            pp, pm = phi_j_test.copy(), phi_j_test.copy()
            pp[i] += eps_i
            pm[i] -= eps_i
            gj_fd[i] = float(vg_j(jnp.asarray(pp))[0] - vg_j(jnp.asarray(pm))[0]) / (2.0 * eps_i)
        rel_l2_j = float(np.linalg.norm(gj_jax_np - gj_fd) / max(np.linalg.norm(gj_fd), 1e-12))
        log(f"[{est}] Calibrated grad check rel_L2: weights(9p)={rel_l2_w:.2e}, joint(12p)={rel_l2_j:.2e}")

        # 4. Disjoint 10-tile Balrog oracle R_sel steepness ladder (fast, no Fisher needed for ladder)
        bc_j = jnp.asarray(prior.fiducial_cuts, dtype=jnp.float64)
        cond_lad_common = {
            "cuts_fn": lambda _phi, inp=None: usel.unions_cuts_bounds(bc_j, inp),
            "weight_fn": usel.quadratic_log_weight,
            "n_quad": 4,
        }
        rsel_def_jit = jax.jit(lambda p: selection.selected_sample(p, model, pop_or, {**cond_or_def, **cond_lad_common})["R_sel"])
        rsel_ap_jit = jax.jit(lambda p: selection.selected_sample(p, model, pop_or, {**cond_or_ap, **cond_lad_common})["R_sel"])
        rsel_cal_jit = jax.jit(lambda p: selection.selected_sample(p, model, pop_or, {**cond_or_cal, **cond_lad_common})["R_sel"])

        ladder_specs = [
            ("T_ratio", s, [0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            for s in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
        ] + [
            ("S/N", s, [0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            for s in (-1.0, 1.0, 2.0)
        ]
        ladder_rows = []
        # Note: apply t_ratio_max=15.0 on ladder to match MDN training domain and avoid single m_r=18 t=186 outlier
        for axis_name, slope_val, phi_l in ladder_specs:
            p_arr = jnp.asarray(phi_l, dtype=jnp.float64)
            r_def = [float(v) for v in rsel_def_jit(p_arr)]
            r_ap = [float(v) for v in rsel_ap_jit(p_arr)]
            r_cal = [float(v) for v in rsel_cal_jit(p_arr)]
            or_r, or_e = _oracle_rsel_only(
                oracle_data,
                lambda d, m, s, t, p=phi_l: _smooth_weight(d, m, s, t, p, prior.fiducial_cuts, t_ratio_max=15.0),
                g_step,
            )
            ladder_rows.append(
                {
                    "axis": axis_name,
                    "slope": float(slope_val),
                    "phi": phi_l,
                    "oracle_R_sel": or_r,
                    "oracle_R_sel_err": or_e,
                    "default_R_sel": r_def,
                    "area_pres_R_sel": r_ap,
                    "calibrated_R_sel": r_cal,
                }
            )
        # Compute ladder RMS errors (mean across S1-S4 for each ladder point)
        or_means = np.array([np.mean(r["oracle_R_sel"]) for r in ladder_rows])
        def_means = np.array([np.mean(r["default_R_sel"]) for r in ladder_rows])
        ap_means = np.array([np.mean(r["area_pres_R_sel"]) for r in ladder_rows])
        cal_means = np.array([np.mean(r["calibrated_R_sel"]) for r in ladder_rows])
        rms_def = float(np.sqrt(np.mean((def_means - or_means) ** 2)))
        rms_ap = float(np.sqrt(np.mean((ap_means - or_means) ** 2)))
        rms_cal = float(np.sqrt(np.mean((cal_means - or_means) ** 2)))
        # Relative error on steep T_ratio slopes (|slope| >= 1.0)
        steep_idx = [i for i, r in enumerate(ladder_rows) if r["axis"] == "T_ratio" and abs(r["slope"]) >= 1.0]
        rel_def_steep = float(np.mean(np.abs(def_means[steep_idx] - or_means[steep_idx]) / np.maximum(np.abs(or_means[steep_idx]), 1e-4)))
        rel_cal_steep = float(np.mean(np.abs(cal_means[steep_idx] - or_means[steep_idx]) / np.maximum(np.abs(or_means[steep_idx]), 1e-4)))
        log(
            f"[{est}] Disjoint 10-tile R_sel ladder RMS: default={rms_def:.4f}, area_pres={rms_ap:.4f}, "
            f"calibrated={rms_cal:.4f} (steep T_ratio mean rel err: {100*rel_def_steep:.1f}% -> {100*rel_cal_steep:.1f}%)"
        )

        # 5. Calibrated differentiable optimisations on 10 training tiles
        fid_start = [prior.fiducial_cuts[0] - 0.1, prior.fiducial_cuts[1] + 0.5, prior.fiducial_cuts[2] + 0.03]
        bright_start = [22.9, 22.0, 1.15]

        opt_cuts_fid = usel.optimise_global_cuts(
            model, pop_tr, cond_tr_cal, prior, fid_start, fisher_spec=spec, maxiter=35, n_quad=4
        )
        opt_cuts_bright = usel.optimise_global_cuts(
            model, pop_tr, cond_tr_cal, prior, bright_start, fisher_spec=spec, maxiter=35, n_quad=4
        )
        opt_weights_cal = usel.optimise_smooth_weights(
            model, pop_tr, cond_tr_cal, prior, base_cuts=prior.fiducial_cuts,
            fisher_spec=spec, maxiter=50, l2_reg=1e-5, n_quad=4
        )
        opt_joint_cal = usel.optimise_joint_cuts_and_weights(
            model, pop_tr, cond_tr_cal, prior, cuts_init=prior.fiducial_cuts,
            weights_init=opt_weights_cal["phi_opt"], fisher_spec=spec, maxiter=50, l2_reg=1e-5, n_quad=4
        )

        phi_cuts_best = (
            opt_cuts_fid["phi_opt"]
            if opt_cuts_fid["summary"]["sigma_s8"] <= opt_cuts_bright["summary"]["sigma_s8"]
            else opt_cuts_bright["phi_opt"]
        )
        phi_w_cal = opt_weights_cal["phi_opt"]
        phi_j_cal = opt_joint_cal["phi_opt"]
        phi_w_uncal_w15 = w15_data["estimators"][est]["opt_weights"]["phi_opt"]

        log(
            f"[{est}] Calibrated train opt: cuts_fid={opt_cuts_fid['summary']['sigma_s8']:.5f} (phi={np.round(opt_cuts_fid['phi_opt'],3)}), "
            f"cuts_bright={opt_cuts_bright['summary']['sigma_s8']:.5f} (phi={np.round(opt_cuts_bright['phi_opt'],3)}), "
            f"weights_cal={opt_weights_cal['summary']['sigma_s8']:.5f} (phi_2={phi_w_cal[2]:+.3f} vs W15 {phi_w_uncal_w15[2]:+.3f}), "
            f"joint_cal={opt_joint_cal['summary']['sigma_s8']:.5f} (cuts={np.round(phi_j_cal[:3],3)})"
        )

        # 6. Strictly disjoint 10-tile Balrog oracle closure
        _, eval_or_w_def = usel.build_selection_objective(
            model, pop_or, cond_or_def, prior, mode="weights", base_cuts=prior.fiducial_cuts, fisher_spec=spec, n_quad=4
        )
        _, eval_or_w_cal = usel.build_selection_objective(
            model, pop_or, cond_or_cal, prior, mode="weights", base_cuts=prior.fiducial_cuts, fisher_spec=spec, n_quad=4
        )
        _, eval_or_cuts_cal = usel.build_selection_objective(
            model, pop_or, cond_or_cal, prior, mode="cuts", fisher_spec=spec, n_quad=4
        )
        _, eval_or_joint_cal = usel.build_selection_objective(
            model, pop_or, cond_or_cal, prior, mode="joint", fisher_spec=spec, n_quad=4
        )
        ev_def_jit = eval_or_w_def
        ev_cal_jit = eval_or_w_cal

        def _pack_em(ev):
            dz = np.diff(Z_EDGES)
            zm = 0.5 * (Z_EDGES[:-1] + Z_EDGES[1:])
            nz_np = np.asarray(ev["nz"], dtype=np.float64)
            z_mean = (nz_np @ (zm * dz)).tolist()
            return {
                "sigma_s8": float(ev["honest_sigma_s8"]),
                "fom_s8_om": float(ev["honest_fom_s8_om"]),
                "n_eff": [float(v) for v in ev["n_eff"]],
                "sigma_e": [float(v) for v in ev["sigma_e"]],
                "z_mean": z_mean,
                "R_gamma": [float(v) for v in ev["R_gamma"]],
                "R_sel": [float(v) for v in ev["R_sel"]],
                "R_total": [float(v) for v in ev["R_total"]],
                "magnification_slope": [float(v) for v in ev["magnification_slope"]],
                "sigma_dz": [float(v) for v in ev["honest_sigma_dz"]],
                "sigma_m": [float(v) for v in ev["honest_sigma_m"]],
            }

        wfn_fid = lambda d, m, s, t: _cut_weight(d, m, s, t, prior.fiducial_cuts)
        selections = {
            "fiducial_uniform": (
                wfn_fid,
                _pack_em(eval_or_cuts_cal(jnp.asarray(prior.fiducial_cuts, dtype=jnp.float64))),
            ),
            "inv_var": (
                lambda d, m, s, t: _inv_var_weight(d, m, s, t, prior.fiducial_cuts),
                None,
            ),
            "opt_weights_uncal_w15": (
                lambda d, m, s, t: _smooth_weight(d, m, s, t, phi_w_uncal_w15, prior.fiducial_cuts),
                _pack_em(ev_def_jit(jnp.asarray(phi_w_uncal_w15, dtype=jnp.float64))),
            ),
            "opt_cuts_cal": (
                lambda d, m, s, t: _cut_weight(d, m, s, t, phi_cuts_best),
                _pack_em(eval_or_cuts_cal(jnp.asarray(phi_cuts_best, dtype=jnp.float64))),
            ),
            "opt_weights_cal": (
                lambda d, m, s, t: _smooth_weight(d, m, s, t, phi_w_cal, prior.fiducial_cuts),
                _pack_em(ev_cal_jit(jnp.asarray(phi_w_cal, dtype=jnp.float64))),
            ),
            "opt_joint_cal": (
                lambda d, m, s, t: _smooth_weight(d, m, s, t, phi_j_cal[3:12], phi_j_cal[:3]),
                _pack_em(eval_or_joint_cal(jnp.asarray(phi_j_cal, dtype=jnp.float64))),
            ),
        }

        closure_out = {}
        for sk, (wfn, em_pack) in selections.items():
            or_res = usel.evaluate_balrog_oracle(
                oracle_data,
                wfn,
                prior,
                z_edges=Z_EDGES,
                density_scale=density_scale,
                g_step=g_step,
                dkappa=0.02,
                fisher_spec=spec,
            )
            or_res["full"].pop("nz", None)
            paired = (
                _paired_jk_delta(oracle_data, wfn_fid, wfn, prior, density_scale, g_step, spec)
                if sk != "fiducial_uniform"
                else None
            )
            closure_out[sk] = {"emulator": em_pack, "oracle": or_res, "paired_vs_fid": paired}
            em_s8 = f"{em_pack['sigma_s8']:.5f}" if em_pack is not None else "   n/a "
            p_str = (
                f" | dS8={paired['pct_sigma_s8']:+.2f}+/-{paired['pct_sigma_s8_err']:.2f}%, "
                f"dFoM={paired['pct_fom']:+.2f}+/-{paired['pct_fom_err']:.2f}%"
                if paired is not None
                else ""
            )
            log(
                f"[{est}] Oracle {sk:21s}: em_s8={em_s8}, or_s8={or_res['full']['sigma_s8']:.5f}+/-{or_res['jk_err']['sigma_s8']:.5f}, "
                f"or_FoM={or_res['full']['fom_s8_om']:.1f}+/-{or_res['jk_err']['fom_s8_om']:.1f}, "
                f"S4 R_sel={or_res['full']['R_sel'][3]:+.3f} (em={em_pack['R_sel'][3]:+.3f})"
                if em_pack is not None
                else f"[{est}] Oracle {sk:21s}: em_s8={em_s8}, or_s8={or_res['full']['sigma_s8']:.5f}+/-{or_res['jk_err']['sigma_s8']:.5f}, "
                f"or_FoM={or_res['full']['fom_s8_om']:.1f}+/-{or_res['jk_err']['fom_s8_om']:.1f}, "
                f"S4 R_sel={or_res['full']['R_sel'][3]:+.3f}"
                + p_str
            )
            if em_pack is not None and paired is not None:
                log(f"    -> paired vs fiducial:{p_str}")

        results["estimators"][est] = {
            "diagnosis": diag,
            "susceptibility": {
                "coeffs": susc.coeffs.tolist(),
                "output_names": list(susc.output_names),
                "feature_names": list(susc.feature_names),
                "n_objects": susc.n_objects,
                "mean_emp_cov": list(susc.mean_emp_cov),
                "mean_true_cov": list(susc.mean_true_cov),
            },
            "grad_check": {
                "weights_9p_rel_l2": rel_l2_w,
                "joint_12p_rel_l2": rel_l2_j,
            },
            "oracle_ladder": ladder_rows,
            "oracle_ladder_summary": {
                "rms_default": rms_def,
                "rms_area_pres": rms_ap,
                "rms_calibrated": rms_cal,
                "steep_T_rel_err_default": rel_def_steep,
                "steep_T_rel_err_calibrated": rel_cal_steep,
            },
            "opt_cuts_fid": opt_cuts_fid,
            "opt_cuts_bright": opt_cuts_bright,
            "opt_weights_cal": opt_weights_cal,
            "opt_joint_cal": opt_joint_cal,
            "closure": closure_out,
            "runtime_sec": time.perf_counter() - t_e,
        }
        jax.clear_caches()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(_to_jsonable(results), f, indent=2)
    log(f"Saved {OUT_JSON}")

    _make_figures(results)
    log(f"Completed all Wave 16 stages in {time.perf_counter() - t0:.1f}s total.")


if __name__ == "__main__":
    main()
