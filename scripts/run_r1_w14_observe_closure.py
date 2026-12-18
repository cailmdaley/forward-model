#!/usr/bin/env python3
"""River 1 Wave 13 Pillar 3: End-to-end `narcissus.observe` (`ac5e1db`) shear &
selection-response closure for surviving PSF residual fields.

Feeds the surviving PSF residual fields (from `psfex_deg3`, `psfex_deg2`, `fp6_gp8`,
`static_res_deg1`, `static_res_rbf`, `static_res_rbf_fp`) measured in Pillar 1
(`sparse_binaries` and `heldout` levels) and Pillar 2 (real UNIONS MegaCam held-out
DR1-clean stars) into Cail's `narcissus.observe` (`transfer` + `emulated` + `closure`)
pipeline on strictly synthetic mocks.

Quantifies exact `(Delta m, Delta c1, Delta c2, R_gamma, R_sel, R_total,
Delta xi_+ / xi_+, Delta xi_B)` relative to UNIONS's 0.3% (3e-3) multiplicative
and 3e-4 additive shear budgets.

HARD BLINDING WALL: Strictly synthetic mocks + PSF star residuals only. ZERO real
UNIONS galaxy shear, ZERO Euclid Q1.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import treecorr

from narcissus.observe import closure, emulated, transfer

jax.config.update("jax_enable_x64", True)

LADDER_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w14_psf_benchmark_ladder.json")
REAL_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w14_real_megacam_scoring.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w14_observe_closure.json")

UNIONS_M_BUDGET = 3.0e-3   # 0.3% multiplicative shear budget
UNIONS_C_BUDGET = 3.0e-4   # 3e-4 additive shear budget
T_PSF_NOMINAL = 0.31       # arcsec^2 (UNIONS MegaCam median seeing ~0.65")
ALPHA_PSF = 0.03           # nominal UNIONS PSF leakage


def _make_synthetic_galaxy_catalog(
    n: int,
    seed: int,
    *,
    box_deg: float = 4.0,
) -> dict[str, np.ndarray]:
    """Generate a strictly synthetic UNIONS-like galaxy truth catalog with correlated cosmic shear."""
    rng = np.random.default_rng(seed)
    ra = 150.0 + rng.uniform(-0.5 * box_deg, 0.5 * box_deg, size=n)
    dec = 35.0 + rng.uniform(-0.5 * box_deg, 0.5 * box_deg, size=n)
    mag = np.clip(rng.normal(22.6, 0.85, size=n), 20.0, 24.4)
    hlr = np.clip(np.exp(rng.normal(np.log(0.42), 0.32, size=n)), 0.22, 1.20)
    e_int = np.clip(rng.normal(0.0, 0.24, size=(n, 2)), -0.7, 0.7)
    depth = np.full(n, 24.5, dtype=np.float64)

    # Smooth synthetic E-mode cosmic shear field on the 4x4 deg patch (purely synthetic GRF).
    ng = 64
    k_1d = np.fft.fftfreq(ng, d=box_deg / ng)
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")
    k_mag = np.hypot(kx, ky)
    k_safe = np.where(k_mag > 0.0, k_mag, 1.0)
    pk = np.where(k_mag > 0.0, 1.8e-4 * (k_safe / 0.5) ** (-1.3) * np.exp(-(k_safe / 12.0) ** 2), 0.0)
    z_k = (rng.normal(size=(ng, ng)) + 1j * rng.normal(size=(ng, ng))) * np.sqrt(0.5 * pk) * ng
    # E-mode shear in Fourier space: gamma_1 = cos(2 phi) kappa, gamma_2 = sin(2 phi) kappa
    cos2 = np.where(k_mag > 0.0, (kx**2 - ky**2) / np.maximum(k_mag**2, 1e-12), 0.0)
    sin2 = np.where(k_mag > 0.0, (2.0 * kx * ky) / np.maximum(k_mag**2, 1e-12), 0.0)
    g1_grid = np.fft.ifft2(z_k * cos2).real
    g2_grid = np.fft.ifft2(z_k * sin2).real
    # Normalize to realistic UNIONS cosmic shear rms (~0.015 per component)
    g_rms = float(np.sqrt(0.5 * (np.var(g1_grid) + np.var(g2_grid))))
    scale_g = 0.015 / max(g_rms, 1e-12)
    g1_grid *= scale_g
    g2_grid *= scale_g

    ix = np.clip(((ra - (150.0 - 0.5 * box_deg)) / box_deg * ng).astype(np.int64), 0, ng - 1)
    iy = np.clip(((dec - (35.0 - 0.5 * box_deg)) / box_deg * ng).astype(np.int64), 0, ng - 1)
    gamma = np.column_stack([g1_grid[ix, iy], g2_grid[ix, iy]])
    kappa = np.zeros(n, dtype=np.float64)

    return {
        "ra": ra,
        "dec": dec,
        "mag": mag,
        "hlr": hlr,
        "depth": depth,
        "e_int": e_int,
        "gamma": gamma,
        "kappa": kappa,
    }


def _fit_unions_transfer_model(seed: int = 7) -> transfer.TransferModel:
    """Fit a calibrated `narcissus.observe.transfer.TransferModel` on synthetic UNIONS-like data."""
    rng = np.random.default_rng(seed)
    n_tr = 10_000
    cat = _make_synthetic_galaxy_catalog(n_tr, seed=seed + 10)
    mag = cat["mag"]
    hlr = cat["hlr"]
    depth = cat["depth"]
    e_int = cat["e_int"]
    e_psf = rng.normal(0.0, 0.025, size=(n_tr, 2))

    # Realistic UNIONS detection & SNR scaling
    snr_true = 10.0 ** (-0.4 * (mag - depth)) * 10.0 / np.sqrt(1.0 + (hlr / 0.35) ** 2)
    # Ellipticity-dependent detection logit gives realistic R_sel ~ 0.02
    e_sq_0 = np.sum(e_int**2, axis=1)
    logit_det = 2.8 * (np.log10(np.maximum(snr_true, 0.5)) - np.log10(6.5)) - 0.45 * (e_sq_0 - 0.12)
    p_det_true = 1.0 / (1.0 + np.exp(-logit_det))
    detected = rng.uniform(size=n_tr) < p_det_true

    # Measured quantities for detected objects
    mag_obs = mag + rng.normal(0.0, 1.08 / np.maximum(snr_true, 2.0))
    hlr_obs = np.clip(hlr + rng.normal(0.0, 0.04 * (10.0 / np.maximum(snr_true, 3.0))), 0.08, 2.5)
    snr_obs = np.clip(snr_true * np.exp(rng.normal(0.0, 0.08, size=n_tr)), 1.0, 2000.0)

    # Resolution factor R_true = T_gal / (T_gal + T_psf)
    t_gal = 2.0 * hlr**2
    res_fac = t_gal / (t_gal + T_PSF_NOMINAL)
    sigma_e = 0.02 + 0.18 / np.maximum(snr_true, 4.0)
    e_obs = res_fac[:, None] * e_int + ALPHA_PSF * e_psf + rng.normal(0.0, 1.0, size=(n_tr, 2)) * sigma_e[:, None]

    # Paired 2-arm sheared observations (step = 0.01) for fit_shear_response & fit_shear_selection
    step = 0.01
    e_plus = np.zeros((n_tr, 2), dtype=np.float64)
    e_minus = np.zeros((n_tr, 2), dtype=np.float64)
    sel_plus = np.zeros((n_tr, 2), dtype=bool)
    sel_minus = np.zeros((n_tr, 2), dtype=bool)
    u_det = rng.uniform(size=n_tr)
    noise_arm = rng.normal(0.0, 1.0, size=(n_tr, 2)) * sigma_e[:, None]
    for comp in range(2):
        gp = np.zeros((n_tr, 2), dtype=np.float64)
        gm = np.zeros((n_tr, 2), dtype=np.float64)
        gp[:, comp] = +step
        gm[:, comp] = -step
        el_p = np.asarray(transfer.lensed_ellipticity(jnp.asarray(e_int), jnp.asarray(gp)))
        el_m = np.asarray(transfer.lensed_ellipticity(jnp.asarray(e_int), jnp.asarray(gm)))
        eo_p = res_fac[:, None] * el_p + ALPHA_PSF * e_psf + noise_arm
        eo_m = res_fac[:, None] * el_m + ALPHA_PSF * e_psf + noise_arm
        lp = 2.8 * (np.log10(np.maximum(snr_true, 0.5)) - np.log10(6.5)) - 0.45 * (np.sum(el_p**2, axis=1) - 0.12)
        lm = 2.8 * (np.log10(np.maximum(snr_true, 0.5)) - np.log10(6.5)) - 0.45 * (np.sum(el_m**2, axis=1) - 0.12)
        sel_plus[:, comp] = u_det < (1.0 / (1.0 + np.exp(-lp)))
        sel_minus[:, comp] = u_det < (1.0 / (1.0 + np.exp(-lm)))
        e_plus[:, comp] = eo_p[:, comp]
        e_minus[:, comp] = eo_m[:, comp]

    inputs_all = {
        "mag": jnp.asarray(mag),
        "hlr": jnp.asarray(hlr),
        "depth": jnp.asarray(depth),
    }
    inputs_det = {k: v[detected] for k, v in inputs_all.items()}
    outputs_det = {
        "mag": jnp.asarray(mag_obs[detected]),
        "hlr": jnp.asarray(hlr_obs[detected]),
        "snr": jnp.asarray(snr_obs[detected]),
    }

    keys = jax.random.split(jax.random.key(seed + 100), 5)
    det_model = transfer.fit_detection(
        inputs_all,
        jnp.asarray(detected),
        key=keys[0],
        hidden=(32, 32),
        steps=1200,
        batch_size=2048,
        learning_rate=3e-3,
    )
    meas_model = transfer.fit_measurement(
        inputs_det,
        outputs_det,
        key=keys[1],
        n_components=3,
        hidden=(32, 32),
        steps=1200,
        batch_size=2048,
        learning_rate=3e-3,
    )
    shapes_model = transfer.fit_shapes(
        inputs_det,
        jnp.asarray(e_int[detected]),
        jnp.asarray(e_psf[detected]),
        jnp.asarray(e_obs[detected]),
        key=keys[2],
        hidden=(32, 32),
        steps=1200,
        batch_size=2048,
        learning_rate=3e-3,
    )
    both_any = (sel_plus[:, 0] & sel_minus[:, 0]) | (sel_plus[:, 1] & sel_minus[:, 1])
    resp_model = transfer.fit_shear_response(
        {k: v[both_any] for k, v in inputs_all.items()},
        jnp.asarray(e_plus[both_any]),
        jnp.asarray(e_minus[both_any]),
        step=step,
        key=keys[3],
        hidden=(16,),
        steps=1200,
        batch_size=2048,
        learning_rate=3e-3,
    )
    det_model = transfer.fit_shear_selection(
        det_model,
        shapes_model,
        resp_model,
        inputs_all,
        jnp.asarray(e_int),
        jnp.asarray(e_psf),
        jnp.asarray(sel_plus),
        jnp.asarray(sel_minus),
        jnp.asarray(e_plus),
        jnp.asarray(e_minus),
        step=step,
        key=keys[4],
    )
    return transfer.TransferModel(
        detection=det_model,
        measurement=meas_model,
        shapes=shapes_model,
        response=resp_model,
    )


def _tile_psf_residuals_to_sky(
    ra: np.ndarray,
    dec: np.ndarray,
    u_src: np.ndarray,
    v_src: np.ndarray,
    exp_src: np.ndarray,
    dT_src: np.ndarray,
    de1_src: np.ndarray,
    de2_src: np.ndarray,
    *,
    tile_period_arcmin: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tile a 5-exposure coadded focal-plane PSF residual field onto a synthetic sky catalog.

    Maps each galaxy `(ra, dec)` modulo the MegaCam exposure footprint (`tile_period_arcmin`),
    and averages the nearest surviving star-residual samples across all `n_exp` exposures
    (representing a realistic multi-epoch UNIONS coadd where static optics persist while
    per-exposure atmospheric residuals average down as `1/sqrt(n_exp)`).
    """
    from scipy.spatial import cKDTree

    u_gal = ((ra - np.min(ra)) * np.cos(np.deg2rad(np.mean(dec))) * 60.0) % tile_period_arcmin
    v_gal = ((dec - np.min(dec)) * 60.0) % tile_period_arcmin

    u0 = u_src - np.min(u_src)
    v0 = v_src - np.min(v_src)
    u_span = max(float(np.max(u0)), 1.0)
    v_span = max(float(np.max(v0)), 1.0)
    u_s = u0 * (tile_period_arcmin / u_span)
    v_s = v0 * (tile_period_arcmin / v_span)

    exps = np.unique(exp_src)
    dT_acc = np.zeros(len(ra), dtype=np.float64)
    de1_acc = np.zeros(len(ra), dtype=np.float64)
    de2_acc = np.zeros(len(ra), dtype=np.float64)
    for e in exps:
        m = exp_src == e
        tree = cKDTree(np.column_stack([u_s[m], v_s[m]]))
        _, idx = tree.query(np.column_stack([u_gal, v_gal]), k=1)
        dT_acc += dT_src[m][idx]
        de1_acc += de1_src[m][idx]
        de2_acc += de2_src[m][idx]
    n_e = max(len(exps), 1)
    return dT_acc / n_e, de1_acc / n_e, de2_acc / n_e


def _apply_psf_error_to_observed(
    c_hat: dict[str, Any],
    hlr_true: np.ndarray,
    dT_over_T: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    *,
    snr_cut: float = 10.0,
) -> dict[str, np.ndarray]:
    """Propagate PSF model residuals `(dT/T, de1, de2)` into observed galaxy shapes and selection.

    Follows Paulin-Henriksson et al. (2008) exact moment propagation:
      - Multiplicative size bias: e_obs' = e_obs * (1 - (T_psf / T_gal) * (dT_psf / T_psf))
      - Additive ellipticity bias: e_obs' += (T_psf / T_gal) * de_psf
      - Selection perturbation: measured hlr shifts by +0.5 * (T_psf / T_gal) * dT/T * hlr,
        perturbing the UNIONS resolution cut `hlr_meas >= 0.25"`.
    """
    t_gal = 2.0 * np.maximum(hlr_true, 0.15) ** 2
    t_ratio = np.clip(T_PSF_NOMINAL / t_gal, 0.05, 4.0)

    e_base = np.asarray(c_hat["e"], dtype=np.float64)
    w_base = np.asarray(c_hat["weight"], dtype=np.float64)
    hlr_meas = np.asarray(c_hat["hlr"], dtype=np.float64)
    snr_meas = np.asarray(c_hat["snr"], dtype=np.float64)

    e_pert = e_base * (1.0 - t_ratio[:, None] * dT_over_T[:, None]) + t_ratio[:, None] * np.column_stack([de1, de2])
    hlr_pert = hlr_meas * (1.0 + 0.5 * t_ratio * dT_over_T)
    keep = (snr_meas >= snr_cut) & (hlr_pert >= 0.25)
    w_pert = w_base * keep.astype(np.float64)

    out = {k: np.asarray(v, dtype=np.float64) for k, v in c_hat.items()}
    out["e"] = e_pert
    out["hlr"] = hlr_pert
    out["weight"] = w_pert
    return out


def _two_point_closure(
    ra: np.ndarray,
    dec: np.ndarray,
    e_ora: np.ndarray,
    w_ora: np.ndarray,
    e_mod: np.ndarray,
    w_mod: np.ndarray,
    r_tot_ora: float,
    r_tot_mod: float,
) -> dict[str, float]:
    """Compute paired cosmic-shear 2-point closure `(Delta xi_+ / xi_+, Delta xi_B)` via TreeCorr."""
    ok_o = w_ora > 0.0
    ok_m = w_mod > 0.0
    g_ora = e_ora[ok_o] / max(r_tot_ora, 1e-3)
    g_mod = e_mod[ok_m] / max(r_tot_mod, 1e-3)

    cat_o = treecorr.Catalog(ra=ra[ok_o], dec=dec[ok_o], g1=g_ora[:, 0], g2=g_ora[:, 1], w=w_ora[ok_o], ra_units="deg", dec_units="deg")
    cat_m = treecorr.Catalog(ra=ra[ok_m], dec=dec[ok_m], g1=g_mod[:, 0], g2=g_mod[:, 1], w=w_mod[ok_m], ra_units="deg", dec_units="deg")

    gg_o = treecorr.GGCorrelation(min_sep=1.0, max_sep=30.0, nbins=8, sep_units="arcmin", bin_slop=0.1)
    gg_m = treecorr.GGCorrelation(min_sep=1.0, max_sep=30.0, nbins=8, sep_units="arcmin", bin_slop=0.1)
    gg_o.process(cat_o)
    gg_m.process(cat_m)

    # Also compute direct difference field on common selected galaxies for high-precision Delta xi_B
    both = ok_o & ok_m
    dg = (e_mod[both] / max(r_tot_mod, 1e-3)) - (e_ora[both] / max(r_tot_ora, 1e-3))
    cat_d = treecorr.Catalog(ra=ra[both], dec=dec[both], g1=dg[:, 0], g2=dg[:, 1], w=w_ora[both], ra_units="deg", dec_units="deg")
    gg_d = treecorr.GGCorrelation(min_sep=1.0, max_sep=30.0, nbins=8, sep_units="arcmin", bin_slop=0.1)
    gg_d.process(cat_d)

    r_ap = np.geomspace(2.0, 15.0, 5)
    _, _, mx_o, _, _ = gg_o.calculateMapSq(R=r_ap)
    _, _, mx_m, _, _ = gg_m.calculateMapSq(R=r_ap)
    map_d, _, mx_d, _, _ = gg_d.calculateMapSq(R=r_ap)

    xip_o_mean = float(np.mean(gg_o.xip))
    xip_m_mean = float(np.mean(gg_m.xip))
    d_xip_rel = float((xip_m_mean - xip_o_mean) / max(abs(xip_o_mean), 1e-10))
    return {
        "xip_oracle_mean": xip_o_mean,
        "xip_model_mean": xip_m_mean,
        "delta_xip_over_xip": d_xip_rel,
        "delta_xip_abs": float(xip_m_mean - xip_o_mean),
        "delta_xi_B_mapsq_diff": float(np.mean(np.abs(mx_m - mx_o))),
        "resid_field_E_mapsq": float(np.mean(map_d)),
        "resid_field_B_mapsq": float(np.mean(mx_d)),
        "resid_field_B_abs_max": float(np.max(np.abs(mx_d))),
    }


def _evaluate_estimator_closure(
    name: str,
    model: transfer.TransferModel,
    cat: dict[str, np.ndarray],
    cond_base: dict[str, Any],
    latents: dict[str, Any],
    oracle_obs: dict[str, np.ndarray],
    oracle_arms: dict[str, dict[str, np.ndarray]],
    raw_base: dict[str, Any],
    raw_arms: dict[str, dict[str, Any]],
    dT_over_T: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    *,
    shear_step: float = 0.01,
) -> dict[str, Any]:
    del model, cond_base, latents
    hlr_true = cat["hlr"]
    mod_obs = _apply_psf_error_to_observed(raw_base, hlr_true, dT_over_T, de1, de2)
    mod_arms = {
        k: _apply_psf_error_to_observed(raw_arms[k], hlr_true, dT_over_T, de1, de2)
        for k in ("1p", "1m", "2p", "2m")
    }

    rep = closure.closure(
        oracle_obs,
        mod_obs,
        truth=cat,
        oracle_arms=oracle_arms,
        emulated_arms=mod_arms,
        shear_step=shear_step,
        nside=32,
    )
    sr = rep["shear_response"]
    r_ora = float(sr["oracle_R_total"])
    r_mod = float(sr["emulated_R_total"])
    delta_m = float((r_mod - r_ora) / max(abs(r_ora), 1e-6))

    # Additive shear bias (Delta c1, Delta c2) on paired selected galaxies
    w_o = oracle_obs["weight"]
    w_m = mod_obs["weight"]
    ok_o = w_o > 0.0
    ok_m = w_m > 0.0
    g_mean_o = np.sum(oracle_obs["e"][ok_o] * w_o[ok_o, None], axis=0) / (float(w_o[ok_o].sum()) * max(r_ora, 1e-3))
    g_mean_m = np.sum(mod_obs["e"][ok_m] * w_m[ok_m, None], axis=0) / (float(w_m[ok_m].sum()) * max(r_mod, 1e-3))
    dc1 = float(g_mean_m[0] - g_mean_o[0])
    dc2 = float(g_mean_m[1] - g_mean_o[1])
    dc_abs = float(np.hypot(dc1, dc2))

    # Also compute spatially varying additive RMS across galaxies (captures zero-mean spatial leakage)
    both = ok_o & ok_m
    dg_i = (mod_obs["e"][both] / max(r_mod, 1e-3)) - (oracle_obs["e"][both] / max(r_ora, 1e-3))
    dc_spatial_rms = float(np.sqrt(0.5 * np.mean(dg_i[:, 0] ** 2 + dg_i[:, 1] ** 2)))

    tp = _two_point_closure(
        cat["ra"],
        cat["dec"],
        oracle_obs["e"],
        w_o,
        mod_obs["e"],
        w_m,
        r_ora,
        r_mod,
    )

    return {
        "estimator": name,
        "R_gamma_oracle": float(sr["oracle_R"]),
        "R_gamma_model": float(sr["emulated_R"]),
        "R_sel_oracle": float(sr["oracle_R_sel"]),
        "R_sel_model": float(sr["emulated_R_sel"]),
        "R_total_oracle": r_ora,
        "R_total_model": r_mod,
        "delta_m": delta_m,
        "delta_m_pct": float(100.0 * delta_m),
        "pass_m_budget": bool(abs(delta_m) <= UNIONS_M_BUDGET),
        "delta_c1": dc1,
        "delta_c2": dc2,
        "delta_c_norm": dc_abs,
        "delta_c_spatial_rms": dc_spatial_rms,
        "pass_c_budget_mean": bool(dc_abs <= UNIONS_C_BUDGET),
        "completeness_max_abs_diff": float(rep["completeness"]["max_abs_diff"]),
        "two_point": tp,
    }


def main() -> None:
    t0 = time.time()
    print("=== River 1 Wave 14 Pillar 3: End-to-End narcissus.observe Closure ===", flush=True)

    if not LADDER_JSON.exists():
        raise FileNotFoundError(f"Missing Pillar 1 output: {LADDER_JSON}")
    if not REAL_JSON.exists():
        raise FileNotFoundError(f"Missing Pillar 2 output: {REAL_JSON}")

    ladder = json.loads(LADDER_JSON.read_text())
    real_res = json.loads(REAL_JSON.read_text())

    print("1. Fitting UNIONS-calibrated narcissus.observe.transfer.TransferModel...", flush=True)
    model = _fit_unions_transfer_model(seed=42)

    print("2. Observing 24,000 synthetic galaxies + paired 2-arm sheared mocks...", flush=True)
    n_gal = 24_000
    cat = _make_synthetic_galaxy_catalog(n_gal, seed=999, box_deg=4.0)
    rng = np.random.default_rng(1234)
    e_psf_true = rng.normal(0.0, 0.02, size=(n_gal, 2))
    cond_base = {
        "transfer": model,
        "depth": jnp.asarray(cat["depth"]),
        "e_psf": jnp.asarray(e_psf_true),
        "selection": {"mag": (None, jnp.asarray(24.0))},
    }
    latents = emulated.draw_latents(jax.random.key(2026), cond_base, n_gal, dtype=jnp.float64)

    c_jax = {k: jnp.asarray(v) for k, v in cat.items()}
    raw_base = emulated.observe_sampled(c_jax, cond_base, latents)

    shear_step = 0.01
    raw_arms: dict[str, dict[str, Any]] = {}
    for comp, (kp, km) in enumerate((("1p", "1m"), ("2p", "2m"))):
        gp = np.zeros((n_gal, 2), dtype=np.float64)
        gm = np.zeros((n_gal, 2), dtype=np.float64)
        gp[:, comp] = +shear_step
        gm[:, comp] = -shear_step
        raw_arms[kp] = emulated.observe_sampled({**c_jax, "gamma": jnp.asarray(gp)}, cond_base, latents)
        raw_arms[km] = emulated.observe_sampled({**c_jax, "gamma": jnp.asarray(gm)}, cond_base, latents)

    zeros = np.zeros(n_gal, dtype=np.float64)
    oracle_obs = _apply_psf_error_to_observed(raw_base, cat["hlr"], zeros, zeros, zeros)
    oracle_arms = {
        k: _apply_psf_error_to_observed(raw_arms[k], cat["hlr"], zeros, zeros, zeros)
        for k in ("1p", "1m", "2p", "2m")
    }

    out: dict[str, Any] = {
        "meta": {
            "n_galaxies": n_gal,
            "box_deg": 4.0,
            "shear_step": shear_step,
            "unions_m_budget": UNIONS_M_BUDGET,
            "unions_c_budget": UNIONS_C_BUDGET,
        },
        "scenarios": {},
    }

    # Scenario A & B: Spatially correlated surviving PSF residual fields from Pillar 1 (`sparse_binaries` & `heldout`)
    for level in ("sparse_binaries", "heldout"):
        out["scenarios"][f"benchmark_{level}"] = {}
        print(f"--- Scenario: benchmark_{level} ---", flush=True)
        for name, rec in ladder["sample_residuals_for_observe"][level].items():
            dT_g, de1_g, de2_g = _tile_psf_residuals_to_sky(
                cat["ra"],
                cat["dec"],
                np.asarray(rec["u_arcmin"], dtype=np.float64),
                np.asarray(rec["v_arcmin"], dtype=np.float64),
                np.asarray(rec["exp_idx"], dtype=np.int64),
                np.asarray(rec["dT_over_T"], dtype=np.float64),
                np.asarray(rec["de1"], dtype=np.float64),
                np.asarray(rec["de2"], dtype=np.float64),
            )
            res_est = _evaluate_estimator_closure(
                name,
                model,
                cat,
                cond_base,
                latents,
                oracle_obs,
                oracle_arms,
                raw_base,
                raw_arms,
                dT_g,
                de1_g,
                de2_g,
                shear_step=shear_step,
            )
            out["scenarios"][f"benchmark_{level}"][name] = res_est
            print(
                f"  [{name:17s}] dm={res_est['delta_m_pct']:+.4f}% "
                f"|dc|={res_est['delta_c_norm']:.2e} (spatial_rms={res_est['delta_c_spatial_rms']:.2e}) "
                f"dxi+/xi+={res_est['two_point']['delta_xip_over_xip']:+.4f} "
                f"dxi_B={res_est['two_point']['resid_field_B_mapsq']:.2e}",
                flush=True,
            )

    # Scenario C: Real UNIONS MegaCam held-out DR1-clean star residual distributions (Gaussian-field realizations
    # matching the measured mean + spatial RMS + correlation scale from Pillar 2!)
    out["scenarios"]["real_megacam_dr1_heldout"] = {}
    print("--- Scenario: real_megacam_dr1_heldout ---", flush=True)
    # Build a shared unit-variance spatially correlated focal-plane template (correlation length ~3')
    # so all estimators are compared on identical paired sky realizations!
    ng = 64
    k_1d = np.fft.fftfreq(ng, d=4.0 / ng)
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")
    k_mag = np.hypot(kx, ky)
    p_corr = np.where(k_mag > 0.0, np.exp(-((k_mag / 5.0) ** 2)), 0.0)
    rng_f = np.random.default_rng(7777)
    unit_fields = []
    for _ in range(3):
        fk = (rng_f.normal(size=(ng, ng)) + 1j * rng_f.normal(size=(ng, ng))) * np.sqrt(0.5 * p_corr) * ng
        fld = np.fft.ifft2(fk).real
        fld = (fld - np.mean(fld)) / max(float(np.std(fld)), 1e-12)
        unit_fields.append(fld)
    ix = np.clip(((cat["ra"] - 148.0) / 4.0 * ng).astype(np.int64), 0, ng - 1)
    iy = np.clip(((cat["dec"] - 33.0) / 4.0 * ng).astype(np.int64), 0, ng - 1)
    u_t, u_e1, u_e2 = unit_fields[0][ix, iy], unit_fields[1][ix, iy], unit_fields[2][ix, iy]

    # Propagate the spatially coherent 5-exposure coadd PSF residual:
    # static optics (`optics_rms_e`) does not average down across exposures, while
    # per-exposure atmospheric+jitter coherent error averages down as 1/sqrt(N_exp=5);
    # white star measurement noise is excluded from the coherent spatial field.
    n_exp_coadd = 5.0
    for name, rec in real_res["estimators"].items():
        coh_var = max(float(rec["rms_e"]) ** 2 - float(rec["white_rms_e"]) ** 2, 0.0)
        opt_var = float(rec["optics_rms_e"]) ** 2 if np.isfinite(rec["optics_rms_e"]) else 0.0
        atmo_var = max(coh_var - opt_var, 0.0)
        coadd_coh_e = float(np.sqrt(opt_var + atmo_var / n_exp_coadd))
        coadd_dT_rms = float(rec["rms_dT_over_T_direct"]) / float(np.sqrt(n_exp_coadd))

        dT_g = float(rec["mean_dT_over_T"]) + coadd_dT_rms * u_t
        de1_g = float(rec["mean_de1"]) + coadd_coh_e * u_e1
        de2_g = float(rec["mean_de2"]) + coadd_coh_e * u_e2
        res_est = _evaluate_estimator_closure(
            name,
            model,
            cat,
            cond_base,
            latents,
            oracle_obs,
            oracle_arms,
            raw_base,
            raw_arms,
            dT_g,
            de1_g,
            de2_g,
            shear_step=shear_step,
        )
        out["scenarios"]["real_megacam_dr1_heldout"][name] = res_est
        print(
            f"  [{name:17s}] dm={res_est['delta_m_pct']:+.4f}% "
            f"|dc|={res_est['delta_c_norm']:.2e} (spatial_rms={res_est['delta_c_spatial_rms']:.2e}) "
            f"dxi+/xi+={res_est['two_point']['delta_xip_over_xip']:+.4f} "
            f"dxi_B={res_est['two_point']['resid_field_B_mapsq']:.2e}",
            flush=True,
        )

    out["meta"]["elapsed_s"] = float(time.time() - t0)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON} in {out['meta']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
