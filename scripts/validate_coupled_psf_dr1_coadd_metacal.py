#!/usr/bin/env python3
"""River 1 Wave 7 Pillar 2 (Strictly Mock-Only):
Coupled MegaCam Non-Static PSF + Euclid DR1-Calibrated Morphology Coadd `genshear`/Metacal
Calibration Benchmark (5-exposure dithered coadds, 90-deg pair cancellation, exact CRN).

Combines:
  (a) Realistic non-static exposure-level MegaCam PSF residuals using Wave 6's strictly
      disjoint truth (216 nights) vs prior (217 nights) optical templates + smooth
      non-static atmospheric turbulence + empirical `(epoch, N_stars/CCD, FWHM)` pools,
      comparing `exact_psf`, `psfex_deg3`, `static_res_deg1`, and `static_res_rbf`.
  (b) Delta Burst 9's Euclid DR1-calibrated galaxy morphology prior (`S1-S4`, diskier &
      rounder) vs `narcissus`'s baseline parametric morphology prior (matched SNR/noise).

Measures exact coupled `(Delta m, alpha_psf, beta_dpsf, delta_m_size, delta_e_size)` across
seeing strata (`all`, `Q1_sparse`, `sharp_lt055`) and `S1-S4`, and performs an exact 2x2
factorial interaction decomposition quantifying whether PSF interpolation error and Euclid
DR1 morphology prior interact linearly or non-linearly!

HARD BLINDING WALL: Strictly mock image simulations ONLY. ZERO real galaxy shear or cosmology!
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import galsim
import numpy as np
from astropy.time import Time
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection

from narcissus.measure import SmoothSizeSplitSpec
from narcissus.images.psf import (
    CoaddMetacalSummary,
    EpochTemplateBank,
    build_default_megacam_dither,
    calibrate_coupled_coadd_metacal,
    compute_psf_morphology_interaction,
    eval_static_optical_template,
    fit_ccd_poly_psf,
    fit_epoch_template_bank,
    fit_static_template_residual_psf,
    moffat_fwhm_from_T,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
    stack_coadd_galaxy_stamps,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
SPEC_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_spec.json")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

PIXEL_SCALE = 0.187
STAMP_SIZE = 65
PSF_SIZE = 51
PSF_BETA = 3.5
G_TRUE = 0.02
SIGMA_COADD_NMGY = 0.0024

CCD_NX = 2048.0
CCD_NY = 4612.0
CCD_W_ARC = CCD_NX * PIXEL_SCALE
CCD_H_ARC = CCD_NY * PIXEL_SCALE
GAP_X_ARC = 13.1
GAP_Y_ARC = 13.1
PITCH_X = CCD_W_ARC + GAP_X_ARC
PITCH_Y = CCD_H_ARC + GAP_Y_ARC
N_COLS = 10
N_ROWS = 4
N_EXP = 5

STRATA = ("all", "Q1_sparse", "sharp_lt055")
BINS = ("S1", "S2", "S3", "S4")
MORPHS = ("narcissus_baseline", "euclid_dr1")
PSF_METHODS = ("exact_psf", "psfex_deg3", "static_res_deg1", "static_res_rbf")

SEED = 2026121572


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _epoch_from_mjd(mjd: np.ndarray) -> np.ndarray:
    yrs = np.array([int(t[:4]) for t in Time(mjd, format="mjd").iso])
    return np.where(yrs >= 2024, "2024-2025", yrs.astype(str))


def _sky_to_megacam_ccd(u_arc: np.ndarray, v_arc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u0 = u_arc + 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
    v0 = v_arc + 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)
    col = np.floor(u0 / PITCH_X).astype(np.int64)
    row = np.floor(v0 / PITCH_Y).astype(np.int64)
    in_x = u0 - col * PITCH_X
    in_y = v0 - row * PITCH_Y
    valid = (
        (col >= 0) & (col < N_COLS) & (row >= 0) & (row < N_ROWS)
        & (in_x >= 0.0) & (in_x < CCD_W_ARC)
        & (in_y >= 0.0) & (in_y < CCD_H_ARC)
    )
    ccd = np.where(valid, row * N_COLS + col, -1)
    x_px = np.clip(in_x / PIXEL_SCALE + 1.0, 1.0, CCD_NX)
    y_px = np.clip(in_y / PIXEL_SCALE + 1.0, 1.0, CCD_NY)
    return ccd, x_px, y_px, valid


def _eval_smooth_exposure_field(
    u_arc: np.ndarray,
    v_arc: np.ndarray,
    rng: np.random.Generator,
    amp_e: float = 0.0085,
    amp_T: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth non-static exposure-level atmospheric + optical residual field (Wave 6 calibrated)."""
    n_modes = 10
    k_mag = rng.uniform(2.0 * np.pi / 2400.0, 2.0 * np.pi / 240.0, size=n_modes)
    k_ang = rng.uniform(0.0, 2.0 * np.pi, size=n_modes)
    kx = k_mag * np.cos(k_ang)
    ky = k_mag * np.sin(k_ang)
    ph_T = rng.uniform(0.0, 2.0 * np.pi, size=n_modes)
    ph_1 = rng.uniform(0.0, 2.0 * np.pi, size=n_modes)
    ph_2 = rng.uniform(0.0, 2.0 * np.pi, size=n_modes)
    w_k = (k_mag / np.mean(k_mag)) ** (-0.5)
    w_k = w_k / np.sqrt(np.mean(w_k**2)) / np.sqrt(n_modes)
    arg = u_arc[:, None] * kx[None, :] + v_arc[:, None] * ky[None, :]
    dT = amp_T * np.sum(w_k[None, :] * np.cos(arg + ph_T[None, :]), axis=1)
    de1 = amp_e * np.sum(w_k[None, :] * np.cos(arg + ph_1[None, :]), axis=1)
    de2 = amp_e * np.sum(w_k[None, :] * np.cos(arg + ph_2[None, :]), axis=1)
    return dT, de1, de2


def build_disjoint_night_banks_and_pools() -> tuple[EpochTemplateBank, EpochTemplateBank, dict[str, dict[str, np.ndarray]]]:
    """Build Wave 6's strictly disjoint truth (216 nights) vs prior (217 nights) optical template banks."""
    meta = np.load(META_PATH, allow_pickle=True)
    exp_mjd = meta["MJD_OBS"].astype(np.float64)
    exp_night = meta["night"].astype(np.int64)
    exp_nstar = meta["nstar"].astype(np.int64)
    exp_Tmed = meta["T_med"].astype(np.float64)
    exp_fwhm = 2.35482 * np.sqrt(np.maximum(exp_Tmed, 1e-4) / 2.0)
    exp_epoch = _epoch_from_mjd(exp_mjd)
    exp_nccd = exp_nstar / 40.0
    q25 = float(np.percentile(exp_nstar, 25))

    pools = {}
    for sname, m in [
        ("all", np.ones(len(exp_mjd), dtype=bool)),
        ("Q1_sparse", exp_nstar <= q25),
        ("sharp_lt055", exp_fwhm < 0.55),
    ]:
        pools[sname] = {
            "epoch": exp_epoch[m],
            "n_per_ccd": exp_nccd[m],
            "fwhm": exp_fwhm[m],
        }

    s = np.load(STARS_PATH)
    exp_raw = s["exp"].astype(np.int32)
    ccd_raw = s["ccd"].astype(np.int16)
    p1_raw, p2_raw = s["p1"].astype(np.float64), s["p2"].astype(np.float64)
    q1_raw, q2_raw = s["q1"].astype(np.float64), s["q2"].astype(np.float64)
    Tp_raw, dT_raw = s["Tp"].astype(np.float64), s["dT"].astype(np.float64)
    T_raw = Tp_raw / np.clip(1.0 - dT_raw, 0.5, 1.5)
    e1_raw, e2_raw = p1_raw + q1_raw, p2_raw + q2_raw
    ok = (
        np.isfinite(T_raw) & np.isfinite(e1_raw) & np.isfinite(e2_raw)
        & (Tp_raw > 0.02) & (Tp_raw < 1.5) & (np.abs(dT_raw) < 0.35)
        & (np.abs(q1_raw) < 0.25) & (np.abs(q2_raw) < 0.25)
        & (ccd_raw >= 0) & (ccd_raw < 40)
    )
    exp = exp_raw[ok]
    ccd = ccd_raw[ok]
    x = s["x"][ok].astype(np.float64)
    y = s["y"][ok].astype(np.float64)
    T, e1, e2 = T_raw[ok], e1_raw[ok], e2_raw[ok]
    st_night = exp_night[exp]
    st_epoch = exp_epoch[exp]

    uniq_nights = np.unique(st_night)
    truth_nights = set(uniq_nights[0::2].tolist())
    m_tr = np.isin(st_night, list(truth_nights))
    m_pr = ~m_tr
    log(
        f"Disjoint nights: {len(truth_nights)} truth ({int(np.sum(m_tr)):,} stars) vs "
        f"{len(uniq_nights) - len(truth_nights)} prior ({int(np.sum(m_pr)):,} stars)"
    )

    truth_bank = fit_epoch_template_bank(
        exp[m_tr], st_epoch[m_tr], ccd[m_tr], x[m_tr], y[m_tr], T[m_tr], e1[m_tr], e2[m_tr],
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
    )
    prior_bank = fit_epoch_template_bank(
        exp[m_pr], st_epoch[m_pr], ccd[m_pr], x[m_pr], y[m_pr], T[m_pr], e1[m_pr], e2[m_pr],
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
    )
    return truth_bank, prior_bank, pools


def simulate_tile_psf_catalog(
    stratum: str,
    n_pairs_target: int,
    truth_bank: EpochTemplateBank,
    prior_bank: EpochTemplateBank,
    pool: dict[str, np.ndarray],
    seed: int,
) -> dict[str, object]:
    """Generate realistic 5-exposure dithered MegaCam PSF realizations for `n_pairs_target` sky positions."""
    rng = np.random.default_rng(seed)
    dither = build_default_megacam_dither(n_exp=N_EXP)
    dx_arc = np.asarray(dither.offsets_arcsec)[:, 0]
    dy_arc = np.asarray(dither.offsets_arcsec)[:, 1]
    tpl_prior = prior_bank.global_template

    pairs_per_tile = 50
    n_tiles = (n_pairs_target + pairs_per_tile - 1) // pairs_per_tile

    exp_T_true_list, exp_e1_true_list, exp_e2_true_list = [], [], []
    exp_w_list, exp_cov_list = [], []
    coadd_true = [[], [], []]
    coadd_mod = {m: [[], [], []] for m in PSF_METHODS}
    n_clipped = {m: 0 for m in PSF_METHODS}

    for _ in range(n_tiles):
        # Sample oversampled sky positions so we keep exactly pairs_per_tile with >=3 covering exposures
        n_cand = pairs_per_tile * 2
        half_box = 1450.0
        u_gal = rng.uniform(-half_box, half_box, size=n_cand)
        v_gal = rng.uniform(-half_box, half_box, size=n_cand)

        idx_draw = rng.integers(0, len(pool["epoch"]), size=N_EXP)
        exp_epochs = [str(pool["epoch"][i]) for i in idx_draw]
        exp_nccds = np.clip(np.round(pool["n_per_ccd"][idx_draw]).astype(int), 6, 120)
        exp_fwhms = np.clip(pool["fwhm"][idx_draw], 0.42, 1.20)
        exp_Ts = 0.432 * (exp_fwhms ** 2)
        exp_w = (1.0 / exp_Ts) / float(np.sum(1.0 / exp_Ts))

        t_exp_true = np.zeros((n_cand, N_EXP), dtype=np.float64)
        e1_exp_true = np.zeros((n_cand, N_EXP), dtype=np.float64)
        e2_exp_true = np.zeros((n_cand, N_EXP), dtype=np.float64)
        cov_exp = np.zeros((n_cand, N_EXP), dtype=bool)
        pred_exp = {m: np.zeros((n_cand, N_EXP, 3), dtype=np.float64) for m in PSF_METHODS}

        for iexp in range(N_EXP):
            ep = exp_epochs[iexp]
            n_star_ccd = int(exp_nccds[iexp])
            T_med = float(exp_Ts[iexp])
            tpl_truth = truth_bank.get(ep)
            e1_track = float(rng.normal(0.0, 0.022))
            e2_track = float(rng.normal(0.0, 0.022))

            n_stars_tot = 40 * n_star_ccd
            s_ccd = np.repeat(np.arange(40, dtype=np.int64), n_star_ccd)
            s_x = rng.uniform(1.0, CCD_NX, size=n_stars_tot)
            s_y = rng.uniform(1.0, CCD_NY, size=n_stars_tot)
            s_col = s_ccd % N_COLS
            s_row = s_ccd // N_COLS
            s_u = s_col * PITCH_X + (s_x - 1.0) * PIXEL_SCALE - 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
            s_v = s_row * PITCH_Y + (s_y - 1.0) * PIXEL_SCALE - 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)

            gu = u_gal - dx_arc[iexp]
            gv = v_gal - dy_arc[iexp]
            g_ccd, g_x, g_y, g_valid = _sky_to_megacam_ccd(gu, gv)
            cov_exp[:, iexp] = g_valid

            all_u = np.concatenate([s_u, gu[g_valid]])
            all_v = np.concatenate([s_v, gv[g_valid]])
            atm_dT, atm_de1, atm_de2 = _eval_smooth_exposure_field(all_u, all_v, rng)
            s_atm_T, g_atm_T = atm_dT[:n_stars_tot], atm_dT[n_stars_tot:]
            s_atm_1, g_atm_1 = atm_de1[:n_stars_tot], atm_de1[n_stars_tot:]
            s_atm_2, g_atm_2 = atm_de2[:n_stars_tot], atm_de2[n_stars_tot:]

            s_noise_T = rng.normal(0.0, 0.0045 * T_med / 0.16, size=n_stars_tot)
            s_noise_1 = rng.normal(0.0, 0.0055, size=n_stars_tot)
            s_noise_2 = rng.normal(0.0, 0.0055, size=n_stars_tot)

            g_vidx = np.flatnonzero(g_valid)
            g_ccd_v, g_x_v, g_y_v = g_ccd[g_valid], g_x[g_valid], g_y[g_valid]

            for c in range(40):
                mg = g_ccd_v == c
                if not np.any(mg):
                    continue
                ms = s_ccd == c
                x_tr, y_tr = s_x[ms], s_y[ms]
                opt_s = eval_static_optical_template(tpl_truth, c, x_tr, y_tr)
                T_tr = np.clip(T_med + opt_s[:, 0] + s_atm_T[ms] + s_noise_T[ms], 0.04, 1.5)
                e1_tr = e1_track + opt_s[:, 1] + s_atm_1[ms] + s_noise_1[ms]
                e2_tr = e2_track + opt_s[:, 2] + s_atm_2[ms] + s_noise_2[ms]

                x_g, y_g = g_x_v[mg], g_y_v[mg]
                opt_g = eval_static_optical_template(tpl_truth, c, x_g, y_g)
                T_g = np.clip(T_med + opt_g[:, 0] + g_atm_T[mg], 0.04, 1.5)
                e1_g = np.clip(e1_track + opt_g[:, 1] + g_atm_1[mg], -0.35, 0.35)
                e2_g = np.clip(e2_track + opt_g[:, 2] + g_atm_2[mg], -0.35, 0.35)

                g_out = g_vidx[mg]
                t_exp_true[g_out, iexp] = T_g
                e1_exp_true[g_out, iexp] = e1_g
                e2_exp_true[g_out, iexp] = e2_g
                pred_exp["exact_psf"][g_out, iexp] = np.column_stack([T_g, e1_g, e2_g])

                Y_tr = np.column_stack([T_tr, e1_tr, e2_tr])
                f_p3 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=3, ridge=0.0)
                pred_exp["psfex_deg3"][g_out, iexp] = predict_ccd_poly_psf(f_p3, x_g, y_g)

                f_s1 = fit_static_template_residual_psf(
                    c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl_prior, method="poly", degree=1, ridge=1e-2
                )
                s1_T, s1_1, s1_2 = predict_static_template_residual_psf(f_s1, tpl_prior, x_g, y_g)
                pred_exp["static_res_deg1"][g_out, iexp] = np.column_stack([s1_T, s1_1, s1_2])

                f_sr = fit_static_template_residual_psf(
                    c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl_prior,
                    method="rbf", rbf_length_scale_px=1200.0, rbf_noise_var=0.05,
                )
                sr_T, sr_1, sr_2 = predict_static_template_residual_psf(f_sr, tpl_prior, x_g, y_g)
                pred_exp["static_res_rbf"][g_out, iexp] = np.column_stack([sr_T, sr_1, sr_2])

        good = np.flatnonzero(cov_exp.sum(axis=1) >= 3)[:pairs_per_tile]
        if len(good) == 0:
            continue

        w_mat = np.where(cov_exp[good], exp_w[None, :], 0.0)
        w_mat /= np.sum(w_mat, axis=1, keepdims=True)
        T_c_true = np.sum(w_mat * t_exp_true[good], axis=1)
        wt_true = w_mat * t_exp_true[good]
        wt_true /= np.sum(wt_true, axis=1, keepdims=True)
        e1_c_true = np.sum(wt_true * e1_exp_true[good], axis=1)
        e2_c_true = np.sum(wt_true * e2_exp_true[good], axis=1)

        exp_T_true_list.append(t_exp_true[good])
        exp_e1_true_list.append(e1_exp_true[good])
        exp_e2_true_list.append(e2_exp_true[good])
        exp_w_list.append(np.broadcast_to(exp_w[None, :], (len(good), N_EXP)).copy())
        exp_cov_list.append(cov_exp[good])
        coadd_true[0].append(T_c_true)
        coadd_true[1].append(e1_c_true)
        coadd_true[2].append(e2_c_true)

        for m in PSF_METHODS:
            p = pred_exp[m][good]
            T_c = np.sum(w_mat * p[:, :, 0], axis=1)
            T_k_pos = np.clip(np.where(np.isfinite(p[:, :, 0]), p[:, :, 0], t_exp_true[good]), 0.04, 1.5)
            wt_m = w_mat * T_k_pos
            wt_m /= np.sum(wt_m, axis=1, keepdims=True)
            e1_c = np.sum(wt_m * p[:, :, 1], axis=1)
            e2_c = np.sum(wt_m * p[:, :, 2], axis=1)
            # Track Runge blowup clipping (for physical Moffat stamp rendering)
            emag = np.hypot(e1_c, e2_c)
            clipped = (T_c < 0.05) | (T_c > 1.2) | (emag > 0.40) | (~np.isfinite(T_c)) | (~np.isfinite(emag))
            n_clipped[m] += int(np.sum(clipped))
            T_c = np.clip(np.where(np.isfinite(T_c), T_c, T_c_true), 0.05, 1.2)
            sc = np.where(emag > 0.40, 0.40 / np.maximum(emag, 1e-12), 1.0)
            e1_c = np.where(np.isfinite(e1_c), e1_c * sc, 0.0)
            e2_c = np.where(np.isfinite(e2_c), e2_c * sc, 0.0)
            coadd_mod[m][0].append(T_c)
            coadd_mod[m][1].append(e1_c)
            coadd_mod[m][2].append(e2_c)

    sl = slice(0, n_pairs_target)
    T_t = np.concatenate(coadd_true[0])[sl]
    e1_t = np.concatenate(coadd_true[1])[sl]
    e2_t = np.concatenate(coadd_true[2])[sl]
    n_tot = len(T_t)

    psf_stats = {}
    mod_out = {}
    for m in PSF_METHODS:
        mT = np.concatenate(coadd_mod[m][0])[sl]
        me1 = np.concatenate(coadd_mod[m][1])[sl]
        me2 = np.concatenate(coadd_mod[m][2])[sl]
        mod_out[m] = {"T": mT, "e1": me1, "e2": me2}
        dT_f = (T_t - mT) / np.maximum(T_t, 1e-4)
        de1, de2 = e1_t - me1, e2_t - me2
        psf_stats[m] = {
            "rms_dT_frac": float(np.sqrt(np.mean(dT_f ** 2))),
            "rms_de": float(np.sqrt(np.mean(de1 ** 2 + de2 ** 2))),
            "mean_dT_frac": float(np.mean(dT_f)),
            "frac_clipped": float(n_clipped[m] / max(n_tot, 1)),
        }

    return {
        "n_pairs": int(n_tot),
        "exp_T_true": np.concatenate(exp_T_true_list, axis=0)[sl],
        "exp_e1_true": np.concatenate(exp_e1_true_list, axis=0)[sl],
        "exp_e2_true": np.concatenate(exp_e2_true_list, axis=0)[sl],
        "exp_w": np.concatenate(exp_w_list, axis=0)[sl],
        "exp_cov": np.concatenate(exp_cov_list, axis=0)[sl],
        "coadd_true": {"T": T_t, "e1": e1_t, "e2": e2_t},
        "coadd_mod": mod_out,
        "psf_residual_stats": psf_stats,
    }


def build_matched_morph_targets(
    burst9_data: dict[str, np.ndarray],
    bin_name: str,
    n_pairs: int,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Build exact-CRN paired galaxy catalogs for `narcissus_baseline` vs `euclid_dr1` in one S-bin."""
    rng = np.random.default_rng(seed)
    # Shared random orientations, subpixel offsets, and UNIONS SNR across both morphology priors
    phi = rng.uniform(0.0, np.pi, size=n_pairs)
    dx_half = rng.uniform(-0.5, 0.5, size=n_pairs)
    dy_half = rng.uniform(-0.5, 0.5, size=n_pairs)
    snr_pool = np.asarray(burst9_data[f"dr1_{bin_name}_snr"], dtype=np.float64)
    snr_pool = snr_pool[np.isfinite(snr_pool) & (snr_pool >= 12.0) & (snr_pool <= 350.0)]
    snr_draw = rng.choice(snr_pool, size=n_pairs, replace=len(snr_pool) < n_pairs)

    out = {}
    for morph, prefix in (("narcissus_baseline", "narc"), ("euclid_dr1", "dr1")):
        hlr_p = np.asarray(burst9_data[f"{prefix}_{bin_name}_hlr"], dtype=np.float64)
        n_p = np.asarray(burst9_data[f"{prefix}_{bin_name}_n"], dtype=np.float64)
        e_p = np.asarray(burst9_data[f"{prefix}_{bin_name}_e"], dtype=np.float64)
        ok = np.isfinite(hlr_p) & (hlr_p >= 0.08) & (hlr_p <= 1.8) & np.isfinite(n_p) & np.isfinite(e_p)
        idx = rng.choice(np.flatnonzero(ok), size=n_pairs, replace=int(np.sum(ok)) < n_pairs)
        hlr = np.clip(hlr_p[idx], 0.10, 1.50)
        sersic_n = np.clip(n_p[idx], 0.50, 4.00)
        e_abs = np.clip(e_p[idx], 0.0, 0.70)
        e1_0 = e_abs * np.cos(2.0 * phi)
        e2_0 = e_abs * np.sin(2.0 * phi)

        # Convert target SNR to flux in nMgy matching SIGMA_COADD_NMGY
        sig_gal = hlr / 1.18
        n_eff_pix = 4.0 * np.pi * (sig_gal**2 + 0.30**2) / (PIXEL_SCALE**2)
        flux = snr_draw * SIGMA_COADD_NMGY * np.sqrt(n_eff_pix)

        out[morph] = {
            "flux": np.concatenate([flux, flux]).astype(np.float64),
            "hlr": np.concatenate([hlr, hlr]).astype(np.float64),
            "sersic_n": np.concatenate([sersic_n, sersic_n]).astype(np.float64),
            "e1": np.concatenate([e1_0, -e1_0]).astype(np.float64),
            "e2": np.concatenate([e2_0, -e2_0]).astype(np.float64),
            "pair_id": np.concatenate([np.arange(n_pairs), np.arange(n_pairs)]).astype(np.int64),
            "dx_sub": np.concatenate([dx_half, -dy_half]).astype(np.float64),
            "dy_sub": np.concatenate([dy_half, dx_half]).astype(np.float64),
        }
    return out


def _render_coadd_gal_chunk(args: tuple) -> tuple[int, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    start_idx, n_pairs, t_chunk, exp_T, exp_e1, exp_e2, exp_w, exp_cov, g_app, noise_seed_offset = args
    n_c = len(t_chunk["flux"])
    stamps = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    for i in range(n_c):
        pid = int(t_chunk["pair_id"][i])
        is_rot90 = (start_idx + i) >= n_pairs
        gal = galsim.Sersic(
            n=float(t_chunk["sersic_n"][i]),
            half_light_radius=float(t_chunk["hlr"][i]),
            flux=float(t_chunk["flux"][i]),
            trunc=4.5 * float(t_chunk["hlr"][i]),
        ).shear(g1=float(t_chunk["e1"][i]), g2=float(t_chunk["e2"][i])).shear(g1=float(g_app), g2=0.0)
        gal = gal.shift(float(t_chunk["dx_sub"][i]) * PIXEL_SCALE, float(t_chunk["dy_sub"][i]) * PIXEL_SCALE)

        cov = exp_cov[pid]
        w_vec = exp_w[pid]
        w_cov = np.where(cov, w_vec, 0.0)
        w_cov /= float(np.sum(w_cov))
        sigma_exp = SIGMA_COADD_NMGY / float(np.sqrt(np.sum(w_cov**2)))

        exp_ims = np.zeros((N_EXP, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
        for k in range(N_EXP):
            if not cov[k]:
                continue
            fwhm_k = moffat_fwhm_from_T(float(exp_T[pid, k]), beta=PSF_BETA)
            psf_k = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_k).shear(
                g1=float(exp_e1[pid, k]), g2=float(exp_e2[pid, k])
            )
            im_k = galsim.Convolve(gal, psf_k).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE
            ).array.astype(np.float64)
            rng_n = np.random.default_rng(noise_seed_offset + pid * 7919 + k * 997)
            noise_k = rng_n.normal(0.0, sigma_exp, size=im_k.shape)
            if is_rot90:
                noise_k = np.rot90(noise_k)
            exp_ims[k] = im_k + noise_k

        stamps[i] = stack_coadd_galaxy_stamps(exp_ims, w_vec, coverage=cov, pixel_scale=PIXEL_SCALE).astype(np.float32)

    return start_idx, stamps


def _render_psf_chunk(args: tuple) -> tuple[int, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    start_idx, T_arr, e1_arr, e2_arr = args
    n_c = len(T_arr)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    for i in range(n_c):
        fwhm = moffat_fwhm_from_T(float(T_arr[i]), beta=PSF_BETA)
        p = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm).shear(g1=float(e1_arr[i]), g2=float(e2_arr[i]))
        im = p.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
        im /= float(im.sum())
        psfs[i] = im.astype(np.float32)
    return start_idx, psfs


def render_psf_stamps_parallel(T_pair: np.ndarray, e1_pair: np.ndarray, e2_pair: np.ndarray, n_workers: int) -> np.ndarray:
    """Render `(n_pairs, PSF_SIZE, PSF_SIZE)` coadd PSF stamps and tile 2x for 90-deg pairs."""
    n_p = len(T_pair)
    chunk = max(1, (n_p + n_workers - 1) // n_workers)
    tasks = [(s0, T_pair[s0:min(n_p, s0 + chunk)], e1_pair[s0:min(n_p, s0 + chunk)], e2_pair[s0:min(n_p, s0 + chunk)])
             for s0 in range(0, n_p, chunk)]
    out_p = np.empty((n_p, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, arr in ex.map(_render_psf_chunk, tasks):
            out_p[s0:s0 + len(arr)] = arr
    return np.concatenate([out_p, out_p], axis=0)


def render_coadd_galaxies_parallel(
    targets: dict[str, np.ndarray],
    psf_cat: dict[str, object],
    g_app: float,
    noise_seed_offset: int,
    n_workers: int,
) -> np.ndarray:
    n_obj = len(targets["flux"])
    n_pairs = n_obj // 2
    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        t_chunk = {k: v[s0:s1] for k, v in targets.items()}
        tasks.append((
            s0, n_pairs, t_chunk,
            psf_cat["exp_T_true"], psf_cat["exp_e1_true"], psf_cat["exp_e2_true"],
            psf_cat["exp_w"], psf_cat["exp_cov"], g_app, noise_seed_offset,
        ))
    out = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, arr in ex.map(_render_coadd_gal_chunk, tasks):
            out[s0:s0 + len(arr)] = arr
    return out


def measure_genshear_halves(
    stamps: np.ndarray,
    psfs: np.ndarray,
    targets: dict[str, np.ndarray],
    spec: SmoothSizeSplitSpec,
) -> dict[str, dict[str, np.ndarray]]:
    n_obj = len(stamps)
    mks = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    jacs = np.broadcast_to(
        np.array([[PIXEL_SCALE, 0.0], [0.0, PIXEL_SCALE]], dtype=np.float64)[None, :, :], (n_obj, 2, 2)
    ).copy()
    sigs = np.full(n_obj, SIGMA_COADD_NMGY, dtype=np.float64)
    half = (STAMP_SIZE - 1) / 2.0
    cens = np.column_stack([half + targets["dy_sub"], half + targets["dx_sub"]])
    batch = StampBatch(
        images=stamps.astype(np.float32),
        masks=mks,
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigs,
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=np.uint64(70000) + np.arange(n_obj, dtype=np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    out = {}
    for name, (t_lo, t_hi) in [
        ("all", (spec.t_min, spec.t_max)),
        ("small", (spec.t_min, spec.t_split)),
        ("large", (spec.t_split, spec.t_max)),
    ]:
        sel = GsSelection(snr=(spec.snr_min, spec.snr_max), size=(t_lo, t_hi), delta=spec.delta_size)
        cfg = GsConfig(estimator=spec.estimator, selection=sel, batch_size=256, epoch_budget=512)
        est = gs_measure(batch, cfg)
        out[name] = {
            "e1": np.asarray(est.e[:, 0], dtype=np.float64),
            "e2": np.asarray(est.e[:, 1], dtype=np.float64),
            "w": np.asarray(est.w, dtype=np.float64),
            "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
            "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
            "flags": np.asarray(est.flags, dtype=np.int32),
        }
    return out


def _strip_jk(summary: CoaddMetacalSummary) -> dict[str, object]:
    d = asdict(summary)
    for k in ("jk_m_all", "jk_alpha_psf", "jk_delta_m_size", "jk_delta_e_size"):
        d.pop(k, None)
    return d


def run_stratum(stratum: str, n_pairs_per_bin: int, n_workers: int) -> dict[str, object]:
    t0 = time.time()
    log(f"=== Running stratum={stratum} (n_pairs_per_bin={n_pairs_per_bin}, workers={n_workers}) ===")
    spec = SmoothSizeSplitSpec.from_dict(json.loads(SPEC_JSON.read_text()))
    truth_bank, prior_bank, pools = build_disjoint_night_banks_and_pools()
    burst9 = dict(np.load(BURST9_NPZ))

    # Simulate one shared 5-exp MegaCam PSF realization pool of (4 * n_pairs_per_bin) pairs for this stratum
    stratum_idx = STRATA.index(stratum)
    psf_cat_full = simulate_tile_psf_catalog(
        stratum, len(BINS) * n_pairs_per_bin, truth_bank, prior_bank, pools[stratum],
        seed=SEED + stratum_idx * 10000,
    )
    log(f"PSF residuals [{stratum}]: {psf_cat_full['psf_residual_stats']}")

    # Pre-render coadd PSF stamps for all 4 methods across all bins
    psf_stamps_all: dict[str, list[np.ndarray]] = {m: [] for m in PSF_METHODS}
    for bi in range(len(BINS)):
        sl = slice(bi * n_pairs_per_bin, (bi + 1) * n_pairs_per_bin)
        for m in PSF_METHODS:
            cm = psf_cat_full["coadd_mod"][m]
            psf_stamps_all[m].append(
                render_psf_stamps_parallel(cm["T"][sl], cm["e1"][sl], cm["e2"][sl], n_workers)
            )

    bin_results: dict[str, dict[str, object]] = {}
    # Also accumulate raw genshear outputs across S1-S4 for exact pooled calibration & interaction
    pooled_gs: dict[tuple[str, str, str], list[dict[str, dict[str, np.ndarray]]]] = {
        (morph, m, arm): [] for morph in MORPHS for m in PSF_METHODS for arm in ("pos", "neg")
    }
    pooled_pid = []
    pooled_ep1, pooled_ep2 = [], []
    pooled_dep1 = {m: [] for m in PSF_METHODS}
    pooled_dep2 = {m: [] for m in PSF_METHODS}

    for bi, bname in enumerate(BINS):
        tb = time.time()
        sl = slice(bi * n_pairs_per_bin, (bi + 1) * n_pairs_per_bin)
        psf_bin = {
            "exp_T_true": psf_cat_full["exp_T_true"][sl],
            "exp_e1_true": psf_cat_full["exp_e1_true"][sl],
            "exp_e2_true": psf_cat_full["exp_e2_true"][sl],
            "exp_w": psf_cat_full["exp_w"][sl],
            "exp_cov": psf_cat_full["exp_cov"][sl],
        }
        e1_t_bin = np.concatenate([psf_cat_full["coadd_true"]["e1"][sl], psf_cat_full["coadd_true"]["e1"][sl]])
        e2_t_bin = np.concatenate([psf_cat_full["coadd_true"]["e2"][sl], psf_cat_full["coadd_true"]["e2"][sl]])
        pooled_ep1.append(e1_t_bin)
        pooled_ep2.append(e2_t_bin)

        targets_pair = build_matched_morph_targets(
            burst9, bname, n_pairs_per_bin, seed=SEED + stratum_idx * 10000 + bi * 100 + 7
        )
        pid_global = targets_pair["euclid_dr1"]["pair_id"] + bi * n_pairs_per_bin
        pooled_pid.append(pid_global)

        summaries: dict[str, dict[str, CoaddMetacalSummary]] = {morph: {} for morph in MORPHS}
        for morph in MORPHS:
            targ = targets_pair[morph]
            nseed = 500000 + stratum_idx * 100000 + bi * 10000
            st_pos = render_coadd_galaxies_parallel(targ, psf_bin, +G_TRUE, nseed, n_workers)
            st_neg = render_coadd_galaxies_parallel(targ, psf_bin, -G_TRUE, nseed, n_workers)

            for m in PSF_METHODS:
                psfs_m = psf_stamps_all[m][bi]
                gs_pos = measure_genshear_halves(st_pos, psfs_m, targ, spec)
                gs_neg = measure_genshear_halves(st_neg, psfs_m, targ, spec)
                pooled_gs[(morph, m, "pos")].append(gs_pos)
                pooled_gs[(morph, m, "neg")].append(gs_neg)

                cm = psf_cat_full["coadd_mod"][m]
                de1_m = np.concatenate([
                    psf_cat_full["coadd_true"]["e1"][sl] - cm["e1"][sl],
                    psf_cat_full["coadd_true"]["e1"][sl] - cm["e1"][sl],
                ])
                de2_m = np.concatenate([
                    psf_cat_full["coadd_true"]["e2"][sl] - cm["e2"][sl],
                    psf_cat_full["coadd_true"]["e2"][sl] - cm["e2"][sl],
                ])
                if morph == MORPHS[0]:
                    pooled_dep1[m].append(de1_m)
                    pooled_dep2[m].append(de2_m)

                summaries[morph][m] = calibrate_coupled_coadd_metacal(
                    gs_pos, gs_neg, targ["pair_id"],
                    e1_psf_true=e1_t_bin, e2_psf_true=e2_t_bin,
                    de1_psf=de1_m, de2_psf=de2_m,
                    g_true=G_TRUE, n_jackknife=20,
                )

        interactions = {}
        for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf"):
            inter = compute_psf_morphology_interaction(
                summaries["narcissus_baseline"]["exact_psf"],
                summaries["narcissus_baseline"][m],
                summaries["euclid_dr1"]["exact_psf"],
                summaries["euclid_dr1"][m],
            )
            interactions[m] = asdict(inter)

        bin_results[bname] = {
            "cells": {morph: {m: _strip_jk(summaries[morph][m]) for m in PSF_METHODS} for morph in MORPHS},
            "interactions": interactions,
        }
        log(
            f"  [{stratum} {bname}] ({time.time() - tb:.1f}s) | "
            f"exact m: base={summaries['narcissus_baseline']['exact_psf'].m_all:+.4f}, "
            f"dr1={summaries['euclid_dr1']['exact_psf'].m_all:+.4f} | "
            f"psfex_deg3 Δm_int={interactions['psfex_deg3']['delta_m_interaction']:+.4f}±"
            f"{interactions['psfex_deg3']['delta_m_interaction_err']:.4f} "
            f"(z={interactions['psfex_deg3']['z_m_interaction']:+.2f}σ) | "
            f"rbf Δm_int={interactions['static_res_rbf']['delta_m_interaction']:+.4f}±"
            f"{interactions['static_res_rbf']['delta_m_interaction_err']:.4f}"
        )

    # Pooled S1-S4 calibration & 2x2 factorial interaction
    pid_all = np.concatenate(pooled_pid)
    ep1_all = np.concatenate(pooled_ep1)
    ep2_all = np.concatenate(pooled_ep2)
    pooled_summaries: dict[str, dict[str, CoaddMetacalSummary]] = {morph: {} for morph in MORPHS}
    for morph in MORPHS:
        for m in PSF_METHODS:
            def _concat_gs(arm: str) -> dict[str, dict[str, np.ndarray]]:
                lst = pooled_gs[(morph, m, arm)]
                return {
                    h: {k: np.concatenate([d[h][k] for d in lst]) for k in lst[0][h]}
                    for h in ("all", "small", "large")
                }

            pooled_summaries[morph][m] = calibrate_coupled_coadd_metacal(
                _concat_gs("pos"), _concat_gs("neg"), pid_all,
                e1_psf_true=ep1_all, e2_psf_true=ep2_all,
                de1_psf=np.concatenate(pooled_dep1[m]), de2_psf=np.concatenate(pooled_dep2[m]),
                g_true=G_TRUE, n_jackknife=20,
            )

    pooled_interactions = {}
    for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf"):
        inter = compute_psf_morphology_interaction(
            pooled_summaries["narcissus_baseline"]["exact_psf"],
            pooled_summaries["narcissus_baseline"][m],
            pooled_summaries["euclid_dr1"]["exact_psf"],
            pooled_summaries["euclid_dr1"][m],
        )
        pooled_interactions[m] = asdict(inter)
        log(
            f"  [POOLED {stratum} S1-S4 | {m}] "
            f"Δm_psf(base)={inter.delta_m_psf_base:+.4f}±{inter.delta_m_psf_base_err:.4f}, "
            f"Δm_psf(DR1)={inter.delta_m_psf_dr1:+.4f}±{inter.delta_m_psf_dr1_err:.4f}, "
            f"Δm_morph(exact)={inter.delta_m_morph_exact:+.4f}±{inter.delta_m_morph_exact_err:.4f}, "
            f"Δm_int={inter.delta_m_interaction:+.4f}±{inter.delta_m_interaction_err:.4f} ({inter.z_m_interaction:+.2f}σ)"
        )

    return {
        "stratum": stratum,
        "n_pairs_per_bin": int(n_pairs_per_bin),
        "n_pairs_pooled": int(len(BINS) * n_pairs_per_bin),
        "n_galaxies_per_arm_pooled": int(2 * len(BINS) * n_pairs_per_bin),
        "psf_residual_stats": psf_cat_full["psf_residual_stats"],
        "bins": bin_results,
        "pooled_S1_S4": {
            "cells": {morph: {m: _strip_jk(pooled_summaries[morph][m]) for m in PSF_METHODS} for morph in MORPHS},
            "interactions": pooled_interactions,
        },
        "runtime_s": float(time.time() - t0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stratum", choices=list(STRATA) + ["all_strata"], required=True)
    parser.add_argument("--n-pairs-per-bin", type=int, default=400)
    args = parser.parse_args()

    n_workers = min(16, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))))
    if args.stratum == "all_strata":
        combined = {"strata": {}}
        for st in STRATA:
            combined["strata"][st] = run_stratum(st, args.n_pairs_per_bin, n_workers)
        out_path = OUT_DIR / "r1_w7_coupled_psf_dr1_coadd_metacal.json"
        out_path.write_text(json.dumps(combined, indent=2) + "\n")
        log(f"Wrote combined results -> {out_path}")
    else:
        res = run_stratum(args.stratum, args.n_pairs_per_bin, n_workers)
        out_path = OUT_DIR / f"r1_w7_coupled_psf_dr1_coadd_metacal_{args.stratum}.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        log(f"Wrote stratum results -> {out_path}")


if __name__ == "__main__":
    main()
