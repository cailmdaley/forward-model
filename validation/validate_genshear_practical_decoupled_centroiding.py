#!/usr/bin/env python3
"""River 1 Wave 11: Practical UNIONS v2.2+ Decoupled Centroiding Benchmark
(Recipe A: Split-Exposure / Cross-Coadd; Recipe B: Independent-Band / Euclid VIS)
for `genshear` (`gs_0.4_smooth`).

Extends River 1 Wave 10 (`0a23bb9`) on the identical 20-tile real-sky noise-replaced
uberseg Balrog suite (90-deg CRN + `+-e_PSF` sign-flip + `+-g` shear pairs, strictly
Euclid DR1-only morphology `S1-S4`, `static_res_rbf` PSF model) to quantify:
  - exact PSF leakage `alpha_PSF` (`alpha_same + alpha_sel`),
  - multiplicative shear calibration `m`, shape noise `sigma_e_eff`, and `FoM`
    retention relative to full-coadd coupled `gs_0.4_smooth` and `mcal_0.707`,
  - centroid RMS `cen_rms` (px and arcsec), and
  - propagated star-only MegaCam coadd `dxi_+/xi_+` (`theta >= 3'`) budget.

HARD BLINDING WALL: Strictly injected-mock Balrog galaxies on real UNIONS sky
stamps + real PSF stars ONLY. ZERO real galaxy shear (`e1, e2`) or cosmology!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import time

from astropy.io import fits
from astropy.time import Time
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np

from narcissus.images.psf import (
    PsfLeakageSummary,
    RealSkyBalrogSummary,
    build_default_megacam_dither,
    build_uberseg_mask,
    calibrate_genshear_real_sky,
    calibrate_metacal_real_sky,
    combine_cross_coadd_genshear,
    compute_balrog_arm_delta,
    compute_psf_leakage_delta,
    compute_psf_leakage_xi_budget,
    eval_static_optical_template,
    fit_epoch_template_bank,
    fit_static_template_residual_psf,
    measure_psf_leakage_genshear_paired,
    measure_psf_leakage_metacal_paired,
    measure_windowed_centroid,
    moffat_fwhm_from_T,
    predict_static_template_residual_psf,
    simulate_external_band_centroid,
    split_coadd_background_orthogonal,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
W6_REAL_COADD_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w6_epoch_template_and_real_coadd.json")
W10_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w10_genshear_psf_leakage_summary.json")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5

CCD_NX = 2048.0
CCD_NY = 4612.0
PIXEL_SCALE_NOMINAL = 0.18577
CCD_W_ARC = CCD_NX * PIXEL_SCALE_NOMINAL
CCD_H_ARC = CCD_NY * PIXEL_SCALE_NOMINAL
GAP_X_ARC = 13.1
GAP_Y_ARC = 13.1
PITCH_X = CCD_W_ARC + GAP_X_ARC
PITCH_Y = CCD_H_ARC + GAP_Y_ARC
N_COLS = 10
N_ROWS = 4
N_EXP = 5

BINS = ("S1", "S2", "S3", "S4")
SEED = 2026121610  # Identical to Wave 10 for exact tile/galaxy/sky/PSF CRN parity
PAIRS_PER_BIN_TILE = 100  # 20 tiles x 100 pairs/bin = 2,000 pairs/bin = 8,000 pairs = 16,000 gals/arm
G_TRUE = 0.02

# Recipe B independent-band grid: (name, snr_ratio, astrom_sigma_arcsec)
EXT_BAND_CONFIGS: tuple[tuple[str, float, float], ...] = (
    ("ext_snr1p0_ast0p00", 1.0, 0.00),
    ("ext_snr1p0_ast0p02", 1.0, 0.02),
    ("ext_snr1p0_ast0p05", 1.0, 0.05),
    ("ext_snr1p0_ast0p10", 1.0, 0.10),
    ("ext_snr0p5_ast0p05", 0.5, 0.05),
    ("ext_snr2p0_ast0p05", 2.0, 0.05),
    ("ext_snr5p0_ast0p02", 5.0, 0.02),
    ("ext_snr5p0_ast0p05", 5.0, 0.05),
)

SUITES = ("full_and_ext", "split_2_3", "split_2_2", "split_1_4")


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def select_diverse_unions_tiles(
    tile_dir: Path = TILE_DIR,
    n_tiles: int = 20,
    min_yyy: int = 292,
) -> list[dict[str, object]]:
    """Select N diverse real UNIONS CFIS tiles from northern high-Dec footprint."""
    candidates = []
    for tf in sorted(tile_dir.glob("CFIS.*.r.fits")):
        parts = tf.name.split(".")
        if len(parts) < 5:
            continue
        try:
            yyy = int(parts[2])
        except ValueError:
            continue
        if yyy < min_yyy:
            continue
        try:
            hdr = fits.getheader(tf)
            iq = float(hdr.get("IQFINAL", np.nan))
            ra = float(hdr["CRVAL1"])
            dec = float(hdr["CRVAL2"])
            gain = float(hdr.get("GAIN", 60.0))
            sat = float(hdr.get("SATURATE", 9000.0))
            cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
            cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
            px_scale = float(np.sqrt(cd11 * cd22) * 3600.0)
            n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (np.isfinite(iq) and 0.45 <= iq <= 1.05 and n1 >= 9000 and n2 >= 9000):
            continue
        candidates.append({
            "tile_id": f"{parts[1]}.{parts[2]}",
            "path": str(tf),
            "ra": ra,
            "dec": dec,
            "iqfinal": iq,
            "gain": gain,
            "saturate": sat,
            "pixel_scale": px_scale,
            "naxis1": n1,
            "naxis2": n2,
        })

    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    if len(candidates) <= n_tiles:
        selected = candidates
    else:
        idx = np.linspace(0, len(candidates) - 1, n_tiles, dtype=int)
        selected = [candidates[i] for i in idx]

    for info in selected:
        with fits.open(info["path"], memmap=True) as hdul:
            sub = np.asarray(hdul[0].data[3500:6500:3, 3500:6500:3], dtype=np.float64)
        ok = np.isfinite(sub) & (sub != 0.0) & (sub < info["saturate"])
        med = float(np.median(sub[ok]))
        mad = float(1.4826 * np.median(np.abs(sub[ok] - med)))
        info["sky_med_adu"] = med
        info["sigma_sky_adu"] = max(mad, 0.5)
    return selected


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
    x_px = np.clip(in_x / PIXEL_SCALE_NOMINAL + 1.0, 1.0, CCD_NX)
    y_px = np.clip(in_y / PIXEL_SCALE_NOMINAL + 1.0, 1.0, CCD_NY)
    return ccd, x_px, y_px, valid


def _eval_smooth_exposure_field(
    u_arc: np.ndarray,
    v_arc: np.ndarray,
    rng: np.random.Generator,
    amp_e: float = 0.0085,
    amp_T: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def build_disjoint_psf_banks() -> tuple[object, object, dict[str, np.ndarray]]:
    """Build Wave 6/7 strictly night-disjoint truth vs prior 40-CCD MegaCam optical templates."""
    meta = np.load(META_PATH, allow_pickle=True)
    exp_mjd = meta["MJD_OBS"].astype(np.float64)
    exp_night = meta["night"].astype(np.int64)
    exp_nstar = meta["nstar"].astype(np.int64)
    exp_epoch = _epoch_from_mjd(exp_mjd)
    pool = {"epoch": exp_epoch, "n_per_ccd": exp_nstar / 40.0}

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

    truth_bank = fit_epoch_template_bank(
        exp[m_tr], st_epoch[m_tr], ccd[m_tr], x[m_tr], y[m_tr], T[m_tr], e1[m_tr], e2[m_tr],
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
    )
    prior_bank = fit_epoch_template_bank(
        exp[m_pr], st_epoch[m_pr], ccd[m_pr], x[m_pr], y[m_pr], T[m_pr], e1[m_pr], e2[m_pr],
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
    )
    return truth_bank, prior_bank, pool


def _combine_subset_psfs(
    exp_T_t: np.ndarray,
    exp_e1_t: np.ndarray,
    exp_e2_t: np.ndarray,
    exp_T_m: np.ndarray,
    exp_e1_m: np.ndarray,
    exp_e2_m: np.ndarray,
    exp_w: np.ndarray,
    sel_mask: np.ndarray,
    fallback: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    w_eff = np.where(sel_mask, exp_w, 0.0)
    w_sum = np.sum(w_eff, axis=1)
    has = w_sum > 1e-12
    wn = np.where(has[:, None], w_eff / np.maximum(w_sum[:, None], 1e-12), 0.0)
    return {
        "T_true": np.where(has, np.sum(wn * exp_T_t, axis=1), fallback["T_true"]),
        "e1_true": np.where(has, np.sum(wn * exp_e1_t, axis=1), fallback["e1_true"]),
        "e2_true": np.where(has, np.sum(wn * exp_e2_t, axis=1), fallback["e2_true"]),
        "T_mod": np.clip(np.where(has, np.sum(wn * exp_T_m, axis=1), fallback["T_mod"]), 0.04, 1.2),
        "e1_mod": np.clip(np.where(has, np.sum(wn * exp_e1_m, axis=1), fallback["e1_mod"]), -0.30, 0.30),
        "e2_mod": np.clip(np.where(has, np.sum(wn * exp_e2_m, axis=1), fallback["e2_mod"]), -0.30, 0.30),
    }


def simulate_tile_bin_coadd_psfs_with_splits(
    tile_info: dict[str, object],
    n_pairs: int,
    truth_bank,
    prior_bank,
    pool: dict[str, np.ndarray],
    *,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Simulate 5-exp dithered MegaCam coadd `static_res_rbf` PSF + disjoint sub-coadd splits."""
    rng_exp = np.random.default_rng(seed)
    rng_pos = np.random.default_rng(seed + 7777)
    dither = build_default_megacam_dither(n_exp=N_EXP)
    half_fov_x = 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
    half_fov_y = 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)
    fov_lim = 0.42 * min(half_fov_x, half_fov_y)

    iq_tile = float(tile_info["iqfinal"])
    T_tile = 2.0 * (iq_tile / 2.35482) ** 2

    uv = rng_pos.uniform(-fov_lim, fov_lim, size=(n_pairs, 2))
    u_gal = uv[:, 0]
    v_gal = uv[:, 1]

    exp_T_t = np.zeros((n_pairs, N_EXP), dtype=np.float64)
    exp_e1_t = np.zeros((n_pairs, N_EXP), dtype=np.float64)
    exp_e2_t = np.zeros((n_pairs, N_EXP), dtype=np.float64)
    exp_T_m = np.zeros((n_pairs, N_EXP), dtype=np.float64)
    exp_e1_m = np.zeros((n_pairs, N_EXP), dtype=np.float64)
    exp_e2_m = np.zeros((n_pairs, N_EXP), dtype=np.float64)
    exp_cov = np.zeros((n_pairs, N_EXP), dtype=bool)
    exp_w = np.zeros((n_pairs, N_EXP), dtype=np.float64)

    for k in range(N_EXP):
        du = float(dither.offsets_arcsec[k][0])
        dv = float(dither.offsets_arcsec[k][1])
        p_idx = int(rng_exp.integers(0, len(pool["epoch"])))
        ep = str(pool["epoch"][p_idx])
        n_ccd_mean = max(float(pool["n_per_ccd"][p_idx]), 12.0)
        T_exp = float(np.clip(T_tile * rng_exp.normal(1.0, 0.06), 0.06, 0.45))
        e1_tr = float(rng_exp.normal(0.0, 0.015))
        e2_tr = float(rng_exp.normal(0.0, 0.015))

        tr_tmpl = truth_bank.epoch_templates.get(ep, truth_bank.global_template)
        pr_tmpl = prior_bank.global_template

        n_stars = int(np.clip(rng_exp.poisson(n_ccd_mean * 40.0), 400, 6000))
        u_s = rng_exp.uniform(-half_fov_x, half_fov_x, size=n_stars)
        v_s = rng_exp.uniform(-half_fov_y, half_fov_y, size=n_stars)
        sc, sx, sy, sv = _sky_to_megacam_ccd(u_s - du, v_s - dv)
        u_s, v_s, sc, sx, sy = u_s[sv], v_s[sv], sc[sv], sx[sv], sy[sv]

        gc, gx, gy, gv = _sky_to_megacam_ccd(u_gal - du, v_gal - dv)
        exp_cov[:, k] = gv
        exp_w[:, k] = 1.0 / max(T_exp, 0.04)

        all_u = np.concatenate([u_s, u_gal[gv]])
        all_v = np.concatenate([v_s, v_gal[gv]])
        dT_atm, de1_atm, de2_atm = _eval_smooth_exposure_field(all_u, all_v, rng_exp)

        n_s = len(u_s)
        t_s = eval_static_optical_template(tr_tmpl, sc, sx, sy)
        tT_s, te1_s, te2_s = t_s[:, 0], t_s[:, 1], t_s[:, 2]
        T_s = np.clip(T_exp + tT_s + dT_atm[:n_s] + rng_exp.normal(0.0, 0.004, size=n_s), 0.05, 1.0)
        e1_s = e1_tr + te1_s + de1_atm[:n_s] + rng_exp.normal(0.0, 0.008, size=n_s)
        e2_s = e2_tr + te2_s + de2_atm[:n_s] + rng_exp.normal(0.0, 0.008, size=n_s)

        if np.any(gv):
            t_g = eval_static_optical_template(tr_tmpl, gc[gv], gx[gv], gy[gv])
            tT_g, te1_g, te2_g = t_g[:, 0], t_g[:, 1], t_g[:, 2]
            T_gt = np.clip(T_exp + tT_g + dT_atm[n_s:], 0.05, 1.0)
            e1_gt = e1_tr + te1_g + de1_atm[n_s:]
            e2_gt = e2_tr + te2_g + de2_atm[n_s:]
            exp_T_t[gv, k] = T_gt
            exp_e1_t[gv, k] = e1_gt
            exp_e2_t[gv, k] = e2_gt

            gv_idx = np.flatnonzero(gv)
            for cid in np.unique(gc[gv]):
                m_sg = sc == cid
                m_gg = gc[gv] == cid
                out_idx = gv_idx[m_gg]
                if int(np.sum(m_sg)) < 12:
                    exp_T_m[out_idx, k] = T_gt[m_gg]
                    exp_e1_m[out_idx, k] = e1_gt[m_gg]
                    exp_e2_m[out_idx, k] = e2_gt[m_gg]
                    continue
                fit = fit_static_template_residual_psf(
                    int(cid), sx[m_sg], sy[m_sg], T_s[m_sg], e1_s[m_sg], e2_s[m_sg],
                    pr_tmpl, method="rbf",
                )
                pT, pe1, pe2 = predict_static_template_residual_psf(fit, pr_tmpl, gx[out_idx], gy[out_idx])
                exp_T_m[out_idx, k] = np.clip(pT, 0.04, 1.2)
                exp_e1_m[out_idx, k] = np.clip(pe1, -0.35, 0.35)
                exp_e2_m[out_idx, k] = np.clip(pe2, -0.35, 0.35)

    w_eff = np.where(exp_cov, exp_w, 0.0)
    w_sum = np.maximum(np.sum(w_eff, axis=1, keepdims=True), 1e-12)
    wn = w_eff / w_sum
    full = {
        "T_true": np.sum(wn * exp_T_t, axis=1),
        "e1_true": np.sum(wn * exp_e1_t, axis=1),
        "e2_true": np.sum(wn * exp_e2_t, axis=1),
        "T_mod": np.clip(np.sum(wn * exp_T_m, axis=1), 0.04, 1.2),
        "e1_mod": np.clip(np.sum(wn * exp_e1_m, axis=1), -0.30, 0.30),
        "e2_mod": np.clip(np.sum(wn * exp_e2_m, axis=1), -0.30, 0.30),
    }

    # Build disjoint per-object exposure masks for 2+3, 2+2, and 1+4 splits among covered exposures
    m_23_a = np.zeros((n_pairs, N_EXP), dtype=bool)
    m_23_b = np.zeros((n_pairs, N_EXP), dtype=bool)
    m_22_a = np.zeros((n_pairs, N_EXP), dtype=bool)
    m_22_b = np.zeros((n_pairs, N_EXP), dtype=bool)
    m_14_a = np.zeros((n_pairs, N_EXP), dtype=bool)
    m_14_b = np.zeros((n_pairs, N_EXP), dtype=bool)
    for i in range(n_pairs):
        cov_k = np.flatnonzero(exp_cov[i])
        nc = len(cov_k)
        if nc >= 2:
            na_23 = min(2, nc // 2)
            m_23_a[i, cov_k[:na_23]] = True
            m_23_b[i, cov_k[na_23:]] = True
            na_22 = min(2, nc // 2)
            m_22_a[i, cov_k[:na_22]] = True
            m_22_b[i, cov_k[na_22 : min(nc, 2 * na_22)]] = True
            m_14_a[i, cov_k[:1]] = True
            m_14_b[i, cov_k[1:]] = True

    return {
        "full": full,
        "23_a": _combine_subset_psfs(exp_T_t, exp_e1_t, exp_e2_t, exp_T_m, exp_e1_m, exp_e2_m, exp_w, m_23_a, full),
        "23_b": _combine_subset_psfs(exp_T_t, exp_e1_t, exp_e2_t, exp_T_m, exp_e1_m, exp_e2_m, exp_w, m_23_b, full),
        "22_a": _combine_subset_psfs(exp_T_t, exp_e1_t, exp_e2_t, exp_T_m, exp_e1_m, exp_e2_m, exp_w, m_22_a, full),
        "22_b": _combine_subset_psfs(exp_T_t, exp_e1_t, exp_e2_t, exp_T_m, exp_e1_m, exp_e2_m, exp_w, m_22_b, full),
        "14_a": _combine_subset_psfs(exp_T_t, exp_e1_t, exp_e2_t, exp_T_m, exp_e1_m, exp_e2_m, exp_w, m_14_a, full),
        "14_b": _combine_subset_psfs(exp_T_t, exp_e1_t, exp_e2_t, exp_T_m, exp_e1_m, exp_e2_m, exp_w, m_14_b, full),
    }


def extract_real_sky_stamps_for_tile(
    tile_info: dict[str, object],
    n_pairs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut `n_pairs` valid 65x65 real UNIONS sky stamps + bad-pixel masks from one tile."""
    rng = np.random.default_rng(seed)
    half = STAMP_SIZE // 2
    sat = float(tile_info["saturate"])
    med = float(tile_info["sky_med_adu"])
    stamps = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    masks = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    with fits.open(tile_info["path"], memmap=True) as hdul:
        img = hdul[0].data
        ny, nx = img.shape
        margin = 350
        got = 0
        tries = 0
        while got < n_pairs and tries < n_pairs * 25:
            tries += 1
            cy = int(rng.integers(margin, ny - margin))
            cx = int(rng.integers(margin, nx - margin))
            cut = np.asarray(img[cy - half : cy + half + 1, cx - half : cx + half + 1], dtype=np.float64)
            bad = (~np.isfinite(cut)) | (cut == 0.0) | (cut >= 0.95 * sat)
            if np.mean(bad) > 0.08 or np.any(bad[half - 4 : half + 5, half - 4 : half + 5]):
                continue
            stamps[got] = (cut - med).astype(np.float32)
            masks[got] = bad
            got += 1
    if got < n_pairs:
        raise RuntimeError(f"Only extracted {got}/{n_pairs} sky stamps from {tile_info['tile_id']}")
    return stamps, masks


def sample_dr1_galaxies(
    burst9: dict[str, np.ndarray],
    bin_name: str,
    n_pairs: int,
    sigma_sky: float,
    iqfinal: float,
    px_scale: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Sample strictly Euclid DR1-only (ZERO Q1!) galaxy morphology & S/N for 90-deg CRN pairs."""
    hlr_p = np.asarray(burst9[f"dr1_{bin_name}_hlr"], dtype=np.float64)
    n_p = np.asarray(burst9[f"dr1_{bin_name}_n"], dtype=np.float64)
    e_p = np.asarray(burst9[f"dr1_{bin_name}_e"], dtype=np.float64)
    snr_p = np.asarray(burst9[f"dr1_{bin_name}_snr"], dtype=np.float64)
    ok = (
        np.isfinite(hlr_p) & (hlr_p >= 0.08) & (hlr_p <= 1.80)
        & np.isfinite(n_p) & np.isfinite(e_p)
        & np.isfinite(snr_p) & (snr_p >= 6.5) & (snr_p <= 350.0)
    )
    valid_idx = np.flatnonzero(ok)
    idx = valid_idx[rng.integers(0, len(valid_idx), size=n_pairs)]
    hlr = np.clip(hlr_p[idx], 0.10, 1.50)
    n_ser = np.clip(n_p[idx], 0.50, 4.00)
    e_mag = np.clip(e_p[idx], 0.0, 0.70)
    snr_d = snr_p[idx]

    u_row = rng.random(size=(n_pairs, 3))
    phi = u_row[:, 0] * np.pi
    dx = u_row[:, 1] - 0.5
    dy = u_row[:, 2] - 0.5
    e1_a = e_mag * np.cos(2.0 * phi)
    e2_a = e_mag * np.sin(2.0 * phi)

    sig_gal = hlr / 1.18
    sig_psf = float(iqfinal) / 2.35482
    n_eff_pix = 4.0 * np.pi * (sig_gal**2 + sig_psf**2) / (float(px_scale) ** 2)
    flux = snr_d * float(sigma_sky) * np.sqrt(n_eff_pix)

    return {
        "flux": np.concatenate([flux, flux]),
        "hlr": np.concatenate([hlr, hlr]),
        "n_ser": np.concatenate([n_ser, n_ser]),
        "e1": np.concatenate([e1_a, -e1_a]),
        "e2": np.concatenate([e2_a, -e2_a]),
        "dx": np.concatenate([dx, dx]),
        "dy": np.concatenate([dy, dy]),
    }


def _apply_noise_replaced_uberseg(
    comb: np.ndarray,
    sig: float,
    bmk: np.ndarray,
    cy_true: float,
    cx_true: float,
    z_repl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ub = build_uberseg_mask(
        comb, sigma_sky=sig, base_mask=bmk, center=(cy_true, cx_true), detect_sigma=3.5, dilate_px=0,
    )
    mk = ub.mask
    comb_gs = np.where(mk, z_repl, comb).astype(np.float32)
    comb_gs = np.where(bmk, 0.0, comb_gs).astype(np.float32)
    return comb_gs, bmk, mk


def run_gs_0p4_smooth(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run `genshear` Moments `gs_0.4_smooth` on a stamp batch."""
    n_obj = len(imgs)
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([cen_y, cen_x])
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=mks.astype(bool),
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigma_sky.astype(np.float64),
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=obj_seeds.astype(np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(12.5, 500.0), size=(0.40, 9.0), delta=0.25),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    return {
        "e1": np.asarray(est.e[:, 0], dtype=np.float64),
        "e2": np.asarray(est.e[:, 1], dtype=np.float64),
        "w": np.asarray(est.w, dtype=np.float64),
        "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
        "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
        "flags": np.asarray(est.flags, dtype=np.int32),
    }


def _metacal_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix GaussFit Metacal with exact per-object CRN `fixnoise` seeding."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs, mks, psfs, cen_y, cen_x, sigma_sky, px_scale, obj_seeds = args
    n_c = len(imgs)
    rng = np.random.RandomState(12345)
    g_prior = ngmix.priors.GPriorBA(sigma=0.25, rng=rng)
    t_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
    f_prior = ngmix.priors.FlatPrior(-1e4, 1e10, rng=rng)
    c_prior = ngmix.priors.CenPrior(0.0, 0.0, 0.5, 0.5, rng=rng)
    prior = ngmix.joint_prior.PriorSimpleSep(c_prior, g_prior, t_prior, f_prior)

    psf_runner = ngmix.runners.PSFRunner(
        fitter=ngmix.fitting.Fitter(model="gauss"),
        guesser=ngmix.guessers.SimplePSFGuesser(rng=rng),
    )
    runner = ngmix.runners.Runner(
        fitter=ngmix.fitting.Fitter(model="gauss", prior=prior),
        guesser=ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.2, prior=prior),
    )
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=["noshear", "1p", "1m", "2p", "2m"],
        step=0.01,
        fixnoise=True,
    )

    keys = (
        "flags", "e1", "e2", "e_err", "e1_1p", "e1_1m", "e2_2p", "e2_2m",
        "snr", "snr_1p", "snr_1m", "snr_2p", "snr_2m",
        "Tratio", "Tratio_1p", "Tratio_1m", "Tratio_2p", "Tratio_2m",
    )
    cols = {k: (np.ones(n_c, dtype=np.int32) if k == "flags" else np.full(n_c, np.nan)) for k in keys}
    c0 = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        mk = mks[i]
        h = MCAL_STAMP_SIZE // 2
        if np.any(mk[h - 3 : h + 4, h - 3 : h + 4]):
            continue
        im = imgs[i].astype(np.float64)
        sig = float(sigma_sky[i])
        wgt = np.where(mk, 0.0, 1.0 / (sig * sig)).astype(np.float64)
        sc = float(px_scale[i])
        jac = ngmix.DiagonalJacobian(row=float(cen_y[i]) - c0, col=float(cen_x[i]) - c0, scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        obs = ngmix.Observation(image=im, weight=wgt, jacobian=jac, psf=psf_obs)
        try:
            res, obs_dict = boot.go(obs)
            ns = res["noshear"]
            r1p, r1m = res["1p"], res["1m"]
            r2p, r2m = res["2p"], res["2m"]
            if (
                ns["flags"] == 0 and r1p["flags"] == 0 and r1m["flags"] == 0
                and r2p["flags"] == 0 and r2m["flags"] == 0
            ):
                tpsf_ns = float(obs_dict["noshear"].psf.meta["result"]["T"])
                tpsf_1p = float(obs_dict["1p"].psf.meta["result"]["T"])
                tpsf_1m = float(obs_dict["1m"].psf.meta["result"]["T"])
                tpsf_2p = float(obs_dict["2p"].psf.meta["result"]["T"])
                tpsf_2m = float(obs_dict["2m"].psf.meta["result"]["T"])
                if min(tpsf_ns, tpsf_1p, tpsf_1m, tpsf_2p, tpsf_2m) <= 0:
                    continue
                cols["flags"][i] = 0
                cols["e1"][i] = float(ns["g"][0])
                cols["e2"][i] = float(ns["g"][1])
                cols["e_err"][i] = float(np.sqrt(0.5 * (ns["g_cov"][0, 0] + ns["g_cov"][1, 1])))
                cols["e1_1p"][i] = float(r1p["g"][0])
                cols["e1_1m"][i] = float(r1m["g"][0])
                cols["e2_2p"][i] = float(r2p["g"][1])
                cols["e2_2m"][i] = float(r2m["g"][1])
                cols["snr"][i] = float(ns["s2n"])
                cols["snr_1p"][i] = float(r1p["s2n"])
                cols["snr_1m"][i] = float(r1m["s2n"])
                cols["snr_2p"][i] = float(r2p["s2n"])
                cols["snr_2m"][i] = float(r2m["s2n"])
                cols["Tratio"][i] = float(ns["T"] / tpsf_ns)
                cols["Tratio_1p"][i] = float(r1p["T"] / tpsf_1p)
                cols["Tratio_1m"][i] = float(r1m["T"] / tpsf_1m)
                cols["Tratio_2p"][i] = float(r2p["T"] / tpsf_2p)
                cols["Tratio_2m"][i] = float(r2m["T"] / tpsf_2m)
        except Exception:
            continue
    return s0, cols


def run_metacal_parallel(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
    n_workers: int,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs)
    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = [
        (
            s0, imgs[s0:min(n_obj, s0 + chunk)], mks[s0:min(n_obj, s0 + chunk)],
            psfs[s0:min(n_obj, s0 + chunk)], cen_y[s0:min(n_obj, s0 + chunk)],
            cen_x[s0:min(n_obj, s0 + chunk)], sigma_sky[s0:min(n_obj, s0 + chunk)],
            px_scale[s0:min(n_obj, s0 + chunk)], obj_seeds[s0:min(n_obj, s0 + chunk)],
        )
        for s0 in range(0, n_obj, chunk)
    ]
    keys = (
        "flags", "e1", "e2", "e_err", "e1_1p", "e1_1m", "e2_2p", "e2_2m",
        "snr", "snr_1p", "snr_1m", "snr_2p", "snr_2m",
        "Tratio", "Tratio_1p", "Tratio_1m", "Tratio_2p", "Tratio_2m",
    )
    out = {k: (np.ones(n_obj, dtype=np.int32) if k == "flags" else np.full(n_obj, np.nan)) for k in keys}
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for s0, cols in pool.map(_metacal_worker, tasks):
            nc = len(cols["flags"])
            for k in keys:
                out[k][s0 : s0 + nc] = cols[k]
    return out


def prepare_campaign_catalog(n_tiles: int) -> dict[str, object]:
    """Build identical 20-tile Euclid DR1-only catalog, real-sky stamps, and 5-exp PSF splits."""
    tiles = select_diverse_unions_tiles(n_tiles=n_tiles)
    truth_bank, prior_bank, pool = build_disjoint_psf_banks()
    burst9 = dict(np.load(BURST9_NPZ))

    n_pairs_tot = len(tiles) * len(BINS) * PAIRS_PER_BIN_TILE
    n_obj_tot = 2 * n_pairs_tot

    cat: dict[str, object] = {
        "n_tiles": len(tiles),
        "n_pairs_tot": n_pairs_tot,
        "n_obj_tot": n_obj_tot,
        "flux": np.empty(n_obj_tot, dtype=np.float64),
        "hlr": np.empty(n_obj_tot, dtype=np.float64),
        "n_ser": np.empty(n_obj_tot, dtype=np.float64),
        "e1": np.empty(n_obj_tot, dtype=np.float64),
        "e2": np.empty(n_obj_tot, dtype=np.float64),
        "dx": np.empty(n_obj_tot, dtype=np.float64),
        "dy": np.empty(n_obj_tot, dtype=np.float64),
        "sig": np.empty(n_obj_tot, dtype=np.float64),
        "gain": np.empty(n_obj_tot, dtype=np.float64),
        "px": np.empty(n_obj_tot, dtype=np.float64),
        "pair_id": np.empty(n_obj_tot, dtype=np.int64),
        "tile_id": np.empty(n_obj_tot, dtype=np.int64),
        "bin_id": np.empty(n_obj_tot, dtype=np.int8),
        "seeds": np.empty(n_obj_tot, dtype=np.int64),
        "sky_stamps": np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
        "sky_masks": np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool),
        "psf": {
            k: {f: np.empty(n_obj_tot, dtype=np.float64) for f in ("T_true", "e1_true", "e2_true", "T_mod", "e1_mod", "e2_mod")}
            for k in ("full", "23_a", "23_b", "22_a", "22_b", "14_a", "14_b")
        },
    }

    p_cursor = 0
    for ti, tinfo in enumerate(tiles):
        sig_t = float(tinfo["sigma_sky_adu"])
        gain_t = float(tinfo["gain"])
        sc_t = float(tinfo["pixel_scale"])
        for bi, bname in enumerate(BINS):
            tb_key = ti * 10 + bi
            rng_gal = np.random.default_rng(SEED + tb_key * 100003)
            gal = sample_dr1_galaxies(
                burst9, bname, PAIRS_PER_BIN_TILE, sig_t, float(tinfo["iqfinal"]), sc_t, rng_gal
            )
            psf_splits = simulate_tile_bin_coadd_psfs_with_splits(
                tinfo, PAIRS_PER_BIN_TILE, truth_bank, prior_bank, pool,
                seed=SEED + 1000000 + tb_key * 10007,
            )
            st_p, mk_p = extract_real_sky_stamps_for_tile(tinfo, PAIRS_PER_BIN_TILE, seed=SEED + 2000000 + tb_key * 10007)
            o0 = 2 * p_cursor
            o1 = o0 + 2 * PAIRS_PER_BIN_TILE

            for k in ("flux", "hlr", "n_ser", "e1", "e2", "dx", "dy"):
                cat[k][o0:o1] = gal[k]
            cat["sig"][o0:o1] = sig_t
            cat["gain"][o0:o1] = gain_t
            cat["px"][o0:o1] = sc_t
            pids = np.arange(p_cursor, p_cursor + PAIRS_PER_BIN_TILE, dtype=np.int64)
            cat["pair_id"][o0:o1] = np.concatenate([pids, pids])
            cat["tile_id"][o0:o1] = ti
            cat["bin_id"][o0:o1] = bi
            pair_seeds = SEED + 5000000 + tb_key * 10000 + np.arange(PAIRS_PER_BIN_TILE, dtype=np.int64)
            cat["seeds"][o0:o1] = np.concatenate([pair_seeds, pair_seeds])
            cat["sky_stamps"][o0:o1] = np.concatenate([st_p, st_p], axis=0)
            cat["sky_masks"][o0:o1] = np.concatenate([mk_p, mk_p], axis=0)

            for sk, pdict in psf_splits.items():
                for fk, arr in pdict.items():
                    cat["psf"][sk][fk][o0:o1] = np.concatenate([arr, arr])
            p_cursor += PAIRS_PER_BIN_TILE
    return cat


def _subset(d: dict[str, np.ndarray], m: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[m] for k, v in d.items()}


def _score_recipe_gs(
    gs_ep: dict[str, np.ndarray],
    gs_em: dict[str, np.ndarray],
    gs_gp: dict[str, np.ndarray],
    gs_gm: dict[str, np.ndarray],
    pair_id: np.ndarray,
    tile_id: np.ndarray,
    bin_id: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    cen_y_ep: np.ndarray,
    cen_x_ep: np.ndarray,
    cen_y_em: np.ndarray,
    cen_x_em: np.ndarray,
    dy_true: np.ndarray,
    dx_true: np.ndarray,
    px_scale: np.ndarray,
) -> dict[str, object]:
    """Score `alpha_PSF` (`+-e_PSF`), `(m, c, sigma_e_eff, FoM)` (`+-g`), and `cen_rms` across pooled + S1-S4."""
    half = (STAMP_SIZE - 1) / 2.0
    n_obj = len(pair_id)
    all_m = np.ones(n_obj, dtype=bool)
    out: dict[str, object] = {}
    for sc, mask in [("pooled", all_m)] + [(b, bin_id == bi) for bi, b in enumerate(BINS)]:
        lk = measure_psf_leakage_genshear_paired(
            _subset(gs_ep, mask), _subset(gs_em, mask), pair_id[mask],
            e1_psf=e1_psf[mask], e2_psf=e2_psf[mask], tile_id=tile_id[mask],
        )
        cal = calibrate_genshear_real_sky(
            {"all": _subset(gs_gp, mask)}, {"all": _subset(gs_gm, mask)}, pair_id[mask],
            e1_psf=e1_psf[mask], e2_psf=e2_psf[mask], tile_id=tile_id[mask], g_true=G_TRUE,
        )
        dy_p = cen_y_ep[mask] - (half + dy_true[mask])
        dx_p = cen_x_ep[mask] - (half + dx_true[mask])
        dy_m = cen_y_em[mask] - (half + dy_true[mask])
        dx_m = cen_x_em[mask] - (half + dx_true[mask])
        cen_rms_px = float(np.sqrt(0.5 * (np.mean(dy_p**2 + dx_p**2) + np.mean(dy_m**2 + dx_m**2))))
        cen_rms_arcsec = float(cen_rms_px * float(np.mean(px_scale[mask])))
        sigma_e_eff = float(np.sqrt(cal.n_eff / max(cal.fom_total, 1e-12))) if np.isfinite(cal.fom_total) else float("nan")
        out[sc] = {
            "leakage": asdict(lk),
            "calib": asdict(cal),
            "sigma_e_eff": sigma_e_eff,
            "cen_rms_px": cen_rms_px,
            "cen_rms_arcsec": cen_rms_arcsec,
        }
    return out


def _score_recipe_mc(
    mc_ep: dict[str, np.ndarray],
    mc_em: dict[str, np.ndarray],
    mc_gp: dict[str, np.ndarray],
    mc_gm: dict[str, np.ndarray],
    pair_id: np.ndarray,
    tile_id: np.ndarray,
    bin_id: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    cen_y_ep: np.ndarray,
    cen_x_ep: np.ndarray,
    cen_y_em: np.ndarray,
    cen_x_em: np.ndarray,
    dy_true: np.ndarray,
    dx_true: np.ndarray,
    px_scale: np.ndarray,
) -> dict[str, object]:
    half = (STAMP_SIZE - 1) / 2.0
    n_obj = len(pair_id)
    all_m = np.ones(n_obj, dtype=bool)
    out: dict[str, object] = {}
    for sc, mask in [("pooled", all_m)] + [(b, bin_id == bi) for bi, b in enumerate(BINS)]:
        lk = measure_psf_leakage_metacal_paired(
            _subset(mc_ep, mask), _subset(mc_em, mask), pair_id[mask],
            size_cut=0.707, snr_cut=10.0, e1_psf=e1_psf[mask], e2_psf=e2_psf[mask], tile_id=tile_id[mask],
        )
        cal = calibrate_metacal_real_sky(
            _subset(mc_gp, mask), _subset(mc_gm, mask), pair_id[mask],
            size_cut=0.707, snr_cut=10.0, e1_psf=e1_psf[mask], e2_psf=e2_psf[mask],
            tile_id=tile_id[mask], g_true=G_TRUE,
        )
        dy_p = cen_y_ep[mask] - (half + dy_true[mask])
        dx_p = cen_x_ep[mask] - (half + dx_true[mask])
        dy_m = cen_y_em[mask] - (half + dy_true[mask])
        dx_m = cen_x_em[mask] - (half + dx_true[mask])
        cen_rms_px = float(np.sqrt(0.5 * (np.mean(dy_p**2 + dx_p**2) + np.mean(dy_m**2 + dx_m**2))))
        cen_rms_arcsec = float(cen_rms_px * float(np.mean(px_scale[mask])))
        sigma_e_eff = float(np.sqrt(cal.n_eff / max(cal.fom_total, 1e-12))) if np.isfinite(cal.fom_total) else float("nan")
        out[sc] = {
            "leakage": asdict(lk),
            "calib": asdict(cal),
            "sigma_e_eff": sigma_e_eff,
            "cen_rms_px": cen_rms_px,
            "cen_rms_arcsec": cen_rms_arcsec,
        }
    return out


# ---------------------------------------------------------------------------
# Suite 1: Full-coadd baselines + Recipe B independent-band grid
# ---------------------------------------------------------------------------
def _render_full_and_ext_chunk(args: tuple) -> tuple[int, dict[str, object]]:
    (
        s0, flux, hlr, n_ser, e1, e2, dx_sub, dy_sub,
        T_t, e1_t, e2_t, T_m, e1_m, e2_m,
        sky_stamps, sky_masks, sigma_sky, gain, px_scale, seeds,
    ) = args
    n_c = len(flux)
    half = (STAMP_SIZE - 1) / 2.0
    c0 = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    c1 = c0 + MCAL_STAMP_SIZE

    arms = ("ep", "em", "gp", "gm")
    imgs = {a: np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mks = {a: np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    mc_imgs = {a: np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32) for a in arms}
    mc_mks = {a: np.zeros((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool) for a in arms}
    psfs = {a: np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}

    cen_names = ("true_cen", "coupled_round", "decoupled_ideal") + tuple(c[0] for c in EXT_BAND_CONFIGS)
    cen_y = {cn: {a: np.empty(n_c, dtype=np.float64) for a in arms} for cn in cen_names}
    cen_x = {cn: {a: np.empty(n_c, dtype=np.float64) for a in arms} for cn in cen_names}

    for i in range(n_c):
        sc = float(px_scale[i])
        sig = float(sigma_sky[i])
        gn = max(float(gain[i]), 10.0)
        rng_i = np.random.default_rng(int(seeds[i]))
        rng_ind = np.random.default_rng(int(seeds[i]) + 9999991)

        z_shot = rng_i.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_repl = rng_i.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        bg = sky_stamps[i].astype(np.float32)
        bmk = sky_masks[i].astype(bool)

        z_ind_sky = rng_ind.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_ind_shot = rng_ind.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)

        fwhm_t = moffat_fwhm_from_T(float(T_t[i]), beta=PSF_BETA)
        fwhm_m = moffat_fwhm_from_T(float(T_m[i]), beta=PSF_BETA)
        cy_true = half + float(dy_sub[i])
        cx_true = half + float(dx_sub[i])

        # Isotropic external-band PSF (uncorrelated with MegaCam r-band PSF ellipticity)
        p_ext = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t, flux=1.0)

        # Precompute external-band centroids for g=0 (shared across +-e_PSF), +g, and -g with exact CRN
        ext_gal_by_g: dict[float, np.ndarray] = {}
        for g_val in (0.0, +G_TRUE, -G_TRUE):
            gal_g = galsim.Sersic(
                n=float(n_ser[i]), half_light_radius=float(hlr[i]), flux=float(flux[i]), trunc=4.5 * float(hlr[i]),
            ).shear(g1=float(e1[i]), g2=float(e2[i]))
            if g_val != 0.0:
                gal_g = gal_g.shear(g1=g_val, g2=0.0)
            gal_g = gal_g.shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)
            ext_gal_by_g[g_val] = galsim.Convolve([gal_g, p_ext]).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto"
            ).array.astype(np.float32)

        ext_cen_by_g: dict[tuple[str, float], tuple[float, float]] = {}
        for cfg_idx, (ename, snr_r, ast_arc) in enumerate(EXT_BAND_CONFIGS):
            ast_px = float(ast_arc) / sc
            for g_val in (0.0, +G_TRUE, -G_TRUE):
                # Same seed across g_val so external noise & astrometric offset are exact CRN across +-g and +-e_PSF!
                rng_ext = np.random.default_rng(int(seeds[i]) + 30000000 + cfg_idx * 100003)
                cres_ext = simulate_external_band_centroid(
                    ext_gal_by_g[g_val], sig, gn,
                    snr_ratio=snr_r, astrom_sigma_px=ast_px,
                    init_center=(cy_true, cx_true), rng=rng_ext, detect_snr_thresh=6.5,
                )
                ext_cen_by_g[(ename, g_val)] = (cres_ext.cy, cres_ext.cx)

        # Render the 4 full-coadd arms: ep=(+e, 0), em=(-e, 0), gp=(+e, +g), gm=(+e, -g)
        arm_specs = (
            ("ep", +1.0, 0.0),
            ("em", -1.0, 0.0),
            ("gp", +1.0, +G_TRUE),
            ("gm", +1.0, -G_TRUE),
        )
        psf_cache: dict[float, tuple[galsim.GSObject, np.ndarray]] = {}
        for sgn in (+1.0, -1.0):
            et1, et2 = sgn * float(e1_t[i]), sgn * float(e2_t[i])
            em1, em2 = sgn * float(e1_m[i]), sgn * float(e2_m[i])
            pt = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t, flux=1.0).shear(e1=et1, e2=et2)
            pm = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m, flux=1.0).shear(e1=em1, e2=em2)
            pim = pm.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array.astype(np.float32)
            psf_cache[sgn] = (pt, pim)

        for aname, sgn, g_val in arm_specs:
            pt, pim = psf_cache[sgn]
            gal_base = galsim.Sersic(
                n=float(n_ser[i]), half_light_radius=float(hlr[i]), flux=float(flux[i]), trunc=4.5 * float(hlr[i]),
            ).shear(g1=float(e1[i]), g2=float(e2[i]))
            if g_val != 0.0:
                gal_base = gal_base.shear(g1=g_val, g2=0.0)
            gal_base = gal_base.shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)

            gal_im = galsim.Convolve([gal_base, pt]).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto"
            ).array.astype(np.float32)
            shot = z_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
            comb = bg + gal_im + shot

            comb_gs, mk_gs, mk_ub = _apply_noise_replaced_uberseg(comb, sig, bmk, cy_true, cx_true, z_repl)
            comb_mc = np.where(mk_ub, z_repl, comb)[c0:c1, c0:c1].astype(np.float32)

            imgs[aname][i] = comb_gs
            mks[aname][i] = mk_gs
            mc_imgs[aname][i] = comb_mc
            mc_mks[aname][i] = mk_ub[c0:c1, c0:c1]
            psfs[aname][i] = pim

            cen_y["true_cen"][aname][i], cen_x["true_cen"][aname][i] = cy_true, cx_true

            cr_c = measure_windowed_centroid(comb_gs, sig, init_center=(cy_true, cx_true), mode="round", detect_snr_thresh=6.5)
            cen_y["coupled_round"][aname][i], cen_x["coupled_round"][aname][i] = cr_c.cy, cr_c.cx

            ind_shot = z_ind_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
            comb_ind = gal_im + z_ind_sky + ind_shot
            cr_d = measure_windowed_centroid(comb_ind, sig, init_center=(cy_true, cx_true), mode="round", detect_snr_thresh=6.5)
            cen_y["decoupled_ideal"][aname][i], cen_x["decoupled_ideal"][aname][i] = cr_d.cy, cr_d.cx

            for ename, _, _ in EXT_BAND_CONFIGS:
                ey, ex = ext_cen_by_g[(ename, g_val)]
                cen_y[ename][aname][i], cen_x[ename][aname][i] = ey, ex

    return s0, {
        "imgs": imgs, "mks": mks, "mc_imgs": mc_imgs, "mc_mks": mc_mks, "psfs": psfs,
        "cen_y": cen_y, "cen_x": cen_x,
    }


def run_suite_full_and_ext(n_tiles: int, n_workers: int) -> dict[str, object]:
    t0 = time.time()
    log(f"=== Wave 11 Suite full_and_ext (n_tiles={n_tiles}, workers={n_workers}) ===")
    cat = prepare_campaign_catalog(n_tiles)
    n_obj = int(cat["n_obj_tot"])
    pf = cat["psf"]["full"]

    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        tasks.append((
            s0, cat["flux"][s0:s1], cat["hlr"][s0:s1], cat["n_ser"][s0:s1],
            cat["e1"][s0:s1], cat["e2"][s0:s1], cat["dx"][s0:s1], cat["dy"][s0:s1],
            pf["T_true"][s0:s1], pf["e1_true"][s0:s1], pf["e2_true"][s0:s1],
            pf["T_mod"][s0:s1], pf["e1_mod"][s0:s1], pf["e2_mod"][s0:s1],
            cat["sky_stamps"][s0:s1], cat["sky_masks"][s0:s1],
            cat["sig"][s0:s1], cat["gain"][s0:s1], cat["px"][s0:s1], cat["seeds"][s0:s1],
        ))

    arms = ("ep", "em", "gp", "gm")
    cen_names = ("true_cen", "coupled_round", "decoupled_ideal") + tuple(c[0] for c in EXT_BAND_CONFIGS)
    imgs = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mks = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    mc_imgs = {a: np.empty((n_obj, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32) for a in arms}
    mc_mks = {a: np.empty((n_obj, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool) for a in arms}
    psfs = {a: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    cen_y = {cn: {a: np.empty(n_obj, dtype=np.float64) for a in arms} for cn in cen_names}
    cen_x = {cn: {a: np.empty(n_obj, dtype=np.float64) for a in arms} for cn in cen_names}

    t_ren = time.time()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, d in ex.map(_render_full_and_ext_chunk, tasks):
            nc = len(d["imgs"]["ep"])
            for a in arms:
                imgs[a][s0:s0+nc] = d["imgs"][a]
                mks[a][s0:s0+nc] = d["mks"][a]
                mc_imgs[a][s0:s0+nc] = d["mc_imgs"][a]
                mc_mks[a][s0:s0+nc] = d["mc_mks"][a]
                psfs[a][s0:s0+nc] = d["psfs"][a]
            for cn in cen_names:
                for a in arms:
                    cen_y[cn][a][s0:s0+nc] = d["cen_y"][cn][a]
                    cen_x[cn][a][s0:s0+nc] = d["cen_x"][cn][a]
    log(f"Rendered full-coadd + 8 external-band centroid grids in {time.time() - t_ren:.1f}s")

    recipes_out: dict[str, object] = {}
    t_gs = time.time()
    for cn in cen_names:
        r_name = f"baseline_{cn}" if cn in ("true_cen", "coupled_round", "decoupled_ideal") else cn
        gs_res = {
            a: run_gs_0p4_smooth(imgs[a], mks[a], psfs[a], cen_y[cn][a], cen_x[cn][a], cat["sig"], cat["px"], cat["seeds"])
            for a in arms
        }
        recipes_out[r_name] = _score_recipe_gs(
            gs_res["ep"], gs_res["em"], gs_res["gp"], gs_res["gm"],
            cat["pair_id"], cat["tile_id"], cat["bin_id"],
            pf["e1_true"], pf["e2_true"],
            cen_y[cn]["ep"], cen_x[cn]["ep"], cen_y[cn]["em"], cen_x[cn]["em"],
            cat["dy"], cat["dx"], cat["px"],
        )
        p_lk = recipes_out[r_name]["pooled"]["leakage"]
        p_cal = recipes_out[r_name]["pooled"]["calib"]
        log(
            f"  [{r_name:24s}] alpha={p_lk['alpha_psf']:+.5f}+/-{p_lk['alpha_psf_err']:.5f} | "
            f"m={p_cal['m']:+.5f}+/-{p_cal['m_err']:.5f} | FoM/p={p_cal['fom_per_pair']:.3f} | "
            f"cen_rms={recipes_out[r_name]['pooled']['cen_rms_arcsec']:.4f}\""
        )
    log(f"All 11 full-coadd/ext-band gs_0.4_smooth configs finished in {time.time() - t_gs:.1f}s")

    # Run matched-pair mcal_0.707 on baseline_coupled_round (exact CRN reference for FoM & alpha_PSF)
    t_mc = time.time()
    mc_res = {
        a: run_metacal_parallel(
            mc_imgs[a], mc_mks[a], psfs[a],
            cen_y["coupled_round"][a], cen_x["coupled_round"][a],
            cat["sig"], cat["px"], cat["seeds"], n_workers,
        )
        for a in arms
    }
    recipes_out["mcal_0.707_coupled_round"] = _score_recipe_mc(
        mc_res["ep"], mc_res["em"], mc_res["gp"], mc_res["gm"],
        cat["pair_id"], cat["tile_id"], cat["bin_id"],
        pf["e1_true"], pf["e2_true"],
        cen_y["coupled_round"]["ep"], cen_x["coupled_round"]["ep"],
        cen_y["coupled_round"]["em"], cen_x["coupled_round"]["em"],
        cat["dy"], cat["dx"], cat["px"],
    )
    m_lk = recipes_out["mcal_0.707_coupled_round"]["pooled"]["leakage"]
    m_cal = recipes_out["mcal_0.707_coupled_round"]["pooled"]["calib"]
    log(
        f"  [mcal_0.707_coupled_round] alpha={m_lk['alpha_psf']:+.5f}+/-{m_lk['alpha_psf_err']:.5f} | "
        f"m={m_cal['m']:+.5f}+/-{m_cal['m_err']:.5f} | FoM/p={m_cal['fom_per_pair']:.3f} ({time.time() - t_mc:.1f}s)"
    )

    payload = {
        "suite": "full_and_ext",
        "blinding_guardrail": "STRICTLY_INJECTED_MOCK_BALROG_ON_REAL_SKY__ZERO_REAL_GALAXY_SHEAR",
        "euclid_dr1_only": True,
        "n_tiles": cat["n_tiles"],
        "n_pairs_total": cat["n_pairs_tot"],
        "recipes": recipes_out,
        "runtime_sec": float(time.time() - t0),
    }
    out_path = OUT_DIR / "r1_w11_suite_full_and_ext.json"
    out_path.write_text(json.dumps(payload, indent=2))
    log(f"Saved {out_path} ({payload['runtime_sec']:.1f}s)")
    return payload


# ---------------------------------------------------------------------------
# Suites 2-4: Recipe A split-exposure / cross-coadd / partial-decoupling
# ---------------------------------------------------------------------------
def _render_split_chunk(args: tuple) -> tuple[int, dict[str, object]]:
    (
        s0, flux, hlr, n_ser, e1, e2, dx_sub, dy_sub,
        Ta_t, e1a_t, e2a_t, Ta_m, e1a_m, e2a_m,
        Tb_t, e1b_t, e2b_t, Tb_m, e1b_m, e2b_m,
        Tf_t, e1f_t, e2f_t, Tf_m, e1f_m, e2f_m,
        sky_stamps, sky_masks, sigma_sky, gain, px_scale, seeds,
        frac_a, frac_b, include_full,
    ) = args
    n_c = len(flux)
    half = (STAMP_SIZE - 1) / 2.0
    arms = ("ep", "em", "gp", "gm")

    img_a = {a: np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mk_a = {a: np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    psf_a = {a: np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    img_b = {a: np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mk_b = {a: np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    psf_b = {a: np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    img_f = {a: np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms} if include_full else {}
    mk_f = {a: np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms} if include_full else {}
    psf_f = {a: np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms} if include_full else {}

    cen_a_y = {a: np.empty(n_c, dtype=np.float64) for a in arms}
    cen_a_x = {a: np.empty(n_c, dtype=np.float64) for a in arms}
    cen_b_y = {a: np.empty(n_c, dtype=np.float64) for a in arms}
    cen_b_x = {a: np.empty(n_c, dtype=np.float64) for a in arms}

    arm_specs = (
        ("ep", +1.0, 0.0),
        ("em", -1.0, 0.0),
        ("gp", +1.0, +G_TRUE),
        ("gm", +1.0, -G_TRUE),
    )

    for i in range(n_c):
        sc = float(px_scale[i])
        sig = float(sigma_sky[i])
        gn = max(float(gain[i]), 10.0)
        bg = sky_stamps[i].astype(np.float32)
        bmk = sky_masks[i].astype(bool)
        cy_true = half + float(dy_sub[i])
        cx_true = half + float(dx_sub[i])

        # Exact orthogonal real-sky noise split (shared across +-e_PSF and +-g for exact CRN!)
        rng_sp = np.random.default_rng(int(seeds[i]) + 70000001)
        sp = split_coadd_background_orthogonal(bg, sig, frac_a=frac_a, frac_b=frac_b, rng=rng_sp, base_mask=bmk)
        sig_a, sig_b = sp.sigma_a, sp.sigma_b
        gn_a, gn_b = gn * frac_a, gn * frac_b

        # Independent shot noise & uberseg replacement draws per half-coadd
        z_shot_a = rng_sp.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_shot_b = rng_sp.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_repl_a = rng_sp.normal(0.0, sig_a, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_repl_b = rng_sp.normal(0.0, sig_b, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        if include_full:
            # Exact full-coadd replacement draw correlated appropriately with A & B
            z_repl_f = (frac_a * z_repl_a + frac_b * z_repl_b).astype(np.float32)

        def _make_psf(T_tr: float, e1_tr: float, e2_tr: float, T_md: float, e1_md: float, e2_md: float, sgn: float):
            pt = galsim.Moffat(beta=PSF_BETA, fwhm=moffat_fwhm_from_T(T_tr, beta=PSF_BETA), flux=1.0).shear(
                e1=sgn * e1_tr, e2=sgn * e2_tr
            )
            pm = galsim.Moffat(beta=PSF_BETA, fwhm=moffat_fwhm_from_T(T_md, beta=PSF_BETA), flux=1.0).shear(
                e1=sgn * e1_md, e2=sgn * e2_md
            )
            pim = pm.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array.astype(np.float32)
            return pt, pim

        psf_cache_a = {s: _make_psf(float(Ta_t[i]), float(e1a_t[i]), float(e2a_t[i]), float(Ta_m[i]), float(e1a_m[i]), float(e2a_m[i]), s) for s in (+1.0, -1.0)}
        psf_cache_b = {s: _make_psf(float(Tb_t[i]), float(e1b_t[i]), float(e2b_t[i]), float(Tb_m[i]), float(e1b_m[i]), float(e2b_m[i]), s) for s in (+1.0, -1.0)}
        psf_cache_f = (
            {s: _make_psf(float(Tf_t[i]), float(e1f_t[i]), float(e2f_t[i]), float(Tf_m[i]), float(e1f_m[i]), float(e2f_m[i]), s) for s in (+1.0, -1.0)}
            if include_full else {}
        )

        for aname, sgn, g_val in arm_specs:
            gal_base = galsim.Sersic(
                n=float(n_ser[i]), half_light_radius=float(hlr[i]), flux=float(flux[i]), trunc=4.5 * float(hlr[i]),
            ).shear(g1=float(e1[i]), g2=float(e2[i]))
            if g_val != 0.0:
                gal_base = gal_base.shear(g1=g_val, g2=0.0)
            gal_base = gal_base.shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)

            pt_a, pim_a = psf_cache_a[sgn]
            pt_b, pim_b = psf_cache_b[sgn]
            gal_a = galsim.Convolve([gal_base, pt_a]).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto").array.astype(np.float32)
            gal_b = galsim.Convolve([gal_base, pt_b]).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto").array.astype(np.float32)

            shot_a = z_shot_a * np.sqrt(np.maximum(gal_a, 0.0) / gn_a).astype(np.float32)
            shot_b = z_shot_b * np.sqrt(np.maximum(gal_b, 0.0) / gn_b).astype(np.float32)
            comb_a = sp.bg_a + gal_a + shot_a
            comb_b = sp.bg_b + gal_b + shot_b

            cgs_a, mgs_a, _ = _apply_noise_replaced_uberseg(comb_a, sig_a, bmk, cy_true, cx_true, z_repl_a)
            cgs_b, mgs_b, _ = _apply_noise_replaced_uberseg(comb_b, sig_b, bmk, cy_true, cx_true, z_repl_b)

            img_a[aname][i], mk_a[aname][i], psf_a[aname][i] = cgs_a, mgs_a, pim_a
            img_b[aname][i], mk_b[aname][i], psf_b[aname][i] = cgs_b, mgs_b, pim_b

            ca = measure_windowed_centroid(cgs_a, sig_a, init_center=(cy_true, cx_true), mode="round", detect_snr_thresh=6.5)
            cb = measure_windowed_centroid(cgs_b, sig_b, init_center=(cy_true, cx_true), mode="round", detect_snr_thresh=6.5)
            cen_a_y[aname][i], cen_a_x[aname][i] = ca.cy, ca.cx
            cen_b_y[aname][i], cen_b_x[aname][i] = cb.cy, cb.cx

            if include_full:
                # Exact coadd of A and B (preserves exact noise overlap between half A and full coadd!)
                _, pim_f = psf_cache_f[sgn]
                comb_f = (frac_a * comb_a + frac_b * comb_b).astype(np.float32)
                cgs_f, mgs_f, _ = _apply_noise_replaced_uberseg(comb_f, sig, bmk, cy_true, cx_true, z_repl_f)
                img_f[aname][i], mk_f[aname][i], psf_f[aname][i] = cgs_f, mgs_f, pim_f

    return s0, {
        "img_a": img_a, "mk_a": mk_a, "psf_a": psf_a,
        "img_b": img_b, "mk_b": mk_b, "psf_b": psf_b,
        "img_f": img_f, "mk_f": mk_f, "psf_f": psf_f,
        "cen_a_y": cen_a_y, "cen_a_x": cen_a_x,
        "cen_b_y": cen_b_y, "cen_b_x": cen_b_x,
    }


def run_suite_split(suite: str, n_tiles: int, n_workers: int) -> dict[str, object]:
    t0 = time.time()
    spec_map = {
        "split_2_3": (0.4, 0.6, "23_a", "23_b", True, "split_2_3_single", "split_2_3_cross", "split_2_5_partial"),
        "split_2_2": (0.4, 0.4, "22_a", "22_b", False, "split_2_2_single", "split_2_2_cross", None),
        "split_1_4": (0.2, 0.8, "14_a", "14_b", True, "split_1_4_single", "split_1_4_cross", "split_1_5_partial"),
    }
    frac_a, frac_b, ka, kb, inc_full, name_single, name_cross, name_partial = spec_map[suite]
    log(f"=== Wave 11 Suite {suite} (frac_a={frac_a}, frac_b={frac_b}, n_tiles={n_tiles}, workers={n_workers}) ===")

    cat = prepare_campaign_catalog(n_tiles)
    n_obj = int(cat["n_obj_tot"])
    pa = cat["psf"][ka]
    pb = cat["psf"][kb]
    pf = cat["psf"]["full"]

    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        tasks.append((
            s0, cat["flux"][s0:s1], cat["hlr"][s0:s1], cat["n_ser"][s0:s1],
            cat["e1"][s0:s1], cat["e2"][s0:s1], cat["dx"][s0:s1], cat["dy"][s0:s1],
            pa["T_true"][s0:s1], pa["e1_true"][s0:s1], pa["e2_true"][s0:s1],
            pa["T_mod"][s0:s1], pa["e1_mod"][s0:s1], pa["e2_mod"][s0:s1],
            pb["T_true"][s0:s1], pb["e1_true"][s0:s1], pb["e2_true"][s0:s1],
            pb["T_mod"][s0:s1], pb["e1_mod"][s0:s1], pb["e2_mod"][s0:s1],
            pf["T_true"][s0:s1], pf["e1_true"][s0:s1], pf["e2_true"][s0:s1],
            pf["T_mod"][s0:s1], pf["e1_mod"][s0:s1], pf["e2_mod"][s0:s1],
            cat["sky_stamps"][s0:s1], cat["sky_masks"][s0:s1],
            cat["sig"][s0:s1], cat["gain"][s0:s1], cat["px"][s0:s1], cat["seeds"][s0:s1],
            frac_a, frac_b, inc_full,
        ))

    arms = ("ep", "em", "gp", "gm")
    img_a = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mk_a = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    psf_a = {a: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    img_b = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mk_b = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    psf_b = {a: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    img_f = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms} if inc_full else {}
    mk_f = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms} if inc_full else {}
    psf_f = {a: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms} if inc_full else {}
    cen_a_y = {a: np.empty(n_obj, dtype=np.float64) for a in arms}
    cen_a_x = {a: np.empty(n_obj, dtype=np.float64) for a in arms}
    cen_b_y = {a: np.empty(n_obj, dtype=np.float64) for a in arms}
    cen_b_x = {a: np.empty(n_obj, dtype=np.float64) for a in arms}

    t_ren = time.time()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, d in ex.map(_render_split_chunk, tasks):
            nc = len(d["img_a"]["ep"])
            for a in arms:
                img_a[a][s0:s0+nc], mk_a[a][s0:s0+nc], psf_a[a][s0:s0+nc] = d["img_a"][a], d["mk_a"][a], d["psf_a"][a]
                img_b[a][s0:s0+nc], mk_b[a][s0:s0+nc], psf_b[a][s0:s0+nc] = d["img_b"][a], d["mk_b"][a], d["psf_b"][a]
                cen_a_y[a][s0:s0+nc], cen_a_x[a][s0:s0+nc] = d["cen_a_y"][a], d["cen_a_x"][a]
                cen_b_y[a][s0:s0+nc], cen_b_x[a][s0:s0+nc] = d["cen_b_y"][a], d["cen_b_x"][a]
                if inc_full:
                    img_f[a][s0:s0+nc], mk_f[a][s0:s0+nc], psf_f[a][s0:s0+nc] = d["img_f"][a], d["mk_f"][a], d["psf_f"][a]
    log(f"Rendered split-exposure stamps for {suite} in {time.time() - t_ren:.1f}s")

    sig_a = cat["sig"] / np.sqrt(frac_a)
    sig_b = cat["sig"] / np.sqrt(frac_b)

    # 1. cen(A) -> shape(B)
    gs_b_from_a = {
        a: run_gs_0p4_smooth(img_b[a], mk_b[a], psf_b[a], cen_a_y[a], cen_a_x[a], sig_b, cat["px"], cat["seeds"])
        for a in arms
    }
    # 2. cen(B) -> shape(A)
    gs_a_from_b = {
        a: run_gs_0p4_smooth(img_a[a], mk_a[a], psf_a[a], cen_b_y[a], cen_b_x[a], sig_a, cat["px"], cat["seeds"])
        for a in arms
    }
    # 3. Cross-coadd symmetrized (exposure-fraction weighted)
    wa_norm = frac_a / (frac_a + frac_b)
    wb_norm = frac_b / (frac_a + frac_b)
    gs_cross = {
        a: combine_cross_coadd_genshear(gs_a_from_b[a], gs_b_from_a[a], weight_a=wa_norm, weight_b=wb_norm)
        for a in arms
    }

    recipes_out: dict[str, object] = {}
    recipes_out[name_single] = _score_recipe_gs(
        gs_b_from_a["ep"], gs_b_from_a["em"], gs_b_from_a["gp"], gs_b_from_a["gm"],
        cat["pair_id"], cat["tile_id"], cat["bin_id"],
        pb["e1_true"], pb["e2_true"],
        cen_a_y["ep"], cen_a_x["ep"], cen_a_y["em"], cen_a_x["em"],
        cat["dy"], cat["dx"], cat["px"],
    )
    # Effective PSF for cross-coadd is exposure-fraction weighted PSF of A & B
    e1_cross = wa_norm * pa["e1_true"] + wb_norm * pb["e1_true"]
    e2_cross = wa_norm * pa["e2_true"] + wb_norm * pb["e2_true"]
    # Effective centroid RMS for cross-coadd (weighted RMS of cen_a and cen_b)
    cen_c_y_ep = wb_norm * cen_a_y["ep"] + wa_norm * cen_b_y["ep"]
    cen_c_x_ep = wb_norm * cen_a_x["ep"] + wa_norm * cen_b_x["ep"]
    cen_c_y_em = wb_norm * cen_a_y["em"] + wa_norm * cen_b_y["em"]
    cen_c_x_em = wb_norm * cen_a_x["em"] + wa_norm * cen_b_x["em"]
    recipes_out[name_cross] = _score_recipe_gs(
        gs_cross["ep"], gs_cross["em"], gs_cross["gp"], gs_cross["gm"],
        cat["pair_id"], cat["tile_id"], cat["bin_id"],
        e1_cross, e2_cross,
        cen_c_y_ep, cen_c_x_ep, cen_c_y_em, cen_c_x_em,
        cat["dy"], cat["dx"], cat["px"],
    )

    if inc_full and name_partial is not None:
        gs_partial = {
            a: run_gs_0p4_smooth(img_f[a], mk_f[a], psf_f[a], cen_a_y[a], cen_a_x[a], cat["sig"], cat["px"], cat["seeds"])
            for a in arms
        }
        recipes_out[name_partial] = _score_recipe_gs(
            gs_partial["ep"], gs_partial["em"], gs_partial["gp"], gs_partial["gm"],
            cat["pair_id"], cat["tile_id"], cat["bin_id"],
            pf["e1_true"], pf["e2_true"],
            cen_a_y["ep"], cen_a_x["ep"], cen_a_y["em"], cen_a_x["em"],
            cat["dy"], cat["dx"], cat["px"],
        )

    for rname, rdata in recipes_out.items():
        p_lk = rdata["pooled"]["leakage"]
        p_cal = rdata["pooled"]["calib"]
        log(
            f"  [{rname:24s}] alpha={p_lk['alpha_psf']:+.5f}+/-{p_lk['alpha_psf_err']:.5f} | "
            f"m={p_cal['m']:+.5f}+/-{p_cal['m_err']:.5f} | FoM/p={p_cal['fom_per_pair']:.3f} | "
            f"cen_rms={rdata['pooled']['cen_rms_arcsec']:.4f}\""
        )

    payload = {
        "suite": suite,
        "blinding_guardrail": "STRICTLY_INJECTED_MOCK_BALROG_ON_REAL_SKY__ZERO_REAL_GALAXY_SHEAR",
        "euclid_dr1_only": True,
        "n_tiles": cat["n_tiles"],
        "n_pairs_total": cat["n_pairs_tot"],
        "recipes": recipes_out,
        "runtime_sec": float(time.time() - t0),
    }
    out_path = OUT_DIR / f"r1_w11_suite_{suite}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    log(f"Saved {out_path} ({payload['runtime_sec']:.1f}s)")
    return payload


# ---------------------------------------------------------------------------
# Aggregation + UNIONS coadd dxi_+/xi_+ budget propagation
# ---------------------------------------------------------------------------
def _lk_from_dict(d: dict[str, object]) -> PsfLeakageSummary:
    return PsfLeakageSummary(
        alpha_psf=float(d["alpha_psf"]),
        alpha_psf_err=float(d["alpha_psf_err"]),
        alpha_1=float(d["alpha_1"]),
        alpha_2=float(d["alpha_2"]),
        alpha_same=float(d["alpha_same"]),
        alpha_same_err=float(d["alpha_same_err"]),
        alpha_sel=float(d["alpha_sel"]),
        alpha_sel_err=float(d["alpha_sel_err"]),
        mean_R=float(d["mean_R"]),
        n_pairs_total=int(d["n_pairs_total"]),
        det_frac=float(d["det_frac"]),
        mean_abs_epsf=float(d["mean_abs_epsf"]),
        jk_alpha=tuple(float(x) for x in d.get("jk_alpha", ())),
        jk_alpha_same=tuple(float(x) for x in d.get("jk_alpha_same", ())),
        jk_alpha_sel=tuple(float(x) for x in d.get("jk_alpha_sel", ())),
    )


def _cal_from_dict(d: dict[str, object]) -> RealSkyBalrogSummary:
    return RealSkyBalrogSummary(
        m=float(d["m"]),
        m_err=float(d["m_err"]),
        c1=float(d["c1"]),
        c1_err=float(d["c1_err"]),
        c2=float(d["c2"]),
        c2_err=float(d["c2_err"]),
        alpha_psf=float(d["alpha_psf"]),
        alpha_psf_err=float(d["alpha_psf_err"]),
        delta_m_size=float(d["delta_m_size"]),
        delta_m_size_err=float(d["delta_m_size_err"]),
        delta_e_size=float(d["delta_e_size"]),
        delta_e_size_err=float(d["delta_e_size_err"]),
        m_small=float(d["m_small"]),
        m_large=float(d["m_large"]),
        mean_R11=float(d["mean_R11"]),
        R_shear=float(d["R_shear"]),
        R_sel=float(d["R_sel"]),
        fom_total=float(d["fom_total"]),
        fom_per_pair=float(d["fom_per_pair"]),
        fom_per_pair_err=float(d["fom_per_pair_err"]),
        n_eff=float(d["n_eff"]),
        n_pairs_total=int(d["n_pairs_total"]),
        det_frac=float(d["det_frac"]),
        jk_m=tuple(float(x) for x in d.get("jk_m", ())),
        jk_alpha=tuple(float(x) for x in d.get("jk_alpha", ())),
        jk_delta_m_size=tuple(float(x) for x in d.get("jk_delta_m_size", ())),
        jk_fom_per_pair=tuple(float(x) for x in d.get("jk_fom_per_pair", ())),
    )


def aggregate_all() -> dict[str, object]:
    """Aggregate all 4 suites, compute correlated JK deltas, and propagate into `dxi_+/xi_+` budget."""
    all_recipes: dict[str, dict[str, object]] = {}
    for suite in SUITES:
        p = OUT_DIR / f"r1_w11_suite_{suite}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing suite output: {p}")
        data = json.loads(p.read_text())
        all_recipes.update(data["recipes"])

    # Load star-only real MegaCam rho_0, rho_1, rho_2 & M_x^2 from Wave 10 & Wave 6 (zero real galaxy shear!)
    w10 = json.loads(W10_SUMMARY_JSON.read_text())
    star_rho0 = w10["real_star_rho0_and_ep_mx2"]
    w6 = json.loads(W6_REAL_COADD_JSON.read_text())
    w6_rbf = w6["real_coadd_bmodes"]["all_real_coadd_allvisits"]["static_res_rbf"]

    theta = np.asarray(w6_rbf["theta_arcmin"], dtype=np.float64)
    r_ap = np.asarray(w6_rbf["r_ap_arcmin"], dtype=np.float64)
    rho0_xip = np.asarray(star_rho0["rho0_xip"], dtype=np.float64)
    ep_mx2 = np.asarray(star_rho0["ep_mx2"], dtype=np.float64)
    r1 = np.asarray(w6_rbf["rho1_xip"], dtype=np.float64)
    r2 = np.asarray(w6_rbf["rho2_xip"], dtype=np.float64)
    de_mx2 = np.asarray(w6_rbf["de_mx2"], dtype=np.float64)

    # Identical fiducial mock UNIONS tomographic xi_+(theta) as Wave 10 (theta >= 3')
    xi_base = 1.4e-4 * (theta / 1.0) ** (-0.78) * np.exp(-theta / 180.0)
    tomo_xi_scale = {"pooled": 1.0, "S1": 0.35, "S2": 0.85, "S3": 1.45, "S4": 2.25}
    prod_mask = theta >= 3.0

    ref_gs = all_recipes["baseline_coupled_round"]
    ref_mc = all_recipes["mcal_0.707_coupled_round"]
    ref_true = all_recipes["baseline_true_cen"]

    compact_recipes: dict[str, object] = {}
    budgets: dict[str, dict[str, object]] = {}
    contrasts_vs_coupled_gs: dict[str, dict[str, object]] = {}
    contrasts_vs_mcal: dict[str, dict[str, object]] = {}
    contrasts_vs_true_cen: dict[str, dict[str, object]] = {}

    for rname, rdata in all_recipes.items():
        compact_recipes[rname] = {}
        budgets[rname] = {}
        contrasts_vs_coupled_gs[rname] = {}
        contrasts_vs_mcal[rname] = {}
        contrasts_vs_true_cen[rname] = {}

        for sc in ("pooled",) + BINS:
            lk = _lk_from_dict(rdata[sc]["leakage"])
            cal = _cal_from_dict(rdata[sc]["calib"])
            compact_recipes[rname][sc] = {
                "alpha_psf": lk.alpha_psf,
                "alpha_psf_err": lk.alpha_psf_err,
                "alpha_same": lk.alpha_same,
                "alpha_same_err": lk.alpha_same_err,
                "alpha_sel": lk.alpha_sel,
                "alpha_sel_err": lk.alpha_sel_err,
                "m": cal.m,
                "m_err": cal.m_err,
                "c1": cal.c1,
                "c1_err": cal.c1_err,
                "mean_R11": cal.mean_R11,
                "fom_per_pair": cal.fom_per_pair,
                "fom_per_pair_err": cal.fom_per_pair_err,
                "sigma_e_eff": float(rdata[sc]["sigma_e_eff"]),
                "det_frac": cal.det_frac,
                "n_eff": cal.n_eff,
                "cen_rms_px": float(rdata[sc]["cen_rms_px"]),
                "cen_rms_arcsec": float(rdata[sc]["cen_rms_arcsec"]),
            }

            # Correlated tile-JK contrasts vs baseline_coupled_round, mcal_0.707, baseline_true_cen
            # Put d_*_lk second so the +-e_PSF CRN delta_alpha/delta_alpha_err is preserved (not clobbered by +-g arm).
            d_gs_lk = compute_psf_leakage_delta(lk, _lk_from_dict(ref_gs[sc]["leakage"]))
            d_gs_cal = asdict(compute_balrog_arm_delta(cal, _cal_from_dict(ref_gs[sc]["calib"])))
            contrasts_vs_coupled_gs[rname][sc] = {**d_gs_cal, **d_gs_lk}

            d_mc_lk = compute_psf_leakage_delta(lk, _lk_from_dict(ref_mc[sc]["leakage"]))
            d_mc_cal = asdict(compute_balrog_arm_delta(cal, _cal_from_dict(ref_mc[sc]["calib"])))
            contrasts_vs_mcal[rname][sc] = {**d_mc_cal, **d_mc_lk}

            d_tr_lk = compute_psf_leakage_delta(lk, _lk_from_dict(ref_true[sc]["leakage"]))
            d_tr_cal = asdict(compute_balrog_arm_delta(cal, _cal_from_dict(ref_true[sc]["calib"])))
            contrasts_vs_true_cen[rname][sc] = {**d_tr_cal, **d_tr_lk}

            # Propagate into UNIONS dxi_+/xi_+ budget (theta >= 3')
            xi_sc = xi_base * tomo_xi_scale[sc]
            b_full = compute_psf_leakage_xi_budget(
                lk.alpha_psf, theta[prod_mask], rho0_xip[prod_mask], r1[prod_mask], r2[prod_mask],
                xi_sc[prod_mask], beta=1.0, budget_frac=0.003,
                r_ap_arcmin=r_ap, ep_mx2=ep_mx2, de_mx2=de_mx2,
            )
            budgets[rname][sc] = asdict(b_full)

    summary = {
        "schema_version": "unions.r1_w11_practical_decoupled_centroiding.v1",
        "blinding_guardrail": "STRICTLY_INJECTED_MOCK_BALROG_AND_REAL_PSF_STARS_ONLY__ZERO_REAL_GALAXY_SHEAR",
        "euclid_dr1_only": True,
        "psf_model": "static_res_rbf",
        "n_tiles": 20,
        "n_pairs_total": 8000,
        "n_galaxies_per_arm": 16000,
        "recipes": compact_recipes,
        "contrasts_vs_coupled_gs": contrasts_vs_coupled_gs,
        "contrasts_vs_mcal_0p707": contrasts_vs_mcal,
        "contrasts_vs_true_cen": contrasts_vs_true_cen,
        "xi_plus_budgets_ge_3arcmin": budgets,
    }
    def _sanitize_json(obj: object) -> object:
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    out_path = OUT_DIR / "r1_w11_practical_decoupled_centroiding_summary.json"
    out_path.write_text(json.dumps(_sanitize_json(summary), indent=2, allow_nan=False))
    log(f"Wrote aggregated summary to {out_path}")

    # Print crisp scorecard
    log("=== WAVE 11 SCORECARD (pooled / S4) ===")
    for rname in compact_recipes:
        rp = compact_recipes[rname]["pooled"]
        r4 = compact_recipes[rname]["S4"]
        bp = budgets[rname]["pooled"]["max_abs_frac_leakage"] * 100.0
        b4 = budgets[rname]["S4"]["max_abs_frac_leakage"] * 100.0
        fom_ret_p = contrasts_vs_coupled_gs[rname]["pooled"]["fom_ratio"] * 100.0
        fom_ret_4 = contrasts_vs_coupled_gs[rname]["S4"]["fom_ratio"] * 100.0
        fom_mc_p = contrasts_vs_mcal[rname]["pooled"]["fom_ratio"]
        fom_mc_4 = contrasts_vs_mcal[rname]["S4"]["fom_ratio"]
        log(
            f"  {rname:24s} | a_p={rp['alpha_psf']:+.4f} a_S4={r4['alpha_psf']:+.4f} | "
            f"dxi_p={bp:5.3f}% dxi_S4={b4:5.3f}% | m_p={rp['m']:+.4f} | "
            f"FoM_ret={fom_ret_p:5.1f}% (S4 {fom_ret_4:5.1f}%) | vs_mcal={fom_mc_p:.3f}x (S4 {fom_mc_4:.3f}x)"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="River 1 Wave 11: Practical UNIONS decoupled centroiding benchmark")
    parser.add_argument("--suite", choices=SUITES, help="Run one of the 4 suites")
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--aggregate", action="store_true", help="Aggregate all 4 suites and compute dxi_+/xi_+ budget")
    args = parser.parse_args()

    if args.suite:
        if args.suite == "full_and_ext":
            run_suite_full_and_ext(n_tiles=args.n_tiles, n_workers=args.n_workers)
        else:
            run_suite_split(args.suite, n_tiles=args.n_tiles, n_workers=args.n_workers)
    elif args.aggregate:
        aggregate_all()
    else:
        parser.error("Specify either --suite <suite> or --aggregate")


if __name__ == "__main__":
    main()
