#!/usr/bin/env python3
"""River 1 Wave 9: Co-Sheared Euclid DR1 Blends, Sub-0.5% S1-S4 Real-Sky Balrog
Calibration, Physical Decomposition, and Chromatic Sensitivity (`genshear` vs `metacal`).

Extends River 1 Wave 8 (`b016e99`) with:
  1. Per-bin scaled pair counts across 20 diverse real UNIONS CFIS MegaCam tiles
     (S1: 3,000, S2: 6,000, S3: 6,000, S4: 12,000 pairs = 27,000 pairs = 54,000
     galaxies/shear-arm) + exact per-object CRN `fixnoise` seeding in `ngmix`
     Metacal so `gs_0.4_smooth` achieves sub-0.5% precision (`sigma_m <= 0.005`)
     in EVERY tomographic bin `S1-S4` and `mcal_0.707` achieves sub-percent precision.
  2. Euclid DR1-calibrated co-sheared same-z physical companions (strictly Euclid
     DR1 from Delta Burst 9 `burst9_dr1_empirical_samples.npz` — ZERO Q1!),
     shearing both the companion profile and the primary-companion separation
     vector under `g_app = +-0.02`, compared against matched unsheared companions
     on real noise-replaced uberseg sky.
  3. Exact physical decomposition of real-sky `m(S1-S4)` into:
       (a) isolated sky-noise + smooth-weight / `R_sel` + `static_res_rbf` PSF,
       (b) unsheared real-sky chance-projection neighbors + uberseg masking
           (with sensitivity to `detect_sigma=2.5` and `dilate_px=2`), and
       (c) co-sheared Euclid DR1 physical companions (both 100%-blend mitigation
           fraction and population-level `p_phys(S1-S4)` calibration).
  4. Delta Burst 11 tomographic MegaCam chromatic PSF size shifts `dT_PSF(S1-S4)`
     (unmitigated 4000A-break shift & 2-color corrected residual) injected with
     exact CRN to test whether `gs_0.4_smooth`'s `T/T_PSF > 0.4` galaxies suffer
     amplified chromatic shear bias relative to `mcal_0.707`.

HARD BLINDING WALL: Strictly injected-mock Balrog sources on real UNIONS sky
backgrounds. ZERO real galaxy-galaxy E-mode shear auto-spectra or cosmology!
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
    ChromaticPsfShiftSpec,
    RealSkyBalrogSummary,
    apply_chromatic_psf_size_shift,
    apply_coshear_offset,
    build_default_megacam_dither,
    build_dr1_blend_prior_transfer_table,
    build_uberseg_mask,
    calibrate_genshear_real_sky,
    calibrate_metacal_real_sky,
    compute_balrog_arm_delta,
    compute_coshear_mitigation,
    eval_static_optical_template,
    fit_epoch_template_bank,
    fit_static_template_residual_psf,
    moffat_fwhm_from_T,
    predict_static_template_residual_psf,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
G_TRUE = 0.02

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
ESTIMATORS = ("mcal_0.707", "mcal_0.4", "gs_0.707", "gs_0.4", "gs_0.4_smooth")
SEED = 2026121590

# Per-bin pair counts per tile across 20 real UNIONS tiles:
# Group A (full precision): 3k / 6k / 6k / 12k pairs = 27,000 pairs (54,000 gals/shear-arm)
PAIRS_PER_TILE_FULL = {"S1": 150, "S2": 300, "S3": 300, "S4": 600}
# Group B (exact-CRN differential arms): first 100 pairs/bin/tile = 2k/bin = 8,000 pairs
PAIRS_PER_TILE_CRN = {"S1": 100, "S2": 100, "S3": 100, "S4": 100}

# Delta Burst 9 Euclid DR1 Wide North (VIS < 25.0) + 183.9 deg^2 north_h225 photo-z split
# Primary convention: f_phys_eff = f_phys + 0.5 * f_mid (ZERO Q1!)
DR1_F_UNREC = {"S1": 0.0688, "S2": 0.0718, "S3": 0.1130, "S4": 0.1782}
DR1_F_PHYS_STRICT = {"S1": 0.341, "S2": 0.396, "S3": 0.378, "S4": 0.516}
DR1_F_MID = {"S1": 0.209, "S2": 0.290, "S3": 0.277, "S4": 0.342}
DR1_P_PHYS_PRIMARY = {
    b: DR1_F_UNREC[b] * (DR1_F_PHYS_STRICT[b] + 0.5 * DR1_F_MID[b]) for b in BINS
}

# Delta Burst 11 real 7.75M MegaCam PSFEx-star chromatic PSF size shifts (dT_PSF / T_PSF)
CHROM_UNMITIGATED = ChromaticPsfShiftSpec(
    name="unmitigated_4000A_break",
    mean_dt_over_t={"S1": 0.002057, "S2": -0.000482, "S3": -0.002174, "S4": 0.000088},
    rms_dt_over_t={"S1": 0.002663, "S2": 0.002266, "S3": 0.003810, "S4": 0.002914},
)
# Unquantized tomographic 2-color residual (removing Burst 11 Caveat #1's -0.70e-3 dz=0.1 artifact in S2)
CHROM_2COL_CORR = ChromaticPsfShiftSpec(
    name="tomo_2col_corrected",
    mean_dt_over_t={"S1": -0.000195, "S2": -0.000209, "S3": -0.000199, "S4": 0.000042},
    rms_dt_over_t={"S1": 0.001296, "S2": 0.001533, "S3": 0.002050, "S4": 0.001780},
)

ARM_CONFIGS: dict[str, dict[str, object]] = {
    # Group A: Full-precision S1-S4 (sub-0.5% per bin for gs_0.4_smooth)
    "syn_isolated__static_res_rbf": {
        "group": "full", "sky_mode": "syn_matched", "companion_mode": "none",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "none",
    },
    "real_uberseg_nom__static_res_rbf": {
        "group": "full", "sky_mode": "real_uberseg", "companion_mode": "none",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "none",
    },
    "real_uberseg_dr1_coshear__static_res_rbf": {
        "group": "full", "sky_mode": "real_uberseg", "companion_mode": "dr1_pop_coshear",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "none",
    },
    # Group B: Exact-CRN controlled physical decomposition & chromatic sensitivity (exact n_pb=100)
    "real_uberseg_nom_crn100__static_res_rbf": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "none",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "none",
    },
    "blend100_coshear__real_uberseg": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "coshear",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "none",
    },
    "blend100_unsheared__real_uberseg": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "unsheared",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "none",
    },
    "real_uberseg_thresh25__static_res_rbf": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "none",
        "detect_sigma": 2.5, "dilate_px": 0, "chrom_mode": "none",
    },
    "real_uberseg_dilate2__static_res_rbf": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "none",
        "detect_sigma": 3.5, "dilate_px": 2, "chrom_mode": "none",
    },
    "chrom_unmitigated__real_uberseg": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "none",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "unmitigated",
    },
    "chrom_2col_corr__real_uberseg": {
        "group": "crn100", "sky_mode": "real_uberseg", "companion_mode": "none",
        "detect_sigma": 3.5, "dilate_px": 0, "chrom_mode": "2col_corr",
    },
}
ARMS = tuple(ARM_CONFIGS.keys())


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


def simulate_tile_bin_coadd_psfs(
    tile_info: dict[str, object],
    n_pairs: int,
    truth_bank,
    prior_bank,
    pool: dict[str, np.ndarray],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    """Simulate realistic 5-exp dithered MegaCam coadd truth & `static_res_rbf` PSF moments.

    Galaxy positions are drawn from a per-`(tile, bin)` RNG after the exposure-level
    star fields, so the first `100` pairs are bit-identical whether `n_pairs=100`
    or `n_pairs=600`!
    """
    rng_exp = np.random.default_rng(seed)
    rng_pos = np.random.default_rng(seed + 7777)
    dither = build_default_megacam_dither(n_exp=N_EXP)
    half_fov_x = 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
    half_fov_y = 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)
    fov_lim = 0.42 * min(half_fov_x, half_fov_y)

    iq_tile = float(tile_info["iqfinal"])
    T_tile = 2.0 * (iq_tile / 2.35482) ** 2

    # Draw sequentially per pair so prefix [:100] is bit-identical across n_pairs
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

    return {
        "T_true": np.sum(wn * exp_T_t, axis=1),
        "e1_true": np.sum(wn * exp_e1_t, axis=1),
        "e2_true": np.sum(wn * exp_e2_t, axis=1),
        "T_mod": np.clip(np.sum(wn * exp_T_m, axis=1), 0.04, 1.2),
        "e1_mod": np.clip(np.sum(wn * exp_e1_m, axis=1), -0.30, 0.30),
        "e2_mod": np.clip(np.sum(wn * exp_e2_m, axis=1), -0.30, 0.30),
    }


def extract_real_sky_stamps_for_tile_bin(
    tile_info: dict[str, object],
    n_pairs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut `n_pairs` valid 65x65 real UNIONS sky stamps sequentially (prefix CRN-invariant)."""
    rng = np.random.default_rng(seed)
    half = STAMP_SIZE // 2
    margin = 500
    n1, n2 = int(tile_info["naxis1"]), int(tile_info["naxis2"])
    sat = float(tile_info["saturate"])
    med = float(tile_info["sky_med_adu"])

    stamps = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    masks = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=bool)

    with fits.open(tile_info["path"], memmap=True) as hdul:
        data = hdul[0].data
        got = 0
        attempts = 0
        max_attempts = n_pairs * 25
        while got < n_pairs and attempts < max_attempts:
            attempts += 1
            cx = int(rng.integers(margin, n1 - margin))
            cy = int(rng.integers(margin, n2 - margin))
            cut = np.asarray(data[cy - half : cy + half + 1, cx - half : cx + half + 1], dtype=np.float32)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            bad = (~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)
            if np.any(bad[half - 5 : half + 6, half - 5 : half + 6]):
                continue
            stamps[got] = np.where(bad, 0.0, cut - med)
            masks[got] = bad
            got += 1
    if got < n_pairs:
        raise RuntimeError(f"Tile {tile_info['tile_id']}: only extracted {got}/{n_pairs} valid sky stamps")
    return stamps, masks


def _render_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render 1p/1m galaxy (+ optional co-sheared/unsheared DR1 companion) stamps and uberseg."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        s0, sky_mode, companion_mode, detect_sigma, dilate_px,
        flux, hlr, sersic_n, e1, e2, dx_sub, dy_sub,
        has_comp, c_flux, c_hlr, c_n, c_e1, c_e2, c_dx, c_dy,
        T_true, e1_true, e2_true, T_mod, e1_mod, e2_mod,
        sky_stamps, sky_masks, sigma_sky, gain, px_scale, seeds,
    ) = args
    n_c = len(flux)
    img_1p = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    img_1m = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mk_1p = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_1m = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mc_img_1p = np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_img_1m = np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_mk_1p = np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    mc_mk_1m = np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    psf_stamps = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    has_neigh = np.zeros(n_c, dtype=bool)
    frac_masked = np.zeros(n_c, dtype=np.float32)

    half = (STAMP_SIZE - 1) / 2.0
    c0 = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    c1 = c0 + MCAL_STAMP_SIZE

    for i in range(n_c):
        sc = float(px_scale[i])
        sig = float(sigma_sky[i])
        gn = max(float(gain[i]), 1.0)
        rng_i = np.random.default_rng(int(seeds[i]))

        fwhm_t = moffat_fwhm_from_T(float(T_true[i]), beta=PSF_BETA)
        psf_t = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t).shear(g1=float(e1_true[i]), g2=float(e2_true[i]))

        fwhm_m = moffat_fwhm_from_T(float(T_mod[i]), beta=PSF_BETA)
        psf_m = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m).shear(g1=float(e1_mod[i]), g2=float(e2_mod[i]))
        p_arr = psf_m.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array.astype(np.float32)
        p_sum = float(np.sum(p_arr))
        if p_sum > 0:
            p_arr /= p_sum
        psf_stamps[i] = p_arr

        if sky_mode == "syn_matched":
            bg = rng_i.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            bmk = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=bool)
        else:
            bg = sky_stamps[i]
            bmk = sky_masks[i]
        z_shot = rng_i.standard_normal(size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_repl = rng_i.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)

        gal_base = galsim.Sersic(
            n=float(sersic_n[i]),
            half_light_radius=float(hlr[i]),
            flux=float(flux[i]),
            trunc=4.5 * float(hlr[i]),
        ).shear(g1=float(e1[i]), g2=float(e2[i]))

        use_comp = bool(has_comp[i]) and (companion_mode != "none")
        if use_comp:
            comp_base = galsim.Sersic(
                n=float(c_n[i]),
                half_light_radius=float(c_hlr[i]),
                flux=float(c_flux[i]),
                trunc=4.5 * float(c_hlr[i]),
            ).shear(g1=float(c_e1[i]), g2=float(c_e2[i]))
            cdx0, cdy0 = float(c_dx[i]), float(c_dy[i])

        for arm_idx, g_app in enumerate((+G_TRUE, -G_TRUE)):
            g_sh = gal_base.shear(g1=g_app, g2=0.0)
            if use_comp:
                if companion_mode in ("coshear", "dr1_pop_coshear"):
                    cdx_s, cdy_s = apply_coshear_offset(cdx0, cdy0, g1=g_app, g2=0.0)
                    c_sh = comp_base.shear(g1=g_app, g2=0.0).shift(float(cdx_s), float(cdy_s))
                elif companion_mode == "unsheared":
                    c_sh = comp_base.shift(cdx0, cdy0)
                else:
                    raise ValueError(f"Unknown companion_mode: {companion_mode}")
                scene = (g_sh + c_sh).shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)
            else:
                scene = g_sh.shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)

            conv = galsim.Convolve([scene, psf_t])
            gal_im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto").array.astype(np.float32)
            shot = z_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
            comb = bg + gal_im + shot

            if sky_mode == "real_uberseg":
                ub = build_uberseg_mask(
                    comb,
                    sigma_sky=sig,
                    base_mask=bmk,
                    center=(half + float(dy_sub[i]), half + float(dx_sub[i])),
                    detect_sigma=float(detect_sigma),
                    dilate_px=int(dilate_px),
                )
                mk = ub.mask
                if arm_idx == 0:
                    has_neigh[i] = ub.has_neighbor
                    frac_masked[i] = ub.frac_masked
                # DES Y3/Y6 noise-replacement uberseg for BOTH genshear and ngmix Metacal
                comb_gs = np.where(mk, z_repl, comb).astype(np.float32)
                comb_gs = np.where(bmk, 0.0, comb_gs).astype(np.float32)
                mk_gs = bmk
                comb_mc = np.where(mk, z_repl, comb)[c0:c1, c0:c1].astype(np.float32)
            else:
                mk = bmk
                mk_gs = bmk
                comb_gs = np.where(mk, 0.0, comb).astype(np.float32)
                comb_mc = np.where(mk, z_repl, comb)[c0:c1, c0:c1].astype(np.float32)

            if arm_idx == 0:
                img_1p[i] = comb_gs
                mk_1p[i] = mk_gs
                mc_img_1p[i] = comb_mc
                mc_mk_1p[i] = mk[c0:c1, c0:c1]
            else:
                img_1m[i] = comb_gs
                mk_1m[i] = mk_gs
                mc_img_1m[i] = comb_mc
                mc_mk_1m[i] = mk[c0:c1, c0:c1]

    return s0, {
        "img_1p": img_1p,
        "img_1m": img_1m,
        "mk_1p": mk_1p,
        "mk_1m": mk_1m,
        "mc_img_1p": mc_img_1p,
        "mc_img_1m": mc_img_1m,
        "mc_mk_1p": mc_mk_1p,
        "mc_mk_1m": mc_mk_1m,
        "psf": psf_stamps,
        "has_neigh": has_neigh,
        "frac_masked": frac_masked,
    }


def _metacal_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix GaussFit Metacal with exact per-object CRN `fixnoise` seeding."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs, mks, psfs, dx_sub, dy_sub, sigma_sky, px_scale, obj_seeds = args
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
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        # Exact per-object CRN: re-seed shared RandomState identically for 1p and 1m!
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        mk = mks[i]
        h = MCAL_STAMP_SIZE // 2
        if np.any(mk[h - 3 : h + 4, h - 3 : h + 4]):
            continue
        im = imgs[i].astype(np.float64)
        sig = float(sigma_sky[i])
        wgt = np.where(mk, 0.0, 1.0 / (sig * sig)).astype(np.float64)
        sc = float(px_scale[i])
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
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
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
    n_workers: int,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs)
    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        tasks.append((
            s0, imgs[s0:s1], mks[s0:s1], psfs[s0:s1],
            dx_sub[s0:s1], dy_sub[s0:s1], sigma_sky[s0:s1], px_scale[s0:s1],
            obj_seeds[s0:s1],
        ))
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


def run_genshear_all_configs(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Run genshear Moments for gs_0.707, gs_0.4, and gs_0.4_smooth (all + small/large)."""
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([half + dy_sub, half + dx_sub])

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

    specs = {
        "gs_0.707": {"snr": (10.0, 500.0), "t_min": 0.707, "t_split": 1.70, "t_max": 9.0, "delta": 0.075},
        "gs_0.4": {"snr": (10.0, 500.0), "t_min": 0.40, "t_split": 1.35, "t_max": 9.0, "delta": 0.075},
        "gs_0.4_smooth": {"snr": (12.5, 500.0), "t_min": 0.40, "t_split": 1.35, "t_max": 9.0, "delta": 0.25},
    }

    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for name, sp in specs.items():
        out[name] = {}
        for part, (t_lo, t_hi) in (
            ("all", (sp["t_min"], sp["t_max"])),
            ("small", (sp["t_min"], sp["t_split"])),
            ("large", (sp["t_split"], sp["t_max"])),
        ):
            cfg = GsConfig(
                estimator="moments",
                selection=GsSelection(snr=sp["snr"], size=(t_lo, t_hi), delta=sp["delta"]),
                batch_size=256,
                epoch_budget=512,
            )
            est = gs_measure(batch, cfg)
            out[name][part] = {
                "e1": np.asarray(est.e[:, 0], dtype=np.float64),
                "e2": np.asarray(est.e[:, 1], dtype=np.float64),
                "w": np.asarray(est.w, dtype=np.float64),
                "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
                "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
                "flags": np.asarray(est.flags, dtype=np.int32),
            }
    return out


def _subset_dict(d: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def _calibrate_scopes(
    gs_1p: dict,
    gs_1m: dict,
    mc_1p: dict,
    mc_1m: dict,
    pair_id_all: np.ndarray,
    tile_id_all: np.ndarray,
    bin_id_all: np.ndarray,
    e1_t_all: np.ndarray,
    e2_t_all: np.ndarray,
    base_mask: np.ndarray,
) -> dict[str, dict[str, dict[str, object]]]:
    results: dict[str, dict[str, dict[str, object]]] = {}
    scopes = [("pooled", base_mask)] + [(bname, base_mask & (bin_id_all == bi)) for bi, bname in enumerate(BINS)]
    for scope_name, scope_mask in scopes:
        results[scope_name] = {}
        pid_s = pair_id_all[scope_mask]
        tid_s = tile_id_all[scope_mask]
        ep1_s = e1_t_all[scope_mask]
        ep2_s = e2_t_all[scope_mask]

        for gs_name in ("gs_0.707", "gs_0.4", "gs_0.4_smooth"):
            gp = {part: _subset_dict(gs_1p[gs_name][part], scope_mask) for part in ("all", "small", "large")}
            gm = {part: _subset_dict(gs_1m[gs_name][part], scope_mask) for part in ("all", "small", "large")}
            s_gs = calibrate_genshear_real_sky(gp, gm, pid_s, e1_psf=ep1_s, e2_psf=ep2_s, tile_id=tid_s, g_true=G_TRUE)
            results[scope_name][gs_name] = asdict(s_gs)

        mp = _subset_dict(mc_1p, scope_mask)
        mm = _subset_dict(mc_1m, scope_mask)
        for mc_name, sc_cut in (("mcal_0.707", 0.707), ("mcal_0.4", 0.4)):
            s_mc = calibrate_metacal_real_sky(
                mp, mm, pid_s, size_cut=sc_cut, e1_psf=ep1_s, e2_psf=ep2_s, tile_id=tid_s, g_true=G_TRUE
            )
            results[scope_name][mc_name] = asdict(s_mc)
    return results


def run_arm(arm: str, n_tiles: int, n_workers: int) -> dict[str, object]:
    t0 = time.time()
    cfg = ARM_CONFIGS[arm]
    group = str(cfg["group"])
    sky_mode = str(cfg["sky_mode"])
    companion_mode = str(cfg["companion_mode"])
    detect_sigma = float(cfg["detect_sigma"])
    dilate_px = int(cfg["dilate_px"])
    chrom_mode = str(cfg["chrom_mode"])

    pairs_per_bin_tile = PAIRS_PER_TILE_FULL if group == "full" else PAIRS_PER_TILE_CRN
    pairs_per_tile = sum(pairs_per_bin_tile.values())
    log(
        f"=== Wave 9 Arm {arm} (group={group}, sky={sky_mode}, comp={companion_mode}, "
        f"det_sig={detect_sigma}, dilate={dilate_px}, chrom={chrom_mode}, "
        f"pairs/tile={pairs_per_bin_tile}, workers={n_workers}) ==="
    )

    tiles = select_diverse_unions_tiles(n_tiles=n_tiles)
    log(
        f"Selected {len(tiles)} diverse real UNIONS tiles: IQFINAL=[{tiles[0]['iqfinal']:.3f}, {tiles[-1]['iqfinal']:.3f}], "
        f"Dec=[{min(t['dec'] for t in tiles):.1f}, {max(t['dec'] for t in tiles):.1f}]"
    )

    truth_bank, prior_bank, pool = build_disjoint_psf_banks()
    burst9 = dict(np.load(BURST9_NPZ))

    n_pairs_tot = len(tiles) * pairs_per_tile
    n_obj_tot = 2 * n_pairs_tot

    flux_all = np.empty(n_obj_tot, dtype=np.float64)
    hlr_all = np.empty(n_obj_tot, dtype=np.float64)
    n_all = np.empty(n_obj_tot, dtype=np.float64)
    e1_all = np.empty(n_obj_tot, dtype=np.float64)
    e2_all = np.empty(n_obj_tot, dtype=np.float64)
    dx_all = np.empty(n_obj_tot, dtype=np.float64)
    dy_all = np.empty(n_obj_tot, dtype=np.float64)

    has_comp_all = np.zeros(n_obj_tot, dtype=bool)
    c_flux_all = np.zeros(n_obj_tot, dtype=np.float64)
    c_hlr_all = np.full(n_obj_tot, 0.3, dtype=np.float64)
    c_n_all = np.ones(n_obj_tot, dtype=np.float64)
    c_e1_all = np.zeros(n_obj_tot, dtype=np.float64)
    c_e2_all = np.zeros(n_obj_tot, dtype=np.float64)
    c_dx_all = np.zeros(n_obj_tot, dtype=np.float64)
    c_dy_all = np.zeros(n_obj_tot, dtype=np.float64)

    T_t_all = np.empty(n_obj_tot, dtype=np.float64)
    e1_t_all = np.empty(n_obj_tot, dtype=np.float64)
    e2_t_all = np.empty(n_obj_tot, dtype=np.float64)
    T_m_all = np.empty(n_obj_tot, dtype=np.float64)
    e1_m_all = np.empty(n_obj_tot, dtype=np.float64)
    e2_m_all = np.empty(n_obj_tot, dtype=np.float64)
    sig_all = np.empty(n_obj_tot, dtype=np.float64)
    gain_all = np.empty(n_obj_tot, dtype=np.float64)
    px_all = np.empty(n_obj_tot, dtype=np.float64)
    pair_id_all = np.empty(n_obj_tot, dtype=np.int64)
    tile_id_all = np.empty(n_obj_tot, dtype=np.int64)
    bin_id_all = np.empty(n_obj_tot, dtype=np.int8)
    is_crn100_all = np.zeros(n_obj_tot, dtype=bool)
    seeds_all = np.empty(n_obj_tot, dtype=np.int64)
    sky_stamps_all = (
        np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
        if sky_mode != "syn_matched"
        else np.zeros((1, 1, 1), dtype=np.float32)
    )
    sky_masks_all = (
        np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
        if sky_mode != "syn_matched"
        else np.zeros((1, 1, 1), dtype=bool)
    )

    chrom_spec = (
        CHROM_UNMITIGATED if chrom_mode == "unmitigated"
        else (CHROM_2COL_CORR if chrom_mode == "2col_corr" else None)
    )

    p_cursor = 0
    for ti, tinfo in enumerate(tiles):
        sig_t = float(tinfo["sigma_sky_adu"])
        gain_t = float(tinfo["gain"])
        sc_t = float(tinfo["pixel_scale"])

        for bi, bname in enumerate(BINS):
            n_pb = int(pairs_per_bin_tile[bname])
            # Strictly per-(tile, bin) deterministic seeds so prefix [:100] is bit-identical across ALL arms!
            tb_key = ti * 10 + bi
            rng_gal = np.random.default_rng(SEED + tb_key * 100003)
            rng_comp = np.random.default_rng(SEED + 3000000 + tb_key * 100003)
            rng_ch = np.random.default_rng(SEED + 6000000 + tb_key * 100003)

            psf_tb = simulate_tile_bin_coadd_psfs(
                tinfo, n_pb, truth_bank, prior_bank, pool,
                seed=SEED + 500000 + tb_key * 1009,
            )
            if sky_mode != "syn_matched":
                st_sky, mk_sky = extract_real_sky_stamps_for_tile_bin(
                    tinfo, n_pb, seed=SEED + 900000 + tb_key * 1013
                )

            # Draw primary Euclid DR1 galaxies sequentially (prefix-invariant!)
            hlr_p = np.asarray(burst9[f"dr1_{bname}_hlr"], dtype=np.float64)
            n_p = np.asarray(burst9[f"dr1_{bname}_n"], dtype=np.float64)
            e_p = np.asarray(burst9[f"dr1_{bname}_e"], dtype=np.float64)
            snr_p = np.asarray(burst9[f"dr1_{bname}_snr"], dtype=np.float64)
            ok = (
                np.isfinite(hlr_p) & (hlr_p >= 0.08) & (hlr_p <= 1.80)
                & np.isfinite(n_p) & np.isfinite(e_p)
                & np.isfinite(snr_p) & (snr_p >= 8.0) & (snr_p <= 350.0)
            )
            valid_idx = np.flatnonzero(ok)
            idx = valid_idx[rng_gal.integers(0, len(valid_idx), size=n_pb)]
            hlr_d = np.clip(hlr_p[idx], 0.10, 1.50)
            n_d = np.clip(n_p[idx], 0.50, 4.00)
            e_abs = np.clip(e_p[idx], 0.0, 0.70)
            snr_d = snr_p[idx]
            # Draw (phi, dx, dy) row-wise so prefix [:100] is bit-identical across n_pb
            u_row = rng_gal.random(size=(n_pb, 3))
            phi = u_row[:, 0] * np.pi
            dx_0 = u_row[:, 1] - 0.5
            dy_0 = u_row[:, 2] - 0.5
            e1_0 = e_abs * np.cos(2.0 * phi)
            e2_0 = e_abs * np.sin(2.0 * phi)

            sig_gal = hlr_d / 1.18
            sig_psf = float(tinfo["iqfinal"]) / 2.35482
            n_eff_pix = 4.0 * np.pi * (sig_gal**2 + sig_psf**2) / (sc_t**2)
            flux_d = snr_d * sig_t * np.sqrt(n_eff_pix)

            # Draw Euclid DR1 physical same-z companion parameters (strictly DR1, ZERO Q1)
            cp_sep = np.asarray(burst9[f"pair_{bname}_phys_sep"], dtype=np.float64)
            cp_fr = np.asarray(burst9[f"pair_{bname}_phys_fr"], dtype=np.float64)
            cp_hlr2 = np.asarray(burst9[f"pair_{bname}_phys_hlr2"], dtype=np.float64)
            cp_n2 = np.asarray(burst9[f"pair_{bname}_phys_n2"], dtype=np.float64)
            cp_e2 = np.asarray(burst9[f"pair_{bname}_phys_e2"], dtype=np.float64)
            ok_c = (
                np.isfinite(cp_sep) & (cp_sep >= 0.30) & (cp_sep <= 3.00)
                & np.isfinite(cp_fr) & (cp_fr >= 0.05) & (cp_fr <= 1.00)
                & np.isfinite(cp_hlr2) & (cp_hlr2 >= 0.08) & (cp_hlr2 <= 1.80)
                & np.isfinite(cp_n2) & np.isfinite(cp_e2)
            )
            vc_idx = np.flatnonzero(ok_c)
            cidx = vc_idx[rng_comp.integers(0, len(vc_idx), size=n_pb)]
            c_row = rng_comp.random(size=(n_pb, 3))
            theta_sep = c_row[:, 0] * 2.0 * np.pi
            phi_c = c_row[:, 1] * np.pi
            u_has = c_row[:, 2]

            sep_d = np.clip(cp_sep[cidx], 0.30, 3.00)
            fr_d = np.clip(cp_fr[cidx], 0.05, 1.00)
            chl_d = np.clip(cp_hlr2[cidx], 0.10, 1.50)
            cn_d = np.clip(cp_n2[cidx], 0.50, 4.00)
            ce_abs = np.clip(cp_e2[cidx], 0.0, 0.70)
            c_e1_0 = ce_abs * np.cos(2.0 * phi_c)
            c_e2_0 = ce_abs * np.sin(2.0 * phi_c)
            c_dx_0 = sep_d * np.cos(theta_sep)
            c_dy_0 = sep_d * np.sin(theta_sep)
            c_flux_d = flux_d * fr_d

            if companion_mode in ("coshear", "unsheared"):
                hc_d = np.ones(n_pb, dtype=bool)
            elif companion_mode == "dr1_pop_coshear":
                hc_d = u_has < DR1_P_PHYS_PRIMARY[bname]
            else:
                hc_d = np.zeros(n_pb, dtype=bool)

            # Optional Burst 11 tomographic MegaCam chromatic PSF size shift
            T_true_tb = psf_tb["T_true"].copy()
            if chrom_spec is not None:
                dt_frac = (
                    float(chrom_spec.mean_dt_over_t[bname])
                    + rng_ch.normal(0.0, float(chrom_spec.rms_dt_over_t[bname]), size=n_pb)
                )
                T_true_tb = apply_chromatic_psf_size_shift(T_true_tb, dt_frac)

            # Place 0-deg at even and 90-deg at odd indices
            p0 = p_cursor
            p1 = p_cursor + n_pb
            p_cursor = p1
            s_even = slice(2 * p0, 2 * p1, 2)
            s_odd = slice(2 * p0 + 1, 2 * p1, 2)
            local_k = np.arange(n_pb, dtype=np.int64)
            # Deterministic per-(tile, bin, local_k) pair_id & object seed (prefix-invariant!)
            pids = tb_key * 10000 + local_k
            crn_flag = local_k < int(PAIRS_PER_TILE_CRN[bname])

            for sl, sign_e, dx_v, dy_v, cdx_v, cdy_v, rot_off in (
                (s_even, +1.0, dx_0, dy_0, c_dx_0, c_dy_0, 0),
                (s_odd, -1.0, -dy_0, dx_0, -c_dy_0, c_dx_0, 1),
            ):
                flux_all[sl] = flux_d
                hlr_all[sl] = hlr_d
                n_all[sl] = n_d
                e1_all[sl] = sign_e * e1_0
                e2_all[sl] = sign_e * e2_0
                dx_all[sl] = dx_v
                dy_all[sl] = dy_v

                has_comp_all[sl] = hc_d
                c_flux_all[sl] = c_flux_d
                c_hlr_all[sl] = chl_d
                c_n_all[sl] = cn_d
                c_e1_all[sl] = sign_e * c_e1_0
                c_e2_all[sl] = sign_e * c_e2_0
                c_dx_all[sl] = cdx_v
                c_dy_all[sl] = cdy_v

                T_t_all[sl] = T_true_tb
                e1_t_all[sl] = psf_tb["e1_true"]
                e2_t_all[sl] = psf_tb["e2_true"]
                T_m_all[sl] = psf_tb["T_mod"]
                e1_m_all[sl] = psf_tb["e1_mod"]
                e2_m_all[sl] = psf_tb["e2_mod"]
                sig_all[sl] = sig_t
                gain_all[sl] = gain_t
                px_all[sl] = sc_t
                pair_id_all[sl] = pids
                tile_id_all[sl] = ti
                bin_id_all[sl] = bi
                is_crn100_all[sl] = crn_flag
                seeds_all[sl] = SEED + 7000000 + pids * 2 + rot_off
                if sky_mode != "syn_matched":
                    sky_stamps_all[sl] = st_sky
                    sky_masks_all[sl] = mk_sky

    log(
        f"Prepared {n_obj_tot:,} galaxies ({n_pairs_tot:,} pairs, comp_frac={100*np.mean(has_comp_all):.2f}%) "
        f"across {len(tiles)} tiles in {time.time() - t0:.1f}s; rendering stamps..."
    )

    t_r = time.time()
    chunk = max(1, (n_obj_tot + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj_tot, chunk):
        s1 = min(n_obj_tot, s0 + chunk)
        sky_s = sky_stamps_all[s0:s1] if sky_mode != "syn_matched" else None
        sky_m = sky_masks_all[s0:s1] if sky_mode != "syn_matched" else None
        tasks.append((
            s0, sky_mode, companion_mode, detect_sigma, dilate_px,
            flux_all[s0:s1], hlr_all[s0:s1], n_all[s0:s1],
            e1_all[s0:s1], e2_all[s0:s1], dx_all[s0:s1], dy_all[s0:s1],
            has_comp_all[s0:s1], c_flux_all[s0:s1], c_hlr_all[s0:s1], c_n_all[s0:s1],
            c_e1_all[s0:s1], c_e2_all[s0:s1], c_dx_all[s0:s1], c_dy_all[s0:s1],
            T_t_all[s0:s1], e1_t_all[s0:s1], e2_t_all[s0:s1],
            T_m_all[s0:s1], e1_m_all[s0:s1], e2_m_all[s0:s1],
            sky_s, sky_m, sig_all[s0:s1], gain_all[s0:s1], px_all[s0:s1], seeds_all[s0:s1],
        ))

    img_1p = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    img_1m = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mk_1p = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_1m = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mc_img_1p = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_img_1m = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_mk_1p = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    mc_mk_1m = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    psf_stamps = np.empty((n_obj_tot, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    has_neigh = np.zeros(n_obj_tot, dtype=bool)
    frac_masked = np.zeros(n_obj_tot, dtype=np.float32)

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, res in ex.map(_render_worker, tasks):
            nc = len(res["img_1p"])
            img_1p[s0 : s0 + nc] = res["img_1p"]
            img_1m[s0 : s0 + nc] = res["img_1m"]
            mk_1p[s0 : s0 + nc] = res["mk_1p"]
            mk_1m[s0 : s0 + nc] = res["mk_1m"]
            mc_img_1p[s0 : s0 + nc] = res["mc_img_1p"]
            mc_img_1m[s0 : s0 + nc] = res["mc_img_1m"]
            mc_mk_1p[s0 : s0 + nc] = res["mc_mk_1p"]
            mc_mk_1m[s0 : s0 + nc] = res["mc_mk_1m"]
            psf_stamps[s0 : s0 + nc] = res["psf"]
            has_neigh[s0 : s0 + nc] = res["has_neigh"]
            frac_masked[s0 : s0 + nc] = res["frac_masked"]
    del sky_stamps_all, sky_masks_all
    log(
        f"Rendered {n_obj_tot:,} 1p/1m stamp pairs in {time.time() - t_r:.1f}s "
        f"(uberseg has_neighbor={100*np.mean(has_neigh):.1f}%, mean_frac_masked={100*np.mean(frac_masked):.2f}%)"
    )

    t_g = time.time()
    gs_seeds = seeds_all + 111111
    gs_1p = run_genshear_all_configs(img_1p, mk_1p, psf_stamps, dx_all, dy_all, sig_all, px_all, gs_seeds)
    gs_1m = run_genshear_all_configs(img_1m, mk_1m, psf_stamps, dx_all, dy_all, sig_all, px_all, gs_seeds)
    log(f"genshear Moments (3 configs x 3 splits x 1p/1m) finished in {time.time() - t_g:.1f}s")
    del img_1p, img_1m, mk_1p, mk_1m

    t_m = time.time()
    mc_seeds = seeds_all + 222222
    mc_1p = run_metacal_parallel(mc_img_1p, mc_mk_1p, psf_stamps, dx_all, dy_all, sig_all, px_all, mc_seeds, n_workers)
    mc_1m = run_metacal_parallel(mc_img_1m, mc_mk_1m, psf_stamps, dx_all, dy_all, sig_all, px_all, mc_seeds, n_workers)
    log(f"ngmix Metacal (1p/1m, per-object CRN fixnoise) finished in {time.time() - t_m:.1f}s")
    del mc_img_1p, mc_img_1m, mc_mk_1p, mc_mk_1m, psf_stamps

    results_full = _calibrate_scopes(
        gs_1p, gs_1m, mc_1p, mc_1m, pair_id_all, tile_id_all, bin_id_all,
        e1_t_all, e2_t_all, np.ones(n_obj_tot, dtype=bool),
    )
    results_crn100 = (
        _calibrate_scopes(
            gs_1p, gs_1m, mc_1p, mc_1m, pair_id_all, tile_id_all, bin_id_all,
            e1_t_all, e2_t_all, is_crn100_all,
        )
        if group == "full"
        else results_full
    )

    out_payload = {
        "arm": arm,
        "config": cfg,
        "n_tiles": len(tiles),
        "pairs_per_bin_per_tile": pairs_per_bin_tile,
        "n_pairs_total": n_pairs_tot,
        "n_galaxies_per_shear_arm": n_obj_tot,
        "companion_injected_frac": float(np.mean(has_comp_all)),
        "euclid_dr1_only": True,
        "blinding_note": "Strictly injected-mock Balrog sources on real UNIONS sky backgrounds; ZERO real galaxy shear or cosmology.",
        "uberseg_stats": {
            "frac_stamps_with_neighbor": float(np.mean(has_neigh)),
            "mean_frac_pixels_masked": float(np.mean(frac_masked)),
        },
        "tiles": tiles,
        "results": results_full,
        "results_crn100": results_crn100,
        "runtime_sec": float(time.time() - t0),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"r1_w9_arm_{arm}.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    log(f"Saved {out_path} ({time.time() - t0:.1f}s)")
    for sc in ("pooled", "S1", "S2", "S3", "S4"):
        r_gs = results_full[sc]["gs_0.4_smooth"]
        r_mc = results_full[sc]["mcal_0.707"]
        log(
            f"  [{sc:6s}] gs_0.4_smooth m={r_gs['m']:+.4f}+/-{r_gs['m_err']:.4f} (dm_sz={r_gs['delta_m_size']:+.4f}+/-{r_gs['delta_m_size_err']:.4f}) | "
            f"mcal_0.707 m={r_mc['m']:+.4f}+/-{r_mc['m_err']:.4f}"
        )
    return out_payload


def _to_summary(d: dict[str, object]) -> RealSkyBalrogSummary:
    return RealSkyBalrogSummary(
        m=float(d["m"]), m_err=float(d["m_err"]),
        c1=float(d["c1"]), c1_err=float(d["c1_err"]),
        c2=float(d["c2"]), c2_err=float(d["c2_err"]),
        alpha_psf=float(d["alpha_psf"]), alpha_psf_err=float(d["alpha_psf_err"]),
        delta_m_size=float(d["delta_m_size"]), delta_m_size_err=float(d["delta_m_size_err"]),
        delta_e_size=float(d["delta_e_size"]), delta_e_size_err=float(d["delta_e_size_err"]),
        m_small=float(d["m_small"]), m_large=float(d["m_large"]),
        mean_R11=float(d["mean_R11"]), R_shear=float(d["R_shear"]), R_sel=float(d["R_sel"]),
        fom_total=float(d["fom_total"]), fom_per_pair=float(d["fom_per_pair"]),
        fom_per_pair_err=float(d["fom_per_pair_err"]),
        n_eff=float(d["n_eff"]), n_pairs_total=int(d["n_pairs_total"]), det_frac=float(d["det_frac"]),
        jk_m=tuple(float(x) for x in d["jk_m"]),
        jk_alpha=tuple(float(x) for x in d["jk_alpha"]),
        jk_delta_m_size=tuple(float(x) for x in d["jk_delta_m_size"]),
        jk_fom_per_pair=tuple(float(x) for x in d["jk_fom_per_pair"]),
    )


def _strip_jk(d: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in d.items() if not k.startswith("jk_")}


def aggregate_arms() -> None:
    """Combine all 9 Wave 9 arm JSONs into the versioned River 3-consumable summary JSON."""
    arm_data = {}
    for arm in ARMS:
        p = OUT_DIR / f"r1_w9_arm_{arm}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing Wave 9 arm output: {p}")
        arm_data[arm] = json.loads(p.read_text())

    scopes = ("pooled",) + BINS

    # 1. Physical decomposition (Full precision: syn_isolated -> real_uberseg_nom -> real_uberseg_dr1_coshear)
    decomposition = {}
    # 2. Exact-CRN 100%-blend co-shear mitigation (blend100_coshear vs blend100_unsheared vs real_uberseg_nom_crn100)
    coshear_mitigation = {}
    # 3. Exact-CRN uberseg threshold & dilation sensitivity
    uberseg_sensitivity = {}
    # 4. Exact-CRN Burst 11 chromatic PSF sensitivity
    chromatic_sensitivity = {}
    # 5. FoM vs mcal_0.707 on full-precision DR1 population arm
    fom_vs_mcal0707 = {}

    per_bin_pop_summaries = {b: {} for b in BINS}
    per_bin_mit_summaries = {b: {} for b in BINS}

    for sc in scopes:
        decomposition[sc] = {}
        coshear_mitigation[sc] = {}
        uberseg_sensitivity[sc] = {}
        chromatic_sensitivity[sc] = {}
        fom_vs_mcal0707[sc] = {}

        s_pop_ref = _to_summary(arm_data["real_uberseg_dr1_coshear__static_res_rbf"]["results"][sc]["mcal_0.707"])

        for est in ESTIMATORS:
            # Full-precision arms
            s_syn = _to_summary(arm_data["syn_isolated__static_res_rbf"]["results"][sc][est])
            s_nom = _to_summary(arm_data["real_uberseg_nom__static_res_rbf"]["results"][sc][est])
            s_pop = _to_summary(arm_data["real_uberseg_dr1_coshear__static_res_rbf"]["results"][sc][est])

            decomposition[sc][est] = {
                "m_isolated_syn": s_syn.m,
                "m_isolated_syn_err": s_syn.m_err,
                "dm_real_sky_chance_and_uberseg": asdict(compute_balrog_arm_delta(s_nom, s_syn)),
                "dm_dr1_coshear_pop_shift": asdict(compute_balrog_arm_delta(s_pop, s_nom)),
                "dm_total_real_plus_coshear_vs_syn": asdict(compute_balrog_arm_delta(s_pop, s_syn)),
            }

            # CRN-100 arms vs exact bit-identical CRN-100 nominal real-sky reference
            s_nom100 = _to_summary(arm_data["real_uberseg_nom_crn100__static_res_rbf"]["results"][sc][est])
            s_b_co = _to_summary(arm_data["blend100_coshear__real_uberseg"]["results"][sc][est])
            s_b_un = _to_summary(arm_data["blend100_unsheared__real_uberseg"]["results"][sc][est])
            mit = compute_coshear_mitigation(s_nom100, s_b_un, s_b_co)
            coshear_mitigation[sc][est] = asdict(mit)

            s_th25 = _to_summary(arm_data["real_uberseg_thresh25__static_res_rbf"]["results"][sc][est])
            s_dil2 = _to_summary(arm_data["real_uberseg_dilate2__static_res_rbf"]["results"][sc][est])
            uberseg_sensitivity[sc][est] = {
                "thresh25_minus_nom": asdict(compute_balrog_arm_delta(s_th25, s_nom100)),
                "dilate2_minus_nom": asdict(compute_balrog_arm_delta(s_dil2, s_nom100)),
            }

            s_ch_raw = _to_summary(arm_data["chrom_unmitigated__real_uberseg"]["results"][sc][est])
            s_ch_2c = _to_summary(arm_data["chrom_2col_corr__real_uberseg"]["results"][sc][est])
            chromatic_sensitivity[sc][est] = {
                "unmitigated_minus_nom": asdict(compute_balrog_arm_delta(s_ch_raw, s_nom100)),
                "two_color_corr_minus_nom": asdict(compute_balrog_arm_delta(s_ch_2c, s_nom100)),
            }

            fom_vs_mcal0707[sc][est] = asdict(compute_balrog_arm_delta(s_pop, s_pop_ref))

            if sc in BINS:
                per_bin_pop_summaries[sc][est] = s_pop
                per_bin_mit_summaries[sc][est] = mit

    transfer_table = build_dr1_blend_prior_transfer_table(
        per_bin_pop_summaries,
        per_bin_mit_summaries,
        bins=BINS,
        estimators=("gs_0.4_smooth", "mcal_0.707", "mcal_0.4", "gs_0.4", "gs_0.707"),
    )

    arms_compact = {}
    for arm, d in arm_data.items():
        arms_compact[arm] = {
            "config": d["config"],
            "n_pairs_total": d["n_pairs_total"],
            "pairs_per_bin_per_tile": d["pairs_per_bin_per_tile"],
            "companion_injected_frac": d["companion_injected_frac"],
            "uberseg_stats": d["uberseg_stats"],
            "runtime_sec": d["runtime_sec"],
            "results": {
                sc: {est: _strip_jk(d["results"][sc][est]) for est in ESTIMATORS}
                for sc in scopes
            },
        }

    ref = arm_data["real_uberseg_dr1_coshear__static_res_rbf"]
    summary = {
        "schema_version": "unions.r1_w9_coshear_real_sky_balrog.v1",
        "euclid_dr1_only": True,
        "blinding_note": ref["blinding_note"],
        "n_tiles": ref["n_tiles"],
        "pairs_per_bin_per_tile_full": PAIRS_PER_TILE_FULL,
        "pairs_per_bin_per_tile_crn100": PAIRS_PER_TILE_CRN,
        "dr1_blend_inputs": {
            "f_unrec_vis25": DR1_F_UNREC,
            "f_phys_strict": DR1_F_PHYS_STRICT,
            "f_mid": DR1_F_MID,
            "p_phys_primary": DR1_P_PHYS_PRIMARY,
        },
        "chromatic_psf_inputs": {
            "unmitigated": asdict(CHROM_UNMITIGATED),
            "two_color_corrected": asdict(CHROM_2COL_CORR),
            "s2_quantization_note": "Uses Burst 11 unquantized S2 2-color residual (-0.209e-3) after removing Burst 11 Caveat #1's -0.70e-3 dz=0.1 rounding artifact.",
        },
        "tiles": ref["tiles"],
        "dr1_blend_prior_transfer_table": transfer_table,
        "arms": arms_compact,
        "decomposition": decomposition,
        "coshear_mitigation": coshear_mitigation,
        "uberseg_sensitivity": uberseg_sensitivity,
        "chromatic_sensitivity": chromatic_sensitivity,
        "fom_vs_mcal0707_dr1_pop": fom_vs_mcal0707,
    }
    out_path = OUT_DIR / "r1_w9_coshear_real_sky_balrog_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    log(f"Wrote aggregated Wave 9 summary: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="River 1 Wave 9 co-sheared DR1 real-sky Balrog calibration")
    parser.add_argument("--arm", choices=ARMS, help="Single arm to run")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate all 9 Wave 9 arm JSONs")
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--n-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    args = parser.parse_args()

    if args.aggregate:
        aggregate_arms()
        return
    if not args.arm:
        parser.error("Provide --arm <arm> or --aggregate")
    run_arm(args.arm, args.n_tiles, args.n_workers)


if __name__ == "__main__":
    main()
