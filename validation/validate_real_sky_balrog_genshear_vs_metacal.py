#!/usr/bin/env python3
"""River 1 Wave 8: Multi-Tile Real-Sky Balrog `genshear` vs `metacal` Calibration.

Scales Wave 1's single-tile exploratory Balrog pilot to 20 diverse real UNIONS
MegaCam CFIS coadd tiles (4,800 90-deg CRN pairs = 9,600 injected galaxies per
shear arm across S1-S4) using:
  - Strictly Euclid DR1-calibrated S1-S4 galaxy morphology (Delta Burst 9, ZERO Q1),
  - Realistic 5-exposure dithered MegaCam focal-plane PSF (Wave 6/7 strictly disjoint
    truth vs prior optical templates + atmospheric turbulence),
  - Zero-oracle post-injection uberseg neighbor masking + noise replacement,
  - Tile-level leave-one-tile-out jackknife across all 20 real UNIONS tiles.

Compares 5 estimators:
  - `mcal_0.707`   : ngmix 5-branch GaussFit Metacal (S/N > 10, T/T_PSF > 0.707)
  - `mcal_0.4`     : ngmix 5-branch GaussFit Metacal (S/N > 10, T/T_PSF > 0.4)
  - `gs_0.707`     : genshear Moments (snr=(10, 500), size=(0.707, 9.0), delta=0.075)
  - `gs_0.4`       : genshear Moments (snr=(10, 500), size=(0.4, 9.0), delta=0.075)
  - `gs_0.4_smooth`: genshear Moments smooth Stein faint-end ramp (snr=(12.5, 500), size=(0.4, 9.0), delta=0.25)

Across 5 exact-CRN sky/PSF arms:
  1. `syn_matched__exact_psf`
  2. `real_unmasked__exact_psf`
  3. `real_uberseg__exact_psf`
  4. `real_uberseg__static_res_rbf`
  5. `real_uberseg__psfex_deg3`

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
import warnings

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
    RealSkyBalrogSummary,
    build_default_megacam_dither,
    build_uberseg_mask,
    calibrate_genshear_real_sky,
    calibrate_metacal_real_sky,
    compute_balrog_arm_delta,
    eval_static_optical_template,
    fit_ccd_poly_psf,
    fit_epoch_template_bank,
    fit_static_template_residual_psf,
    moffat_fwhm_from_T,
    predict_ccd_poly_psf,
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
ARMS = (
    "syn_matched__exact_psf",
    "real_unmasked__exact_psf",
    "real_uberseg__exact_psf",
    "real_uberseg__static_res_rbf",
    "real_uberseg__psfex_deg3",
)
SEED = 2026121580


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

    # Sort by seeing (IQFINAL) and pick evenly spaced quantiles across the northern footprint
    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    if len(candidates) <= n_tiles:
        selected = candidates
    else:
        idx = np.linspace(0, len(candidates) - 1, n_tiles, dtype=int)
        selected = [candidates[i] for i in idx]

    # Measure robust sky median & MAD sigma on an interior patch of each selected tile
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


def simulate_tile_coadd_psfs(
    tile_info: dict[str, object],
    n_pairs: int,
    truth_bank,
    prior_bank,
    pool: dict[str, np.ndarray],
    *,
    psf_method: str,
    seed: int,
) -> dict[str, np.ndarray]:
    """Simulate realistic 5-exp dithered MegaCam coadd truth & model PSF moments for one tile."""
    rng = np.random.default_rng(seed)
    dither = build_default_megacam_dither(n_exp=N_EXP)
    half_fov_x = 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
    half_fov_y = 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)
    fov_lim = 0.42 * min(half_fov_x, half_fov_y)

    # Tile mean seeing anchored to real CFIS IQFINAL (with +-6% exposure-to-exposure scatter)
    iq_tile = float(tile_info["iqfinal"])
    T_tile = 2.0 * (iq_tile / 2.35482) ** 2

    u_gal = rng.uniform(-fov_lim, fov_lim, size=n_pairs)
    v_gal = rng.uniform(-fov_lim, fov_lim, size=n_pairs)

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
        p_idx = int(rng.integers(0, len(pool["epoch"])))
        ep = str(pool["epoch"][p_idx])
        n_ccd_mean = max(float(pool["n_per_ccd"][p_idx]), 12.0)
        T_exp = float(np.clip(T_tile * rng.normal(1.0, 0.06), 0.06, 0.45))
        e1_tr = float(rng.normal(0.0, 0.015))
        e2_tr = float(rng.normal(0.0, 0.015))

        tr_tmpl = truth_bank.epoch_templates.get(ep, truth_bank.global_template)
        pr_tmpl = prior_bank.global_template

        # Draw PSF stars across focal plane for this exposure
        n_stars = int(np.clip(rng.poisson(n_ccd_mean * 40.0), 400, 6000))
        u_s = rng.uniform(-half_fov_x, half_fov_x, size=n_stars)
        v_s = rng.uniform(-half_fov_y, half_fov_y, size=n_stars)
        sc, sx, sy, sv = _sky_to_megacam_ccd(u_s - du, v_s - dv)
        u_s, v_s, sc, sx, sy = u_s[sv], v_s[sv], sc[sv], sx[sv], sy[sv]

        gc, gx, gy, gv = _sky_to_megacam_ccd(u_gal - du, v_gal - dv)
        exp_cov[:, k] = gv
        exp_w[:, k] = 1.0 / max(T_exp, 0.04)

        all_u = np.concatenate([u_s, u_gal[gv]])
        all_v = np.concatenate([v_s, v_gal[gv]])
        dT_atm, de1_atm, de2_atm = _eval_smooth_exposure_field(all_u, all_v, rng)

        n_s = len(u_s)
        t_s = eval_static_optical_template(tr_tmpl, sc, sx, sy)
        tT_s, te1_s, te2_s = t_s[:, 0], t_s[:, 1], t_s[:, 2]
        T_s = np.clip(T_exp + tT_s + dT_atm[:n_s] + rng.normal(0.0, 0.004, size=n_s), 0.05, 1.0)
        e1_s = e1_tr + te1_s + de1_atm[:n_s] + rng.normal(0.0, 0.008, size=n_s)
        e2_s = e2_tr + te2_s + de2_atm[:n_s] + rng.normal(0.0, 0.008, size=n_s)

        if np.any(gv):
            t_g = eval_static_optical_template(tr_tmpl, gc[gv], gx[gv], gy[gv])
            tT_g, te1_g, te2_g = t_g[:, 0], t_g[:, 1], t_g[:, 2]
            T_gt = np.clip(T_exp + tT_g + dT_atm[n_s:], 0.05, 1.0)
            e1_gt = e1_tr + te1_g + de1_atm[n_s:]
            e2_gt = e2_tr + te2_g + de2_atm[n_s:]
            exp_T_t[gv, k] = T_gt
            exp_e1_t[gv, k] = e1_gt
            exp_e2_t[gv, k] = e2_gt

            if psf_method == "exact_psf":
                exp_T_m[gv, k] = T_gt
                exp_e1_m[gv, k] = e1_gt
                exp_e2_m[gv, k] = e2_gt
            else:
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
                    if psf_method == "psfex_deg3":
                        vals_s = np.column_stack([T_s[m_sg], e1_s[m_sg], e2_s[m_sg]])
                        fit = fit_ccd_poly_psf(sx[m_sg], sy[m_sg], vals_s, degree=3)
                        pred = predict_ccd_poly_psf(fit, gx[out_idx], gy[out_idx])
                        pT, pe1, pe2 = pred[:, 0], pred[:, 1], pred[:, 2]
                    elif psf_method == "static_res_rbf":
                        fit = fit_static_template_residual_psf(
                            int(cid), sx[m_sg], sy[m_sg], T_s[m_sg], e1_s[m_sg], e2_s[m_sg],
                            pr_tmpl, method="rbf",
                        )
                        pT, pe1, pe2 = predict_static_template_residual_psf(fit, pr_tmpl, gx[out_idx], gy[out_idx])
                    else:
                        raise ValueError(f"Unknown psf_method: {psf_method}")
                    exp_T_m[out_idx, k] = np.clip(pT, 0.04, 1.2)
                    exp_e1_m[out_idx, k] = np.clip(pe1, -0.35, 0.35)
                    exp_e2_m[out_idx, k] = np.clip(pe2, -0.35, 0.35)

    w_eff = np.where(exp_cov, exp_w, 0.0)
    w_sum = np.maximum(np.sum(w_eff, axis=1, keepdims=True), 1e-12)
    wn = w_eff / w_sum

    T_coadd_t = np.sum(wn * exp_T_t, axis=1)
    e1_coadd_t = np.sum(wn * exp_e1_t, axis=1)
    e2_coadd_t = np.sum(wn * exp_e2_t, axis=1)

    T_coadd_m = np.sum(wn * exp_T_m, axis=1)
    e1_coadd_m = np.sum(wn * exp_e1_m, axis=1)
    e2_coadd_m = np.sum(wn * exp_e2_m, axis=1)

    # Guard against unphysical extreme Runge clipping in psfex_deg3
    T_coadd_m = np.clip(T_coadd_m, 0.04, 1.2)
    e1_coadd_m = np.clip(e1_coadd_m, -0.30, 0.30)
    e2_coadd_m = np.clip(e2_coadd_m, -0.30, 0.30)

    return {
        "T_true": T_coadd_t,
        "e1_true": e1_coadd_t,
        "e2_true": e2_coadd_t,
        "T_mod": T_coadd_m,
        "e1_mod": e1_coadd_m,
        "e2_mod": e2_coadd_m,
    }


def extract_real_sky_stamps_for_tile(
    tile_info: dict[str, object],
    n_pairs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut `n_pairs` valid 65x65 real UNIONS sky stamps + bad-pixel masks from one tile."""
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
        max_attempts = n_pairs * 20
        while got < n_pairs and attempts < max_attempts:
            attempts += 1
            cx = int(rng.integers(margin, n1 - margin))
            cy = int(rng.integers(margin, n2 - margin))
            cut = np.asarray(data[cy - half : cy + half + 1, cx - half : cx + half + 1], dtype=np.float32)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            bad = (~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)
            # Reject stamps whose central 11x11 is masked or saturated (e.g., bright star core)
            if np.any(bad[half - 5 : half + 6, half - 5 : half + 6]):
                continue
            stamps[got] = np.where(bad, 0.0, cut - med)
            masks[got] = bad
            got += 1
    if got < n_pairs:
        raise RuntimeError(f"Tile {tile_info['tile_id']}: only extracted {got}/{n_pairs} valid sky stamps")
    return stamps, masks


def _render_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render 1p/1m galaxy stamps, add real/synthetic sky, and run uberseg in parallel."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        s0, sky_mode, flux, hlr, sersic_n, e1, e2, dx_sub, dy_sub,
        T_true, e1_true, e2_true, T_mod, e1_mod, e2_mod,
        sky_stamps, sky_masks, sigma_sky, gain, px_scale, seeds,
    ) = args
    n_c = len(flux)
    img_1p = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    img_1m = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mk_1p = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_1m = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    # Noise-replaced stamps for ngmix Metacal FFT safety on uberseg-masked pixels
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

        # Truth PSF and model PSF stamps (Moffat beta=3.5)
        fwhm_t = moffat_fwhm_from_T(float(T_true[i]), beta=PSF_BETA)
        psf_t = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t).shear(g1=float(e1_true[i]), g2=float(e2_true[i]))

        fwhm_m = moffat_fwhm_from_T(float(T_mod[i]), beta=PSF_BETA)
        psf_m = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m).shear(g1=float(e1_mod[i]), g2=float(e2_mod[i]))
        p_arr = psf_m.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array.astype(np.float32)
        p_sum = float(np.sum(p_arr))
        if p_sum > 0:
            p_arr /= p_sum
        psf_stamps[i] = p_arr

        # Shared sky background + CRN shot-noise standard normal grid for 1p and 1m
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

        for arm_idx, g_app in enumerate((+G_TRUE, -G_TRUE)):
            g_sh = gal_base.shear(g1=g_app, g2=0.0).shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)
            conv = galsim.Convolve([g_sh, psf_t])
            gal_im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto").array.astype(np.float32)
            # Photon shot noise (Gaussian approximation exact in high-gain coadd ADU regime, CRN between 1p/1m)
            shot = z_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
            comb = bg + gal_im + shot

            if sky_mode == "real_uberseg":
                ub = build_uberseg_mask(
                    comb,
                    sigma_sky=sig,
                    base_mask=bmk,
                    center=(half + float(dy_sub[i]), half + float(dx_sub[i])),
                )
                mk = ub.mask
                if arm_idx == 0:
                    has_neigh[i] = ub.has_neighbor
                    frac_masked[i] = ub.frac_masked
                # DES Y3/Y6 noise-replacement uberseg for BOTH genshear and ngmix Metacal:
                # replace uberseg neighbor pixels with CRN Gaussian sky noise (z_repl),
                # keeping only true detector bad pixels (bmk) hard-masked in genshear
                # so genshear does not reject stamps whose outer wing touches a neighbor mask.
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
    """Run 5-branch ngmix GaussFit Metacal on a chunk of coadd stamps."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs, mks, psfs, dx_sub, dy_sub, sigma_sky, px_scale, seed = args
    n_c = len(imgs)
    rng = np.random.RandomState(int(seed))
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
        mk = mks[i]
        # Skip if central 7x7 core is masked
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
    n_workers: int,
    seed: int,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs)
    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for wi, s0 in enumerate(range(0, n_obj, chunk)):
        s1 = min(n_obj, s0 + chunk)
        tasks.append((
            s0, imgs[s0:s1], mks[s0:s1], psfs[s0:s1],
            dx_sub[s0:s1], dy_sub[s0:s1], sigma_sky[s0:s1], px_scale[s0:s1],
            seed + wi * 997,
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
    seed_offset: int,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Run genshear Moments for gs_0.707, gs_0.4, and gs_0.4_smooth (all + small/large size split)."""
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
        seed=np.uint64(seed_offset) + np.arange(n_obj, dtype=np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )

    # Size-split thresholds calibrated to split DR1 S1-S4 population near median T/T_PSF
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


def run_arm(arm: str, n_tiles: int, n_pairs_per_bin_per_tile: int, n_workers: int) -> dict[str, object]:
    t0 = time.time()
    sky_mode, psf_method = arm.split("__")
    log(f"=== Arm {arm} (sky={sky_mode}, psf={psf_method}, n_tiles={n_tiles}, pairs/bin/tile={n_pairs_per_bin_per_tile}, workers={n_workers}) ===")

    tiles = select_diverse_unions_tiles(n_tiles=n_tiles)
    log(f"Selected {len(tiles)} diverse real UNIONS tiles: IQFINAL=[{tiles[0]['iqfinal']:.3f}, {tiles[-1]['iqfinal']:.3f}], "
        f"Dec=[{min(t['dec'] for t in tiles):.1f}, {max(t['dec'] for t in tiles):.1f}]")

    truth_bank, prior_bank, pool = build_disjoint_psf_banks()
    burst9 = dict(np.load(BURST9_NPZ))

    pairs_per_tile = len(BINS) * n_pairs_per_bin_per_tile
    n_pairs_tot = len(tiles) * pairs_per_tile
    n_obj_tot = 2 * n_pairs_tot

    # Allocate exact-CRN arrays across all tiles and S1-S4 bins
    flux_all = np.empty(n_obj_tot, dtype=np.float64)
    hlr_all = np.empty(n_obj_tot, dtype=np.float64)
    n_all = np.empty(n_obj_tot, dtype=np.float64)
    e1_all = np.empty(n_obj_tot, dtype=np.float64)
    e2_all = np.empty(n_obj_tot, dtype=np.float64)
    dx_all = np.empty(n_obj_tot, dtype=np.float64)
    dy_all = np.empty(n_obj_tot, dtype=np.float64)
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
    seeds_all = np.empty(n_obj_tot, dtype=np.int64)
    sky_stamps_all = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) if sky_mode != "syn_matched" else np.zeros((1, 1, 1), dtype=np.float32)
    sky_masks_all = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool) if sky_mode != "syn_matched" else np.zeros((1, 1, 1), dtype=bool)

    for ti, tinfo in enumerate(tiles):
        rng_t = np.random.default_rng(SEED + ti * 100003)
        psf_t = simulate_tile_coadd_psfs(
            tinfo, pairs_per_tile, truth_bank, prior_bank, pool,
            psf_method=psf_method, seed=SEED + 50000 + ti * 1009,
        )
        if sky_mode != "syn_matched":
            st_sky, mk_sky = extract_real_sky_stamps_for_tile(tinfo, pairs_per_tile, seed=SEED + 90000 + ti * 1013)

        sig_t = float(tinfo["sigma_sky_adu"])
        gain_t = float(tinfo["gain"])
        sc_t = float(tinfo["pixel_scale"])

        # Build joint Euclid DR1-calibrated S1-S4 galaxy draws for this tile
        for bi, bname in enumerate(BINS):
            hlr_p = np.asarray(burst9[f"dr1_{bname}_hlr"], dtype=np.float64)
            n_p = np.asarray(burst9[f"dr1_{bname}_n"], dtype=np.float64)
            e_p = np.asarray(burst9[f"dr1_{bname}_e"], dtype=np.float64)
            snr_p = np.asarray(burst9[f"dr1_{bname}_snr"], dtype=np.float64)
            ok = (
                np.isfinite(hlr_p) & (hlr_p >= 0.08) & (hlr_p <= 1.80)
                & np.isfinite(n_p) & np.isfinite(e_p)
                & np.isfinite(snr_p) & (snr_p >= 8.0) & (snr_p <= 350.0)
            )
            idx = rng_t.choice(np.flatnonzero(ok), size=n_pairs_per_bin_per_tile, replace=False)
            hlr_d = np.clip(hlr_p[idx], 0.10, 1.50)
            n_d = np.clip(n_p[idx], 0.50, 4.00)
            e_abs = np.clip(e_p[idx], 0.0, 0.70)
            snr_d = snr_p[idx]
            phi = rng_t.uniform(0.0, np.pi, size=n_pairs_per_bin_per_tile)
            e1_0 = e_abs * np.cos(2.0 * phi)
            e2_0 = e_abs * np.sin(2.0 * phi)
            dx_0 = rng_t.uniform(-0.5, 0.5, size=n_pairs_per_bin_per_tile)
            dy_0 = rng_t.uniform(-0.5, 0.5, size=n_pairs_per_bin_per_tile)

            # Scale flux to tile's actual sigma_sky_adu so S/N matches DR1 empirical S/N
            sig_gal = hlr_d / 1.18
            sig_psf = float(tinfo["iqfinal"]) / 2.35482
            n_eff_pix = 4.0 * np.pi * (sig_gal**2 + sig_psf**2) / (sc_t**2)
            flux_d = snr_d * sig_t * np.sqrt(n_eff_pix)

            p0_local = bi * n_pairs_per_bin_per_tile
            p1_local = p0_local + n_pairs_per_bin_per_tile
            p0_glob = ti * pairs_per_tile + p0_local
            p1_glob = p0_glob + n_pairs_per_bin_per_tile

            # Place 0-deg at [2*p0_glob : 2*p1_glob : 2] and 90-deg at [2*p0_glob+1 : 2*p1_glob : 2]
            # Both partners share the exact same sky stamp, PSF, and pair_id!
            s_even = slice(2 * p0_glob, 2 * p1_glob, 2)
            s_odd = slice(2 * p0_glob + 1, 2 * p1_glob, 2)
            pids = np.arange(p0_glob, p1_glob, dtype=np.int64)

            for sl, sign_e, dx_v, dy_v, rot_off in (
                (s_even, +1.0, dx_0, dy_0, 0),
                (s_odd, -1.0, -dy_0, dx_0, 1),
            ):
                flux_all[sl] = flux_d
                hlr_all[sl] = hlr_d
                n_all[sl] = n_d
                e1_all[sl] = sign_e * e1_0
                e2_all[sl] = sign_e * e2_0
                dx_all[sl] = dx_v
                dy_all[sl] = dy_v
                T_t_all[sl] = psf_t["T_true"][p0_local:p1_local]
                e1_t_all[sl] = psf_t["e1_true"][p0_local:p1_local]
                e2_t_all[sl] = psf_t["e2_true"][p0_local:p1_local]
                T_m_all[sl] = psf_t["T_mod"][p0_local:p1_local]
                e1_m_all[sl] = psf_t["e1_mod"][p0_local:p1_local]
                e2_m_all[sl] = psf_t["e2_mod"][p0_local:p1_local]
                sig_all[sl] = sig_t
                gain_all[sl] = gain_t
                px_all[sl] = sc_t
                pair_id_all[sl] = pids
                tile_id_all[sl] = ti
                bin_id_all[sl] = bi
                seeds_all[sl] = SEED + 700000 + pids * 2 + rot_off
                if sky_mode != "syn_matched":
                    sky_stamps_all[sl] = st_sky[p0_local:p1_local]
                    sky_masks_all[sl] = mk_sky[p0_local:p1_local]

    log(f"Prepared {n_obj_tot:,} galaxies ({n_pairs_tot:,} pairs) across {len(tiles)} tiles in {time.time() - t0:.1f}s; rendering stamps...")

    # Render stamps + apply sky & uberseg in parallel
    t_r = time.time()
    chunk = max(1, (n_obj_tot + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj_tot, chunk):
        s1 = min(n_obj_tot, s0 + chunk)
        sky_s = sky_stamps_all[s0:s1] if sky_mode != "syn_matched" else None
        sky_m = sky_masks_all[s0:s1] if sky_mode != "syn_matched" else None
        tasks.append((
            s0, sky_mode, flux_all[s0:s1], hlr_all[s0:s1], n_all[s0:s1],
            e1_all[s0:s1], e2_all[s0:s1], dx_all[s0:s1], dy_all[s0:s1],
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
    log(f"Rendered {n_obj_tot:,} 1p/1m stamp pairs in {time.time() - t_r:.1f}s "
        f"(uberseg has_neighbor={100*np.mean(has_neigh):.1f}%, mean_frac_masked={100*np.mean(frac_masked):.2f}%)")

    # Measure genshear Moments (all 3 configs + size splits)
    t_g = time.time()
    gs_1p = run_genshear_all_configs(img_1p, mk_1p, psf_stamps, dx_all, dy_all, sig_all, px_all, seed_offset=100000)
    gs_1m = run_genshear_all_configs(img_1m, mk_1m, psf_stamps, dx_all, dy_all, sig_all, px_all, seed_offset=100000)
    log(f"genshear Moments (3 configs x 3 splits x 1p/1m) finished in {time.time() - t_g:.1f}s")
    del img_1p, img_1m, mk_1p, mk_1m

    # Measure ngmix 5-branch GaussFit Metacal
    t_m = time.time()
    mc_1p = run_metacal_parallel(mc_img_1p, mc_mk_1p, psf_stamps, dx_all, dy_all, sig_all, px_all, n_workers, seed=55500)
    mc_1m = run_metacal_parallel(mc_img_1m, mc_mk_1m, psf_stamps, dx_all, dy_all, sig_all, px_all, n_workers, seed=55500)
    log(f"ngmix Metacal (1p/1m) finished in {time.time() - t_m:.1f}s")
    del mc_img_1p, mc_img_1m, mc_mk_1p, mc_mk_1m, psf_stamps

    # Calibrate pooled + S1-S4 with tile-level jackknife
    psf_stats = {
        "rms_dT_frac": float(np.sqrt(np.mean(((T_t_all - T_m_all) / np.maximum(T_t_all, 1e-4)) ** 2))),
        "rms_de": float(np.sqrt(np.mean((e1_t_all - e1_m_all) ** 2 + (e2_t_all - e2_m_all) ** 2))),
        "mean_dT_frac": float(np.mean((T_t_all - T_m_all) / np.maximum(T_t_all, 1e-4))),
    }

    results: dict[str, dict[str, dict[str, object]]] = {}
    for scope_name, scope_mask in [("pooled", np.ones(n_obj_tot, dtype=bool))] + [
        (bname, bin_id_all == bi) for bi, bname in enumerate(BINS)
    ]:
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

    out_payload = {
        "arm": arm,
        "sky_mode": sky_mode,
        "psf_method": psf_method,
        "n_tiles": len(tiles),
        "n_pairs_per_bin_per_tile": n_pairs_per_bin_per_tile,
        "n_pairs_total": n_pairs_tot,
        "n_galaxies_per_shear_arm": n_obj_tot,
        "euclid_dr1_only": True,
        "blinding_note": "Strictly injected-mock Balrog sources on real UNIONS sky backgrounds; ZERO real galaxy shear or cosmology.",
        "dr1_overlap_note": "No real UNIONS FITS images on Nibi directly overlap Euclid DR1 north_h225/dr1_wide_b57; selected 20 northernmost high-Dec (55-66 deg) real UNIONS tiles closest to DR1 Wide North.",
        "uberseg_stats": {
            "frac_stamps_with_neighbor": float(np.mean(has_neigh)),
            "mean_frac_pixels_masked": float(np.mean(frac_masked)),
        },
        "psf_residual_stats": psf_stats,
        "tiles": tiles,
        "results": results,
        "runtime_sec": float(time.time() - t0),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"r1_w8_arm_{arm}.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    log(f"Saved {out_path} ({time.time() - t0:.1f}s)")
    for est in ("mcal_0.707", "mcal_0.4", "gs_0.707", "gs_0.4", "gs_0.4_smooth"):
        r = results["pooled"][est]
        log(f"  [pooled] {est:14s}: m={r['m']:+.4f}+/-{r['m_err']:.4f}, alpha={r['alpha_psf']:+.4f}+/-{r['alpha_psf_err']:.4f}, "
            f"dm_size={r['delta_m_size']:+.4f}+/-{r['delta_m_size_err']:.4f}, FoM/pair={r['fom_per_pair']:.3f}, det={100*r['det_frac']:.1f}%")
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
    """Combine all 5 arm JSONs and compute exact correlated tile-jackknife deltas."""
    arm_data = {}
    for arm in ARMS:
        p = OUT_DIR / f"r1_w8_arm_{arm}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing arm output: {p}")
        arm_data[arm] = json.loads(p.read_text())

    estimators = ("mcal_0.707", "mcal_0.4", "gs_0.707", "gs_0.4", "gs_0.4_smooth")
    scopes = ("pooled",) + BINS

    # Compute correlated deltas across sky/PSF arms and FoM ratios vs mcal_0.707
    sky_deltas = {}
    psf_deltas = {}
    fom_vs_mcal0707 = {}

    for sc in scopes:
        sky_deltas[sc] = {}
        psf_deltas[sc] = {}
        fom_vs_mcal0707[sc] = {}

        for est in estimators:
            s_syn = _to_summary(arm_data["syn_matched__exact_psf"]["results"][sc][est])
            s_unm = _to_summary(arm_data["real_unmasked__exact_psf"]["results"][sc][est])
            s_ube = _to_summary(arm_data["real_uberseg__exact_psf"]["results"][sc][est])
            s_rbf = _to_summary(arm_data["real_uberseg__static_res_rbf"]["results"][sc][est])
            s_p3 = _to_summary(arm_data["real_uberseg__psfex_deg3"]["results"][sc][est])

            sky_deltas[sc][est] = {
                "unmasked_minus_syn": asdict(compute_balrog_arm_delta(s_unm, s_syn)),
                "uberseg_minus_syn": asdict(compute_balrog_arm_delta(s_ube, s_syn)),
                "uberseg_minus_unmasked": asdict(compute_balrog_arm_delta(s_ube, s_unm)),
            }
            psf_deltas[sc][est] = {
                "static_res_rbf_minus_exact": asdict(compute_balrog_arm_delta(s_rbf, s_ube)),
                "psfex_deg3_minus_exact": asdict(compute_balrog_arm_delta(s_p3, s_ube)),
                "static_res_rbf_minus_psfex_deg3": asdict(compute_balrog_arm_delta(s_rbf, s_p3)),
            }

        for arm in ARMS:
            fom_vs_mcal0707[sc][arm] = {}
            s_ref = _to_summary(arm_data[arm]["results"][sc]["mcal_0.707"])
            for est in estimators:
                s_e = _to_summary(arm_data[arm]["results"][sc][est])
                fom_vs_mcal0707[sc][arm][est] = asdict(compute_balrog_arm_delta(s_e, s_ref))

    # Strip verbose jk arrays in final compact summary JSON
    arms_compact = {}
    for arm, d in arm_data.items():
        arms_compact[arm] = {
            "sky_mode": d["sky_mode"],
            "psf_method": d["psf_method"],
            "uberseg_stats": d["uberseg_stats"],
            "psf_residual_stats": d["psf_residual_stats"],
            "runtime_sec": d["runtime_sec"],
            "results": {
                sc: {est: _strip_jk(d["results"][sc][est]) for est in estimators}
                for sc in scopes
            },
        }

    ref = arm_data[ARMS[0]]
    summary = {
        "n_tiles": ref["n_tiles"],
        "n_pairs_per_bin_per_tile": ref["n_pairs_per_bin_per_tile"],
        "n_pairs_total": ref["n_pairs_total"],
        "n_galaxies_per_shear_arm": ref["n_galaxies_per_shear_arm"],
        "euclid_dr1_only": True,
        "blinding_note": ref["blinding_note"],
        "dr1_overlap_note": ref["dr1_overlap_note"],
        "tiles": ref["tiles"],
        "arms": arms_compact,
        "sky_deltas": sky_deltas,
        "psf_deltas": psf_deltas,
        "fom_vs_mcal0707": fom_vs_mcal0707,
    }
    out_path = OUT_DIR / "r1_w8_real_sky_balrog_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    log(f"Wrote aggregated summary: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="River 1 Wave 8 multi-tile real-sky Balrog calibration")
    parser.add_argument("--arm", choices=ARMS, help="Single arm to run")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate all 5 arm JSONs")
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--n-pairs-per-bin-per-tile", type=int, default=60)
    parser.add_argument("--n-workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    args = parser.parse_args()

    if args.aggregate:
        aggregate_arms()
        return
    if not args.arm:
        parser.error("Provide --arm <arm> or --aggregate")
    run_arm(args.arm, args.n_tiles, args.n_pairs_per_bin_per_tile, args.n_workers)


if __name__ == "__main__":
    main()
