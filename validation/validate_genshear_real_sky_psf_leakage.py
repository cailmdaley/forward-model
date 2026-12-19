#!/usr/bin/env python3
"""River 1 Wave 10: Real-Sky Balrog PSF Leakage (`alpha_PSF`), Centering-Noise
Decomposition, and Coadd `dxi_+/xi_+` / B-Mode Budget (`genshear` vs `metacal`).

Extends River 1 Wave 9 (`2f42043`) with exact `+-e_PSF` sign-flip + 90-degree
CRN pair cancellation across 20 diverse real UNIONS CFIS MegaCam tiles (strictly
Euclid DR1-only morphology `S1-S4` — ZERO Q1!) to achieve `< 0.003` statistical
precision on `alpha_PSF = d<e_gal>/de_PSF` across 8 controlled arms:

  1. `real_uberseg__static_res_rbf__true_cen`
  2. `real_uberseg__static_res_rbf__coupled_round`
  3. `real_uberseg__static_res_rbf__decoupled_indep`
  4. `real_uberseg__static_res_rbf__coupled_psf`
  5. `syn_gauss__static_res_rbf__true_cen`
  6. `syn_gauss__static_res_rbf__coupled_round`
  7. `real_uberseg__psfex_deg3__true_cen`
  8. `real_uberseg__psfex_deg3__coupled_round`

Decomposes `alpha_PSF` into:
  - intrinsic deconvolution / weight / internal-fitter leakage (`true_cen`),
  - pure anisotropic centroid-jitter leakage (`decoupled_indep - true_cen`),
  - coupled centroiding-noise leakage (`coupled_round[all] - decoupled_indep[all]`),
  - detection-selection leakage (`coupled_round[det] - coupled_round[all]` and
    `coupled_psf` vs `coupled_round`),
  - real-sky noise-replaced uberseg vs clean Gaussian sky amplification, and
  - PSF model residual coupling (`static_res_rbf` vs raw `psfex_deg3`).

Propagates tomographic `alpha_PSF(S1-S4)` through strictly star-only real MegaCam
`rho_0, rho_1, rho_2` and coadd aperture-mass B-mode `M_x^2` into UNIONS's `0.3%`
`dxi_+/xi_+` systematics budget.

HARD BLINDING WALL: Strictly injected-mock Balrog galaxies on real UNIONS sky
backgrounds + real PSF stars ONLY. ZERO real galaxy shear (`e1, e2`) or cosmology!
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
import treecorr

from narcissus.images.psf import (
    PsfLeakageSummary,
    build_default_megacam_dither,
    build_uberseg_mask,
    compute_psf_leakage_delta,
    compute_psf_leakage_xi_budget,
    eval_static_optical_template,
    fit_ccd_poly_psf,
    fit_epoch_template_bank,
    fit_static_template_residual_psf,
    measure_psf_leakage_genshear_paired,
    measure_psf_leakage_metacal_paired,
    measure_windowed_centroid,
    moffat_fwhm_from_T,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
W6_REAL_COADD_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w6_epoch_template_and_real_coadd.json")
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
GS_ESTIMATORS = ("gs_0.4_smooth", "gs_0.707", "gs_0.3_deep")
MC_ESTIMATORS = ("mcal_0.707", "mcal_0.4", "mcal_0.3_deep")
ALL_ESTIMATORS = GS_ESTIMATORS + MC_ESTIMATORS
SEED = 2026121610
PAIRS_PER_BIN_TILE = 100  # 20 tiles x 100 pairs/bin = 2,000 pairs/bin = 8,000 pairs = 16,000 gals/arm

TRATIO_BINS = ((0.3, 0.5), (0.5, 0.707), (0.707, 1.0), (1.0, 1.4), (1.4, 2.0))
SNR_BINS = ((7.0, 12.0), (12.0, 20.0), (20.0, 35.0), (35.0, 60.0), (60.0, 100.0))

ARM_CONFIGS: dict[str, dict[str, str]] = {
    "real_uberseg__static_res_rbf__true_cen": {
        "sky_mode": "real_uberseg", "psf_method": "static_res_rbf", "centroid_mode": "true_cen",
    },
    "real_uberseg__static_res_rbf__coupled_round": {
        "sky_mode": "real_uberseg", "psf_method": "static_res_rbf", "centroid_mode": "coupled_round",
    },
    "real_uberseg__static_res_rbf__decoupled_indep": {
        "sky_mode": "real_uberseg", "psf_method": "static_res_rbf", "centroid_mode": "decoupled_indep",
    },
    "real_uberseg__static_res_rbf__coupled_psf": {
        "sky_mode": "real_uberseg", "psf_method": "static_res_rbf", "centroid_mode": "coupled_psf",
    },
    "syn_gauss__static_res_rbf__true_cen": {
        "sky_mode": "syn_gauss", "psf_method": "static_res_rbf", "centroid_mode": "true_cen",
    },
    "syn_gauss__static_res_rbf__coupled_round": {
        "sky_mode": "syn_gauss", "psf_method": "static_res_rbf", "centroid_mode": "coupled_round",
    },
    "real_uberseg__psfex_deg3__true_cen": {
        "sky_mode": "real_uberseg", "psf_method": "psfex_deg3", "centroid_mode": "true_cen",
    },
    "real_uberseg__psfex_deg3__coupled_round": {
        "sky_mode": "real_uberseg", "psf_method": "psfex_deg3", "centroid_mode": "coupled_round",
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
    psf_method: str,
    seed: int,
) -> dict[str, np.ndarray]:
    """Simulate realistic 5-exp dithered MegaCam coadd truth & model (`static_res_rbf` or `psfex_deg3`) PSF."""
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
                if psf_method == "static_res_rbf":
                    fit = fit_static_template_residual_psf(
                        int(cid), sx[m_sg], sy[m_sg], T_s[m_sg], e1_s[m_sg], e2_s[m_sg],
                        pr_tmpl, method="rbf",
                    )
                    pT, pe1, pe2 = predict_static_template_residual_psf(fit, pr_tmpl, gx[out_idx], gy[out_idx])
                elif psf_method == "psfex_deg3":
                    vals_s = np.column_stack([T_s[m_sg], e1_s[m_sg], e2_s[m_sg]])
                    fit = fit_ccd_poly_psf(sx[m_sg], sy[m_sg], vals_s, degree=3)
                    pred = predict_ccd_poly_psf(fit, gx[out_idx], gy[out_idx])
                    pT, pe1, pe2 = pred[:, 0], pred[:, 1], pred[:, 2]
                else:
                    raise ValueError(f"Unknown psf_method: {psf_method}")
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


def _render_and_centroid_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render `+-e_PSF` CRN stamps, apply noise-replaced uberseg, and measure centroids."""
    (
        s0, flux, hlr, n_ser, e1, e2, dx_sub, dy_sub,
        T_t, e1_t, e2_t, T_m, e1_m, e2_m,
        sky_stamps, sky_masks, sigma_sky, gain, px_scale,
        seeds, sky_mode, centroid_mode,
    ) = args
    n_c = len(flux)
    half = (STAMP_SIZE - 1) / 2.0
    c0 = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    c1 = c0 + MCAL_STAMP_SIZE

    img_p = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    img_m = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mk_p = np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_m = np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mc_img_p = np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_img_m = np.empty((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_mk_p = np.zeros((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    mc_mk_m = np.zeros((n_c, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    psf_p = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    psf_m = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)

    cen_y_p = np.empty(n_c, dtype=np.float64)
    cen_x_p = np.empty(n_c, dtype=np.float64)
    cen_y_m = np.empty(n_c, dtype=np.float64)
    cen_x_m = np.empty(n_c, dtype=np.float64)
    det_p = np.ones(n_c, dtype=bool)
    det_m = np.ones(n_c, dtype=bool)
    snr_det_p = np.empty(n_c, dtype=np.float64)
    snr_det_m = np.empty(n_c, dtype=np.float64)
    snr_true = np.empty(n_c, dtype=np.float64)
    tratio_true = np.empty(n_c, dtype=np.float64)
    has_neigh = np.zeros(n_c, dtype=bool)

    for i in range(n_c):
        sc = float(px_scale[i])
        sig = float(sigma_sky[i])
        gn = max(float(gain[i]), 10.0)
        rng_i = np.random.default_rng(int(seeds[i]))
        rng_ind = np.random.default_rng(int(seeds[i]) + 9999991)

        # Exact CRN noise draws shared between +e_PSF and -e_PSF arms
        z_shot = rng_i.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_repl = rng_i.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        if sky_mode == "syn_gauss":
            bg = rng_i.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            bmk = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=bool)
        else:
            bg = sky_stamps[i].astype(np.float32)
            bmk = sky_masks[i].astype(bool)

        # Independent noise draw for decoupled_indep centroiding (shared across +-e_PSF for CRN!)
        z_ind_sky = rng_ind.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_ind_shot = rng_ind.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)

        gal_base = galsim.Sersic(
            n=float(n_ser[i]),
            half_light_radius=float(hlr[i]),
            flux=float(flux[i]),
            trunc=4.5 * float(hlr[i]),
        ).shear(g1=float(e1[i]), g2=float(e2[i])).shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)

        # True (noise-independent) galaxy T_gal / T_PSF using Gaussian-equivalent second moment
        # For Sersic n, hlr ~ 1.1774 * sigma_eff -> T_gal = 2 * (hlr / 1.1774)^2
        tratio_true[i] = float(2.0 * (float(hlr[i]) / 1.17741) ** 2 / max(float(T_t[i]), 1e-6))

        fwhm_t = moffat_fwhm_from_T(float(T_t[i]), beta=PSF_BETA)
        fwhm_m = moffat_fwhm_from_T(float(T_m[i]), beta=PSF_BETA)
        cy_true = half + float(dy_sub[i])
        cx_true = half + float(dx_sub[i])

        for arm_idx, sgn in enumerate((+1.0, -1.0)):
            et1, et2 = sgn * float(e1_t[i]), sgn * float(e2_t[i])
            em1, em2 = sgn * float(e1_m[i]), sgn * float(e2_m[i])

            p_t = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t, flux=1.0).shear(e1=et1, e2=et2)
            p_m = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m, flux=1.0).shear(e1=em1, e2=em2)
            p_im = p_m.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array.astype(np.float32)

            gal_im = galsim.Convolve([gal_base, p_t]).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto"
            ).array.astype(np.float32)

            if arm_idx == 0:
                # Exact matched-filter true S/N (noise-independent!)
                snr_true[i] = float(np.sqrt(np.sum(gal_im.astype(np.float64) ** 2)) / max(sig, 1e-12))

            shot = z_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
            comb = bg + gal_im + shot

            if sky_mode == "real_uberseg":
                ub = build_uberseg_mask(
                    comb, sigma_sky=sig, base_mask=bmk, center=(cy_true, cx_true),
                    detect_sigma=3.5, dilate_px=0,
                )
                mk = ub.mask
                if arm_idx == 0:
                    has_neigh[i] = ub.has_neighbor
                comb_gs = np.where(mk, z_repl, comb).astype(np.float32)
                comb_gs = np.where(bmk, 0.0, comb_gs).astype(np.float32)
                mk_gs = bmk
                comb_mc = np.where(mk, z_repl, comb)[c0:c1, c0:c1].astype(np.float32)
            else:
                mk = bmk
                mk_gs = bmk
                comb_gs = np.where(mk, 0.0, comb).astype(np.float32)
                comb_mc = np.where(mk, z_repl, comb)[c0:c1, c0:c1].astype(np.float32)

            if centroid_mode == "true_cen":
                cy_u, cx_u, is_det, s_det = cy_true, cx_true, True, snr_true[i]
            elif centroid_mode == "coupled_round":
                cres = measure_windowed_centroid(
                    comb_gs, sig, init_center=(cy_true, cx_true), mode="round", detect_snr_thresh=6.5,
                )
                cy_u, cx_u, is_det, s_det = cres.cy, cres.cx, cres.detected, cres.snr_det
            elif centroid_mode == "coupled_psf":
                cres = measure_windowed_centroid(
                    comb_gs, sig, init_center=(cy_true, cx_true), mode="psf_matched",
                    psf_stamp=p_im, detect_snr_thresh=6.5,
                )
                cy_u, cx_u, is_det, s_det = cres.cy, cres.cx, cres.detected, cres.snr_det
            elif centroid_mode == "decoupled_indep":
                ind_shot = z_ind_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
                comb_ind = gal_im + z_ind_sky + ind_shot
                cres = measure_windowed_centroid(
                    comb_ind, sig, init_center=(cy_true, cx_true), mode="round", detect_snr_thresh=6.5,
                )
                cy_u, cx_u, is_det, s_det = cres.cy, cres.cx, cres.detected, cres.snr_det
            else:
                raise ValueError(f"Unknown centroid_mode: {centroid_mode}")

            if arm_idx == 0:
                img_p[i], mk_p[i], psf_p[i] = comb_gs, mk_gs, p_im
                mc_img_p[i], mc_mk_p[i] = comb_mc, mk[c0:c1, c0:c1]
                cen_y_p[i], cen_x_p[i], det_p[i], snr_det_p[i] = cy_u, cx_u, is_det, s_det
            else:
                img_m[i], mk_m[i], psf_m[i] = comb_gs, mk_gs, p_im
                mc_img_m[i], mc_mk_m[i] = comb_mc, mk[c0:c1, c0:c1]
                cen_y_m[i], cen_x_m[i], det_m[i], snr_det_m[i] = cy_u, cx_u, is_det, s_det

    return s0, {
        "img_p": img_p, "img_m": img_m, "mk_p": mk_p, "mk_m": mk_m,
        "mc_img_p": mc_img_p, "mc_img_m": mc_img_m, "mc_mk_p": mc_mk_p, "mc_mk_m": mc_mk_m,
        "psf_p": psf_p, "psf_m": psf_m,
        "cen_y_p": cen_y_p, "cen_x_p": cen_x_p, "cen_y_m": cen_y_m, "cen_x_m": cen_x_m,
        "det_p": det_p, "det_m": det_m, "snr_det_p": snr_det_p, "snr_det_m": snr_det_m,
        "snr_true": snr_true, "tratio_true": tratio_true, "has_neigh": has_neigh,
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


def run_genshear_configs(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Run genshear Moments for gs_0.4_smooth, gs_0.707, and gs_0.3_deep."""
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

    specs = {
        "gs_0.4_smooth": {"snr": (12.5, 500.0), "size": (0.40, 9.0), "delta": 0.25},
        "gs_0.707": {"snr": (10.0, 500.0), "size": (0.707, 9.0), "delta": 0.075},
        "gs_0.3_deep": {"snr": (7.0, 500.0), "size": (0.30, 9.0), "delta": 0.25},
    }
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, sp in specs.items():
        cfg = GsConfig(
            estimator="moments",
            selection=GsSelection(snr=sp["snr"], size=sp["size"], delta=sp["delta"]),
            batch_size=256,
            epoch_budget=512,
        )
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


def _subset(d: dict[str, np.ndarray], m: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[m] for k, v in d.items()}


def _score_mask(
    gs_p: dict[str, dict[str, np.ndarray]],
    gs_m: dict[str, dict[str, np.ndarray]],
    mc_p: dict[str, np.ndarray],
    mc_m: dict[str, np.ndarray],
    pair_id: np.ndarray,
    tile_id: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    det_p: np.ndarray | None,
    det_m: np.ndarray | None,
    mask: np.ndarray,
) -> dict[str, dict[str, object]]:
    res: dict[str, dict[str, object]] = {}
    if int(np.sum(mask)) < 40:
        return res
    pid_s = pair_id[mask]
    tid_s = tile_id[mask]
    ep1_s = e1_psf[mask]
    ep2_s = e2_psf[mask]
    dp_s = None if det_p is None else det_p[mask]
    dm_s = None if det_m is None else det_m[mask]

    for gname in GS_ESTIMATORS:
        s = measure_psf_leakage_genshear_paired(
            _subset(gs_p[gname], mask), _subset(gs_m[gname], mask), pid_s,
            e1_psf=ep1_s, e2_psf=ep2_s, tile_id=tid_s, det_pos=dp_s, det_neg=dm_s,
        )
        res[gname] = asdict(s)

    mp_s, mm_s = _subset(mc_p, mask), _subset(mc_m, mask)
    for mname, sc_cut, snr_c in (
        ("mcal_0.707", 0.707, 10.0),
        ("mcal_0.4", 0.40, 10.0),
        ("mcal_0.3_deep", 0.30, 7.0),
    ):
        s = measure_psf_leakage_metacal_paired(
            mp_s, mm_s, pid_s, size_cut=sc_cut, snr_cut=snr_c,
            e1_psf=ep1_s, e2_psf=ep2_s, tile_id=tid_s, det_pos=dp_s, det_neg=dm_s,
        )
        res[mname] = asdict(s)
    return res


def run_arm(arm: str, n_tiles: int, n_workers: int) -> dict[str, object]:
    t0 = time.time()
    cfg = ARM_CONFIGS[arm]
    sky_mode = cfg["sky_mode"]
    psf_method = cfg["psf_method"]
    centroid_mode = cfg["centroid_mode"]

    log(f"=== Wave 10 Arm {arm} (sky={sky_mode}, psf={psf_method}, cen={centroid_mode}, n_tiles={n_tiles}, workers={n_workers}) ===")
    tiles = select_diverse_unions_tiles(n_tiles=n_tiles)
    truth_bank, prior_bank, pool = build_disjoint_psf_banks()
    burst9 = dict(np.load(BURST9_NPZ))

    n_pairs_tot = len(tiles) * len(BINS) * PAIRS_PER_BIN_TILE
    n_obj_tot = 2 * n_pairs_tot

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
    sky_stamps_all = (
        np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
        if sky_mode != "syn_gauss"
        else np.zeros((1, 1, 1), dtype=np.float32)
    )
    sky_masks_all = (
        np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
        if sky_mode != "syn_gauss"
        else np.zeros((1, 1, 1), dtype=bool)
    )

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
            psf = simulate_tile_bin_coadd_psfs(
                tinfo, PAIRS_PER_BIN_TILE, truth_bank, prior_bank, pool,
                psf_method=psf_method, seed=SEED + 1000000 + tb_key * 10007,
            )
            if sky_mode != "syn_gauss":
                st_p, mk_p = extract_real_sky_stamps_for_tile(tinfo, PAIRS_PER_BIN_TILE, seed=SEED + 2000000 + tb_key * 10007)
                st_2 = np.concatenate([st_p, st_p], axis=0)
                mk_2 = np.concatenate([mk_p, mk_p], axis=0)

            o0 = 2 * p_cursor
            o1 = o0 + 2 * PAIRS_PER_BIN_TILE
            flux_all[o0:o1] = gal["flux"]
            hlr_all[o0:o1] = gal["hlr"]
            n_all[o0:o1] = gal["n_ser"]
            e1_all[o0:o1] = gal["e1"]
            e2_all[o0:o1] = gal["e2"]
            dx_all[o0:o1] = gal["dx"]
            dy_all[o0:o1] = gal["dy"]
            T_t_all[o0:o1] = np.concatenate([psf["T_true"], psf["T_true"]])
            e1_t_all[o0:o1] = np.concatenate([psf["e1_true"], psf["e1_true"]])
            e2_t_all[o0:o1] = np.concatenate([psf["e2_true"], psf["e2_true"]])
            T_m_all[o0:o1] = np.concatenate([psf["T_mod"], psf["T_mod"]])
            e1_m_all[o0:o1] = np.concatenate([psf["e1_mod"], psf["e1_mod"]])
            e2_m_all[o0:o1] = np.concatenate([psf["e2_mod"], psf["e2_mod"]])
            sig_all[o0:o1] = sig_t
            gain_all[o0:o1] = gain_t
            px_all[o0:o1] = sc_t
            pids = np.arange(p_cursor, p_cursor + PAIRS_PER_BIN_TILE, dtype=np.int64)
            pair_id_all[o0:o1] = np.concatenate([pids, pids])
            tile_id_all[o0:o1] = ti
            bin_id_all[o0:o1] = bi
            # Exact per-object CRN seeds shared across all arms
            pair_seeds = SEED + 5000000 + tb_key * 10000 + np.arange(PAIRS_PER_BIN_TILE, dtype=np.int64)
            seeds_all[o0:o1] = np.concatenate([pair_seeds, pair_seeds])
            if sky_mode != "syn_gauss":
                sky_stamps_all[o0:o1] = st_2
                sky_masks_all[o0:o1] = mk_2
            p_cursor += PAIRS_PER_BIN_TILE

    log(f"Prepared {n_obj_tot:,} galaxies ({n_pairs_tot:,} 90-deg pairs) across {len(tiles)} tiles in {time.time() - t0:.1f}s; rendering...")
    t_ren = time.time()
    chunk = max(1, (n_obj_tot + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj_tot, chunk):
        s1 = min(n_obj_tot, s0 + chunk)
        st_c = sky_stamps_all[s0:s1] if sky_mode != "syn_gauss" else np.zeros((1, 1, 1), dtype=np.float32)
        mk_c = sky_masks_all[s0:s1] if sky_mode != "syn_gauss" else np.zeros((1, 1, 1), dtype=bool)
        tasks.append((
            s0, flux_all[s0:s1], hlr_all[s0:s1], n_all[s0:s1], e1_all[s0:s1], e2_all[s0:s1],
            dx_all[s0:s1], dy_all[s0:s1], T_t_all[s0:s1], e1_t_all[s0:s1], e2_t_all[s0:s1],
            T_m_all[s0:s1], e1_m_all[s0:s1], e2_m_all[s0:s1], st_c, mk_c,
            sig_all[s0:s1], gain_all[s0:s1], px_all[s0:s1], seeds_all[s0:s1],
            sky_mode, centroid_mode,
        ))

    img_p = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    img_m = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mk_p = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_m = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mc_img_p = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_img_m = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=np.float32)
    mc_mk_p = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    mc_mk_m = np.empty((n_obj_tot, MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), dtype=bool)
    psf_p = np.empty((n_obj_tot, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    psf_m = np.empty((n_obj_tot, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    cen_y_p = np.empty(n_obj_tot, dtype=np.float64)
    cen_x_p = np.empty(n_obj_tot, dtype=np.float64)
    cen_y_m = np.empty(n_obj_tot, dtype=np.float64)
    cen_x_m = np.empty(n_obj_tot, dtype=np.float64)
    det_p = np.empty(n_obj_tot, dtype=bool)
    det_m = np.empty(n_obj_tot, dtype=bool)
    snr_det_p = np.empty(n_obj_tot, dtype=np.float64)
    snr_det_m = np.empty(n_obj_tot, dtype=np.float64)
    snr_true = np.empty(n_obj_tot, dtype=np.float64)
    tratio_true = np.empty(n_obj_tot, dtype=np.float64)
    has_neigh = np.empty(n_obj_tot, dtype=bool)

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, d in ex.map(_render_and_centroid_chunk, tasks):
            nc = len(d["snr_true"])
            img_p[s0:s0+nc], img_m[s0:s0+nc] = d["img_p"], d["img_m"]
            mk_p[s0:s0+nc], mk_m[s0:s0+nc] = d["mk_p"], d["mk_m"]
            mc_img_p[s0:s0+nc], mc_img_m[s0:s0+nc] = d["mc_img_p"], d["mc_img_m"]
            mc_mk_p[s0:s0+nc], mc_mk_m[s0:s0+nc] = d["mc_mk_p"], d["mc_mk_m"]
            psf_p[s0:s0+nc], psf_m[s0:s0+nc] = d["psf_p"], d["psf_m"]
            cen_y_p[s0:s0+nc], cen_x_p[s0:s0+nc] = d["cen_y_p"], d["cen_x_p"]
            cen_y_m[s0:s0+nc], cen_x_m[s0:s0+nc] = d["cen_y_m"], d["cen_x_m"]
            det_p[s0:s0+nc], det_m[s0:s0+nc] = d["det_p"], d["det_m"]
            snr_det_p[s0:s0+nc], snr_det_m[s0:s0+nc] = d["snr_det_p"], d["snr_det_m"]
            snr_true[s0:s0+nc], tratio_true[s0:s0+nc] = d["snr_true"], d["tratio_true"]
            has_neigh[s0:s0+nc] = d["has_neigh"]

    half = (STAMP_SIZE - 1) / 2.0
    cen_rms_px = float(np.sqrt(0.5 * (
        np.mean((cen_y_p - (half + dy_all))**2 + (cen_x_p - (half + dx_all))**2)
        + np.mean((cen_y_m - (half + dy_all))**2 + (cen_x_m - (half + dx_all))**2)
    )))
    log(
        f"Rendered {n_obj_tot:,} +-e_PSF pairs in {time.time() - t_ren:.1f}s "
        f"(det_frac={0.5*(np.mean(det_p)+np.mean(det_m)):.3f}, cen_rms={cen_rms_px:.3f} px, "
        f"has_neigh={np.mean(has_neigh):.3f})"
    )

    t_gs = time.time()
    gs_p = run_genshear_configs(img_p, mk_p, psf_p, cen_y_p, cen_x_p, sig_all, px_all, seeds_all)
    gs_m = run_genshear_configs(img_m, mk_m, psf_m, cen_y_m, cen_x_m, sig_all, px_all, seeds_all)
    log(f"genshear Moments (3 configs x +-e_PSF) finished in {time.time() - t_gs:.1f}s")

    t_mc = time.time()
    mc_p = run_metacal_parallel(mc_img_p, mc_mk_p, psf_p, cen_y_p, cen_x_p, sig_all, px_all, seeds_all, n_workers)
    mc_m = run_metacal_parallel(mc_img_m, mc_mk_m, psf_m, cen_y_m, cen_x_m, sig_all, px_all, seeds_all, n_workers)
    log(f"ngmix Metacal (+-e_PSF, exact CRN fixnoise) finished in {time.time() - t_mc:.1f}s")

    # Score across tomographic bins, true T/T_PSF bins, true S/N bins (both all & detected_only)
    all_mask = np.ones(n_obj_tot, dtype=bool)
    tomo_all: dict[str, object] = {}
    tomo_det: dict[str, object] = {}
    for scope_name, m_sc in [("pooled", all_mask)] + [(b, bin_id_all == bi) for bi, b in enumerate(BINS)]:
        tomo_all[scope_name] = _score_mask(
            gs_p, gs_m, mc_p, mc_m, pair_id_all, tile_id_all, e1_t_all, e2_t_all, None, None, m_sc
        )
        tomo_det[scope_name] = _score_mask(
            gs_p, gs_m, mc_p, mc_m, pair_id_all, tile_id_all, e1_t_all, e2_t_all, det_p, det_m, m_sc
        )

    tratio_all: dict[str, object] = {}
    tratio_det: dict[str, object] = {}
    for lo, hi in TRATIO_BINS:
        lbl = f"{lo:.3g}-{hi:.3g}"
        m_tr = (tratio_true >= lo) & (tratio_true < hi)
        tratio_all[lbl] = _score_mask(
            gs_p, gs_m, mc_p, mc_m, pair_id_all, tile_id_all, e1_t_all, e2_t_all, None, None, m_tr
        )
        tratio_det[lbl] = _score_mask(
            gs_p, gs_m, mc_p, mc_m, pair_id_all, tile_id_all, e1_t_all, e2_t_all, det_p, det_m, m_tr
        )

    snr_true_all: dict[str, object] = {}
    snr_true_det: dict[str, object] = {}
    for lo, hi in SNR_BINS:
        lbl = f"{int(lo)}-{int(hi)}"
        m_sn = (snr_true >= lo) & (snr_true < hi)
        snr_true_all[lbl] = _score_mask(
            gs_p, gs_m, mc_p, mc_m, pair_id_all, tile_id_all, e1_t_all, e2_t_all, None, None, m_sn
        )
        snr_true_det[lbl] = _score_mask(
            gs_p, gs_m, mc_p, mc_m, pair_id_all, tile_id_all, e1_t_all, e2_t_all, det_p, det_m, m_sn
        )

    # PSF model residual diagnostics
    de1 = e1_t_all - e1_m_all
    de2 = e2_t_all - e2_m_all
    psf_diag = {
        "rms_e_true": float(np.sqrt(np.mean(e1_t_all**2 + e2_t_all**2))),
        "rms_de_model": float(np.sqrt(np.mean(de1**2 + de2**2))),
        "corr_de_et": float(np.sum(de1 * e1_t_all + de2 * e2_t_all) / max(np.sum(e1_t_all**2 + e2_t_all**2), 1e-12)),
        "rms_dT_over_T": float(np.sqrt(np.mean(((T_t_all - T_m_all) / np.maximum(T_t_all, 1e-6))**2))),
    }

    payload = {
        "arm": arm,
        "config": cfg,
        "blinding_guardrail": "STRICTLY_INJECTED_MOCK_BALROG_ON_REAL_SKY__ZERO_REAL_GALAXY_SHEAR",
        "euclid_dr1_only": True,
        "n_tiles": len(tiles),
        "n_pairs_total": n_pairs_tot,
        "n_galaxies_per_psf_arm": n_obj_tot,
        "centroid_rms_px": cen_rms_px,
        "det_frac_round_or_psf": float(0.5 * (np.mean(det_p) + np.mean(det_m))),
        "has_neighbor_frac": float(np.mean(has_neigh)),
        "psf_diagnostics": psf_diag,
        "tomo_all": tomo_all,
        "tomo_det": tomo_det,
        "tratio_true_all": tratio_all,
        "tratio_true_det": tratio_det,
        "snr_true_all": snr_true_all,
        "snr_true_det": snr_true_det,
        "runtime_sec": float(time.time() - t0),
    }

    out_path = OUT_DIR / f"r1_w10_arm_{arm}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    log(f"Saved {out_path} ({payload['runtime_sec']:.1f}s)")
    for sc in ("pooled", "S1", "S4"):
        g = tomo_det[sc]["gs_0.4_smooth"]
        m = tomo_det[sc]["mcal_0.707"]
        log(
            f"  [{sc:6s} det] gs_0.4_smooth alpha={g['alpha_psf']:+.5f}+/-{g['alpha_psf_err']:.5f} "
            f"(same={g['alpha_same']:+.5f}, sel={g['alpha_sel']:+.5f}) | "
            f"mcal_0.707 alpha={m['alpha_psf']:+.5f}+/-{m['alpha_psf_err']:.5f} "
            f"(same={m['alpha_same']:+.5f}, sel={m['alpha_sel']:+.5f})"
        )
    return payload


def _summary_from_dict(d: dict[str, object]) -> PsfLeakageSummary:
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


def compute_real_star_rho0_and_ep_mx2(theta_arcmin: np.ndarray, r_ap_arcmin: np.ndarray) -> dict[str, object]:
    """Compute strictly star-only real MegaCam PSF ellipticity `rho_0(theta) = <e_p e_p>` and `M_x^2(e_p)`.

    Uses the exact same real MegaCam star catalog (`stars_flat.npz`) as River 1 Waves 5-6
    (zero galaxy data!), binning stars into multi-visit coadd cells on the sky to match
    Wave 6's `real_coadd_bmodes`.
    """
    s = np.load(STARS_PATH)
    ra = s["ra"].astype(np.float64)
    dec = s["dec"].astype(np.float64)
    e1 = (s["p1"] + s["q1"]).astype(np.float64)
    e2 = (s["p2"] + s["q2"]).astype(np.float64)
    ok = (
        np.isfinite(ra) & np.isfinite(dec) & np.isfinite(e1) & np.isfinite(e2)
        & (np.abs(e1) < 0.25) & (np.abs(e2) < 0.25)
    )
    ra, dec, e1, e2 = ra[ok], dec[ok], e1[ok], e2[ok]

    # Match Wave 6 real-sky coadd star aggregation (2" sky cell deduplication)
    cell_deg = 2.0 / 3600.0
    ix = np.floor(ra / cell_deg).astype(np.int64)
    iy = np.floor(dec / cell_deg).astype(np.int64)
    keys = ix * 100000000 + iy
    _, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    ra_c = np.bincount(inv, weights=ra) / cnt
    dec_c = np.bincount(inv, weights=dec) / cnt
    e1_c = np.bincount(inv, weights=e1) / cnt
    e2_c = np.bincount(inv, weights=e2) / cnt

    # Mean-subtracted PSF ellipticity correlation rho_0 = <e_p e_p>
    cat = treecorr.Catalog(ra=ra_c, dec=dec_c, g1=e1_c - np.mean(e1_c), g2=e2_c - np.mean(e2_c), ra_units="deg", dec_units="deg")
    th_min = float(theta_arcmin[0]) * 0.87
    th_max = float(theta_arcmin[-1]) * 1.15
    gg = treecorr.GGCorrelation(min_sep=th_min, max_sep=th_max, nbins=len(theta_arcmin), sep_units="arcmin", bin_slop=0.1)
    gg.process(cat)
    rho0_xip = np.interp(theta_arcmin, gg.meanr, gg.xip)
    rho0_xim = np.interp(theta_arcmin, gg.meanr, gg.xim)
    rho0_err = np.interp(theta_arcmin, gg.meanr, np.sqrt(np.maximum(gg.varxip, 0.0)))

    # Fine-binned TreeCorr for aperture-mass B-mode <M_x^2(e_p)> (same Schneider et al. 2002 filter as Wave 6)
    gg_f = treecorr.GGCorrelation(min_sep=0.05, max_sep=60.0, bin_size=0.05, sep_units="arcmin", bin_slop=0.1)
    gg_f.process(cat)
    _, _, mx2, _, var_mx2 = gg_f.calculateMapSq(R=r_ap_arcmin, m2_uform="Schneider")
    return {
        "n_coadd_stars": int(len(ra_c)),
        "rms_e_psf_coadd": float(np.sqrt(np.mean(e1_c**2 + e2_c**2))),
        "theta_arcmin": theta_arcmin.tolist(),
        "rho0_xip": rho0_xip.tolist(),
        "rho0_xim": rho0_xim.tolist(),
        "rho0_err": rho0_err.tolist(),
        "r_ap_arcmin": r_ap_arcmin.tolist(),
        "ep_mx2": mx2.tolist(),
        "ep_mx2_err": np.sqrt(np.maximum(var_mx2, 0.0)).tolist(),
    }


def aggregate_all() -> dict[str, object]:
    """Aggregate all 8 arms, compute correlated JK deltas, and propagate into `dxi_+/xi_+` & B-mode budget."""
    arms_data: dict[str, dict[str, object]] = {}
    for arm in ARMS:
        p = OUT_DIR / f"r1_w10_arm_{arm}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing arm output: {p}")
        arms_data[arm] = json.loads(p.read_text())

    # 1. Correlated tile-jackknife physical decomposition contrasts
    contrasts: dict[str, dict[str, dict[str, object]]] = {}
    pairs_to_diff = [
        ("coupled_round_det_vs_true_cen", "real_uberseg__static_res_rbf__coupled_round", "tomo_det", "real_uberseg__static_res_rbf__true_cen", "tomo_all"),
        ("coupled_round_all_vs_decoupled_all", "real_uberseg__static_res_rbf__coupled_round", "tomo_all", "real_uberseg__static_res_rbf__decoupled_indep", "tomo_all"),
        ("decoupled_all_vs_true_cen", "real_uberseg__static_res_rbf__decoupled_indep", "tomo_all", "real_uberseg__static_res_rbf__true_cen", "tomo_all"),
        ("coupled_round_det_vs_all", "real_uberseg__static_res_rbf__coupled_round", "tomo_det", "real_uberseg__static_res_rbf__coupled_round", "tomo_all"),
        ("coupled_psf_det_vs_coupled_round_det", "real_uberseg__static_res_rbf__coupled_psf", "tomo_det", "real_uberseg__static_res_rbf__coupled_round", "tomo_det"),
        ("real_uberseg_vs_syn_gauss_true_cen", "real_uberseg__static_res_rbf__true_cen", "tomo_all", "syn_gauss__static_res_rbf__true_cen", "tomo_all"),
        ("real_uberseg_vs_syn_gauss_coupled_round", "real_uberseg__static_res_rbf__coupled_round", "tomo_det", "syn_gauss__static_res_rbf__coupled_round", "tomo_det"),
        ("psfex_deg3_vs_static_res_rbf_true_cen", "real_uberseg__psfex_deg3__true_cen", "tomo_all", "real_uberseg__static_res_rbf__true_cen", "tomo_all"),
        ("psfex_deg3_vs_static_res_rbf_coupled_round", "real_uberseg__psfex_deg3__coupled_round", "tomo_det", "real_uberseg__static_res_rbf__coupled_round", "tomo_det"),
    ]
    for cname, arm_a, tbl_a, arm_b, tbl_b in pairs_to_diff:
        contrasts[cname] = {}
        for sc in ("pooled",) + BINS:
            contrasts[cname][sc] = {}
            for est in ALL_ESTIMATORS:
                sa = _summary_from_dict(arms_data[arm_a][tbl_a][sc][est])
                sb = _summary_from_dict(arms_data[arm_b][tbl_b][sc][est])
                contrasts[cname][sc][est] = compute_psf_leakage_delta(sa, sb)

    # 2. Propagate tomographic alpha_PSF(S1-S4) through real MegaCam star-only rho_0, rho_1, rho_2 & M_x^2
    w6 = json.loads(W6_REAL_COADD_JSON.read_text())
    w6_rbf = w6["real_coadd_bmodes"]["all_real_coadd_allvisits"]["static_res_rbf"]
    w6_deg3 = w6["real_coadd_bmodes"]["all_real_coadd_allvisits"]["psfex_deg3"]
    theta = np.asarray(w6_rbf["theta_arcmin"], dtype=np.float64)
    r_ap = np.asarray(w6_rbf["r_ap_arcmin"], dtype=np.float64)
    star_rho0 = compute_real_star_rho0_and_ep_mx2(theta, r_ap)
    rho0_xip = np.asarray(star_rho0["rho0_xip"], dtype=np.float64)
    ep_mx2 = np.asarray(star_rho0["ep_mx2"], dtype=np.float64)

    # Fiducial mock UNIONS tomographic xi_+(theta) (Planck/DES-like scaling across S1-S4; zero real galaxy shear!)
    # Matches River 1 Wave 2/3 fiducial amplitude 1.4e-4 * (theta/1')^(-0.78) * exp(-theta/180') for pooled,
    # scaled by tomographic lensing-kernel amplitude (S1: 0.35x, S2: 0.85x, S3: 1.45x, S4: 2.25x)
    xi_base = 1.4e-4 * (theta / 1.0) ** (-0.78) * np.exp(-theta / 180.0)
    tomo_xi_scale = {"pooled": 1.0, "S1": 0.35, "S2": 0.85, "S3": 1.45, "S4": 2.25}

    # Evaluate budget on production cosmic-shear scales theta >= 3' (matching UNIONS v2.1 scale cut)
    prod_mask = theta >= 3.0
    budgets: dict[str, dict[str, dict[str, object]]] = {}
    budget_scenarios = [
        ("static_res_rbf__coupled_round_det", "real_uberseg__static_res_rbf__coupled_round", "tomo_det", w6_rbf),
        ("static_res_rbf__coupled_psf_det", "real_uberseg__static_res_rbf__coupled_psf", "tomo_det", w6_rbf),
        ("static_res_rbf__decoupled_indep", "real_uberseg__static_res_rbf__decoupled_indep", "tomo_all", w6_rbf),
        ("static_res_rbf__true_cen", "real_uberseg__static_res_rbf__true_cen", "tomo_all", w6_rbf),
        ("psfex_deg3__coupled_round_det", "real_uberseg__psfex_deg3__coupled_round", "tomo_det", w6_deg3),
    ]
    for sname, arm_k, tbl_k, w6_m in budget_scenarios:
        r1 = np.asarray(w6_m["rho1_xip"], dtype=np.float64)
        r2 = np.asarray(w6_m["rho2_xip"], dtype=np.float64)
        de_mx2 = np.asarray(w6_m["de_mx2"], dtype=np.float64)
        budgets[sname] = {}
        for sc in ("pooled",) + BINS:
            xi_sc = xi_base * tomo_xi_scale[sc]
            budgets[sname][sc] = {}
            for est in ("gs_0.4_smooth", "gs_0.707", "mcal_0.707", "mcal_0.4"):
                alpha_val = float(arms_data[arm_k][tbl_k][sc][est]["alpha_psf"])
                b_full = compute_psf_leakage_xi_budget(
                    alpha_val, theta[prod_mask], rho0_xip[prod_mask], r1[prod_mask], r2[prod_mask],
                    xi_sc[prod_mask], beta=1.0, budget_frac=0.003,
                    r_ap_arcmin=r_ap, ep_mx2=ep_mx2, de_mx2=de_mx2,
                )
                budgets[sname][sc][est] = asdict(b_full)

    # 3. Compact SBI-mirror-ready summary JSON
    summary = {
        "schema_version": "unions.r1_w10_genshear_psf_leakage.v1",
        "blinding_guardrail": "STRICTLY_INJECTED_MOCK_BALROG_AND_REAL_PSF_STARS_ONLY__ZERO_REAL_GALAXY_SHEAR",
        "euclid_dr1_only": True,
        "arms_summary": {
            arm: {
                "config": arms_data[arm]["config"],
                "n_tiles": arms_data[arm]["n_tiles"],
                "n_pairs_total": arms_data[arm]["n_pairs_total"],
                "centroid_rms_px": arms_data[arm]["centroid_rms_px"],
                "det_frac": arms_data[arm]["det_frac_round_or_psf"],
                "has_neighbor_frac": arms_data[arm]["has_neighbor_frac"],
                "psf_diagnostics": arms_data[arm]["psf_diagnostics"],
                "tomo_all": {
                    sc: {
                        est: {k: v for k, v in arms_data[arm]["tomo_all"][sc][est].items() if not k.startswith("jk_")}
                        for est in ALL_ESTIMATORS
                    }
                    for sc in ("pooled",) + BINS
                },
                "tomo_det": {
                    sc: {
                        est: {k: v for k, v in arms_data[arm]["tomo_det"][sc][est].items() if not k.startswith("jk_")}
                        for est in ALL_ESTIMATORS
                    }
                    for sc in ("pooled",) + BINS
                },
                "tratio_true_all": {
                    b: {
                        est: {k: v for k, v in arms_data[arm]["tratio_true_all"][b][est].items() if not k.startswith("jk_")}
                        for est in arms_data[arm]["tratio_true_all"][b]
                    }
                    for b in arms_data[arm]["tratio_true_all"]
                },
                "tratio_true_det": {
                    b: {
                        est: {k: v for k, v in arms_data[arm]["tratio_true_det"][b][est].items() if not k.startswith("jk_")}
                        for est in arms_data[arm]["tratio_true_det"][b]
                    }
                    for b in arms_data[arm]["tratio_true_det"]
                },
                "snr_true_all": {
                    b: {
                        est: {k: v for k, v in arms_data[arm]["snr_true_all"][b][est].items() if not k.startswith("jk_")}
                        for est in arms_data[arm]["snr_true_all"][b]
                    }
                    for b in arms_data[arm]["snr_true_all"]
                },
                "snr_true_det": {
                    b: {
                        est: {k: v for k, v in arms_data[arm]["snr_true_det"][b][est].items() if not k.startswith("jk_")}
                        for est in arms_data[arm]["snr_true_det"][b]
                    }
                    for b in arms_data[arm]["snr_true_det"]
                },
            }
            for arm in ARMS
        },
        "contrasts": contrasts,
        "real_star_rho0_and_ep_mx2": star_rho0,
        "xi_plus_and_bmode_budgets_ge_3arcmin": budgets,
    }

    out_path = OUT_DIR / "r1_w10_genshear_psf_leakage_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    log(f"Wrote aggregated summary to {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="River 1 Wave 10: Real-sky Balrog PSF leakage & centering decomposition")
    parser.add_argument("--arm", choices=ARMS, help="Single arm to run")
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--aggregate", action="store_true", help="Aggregate all 8 arms and compute xi_+/B-mode budget")
    args = parser.parse_args()

    if args.arm:
        run_arm(args.arm, n_tiles=args.n_tiles, n_workers=args.n_workers)
    elif args.aggregate:
        aggregate_all()
    else:
        parser.error("Specify either --arm <arm> or --aggregate")


if __name__ == "__main__":
    main()
