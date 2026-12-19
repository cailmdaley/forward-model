#!/usr/bin/env python3
"""River 1 Wave 5 Pillar 2: Multi-Exposure (5-exp) Dithered MegaCam Coadd Mock B-Mode
Reproduction & Static-Template-Residual Mitigation (< 5' B-mode & Coadd Size-Split).

Part A: Propagates sparse-star (Q1: 12 stars/CCD; also 18 stars/CCD) vs dense-star
(Q4: 80 stars/CCD) single-exposure PSF interpolation errors through 48 independent
5-exposure dithered 40-CCD MegaCam tiles (33.3 deg^2 overlap area, 576,000 mock galaxies) using
the real measured UNIONS 40-CCD static optical template + per-exposure tracking + smooth
atmospheric turbulence. Measures pure B-mode <M_x^2(R)>, COSEBI B_n (0.5'-5' and 0.5'-30'),
and bandpowers C_ell^{BB} to test whether standard per-CCD PSFEx interpolation noise in
sparse-star fields reproduces a 3-4' B-mode peak and by what factor static-template-residual
interpolation crushes it.

Part B: Propagates the resulting sparse-star vs dense-star coadd PSF residuals (de, dT/T)
through 5-exposure dithered narcissus.galaxies.population + genshear smooth Stein size-split mocks
(1,500 90-deg pairs = 3,000 galaxies/arm with common random numbers) to measure coadd
size-split residual delta(Delta m) suppression.

HARD BLINDING WALL: Strictly mock simulations + real star-only optical template.
ZERO real galaxy shear or cosmology!
"""

from __future__ import annotations

import importlib.util as _ilu
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import galsim
import jax
import numpy as np
import treecorr
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection

import narcissus.galaxies.population as pop
from narcissus.measure import SmoothSizeSplitSpec, calibrate_genshear_paired_size_split
from narcissus.images.psf import (
    StaticOpticalTemplate,
    build_default_megacam_dither,
    eval_static_optical_template,
    fit_ccd_poly_psf,
    fit_static_optical_template,
    fit_static_template_residual_psf,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
    stack_coadd_galaxy_stamps,
    stack_coadd_psf_stamps,
)

# Reuse exact Schneider+2010 log-COSEBI & multiscale pure B-mode tools from delta7
_bm_spec = _ilu.spec_from_file_location(
    "delta7_bmode_nulls",
    "/project/6001537/cmurray/holiday_watershed/narcissus-delta7/src/narcissus/bmode_nulls.py",
)
_bm_mod = _ilu.module_from_spec(_bm_spec)
sys.modules["delta7_bmode_nulls"] = _bm_mod
_bm_spec.loader.exec_module(_bm_mod)
compute_log_cosebi_filters = _bm_mod.compute_log_cosebi_filters
bmode_cosebis_from_corr = _bm_mod.bmode_cosebis_from_corr
bmode_bandpowers_from_corr = _bm_mod.bmode_bandpowers_from_corr

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
TPL_CACHE = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w5_static_optical_template.npz")
SPEC_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_spec.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w5_coadd_sparse_psf_bmode_mock.json")

SEED = 202612156
N_TILES = 48
N_GAL_PER_TILE = 12_000
N_EXP = 5
PIXEL_SCALE = 0.187
CCD_NX = 2048.0
CCD_NY = 4612.0
CCD_W_ARC = CCD_NX * PIXEL_SCALE  # 382.976" = 6.383'
CCD_H_ARC = CCD_NY * PIXEL_SCALE  # 862.444" = 14.374'
GAP_X_ARC = 13.1
GAP_Y_ARC = 13.1
PITCH_X = CCD_W_ARC + GAP_X_ARC
PITCH_Y = CCD_H_ARC + GAP_Y_ARC

# 4 rows x 10 cols = 40 MegaCam CCDs (~3960" x 3500" ~ 1.10 deg x 0.97 deg)
N_COLS = 10
N_ROWS = 4

EXP_FWHM = np.array([0.50, 0.60, 0.68, 0.76, 0.85], dtype=np.float64)  # Includes sharp seeing < 0.55"
EXP_WEIGHTS = (1.0 / (EXP_FWHM**2))
EXP_WEIGHTS = EXP_WEIGHTS / float(np.sum(EXP_WEIGHTS))

METHODS = ("psfex_deg2", "psfex_deg3", "static_res_deg1", "static_res_rbf")
REGIMES = (
    ("Q1_sparse_12", 12),
    ("Q1_sparse_18", 18),
    ("Q4_dense_80", 80),
)

_G: dict[str, object] = {}


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def load_or_fit_static_template() -> StaticOpticalTemplate:
    if TPL_CACHE.exists():
        d = np.load(TPL_CACHE)
        return StaticOpticalTemplate(
            grid=d["grid"].astype(np.float64),
            counts=d["counts"].astype(np.float64),
            n_ccds=int(d["n_ccds"]),
            nx=int(d["nx"]),
            ny=int(d["ny"]),
            ccd_nx=float(d["ccd_nx"]),
            ccd_ny=float(d["ccd_ny"]),
            shrink_n0=float(d["shrink_n0"]),
            t_mode="additive",
        )
    log("Template cache not yet written; fitting 40-CCD StaticOpticalTemplate directly from stars_flat.npz...")
    s = np.load(STARS_PATH)
    exp = s["exp"].astype(np.int64)
    ccd = s["ccd"].astype(np.int64)
    x = s["x"].astype(np.float64)
    y = s["y"].astype(np.float64)
    p1, p2 = s["p1"].astype(np.float64), s["p2"].astype(np.float64)
    q1, q2 = s["q1"].astype(np.float64), s["q2"].astype(np.float64)
    Tp, dT = s["Tp"].astype(np.float64), s["dT"].astype(np.float64)
    T = Tp / np.clip(1.0 - dT, 0.5, 1.5)
    e1, e2 = p1 + q1, p2 + q2
    ok = (
        np.isfinite(T) & np.isfinite(e1) & np.isfinite(e2)
        & (Tp > 0.02) & (Tp < 1.5) & (np.abs(dT) < 0.35)
        & (np.abs(q1) < 0.25) & (np.abs(q2) < 0.25)
        & (ccd >= 0) & (ccd < 40)
    )
    return fit_static_optical_template(
        exp[ok], ccd[ok], x[ok], y[ok], T[ok], e1[ok], e2[ok],
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, t_mode="additive",
    )


def _sky_to_megacam_ccd(u_arc: np.ndarray, v_arc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map focal-plane coordinates `(u_arc, v_arc)` in `[-W/2, W/2] x [-H/2, H/2]` to `(ccd, x_px, y_px, valid)`."""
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


def _smooth_atm_field(rng: np.random.Generator, u_arc: np.ndarray, v_arc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth random Fourier atmospheric turbulence field (~8' coherence) on one exposure."""
    n_modes = 16
    k_scale = 2.0 * np.pi / (16.0 * 60.0)  # 16' fundamental -> ~8' correlation scale
    kx = rng.normal(0.0, k_scale, size=n_modes)
    ky = rng.normal(0.0, k_scale, size=n_modes)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=(3, n_modes))
    amp_T = rng.normal(0.0, 0.006 / np.sqrt(n_modes), size=n_modes)
    amp_e1 = rng.normal(0.0, 0.011 / np.sqrt(n_modes), size=n_modes)
    amp_e2 = rng.normal(0.0, 0.011 / np.sqrt(n_modes), size=n_modes)
    arg = u_arc[:, None] * kx[None, :] + v_arc[:, None] * ky[None, :]
    dT = np.cos(arg + ph[0][None, :]) @ amp_T
    de1 = np.cos(arg + ph[1][None, :]) @ amp_e1
    de2 = np.cos(arg + ph[2][None, :]) @ amp_e2
    return dT, de1, de2


def _simulate_one_tile(tile_id: int) -> dict[str, object]:
    """Simulate one 5-exposure dithered 40-CCD MegaCam tile across all star-density regimes and methods."""
    tpl: StaticOpticalTemplate = _G["tpl"]
    filt_small = _G["filt_small"]
    filt_full = _G["filt_full"]
    r_ap = _G["r_ap"]
    ell_edges = _G["ell_edges"]
    pattern = build_default_megacam_dither(n_exp=N_EXP, exp_weights=EXP_WEIGHTS)

    rng = np.random.default_rng(SEED + tile_id * 1009)
    # Place galaxies across the central 0.85 deg x 0.85 deg (~3060" x 3060") where all 5 dithers overlap
    half_span = 1500.0
    u_gal = rng.uniform(-half_span, half_span, size=N_GAL_PER_TILE)
    v_gal = rng.uniform(-half_span, half_span, size=N_GAL_PER_TILE)

    # Pre-draw per-exposure tracking, atmospheric Fourier parameters, and star positions
    exp_T0 = 0.43 * (EXP_FWHM**2)
    exp_e1_tr = rng.normal(0.0, 0.034, size=N_EXP)
    exp_e2_tr = rng.normal(0.0, 0.034, size=N_EXP)
    # Atmospheric Fourier realizations per exposure
    atm_params = []
    for k in range(N_EXP):
        n_modes = 16
        k_scale = 2.0 * np.pi / (16.0 * 60.0)
        atm_params.append((
            rng.normal(0.0, k_scale, size=n_modes),
            rng.normal(0.0, k_scale, size=n_modes),
            rng.uniform(0.0, 2.0 * np.pi, size=(3, n_modes)),
            rng.normal(0.0, 0.006 / np.sqrt(n_modes), size=n_modes),
            rng.normal(0.0, 0.011 / np.sqrt(n_modes), size=n_modes),
            rng.normal(0.0, 0.011 / np.sqrt(n_modes), size=n_modes),
        ))

    def _eval_atm(k: int, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kx, ky, ph, aT, a1, a2 = atm_params[k]
        arg = u[:, None] * kx[None, :] + v[:, None] * ky[None, :]
        return (
            np.cos(arg + ph[0][None, :]) @ aT,
            np.cos(arg + ph[1][None, :]) @ a1,
            np.cos(arg + ph[2][None, :]) @ a2,
        )

    # Compute true single-exposure PSF at galaxy positions for all 5 exposures
    gal_ccd = np.empty((N_EXP, N_GAL_PER_TILE), dtype=np.int64)
    gal_x = np.empty((N_EXP, N_GAL_PER_TILE), dtype=np.float64)
    gal_y = np.empty((N_EXP, N_GAL_PER_TILE), dtype=np.float64)
    gal_cov = np.empty((N_EXP, N_GAL_PER_TILE), dtype=bool)
    gal_T_true = np.zeros((N_EXP, N_GAL_PER_TILE), dtype=np.float64)
    gal_e1_true = np.zeros((N_EXP, N_GAL_PER_TILE), dtype=np.float64)
    gal_e2_true = np.zeros((N_EXP, N_GAL_PER_TILE), dtype=np.float64)

    for k, (du, dv) in enumerate(pattern.offsets_arcsec):
        uk = u_gal + du
        vk = v_gal + dv
        cc, gx, gy, val = _sky_to_megacam_ccd(uk, vk)
        gal_ccd[k] = cc
        gal_x[k] = gx
        gal_y[k] = gy
        gal_cov[k] = val
        if np.any(val):
            opt = eval_static_optical_template(tpl, cc[val], gx[val], gy[val], bilinear=True)
            aT, a1, a2 = _eval_atm(k, uk[val], vk[val])
            gal_T_true[k, val] = np.maximum(exp_T0[k] + opt[:, 0] + aT, 0.04)
            gal_e1_true[k, val] = exp_e1_tr[k] + opt[:, 1] + a1
            gal_e2_true[k, val] = exp_e2_tr[k] + opt[:, 2] + a2

    ok_gal = np.sum(gal_cov, axis=0) >= 1
    u_g = u_gal[ok_gal]
    v_g = v_gal[ok_gal]
    cov_g = gal_cov[:, ok_gal]  # (N_EXP, N_ok)
    w_eff = np.where(cov_g, EXP_WEIGHTS[:, None], 0.0)
    w_eff /= np.sum(w_eff, axis=0, keepdims=True)

    T_true_exp = gal_T_true[:, ok_gal]
    e1_true_exp = gal_e1_true[:, ok_gal]
    e2_true_exp = gal_e2_true[:, ok_gal]
    T_true_coadd = np.sum(w_eff * T_true_exp, axis=0)
    wt_true = w_eff * T_true_exp
    wt_true /= np.sum(wt_true, axis=0, keepdims=True)
    e1_true_coadd = np.sum(wt_true * e1_true_exp, axis=0)
    e2_true_coadd = np.sum(wt_true * e2_true_exp, axis=0)

    ra_deg = u_g / 3600.0
    dec_deg = v_g / 3600.0

    tile_out: dict[str, object] = {"tile_id": tile_id, "n_gal": int(len(u_g)), "regimes": {}}

    for rname, n_stars_ccd in REGIMES:
        # Allocate predicted single-exposure arrays for each method
        pred_T = {m: np.zeros_like(T_true_exp) for m in METHODS}
        pred_e1 = {m: np.zeros_like(e1_true_exp) for m in METHODS}
        pred_e2 = {m: np.zeros_like(e2_true_exp) for m in METHODS}

        for k, (du, dv) in enumerate(pattern.offsets_arcsec):
            cc_k = gal_ccd[k, ok_gal]
            gx_k = gal_x[k, ok_gal]
            gy_k = gal_y[k, ok_gal]
            for c in range(40):
                mg = cc_k == c
                if not np.any(mg):
                    continue
                row_c, col_c = divmod(c, N_COLS)
                sx = rng.uniform(1.0, CCD_NX, size=n_stars_ccd)
                sy = rng.uniform(1.0, CCD_NY, size=n_stars_ccd)
                su = col_c * PITCH_X + (sx - 1.0) * PIXEL_SCALE - 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
                sv = row_c * PITCH_Y + (sy - 1.0) * PIXEL_SCALE - 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)

                opt_s = eval_static_optical_template(tpl, c, sx, sy, bilinear=True)
                aT_s, a1_s, a2_s = _eval_atm(k, su, sv)
                # Realistic per-star measurement noise (matching real UNIONS reserve stars)
                sT = np.maximum(exp_T0[k] + opt_s[:, 0] + aT_s + rng.normal(0.0, 0.0045, size=n_stars_ccd), 0.04)
                se1 = exp_e1_tr[k] + opt_s[:, 1] + a1_s + rng.normal(0.0, 0.0075, size=n_stars_ccd)
                se2 = exp_e2_tr[k] + opt_s[:, 2] + a2_s + rng.normal(0.0, 0.0075, size=n_stars_ccd)
                Ys = np.column_stack([sT, se1, se2])

                xg, yg = gx_k[mg], gy_k[mg]

                f_p2 = fit_ccd_poly_psf(sx, sy, Ys, degree=2, ridge=0.0)
                pr2 = predict_ccd_poly_psf(f_p2, xg, yg)
                pred_T["psfex_deg2"][k, mg] = np.clip(pr2[:, 0], 0.03, 1.5)
                pred_e1["psfex_deg2"][k, mg] = np.clip(pr2[:, 1], -0.5, 0.5)
                pred_e2["psfex_deg2"][k, mg] = np.clip(pr2[:, 2], -0.5, 0.5)

                f_p3 = fit_ccd_poly_psf(sx, sy, Ys, degree=3, ridge=0.0)
                pr3 = predict_ccd_poly_psf(f_p3, xg, yg)
                pred_T["psfex_deg3"][k, mg] = np.clip(pr3[:, 0], 0.03, 1.5)
                pred_e1["psfex_deg3"][k, mg] = np.clip(pr3[:, 1], -0.5, 0.5)
                pred_e2["psfex_deg3"][k, mg] = np.clip(pr3[:, 2], -0.5, 0.5)

                f_s1 = fit_static_template_residual_psf(c, sx, sy, sT, se1, se2, tpl, method="poly", degree=1, ridge=0.05)
                t1, e11, e21 = predict_static_template_residual_psf(f_s1, tpl, xg, yg)
                pred_T["static_res_deg1"][k, mg] = np.clip(t1, 0.03, 1.5)
                pred_e1["static_res_deg1"][k, mg] = np.clip(e11, -0.5, 0.5)
                pred_e2["static_res_deg1"][k, mg] = np.clip(e21, -0.5, 0.5)

                f_sr = fit_static_template_residual_psf(c, sx, sy, sT, se1, se2, tpl, method="rbf", rbf_length_scale_px=1200.0, rbf_noise_var=0.08)
                tr, e1r, e2r = predict_static_template_residual_psf(f_sr, tpl, xg, yg)
                pred_T["static_res_rbf"][k, mg] = np.clip(tr, 0.03, 1.5)
                pred_e1["static_res_rbf"][k, mg] = np.clip(e1r, -0.5, 0.5)
                pred_e2["static_res_rbf"][k, mg] = np.clip(e2r, -0.5, 0.5)

        reg_out = {}
        for m in METHODS:
            Tm_coadd = np.sum(w_eff * pred_T[m], axis=0)
            wt_m = w_eff * pred_T[m]
            wt_m /= np.sum(wt_m, axis=0, keepdims=True)
            e1m_coadd = np.sum(wt_m * pred_e1[m], axis=0)
            e2m_coadd = np.sum(wt_m * pred_e2[m], axis=0)

            de1 = e1_true_coadd - e1m_coadd
            de2 = e2_true_coadd - e2m_coadd
            dT_T = (T_true_coadd - Tm_coadd) / np.maximum(T_true_coadd, 1e-6)
            # Full Paulin-Henriksson / Jarvis leaked shear (beta=1, eta=1)
            g1_leak = de1 + e1m_coadd * dT_T
            g2_leak = de2 + e2m_coadd * dT_T

            # Pure B-mode <M_x^2(R)>, COSEBI B_n (0.5'-5' and 0.5'-30'), and C_ell^{BB}
            cat_leak = treecorr.Catalog(ra=ra_deg, dec=dec_deg, g1=g1_leak, g2=g2_leak, ra_units="deg", dec_units="deg")
            gg_fine = treecorr.GGCorrelation(
                min_sep=0.1, max_sep=35.0, bin_size=0.04, sep_units="arcmin", bin_slop=0.5, num_threads=1
            )
            gg_fine.process(cat_leak)
            _, _, mx2, _, _ = gg_fine.calculateMapSq(R=r_ap, m2_uform="Schneider")

            # COSEBI B_n on [0.5', 5']
            gg_s = treecorr.GGCorrelation(
                min_sep=0.5, max_sep=5.0, nbins=120, sep_units="arcmin", bin_slop=0.5, num_threads=1
            )
            gg_s.process(cat_leak)
            bn_s = bmode_cosebis_from_corr(
                gg_s.meanr, gg_s.xip, gg_s.xim, gg_s.varxip, gg_s.varxim, filt_small
            )["B_n"]

            # COSEBI B_n on [0.5', 30']
            gg_f = treecorr.GGCorrelation(
                min_sep=0.5, max_sep=30.0, nbins=150, sep_units="arcmin", bin_slop=0.5, num_threads=1
            )
            gg_f.process(cat_leak)
            bn_f = bmode_cosebis_from_corr(
                gg_f.meanr, gg_f.xip, gg_f.xim, gg_f.varxip, gg_f.varxim, filt_full
            )["B_n"]

            # Pure B-mode bandpowers C_ell^{BB}
            bp = bmode_bandpowers_from_corr(
                gg_fine.meanr, gg_fine.xip, gg_fine.xim, gg_fine.varxip, gg_fine.varxim, ell_edges
            )

            reg_out[m] = {
                "sigma_de_coadd": float(np.sqrt(np.mean(de1**2 + de2**2) / 2.0)),
                "sigma_dT_T_coadd": float(np.sqrt(np.mean(dT_T**2))),
                "sigma_g_leak": float(np.sqrt(np.mean(g1_leak**2 + g2_leak**2) / 2.0)),
                "mx2": [float(v) for v in mx2],
                "bn_0p5_5": [float(v) for v in bn_s],
                "bn_0p5_30": [float(v) for v in bn_f],
                "cl_bb": [float(v) for v in bp["C_BB"]],
                # Save representative residual samples from tile 0 for Part B genshear size-split
                "sample_dT_T": [float(v) for v in dT_T[:2000]] if tile_id == 0 else None,
                "sample_de1": [float(v) for v in de1[:2000]] if tile_id == 0 else None,
                "sample_de2": [float(v) for v in de2[:2000]] if tile_id == 0 else None,
            }
        tile_out["regimes"][rname] = reg_out
    return tile_out


def run_part_b_coadd_sizesplit(tile0_regimes: dict[str, object]) -> dict[str, object]:
    """Part B: Propagate Q1 sparse vs Q4 dense coadd PSF residuals into 5-exp genshear size-split mocks."""
    log("Part B: Running 5-exposure dithered genshear smooth size-split calibration across sparse vs dense PSF residuals...")
    spec = SmoothSizeSplitSpec.from_dict(json.loads(SPEC_JSON.read_text()))
    n_pairs = 1500  # 3,000 galaxies per arm (90-deg shape-noise cancelled)
    stamp_size = 65
    psf_size = 51
    g_true = 0.02
    sigma_coadd = 0.0024

    # Sample UNIONS r-band galaxies
    params = pop.default_params()
    tables = pop.sed_tables(("cfht_megacam-r",))
    p_targ = pop.sample_population(params, tables, area=0.25, key=jax.random.PRNGKey(SEED + 50), mag_limit=24.4, band="cfht_megacam-r")
    is_gal = (p_targ.object_type == 0) & np.isfinite(p_targ.flux[:, 0]) & (p_targ.flux[:, 0] > 0)
    mag_r = 22.5 - 2.5 * np.log10(np.maximum(p_targ.flux[:, 0], 1e-12))
    sel = is_gal & (mag_r >= 20.0) & (mag_r <= 24.3) & (p_targ.hlr >= 0.08) & (p_targ.hlr <= 1.2)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(SEED + 51)
    pick = rng.choice(idx, size=n_pairs, replace=len(idx) < n_pairs)

    e1_0 = np.asarray(p_targ.e1[pick], dtype=np.float64)
    e2_0 = np.asarray(p_targ.e2[pick], dtype=np.float64)
    emag = np.hypot(e1_0, e2_0)
    sc = np.where(emag > 0.70, 0.70 / np.maximum(emag, 1e-12), 1.0)
    e1_0 *= sc
    e2_0 *= sc

    flux = np.concatenate([p_targ.flux[pick, 0], p_targ.flux[pick, 0]]).astype(np.float64)
    hlr = np.concatenate([p_targ.hlr[pick], p_targ.hlr[pick]]).astype(np.float64)
    sersic_n = np.clip(np.concatenate([p_targ.sersic_n[pick], p_targ.sersic_n[pick]]), 0.6, 3.5).astype(np.float64)
    e1 = np.concatenate([e1_0, -e1_0])
    e2 = np.concatenate([e2_0, -e2_0])
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)]).astype(np.int64)
    n_gal = 2 * n_pairs

    # Build true 5-exposure stacked coadd PSF
    e1_tr = np.array([+0.030, -0.022, +0.015, -0.034, +0.025], dtype=np.float64)
    e2_tr = np.array([-0.018, +0.032, -0.026, +0.014, +0.028], dtype=np.float64)
    psf_stamps = []
    for k in range(N_EXP):
        pk = galsim.Moffat(beta=3.5, fwhm=float(EXP_FWHM[k])).shear(g1=float(e1_tr[k]), g2=float(e2_tr[k]))
        imk = pk.drawImage(nx=psf_size, ny=psf_size, scale=PIXEL_SCALE).array.astype(np.float64)
        imk /= float(imk.sum())
        psf_stamps.append(imk)
    coadd_psf_true = stack_coadd_psf_stamps(psf_stamps, EXP_WEIGHTS, pixel_scale=PIXEL_SCALE)
    psf_true_gs = galsim.InterpolatedImage(galsim.Image(coadd_psf_true, scale=PIXEL_SCALE), normalization="flux")

    # Pre-render true sheared (+g1, -g1) noisy coadd galaxy stamps once (common random numbers across all PSF model arms!)
    noise_cube = rng.normal(0.0, sigma_coadd, size=(n_gal, stamp_size, stamp_size)).astype(np.float32)
    gal_plus = np.empty((n_gal, stamp_size, stamp_size), dtype=np.float32)
    gal_minus = np.empty((n_gal, stamp_size, stamp_size), dtype=np.float32)
    for i in range(n_gal):
        g0 = galsim.Sersic(n=float(sersic_n[i]), half_light_radius=float(hlr[i]), flux=float(flux[i])).shear(
            g1=float(e1[i]), g2=float(e2[i])
        )
        ip = galsim.Convolve([g0.shear(g1=+g_true, g2=0.0), psf_true_gs]).drawImage(
            nx=stamp_size, ny=stamp_size, scale=PIXEL_SCALE
        ).array.astype(np.float32)
        im = galsim.Convolve([g0.shear(g1=-g_true, g2=0.0), psf_true_gs]).drawImage(
            nx=stamp_size, ny=stamp_size, scale=PIXEL_SCALE
        ).array.astype(np.float32)
        gal_plus[i] = ip + noise_cube[i]
        gal_minus[i] = im + noise_cube[i]

    mks = np.zeros((n_gal, stamp_size, stamp_size), dtype=bool)
    jacs = np.broadcast_to(
        np.array([[PIXEL_SCALE, 0.0], [0.0, PIXEL_SCALE]], dtype=np.float64)[None, :, :], (n_gal, 2, 2)
    ).copy()
    sigs = np.full(n_gal, sigma_coadd, dtype=np.float64)
    half = (stamp_size - 1) / 2.0
    cens = np.full((n_gal, 2), half, dtype=np.float64)
    obj_start = np.arange(n_gal + 1, dtype=np.int64)
    seeds_gs = np.uint64(70000) + np.arange(n_gal, dtype=np.uint64)
    obj_ids = np.arange(1, n_gal + 1, dtype=np.int64)
    halves = {
        "all": (spec.t_min, spec.t_max),
        "small": (spec.t_min, spec.t_split),
        "large": (spec.t_split, spec.t_max),
    }

    def _measure_halves(stamps: np.ndarray, psf_batch: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        batch = StampBatch(
            images=stamps,
            masks=mks,
            psfs=psf_batch,
            jacobians=jacs,
            centres=cens,
            sigma=sigs,
            obj_start=obj_start,
            seed=seeds_gs,
            object_id=obj_ids,
        )
        out = {}
        for hname, (t_lo, t_hi) in halves.items():
            gs_sel = GsSelection(snr=(spec.snr_min, spec.snr_max), size=(t_lo, t_hi), delta=spec.delta_size)
            gs_cfg = GsConfig(estimator=spec.estimator, selection=gs_sel, batch_size=256, epoch_budget=512)
            est = gs_measure(batch, gs_cfg)
            out[hname] = {
                "e1": np.asarray(est.e[:, 0], dtype=np.float64),
                "e2": np.asarray(est.e[:, 1], dtype=np.float64),
                "w": np.asarray(est.w, dtype=np.float64),
                "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
                "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
                "flags": np.asarray(est.flags, dtype=np.int32),
            }
        return out

    def _measure_arm(dT_arr: np.ndarray, de1_arr: np.ndarray, de2_arr: np.ndarray) -> dict[str, object]:
        # Build per-galaxy assumed coadd PSF stamp perturbed by (-dT_T, -de1, -de2)
        psf_batch = np.empty((n_gal, psf_size, psf_size), dtype=np.float32)
        for i in range(n_gal):
            dt = float(np.clip(dT_arr[i], -0.25, 0.25))
            d1 = float(np.clip(de1_arr[i], -0.15, 0.15))
            d2 = float(np.clip(de2_arr[i], -0.15, 0.15))
            obj = psf_true_gs.dilate(float(np.sqrt(max(1.0 - dt, 0.5)))).shear(g1=-d1, g2=-d2)
            st = obj.drawImage(nx=psf_size, ny=psf_size, scale=PIXEL_SCALE, method="no_pixel").array.astype(np.float64)
            st /= max(float(st.sum()), 1e-12)
            psf_batch[i] = st.astype(np.float32)

        gs_pos = _measure_halves(gal_plus, psf_batch)
        gs_neg = _measure_halves(gal_minus, psf_batch)
        cal = calibrate_genshear_paired_size_split(gs_pos, gs_neg, pair_id, g_true=g_true, n_jackknife=20)
        return asdict(cal)

    arms = [
        ("truth_zero_resid", np.zeros(n_gal), np.zeros(n_gal), np.zeros(n_gal)),
        ("Q1_sparse12_psfex_deg3",
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["psfex_deg3"]["sample_dT_T"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["psfex_deg3"]["sample_de1"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["psfex_deg3"]["sample_de2"]), n_gal)),
        ("Q1_sparse12_psfex_deg2",
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["psfex_deg2"]["sample_dT_T"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["psfex_deg2"]["sample_de1"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["psfex_deg2"]["sample_de2"]), n_gal)),
        ("Q1_sparse12_static_res_deg1",
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["static_res_deg1"]["sample_dT_T"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["static_res_deg1"]["sample_de1"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["static_res_deg1"]["sample_de2"]), n_gal)),
        ("Q1_sparse12_static_res_rbf",
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["static_res_rbf"]["sample_dT_T"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["static_res_rbf"]["sample_de1"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q1_sparse_12"]["static_res_rbf"]["sample_de2"]), n_gal)),
        ("Q4_dense80_psfex_deg3",
         np.resize(np.asarray(tile0_regimes["Q4_dense_80"]["psfex_deg3"]["sample_dT_T"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q4_dense_80"]["psfex_deg3"]["sample_de1"]), n_gal),
         np.resize(np.asarray(tile0_regimes["Q4_dense_80"]["psfex_deg3"]["sample_de2"]), n_gal)),
    ]

    arm_res = {}
    for name, dT_a, de1_a, de2_a in arms:
        arm_res[name] = _measure_arm(dT_a, de1_a, de2_a)
        r = arm_res[name]
        log(
            f"  [Size-Split {name:28s}] m_all={r['m_all']:+.5f}+/-{r['m_all_err']:.5f}, "
            f"Delta_m={r['delta_m']:+.5f}+/-{r['delta_m_err']:.5f}"
        )

    dm_truth = arm_res["truth_zero_resid"]["delta_m"]
    for name in arm_res:
        arm_res[name]["crn_shift_delta_m_vs_truth"] = float(arm_res[name]["delta_m"] - dm_truth)
    return {"n_pairs": n_pairs, "g_true": g_true, "arms": arm_res}


def main() -> None:
    t0 = time.time()
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 24)
    log(f"Starting River 1 Wave 5 Pillar 2 ({N_TILES} 5-exp MegaCam tiles, {n_workers} workers)")

    tpl = load_or_fit_static_template()
    r_ap = np.array([0.8, 1.2, 1.8, 2.4, 3.1, 4.0, 5.0, 6.5, 8.8, 12.0, 16.0], dtype=np.float64)
    ell_edges = np.geomspace(350.0, 12000.0, 10)
    filt_small = compute_log_cosebi_filters(0.5, 5.0, n_modes=6)
    filt_full = compute_log_cosebi_filters(0.5, 30.0, n_modes=6)

    _G.update({
        "tpl": tpl,
        "r_ap": r_ap,
        "ell_edges": ell_edges,
        "filt_small": filt_small,
        "filt_full": filt_full,
    })

    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        tiles = list(ex.map(_simulate_one_tile, range(N_TILES)))

    log(f"Simulated {len(tiles)} 5-exp dithered 40-CCD tiles in {time.time() - t0:.1f}s")

    # Aggregate across all 48 tiles (mean + standard error of mean across tiles)
    agg: dict[str, object] = {
        "n_tiles": N_TILES,
        "n_gal_per_tile": N_GAL_PER_TILE,
        "n_exp": N_EXP,
        "r_ap_arcmin": [float(v) for v in r_ap],
        "ell_edges": [float(v) for v in ell_edges],
        "ell_centers": [float(np.sqrt(ell_edges[i] * ell_edges[i + 1])) for i in range(len(ell_edges) - 1)],
        "regimes": {},
    }

    idx_3p1 = int(np.argmin(np.abs(r_ap - 3.1)))
    idx_4p0 = int(np.argmin(np.abs(r_ap - 4.0)))

    for rname, n_stars_ccd in REGIMES:
        agg["regimes"][rname] = {"n_stars_per_ccd": n_stars_ccd, "methods": {}}
        for m in METHODS:
            mx2_arr = np.array([t["regimes"][rname][m]["mx2"] for t in tiles], dtype=np.float64)
            bn_s_arr = np.array([t["regimes"][rname][m]["bn_0p5_5"] for t in tiles], dtype=np.float64)
            bn_f_arr = np.array([t["regimes"][rname][m]["bn_0p5_30"] for t in tiles], dtype=np.float64)
            cl_arr = np.array([t["regimes"][rname][m]["cl_bb"] for t in tiles], dtype=np.float64)
            s_de = float(np.mean([t["regimes"][rname][m]["sigma_de_coadd"] for t in tiles]))
            s_dT = float(np.mean([t["regimes"][rname][m]["sigma_dT_T_coadd"] for t in tiles]))
            s_gl = float(np.mean([t["regimes"][rname][m]["sigma_g_leak"] for t in tiles]))

            mx2_mean = np.mean(mx2_arr, axis=0)
            mx2_se = np.std(mx2_arr, axis=0, ddof=1) / np.sqrt(N_TILES)
            bn_s_mean = np.mean(bn_s_arr, axis=0)
            bn_s_se = np.std(bn_s_arr, axis=0, ddof=1) / np.sqrt(N_TILES)
            bn_f_mean = np.mean(bn_f_arr, axis=0)
            bn_f_se = np.std(bn_f_arr, axis=0, ddof=1) / np.sqrt(N_TILES)
            cl_mean = np.mean(cl_arr, axis=0)
            cl_se = np.std(cl_arr, axis=0, ddof=1) / np.sqrt(N_TILES)

            agg["regimes"][rname]["methods"][m] = {
                "sigma_de_coadd": s_de,
                "sigma_dT_T_coadd": s_dT,
                "sigma_g_leak": s_gl,
                "mx2_mean": [float(v) for v in mx2_mean],
                "mx2_se": [float(v) for v in mx2_se],
                "mx2_at_3p1_arcmin": float(mx2_mean[idx_3p1]),
                "mx2_at_4p0_arcmin": float(mx2_mean[idx_4p0]),
                "mx2_peak_below_5arcmin": float(np.max(mx2_mean[r_ap <= 5.0])),
                "mx2_peak_R_arcmin": float(r_ap[int(np.argmax(mx2_mean))]),
                "bn_0p5_5_mean": [float(v) for v in bn_s_mean],
                "bn_0p5_5_se": [float(v) for v in bn_s_se],
                "bn_0p5_5_rms": float(np.sqrt(np.mean(bn_s_mean**2))),
                "bn_0p5_30_mean": [float(v) for v in bn_f_mean],
                "bn_0p5_30_se": [float(v) for v in bn_f_se],
                "cl_bb_mean": [float(v) for v in cl_mean],
                "cl_bb_se": [float(v) for v in cl_se],
            }
            log(
                f"  [{rname:13s} | {m:15s}] coadd de={s_de:.5f}, dT/T={s_dT:.5f} | "
                f"Mx2(3.1')={mx2_mean[idx_3p1]:.3e}, Mx2(4.0')={mx2_mean[idx_4p0]:.3e} "
                f"(peak={np.max(mx2_mean):.3e} at R={r_ap[int(np.argmax(mx2_mean))]:.1f}')"
            )

    # Part B: 5-exposure genshear smooth size-split calibration with tile 0 residual distributions
    part_b = run_part_b_coadd_sizesplit(tiles[0]["regimes"])

    summary = {
        "blinding_guardrail": "STRICTLY MOCK SIMULATIONS + STAR-ONLY STATIC OPTICAL TEMPLATE. ZERO REAL GALAXY DATA OR COSMOLOGY.",
        "part_a_coadd_bmode_mocks": agg,
        "part_b_coadd_genshear_sizesplit": part_b,
        "runtime_sec": float(time.time() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
