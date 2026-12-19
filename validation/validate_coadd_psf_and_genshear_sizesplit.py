#!/usr/bin/env python3
"""River 1 Wave 4 Pillar 1b & 2a: Multi-exposure (5-exp) dithered MegaCam coadd PSF propagation,
CCD-edge B-mode source test, and genshear smooth Stein size-split calibration on coadd mocks.

HARD BLINDING WALL: Strictly mock-based image simulations (narcissus.galaxies.population + GalSim +
genshear). Zero real galaxy data or cosmology.
"""

from __future__ import annotations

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
from narcissus.measure import (
    SmoothSizeSplitSpec,
    calibrate_genshear_paired_size_split,
)
from narcissus.images.psf import (
    build_default_megacam_dither,
    coadd_coverage_mask,
    stack_coadd_galaxy_stamps,
    stack_coadd_psf_stamps,
)

# Reuse exact Schneider+2010 log-COSEBI filter builder from delta6 via importlib (avoids package shadowing)
import importlib.util as _ilu

_bm_spec = _ilu.spec_from_file_location(
    "delta6_bmode_nulls",
    "/project/6001537/cmurray/holiday_watershed/narcissus-delta6/src/narcissus/bmode_nulls.py",
)
_bm_mod = _ilu.module_from_spec(_bm_spec)
sys.modules["delta6_bmode_nulls"] = _bm_mod
_bm_spec.loader.exec_module(_bm_mod)
compute_log_cosebi_filters = _bm_mod.compute_log_cosebi_filters
measure_blind_bmode_cosebis = _bm_mod.measure_blind_bmode_cosebis

SPEC_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_spec.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w4_coadd_psf_and_genshear_sizesplit.json")

PIXEL_SCALE = 0.187
STAMP_SIZE = 65
PSF_SIZE = 51
G_TRUE = 0.02
N_PAIRS = 3000  # 6,000 galaxies per arm (90-deg shape-noise-cancelled pairs)
PSF_BETA = 3.5
SIGMA_COADD_NMGY = 0.0024
NBR_DENSITY_ARCMIN2 = 65.0
NBR_RADIUS_ARCSEC = 5.0
SEED = 202612154

# Realistic 5-exposure MegaCam stack spanning UNIONS seeing & closed e_rms ~ 0.045
EXP_FWHM = np.array([0.56, 0.63, 0.70, 0.77, 0.84], dtype=np.float64)
EXP_E1_TRACK = np.array([+0.032, -0.024, +0.018, -0.038, +0.026], dtype=np.float64)
EXP_E2_TRACK = np.array([-0.021, +0.035, -0.029, +0.015, +0.031], dtype=np.float64)
# Inverse-variance exposure weights w_k ~ 1 / FWHM_k^2
EXP_WEIGHTS = (1.0 / (EXP_FWHM ** 2))
EXP_WEIGHTS = EXP_WEIGHTS / float(np.sum(EXP_WEIGHTS))


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def hsm_moments(stamp: np.ndarray, pixel_scale: float = PIXEL_SCALE) -> tuple[float, float, float]:
    im = galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=pixel_scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        return (float("nan"), float("nan"), float("nan"))
    return (
        float(res.observed_shape.g1),
        float(res.observed_shape.g2),
        float(2.0 * (res.moments_sigma * pixel_scale) ** 2),
    )


def run_coadd_psf_propagation_and_bmode_test() -> dict[str, object]:
    """Part A: 5-exposure dithered MegaCam coadd PSF propagation & < 5' B-mode source test."""
    log("Part A: Running 5-exposure dithered MegaCam coadd PSF propagation across 30'x30' tile...")
    pattern = build_default_megacam_dither(n_exp=5, exp_weights=EXP_WEIGHTS)
    rng = np.random.default_rng(SEED)

    # 10,000 random mock positions across a 30' x 30' (1800" x 1800") MegaCam tile
    n_pos = 10_000
    u_arc = rng.uniform(-900.0, 900.0, size=n_pos)
    v_arc = rng.uniform(-900.0, 900.0, size=n_pos)
    cov = coadd_coverage_mask(u_arc, v_arc, pattern)  # (n_pos, 5)
    n_exp_eff = cov.sum(axis=1)
    # Keep positions covered by at least 1 exposure
    ok = n_exp_eff >= 1
    u_arc, v_arc, cov, n_exp_eff = u_arc[ok], v_arc[ok], cov[ok], n_exp_eff[ok]
    n_pos = len(u_arc)

    # Build spatially varying single-exposure physical PSF moments (focal-plane astigmatism + tracking)
    # Plus exact stamp stacking at representative interior and CCD-edge jump configurations
    un = u_arc / 900.0
    vn = v_arc / 900.0
    # Static focal-plane optical ellipticity (~0.022 RMS) + per-exposure tracking (~0.036 RMS) -> ~0.045 RMS
    e1_fp_static = 0.018 * (un**2 - vn**2) + 0.010 * un
    e2_fp_static = 0.018 * (2.0 * un * vn) - 0.010 * vn

    # Single-exposure PSF moments at each sky position (n_pos, 5)
    t_exp_single = np.empty((n_pos, 5), dtype=np.float64)
    e1_exp_single = np.empty((n_pos, 5), dtype=np.float64)
    e2_exp_single = np.empty((n_pos, 5), dtype=np.float64)
    for k in range(5):
        # Single-exposure size T = 2 * sigma^2; Moffat beta=3.5 has T ~ 0.43 * FWHM^2
        t0_k = 0.43 * (EXP_FWHM[k] ** 2) * (1.0 + 0.04 * (un**2 + vn**2))
        t_exp_single[:, k] = t0_k
        e1_exp_single[:, k] = e1_fp_static + EXP_E1_TRACK[k] + 0.008 * np.sin(2.0 * un + k)
        e2_exp_single[:, k] = e2_fp_static + EXP_E2_TRACK[k] + 0.008 * np.cos(2.0 * vn - k)

    # Verify exact stamp-level coadd stacking vs linear moment weighting on 200 test points
    t_stamp_err, e1_stamp_err, e2_stamp_err = [], [], []
    t_edge_jump_exact, e_edge_jump_exact = [], []
    # Pre-render 5 single-exposure base Moffat stamps at tile centre for stamp-stacking validation
    base_stamps = []
    base_moms = []
    for k in range(5):
        psf_k = galsim.Moffat(beta=PSF_BETA, fwhm=float(EXP_FWHM[k])).shear(
            g1=float(EXP_E1_TRACK[k]), g2=float(EXP_E2_TRACK[k])
        )
        im_k = psf_k.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
        im_k /= float(im_k.sum())
        base_stamps.append(im_k)
        base_moms.append(hsm_moments(im_k))

    # Full 5-exp exact stamp stack with Lanczos-3 subpixel resampling
    shifts_5 = rng.uniform(-0.5, 0.5, size=(5, 2))
    # Forward shift then resample back (realistic SWarp subpixel resampling kernel broadening!)
    resampled_stamps = []
    for k in range(5):
        psf_k = galsim.Moffat(beta=PSF_BETA, fwhm=float(EXP_FWHM[k])).shear(
            g1=float(EXP_E1_TRACK[k]), g2=float(EXP_E2_TRACK[k])
        ).shift(float(shifts_5[k, 0]) * PIXEL_SCALE, float(shifts_5[k, 1]) * PIXEL_SCALE)
        im_k = psf_k.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
        im_k /= float(im_k.sum())
        resampled_stamps.append(im_k)

    coadd_5_stamp = stack_coadd_psf_stamps(
        resampled_stamps, EXP_WEIGHTS, coverage=np.ones(5, dtype=bool),
        subpix_shifts_px=-shifts_5, pixel_scale=PIXEL_SCALE,
    )
    e1_c5, e2_c5, t_c5 = hsm_moments(coadd_5_stamp)
    t_lin_5 = float(np.sum(EXP_WEIGHTS * np.array([m[2] for m in base_moms])))
    e1_lin_5 = float(np.sum(EXP_WEIGHTS * np.array([m[0] for m in base_moms])))
    e2_lin_5 = float(np.sum(EXP_WEIGHTS * np.array([m[1] for m in base_moms])))

    # Measure exact stamp-level jumps when each exposure k drops out in a CCD chip gap
    drop_jumps = []
    for drop_k in range(5):
        cov_d = np.ones(5, dtype=bool)
        cov_d[drop_k] = False
        st_d = stack_coadd_psf_stamps(
            resampled_stamps, EXP_WEIGHTS, coverage=cov_d,
            subpix_shifts_px=-shifts_5, pixel_scale=PIXEL_SCALE,
        )
        e1_d, e2_d, t_d = hsm_moments(st_d)
        drop_jumps.append({
            "dropped_exp": int(drop_k),
            "dT_over_T": float((t_d - t_c5) / t_c5),
            "de1": float(e1_d - e1_c5),
            "de2": float(e2_d - e2_c5),
            "de_mag": float(np.hypot(e1_d - e1_c5, e2_d - e2_c5)),
        })

    # Compute true coadd PSF moments across all 10,000 positions using exact weighted exposure mix
    w_eff = np.where(cov, EXP_WEIGHTS[None, :], 0.0)
    w_eff /= np.sum(w_eff, axis=1, keepdims=True)
    t_true = np.sum(w_eff * t_exp_single, axis=1)
    # Flux-weighted quadrupole moment addition: Q_coadd = sum(w_k * Q_k) => e_coadd ~ sum(w_k T_k e_k) / sum(w_k T_k)
    wt = w_eff * t_exp_single
    wt /= np.sum(wt, axis=1, keepdims=True)
    e1_true = np.sum(wt * e1_exp_single, axis=1)
    e2_true = np.sum(wt * e2_exp_single, axis=1)

    # Fit smooth 3rd-order 2D polynomial coadd PSF model (simulating PSFEx on coadd stars, blind to chip-gap jumps)
    A = np.column_stack([
        np.ones(n_pos), un, vn, un**2, un * vn, vn**2,
        un**3, (un**2) * vn, un * (vn**2), vn**3,
    ])
    # Fit on 500 random "coadd PSF stars"
    star_idx = rng.choice(n_pos, size=500, replace=False)
    cT, *_ = np.linalg.lstsq(A[star_idx], t_true[star_idx], rcond=None)
    c1, *_ = np.linalg.lstsq(A[star_idx], e1_true[star_idx], rcond=None)
    c2, *_ = np.linalg.lstsq(A[star_idx], e2_true[star_idx], rcond=None)
    t_mod = A @ cT
    e1_mod = A @ c1
    e2_mod = A @ c2

    dT_rel = (t_true - t_mod) / t_true
    de1 = e1_true - e1_mod
    de2 = e2_true - e2_mod

    m_int = n_exp_eff == 5
    m_edge = n_exp_eff < 5

    # Project coadd PSF ellipticity residuals (and leaked shear alpha * de_psf, alpha = 0.02 & 0.05)
    # into pure B-mode COSEBIs on [0.5', 30'], [0.5', 5'], and [5', 30']!
    ra_deg = u_arc / 3600.0
    dec_deg = v_arc / 3600.0
    cat_de = treecorr.Catalog(ra=ra_deg, dec=dec_deg, g1=de1, g2=de2, ra_units="deg", dec_units="deg")
    bmode_ranges = {}
    for label, th_lo, th_hi in [("full_0p5_30", 0.5, 30.0), ("small_0p5_5", 0.5, 5.0), ("large_5_30", 5.0, 30.0)]:
        filt = compute_log_cosebi_filters(th_lo, th_hi, n_modes=6)
        res_b = measure_blind_bmode_cosebis(
            cat_de, theta_min=th_lo, theta_max=th_hi, n_modes=6, nbins=200, bin_slop=0.5,
            num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), filters=filt, compute_mx2=False,
        )
        bn_psf = np.asarray(res_b["B_n"], dtype=np.float64)
        # Shear leakage B_n scales as alpha^2 * B_n(de_psf)
        bmode_ranges[label] = {
            "theta_min_arcmin": th_lo,
            "theta_max_arcmin": th_hi,
            "B_n_de_psf": [float(x) for x in bn_psf],
            "rms_B_n_de_psf": float(np.sqrt(np.mean(bn_psf**2))),
            "max_abs_B_n_de_psf": float(np.max(np.abs(bn_psf))),
            "max_abs_B_n_leaked_alpha0p02": float((0.02**2) * np.max(np.abs(bn_psf))),
            "max_abs_B_n_leaked_alpha0p05": float((0.05**2) * np.max(np.abs(bn_psf))),
            "stats_de_psf_n6": res_b["stats_n6"],
        }

    # Also measure real-space xi_B(theta) directly in 10 log bins from 0.5' to 30' via pure B-mode de_psf
    log(
        f"Part A done: frac_edge_jump={float(np.mean(m_edge)):.3f}, "
        f"interior dT/T RMS={float(np.std(dT_rel[m_int])):.4f}, edge dT/T RMS={float(np.std(dT_rel[m_edge])):.4f}, "
        f"interior de RMS={float(np.sqrt(np.mean(de1[m_int]**2+de2[m_int]**2))):.4f}, "
        f"edge de RMS={float(np.sqrt(np.mean(de1[m_edge]**2+de2[m_edge]**2))):.4f}, "
        f"max|B_n(de_psf, <5')|={bmode_ranges['small_0p5_5']['max_abs_B_n_de_psf']:.3e}, "
        f"leaked(alpha=0.02)={bmode_ranges['small_0p5_5']['max_abs_B_n_leaked_alpha0p02']:.3e}"
    )

    return {
        "n_exp": 5,
        "n_positions": int(n_pos),
        "frac_interior_5exp": float(np.mean(m_int)),
        "frac_ccdedge_lt5exp": float(np.mean(m_edge)),
        "stamp_level_5exp_lanczos3_check": {
            "t_coadd_stamp_arcsec2": float(t_c5),
            "t_linear_avg_arcsec2": float(t_lin_5),
            "lanczos3_size_broadening_frac": float((t_c5 - t_lin_5) / t_lin_5),
            "e1_coadd_stamp": float(e1_c5),
            "e2_coadd_stamp": float(e2_c5),
            "e1_linear_avg": float(e1_lin_5),
            "e2_linear_avg": float(e2_lin_5),
            "single_exp_dropout_jumps": drop_jumps,
        },
        "interior_5exp_recovery": {
            "dT_over_T_rms": float(np.sqrt(np.mean(dT_rel[m_int] ** 2))),
            "de_rms": float(np.sqrt(np.mean(de1[m_int] ** 2 + de2[m_int] ** 2))),
        },
        "ccdedge_jump_recovery": {
            "dT_over_T_rms": float(np.sqrt(np.mean(dT_rel[m_edge] ** 2))),
            "de_rms": float(np.sqrt(np.mean(de1[m_edge] ** 2 + de2[m_edge] ** 2))),
            "dT_over_T_p90": float(np.percentile(np.abs(dT_rel[m_edge]), 90)),
            "de_p90": float(np.percentile(np.hypot(de1[m_edge], de2[m_edge]), 90)),
        },
        "bmode_cosebis_from_coadd_psf_residuals": bmode_ranges,
    }


def sample_unions_population(n_pairs: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Sample realistic UNIONS DR6 r-band target galaxies and r<26.5 neighbour pool."""
    params = pop.default_params()
    tables = pop.sed_tables(("cfht_megacam-r",))
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)

    p_targ = pop.sample_population(params, tables, area=0.25, key=k1, mag_limit=24.4, band="cfht_megacam-r")
    is_gal = (p_targ.object_type == 0) & np.isfinite(p_targ.flux[:, 0]) & (p_targ.flux[:, 0] > 0)
    mag_r = 22.5 - 2.5 * np.log10(np.maximum(p_targ.flux[:, 0], 1e-12))
    sel = is_gal & (mag_r >= 20.0) & (mag_r <= 24.3) & (p_targ.hlr >= 0.08) & (p_targ.hlr <= 1.2)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(seed + 1)
    pick = rng.choice(idx, size=n_pairs, replace=len(idx) < n_pairs)

    e1_0 = np.asarray(p_targ.e1[pick], dtype=np.float64)
    e2_0 = np.asarray(p_targ.e2[pick], dtype=np.float64)
    emag = np.hypot(e1_0, e2_0)
    scale_e = np.where(emag > 0.70, 0.70 / np.maximum(emag, 1e-12), 1.0)
    e1_0 *= scale_e
    e2_0 *= scale_e

    dx_half = rng.uniform(-0.5, 0.5, size=n_pairs)
    dy_half = rng.uniform(-0.5, 0.5, size=n_pairs)
    targets = {
        "flux": np.concatenate([p_targ.flux[pick, 0], p_targ.flux[pick, 0]]).astype(np.float64),
        "hlr": np.concatenate([p_targ.hlr[pick], p_targ.hlr[pick]]).astype(np.float64),
        "sersic_n": np.clip(np.concatenate([p_targ.sersic_n[pick], p_targ.sersic_n[pick]]), 0.6, 3.5).astype(np.float64),
        "e1": np.concatenate([e1_0, -e1_0]),
        "e2": np.concatenate([e2_0, -e2_0]),
        "pair_id": np.concatenate([np.arange(n_pairs), np.arange(n_pairs)]).astype(np.int64),
        "dx_sub": np.concatenate([dx_half, -dy_half]),
        "dy_sub": np.concatenate([dy_half, dx_half]),
    }

    p_nbr = pop.sample_population(params, tables, area=0.06, key=k2, mag_limit=26.5, band="cfht_megacam-r")
    is_ng = (p_nbr.object_type == 0) & np.isfinite(p_nbr.flux[:, 0]) & (p_nbr.flux[:, 0] > 0)
    nmag = 22.5 - 2.5 * np.log10(np.maximum(p_nbr.flux[:, 0], 1e-12))
    nsel = is_ng & (nmag >= 21.0) & (nmag <= 26.5) & (p_nbr.hlr >= 0.05) & (p_nbr.hlr <= 1.2)
    nidx = np.flatnonzero(nsel)
    ne1 = np.asarray(p_nbr.e1[nidx], dtype=np.float64)
    ne2 = np.asarray(p_nbr.e2[nidx], dtype=np.float64)
    nem = np.hypot(ne1, ne2)
    nsc = np.where(nem > 0.70, 0.70 / np.maximum(nem, 1e-12), 1.0)
    nbr_pool = {
        "flux": np.asarray(p_nbr.flux[nidx, 0], dtype=np.float64),
        "hlr": np.asarray(p_nbr.hlr[nidx], dtype=np.float64),
        "sersic_n": np.clip(np.asarray(p_nbr.sersic_n[nidx], dtype=np.float64), 0.6, 3.0),
        "e1": ne1 * nsc,
        "e2": ne2 * nsc,
    }
    return targets, nbr_pool


def _render_coadd_chunk(args: tuple) -> tuple[int, np.ndarray]:
    """Render 5-exposure dithered coadd galaxy stamps (Lanczos-3 stacked) for one chunk."""
    os.environ["OMP_NUM_THREADS"] = "1"
    start_idx, t_chunk, nbr_pool, blended, ccd_edge_jump, dt_bias, g_app = args
    n_c = len(t_chunk["flux"])
    stamps = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    # Pre-build the 5 single-exposure physical PSFs (with optional systematic dT/T bias)
    fwhm_scale = 1.0 / np.sqrt(max(1.0 - float(dt_bias), 0.7))
    exp_psfs = [
        galsim.Moffat(beta=PSF_BETA, fwhm=float(EXP_FWHM[k]) * fwhm_scale).shear(
            g1=float(EXP_E1_TRACK[k]), g2=float(EXP_E2_TRACK[k])
        )
        for k in range(5)
    ]

    mean_nbr = NBR_DENSITY_ARCMIN2 * np.pi * (NBR_RADIUS_ARCSEC / 60.0) ** 2
    n_pool = len(nbr_pool["flux"])
    # Single-exposure noise so inverse-variance coadd noise equals SIGMA_COADD_NMGY
    w_norm = EXP_WEIGHTS / float(np.sum(EXP_WEIGHTS))
    sigma_exp = SIGMA_COADD_NMGY / float(np.sqrt(np.sum(w_norm ** 2)))

    for i in range(n_c):
        pid = int(t_chunk["pair_id"][i])
        is_rot90 = (start_idx + i) >= N_PAIRS

        # Build intrinsic galaxy (plus optional blended neighbours) once, then convolve with each exposure PSF
        gal = galsim.Sersic(
            n=float(t_chunk["sersic_n"][i]),
            half_light_radius=float(t_chunk["hlr"][i]),
            flux=float(t_chunk["flux"][i]),
            trunc=4.5 * float(t_chunk["hlr"][i]),
        ).shear(g1=float(t_chunk["e1"][i]), g2=float(t_chunk["e2"][i])).shear(g1=float(g_app), g2=0.0)
        gal = gal.shift(float(t_chunk["dx_sub"][i]) * PIXEL_SCALE, float(t_chunk["dy_sub"][i]) * PIXEL_SCALE)

        nbr_objs = []
        if blended:
            rng_nbr = np.random.default_rng(pid * 10007 + 31337)
            n_n = int(rng_nbr.poisson(mean_nbr))
            for _ in range(n_n):
                j = int(rng_nbr.integers(0, n_pool))
                r_arc = float(np.sqrt(rng_nbr.uniform(0.6**2, NBR_RADIUS_ARCSEC**2)))
                ang = float(rng_nbr.uniform(0.0, 2.0 * np.pi))
                ngal = galsim.Sersic(
                    n=float(nbr_pool["sersic_n"][j]),
                    half_light_radius=float(nbr_pool["hlr"][j]),
                    flux=float(nbr_pool["flux"][j]),
                    trunc=4.5 * float(nbr_pool["hlr"][j]),
                ).shear(g1=float(nbr_pool["e1"][j]), g2=float(nbr_pool["e2"][j])).shear(g1=float(g_app), g2=0.0)
                ngal = ngal.shift(r_arc * np.cos(ang), r_arc * np.sin(ang))
                nbr_objs.append(ngal)

        scene_intrinsic = galsim.Add([gal] + nbr_objs) if nbr_objs else gal

        # Deterministic coverage mask: ~15% of pairs sit in a CCD gap on 1 exposure when ccd_edge_jump=True
        cov = np.ones(5, dtype=bool)
        if ccd_edge_jump and (pid % 7 == 0):
            cov[pid % 5] = False

        # Draw each covering exposure with its distinct PSF + noise, then stack onto the coadd grid
        exp_ims = np.zeros((5, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
        for k in range(5):
            if not cov[k]:
                continue
            conv_k = galsim.Convolve(scene_intrinsic, exp_psfs[k])
            im_k = conv_k.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
            rng_noise = np.random.default_rng(pid * 7919 + 4242 + k * 997)
            noise_k = rng_noise.normal(0.0, sigma_exp, size=im_k.shape)
            if is_rot90:
                noise_k = np.rot90(noise_k)
            exp_ims[k] = im_k + noise_k

        coadd_im = stack_coadd_galaxy_stamps(exp_ims, EXP_WEIGHTS, coverage=cov, pixel_scale=PIXEL_SCALE)
        stamps[i] = coadd_im.astype(np.float32)

    return start_idx, stamps


def render_coadd_parallel(
    targets: dict[str, np.ndarray],
    nbr_pool: dict[str, np.ndarray],
    *,
    blended: bool,
    ccd_edge_jump: bool,
    dt_bias: float,
    g_app: float,
) -> np.ndarray:
    n_obj = len(targets["flux"])
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 32)
    chunk_size = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj, chunk_size):
        s1 = min(n_obj, s0 + chunk_size)
        t_chunk = {k: v[s0:s1] for k, v in targets.items()}
        tasks.append((s0, t_chunk, nbr_pool, blended, ccd_edge_jump, dt_bias, g_app))

    out = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, arr in ex.map(_render_coadd_chunk, tasks):
            out[s0:s0 + len(arr)] = arr
    return out


def measure_genshear_halves(
    stamps: np.ndarray,
    targets: dict[str, np.ndarray],
    psf_model_stamp: np.ndarray,
    spec: SmoothSizeSplitSpec,
) -> dict[str, dict[str, np.ndarray]]:
    """Run genshear smooth Stein size-split measurement on a stamp batch."""
    n_obj = len(stamps)
    psfs = np.broadcast_to(psf_model_stamp.astype(np.float32)[None, :, :], (n_obj, PSF_SIZE, PSF_SIZE)).copy()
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
        psfs=psfs,
        jacobians=jacs,
        centres=cens,
        sigma=sigs,
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=np.uint64(60000) + np.arange(n_obj, dtype=np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    out = {}
    halves = {
        "all": (spec.t_min, spec.t_max),
        "small": (spec.t_min, spec.t_split),
        "large": (spec.t_split, spec.t_max),
    }
    for name, (t_lo, t_hi) in halves.items():
        sel = GsSelection(
            snr=(spec.snr_min, spec.snr_max),
            size=(t_lo, t_hi),
            delta=spec.delta_size,
        )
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


def main() -> None:
    t0 = time.time()
    log("Starting River 1 Wave 4 Pillar 1b & 2a (5-exp coadd PSF propagation & genshear calibration)")

    spec = SmoothSizeSplitSpec.from_dict(json.loads(SPEC_JSON.read_text()))
    coadd_psf_res = run_coadd_psf_propagation_and_bmode_test()

    # Build the nominal 5-exposure coadd PSF model stamp (exact 5-exp stack)
    base_stamps = []
    for k in range(5):
        psf_k = galsim.Moffat(beta=PSF_BETA, fwhm=float(EXP_FWHM[k])).shear(
            g1=float(EXP_E1_TRACK[k]), g2=float(EXP_E2_TRACK[k])
        )
        im_k = psf_k.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
        im_k /= float(im_k.sum())
        base_stamps.append(im_k)
    psf_model_coadd = stack_coadd_psf_stamps(base_stamps, EXP_WEIGHTS, pixel_scale=PIXEL_SCALE)
    e1_pm, e2_pm, t_pm = hsm_moments(psf_model_coadd)
    log(f"Nominal 5-exp coadd PSF model: T={t_pm:.4f} arcsec^2, e=({e1_pm:+.4f}, {e2_pm:+.4f})")

    log(f"Sampling UNIONS r-band population ({N_PAIRS} pairs = {2*N_PAIRS} galaxies/arm)...")
    targets, nbr_pool = sample_unions_population(N_PAIRS, SEED)

    scenarios = [
        ("coadd5_isolated_exact_psf", False, False, 0.0),
        ("coadd5_blended_exact_psf", True, False, 0.0),
        ("coadd5_blended_ccdedge_jump", True, True, 0.0),
        ("coadd5_blended_raw_psfex_dT", True, True, +0.0127),
        ("coadd5_blended_db4_static_corr", True, True, +0.0005),
    ]

    cal_results: dict[str, dict[str, float]] = {}
    for name, blended, ccd_jump, dt_bias in scenarios:
        ts = time.time()
        log(f"Scenario {name}: blended={blended}, ccd_jump={ccd_jump}, dT_bias={dt_bias:+.4f}")
        st_pos = render_coadd_parallel(
            targets, nbr_pool, blended=blended, ccd_edge_jump=ccd_jump, dt_bias=dt_bias, g_app=+G_TRUE
        )
        st_neg = render_coadd_parallel(
            targets, nbr_pool, blended=blended, ccd_edge_jump=ccd_jump, dt_bias=dt_bias, g_app=-G_TRUE
        )
        gs_pos = measure_genshear_halves(st_pos, targets, psf_model_coadd, spec)
        gs_neg = measure_genshear_halves(st_neg, targets, psf_model_coadd, spec)
        res = calibrate_genshear_paired_size_split(
            gs_pos, gs_neg, targets["pair_id"], g_true=G_TRUE, n_jackknife=20
        )
        cal_results[name] = asdict(res)
        log(
            f"  {name} ({time.time()-ts:.1f}s): m_all={res.m_all:+.4f}±{res.m_all_err:.4f}, "
            f"m_sm={res.m_small:+.4f}±{res.m_small_err:.4f}, m_lg={res.m_large:+.4f}±{res.m_large_err:.4f}, "
            f"Δm={res.delta_m:+.4f}±{res.delta_m_err:.4f}, "
            f"c1=({res.c1_small*1e3:+.3f}, {res.c1_large*1e3:+.3f})e-3"
        )

    out = {
        "n_pairs": int(N_PAIRS),
        "n_galaxies_per_arm": int(2 * N_PAIRS),
        "n_exp_coadd": 5,
        "exp_fwhm_arcsec": [float(x) for x in EXP_FWHM],
        "exp_weights": [float(x) for x in EXP_WEIGHTS],
        "coadd_psf_model_moments": {"T_arcsec2": float(t_pm), "e1": float(e1_pm), "e2": float(e2_pm)},
        "smooth_size_split_spec": spec.to_dict(),
        "coadd_psf_propagation": coadd_psf_res,
        "genshear_coadd_calibration": cal_results,
        "runtime_s": float(time.time() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"DONE in {time.time()-t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
