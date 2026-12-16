#!/usr/bin/env python3
"""Curiosity Delta Burst 14 (Stage 1): 40-CCD MegaCam Focal-Plane Chromatic Optics,
Outer-Chip-Row Isotropic PSF Steps, and Euclid DR1 Purity Cross-Check.

Processes ALL 1,846 Norder=5 UNIONS v2.0.0 PSFEx star shards at the individual star-exposure
level (preserving exact CCD_NB, X, Y, r_fp, phi_fp, T_PSF, RHO4) with exact streaming
Frisch-Waugh-Lovell (FWL) magnitude control (20 bins over 18 <= MAG <= 22) and 20-region
spatial jackknife error bars (accounting for multi-exposure star repeats and seeing).

Decisively separates three physical origins of MegaCam's ~35% non-atmospheric chromatic PSF:
  1. Wide-field corrector optics (smooth radial r_fp^2 + radial/tangential chromatic g_t, g_x)
  2. CCD silicon / AR-coating / batch physics (discrete chip-to-chip / row / ear steps)
  3. Uniform optics/detector floor (spatially flat across all 40 CCDs)
And directly tests the "outer-chip-row isotropic PSF step" seed across T_PSF, dT/T, RHO4,
and Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1!) verified pure stars.

STRICT HARD BLINDING WALL:
- Star catalogs (v2.0.0/catalogs/stars), single-object star photometry (comprehensive),
  and Euclid DR1 MER point-source purity flags ONLY.
- ZERO galaxy shear (e1, e2), ZERO real galaxy-galaxy E-mode spectra or cosmology.
- Strictly Euclid DR1-only (ZERO Q1).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import glob
import json
import os
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.euclid_blends import chord_from_arcsec, radec_to_unit_xyz
from narcissus.megacam_chromatic_psf import (
    fit_focal_plane_chromatic_models,
    megacam_ccd_grid_position,
    megacam_focal_plane_coords,
    project_radial_tangential_ellipticity,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst14_40ccd_chromatic_optics.json")

N_JK = 20
N_MAG_BINS = 20
MAG_LO, MAG_HI = 18.0, 22.0
N_RAD_BINS = 10
RAD_EDGES = np.linspace(0.0, 0.78, N_RAD_BINS + 1)
# Seeing quartiles matching Burst 12 exposure-level T_PSF edges (arcsec^2)
SEEING_EDGES = np.array([0.05, 0.145, 0.178, 0.218, 0.60], dtype=np.float64)
# Targets for streaming FWL slopes against x = g-r:
# 0: dt_rel, 1: dg1, 2: dg2, 3: dg_t, 4: dg_x, 5: drho4
TARGET_NAMES = ["dt_rel", "dg1", "dg2", "dg_t", "dg_x", "drho4"]
N_TARGETS = len(TARGET_NAMES)


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray | None = None) -> np.ndarray:
    m = mag.astype(np.float64)
    f = flag.astype(np.int32)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & (f == 0)
    if ext is not None:
        e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
        return np.where(ok, m - e, np.nan)
    return np.where(ok, m, np.nan)


def _accum_fwl_group(
    group_id: np.ndarray,
    n_groups: int,
    mag_bin: np.ndarray,
    x: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate exact streaming FWL sufficient statistics for shape (n_groups, N_MAG_BINS).

    Returns (cnt, sx, sxx, sy[T], sxy[T]) where ys has shape (N_TARGETS, N).
    """
    cell = group_id * N_MAG_BINS + mag_bin
    n_cells = n_groups * N_MAG_BINS
    cnt = np.bincount(cell, minlength=n_cells).astype(np.float64).reshape(n_groups, N_MAG_BINS)
    sx = np.bincount(cell, weights=x, minlength=n_cells).reshape(n_groups, N_MAG_BINS)
    sxx = np.bincount(cell, weights=x * x, minlength=n_cells).reshape(n_groups, N_MAG_BINS)
    sy = np.empty((N_TARGETS, n_groups, N_MAG_BINS), dtype=np.float64)
    sxy = np.empty((N_TARGETS, n_groups, N_MAG_BINS), dtype=np.float64)
    for t in range(N_TARGETS):
        yt = ys[t]
        sy[t] = np.bincount(cell, weights=yt, minlength=n_cells).reshape(n_groups, N_MAG_BINS)
        sxy[t] = np.bincount(cell, weights=x * yt, minlength=n_cells).reshape(n_groups, N_MAG_BINS)
    return cnt, sx, sxx, sy, sxy


def _fwl_slope_from_stats(
    cnt: np.ndarray,
    sx: np.ndarray,
    sxx: np.ndarray,
    sy: np.ndarray,
    sxy: np.ndarray,
) -> np.ndarray:
    """Compute exact FWL slope per group from sufficient stats of shape (..., n_groups, N_MAG_BINS)."""
    valid = cnt >= 2.0
    inv_n = np.where(valid, 1.0 / np.maximum(cnt, 1.0), 0.0)
    dxx = np.where(valid, sxx - sx * sx * inv_n, 0.0)
    dxy = np.where(valid, sxy - sx * sy * inv_n, 0.0)
    num = np.sum(dxy, axis=-1)
    den = np.sum(dxx, axis=-1)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)


def _jackknife_fwl(
    cnt_jk: np.ndarray,
    sx_jk: np.ndarray,
    sxx_jk: np.ndarray,
    sy_jk: np.ndarray,
    sxy_jk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute full-sample FWL slope and 20-region spatial jackknife SE.

    Input shapes:
      cnt_jk, sx_jk, sxx_jk: (N_JK, n_groups, N_MAG_BINS)
      sy_jk, sxy_jk:         (N_JK, N_TARGETS, n_groups, N_MAG_BINS)
    Returns (slope, se) each of shape (N_TARGETS, n_groups).
    """
    cnt_tot = np.sum(cnt_jk, axis=0)
    sx_tot = np.sum(sx_jk, axis=0)
    sxx_tot = np.sum(sxx_jk, axis=0)
    sy_tot = np.sum(sy_jk, axis=0)
    sxy_tot = np.sum(sxy_jk, axis=0)

    full = np.empty((N_TARGETS, cnt_tot.shape[0]), dtype=np.float64)
    for t in range(N_TARGETS):
        full[t] = _fwl_slope_from_stats(cnt_tot, sx_tot, sxx_tot, sy_tot[t], sxy_tot[t])

    loo = np.empty((N_JK, N_TARGETS, cnt_tot.shape[0]), dtype=np.float64)
    for k in range(N_JK):
        c_k = cnt_tot - cnt_jk[k]
        x_k = sx_tot - sx_jk[k]
        xx_k = sxx_tot - sxx_jk[k]
        for t in range(N_TARGETS):
            loo[k, t] = _fwl_slope_from_stats(c_k, x_k, xx_k, sy_tot[t] - sy_jk[k, t], sxy_tot[t] - sxy_jk[k, t])

    loo_mean = np.nanmean(loo, axis=0)
    n_valid = np.sum(np.isfinite(loo), axis=0)
    se = np.sqrt(
        np.where(
            n_valid > 1,
            (n_valid - 1.0) / np.maximum(n_valid, 1.0) * np.nansum((loo - loo_mean[None, :, :]) ** 2, axis=0),
            np.nan,
        )
    )
    return full, se


def _jackknife_means(cnt_jk: np.ndarray, sum_jk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute full-sample mean and jackknife SE from (N_JK, n_groups) count and sum arrays."""
    c_tot = np.sum(cnt_jk, axis=0)
    s_tot = np.sum(sum_jk, axis=0)
    mean_full = np.where(c_tot > 0, s_tot / np.maximum(c_tot, 1.0), np.nan)
    loo = np.where(
        (c_tot[None, :] - cnt_jk) > 0,
        (s_tot[None, :] - sum_jk) / np.maximum(c_tot[None, :] - cnt_jk, 1.0),
        np.nan,
    )
    loo_mean = np.nanmean(loo, axis=0)
    n_v = np.sum(np.isfinite(loo), axis=0)
    se = np.sqrt(
        np.where(
            n_v > 1,
            (n_v - 1.0) / np.maximum(n_v, 1.0) * np.nansum((loo - loo_mean[None, :]) ** 2, axis=0),
            np.nan,
        )
    )
    return mean_full, se


def _process_shard(args: tuple[int, str, tuple[float, float, float, float]]) -> dict[str, Any] | None:
    """Stream one Norder=5 shard into exact per-CCD, per-radius, per-seeing sufficient stats."""
    shard_idx, star_path, dr1_box = args
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    if not os.path.exists(comp_path):
        return None

    st_cols = [
        "RA", "DEC", "X", "Y", "CCD_NB",
        "HSM_T_STAR", "HSM_T_PSF",
        "HSM_G1_STAR", "HSM_G2_STAR", "HSM_G1_PSF", "HSM_G2_PSF",
        "HSM_RHO4_STAR", "HSM_RHO4_PSF",
        "HSM_FLAG_STAR", "HSM_FLAG_PSF",
        "MAG", "ACCEPTED",
    ]
    st = pq.read_table(star_path, columns=st_cols)
    if st.num_rows == 0:
        return None

    ra_s = st["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_s = st["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
    x_s = st["X"].to_numpy(zero_copy_only=False).astype(np.float64)
    y_s = st["Y"].to_numpy(zero_copy_only=False).astype(np.float64)
    ccd_s = st["CCD_NB"].to_numpy(zero_copy_only=False).astype(np.int32)
    t_star = st["HSM_T_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    t_psf = st["HSM_T_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    g1_st = st["HSM_G1_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    g2_st = st["HSM_G2_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    g1_ps = st["HSM_G1_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    g2_ps = st["HSM_G2_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    r4_st = st["HSM_RHO4_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    r4_ps = st["HSM_RHO4_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    f_st = st["HSM_FLAG_STAR"].to_numpy(zero_copy_only=False)
    f_ps = st["HSM_FLAG_PSF"].to_numpy(zero_copy_only=False)
    mag_s = st["MAG"].to_numpy(zero_copy_only=False).astype(np.float64)
    acc_s = st["ACCEPTED"].to_numpy(zero_copy_only=False).astype(np.int8)

    ok_st = (
        (acc_s == 1)
        & np.isfinite(ra_s) & np.isfinite(dec_s)
        & (ccd_s >= 0) & (ccd_s < 40)
        & (f_st == 0) & (f_ps == 0)
        & np.isfinite(t_star) & np.isfinite(t_psf) & (t_psf > 0.05) & (t_psf < 0.60)
        & np.isfinite(g1_st) & np.isfinite(g2_st) & np.isfinite(g1_ps) & np.isfinite(g2_ps)
        & np.isfinite(r4_st) & np.isfinite(r4_ps)
        & np.isfinite(mag_s) & (mag_s >= MAG_LO) & (mag_s <= MAG_HI)
    )
    if not np.any(ok_st):
        return None

    ra_s, dec_s = ra_s[ok_st], dec_s[ok_st]
    x_s, y_s, ccd_s = x_s[ok_st], y_s[ok_st], ccd_s[ok_st]
    t_star, t_psf = t_star[ok_st], t_psf[ok_st]
    dt_rel = (t_star - t_psf) / t_psf
    dg1 = g1_st[ok_st] - g1_ps[ok_st]
    dg2 = g2_st[ok_st] - g2_ps[ok_st]
    r4_ps = r4_ps[ok_st]
    drho4 = r4_st[ok_st] - r4_ps
    mag_s = mag_s[ok_st]

    ok_res = (np.abs(dt_rel) < 0.15) & (np.abs(dg1) < 0.10) & (np.abs(dg2) < 0.10) & (np.abs(drho4) < 0.5)
    if not np.any(ok_res):
        return None
    ra_s, dec_s = ra_s[ok_res], dec_s[ok_res]
    x_s, y_s, ccd_s = x_s[ok_res], y_s[ok_res], ccd_s[ok_res]
    t_star, t_psf = t_star[ok_res], t_psf[ok_res]
    dt_rel, dg1, dg2 = dt_rel[ok_res], dg1[ok_res], dg2[ok_res]
    r4_ps, drho4, mag_s = r4_ps[ok_res], drho4[ok_res], mag_s[ok_res]

    comp_cols = [
        "XWIN_WORLD", "YWIN_WORLD",
        "MAG_GAAP_1p0_g", "MAG_GAAP_1p0_r", "MAG_GAAP_1p0_i",
        "FLAG_GAAP_1p0_g", "FLAG_GAAP_1p0_r", "FLAG_GAAP_1p0_i",
        "EXTINCTION_g", "EXTINCTION_r", "EXTINCTION_i",
    ]
    comp = pq.read_table(comp_path, columns=comp_cols)
    ra_c = comp["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_c = comp["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    g10 = _clean_mag(comp["MAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False), comp["FLAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False), comp["EXTINCTION_g"].to_numpy(zero_copy_only=False))
    r10 = _clean_mag(comp["MAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False), comp["FLAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False), comp["EXTINCTION_r"].to_numpy(zero_copy_only=False))
    i10 = _clean_mag(comp["MAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False), comp["FLAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False), comp["EXTINCTION_i"].to_numpy(zero_copy_only=False))
    gr_c = g10 - r10
    ri_c = r10 - i10

    tree = cKDTree(radec_to_unit_xyz(ra_c, dec_c))
    _, ci = tree.query(radec_to_unit_xyz(ra_s, dec_s), k=1, distance_upper_bound=chord_from_arcsec(0.5))
    matched = ci < len(ra_c)
    if not np.any(matched):
        return None

    ci_m = ci[matched]
    gr_m = gr_c[ci_m]
    ri_m = ri_c[ci_m]
    ok_col = np.isfinite(gr_m) & (gr_m > 0.0) & (gr_m < 1.8) & np.isfinite(ri_m) & (ri_m > -0.4) & (ri_m < 2.2)
    if not np.any(ok_col):
        return None

    ra_ok = ra_s[matched][ok_col]
    dec_ok = dec_s[matched][ok_col]
    x_ok = x_s[matched][ok_col]
    y_ok = y_s[matched][ok_col]
    ccd_ok = ccd_s[matched][ok_col]
    t_star_ok = t_star[matched][ok_col]
    t_psf_ok = t_psf[matched][ok_col]
    dt_ok = dt_rel[matched][ok_col]
    dg1_ok = dg1[matched][ok_col]
    dg2_ok = dg2[matched][ok_col]
    r4_ps_ok = r4_ps[matched][ok_col]
    drho4_ok = drho4[matched][ok_col]
    mag_ok = mag_s[matched][ok_col]
    gr_ok = gr_m[ok_col]
    ri_ok = ri_m[ok_col]
    n_unique_shard = int(len(np.unique(ci_m[ok_col])))

    _, _, r_fp, phi_fp = megacam_focal_plane_coords(ccd_ok, x_ok, y_ok)
    dg_t, dg_x = project_radial_tangential_ellipticity(dg1_ok, dg2_ok, phi_fp)
    _, _, reg_ok = megacam_ccd_grid_position(ccd_ok)

    mag_edges = np.linspace(MAG_LO, MAG_HI, N_MAG_BINS + 1)
    mag_bin = np.clip(np.digitize(mag_ok, mag_edges) - 1, 0, N_MAG_BINS - 1)
    rad_bin = np.clip(np.digitize(r_fp, RAD_EDGES) - 1, 0, N_RAD_BINS - 1)
    see_bin = np.clip(np.digitize(t_psf_ok, SEEING_EDGES) - 1, 0, len(SEEING_EDGES) - 2)
    # Region x seeing group: 3 regions (inner=0, outer=1, ears=2) x 4 seeing quartiles = 12 groups
    reg_see_id = reg_ok * 4 + see_bin

    ys = np.vstack([dt_ok, dg1_ok, dg2_ok, dg_t, dg_x, drho4_ok])

    # 1. Per-CCD (40) FWL stats
    ccd_fwl = _accum_fwl_group(ccd_ok, 40, mag_bin, gr_ok, ys)
    # 2. Per-radial-bin (10) FWL stats
    rad_fwl = _accum_fwl_group(rad_bin, N_RAD_BINS, mag_bin, gr_ok, ys)
    # 3. Per-region x seeing quartile (12) FWL stats (to separate atmospheric vs optics/CCD 1/T_PSF per region!)
    rsee_fwl = _accum_fwl_group(reg_see_id, 12, mag_bin, gr_ok, ys)

    # 4. Per-CCD isotropic PSF & residual means (testing outer-chip-row isotropic PSF step!)
    ccd_cnt = np.bincount(ccd_ok, minlength=40).astype(np.float64)
    ccd_means = {
        "cnt": ccd_cnt,
        "t_psf": np.bincount(ccd_ok, weights=t_psf_ok, minlength=40),
        "t_star": np.bincount(ccd_ok, weights=t_star_ok, minlength=40),
        "dt_rel": np.bincount(ccd_ok, weights=dt_ok, minlength=40),
        "dg1": np.bincount(ccd_ok, weights=dg1_ok, minlength=40),
        "dg2": np.bincount(ccd_ok, weights=dg2_ok, minlength=40),
        "dg_t": np.bincount(ccd_ok, weights=dg_t, minlength=40),
        "dg_x": np.bincount(ccd_ok, weights=dg_x, minlength=40),
        "r4_psf": np.bincount(ccd_ok, weights=r4_ps_ok, minlength=40),
        "drho4": np.bincount(ccd_ok, weights=drho4_ok, minlength=40),
        "gr": np.bincount(ccd_ok, weights=gr_ok, minlength=40),
        "ri": np.bincount(ccd_ok, weights=ri_ok, minlength=40),
        "mag": np.bincount(ccd_ok, weights=mag_ok, minlength=40),
        "r_fp": np.bincount(ccd_ok, weights=r_fp, minlength=40),
    }
    # Also seeing-quartile mean T_PSF per region (12)
    rsee_tpsf = np.bincount(reg_see_id, weights=t_psf_ok, minlength=12)
    rsee_cnt = np.bincount(reg_see_id, minlength=12).astype(np.float64)

    # 5. Collect star-exposures inside Euclid DR1 north_h225 box (for DR1 purity cross-check, ZERO Q1!)
    ra_min, ra_max, dec_min, dec_max = dr1_box
    in_dr1 = (ra_ok >= ra_min) & (ra_ok <= ra_max) & (dec_ok >= dec_min) & (dec_ok <= dec_max)
    dr1_sub: dict[str, np.ndarray] | None = None
    if np.any(in_dr1):
        dr1_sub = {
            "ra": ra_ok[in_dr1].astype(np.float32),
            "dec": dec_ok[in_dr1].astype(np.float32),
            "ccd": ccd_ok[in_dr1].astype(np.int16),
            "gr": gr_ok[in_dr1].astype(np.float32),
            "mag": mag_ok[in_dr1].astype(np.float32),
            "t_psf": t_psf_ok[in_dr1].astype(np.float32),
            "dt_rel": dt_ok[in_dr1].astype(np.float32),
            "dg_t": dg_t[in_dr1].astype(np.float32),
            "drho4": drho4_ok[in_dr1].astype(np.float32),
        }

    # Assign spatial jackknife region deterministically by shard mean RA (20 contiguous sky slices)
    jk_id = int(np.clip(np.floor(float(np.mean(ra_ok)) / 360.0 * N_JK), 0, N_JK - 1))

    return {
        "jk_id": jk_id,
        "n_obs": int(len(gr_ok)),
        "n_unique": n_unique_shard,
        "ccd_fwl": ccd_fwl,
        "rad_fwl": rad_fwl,
        "rsee_fwl": rsee_fwl,
        "ccd_means": ccd_means,
        "rsee_tpsf": rsee_tpsf,
        "rsee_cnt": rsee_cnt,
        "dr1_sub": dr1_sub,
    }


def _load_dr1_north_h225() -> dict[str, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1!) point-source flags."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))
    cols = ["m_right_ascension", "m_declination", "m_point_like_prob", "m_spurious_flag"]
    out: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            for c in cols:
                out[c].append(np.asarray(d[c]))
    return {c: np.concatenate(v) for c, v in out.items()}


def _fwl_1d(x: np.ndarray, y: np.ndarray, mag: np.ndarray) -> tuple[float, float]:
    edges = np.linspace(MAG_LO, MAG_HI, N_MAG_BINS + 1)
    idx = np.clip(np.digitize(mag, edges) - 1, 0, N_MAG_BINS - 1)
    cnt = np.bincount(idx, minlength=N_MAG_BINS).astype(np.float64)
    xm = np.where(cnt > 0, np.bincount(idx, weights=x, minlength=N_MAG_BINS) / np.maximum(cnt, 1.0), 0.0)
    ym = np.where(cnt > 0, np.bincount(idx, weights=y, minlength=N_MAG_BINS) / np.maximum(cnt, 1.0), 0.0)
    dx = x - xm[idx]
    dy = y - ym[idx]
    sxx = float(np.sum(dx * dx))
    if sxx <= 1e-12:
        return float("nan"), float("nan")
    b = float(np.sum(dx * dy) / sxx)
    r = dy - b * dx
    se = float(np.sqrt(np.sum((dx * r) ** 2)) / sxx)
    return b, se


def main() -> None:
    t0 = time.time()
    print("[Burst 14 Stage 1] Loading Euclid DR1 north_h225 bounding box (ZERO Q1)...", flush=True)
    dr1 = _load_dr1_north_h225()
    dr1_box = (
        float(np.min(dr1["m_right_ascension"])) - 0.05,
        float(np.max(dr1["m_right_ascension"])) + 0.05,
        float(np.min(dr1["m_declination"])) - 0.05,
        float(np.max(dr1["m_declination"])) + 0.05,
    )
    print(f"[Burst 14 Stage 1] DR1 north_h225 objects={len(dr1['m_right_ascension']):,}, box={dr1_box}", flush=True)

    star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=5/Dir=*/*.parquet"))
    print(f"[Burst 14 Stage 1] Streaming {len(star_files)} Norder=5 star shards across 8 workers...", flush=True)

    # Accumulators indexed by jk_id in 0..N_JK-1
    ccd_cnt_jk = np.zeros((N_JK, 40, N_MAG_BINS), dtype=np.float64)
    ccd_sx_jk = np.zeros((N_JK, 40, N_MAG_BINS), dtype=np.float64)
    ccd_sxx_jk = np.zeros((N_JK, 40, N_MAG_BINS), dtype=np.float64)
    ccd_sy_jk = np.zeros((N_JK, N_TARGETS, 40, N_MAG_BINS), dtype=np.float64)
    ccd_sxy_jk = np.zeros((N_JK, N_TARGETS, 40, N_MAG_BINS), dtype=np.float64)

    rad_cnt_jk = np.zeros((N_JK, N_RAD_BINS, N_MAG_BINS), dtype=np.float64)
    rad_sx_jk = np.zeros((N_JK, N_RAD_BINS, N_MAG_BINS), dtype=np.float64)
    rad_sxx_jk = np.zeros((N_JK, N_RAD_BINS, N_MAG_BINS), dtype=np.float64)
    rad_sy_jk = np.zeros((N_JK, N_TARGETS, N_RAD_BINS, N_MAG_BINS), dtype=np.float64)
    rad_sxy_jk = np.zeros((N_JK, N_TARGETS, N_RAD_BINS, N_MAG_BINS), dtype=np.float64)

    rsee_cnt_jk = np.zeros((N_JK, 12, N_MAG_BINS), dtype=np.float64)
    rsee_sx_jk = np.zeros((N_JK, 12, N_MAG_BINS), dtype=np.float64)
    rsee_sxx_jk = np.zeros((N_JK, 12, N_MAG_BINS), dtype=np.float64)
    rsee_sy_jk = np.zeros((N_JK, N_TARGETS, 12, N_MAG_BINS), dtype=np.float64)
    rsee_sxy_jk = np.zeros((N_JK, N_TARGETS, 12, N_MAG_BINS), dtype=np.float64)

    mean_keys = ["t_psf", "t_star", "dt_rel", "dg1", "dg2", "dg_t", "dg_x", "r4_psf", "drho4", "gr", "ri", "mag", "r_fp"]
    ccd_m_cnt_jk = np.zeros((N_JK, 40), dtype=np.float64)
    ccd_m_sum_jk = {k: np.zeros((N_JK, 40), dtype=np.float64) for k in mean_keys}
    rsee_tpsf_tot = np.zeros(12, dtype=np.float64)
    rsee_n_tot = np.zeros(12, dtype=np.float64)

    dr1_chunks: list[dict[str, np.ndarray]] = []
    n_obs_total = 0
    n_unique_total = 0

    n_workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_process_shard, [(i, p, dr1_box) for i, p in enumerate(star_files)], chunksize=8):
            if res is None:
                continue
            k = res["jk_id"]
            n_obs_total += res["n_obs"]
            n_unique_total += res["n_unique"]

            c, sx, sxx, sy, sxy = res["ccd_fwl"]
            ccd_cnt_jk[k] += c
            ccd_sx_jk[k] += sx
            ccd_sxx_jk[k] += sxx
            ccd_sy_jk[k] += sy
            ccd_sxy_jk[k] += sxy

            c, sx, sxx, sy, sxy = res["rad_fwl"]
            rad_cnt_jk[k] += c
            rad_sx_jk[k] += sx
            rad_sxx_jk[k] += sxx
            rad_sy_jk[k] += sy
            rad_sxy_jk[k] += sxy

            c, sx, sxx, sy, sxy = res["rsee_fwl"]
            rsee_cnt_jk[k] += c
            rsee_sx_jk[k] += sx
            rsee_sxx_jk[k] += sxx
            rsee_sy_jk[k] += sy
            rsee_sxy_jk[k] += sxy

            cm = res["ccd_means"]
            ccd_m_cnt_jk[k] += cm["cnt"]
            for mk in mean_keys:
                ccd_m_sum_jk[mk][k] += cm[mk]

            rsee_tpsf_tot += res["rsee_tpsf"]
            rsee_n_tot += res["rsee_cnt"]
            if res["dr1_sub"] is not None:
                dr1_chunks.append(res["dr1_sub"])

    print(
        f"[Burst 14 Stage 1] Streamed {n_obs_total:,} clean star-exposures "
        f"({n_unique_total:,} shard-unique stars) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # 1. Compute 40-CCD FWL chromatic slopes & jackknife SEs
    ccd_slopes, ccd_se = _jackknife_fwl(ccd_cnt_jk, ccd_sx_jk, ccd_sxx_jk, ccd_sy_jk, ccd_sxy_jk)
    rad_slopes, rad_se = _jackknife_fwl(rad_cnt_jk, rad_sx_jk, rad_sxx_jk, rad_sy_jk, rad_sxy_jk)
    rsee_slopes, rsee_se = _jackknife_fwl(rsee_cnt_jk, rsee_sx_jk, rsee_sxx_jk, rsee_sy_jk, rsee_sxy_jk)

    # 2. Compute 40-CCD isotropic PSF & residual means & jackknife SEs
    ccd_means_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mk in mean_keys:
        ccd_means_out[mk] = _jackknife_means(ccd_m_cnt_jk, ccd_m_sum_jk[mk])
    ccd_n_tot = np.sum(ccd_m_cnt_jk, axis=0)

    # Aggregate into 5 row-groups (row0, row1, row2, row3, ears) and 3 region groups (inner, outer, ears)
    ccd_ids = np.arange(40, dtype=np.int32)
    rows, cols, regs = megacam_ccd_grid_position(ccd_ids)

    def _agg_fwl(mask_ccd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = np.sum(ccd_cnt_jk[:, mask_ccd, :], axis=1, keepdims=True)
        sx = np.sum(ccd_sx_jk[:, mask_ccd, :], axis=1, keepdims=True)
        sxx = np.sum(ccd_sxx_jk[:, mask_ccd, :], axis=1, keepdims=True)
        sy = np.sum(ccd_sy_jk[:, :, mask_ccd, :], axis=2, keepdims=True)
        sxy = np.sum(ccd_sxy_jk[:, :, mask_ccd, :], axis=2, keepdims=True)
        sl, se = _jackknife_fwl(c, sx, sxx, sy, sxy)
        return sl[:, 0], se[:, 0]

    def _agg_means(mask_ccd: np.ndarray) -> dict[str, list[float]]:
        c = np.sum(ccd_m_cnt_jk[:, mask_ccd], axis=1, keepdims=True)
        out_m: dict[str, list[float]] = {"n_obs": [float(np.sum(c))]}
        for mk in mean_keys:
            s = np.sum(ccd_m_sum_jk[mk][:, mask_ccd], axis=1, keepdims=True)
            m, e = _jackknife_means(c, s)
            out_m[mk] = [float(m[0]), float(e[0])]
        return out_m

    region_masks = {
        "all_40": np.ones(40, dtype=bool),
        "inner_rows_1_2": regs == 0,
        "outer_rows_0_3": regs == 1,
        "ears_36_39": regs == 2,
        "row0_bottom": (ccd_ids < 36) & (rows == 0),
        "row1_inner_lo": (ccd_ids < 36) & (rows == 1),
        "row2_inner_hi": (ccd_ids < 36) & (rows == 2),
        "row3_top": (ccd_ids < 36) & (rows == 3),
    }
    region_summary: dict[str, Any] = {}
    for rname, rmask in region_masks.items():
        sl, se = _agg_fwl(rmask)
        region_summary[rname] = {
            "n_ccds": int(np.sum(rmask)),
            "fwl_slopes": {TARGET_NAMES[t]: {"slope": float(sl[t]), "se": float(se[t])} for t in range(N_TARGETS)},
            "means": _agg_means(rmask),
        }

    # 3. Formal 3-model comparison on 40-CCD chromatic size slope d(dT/T)/d(g-r) & radial g_t
    r_fp_ccd = ccd_means_out["r_fp"][0]
    model_dt = fit_focal_plane_chromatic_models(ccd_ids, r_fp_ccd, ccd_slopes[0], ccd_se[0])
    model_dgt = fit_focal_plane_chromatic_models(ccd_ids, r_fp_ccd, ccd_slopes[3], ccd_se[3])
    model_tpsf = fit_focal_plane_chromatic_models(ccd_ids, r_fp_ccd, ccd_means_out["t_psf"][0], ccd_means_out["t_psf"][1])
    model_dt_mean = fit_focal_plane_chromatic_models(ccd_ids, r_fp_ccd, ccd_means_out["dt_rel"][0], ccd_means_out["dt_rel"][1])

    # DCR-subtracted radial/tangential chromatic ellipticity across 40 CCDs (removes global N-S DCR projection)
    _, _, _, phi_c = megacam_focal_plane_coords(ccd_ids, np.full(40, 1024.0), np.full(40, 2306.0))
    g1_bar = float(np.average(ccd_slopes[1], weights=1.0 / np.maximum(ccd_se[1] ** 2, 1e-18)))
    g2_bar = float(np.average(ccd_slopes[2], weights=1.0 / np.maximum(ccd_se[2] ** 2, 1e-18)))
    gt_dcr, gx_dcr = project_radial_tangential_ellipticity(ccd_slopes[1] - g1_bar, ccd_slopes[2] - g2_bar, phi_c)
    gt_dcr_se = np.hypot(ccd_se[1], ccd_se[2]) * 0.70710678
    dcr_sub_tangential = {
        "global_dcr_dg1_slope": g1_bar,
        "global_dcr_dg2_slope": g2_bar,
        "model_comparison": asdict(fit_focal_plane_chromatic_models(ccd_ids, r_fp_ccd, gt_dcr, gt_dcr_se)),
        "mean_gt_inner": float(np.mean(gt_dcr[regs == 0])),
        "mean_gt_outer": float(np.mean(gt_dcr[regs == 1])),
        "mean_gt_ears": float(np.mean(gt_dcr[regs == 2])),
        "mean_gx_inner": float(np.mean(gx_dcr[regs == 0])),
        "mean_gx_outer": float(np.mean(gx_dcr[regs == 1])),
        "mean_gx_ears": float(np.mean(gx_dcr[regs == 2])),
    }

    # 4. Seeing 1/T_PSF decomposition per region (inner vs outer vs ears) -> separates atmospheric vs optics/CCD!
    reg_names_3 = ["inner_rows_1_2", "outer_rows_0_3", "ears_36_39"]
    seeing_by_region: dict[str, Any] = {}
    for ri, rname in enumerate(reg_names_3):
        sl_q = []
        se_q = []
        tpsf_q = []
        n_q = []
        for qi in range(4):
            gid = ri * 4 + qi
            sl_q.append(float(rsee_slopes[0, gid]))
            se_q.append(float(rsee_se[0, gid]))
            tpsf_q.append(float(rsee_tpsf_tot[gid] / max(rsee_n_tot[gid], 1.0)))
            n_q.append(int(rsee_n_tot[gid]))
        # Weighted linear fit: slope = a_atm + b_opt / T_PSF
        inv_t = 1.0 / np.array(tpsf_q, dtype=np.float64)
        yv = np.array(sl_q, dtype=np.float64)
        wv = 1.0 / np.maximum(np.array(se_q, dtype=np.float64) ** 2, 1e-18)
        X = np.column_stack([np.ones(4), inv_t])
        cov = np.linalg.inv(X.T @ (X * wv[:, None]))
        beta = cov @ ((X * wv[:, None]).T @ yv)
        bse = np.sqrt(np.maximum(np.diag(cov), 0.0))
        t_med = float(np.mean(tpsf_q))
        opt_frac = float((beta[1] / t_med) / (beta[0] + beta[1] / t_med))
        seeing_by_region[rname] = {
            "t_psf_quartiles": tpsf_q,
            "slope_quartiles": sl_q,
            "se_quartiles": se_q,
            "n_obs_quartiles": n_q,
            "fit_a_atm": float(beta[0]),
            "fit_a_atm_se": float(bse[0]),
            "fit_b_opt_per_tpsf": float(beta[1]),
            "fit_b_opt_se": float(bse[1]),
            "optics_fixed_quadrature_fraction_at_mean_seeing": opt_frac,
        }

    # 5. Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1) cross-check by region
    dr1_xcheck: dict[str, Any] = {}
    if dr1_chunks:
        dsub = {k: np.concatenate([c[k] for c in dr1_chunks]) for k in dr1_chunks[0]}
        tree_dr1 = cKDTree(radec_to_unit_xyz(dr1["m_right_ascension"], dr1["m_declination"]))
        _, di = tree_dr1.query(
            radec_to_unit_xyz(dsub["ra"].astype(np.float64), dsub["dec"].astype(np.float64)),
            k=1,
            distance_upper_bound=chord_from_arcsec(1.0),
        )
        m_dr1 = di < len(dr1["m_right_ascension"])
        di_m = di[m_dr1]
        is_pure = (dr1["m_point_like_prob"][di_m] > 0.90) & (dr1["m_spurious_flag"][di_m] == 0)
        ccd_d = dsub["ccd"][m_dr1][is_pure]
        gr_d = dsub["gr"][m_dr1][is_pure].astype(np.float64)
        mag_d = dsub["mag"][m_dr1][is_pure].astype(np.float64)
        dt_d = dsub["dt_rel"][m_dr1][is_pure].astype(np.float64)
        tpsf_d = dsub["t_psf"][m_dr1][is_pure].astype(np.float64)
        dgt_d = dsub["dg_t"][m_dr1][is_pure].astype(np.float64)
        _, _, reg_d = megacam_ccd_grid_position(ccd_d)

        dr1_xcheck["n_matched_obs"] = int(np.sum(m_dr1))
        dr1_xcheck["n_pure_obs"] = int(np.sum(is_pure))
        dr1_xcheck["purity_plp_gt_0p90"] = float(np.mean(is_pure))
        dr1_xcheck["regions"] = {}
        for ri, rname in enumerate(reg_names_3):
            sel = reg_d == ri
            sl_dt, se_dt = _fwl_1d(gr_d[sel], dt_d[sel], mag_d[sel])
            sl_gt, se_gt = _fwl_1d(gr_d[sel], dgt_d[sel], mag_d[sel])
            dr1_xcheck["regions"][rname] = {
                "n_obs": int(np.sum(sel)),
                "fwl_dt_slope": float(sl_dt),
                "fwl_dt_se": float(se_dt),
                "fwl_dgt_slope": float(sl_gt),
                "fwl_dgt_se": float(se_gt),
                "mean_t_psf": float(np.mean(tpsf_d[sel])),
                "mean_dt_rel": float(np.mean(dt_d[sel])),
            }

    # Build per-CCD table
    per_ccd: list[dict[str, Any]] = []
    for c in range(40):
        entry = {
            "ccd_nb": int(c),
            "row": int(rows[c]),
            "col": int(cols[c]),
            "region": reg_names_3[int(regs[c])],
            "n_obs": int(ccd_n_tot[c]),
            "r_fp_mean_deg": float(r_fp_ccd[c]),
            "fwl_slopes": {TARGET_NAMES[t]: {"slope": float(ccd_slopes[t, c]), "se": float(ccd_se[t, c])} for t in range(N_TARGETS)},
            "means": {mk: [float(ccd_means_out[mk][0][c]), float(ccd_means_out[mk][1][c])] for mk in mean_keys},
        }
        per_ccd.append(entry)

    # Build radial profile table
    rad_profile: list[dict[str, Any]] = []
    for bi in range(N_RAD_BINS):
        rad_profile.append({
            "r_lo_deg": float(RAD_EDGES[bi]),
            "r_hi_deg": float(RAD_EDGES[bi + 1]),
            "r_mid_deg": float(0.5 * (RAD_EDGES[bi] + RAD_EDGES[bi + 1])),
            "n_obs": int(np.sum(rad_cnt_jk[:, bi, :])),
            "fwl_slopes": {TARGET_NAMES[t]: {"slope": float(rad_slopes[t, bi]), "se": float(rad_se[t, bi])} for t in range(N_TARGETS)},
        })

    out = {
        "meta": {
            "burst": "delta_burst14_stage1_40ccd_chromatic_optics",
            "n_shards": len(star_files),
            "n_clean_star_exposures": int(n_obs_total),
            "n_shard_unique_stars": int(n_unique_total),
            "n_jk_regions": N_JK,
            "euclid_dr1_only": True,
            "blinding_wall": "STAR_CATALOGS_AND_DR1_PURITY_ONLY_ZERO_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "model_comparison_dt_slope": asdict(model_dt),
        "model_comparison_dgt_slope": asdict(model_dgt),
        "model_comparison_mean_t_psf": asdict(model_tpsf),
        "model_comparison_mean_dt_rel": asdict(model_dt_mean),
        "dcr_subtracted_tangential_chromaticity": dcr_sub_tangential,
        "region_summary": region_summary,
        "seeing_1_over_tpsf_by_region": seeing_by_region,
        "radial_profile": rad_profile,
        "per_ccd": per_ccd,
        "euclid_dr1_north_h225_xcheck": dr1_xcheck,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(
        f"[Burst 14 Stage 1] DONE in {time.time()-t0:.1f}s | "
        f"Uniform d(dT/T)/d(g-r) = {1e3*model_dt.uniform_slope:+.3f} +/- {1e3*model_dt.uniform_slope_se:.3f} x1e-3/mag "
        f"(chi2/dof={model_dt.uniform_chi2:.1f}/{model_dt.uniform_dof}, sigma_chip={1e3*model_dt.intrinsic_chip_scatter:.3f}e-3) | "
        f"Outer-Inner = {1e3*model_dt.row_outer_minus_inner:+.3f} +/- {1e3*model_dt.row_outer_minus_inner_se:.3f}e-3 | "
        f"Ear-Inner = {1e3*model_dt.row_ear_minus_inner:+.3f} +/- {1e3*model_dt.row_ear_minus_inner_se:.3f}e-3 | "
        f"Preferred={model_dt.preferred_model}",
        flush=True,
    )
    print(
        f"[Burst 14 Stage 1] Mean T_PSF: Inner={region_summary['inner_rows_1_2']['means']['t_psf'][0]:.5f}, "
        f"Outer={region_summary['outer_rows_0_3']['means']['t_psf'][0]:.5f}, "
        f"Ears={region_summary['ears_36_39']['means']['t_psf'][0]:.5f} | "
        f"Mean dT/T: Inner={1e3*region_summary['inner_rows_1_2']['means']['dt_rel'][0]:+.3f}e-3, "
        f"Outer={1e3*region_summary['outer_rows_0_3']['means']['dt_rel'][0]:+.3f}e-3, "
        f"Ears={1e3*region_summary['ears_36_39']['means']['dt_rel'][0]:+.3f}e-3",
        flush=True,
    )


if __name__ == "__main__":
    main()
