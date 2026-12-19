#!/usr/bin/env python3
"""Curiosity Delta Burst 19 (Stage 1): MegaCam 40-CCD Color-Controlled BFE Anisotropy,
9-Year (2017-2025) CTI Readout Forensics, and Euclid DR1 Faint-Star PSF Size Anomaly.

Processes ALL 1,846 Norder=5 UNIONS v2.0.0 PSFEx star shards (16,872 exposures, 9M+ clean
star-exposures) joined with:
  - 9-year exposure MJD metadata (burst3b_megacam_exposure_psf_state.parquet, 2017-2025),
  - single-object star photometry & non-shear detection properties (comprehensive),
  - Euclid DR1 Wide North MER/VIS pure point sources (north_h225, 183.9 deg^2, ZERO Q1!).

STRICT HARD BLINDING WALL:
- Strictly stars + PSF models + non-shear detection properties ONLY.
- NEVER loads galaxy shear (e1, e2, g1, g2, R11, R22), NEVER computes galaxy shear spectra.
- Strictly Euclid DR1-only (ZERO Euclid Q1).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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

from narcissus.images.psf.bfe_cti_faint import (
    MEGACAM_NY,
    StreamingFWLAccumulator,
    megacam_ccd_layout,
    megacam_y_to_amp,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
EXP_META_PATH = "/project/6001537/cmurray/holiday_watershed/delta/burst3b_megacam_exposure_psf_state.parquet"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst19_megacam_bfe_cti_faint.json")

# 2D color control grid: 10 (g-r) x 6 (r-i) = 60 cells
N_GR_BINS = 10
N_RI_BINS = 6
N_COLOR_CELLS = N_GR_BINS * N_RI_BINS
GR_LO, GR_HI = -0.2, 1.8
RI_LO, RI_HI = -0.2, 1.6

N_JK = 20
# 4 targets: 0: dt_rel = (T_star - T_psf)/T_psf, 1: dg1, 2: dg2, 3: drho4
TARGET_NAMES = ["dt_rel", "dg1", "dg2", "drho4"]
N_TARGETS = 4

# Seeing quartiles (arcsec^2, matching Burst 12 / 14)
SEEING_EDGES = np.array([0.05, 0.145, 0.178, 0.218, 0.60], dtype=np.float64)
# Annual epoch bins: 2017..2025 (9 bins)
YEARS = np.arange(2017, 2026, dtype=np.int32)
N_YEARS = len(YEARS)

# Fine MAG and SNR bins for faint-star anomaly dissection
MAG_EDGES = np.linspace(18.0, 22.0, 21)  # 20 bins of 0.2 mag
SNR_EDGES = np.array(
    [25.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0, 110.0, 130.0, 160.0, 200.0, 260.0, 340.0, 450.0, 700.0],
    dtype=np.float64,
)
# Flux/MAG strata for CTI: 4 bins
CTI_MAG_EDGES = np.array([18.0, 19.5, 20.5, 21.3, 22.01], dtype=np.float64)
# Euclid DR1 comprehensive MAG_GAAP_r bins (16.5..22.5)
DR1_MAG_EDGES = np.array(
    [16.5, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0, 21.25, 21.5, 21.75, 22.0, 22.5],
    dtype=np.float64,
)

# Histogram edges for dt_rel distribution shape (skewness / upper truncation check) per SNR bin
DT_HIST_EDGES = np.linspace(-0.20, 0.20, 81)

# Globals initialized in worker processes via fork
_EXP_YEAR_MAP: dict[int, int] = {}
_DR1_TREE: cKDTree | None = None
_DR1_RA: np.ndarray | None = None
_DR1_DEC: np.ndarray | None = None
_DR1_IS_PURE_ISO: np.ndarray | None = None
_DR1_VIS_MAG: np.ndarray | None = None


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _chord_from_arcsec(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray | None = None) -> np.ndarray:
    m = mag.astype(np.float64)
    f_raw = np.asarray(flag, dtype=np.float64)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & np.isfinite(f_raw) & (f_raw == 0.0)
    if ext is not None:
        e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
        return np.where(ok, m - e, np.nan)
    return np.where(ok, m, np.nan)


def _color_cell(gr: np.ndarray, ri: np.ndarray) -> np.ndarray:
    gi = np.clip(np.floor((gr - GR_LO) / (GR_HI - GR_LO) * N_GR_BINS).astype(np.int64), 0, N_GR_BINS - 1)
    ii = np.clip(np.floor((ri - RI_LO) / (RI_HI - RI_LO) * N_RI_BINS).astype(np.int64), 0, N_RI_BINS - 1)
    return gi * N_RI_BINS + ii


def _load_exp_year_map() -> dict[int, int]:
    t = pq.read_table(EXP_META_PATH, columns=["expnum", "mjd"])
    expnum = t["expnum"].to_numpy().astype(np.int64)
    mjd = t["mjd"].to_numpy().astype(np.float64)
    # Exact calendar year approximation: MJD 57754 = 2017-01-01
    year = np.floor(2017.0 + (mjd - 57754.0) / 365.25).astype(np.int32)
    year = np.clip(year, 2017, 2025)
    return dict(zip(expnum.tolist(), year.tolist()))


def _load_euclid_dr1_stars() -> tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1) point sources."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/*.fits"))
    ras, decs, pure_flags, vis_mags = [], [], [], []
    for fpath in files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            plp = np.asarray(d["m_point_like_prob"], dtype=np.float64)
            ext_flag = np.asarray(d["m_extended_flag"], dtype=np.int32)
            spur_flag = np.asarray(d["m_spurious_flag"], dtype=np.int32)
            det_flag = np.asarray(d["m_det_quality_flag"], dtype=np.int32)
            f_vis = np.asarray(d["pz_flux_vis_unif"], dtype=np.float64)

            ok = np.isfinite(ra) & np.isfinite(dec)
            # Note: m_extended_flag is sentinel -32768 in Euclid DR1 north_h225;
            # point-source purity is carried by m_point_like_prob > 0.90 + spurious/det flags.
            is_pure = ok & (plp > 0.90) & (spur_flag == 0) & (det_flag == 0)
            # Keep all DR1 sources for isolation check, mark pure stars
            ras.append(ra[ok])
            decs.append(dec[ok])
            pure_flags.append(is_pure[ok])
            with np.errstate(divide="ignore", invalid="ignore"):
                vm = np.where(f_vis[ok] > 0, 23.9 - 2.5 * np.log10(f_vis[ok]), np.nan)
            vis_mags.append(vm)

    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    pure_all = np.concatenate(pure_flags)
    vm_all = np.concatenate(vis_mags)

    xyz_all = _radec_to_xyz(ra_all, dec_all)
    tree_all = cKDTree(xyz_all)

    # Check isolation (> 2.0 arcsec to nearest neighbor in full DR1 catalog) for pure stars
    pure_idx = np.flatnonzero(pure_all)
    d2, _ = tree_all.query(xyz_all[pure_idx], k=2)
    iso = d2[:, 1] > _chord_from_arcsec(2.0)

    ra_p = ra_all[pure_idx]
    dec_p = dec_all[pure_idx]
    vm_p = vm_all[pure_idx]
    tree_pure = cKDTree(xyz_all[pure_idx])
    return tree_pure, ra_p, dec_p, iso, vm_p


def _process_shard(args: tuple[int, str]) -> dict[str, Any] | None:
    shard_idx, star_path = args
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    if not os.path.exists(comp_path):
        return None

    jk_id = shard_idx % N_JK

    # Strictly non-shear columns from comprehensive (ZERO e1, e2, g1, g2, shear, R11, R22!)
    comp_cols = [
        "XWIN_WORLD",
        "YWIN_WORLD",
        "MAG_GAAP_g",
        "FLAG_GAAP_g",
        "EXTINCTION_g",
        "MAG_GAAP_r",
        "FLAG_GAAP_r",
        "EXTINCTION_r",
        "MAG_GAAP_i",
        "FLAG_GAAP_i",
        "EXTINCTION_i",
        "MAG_AUTO",
        "FWHM_IMAGE",
        "FLUX_RADIUS",
        "SNR_WIN",
        "FLUX_APER",
        "FLUX_AUTO",
        "FLAGS",
        "MASK",
    ]
    ct = pq.read_table(comp_path, columns=comp_cols)
    if len(ct) == 0:
        return None
    cra = ct["XWIN_WORLD"].to_numpy().astype(np.float64)
    cdec = ct["YWIN_WORLD"].to_numpy().astype(np.float64)
    cg = _clean_mag(ct["MAG_GAAP_g"].to_numpy(), ct["FLAG_GAAP_g"].to_numpy(), ct["EXTINCTION_g"].to_numpy())
    cr = _clean_mag(ct["MAG_GAAP_r"].to_numpy(), ct["FLAG_GAAP_r"].to_numpy(), ct["EXTINCTION_r"].to_numpy())
    ci = _clean_mag(ct["MAG_GAAP_i"].to_numpy(), ct["FLAG_GAAP_i"].to_numpy(), ct["EXTINCTION_i"].to_numpy())
    c_fwhm = ct["FWHM_IMAGE"].to_numpy().astype(np.float64)
    c_frad = ct["FLUX_RADIUS"].to_numpy().astype(np.float64)
    c_snr = ct["SNR_WIN"].to_numpy().astype(np.float64)
    c_mauto = ct["MAG_AUTO"].to_numpy().astype(np.float64)
    c_faper = ct["FLUX_APER"].to_numpy().astype(np.float64)
    c_fauto = ct["FLUX_AUTO"].to_numpy().astype(np.float64)
    c_flags = np.nan_to_num(ct["FLAGS"].to_numpy().astype(np.float64), nan=-1.0).astype(np.int32)
    c_mask = np.nan_to_num(ct["MASK"].to_numpy().astype(np.float64), nan=-1.0).astype(np.int32)

    ok_c = np.isfinite(cra) & np.isfinite(cdec)
    if not np.any(ok_c):
        return None

    # Build KDTree on comprehensive for star matching
    c_xyz = _radec_to_xyz(cra, cdec)
    c_tree = cKDTree(c_xyz)

    # Read star shard
    star_cols = [
        "RA",
        "DEC",
        "X",
        "Y",
        "CCD_NB",
        "EXPOSURE",
        "MAG",
        "SNR",
        "ACCEPTED",
        "HSM_T_STAR",
        "HSM_T_PSF",
        "HSM_G1_STAR",
        "HSM_G1_PSF",
        "HSM_G2_STAR",
        "HSM_G2_PSF",
        "HSM_RHO4_STAR",
        "HSM_RHO4_PSF",
        "HSM_FLAG_STAR",
        "HSM_FLAG_PSF",
    ]
    st = pq.read_table(star_path, columns=star_cols)
    if len(st) == 0:
        return None

    sra = st["RA"].to_numpy().astype(np.float64)
    sdec = st["DEC"].to_numpy().astype(np.float64)
    sx_pix = st["X"].to_numpy().astype(np.float64)
    sy_pix = st["Y"].to_numpy().astype(np.float64)
    sccd = st["CCD_NB"].to_numpy().astype(np.int32)
    sexp = st["EXPOSURE"].to_numpy().astype(np.int64)
    smag = st["MAG"].to_numpy().astype(np.float64)
    ssnr = st["SNR"].to_numpy().astype(np.float64)
    t_star = st["HSM_T_STAR"].to_numpy().astype(np.float64)
    t_psf = st["HSM_T_PSF"].to_numpy().astype(np.float64)
    g1_star = st["HSM_G1_STAR"].to_numpy().astype(np.float64)
    g1_psf = st["HSM_G1_PSF"].to_numpy().astype(np.float64)
    g2_star = st["HSM_G2_STAR"].to_numpy().astype(np.float64)
    g2_psf = st["HSM_G2_PSF"].to_numpy().astype(np.float64)
    r4_star = st["HSM_RHO4_STAR"].to_numpy().astype(np.float64)
    r4_psf = st["HSM_RHO4_PSF"].to_numpy().astype(np.float64)
    f_star = st["HSM_FLAG_STAR"].to_numpy().astype(np.int32)
    f_psf = st["HSM_FLAG_PSF"].to_numpy().astype(np.int32)

    # Basic star quality cuts
    ok_s = (
        np.isfinite(sra)
        & np.isfinite(sdec)
        & np.isfinite(t_star)
        & np.isfinite(t_psf)
        & (t_psf > 0.05)
        & (t_psf < 0.60)
        & (t_star > 0.03)
        & (f_star == 0)
        & (f_psf == 0)
        & (sccd >= 0)
        & (sccd < 40)
        & np.isfinite(smag)
        & np.isfinite(ssnr)
        & (ssnr > 20.0)
        & np.isfinite(sy_pix)
        & (sy_pix >= 0.0)
        & (sy_pix <= MEGACAM_NY)
    )
    if not np.any(ok_s):
        return None

    sra = sra[ok_s]
    sdec = sdec[ok_s]
    sy_pix = sy_pix[ok_s]
    sccd = sccd[ok_s]
    sexp = sexp[ok_s]
    smag = smag[ok_s]
    ssnr = ssnr[ok_s]
    t_star = t_star[ok_s]
    t_psf = t_psf[ok_s]
    dt_rel = (t_star - t_psf) / t_psf
    dg1 = g1_star[ok_s] - g1_psf[ok_s]
    dg2 = g2_star[ok_s] - g2_psf[ok_s]
    drho4 = r4_star[ok_s] - r4_psf[ok_s]

    # Outlier clip (matches Burst 12/14: |dt_rel| < 0.25, |dg1|, |dg2| < 0.15)
    ok_res = (
        np.isfinite(dt_rel)
        & np.isfinite(dg1)
        & np.isfinite(dg2)
        & np.isfinite(drho4)
        & (np.abs(dt_rel) < 0.25)
        & (np.abs(dg1) < 0.15)
        & (np.abs(dg2) < 0.15)
    )
    if not np.any(ok_res):
        return None

    sra = sra[ok_res]
    sdec = sdec[ok_res]
    sy_pix = sy_pix[ok_res]
    sccd = sccd[ok_res]
    sexp = sexp[ok_res]
    smag = smag[ok_res]
    ssnr = ssnr[ok_res]
    t_psf = t_psf[ok_res]
    dt_rel = dt_rel[ok_res]
    dg1 = dg1[ok_res]
    dg2 = dg2[ok_res]
    drho4 = drho4[ok_res]

    # Match stars to comprehensive within 0.5 arcsec to get (g-r, r-i) colors
    s_xyz = _radec_to_xyz(sra, sdec)
    dist_c, idx_c = c_tree.query(s_xyz, distance_upper_bound=_chord_from_arcsec(0.5))
    matched_c = np.isfinite(dist_c) & (idx_c < len(cra))

    s_gr = np.full(len(sra), np.nan, dtype=np.float64)
    s_ri = np.full(len(sra), np.nan, dtype=np.float64)
    mc_idx = idx_c[matched_c]
    s_gr[matched_c] = cg[mc_idx] - cr[mc_idx]
    s_ri[matched_c] = cr[mc_idx] - ci[mc_idx]

    has_col = (
        np.isfinite(s_gr)
        & np.isfinite(s_ri)
        & (s_gr >= GR_LO)
        & (s_gr <= GR_HI)
        & (s_ri >= RI_LO)
        & (s_ri <= RI_HI)
    )

    # Check Euclid DR1 match for stars (within 0.5 arcsec)
    is_dr1_star = np.zeros(len(sra), dtype=bool)
    if _DR1_TREE is not None:
        d_dr1, i_dr1 = _DR1_TREE.query(s_xyz, distance_upper_bound=_chord_from_arcsec(0.5))
        m_dr1 = np.isfinite(d_dr1) & (i_dr1 < len(_DR1_IS_PURE_ISO))
        if np.any(m_dr1):
            is_dr1_star[m_dr1] = _DR1_IS_PURE_ISO[i_dr1[m_dr1]]

    # Map exposure to year index 0..8
    s_year = np.array([_EXP_YEAR_MAP.get(int(e), -1) for e in sexp], dtype=np.int32)
    s_yidx = s_year - 2017

    # Accumulators
    bfe_40ccd = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    bfe_40ccd_flux = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    bfe_seeing = StreamingFWLAccumulator(4, N_COLOR_CELLS, N_TARGETS, N_JK)
    bfe_dr1 = StreamingFWLAccumulator(1, N_COLOR_CELLS, N_TARGETS, N_JK)

    cti_40ccd_yamp = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_40ccd_yraw = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_year_yamp = StreamingFWLAccumulator(N_YEARS, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_mag_yamp = StreamingFWLAccumulator(4, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_dr1_yamp = StreamingFWLAccumulator(1, N_COLOR_CELLS, N_TARGETS, N_JK)

    # ---- BFE fits: bright-to-moderate r in [18.0, 21.0] with color control ----
    m_bfe = has_col & (smag >= 18.0) & (smag <= 21.0)
    if np.any(m_bfe):
        jk_arr = np.full(np.sum(m_bfe), jk_id, dtype=np.int64)
        c_cell = _color_cell(s_gr[m_bfe], s_ri[m_bfe])
        ys_b = np.vstack([dt_rel[m_bfe], dg1[m_bfe], dg2[m_bfe], drho4[m_bfe]])
        mag_b = smag[m_bfe]
        flux19_b = 10.0 ** (-0.4 * (mag_b - 19.0))
        ccd_b = sccd[m_bfe]
        bfe_40ccd.add(jk_arr, ccd_b, c_cell, mag_b, ys_b)
        bfe_40ccd_flux.add(jk_arr, ccd_b, c_cell, flux19_b, ys_b)

        sq = np.clip(np.digitize(t_psf[m_bfe], SEEING_EDGES) - 1, 0, 3)
        bfe_seeing.add(jk_arr, sq, c_cell, mag_b, ys_b)

        m_dr1_b = is_dr1_star[m_bfe]
        if np.any(m_dr1_b):
            bfe_dr1.add(
                jk_arr[m_dr1_b],
                np.zeros(np.sum(m_dr1_b), dtype=np.int64),
                c_cell[m_dr1_b],
                mag_b[m_dr1_b],
                ys_b[:, m_dr1_b],
            )

    # ---- CTI fits: all r in [18.0, 22.0] with color control ----
    m_cti = has_col & (smag >= 18.0) & (smag <= 22.0)
    if np.any(m_cti):
        jk_arr = np.full(np.sum(m_cti), jk_id, dtype=np.int64)
        c_cell = _color_cell(s_gr[m_cti], s_ri[m_cti])
        ys_c = np.vstack([dt_rel[m_cti], dg1[m_cti], dg2[m_cti], drho4[m_cti]])
        ccd_c = sccd[m_cti]
        y_amp = megacam_y_to_amp(ccd_c, sy_pix[m_cti])
        y_raw = sy_pix[m_cti] / MEGACAM_NY

        cti_40ccd_yamp.add(jk_arr, ccd_c, c_cell, y_amp, ys_c)
        cti_40ccd_yraw.add(jk_arr, ccd_c, c_cell, y_raw, ys_c)

        m_yr = (s_yidx[m_cti] >= 0) & (s_yidx[m_cti] < N_YEARS)
        if np.any(m_yr):
            cti_year_yamp.add(
                jk_arr[m_yr], s_yidx[m_cti][m_yr], c_cell[m_yr], y_amp[m_yr], ys_c[:, m_yr]
            )

        m_bin = np.clip(np.digitize(smag[m_cti], CTI_MAG_EDGES) - 1, 0, 3)
        cti_mag_yamp.add(jk_arr, m_bin, c_cell, y_amp, ys_c)

        m_dr1_c = is_dr1_star[m_cti]
        if np.any(m_dr1_c):
            cti_dr1_yamp.add(
                jk_arr[m_dr1_c],
                np.zeros(np.sum(m_dr1_c), dtype=np.int64),
                c_cell[m_dr1_c],
                y_amp[m_dr1_c],
                ys_c[:, m_dr1_c],
            )

    # ---- Faint-star anomaly profiles in MAG (20 bins) and SNR (14 bins) ----
    # Raw & color-cell-stratified (so we can compute exact color-controlled profiles!)
    n_mb = len(MAG_EDGES) - 1
    n_sb = len(SNR_EDGES) - 1

    # Shape (n_mb, N_COLOR_CELLS) for color-controlled MAG profile
    mag_col_cnt = np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64)
    mag_col_dt = np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64)
    mag_col_dg1 = np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64)
    mag_col_dr4 = np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64)
    mag_col_snr = np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64)
    mag_col_gr = np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64)

    # Raw MAG profile (including stars without color, to reproduce v2.0.0 directly!)
    mag_raw_cnt = np.zeros(n_mb, dtype=np.float64)
    mag_raw_dt = np.zeros(n_mb, dtype=np.float64)
    mag_raw_dt2 = np.zeros(n_mb, dtype=np.float64)
    mag_raw_dr4 = np.zeros(n_mb, dtype=np.float64)
    mag_raw_snr = np.zeros(n_mb, dtype=np.float64)

    m_in = (smag >= MAG_EDGES[0]) & (smag < MAG_EDGES[-1])
    if np.any(m_in):
        mb = np.clip(np.digitize(smag[m_in], MAG_EDGES) - 1, 0, n_mb - 1)
        mag_raw_cnt += np.bincount(mb, minlength=n_mb)
        mag_raw_dt += np.bincount(mb, weights=dt_rel[m_in], minlength=n_mb)
        mag_raw_dt2 += np.bincount(mb, weights=dt_rel[m_in] ** 2, minlength=n_mb)
        mag_raw_dr4 += np.bincount(mb, weights=drho4[m_in], minlength=n_mb)
        mag_raw_snr += np.bincount(mb, weights=ssnr[m_in], minlength=n_mb)

    m_inc = m_in & has_col
    if np.any(m_inc):
        mb = np.clip(np.digitize(smag[m_inc], MAG_EDGES) - 1, 0, n_mb - 1)
        cc = _color_cell(s_gr[m_inc], s_ri[m_inc])
        idx_mc = mb * N_COLOR_CELLS + cc
        nc = n_mb * N_COLOR_CELLS
        mag_col_cnt += np.bincount(idx_mc, minlength=nc).reshape(n_mb, N_COLOR_CELLS)
        mag_col_dt += np.bincount(idx_mc, weights=dt_rel[m_inc], minlength=nc).reshape(n_mb, N_COLOR_CELLS)
        mag_col_dg1 += np.bincount(idx_mc, weights=dg1[m_inc], minlength=nc).reshape(n_mb, N_COLOR_CELLS)
        mag_col_dr4 += np.bincount(idx_mc, weights=drho4[m_inc], minlength=nc).reshape(n_mb, N_COLOR_CELLS)
        mag_col_snr += np.bincount(idx_mc, weights=ssnr[m_inc], minlength=nc).reshape(n_mb, N_COLOR_CELLS)
        mag_col_gr += np.bincount(idx_mc, weights=s_gr[m_inc], minlength=nc).reshape(n_mb, N_COLOR_CELLS)

    # SNR profile (color-controlled + dt_rel histogram for skewness/truncation)
    snr_col_cnt = np.zeros((n_sb, N_COLOR_CELLS), dtype=np.float64)
    snr_col_dt = np.zeros((n_sb, N_COLOR_CELLS), dtype=np.float64)
    snr_col_dr4 = np.zeros((n_sb, N_COLOR_CELLS), dtype=np.float64)
    snr_col_mag = np.zeros((n_sb, N_COLOR_CELLS), dtype=np.float64)
    snr_col_snr = np.zeros((n_sb, N_COLOR_CELLS), dtype=np.float64)
    snr_dt_hist = np.zeros((n_sb, len(DT_HIST_EDGES) - 1), dtype=np.int64)

    s_in = has_col & (ssnr >= SNR_EDGES[0]) & (ssnr < SNR_EDGES[-1])
    if np.any(s_in):
        sb = np.clip(np.digitize(ssnr[s_in], SNR_EDGES) - 1, 0, n_sb - 1)
        cc = _color_cell(s_gr[s_in], s_ri[s_in])
        idx_sc = sb * N_COLOR_CELLS + cc
        nc = n_sb * N_COLOR_CELLS
        snr_col_cnt += np.bincount(idx_sc, minlength=nc).reshape(n_sb, N_COLOR_CELLS)
        snr_col_dt += np.bincount(idx_sc, weights=dt_rel[s_in], minlength=nc).reshape(n_sb, N_COLOR_CELLS)
        snr_col_dr4 += np.bincount(idx_sc, weights=drho4[s_in], minlength=nc).reshape(n_sb, N_COLOR_CELLS)
        snr_col_mag += np.bincount(idx_sc, weights=smag[s_in], minlength=nc).reshape(n_sb, N_COLOR_CELLS)
        snr_col_snr += np.bincount(idx_sc, weights=ssnr[s_in], minlength=nc).reshape(n_sb, N_COLOR_CELLS)

        # Histogram of dt_rel per SNR bin (restricted to fixed color 0.4 < g-r < 1.0 to remove color spread)
        m_fixc = (s_gr[s_in] >= 0.4) & (s_gr[s_in] <= 1.0)
        if np.any(m_fixc):
            sb_f = sb[m_fixc]
            dt_f = dt_rel[s_in][m_fixc]
            hb = np.clip(np.digitize(dt_f, DT_HIST_EDGES) - 1, 0, len(DT_HIST_EDGES) - 2)
            idx_h = sb_f * (len(DT_HIST_EDGES) - 1) + hb
            snr_dt_hist += np.bincount(idx_h, minlength=n_sb * (len(DT_HIST_EDGES) - 1)).reshape(
                n_sb, len(DT_HIST_EDGES) - 1
            )

    # ---- Part 2B: Euclid DR1 MER/VIS pure stars in comprehensive vs catalogs/stars ----
    # ZERO MegaCam FWHM/size cut! Breaks MegaCam star-selection Eddington bias!
    n_db = len(DR1_MAG_EDGES) - 1
    dr1_all_cnt = np.zeros(n_db, dtype=np.float64)
    dr1_all_fwhm2_rel = np.zeros(n_db, dtype=np.float64)
    dr1_all_frad2_rel = np.zeros(n_db, dtype=np.float64)
    dr1_all_faper_ratio = np.zeros(n_db, dtype=np.float64)
    dr1_all_snr = np.zeros(n_db, dtype=np.float64)
    dr1_all_gr = np.zeros(n_db, dtype=np.float64)

    dr1_acc_cnt = np.zeros(n_db, dtype=np.float64)
    dr1_acc_fwhm2_rel = np.zeros(n_db, dtype=np.float64)
    dr1_acc_frad2_rel = np.zeros(n_db, dtype=np.float64)
    dr1_acc_faper_ratio = np.zeros(n_db, dtype=np.float64)
    dr1_acc_snr = np.zeros(n_db, dtype=np.float64)
    dr1_acc_gr = np.zeros(n_db, dtype=np.float64)

    # Also DR1 pure stars matched into catalogs/stars (exact HSM_T_STAR vs HSM_T_PSF!)
    dr1_hsm_cnt = np.zeros(n_db, dtype=np.float64)
    dr1_hsm_dt = np.zeros(n_db, dtype=np.float64)
    dr1_hsm_dr4 = np.zeros(n_db, dtype=np.float64)
    dr1_hsm_snr = np.zeros(n_db, dtype=np.float64)

    if _DR1_TREE is not None:
        # Match comprehensive sources to Euclid DR1 isolated pure stars within 0.5 arcsec
        d_cd, i_cd = _DR1_TREE.query(c_xyz, distance_upper_bound=_chord_from_arcsec(0.5))
        m_cd = np.isfinite(d_cd) & (i_cd < len(_DR1_IS_PURE_ISO))
        if np.any(m_cd):
            idx_comp_dr1 = np.flatnonzero(m_cd)
            pure_iso_mask = _DR1_IS_PURE_ISO[i_cd[idx_comp_dr1]]
            idx_comp_dr1 = idx_comp_dr1[pure_iso_mask]
            if idx_comp_dr1.size >= 10:
                # Filter only clean photometry & unmasked detection (ZERO FWHM or size cut!)
                rm = cr[idx_comp_dr1]
                gm = cg[idx_comp_dr1]
                im_ = ci[idx_comp_dr1]
                fw = c_fwhm[idx_comp_dr1]
                fr = c_frad[idx_comp_dr1]
                sn = c_snr[idx_comp_dr1]
                fa = c_faper[idx_comp_dr1]
                ft = c_fauto[idx_comp_dr1]
                fl = c_flags[idx_comp_dr1]
                mk = c_mask[idx_comp_dr1]

                ok_d = (
                    np.isfinite(rm)
                    & np.isfinite(fw)
                    & (fw > 1.0)
                    & (fw < 15.0)
                    & np.isfinite(fr)
                    & (fr > 0.5)
                    & (fr < 10.0)
                    & (fl == 0)
                    & ((mk & 64) == 0)
                    & (rm >= DR1_MAG_EDGES[0])
                    & (rm < DR1_MAG_EDGES[-1])
                )
                idx_comp_dr1 = idx_comp_dr1[ok_d]
                if idx_comp_dr1.size >= 10:
                    rm = cr[idx_comp_dr1]
                    gm = cg[idx_comp_dr1]
                    fw2 = c_fwhm[idx_comp_dr1] ** 2
                    fr2 = c_frad[idx_comp_dr1] ** 2
                    sn = c_snr[idx_comp_dr1]
                    ap_rat = np.where(
                        np.isfinite(c_faper[idx_comp_dr1]) & (c_fauto[idx_comp_dr1] > 0),
                        c_faper[idx_comp_dr1] / np.maximum(c_fauto[idx_comp_dr1], 1e-12),
                        np.nan,
                    )

                    # Local shard seeing reference from bright Euclid DR1 pure stars (18.5 <= r <= 19.5)
                    ref_m = (rm >= 18.5) & (rm <= 19.5)
                    if np.sum(ref_m) >= 5:
                        fw2_ref = float(np.median(fw2[ref_m]))
                        fr2_ref = float(np.median(fr2[ref_m]))
                        fw2_rel = (fw2 - fw2_ref) / fw2_ref
                        fr2_rel = (fr2 - fr2_ref) / fr2_ref

                        # Clip extreme unphysical detection outliers (> 50% size jump) symmetrically
                        sym_ok = (np.abs(fw2_rel) < 0.50) & (np.abs(fr2_rel) < 0.50)
                        idx_comp_dr1 = idx_comp_dr1[sym_ok]
                        rm = rm[sym_ok]
                        gm = gm[sym_ok]
                        fw2_rel = fw2_rel[sym_ok]
                        fr2_rel = fr2_rel[sym_ok]
                        sn = sn[sym_ok]
                        ap_rat = ap_rat[sym_ok]

                        # Which of these Euclid DR1 pure stars were accepted into catalogs/stars?
                        s_tree = cKDTree(s_xyz)
                        d_cs, _ = s_tree.query(c_xyz[idx_comp_dr1], distance_upper_bound=_chord_from_arcsec(0.5))
                        in_stars = np.isfinite(d_cs)

                        db = np.clip(np.digitize(rm, DR1_MAG_EDGES) - 1, 0, n_db - 1)
                        gr_d = np.where(np.isfinite(gm - rm), gm - rm, 0.0)
                        ap_clean = np.where(np.isfinite(ap_rat) & (ap_rat > 0.2) & (ap_rat < 2.0), ap_rat, 1.0)

                        dr1_all_cnt += np.bincount(db, minlength=n_db)
                        dr1_all_fwhm2_rel += np.bincount(db, weights=fw2_rel, minlength=n_db)
                        dr1_all_frad2_rel += np.bincount(db, weights=fr2_rel, minlength=n_db)
                        dr1_all_faper_ratio += np.bincount(db, weights=ap_clean, minlength=n_db)
                        dr1_all_snr += np.bincount(db, weights=sn, minlength=n_db)
                        dr1_all_gr += np.bincount(db, weights=gr_d, minlength=n_db)

                        if np.any(in_stars):
                            db_a = db[in_stars]
                            dr1_acc_cnt += np.bincount(db_a, minlength=n_db)
                            dr1_acc_fwhm2_rel += np.bincount(db_a, weights=fw2_rel[in_stars], minlength=n_db)
                            dr1_acc_frad2_rel += np.bincount(db_a, weights=fr2_rel[in_stars], minlength=n_db)
                            dr1_acc_faper_ratio += np.bincount(db_a, weights=ap_clean[in_stars], minlength=n_db)
                            dr1_acc_snr += np.bincount(db_a, weights=sn[in_stars], minlength=n_db)
                            dr1_acc_gr += np.bincount(db_a, weights=gr_d[in_stars], minlength=n_db)

        # Also bin Euclid DR1 matched stars in catalogs/stars directly by MAG
        m_ds = is_dr1_star & (smag >= DR1_MAG_EDGES[0]) & (smag < DR1_MAG_EDGES[-1])
        if np.any(m_ds):
            db_s = np.clip(np.digitize(smag[m_ds], DR1_MAG_EDGES) - 1, 0, n_db - 1)
            dr1_hsm_cnt += np.bincount(db_s, minlength=n_db)
            dr1_hsm_dt += np.bincount(db_s, weights=dt_rel[m_ds], minlength=n_db)
            dr1_hsm_dr4 += np.bincount(db_s, weights=drho4[m_ds], minlength=n_db)
            dr1_hsm_snr += np.bincount(db_s, weights=ssnr[m_ds], minlength=n_db)

    return {
        "n_stars_clean": int(len(sra)),
        "n_stars_color": int(np.sum(has_col)),
        "n_stars_dr1": int(np.sum(is_dr1_star)),
        "bfe_40ccd": bfe_40ccd,
        "bfe_40ccd_flux": bfe_40ccd_flux,
        "bfe_seeing": bfe_seeing,
        "bfe_dr1": bfe_dr1,
        "cti_40ccd_yamp": cti_40ccd_yamp,
        "cti_40ccd_yraw": cti_40ccd_yraw,
        "cti_year_yamp": cti_year_yamp,
        "cti_mag_yamp": cti_mag_yamp,
        "cti_dr1_yamp": cti_dr1_yamp,
        "mag_raw": (mag_raw_cnt, mag_raw_dt, mag_raw_dt2, mag_raw_dr4, mag_raw_snr),
        "mag_col": (mag_col_cnt, mag_col_dt, mag_col_dg1, mag_col_dr4, mag_col_snr, mag_col_gr),
        "snr_col": (snr_col_cnt, snr_col_dt, snr_col_dr4, snr_col_mag, snr_col_snr),
        "snr_dt_hist": snr_dt_hist,
        "dr1_comp": (
            dr1_all_cnt,
            dr1_all_fwhm2_rel,
            dr1_all_frad2_rel,
            dr1_all_faper_ratio,
            dr1_all_snr,
            dr1_all_gr,
            dr1_acc_cnt,
            dr1_acc_fwhm2_rel,
            dr1_acc_frad2_rel,
            dr1_acc_faper_ratio,
            dr1_acc_snr,
            dr1_acc_gr,
            dr1_hsm_cnt,
            dr1_hsm_dt,
            dr1_hsm_dr4,
            dr1_hsm_snr,
        ),
    }


def _pack_fwl(acc: StreamingFWLAccumulator, labels: list[Any]) -> list[dict[str, Any]]:
    slopes, ses, n_obs = acc.solve()
    rows = []
    for i, lbl in enumerate(labels):
        entry: dict[str, Any] = {"group": lbl, "n_obs": int(n_obs[i])}
        for t_idx, tname in enumerate(TARGET_NAMES):
            s = float(slopes[t_idx, i])
            se = float(ses[t_idx, i])
            entry[tname] = {
                "slope": s,
                "se": se,
                "snr": float(s / se) if (np.isfinite(s) and np.isfinite(se) and se > 0) else float("nan"),
            }
        rows.append(entry)
    return rows


def _global_fwl(acc: StreamingFWLAccumulator) -> dict[str, Any]:
    """Collapse all groups into a single global color-controlled FWL slope with JK SE."""
    g = StreamingFWLAccumulator(1, acc.n_ctrl, acc.n_targets, acc.n_jk)
    g.cnt[:, 0, :] = np.sum(acc.cnt, axis=1)
    g.sx[:, 0, :] = np.sum(acc.sx, axis=1)
    g.sxx[:, 0, :] = np.sum(acc.sxx, axis=1)
    g.sy[:, :, 0, :] = np.sum(acc.sy, axis=2)
    g.sxy[:, :, 0, :] = np.sum(acc.sxy, axis=2)
    return _pack_fwl(g, ["all"])[0]


def main() -> None:
    global _EXP_YEAR_MAP, _DR1_TREE, _DR1_RA, _DR1_DEC, _DR1_IS_PURE_ISO, _DR1_VIS_MAG
    t0 = time.time()
    print("[Burst 19 Stage 1] Loading 16,872 exposure MJD map and Euclid DR1 MER/VIS pure stars...", flush=True)
    _EXP_YEAR_MAP = _load_exp_year_map()
    _DR1_TREE, _DR1_RA, _DR1_DEC, _DR1_IS_PURE_ISO, _DR1_VIS_MAG = _load_euclid_dr1_stars()
    print(
        f"  Loaded {len(_EXP_YEAR_MAP)} exposures (2017-2025) and "
        f"{int(np.sum(_DR1_IS_PURE_ISO)):,} isolated Euclid DR1 pure stars ({len(_DR1_RA):,} total pure) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    shards = sorted(glob.glob(f"{V2_BASE}/stars/**/*.parquet", recursive=True))
    print(f"  Streaming {len(shards)} UNIONS v2.0.0 star shards with 8 workers...", flush=True)

    # Master accumulators
    bfe_40ccd = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    bfe_40ccd_flux = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    bfe_seeing = StreamingFWLAccumulator(4, N_COLOR_CELLS, N_TARGETS, N_JK)
    bfe_dr1 = StreamingFWLAccumulator(1, N_COLOR_CELLS, N_TARGETS, N_JK)

    cti_40ccd_yamp = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_40ccd_yraw = StreamingFWLAccumulator(40, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_year_yamp = StreamingFWLAccumulator(N_YEARS, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_mag_yamp = StreamingFWLAccumulator(4, N_COLOR_CELLS, N_TARGETS, N_JK)
    cti_dr1_yamp = StreamingFWLAccumulator(1, N_COLOR_CELLS, N_TARGETS, N_JK)

    n_mb = len(MAG_EDGES) - 1
    n_sb = len(SNR_EDGES) - 1
    n_db = len(DR1_MAG_EDGES) - 1

    mag_raw = [np.zeros(n_mb, dtype=np.float64) for _ in range(5)]
    mag_col = [np.zeros((n_mb, N_COLOR_CELLS), dtype=np.float64) for _ in range(6)]
    snr_col = [np.zeros((n_sb, N_COLOR_CELLS), dtype=np.float64) for _ in range(5)]
    snr_dt_hist = np.zeros((n_sb, len(DT_HIST_EDGES) - 1), dtype=np.int64)
    dr1_comp = [np.zeros(n_db, dtype=np.float64) for _ in range(16)]

    tot_clean = 0
    tot_color = 0
    tot_dr1 = 0
    n_done = 0

    n_workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_process_shard, enumerate(shards), chunksize=8):
            n_done += 1
            if res is None:
                continue
            tot_clean += res["n_stars_clean"]
            tot_color += res["n_stars_color"]
            tot_dr1 += res["n_stars_dr1"]
            bfe_40ccd.merge(res["bfe_40ccd"])
            bfe_40ccd_flux.merge(res["bfe_40ccd_flux"])
            bfe_seeing.merge(res["bfe_seeing"])
            bfe_dr1.merge(res["bfe_dr1"])
            cti_40ccd_yamp.merge(res["cti_40ccd_yamp"])
            cti_40ccd_yraw.merge(res["cti_40ccd_yraw"])
            cti_year_yamp.merge(res["cti_year_yamp"])
            cti_mag_yamp.merge(res["cti_mag_yamp"])
            cti_dr1_yamp.merge(res["cti_dr1_yamp"])
            for k in range(5):
                mag_raw[k] += res["mag_raw"][k]
            for k in range(6):
                mag_col[k] += res["mag_col"][k]
            for k in range(5):
                snr_col[k] += res["snr_col"][k]
            snr_dt_hist += res["snr_dt_hist"]
            for k in range(16):
                dr1_comp[k] += res["dr1_comp"][k]
            if n_done % 300 == 0 or n_done == len(shards):
                print(
                    f"  Processed {n_done}/{len(shards)} shards ({tot_clean:,} clean stars, "
                    f"{tot_color:,} with color, {tot_dr1:,} DR1-pure) in {time.time() - t0:.1f}s",
                    flush=True,
                )

    # ---- Summarize BFE & CTI ----
    bfe_global = _global_fwl(bfe_40ccd)
    bfe_global_flux = _global_fwl(bfe_40ccd_flux)
    bfe_40_rows = _pack_fwl(bfe_40ccd, list(range(40)))
    bfe_40_flux_rows = _pack_fwl(bfe_40ccd_flux, list(range(40)))
    bfe_seeing_rows = _pack_fwl(bfe_seeing, ["Q1_sharp", "Q2", "Q3", "Q4_broad"])
    bfe_dr1_row = _pack_fwl(bfe_dr1, ["euclid_dr1_pure"])[0]

    cti_global_yamp = _global_fwl(cti_40ccd_yamp)
    cti_global_yraw = _global_fwl(cti_40ccd_yraw)
    cti_40_yamp_rows = _pack_fwl(cti_40ccd_yamp, list(range(40)))
    cti_40_yraw_rows = _pack_fwl(cti_40ccd_yraw, list(range(40)))
    cti_year_rows = _pack_fwl(cti_year_yamp, [int(y) for y in YEARS])
    cti_mag_rows = _pack_fwl(cti_mag_yamp, ["18.0-19.5", "19.5-20.5", "20.5-21.3", "21.3-22.0"])
    cti_dr1_row = _pack_fwl(cti_dr1_yamp, ["euclid_dr1_pure"])[0]

    # North vs South half CTI sign check (raw y vs amplifier y_amp)
    rows_ccd, cols_ccd, regs_ccd, amp_sign = megacam_ccd_layout(np.arange(40))
    cti_yraw_dg1 = np.array([r["dg1"]["slope"] for r in cti_40_yraw_rows])
    cti_yraw_se = np.array([r["dg1"]["se"] for r in cti_40_yraw_rows])
    north_m = amp_sign > 0
    south_m = amp_sign < 0
    w_n = 1.0 / np.maximum(cti_yraw_se[north_m] ** 2, 1e-12)
    w_s = 1.0 / np.maximum(cti_yraw_se[south_m] ** 2, 1e-12)
    cti_north_yraw = float(np.sum(w_n * cti_yraw_dg1[north_m]) / np.sum(w_n))
    cti_north_se = float(np.sqrt(1.0 / np.sum(w_n)))
    cti_south_yraw = float(np.sum(w_s * cti_yraw_dg1[south_m]) / np.sum(w_s))
    cti_south_se = float(np.sqrt(1.0 / np.sum(w_s)))

    # Fit 9-year CTI drift d/dyr [d(dg1)/dy_amp] and d/dyr [d(dt_rel)/dy_amp]
    yr_vals = np.array([r["group"] for r in cti_year_rows], dtype=np.float64)
    yr_dg1 = np.array([r["dg1"]["slope"] for r in cti_year_rows], dtype=np.float64)
    yr_dg1_se = np.array([r["dg1"]["se"] for r in cti_year_rows], dtype=np.float64)
    yr_dt = np.array([r["dt_rel"]["slope"] for r in cti_year_rows], dtype=np.float64)
    yr_dt_se = np.array([r["dt_rel"]["se"] for r in cti_year_rows], dtype=np.float64)

    def _wls_trend(x: np.ndarray, y: np.ndarray, se: np.ndarray) -> dict[str, float]:
        ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
        w = 1.0 / se[ok] ** 2
        xm = np.sum(w * x[ok]) / np.sum(w)
        ym = np.sum(w * y[ok]) / np.sum(w)
        sxx = np.sum(w * (x[ok] - xm) ** 2)
        sxy = np.sum(w * (x[ok] - xm) * (y[ok] - ym))
        slope = float(sxy / sxx)
        slope_se = float(np.sqrt(1.0 / sxx))
        return {"slope_per_yr": slope, "se_per_yr": slope_se, "snr": float(slope / slope_se)}

    cti_9yr_trend = {
        "dg1_yamp_drift": _wls_trend(yr_vals, yr_dg1, yr_dg1_se),
        "dt_rel_yamp_drift": _wls_trend(yr_vals, yr_dt, yr_dt_se),
    }

    # ---- Build Color-Controlled MAG and SNR Faint-End Profiles ----
    # Fixed color distribution weights = total star counts across all MAG bins in each color cell
    col_weights = np.sum(mag_col[0], axis=0)
    col_weights = col_weights / np.maximum(np.sum(col_weights), 1.0)

    mag_profile = []
    for i in range(n_mb):
        n_r = float(mag_raw[0][i])
        dt_r = float(mag_raw[1][i] / n_r) if n_r > 0 else float("nan")
        dt_std = float(np.sqrt(max(mag_raw[2][i] / max(n_r, 1.0) - dt_r**2, 0.0))) if n_r > 1 else float("nan")
        dr4_r = float(mag_raw[3][i] / n_r) if n_r > 0 else float("nan")
        snr_r = float(mag_raw[4][i] / n_r) if n_r > 0 else float("nan")

        # Color-standardized mean: average cell means using fixed global color weights
        c_cnt = mag_col[0][i]
        ok_c = c_cnt >= 5.0
        w_eff = np.where(ok_c, col_weights, 0.0)
        w_sum = float(np.sum(w_eff))
        if w_sum > 0:
            w_eff = w_eff / w_sum
            dt_cc = float(np.sum(w_eff[ok_c] * (mag_col[1][i, ok_c] / c_cnt[ok_c])))
            dg1_cc = float(np.sum(w_eff[ok_c] * (mag_col[2][i, ok_c] / c_cnt[ok_c])))
            dr4_cc = float(np.sum(w_eff[ok_c] * (mag_col[3][i, ok_c] / c_cnt[ok_c])))
            snr_cc = float(np.sum(w_eff[ok_c] * (mag_col[4][i, ok_c] / c_cnt[ok_c])))
            gr_mean = float(np.sum(mag_col[5][i]) / np.maximum(np.sum(c_cnt), 1.0))
        else:
            dt_cc = dg1_cc = dr4_cc = snr_cc = gr_mean = float("nan")

        mag_profile.append(
            {
                "mag_lo": float(MAG_EDGES[i]),
                "mag_hi": float(MAG_EDGES[i + 1]),
                "mag_mid": float(0.5 * (MAG_EDGES[i] + MAG_EDGES[i + 1])),
                "n_raw": int(n_r),
                "n_color": int(np.sum(c_cnt)),
                "snr_mean": snr_r,
                "gr_mean": gr_mean,
                "model_minus_star_raw": -dt_r,
                "model_minus_star_color_ctrl": -dt_cc,
                "dt_rel_std": dt_std,
                "dg1_color_ctrl": dg1_cc,
                "drho4_raw": dr4_r,
                "drho4_color_ctrl": dr4_cc,
            }
        )

    # SNR profile + skewness & upper-tail truncation quantiles from histogram
    hist_mids = 0.5 * (DT_HIST_EDGES[:-1] + DT_HIST_EDGES[1:])
    snr_profile = []
    for i in range(n_sb):
        c_cnt = snr_col[0][i]
        ok_c = c_cnt >= 5.0
        w_eff = np.where(ok_c, col_weights, 0.0)
        w_sum = float(np.sum(w_eff))
        if w_sum > 0:
            w_eff = w_eff / w_sum
            dt_cc = float(np.sum(w_eff[ok_c] * (snr_col[1][i, ok_c] / c_cnt[ok_c])))
            dr4_cc = float(np.sum(w_eff[ok_c] * (snr_col[2][i, ok_c] / c_cnt[ok_c])))
            mag_m = float(np.sum(snr_col[3][i]) / np.maximum(np.sum(c_cnt), 1.0))
            snr_m = float(np.sum(snr_col[4][i]) / np.maximum(np.sum(c_cnt), 1.0))
        else:
            dt_cc = dr4_cc = mag_m = snr_m = float("nan")

        h = snr_dt_hist[i].astype(np.float64)
        h_tot = float(np.sum(h))
        if h_tot > 20:
            cdf = np.cumsum(h) / h_tot
            p10 = float(np.interp(0.10, cdf, hist_mids))
            p50 = float(np.interp(0.50, cdf, hist_mids))
            p90 = float(np.interp(0.90, cdf, hist_mids))
            mu = float(np.sum(h * hist_mids) / h_tot)
            var = float(np.sum(h * (hist_mids - mu) ** 2) / h_tot)
            std = float(np.sqrt(max(var, 1e-12)))
            skew = float(np.sum(h * ((hist_mids - mu) / std) ** 3) / h_tot)
            # Asymmetry ratio: upper vs lower tail width
            asym = float((p90 - p50) / max(p50 - p10, 1e-6))
        else:
            p10 = p50 = p90 = mu = std = skew = asym = float("nan")

        snr_profile.append(
            {
                "snr_lo": float(SNR_EDGES[i]),
                "snr_hi": float(SNR_EDGES[i + 1]),
                "snr_mean": snr_m,
                "mag_mean": mag_m,
                "n_color": int(np.sum(c_cnt)),
                "model_minus_star_color_ctrl": -dt_cc,
                "drho4_color_ctrl": dr4_cc,
                "hist_mean_dt": mu,
                "hist_median_dt": p50,
                "hist_p10_dt": p10,
                "hist_p90_dt": p90,
                "hist_std_dt": std,
                "hist_skew_dt": skew,
                "hist_upper_lower_tail_ratio": asym,
            }
        )

    # ---- Euclid DR1 pure stars (comprehensive ALL vs ACCEPTED into catalogs/stars) ----
    dr1_faint_profile = []
    for i in range(n_db):
        na = float(dr1_comp[0][i])
        ns = float(dr1_comp[6][i])
        nh = float(dr1_comp[12][i])
        fw_all = float(dr1_comp[1][i] / na) if na > 0 else float("nan")
        fr_all = float(dr1_comp[2][i] / na) if na > 0 else float("nan")
        ap_all = float(dr1_comp[3][i] / na) if na > 0 else float("nan")
        sn_all = float(dr1_comp[4][i] / na) if na > 0 else float("nan")
        gr_all = float(dr1_comp[5][i] / na) if na > 0 else float("nan")

        fw_acc = float(dr1_comp[7][i] / ns) if ns > 0 else float("nan")
        fr_acc = float(dr1_comp[8][i] / ns) if ns > 0 else float("nan")
        ap_acc = float(dr1_comp[9][i] / ns) if ns > 0 else float("nan")
        sn_acc = float(dr1_comp[10][i] / ns) if ns > 0 else float("nan")
        gr_acc = float(dr1_comp[11][i] / ns) if ns > 0 else float("nan")

        hsm_dt = float(dr1_comp[13][i] / nh) if nh > 0 else float("nan")
        hsm_r4 = float(dr1_comp[14][i] / nh) if nh > 0 else float("nan")
        hsm_sn = float(dr1_comp[15][i] / nh) if nh > 0 else float("nan")

        # Selection bias: positive means ACCEPTED stars are smaller than ALL Euclid DR1 pure stars!
        sel_bias_fwhm2 = float(fw_all - fw_acc) if (np.isfinite(fw_all) and np.isfinite(fw_acc)) else float("nan")
        sel_bias_frad2 = float(fr_all - fr_acc) if (np.isfinite(fr_all) and np.isfinite(fr_acc)) else float("nan")

        dr1_faint_profile.append(
            {
                "mag_lo": float(DR1_MAG_EDGES[i]),
                "mag_hi": float(DR1_MAG_EDGES[i + 1]),
                "mag_mid": float(0.5 * (DR1_MAG_EDGES[i] + DR1_MAG_EDGES[i + 1])),
                "n_all_dr1": int(na),
                "n_acc_stars": int(ns),
                "selection_completeness": float(ns / na) if na > 0 else float("nan"),
                "snr_all": sn_all,
                "gr_all": gr_all,
                "gr_acc": gr_acc,
                "fwhm2_rel_all": fw_all,
                "fwhm2_rel_acc": fw_acc,
                "eddington_bias_fwhm2": sel_bias_fwhm2,
                "frad2_rel_all": fr_all,
                "frad2_rel_acc": fr_acc,
                "eddington_bias_frad2": sel_bias_frad2,
                "faper_over_fauto_all": ap_all,
                "faper_over_fauto_acc": ap_acc,
                "n_hsm_dr1": int(nh),
                "hsm_model_minus_star_dr1": -hsm_dt if np.isfinite(hsm_dt) else float("nan"),
                "hsm_drho4_dr1": hsm_r4,
                "hsm_snr_dr1": hsm_sn,
            }
        )

    out = {
        "meta": {
            "n_shards": len(shards),
            "n_exposures_meta": len(_EXP_YEAR_MAP),
            "n_stars_clean": tot_clean,
            "n_stars_with_color": tot_color,
            "n_stars_dr1_pure": tot_dr1,
            "elapsed_s": float(time.time() - t0),
            "euclid_dr1_only": True,
            "zero_galaxy_shear": True,
        },
        "bfe": {
            "global_mag_18_21": bfe_global,
            "global_flux19_18_21": bfe_global_flux,
            "per_ccd_mag_18_21": bfe_40_rows,
            "per_ccd_flux19_18_21": bfe_40_flux_rows,
            "seeing_quartiles": bfe_seeing_rows,
            "euclid_dr1_xcheck": bfe_dr1_row,
        },
        "cti": {
            "global_yamp": cti_global_yamp,
            "global_yraw": cti_global_yraw,
            "north_vs_south_yraw_dg1": {
                "north_slope": cti_north_yraw,
                "north_se": cti_north_se,
                "south_slope": cti_south_yraw,
                "south_se": cti_south_se,
                "half_diff": cti_north_yraw - cti_south_yraw,
                "half_diff_se": float(np.hypot(cti_north_se, cti_south_se)),
            },
            "per_ccd_yamp": cti_40_yamp_rows,
            "per_ccd_yraw": cti_40_yraw_rows,
            "by_year_2017_2025": cti_year_rows,
            "nine_year_drift": cti_9yr_trend,
            "by_mag": cti_mag_rows,
            "euclid_dr1_xcheck": cti_dr1_row,
        },
        "faint_star_anomaly": {
            "mag_profile_20bin": mag_profile,
            "snr_profile_14bin": snr_profile,
            "euclid_dr1_selection_profile": dr1_faint_profile,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 19 Stage 1] Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)
    print(
        f"  Global BFE (r=18-21, 2D color-ctrl): "
        f"d(dT/T)/dmag = {bfe_global['dt_rel']['slope']*1e3:+.3f} +/- {bfe_global['dt_rel']['se']*1e3:.3f} x10^-3/mag, "
        f"dg1/dmag = {bfe_global['dg1']['slope']*1e4:+.3f} +/- {bfe_global['dg1']['se']*1e4:.3f} x10^-4/mag, "
        f"dg2/dmag = {bfe_global['dg2']['slope']*1e4:+.3f} +/- {bfe_global['dg2']['se']*1e4:.3f} x10^-4/mag",
        flush=True,
    )
    print(
        f"  Global CTI (y_amp, 2D color-ctrl): "
        f"dg1/dy_amp = {cti_global_yamp['dg1']['slope']*1e4:+.3f} +/- {cti_global_yamp['dg1']['se']*1e4:.3f} x10^-4/CCD, "
        f"dg2/dy_amp = {cti_global_yamp['dg2']['slope']*1e4:+.3f} +/- {cti_global_yamp['dg2']['se']*1e4:.3f} x10^-4/CCD, "
        f"9yr drift = {cti_9yr_trend['dg1_yamp_drift']['slope_per_yr']*1e4:+.3f} +/- {cti_9yr_trend['dg1_yamp_drift']['se_per_yr']*1e4:.3f} x10^-4/yr",
        flush=True,
    )


if __name__ == "__main__":
    main()
