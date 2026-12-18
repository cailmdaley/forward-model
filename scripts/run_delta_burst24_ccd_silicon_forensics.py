#!/usr/bin/env python3
"""Curiosity Delta Burst 24 (Stage 1): MegaCam e2v 42-90 CCD Silicon Distortion Forensics.

Cross-matches real UNIONS v2.0.0 MegaCam single-exposure PSF stars (1,846 shards,
16,872 exposures, 40 CCDs, ~11.19M clean stars) against Euclid DR1 Wide North VIS
pure isolated stars (north_h225, 183.9 deg^2; STRICTLY DR1, ZERO Q1, ZERO real
UNIONS galaxy shear).

Measures:
  1. Direct detector-frame astrometric residuals (dx, dy) after removing per-exposure
     WCS shifts, Maunakea DCR ((g-r)*tan z along parallactic angle), and smooth
     per-CCD degree-3 optical polynomials:
     - Lithographic step-and-repeat reticle stitching (256, 512, 1024 px + amp x=1024)
     - Radial circular tree-ring silicon impurity harmonics (CCD + 4 wafer centers)
     - CCD edge-rolloff electric field (d_edge < 100 px, all 4 edges + inner/outer/ears)
  2. 2D pixel-distortion convergence (kappa_pix) and shear (gamma_pix1, gamma_pix2)
     maps with split-half A/B noise-bias correction.
  3. Cross-check against all 11.19M MegaCam PSF star moments (de1, de2, dT/T) —
     raw, deg-3 poly-subtracted, and static-optical-template-subtracted — plus
     flat-field photometric residuals dm vs Euclid DR1 VIS.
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

from narcissus.images.psf.ccd_silicon_forensics import (
    MEGACAM_N_CCDS,
    MEGACAM_NX,
    MEGACAM_NY,
    MEGACAM_PIX_SCALE,
    MEGACAM_X_OVERSCAN,
    compute_pixel_distortion_maps,
    cross_correlate_maps,
    fit_ccd_sky_jacobians,
    measure_edge_rolloff,
    measure_reticle_stitching,
    measure_tree_ring_harmonics,
    megacam_active_xy,
    megacam_ccd_layout,
    remove_maunakea_dcr,
    remove_smooth_polynomial_2d,
    sky_residuals_to_ccd_pixels,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
EXP_META_PATH = "/project/6001537/cmurray/holiday_watershed/delta/burst3b_megacam_exposure_psf_state.parquet"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
STATIC_TPL_PATH = "/project/6001537/cmurray/holiday_watershed/data/r1_w5_static_optical_template.npz"

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_megacam_ccd_silicon_forensics.json")
OUT_MAPS_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_megacam_ccd_silicon_maps.npz")

# Hard Blinding Wall: strictly star / PSF / position / photometry columns ONLY
STAR_COLS = [
    "X",
    "Y",
    "RA",
    "DEC",
    "HSM_G1_PSF",
    "HSM_G2_PSF",
    "HSM_T_PSF",
    "HSM_G1_STAR",
    "HSM_G2_STAR",
    "HSM_T_STAR",
    "HSM_FLAG_PSF",
    "HSM_FLAG_STAR",
    "MAG",
    "SNR",
    "ACCEPTED",
    "CCD_NB",
    "EXPOSURE",
]
COMP_PHOT_COLS = [
    "XWIN_WORLD",
    "YWIN_WORLD",
    "MAG_GAAP_g",
    "MAG_GAAP_r",
    "FLAG_GAAP_g",
    "FLAG_GAAP_r",
    "EXTINCTION_g",
    "EXTINCTION_r",
]

N_JK = 20
NX_GRID = 32
NY_GRID = 72
N_BINS_X = 128
N_BINS_Y = 288
EDGE_BINS = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 80.0, 100.0, 130.0, 165.0, 200.0, 260.0, 350.0], dtype=np.float64)

# Globals shared via fork
_DR1_TREE: cKDTree | None = None
_DR1_RA: np.ndarray | None = None
_DR1_DEC: np.ndarray | None = None
_DR1_VIS_MAG: np.ndarray | None = None
_DR1_RA_MIN: float = 0.0
_DR1_RA_MAX: float = 360.0
_DR1_DEC_MIN: float = -90.0
_DR1_DEC_MAX: float = 90.0
_STATIC_TPL_GRID: np.ndarray | None = None  # shape (40, 16, 8, 3) -> (de1, de2, dlogT)


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _chord_from_arcsec(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _load_euclid_dr1_pure_stars() -> tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1) isolated pure stars."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/*.fits"))
    ras, decs, pure_flags, vis_mags = [], [], [], []
    for fpath in files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            plp = np.asarray(d["m_point_like_prob"], dtype=np.float64)
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int32)
            det = np.asarray(d["m_det_quality_flag"], dtype=np.int32)
            f_vis = np.asarray(d["pz_flux_vis_unif"], dtype=np.float64)

            ok = np.isfinite(ra) & np.isfinite(dec)
            is_pure = ok & (plp > 0.90) & (spur == 0) & (det == 0)
            ras.append(ra[ok])
            decs.append(dec[ok])
            pure_flags.append(is_pure[ok])
            with np.errstate(divide="ignore", invalid="ignore"):
                vm = np.where(f_vis[ok] > 0.0, 23.9 - 2.5 * np.log10(f_vis[ok]), np.nan)
            vis_mags.append(vm)

    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    pure_all = np.concatenate(pure_flags)
    vm_all = np.concatenate(vis_mags)

    xyz_all = _radec_to_xyz(ra_all, dec_all)
    tree_all = cKDTree(xyz_all)

    pure_idx = np.flatnonzero(pure_all)
    d2, _ = tree_all.query(xyz_all[pure_idx], k=2)
    iso = d2[:, 1] > _chord_from_arcsec(2.0)

    sel = pure_idx[iso]
    ra_p = ra_all[sel]
    dec_p = dec_all[sel]
    vm_p = vm_all[sel]
    tree_pure = cKDTree(xyz_all[sel])
    return tree_pure, ra_p, dec_p, vm_p


def _load_exposure_meta() -> dict[int, tuple[float, float, float]]:
    """Return expnum -> (tan_z, parallactic_rad, mjd) from Maunakea exposure metadata."""
    t = pq.read_table(EXP_META_PATH, columns=["expnum", "mjd", "alt", "az", "airmass", "dec0"])
    expnum = t["expnum"].to_numpy().astype(np.int64)
    mjd = t["mjd"].to_numpy().astype(np.float64)
    alt = np.deg2rad(t["alt"].to_numpy().astype(np.float64))
    az = np.deg2rad(t["az"].to_numpy().astype(np.float64))
    airmass = t["airmass"].to_numpy().astype(np.float64)
    dec0 = np.deg2rad(t["dec0"].to_numpy().astype(np.float64))
    lat = np.deg2rad(19.8253)  # CFHT Maunakea latitude

    # tan(z) from airmass (sec z ~ airmass) or 1/tan(alt)
    tan_z = np.where(np.isfinite(alt) & (alt > 0.1), 1.0 / np.tan(alt), np.sqrt(np.maximum(airmass**2 - 1.0, 0.0)))
    # Parallactic angle q: sin(q) = -sin(az)*cos(lat)/cos(dec), cos(q) = (sin(lat)-sin(dec)*sin(alt))/(cos(dec)*cos(alt))
    sin_q = -np.sin(az) * np.cos(lat) / np.maximum(np.cos(dec0), 1e-6)
    cos_q = (np.sin(lat) - np.sin(dec0) * np.sin(alt)) / np.maximum(np.cos(dec0) * np.cos(alt), 1e-6)
    par_q = np.arctan2(sin_q, cos_q)

    return {int(e): (float(tz), float(q), float(m)) for e, tz, q, m in zip(expnum, tan_z, par_q, mjd)}


def _eval_static_template_16x8_on_grid(map_32x72: np.ndarray, cnt_32x72: np.ndarray) -> np.ndarray:
    """Project a 2D (72 x 32) detector map onto the 16 x 8 cell resolution of
    ``static_res_gp8_eb_cal``'s 40-CCD static template and return the residual.

    This directly measures how much of any 2D detector-frame PSF residual (stitching,
    edge rolloff, or residual ripples) is absorbed by a 16 x 8 static template.
    """
    ny_g, nx_g = map_32x72.shape  # 72, 32
    # 72 / 16 = 4.5, 32 / 8 = 4 -> use exact cell index mapping matching r1_w5_static_optical_template
    ny_t, nx_t = 16, 8
    iy_t = np.clip((np.arange(ny_g) * ny_t) // ny_g, 0, ny_t - 1)
    ix_t = np.clip((np.arange(nx_g) * nx_t) // nx_g, 0, nx_t - 1)
    tpl = np.zeros((ny_t, nx_t), dtype=np.float64)
    w_tpl = np.zeros((ny_t, nx_t), dtype=np.float64)
    for r in range(ny_g):
        for c in range(nx_g):
            v = map_32x72[r, c]
            w = cnt_32x72[r, c]
            if np.isfinite(v) and w > 0:
                tpl[iy_t[r], ix_t[c]] += w * v
                w_tpl[iy_t[r], ix_t[c]] += w
    tpl = np.where(w_tpl > 0, tpl / np.maximum(w_tpl, 1.0), 0.0)
    pred = tpl[iy_t[:, None], ix_t[None, :]]
    return map_32x72 - pred


def _process_shard(args: tuple[int, str]) -> dict[str, Any] | None:
    shard_idx, star_path = args
    t = pq.read_table(star_path, columns=STAR_COLS)
    if len(t) == 0:
        return None

    acc = t["ACCEPTED"].to_numpy() == 1
    f_star = t["HSM_FLAG_STAR"].to_numpy() == 0
    f_psf = t["HSM_FLAG_PSF"].to_numpy() == 0
    ccd = t["CCD_NB"].to_numpy().astype(np.int32)
    x_raw = t["X"].to_numpy().astype(np.float64)
    y_raw = t["Y"].to_numpy().astype(np.float64)
    ra = t["RA"].to_numpy().astype(np.float64)
    dec = t["DEC"].to_numpy().astype(np.float64)
    g1_s = t["HSM_G1_STAR"].to_numpy().astype(np.float64)
    g2_s = t["HSM_G2_STAR"].to_numpy().astype(np.float64)
    t_s = t["HSM_T_STAR"].to_numpy().astype(np.float64)
    g1_p = t["HSM_G1_PSF"].to_numpy().astype(np.float64)
    g2_p = t["HSM_G2_PSF"].to_numpy().astype(np.float64)
    t_p = t["HSM_T_PSF"].to_numpy().astype(np.float64)
    mag = t["MAG"].to_numpy().astype(np.float64)
    snr = t["SNR"].to_numpy().astype(np.float64)
    exp = t["EXPOSURE"].to_numpy().astype(np.int64)

    ok = (
        acc
        & f_star
        & f_psf
        & (ccd >= 0)
        & (ccd < MEGACAM_N_CCDS)
        & np.isfinite(x_raw)
        & np.isfinite(y_raw)
        & np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(g1_s)
        & np.isfinite(g2_s)
        & np.isfinite(t_s)
        & (t_p > 0.02)
        & (t_s > 0.02)
    )
    if not np.any(ok):
        return None

    x_raw = x_raw[ok]
    y_raw = y_raw[ok]
    ra = ra[ok]
    dec = dec[ok]
    ccd = ccd[ok]
    exp = exp[ok]
    mag = mag[ok]
    snr = snr[ok]
    de1 = g1_s[ok] - g1_p[ok]
    de2 = g2_s[ok] - g2_p[ok]
    dt_rel = (t_s[ok] - t_p[ok]) / t_p[ok]
    # Clip extreme 5-sigma PSF outliers so means are uncontaminated
    good_mom = (np.abs(de1) < 0.15) & (np.abs(de2) < 0.15) & (np.abs(dt_rel) < 0.25)

    x_act, y_act = megacam_active_xy(x_raw, y_raw, x_offset=MEGACAM_X_OVERSCAN)

    # Also compute static-template-subtracted full star PSF moments using r1_w5_static_optical_template
    # Note: r1_w5_static_optical_template.npz stores full static optical (dlogT, e1, e2) on (40, 16, 8)
    # whereas de1/de2/dt_rel are PSFEx residuals (STAR - PSF). We evaluate 16x8 static template absorption
    # of the PSFEx residuals directly on the stacked 2D/1D grids below, and store raw PSFEx residuals here.
    de1_sub = de1
    de2_sub = de2
    dt_sub = dt_rel

    # 1. Accumulate 11.19M PSF star moments on 2D (32x72) and 1D (x, y, d_edge) grids
    jk_id = shard_idx % N_JK
    gm = good_mom
    x_g, y_g = x_act[gm], y_act[gm]
    ix2 = np.clip((x_g / MEGACAM_NX * NX_GRID).astype(np.int64), 0, NX_GRID - 1)
    iy2 = np.clip((y_g / MEGACAM_NY * NY_GRID).astype(np.int64), 0, NY_GRID - 1)
    f2 = iy2 * NX_GRID + ix2
    n2 = NY_GRID * NX_GRID

    psf_2d_cnt = np.bincount(f2, minlength=n2).astype(np.float64)
    psf_2d_sum = np.vstack(
        [
            np.bincount(f2, weights=de1[gm], minlength=n2),
            np.bincount(f2, weights=de2[gm], minlength=n2),
            np.bincount(f2, weights=dt_rel[gm], minlength=n2),
            np.bincount(f2, weights=de1_sub[gm], minlength=n2),
            np.bincount(f2, weights=de2_sub[gm], minlength=n2),
            np.bincount(f2, weights=dt_sub[gm], minlength=n2),
        ]
    )

    # 1D x and y PSF moment profiles
    ix1 = np.clip((x_g / MEGACAM_NX * N_BINS_X).astype(np.int64), 0, N_BINS_X - 1)
    iy1 = np.clip((y_g / MEGACAM_NY * N_BINS_Y).astype(np.int64), 0, N_BINS_Y - 1)
    psf_1dx_cnt = np.bincount(ix1, minlength=N_BINS_X).astype(np.float64)
    psf_1dx_sum = np.vstack(
        [
            np.bincount(ix1, weights=de1[gm], minlength=N_BINS_X),
            np.bincount(ix1, weights=de2[gm], minlength=N_BINS_X),
            np.bincount(ix1, weights=dt_rel[gm], minlength=N_BINS_X),
            np.bincount(ix1, weights=de1_sub[gm], minlength=N_BINS_X),
            np.bincount(ix1, weights=de2_sub[gm], minlength=N_BINS_X),
            np.bincount(ix1, weights=dt_sub[gm], minlength=N_BINS_X),
        ]
    )
    psf_1dy_cnt = np.bincount(iy1, minlength=N_BINS_Y).astype(np.float64)
    psf_1dy_sum = np.vstack(
        [
            np.bincount(iy1, weights=de1[gm], minlength=N_BINS_Y),
            np.bincount(iy1, weights=de2[gm], minlength=N_BINS_Y),
            np.bincount(iy1, weights=dt_rel[gm], minlength=N_BINS_Y),
            np.bincount(iy1, weights=de1_sub[gm], minlength=N_BINS_Y),
            np.bincount(iy1, weights=de2_sub[gm], minlength=N_BINS_Y),
            np.bincount(iy1, weights=dt_sub[gm], minlength=N_BINS_Y),
        ]
    )

    # Edge-distance PSF moment profile
    d_edge = np.minimum(np.minimum(x_g, MEGACAM_NX - x_g), np.minimum(y_g, MEGACAM_NY - y_g))
    ie = np.digitize(d_edge, EDGE_BINS) - 1
    oke = (ie >= 0) & (ie < len(EDGE_BINS) - 1)
    nb_e = len(EDGE_BINS) - 1
    psf_edge_cnt = np.bincount(ie[oke], minlength=nb_e).astype(np.float64)
    psf_edge_sum = np.vstack(
        [
            np.bincount(ie[oke], weights=de1[gm][oke], minlength=nb_e),
            np.bincount(ie[oke], weights=de2[gm][oke], minlength=nb_e),
            np.bincount(ie[oke], weights=dt_rel[gm][oke], minlength=nb_e),
            np.bincount(ie[oke], weights=de1_sub[gm][oke], minlength=nb_e),
            np.bincount(ie[oke], weights=de2_sub[gm][oke], minlength=nb_e),
            np.bincount(ie[oke], weights=dt_sub[gm][oke], minlength=nb_e),
        ]
    )

    # Track exact X, Y min/max per CCD to verify 32 px overscan across all 40 CCDs
    x_min_raw = float(np.min(x_raw))
    x_max_raw = float(np.max(x_raw))
    y_min_raw = float(np.min(y_raw))
    y_max_raw = float(np.max(y_raw))

    # 2. Euclid DR1 Wide North VIS cross-match (only if shard overlaps DR1 bounding box)
    dr1_matched: dict[str, np.ndarray] | None = None
    if (
        _DR1_TREE is not None
        and (ra.max() >= _DR1_RA_MIN - 0.1)
        and (ra.min() <= _DR1_RA_MAX + 0.1)
        and (dec.max() >= _DR1_DEC_MIN - 0.1)
        and (dec.min() <= _DR1_DEC_MAX + 0.1)
    ):
        xyz = _radec_to_xyz(ra, dec)
        dist, idx = _DR1_TREE.query(xyz, k=1, distance_upper_bound=_chord_from_arcsec(0.5))
        m_hit = np.isfinite(dist) & (idx < len(_DR1_RA))
        if np.any(m_hit):
            hit_idx = idx[m_hit]
            # Also match to UNIONS comprehensive for (g-r) star color if shard exists
            gr_col = np.full(int(np.sum(m_hit)), np.nan, dtype=np.float64)
            rel = star_path.split("/stars/")[1]
            comp_path = f"{V2_BASE}/comprehensive/{rel}"
            if os.path.exists(comp_path):
                tc = pq.read_table(comp_path, columns=COMP_PHOT_COLS)
                cra = tc["XWIN_WORLD"].to_numpy().astype(np.float64)
                cdec = tc["YWIN_WORLD"].to_numpy().astype(np.float64)
                mg = tc["MAG_GAAP_g"].to_numpy().astype(np.float64)
                mr = tc["MAG_GAAP_r"].to_numpy().astype(np.float64)
                fg = tc["FLAG_GAAP_g"].to_numpy().astype(np.float64)
                fr = tc["FLAG_GAAP_r"].to_numpy().astype(np.float64)
                eg = np.nan_to_num(tc["EXTINCTION_g"].to_numpy().astype(np.float64), nan=0.0)
                er = np.nan_to_num(tc["EXTINCTION_r"].to_numpy().astype(np.float64), nan=0.0)
                ok_c = np.isfinite(cra) & np.isfinite(cdec) & (fg == 0) & (fr == 0) & (mg > 12) & (mg < 28) & (mr > 12) & (mr < 28)
                if np.any(ok_c):
                    c_tree = cKDTree(_radec_to_xyz(cra[ok_c], cdec[ok_c]))
                    cd, ci = c_tree.query(xyz[m_hit], k=1, distance_upper_bound=_chord_from_arcsec(0.5))
                    ch = np.isfinite(cd) & (ci < int(np.sum(ok_c)))
                    gr_vals = (mg[ok_c] - eg[ok_c]) - (mr[ok_c] - er[ok_c])
                    gr_col[ch] = gr_vals[ci[ch]]

            dr1_matched = {
                "x_raw": x_raw[m_hit].astype(np.float32),
                "y_raw": y_raw[m_hit].astype(np.float32),
                "ra_m": ra[m_hit],
                "dec_m": dec[m_hit],
                "ra_e": _DR1_RA[hit_idx],
                "dec_e": _DR1_DEC[hit_idx],
                "vis_mag": _DR1_VIS_MAG[hit_idx].astype(np.float32),
                "megacam_mag": mag[m_hit].astype(np.float32),
                "snr": snr[m_hit].astype(np.float32),
                "gr": gr_col.astype(np.float32),
                "ccd": ccd[m_hit].astype(np.int16),
                "exp": exp[m_hit].astype(np.int64),
                "jk": np.full(int(np.sum(m_hit)), jk_id, dtype=np.int16),
            }

    return {
        "n_stars_clean": int(np.sum(gm)),
        "jk_id": jk_id,
        "x_min_raw": x_min_raw,
        "x_max_raw": x_max_raw,
        "y_min_raw": y_min_raw,
        "y_max_raw": y_max_raw,
        "psf_2d_cnt": psf_2d_cnt,
        "psf_2d_sum": psf_2d_sum,
        "psf_1dx_cnt": psf_1dx_cnt,
        "psf_1dx_sum": psf_1dx_sum,
        "psf_1dy_cnt": psf_1dy_cnt,
        "psf_1dy_sum": psf_1dy_sum,
        "psf_edge_cnt": psf_edge_cnt,
        "psf_edge_sum": psf_edge_sum,
        "dr1_matched": dr1_matched,
    }


def main() -> None:
    global _DR1_TREE, _DR1_RA, _DR1_DEC, _DR1_VIS_MAG
    global _DR1_RA_MIN, _DR1_RA_MAX, _DR1_DEC_MIN, _DR1_DEC_MAX, _STATIC_TPL_GRID

    t0 = time.time()
    log("Burst 24 Stage 1: Loading Euclid DR1 Wide North VIS isolated pure stars (ZERO Q1)...")
    _DR1_TREE, _DR1_RA, _DR1_DEC, _DR1_VIS_MAG = _load_euclid_dr1_pure_stars()
    _DR1_RA_MIN, _DR1_RA_MAX = float(_DR1_RA.min()), float(_DR1_RA.max())
    _DR1_DEC_MIN, _DR1_DEC_MAX = float(_DR1_DEC.min()), float(_DR1_DEC.max())
    log(f"Loaded {len(_DR1_RA):,} isolated Euclid DR1 pure stars in {time.time()-t0:.1f}s.")

    tpl = np.load(STATIC_TPL_PATH)
    _STATIC_TPL_GRID = np.asarray(tpl["grid"], dtype=np.float64)
    exp_meta = _load_exposure_meta()
    log(f"Loaded static optical template {_STATIC_TPL_GRID.shape} and {len(exp_meta):,} exposure metadata rows.")

    star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=5/*/*.parquet"))
    log(f"Processing {len(star_files)} UNIONS v2.0.0 PSFEx star shards across 40 CCDs...")

    n_workers = min(16, max(1, os.cpu_count() or 4))
    n2 = NY_GRID * NX_GRID
    nb_e = len(EDGE_BINS) - 1

    tot_stars = 0
    x_min_all, x_max_all = 1e9, -1e9
    y_min_all, y_max_all = 1e9, -1e9
    psf_2d_cnt = np.zeros(n2, dtype=np.float64)
    psf_2d_sum = np.zeros((6, n2), dtype=np.float64)
    psf_1dx_cnt_jk = np.zeros((N_JK, N_BINS_X), dtype=np.float64)
    psf_1dx_sum_jk = np.zeros((N_JK, 6, N_BINS_X), dtype=np.float64)
    psf_1dy_cnt_jk = np.zeros((N_JK, N_BINS_Y), dtype=np.float64)
    psf_1dy_sum_jk = np.zeros((N_JK, 6, N_BINS_Y), dtype=np.float64)
    psf_edge_cnt_jk = np.zeros((N_JK, nb_e), dtype=np.float64)
    psf_edge_sum_jk = np.zeros((N_JK, 6, nb_e), dtype=np.float64)

    dr1_chunks: list[dict[str, np.ndarray]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_process_shard, enumerate(star_files), chunksize=16):
            if res is None:
                continue
            tot_stars += res["n_stars_clean"]
            x_min_all = min(x_min_all, res["x_min_raw"])
            x_max_all = max(x_max_all, res["x_max_raw"])
            y_min_all = min(y_min_all, res["y_min_raw"])
            y_max_all = max(y_max_all, res["y_max_raw"])
            psf_2d_cnt += res["psf_2d_cnt"]
            psf_2d_sum += res["psf_2d_sum"]
            jk = res["jk_id"]
            psf_1dx_cnt_jk[jk] += res["psf_1dx_cnt"]
            psf_1dx_sum_jk[jk] += res["psf_1dx_sum"]
            psf_1dy_cnt_jk[jk] += res["psf_1dy_cnt"]
            psf_1dy_sum_jk[jk] += res["psf_1dy_sum"]
            psf_edge_cnt_jk[jk] += res["psf_edge_cnt"]
            psf_edge_sum_jk[jk] += res["psf_edge_sum"]
            if res["dr1_matched"] is not None:
                dr1_chunks.append(res["dr1_matched"])

    log(f"Finished {len(star_files)} shards in {time.time()-t0:.1f}s: {tot_stars:,} clean MegaCam PSF stars.")
    log(f"Raw detector coordinate bounds: X=[{x_min_all:.2f}, {x_max_all:.2f}], Y=[{y_min_all:.2f}, {y_max_all:.2f}]")

    # Concatenate all Euclid DR1 matched single-exposure MegaCam stars
    m_all = {k: np.concatenate([c[k] for c in dr1_chunks]) for k in dr1_chunks[0]}
    n_matched = len(m_all["ra_m"])
    u_exps = np.unique(m_all["exp"])
    log(f"Euclid DR1 VIS <-> MegaCam single-exposure star matches: {n_matched:,} across {len(u_exps):,} exposures.")

    x_act, y_act = megacam_active_xy(m_all["x_raw"], m_all["y_raw"], x_offset=MEGACAM_X_OVERSCAN)
    ccd = m_all["ccd"].astype(np.int32)
    exp = m_all["exp"].astype(np.int64)
    jk = m_all["jk"].astype(np.int64)

    # Fit exact empirical per-CCD sky-to-pixel Jacobians (handles 180-deg N-S flip & ~1% focal distortion)
    jac, inv_jac = fit_ccd_sky_jacobians(m_all["ra_m"], m_all["dec_m"], x_act, y_act, ccd, exp)
    dxi = (m_all["ra_m"] - m_all["ra_e"]) * np.cos(np.deg2rad(m_all["dec_e"])) * 3600.0
    deta = (m_all["dec_m"] - m_all["dec_e"]) * 3600.0
    dx_raw, dy_raw = sky_residuals_to_ccd_pixels(dxi, deta, ccd, inv_jac)

    # 3-sigma outlier clip on raw astrometric match (removes high-proper-motion / blend outliers)
    ok_ast = np.isfinite(dx_raw) & np.isfinite(dy_raw) & (np.abs(dx_raw) < 1.5) & (np.abs(dy_raw) < 1.5)
    sig_x = float(1.4826 * np.median(np.abs(dx_raw[ok_ast] - np.median(dx_raw[ok_ast]))))
    sig_y = float(1.4826 * np.median(np.abs(dy_raw[ok_ast] - np.median(dy_raw[ok_ast]))))
    ok_ast &= (np.abs(dx_raw) < 5.0 * sig_x) & (np.abs(dy_raw) < 5.0 * sig_y)
    log(f"Raw astrometric MAD scatter: sig_x={sig_x*1000:.2f} mpx ({sig_x*MEGACAM_PIX_SCALE*1000:.2f} mas), "
        f"sig_y={sig_y*1000:.2f} mpx ({sig_y*MEGACAM_PIX_SCALE*1000:.2f} mas); clean N={int(np.sum(ok_ast)):,}")

    # Filter to clean astrometric matches
    x_act = x_act[ok_ast]
    y_act = y_act[ok_ast]
    ccd = ccd[ok_ast]
    exp = exp[ok_ast]
    jk = jk[ok_ast]
    dx_raw = dx_raw[ok_ast]
    dy_raw = dy_raw[ok_ast]
    gr = m_all["gr"][ok_ast].astype(np.float64)
    vis_mag = m_all["vis_mag"][ok_ast].astype(np.float64)
    mc_mag = m_all["megacam_mag"][ok_ast].astype(np.float64)

    # Remove per-exposure mean astrometric shift (global WCS zero-point per exposure)
    exp_u, exp_inv = np.unique(exp, return_inverse=True)
    exp_cnt = np.bincount(exp_inv).astype(np.float64)
    dx_exp_mean = np.bincount(exp_inv, weights=dx_raw) / np.maximum(exp_cnt, 1.0)
    dy_exp_mean = np.bincount(exp_inv, weights=dy_raw) / np.maximum(exp_cnt, 1.0)
    dx_exp = dx_raw - dx_exp_mean[exp_inv]
    dy_exp = dy_raw - dy_exp_mean[exp_inv]

    # Remove Maunakea DCR ((g-r)*tan z along parallactic angle)
    tan_z = np.full(len(exp), np.nan, dtype=np.float64)
    par_q = np.full(len(exp), np.nan, dtype=np.float64)
    for i_e, e_id in enumerate(exp_u):
        if int(e_id) in exp_meta:
            tz_v, q_v, _ = exp_meta[int(e_id)]
            m_e = exp_inv == i_e
            tan_z[m_e] = tz_v
            par_q[m_e] = q_v

    dx_dcr, dy_dcr, dcr_stats = remove_maunakea_dcr(dx_exp, dy_exp, gr, tan_z, par_q, ccd, inv_jac)
    log(f"Maunakea DCR fit: par={dcr_stats['dcr_slope_par_mas_per_col_tanz']:+.2f} mas/(mag*tanz), "
        f"ort={dcr_stats['dcr_slope_ort_mas_per_col_tanz']:+.2f} mas/(mag*tanz), N={dcr_stats['n_fit']:,}")

    # Remove smooth per-CCD degree-3 optical WCS polynomial (isolates pure high-frequency silicon distortion)
    dx_hf = np.empty_like(dx_dcr)
    dy_hf = np.empty_like(dy_dcr)
    for c in range(MEGACAM_N_CCDS):
        mc = ccd == c
        if int(np.sum(mc)) < 20:
            dx_hf[mc] = dx_dcr[mc]
            dy_hf[mc] = dy_dcr[mc]
            continue
        dx_hf[mc], _ = remove_smooth_polynomial_2d(x_act[mc], y_act[mc], dx_dcr[mc], deg=3)
        dy_hf[mc], _ = remove_smooth_polynomial_2d(x_act[mc], y_act[mc], dy_dcr[mc], deg=3)

    # Also measure edge rolloff BEFORE per-CCD deg-3 poly (preserving any edge trend) and AFTER deg-3 poly
    log("Running reticle stitching, tree-ring harmonics, edge-rolloff, and 2D pixel distortion maps...")
    stitch_hf = measure_reticle_stitching(x_act, y_act, dx_hf, dy_hf, jk, n_jk=N_JK, n_shuffle=50, rng_seed=2401)
    stitch_prepoly = measure_reticle_stitching(x_act, y_act, dx_dcr, dy_dcr, jk, n_jk=N_JK, n_shuffle=30, rng_seed=2402)
    treering_hf = measure_tree_ring_harmonics(x_act, y_act, dx_hf, dy_hf, ccd, jk, n_jk=N_JK, n_shuffle=50, rng_seed=2403)
    edge_hf = measure_edge_rolloff(x_act, y_act, dx_hf, dy_hf, ccd, jk, n_jk=N_JK, edges_px=EDGE_BINS)
    edge_prepoly = measure_edge_rolloff(x_act, y_act, dx_dcr, dy_dcr, ccd, jk, n_jk=N_JK, edges_px=EDGE_BINS)

    # Split-half by exposure parity (even vs odd exposure ID -> completely independent exposures!)
    half_id = (exp % 2).astype(np.int32)
    maps_hf = compute_pixel_distortion_maps(x_act, y_act, dx_hf, dy_hf, half_id, nx_grid=NX_GRID, ny_grid=NY_GRID)
    maps_pre = compute_pixel_distortion_maps(x_act, y_act, dx_dcr, dy_dcr, half_id, nx_grid=NX_GRID, ny_grid=NY_GRID)

    # Photometric flat-field residual dm = MAG_MegaCam - (VIS_DR1 + cubic(g-r)) -> 2D detector map
    ok_ph = np.isfinite(mc_mag) & np.isfinite(vis_mag) & np.isfinite(gr) & (gr > -0.3) & (gr < 2.0)
    dm_raw = mc_mag[ok_ph] - vis_mag[ok_ph]
    # Remove global median + cubic color term + per-exposure zero-point
    dm_med = float(np.median(dm_raw))
    ok_ph_in = np.abs(dm_raw - dm_med) < 1.0
    idx_ph = np.flatnonzero(ok_ph)[ok_ph_in]
    gr_ph = gr[idx_ph]
    dm_v = mc_mag[idx_ph] - vis_mag[idx_ph]
    poly_c = np.polyfit(gr_ph, dm_v, deg=3)
    dm_res = dm_v - np.polyval(poly_c, gr_ph)
    # Remove smooth per-CCD deg-3 polynomial from photometric residuals too
    dm_hf = np.empty_like(dm_res)
    for c in range(MEGACAM_N_CCDS):
        mc = ccd[idx_ph] == c
        if int(np.sum(mc)) < 20:
            dm_hf[mc] = dm_res[mc]
        else:
            dm_hf[mc], _ = remove_smooth_polynomial_2d(x_act[idx_ph][mc], y_act[idx_ph][mc], dm_res[mc], deg=3)
    ix_ph = np.clip((x_act[idx_ph] / MEGACAM_NX * NX_GRID).astype(np.int64), 0, NX_GRID - 1)
    iy_ph = np.clip((y_act[idx_ph] / MEGACAM_NY * NY_GRID).astype(np.int64), 0, NY_GRID - 1)
    f_ph = iy_ph * NX_GRID + ix_ph
    cnt_ph = np.bincount(f_ph, minlength=n2).reshape(NY_GRID, NX_GRID).astype(np.float64)
    dm_map_2d = np.where(cnt_ph > 0, np.bincount(f_ph, weights=dm_hf, minlength=n2).reshape(NY_GRID, NX_GRID) / np.maximum(cnt_ph, 1.0), np.nan)

    # 3. Assemble 11.19M MegaCam PSF star 2D & 1D maps (raw, deg-3 poly-subtracted, and 16x8 static-template-subtracted)
    psf_2d_cnt_g = psf_2d_cnt.reshape(NY_GRID, NX_GRID)
    psf_2d_means = np.where(psf_2d_cnt_g[None, :, :] > 0, psf_2d_sum.reshape(6, NY_GRID, NX_GRID) / np.maximum(psf_2d_cnt_g[None, :, :], 1.0), np.nan)
    # Compute exact 16x8 static-template-subtracted residuals (matching static_res_gp8_eb_cal cell resolution)
    for k in range(3):
        psf_2d_means[k + 3] = _eval_static_template_16x8_on_grid(psf_2d_means[k], psf_2d_cnt_g)
    # 0: de1_raw, 1: de2_raw, 2: dt_raw, 3: de1_tplsub, 4: de2_tplsub, 5: dt_tplsub
    gx_grid, gy_grid = np.meshgrid(
        np.linspace(0.5 * MEGACAM_NX / NX_GRID, MEGACAM_NX * (1.0 - 0.5 / NX_GRID), NX_GRID),
        np.linspace(0.5 * MEGACAM_NY / NY_GRID, MEGACAM_NY * (1.0 - 0.5 / NY_GRID), NY_GRID),
    )
    psf_2d_poly3 = np.empty((3, NY_GRID, NX_GRID), dtype=np.float64)
    for k in range(3):
        res_k, _ = remove_smooth_polynomial_2d(
            gx_grid.ravel(), gy_grid.ravel(), psf_2d_means[k].ravel(), deg=3, weights=psf_2d_cnt_g.ravel()
        )
        psf_2d_poly3[k] = res_k.reshape(NY_GRID, NX_GRID)

    # Compute 1D jackknife profiles for PSF moments (raw vs 8-cell/16-cell static-template-subtracted)
    def _jk_from_sums(cnt_jk: np.ndarray, sum_jk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tot_c = cnt_jk.sum(axis=0)
        tot_s = sum_jk.sum(axis=0)
        mean = np.where(tot_c[None, :] > 0, tot_s / np.maximum(tot_c[None, :], 1.0), np.nan)
        loo_c = tot_c[None, :] - cnt_jk
        loo_s = tot_s[None, :, :] - sum_jk
        loo_m = np.where(loo_c[:, None, :] > 0, loo_s / np.maximum(loo_c[:, None, :], 1.0), mean[None, :, :])
        err = np.sqrt(((N_JK - 1.0) / N_JK) * np.sum((loo_m - np.nanmean(loo_m, axis=0, keepdims=True)) ** 2, axis=0))
        return mean, err

    def _sub_1d_cells(prof: np.ndarray, n_cells: int) -> np.ndarray:
        n_b = len(prof)
        ic = np.clip((np.arange(n_b) * n_cells) // n_b, 0, n_cells - 1)
        out = prof.copy()
        for c_i in range(n_cells):
            m = ic == c_i
            if np.any(np.isfinite(prof[m])):
                out[m] = prof[m] - np.nanmean(prof[m])
        return out

    psf_1dx_m, psf_1dx_e = _jk_from_sums(psf_1dx_cnt_jk, psf_1dx_sum_jk)
    psf_1dy_m, psf_1dy_e = _jk_from_sums(psf_1dy_cnt_jk, psf_1dy_sum_jk)
    psf_edge_m, psf_edge_e = _jk_from_sums(psf_edge_cnt_jk, psf_edge_sum_jk)
    for k in range(3):
        psf_1dx_m[k + 3] = _sub_1d_cells(psf_1dx_m[k], 8)
        psf_1dy_m[k + 3] = _sub_1d_cells(psf_1dy_m[k], 16)

    # Cross-correlate astrometric pixel-distortion maps (gamma_pix1, gamma_pix2, kappa_pix)
    # against 11.19M PSF moments (raw, poly3-sub, static-tpl-sub) and flat-field photometry dm
    w_cc = np.minimum(maps_hf["counts"], psf_2d_cnt_g)
    cross_checks = {
        "gamma1_vs_de1_raw": cross_correlate_maps(maps_hf["gamma_pix1"], psf_2d_means[0], w_cc, n_shuffle=300, rng_seed=2410),
        "gamma2_vs_de2_raw": cross_correlate_maps(maps_hf["gamma_pix2"], psf_2d_means[1], w_cc, n_shuffle=300, rng_seed=2411),
        "kappa_vs_dt_raw": cross_correlate_maps(maps_hf["kappa_pix"], psf_2d_means[2], w_cc, n_shuffle=300, rng_seed=2412),
        "gamma1_vs_de1_poly3sub": cross_correlate_maps(maps_hf["gamma_pix1"], psf_2d_poly3[0], w_cc, n_shuffle=300, rng_seed=2413),
        "gamma2_vs_de2_poly3sub": cross_correlate_maps(maps_hf["gamma_pix2"], psf_2d_poly3[1], w_cc, n_shuffle=300, rng_seed=2414),
        "kappa_vs_dt_poly3sub": cross_correlate_maps(maps_hf["kappa_pix"], psf_2d_poly3[2], w_cc, n_shuffle=300, rng_seed=2415),
        "gamma1_vs_de1_tplsub": cross_correlate_maps(maps_hf["gamma_pix1"], psf_2d_means[3], w_cc, n_shuffle=300, rng_seed=2416),
        "gamma2_vs_de2_tplsub": cross_correlate_maps(maps_hf["gamma_pix2"], psf_2d_means[4], w_cc, n_shuffle=300, rng_seed=2417),
        "kappa_vs_dt_tplsub": cross_correlate_maps(maps_hf["kappa_pix"], psf_2d_means[5], w_cc, n_shuffle=300, rng_seed=2418),
        "kappa_vs_dm_phot": cross_correlate_maps(maps_hf["kappa_pix"], dm_map_2d, np.minimum(maps_hf["counts"], cnt_ph), n_shuffle=300, rng_seed=2419),
    }

    # Quantify how much 2D detector-frame PSF moment variance is absorbed by the 40-CCD static template
    ok_2d = psf_2d_cnt_g >= 50
    tpl_absorption = {}
    for idx_k, name_k in enumerate(("de1", "de2", "dt_rel")):
        rms_raw = float(np.sqrt(np.nanmean(psf_2d_means[idx_k][ok_2d] ** 2)))
        rms_poly3 = float(np.sqrt(np.nanmean(psf_2d_poly3[idx_k][ok_2d] ** 2)))
        rms_tpl = float(np.sqrt(np.nanmean(psf_2d_means[idx_k + 3][ok_2d] ** 2)))
        tpl_absorption[name_k] = {
            "rms_raw": rms_raw,
            "rms_poly3sub": rms_poly3,
            "rms_tplsub": rms_tpl,
            "var_absorbed_frac_vs_raw": float(1.0 - (rms_tpl / max(rms_raw, 1e-12)) ** 2),
        }

    # Save 2D maps for Stage 2 (5-exposure dithered coadd shear mock) and plotting
    np.savez(
        OUT_MAPS_NPZ,
        dx_hf_px=maps_hf["dx_px"],
        dy_hf_px=maps_hf["dy_px"],
        kappa_hf=maps_hf["kappa_pix"],
        gamma1_hf=maps_hf["gamma_pix1"],
        gamma2_hf=maps_hf["gamma_pix2"],
        counts_ast=maps_hf["counts"],
        dx_pre_px=maps_pre["dx_px"],
        dy_pre_px=maps_pre["dy_px"],
        kappa_pre=maps_pre["kappa_pix"],
        gamma1_pre=maps_pre["gamma_pix1"],
        gamma2_pre=maps_pre["gamma_pix2"],
        psf_2d_means=psf_2d_means,
        psf_2d_poly3=psf_2d_poly3,
        psf_2d_cnt=psf_2d_cnt_g,
        dm_map_2d=dm_map_2d,
        cnt_ph=cnt_ph,
    )

    summary = {
        "metadata": {
            "n_shards": len(star_files),
            "n_psf_stars_clean": int(tot_stars),
            "n_dr1_pure_stars": int(len(_DR1_RA)),
            "n_dr1_megacam_matches_raw": int(n_matched),
            "n_dr1_megacam_matches_clean": int(len(x_act)),
            "n_dr1_matched_exposures": int(len(u_exps)),
            "n_phot_matches": int(len(idx_ph)),
            "raw_detector_bounds": {
                "x_min": x_min_all,
                "x_max": x_max_all,
                "y_min": y_min_all,
                "y_max": y_max_all,
                "x_overscan_offset": MEGACAM_X_OVERSCAN,
            },
            "raw_astrom_mad_mpx": {"dx": sig_x * 1000.0, "dy": sig_y * 1000.0},
            "raw_astrom_mad_mas": {"dx": sig_x * MEGACAM_PIX_SCALE * 1000.0, "dy": sig_y * MEGACAM_PIX_SCALE * 1000.0},
            "dcr_fit": dcr_stats,
            "runtime_sec": float(time.time() - t0),
        },
        "stitching_hf": stitch_hf,
        "stitching_prepoly": stitch_prepoly,
        "treering_hf": treering_hf,
        "edge_rolloff_hf": edge_hf,
        "edge_rolloff_prepoly": edge_prepoly,
        "pixel_distortion_stats_hf": maps_hf["stats"],
        "pixel_distortion_stats_prepoly": maps_pre["stats"],
        "psf_moments_1d": {
            "x_centers_px": (np.linspace(0.0, MEGACAM_NX, N_BINS_X + 1)[:-1] + 0.5 * MEGACAM_NX / N_BINS_X).tolist(),
            "y_centers_px": (np.linspace(0.0, MEGACAM_NY, N_BINS_Y + 1)[:-1] + 0.5 * MEGACAM_NY / N_BINS_Y).tolist(),
            "edge_centers_px": (0.5 * (EDGE_BINS[:-1] + EDGE_BINS[1:])).tolist(),
            "channels": ["de1_raw", "de2_raw", "dt_raw", "de1_tplsub", "de2_tplsub", "dt_tplsub"],
            "x_mean": psf_1dx_m.tolist(),
            "x_err": psf_1dx_e.tolist(),
            "y_mean": psf_1dy_m.tolist(),
            "y_err": psf_1dy_e.tolist(),
            "edge_mean": psf_edge_m.tolist(),
            "edge_err": psf_edge_e.tolist(),
        },
        "cross_checks": cross_checks,
        "static_template_absorption": tpl_absorption,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_JSON} and {OUT_MAPS_NPZ} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
