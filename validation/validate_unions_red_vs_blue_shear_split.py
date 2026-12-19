#!/usr/bin/env python3
"""Curiosity Delta Burst 30: Euclid DR1 red/bulge vs blue/disk differential
shear calibration (Delta m_red-blue) and IA-split / 3x2pt closure for
UNIONS v2.2+ decoupled genshear (gs_0.4_smooth) vs ngmix Metacalibration
(mcal_0.707).

STRICT HARD BLINDING WALL & EUCLID DR1 DIRECTIVE:
- Euclid DR1 Wide North MER+Morphology (north_h225, ~184 deg^2) ONLY.
  ZERO Euclid Q1 data or references.
- When cross-matching UNIONS v2.0.0 source catalogs to Euclid DR1 for
  tomographic bins S1-S4 and observed (g, r, i) colors, ONLY astrometry,
  TOM_BIN_ID, w_des, SNR, SIZE_RATIO, _healpix_29, and MAG_GAAP_{g,r,i}
  are loaded. ZERO real UNIONS galaxy shear columns (e1, e2, g1, g2,
  R11, R22, NGMIX_G*) are ever read or touched.
- All shear measurements are strictly synthetic Euclid DR1 galaxy profiles
  injected onto 20 real UNIONS CFIS MegaCam sky tiles (Balrog) with
  paired 90-deg CRN, noise-replaced uberseg, and decoupled Recipe B centroids.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import galsim
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ngmix
import ngmix.metacal
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage
from scipy.spatial import cKDTree

from narcissus.observe.unions_red_blue_shear_split import (
    BURST12_EMP_2COL_TOMO,
    DEFAULT_GI_RED_THRESHOLDS,
    UNIONS_M_BUDGET,
    UNIONS_S8_SIGMA_GATE,
    classify_red_vs_blue,
    compute_3x2pt_nla_tatt_fisher_bias,
    compute_chromatic_psf_dt_over_t,
    compute_differential_red_blue_calibration,
    decompose_delta_m_mechanisms,
    dr1_sersic_to_ellipticity_and_size,
    propagate_red_blue_ia_split_bias,
    summarize_red_blue_census,
)

DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
V2_CAL_BASE = Path("/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs/calibrated")
V2_COMP_BASE = Path("/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs/comprehensive")
TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/delta_burst30_red_vs_blue_shear_split_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
G_TRUE = 0.02
RECIPE_B_RMS_MAS = 1.40
BINS = ("S1", "S2", "S3", "S4")
SEED = 2026121830


def log(*args: object) -> None:
    print(f"[burst30 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items() if not str(k).startswith("_jk_")}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def radec_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


# ---------------------------------------------------------------------------
# Stage 1: Euclid DR1 Wide North (north_h225) Red/Bulge vs Blue/Disk Census
# ---------------------------------------------------------------------------
def run_dr1_red_blue_census(
    rng: np.random.Generator,
    n_pool_per_pop: int = 8000,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    t0 = time.time()
    files = sorted(glob.glob(str(DR1_NORTH_H225_DIR / "dr1_*.fits")))
    if not files:
        raise FileNotFoundError(f"No DR1 FITS files found in {DR1_NORTH_H225_DIR}")
    log(f"Stage 1: Loading {len(files)} Euclid DR1 Wide North (north_h225) FITS tiles...")

    dr1_cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_spurious_flag",
        "mo_sersic_sersic_vis_index",
        "mo_sersic_sersic_vis_radius",
        "mo_sersic_sersic_vis_axis_ratio",
        "pp_phz_pp_median_mu",
        "pp_phz_pp_median_mr",
    ]
    buf: dict[str, list[np.ndarray]] = {c: [] for c in dr1_cols}
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            for c in dr1_cols:
                dt = np.float64 if c in ("m_right_ascension", "m_declination") else np.float32
                buf[c].append(np.asarray(d[c], dtype=dt))
    dr1 = {c: np.concatenate(buf[c]) for c in dr1_cols}
    n_dr1_raw = len(dr1["m_right_ascension"])

    clean_dr1 = (
        (dr1["m_spurious_flag"] == 0)
        & (dr1["m_point_like_prob"] < 0.2)
        & np.isfinite(dr1["m_right_ascension"])
        & np.isfinite(dr1["m_declination"])
    )
    ra_e = dr1["m_right_ascension"][clean_dr1]
    dec_e = dr1["m_declination"][clean_dr1]
    morph = dr1_sersic_to_ellipticity_and_size(
        dr1["mo_sersic_sersic_vis_radius"][clean_dr1],
        dr1["mo_sersic_sersic_vis_axis_ratio"][clean_dr1],
        dr1["mo_sersic_sersic_vis_index"][clean_dr1],
    )
    rest_ur_e = (
        dr1["pp_phz_pp_median_mu"][clean_dr1].astype(np.float64)
        - dr1["pp_phz_pp_median_mr"][clean_dr1].astype(np.float64)
    )

    # Footprint mask at nside=256
    nside = 256
    hpix_e = hp.ang2pix(nside, ra_e, dec_e, lonlat=True)
    cov_mask = np.bincount(hpix_e, minlength=hp.nside2npix(nside)) >= 80
    area_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside, degrees=True))
    log(f"Loaded {n_dr1_raw:,} DR1 sources ({len(ra_e):,} clean galaxies) over {area_deg2:.2f} deg^2.")

    # Build 3D KDTree on clean Euclid DR1 galaxies for (a) cross-match and (b) 3" neighbor/blend rate
    xyz_e = radec_to_unit_xyz(ra_e, dec_e)
    tree = cKDTree(xyz_e)
    # 2nd nearest neighbor (k=2) on DR1 itself gives exact distance to nearest real DR1 neighbor!
    chord_3arcsec = 2.0 * math.sin(math.radians(3.0 / 3600.0) / 2.0)

    # Cross-match UNIONS v2.0.0 POSITIONS, TOM_BIN_ID, and MAG_GAAP_{g,r,i} ONLY (ZERO shear columns!)
    covered_256 = np.flatnonzero(cov_mask)
    ra256, dec256 = hp.pix2ang(nside, covered_256, lonlat=True)
    pix5 = np.unique(hp.ang2pix(2**5, ra256, dec256, nest=True, lonlat=True))

    cal_cols = ["_healpix_29", "RA", "Dec", "w_des", "TOM_BIN_ID", "SNR", "SIZE_RATIO"]
    comp_cols = ["_healpix_29", "MAG_GAAP_g", "MAG_GAAP_r", "MAG_GAAP_i"]
    chunks: dict[str, list[np.ndarray]] = {c: [] for c in cal_cols + ["MAG_GAAP_g", "MAG_GAAP_r", "MAG_GAAP_i"]}

    for p in pix5:
        cal_fp = V2_CAL_BASE / f"dataset/Norder=5/Dir={(p // 10000) * 10000}/Npix={p}.parquet"
        comp_fp = V2_COMP_BASE / f"dataset/Norder=5/Dir={(p // 10000) * 10000}/Npix={p}.parquet"
        if not cal_fp.exists():
            continue
        tbl = pq.read_table(cal_fp, columns=cal_cols)
        ra_c = tbl["RA"].to_numpy(zero_copy_only=False)
        dec_c = tbl["Dec"].to_numpy(zero_copy_only=False)
        m = cov_mask[hp.ang2pix(nside, ra_c, dec_c, lonlat=True)]
        if not np.any(m):
            continue
        hp29_c = tbl["_healpix_29"].to_numpy(zero_copy_only=False)[m]
        for c in cal_cols:
            chunks[c].append(tbl[c].to_numpy(zero_copy_only=False)[m])

        n_m = len(hp29_c)
        mg = np.full(n_m, np.nan, dtype=np.float32)
        mr = np.full(n_m, np.nan, dtype=np.float32)
        mi = np.full(n_m, np.nan, dtype=np.float32)
        if comp_fp.exists():
            ctbl = pq.read_table(comp_fp, columns=comp_cols)
            hp29_all = ctbl["_healpix_29"].to_numpy(zero_copy_only=False)
            order = np.argsort(hp29_all)
            hp_s = hp29_all[order]
            pos = np.searchsorted(hp_s, hp29_c)
            pos_safe = np.minimum(pos, len(hp_s) - 1)
            hit = (pos < len(hp_s)) & (hp_s[pos_safe] == hp29_c)
            orig = order[pos_safe]
            mg = np.where(hit, ctbl["MAG_GAAP_g"].to_numpy(zero_copy_only=False)[orig], np.nan)
            mr = np.where(hit, ctbl["MAG_GAAP_r"].to_numpy(zero_copy_only=False)[orig], np.nan)
            mi = np.where(hit, ctbl["MAG_GAAP_i"].to_numpy(zero_copy_only=False)[orig], np.nan)
        chunks["MAG_GAAP_g"].append(mg)
        chunks["MAG_GAAP_r"].append(mr)
        chunks["MAG_GAAP_i"].append(mi)

    cal = {c: np.concatenate(chunks[c]) for c in chunks}
    n_cal = len(cal["RA"])
    log(f"Loaded {n_cal:,} UNIONS S1-S4 positions & GAAP g/r/i (ZERO shear columns) in DR1 north_h225.")

    # Match UNIONS sources to Euclid DR1 within 0.75", AND get 2nd nearest DR1 source within 3.0"
    xyz_u = radec_to_unit_xyz(cal["RA"], cal["Dec"])
    chord_match = 2.0 * math.sin(math.radians(0.75 / 3600.0) / 2.0)
    dists, idxs = tree.query(xyz_u, k=2, distance_upper_bound=chord_3arcsec, workers=8)
    d1 = dists[:, 0]
    d2 = dists[:, 1]
    idx1 = idxs[:, 0]
    matched = np.isfinite(d1) & (d1 <= chord_match) & (idx1 < len(ra_e))
    idx_safe = np.where(matched, idx1, 0)
    has_neighbor_3arcsec = matched & np.isfinite(d2) & (d2 <= chord_3arcsec)

    e_abs = np.where(matched, morph["e_abs"][idx_safe], np.nan)
    sersic_n = np.where(matched, morph["sersic_n"][idx_safe], np.nan)
    hlr_circ = np.where(matched, morph["hlr_circ_arcsec"][idx_safe], np.nan)
    rest_ur = np.where(matched, rest_ur_e[idx_safe], np.nan)
    valid_morph = matched & morph["valid"][idx_safe]

    mg = cal["MAG_GAAP_g"].astype(np.float64)
    mr = cal["MAG_GAAP_r"].astype(np.float64)
    mi = cal["MAG_GAAP_i"].astype(np.float64)
    valid_phot = (mg > 12.0) & (mg < 30.0) & (mr > 12.0) & (mr < 30.0) & (mi > 12.0) & (mi < 30.0)
    gi = np.where(valid_phot, mg - mi, np.nan)
    gr = np.where(valid_phot, mg - mr, np.nan)
    ri = np.where(valid_phot, mr - mi, np.nan)

    tomo = cal["TOM_BIN_ID"].astype(np.int32)
    w_des = cal["w_des"].astype(np.float64)
    snr_u = cal["SNR"].astype(np.float64)

    census: dict[str, Any] = {
        "dr1_source": "Euclid DR1 Wide North north_h225 (12 FITS tiles, ZERO Q1)",
        "blinding_wall": "ASTROMETRY_TOMO_BIN_AND_GAAP_COLORS_ONLY_ZERO_REAL_GALAXY_SHEAR",
        "area_deg2": area_deg2,
        "n_dr1_raw": int(n_dr1_raw),
        "n_dr1_clean_gal": int(len(ra_e)),
        "n_unions_in_footprint": int(n_cal),
        "n_matched_total": int(np.sum(matched)),
        "n_matched_valid_morph_and_phot": int(np.sum(valid_morph & valid_phot)),
        "by_bin": {},
    }

    in_s14 = (tomo >= 1) & (tomo <= 4) & valid_morph & valid_phot
    census["S1_S4_pooled"] = summarize_red_blue_census(
        hlr_circ=hlr_circ[in_s14],
        sersic_n=sersic_n[in_s14],
        e_abs=e_abs[in_s14],
        blend_3arcsec=has_neighbor_3arcsec[in_s14],
        g_minus_i=gi[in_s14],
        g_minus_r=gr[in_s14],
        r_minus_i=ri[in_s14],
        rest_u_minus_r=rest_ur[in_s14],
        weights=w_des[in_s14],
        tomo_bin="global",
        gi_threshold=1.40,
    )

    pools: dict[str, dict[str, np.ndarray]] = {}
    for b_idx, bname in enumerate(BINS, start=1):
        mb = (tomo == b_idx) & valid_morph & valid_phot
        thr = DEFAULT_GI_RED_THRESHOLDS[bname]
        b_cen = summarize_red_blue_census(
            hlr_circ=hlr_circ[mb],
            sersic_n=sersic_n[mb],
            e_abs=e_abs[mb],
            blend_3arcsec=has_neighbor_3arcsec[mb],
            g_minus_i=gi[mb],
            g_minus_r=gr[mb],
            r_minus_i=ri[mb],
            rest_u_minus_r=rest_ur[mb],
            weights=w_des[mb],
            tomo_bin=bname,
            gi_threshold=thr,
        )
        census["by_bin"][bname] = b_cen
        cls_b = classify_red_vs_blue(g_minus_i=gi, gi_threshold=thr)

        for pop_name, pop_mask in (("red", mb & cls_b["is_red_gi"]), ("blue", mb & cls_b["is_blue_gi"])):
            ok_idx = np.flatnonzero(pop_mask & np.isfinite(snr_u) & (snr_u > 10.0) & (snr_u < 160.0))
            if len(ok_idx) < 50:
                ok_idx = np.flatnonzero(pop_mask)
            take = rng.choice(ok_idx, size=n_pool_per_pop, replace=len(ok_idx) < n_pool_per_pop)
            pools[f"{bname}_{pop_name}"] = {
                "hlr": np.clip(hlr_circ[take], 0.08, 1.60).astype(np.float64),
                "sersic_n": np.clip(sersic_n[take], 0.55, 4.20).astype(np.float64),
                "e_abs": np.clip(e_abs[take], 0.005, 0.90).astype(np.float64),
                "snr": np.clip(snr_u[take], 12.0, 120.0).astype(np.float64),
                "gr": np.clip(gr[take], -0.3, 2.5).astype(np.float64),
                "ri": np.clip(ri[take], -0.3, 1.8).astype(np.float64),
                "gi": np.clip(gi[take], -0.5, 4.0).astype(np.float64),
            }
        log(
            f"  {bname}: N={b_cen['n_total']:,}, f_red(g-i>{thr:.2f})={100*b_cen['f_red_gi']:.1f}%, "
            f"f_bulge(n>=2)={100*b_cen['f_bulge_morph']:.1f}%, "
            f"d_blend3\"={100*b_cen['delta_red_minus_blue']['delta_blend_rate_3arcsec']:+.2f}%, "
            f"d(dT/T)={100*b_cen['delta_red_minus_blue']['delta_dt_over_t_uncorr']:+.3f}%"
        )

    census["elapsed_sec"] = float(time.time() - t0)
    log(f"Stage 1 done in {census['elapsed_sec']:.1f}s.")
    return census, pools


# ---------------------------------------------------------------------------
# Stage 2: 20-Tile Real-Sky 90-deg CRN Euclid DR1 Balrog Calibration
# ---------------------------------------------------------------------------
def moffat_fwhm_from_T(T: float, beta: float = PSF_BETA) -> float:
    alpha = math.sqrt(max(T, 1e-6) * (beta - 2.0) / 2.0)
    return float(2.0 * alpha * math.sqrt(2.0 ** (1.0 / beta) - 1.0))


def T_from_moffat_fwhm(fwhm: float, beta: float = PSF_BETA) -> float:
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return float(2.0 * alpha * alpha / max(beta - 2.0, 1e-6))


def select_diverse_unions_tiles(n_tiles: int = 20, min_yyy: int = 292) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for tf in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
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
            sat = float(hdr.get("SATURATE", 9000.0))
            cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
            cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
            px_scale = float(math.sqrt(cd11 * cd22) * 3600.0)
            n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (math.isfinite(iq) and 0.45 <= iq <= 1.05 and n1 >= 9000 and n2 >= 9000):
            continue
        candidates.append(
            {
                "tile_id": f"{parts[1]}.{parts[2]}",
                "path": str(tf),
                "iqfinal": iq,
                "saturate": sat,
                "pixel_scale": px_scale,
                "naxis1": n1,
                "naxis2": n2,
            }
        )
    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    idx = np.linspace(0, len(candidates) - 1, min(n_tiles, len(candidates)), dtype=int)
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


def build_uberseg_mask(
    image: np.ndarray,
    sigma_sky: float,
    base_mask: np.ndarray,
    center: tuple[float, float],
    detect_sigma: float = 3.5,
) -> np.ndarray:
    smooth = ndimage.gaussian_filter(image.astype(np.float64), sigma=1.2)
    det = (smooth > detect_sigma * sigma_sky / 2.5) & (~base_mask)
    labels, n_seg = ndimage.label(det)
    if n_seg <= 1:
        return base_mask.copy()
    cy, cx = int(round(center[0])), int(round(center[1]))
    h, w = image.shape
    cy = max(0, min(h - 1, cy))
    cx = max(0, min(w - 1, cx))
    cen_lbl = int(labels[cy, cx])
    if cen_lbl == 0:
        yy, xx = np.ogrid[:h, :w]
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        near = (r2 <= 25) & (labels > 0)
        if np.any(near):
            vals, cnts = np.unique(labels[near], return_counts=True)
            cen_lbl = int(vals[np.argmax(cnts)])
    other = (labels > 0) & (labels != cen_lbl)
    if not np.any(other):
        return base_mask.copy()
    if cen_lbl > 0:
        d_cen = ndimage.distance_transform_edt(labels != cen_lbl)
    else:
        yy, xx = np.indices((h, w))
        d_cen = np.hypot(yy - cy, xx - cx)
    d_oth = ndimage.distance_transform_edt(~other)
    return base_mask | (d_oth < d_cen)


def extract_real_sky_stamps(
    tile_info: dict[str, Any],
    n_stamps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    half = STAMP_SIZE // 2
    n1, n2 = tile_info["naxis1"], tile_info["naxis2"]
    med = tile_info["sky_med_adu"]
    sig = tile_info["sigma_sky_adu"]
    sat = tile_info["saturate"]
    stamps = np.empty((n_stamps, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    masks = np.empty((n_stamps, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    with fits.open(tile_info["path"], memmap=True) as hdul:
        img = hdul[0].data
        got = 0
        tries = 0
        while got < n_stamps and tries < n_stamps * 25:
            tries += 1
            cy = int(rng.integers(500, n2 - 500))
            cx = int(rng.integers(500, n1 - 500))
            cut = np.asarray(img[cy - half : cy + half + 1, cx - half : cx + half + 1], dtype=np.float64)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            bad = (~np.isfinite(cut)) | (cut == 0.0) | (cut >= 0.9 * sat)
            if np.mean(bad) > 0.08:
                continue
            cut_sub = np.where(bad, 0.0, cut - med)
            cen_box = cut_sub[half - 4 : half + 5, half - 4 : half + 5]
            if float(np.max(cen_box)) > 35.0 * sig:
                continue
            stamps[got] = cut_sub.astype(np.float32)
            masks[got] = bad
            got += 1
    if got < n_stamps:
        for j in range(got, n_stamps):
            stamps[j] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            masks[j] = False
    return stamps, masks


def _render_tile_3arms(args: tuple) -> dict[str, Any]:
    """Render 3 paired 100%-CRN physical-decomposition image sets on one real
    UNIONS tile:
      - morph_only: nominal achromatic PSF, baseline real-sky stamps
      - morph_chrom: Burst-12 empirical chromatic PSF, baseline real-sky stamps
      - full_crowded: Burst-12 chromatic PSF + DR1-matched excess 3" neighbor
                      (also serves as input to full_2col_corr using per-object
                       Burst-12 2-color corrected PSFs).
    """
    tile_idx, tile_info, pools, blend_excess_by_bin, pairs_per_bin_pop, seed_base = args
    rng = np.random.default_rng(seed_base + 1009 * tile_idx)
    px_scale = float(tile_info["pixel_scale"])
    sig_sky = float(tile_info["sigma_sky_adu"])
    fwhm_nom = float(tile_info["iqfinal"])
    t_nom = T_from_moffat_fwhm(fwhm_nom, PSF_BETA)

    psf_e1 = float(rng.normal(0.0, 0.016))
    psf_e2 = float(rng.normal(0.0, 0.016))
    psf_e_abs = math.hypot(psf_e1, psf_e2)
    if psf_e_abs > 0.06:
        psf_e1 *= 0.06 / psf_e_abs
        psf_e2 *= 0.06 / psf_e_abs
    psf_nom_obj = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_nom).shear(g1=psf_e1, g2=psf_e2)
    psf_nom_im = psf_nom_obj.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale, method="auto").array.astype(np.float32)
    psf_nom_im /= max(float(np.sum(psf_nom_im)), 1e-12)

    n_pairs_total = len(BINS) * 2 * pairs_per_bin_pop
    n_obj = 2 * n_pairs_total
    sky_stamps, sky_masks = extract_real_sky_stamps(tile_info, n_pairs_total, rng)

    # Pre-allocate 3 image arms x 3 shear arms (ns, 1p, 1m)
    arms_out: dict[str, dict[str, np.ndarray]] = {}
    for arm_k in ("morph_only", "morph_chrom", "full_crowded"):
        arms_out[arm_k] = {
            "im_ns": np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
            "im_1p": np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
            "im_1m": np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
            "mk_ns": np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool),
            "mk_1p": np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool),
            "mk_1m": np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool),
        }

    psf_corr_im = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    dx_sub = np.empty(n_obj, dtype=np.float64)
    dy_sub = np.empty(n_obj, dtype=np.float64)
    cen_x_dec = np.empty(n_obj, dtype=np.float64)
    cen_y_dec = np.empty(n_obj, dtype=np.float64)
    bin_id = np.empty(n_obj, dtype=np.int32)
    is_red = np.empty(n_obj, dtype=bool)
    obj_seeds = np.empty(n_obj, dtype=np.uint64)

    cen_nom = (STAMP_SIZE - 1) / 2.0
    reg_sig_pix = (RECIPE_B_RMS_MAS * 1e-3) / px_scale
    pair_cursor = 0
    obj_cursor = 0

    for b_idx, bname in enumerate(BINS):
        rms_after = BURST12_EMP_2COL_TOMO[bname]["rms_after"]
        d_blend_bin = float(blend_excess_by_bin[bname])  # red - blue excess 3" neighbor rate

        for pop_is_red in (True, False):
            pop_key = f"{bname}_{'red' if pop_is_red else 'blue'}"
            pl = pools[pop_key]
            m_pool = len(pl["hlr"])

            # Differential excess 3" neighbor probability matching Euclid DR1 north_h225
            p_extra_nbr = max(0.0, d_blend_bin) if pop_is_red else max(0.0, -d_blend_bin)

            for _ in range(pairs_per_bin_pop):
                src_i = int(rng.integers(0, m_pool))
                hlr_v = float(pl["hlr"][src_i])
                n_v = float(pl["sersic_n"][src_i])
                e_v = float(pl["e_abs"][src_i])
                snr_v = float(pl["snr"][src_i])
                gr_v = float(pl["gr"][src_i])
                ri_v = float(pl["ri"][src_i])

                # Chromatic PSF shift: predictable 2-color part + Burst-12 SED-structure residual
                dt_pred = float(compute_chromatic_psf_dt_over_t(np.array([gr_v]), np.array([ri_v]), tomo_bin=bname, corrected=False)[0])
                dt_resid = float(rng.normal(0.0, rms_after))
                dt_true = float(np.clip(dt_pred + dt_resid, -0.06, 0.06))
                dt_model_corr = float(np.clip(dt_pred, -0.06, 0.06))

                fwhm_true = moffat_fwhm_from_T(t_nom * (1.0 + dt_true), PSF_BETA)
                fwhm_corr = moffat_fwhm_from_T(t_nom * (1.0 + dt_model_corr), PSF_BETA)
                psf_true_obj = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_true).shear(g1=psf_e1, g2=psf_e2)
                psf_corr_obj = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_corr).shear(g1=psf_e1, g2=psf_e2)
                pim_corr = psf_corr_obj.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale, method="auto").array.astype(np.float32)
                pim_corr /= max(float(np.sum(pim_corr)), 1e-12)

                r_eff_pix = math.sqrt(max(hlr_v * hlr_v + 0.5 * t_nom, 0.04)) / px_scale
                flux_v = snr_v * sig_sky * math.sqrt(4.0 * math.pi * r_eff_pix * r_eff_pix)

                phi0 = float(rng.uniform(0.0, math.pi))
                ox = float(rng.uniform(-0.5, 0.5))
                oy = float(rng.uniform(-0.5, 0.5))
                jx = float(rng.normal(0.0, reg_sig_pix))
                jy = float(rng.normal(0.0, reg_sig_pix))

                bg = sky_stamps[pair_cursor].astype(np.float64)
                bmask = sky_masks[pair_cursor]
                pair_cursor += 1

                # Draw excess 3" neighbor once per 90-deg pair (co-sheared group member)
                has_nbr = bool(rng.random() < p_extra_nbr)
                if has_nbr:
                    nbr_sep = float(rng.uniform(0.95, 2.95))
                    nbr_ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    nbr_fr = float(rng.uniform(0.18, 0.80))
                    nbr_hlr = float(rng.uniform(0.18, 0.48))
                    nbr_n = float(rng.uniform(0.8, 3.0))
                    nbr_base = galsim.Sersic(n=nbr_n, half_light_radius=nbr_hlr, flux=flux_v * nbr_fr).shift(
                        nbr_sep * math.cos(nbr_ang), nbr_sep * math.sin(nbr_ang)
                    )
                else:
                    nbr_base = None

                for rot_i in range(2):
                    phi = phi0 + 0.5 * math.pi * rot_i
                    e1_int = e_v * math.cos(2.0 * phi)
                    e2_int = e_v * math.sin(2.0 * phi)
                    gal_int = galsim.Sersic(n=n_v, half_light_radius=hlr_v, flux=flux_v).shear(g1=e1_int, g2=e2_int)
                    nr_seed = int(rng.integers(1, 2**31 - 1))

                    for arm_s, g1_ext in (("ns", 0.0), ("1p", G_TRUE), ("1m", -G_TRUE)):
                        gal_sh = gal_int.shear(g1=g1_ext, g2=0.0) if g1_ext != 0.0 else gal_int
                        # 1) morph_only: nominal achromatic PSF
                        d_morph = galsim.Convolve(gal_sh, psf_nom_obj).drawImage(
                            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale,
                            offset=galsim.PositionD(ox, oy), method="auto",
                        ).array.astype(np.float64)
                        # 2) morph_chrom: true chromatic PSF
                        d_chrom = galsim.Convolve(gal_sh, psf_true_obj).drawImage(
                            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale,
                            offset=galsim.PositionD(ox, oy), method="auto",
                        ).array.astype(np.float64)
                        # 3) full_crowded: true chromatic PSF + excess 3" neighbor (if present)
                        if nbr_base is not None:
                            nbr_sh = nbr_base.shear(g1=g1_ext, g2=0.0) if g1_ext != 0.0 else nbr_base
                            d_nbr = galsim.Convolve(nbr_sh, psf_nom_obj).drawImage(
                                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale,
                                offset=galsim.PositionD(ox, oy), method="auto",
                            ).array.astype(np.float64)
                            d_full = d_chrom + d_nbr
                        else:
                            d_full = d_chrom

                        for arm_k, drawn in (
                            ("morph_only", d_morph),
                            ("morph_chrom", d_chrom),
                            ("full_crowded", d_full),
                        ):
                            comb = bg + drawn
                            um = build_uberseg_mask(comb, sig_sky, bmask, (cen_nom + oy, cen_nom + ox))
                            if np.any(um):
                                nr_rng = np.random.default_rng(nr_seed)
                                repl = nr_rng.normal(0.0, sig_sky, size=comb.shape)
                                comb = np.where(um, repl, comb)
                            arms_out[arm_k][f"im_{arm_s}"][obj_cursor] = comb.astype(np.float32)
                            arms_out[arm_k][f"mk_{arm_s}"][obj_cursor] = um

                    psf_corr_im[obj_cursor] = pim_corr
                    dx_sub[obj_cursor] = ox
                    dy_sub[obj_cursor] = oy
                    cen_x_dec[obj_cursor] = cen_nom + ox + jx
                    cen_y_dec[obj_cursor] = cen_nom + oy + jy
                    bin_id[obj_cursor] = b_idx
                    is_red[obj_cursor] = pop_is_red
                    obj_seeds[obj_cursor] = np.uint64(rng.integers(1, 2**62))
                    obj_cursor += 1

    return {
        "arms": arms_out,
        "psf_nom_im": psf_nom_im,
        "psf_corr_im": psf_corr_im,
        "dx_sub": dx_sub,
        "dy_sub": dy_sub,
        "cen_x_dec": cen_x_dec,
        "cen_y_dec": cen_y_dec,
        "bin_id": bin_id,
        "is_red": is_red,
        "obj_seeds": obj_seeds,
        "tile_id": np.full(n_obj, tile_idx, dtype=np.int64),
        "sig_sky": np.full(n_obj, sig_sky, dtype=np.float64),
        "px_scale": np.full(n_obj, px_scale, dtype=np.float64),
    }


def _measure_mcal_chunk(args: tuple) -> dict[str, np.ndarray]:
    """Run ngmix MetacalBootstrapper (mcal_0.707) with internal 1p/1m/2p/2m
    R_sel and R_gamma on a chunk across (ns, 1p, 1m).
    """
    im_ns, im_1p, im_1m, psfs, dx_sub, dy_sub, sig_sky, px_scale, seeds = args
    n_c = len(im_ns)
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
    boot_full = ngmix.metacal.MetacalBootstrapper(
        runner=runner, psf_runner=psf_runner, rng=rng,
        psf="gauss", types=["noshear", "1p", "1m", "2p", "2m"], step=0.01, fixnoise=True,
    )
    boot_ns = ngmix.metacal.MetacalBootstrapper(
        runner=runner, psf_runner=psf_runner, rng=rng,
        psf="gauss", types=["noshear"], step=0.01, fixnoise=True,
    )

    out: dict[str, np.ndarray] = {
        "e1_ns": np.full(n_c, np.nan, dtype=np.float64),
        "e2_ns": np.full(n_c, np.nan, dtype=np.float64),
        "e1_1p": np.full(n_c, np.nan, dtype=np.float64),
        "e1_1m": np.full(n_c, np.nan, dtype=np.float64),
        "sel_ns": np.zeros(n_c, dtype=bool),
        "sel_1p": np.zeros(n_c, dtype=bool),
        "sel_1m": np.zeros(n_c, dtype=bool),
        "r_gamma_ns": np.full(n_c, np.nan, dtype=np.float64),
        "sel_mcal_1p": np.zeros(n_c, dtype=bool),
        "sel_mcal_1m": np.zeros(n_c, dtype=bool),
        "sel_mcal_2p": np.zeros(n_c, dtype=bool),
        "sel_mcal_2m": np.zeros(n_c, dtype=bool),
    }

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    def _passes(rk: dict[str, Any], tpsf: float) -> bool:
        return bool(
            rk["flags"] == 0
            and tpsf > 0.0
            and rk["flux"] > 1e-3
            and rk["s2n"] > 10.0
            and (rk["T"] / tpsf) > 0.5
        )

    for i in range(n_c):
        sig = float(sig_sky[i])
        sc = float(px_scale[i])
        wgt = np.full((MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), 1.0 / (sig * sig), dtype=np.float64)
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        pim = psfs[i].astype(np.float64)

        for aname, im_full, do_full in (("ns", im_ns[i], True), ("1p", im_1p[i], False), ("1m", im_1m[i], False)):
            rng.seed(int(seeds[i]) & 0xFFFFFFFF)
            im = im_full[pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
            obs = ngmix.Observation(
                image=im, weight=wgt, jacobian=jac,
                psf=ngmix.Observation(image=pim, jacobian=p_jac),
            )
            try:
                res, obs_d = (boot_full if do_full else boot_ns).go(obs)
                rk = res["noshear"]
                tpsf = float(obs_d["noshear"].psf.meta["result"]["T"])
                if _passes(rk, tpsf):
                    out[f"sel_{aname}"][i] = True
                    out[f"e1_{aname}"][i] = float(rk["g"][0])
                    if aname == "ns":
                        out["e2_ns"][i] = float(rk["g"][1])
                if do_full:
                    if all(res[t]["flags"] == 0 for t in ("1p", "1m", "2p", "2m")):
                        r11 = (float(res["1p"]["g"][0]) - float(res["1m"]["g"][0])) / 0.02
                        r22 = (float(res["2p"]["g"][1]) - float(res["2m"]["g"][1])) / 0.02
                        out["r_gamma_ns"][i] = 0.5 * (r11 + r22)
                    for tname in ("1p", "1m", "2p", "2m"):
                        tp_t = float(obs_d[tname].psf.meta["result"]["T"])
                        if _passes(res[tname], tp_t):
                            out[f"sel_mcal_{tname}"][i] = True
            except Exception:
                continue
    return out


def run_mcal_all(
    im_ns: np.ndarray,
    im_1p: np.ndarray,
    im_1m: np.ndarray,
    psfs: np.ndarray,
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sig_sky: np.ndarray,
    px_scale: np.ndarray,
    seeds: np.ndarray,
    n_workers: int,
) -> dict[str, np.ndarray]:
    n_obj = len(im_ns)
    chunks = np.array_split(np.arange(n_obj), n_workers)
    tasks = [
        (im_ns[c], im_1p[c], im_1m[c], psfs[c], dx_sub[c], dy_sub[c], sig_sky[c], px_scale[c], seeds[c])
        for c in chunks if len(c) > 0
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        parts = list(ex.map(_measure_mcal_chunk, tasks))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def run_gs_batch(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    from genshear.api import Config as GsConfig, measure as gs_measure
    from genshear.interface import StampBatch
    from genshear.selection import Selection as GsSelection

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
        "r_shear": 0.5 * (np.asarray(est.R[:, 0, 0], dtype=np.float64) + np.asarray(est.R[:, 1, 1], dtype=np.float64)),
        "rw": 0.5 * (np.asarray(est.Rw[:, 0, 0], dtype=np.float64) + np.asarray(est.Rw[:, 1, 1], dtype=np.float64)),
    }


def run_gs_3arms(
    arm_imgs: dict[str, np.ndarray],
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sig_sky: np.ndarray,
    px_scale: np.ndarray,
    seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    r_ns = run_gs_batch(arm_imgs["im_ns"], arm_imgs["mk_ns"], psfs, cen_y, cen_x, sig_sky, px_scale, seeds)
    r_1p = run_gs_batch(arm_imgs["im_1p"], arm_imgs["mk_1p"], psfs, cen_y, cen_x, sig_sky, px_scale, seeds)
    r_1m = run_gs_batch(arm_imgs["im_1m"], arm_imgs["mk_1m"], psfs, cen_y, cen_x, sig_sky, px_scale, seeds)
    return {
        "e1_ns": r_ns["e1"],
        "e2_ns": r_ns["e2"],
        "e1_1p": r_1p["e1"],
        "e1_1m": r_1m["e1"],
        "w_ns": r_ns["w"],
        "w_1p": r_1p["w"],
        "w_1m": r_1m["w"],
        "r_shear_ns": r_ns["r_shear"],
        "rw_ns": r_ns["rw"],
    }


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------
def make_figures(summary: dict[str, Any]) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_path = FIG_DIR / "delta_burst30_dr1_red_blue_census_and_balrog_dm.png"
    fig2_path = FIG_DIR / "delta_burst30_ia_split_and_3x2pt_fisher_closure.png"

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 180,
    })

    # === Figure 1: DR1 Census + 20-Tile Balrog m_red/m_blue + 3-Way Decomposition ===
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    x = np.arange(len(BINS))
    cen = summary["dr1_census"]["by_bin"]

    # Panel (a): Euclid DR1 S1-S4 red/bulge fraction & blend/chromatic contrasts
    ax = axes[0]
    f_red_gi = [100.0 * cen[b]["f_red_gi"] for b in BINS]
    f_bulge = [100.0 * cen[b]["f_bulge_morph"] for b in BINS]
    bl_red = [100.0 * cen[b]["red_color"]["blend_rate_3arcsec"] for b in BINS]
    bl_blue = [100.0 * cen[b]["blue_color"]["blend_rate_3arcsec"] for b in BINS]
    ax.plot(x, f_red_gi, "o-", color="#d62728", lw=2.0, label="f_red (observed g−i)")
    ax.plot(x, f_bulge, "s--", color="#ff7f0e", lw=1.8, label="f_bulge (VIS n_S≥2)")
    ax.plot(x, bl_red, "^-", color="#8c1515", lw=1.6, alpha=0.85, label="Red 3″ neighbor rate")
    ax.plot(x, bl_blue, "v:", color="#1f77b4", lw=1.6, alpha=0.85, label="Blue 3″ neighbor rate")
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel("Fraction [%]")
    ax.set_title("(a) Euclid DR1 Wide North S1–S4 Census")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.25)

    # Panel (b): 20-Tile Real-Sky Balrog m_red vs m_blue across S1-S4 (full_uncorr)
    ax = axes[1]
    gs_u = summary["balrog"]["gs_0.4_smooth"]["full_uncorr"]["by_bin"]
    mc_u = summary["balrog"]["mcal_0.707"]["full_uncorr"]["by_bin"]
    ax.axhspan(-100 * UNIONS_M_BUDGET, 100 * UNIONS_M_BUDGET, color="#2ca02c", alpha=0.12, label="±0.3% UNIONS budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.errorbar(
        x - 0.16, [100 * gs_u[b]["m_red"] for b in BINS],
        yerr=[100 * (gs_u[b]["m_red_err"] or 0.0) for b in BINS],
        fmt="o-", color="#d62728", lw=1.8, capsize=3, label="gs_0.4_smooth Red",
    )
    ax.errorbar(
        x - 0.05, [100 * gs_u[b]["m_blue"] for b in BINS],
        yerr=[100 * (gs_u[b]["m_blue_err"] or 0.0) for b in BINS],
        fmt="o--", color="#1f77b4", lw=1.8, capsize=3, label="gs_0.4_smooth Blue",
    )
    ax.errorbar(
        x + 0.06, [100 * mc_u[b]["m_red"] for b in BINS],
        yerr=[100 * (mc_u[b]["m_red_err"] or 0.0) for b in BINS],
        fmt="s-", color="#8c1515", lw=1.4, alpha=0.8, capsize=3, label="mcal_0.707 Red",
    )
    ax.errorbar(
        x + 0.17, [100 * mc_u[b]["m_blue"] for b in BINS],
        yerr=[100 * (mc_u[b]["m_blue_err"] or 0.0) for b in BINS],
        fmt="s--", color="#17becf", lw=1.4, alpha=0.8, capsize=3, label="mcal_0.707 Blue",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel("Multiplicative Bias m [%]")
    ax.set_title("(b) 20-Tile Real-Sky Balrog m_red vs m_blue")
    ax.legend(frameon=False, loc="best", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel (c): 3-Way Physical Decomposition of Pooled Delta m_red-blue
    ax = axes[2]
    d_gs = summary["balrog"]["gs_0.4_smooth"]["decomposition"]["pooled"]
    d_mc = summary["balrog"]["mcal_0.707"]["decomposition"]["pooled"]
    comp_keys = [
        ("delta_m_morph", "delta_m_morph_err", "Morphology\n+ |e| tail"),
        ("delta_m_chrom_uncorr", "delta_m_chrom_uncorr_err", "Chrom. PSF\n(uncorr)"),
        ("delta_m_chrom_2col_resid", "delta_m_chrom_2col_resid_err", "Chrom. PSF\n(2-col corr)"),
        ("delta_m_blend", "delta_m_blend_err", "3″ Blend\ncontrast"),
        ("delta_m_total_uncorr", "delta_m_total_uncorr_err", "Total\n(uncorr)"),
        ("delta_m_total_2col_corr", "delta_m_total_2col_corr_err", "Total\n(2-col corr)"),
    ]
    xc = np.arange(len(comp_keys))
    w_bar = 0.34
    gs_vals = [100.0 * d_gs[k] for k, _, _ in comp_keys]
    gs_errs = [100.0 * (d_gs[e] or 0.0) for _, e, _ in comp_keys]
    mc_vals = [100.0 * d_mc[k] for k, _, _ in comp_keys]
    mc_errs = [100.0 * (d_mc[e] or 0.0) for _, e, _ in comp_keys]
    ax.axhspan(-100 * UNIONS_M_BUDGET, 100 * UNIONS_M_BUDGET, color="#2ca02c", alpha=0.12)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.bar(xc - w_bar / 2, gs_vals, width=w_bar, yerr=gs_errs, capsize=3, color="#1f77b4", alpha=0.85, label="gs_0.4_smooth")
    ax.bar(xc + w_bar / 2, mc_vals, width=w_bar, yerr=mc_errs, capsize=3, color="#d62728", alpha=0.85, label="mcal_0.707")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, _, lbl in comp_keys], fontsize=7.8)
    ax.set_ylabel("Differential Bias Δm_(red−blue) [%]")
    ax.set_title("(c) Physical Decomposition of Δm_(red−blue)")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # === Figure 2: Mock Red-vs-Blue IA Split Null Test & 3x2pt NLA/TATT Fisher ===
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    cosmo = summary["cosmology_closure"]
    cases = [
        ("gs_uncorr", "gs_0.4\n(uncorr)"),
        ("gs_2col_corr", "gs_0.4\n(2-col corr)"),
        ("mcal_uncorr", "mcal_0.707\n(uncorr)"),
        ("mcal_2col_corr", "mcal_0.707\n(2-col corr)"),
    ]
    xk = np.arange(len(cases))

    # Panel (a): Spurious Red-vs-Blue IA-Split Null Bias (|Delta S_8|/sigma & |Delta A_IA^blue|/sigma)
    ax = axes[0]
    ds8_rb = [abs(cosmo[k]["ia_split"]["spurious_delta_s8_red_minus_blue_over_sigma"]) for k, _ in cases]
    daia_b = [abs(cosmo[k]["ia_split"]["spurious_blue_a_ia_fixed_cosmo_over_sigma"]) for k, _ in cases]
    ax.axhline(UNIONS_S8_SIGMA_GATE, color="#2ca02c", lw=1.4, ls="--", label="0.25σ UNIONS gate")
    ax.axhline(1.0, color="#d62728", lw=1.0, ls=":", label="1.0σ false detection")
    ax.bar(xk - 0.18, ds8_rb, width=0.34, color="#1f77b4", alpha=0.88, label="|ΔS_8^(red−blue)| / σ")
    ax.bar(xk + 0.18, daia_b, width=0.34, color="#ff7f0e", alpha=0.88, label="|ΔA_IA^blue| / σ (fixed cosmo)")
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in cases], fontsize=8.2)
    ax.set_ylabel("Spurious Null-Test Bias [σ]")
    ax.set_title("(a) Red-vs-Blue IA-Split Null Test Bias")
    ax.legend(frameon=False, loc="best", fontsize=7.8)
    ax.grid(alpha=0.25, axis="y")

    # Panel (b): 5-bin frostz 3x2pt NLA vs TATT |Delta S_8| / sigma
    ax = axes[1]
    nla_s8 = [abs(cosmo[k]["fisher_3x2pt"]["NLA"]["combined"]["delta_s8_over_sigma"]) for k, _ in cases]
    tatt_s8 = [abs(cosmo[k]["fisher_3x2pt"]["TATT"]["combined"]["delta_s8_over_sigma"]) for k, _ in cases]
    ax.axhline(UNIONS_S8_SIGMA_GATE, color="#2ca02c", lw=1.4, ls="--", label="0.25σ UNIONS gate")
    ax.bar(xk - 0.18, nla_s8, width=0.34, color="#2ca02c", alpha=0.85, label="3×2pt NLA |ΔS_8|/σ")
    ax.bar(xk + 0.18, tatt_s8, width=0.34, color="#9467bd", alpha=0.85, label="3×2pt TATT |ΔS_8|/σ")
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in cases], fontsize=8.2)
    ax.set_ylabel("|ΔS_8| / σ(S_8)")
    ax.set_title("(b) 4,582.4 deg² 5-Bin 3×2pt S_8 Bias")
    ax.legend(frameon=False, loc="best", fontsize=8.0)
    ax.grid(alpha=0.25, axis="y")

    # Panel (c): 5-bin frostz 3x2pt NLA/TATT |Delta A_1| / sigma & TATT |Delta A_2| / sigma
    ax = axes[2]
    nla_a1 = [abs(cosmo[k]["fisher_3x2pt"]["NLA"]["combined"]["delta_a1_over_sigma"]) for k, _ in cases]
    tatt_a1 = [abs(cosmo[k]["fisher_3x2pt"]["TATT"]["combined"]["delta_a1_over_sigma"]) for k, _ in cases]
    tatt_a2 = [abs(cosmo[k]["fisher_3x2pt"]["TATT"]["combined"]["delta_a2_over_sigma"]) for k, _ in cases]
    ax.axhline(UNIONS_S8_SIGMA_GATE, color="#2ca02c", lw=1.4, ls="--", label="0.25σ gate")
    ax.bar(xk - 0.24, nla_a1, width=0.22, color="#2ca02c", alpha=0.85, label="NLA |ΔA_1|/σ")
    ax.bar(xk, tatt_a1, width=0.22, color="#9467bd", alpha=0.85, label="TATT |ΔA_1|/σ")
    ax.bar(xk + 0.24, tatt_a2, width=0.22, color="#e377c2", alpha=0.85, label="TATT |ΔA_2|/σ")
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in cases], fontsize=8.2)
    ax.set_ylabel("|ΔA_IA| / σ(A_IA)")
    ax.set_title("(c) 5-Bin 3×2pt NLA/TATT IA Parameter Bias")
    ax.legend(frameon=False, loc="best", fontsize=8.0)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [str(fig1_path), str(fig2_path)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Curiosity Delta Burst 30: Red vs Blue shear calibration & IA-split closure")
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--pairs-per-bin-pop", type=int, default=55)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--recompute-fisher-only", action="store_true", help="Reload Stage 1+2 from OUT_JSON and recompute Stage 3 + figures")
    args = parser.parse_args()

    t_start = time.time()
    if args.recompute_fisher_only:
        with open(OUT_JSON, "r", encoding="utf-8") as fh:
            prev = json.load(fh)
        census = prev["dr1_census"]
        balrog_out = prev["balrog"]
    else:
        rng = np.random.default_rng(SEED)

        # Stage 1: Euclid DR1 Wide North S1-S4 Census
        census, pools = run_dr1_red_blue_census(rng)
        blend_excess_by_bin = {
            b: float(census["by_bin"][b]["delta_red_minus_blue"]["delta_blend_rate_3arcsec"])
            for b in BINS
        }

        # Stage 2: 20-Tile Real-Sky 90-deg CRN Balrog
        tiles = select_diverse_unions_tiles(n_tiles=args.n_tiles)
        log(
            f"Selected {len(tiles)} diverse real UNIONS MegaCam tiles "
            f"(IQFINAL {tiles[0]['iqfinal']:.3f}-{tiles[-1]['iqfinal']:.3f} arcsec)."
        )
        n_obj_expected = len(tiles) * len(BINS) * 2 * args.pairs_per_bin_pop * 2
        log(f"Rendering {len(tiles)} tiles x {len(BINS)*2*args.pairs_per_bin_pop} pairs ({n_obj_expected:,} galaxies x 3 CRN arms)...")

        t_ren = time.time()
        tasks = [
            (ti, tinfo, pools, blend_excess_by_bin, args.pairs_per_bin_pop, SEED + 50000)
            for ti, tinfo in enumerate(tiles)
        ]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.n_workers, len(tiles)), mp_context=ctx) as ex:
            tile_results = list(ex.map(_render_tile_3arms, tasks))
        log(f"Rendered {len(tiles)} tiles in {time.time() - t_ren:.1f}s.")

        # Concatenate tile outputs
        bin_id = np.concatenate([r["bin_id"] for r in tile_results])
        is_red = np.concatenate([r["is_red"] for r in tile_results])
        tile_id = np.concatenate([r["tile_id"] for r in tile_results])
        dx_sub = np.concatenate([r["dx_sub"] for r in tile_results])
        dy_sub = np.concatenate([r["dy_sub"] for r in tile_results])
        cen_x = np.concatenate([r["cen_x_dec"] for r in tile_results])
        cen_y = np.concatenate([r["cen_y_dec"] for r in tile_results])
        sig_sky = np.concatenate([r["sig_sky"] for r in tile_results])
        px_scale = np.concatenate([r["px_scale"] for r in tile_results])
        seeds = np.concatenate([r["obj_seeds"] for r in tile_results])
        psf_nom = np.concatenate([np.broadcast_to(r["psf_nom_im"], (len(r["bin_id"]), PSF_SIZE, PSF_SIZE)).copy() for r in tile_results])
        psf_corr = np.concatenate([r["psf_corr_im"] for r in tile_results])

        arm_data: dict[str, dict[str, np.ndarray]] = {}
        for arm_k in ("morph_only", "morph_chrom", "full_crowded"):
            arm_data[arm_k] = {
                k: np.concatenate([r["arms"][arm_k][k] for r in tile_results])
                for k in ("im_ns", "im_1p", "im_1m", "mk_ns", "mk_1p", "mk_1m")
            }
        del tile_results

        arm_configs = [
            ("morph_only", "morph_only", psf_nom),
            ("morph_plus_chrom_uncorr", "morph_chrom", psf_nom),
            ("full_uncorr", "full_crowded", psf_nom),
            ("full_2col_corr", "full_crowded", psf_corr),
        ]

        # Run mcal_0.707 across all 4 arms BEFORE importing JAX/genshear
        balrog_out: dict[str, Any] = {
            "n_tiles": len(tiles),
            "n_galaxies_total": int(len(bin_id)),
            "n_red_total": int(np.sum(is_red)),
            "n_blue_total": int(np.sum(~is_red)),
            "tiles": [{"tile_id": t["tile_id"], "iqfinal": t["iqfinal"], "sigma_sky_adu": t["sigma_sky_adu"]} for t in tiles],
            "gs_0.4_smooth": {},
            "mcal_0.707": {},
        }

        def _summarize_estimator_arm(meas: dict[str, np.ndarray], est_name: str) -> dict[str, Any]:
            full_d = dict(meas)
            full_d["is_red"] = is_red
            full_d["tile_id"] = tile_id
            pooled = compute_differential_red_blue_calibration(full_d, estimator=est_name, g_step=G_TRUE)
            by_bin: dict[str, Any] = {}
            for b_idx, bname in enumerate(BINS):
                mb = bin_id == b_idx
                sub_d = {k: v[mb] for k, v in full_d.items()}
                by_bin[bname] = compute_differential_red_blue_calibration(sub_d, estimator=est_name, g_step=G_TRUE)
            return {"pooled": pooled, "by_bin": by_bin}

        t_mc = time.time()
        log(f"Running ngmix mcal_0.707 across 4 paired CRN arms on {len(bin_id):,} galaxies...")
        for label, img_key, psf_arr in arm_configs:
            t0 = time.time()
            mc_meas = run_mcal_all(
                arm_data[img_key]["im_ns"], arm_data[img_key]["im_1p"], arm_data[img_key]["im_1m"],
                psf_arr, dx_sub, dy_sub, sig_sky, px_scale, seeds, args.n_workers,
            )
            res = _summarize_estimator_arm(mc_meas, "mcal_0.707")
            balrog_out["mcal_0.707"][label] = res
            p = res["pooled"]
            log(
                f"  mcal_0.707 [{label:23s}] ({time.time()-t0:.1f}s): "
                f"m_red={100*p['m_red']:+.2f}±{100*p['m_red_err']:.2f}%, "
                f"m_blue={100*p['m_blue']:+.2f}±{100*p['m_blue_err']:.2f}%, "
                f"Dm={100*p['delta_m_red_blue']:+.2f}±{100*p['delta_m_red_blue_err']:.2f}%"
            )
        log(f"All mcal_0.707 arms finished in {time.time() - t_mc:.1f}s.")

        t_gs = time.time()
        log(f"Running decoupled genshear gs_0.4_smooth across 4 paired CRN arms on {len(bin_id):,} galaxies...")
        for label, img_key, psf_arr in arm_configs:
            t0 = time.time()
            gs_meas = run_gs_3arms(arm_data[img_key], psf_arr, cen_y, cen_x, sig_sky, px_scale, seeds)
            res = _summarize_estimator_arm(gs_meas, "gs_0.4_smooth")
            balrog_out["gs_0.4_smooth"][label] = res
            p = res["pooled"]
            log(
                f"  gs_0.4_sm  [{label:23s}] ({time.time()-t0:.1f}s): "
                f"m_red={100*p['m_red']:+.2f}±{100*p['m_red_err']:.2f}%, "
                f"m_blue={100*p['m_blue']:+.2f}±{100*p['m_blue_err']:.2f}%, "
                f"Dm={100*p['delta_m_red_blue']:+.2f}±{100*p['delta_m_red_blue_err']:.2f}%"
            )
        log(f"All gs_0.4_smooth arms finished in {time.time() - t_gs:.1f}s.")

        # Exact 3-way CRN decomposition per bin and pooled
        for est_name in ("gs_0.4_smooth", "mcal_0.707"):
            eb = balrog_out[est_name]
            eb["decomposition"] = {
                "pooled": decompose_delta_m_mechanisms(
                    morph_only=eb["morph_only"]["pooled"],
                    morph_plus_chrom_uncorr=eb["morph_plus_chrom_uncorr"]["pooled"],
                    full_uncorr=eb["full_uncorr"]["pooled"],
                    full_2col_corr=eb["full_2col_corr"]["pooled"],
                ),
                "by_bin": {
                    b: decompose_delta_m_mechanisms(
                        morph_only=eb["morph_only"]["by_bin"][b],
                        morph_plus_chrom_uncorr=eb["morph_plus_chrom_uncorr"]["by_bin"][b],
                        full_uncorr=eb["full_uncorr"]["by_bin"][b],
                        full_2col_corr=eb["full_2col_corr"]["by_bin"][b],
                    )
                    for b in BINS
                },
            }

    # Stage 3: Mock Red-vs-Blue IA Split & 4,582.4 deg^2 5-Bin frostz 3x2pt NLA/TATT Fisher
    f_red_bins = [float(census["by_bin"][b]["f_red_gi"]) for b in BINS]
    cosmo_closure: dict[str, Any] = {}
    for key, est_name, arm_name in (
        ("gs_uncorr", "gs_0.4_smooth", "full_uncorr"),
        ("gs_2col_corr", "gs_0.4_smooth", "full_2col_corr"),
        ("mcal_uncorr", "mcal_0.707", "full_uncorr"),
        ("mcal_2col_corr", "mcal_0.707", "full_2col_corr"),
    ):
        bb = balrog_out[est_name][arm_name]["by_bin"]
        dm_bins = [float(bb[b]["delta_m_red_blue"]) for b in BINS]
        se_r = [float(bb[b]["sigma_e_red"]) for b in BINS]
        se_b = [float(bb[b]["sigma_e_blue"]) for b in BINS]
        se_all = [float(bb[b]["sigma_e_all"]) for b in BINS]

        ia_res = propagate_red_blue_ia_split_bias(
            dm_bins, f_red_bins, sigma_e_red=se_r, sigma_e_blue=se_b,
        )
        f3_res = compute_3x2pt_nla_tatt_fisher_bias(
            dm_bins, f_red_bins, sigma_e_sources=se_all,
        )
        cosmo_closure[key] = {
            "ia_split": ia_res,
            "fisher_3x2pt": f3_res,
        }
        log(
            f"  Cosmo [{key:14s}]: IA-split |DS8_rb|/s={abs(ia_res['spurious_delta_s8_red_minus_blue_over_sigma']):.3f}, "
            f"|DA_IA^blue|/s={abs(ia_res['spurious_blue_a_ia_fixed_cosmo_over_sigma']):.3f} | "
            f"3x2pt NLA |DS8|/s={abs(f3_res['NLA']['combined']['delta_s8_over_sigma']):.3f}, "
            f"TATT |DS8|/s={abs(f3_res['TATT']['combined']['delta_s8_over_sigma']):.3f}"
        )

    # Verdict
    gs_corr_3x2 = max(
        abs(cosmo_closure["gs_2col_corr"]["fisher_3x2pt"]["NLA"]["combined"]["delta_s8_over_sigma"]),
        abs(cosmo_closure["gs_2col_corr"]["fisher_3x2pt"]["TATT"]["combined"]["delta_s8_over_sigma"]),
    )
    gs_corr_ia = max(
        abs(cosmo_closure["gs_2col_corr"]["ia_split"]["spurious_delta_s8_red_minus_blue_over_sigma"]),
        abs(cosmo_closure["gs_2col_corr"]["ia_split"]["spurious_blue_a_ia_fixed_cosmo_over_sigma"]),
    )
    verdict = {
        "full_sample_3x2pt_requires_color_split_m_for_gs_2col_corr": bool(gs_corr_3x2 >= UNIONS_S8_SIGMA_GATE),
        "red_blue_ia_split_null_test_requires_color_split_m_for_gs_2col_corr": bool(gs_corr_ia >= UNIONS_S8_SIGMA_GATE),
        "gs_2col_corr_max_3x2pt_s8_sigma": float(gs_corr_3x2),
        "gs_2col_corr_max_ia_split_sigma": float(gs_corr_ia),
    }

    summary = {
        "meta": {
            "burst": "delta_burst30",
            "euclid_dr1_only": True,
            "blinding_wall": "DR1_MORPH_UNIONS_GAAP_COLORS_REAL_SKY_BALROG_MOCK_FISHER_ZERO_REAL_SHEAR",
            "elapsed_sec": float(time.time() - t_start),
        },
        "dr1_census": census,
        "balrog": balrog_out,
        "cosmology_closure": cosmo_closure,
        "verdict": verdict,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(sanitize_json(summary), fh, indent=2)
    log(f"Wrote strict JSON summary to {OUT_JSON}")

    figs = make_figures(summary)
    log(f"Generated figures: {figs}")
    log(f"Burst 30 complete in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
