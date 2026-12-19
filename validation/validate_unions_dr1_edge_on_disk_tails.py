#!/usr/bin/env python3
"""Curiosity Delta Burst 27: Euclid DR1 edge-on disk / high-ellipticity tails,
non-Gaussian shape noise, and outlier-clipping selection bias in UNIONS v2.2+
decoupled genshear (gs_0.4_smooth) vs ngmix Metacalibration
(mcal_0.707).

STRICT HARD BLINDING WALL & EUCLID DR1 DIRECTIVE:
- Euclid DR1 Wide North MER+Morphology (north_h225, ~184 deg^2) ONLY.
  ZERO Euclid Q1 data or references.
- When cross-matching UNIONS v2.0.0 source positions to Euclid DR1 to assign
  tomographic bins S1-S4, ONLY astrometric coordinates, tomographic bin ID,
  lensing weight, SNR, and size ratio are loaded. ZERO real UNIONS galaxy
  shear columns (e1, e2, g1, g2, R11, R22) are ever read or touched.
- All shear measurements are strictly synthetic Euclid DR1 galaxy profiles
  injected onto real UNIONS CFIS MegaCam sky tiles (Balrog) with 90-deg CRN,
  noise-replaced uberseg, and decoupled static-galaxy Recipe B centroids.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
import multiprocessing as mp
import os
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

from narcissus.observe.edge_on_tail_forensics import (
    UNIONS_C_BUDGET,
    UNIONS_M_BUDGET,
    compute_paired_crn_tail_metrics,
    compute_unions_fisher_s8_fom_and_bias,
    dr1_sersic_to_ellipticity_and_size,
    evaluate_clipping_and_weight_sweep,
    shape_noise_kurtosis_covariance_impact,
    summarize_dr1_ellipticity_tail,
)

DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
V2_CAL_BASE = Path("/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs/calibrated")
TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/burst27_dr1_edge_on_tail_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
ZP_CFIS = 30.0
G_TRUE = 0.02
RECIPE_B_RMS_MAS = 1.40  # River 1 Wave 18 static-galaxy Recipe B residual scatter
BINS = ("S1", "S2", "S3", "S4")
PARENT_DENSITY_PER_BIN = (1.30, 1.55, 1.65, 1.95)
STRATA_NAMES = (
    "low_e",
    "mid_e",
    "high_e_all",
    "edge_on_disk",
    "round_bulge",
    "irregular_clumpy",
)
SEED = 2026121827


def log(*args: object) -> None:
    print(f"[burst27 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf and numpy scalars for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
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
# Stage 1: Euclid DR1 Wide North (north_h225, ~184 deg^2) Tail Census
# ---------------------------------------------------------------------------
def run_dr1_tail_census(
    rng: np.random.Generator,
    n_pool_per_stratum: int = 12000,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Measure exact tomographic S1-S4 Euclid DR1 intrinsic ellipticity &
    morphology tail census and draw stratified empirical morphology pools.
    """
    t0 = time.time()
    files = sorted(glob.glob(str(DR1_NORTH_H225_DIR / "dr1_*.fits")))
    if not files:
        raise FileNotFoundError(f"No DR1 FITS files found in {DR1_NORTH_H225_DIR}")
    log(f"Stage 1: Loading {len(files)} Euclid DR1 Wide North (north_h225) FITS tiles...")

    dr1_cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_extended_flag",
        "m_spurious_flag",
        "m_ellipticity",
        "mo_sersic_sersic_vis_index",
        "mo_sersic_sersic_vis_radius",
        "mo_sersic_sersic_vis_axis_ratio",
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

    # Clean extended Euclid DR1 galaxy sample (exclude spurious & point sources)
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
    mer_e = dr1["m_ellipticity"][clean_dr1].astype(np.float64)

    # Footprint mask at nside=256
    nside = 256
    hpix_e = hp.ang2pix(nside, ra_e, dec_e, lonlat=True)
    cov_mask = np.bincount(hpix_e, minlength=hp.nside2npix(nside)) >= 80
    area_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside, degrees=True))
    log(f"Loaded {n_dr1_raw:,} DR1 sources ({len(ra_e):,} clean galaxies) over {area_deg2:.2f} deg^2.")

    # Cross-match UNIONS v2.0.0 source POSITIONS & TOM_BIN_ID ONLY (ZERO shear columns!)
    covered_256 = np.flatnonzero(cov_mask)
    ra256, dec256 = hp.pix2ang(nside, covered_256, lonlat=True)
    pix5 = np.unique(hp.ang2pix(2**5, ra256, dec256, nest=True, lonlat=True))

    # STRICT BLINDING WALL: only astrometry, weight, bin ID, SNR, size ratio
    blind_cols = ["RA", "Dec", "w_des", "TOM_BIN_ID", "SNR", "SIZE_RATIO"]
    chunks: dict[str, list[np.ndarray]] = {c: [] for c in blind_cols}
    for p in pix5:
        fp = V2_CAL_BASE / f"dataset/Norder=5/Dir={(p // 10000) * 10000}/Npix={p}.parquet"
        if not fp.exists():
            continue
        tbl = pq.read_table(fp, columns=blind_cols)
        ra_c = tbl["RA"].to_numpy(zero_copy_only=False)
        dec_c = tbl["Dec"].to_numpy(zero_copy_only=False)
        m = cov_mask[hp.ang2pix(nside, ra_c, dec_c, lonlat=True)]
        if not np.any(m):
            continue
        for c in blind_cols:
            chunks[c].append(tbl[c].to_numpy(zero_copy_only=False)[m])
    cal = {c: np.concatenate(chunks[c]) for c in blind_cols}
    n_cal = len(cal["RA"])
    log(f"Loaded {n_cal:,} UNIONS S1-S4 positions (ZERO shear columns) in DR1 north_h225 footprint.")

    # 3D cKDTree cross-match within 0.75 arcsec
    tree = cKDTree(radec_to_unit_xyz(ra_e, dec_e))
    chord_max = 2.0 * math.sin(math.radians(0.75 / 3600.0) / 2.0)
    dist, idx = tree.query(radec_to_unit_xyz(cal["RA"], cal["Dec"]), k=1, distance_upper_bound=chord_max, workers=8)
    matched = np.isfinite(dist) & (idx < len(ra_e))
    idx_safe = np.where(matched, idx, 0)

    e_abs = np.where(matched, morph["e_abs"][idx_safe], np.nan)
    sersic_n = np.where(matched, morph["sersic_n"][idx_safe], np.nan)
    hlr_circ = np.where(matched, morph["hlr_circ_arcsec"][idx_safe], np.nan)
    mer_m = np.where(matched, mer_e[idx_safe], np.nan)
    valid_morph = matched & morph["valid"][idx_safe]

    tomo = cal["TOM_BIN_ID"].astype(np.int32)
    w_des = cal["w_des"].astype(np.float64)
    snr_u = cal["SNR"].astype(np.float64)

    # Compute exact tomographic S1-S4 and pooled census
    census: dict[str, Any] = {
        "dr1_source": "Euclid DR1 Wide North north_h225 (12 FITS tiles, ZERO Q1)",
        "area_deg2": area_deg2,
        "n_dr1_raw": int(n_dr1_raw),
        "n_dr1_clean_gal": int(len(ra_e)),
        "n_unions_in_footprint": int(n_cal),
        "n_matched_total": int(np.sum(matched)),
        "n_matched_valid_morph": int(np.sum(valid_morph)),
        "match_rate": float(np.mean(matched)),
        "valid_morph_rate": float(np.mean(valid_morph)),
        "by_bin": {},
    }
    in_s14 = (tomo >= 1) & (tomo <= 4) & valid_morph
    census["S1_S4_pooled"] = summarize_dr1_ellipticity_tail(
        e_abs[in_s14], sersic_n[in_s14], hlr_circ[in_s14], weights=w_des[in_s14], mer_ellipticity=mer_m[in_s14]
    )
    # Histogram of P(|e|) in 20 bins from 0 to 1 for plotting
    hist_edges = np.linspace(0.0, 1.0, 21)
    census["e_abs_hist_edges"] = hist_edges.tolist()
    census["e_abs_hist_density"] = {}
    for b_idx, bname in enumerate(BINS, start=1):
        mb = (tomo == b_idx) & valid_morph
        census["by_bin"][bname] = summarize_dr1_ellipticity_tail(
            e_abs[mb], sersic_n[mb], hlr_circ[mb], weights=w_des[mb], mer_ellipticity=mer_m[mb]
        )
        h, _ = np.histogram(e_abs[mb], bins=hist_edges, weights=w_des[mb], density=True)
        census["e_abs_hist_density"][bname] = h.tolist()

    # Build stratified empirical pools for Stage 2 Balrog injection
    e_mer_g = np.where(np.isfinite(mer_m) & (mer_m >= 0.0) & (mer_m < 1.0), mer_m / np.maximum(2.0 - mer_m, 1e-6), np.nan)
    mer_mismatch = np.isfinite(e_mer_g) & (np.abs(e_mer_g - e_abs) > 0.15)

    def _draw_pool(mask: np.ndarray, size: int) -> dict[str, np.ndarray]:
        ok_idx = np.flatnonzero(mask & np.isfinite(snr_u) & (snr_u > 8.0) & (snr_u < 200.0))
        if len(ok_idx) < 20:
            ok_idx = np.flatnonzero(mask)
        take = rng.choice(ok_idx, size=size, replace=len(ok_idx) < size)
        return {
            "hlr": np.clip(hlr_circ[take], 0.08, 1.80).astype(np.float64),
            "sersic_n": np.clip(sersic_n[take], 0.50, 4.50).astype(np.float64),
            "e_abs": np.clip(e_abs[take], 0.005, 0.94).astype(np.float64),
            "snr": np.clip(snr_u[take], 10.0, 120.0).astype(np.float64),
        }

    pools: dict[str, dict[str, np.ndarray]] = {
        "low_e": _draw_pool(in_s14 & (e_abs < 0.5), n_pool_per_stratum),
        "mid_e": _draw_pool(in_s14 & (e_abs >= 0.5) & (e_abs < 0.7), n_pool_per_stratum),
        "high_e_all": _draw_pool(in_s14 & (e_abs >= 0.7), n_pool_per_stratum),
        "edge_on_disk": _draw_pool(in_s14 & (sersic_n < 1.5) & (e_abs >= 0.7), n_pool_per_stratum),
        "round_bulge": _draw_pool(in_s14 & (sersic_n >= 2.5) & (e_abs < 0.3), n_pool_per_stratum),
        "irregular_clumpy": _draw_pool(in_s14 & ((sersic_n < 0.8) | mer_mismatch), n_pool_per_stratum),
    }
    for b_idx, bname in enumerate(BINS, start=1):
        pools[bname] = _draw_pool((tomo == b_idx) & valid_morph, n_pool_per_stratum)

    census["elapsed_sec"] = float(time.time() - t0)
    p = census["S1_S4_pooled"]
    log(
        f"Stage 1 done in {census['elapsed_sec']:.1f}s: N_valid={p['n']:,}, "
        f"sigma_e_int={p['sigma_e_intrinsic']:.4f}, kurt_int={p['kurtosis_excess_intrinsic']:+.3f}, "
        f"f(|e|>0.7)={100*p['f_e_gt_0p7']:.2f}%, f(edge-on disk)={100*p['f_edge_on_disk']:.2f}%."
    )
    return census, pools


# ---------------------------------------------------------------------------
# Stage 2: Paired 90-deg CRN Real-Sky UNIONS Balrog Stress Test
# ---------------------------------------------------------------------------
def moffat_fwhm_from_T(T: float, beta: float = PSF_BETA) -> float:
    alpha = math.sqrt(max(T, 1e-6) * (beta - 2.0) / 2.0)
    return float(2.0 * alpha * math.sqrt(2.0 ** (1.0 / beta) - 1.0))


def T_from_moffat_fwhm(fwhm: float, beta: float = PSF_BETA) -> float:
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return float(2.0 * alpha * alpha / max(beta - 2.0, 1e-6))


def select_diverse_unions_tiles(n_tiles: int = 16, min_yyy: int = 292) -> list[dict[str, Any]]:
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
    # Uberseg Voronoi partition: mask pixels closer to any neighbor than to central object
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
            # Reject stamps sitting directly on a bright saturated star core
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


def _render_tile_worker(args: tuple) -> dict[str, Any]:
    (
        tile_idx,
        tile_info,
        group_specs,
        seed_base,
    ) = args
    rng = np.random.default_rng(seed_base + 1009 * tile_idx)
    px_scale = float(tile_info["pixel_scale"])
    sig_sky = float(tile_info["sigma_sky_adu"])
    fwhm_nom = float(tile_info["iqfinal"])
    t_nom = T_from_moffat_fwhm(fwhm_nom, PSF_BETA)

    # Realistic MegaCam tile PSF ellipticity (~0.022 RMS)
    psf_e1 = float(rng.normal(0.0, 0.016))
    psf_e2 = float(rng.normal(0.0, 0.016))
    psf_e_abs = math.hypot(psf_e1, psf_e2)
    if psf_e_abs > 0.06:
        psf_e1 *= 0.06 / psf_e_abs
        psf_e2 *= 0.06 / psf_e_abs
    psf_obj = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_nom).shear(g1=psf_e1, g2=psf_e2)
    psf_im = psf_obj.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale, method="auto").array.astype(np.float32)
    psf_im /= max(float(np.sum(psf_im)), 1e-12)

    n_pairs_total = sum(int(sp["n_pairs"]) for sp in group_specs)
    n_obj = 2 * n_pairs_total
    sky_stamps, sky_masks = extract_real_sky_stamps(tile_info, n_pairs_total, rng)

    im_ns = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    im_1p = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    im_1m = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mk_ns = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_1p = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    mk_1m = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)

    dx_sub = np.empty(n_obj, dtype=np.float64)
    dy_sub = np.empty(n_obj, dtype=np.float64)
    cen_x_dec = np.empty(n_obj, dtype=np.float64)
    cen_y_dec = np.empty(n_obj, dtype=np.float64)
    group_id = np.empty(n_obj, dtype=np.int32)
    e_true = np.empty(n_obj, dtype=np.float64)
    n_true = np.empty(n_obj, dtype=np.float64)
    hlr_true = np.empty(n_obj, dtype=np.float64)
    snr_true = np.empty(n_obj, dtype=np.float64)
    obj_seeds = np.empty(n_obj, dtype=np.uint64)

    cen_nom = (STAMP_SIZE - 1) / 2.0
    reg_sig_pix = (RECIPE_B_RMS_MAS * 1e-3) / px_scale
    pair_cursor = 0
    obj_cursor = 0

    for g_idx, sp in enumerate(group_specs):
        n_pairs = int(sp["n_pairs"])
        is_irregular = bool(sp["is_irregular"])
        hlr_arr = sp["hlr"]
        n_arr = sp["sersic_n"]
        e_arr = sp["e_abs"]
        snr_arr = sp["snr"]
        m_pool = len(hlr_arr)

        for p_i in range(n_pairs):
            src_i = int(rng.integers(0, m_pool))
            hlr_v = float(hlr_arr[src_i])
            n_v = float(n_arr[src_i])
            e_v = float(e_arr[src_i])
            snr_v = float(snr_arr[src_i])

            # Flux scaled to achieve target SNR given tile sky noise and convolved size
            r_eff_pix = math.sqrt(max(hlr_v * hlr_v + 0.5 * t_nom, 0.04)) / px_scale
            flux_v = snr_v * sig_sky * math.sqrt(4.0 * math.pi * r_eff_pix * r_eff_pix)

            phi0 = float(rng.uniform(0.0, math.pi))
            ox = float(rng.uniform(-0.5, 0.5))
            oy = float(rng.uniform(-0.5, 0.5))
            # Decoupled static-galaxy Recipe B centroid jitter (1.40 mas RMS from Wave 18)
            jx = float(rng.normal(0.0, reg_sig_pix))
            jy = float(rng.normal(0.0, reg_sig_pix))

            bg = sky_stamps[pair_cursor].astype(np.float64)
            bmask = sky_masks[pair_cursor]
            pair_cursor += 1

            # Generate knot offsets once per pair so 90-deg partner is exact 90-deg rotation
            if is_irregular:
                knot_r = rng.uniform(0.45, 1.15, size=3) * hlr_v
                knot_ang = rng.uniform(0.0, 2.0 * math.pi, size=3)
                knot_f = rng.dirichlet([1.5, 1.5, 1.5]) * 0.30
                knot_sig = rng.uniform(0.12, 0.28, size=3) * hlr_v

            for rot_i in range(2):
                phi = phi0 + 0.5 * math.pi * rot_i
                e1_int = e_v * math.cos(2.0 * phi)
                e2_int = e_v * math.sin(2.0 * phi)
                base_gal = galsim.Sersic(
                    n=n_v,
                    half_light_radius=hlr_v,
                    flux=flux_v * (0.70 if is_irregular else 1.0),
                    ).shear(g1=e1_int, g2=e2_int)

                if is_irregular:
                    comps = [base_gal]
                    for k_i in range(3):
                        ang_k = knot_ang[k_i] + 0.5 * math.pi * rot_i
                        kx = float(knot_r[k_i] * math.cos(ang_k))
                        ky = float(knot_r[k_i] * math.sin(ang_k))
                        comps.append(
                            galsim.Gaussian(sigma=float(knot_sig[k_i]), flux=float(flux_v * knot_f[k_i])).shift(kx, ky)
                        )
                    gal_int = galsim.Add(comps)
                else:
                    gal_int = base_gal

                # Noise-replacement RNG shared across arms (exact CRN)
                nr_seed = int(rng.integers(1, 2**31 - 1))
                for arm_name, g1_ext, im_dst, mk_dst in (
                    ("ns", 0.0, im_ns, mk_ns),
                    ("1p", G_TRUE, im_1p, mk_1p),
                    ("1m", -G_TRUE, im_1m, mk_1m),
                ):
                    gal_sh = gal_int.shear(g1=g1_ext, g2=0.0) if g1_ext != 0.0 else gal_int
                    conv = galsim.Convolve(gal_sh, psf_obj)
                    drawn = conv.drawImage(
                        nx=STAMP_SIZE,
                        ny=STAMP_SIZE,
                        scale=px_scale,
                        offset=galsim.PositionD(ox, oy),
                        method="auto",
                    ).array.astype(np.float64)
                    comb = bg + drawn
                    um = build_uberseg_mask(comb, sig_sky, bmask, (cen_nom + oy, cen_nom + ox))
                    # Noise-replaced uberseg (identical to River 1 Wave 9-18)
                    if np.any(um):
                        nr_rng = np.random.default_rng(nr_seed)
                        repl = nr_rng.normal(0.0, sig_sky, size=comb.shape)
                        comb = np.where(um, repl, comb)
                    im_dst[obj_cursor] = comb.astype(np.float32)
                    mk_dst[obj_cursor] = um

                dx_sub[obj_cursor] = ox
                dy_sub[obj_cursor] = oy
                cen_x_dec[obj_cursor] = cen_nom + ox + jx
                cen_y_dec[obj_cursor] = cen_nom + oy + jy
                group_id[obj_cursor] = g_idx
                e_true[obj_cursor] = e_v
                n_true[obj_cursor] = n_v
                hlr_true[obj_cursor] = hlr_v
                snr_true[obj_cursor] = snr_v
                obj_seeds[obj_cursor] = np.uint64(rng.integers(1, 2**62))
                obj_cursor += 1

    return {
        "im_ns": im_ns,
        "im_1p": im_1p,
        "im_1m": im_1m,
        "mk_ns": mk_ns,
        "mk_1p": mk_1p,
        "mk_1m": mk_1m,
        "psf_im": psf_im,
        "dx_sub": dx_sub,
        "dy_sub": dy_sub,
        "cen_x_dec": cen_x_dec,
        "cen_y_dec": cen_y_dec,
        "group_id": group_id,
        "e_true": e_true,
        "n_true": n_true,
        "hlr_true": hlr_true,
        "snr_true": snr_true,
        "obj_seeds": obj_seeds,
        "sig_sky": np.full(n_obj, sig_sky, dtype=np.float64),
        "px_scale": np.full(n_obj, px_scale, dtype=np.float64),
    }


def _measure_mcal_chunk(args: tuple) -> dict[str, np.ndarray]:
    """Run ngmix MetacalBootstrapper (mcal_0.707) on a chunk across (ns, 1p, 1m)."""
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

    out: dict[str, np.ndarray] = {}
    for arm in ("ns", "1p", "1m"):
        out[f"e1_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"e2_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"s2n_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"t_ratio_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"det_{arm}"] = np.zeros(n_c, dtype=bool)
    out["r_gamma_ns"] = np.full(n_c, np.nan, dtype=np.float64)

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        sig = float(sig_sky[i])
        sc = float(px_scale[i])
        wgt = np.full((MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), 1.0 / (sig * sig), dtype=np.float64)
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        pim = psfs[i].astype(np.float64)

        for aname, im_full, do_full in (
            ("ns", im_ns[i], True),
            ("1p", im_1p[i], False),
            ("1m", im_1m[i], False),
        ):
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
                if rk["flags"] == 0 and tpsf > 0 and rk["flux"] > 1e-3 and rk["s2n"] > 1.0 and rk["T"] > 0.0:
                    out[f"det_{aname}"][i] = True
                    out[f"e1_{aname}"][i] = float(rk["g"][0])
                    out[f"e2_{aname}"][i] = float(rk["g"][1])
                    out[f"s2n_{aname}"][i] = float(rk["s2n"])
                    out[f"t_ratio_{aname}"][i] = float(rk["T"] / tpsf)
                if do_full:
                    if all(res[t]["flags"] == 0 for t in ("1p", "1m", "2p", "2m")):
                        r11 = (float(res["1p"]["g"][0]) - float(res["1m"]["g"][0])) / 0.02
                        r22 = (float(res["2p"]["g"][1]) - float(res["2m"]["g"][1])) / 0.02
                        out["r_gamma_ns"][i] = 0.5 * (r11 + r22)
            except Exception:
                continue
    return out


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
    """Run genshear Moments gs_0.4_smooth (imported lazily after spawn pools finish)."""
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
        "R_shear": 0.5 * (np.asarray(est.R[:, 0, 0], dtype=np.float64) + np.asarray(est.R[:, 1, 1], dtype=np.float64)),
        "Rw": 0.5 * (np.asarray(est.Rw[:, 0, 0], dtype=np.float64) + np.asarray(est.Rw[:, 1, 1], dtype=np.float64)),
        "flags": np.asarray(est.flags, dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------
def make_figures(summary: dict[str, Any]) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_path = FIG_DIR / "burst27_dr1_edge_on_tail_census_and_strata.png"
    fig2_path = FIG_DIR / "burst27_clipping_bias_kurtosis_and_fisher.png"

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 180,
    })

    # --- Figure 1: Euclid DR1 S1-S4 Tail Census + Stratified Balrog m & R_shear ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    census = summary["dr1_census"]
    edges = np.asarray(census["e_abs_hist_edges"], dtype=np.float64)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    colors_bin = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    ax = axes[0]
    for bname, col in zip(BINS, colors_bin):
        dens = np.asarray(census["e_abs_hist_density"][bname], dtype=np.float64)
        binfo = census["by_bin"][bname]
        ax.plot(
            ctrs, dens, lw=2.0, color=col,
            label=f"{bname} (f>0.7={100*binfo['f_e_gt_0p7']:.1f}%, κ={binfo['kurtosis_excess_intrinsic']:+.2f})",
        )
    ax.axvspan(0.7, 1.0, color="#d62728", alpha=0.10, label="Edge-on tail (|e|>0.7)")
    ax.set_xlabel("Euclid DR1 Intrinsic |e| = (1−q)/(1+q)")
    ax.set_ylabel("Weighted Probability Density")
    ax.set_title("(a) Euclid DR1 Wide North S1–S4 P(|e|)")
    ax.set_xlim(0.0, 0.98)
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel (b): Stratified Balrog multiplicative bias m(|e|, n_Sersic)
    ax = axes[1]
    strata_plot = ["round_bulge", "low_e", "mid_e", "high_e_all", "edge_on_disk", "irregular_clumpy"]
    strata_lbl = ["Round\nBulge", "|e|<0.5", "0.5≤|e|<0.7", "|e|≥0.7\n(all)", "Edge-on\nDisk", "Irregular\nClumpy"]
    x = np.arange(len(strata_plot))
    gs_st = summary["balrog_strata"]["gs_0.4_smooth"]
    mc_st = summary["balrog_strata"]["mcal_0.707"]

    gs_m = [100.0 * gs_st[s]["m"] for s in strata_plot]
    gs_e = [100.0 * (gs_st[s]["m_err"] or 0.0) for s in strata_plot]
    mc_m = [100.0 * mc_st[s]["m"] for s in strata_plot]
    mc_e = [100.0 * (mc_st[s]["m_err"] or 0.0) for s in strata_plot]

    ax.axhspan(-100 * UNIONS_M_BUDGET, 100 * UNIONS_M_BUDGET, color="#2ca02c", alpha=0.12, label="±0.3% UNIONS budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.errorbar(x - 0.14, gs_m, yerr=gs_e, fmt="o-", color="#1f77b4", lw=1.8, capsize=3, label="gs_0.4_smooth (decoupled)")
    ax.errorbar(x + 0.14, mc_m, yerr=mc_e, fmt="s--", color="#d62728", lw=1.8, capsize=3, label="mcal_0.707")
    ax.set_xticks(x)
    ax.set_xticklabels(strata_lbl, fontsize=8)
    ax.set_ylabel("Multiplicative Bias m [%]")
    ax.set_title("(b) Stratified Real-Sky Balrog m(|e|, n_Sersic)")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)

    # Panel (c): Shear response R_shear & response scatter std(R_shear)
    ax = axes[2]
    gs_r = [gs_st[s]["R_shear"] for s in strata_plot]
    gs_rs = [gs_st[s]["R_shear_std"] for s in strata_plot]
    mc_r = [mc_st[s]["R_shear"] for s in strata_plot]
    mc_rs = [mc_st[s]["R_shear_std"] for s in strata_plot]
    ax.errorbar(x - 0.14, gs_r, yerr=gs_rs, fmt="o-", color="#1f77b4", lw=1.8, capsize=3, label="gs_0.4_smooth (R ± σ_R)")
    ax.errorbar(x + 0.14, mc_r, yerr=mc_rs, fmt="s--", color="#d62728", lw=1.8, capsize=3, label="mcal_0.707 (R ± σ_R)")
    ax.set_xticks(x)
    ax.set_xticklabels(strata_lbl, fontsize=8)
    ax.set_ylabel("Per-Object Shear Response R_shear ± σ(R)")
    ax.set_title("(c) Shear Response & Response Variance")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Outlier Clipping Sweep, Shape-Noise Kurtosis & Fisher Impact ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel (a): |e_obs| < e_max clipping bias sweep (naive vs R_sel-corrected)
    ax = axes[0]
    ekeys = ["0.8", "0.9", "1.0", "inf"]
    elbls = ["|e|<0.8", "|e|<0.9", "|e|<1.0", "No clip (∞)"]
    xe = np.arange(len(ekeys))
    gs_sw = summary["clipping_sweep"]["S1_S4_pooled"]["gs_0.4_smooth"]["e_max_sweep"]
    mc_sw = summary["clipping_sweep"]["S1_S4_pooled"]["mcal_0.707"]["e_max_sweep"]

    ax.axhspan(-100 * UNIONS_M_BUDGET, 100 * UNIONS_M_BUDGET, color="#2ca02c", alpha=0.12, label="±0.3% budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.plot(xe - 0.08, [100 * gs_sw[k]["m_internal_only"] for k in ekeys], "o:", color="#1f77b4", alpha=0.65, label="gs naive (no R_sel_clip)")
    ax.errorbar(
        xe - 0.08,
        [100 * gs_sw[k]["m"] for k in ekeys],
        yerr=[100 * (gs_sw[k]["m_err"] or 0.0) for k in ekeys],
        fmt="o-", color="#1f77b4", lw=2.0, capsize=3, label="gs R_sel-corrected",
    )
    ax.plot(xe + 0.08, [100 * mc_sw[k]["m_no_rsel"] for k in ekeys], "s:", color="#d62728", alpha=0.65, label="mcal naive (no R_sel)")
    ax.errorbar(
        xe + 0.08,
        [100 * mc_sw[k]["m"] for k in ekeys],
        yerr=[100 * (mc_sw[k]["m_err"] or 0.0) for k in ekeys],
        fmt="s-", color="#d62728", lw=2.0, capsize=3, label="mcal R_sel-corrected",
    )
    ax.set_xticks(xe)
    ax.set_xticklabels(elbls)
    ax.set_ylabel("Multiplicative Bias m [%]")
    ax.set_title("(a) Outlier Clipping |e_obs| < e_max Bias (DR1 S1–S4)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel (b): Observed effective shape noise sigma_g_eff & excess kurtosis across S1-S4
    ax = axes[1]
    xb = np.arange(len(BINS))
    gs_tb = summary["balrog_tomo"]["gs_0.4_smooth"]["by_bin"]
    mc_tb = summary["balrog_tomo"]["mcal_0.707"]["by_bin"]
    ax.bar(xb - 0.18, [gs_tb[b]["kurtosis_mean"] for b in BINS], width=0.34, color="#1f77b4", alpha=0.85, label="gs_0.4_smooth κ_ex")
    ax.bar(xb + 0.18, [mc_tb[b]["kurtosis_mean"] for b in BINS], width=0.34, color="#d62728", alpha=0.85, label="mcal_0.707 κ_ex")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(xb)
    ax.set_xticklabels(BINS)
    ax.set_ylabel("Observed Shape-Noise Excess Kurtosis κ_ex")
    ax.set_title("(b) Non-Gaussian Shape-Noise Kurtosis (S1–S4)")
    ax2 = ax.twinx()
    ax2.plot(xb, [gs_tb[b]["sigma_g_eff"] for b in BINS], "o-", color="#0b3d91", lw=1.6, label="gs σ_g,eff")
    ax2.plot(xb, [mc_tb[b]["sigma_g_eff"] for b in BINS], "s--", color="#8b0000", lw=1.6, label="mcal σ_g,eff")
    ax2.set_ylabel("Effective Shear Noise σ_g,eff = σ_e / R_tot")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel (c): Propagated UNIONS S1-S4 Fisher (|Delta S_8 / sigma|, FoM)
    ax = axes[2]
    f_sc = summary["fisher_impact"]
    cfg_keys = [
        ("gs_unclipped", "gs\nunclipped"),
        ("gs_clip_0p8_rsel", "gs |e|<0.8\n(R_sel)"),
        ("gs_clip_0p8_naive", "gs |e|<0.8\n(naive)"),
        ("mcal_unclipped", "mcal\nunclipped"),
        ("mcal_clip_0p8_rsel", "mcal |e|<0.8\n(R_sel)"),
        ("mcal_clip_0p8_naive", "mcal |e|<0.8\n(naive)"),
    ]
    xf = np.arange(len(cfg_keys))
    ds8 = [abs(f_sc[k]["delta_s8_over_sigma"]) for k, _ in cfg_keys]
    foms = [f_sc[k]["fom_s8_om"] for k, _ in cfg_keys]
    bar_cols = ["#1f77b4", "#4c9be8", "#aec7e8", "#d62728", "#f28e2b", "#ffbb78"]
    ax.bar(xf, ds8, color=bar_cols, alpha=0.88, width=0.58)
    ax.axhline(0.25, color="#2ca02c", lw=1.3, ls="--", label="0.25σ systematic gate")
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for _, lbl in cfg_keys], fontsize=7.5)
    ax.set_ylabel("|ΔS_8| / σ(S_8) from Residual m_b")
    ax.set_title("(c) UNIONS S1–S4 Fisher Bias & FoM")
    ax2 = ax.twinx()
    ax2.plot(xf, foms, "ko-", lw=1.5, ms=4.5, label="FoM(S_8, Ω_m)")
    ax2.set_ylabel("2D Fisher FoM(S_8, Ω_m)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [str(fig1_path), str(fig2_path)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Curiosity Delta Burst 27: DR1 edge-on disk tail & shape-noise closure")
    parser.add_argument("--n-tiles", type=int, default=16)
    parser.add_argument("--pairs-per-stratum-tile", type=int, default=45)
    parser.add_argument("--pairs-per-bin-tile", type=int, default=50)
    parser.add_argument("--n-workers", type=int, default=16)
    args = parser.parse_args()

    t_start = time.time()
    rng = np.random.default_rng(SEED)

    # 1. Stage 1: Euclid DR1 Wide North (north_h225) Tail Census
    census, pools = run_dr1_tail_census(rng)

    # 2. Stage 2: Select diverse real UNIONS MegaCam tiles & render 90-deg CRN stamps
    tiles = select_diverse_unions_tiles(n_tiles=args.n_tiles)
    iqs = [t["iqfinal"] for t in tiles]
    log(f"Selected {len(tiles)} diverse real UNIONS MegaCam tiles (IQFINAL {min(iqs):.3f}-{max(iqs):.3f} arcsec).")

    # Group ordering: 0..5 = STRATA_NAMES, 6..9 = BINS (S1..S4)
    all_groups = list(STRATA_NAMES) + list(BINS)
    group_specs = []
    for gname in all_groups:
        is_bin = gname in BINS
        group_specs.append({
            "name": gname,
            "n_pairs": args.pairs_per_bin_tile if is_bin else args.pairs_per_stratum_tile,
            "is_irregular": (gname == "irregular_clumpy"),
            "hlr": pools[gname]["hlr"],
            "sersic_n": pools[gname]["sersic_n"],
            "e_abs": pools[gname]["e_abs"],
            "snr": pools[gname]["snr"],
        })

    t_ren = time.time()
    ctx = mp.get_context("spawn")
    tasks = [(i, tiles[i], group_specs, SEED + 10000) for i in range(len(tiles))]
    log(f"Rendering {len(tiles)} tiles x {sum(s['n_pairs'] for s in group_specs)} pairs (3 CRN arms)...")
    with ProcessPoolExecutor(max_workers=min(args.n_workers, len(tiles)), mp_context=ctx) as ex:
        tile_results = list(ex.map(_render_tile_worker, tasks))
    log(f"Rendered {len(tiles)} tiles in {time.time() - t_ren:.1f}s.")

    # Concatenate arrays across tiles
    im_ns = np.concatenate([r["im_ns"] for r in tile_results], axis=0)
    im_1p = np.concatenate([r["im_1p"] for r in tile_results], axis=0)
    im_1m = np.concatenate([r["im_1m"] for r in tile_results], axis=0)
    mk_ns = np.concatenate([r["mk_ns"] for r in tile_results], axis=0)
    mk_1p = np.concatenate([r["mk_1p"] for r in tile_results], axis=0)
    mk_1m = np.concatenate([r["mk_1m"] for r in tile_results], axis=0)
    psfs = np.concatenate([np.broadcast_to(r["psf_im"][None, :, :], (len(r["im_ns"]), PSF_SIZE, PSF_SIZE)).copy() for r in tile_results], axis=0)
    dx_sub = np.concatenate([r["dx_sub"] for r in tile_results], axis=0)
    dy_sub = np.concatenate([r["dy_sub"] for r in tile_results], axis=0)
    cen_x_dec = np.concatenate([r["cen_x_dec"] for r in tile_results], axis=0)
    cen_y_dec = np.concatenate([r["cen_y_dec"] for r in tile_results], axis=0)
    group_id = np.concatenate([r["group_id"] for r in tile_results], axis=0)
    sig_sky = np.concatenate([r["sig_sky"] for r in tile_results], axis=0)
    px_scale = np.concatenate([r["px_scale"] for r in tile_results], axis=0)
    obj_seeds = np.concatenate([r["obj_seeds"] for r in tile_results], axis=0)
    n_total_obj = len(im_ns)
    log(f"Total Balrog objects: {n_total_obj:,} ({n_total_obj // 2:,} 90-deg CRN pairs).")

    # 3. Run mcal_0.707 in parallel BEFORE importing JAX/genshear (zero fork/thread hazard)
    t_mc = time.time()
    n_chunks = min(args.n_workers, 16)
    idx_chunks = np.array_split(np.arange(n_total_obj), n_chunks)
    mc_tasks = [
        (
            im_ns[ic], im_1p[ic], im_1m[ic], psfs[ic],
            dx_sub[ic], dy_sub[ic], sig_sky[ic], px_scale[ic], obj_seeds[ic],
        )
        for ic in idx_chunks
    ]
    log(f"Running ngmix MetacalBootstrapper (mcal_0.707) on {n_total_obj:,} galaxies across {n_chunks} workers...")
    with ProcessPoolExecutor(max_workers=n_chunks, mp_context=ctx) as ex:
        mc_parts = list(ex.map(_measure_mcal_chunk, mc_tasks))
    mc = {k: np.concatenate([p[k] for p in mc_parts], axis=0) for k in mc_parts[0].keys()}
    log(f"mcal_0.707 finished in {time.time() - t_mc:.1f}s.")

    # 4. Run decoupled gs_0.4_smooth across (ns, 1p, 1m)
    t_gs = time.time()
    log(f"Running decoupled genshear (gs_0.4_smooth) on {n_total_obj:,} galaxies (3 CRN arms)...")
    gs = {}
    for aname, im_a, mk_a in (("ns", im_ns, mk_ns), ("1p", im_1p, mk_1p), ("1m", im_1m, mk_1m)):
        gs[aname] = run_gs_batch(im_a, mk_a, psfs, cen_y_dec, cen_x_dec, sig_sky, px_scale, obj_seeds)
    log(f"gs_0.4_smooth finished in {time.time() - t_gs:.1f}s.")

    # Build selection masks & weights for both estimators
    gs_sel = {}
    gs_w = {}
    for aname in ("ns", "1p", "1m"):
        r = gs[aname]
        ok = (r["flags"] == 0) & np.isfinite(r["e1"]) & np.isfinite(r["e2"]) & (r["w"] > 0.0)
        gs_sel[aname] = ok
        gs_w[aname] = np.where(ok, r["w"], 0.0)
    gs_r_int_ns = gs["ns"]["Rw"] / np.maximum(gs["ns"]["w"], 1e-6)

    mc_sel = {}
    mc_w = {}
    for aname in ("ns", "1p", "1m"):
        ok = (
            mc[f"det_{aname}"]
            & (mc[f"s2n_{aname}"] > 10.0)
            & (mc[f"t_ratio_{aname}"] > 0.5)
            & np.isfinite(mc[f"e1_{aname}"])
            & np.isfinite(mc[f"e2_{aname}"])
        )
        mc_sel[aname] = ok
        mc_w[aname] = np.where(ok, 1.0, 0.0)

    def _eval_subset(mask: np.ndarray, parent_dens: float) -> tuple[dict[str, Any], dict[str, Any]]:
        m_gs = compute_paired_crn_tail_metrics(
            e1_ns=gs["ns"]["e1"][mask],
            e2_ns=gs["ns"]["e2"][mask],
            e1_1p=gs["1p"]["e1"][mask],
            e1_1m=gs["1m"]["e1"][mask],
            r_shear_ns=gs["ns"]["R_shear"][mask],
            sel_ns=gs_sel["ns"][mask],
            sel_1p=gs_sel["1p"][mask],
            sel_1m=gs_sel["1m"][mask],
            w_ns=gs_w["ns"][mask],
            w_1p=gs_w["1p"][mask],
            w_1m=gs_w["1m"][mask],
            r_total_internal_ns=gs_r_int_ns[mask],
            g_step=G_TRUE,
            parent_density_arcmin2=parent_dens,
        )
        m_mc = compute_paired_crn_tail_metrics(
            e1_ns=mc["e1_ns"][mask],
            e2_ns=mc["e2_ns"][mask],
            e1_1p=mc["e1_1p"][mask],
            e1_1m=mc["e1_1m"][mask],
            r_shear_ns=mc["r_gamma_ns"][mask],
            sel_ns=mc_sel["ns"][mask],
            sel_1p=mc_sel["1p"][mask],
            sel_1m=mc_sel["1m"][mask],
            w_ns=mc_w["ns"][mask],
            w_1p=mc_w["1p"][mask],
            w_1m=mc_w["1m"][mask],
            g_step=G_TRUE,
            parent_density_arcmin2=parent_dens,
        )
        return m_gs, m_mc

    # Evaluate stratified morphology regimes
    balrog_strata: dict[str, dict[str, Any]] = {"gs_0.4_smooth": {}, "mcal_0.707": {}}
    for s_idx, sname in enumerate(STRATA_NAMES):
        mg, mm = _eval_subset(group_id == s_idx, parent_dens=1.65)
        balrog_strata["gs_0.4_smooth"][sname] = mg
        balrog_strata["mcal_0.707"][sname] = mm
        log(
            f"  Stratum {sname:16s} | gs: m={mg['m']:+.4f}±{mg['m_err']:.4f}, R={mg['R_shear']:.3f}±{mg['R_shear_std']:.3f}, "
            f"σ_g={mg['sigma_g_eff']:.3f}, κ={mg['kurtosis_mean']:+.2f} | "
            f"mcal: m={mm['m']:+.4f}±{mm['m_err']:.4f}, R={mm['R_shear']:.3f}±{mm['R_shear_std']:.3f}, "
            f"σ_g={mm['sigma_g_eff']:.3f}, κ={mm['kurtosis_mean']:+.2f}"
        )

    # Evaluate full DR1 tomographic mixture (S1..S4 + pooled)
    balrog_tomo: dict[str, dict[str, Any]] = {
        "gs_0.4_smooth": {"by_bin": {}},
        "mcal_0.707": {"by_bin": {}},
    }
    for b_i, bname in enumerate(BINS):
        g_idx = len(STRATA_NAMES) + b_i
        mg, mm = _eval_subset(group_id == g_idx, parent_dens=PARENT_DENSITY_PER_BIN[b_i])
        balrog_tomo["gs_0.4_smooth"]["by_bin"][bname] = mg
        balrog_tomo["mcal_0.707"]["by_bin"][bname] = mm
    m_s14 = group_id >= len(STRATA_NAMES)
    mg_p, mm_p = _eval_subset(m_s14, parent_dens=sum(PARENT_DENSITY_PER_BIN))
    balrog_tomo["gs_0.4_smooth"]["S1_S4_pooled"] = mg_p
    balrog_tomo["mcal_0.707"]["S1_S4_pooled"] = mm_p
    log(
        f"  DR1 S1-S4 pooled        | gs: m={mg_p['m']:+.4f}±{mg_p['m_err']:.4f} (int-only {mg_p['m_internal_only']:+.4f}), "
        f"σ_g={mg_p['sigma_g_eff']:.3f}, κ={mg_p['kurtosis_mean']:+.2f} | "
        f"mcal: m={mm_p['m']:+.4f}±{mm_p['m_err']:.4f}, σ_g={mm_p['sigma_g_eff']:.3f}, κ={mm_p['kurtosis_mean']:+.2f}"
    )

    # Clipping & weight-cap sweeps on S1-S4 pooled, edge_on_disk, and per-bin S1..S4
    def _sweep_for_mask(mask: np.ndarray, parent_dens: float) -> dict[str, Any]:
        return {
            "gs_0.4_smooth": evaluate_clipping_and_weight_sweep(
                e1_ns=gs["ns"]["e1"][mask], e2_ns=gs["ns"]["e2"][mask],
                e1_1p=gs["1p"]["e1"][mask], e2_1p=gs["1p"]["e2"][mask],
                e1_1m=gs["1m"]["e1"][mask], e2_1m=gs["1m"]["e2"][mask],
                r_shear_ns=gs["ns"]["R_shear"][mask],
                sel_ns=gs_sel["ns"][mask], sel_1p=gs_sel["1p"][mask], sel_1m=gs_sel["1m"][mask],
                w_ns=gs_w["ns"][mask], w_1p=gs_w["1p"][mask], w_1m=gs_w["1m"][mask],
                r_total_internal_ns=gs_r_int_ns[mask],
                g_step=G_TRUE, parent_density_arcmin2=parent_dens,
            ),
            "mcal_0.707": evaluate_clipping_and_weight_sweep(
                e1_ns=mc["e1_ns"][mask], e2_ns=mc["e2_ns"][mask],
                e1_1p=mc["e1_1p"][mask], e2_1p=mc["e2_1p"][mask],
                e1_1m=mc["e1_1m"][mask], e2_1m=mc["e2_1m"][mask],
                r_shear_ns=mc["r_gamma_ns"][mask],
                sel_ns=mc_sel["ns"][mask], sel_1p=mc_sel["1p"][mask], sel_1m=mc_sel["1m"][mask],
                w_ns=mc_w["ns"][mask], w_1p=mc_w["1p"][mask], w_1m=mc_w["1m"][mask],
                g_step=G_TRUE, parent_density_arcmin2=parent_dens,
            ),
        }

    clipping_sweep: dict[str, Any] = {
        "S1_S4_pooled": _sweep_for_mask(m_s14, sum(PARENT_DENSITY_PER_BIN)),
        "edge_on_disk": _sweep_for_mask(group_id == STRATA_NAMES.index("edge_on_disk"), 1.65),
        "by_bin": {},
    }
    for b_i, bname in enumerate(BINS):
        g_idx = len(STRATA_NAMES) + b_i
        clipping_sweep["by_bin"][bname] = _sweep_for_mask(group_id == g_idx, PARENT_DENSITY_PER_BIN[b_i])

    # Propagate S1-S4 Fisher (Delta S_8 / sigma, FoM) impact
    def _fisher_from_bins(est_key: str, e_key: str, use_naive: bool) -> dict[str, float]:
        neff = np.array([clipping_sweep["by_bin"][b][est_key]["e_max_sweep"][e_key]["n_eff_arcmin2"] for b in BINS])
        sige = np.array([clipping_sweep["by_bin"][b][est_key]["e_max_sweep"][e_key]["sigma_e"] for b in BINS])
        rtot = np.array([clipping_sweep["by_bin"][b][est_key]["e_max_sweep"][e_key]["R_total"] for b in BINS])
        m_field = "m_internal_only" if (use_naive and est_key == "gs_0.4_smooth") else ("m_no_rsel" if use_naive else "m")
        dm = np.array([clipping_sweep["by_bin"][b][est_key]["e_max_sweep"][e_key][m_field] for b in BINS])
        return compute_unions_fisher_s8_fom_and_bias(neff, sige, rtot, delta_m=dm)

    fisher_impact = {
        "gs_unclipped": _fisher_from_bins("gs_0.4_smooth", "inf", False),
        "gs_clip_0p8_rsel": _fisher_from_bins("gs_0.4_smooth", "0.8", False),
        "gs_clip_0p8_naive": _fisher_from_bins("gs_0.4_smooth", "0.8", True),
        "gs_clip_0p9_rsel": _fisher_from_bins("gs_0.4_smooth", "0.9", False),
        "gs_clip_0p9_naive": _fisher_from_bins("gs_0.4_smooth", "0.9", True),
        "mcal_unclipped": _fisher_from_bins("mcal_0.707", "inf", False),
        "mcal_clip_0p8_rsel": _fisher_from_bins("mcal_0.707", "0.8", False),
        "mcal_clip_0p8_naive": _fisher_from_bins("mcal_0.707", "0.8", True),
    }

    kurtosis_cov_impact = {
        "gs_0.4_smooth": shape_noise_kurtosis_covariance_impact(
            mg_p["kurtosis_mean"], mg_p["n_eff_arcmin2"]
        ),
        "mcal_0.707": shape_noise_kurtosis_covariance_impact(
            mm_p["kurtosis_mean"], mm_p["n_eff_arcmin2"]
        ),
    }

    summary: dict[str, Any] = {
        "metadata": {
            "burst": "delta-burst27-dr1-edge-on-disk-tail-and-shape-noise-closure",
            "blinding_statement": (
                "STRICTLY BLIND: Euclid DR1 Wide North (north_h225) MER/VIS morphology + "
                "synthetic 90-deg CRN Balrog injections onto real UNIONS MegaCam sky tiles ONLY. "
                "ZERO real UNIONS galaxy shear columns loaded or touched. ZERO Euclid Q1."
            ),
            "n_tiles": len(tiles),
            "tile_iqfinal_range_arcsec": [float(min(iqs)), float(max(iqs))],
            "n_balrog_galaxies": int(n_total_obj),
            "n_balrog_pairs": int(n_total_obj // 2),
            "pairs_per_stratum_tile": int(args.pairs_per_stratum_tile),
            "pairs_per_bin_tile": int(args.pairs_per_bin_tile),
            "recipe_b_rms_mas": RECIPE_B_RMS_MAS,
            "g_step": G_TRUE,
            "total_elapsed_sec": float(time.time() - t_start),
        },
        "dr1_census": census,
        "balrog_strata": balrog_strata,
        "balrog_tomo": balrog_tomo,
        "clipping_sweep": clipping_sweep,
        "fisher_impact": fisher_impact,
        "kurtosis_cov_impact": kurtosis_cov_impact,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    clean_summary = sanitize_json(summary)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(clean_summary, f, indent=2, allow_nan=False)
    log(f"Wrote strict JSON summary to {OUT_JSON}")

    figs = make_figures(clean_summary)
    log(f"Generated figures: {figs}")
    log(f"Burst 27 complete in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
