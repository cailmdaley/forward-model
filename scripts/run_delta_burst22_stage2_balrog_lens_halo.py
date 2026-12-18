#!/usr/bin/env python3
"""Curiosity Delta Burst 22 (Stage 2): 20-Tile Real-Sky Euclid DR1 Balrog
Lens-Halo Shear-Response Stress Test (decoupled gs_0.4_smooth vs mcal_0.707).

Injects 90-deg CRN sheared S1-S4 galaxy pairs (Euclid DR1 morphology from
burst9_dr1_empirical_samples.npz) at controlled radial separations
theta in [2", 60"] around REAL L1-L5 frostz lenses on 20 diverse real UNIONS
CFIS MegaCam r-band tiles (with noise-replaced uberseg sky), plus matched
random-sky control arms.

HARD BLINDING WALL:
- Strictly synthetic/injected Balrog sources on real UNIONS sky backgrounds
  around real L1-L5 lens sky positions (RA, Dec ONLY).
- ZERO real UNIONS galaxy shear (e1, e2), ZERO unblinded cosmology, ZERO Euclid Q1!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import glob
import json
import math
import os
from pathlib import Path
import sys
import time

from astropy.io import fits
from astropy.wcs import WCS
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import h5py
import healpy as hp
import ngmix
import ngmix.metacal
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import binary_dilation, label

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.measure.lens_obscuration_boost import (  # noqa: E402
    project_tangential_cross_shear,
    summarize_balrog_lens_halo_response,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl_mix50")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
SP_H5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")
B5_MASK_NPZ = Path("/project/6001537/cmurray/holiday_watershed/data/delta_burst5_spike_ghost_mask_nside4096.npz")
L5_BRIGHT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river4/data/l5_unwise_bright_clean_lens_cat.npz")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst22_stage2_balrog_lens_halo.json")

LENS_BINS = ("L1", "L2", "L3", "L4", "L5_unwise_bright")
SOURCE_BINS = ("S1", "S2", "S3", "S4")
RADII_ARCSEC = np.array([2.0, 3.0, 4.5, 7.0, 11.0, 18.0, 30.0, 60.0], dtype=np.float64)

N_TILES = 20
N_PAIRS_PER_TILE_BIN_R = 12  # 20 * 5 * 8 * 12 = 9,600 pairs (19,200 halo galaxies)
N_RAND_PAIRS_PER_TILE = 120  # 20 * 120 = 2,400 pairs (4,800 random-sky control galaxies)

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
ZP_CFIS = 30.0
G_STEP_EXT = 0.02
ASTROM_DECOUPLED_ARCSEC = 0.02  # Wave 11/12 production winner

FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
BIT_TIER2_RECOMMENDED = (1 << 0) | (1 << 1)
SEED = 2026121823


def log(msg: str, t0: float) -> None:
    print(f"[burst22-s2 {time.time() - t0:6.1f}s] {msg}", flush=True)


def compute_composite_depth_and_seeing(
    sp_features: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    name_to_idx = {str(n): i for i, n in enumerate(feature_names)}
    X = np.asarray(sp_features, dtype=np.float64)
    depth_z_list = []
    for col in ("depth_u", "depth_g", "depth_r", "depth_i", "depth_z"):
        if col in name_to_idx:
            c = X[:, name_to_idx[col]]
            fin = np.isfinite(c)
            med = float(np.nanmedian(c[fin])) if np.any(fin) else 0.0
            std = float(np.nanstd(c[fin])) if np.any(fin) else 1.0
            depth_z_list.append(np.where(fin, (c - med) / max(std, 1e-6), 0.0))
    depth_comp = np.mean(depth_z_list, axis=0) if depth_z_list else np.zeros(X.shape[0])
    if "seeing_T" in name_to_idx:
        s = X[:, name_to_idx["seeing_T"]]
        fin = np.isfinite(s)
        med = float(np.nanmedian(s[fin])) if np.any(fin) else 0.0
        std = float(np.nanstd(s[fin])) if np.any(fin) else 1.0
        seeing_comp = np.where(fin, (s - med) / max(std, 1e-6), 0.0)
    else:
        seeing_comp = np.zeros(X.shape[0])
    return depth_comp, seeing_comp


def select_depth_stratified_quality(
    z_phot: np.ndarray,
    sig_z_rel: np.ndarray,
    odds: np.ndarray,
    depth_per_obj: np.ndarray,
    seeing_per_obj: np.ndarray,
    bin_edges: np.ndarray = FROSTZ_EDGES_4BIN,
    *,
    keep_frac: float = 0.70,
    n_depth_bins: int = 10,
    n_seeing_bins: int = 3,
    odds_weight: float = 0.35,
) -> np.ndarray:
    n = z_phot.size
    n_bins = bin_edges.size - 1
    out = np.zeros((n, n_bins), dtype=bool)
    base = np.isfinite(z_phot) & np.isfinite(sig_z_rel) & np.isfinite(odds)
    d_edges = np.quantile(depth_per_obj[base], np.linspace(0.0, 1.0, n_depth_bins + 1))
    s_edges = np.quantile(seeing_per_obj[base], np.linspace(0.0, 1.0, n_seeing_bins + 1))
    d_bin = np.clip(np.searchsorted(d_edges[1:-1], depth_per_obj, side="right"), 0, n_depth_bins - 1)
    s_bin = np.clip(np.searchsorted(s_edges[1:-1], seeing_per_obj, side="right"), 0, n_seeing_bins - 1)
    cell = d_bin * n_seeing_bins + s_bin

    for b in range(n_bins):
        mb = base & (z_phot >= bin_edges[b]) & (z_phot < bin_edges[b + 1])
        idx_b = np.where(mb)[0]
        if idx_b.size == 0:
            continue
        cells_b = cell[idx_b]
        for c in range(n_depth_bins * n_seeing_bins):
            ic = idx_b[cells_b == c]
            m = ic.size
            if m == 0:
                continue
            r_sig = np.empty(m, dtype=np.float64)
            r_sig[np.argsort(sig_z_rel[ic], kind="mergesort")] = np.linspace(0.0, 1.0, m)
            r_odd = np.empty(m, dtype=np.float64)
            r_odd[np.argsort(-odds[ic], kind="mergesort")] = np.linspace(0.0, 1.0, m)
            score = r_sig + odds_weight * r_odd
            n_keep = max(1, int(round(keep_frac * m)))
            keep_local = np.argpartition(score, n_keep - 1)[:n_keep]
            out[ic[keep_local], b] = True
    return out


def apply_burst5b_mask(ra_deg: np.ndarray, dec_deg: np.ndarray, b5_npz_path: Path) -> np.ndarray:
    bm = np.load(b5_npz_path)
    nside = int(bm["nside"])
    pix_masked = np.asarray(bm["pix"], dtype=np.int64)
    bits_masked = np.asarray(bm["bitmask"], dtype=np.uint8)
    pix = hp.ang2pix(nside, ra_deg.astype(np.float64), dec_deg.astype(np.float64), lonlat=True)
    pos = np.searchsorted(pix_masked, pix)
    hit = (pos < pix_masked.size) & (pix_masked[np.minimum(pos, pix_masked.size - 1)] == pix)
    bad = np.zeros(ra_deg.size, dtype=bool)
    bad[hit] = (bits_masked[pos[hit]] & BIT_TIER2_RECOMMENDED) != 0
    return ~bad


def load_all_lenses(t0: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load real L1-L5 frostz lens sky positions (RA, Dec ONLY — ZERO shear!)."""
    with h5py.File(SP_H5, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    ord_5b = np.argsort(fp_pix[clean_5b])
    pix_5b = fp_pix[clean_5b][ord_5b]
    sp_5b = all_sp_mat[clean_5b][ord_5b]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    del all_sp_mat, sp_5b
    gc.collect()

    pq_files = sorted(glob.glob(str(FROSTZ_DIR / "phot_full_learnt_mix50_*.parquet")))
    rows_l, z50_l, sig_l, odds_l = [], [], [], []
    for pf in pq_files:
        tbl = pq.read_table(pf, columns=["row", "z50", "z16", "z84", "odds", "mref", "nband", "fail"])
        fail = tbl["fail"].to_numpy(zero_copy_only=False).astype(bool)
        nb = tbl["nband"].to_numpy(zero_copy_only=False)
        mref = tbl["mref"].to_numpy(zero_copy_only=False).astype(np.float32)
        z50 = tbl["z50"].to_numpy(zero_copy_only=False).astype(np.float32)
        keep = (~fail) & (nb >= 3) & (mref > 17.5) & (mref < 22.5) & (z50 >= 0.20) & (z50 < 0.85)
        if not np.any(keep):
            continue
        z16 = tbl["z16"].to_numpy(zero_copy_only=False).astype(np.float32)[keep]
        z84 = tbl["z84"].to_numpy(zero_copy_only=False).astype(np.float32)[keep]
        z50_k = z50[keep]
        rows_l.append(tbl["row"].to_numpy(zero_copy_only=False).astype(np.int64)[keep])
        z50_l.append(z50_k)
        sig_l.append((0.5 * (z84 - z16) / (1.0 + z50_k)).astype(np.float32))
        odds_l.append(tbl["odds"].to_numpy(zero_copy_only=False).astype(np.float32)[keep])

    fr_rows = np.concatenate(rows_l)
    z50_all = np.concatenate(z50_l)
    sig_all = np.concatenate(sig_l)
    odds_all = np.concatenate(odds_l)
    del rows_l, z50_l, sig_l, odds_l
    gc.collect()

    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    del fr_rows
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < pix_5b.size) & (pix_5b[np.minimum(idx_5b_raw, pix_5b.size - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b].astype(np.float64)
    dec_5b = fr_dec[in_5b].astype(np.float64)
    z50_5b = z50_all[in_5b]
    sig_5b = sig_all[in_5b]
    odds_5b = odds_all[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    del fr_ra, fr_dec, fr_pix, z50_all, sig_all, odds_all, idx_5b_raw, in_5b
    gc.collect()

    b5_ok = apply_burst5b_mask(ra_5b, dec_5b, B5_MASK_NPZ)
    ra_5b, dec_5b = ra_5b[b5_ok], dec_5b[b5_ok]
    z50_5b, sig_5b, odds_5b, idx_5b = z50_5b[b5_ok], sig_5b[b5_ok], odds_5b[b5_ok], idx_5b[b5_ok]
    sel_mat = select_depth_stratified_quality(z50_5b, sig_5b, odds_5b, depth_5b[idx_5b], seeing_5b[idx_5b])

    lenses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for b, bname in enumerate(("L1", "L2", "L3", "L4")):
        m = sel_mat[:, b]
        lenses[bname] = (ra_5b[m].copy(), dec_5b[m].copy())

    l5 = np.load(L5_BRIGHT_NPZ, allow_pickle=True)
    l5_ra = np.asarray(l5["ra"], dtype=np.float64)
    l5_dec = np.asarray(l5["dec"], dtype=np.float64)
    m5 = apply_burst5b_mask(l5_ra, l5_dec, B5_MASK_NPZ)
    lenses["L5_unwise_bright"] = (l5_ra[m5].copy(), l5_dec[m5].copy())
    log("Loaded full-footprint L1-L5 positions: " + ", ".join(f"{k}={v[0].size:,}" for k, v in lenses.items()), t0)
    return lenses


def select_20_lens_overlapping_tiles(
    lenses: dict[str, tuple[np.ndarray, np.ndarray]], t0: float
) -> list[dict[str, object]]:
    """Select 20 diverse CFIS r-band tiles overlapping L1-L5 lenses."""
    # Quick sky index: all L5 lenses (sparsest bin) to guarantee rich L1-L5 overlap
    ra_l5, dec_l5 = lenses["L5_unwise_bright"]
    candidates: list[dict[str, object]] = []
    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        parts = p.name.split(".")
        if len(parts) < 4:
            continue
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                iq = float(hdr.get("IQFINAL", np.nan))
                ra0 = float(hdr["CRVAL1"])
                dec0 = float(hdr["CRVAL2"])
                sat = float(hdr.get("SATURATE", 9000.0))
                cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
                cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
                px_scale = float(np.sqrt(cd11 * cd22) * 3600.0)
                n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (np.isfinite(iq) and 0.45 <= iq <= 1.05 and n1 >= 9000 and n2 >= 9000):
            continue
        # Quick bounding-box check for L5 lenses inside ~0.24 deg half-width
        # (L5 density is ~37/deg^2 -> ~9 lenses per 0.25 deg^2 CFIS tile)
        cosd = max(math.cos(math.radians(dec0)), 0.1)
        m_box = (np.abs(dec_l5 - dec0) < 0.24) & (np.abs(ra_l5 - ra0) * cosd < 0.24)
        n_l5_box = int(np.sum(m_box))
        if n_l5_box < 5:
            continue
        candidates.append(
            {
                "tile_id": f"{parts[1]}.{parts[2]}",
                "path": str(p),
                "ra": ra0,
                "dec": dec0,
                "iqfinal": iq,
                "saturate": sat,
                "pixel_scale": px_scale,
                "naxis1": n1,
                "naxis2": n2,
                "n_l5_box": n_l5_box,
            }
        )

    assert len(candidates) >= N_TILES, f"Only {len(candidates)} tiles overlap L5 lenses!"
    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    idx = np.linspace(0, len(candidates) - 1, N_TILES, dtype=int)
    selected = [candidates[i] for i in idx]

    for info in selected:
        with fits.open(info["path"], memmap=True) as hdul:
            hdr = hdul[0].header
            wcs = WCS(hdr)
            sub = np.asarray(hdul[0].data[3500:6500:3, 3500:6500:3], dtype=np.float64)
        ok = np.isfinite(sub) & (sub != 0.0) & (sub < info["saturate"])
        med = float(np.median(sub[ok]))
        mad = float(1.4826 * np.median(np.abs(sub[ok] - med)))
        info["sky_med_adu"] = med
        info["sigma_sky_adu"] = max(mad, 0.5)

        # Project real L1-L5 lenses onto tile pixel coordinates (with 450 px margin)
        n1, n2 = int(info["naxis1"]), int(info["naxis2"])
        cosd = max(math.cos(math.radians(float(info["dec"]))), 0.1)
        lens_xy: dict[str, np.ndarray] = {}
        for lname in LENS_BINS:
            ra_l, dec_l = lenses[lname]
            mb = (np.abs(dec_l - float(info["dec"])) < 0.35) & (np.abs(ra_l - float(info["ra"])) * cosd < 0.35)
            if not np.any(mb):
                lens_xy[lname] = np.empty((0, 2), dtype=np.float64)
                continue
            x, y = wcs.all_world2pix(ra_l[mb], dec_l[mb], 0)
            in_tile = np.isfinite(x) & np.isfinite(y) & (x >= 450) & (x <= n1 - 450) & (y >= 450) & (y <= n2 - 450)
            lens_xy[lname] = np.column_stack([x[in_tile], y[in_tile]])
        info["lens_xy"] = lens_xy

    log(
        f"Selected {len(selected)} CFIS tiles overlapping L1-L5 "
        f"(IQFINAL {selected[0]['iqfinal']:.3f}-{selected[-1]['iqfinal']:.3f}, "
        f"median L5/tile={int(np.median([t['lens_xy']['L5_unwise_bright'].shape[0] for t in selected]))})",
        t0,
    )
    return selected


def build_uberseg_noise_replaced(
    stamp: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
    detect_sigma: float = 3.5,
) -> tuple[np.ndarray, bool]:
    """Noise-replaced uberseg masking of neighboring real-sky sources (respects Pruned #10).
    Returns (cleaned_stamp, center_blended_with_bright_sky_object).
    """
    h, w = stamp.shape
    cy, cx = h // 2, w // 2
    bad = ~np.isfinite(stamp) | (stamp == 0.0)
    det = (~bad) & (stamp > detect_sigma * sigma_sky)
    lbl, n_comp = label(det)
    keep = np.zeros_like(det, dtype=bool)
    center_blended = False
    if n_comp > 0:
        center_labels = set(np.unique(lbl[cy - 2 : cy + 3, cx - 2 : cx + 3])) - {0}
        if len(center_labels) > 0:
            # Check if a bright real-sky object (e.g. foreground lens core) overlaps the injection core
            center_blended = bool(np.max(stamp[cy - 2 : cy + 3, cx - 2 : cx + 3]) > 5.0 * sigma_sky)
        neighbor = (lbl > 0) & (~np.isin(lbl, list(center_labels)))
        if np.any(neighbor):
            keep = binary_dilation(neighbor, iterations=1)
    mask_replace = bad | keep
    out = stamp.astype(np.float64).copy()
    if np.any(mask_replace):
        out[mask_replace] = rng.normal(0.0, sigma_sky, size=int(np.sum(mask_replace)))
    return out.astype(np.float32), center_blended


def extract_tile_stamps(
    tile_info: dict[str, object],
    seed: int,
) -> dict[str, np.ndarray]:
    """Extract real-sky lens-halo stamps (for all L1-L5 x 8 radii) and random-sky control stamps."""
    rng = np.random.default_rng(seed)
    n1, n2 = int(tile_info["naxis1"]), int(tile_info["naxis2"])
    med = float(tile_info["sky_med_adu"])
    sig = float(tile_info["sigma_sky_adu"])
    sat = float(tile_info["saturate"])
    px_scale = float(tile_info["pixel_scale"])
    half = STAMP_SIZE // 2

    n_l = len(LENS_BINS)
    n_r = len(RADII_ARCSEC)
    halo_stamps = np.empty((n_l, n_r, N_PAIRS_PER_TILE_BIN_R, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    halo_phi = np.empty((n_l, n_r, N_PAIRS_PER_TILE_BIN_R), dtype=np.float64)
    halo_center_blend = np.zeros((n_l, n_r, N_PAIRS_PER_TILE_BIN_R), dtype=bool)
    halo_raw_bg_sigma = np.zeros((n_l, n_r, N_PAIRS_PER_TILE_BIN_R), dtype=np.float64)

    rand_stamps = np.empty((N_RAND_PAIRS_PER_TILE, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    rand_phi = rng.uniform(0.0, 2.0 * math.pi, size=N_RAND_PAIRS_PER_TILE)
    rand_center_blend = np.zeros(N_RAND_PAIRS_PER_TILE, dtype=bool)

    with fits.open(tile_info["path"], memmap=True) as hdul:
        data = hdul[0].data

        # 1. Lens-halo stamps at exact (x_L + r cos phi, y_L + r sin phi)
        for il, lname in enumerate(LENS_BINS):
            xy = tile_info["lens_xy"][lname]
            assert xy.shape[0] > 0, f"No {lname} lenses on tile {tile_info['tile_id']}"
            for ir, r_arcsec in enumerate(RADII_ARCSEC):
                r_px = r_arcsec / px_scale
                got = 0
                tries = 0
                while got < N_PAIRS_PER_TILE_BIN_R and tries < N_PAIRS_PER_TILE_BIN_R * 25:
                    tries += 1
                    l_idx = int(rng.integers(0, xy.shape[0]))
                    phi = float(rng.uniform(0.0, 2.0 * math.pi))
                    x0 = int(round(xy[l_idx, 0] + r_px * math.cos(phi)))
                    y0 = int(round(xy[l_idx, 1] + r_px * math.sin(phi)))
                    if not (half + 20 <= x0 < n1 - half - 20 and half + 20 <= y0 < n2 - half - 20):
                        continue
                    cut = np.asarray(data[y0 - half : y0 + half + 1, x0 - half : x0 + half + 1], dtype=np.float64)
                    if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                        continue
                    if np.mean((~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)) > 0.05:
                        continue
                    cut_sub = cut - med
                    halo_raw_bg_sigma[il, ir, got] = float(
                        np.median(cut_sub[half - 2 : half + 3, half - 2 : half + 3]) / sig
                    )
                    cleaned, c_blend = build_uberseg_noise_replaced(cut_sub, sig, rng)
                    halo_stamps[il, ir, got] = cleaned
                    halo_phi[il, ir, got] = phi
                    halo_center_blend[il, ir, got] = c_blend
                    got += 1
                while got < N_PAIRS_PER_TILE_BIN_R:
                    halo_stamps[il, ir, got] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
                    halo_phi[il, ir, got] = float(rng.uniform(0.0, 2.0 * math.pi))
                    got += 1

        # 2. Random-sky control stamps on the exact same tile
        got = 0
        tries = 0
        while got < N_RAND_PAIRS_PER_TILE and tries < N_RAND_PAIRS_PER_TILE * 20:
            tries += 1
            x0 = int(rng.integers(450, n1 - 450))
            y0 = int(rng.integers(450, n2 - 450))
            cut = np.asarray(data[y0 - half : y0 + half + 1, x0 - half : x0 + half + 1], dtype=np.float64)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            if np.mean((~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)) > 0.05:
                continue
            cut_sub = cut - med
            if np.mean(np.abs(cut_sub) > 15.0 * sig) > 0.15:
                continue
            cleaned, c_blend = build_uberseg_noise_replaced(cut_sub, sig, rng)
            rand_stamps[got] = cleaned
            rand_center_blend[got] = c_blend
            got += 1
        while got < N_RAND_PAIRS_PER_TILE:
            rand_stamps[got] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            got += 1

    return {
        "halo_stamps": halo_stamps,
        "halo_phi": halo_phi,
        "halo_center_blend": halo_center_blend,
        "halo_raw_bg_sigma": halo_raw_bg_sigma,
        "rand_stamps": rand_stamps,
        "rand_phi": rand_phi,
        "rand_center_blend": rand_center_blend,
    }


def _render_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render GalSim Sersic + Moffat PSF stamps for 3 arms: ns (0), tp (+g_t), tm (-g_t)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, flux, hlr, n_sersic, e1, e2, phi, dx_sub, dy_sub, t_psf, e1_psf, e2_psf, sky_stamps, px_scale = args
    n_c = len(flux)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    imgs_ns = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_tp = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_tm = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    gsp = galsim.GSParams(maximum_fft_size=8192)

    for i in range(n_c):
        sc = float(px_scale[i])
        fwhm_psf = float(2.35482 * math.sqrt(0.5 * max(t_psf[i], 0.04)))
        psf = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_psf * 0.92, gsparams=gsp)
        e_p = math.hypot(e1_psf[i], e2_psf[i])
        if e_p > 1e-6:
            scale_ep = min(e_p, 0.25) / e_p
            psf = psf.shear(g1=float(e1_psf[i] * scale_ep), g2=float(e2_psf[i] * scale_ep))
        psf_img = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto")
        p_arr = np.asarray(psf_img.array, dtype=np.float64)
        p_arr = p_arr / max(float(np.sum(p_arr)), 1e-12)
        psfs[i] = p_arr.astype(np.float32)

        gal0 = galsim.Sersic(
            n=float(n_sersic[i]),
            half_light_radius=float(hlr[i]),
            flux=float(flux[i]),
            gsparams=gsp,
        ).shear(g1=float(e1[i]), g2=float(e2[i]))
        offset = galsim.PositionD(float(dx_sub[i]), float(dy_sub[i]))

        # Tangential shear (+g_t) in Cartesian frame: g1 = -g_t cos(2phi), g2 = -g_t sin(2phi)
        gt1 = -G_STEP_EXT * math.cos(2.0 * float(phi[i]))
        gt2 = -G_STEP_EXT * math.sin(2.0 * float(phi[i]))

        for g_arm, target in (
            (gal0, imgs_ns),
            (gal0.shear(g1=gt1, g2=gt2), imgs_tp),
            (gal0.shear(g1=-gt1, g2=-gt2), imgs_tm),
        ):
            conv = galsim.Convolve([g_arm, psf], gsparams=gsp)
            im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset)
            target[i] = np.asarray(im.array, dtype=np.float32) + sky_stamps[i]
    return s0, {"psfs": psfs, "ns": imgs_ns, "tp": imgs_tp, "tm": imgs_tm}


def run_genshear_arm(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx_cen: np.ndarray,
    dy_cen: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run production decoupled gs_0.4_smooth (SNR>10, size>0.40, delta=0.05)."""
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([half + dy_cen, half + dx_cen])
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=np.zeros_like(imgs, dtype=bool),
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
        selection=GsSelection(snr=(10.0, 5000.0), size=(0.40, 15.0), delta=0.05),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    e = np.asarray(est.e, dtype=np.float64)
    R = np.asarray(est.R, dtype=np.float64)
    w = np.asarray(est.w, dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)
    r_iso = 0.5 * (R[:, 0, 0] + R[:, 1, 1])
    det = (flags == 0) & np.isfinite(e[:, 0]) & np.isfinite(e[:, 1]) & np.isfinite(r_iso) & (w > 0.0)
    return {
        "det": det,
        "w": np.where(det, w, 0.0),
        "e1": np.where(det, e[:, 0], np.nan),
        "e2": np.where(det, e[:, 1], np.nan),
        "R": np.where(det, r_iso, np.nan),
    }


def _metacal_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix Metacal on ns arm + single-arm GaussFit on tp/tm arms."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs_ns, imgs_tp, imgs_tm, psfs, dx_sub, dy_sub, sigma_sky, px_scale, obj_seeds = args
    n_c = len(imgs_ns)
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

    out: dict[str, np.ndarray] = {}
    for arm in ("ns", "1p", "1m", "2p", "2m", "tp", "tm"):
        out[f"det_{arm}"] = np.zeros(n_c, dtype=bool)
        out[f"e1_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"e2_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
    out["r_gamma_ns"] = np.full(n_c, np.nan, dtype=np.float64)

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    def _pass_mcal_cut(res: dict, t_psf: float) -> bool:
        if res.get("flags", 1) != 0:
            return False
        s2n = float(res.get("s2n", np.nan))
        t_gal = float(res.get("T", np.nan))
        g = res.get("g", [np.nan, np.nan])
        if not (np.isfinite(s2n) and np.isfinite(t_gal) and np.isfinite(g[0]) and np.isfinite(g[1])):
            return False
        return (s2n > 10.0) and (t_gal / max(t_psf, 1e-4) > 0.5)

    for i in range(n_c):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        sig = float(sigma_sky[i])
        sc = float(px_scale[i])
        im_ns = imgs_ns[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        wgt = np.full_like(im_ns, 1.0 / (sig * sig))
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        obs_ns = ngmix.Observation(image=im_ns, weight=wgt, jacobian=jac, psf=psf_obs)

        try:
            res_mc, _ = boot.go(obs_ns)
            t_psf_ns = float(res_mc["noshear"].get("T_psf", 0.35))
            for k_mc, k_out in (("noshear", "ns"), ("1p", "1p"), ("1m", "1m"), ("2p", "2p"), ("2m", "2m")):
                r_k = res_mc[k_mc]
                if _pass_mcal_cut(r_k, float(r_k.get("T_psf", t_psf_ns))):
                    out[f"det_{k_out}"][i] = True
                    out[f"e1_{k_out}"][i] = float(r_k["g"][0])
                    out[f"e2_{k_out}"][i] = float(r_k["g"][1])
            if out["det_ns"][i] and res_mc["1p"]["flags"] == 0 and res_mc["1m"]["flags"] == 0 and res_mc["2p"]["flags"] == 0 and res_mc["2m"]["flags"] == 0:
                r11 = (float(res_mc["1p"]["g"][0]) - float(res_mc["1m"]["g"][0])) / 0.02
                r22 = (float(res_mc["2p"]["g"][1]) - float(res_mc["2m"]["g"][1])) / 0.02
                out["r_gamma_ns"][i] = 0.5 * (r11 + r22)
        except Exception:
            continue

        # Single-arm GaussFit on external +g_t / -g_t arms (same PSF fit)
        try:
            psf_res = psf_runner.go(psf_obs)
            t_psf_ext = float(psf_res.get("T", 0.35))
            if psf_res.get("flags", 1) == 0:
                psf_obs_fit = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
                psf_obs_fit.set_gmix(psf_res.get_gmix())
                for arm_name, arr in (("tp", imgs_tp), ("tm", imgs_tm)):
                    im_a = arr[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
                    obs_a = ngmix.Observation(image=im_a, weight=wgt, jacobian=jac, psf=psf_obs_fit)
                    r_a = runner.go(obs_a)
                    if _pass_mcal_cut(r_a, t_psf_ext):
                        out[f"det_{arm_name}"][i] = True
                        out[f"e1_{arm_name}"][i] = float(r_a["g"][0])
                        out[f"e2_{arm_name}"][i] = float(r_a["g"][1])
        except Exception:
            pass

    return s0, out


def calibrate_pair_arrays_genshear(
    gs_ns: dict[str, np.ndarray],
    gs_tp: dict[str, np.ndarray],
    gs_tm: dict[str, np.ndarray],
    phi_gal: np.ndarray,
    n_pairs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pair-averaged response-calibrated (gt_tp, gt_tm, gt_0, gx_0) and pair det."""
    # Compute global mean response R_tot on detected objects in this ensemble
    det_ns = gs_ns["det"]
    det_tp = gs_tp["det"]
    det_tm = gs_tm["det"]
    w_ns = gs_ns["w"]
    r_mean = float(np.sum(w_ns[det_ns] * gs_ns["R"][det_ns]) / max(np.sum(w_ns[det_ns]), 1e-12))

    gt_ns, gx_ns = project_tangential_cross_shear(gs_ns["e1"], gs_ns["e2"], phi_gal)
    gt_tp, _ = project_tangential_cross_shear(gs_tp["e1"], gs_tp["e2"], phi_gal)
    gt_tm, _ = project_tangential_cross_shear(gs_tm["e1"], gs_tm["e2"], phi_gal)

    # Reshape to (n_pairs, 2) for 90-deg CRN cancellation
    d_ns = det_ns.reshape(n_pairs, 2)
    d_tp = det_tp.reshape(n_pairs, 2)
    d_tm = det_tm.reshape(n_pairs, 2)
    # Pair detection fraction (mean of 2 galaxies, or boolean per galaxy)
    # Return per-galaxy calibrated estimates so summarize_balrog_lens_halo_response works cleanly!
    # For 90-deg CRN noise cancellation, keep pairs where both 0 and 90-deg are detected for m/dgt,
    # while f_det uses per-galaxy detection!
    return (
        det_ns,
        np.where(det_tp, (gs_tp["w"] * gt_tp) / max(r_mean * np.mean(w_ns[det_ns]), 1e-12), np.nan),
        np.where(det_tm, (gs_tm["w"] * gt_tm) / max(r_mean * np.mean(w_ns[det_ns]), 1e-12), np.nan),
        np.where(det_ns, (w_ns * gt_ns) / max(r_mean * np.mean(w_ns[det_ns]), 1e-12), np.nan),
        np.where(det_ns, (w_ns * gx_ns) / max(r_mean * np.mean(w_ns[det_ns]), 1e-12), np.nan),
    )


def compute_mcal_r_tot(mc: dict[str, np.ndarray], mask: np.ndarray) -> float:
    """Compute Metacal total response R_gamma + R_sel on a subset mask."""
    ok_ns = mask & mc["det_ns"] & np.isfinite(mc["r_gamma_ns"])
    r_gam = float(np.mean(mc["r_gamma_ns"][ok_ns])) if np.any(ok_ns) else 0.7
    ok_1p = mask & mc["det_1p"] & mc["det_ns"]
    ok_1m = mask & mc["det_1m"] & mc["det_ns"]
    ok_2p = mask & mc["det_2p"] & mc["det_ns"]
    ok_2m = mask & mc["det_2m"] & mc["det_ns"]
    r_sel1 = (
        (float(np.mean(mc["e1_ns"][ok_1p])) - float(np.mean(mc["e1_ns"][ok_1m]))) / 0.02
        if (np.any(ok_1p) and np.any(ok_1m))
        else 0.0
    )
    r_sel2 = (
        (float(np.mean(mc["e2_ns"][ok_2p])) - float(np.mean(mc["e2_ns"][ok_2m]))) / 0.02
        if (np.any(ok_2p) and np.any(ok_2m))
        else 0.0
    )
    return r_gam + 0.5 * (r_sel1 + r_sel2)


def main() -> None:
    t0 = time.time()
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    rng = np.random.default_rng(SEED)

    lenses = load_all_lenses(t0)
    tiles = select_20_lens_overlapping_tiles(lenses, t0)
    del lenses
    gc.collect()

    # Load empirical Euclid DR1 S1-S4 morphology from Burst 9 (matching r1w15 exact schema)
    b9 = np.load(BURST9_NPZ, allow_pickle=True)
    hlr_list, n_list, e_list, snr_list = [], [], [], []
    for sname in SOURCE_BINS:
        h_s = np.asarray(b9[f"dr1_{sname}_hlr"], dtype=np.float64)
        n_s = np.asarray(b9[f"dr1_{sname}_n"], dtype=np.float64)
        e_s = np.asarray(b9[f"dr1_{sname}_e"], dtype=np.float64)
        snr_s = np.asarray(b9[f"dr1_{sname}_snr"], dtype=np.float64)
        ok = (
            np.isfinite(h_s) & (h_s >= 0.08) & (h_s <= 1.80)
            & np.isfinite(n_s) & np.isfinite(e_s)
            & np.isfinite(snr_s) & (snr_s >= 5.0) & (snr_s <= 350.0)
        )
        hlr_list.append(np.clip(h_s[ok], 0.10, 1.50))
        n_list.append(np.clip(n_s[ok], 0.50, 4.00))
        e_list.append(np.clip(e_s[ok], 0.0, 0.70))
        snr_list.append(snr_s[ok])
    dr1_hlr = np.concatenate(hlr_list)
    dr1_n = np.concatenate(n_list)
    dr1_e = np.concatenate(e_list)
    dr1_snr = np.concatenate(snr_list)
    log(f"Loaded {dr1_hlr.size:,} Euclid DR1 S1-S4 empirical galaxy morphologies from {BURST9_NPZ.name}", t0)

    # Extract real-sky stamps across all 20 tiles
    n_l = len(LENS_BINS)
    n_r = len(RADII_ARCSEC)
    halo_stamps_all = np.empty((N_TILES, n_l, n_r, N_PAIRS_PER_TILE_BIN_R, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    halo_phi_all = np.empty((N_TILES, n_l, n_r, N_PAIRS_PER_TILE_BIN_R), dtype=np.float64)
    halo_cblend_all = np.zeros((N_TILES, n_l, n_r, N_PAIRS_PER_TILE_BIN_R), dtype=bool)
    halo_rawbg_all = np.zeros((N_TILES, n_l, n_r, N_PAIRS_PER_TILE_BIN_R), dtype=np.float64)

    rand_stamps_all = np.empty((N_TILES, N_RAND_PAIRS_PER_TILE, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    rand_phi_all = np.empty((N_TILES, N_RAND_PAIRS_PER_TILE), dtype=np.float64)
    rand_cblend_all = np.zeros((N_TILES, N_RAND_PAIRS_PER_TILE), dtype=bool)

    for it, tinfo in enumerate(tiles):
        ext = extract_tile_stamps(tinfo, seed=SEED + 100 + it)
        halo_stamps_all[it] = ext["halo_stamps"]
        halo_phi_all[it] = ext["halo_phi"]
        halo_cblend_all[it] = ext["halo_center_blend"]
        halo_rawbg_all[it] = ext["halo_raw_bg_sigma"]
        rand_stamps_all[it] = ext["rand_stamps"]
        rand_phi_all[it] = ext["rand_phi"]
        rand_cblend_all[it] = ext["rand_center_blend"]
    log(f"Extracted real-sky lens-halo & control stamps across {N_TILES} CFIS tiles", t0)

    # Flatten into unified galaxy arrays: first halo (N_TILES * n_l * n_r * N_PAIRS * 2), then rand (N_TILES * N_RAND * 2)
    n_halo_pairs = N_TILES * n_l * n_r * N_PAIRS_PER_TILE_BIN_R
    n_rand_pairs = N_TILES * N_RAND_PAIRS_PER_TILE
    n_tot_pairs = n_halo_pairs + n_rand_pairs
    n_tot_gal = 2 * n_tot_pairs

    sky_pairs = np.concatenate(
        [
            halo_stamps_all.reshape(n_halo_pairs, STAMP_SIZE, STAMP_SIZE),
            rand_stamps_all.reshape(n_rand_pairs, STAMP_SIZE, STAMP_SIZE),
        ],
        axis=0,
    )
    phi_pairs = np.concatenate([halo_phi_all.reshape(n_halo_pairs), rand_phi_all.reshape(n_rand_pairs)], axis=0)

    # Tile metadata per pair
    tile_idx_halo = np.repeat(np.arange(N_TILES), n_l * n_r * N_PAIRS_PER_TILE_BIN_R)
    tile_idx_rand = np.repeat(np.arange(N_TILES), N_RAND_PAIRS_PER_TILE)
    tile_idx_pairs = np.concatenate([tile_idx_halo, tile_idx_rand], axis=0)
    tile_idx_gal = np.repeat(tile_idx_pairs, 2)

    iq_arr = np.array([float(t["iqfinal"]) for t in tiles], dtype=np.float64)
    sig_arr = np.array([float(t["sigma_sky_adu"]) for t in tiles], dtype=np.float64)
    sc_arr = np.array([float(t["pixel_scale"]) for t in tiles], dtype=np.float64)

    t_psf_gal = 2.0 * (iq_arr[tile_idx_gal] / 2.35482) ** 2
    e1_psf_gal = rng.normal(0.0, 0.015, size=n_tot_gal)
    e2_psf_gal = rng.normal(0.0, 0.015, size=n_tot_gal)
    sigma_sky_gal = sig_arr[tile_idx_gal]
    px_scale_gal = sc_arr[tile_idx_gal]

    # Sample DR1 morphology per pair, duplicate with 90-deg rotation (e1, e2) -> (-e1, -e2)
    idx_m = rng.integers(0, dr1_hlr.size, size=n_tot_pairs)
    hlr_p = dr1_hlr[idx_m]
    n_p = dr1_n[idx_m]
    e_abs_p = dr1_e[idx_m]
    snr_p = dr1_snr[idx_m]
    sig_gal_p = hlr_p / 1.18
    sig_psf_p = iq_arr[tile_idx_pairs] / 2.35482
    n_eff_pix_p = 4.0 * math.pi * (sig_gal_p**2 + sig_psf_p**2) / (sc_arr[tile_idx_pairs] ** 2)
    flux_p = snr_p * sig_arr[tile_idx_pairs] * np.sqrt(n_eff_pix_p)
    theta_e = rng.uniform(0.0, math.pi, size=n_tot_pairs)
    e1_p = e_abs_p * np.cos(2.0 * theta_e)
    e2_p = e_abs_p * np.sin(2.0 * theta_e)

    flux_gal = np.repeat(flux_p, 2)
    hlr_gal = np.repeat(hlr_p, 2)
    n_gal = np.repeat(n_p, 2)
    e1_gal = np.empty(n_tot_gal, dtype=np.float64)
    e2_gal = np.empty(n_tot_gal, dtype=np.float64)
    e1_gal[0::2], e1_gal[1::2] = e1_p, -e1_p
    e2_gal[0::2], e2_gal[1::2] = e2_p, -e2_p

    phi_gal = np.repeat(phi_pairs, 2)
    sky_gal = np.repeat(sky_pairs, 2, axis=0)
    dx_sub = np.repeat(rng.uniform(-0.5, 0.5, size=n_tot_pairs), 2)
    dy_sub = np.repeat(rng.uniform(-0.5, 0.5, size=n_tot_pairs), 2)
    # Decoupled 0.02" centroiding for gs_0.4_smooth (Wave 11/12 production winner)
    dx_cen_gs = dx_sub + rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC, size=n_tot_gal) / px_scale_gal
    dy_cen_gs = dy_sub + rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC, size=n_tot_gal) / px_scale_gal
    obj_seeds = rng.integers(1, 2**31 - 1, size=n_tot_gal, dtype=np.int64)

    # Render all 3 arms in parallel across workers
    log(f"Rendering {n_tot_gal:,} galaxies x 3 arms (ns, +g_t, -g_t) on {n_workers} workers...", t0)
    chunk_sz = max(256, (n_tot_gal + n_workers * 4 - 1) // (n_workers * 4))
    tasks = []
    for s0 in range(0, n_tot_gal, chunk_sz):
        s1 = min(n_tot_gal, s0 + chunk_sz)
        tasks.append(
            (
                s0,
                flux_gal[s0:s1],
                hlr_gal[s0:s1],
                n_gal[s0:s1],
                e1_gal[s0:s1],
                e2_gal[s0:s1],
                phi_gal[s0:s1],
                dx_sub[s0:s1],
                dy_sub[s0:s1],
                t_psf_gal[s0:s1],
                e1_psf_gal[s0:s1],
                e2_psf_gal[s0:s1],
                sky_gal[s0:s1],
                px_scale_gal[s0:s1],
            )
        )

    psfs_all = np.empty((n_tot_gal, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    imgs_ns = np.empty((n_tot_gal, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_tp = np.empty((n_tot_gal, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_tm = np.empty((n_tot_gal, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s0, res in ex.map(_render_chunk, tasks):
            s1 = s0 + len(res["psfs"])
            psfs_all[s0:s1] = res["psfs"]
            imgs_ns[s0:s1] = res["ns"]
            imgs_tp[s0:s1] = res["tp"]
            imgs_tm[s0:s1] = res["tm"]
    del sky_gal, sky_pairs
    gc.collect()
    log("Rendered all Balrog stamps!", t0)

    # 1. Measure decoupled gs_0.4_smooth on all 3 arms
    log("Running decoupled gs_0.4_smooth (0.02\" astrometric scatter)...", t0)
    gs_ns = run_genshear_arm(imgs_ns, psfs_all, dx_cen_gs, dy_cen_gs, sigma_sky_gal, px_scale_gal, obj_seeds)
    gs_tp = run_genshear_arm(imgs_tp, psfs_all, dx_cen_gs, dy_cen_gs, sigma_sky_gal, px_scale_gal, obj_seeds)
    gs_tm = run_genshear_arm(imgs_tm, psfs_all, dx_cen_gs, dy_cen_gs, sigma_sky_gal, px_scale_gal, obj_seeds)
    log("Finished gs_0.4_smooth!", t0)

    # 2. Measure mcal_0.707 on all 3 arms in parallel
    log(f"Running mcal_0.707 (5-branch Metacal on ns + GaussFit on tp/tm) on {n_workers} workers...", t0)
    mc_tasks = []
    for s0 in range(0, n_tot_gal, chunk_sz):
        s1 = min(n_tot_gal, s0 + chunk_sz)
        mc_tasks.append(
            (
                s0,
                imgs_ns[s0:s1],
                imgs_tp[s0:s1],
                imgs_tm[s0:s1],
                psfs_all[s0:s1],
                dx_sub[s0:s1],
                dy_sub[s0:s1],
                sigma_sky_gal[s0:s1],
                px_scale_gal[s0:s1],
                obj_seeds[s0:s1],
            )
        )

    mc_all: dict[str, np.ndarray] = {}
    for arm in ("ns", "1p", "1m", "2p", "2m", "tp", "tm"):
        mc_all[f"det_{arm}"] = np.zeros(n_tot_gal, dtype=bool)
        mc_all[f"e1_{arm}"] = np.full(n_tot_gal, np.nan, dtype=np.float64)
        mc_all[f"e2_{arm}"] = np.full(n_tot_gal, np.nan, dtype=np.float64)
    mc_all["r_gamma_ns"] = np.full(n_tot_gal, np.nan, dtype=np.float64)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s0, res in ex.map(_metacal_chunk, mc_tasks):
            s1 = s0 + len(res["det_ns"])
            for k, v in res.items():
                mc_all[k][s0:s1] = v
    log("Finished mcal_0.707!", t0)

    # Summarize both estimators: combined across L1-L5 AND per lens bin L1-L5
    n_halo_gal = 2 * n_halo_pairs
    n_rand_gal = 2 * n_rand_pairs
    halo_slice = slice(0, n_halo_gal)
    rand_slice = slice(n_halo_gal, n_tot_gal)

    def _summarize_estimator(name: str, is_gs: bool) -> dict[str, object]:
        if is_gs:
            # Global random-sky response calibration
            m_r = np.zeros(n_tot_gal, dtype=bool)
            m_r[rand_slice] = True
            ok_r = m_r & gs_ns["det"]
            w_bar_r = float(np.mean(gs_ns["w"][ok_r]))
            r_bar_r = float(np.sum(gs_ns["w"][ok_r] * gs_ns["R"][ok_r]) / max(np.sum(gs_ns["w"][ok_r]), 1e-12))

            gt_ns, gx_ns = project_tangential_cross_shear(gs_ns["e1"], gs_ns["e2"], phi_gal)
            gt_tp, _ = project_tangential_cross_shear(gs_tp["e1"], gs_tp["e2"], phi_gal)
            gt_tm, _ = project_tangential_cross_shear(gs_tm["e1"], gs_tm["e2"], phi_gal)

            # Use local halo-radius response R_tot(r) for realistic pipeline calibration
            det_all = gs_ns["det"].copy()
            g_tp_cal = np.full(n_tot_gal, np.nan, dtype=np.float64)
            g_tm_cal = np.full(n_tot_gal, np.nan, dtype=np.float64)
            g_0_cal = np.full(n_tot_gal, np.nan, dtype=np.float64)
            gx_0_cal = np.full(n_tot_gal, np.nan, dtype=np.float64)

            # Calibrate with global survey response (as in production 3x2pt, where R is global per source bin)
            denom = max(w_bar_r * r_bar_r, 1e-12)
            g_tp_cal = np.where(gs_tp["det"], (gs_tp["w"] * gt_tp) / denom, np.nan)
            g_tm_cal = np.where(gs_tm["det"], (gs_tm["w"] * gt_tm) / denom, np.nan)
            g_0_cal = np.where(gs_ns["det"], (gs_ns["w"] * gt_ns) / denom, np.nan)
            gx_0_cal = np.where(gs_ns["det"], (gs_ns["w"] * gx_ns) / denom, np.nan)
            r_global = r_bar_r
        else:
            m_r = np.zeros(n_tot_gal, dtype=bool)
            m_r[rand_slice] = True
            r_global = compute_mcal_r_tot(mc_all, m_r)
            gt_ns, gx_ns = project_tangential_cross_shear(mc_all["e1_ns"], mc_all["e2_ns"], phi_gal)
            gt_tp, _ = project_tangential_cross_shear(mc_all["e1_tp"], mc_all["e2_tp"], phi_gal)
            gt_tm, _ = project_tangential_cross_shear(mc_all["e1_tm"], mc_all["e2_tm"], phi_gal)
            det_all = mc_all["det_ns"].copy()
            g_tp_cal = np.where(mc_all["det_tp"], gt_tp / max(r_global, 1e-12), np.nan)
            g_tm_cal = np.where(mc_all["det_tm"], gt_tm / max(r_global, 1e-12), np.nan)
            g_0_cal = np.where(mc_all["det_ns"], gt_ns / max(r_global, 1e-12), np.nan)
            gx_0_cal = np.where(mc_all["det_ns"], gx_ns / max(r_global, 1e-12), np.nan)

        # Reshape halo arrays to (N_TILES, n_l, n_r, 2*N_PAIRS_PER_TILE_BIN_R)
        n_g_cell = 2 * N_PAIRS_PER_TILE_BIN_R
        det_h = det_all[halo_slice].reshape(N_TILES, n_l, n_r, n_g_cell)
        gtp_h = g_tp_cal[halo_slice].reshape(N_TILES, n_l, n_r, n_g_cell)
        gtm_h = g_tm_cal[halo_slice].reshape(N_TILES, n_l, n_r, n_g_cell)
        gt0_h = g_0_cal[halo_slice].reshape(N_TILES, n_l, n_r, n_g_cell)
        gx0_h = gx_0_cal[halo_slice].reshape(N_TILES, n_l, n_r, n_g_cell)

        det_r = det_all[rand_slice].reshape(N_TILES, 2 * N_RAND_PAIRS_PER_TILE)
        gtp_r = g_tp_cal[rand_slice].reshape(N_TILES, 2 * N_RAND_PAIRS_PER_TILE)
        gtm_r = g_tm_cal[rand_slice].reshape(N_TILES, 2 * N_RAND_PAIRS_PER_TILE)

        def _pack(s_obj) -> dict[str, object]:
            return {
                "theta_arcsec": s_obj.theta_arcsec.tolist(),
                "f_det": s_obj.f_det.tolist(),
                "f_det_err": s_obj.f_det_err.tolist(),
                "f_det_rel": s_obj.f_det_rel.tolist(),
                "f_det_rel_err": s_obj.f_det_rel_err.tolist(),
                "m_halo": s_obj.m_halo.tolist(),
                "m_halo_err": s_obj.m_halo_err.tolist(),
                "dm_halo": s_obj.dm_halo.tolist(),
                "dm_halo_err": s_obj.dm_halo_err.tolist(),
                "dgammat_add": s_obj.dgammat_add.tolist(),
                "dgammat_add_err": s_obj.dgammat_add_err.tolist(),
                "dgammac_add": s_obj.dgammac_add.tolist(),
                "dgammac_add_err": s_obj.dgammac_add_err.tolist(),
                "f_det_rand": s_obj.f_det_rand,
                "m_rand": s_obj.m_rand,
                "m_rand_err": s_obj.m_rand_err,
            }

        # Combined L1-L5 summary
        comb = summarize_balrog_lens_halo_response(
            RADII_ARCSEC,
            det_h.transpose(0, 2, 1, 3).reshape(N_TILES, n_r, n_l * n_g_cell),
            det_r,
            gtp_h.transpose(0, 2, 1, 3).reshape(N_TILES, n_r, n_l * n_g_cell),
            gtm_h.transpose(0, 2, 1, 3).reshape(N_TILES, n_r, n_l * n_g_cell),
            gt0_h.transpose(0, 2, 1, 3).reshape(N_TILES, n_r, n_l * n_g_cell),
            gx0_h.transpose(0, 2, 1, 3).reshape(N_TILES, n_r, n_l * n_g_cell),
            gtp_r,
            gtm_r,
            g_step=G_STEP_EXT,
        )
        per_bin = {}
        for il, lname in enumerate(LENS_BINS):
            per_bin[lname] = _pack(
                summarize_balrog_lens_halo_response(
                    RADII_ARCSEC,
                    det_h[:, il, :, :],
                    det_r,
                    gtp_h[:, il, :, :],
                    gtm_h[:, il, :, :],
                    gt0_h[:, il, :, :],
                    gx0_h[:, il, :, :],
                    gtp_r,
                    gtm_r,
                    g_step=G_STEP_EXT,
                )
            )

        log(
            f"  [{name}] R_global={r_global:.4f}, f_det_rand={comb.f_det_rand:.3f}, m_rand={comb.m_rand:+.4f}±{comb.m_rand_err:.4f}",
            t0,
        )
        for ir, r_a in enumerate(RADII_ARCSEC):
            log(
                f"    r={r_a:4.1f}\": f_rel={comb.f_det_rel[ir]:.3f}±{comb.f_det_rel_err[ir]:.3f}, "
                f"dm={comb.dm_halo[ir]:+.4f}±{comb.dm_halo_err[ir]:.4f}, "
                f"dgt={comb.dgammat_add[ir]:+.5f}±{comb.dgammat_add_err[ir]:.5f}, "
                f"dgx={comb.dgammac_add[ir]:+.5f}±{comb.dgammac_add_err[ir]:.5f}",
                t0,
            )

        return {"r_global": r_global, "combined_L1_L5": _pack(comb), "per_lens_bin": per_bin}

    payload = {
        "meta": {
            "description": "Curiosity Delta Burst 22 Stage 2: 20-tile real-sky Euclid DR1 Balrog lens-halo shear-response stress test (gs_0.4_smooth decoupled 0.02\" vs mcal_0.707)",
            "blinding": "HARD BLINDING WALL: Strictly synthetic/injected Balrog sources on real UNIONS sky backgrounds around L1-L5 lens positions; ZERO real UNIONS shear (e1, e2); ZERO Euclid Q1",
            "n_tiles": N_TILES,
            "tile_ids": [t["tile_id"] for t in tiles],
            "tile_iqfinal": [float(t["iqfinal"]) for t in tiles],
            "radii_arcsec": RADII_ARCSEC.tolist(),
            "n_pairs_per_tile_bin_r": N_PAIRS_PER_TILE_BIN_R,
            "n_rand_pairs_per_tile": N_RAND_PAIRS_PER_TILE,
            "g_step_ext": G_STEP_EXT,
            "astrom_decoupled_arcsec": ASTROM_DECOUPLED_ARCSEC,
            "center_blend_frac_by_r": np.mean(halo_cblend_all, axis=(0, 1, 3)).tolist(),
            "center_blend_frac_rand": float(np.mean(rand_cblend_all)),
            "median_raw_bg_sigma_by_r": np.median(halo_rawbg_all, axis=(0, 1, 3)).tolist(),
        },
        "gs_0.4_smooth": _summarize_estimator("gs_0.4_smooth", is_gs=True),
        "mcal_0.707": _summarize_estimator("mcal_0.707", is_gs=False),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} kB)", t0)


if __name__ == "__main__":
    main()
