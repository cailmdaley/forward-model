#!/usr/bin/env python3
"""Curiosity Delta Burst 26 (Stage 2): Direct Real-Sky Empty-Pixel Measurement of
Radial Sky-Background Moats around Foreground `frostz` Lenses (`L1-L5`) & Bright
Galaxies on >= 20 UNIONS CFIS MegaCam `r`-band Coadd Tiles.

HARD BLINDING WALL:
- Strictly EMPTY-SKY PIXELS outside 2.5-sigma 6-px-dilated image SExtractor-style source masks!
- NEVER loads or touches real UNIONS galaxy ellipticities or real galaxy shear!
- Uses ONLY lens & bright-galaxy sky positions + magnitudes (Euclid DR1 MER + frostz).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
import os
from pathlib import Path
import sys
import time

from astropy.io import fits
from astropy.wcs import WCS
import h5py
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "sky_background_forensics.py"
_spec = importlib.util.spec_from_file_location("sky_background_forensics", _mod_path)
assert _spec is not None and _spec.loader is not None
_sbf = importlib.util.module_from_spec(_spec)
sys.modules["sky_background_forensics"] = _sbf
_spec.loader.exec_module(_sbf)

SIGN_CONVENTION_NOTE = _sbf.SIGN_CONVENTION_NOTE
estimate_blank_sky_mesh = _sbf.estimate_blank_sky_mesh
measure_radial_empty_sky_profile = _sbf.measure_radial_empty_sky_profile

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
DR1_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl_mix50")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
SP_H5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")
B5_MASK_NPZ = Path("/project/6001537/cmurray/holiday_watershed/data/delta_burst5_spike_ghost_mask_nside4096.npz")
L5_BRIGHT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river4/data/l5_unwise_bright_clean_lens_cat.npz")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage2_real_sky_moats.json")

LENS_BINS = ("L1", "L2", "L3", "L4", "L5_unwise_bright")
FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
BIT_TIER2_RECOMMENDED = (1 << 0) | (1 << 1)

# 13 log-spaced radial bins from 5" to 180" (~0.03 - 1.5 Mpc/h)
R_EDGES_ARCSEC = np.array(
    [5.0, 7.0, 10.0, 14.0, 19.0, 26.0, 35.0, 48.0, 65.0, 88.0, 120.0, 150.0, 180.0],
    dtype=np.float64,
)
R_MID_ARCSEC = np.sqrt(R_EDGES_ARCSEC[:-1] * R_EDGES_ARCSEC[1:])
N_R = R_MID_ARCSEC.size

N_NORTH_TILES = 16
N_SOUTH_TILES = 16
DEC_SPLIT_DEG = 57.0
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
SEED = 2026121827


def log(msg: str, t0: float) -> None:
    print(f"[burst26-s2 {time.time() - t0:6.1f}s] {msg}", flush=True)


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


def load_frostz_lenses_and_bright_gals(t0: float) -> dict[str, dict[str, np.ndarray]]:
    """Load strictly RA, Dec, mref for frostz L1-L5 lenses + bright r<20 galaxies (ZERO shear!)."""
    with h5py.File(SP_H5, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        fnames = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    ord_5b = np.argsort(fp_pix[clean_5b])
    pix_5b = fp_pix[clean_5b][ord_5b]
    sp_5b = all_sp_mat[clean_5b][ord_5b]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, fnames)
    del all_sp_mat, sp_5b

    bm = np.load(B5_MASK_NPZ)
    b5_nside = int(bm["nside"])
    b5_pix = np.asarray(bm["pix"], dtype=np.int64)
    b5_bitmask = np.asarray(bm["bitmask"], dtype=np.uint32)
    b5_nest = str(bm["ordering"]).upper().startswith("N")
    b5_bad_pix = np.sort(b5_pix[(b5_bitmask & BIT_TIER2_RECOMMENDED) != 0])

    def _b5_keep(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        pix = hp.ang2pix(b5_nside, np.radians(90.0 - dec_deg), np.radians(ra_deg), nest=b5_nest)
        idx_s = np.searchsorted(b5_bad_pix, pix)
        is_bad = (idx_s < b5_bad_pix.size) & (b5_bad_pix[np.minimum(idx_s, max(b5_bad_pix.size - 1, 0))] == pix)
        return ~is_bad

    pq_files = sorted(glob.glob(str(FROSTZ_DIR / "phot_full_learnt_mix50_*.parquet")))
    rows_l, z50_l, sig_l, odds_l, mref_l = [], [], [], [], []
    bright_rows_185, bright_rows_200 = [], []
    for pf in pq_files:
        tbl = pq.read_table(pf, columns=["row", "z50", "z16", "z84", "odds", "mref", "nband", "fail"])
        fail = tbl["fail"].to_numpy(zero_copy_only=False).astype(bool)
        nb = tbl["nband"].to_numpy(zero_copy_only=False)
        mref = tbl["mref"].to_numpy(zero_copy_only=False).astype(np.float32)
        z50 = tbl["z50"].to_numpy(zero_copy_only=False).astype(np.float32)
        rows = tbl["row"].to_numpy(zero_copy_only=False).astype(np.int64)

        b1 = (~fail) & (nb >= 3) & (mref > 14.0) & (mref < 18.5)
        b2 = (~fail) & (nb >= 3) & (mref >= 18.5) & (mref < 20.0)
        if np.any(b1):
            bright_rows_185.append(rows[b1])
        if np.any(b2):
            bright_rows_200.append(rows[b2])

        keep = (~fail) & (nb >= 3) & (mref > 17.5) & (mref < 22.5) & (z50 >= 0.20) & (z50 < 0.85)
        if not np.any(keep):
            continue
        z16 = tbl["z16"].to_numpy(zero_copy_only=False).astype(np.float32)[keep]
        z84 = tbl["z84"].to_numpy(zero_copy_only=False).astype(np.float32)[keep]
        z50_k = z50[keep]
        rows_l.append(rows[keep])
        z50_l.append(z50_k)
        sig_l.append((0.5 * (z84 - z16) / (1.0 + z50_k)).astype(np.float32))
        odds_l.append(tbl["odds"].to_numpy(zero_copy_only=False).astype(np.float32)[keep])
        mref_l.append(mref[keep])

    fr_rows = np.concatenate(rows_l)
    z50_all = np.concatenate(z50_l)
    sig_all = np.concatenate(sig_l)
    odds_all = np.concatenate(odds_l)
    mref_all = np.concatenate(mref_l)
    br1_rows = np.concatenate(bright_rows_185) if bright_rows_185 else np.empty(0, dtype=np.int64)
    br2_rows = np.concatenate(bright_rows_200) if bright_rows_200 else np.empty(0, dtype=np.int64)

    # Strictly RA and Dec ONLY from SHAPE_FITS (ZERO shear columns!)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        br1_ra, br1_dec = ra_full[br1_rows].astype(np.float64), dec_full[br1_rows].astype(np.float64)
        br2_ra, br2_dec = ra_full[br2_rows].astype(np.float64), dec_full[br2_rows].astype(np.float64)
        del ra_full, dec_full

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_5b_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_5b_raw < pix_5b.size) & (pix_5b[np.minimum(idx_5b_raw, pix_5b.size - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b].astype(np.float64)
    dec_5b = fr_dec[in_5b].astype(np.float64)
    z50_5b = z50_all[in_5b]
    sig_5b = sig_all[in_5b]
    odds_5b = odds_all[in_5b]
    mref_5b = mref_all[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)

    b5_ok = _b5_keep(ra_5b, dec_5b)
    ra_5b, dec_5b = ra_5b[b5_ok], dec_5b[b5_ok]
    z50_5b, sig_5b, odds_5b, mref_5b, idx_5b = (
        z50_5b[b5_ok], sig_5b[b5_ok], odds_5b[b5_ok], mref_5b[b5_ok], idx_5b[b5_ok]
    )
    sel4 = select_depth_stratified_quality(z50_5b, sig_5b, odds_5b, depth_5b[idx_5b], seeing_5b[idx_5b])

    out: dict[str, dict[str, np.ndarray]] = {}
    for b in range(4):
        m = sel4[:, b]
        out[f"L{b+1}"] = {"ra": ra_5b[m].copy(), "dec": dec_5b[m].copy(), "rmag": mref_5b[m].copy()}

    l5 = np.load(L5_BRIGHT_NPZ, allow_pickle=True)
    ra5 = np.asarray(l5["ra"], dtype=np.float64)
    dec5 = np.asarray(l5["dec"], dtype=np.float64)
    m5 = _b5_keep(ra5, dec5)
    out["L5_unwise_bright"] = {"ra": ra5[m5].copy(), "dec": dec5[m5].copy(), "rmag": np.full(int(np.sum(m5)), np.nan)}

    m_b1 = _b5_keep(br1_ra, br1_dec)
    m_b2 = _b5_keep(br2_ra, br2_dec)
    out["bright_r_lt_18p5"] = {"ra": br1_ra[m_b1], "dec": br1_dec[m_b1], "rmag": np.full(int(np.sum(m_b1)), 18.0)}
    out["bright_r_18p5_20"] = {"ra": br2_ra[m_b2], "dec": br2_dec[m_b2], "rmag": np.full(int(np.sum(m_b2)), 19.2)}

    # Brightness split across L1-L4 lenses (mref < 20.5 vs >= 20.5)
    any_l14 = np.any(sel4, axis=1)
    m_br = any_l14 & (mref_5b < 20.5)
    m_fa = any_l14 & (mref_5b >= 20.5)
    out["frostz_bright_lt20p5"] = {"ra": ra_5b[m_br].copy(), "dec": dec_5b[m_br].copy(), "rmag": mref_5b[m_br].copy()}
    out["frostz_faint_ge20p5"] = {"ra": ra_5b[m_fa].copy(), "dec": dec_5b[m_fa].copy(), "rmag": mref_5b[m_fa].copy()}

    log(
        "Loaded frostz lenses + bright galaxies: "
        + ", ".join(f"{k}={len(v['ra']):,}" for k, v in out.items()),
        t0,
    )
    return out


def select_tiles(
    lenses: dict[str, dict[str, np.ndarray]], t0: float
) -> list[dict[str, object]]:
    """Select 32 diverse CFIS r-band coadd tiles overlapping frostz L1-L5 (16 High-Dec + 16 Low-Dec)."""
    l2_ra, l2_dec = lenses["L2"]["ra"], lenses["L2"]["dec"]
    l5_ra, l5_dec = lenses["L5_unwise_bright"]["ra"], lenses["L5_unwise_bright"]["dec"]

    north_cands: list[dict[str, object]] = []
    south_cands: list[dict[str, object]] = []

    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                iq = float(hdr.get("IQFINAL", np.nan))
                ra0 = float(hdr["CRVAL1"])
                dec0 = float(hdr["CRVAL2"])
                sat = float(hdr.get("SATURATE", 9000.0))
                cd11 = abs(float(hdr.get("CD1_1", -0.18577 / 3600.0)))
                cd22 = abs(float(hdr.get("CD2_2", 0.18577 / 3600.0)))
                px_scale = 0.5 * (cd11 + cd22) * 3600.0
                if not (np.isfinite(iq) and 0.45 <= iq <= 0.95):
                    continue
        except Exception:
            continue

        cosd = max(math.cos(math.radians(dec0)), 0.15)
        n_l2 = int(np.sum((np.abs(l2_dec - dec0) < 0.30) & (np.abs(l2_ra - ra0) * cosd < 0.30)))
        if n_l2 < 100:
            continue
        n_l5 = int(np.sum((np.abs(l5_dec - dec0) < 0.30) & (np.abs(l5_ra - ra0) * cosd < 0.30)))
        if n_l5 < 3:
            continue

        is_north = dec0 >= DEC_SPLIT_DEG
        entry = {
            "path": str(p),
            "name": p.name,
            "iqfinal": iq,
            "ra": ra0,
            "dec": dec0,
            "sat": sat,
            "px_scale": px_scale,
            "region": "high_dec_north" if is_north else "low_dec_south",
            "n_l2": n_l2,
            "n_l5": n_l5,
        }
        if is_north:
            north_cands.append(entry)
        else:
            south_cands.append(entry)

    north_cands.sort(key=lambda d: (float(d["dec"]), float(d["ra"])))
    south_cands.sort(key=lambda d: (float(d["dec"]), float(d["ra"])))

    chosen: list[dict[str, object]] = []
    if north_cands:
        idx_n = np.linspace(0, len(north_cands) - 1, min(N_NORTH_TILES, len(north_cands)), dtype=int)
        chosen.extend([north_cands[int(i)] for i in np.unique(idx_n)])
    if south_cands:
        idx_s = np.linspace(0, len(south_cands) - 1, min(N_SOUTH_TILES, len(south_cands)), dtype=int)
        chosen.extend([south_cands[int(i)] for i in np.unique(idx_s)])

    log(
        f"Selected {len(chosen)} CFIS tiles: "
        f"{sum(1 for c in chosen if c['region'] == 'high_dec_north')} High-Dec (>={DEC_SPLIT_DEG} deg) + "
        f"{sum(1 for c in chosen if c['region'] == 'low_dec_south')} Low-Dec (<{DEC_SPLIT_DEG} deg) "
        f"(Dec [{min(c['dec'] for c in chosen):.1f}, {max(c['dec'] for c in chosen):.1f}])",
        t0,
    )
    return chosen


def _process_one_tile(args: tuple) -> dict[str, object]:
    """Measure global blank-sky mesh & radial empty-sky profiles on one CFIS tile."""
    os.environ["OMP_NUM_THREADS"] = "1"
    tile_idx, tinfo, tile_objs, tile_dr1 = args
    rng = np.random.default_rng(SEED + tile_idx * 101)
    sat = float(tinfo["sat"])
    px_scale = float(tinfo["px_scale"])

    with fits.open(tinfo["path"], memmap=True) as hdul:
        hdr = hdul[0].header
        img = np.asarray(hdul[0].data, dtype=np.float64)
        wcs = WCS(hdr)

    ny, nx = img.shape
    valid = np.isfinite(img) & (img != 0.0) & (img < sat * 0.85)
    # 1. Image-level SExtractor-style source mask (2.5-sigma smoothed + 6-px dilation)
    sub_v = img[500 : ny - 500 : 4, 500 : nx - 500 : 4]
    sub_m = valid[500 : ny - 500 : 4, 500 : nx - 500 : 4]
    med0 = float(np.median(sub_v[sub_m]))
    q16 = float(np.percentile(sub_v[sub_m], 15.865525393145708))
    sig0 = max(med0 - q16, 0.5)

    sm = ndimage.gaussian_filter(np.where(valid, img - med0, 0.0), sigma=1.5)
    sm_sig = sig0 / (2.0 * math.sqrt(math.pi) * 1.5)
    src_mask = (sm > 2.5 * sm_sig) | (~valid) | ((img - med0) < -5.0 * sig0)
    src_mask = ndimage.binary_dilation(src_mask, iterations=6)

    # 2. Additional Euclid DR1 MER source mask on DR1-overlapping tiles
    n_dr1_masked = 0
    if tile_dr1 is not None and len(tile_dr1["ra"]) > 0:
        x_d, y_d = wcs.all_world2pix(tile_dr1["ra"], tile_dr1["dec"], 0)
        in_tile = (x_d >= 0) & (x_d < nx) & (y_d >= 0) & (y_d < ny)
        x_d = x_d[in_tile]
        y_d = y_d[in_tile]
        kron_arc = np.clip(tile_dr1["kron_px_vis"][in_tile] * 0.1, 0.5, 12.0)
        vis_m = tile_dr1["vis_mag"][in_tile]
        # Mask radius: max(2.0 * kron, 2.2"), enlarged for bright VIS < 19 sources
        r_arc = np.maximum(2.0 * kron_arc, 2.2)
        r_arc = np.where(vis_m < 19.0, np.maximum(r_arc, 6.0), r_arc)
        r_px = np.clip(r_arc / px_scale, 8.0, 60.0)
        n_dr1_masked = int(x_d.size)
        for xd, yd, rp in zip(x_d, y_d, r_px):
            ir = int(math.ceil(rp))
            ix0 = max(0, int(xd) - ir)
            ix1 = min(nx, int(xd) + ir + 1)
            iy0 = max(0, int(yd) - ir)
            iy1 = min(ny, int(yd) + ir + 1)
            yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
            src_mask[iy0:iy1, ix0:ix1] |= ((xx - xd) ** 2 + (yy - yd) ** 2) <= (rp * rp)

    empty_mask = (~src_mask) & valid
    # Exclude 200-px tile border from empty_mask to avoid SWarp edge artifacts
    empty_mask[:200, :] = False
    empty_mask[-200:, :] = False
    empty_mask[:, :200] = False
    empty_mask[:, -200:] = False

    # 3. 128-px clipped-median blank-sky mesh
    mesh_res = estimate_blank_sky_mesh(img, empty_mask, cell_size=128)
    sig_sky = mesh_res.lower_tail_sigma
    # Residual relative to global tile blank-sky median (preserves 10"-180" SWarp moats!)
    res_global_sigma = (img - mesh_res.global_blank_median) / sig_sky
    # Residual after 128-px blank-sky mesh subtraction
    res_mesh_sigma = (img - mesh_res.mesh_bg) / sig_sky
    # Raw coadd blank-sky median in sigma units (coadd zero-point residual)
    coadd_global_med_sigma = mesh_res.global_blank_median / sig_sky
    coadd_global_mean_sigma = mesh_res.global_blank_mean / sig_sky

    # Project all target object catalogues to tile pixels (keep interior margin >= 1000 px so 180"=969 px fits)
    margin = 1000
    obj_px: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname, cdict in tile_objs.items():
        if len(cdict["ra"]) == 0:
            obj_px[cname] = (np.empty(0), np.empty(0))
            continue
        xp, yp = wcs.all_world2pix(cdict["ra"], cdict["dec"], 0)
        keep = (xp >= margin) & (xp < nx - margin) & (yp >= margin) & (yp < ny - margin)
        # Cap at 400 objects per class per tile for balanced speed & S/N
        idx_k = np.where(keep)[0]
        if idx_k.size > 400:
            idx_k = rng.choice(idx_k, size=400, replace=False)
        obj_px[cname] = (xp[idx_k], yp[idx_k])

    # Add bright Euclid DR1 VIS galaxies (<18.5 and 18.5-20.0) if available and frostz had no r_mag
    if tile_dr1 is not None and len(tile_dr1["ra"]) > 0 and len(obj_px["bright_r_lt_18p5"][0]) < 20:
        x_d, y_d = wcs.all_world2pix(tile_dr1["ra"], tile_dr1["dec"], 0)
        vm = tile_dr1["vis_mag"]
        in_m = (x_d >= margin) & (x_d < nx - margin) & (y_d >= margin) & (y_d < ny - margin)
        for cname, lo, hi in (("bright_r_lt_18p5", 13.5, 18.5), ("bright_r_18p5_20", 18.5, 20.0)):
            idx_b = np.where(in_m & (vm >= lo) & (vm < hi))[0]
            if idx_b.size > 400:
                idx_b = rng.choice(idx_b, size=400, replace=False)
            obj_px[cname] = (x_d[idx_b], y_d[idx_b])

    # Matched random sky points (null control, 400 per tile)
    rx = rng.uniform(margin, nx - margin, size=400)
    ry = rng.uniform(margin, ny - margin, size=400)
    obj_px["random_null"] = (rx, ry)

    # Measure coadd-minus-mesh at random vs lens positions
    def _sample_mesh_sigma(xp: np.ndarray, yp: np.ndarray) -> float:
        if xp.size == 0:
            return float("nan")
        vals = (mesh_res.global_blank_median - mesh_res.mesh_bg[yp.astype(int), xp.astype(int)]) / sig_sky
        return float(np.mean(vals))

    profiles_global: dict[str, dict[str, list]] = {}
    profiles_mesh: dict[str, dict[str, list]] = {}
    mesh_at_obj: dict[str, float] = {}
    n_objs_used: dict[str, int] = {}

    for cname, (xp, yp) in obj_px.items():
        n_objs_used[cname] = int(xp.size)
        mesh_at_obj[cname] = _sample_mesh_sigma(xp, yp)
        sb, _, npix = measure_radial_empty_sky_profile(
            res_global_sigma, empty_mask, xp, yp, R_EDGES_ARCSEC, pixel_scale=px_scale
        )
        sb_m, _, npix_m = measure_radial_empty_sky_profile(
            res_mesh_sigma, empty_mask, xp, yp, R_EDGES_ARCSEC, pixel_scale=px_scale
        )
        profiles_global[cname] = {"sum_b": sb.tolist(), "n_pix": npix.tolist()}
        profiles_mesh[cname] = {"sum_b": sb_m.tolist(), "n_pix": npix_m.tolist()}

    return {
        "tile_name": tinfo["name"],
        "region": tinfo["region"],
        "ra": float(tinfo["ra"]),
        "dec": float(tinfo["dec"]),
        "iqfinal": float(tinfo["iqfinal"]),
        "sig_sky": float(sig_sky),
        "blank_fraction": float(mesh_res.blank_fraction),
        "n_dr1_masked": n_dr1_masked,
        "coadd_global_med_sigma": float(coadd_global_med_sigma),
        "coadd_global_mean_sigma": float(coadd_global_mean_sigma),
        "mesh_rms_sigma": float(mesh_res.mesh_rms_sigma),
        "mesh_at_obj": mesh_at_obj,
        "n_objs_used": n_objs_used,
        "profiles_global": profiles_global,
        "profiles_mesh": profiles_mesh,
    }


def aggregate_jk_profiles(
    tile_results: list[dict[str, object]], key: str, class_names: list[str]
) -> dict[str, dict[str, object]]:
    """Combine per-tile `(sum_b, n_pix)` with leave-one-tile-out jackknife uncertainties."""
    n_t = len(tile_results)
    out: dict[str, dict[str, object]] = {}
    for cname in class_names:
        sum_mat = np.array([r[key][cname]["sum_b"] for r in tile_results], dtype=np.float64)
        pix_mat = np.array([r[key][cname]["n_pix"] for r in tile_results], dtype=np.float64)
        n_obj_tot = int(sum(r["n_objs_used"][cname] for r in tile_results))
        tot_sum = np.sum(sum_mat, axis=0)
        tot_pix = np.sum(pix_mat, axis=0)
        mean_full = np.where(tot_pix > 0, tot_sum / np.maximum(tot_pix, 1.0), np.nan)

        if n_t >= 2:
            jk = np.empty((n_t, N_R), dtype=np.float64)
            for t in range(n_t):
                s_loo = tot_sum - sum_mat[t]
                p_loo = tot_pix - pix_mat[t]
                jk[t] = np.where(p_loo > 0, s_loo / np.maximum(p_loo, 1.0), np.nan)
            jk_mean = np.nanmean(jk, axis=0)
            jk_err = np.sqrt(((n_t - 1.0) / n_t) * np.nansum((jk - jk_mean[None, :]) ** 2, axis=0))
        else:
            jk_err = np.zeros(N_R, dtype=np.float64)

        out[cname] = {
            "r_edges_arcsec": R_EDGES_ARCSEC.tolist(),
            "r_mid_arcsec": R_MID_ARCSEC.tolist(),
            "mean_b_sigma": mean_full.tolist(),
            "err_b_sigma": jk_err.tolist(),
            "n_pixels": tot_pix.astype(int).tolist(),
            "n_objects": n_obj_tot,
        }
    return out


def main() -> None:
    t0 = time.time()
    lenses = load_frostz_lenses_and_bright_gals(t0)
    tiles = select_tiles(lenses, t0)

    # Pre-slice catalogues per tile so workers stay lean in memory
    tasks = []
    for it, tinfo in enumerate(tiles):
        ra0, dec0 = float(tinfo["ra"]), float(tinfo["dec"])
        cosd = max(math.cos(math.radians(dec0)), 0.15)
        dra = 0.45 / cosd
        ddec = 0.45

        tile_objs: dict[str, dict[str, np.ndarray]] = {}
        for cname, cdict in lenses.items():
            m = (np.abs(cdict["dec"] - dec0) < ddec) & (np.abs(cdict["ra"] - ra0) < dra)
            tile_objs[cname] = {"ra": cdict["ra"][m], "dec": cdict["dec"][m]}

        tasks.append((it, tinfo, tile_objs, None))

    log(f"Processing {len(tiles)} CFIS tiles on {N_WORKERS} workers (strictly empty-sky pixels)...", t0)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        tile_results = list(ex.map(_process_one_tile, tasks))
    log("Finished all tile empty-sky measurements!", t0)

    class_names = list(LENS_BINS) + [
        "frostz_bright_lt20p5",
        "frostz_faint_ge20p5",
        "bright_r_lt_18p5",
        "bright_r_18p5_20",
        "random_null",
    ]
    # Also add combined L2+L3 vs L1+L4+L5 groups
    for r in tile_results:
        for pkey in ("profiles_global", "profiles_mesh"):
            for gname, members in (("L2_L3_combined", ("L2", "L3")), ("L1_L4_L5_combined", ("L1", "L4", "L5_unwise_bright"))):
                sb = np.sum([r[pkey][m]["sum_b"] for m in members], axis=0)
                npix = np.sum([r[pkey][m]["n_pix"] for m in members], axis=0)
                r[pkey][gname] = {"sum_b": sb.tolist(), "n_pix": npix.tolist()}
        r["n_objs_used"]["L2_L3_combined"] = r["n_objs_used"]["L2"] + r["n_objs_used"]["L3"]
        r["n_objs_used"]["L1_L4_L5_combined"] = r["n_objs_used"]["L1"] + r["n_objs_used"]["L4"] + r["n_objs_used"]["L5_unwise_bright"]

    all_classes = class_names + ["L2_L3_combined", "L1_L4_L5_combined"]
    north_res = [r for r in tile_results if r["region"] == "high_dec_north"]
    south_res = [r for r in tile_results if r["region"] == "low_dec_south"]

    summary = {
        "meta": {
            "burst": "delta-burst26-stage2",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "n_tiles_total": len(tile_results),
            "n_tiles_high_dec_north": len(north_res),
            "n_tiles_low_dec_south": len(south_res),
            "dec_split_deg": DEC_SPLIT_DEG,
            "r_edges_arcsec": R_EDGES_ARCSEC.tolist(),
            "r_mid_arcsec": R_MID_ARCSEC.tolist(),
            "blinding": "HARD BLINDING WALL: strictly empty-sky pixels outside 2.5-sigma 6-px-dilated image source masks; zero real galaxy shear.",
            "walltime_s": round(time.time() - t0, 1),
        },
        "global_blank_sky_stats": {
            "mean_coadd_blank_med_sigma": float(np.mean([r["coadd_global_med_sigma"] for r in tile_results])),
            "std_coadd_blank_med_sigma": float(np.std([r["coadd_global_med_sigma"] for r in tile_results])),
            "mean_coadd_blank_mean_sigma": float(np.mean([r["coadd_global_mean_sigma"] for r in tile_results])),
            "mean_mesh_rms_sigma": float(np.mean([r["mesh_rms_sigma"] for r in tile_results])),
            "mean_blank_fraction": float(np.mean([r["blank_fraction"] for r in tile_results])),
        },
        "all_tiles_global_sub": aggregate_jk_profiles(tile_results, "profiles_global", all_classes),
        "all_tiles_mesh_sub": aggregate_jk_profiles(tile_results, "profiles_mesh", all_classes),
        "high_dec_north_global_sub": aggregate_jk_profiles(north_res, "profiles_global", all_classes) if north_res else {},
        "low_dec_south_global_sub": aggregate_jk_profiles(south_res, "profiles_global", all_classes) if south_res else {},
        "per_tile_summary": [
            {k: v for k, v in r.items() if k not in ("profiles_global", "profiles_mesh")}
            for r in tile_results
        ],
    }

    for cname in ("random_null", "L1", "L2", "L3", "L4", "L5_unwise_bright", "bright_r_lt_18p5"):
        p = summary["all_tiles_global_sub"][cname]
        b_arr = np.asarray(p["mean_b_sigma"])
        e_arr = np.asarray(p["err_b_sigma"])
        # Report inner (5-14"), mid (19-48"), outer (88-180") averages
        log(
            f"  [{cname:17s}] N={p['n_objects']:5d} | "
            f"5-14\": {np.nanmean(b_arr[:3]):+.5f}+/-{np.nanmean(e_arr[:3]):.5f} | "
            f"19-48\": {np.nanmean(b_arr[4:7]):+.5f}+/-{np.nanmean(e_arr[4:7]):.5f} | "
            f"88-180\": {np.nanmean(b_arr[9:]):+.5f}+/-{np.nanmean(e_arr[9:]):.5f} sig",
            t0,
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} kB)", t0)


if __name__ == "__main__":
    main()
