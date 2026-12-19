#!/usr/bin/env python3
"""Curiosity Delta Burst 22 (Stage 1): Empirical UNIONS vs Euclid DR1 Radial
Boost Factors B_ij(theta) and MegaCam Lens-Light Source Obscuration (184 deg^2).

HARD BLINDING WALL:
- Reads ONLY sky coordinates (RA, Dec), lensing weights (w_des), tomographic bin
  IDs (TOM_BIN_ID), frostz photo-z/photometry, survey properties, and Euclid DR1
  Wide North MER/VIS catalogs (ZERO Euclid Q1!).
- NEVER reads, touches, logs, or saves real UNIONS galaxy shear (e1, e2).
- Uses $SLURM_TMPDIR for any temporary intermediates (zero /scratch usage).
"""

from __future__ import annotations

import gc
import glob
import json
import os
import sys
import time
from pathlib import Path

from astropy.io import fits
import h5py
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import treecorr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.measure.lens_obscuration_boost import (  # noqa: E402
    compute_jackknife_boost_decomposition,
)

# Strictly Euclid DR1 ONLY — NEVER Euclid Q1!
DR1_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl_mix50")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
SP_H5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")
B5_MASK_NPZ = Path("/project/6001537/cmurray/holiday_watershed/data/delta_burst5_spike_ghost_mask_nside4096.npz")
L5_BRIGHT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river4/data/l5_unwise_bright_clean_lens_cat.npz")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst22_stage1_boost_obscuration.json")

FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
BIT_TIER2_RECOMMENDED = (1 << 0) | (1 << 1)

LENS_BINS = ("L1", "L2", "L3", "L4", "L5_unwise_bright")
SOURCE_BINS = ("S1", "S2", "S3", "S4")
MIN_SEP_ARCMIN = 0.05  # 3.0 arcsec
MAX_SEP_ARCMIN = 30.0  # 30.0 arcmin
N_THETA_BINS = 18
N_PATCHES = 25
SEED = 2026121822


def log(msg: str, t0: float) -> None:
    print(f"[burst22-s1 {time.time() - t0:6.1f}s] {msg}", flush=True)


def compute_composite_depth_and_seeing(
    sp_features: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Match sp_validation depth_invariant_selection.compute_composite_depth_and_seeing."""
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
    """Exact production opt_4bin_strat_q70 depth-stratified quality selector."""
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
    """Apply Delta Burst 5b NSIDE=4096 tier2_recommended bright-star bitmask."""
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


def in_sorted_pixels(ra_deg: np.ndarray, dec_deg: np.ndarray, pix_sorted: np.ndarray, nside: int = 1024) -> np.ndarray:
    """Return boolean mask for sky positions falling in sorted HEALPix pixel array."""
    pix = hp.ang2pix(nside, ra_deg.astype(np.float64), dec_deg.astype(np.float64), lonlat=True)
    pos = np.searchsorted(pix_sorted, pix)
    return (pos < pix_sorted.size) & (pix_sorted[np.minimum(pos, pix_sorted.size - 1)] == pix)


def sky_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def load_euclid_dr1_north_h225(t0: float) -> dict[str, np.ndarray]:
    """Load strictly Euclid DR1 Wide North (north_h225, ~184 deg^2). ZERO Q1!"""
    fits_files = sorted(glob.glob(str(DR1_H225_DIR / "*.fits")))
    assert len(fits_files) > 0, f"No DR1 FITS files found in {DR1_H225_DIR}"
    ra_l, dec_l, fv_l, phz_l = [], [], [], []
    for fp in fits_files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int16)
            detq = np.asarray(d["m_det_quality_flag"], dtype=np.int16)
            pl = np.asarray(d["m_point_like_prob"], dtype=np.float32)
            st = np.asarray(d["cl_phz_star_prob"], dtype=np.float32)
            fv = np.asarray(d["pz_flux_vis_unif"], dtype=np.float32)
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            # Clean extended galaxy selection (reject spurious, stars, non-finite)
            ok = (
                (spur == 0)
                & (detq == 0)
                & (pl < 0.5)
                & (st < 0.5)
                & np.isfinite(ra)
                & np.isfinite(dec)
                & np.isfinite(fv)
                & (fv > 0.0)
            )
            ra_l.append(ra[ok])
            dec_l.append(dec[ok])
            fv_l.append(fv[ok])
            phz_l.append(np.asarray(d["pz_phz_median"], dtype=np.float32)[ok])
    out = {
        "ra": np.concatenate(ra_l),
        "dec": np.concatenate(dec_l),
        "flux_vis": np.concatenate(fv_l),
        "phz": np.concatenate(phz_l),
    }
    pix1024 = np.unique(hp.ang2pix(1024, out["ra"], out["dec"], lonlat=True))
    area_deg2 = float(pix1024.size * hp.nside2pixarea(1024, degrees=True))
    out["pix1024"] = pix1024
    out["area_deg2"] = area_deg2
    log(f"Loaded Euclid DR1 north_h225 galaxies: {out['ra'].size:,} over {area_deg2:.2f} deg^2", t0)
    return out


def load_lenses_in_footprint(
    common_pix1024: np.ndarray, t0: float
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    """Load exact L1-L4 (opt_4bin_strat_q70) and L5_unwise_bright inside common footprint.
    HARD BLINDING WALL: Reads ONLY RA, Dec from SHAPE_FITS (ZERO shear columns!).
    """
    with h5py.File(SP_H5, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = np.sort(fp_pix[clean_5b])
    # Map clean_5b ordering for depth/seeing
    ord_5b = np.argsort(fp_pix[clean_5b])
    sp_5b = all_sp_mat[clean_5b][ord_5b]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    del all_sp_mat, sp_5b
    gc.collect()

    pq_files = sorted(glob.glob(str(FROSTZ_DIR / "phot_full_learnt_mix50_*.parquet")))
    assert len(pq_files) == 16, f"Expected 16 frostz parquet parts, got {len(pq_files)}"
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

    # Map row -> ONLY RA, Dec from SHAPE_FITS (ZERO e1, e2!)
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

    # Apply Burst 5b bright-star mask on full 5b before quality ranking
    b5_ok = apply_burst5b_mask(ra_5b, dec_5b, B5_MASK_NPZ)
    ra_5b = ra_5b[b5_ok]
    dec_5b = dec_5b[b5_ok]
    z50_5b = z50_5b[b5_ok]
    sig_5b = sig_5b[b5_ok]
    odds_5b = odds_5b[b5_ok]
    idx_5b = idx_5b[b5_ok]

    sel_mat = select_depth_stratified_quality(
        z50_5b, sig_5b, odds_5b, depth_5b[idx_5b], seeing_5b[idx_5b]
    )
    in_common = in_sorted_pixels(ra_5b, dec_5b, common_pix1024, nside=1024)

    lenses: dict[str, dict[str, np.ndarray]] = {}
    for b, bname in enumerate(("L1", "L2", "L3", "L4")):
        m = sel_mat[:, b] & in_common
        lenses[bname] = {
            "ra": ra_5b[m].copy(),
            "dec": dec_5b[m].copy(),
            "w": np.ones(int(np.sum(m)), dtype=np.float64),
        }
        log(f"  {bname} in DR1∩clean_5b: {lenses[bname]['ra'].size:,} lenses", t0)

    # Load L5_unwise_bright
    l5 = np.load(L5_BRIGHT_NPZ, allow_pickle=True)
    l5_ra = np.asarray(l5["ra"], dtype=np.float64)
    l5_dec = np.asarray(l5["dec"], dtype=np.float64)
    l5_w = np.asarray(l5["w_sys"], dtype=np.float64)
    l5_pix_wise = np.sort(np.unique(np.asarray(l5["pix_5b_wise"], dtype=np.int64)))
    l5_common_pix = np.intersect1d(common_pix1024, l5_pix_wise)
    m5 = (
        in_sorted_pixels(l5_ra, l5_dec, l5_common_pix, nside=1024)
        & apply_burst5b_mask(l5_ra, l5_dec, B5_MASK_NPZ)
        & np.isfinite(l5_w)
        & (l5_w > 0.0)
    )
    lenses["L5_unwise_bright"] = {
        "ra": l5_ra[m5].copy(),
        "dec": l5_dec[m5].copy(),
        "w": l5_w[m5].copy(),
    }
    log(
        f"  L5_unwise_bright in DR1∩pix_5b_wise: {lenses['L5_unwise_bright']['ra'].size:,} lenses "
        f"({l5_common_pix.size * hp.nside2pixarea(1024, degrees=True):.2f} deg^2)",
        t0,
    )
    return lenses, l5_common_pix


def load_unions_sources_in_footprint(
    common_pix1024: np.ndarray, t0: float
) -> dict[str, dict[str, np.ndarray]]:
    """Load UNIONS S1-S4 source positions and w_des ONLY inside common_pix1024.
    HARD BLINDING WALL: NEVER reads e1 or e2 columns!
    """
    ra_bins: list[list[np.ndarray]] = [[] for _ in range(4)]
    dec_bins: list[list[np.ndarray]] = [[] for _ in range(4)]
    w_bins: list[list[np.ndarray]] = [[] for _ in range(4)]

    chunk_size = 20_000_000
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        nrows = int(hdul[1].header["NAXIS2"])
        data = hdul[1].data
        for s0 in range(0, nrows, chunk_size):
            s1 = min(nrows, s0 + chunk_size)
            tb = np.asarray(data["TOM_BIN_ID"][s0:s1], dtype=np.int16)
            m_tb = (tb >= 1) & (tb <= 4)
            if not np.any(m_tb):
                continue
            ra = np.asarray(data["RA"][s0:s1], dtype=np.float64)[m_tb]
            dec = np.asarray(data["Dec"][s0:s1], dtype=np.float64)[m_tb]
            in_fp = in_sorted_pixels(ra, dec, common_pix1024, nside=1024)
            if not np.any(in_fp):
                continue
            ra_f = ra[in_fp]
            dec_f = dec[in_fp]
            tb_f = tb[m_tb][in_fp]
            w_f = np.asarray(data["w_des"][s0:s1], dtype=np.float64)[m_tb][in_fp]
            b5_ok = apply_burst5b_mask(ra_f, dec_f, B5_MASK_NPZ) & np.isfinite(w_f) & (w_f > 0.0)
            ra_f, dec_f, tb_f, w_f = ra_f[b5_ok], dec_f[b5_ok], tb_f[b5_ok], w_f[b5_ok]
            for j in range(4):
                mj = tb_f == (j + 1)
                if np.any(mj):
                    ra_bins[j].append(ra_f[mj])
                    dec_bins[j].append(dec_f[mj])
                    w_bins[j].append(w_f[mj])

    out: dict[str, dict[str, np.ndarray]] = {}
    for j, sname in enumerate(SOURCE_BINS):
        out[sname] = {
            "ra": np.concatenate(ra_bins[j]),
            "dec": np.concatenate(dec_bins[j]),
            "w": np.concatenate(w_bins[j]),
        }
        log(f"  UNIONS {sname} in DR1∩clean_5b (NO shear read): {out[sname]['ra'].size:,} sources", t0)
    return out


def generate_uniform_randoms_in_pixels(
    pix_sorted: np.ndarray, n_target: int, rng: np.random.Generator, t0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Generate uniform random points strictly inside NSIDE=1024 pixels + Burst 5b mask."""
    theta_p, phi_p = hp.pix2ang(1024, pix_sorted)
    ra_p = np.rad2deg(phi_p)
    dec_p = 90.0 - np.rad2deg(theta_p)
    ra_min, ra_max = float(np.min(ra_p) - 0.2), float(np.max(ra_p) + 0.2)
    sin_min = float(np.sin(np.deg2rad(np.min(dec_p) - 0.2)))
    sin_max = float(np.sin(np.deg2rad(np.max(dec_p) + 0.2)))

    ra_acc, dec_acc = [], []
    n_got = 0
    batch = max(n_target * 2, 500_000)
    while n_got < n_target:
        ra_c = rng.uniform(ra_min, ra_max, size=batch)
        dec_c = np.rad2deg(np.arcsin(rng.uniform(sin_min, sin_max, size=batch)))
        ok = in_sorted_pixels(ra_c, dec_c, pix_sorted, nside=1024)
        if np.any(ok):
            ra_c, dec_c = ra_c[ok], dec_c[ok]
            ok2 = apply_burst5b_mask(ra_c, dec_c, B5_MASK_NPZ)
            if np.any(ok2):
                ra_acc.append(ra_c[ok2])
                dec_acc.append(dec_c[ok2])
                n_got += int(np.sum(ok2))
    ra_out = np.concatenate(ra_acc)[:n_target]
    dec_out = np.concatenate(dec_acc)[:n_target]
    log(f"Generated {ra_out.size:,} uniform randoms inside {pix_sorted.size:,} pixels + Burst 5b mask", t0)
    return ra_out, dec_out


def calibrate_dr1_s1_to_s4_bins(
    dr1: dict[str, np.ndarray],
    unions_src: dict[str, dict[str, np.ndarray]],
    t0: float,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object]]:
    """Cross-match UNIONS S1-S4 positions to Euclid DR1 to define depth- and
    photo-z-matched Euclid DR1 S1-S4 galaxy samples (plus depth-matched all-galaxy sample).
    """
    xyz_d = sky_to_unit_xyz(dr1["ra"], dr1["dec"])
    tree_d = cKDTree(xyz_d)
    chord_1arcsec = 2.0 * np.sin(0.5 * np.deg2rad(1.0 / 3600.0))

    match_stats: dict[str, object] = {}
    phz_medians = []
    fvis_q10 = []
    rng = np.random.default_rng(SEED + 7)
    for sname in SOURCE_BINS:
        ra_s = unions_src[sname]["ra"]
        dec_s = unions_src[sname]["dec"]
        # Subsample up to 150k per bin for fast, exact distribution calibration
        if ra_s.size > 150_000:
            idx = rng.choice(ra_s.size, size=150_000, replace=False)
            ra_q, dec_q = ra_s[idx], dec_s[idx]
        else:
            ra_q, dec_q = ra_s, dec_s
        dist, hit = tree_d.query(sky_to_unit_xyz(ra_q, dec_q), k=1, distance_upper_bound=chord_1arcsec, workers=-1)
        ok = np.isfinite(dist) & (hit < dr1["ra"].size)
        h_idx = hit[ok]
        fv_m = dr1["flux_vis"][h_idx]
        pz_m = dr1["phz"][h_idx]
        pz_fin = pz_m[np.isfinite(pz_m) & (pz_m > 0.0) & (pz_m < 3.0)]
        q10_fv = float(np.quantile(fv_m, 0.10))
        q50_fv = float(np.quantile(fv_m, 0.50))
        med_pz = float(np.median(pz_fin))
        phz_medians.append(med_pz)
        fvis_q10.append(q10_fv)
        match_stats[sname] = {
            "match_rate_1arcsec": float(np.mean(ok)),
            "dr1_phz_median": med_pz,
            "dr1_phz_q16": float(np.quantile(pz_fin, 0.16)),
            "dr1_phz_q84": float(np.quantile(pz_fin, 0.84)),
            "dr1_flux_vis_q10": q10_fv,
            "dr1_flux_vis_q50": q50_fv,
        }
        log(
            f"  Cross-match {sname} -> DR1: rate={np.mean(ok):.3f}, "
            f"med(phz)={med_pz:.3f}, q10(flux_vis)={q10_fv:.4f}",
            t0,
        )

    # Calibrated photo-z edges at midpoints between S1-S4 DR1 medians
    e12 = 0.5 * (phz_medians[0] + phz_medians[1])
    e23 = 0.5 * (phz_medians[1] + phz_medians[2])
    e34 = 0.5 * (phz_medians[2] + phz_medians[3])
    phz_edges = [0.05, e12, e23, e34, 2.50]
    match_stats["calibrated_dr1_phz_edges"] = phz_edges
    log(f"  Calibrated DR1 photo-z edges: {[round(x, 4) for x in phz_edges]}", t0)

    dr1_bins: dict[str, dict[str, np.ndarray]] = {}
    phz = dr1["phz"]
    fv = dr1["flux_vis"]
    for j, sname in enumerate(SOURCE_BINS):
        m = (
            np.isfinite(phz)
            & (phz >= phz_edges[j])
            & (phz < phz_edges[j + 1])
            & (fv >= fvis_q10[j])
        )
        dr1_bins[sname] = {
            "ra": dr1["ra"][m].copy(),
            "dec": dr1["dec"][m].copy(),
            "w": np.ones(int(np.sum(m)), dtype=np.float64),
        }
        log(f"  DR1 {sname}-matched: {dr1_bins[sname]['ra'].size:,} galaxies", t0)

    # Depth-matched all-galaxy DR1 sample (photo-z-independent check)
    fv_all_cut = float(np.min(fvis_q10))
    m_all = fv >= fv_all_cut
    dr1_bins["S_all"] = {
        "ra": dr1["ra"][m_all].copy(),
        "dec": dr1["dec"][m_all].copy(),
        "w": np.ones(int(np.sum(m_all)), dtype=np.float64),
    }
    match_stats["dr1_all_flux_vis_cut"] = fv_all_cut
    log(f"  DR1 S_all depth-matched: {dr1_bins['S_all']['ra'].size:,} galaxies", t0)
    return dr1_bins, match_stats


def extract_loo_patch_weights(
    nn: treecorr.NNCorrelation, n_patches: int, n_bins: int
) -> np.ndarray:
    """Extract exact leave-one-patch-out pair-weight sums of shape (n_patches, n_bins)."""
    total = np.zeros(n_bins, dtype=np.float64)
    touch = np.zeros((n_patches, n_bins), dtype=np.float64)
    for (p1, p2), corr in nn.results.items():
        w = np.asarray(corr.weight, dtype=np.float64)
        total += w
        touch[p1] += w
        if p2 != p1:
            touch[p2] += w
    return total[None, :] - touch


def compute_patch_weight_sums(cat: treecorr.Catalog, n_patches: int) -> np.ndarray:
    """Total weight per patch for leave-one-patch-out normalization."""
    p = np.asarray(cat.patch, dtype=np.int64)
    w = np.ones(p.size, dtype=np.float64) if cat.w is None else np.asarray(cat.w, dtype=np.float64)
    sums = np.bincount(p, weights=w, minlength=n_patches).astype(np.float64)
    return float(np.sum(sums)) - sums


def run_nn_pair(
    cat1: treecorr.Catalog,
    cat2: treecorr.Catalog,
    num_threads: int,
    n_patches: int = N_PATCHES,
) -> tuple[np.ndarray, np.ndarray]:
    """Run TreeCorr NNCorrelation with patch output enabled."""
    nn = treecorr.NNCorrelation(
        min_sep=MIN_SEP_ARCMIN,
        max_sep=MAX_SEP_ARCMIN,
        nbins=N_THETA_BINS,
        sep_units="arcmin",
        bin_slop=0.05,
        num_threads=num_threads,
    )
    nn.process(cat1, cat2, low_mem=False)
    loo = extract_loo_patch_weights(nn, n_patches, N_THETA_BINS)
    return np.asarray(nn.meanr, dtype=np.float64), loo


def main() -> None:
    t0 = time.time()
    num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    rng = np.random.default_rng(SEED)

    dr1_raw = load_euclid_dr1_north_h225(t0)

    # Build exact common clean_5b ∩ DR1 footprint
    with h5py.File(SP_H5, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
    pix_5b = np.sort(fp_pix[clean_5b])
    common_pix = np.intersect1d(pix_5b, dr1_raw["pix1024"])
    common_area_deg2 = float(common_pix.size * hp.nside2pixarea(1024, degrees=True))
    log(f"Common clean_5b ∩ Euclid DR1 north_h225 footprint: {common_area_deg2:.2f} deg^2 ({common_pix.size:,} px)", t0)

    # Filter DR1 galaxies to common footprint + Burst 5b mask
    m_dr1 = in_sorted_pixels(dr1_raw["ra"], dr1_raw["dec"], common_pix, nside=1024) & apply_burst5b_mask(
        dr1_raw["ra"], dr1_raw["dec"], B5_MASK_NPZ
    )
    dr1 = {k: v[m_dr1] for k, v in dr1_raw.items() if isinstance(v, np.ndarray) and v.shape[0] == m_dr1.size}
    del dr1_raw
    gc.collect()
    log(f"Euclid DR1 clean galaxies in common masked footprint: {dr1['ra'].size:,}", t0)

    lenses, l5_common_pix = load_lenses_in_footprint(common_pix, t0)
    unions_src = load_unions_sources_in_footprint(common_pix, t0)
    dr1_src, match_stats = calibrate_dr1_s1_to_s4_bins(dr1, unions_src, t0)
    del dr1
    gc.collect()

    # Build combined S_all for UNIONS (photo-z-independent check)
    unions_src["S_all"] = {
        "ra": np.concatenate([unions_src[s]["ra"] for s in SOURCE_BINS]),
        "dec": np.concatenate([unions_src[s]["dec"] for s in SOURCE_BINS]),
        "w": np.concatenate([unions_src[s]["w"] for s in SOURCE_BINS]),
    }

    # Generate uniform randoms for L1-L4 (common_pix) and L5 (l5_common_pix)
    ra_r, dec_r = generate_uniform_randoms_in_pixels(common_pix, 280_000, rng, t0)
    ra_r5, dec_r5 = generate_uniform_randoms_in_pixels(l5_common_pix, 240_000, rng, t0)

    # Shared k-means patch centers for L1-L4 (73.5 deg^2) and dedicated 10-patch centers for L5 (12.7 deg^2)
    n_patches_l5 = 10
    cat_r_base = treecorr.Catalog(ra=ra_r, dec=dec_r, ra_units="deg", dec_units="deg", npatch=N_PATCHES)
    patch_centers = cat_r_base.patch_centers
    cat_r5 = treecorr.Catalog(ra=ra_r5, dec=dec_r5, ra_units="deg", dec_units="deg", npatch=n_patches_l5)
    patch_centers_l5 = cat_r5.patch_centers
    w_r_loo = compute_patch_weight_sums(cat_r_base, N_PATCHES)
    w_r5_loo = compute_patch_weight_sums(cat_r5, n_patches_l5)

    # Build TreeCorr catalogs for lenses and sources (weighted + unweighted UNIONS, DR1)
    cat_lens = {
        lname: treecorr.Catalog(
            ra=lenses[lname]["ra"],
            dec=lenses[lname]["dec"],
            w=lenses[lname]["w"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers_l5 if lname == "L5_unwise_bright" else patch_centers,
        )
        for lname in LENS_BINS
    }
    w_lens_loo = {
        lname: compute_patch_weight_sums(
            cat_lens[lname], n_patches_l5 if lname == "L5_unwise_bright" else N_PATCHES
        )
        for lname in LENS_BINS
    }

    all_s_keys = list(SOURCE_BINS) + ["S_all"]
    cat_u_w = {
        s: treecorr.Catalog(
            ra=unions_src[s]["ra"],
            dec=unions_src[s]["dec"],
            w=unions_src[s]["w"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )
        for s in all_s_keys
    }
    cat_u_unw = {
        s: treecorr.Catalog(
            ra=unions_src[s]["ra"],
            dec=unions_src[s]["dec"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )
        for s in all_s_keys
    }
    cat_d = {
        s: treecorr.Catalog(
            ra=dr1_src[s]["ra"],
            dec=dr1_src[s]["dec"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers,
        )
        for s in all_s_keys
    }
    # L5-patch-matched source catalogs (exact 10-patch jackknife on L5 footprint)
    cat_u_w_l5 = {
        s: treecorr.Catalog(
            ra=unions_src[s]["ra"],
            dec=unions_src[s]["dec"],
            w=unions_src[s]["w"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers_l5,
        )
        for s in all_s_keys
    }
    cat_u_unw_l5 = {
        s: treecorr.Catalog(
            ra=unions_src[s]["ra"],
            dec=unions_src[s]["dec"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers_l5,
        )
        for s in all_s_keys
    }
    cat_d_l5 = {
        s: treecorr.Catalog(
            ra=dr1_src[s]["ra"],
            dec=dr1_src[s]["dec"],
            ra_units="deg",
            dec_units="deg",
            patch_centers=patch_centers_l5,
        )
        for s in all_s_keys
    }

    # Precompute DR correlations (shared across L1-L4, and separate for L5)
    log("Computing DR pair counts for UNIONS (w_des & unweighted) and Euclid DR1...", t0)
    dr_u_w, dr_u_unw, dr_d = {}, {}, {}
    dr5_u_w, dr5_u_unw, dr5_d = {}, {}, {}
    theta_ref = None
    for s in all_s_keys:
        th, dr_u_w[s] = run_nn_pair(cat_r_base, cat_u_w[s], num_threads, N_PATCHES)
        _, dr_u_unw[s] = run_nn_pair(cat_r_base, cat_u_unw[s], num_threads, N_PATCHES)
        _, dr_d[s] = run_nn_pair(cat_r_base, cat_d[s], num_threads, N_PATCHES)
        _, dr5_u_w[s] = run_nn_pair(cat_r5, cat_u_w_l5[s], num_threads, n_patches_l5)
        _, dr5_u_unw[s] = run_nn_pair(cat_r5, cat_u_unw_l5[s], num_threads, n_patches_l5)
        _, dr5_d[s] = run_nn_pair(cat_r5, cat_d_l5[s], num_threads, n_patches_l5)
        if theta_ref is None:
            theta_ref = th
        log(f"  DR done for {s}", t0)

    # Compute DD and exact jackknife boost/obscuration decomposition for all 20 pairs + S_all
    results_pairs: dict[str, dict[str, object]] = {}
    for lname in LENS_BINS:
        is_l5 = lname == "L5_unwise_bright"
        n_p = n_patches_l5 if is_l5 else N_PATCHES
        norm_loo = (w_r5_loo if is_l5 else w_r_loo) / np.maximum(w_lens_loo[lname], 1e-12)
        cu_w = cat_u_w_l5 if is_l5 else cat_u_w
        cu_unw = cat_u_unw_l5 if is_l5 else cat_u_unw
        cd = cat_d_l5 if is_l5 else cat_d
        for s in all_s_keys:
            th, dd_u_w = run_nn_pair(cat_lens[lname], cu_w[s], num_threads, n_p)
            _, dd_u_unw = run_nn_pair(cat_lens[lname], cu_unw[s], num_threads, n_p)
            _, dd_d = run_nn_pair(cat_lens[lname], cd[s], num_threads, n_p)

            dec_w = compute_jackknife_boost_decomposition(
                th,
                dd_u_w,
                dr5_u_w[s] if is_l5 else dr_u_w[s],
                dd_d,
                dr5_d[s] if is_l5 else dr_d[s],
                norm_ground_jk=norm_loo,
                norm_space_jk=norm_loo,
            )
            dec_unw = compute_jackknife_boost_decomposition(
                th,
                dd_u_unw,
                dr5_u_unw[s] if is_l5 else dr_u_unw[s],
                dd_d,
                dr5_d[s] if is_l5 else dr_d[s],
                norm_ground_jk=norm_loo,
                norm_space_jk=norm_loo,
            )
            key = f"{lname}x{s}"
            results_pairs[key] = {
                "lens_bin": lname,
                "source_bin": s,
                "theta_arcmin": dec_w.theta_arcmin.tolist(),
                "b_unions_w": dec_w.b_ground.tolist(),
                "b_unions_w_err": dec_w.b_ground_err.tolist(),
                "b_unions_unw": dec_unw.b_ground.tolist(),
                "b_unions_unw_err": dec_unw.b_ground_err.tolist(),
                "b_dr1": dec_w.b_space.tolist(),
                "b_dr1_err": dec_w.b_space_err.tolist(),
                "physical_boost_dr1": dec_w.physical_boost.tolist(),
                "physical_boost_dr1_err": dec_w.physical_boost_err.tolist(),
                "ratio_unions_w_to_dr1": dec_w.ratio_ground_to_space.tolist(),
                "ratio_unions_w_to_dr1_err": dec_w.ratio_err.tolist(),
                "obscuration_w": dec_w.obscuration.tolist(),
                "obscuration_w_err": dec_w.obscuration_err.tolist(),
                "obscuration_unw": dec_unw.obscuration.tolist(),
                "obscuration_unw_err": dec_unw.obscuration_err.tolist(),
            }
            log(
                f"  {key:24s} | 3.6\": B_U={dec_w.b_ground[0]:.3f}, B_DR1={dec_w.b_space[0]:.3f}, "
                f"obs={dec_w.obscuration[0]:+.3f}±{dec_w.obscuration_err[0]:.3f} | "
                f"15-30': B_U={np.mean(dec_w.b_ground[-3:]):.4f}, B_DR1={np.mean(dec_w.b_space[-3:]):.4f}",
                t0,
            )

    payload = {
        "meta": {
            "description": "Curiosity Delta Burst 22 Stage 1: Empirical UNIONS vs Euclid DR1 radial boost factors and MegaCam lens-light source obscuration",
            "blinding": "HARD BLINDING WALL: positions/weights/photometry ONLY; ZERO real UNIONS shear (e1, e2) touched; Euclid DR1 ONLY (ZERO Q1)",
            "common_area_deg2": common_area_deg2,
            "l5_area_deg2": float(l5_common_pix.size * hp.nside2pixarea(1024, degrees=True)),
            "min_sep_arcmin": MIN_SEP_ARCMIN,
            "max_sep_arcmin": MAX_SEP_ARCMIN,
            "n_theta_bins": N_THETA_BINS,
            "n_jackknife_patches": N_PATCHES,
            "lens_counts": {k: int(v["ra"].size) for k, v in lenses.items()},
            "unions_source_counts": {k: int(v["ra"].size) for k, v in unions_src.items()},
            "dr1_source_counts": {k: int(v["ra"].size) for k, v in dr1_src.items()},
            "dr1_crossmatch_calibration": match_stats,
        },
        "pairs": results_pairs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} kB)", t0)


if __name__ == "__main__":
    main()
