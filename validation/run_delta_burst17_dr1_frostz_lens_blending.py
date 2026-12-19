#!/usr/bin/env python3
"""Curiosity Delta Burst 17 (Stage 1): Euclid DR1 MER/VIS Unrecognized Blending,
6-arcsec unWISE Crowding, and DESI DR1 Photo-z Forensics in UNIONS frostz Lenses (L1-L5).

HARD BLINDING WALL:
- Reads ONLY sky coordinates (RA, Dec), frostz photo-z/photometry, survey properties,
  Euclid DR1 MER/VIS catalogs (ZERO Q1!), and DESI DR1 spec-z.
- NEVER loads, computes, logs, or saves real UNIONS galaxy shear (e1, e2) or cosmology.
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

import h5py
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.redshift.lens_blending_forensics import (  # noqa: E402
    angular_sep_arcsec,
    chord_from_arcsec,
    classify_lens_blending_and_crowding,
    compute_photoz_metrics,
    compute_photoz_stratified_forensics,
    count_random_annulus_neighbors,
    crowding_systematics_correlations,
    generate_shifted_randoms,
    sky_to_unit_xyz,
    summarize_bin_blending,
)

# Data paths (strictly Euclid DR1 ONLY — NEVER Euclid Q1!)
DR1_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
DR1_WIDE_VIS25_FILES = [
    Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b28.parquet"),
    Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b41.parquet"),
    Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b47.parquet"),
    Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b57.parquet"),
]
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl_mix50")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
SP_H5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")
B5_MASK_NPZ = Path("/project/6001537/cmurray/holiday_watershed/data/delta_burst5_spike_ghost_mask_nside4096.npz")
L5_BRIGHT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river4/data/l5_unwise_bright_clean_lens_cat.npz")
DESI_SPEC_NPZ = Path("/project/6001537/cmurray/zsed_unions/data/spec.npz")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst17_dr1_frostz_lens_blending.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst17_dr1_frostz_lens_samples.npz")

FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)
# BIT_TIER2_RECOMMENDED from sp_validation/bright_star_mask.py (BIT_TIER2_SPIKES | BIT_GHOST_RING_G8 = 3)
BIT_TIER2_RECOMMENDED = (1 << 0) | (1 << 1)


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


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
            # Rank sig_z ascending, -odds ascending (higher odds is better)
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


def load_euclid_dr1_north_h225(t0: float) -> dict[str, np.ndarray]:
    """Load strictly Euclid DR1 Wide North (north_h225, 183.9 deg^2). ZERO Q1!"""
    fits_files = sorted(glob.glob(str(DR1_H225_DIR / "*.fits")))
    assert len(fits_files) > 0, f"No DR1 FITS files found in {DR1_H225_DIR}"
    ra_l, dec_l, fv_l, fh_l, pl_l, st_l, phz_l = [], [], [], [], [], [], []
    for fp in fits_files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int16)
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            ok = (spur == 0) & np.isfinite(ra) & np.isfinite(dec)
            ra_l.append(ra[ok])
            dec_l.append(dec[ok])
            fv_l.append(np.asarray(d["pz_flux_vis_unif"], dtype=np.float32)[ok])
            fh_l.append(np.asarray(d["pz_flux_h_unif"], dtype=np.float32)[ok])
            pl_l.append(np.asarray(d["m_point_like_prob"], dtype=np.float32)[ok])
            st_l.append(np.asarray(d["cl_phz_star_prob"], dtype=np.float32)[ok])
            phz_l.append(np.asarray(d["pz_phz_median"], dtype=np.float32)[ok])
    out = {
        "ra": np.concatenate(ra_l),
        "dec": np.concatenate(dec_l),
        "flux_vis": np.concatenate(fv_l),
        "flux_h": np.concatenate(fh_l),
        "point_like_prob": np.concatenate(pl_l),
        "star_prob": np.concatenate(st_l),
        "phz": np.concatenate(phz_l),
    }
    pix1024 = np.unique(hp.ang2pix(1024, out["ra"], out["dec"], lonlat=True))
    area_deg2 = float(pix1024.size * hp.nside2pixarea(1024, degrees=True))
    out["pix1024"] = pix1024
    out["area_deg2"] = area_deg2
    log(f"Loaded Euclid DR1 north_h225: {out['ra'].size:,} clean sources over {area_deg2:.2f} deg^2", t0)
    return out


def load_frostz_l1_to_l4_in_footprint(dr1_pix1024: np.ndarray, t0: float) -> dict[str, dict[str, np.ndarray]]:
    """Reconstruct exact production opt_4bin_strat_q70 (L1-L4) on full clean_5b footprint,
    then slice to Euclid DR1 north_h225 footprint. STRICTLY NO SHEAR COLUMNS READ!
    """
    with h5py.File(SP_H5, "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    depth_5b, seeing_5b = compute_composite_depth_and_seeing(sp_5b, feat_names)
    del all_sp_mat, sp_5b
    gc.collect()

    # Load frostz p3_deep_akl_mix50 parquet parts (photometry/photo-z only)
    pq_files = sorted(glob.glob(str(FROSTZ_DIR / "phot_full_learnt_mix50_*.parquet")))
    assert len(pq_files) == 16, f"Expected 16 frostz parquet parts, got {len(pq_files)}"
    rows_l, z50_l, sig_l, odds_l, mref_l = [], [], [], [], []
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
        mref_l.append(mref[keep])

    fr_rows = np.concatenate(rows_l)
    z50_all = np.concatenate(z50_l)
    sig_all = np.concatenate(sig_l)
    odds_all = np.concatenate(odds_l)
    mref_all = np.concatenate(mref_l)
    del rows_l, z50_l, sig_l, odds_l, mref_l
    gc.collect()
    log(f"Loaded {fr_rows.size:,} frostz optical lens candidates (17.5<mref<22.5, 0.20<=z50<0.85)", t0)

    # Map row -> ONLY RA, Dec from shape_catalog_tomo.fits (HARD BLINDING WALL: ZERO shear columns!)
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
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    pix_l_raw = fr_pix[in_5b]
    idx_5b = idx_5b_raw[in_5b].astype(np.int32)
    z50_5b = z50_all[in_5b]
    sig_5b = sig_all[in_5b]
    odds_5b = odds_all[in_5b]
    mref_5b = mref_all[in_5b]
    del fr_ra, fr_dec, fr_pix, idx_5b_raw, in_5b, z50_all, sig_all, odds_all, mref_all
    gc.collect()

    keep_b5 = apply_burst5b_mask(ra_5b, dec_5b, B5_MASK_NPZ)
    ra_l = ra_5b[keep_b5]
    dec_l = dec_5b[keep_b5]
    pix_l = pix_l_raw[keep_b5]
    idx_l = idx_5b[keep_b5]
    z50_l = z50_5b[keep_b5].astype(np.float64)
    sig_l = sig_5b[keep_b5].astype(np.float64)
    odds_l = odds_5b[keep_b5].astype(np.float64)
    mref_l = mref_5b[keep_b5].astype(np.float64)
    del ra_5b, dec_5b, pix_l_raw, idx_5b, z50_5b, sig_5b, odds_5b, mref_5b, keep_b5
    gc.collect()

    depth_l = depth_5b[idx_l]
    seeing_l = seeing_5b[idx_l]
    log(f"Running exact opt_4bin_strat_q70 on {ra_l.size:,} clean_5b+tier2 lenses...", t0)
    mask_4bin = select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_l, seeing_l, FROSTZ_EDGES_4BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )

    # Restrict to Euclid DR1 north_h225 footprint
    pos_dr1 = np.searchsorted(dr1_pix1024, pix_l)
    in_dr1 = (pos_dr1 < dr1_pix1024.size) & (dr1_pix1024[np.minimum(pos_dr1, dr1_pix1024.size - 1)] == pix_l)
    log(f"L1-L4 total in clean_5b: {int(mask_4bin.sum()):,}; in DR1 north_h225: {int((mask_4bin.any(axis=1) & in_dr1).sum()):,}", t0)

    bins_out: dict[str, dict[str, np.ndarray]] = {}
    for b in range(4):
        mb = mask_4bin[:, b] & in_dr1
        bins_out[f"L{b + 1}"] = {
            "ra": ra_l[mb].astype(np.float64),
            "dec": dec_l[mb].astype(np.float64),
            "z50": z50_l[mb],
            "szn": sig_l[mb],
            "odds": odds_l[mb],
            "mref": mref_l[mb],
            "depth_opt": depth_l[mb],
            "seeing": seeing_l[mb],
            "n_full_footprint": int(mask_4bin[:, b].sum()),
        }
    return bins_out


def load_l5_unwise_bright_in_footprint(dr1_pix1024: np.ndarray, t0: float) -> dict[str, np.ndarray]:
    """Load production L5_unwise_bright (m22p7_snr8_dopt15_q70) and slice to DR1 north_h225."""
    l5 = np.load(L5_BRIGHT_NPZ, allow_pickle=True)
    ra = l5["ra"].astype(np.float64)
    dec = l5["dec"].astype(np.float64)
    pix = hp.ang2pix(1024, ra, dec, lonlat=True)
    pos = np.searchsorted(dr1_pix1024, pix)
    in_dr1 = (pos < dr1_pix1024.size) & (dr1_pix1024[np.minimum(pos, dr1_pix1024.size - 1)] == pix)
    log(f"L5_unwise_bright total: {ra.size:,}; in DR1 north_h225: {int(in_dr1.sum()):,}", t0)
    return {
        "ra": ra[in_dr1],
        "dec": dec[in_dr1],
        "z50": l5["z50"].astype(np.float64)[in_dr1],
        "szn": l5["szn"].astype(np.float64)[in_dr1],
        "odds": l5["odds"].astype(np.float64)[in_dr1],
        "mref": l5["mref"].astype(np.float64)[in_dr1],
        "w_sys": l5["w_sys"].astype(np.float64)[in_dr1],
        "f_w1": l5["f_w1"].astype(np.float64)[in_dr1],
        "snr_w1": l5["snr_w1"].astype(np.float64)[in_dr1],
        "psfdepth_w1": l5["psfdepth_w1"].astype(np.float64)[in_dr1],
        "depth_opt": l5["depth_opt"].astype(np.float64)[in_dr1],
        "depth_comb": l5["depth_comb"].astype(np.float64)[in_dr1],
        "seeing": l5["seeing"].astype(np.float64)[in_dr1],
        "n_full_footprint": int(ra.size),
    }


def load_desi_dr1_in_box(ra_min: float, ra_max: float, dec_min: float, dec_max: float, t0: float) -> dict[str, np.ndarray]:
    """Load DESI DR1 iron spectra inside the Euclid DR1 north_h225 bounding box."""
    spec = np.load(DESI_SPEC_NPZ, allow_pickle=True)
    is_desi = (
        (spec["survey"].astype(str) == "DESI_dr1_iron")
        & np.isfinite(spec["z_true"])
        & (spec["z_true"] > 0.001)
        & (spec["z_true"] < 4.0)
    )
    ra = spec["ra"][is_desi].astype(np.float64)
    dec = spec["dec"][is_desi].astype(np.float64)
    zs = spec["z_true"][is_desi].astype(np.float64)
    in_box = (ra >= ra_min - 0.5) & (ra <= ra_max + 0.5) & (dec >= dec_min - 0.5) & (dec <= dec_max + 0.5)
    out = {"ra": ra[in_box], "dec": dec[in_box], "z_spec": zs[in_box]}
    log(f"Loaded DESI_dr1_iron in DR1 north_h225 box: {out['ra'].size:,} spectra", t0)
    return out


def run_dr1_wide_vis25_crosscheck(lens_bins: dict[str, dict[str, np.ndarray]], t0: float) -> dict:
    """Cross-check star purity (mu_max - mag_vis, point_like_flag) and depth-complete VIS<25
    blend fractions on the 46.1 deg^2 Euclid DR1 Wide North parquet tiles (strictly DR1, ZERO Q1).
    """
    ra_l, dec_l, fv_l, pl_l, pf_l, mu_l, bp_l, df_l = [], [], [], [], [], [], [], []
    releases = set()
    for fp in DR1_WIDE_VIS25_FILES:
        tbl = pq.read_table(
            fp,
            columns=[
                "right_ascension",
                "declination",
                "flux_vis_2fwhm_aper",
                "point_like_prob",
                "point_like_flag",
                "mu_max",
                "blended_prob",
                "deblended_flag",
                "spurious_flag",
                "data_set_release",
            ],
        )
        rel = tbl["data_set_release"].to_pylist()[:5]
        for r in rel:
            releases.add(str(r))
            assert "Q1" not in str(r).upper(), f"Q1 forbidden! Found release {r}"
        spur = tbl["spurious_flag"].to_numpy(zero_copy_only=False)
        ra = tbl["right_ascension"].to_numpy(zero_copy_only=False).astype(np.float64)
        dec = tbl["declination"].to_numpy(zero_copy_only=False).astype(np.float64)
        ok = (spur == 0) & np.isfinite(ra) & np.isfinite(dec)
        ra_l.append(ra[ok])
        dec_l.append(dec[ok])
        fv_l.append(tbl["flux_vis_2fwhm_aper"].to_numpy(zero_copy_only=False).astype(np.float64)[ok])
        pl_l.append(tbl["point_like_prob"].to_numpy(zero_copy_only=False).astype(np.float64)[ok])
        pf_l.append(tbl["point_like_flag"].to_numpy(zero_copy_only=False).astype(np.int16)[ok])
        mu_l.append(tbl["mu_max"].to_numpy(zero_copy_only=False).astype(np.float64)[ok])
        bp_l.append(tbl["blended_prob"].to_numpy(zero_copy_only=False).astype(np.float64)[ok])
        df_l.append(tbl["deblended_flag"].to_numpy(zero_copy_only=False).astype(np.int16)[ok])

    w_ra = np.concatenate(ra_l)
    w_dec = np.concatenate(dec_l)
    w_fv = np.concatenate(fv_l)
    w_pl = np.concatenate(pl_l)
    w_pf = np.concatenate(pf_l)
    w_mu = np.concatenate(mu_l)
    w_bp = np.concatenate(bp_l)
    w_df = np.concatenate(df_l)
    w_pix = np.unique(hp.ang2pix(1024, w_ra, w_dec, lonlat=True))
    w_area = float(w_pix.size * hp.nside2pixarea(1024, degrees=True))
    w_xyz = sky_to_unit_xyz(w_ra, w_dec)
    w_tree = cKDTree(w_xyz)
    log(f"Loaded DR1 Wide VIS<25 cross-check: {w_ra.size:,} sources over {w_area:.2f} deg^2 (releases={sorted(releases)})", t0)

    out = {"area_deg2": w_area, "releases": sorted(releases), "bins": {}}
    for bname, cat in lens_bins.items():
        pix = hp.ang2pix(1024, cat["ra"], cat["dec"], lonlat=True)
        pos = np.searchsorted(w_pix, pix)
        in_w = (pos < w_pix.size) & (w_pix[np.minimum(pos, w_pix.size - 1)] == pix)
        if not np.any(in_w):
            continue
        res = classify_lens_blending_and_crowding(
            cat["ra"][in_w],
            cat["dec"][in_w],
            w_ra,
            w_dec,
            w_fv,
            dr1_point_like_prob=w_pl,
            dr1_tree=w_tree,
            dr1_xyz=w_xyz,
        )
        m = res.matched
        pidx = res.primary_idx[m]
        summ = summarize_bin_blending(res)
        if pidx.size > 0:
            mag_vis = np.where(w_fv[pidx] > 0, 23.9 - 2.5 * np.log10(np.maximum(w_fv[pidx], 1e-30)), np.nan)
            mumax_minus_mag = w_mu[pidx] - mag_vis
            summ["f_point_like_flag"] = float(np.mean(w_pf[pidx] == 1))
            summ["f_blended_prob_ge05"] = float(np.mean(w_bp[pidx] >= 0.5))
            summ["f_deblended_flag"] = float(np.mean(w_df[pidx] == 1))
            summ["median_mumax_minus_mag"] = float(np.nanmedian(mumax_minus_mag))
        out["bins"][bname] = summ
    return out


def main() -> None:
    t0 = time.time()
    log("=== Delta Burst 17 Stage 1: Euclid DR1 x frostz (L1-L5) x DESI DR1 Forensics ===", t0)

    dr1 = load_euclid_dr1_north_h225(t0)
    dr1_xyz = sky_to_unit_xyz(dr1["ra"], dr1["dec"])
    dr1_tree = cKDTree(dr1_xyz)
    log("Built Euclid DR1 north_h225 3D cKDTree.", t0)

    lens_bins = load_frostz_l1_to_l4_in_footprint(dr1["pix1024"], t0)
    lens_bins["L5_unwise_bright"] = load_l5_unwise_bright_in_footprint(dr1["pix1024"], t0)

    desi = load_desi_dr1_in_box(
        float(dr1["ra"].min()), float(dr1["ra"].max()),
        float(dr1["dec"].min()), float(dr1["dec"].max()),
        t0,
    )
    desi_xyz = sky_to_unit_xyz(desi["ra"], desi["dec"])
    desi_tree = cKDTree(desi_xyz)

    lowz_cuts = {
        "L1": 0.10,
        "L2": 0.21,
        "L3": 0.37,
        "L4": 0.53,
        "L5_unwise_bright": 0.65,
    }

    bin_results: dict[str, dict] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for bname in ("L1", "L2", "L3", "L4", "L5_unwise_bright"):
        cat = lens_bins[bname]
        log(f"--- Analyzing {bname} (N={cat['ra'].size:,} in DR1 north_h225) ---", t0)
        res = classify_lens_blending_and_crowding(
            cat["ra"],
            cat["dec"],
            dr1["ra"],
            dr1["dec"],
            dr1["flux_vis"],
            dr1_flux_nir=dr1["flux_h"],
            dr1_point_like_prob=dr1["point_like_prob"],
            dr1_star_prob=dr1["star_prob"],
            dr1_phz=dr1["phz"],
            dr1_tree=dr1_tree,
            dr1_xyz=dr1_xyz,
        )
        summ = summarize_bin_blending(res)
        summ["n_full_footprint"] = int(cat["n_full_footprint"])

        # Close-pair excess over shifted local randoms (matched lenses' actual VIS flux)
        m = res.matched
        ra_m, dec_m = cat["ra"][m], cat["dec"][m]
        fp_vis_m = dr1["flux_vis"][res.primary_idx[m]]
        ra_r, dec_r = generate_shifted_randoms(ra_m, dec_m, r_min_arcsec=30.0, r_max_arcsec=120.0, seed=20261217)
        rand_stats = count_random_annulus_neighbors(
            ra_r, dec_r, dr1_xyz, dr1_tree, dr1["flux_vis"], fp_vis_m,
            opt_ratio_thresh=0.05, wise_ratio_thresh=0.25,
        )
        f_opt_obs = summ["f_blend_opt"]["ge_05pct"]
        f_wise_obs = summ["f_crowd_wise_vis"]["ge_025pct"]
        rand_stats["opt_excess_ratio"] = float(f_opt_obs / max(rand_stats["f_opt_rand"], 1e-9))
        rand_stats["opt_phys_excess_frac"] = float(max(0.0, 1.0 - rand_stats["f_opt_rand"] / max(f_opt_obs, 1e-9)))
        rand_stats["wise_excess_ratio"] = float(f_wise_obs / max(rand_stats["f_wise_rand"], 1e-9))
        rand_stats["wise_phys_excess_frac"] = float(max(0.0, 1.0 - rand_stats["f_wise_rand"] / max(f_wise_obs, 1e-9)))
        summ["random_excess"] = rand_stats

        # DESI DR1 spectroscopic cross-match (0.75 arcsec)
        l_xyz = sky_to_unit_xyz(cat["ra"], cat["dec"])
        d_chord, d_idx = desi_tree.query(l_xyz, k=1, distance_upper_bound=chord_from_arcsec(0.75))
        has_desi = np.isfinite(d_chord) & (d_idx < desi["z_spec"].size) & m
        zs_match = np.full(cat["ra"].size, np.nan, dtype=np.float64)
        zs_match[has_desi] = desi["z_spec"][d_idx[has_desi]]

        # Define optical blend and 6'' WISE crowding flags
        is_opt_05 = res.max_opt_vis_ratio >= 0.05
        is_opt_01 = res.max_opt_vis_ratio >= 0.01
        is_opt_10 = res.max_opt_vis_ratio >= 0.10
        is_wise_nir25 = (res.max_wise_nir_ratio >= 0.25) | (res.w1_beam_nir_contam >= 0.10)
        is_wise_vis25 = (res.max_wise_vis_ratio >= 0.25) | (res.w1_beam_vis_contam >= 0.10)

        f_opt_full = float(np.mean(is_opt_05[m]))
        f_wise_only_full = float(np.mean((~is_opt_05[m]) & is_wise_nir25[m]))

        desi_forensics = compute_photoz_stratified_forensics(
            cat["z50"][has_desi],
            zs_match[has_desi],
            is_opt_05[has_desi],
            is_wise_nir25[has_desi],
            full_f_opt_blend=f_opt_full,
            full_f_wise_crowd=f_wise_only_full,
            lowz_cut=lowz_cuts[bname],
        )
        # Also test VIS-defined WISE crowding and extreme W1 beam contamination (>= 0.25)
        desi_forensics["wise_vis_defined"] = compute_photoz_stratified_forensics(
            cat["z50"][has_desi],
            zs_match[has_desi],
            is_opt_05[has_desi],
            is_wise_vis25[has_desi],
            full_f_opt_blend=f_opt_full,
            full_f_wise_crowd=float(np.mean((~is_opt_05[m]) & is_wise_vis25[m])),
            lowz_cut=lowz_cuts[bname],
        )["population_shifts"] if np.sum(has_desi) > 10 else {}
        desi_forensics["opt_ge10pct"] = compute_photoz_metrics(
            cat["z50"][has_desi & is_opt_10], zs_match[has_desi & is_opt_10], lowz_cut=lowz_cuts[bname]
        )
        desi_forensics["w1_beam_nir_ge25pct"] = compute_photoz_metrics(
            cat["z50"][has_desi & (res.w1_beam_nir_contam >= 0.25)],
            zs_match[has_desi & (res.w1_beam_nir_contam >= 0.25)],
            lowz_cut=lowz_cuts[bname],
        )
        if bname == "L5_unwise_bright":
            desi_forensics["lowz_lt050_iso"] = float(np.mean(zs_match[has_desi & (~is_opt_05) & (~is_wise_nir25)] < 0.50))
            desi_forensics["lowz_lt050_opt"] = float(np.mean(zs_match[has_desi & is_opt_05] < 0.50)) if np.any(has_desi & is_opt_05) else np.nan
            desi_forensics["lowz_lt050_wise"] = float(np.mean(zs_match[has_desi & (~is_opt_05) & is_wise_nir25] < 0.50)) if np.any(has_desi & (~is_opt_05) & is_wise_nir25) else np.nan
            desi_forensics["lowz_lt050_all"] = float(np.mean(zs_match[has_desi] < 0.50))
        summ["desi_forensics"] = desi_forensics

        # Euclid DR1 space-resolved 4-band (VIS+Y+J+H, 0.1-0.3'' PSF, ZERO 6'' unWISE beam!)
        # photo-z forensics across ALL matched lenses (critical for L5 where N_DR1=435 vs N_DESI=5!)
        dr1_pz_all = dr1["phz"][res.primary_idx[m]].astype(np.float64)
        valid_dr1_pz = np.isfinite(dr1_pz_all) & (dr1_pz_all > 0.01) & (dr1_pz_all < 3.0)
        euclid_phz_forensics = compute_photoz_stratified_forensics(
            cat["z50"][m][valid_dr1_pz],
            dr1_pz_all[valid_dr1_pz],
            is_opt_05[m][valid_dr1_pz],
            is_wise_nir25[m][valid_dr1_pz],
            full_f_opt_blend=f_opt_full,
            full_f_wise_crowd=f_wise_only_full,
            lowz_cut=lowz_cuts[bname],
        )
        if bname == "L5_unwise_bright":
            z_euc_ok = dr1_pz_all[valid_dr1_pz]
            o_ok = is_opt_05[m][valid_dr1_pz]
            w_ok = is_wise_nir25[m][valid_dr1_pz]
            euclid_phz_forensics["lowz_lt050_iso"] = float(np.mean(z_euc_ok[(~o_ok) & (~w_ok)] < 0.50))
            euclid_phz_forensics["lowz_lt050_opt"] = float(np.mean(z_euc_ok[o_ok] < 0.50)) if np.any(o_ok) else np.nan
            euclid_phz_forensics["lowz_lt050_wise"] = float(np.mean(z_euc_ok[(~o_ok) & w_ok] < 0.50)) if np.any((~o_ok) & w_ok) else np.nan
            euclid_phz_forensics["lowz_lt050_all"] = float(np.mean(z_euc_ok < 0.50))
            npz_payload["L5_dr1_phz_all"] = dr1_pz_all.astype(np.float32)
            npz_payload["L5_z50_all"] = cat["z50"][m].astype(np.float32)
            npz_payload["L5_is_opt_all"] = is_opt_05[m]
            npz_payload["L5_is_wise_all"] = is_wise_nir25[m]
        summ["euclid_dr1_phz_forensics"] = euclid_phz_forensics

        # Systematics & photometry correlations with crowding
        props = {
            "mref": cat["mref"][m],
            "szn": cat["szn"][m],
            "odds": cat["odds"][m],
            "depth_opt": cat["depth_opt"][m],
            "seeing": cat["seeing"][m],
        }
        if bname == "L5_unwise_bright":
            props["w_sys"] = cat["w_sys"][m]
            props["f_w1"] = cat["f_w1"][m]
            props["snr_w1"] = cat["snr_w1"][m]
            props["psfdepth_w1"] = cat["psfdepth_w1"][m]
            props["depth_comb"] = cat["depth_comb"][m]
            # W1 magnitude and optical-W1 color proxy (mref - m_W1)
            with np.errstate(divide="ignore", invalid="ignore"):
                m_w1 = np.where(cat["f_w1"][m] > 0, 22.5 - 2.5 * np.log10(np.maximum(cat["f_w1"][m], 1e-30)), np.nan)
            props["m_w1"] = m_w1
            props["mref_minus_m_w1"] = cat["mref"][m] - m_w1
        summ["crowding_correlations"] = crowding_systematics_correlations(res.w1_beam_nir_contam[m], props)
        summ["opt_blend_correlations"] = crowding_systematics_correlations(res.max_opt_vis_ratio[m], props)

        # Save compact DESI-matched samples for plotting
        npz_payload[f"{bname}_z50"] = cat["z50"][has_desi].astype(np.float32)
        npz_payload[f"{bname}_zspec"] = zs_match[has_desi].astype(np.float32)
        npz_payload[f"{bname}_opt_ratio"] = res.max_opt_vis_ratio[has_desi].astype(np.float32)
        npz_payload[f"{bname}_w1_beam_nir"] = res.w1_beam_nir_contam[has_desi].astype(np.float32)
        npz_payload[f"{bname}_wise_nir_ratio"] = res.max_wise_nir_ratio[has_desi].astype(np.float32)
        npz_payload[f"{bname}_is_opt"] = is_opt_05[has_desi]
        npz_payload[f"{bname}_is_wise"] = is_wise_nir25[has_desi]
        if bname == "L5_unwise_bright":
            npz_payload["L5_w_sys_all"] = cat["w_sys"][m].astype(np.float32)
            npz_payload["L5_w1_beam_nir_all"] = res.w1_beam_nir_contam[m].astype(np.float32)
            npz_payload["L5_snr_w1_all"] = cat["snr_w1"][m].astype(np.float32)
            npz_payload["L5_mref_all"] = cat["mref"][m].astype(np.float32)
            npz_payload["L5_f_w1_all"] = cat["f_w1"][m].astype(np.float32)

        bin_results[bname] = summ
        ps = desi_forensics.get("population_shifts", {})
        log(
            f"  {bname}: match={summ['match_frac']*100:.1f}%, star/pl={summ['f_star_or_point']*100:.2f}%, "
            f"f_opt(>=5%)={f_opt_obs*100:.2f}% (excess={rand_stats['opt_excess_ratio']:.2f}x), "
            f"f_wise_nir(>=25%)={summ['f_crowd_wise_nir']['ge_025pct']*100:.2f}%, "
            f"N_DESI={desi_forensics['all']['n_spec']:,}, "
            f"pop_dz_all-iso={ps.get('net_pop_dz_total_all_minus_iso', np.nan):+.5f}",
            t0,
        )

    # Cross-check on 46.1 deg^2 depth-complete DR1 Wide VIS<25
    wide_xcheck = run_dr1_wide_vis25_crosscheck(lens_bins, t0)

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst17_dr1_frostz_lens_blending.py",
            "blinding_guard": "STRICTLY_BLIND_LENS_PHOTOMETRY_AND_SPECZ_ONLY_ZERO_SHEAR",
            "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
            "dr1_north_h225_dir": str(DR1_H225_DIR),
            "dr1_north_h225_area_deg2": dr1["area_deg2"],
            "n_dr1_h225_sources": int(dr1["ra"].size),
            "n_desi_box_spectra": int(desi["ra"].size),
            "elapsed_sec": float(time.time() - t0),
        },
        "bins": bin_results,
        "dr1_wide_vis25_crosscheck": wide_xcheck,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    np.savez_compressed(OUT_NPZ, **npz_payload)
    log(f"Wrote {OUT_JSON} and {OUT_NPZ} in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
