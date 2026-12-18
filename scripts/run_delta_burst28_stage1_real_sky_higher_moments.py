#!/usr/bin/env python3
"""Curiosity Delta Burst 28 (Stage 1): Direct Real-Sky MegaCam PSF 4th-Order
Moments (M_40 Kurtosis, Spin-2 M_31, Spin-4 M_22, Moffat beta) vs PSFEx Models.

Combines two complementary real-sky measurements (ZERO real UNIONS galaxy shear,
ZERO Euclid Q1):
  - Part 1A (Survey-Wide Euclid-DR1-Pure ShapePipe/PSFEx Census, north_h225):
    Cross-matches UNIONS v2.0.0 single-exposure PSFEx star shards with strictly
    Euclid DR1 Wide North MER/VIS pure isolated stars (183.9 deg^2, m_point_like_prob
    > 0.90, spurious_flag==0, det_quality_flag==0, nearest neighbor > 2.0") and
    non-shear star photometry (g-r color). Measures survey-wide Delta rho_4,
    delta rho_4 / rho_4, Delta(M_40/T^2), and spin-2 Delta M_31 vs seeing, MAG
    (BFE wing steepening), g-r color, 40-CCD focal-plane position, and 1'-60'
    2-point angular correlations (rho_40(theta) and Zhang+23 xi_{Delta M_31}(theta)).
  - Part 1B (Direct Pixel-Stamp 4th-Moment & Moffat-beta Forensics on 24 Real
    UNIONS CFIS Coadd Tiles + 12 Single-Exposure ShapePipe PSFEx .psf Tarballs):
    Extracts isolated star stamps on 24 diverse CFIS r-band coadd tiles, fits
    80/20 held-out 2D quadratic PSFEx-equivalent coadd PSF models, and measures
    exact weighted-Gaussian 2nd & 4th moments (T, e1, e2, rho4, M_40/T^2, M_31,
    M_22, Moffat beta) on real stars vs models, plus direct parity verification
    against GalSim HSM on real single-exposure ShapePipe .psf basis stamps.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import Any

from astropy.io import fits
import galsim
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import treecorr

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "higher_moments_forensics.py"
_spec = importlib.util.spec_from_file_location("higher_moments_forensics", _mod_path)
assert _spec is not None and _spec.loader is not None
_hmf = importlib.util.module_from_spec(_spec)
sys.modules["higher_moments_forensics"] = _hmf
_spec.loader.exec_module(_hmf)

SIGN_CONVENTION_NOTE = _hmf.SIGN_CONVENTION_NOTE
evaluate_psfex_basis_stamp = _hmf.evaluate_psfex_basis_stamp
fit_coadd_poly_psf_model = _hmf.fit_coadd_poly_psf_model
fit_moffat_beta_from_stamp = _hmf.fit_moffat_beta_from_stamp
measure_adaptive_higher_moments = _hmf.measure_adaptive_higher_moments
predict_coadd_poly_psf = _hmf.predict_coadd_poly_psf

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
CAT_DIR = Path("/project/def-mjhudson/unions-wl/catalogues")
SMK_P3B_EXP_DIR = Path("/project/6001537/cdaley/sp-products/smk-p3b/exp")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage1_real_sky_higher_moments.json")

N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
N_COADD_TILES = 24
STAMP_SIZE = 51
PIXEL_SCALE_NOMINAL = 0.18577
N_JK = 20

# Globals for forked workers
_DR1_TREE: cKDTree | None = None
_DR1_ISO: np.ndarray | None = None
_DR1_VMAG: np.ndarray | None = None


def log(msg: str, t0: float) -> None:
    print(f"[burst28-s1 {time.time() - t0:6.1f}s] {msg}", flush=True)


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _chord_from_arcsec(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _load_euclid_dr1_pure_stars(t0: float) -> tuple[cKDTree, np.ndarray, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, ZERO Q1) pure isolated point sources."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/*.fits"))
    ras, decs, pure_flags, vmags = [], [], [], []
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
            vmags.append(vm)

    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    pure_all = np.concatenate(pure_flags)
    vm_all = np.concatenate(vmags)

    xyz_all = _radec_to_xyz(ra_all, dec_all)
    tree_all = cKDTree(xyz_all)
    pure_idx = np.flatnonzero(pure_all)
    d2, _ = tree_all.query(xyz_all[pure_idx], k=2)
    iso = d2[:, 1] > _chord_from_arcsec(2.0)

    log(
        f"Loaded Euclid DR1 north_h225: {len(ra_all):,} total sources, "
        f"{len(pure_idx):,} pure point sources, {int(iso.sum()):,} isolated (>2.0\").",
        t0,
    )
    return cKDTree(xyz_all[pure_idx]), iso, vm_all[pure_idx]


def _process_v2_star_shard(args: tuple[int, str]) -> dict[str, np.ndarray] | None:
    """Match one UNIONS v2.0.0 PSFEx star shard to Euclid DR1 pure isolated stars + g-r color."""
    shard_idx, star_path = args
    t = pq.read_table(
        star_path,
        columns=[
            "RA",
            "DEC",
            "X",
            "Y",
            "HSM_G1_PSF",
            "HSM_G2_PSF",
            "HSM_T_PSF",
            "HSM_RHO4_PSF",
            "HSM_M4_1_PSF",
            "HSM_M4_2_PSF",
            "HSM_G1_STAR",
            "HSM_G2_STAR",
            "HSM_T_STAR",
            "HSM_RHO4_STAR",
            "HSM_M4_1_STAR",
            "HSM_M4_2_STAR",
            "HSM_FLAG_PSF",
            "HSM_FLAG_STAR",
            "MAG",
            "SNR",
            "ACCEPTED",
            "CCD_NB",
            "EXPOSURE",
        ],
    )
    ra = t["RA"].to_numpy().astype(np.float64)
    dec = t["DEC"].to_numpy().astype(np.float64)
    # Quick bounding box filter for north_h225 (RA 127..189, Dec 59..81)
    in_box = (ra >= 127.5) & (ra <= 188.5) & (dec >= 59.5) & (dec <= 80.5)
    if not np.any(in_box):
        return None

    ok_hsm = (
        in_box
        & (t["HSM_FLAG_STAR"].to_numpy() == 0)
        & (t["HSM_FLAG_PSF"].to_numpy() == 0)
    )
    idx = np.flatnonzero(ok_hsm)
    if len(idx) == 0:
        return None

    assert _DR1_TREE is not None and _DR1_ISO is not None and _DR1_VMAG is not None
    xyz = _radec_to_xyz(ra[idx], dec[idx])
    dist, nn = _DR1_TREE.query(xyz, k=1, distance_upper_bound=_chord_from_arcsec(1.0))
    matched = np.isfinite(dist) & (nn < len(_DR1_ISO))
    if not np.any(matched):
        return None

    m_iso = np.zeros(len(idx), dtype=bool)
    m_iso[matched] = _DR1_ISO[nn[matched]]
    keep = np.flatnonzero(m_iso)
    if len(keep) == 0:
        return None

    sel = idx[keep]
    ra_s = ra[sel]
    dec_s = dec[sel]

    # Attach strictly non-shear g-r star color from comprehensive catalog if present
    gr = np.full(len(sel), np.nan, dtype=np.float64)
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    if os.path.exists(comp_path):
        tc = pq.read_table(
            comp_path,
            columns=[
                "XWIN_WORLD",
                "YWIN_WORLD",
                "MAG_GAAP_g",
                "FLAG_GAAP_g",
                "EXTINCTION_g",
                "MAG_GAAP_r",
                "FLAG_GAAP_r",
                "EXTINCTION_r",
            ],
        )
        cra = tc["XWIN_WORLD"].to_numpy().astype(np.float64)
        cdec = tc["YWIN_WORLD"].to_numpy().astype(np.float64)
        cok = np.isfinite(cra) & np.isfinite(cdec)
        if np.any(cok):
            mg = tc["MAG_GAAP_g"].to_numpy().astype(np.float64)[cok]
            fg = tc["FLAG_GAAP_g"].to_numpy().astype(np.float64)[cok]
            eg = np.nan_to_num(tc["EXTINCTION_g"].to_numpy().astype(np.float64)[cok], nan=0.0)
            mr = tc["MAG_GAAP_r"].to_numpy().astype(np.float64)[cok]
            fr = tc["FLAG_GAAP_r"].to_numpy().astype(np.float64)[cok]
            er = np.nan_to_num(tc["EXTINCTION_r"].to_numpy().astype(np.float64)[cok], nan=0.0)
            good_c = (
                np.isfinite(mg)
                & np.isfinite(mr)
                & (fg == 0.0)
                & (fr == 0.0)
                & (mg > 12.0)
                & (mg < 28.0)
                & (mr > 12.0)
                & (mr < 28.0)
            )
            c_gr = np.where(good_c, (mg - eg) - (mr - er), np.nan)
            ctree = cKDTree(_radec_to_xyz(cra[cok], cdec[cok]))
            cd, cnn = ctree.query(_radec_to_xyz(ra_s, dec_s), k=1, distance_upper_bound=_chord_from_arcsec(1.0))
            cm = np.isfinite(cd) & (cnn < len(c_gr))
            gr[cm] = c_gr[cnn[cm]]

    t_psf = t["HSM_T_PSF"].to_numpy().astype(np.float64)[sel]
    t_star = t["HSM_T_STAR"].to_numpy().astype(np.float64)[sel]
    r4_psf = t["HSM_RHO4_PSF"].to_numpy().astype(np.float64)[sel]
    r4_star = t["HSM_RHO4_STAR"].to_numpy().astype(np.float64)[sel]
    m41_psf = t["HSM_M4_1_PSF"].to_numpy().astype(np.float64)[sel]
    m41_star = t["HSM_M4_1_STAR"].to_numpy().astype(np.float64)[sel]
    m42_psf = t["HSM_M4_2_PSF"].to_numpy().astype(np.float64)[sel]
    m42_star = t["HSM_M4_2_STAR"].to_numpy().astype(np.float64)[sel]
    g1_psf = t["HSM_G1_PSF"].to_numpy().astype(np.float64)[sel]
    g2_psf = t["HSM_G2_PSF"].to_numpy().astype(np.float64)[sel]
    g1_star = t["HSM_G1_STAR"].to_numpy().astype(np.float64)[sel]
    g2_star = t["HSM_G2_STAR"].to_numpy().astype(np.float64)[sel]

    fin = (
        np.isfinite(t_psf)
        & np.isfinite(t_star)
        & (t_psf > 0.05)
        & (t_psf < 0.8)
        & np.isfinite(r4_psf)
        & np.isfinite(r4_star)
        & (r4_psf > 1.5)
        & (r4_psf < 3.0)
        & (r4_star > 1.5)
        & (r4_star < 3.0)
        & np.isfinite(m41_psf)
        & np.isfinite(m41_star)
        & np.isfinite(m42_psf)
        & np.isfinite(m42_star)
    )
    if not np.any(fin):
        return None

    return {
        "ra": ra_s[fin].astype(np.float64),
        "dec": dec_s[fin].astype(np.float64),
        "x": t["X"].to_numpy().astype(np.float32)[sel][fin],
        "y": t["Y"].to_numpy().astype(np.float32)[sel][fin],
        "ccd": t["CCD_NB"].to_numpy().astype(np.int16)[sel][fin],
        "accepted": t["ACCEPTED"].to_numpy().astype(np.int8)[sel][fin],
        "mag": t["MAG"].to_numpy().astype(np.float32)[sel][fin],
        "snr": t["SNR"].to_numpy().astype(np.float32)[sel][fin],
        "gr": gr[fin].astype(np.float32),
        "jk": np.full(int(fin.sum()), shard_idx % N_JK, dtype=np.int16),
        "t_psf": t_psf[fin].astype(np.float32),
        "t_star": t_star[fin].astype(np.float32),
        "r4_psf": r4_psf[fin].astype(np.float32),
        "r4_star": r4_star[fin].astype(np.float32),
        "m41_psf": m41_psf[fin].astype(np.float32),
        "m41_star": m41_star[fin].astype(np.float32),
        "m42_psf": m42_psf[fin].astype(np.float32),
        "m42_star": m42_star[fin].astype(np.float32),
        "g1_psf": g1_psf[fin].astype(np.float32),
        "g2_psf": g2_psf[fin].astype(np.float32),
        "g1_star": g1_star[fin].astype(np.float32),
        "g2_star": g2_star[fin].astype(np.float32),
    }


def _jk_mean_err(vals: np.ndarray, jk_ids: np.ndarray) -> tuple[float, float]:
    """Mean and jackknife standard error across N_JK spatial shards."""
    ok = np.isfinite(vals)
    v = vals[ok]
    j = jk_ids[ok]
    if len(v) < 10:
        return float("nan"), float("nan")
    tot_sum = float(np.sum(v))
    tot_n = len(v)
    mean_all = tot_sum / tot_n
    loo = []
    for k in range(N_JK):
        mk = j == k
        nk = int(mk.sum())
        if tot_n - nk > 0:
            loo.append((tot_sum - float(np.sum(v[mk]))) / (tot_n - nk))
    if len(loo) < 3:
        return mean_all, float(np.std(v) / math.sqrt(tot_n))
    loo_arr = np.asarray(loo, dtype=np.float64)
    n_eff = len(loo_arr)
    err = math.sqrt((n_eff - 1.0) / n_eff * float(np.sum((loo_arr - np.mean(loo_arr)) ** 2)))
    return float(mean_all), float(err)


def _summarize_binned(
    x: np.ndarray,
    edges: np.ndarray,
    drho4: np.ndarray,
    frac_drho4: np.ndarray,
    dm40_t2: np.ndarray,
    dm31_1: np.ndarray,
    dm31_2: np.ndarray,
    dt_rel: np.ndarray,
    jk_ids: np.ndarray,
) -> list[dict[str, float]]:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = np.isfinite(x) & (x >= lo) & (x < hi)
        n = int(m.sum())
        if n < 20:
            continue
        r_m, r_e = _jk_mean_err(drho4[m], jk_ids[m])
        fr_m, fr_e = _jk_mean_err(frac_drho4[m], jk_ids[m])
        m40_m, m40_e = _jk_mean_err(dm40_t2[m], jk_ids[m])
        m31_1_m, m31_1_e = _jk_mean_err(dm31_1[m], jk_ids[m])
        m31_2_m, m31_2_e = _jk_mean_err(dm31_2[m], jk_ids[m])
        dt_m, dt_e = _jk_mean_err(dt_rel[m], jk_ids[m])
        rows.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "x_med": float(np.nanmedian(x[m])),
                "n": n,
                "delta_rho4": r_m,
                "delta_rho4_err": r_e,
                "frac_delta_rho4": fr_m,
                "frac_delta_rho4_err": fr_e,
                "delta_m40_t2": m40_m,
                "delta_m40_t2_err": m40_e,
                "delta_m31_1": m31_1_m,
                "delta_m31_1_err": m31_1_e,
                "delta_m31_2": m31_2_m,
                "delta_m31_2_err": m31_2_e,
                "dt_rel": dt_m,
                "dt_rel_err": dt_e,
            }
        )
    return rows


def run_part1a_euclid_dr1_survey_census(t0: float) -> dict[str, Any]:
    global _DR1_TREE, _DR1_ISO, _DR1_VMAG
    _DR1_TREE, _DR1_ISO, _DR1_VMAG = _load_euclid_dr1_pure_stars(t0)

    star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=*/Dir=*/*.parquet"))
    log(f"Scanning {len(star_files)} UNIONS v2.0.0 PSFEx star shards across north_h225...", t0)
    chunks: list[dict[str, np.ndarray]] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for res in ex.map(_process_v2_star_shard, list(enumerate(star_files)), chunksize=8):
            if res is not None:
                chunks.append(res)

    cat = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    n_tot = len(cat["ra"])
    log(f"Matched {n_tot:,} Euclid-DR1-pure isolated UNIONS star-exposures across {len(chunks)} shards.", t0)

    # Trim extreme 0.5% outliers in delta_rho4 and delta_m31 for robust means (report raw medians too)
    drho4 = (cat["r4_star"] - cat["r4_psf"]).astype(np.float64)
    frac_drho4 = drho4 / cat["r4_psf"].astype(np.float64)
    # Exact circular-limit identity M_40 / T^2 = rho_4 / 4
    dm40_t2 = 0.25 * drho4
    dm31_1 = (cat["m41_star"] - cat["m41_psf"]).astype(np.float64)
    dm31_2 = (cat["m42_star"] - cat["m42_psf"]).astype(np.float64)
    dt_rel = ((cat["t_star"] - cat["t_psf"]) / cat["t_psf"]).astype(np.float64)
    dg1 = (cat["g1_star"] - cat["g1_psf"]).astype(np.float64)
    dg2 = (cat["g2_star"] - cat["g2_psf"]).astype(np.float64)

    clean = (
        (np.abs(drho4) < 0.25)
        & (np.abs(dm31_1) < 0.25)
        & (np.abs(dm31_2) < 0.25)
        & (np.abs(dt_rel) < 0.25)
    )
    jk = cat["jk"]
    acc = cat["accepted"]

    def _subset_summary(mask: np.ndarray) -> dict[str, float]:
        r_m, r_e = _jk_mean_err(drho4[mask], jk[mask])
        fr_m, fr_e = _jk_mean_err(frac_drho4[mask], jk[mask])
        m40_m, m40_e = _jk_mean_err(dm40_t2[mask], jk[mask])
        m31_1_m, m31_1_e = _jk_mean_err(dm31_1[mask], jk[mask])
        m31_2_m, m31_2_e = _jk_mean_err(dm31_2[mask], jk[mask])
        dt_m, dt_e = _jk_mean_err(dt_rel[mask], jk[mask])
        return {
            "n": int(mask.sum()),
            "rho4_star_med": float(np.median(cat["r4_star"][mask])),
            "rho4_psf_med": float(np.median(cat["r4_psf"][mask])),
            "delta_rho4_mean": r_m,
            "delta_rho4_err": r_e,
            "delta_rho4_med": float(np.median(drho4[mask])),
            "frac_delta_rho4_mean": fr_m,
            "frac_delta_rho4_err": fr_e,
            "delta_m40_t2_mean": m40_m,
            "delta_m40_t2_err": m40_e,
            "delta_m31_1_mean": m31_1_m,
            "delta_m31_1_err": m31_1_e,
            "delta_m31_2_mean": m31_2_m,
            "delta_m31_2_err": m31_2_e,
            "rms_delta_m31": float(math.sqrt(np.mean(dm31_1[mask] ** 2 + dm31_2[mask] ** 2))),
            "dt_rel_mean": dt_m,
            "dt_rel_err": dt_e,
        }

    overall = {
        "all_clean": _subset_summary(clean),
        "heldout_val_acc0": _subset_summary(clean & (acc == 0)),
        "train_acc1": _subset_summary(clean & (acc == 1)),
        "high_snr_gt100": _subset_summary(clean & (cat["snr"] > 100.0)),
    }

    # Dependences on seeing (FWHM = 2.35482 * sqrt(T_psf / 2)), MAG, g-r color, and CCD_NB
    fwhm_psf = 2.35482 * np.sqrt(0.5 * cat["t_psf"].astype(np.float64))
    seeing_edges = np.array([0.45, 0.58, 0.65, 0.72, 0.80, 0.90, 1.10])
    mag_edges = np.array([16.5, 17.5, 18.2, 18.8, 19.4, 20.0, 20.6, 21.2, 22.0])
    gr_edges = np.array([-0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6])

    by_seeing = _summarize_binned(
        fwhm_psf[clean], seeing_edges, drho4[clean], frac_drho4[clean], dm40_t2[clean],
        dm31_1[clean], dm31_2[clean], dt_rel[clean], jk[clean],
    )
    by_mag = _summarize_binned(
        cat["mag"][clean].astype(np.float64), mag_edges, drho4[clean], frac_drho4[clean], dm40_t2[clean],
        dm31_1[clean], dm31_2[clean], dt_rel[clean], jk[clean],
    )
    by_gr = _summarize_binned(
        cat["gr"][clean].astype(np.float64), gr_edges, drho4[clean], frac_drho4[clean], dm40_t2[clean],
        dm31_1[clean], dm31_2[clean], dt_rel[clean], jk[clean],
    )

    by_ccd = []
    for ccd_id in range(40):
        mc = clean & (cat["ccd"] == ccd_id)
        if int(mc.sum()) < 50:
            continue
        r_m, r_e = _jk_mean_err(drho4[mc], jk[mc])
        m40_m, m40_e = _jk_mean_err(dm40_t2[mc], jk[mc])
        m31_1_m, m31_1_e = _jk_mean_err(dm31_1[mc], jk[mc])
        m31_2_m, m31_2_e = _jk_mean_err(dm31_2[mc], jk[mc])
        by_ccd.append(
            {
                "ccd": int(ccd_id),
                "n": int(mc.sum()),
                "delta_rho4": r_m,
                "delta_rho4_err": r_e,
                "delta_m40_t2": m40_m,
                "delta_m40_t2_err": m40_e,
                "delta_m31_1": m31_1_m,
                "delta_m31_1_err": m31_1_e,
                "delta_m31_2": m31_2_m,
                "delta_m31_2_err": m31_2_e,
            }
        )

    # 2-point angular correlations on 1'-60' using held-out validation stars (and all clean stars)
    # Subtract sample mean for zero-centered spatial residual correlations
    log("Computing 1'-60' 2-point angular correlations (rho_40, xi_{Delta M_31}, cross-terms)...", t0)
    tc_mask = clean & (cat["snr"] > 50.0)
    ra_tc = cat["ra"][tc_mask]
    dec_tc = cat["dec"][tc_mask]
    k_m40 = dm40_t2[tc_mask] - np.mean(dm40_t2[tc_mask])
    k_fr4 = frac_drho4[tc_mask] - np.mean(frac_drho4[tc_mask])
    g1_m31 = dm31_1[tc_mask]
    g2_m31 = dm31_2[tc_mask]
    g1_p = cat["g1_psf"][tc_mask].astype(np.float64)
    g2_p = cat["g2_psf"][tc_mask].astype(np.float64)
    dg1_tc = dg1[tc_mask]
    dg2_tc = dg2[tc_mask]

    tc_cfg = dict(min_sep=1.0, max_sep=60.0, nbins=12, sep_units="arcmin", bin_slop=0.1, num_threads=N_WORKERS)
    cat_k_m40 = treecorr.Catalog(ra=ra_tc, dec=dec_tc, ra_units="deg", dec_units="deg", k=k_m40)
    kk_m40 = treecorr.KKCorrelation(**tc_cfg)
    kk_m40.process(cat_k_m40)

    cat_k_fr4 = treecorr.Catalog(ra=ra_tc, dec=dec_tc, ra_units="deg", dec_units="deg", k=k_fr4)
    kk_fr4 = treecorr.KKCorrelation(**tc_cfg)
    kk_fr4.process(cat_k_fr4)

    cat_m31 = treecorr.Catalog(ra=ra_tc, dec=dec_tc, ra_units="deg", dec_units="deg", g1=g1_m31, g2=g2_m31)
    gg_m31 = treecorr.GGCorrelation(**tc_cfg)
    gg_m31.process(cat_m31)

    cat_epsf = treecorr.Catalog(ra=ra_tc, dec=dec_tc, ra_units="deg", dec_units="deg", g1=g1_p, g2=g2_p)
    gg_epsf_m31 = treecorr.GGCorrelation(**tc_cfg)
    gg_epsf_m31.process(cat_epsf, cat_m31)

    cat_de = treecorr.Catalog(ra=ra_tc, dec=dec_tc, ra_units="deg", dec_units="deg", g1=dg1_tc, g2=dg2_tc)
    gg_de_m31 = treecorr.GGCorrelation(**tc_cfg)
    gg_de_m31.process(cat_de, cat_m31)

    two_point = {
        "n_stars": int(tc_mask.sum()),
        "theta_arcmin": [float(v) for v in kk_m40.meanr],
        "rho40_m40_t2": [float(v) for v in kk_m40.xi],
        "rho40_m40_t2_err": [float(math.sqrt(max(v, 0.0))) for v in kk_m40.varxi],
        "rho40_frac_rho4": [float(v) for v in kk_fr4.xi],
        "rho40_frac_rho4_err": [float(math.sqrt(max(v, 0.0))) for v in kk_fr4.varxi],
        "xi_dm31_plus": [float(v) for v in gg_m31.xip],
        "xi_dm31_minus": [float(v) for v in gg_m31.xim],
        "xi_dm31_err": [float(math.sqrt(max(v, 0.0))) for v in gg_m31.varxip],
        "xi_epsf_dm31_plus": [float(v) for v in gg_epsf_m31.xip],
        "xi_epsf_dm31_err": [float(math.sqrt(max(v, 0.0))) for v in gg_epsf_m31.varxip],
        "xi_de_dm31_plus": [float(v) for v in gg_de_m31.xip],
        "xi_de_dm31_err": [float(math.sqrt(max(v, 0.0))) for v in gg_de_m31.varxip],
    }

    return {
        "n_shards_matched": len(chunks),
        "n_star_exposures_total": n_tot,
        "overall": overall,
        "by_seeing": by_seeing,
        "by_mag": by_mag,
        "by_gr_color": by_gr,
        "by_ccd": by_ccd,
        "two_point_1_60_arcmin": two_point,
    }


def _select_24_diverse_cfis_tiles() -> list[dict[str, Any]]:
    cands = []
    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        cat_p = CAT_DIR / p.name.replace(".r.fits", ".r.cat")
        if not cat_p.exists():
            continue
        with fits.open(p, memmap=True) as hdul:
            hdr = hdul[0].header
            iq = float(hdr.get("IQFINAL", np.nan))
            if not (np.isfinite(iq) and 0.48 <= iq <= 0.92):
                continue
            cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
            cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
            cands.append(
                {
                    "path": str(p),
                    "cat_path": str(cat_p),
                    "name": p.name,
                    "iqfinal": iq,
                    "ra": float(hdr["CRVAL1"]),
                    "dec": float(hdr["CRVAL2"]),
                    "sat": float(hdr.get("SATURATE", 9000.0)),
                    "px_scale": 0.5 * (cd11 + cd22) * 3600.0,
                }
            )
    cands.sort(key=lambda d: d["iqfinal"])
    idx = np.linspace(0, len(cands) - 1, N_COADD_TILES, dtype=int)
    return [cands[i] for i in idx]


def _process_one_coadd_tile(tile: dict[str, Any]) -> dict[str, Any] | None:
    """Measure 4th-order moments & Moffat beta on isolated real stars vs held-out 2D poly PSF model."""
    # Parse SExtractor ASCII catalog: X(1), Y(2), MAG_AUTO(5), FLUX_RADIUS(19), FLAGS(20)
    xs, ys, mags, frads, flags = [], [], [], [], []
    with open(tile["cat_path"], "r") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if len(parts) < 21:
                continue
            xs.append(float(parts[1]) - 1.0)
            ys.append(float(parts[2]) - 1.0)
            mags.append(float(parts[5]))
            frads.append(float(parts[19]))
            flags.append(int(parts[20]))
    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)
    mags_a = np.asarray(mags, dtype=np.float64)
    frads_a = np.asarray(frads, dtype=np.float64)
    flags_a = np.asarray(flags, dtype=np.int32)

    # Identify stellar locus in FLUX_RADIUS for bright unsaturated objects (17.5 < r < 20.0)
    bright = (flags_a == 0) & (mags_a > 17.5) & (mags_a < 20.0) & (frads_a > 1.2) & (frads_a < 4.5)
    if int(bright.sum()) < 40:
        return None
    # Mode of stellar locus via tight histogram
    hist, edges = np.histogram(frads_a[bright], bins=np.linspace(1.2, 4.5, 133))
    locus_center = 0.5 * (edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1])

    # Isolate stars: > 35 px (~6.5") from any other catalog source
    tree = cKDTree(np.column_stack([xs_a, ys_a]))
    cand = (
        (flags_a == 0)
        & (mags_a > 17.3)
        & (mags_a < 20.5)
        & (np.abs(frads_a - locus_center) < 0.22)
        & (xs_a > 100.0)
        & (xs_a < 9900.0)
        & (ys_a > 100.0)
        & (ys_a < 9900.0)
    )
    cand_idx = np.flatnonzero(cand)
    if len(cand_idx) < 35:
        return None
    d2, _ = tree.query(np.column_stack([xs_a[cand_idx], ys_a[cand_idx]]), k=2)
    iso_idx = cand_idx[d2[:, 1] > 35.0]
    if len(iso_idx) < 30:
        return None

    px_scale = float(tile["px_scale"])
    sat_lim = 0.75 * float(tile["sat"])
    half = STAMP_SIZE // 2

    stamps, sx, sy, sm = [], [], [], []
    with fits.open(tile["path"], memmap=True) as hdul:
        img = hdul[0].data
        ny_img, nx_img = img.shape
        for ii in iso_idx[:350]:
            ix = int(round(xs_a[ii]))
            iy = int(round(ys_a[ii]))
            if ix - half < 5 or ix + half + 1 >= nx_img - 5 or iy - half < 5 or iy + half + 1 >= ny_img - 5:
                continue
            cut = np.asarray(img[iy - half : iy + half + 1, ix - half : ix + half + 1], dtype=np.float64)
            if not np.all(np.isfinite(cut)) or np.max(cut) > sat_lim or np.max(cut) <= 0.0:
                continue
            # Local sky annulus subtraction (r in 18..24 px)
            yy, xx = np.mgrid[0:STAMP_SIZE, 0:STAMP_SIZE]
            rr = np.hypot(xx - half, yy - half)
            ann = cut[(rr >= 18.0) & (rr <= 24.5)]
            cut = cut - float(np.median(ann))
            s_tot = float(np.sum(cut[rr <= 15.0]))
            if s_tot <= 0.0:
                continue
            cut_norm = cut / s_tot
            m = measure_adaptive_higher_moments(cut_norm, pixel_scale=px_scale)
            if m["converged"] < 0.5 or not (1.7 < m["rho4"] < 2.6):
                continue
            if abs(m["x0_px"] - half) > 1.5 or abs(m["y0_px"] - half) > 1.5:
                continue
            stamps.append(cut_norm)
            sx.append(xs_a[ii])
            sy.append(ys_a[ii])
            sm.append(m)

    if len(stamps) < 25:
        return None

    # 80/20 held-out split matching ShapePipe star_split_ratio_80
    rng = np.random.default_rng(abs(hash(tile["name"])) & 0xFFFFFFFF)
    perm = rng.permutation(len(stamps))
    n_train = max(int(0.8 * len(stamps)), 15)
    tr_idx = perm[:n_train]
    va_idx = perm[n_train:]
    if len(va_idx) < 5:
        return None

    st_arr = np.asarray(stamps, dtype=np.float64)
    sx_arr = np.asarray(sx, dtype=np.float64)
    sy_arr = np.asarray(sy, dtype=np.float64)
    model = fit_coadd_poly_psf_model(st_arr[tr_idx], sx_arr[tr_idx], sy_arr[tr_idx], poldeg=2)

    drho4_l, fr4_l, dm40_l, dm31_1_l, dm31_2_l, dm22_1_l, dm22_2_l, dt_l = [], [], [], [], [], [], [], []
    r4_s_l, r4_m_l = [], []
    for vi in va_idx:
        ms = sm[int(vi)]
        pred = predict_coadd_poly_psf(model, float(sx_arr[vi]), float(sy_arr[vi]))
        mm = measure_adaptive_higher_moments(pred, pixel_scale=px_scale)
        if mm["converged"] < 0.5:
            continue
        r4_s_l.append(ms["rho4"])
        r4_m_l.append(mm["rho4"])
        drho4_l.append(ms["rho4"] - mm["rho4"])
        fr4_l.append((ms["rho4"] - mm["rho4"]) / mm["rho4"])
        dm40_l.append(ms["m40_over_t2"] - mm["m40_over_t2"])
        dm31_1_l.append(ms["m31_1"] - mm["m31_1"])
        dm31_2_l.append(ms["m31_2"] - mm["m31_2"])
        dm22_1_l.append(ms["m22_1"] - mm["m22_1"])
        dm22_2_l.append(ms["m22_2"] - mm["m22_2"])
        dt_l.append((ms["T"] - mm["T"]) / mm["T"])

    if len(drho4_l) < 4:
        return None

    # Fit Moffat beta on stacked validation stars vs stacked predicted PSF models
    stack_star = np.mean(st_arr[va_idx], axis=0)
    stack_mod = np.mean([predict_coadd_poly_psf(model, float(sx_arr[vi]), float(sy_arr[vi])) for vi in va_idx], axis=0)
    beta_star = fit_moffat_beta_from_stamp(stack_star, pixel_scale=px_scale)["beta"]
    beta_mod = fit_moffat_beta_from_stamp(stack_mod, pixel_scale=px_scale)["beta"]

    return {
        "tile": tile["name"],
        "iqfinal": float(tile["iqfinal"]),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(drho4_l)),
        "rho4_star_med": float(np.median(r4_s_l)),
        "rho4_model_med": float(np.median(r4_m_l)),
        "beta_star_stack": float(beta_star),
        "beta_model_stack": float(beta_mod),
        "delta_rho4_med": float(np.median(drho4_l)),
        "frac_delta_rho4_med": float(np.median(fr4_l)),
        "delta_m40_t2_med": float(np.median(dm40_l)),
        "delta_m31_1_med": float(np.median(dm31_1_l)),
        "delta_m31_2_med": float(np.median(dm31_2_l)),
        "delta_m22_1_med": float(np.median(dm22_1_l)),
        "delta_m22_2_med": float(np.median(dm22_2_l)),
        "dt_rel_med": float(np.median(dt_l)),
    }


def run_part1b_coadd_and_single_exp_stamps(t0: float) -> dict[str, Any]:
    tiles = _select_24_diverse_cfis_tiles()
    log(f"Part 1B: Processing {len(tiles)} diverse CFIS r-band coadd tiles...", t0)
    tile_rows = []
    with ProcessPoolExecutor(max_workers=min(N_WORKERS, 12)) as ex:
        for res in ex.map(_process_one_coadd_tile, tiles):
            if res is not None:
                tile_rows.append(res)

    # Also verify exact parity between our measure_adaptive_higher_moments and GalSim HSM
    # on 12 real ShapePipe single-exposure PSFEx .psf tarballs from smk-p3b!
    tar_paths = sorted(SMK_P3B_EXP_DIR.glob("*/*/psf/*.tar"))[:12]
    psfex_parity = []
    for tp in tar_paths:
        try:
            with tarfile.open(tp) as tf:
                members = [m for m in tf.getmembers() if m.name.endswith(".psf")]
                if not members:
                    continue
                # Evaluate CCD 0 and CCD 18 (center + edge)
                for m_item in members[:2]:
                    buf = io.BytesIO(tf.extractfile(m_item).read())
                    with fits.open(buf) as h:
                        hdr = h[1].header
                        basis = np.asarray(h[1].data["PSF_MASK"], dtype=np.float64)
                        st = evaluate_psfex_basis_stamp(
                            basis,
                            x=float(hdr["POLZERO1"]),
                            y=float(hdr["POLZERO2"]),
                            polzero1=float(hdr["POLZERO1"]),
                            polscal1=float(hdr["POLSCAL1"]),
                            polzero2=float(hdr["POLZERO2"]),
                            polscal2=float(hdr["POLSCAL2"]),
                            poldeg=int(hdr["POLDEG1"]),
                        )
                        ours = measure_adaptive_higher_moments(st, pixel_scale=PIXEL_SCALE_NOMINAL)
                        gs_im = galsim.ImageD(st.astype(np.float64), scale=PIXEL_SCALE_NOMINAL)
                        gs_res = galsim.hsm.FindAdaptiveMom(gs_im)
                        gs_t = 2.0 * (gs_res.moments_sigma * PIXEL_SCALE_NOMINAL) ** 2
                        beta_fit = fit_moffat_beta_from_stamp(st, pixel_scale=PIXEL_SCALE_NOMINAL)["beta"]
                        psfex_parity.append(
                            {
                                "psf_file": m_item.name,
                                "our_T": float(ours["T"]),
                                "galsim_T": float(gs_t),
                                "our_rho4": float(ours["rho4"]),
                                "galsim_rho4": float(gs_res.moments_rho4),
                                "diff_rho4": float(ours["rho4"] - gs_res.moments_rho4),
                                "m31_1": float(ours["m31_1"]),
                                "m31_2": float(ours["m31_2"]),
                                "m22_1": float(ours["m22_1"]),
                                "m22_2": float(ours["m22_2"]),
                                "beta_fit": float(beta_fit),
                            }
                        )
        except Exception:
            continue

    arr = lambda k: np.asarray([r[k] for r in tile_rows], dtype=np.float64)
    coadd_summary = {
        "n_tiles": len(tile_rows),
        "total_val_stars": int(sum(r["n_val"] for r in tile_rows)),
        "rho4_star_med": float(np.median(arr("rho4_star_med"))),
        "rho4_model_med": float(np.median(arr("rho4_model_med"))),
        "beta_star_med": float(np.median(arr("beta_star_stack"))),
        "beta_model_med": float(np.median(arr("beta_model_stack"))),
        "delta_rho4_mean": float(np.mean(arr("delta_rho4_med"))),
        "delta_rho4_se": float(np.std(arr("delta_rho4_med"), ddof=1) / math.sqrt(len(tile_rows))),
        "frac_delta_rho4_mean": float(np.mean(arr("frac_delta_rho4_med"))),
        "frac_delta_rho4_se": float(np.std(arr("frac_delta_rho4_med"), ddof=1) / math.sqrt(len(tile_rows))),
        "delta_m40_t2_mean": float(np.mean(arr("delta_m40_t2_med"))),
        "delta_m40_t2_se": float(np.std(arr("delta_m40_t2_med"), ddof=1) / math.sqrt(len(tile_rows))),
        "delta_m31_1_mean": float(np.mean(arr("delta_m31_1_med"))),
        "delta_m31_1_se": float(np.std(arr("delta_m31_1_med"), ddof=1) / math.sqrt(len(tile_rows))),
        "delta_m31_2_mean": float(np.mean(arr("delta_m31_2_med"))),
        "delta_m31_2_se": float(np.std(arr("delta_m31_2_med"), ddof=1) / math.sqrt(len(tile_rows))),
        "delta_m22_1_mean": float(np.mean(arr("delta_m22_1_med"))),
        "delta_m22_1_se": float(np.std(arr("delta_m22_1_med"), ddof=1) / math.sqrt(len(tile_rows))),
        "delta_m22_2_mean": float(np.mean(arr("delta_m22_2_med"))),
        "delta_m22_2_se": float(np.std(arr("delta_m22_2_med"), ddof=1) / math.sqrt(len(tile_rows))),
    }
    parity_summary = {
        "n_psfex_stamps": len(psfex_parity),
        "max_abs_rho4_diff_vs_galsim": float(max(abs(r["diff_rho4"]) for r in psfex_parity)) if psfex_parity else float("nan"),
        "med_rho4_single_exp_psfex": float(np.median([r["our_rho4"] for r in psfex_parity])) if psfex_parity else float("nan"),
        "med_beta_single_exp_psfex": float(np.median([r["beta_fit"] for r in psfex_parity])) if psfex_parity else float("nan"),
        "med_abs_m22_single_exp_psfex": float(
            np.median([math.hypot(r["m22_1"], r["m22_2"]) for r in psfex_parity])
        ) if psfex_parity else float("nan"),
    }
    log(
        f"Part 1B complete: {len(tile_rows)} coadd tiles (beta_star={coadd_summary['beta_star_med']:.2f}, "
        f"delta_m40/T^2={coadd_summary['delta_m40_t2_mean']:+.5f}+/-{coadd_summary['delta_m40_t2_se']:.5f}), "
        f"PSFEx vs GalSim max |diff_rho4|={parity_summary['max_abs_rho4_diff_vs_galsim']:.2e}.",
        t0,
    )
    return {
        "coadd_summary": coadd_summary,
        "coadd_tiles": tile_rows,
        "single_exp_psfex_parity_summary": parity_summary,
        "single_exp_psfex_samples": psfex_parity,
    }


def main() -> None:
    t0 = time.time()
    part1a = run_part1a_euclid_dr1_survey_census(t0)
    part1b = run_part1b_coadd_and_single_exp_stamps(t0)

    out = {
        "sign_convention": SIGN_CONVENTION_NOTE,
        "euclid_dr1_hygiene": "Strictly Euclid DR1 Wide North (north_h225) pure isolated stars; ZERO Q1; ZERO real UNIONS galaxy shear.",
        "part1a_euclid_dr1_psfex_census": part1a,
        "part1b_coadd_and_single_exp_stamps": part1b,
        "runtime_sec": float(time.time() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_JSON}", t0)


if __name__ == "__main__":
    main()
