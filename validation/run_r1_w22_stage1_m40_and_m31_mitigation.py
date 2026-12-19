#!/usr/bin/env python3
"""River 1 Wave 22 (Stage 1): Real-Sky MegaCam 40-CCD Static M_31 Template +
Atmospheric GP Benchmark & Coadd M_40 Seeing-Mixture Stacking Survey.

Strictly Euclid DR1-only pure isolated stars (north_h225, ZERO Q1) + UNIONS
v2.0.0 single-exposure PSFEx star catalogues + Wave 21 empirical 8,856-tile
seeing-stack metadata. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology.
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
from typing import Any

from astropy.io import fits
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import treecorr

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "higher_order_mitigation.py"
_spec = importlib.util.spec_from_file_location("higher_order_mitigation", _mod_path)
assert _spec is not None and _spec.loader is not None
_hom = importlib.util.module_from_spec(_spec)
sys.modules["higher_order_mitigation"] = _hom
_spec.loader.exec_module(_hom)

MEGACAM_CCD_NX = _hom.MEGACAM_CCD_NX
MEGACAM_CCD_NY = _hom.MEGACAM_CCD_NY
MEGACAM_N_CCDS = _hom.MEGACAM_N_CCDS
PIXEL_SCALE_NOMINAL = _hom.PIXEL_SCALE_NOMINAL
PSF_BETA_SINGLE_EXP = _hom.PSF_BETA_SINGLE_EXP
SIGN_CONVENTION_NOTE = _hom.SIGN_CONVENTION_NOTE
StaticM31Template = _hom.StaticM31Template
build_seeing_mixture_coadd_psfs = _hom.build_seeing_mixture_coadd_psfs
evaluate_m31_template_repeatability = _hom.evaluate_m31_template_repeatability
fit_effective_moffat_beta = _hom.fit_effective_moffat_beta
fit_predict_exposure_m31_gp_cv = _hom.fit_predict_exposure_m31_gp_cv
fit_predict_exposure_m31_gp_holdout = _hom.fit_predict_exposure_m31_gp_holdout

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
EXPMETA_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
BURST28_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage1_real_sky_higher_moments.json")
W21_META_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_stacks_meta.json")
W21_DIST_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_tiles_dist.npz")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w22_stage1_m40_m31.json")
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))

_DR1_TREE: cKDTree | None = None
_DR1_ISO: np.ndarray | None = None


def log(msg: str, t0: float) -> None:
    print(f"[r1w22-s1 {time.time() - t0:6.1f}s] {msg}", flush=True)


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _chord_from_arcsec(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _load_euclid_dr1_pure_stars(t0: float) -> tuple[cKDTree, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, ZERO Q1) pure isolated stars."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/*.fits"))
    ras, decs, pure_flags = [], [], []
    for fpath in files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            plp = np.asarray(d["m_point_like_prob"], dtype=np.float64)
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int32)
            det = np.asarray(d["m_det_quality_flag"], dtype=np.int32)
            ok = np.isfinite(ra) & np.isfinite(dec)
            is_pure = ok & (plp > 0.90) & (spur == 0) & (det == 0)
            ras.append(ra[ok])
            decs.append(dec[ok])
            pure_flags.append(is_pure[ok])

    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    pure_all = np.concatenate(pure_flags)
    xyz_all = _radec_to_xyz(ra_all, dec_all)
    tree_all = cKDTree(xyz_all)
    pure_idx = np.flatnonzero(pure_all)
    d2, _ = tree_all.query(xyz_all[pure_idx], k=2)
    iso = d2[:, 1] > _chord_from_arcsec(2.0)
    log(
        f"Loaded Euclid DR1 north_h225: {len(ra_all):,} sources, "
        f"{len(pure_idx):,} pure stars, {int(iso.sum()):,} isolated (>2.0\").",
        t0,
    )
    return cKDTree(xyz_all[pure_idx]), iso


def _process_v2_star_shard(star_path: str) -> dict[str, np.ndarray] | None:
    t = pq.read_table(
        star_path,
        columns=[
            "RA",
            "DEC",
            "X",
            "Y",
            "HSM_T_PSF",
            "HSM_T_STAR",
            "HSM_RHO4_PSF",
            "HSM_RHO4_STAR",
            "HSM_M4_1_PSF",
            "HSM_M4_2_PSF",
            "HSM_M4_1_STAR",
            "HSM_M4_2_STAR",
            "HSM_FLAG_PSF",
            "HSM_FLAG_STAR",
            "SNR",
            "CCD_NB",
            "EXPOSURE",
        ],
    )
    ra = t["RA"].to_numpy().astype(np.float64)
    dec = t["DEC"].to_numpy().astype(np.float64)
    in_box = (ra >= 127.5) & (ra <= 188.5) & (dec >= 59.5) & (dec <= 80.5)
    if not np.any(in_box):
        return None
    ok_hsm = in_box & (t["HSM_FLAG_STAR"].to_numpy() == 0) & (t["HSM_FLAG_PSF"].to_numpy() == 0)
    idx = np.flatnonzero(ok_hsm)
    if len(idx) == 0:
        return None

    assert _DR1_TREE is not None and _DR1_ISO is not None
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
    t_psf = t["HSM_T_PSF"].to_numpy().astype(np.float64)[sel]
    t_star = t["HSM_T_STAR"].to_numpy().astype(np.float64)[sel]
    r4_psf = t["HSM_RHO4_PSF"].to_numpy().astype(np.float64)[sel]
    r4_star = t["HSM_RHO4_STAR"].to_numpy().astype(np.float64)[sel]
    m41_psf = t["HSM_M4_1_PSF"].to_numpy().astype(np.float64)[sel]
    m41_star = t["HSM_M4_1_STAR"].to_numpy().astype(np.float64)[sel]
    m42_psf = t["HSM_M4_2_PSF"].to_numpy().astype(np.float64)[sel]
    m42_star = t["HSM_M4_2_STAR"].to_numpy().astype(np.float64)[sel]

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
        "ra": ra[sel][fin],
        "dec": dec[sel][fin],
        "x": t["X"].to_numpy().astype(np.float64)[sel][fin],
        "y": t["Y"].to_numpy().astype(np.float64)[sel][fin],
        "ccd": t["CCD_NB"].to_numpy().astype(np.int32)[sel][fin],
        "exp": t["EXPOSURE"].to_numpy().astype(np.int64)[sel][fin],
        "snr": t["SNR"].to_numpy().astype(np.float64)[sel][fin],
        "r4_psf": r4_psf[fin],
        "r4_star": r4_star[fin],
        "m41_psf": m41_psf[fin],
        "m42_psf": m42_psf[fin],
        "m41_star": m41_star[fin],
        "m42_star": m42_star[fin],
    }


def _compute_gg_2pt(
    ra: np.ndarray,
    dec: np.ndarray,
    g1a: np.ndarray,
    g2a: np.ndarray,
    g1b: np.ndarray | None = None,
    g2b: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Compute 1'-60' TreeCorr spin-2 correlation matching Burst 28 binning."""
    c1 = treecorr.Catalog(ra=ra, dec=dec, g1=g1a, g2=g2a, ra_units="deg", dec_units="deg")
    gg = treecorr.GGCorrelation(min_sep=1.0, max_sep=60.0, nbins=12, sep_units="arcmin", bin_slop=0.1)
    if g1b is None or g2b is None:
        gg.process(c1)
    else:
        c2 = treecorr.Catalog(ra=ra, dec=dec, g1=g1b, g2=g2b, ra_units="deg", dec_units="deg")
        gg.process(c1, c2)
    return {
        "theta_arcmin": [float(v) for v in gg.meanr],
        "xi_p": [float(v) for v in gg.xip],
        "xi_m": [float(v) for v in gg.xim],
        "xi_err": [float(math.sqrt(max(v, 0.0))) for v in gg.varxip],
    }


def _run_gp_holdout_for_exposures(
    args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx, ra, dec, r1, r2, vm, lscale, svar, nvar = args
    p1, p2 = fit_predict_exposure_m31_gp_holdout(
        ra,
        dec,
        r1,
        r2,
        vm,
        length_scale_arcmin=lscale,
        signal_var=svar,
        noise_var=nvar,
    )
    return idx[vm], p1, p2


def run_part1a_m31_mitigation(t0: float) -> dict[str, Any]:
    global _DR1_TREE, _DR1_ISO
    _DR1_TREE, _DR1_ISO = _load_euclid_dr1_pure_stars(t0)

    shards = sorted(glob.glob(f"{V2_BASE}/stars/**/*.parquet", recursive=True))
    log(f"Scanning {len(shards)} UNIONS v2.0.0 PSFEx star shards with {N_WORKERS} workers...", t0)
    chunks: list[dict[str, np.ndarray]] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for res in ex.map(_process_v2_star_shard, shards, chunksize=8):
            if res is not None:
                chunks.append(res)

    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    n_tot = len(data["ra"])
    log(f"Matched {n_tot:,} Euclid-DR1-pure isolated star-exposures across {len(chunks)} shards.", t0)

    # Map exposure -> night using expmeta.npz (fallback: exposure // 100)
    em = np.load(EXPMETA_PATH, allow_pickle=True)
    exp_to_night: dict[int, int] = {}
    for nm, ng in zip(em["names"], em["night"]):
        try:
            exp_to_night[int(str(nm).strip())] = int(ng)
        except ValueError:
            continue
    nights = np.array([exp_to_night.get(int(e), int(e) // 100) for e in data["exp"]], dtype=np.int64)
    uniq_nights = np.unique(nights)
    uniq_exps = np.unique(data["exp"])
    log(f"Unique exposures: {len(uniq_exps):,}, unique nights: {len(uniq_nights):,}.", t0)

    # Exact normalized M_31 units (matching Burst 28 rho4 parity: HSM_M4 = rho4 * m31)
    rho4_med = float(np.median(data["r4_psf"]))
    m31_psf_1 = data["m41_psf"] / data["r4_psf"]
    m31_psf_2 = data["m42_psf"] / data["r4_psf"]
    m31_star_1 = data["m41_star"] / data["r4_star"]
    m31_star_2 = data["m42_star"] / data["r4_star"]
    dm31_1 = m31_star_1 - m31_psf_1
    dm31_2 = m31_star_2 - m31_psf_2

    # Also compute constant-rho4_med scaled version for direct parity cross-check with Burst 28
    dm31_b28_1 = (data["m41_star"] - data["m41_psf"]) / rho4_med
    dm31_b28_2 = (data["m42_star"] - data["m42_psf"]) / rho4_med

    # 1. Repeatability across chronological 50/50 night split and odd/even night split
    med_night = int(np.median(uniq_nights))
    split_chrono = nights <= med_night
    night_rank = np.searchsorted(uniq_nights, nights)
    split_oddeven = (night_rank % 2) == 0

    rep_chrono = evaluate_m31_template_repeatability(
        data["ccd"], data["x"], data["y"], dm31_1, dm31_2, split_chrono, degree=3, ridge_lambda=5.0
    )
    rep_oddeven = evaluate_m31_template_repeatability(
        data["ccd"], data["x"], data["y"], dm31_1, dm31_2, split_oddeven, degree=3, ridge_lambda=5.0
    )
    log(
        f"40-CCD static M_31 repeatability (chrono): r_grid=({rep_chrono['r_grid_m31_1']:.3f}, "
        f"{rep_chrono['r_grid_m31_2']:.3f}), r_ccd=({rep_chrono['r_ccd_mean_m31_1']:.3f}, "
        f"{rep_chrono['r_ccd_mean_m31_2']:.3f}); odd/even r_grid=({rep_oddeven['r_grid_m31_1']:.3f}, "
        f"{rep_oddeven['r_grid_m31_2']:.3f}).",
        t0,
    )

    # 2. Strictly out-of-sample 5-fold night-grouped CV for 40-CCD static M_31 template
    # Test polynomial degrees 0 (CCD constant), 1, 2, 3
    rng = np.random.default_rng(2026121822)
    shuffled_nights = rng.permutation(uniq_nights)
    night_folds = np.array_split(shuffled_nights, 5)
    fold_id = np.zeros(n_tot, dtype=np.int32)
    for fi, nf in enumerate(night_folds):
        fold_id[np.isin(nights, nf)] = fi

    degree_scan: dict[str, Any] = {}
    pred_static_deg3 = (np.zeros(n_tot, dtype=np.float64), np.zeros(n_tot, dtype=np.float64))
    for deg in (0, 1, 2, 3):
        p1_cv = np.zeros(n_tot, dtype=np.float64)
        p2_cv = np.zeros(n_tot, dtype=np.float64)
        for fi in range(5):
            tr = fold_id != fi
            va = fold_id == fi
            tpl = StaticM31Template(degree=deg, ridge_lambda=5.0).fit(
                data["ccd"][tr], data["x"][tr], data["y"][tr], dm31_1[tr], dm31_2[tr]
            )
            p1_cv[va], p2_cv[va] = tpl.predict(data["ccd"][va], data["x"][va], data["y"][va])
        r1_post = dm31_1 - p1_cv
        r2_post = dm31_2 - p2_cv
        tp_deg = _compute_gg_2pt(data["ra"], data["dec"], r1_post, r2_post)
        degree_scan[f"deg{deg}"] = {
            "rms": float(np.sqrt(np.mean(r1_post ** 2 + r2_post ** 2))),
            "xi_p_mean_1_10": float(np.mean(tp_deg["xi_p"][:6])),
            "xi_p_mean_10_60": float(np.mean(tp_deg["xi_p"][6:])),
        }
        if deg == 3:
            pred_static_deg3 = (p1_cv, p2_cv)

    dm31_post_static_1 = dm31_1 - pred_static_deg3[0]
    dm31_post_static_2 = dm31_2 - pred_static_deg3[1]

    # Full-sample 40-CCD template map for visualization
    tpl_full = StaticM31Template(degree=3, ridge_lambda=5.0).fit(
        data["ccd"], data["x"], data["y"], dm31_1, dm31_2
    )
    ccd_summary = []
    for c in range(MEGACAM_N_CCDS):
        m = data["ccd"] == c
        if np.any(m):
            p1_c, p2_c = tpl_full.predict(
                np.array([c]), np.array([0.5 * MEGACAM_CCD_NX]), np.array([0.5 * MEGACAM_CCD_NY])
            )
            ccd_summary.append(
                {
                    "ccd": int(c),
                    "n": int(np.sum(m)),
                    "dm31_1_mean": float(np.mean(dm31_1[m])),
                    "dm31_2_mean": float(np.mean(dm31_2[m])),
                    "dm31_1_post_static_mean": float(np.mean(dm31_post_static_1[m])),
                    "dm31_2_post_static_mean": float(np.mean(dm31_post_static_2[m])),
                    "template_center_1": float(p1_c[0]),
                    "template_center_2": float(p2_c[0]),
                }
            )

    # 3. Strictly out-of-sample 70/30 held-out per-exposure atmospheric GP on post-static residuals
    # Using a fixed 30% held-out validation set per exposure eliminates any leave-one-out
    # noise-echo negative correlation artifact when measuring 2-point xi_+(theta) on held-out stars.
    order = np.argsort(data["exp"])
    exp_sorted = data["exp"][order]
    splits = np.flatnonzero(np.diff(exp_sorted)) + 1
    groups = np.split(order, splits)
    rng_val = np.random.default_rng(2026121899)
    val_mask = rng_val.random(n_tot) < 0.30
    log(
        f"Running strictly held-out 70/30 per-exposure atmospheric GP across {len(groups):,} exposures "
        f"({int(val_mask.sum()):,} held-out validation stars)...",
        t0,
    )

    gp_results: dict[str, Any] = {}
    dm31_post_gp8_val_1 = dm31_post_static_1[val_mask].copy()
    dm31_post_gp8_val_2 = dm31_post_static_2[val_mask].copy()
    for lscale_am in (4.0, 8.0, 15.0):
        tasks = [
            (
                g,
                data["ra"][g],
                data["dec"][g],
                dm31_post_static_1[g],
                dm31_post_static_2[g],
                val_mask[g],
                lscale_am,
                1.5e-6,
                8.0e-5,
            )
            for g in groups
            if int(np.sum(~val_mask[g])) >= 4 and int(np.sum(val_mask[g])) >= 1
        ]
        gp_p1 = np.zeros(n_tot, dtype=np.float64)
        gp_p2 = np.zeros(n_tot, dtype=np.float64)
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for va_idx, p1, p2 in ex.map(_run_gp_holdout_for_exposures, tasks, chunksize=16):
                gp_p1[va_idx] = p1
                gp_p2[va_idx] = p2
        r1_gp_val = dm31_post_static_1[val_mask] - gp_p1[val_mask]
        r2_gp_val = dm31_post_static_2[val_mask] - gp_p2[val_mask]
        tp_gp = _compute_gg_2pt(data["ra"][val_mask], data["dec"][val_mask], r1_gp_val, r2_gp_val)
        gp_results[f"gp_{int(lscale_am)}am"] = {
            "length_scale_arcmin": float(lscale_am),
            "rms": float(np.sqrt(np.mean(r1_gp_val ** 2 + r2_gp_val ** 2))),
            "two_point": tp_gp,
        }
        if abs(lscale_am - 8.0) < 1e-6:
            dm31_post_gp8_val_1 = r1_gp_val
            dm31_post_gp8_val_2 = r2_gp_val

    # 4. Full 1'-60' 2-point correlation suite (full sample + strictly matched 30% held-out validation set)
    log("Computing 1'-60' TreeCorr auto & cross 2-point correlations...", t0)
    tp_base = _compute_gg_2pt(data["ra"], data["dec"], dm31_1, dm31_2)
    tp_base_val = _compute_gg_2pt(data["ra"][val_mask], data["dec"][val_mask], dm31_1[val_mask], dm31_2[val_mask])
    tp_base_b28parity = _compute_gg_2pt(data["ra"], data["dec"], dm31_b28_1, dm31_b28_2)
    tp_static = _compute_gg_2pt(data["ra"], data["dec"], dm31_post_static_1, dm31_post_static_2)
    tp_static_gp8 = gp_results["gp_8am"]["two_point"]

    # Zhang+23 cross-correlations with M_31^PSF
    tp_psf_auto = _compute_gg_2pt(data["ra"], data["dec"], m31_psf_1, m31_psf_2)
    tp_psf_x_base = _compute_gg_2pt(data["ra"], data["dec"], m31_psf_1, m31_psf_2, dm31_1, dm31_2)
    tp_psf_x_gp8 = _compute_gg_2pt(
        data["ra"][val_mask],
        data["dec"][val_mask],
        m31_psf_1[val_mask],
        m31_psf_2[val_mask],
        dm31_post_gp8_val_1,
        dm31_post_gp8_val_2,
    )

    # Fractional reduction in xi_p across 1'-60'
    xi_base = np.asarray(tp_base["xi_p"])
    xi_base_val = np.asarray(tp_base_val["xi_p"])
    xi_stat = np.asarray(tp_static["xi_p"])
    xi_gp8 = np.asarray(tp_static_gp8["xi_p"])
    red_static = float(1.0 - np.sum(np.maximum(xi_stat, 0.0)) / max(np.sum(np.maximum(xi_base, 0.0)), 1e-18))
    red_gp8 = float(1.0 - np.sum(np.maximum(xi_gp8, 0.0)) / max(np.sum(np.maximum(xi_base_val, 0.0)), 1e-18))
    log(
        f"Spin-2 xi_+(Delta M_31) reduction (1'-60'): static_40ccd = {100*red_static:.1f}%, "
        f"static_40ccd+gp8 (strict 30% holdout) = {100*red_gp8:.1f}%.",
        t0,
    )

    return {
        "n_star_exposures": int(n_tot),
        "n_exposures": int(len(uniq_exps)),
        "n_nights": int(len(uniq_nights)),
        "rho4_psf_med": rho4_med,
        "repeatability_chrono_50_50": rep_chrono,
        "repeatability_odd_even_nights": rep_oddeven,
        "static_degree_scan_5fold_cv": degree_scan,
        "ccd_40_summary": ccd_summary,
        "two_point_1_60_arcmin": {
            "baseline_psfex": tp_base,
            "baseline_psfex_val30": tp_base_val,
            "baseline_b28_rho4med_parity": tp_base_b28parity,
            "static_40ccd_deg3_cv": tp_static,
            "static_40ccd_plus_gp8_cv": tp_static_gp8,
            "gp_length_scale_scan": {k: v["two_point"] for k, v in gp_results.items()},
            "zhang23_m31_psf_auto": tp_psf_auto,
            "zhang23_m31_psf_x_base_dm31": tp_psf_x_base,
            "zhang23_m31_psf_x_gp8_dm31": tp_psf_x_gp8,
        },
        "xi_p_positive_sum_reduction_static": red_static,
        "xi_p_positive_sum_reduction_static_gp8": red_gp8,
    }


def _single_exp_beta_for_seeing(iq_arcsec: float, seeing_table: list[dict[str, Any]]) -> float:
    """Map single-exposure seeing IQ to effective model Moffat beta reproducing Burst 28 Delta M_40(IQ)."""
    # Burst 28 measured Delta(M_40/T^2) vs seeing on single-exp ShapePipe PSFEx:
    # ~ -0.00256 at 0.55", -0.00051 at 0.62", +0.00017 survey-wide, +0.00049 at 0.85".
    # Around beta=3.513, d(M_40/T^2)/d(beta) ~ -0.0115 -> beta_model = beta_true + dm40 / 0.0115.
    xs = np.array([row["x_med"] for row in seeing_table], dtype=np.float64)
    ys = np.array([row["delta_m40_t2"] for row in seeing_table], dtype=np.float64)
    dm40 = float(np.interp(iq_arcsec, xs, ys))
    return float(np.clip(PSF_BETA_SINGLE_EXP + dm40 / 0.0115, 2.5, 5.5))


def run_part1b_coadd_m40_stacking(t0: float) -> dict[str, Any]:
    log("Running Part 1B: Coadd M_40 Moffat-wing stacking closure across ladder & 8,856-tile UNIONS stacks...", t0)
    b28 = json.loads(BURST28_S1_JSON.read_text())
    seeing_table = b28["part1a_euclid_dr1_psfex_census"]["by_seeing"]
    w21_meta = json.loads(W21_META_JSON.read_text())
    w21_dist = np.load(W21_DIST_NPZ)

    def _eval_stack_list(stacks: list[dict[str, Any]]) -> dict[str, Any]:
        by_stratum: dict[str, list[dict[str, Any]]] = {}
        for st in stacks:
            iq = np.asarray(st["iq_arcsec"], dtype=np.float64)
            e1 = np.asarray(st["e1_psf"], dtype=np.float64)
            e2 = np.asarray(st["e2_psf"], dtype=np.float64)
            w = np.asarray(st["w_ivar"], dtype=np.float64)

            # Ideal single-exp PSFs
            out_ideal = build_seeing_mixture_coadd_psfs(iq, e1, e2, w, beta_true=PSF_BETA_SINGLE_EXP)
            # Realistic single-exp PSFEx models carrying Burst 28 seeing-dependent Delta M_40(IQ_k)
            betas_real = np.array([_single_exp_beta_for_seeing(float(x), seeing_table) for x in iq])
            out_real = build_seeing_mixture_coadd_psfs(
                iq, e1, e2, w, beta_true=PSF_BETA_SINGLE_EXP, beta_single_exp_model=betas_real
            )
            beta_eff_true = fit_effective_moffat_beta(out_ideal["psf_true"])

            rec = {
                "tile_key": int(st["tile_key"]),
                "delta_iq": float(st["delta_iq"]),
                "iq_mean": float(st["iq_mean"]),
                "beta_eff_true_coadd": float(beta_eff_true),
                "rho4_true_coadd": float(out_ideal["moments"]["true"]["rho4"]),
                "m40_t2_true_coadd": float(out_ideal["moments"]["true"]["m40_over_t2"]),
                "single_moffat": out_ideal["residuals"]["single_moffat"],
                "swarp_stacked_ideal": out_ideal["residuals"]["swarp_stacked"],
                "swarp_stacked_realistic": out_real["residuals"]["swarp_stacked"],
                "naive_unweighted": out_ideal["residuals"]["naive_unweighted"],
            }
            by_stratum.setdefault(str(st["stratum"]), []).append(rec)

        summary: dict[str, Any] = {}
        for strat, rows in by_stratum.items():
            summary[strat] = {
                "n_stacks": len(rows),
                "delta_iq_mean": float(np.mean([r["delta_iq"] for r in rows])),
                "beta_eff_true_coadd_mean": float(np.mean([r["beta_eff_true_coadd"] for r in rows])),
                "single_moffat_dm40_t2_mean": float(np.mean([r["single_moffat"]["delta_m40_t2"] for r in rows])),
                "single_moffat_dm40_t2_std": float(np.std([r["single_moffat"]["delta_m40_t2"] for r in rows])),
                "swarp_ideal_dm40_t2_mean": float(np.mean([r["swarp_stacked_ideal"]["delta_m40_t2"] for r in rows])),
                "swarp_real_dm40_t2_mean": float(np.mean([r["swarp_stacked_realistic"]["delta_m40_t2"] for r in rows])),
                "swarp_real_dm40_t2_std": float(np.std([r["swarp_stacked_realistic"]["delta_m40_t2"] for r in rows])),
                "naive_dm40_t2_mean": float(np.mean([r["naive_unweighted"]["delta_m40_t2"] for r in rows])),
                "naive_dT_rel_rms": float(np.sqrt(np.mean([r["naive_unweighted"]["delta_T_rel"] ** 2 for r in rows]))),
            }
        return {"by_stratum": summary, "stacks": by_stratum}

    ladder_res = _eval_stack_list(w21_meta["ladder_stacks"])
    emp_res = _eval_stack_list(w21_meta["empirical_selected_stacks"])

    # Survey-wide 8,856-tile distribution summary (1,000 representative draws preserving exact n_exp, iq_mean, delta_iq, w_ratio)
    rng = np.random.default_rng(2026121823)
    n_tiles = len(w21_dist["n_exp"])
    draw_idx = rng.choice(n_tiles, size=500, replace=False)
    dm40_single_all = []
    dm40_swarp_real_all = []
    beta_eff_all = []
    for ti in draw_idx:
        ne = int(w21_dist["n_exp"][ti])
        iq_m = float(w21_dist["iq_mean"][ti])
        diq = float(w21_dist["delta_iq"][ti])
        wr = float(w21_dist["w_ratio"][ti])
        # Spread exposure seeings linearly across [iq_m - diq/2, iq_m + diq/2]
        iq_k = np.clip(np.linspace(iq_m - 0.5 * diq, iq_m + 0.5 * diq, ne), 0.42, 1.35)
        w_k = np.geomspace(1.0, max(wr, 1.0), ne)
        rng.shuffle(w_k)
        w_k /= np.sum(w_k)
        e1_k = np.zeros(ne)
        e2_k = np.zeros(ne)
        out_id = build_seeing_mixture_coadd_psfs(iq_k, e1_k, e2_k, w_k, beta_true=PSF_BETA_SINGLE_EXP, oversample=2)
        betas_r = np.array([_single_exp_beta_for_seeing(float(x), seeing_table) for x in iq_k])
        out_re = build_seeing_mixture_coadd_psfs(
            iq_k, e1_k, e2_k, w_k, beta_true=PSF_BETA_SINGLE_EXP, beta_single_exp_model=betas_r, oversample=2
        )
        dm40_single_all.append(out_id["residuals"]["single_moffat"]["delta_m40_t2"])
        dm40_swarp_real_all.append(out_re["residuals"]["swarp_stacked"]["delta_m40_t2"])
        if len(beta_eff_all) < 100:
            beta_eff_all.append(fit_effective_moffat_beta(out_id["psf_true"]))

    dm40_s = np.asarray(dm40_single_all)
    dm40_w = np.asarray(dm40_swarp_real_all)
    survey_8856 = {
        "n_tiles_population": int(n_tiles),
        "n_tiles_sampled": int(len(draw_idx)),
        "single_moffat_dm40_t2": {
            "mean": float(np.mean(dm40_s)),
            "median": float(np.median(dm40_s)),
            "p75": float(np.percentile(dm40_s, 75)),
            "p95": float(np.percentile(dm40_s, 95)),
        },
        "swarp_stacked_realistic_dm40_t2": {
            "mean": float(np.mean(dm40_w)),
            "median": float(np.median(dm40_w)),
            "p75": float(np.percentile(dm40_w, 75)),
            "p95": float(np.percentile(dm40_w, 95)),
        },
        "beta_eff_true_coadd_median": float(np.median(beta_eff_all)),
        "beta_eff_true_coadd_p10": float(np.percentile(beta_eff_all, 10)),
    }
    log(
        f"8,856-tile survey M_40: single-Moffat mean={survey_8856['single_moffat_dm40_t2']['mean']:.5f} "
        f"(p95={survey_8856['single_moffat_dm40_t2']['p95']:.5f}), "
        f"SWarp-stacked realistic mean={survey_8856['swarp_stacked_realistic_dm40_t2']['mean']:.5f}.",
        t0,
    )

    return {
        "ladder_dIQ_0_to_0p45": ladder_res["by_stratum"],
        "empirical_stratified_Q1_to_P95": emp_res["by_stratum"],
        "empirical_8856_tile_survey": survey_8856,
    }


def main() -> None:
    t0 = time.time()
    p1a = run_part1a_m31_mitigation(t0)
    p1b = run_part1b_coadd_m40_stacking(t0)

    out = {
        "meta": {
            "wave": "river-1-wave22-stage1",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "blinding": "STRICTLY Euclid-DR1-pure isolated stars (north_h225, ZERO Q1) + PSFEx star catalogues + empirical exposure-stack metadata. ZERO real UNIONS galaxy shear.",
            "walltime_s": float(time.time() - t0),
        },
        "part1a_spin2_m31_static_and_gp": p1a,
        "part1b_coadd_m40_stacking": p1b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
