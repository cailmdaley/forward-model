#!/usr/bin/env python3
"""Curiosity Delta Burst 11 (Stage 1): Real UNIONS MegaCam PSFEx / ShapePipe PSF-star
(g-r, r-i) color distribution, Euclid DR1 184 deg^2 point-source purity cross-check (ZERO Q1!),
Galactic-latitude |b| spatial drift, and empirical star chromatic PSF size slope.

STRICT HARD BLINDING WALL:
- Star catalogs (v2.0.0/catalogs/stars), single-object photometry (comprehensive),
  tomographic bin membership/weights (calibrated WITHOUT e1, e2), and Euclid DR1 MER
  point-source flags + photo-z ONLY.
- NEVER loads galaxy shear (e1, e2), NEVER computes real galaxy-galaxy E-mode shear
  auto-spectra (xi_pm, E_n, C_ell^EE) or real cosmology.
- Strictly Euclid DR1-only (ZERO Euclid Q1!).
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
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.euclid_blends import chord_from_arcsec, radec_to_unit_xyz
from narcissus.megacam_chromatic_psf import (
    equatorial_to_galactic_b,
    fit_chromatic_psf_size_correction,
    load_megacam_sed_library,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_megacam_psf_stars.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")

B_FINE_EDGES = [20.0, 35.0, 45.0, 55.0, 65.0, 75.0, 90.0]
B_ZONE_DEFS = {
    "low_b": (0.0, 45.0),
    "mid_b": (45.0, 65.0),
    "high_b": (65.0, 90.5),
}


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray) -> np.ndarray:
    m = mag.astype(np.float64)
    f = flag.astype(np.int32)
    e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & (f == 0)
    return np.where(ok, m - e, np.nan)


def _join_by_tile_number(
    cal_tile: np.ndarray,
    cal_num: np.ndarray,
    comp_tile: np.ndarray,
    comp_num: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(np.concatenate([cal_tile.astype(str), comp_tile.astype(str)]), return_inverse=True)
    n_cal = len(cal_tile)
    key_scale = np.int64(10_000_000)
    cal_key = inv[:n_cal].astype(np.int64) * key_scale + cal_num.astype(np.int64)
    comp_key = inv[n_cal:].astype(np.int64) * key_scale + comp_num.astype(np.int64)
    order = np.argsort(comp_key)
    comp_key_s = comp_key[order]
    pos = np.searchsorted(comp_key_s, cal_key)
    in_bounds = pos < len(comp_key_s)
    safe_pos = np.where(in_bounds, pos, 0)
    exact = in_bounds & (comp_key_s[safe_pos] == cal_key)
    return exact, np.where(exact, order[safe_pos], -1)


def _process_shard(star_path: str) -> dict[str, Any] | None:
    """Process one Norder=5 shard: match MegaCam PSF stars & S1-S4 galaxies to comprehensive photometry."""
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    cal_path = f"{V2_BASE}/calibrated/{rel}"
    if not os.path.exists(comp_path):
        return None

    st_cols = ["RA", "DEC", "HSM_T_STAR", "HSM_T_PSF", "HSM_FLAG_STAR", "HSM_FLAG_PSF", "MAG", "SNR", "ACCEPTED"]
    st = pq.read_table(star_path, columns=st_cols)
    if st.num_rows == 0:
        return None

    ra_s = st["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_s = st["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
    t_star = st["HSM_T_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    t_psf = st["HSM_T_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    f_st = st["HSM_FLAG_STAR"].to_numpy(zero_copy_only=False)
    f_ps = st["HSM_FLAG_PSF"].to_numpy(zero_copy_only=False)
    mag_s = st["MAG"].to_numpy(zero_copy_only=False).astype(np.float32)
    snr_s = st["SNR"].to_numpy(zero_copy_only=False).astype(np.float32)
    acc_s = st["ACCEPTED"].to_numpy(zero_copy_only=False).astype(np.int8)

    ok_st = (
        np.isfinite(ra_s)
        & np.isfinite(dec_s)
        & (f_st == 0)
        & (f_ps == 0)
        & np.isfinite(t_star)
        & np.isfinite(t_psf)
        & (t_psf > 0.05)
    )
    if not np.any(ok_st):
        return None

    ra_s, dec_s = ra_s[ok_st], dec_s[ok_st]
    dt_rel = (t_star[ok_st] - t_psf[ok_st]) / t_psf[ok_st]
    mag_s, snr_s, acc_s = mag_s[ok_st], snr_s[ok_st], acc_s[ok_st]

    comp_cols = [
        "XWIN_WORLD",
        "YWIN_WORLD",
        "TILE_ID",
        "NUMBER",
        "MAG_GAAP_1p0_g",
        "MAG_GAAP_1p0_r",
        "MAG_GAAP_1p0_i",
        "FLAG_GAAP_1p0_g",
        "FLAG_GAAP_1p0_r",
        "FLAG_GAAP_1p0_i",
        "EXTINCTION_g",
        "EXTINCTION_r",
        "EXTINCTION_i",
    ]
    comp = pq.read_table(comp_path, columns=comp_cols)
    ra_c = comp["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_c = comp["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    g10 = _clean_mag(
        comp["MAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False),
        comp["FLAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False),
        comp["EXTINCTION_g"].to_numpy(zero_copy_only=False),
    )
    r10 = _clean_mag(
        comp["MAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False),
        comp["FLAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False),
        comp["EXTINCTION_r"].to_numpy(zero_copy_only=False),
    )
    i10 = _clean_mag(
        comp["MAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False),
        comp["FLAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False),
        comp["EXTINCTION_i"].to_numpy(zero_copy_only=False),
    )
    gr_c = g10 - r10
    ri_c = r10 - i10

    # Match stars -> comprehensive within 0.5"
    tree = cKDTree(radec_to_unit_xyz(ra_c, dec_c))
    _, ci = tree.query(radec_to_unit_xyz(ra_s, dec_s), k=1, distance_upper_bound=chord_from_arcsec(0.5))
    matched = ci < len(ra_c)

    out_stars: dict[str, np.ndarray] = {}
    if np.any(matched):
        ci_m = ci[matched]
        gr_m = gr_c[ci_m]
        ri_m = ri_c[ci_m]
        r_m = r10[ci_m]
        ok_col = np.isfinite(gr_m) & (gr_m > -1.0) & (gr_m < 3.5) & np.isfinite(ri_m) & (ri_m > -1.0) & (ri_m < 3.5)
        if np.any(ok_col):
            # Deduplicate by comprehensive object index (averaging multi-exposure dT_rel & taking max ACCEPTED)
            ci_ok = ci_m[ok_col]
            dt_ok = dt_rel[matched][ok_col]
            acc_ok = acc_s[matched][ok_col]
            mag_ok = mag_s[matched][ok_col]
            snr_ok = snr_s[matched][ok_col]
            ra_ok = ra_s[matched][ok_col]
            dec_ok = dec_s[matched][ok_col]

            order = np.argsort(ci_ok)
            ci_s = ci_ok[order]
            uniq, starts, counts = np.unique(ci_s, return_index=True, return_counts=True)
            # Fast group reductions
            dt_mean = np.add.reduceat(dt_ok[order], starts) / counts
            acc_any = np.maximum.reduceat(acc_ok[order], starts)
            mag_med = np.add.reduceat(mag_ok[order].astype(np.float64), starts) / counts
            snr_med = np.add.reduceat(snr_ok[order].astype(np.float64), starts) / counts

            out_stars = {
                "ra": ra_ok[order][starts].astype(np.float32),
                "dec": dec_ok[order][starts].astype(np.float32),
                "gr": gr_c[uniq].astype(np.float32),
                "ri": ri_c[uniq].astype(np.float32),
                "r_mag": r10[uniq].astype(np.float32),
                "mag_st": mag_med.astype(np.float32),
                "snr_st": snr_med.astype(np.float32),
                "dt_rel": dt_mean.astype(np.float32),
                "accepted": acc_any.astype(np.int8),
                "n_exp": counts.astype(np.int16),
            }

    # Subsample UNIONS S1-S4 galaxies in this shard (STRICT BLINDING: NO e1, e2!)
    out_gals: dict[str, np.ndarray] = {}
    if os.path.exists(cal_path):
        cal_cols = ["RA", "Dec", "w_des", "TOM_BIN_ID", "TILE_ID", "NUMBER"]
        cal = pq.read_table(cal_path, columns=cal_cols)
        if cal.num_rows > 0:
            c_tile = cal["TILE_ID"].to_numpy(zero_copy_only=False)
            c_num = cal["NUMBER"].to_numpy(zero_copy_only=False)
            m_tile = comp["TILE_ID"].to_numpy(zero_copy_only=False)
            m_num = comp["NUMBER"].to_numpy(zero_copy_only=False)
            has_c, cidx = _join_by_tile_number(c_tile, c_num, m_tile, m_num)
            tomo = cal["TOM_BIN_ID"].to_numpy(zero_copy_only=False).astype(np.int8)
            w_des = cal["w_des"].to_numpy(zero_copy_only=False).astype(np.float32)
            ra_g = cal["RA"].to_numpy(zero_copy_only=False).astype(np.float32)
            dec_g = cal["Dec"].to_numpy(zero_copy_only=False).astype(np.float32)
            safe_ci = np.maximum(cidx, 0)
            gr_g = np.where(has_c, gr_c[safe_ci], np.nan)
            ri_g = np.where(has_c, ri_c[safe_ci], np.nan)
            ok_g = (
                has_c
                & (tomo >= 1)
                & (tomo <= 4)
                & np.isfinite(gr_g)
                & (gr_g > -1.0)
                & (gr_g < 3.5)
                & np.isfinite(ri_g)
                & (ri_g > -1.0)
                & (ri_g < 3.5)
                & np.isfinite(w_des)
                & (w_des > 0.0)
            )
            idx_g = np.flatnonzero(ok_g)
            # Keep every 10th galaxy per shard (~10% stratified sample -> ~8M galaxies across footprint, fast!)
            idx_g = idx_g[::10]
            if len(idx_g) > 0:
                out_gals = {
                    "ra": ra_g[idx_g],
                    "dec": dec_g[idx_g],
                    "tomo": tomo[idx_g],
                    "w": w_des[idx_g],
                    "gr": gr_g[idx_g].astype(np.float32),
                    "ri": ri_g[idx_g].astype(np.float32),
                }

    return {"stars": out_stars, "gals": out_gals}


def _summarize_colors(gr: np.ndarray, ri: np.ndarray, w: np.ndarray | None = None) -> dict[str, Any]:
    ok = np.isfinite(gr) & np.isfinite(ri)
    if w is not None:
        ok &= np.isfinite(w) & (w > 0.0)
    n = int(np.sum(ok))
    if n < 20:
        return {"n": n}
    g = gr[ok].astype(np.float64)
    r = ri[ok].astype(np.float64)
    ws = np.ones(n, dtype=np.float64) if w is None else w[ok].astype(np.float64)
    ws = ws / np.sum(ws)
    gr_q = np.quantile(g, [0.10, 0.25, 0.50, 0.75, 0.90]) if w is None else _wquant(g, ws, [0.10, 0.25, 0.50, 0.75, 0.90])
    ri_q = np.quantile(r, [0.10, 0.25, 0.50, 0.75, 0.90]) if w is None else _wquant(r, ws, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "n": n,
        "gr_mean": float(np.sum(ws * g)),
        "gr_med": float(gr_q[2]),
        "gr_iqr": [float(gr_q[1]), float(gr_q[3])],
        "gr_p10_p90": [float(gr_q[0]), float(gr_q[4])],
        "ri_mean": float(np.sum(ws * r)),
        "ri_med": float(ri_q[2]),
        "ri_iqr": [float(ri_q[1]), float(ri_q[3])],
        "f_mdwarf_gr_gt_1p1": float(np.sum(ws * (g > 1.1))),
    }


def _wquant(vals: np.ndarray, weights: np.ndarray, qs: list[float]) -> np.ndarray:
    order = np.argsort(vals)
    v = vals[order]
    cdf = np.cumsum(weights[order])
    cdf /= cdf[-1]
    return np.interp(qs, cdf, v)


def load_dr1_north_h225_minimal(max_files: int = 12) -> dict[str, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, 184 deg^2, ZERO Q1!) point-source flags & photo-z."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))[:max_files]
    cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_extended_flag",
        "m_spurious_flag",
        "pz_phz_median",
    ]
    out: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            for c in cols:
                dtype = np.float64 if c in ("m_right_ascension", "m_declination") else np.float32
                out[c].append(np.asarray(d[c], dtype=dtype))
    return {c: np.concatenate(out[c]) for c in cols}


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=5/Dir=*/Npix=*.parquet"))
    print(f"[Burst 11 Stage 1] Processing {len(star_files)} UNIONS v2.0.0 shards on {n_workers} workers...", flush=True)

    st_chunks: dict[str, list[np.ndarray]] = {
        k: [] for k in ("ra", "dec", "gr", "ri", "r_mag", "mag_st", "snr_st", "dt_rel", "accepted", "n_exp")
    }
    gal_chunks: dict[str, list[np.ndarray]] = {k: [] for k in ("ra", "dec", "tomo", "w", "gr", "ri")}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_process_shard, star_files, chunksize=16):
            if res is None:
                continue
            if res["stars"]:
                for k in st_chunks:
                    st_chunks[k].append(res["stars"][k])
            if res["gals"]:
                for k in gal_chunks:
                    gal_chunks[k].append(res["gals"][k])

    stars = {k: np.concatenate(v) for k, v in st_chunks.items()}
    gals = {k: np.concatenate(v) for k, v in gal_chunks.items()}
    print(
        f"[Burst 11] Loaded {len(stars['ra']):,} unique MegaCam PSF stars and "
        f"{len(gals['ra']):,} stratified UNIONS S1-S4 galaxies ({time.time()-t0:.1f}s)",
        flush=True,
    )

    abs_b_star = np.abs(equatorial_to_galactic_b(stars["ra"], stars["dec"]))
    abs_b_gal = np.abs(equatorial_to_galactic_b(gals["ra"], gals["dec"]))
    is_acc = stars["accepted"] == 1

    # 1. Full-footprint MegaCam PSF star color summary
    star_summary = {
        "all_psf_stars": _summarize_colors(stars["gr"], stars["ri"]),
        "accepted_psfex_stars": _summarize_colors(stars["gr"][is_acc], stars["ri"][is_acc]),
        "reserve_psf_stars": _summarize_colors(stars["gr"][~is_acc], stars["ri"][~is_acc]),
        "abs_b_quantiles": [float(q) for q in np.quantile(abs_b_star[is_acc], [0.05, 0.25, 0.50, 0.75, 0.95])],
    }

    # 2. Galactic-latitude |b| spatial drift (fine bins & 3 canonical zones)
    b_fine_stars = []
    for lo, hi in zip(B_FINE_EDGES[:-1], B_FINE_EDGES[1:]):
        m = is_acc & (abs_b_star >= lo) & (abs_b_star < hi)
        row = _summarize_colors(stars["gr"][m], stars["ri"][m])
        row["b_lo"] = lo
        row["b_hi"] = hi
        row["b_med"] = float(np.median(abs_b_star[m])) if np.any(m) else float("nan")
        b_fine_stars.append(row)

    b_zones_stars: dict[str, Any] = {}
    b_zones_gals: dict[str, Any] = {}
    for zname, (lo, hi) in B_ZONE_DEFS.items():
        ms = is_acc & (abs_b_star >= lo) & (abs_b_star < hi)
        b_zones_stars[zname] = _summarize_colors(stars["gr"][ms], stars["ri"][ms])
        b_zones_stars[zname]["b_med"] = float(np.median(abs_b_star[ms])) if np.any(ms) else float("nan")
        b_zones_gals[zname] = {}
        for tb in [1, 2, 3, 4]:
            mg = (gals["tomo"] == tb) & (abs_b_gal >= lo) & (abs_b_gal < hi)
            b_zones_gals[zname][f"S{tb}"] = _summarize_colors(gals["gr"][mg], gals["ri"][mg], gals["w"][mg])

    # Full-footprint S1-S4 galaxy colors
    full_gals: dict[str, Any] = {}
    for tb in [1, 2, 3, 4]:
        mg = gals["tomo"] == tb
        full_gals[f"S{tb}"] = _summarize_colors(gals["gr"][mg], gals["ri"][mg], gals["w"][mg])

    # 3. Direct empirical validation: MegaCam real-star chromatic size residual dT/T vs (g - r)
    # Clip extreme outliers |dT/T| < 0.15 and bright clean stars
    ok_dt = is_acc & np.isfinite(stars["dt_rel"]) & (np.abs(stars["dt_rel"]) < 0.15) & (stars["gr"] > 0.0) & (stars["gr"] < 1.8)
    gr_dt = stars["gr"][ok_dt].astype(np.float64)
    dt_v = stars["dt_rel"][ok_dt].astype(np.float64)
    gr_edges = np.linspace(0.2, 1.6, 15)
    dt_bins = []
    for lo, hi in zip(gr_edges[:-1], gr_edges[1:]):
        m = (gr_dt >= lo) & (gr_dt < hi)
        if np.sum(m) < 50:
            continue
        vals = dt_v[m]
        dt_bins.append(
            {
                "gr_mid": float(0.5 * (lo + hi)),
                "n": int(np.sum(m)),
                "dt_rel_mean": float(np.mean(vals)),
                "dt_rel_med": float(np.median(vals)),
                "dt_rel_se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
            }
        )
    # Linear OLS slope of real-star dT/T vs (g - r)
    x_bar = float(np.mean(gr_dt))
    y_bar = float(np.mean(dt_v))
    slope_emp = float(np.sum((gr_dt - x_bar) * (dt_v - y_bar)) / np.sum((gr_dt - x_bar) ** 2))
    resid_emp = dt_v - (y_bar + slope_emp * (gr_dt - x_bar))
    slope_emp_se = float(np.sqrt(np.sum(((gr_dt - x_bar) * resid_emp) ** 2)) / np.sum((gr_dt - x_bar) ** 2))

    # Compare against theoretical Kolmogorov lambda^-0.2 + Maunakea DCR Pickles stellar slope
    sed_lib = load_megacam_sed_library()
    gr_th = np.linspace(0.25, 1.55, 27)
    t_rel_th = np.array(
        [
            sed_lib.chromatic_psf_moments(
                sed_lib.star_photon_weights_from_gr(float(c)), kolmogorov_alpha=-0.2, zenith_deg=35.0
            )["total_t_rel"]
            for c in gr_th
        ]
    )
    gr_ref_med = float(star_summary["accepted_psfex_stars"]["gr_med"])
    t_ref_med = float(
        sed_lib.chromatic_psf_moments(
            sed_lib.star_photon_weights_from_gr(gr_ref_med), kolmogorov_alpha=-0.2, zenith_deg=35.0
        )["total_t_rel"]
    )
    th_fit = fit_chromatic_psf_size_correction(gr_th, t_rel_th, gr_ref=gr_ref_med, t_rel_ref=t_ref_med)

    empirical_chromatic_dt = {
        "n_stars": int(np.sum(ok_dt)),
        "empirical_slope_dt_per_mag": slope_emp,
        "empirical_slope_se": slope_emp_se,
        "theory_kolmogorov_dcr_slope_per_mag": th_fit.c1,
        "bins": dt_bins,
    }
    print(
        f"[Burst 11] Empirical real-star d(dT/T)/d(g-r) = {slope_emp:+.5f} +/- {slope_emp_se:.5f} /mag "
        f"(theory Kolmogorov+DCR = {th_fit.c1:+.5f} /mag)",
        flush=True,
    )

    # 4. Euclid DR1 183.9 deg^2 (north_h225, ZERO Q1!) point-source purity cross-check + S1-S4 photo-z
    print("[Burst 11] Cross-checking MegaCam PSF stars against Euclid DR1 north_h225 (184 deg^2, ZERO Q1)...", flush=True)
    dr1 = load_dr1_north_h225_minimal(max_files=12)
    ra_e = dr1["m_right_ascension"]
    dec_e = dr1["m_declination"]
    good_dr1 = (dr1["m_spurious_flag"] == 0) & np.isfinite(ra_e) & np.isfinite(dec_e)
    nside_cov = 256
    e_hpix = hp.ang2pix(nside_cov, ra_e, dec_e, lonlat=True)
    cov_mask = np.bincount(e_hpix, minlength=hp.nside2npix(nside_cov)) >= 50
    area_dr1_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))

    st_hpix = hp.ang2pix(nside_cov, stars["ra"].astype(np.float64), stars["dec"].astype(np.float64), lonlat=True)
    in_dr1_st = is_acc & cov_mask[st_hpix]
    idx_st_dr1 = np.flatnonzero(in_dr1_st)

    valid_e = np.flatnonzero(good_dr1)
    tree_e = cKDTree(radec_to_unit_xyz(ra_e[valid_e], dec_e[valid_e]))
    _, ei_st = tree_e.query(
        radec_to_unit_xyz(stars["ra"][idx_st_dr1].astype(np.float64), stars["dec"][idx_st_dr1].astype(np.float64)),
        k=1,
        distance_upper_bound=chord_from_arcsec(0.5),
        workers=n_workers,
    )
    m_st_e = ei_st < len(valid_e)
    e_match_idx = valid_e[ei_st[m_st_e]]
    plp_st = dr1["m_point_like_prob"][e_match_idx]
    ext_st = dr1["m_extended_flag"][e_match_idx]
    gr_st_e = stars["gr"][idx_st_dr1][m_st_e]
    ri_st_e = stars["ri"][idx_st_dr1][m_st_e]

    clean_plp90 = plp_st > 0.90
    clean_plp50 = plp_st > 0.50
    gal_contam = plp_st < 0.20

    dr1_purity = {
        "dr1_area_deg2": area_dr1_deg2,
        "n_megacam_psf_stars_in_dr1": int(len(idx_st_dr1)),
        "n_matched_to_dr1": int(np.sum(m_st_e)),
        "match_rate": float(np.mean(m_st_e)),
        "purity_plp_gt_0p90": float(np.mean(clean_plp90)),
        "purity_plp_gt_0p50": float(np.mean(clean_plp50)),
        "extended_flag_eq_0_rate": float(np.mean(ext_st == 0)),
        "galaxy_contamination_plp_lt_0p20": float(np.mean(gal_contam)),
        "all_in_dr1_colors": _summarize_colors(stars["gr"][idx_st_dr1], stars["ri"][idx_st_dr1]),
        "dr1_clean_plp90_colors": _summarize_colors(gr_st_e[clean_plp90], ri_st_e[clean_plp90]),
        "dr1_contam_plp_lt20_colors": _summarize_colors(gr_st_e[gal_contam], ri_st_e[gal_contam]),
    }
    print(
        f"[Burst 11] DR1 purity check: {len(idx_st_dr1):,} MegaCam PSF stars in {area_dr1_deg2:.1f} deg^2, "
        f"match={100*dr1_purity['match_rate']:.1f}%, plp>0.90 purity={100*dr1_purity['purity_plp_gt_0p90']:.2f}%, "
        f"gal contam={100*dr1_purity['galaxy_contamination_plp_lt_0p20']:.2f}%, "
        f"clean med(g-r)={dr1_purity['dr1_clean_plp90_colors']['gr_med']:.3f}",
        flush=True,
    )

    # Also match stratified UNIONS S1-S4 galaxies in DR1 footprint to get realistic per-bin photo-z distributions
    g_hpix = hp.ang2pix(nside_cov, gals["ra"].astype(np.float64), gals["dec"].astype(np.float64), lonlat=True)
    in_dr1_g = cov_mask[g_hpix]
    idx_g_dr1 = np.flatnonzero(in_dr1_g)
    _, ei_g = tree_e.query(
        radec_to_unit_xyz(gals["ra"][idx_g_dr1].astype(np.float64), gals["dec"][idx_g_dr1].astype(np.float64)),
        k=1,
        distance_upper_bound=chord_from_arcsec(0.5),
        workers=n_workers,
    )
    m_g_e = ei_g < len(valid_e)
    z_g_dr1 = np.where(m_g_e, dr1["pz_phz_median"][valid_e[np.minimum(ei_g, len(valid_e) - 1)]], np.nan)
    dr1_gal_z_summary: dict[str, Any] = {}
    for tb in [1, 2, 3, 4]:
        m_tb = (gals["tomo"][idx_g_dr1] == tb) & np.isfinite(z_g_dr1) & (z_g_dr1 > 0.02) & (z_g_dr1 < 2.5)
        zt = z_g_dr1[m_tb]
        q = np.quantile(zt, [0.16, 0.50, 0.84]) if len(zt) > 20 else [np.nan, np.nan, np.nan]
        dr1_gal_z_summary[f"S{tb}"] = {
            "n": int(len(zt)),
            "z_med": float(q[1]),
            "z_p16_p84": [float(q[0]), float(q[2])],
        }

    # Save compact stratified samples for Stage 2 simulations
    rng = np.random.default_rng(20261215)
    npz_out: dict[str, np.ndarray] = {}
    # Full accepted PSF star sample (50k) + per-|b|-zone (20k each) + DR1-clean (20k)
    acc_idx = np.flatnonzero(is_acc)
    sel_all = rng.choice(acc_idx, size=min(50000, len(acc_idx)), replace=False)
    npz_out["stars_all_gr"] = stars["gr"][sel_all]
    npz_out["stars_all_ri"] = stars["ri"][sel_all]
    npz_out["stars_all_abs_b"] = abs_b_star[sel_all].astype(np.float32)

    for zname, (lo, hi) in B_ZONE_DEFS.items():
        zi = np.flatnonzero(is_acc & (abs_b_star >= lo) & (abs_b_star < hi))
        sz = rng.choice(zi, size=min(20000, len(zi)), replace=False)
        npz_out[f"stars_{zname}_gr"] = stars["gr"][sz]
        npz_out[f"stars_{zname}_ri"] = stars["ri"][sz]

    npz_out["stars_dr1_clean_gr"] = gr_st_e[clean_plp90].astype(np.float32)
    npz_out["stars_dr1_clean_ri"] = ri_st_e[clean_plp90].astype(np.float32)

    for tb in [1, 2, 3, 4]:
        m_tb = (gals["tomo"][idx_g_dr1] == tb) & np.isfinite(z_g_dr1) & (z_g_dr1 > 0.02) & (z_g_dr1 < 2.2)
        gi = np.flatnonzero(m_tb)
        sg = rng.choice(gi, size=min(20000, len(gi)), replace=False)
        npz_out[f"S{tb}_dr1_z"] = z_g_dr1[sg].astype(np.float32)
        npz_out[f"S{tb}_dr1_gr"] = gals["gr"][idx_g_dr1][sg].astype(np.float32)
        npz_out[f"S{tb}_dr1_ri"] = gals["ri"][idx_g_dr1][sg].astype(np.float32)

    np.savez_compressed(OUT_NPZ, **npz_out)

    result = {
        "blinding_statement": (
            "STRICTLY BLIND: star catalogs (v2.0.0/catalogs/stars), single-object photometry, "
            "Euclid DR1 north_h225 point-source purity & photo-z (ZERO Q1!), and ZERO galaxy shear (e1, e2)."
        ),
        "n_shards_processed": len(star_files),
        "runtime_sec": float(time.time() - t0),
        "star_summary": star_summary,
        "galactic_latitude_fine_stars": b_fine_stars,
        "galactic_latitude_zones_stars": b_zones_stars,
        "galactic_latitude_zones_gals": b_zones_gals,
        "full_footprint_gals": full_gals,
        "dr1_purity_crosscheck": dr1_purity,
        "dr1_gal_photoz_summary": dr1_gal_z_summary,
        "empirical_chromatic_dt": empirical_chromatic_dt,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"[Burst 11 Stage 1] Done in {time.time()-t0:.1f}s! "
        f"Full-footprint MegaCam PSFEx stars med(g-r)={star_summary['accepted_psfex_stars']['gr_med']:.3f} "
        f"(low |b|={b_zones_stars['low_b']['gr_med']:.3f}, mid |b|={b_zones_stars['mid_b']['gr_med']:.3f}, "
        f"high |b|={b_zones_stars['high_b']['gr_med']:.3f}) -> wrote {OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
