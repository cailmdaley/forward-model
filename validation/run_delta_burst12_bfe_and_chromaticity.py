#!/usr/bin/env python3
"""Curiosity Delta Burst 12 (Stage 1): Brighter-Fatter Effect (BFE) vs True Chromatic PSF
Decomposition across all ~7.75M real UNIONS v2.0.0 MegaCam PSFEx stars (+ Euclid DR1 183.9 deg^2
north_h225 clean-star cross-check, ZERO Q1!).

Measures:
  1. Joint multivariate & non-parametric magnitude-controlled decomposition of
     (HSM_T_STAR - HSM_T_PSF) / HSM_T_PSF and (HSM_G1/G2_STAR - HSM_G1/G2_PSF)
     vs (g-r, r-i), exposure MAG / flux (BFE), seeing (HSM_T_PSF), focal-plane radius R_fp,
     and Galactic latitude |b|.
  2. Effective chromatic power-law alpha_eff (T ~ lambda^{2 alpha_eff} + Maunakea DCR)
     and M-dwarf non-linear term on the BFE-deconfounded stellar curve.
  3. Euclid DR1 north_h225 (183.9 deg^2, m_point_like_prob > 0.90, ZERO Q1) cross-check
     confirming immunity to unresolved binaries and compact galaxy contamination.
  4. Real UNIONS PSF-star HEALPix (NSIDE=64) spatial color & residual map for Stage 3
     2D footprint Delta C_ell / C_ell and Delta xi_+ / xi_+ propagation.

STRICT HARD BLINDING WALL:
- Star catalogs (v2.0.0/catalogs/stars), single-object star photometry (comprehensive),
  and Euclid DR1 MER point-source purity flags ONLY.
- NEVER opens galaxy shear catalogs, NEVER loads galaxy (e1, e2), NEVER computes
  real galaxy-galaxy E-mode shear auto-spectra or cosmology.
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
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from narcissus.euclid_blends import chord_from_arcsec, radec_to_unit_xyz
from narcissus.megacam_chromatic_psf import (
    equatorial_to_galactic_b,
    load_megacam_sed_library,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_bfe_and_chromaticity.json")
OUT_MAP_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_star_healpix_nside64.npz")

NSIDE_MAP = 64
B_ZONE_DEFS = {
    "low_b": (0.0, 45.0),
    "mid_b": (45.0, 65.0),
    "high_b": (65.0, 90.5),
}


def _megacam_fp_radius_deg(ccd_nb: np.ndarray, x_pix: np.ndarray, y_pix: np.ndarray) -> np.ndarray:
    """Compute approximate CFHT MegaCam focal-plane radius (degrees) from (CCD_NB, X, Y).

    MegaCam has 36 central CCDs (0..35) arranged in 4 rows x 9 cols, plus 4 ear CCDs (36..39)
    flanking rows 1 and 2. Each CCD is 2048 x 4612 pixels at 0.187 arcsec/pixel.
    """
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    x = np.asarray(x_pix, dtype=np.float64)
    y = np.asarray(y_pix, dtype=np.float64)

    nx, ny = 2048.0, 4612.0
    pix_deg = 0.187 / 3600.0

    col = np.where(ccd < 36, ccd % 9, np.where((ccd == 36) | (ccd == 38), -1, 9)).astype(np.float64)
    row = np.where(ccd < 36, ccd // 9, np.where((ccd == 36) | (ccd == 37), 1, 2)).astype(np.float64)

    # Center of 4x9 focal plane is at (col=4.0, x=nx/2) and (row=1.5, y=ny/2)
    dx_deg = ((col - 4.0) * nx + (x - 0.5 * nx)) * pix_deg
    dy_deg = ((row - 1.5) * ny + (y - 0.5 * ny)) * pix_deg
    return np.hypot(dx_deg, dy_deg)


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray | None = None) -> np.ndarray:
    m = mag.astype(np.float64)
    f = flag.astype(np.int32)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & (f == 0)
    if ext is not None:
        e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
        return np.where(ok, m - e, np.nan)
    return np.where(ok, m, np.nan)


def _process_shard(args: tuple[int, str]) -> dict[str, Any] | None:
    """Process one Norder=5 star shard against comprehensive photometry (ZERO galaxy shear!)."""
    shard_idx, star_path = args
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    if not os.path.exists(comp_path):
        return None

    st_cols = [
        "RA",
        "DEC",
        "X",
        "Y",
        "CCD_NB",
        "HSM_T_STAR",
        "HSM_T_PSF",
        "HSM_G1_STAR",
        "HSM_G2_STAR",
        "HSM_G1_PSF",
        "HSM_G2_PSF",
        "HSM_FLAG_STAR",
        "HSM_FLAG_PSF",
        "MAG",
        "SNR",
        "ACCEPTED",
    ]
    st = pq.read_table(star_path, columns=st_cols)
    if st.num_rows == 0:
        return None

    ra_s = st["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_s = st["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
    x_s = st["X"].to_numpy(zero_copy_only=False).astype(np.float64)
    y_s = st["Y"].to_numpy(zero_copy_only=False).astype(np.float64)
    ccd_s = st["CCD_NB"].to_numpy(zero_copy_only=False).astype(np.int32)
    t_star = st["HSM_T_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    t_psf = st["HSM_T_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    g1_st = st["HSM_G1_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    g2_st = st["HSM_G2_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    g1_ps = st["HSM_G1_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    g2_ps = st["HSM_G2_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    f_st = st["HSM_FLAG_STAR"].to_numpy(zero_copy_only=False)
    f_ps = st["HSM_FLAG_PSF"].to_numpy(zero_copy_only=False)
    mag_s = st["MAG"].to_numpy(zero_copy_only=False).astype(np.float64)
    snr_s = st["SNR"].to_numpy(zero_copy_only=False).astype(np.float64)
    acc_s = st["ACCEPTED"].to_numpy(zero_copy_only=False).astype(np.int8)

    ok_st = (
        np.isfinite(ra_s)
        & np.isfinite(dec_s)
        & (f_st == 0)
        & (f_ps == 0)
        & np.isfinite(t_star)
        & np.isfinite(t_psf)
        & (t_psf > 0.05)
        & np.isfinite(g1_st)
        & np.isfinite(g2_st)
        & np.isfinite(g1_ps)
        & np.isfinite(g2_ps)
        & np.isfinite(mag_s)
        & (mag_s > 14.0)
        & (mag_s < 25.0)
    )
    if not np.any(ok_st):
        return None

    ra_s, dec_s = ra_s[ok_st], dec_s[ok_st]
    dt_rel = (t_star[ok_st] - t_psf[ok_st]) / t_psf[ok_st]
    dg1 = g1_st[ok_st] - g1_ps[ok_st]
    dg2 = g2_st[ok_st] - g2_ps[ok_st]
    t_psf = t_psf[ok_st]
    mag_s = mag_s[ok_st]
    snr_s = snr_s[ok_st]
    acc_s = acc_s[ok_st]
    r_fp = _megacam_fp_radius_deg(ccd_s[ok_st], x_s[ok_st], y_s[ok_st])

    comp_cols = [
        "XWIN_WORLD",
        "YWIN_WORLD",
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
    r10_raw = _clean_mag(
        comp["MAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False),
        comp["FLAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False),
        None,
    )
    i10 = _clean_mag(
        comp["MAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False),
        comp["FLAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False),
        comp["EXTINCTION_i"].to_numpy(zero_copy_only=False),
    )
    gr_c = g10 - r10
    ri_c = r10 - i10

    tree = cKDTree(radec_to_unit_xyz(ra_c, dec_c))
    _, ci = tree.query(radec_to_unit_xyz(ra_s, dec_s), k=1, distance_upper_bound=chord_from_arcsec(0.5))
    matched = ci < len(ra_c)
    if not np.any(matched):
        return None

    ci_m = ci[matched]
    gr_m = gr_c[ci_m]
    ri_m = ri_c[ci_m]
    ok_col = np.isfinite(gr_m) & (gr_m > -1.0) & (gr_m < 3.5) & np.isfinite(ri_m) & (ri_m > -1.0) & (ri_m < 3.5)
    if not np.any(ok_col):
        return None

    ci_ok = ci_m[ok_col]
    dt_ok = dt_rel[matched][ok_col]
    dg1_ok = dg1[matched][ok_col]
    dg2_ok = dg2[matched][ok_col]
    tpsf_ok = t_psf[matched][ok_col]
    mag_ok = mag_s[matched][ok_col]
    snr_ok = snr_s[matched][ok_col]
    acc_ok = acc_s[matched][ok_col]
    rfp_ok = r_fp[matched][ok_col]
    ra_ok = ra_s[matched][ok_col]
    dec_ok = dec_s[matched][ok_col]

    # Exposure-level subsample (every 10th shard -> ~10% of all star exposures, preserves per-exposure R_fp & T_PSF!)
    exp_sub: dict[str, np.ndarray] = {}
    if shard_idx % 10 == 0:
        exp_sub = {
            "gr": gr_c[ci_ok].astype(np.float32),
            "ri": ri_c[ci_ok].astype(np.float32),
            "mag_st": mag_ok.astype(np.float32),
            "t_psf": tpsf_ok.astype(np.float32),
            "r_fp": rfp_ok.astype(np.float32),
            "dt_rel": dt_ok.astype(np.float32),
            "dg1": dg1_ok.astype(np.float32),
            "dg2": dg2_ok.astype(np.float32),
            "accepted": acc_ok.astype(np.int8),
        }

    # Deduplicate by comprehensive object index (averaging multi-exposure residuals)
    order = np.argsort(ci_ok)
    ci_s = ci_ok[order]
    uniq, starts, counts = np.unique(ci_s, return_index=True, return_counts=True)
    dt_mean = np.add.reduceat(dt_ok[order], starts) / counts
    dg1_mean = np.add.reduceat(dg1_ok[order], starts) / counts
    dg2_mean = np.add.reduceat(dg2_ok[order], starts) / counts
    tpsf_mean = np.add.reduceat(tpsf_ok[order], starts) / counts
    mag_mean = np.add.reduceat(mag_ok[order], starts) / counts
    snr_mean = np.add.reduceat(snr_ok[order], starts) / counts
    rfp_mean = np.add.reduceat(rfp_ok[order], starts) / counts
    acc_any = np.maximum.reduceat(acc_ok[order], starts)

    out_stars = {
        "ra": ra_ok[order][starts].astype(np.float32),
        "dec": dec_ok[order][starts].astype(np.float32),
        "gr": gr_c[uniq].astype(np.float32),
        "ri": ri_c[uniq].astype(np.float32),
        "r_mag": r10[uniq].astype(np.float32),
        "r_mag_raw": r10_raw[uniq].astype(np.float32),
        "mag_st": mag_mean.astype(np.float32),
        "snr_st": snr_mean.astype(np.float32),
        "t_psf": tpsf_mean.astype(np.float32),
        "r_fp": rfp_mean.astype(np.float32),
        "dt_rel": dt_mean.astype(np.float32),
        "dg1": dg1_mean.astype(np.float32),
        "dg2": dg2_mean.astype(np.float32),
        "accepted": acc_any.astype(np.int8),
        "n_exp": counts.astype(np.int16),
    }
    return {"stars": out_stars, "exp_sub": exp_sub}


def _ols_hc1(X: np.ndarray, y: np.ndarray, names: list[str]) -> dict[str, Any]:
    """Fast OLS with heteroskedasticity-robust HC1 standard errors."""
    n, p = X.shape
    xtx = X.T @ X
    xty = X.T @ y
    beta = np.linalg.solve(xtx, xty)
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(xtx)
    # Meat = X^T diag(r^2) X
    Xr = X * resid[:, None]
    meat = Xr.T @ Xr
    scale = n / max(n - p, 1)
    cov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum(resid**2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return {
        "n": int(n),
        "r2": float(r2),
        "rms_resid": float(np.sqrt(ss_res / max(n, 1))),
        "params": {
            nm: {"coef": float(b), "se": float(s), "t_stat": float(b / max(s, 1e-30))}
            for nm, b, s in zip(names, beta, se)
        },
    }


def _univariate_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (slope, HC1_se, intercept_at_xmean)."""
    xb = float(np.mean(x))
    yb = float(np.mean(y))
    dx = x - xb
    sxx = float(np.sum(dx * dx))
    if sxx <= 1e-18:
        return float("nan"), float("nan"), yb
    b = float(np.sum(dx * (y - yb)) / sxx)
    r = (y - yb) - b * dx
    se = float(np.sqrt(np.sum((dx * r) ** 2)) / sxx)
    return b, se, yb


def _fwl_mag_controlled_slope(
    x: np.ndarray, y: np.ndarray, mag: np.ndarray, mag_lo: float = 18.0, mag_hi: float = 22.0, n_bins: int = 40
) -> tuple[float, float]:
    """Exact Frisch-Waugh-Lovell (FWL) within-magnitude-bin slope of y on x controlling for arbitrary f(MAG)."""
    edges = np.linspace(mag_lo, mag_hi, n_bins + 1)
    idx = np.clip(np.digitize(mag, edges) - 1, 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
    y_means = np.where(counts > 0, np.bincount(idx, weights=y, minlength=n_bins) / np.maximum(counts, 1.0), 0.0)
    x_means = np.where(counts > 0, np.bincount(idx, weights=x, minlength=n_bins) / np.maximum(counts, 1.0), 0.0)
    b, se, _ = _univariate_slope(x - x_means[idx], y - y_means[idx])
    return b, se


def _twoway_nonparametric_decompose(
    y: np.ndarray,
    gr: np.ndarray,
    mag: np.ndarray,
    *,
    gr_edges: np.ndarray,
    mag_edges: np.ndarray,
    n_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-way non-parametric fixed-effects decomposition y ~ f_chrom(g-r) + f_BFE(MAG)
    via Gauss-Seidel alternating projections (zero FWL attenuation bias!).

    Returns (y_minus_bfe, mu_col, mu_mag, bfe_per_star) where mu_mag is anchored to 0 at faintest bin.
    """
    n_c = len(gr_edges) - 1
    n_m = len(mag_edges) - 1
    ci = np.clip(np.digitize(gr, gr_edges) - 1, 0, n_c - 1)
    mi = np.clip(np.digitize(mag, mag_edges) - 1, 0, n_m - 1)
    c_cnt = np.bincount(ci, minlength=n_c).astype(np.float64)
    m_cnt = np.bincount(mi, minlength=n_m).astype(np.float64)

    mu_c = np.zeros(n_c, dtype=np.float64)
    mu_m = np.zeros(n_m, dtype=np.float64)
    for _ in range(n_iter):
        # Update magnitude (BFE) fixed effect controlling for color
        r_m = y - mu_c[ci]
        mu_m = np.where(m_cnt > 0, np.bincount(mi, weights=r_m, minlength=n_m) / np.maximum(m_cnt, 1.0), 0.0)
        # Anchor BFE = 0 at faintest populated magnitude bin (MAG ~ 21.8-22.0)
        mu_m = mu_m - mu_m[-1]
        # Update color (chromatic) fixed effect controlling for BFE
        r_c = y - mu_m[mi]
        mu_c = np.where(c_cnt > 0, np.bincount(ci, weights=r_c, minlength=n_c) / np.maximum(c_cnt, 1.0), 0.0)

    bfe_star = mu_m[mi]
    return y - bfe_star, mu_c, mu_m, bfe_star


def load_dr1_north_h225_minimal(max_files: int = 12) -> dict[str, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1!) point-source flags."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))[:max_files]
    cols = ["m_right_ascension", "m_declination", "m_point_like_prob", "m_spurious_flag"]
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
    print(f"[Burst 12 Stage 1] Processing {len(star_files)} UNIONS v2.0.0 star shards on {n_workers} workers...", flush=True)

    st_keys = (
        "ra", "dec", "gr", "ri", "r_mag", "r_mag_raw", "mag_st", "snr_st",
        "t_psf", "r_fp", "dt_rel", "dg1", "dg2", "accepted", "n_exp",
    )
    exp_keys = ("gr", "ri", "mag_st", "t_psf", "r_fp", "dt_rel", "dg1", "dg2", "accepted")
    st_chunks: dict[str, list[np.ndarray]] = {k: [] for k in st_keys}
    exp_chunks: dict[str, list[np.ndarray]] = {k: [] for k in exp_keys}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_process_shard, enumerate(star_files), chunksize=16):
            if res is None:
                continue
            for k in st_keys:
                st_chunks[k].append(res["stars"][k])
            if res["exp_sub"]:
                for k in exp_keys:
                    exp_chunks[k].append(res["exp_sub"][k])

    stars = {k: np.concatenate(v) for k, v in st_chunks.items()}
    exps = {k: np.concatenate(v) for k, v in exp_chunks.items()}
    print(
        f"[Burst 12 Stage 1] Loaded {len(stars['ra']):,} unique MegaCam PSF stars and "
        f"{len(exps['gr']):,} exposure-level star measurements ({time.time()-t0:.1f}s)",
        flush=True,
    )

    abs_b = np.abs(equatorial_to_galactic_b(stars["ra"], stars["dec"]))

    # Clean analysis mask matching Burst 11's dT/T domain
    ok = (
        (stars["accepted"] == 1)
        & np.isfinite(stars["dt_rel"])
        & (np.abs(stars["dt_rel"]) < 0.15)
        & np.isfinite(stars["dg1"])
        & (np.abs(stars["dg1"]) < 0.10)
        & np.isfinite(stars["dg2"])
        & (np.abs(stars["dg2"]) < 0.10)
        & (stars["gr"] > 0.0)
        & (stars["gr"] < 1.8)
        & (stars["ri"] > -0.4)
        & (stars["ri"] < 2.2)
        & (stars["mag_st"] >= 18.0)
        & (stars["mag_st"] <= 22.0)
    )
    n_clean = int(np.sum(ok))
    gr = stars["gr"][ok].astype(np.float64)
    ri = stars["ri"][ok].astype(np.float64)
    mag = stars["mag_st"][ok].astype(np.float64)
    rmag_raw = stars["r_mag_raw"][ok].astype(np.float64)
    rmag = stars["r_mag"][ok].astype(np.float64)
    tpsf = stars["t_psf"][ok].astype(np.float64)
    rfp = stars["r_fp"][ok].astype(np.float64)
    ab = abs_b[ok].astype(np.float64)
    dt = stars["dt_rel"][ok].astype(np.float64)
    dg1 = stars["dg1"][ok].astype(np.float64)
    dg2 = stars["dg2"][ok].astype(np.float64)
    flux_norm = 10.0 ** (-0.4 * (mag - 19.0))  # = 1 at MAG=19, 0.398 at MAG=20, 0.063 at MAG=22

    # 1. Color-magnitude correlation & raw vs BFE-deconfounded multivariate OLS
    dmag_dgr, dmag_dgr_se, _ = _univariate_slope(gr, mag)
    dflux_dgr, dflux_dgr_se, _ = _univariate_slope(gr, flux_norm)
    raw_dt_slope, raw_dt_se, _ = _univariate_slope(gr, dt)
    raw_dg1_slope, raw_dg1_se, _ = _univariate_slope(gr, dg1)
    raw_dg2_slope, raw_dg2_se, _ = _univariate_slope(gr, dg2)

    ones = np.ones(n_clean, dtype=np.float64)
    ln_t = np.log(np.maximum(tpsf, 0.05) / 0.18)

    ols_dt_linmag = _ols_hc1(np.column_stack([ones, gr, mag - 20.0]), dt, ["const", "gr", "mag_m20"])
    ols_dt_flux = _ols_hc1(np.column_stack([ones, gr, flux_norm]), dt, ["const", "gr", "flux_19"])
    ols_dt_mag_flux = _ols_hc1(
        np.column_stack([ones, gr, mag - 20.0, flux_norm]), dt, ["const", "gr", "mag_m20", "flux_19"]
    )
    ols_dt_full = _ols_hc1(
        np.column_stack([ones, gr, ri, mag - 20.0, flux_norm, ln_t, rfp, ab / 50.0]),
        dt,
        ["const", "gr", "ri", "mag_m20", "flux_19", "ln_tpsf", "r_fp_deg", "abs_b_div50"],
    )
    # Cross-check with r_mag_raw (comprehensive unextincted) and r_mag (ext-corrected)
    ok_rm = np.isfinite(rmag_raw) & (rmag_raw >= 18.0) & (rmag_raw <= 22.0)
    ols_dt_rmag_raw = _ols_hc1(
        np.column_stack([np.ones(np.sum(ok_rm)), gr[ok_rm], rmag_raw[ok_rm] - 20.0, 10.0 ** (-0.4 * (rmag_raw[ok_rm] - 19.0))]),
        dt[ok_rm],
        ["const", "gr", "rmag_raw_m20", "flux_rmag_raw_19"],
    )

    # Exact Frisch-Waugh-Lovell (FWL) 0.10-mag-bin fixed-effects chromatic slopes AND
    # exact 2-way non-parametric fixed-effects decomposition y ~ f_chrom(g-r) + f_BFE(MAG)!
    mag_edges40 = np.linspace(18.0, 22.0, 41)
    mag_mids40 = 0.5 * (mag_edges40[:-1] + mag_edges40[1:])
    gr_edges36 = np.linspace(0.0, 1.8, 37)

    dt_mag_ctrl, _, dt_mag_means40, _ = _twoway_nonparametric_decompose(
        dt, gr, mag, gr_edges=gr_edges36, mag_edges=mag_edges40
    )
    dg1_mag_ctrl, _, dg1_mag_means40, _ = _twoway_nonparametric_decompose(
        dg1, gr, mag, gr_edges=gr_edges36, mag_edges=mag_edges40
    )
    dg2_mag_ctrl, _, dg2_mag_means40, _ = _twoway_nonparametric_decompose(
        dg2, gr, mag, gr_edges=gr_edges36, mag_edges=mag_edges40
    )

    ctrl_dt_slope, ctrl_dt_se = _fwl_mag_controlled_slope(gr, dt, mag, 18.0, 22.0, 40)
    ctrl_dg1_slope, ctrl_dg1_se = _fwl_mag_controlled_slope(gr, dg1, mag, 18.0, 22.0, 40)
    ctrl_dg2_slope, ctrl_dg2_se = _fwl_mag_controlled_slope(gr, dg2, mag, 18.0, 22.0, 40)

    # Blue (0.25-1.05) vs M-dwarf (1.15-1.60) FWL mag-controlled slopes
    m_blue = (gr >= 0.25) & (gr <= 1.05)
    m_mdw = (gr >= 1.15) & (gr <= 1.60)
    blue_raw, blue_raw_se, _ = _univariate_slope(gr[m_blue], dt[m_blue])
    blue_ctrl, blue_ctrl_se = _fwl_mag_controlled_slope(gr[m_blue], dt[m_blue], mag[m_blue], 18.0, 22.0, 40)
    mdw_raw, mdw_raw_se, _ = _univariate_slope(gr[m_mdw], dt[m_mdw])
    mdw_ctrl, mdw_ctrl_se = _fwl_mag_controlled_slope(gr[m_mdw], dt[m_mdw], mag[m_mdw], 18.0, 22.0, 40)

    # Ellipticity joint OLS
    ols_dg1_full = _ols_hc1(
        np.column_stack([ones, gr, mag - 20.0, flux_norm, ln_t, rfp, ab / 50.0]),
        dg1,
        ["const", "gr", "mag_m20", "flux_19", "ln_tpsf", "r_fp_deg", "abs_b_div50"],
    )
    ols_dg2_full = _ols_hc1(
        np.column_stack([ones, gr, mag - 20.0, flux_norm, ln_t, rfp, ab / 50.0]),
        dg2,
        ["const", "gr", "mag_m20", "flux_19", "ln_tpsf", "r_fp_deg", "abs_b_div50"],
    )

    print(
        f"[Burst 12] n_clean={n_clean:,} | d(MAG)/d(g-r)={dmag_dgr:+.4f} mag/mag\n"
        f"  Raw  d(dT/T)/d(g-r) = {1e3*raw_dt_slope:+.3f} +/- {1e3*raw_dt_se:.3f} x1e-3/mag\n"
        f"  NP Mag-Ctrl d(dT/T)/d(g-r) = {1e3*ctrl_dt_slope:+.3f} +/- {1e3*ctrl_dt_se:.3f} x1e-3/mag "
        f"(BFE confound = {1e3*(raw_dt_slope - ctrl_dt_slope):+.3f} x1e-3/mag = {100.0*(raw_dt_slope - ctrl_dt_slope)/raw_dt_slope:.1f}%)\n"
        f"  OLS(gr+mag+flux) gr={1e3*ols_dt_mag_flux['params']['gr']['coef']:+.3f}, "
        f"mag={1e3*ols_dt_mag_flux['params']['mag_m20']['coef']:+.3f}, "
        f"flux_19={1e3*ols_dt_mag_flux['params']['flux_19']['coef']:+.3f} x1e-3\n"
        f"  Blue (0.25-1.05): raw={1e3*blue_raw:+.3f} -> ctrl={1e3*blue_ctrl:+.3f} | "
        f"M-dwarf (1.15-1.60): raw={1e3*mdw_raw:+.3f} -> ctrl={1e3*mdw_ctrl:+.3f} x1e-3/mag\n"
        f"  Ellipticity mag-ctrl: d(dg1)/d(g-r)={1e3*ctrl_dg1_slope:+.4f}+/-{1e3*ctrl_dg1_se:.4f}, "
        f"d(dg2)/d(g-r)={1e3*ctrl_dg2_slope:+.4f}+/-{1e3*ctrl_dg2_se:.4f} x1e-3/mag",
        flush=True,
    )

    # 2. Fine magnitude-stratified (0.25 mag bins from 18.0 to 22.0) chromatic slopes
    mag_edges = np.linspace(18.0, 22.0, 17)
    mag_strat = []
    for lo, hi in zip(mag_edges[:-1], mag_edges[1:]):
        m = (mag >= lo) & (mag < hi)
        if np.sum(m) < 200:
            continue
        s_dt, se_dt, y_dt = _univariate_slope(gr[m], dt[m])
        s_g1, se_g1, _ = _univariate_slope(gr[m], dg1[m])
        s_g2, se_g2, _ = _univariate_slope(gr[m], dg2[m])
        mb = m & m_blue
        mm = m & m_mdw
        s_blue, se_blue, _ = _univariate_slope(gr[mb], dt[mb]) if np.sum(mb) > 100 else (float("nan"), float("nan"), float("nan"))
        s_mdw, se_mdw, _ = _univariate_slope(gr[mm], dt[mm]) if np.sum(mm) > 100 else (float("nan"), float("nan"), float("nan"))
        mag_strat.append(
            {
                "mag_lo": float(lo),
                "mag_hi": float(hi),
                "mag_mid": float(0.5 * (lo + hi)),
                "n": int(np.sum(m)),
                "gr_mean": float(np.mean(gr[m])),
                "dt_mean": float(y_dt),
                "dt_se": float(np.std(dt[m], ddof=1) / np.sqrt(np.sum(m))),
                "slope_dt_dgr": float(s_dt),
                "slope_dt_dgr_se": float(se_dt),
                "slope_dt_dgr_blue": float(s_blue),
                "slope_dt_dgr_blue_se": float(se_blue),
                "slope_dt_dgr_mdwarf": float(s_mdw),
                "slope_dt_dgr_mdwarf_se": float(se_mdw),
                "slope_dg1_dgr": float(s_g1),
                "slope_dg1_dgr_se": float(se_g1),
                "slope_dg2_dgr": float(s_g2),
                "slope_dg2_dgr_se": float(se_g2),
            }
        )

    # Faint BFE-free subsample (20.5 <= MAG <= 22.0)
    m_faint = (mag >= 20.5) & (mag <= 22.0)
    faint_raw, faint_raw_se, _ = _univariate_slope(gr[m_faint], dt[m_faint])
    faint_ctrl, faint_ctrl_se = _fwl_mag_controlled_slope(gr[m_faint], dt[m_faint], mag[m_faint], 20.5, 22.0, 15)

    # 3. Color-stratified BFE curves (narrow g-r slices)
    col_edges = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.15, 1.30, 1.45, 1.65])
    color_strat_bfe = []
    for lo, hi in zip(col_edges[:-1], col_edges[1:]):
        m = (gr >= lo) & (gr < hi)
        if np.sum(m) < 200:
            continue
        s_mag, se_mag, _ = _univariate_slope(mag[m], dt[m])
        s_flx, se_flx, _ = _univariate_slope(flux_norm[m], dt[m])
        s_g1m, se_g1m, _ = _univariate_slope(mag[m], dg1[m])
        s_g2m, se_g2m, _ = _univariate_slope(mag[m], dg2[m])
        color_strat_bfe.append(
            {
                "gr_lo": float(lo),
                "gr_hi": float(hi),
                "gr_mid": float(0.5 * (lo + hi)),
                "n": int(np.sum(m)),
                "mag_mean": float(np.mean(mag[m])),
                "slope_dt_dmag": float(s_mag),
                "slope_dt_dmag_se": float(se_mag),
                "slope_dt_dflux19": float(s_flx),
                "slope_dt_dflux19_se": float(se_flx),
                "slope_dg1_dmag": float(s_g1m),
                "slope_dg1_dmag_se": float(se_g1m),
                "slope_dg2_dmag": float(s_g2m),
                "slope_dg2_dmag_se": float(se_g2m),
            }
        )

    # 4. 14-bin dT/T(g-r) curve: raw vs NP mag-controlled vs faint (20.5-22.0) + alpha_eff fit
    gr_edges14 = np.linspace(0.2, 1.6, 15)
    gr_curve = []
    for lo, hi in zip(gr_edges14[:-1], gr_edges14[1:]):
        m = (gr >= lo) & (gr < hi)
        mf = m & m_faint
        if np.sum(m) < 100:
            continue
        gr_curve.append(
            {
                "gr_mid": float(0.5 * (lo + hi)),
                "n": int(np.sum(m)),
                "mag_mean": float(np.mean(mag[m])),
                "dt_raw_mean": float(np.mean(dt[m])),
                "dt_raw_se": float(np.std(dt[m], ddof=1) / np.sqrt(np.sum(m))),
                "dt_ctrl_mean": float(np.mean(dt_mag_ctrl[m])),
                "dt_ctrl_med": float(np.median(dt_mag_ctrl[m])),
                "dt_ctrl_se": float(np.std(dt_mag_ctrl[m], ddof=1) / np.sqrt(np.sum(m))),
                "dt_faint_mean": float(np.mean(dt[mf])) if np.sum(mf) > 50 else float("nan"),
                "dt_faint_se": float(np.std(dt[mf], ddof=1) / np.sqrt(np.sum(mf))) if np.sum(mf) > 50 else float("nan"),
                "dg1_ctrl_mean": float(np.mean(dg1_mag_ctrl[m])),
                "dg1_ctrl_se": float(np.std(dg1_mag_ctrl[m], ddof=1) / np.sqrt(np.sum(m))),
                "dg2_ctrl_mean": float(np.mean(dg2_mag_ctrl[m])),
                "dg2_ctrl_se": float(np.std(dg2_mag_ctrl[m], ddof=1) / np.sqrt(np.sum(m))),
            }
        )

    # Fit effective power-law alpha_eff (T ~ lambda^{2 alpha_eff} + Maunakea DCR z=35 deg) to Pickles curve
    sed_lib = load_megacam_sed_library(n_lam=25)
    gr_mids = np.array([row["gr_mid"] for row in gr_curve], dtype=np.float64)
    y_ctrl = np.array([row["dt_ctrl_mean"] for row in gr_curve], dtype=np.float64)
    se_ctrl = np.array([row["dt_ctrl_se"] for row in gr_curve], dtype=np.float64)
    w_star_bins = [sed_lib.star_photon_weights_from_gr(float(c)) for c in gr_mids]

    def _model_curve(alpha_eff: float) -> np.ndarray:
        t_rel = np.array(
            [
                sed_lib.chromatic_psf_moments(w, kolmogorov_alpha=alpha_eff, zenith_deg=35.0)["total_t_rel"]
                for w in w_star_bins
            ],
            dtype=np.float64,
        )
        return (t_rel - np.mean(t_rel)) / np.mean(t_rel)

    def _fit_alpha(mask_bins: np.ndarray, y_target: np.ndarray, se_target: np.ndarray) -> dict[str, float]:
        w_inv = 1.0 / np.maximum(se_target[mask_bins] ** 2, 1e-14)
        yt = y_target[mask_bins]

        def _chi2(a: float) -> float:
            ym = _model_curve(a)[mask_bins]
            # Free constant offset (since dT/T has arbitrary zero-point at mean star color)
            c0 = float(np.sum(w_inv * (yt - ym)) / np.sum(w_inv))
            return float(np.sum(w_inv * (yt - (ym + c0)) ** 2))

        opt = minimize_scalar(_chi2, bounds=(-1.2, 0.2), method="bounded")
        a_best = float(opt.x)
        ym_best = _model_curve(a_best)[mask_bins]
        c0_best = float(np.sum(w_inv * (yt - ym_best)) / np.sum(w_inv))
        resid = yt - (ym_best + c0_best)
        # Estimate effective slope of fitted model over the fitted range
        s_mod, _, _ = _univariate_slope(gr_mids[mask_bins], ym_best)
        return {
            "alpha_eff": a_best,
            "offset": c0_best,
            "rms_resid": float(np.sqrt(np.mean(resid**2))),
            "model_slope_per_mag": float(s_mod),
        }

    all_bmask = np.ones(len(gr_mids), dtype=bool)
    blue_bmask = (gr_mids >= 0.25) & (gr_mids <= 1.05)
    alpha_fit_all = _fit_alpha(all_bmask, y_ctrl, se_ctrl)
    alpha_fit_blue = _fit_alpha(blue_bmask, y_ctrl, se_ctrl)
    y_faint = np.array([row["dt_faint_mean"] for row in gr_curve], dtype=np.float64)
    se_faint = np.array([row["dt_faint_se"] for row in gr_curve], dtype=np.float64)
    alpha_fit_faint = _fit_alpha(all_bmask & np.isfinite(y_faint), y_faint, np.where(np.isfinite(se_faint), se_faint, 1e-3))

    # Compare Kolmogorov alpha=-0.20 model curve for plotting
    kolm_curve = _model_curve(-0.20)
    emp_curve = _model_curve(alpha_fit_all["alpha_eff"])
    for i, row in enumerate(gr_curve):
        row["dt_kolmogorov_model"] = float(kolm_curve[i])
        row["dt_alpha_eff_model"] = float(emp_curve[i] + alpha_fit_all["offset"])

    print(
        f"[Burst 12] Effective power-law fit: alpha_eff(all)={alpha_fit_all['alpha_eff']:.4f} "
        f"(slope={1e3*alpha_fit_all['model_slope_per_mag']:+.3f}e-3/mag, RMS={1e3*alpha_fit_all['rms_resid']:.3f}e-3) | "
        f"alpha_eff(blue)={alpha_fit_blue['alpha_eff']:.4f} | alpha_eff(faint)={alpha_fit_faint['alpha_eff']:.4f}",
        flush=True,
    )

    # 5. Physical diagnostics on exposure-level subsample (seeing T_PSF & focal-plane radius R_fp)
    ok_e = (
        (exps["accepted"] == 1)
        & np.isfinite(exps["dt_rel"])
        & (np.abs(exps["dt_rel"]) < 0.15)
        & (exps["gr"] > 0.0)
        & (exps["gr"] < 1.8)
        & (exps["mag_st"] >= 18.0)
        & (exps["mag_st"] <= 22.0)
        & (exps["t_psf"] > 0.05)
        & (exps["t_psf"] < 1.5)
    )
    e_gr = exps["gr"][ok_e].astype(np.float64)
    e_mag = exps["mag_st"][ok_e].astype(np.float64)
    e_tpsf = exps["t_psf"][ok_e].astype(np.float64)
    e_rfp = exps["r_fp"][ok_e].astype(np.float64)
    e_dt = exps["dt_rel"][ok_e].astype(np.float64)
    e_dg1 = exps["dg1"][ok_e].astype(np.float64)
    e_dg2 = exps["dg2"][ok_e].astype(np.float64)
    # Seeing quartiles
    t_qs = np.quantile(e_tpsf, [0.0, 0.25, 0.50, 0.75, 1.0])
    seeing_strat = []
    for qi in range(4):
        m = (e_tpsf >= t_qs[qi]) & (e_tpsf <= t_qs[qi + 1])
        s_raw, se_raw, _ = _univariate_slope(e_gr[m], e_dt[m])
        s_ctrl, se_ctrl_q = _fwl_mag_controlled_slope(e_gr[m], e_dt[m], e_mag[m], 18.0, 22.0, 40)
        # Exact FWL BFE slope in this seeing quartile (controlling for color)
        s_bfe, se_bfe = _fwl_mag_controlled_slope(e_mag[m], e_dt[m], e_gr[m], 0.0, 1.8, 18)
        seeing_strat.append(
            {
                "quartile": f"Q{qi+1}",
                "t_psf_lo": float(t_qs[qi]),
                "t_psf_hi": float(t_qs[qi + 1]),
                "t_psf_med": float(np.median(e_tpsf[m])),
                "fwhm_med_arcsec": float(2.35482 * np.sqrt(0.5 * np.median(e_tpsf[m]))),
                "n": int(np.sum(m)),
                "slope_dt_dgr_raw": float(s_raw),
                "slope_dt_dgr_ctrl": float(s_ctrl),
                "slope_dt_dgr_ctrl_se": float(se_ctrl_q),
                "slope_dt_dmag_colctrl": float(s_bfe),
                "slope_dt_dmag_colctrl_se": float(se_bfe),
            }
        )

    # Focal-plane radius strata (inner / mid / outer / corners+ears)
    rfp_edges = [0.0, 0.25, 0.40, 0.52, 0.85]
    rfp_labels = ["inner (<0.25 deg)", "mid (0.25-0.40 deg)", "outer (0.40-0.52 deg)", "edge/ears (>0.52 deg)"]
    rfp_strat = []
    for lbl, lo, hi in zip(rfp_labels, rfp_edges[:-1], rfp_edges[1:]):
        m = (e_rfp >= lo) & (e_rfp < hi)
        if np.sum(m) < 200:
            continue
        s_ctrl, se_ctrl_r = _fwl_mag_controlled_slope(e_gr[m], e_dt[m], e_mag[m], 18.0, 22.0, 40)
        s_g1, se_g1 = _fwl_mag_controlled_slope(e_gr[m], e_dg1[m], e_mag[m], 18.0, 22.0, 40)
        s_g2, se_g2 = _fwl_mag_controlled_slope(e_gr[m], e_dg2[m], e_mag[m], 18.0, 22.0, 40)
        rfp_strat.append(
            {
                "zone": lbl,
                "r_fp_lo": float(lo),
                "r_fp_hi": float(hi),
                "r_fp_med": float(np.median(e_rfp[m])),
                "n": int(np.sum(m)),
                "slope_dt_dgr_ctrl": float(s_ctrl),
                "slope_dt_dgr_ctrl_se": float(se_ctrl_r),
                "slope_dg1_dgr": float(s_g1),
                "slope_dg1_dgr_se": float(se_g1),
                "slope_dg2_dgr": float(s_g2),
                "slope_dg2_dgr_se": float(se_g2),
            }
        )

    # Galactic-latitude |b| zones on full 7.64M stars
    b_zone_strat: dict[str, Any] = {}
    for zname, (lo, hi) in B_ZONE_DEFS.items():
        m = (ab >= lo) & (ab < hi)
        s_raw, se_raw, _ = _univariate_slope(gr[m], dt[m])
        s_ctrl, se_ctrl_b = _fwl_mag_controlled_slope(gr[m], dt[m], mag[m], 18.0, 22.0, 40)
        s_g1, se_g1 = _fwl_mag_controlled_slope(gr[m], dg1[m], mag[m], 18.0, 22.0, 40)
        s_g2, se_g2 = _fwl_mag_controlled_slope(gr[m], dg2[m], mag[m], 18.0, 22.0, 40)
        b_zone_strat[zname] = {
            "n": int(np.sum(m)),
            "b_med": float(np.median(ab[m])),
            "gr_mean": float(np.mean(gr[m])),
            "gr_med": float(np.median(gr[m])),
            "mag_mean": float(np.mean(mag[m])),
            "slope_dt_dgr_raw": float(s_raw),
            "slope_dt_dgr_raw_se": float(se_raw),
            "slope_dt_dgr_ctrl": float(s_ctrl),
            "slope_dt_dgr_ctrl_se": float(se_ctrl_b),
            "slope_dg1_dgr_ctrl": float(s_g1),
            "slope_dg1_dgr_ctrl_se": float(se_g1),
            "slope_dg2_dgr_ctrl": float(s_g2),
            "slope_dg2_dgr_ctrl_se": float(se_g2),
        }

    # 6. Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1!) clean-star cross-check
    print("[Burst 12 Stage 1] Cross-checking BFE & chromaticity on Euclid DR1 north_h225 (ZERO Q1)...", flush=True)
    dr1 = load_dr1_north_h225_minimal(max_files=12)
    ra_min, ra_max = float(np.nanmin(dr1["m_right_ascension"])), float(np.nanmax(dr1["m_right_ascension"]))
    dec_min, dec_max = float(np.nanmin(dr1["m_declination"])), float(np.nanmax(dr1["m_declination"]))

    ra_ok_all = stars["ra"][ok].astype(np.float64)
    dec_ok_all = stars["dec"][ok].astype(np.float64)
    in_box = (ra_ok_all >= ra_min - 0.1) & (ra_ok_all <= ra_max + 0.1) & (dec_ok_all >= dec_min - 0.1) & (dec_ok_all <= dec_max + 0.1)
    idx_box = np.flatnonzero(in_box)

    dr1_tree = cKDTree(radec_to_unit_xyz(dr1["m_right_ascension"], dr1["m_declination"]))
    _, di = dr1_tree.query(radec_to_unit_xyz(ra_ok_all[idx_box], dec_ok_all[idx_box]), k=1, distance_upper_bound=chord_from_arcsec(1.0))
    m_dr1 = di < len(dr1["m_right_ascension"])
    idx_matched = idx_box[m_dr1]
    di_m = di[m_dr1]
    plp = dr1["m_point_like_prob"][di_m]
    spur = dr1["m_spurious_flag"][di_m]
    is_dr1_clean = (plp > 0.90) & (spur == 0)

    idx_clean = idx_matched[is_dr1_clean]
    dr1_raw, dr1_raw_se, _ = _univariate_slope(gr[idx_clean], dt[idx_clean])
    dr1_ctrl, dr1_ctrl_se = _fwl_mag_controlled_slope(gr[idx_clean], dt[idx_clean], mag[idx_clean], 18.0, 22.0, 20)
    dr1_blue_m = (gr[idx_clean] >= 0.25) & (gr[idx_clean] <= 1.05)
    dr1_blue_ctrl, dr1_blue_se = _fwl_mag_controlled_slope(
        gr[idx_clean][dr1_blue_m], dt[idx_clean][dr1_blue_m], mag[idx_clean][dr1_blue_m], 18.0, 22.0, 20
    )
    dr1_g1_ctrl, dr1_g1_se = _fwl_mag_controlled_slope(gr[idx_clean], dg1[idx_clean], mag[idx_clean], 18.0, 22.0, 20)
    dr1_g2_ctrl, dr1_g2_se = _fwl_mag_controlled_slope(gr[idx_clean], dg2[idx_clean], mag[idx_clean], 18.0, 22.0, 20)

    # Also compare all matched stars in north_h225 (before DR1 purity cut)
    box_ctrl, box_ctrl_se = _fwl_mag_controlled_slope(gr[idx_matched], dt[idx_matched], mag[idx_matched], 18.0, 22.0, 20)

    dr1_xcheck = {
        "n_in_box": int(len(idx_box)),
        "n_matched": int(len(idx_matched)),
        "n_dr1_clean_plp_gt_0p90": int(len(idx_clean)),
        "purity_plp_gt_0p90": float(np.mean(is_dr1_clean)),
        "all_matched_ctrl_slope": float(box_ctrl),
        "all_matched_ctrl_se": float(box_ctrl_se),
        "dr1_clean_raw_slope": float(dr1_raw),
        "dr1_clean_raw_se": float(dr1_raw_se),
        "dr1_clean_ctrl_slope": float(dr1_ctrl),
        "dr1_clean_ctrl_se": float(dr1_ctrl_se),
        "dr1_clean_blue_ctrl_slope": float(dr1_blue_ctrl),
        "dr1_clean_blue_ctrl_se": float(dr1_blue_se),
        "dr1_clean_dg1_ctrl_slope": float(dr1_g1_ctrl),
        "dr1_clean_dg1_ctrl_se": float(dr1_g1_se),
        "dr1_clean_dg2_ctrl_slope": float(dr1_g2_ctrl),
        "dr1_clean_dg2_ctrl_se": float(dr1_g2_se),
    }
    print(
        f"[Burst 12] Euclid DR1 clean stars (n={len(idx_clean):,}, purity={100*dr1_xcheck['purity_plp_gt_0p90']:.2f}%): "
        f"raw={1e3*dr1_raw:+.3f} -> mag-ctrl={1e3*dr1_ctrl:+.3f} +/- {1e3*dr1_ctrl_se:.3f} x1e-3/mag "
        f"(vs all matched {1e3*box_ctrl:+.3f})",
        flush=True,
    )

    # 7. Build HEALPix NSIDE=64 real UNIONS PSF-star spatial map (star photometry ONLY!)
    npix = hp.nside2npix(NSIDE_MAP)
    theta = np.deg2rad(90.0 - dec_ok_all)
    phi = np.deg2rad(ra_ok_all)
    pix = hp.ang2pix(NSIDE_MAP, theta, phi, nest=False)
    n_pix = np.bincount(pix, minlength=npix).astype(np.int32)
    occ = n_pix > 0

    def _pix_mean(arr: np.ndarray) -> np.ndarray:
        s = np.bincount(pix, weights=arr, minlength=npix)
        return np.where(occ, s / np.maximum(n_pix, 1), np.nan).astype(np.float32)

    map_gr_mean = _pix_mean(gr)
    map_ri_mean = _pix_mean(ri)
    map_f_mdwarf = _pix_mean((gr > 1.1).astype(np.float64))
    map_mag_mean = _pix_mean(mag)
    map_tpsf_mean = _pix_mean(tpsf)
    map_dt_mean = _pix_mean(dt)
    map_dt_ctrl_mean = _pix_mean(dt_mag_ctrl)
    map_dg1_mean = _pix_mean(dg1)
    map_dg2_mean = _pix_mean(dg2)
    map_abs_b = _pix_mean(ab)

    # Approximate area in deg^2 of occupied NSIDE=64 pixels (n_stars >= 10)
    pix_area_deg2 = float(hp.nside2pixarea(NSIDE_MAP, degrees=True))
    n_occ_ge10 = int(np.sum(n_pix >= 10))
    footprint_area_deg2 = float(n_occ_ge10 * pix_area_deg2)

    np.savez_compressed(
        OUT_MAP_NPZ,
        nside=np.int32(NSIDE_MAP),
        n_stars=n_pix,
        gr_mean=map_gr_mean,
        ri_mean=map_ri_mean,
        f_mdwarf=map_f_mdwarf,
        mag_mean=map_mag_mean,
        tpsf_mean=map_tpsf_mean,
        dt_mean=map_dt_mean,
        dt_ctrl_mean=map_dt_ctrl_mean,
        dg1_mean=map_dg1_mean,
        dg2_mean=map_dg2_mean,
        abs_b_mean=map_abs_b,
    )

    out = {
        "meta": {
            "burst": "delta_burst12_stage1",
            "n_shards": len(star_files),
            "n_unique_stars_total": int(len(stars["ra"])),
            "n_clean_stars": n_clean,
            "n_exposure_subsample": int(np.sum(ok_e)),
            "footprint_nside": NSIDE_MAP,
            "footprint_n_pix_ge10": n_occ_ge10,
            "footprint_area_deg2": footprint_area_deg2,
            "euclid_dr1_only": True,
            "blinding_wall": "STAR_CATALOGS_AND_DR1_PURITY_ONLY_ZERO_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "bfe_vs_chromaticity_headline": {
            "dmag_dgr": float(dmag_dgr),
            "dmag_dgr_se": float(dmag_dgr_se),
            "dflux19_dgr": float(dflux_dgr),
            "dflux19_dgr_se": float(dflux_dgr_se),
            "raw_dt_slope_per_mag": float(raw_dt_slope),
            "raw_dt_slope_se": float(raw_dt_se),
            "np_mag_ctrl_dt_slope_per_mag": float(ctrl_dt_slope),
            "np_mag_ctrl_dt_slope_se": float(ctrl_dt_se),
            "bfe_confound_delta_slope": float(raw_dt_slope - ctrl_dt_slope),
            "bfe_confound_fraction": float((raw_dt_slope - ctrl_dt_slope) / raw_dt_slope),
            "true_chromatic_fraction": float(ctrl_dt_slope / raw_dt_slope),
            "faint_20p5_22_raw_slope": float(faint_raw),
            "faint_20p5_22_raw_se": float(faint_raw_se),
            "faint_20p5_22_ctrl_slope": float(faint_ctrl),
            "faint_20p5_22_ctrl_se": float(faint_ctrl_se),
            "blue_0p25_1p05_raw_slope": float(blue_raw),
            "blue_0p25_1p05_raw_se": float(blue_raw_se),
            "blue_0p25_1p05_ctrl_slope": float(blue_ctrl),
            "blue_0p25_1p05_ctrl_se": float(blue_ctrl_se),
            "mdwarf_1p15_1p60_raw_slope": float(mdw_raw),
            "mdwarf_1p15_1p60_raw_se": float(mdw_raw_se),
            "mdwarf_1p15_1p60_ctrl_slope": float(mdw_ctrl),
            "mdwarf_1p15_1p60_ctrl_se": float(mdw_ctrl_se),
            "raw_dg1_slope_per_mag": float(raw_dg1_slope),
            "raw_dg1_slope_se": float(raw_dg1_se),
            "raw_dg2_slope_per_mag": float(raw_dg2_slope),
            "raw_dg2_slope_se": float(raw_dg2_se),
            "np_mag_ctrl_dg1_slope_per_mag": float(ctrl_dg1_slope),
            "np_mag_ctrl_dg1_slope_se": float(ctrl_dg1_se),
            "np_mag_ctrl_dg2_slope_per_mag": float(ctrl_dg2_slope),
            "np_mag_ctrl_dg2_slope_se": float(ctrl_dg2_se),
        },
        "multivariate_ols": {
            "dt_linmag": ols_dt_linmag,
            "dt_flux": ols_dt_flux,
            "dt_mag_flux": ols_dt_mag_flux,
            "dt_full": ols_dt_full,
            "dt_rmag_raw": ols_dt_rmag_raw,
            "dg1_full": ols_dg1_full,
            "dg2_full": ols_dg2_full,
        },
        "alpha_eff_fits": {
            "all_stars_np_ctrl": alpha_fit_all,
            "blue_stars_np_ctrl": alpha_fit_blue,
            "faint_stars_20p5_22": alpha_fit_faint,
        },
        "mag_40bin_bfe_profile": {
            "mag_mid": [float(x) for x in mag_mids40],
            "dt_mean": [float(x) for x in dt_mag_means40],
            "dg1_mean": [float(x) for x in dg1_mag_means40],
            "dg2_mean": [float(x) for x in dg2_mag_means40],
        },
        "mag_stratified_chromatic_slopes": mag_strat,
        "color_stratified_bfe_slopes": color_strat_bfe,
        "gr_14bin_curve": gr_curve,
        "seeing_quartile_strat": seeing_strat,
        "focal_plane_radius_strat": rfp_strat,
        "galactic_b_zone_strat": b_zone_strat,
        "euclid_dr1_north_h225_xcheck": dr1_xcheck,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 12 Stage 1] Saved {OUT_JSON} and {OUT_MAP_NPZ} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
