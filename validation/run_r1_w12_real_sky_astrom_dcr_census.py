#!/usr/bin/env python3
"""River 1 Wave 12 — Stage 1: Real-Sky Empirical Astrometric, DCR & Color-Offset Census.

Cross-matches real UNIONS v2.0.0 MegaCam `r` positions (ShapePipe `XWIN_WORLD, YWIN_WORLD`)
against:
  1. Euclid DR1 Wide North MER/VIS (`north_h225`, 183.9 deg^2, strictly DR1, zero Q1),
  2. DESI Legacy Imaging Surveys DR9 North (`BASS g/r + MzLS z`, matched `north_h225`
     plus wide-Declination `Dec = +30..+80 deg` strip), and
  3. UNIONS PhotoPipe DR6 (`ALPHA_J2000, DELTA_J2000`) same-band pipeline cross-check.

Decomposes `(dx, dy)` residuals into:
  - global & per-tile coherent WCS offsets and random scatter (stars vs S1-S4),
  - per-tile star-shift and 6-parameter star-affine alignment (with 50/50 held-out
    star cross-validation),
  - coherent N-S differential chromatic refraction (DCR) vs `(g-r)*tan(z)` and
    `(r-i)*tan(z)` (with E-W null control), and
  - intrinsic galaxy morphological color-knot centroid offset excess over star
    astrometric floor + photon-noise centroid error, split by S1-S4, SNR, Euclid
    DR1 VIS Sersic index, and <1.5" close-neighbor isolation.

HARD BLINDING WALL: Strictly sky positions, photometry, and morphology ONLY.
NEVER reads, computes, logs, or plots real UNIONS galaxy shear (`e1, e2`, `NGMIX_G*`).
"""

from __future__ import annotations

from dataclasses import asdict
import glob
import json
import os
from pathlib import Path
import time

from astropy.io import fits
import healpy as hp
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.images.psf.astrometric_dcr_decoupling import (
    BAND_EFFECTIVE_WAVELENGTH_NM,
    MAUNAKEA_LAT_DEG,
    apply_tile_affine,
    compute_centroid_residuals_arcsec,
    decompose_color_knot_excess,
    fit_dcr_linear_model,
    fit_tile_affine,
    maunakea_refraction_arcsec_per_tanz,
    meridian_tan_z,
    summarize_astrometric_residuals,
)

V2_BASE = Path("/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs")
DR1_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
LEGACY_DR9N_DIR = Path("/project/6001537/cmurray/spherex-allsky/catalogues/legacy_r_final/dr9n")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w12_real_sky_astrom_dcr_census.json")

# HARD BLINDING WALL: Strictly position, photometry, and sample-ID columns ONLY!
FORBIDDEN_SHEAR_SUBSTRINGS = ("e1", "e2", "g1", "g2", "NGMIX_G", "HSM_G", "SHAPE_E")

CAL_COLS = [
    "RA",
    "Dec",
    "TOM_BIN_ID",
    "TILE_ID",
    "NUMBER",
    "SNR",
    "SIZE_RATIO",
    "N_EPOCH",
    "w_des",
]
COMP_COLS = [
    "XWIN_WORLD",
    "YWIN_WORLD",
    "ALPHA_J2000",
    "DELTA_J2000",
    "PHOTOPIPE_STATUS",
    "TILE_ID",
    "NUMBER",
    "MAG_AUTO",
    "SNR_WIN",
    "FLUX_RADIUS",
    "FWHM_IMAGE",
    "MAG_GAAP_u",
    "MAG_GAAP_g",
    "MAG_GAAP_r",
    "MAG_GAAP_i",
    "MAG_GAAP_z",
    "FLAG_GAAP_u",
    "FLAG_GAAP_g",
    "FLAG_GAAP_r",
    "FLAG_GAAP_i",
    "FLAG_GAAP_z",
    "EXTINCTION_u",
    "EXTINCTION_g",
    "EXTINCTION_r",
    "EXTINCTION_i",
    "EXTINCTION_z",
    "Z_B",
]
LEGACY_COLS = [
    "RA",
    "DEC",
    "TYPE",
    "mag_g",
    "mag_r",
    "mag_z",
    "SERSIC",
    "SHAPE_R",
    "NOBS_G",
    "NOBS_R",
    "NOBS_Z",
    "GAIA_PHOT_G_MEAN_MAG",
]


def assert_blind_columns(cols: list[str], label: str) -> None:
    """Enforce Hard Blinding Wall: refuse any shear/ellipticity column."""
    for c in cols:
        for bad in FORBIDDEN_SHEAR_SUBSTRINGS:
            if bad.lower() in c.lower():
                raise RuntimeError(f"BLINDING VIOLATION in {label}: forbidden column '{c}'")


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def chord_from_arcsec(arcsec: float) -> float:
    return 2.0 * np.sin(0.5 * np.radians(arcsec / 3600.0))


def arcsec_from_chord(chord: np.ndarray) -> np.ndarray:
    return np.degrees(2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))) * 3600.0


def load_dr1_north_h225() -> pd.DataFrame:
    """Load Euclid DR1 Wide North (north_h225, 183.9 deg^2, strictly DR1)."""
    files = sorted(DR1_H225_DIR.glob("dr1_*.fits"))
    if not files:
        raise FileNotFoundError(f"No Euclid DR1 FITS files in {DR1_H225_DIR}")
    cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_extended_flag",
        "m_spurious_flag",
        "m_vis_det",
        "pz_flux_vis_unif",
        "pz_flux_h_unif",
        "mo_sersic_sersic_vis_index",
        "mo_sersic_sersic_vis_radius",
        "mo_flux_radius",
    ]
    chunks = []
    for f in files:
        with fits.open(f, memmap=True) as hdul:
            d = hdul[1].data
            sub = {}
            for c in cols:
                arr = np.asarray(d[c])
                # Convert big-endian FITS to native endianness
                if arr.dtype.byteorder == ">":
                    arr = arr.byteswap().view(arr.dtype.newbyteorder("="))
                sub[c] = arr
            chunks.append(pd.DataFrame(sub))
    df = pd.concat(chunks, ignore_index=True)
    log(f"Loaded Euclid DR1 north_h225: {len(df):,} rows from {len(files)} FITS files")
    return df


def load_unions_for_pixels(
    cat_name: str,
    columns: list[str],
    pix5: np.ndarray,
    ra_bounds: tuple[float, float] | None = None,
    dec_bounds: tuple[float, float] | None = None,
) -> pd.DataFrame:
    assert_blind_columns(columns, f"UNIONS_{cat_name}")
    dfs = []
    for p in pix5:
        f = V2_BASE / cat_name / "dataset" / "Norder=5" / f"Dir={(int(p) // 10000) * 10000}" / f"Npix={int(p)}.parquet"
        if not f.exists():
            continue
        df = pq.read_table(f, columns=columns).to_pandas()
        if ra_bounds is not None and dec_bounds is not None:
            ra_c = "RA" if "RA" in df.columns else "XWIN_WORLD"
            dec_c = "Dec" if "Dec" in df.columns else "YWIN_WORLD"
            m = (
                (df[ra_c] >= ra_bounds[0])
                & (df[ra_c] <= ra_bounds[1])
                & (df[dec_c] >= dec_bounds[0])
                & (df[dec_c] <= dec_bounds[1])
            )
            if m.any():
                dfs.append(df.loc[m])
        else:
            dfs.append(df)
    if not dfs:
        return pd.DataFrame(columns=columns)
    return pd.concat(dfs, ignore_index=True)


def load_legacy_dr9n_box(
    ra_min: float, ra_max: float, dec_min: float, dec_max: float
) -> pd.DataFrame:
    """Load DESI Legacy DR9 North (BASS g/r + MzLS z) sweeps overlapping a sky box."""
    assert_blind_columns(LEGACY_COLS, "Legacy_DR9N")
    dfs = []
    for f in sorted(LEGACY_DR9N_DIR.glob("sweep-*.parquet")):
        # Filename format: sweep-RA1pDEC1-RA2pDEC2.parquet
        stem = f.stem.replace("sweep-", "")
        p1, p2 = stem.split("-")
        s_ra1, s_dec1 = int(p1[:3]), int(p1[4:]) * (1 if p1[3] == "p" else -1)
        s_ra2, s_dec2 = int(p2[:3]), int(p2[4:]) * (1 if p2[3] == "p" else -1)
        if s_ra2 < ra_min or s_ra1 > ra_max or s_dec2 < dec_min or s_dec1 > dec_max:
            continue
        df = pq.read_table(f, columns=LEGACY_COLS).to_pandas()
        m = (
            (df["RA"] >= ra_min)
            & (df["RA"] <= ra_max)
            & (df["DEC"] >= dec_min)
            & (df["DEC"] <= dec_max)
        )
        if m.any():
            dfs.append(df.loc[m])
    if not dfs:
        return pd.DataFrame(columns=LEGACY_COLS)
    out = pd.concat(dfs, ignore_index=True)
    log(f"Loaded Legacy DR9N [{ra_min:.0f}-{ra_max:.0f}, {dec_min:.0f}-{dec_max:.0f}]: {len(out):,} rows")
    return out


def compute_dered_colors(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return extinction-corrected GAaP (g-r, r-i) with NaN where invalid/flagged."""
    mg = df["MAG_GAAP_g"].to_numpy(dtype=np.float64) - df["EXTINCTION_g"].to_numpy(dtype=np.float64)
    mr = df["MAG_GAAP_r"].to_numpy(dtype=np.float64) - df["EXTINCTION_r"].to_numpy(dtype=np.float64)
    mi = df["MAG_GAAP_i"].to_numpy(dtype=np.float64) - df["EXTINCTION_i"].to_numpy(dtype=np.float64)
    fg = df["FLAG_GAAP_g"].to_numpy(dtype=np.float64)
    fr = df["FLAG_GAAP_r"].to_numpy(dtype=np.float64)
    fi = df["FLAG_GAAP_i"].to_numpy(dtype=np.float64)

    ok_g = np.isfinite(mg) & (fg == 0) & (mg > 10.0) & (mg < 30.0)
    ok_r = np.isfinite(mr) & (fr == 0) & (mr > 10.0) & (mr < 30.0)
    ok_i = np.isfinite(mi) & (fi == 0) & (mi > 10.0) & (mi < 30.0)

    gr = np.where(ok_g & ok_r, mg - mr, np.nan)
    ri = np.where(ok_r & ok_i, mr - mi, np.nan)
    gr = np.where((gr > -1.0) & (gr < 3.5), gr, np.nan)
    ri = np.where((ri > -1.0) & (ri < 3.0), ri, np.nan)
    return gr, ri


def evaluate_tile_alignment_and_dcr(
    star_tiles: np.ndarray,
    star_ra: np.ndarray,
    star_dec: np.ndarray,
    star_dx: np.ndarray,
    star_dy: np.ndarray,
    star_gr: np.ndarray,
    star_ri: np.ndarray,
    star_snr: np.ndarray,
    gal_tiles: np.ndarray,
    gal_ra: np.ndarray,
    gal_dec: np.ndarray,
    gal_dx: np.ndarray,
    gal_dy: np.ndarray,
    gal_gr: np.ndarray,
    gal_ri: np.ndarray,
    gal_bin: np.ndarray,
    gal_snr: np.ndarray,
    gal_fwhm_arcsec: np.ndarray,
    gal_extra: dict[str, np.ndarray] | None = None,
    label: str = "VIS",
    seed: int = 20261217,
) -> dict[str, object]:
    """Run full astrometric, per-tile affine, DCR, and color-knot decomposition."""
    rng = np.random.default_rng(seed)
    res: dict[str, object] = {"label": label}

    # 1. Raw star stats & per-tile coherent WCS offset distribution
    res["stars_raw"] = asdict(summarize_astrometric_residuals(star_dx, star_dy, clip_arcsec=0.50))

    # Group stars by tile
    star_df_idx = pd.DataFrame({"tile": star_tiles, "idx": np.arange(len(star_tiles))})
    tile_groups_star = {str(t): g["idx"].to_numpy() for t, g in star_df_idx.groupby("tile", sort=False)}
    tile_med_x, tile_med_y, tile_n = [], [], []
    sol_shift = {}
    sol_affine = {}

    # Held-out 50/50 star cross-validation
    cv_dx_raw, cv_dy_raw = [], []
    cv_dx_shift, cv_dy_shift = [], []
    cv_dx_aff, cv_dy_aff = [], []

    for tid, idxs in tile_groups_star.items():
        if len(idxs) < 20:
            continue
        dx_t, dy_t = star_dx[idxs], star_dy[idxs]
        ra_t, dec_t = star_ra[idxs], star_dec[idxs]
        tile_med_x.append(float(np.median(dx_t)))
        tile_med_y.append(float(np.median(dy_t)))
        tile_n.append(int(len(idxs)))

        sol_shift[tid] = fit_tile_affine(tid, ra_t, dec_t, dx_t, dy_t, mode="shift")
        sol_affine[tid] = fit_tile_affine(tid, ra_t, dec_t, dx_t, dy_t, mode="affine", min_stars_affine=12)

        # 50/50 CV split on stars
        perm = rng.permutation(len(idxs))
        half = len(idxs) // 2
        tr, te = idxs[perm[:half]], idxs[perm[half:]]
        s_sh = fit_tile_affine(tid, star_ra[tr], star_dec[tr], star_dx[tr], star_dy[tr], mode="shift")
        s_af = fit_tile_affine(tid, star_ra[tr], star_dec[tr], star_dx[tr], star_dy[tr], mode="affine", min_stars_affine=12)
        dx_s, dy_s = apply_tile_affine(s_sh, star_ra[te], star_dec[te], star_dx[te], star_dy[te])
        dx_a, dy_a = apply_tile_affine(s_af, star_ra[te], star_dec[te], star_dx[te], star_dy[te])
        cv_dx_raw.append(star_dx[te])
        cv_dy_raw.append(star_dy[te])
        cv_dx_shift.append(dx_s)
        cv_dy_shift.append(dy_s)
        cv_dx_aff.append(dx_a)
        cv_dy_aff.append(dy_a)

    tile_med_x = np.asarray(tile_med_x)
    tile_med_y = np.asarray(tile_med_y)
    tile_rad = np.hypot(tile_med_x, tile_med_y)
    res["per_tile_star_offsets"] = {
        "n_tiles_ge20stars": int(len(tile_med_x)),
        "median_stars_per_tile": float(np.median(tile_n)) if tile_n else 0.0,
        "tile_mu_x_mean": float(np.mean(tile_med_x)) if len(tile_med_x) else float("nan"),
        "tile_mu_y_mean": float(np.mean(tile_med_y)) if len(tile_med_y) else float("nan"),
        "tile_mu_x_rms": float(np.std(tile_med_x, ddof=1)) if len(tile_med_x) > 1 else float("nan"),
        "tile_mu_y_rms": float(np.std(tile_med_y, ddof=1)) if len(tile_med_y) > 1 else float("nan"),
        "tile_mu_rad_p50": float(np.median(tile_rad)) if len(tile_rad) else float("nan"),
        "tile_mu_rad_p95": float(np.percentile(tile_rad, 95)) if len(tile_rad) else float("nan"),
        "tile_mu_rad_max": float(np.max(tile_rad)) if len(tile_rad) else float("nan"),
        "frac_tiles_gt_0p05": float(np.mean(tile_rad > 0.05)) if len(tile_rad) else float("nan"),
    }

    if cv_dx_raw:
        cv_dx_raw_a = np.concatenate(cv_dx_raw)
        cv_dy_raw_a = np.concatenate(cv_dy_raw)
        cv_dx_sh_a = np.concatenate(cv_dx_shift)
        cv_dy_sh_a = np.concatenate(cv_dy_shift)
        cv_dx_af_a = np.concatenate(cv_dx_aff)
        cv_dy_af_a = np.concatenate(cv_dy_aff)
        res["stars_cv_raw"] = asdict(summarize_astrometric_residuals(cv_dx_raw_a, cv_dy_raw_a))
        res["stars_cv_shift"] = asdict(summarize_astrometric_residuals(cv_dx_sh_a, cv_dy_sh_a))
        res["stars_cv_affine"] = asdict(summarize_astrometric_residuals(cv_dx_af_a, cv_dy_af_a))

    # Apply full star-affine to all stars (for DCR fit and SNR-binned photon-noise floor)
    star_dx_aff = np.full_like(star_dx, np.nan)
    star_dy_aff = np.full_like(star_dy, np.nan)
    for tid, idxs in tile_groups_star.items():
        if tid not in sol_affine:
            continue
        dx_a, dy_a = apply_tile_affine(sol_affine[tid], star_ra[idxs], star_dec[idxs], star_dx[idxs], star_dy[idxs])
        star_dx_aff[idxs] = dx_a
        star_dy_aff[idxs] = dy_a

    # Star scatter vs SNR_WIN (calibrates empirical photon-noise centroid floor)
    snr_edges = [(20, 50), (50, 100), (100, 200), (200, 500), (500, 2000)]
    star_snr_bins = {}
    for lo, hi in snr_edges:
        m = np.isfinite(star_dx_aff) & (star_snr >= lo) & (star_snr < hi)
        star_snr_bins[f"{lo}_{hi}"] = asdict(summarize_astrometric_residuals(star_dx_aff[m], star_dy_aff[m]))
    res["stars_affine_by_snr"] = star_snr_bins

    # Bright star affine floor (SNR >= 200, pure astrometric floor)
    m_bright = np.isfinite(star_dx_aff) & (star_snr >= 200)
    bright_star_st = summarize_astrometric_residuals(star_dx_aff[m_bright], star_dy_aff[m_bright])
    res["stars_bright_affine_floor"] = asdict(bright_star_st)

    # 2. Star DCR fit (after per-tile affine removes tile WCS offsets!)
    star_tanz = meridian_tan_z(star_dec, MAUNAKEA_LAT_DEG)
    star_gr_med = float(np.nanmedian(star_gr))
    res["dcr_stars_gr_affine"] = asdict(
        fit_dcr_linear_model(star_gr, star_tanz, star_dx_aff, star_dy_aff, color_ref=star_gr_med)
    )
    res["dcr_stars_ri_affine"] = asdict(
        fit_dcr_linear_model(star_ri, star_tanz, star_dx_aff, star_dy_aff, color_ref=float(np.nanmedian(star_ri)))
    )

    # Apply per-tile star-shift and star-affine to S1-S4 galaxies
    # If few tiles had >=20 stars (e.g. galaxy-only external catalog), fall back to raw residuals
    has_tile_sol = len(sol_affine) >= 5
    gal_dx_sh = np.full_like(gal_dx, np.nan)
    gal_dy_sh = np.full_like(gal_dy, np.nan)
    gal_dx_af = np.full_like(gal_dx, np.nan)
    gal_dy_af = np.full_like(gal_dy, np.nan)
    if has_tile_sol:
        gal_df_idx = pd.DataFrame({"tile": gal_tiles, "idx": np.arange(len(gal_tiles))})
        for tid, g in gal_df_idx.groupby("tile", sort=False):
            tkey = str(tid)
            if tkey not in sol_affine:
                continue
            idxs = g["idx"].to_numpy()
            dx_s, dy_s = apply_tile_affine(sol_shift[tkey], gal_ra[idxs], gal_dec[idxs], gal_dx[idxs], gal_dy[idxs])
            dx_a, dy_a = apply_tile_affine(sol_affine[tkey], gal_ra[idxs], gal_dec[idxs], gal_dx[idxs], gal_dy[idxs])
            gal_dx_sh[idxs], gal_dy_sh[idxs] = dx_s, dy_s
            gal_dx_af[idxs], gal_dy_af[idxs] = dx_a, dy_a
    else:
        # Galaxy-only external catalog: use raw residuals for global analysis + measure per-tile galaxy median WCS scatter
        gal_dx_sh[:] = gal_dx
        gal_dy_sh[:] = gal_dy
        gal_dx_af[:] = gal_dx
        gal_dy_af[:] = gal_dy
        g_tdf = pd.DataFrame({"tile": gal_tiles, "idx": np.arange(len(gal_tiles))})
        g_tmx, g_tmy = [], []
        for tid, g in g_tdf.groupby("tile", sort=False):
            idxs = g["idx"].to_numpy()
            if len(idxs) >= 50:
                g_tmx.append(float(np.median(gal_dx[idxs])))
                g_tmy.append(float(np.median(gal_dy[idxs])))
        if g_tmx:
            g_tmx_a, g_tmy_a = np.asarray(g_tmx), np.asarray(g_tmy)
            res["per_tile_galaxy_offsets_fallback"] = {
                "n_tiles_ge50gals": int(len(g_tmx_a)),
                "tile_mu_x_rms": float(np.std(g_tmx_a, ddof=1)) if len(g_tmx_a) > 1 else 0.0,
                "tile_mu_y_rms": float(np.std(g_tmy_a, ddof=1)) if len(g_tmy_a) > 1 else 0.0,
                "tile_mu_rad_p50": float(np.median(np.hypot(g_tmx_a, g_tmy_a))),
                "tile_mu_rad_p95": float(np.percentile(np.hypot(g_tmx_a, g_tmy_a), 95)),
            }

    # Galaxy DCR fit (pooled S1-S4, after per-tile affine)
    gal_tanz = meridian_tan_z(gal_dec, MAUNAKEA_LAT_DEG)
    dcr_gal_gr = fit_dcr_linear_model(gal_gr, gal_tanz, gal_dx_af, gal_dy_af, color_ref=star_gr_med)
    dcr_gal_ri = fit_dcr_linear_model(gal_ri, gal_tanz, gal_dx_af, gal_dy_af, color_ref=float(np.nanmedian(star_ri)))
    res["dcr_galaxies_gr_affine"] = asdict(dcr_gal_gr)
    res["dcr_galaxies_ri_affine"] = asdict(dcr_gal_ri)

    # Apply star-calibrated linear (g-r)*tan(z) DCR correction to galaxies
    star_slope_y = res["dcr_stars_gr_affine"]["slope_y"]
    gal_dy_af_dcr = gal_dy_af.copy()
    ok_dcr = np.isfinite(gal_gr) & np.isfinite(gal_tanz) & np.isfinite(star_slope_y)
    gal_dy_af_dcr[ok_dcr] = gal_dy_af[ok_dcr] - star_slope_y * (gal_gr[ok_dcr] - star_gr_med) * gal_tanz[ok_dcr]

    # Per-bin (S1-S4 and pooled) breakdown
    sigma_star_x = bright_star_st.mad_x if np.isfinite(bright_star_st.mad_x) else 0.015
    sigma_star_y = bright_star_st.mad_y if np.isfinite(bright_star_st.mad_y) else 0.015

    # Calibrate photon-noise prefactor c_phot from faint-vs-bright stars:
    # sigma_star(SNR)^2 = sigma_floor^2 + (c_phot * FWHM_med / (2.355 * SNR))^2
    # Standard 2D Gaussian windowed centroid error per axis is ~0.55 * FWHM / SNR
    c_phot_fwhm = 0.55

    per_bin = {}
    for b_label, b_mask in [
        ("S1_S4", np.isin(gal_bin, [1, 2, 3, 4])),
        ("S1", gal_bin == 1),
        ("S2", gal_bin == 2),
        ("S3", gal_bin == 3),
        ("S4", gal_bin == 4),
    ]:
        m_aff = b_mask & np.isfinite(gal_dx_af)
        med_snr = float(np.nanmedian(gal_snr[m_aff])) if np.any(m_aff) else 20.0
        med_fwhm = float(np.nanmedian(gal_fwhm_arcsec[m_aff])) if np.any(m_aff) else 0.90
        sig_phot_1d = float(c_phot_fwhm * med_fwhm / max(med_snr, 5.0))
        dcr_b = fit_dcr_linear_model(gal_gr[m_aff], gal_tanz[m_aff], gal_dx_af[m_aff], gal_dy_af[m_aff], color_ref=star_gr_med)
        ck_all = decompose_color_knot_excess(
            gal_dx_af[m_aff], gal_dy_af_dcr[m_aff], sigma_star_x, sigma_star_y, sig_phot_1d
        )

        entry: dict[str, object] = {
            "n_total": int(np.sum(b_mask)),
            "n_tile_aligned": int(np.sum(m_aff)),
            "med_gr": float(np.nanmedian(gal_gr[m_aff])) if np.any(m_aff) else float("nan"),
            "std_gr": float(np.nanstd(gal_gr[m_aff])) if np.any(m_aff) else float("nan"),
            "med_ri": float(np.nanmedian(gal_ri[m_aff])) if np.any(m_aff) else float("nan"),
            "med_tanz": float(np.nanmedian(gal_tanz[m_aff])) if np.any(m_aff) else float("nan"),
            "med_snr": med_snr,
            "med_fwhm_arcsec": med_fwhm,
            "raw": asdict(summarize_astrometric_residuals(gal_dx[b_mask], gal_dy[b_mask])),
            "tile_shift": asdict(summarize_astrometric_residuals(gal_dx_sh[m_aff], gal_dy_sh[m_aff])),
            "tile_affine": asdict(summarize_astrometric_residuals(gal_dx_af[m_aff], gal_dy_af[m_aff])),
            "tile_affine_plus_dcr": asdict(summarize_astrometric_residuals(gal_dx_af[m_aff], gal_dy_af_dcr[m_aff])),
            "dcr_fit_gr": asdict(dcr_b),
            "color_knot_excess_all": asdict(ck_all),
        }

        if gal_extra is not None and "is_isolated" in gal_extra:
            m_iso = m_aff & gal_extra["is_isolated"]
            m_nbr = m_aff & (~gal_extra["is_isolated"])
            entry["tile_affine_isolated"] = asdict(summarize_astrometric_residuals(gal_dx_af[m_iso], gal_dy_af_dcr[m_iso]))
            entry["tile_affine_close_neighbor"] = asdict(summarize_astrometric_residuals(gal_dx_af[m_nbr], gal_dy_af_dcr[m_nbr]))
            entry["color_knot_excess_isolated"] = asdict(
                decompose_color_knot_excess(
                    gal_dx_af[m_iso], gal_dy_af_dcr[m_iso], sigma_star_x, sigma_star_y, sig_phot_1d
                )
            )
            entry["frac_close_neighbor_lt1p5"] = float(np.mean(~gal_extra["is_isolated"][m_aff])) if np.any(m_aff) else float("nan")
        per_bin[b_label] = entry

    res["galaxies_by_bin"] = per_bin

    # 4. Color-knot excess splits by SNR quartile and Euclid DR1 VIS Sersic index (on isolated S1-S4)
    m_pool = np.isin(gal_bin, [1, 2, 3, 4]) & np.isfinite(gal_dx_af)
    if gal_extra is not None and "is_isolated" in gal_extra:
        m_pool_iso = m_pool & gal_extra["is_isolated"]
    else:
        m_pool_iso = m_pool

    snr_splits = {}
    if int(np.sum(m_pool_iso)) >= 40:
        snr_qs = np.nanpercentile(gal_snr[m_pool_iso], [0, 25, 50, 75, 100])
        for iq in range(4):
            lo, hi = float(snr_qs[iq]), float(snr_qs[iq + 1])
            mq = m_pool_iso & (gal_snr >= lo) & (gal_snr <= hi if iq == 3 else gal_snr < hi)
            med_s = float(np.nanmedian(gal_snr[mq])) if np.any(mq) else 20.0
            med_f = float(np.nanmedian(gal_fwhm_arcsec[mq])) if np.any(mq) else 0.90
            sp = float(c_phot_fwhm * med_f / max(med_s, 5.0))
            snr_splits[f"Q{iq+1}_snr_{lo:.1f}_{hi:.1f}"] = asdict(
                decompose_color_knot_excess(gal_dx_af[mq], gal_dy_af_dcr[mq], sigma_star_x, sigma_star_y, sp)
            )
    res["color_knot_by_snr_isolated"] = snr_splits

    if gal_extra is not None and "sersic_n" in gal_extra:
        sn = gal_extra["sersic_n"]
        morph_splits = {}
        for mname, mm in [
            ("disk_n_lt_1p5", m_pool_iso & np.isfinite(sn) & (sn > 0.1) & (sn < 1.5)),
            ("comp_1p5_to_2p5", m_pool_iso & np.isfinite(sn) & (sn >= 1.5) & (sn < 2.5)),
            ("bulge_n_ge_2p5", m_pool_iso & np.isfinite(sn) & (sn >= 2.5) & (sn < 10.0)),
        ]:
            med_s = float(np.nanmedian(gal_snr[mm])) if np.any(mm) else 20.0
            med_f = float(np.nanmedian(gal_fwhm_arcsec[mm])) if np.any(mm) else 0.90
            sp = float(c_phot_fwhm * med_f / max(med_s, 5.0))
            morph_splits[mname] = asdict(
                decompose_color_knot_excess(gal_dx_af[mm], gal_dy_af_dcr[mm], sigma_star_x, sigma_star_y, sp)
            )
        res["color_knot_by_sersic_isolated"] = morph_splits

    # 5. Declination / airmass bins for DCR curve verification
    dec_edges = [30, 40, 50, 60, 65, 70, 75, 80]
    dec_bins = {}
    for dlo, dhi in zip(dec_edges[:-1], dec_edges[1:]):
        ms = np.isfinite(star_dx_aff) & (star_dec >= dlo) & (star_dec < dhi)
        mg = m_pool & (gal_dec >= dlo) & (gal_dec < dhi)
        if np.sum(mg) < 500:
            continue
        # Compare blue (g-r < 0.6) vs red (g-r > 1.1) galaxies in this Dec slice
        m_blue = mg & (gal_gr < 0.6)
        m_red = mg & (gal_gr > 1.1)
        dec_bins[f"dec_{dlo}_{dhi}"] = {
            "n_gal": int(np.sum(mg)),
            "n_star": int(np.sum(ms)),
            "med_tanz": float(np.nanmedian(gal_tanz[mg])),
            "gal_dy_med_affine": float(np.nanmedian(gal_dy_af[mg])),
            "gal_dy_med_affine_dcr": float(np.nanmedian(gal_dy_af_dcr[mg])),
            "blue_minus_red_dy_arcsec": (
                float(np.nanmedian(gal_dy_af[m_blue]) - np.nanmedian(gal_dy_af[m_red]))
                if (np.sum(m_blue) > 50 and np.sum(m_red) > 50)
                else float("nan")
            ),
            "blue_minus_red_dx_arcsec": (
                float(np.nanmedian(gal_dx_af[m_blue]) - np.nanmedian(gal_dx_af[m_red]))
                if (np.sum(m_blue) > 50 and np.sum(m_red) > 50)
                else float("nan")
            ),
            "star_mad_1d_affine": float(summarize_astrometric_residuals(star_dx_aff[ms], star_dy_aff[ms]).mad_1d)
            if np.sum(ms) > 50
            else float("nan"),
            "gal_mad_1d_affine": float(summarize_astrometric_residuals(gal_dx_af[mg], gal_dy_af[mg]).mad_1d),
        }
    res["by_declination"] = dec_bins
    return res


def build_physical_dcr_band_table(empirical_r_slope_arcsec_per_mag_tanz: float) -> dict[str, object]:
    """Scale physical Maunakea DCR dispersion across u, g, r, i, z, VIS anchored to r-band."""
    # Compute dR0/d(lambda) at each optical band's effective wavelength (arcsec / (nm * tan(z)))
    slopes_dR_dlam = {}
    for band, lam in BAND_EFFECTIVE_WAVELENGTH_NM.items():
        if band == "VIS":
            slopes_dR_dlam[band] = 0.0
        else:
            dR = float(
                maunakea_refraction_arcsec_per_tanz(lam + 5.0)
                - maunakea_refraction_arcsec_per_tanz(lam - 5.0)
            ) / 10.0
            slopes_dR_dlam[band] = dR  # negative: redder lambda -> smaller refraction

    # Typical bandpass widths (FWHM, nm) for UNIONS bands: u=65, g=135, r=122, i=130, z=105
    band_fwhm_nm = {"u": 65.0, "g": 135.0, "r": 122.0, "i": 130.0, "z": 105.0, "VIS": 0.0}
    # Effective wavelength shift per mag of (g-r) scales roughly as (FWHM_band / FWHM_r)^2 * (lam_r / lam_band)
    # Using our empirically anchored MegaCam r slope vs Euclid VIS (zero DCR):
    #   slope_r_emp = d(dy_r)/d[(g-r)*tan(z)]
    # For any external band B, differential DCR between B and r is:
    #   slope_{B - r} = slope_r_emp * (1 - (dR_dlam_B / dR_dlam_r) * (FWHM_B / FWHM_r)^2)
    r_dR = slopes_dR_dlam["r"]
    table = {}
    for band in ("VIS", "u", "g", "i", "z"):
        if band == "VIS":
            rel_factor = 1.0  # space-based VIS has 0 DCR -> full r-band DCR appears
            band_own_ratio = 0.0
        else:
            band_own_ratio = (slopes_dR_dlam[band] / r_dR) * (band_fwhm_nm[band] / band_fwhm_nm["r"]) ** 2
            rel_factor = 1.0 - band_own_ratio
        slope_diff = empirical_r_slope_arcsec_per_mag_tanz * rel_factor
        table[band] = {
            "lambda_eff_nm": BAND_EFFECTIVE_WAVELENGTH_NM[band],
            "dR0_dlam_arcsec_per_nm_tanz": slopes_dR_dlam[band],
            "band_dcr_ratio_to_r": float(band_own_ratio),
            "diff_dcr_slope_vs_r_arcsec_per_mag_tanz": float(slope_diff),
            # Example shift for Delta(g-r) = -0.5 mag (blue S4 galaxy vs red PSF star) at Dec=50 (tanz=0.58) & Dec=70 (tanz=1.20)
            "shift_delta_gr_m0p5_dec50_arcsec": float(slope_diff * (-0.5) * meridian_tan_z(np.array([50.0]))[0]),
            "shift_delta_gr_m0p5_dec70_arcsec": float(slope_diff * (-0.5) * meridian_tan_z(np.array([70.0]))[0]),
        }
    return table


def main() -> None:
    t0 = time.time()
    log("=== River 1 Wave 12 Stage 1: Real-Sky Astrometric, DCR & Color-Offset Census ===")

    # ------------------------------------------------------------------
    # PART A: Euclid DR1 Wide North (north_h225, 183.9 deg^2) vs UNIONS r
    # ------------------------------------------------------------------
    dr1 = load_dr1_north_h225()
    ra_min, ra_max = float(dr1["m_right_ascension"].min()), float(dr1["m_right_ascension"].max())
    dec_min, dec_max = float(dr1["m_declination"].min()), float(dr1["m_declination"].max())
    pix5_dr1 = np.unique(
        hp.ang2pix(32, dr1["m_right_ascension"].to_numpy(), dr1["m_declination"].to_numpy(), nest=True, lonlat=True)
    )
    log(f"DR1 north_h225 spans RA=[{ra_min:.1f}, {ra_max:.1f}], Dec=[{dec_min:.1f}, {dec_max:.1f}], {len(pix5_dr1)} Norder=5 pixels")

    # Load UNIONS calibrated & comprehensive (strictly blind columns!)
    u_cal = load_unions_for_pixels("calibrated", CAL_COLS, pix5_dr1, (ra_min, ra_max), (dec_min, dec_max))
    u_comp = load_unions_for_pixels("comprehensive", COMP_COLS, pix5_dr1, (ra_min, ra_max), (dec_min, dec_max))
    log(f"Loaded UNIONS north_h225: {len(u_cal):,} calibrated, {len(u_comp):,} comprehensive")

    # Join calibrated -> comprehensive on (TILE_ID, NUMBER) to get exact XWIN_WORLD, GAaP colors, PhotoPipe coords
    u_cal_joined = u_cal.merge(
        u_comp,
        on=["TILE_ID", "NUMBER"],
        how="inner",
        suffixes=("_cal", ""),
    )
    log(f"Exact cal->comp join: {len(u_cal_joined):,}/{len(u_cal):,} ({100.0*len(u_cal_joined)/max(len(u_cal),1):.2f}%)")

    # Build cKDTree on Euclid DR1 north_h225
    dr1_xyz = radec_to_xyz(dr1["m_right_ascension"].to_numpy(), dr1["m_declination"].to_numpy())
    dr1_tree = cKDTree(dr1_xyz)
    max_chord = chord_from_arcsec(0.50)

    # Match UNIONS calibrated S1-S4 galaxies to Euclid DR1 (k=2 for close-neighbor isolation!)
    gal_xyz = radec_to_xyz(u_cal_joined["XWIN_WORLD"].to_numpy(), u_cal_joined["YWIN_WORLD"].to_numpy())
    d_gal, idx_gal = dr1_tree.query(gal_xyz, k=2, distance_upper_bound=chord_from_arcsec(2.0), workers=-1)
    m_gal_dr1 = (d_gal[:, 0] <= max_chord) & (idx_gal[:, 0] < len(dr1))
    i1_gal = idx_gal[m_gal_dr1, 0]
    d2_gal_arcsec = np.where(idx_gal[m_gal_dr1, 1] < len(dr1), arcsec_from_chord(d_gal[m_gal_dr1, 1]), 99.0)
    ug = u_cal_joined.loc[m_gal_dr1].reset_index(drop=True)
    log(f"UNIONS cal S1-S4 -> DR1 matched (<0.5\"): {len(ug):,} ({100.0*len(ug)/max(len(u_cal_joined),1):.2f}%)")

    # Filter DR1 match to non-spurious VIS detections
    ok_dr1_g = (dr1["m_spurious_flag"].to_numpy()[i1_gal] == 0) & (dr1["m_vis_det"].to_numpy()[i1_gal] == 1)
    ug = ug.loc[ok_dr1_g].reset_index(drop=True)
    i1_gal = i1_gal[ok_dr1_g]
    d2_gal_arcsec = d2_gal_arcsec[ok_dr1_g]

    gal_dx_vis, gal_dy_vis = compute_centroid_residuals_arcsec(
        ug["XWIN_WORLD"].to_numpy(),
        ug["YWIN_WORLD"].to_numpy(),
        dr1["m_right_ascension"].to_numpy()[i1_gal],
        dr1["m_declination"].to_numpy()[i1_gal],
    )
    gal_gr, gal_ri = compute_dered_colors(ug)
    gal_fwhm_arcsec = ug["FWHM_IMAGE"].to_numpy(dtype=np.float64) * 0.18577

    # Match UNIONS comprehensive bright sources to high-purity Euclid DR1 STARS
    # (same coadd WCS and ShapePipe SExtractor XWIN_WORLD/YWIN_WORLD as S1-S4 galaxies!)
    m_comp_bright = (
        np.isfinite(u_comp["MAG_AUTO"].to_numpy())
        & (u_comp["MAG_AUTO"].to_numpy() > 17.5)
        & (u_comp["MAG_AUTO"].to_numpy() < 22.5)
        & (u_comp["SNR_WIN"].to_numpy() > 20.0)
    )
    uc_b = u_comp.loc[m_comp_bright].reset_index(drop=True)
    st_xyz = radec_to_xyz(uc_b["XWIN_WORLD"].to_numpy(), uc_b["YWIN_WORLD"].to_numpy())
    d_st, idx_st = dr1_tree.query(st_xyz, k=2, distance_upper_bound=chord_from_arcsec(2.0), workers=-1)
    m_st_match = (d_st[:, 0] <= max_chord) & (idx_st[:, 0] < len(dr1))
    i1_st = idx_st[m_st_match, 0]
    d2_st_arcsec = np.where(idx_st[m_st_match, 1] < len(dr1), arcsec_from_chord(d_st[m_st_match, 1]), 99.0)
    us = uc_b.loc[m_st_match].reset_index(drop=True)
    is_pure_star = (
        (dr1["m_spurious_flag"].to_numpy()[i1_st] == 0)
        & (dr1["m_vis_det"].to_numpy()[i1_st] == 1)
        & (dr1["m_point_like_prob"].to_numpy()[i1_st] >= 0.90)
        & (d2_st_arcsec > 1.5)
    )
    us = us.loc[is_pure_star].reset_index(drop=True)
    i1_st = i1_st[is_pure_star]
    log(f"UNIONS comp -> Euclid DR1 high-purity isolated stars: {len(us):,}")

    star_dx_vis, star_dy_vis = compute_centroid_residuals_arcsec(
        us["XWIN_WORLD"].to_numpy(),
        us["YWIN_WORLD"].to_numpy(),
        dr1["m_right_ascension"].to_numpy()[i1_st],
        dr1["m_declination"].to_numpy()[i1_st],
    )
    star_gr, star_ri = compute_dered_colors(us)

    res_vis = evaluate_tile_alignment_and_dcr(
        star_tiles=us["TILE_ID"].to_numpy(),
        star_ra=us["XWIN_WORLD"].to_numpy(),
        star_dec=us["YWIN_WORLD"].to_numpy(),
        star_dx=star_dx_vis,
        star_dy=star_dy_vis,
        star_gr=star_gr,
        star_ri=star_ri,
        star_snr=us["SNR_WIN"].to_numpy(dtype=np.float64),
        gal_tiles=ug["TILE_ID"].to_numpy(),
        gal_ra=ug["XWIN_WORLD"].to_numpy(),
        gal_dec=ug["YWIN_WORLD"].to_numpy(),
        gal_dx=gal_dx_vis,
        gal_dy=gal_dy_vis,
        gal_gr=gal_gr,
        gal_ri=gal_ri,
        gal_bin=ug["TOM_BIN_ID"].to_numpy(dtype=np.int32),
        gal_snr=ug["SNR"].to_numpy(dtype=np.float64),
        gal_fwhm_arcsec=gal_fwhm_arcsec,
        gal_extra={
            "is_isolated": d2_gal_arcsec > 1.5,
            "sersic_n": dr1["mo_sersic_sersic_vis_index"].to_numpy(dtype=np.float64)[i1_gal],
        },
        label="UNIONS_r_vs_Euclid_DR1_VIS",
    )
    log(
        f"[DR1 VIS] Stars raw mad_1d={res_vis['stars_raw']['mad_1d']:.4f}\", "
        f"CV shift={res_vis['stars_cv_shift']['mad_1d']:.4f}\", "
        f"CV affine={res_vis['stars_cv_affine']['mad_1d']:.4f}\", "
        f"tile_mu_rms=({res_vis['per_tile_star_offsets']['tile_mu_x_rms']:.4f}, {res_vis['per_tile_star_offsets']['tile_mu_y_rms']:.4f})\""
    )
    log(
        f"[DR1 VIS] S1-S4 raw mad_1d={res_vis['galaxies_by_bin']['S1_S4']['raw']['mad_1d']:.4f}\", "
        f"affine={res_vis['galaxies_by_bin']['S1_S4']['tile_affine']['mad_1d']:.4f}\", "
        f"color_knot_iso={res_vis['galaxies_by_bin']['S1_S4']['color_knot_excess_isolated']['sigma_color_knot_1d']:.4f}\", "
        f"DCR_star_slope_y={res_vis['dcr_stars_gr_affine']['slope_y']:+.5f}+/-{res_vis['dcr_stars_gr_affine']['slope_y_err']:.5f} \"/(mag*tanz)"
    )

    # ------------------------------------------------------------------
    # PART B: Same-band UNIONS ShapePipe r vs PhotoPipe DR6 r (north_h225)
    # ------------------------------------------------------------------
    m_pp_g = (ug["PHOTOPIPE_STATUS"].to_numpy() == 0) & np.isfinite(ug["ALPHA_J2000"].to_numpy())
    m_pp_s = (us["PHOTOPIPE_STATUS"].to_numpy() == 0) & np.isfinite(us["ALPHA_J2000"].to_numpy())
    pp_dx_g, pp_dy_g = compute_centroid_residuals_arcsec(
        ug["XWIN_WORLD"].to_numpy()[m_pp_g],
        ug["YWIN_WORLD"].to_numpy()[m_pp_g],
        ug["ALPHA_J2000"].to_numpy()[m_pp_g],
        ug["DELTA_J2000"].to_numpy()[m_pp_g],
    )
    pp_dx_s, pp_dy_s = compute_centroid_residuals_arcsec(
        us["XWIN_WORLD"].to_numpy()[m_pp_s],
        us["YWIN_WORLD"].to_numpy()[m_pp_s],
        us["ALPHA_J2000"].to_numpy()[m_pp_s],
        us["DELTA_J2000"].to_numpy()[m_pp_s],
    )
    res_photopipe = {
        "stars_raw": asdict(summarize_astrometric_residuals(pp_dx_s, pp_dy_s)),
        "galaxies_S1_S4_raw": asdict(summarize_astrometric_residuals(pp_dx_g, pp_dy_g)),
    }
    log(
        f"[PhotoPipe vs ShapePipe r] stars mad_1d={res_photopipe['stars_raw']['mad_1d']:.4f}\", "
        f"S1-S4 mad_1d={res_photopipe['galaxies_S1_S4_raw']['mad_1d']:.4f}\""
    )

    # ------------------------------------------------------------------
    # PART C: Independent Ground Multiband — Legacy DR9N (BASS g/r + MzLS z)
    #   (1) Matched inside north_h225 (Dec 60..80) + (2) Wide-Dec strip (Dec 32..60, RA 140..170)
    # ------------------------------------------------------------------
    leg_h225 = load_legacy_dr9n_box(ra_min, ra_max, dec_min, dec_max)
    leg_xyz = radec_to_xyz(leg_h225["RA"].to_numpy(), leg_h225["DEC"].to_numpy())
    leg_tree = cKDTree(leg_xyz)

    # Match UNIONS S1-S4 galaxies (already joined in north_h225) to Legacy DR9N
    d_gl, idx_gl = leg_tree.query(
        radec_to_xyz(ug["XWIN_WORLD"].to_numpy(), ug["YWIN_WORLD"].to_numpy()),
        k=1,
        distance_upper_bound=max_chord,
        workers=-1,
    )
    m_gl = (d_gl <= max_chord) & (idx_gl < len(leg_h225))
    il_g = idx_gl[m_gl]
    ug_l = ug.loc[m_gl].reset_index(drop=True)
    gal_dx_leg, gal_dy_leg = compute_centroid_residuals_arcsec(
        ug_l["XWIN_WORLD"].to_numpy(),
        ug_l["YWIN_WORLD"].to_numpy(),
        leg_h225["RA"].to_numpy()[il_g],
        leg_h225["DEC"].to_numpy()[il_g],
    )
    # Match UNIONS bright DR1 stars to Legacy DR9N
    d_sl, idx_sl = leg_tree.query(
        radec_to_xyz(us["XWIN_WORLD"].to_numpy(), us["YWIN_WORLD"].to_numpy()),
        k=1,
        distance_upper_bound=max_chord,
        workers=-1,
    )
    m_sl = (d_sl <= max_chord) & (idx_sl < len(leg_h225))
    il_s = idx_sl[m_sl]
    us_l = us.loc[m_sl].reset_index(drop=True)
    star_dx_leg, star_dy_leg = compute_centroid_residuals_arcsec(
        us_l["XWIN_WORLD"].to_numpy(),
        us_l["YWIN_WORLD"].to_numpy(),
        leg_h225["RA"].to_numpy()[il_s],
        leg_h225["DEC"].to_numpy()[il_s],
    )
    log(f"[Legacy DR9N north_h225] matched {len(us_l):,} stars, {len(ug_l):,} S1-S4 galaxies")
    res_leg_h225 = evaluate_tile_alignment_and_dcr(
        star_tiles=us_l["TILE_ID"].to_numpy(),
        star_ra=us_l["XWIN_WORLD"].to_numpy(),
        star_dec=us_l["YWIN_WORLD"].to_numpy(),
        star_dx=star_dx_leg,
        star_dy=star_dy_leg,
        star_gr=star_gr[m_sl],
        star_ri=star_ri[m_sl],
        star_snr=us_l["SNR_WIN"].to_numpy(dtype=np.float64),
        gal_tiles=ug_l["TILE_ID"].to_numpy(),
        gal_ra=ug_l["XWIN_WORLD"].to_numpy(),
        gal_dec=ug_l["YWIN_WORLD"].to_numpy(),
        gal_dx=gal_dx_leg,
        gal_dy=gal_dy_leg,
        gal_gr=gal_gr[m_gl],
        gal_ri=gal_ri[m_gl],
        gal_bin=ug_l["TOM_BIN_ID"].to_numpy(dtype=np.int32),
        gal_snr=ug_l["SNR"].to_numpy(dtype=np.float64),
        gal_fwhm_arcsec=gal_fwhm_arcsec[m_gl],
        gal_extra={
            "is_isolated": d2_gal_arcsec[m_gl] > 1.5,
            "sersic_n": dr1["mo_sersic_sersic_vis_index"].to_numpy(dtype=np.float64)[i1_gal[m_gl]],
        },
        label="UNIONS_r_vs_Legacy_DR9N_grz_north_h225",
    )

    # Also Legacy DR9N vs Euclid DR1 VIS directly (ground g/r/z vs space truth!)
    leg_vis_dx_s, leg_vis_dy_s = compute_centroid_residuals_arcsec(
        leg_h225["RA"].to_numpy()[il_s],
        leg_h225["DEC"].to_numpy()[il_s],
        dr1["m_right_ascension"].to_numpy()[i1_st[m_sl]],
        dr1["m_declination"].to_numpy()[i1_st[m_sl]],
    )
    leg_vis_dx_g, leg_vis_dy_g = compute_centroid_residuals_arcsec(
        leg_h225["RA"].to_numpy()[il_g],
        leg_h225["DEC"].to_numpy()[il_g],
        dr1["m_right_ascension"].to_numpy()[i1_gal[m_gl]],
        dr1["m_declination"].to_numpy()[i1_gal[m_gl]],
    )
    res_leg_vs_vis = {
        "stars_raw": asdict(summarize_astrometric_residuals(leg_vis_dx_s, leg_vis_dy_s)),
        "galaxies_S1_S4_raw": asdict(summarize_astrometric_residuals(leg_vis_dx_g, leg_vis_dy_g)),
    }
    log(
        f"[Legacy DR9N vs DR1 VIS] stars mad_1d={res_leg_vs_vis['stars_raw']['mad_1d']:.4f}\", "
        f"S1-S4 mad_1d={res_leg_vs_vis['galaxies_S1_S4_raw']['mad_1d']:.4f}\""
    )

    # Wide-Declination UNIONS r vs Legacy DR9N strip (Dec 32..60, RA 140..165) for low-airmass lever arm
    ra_s1, ra_s2, dec_s1, dec_s2 = 140.0, 165.0, 32.0, 60.0
    leg_wide = load_legacy_dr9n_box(ra_s1, ra_s2, dec_s1, dec_s2)
    pix5_wide = np.unique(
        hp.ang2pix(32, leg_wide["RA"].to_numpy(), leg_wide["DEC"].to_numpy(), nest=True, lonlat=True)
    )
    # Cap to <= 50 HEALPix pixels spanning Dec 32..60 evenly to stay fast (~15s)
    if len(pix5_wide) > 50:
        pix5_wide = pix5_wide[np.linspace(0, len(pix5_wide) - 1, 50, dtype=int)]
    u_cal_w = load_unions_for_pixels("calibrated", CAL_COLS, pix5_wide, (ra_s1, ra_s2), (dec_s1, dec_s2))
    u_comp_w = load_unions_for_pixels("comprehensive", COMP_COLS, pix5_wide, (ra_s1, ra_s2), (dec_s1, dec_s2))
    u_cal_wj = u_cal_w.merge(u_comp_w, on=["TILE_ID", "NUMBER"], how="inner", suffixes=("_cal", ""))
    leg_w_tree = cKDTree(radec_to_xyz(leg_wide["RA"].to_numpy(), leg_wide["DEC"].to_numpy()))

    # Wide-strip galaxies
    d_gw, idx_gw = leg_w_tree.query(
        radec_to_xyz(u_cal_wj["XWIN_WORLD"].to_numpy(), u_cal_wj["YWIN_WORLD"].to_numpy()),
        k=1,
        distance_upper_bound=max_chord,
        workers=-1,
    )
    m_gw = (d_gw <= max_chord) & (idx_gw < len(leg_wide))
    ug_w = u_cal_wj.loc[m_gw].reset_index(drop=True)
    iw_g = idx_gw[m_gw]
    dx_gw, dy_gw = compute_centroid_residuals_arcsec(
        ug_w["XWIN_WORLD"].to_numpy(),
        ug_w["YWIN_WORLD"].to_numpy(),
        leg_wide["RA"].to_numpy()[iw_g],
        leg_wide["DEC"].to_numpy()[iw_g],
    )
    gr_gw, ri_gw = compute_dered_colors(ug_w)

    # Wide-strip stars (Legacy TYPE == 'PSF', bright 17.5 < MAG_AUTO < 21.5)
    m_cw_b = (
        np.isfinite(u_comp_w["MAG_AUTO"].to_numpy())
        & (u_comp_w["MAG_AUTO"].to_numpy() > 17.5)
        & (u_comp_w["MAG_AUTO"].to_numpy() < 21.5)
        & (u_comp_w["SNR_WIN"].to_numpy() > 30.0)
    )
    uc_wb = u_comp_w.loc[m_cw_b].reset_index(drop=True)
    d_sw, idx_sw = leg_w_tree.query(
        radec_to_xyz(uc_wb["XWIN_WORLD"].to_numpy(), uc_wb["YWIN_WORLD"].to_numpy()),
        k=1,
        distance_upper_bound=max_chord,
        workers=-1,
    )
    m_sw = (d_sw <= max_chord) & (idx_sw < len(leg_wide))
    iw_s = idx_sw[m_sw]
    is_psf_leg = leg_wide["TYPE"].to_numpy()[iw_s].astype(str) == "PSF"
    us_w = uc_wb.loc[m_sw].loc[is_psf_leg].reset_index(drop=True)
    iw_s = iw_s[is_psf_leg]
    dx_sw, dy_sw = compute_centroid_residuals_arcsec(
        us_w["XWIN_WORLD"].to_numpy(),
        us_w["YWIN_WORLD"].to_numpy(),
        leg_wide["RA"].to_numpy()[iw_s],
        leg_wide["DEC"].to_numpy()[iw_s],
    )
    gr_sw, ri_sw = compute_dered_colors(us_w)
    log(f"[Legacy DR9N wide Dec 32-60] matched {len(us_w):,} PSF stars, {len(ug_w):,} S1-S4 galaxies")

    res_leg_wide = evaluate_tile_alignment_and_dcr(
        star_tiles=np.concatenate([us_l["TILE_ID"].to_numpy(), us_w["TILE_ID"].to_numpy()]),
        star_ra=np.concatenate([us_l["XWIN_WORLD"].to_numpy(), us_w["XWIN_WORLD"].to_numpy()]),
        star_dec=np.concatenate([us_l["YWIN_WORLD"].to_numpy(), us_w["YWIN_WORLD"].to_numpy()]),
        star_dx=np.concatenate([star_dx_leg, dx_sw]),
        star_dy=np.concatenate([star_dy_leg, dy_sw]),
        star_gr=np.concatenate([star_gr[m_sl], gr_sw]),
        star_ri=np.concatenate([star_ri[m_sl], ri_sw]),
        star_snr=np.concatenate([us_l["SNR_WIN"].to_numpy(dtype=np.float64), us_w["SNR_WIN"].to_numpy(dtype=np.float64)]),
        gal_tiles=np.concatenate([ug_l["TILE_ID"].to_numpy(), ug_w["TILE_ID"].to_numpy()]),
        gal_ra=np.concatenate([ug_l["XWIN_WORLD"].to_numpy(), ug_w["XWIN_WORLD"].to_numpy()]),
        gal_dec=np.concatenate([ug_l["YWIN_WORLD"].to_numpy(), ug_w["YWIN_WORLD"].to_numpy()]),
        gal_dx=np.concatenate([gal_dx_leg, dx_gw]),
        gal_dy=np.concatenate([gal_dy_leg, dy_gw]),
        gal_gr=np.concatenate([gal_gr[m_gl], gr_gw]),
        gal_ri=np.concatenate([gal_ri[m_gl], ri_gw]),
        gal_bin=np.concatenate([ug_l["TOM_BIN_ID"].to_numpy(dtype=np.int32), ug_w["TOM_BIN_ID"].to_numpy(dtype=np.int32)]),
        gal_snr=np.concatenate([ug_l["SNR"].to_numpy(dtype=np.float64), ug_w["SNR"].to_numpy(dtype=np.float64)]),
        gal_fwhm_arcsec=np.concatenate([gal_fwhm_arcsec[m_gl], ug_w["FWHM_IMAGE"].to_numpy(dtype=np.float64) * 0.18577]),
        gal_extra=None,
        label="UNIONS_r_vs_Legacy_DR9N_grz_Dec32_to_80",
    )

    # Physical DCR scaling across u, g, r, i, z, VIS anchored to measured MegaCam r vs Euclid DR1 VIS slope
    emp_r_slope = float(res_vis["dcr_stars_gr_affine"]["slope_y"])
    dcr_band_table = build_physical_dcr_band_table(emp_r_slope)

    out = {
        "schema_version": "r1_w12_real_sky_astrom_dcr_census_v1",
        "blinding_guardrail": "STRICT_ZERO_REAL_GALAXY_SHEAR_POSITIONS_PHOTOMETRY_MORPHOLOGY_ONLY",
        "euclid_dr1_only": True,
        "available_external_position_catalogs_on_nibi": [
            "Euclid DR1 Wide North MER/VIS (north_h225, 183.9 deg^2, space-based zero-DCR)",
            "DESI Legacy Imaging Surveys DR9 North (BASS g/r + MzLS z, ground-based, Dec +32..+80)",
            "UNIONS PhotoPipe DR6 (ALPHA_J2000/DELTA_J2000, same-band r independent pipeline)",
        ],
        "note_on_unions_single_band_ugiz": (
            "Separate single-band CFIS u, Pan-STARRS i, and HSC g/z position catalogs are not "
            "stored on Nibi (only forced GAaP ugriz photometry in UNIONS v2.0.0 comprehensive); "
            "their differential DCR shifts are predicted via physical Maunakea atmospheric "
            "dispersion anchored directly to the empirical MegaCam r vs Euclid DR1 VIS DCR slope."
        ),
        "runtime_sec": float(time.time() - t0),
        "unions_r_vs_euclid_dr1_vis": res_vis,
        "unions_r_vs_photopipe_r": res_photopipe,
        "unions_r_vs_legacy_dr9n_h225": res_leg_h225,
        "unions_r_vs_legacy_dr9n_wide_dec32_80": res_leg_wide,
        "legacy_dr9n_vs_euclid_dr1_vis": res_leg_vs_vis,
        "physical_dcr_band_scaling": dcr_band_table,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
