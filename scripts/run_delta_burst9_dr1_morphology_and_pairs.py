#!/usr/bin/env python3
"""Curiosity Delta Burst 9 (Stage 1): Euclid DR1 (184 deg^2 north_h225 + 46 deg^2 Wide North VIS<25)
space-resolved morphology vs narcissus.population, and physical same-z vs chance-projection blend census.

STRICT HARD BLINDING WALL:
- Single-object morphology (r_50, n_VIS, |e|, concentration, T/T_PSF, sigma_e), cross-match counts,
  Euclid DR1 photo-z pair differences, single-object pair-axis alignment (e_radial, e_cross null),
  and single-object star-galaxy PSF leakage alpha ONLY.
- ZERO real galaxy-galaxy E-mode shear auto-spectra (xi_pm, E_n, C_ell^EE) or cosmology.
- Strictly Euclid DR1 MER/VIS exclusively (NEVER Euclid Q1).
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq

from narcissus.galaxies import population as npop
from narcissus.euclid_blends import (
    classify_euclid_sources,
    estimate_single_object_psf_leakage,
    paired_psf_leakage_difference,
)
from narcissus.euclid_dr1_morphology import (
    classify_photoz_blend_pairs,
    dr1_sersic_to_intrinsic_morphology,
    match_unrecognized_blend_pairs,
    summarize_morphology_stratum,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
DR1_WIDE_VIS25_FILES = [
    "/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b28.parquet",
    "/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b41.parquet",
    "/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b47.parquet",
    "/project/6001537/cmurray/euclid_dr1_sg_validation/data/dr1_wide_b57.parquet",
]
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_euclid_dr1_morphology_and_pairs.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")

MAG_BINS = [
    ("18_21", 18.0, 21.0),
    ("21_22", 21.0, 22.0),
    ("22_23", 22.0, 23.0),
    ("23_24", 23.0, 24.0),
    ("24_25p5", 24.0, 25.5),
]


def load_dr1_north_h225(max_files: int = 12) -> dict[str, np.ndarray]:
    """Load all 12 Euclid DR1 Wide North (north_h225, 184 deg^2) FITS tiles."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))[:max_files]
    cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_extended_prob",
        "m_extended_flag",
        "m_spurious_flag",
        "m_ellipticity",
        "m_kron_radius",
        "pz_flux_vis_unif",
        "pz_flux_h_unif",
        "pz_phz_median",
        "pz_phz_flags",
        "mo_sersic_sersic_vis_index",
        "mo_sersic_sersic_vis_radius",
        "mo_sersic_sersic_vis_axis_ratio",
        "mo_sersic_sersic_nir_index",
        "mo_flux_radius",
    ]
    out: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            for c in cols:
                dtype = np.float64 if c in ("m_right_ascension", "m_declination") else np.float32
                out[c].append(np.asarray(d[c], dtype=dtype))
    return {c: np.concatenate(out[c]) for c in cols}


def load_unions_in_healpix_mask(
    cat_name: str,
    columns: list[str],
    cov_mask_nside256: np.ndarray,
) -> dict[str, np.ndarray]:
    """Load UNIONS v2.0.0 Norder=5 parquet shards overlapping covered nside=256 pixels."""
    covered_256 = np.flatnonzero(cov_mask_nside256)
    ra256, dec256 = hp.pix2ang(256, covered_256, lonlat=True)
    pix5 = np.unique(hp.ang2pix(2**5, ra256, dec256, nest=True, lonlat=True))

    chunks: dict[str, list[np.ndarray]] = {c: [] for c in columns}
    for p in pix5:
        f = f"{V2_BASE}/{cat_name}/dataset/Norder=5/Dir={(p // 10000) * 10000}/Npix={p}.parquet"
        if not os.path.exists(f):
            continue
        tbl = pq.read_table(f, columns=columns)
        ra_col = "RA" if "RA" in tbl.column_names else "XWIN_WORLD"
        dec_col = "DEC" if "DEC" in tbl.column_names else ("Dec" if "Dec" in tbl.column_names else "YWIN_WORLD")
        ra = tbl[ra_col].to_numpy(zero_copy_only=False)
        dec = tbl[dec_col].to_numpy(zero_copy_only=False)
        hpix = hp.ang2pix(256, ra, dec, lonlat=True)
        m = cov_mask_nside256[hpix]
        if not np.any(m):
            continue
        for c in columns:
            chunks[c].append(tbl[c].to_numpy(zero_copy_only=False)[m])
    return {c: np.concatenate(chunks[c]) if chunks[c] else np.array([]) for c in columns}


def join_mag_auto_from_comprehensive(
    cal_tile: np.ndarray,
    cal_num: np.ndarray,
    comp_tile: np.ndarray,
    comp_num: np.ndarray,
    comp_mag: np.ndarray,
) -> np.ndarray:
    """Exact 1-to-1 join of r-band MAG_AUTO from UNIONS comprehensive onto calibrated by (TILE_ID, NUMBER)."""
    # Encode TILE_ID strings to compact integer codes jointly
    all_tiles, inv = np.unique(np.concatenate([cal_tile.astype(str), comp_tile.astype(str)]), return_inverse=True)
    n_cal = len(cal_tile)
    cal_tid = inv[:n_cal].astype(np.int64)
    comp_tid = inv[n_cal:].astype(np.int64)
    key_scale = np.int64(10_000_000)
    cal_key = cal_tid * key_scale + cal_num.astype(np.int64)
    comp_key = comp_tid * key_scale + comp_num.astype(np.int64)

    order = np.argsort(comp_key)
    comp_key_s = comp_key[order]
    comp_mag_s = comp_mag.astype(np.float64)[order]

    pos = np.searchsorted(comp_key_s, cal_key)
    in_bounds = pos < len(comp_key_s)
    safe_pos = np.where(in_bounds, pos, 0)
    exact = in_bounds & (comp_key_s[safe_pos] == cal_key)
    return np.where(exact, comp_mag_s[safe_pos], np.nan)


def sample_narcissus_population_baseline(
    dr1_z_quantiles_by_bin: dict[str, tuple[float, float]],
    area_deg2: float = 15.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Sample narcissus.population default_params() for apples-to-apples comparison vs Euclid DR1."""
    params = npop.default_params()
    tables = npop.sed_tables(("cfht_megacam-r", "Euclid-VIS", "Euclid-H"))
    pop = npop.sample_population(
        params,
        tables,
        area=area_deg2,
        key=jax.random.key(seed),
        mag_limit=24.8,
        band="cfht_megacam-r",
    )
    is_gal = np.asarray(pop.object_type) == 0
    flux = np.asarray(pop.flux)[is_gal]  # nanomaggies, m = 22.5 - 2.5 log10(f)
    r_mag = 22.5 - 2.5 * np.log10(np.maximum(flux[:, 0], 1e-12))
    h_mag = 22.5 - 2.5 * np.log10(np.maximum(flux[:, 2], 1e-12))
    z = np.asarray(pop.z)[is_gal]
    hlr = np.asarray(pop.hlr)[is_gal]
    sersic_n = np.asarray(pop.sersic_n)[is_gal]
    e1 = np.asarray(pop.e1)[is_gal]
    e2 = np.asarray(pop.e2)[is_gal]
    e_abs = np.hypot(e1, e2)
    pop_id = np.asarray(pop.population)[is_gal]  # 0=blue, 1=red

    # Select UNIONS-like r-band sample (18 < r < 24.5) and H < 22.5 subsample matching north_h225
    unions_like = (r_mag >= 18.0) & (r_mag <= 24.5)
    unions_h225 = unions_like & (h_mag <= 22.5)

    out: dict[str, Any] = {
        "n_gal_unions_like": int(np.sum(unions_like)),
        "n_gal_unions_h225": int(np.sum(unions_h225)),
        "all_r_18_24p5": summarize_morphology_stratum(unions_like, hlr, e_abs, sersic_n),
        "all_r_18_24p5_h225": summarize_morphology_stratum(unions_h225, hlr, e_abs, sersic_n),
        "by_r_mag_h225": {},
        "by_r_mag_all": {},
        "by_tomo_z_h225": {},
        "by_tomo_z_all": {},
        "red_fraction_h225": float(np.mean(pop_id[unions_h225] == 1)) if np.any(unions_h225) else np.nan,
    }
    for label, mlo, mhi in MAG_BINS:
        m_all = unions_like & (r_mag >= mlo) & (r_mag < mhi)
        m_h = unions_h225 & (r_mag >= mlo) & (r_mag < mhi)
        out["by_r_mag_all"][label] = summarize_morphology_stratum(m_all, hlr, e_abs, sersic_n)
        out["by_r_mag_h225"][label] = summarize_morphology_stratum(m_h, hlr, e_abs, sersic_n)

    for b_label, (zlo, zhi) in dr1_z_quantiles_by_bin.items():
        m_all = unions_like & (z >= zlo) & (z < zhi)
        m_h = unions_h225 & (z >= zlo) & (z < zhi)
        out["by_tomo_z_all"][b_label] = summarize_morphology_stratum(m_all, hlr, e_abs, sersic_n)
        out["by_tomo_z_h225"][b_label] = summarize_morphology_stratum(m_h, hlr, e_abs, sersic_n)

    # Return compact draws for Stage 2 morphology simulations
    rng = np.random.default_rng(seed + 1)
    draws: dict[str, np.ndarray] = {}
    for b_label, (zlo, zhi) in dr1_z_quantiles_by_bin.items():
        idx = np.flatnonzero(unions_h225 & (z >= zlo) & (z < zhi))
        if len(idx) == 0:
            idx = np.flatnonzero(unions_like)
        take = rng.choice(idx, size=min(4000, len(idx)), replace=len(idx) < 4000)
        draws[f"narc_{b_label}_hlr"] = hlr[take].astype(np.float32)
        draws[f"narc_{b_label}_n"] = sersic_n[take].astype(np.float32)
        draws[f"narc_{b_label}_e"] = e_abs[take].astype(np.float32)

    return out, draws


def run_dr1_wide_vis25_census(n_workers: int) -> dict[str, Any]:
    """Depth-complete Euclid DR1 Wide North (VIS < 25.0, 46.1 deg^2, ZERO Q1) unrecognized-blend census."""
    t0 = time.time()
    ra_l, dec_l, flux_l, cls_l = [], [], [], []
    for fp in DR1_WIDE_VIS25_FILES:
        tbl = pq.read_table(
            fp,
            columns=[
                "right_ascension",
                "declination",
                "flux_detection_total",
                "point_like_prob",
                "extended_prob",
                "point_like_flag",
                "extended_flag",
                "spurious_flag",
            ],
        )
        ra_l.append(tbl["right_ascension"].to_numpy(zero_copy_only=False).astype(np.float64))
        dec_l.append(tbl["declination"].to_numpy(zero_copy_only=False).astype(np.float64))
        flux_l.append(tbl["flux_detection_total"].to_numpy(zero_copy_only=False).astype(np.float64))
        cls_l.append(
            classify_euclid_sources(
                tbl["point_like_prob"].to_numpy(zero_copy_only=False),
                tbl["extended_prob"].to_numpy(zero_copy_only=False),
                tbl["point_like_flag"].to_numpy(zero_copy_only=False),
                tbl["extended_flag"].to_numpy(zero_copy_only=False),
                tbl["spurious_flag"].to_numpy(zero_copy_only=False),
            )
        )
    ra_e = np.concatenate(ra_l)
    dec_e = np.concatenate(dec_l)
    flux_e = np.concatenate(flux_l)
    cls_e = np.concatenate(cls_l)

    nside_cov = 256
    e_hpix = hp.ang2pix(nside_cov, ra_e, dec_e, lonlat=True)
    cov_mask = np.bincount(e_hpix, minlength=hp.nside2npix(nside_cov)) >= 80
    area_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))

    cal = load_unions_in_healpix_mask(
        "calibrated", ["RA", "Dec", "w_des", "TOM_BIN_ID", "SNR", "SIZE_RATIO"], cov_mask
    )
    comp = load_unions_in_healpix_mask("comprehensive", ["XWIN_WORLD", "YWIN_WORLD"], cov_mask)

    pairs = match_unrecognized_blend_pairs(
        cal["RA"],
        cal["Dec"],
        ra_e,
        dec_e,
        flux_e,
        cls_e,
        ra_all_ground=comp["XWIN_WORLD"],
        dec_all_ground=comp["YWIN_WORLD"],
        k_max=12,
        workers=n_workers,
    )
    tomo = cal["TOM_BIN_ID"]
    w = cal["w_des"].astype(np.float64)
    m = pairs.matched
    out: dict[str, Any] = {
        "area_deg2": area_deg2,
        "n_dr1_sources": int(len(ra_e)),
        "n_unions_cal": int(len(cal["RA"])),
        "match_rate": float(m.mean()),
        "elapsed_sec": float(time.time() - t0),
        "by_bin": {},
    }
    for label, bmask in [("S1_S4", (tomo >= 1) & (tomo <= 4))] + [(f"S{b}", tomo == b) for b in [1, 2, 3, 4]]:
        mm = bmask & m
        ws = w[mm]
        wsum = float(np.sum(ws))
        u05 = pairs.n_unrec_005[mm] > 0
        u10 = pairs.n_unrec_010[mm] > 0
        u25 = pairs.n_unrec_025[mm] > 0
        u05_gg = u05 & (pairs.primary_cls[mm] == 0) & (pairs.dom_unrec_cls[mm] == 0)
        u05_gs = u05 & (pairs.primary_cls[mm] == 0) & (pairs.dom_unrec_cls[mm] == 1)
        out["by_bin"][label] = {
            "n_matched": int(mm.sum()),
            "f_unrec_005_w": float(np.sum(ws[u05]) / wsum),
            "f_unrec_010_w": float(np.sum(ws[u10]) / wsum),
            "f_unrec_025_w": float(np.sum(ws[u25]) / wsum),
            "f_unrec_005_gg_w": float(np.sum(ws[u05_gg]) / wsum),
            "f_unrec_005_gs_w": float(np.sum(ws[u05_gs]) / wsum),
            "med_sep_unrec_005": float(np.nanmedian(pairs.dom_unrec_sep_arcsec[mm][u05])) if np.any(u05) else np.nan,
            "med_fr_unrec_005": float(np.nanmedian(pairs.dom_unrec_flux_ratio[mm][u05])) if np.any(u05) else np.nan,
        }
    return out


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[Burst 9 Stage 1] Loading Euclid DR1 Wide North (north_h225, 184 deg^2)...", flush=True)

    dr1 = load_dr1_north_h225(max_files=12)
    ra_e = dr1["m_right_ascension"]
    dec_e = dr1["m_declination"]
    flux_vis = dr1["pz_flux_vis_unif"].astype(np.float64)
    phz = dr1["pz_phz_median"].astype(np.float64)
    phz_flag = dr1["pz_phz_flags"].astype(np.int32)
    cls_e = classify_euclid_sources(
        dr1["m_point_like_prob"],
        dr1["m_extended_prob"],
        np.zeros_like(dr1["m_extended_flag"]),
        dr1["m_extended_flag"],
        dr1["m_spurious_flag"],
    )

    morph_e = dr1_sersic_to_intrinsic_morphology(
        dr1["mo_sersic_sersic_vis_radius"],
        dr1["mo_sersic_sersic_vis_axis_ratio"],
        dr1["mo_sersic_sersic_vis_index"],
        flux_radius_pix=dr1["mo_flux_radius"],
        kron_radius_pix=dr1["m_kron_radius"],
    )

    nside_cov = 256
    e_hpix = hp.ang2pix(nside_cov, ra_e, dec_e, lonlat=True)
    cov_mask = np.bincount(e_hpix, minlength=hp.nside2npix(nside_cov)) >= 50
    area_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))
    print(f"[Burst 9] DR1 north_h225 loaded: {len(ra_e):,} sources over {area_deg2:.1f} deg^2 ({time.time()-t0:.1f}s)", flush=True)

    cal_cols = ["RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF", "SIZE_RATIO", "SNR", "TOM_BIN_ID", "TILE_ID", "NUMBER"]
    cal = load_unions_in_healpix_mask("calibrated", cal_cols, cov_mask)
    comp = load_unions_in_healpix_mask("comprehensive", ["XWIN_WORLD", "YWIN_WORLD", "TILE_ID", "NUMBER", "MAG_AUTO"], cov_mask)
    r_mag = join_mag_auto_from_comprehensive(cal["TILE_ID"], cal["NUMBER"], comp["TILE_ID"], comp["NUMBER"], comp["MAG_AUTO"])
    print(
        f"[Burst 9] Loaded {len(cal['RA']):,} UNIONS calibrated ({100*np.isfinite(r_mag).mean():.1f}% with r_mag) "
        f"& {len(comp['XWIN_WORLD']):,} comprehensive ({time.time()-t0:.1f}s)",
        flush=True,
    )

    pairs = match_unrecognized_blend_pairs(
        cal["RA"],
        cal["Dec"],
        ra_e,
        dec_e,
        flux_vis,
        cls_e,
        ra_all_ground=comp["XWIN_WORLD"],
        dec_all_ground=comp["YWIN_WORLD"],
        k_max=10,
        workers=n_workers,
    )
    m_all = pairs.matched
    tomo = cal["TOM_BIN_ID"]
    tomo14 = (tomo >= 1) & (tomo <= 4)
    w = cal["w_des"].astype(np.float64)
    p_idx = np.maximum(pairs.primary_idx, 0)
    is_gal_prim = m_all & (pairs.primary_cls == 0) & morph_e.valid[p_idx]

    hlr_u = np.where(m_all, morph_e.hlr_circ_arcsec[p_idx], np.nan)
    eabs_u = np.where(m_all, morph_e.e_abs[p_idx], np.nan)
    nvis_u = np.where(m_all, morph_e.sersic_n[p_idx], np.nan)
    conc_u = np.where(m_all, morph_e.concentration[p_idx], np.nan)
    z1_u = np.where(m_all, phz[p_idx], np.nan)
    zf1_u = np.where(m_all, phz_flag[p_idx], -1)

    print(
        f"[Burst 9] Matched {m_all.sum():,}/{len(cal['RA']):,} ({100*m_all.mean():.2f}%), "
        f"{(tomo14 & is_gal_prim).sum():,} S1-S4 galaxies with valid DR1 VIS Sersic ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 1. Space-resolved DR1 morphology by S1-S4, r-mag, and isolated vs unrecognized-blend
    dr1_morph: dict[str, Any] = {
        "S1_S4_all": summarize_morphology_stratum(tomo14 & is_gal_prim, hlr_u, eabs_u, nvis_u, w, conc_u),
        "S1_S4_iso": summarize_morphology_stratum(tomo14 & is_gal_prim & (pairs.n_unrec_005 == 0), hlr_u, eabs_u, nvis_u, w, conc_u),
        "S1_S4_unrec_005": summarize_morphology_stratum(tomo14 & is_gal_prim & (pairs.n_unrec_005 > 0), hlr_u, eabs_u, nvis_u, w, conc_u),
        "by_tomo_bin": {},
        "by_r_mag": {},
    }
    dr1_z_windows: dict[str, tuple[float, float]] = {}
    for b in [1, 2, 3, 4]:
        bm = (tomo == b) & is_gal_prim
        dr1_morph["by_tomo_bin"][f"S{b}"] = summarize_morphology_stratum(bm, hlr_u, eabs_u, nvis_u, w, conc_u)
        zm = bm & np.isfinite(z1_u) & (z1_u > 0.01) & (zf1_u == 0)
        q16, q50, q84 = np.percentile(z1_u[zm], [16, 50, 84])
        dr1_morph["by_tomo_bin"][f"S{b}"]["dr1_phz_p16_p50_p84"] = [float(q16), float(q50), float(q84)]
        dr1_z_windows[f"S{b}"] = (float(q16), float(q84))

    for label, mlo, mhi in MAG_BINS:
        mm = tomo14 & is_gal_prim & np.isfinite(r_mag) & (r_mag >= mlo) & (r_mag < mhi)
        dr1_morph["by_r_mag"][label] = summarize_morphology_stratum(mm, hlr_u, eabs_u, nvis_u, w, conc_u)

    # 2. Sample narcissus.population baseline for apples-to-apples comparison
    print("[Burst 9] Sampling narcissus.population baseline...", flush=True)
    narc_pop_summary, narc_draws = sample_narcissus_population_baseline(dr1_z_windows, area_deg2=15.0, seed=2026)

    # 3. Exact physical same-z vs chance-projection unrecognized-blend decomposition (184 deg^2 DR1)
    u05_gg = (
        tomo14
        & m_all
        & (pairs.n_unrec_005 > 0)
        & (pairs.primary_cls == 0)
        & (pairs.dom_unrec_cls == 0)
        & (pairs.dom_unrec_idx >= 0)
    )
    c_idx = np.maximum(pairs.dom_unrec_idx, 0)
    z2_u = np.where(u05_gg, phz[c_idx], np.nan)
    zf2_u = np.where(u05_gg, phz_flag[c_idx], -1)
    good_pz = u05_gg & (zf1_u == 0) & (zf2_u == 0) & np.isfinite(z1_u) & np.isfinite(z2_u) & (z1_u > 0.01) & (z2_u > 0.01)

    e1 = cal["e1"].astype(np.float64)
    e2 = cal["e2"].astype(np.float64)
    p1 = cal["e1_PSF"].astype(np.float64)
    p2 = cal["e2_PSF"].astype(np.float64)
    tiles = cal["TILE_ID"]

    pair_decomp: dict[str, Any] = {
        "S1_S4": classify_photoz_blend_pairs(
            z1_u[good_pz], z2_u[good_pz],
            pairs.dom_unrec_sep_arcsec[good_pz], pairs.dom_unrec_flux_ratio[good_pz],
            pairs.dom_unrec_pa_rad[good_pz], e1[good_pz], e2[good_pz], w[good_pz],
        ),
        "by_tomo_bin": {},
        "by_r_mag": {},
        "matched_sep_fr_alignment": {},
    }
    for b in [1, 2, 3, 4]:
        mb = good_pz & (tomo == b)
        pair_decomp["by_tomo_bin"][f"S{b}"] = classify_photoz_blend_pairs(
            z1_u[mb], z2_u[mb],
            pairs.dom_unrec_sep_arcsec[mb], pairs.dom_unrec_flux_ratio[mb],
            pairs.dom_unrec_pa_rad[mb], e1[mb], e2[mb], w[mb],
        )
    for label, mlo, mhi in MAG_BINS:
        mm = good_pz & np.isfinite(r_mag) & (r_mag >= mlo) & (r_mag < mhi)
        pair_decomp["by_r_mag"][label] = classify_photoz_blend_pairs(
            z1_u[mm], z2_u[mm],
            pairs.dom_unrec_sep_arcsec[mm], pairs.dom_unrec_flux_ratio[mm],
            pairs.dom_unrec_pa_rad[mm], e1[mm], e2[mm], w[mm],
        )
    # Matched separation & flux-ratio control for physical vs projection pair-axis alignment
    for tag, s_lo, s_hi in [("sep_0p5_1p0", 0.5, 1.0), ("sep_1p0_1p5", 1.0, 1.5), ("sep_1p5_2p0", 1.5, 2.0)]:
        ms = good_pz & (pairs.dom_unrec_sep_arcsec >= s_lo) & (pairs.dom_unrec_sep_arcsec < s_hi) & (pairs.dom_unrec_flux_ratio >= 0.25)
        pair_decomp["matched_sep_fr_alignment"][tag] = classify_photoz_blend_pairs(
            z1_u[ms], z2_u[ms],
            pairs.dom_unrec_sep_arcsec[ms], pairs.dom_unrec_flux_ratio[ms],
            pairs.dom_unrec_pa_rad[ms], e1[ms], e2[ms], w[ms],
        )

    # Strictly blind single-object PSF leakage alpha: isolated vs physical pairs vs chance projections
    dz_all = np.where(good_pz, np.abs(z1_u - z2_u) / (1.0 + np.maximum(z1_u, 0.0)), np.nan)
    is_iso = tomo14 & m_all & (pairs.n_unrec_005 == 0)
    is_phys = good_pz & (dz_all < 0.05)
    is_proj = good_pz & (dz_all > 0.15)
    est_iso = estimate_single_object_psf_leakage(e1[is_iso], e2[is_iso], p1[is_iso], p2[is_iso], w[is_iso], tiles[is_iso])
    est_phys = estimate_single_object_psf_leakage(e1[is_phys], e2[is_phys], p1[is_phys], p2[is_phys], w[is_phys], tiles[is_phys])
    est_proj = estimate_single_object_psf_leakage(e1[is_proj], e2[is_proj], p1[is_proj], p2[is_proj], w[is_proj], tiles[is_proj])
    psf_leakage = {
        "iso": {"n": est_iso.n, "alpha": est_iso.alpha, "alpha_err": est_iso.alpha_err, "sigma_e_w": est_iso.sigma_e_w},
        "phys_same_z": {"n": est_phys.n, "alpha": est_phys.alpha, "alpha_err": est_phys.alpha_err, "sigma_e_w": est_phys.sigma_e_w},
        "proj_diff_z": {"n": est_proj.n, "alpha": est_proj.alpha, "alpha_err": est_proj.alpha_err, "sigma_e_w": est_proj.sigma_e_w},
        "phys_minus_iso": paired_psf_leakage_difference(e1, e2, p1, p2, w, is_phys, is_iso, tiles),
        "proj_minus_iso": paired_psf_leakage_difference(e1, e2, p1, p2, w, is_proj, is_iso, tiles),
    }

    # 4. Untruncated Euclid DR1 Wide North (VIS < 25.0, 46.1 deg^2, ZERO Q1) f_unrec(S1..S4)
    print("[Burst 9] Running depth-complete Euclid DR1 Wide North (VIS < 25.0, 46.1 deg^2) blend census...", flush=True)
    dr1_wide_vis25 = run_dr1_wide_vis25_census(n_workers=n_workers)

    # 5. Export compact empirical DR1 pair & morphology samples for Stage 2 GalSim sims
    rng = np.random.default_rng(9001)
    npz_dict: dict[str, np.ndarray] = dict(narc_draws)
    hlr_c = np.where(u05_gg, morph_e.hlr_circ_arcsec[c_idx], np.nan)
    eabs_c = np.where(u05_gg, morph_e.e_abs[c_idx], np.nan)
    nvis_c = np.where(u05_gg, morph_e.sersic_n[c_idx], np.nan)
    snr_u = cal["SNR"].astype(np.float64)

    for b in [1, 2, 3, 4]:
        bm_gal = (tomo == b) & is_gal_prim & np.isfinite(snr_u) & (snr_u > 5.0)
        idx_g = np.flatnonzero(bm_gal)
        take_g = rng.choice(idx_g, size=min(4000, len(idx_g)), replace=len(idx_g) < 4000)
        npz_dict[f"dr1_S{b}_hlr"] = hlr_u[take_g].astype(np.float32)
        npz_dict[f"dr1_S{b}_n"] = nvis_u[take_g].astype(np.float32)
        npz_dict[f"dr1_S{b}_e"] = eabs_u[take_g].astype(np.float32)
        npz_dict[f"dr1_S{b}_snr"] = snr_u[take_g].astype(np.float32)

        for ptag, pmask in [
            ("phys", is_phys & (tomo == b)),
            ("proj", is_proj & (tomo == b)),
            ("all", good_pz & (tomo == b)),
        ]:
            ok_p = pmask & np.isfinite(hlr_u) & np.isfinite(hlr_c) & np.isfinite(nvis_u) & np.isfinite(nvis_c) & np.isfinite(eabs_u) & np.isfinite(eabs_c) & np.isfinite(snr_u) & (snr_u > 5.0)
            idx_p = np.flatnonzero(ok_p)
            take_p = rng.choice(idx_p, size=min(2500, len(idx_p)), replace=len(idx_p) < 2500)
            npz_dict[f"pair_S{b}_{ptag}_sep"] = pairs.dom_unrec_sep_arcsec[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_fr"] = pairs.dom_unrec_flux_ratio[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_hlr1"] = hlr_u[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_hlr2"] = hlr_c[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_n1"] = nvis_u[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_n2"] = nvis_c[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_e1"] = eabs_u[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_e2"] = eabs_c[take_p].astype(np.float32)
            npz_dict[f"pair_S{b}_{ptag}_snr1"] = snr_u[take_p].astype(np.float32)

    np.savez_compressed(OUT_NPZ, **npz_dict)

    # Also save north_h225 f_unrec summary per bin for completeness
    north_h225_f_unrec: dict[str, Any] = {}
    for label, bmask in [("S1_S4", tomo14)] + [(f"S{b}", tomo == b) for b in [1, 2, 3, 4]]:
        mm = bmask & m_all
        ws = w[mm]
        wsum = float(np.sum(ws))
        u05 = pairs.n_unrec_005[mm] > 0
        u05_gg = u05 & (pairs.primary_cls[mm] == 0) & (pairs.dom_unrec_cls[mm] == 0)
        u05_gs = u05 & (pairs.primary_cls[mm] == 0) & (pairs.dom_unrec_cls[mm] == 1)
        north_h225_f_unrec[label] = {
            "n_matched": int(mm.sum()),
            "f_unrec_005_w": float(np.sum(ws[u05]) / wsum),
            "f_unrec_005_gg_w": float(np.sum(ws[u05_gg]) / wsum),
            "f_unrec_005_gs_w": float(np.sum(ws[u05_gs]) / wsum),
        }

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst9_dr1_morphology_and_pairs.py",
            "blinding_guard": "STRICTLY_BLIND_SINGLE_OBJECT_ONLY",
            "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
            "dr1_north_h225_dir": DR1_NORTH_H225_DIR,
            "dr1_north_h225_area_deg2": area_deg2,
            "dr1_wide_vis25_files": DR1_WIDE_VIS25_FILES,
            "n_dr1_h225_sources": int(len(ra_e)),
            "n_unions_in_dr1_h225": int(len(cal["RA"])),
            "n_matched_h225": int(m_all.sum()),
            "elapsed_sec": float(time.time() - t0),
        },
        "dr1_morphology": dr1_morph,
        "narcissus_population_baseline": narc_pop_summary,
        "dr1_north_h225_f_unrec": north_h225_f_unrec,
        "dr1_wide_vis25_census": dr1_wide_vis25,
        "photoz_pair_decomp": pair_decomp,
        "psf_leakage_by_pair_type": psf_leakage,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Burst 9 Stage 1] Wrote {OUT_JSON} and {OUT_NPZ} in {time.time()-t0:.1f}s", flush=True)
    s14 = dr1_morph["S1_S4_all"]
    ns14 = narc_pop_summary["all_r_18_24p5_h225"]
    pd14 = pair_decomp["S1_S4"]
    print(
        f"  DR1 S1-S4 morph: sigma_e={s14['sigma_e_w']:.4f} (narc={ns14['sigma_e_w']:.4f}), "
        f"med r50={s14['hlr_circ_med_w']:.3f}\" (narc={ns14['hlr_circ_med_w']:.3f}\"), "
        f"med n_VIS={s14['sersic_n_med_w']:.2f} (narc={ns14['sersic_n_med_w']:.2f}), "
        f"disk/comp/bulge={100*s14['f_disk_lt1p5_w']:.1f}/{100*s14['f_composite_1p5_2p5_w']:.1f}/{100*s14['f_bulge_ge2p5_w']:.1f}%",
        flush=True,
    )
    print(
        f"  DR1 S1-S4 pairs (n={pd14['n_pairs']}): phys(<0.05)={100*pd14['f_phys_w']:.1f}%, "
        f"mid(0.05-0.15)={100*pd14['f_mid_w']:.1f}%, proj(>0.15)={100*pd14['f_proj_w']:.1f}%",
        flush=True,
    )
    print(
        f"  DR1 Wide VIS<25 f_unrec(>0.05): "
        + ", ".join(f"S{b}={100*dr1_wide_vis25['by_bin'][f'S{b}']['f_unrec_005_w']:.2f}%" for b in [1, 2, 3, 4]),
        flush=True,
    )


if __name__ == "__main__":
    main()
