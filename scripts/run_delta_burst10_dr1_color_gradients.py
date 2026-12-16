#!/usr/bin/env python3
"""Curiosity Delta Burst 10 (Stage 1): Euclid DR1-only (183.9 deg^2 north_h225, ZERO Q1!)
x UNIONS v2.0.0 bulge/disk radial color-gradient census across S1-S4.

STRICT HARD BLINDING WALL:
- Single-object photometry (UNIONS GAaP 0.7" & 1.0" u,g,r,i,z + Euclid DR1 VIS,Y,J,H),
  single-object DR1 VIS/NIR Sersic morphology, and point-source null controls ONLY.
- Does NOT load galaxy shear (e1, e2) at all.
- ZERO real galaxy-galaxy E-mode shear auto-spectra (xi_pm, E_n, C_ell^EE) or cosmology.
- Strictly Euclid DR1 MER/VIS/NISP exclusively (NEVER Euclid Q1).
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
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.euclid_blends import arcsec_from_chord, chord_from_arcsec, radec_to_unit_xyz
from narcissus.euclid_dr1_morphology import dr1_sersic_to_intrinsic_morphology, sersic_n_to_bulge_fraction
from narcissus.euclid_dr1_selection_colorgrad import (
    estimate_gaap_aperture_dilution,
    fit_color_vs_bulge_fraction,
    summarize_color_gradient_stratum,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_color_gradients.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_cg_samples.npz")


def load_dr1_north_h225(max_files: int = 12) -> dict[str, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, 184 deg^2) photometry & VIS/NIR morphology."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))[:max_files]
    cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_extended_flag",
        "m_spurious_flag",
        "pz_flux_vis_unif",
        "pz_flux_y_unif",
        "pz_flux_j_unif",
        "pz_flux_h_unif",
        "pz_phz_median",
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


def join_comprehensive_by_tile_number(
    cal_tile: np.ndarray,
    cal_num: np.ndarray,
    comp_tile: np.ndarray,
    comp_num: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-to-1 join indices from UNIONS calibrated onto comprehensive by (TILE_ID, NUMBER)."""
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
    comp_idx = np.where(exact, order[safe_pos], -1)
    return exact, comp_idx


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray) -> np.ndarray:
    m = mag.astype(np.float64)
    f = flag.astype(np.int32)
    e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & (f == 0)
    return np.where(ok, m - e, np.nan)


def _flux_to_ab_mag(flux: np.ndarray) -> np.ndarray:
    f = flux.astype(np.float64)
    ok = np.isfinite(f) & (f > 0.0)
    # Relative colors only (additive zero-point cancels in VIS - H, Y - H)
    return np.where(ok, -2.5 * np.log10(np.where(ok, f, 1.0)), np.nan)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print("[Burst 10 Stage 1] Loading Euclid DR1 Wide North (north_h225, 184 deg^2)...", flush=True)

    dr1 = load_dr1_north_h225(max_files=12)
    ra_e = dr1["m_right_ascension"]
    dec_e = dr1["m_declination"]
    good_dr1 = (dr1["m_spurious_flag"] == 0) & np.isfinite(ra_e) & np.isfinite(dec_e)
    morph_e = dr1_sersic_to_intrinsic_morphology(
        dr1["mo_sersic_sersic_vis_radius"],
        dr1["mo_sersic_sersic_vis_axis_ratio"],
        dr1["mo_sersic_sersic_vis_index"],
        flux_radius_pix=dr1["mo_flux_radius"],
    )

    nside_cov = 256
    e_hpix = hp.ang2pix(nside_cov, ra_e, dec_e, lonlat=True)
    cov_mask = np.bincount(e_hpix, minlength=hp.nside2npix(nside_cov)) >= 50
    area_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))
    print(f"[Burst 10] DR1 loaded: {len(ra_e):,} sources over {area_deg2:.1f} deg^2 ({time.time()-t0:.1f}s)", flush=True)

    # STRICT BLINDING: do NOT load e1, e2 from calibrated!
    cal_cols = ["RA", "Dec", "w_des", "TOM_BIN_ID", "SNR", "SIZE_RATIO", "TILE_ID", "NUMBER"]
    cal = load_unions_in_healpix_mask("calibrated", cal_cols, cov_mask)

    comp_cols = [
        "XWIN_WORLD",
        "YWIN_WORLD",
        "TILE_ID",
        "NUMBER",
        "MAG_GAAP_0p7_g",
        "MAG_GAAP_1p0_g",
        "FLAG_GAAP_0p7_g",
        "FLAG_GAAP_1p0_g",
        "MAG_GAAP_0p7_r",
        "MAG_GAAP_1p0_r",
        "FLAG_GAAP_0p7_r",
        "FLAG_GAAP_1p0_r",
        "MAG_GAAP_0p7_i",
        "MAG_GAAP_1p0_i",
        "FLAG_GAAP_0p7_i",
        "FLAG_GAAP_1p0_i",
        "MAG_GAAP_0p7_z",
        "MAG_GAAP_1p0_z",
        "FLAG_GAAP_0p7_z",
        "FLAG_GAAP_1p0_z",
        "EXTINCTION_g",
        "EXTINCTION_r",
        "EXTINCTION_i",
        "EXTINCTION_z",
    ]
    comp = load_unions_in_healpix_mask("comprehensive", comp_cols, cov_mask)
    print(f"[Burst 10] Loaded {len(cal['RA']):,} UNIONS cal & {len(comp['XWIN_WORLD']):,} comp ({time.time()-t0:.1f}s)", flush=True)

    # Exact join calibrated -> comprehensive
    has_comp, comp_idx = join_comprehensive_by_tile_number(
        cal["TILE_ID"], cal["NUMBER"], comp["TILE_ID"], comp["NUMBER"]
    )
    print(f"[Burst 10] Exact cal->comp join rate: {100*has_comp.mean():.2f}%", flush=True)

    # Cross-match UNIONS calibrated -> Euclid DR1 (0.5" radius, nearest non-spurious source)
    valid_e_idx = np.flatnonzero(good_dr1)
    xyz_e = radec_to_unit_xyz(ra_e[valid_e_idx], dec_e[valid_e_idx])
    tree_e = cKDTree(xyz_e)
    xyz_cal = radec_to_unit_xyz(cal["RA"], cal["Dec"])
    d_c, i_c = tree_e.query(xyz_cal, k=1, distance_upper_bound=chord_from_arcsec(0.5), workers=n_workers)
    matched_e = i_c < len(valid_e_idx)
    e_idx = np.where(matched_e, valid_e_idx[np.minimum(i_c, len(valid_e_idx) - 1)], -1)
    print(f"[Burst 10] UNIONS cal -> DR1 match rate: {100*matched_e.mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)

    # Extinction-corrected GAaP 0.7" and 1.0" magnitudes on calibrated galaxies
    safe_ci = np.maximum(comp_idx, 0)
    g07 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_0p7_g"][safe_ci], comp["FLAG_GAAP_0p7_g"][safe_ci], comp["EXTINCTION_g"][safe_ci]), np.nan)
    g10 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_1p0_g"][safe_ci], comp["FLAG_GAAP_1p0_g"][safe_ci], comp["EXTINCTION_g"][safe_ci]), np.nan)
    r07 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_0p7_r"][safe_ci], comp["FLAG_GAAP_0p7_r"][safe_ci], comp["EXTINCTION_r"][safe_ci]), np.nan)
    r10 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_1p0_r"][safe_ci], comp["FLAG_GAAP_1p0_r"][safe_ci], comp["EXTINCTION_r"][safe_ci]), np.nan)
    i07 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_0p7_i"][safe_ci], comp["FLAG_GAAP_0p7_i"][safe_ci], comp["EXTINCTION_i"][safe_ci]), np.nan)
    i10 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_1p0_i"][safe_ci], comp["FLAG_GAAP_1p0_i"][safe_ci], comp["EXTINCTION_i"][safe_ci]), np.nan)
    z07 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_0p7_z"][safe_ci], comp["FLAG_GAAP_0p7_z"][safe_ci], comp["EXTINCTION_z"][safe_ci]), np.nan)
    z10 = np.where(has_comp, _clean_mag(comp["MAG_GAAP_1p0_z"][safe_ci], comp["FLAG_GAAP_1p0_z"][safe_ci], comp["EXTINCTION_z"][safe_ci]), np.nan)

    # Integrated (1.0" GAaP) colors and radial aperture color gradients (0.7" core minus 1.0" outer)
    gr = g10 - r10
    ri = r10 - i10
    gi = g10 - i10
    d_gr = (g07 - r07) - (g10 - r10)
    d_ri = (r07 - i07) - (r10 - i10)
    d_gi = (g07 - i07) - (g10 - i10)
    d_iz = (i07 - z07) - (i10 - z10)

    # Euclid DR1 colors & VIS/NIR morphology for matched calibrated galaxies
    safe_ei = np.maximum(e_idx, 0)
    m_vis = np.where(matched_e, _flux_to_ab_mag(dr1["pz_flux_vis_unif"][safe_ei]), np.nan)
    m_y = np.where(matched_e, _flux_to_ab_mag(dr1["pz_flux_y_unif"][safe_ei]), np.nan)
    m_h = np.where(matched_e, _flux_to_ab_mag(dr1["pz_flux_h_unif"][safe_ei]), np.nan)
    vis_h = m_vis - m_h
    y_h = m_y - m_h
    n_vis = np.where(matched_e, morph_e.sersic_n[safe_ei], np.nan)
    n_nir = np.where(matched_e, dr1["mo_sersic_sersic_nir_index"][safe_ei].astype(np.float64), np.nan)
    hlr = np.where(matched_e, morph_e.hlr_circ_arcsec[safe_ei], np.nan)
    e_abs = np.where(matched_e, morph_e.e_abs[safe_ei], np.nan)
    is_gal_e = matched_e & (dr1["m_point_like_prob"][safe_ei] < 0.2)

    # Point-source / star null control from DR1 confirmed stars matched to UNIONS comprehensive
    print("[Burst 10] Running Euclid DR1 point-source (star) GAaP 0.7\"-1.0\" null control...", flush=True)
    star_dr1 = good_dr1 & (dr1["m_point_like_prob"] > 0.90)
    star_idx = np.flatnonzero(star_dr1)
    xyz_comp = radec_to_unit_xyz(comp["XWIN_WORLD"], comp["YWIN_WORLD"])
    tree_comp = cKDTree(xyz_comp)
    xyz_star = radec_to_unit_xyz(ra_e[star_idx], dec_e[star_idx])
    _, si_c = tree_comp.query(xyz_star, k=1, distance_upper_bound=chord_from_arcsec(0.5), workers=n_workers)
    sm = si_c < len(comp["XWIN_WORLD"])
    sci = si_c[sm]
    sg07 = _clean_mag(comp["MAG_GAAP_0p7_g"][sci], comp["FLAG_GAAP_0p7_g"][sci], comp["EXTINCTION_g"][sci])
    sg10 = _clean_mag(comp["MAG_GAAP_1p0_g"][sci], comp["FLAG_GAAP_1p0_g"][sci], comp["EXTINCTION_g"][sci])
    sr07 = _clean_mag(comp["MAG_GAAP_0p7_r"][sci], comp["FLAG_GAAP_0p7_r"][sci], comp["EXTINCTION_r"][sci])
    sr10 = _clean_mag(comp["MAG_GAAP_1p0_r"][sci], comp["FLAG_GAAP_1p0_r"][sci], comp["EXTINCTION_r"][sci])
    si07 = _clean_mag(comp["MAG_GAAP_0p7_i"][sci], comp["FLAG_GAAP_0p7_i"][sci], comp["EXTINCTION_i"][sci])
    si10 = _clean_mag(comp["MAG_GAAP_1p0_i"][sci], comp["FLAG_GAAP_1p0_i"][sci], comp["EXTINCTION_i"][sci])
    sz07 = _clean_mag(comp["MAG_GAAP_0p7_z"][sci], comp["FLAG_GAAP_0p7_z"][sci], comp["EXTINCTION_z"][sci])
    sz10 = _clean_mag(comp["MAG_GAAP_1p0_z"][sci], comp["FLAG_GAAP_1p0_z"][sci], comp["EXTINCTION_z"][sci])

    star_null = summarize_color_gradient_stratum(
        np.ones(len(sci), dtype=bool),
        g_minus_r=sg10 - sr10,
        r_minus_i=sr10 - si10,
        g_minus_i=sg10 - si10,
        d_gr_07_10=(sg07 - sr07) - (sg10 - sr10),
        d_ri_07_10=(sr07 - si07) - (sr10 - si10),
        d_gi_07_10=(sg07 - si07) - (sg10 - si10),
        d_iz_07_10=(si07 - sz07) - (si10 - sz10),
    )
    star_d_gr = star_null.get("d_gr_07_10", {}).get("mean_w", 0.0)
    star_d_ri = star_null.get("d_ri_07_10", {}).get("mean_w", 0.0)
    star_d_gi = star_null.get("d_gi_07_10", {}).get("mean_w", 0.0)
    star_d_iz = star_null.get("d_iz_07_10", {}).get("mean_w", 0.0)
    star_gr_med = star_null.get("g_minus_r", {}).get("med_w", 0.65)
    print(
        f"[Burst 10] Star null (n={len(sci):,}): star med(g-r)={star_gr_med:.3f}, "
        f"d(g-r)={star_d_gr:+.5f}, d(r-i)={star_d_ri:+.5f}, d(g-i)={star_d_gi:+.5f}",
        flush=True,
    )

    # Summarize across S1-S4 and by DR1 VIS Sersic morphology
    tomo = cal["TOM_BIN_ID"]
    w = cal["w_des"].astype(np.float64)
    snr = cal["SNR"].astype(np.float64)
    sr = cal["SIZE_RATIO"].astype(np.float64)

    by_bin: dict[str, Any] = {}
    samples_npz: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(20261215)

    for label, bmask in [("S1_S4", (tomo >= 1) & (tomo <= 4))] + [(f"S{b}", tomo == b) for b in [1, 2, 3, 4]]:
        m_all = bmask & is_gal_e & has_comp
        m_disk = m_all & np.isfinite(n_vis) & (n_vis < 1.5)
        m_comp = m_all & np.isfinite(n_vis) & (n_vis >= 1.5) & (n_vis < 2.5)
        m_bulge = m_all & np.isfinite(n_vis) & (n_vis >= 2.5)

        summ_all = summarize_color_gradient_stratum(
            m_all, weights=w, g_minus_r=gr, r_minus_i=ri, g_minus_i=gi,
            vis_minus_h=vis_h, y_minus_h=y_h,
            d_gr_07_10=d_gr - star_d_gr, d_ri_07_10=d_ri - star_d_ri,
            d_gi_07_10=d_gi - star_d_gi, d_iz_07_10=d_iz - star_d_iz,
            n_vis=n_vis, n_nir=n_nir,
        )
        summ_raw = summarize_color_gradient_stratum(
            m_all, weights=w, d_gr_07_10=d_gr, d_ri_07_10=d_ri, d_gi_07_10=d_gi, d_iz_07_10=d_iz
        )
        summ_morph = {}
        for mtag, mm in [("disk_lt1p5", m_disk), ("comp_1p5_2p5", m_comp), ("bulge_ge2p5", m_bulge)]:
            summ_morph[mtag] = summarize_color_gradient_stratum(
                mm, weights=w, g_minus_r=gr, r_minus_i=ri, g_minus_i=gi,
                vis_minus_h=vis_h,
                d_gr_07_10=d_gr - star_d_gr, d_ri_07_10=d_ri - star_d_ri, d_gi_07_10=d_gi - star_d_gi,
                n_vis=n_vis, n_nir=n_nir,
            )

        # Bulge-fraction vs color regression
        reg_gr = fit_color_vs_bulge_fraction(n_vis[m_all], gr[m_all], w[m_all])
        reg_ri = fit_color_vs_bulge_fraction(n_vis[m_all], ri[m_all], w[m_all])
        reg_vh = fit_color_vs_bulge_fraction(n_vis[m_all], vis_h[m_all], w[m_all])

        # Calibrate internal delta(g-r)_BD from composite galaxies' GAaP 0.7"-1.0" aperture shift
        med_hlr_comp = float(np.nanmedian(hlr[m_comp])) if np.any(m_comp) else 0.55
        med_bt_comp = float(np.nanmedian(sersic_n_to_bulge_fraction(n_vis[m_comp]))) if np.any(m_comp) else 0.45
        k_ap_comp = estimate_gaap_aperture_dilution(med_hlr_comp, med_bt_comp)
        dgr_comp_obs = summ_morph["comp_1p5_2p5"].get("d_gr_07_10", {}).get("mean_w", np.nan)
        inferred_internal_dgr_bd = float(dgr_comp_obs / k_ap_comp) if (k_ap_comp > 1e-4 and np.isfinite(dgr_comp_obs)) else np.nan

        by_bin[label] = {
            "all_star_subtracted": summ_all,
            "all_raw_aperture": summ_raw,
            "by_morphology": summ_morph,
            "color_vs_bt_regression": {
                "g_minus_r": reg_gr,
                "r_minus_i": reg_ri,
                "vis_minus_h": reg_vh,
            },
            "aperture_dilution_calibration": {
                "med_hlr_composite_arcsec": med_hlr_comp,
                "med_bt_composite": med_bt_comp,
                "k_ap_dilution": k_ap_comp,
                "obs_d_gr_07_10_composite": dgr_comp_obs,
                "inferred_internal_delta_gr_bd": inferred_internal_dgr_bd,
            },
        }

        if label in ("S1", "S2", "S3", "S4"):
            ok_s = m_all & np.isfinite(hlr) & (hlr > 0.05) & np.isfinite(n_vis) & np.isfinite(e_abs) & np.isfinite(gr) & (gr > -0.5) & (gr < 2.5)
            idx_s = np.flatnonzero(ok_s)
            n_take = min(4000, len(idx_s))
            take = rng.choice(idx_s, size=n_take, replace=False) if len(idx_s) >= n_take else idx_s
            samples_npz[f"{label}_hlr"] = hlr[take].astype(np.float32)
            samples_npz[f"{label}_n_vis"] = n_vis[take].astype(np.float32)
            samples_npz[f"{label}_e_abs"] = e_abs[take].astype(np.float32)
            samples_npz[f"{label}_snr"] = snr[take].astype(np.float32)
            samples_npz[f"{label}_size_ratio"] = sr[take].astype(np.float32)
            samples_npz[f"{label}_gr"] = gr[take].astype(np.float32)
            samples_npz[f"{label}_ri"] = ri[take].astype(np.float32)
            samples_npz[f"{label}_vis_h"] = vis_h[take].astype(np.float32)
            samples_npz[f"{label}_d_gr"] = (d_gr[take] - star_d_gr).astype(np.float32)
            samples_npz[f"{label}_w"] = w[take].astype(np.float32)

        print(
            f"  [{label}] n={summ_all['n_total']:,}, g-r={summ_all['g_minus_r']['med_w']:.3f}, "
            f"d(g-r)_07-10={summ_all['d_gr_07_10']['mean_w']:+.4f}+/-{summ_all['d_gr_07_10']['se_w']:.4f}, "
            f"d(r-i)_07-10={summ_all['d_ri_07_10']['mean_w']:+.4f}, "
            f"dn(NIR-VIS)={summ_all['dn_nir_minus_vis']['med_w']:+.3f}, "
            f"pop_d(g-r)_BD={reg_gr.get('delta_c_bulge_minus_disk', np.nan):+.3f}, "
            f"int_d(g-r)_BD={inferred_internal_dgr_bd:+.3f}",
            flush=True,
        )

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst10_dr1_color_gradients.py",
            "blinding_guard": "STRICTLY_BLIND_SINGLE_OBJECT_PHOTOMETRY_AND_MORPHOLOGY_ONLY",
            "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
            "area_deg2": area_deg2,
            "n_dr1_sources": int(len(ra_e)),
            "n_unions_cal": int(len(cal["RA"])),
            "elapsed_sec": float(time.time() - t0),
        },
        "star_point_source_null": star_null,
        "by_bin": by_bin,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    np.savez_compressed(OUT_NPZ, **samples_npz)
    print(f"[Burst 10 Stage 1] Wrote {OUT_JSON} & {OUT_NPZ} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
