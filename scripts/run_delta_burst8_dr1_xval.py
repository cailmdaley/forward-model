#!/usr/bin/env python3
"""Curiosity Delta Burst 8: Euclid DR1 Wide North (north_h225, H < 22.5, 12.1M sources)
cross-validation of Q1 EDF-N unrecognized blends, direct photo-z same-z vs diff-z pair
decomposition, and strictly blind PSF leakage alpha_blend vs alpha_iso.

STRICT HARD BLINDING WALL:
- Single-object morphology (T/T_PSF, sigma_e, SNR), cross-match counts, centroid pull,
  Euclid DR1 photo-z pair differences, and single-object star-galaxy PSF leakage alpha ONLY.
- ZERO galaxy-galaxy E-mode shear auto-spectra (xi_pm, E_n, C_ell^EE) or cosmology.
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

from narcissus.euclid_blends import (
    classify_euclid_sources,
    estimate_single_object_psf_leakage,
    find_unrecognized_blends,
    paired_psf_leakage_difference,
    poisson_blend_expectation,
    summarize_blend_stratum,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DR1_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst8_euclid_dr1_xval.json")


def load_dr1_north_subset(max_files: int = 12) -> dict[str, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225) FITS tiles."""
    files = sorted(glob.glob(f"{DR1_DIR}/dr1_*.fits"))[:max_files]
    cols = [
        "m_right_ascension",
        "m_declination",
        "pz_flux_vis_unif",
        "pz_flux_h_unif",
        "pz_phz_median",
        "pz_phz_flags",
        "m_point_like_prob",
        "m_extended_prob",
        "m_extended_flag",
        "m_spurious_flag",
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
    # Find all Norder=5 nested pixels that contain at least one covered nside=256 pixel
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


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    print(f"[Burst 8 DR1] Loading Euclid DR1 Wide North (north_h225, H<22.5)...", flush=True)

    dr1 = load_dr1_north_subset(max_files=12)
    ra_e = dr1["m_right_ascension"]
    dec_e = dr1["m_declination"]
    # Use VIS flux where positive, else fallback to H flux only for non-VIS? Better: require positive VIS flux!
    flux_vis = dr1["pz_flux_vis_unif"].astype(np.float64)
    phz = dr1["pz_phz_median"].astype(np.float64)
    phz_flag = dr1["pz_phz_flags"].astype(np.int32)
    cls_e = classify_euclid_sources(
        dr1["m_point_like_prob"],
        dr1["m_extended_prob"],
        np.zeros_like(dr1["m_extended_flag"]),  # DR1 table has point_like_prob + extended_flag
        dr1["m_extended_flag"],
        dr1["m_spurious_flag"],
    )

    nside_cov = 256
    e_hpix = hp.ang2pix(nside_cov, ra_e, dec_e, lonlat=True)
    pix_counts = np.bincount(e_hpix, minlength=hp.nside2npix(nside_cov))
    cov_mask = pix_counts >= 50
    area_deg2 = float(cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))
    area_arcsec2 = area_deg2 * 3600.0 * 3600.0

    valid_e = (cls_e >= 0) & np.isfinite(flux_vis) & (flux_vis > 0.0) & cov_mask[e_hpix]
    print(
        f"[Burst 8 DR1] Loaded {len(ra_e):,} DR1 sources ({valid_e.sum():,} valid VIS>0 in "
        f"{area_deg2:.1f} deg^2, {valid_e.sum()/(area_deg2*3600):.2f} src/arcmin^2) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Load UNIONS v2.0.0 calibrated + comprehensive in DR1 Wide North overlap
    cal_cols = ["RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF", "SIZE_RATIO", "SNR", "TOM_BIN_ID", "TILE_ID", "NUMBER"]
    cal = load_unions_in_healpix_mask("calibrated", cal_cols, cov_mask)
    comp_cols = ["XWIN_WORLD", "YWIN_WORLD"]
    comp = load_unions_in_healpix_mask("comprehensive", comp_cols, cov_mask)
    n_cal = len(cal["RA"])
    print(
        f"[Burst 8 DR1] Loaded {n_cal:,} UNIONS calibrated galaxies & {len(comp['XWIN_WORLD']):,} comprehensive "
        f"detections in DR1 Wide North overlap in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Run unrecognized-blend census on DR1 Wide North (H < 22.5)
    census = find_unrecognized_blends(
        cal["RA"],
        cal["Dec"],
        ra_e,
        dec_e,
        flux_vis,
        cls_e,
        ra_all_ground=comp["XWIN_WORLD"],
        dec_all_ground=comp["YWIN_WORLD"],
        primary_match_arcsec=0.5,
        sep_min_arcsec=0.2,
        sep_max_arcsec=2.0,
        deblend_radius_arcsec=0.7,
        self_match_arcsec=0.3,
        k_max=10,
        workers=n_workers,
    )
    m_all = census.matched
    w = cal["w_des"].astype(np.float64)
    tomo = cal["TOM_BIN_ID"]
    tomo14 = (tomo >= 1) & (tomo <= 4)

    print(
        f"[Burst 8 DR1] Cross-match complete: {m_all.sum():,}/{n_cal:,} ({100*m_all.mean():.2f}%) "
        f"matched to DR1 (H<22.5) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Census + Poisson comparison on DR1
    dr1_census = {
        "tomo_S1_S4_combined": summarize_blend_stratum(tomo14, w, census),
        "by_tomo_bin": {f"S{b}": summarize_blend_stratum(tomo == b, w, census) for b in [1, 2, 3, 4]},
    }
    dr1_poisson = {}
    for label, mask in [("S1_S4", tomo14)] + [(f"S{b}", tomo == b) for b in [1, 2, 3, 4]]:
        mm = mask & m_all
        p = poisson_blend_expectation(
            census.primary_flux[mm],
            flux_vis[valid_e],
            area_arcsec2=area_arcsec2,
            sep_min_arcsec=0.2,
            sep_max_arcsec=2.0,
            flux_ratio_thresholds=(0.05, 0.10, 0.25),
            primary_weights=w[mm],
        )
        st = dr1_census["tomo_S1_S4_combined"] if label == "S1_S4" else dr1_census["by_tomo_bin"][label]
        p["clustering_excess_ratio_raw_005"] = float(st["f_raw_005_w"] / max(p["f_poisson_005_w"], 1e-9))
        p["same_z_clustering_fraction_005"] = float(max(0.0, 1.0 - p["f_poisson_005_w"] / max(st["f_raw_005_w"], 1e-9)))
        dr1_poisson[label] = p

    # Direct Euclid DR1 photo-z pair decomposition (|z_1 - z_2| / (1 + z_1) < 0.05 and < 0.10)
    # Find the exact companion index for each unrecognized galaxy-galaxy blend
    from scipy.spatial import cKDTree
    from narcissus.euclid_blends import radec_to_unit_xyz, chord_from_arcsec

    u05_gg = tomo14 & m_all & (census.n_unrec_005 > 0) & (census.primary_cls == 0) & (census.dom_unrec_cls == 0)
    u_rows = np.flatnonzero(u05_gg)
    # Query nearest DR1 neighbors around each blended primary to grab companion photo-z
    xyz_e_all = radec_to_unit_xyz(ra_e, dec_e)
    tree_e = cKDTree(xyz_e_all)
    p_idx_u = census.primary_idx[u_rows]
    # Find DR1 object at separation ~ dom_unrec_sep_arcsec from primary
    d_k, i_k = tree_e.query(xyz_e_all[p_idx_u], k=8, distance_upper_bound=chord_from_arcsec(2.05), workers=n_workers)
    dz_rel_list = []
    tomo_u_list = []
    w_u_list = []
    for j in range(len(u_rows)):
        p_id = p_idx_u[j]
        z1 = phz[p_id]
        if not np.isfinite(z1) or z1 <= 0.01 or phz_flag[p_id] != 0:
            continue
        target_fr = census.dom_unrec_flux_ratio[u_rows[j]]
        f1 = flux_vis[p_id]
        best_c = -1
        best_diff = 1e9
        for kk in range(8):
            cid = i_k[j, kk]
            if cid >= len(ra_e) or cid == p_id or not np.isfinite(d_k[j, kk]):
                continue
            fr_c = flux_vis[cid] / f1 if f1 > 0 else -1.0
            diff = abs(fr_c - target_fr)
            if diff < best_diff:
                best_diff = diff
                best_c = cid
        if best_c >= 0 and best_diff < 1e-3 and np.isfinite(phz[best_c]) and phz[best_c] > 0.01 and phz_flag[best_c] == 0:
            z2 = phz[best_c]
            dz_rel_list.append(abs(z1 - z2) / (1.0 + z1))
            tomo_u_list.append(tomo[u_rows[j]])
            w_u_list.append(w[u_rows[j]])

    dz_rel = np.asarray(dz_rel_list, dtype=np.float64)
    tomo_u = np.asarray(tomo_u_list, dtype=np.int32)
    w_u = np.asarray(w_u_list, dtype=np.float64)

    photoz_pair_decomp: dict[str, Any] = {}
    for label, mask in [("S1_S4", np.ones(len(dz_rel), dtype=bool))] + [(f"S{b}", tomo_u == b) for b in [1, 2, 3, 4]]:
        if not np.any(mask):
            photoz_pair_decomp[label] = {"n_pairs_with_phz": 0}
            continue
        dz_s = dz_rel[mask]
        ws = w_u[mask]
        wsum = float(np.sum(ws))
        photoz_pair_decomp[label] = {
            "n_pairs_with_phz": int(len(dz_s)),
            "f_same_z_005_w": float(np.sum(ws[dz_s < 0.05]) / wsum),
            "f_same_z_010_w": float(np.sum(ws[dz_s < 0.10]) / wsum),
            "f_same_z_015_w": float(np.sum(ws[dz_s < 0.15]) / wsum),
            "med_dz_over_1pz": float(np.median(dz_s)),
        }

    # Strictly blind single-object PSF leakage alpha on DR1 Wide North
    e1 = cal["e1"].astype(np.float64)
    e2 = cal["e2"].astype(np.float64)
    p1 = cal["e1_PSF"].astype(np.float64)
    p2 = cal["e2_PSF"].astype(np.float64)
    tiles = cal["TILE_ID"]
    is_iso = m_all & (census.n_unrec_005 == 0) & (census.n_raw_005 == 0)
    is_u05 = m_all & (census.n_unrec_005 > 0)

    est_iso = estimate_single_object_psf_leakage(
        e1[tomo14 & is_iso], e2[tomo14 & is_iso], p1[tomo14 & is_iso], p2[tomo14 & is_iso], w[tomo14 & is_iso], tiles[tomo14 & is_iso]
    )
    est_bl = estimate_single_object_psf_leakage(
        e1[tomo14 & is_u05], e2[tomo14 & is_u05], p1[tomo14 & is_u05], p2[tomo14 & is_u05], w[tomo14 & is_u05], tiles[tomo14 & is_u05]
    )
    pdiff = paired_psf_leakage_difference(e1, e2, p1, p2, w, tomo14 & is_u05, tomo14 & is_iso, tiles)

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst8_dr1_xval.py",
            "blinding_guard": "STRICTLY_BLIND_SINGLE_OBJECT_ONLY",
            "dr1_dir": DR1_DIR,
            "flux_cut": "H < 22.5 (flux_h_min = 3.63 uJy)",
            "dr1_area_deg2": area_deg2,
            "n_dr1_sources": int(len(ra_e)),
            "n_unions_in_dr1": int(n_cal),
            "n_matched": int(m_all.sum()),
            "match_rate": float(m_all.mean()),
            "elapsed_sec": float(time.time() - t0),
        },
        "census": dr1_census,
        "poisson_and_clustering": dr1_poisson,
        "direct_photoz_pair_decomp": photoz_pair_decomp,
        "psf_leakage_S1_S4": {
            "iso": {"n": est_iso.n, "alpha": est_iso.alpha, "alpha_err": est_iso.alpha_err, "sigma_e_w": est_iso.sigma_e_w},
            "unrec_005": {"n": est_bl.n, "alpha": est_bl.alpha, "alpha_err": est_bl.alpha_err, "sigma_e_w": est_bl.sigma_e_w},
            "paired_diff": pdiff,
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Burst 8 DR1] Wrote {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)
    print(
        f"  DR1 S1-S4: f_unrec(>0.05)={100*dr1_census['tomo_S1_S4_combined']['f_unrec_005_w']:.2f}%, "
        f"1+w={dr1_poisson['S1_S4']['clustering_excess_ratio_raw_005']:.2f}x, "
        f"direct photo-z same-z(<0.05/<0.10)={100*photoz_pair_decomp['S1_S4']['f_same_z_005_w']:.1f}%/"
        f"{100*photoz_pair_decomp['S1_S4']['f_same_z_010_w']:.1f}% (n={photoz_pair_decomp['S1_S4']['n_pairs_with_phz']}), "
        f"Delta_alpha={pdiff['delta_alpha']:+.4f}+/-{pdiff['delta_alpha_err']:.4f} ({pdiff['z_score']:+.2f}sigma)",
        flush=True,
    )


if __name__ == "__main__":
    main()
