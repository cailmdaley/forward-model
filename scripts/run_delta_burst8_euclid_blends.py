#!/usr/bin/env python3
"""Curiosity Delta Burst 8: Euclid Q1 (0.16") x UNIONS v2.0.0 (0.7") Unrecognized-Blend
Forensics in EDF-N and narcissus Image-Sim Delta m_blend Forecast.

STRICT HARD BLINDING WALL:
- Single-object morphology (T/T_PSF, sigma_e, SNR), cross-match counts, centroid pull,
  single-object star-galaxy PSF leakage alpha (e vs e_PSF regression), and mock GalSim
  image simulations ONLY.
- ZERO galaxy-galaxy E-mode shear auto-spectra (xi_pm, E_n, C_ell^EE) or cosmology.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.euclid_blends import (
    classify_euclid_sources,
    estimate_single_object_psf_leakage,
    find_unrecognized_blends,
    paired_psf_leakage_difference,
    poisson_blend_expectation,
    radec_to_unit_xyz,
    simulate_blend_shear_bias,
    summarize_blend_stratum,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
EUCLID_PATH = "/project/6001537/cmurray/sharp_seeing_sg_sep/data/euclid_q1_edfn.parquet"
BALROG_PATH = "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
OUT_JSON = OUT_DIR / "burst8_euclid_q1_blend_forensics.json"
OUT_NPZ = OUT_DIR / "burst8_euclid_q1_blend_distributions.npz"


def load_unions_edfn_arrow(
    cat_name: str,
    columns: list[str],
    ra_bounds: tuple[float, float],
    dec_bounds: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Load UNIONS v2.0.0 parquet shards overlapping EDF-N using PyArrow (no pandas)."""
    vec = hp.ang2vec(269.73, 66.02, lonlat=True)
    pix5 = hp.query_disc(2**5, vec, np.radians(3.5), nest=True)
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
        m = (
            (ra >= ra_bounds[0])
            & (ra <= ra_bounds[1])
            & (dec >= dec_bounds[0])
            & (dec <= dec_bounds[1])
        )
        if not np.any(m):
            continue
        for c in columns:
            chunks[c].append(tbl[c].to_numpy(zero_copy_only=False)[m])
    return {c: np.concatenate(chunks[c]) if chunks[c] else np.array([]) for c in columns}


def _sim_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker for parallel GalSim 90-deg CRN blend simulation."""
    (
        tag,
        regime,
        sep,
        fr,
        hlr1,
        hlr2,
        snr1,
        psf_fwhm,
        psf_e1,
        seed,
    ) = args
    res = simulate_blend_shear_bias(
        sep,
        fr,
        regime=regime,
        hlr_primary_arcsec=hlr1,
        hlr_secondary_arcsec=hlr2,
        snr_primary=snr1,
        psf_fwhm_arcsec=psf_fwhm,
        psf_e1=psf_e1,
        seed=seed,
    )
    return {
        "tag": tag,
        "regime": res.regime,
        "n_pairs_requested": res.n_pairs_requested,
        "n_pairs_measured": res.n_pairs_measured,
        "pass_rate": res.pass_rate,
        "m_blend": res.m_blend,
        "m_blend_err": res.m_blend_err,
        "m_iso": res.m_iso,
        "m_iso_err": res.m_iso_err,
        "delta_m": res.delta_m,
        "delta_m_err": res.delta_m_err,
        "mean_sigma_e_blend": res.mean_sigma_e_blend,
        "mean_sigma_e_iso": res.mean_sigma_e_iso,
        "mean_size_ratio_blend": res.mean_size_ratio_blend,
        "mean_size_ratio_iso": res.mean_size_ratio_iso,
        "alpha_psf_blend": res.alpha_psf_blend,
        "alpha_psf_iso": res.alpha_psf_iso,
    }


def sample_narcissus_population_poisson_baseline(
    area_deg2: float = 1.0,
    vis_mag_limit: float = 25.0,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Sample a synthetic Poisson sky using narcissus.population for direct comparison."""
    import jax
    from narcissus import population

    params = population.default_params()
    bands = ("Euclid-VIS", "cfht_megacam-r")
    tables = population.sed_tables(bands)
    key = jax.random.PRNGKey(seed)
    pop = population.sample_population(
        params, tables, area=area_deg2, key=key, mag_limit=vis_mag_limit, band="Euclid-VIS"
    )

    vis_idx = 0
    r_idx = 1

    # Fluxes in population are in nanomaggies: m = 22.5 - 2.5 log10(f)
    flux_vis = np.asarray(pop.flux[:, vis_idx], dtype=np.float64)
    flux_r = np.asarray(pop.flux[:, r_idx], dtype=np.float64)
    obj_type = np.asarray(pop.object_type, dtype=np.int8)  # 0=gal, 1=star, 2=quasar
    mag_vis = 22.5 - 2.5 * np.log10(np.clip(flux_vis, 1e-12, None))
    mag_r = 22.5 - 2.5 * np.log10(np.clip(flux_r, 1e-12, None))

    keep = np.isfinite(mag_vis) & (mag_vis < vis_mag_limit) & (flux_vis > 0)
    flux_k = flux_vis[keep]
    mag_rk = mag_r[keep]
    type_k = obj_type[keep]

    # UNIONS-like WL primary selection proxy: galaxies with 18 < r < 24.5
    prim = (type_k == 0) & (mag_rk > 18.0) & (mag_rk < 24.5)
    area_arcsec2 = area_deg2 * 3600.0 * 3600.0
    pois = poisson_blend_expectation(
        flux_k[prim],
        flux_k,
        area_arcsec2=area_arcsec2,
        sep_min_arcsec=0.2,
        sep_max_arcsec=2.0,
        flux_ratio_thresholds=(0.05, 0.10, 0.25),
    )
    pois["band_used"] = "Euclid-VIS (primaries cfht_megacam-r < 24.5)"
    pois["area_deg2"] = float(area_deg2)
    pois["n_sources_below_lim"] = int(len(flux_k))
    pois["n_primaries"] = int(np.sum(prim))
    pois["star_fraction"] = float(np.mean(type_k == 1))
    pois["surface_density_per_arcmin2"] = float(len(flux_k) / (area_deg2 * 3600.0))
    return pois


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = min(8, os.cpu_count() or 4)
    print(f"[Burst 8] Starting EDF-N Euclid Q1 x UNIONS v2.0.0 blend forensics (workers={n_workers})", flush=True)

    # -------------------------------------------------------------------------
    # 1. Load Euclid Q1 VIS EDF-N truth catalogue (0.16" resolution)
    # -------------------------------------------------------------------------
    euc_cols = [
        "right_ascension",
        "declination",
        "point_like_prob",
        "point_like_flag",
        "extended_prob",
        "extended_flag",
        "spurious_flag",
        "fwhm",
        "semimajor_axis",
        "flux_detection_total",
        "flux_vis_2fwhm_aper",
    ]
    euc_tbl = pq.read_table(EUCLID_PATH, columns=euc_cols)
    euc_ra = euc_tbl["right_ascension"].to_numpy(zero_copy_only=False).astype(np.float64)
    euc_dec = euc_tbl["declination"].to_numpy(zero_copy_only=False).astype(np.float64)
    euc_flux = euc_tbl["flux_detection_total"].to_numpy(zero_copy_only=False).astype(np.float64)
    euc_fwhm = euc_tbl["fwhm"].to_numpy(zero_copy_only=False).astype(np.float64)
    euc_cls = classify_euclid_sources(
        euc_tbl["point_like_prob"].to_numpy(zero_copy_only=False),
        euc_tbl["extended_prob"].to_numpy(zero_copy_only=False),
        euc_tbl["point_like_flag"].to_numpy(zero_copy_only=False),
        euc_tbl["extended_flag"].to_numpy(zero_copy_only=False),
        euc_tbl["spurious_flag"].to_numpy(zero_copy_only=False),
    )
    euc_vis_mag = 23.9 - 2.5 * np.log10(np.clip(np.where(np.isfinite(euc_flux), euc_flux, 1e-6), 1e-6, None))
    del euc_tbl

    # Interior Euclid Q1 coverage mask (nside=256, pix_counts >= 50)
    nside_cov = 256
    euc_hpix = hp.ang2pix(nside_cov, euc_ra, euc_dec, lonlat=True)
    pix_counts = np.bincount(euc_hpix, minlength=hp.nside2npix(nside_cov))
    euc_cov_mask = pix_counts >= 50
    area_deg2 = float(euc_cov_mask.sum() * hp.nside2pixarea(nside_cov, degrees=True))
    area_arcsec2 = area_deg2 * 3600.0 * 3600.0

    # Strict interior mask (all 8 HEALPix neighbors also covered) for edge-effect sanity check
    euc_valid = (euc_cls >= 0) & np.isfinite(euc_flux) & (euc_flux > 0) & euc_cov_mask[euc_hpix]
    ra_bounds = (float(np.min(euc_ra)), float(np.max(euc_ra)))
    dec_bounds = (float(np.min(euc_dec)), float(np.max(euc_dec)))
    print(
        f"[Burst 8] Euclid Q1 EDF-N: {len(euc_ra):,} total, {euc_valid.sum():,} valid in interior "
        f"{area_deg2:.2f} deg^2 ({euc_valid.sum() / (area_deg2 * 3600.0):.2f} src/arcmin^2) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 2. Load UNIONS v2.0.0 calibrated + comprehensive in EDF-N
    # -------------------------------------------------------------------------
    cal_cols = [
        "RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF",
        "SIZE_RATIO", "SNR", "N_EPOCH", "TOM_BIN_ID", "TILE_ID", "NUMBER",
    ]
    cal = load_unions_edfn_arrow("calibrated", cal_cols, ra_bounds, dec_bounds)
    c_hpix = hp.ang2pix(nside_cov, cal["RA"], cal["Dec"], lonlat=True)
    in_cov = euc_cov_mask[c_hpix]
    cal = {k: v[in_cov] for k, v in cal.items()}

    comp_cols = ["XWIN_WORLD", "YWIN_WORLD", "TILE_ID", "NUMBER", "MAG_AUTO", "NGMIX_T_PSF_RECONV_NOSHEAR", "FLAGS"]
    comp = load_unions_edfn_arrow("comprehensive", comp_cols, ra_bounds, dec_bounds)
    comp_hpix = hp.ang2pix(nside_cov, comp["XWIN_WORLD"], comp["YWIN_WORLD"], lonlat=True)
    comp_in = euc_cov_mask[comp_hpix]
    comp = {k: v[comp_in] for k, v in comp.items()}

    # Join MAG_AUTO and NGMIX_T_PSF_RECONV_NOSHEAR onto calibrated via composite key (TILE_ID, NUMBER)
    # Build vectorized int64 hash key using tile index + NUMBER
    uniq_tiles, comp_tidx = np.unique(comp["TILE_ID"], return_inverse=True)
    comp_keys = comp_tidx.astype(np.int64) * 10_000_000 + comp["NUMBER"].astype(np.int64)
    order = np.argsort(comp_keys)
    comp_keys_s = comp_keys[order]
    comp_mag_s = comp["MAG_AUTO"][order]
    comp_tpsf_s = comp["NGMIX_T_PSF_RECONV_NOSHEAR"][order]

    # Map cal TILE_ID to uniq_tiles
    cal_tidx = np.searchsorted(uniq_tiles, cal["TILE_ID"])
    t_ok = (cal_tidx < len(uniq_tiles)) & (uniq_tiles[np.minimum(cal_tidx, len(uniq_tiles) - 1)] == cal["TILE_ID"])
    cal_keys = np.where(t_ok, cal_tidx.astype(np.int64) * 10_000_000 + cal["NUMBER"].astype(np.int64), -1)
    pos = np.searchsorted(comp_keys_s, cal_keys)
    hit = t_ok & (pos < len(comp_keys_s)) & (comp_keys_s[np.minimum(pos, len(comp_keys_s) - 1)] == cal_keys)

    cal["MAG_AUTO"] = np.where(hit, comp_mag_s[np.minimum(pos, len(comp_keys_s) - 1)], np.nan)
    cal["T_PSF"] = np.where(hit, comp_tpsf_s[np.minimum(pos, len(comp_keys_s) - 1)], np.nan)
    cal["seeing"] = 2.355 * np.sqrt(np.clip(cal["T_PSF"], 0.0, None) / 2.0)

    n_cal = len(cal["RA"])
    print(
        f"[Burst 8] Loaded {n_cal:,} UNIONS calibrated galaxies (MAG_AUTO join {100*hit.mean():.2f}%) "
        f"and {len(comp['XWIN_WORLD']):,} comprehensive detections in {time.time()-t0:.1f}s",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 3. Unrecognized-Blend Census (0.2" < Delta theta < 2.0")
    # -------------------------------------------------------------------------
    census = find_unrecognized_blends(
        cal["RA"],
        cal["Dec"],
        euc_ra,
        euc_dec,
        euc_flux,
        euc_cls,
        ra_all_ground=comp["XWIN_WORLD"],
        dec_all_ground=comp["YWIN_WORLD"],
        primary_match_arcsec=0.5,
        sep_min_arcsec=0.2,
        sep_max_arcsec=2.0,
        deblend_radius_arcsec=0.7,
        self_match_arcsec=0.3,
        k_max=12,
        workers=n_workers,
    )
    print(
        f"[Burst 8] Cross-match complete: {census.matched.sum():,}/{n_cal:,} "
        f"({100*census.matched.mean():.2f}%) matched to Euclid Q1 in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Astrometry QA check (median dRA*cosDec, dDec, sep)
    m_all = census.matched
    pidx = census.primary_idx[m_all]
    dra_arcsec = (cal["RA"][m_all] - euc_ra[pidx]) * np.cos(np.radians(cal["Dec"][m_all])) * 3600.0
    ddec_arcsec = (cal["Dec"][m_all] - euc_dec[pidx]) * 3600.0
    astrometry_qa = {
        "n_unions_in_edfn": int(n_cal),
        "n_matched": int(m_all.sum()),
        "match_rate": float(m_all.mean()),
        "med_dra_cosdec_arcsec": float(np.median(dra_arcsec)),
        "med_ddec_arcsec": float(np.median(ddec_arcsec)),
        "med_sep_arcsec": float(np.median(census.primary_sep_arcsec[m_all])),
        "p95_sep_arcsec": float(np.percentile(census.primary_sep_arcsec[m_all], 95)),
        "match_rate_by_tomo": {
            f"S{b}": float(census.matched[cal["TOM_BIN_ID"] == b].mean()) for b in [1, 2, 3, 4]
        },
    }

    # Local galaxy density: number of valid Euclid sources within 30" of each UNIONS galaxy
    euc_valid_xyz = radec_to_unit_xyz(euc_ra[euc_valid], euc_dec[euc_valid])
    cal_xyz = radec_to_unit_xyz(cal["RA"], cal["Dec"])
    euc_valid_tree = cKDTree(euc_valid_xyz)
    cal_tree = cKDTree(cal_xyz)
    r30_chord = 2.0 * np.sin(0.5 * np.radians(30.0 / 3600.0))
    # Fast count via query_ball_point returning length
    local_counts_30 = np.fromiter(
        (len(x) for x in euc_valid_tree.query_ball_point(cal_xyz, r=r30_chord, workers=n_workers)),
        dtype=np.int32,
        count=n_cal,
    )
    local_density_arcmin2 = local_counts_30 / (np.pi * (0.5**2))  # 30" radius = 0.5 arcmin
    print(
        f"[Burst 8] Local 30\" Euclid density computed: median={np.median(local_density_arcmin2):.1f} src/arcmin^2 "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Summarize blend fractions across all required strata
    w = cal["w_des"].astype(np.float64)
    tomo = cal["TOM_BIN_ID"]
    tomo14 = (tomo >= 1) & (tomo <= 4)

    census_summary: dict[str, Any] = {
        "overall_all": summarize_blend_stratum(np.ones(n_cal, dtype=bool), w, census),
        "tomo_S1_S4_combined": summarize_blend_stratum(tomo14, w, census),
        "by_tomo_bin": {
            f"S{b}": summarize_blend_stratum(tomo == b, w, census) for b in [1, 2, 3, 4]
        },
        "unbinned_bin0": summarize_blend_stratum(tomo == 0, w, census),
        "by_mag_r": {},
        "by_snr": {},
        "by_size_ratio": {},
        "by_local_density_quintile": {},
    }

    for a, b in [(18.0, 21.0), (21.0, 22.0), (22.0, 23.0), (23.0, 24.0), (24.0, 25.0)]:
        census_summary["by_mag_r"][f"{a:.0f}-{b:.0f}"] = summarize_blend_stratum(
            tomo14 & (cal["MAG_AUTO"] >= a) & (cal["MAG_AUTO"] < b), w, census
        )
    for a, b in [(10, 15), (15, 25), (25, 50), (50, 100), (100, 500)]:
        census_summary["by_snr"][f"{a}-{b}"] = summarize_blend_stratum(
            tomo14 & (cal["SNR"] >= a) & (cal["SNR"] < b), w, census
        )
    for a, b in [(0.707, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 9.0)]:
        census_summary["by_size_ratio"][f"{a:.2f}-{b:.2f}"] = summarize_blend_stratum(
            tomo14 & (cal["SIZE_RATIO"] >= a) & (cal["SIZE_RATIO"] < b), w, census
        )
    q_edges = np.quantile(local_density_arcmin2[tomo14 & m_all], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for qi in range(5):
        lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
        qm = tomo14 & (local_density_arcmin2 >= lo) & (local_density_arcmin2 <= hi if qi == 4 else local_density_arcmin2 < hi)
        s = summarize_blend_stratum(qm, w, census)
        s["density_range_arcmin2"] = [lo, hi]
        census_summary["by_local_density_quintile"][f"Q{qi+1}"] = s

    for b in [1, 2, 3, 4]:
        r = census_summary["by_tomo_bin"][f"S{b}"]
        print(
            f"  S{b}: n={r['n']:6d} | f_unrec(>0.05)={100*r['f_unrec_005_w']:.2f}% "
            f"(>0.10={100*r['f_unrec_010_w']:.2f}%, >0.25={100*r['f_unrec_025_w']:.2f}%) | "
            f"f_raw(>0.05)={100*r['f_raw_005_w']:.2f}% | gal-star(>0.05)={100*r['f_unrec_005_galstar_w']:.2f}% | "
            f"pull={r['med_centroid_pull_005_arcsec']:+.3f}\"",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 4. Poisson Baseline, Small-Scale Clustering Excess 1 + w(theta),
    #    narcissus.population Mock & Real 18-tile Balrog Comparison
    # -------------------------------------------------------------------------
    print("\n[Burst 8] Computing Poisson baseline, 1+w(theta), narcissus.population, and Balrog comparison...", flush=True)
    euc_valid_flux = euc_flux[euc_valid]

    poisson_by_tomo: dict[str, Any] = {}
    for label, mask in [("S1_S4", tomo14)] + [(f"S{b}", tomo == b) for b in [1, 2, 3, 4]]:
        mm = mask & m_all
        p = poisson_blend_expectation(
            census.primary_flux[mm],
            euc_valid_flux,
            area_arcsec2=area_arcsec2,
            sep_min_arcsec=0.2,
            sep_max_arcsec=2.0,
            flux_ratio_thresholds=(0.05, 0.10, 0.25),
            primary_weights=w[mm],
        )
        # Compare against raw close-pair fraction (since Poisson predicts ALL neighbors in 0.2-2.0")
        st = census_summary["tomo_S1_S4_combined"] if label == "S1_S4" else census_summary["by_tomo_bin"][label]
        for thr_tag in ["005", "010", "025"]:
            f_raw = st[f"f_raw_{thr_tag}_w"]
            f_unrec = st[f"f_unrec_{thr_tag}_w"]
            f_pois = p[f"f_poisson_{thr_tag}_w"]
            p[f"clustering_excess_ratio_raw_{thr_tag}"] = float(f_raw / f_pois) if f_pois > 0 else np.nan
            p[f"clustering_excess_ratio_unrec_{thr_tag}"] = float(f_unrec / f_pois) if f_pois > 0 else np.nan
            # Physical fraction of unrecognized blends attributable to excess clustering (same-z)
            # f_unrec = f_same_z + f_diff_z; since f_raw = (1 + w_bar) f_pois, fraction from excess is w_bar / (1 + w_bar)
            excess_frac = max(0.0, 1.0 - f_pois / max(f_raw, 1e-9))
            p[f"same_z_clustering_fraction_{thr_tag}"] = float(excess_frac)
        poisson_by_tomo[label] = p

    # Radial profile of 1 + w(theta) on 0.2" - 2.0" (using dominant raw companion for S1-S4)
    sep_edges = np.array([0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0])
    radial_profile = []
    mm14 = tomo14 & m_all
    for i_s in range(len(sep_edges) - 1):
        s_lo, s_hi = float(sep_edges[i_s]), float(sep_edges[i_s + 1])
        p_ann = poisson_blend_expectation(
            census.primary_flux[mm14],
            euc_valid_flux,
            area_arcsec2=area_arcsec2,
            sep_min_arcsec=s_lo,
            sep_max_arcsec=s_hi,
            flux_ratio_thresholds=(0.05, 0.10, 0.25),
            primary_weights=w[mm14],
        )
        # Observed fraction with dominant raw/unrec companion in [s_lo, s_hi)
        w14 = w[mm14]
        w14_sum = float(np.sum(w14))
        in_raw05 = (census.dom_raw_flux_ratio[mm14] > 0.05) & (census.dom_raw_sep_arcsec[mm14] >= s_lo) & (census.dom_raw_sep_arcsec[mm14] < s_hi)
        in_unrec05 = (census.dom_unrec_flux_ratio[mm14] > 0.05) & (census.dom_unrec_sep_arcsec[mm14] >= s_lo) & (census.dom_unrec_sep_arcsec[mm14] < s_hi)
        in_raw10 = (census.dom_raw_flux_ratio[mm14] > 0.10) & (census.dom_raw_sep_arcsec[mm14] >= s_lo) & (census.dom_raw_sep_arcsec[mm14] < s_hi)
        in_unrec10 = (census.dom_unrec_flux_ratio[mm14] > 0.10) & (census.dom_unrec_sep_arcsec[mm14] >= s_lo) & (census.dom_unrec_sep_arcsec[mm14] < s_hi)
        f_r05 = float(np.sum(w14[in_raw05]) / w14_sum)
        f_u05 = float(np.sum(w14[in_unrec05]) / w14_sum)
        f_r10 = float(np.sum(w14[in_raw10]) / w14_sum)
        f_u10 = float(np.sum(w14[in_unrec10]) / w14_sum)
        radial_profile.append({
            "sep_lo": s_lo,
            "sep_hi": s_hi,
            "sep_mid": 0.5 * (s_lo + s_hi),
            "f_raw_005": f_r05,
            "f_unrec_005": f_u05,
            "f_poisson_005": p_ann["f_poisson_005_w"],
            "one_plus_w_005": float(f_r05 / max(p_ann["f_poisson_005_w"], 1e-9)),
            "f_raw_010": f_r10,
            "f_unrec_010": f_u10,
            "f_poisson_010": p_ann["f_poisson_010_w"],
            "one_plus_w_010": float(f_r10 / max(p_ann["f_poisson_010_w"], 1e-9)),
        })

    # narcissus.population synthetic Poisson mock comparison
    narcissus_pop_poisson = sample_narcissus_population_poisson_baseline(area_deg2=2.0, vis_mag_limit=25.0)

    # Real 18-tile MegaCam Balrog comparison (r3_w2_real_megacam_balrog_18tiles.parquet)
    bal_tbl = pq.read_table(
        BALROG_PATH,
        columns=["arm", "d1_arcsec", "flux_ratio_1", "mc_1p_flags", "mc_1p_snr", "mc_1p_Tratio", "uberseg_frac"],
    )
    b_arm = bal_tbl["arm"].to_numpy(zero_copy_only=False)
    b_ok = (
        (b_arm == "real_balrog_uberseg")
        & (bal_tbl["mc_1p_flags"].to_numpy(zero_copy_only=False) == 0)
        & (bal_tbl["mc_1p_snr"].to_numpy(zero_copy_only=False) > 10.0)
        & (bal_tbl["mc_1p_Tratio"].to_numpy(zero_copy_only=False) > 0.707)
    )
    b_d1 = bal_tbl["d1_arcsec"].to_numpy(zero_copy_only=False)[b_ok]
    b_fr1 = bal_tbl["flux_ratio_1"].to_numpy(zero_copy_only=False)[b_ok]
    balrog_comparison = {
        "n_wl_selected": int(np.sum(b_ok)),
        "f_blend_005": float(np.mean((b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.05))),
        "f_blend_010": float(np.mean((b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.10))),
        "f_blend_025": float(np.mean((b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.25))),
        "med_sep_005_arcsec": float(np.median(b_d1[(b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.05)])),
        "med_fr_005": float(np.median(b_fr1[(b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.05)])),
    }
    print(
        f"  S1-S4 real raw(>0.05)={100*census_summary['tomo_S1_S4_combined']['f_raw_005_w']:.2f}%, "
        f"unrec(>0.05)={100*census_summary['tomo_S1_S4_combined']['f_unrec_005_w']:.2f}% vs "
        f"EDF-N Poisson={100*poisson_by_tomo['S1_S4']['f_poisson_005_w']:.2f}% "
        f"(1+w={poisson_by_tomo['S1_S4']['clustering_excess_ratio_raw_005']:.2f}x) | "
        f"narcissus.pop Poisson={100*narcissus_pop_poisson['f_poisson_005_unw']:.2f}% | "
        f"18-tile Balrog={100*balrog_comparison['f_blend_005']:.2f}%",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 5. Strictly Blind Single-Object Morphology & PSF Leakage (alpha_blend vs alpha_iso)
    # -------------------------------------------------------------------------
    print("\n[Burst 8] Measuring strictly blind morphology & single-object PSF leakage alpha...", flush=True)
    e1 = cal["e1"].astype(np.float64)
    e2 = cal["e2"].astype(np.float64)
    p1 = cal["e1_PSF"].astype(np.float64)
    p2 = cal["e2_PSF"].astype(np.float64)
    tiles = cal["TILE_ID"]

    is_iso = m_all & (census.n_unrec_005 == 0) & (census.n_raw_005 == 0)
    is_u05 = m_all & (census.n_unrec_005 > 0)
    is_u10 = m_all & (census.n_unrec_010 > 0)
    is_u25 = m_all & (census.n_unrec_025 > 0)
    is_u05_gg = is_u05 & (census.dom_unrec_cls == 0)
    is_u05_gs = is_u05 & (census.dom_unrec_cls == 1)

    def _morph_and_leakage(mask: np.ndarray) -> dict[str, Any]:
        est = estimate_single_object_psf_leakage(e1[mask], e2[mask], p1[mask], p2[mask], w[mask], tiles[mask])
        if est.n == 0:
            return {"n": 0}
        return {
            "n": est.n,
            "w_sum": est.w_sum,
            "alpha1": est.alpha1,
            "alpha2": est.alpha2,
            "alpha": est.alpha,
            "alpha_err": est.alpha_err,
            "c1": est.c1,
            "c2": est.c2,
            "sigma_e_w": est.sigma_e_w,
            "sigma_e_unw": est.sigma_e_unw,
            "med_size_ratio": float(np.nanmedian(cal["SIZE_RATIO"][mask])),
            "mean_size_ratio_w": float(np.sum(w[mask] * cal["SIZE_RATIO"][mask]) / est.w_sum),
            "med_snr": float(np.nanmedian(cal["SNR"][mask])),
            "med_w_des": float(np.nanmedian(w[mask])),
            "n_patches": est.n_patches,
        }

    morph_leakage: dict[str, Any] = {
        "S1_S4_iso": _morph_and_leakage(tomo14 & is_iso),
        "S1_S4_unrec_005": _morph_and_leakage(tomo14 & is_u05),
        "S1_S4_unrec_010": _morph_and_leakage(tomo14 & is_u10),
        "S1_S4_unrec_025": _morph_and_leakage(tomo14 & is_u25),
        "S1_S4_unrec_005_galgal": _morph_and_leakage(tomo14 & is_u05_gg),
        "S1_S4_unrec_005_galstar": _morph_and_leakage(tomo14 & is_u05_gs),
        "S1_S4_paired_diff_005_vs_iso": paired_psf_leakage_difference(
            e1, e2, p1, p2, w, tomo14 & is_u05, tomo14 & is_iso, tiles
        ),
        "S1_S4_paired_diff_010_vs_iso": paired_psf_leakage_difference(
            e1, e2, p1, p2, w, tomo14 & is_u10, tomo14 & is_iso, tiles
        ),
        "S1_S4_paired_diff_galstar_vs_iso": paired_psf_leakage_difference(
            e1, e2, p1, p2, w, tomo14 & is_u05_gs, tomo14 & is_iso, tiles
        ),
        "by_tomo_bin": {},
        "by_mag_r_all_cal": {},
    }

    for b in [1, 2, 3, 4]:
        mb = tomo == b
        morph_leakage["by_tomo_bin"][f"S{b}"] = {
            "iso": _morph_and_leakage(mb & is_iso),
            "unrec_005": _morph_and_leakage(mb & is_u05),
            "unrec_010": _morph_and_leakage(mb & is_u10),
            "paired_diff_005_vs_iso": paired_psf_leakage_difference(
                e1, e2, p1, p2, w, mb & is_u05, mb & is_iso, tiles
            ),
        }

    # Test faint-end r > 24 PSF leakage on ALL calibrated galaxies (including unbinned where r > 24 lives!)
    for a, b in [(18.0, 22.0), (22.0, 23.0), (23.0, 24.0), (24.0, 25.5)]:
        mmag = (cal["MAG_AUTO"] >= a) & (cal["MAG_AUTO"] < b)
        morph_leakage["by_mag_r_all_cal"][f"{a:.0f}-{b:.1f}"] = {
            "all": _morph_and_leakage(mmag & m_all),
            "iso": _morph_and_leakage(mmag & is_iso),
            "unrec_005": _morph_and_leakage(mmag & is_u05),
            "unrec_010": _morph_and_leakage(mmag & is_u10),
            "paired_diff_005_vs_iso": paired_psf_leakage_difference(
                e1, e2, p1, p2, w, mmag & is_u05, mmag & is_iso, tiles
            ),
            "f_unrec_005_w": summarize_blend_stratum(mmag, w, census).get("f_unrec_005_w", np.nan),
        }

    print(
        f"  S1-S4 iso: sigma_e={morph_leakage['S1_S4_iso']['sigma_e_w']:.4f}, "
        f"med(T/T_PSF)={morph_leakage['S1_S4_iso']['med_size_ratio']:.3f}, "
        f"alpha={morph_leakage['S1_S4_iso']['alpha']:+.4f} +/- {morph_leakage['S1_S4_iso']['alpha_err']:.4f}",
        flush=True,
    )
    print(
        f"  S1-S4 unrec(>0.05): sigma_e={morph_leakage['S1_S4_unrec_005']['sigma_e_w']:.4f}, "
        f"med(T/T_PSF)={morph_leakage['S1_S4_unrec_005']['med_size_ratio']:.3f}, "
        f"alpha={morph_leakage['S1_S4_unrec_005']['alpha']:+.4f} +/- {morph_leakage['S1_S4_unrec_005']['alpha_err']:.4f} "
        f"(Delta alpha={morph_leakage['S1_S4_paired_diff_005_vs_iso']['delta_alpha']:+.4f} +/- "
        f"{morph_leakage['S1_S4_paired_diff_005_vs_iso']['delta_alpha_err']:.4f}, "
        f"z={morph_leakage['S1_S4_paired_diff_005_vs_iso']['z_score']:+.2f}sigma)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 6. narcissus 90-deg CRN GalSim Image-Sim Delta m_blend Forecast (S1-S4)
    # -------------------------------------------------------------------------
    print("\n[Burst 8] Running 90-deg CRN GalSim image simulations for S1-S4...", flush=True)
    rng = np.random.default_rng(20261215)
    n_sim_per_bin = 1200  # 1200 pairs x 4 stamps x 2 (blend+iso) = 9,600 stamps per (bin, regime)
    sim_tasks = []

    # Median PSF FWHM in EDF-N
    med_seeing = float(np.nanmedian(cal["seeing"][tomo14]))
    if not np.isfinite(med_seeing) or med_seeing < 0.4 or med_seeing > 1.2:
        med_seeing = 0.70

    for b in [1, 2, 3, 4]:
        mb = (tomo == b) & is_u05
        # Sample empirical (sep, fr, SNR, hlr1) with w_des importance weights
        idx_pool = np.flatnonzero(mb)
        w_pool = w[idx_pool]
        p_pool = w_pool / np.sum(w_pool)
        draw = rng.choice(idx_pool, size=n_sim_per_bin, replace=True, p=p_pool)

        sep_draw = census.dom_unrec_sep_arcsec[draw]
        fr_draw = np.clip(census.dom_unrec_flux_ratio[draw], 0.05, 1.0)
        snr_draw = np.clip(cal["SNR"][draw], 10.0, 200.0)
        # Approximate primary HLR from SIZE_RATIO and seeing: T_PSF = 2*(FWHM/2.355)^2, hlr ~ sqrt(T_gal / 2)
        t_psf_ref = 2.0 * (med_seeing / 2.355) ** 2
        hlr1_draw = np.clip(np.sqrt(0.5 * cal["SIZE_RATIO"][draw] * t_psf_ref), 0.22, 0.85)
        # Companion HLR scales mildly with sqrt(flux_ratio)
        hlr2_draw = np.clip(hlr1_draw * np.power(fr_draw, 0.25), 0.15, 0.65)

        for r_idx, regime in enumerate(["same_z", "diff_z", "gal_star"]):
            n_use = n_sim_per_bin if regime != "gal_star" else 600
            sim_tasks.append((
                f"S{b}_{regime}",
                regime,
                sep_draw[:n_use],
                fr_draw[:n_use],
                hlr1_draw[:n_use],
                hlr2_draw[:n_use],
                snr_draw[:n_use],
                med_seeing,
                0.0,
                1000 * b + 100 * r_idx + 7,
            ))

    # Add a PSF-ellipticity leakage mechanism simulation (e1_PSF = 0.03) on S1-S4 empirical blends
    idx_14 = np.flatnonzero(tomo14 & is_u05)
    p_14 = w[idx_14] / np.sum(w[idx_14])
    draw_14 = rng.choice(idx_14, size=800, replace=True, p=p_14)
    t_psf_ref = 2.0 * (med_seeing / 2.355) ** 2
    hlr1_14 = np.clip(np.sqrt(0.5 * cal["SIZE_RATIO"][draw_14] * t_psf_ref), 0.22, 0.85)
    fr_14 = np.clip(census.dom_unrec_flux_ratio[draw_14], 0.05, 1.0)
    hlr2_14 = np.clip(hlr1_14 * np.power(fr_14, 0.25), 0.15, 0.65)
    snr_14 = np.clip(cal["SNR"][draw_14], 10.0, 200.0)
    for r_idx, regime in enumerate(["diff_z", "gal_star"]):
        sim_tasks.append((
            f"psf_leak_{regime}",
            regime,
            census.dom_unrec_sep_arcsec[draw_14],
            fr_14,
            hlr1_14,
            hlr2_14,
            snr_14,
            med_seeing,
            0.03,
            9000 + r_idx,
        ))

    sim_results_raw: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_sim_worker, sim_tasks):
            sim_results_raw[res["tag"]] = res
            print(
                f"  Sim {res['tag']:18s}: n={res['n_pairs_measured']:4d}/{res['n_pairs_requested']:4d} "
                f"m_iso={res['m_iso']:+.4f}, m_blend={res['m_blend']:+.4f}, "
                f"Delta_m={res['delta_m']:+.4f} +/- {res['delta_m_err']:.4f}",
                flush=True,
            )

    # Combine per-blend Delta_m with empirical f_blend(S_i) and clustering/Poisson split
    # Net population shift:
    #   Delta m_pop(S_i) = f_galgal * [ f_same_z * Delta_m(same_z) + (1 - f_same_z) * Delta_m(diff_z) ]
    #                    + f_galstar * Delta_m(gal_star)
    # Also compute bounding cases: 100% same_z and 100% diff_z for gal-gal pairs!
    dm_forecast: dict[str, Any] = {}
    for b in [1, 2, 3, 4]:
        sb = f"S{b}"
        st = census_summary["by_tomo_bin"][sb]
        po = poisson_by_tomo[sb]
        f_tot = st["f_unrec_005_w"]
        f_gs = st["f_unrec_005_galstar_w"]
        f_gg = max(f_tot - f_gs, 0.0)
        f_same_frac = po["same_z_clustering_fraction_005"]

        dm_sz = sim_results_raw[f"{sb}_same_z"]["delta_m"]
        dm_sz_err = sim_results_raw[f"{sb}_same_z"]["delta_m_err"]
        dm_dz = sim_results_raw[f"{sb}_diff_z"]["delta_m"]
        dm_dz_err = sim_results_raw[f"{sb}_diff_z"]["delta_m_err"]
        dm_gs = sim_results_raw[f"{sb}_gal_star"]["delta_m"]
        dm_gs_err = sim_results_raw[f"{sb}_gal_star"]["delta_m_err"]

        net_fid = f_gg * (f_same_frac * dm_sz + (1.0 - f_same_frac) * dm_dz) + f_gs * dm_gs
        net_fid_err = float(
            np.sqrt(
                (f_gg * f_same_frac * dm_sz_err) ** 2
                + (f_gg * (1.0 - f_same_frac) * dm_dz_err) ** 2
                + (f_gs * dm_gs_err) ** 2
            )
        )
        net_all_diffz = f_gg * dm_dz + f_gs * dm_gs
        net_all_samez = f_gg * dm_sz + f_gs * dm_gs
        # Poisson-only (what uncorrelated Balrog injections capture!)
        f_pois_005 = po["f_poisson_005_w"]
        # Scale unrecognized fraction by Poisson/Raw ratio to get Poisson-only unrecognized blend rate
        f_unrec_pois = f_tot * (1.0 - f_same_frac)
        net_poisson_only = max(f_unrec_pois - f_gs, 0.0) * dm_dz + f_gs * dm_gs

        dm_forecast[sb] = {
            "f_unrec_005_w": float(f_tot),
            "f_unrec_005_galgal_w": float(f_gg),
            "f_unrec_005_galstar_w": float(f_gs),
            "same_z_clustering_fraction": float(f_same_frac),
            "per_blend_delta_m_same_z": float(dm_sz),
            "per_blend_delta_m_same_z_err": float(dm_sz_err),
            "per_blend_delta_m_diff_z": float(dm_dz),
            "per_blend_delta_m_diff_z_err": float(dm_dz_err),
            "per_blend_delta_m_gal_star": float(dm_gs),
            "per_blend_delta_m_gal_star_err": float(dm_gs_err),
            "net_delta_m_fiducial": float(net_fid),
            "net_delta_m_fiducial_err": float(net_fid_err),
            "net_delta_m_all_diff_z": float(net_all_diffz),
            "net_delta_m_all_same_z": float(net_all_samez),
            "net_delta_m_poisson_balrog_only": float(net_poisson_only),
            "missing_clustered_blend_delta_m": float(net_fid - net_poisson_only),
        }
        print(
            f"  Forecast {sb}: net Delta_m_blend (fid) = {1e3*net_fid:+.2f} +/- {1e3*net_fid_err:.2f} e-3 "
            f"[all-same-z: {1e3*net_all_samez:+.2f}, all-diff-z: {1e3*net_all_diffz:+.2f}, "
            f"Poisson-Balrog-only: {1e3*net_poisson_only:+.2f}]",
            flush=True,
        )

    # Save compact distribution arrays for plotting
    mm14_u05 = tomo14 & is_u05
    np.savez_compressed(
        OUT_NPZ,
        tomo_bin=tomo[mm14_u05].astype(np.int8),
        w_des=w[mm14_u05].astype(np.float32),
        dom_unrec_sep=census.dom_unrec_sep_arcsec[mm14_u05].astype(np.float32),
        dom_unrec_fr=census.dom_unrec_flux_ratio[mm14_u05].astype(np.float32),
        dom_unrec_cls=census.dom_unrec_cls[mm14_u05].astype(np.int8),
        centroid_pull=census.centroid_pull_proj_arcsec[mm14_u05].astype(np.float32),
        balrog_d1=b_d1[(b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.05)].astype(np.float32),
        balrog_fr1=b_fr1[(b_d1 > 0.2) & (b_d1 < 2.0) & (b_fr1 > 0.05)].astype(np.float32),
    )

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst8_euclid_blends.py",
            "blinding_guard": "STRICTLY_BLIND_SINGLE_OBJECT_AND_MOCK_SIMS_ONLY",
            "euclid_path": EUCLID_PATH,
            "unions_base": V2_BASE,
            "edfn_area_deg2": area_deg2,
            "med_seeing_arcsec": med_seeing,
            "elapsed_sec": float(time.time() - t0),
        },
        "astrometry_qa": astrometry_qa,
        "census": census_summary,
        "poisson_and_clustering": {
            "by_tomo": poisson_by_tomo,
            "radial_profile_S1_S4": radial_profile,
            "narcissus_population_poisson": narcissus_pop_poisson,
            "real_18tile_balrog": balrog_comparison,
        },
        "morphology_and_psf_leakage": morph_leakage,
        "image_sim_raw": sim_results_raw,
        "delta_m_blend_forecast": dm_forecast,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Burst 8] Wrote {OUT_JSON} and {OUT_NPZ} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
