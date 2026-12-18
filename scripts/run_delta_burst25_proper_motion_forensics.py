#!/usr/bin/env python3
"""Curiosity Delta Burst 25 (Stage 1): 9-Year UNIONS Proper-Motion & Epoch-Mismatch Forensics.

Strictly Euclid DR1-only + PSF stars + static galaxy positions ONLY
(ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1).

Measures:
  1. Survey-wide 9-year UNIONS multi-epoch baseline map (16,872 exposures, 2017-2025)
     on HEALPix nside=128: N_exp, dt_span, sigma_t, t_mean, |t_mean - t_Euclid|.
  2. Multi-epoch UNIONS MegaCam self-pairs (dt >= 1.0 yr) across 1,846 HATS shards
     (~5,369 deg^2), DCR-subtracted (-18 mas/[mag*tan z]), measuring (mu_ra*, mu_dec)
     distributions vs r-mag, (g-r) color, and Galactic |b|, plus the Galactic
     solar-reflex / antapex proper-motion dipole (positive physics control) and
     exact coadd-level PM PSF smearing moments (dT_PM/T_PSF, dg_par, dg_cross).
  3. Euclid DR1 Wide North VIS (~2024.5) <-> UNIONS MegaCam (2017-2025) direct
     star proper-motion forensics AND static Euclid DR1 galaxy null control
     (positions only, zero real UNIONS galaxy shear), directly quantifying the
     per-tile star-minus-galaxy epoch-mismatch offset entering River 1 Wave 12
     decoupled genshear (Recipe B).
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

from narcissus.images.psf.proper_motion_forensics import (
    EUCLID_DR1_EPOCH_YR,
    MAUNAKEA_DCR_SLOPE_MAS,
    MEGACAM_PSF_MEDIAN_GR,
    SOLAR_APEX_HALO_GAL,
    SOLAR_APEX_THICK_DISK_GAL,
    SOLAR_APEX_THIN_DISK_GAL,
    compute_multiepoch_baseline_map,
    compute_pm_coadd_smearing_moments,
    dcr_displacement_arcsec,
    fit_proper_motion_dipole_3d,
    icrs_to_galactic_lb,
    mjd_to_julian_year,
    radec_to_unit_xyz,
    solar_antapex_tangent_projection,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
EXP_META_PATH = "/project/6001537/cmurray/holiday_watershed/delta/burst3b_megacam_exposure_psf_state.parquet"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_forensics.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_arrays.npz")

# Hard Blinding Wall: strictly star / PSF / position / photometry columns ONLY.
# ZERO real UNIONS galaxy shear / ellipticity / weight columns!
STAR_COLS = [
    "RA",
    "DEC",
    "HSM_G1_PSF",
    "HSM_G2_PSF",
    "HSM_T_PSF",
    "HSM_G1_STAR",
    "HSM_G2_STAR",
    "HSM_T_STAR",
    "HSM_FLAG_PSF",
    "HSM_FLAG_STAR",
    "MAG",
    "SNR",
    "ACCEPTED",
    "EXPOSURE",
]
COMP_POS_PHOT_COLS = [
    "XWIN_WORLD",
    "YWIN_WORLD",
    "MAG_GAAP_g",
    "MAG_GAAP_r",
    "FLAG_GAAP_g",
    "FLAG_GAAP_r",
    "EXTINCTION_g",
    "EXTINCTION_r",
]

N_JK = 20
NSIDE_MAP = 128

# Fork-shared globals
_EXP_META: dict[int, tuple[float, float, float]] = {}  # expnum -> (tan_z, par_q_rad, t_yr)
_DR1_STAR_TREE: cKDTree | None = None
_DR1_STAR_RA: np.ndarray | None = None
_DR1_STAR_DEC: np.ndarray | None = None
_DR1_STAR_TILE: np.ndarray | None = None
_DR1_STAR_VMAG: np.ndarray | None = None
_DR1_GAL_TREE: cKDTree | None = None
_DR1_GAL_RA: np.ndarray | None = None
_DR1_GAL_DEC: np.ndarray | None = None
_DR1_GAL_TILE: np.ndarray | None = None
_DR1_BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
_MAP_SIGMA_T: np.ndarray | None = None
_MAP_T_MEAN: np.ndarray | None = None


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _chord_from_arcsec(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _load_exposure_meta() -> tuple[dict[int, tuple[float, float, float]], np.ndarray, np.ndarray, np.ndarray]:
    """Load 16,872 UNIONS MegaCam exposure metadata rows."""
    t = pq.read_table(EXP_META_PATH, columns=["expnum", "mjd", "ra0", "dec0", "alt", "az", "airmass"])
    expnum = t["expnum"].to_numpy().astype(np.int64)
    mjd = t["mjd"].to_numpy().astype(np.float64)
    ra0 = t["ra0"].to_numpy().astype(np.float64)
    dec0 = t["dec0"].to_numpy().astype(np.float64)
    alt = np.deg2rad(t["alt"].to_numpy().astype(np.float64))
    az = np.deg2rad(t["az"].to_numpy().astype(np.float64))
    airmass = t["airmass"].to_numpy().astype(np.float64)
    dec0_rad = np.deg2rad(dec0)
    lat = np.deg2rad(19.8253)

    tan_z = np.where(np.isfinite(alt) & (alt > 0.1), 1.0 / np.tan(alt), np.sqrt(np.maximum(airmass**2 - 1.0, 0.0)))
    sin_q = -np.sin(az) * np.cos(lat) / np.maximum(np.cos(dec0_rad), 1.0e-6)
    cos_q = (np.sin(lat) - np.sin(dec0_rad) * np.sin(alt)) / np.maximum(np.cos(dec0_rad) * np.cos(alt), 1.0e-6)
    par_q = np.arctan2(sin_q, cos_q)
    t_yr = np.asarray(mjd_to_julian_year(mjd), dtype=np.float64)

    meta = {int(e): (float(tz), float(q), float(ty)) for e, tz, q, ty in zip(expnum, tan_z, par_q, t_yr)}
    return meta, ra0, dec0, mjd


def _load_euclid_dr1_stars_and_static_galaxies() -> dict[str, Any]:
    """Load Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1) isolated pure stars
    and isolated static galaxies (positions only).
    """
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/*.fits"))
    ras, decs, tiles, vmags, is_star_l, is_gal_l = [], [], [], [], [], []
    for fpath in files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            tile = np.asarray(d["m_tile_index"], dtype=np.int64)
            plp = np.asarray(d["m_point_like_prob"], dtype=np.float64)
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int32)
            det = np.asarray(d["m_det_quality_flag"], dtype=np.int32)
            f_vis = np.asarray(d["pz_flux_vis_unif"], dtype=np.float64)

            ok = np.isfinite(ra) & np.isfinite(dec)
            with np.errstate(divide="ignore", invalid="ignore"):
                vm = np.where(f_vis > 0.0, 23.9 - 2.5 * np.log10(f_vis), np.nan)
            clean = ok & (spur == 0) & (det == 0) & np.isfinite(plp)
            st = clean & (plp > 0.90)
            # Bright, isolated static Euclid DR1 galaxies (positions only) for crisp astrometric zero-point null
            gl = clean & (plp < 0.05) & np.isfinite(vm) & (vm > 18.0) & (vm < 22.5)

            ras.append(ra[ok])
            decs.append(dec[ok])
            tiles.append(tile[ok])
            vmags.append(vm[ok])
            is_star_l.append(st[ok])
            is_gal_l.append(gl[ok])

    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    tile_all = np.concatenate(tiles)
    vm_all = np.concatenate(vmags)
    st_all = np.concatenate(is_star_l)
    gl_all = np.concatenate(is_gal_l)

    xyz_all = radec_to_unit_xyz(ra_all, dec_all)
    tree_all = cKDTree(xyz_all)

    st_idx = np.flatnonzero(st_all)
    d2_s, _ = tree_all.query(xyz_all[st_idx], k=2)
    sel_s = st_idx[d2_s[:, 1] > _chord_from_arcsec(2.0)]

    # Subsample static galaxies (up to ~600k) for fast isolation + cross-matching
    gl_idx = np.flatnonzero(gl_all)
    if len(gl_idx) > 600_000:
        rng = np.random.default_rng(2525)
        gl_idx = np.sort(rng.choice(gl_idx, size=600_000, replace=False))
    d2_g, _ = tree_all.query(xyz_all[gl_idx], k=2)
    sel_g = gl_idx[d2_g[:, 1] > _chord_from_arcsec(2.5)]

    return {
        "star_tree": cKDTree(xyz_all[sel_s]),
        "star_ra": ra_all[sel_s],
        "star_dec": dec_all[sel_s],
        "star_tile": tile_all[sel_s],
        "star_vmag": vm_all[sel_s],
        "gal_tree": cKDTree(xyz_all[sel_g]),
        "gal_ra": ra_all[sel_g],
        "gal_dec": dec_all[sel_g],
        "gal_tile": tile_all[sel_g],
        "bounds": (float(ra_all[sel_s].min()), float(ra_all[sel_s].max()), float(dec_all[sel_s].min()), float(dec_all[sel_s].max())),
    }


def _process_shard(args: tuple[int, str]) -> dict[str, Any] | None:
    shard_idx, star_path = args
    t = pq.read_table(star_path, columns=STAR_COLS)
    if len(t) == 0:
        return None

    acc = t["ACCEPTED"].to_numpy() == 1
    f_star = t["HSM_FLAG_STAR"].to_numpy() == 0
    f_psf = t["HSM_FLAG_PSF"].to_numpy() == 0
    ra = t["RA"].to_numpy().astype(np.float64)
    dec = t["DEC"].to_numpy().astype(np.float64)
    mag = t["MAG"].to_numpy().astype(np.float64)
    snr = t["SNR"].to_numpy().astype(np.float64)
    exp = t["EXPOSURE"].to_numpy().astype(np.int64)
    g1_s = t["HSM_G1_STAR"].to_numpy().astype(np.float64)
    g2_s = t["HSM_G2_STAR"].to_numpy().astype(np.float64)
    t_s = t["HSM_T_STAR"].to_numpy().astype(np.float64)
    g1_p = t["HSM_G1_PSF"].to_numpy().astype(np.float64)
    g2_p = t["HSM_G2_PSF"].to_numpy().astype(np.float64)
    t_p = t["HSM_T_PSF"].to_numpy().astype(np.float64)

    ok = (
        acc
        & f_star
        & f_psf
        & np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(mag)
        & (t_p > 0.02)
        & (t_s > 0.02)
    )
    if not np.any(ok):
        return None

    ra = ra[ok]
    dec = dec[ok]
    mag = mag[ok]
    snr = snr[ok]
    exp = exp[ok]
    de1 = g1_s[ok] - g1_p[ok]
    de2 = g2_s[ok] - g2_p[ok]
    dt_rel = (t_s[ok] - t_p[ok]) / t_p[ok]

    # Map exposure metadata (tan_z, par_q, t_yr)
    n_det = len(ra)
    tan_z = np.full(n_det, np.nan, dtype=np.float64)
    par_q = np.full(n_det, np.nan, dtype=np.float64)
    t_yr = np.full(n_det, np.nan, dtype=np.float64)
    for i_e in np.unique(exp):
        m = _EXP_META.get(int(i_e))
        if m is not None:
            sel = exp == i_e
            tan_z[sel] = m[0]
            par_q[sel] = m[1]
            t_yr[sel] = m[2]

    has_meta = np.isfinite(t_yr) & np.isfinite(tan_z) & np.isfinite(par_q)
    if not np.any(has_meta):
        return None
    ra, dec, mag, snr, exp = ra[has_meta], dec[has_meta], mag[has_meta], snr[has_meta], exp[has_meta]
    tan_z, par_q, t_yr = tan_z[has_meta], par_q[has_meta], t_yr[has_meta]
    de1, de2, dt_rel = de1[has_meta], de2[has_meta], dt_rel[has_meta]
    n_det = len(ra)

    # Load comprehensive photometry/positions (strictly XWIN_WORLD, YWIN_WORLD, MAG_GAAP_g/r ONLY)
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    gr_col = np.full(n_det, np.nan, dtype=np.float64)
    comp_cra = comp_cdec = None
    if os.path.exists(comp_path):
        tc = pq.read_table(comp_path, columns=COMP_POS_PHOT_COLS)
        cra = tc["XWIN_WORLD"].to_numpy().astype(np.float64)
        cdec = tc["YWIN_WORLD"].to_numpy().astype(np.float64)
        mg = tc["MAG_GAAP_g"].to_numpy().astype(np.float64)
        mr = tc["MAG_GAAP_r"].to_numpy().astype(np.float64)
        fg = tc["FLAG_GAAP_g"].to_numpy().astype(np.float64)
        fr = tc["FLAG_GAAP_r"].to_numpy().astype(np.float64)
        eg = np.nan_to_num(tc["EXTINCTION_g"].to_numpy().astype(np.float64), nan=0.0)
        er = np.nan_to_num(tc["EXTINCTION_r"].to_numpy().astype(np.float64), nan=0.0)
        ok_c = np.isfinite(cra) & np.isfinite(cdec)
        comp_cra = cra[ok_c]
        comp_cdec = cdec[ok_c]
        ok_phot = ok_c & (fg == 0) & (fr == 0) & (mg > 12) & (mg < 28) & (mr > 12) & (mr < 28)
        if np.any(ok_phot):
            c_tree = cKDTree(radec_to_unit_xyz(cra[ok_phot], cdec[ok_phot]))
            xyz_s = radec_to_unit_xyz(ra, dec)
            cd, ci = c_tree.query(xyz_s, k=1, distance_upper_bound=_chord_from_arcsec(0.8))
            ch = np.isfinite(cd) & (ci < int(np.sum(ok_phot)))
            gr_vals = (mg[ok_phot] - eg[ok_phot]) - (mr[ok_phot] - er[ok_phot])
            gr_col[ch] = gr_vals[ci[ch]]

    # DCR-corrected positions (subtract Maunakea DCR using measured g-r or median 1.26)
    gr_eff = np.where(np.isfinite(gr_col), gr_col, MEGACAM_PSF_MEDIAN_GR)
    dcr_ra_arcsec, dcr_dec_arcsec = dcr_displacement_arcsec(
        gr_eff, tan_z, par_q, slope_mas_per_mag_tanz=MAUNAKEA_DCR_SLOPE_MAS, ref_color=MEGACAM_PSF_MEDIAN_GR
    )
    cos_dec = np.cos(np.deg2rad(dec))
    ra_dcr = ra - (dcr_ra_arcsec / 3600.0) / np.maximum(cos_dec, 1.0e-6)
    dec_dcr = dec - (dcr_dec_arcsec / 3600.0)

    jk_id = shard_idx % N_JK

    # 1. Single-exposure PSF residuals split by local coadd sigma_t (null control!)
    psf_sig_stats = None
    if _MAP_SIGMA_T is not None:
        pix_s = hp.ang2pix(NSIDE_MAP, np.deg2rad(90.0 - dec), np.deg2rad(ra))
        st_loc = _MAP_SIGMA_T[pix_s]
        gm = (np.abs(de1) < 0.15) & (np.abs(de2) < 0.15) & (np.abs(dt_rel) < 0.25) & np.isfinite(st_loc)
        if np.any(gm):
            # Bin by sigma_t: [0, 0.1, 0.5, 1.0, 1.5, 2.5, 10.0] yr
            edges = np.array([0.0, 0.1, 0.5, 1.0, 1.5, 2.5, 10.0], dtype=np.float64)
            ib = np.clip(np.digitize(st_loc[gm], edges) - 1, 0, len(edges) - 2)
            # Project (de1, de2) onto local spin-2 antapex axis (2 * pa_antapex)
            _, _, _, pa = solar_antapex_tangent_projection(ra[gm], dec[gm], v_apex_gal=SOLAR_APEX_THICK_DISK_GAL)
            c2, s2 = np.cos(2.0 * pa), np.sin(2.0 * pa)
            de_par = de1[gm] * c2 + de2[gm] * s2
            de_x = -de1[gm] * s2 + de2[gm] * c2
            nb = len(edges) - 1
            psf_sig_stats = {
                "cnt": np.bincount(ib, minlength=nb).astype(np.float64),
                "sum_dt": np.bincount(ib, weights=dt_rel[gm], minlength=nb),
                "sum_de_par": np.bincount(ib, weights=de_par, minlength=nb),
                "sum_de_x": np.bincount(ib, weights=de_x, minlength=nb),
            }

    # 2. Multi-epoch MegaCam <-> MegaCam self-pairs (dt >= 1.0 yr) within this shard
    # Find nearest neighbor pairs within 1.2" across different exposures with |dt| >= 1.0 yr
    self_pairs: dict[str, np.ndarray] | None = None
    if n_det >= 10:
        xyz = radec_to_unit_xyz(ra, dec)
        tree = cKDTree(xyz)
        pairs = tree.query_pairs(r=_chord_from_arcsec(1.2), output_type="ndarray")
        if len(pairs) > 0:
            i0 = pairs[:, 0]
            i1 = pairs[:, 1]
            dt = t_yr[i1] - t_yr[i0]
            # Keep pairs with |dt| >= 1.0 yr and different exposures
            keep = (exp[i0] != exp[i1]) & (np.abs(dt) >= 1.0)
            if np.any(keep):
                i0 = i0[keep]
                i1 = i1[keep]
                dt = dt[keep]
                # Order so t1 > t0
                swap = dt < 0.0
                a = np.where(swap, i1, i0)
                b = np.where(swap, i0, i1)
                dt = np.abs(dt)

                # Keep only unambiguous 1-to-1 exposure-pair matches by requiring |mag_b - mag_a| < 0.6
                # and deduplicating so each physical star contributes its widest-baseline pair
                mag_ok = np.abs(mag[b] - mag[a]) < 0.6
                if np.any(mag_ok):
                    a, b, dt = a[mag_ok], b[mag_ok], dt[mag_ok]
                    # Pick widest baseline per anchor detection `a`
                    order = np.argsort(-dt)
                    a, b, dt = a[order], b[order], dt[order]
                    _, uniq_idx = np.unique(a, return_index=True)
                    a, b, dt = a[uniq_idx], b[uniq_idx], dt[uniq_idx]
                    # Also deduplicate on `b`
                    _, uniq_b = np.unique(b, return_index=True)
                    a, b, dt = a[uniq_b], b[uniq_b], dt[uniq_b]

                    cd_m = np.cos(np.deg2rad(0.5 * (dec[a] + dec[b])))
                    # Raw and DCR-subtracted proper motions in mas/yr
                    dra_raw = ((ra[b] - ra[a] + 180.0) % 360.0 - 180.0) * cd_m * 3.6e6
                    ddec_raw = (dec[b] - dec[a]) * 3.6e6
                    dra_dcr = ((ra_dcr[b] - ra_dcr[a] + 180.0) % 360.0 - 180.0) * cd_m * 3.6e6
                    ddec_dcr = (dec_dcr[b] - dec_dcr[a]) * 3.6e6

                    mu_ra_raw = dra_raw / dt
                    mu_dec_raw = ddec_raw / dt
                    mu_ra_dcr = dra_dcr / dt
                    mu_dec_dcr = ddec_dcr / dt

                    # Guard against accidental false matches at > 400 mas/yr
                    ok_pm = np.hypot(mu_ra_dcr, mu_dec_dcr) < 400.0
                    if np.any(ok_pm):
                        self_pairs = {
                            "ra": (0.5 * (ra[a[ok_pm]] + ra[b[ok_pm]])).astype(np.float32),
                            "dec": (0.5 * (dec[a[ok_pm]] + dec[b[ok_pm]])).astype(np.float32),
                            "dt_yr": dt[ok_pm].astype(np.float32),
                            "mag": (0.5 * (mag[a[ok_pm]] + mag[b[ok_pm]])).astype(np.float32),
                            "gr": np.where(np.isfinite(gr_col[a[ok_pm]]), gr_col[a[ok_pm]], gr_col[b[ok_pm]]).astype(np.float32),
                            "mu_ra_raw": mu_ra_raw[ok_pm].astype(np.float32),
                            "mu_dec_raw": mu_dec_raw[ok_pm].astype(np.float32),
                            "mu_ra_dcr": mu_ra_dcr[ok_pm].astype(np.float32),
                            "mu_dec_dcr": mu_dec_dcr[ok_pm].astype(np.float32),
                            "jk": np.full(int(np.sum(ok_pm)), jk_id, dtype=np.int16),
                        }

    # 3. Euclid DR1 Wide North VIS <-> UNIONS MegaCam forensics (stars + static galaxies!)
    dr1_star_m: dict[str, np.ndarray] | None = None
    dr1_coadd_star_m: dict[str, np.ndarray] | None = None
    dr1_coadd_gal_m: dict[str, np.ndarray] | None = None

    ra_min, ra_max, dec_min, dec_max = _DR1_BOUNDS
    if (
        _DR1_STAR_TREE is not None
        and (ra.max() >= ra_min - 0.1)
        and (ra.min() <= ra_max + 0.1)
        and (dec.max() >= dec_min - 0.1)
        and (dec.min() <= dec_max + 0.1)
    ):
        # 3a. Single-exposure MegaCam PSF stars <-> Euclid DR1 VIS pure stars
        xyz = radec_to_unit_xyz(ra, dec)
        dist, idx = _DR1_STAR_TREE.query(xyz, k=1, distance_upper_bound=_chord_from_arcsec(1.0))
        m_hit = np.isfinite(dist) & (idx < len(_DR1_STAR_RA))
        if np.any(m_hit):
            hi = idx[m_hit]
            cd_h = np.cos(np.deg2rad(_DR1_STAR_DEC[hi]))
            # Shift = Euclid (2024.5) - MegaCam (t_exp) in mas
            dra_raw = ((_DR1_STAR_RA[hi] - ra[m_hit] + 180.0) % 360.0 - 180.0) * cd_h * 3.6e6
            ddec_raw = (_DR1_STAR_DEC[hi] - dec[m_hit]) * 3.6e6
            dra_dcr = ((_DR1_STAR_RA[hi] - ra_dcr[m_hit] + 180.0) % 360.0 - 180.0) * cd_h * 3.6e6
            ddec_dcr = (_DR1_STAR_DEC[hi] - dec_dcr[m_hit]) * 3.6e6
            dr1_star_m = {
                "ra": _DR1_STAR_RA[hi].astype(np.float32),
                "dec": _DR1_STAR_DEC[hi].astype(np.float32),
                "tile": _DR1_STAR_TILE[hi].astype(np.int64),
                "t_megacam": t_yr[m_hit].astype(np.float32),
                "dt_euclid": (EUCLID_DR1_EPOCH_YR - t_yr[m_hit]).astype(np.float32),
                "mag": mag[m_hit].astype(np.float32),
                "gr": gr_col[m_hit].astype(np.float32),
                "dra_raw_mas": dra_raw.astype(np.float32),
                "ddec_raw_mas": ddec_raw.astype(np.float32),
                "dra_dcr_mas": dra_dcr.astype(np.float32),
                "ddec_dcr_mas": ddec_dcr.astype(np.float32),
                "exp": exp[m_hit].astype(np.int64),
                "jk": np.full(int(np.sum(m_hit)), jk_id, dtype=np.int16),
            }

        # 3b. Coadd positions (comprehensive XWIN_WORLD, YWIN_WORLD) <-> Euclid DR1 pure stars
        # AND static Euclid DR1 galaxies (positions ONLY!) to measure exact per-tile
        # star-minus-galaxy epoch-mismatch offset for River 1 Wave 12 Recipe B!
        if comp_cra is not None and len(comp_cra) > 0:
            xyz_c = radec_to_unit_xyz(comp_cra, comp_cdec)
            # Match coadd objects to Euclid DR1 pure stars
            ds, is_ = _DR1_STAR_TREE.query(xyz_c, k=1, distance_upper_bound=_chord_from_arcsec(0.8))
            ms = np.isfinite(ds) & (is_ < len(_DR1_STAR_RA))
            if np.any(ms):
                hs = is_[ms]
                cd_s = np.cos(np.deg2rad(_DR1_STAR_DEC[hs]))
                pix_c = hp.ang2pix(NSIDE_MAP, np.deg2rad(90.0 - _DR1_STAR_DEC[hs]), np.deg2rad(_DR1_STAR_RA[hs]))
                t_m = _MAP_T_MEAN[pix_c] if _MAP_T_MEAN is not None else np.full(len(hs), np.nan)
                dr1_coadd_star_m = {
                    "ra": _DR1_STAR_RA[hs].astype(np.float32),
                    "dec": _DR1_STAR_DEC[hs].astype(np.float32),
                    "tile": _DR1_STAR_TILE[hs].astype(np.int64),
                    "dt_euclid": (EUCLID_DR1_EPOCH_YR - t_m).astype(np.float32),
                    "dra_mas": (((_DR1_STAR_RA[hs] - comp_cra[ms] + 180.0) % 360.0 - 180.0) * cd_s * 3.6e6).astype(np.float32),
                    "ddec_mas": ((_DR1_STAR_DEC[hs] - comp_cdec[ms]) * 3.6e6).astype(np.float32),
                    "jk": np.full(int(np.sum(ms)), jk_id, dtype=np.int16),
                }
            # Match coadd objects to static Euclid DR1 galaxies (positions ONLY!)
            if _DR1_GAL_TREE is not None:
                dg, ig = _DR1_GAL_TREE.query(xyz_c, k=1, distance_upper_bound=_chord_from_arcsec(0.8))
                mg_ = np.isfinite(dg) & (ig < len(_DR1_GAL_RA))
                if np.any(mg_):
                    hg = ig[mg_]
                    cd_g = np.cos(np.deg2rad(_DR1_GAL_DEC[hg]))
                    pix_g = hp.ang2pix(NSIDE_MAP, np.deg2rad(90.0 - _DR1_GAL_DEC[hg]), np.deg2rad(_DR1_GAL_RA[hg]))
                    t_mg = _MAP_T_MEAN[pix_g] if _MAP_T_MEAN is not None else np.full(len(hg), np.nan)
                    dr1_coadd_gal_m = {
                        "ra": _DR1_GAL_RA[hg].astype(np.float32),
                        "dec": _DR1_GAL_DEC[hg].astype(np.float32),
                        "tile": _DR1_GAL_TILE[hg].astype(np.int64),
                        "dt_euclid": (EUCLID_DR1_EPOCH_YR - t_mg).astype(np.float32),
                        "dra_mas": (((_DR1_GAL_RA[hg] - comp_cra[mg_] + 180.0) % 360.0 - 180.0) * cd_g * 3.6e6).astype(np.float32),
                        "ddec_mas": ((_DR1_GAL_DEC[hg] - comp_cdec[mg_]) * 3.6e6).astype(np.float32),
                        "jk": np.full(int(np.sum(mg_)), jk_id, dtype=np.int16),
                    }

    return {
        "n_det": int(n_det),
        "jk_id": jk_id,
        "psf_sig_stats": psf_sig_stats,
        "self_pairs": self_pairs,
        "dr1_star_m": dr1_star_m,
        "dr1_coadd_star_m": dr1_coadd_star_m,
        "dr1_coadd_gal_m": dr1_coadd_gal_m,
    }


def _concat_chunks(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not chunks:
        return {}
    keys = list(chunks[0].keys())
    return {k: np.concatenate([c[k] for c in chunks]) for k in keys}


def _pm_distribution_summary(mu_ra: np.ndarray, mu_dec: np.ndarray) -> dict[str, float]:
    mu = np.hypot(mu_ra, mu_dec)
    ok = np.isfinite(mu)
    mu = mu[ok]
    if len(mu) == 0:
        return {"n": 0}
    return {
        "n": int(len(mu)),
        "median_mas_yr": float(np.median(mu)),
        "mean_mas_yr": float(np.mean(mu)),
        "rms_mas_yr": float(np.sqrt(np.mean(mu**2))),
        "p90_mas_yr": float(np.percentile(mu, 90)),
        "p95_mas_yr": float(np.percentile(mu, 95)),
        "p99_mas_yr": float(np.percentile(mu, 99)),
        "frac_gt_20": float(np.mean(mu > 20.0)),
        "frac_gt_30": float(np.mean(mu > 30.0)),
        "frac_gt_50": float(np.mean(mu > 50.0)),
        "frac_gt_100": float(np.mean(mu > 100.0)),
    }


def main() -> None:
    global _EXP_META, _DR1_STAR_TREE, _DR1_STAR_RA, _DR1_STAR_DEC, _DR1_STAR_TILE, _DR1_STAR_VMAG
    global _DR1_GAL_TREE, _DR1_GAL_RA, _DR1_GAL_DEC, _DR1_GAL_TILE, _DR1_BOUNDS
    global _MAP_SIGMA_T, _MAP_T_MEAN

    t0 = time.time()
    log("Burst 25 Stage 1: Loading 16,872 UNIONS MegaCam exposure metadata rows...")
    _EXP_META, ra0, dec0, mjd = _load_exposure_meta()

    log("Computing 9-year UNIONS multi-epoch baseline map (nside=128)...")
    bmap = compute_multiepoch_baseline_map(ra0, dec0, mjd, nside=NSIDE_MAP)
    npix = hp.nside2npix(NSIDE_MAP)
    _MAP_SIGMA_T = np.full(npix, np.nan, dtype=np.float64)
    _MAP_T_MEAN = np.full(npix, np.nan, dtype=np.float64)
    _MAP_SIGMA_T[bmap["arrays"]["pix"]] = bmap["arrays"]["sigma_t_yr"]
    _MAP_T_MEAN[bmap["arrays"]["pix"]] = bmap["arrays"]["t_mean_yr"]
    log(
        f"Baseline map: area={bmap['area_covered_deg2']:.1f} deg^2, "
        f"med(dt_span)={bmap['summary']['dt_span_yr_multi']['p50']:.2f} yr, "
        f"med(sigma_t)={bmap['summary']['sigma_t_yr_multi']['p50']:.2f} yr, "
        f"med(|t_mean-t_Euclid|)={bmap['summary']['abs_dt_euclid_yr']['p50']:.2f} yr"
    )

    log("Loading Euclid DR1 Wide North VIS isolated pure stars & static galaxies (ZERO Q1)...")
    dr1 = _load_euclid_dr1_stars_and_static_galaxies()
    _DR1_STAR_TREE = dr1["star_tree"]
    _DR1_STAR_RA = dr1["star_ra"]
    _DR1_STAR_DEC = dr1["star_dec"]
    _DR1_STAR_TILE = dr1["star_tile"]
    _DR1_STAR_VMAG = dr1["star_vmag"]
    _DR1_GAL_TREE = dr1["gal_tree"]
    _DR1_GAL_RA = dr1["gal_ra"]
    _DR1_GAL_DEC = dr1["gal_dec"]
    _DR1_GAL_TILE = dr1["gal_tile"]
    _DR1_BOUNDS = dr1["bounds"]
    log(
        f"Loaded {len(_DR1_STAR_RA):,} isolated Euclid DR1 pure stars and "
        f"{len(_DR1_GAL_RA):,} isolated static galaxies in {time.time() - t0:.1f}s."
    )

    star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=5/*/*.parquet"))
    log(f"Processing {len(star_files)} UNIONS v2.0.0 PSFEx star shards across 5,369 deg^2...")

    n_workers = min(16, max(1, os.cpu_count() or 4))
    tot_det = 0
    psf_sig_cnt = np.zeros(6, dtype=np.float64)
    psf_sig_dt = np.zeros(6, dtype=np.float64)
    psf_sig_par = np.zeros(6, dtype=np.float64)
    psf_sig_x = np.zeros(6, dtype=np.float64)

    sp_chunks: list[dict[str, np.ndarray]] = []
    dr1_st_chunks: list[dict[str, np.ndarray]] = []
    dr1_cst_chunks: list[dict[str, np.ndarray]] = []
    dr1_cgl_chunks: list[dict[str, np.ndarray]] = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_process_shard, enumerate(star_files), chunksize=16):
            if res is None:
                continue
            tot_det += res["n_det"]
            if res["psf_sig_stats"] is not None:
                psf_sig_cnt += res["psf_sig_stats"]["cnt"]
                psf_sig_dt += res["psf_sig_stats"]["sum_dt"]
                psf_sig_par += res["psf_sig_stats"]["sum_de_par"]
                psf_sig_x += res["psf_sig_stats"]["sum_de_x"]
            if res["self_pairs"] is not None:
                sp_chunks.append(res["self_pairs"])
            if res["dr1_star_m"] is not None:
                dr1_st_chunks.append(res["dr1_star_m"])
            if res["dr1_coadd_star_m"] is not None:
                dr1_cst_chunks.append(res["dr1_coadd_star_m"])
            if res["dr1_coadd_gal_m"] is not None:
                dr1_cgl_chunks.append(res["dr1_coadd_gal_m"])

    sp = _concat_chunks(sp_chunks)
    dr1_st = _concat_chunks(dr1_st_chunks)
    dr1_cst = _concat_chunks(dr1_cst_chunks)
    dr1_cgl = _concat_chunks(dr1_cgl_chunks)
    log(
        f"Processed {tot_det:,} star detections in {time.time()-t0:.1f}s: "
        f"self_pairs={len(sp.get('ra', [])):,}, "
        f"DR1_1exp_stars={len(dr1_st.get('ra', [])):,}, "
        f"DR1_coadd_stars={len(dr1_cst.get('ra', [])):,}, "
        f"DR1_static_gals={len(dr1_cgl.get('ra', [])):,}."
    )

    # --- Analysis 1: Multi-epoch MegaCam self-pairs (5,369 deg^2) ---
    sp_ra = sp["ra"].astype(np.float64)
    sp_dec = sp["dec"].astype(np.float64)
    sp_mra = sp["mu_ra_dcr"].astype(np.float64)
    sp_mdec = sp["mu_dec_dcr"].astype(np.float64)
    sp_mra_raw = sp["mu_ra_raw"].astype(np.float64)
    sp_mdec_raw = sp["mu_dec_raw"].astype(np.float64)
    sp_mag = sp["mag"].astype(np.float64)
    sp_gr = sp["gr"].astype(np.float64)
    sp_jk = sp["jk"]
    _, sp_gal_b = icrs_to_galactic_lb(sp_ra, sp_dec)
    sp_abs_b = np.abs(sp_gal_b)

    # Clip extreme 3-sigma-like outliers (>100 mas/yr) only for mean dipole fit so single
    # high-PM halo stars don't dominate the linear mean; keep full sample for tail & smearing!
    bulk = np.hypot(sp_mra, sp_mdec) < 100.0
    dipole_sp_dcr = fit_proper_motion_dipole_3d(
        sp_ra[bulk], sp_dec[bulk], sp_mra[bulk], sp_mdec[bulk], jk_ids=sp_jk[bulk], v_apex_gal=SOLAR_APEX_THICK_DISK_GAL
    )
    dipole_sp_raw = fit_proper_motion_dipole_3d(
        sp_ra[bulk], sp_dec[bulk], sp_mra_raw[bulk], sp_mdec_raw[bulk], jk_ids=sp_jk[bulk], v_apex_gal=SOLAR_APEX_THICK_DISK_GAL
    )
    dipole_sp_thin = fit_proper_motion_dipole_3d(
        sp_ra[bulk], sp_dec[bulk], sp_mra[bulk], sp_mdec[bulk], jk_ids=sp_jk[bulk], v_apex_gal=SOLAR_APEX_THIN_DISK_GAL
    )
    dipole_sp_halo = fit_proper_motion_dipole_3d(
        sp_ra[bulk], sp_dec[bulk], sp_mra[bulk], sp_mdec[bulk], jk_ids=sp_jk[bulk], v_apex_gal=SOLAR_APEX_HALO_GAL
    )

    # Breakdown by r magnitude, (g-r) color, and Galactic |b|
    mag_bins = [(16.5, 18.5), (18.5, 19.5), (19.5, 20.5), (20.5, 21.5), (21.5, 23.0)]
    by_mag = {}
    for lo, hi in mag_bins:
        m = (sp_mag >= lo) & (sp_mag < hi)
        by_mag[f"r_{lo:.1f}_{hi:.1f}"] = {
            "dist": _pm_distribution_summary(sp_mra[m], sp_mdec[m]),
            "dipole": fit_proper_motion_dipole_3d(
                sp_ra[m & bulk], sp_dec[m & bulk], sp_mra[m & bulk], sp_mdec[m & bulk], jk_ids=sp_jk[m & bulk]
            ),
        }

    gr_bins = [(-0.5, 0.8), (0.8, 1.2), (1.2, 1.5), (1.5, 2.5)]
    by_gr = {}
    for lo, hi in gr_bins:
        m = np.isfinite(sp_gr) & (sp_gr >= lo) & (sp_gr < hi)
        by_gr[f"gr_{lo:.1f}_{hi:.1f}"] = {
            "dist": _pm_distribution_summary(sp_mra[m], sp_mdec[m]),
            "dipole": fit_proper_motion_dipole_3d(
                sp_ra[m & bulk], sp_dec[m & bulk], sp_mra[m & bulk], sp_mdec[m & bulk], jk_ids=sp_jk[m & bulk]
            ),
        }

    b_bins = [(15.0, 35.0), (35.0, 50.0), (50.0, 65.0), (65.0, 90.0)]
    by_gal_b = {}
    for lo, hi in b_bins:
        m = (sp_abs_b >= lo) & (sp_abs_b < hi)
        by_gal_b[f"absb_{int(lo)}_{int(hi)}"] = {
            "dist": _pm_distribution_summary(sp_mra[m], sp_mdec[m]),
            "dipole": fit_proper_motion_dipole_3d(
                sp_ra[m & bulk], sp_dec[m & bulk], sp_mra[m & bulk], sp_mdec[m & bulk], jk_ids=sp_jk[m & bulk]
            ),
        }

    # --- Analysis 2: Coadd-level PM PSF smearing from measured (mu_ra, mu_dec) x real sigma_t ---
    pix_sp = hp.ang2pix(NSIDE_MAP, np.deg2rad(90.0 - sp_dec), np.deg2rad(sp_ra))
    st_sp = _MAP_SIGMA_T[pix_sp]
    ok_st = np.isfinite(st_sp) & (st_sp > 0.0)
    smear = compute_pm_coadd_smearing_moments(sp_mra[ok_st], sp_mdec[ok_st], st_sp[ok_st], t_psf_arcsec2=0.167)
    _, _, _, pa_sp = solar_antapex_tangent_projection(sp_ra[ok_st], sp_dec[ok_st], v_apex_gal=SOLAR_APEX_THICK_DISK_GAL)
    c2_sp, s2_sp = np.cos(2.0 * pa_sp), np.sin(2.0 * pa_sp)
    dg_par_pm = smear["delta_g1"] * c2_sp + smear["delta_g2"] * s2_sp
    dg_x_pm = -smear["delta_g1"] * s2_sp + smear["delta_g2"] * c2_sp

    # Clip extreme outliers (dT/T > 1.0) for PSF star sample (which would fail PSF star selection!)
    psf_ok = smear["delta_T_over_T"] < 0.25
    pm_coadd_smearing = {
        "n_pairs_with_sigma_t": int(np.sum(ok_st)),
        "frac_exceeding_25pct_dT": float(np.mean(~psf_ok)),
        "all_stars": {
            "mean_dT_over_T": float(np.mean(smear["delta_T_over_T"])),
            "median_dT_over_T": float(np.median(smear["delta_T_over_T"])),
            "p95_dT_over_T": float(np.percentile(smear["delta_T_over_T"], 95)),
            "p99_dT_over_T": float(np.percentile(smear["delta_T_over_T"], 99)),
            "mean_dg_antapex_par": float(np.mean(dg_par_pm)),
            "mean_dg_antapex_cross": float(np.mean(dg_x_pm)),
        },
        "psf_selected_dT_lt_25pct": {
            "mean_dT_over_T": float(np.mean(smear["delta_T_over_T"][psf_ok])),
            "median_dT_over_T": float(np.median(smear["delta_T_over_T"][psf_ok])),
            "p95_dT_over_T": float(np.percentile(smear["delta_T_over_T"][psf_ok], 95)),
            "mean_dg_antapex_par": float(np.mean(dg_par_pm[psf_ok])),
            "mean_dg_antapex_cross": float(np.mean(dg_x_pm[psf_ok])),
            "err_dg_antapex_par": float(np.std(dg_par_pm[psf_ok]) / np.sqrt(int(np.sum(psf_ok)))),
            "err_dg_antapex_cross": float(np.std(dg_x_pm[psf_ok]) / np.sqrt(int(np.sum(psf_ok)))),
        },
    }

    # Single-exposure PSF residual vs coadd sigma_t null control
    sig_edges = [0.0, 0.1, 0.5, 1.0, 1.5, 2.5, 10.0]
    single_exp_psf_null = []
    for k in range(6):
        c = psf_sig_cnt[k]
        single_exp_psf_null.append(
            {
                "sigma_t_bin_yr": [sig_edges[k], sig_edges[k + 1]],
                "n_stars": int(c),
                "mean_dT_over_T": float(psf_sig_dt[k] / max(c, 1.0)),
                "mean_de_antapex_par": float(psf_sig_par[k] / max(c, 1.0)),
                "mean_de_antapex_cross": float(psf_sig_x[k] / max(c, 1.0)),
            }
        )

    # --- Analysis 3: Euclid DR1 VIS (~2024.5) <-> UNIONS MegaCam Epoch-Mismatch Forensics ---
    # 3a. Single-exposure MegaCam stars <-> Euclid DR1 VIS pure stars (|dt_euclid| >= 1.0 yr)
    dr1_st_ra = dr1_st["ra"].astype(np.float64)
    dr1_st_dec = dr1_st["dec"].astype(np.float64)
    dr1_st_dt = dr1_st["dt_euclid"].astype(np.float64)
    dr1_st_dra = dr1_st["dra_dcr_mas"].astype(np.float64)
    dr1_st_ddec = dr1_st["ddec_dcr_mas"].astype(np.float64)
    dr1_st_jk = dr1_st["jk"]

    ok_1e = np.abs(dr1_st_dt) >= 1.0
    mu_ra_e = dr1_st_dra[ok_1e] / dr1_st_dt[ok_1e]
    mu_dec_e = dr1_st_ddec[ok_1e] / dr1_st_dt[ok_1e]
    bulk_e = np.hypot(mu_ra_e, mu_dec_e) < 100.0
    dipole_dr1_1exp = fit_proper_motion_dipole_3d(
        dr1_st_ra[ok_1e][bulk_e],
        dr1_st_dec[ok_1e][bulk_e],
        mu_ra_e[bulk_e],
        mu_dec_e[bulk_e],
        jk_ids=dr1_st_jk[ok_1e][bulk_e],
        v_apex_gal=SOLAR_APEX_THICK_DISK_GAL,
    )

    # 3b. Direct per-tile star-minus-galaxy epoch-mismatch test on coadd positions (Recipe B!)
    # Compare Euclid DR1 VIS - UNIONS comprehensive (XWIN_WORLD, YWIN_WORLD) for pure stars vs static galaxies
    def _project_shift_antapex(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ra_ = d["ra"].astype(np.float64)
        dec_ = d["dec"].astype(np.float64)
        dra_ = d["dra_mas"].astype(np.float64)
        ddec_ = d["ddec_mas"].astype(np.float64)
        dt_ = d["dt_euclid"].astype(np.float64)
        p_ra, p_dec, sl, _ = solar_antapex_tangent_projection(ra_, dec_, v_apex_gal=SOLAR_APEX_THICK_DISK_GAL)
        u_ra = p_ra / np.maximum(sl, 1.0e-6)
        u_dec = p_dec / np.maximum(sl, 1.0e-6)
        d_par = dra_ * u_ra + ddec_ * u_dec
        d_orth = -dra_ * u_dec + ddec_ * u_ra
        return dt_, d_par, d_orth, d["tile"]

    st_dt, st_par, st_orth, st_tile = _project_shift_antapex(dr1_cst)
    gl_dt, gl_par, gl_orth, gl_tile = _project_shift_antapex(dr1_cgl)

    # Per-tile medians (matching River 1 Wave 12 Recipe B per-tile median star shift!)
    u_tiles = np.intersect1d(np.unique(st_tile), np.unique(gl_tile))
    tile_dt, tile_st_par, tile_st_orth, tile_gl_par, tile_gl_orth, tile_n_st, tile_n_gl = [], [], [], [], [], [], []
    for tid in u_tiles:
        ms = st_tile == tid
        mg = gl_tile == tid
        if np.sum(ms) >= 30 and np.sum(mg) >= 30:
            ok_ts = np.isfinite(st_dt[ms])
            if not np.any(ok_ts):
                continue
            tile_dt.append(float(np.nanmedian(st_dt[ms])))
            tile_st_par.append(float(np.median(st_par[ms])))
            tile_st_orth.append(float(np.median(st_orth[ms])))
            tile_gl_par.append(float(np.median(gl_par[mg])))
            tile_gl_orth.append(float(np.median(gl_orth[mg])))
            tile_n_st.append(int(np.sum(ms)))
            tile_n_gl.append(int(np.sum(mg)))

    tile_dt_a = np.asarray(tile_dt, dtype=np.float64)
    tile_st_par_a = np.asarray(tile_st_par, dtype=np.float64)
    tile_st_orth_a = np.asarray(tile_st_orth, dtype=np.float64)
    tile_gl_par_a = np.asarray(tile_gl_par, dtype=np.float64)
    tile_gl_orth_a = np.asarray(tile_gl_orth, dtype=np.float64)
    # Exact Recipe B star-minus-galaxy epoch-mismatch residual per tile!
    tile_diff_par = tile_st_par_a - tile_gl_par_a
    tile_diff_orth = tile_st_orth_a - tile_gl_orth_a

    # Linear regression of (star - galaxy) shift vs dt_euclid (slope = effective <mu_par> in mas/yr!)
    def _linfit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        ok_f = np.isfinite(x) & np.isfinite(y)
        xf, yf = x[ok_f], y[ok_f]
        if len(xf) < 5:
            return {"n": int(len(xf)), "slope_mas_yr": float("nan"), "err_slope": float("nan")}
        xm, ym = float(np.mean(xf)), float(np.mean(yf))
        sxx = float(np.sum((xf - xm) ** 2))
        slope = float(np.sum((xf - xm) * (yf - ym)) / max(sxx, 1.0e-12))
        intercept = ym - slope * xm
        resid = yf - (slope * xf + intercept)
        s2 = float(np.sum(resid**2) / max(len(xf) - 2, 1))
        err_slope = float(np.sqrt(s2 / max(sxx, 1.0e-12)))
        return {
            "n": int(len(xf)),
            "slope_mas_yr": slope,
            "err_slope_mas_yr": err_slope,
            "snr": float(slope / max(err_slope, 1.0e-12)),
            "intercept_mas": intercept,
            "mean_y_mas": ym,
            "err_mean_y_mas": float(np.std(yf) / np.sqrt(len(yf))),
            "rms_y_mas": float(np.sqrt(np.mean(yf**2))),
        }

    # Static galaxy null dipole check on Euclid DR1 static galaxies
    ok_gdt = np.isfinite(gl_dt) & (np.abs(gl_dt) >= 1.0)
    mu_ra_gl = dr1_cgl["dra_mas"].astype(np.float64)[ok_gdt] / gl_dt[ok_gdt]
    mu_dec_gl = dr1_cgl["ddec_mas"].astype(np.float64)[ok_gdt] / gl_dt[ok_gdt]
    ok_gl_c = np.hypot(mu_ra_gl, mu_dec_gl) < 100.0
    dipole_static_gal_null = fit_proper_motion_dipole_3d(
        dr1_cgl["ra"].astype(np.float64)[ok_gdt][ok_gl_c],
        dr1_cgl["dec"].astype(np.float64)[ok_gdt][ok_gl_c],
        mu_ra_gl[ok_gl_c],
        mu_dec_gl[ok_gl_c],
        jk_ids=dr1_cgl["jk"][ok_gdt][ok_gl_c],
        v_apex_gal=SOLAR_APEX_THICK_DISK_GAL,
    )

    epoch_mismatch_dr1 = {
        "n_tiles_common": int(len(tile_dt_a)),
        "median_dt_euclid_yr": float(np.median(tile_dt_a)) if len(tile_dt_a) else float("nan"),
        "star_par_vs_dt": _linfit(tile_dt_a, tile_st_par_a),
        "star_orth_vs_dt": _linfit(tile_dt_a, tile_st_orth_a),
        "static_gal_par_vs_dt": _linfit(tile_dt_a, tile_gl_par_a),
        "static_gal_orth_vs_dt": _linfit(tile_dt_a, tile_gl_orth_a),
        "star_minus_gal_par_vs_dt": _linfit(tile_dt_a, tile_diff_par),
        "star_minus_gal_orth_vs_dt": _linfit(tile_dt_a, tile_diff_orth),
        "dipole_dr1_1exp_stars": dipole_dr1_1exp,
        "dipole_static_gal_null": dipole_static_gal_null,
    }

    # Save compact arrays for Stage 2 and figure generation
    np.savez(
        OUT_NPZ,
        # Baseline map arrays
        map_pix=bmap["arrays"]["pix"],
        map_ra=bmap["arrays"]["ra_deg"].astype(np.float32),
        map_dec=bmap["arrays"]["dec_deg"].astype(np.float32),
        map_gal_b=bmap["arrays"]["gal_b_deg"].astype(np.float32),
        map_n_exp=bmap["arrays"]["n_exp"],
        map_dt_span=bmap["arrays"]["dt_span_yr"].astype(np.float32),
        map_sigma_t=bmap["arrays"]["sigma_t_yr"].astype(np.float32),
        map_t_mean=bmap["arrays"]["t_mean_yr"].astype(np.float32),
        map_dt_euclid_signed=bmap["arrays"]["dt_euclid_signed_yr"].astype(np.float32),
        # Self-pair subsample (all or up to 400k for fast Stage 2 MC)
        sp_mu_ra=sp_mra.astype(np.float32),
        sp_mu_dec=sp_mdec.astype(np.float32),
        sp_mag=sp_mag.astype(np.float32),
        sp_gr=sp_gr.astype(np.float32),
        sp_abs_b=sp_abs_b.astype(np.float32),
        sp_ra=sp_ra.astype(np.float32),
        sp_dec=sp_dec.astype(np.float32),
        # Per-tile DR1 star-vs-galaxy epoch mismatch
        tile_dt=tile_dt_a.astype(np.float32),
        tile_st_par=tile_st_par_a.astype(np.float32),
        tile_st_orth=tile_st_orth_a.astype(np.float32),
        tile_gl_par=tile_gl_par_a.astype(np.float32),
        tile_gl_orth=tile_gl_orth_a.astype(np.float32),
        tile_diff_par=tile_diff_par.astype(np.float32),
        tile_diff_orth=tile_diff_orth.astype(np.float32),
    )

    summary = {
        "metadata": {
            "n_exposures": int(len(ra0)),
            "n_shards": int(len(star_files)),
            "n_star_detections_clean": int(tot_det),
            "n_self_pairs_dt_ge_1yr": int(len(sp_ra)),
            "n_dr1_pure_stars": int(len(_DR1_STAR_RA)),
            "n_dr1_static_galaxies": int(len(_DR1_GAL_RA)),
            "n_dr1_1exp_star_matches": int(len(dr1_st_ra)),
            "n_dr1_coadd_star_matches": int(len(dr1_cst["ra"])),
            "n_dr1_coadd_gal_matches": int(len(dr1_cgl["ra"])),
            "euclid_dr1_epoch_yr": EUCLID_DR1_EPOCH_YR,
            "dcr_slope_mas_per_mag_tanz": MAUNAKEA_DCR_SLOPE_MAS,
            "runtime_sec": float(time.time() - t0),
        },
        "baseline_map": {k: v for k, v in bmap.items() if k != "arrays"},
        "self_pairs": {
            "overall_dist": _pm_distribution_summary(sp_mra, sp_mdec),
            "dipole_dcr_sub_thick_disk": dipole_sp_dcr,
            "dipole_raw_thick_disk": dipole_sp_raw,
            "dipole_dcr_sub_thin_disk": dipole_sp_thin,
            "dipole_dcr_sub_halo": dipole_sp_halo,
            "by_mag": by_mag,
            "by_gr": by_gr,
            "by_gal_b": by_gal_b,
        },
        "pm_coadd_smearing": pm_coadd_smearing,
        "single_exp_psf_vs_sigma_t_null": single_exp_psf_null,
        "euclid_dr1_epoch_mismatch": epoch_mismatch_dr1,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_JSON} and {OUT_NPZ} in {time.time() - t0:.1f}s.")
    log(
        f"KEY RESULT 1 (Self-pair solar-reflex dipole, N={dipole_sp_dcr['n']:,}): "
        f"mu_par={dipole_sp_dcr['mu_par_mas_yr']:+.3f}±{dipole_sp_dcr['mu_par_err_mas_yr']:.3f} mas/yr "
        f"({dipole_sp_dcr['mu_par_snr']:+.1f}σ), "
        f"mu_orth={dipole_sp_dcr['mu_orth_mas_yr']:+.3f}±{dipole_sp_dcr['mu_orth_err_mas_yr']:.3f} mas/yr "
        f"({dipole_sp_dcr['mu_orth_snr']:+.1f}σ), "
        f"angle_to_antapex={dipole_sp_dcr['angle_to_ref_antapex_deg']:.1f} deg"
    )
    log(
        f"KEY RESULT 2 (DR1 star-minus-gal per-tile shift, N_tiles={len(tile_dt_a)}): "
        f"mean_diff_par={epoch_mismatch_dr1['star_minus_gal_par_vs_dt']['mean_y_mas']:+.2f}±"
        f"{epoch_mismatch_dr1['star_minus_gal_par_vs_dt']['err_mean_y_mas']:.2f} mas, "
        f"slope_par={epoch_mismatch_dr1['star_minus_gal_par_vs_dt']['slope_mas_yr']:+.2f}±"
        f"{epoch_mismatch_dr1['star_minus_gal_par_vs_dt']['err_slope_mas_yr']:.2f} mas/yr "
        f"(static gal null slope={epoch_mismatch_dr1['static_gal_par_vs_dt']['slope_mas_yr']:+.2f}±"
        f"{epoch_mismatch_dr1['static_gal_par_vs_dt']['err_slope_mas_yr']:.2f} mas/yr)"
    )


if __name__ == "__main__":
    main()
