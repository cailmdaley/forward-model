#!/usr/bin/env python3
"""Curiosity Delta Burst 14 (Stage 2): Independent Direct Verification of MegaCam's
Empirical alpha_eff = -0.4293 Chromatic PSF Law on Real DESI DR1 Quasars
(Cross-Checked with Euclid DR1 Wide North Unresolved Point-Source Purity, ZERO Q1!).

Cross-matches DESI DR1 spectroscopically confirmed quasars (SPECTYPE == 'QSO', ZWARN == 0,
plus DESI DR1 LSS v1.5 clustering QSO tag) against UNIONS v2.0.0 MegaCam PSFEx point sources
and comprehensive GAAP 1.0" photometry across all 1,846 Norder=5 shards.

Tests with ZERO free parameters whether Burst 12's BFE-deconfounded empirical MegaCam
chromatic PSF law (alpha_eff = -0.4293 + Maunakea DCR) predicts the observed MegaCam
PSF size residual dT/T of real blue DESI quasars (g-r ~ 0.0-0.4) relative to M-dwarf-rich
PSF stars (g-r ~ 1.04-1.26), resolving the "+1% high-z quasar size excess" puzzle while
measuring Euclid DR1 unresolved point-source purity vs redshift to isolate host contamination.

STRICT HARD BLINDING WALL:
- DESI DR1 spectroscopic QSO catalog, UNIONS PSFEx star/point-source catalog,
  single-object photometry, and Euclid DR1 MER point-source purity flags ONLY.
- ZERO galaxy shear (e1, e2), ZERO real galaxy-galaxy E-mode spectra or cosmology.
- Strictly Euclid DR1-only (ZERO Q1).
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
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.euclid_blends import chord_from_arcsec, radec_to_unit_xyz
from narcissus.megacam_chromatic_psf import (
    load_megacam_sed_library,
    megacam_ccd_grid_position,
    megacam_focal_plane_coords,
    predict_qso_chromatic_dt_rel,
    project_radial_tangential_ellipticity,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DESI_QSO_FULL = "/project/6001537/cmurray/dust_in_our_universe_data/desi/QSO_full.dat.fits"
DESI_DR1_NGC = "/project/6001537/cdaley/desi-dr1/LSScats-v1.5/QSO_NGC_clustering.dat.fits"
DESI_DR1_SGC = "/project/6001537/cdaley/desi-dr1/LSScats-v1.5/QSO_SGC_clustering.dat.fits"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
BURST12_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_bfe_and_chromaticity.json")
BURST11_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst14_desi_qso_verification.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst14_desi_qso_matched.npz")

# Global worker state initialized via fork (read-only)
_QSO_TREE: cKDTree | None = None
_QSO_DATA: dict[str, np.ndarray] = {}


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray | None = None) -> np.ndarray:
    m = mag.astype(np.float64)
    f = flag.astype(np.int32)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & (f == 0)
    if ext is not None:
        e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
        return np.where(ok, m - e, np.nan)
    return np.where(ok, m, np.nan)


def _match_shard(star_path: str) -> dict[str, np.ndarray] | None:
    """Match one Norder=5 UNIONS PSFEx star shard against DESI DR1 QSOs (0.75 arcsec)."""
    assert _QSO_TREE is not None
    rel = star_path.split("/stars/")[1]
    comp_path = f"{V2_BASE}/comprehensive/{rel}"
    if not os.path.exists(comp_path):
        return None

    st_cols = [
        "RA", "DEC", "X", "Y", "CCD_NB",
        "HSM_T_STAR", "HSM_T_PSF",
        "HSM_G1_STAR", "HSM_G2_STAR", "HSM_G1_PSF", "HSM_G2_PSF",
        "HSM_RHO4_STAR", "HSM_RHO4_PSF",
        "HSM_FLAG_STAR", "HSM_FLAG_PSF",
        "MAG", "SNR", "ACCEPTED",
    ]
    st = pq.read_table(star_path, columns=st_cols)
    if st.num_rows == 0:
        return None

    ra_s = st["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_s = st["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
    f_st = st["HSM_FLAG_STAR"].to_numpy(zero_copy_only=False)
    f_ps = st["HSM_FLAG_PSF"].to_numpy(zero_copy_only=False)
    t_star = st["HSM_T_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
    t_psf = st["HSM_T_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
    mag_s = st["MAG"].to_numpy(zero_copy_only=False).astype(np.float64)

    ok_st = (
        np.isfinite(ra_s) & np.isfinite(dec_s)
        & (f_st == 0) & (f_ps == 0)
        & np.isfinite(t_star) & np.isfinite(t_psf) & (t_psf > 0.05) & (t_psf < 0.60)
        & np.isfinite(mag_s) & (mag_s >= 16.0) & (mag_s <= 23.0)
    )
    if not np.any(ok_st):
        return None

    idx_ok = np.nonzero(ok_st)[0]
    xyz_st = radec_to_unit_xyz(ra_s[idx_ok], dec_s[idx_ok])
    _, qi = _QSO_TREE.query(xyz_st, k=1, distance_upper_bound=chord_from_arcsec(0.75))
    m_q = qi < len(_QSO_DATA["z"])
    if not np.any(m_q):
        return None

    sel = idx_ok[m_q]
    qi_m = qi[m_q]

    ra_q = ra_s[sel]
    dec_q = dec_s[sel]
    x_q = st["X"].to_numpy(zero_copy_only=False)[sel].astype(np.float64)
    y_q = st["Y"].to_numpy(zero_copy_only=False)[sel].astype(np.float64)
    ccd_q = st["CCD_NB"].to_numpy(zero_copy_only=False)[sel].astype(np.int16)
    ts_q = t_star[sel]
    tp_q = t_psf[sel]
    dt_q = (ts_q - tp_q) / tp_q
    dg1_q = (st["HSM_G1_STAR"].to_numpy(zero_copy_only=False)[sel] - st["HSM_G1_PSF"].to_numpy(zero_copy_only=False)[sel]).astype(np.float64)
    dg2_q = (st["HSM_G2_STAR"].to_numpy(zero_copy_only=False)[sel] - st["HSM_G2_PSF"].to_numpy(zero_copy_only=False)[sel]).astype(np.float64)
    dr4_q = (st["HSM_RHO4_STAR"].to_numpy(zero_copy_only=False)[sel] - st["HSM_RHO4_PSF"].to_numpy(zero_copy_only=False)[sel]).astype(np.float64)
    mag_q = mag_s[sel]
    snr_q = st["SNR"].to_numpy(zero_copy_only=False)[sel].astype(np.float64)
    acc_q = st["ACCEPTED"].to_numpy(zero_copy_only=False)[sel].astype(np.int8)

    # Match to UNIONS comprehensive GAAP 1.0" photometry for exact (g-r, r-i) on the same photometric system as stars!
    comp_cols = [
        "XWIN_WORLD", "YWIN_WORLD",
        "MAG_GAAP_1p0_g", "MAG_GAAP_1p0_r", "MAG_GAAP_1p0_i",
        "FLAG_GAAP_1p0_g", "FLAG_GAAP_1p0_r", "FLAG_GAAP_1p0_i",
        "EXTINCTION_g", "EXTINCTION_r", "EXTINCTION_i",
    ]
    comp = pq.read_table(comp_path, columns=comp_cols)
    ra_c = comp["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec_c = comp["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    g10 = _clean_mag(comp["MAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False), comp["FLAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False), comp["EXTINCTION_g"].to_numpy(zero_copy_only=False))
    r10 = _clean_mag(comp["MAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False), comp["FLAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False), comp["EXTINCTION_r"].to_numpy(zero_copy_only=False))
    i10 = _clean_mag(comp["MAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False), comp["FLAG_GAAP_1p0_i"].to_numpy(zero_copy_only=False), comp["EXTINCTION_i"].to_numpy(zero_copy_only=False))

    ctree = cKDTree(radec_to_unit_xyz(ra_c, dec_c))
    _, ci = ctree.query(radec_to_unit_xyz(ra_q, dec_q), k=1, distance_upper_bound=chord_from_arcsec(0.5))
    has_c = ci < len(ra_c)
    gr_u = np.where(has_c, g10[np.minimum(ci, len(ra_c) - 1)] - r10[np.minimum(ci, len(ra_c) - 1)], np.nan)
    ri_u = np.where(has_c, r10[np.minimum(ci, len(ra_c) - 1)] - i10[np.minimum(ci, len(ra_c) - 1)], np.nan)

    return {
        "targetid": _QSO_DATA["targetid"][qi_m],
        "z": _QSO_DATA["z"][qi_m].astype(np.float32),
        "is_dr1_lss": _QSO_DATA["is_dr1_lss"][qi_m].astype(np.int8),
        "is_psf_morph": _QSO_DATA["is_psf_morph"][qi_m].astype(np.int8),
        "gr_desi": _QSO_DATA["gr_desi"][qi_m].astype(np.float32),
        "ra": ra_q.astype(np.float64),
        "dec": dec_q.astype(np.float64),
        "x": x_q.astype(np.float32),
        "y": y_q.astype(np.float32),
        "ccd": ccd_q,
        "t_star": ts_q.astype(np.float32),
        "t_psf": tp_q.astype(np.float32),
        "dt_rel": dt_q.astype(np.float32),
        "dg1": dg1_q.astype(np.float32),
        "dg2": dg2_q.astype(np.float32),
        "drho4": dr4_q.astype(np.float32),
        "mag": mag_q.astype(np.float32),
        "snr": snr_q.astype(np.float32),
        "accepted": acc_q,
        "gr_unions": gr_u.astype(np.float32),
        "ri_unions": ri_u.astype(np.float32),
    }


def _obj_clustered_mean_se(y: np.ndarray, obj_id: np.ndarray) -> tuple[float, float, int, int]:
    """Mean and object-clustered standard error accounting for multi-exposure repeats."""
    n = len(y)
    if n < 2:
        return float("nan"), float("nan"), int(n), int(len(np.unique(obj_id))) if n > 0 else 0
    mu = float(np.mean(y))
    _, inv = np.unique(obj_id, return_inverse=True)
    g = int(np.max(inv) + 1)
    if g < 2:
        return mu, float(np.std(y, ddof=1) / np.sqrt(n)), int(n), g
    s = np.bincount(inv, weights=y - mu)
    se = float(np.sqrt(g / (g - 1.0) * np.sum(s * s)) / n)
    return mu, se, int(n), g


def _load_dr1_north_h225() -> dict[str, np.ndarray]:
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))
    cols = ["m_right_ascension", "m_declination", "m_point_like_prob", "m_spurious_flag"]
    out: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            for c in cols:
                out[c].append(np.asarray(d[c]))
    return {c: np.concatenate(v) for c, v in out.items()}


def main() -> None:
    global _QSO_TREE, _QSO_DATA
    t0 = time.time()

    if OUT_NPZ.exists():
        print(f"[Burst 14 Stage 2] Loading cached matched DESI QSO table {OUT_NPZ}...", flush=True)
        npz_d = np.load(OUT_NPZ)
        cat = {k: npz_d[k] for k in npz_d.files}
        n_raw = len(cat["z"])
        n_uniq_raw = len(np.unique(cat["targetid"]))
        print(f"[Burst 14 Stage 2] Loaded {n_raw:,} QSO-exposures ({n_uniq_raw:,} unique DESI QSOs)", flush=True)
    else:
        print("[Burst 14 Stage 2] Loading DESI DR1 LSS clustering QSO target IDs...", flush=True)
        lss_ids_list = []
        for p in [DESI_DR1_NGC, DESI_DR1_SGC]:
            with fits.open(p, memmap=True) as h:
                lss_ids_list.append(np.asarray(h[1].data["TARGETID"], dtype=np.int64))
        lss_ids = np.unique(np.concatenate(lss_ids_list))
        print(f"[Burst 14 Stage 2] DESI DR1 LSS clustering QSOs: {len(lss_ids):,}", flush=True)

        print("[Burst 14 Stage 2] Loading DESI spectroscopic QSO catalog (SPECTYPE=='QSO', ZWARN==0)...", flush=True)
        with fits.open(DESI_QSO_FULL, memmap=True) as h:
            d = h[1].data
            sp = np.asarray(d["SPECTYPE"])
            zw = np.asarray(d["ZWARN"])
            z = np.asarray(d["Z_RR"], dtype=np.float64)
            ra = np.asarray(d["RA"], dtype=np.float64)
            dec = np.asarray(d["DEC"], dtype=np.float64)
            ok = (sp == "QSO") & (zw == 0) & np.isfinite(z) & (z > 0.05) & (z < 5.5) & np.isfinite(ra) & np.isfinite(dec)
            tid = np.asarray(d["TARGETID"][ok], dtype=np.int64)
            z_ok = z[ok]
            ra_ok = ra[ok]
            dec_ok = dec[ok]
            morph = np.asarray(d["MORPHTYPE"][ok])
            is_psf = np.array([str(m).strip() == "PSF" for m in morph], dtype=np.int8)
            fg = np.asarray(d["FLUX_G"][ok], dtype=np.float64) / np.maximum(np.asarray(d["MW_TRANSMISSION_G"][ok], dtype=np.float64), 1e-6)
            fr = np.asarray(d["FLUX_R"][ok], dtype=np.float64) / np.maximum(np.asarray(d["MW_TRANSMISSION_R"][ok], dtype=np.float64), 1e-6)
            gr_desi = np.where((fg > 0) & (fr > 0), -2.5 * np.log10(np.maximum(fg, 1e-12) / np.maximum(fr, 1e-12)), np.nan)
            is_lss = np.isin(tid, lss_ids).astype(np.int8)

        print(f"[Burst 14 Stage 2] Building KD-tree for {len(z_ok):,} DESI spectroscopic QSOs...", flush=True)
        _QSO_TREE = cKDTree(radec_to_unit_xyz(ra_ok, dec_ok))
        _QSO_DATA = {
            "targetid": tid,
            "z": z_ok,
            "is_dr1_lss": is_lss,
            "is_psf_morph": is_psf,
            "gr_desi": gr_desi,
        }

        star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=5/Dir=*/*.parquet"))
        print(f"[Burst 14 Stage 2] Cross-matching {len(star_files)} UNIONS PSFEx star shards...", flush=True)

        chunks: list[dict[str, np.ndarray]] = []
        n_workers = min(8, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_match_shard, star_files, chunksize=12):
                if res is not None:
                    chunks.append(res)

        cat = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        n_raw = len(cat["z"])
        n_uniq_raw = len(np.unique(cat["targetid"]))
        print(f"[Burst 14 Stage 2] Matched {n_raw:,} QSO-exposures ({n_uniq_raw:,} unique DESI QSOs) in {time.time()-t0:.1f}s", flush=True)

        OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT_NPZ, **cat)

    # Clean analysis mask matching Burst 12 star domain (except color allows blue QSOs down to g-r = -0.5)
    gr_use = np.where(np.isfinite(cat["gr_unions"]), cat["gr_unions"], cat["gr_desi"]).astype(np.float64)
    has_unions_gr = np.isfinite(cat["gr_unions"])
    mag = cat["mag"].astype(np.float64)
    dt = cat["dt_rel"].astype(np.float64)
    dg1 = cat["dg1"].astype(np.float64)
    dg2 = cat["dg2"].astype(np.float64)
    z_q = cat["z"].astype(np.float64)
    tid_q = cat["targetid"]
    ccd_q = cat["ccd"].astype(np.int32)
    _, _, r_fp, phi_fp = megacam_focal_plane_coords(ccd_q, cat["x"], cat["y"])
    dg_t, dg_x = project_radial_tangential_ellipticity(dg1, dg2, phi_fp)
    _, _, reg_q = megacam_ccd_grid_position(ccd_q)

    ok = (
        (cat["accepted"] == 1)
        & np.isfinite(dt) & (np.abs(dt) < 0.15)
        & np.isfinite(dg1) & (np.abs(dg1) < 0.10)
        & np.isfinite(dg2) & (np.abs(dg2) < 0.10)
        & np.isfinite(gr_use) & (gr_use > -0.5) & (gr_use < 1.8)
        & (mag >= 18.0) & (mag <= 22.0)
    )

    # Load Burst 12 BFE curve (40 bins over 18..22) and star (g-r) distribution for exact BFE control & zero-free-param prediction!
    with open(BURST12_S1_JSON) as f:
        b12 = json.load(f)
    alpha_eff = float(b12["alpha_eff_fits"]["all_stars_np_ctrl"]["alpha_eff"])
    bfe_mids = np.array(b12["mag_40bin_bfe_profile"]["mag_mid"], dtype=np.float64)
    bfe_dt = np.array(b12["mag_40bin_bfe_profile"]["dt_mean"], dtype=np.float64)
    # Properly zero-point anchor BFE-controlled excess relative to the 7.64M UNIONS PSF star baseline:
    #   dt_excess = (dt_qso - f_BFE(MAG_qso)) - <dt_star - f_BFE(MAG_star)>_stars
    # Because bfe_dt was anchored to 0 at MAG=22.0, subtracting <dt_ctrl>_stars removes the exact
    # global zero-point offset so QSOs are directly comparable to zero-free-parameter predictions!
    gc = b12["gr_14bin_curve"]
    gc_n = np.array([r["n"] for r in gc], dtype=np.float64)
    dt_ctrl_star_mean = float(np.sum(gc_n * np.array([r["dt_ctrl_mean"] for r in gc])) / np.sum(gc_n))
    dt_ctrl_star_med = float(np.sum(gc_n * np.array([r["dt_ctrl_med"] for r in gc])) / np.sum(gc_n))
    bfe_at_qso = np.interp(np.clip(mag, bfe_mids[0], bfe_mids[-1]), bfe_mids, bfe_dt)
    dt_bfe_ctrl = (dt - bfe_at_qso) - dt_ctrl_star_mean
    dt_bfe_ctrl_med_ref = (dt - bfe_at_qso) - dt_ctrl_star_med

    # Load UNIONS PSF star (g-r) samples from Burst 11/12
    b11 = np.load(BURST11_S1_NPZ)
    star_gr_all = b11["stars_all_gr"].astype(np.float64)
    star_gr_med = float(np.median(star_gr_all))
    star_gr_mean = float(np.mean(star_gr_all))

    # Zero-free-parameter predictions using MegacamSEDLibrary (alpha_eff=-0.4293 vs Kolmogorov=-0.2000)
    sed_lib = load_megacam_sed_library()
    dt_pred_emp, t_star_emp = predict_qso_chromatic_dt_rel(
        gr_use, star_gr_samples=star_gr_all, alpha_eff=alpha_eff, zenith_deg=35.0, sed_lib=sed_lib
    )
    dt_pred_kolm, t_star_kolm = predict_qso_chromatic_dt_rel(
        gr_use, star_gr_samples=star_gr_all, alpha_eff=-0.20, zenith_deg=35.0, sed_lib=sed_lib
    )
    # Also linear BFE-deconfounded empirical star slope prediction: slope * (gr_qso - mean(gr_star))
    star_slope_ctrl = float(b12["bfe_vs_chromaticity_headline"]["np_mag_ctrl_dt_slope_per_mag"])
    dt_pred_lin = star_slope_ctrl * (gr_use - star_gr_mean)

    # Euclid DR1 Wide North (north_h225, 183.9 deg^2, ZERO Q1) point-source purity cross-check!
    print("[Burst 14 Stage 2] Cross-checking DESI QSOs against Euclid DR1 north_h225 (ZERO Q1)...", flush=True)
    dr1 = _load_dr1_north_h225()
    ra_min, ra_max = float(np.min(dr1["m_right_ascension"])), float(np.max(dr1["m_right_ascension"]))
    dec_min, dec_max = float(np.min(dr1["m_declination"])), float(np.max(dr1["m_declination"]))
    in_dr1_box = ok & (cat["ra"] >= ra_min) & (cat["ra"] <= ra_max) & (cat["dec"] >= dec_min) & (cat["dec"] <= dec_max)
    dr1_qso_summary: dict[str, Any] = {"n_obs_in_box": int(np.sum(in_dr1_box))}
    if np.any(in_dr1_box):
        idx_b = np.nonzero(in_dr1_box)[0]
        tree_dr1 = cKDTree(radec_to_unit_xyz(dr1["m_right_ascension"], dr1["m_declination"]))
        _, di = tree_dr1.query(
            radec_to_unit_xyz(cat["ra"][idx_b], cat["dec"][idx_b]),
            k=1,
            distance_upper_bound=chord_from_arcsec(1.0),
        )
        m_d = di < len(dr1["m_right_ascension"])
        idx_m = idx_b[m_d]
        di_m = di[m_d]
        plp = dr1["m_point_like_prob"][di_m]
        spur = dr1["m_spurious_flag"][di_m]
        is_pure_pt = (plp > 0.90) & (spur == 0)

        def _summ_dr1(mask_local: np.ndarray) -> dict[str, Any]:
            im = idx_m[mask_local]
            if len(im) == 0:
                return {"n_obs": 0, "n_obj": 0}
            mu_raw, se_raw, n_o, n_u = _obj_clustered_mean_se(dt[im], tid_q[im])
            mu_bfe, se_bfe, _, _ = _obj_clustered_mean_se(dt_bfe_ctrl[im], tid_q[im])
            return {
                "n_obs": n_o,
                "n_obj": n_u,
                "mean_gr": float(np.mean(gr_use[im])),
                "mean_z": float(np.mean(z_q[im])),
                "obs_dt_raw": mu_raw,
                "obs_dt_raw_se": se_raw,
                "obs_dt_bfe_ctrl": mu_bfe,
                "obs_dt_bfe_ctrl_se": se_bfe,
                "pred_emp_alpha": float(np.mean(dt_pred_emp[im])),
                "pred_kolm": float(np.mean(dt_pred_kolm[im])),
                "pred_lin_star": float(np.mean(dt_pred_lin[im])),
                "resid_obs_minus_emp": float(mu_bfe - np.mean(dt_pred_emp[im])),
            }

        dr1_qso_summary["n_matched_obs"] = int(len(idx_m))
        dr1_qso_summary["n_matched_obj"] = int(len(np.unique(tid_q[idx_m])))
        dr1_qso_summary["purity_all_z"] = float(np.mean(is_pure_pt))
        dr1_qso_summary["purity_low_z_lt_0p8"] = float(np.mean(is_pure_pt[z_q[idx_m] < 0.8])) if np.any(z_q[idx_m] < 0.8) else float("nan")
        dr1_qso_summary["purity_mid_z_0p8_1p5"] = float(np.mean(is_pure_pt[(z_q[idx_m] >= 0.8) & (z_q[idx_m] < 1.5)])) if np.any((z_q[idx_m] >= 0.8) & (z_q[idx_m] < 1.5)) else float("nan")
        dr1_qso_summary["purity_high_z_ge_1p5"] = float(np.mean(is_pure_pt[z_q[idx_m] >= 1.5])) if np.any(z_q[idx_m] >= 1.5) else float("nan")
        dr1_qso_summary["all_matched"] = _summ_dr1(np.ones(len(idx_m), dtype=bool))
        dr1_qso_summary["dr1_pure_point_all_z"] = _summ_dr1(is_pure_pt)
        dr1_qso_summary["dr1_pure_point_high_z_ge_0p8"] = _summ_dr1(is_pure_pt & (z_q[idx_m] >= 0.8))
        dr1_qso_summary["dr1_pure_point_high_z_ge_1p5"] = _summ_dr1(is_pure_pt & (z_q[idx_m] >= 1.5))

    def _summarize_subset(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"n_obs": 0, "n_obj": 0}
        mu_raw, se_raw, n_o, n_u = _obj_clustered_mean_se(dt[mask], tid_q[mask])
        mu_bfe, se_bfe, _, _ = _obj_clustered_mean_se(dt_bfe_ctrl[mask], tid_q[mask])
        mu_g1, se_g1, _, _ = _obj_clustered_mean_se(dg1[mask], tid_q[mask])
        mu_g2, se_g2, _, _ = _obj_clustered_mean_se(dg2[mask], tid_q[mask])
        mu_gt, se_gt, _, _ = _obj_clustered_mean_se(dg_t[mask], tid_q[mask])
        p_emp = float(np.mean(dt_pred_emp[mask]))
        p_kol = float(np.mean(dt_pred_kolm[mask]))
        p_lin = float(np.mean(dt_pred_lin[mask]))
        return {
            "n_obs": n_o,
            "n_obj": n_u,
            "mean_z": float(np.mean(z_q[mask])),
            "mean_gr": float(np.mean(gr_use[mask])),
            "mean_mag": float(np.mean(mag[mask])),
            "obs_dt_raw": mu_raw,
            "obs_dt_raw_se": se_raw,
            "obs_dt_bfe_ctrl": mu_bfe,
            "obs_dt_bfe_ctrl_se": se_bfe,
            "obs_dt_bfe_ctrl_median": float(np.median(dt_bfe_ctrl_med_ref[mask])),
            "obs_dg1": mu_g1,
            "obs_dg1_se": se_g1,
            "obs_dg2": mu_g2,
            "obs_dg2_se": se_g2,
            "obs_dg_t": mu_gt,
            "obs_dg_t_se": se_gt,
            "pred_emp_alpha": p_emp,
            "pred_kolm": p_kol,
            "pred_lin_star": p_lin,
            "resid_bfe_minus_emp": float(mu_bfe - p_emp),
            "resid_bfe_minus_kolm": float(mu_bfe - p_kol),
            "frac_explained_by_emp": float(p_emp / mu_bfe) if abs(mu_bfe) > 1e-6 else float("nan"),
            "frac_explained_by_kolm": float(p_kol / mu_bfe) if abs(mu_bfe) > 1e-6 else float("nan"),
        }

    # Main subsets
    subsets = {
        "all_clean_qso": ok,
        "unions_phot_clean_qso": ok & has_unions_gr,
        "dr1_lss_qso_0p8_3p5": ok & (cat["is_dr1_lss"] == 1),
        "dr1_lss_psf_morph_blue_0_0p4": ok & (cat["is_dr1_lss"] == 1) & (cat["is_psf_morph"] == 1) & (gr_use >= 0.0) & (gr_use <= 0.4),
        "high_z_ge_1p5_psf_morph": ok & (z_q >= 1.5) & (cat["is_psf_morph"] == 1),
        "high_z_ge_1p5_psf_bright_lt_20": ok & (z_q >= 1.5) & (cat["is_psf_morph"] == 1) & (mag < 20.0),
        "high_z_ge_1p5_psf_faint_gt_20p5": ok & (z_q >= 1.5) & (cat["is_psf_morph"] == 1) & (mag > 20.5),
        "low_z_lt_0p8": ok & (z_q < 0.8),
        "faint_bfe_free_20p5_22": ok & (z_q >= 0.8) & (cat["is_psf_morph"] == 1) & (mag >= 20.5) & (mag <= 22.0),
    }
    subset_results = {k: _summarize_subset(m) for k, m in subsets.items()}

    # Redshift tomography of QSO dT/T (clean PSF-morphology QSOs)
    z_edges = [0.1, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.4, 2.9, 3.6]
    z_bins_out = []
    for zlo, zhi in zip(z_edges[:-1], z_edges[1:]):
        m = ok & (cat["is_psf_morph"] == 1) & (z_q >= zlo) & (z_q < zhi)
        s = _summarize_subset(m)
        s["z_lo"] = float(zlo)
        s["z_hi"] = float(zhi)
        z_bins_out.append(s)

    # Color (g-r) bins for high-z (z >= 1.2, PSF morph) QSOs -> direct chromatic slope on pure QSOs!
    gr_edges = [-0.2, 0.0, 0.15, 0.30, 0.45, 0.65, 0.90, 1.30]
    gr_bins_out = []
    for glo, ghi in zip(gr_edges[:-1], gr_edges[1:]):
        m = ok & (z_q >= 1.2) & (cat["is_psf_morph"] == 1) & (gr_use >= glo) & (gr_use < ghi)
        s = _summarize_subset(m)
        s["gr_lo"] = float(glo)
        s["gr_hi"] = float(ghi)
        gr_bins_out.append(s)

    # Focal-plane regions for high-z (z >= 1.2, PSF morph) QSOs -> independent check of Aim 1!
    reg_names = ["inner_rows_1_2", "outer_rows_0_3", "ears_36_39"]
    fp_regions_out = {}
    for ri, rname in enumerate(reg_names):
        m = ok & (z_q >= 1.2) & (cat["is_psf_morph"] == 1) & (reg_q == ri)
        fp_regions_out[rname] = _summarize_subset(m)

    out = {
        "meta": {
            "burst": "delta_burst14_stage2_desi_qso_verification",
            "n_matched_obs_raw": int(n_raw),
            "n_matched_obj_raw": int(n_uniq_raw),
            "n_clean_obs": int(np.sum(ok)),
            "n_clean_obj": int(len(np.unique(tid_q[ok]))),
            "alpha_eff_burst12": alpha_eff,
            "star_gr_mean": star_gr_mean,
            "star_gr_median": star_gr_med,
            "star_slope_ctrl": star_slope_ctrl,
            "euclid_dr1_only": True,
            "blinding_wall": "DESI_QSO_AND_STAR_PSF_ONLY_ZERO_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "subsets": subset_results,
        "z_bins_psf_morph": z_bins_out,
        "gr_bins_highz_psf_morph": gr_bins_out,
        "focal_plane_regions_highz": fp_regions_out,
        "euclid_dr1_north_h225_qso_purity": dr1_qso_summary,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    hz = subset_results["high_z_ge_1p5_psf_morph"]
    bl = subset_results["dr1_lss_psf_morph_blue_0_0p4"]
    print(
        f"[Burst 14 Stage 2] DONE in {time.time()-t0:.1f}s | "
        f"High-z (z>=1.5, PSF) n={hz['n_obs']:,} ({hz['n_obj']:,} QSOs, <g-r>={hz['mean_gr']:.3f}): "
        f"obs(BFE-ctrl)={1e3*hz['obs_dt_bfe_ctrl']:+.3f} +/- {1e3*hz['obs_dt_bfe_ctrl_se']:.3f}e-3 | "
        f"pred(alpha=-0.429)={1e3*hz['pred_emp_alpha']:+.3f}e-3 ({100*hz['frac_explained_by_emp']:.1f}%) | "
        f"pred(Kolm)={1e3*hz['pred_kolm']:+.3f}e-3 ({100*hz['frac_explained_by_kolm']:.1f}%)",
        flush=True,
    )
    print(
        f"[Burst 14 Stage 2] Blue DR1 LSS QSOs (0<g-r<0.4): n={bl['n_obs']:,} ({bl['n_obj']:,} QSOs): "
        f"obs={1e3*bl['obs_dt_bfe_ctrl']:+.3f} +/- {1e3*bl['obs_dt_bfe_ctrl_se']:.3f}e-3 vs "
        f"pred(emp)={1e3*bl['pred_emp_alpha']:+.3f}e-3 (resid={1e3*bl['resid_bfe_minus_emp']:+.3f}e-3)",
        flush=True,
    )
    if "purity_high_z_ge_1p5" in dr1_qso_summary:
        p15 = dr1_qso_summary["dr1_pure_point_high_z_ge_1p5"]
        print(
            f"[Burst 14 Stage 2] Euclid DR1 north_h225 purity (z>=1.5): {100*dr1_qso_summary['purity_high_z_ge_1p5']:.2f}% | "
            f"DR1-pure z>=1.5 (n={p15['n_obs']}, {p15['n_obj']} QSOs): "
            f"obs={1e3*p15['obs_dt_bfe_ctrl']:+.3f} +/- {1e3*p15['obs_dt_bfe_ctrl_se']:.3f}e-3 vs "
            f"pred(emp)={1e3*p15['pred_emp_alpha']:+.3f}e-3",
            flush=True,
        )


if __name__ == "__main__":
    main()
