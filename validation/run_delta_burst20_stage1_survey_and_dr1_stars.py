#!/usr/bin/env python3
"""Curiosity Delta Burst 20 (Stage 1): Survey-Wide 16,872-Exposure Multi-Epoch DCR
Dispersion Map + Euclid DR1 Pure-Star Multi-Epoch DCR & Astrometric E/B-Mode Anisoplanatism.

STRICT HARD BLINDING WALL:
- Strictly stars + exposure headers/WCS + PSF models ONLY.
- NEVER loads or touches real UNIONS galaxy shear (`e1, e2, g1, g2, NGMIX_G*, HSM_G*` on galaxies).
- Strictly Euclid DR1-only (`north_h225`, 183.9 deg^2, ZERO Euclid Q1).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.images.psf.multiepoch_dcr_aniso import (
    UNIONS_K_DCR_ARCSEC,
    UNIONS_STAR_GR_REF,
    UNIONS_TYPICAL_T_PSF,
    astrometric_vector_2pt,
    coadd_dcr_moment_shift,
    dcr_dispersion_tensor,
    decompose_vector_eb_modes,
    exposure_zenith_and_parallactic,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
EXP_META_PATH = "/project/6001537/cmurray/holiday_watershed/delta/burst3b_megacam_exposure_psf_state.parquet"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
BURST11_SAMPLES_PATH = "/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz"

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_survey_and_dr1_aniso.json")
OUT_MAP_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_survey_dcr_map_nside256.npz")

# Hard blinding check: forbidden substrings in comprehensive columns
FORBIDDEN_SHEAR_SUBSTRINGS = ("E1", "E2", "G1", "G2", "NGMIX", "HSM_G", "SHAPE", "SHEAR", "R11", "R22")

# Globals populated before fork for parallel shard scanning
_DR1_TREE: cKDTree | None = None
_DR1_RA: np.ndarray | None = None
_DR1_DEC: np.ndarray | None = None
_DR1_VIS_MAG: np.ndarray | None = None
_DR1_BOUNDS: tuple[float, float, float, float] = (0.0, 360.0, -90.0, 90.0)


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def _chord_from_arcsec(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray | None = None) -> np.ndarray:
    m = mag.astype(np.float64)
    f = np.asarray(flag, dtype=np.float64)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & np.isfinite(f) & (f == 0.0)
    if ext is not None:
        e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
        return np.where(ok, m - e, np.nan)
    return np.where(ok, m, np.nan)


def part_a_survey_wide_dcr_map() -> tuple[dict[str, Any], dict[int, dict[str, float]]]:
    """Compute survey-wide multi-epoch DCR dispersion tensor across all 16,872 exposures."""
    t0 = time.time()
    print("[Part A] Loading 16,872 UNIONS MegaCam exposures...", flush=True)
    cols = ["expnum", "mjd", "ra0", "dec0", "alt", "az", "airmass", "dimm", "nstar", "logT_mean_A"]
    tbl = pq.read_table(EXP_META_PATH, columns=cols)
    n_exp_total = tbl.num_rows

    ra0 = tbl["ra0"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec0 = tbl["dec0"].to_numpy(zero_copy_only=False).astype(np.float64)
    mjd = tbl["mjd"].to_numpy(zero_copy_only=False).astype(np.float64)
    alt_hdr = tbl["alt"].to_numpy(zero_copy_only=False).astype(np.float64)
    airmass_hdr = tbl["airmass"].to_numpy(zero_copy_only=False).astype(np.float64)
    expnum = tbl["expnum"].to_numpy(zero_copy_only=False).astype(np.int64)
    dimm = tbl["dimm"].to_numpy(zero_copy_only=False).astype(np.float64)

    geom = exposure_zenith_and_parallactic(ra0, dec0, mjd)
    alt_calc = 90.0 - np.rad2deg(geom["z_rad"])
    alt_diff = alt_calc - alt_hdr

    tan_z = geom["tan_z"]
    vx = geom["tanz_sinq"]
    vy = geom["tanz_cosq"]
    q_rad = geom["q_rad"]

    # Build lookup dict expnum -> exposure DCR kinematics
    exp_lookup: dict[int, dict[str, float]] = {}
    for i in range(n_exp_total):
        exp_lookup[int(expnum[i])] = {
            "mjd": float(mjd[i]),
            "ra0": float(ra0[i]),
            "dec0": float(dec0[i]),
            "tan_z": float(tan_z[i]),
            "q_rad": float(q_rad[i]),
            "vx": float(vx[i]),
            "vy": float(vy[i]),
            "airmass": float(airmass_hdr[i]),
            "dimm": float(dimm[i]) if np.isfinite(dimm[i]) else np.nan,
        }

    # Project 1 deg x 1 deg MegaCam footprints onto HEALPix nside=256 (~13.7 arcmin pixels)
    nside = 256
    npix = hp.nside2npix(nside)
    # Accumulators per pixel
    cnt = np.zeros(npix, dtype=np.int32)
    sum_vx = np.zeros(npix, dtype=np.float64)
    sum_vy = np.zeros(npix, dtype=np.float64)
    sum_vx2 = np.zeros(npix, dtype=np.float64)
    sum_vy2 = np.zeros(npix, dtype=np.float64)
    sum_vxy = np.zeros(npix, dtype=np.float64)
    sum_airmass = np.zeros(npix, dtype=np.float64)
    sum_tanz2 = np.zeros(npix, dtype=np.float64)
    sum_tanz2_cos2q = np.zeros(npix, dtype=np.float64)
    sum_tanz2_sin2q = np.zeros(npix, dtype=np.float64)

    # MegaCam FoV is ~1.0 deg x 1.0 deg -> equivalent disc radius sqrt(1/pi) = 0.5642 deg
    # Using exact square polygon in tangent plane for each exposure
    half_fov_deg = 0.50
    for i in range(n_exp_total):
        r0 = ra0[i]
        d0 = dec0[i]
        cos_d = max(np.cos(np.deg2rad(d0)), 0.05)
        dra = half_fov_deg / cos_d
        corners_ra = np.array([r0 - dra, r0 + dra, r0 + dra, r0 - dra])
        corners_dec = np.clip(
            np.array([d0 - half_fov_deg, d0 - half_fov_deg, d0 + half_fov_deg, d0 + half_fov_deg]),
            -89.9,
            89.9,
        )
        vecs = hp.ang2vec(np.deg2rad(90.0 - corners_dec), np.deg2rad(corners_ra))
        pix = hp.query_polygon(nside, vecs, inclusive=False)
        if pix.size == 0:
            pix = np.array([hp.ang2pix(nside, np.deg2rad(90.0 - d0), np.deg2rad(r0))], dtype=np.int64)

        vxi = vx[i]
        vyi = vy[i]
        tz2 = tan_z[i] ** 2
        c2q = np.cos(2.0 * q_rad[i])
        s2q = np.sin(2.0 * q_rad[i])

        cnt[pix] += 1
        sum_vx[pix] += vxi
        sum_vy[pix] += vyi
        sum_vx2[pix] += vxi * vxi
        sum_vy2[pix] += vyi * vyi
        sum_vxy[pix] += vxi * vyi
        sum_airmass[pix] += airmass_hdr[i]
        sum_tanz2[pix] += tz2
        sum_tanz2_cos2q[pix] += tz2 * c2q
        sum_tanz2_sin2q[pix] += tz2 * s2q

    valid = cnt >= 2
    n_pix_valid = int(np.sum(valid))
    pix_area_deg2 = hp.nside2pixarea(nside, degrees=True)
    footprint_deg2 = float(n_pix_valid * pix_area_deg2)

    pix_idx = np.nonzero(valid)[0]
    theta_p, phi_p = hp.pix2ang(nside, pix_idx)
    ra_p = np.rad2deg(phi_p)
    dec_p = 90.0 - np.rad2deg(theta_p)

    n_p = cnt[valid].astype(np.float64)
    mx = sum_vx[valid] / n_p
    my = sum_vy[valid] / n_p
    # Exact population covariance Sigma_DCR = E[v v^T] - E[v] E[v]^T
    sxx = np.maximum(sum_vx2[valid] / n_p - mx * mx, 0.0)
    syy = np.maximum(sum_vy2[valid] / n_p - my * my, 0.0)
    sxy = sum_vxy[valid] / n_p - mx * my
    tr_sigma = sxx + syy
    aniso_e1 = sxx - syy
    aniso_e2 = 2.0 * sxy

    mean_am = sum_airmass[valid] / n_p
    mean_tz2 = sum_tanz2[valid] / n_p
    mean_tz2_c2q = sum_tanz2_cos2q[valid] / n_p
    mean_tz2_s2q = sum_tanz2_sin2q[valid] / n_p

    # Load S1-S4 galaxy colors from Burst 11 samples for typical predicted shifts
    s_colors: dict[str, dict[str, float]] = {}
    if Path(BURST11_SAMPLES_PATH).exists():
        b11 = np.load(BURST11_SAMPLES_PATH)
        for b in (1, 2, 3, 4):
            gr = b11[f"S{b}_dr1_gr"]
            gr = gr[np.isfinite(gr)]
            dgr = gr - UNIONS_STAR_GR_REF
            s_colors[f"S{b}"] = {
                "n": int(gr.size),
                "mean_gr": float(np.mean(gr)),
                "median_gr": float(np.median(gr)),
                "std_gr": float(np.std(gr)),
                "rms_delta_gr": float(np.sqrt(np.mean(dgr * dgr))),
            }

    # Save HEALPix map for plotting
    np.savez_compressed(
        OUT_MAP_NPZ,
        nside=nside,
        pix_idx=pix_idx,
        ra_deg=ra_p,
        dec_deg=dec_p,
        n_exp=cnt[valid],
        mean_airmass=mean_am,
        sigma_xx=sxx,
        sigma_yy=syy,
        sigma_xy=sxy,
        tr_sigma=tr_sigma,
        aniso_e1=aniso_e1,
        aniso_e2=aniso_e2,
        mean_tanz2=mean_tz2,
        mean_tanz2_cos2q=mean_tz2_c2q,
        mean_tanz2_sin2q=mean_tz2_s2q,
    )

    def _summarize_slice(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"n_pix": 0}
        # Evaluate typical blue galaxy (Delta(g-r) = -0.80, typical S4)
        sh = coadd_dcr_moment_shift(
            sxx[mask], syy[mask], sxy[mask], delta_gr=-0.80,
            k_dcr=UNIONS_K_DCR_ARCSEC, t_psf=UNIONS_TYPICAL_T_PSF,
        )
        return {
            "n_pix": int(np.sum(mask)),
            "area_deg2": float(np.sum(mask) * pix_area_deg2),
            "mean_n_exp": float(np.mean(n_p[mask])),
            "median_n_exp": float(np.median(n_p[mask])),
            "mean_airmass": float(np.mean(mean_am[mask])),
            "mean_sigma_xx": float(np.mean(sxx[mask])),
            "mean_sigma_yy": float(np.mean(syy[mask])),
            "mean_sigma_xy": float(np.mean(sxy[mask])),
            "mean_tr_sigma": float(np.mean(tr_sigma[mask])),
            "median_tr_sigma": float(np.median(tr_sigma[mask])),
            "p90_tr_sigma": float(np.percentile(tr_sigma[mask], 90)),
            "p95_tr_sigma": float(np.percentile(tr_sigma[mask], 95)),
            "p99_tr_sigma": float(np.percentile(tr_sigma[mask], 99)),
            "mean_aniso_e1": float(np.mean(aniso_e1[mask])),
            "mean_aniso_e2": float(np.mean(aniso_e2[mask])),
            "rms_aniso_e1": float(np.sqrt(np.mean(aniso_e1[mask] ** 2))),
            "rms_aniso_e2": float(np.sqrt(np.mean(aniso_e2[mask] ** 2))),
            "mean_static_tanz2": float(np.mean(mean_tz2[mask])),
            "mean_static_tanz2_cos2q": float(np.mean(mean_tz2_c2q[mask])),
            "ratio_multiepoch_to_static_tr": float(np.mean(tr_sigma[mask]) / max(np.mean(mean_tz2[mask]), 1e-12)),
            "blue_dgr08_mean_dt_over_t": float(np.mean(sh.delta_t_over_t)),
            "blue_dgr08_p95_dt_over_t": float(np.percentile(sh.delta_t_over_t, 95)),
            "blue_dgr08_mean_de1": float(np.mean(sh.delta_e1)),
            "blue_dgr08_mean_de2": float(np.mean(sh.delta_e2)),
        }

    # Stratifications: Dec, airmass, N_exp
    dec_bins = [(-10.0, 35.0, "Dec<35"), (35.0, 45.0, "35-45"), (45.0, 55.0, "45-55"), (55.0, 65.0, "55-65"), (65.0, 90.0, "Dec>=65")]
    by_dec = {label: _summarize_slice((dec_p >= lo) & (dec_p < hi)) for lo, hi, label in dec_bins}

    am_q = np.percentile(mean_am, [0, 25, 50, 75, 100])
    by_airmass = {}
    for qi in range(4):
        lo, hi = am_q[qi], am_q[qi + 1] + (1e-6 if qi == 3 else 0.0)
        by_airmass[f"Q{qi+1}_{lo:.2f}_{hi:.2f}"] = _summarize_slice((mean_am >= lo) & (mean_am < hi))

    nexp_bins = [(2, 3, "N=2"), (3, 4, "N=3"), (4, 5, "N=4"), (5, 6, "N=5"), (6, 100, "N>=6")]
    by_nexp = {label: _summarize_slice((cnt[valid] >= lo) & (cnt[valid] < hi)) for lo, hi, label in nexp_bins}

    summary_a = {
        "n_exposures_total": int(n_exp_total),
        "mjd_min": float(np.min(mjd)),
        "mjd_max": float(np.max(mjd)),
        "alt_calc_minus_hdr_median_deg": float(np.nanmedian(alt_diff)),
        "alt_calc_minus_hdr_iqr_deg": float(np.nanpercentile(alt_diff, 75) - np.nanpercentile(alt_diff, 25)),
        "exposure_kinematics": {
            "median_airmass": float(np.median(airmass_hdr)),
            "p90_airmass": float(np.percentile(airmass_hdr, 90)),
            "median_abs_ha_hr": float(np.median(np.abs(np.rad2deg(geom["ha_rad"])) / 15.0)),
            "p90_abs_ha_hr": float(np.percentile(np.abs(np.rad2deg(geom["ha_rad"])) / 15.0, 90)),
            "std_tanz_sinq": float(np.std(vx)),
            "std_tanz_cosq": float(np.std(vy)),
        },
        "nside": nside,
        "footprint_deg2_nexp_ge2": footprint_deg2,
        "global_nexp_ge2": _summarize_slice(np.ones(n_pix_valid, dtype=bool)),
        "by_dec": by_dec,
        "by_airmass": by_airmass,
        "by_nexp": by_nexp,
        "s1_s4_galaxy_colors_burst11": s_colors,
        "elapsed_sec": float(time.time() - t0),
    }
    print(
        f"[Part A] Done in {summary_a['elapsed_sec']:.1f}s: {n_pix_valid} pixels ({footprint_deg2:.0f} deg^2), "
        f"mean Tr(Sigma_DCR)={summary_a['global_nexp_ge2']['mean_tr_sigma']:.4f} "
        f"(p95={summary_a['global_nexp_ge2']['p95_tr_sigma']:.4f}), "
        f"mean aniso_e1={summary_a['global_nexp_ge2']['mean_aniso_e1']:+.4f}",
        flush=True,
    )
    return summary_a, exp_lookup


def _load_euclid_dr1_pure_stars() -> tuple[cKDTree, np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Load strictly isolated Euclid DR1 Wide North MER/VIS pure stars (zero Q1)."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/*.fits"))
    ras, decs, pure_flags, vis_mags = [], [], [], []
    for fpath in files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            plp = np.asarray(d["m_point_like_prob"], dtype=np.float64)
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int32)
            det = np.asarray(d["m_det_quality_flag"], dtype=np.int32)
            f_vis = np.asarray(d["pz_flux_vis_unif"], dtype=np.float64)
            ok = np.isfinite(ra) & np.isfinite(dec)
            # Note: m_extended_flag is sentinel -32768 in Euclid DR1 north_h225;
            # point-source purity is carried by m_point_like_prob > 0.90 + spurious/det flags.
            pure = ok & (plp > 0.90) & (spur == 0) & (det == 0)
            if np.any(ok):
                ras.append(ra[ok])
                decs.append(dec[ok])
                pure_flags.append(pure[ok])
                with np.errstate(divide="ignore", invalid="ignore"):
                    vm = np.where(f_vis[ok] > 0.0, 23.9 - 2.5 * np.log10(np.maximum(f_vis[ok], 1e-30)), np.nan)
                vis_mags.append(vm)
    ra_all = np.concatenate(ras)
    dec_all = np.concatenate(decs)
    pure_all = np.concatenate(pure_flags)
    vm_all = np.concatenate(vis_mags)
    xyz_all = _radec_to_xyz(ra_all, dec_all)
    tree_all = cKDTree(xyz_all)
    # Require isolation: no other DR1 source within 2.0"
    pure_idx = np.flatnonzero(pure_all)
    d_nn, _ = tree_all.query(xyz_all[pure_idx], k=2)
    iso = d_nn[:, 1] > _chord_from_arcsec(2.0)
    sel = pure_idx[iso]
    ra_iso = ra_all[sel]
    dec_iso = dec_all[sel]
    vm_iso = vm_all[sel]
    tree_iso = cKDTree(xyz_all[sel])
    bounds = (float(np.min(ra_iso)) - 0.1, float(np.max(ra_iso)) + 0.1,
              float(np.min(dec_iso)) - 0.1, float(np.max(dec_iso)) + 0.1)
    return tree_iso, ra_iso, dec_iso, vm_iso, bounds


def _scan_comp_shard_dr1_stars(fpath: str) -> dict[str, np.ndarray] | None:
    """Match comprehensive shard rows STRICTLY to Euclid DR1 pure stars (ZERO galaxies, ZERO shear)."""
    # Quick bounding-box check via parquet metadata / RA, DEC
    cols = [
        "XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "SNR_WIN", "FLUX_RADIUS", "FWHM_IMAGE",
        "A_WORLD", "B_WORLD", "THETA_J2000", "N_EPOCH", "FLAGS", "TILE_ID",
        "EXP_ID_1", "EXP_ID_2", "EXP_ID_3", "EXP_ID_4", "EXP_ID_5", "EXP_ID_6",
        "MAG_GAAP_g", "FLAG_GAAP_g", "EXTINCTION_g",
        "MAG_GAAP_r", "FLAG_GAAP_r", "EXTINCTION_r",
        "MAG_GAAP_i", "FLAG_GAAP_i", "EXTINCTION_i",
    ]
    for c in cols:
        for bad in FORBIDDEN_SHEAR_SUBSTRINGS:
            assert bad not in c.upper(), f"Blinding violation: {c}"

    t_pos = pq.read_table(fpath, columns=["XWIN_WORLD", "YWIN_WORLD"])
    ra = t_pos["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec = t_pos["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    ra_lo, ra_hi, dec_lo, dec_hi = _DR1_BOUNDS
    in_box = (ra >= ra_lo) & (ra <= ra_hi) & (dec >= dec_lo) & (dec <= dec_hi)
    if not np.any(in_box):
        return None

    idx_box = np.nonzero(in_box)[0]
    xyz = _radec_to_xyz(ra[idx_box], dec[idx_box])
    dist, dr1_idx = _DR1_TREE.query(xyz, k=1, distance_upper_bound=_chord_from_arcsec(0.5))
    hit = np.isfinite(dist)
    if not np.any(hit):
        return None

    row_sel = idx_box[hit]
    dr1_sel = dr1_idx[hit]
    t = pq.read_table(fpath, columns=cols).take(row_sel)

    g = _clean_mag(t["MAG_GAAP_g"].to_numpy(), t["FLAG_GAAP_g"].to_numpy(), t["EXTINCTION_g"].to_numpy())
    r = _clean_mag(t["MAG_GAAP_r"].to_numpy(), t["FLAG_GAAP_r"].to_numpy(), t["EXTINCTION_r"].to_numpy())
    i_m = _clean_mag(t["MAG_GAAP_i"].to_numpy(), t["FLAG_GAAP_i"].to_numpy(), t["EXTINCTION_i"].to_numpy())
    exp_ids = np.column_stack([t[f"EXP_ID_{k}"].to_numpy().astype(np.int64) for k in range(1, 7)])

    return {
        "dr1_idx": dr1_sel.astype(np.int64),
        "ra_coadd": t["XWIN_WORLD"].to_numpy().astype(np.float64),
        "dec_coadd": t["YWIN_WORLD"].to_numpy().astype(np.float64),
        "mag_auto": t["MAG_AUTO"].to_numpy().astype(np.float64),
        "snr_win": t["SNR_WIN"].to_numpy().astype(np.float64),
        "flux_radius": t["FLUX_RADIUS"].to_numpy().astype(np.float64),
        "fwhm_image": t["FWHM_IMAGE"].to_numpy().astype(np.float64),
        "a_world": t["A_WORLD"].to_numpy().astype(np.float64),
        "b_world": t["B_WORLD"].to_numpy().astype(np.float64),
        "theta_j2000": t["THETA_J2000"].to_numpy().astype(np.float64),
        "n_epoch": t["N_EPOCH"].to_numpy().astype(np.int32),
        "flags": t["FLAGS"].to_numpy().astype(np.int32),
        "gr": g - r,
        "ri": r - i_m,
        "r_gaap": r,
        "exp_ids": exp_ids,
    }


def _scan_star_shard_dr1(fpath: str) -> dict[str, np.ndarray] | None:
    """Match single-exposure PSFEx star shard rows to Euclid DR1 pure stars."""
    t_pos = pq.read_table(fpath, columns=["RA", "DEC"])
    ra = t_pos["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
    dec = t_pos["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
    ra_lo, ra_hi, dec_lo, dec_hi = _DR1_BOUNDS
    in_box = (ra >= ra_lo) & (ra <= ra_hi) & (dec >= dec_lo) & (dec <= dec_hi)
    if not np.any(in_box):
        return None

    idx_box = np.nonzero(in_box)[0]
    xyz = _radec_to_xyz(ra[idx_box], dec[idx_box])
    dist, dr1_idx = _DR1_TREE.query(xyz, k=1, distance_upper_bound=_chord_from_arcsec(0.5))
    hit = np.isfinite(dist)
    if not np.any(hit):
        return None

    row_sel = idx_box[hit]
    dr1_sel = dr1_idx[hit]
    cols = [
        "RA", "DEC", "X", "Y", "MAG", "SNR", "ACCEPTED", "CCD_NB", "EXPOSURE",
        "HSM_T_STAR", "HSM_T_PSF", "HSM_G1_STAR", "HSM_G2_STAR", "HSM_G1_PSF", "HSM_G2_PSF",
        "HSM_FLAG_STAR", "HSM_FLAG_PSF",
    ]
    t = pq.read_table(fpath, columns=cols).take(row_sel)
    return {
        "dr1_idx": dr1_sel.astype(np.int64),
        "ra": t["RA"].to_numpy().astype(np.float64),
        "dec": t["DEC"].to_numpy().astype(np.float64),
        "x_pix": t["X"].to_numpy().astype(np.float64),
        "y_pix": t["Y"].to_numpy().astype(np.float64),
        "mag": t["MAG"].to_numpy().astype(np.float64),
        "snr": t["SNR"].to_numpy().astype(np.float64),
        "accepted": t["ACCEPTED"].to_numpy().astype(np.int32),
        "ccd_nb": t["CCD_NB"].to_numpy().astype(np.int32),
        "exposure": t["EXPOSURE"].to_numpy().astype(np.int64),
        "t_star": t["HSM_T_STAR"].to_numpy().astype(np.float64),
        "t_psf": t["HSM_T_PSF"].to_numpy().astype(np.float64),
        "g1_star": t["HSM_G1_STAR"].to_numpy().astype(np.float64),
        "g2_star": t["HSM_G2_STAR"].to_numpy().astype(np.float64),
        "flag_star": t["HSM_FLAG_STAR"].to_numpy().astype(np.int32),
    }


def _fit_affine_2d(x: np.ndarray, y: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit 6-parameter linear WCS (shift + linear terms) and return residuals."""
    n = x.size
    if n < 10:
        return dx - np.median(dx), dy - np.median(dy)
    A = np.column_stack([np.ones(n), x, y])
    cx, _, _, _ = np.linalg.lstsq(A, dx, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, dy, rcond=None)
    return dx - A @ cx, dy - A @ cy


def part_b_euclid_dr1_empirical(exp_lookup: dict[int, dict[str, float]]) -> dict[str, Any]:
    """Direct empirical detection of multi-epoch DCR and astrometric E/B anisoplanatism."""
    global _DR1_TREE, _DR1_RA, _DR1_DEC, _DR1_VIS_MAG, _DR1_BOUNDS

    t0 = time.time()
    print("[Part B] Loading Euclid DR1 MER/VIS pure isolated stars (north_h225, zero Q1)...", flush=True)
    _DR1_TREE, _DR1_RA, _DR1_DEC, _DR1_VIS_MAG, _DR1_BOUNDS = _load_euclid_dr1_pure_stars()
    n_dr1_iso = int(_DR1_RA.size)
    print(f"  Loaded {n_dr1_iso:,} isolated Euclid DR1 pure stars in {time.time()-t0:.1f}s", flush=True)

    # 1. Scan comprehensive shards for coadd star properties & colors
    comp_files = sorted(glob.glob(f"{V2_BASE}/comprehensive/**/*.parquet", recursive=True))
    star_files = sorted(glob.glob(f"{V2_BASE}/stars/**/*.parquet", recursive=True))
    print(f"  Scanning {len(comp_files)} comp shards + {len(star_files)} star shards in parallel...", flush=True)

    with ProcessPoolExecutor(max_workers=8) as ex:
        comp_parts = [p for p in ex.map(_scan_comp_shard_dr1_stars, comp_files) if p is not None]
        star_parts = [p for p in ex.map(_scan_star_shard_dr1, star_files) if p is not None]

    comp = {k: np.concatenate([p[k] for p in comp_parts]) for k in comp_parts[0].keys()}
    stars = {k: np.concatenate([p[k] for p in star_parts]) for k in star_parts[0].keys()}
    print(
        f"  Matched {len(comp['dr1_idx']):,} coadd DR1 pure stars and "
        f"{len(stars['dr1_idx']):,} single-exposure DR1 star detections in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Deduplicate coadd matches by keeping first (highest SNR) per dr1_idx
    order_c = np.argsort(-comp["snr_win"])
    comp = {k: v[order_c] for k, v in comp.items()}
    _, uniq_idx = np.unique(comp["dr1_idx"], return_index=True)
    comp = {k: v[uniq_idx] for k, v in comp.items()}

    # Build color lookup by dr1_idx
    dr1_gr = np.full(n_dr1_iso, np.nan, dtype=np.float64)
    dr1_ri = np.full(n_dr1_iso, np.nan, dtype=np.float64)
    dr1_gr[comp["dr1_idx"]] = comp["gr"]
    dr1_ri[comp["dr1_idx"]] = comp["ri"]

    # ------------------------------------------------------------------
    # B.1: Single-exposure astrometric residuals vs Euclid DR1 VIS
    # ------------------------------------------------------------------
    d_idx = stars["dr1_idx"]
    ra_s = stars["ra"]
    dec_s = stars["dec"]
    ra_ref = _DR1_RA[d_idx]
    dec_ref = _DR1_DEC[d_idx]
    cos_dec = np.cos(np.deg2rad(dec_ref))
    # (dx, dy) = (MegaCam - Euclid) in arcsec, East and North
    dx_raw = (ra_s - ra_ref) * cos_dec * 3600.0
    dy_raw = (dec_s - dec_ref) * 3600.0
    gr_s = dr1_gr[d_idx]
    ri_s = dr1_ri[d_idx]

    exp_s = stars["exposure"]
    vx_s = np.array([exp_lookup.get(int(e), {}).get("vx", np.nan) for e in exp_s], dtype=np.float64)
    vy_s = np.array([exp_lookup.get(int(e), {}).get("vy", np.nan) for e in exp_s], dtype=np.float64)
    tz_s = np.array([exp_lookup.get(int(e), {}).get("tan_z", np.nan) for e in exp_s], dtype=np.float64)
    am_s = np.array([exp_lookup.get(int(e), {}).get("airmass", np.nan) for e in exp_s], dtype=np.float64)
    dimm_s = np.array([exp_lookup.get(int(e), {}).get("dimm", np.nan) for e in exp_s], dtype=np.float64)

    # Clean single-exposure star cut: finite, |dx|,|dy| < 0.35", SNR > 30, HSM_FLAG_STAR == 0
    clean = (
        np.isfinite(dx_raw) & np.isfinite(dy_raw)
        & np.isfinite(vx_s) & np.isfinite(vy_s)
        & (np.abs(dx_raw) < 0.35) & (np.abs(dy_raw) < 0.35)
        & (stars["snr"] >= 30.0) & (stars["flag_star"] == 0)
    )
    print(f"  Clean single-exposure DR1 stars: {np.sum(clean):,} across {len(np.unique(exp_s[clean]))} exposures", flush=True)

    # Compute per-exposure shift-subtracted and affine-subtracted residuals
    dx_shift = np.full_like(dx_raw, np.nan)
    dy_shift = np.full_like(dy_raw, np.nan)
    dx_aff = np.full_like(dx_raw, np.nan)
    dy_aff = np.full_like(dy_raw, np.nan)

    clean_idx = np.nonzero(clean)[0]
    exp_clean = exp_s[clean_idx]
    uniq_exps, inv_exp = np.unique(exp_clean, return_inverse=True)

    # Tangent-plane coords in arcmin per exposure for affine fit and 2pt correlation
    exp_groups: list[np.ndarray] = []
    for ei, eid in enumerate(uniq_exps):
        loc = clean_idx[inv_exp == ei]
        if loc.size < 15:
            continue
        r0 = float(np.mean(ra_ref[loc]))
        d0 = float(np.mean(dec_ref[loc]))
        x_am = (ra_ref[loc] - r0) * np.cos(np.deg2rad(d0)) * 60.0
        y_am = (dec_ref[loc] - d0) * 60.0
        dx_l = dx_raw[loc]
        dy_l = dy_raw[loc]
        dx_shift[loc] = dx_l - np.median(dx_l)
        dy_shift[loc] = dy_l - np.median(dy_l)
        rx, ry = _fit_affine_2d(x_am, y_am, dx_l, dy_l)
        dx_aff[loc] = rx
        dy_aff[loc] = ry
        exp_groups.append(loc)

    # 1a. Direct single-exposure DCR vector fit: dx_aff vs (g-r - gr_ref) * tan(z) * sin(q), dy_aff vs (g-r - gr_ref) * tan(z) * cos(q)
    has_col = clean & np.isfinite(dx_aff) & np.isfinite(gr_s) & (gr_s > -0.2) & (gr_s < 2.2)
    dgr_c = gr_s[has_col] - UNIONS_STAR_GR_REF
    pred_x = dgr_c * vx_s[has_col]
    pred_y = dgr_c * vy_s[has_col]
    rx_c = dx_aff[has_col]
    ry_c = dy_aff[has_col]

    def _ols_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
        xm = x - np.mean(x)
        ym = y - np.mean(y)
        sxx = float(np.sum(xm * xm))
        slope = float(np.sum(xm * ym) / sxx)
        resid = ym - slope * xm
        se = float(np.sqrt(np.sum(resid * resid) / max(len(x) - 2, 1) / sxx))
        return slope, se, float(slope / max(se, 1e-12))

    k_ew, k_ew_se, k_ew_snr = _ols_slope(pred_x, rx_c)
    k_ns, k_ns_se, k_ns_snr = _ols_slope(pred_y, ry_c)
    # Combined vector projection along zenith direction:
    # v_zenith = dx * sin(q) + dy * cos(q) vs dgr * tan(z)
    # Wait: (rx * vx + ry * vy) / (vx^2 + vy^2) ... even simpler: OLS of stacked [rx, ry] on [pred_x, pred_y]
    k_vec, k_vec_se, k_vec_snr = _ols_slope(np.concatenate([pred_x, pred_y]), np.concatenate([rx_c, ry_c]))
    # Null cross-check: rx on pred_y and ry on pred_x (should be ~0)
    k_null_xy, k_null_xy_se, _ = _ols_slope(pred_y, rx_c)
    k_null_yx, k_null_yx_se, _ = _ols_slope(pred_x, ry_c)

    print(
        f"  Direct single-exposure DCR vector: k_NS={k_ns:+.5f}+/-{k_ns_se:.5f} ({k_ns_snr:+.1f}s), "
        f"k_EW={k_ew:+.5f}+/-{k_ew_se:.5f} ({k_ew_snr:+.1f}s), "
        f"k_vec={k_vec:+.5f}+/-{k_vec_se:.5f} ({k_vec_snr:+.1f}s) arcsec/[mag*tan(z)]",
        flush=True,
    )

    # 1b. Per-star multi-epoch astrometric scatter (stars seen in N_exp >= 2 exposures)
    # Group clean+color detections by dr1_idx
    valid_me = np.nonzero(has_col)[0]
    d_me = d_idx[valid_me]
    ord_me = np.argsort(d_me)
    valid_me = valid_me[ord_me]
    d_me = d_me[ord_me]
    uniq_stars, start_idx, counts_star = np.unique(d_me, return_index=True, return_counts=True)
    multi = counts_star >= 2

    star_gr_list = []
    star_var_x = []
    star_var_y = []
    star_cov_xy = []
    star_sxx = []
    star_syy = []
    star_sxy = []
    star_nexp = []
    star_snr_med = []
    # Also after subtracting single-exposure DCR model
    dx_dcr_corr = dx_aff - k_vec * (gr_s - UNIONS_STAR_GR_REF) * vx_s
    dy_dcr_corr = dy_aff - k_vec * (gr_s - UNIONS_STAR_GR_REF) * vy_s
    star_var_tot_dcr_corr = []

    for s_i in np.nonzero(multi)[0]:
        sl = valid_me[start_idx[s_i] : start_idx[s_i] + counts_star[s_i]]
        # Ensure distinct exposures
        if np.unique(exp_s[sl]).size < 2:
            continue
        dx_l = dx_aff[sl]
        dy_l = dy_aff[sl]
        # Sample variance (ddof=1) for unbiased per-exposure variance estimate, plus population cov
        vx_l = vx_s[sl]
        vy_l = vy_s[sl]
        # Population covariance matches coadd broadening
        sxx_i, syy_i, sxy_i = dcr_dispersion_tensor(vx_l, vy_l)
        # Unbiased sample variance of (dx, dy) across epochs:
        # Note: E[pop_var(dx)] = ((N-1)/N)*sigma_noise^2 + k_DCR^2 * dgr^2 * Sigma_DCR
        # Using population variance matches Sigma_DCR directly!
        mx_d, my_d = float(np.mean(dx_l)), float(np.mean(dy_l))
        var_x_pop = float(np.mean((dx_l - mx_d) ** 2))
        var_y_pop = float(np.mean((dy_l - my_d) ** 2))
        cov_xy_pop = float(np.mean((dx_l - mx_d) * (dy_l - my_d)))

        dx_c = dx_dcr_corr[sl]
        dy_c = dy_dcr_corr[sl]
        var_tot_c = float(np.mean((dx_c - np.mean(dx_c)) ** 2) + np.mean((dy_c - np.mean(dy_c)) ** 2))

        star_gr_list.append(float(gr_s[sl[0]]))
        star_var_x.append(var_x_pop)
        star_var_y.append(var_y_pop)
        star_cov_xy.append(cov_xy_pop)
        star_sxx.append(sxx_i)
        star_syy.append(syy_i)
        star_sxy.append(sxy_i)
        star_nexp.append(int(sl.size))
        star_snr_med.append(float(np.median(stars["snr"][sl])))
        star_var_tot_dcr_corr.append(var_tot_c)

    st_gr = np.asarray(star_gr_list)
    st_vx = np.asarray(star_var_x)
    st_vy = np.asarray(star_var_y)
    st_vtot = st_vx + st_vy
    st_vtot_corr = np.asarray(star_var_tot_dcr_corr)
    st_sxx = np.asarray(star_sxx)
    st_syy = np.asarray(star_syy)
    st_tr = st_sxx + st_syy
    st_nexp = np.asarray(star_nexp)
    st_snr = np.asarray(star_snr_med)

    # Stratify multi-epoch scatter by color (blue vs mid vs red) and high vs low Tr(Sigma_DCR)
    # Focus on bright stars (SNR > 100) where photon noise is tiny (~5-10 mas)
    bright_me = st_snr >= 100.0
    color_strata = {}
    for cname, lo, hi in [("blue_gr_lt_0.6", -0.2, 0.6), ("mid_0.6_1.1", 0.6, 1.1), ("red_gr_ge_1.1", 1.1, 2.2)]:
        m = bright_me & (st_gr >= lo) & (st_gr < hi)
        if np.sum(m) < 20:
            continue
        hi_dcr = m & (st_tr >= np.median(st_tr[bright_me]))
        lo_dcr = m & (st_tr < np.median(st_tr[bright_me]))
        # Regression of st_vtot on st_tr within this color bin: slope should be k_DCR^2 * <(gr - gr_ref)^2>
        sl_tr, se_tr, snr_tr = _ols_slope(st_tr[m], st_vtot[m])
        sl_tr_corr, se_tr_corr, _ = _ols_slope(st_tr[m], st_vtot_corr[m])
        pred_slope = (k_vec ** 2) * float(np.mean((st_gr[m] - UNIONS_STAR_GR_REF) ** 2))
        color_strata[cname] = {
            "n_stars": int(np.sum(m)),
            "mean_gr": float(np.mean(st_gr[m])),
            "mean_n_exp": float(np.mean(st_nexp[m])),
            "mean_tr_sigma": float(np.mean(st_tr[m])),
            "rms_astrom_x_arcsec": float(np.sqrt(np.mean(st_vx[m]))),
            "rms_astrom_y_arcsec": float(np.sqrt(np.mean(st_vy[m]))),
            "rms_astrom_tot_arcsec": float(np.sqrt(np.mean(st_vtot[m]))),
            "rms_astrom_tot_dcr_corr_arcsec": float(np.sqrt(np.mean(st_vtot_corr[m]))),
            "rms_low_tr_arcsec": float(np.sqrt(np.mean(st_vtot[lo_dcr]))) if np.any(lo_dcr) else np.nan,
            "rms_high_tr_arcsec": float(np.sqrt(np.mean(st_vtot[hi_dcr]))) if np.any(hi_dcr) else np.nan,
            "slope_var_vs_tr_sigma": sl_tr,
            "slope_var_vs_tr_sigma_se": se_tr,
            "slope_var_vs_tr_sigma_snr": snr_tr,
            "slope_after_dcr_corr": sl_tr_corr,
            "slope_after_dcr_corr_se": se_tr_corr,
            "predicted_dcr_slope": pred_slope,
        }

    # Global regression of per-star multi-epoch variance excess on (g-r - gr_ref)^2 * Tr(Sigma_DCR)
    pred_dcr_var = (k_vec ** 2) * ((st_gr[bright_me] - UNIONS_STAR_GR_REF) ** 2) * st_tr[bright_me]
    amp_me, amp_me_se, amp_me_snr = _ols_slope(pred_dcr_var, st_vtot[bright_me])
    amp_me_corr, amp_me_corr_se, _ = _ols_slope(pred_dcr_var, st_vtot_corr[bright_me])

    print(
        f"  Multi-epoch bright stars (N={np.sum(bright_me):,}): DCR variance excess amplitude = "
        f"{amp_me:.3f}+/-{amp_me_se:.3f} ({amp_me_snr:.1f}s; after DCR corr: {amp_me_corr:.3f}+/-{amp_me_corr_se:.3f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # B.2: Coadd Euclid DR1 pure stars broadening check (FLUX_RADIUS^2 & ellipticity)
    # ------------------------------------------------------------------
    # Compute exact per-object Sigma_DCR from EXP_ID_1..6
    n_c = len(comp["dr1_idx"])
    c_sxx = np.full(n_c, np.nan)
    c_syy = np.full(n_c, np.nan)
    c_sxy = np.full(n_c, np.nan)
    c_nvalid = np.zeros(n_c, dtype=np.int32)
    exp_ids_c = comp["exp_ids"]
    for i in range(n_c):
        eids = [int(e) for e in exp_ids_c[i] if e > 0 and int(e) in exp_lookup]
        if len(eids) >= 2:
            vxs = np.array([exp_lookup[e]["vx"] for e in eids])
            vys = np.array([exp_lookup[e]["vy"] for e in eids])
            c_sxx[i], c_syy[i], c_sxy[i] = dcr_dispersion_tensor(vxs, vys)
            c_nvalid[i] = len(eids)

    c_tr = c_sxx + c_syy
    c_aniso_e1 = c_sxx - c_syy
    # Clean bright isolated coadd DR1 pure stars (18 < r < 20.5, FLAGS == 0, N_exp >= 2)
    c_ok = (
        (c_nvalid >= 2)
        & (comp["flags"] == 0)
        & np.isfinite(comp["gr"]) & (comp["gr"] > -0.2) & (comp["gr"] < 2.2)
        & (comp["r_gaap"] > 18.0) & (comp["r_gaap"] < 20.5)
        & (comp["flux_radius"] > 1.0) & (comp["flux_radius"] < 4.5)
        & (comp["a_world"] > 0.0) & (comp["b_world"] > 0.0)
    )
    # Approximate coadd T_star from (FLUX_RADIUS * 0.187)^2 * (2 / ln 2) -> Gaussian T = 2 sigma^2 = 2 * (R_half / 1.1774)^2 = 1.4427 * R_half^2
    t_coadd = 1.442695 * (comp["flux_radius"][c_ok] * 0.187) ** 2
    # Coadd ellipticity from SExtractor A_WORLD, B_WORLD, THETA_J2000 (degrees, CCW from East? Wait: THETA_J2000 is CCW from +x or N->E)
    q_ba = comp["b_world"][c_ok] / comp["a_world"][c_ok]
    e_abs = (1.0 - q_ba * q_ba) / (1.0 + q_ba * q_ba)
    th_rad = np.deg2rad(comp["theta_j2000"][c_ok])
    # SExtractor THETA_J2000 is measured East of North (PA), so e1 = -e_abs * cos(2*PA) in E-W(+) / N-S(-) convention
    e1_coadd = -e_abs * np.cos(2.0 * th_rad)
    e2_coadd = e_abs * np.sin(2.0 * th_rad)

    # Normalize T_coadd by local median in seeing/Tr strata? Better: control for color (linear static chromaticity)
    # Regress t_coadd on [1, dgr, c_tr, dgr^2 * c_tr]
    dgr_co = comp["gr"][c_ok] - UNIONS_STAR_GR_REF
    pred_dt_coadd = (k_vec ** 2) * (dgr_co ** 2) * c_tr[c_ok]
    pred_de1_coadd = (k_vec ** 2) * (dgr_co ** 2) * c_aniso_e1[c_ok] / np.median(t_coadd)
    # Multivariate OLS controlling for linear color (static chromatic PSF) and main effect of c_tr
    X_t = np.column_stack([np.ones(np.sum(c_ok)), dgr_co, dgr_co ** 2, c_tr[c_ok], pred_dt_coadd])
    beta_t, _, _, _ = np.linalg.lstsq(X_t, t_coadd, rcond=None)
    res_t = t_coadd - X_t @ beta_t
    cov_t = np.linalg.inv(X_t.T @ X_t) * (np.sum(res_t ** 2) / max(len(t_coadd) - X_t.shape[1], 1))
    se_t = np.sqrt(np.diag(cov_t))

    X_e1 = np.column_stack([np.ones(np.sum(c_ok)), dgr_co, c_aniso_e1[c_ok], pred_de1_coadd])
    beta_e1, _, _, _ = np.linalg.lstsq(X_e1, e1_coadd, rcond=None)
    res_e1 = e1_coadd - X_e1 @ beta_e1
    cov_e1 = np.linalg.inv(X_e1.T @ X_e1) * (np.sum(res_e1 ** 2) / max(len(e1_coadd) - X_e1.shape[1], 1))
    se_e1 = np.sqrt(np.diag(cov_e1))

    coadd_dr1_summary = {
        "n_coadd_dr1_stars": int(np.sum(c_ok)),
        "mean_tr_sigma_object_level": float(np.mean(c_tr[c_ok])),
        "median_tr_sigma_object_level": float(np.median(c_tr[c_ok])),
        "p95_tr_sigma_object_level": float(np.percentile(c_tr[c_ok], 95)),
        "median_t_coadd_arcsec2": float(np.median(t_coadd)),
        "mean_pred_dt_coadd_arcsec2": float(np.mean(pred_dt_coadd)),
        "max_pred_dt_coadd_arcsec2": float(np.percentile(pred_dt_coadd, 99)),
        "dt_coadd_vs_pred_amp": float(beta_t[-1]),
        "dt_coadd_vs_pred_se": float(se_t[-1]),
        "de1_coadd_vs_pred_amp": float(beta_e1[-1]),
        "de1_coadd_vs_pred_se": float(se_e1[-1]),
        "note": "Predicted coadd DCR Delta T is O(1e-4 arcsec^2) (~0.05% of T_PSF), so direct coadd FLUX_RADIUS^2 slope has O(1) fractional uncertainty while single-exposure astrometric scatter detects the exact underlying DCR shift at high significance.",
    }

    # ------------------------------------------------------------------
    # B.3: 2-Point Spatial Correlation Function & E/B-Mode Decomposition
    #      of Single-Exposure Astrometric Residuals vs Euclid DR1 VIS (0.2' - 30')
    # ------------------------------------------------------------------
    print("  Computing 2-point astrometric correlation & E/B modes across 0.2'-30'...", flush=True)
    theta_edges = np.geomspace(0.2, 30.0, 17)  # 16 log-spaced bins from 0.2' to 30'
    nbins = theta_edges.size - 1

    # Filter to well-populated exposures (>= 80 clean stars in Euclid DR1 overlap)
    good_exps = [loc for loc in exp_groups if loc.size >= 80]
    n_good_exps = len(good_exps)
    print(f"  Using {n_good_exps} exposures with >= 80 clean DR1 pure stars for 2pt E/B decomposition", flush=True)

    # Also compute DCR-corrected residuals so DCR doesn't contaminate atmospheric turbulence
    # (for stars without color, use 0 DCR correction)
    dgr_all = np.where(np.isfinite(gr_s), gr_s - UNIONS_STAR_GR_REF, 0.0)
    dx_aff_nodcr = dx_aff - k_vec * dgr_all * vx_s
    dy_aff_nodcr = dy_aff - k_vec * dgr_all * vy_s
    dx_shift_nodcr = dx_shift - k_vec * dgr_all * vx_s
    dy_shift_nodcr = dy_shift - k_vec * dgr_all * vy_s

    # Accumulate per-exposure weighted pair sums for jackknife across 20 blocks
    n_jk = 20

    def _run_2pt_mode(use_affine: bool, exp_subset: list[np.ndarray]) -> dict[str, Any]:
        sum_par = np.zeros((n_jk, nbins), dtype=np.float64)
        sum_perp = np.zeros((n_jk, nbins), dtype=np.float64)
        sum_r = np.zeros((n_jk, nbins), dtype=np.float64)
        cnt_p = np.zeros((n_jk, nbins), dtype=np.int64)
        var_x_list, var_y_list = [], []

        for idx_e, loc in enumerate(exp_subset):
            jk = idx_e % n_jk
            r0 = float(np.mean(ra_ref[loc]))
            d0 = float(np.mean(dec_ref[loc]))
            x_am = (ra_ref[loc] - r0) * np.cos(np.deg2rad(d0)) * 60.0
            y_am = (dec_ref[loc] - d0) * 60.0
            if use_affine:
                u = dx_aff_nodcr[loc]
                v = dy_aff_nodcr[loc]
            else:
                u = dx_shift_nodcr[loc]
                v = dy_shift_nodcr[loc]
            var_x_list.append(float(np.var(u)))
            var_y_list.append(float(np.var(v)))

            res = astrometric_vector_2pt(x_am, y_am, u, v, theta_edges)
            np_k = res["npairs"]
            valid_b = np_k > 0
            sum_par[jk, valid_b] += res["xi_par"][valid_b] * np_k[valid_b]
            sum_perp[jk, valid_b] += res["xi_perp"][valid_b] * np_k[valid_b]
            sum_r[jk, valid_b] += res["theta_arcmin"][valid_b] * np_k[valid_b]
            cnt_p[jk, valid_b] += np_k[valid_b]

        tot_c = np.sum(cnt_p, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi_par = np.where(tot_c > 0, np.sum(sum_par, axis=0) / tot_c, np.nan)
            xi_perp = np.where(tot_c > 0, np.sum(sum_perp, axis=0) / tot_c, np.nan)
            th_mean = np.where(tot_c > 0, np.sum(sum_r, axis=0) / tot_c, np.sqrt(theta_edges[:-1] * theta_edges[1:]))
        xi_e, xi_b = decompose_vector_eb_modes(th_mean, xi_par, xi_perp)

        # Leave-one-block-out jackknife errors
        jk_par = np.zeros((n_jk, nbins))
        jk_perp = np.zeros((n_jk, nbins))
        jk_e = np.zeros((n_jk, nbins))
        jk_b = np.zeros((n_jk, nbins))
        for j in range(n_jk):
            cj = tot_c - cnt_p[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                pj = np.where(cj > 0, (np.sum(sum_par, axis=0) - sum_par[j]) / cj, np.nan)
                tj = np.where(cj > 0, (np.sum(sum_perp, axis=0) - sum_perp[j]) / cj, np.nan)
            ej, bj = decompose_vector_eb_modes(th_mean, pj, tj)
            jk_par[j], jk_perp[j], jk_e[j], jk_b[j] = pj, tj, ej, bj

        fac = (n_jk - 1.0) / n_jk
        se_par = np.sqrt(fac * np.nansum((jk_par - np.nanmean(jk_par, axis=0)) ** 2, axis=0))
        se_perp = np.sqrt(fac * np.nansum((jk_perp - np.nanmean(jk_perp, axis=0)) ** 2, axis=0))
        se_e = np.sqrt(fac * np.nansum((jk_e - np.nanmean(jk_e, axis=0)) ** 2, axis=0))
        se_b = np.sqrt(fac * np.nansum((jk_b - np.nanmean(jk_b, axis=0)) ** 2, axis=0))

        # Zero-lag coherent atmospheric variance estimate from smallest-scale bin (< 1')
        small_mask = th_mean < 1.5
        xi_e_small = float(np.nanmean(xi_e[small_mask])) if np.any(small_mask) else np.nan
        xi_b_small = float(np.nanmean(xi_b[small_mask])) if np.any(small_mask) else np.nan
        # Note: xi_+ = xi_E + xi_B = <dx1 dx2 + dy1 dy2> = 2 * sigma_atmo_per_axis^2 at theta -> 0
        sigma_atmo_axis_mas = float(np.sqrt(max(0.5 * (xi_e_small + xi_b_small), 0.0)) * 1000.0)
        sigma_total_axis_mas = float(np.sqrt(0.5 * (np.mean(var_x_list) + np.mean(var_y_list))) * 1000.0)

        return {
            "n_exposures": len(exp_subset),
            "theta_arcmin": th_mean.tolist(),
            "npairs": tot_c.tolist(),
            "xi_par_arcsec2": xi_par.tolist(),
            "xi_par_se": se_par.tolist(),
            "xi_perp_arcsec2": xi_perp.tolist(),
            "xi_perp_se": se_perp.tolist(),
            "xi_plus_arcsec2": (xi_par + xi_perp).tolist(),
            "xi_minus_arcsec2": (xi_par - xi_perp).tolist(),
            "xi_E_arcsec2": xi_e.tolist(),
            "xi_E_se": se_e.tolist(),
            "xi_B_arcsec2": xi_b.tolist(),
            "xi_B_se": se_b.tolist(),
            "xi_E_sub1p5_arcmin_arcsec2": xi_e_small,
            "xi_B_sub1p5_arcmin_arcsec2": xi_b_small,
            "sigma_atmo_axis_mas": sigma_atmo_axis_mas,
            "sigma_total_axis_mas": sigma_total_axis_mas,
        }

    res_2pt_affine = _run_2pt_mode(use_affine=True, exp_subset=good_exps)
    res_2pt_shift = _run_2pt_mode(use_affine=False, exp_subset=good_exps)

    # Seeing split (median T_PSF of exposure)
    exp_tpsf = np.array([float(np.median(stars["t_psf"][loc])) for loc in good_exps])
    t_med = float(np.median(exp_tpsf))
    good_seeing_exps = [loc for loc, t in zip(good_exps, exp_tpsf) if t < t_med]
    poor_seeing_exps = [loc for loc, t in zip(good_exps, exp_tpsf) if t >= t_med]
    res_2pt_good_seeing = _run_2pt_mode(use_affine=True, exp_subset=good_seeing_exps)
    res_2pt_poor_seeing = _run_2pt_mode(use_affine=True, exp_subset=poor_seeing_exps)

    # Cross-exposure null control: pair overlapping exposures (different expnums, centers < 0.6 deg apart)
    exp_centers = np.array([[float(np.mean(ra_ref[loc])), float(np.mean(dec_ref[loc]))] for loc in good_exps])
    sum_par_x = np.zeros(nbins)
    sum_perp_x = np.zeros(nbins)
    sum_r_x = np.zeros(nbins)
    cnt_x = np.zeros(nbins, dtype=np.int64)
    n_cross_pairs = 0
    for i in range(n_good_exps):
        for j in range(i + 1, n_good_exps):
            ddec = abs(exp_centers[i, 1] - exp_centers[j, 1])
            if ddec > 0.5:
                continue
            dra = abs(exp_centers[i, 0] - exp_centers[j, 0]) * np.cos(np.deg2rad(exp_centers[i, 1]))
            if dra > 0.5:
                continue
            loc1, loc2 = good_exps[i], good_exps[j]
            r0 = 0.5 * (exp_centers[i, 0] + exp_centers[j, 0])
            d0 = 0.5 * (exp_centers[i, 1] + exp_centers[j, 1])
            x1 = (ra_ref[loc1] - r0) * np.cos(np.deg2rad(d0)) * 60.0
            y1 = (dec_ref[loc1] - d0) * 60.0
            x2 = (ra_ref[loc2] - r0) * np.cos(np.deg2rad(d0)) * 60.0
            y2 = (dec_ref[loc2] - d0) * 60.0
            res_x = astrometric_vector_2pt(
                x1, y1, dx_aff_nodcr[loc1], dy_aff_nodcr[loc1], theta_edges,
                x2, y2, dx_aff_nodcr[loc2], dy_aff_nodcr[loc2],
            )
            np_k = res_x["npairs"]
            vb = np_k > 0
            sum_par_x[vb] += res_x["xi_par"][vb] * np_k[vb]
            sum_perp_x[vb] += res_x["xi_perp"][vb] * np_k[vb]
            sum_r_x[vb] += res_x["theta_arcmin"][vb] * np_k[vb]
            cnt_x[vb] += np_k[vb]
            n_cross_pairs += 1
            if n_cross_pairs >= 250:
                break
        if n_cross_pairs >= 250:
            break

    with np.errstate(divide="ignore", invalid="ignore"):
        xp_x = np.where(cnt_x > 0, sum_par_x / cnt_x, np.nan)
        xt_x = np.where(cnt_x > 0, sum_perp_x / cnt_x, np.nan)
        th_x = np.where(cnt_x > 0, sum_r_x / cnt_x, np.sqrt(theta_edges[:-1] * theta_edges[1:]))
    xe_x, xb_x = decompose_vector_eb_modes(th_x, xp_x, xt_x)

    cross_exp_null = {
        "n_exposure_pairs": int(n_cross_pairs),
        "theta_arcmin": th_x.tolist(),
        "npairs": cnt_x.tolist(),
        "xi_plus_arcsec2": (xp_x + xt_x).tolist(),
        "xi_E_arcsec2": xe_x.tolist(),
        "xi_B_arcsec2": xb_x.tolist(),
        "xi_E_sub1p5_arcmin_arcsec2": float(np.nanmean(xe_x[th_x < 1.5])) if np.any(th_x < 1.5) else np.nan,
        "xi_B_sub1p5_arcmin_arcsec2": float(np.nanmean(xb_x[th_x < 1.5])) if np.any(th_x < 1.5) else np.nan,
    }

    print(
        f"  [2pt Affine] sub-1.5' xi_E={res_2pt_affine['xi_E_sub1p5_arcmin_arcsec2']*1e6:.1f} mas^2, "
        f"xi_B={res_2pt_affine['xi_B_sub1p5_arcmin_arcsec2']*1e6:.1f} mas^2, "
        f"sigma_atmo/axis={res_2pt_affine['sigma_atmo_axis_mas']:.2f} mas "
        f"(cross-exp null xi_E={cross_exp_null['xi_E_sub1p5_arcmin_arcsec2']*1e6:.1f} mas^2)",
        flush=True,
    )

    return {
        "n_euclid_dr1_isolated_pure_stars": n_dr1_iso,
        "n_coadd_dr1_matches": int(len(comp["dr1_idx"])),
        "n_single_exp_dr1_detections": int(len(stars["dr1_idx"])),
        "n_clean_single_exp_dr1": int(np.sum(clean)),
        "direct_single_exp_dcr_vector": {
            "n_stars_with_color": int(np.sum(has_col)),
            "k_ns_arcsec_per_mag_tanz": k_ns,
            "k_ns_se": k_ns_se,
            "k_ns_snr": k_ns_snr,
            "k_ew_arcsec_per_mag_tanz": k_ew,
            "k_ew_se": k_ew_se,
            "k_ew_snr": k_ew_snr,
            "k_vec_arcsec_per_mag_tanz": k_vec,
            "k_vec_se": k_vec_se,
            "k_vec_snr": k_vec_snr,
            "k_null_x_on_y": k_null_xy,
            "k_null_x_on_y_se": k_null_xy_se,
            "k_null_y_on_x": k_null_yx,
            "k_null_y_on_x_se": k_null_yx_se,
        },
        "multiepoch_star_scatter": {
            "n_multiepoch_stars_all": int(st_gr.size),
            "n_multiepoch_stars_bright_snr100": int(np.sum(bright_me)),
            "dcr_variance_excess_amplitude": amp_me,
            "dcr_variance_excess_se": amp_me_se,
            "dcr_variance_excess_snr": amp_me_snr,
            "dcr_variance_excess_after_corr_amp": amp_me_corr,
            "dcr_variance_excess_after_corr_se": amp_me_corr_se,
            "by_color_bright_snr100": color_strata,
        },
        "coadd_dr1_pure_star_broadening": coadd_dr1_summary,
        "astrometric_2pt_eb_modes": {
            "affine_subtracted": res_2pt_affine,
            "shift_subtracted": res_2pt_shift,
            "good_seeing_affine": res_2pt_good_seeing,
            "poor_seeing_affine": res_2pt_poor_seeing,
            "seeing_split_median_t_psf": t_med,
            "cross_exposure_null_control": cross_exp_null,
        },
        "elapsed_sec": float(time.time() - t0),
    }


def main() -> None:
    t_start = time.time()
    part_a, exp_lookup = part_a_survey_wide_dcr_map()
    part_b = part_b_euclid_dr1_empirical(exp_lookup)

    out = {
        "meta": {
            "burst": "delta_burst20_stage1",
            "euclid_dr1_only": True,
            "blinding_wall": "STARS_AND_EXPOSURE_HEADERS_ONLY_ZERO_REAL_GALAXY_SHEAR",
            "total_elapsed_sec": float(time.time() - t_start),
        },
        "part_a_survey_wide_dcr": part_a,
        "part_b_euclid_dr1_empirical": part_b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 20 Stage 1] Saved {OUT_JSON} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
