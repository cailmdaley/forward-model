#!/usr/bin/env python3
"""Curiosity Delta Burst 18: Decomposing the +0.6%-0.8% High-z DESI DR1 Quasar Size
Excess in MegaCam r with Emission-Line Bandpass Tomography, Euclid DR1 VIS (0.1")
Morphology/Companions, and Seeing-Scaling Forensics.

Tests all four physical hypotheses on real UNIONS v2.0.0 MegaCam r + Euclid DR1 MER/VIS
(north_h225, 183.9 deg^2, ZERO Q1) + DESI DR1 spectroscopic quasars (66,804 clean QSOs):
  H1. Emission-line bandpass lambda_eff(z) tomography (Ly-alpha, C IV, C III], Mg II, Hbeta/[OIII])
      through exact CFHT MegaCam r throughput vs smooth stellar (g - r) relation.
  H2. Euclid DR1 VIS (0.1") space-based morphology (mo_flux_radius, m_point_like_prob,
      mo_sersic_sersic_vis_radius, m_ellipticity) and < 2" companion fraction vs
      magnitude- and color-matched Euclid-DR1-pure UNIONS PSFEx stars.
  H3. Decisive seeing-scaling test (dT/T_resid = a_mult + T_host / T_PSF), plus
      magnitude/BFE, epoch-to-epoch variability (sigma_mag, |r_UNIONS - r_DESI|),
      and 4th-moment radial kurtosis (drho4) checks.
  H4. Empirical blue-end chromatic PSF calibration (real UNIONS blue stars at g-r < 0.4
      vs Pickles alpha_eff = -0.4293 model).

STRICT HARD BLINDING WALL:
- Stars and spectroscopically confirmed DESI DR1 quasars ONLY.
- ZERO UNIONS galaxy shear catalogues or unblinded cosmology.
- Strictly Euclid DR1 MER/VIS (ZERO Euclid Q1).
"""

from __future__ import annotations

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

from narcissus.images.psf.quasar_chromatic_forensics import (
    chord_from_arcsec,
    compute_qso_bandpass_tomography,
    compute_star_powerlaw_lam_eff,
    fit_seeing_scaling_decomposition,
    object_clustered_mean_se,
    predict_chromatic_dt_from_lam_eff,
    radec_to_unit_xyz,
)

V2_BASE = "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs"
DESI_QSO_FULL = "/project/6001537/cmurray/dust_in_our_universe_data/desi/QSO_full.dat.fits"
DR1_NORTH_H225_DIR = "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
BURST14_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst14_desi_qso_matched.npz")
BURST12_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_bfe_and_chromaticity.json")
BURST11_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst18_desi_qso_forensics.json")


def _clean_mag(mag: np.ndarray, flag: np.ndarray, ext: np.ndarray | None = None) -> np.ndarray:
    m = mag.astype(np.float64)
    f = np.where(np.isfinite(flag), flag, 1).astype(np.int32)
    ok = np.isfinite(m) & (m > 12.0) & (m < 29.0) & (f == 0)
    if ext is not None:
        e = np.where(np.isfinite(ext), ext.astype(np.float64), 0.0)
        return np.where(ok, m - e, np.nan)
    return np.where(ok, m, np.nan)


def _load_desi_aux(targetids_needed: np.ndarray) -> dict[str, np.ndarray]:
    """Join auxiliary DESI DR1 photometry & morphology columns by TARGETID."""
    need = np.unique(targetids_needed)
    with fits.open(DESI_QSO_FULL, memmap=True) as h:
        d = h[1].data
        tid = np.asarray(d["TARGETID"], dtype=np.int64)
        mask = np.isin(tid, need)
        idx = np.nonzero(mask)[0]
        # Keep first occurrence per unique TARGETID (catalog has one row per QSO target)
        tid_m = tid[idx]
        _, first_u = np.unique(tid_m, return_index=True)
        idx = idx[first_u]
        tid_u = tid[idx]

        def _ab_mag(flux_col: str, mw_col: str) -> np.ndarray:
            fl = np.asarray(d[flux_col][idx], dtype=np.float64)
            mw = np.maximum(np.asarray(d[mw_col][idx], dtype=np.float64), 1e-6)
            f_corr = fl / mw
            return np.where(f_corr > 0, 22.5 - 2.5 * np.log10(np.maximum(f_corr, 1e-12)), np.nan)

        r_desi = _ab_mag("FLUX_R", "MW_TRANSMISSION_R")
        g_desi = _ab_mag("FLUX_G", "MW_TRANSMISSION_G")
        z_desi = _ab_mag("FLUX_Z", "MW_TRANSMISSION_Z")
        w1_desi = _ab_mag("FLUX_W1", "MW_TRANSMISSION_W1")
        w2_desi = _ab_mag("FLUX_W2", "MW_TRANSMISSION_W2")
        fr = np.asarray(d["FLUX_R"][idx], dtype=np.float64)
        ffr = np.asarray(d["FIBERFLUX_R"][idx], dtype=np.float64)
        fiber_frac_r = np.where((fr > 0) & (ffr > 0), ffr / fr, np.nan)
        shape_r = np.asarray(d["SHAPE_R"][idx], dtype=np.float64)
        dchisq = np.asarray(d["DCHISQ"][idx], dtype=np.float64)
        # DCHISQ[:, 0] is PSF; max(DCHISQ[:, 1:]) - DCHISQ[:, 0] > 0 means extended preferred
        dchisq_ext = np.max(dchisq[:, 1:], axis=1) - dchisq[:, 0] if dchisq.ndim == 2 else np.full(len(idx), np.nan)

    return {
        "targetid": tid_u,
        "r_desi": r_desi,
        "g_desi": g_desi,
        "z_desi": z_desi,
        "w1_desi": w1_desi,
        "w2_desi": w2_desi,
        "fiber_frac_r": fiber_frac_r,
        "shape_r": shape_r,
        "dchisq_ext": dchisq_ext,
    }


def _load_dr1_north_h225() -> dict[str, np.ndarray]:
    """Load Euclid DR1 MER/VIS north_h225 catalog (183.9 deg^2, ZERO Q1)."""
    files = sorted(glob.glob(f"{DR1_NORTH_H225_DIR}/dr1_*.fits"))
    cols = [
        "m_right_ascension",
        "m_declination",
        "m_point_like_prob",
        "m_extended_prob",
        "m_extended_flag",
        "m_spurious_flag",
        "m_kron_radius",
        "m_ellipticity",
        "mo_flux_radius",
        "mo_sersic_sersic_vis_radius",
        "mo_sersic_sersic_vis_index",
        "pz_flux_vis_unif",
    ]
    out: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for fp in files:
        with fits.open(fp, memmap=True) as hdul:
            d = hdul[1].data
            for c in cols:
                out[c].append(np.asarray(d[c]))
    return {c: np.concatenate(v) for c, v in out.items()}


def _sample_unions_stars_in_box(
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    max_stars: int = 80000,
) -> dict[str, np.ndarray]:
    """Extract clean UNIONS v2.0.0 PSFEx stars + GAAP colors inside the Euclid DR1 north_h225 box."""
    star_files = sorted(glob.glob(f"{V2_BASE}/stars/dataset/Norder=5/Dir=*/*.parquet"))
    chunks: list[dict[str, np.ndarray]] = []
    n_tot = 0
    rng = np.random.default_rng(20261217)

    for sp in star_files:
        # Fast bounding-box check via first/min-max RA/Dec column read
        tbl_pos = pq.read_table(sp, columns=["RA", "DEC"])
        if tbl_pos.num_rows == 0:
            continue
        ra_p = tbl_pos["RA"].to_numpy(zero_copy_only=False)
        dec_p = tbl_pos["DEC"].to_numpy(zero_copy_only=False)
        if (
            np.nanmax(ra_p) < ra_min
            or np.nanmin(ra_p) > ra_max
            or np.nanmax(dec_p) < dec_min
            or np.nanmin(dec_p) > dec_max
        ):
            continue

        rel = sp.split("/stars/")[1]
        comp_path = f"{V2_BASE}/comprehensive/{rel}"
        if not os.path.exists(comp_path):
            continue

        st = pq.read_table(
            sp,
            columns=[
                "RA",
                "DEC",
                "HSM_T_STAR",
                "HSM_T_PSF",
                "HSM_RHO4_STAR",
                "HSM_RHO4_PSF",
                "HSM_FLAG_STAR",
                "HSM_FLAG_PSF",
                "MAG",
                "ACCEPTED",
            ],
        )
        ra = st["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
        dec = st["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
        ts = st["HSM_T_STAR"].to_numpy(zero_copy_only=False).astype(np.float64)
        tp = st["HSM_T_PSF"].to_numpy(zero_copy_only=False).astype(np.float64)
        dr4 = (
            st["HSM_RHO4_STAR"].to_numpy(zero_copy_only=False)
            - st["HSM_RHO4_PSF"].to_numpy(zero_copy_only=False)
        ).astype(np.float64)
        mag = st["MAG"].to_numpy(zero_copy_only=False).astype(np.float64)
        acc = st["ACCEPTED"].to_numpy(zero_copy_only=False)
        f1 = st["HSM_FLAG_STAR"].to_numpy(zero_copy_only=False)
        f2 = st["HSM_FLAG_PSF"].to_numpy(zero_copy_only=False)
        dt = (ts - tp) / np.where(tp > 0, tp, np.nan)

        ok = (
            (ra >= ra_min)
            & (ra <= ra_max)
            & (dec >= dec_min)
            & (dec <= dec_max)
            & (acc == 1)
            & (f1 == 0)
            & (f2 == 0)
            & np.isfinite(dt)
            & (np.abs(dt) < 0.15)
            & (tp > 0.05)
            & (tp < 0.60)
            & (mag >= 18.0)
            & (mag <= 22.0)
        )
        if not np.any(ok):
            continue
        idx = np.nonzero(ok)[0]
        if len(idx) > 2500:
            idx = rng.choice(idx, size=2500, replace=False)

        comp = pq.read_table(
            comp_path,
            columns=[
                "XWIN_WORLD",
                "YWIN_WORLD",
                "MAG_GAAP_1p0_g",
                "MAG_GAAP_1p0_r",
                "FLAG_GAAP_1p0_g",
                "FLAG_GAAP_1p0_r",
                "EXTINCTION_g",
                "EXTINCTION_r",
            ],
        )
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
        ctree = cKDTree(radec_to_unit_xyz(ra_c, dec_c))
        _, ci = ctree.query(
            radec_to_unit_xyz(ra[idx], dec[idx]), k=1, distance_upper_bound=chord_from_arcsec(0.5)
        )
        has_c = ci < len(ra_c)
        gr = np.where(has_c, g10[np.minimum(ci, len(ra_c) - 1)] - r10[np.minimum(ci, len(ra_c) - 1)], np.nan)
        keep = np.isfinite(gr) & (gr > -0.3) & (gr < 1.8)
        if not np.any(keep):
            continue
        idx = idx[keep]
        gr = gr[keep]
        chunks.append(
            {
                "ra": ra[idx],
                "dec": dec[idx],
                "mag": mag[idx],
                "gr": gr,
                "t_psf": tp[idx],
                "dt_rel": dt[idx],
                "drho4": dr4[idx],
            }
        )
        n_tot += len(idx)
        if n_tot >= max_stars:
            break

    if not chunks:
        return {}
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def _query_euclid_vis_and_companions(
    ra: np.ndarray,
    dec: np.ndarray,
    dr1: dict[str, np.ndarray],
    tree_dr1: cKDTree,
    *,
    match_arcsec: float = 1.0,
    comp_radii_arcsec: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0),
) -> dict[str, np.ndarray]:
    """Match targets to Euclid DR1 MER/VIS and count non-self companions within comp_radii."""
    xyz = radec_to_unit_xyz(ra, dec)
    d1, i1 = tree_dr1.query(xyz, k=1, distance_upper_bound=chord_from_arcsec(match_arcsec))
    n = len(ra)
    n_dr1 = len(dr1["m_right_ascension"])
    matched = i1 < n_dr1
    i_safe = np.where(matched, i1, 0)

    # Query k=6 nearest Euclid DR1 objects to count companions within 0.3" < sep < R
    d_k, i_k = tree_dr1.query(xyz, k=6, distance_upper_bound=chord_from_arcsec(max(comp_radii_arcsec)))
    # Convert chord distance to arcsec
    sep_k_arcsec = np.where(
        i_k < n_dr1, 2.0 * np.arcsin(np.clip(0.5 * d_k, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0, np.inf
    )
    # Exclude self (k=0 if matched, or any detection < 0.30" from the matched Euclid object)
    is_neighbor = (i_k < n_dr1) & (sep_k_arcsec >= 0.30)
    # Also exclude spurious Euclid detections from companions
    spur_k = np.where(i_k < n_dr1, dr1["m_spurious_flag"][np.minimum(i_k, n_dr1 - 1)], 1)
    flux_k = np.where(i_k < n_dr1, dr1["pz_flux_vis_unif"][np.minimum(i_k, n_dr1 - 1)], 0.0)
    flux_self = np.where(matched, dr1["pz_flux_vis_unif"][i_safe], np.nan)
    valid_nb = is_neighbor & (spur_k == 0)

    out: dict[str, np.ndarray] = {
        "matched": matched,
        "sep_arcsec": np.where(matched, sep_k_arcsec[:, 0], np.nan),
        "plp": np.where(matched, dr1["m_point_like_prob"][i_safe], np.nan),
        "ext_prob": np.where(matched, dr1["m_extended_prob"][i_safe], np.nan),
        "ext_flag": np.where(matched, dr1["m_extended_flag"][i_safe], -1),
        "spur_flag": np.where(matched, dr1["m_spurious_flag"][i_safe], -1),
        "flux_radius": np.where(matched, dr1["mo_flux_radius"][i_safe], np.nan),
        "sersic_rad": np.where(matched, dr1["mo_sersic_sersic_vis_radius"][i_safe], np.nan),
        "sersic_n": np.where(matched, dr1["mo_sersic_sersic_vis_index"][i_safe], np.nan),
        "kron_rad": np.where(matched, dr1["m_kron_radius"][i_safe], np.nan),
        "ellip": np.where(matched, dr1["m_ellipticity"][i_safe], np.nan),
        "flux_vis": flux_self,
    }
    for rad in comp_radii_arcsec:
        tag = f"has_comp_{str(rad).replace('.', 'p')}as"
        in_r = valid_nb & (sep_k_arcsec <= rad)
        out[tag] = np.any(in_r, axis=1)
        # Significant companion: flux_nb / flux_self > 0.05 (5% flux perturbation)
        sig_r = in_r & (flux_k > 0.05 * np.maximum(flux_self[:, None], 1e-12))
        out[f"has_sig_comp_{str(rad).replace('.', 'p')}as"] = np.any(sig_r, axis=1)

    return out


def main() -> None:
    t0 = time.time()
    print("[Burst 18] Loading cached DESI DR1 x UNIONS PSFEx QSO catalog...", flush=True)
    npz = np.load(BURST14_NPZ)
    cat = {k: npz[k] for k in npz.files}

    gr_use = np.where(np.isfinite(cat["gr_unions"]), cat["gr_unions"], cat["gr_desi"]).astype(np.float64)
    mag = cat["mag"].astype(np.float64)
    dt = cat["dt_rel"].astype(np.float64)
    t_psf = cat["t_psf"].astype(np.float64)
    t_star = cat["t_star"].astype(np.float64)
    dg1 = cat["dg1"].astype(np.float64)
    dg2 = cat["dg2"].astype(np.float64)
    drho4 = cat["drho4"].astype(np.float64)
    z_q = cat["z"].astype(np.float64)
    tid_q = cat["targetid"].astype(np.int64)
    ra_q = cat["ra"].astype(np.float64)
    dec_q = cat["dec"].astype(np.float64)

    ok = (
        (cat["accepted"] == 1)
        & np.isfinite(dt)
        & (np.abs(dt) < 0.15)
        & np.isfinite(dg1)
        & (np.abs(dg1) < 0.10)
        & np.isfinite(dg2)
        & (np.abs(dg2) < 0.10)
        & np.isfinite(gr_use)
        & (gr_use > -0.5)
        & (gr_use < 1.8)
        & (mag >= 18.0)
        & (mag <= 22.0)
    )

    # Load Burst 12 BFE curve, alpha_eff, seeing-quartile slopes, and 14-bin empirical star curve
    with open(BURST12_JSON) as f:
        b12 = json.load(f)
    alpha_eff = float(b12["alpha_eff_fits"]["all_stars_np_ctrl"]["alpha_eff"])
    bfe_mids = np.array(b12["mag_40bin_bfe_profile"]["mag_mid"], dtype=np.float64)
    bfe_dt = np.array(b12["mag_40bin_bfe_profile"]["dt_mean"], dtype=np.float64)
    gc = b12["gr_14bin_curve"]
    gc_gr = np.array([r["gr_mid"] for r in gc], dtype=np.float64)
    gc_n = np.array([r["n"] for r in gc], dtype=np.float64)
    gc_dt_ctrl = np.array([r["dt_ctrl_mean"] for r in gc], dtype=np.float64)
    gc_dt_se = np.array([r["dt_ctrl_se"] for r in gc], dtype=np.float64)
    dt_ctrl_star_mean = float(np.sum(gc_n * gc_dt_ctrl) / np.sum(gc_n))

    bfe_at_qso = np.interp(np.clip(mag, bfe_mids[0], bfe_mids[-1]), bfe_mids, bfe_dt)
    dt_bfe_ctrl = (dt - bfe_at_qso) - dt_ctrl_star_mean

    # Empirical star excess at matched (g - r) (directly from 7.64M UNIONS stars, Hypothesis 4!)
    star_emp_excess_gr = gc_dt_ctrl - dt_ctrl_star_mean
    # Blue-end linear extrapolation below g-r=0.25 using Burst 12's blue-end slope (-7.402e-3/mag)
    blue_slope = float(b12["bfe_vs_chromaticity_headline"]["blue_0p25_1p05_ctrl_slope"])
    dt_pred_emp_star_curve = np.where(
        gr_use >= gc_gr[0],
        np.interp(np.clip(gr_use, gc_gr[0], gc_gr[-1]), gc_gr, star_emp_excess_gr),
        star_emp_excess_gr[0] + blue_slope * (gr_use - gc_gr[0]),
    )

    # Effective wavelength of the mean UNIONS PSF star population
    b11 = np.load(BURST11_NPZ)
    star_gr_all = b11["stars_all_gr"].astype(np.float64)
    star_lam_all = compute_star_powerlaw_lam_eff(star_gr_all)
    lam_star_ref_nm = float(np.mean(star_lam_all))

    # Seeing-dependent chromatic multiplier from Burst 12's 4 seeing quartiles:
    # slope(T_PSF) / slope_mean = c_atm + c_opt / T_PSF
    sq = b12["seeing_quartile_strat"]
    sq_tp = np.array([r["t_psf_med"] for r in sq], dtype=np.float64)
    sq_sl = np.array([r["slope_dt_dgr_ctrl"] for r in sq], dtype=np.float64)
    sq_se = np.array([r["slope_dt_dgr_ctrl_se"] for r in sq], dtype=np.float64)
    sl_mean_star = float(b12["bfe_vs_chromaticity_headline"]["np_mag_ctrl_dt_slope_per_mag"])
    seeing_chrom_fit = fit_seeing_scaling_decomposition(sq_tp, sq_sl / sl_mean_star, sq_se / abs(sl_mean_star))
    # Factor s(T_PSF) = a_atm + b_opt / T_PSF (normalized to ~1 at median T_PSF)
    chrom_seeing_scale = seeing_chrom_fit.a_mult + seeing_chrom_fit.t_host_arcsec2 / t_psf

    # -----------------------------------------------------------------------
    # STAGE 1: Emission-Line Bandpass lambda_eff(z) Tomography in MegaCam r
    # -----------------------------------------------------------------------
    print("[Burst 18 Stage 1] Computing exact MegaCam r QSO bandpass tomography...", flush=True)
    z_fine = np.linspace(0.20, 4.60, 221)
    tomo_fine = compute_qso_bandpass_tomography(
        z_fine,
        alpha_eff=alpha_eff,
        lam_star_ref_nm=lam_star_ref_nm,
        fwhm_ref_arcsec=0.69,
        zenith_deg=35.0,
        alpha_nu_uv=-0.44,
        alpha_nu_opt=-0.44,
        ew_scale=1.0,
        include_igm=True,
    )
    # Also compute EW=0 (pure continuum) and EW=1.5x sensitivity check
    tomo_ew15 = compute_qso_bandpass_tomography(
        z_fine,
        alpha_eff=alpha_eff,
        lam_star_ref_nm=lam_star_ref_nm,
        fwhm_ref_arcsec=0.69,
        zenith_deg=35.0,
        alpha_nu_uv=-0.44,
        alpha_nu_opt=-0.44,
        ew_scale=1.5,
        include_igm=True,
    )

    # Interpolate QSO-SED chromatic prediction onto every DESI QSO redshift
    dt_pred_qso_sed = np.interp(z_q, z_fine, tomo_fine["dt_qso_total"])
    dt_pred_qso_cont = np.interp(z_q, z_fine, tomo_fine["dt_cont_total"])
    dt_pred_qso_line_jump = np.interp(z_q, z_fine, tomo_fine["dt_line_jump"])
    lam_eff_qso_i = np.interp(z_q, z_fine, tomo_fine["lam_eff_qso_nm"])
    lam_eff_star_at_qso_gr = compute_star_powerlaw_lam_eff(gr_use)
    dt_pred_star_pl = predict_chromatic_dt_from_lam_eff(
        lam_eff_star_at_qso_gr, lam_star_ref_nm, alpha_eff=alpha_eff
    )

    # Seeing-adjusted QSO chromatic prediction (combining QSO lambda_eff(z) + Burst 12 32% optical 1/T_PSF)
    dt_pred_qso_sed_seeing = dt_pred_qso_sed * chrom_seeing_scale
    dt_pred_emp_star_seeing = dt_pred_emp_star_curve * chrom_seeing_scale

    # Fine redshift tomography bins (z = 0.4 to 4.2) for All PSF QSOs and Bright r < 20 PSF QSOs
    z_edges = np.concatenate([
        np.array([0.3, 0.5, 0.7, 0.9]),
        np.arange(1.0, 3.6, 0.1),
        np.array([3.6, 3.9, 4.5]),
    ])
    is_psf_m = cat["is_psf_morph"] == 1
    z_tomo_all: list[dict[str, Any]] = []
    z_tomo_bright: list[dict[str, Any]] = []

    for label, base_mask, out_list in [
        ("all_psf", ok & is_psf_m, z_tomo_all),
        ("bright_r_lt_20_psf", ok & is_psf_m & (mag < 20.0), z_tomo_bright),
    ]:
        for zl, zh in zip(z_edges[:-1], z_edges[1:]):
            m = base_mask & (z_q >= zl) & (z_q < zh)
            if np.sum(m) < 15:
                continue
            mu_obs, se_obs, n_o, n_u = object_clustered_mean_se(dt_bfe_ctrl[m], tid_q[m])
            mu_r_qso, se_r_qso, _, _ = object_clustered_mean_se(
                (dt_bfe_ctrl - dt_pred_qso_sed)[m], tid_q[m]
            )
            mu_r_emp, se_r_emp, _, _ = object_clustered_mean_se(
                (dt_bfe_ctrl - dt_pred_emp_star_curve)[m], tid_q[m]
            )
            mu_r_both, se_r_both, _, _ = object_clustered_mean_se(
                (dt_bfe_ctrl - (dt_pred_emp_star_curve + dt_pred_qso_line_jump))[m], tid_q[m]
            )
            mu_r4, se_r4, _, _ = object_clustered_mean_se(drho4[m], tid_q[m])
            out_list.append(
                {
                    "z_lo": float(zl),
                    "z_hi": float(zh),
                    "mean_z": float(np.mean(z_q[m])),
                    "n_obs": n_o,
                    "n_obj": n_u,
                    "mean_gr": float(np.mean(gr_use[m])),
                    "mean_mag": float(np.mean(mag[m])),
                    "obs_dt_bfe_ctrl": mu_obs,
                    "obs_dt_bfe_ctrl_se": se_obs,
                    "pred_qso_sed": float(np.mean(dt_pred_qso_sed[m])),
                    "pred_qso_cont": float(np.mean(dt_pred_qso_cont[m])),
                    "pred_qso_line_jump": float(np.mean(dt_pred_qso_line_jump[m])),
                    "pred_star_pl": float(np.mean(dt_pred_star_pl[m])),
                    "pred_emp_star_curve": float(np.mean(dt_pred_emp_star_curve[m])),
                    "resid_minus_qso_sed": mu_r_qso,
                    "resid_minus_qso_sed_se": se_r_qso,
                    "resid_minus_emp_star": mu_r_emp,
                    "resid_minus_emp_star_se": se_r_emp,
                    "resid_minus_emp_plus_line": mu_r_both,
                    "resid_minus_emp_plus_line_se": se_r_both,
                    "lam_eff_qso_nm": float(np.mean(lam_eff_qso_i[m])),
                    "drho4_mean": mu_r4,
                    "drho4_se": se_r4,
                }
            )

    # Quantitative regression test of emission-line sawtooth tracking in z >= 1.5 bright & all QSOs:
    # Detrend smooth host evolution with linear z, then regress residual on dt_line_jump(z)!
    line_tracking_tests: dict[str, Any] = {}
    for key_t, rows in [("all_psf_z_ge_1p5", z_tomo_all), ("bright_r_lt_20_z_ge_1p5", z_tomo_bright)]:
        sub = [r for r in rows if r["mean_z"] >= 1.5 and r["mean_z"] <= 3.6]
        zs = np.array([r["mean_z"] for r in sub])
        ys = np.array([r["obs_dt_bfe_ctrl"] - r["pred_qso_cont"] for r in sub])
        ses = np.array([r["obs_dt_bfe_ctrl_se"] for r in sub])
        lj = np.array([r["pred_qso_line_jump"] for r in sub])
        w = 1.0 / (ses * ses)
        # Fit y = c0 + c1*(z - 2.2) + gamma * dt_line_jump
        # gamma = 1.0 means exact emission-line sawtooth amplitude; gamma = 0 means no line tracking
        X = np.column_stack([np.ones_like(zs), zs - 2.2, lj])
        cov = np.linalg.inv(X.T @ (w[:, None] * X))
        beta = cov @ (X.T @ (w * ys))
        se_b = np.sqrt(np.diag(cov))
        # Also test C IV edge-to-edge jump directly: z in [2.6, 2.95] (blue edge) vs [3.15, 3.55] (red edge)
        m_base = ok & is_psf_m & ((mag < 20.0) if "bright" in key_t else np.ones_like(ok))
        m_civ_blue = m_base & (z_q >= 2.60) & (z_q < 2.95)
        m_civ_red = m_base & (z_q >= 3.15) & (z_q < 3.55)
        mb, seb, nb, _ = object_clustered_mean_se(dt_bfe_ctrl[m_civ_blue], tid_q[m_civ_blue])
        mr, ser, nr, _ = object_clustered_mean_se(dt_bfe_ctrl[m_civ_red], tid_q[m_civ_red])
        pred_civ_diff = float(np.mean(dt_pred_qso_sed[m_civ_blue]) - np.mean(dt_pred_qso_sed[m_civ_red]))
        line_tracking_tests[key_t] = {
            "n_z_bins": len(sub),
            "gamma_line_amplitude": float(beta[2]),
            "gamma_line_se": float(se_b[2]),
            "c0_baseline_at_z2p2": float(beta[0]),
            "c1_z_slope": float(beta[1]),
            "civ_blue_minus_red_obs": float(mb - mr),
            "civ_blue_minus_red_se": float(np.hypot(seb, ser)),
            "civ_blue_minus_red_pred_qso_sed": pred_civ_diff,
            "civ_n_blue": nb,
            "civ_n_red": nr,
        }

    # -----------------------------------------------------------------------
    # STAGE 2: Euclid DR1 VIS (0.1") Morphology & < 2" Companion Decomposition
    # -----------------------------------------------------------------------
    print("[Burst 18 Stage 2] Loading Euclid DR1 north_h225 (183.9 deg^2, ZERO Q1)...", flush=True)
    dr1 = _load_dr1_north_h225()
    ra_min, ra_max = float(np.min(dr1["m_right_ascension"])), float(np.max(dr1["m_right_ascension"]))
    dec_min, dec_max = float(np.min(dr1["m_declination"])), float(np.max(dr1["m_declination"]))
    print(f"[Burst 18 Stage 2] Building Euclid DR1 KD-tree ({len(dr1['m_right_ascension']):,} rows)...", flush=True)
    tree_dr1 = cKDTree(radec_to_unit_xyz(dr1["m_right_ascension"], dr1["m_declination"]))

    in_dr1_qso = ok & (ra_q >= ra_min) & (ra_q <= ra_max) & (dec_q >= dec_min) & (dec_q <= dec_max)
    idx_q_box = np.nonzero(in_dr1_qso)[0]
    vis_qso = _query_euclid_vis_and_companions(ra_q[idx_q_box], dec_q[idx_q_box], dr1, tree_dr1)

    print("[Burst 18 Stage 2] Sampling matched UNIONS PSFEx stars in Euclid DR1 north_h225...", flush=True)
    stars_box = _sample_unions_stars_in_box(ra_min, ra_max, dec_min, dec_max, max_stars=60000)
    vis_star = _query_euclid_vis_and_companions(stars_box["ra"], stars_box["dec"], dr1, tree_dr1)

    # Build magnitude- and color-matched Euclid-DR1-pure star control sample!
    # Clean Euclid-DR1-matched stars: m_point_like_prob > 0.90, m_spurious_flag == 0, blue-ish g-r < 0.6
    st_matched = vis_star["matched"] & (vis_star["spur_flag"] == 0)
    st_pure = st_matched & (vis_star["plp"] > 0.90)
    st_blue_pure = st_pure & (stars_box["gr"] < 0.60)
    st_mag_matched_pure = st_pure & (stars_box["mag"] >= 19.0) & (stars_box["mag"] <= 21.5)

    # Reference VIS half-light radius (mo_flux_radius) of pure Euclid DR1 stars
    fr_star_pure = vis_star["flux_radius"][st_pure & np.isfinite(vis_star["flux_radius"]) & (vis_star["flux_radius"] > 0)]
    star_fr_med = float(np.median(fr_star_pure))
    star_fr_p90 = float(np.percentile(fr_star_pure, 90))
    star_fr_p95 = float(np.percentile(fr_star_pure, 95))
    star_ellip_med = float(np.median(vis_star["ellip"][st_pure & np.isfinite(vis_star["ellip"])]))

    # Also compute BFE-controlled MegaCam dT/T for matched blue stars in north_h225!
    st_bfe = np.interp(np.clip(stars_box["mag"], bfe_mids[0], bfe_mids[-1]), bfe_mids, bfe_dt)
    st_dt_ctrl = (stars_box["dt_rel"] - st_bfe) - dt_ctrl_star_mean

    def _vis_group_summary(
        vis_d: dict[str, np.ndarray],
        mask_local: np.ndarray,
        dt_ctrl_arr: np.ndarray,
        pred_qso_arr: np.ndarray | None,
        pred_emp_arr: np.ndarray | None,
        tid_arr: np.ndarray | None,
        mag_arr: np.ndarray,
        gr_arr: np.ndarray,
        dr4_arr: np.ndarray,
        z_arr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        m = mask_local & vis_d["matched"] & (vis_d["spur_flag"] == 0)
        n = int(np.sum(m))
        if n < 5:
            return {"n_obs": n}
        plp = vis_d["plp"][m]
        fr = vis_d["flux_radius"][m]
        fr_ok = fr[np.isfinite(fr) & (fr > 0)]
        sr = vis_d["sersic_rad"][m]
        sr_ok = sr[np.isfinite(sr) & (sr > 0)]
        el = vis_d["ellip"][m]
        el_ok = el[np.isfinite(el)]
        if tid_arr is not None:
            mu_dt, se_dt, n_o, n_u = object_clustered_mean_se(dt_ctrl_arr[m], tid_arr[m])
            mu_r4, se_r4, _, _ = object_clustered_mean_se(dr4_arr[m], tid_arr[m])
        else:
            mu_dt = float(np.mean(dt_ctrl_arr[m]))
            se_dt = float(np.std(dt_ctrl_arr[m], ddof=1) / np.sqrt(n))
            mu_r4 = float(np.mean(dr4_arr[m]))
            se_r4 = float(np.std(dr4_arr[m], ddof=1) / np.sqrt(n))
            n_o, n_u = n, n

        res: dict[str, Any] = {
            "n_obs": n_o,
            "n_obj": n_u,
            "mean_mag": float(np.mean(mag_arr[m])),
            "mean_gr": float(np.mean(gr_arr[m])),
            "mean_z": float(np.mean(z_arr[m])) if z_arr is not None else float("nan"),
            "frac_plp_gt_0p90": float(np.mean(plp > 0.90)),
            "frac_plp_gt_0p95": float(np.mean(plp > 0.95)),
            "frac_ext_flag": float(np.mean(vis_d["ext_flag"][m] > 0)),
            "vis_flux_radius_med": float(np.median(fr_ok)) if len(fr_ok) else float("nan"),
            "vis_flux_radius_mean": float(np.mean(fr_ok)) if len(fr_ok) else float("nan"),
            "vis_flux_radius_p90": float(np.percentile(fr_ok, 90)) if len(fr_ok) else float("nan"),
            "frac_fr_gt_star_p90": float(np.mean(fr_ok > star_fr_p90)) if len(fr_ok) else float("nan"),
            "vis_sersic_rad_med": float(np.median(sr_ok)) if len(sr_ok) else float("nan"),
            "vis_ellip_med": float(np.median(el_ok)) if len(el_ok) else float("nan"),
            "comp_frac_1p0as": float(np.mean(vis_d["has_comp_1p0as"][m])),
            "comp_frac_1p5as": float(np.mean(vis_d["has_comp_1p5as"][m])),
            "comp_frac_2p0as": float(np.mean(vis_d["has_comp_2p0as"][m])),
            "sig_comp_frac_2p0as": float(np.mean(vis_d["has_sig_comp_2p0as"][m])),
            "obs_dt_bfe_ctrl": mu_dt,
            "obs_dt_bfe_ctrl_se": se_dt,
            "drho4_mean": mu_r4,
            "drho4_se": se_r4,
        }
        if pred_qso_arr is not None:
            p_q = float(np.mean(pred_qso_arr[m]))
            res["pred_qso_sed"] = p_q
            res["resid_minus_qso_sed"] = float(mu_dt - p_q)
        if pred_emp_arr is not None:
            p_e = float(np.mean(pred_emp_arr[m]))
            res["pred_emp_star_curve"] = p_e
            res["resid_minus_emp_star"] = float(mu_dt - p_e)
        return res

    q_dt_b = dt_bfe_ctrl[idx_q_box]
    q_pq_b = dt_pred_qso_sed[idx_q_box]
    q_pe_b = dt_pred_emp_star_curve[idx_q_box]
    q_tid_b = tid_q[idx_q_box]
    q_mag_b = mag[idx_q_box]
    q_gr_b = gr_use[idx_q_box]
    q_r4_b = drho4[idx_q_box]
    q_z_b = z_q[idx_q_box]

    # Ultra-pure Euclid DR1 VIS point-source QSO cut:
    # plp > 0.95, zero < 2.0" Euclid DR1 companion, flux_radius <= star_fr_p90
    q_ultra_pure = (
        (vis_qso["plp"] > 0.95)
        & (~vis_qso["has_comp_2p0as"])
        & np.isfinite(vis_qso["flux_radius"])
        & (vis_qso["flux_radius"] <= star_fr_p90)
    )
    q_has_comp = vis_qso["has_comp_2p0as"]
    q_vis_resolved = (vis_qso["plp"] <= 0.90) | (vis_qso["flux_radius"] > star_fr_p90)

    euclid_vis_summary: dict[str, Any] = {
        "n_qso_obs_in_box": int(len(idx_q_box)),
        "n_qso_obs_matched_dr1": int(np.sum(vis_qso["matched"] & (vis_qso["spur_flag"] == 0))),
        "n_star_obs_matched_dr1": int(np.sum(st_matched)),
        "star_pure_flux_radius_med": star_fr_med,
        "star_pure_flux_radius_p90": star_fr_p90,
        "star_pure_flux_radius_p95": star_fr_p95,
        "star_pure_ellip_med": star_ellip_med,
        "matched_stars_all_pure": _vis_group_summary(
            vis_star, st_pure, st_dt_ctrl, None, None, None,
            stars_box["mag"], stars_box["gr"], stars_box["drho4"],
        ),
        "matched_stars_blue_gr_lt_0p6": _vis_group_summary(
            vis_star, st_blue_pure, st_dt_ctrl, None, None, None,
            stars_box["mag"], stars_box["gr"], stars_box["drho4"],
        ),
        "matched_stars_mag_19_21p5_blue": _vis_group_summary(
            vis_star, st_blue_pure & st_mag_matched_pure, st_dt_ctrl, None, None, None,
            stars_box["mag"], stars_box["gr"], stars_box["drho4"],
        ),
        "qso_by_z": {},
        "qso_by_bright": {},
        "qso_highz_ge_1p5_purity_cuts": {},
    }

    for zname, zm in [
        ("z_lt_1", q_z_b < 1.0),
        ("z_1_2", (q_z_b >= 1.0) & (q_z_b < 2.0)),
        ("z_2_3", (q_z_b >= 2.0) & (q_z_b < 3.0)),
        ("z_ge_3", q_z_b >= 3.0),
        ("z_ge_1p5", q_z_b >= 1.5),
    ]:
        euclid_vis_summary["qso_by_z"][zname] = _vis_group_summary(
            vis_qso, zm, q_dt_b, q_pq_b, q_pe_b, q_tid_b, q_mag_b, q_gr_b, q_r4_b, q_z_b
        )

    for bname, bm in [
        ("z_ge_1p5_bright_r_lt_20", (q_z_b >= 1.5) & (q_mag_b < 20.0)),
        ("z_ge_1p5_faint_r_ge_20", (q_z_b >= 1.5) & (q_mag_b >= 20.0)),
        ("all_z_bright_r_lt_20", q_mag_b < 20.0),
        ("all_z_faint_r_ge_20", q_mag_b >= 20.0),
    ]:
        euclid_vis_summary["qso_by_bright"][bname] = _vis_group_summary(
            vis_qso, bm, q_dt_b, q_pq_b, q_pe_b, q_tid_b, q_mag_b, q_gr_b, q_r4_b, q_z_b
        )

    for cname, cm in [
        ("all_matched", q_z_b >= 1.5),
        ("plp_gt_0p90", (q_z_b >= 1.5) & (vis_qso["plp"] > 0.90)),
        ("plp_gt_0p95_no_2as_comp", (q_z_b >= 1.5) & (vis_qso["plp"] > 0.95) & (~q_has_comp)),
        ("ultra_pure_vis_pt", (q_z_b >= 1.5) & q_ultra_pure),
        ("ultra_pure_vis_pt_bright_lt_20", (q_z_b >= 1.5) & q_ultra_pure & (q_mag_b < 20.0)),
        ("ultra_pure_vis_pt_faint_ge_20", (q_z_b >= 1.5) & q_ultra_pure & (q_mag_b >= 20.0)),
        ("has_2as_companion", (q_z_b >= 1.5) & q_has_comp),
        ("vis_resolved_or_large_fr", (q_z_b >= 1.5) & q_vis_resolved),
    ]:
        euclid_vis_summary["qso_highz_ge_1p5_purity_cuts"][cname] = _vis_group_summary(
            vis_qso, cm, q_dt_b, q_pq_b, q_pe_b, q_tid_b, q_mag_b, q_gr_b, q_r4_b, q_z_b
        )

    # -----------------------------------------------------------------------
    # STAGE 3: Seeing-Scaling (1/T_PSF vs Constant), Magnitude, Variability & drho4
    # -----------------------------------------------------------------------
    print("[Burst 18 Stage 3] Running seeing-scaling, magnitude, variability & drho4 forensics...", flush=True)
    # Join auxiliary DESI DR1 photometry for long-term variability |r_UNIONS - r_DESI|
    aux = _load_desi_aux(tid_q[ok])
    pos = np.searchsorted(aux["targetid"], tid_q)
    in_aux = (pos < len(aux["targetid"])) & (aux["targetid"][np.minimum(pos, len(aux["targetid"]) - 1)] == tid_q)
    pos_s = np.where(in_aux, pos, 0)
    r_desi = np.where(in_aux, aux["r_desi"][pos_s], np.nan)
    delta_r_long = np.abs(mag - r_desi)
    dchisq_ext = np.where(in_aux, aux["dchisq_ext"][pos_s], np.nan)

    # Multi-exposure epoch-to-epoch magnitude variability sigma_mag for n_exp >= 2 QSOs
    _, inv_tid, counts_tid = np.unique(tid_q, return_inverse=True, return_counts=True)
    n_exp_obj = counts_tid[inv_tid]
    mean_mag_obj = np.bincount(inv_tid, weights=mag) / counts_tid
    var_mag_obj = np.bincount(inv_tid, weights=(mag - mean_mag_obj[inv_tid]) ** 2) / np.maximum(counts_tid - 1, 1)
    sigma_mag_obj = np.where(counts_tid >= 2, np.sqrt(var_mag_obj), np.nan)[inv_tid]

    # Define seeing-scaling samples (using seeing-adjusted empirical chromatic subtraction!)
    # Subtract both (a) QSO-SED * chrom_seeing_scale and (b) empirical blue-star * chrom_seeing_scale
    dt_resid_qso_seeing = dt_bfe_ctrl - dt_pred_qso_sed_seeing
    dt_resid_emp_seeing = dt_bfe_ctrl - dt_pred_emp_star_seeing

    # 3-regime seeing split (sharp FWHM < 0.65", median 0.65-0.80", poor > 0.80")
    # Plus 6 quantile seeing bins for exact WLS fit of dT/T_resid = a_mult + T_host / T_PSF
    fwhm_psf = np.sqrt(4.0 * np.log(2.0) * t_psf)

    def _run_seeing_suite(mask: np.ndarray, resid_arr: np.ndarray, name: str) -> dict[str, Any]:
        idx_s = np.nonzero(mask)[0]
        if len(idx_s) < 60:
            return {"n_obs": int(len(idx_s))}
        # 3 physical regimes
        regimes: dict[str, Any] = {}
        for rname, rmask in [
            ("sharp_fwhm_lt_0p65", mask & (fwhm_psf < 0.65)),
            ("median_fwhm_0p65_0p80", mask & (fwhm_psf >= 0.65) & (fwhm_psf < 0.80)),
            ("poor_fwhm_ge_0p80", mask & (fwhm_psf >= 0.80)),
        ]:
            mu_r, se_r, n_o, n_u = object_clustered_mean_se(resid_arr[rmask], tid_q[rmask])
            mu_dT, se_dT, _, _ = object_clustered_mean_se((resid_arr * t_psf)[rmask], tid_q[rmask])
            regimes[rname] = {
                "n_obs": n_o,
                "n_obj": n_u,
                "t_psf_mean": float(np.mean(t_psf[rmask])),
                "fwhm_mean": float(np.mean(fwhm_psf[rmask])),
                "dt_rel_resid": mu_r,
                "dt_rel_resid_se": se_r,
                "delta_T_resid_arcsec2": mu_dT,
                "delta_T_resid_se_arcsec2": se_dT,
            }

        # 6 quantile bins in T_PSF for WLS decomposition
        q_edges = np.quantile(t_psf[idx_s], np.linspace(0.0, 1.0, 7))
        q_edges[-1] += 1e-6
        q_bins: list[dict[str, Any]] = []
        tp_b, y_b, se_b = [], [], []
        for lo, hi in zip(q_edges[:-1], q_edges[1:]):
            bm = mask & (t_psf >= lo) & (t_psf < hi)
            mu_r, se_r, n_o, n_u = object_clustered_mean_se(resid_arr[bm], tid_q[bm])
            mu_dT, se_dT, _, _ = object_clustered_mean_se((resid_arr * t_psf)[bm], tid_q[bm])
            tp_m = float(np.mean(t_psf[bm]))
            tp_b.append(tp_m)
            y_b.append(mu_r)
            se_b.append(se_r)
            q_bins.append(
                {
                    "t_psf_mean": tp_m,
                    "fwhm_mean": float(np.mean(fwhm_psf[bm])),
                    "n_obs": n_o,
                    "n_obj": n_u,
                    "dt_rel_resid": mu_r,
                    "dt_rel_resid_se": se_r,
                    "delta_T_resid_arcsec2": mu_dT,
                    "delta_T_resid_se_arcsec2": se_dT,
                }
            )

        fit = fit_seeing_scaling_decomposition(np.array(tp_b), np.array(y_b), np.array(se_b))
        return {
            "sample": name,
            "n_obs": int(len(idx_s)),
            "n_obj": int(len(np.unique(tid_q[idx_s]))),
            "regimes_3bin": regimes,
            "quantiles_6bin": q_bins,
            "wls_fit": {
                "a_mult": fit.a_mult,
                "a_mult_se": fit.a_mult_se,
                "t_host_arcsec2": fit.t_host_arcsec2,
                "t_host_se_arcsec2": fit.t_host_se_arcsec2,
                "corr_a_t": fit.corr_a_t,
                "chi2_joint": fit.chi2_joint,
                "dof_joint": fit.dof_joint,
                "a_only": fit.a_only,
                "a_only_se": fit.a_only_se,
                "chi2_mult_only": fit.chi2_mult_only,
                "t_only_arcsec2": fit.t_only_arcsec2,
                "t_only_se_arcsec2": fit.t_only_se_arcsec2,
                "chi2_halo_only": fit.chi2_halo_only,
                "delta_chi2_halo_vs_mult": fit.delta_chi2_halo_vs_mult,
                "fwhm_equiv_halo_only_arcsec": fit.fwhm_equiv_halo_only_arcsec,
                "fwhm_equiv_joint_arcsec": fit.fwhm_equiv_joint_arcsec,
            },
        }

    m_hz = ok & is_psf_m & (z_q >= 1.5)
    m_hz_bright = m_hz & (mag < 20.0)
    m_hz_faint = m_hz & (mag >= 20.5)
    m_lz = ok & is_psf_m & (z_q < 0.8)

    # Also build global mask for Euclid-DR1-pure high-z QSOs
    m_dr1_pure_global = np.zeros(len(z_q), dtype=bool)
    m_dr1_pure_global[idx_q_box[(q_z_b >= 1.5) & (vis_qso["plp"] > 0.90) & (vis_qso["spur_flag"] == 0)]] = True

    seeing_results = {
        "burst12_star_chrom_seeing_fit": {
            "a_atm_frac": seeing_chrom_fit.a_mult,
            "a_atm_se": seeing_chrom_fit.a_mult_se,
            "b_opt_arcsec2": seeing_chrom_fit.t_host_arcsec2,
            "b_opt_se": seeing_chrom_fit.t_host_se_arcsec2,
        },
        "high_z_ge_1p5_qso_sed_resid": _run_seeing_suite(m_hz, dt_resid_qso_seeing, "high_z_ge_1p5_qso_sed"),
        "high_z_ge_1p5_emp_star_resid": _run_seeing_suite(m_hz, dt_resid_emp_seeing, "high_z_ge_1p5_emp_star"),
        "high_z_bright_lt_20_qso_sed_resid": _run_seeing_suite(
            m_hz_bright, dt_resid_qso_seeing, "high_z_bright_lt_20_qso_sed"
        ),
        "high_z_bright_lt_20_emp_star_resid": _run_seeing_suite(
            m_hz_bright, dt_resid_emp_seeing, "high_z_bright_lt_20_emp_star"
        ),
        "high_z_faint_ge_20p5_emp_star_resid": _run_seeing_suite(
            m_hz_faint, dt_resid_emp_seeing, "high_z_faint_ge_20p5_emp_star"
        ),
        "low_z_lt_0p8_host_calibration": _run_seeing_suite(
            m_lz, dt_resid_emp_seeing, "low_z_lt_0p8_host_calibration"
        ),
        "euclid_dr1_pure_high_z_emp_star_resid": _run_seeing_suite(
            m_dr1_pure_global, dt_resid_emp_seeing, "euclid_dr1_pure_high_z_emp_star"
        ),
    }

    # Magnitude stratification (BFE + AGN/host luminosity scaling) at z >= 1.5
    mag_bins = [(18.0, 19.0), (19.0, 19.5), (19.5, 20.0), (20.0, 20.5), (20.5, 21.0), (21.0, 21.5), (21.5, 22.0)]
    mag_strat: list[dict[str, Any]] = []
    for ml, mh in mag_bins:
        mm = m_hz & (mag >= ml) & (mag < mh)
        if np.sum(mm) < 20:
            continue
        mu_obs, se_obs, n_o, n_u = object_clustered_mean_se(dt_bfe_ctrl[mm], tid_q[mm])
        mu_rq, se_rq, _, _ = object_clustered_mean_se(dt_resid_qso_seeing[mm], tid_q[mm])
        mu_re, se_re, _, _ = object_clustered_mean_se(dt_resid_emp_seeing[mm], tid_q[mm])
        mu_r4, se_r4, _, _ = object_clustered_mean_se(drho4[mm], tid_q[mm])
        mag_strat.append(
            {
                "mag_lo": ml,
                "mag_hi": mh,
                "mean_mag": float(np.mean(mag[mm])),
                "mean_z": float(np.mean(z_q[mm])),
                "mean_gr": float(np.mean(gr_use[mm])),
                "n_obs": n_o,
                "n_obj": n_u,
                "obs_dt_bfe_ctrl": mu_obs,
                "obs_dt_bfe_ctrl_se": se_obs,
                "resid_qso_sed": mu_rq,
                "resid_qso_sed_se": se_rq,
                "resid_emp_star": mu_re,
                "resid_emp_star_se": se_re,
                "drho4_mean": mu_r4,
                "drho4_se": se_r4,
            }
        )

    # Variability check (epoch-to-epoch sigma_mag for n_exp >= 2 AND long-term |r_UNIONS - r_DESI|)
    variability: dict[str, Any] = {"epoch_sigma_mag_bins": [], "longterm_delta_r_bins": []}
    m_hz_multi = m_hz & np.isfinite(sigma_mag_obj)
    for vl, vh, vlabel in [
        (0.0, 0.03, "quiet_lt_0p03"),
        (0.03, 0.08, "mod_0p03_0p08"),
        (0.08, 0.20, "var_0p08_0p20"),
        (0.20, 2.0, "highvar_ge_0p20"),
    ]:
        vm = m_hz_multi & (sigma_mag_obj >= vl) & (sigma_mag_obj < vh)
        if np.sum(vm) < 20:
            continue
        mu_re, se_re, n_o, n_u = object_clustered_mean_se(dt_resid_emp_seeing[vm], tid_q[vm])
        variability["epoch_sigma_mag_bins"].append(
            {
                "bin": vlabel,
                "mean_sigma_mag": float(np.mean(sigma_mag_obj[vm])),
                "mean_mag": float(np.mean(mag[vm])),
                "n_obs": n_o,
                "n_obj": n_u,
                "resid_emp_star": mu_re,
                "resid_emp_star_se": se_re,
            }
        )

    m_hz_dr = m_hz & np.isfinite(delta_r_long)
    for dl, dh, dlabel in [
        (0.0, 0.05, "stable_lt_0p05"),
        (0.05, 0.15, "mild_0p05_0p15"),
        (0.15, 0.35, "var_0p15_0p35"),
        (0.35, 3.0, "extreme_ge_0p35"),
    ]:
        dm = m_hz_dr & (delta_r_long >= dl) & (delta_r_long < dh)
        if np.sum(dm) < 20:
            continue
        mu_re, se_re, n_o, n_u = object_clustered_mean_se(dt_resid_emp_seeing[dm], tid_q[dm])
        variability["longterm_delta_r_bins"].append(
            {
                "bin": dlabel,
                "mean_abs_dr": float(np.mean(delta_r_long[dm])),
                "mean_mag": float(np.mean(mag[dm])),
                "n_obs": n_o,
                "n_obj": n_u,
                "resid_emp_star": mu_re,
                "resid_emp_star_se": se_re,
            }
        )

    # Blue-end star calibration summary (Hypothesis 4)
    blue_star_cal = {
        "dt_ctrl_star_mean": dt_ctrl_star_mean,
        "lam_star_ref_nm": lam_star_ref_nm,
        "alpha_eff_burst12": alpha_eff,
        "blue_slope_0p25_1p05": blue_slope,
        "star_gr_0p25_emp_excess": float(star_emp_excess_gr[0]),
        "star_gr_0p25_emp_se": float(gc_dt_se[0]),
        "star_gr_0p25_pickles_alpha_eff_pred": float(
            gc[0]["dt_alpha_eff_model"] - dt_ctrl_star_mean
        ),
        "gr_14bin_emp_vs_model": [
            {
                "gr_mid": float(r["gr_mid"]),
                "n": int(r["n"]),
                "emp_excess": float(r["dt_ctrl_mean"] - dt_ctrl_star_mean),
                "emp_se": float(r["dt_ctrl_se"]),
                "alpha_eff_excess": float(r["dt_alpha_eff_model"] - dt_ctrl_star_mean),
            }
            for r in gc
        ],
    }

    # Save compact summary JSON
    out = {
        "meta": {
            "burst": "delta_burst18_desi_qso_size_excess_forensics",
            "n_clean_qso_obs": int(np.sum(ok)),
            "n_clean_qso_obj": int(len(np.unique(tid_q[ok]))),
            "euclid_dr1_only": True,
            "euclid_q1_used": False,
            "blinding_wall": "STARS_AND_DESI_QUASARS_ONLY_ZERO_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "blue_end_star_calibration": blue_star_cal,
        "stage1_bandpass_tomography": {
            "z_fine_grid": {
                "z": [float(x) for x in z_fine[::2]],
                "lam_eff_qso_nm": [float(x) for x in tomo_fine["lam_eff_qso_nm"][::2]],
                "lam_eff_cont_nm": [float(x) for x in tomo_fine["lam_eff_cont_nm"][::2]],
                "lam_eff_star_at_gr_nm": [float(x) for x in tomo_fine["lam_eff_star_at_gr_nm"][::2]],
                "dt_qso_total": [float(x) for x in tomo_fine["dt_qso_total"][::2]],
                "dt_cont_total": [float(x) for x in tomo_fine["dt_cont_total"][::2]],
                "dt_line_jump": [float(x) for x in tomo_fine["dt_line_jump"][::2]],
                "dt_line_jump_ew1p5": [float(x) for x in tomo_ew15["dt_line_jump"][::2]],
                "syn_gr": [float(x) for x in tomo_fine["syn_gr"][::2]],
            },
            "z_bins_all_psf": z_tomo_all,
            "z_bins_bright_r_lt_20_psf": z_tomo_bright,
            "line_tracking_tests": line_tracking_tests,
        },
        "stage2_euclid_dr1_vis": euclid_vis_summary,
        "stage3_seeing_mag_variability": {
            "seeing_scaling": seeing_results,
            "mag_strat_high_z_ge_1p5": mag_strat,
            "variability_high_z_ge_1p5": variability,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"[Burst 18] Wrote {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)
    # Print concise headline numbers to Slurm log for immediate verification
    print("\n=== HEADLINE SUMMARY ===", flush=True)
    print("Blue-end star calibration (g-r=0.25):",
          f"emp={blue_star_cal['star_gr_0p25_emp_excess']*1e3:+.3f}e-3,",
          f"model={blue_star_cal['star_gr_0p25_pickles_alpha_eff_pred']*1e3:+.3f}e-3", flush=True)
    for k, v in line_tracking_tests.items():
        print(f"Line tracking [{k}]: gamma={v['gamma_line_amplitude']:+.2f} +/- {v['gamma_line_se']:.2f}, "
              f"CIV blue-red obs={v['civ_blue_minus_red_obs']*1e3:+.2f} +/- {v['civ_blue_minus_red_se']*1e3:.2f}e-3 "
              f"(pred={v['civ_blue_minus_red_pred_qso_sed']*1e3:+.2f}e-3)", flush=True)
    for cname in ["all_matched", "plp_gt_0p90", "plp_gt_0p95_no_2as_comp", "ultra_pure_vis_pt", "ultra_pure_vis_pt_bright_lt_20", "has_2as_companion"]:
        r = euclid_vis_summary["qso_highz_ge_1p5_purity_cuts"][cname]
        if r.get("n_obs", 0) >= 5:
            print(f"Euclid DR1 VIS [{cname}] (N={r['n_obs']}/{r['n_obj']}): "
                  f"obs={r['obs_dt_bfe_ctrl']*1e3:+.2f}+/-{r['obs_dt_bfe_ctrl_se']*1e3:.2f}e-3, "
                  f"resid_qso={r['resid_minus_qso_sed']*1e3:+.2f}e-3, "
                  f"resid_emp={r['resid_minus_emp_star']*1e3:+.2f}e-3, "
                  f"comp2\"={r['comp_frac_2p0as']*100:.1f}%, fr_med={r['vis_flux_radius_med']:.3f}", flush=True)
    for sk in ["high_z_ge_1p5_emp_star_resid", "high_z_bright_lt_20_emp_star_resid", "high_z_faint_ge_20p5_emp_star_resid", "low_z_lt_0p8_host_calibration"]:
        sr = seeing_results[sk]
        if "wls_fit" in sr:
            wf = sr["wls_fit"]
            print(f"Seeing [{sk}]: a_mult={wf['a_mult']*1e3:+.2f}+/-{wf['a_mult_se']*1e3:.2f}e-3, "
                  f"T_host={wf['t_host_arcsec2']*1e3:+.3f}+/-{wf['t_host_se_arcsec2']*1e3:.3f}e-3 arcsec^2, "
                  f"dchi2(halo-mult)={wf['delta_chi2_halo_vs_mult']:+.1f}, "
                  f"FWHM_equiv={wf['fwhm_equiv_halo_only_arcsec']:.3f}\"", flush=True)


if __name__ == "__main__":
    main()
