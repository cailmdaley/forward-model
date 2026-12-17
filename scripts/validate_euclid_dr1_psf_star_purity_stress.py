#!/usr/bin/env python3
"""River 1 Wave 6 Pillar 2:
Euclid DR1 Wide North (184 deg^2, NOT Q1!) PSF-Star Purity & Interpolation Stress Test.

Uses STRICTLY Euclid DR1 MER/VIS catalogues on Nibi (NEVER Euclid Q1):
  1. Euclid DR1 Wide North `north_h225` (184 deg^2, 12 FITS files, 12.09M sources)
  2. Euclid DR1 Wide North untruncated VIS < 25.0 (`dr1_wide_b28, b41, b47, b57`, 46.1 deg^2,
     6.22M sources) + `dr1_edfn_deep` (31.0 deg^2, 4.89M sources)

Three complementary measurements:
  Part A: Exact real-data cross-match census of UNIONS PSF stars (`stars_flat.npz`) vs
          Euclid DR1 (unresolved galaxies, close binaries/pairs <1.5") stratified by
          magnitude, seeing (<0.55" sharp seeing), and star density (Q1-Q4), plus empirical
          contaminant (de, dT/T) perturbation distributions.
  Part B: Direct real-exposure DR1-purification ablation on overlapping MegaCam exposures
          in DR1 Wide North: compare `psfex_deg3`, `static_res_deg1`, `static_res_rbf`
          trained on unpurified vs DR1-purified PSF stars, evaluated strictly on held-out
          DR1-confirmed isolated true stars.
  Part C: Controlled contamination-rate stress test (`f_contam = 0%, DR1_gal, DR1_all, 2%,
          5%, 10%`) drawing empirical DR1 galaxy & binary perturbations into 32 5-exposure
          dithered MegaCam tiles (sparse 12/CCD & sharp-seeing <0.55") to measure exact
          degradation in PSF interpolation residuals and <5' pure B-mode `<M_x^2(4')>`.

HARD BLINDING WALL: Strictly star/PSF diagnostics, Euclid DR1 star/galaxy truth, and
mock pure B-mode simulations ONLY. ZERO real galaxy E-mode shear or cosmology!
"""

from __future__ import annotations

import glob
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import treecorr
from astropy.io import fits
from scipy.spatial import cKDTree

from narcissus.images.psf import (
    StaticOpticalTemplate,
    build_default_megacam_dither,
    ccd_edge_fraction,
    eval_static_optical_template,
    fit_ccd_poly_psf,
    fit_static_optical_template,
    fit_static_template_residual_psf,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
TPL_CACHE = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w5_static_optical_template.npz")
DR1_WIDE_DIR = Path("/project/6001537/cmurray/euclid_dr1_sg_validation/data")
DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w6_euclid_dr1_psf_purity_stress.json")

SEED = 2026121563
PIXEL_SCALE = 0.187
CCD_NX = 2048.0
CCD_NY = 4612.0
CCD_W_ARC = CCD_NX * PIXEL_SCALE
CCD_H_ARC = CCD_NY * PIXEL_SCALE
GAP_X_ARC = 13.1
GAP_Y_ARC = 13.1
PITCH_X = CCD_W_ARC + GAP_X_ARC
PITCH_Y = CCD_H_ARC + GAP_Y_ARC
N_COLS = 10
N_ROWS = 4

_G: dict[str, object] = {}


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_r = np.deg2rad(ra_deg)
    dec_r = np.deg2rad(dec_deg)
    cosd = np.cos(dec_r)
    return np.column_stack([cosd * np.cos(ra_r), cosd * np.sin(ra_r), np.sin(dec_r)])


def _chord(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _mad_sigma(x: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _crossmatch_dr1_catalog(
    s_ra: np.ndarray,
    s_dec: np.ndarray,
    d_ra: np.ndarray,
    d_dec: np.ndarray,
    d_plp: np.ndarray,
    d_ext: np.ndarray,
    d_bin: np.ndarray | None = None,
    match_arcsec: float = 0.7,
    pair_arcsec: float = 1.5,
) -> dict[str, np.ndarray]:
    """Match UNIONS PSF stars against a Euclid DR1 catalog (nearest + 2nd-nearest companion)."""
    # Bounding box pre-filter on stars
    m_box = (
        (s_ra >= float(d_ra.min()) - 0.05) & (s_ra <= float(d_ra.max()) + 0.05)
        & (s_dec >= float(d_dec.min()) - 0.05) & (s_dec <= float(d_dec.max()) + 0.05)
    )
    idx_box = np.flatnonzero(m_box)
    if len(idx_box) == 0:
        return {"star_idx": np.empty(0, dtype=np.int64)}

    tree = cKDTree(_radec_to_xyz(d_ra, d_dec))
    s_xyz = _radec_to_xyz(s_ra[idx_box], s_dec[idx_box])
    dists, inds = tree.query(s_xyz, k=2, distance_upper_bound=_chord(pair_arcsec), workers=4)

    d1_arc = 2.0 * np.arcsin(np.clip(dists[:, 0] / 2.0, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0
    d2_arc = 2.0 * np.arcsin(np.clip(dists[:, 1] / 2.0, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0
    matched = np.isfinite(d1_arc) & (d1_arc <= match_arcsec) & (inds[:, 0] < len(d_ra))

    s_m = idx_box[matched]
    i1 = inds[matched, 0]
    has_pair_1p5 = np.isfinite(d2_arc[matched]) & (d2_arc[matched] <= pair_arcsec) & (inds[matched, 1] < len(d_ra))
    has_pair_1p0 = np.isfinite(d2_arc[matched]) & (d2_arc[matched] <= 1.0) & (inds[matched, 1] < len(d_ra))

    plp = d_plp[i1].astype(np.float64)
    ext = d_ext[i1].astype(np.int32)
    bflag = np.zeros(len(i1), dtype=np.int32) if d_bin is None else d_bin[i1].astype(np.int32)

    # Classification:
    # 0 = clean isolated star (plp >= 0.5 & ext == 0 & not pair/binary)
    # 1 = close pair / binary star (plp >= 0.5 & ext == 0 & (has_pair_1p5 | binary_flag == 1))
    # 2 = ambiguous / compact extended (0.2 <= plp < 0.5 or (ext == 1 & plp >= 0.2))
    # 3 = definite unresolved galaxy (plp < 0.2)
    is_gal_def = (plp < 0.2)
    is_ambig = (~is_gal_def) & ((plp < 0.5) | (ext == 1))
    is_star = (~is_gal_def) & (~is_ambig)
    is_binary = is_star & (has_pair_1p5 | (bflag == 1))
    is_clean = is_star & (~is_binary)

    cls = np.zeros(len(i1), dtype=np.int8)
    cls[is_binary] = 1
    cls[is_ambig] = 2
    cls[is_gal_def] = 3

    return {
        "star_idx": s_m,
        "cls": cls,
        "plp": plp,
        "sep1_arcsec": d1_arc[matched],
        "has_pair_1p0": has_pair_1p0,
        "has_pair_1p5": has_pair_1p5,
        "binary_flag": bflag,
    }


def _summarize_purity_table(
    cls: np.ndarray,
    has_pair_1p0: np.ndarray,
    has_pair_1p5: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    dT: np.ndarray,
) -> dict[str, object]:
    n = len(cls)
    if n == 0:
        return {"n": 0}
    de = np.hypot(q1, q2)
    out: dict[str, object] = {
        "n": int(n),
        "frac_clean_isolated_star": float(np.mean(cls == 0)),
        "frac_close_pair_or_binary": float(np.mean(cls == 1)),
        "frac_ambiguous": float(np.mean(cls == 2)),
        "frac_definite_galaxy": float(np.mean(cls == 3)),
        "frac_total_nonstar": float(np.mean(cls >= 2)),
        "frac_total_contaminated": float(np.mean(cls >= 1)),
        "frac_pair_lt1p0": float(np.mean(has_pair_1p0)),
        "frac_pair_lt1p5": float(np.mean(has_pair_1p5)),
        "by_class": {},
    }
    for cname, cid in (("clean_star", 0), ("binary_pair", 1), ("ambiguous", 2), ("definite_galaxy", 3)):
        m = cls == cid
        if int(np.sum(m)) >= 5:
            out["by_class"][cname] = {
                "n": int(np.sum(m)),
                "rms_de": float(np.sqrt(np.mean(de[m] ** 2))),
                "sigma_mad_de": float(0.5 * (_mad_sigma(q1[m]) + _mad_sigma(q2[m]))),
                "med_dT_frac": float(np.median(dT[m])),
                "sigma_mad_dT_frac": _mad_sigma(dT[m]),
            }
        else:
            out["by_class"][cname] = {"n": int(np.sum(m))}
    return out


def _sky_to_megacam_ccd(u_arc: np.ndarray, v_arc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u0 = u_arc + 0.5 * (N_COLS * PITCH_X - GAP_X_ARC)
    v0 = v_arc + 0.5 * (N_ROWS * PITCH_Y - GAP_Y_ARC)
    col = np.floor(u0 / PITCH_X).astype(np.int64)
    row = np.floor(v0 / PITCH_Y).astype(np.int64)
    in_x = u0 - col * PITCH_X
    in_y = v0 - row * PITCH_Y
    valid = (
        (col >= 0) & (col < N_COLS) & (row >= 0) & (row < N_ROWS)
        & (in_x >= 0.0) & (in_x < CCD_W_ARC)
        & (in_y >= 0.0) & (in_y < CCD_H_ARC)
    )
    ccd = np.where(valid, row * N_COLS + col, -1)
    x_px = np.clip(in_x / PIXEL_SCALE + 1.0, 1.0, CCD_NX)
    y_px = np.clip(in_y / PIXEL_SCALE + 1.0, 1.0, CCD_NY)
    return ccd, x_px, y_px, valid


def _stress_tile_worker(args: tuple[str, float, int]) -> dict[str, object]:
    """Simulate one 5-exposure dithered tile with empirical DR1 contaminant injection into training stars."""
    regime, f_contam, tile_idx = args
    tpl: StaticOpticalTemplate = _G["tpl"]
    contam_dT: np.ndarray = _G["contam_dT"]
    contam_de1: np.ndarray = _G["contam_de1"]
    contam_de2: np.ndarray = _G["contam_de2"]

    rng = np.random.default_rng(SEED + hash((regime, int(round(f_contam * 10000)), tile_idx)) % (2**31 - 1))
    dither = build_default_megacam_dither(n_exp=5)
    dx_arc = np.asarray(dither.offsets_arcsec)[:, 0]
    dy_arc = np.asarray(dither.offsets_arcsec)[:, 1]

    if regime == "Q1_sparse_12":
        n_star_ccd = 12
        exp_fwhms = np.array([0.52, 0.62, 0.70, 0.78, 0.86])
    else:  # sharp_sparse_lt055
        n_star_ccd = 16
        exp_fwhms = np.array([0.46, 0.49, 0.51, 0.53, 0.54])

    exp_Ts = 2.0 * (exp_fwhms / 2.35482) ** 2
    exp_w = (1.0 / exp_Ts) / np.sum(1.0 / exp_Ts)

    n_gal = 10_000
    half_box = 1500.0
    u_gal = rng.uniform(-half_box, half_box, size=n_gal)
    v_gal = rng.uniform(-half_box, half_box, size=n_gal)

    T_true = np.zeros(n_gal)
    e1_true = np.zeros(n_gal)
    e2_true = np.zeros(n_gal)
    w_tot = np.zeros(n_gal)
    methods = ("psfex_deg3", "static_res_deg1", "static_res_rbf")
    pred = {m: [np.zeros(n_gal), np.zeros(n_gal), np.zeros(n_gal)] for m in methods}

    for iexp in range(5):
        T_med = float(exp_Ts[iexp])
        w_e = float(exp_w[iexp])
        e1_tr_exp = float(rng.normal(0.0, 0.022))
        e2_tr_exp = float(rng.normal(0.0, 0.022))

        gu = u_gal - dx_arc[iexp]
        gv = v_gal - dy_arc[iexp]
        g_ccd, g_x, g_y, g_valid = _sky_to_megacam_ccd(gu, gv)
        g_vidx = np.flatnonzero(g_valid)
        g_ccd_v, g_x_v, g_y_v = g_ccd[g_valid], g_x[g_valid], g_y[g_valid]

        for c in range(40):
            mg = g_ccd_v == c
            if not np.any(mg):
                continue
            x_tr = rng.uniform(1.0, CCD_NX, size=n_star_ccd)
            y_tr = rng.uniform(1.0, CCD_NY, size=n_star_ccd)
            opt_s = eval_static_optical_template(tpl, c, x_tr, y_tr)
            T_tr = T_med + opt_s[:, 0] + rng.normal(0.0, 0.004 * T_med / 0.16, size=n_star_ccd)
            e1_tr = e1_tr_exp + opt_s[:, 1] + rng.normal(0.0, 0.0055, size=n_star_ccd)
            e2_tr = e2_tr_exp + opt_s[:, 2] + rng.normal(0.0, 0.0055, size=n_star_ccd)

            # Inject real empirical DR1 contaminants into training stars at rate f_contam
            if f_contam > 0.0:
                is_c = rng.random(n_star_ccd) < f_contam
                n_c = int(np.sum(is_c))
                if n_c > 0:
                    pick = rng.integers(0, len(contam_dT), size=n_c)
                    T_tr[is_c] *= (1.0 + contam_dT[pick])
                    e1_tr[is_c] += contam_de1[pick]
                    e2_tr[is_c] += contam_de2[pick]

            x_g, y_g = g_x_v[mg], g_y_v[mg]
            opt_g = eval_static_optical_template(tpl, c, x_g, y_g)
            g_out = g_vidx[mg]
            T_true[g_out] += w_e * (T_med + opt_g[:, 0])
            e1_true[g_out] += w_e * (e1_tr_exp + opt_g[:, 1])
            e2_true[g_out] += w_e * (e2_tr_exp + opt_g[:, 2])
            w_tot[g_out] += w_e

            Y_tr = np.column_stack([T_tr, e1_tr, e2_tr])
            f_p3 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=3, ridge=0.0)
            pr_p3 = predict_ccd_poly_psf(f_p3, x_g, y_g)

            f_s1 = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="poly", degree=1, ridge=0.05
            )
            s1_T, s1_1, s1_2 = predict_static_template_residual_psf(f_s1, tpl, x_g, y_g)

            f_sr = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="rbf",
                rbf_length_scale_px=1200.0, rbf_noise_var=0.08,
            )
            sr_T, sr_1, sr_2 = predict_static_template_residual_psf(f_sr, tpl, x_g, y_g)

            for m, (pT, p1, p2) in (
                ("psfex_deg3", (pr_p3[:, 0], pr_p3[:, 1], pr_p3[:, 2])),
                ("static_res_deg1", (s1_T, s1_1, s1_2)),
                ("static_res_rbf", (sr_T, sr_1, sr_2)),
            ):
                pred[m][0][g_out] += w_e * pT
                pred[m][1][g_out] += w_e * p1
                pred[m][2][g_out] += w_e * p2

    ok = w_tot > 0.3
    u_ok, v_ok, w_ok = u_gal[ok] / 60.0, v_gal[ok] / 60.0, w_tot[ok]
    T_t, e1_t, e2_t = T_true[ok] / w_ok, e1_true[ok] / w_ok, e2_true[ok] / w_ok
    r_ap = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)

    out = {"methods": {}}
    for m in methods:
        pT = pred[m][0][ok] / w_ok
        p1 = pred[m][1][ok] / w_ok
        p2 = pred[m][2][ok] / w_ok
        de1, de2 = e1_t - p1, e2_t - p2
        dT_f = (T_t - pT) / np.maximum(T_t, 1e-4)
        cat = treecorr.Catalog(x=u_ok, y=v_ok, g1=de1, g2=de2, x_units="arcmin", y_units="arcmin")
        gg = treecorr.GGCorrelation(
            min_sep=0.2, max_sep=18.0, bin_size=0.05, sep_units="arcmin", bin_slop=0.1, num_threads=1
        )
        gg.process(cat)
        _, _, mx2, _, _ = gg.calculateMapSq(R=r_ap, m2_uform="Schneider")
        out["methods"][m] = {
            "sigma_mad_de": float(0.5 * (_mad_sigma(de1) + _mad_sigma(de2))),
            "sigma_rms_de": float(np.sqrt(np.mean(de1**2 + de2**2))),
            "sigma_mad_dT_frac": _mad_sigma(dT_f),
            "mx2_4arcmin": float(mx2[2]),
        }
    return out


def main() -> None:
    t0 = time.time()
    n_workers = min(16, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))))
    log(f"River 1 Wave 6 Pillar 2 (Euclid DR1 Wide North ONLY) starting ({n_workers} workers)...")

    meta = np.load(META_PATH, allow_pickle=True)
    exp_nstar = meta["nstar"].astype(np.int64)
    exp_Tmed = meta["T_med"].astype(np.float64)
    exp_fwhm = 2.35482 * np.sqrt(np.maximum(exp_Tmed, 1e-4) / 2.0)
    q25, q50, q75 = np.percentile(exp_nstar, [25, 50, 75])

    s = np.load(STARS_PATH)
    exp_raw = s["exp"].astype(np.int32)
    ccd_raw = s["ccd"].astype(np.int16)
    p1_raw, p2_raw = s["p1"].astype(np.float64), s["p2"].astype(np.float64)
    q1_raw, q2_raw = s["q1"].astype(np.float64), s["q2"].astype(np.float64)
    Tp_raw, dT_raw = s["Tp"].astype(np.float64), s["dT"].astype(np.float64)
    T_raw = Tp_raw / np.clip(1.0 - dT_raw, 0.5, 1.5)
    e1_raw, e2_raw = p1_raw + q1_raw, p2_raw + q2_raw
    ok = (
        np.isfinite(T_raw) & np.isfinite(e1_raw) & np.isfinite(e2_raw)
        & (Tp_raw > 0.02) & (Tp_raw < 1.5) & (np.abs(dT_raw) < 0.35)
        & (np.abs(q1_raw) < 0.25) & (np.abs(q2_raw) < 0.25)
        & (ccd_raw >= 0) & (ccd_raw < 40)
    )
    exp = exp_raw[ok]
    ccd = ccd_raw[ok]
    x = s["x"][ok].astype(np.float64)
    y = s["y"][ok].astype(np.float64)
    ra = s["ra"][ok].astype(np.float64)
    dec = s["dec"][ok].astype(np.float64)
    T, e1, e2 = T_raw[ok], e1_raw[ok], e2_raw[ok]
    q1, q2, dT = q1_raw[ok], q2_raw[ok], dT_raw[ok]
    snr = s["snr"][ok].astype(np.float64)
    mag = s["mag"][ok].astype(np.float64)
    star_fwhm = exp_fwhm[exp]
    star_nstar = exp_nstar[exp]

    # Load static template for real-exposure DR1 ablation & stress test
    if TPL_CACHE.exists():
        d = np.load(TPL_CACHE)
        tpl = StaticOpticalTemplate(
            grid=d["grid"].astype(np.float64), counts=d["counts"].astype(np.float64),
            n_ccds=int(d["n_ccds"]), nx=int(d["nx"]), ny=int(d["ny"]),
            ccd_nx=float(d["ccd_nx"]), ccd_ny=float(d["ccd_ny"]),
            shrink_n0=float(d["shrink_n0"]), t_mode="additive",
        )
    else:
        tpl = fit_static_optical_template(exp, ccd, x, y, T, e1, e2, n_ccds=40, nx=8, ny=16, shrink_n0=20.0)

    # ------------------------------------------------------------------
    # PART A1: Cross-match against untruncated VIS < 25.0 DR1 Wide North (4 patches, 46.1 deg^2)
    # ------------------------------------------------------------------
    log("Part A1: Cross-matching UNIONS PSF stars vs Euclid DR1 Wide North untruncated VIS < 25.0 (4 patches)...")
    wide_parquets = sorted(DR1_WIDE_DIR.glob("dr1_wide_b*.parquet"))
    wide_matches_idx, wide_matches_cls, wide_p10, wide_p15 = [], [], [], []
    for pq_path in wide_parquets:
        tbl = pq.read_table(
            pq_path,
            columns=["right_ascension", "declination", "point_like_prob", "extended_flag", "binary_flag"],
        )
        m = _crossmatch_dr1_catalog(
            ra, dec,
            tbl["right_ascension"].to_numpy(),
            tbl["declination"].to_numpy(),
            tbl["point_like_prob"].to_numpy(),
            tbl["extended_flag"].to_numpy(),
            tbl["binary_flag"].to_numpy(),
        )
        log(f"  {pq_path.name}: matched {len(m['star_idx']):,} UNIONS PSF star detections")
        if len(m["star_idx"]):
            wide_matches_idx.append(m["star_idx"])
            wide_matches_cls.append(m["cls"])
            wide_p10.append(m["has_pair_1p0"])
            wide_p15.append(m["has_pair_1p5"])

    w_idx = np.concatenate(wide_matches_idx)
    w_cls = np.concatenate(wide_matches_cls)
    w_p10 = np.concatenate(wide_p10)
    w_p15 = np.concatenate(wide_p15)
    # Deduplicate if any patch boundary overlapped
    _, uniq_w = np.unique(w_idx, return_index=True)
    w_idx, w_cls, w_p10, w_p15 = w_idx[uniq_w], w_cls[uniq_w], w_p10[uniq_w], w_p15[uniq_w]

    # ------------------------------------------------------------------
    # PART A2: Cross-match against full 184 deg^2 Euclid DR1 Wide North (`north_h225`, 12 FITS)
    # ------------------------------------------------------------------
    log("Part A2: Cross-matching UNIONS PSF stars vs full 184 deg^2 Euclid DR1 Wide North (north_h225)...")
    n_fits = sorted(DR1_NORTH_H225_DIR.glob("*.fits"))
    n_matches_idx, n_matches_cls, n_p10, n_p15 = [], [], [], []
    for fp in n_fits:
        with fits.open(fp, memmap=True) as hdul:
            dat = hdul[1].data
            d_ra = np.asarray(dat["m_right_ascension"], dtype=np.float64)
            d_dec = np.asarray(dat["m_declination"], dtype=np.float64)
            d_plp = np.asarray(dat["m_point_like_prob"], dtype=np.float64)
            d_ext = np.asarray(dat["m_extended_flag"], dtype=np.int32)
        m = _crossmatch_dr1_catalog(ra, dec, d_ra, d_dec, d_plp, d_ext, None)
        if len(m["star_idx"]):
            n_matches_idx.append(m["star_idx"])
            n_matches_cls.append(m["cls"])
            n_p10.append(m["has_pair_1p0"])
            n_p15.append(m["has_pair_1p5"])
    n_idx = np.concatenate(n_matches_idx)
    n_cls = np.concatenate(n_matches_cls)
    n_p10 = np.concatenate(n_p10)
    n_p15 = np.concatenate(n_p15)
    _, uniq_n = np.unique(n_idx, return_index=True)
    n_idx, n_cls, n_p10, n_p15 = n_idx[uniq_n], n_cls[uniq_n], n_p10[uniq_n], n_p15[uniq_n]
    log(f"  DR1 Wide North 184 deg^2 (north_h225): {len(n_idx):,} matched UNIONS PSF star detections across {len(np.unique(exp[n_idx]))} exposures")
    log(f"  DR1 Wide North untruncated VIS<25 (46.1 deg^2): {len(w_idx):,} matched UNIONS PSF star detections across {len(np.unique(exp[w_idx]))} exposures")

    def _build_census(idx_arr: np.ndarray, cls_arr: np.ndarray, p10_arr: np.ndarray, p15_arr: np.ndarray) -> dict[str, object]:
        m_mag = mag[idx_arr]
        m_fwhm = star_fwhm[idx_arr]
        m_nstar = star_nstar[idx_arr]
        m_q1, m_q2, m_dT = q1[idx_arr], q2[idx_arr], dT[idx_arr]
        res_c: dict[str, object] = {
            "all": _summarize_purity_table(cls_arr, p10_arr, p15_arr, m_q1, m_q2, m_dT),
            "by_mag": {},
            "by_seeing": {},
            "by_density": {},
        }
        for lbl, mask in (
            ("r<19", m_mag < 19.0),
            ("19-20", (m_mag >= 19.0) & (m_mag < 20.0)),
            ("20-21", (m_mag >= 20.0) & (m_mag < 21.0)),
            ("21-22", (m_mag >= 21.0) & (m_mag < 22.0)),
            ("r>=22", m_mag >= 22.0),
        ):
            res_c["by_mag"][lbl] = _summarize_purity_table(cls_arr[mask], p10_arr[mask], p15_arr[mask], m_q1[mask], m_q2[mask], m_dT[mask])
        for lbl, mask in (
            ("sharp_lt055", m_fwhm < 0.55),
            ("good_055_070", (m_fwhm >= 0.55) & (m_fwhm < 0.70)),
            ("med_070_085", (m_fwhm >= 0.70) & (m_fwhm < 0.85)),
            ("poor_gt085", m_fwhm >= 0.85),
        ):
            res_c["by_seeing"][lbl] = _summarize_purity_table(cls_arr[mask], p10_arr[mask], p15_arr[mask], m_q1[mask], m_q2[mask], m_dT[mask])
        for lbl, mask in (
            ("Q1_sparse", m_nstar <= q25),
            ("Q2_Q3", (m_nstar > q25) & (m_nstar <= q75)),
            ("Q4_dense", m_nstar > q75),
        ):
            res_c["by_density"][lbl] = _summarize_purity_table(cls_arr[mask], p10_arr[mask], p15_arr[mask], m_q1[mask], m_q2[mask], m_dT[mask])
        return res_c

    census_wide_vis25 = _build_census(w_idx, w_cls, w_p10, w_p15)
    census_north_184 = _build_census(n_idx, n_cls, n_p10, n_p15)
    log(f"  VIS<25 census (n={census_wide_vis25['all']['n']:,}): clean={100*census_wide_vis25['all']['frac_clean_isolated_star']:.2f}%, "
        f"binary/pair={100*census_wide_vis25['all']['frac_close_pair_or_binary']:.2f}%, "
        f"non-star(gal+amb)={100*census_wide_vis25['all']['frac_total_nonstar']:.2f}% "
        f"(def_gal={100*census_wide_vis25['all']['frac_definite_galaxy']:.2f}%)")
    log(f"  184deg2 north_h225 (n={census_north_184['all']['n']:,}): clean={100*census_north_184['all']['frac_clean_isolated_star']:.2f}%, "
        f"binary/pair={100*census_north_184['all']['frac_close_pair_or_binary']:.2f}%, "
        f"non-star={100*census_north_184['all']['frac_total_nonstar']:.2f}%")

    # ------------------------------------------------------------------
    # PART B: Direct Real-Exposure DR1-Purification Ablation (on real DR1 Wide North CCDs)
    # ------------------------------------------------------------------
    log("Part B: Running direct real-exposure DR1-purification ablation on DR1 Wide North CCDs...")
    # Map every star in stars_flat to its DR1 class (-1 = outside DR1 footprint)
    star_dr1_cls = np.full(len(exp), -1, dtype=np.int8)
    star_dr1_cls[n_idx] = n_cls
    star_dr1_cls[w_idx] = w_cls  # prefer untruncated VIS < 25 where overlapping

    matched_exps = np.unique(exp[star_dr1_cls >= 0])
    rng_ab = np.random.default_rng(SEED + 31)
    ablation_errs: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {
        stratum: {
            arm: {m: {"de1": [], "de2": [], "dT": []} for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf")}
            for arm in ("unpurified", "dr1_no_gal", "dr1_clean_only")
        }
        for stratum in ("all", "sparse_ntrain_lt20", "sharp_lt055")
    }

    exp_order = np.argsort(exp, kind="stable")
    exp_sorted = exp[exp_order]
    exp_starts = np.searchsorted(exp_sorted, np.arange(len(exp_nstar)), side="left")
    exp_ends = np.searchsorted(exp_sorted, np.arange(len(exp_nstar)), side="right")

    n_ccds_tested = 0
    for ie in matched_exps:
        st, en = int(exp_starts[ie]), int(exp_ends[ie])
        idx_e = exp_order[st:en]
        ccds_e = ccd[idx_e]
        cls_e = star_dr1_cls[idx_e]
        fwhm_e = float(exp_fwhm[ie])

        for c in range(40):
            mc = (ccds_e == c) & (cls_e >= 0)
            if int(np.sum(mc)) < 10:
                continue
            loc = idx_e[mc]
            cls_c = star_dr1_cls[loc]
            # Hold out 25% of DR1-confirmed CLEAN isolated stars for evaluation
            clean_pos = np.flatnonzero(cls_c == 0)
            if len(clean_pos) < 8:
                continue
            perm = rng_ab.permutation(len(clean_pos))
            n_te = max(2, len(clean_pos) // 4)
            te_local = clean_pos[perm[:n_te]]
            is_te = np.zeros(len(loc), dtype=bool)
            is_te[te_local] = True

            te = loc[is_te]
            tr_all = loc[~is_te]
            tr_nogal = tr_all[star_dr1_cls[tr_all] <= 1]
            tr_clean = tr_all[star_dr1_cls[tr_all] == 0]
            if len(tr_clean) < 6:
                continue

            n_ccds_tested += 1
            x_te, y_te = x[te], y[te]
            T_te, e1_te, e2_te = T[te], e1[te], e2[te]
            strata_hit = ["all"]
            if len(tr_all) < 20:
                strata_hit.append("sparse_ntrain_lt20")
            if fwhm_e < 0.55:
                strata_hit.append("sharp_lt055")

            for arm, tr in (("unpurified", tr_all), ("dr1_no_gal", tr_nogal), ("dr1_clean_only", tr_clean)):
                x_tr, y_tr = x[tr], y[tr]
                T_tr, e1_tr, e2_tr = T[tr], e1[tr], e2[tr]
                w_tr = np.clip(snr[tr], 10.0, 200.0) ** 2
                Y_tr = np.column_stack([T_tr, e1_tr, e2_tr])

                f_p3 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=3, weights=w_tr, ridge=0.0)
                pr_p3 = predict_ccd_poly_psf(f_p3, x_te, y_te)

                f_s1 = fit_static_template_residual_psf(
                    c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="poly", degree=1, weights=w_tr, ridge=0.05
                )
                s1_T, s1_1, s1_2 = predict_static_template_residual_psf(f_s1, tpl, x_te, y_te)

                f_sr = fit_static_template_residual_psf(
                    c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="rbf", weights=w_tr,
                    rbf_length_scale_px=1200.0, rbf_noise_var=0.08,
                )
                sr_T, sr_1, sr_2 = predict_static_template_residual_psf(f_sr, tpl, x_te, y_te)

                for m, (pT, p1, p2) in (
                    ("psfex_deg3", (pr_p3[:, 0], pr_p3[:, 1], pr_p3[:, 2])),
                    ("static_res_deg1", (s1_T, s1_1, s1_2)),
                    ("static_res_rbf", (sr_T, sr_1, sr_2)),
                ):
                    de1 = e1_te - p1
                    de2 = e2_te - p2
                    dT_f = (T_te - pT) / np.maximum(T_te, 1e-4)
                    for st_name in strata_hit:
                        ablation_errs[st_name][arm][m]["de1"].append(de1)
                        ablation_errs[st_name][arm][m]["de2"].append(de2)
                        ablation_errs[st_name][arm][m]["dT"].append(dT_f)

    real_ablation_summary: dict[str, object] = {"n_ccds_tested": int(n_ccds_tested), "strata": {}}
    for st_name, arms in ablation_errs.items():
        real_ablation_summary["strata"][st_name] = {}
        for arm, mdict in arms.items():
            real_ablation_summary["strata"][st_name][arm] = {}
            for m, lsts in mdict.items():
                if not lsts["de1"]:
                    real_ablation_summary["strata"][st_name][arm][m] = {"n": 0}
                    continue
                d1 = np.concatenate(lsts["de1"])
                d2 = np.concatenate(lsts["de2"])
                dt = np.concatenate(lsts["dT"])
                real_ablation_summary["strata"][st_name][arm][m] = {
                    "n": int(len(d1)),
                    "sigma_mad_de": float(0.5 * (_mad_sigma(d1) + _mad_sigma(d2))),
                    "sigma_rms_de": float(np.sqrt(np.mean(d1**2 + d2**2))),
                    "sigma_mad_dT_frac": _mad_sigma(dt),
                }
        if real_ablation_summary["strata"][st_name]["unpurified"]["psfex_deg3"]["n"] > 0:
            log(f"  Real ablation [{st_name:18s}] (n={real_ablation_summary['strata'][st_name]['unpurified']['psfex_deg3']['n']:,}):")
            for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf"):
                u_rms = real_ablation_summary["strata"][st_name]["unpurified"][m]["sigma_rms_de"]
                c_rms = real_ablation_summary["strata"][st_name]["dr1_clean_only"][m]["sigma_rms_de"]
                log(f"    {m:16s}: unpurified RMS={u_rms:.5f} -> dr1_clean_only RMS={c_rms:.5f} (delta={100*(u_rms/c_rms - 1):+.2f}%)")

    # ------------------------------------------------------------------
    # PART C: Controlled Contamination Stress Test on 32 5-Exposure Coadd Tiles
    # ------------------------------------------------------------------
    log("Part C: Running controlled DR1 contaminant stress test on 32 5-exposure coadd tiles...")
    # Extract empirical contaminant (dT, q1, q2) pool from untruncated VIS < 25 DR1 contaminants (cls >= 1)
    m_contam = w_cls >= 1
    contam_idx = w_idx[m_contam]
    # Excess shift relative to clean stars' median dT
    clean_dT_med = float(np.median(dT[w_idx[w_cls == 0]]))
    contam_dT = (dT[contam_idx] - clean_dT_med).astype(np.float64)
    contam_de1 = q1[contam_idx].astype(np.float64)
    contam_de2 = q2[contam_idx].astype(np.float64)
    f_dr1_nonstar = float(census_wide_vis25["all"]["frac_total_nonstar"])
    f_dr1_all = float(census_wide_vis25["all"]["frac_total_contaminated"])
    log(f"  Empirical DR1 contaminant pool: n={len(contam_idx):,}, f_nonstar={100*f_dr1_nonstar:.2f}%, f_all(gal+bin)={100*f_dr1_all:.2f}%")

    _G.update(tpl=tpl, contam_dT=contam_dT, contam_de1=contam_de1, contam_de2=contam_de2)
    f_grid = [0.0, f_dr1_nonstar, f_dr1_all, 0.02, 0.05, 0.10]
    f_labels = ["0pct_clean", "dr1_nonstar", "dr1_gal_plus_bin", "2pct", "5pct", "10pct"]
    n_tiles_stress = 32
    ctx = multiprocessing.get_context("fork")

    stress_results: dict[str, object] = {
        "n_tiles": n_tiles_stress,
        "f_contam_grid": dict(zip(f_labels, [float(v) for v in f_grid])),
        "regimes": {},
    }
    for regime in ("Q1_sparse_12", "sharp_sparse_lt055"):
        stress_results["regimes"][regime] = {}
        for flbl, fc in zip(f_labels, f_grid):
            tasks = [(regime, fc, i) for i in range(n_tiles_stress)]
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                t_outs = list(ex.map(_stress_tile_worker, tasks))
            entry = {"f_contam": float(fc), "methods": {}}
            for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf"):
                mx2_vals = np.array([t["methods"][m]["mx2_4arcmin"] for t in t_outs])
                rms_vals = np.array([t["methods"][m]["sigma_rms_de"] for t in t_outs])
                mad_vals = np.array([t["methods"][m]["sigma_mad_de"] for t in t_outs])
                dT_vals = np.array([t["methods"][m]["sigma_mad_dT_frac"] for t in t_outs])
                entry["methods"][m] = {
                    "sigma_mad_de": float(np.mean(mad_vals)),
                    "sigma_rms_de": float(np.mean(rms_vals)),
                    "sigma_mad_dT_frac": float(np.mean(dT_vals)),
                    "mx2_4arcmin": float(np.mean(mx2_vals)),
                    "mx2_4arcmin_sem": float(np.std(mx2_vals, ddof=1) / np.sqrt(n_tiles_stress)),
                }
            stress_results["regimes"][regime][flbl] = entry
            log(f"  Stress [{regime:18s}] {flbl:16s} (f={100*fc:5.2f}%): "
                f"psfex3 Mx2={entry['methods']['psfex_deg3']['mx2_4arcmin']:+.2e}, "
                f"s1 Mx2={entry['methods']['static_res_deg1']['mx2_4arcmin']:+.2e}, "
                f"srbf Mx2={entry['methods']['static_res_rbf']['mx2_4arcmin']:+.2e}")

    payload = {
        "metadata": {
            "euclid_release": "Euclid DR1 ONLY (no Q1 used anywhere)",
            "dr1_wide_vis25_files": [p.name for p in wide_parquets],
            "dr1_north_h225_n_fits": len(n_fits),
            "runtime_sec": float(time.time() - t0),
        },
        "census_dr1_wide_vis25": census_wide_vis25,
        "census_dr1_north_184deg2": census_north_184,
        "real_exposure_dr1_ablation": real_ablation_summary,
        "controlled_contamination_stress": stress_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"DONE in {time.time() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
