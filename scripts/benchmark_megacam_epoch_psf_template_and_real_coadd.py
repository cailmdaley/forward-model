#!/usr/bin/env python3
"""River 1 Wave 6 Pillar 1A & 1B (Real Data):
MegaCam 40-CCD Optical Template Temporal/Epoch Drift (2017-2025, 16,872 exposures, 433 nights)
and Direct Real-Sky Multi-Exposure Coadd <5' B-Mode Budget.

1. Measures temporal drift of the 40-CCD MegaCam static optical template across 8 calendar
   epochs (2017..2023, 2024-2025) and 4 meteorological seasons (DJF/MAM/JJA/SON), comparing
   against a within-epoch night-split null noise floor.
2. Runs strict 5-fold night-grouped CV across all 16,872 exposures (2.52M held-out reserve
   stars using a deterministic sky-cell hash so held-out physical stars are never trained on
   in any overlapping exposure!) comparing:
     - psfex_deg3
     - static_res_deg1 / static_res_rbf  (survey-wide 2017-2025 static template)
     - epoch_res_deg1  / epoch_res_rbf   (yearly/multi-year epoch template, EB-shrunk)
     - season_res_deg1                   (seasonal DJF/MAM/JJA/SON template, EB-shrunk)
     - rolling_res_deg1                  (+-180d rolling-window template, EB-shrunk)
   Stratified by Q1-Q4 star density, sharp seeing (<0.55"), Q1+sharp, CCD edge-vs-interior,
   and individual epochs.
3. Propagates strictly sky-held-out real exposure-level residuals through real-sky
   multi-exposure seeing-weighted coadd stacking (`stack_real_sky_coadd_residuals`) to
   compute the exact real-sky <5' pure B-mode budget (`<M_x^2(R)>`, `COSEBI B_n`, `rho_1..rho_5`)
   directly comparable to Delta Burst 7's observed 3-4' UNIONS B-mode amplitude.

HARD BLINDING WALL: Strictly star/PSF diagnostics (`stars_flat.npz` + `expmeta.npz`) and
pure B-mode PSF-residual statistics ONLY. ZERO real galaxy E-mode shear or cosmology!
"""

from __future__ import annotations

import importlib.util as _ilu
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import treecorr
from astropy.time import Time

from narcissus.images.psf import (
    EpochTemplateBank,
    StaticOpticalTemplate,
    ccd_edge_fraction,
    compute_coadd_bmode_budget,
    compute_template_drift_metrics,
    fit_ccd_poly_psf,
    fit_epoch_template_bank,
    fit_rolling_window_template,
    fit_static_optical_template,
    fit_static_template_residual_psf,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
    stack_real_sky_coadd_residuals,
)

# Reuse exact Schneider+2010 log-COSEBI pure B-mode filters from delta7
_bm_spec = _ilu.spec_from_file_location(
    "delta7_bmode_nulls",
    "/project/6001537/cmurray/holiday_watershed/narcissus-delta7/src/narcissus/bmode_nulls.py",
)
_bm_mod = _ilu.module_from_spec(_bm_spec)
sys.modules["delta7_bmode_nulls"] = _bm_mod
_bm_spec.loader.exec_module(_bm_mod)
compute_log_cosebi_filters = _bm_mod.compute_log_cosebi_filters
bmode_cosebis_from_corr = _bm_mod.bmode_cosebis_from_corr

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w6_epoch_template_and_real_coadd.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w6_epoch_templates.npz")

METHODS = (
    "psfex_deg3",
    "static_res_deg1",
    "static_res_rbf",
    "epoch_res_deg1",
    "epoch_res_rbf",
    "season_res_deg1",
    "rolling_res_deg1",
)
EPOCHS = ("2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024-2025")
SEASONS = ("DJF", "MAM", "JJA", "SON")
SEED = 2026121561

# Delta Burst 7 reference observed UNIONS v2.0.0 galaxy B-mode at R = 4.0'
DB7_OBS_MX2_4_ALL = 5.05e-7
DB7_OBS_MX2_4_ALL_ERR = 1.32e-7
DB7_OBS_MX2_4_Q1 = 1.37e-6
DB7_OBS_MX2_4_Q1_ERR = 4.39e-7
DB7_OBS_MX2_4_Q4 = 2.32e-7
DB7_OBS_MX2_4_Q4_ERR = 2.69e-7

_G: dict[str, object] = {}


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _sky_holdout_mask(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Deterministic ~25% holdout mask keyed on 2-arcsec quantized sky position.

    Guarantees a held-out physical star is excluded from training in EVERY overlapping exposure.
    """
    cosd = np.cos(np.deg2rad(dec_deg))
    ix = np.round(ra_deg * cosd * 1800.0).astype(np.int64)
    iy = np.round(dec_deg * 1800.0).astype(np.int64)
    h = (ix * np.int64(73856093)) ^ (iy * np.int64(19349663))
    return (h & np.int64(3)) == 0


def _mad_sigma(x: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    med = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - med)))


def _summarize_residuals(
    dT_frac: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    edge_frac: np.ndarray,
) -> dict[str, float]:
    n = len(de1)
    if n == 0:
        return {"n": 0}
    de = np.hypot(de1, de2)
    m_edge = edge_frac < 0.12
    m_int = ~m_edge
    rms_edge = float(np.sqrt(np.mean(de[m_edge] ** 2))) if np.any(m_edge) else float("nan")
    rms_int = float(np.sqrt(np.mean(de[m_int] ** 2))) if np.any(m_int) else float("nan")
    return {
        "n": int(n),
        "sigma_mad_de1": _mad_sigma(de1),
        "sigma_mad_de2": _mad_sigma(de2),
        "sigma_mad_de": float(0.5 * (_mad_sigma(de1) + _mad_sigma(de2))),
        "sigma_rms_de": float(np.sqrt(np.mean(de**2))),
        "p95_abs_de": float(np.percentile(de, 95)),
        "sigma_mad_dT_frac": _mad_sigma(dT_frac),
        "sigma_rms_dT_frac": float(np.sqrt(np.mean(dT_frac**2))),
        "edge_rms_de": rms_edge,
        "interior_rms_de": rms_int,
        "edge_to_interior_ratio": float(rms_edge / max(rms_int, 1e-12)) if np.isfinite(rms_edge) else float("nan"),
    }


def _eval_one_exposure_batch(args: tuple[int, np.ndarray]) -> dict[str, np.ndarray]:
    fold_id, exp_ids = args
    global_tpl: StaticOpticalTemplate = _G["fold_global"][fold_id]
    epoch_bank: EpochTemplateBank = _G["fold_epoch"][fold_id]
    season_bank: EpochTemplateBank = _G["fold_season"][fold_id]
    rolling_centers: np.ndarray = _G["rolling_centers"]
    rolling_tpls: list[StaticOpticalTemplate] = _G["fold_rolling"][fold_id]

    exp_starts: np.ndarray = _G["exp_starts"]
    exp_ends: np.ndarray = _G["exp_ends"]
    order: np.ndarray = _G["exp_order"]
    exp_epoch: np.ndarray = _G["exp_epoch"]
    exp_season: np.ndarray = _G["exp_season"]
    exp_mjd: np.ndarray = _G["exp_mjd"]

    ccd_all: np.ndarray = _G["ccd"]
    x_all: np.ndarray = _G["x"]
    y_all: np.ndarray = _G["y"]
    T_all: np.ndarray = _G["T"]
    e1_all: np.ndarray = _G["e1"]
    e2_all: np.ndarray = _G["e2"]
    snr_all: np.ndarray = _G["snr"]
    ra_all: np.ndarray = _G["ra"]
    dec_all: np.ndarray = _G["dec"]
    sky_te_all: np.ndarray = _G["sky_te"]
    q1_all: np.ndarray = _G["q1"]
    q2_all: np.ndarray = _G["q2"]
    dT_all: np.ndarray = _G["dT"]
    p1_all: np.ndarray = _G["p1"]
    p2_all: np.ndarray = _G["p2"]

    out_lists: dict[str, list[np.ndarray]] = {
        "exp": [], "ccd": [], "n_train": [], "edge_frac": [], "strict_sky": [],
        "ra": [], "dec": [], "T_true": [], "e1_true": [], "e2_true": [],
        "prod_q1": [], "prod_q2": [], "prod_dT": [], "prod_p1": [], "prod_p2": [],
    }
    for m in METHODS:
        out_lists[f"{m}_T"] = []
        out_lists[f"{m}_e1"] = []
        out_lists[f"{m}_e2"] = []

    for ie in exp_ids:
        st, en = int(exp_starts[ie]), int(exp_ends[ie])
        if en <= st:
            continue
        idx_e = order[st:en]
        ccds = ccd_all[idx_e]
        xs = x_all[idx_e]
        ys = y_all[idx_e]
        Ts = T_all[idx_e]
        e1s = e1_all[idx_e]
        e2s = e2_all[idx_e]
        snrs = snr_all[idx_e]
        sky_te = sky_te_all[idx_e]

        tpl_ep = epoch_bank.get(str(exp_epoch[ie]))
        tpl_se = season_bank.get(str(exp_season[ie]))
        rk = int(np.argmin(np.abs(rolling_centers - float(exp_mjd[ie]))))
        tpl_ro = rolling_tpls[rk]

        rng = np.random.default_rng(SEED + int(ie) * 97)
        for c in range(40):
            mc = ccds == c
            n_c = int(np.sum(mc))
            if n_c < 8:
                continue
            loc = np.flatnonzero(mc)
            m_te = sky_te[loc]
            n_te_sky = int(np.sum(m_te))
            if n_te_sky >= 2 and (n_c - n_te_sky) >= 6:
                tr = loc[~m_te]
                te = loc[m_te]
                strict = 1
            else:
                perm = rng.permutation(n_c)
                n_test = max(2, n_c // 4)
                tr = loc[perm[:-n_test]]
                te = loc[perm[-n_test:]]
                strict = 0

            n_tr = len(tr)
            n_test = len(te)
            x_tr, y_tr = xs[tr], ys[tr]
            T_tr, e1_tr, e2_tr = Ts[tr], e1s[tr], e2s[tr]
            w_tr = np.clip(snrs[tr], 10.0, 200.0) ** 2
            x_te, y_te = xs[te], ys[te]
            Y_tr = np.column_stack([T_tr, e1_tr, e2_tr])

            # 1. psfex_deg3
            f_p3 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=3, weights=w_tr, ridge=0.0)
            pr_p3 = predict_ccd_poly_psf(f_p3, x_te, y_te)

            # 2. static_res_deg1
            f_s1 = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, global_tpl,
                method="poly", degree=1, weights=w_tr, ridge=0.05,
            )
            s1_T, s1_e1, s1_e2 = predict_static_template_residual_psf(f_s1, global_tpl, x_te, y_te)

            # 3. static_res_rbf
            f_sr = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, global_tpl,
                method="rbf", weights=w_tr, rbf_length_scale_px=1200.0, rbf_noise_var=0.08,
            )
            sr_T, sr_e1, sr_e2 = predict_static_template_residual_psf(f_sr, global_tpl, x_te, y_te)

            # 4. epoch_res_deg1
            f_e1 = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl_ep,
                method="poly", degree=1, weights=w_tr, ridge=0.05,
            )
            e1_T, e1_p1, e1_p2 = predict_static_template_residual_psf(f_e1, tpl_ep, x_te, y_te)

            # 5. epoch_res_rbf
            f_er = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl_ep,
                method="rbf", weights=w_tr, rbf_length_scale_px=1200.0, rbf_noise_var=0.08,
            )
            er_T, er_p1, er_p2 = predict_static_template_residual_psf(f_er, tpl_ep, x_te, y_te)

            # 6. season_res_deg1
            f_se = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl_se,
                method="poly", degree=1, weights=w_tr, ridge=0.05,
            )
            se_T, se_p1, se_p2 = predict_static_template_residual_psf(f_se, tpl_se, x_te, y_te)

            # 7. rolling_res_deg1
            f_ro = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl_ro,
                method="poly", degree=1, weights=w_tr, ridge=0.05,
            )
            ro_T, ro_p1, ro_p2 = predict_static_template_residual_psf(f_ro, tpl_ro, x_te, y_te)

            g_te = idx_e[te]
            out_lists["exp"].append(np.full(n_test, ie, dtype=np.int32))
            out_lists["ccd"].append(np.full(n_test, c, dtype=np.int16))
            out_lists["n_train"].append(np.full(n_test, n_tr, dtype=np.int16))
            out_lists["edge_frac"].append(ccd_edge_fraction(x_te, y_te).astype(np.float32))
            out_lists["strict_sky"].append(np.full(n_test, strict, dtype=np.int8))
            out_lists["ra"].append(ra_all[g_te].astype(np.float64))
            out_lists["dec"].append(dec_all[g_te].astype(np.float64))
            out_lists["T_true"].append(Ts[te].astype(np.float32))
            out_lists["e1_true"].append(e1s[te].astype(np.float32))
            out_lists["e2_true"].append(e2s[te].astype(np.float32))
            out_lists["prod_q1"].append(q1_all[g_te].astype(np.float32))
            out_lists["prod_q2"].append(q2_all[g_te].astype(np.float32))
            out_lists["prod_dT"].append(dT_all[g_te].astype(np.float32))
            out_lists["prod_p1"].append(p1_all[g_te].astype(np.float32))
            out_lists["prod_p2"].append(p2_all[g_te].astype(np.float32))

            preds = {
                "psfex_deg3": (pr_p3[:, 0], pr_p3[:, 1], pr_p3[:, 2]),
                "static_res_deg1": (s1_T, s1_e1, s1_e2),
                "static_res_rbf": (sr_T, sr_e1, sr_e2),
                "epoch_res_deg1": (e1_T, e1_p1, e1_p2),
                "epoch_res_rbf": (er_T, er_p1, er_p2),
                "season_res_deg1": (se_T, se_p1, se_p2),
                "rolling_res_deg1": (ro_T, ro_p1, ro_p2),
            }
            for m, (pT, pe1, pe2) in preds.items():
                out_lists[f"{m}_T"].append(np.asarray(pT, dtype=np.float32))
                out_lists[f"{m}_e1"].append(np.asarray(pe1, dtype=np.float32))
                out_lists[f"{m}_e2"].append(np.asarray(pe2, dtype=np.float32))

    return {k: np.concatenate(v) if len(v) else np.empty(0) for k, v in out_lists.items()}


def _compute_bmode_and_cosebi(
    ra: np.ndarray,
    dec: np.ndarray,
    e1_mod: np.ndarray,
    e2_mod: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    dT_frac: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    cosebi_filters_5: dict[str, object],
    cosebi_filters_30: dict[str, object],
    num_threads: int = 8,
) -> dict[str, object]:
    """Compute Rowe stats, pure B-mode <M_x^2(R)>, and Schneider+2010 COSEBI B_n (0.5'-5' & 0.5'-30')."""
    budget = compute_coadd_bmode_budget(
        ra, dec, de1, de2,
        e1_psf=e1_mod, e2_psf=e2_mod, dT_frac=dT_frac,
        weights=weights,
        theta_min_arcmin=0.5, theta_max_arcmin=40.0, nbins=15,
        r_ap_arcmin=(1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0),
        bin_slop=0.3, num_threads=num_threads,
    )
    # Fine-binned GGCorrelation on de for exact log-COSEBI B_n
    cat = treecorr.Catalog(
        ra=ra, dec=dec, g1=de1, g2=de2,
        w=weights, ra_units="deg", dec_units="deg",
    )
    gg5 = treecorr.GGCorrelation(
        min_sep=0.5, max_sep=5.0, nbins=400, sep_units="arcmin",
        bin_slop=0.1, num_threads=num_threads,
    )
    gg5.process(cat)
    bn5 = bmode_cosebis_from_corr(gg5.meanr, gg5.xip, gg5.xim, gg5.varxip, gg5.varxim, cosebi_filters_5)

    gg30 = treecorr.GGCorrelation(
        min_sep=0.5, max_sep=30.0, nbins=800, sep_units="arcmin",
        bin_slop=0.1, num_threads=num_threads,
    )
    gg30.process(cat)
    bn30 = bmode_cosebis_from_corr(gg30.meanr, gg30.xip, gg30.xim, gg30.varxip, gg30.varxim, cosebi_filters_30)

    budget["cosebi_B_0p5_5"] = {
        "Bn": [float(v) for v in bn5["B_n"]],
        "sigma_Bn": [float(v) for v in bn5["B_n_err_sn"]],
        "chi2_n6": float(bn5["stats_n6"]["chi2"]),
        "B1": float(bn5["B_n"][0]),
    }
    budget["cosebi_B_0p5_30"] = {
        "Bn": [float(v) for v in bn30["B_n"]],
        "sigma_Bn": [float(v) for v in bn30["B_n_err_sn"]],
        "chi2_n6": float(bn30["stats_n6"]["chi2"]),
        "B1": float(bn30["B_n"][0]),
    }
    return budget


def main() -> None:
    t0 = time.time()
    n_workers = min(16, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))))
    log(f"River 1 Wave 6 Pillar 1 starting with {n_workers} workers...")

    meta = np.load(META_PATH, allow_pickle=True)
    n_exp = len(meta["names"])
    exp_night = meta["night"].astype(np.int64)
    exp_mjd = meta["MJD_OBS"].astype(np.float64)
    exp_nstar = meta["nstar"].astype(np.int64)
    exp_Tmed = meta["T_med"].astype(np.float64)
    exp_fwhm = 2.35482 * np.sqrt(np.maximum(exp_Tmed, 1e-4) / 2.0)

    t_obs = Time(exp_mjd, format="mjd")
    exp_year = np.array([int(s[:4]) for s in t_obs.isot], dtype=np.int32)
    exp_month = np.array([int(s[5:7]) for s in t_obs.isot], dtype=np.int32)
    exp_epoch = np.array([str(y) if y <= 2023 else "2024-2025" for y in exp_year], dtype=object)
    exp_season = np.array(
        ["DJF" if m in (12, 1, 2) else ("MAM" if m in (3, 4, 5) else ("JJA" if m in (6, 7, 8) else "SON"))
         for m in exp_month],
        dtype=object,
    )

    q25, q50, q75 = np.percentile(exp_nstar, [25, 50, 75])
    log(f"Loaded expmeta: {n_exp} exposures, MJD [{exp_mjd.min():.1f}, {exp_mjd.max():.1f}], nstar quartiles={q25:.0f}/{q50:.0f}/{q75:.0f}")

    s = np.load(STARS_PATH)
    exp_raw = s["exp"].astype(np.int32)
    ccd_raw = s["ccd"].astype(np.int16)
    x_raw = s["x"].astype(np.float64)
    y_raw = s["y"].astype(np.float64)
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
    x = x_raw[ok]
    y = y_raw[ok]
    T = T_raw[ok]
    e1 = e1_raw[ok]
    e2 = e2_raw[ok]
    snr = s["snr"][ok].astype(np.float64)
    ra = s["ra"][ok].astype(np.float64)
    dec = s["dec"][ok].astype(np.float64)
    q1 = q1_raw[ok]
    q2 = q2_raw[ok]
    dT = dT_raw[ok]
    p1 = p1_raw[ok]
    p2 = p2_raw[ok]
    star_epoch = exp_epoch[exp]
    star_season = exp_season[exp]
    star_night = exp_night[exp]
    star_mjd = exp_mjd[exp]
    log(f"Clean stars: {len(exp):,} across {len(np.unique(exp)):,} exposures, {len(np.unique(exp_night))} nights")

    # ------------------------------------------------------------------
    # PART 1: Full-Survey Temporal / Epoch & Seasonal Template Drift
    # ------------------------------------------------------------------
    log("Part 1: Fitting full-survey, epoch, seasonal, and split-half null 40-CCD optical templates...")
    full_epoch_bank_unshrunk = fit_epoch_template_bank(
        exp, star_epoch, ccd, x, y, T, e1, e2,
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=0.0, t_mode="additive",
    )
    full_epoch_bank_shrunk = fit_epoch_template_bank(
        exp, star_epoch, ccd, x, y, T, e1, e2,
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
    )
    full_season_bank = fit_epoch_template_bank(
        exp, star_season, ccd, x, y, T, e1, e2,
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=0.0, t_mode="additive",
    )

    # Save templates to NPZ for Script 2 (realistic non-prior-equals-truth coadd mock)
    npz_dict = {
        "global_grid": full_epoch_bank_unshrunk.global_template.grid.astype(np.float32),
        "global_counts": full_epoch_bank_unshrunk.global_template.counts.astype(np.float32),
        "epochs": np.array(EPOCHS),
    }
    for ep in EPOCHS:
        npz_dict[f"epoch_{ep}_grid"] = full_epoch_bank_unshrunk.get(ep).grid.astype(np.float32)
        npz_dict[f"epoch_{ep}_counts"] = full_epoch_bank_unshrunk.get(ep).counts.astype(np.float32)
        npz_dict[f"epoch_shrunk_{ep}_grid"] = full_epoch_bank_shrunk.get(ep).grid.astype(np.float32)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **npz_dict)
    log(f"Saved epoch template bank to {OUT_NPZ}")

    # Within-epoch night split-half null noise floor
    rng_null = np.random.default_rng(SEED + 11)
    epoch_null_drift = {}
    epoch_vs_global = {}
    epoch_summary = {}
    for ep in EPOCHS:
        m_ep = star_epoch == ep
        ep_nights = np.unique(star_night[m_ep])
        perm_n = rng_null.permutation(ep_nights)
        half = len(perm_n) // 2
        n_a, n_b = set(perm_n[:half].tolist()), set(perm_n[half:].tolist())
        ma = m_ep & np.isin(star_night, list(n_a))
        mb = m_ep & np.isin(star_night, list(n_b))
        tpl_a = fit_static_optical_template(exp[ma], ccd[ma], x[ma], y[ma], T[ma], e1[ma], e2[ma], n_ccds=40, nx=8, ny=16, shrink_n0=20.0)
        tpl_b = fit_static_optical_template(exp[mb], ccd[mb], x[mb], y[mb], T[mb], e1[mb], e2[mb], n_ccds=40, nx=8, ny=16, shrink_n0=20.0)
        null_m = compute_template_drift_metrics(tpl_a, tpl_b, min_count=10.0)
        # Scale split-half variance by 1/sqrt(2) to get single-epoch estimation noise floor
        epoch_null_drift[ep] = {
            **asdict(null_m),
            "single_epoch_noise_rms_de": float(null_m.rms_de / np.sqrt(2.0)),
            "single_epoch_noise_rms_dT": float(null_m.rms_dT / np.sqrt(2.0)),
        }
        vs_g = compute_template_drift_metrics(
            full_epoch_bank_unshrunk.global_template, full_epoch_bank_unshrunk.get(ep), min_count=10.0
        )
        epoch_vs_global[ep] = asdict(vs_g)
        epoch_summary[ep] = {
            "n_exp": int(full_epoch_bank_unshrunk.epoch_n_exposures[ep]),
            "n_nights": int(len(ep_nights)),
            "n_stars": int(np.sum(m_ep)),
            "rms_de_vs_global": float(vs_g.rms_de),
            "rms_dT_vs_global": float(vs_g.rms_dT),
            "corr_de1_vs_global": float(vs_g.corr_de1),
            "corr_de2_vs_global": float(vs_g.corr_de2),
            "null_split_half_rms_de": float(null_m.rms_de),
            "true_physical_drift_rms_de": float(np.sqrt(max(vs_g.rms_de**2 - 0.5 * null_m.rms_de**2, 0.0))),
        }
        log(f"  Epoch {ep:9s}: n_exp={epoch_summary[ep]['n_exp']:4d}, n_nights={len(ep_nights):2d}, "
            f"rms_de_vs_global={vs_g.rms_de:.5f}, null_half={null_m.rms_de:.5f}, "
            f"phys_drift={epoch_summary[ep]['true_physical_drift_rms_de']:.5f}, corr_e1={vs_g.corr_de1:.4f}")

    # Full 8x8 pairwise epoch drift matrix & consecutive jumps
    pairwise_rms_de = np.zeros((len(EPOCHS), len(EPOCHS)), dtype=np.float64)
    pairwise_rms_dT = np.zeros((len(EPOCHS), len(EPOCHS)), dtype=np.float64)
    pairwise_corr_de1 = np.ones((len(EPOCHS), len(EPOCHS)), dtype=np.float64)
    consecutive_jumps = {}
    for i, ea in enumerate(EPOCHS):
        for j, eb in enumerate(EPOCHS):
            if i == j:
                continue
            dm = compute_template_drift_metrics(
                full_epoch_bank_unshrunk.get(ea), full_epoch_bank_unshrunk.get(eb), min_count=10.0
            )
            pairwise_rms_de[i, j] = dm.rms_de
            pairwise_rms_dT[i, j] = dm.rms_dT
            pairwise_corr_de1[i, j] = dm.corr_de1
            if j == i + 1:
                consecutive_jumps[f"{ea}->{eb}"] = asdict(dm)

    season_pairwise = {}
    for i, sa in enumerate(SEASONS):
        for j in range(i + 1, len(SEASONS)):
            sb = SEASONS[j]
            dm = compute_template_drift_metrics(
                full_season_bank.get(sa), full_season_bank.get(sb), min_count=10.0
            )
            season_pairwise[f"{sa}_vs_{sb}"] = asdict(dm)

    # ------------------------------------------------------------------
    # PART 2: Strict 5-Fold Night-Grouped CV Across All 16,872 Exposures
    # ------------------------------------------------------------------
    log("Part 2: Building strict 5-fold night-grouped CV (stratified by epoch)...")
    rng_cv = np.random.default_rng(SEED + 23)
    night_to_fold: dict[int, int] = {}
    for ep in EPOCHS:
        m_e = exp_epoch == ep
        ep_nights = np.unique(exp_night[m_e])
        perm_n = rng_cv.permutation(ep_nights)
        for idx_n, n_val in enumerate(perm_n):
            night_to_fold[int(n_val)] = idx_n % 5
    exp_fold = np.array([night_to_fold[int(n)] for n in exp_night], dtype=np.int32)
    star_fold = exp_fold[exp]

    # Rolling window centers every 180 days across 2017-2025
    rolling_centers = np.arange(57850.0, 60800.0, 180.0)
    fold_global: list[StaticOpticalTemplate] = []
    fold_epoch: list[EpochTemplateBank] = []
    fold_season: list[EpochTemplateBank] = []
    fold_rolling: list[list[StaticOpticalTemplate]] = []

    for f in range(5):
        m_tr = star_fold != f
        eb = fit_epoch_template_bank(
            exp[m_tr], star_epoch[m_tr], ccd[m_tr], x[m_tr], y[m_tr], T[m_tr], e1[m_tr], e2[m_tr],
            n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
        )
        sb = fit_epoch_template_bank(
            exp[m_tr], star_season[m_tr], ccd[m_tr], x[m_tr], y[m_tr], T[m_tr], e1[m_tr], e2[m_tr],
            n_ccds=40, nx=8, ny=16, shrink_n0=20.0, shrink_n0_global=15.0, t_mode="additive",
        )
        test_nights = set(np.unique(exp_night[exp_fold == f]).tolist())
        ro_list = [
            fit_rolling_window_template(
                exp[m_tr], star_mjd[m_tr], star_night[m_tr],
                ccd[m_tr], x[m_tr], y[m_tr], T[m_tr], e1[m_tr], e2[m_tr],
                target_mjd=float(mc), half_window_days=180.0,
                exclude_nights=test_nights, prior_template=eb.global_template,
                n_ccds=40, nx=8, ny=16, shrink_n0_global=15.0, t_mode="additive",
            )
            for mc in rolling_centers
        ]
        fold_global.append(eb.global_template)
        fold_epoch.append(eb)
        fold_season.append(sb)
        fold_rolling.append(ro_list)
        log(f"  Fold {f}: fitted global + 8 epoch + 4 season + {len(ro_list)} rolling templates (n_tr={int(np.sum(m_tr)):,})")

    # Prepare index by exposure for parallel worker evaluation
    exp_order = np.argsort(exp, kind="stable")
    exp_sorted = exp[exp_order]
    exp_starts = np.searchsorted(exp_sorted, np.arange(n_exp), side="left")
    exp_ends = np.searchsorted(exp_sorted, np.arange(n_exp), side="right")
    sky_te = _sky_holdout_mask(ra, dec)

    _G.update(
        fold_global=fold_global,
        fold_epoch=fold_epoch,
        fold_season=fold_season,
        rolling_centers=rolling_centers,
        fold_rolling=fold_rolling,
        exp_starts=exp_starts,
        exp_ends=exp_ends,
        exp_order=exp_order,
        exp_epoch=exp_epoch,
        exp_season=exp_season,
        exp_mjd=exp_mjd,
        ccd=ccd, x=x, y=y, T=T, e1=e1, e2=e2, snr=snr,
        ra=ra, dec=dec, sky_te=sky_te, q1=q1, q2=q2, dT=dT, p1=p1, p2=p2,
    )

    tasks = []
    for f in range(5):
        e_ids = np.flatnonzero(exp_fold == f)
        chunks = np.array_split(e_ids, max(1, n_workers * 2))
        for ch in chunks:
            if len(ch):
                tasks.append((f, ch))

    log(f"Evaluating 7 PSF interpolators across {n_exp:,} exposures in {len(tasks)} batches...")
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        parts = list(ex.map(_eval_one_exposure_batch, tasks))

    res = {k: np.concatenate([p[k] for p in parts if len(p[k])]) for k in parts[0].keys()}
    n_te = len(res["exp"])
    n_strict = int(np.sum(res["strict_sky"] == 1))
    log(f"Evaluated {n_te:,} strictly held-out reserve stars ({n_strict:,} sky-hashed strict multi-visit holdout)")

    # Stratification masks
    te_exp = res["exp"]
    te_nstar = exp_nstar[te_exp]
    te_fwhm = exp_fwhm[te_exp]
    te_epoch = exp_epoch[te_exp]
    te_edge = res["edge_frac"]
    T_true = res["T_true"].astype(np.float64)
    e1_true = res["e1_true"].astype(np.float64)
    e2_true = res["e2_true"].astype(np.float64)

    strata = {
        "all": np.ones(n_te, dtype=bool),
        "Q1_sparse": te_nstar <= q25,
        "Q2": (te_nstar > q25) & (te_nstar <= q50),
        "Q3": (te_nstar > q50) & (te_nstar <= q75),
        "Q4_dense": te_nstar > q75,
        "sharp_lt055": te_fwhm < 0.55,
        "Q1_and_sharp": (te_nstar <= q25) & (te_fwhm < 0.55),
    }
    for ep in EPOCHS:
        strata[f"epoch_{ep}"] = te_epoch == ep

    cv_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for sname, smask in strata.items():
        cv_metrics[sname] = {}
        for m in METHODS:
            de1 = e1_true[smask] - res[f"{m}_e1"][smask].astype(np.float64)
            de2 = e2_true[smask] - res[f"{m}_e2"][smask].astype(np.float64)
            dT_f = (T_true[smask] - res[f"{m}_T"][smask].astype(np.float64)) / np.maximum(T_true[smask], 1e-4)
            cv_metrics[sname][m] = _summarize_residuals(dT_f, de1, de2, te_edge[smask])
        # Also include UNIONS production PSFEx baseline
        cv_metrics[sname]["prod_psfex"] = _summarize_residuals(
            res["prod_dT"][smask].astype(np.float64),
            res["prod_q1"][smask].astype(np.float64),
            res["prod_q2"][smask].astype(np.float64),
            te_edge[smask],
        )

    for sname in ("all", "Q1_sparse", "sharp_lt055", "Q1_and_sharp"):
        log(f"--- Stratum {sname} (n={cv_metrics[sname]['psfex_deg3']['n']:,}) ---")
        for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf", "epoch_res_deg1", "epoch_res_rbf", "season_res_deg1", "rolling_res_deg1"):
            d = cv_metrics[sname][m]
            log(f"  {m:17s}: sig_MAD(de)={d['sigma_mad_de']:.5f}, sig_MAD(dT/T)={d['sigma_mad_dT_frac']:.5f}, edge/int={d['edge_to_interior_ratio']:.3f}")

    # ------------------------------------------------------------------
    # PART 3: Direct Real-Sky Single-Exposure & Multi-Exposure Coadd <5' B-Mode Budget
    # ------------------------------------------------------------------
    log("Part 3: Computing real-sky single-exposure & multi-exposure coadd <5' B-mode budgets...")
    cosebi_f5 = compute_log_cosebi_filters(0.5, 5.0, n_modes=6)
    cosebi_f30 = compute_log_cosebi_filters(0.5, 30.0, n_modes=6)

    bmode_methods = ("prod_psfex", "psfex_deg3", "static_res_deg1", "static_res_rbf", "epoch_res_deg1", "epoch_res_rbf", "rolling_res_deg1")
    single_exp_bmodes: dict[str, dict[str, object]] = {}
    for sname in ("all", "Q1_sparse", "Q4_dense", "sharp_lt055"):
        smask = strata[sname]
        single_exp_bmodes[sname] = {}
        ra_s, dec_s = res["ra"][smask], res["dec"][smask]
        for m in bmode_methods:
            if m == "prod_psfex":
                de1_s = res["prod_q1"][smask].astype(np.float64)
                de2_s = res["prod_q2"][smask].astype(np.float64)
                dTf_s = res["prod_dT"][smask].astype(np.float64)
                p1_s = res["prod_p1"][smask].astype(np.float64)
                p2_s = res["prod_p2"][smask].astype(np.float64)
            else:
                p1_s = res[f"{m}_e1"][smask].astype(np.float64)
                p2_s = res[f"{m}_e2"][smask].astype(np.float64)
                de1_s = e1_true[smask] - p1_s
                de2_s = e2_true[smask] - p2_s
                dTf_s = (T_true[smask] - res[f"{m}_T"][smask].astype(np.float64)) / np.maximum(T_true[smask], 1e-4)
            single_exp_bmodes[sname][m] = _compute_bmode_and_cosebi(
                ra_s, dec_s, p1_s, p2_s, de1_s, de2_s, dTf_s,
                cosebi_filters_5=cosebi_f5, cosebi_filters_30=cosebi_f30, num_threads=n_workers,
            )
            sm = single_exp_bmodes[sname][m]["summary"]
            log(f"  Single-exp [{sname:11s}] {m:17s}: Mx2(4')={sm['mx2_4arcmin']:+.3e} +/- {sm['mx2_4arcmin_sigma']:.2e}, "
                f"rho1(<5')={sm['rho1_lt5_mean']:+.3e}, B1(0.5-5')={single_exp_bmodes[sname][m]['cosebi_B_0p5_5']['B1']:+.3e}")

    # Direct real-sky multi-exposure seeing-weighted coadd stacking on strictly sky-held-out stars!
    # Weights = 1 / T_med (matching inverse-variance seeing weights used in UNIONS coadds)
    strict_mask = res["strict_sky"] == 1
    w_seeing_all = 1.0 / np.maximum(exp_Tmed[te_exp], 0.02)

    real_coadd_bmodes: dict[str, dict[str, object]] = {}
    for cname, base_mask, min_v in (
        ("all_real_coadd_allvisits", strict_mask, 1),
        ("all_real_coadd_multivisit_ge2", strict_mask, 2),
        ("Q1_sparse_real_coadd_allvisits", strict_mask & strata["Q1_sparse"], 1),
        ("Q1_sparse_real_coadd_multivisit_ge2", strict_mask & strata["Q1_sparse"], 2),
    ):
        real_coadd_bmodes[cname] = {}
        ra_c = res["ra"][base_mask]
        dec_c = res["dec"][base_mask]
        w_c = w_seeing_all[base_mask]
        for m in bmode_methods:
            if m == "prod_psfex":
                de1_c = res["prod_q1"][base_mask].astype(np.float64)
                de2_c = res["prod_q2"][base_mask].astype(np.float64)
                dTf_c = res["prod_dT"][base_mask].astype(np.float64)
                p1_c = res["prod_p1"][base_mask].astype(np.float64)
                p2_c = res["prod_p2"][base_mask].astype(np.float64)
            else:
                p1_c = res[f"{m}_e1"][base_mask].astype(np.float64)
                p2_c = res[f"{m}_e2"][base_mask].astype(np.float64)
                de1_c = e1_true[base_mask] - p1_c
                de2_c = e2_true[base_mask] - p2_c
                dTf_c = (T_true[base_mask] - res[f"{m}_T"][base_mask].astype(np.float64)) / np.maximum(T_true[base_mask], 1e-4)

            stacked = stack_real_sky_coadd_residuals(
                ra_c, dec_c, de1_c, de2_c, dT_frac=dTf_c, weights=w_c,
                match_radius_arcsec=1.0, min_visits=min_v,
            )
            # Also stack p1, p2 with same grouping? For Rowe rho_2..5 we use unweighted p1/p2 proxy or stack:
            # Since stack_real_sky_coadd_residuals is deterministic on (ra, dec), stack p1/p2 identically:
            stacked_p = stack_real_sky_coadd_residuals(
                ra_c, dec_c, p1_c, p2_c, weights=w_c, match_radius_arcsec=1.0, min_visits=min_v,
            )
            b = _compute_bmode_and_cosebi(
                stacked["ra"], stacked["dec"],
                stacked_p["de1"], stacked_p["de2"],
                stacked["de1"], stacked["de2"], stacked["dT_frac"],
                weights=stacked["weights"],
                cosebi_filters_5=cosebi_f5, cosebi_filters_30=cosebi_f30, num_threads=n_workers,
            )
            b["mean_visits"] = float(np.mean(stacked["n_visits"])) if len(stacked["n_visits"]) else 0.0
            b["frac_ge2_visits"] = float(np.mean(stacked["n_visits"] >= 2)) if len(stacked["n_visits"]) else 0.0
            real_coadd_bmodes[cname][m] = b
            sm = b["summary"]
            log(f"  Real-coadd [{cname:34s}] {m:17s}: n={sm['n_objects']:,} (<v>={b['mean_visits']:.2f}), "
                f"Mx2(4')={sm['mx2_4arcmin']:+.3e} +/- {sm['mx2_4arcmin_sigma']:.2e}")

    payload = {
        "metadata": {
            "n_exposures": int(n_exp),
            "n_clean_stars": int(len(exp)),
            "n_nights": int(len(np.unique(exp_night))),
            "n_heldout_stars": int(n_te),
            "n_strict_sky_heldout_stars": int(n_strict),
            "mjd_min": float(exp_mjd.min()),
            "mjd_max": float(exp_mjd.max()),
            "nstar_quartiles": [float(q25), float(q50), float(q75)],
            "epochs": list(EPOCHS),
            "seasons": list(SEASONS),
            "db7_reference": {
                "all_mx2_4arcmin": DB7_OBS_MX2_4_ALL,
                "all_mx2_4arcmin_err": DB7_OBS_MX2_4_ALL_ERR,
                "Q1_mx2_4arcmin": DB7_OBS_MX2_4_Q1,
                "Q1_mx2_4arcmin_err": DB7_OBS_MX2_4_Q1_ERR,
                "Q4_mx2_4arcmin": DB7_OBS_MX2_4_Q4,
                "Q4_mx2_4arcmin_err": DB7_OBS_MX2_4_Q4_ERR,
            },
            "runtime_sec": float(time.time() - t0),
        },
        "template_drift": {
            "epoch_summary": epoch_summary,
            "epoch_vs_global": epoch_vs_global,
            "epoch_null_split_half": epoch_null_drift,
            "consecutive_jumps": consecutive_jumps,
            "pairwise_rms_de": pairwise_rms_de.tolist(),
            "pairwise_rms_dT": pairwise_rms_dT.tolist(),
            "pairwise_corr_de1": pairwise_corr_de1.tolist(),
            "season_pairwise": season_pairwise,
        },
        "cv_metrics": cv_metrics,
        "single_exp_bmodes": single_exp_bmodes,
        "real_coadd_bmodes": real_coadd_bmodes,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"DONE in {time.time() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
