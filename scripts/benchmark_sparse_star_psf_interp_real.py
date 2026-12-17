#!/usr/bin/env python3
"""River 1 Wave 5 Pillar 1 + Real Reserve-Star B-Mode Verification:
Benchmark static-template-residual PSF interpolation vs standard per-CCD degree-2/3 PSFEx
polynomials across real UNIONS MegaCam reserve stars (16,872 exposures, 11.19M stars) with
strict 5-fold night-grouped CV and held-out reserve stars.

Stratifies by:
- Exposure star-density quartiles Q1-Q4 (matching Delta Burst 7)
- Per-CCD training star count (N_train < 12, 12-19, 20-29, >= 30)
- Seeing regime (sharp seeing FWHM < 0.55", normal 0.55-0.80", poor > 0.80")
- Combined sparse + sharp seeing (N_train < 20 and FWHM < 0.55")
- CCD-edge vs interior overshoot (edge_frac < 0.12 vs >= 0.12)
- Controlled N_train subsampling curve (N_train = 8, 12, 16, 20, 28 on dense CCDs)
- Rowe statistics rho_1..rho_5 and pure B-mode <M_x^2(R)> of PSF residuals in Q1 vs Q4

HARD BLINDING WALL: Strictly star/PSF diagnostics (stars_flat.npz + expmeta.npz) and pure
B-mode PSF-residual stats ONLY. ZERO real galaxy shear or cosmology!
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from narcissus.images.psf import (
    StaticOpticalTemplate,
    ccd_edge_fraction,
    compute_rowe_stats_and_bmodes,
    fit_ccd_poly_psf,
    fit_static_optical_template,
    fit_static_template_residual_psf,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w5_real_star_psf_interp_bench.json")
OUT_TPL = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w5_static_optical_template.npz")

METHODS = ("psfex_deg2", "psfex_deg3", "static_res_deg1", "static_res_deg2_ridge", "static_res_rbf")
SEED = 202612155

# Shared worker state (forked read-only on Linux)
_G: dict[str, object] = {}


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _eval_one_exposure_batch(args: tuple[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Evaluate all 5 interpolators on held-out reserve stars for a chunk of exposures in one CV fold."""
    fold_id, exp_ids = args
    tpl: StaticOpticalTemplate = _G["fold_templates"][fold_id]
    exp_starts: np.ndarray = _G["exp_starts"]
    exp_ends: np.ndarray = _G["exp_ends"]
    order: np.ndarray = _G["exp_order"]
    ccd_all: np.ndarray = _G["ccd"]
    x_all: np.ndarray = _G["x"]
    y_all: np.ndarray = _G["y"]
    T_all: np.ndarray = _G["T"]
    e1_all: np.ndarray = _G["e1"]
    e2_all: np.ndarray = _G["e2"]
    snr_all: np.ndarray = _G["snr"]
    ra_all: np.ndarray = _G["ra"]
    dec_all: np.ndarray = _G["dec"]
    q1_all: np.ndarray = _G["q1"]
    q2_all: np.ndarray = _G["q2"]
    dT_all: np.ndarray = _G["dT"]
    p1_all: np.ndarray = _G["p1"]
    p2_all: np.ndarray = _G["p2"]

    out_lists: dict[str, list[np.ndarray]] = {
        "exp": [], "ccd": [], "n_train": [], "edge_frac": [],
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

        # Deterministic per-exposure RNG for 75%/25% train/held-out-reserve split per CCD
        rng = np.random.default_rng(SEED + int(ie) * 97)
        for c in range(40):
            mc = ccds == c
            n_c = int(np.sum(mc))
            if n_c < 8:
                continue
            loc = np.flatnonzero(mc)
            perm = rng.permutation(n_c)
            n_test = max(2, n_c // 4)
            n_tr = n_c - n_test
            tr = loc[perm[:n_tr]]
            te = loc[perm[n_tr:]]

            x_tr, y_tr = xs[tr], ys[tr]
            T_tr, e1_tr, e2_tr = Ts[tr], e1s[tr], e2s[tr]
            w_tr = np.clip(snrs[tr], 10.0, 200.0) ** 2
            x_te, y_te = xs[te], ys[te]
            Y_tr = np.column_stack([T_tr, e1_tr, e2_tr])

            # 1. Standard per-CCD degree-2 PSFEx polynomial
            f_p2 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=2, weights=w_tr, ridge=0.0)
            pr_p2 = predict_ccd_poly_psf(f_p2, x_te, y_te)

            # 2. Standard per-CCD degree-3 PSFEx polynomial
            f_p3 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=3, weights=w_tr, ridge=0.0)
            pr_p3 = predict_ccd_poly_psf(f_p3, x_te, y_te)

            # 3. Static-template-residual + degree-1 polynomial
            f_s1 = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl,
                method="poly", degree=1, weights=w_tr, ridge=0.05,
            )
            s1_T, s1_e1, s1_e2 = predict_static_template_residual_psf(f_s1, tpl, x_te, y_te)

            # 4. Static-template-residual + degree-2 ridge polynomial
            f_s2 = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl,
                method="poly", degree=2, weights=w_tr, ridge=0.5,
            )
            s2_T, s2_e1, s2_e2 = predict_static_template_residual_psf(f_s2, tpl, x_te, y_te)

            # 5. Static-template-residual + Matérn-3/2 RBF-GP
            f_sr = fit_static_template_residual_psf(
                c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl,
                method="rbf", weights=w_tr, rbf_length_scale_px=1200.0, rbf_noise_var=0.08,
            )
            sr_T, sr_e1, sr_e2 = predict_static_template_residual_psf(f_sr, tpl, x_te, y_te)

            g_te = idx_e[te]
            out_lists["exp"].append(np.full(n_test, ie, dtype=np.int32))
            out_lists["ccd"].append(np.full(n_test, c, dtype=np.int16))
            out_lists["n_train"].append(np.full(n_test, n_tr, dtype=np.int16))
            out_lists["edge_frac"].append(ccd_edge_fraction(x_te, y_te).astype(np.float32))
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
                "psfex_deg2": (pr_p2[:, 0], pr_p2[:, 1], pr_p2[:, 2]),
                "psfex_deg3": (pr_p3[:, 0], pr_p3[:, 1], pr_p3[:, 2]),
                "static_res_deg1": (s1_T, s1_e1, s1_e2),
                "static_res_deg2_ridge": (s2_T, s2_e1, s2_e2),
                "static_res_rbf": (sr_T, sr_e1, sr_e2),
            }
            for m, (pT, pe1, pe2) in preds.items():
                out_lists[f"{m}_T"].append(pT.astype(np.float32))
                out_lists[f"{m}_e1"].append(pe1.astype(np.float32))
                out_lists[f"{m}_e2"].append(pe2.astype(np.float32))

    if not out_lists["exp"]:
        return {}
    return {k: np.concatenate(v) for k, v in out_lists.items()}


def _compute_stratum_metrics(
    mask: np.ndarray,
    T_true: np.ndarray,
    e1_true: np.ndarray,
    e2_true: np.ndarray,
    edge_frac: np.ndarray,
    preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    prod_res: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, object]:
    """Compute RMS/MAD residual metrics and CCD-edge overshoot for a held-out star stratum."""
    n = int(np.sum(mask))
    if n < 20:
        return {"n_stars": n}
    Tt = T_true[mask].astype(np.float64)
    e1t = e1_true[mask].astype(np.float64)
    e2t = e2_true[mask].astype(np.float64)
    ef = edge_frac[mask]
    m_edge = ef < 0.12
    m_int = ~m_edge

    out: dict[str, object] = {
        "n_stars": n,
        "n_edge": int(np.sum(m_edge)),
        "n_interior": int(np.sum(m_int)),
        "methods": {},
    }

    def _stats(dT_rel: np.ndarray, de1: np.ndarray, de2: np.ndarray) -> dict[str, float]:
        # Clip extreme 5-sigma catastrophic outliers only for reporting robust std alongside raw RMS
        de_mag = np.hypot(de1, de2)
        rms_dT = float(np.sqrt(np.mean(dT_rel**2)))
        mad_dT = float(1.4826 * np.median(np.abs(dT_rel - np.median(dT_rel))))
        rms_de = float(np.sqrt(np.mean(de1**2 + de2**2) / 2.0))
        mad_de = float(1.4826 * np.median(np.abs(np.concatenate([de1, de2]))))
        p95_de = float(np.percentile(de_mag, 95))
        p95_dT = float(np.percentile(np.abs(dT_rel), 95))

        e_rms_de = float(np.sqrt(np.mean(de1[m_edge] ** 2 + de2[m_edge] ** 2) / 2.0)) if np.any(m_edge) else float("nan")
        i_rms_de = float(np.sqrt(np.mean(de1[m_int] ** 2 + de2[m_int] ** 2) / 2.0)) if np.any(m_int) else float("nan")
        e_rms_dT = float(np.sqrt(np.mean(dT_rel[m_edge] ** 2))) if np.any(m_edge) else float("nan")
        i_rms_dT = float(np.sqrt(np.mean(dT_rel[m_int] ** 2))) if np.any(m_int) else float("nan")
        return {
            "sigma_dT_over_T_rms": rms_dT,
            "sigma_dT_over_T_mad": mad_dT,
            "sigma_de_rms": rms_de,
            "sigma_de_mad": mad_de,
            "p95_abs_dT_over_T": p95_dT,
            "p95_de_mag": p95_de,
            "edge_sigma_de_rms": e_rms_de,
            "interior_sigma_de_rms": i_rms_de,
            "edge_overshoot_de_ratio": float(e_rms_de / max(i_rms_de, 1e-12)),
            "edge_sigma_dT_rms": e_rms_dT,
            "interior_sigma_dT_rms": i_rms_dT,
            "edge_overshoot_dT_ratio": float(e_rms_dT / max(i_rms_dT, 1e-12)),
        }

    for m, (pT, pe1, pe2) in preds.items():
        dT_rel = (Tt - pT[mask].astype(np.float64)) / np.maximum(Tt, 1e-6)
        de1 = e1t - pe1[mask].astype(np.float64)
        de2 = e2t - pe2[mask].astype(np.float64)
        out["methods"][m] = _stats(dT_rel, de1, de2)

    # Also record production PSFEx (trained on ~4x more stars) for reference
    pq1, pq2, pdT = prod_res
    out["methods"]["prod_psfex_ref_4x_stars"] = _stats(
        pdT[mask].astype(np.float64), pq1[mask].astype(np.float64), pq2[mask].astype(np.float64)
    )
    return out


def run_controlled_ntrain_scaling(
    fold_templates: list[StaticOpticalTemplate],
    exp_fold: np.ndarray,
    exp_starts: np.ndarray,
    exp_ends: np.ndarray,
    order: np.ndarray,
    ccd_all: np.ndarray,
    x_all: np.ndarray,
    y_all: np.ndarray,
    T_all: np.ndarray,
    e1_all: np.ndarray,
    e2_all: np.ndarray,
    snr_all: np.ndarray,
) -> dict[str, object]:
    """Controlled N_train scaling curve on dense real CCDs (N_stars >= 40, fixed 10 held-out test stars)."""
    rng = np.random.default_rng(SEED + 777)
    n_train_grid = [8, 12, 16, 20, 28]
    # Find up to 1,500 dense real exposure-CCDs with N_stars >= 40 spread across all 5 folds
    dense_ccds: list[tuple[int, int, np.ndarray]] = []
    n_exp = len(exp_starts)
    exp_perm = rng.permutation(n_exp)
    for ie in exp_perm:
        st, en = int(exp_starts[ie]), int(exp_ends[ie])
        if en - st < 800:
            continue
        idx_e = order[st:en]
        ccds = ccd_all[idx_e]
        for c in range(40):
            loc = np.flatnonzero(ccds == c)
            if len(loc) >= 40:
                dense_ccds.append((int(ie), int(c), idx_e[loc]))
                if len(dense_ccds) >= 1500:
                    break
        if len(dense_ccds) >= 1500:
            break

    log(f"Controlled N_train scaling: selected {len(dense_ccds)} dense real CCDs (N_stars >= 40)")
    results: dict[str, object] = {"n_dense_ccds": len(dense_ccds), "n_train_grid": n_train_grid, "curves": {}}
    for n_tr in n_train_grid:
        errs_dT = {m: [] for m in METHODS}
        errs_de = {m: [] for m in METHODS}
        errs_edge_de = {m: [] for m in METHODS}
        for ie, c, gidx in dense_ccds:
            tpl = fold_templates[int(exp_fold[ie])]
            perm = rng.permutation(len(gidx))
            te = gidx[perm[:10]]
            tr = gidx[perm[10 : 10 + n_tr]]
            x_tr, y_tr = x_all[tr], y_all[tr]
            T_tr, e1_tr, e2_tr = T_all[tr], e1_all[tr], e2_all[tr]
            w_tr = np.clip(snr_all[tr], 10.0, 200.0) ** 2
            x_te, y_te = x_all[te], y_all[te]
            T_te, e1_te, e2_te = T_all[te], e1_all[te], e2_all[te]
            m_edge = ccd_edge_fraction(x_te, y_te) < 0.12
            Y_tr = np.column_stack([T_tr, e1_tr, e2_tr])

            f_p2 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=2, weights=w_tr, ridge=0.0)
            pr_p2 = predict_ccd_poly_psf(f_p2, x_te, y_te)
            f_p3 = fit_ccd_poly_psf(x_tr, y_tr, Y_tr, degree=3, weights=w_tr, ridge=0.0)
            pr_p3 = predict_ccd_poly_psf(f_p3, x_te, y_te)
            f_s1 = fit_static_template_residual_psf(c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="poly", degree=1, weights=w_tr, ridge=0.05)
            s1_T, s1_e1, s1_e2 = predict_static_template_residual_psf(f_s1, tpl, x_te, y_te)
            f_s2 = fit_static_template_residual_psf(c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="poly", degree=2, weights=w_tr, ridge=0.5)
            s2_T, s2_e1, s2_e2 = predict_static_template_residual_psf(f_s2, tpl, x_te, y_te)
            f_sr = fit_static_template_residual_psf(c, x_tr, y_tr, T_tr, e1_tr, e2_tr, tpl, method="rbf", weights=w_tr, rbf_length_scale_px=1200.0, rbf_noise_var=0.08)
            sr_T, sr_e1, sr_e2 = predict_static_template_residual_psf(f_sr, tpl, x_te, y_te)

            preds = {
                "psfex_deg2": (pr_p2[:, 0], pr_p2[:, 1], pr_p2[:, 2]),
                "psfex_deg3": (pr_p3[:, 0], pr_p3[:, 1], pr_p3[:, 2]),
                "static_res_deg1": (s1_T, s1_e1, s1_e2),
                "static_res_deg2_ridge": (s2_T, s2_e1, s2_e2),
                "static_res_rbf": (sr_T, sr_e1, sr_e2),
            }
            for m, (pT, pe1, pe2) in preds.items():
                dT = (T_te - pT) / np.maximum(T_te, 1e-6)
                de1 = e1_te - pe1
                de2 = e2_te - pe2
                errs_dT[m].append(dT)
                errs_de[m].append(np.concatenate([de1, de2]))
                if np.any(m_edge):
                    errs_edge_de[m].append(np.concatenate([de1[m_edge], de2[m_edge]]))

        entry = {}
        for m in METHODS:
            dT_c = np.concatenate(errs_dT[m])
            de_c = np.concatenate(errs_de[m])
            ed_c = np.concatenate(errs_edge_de[m])
            entry[m] = {
                "sigma_dT_over_T_rms": float(np.sqrt(np.mean(dT_c**2))),
                "sigma_dT_over_T_mad": float(1.4826 * np.median(np.abs(dT_c))),
                "sigma_de_rms": float(np.sqrt(np.mean(de_c**2))),
                "sigma_de_mad": float(1.4826 * np.median(np.abs(de_c))),
                "edge_sigma_de_rms": float(np.sqrt(np.mean(ed_c**2))),
            }
        results["curves"][str(n_tr)] = entry
    return results


def main() -> None:
    t0 = time.time()
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 24)
    log(f"Starting River 1 Wave 5 Pillar 1 (Real UNIONS reserve-star benchmark, {n_workers} workers)")

    meta_npz = np.load(META_PATH)
    meta = {k: meta_npz[k] for k in meta_npz.files}
    stars_npz = np.load(STARS_PATH)

    n_exp = len(meta["names"])
    all_exp = stars_npz["exp"].astype(np.int64)
    all_ccd = stars_npz["ccd"].astype(np.int64)
    all_x = stars_npz["x"].astype(np.float64)
    all_y = stars_npz["y"].astype(np.float64)
    all_p1 = stars_npz["p1"].astype(np.float64)
    all_p2 = stars_npz["p2"].astype(np.float64)
    all_q1 = stars_npz["q1"].astype(np.float64)
    all_q2 = stars_npz["q2"].astype(np.float64)
    all_Tp = stars_npz["Tp"].astype(np.float64)
    all_dT = stars_npz["dT"].astype(np.float64)
    all_snr = stars_npz["snr"].astype(np.float64)
    all_ra = stars_npz["ra"].astype(np.float64)
    all_dec = stars_npz["dec"].astype(np.float64)

    # True star moments: e_star = p + q, T_star = Tp / (1 - dT)
    all_e1 = all_p1 + all_q1
    all_e2 = all_p2 + all_q2
    all_T = all_Tp / np.clip(1.0 - all_dT, 0.5, 1.5)

    # Clean star quality filter (physical moments only)
    good = (
        np.isfinite(all_T) & np.isfinite(all_e1) & np.isfinite(all_e2)
        & np.isfinite(all_x) & np.isfinite(all_y) & np.isfinite(all_ra) & np.isfinite(all_dec)
        & (all_Tp > 0.02) & (all_Tp < 1.5)
        & (np.abs(all_dT) < 0.35)
        & (np.abs(all_q1) < 0.25) & (np.abs(all_q2) < 0.25)
        & (all_ccd >= 0) & (all_ccd < 40)
    )
    all_exp = all_exp[good]
    all_ccd = all_ccd[good]
    all_x = all_x[good]
    all_y = all_y[good]
    all_T = all_T[good]
    all_e1 = all_e1[good]
    all_e2 = all_e2[good]
    all_snr = all_snr[good]
    all_ra = all_ra[good]
    all_dec = all_dec[good]
    all_q1 = all_q1[good]
    all_q2 = all_q2[good]
    all_dT = all_dT[good]
    all_p1 = all_p1[good]
    all_p2 = all_p2[good]
    log(f"Loaded {len(all_exp):,} clean real UNIONS MegaCam reserve stars across {n_exp:,} exposures")

    # Strict 5-fold night-grouped CV assignment
    nights = meta["night"].astype(np.int64)
    uniq_nights = np.unique(nights)
    night_to_fold = {int(n): int(i % 5) for i, n in enumerate(uniq_nights)}
    exp_fold = np.array([night_to_fold[int(n)] for n in nights], dtype=np.int64)
    star_fold = exp_fold[all_exp]
    log(f"Assigned {len(uniq_nights)} distinct nights to 5 strict night-grouped CV folds")

    # Fit 5 out-of-sample StaticOpticalTemplates (each trained ONLY on the other 4 folds' nights)
    fold_templates: list[StaticOpticalTemplate] = []
    for f in range(5):
        m_tr = star_fold != f
        tpl = fit_static_optical_template(
            all_exp[m_tr], all_ccd[m_tr], all_x[m_tr], all_y[m_tr],
            all_T[m_tr], all_e1[m_tr], all_e2[m_tr],
            n_ccds=40, nx=8, ny=16, shrink_n0=20.0, t_mode="additive",
        )
        fold_templates.append(tpl)
        log(f"  Fold {f} static template fit on {int(np.sum(m_tr)):,} stars (4/5 nights)")

    # Also fit & save full-survey static optical template for Pillar 2 mocks
    full_tpl = fit_static_optical_template(
        all_exp, all_ccd, all_x, all_y, all_T, all_e1, all_e2,
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, t_mode="additive",
    )
    OUT_TPL.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_TPL,
        grid=full_tpl.grid,
        counts=full_tpl.counts,
        n_ccds=full_tpl.n_ccds,
        nx=full_tpl.nx,
        ny=full_tpl.ny,
        ccd_nx=full_tpl.ccd_nx,
        ccd_ny=full_tpl.ccd_ny,
        shrink_n0=full_tpl.shrink_n0,
    )
    log(f"Saved 40-CCD static optical template to {OUT_TPL}")

    # Index stars by exposure for fast parallel per-CCD evaluation
    order = np.argsort(all_exp, kind="stable")
    exp_sorted = all_exp[order]
    exp_starts = np.searchsorted(exp_sorted, np.arange(n_exp), side="left")
    exp_ends = np.searchsorted(exp_sorted, np.arange(n_exp), side="right")

    _G.update({
        "fold_templates": fold_templates,
        "exp_starts": exp_starts,
        "exp_ends": exp_ends,
        "exp_order": order,
        "ccd": all_ccd,
        "x": all_x,
        "y": all_y,
        "T": all_T,
        "e1": all_e1,
        "e2": all_e2,
        "snr": all_snr,
        "ra": all_ra,
        "dec": all_dec,
        "q1": all_q1,
        "q2": all_q2,
        "dT": all_dT,
        "p1": all_p1,
        "p2": all_p2,
    })

    # Build work chunks per fold
    tasks: list[tuple[int, np.ndarray]] = []
    for f in range(5):
        exps_f = np.flatnonzero(exp_fold == f)
        chunks = np.array_split(exps_f, max(1, n_workers * 2))
        for ch in chunks:
            if len(ch) > 0:
                tasks.append((f, ch))

    log(f"Running 5-fold night-grouped CV across all {n_exp:,} exposures in {len(tasks)} parallel batches...")
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        parts = [r for r in ex.map(_eval_one_exposure_batch, tasks) if r]

    keys = list(parts[0].keys())
    res = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    n_heldout = len(res["exp"])
    log(f"Evaluated {n_heldout:,} strictly held-out reserve stars across all 5 methods in {time.time() - t0:.1f}s")

    # Exposure-level metadata mapped to held-out stars
    nstar_exp = meta["nstar"].astype(np.float64)
    tmed_exp = meta["T_med"].astype(np.float64)
    # Moffat beta~3.5: T = 2 sigma^2 ~ 0.43 * FWHM^2
    fwhm_exp = np.sqrt(np.clip(tmed_exp, 0.0, None) / 0.43)
    q_edges = np.quantile(nstar_exp[nstar_exp > 0], [0.0, 0.25, 0.50, 0.75, 1.0])

    s_nstar = nstar_exp[res["exp"]]
    s_fwhm = fwhm_exp[res["exp"]]
    s_ntr = res["n_train"]

    preds = {m: (res[f"{m}_T"], res[f"{m}_e1"], res[f"{m}_e2"]) for m in METHODS}
    prod_res = (res["prod_q1"], res["prod_q2"], res["prod_dT"])

    strata_masks = {
        "all_heldout": np.ones(n_heldout, dtype=bool),
        "star_density_Q1_sparsest": s_nstar <= q_edges[1],
        "star_density_Q2": (s_nstar > q_edges[1]) & (s_nstar <= q_edges[2]),
        "star_density_Q3": (s_nstar > q_edges[2]) & (s_nstar <= q_edges[3]),
        "star_density_Q4_densest": s_nstar > q_edges[3],
        "ccd_ultra_sparse_lt12": s_ntr < 12,
        "ccd_sparse_lt20": s_ntr < 20,
        "ccd_moderate_20_29": (s_ntr >= 20) & (s_ntr < 30),
        "ccd_dense_ge30": s_ntr >= 30,
        "seeing_sharp_lt0p55": s_fwhm < 0.55,
        "seeing_normal_0p55_0p80": (s_fwhm >= 0.55) & (s_fwhm <= 0.80),
        "seeing_poor_gt0p80": s_fwhm > 0.80,
        "sparse_lt20_and_sharp_lt0p55": (s_ntr < 20) & (s_fwhm < 0.55),
    }

    strata_summary = {}
    for sname, smask in strata_masks.items():
        strata_summary[sname] = _compute_stratum_metrics(
            smask, res["T_true"], res["e1_true"], res["e2_true"], res["edge_frac"], preds, prod_res
        )
        m_p3 = strata_summary[sname]["methods"]["psfex_deg3"]
        m_s1 = strata_summary[sname]["methods"]["static_res_deg1"]
        m_sr = strata_summary[sname]["methods"]["static_res_rbf"]
        log(
            f"  [{sname:28s}] N={strata_summary[sname]['n_stars']:>9,} | "
            f"de RMS: deg3={m_p3['sigma_de_rms']:.5f} -> s_deg1={m_s1['sigma_de_rms']:.5f} "
            f"({m_p3['sigma_de_rms']/m_s1['sigma_de_rms']:.2f}x), s_rbf={m_sr['sigma_de_rms']:.5f} | "
            f"dT/T: deg3={m_p3['sigma_dT_over_T_rms']:.5f} -> s_deg1={m_s1['sigma_dT_over_T_rms']:.5f} "
            f"({m_p3['sigma_dT_over_T_rms']/m_s1['sigma_dT_over_T_rms']:.2f}x)"
        )

    # Controlled N_train scaling curve on dense real CCDs
    ntrain_scaling = run_controlled_ntrain_scaling(
        fold_templates, exp_fold, exp_starts, exp_ends, order,
        all_ccd, all_x, all_y, all_T, all_e1, all_e2, all_snr,
    )

    # Real UNIONS reserve-star Rowe statistics (rho_1..rho_5) & pure B-mode <M_x^2(R)> in Q1 vs Q4
    log("Computing Rowe statistics rho_1..5 and pure B-mode <M_x^2(R)> on held-out reserve stars (Q1 vs Q4)...")
    r_ap = np.array([1.0, 1.5, 2.0, 2.5, 3.1, 4.0, 5.0, 7.0, 10.0, 15.0], dtype=np.float64)
    rowe_methods = ("psfex_deg2", "psfex_deg3", "static_res_deg1", "static_res_rbf")
    rowe_results: dict[str, dict[str, object]] = {}

    for q_label, q_mask in [
        ("Q1_sparsest", strata_masks["star_density_Q1_sparsest"]),
        ("Q4_densest", strata_masks["star_density_Q4_densest"]),
        ("sharp_seeing_lt0p55", strata_masks["seeing_sharp_lt0p55"]),
    ]:
        rowe_results[q_label] = {}
        ra_q = res["ra"][q_mask]
        dec_q = res["dec"][q_mask]
        Tt_q = res["T_true"][q_mask].astype(np.float64)
        e1t_q = res["e1_true"][q_mask].astype(np.float64)
        e2t_q = res["e2_true"][q_mask].astype(np.float64)
        for m in rowe_methods:
            pT_q = res[f"{m}_T"][q_mask].astype(np.float64)
            pe1_q = res[f"{m}_e1"][q_mask].astype(np.float64)
            pe2_q = res[f"{m}_e2"][q_mask].astype(np.float64)
            de1_q = e1t_q - pe1_q
            de2_q = e2t_q - pe2_q
            dT_q = (Tt_q - pT_q) / np.maximum(Tt_q, 1e-6)
            # Clip extreme catastrophic single-star poly blowups (>0.5) so TreeCorr variance isn't dominated by 0.01% NaN/blowup stars
            ok_r = (np.abs(de1_q) < 0.5) & (np.abs(de2_q) < 0.5) & (np.abs(dT_q) < 0.5)
            r_dict = compute_rowe_stats_and_bmodes(
                ra_q[ok_r], dec_q[ok_r],
                pe1_q[ok_r], pe2_q[ok_r],
                de1_q[ok_r], de2_q[ok_r],
                dT_q[ok_r],
                theta_min_arcmin=0.5, theta_max_arcmin=100.0, nbins=15,
                r_ap_arcmin=r_ap, bin_slop=0.5, num_threads=n_workers,
            )
            r_dict["n_stars_used"] = int(np.sum(ok_r))
            r_dict["frac_clipped_gt0p5"] = float(1.0 - np.mean(ok_r))
            rowe_results[q_label][m] = r_dict
            idx_4 = int(np.argmin(np.abs(r_ap - 4.0)))
            log(
                f"  Rowe/B-mode [{q_label:19s} | {m:15s}]: "
                f"rho1(<5')={np.mean(r_dict['rho1_xip'][:6]):.3e}, "
                f"rho3(<5')={np.mean(r_dict['rho3_xip'][:6]):.3e}, "
                f"de_Mx2(4')={r_dict['de_mx2'][idx_4]:.3e} +/- {r_dict['de_mx2_err'][idx_4]:.3e}"
            )

    summary = {
        "blinding_guardrail": "STRICTLY STAR/PSF DIAGNOSTICS AND PURE B-MODE PSF RESIDUALS ONLY. ZERO REAL GALAXY DATA OR COSMOLOGY.",
        "n_exposures_total": int(n_exp),
        "n_distinct_nights": int(len(uniq_nights)),
        "n_clean_stars_total": int(len(all_exp)),
        "n_heldout_reserve_stars": int(n_heldout),
        "cv_scheme": "5-fold night-grouped CV for 40-CCD StaticOpticalTemplate; 75%/25% per-CCD star train/held-out-reserve split",
        "star_density_quartile_edges_nstar_per_exp": [float(v) for v in q_edges],
        "strata_summary": strata_summary,
        "controlled_ntrain_scaling": ntrain_scaling,
        "rowe_and_bmode_q1_vs_q4": rowe_results,
        "runtime_sec": float(time.time() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
