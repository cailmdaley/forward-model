#!/usr/bin/env python3
"""River 1 Wave 17: Head-to-head MegaCam PSF interpolator showdown on Cail's
recalibrated UNIONS sky-floor `narcissus.images.psf.benchmark` 7-level CRN ladder
(`d9ad857`, PR #14 `985721e`) including the new tuned PSFEx baseline.

Compares 9 estimators on identical 8-seed CRN GalSim phase-screen benchmark cases:
  - psfex_deg3: raw per-CCD degree-3 polynomial (`fit_predict_poly_ccd(degree=3)`)
  - psfex_tuned: Cail's PR #14 tuned PSFEx baseline (`fit_predict_psfex_tuned`)
  - static_res_rbf_fp: static-template-residual + cross-CCD focal-plane Matérn-3/2 RBF
  - fp6_gp8: Cail's hierarchical static focal-plane + cross-CCD Matérn-5/6 GP
  - static_res_gp8: hybrid static template + exact per-exposure `gp8`
  - static_res_gp8_warm: hybrid static template + warm-started `gp8`
  - static_res_gp8_eb: hybrid static template + empirical-Bayes amortized `gp8`
  - static_res_gp8_warm_cal: sky-floor nugget + 3.5-sigma outlier-clipped `static_res_gp8_warm`
  - static_res_gp8_eb_cal: sky-floor nugget + 3.5-sigma outlier-clipped `static_res_gp8_eb`

Strictly synthetic GalSim PSF phase-screen simulations only (zero real galaxy shear).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import jax
import numpy as np
import treecorr

from narcissus.images.psf import (
    BENCHMARK_LEVELS,
    HELDOUT_LEVEL,
    evaluate_benchmark_case,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    fit_predict_psfex_tuned,
    fit_predict_static_res_gp8,
    fit_predict_static_res_gp8_eb,
    fit_predict_static_res_gp8_warm,
    fit_predict_static_res_rbf_fp,
    generate_benchmark_ladder_cases,
    moments_to_et,
    paired_difference,
)

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w17_psf_benchmark_ladder.json")

ALL_LEVELS: tuple[str, ...] = (*BENCHMARK_LEVELS, HELDOUT_LEVEL)
SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808)


def _compute_eb_residuals(
    test_truth: dict[str, Any],
    model_moments: np.ndarray,
    *,
    alpha_psf: float = 0.03,
) -> dict[str, float]:
    """Compute shear-level E-mode and B-mode residual variance from PSF ellipticity errors."""
    true_et = moments_to_et(test_truth["total"])
    mod_et = moments_to_et(model_moments)
    de1 = true_et[:, 1] - mod_et[:, 1]
    de2 = true_et[:, 2] - mod_et[:, 2]
    exp_idx = np.asarray(test_truth["exp_idx"], dtype=np.int64)
    u = np.asarray(test_truth["u_arcmin"], dtype=np.float64)
    v = np.asarray(test_truth["v_arcmin"], dtype=np.float64)

    gg = treecorr.GGCorrelation(
        min_sep=0.5,
        max_sep=18.0,
        nbins=10,
        sep_units="arcmin",
        bin_slop=0.1,
    )
    for e in np.unique(exp_idx):
        m = exp_idx == e
        if int(m.sum()) < 5:
            continue
        cat = treecorr.Catalog(
            x=u[m],
            y=v[m],
            g1=de1[m],
            g2=de2[m],
            x_units="arcmin",
            y_units="arcmin",
        )
        gg.process_auto(cat)
    varg = float(np.var(de1) + np.var(de2))
    gg.finalize(varg, varg)

    r_ap = np.geomspace(1.5, 10.0, 6)
    mapsq, mapsq_im, mxsq, mxsq_im, varmapsq = gg.calculateMapSq(R=r_ap)
    del mapsq_im, mxsq_im, varmapsq
    xi_p_1_10 = gg.xip[(gg.meanr >= 1.0) & (gg.meanr <= 10.0)]
    return {
        "psf_xip_1_10": float(np.nanmean(xi_p_1_10)) if xi_p_1_10.size else float("nan"),
        "psf_mapsq_E_mean": float(np.nanmean(mapsq)),
        "psf_mapsq_B_mean": float(np.nanmean(mxsq)),
        "shear_leak_E_mean": float((alpha_psf**2) * np.nanmean(mapsq)),
        "shear_leak_B_mean": float((alpha_psf**2) * np.nanmean(mxsq)),
        "de_rms": float(np.sqrt(0.5 * np.mean(de1**2 + de2**2))),
    }


def _extract_metrics(
    res: dict[str, Any],
    test_truth: dict[str, Any],
    model_moments: np.ndarray,
) -> dict[str, Any]:
    hl = res["headline"]
    rho = res["closure"].get("rho") or {}
    rho_summary: dict[str, float] = {}
    theta = np.asarray(rho.get("theta_arcmin", []), dtype=np.float64)
    for k in ("rho1", "rho2", "rho3", "rho4", "rho5"):
        if k in rho and rho[k] is not None:
            xip = np.asarray(rho[k], dtype=np.float64)
            in_band = (theta >= 1.0) & (theta <= 10.0) & np.isfinite(xip)
            rho_summary[f"{k}_mean_1_10"] = float(np.mean(xip[in_band])) if np.any(in_band) else float("nan")
        else:
            rho_summary[f"{k}_mean_1_10"] = float("nan")

    frames = res["closure"]["frames"]
    eb = _compute_eb_residuals(test_truth, model_moments)
    return {
        "rms_e": float(hl["rms_e"]),
        "rms_dT_over_T": float(hl["rms_dT_over_T"]),
        "additive_shear_rms": float(hl["additive_shear_rms"]),
        "multiplicative_bias": float(hl["multiplicative_bias"]),
        "delta_xi_plus_1_10_arcmin": float(hl["delta_xi_plus_1_10_arcmin"]),
        "edge_jump_rms_e": float(hl["edge_jump_rms_e"]),
        "ratio_to_wiener_rms_e": float(hl["ratio_to_wiener_rms_e"]),
        "wiener_rms_e": float(hl.get("wiener_rms_e", float("nan"))),
        "wiener_pooled_rms_e": float(hl.get("wiener_pooled_rms_e", float("nan"))),
        "shrinkage_slope_e": float(hl["shrinkage_slope_e"]),
        "optics_rms_e": float(frames["optics"]["rms_e_unbiased"]),
        "jitter_rms_e": float(frames["jitter"]["rms_e"]),
        "fit_elapsed_s": float(res["fit_elapsed_s"]),
        "rho": rho_summary,
        "eb": eb,
    }


def _aggregate_seed_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = [
        "rms_e",
        "rms_dT_over_T",
        "additive_shear_rms",
        "multiplicative_bias",
        "delta_xi_plus_1_10_arcmin",
        "edge_jump_rms_e",
        "ratio_to_wiener_rms_e",
        "wiener_rms_e",
        "wiener_pooled_rms_e",
        "shrinkage_slope_e",
        "optics_rms_e",
        "jitter_rms_e",
        "fit_elapsed_s",
    ]
    out: dict[str, Any] = {}
    for k in scalar_keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        n = len(fin)
        out[k] = float(np.mean(fin)) if n else float("nan")
        out[f"{k}_se"] = float(np.std(fin, ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
        out[f"{k}_std"] = float(np.std(fin, ddof=1)) if n >= 2 else float("nan")

    out["rho"] = {}
    for rk in runs[0]["rho"]:
        vals = np.array([r["rho"][rk] for r in runs], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        out["rho"][rk] = float(np.mean(fin)) if len(fin) else float("nan")
        out["rho"][f"{rk}_se"] = float(np.std(fin, ddof=1) / np.sqrt(len(fin))) if len(fin) >= 2 else float("nan")

    out["eb"] = {}
    for ek in runs[0]["eb"]:
        vals = np.array([r["eb"][ek] for r in runs], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        out["eb"][ek] = float(np.mean(fin)) if len(fin) else float("nan")
    return out


def _estimators() -> dict[str, Any]:
    return {
        "psfex_deg3": lambda tr, te: fit_predict_poly_ccd(tr, te, degree=3),
        "psfex_tuned": lambda tr, te: fit_predict_psfex_tuned(tr, te),
        "static_res_rbf_fp": lambda tr, te: fit_predict_static_res_rbf_fp(tr, te),
        "fp6_gp8": lambda tr, te: fit_predict_fp6_gp8(tr, te, maxiter=30, n_hyper=250, seed=0),
        "static_res_gp8": lambda tr, te: fit_predict_static_res_gp8(tr, te, maxiter=30, n_hyper=250, seed=0),
        "static_res_gp8_warm": lambda tr, te: fit_predict_static_res_gp8_warm(
            tr, te, maxiter=30, maxiter_warm=8, n_hyper=250, seed=0
        ),
        "static_res_gp8_eb": lambda tr, te: fit_predict_static_res_gp8_eb(
            tr, te, maxiter=30, n_hyper=250, n_calib_exps=2, seed=0
        ),
        "static_res_gp8_warm_cal": lambda tr, te: fit_predict_static_res_gp8_warm(
            tr, te, maxiter=30, maxiter_warm=8, n_hyper=250, sky_floor_nugget=True, clip_sigma=3.5, seed=0
        ),
        "static_res_gp8_eb_cal": lambda tr, te: fit_predict_static_res_gp8_eb(
            tr, te, maxiter=30, n_hyper=250, n_calib_exps=2, sky_floor_nugget=True, clip_sigma=3.5, seed=0
        ),
    }


def _run_one_seed(args: tuple[int, int]) -> dict[str, Any]:
    s_idx, seed = args
    t_seed = time.time()
    estimators = _estimators()
    cases = generate_benchmark_ladder_cases(
        jax.random.key(seed),
        levels=ALL_LEVELS,
        n_exp=5,
        nx_ccd=3,
        ny_ccd=2,
        test_per_ccd=20,
        exptime_s=200.0,
        n_photons=30_000,
        stamp_size=31,
    )
    seed_metrics: dict[str, dict[str, dict[str, Any]]] = {lv: {} for lv in ALL_LEVELS}
    seed_raw_evals: dict[str, dict[str, dict[str, Any]]] = {lv: {} for lv in ALL_LEVELS}
    seed_conditions: dict[str, dict[str, Any]] = {}
    sample_res: dict[str, dict[str, Any]] = {}

    for level in ALL_LEVELS:
        case = cases[level]
        seed_conditions[level] = {
            "seed": seed,
            "train_per_ccd": case["conditions"]["train_per_ccd"],
            "train_star_density_per_arcmin2": case["conditions"]["train_star_density_per_arcmin2"],
            "n_binaries_train": case["conditions"]["n_binaries_train"],
        }
        for name, fn in estimators.items():
            t_fit = time.perf_counter()
            pred = np.asarray(fn(case["train_stars"], case["test_positions"]), dtype=np.float64)
            fit_s = float(time.perf_counter() - t_fit)
            res = evaluate_benchmark_case(lambda _tr, _te, _p=pred: _p, case)
            res["fit_elapsed_s"] = fit_s
            seed_raw_evals[level][name] = {"headline": res["headline"]}
            seed_metrics[level][name] = _extract_metrics(res, case["test_truth"], pred)

            if s_idx == 0 and level in ("sparse_binaries", "heldout"):
                true_et = moments_to_et(case["test_truth"]["total"])
                mod_et = moments_to_et(pred)
                dT_over_T = (true_et[:, 0] - mod_et[:, 0]) / np.maximum(true_et[:, 0], 1e-6)
                de1 = true_et[:, 1] - mod_et[:, 1]
                de2 = true_et[:, 2] - mod_et[:, 2]
                sample_res.setdefault(level, {})[name] = {
                    "mean_dT_over_T": float(np.mean(dT_over_T)),
                    "rms_dT_over_T": float(np.sqrt(np.mean(dT_over_T**2))),
                    "mean_de1": float(np.mean(de1)),
                    "mean_de2": float(np.mean(de2)),
                    "std_de1": float(np.std(de1)),
                    "std_de2": float(np.std(de2)),
                    "rms_de": float(np.sqrt(0.5 * np.mean(de1**2 + de2**2))),
                    "edge_jump_rms_e": float(res["headline"]["edge_jump_rms_e"]),
                    "rho1_1_10": float(seed_metrics[level][name]["rho"]["rho1_mean_1_10"]),
                    "u_arcmin": case["test_truth"]["u_arcmin"].tolist(),
                    "v_arcmin": case["test_truth"]["v_arcmin"].tolist(),
                    "exp_idx": case["test_truth"]["exp_idx"].tolist(),
                    "dT_over_T": dT_over_T.tolist(),
                    "de1": de1.tolist(),
                    "de2": de2.tolist(),
                }
    print(f"  Completed seed {seed} ({s_idx + 1}/{len(SEEDS)}) in {time.time() - t_seed:.1f}s", flush=True)
    return {
        "seed": seed,
        "s_idx": s_idx,
        "metrics": seed_metrics,
        "raw_evals": seed_raw_evals,
        "conditions": seed_conditions,
        "sample_res": sample_res,
    }


def main() -> None:
    t0 = time.time()
    estimators = _estimators()
    n_workers = min(len(SEEDS), int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    results: dict[str, Any] = {
        "meta": {
            "levels": list(ALL_LEVELS),
            "seeds": list(SEEDS),
            "n_keys": len(SEEDS),
            "n_exp": 5,
            "nx_ccd": 3,
            "ny_ccd": 2,
            "test_per_ccd": 20,
            "estimators": list(estimators.keys()),
            "n_workers": n_workers,
        },
        "ladder": {},
        "sample_residuals_for_observe": {},
    }

    per_level_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {
        lv: {name: [] for name in estimators} for lv in ALL_LEVELS
    }
    per_level_raw_evals: dict[str, dict[str, list[dict[str, Any]]]] = {
        lv: {name: [] for name in estimators} for lv in ALL_LEVELS
    }
    per_level_conditions: dict[str, list[dict[str, Any]]] = {lv: [] for lv in ALL_LEVELS}

    print(
        f"=== Running 7-level CRN benchmark ladder ({len(SEEDS)} seeds x 7 levels x {len(estimators)} estimators, {n_workers} workers) ===",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        seed_outputs = list(pool.map(_run_one_seed, list(enumerate(SEEDS))))

    for so in sorted(seed_outputs, key=lambda x: x["s_idx"]):
        for level in ALL_LEVELS:
            per_level_conditions[level].append(so["conditions"][level])
            for name in estimators:
                per_level_metrics[level][name].append(so["metrics"][level][name])
                per_level_raw_evals[level][name].append(so["raw_evals"][level][name])
        if so["sample_res"]:
            results["sample_residuals_for_observe"] = so["sample_res"]

    for level in ALL_LEVELS:
        agg = {name: _aggregate_seed_metrics(runs) for name, runs in per_level_metrics[level].items()}
        paired_vs_fp6: dict[str, Any] = {}
        base_evals = per_level_raw_evals[level]["fp6_gp8"]
        for name in estimators:
            if name == "fp6_gp8":
                continue
            pd = paired_difference(per_level_raw_evals[level][name], base_evals)
            paired_vs_fp6[name] = {
                k: {"mean": float(v["mean"]), "se": float(v["se"]), "z_score": float(v["z_score"])}
                for k, v in pd.items()
                if k in ("rms_e", "rms_dT_over_T", "additive_shear_rms", "delta_xi_plus_1_10_arcmin", "edge_jump_rms_e")
            }
        paired_vs_tuned: dict[str, Any] = {}
        tuned_evals = per_level_raw_evals[level]["psfex_tuned"]
        for name in estimators:
            if name == "psfex_tuned":
                continue
            pd = paired_difference(per_level_raw_evals[level][name], tuned_evals)
            paired_vs_tuned[name] = {
                k: {"mean": float(v["mean"]), "se": float(v["se"]), "z_score": float(v["z_score"])}
                for k, v in pd.items()
                if k in ("rms_e", "rms_dT_over_T", "additive_shear_rms", "delta_xi_plus_1_10_arcmin", "edge_jump_rms_e")
            }
        results["ladder"][level] = {
            "conditions": per_level_conditions[level],
            "estimators": agg,
            "paired_diff_vs_fp6_gp8": paired_vs_fp6,
            "paired_diff_vs_psfex_tuned": paired_vs_tuned,
        }
        print(
            f"[{level:15s}] rms_e: "
            + " | ".join(f"{n}={agg[n]['rms_e']:.5f}±{agg[n]['rms_e_se']:.5f}" for n in estimators),
            flush=True,
        )

    results["meta"]["elapsed_s"] = float(time.time() - t0)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_JSON} in {results['meta']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
