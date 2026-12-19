#!/usr/bin/env python3
"""River 1 Wave 13 Pillar 1: Head-to-head MegaCam PSF interpolator showdown on
Cail's `narcissus.images.psf.benchmark` 7-level ladder + 20s-200s exposure-time scaling.

Compares on identical paired GalSim phase-screen benchmark cases:
  - psfex_deg3: per-CCD degree-3 polynomial (`fit_predict_poly_ccd(degree=3)`)
  - psfex_deg2: per-CCD degree-2 polynomial (`fit_predict_poly_ccd(degree=2)`)
  - fp6_gp8: Cail's hierarchical static focal-plane + cross-CCD Matérn-5/6 GP (`fit_predict_fp6_gp8`)
  - static_res_deg1: static-template-residual + ridge deg-1 polynomial (`fit_predict_static_res_deg1`)
  - static_res_rbf: static-template-residual + per-CCD Matérn-3/2 RBF (`fit_predict_static_res_rbf`)
  - static_res_rbf_fp: static-template-residual + cross-CCD focal-plane Matérn-3/2 RBF (`fit_predict_static_res_rbf_fp`)

Scores both star-level residuals (Rowe rho1..rho5, CCD-edge jump/overshoot, RMS de, RMS dT/T,
Wiener-bound ratio, shrinkage slope) and shear-level E/B-mode residuals (`treecorr` aperture-mass
Map^2 / Mx^2 on residual ellipticity fields + shear bias propagation).

Strictly synthetic GalSim PSF phase-screen simulations only (zero real galaxy shear).
"""

from __future__ import annotations

import json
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
    fit_predict_static_res_deg1,
    fit_predict_static_res_rbf,
    fit_predict_static_res_rbf_fp,
    generate_benchmark_case,
    moments_to_et,
)

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w13_psf_benchmark_ladder.json")

ALL_LEVELS: tuple[str, ...] = (*BENCHMARK_LEVELS, HELDOUT_LEVEL)
SEEDS: tuple[int, ...] = (101, 202)
EXPTIME_SWEEP_S: tuple[float, ...] = (20.0, 60.0, 200.0)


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

    # Pure E/B separation via aperture mass variance Map^2 (E) and Mx^2 (B)
    r_ap = np.geomspace(1.5, 10.0, 6)
    mapsq, mapsq_im, mxsq, mxsq_im, varmapsq = gg.calculateMapSq(R=r_ap)
    del mapsq_im, mxsq_im, varmapsq
    # Scale to cosmic-shear residual via PSF leakage alpha_psf (and direct delta_e additive)
    xi_p_1_10 = gg.xip[(gg.meanr >= 1.0) & (gg.meanr <= 10.0)]
    xi_m_1_10 = gg.xim[(gg.meanr >= 1.0) & (gg.meanr <= 10.0)]
    return {
        "psf_xip_1_10": float(np.nanmean(xi_p_1_10)) if xi_p_1_10.size else float("nan"),
        "psf_xim_1_10": float(np.nanmean(xi_m_1_10)) if xi_m_1_10.size else float("nan"),
        "psf_mapsq_E_mean": float(np.nanmean(mapsq)),
        "psf_mapsq_B_mean": float(np.nanmean(mxsq)),
        "psf_mapsq_B_abs_max": float(np.nanmax(np.abs(mxsq))),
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
            rho_summary[f"{k}_abs_max"] = float(np.nanmax(np.abs(xip))) if np.any(np.isfinite(xip)) else float("nan")
        else:
            rho_summary[f"{k}_mean_1_10"] = float("nan")
            rho_summary[f"{k}_abs_max"] = float("nan")

    eb = _compute_eb_residuals(test_truth, model_moments)
    frames = res["closure"]["frames"]
    return {
        "rms_e": float(hl["rms_e"]),
        "rms_dT_over_T": float(hl["rms_dT_over_T"]),
        "wiener_rms_e": float(hl["wiener_rms_e"]),
        "ratio_to_wiener_rms_e": float(hl["ratio_to_wiener_rms_e"]),
        "shrinkage_slope_e": float(hl["shrinkage_slope_e"]),
        "rounding_at_3x_rms": float(hl["rounding_at_3x_rms"]),
        "edge_jump_rms_e": float(hl["edge_jump_rms_e"]),
        "additive_shear_rms": float(hl["additive_shear_rms"]),
        "multiplicative_bias": float(hl["multiplicative_bias"]),
        "multiplicative_rms": float(hl["multiplicative_rms"]),
        "delta_xi_plus_1_10_arcmin": float(hl["delta_xi_plus_1_10_arcmin"]),
        "optics_rms_e": float(frames["optics"]["rms_e_unbiased"]),
        "jitter_rms_e": float(frames["jitter"]["rms_e"]),
        "white_rms_e": float(frames["white"]["rms_e"]),
        "rho": rho_summary,
        "eb": eb,
    }


def _aggregate_seed_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_keys = [
        "rms_e",
        "rms_dT_over_T",
        "wiener_rms_e",
        "ratio_to_wiener_rms_e",
        "shrinkage_slope_e",
        "rounding_at_3x_rms",
        "edge_jump_rms_e",
        "additive_shear_rms",
        "multiplicative_bias",
        "multiplicative_rms",
        "delta_xi_plus_1_10_arcmin",
        "optics_rms_e",
        "jitter_rms_e",
        "white_rms_e",
    ]
    out: dict[str, Any] = {}
    for k in scalar_keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = float(np.nanmean(vals))
        out[f"{k}_std"] = float(np.nanstd(vals))

    out["rho"] = {}
    for rk in runs[0]["rho"]:
        vals = np.array([r["rho"][rk] for r in runs], dtype=np.float64)
        out["rho"][rk] = float(np.nanmean(vals))

    out["eb"] = {}
    for ek in runs[0]["eb"]:
        vals = np.array([r["eb"][ek] for r in runs], dtype=np.float64)
        out["eb"][ek] = float(np.nanmean(vals))
    return out


def _estimators() -> dict[str, Any]:
    return {
        "psfex_deg3": lambda tr, te: fit_predict_poly_ccd(tr, te, degree=3),
        "psfex_deg2": lambda tr, te: fit_predict_poly_ccd(tr, te, degree=2),
        "fp6_gp8": lambda tr, te: fit_predict_fp6_gp8(tr, te, maxiter=40, seed=0),
        "static_res_deg1": lambda tr, te: fit_predict_static_res_deg1(tr, te),
        "static_res_rbf": lambda tr, te: fit_predict_static_res_rbf(tr, te),
        "static_res_rbf_fp": lambda tr, te: fit_predict_static_res_rbf_fp(tr, te),
    }


def main() -> None:
    t0 = time.time()
    estimators = _estimators()
    results: dict[str, Any] = {
        "meta": {
            "levels": list(ALL_LEVELS),
            "seeds": list(SEEDS),
            "exptime_sweep_s": list(EXPTIME_SWEEP_S),
            "n_exp": 5,
            "nx_ccd": 3,
            "ny_ccd": 2,
            "test_per_ccd": 20,
            "estimators": list(estimators.keys()),
        },
        "ladder": {},
        "exptime_sweep": {},
        "sample_residuals_for_observe": {},
    }

    print("=== Running 7-level narcissus.images.psf.benchmark ladder ===", flush=True)
    for level in ALL_LEVELS:
        t_lvl = time.time()
        per_est_runs: dict[str, list[dict[str, Any]]] = {name: [] for name in estimators}
        level_conditions = []
        for s_idx, seed in enumerate(SEEDS):
            case = generate_benchmark_case(
                jax.random.key(seed),
                level=level,
                n_exp=5,
                nx_ccd=3,
                ny_ccd=2,
                test_per_ccd=20,
                exptime_s=200.0,
                n_photons=30_000,
                stamp_size=31,
            )
            level_conditions.append(
                {
                    "seed": seed,
                    "train_per_ccd": case["conditions"]["train_per_ccd"],
                    "train_star_density_per_arcmin2": case["conditions"]["train_star_density_per_arcmin2"],
                    "n_binaries_train": case["conditions"]["n_binaries_train"],
                }
            )
            for name, fn in estimators.items():
                pred = np.asarray(fn(case["train_stars"], case["test_positions"]), dtype=np.float64)
                res = evaluate_benchmark_case(lambda _tr, _te, _p=pred: _p, case)
                per_est_runs[name].append(_extract_metrics(res, case["test_truth"], pred))

                # Save surviving residual field from seed 0 on sparse_binaries & heldout for observe closure
                if s_idx == 0 and level in ("sparse_binaries", "heldout"):
                    true_et = moments_to_et(case["test_truth"]["total"])
                    mod_et = moments_to_et(pred)
                    dT_over_T = (true_et[:, 0] - mod_et[:, 0]) / np.maximum(true_et[:, 0], 1e-6)
                    de1 = true_et[:, 1] - mod_et[:, 1]
                    de2 = true_et[:, 2] - mod_et[:, 2]
                    results["sample_residuals_for_observe"].setdefault(level, {})[name] = {
                        "mean_dT_over_T": float(np.mean(dT_over_T)),
                        "rms_dT_over_T": float(np.sqrt(np.mean(dT_over_T**2))),
                        "mean_de1": float(np.mean(de1)),
                        "mean_de2": float(np.mean(de2)),
                        "std_de1": float(np.std(de1)),
                        "std_de2": float(np.std(de2)),
                        "rms_de": float(np.sqrt(0.5 * np.mean(de1**2 + de2**2))),
                        "edge_jump_rms_e": float(res["headline"]["edge_jump_rms_e"]),
                        "rho1_1_10": float(per_est_runs[name][-1]["rho"]["rho1_mean_1_10"]),
                        "rho2_1_10": float(per_est_runs[name][-1]["rho"]["rho2_mean_1_10"]),
                        "rho3_1_10": float(per_est_runs[name][-1]["rho"]["rho3_mean_1_10"]),
                        "u_arcmin": case["test_truth"]["u_arcmin"].tolist(),
                        "v_arcmin": case["test_truth"]["v_arcmin"].tolist(),
                        "exp_idx": case["test_truth"]["exp_idx"].tolist(),
                        "dT_over_T": dT_over_T.tolist(),
                        "de1": de1.tolist(),
                        "de2": de2.tolist(),
                    }

        agg = {name: _aggregate_seed_metrics(runs) for name, runs in per_est_runs.items()}
        results["ladder"][level] = {
            "conditions": level_conditions,
            "estimators": agg,
        }
        print(
            f"[{level:15s}] ({time.time() - t_lvl:5.1f}s) rms_e: "
            + " | ".join(f"{n}={agg[n]['rms_e']:.5f}" for n in estimators),
            flush=True,
        )
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2))

    print("=== Running 20s-200s exposure-time scaling sweep on sparse_binaries ===", flush=True)
    for exptime_s in EXPTIME_SWEEP_S:
        per_est_runs = {name: [] for name in estimators}
        for seed in SEEDS[:2]:
            case = generate_benchmark_case(
                jax.random.key(seed + 1000),
                level="sparse_binaries",
                n_exp=5,
                nx_ccd=3,
                ny_ccd=2,
                test_per_ccd=20,
                exptime_s=float(exptime_s),
                n_photons=30_000,
                stamp_size=31,
            )
            for name, fn in estimators.items():
                pred = np.asarray(fn(case["train_stars"], case["test_positions"]), dtype=np.float64)
                res = evaluate_benchmark_case(lambda _tr, _te, _p=pred: _p, case)
                per_est_runs[name].append(_extract_metrics(res, case["test_truth"], pred))
        agg = {name: _aggregate_seed_metrics(runs) for name, runs in per_est_runs.items()}
        results["exptime_sweep"][f"{int(exptime_s)}s"] = agg
        print(
            f"[exptime={int(exptime_s):3d}s] rms_e: "
            + " | ".join(f"{n}={agg[n]['rms_e']:.5f}" for n in estimators),
            flush=True,
        )

    results["meta"]["elapsed_s"] = float(time.time() - t0)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_JSON} in {results['meta']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
