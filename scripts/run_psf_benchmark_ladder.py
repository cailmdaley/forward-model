"""Run the two reference PSF models through every level of `psf.benchmark`.

Scores `fit_predict_poly_ccd` (per-CCD degree-2 polynomial, PSFEx-like baseline) and
`fit_predict_fp6_gp8` (`fp6` focal-plane static map + `gp8` cross-CCD GP) across all six
progressive difficulty levels (`BENCHMARK_LEVELS`) plus the disjoint-seed `heldout`
pathology level (chromatic wedge, brighter-fatter, sub-unity seeing scaling, and
seeing-independent fresh spatial variation), at real UNIONS 200 s exposure time.

Writes `results/psf_benchmark_ladder.json`.

Run from the repository root:

    OMP_NUM_THREADS=2 python scripts/run_psf_benchmark_ladder.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time

import jax
import numpy as np

from narcissus.images.psf import (
    BENCHMARK_LEVELS,
    HELDOUT_LEVEL,
    evaluate_benchmark_case,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    generate_benchmark_case,
)


def _run_one_level(args: tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    idx, level = args
    t0 = time.time()
    key = jax.random.key(20260 + idx)
    case = generate_benchmark_case(
        key,
        level=level,
        n_exp=5,
        nx_ccd=3,
        ny_ccd=2,
        test_per_ccd=18,
        exptime_s=200.0,
        n_photons=80_000,
        stamp_size=37,
        screen_scale_m=0.5,
        max_screen_size_m=512.0,
        kcrit=0.2,
    )
    res_poly = evaluate_benchmark_case(
        lambda tr, te: fit_predict_poly_ccd(tr, te, degree=2),
        case,
    )
    res_fp6 = evaluate_benchmark_case(
        lambda tr, te: fit_predict_fp6_gp8(
            tr, te, nx_sub=2, ny_sub=4, static_shrinkage=2.0, min_length_arcmin=1.5, maxiter=35, n_hyper=180, seed=idx
        ),
        case,
    )
    return {
        "level": level,
        "heldout_seed": case["heldout_seed"],
        "elapsed_s": float(time.time() - t0),
        "conditions": case["conditions"],
        "additivity_rms": case["additivity_rms"],
        "poly_ccd": {
            "headline": res_poly["headline"],
            "frames": res_poly["closure"]["frames"],
            "wiener_bound": res_poly["closure"]["wiener_bound"],
            "shrinkage_bias": res_poly["closure"]["shrinkage_bias"],
            "shear_bias": res_poly["closure"]["shear_bias"],
        },
        "fp6_gp8": {
            "headline": res_fp6["headline"],
            "frames": res_fp6["closure"]["frames"],
            "wiener_bound": res_fp6["closure"]["wiener_bound"],
            "shrinkage_bias": res_fp6["closure"]["shrinkage_bias"],
            "shear_bias": res_fp6["closure"]["shear_bias"],
        },
    }


def main() -> None:
    t0 = time.time()
    all_levels = (*BENCHMARK_LEVELS, HELDOUT_LEVEL)
    jobs = [(i, lv) for i, lv in enumerate(all_levels)]
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(_run_one_level, jobs))

    out = {
        "exptime_s": 200.0,
        "n_exp": 5,
        "n_ccd": 6,
        "elapsed_s": float(time.time() - t0),
        "levels": rows,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/psf_benchmark_ladder.json").write_text(json.dumps(out, indent=2) + "\n")

    print("\n=== PSF Benchmark Ladder (200 s exposures, UNIONS-randomised conditions) ===")
    header = (
        f"{'Level':16s} | {'Model':9s} | {'add_gam':8s} | {'m_bias':9s} | {'rms_e':7s} "
        f"| {'wiener':7s} | {'ratio':5s} | {'shrink':7s} | {'edge_e':7s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        for mname, label in (("poly_ccd", "poly_ccd"), ("fp6_gp8", "fp6+gp8")):
            h = r[mname]["headline"]
            print(
                f"{r['level']:16s} | {label:9s} | {h['additive_shear_rms']:8.5f} "
                f"| {h['multiplicative_bias']:+9.5f} | {h['rms_e']:7.5f} "
                f"| {h['wiener_rms_e']:7.5f} | {h['ratio_to_wiener_rms_e']:5.2f} "
                f"| {h['shrinkage_slope_e']:+7.4f} | {h['edge_jump_rms_e']:7.5f}"
            )
    print(f"\nDone in {time.time() - t0:.1f}s -> results/psf_benchmark_ladder.json")


if __name__ == "__main__":
    main()
