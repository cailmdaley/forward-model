"""Run the two reference PSF models through every level of `psf.benchmark` with CRN and error bars.

Scores `fit_predict_poly_ccd` (per-CCD degree-2 polynomial, PSFEx-like baseline) and
`fit_predict_fp6_gp8` (`fp6` focal-plane static map + `gp8` cross-CCD GP) across all six
progressive difficulty levels (`BENCHMARK_LEVELS`, sharing common random numbers across levels
on each key) plus the disjoint-seed `heldout` pathology level, over `N` independent keys at
real UNIONS 200 s exposure time.

Reports per-level means, standard errors, paired differences (`fp6+gp8 - poly_ccd`) with
standard errors, both single-exposure and cross-exposure pooled Wiener bounds, required `N`
for `< 10%` headline SE of the reference gap, and CPU core-minutes per level.

Writes `results/psf_benchmark_ladder.json`.

Run from the repository root:

    OMP_NUM_THREADS=2 python scripts/run_psf_benchmark_ladder.py --n-keys 10 --workers 2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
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
    generate_benchmark_ladder_cases,
    paired_difference,
    summarize_evaluations,
)

ALL_LEVELS: tuple[str, ...] = (*BENCHMARK_LEVELS, HELDOUT_LEVEL)


def _run_one_key(args: tuple[int, int, int]) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    key_idx, base_seed, n_photons = args
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    base_key = jax.random.key(int(base_seed))
    key = jax.random.fold_in(base_key, int(key_idx))

    # Generate all 7 levels on this key (6 CRN dev levels sharing screens + disjoint heldout).
    cases = generate_benchmark_ladder_cases(
        key,
        levels=ALL_LEVELS,
        n_exp=5,
        nx_ccd=3,
        ny_ccd=2,
        test_per_ccd=18,
        exptime_s=200.0,
        n_photons=int(n_photons),
        stamp_size=37,
        screen_scale_m=0.5,
        max_screen_size_m=512.0,
        kcrit=0.2,
    )

    per_level: dict[str, dict] = {}
    for lv in ALL_LEVELS:
        case = cases[lv]
        c0 = time.process_time()
        res_poly = evaluate_benchmark_case(
            lambda tr, te: fit_predict_poly_ccd(tr, te, degree=2),
            case,
        )
        poly_cpu_s = float(time.process_time() - c0)

        c1 = time.process_time()
        res_fp6 = evaluate_benchmark_case(
            lambda tr, te, s=key_idx: fit_predict_fp6_gp8(
                tr,
                te,
                nx_sub=2,
                ny_sub=4,
                static_shrinkage=2.0,
                min_length_arcmin=1.5,
                maxiter=35,
                n_hyper=180,
                seed=int(s),
            ),
            case,
        )
        fp6_cpu_s = float(time.process_time() - c1)

        per_level[lv] = {
            "level": lv,
            "heldout_seed": case["heldout_seed"],
            "sim_wall_s": float(case.get("sim_elapsed_s", 0.0)),
            "poly_cpu_s": poly_cpu_s,
            "fp6_cpu_s": fp6_cpu_s,
            "conditions": case["conditions"],
            "additivity_rms": case["additivity_rms"],
            "poly_ccd": {
                "level": lv,
                "heldout_seed": case["heldout_seed"],
                "headline": res_poly["headline"],
                "frames": res_poly["closure"]["frames"],
                "wiener_bound": res_poly["closure"]["wiener_bound"],
                "shrinkage_bias": res_poly["closure"]["shrinkage_bias"],
                "shear_bias": res_poly["closure"]["shear_bias"],
            },
            "fp6_gp8": {
                "level": lv,
                "heldout_seed": case["heldout_seed"],
                "headline": res_fp6["headline"],
                "frames": res_fp6["closure"]["frames"],
                "wiener_bound": res_fp6["closure"]["wiener_bound"],
                "shrinkage_bias": res_fp6["closure"]["shrinkage_bias"],
                "shear_bias": res_fp6["closure"]["shear_bias"],
            },
        }

    return {
        "key_idx": int(key_idx),
        "wall_s": float(time.perf_counter() - t_wall0),
        "cpu_s": float(time.process_time() - t_cpu0),
        "levels": per_level,
    }


def _strip_per_key(summary_dict: dict) -> dict:
    return {k: v for k, v in summary_dict.items() if k != "per_key"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-keys", type=int, default=10, help="Number of independent keys per level.")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes.")
    ap.add_argument("--seed", type=int, default=20260, help="Base JAX key integer.")
    ap.add_argument("--n-photons", type=int, default=40_000, help="Photons per atmospheric stamp.")
    ap.add_argument("--out", type=str, default="results/psf_benchmark_ladder.json", help="Output JSON path.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = [(i, args.seed, args.n_photons) for i in range(args.n_keys)]
    if args.workers <= 1:
        key_runs = []
        for j in jobs:
            r = _run_one_key(j)
            key_runs.append(r)
            print(
                f"key {r['key_idx']+1}/{args.n_keys} done in {r['wall_s']:.1f}s wall / {r['cpu_s']:.1f}s cpu",
                flush=True,
            )
    else:
        key_runs_map: dict[int, dict] = {}
        with ProcessPoolExecutor(
            max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futs = {pool.submit(_run_one_key, j): j[0] for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                key_runs_map[r["key_idx"]] = r
                print(
                    f"key {r['key_idx']} ({len(key_runs_map)}/{args.n_keys}) done in "
                    f"{r['wall_s']:.1f}s wall / {r['cpu_s']:.1f}s cpu",
                    flush=True,
                )
        key_runs = [key_runs_map[i] for i in range(args.n_keys)]

    total_wall_s = float(time.perf_counter() - t0)
    total_cpu_s = float(sum(r["cpu_s"] for r in key_runs))

    level_summaries = []
    for lv in ALL_LEVELS:
        evals_poly = [r["levels"][lv]["poly_ccd"] for r in key_runs]
        evals_fp6 = [r["levels"][lv]["fp6_gp8"] for r in key_runs]
        sum_poly = summarize_evaluations(evals_poly)
        sum_fp6 = summarize_evaluations(evals_fp6)
        pdiff = paired_difference(evals_fp6, evals_poly)

        sim_wall_s = float(sum(r["levels"][lv]["sim_wall_s"] for r in key_runs))
        fit_cpu_s = float(sum(r["levels"][lv]["poly_cpu_s"] + r["levels"][lv]["fp6_cpu_s"] for r in key_runs))
        # Allocate per-key CPU time proportionally across levels by their simulation + fit wall weight.
        lv_cpu_s = 0.0
        for r in key_runs:
            weights = {
                lv2: r["levels"][lv2]["sim_wall_s"] + r["levels"][lv2]["poly_cpu_s"] + r["levels"][lv2]["fp6_cpu_s"]
                for lv2 in ALL_LEVELS
            }
            w_tot = max(sum(weights.values()), 1e-9)
            lv_cpu_s += r["cpu_s"] * (weights[lv] / w_tot)

        pd_gam = pdiff["additive_shear_rms"]
        gap_gam = abs(float(pd_gam["mean"]))
        se_gam = float(pd_gam["se"])
        std_gam = float(pd_gam["std"])
        se_frac_gam = se_gam / gap_gam if gap_gam > 0.0 and np.isfinite(se_gam) else float("nan")
        n_req_paired_gam = (
            int(math.ceil((10.0 * std_gam / gap_gam) ** 2))
            if gap_gam > 0.0 and np.isfinite(std_gam)
            else -1
        )
        max_unpaired_std = max(
            float(sum_poly["summary"]["additive_shear_rms"]["std"]),
            float(sum_fp6["summary"]["additive_shear_rms"]["std"]),
        )
        n_req_unpaired_gam = (
            int(math.ceil((10.0 * max_unpaired_std / gap_gam) ** 2))
            if gap_gam > 0.0 and np.isfinite(max_unpaired_std)
            else -1
        )

        pd_e = pdiff["rms_e"]
        gap_e = abs(float(pd_e["mean"]))
        std_e = float(pd_e["std"])
        n_req_paired_e = (
            int(math.ceil((10.0 * std_e / gap_e) ** 2))
            if gap_e > 0.0 and np.isfinite(std_e)
            else -1
        )

        level_summaries.append(
            {
                "level": lv,
                "heldout_seed": bool(evals_poly[0]["heldout_seed"]),
                "n_keys": int(args.n_keys),
                "core_minutes_total": float(lv_cpu_s / 60.0),
                "core_minutes_per_key": float(lv_cpu_s / 60.0 / max(args.n_keys, 1)),
                "sim_wall_s_total": sim_wall_s,
                "fit_cpu_s_total": fit_cpu_s,
                "paired_se_frac_of_gap_gamma": float(se_frac_gam),
                "n_req_10pct_paired_gamma": n_req_paired_gam,
                "n_req_10pct_unpaired_gamma": n_req_unpaired_gam,
                "n_req_10pct_paired_rms_e": n_req_paired_e,
                "poly_ccd": _strip_per_key(sum_poly),
                "fp6_gp8": _strip_per_key(sum_fp6),
                "paired_diff_fp6_minus_poly": pdiff,
            }
        )

    out = {
        "exptime_s": 200.0,
        "n_exp": 5,
        "n_ccd": 6,
        "n_keys": int(args.n_keys),
        "base_seed": int(args.seed),
        "n_photons": int(args.n_photons),
        "workers": int(args.workers),
        "wall_s": total_wall_s,
        "cpu_core_minutes_total": float(total_cpu_s / 60.0),
        "cpu_core_minutes_per_key": float(total_cpu_s / 60.0 / max(args.n_keys, 1)),
        "levels": level_summaries,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    print(
        f"\n=== PSF Benchmark Ladder (CRN across levels, N={args.n_keys} keys, 200 s, "
        f"{total_cpu_s/60.0:.2f} core-min total, {total_wall_s/60.0:.2f} wall-min) ==="
    )
    hdr = (
        f"{'Level':15s} | {'poly sig_g':16s} | {'fp6 sig_g':16s} | {'diff (fp6-poly)':17s} "
        f"| {'SE/gap':6s} | {'N10%':4s} | {'W_1exp':7s} | {'W_pool':7s} | {'p/W1':5s} | {'f/W1':5s} | {'f/Wp':5s} | {'cmin':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in level_summaries:
        hp = r["poly_ccd"]["headline"]
        sp = r["poly_ccd"]["headline_se"]
        hf = r["fp6_gp8"]["headline"]
        sf = r["fp6_gp8"]["headline_se"]
        pd = r["paired_diff_fp6_minus_poly"]["additive_shear_rms"]
        print(
            f"{r['level']:15s} | {hp['additive_shear_rms']:.5f}+-{sp['additive_shear_rms']:.5f} "
            f"| {hf['additive_shear_rms']:.5f}+-{sf['additive_shear_rms']:.5f} "
            f"| {pd['mean']:+.5f}+-{pd['se']:.5f} "
            f"| {r['paired_se_frac_of_gap_gamma']*100:5.1f}% "
            f"| {r['n_req_10pct_paired_gamma']:4d} "
            f"| {hf['wiener_rms_e']:.5f} | {hf['wiener_pooled_rms_e']:.5f} "
            f"| {hp['ratio_to_wiener_rms_e']:5.2f} | {hf['ratio_to_wiener_rms_e']:5.2f} "
            f"| {hf['ratio_to_wiener_pooled_rms_e']:5.2f} | {r['core_minutes_total']:5.2f}"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
