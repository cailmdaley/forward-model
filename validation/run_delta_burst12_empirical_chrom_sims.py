#!/usr/bin/env python3
"""Curiosity Delta Burst 12 (Stage 2):
  1. Verify dz=0.02 SED-cache fix closes Burst 11's S2 +0.90e-3 residual below 0.05% (<0.5e-3)
     under pure Kolmogorov (alpha=-0.20) + Maunakea DCR.
  2. Propagate the true BFE-deconfounded empirical MegaCam chromatic kernel (alpha_eff from Stage 1
     on 7.75M real UNIONS MegaCam PSFEx stars + Maunakea DCR) into 90-degree CRN GalSim sims
     across S1-S4 and low/mid/high |b|, comparing uncorrected vs 1-color delta_T(g-r) vs
     global 2-color vs tomographic 2-color delta_T(g-r, r-i | S_b) closure (<0.05% across S1-S4).

STRICT HARD BLINDING WALL:
- Pure synthetic 90-degree CRN GalSim image simulations driven by single-object star/galaxy
  colors and Euclid DR1 morphology ONLY.
- ZERO real galaxy shear (e1, e2), ZERO real galaxy-galaxy E-mode shear auto-spectra or cosmology.
- Strictly Euclid DR1-only (ZERO Q1).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from narcissus.megacam_chromatic_psf import (
    ChromaticPSFCorrectionFit,
    TwoColorChromaticPSFCorrectionFit,
    fit_chromatic_psf_size_correction,
    fit_two_color_chromatic_psf_correction,
    load_megacam_sed_library,
    simulate_realistic_chromatic_psf_bias,
)

BURST10_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_cg_samples.npz")
BURST11_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
BURST12_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_bfe_and_chromaticity.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_empirical_chrom_sims.json")


def _run_chrom_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_realistic_chromatic_psf_bias(
        task["hlr"],
        task["n_vis"],
        task["e_abs"],
        task["gr"],
        task["ri"],
        task["z"],
        star_gr_samples=task["star_gr"],
        label=task["key"],
        correction_fit=task["corr_fit"],
        snr=task["snr"],
        shear_est=task["shear_est"],
        kolmogorov_alpha=task["alpha"],
        zenith_deg=task["zenith_deg"],
        sed_cache_dcolor=task["dcolor"],
        sed_cache_dz=task["dz"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _calibrate_fits(
    sed_lib: Any,
    b11_npz: Any,
    star_all_gr: np.ndarray,
    star_all_ri: np.ndarray,
    *,
    alpha: float,
    zenith_deg: float = 35.0,
    n_cal_per_bin: int = 350,
    seed: int = 2026120,
) -> tuple[float, float, float, ChromaticPSFCorrectionFit, TwoColorChromaticPSFCorrectionFit, dict[str, TwoColorChromaticPSFCorrectionFit]]:
    gr_ref = float(np.median(star_all_gr))
    ri_ref = float(np.median(star_all_ri))
    q_pts = np.linspace(0.05, 0.95, 19)
    w_star = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(star_all_gr, q_pts)], axis=0)
    t_star = sed_lib.chromatic_psf_moments(w_star, kolmogorov_alpha=alpha, zenith_deg=zenith_deg)["total_t_rel"]

    rng = np.random.default_rng(seed)
    all_gr, all_ri, all_t = [], [], []
    bin_fits: dict[str, TwoColorChromaticPSFCorrectionFit] = {}
    for b in [1, 2, 3, 4]:
        gr_b = b11_npz[f"S{b}_dr1_gr"].astype(np.float64)
        ri_b = b11_npz[f"S{b}_dr1_ri"].astype(np.float64)
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        idx = rng.integers(0, len(gr_b), size=n_cal_per_bin)
        b_gr, b_ri, b_t = [], [], []
        for j in idx:
            wg = sed_lib.galaxy_photon_weights_from_colors(float(gr_b[j]), float(ri_b[j]), float(z_b[j]))
            tg = sed_lib.chromatic_psf_moments(wg, kolmogorov_alpha=alpha, zenith_deg=zenith_deg)["total_t_rel"]
            b_gr.append(float(gr_b[j]))
            b_ri.append(float(ri_b[j]))
            b_t.append(tg)
        bin_fits[f"S{b}"] = fit_two_color_chromatic_psf_correction(
            np.array(b_gr), np.array(b_ri), np.array(b_t),
            gr_ref=gr_ref, ri_ref=ri_ref, t_rel_ref=t_star,
        )
        all_gr.extend(b_gr)
        all_ri.extend(b_ri)
        all_t.extend(b_t)

    global_1col = fit_chromatic_psf_size_correction(
        np.array(all_gr), np.array(all_t), gr_ref=gr_ref, t_rel_ref=t_star
    )
    global_2col = fit_two_color_chromatic_psf_correction(
        np.array(all_gr), np.array(all_ri), np.array(all_t),
        gr_ref=gr_ref, ri_ref=ri_ref, t_rel_ref=t_star,
    )
    return gr_ref, ri_ref, float(t_star), global_1col, global_2col, bin_fits


def _reanchor_1col(
    fit: ChromaticPSFCorrectionFit,
    sed_lib: Any,
    t_star_all: float,
    zone_gr: np.ndarray,
    alpha: float,
    zenith_deg: float = 35.0,
) -> ChromaticPSFCorrectionFit:
    q_pts = np.linspace(0.05, 0.95, 19)
    z_gr_m = float(np.median(zone_gr))
    w_z = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(zone_gr, q_pts)], axis=0)
    t_z = sed_lib.chromatic_psf_moments(w_z, kolmogorov_alpha=alpha, zenith_deg=zenith_deg)["total_t_rel"]
    dt_shift = (t_star_all - t_z) / t_z
    c0_z = fit.c0 + dt_shift + fit.c1 * (z_gr_m - fit.gr_ref)
    return ChromaticPSFCorrectionFit(
        gr_ref=z_gr_m, c0=float(c0_z), c1=fit.c1,
        rms_residual_before=fit.rms_residual_before, rms_residual_after=fit.rms_residual_after,
    )


def _reanchor_2col(
    fit: TwoColorChromaticPSFCorrectionFit,
    sed_lib: Any,
    t_star_all: float,
    zone_gr: np.ndarray,
    zone_ri: np.ndarray,
    alpha: float,
    zenith_deg: float = 35.0,
) -> TwoColorChromaticPSFCorrectionFit:
    q_pts = np.linspace(0.05, 0.95, 19)
    z_gr_m = float(np.median(zone_gr))
    z_ri_m = float(np.median(zone_ri))
    w_z = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(zone_gr, q_pts)], axis=0)
    t_z = sed_lib.chromatic_psf_moments(w_z, kolmogorov_alpha=alpha, zenith_deg=zenith_deg)["total_t_rel"]
    dt_shift = (t_star_all - t_z) / t_z
    c0_z = fit.c0 + dt_shift + fit.c1 * (z_gr_m - fit.gr_ref) + fit.c2 * (z_ri_m - fit.ri_ref)
    return TwoColorChromaticPSFCorrectionFit(
        gr_ref=z_gr_m, ri_ref=z_ri_m, c0=float(c0_z), c1=fit.c1, c2=fit.c2,
        rms_residual_before=fit.rms_residual_before, rms_residual_after=fit.rms_residual_after,
    )


def main() -> None:
    t0 = time.time()
    n_workers = min(16, os.cpu_count() or 8)
    n_gals = int(os.environ.get("DELTA12_N_CHROM_GALS", "1500"))

    with open(BURST12_S1_JSON) as f:
        s1 = json.load(f)
    alpha_emp = float(s1["alpha_eff_fits"]["all_stars_np_ctrl"]["alpha_eff"])
    alpha_faint = float(s1["alpha_eff_fits"]["faint_stars_20p5_22"]["alpha_eff"])
    print(
        f"[Burst 12 Stage 2] Loaded Stage 1 empirical alpha_eff={alpha_emp:.4f} "
        f"(faint-only={alpha_faint:.4f}, vs Kolmogorov -0.2000) | n_gals={n_gals} on {n_workers} workers",
        flush=True,
    )

    b10_npz = np.load(BURST10_S1_NPZ)
    b11_npz = np.load(BURST11_S1_NPZ)
    sed_lib = load_megacam_sed_library(n_lam=25)

    star_all_gr = b11_npz["stars_all_gr"].astype(np.float64)
    star_all_ri = b11_npz["stars_all_ri"].astype(np.float64)
    zone_stars = {
        "megacam_all": (star_all_gr, star_all_ri),
        "low_b": (b11_npz["stars_low_b_gr"].astype(np.float64), b11_npz["stars_low_b_ri"].astype(np.float64)),
        "mid_b": (b11_npz["stars_mid_b_gr"].astype(np.float64), b11_npz["stars_mid_b_ri"].astype(np.float64)),
        "high_b": (b11_npz["stars_high_b_gr"].astype(np.float64), b11_npz["stars_high_b_ri"].astype(np.float64)),
    }

    # Calibrate correction fits for BOTH Kolmogorov (alpha=-0.20) and Empirical MegaCam (alpha=alpha_emp)
    _, _, t_star_kolm, kolm_1col, kolm_2col_glob, kolm_2col_tomo = _calibrate_fits(
        sed_lib, b11_npz, star_all_gr, star_all_ri, alpha=-0.20, seed=2026121
    )
    _, _, t_star_emp, emp_1col, emp_2col_glob, emp_2col_tomo = _calibrate_fits(
        sed_lib, b11_npz, star_all_gr, star_all_ri, alpha=alpha_emp, seed=2026122
    )

    tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        rng_b = np.random.default_rng(1200 + b)
        hlr_b = b10_npz[f"S{b}_hlr"].astype(np.float64)
        nvis_b = b10_npz[f"S{b}_n_vis"].astype(np.float64)
        e_b = b10_npz[f"S{b}_e_abs"].astype(np.float64)
        snr_b = np.clip(b10_npz[f"S{b}_snr"].astype(np.float64), 10.0, 200.0)
        gr_b = b11_npz[f"S{b}_dr1_gr"].astype(np.float64)
        ri_b = b11_npz[f"S{b}_dr1_ri"].astype(np.float64)
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        im = rng_b.integers(0, len(hlr_b), size=n_gals)
        ic = rng_b.integers(0, len(gr_b), size=n_gals)

        base = {
            "hlr": hlr_b[im], "n_vis": nvis_b[im], "e_abs": e_b[im], "snr": snr_b[im],
            "gr": gr_b[ic], "ri": ri_b[ic], "z": z_b[ic],
            "shear_est": "REGAUSS", "zenith_deg": 35.0, "dcolor": 0.05, "dz": 0.02,
        }

        # Part A: Pure Kolmogorov (alpha=-0.20) with dz=0.02 fix (verifying S2 closes < 0.05%!)
        tasks.append({
            **base,
            "key": f"kolm_dz002_S{b}_megacam_all_2col_tomo",
            "star_gr": star_all_gr,
            "corr_fit": kolm_2col_tomo[f"S{b}"],
            "alpha": -0.20,
            "seed": 51000 + 100 * b,
        })
        if b == 2:
            for zn in ("low_b", "high_b"):
                z_gr, z_ri = zone_stars[zn]
                tasks.append({
                    **base,
                    "key": f"kolm_dz002_S2_{zn}_2col_tomo",
                    "star_gr": z_gr,
                    "corr_fit": _reanchor_2col(kolm_2col_tomo["S2"], sed_lib, t_star_kolm, z_gr, z_ri, -0.20),
                    "alpha": -0.20,
                    "seed": 51500 + len(tasks),
                })

        # Part B: Empirical BFE-deconfounded MegaCam kernel (alpha=alpha_emp, dz=0.02)
        # 1-color delta_T(g-r) on megacam_all
        tasks.append({
            **base,
            "key": f"emp_S{b}_megacam_all_1col",
            "star_gr": star_all_gr,
            "corr_fit": emp_1col,
            "alpha": alpha_emp,
            "seed": 52000 + 100 * b,
        })
        # Global 2-color delta_T(g-r, r-i) on megacam_all
        tasks.append({
            **base,
            "key": f"emp_S{b}_megacam_all_2col_global",
            "star_gr": star_all_gr,
            "corr_fit": emp_2col_glob,
            "alpha": alpha_emp,
            "seed": 53000 + 100 * b,
        })
        # Tomographic 2-color delta_T(g-r, r-i | S_b) across all 4 |b| zones
        for zn in ("megacam_all", "low_b", "mid_b", "high_b"):
            z_gr, z_ri = zone_stars[zn]
            tasks.append({
                **base,
                "key": f"emp_S{b}_{zn}_2col_tomo",
                "star_gr": z_gr,
                "corr_fit": _reanchor_2col(emp_2col_tomo[f"S{b}"], sed_lib, t_star_emp, z_gr, z_ri, alpha_emp),
                "alpha": alpha_emp,
                "seed": 54000 + 100 * b + len(tasks),
            })
        # Also 1-color at high_b for direct spatial drift comparison
        tasks.append({
            **base,
            "key": f"emp_S{b}_high_b_1col",
            "star_gr": zone_stars["high_b"][0],
            "corr_fit": _reanchor_1col(emp_1col, sed_lib, t_star_emp, zone_stars["high_b"][0], alpha_emp),
            "alpha": alpha_emp,
            "seed": 55000 + 100 * b,
        })
        if b == 4:
            # KSB estimator cross-check on S4 under empirical kernel
            tasks.append({
                **base,
                "key": "emp_S4_megacam_all_2col_tomo_KSB",
                "star_gr": star_all_gr,
                "corr_fit": emp_2col_tomo["S4"],
                "alpha": alpha_emp,
                "shear_est": "KSB",
                "seed": 56000,
            })

    results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, res in ex.map(_run_chrom_worker, tasks):
            results[k] = res
            print(
                f"  [Sim] {k:36s}: raw={1e3*res['dm_chrom_realistic']:+.3f}+/-{1e3*res['dm_chrom_realistic_err']:.3f} "
                f"-> corr={1e3*res['dm_chrom_corrected']:+.3f}+/-{1e3*res['dm_chrom_corrected_err']:.3f} (x1e-3)",
                flush=True,
            )

    # Analytic star-color sensitivity d(dm_chrom)/d(star_gr) for Stage 3 spatial map propagation
    # Uses exact GalSim response factor R_T = dm_chrom / mean_dt_over_t_before from our sims!
    star_gr_grid = np.linspace(0.75, 1.35, 13)
    t_star_grid = np.array(
        [
            sed_lib.chromatic_psf_moments(
                sed_lib.star_photon_weights_from_gr(float(c)), kolmogorov_alpha=alpha_emp, zenith_deg=35.0
            )["total_t_rel"]
            for c in star_gr_grid
        ],
        dtype=np.float64,
    )
    dt_star_dgr = float(np.polyfit(star_gr_grid, (t_star_grid - t_star_emp) / t_star_emp, 1)[0])
    # Note: when star color increases by delta_c, T_star shifts by dt_star_dgr * delta_c,
    # so galaxy-vs-star (T_gal - T_star)/T_star shifts by -dt_star_dgr * delta_c!
    spatial_sens: dict[str, Any] = {"dt_star_dgr_emp": dt_star_dgr, "bins": {}}
    for b in [1, 2, 3, 4]:
        r_all = results[f"emp_S{b}_megacam_all_2col_tomo"]
        r_lo = results[f"emp_S{b}_low_b_2col_tomo"]
        r_hi = results[f"emp_S{b}_high_b_2col_tomo"]
        # Direct empirical response d(dm)/d(dT/T) from our CRN GalSim run (and cross-checked by low_b -> high_b)
        dt_b = r_all["mean_dt_over_t_before"]
        r_t = float(r_all["dm_chrom_realistic"] / dt_b) if abs(dt_b) > 1e-6 else -1.0
        # Direct low_b -> high_b slope vs mean star (g-r) shift (-0.092 mag)
        dgr_lh = float(np.mean(zone_stars["high_b"][0]) - np.mean(zone_stars["low_b"][0]))
        dm_dgr_direct = float((r_hi["dm_chrom_realistic"] - r_lo["dm_chrom_realistic"]) / dgr_lh)
        spatial_sens["bins"][f"S{b}"] = {
            "dm_per_dt_over_t": r_t,
            "dm_dgr_star_analytic": float(-r_t * dt_star_dgr),
            "dm_dgr_star_direct_lh": dm_dgr_direct,
            "dm_uncorr_all": float(r_all["dm_chrom_realistic"]),
            "dm_1col_all": float(results[f"emp_S{b}_megacam_all_1col"]["dm_chrom_corrected"]),
            "dm_2col_tomo_all": float(r_all["dm_chrom_corrected"]),
            "dm_1col_high_b": float(results[f"emp_S{b}_high_b_1col"]["dm_chrom_corrected"]),
            "dm_2col_tomo_high_b": float(r_hi["dm_chrom_corrected"]),
        }

    out = {
        "meta": {
            "burst": "delta_burst12_stage2",
            "n_gals_per_run": n_gals,
            "sed_cache_dz": 0.02,
            "sed_cache_dcolor": 0.05,
            "alpha_kolmogorov": -0.20,
            "alpha_empirical_bfe_deconfounded": alpha_emp,
            "alpha_faint_only": alpha_faint,
            "euclid_dr1_only": True,
            "blinding_wall": "SYNTHETIC_GALSIM_CRN_ONLY_ZERO_REAL_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "fits": {
            "kolm_1col": asdict(kolm_1col),
            "kolm_2col_global": asdict(kolm_2col_glob),
            "kolm_2col_tomo": {k: asdict(v) for k, v in kolm_2col_tomo.items()},
            "emp_1col": asdict(emp_1col),
            "emp_2col_global": asdict(emp_2col_glob),
            "emp_2col_tomo": {k: asdict(v) for k, v in emp_2col_tomo.items()},
        },
        "sims": results,
        "spatial_sensitivity": spatial_sens,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 12 Stage 2] Saved {OUT_JSON} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
