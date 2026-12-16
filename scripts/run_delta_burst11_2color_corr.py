#!/usr/bin/env python3
"""Curiosity Delta Burst 11 (Stage 2b): Verify 2-color (g-r, r-i) global vs tomographic
per-object delta_T_PSF(g-r, r-i | S_b) correction closure (< 0.05% target across S1-S4 & |b|).

Appends ``two_color_correction_sims`` and ``two_color_correction_fits`` into
``burst11_chromatic_and_positive_rsel_sims.json``.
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
    TwoColorChromaticPSFCorrectionFit,
    fit_two_color_chromatic_psf_correction,
    load_megacam_sed_library,
    simulate_realistic_chromatic_psf_bias,
)

BURST10_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_cg_samples.npz")
BURST11_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_chromatic_and_positive_rsel_sims.json")


def _run_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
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
        shear_est="REGAUSS",
        zenith_deg=35.0,
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def main() -> None:
    t0 = time.time()
    n_workers = min(16, os.cpu_count() or 8)
    n_gals = int(os.environ.get("DELTA11_N_CHROM_GALS", "1500"))

    b10_npz = np.load(BURST10_S1_NPZ)
    b11_npz = np.load(BURST11_S1_NPZ)
    sed_lib = load_megacam_sed_library(n_lam=25)

    star_all_gr = b11_npz["stars_all_gr"].astype(np.float64)
    star_all_ri = b11_npz["stars_all_ri"].astype(np.float64)
    gr_ref_all = float(np.median(star_all_gr))
    ri_ref_all = float(np.median(star_all_ri))

    q_pts = np.linspace(0.05, 0.95, 19)
    w_star_all = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(star_all_gr, q_pts)], axis=0)
    t_star_all = sed_lib.chromatic_psf_moments(w_star_all, kolmogorov_alpha=-0.2, zenith_deg=35.0)["total_t_rel"]

    # Calibrate global 2-color and tomographic per-bin 2-color fits on independent calibration draw
    rng_cal = np.random.default_rng(2026119)
    all_gr, all_ri, all_t = [], [], []
    bin_fits: dict[str, TwoColorChromaticPSFCorrectionFit] = {}
    for b in [1, 2, 3, 4]:
        gr_b = b11_npz[f"S{b}_dr1_gr"].astype(np.float64)
        ri_b = b11_npz[f"S{b}_dr1_ri"].astype(np.float64)
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        idx = rng_cal.integers(0, len(gr_b), size=300)
        b_gr, b_ri, b_t = [], [], []
        for j in idx:
            wg = sed_lib.galaxy_photon_weights_from_colors(float(gr_b[j]), float(ri_b[j]), float(z_b[j]))
            tg = sed_lib.chromatic_psf_moments(wg, kolmogorov_alpha=-0.2, zenith_deg=35.0)["total_t_rel"]
            b_gr.append(float(gr_b[j]))
            b_ri.append(float(ri_b[j]))
            b_t.append(tg)
        bin_fits[f"S{b}"] = fit_two_color_chromatic_psf_correction(
            np.array(b_gr), np.array(b_ri), np.array(b_t),
            gr_ref=gr_ref_all, ri_ref=ri_ref_all, t_rel_ref=t_star_all,
        )
        all_gr.extend(b_gr)
        all_ri.extend(b_ri)
        all_t.extend(b_t)

    global_2col = fit_two_color_chromatic_psf_correction(
        np.array(all_gr), np.array(all_ri), np.array(all_t),
        gr_ref=gr_ref_all, ri_ref=ri_ref_all, t_rel_ref=t_star_all,
    )

    def _reanchor(fit: TwoColorChromaticPSFCorrectionFit, zone_gr: np.ndarray, zone_ri: np.ndarray) -> TwoColorChromaticPSFCorrectionFit:
        z_gr_m = float(np.median(zone_gr))
        z_ri_m = float(np.median(zone_ri))
        w_z = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(zone_gr, q_pts)], axis=0)
        t_z = sed_lib.chromatic_psf_moments(w_z, kolmogorov_alpha=-0.2, zenith_deg=35.0)["total_t_rel"]
        dt_shift = (t_star_all - t_z) / t_z
        c0_z = fit.c0 + dt_shift + fit.c1 * (z_gr_m - fit.gr_ref) + fit.c2 * (z_ri_m - fit.ri_ref)
        return TwoColorChromaticPSFCorrectionFit(
            gr_ref=z_gr_m, ri_ref=z_ri_m, c0=float(c0_z), c1=fit.c1, c2=fit.c2,
            rms_residual_before=fit.rms_residual_before, rms_residual_after=fit.rms_residual_after,
        )

    zone_stars = {
        "megacam_all": (star_all_gr, star_all_ri),
        "low_b": (b11_npz["stars_low_b_gr"].astype(np.float64), b11_npz["stars_low_b_ri"].astype(np.float64)),
        "high_b": (b11_npz["stars_high_b_gr"].astype(np.float64), b11_npz["stars_high_b_ri"].astype(np.float64)),
    }

    tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        rng_b = np.random.default_rng(1100 + b)
        hlr_b = b10_npz[f"S{b}_hlr"].astype(np.float64)
        nvis_b = b10_npz[f"S{b}_n_vis"].astype(np.float64)
        e_b = b10_npz[f"S{b}_e_abs"].astype(np.float64)
        snr_b = np.clip(b10_npz[f"S{b}_snr"].astype(np.float64), 10.0, 200.0)
        gr_b = b11_npz[f"S{b}_dr1_gr"].astype(np.float64)
        ri_b = b11_npz[f"S{b}_dr1_ri"].astype(np.float64)
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        im = rng_b.integers(0, len(hlr_b), size=n_gals)
        ic = rng_b.integers(0, len(gr_b), size=n_gals)

        # Tier 2: Global 2-color (g-r, r-i) on megacam_all
        tasks.append(
            {
                "key": f"S{b}_megacam_all_2col_global",
                "hlr": hlr_b[im], "n_vis": nvis_b[im], "e_abs": e_b[im], "snr": snr_b[im],
                "gr": gr_b[ic], "ri": ri_b[ic], "z": z_b[ic],
                "star_gr": star_all_gr,
                "corr_fit": global_2col,
                "seed": 41000 + 100 * b,
            }
        )
        # Tier 3: Tomographic 2-color (g-r, r-i | S_b) across all |b|, low |b|, high |b|
        for zname in ("megacam_all", "low_b", "high_b"):
            z_gr, z_ri = zone_stars[zname]
            tasks.append(
                {
                    "key": f"S{b}_{zname}_2col_tomo",
                    "hlr": hlr_b[im], "n_vis": nvis_b[im], "e_abs": e_b[im], "snr": snr_b[im],
                    "gr": gr_b[ic], "ri": ri_b[ic], "z": z_b[ic],
                    "star_gr": z_gr,
                    "corr_fit": _reanchor(bin_fits[f"S{b}"], z_gr, z_ri),
                    "seed": 42000 + 100 * b + len(tasks),
                }
            )

    res_map: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, res in ex.map(_run_worker, tasks):
            res_map[k] = res
            print(
                f"  [2col] {k:30s}: raw={1e3*res['dm_chrom_realistic']:+.3f} -> "
                f"corr={1e3*res['dm_chrom_corrected']:+.3f}+/-{1e3*res['dm_chrom_corrected_err']:.3f} (x1e-3)",
                flush=True,
            )

    with open(S2_JSON) as f:
        data = json.load(f)
    data["two_color_correction_fits"] = {
        "global_2col": asdict(global_2col),
        "tomo_2col": {k: asdict(v) for k, v in bin_fits.items()},
    }
    data["two_color_correction_sims"] = res_map
    with open(S2_JSON, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Burst 11 Stage 2b] Done in {time.time()-t0:.1f}s -> updated {S2_JSON}", flush=True)


if __name__ == "__main__":
    main()
