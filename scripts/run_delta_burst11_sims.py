#!/usr/bin/env python3
"""Curiosity Delta Burst 11 (Stage 2): 90-degree CRN GalSim simulations for:
  1. Real MegaCam PSF-star vs UNIONS S1-S4 integrated chromatic PSF shear bias
     (Pickles + kcorrect v4 4000A-break/emission-line SEDs vs power-law SEDs),
     Galactic-latitude |b| spatial drift, and per-object delta_T_PSF(g-r) correction;
  2. UNIONS ngmix/Metacal-faithful positive-R_sel (R_sel ~ +0.025..+0.035) selection-response
     closure for co-sheared blends and DR1 vs narcissus.population morphology prior shift.

STRICT HARD BLINDING WALL:
- Pure synthetic GalSim image simulations driven by single-object star/galaxy colors,
  DR1 morphology, and pair separation/flux-ratio distributions ONLY.
- ZERO real galaxy-galaxy E-mode shear auto-spectra or cosmology.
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

from narcissus.euclid_dr1_selection_colorgrad import combine_dr1_blend_selection_bias
from narcissus.megacam_chromatic_psf import (
    ChromaticPSFCorrectionFit,
    NgmixSelectionCuts,
    calibrate_positive_rsel_t_cut,
    fit_chromatic_psf_size_correction,
    load_megacam_sed_library,
    simulate_positive_rsel_blend_response,
    simulate_positive_rsel_morphology_bias,
    simulate_realistic_chromatic_psf_bias,
)

BURST9_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_euclid_dr1_morphology_and_pairs.json")
BURST9_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
BURST10_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_color_gradients.json")
BURST10_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_cg_samples.npz")
BURST11_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_megacam_psf_stars.json")
BURST11_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_chromatic_and_positive_rsel_sims.json")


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
        zenith_deg=task["zenith_deg"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _run_blend_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_positive_rsel_blend_response(
        task["sep"],
        task["fr"],
        hlr_primary_arcsec=task["hlr1"],
        hlr_secondary_arcsec=task["hlr2"],
        sersic_n_primary=task["n1"],
        sersic_n_secondary=task["n2"],
        e_mag_primary=task["e1"],
        e_mag_secondary=task["e2"],
        snr_primary=task["snr1"],
        galaxy_model=task["galaxy_model"],
        cuts=task["cuts"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _run_morph_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_positive_rsel_morphology_bias(
        task["h_narc"],
        task["n_narc"],
        task["e_narc"],
        task["h_dr1"],
        task["n_dr1"],
        task["e_dr1"],
        snr=task["snr"],
        cuts=task["cuts"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _draw_indices(rng: np.random.Generator, n_avail: int, n_draw: int) -> np.ndarray:
    return rng.integers(0, n_avail, size=n_draw)


def main() -> None:
    t0 = time.time()
    n_workers = min(16, os.cpu_count() or 8)
    n_chrom_gals = int(os.environ.get("DELTA11_N_CHROM_GALS", "1500"))
    n_blend_pairs = int(os.environ.get("DELTA11_N_BLEND_PAIRS", "2000"))
    n_morph_gals = int(os.environ.get("DELTA11_N_MORPH_GALS", "4000"))

    with open(BURST9_S1_JSON) as f:
        b9_s1 = json.load(f)
    b9_npz = np.load(BURST9_S1_NPZ)
    with open(BURST10_S1_JSON) as f:
        b10_s1 = json.load(f)
    b10_npz = np.load(BURST10_S1_NPZ)
    with open(BURST11_S1_JSON) as f:
        b11_s1 = json.load(f)
    b11_npz = np.load(BURST11_S1_NPZ)

    sed_lib = load_megacam_sed_library(n_lam=25)

    # -----------------------------------------------------------------------
    # Arm A: Realistic SED Chromatic PSF Bias, |b| Spatial Drift & Correction
    # -----------------------------------------------------------------------
    print(f"[Burst 11 Stage 2] Arm A: Chromatic PSF sims (n={n_chrom_gals}/run) on {n_workers} workers...", flush=True)

    # Universal per-object chromatic PSF size correction calibrated on MegaCam PSF stars + S1-S4 galaxies
    star_all_gr = b11_npz["stars_all_gr"].astype(np.float64)
    star_med_gr = float(np.median(star_all_gr))
    q_pts = np.linspace(0.05, 0.95, 19)
    w_star_all = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(star_all_gr, q_pts)], axis=0)
    t_star_all = sed_lib.chromatic_psf_moments(w_star_all, kolmogorov_alpha=-0.2, zenith_deg=35.0)["total_t_rel"]

    # Fit universal linear slope c1 on a representative grid of redshifted kcorrect galaxies across S1-S4
    rng_cal = np.random.default_rng(202611)
    cal_gr, cal_t = [], []
    for b in [1, 2, 3, 4]:
        gr_b = b11_npz[f"S{b}_dr1_gr"].astype(np.float64)
        ri_b = b11_npz[f"S{b}_dr1_ri"].astype(np.float64)
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        idx = _draw_indices(rng_cal, len(gr_b), 250)
        for j in idx:
            wg = sed_lib.galaxy_photon_weights_from_colors(float(gr_b[j]), float(ri_b[j]), float(z_b[j]))
            tg = sed_lib.chromatic_psf_moments(wg, kolmogorov_alpha=-0.2, zenith_deg=35.0)["total_t_rel"]
            cal_gr.append(float(gr_b[j]))
            cal_t.append(tg)
    univ_corr_fit = fit_chromatic_psf_size_correction(
        np.array(cal_gr), np.array(cal_t), gr_ref=star_med_gr, t_rel_ref=t_star_all
    )
    print(
        f"[Burst 11] Universal galaxy delta_T/T(g-r) fit (ref g-r={star_med_gr:.3f}): "
        f"c0={univ_corr_fit.c0:+.5f}, c1={univ_corr_fit.c1:+.5f}/mag "
        f"(RMS {univ_corr_fit.rms_residual_before:.5f} -> {univ_corr_fit.rms_residual_after:.5f})",
        flush=True,
    )

    # Helper to build zone-referenced correction fit (same universal slope c1, anchored to zone star med g-r)
    def _zone_corr_fit(zone_star_gr: np.ndarray) -> ChromaticPSFCorrectionFit:
        z_med = float(np.median(zone_star_gr))
        w_z = np.mean([sed_lib.star_photon_weights_from_gr(float(c)) for c in np.quantile(zone_star_gr, q_pts)], axis=0)
        t_z = sed_lib.chromatic_psf_moments(w_z, kolmogorov_alpha=-0.2, zenith_deg=35.0)["total_t_rel"]
        # Re-anchor c0 to exact zone star T_rel, keeping universal c1
        dt_shift = (t_star_all - t_z) / t_z
        c0_z = univ_corr_fit.c0 + dt_shift + univ_corr_fit.c1 * (z_med - star_med_gr)
        return ChromaticPSFCorrectionFit(
            gr_ref=z_med,
            c0=float(c0_z),
            c1=univ_corr_fit.c1,
            rms_residual_before=univ_corr_fit.rms_residual_before,
            rms_residual_after=univ_corr_fit.rms_residual_after,
        )

    star_refs = {
        "megacam_all": star_all_gr,
        "low_b": b11_npz["stars_low_b_gr"].astype(np.float64),
        "mid_b": b11_npz["stars_mid_b_gr"].astype(np.float64),
        "high_b": b11_npz["stars_high_b_gr"].astype(np.float64),
        "dr1_clean_megacam": b11_npz["stars_dr1_clean_gr"].astype(np.float64),
        "burst10_dr1_mdwarf": np.full(100, float(b10_s1["star_point_source_null"]["g_minus_r"]["med_w"])),
    }

    chrom_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        rng_b = np.random.default_rng(1100 + b)
        hlr_b = b10_npz[f"S{b}_hlr"].astype(np.float64)
        nvis_b = b10_npz[f"S{b}_n_vis"].astype(np.float64)
        e_b = b10_npz[f"S{b}_e_abs"].astype(np.float64)
        snr_b = np.clip(b10_npz[f"S{b}_snr"].astype(np.float64), 10.0, 200.0)
        gr_b = b11_npz[f"S{b}_dr1_gr"].astype(np.float64)
        ri_b = b11_npz[f"S{b}_dr1_ri"].astype(np.float64)
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)

        im = _draw_indices(rng_b, len(hlr_b), n_chrom_gals)
        ic = _draw_indices(rng_b, len(gr_b), n_chrom_gals)

        for rname in ("megacam_all", "low_b", "mid_b", "high_b", "dr1_clean_megacam", "burst10_dr1_mdwarf"):
            # Run full S1-S4 for megacam_all, low_b, mid_b, high_b, burst10_dr1_mdwarf; S1 & S4 for dr1_clean_megacam
            if rname == "dr1_clean_megacam" and b in (2, 3):
                continue
            chrom_tasks.append(
                {
                    "key": f"S{b}_{rname}",
                    "hlr": hlr_b[im],
                    "n_vis": nvis_b[im],
                    "e_abs": e_b[im],
                    "snr": snr_b[im],
                    "gr": gr_b[ic],
                    "ri": ri_b[ic],
                    "z": z_b[ic],
                    "star_gr": star_refs[rname],
                    "corr_fit": _zone_corr_fit(star_refs[rname]),
                    "shear_est": "REGAUSS",
                    "zenith_deg": 35.0,
                    "seed": 11000 + 100 * b + len(chrom_tasks),
                }
            )
        if b == 4:
            # KSB cross-check on S4 vs real MegaCam PSF stars
            chrom_tasks.append(
                {
                    "key": "S4_megacam_all_KSB",
                    "hlr": hlr_b[im],
                    "n_vis": nvis_b[im],
                    "e_abs": e_b[im],
                    "snr": snr_b[im],
                    "gr": gr_b[ic],
                    "ri": ri_b[ic],
                    "z": z_b[ic],
                    "star_gr": star_refs["megacam_all"],
                    "corr_fit": _zone_corr_fit(star_refs["megacam_all"]),
                    "shear_est": "KSB",
                    "zenith_deg": 35.0,
                    "seed": 11999,
                }
            )

    chrom_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, res in ex.map(_run_chrom_worker, chrom_tasks):
            chrom_results[k] = res
            print(
                f"  [Chrom] {k:24s}: real={1e3*res['dm_chrom_realistic']:+.3f}+/-{1e3*res['dm_chrom_realistic_err']:.3f} "
                f"pl={1e3*res['dm_chrom_powerlaw']:+.3f} "
                f"corr={1e3*res['dm_chrom_corrected']:+.3f}+/-{1e3*res['dm_chrom_corrected_err']:.3f} (x1e-3)",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # Arm B: UNIONS-Like Positive-R_sel Calibration, Blends & Morphology
    # -----------------------------------------------------------------------
    print(f"\n[Burst 11 Stage 2] Arm B0: Calibrating UNIONS ngmix-like positive R_sel (~+0.0287)...", flush=True)
    # Build combined pre-selection parent sample across S1-S4 (hlr_preselect_scale=0.80 extends
    # calibrated DR1 sizes down into the pre-selection compact tail below UNIONS T/T_PSF=0.50!)
    rng_p = np.random.default_rng(202612)
    hlr_preselect_scale = 0.80
    cal_h, cal_n, cal_e, cal_s = [], [], [], []
    for b in [1, 2, 3, 4]:
        idx = _draw_indices(rng_p, len(b10_npz[f"S{b}_hlr"]), 350)
        cal_h.append(b10_npz[f"S{b}_hlr"][idx].astype(np.float64))
        cal_n.append(b10_npz[f"S{b}_n_vis"][idx].astype(np.float64))
        cal_e.append(b10_npz[f"S{b}_e_abs"][idx].astype(np.float64))
        cal_s.append(np.clip(b10_npz[f"S{b}_snr"][idx].astype(np.float64), 10.0, 200.0))

    rsel_cal = calibrate_positive_rsel_t_cut(
        np.concatenate(cal_h),
        np.concatenate(cal_n),
        np.concatenate(cal_e),
        np.concatenate(cal_s),
        target_rsel=0.0287,
        t_grid=(0.45, 0.55, 0.65, 0.70, 0.75, 0.85, 0.95),
        snr_min=10.0,
        hlr_preselect_scale=hlr_preselect_scale,
        seed=202612,
    )
    best_t_cut = float(rsel_cal["best_t_ratio_min"])
    cuts_pos = NgmixSelectionCuts(snr_min=10.0, t_ratio_min=best_t_cut, detect_peak_snr_min=4.0, e_max=None)
    print(f"  [Calib] Best t_ratio_min = {best_t_cut:.2f} (hlr_preselect_scale={hlr_preselect_scale}):", flush=True)
    for row in rsel_cal["scan"]:
        print(
            f"    T>={row['t_ratio_min']:.2f}: pass={row['pass_rate_0']:.3f} R_tot={row['R_tot']:.4f} "
            f"R_sh={row['R_shear']:.4f} R_sel={row['R_sel']:+.4f}+/-{row['R_sel_err']:.4f}",
            flush=True,
        )

    # Arm B1: Positive-R_sel co-sheared blends vs chance projections (S1-S4)
    print(f"\n[Burst 11 Stage 2] Arm B1: Positive-R_sel blend sims (n_pairs={n_blend_pairs}/stratum)...", flush=True)
    blend_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        for stype, seed_off in [("phys", 0), ("proj", 50)]:
            pref = f"pair_S{b}_{stype}"
            n_avail = len(b9_npz[f"{pref}_sep"])
            n_use = min(n_blend_pairs, n_avail)
            blend_tasks.append(
                {
                    "key": f"S{b}_{stype}",
                    "sep": b9_npz[f"{pref}_sep"][:n_use].astype(np.float64),
                    "fr": b9_npz[f"{pref}_fr"][:n_use].astype(np.float64),
                    "hlr1": b9_npz[f"{pref}_hlr1"][:n_use].astype(np.float64) * hlr_preselect_scale,
                    "hlr2": b9_npz[f"{pref}_hlr2"][:n_use].astype(np.float64) * hlr_preselect_scale,
                    "n1": b9_npz[f"{pref}_n1"][:n_use].astype(np.float64),
                    "n2": b9_npz[f"{pref}_n2"][:n_use].astype(np.float64),
                    "e1": b9_npz[f"{pref}_e1"][:n_use].astype(np.float64),
                    "e2": b9_npz[f"{pref}_e2"][:n_use].astype(np.float64),
                    "snr1": np.clip(b9_npz[f"{pref}_snr1"][:n_use].astype(np.float64), 10.0, 200.0),
                    "galaxy_model": "sersic",
                    "cuts": cuts_pos,
                    "seed": 21000 + 100 * b + seed_off,
                }
            )

    blend_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, res in ex.map(_run_blend_worker, blend_tasks):
            blend_results[k] = res
            print(
                f"  [Blend+Rsel] {k:8s}: iso R_sel={res['iso']['R_sel']:+.4f} "
                f"co dm_tot={100*res['dm_coshear']['dm_tot']:+.2f}% (sel={100*res['dm_coshear']['dm_sel']:+.2f}%) "
                f"prim dm_tot={100*res['dm_primary']['dm_tot']:+.2f}% (sel={100*res['dm_primary']['dm_sel']:+.2f}%)",
                flush=True,
            )

    # Combine with Burst 9/10 DR1 pair fractions into population-level Delta m_blend(S1..S4)
    pop_blend_summary: dict[str, Any] = {}
    for b in [1, 2, 3, 4]:
        sb = f"S{b}"
        pz_b = b9_s1["photoz_pair_decomp"]["by_tomo_bin"][sb]
        src_b = b9_s1["dr1_wide_vis25_census"]["by_bin"][sb]
        comb = combine_dr1_blend_selection_bias(
            f_unrec_gg=float(src_b["f_unrec_005_gg_w"]),
            f_unrec_gs=float(src_b["f_unrec_005_gs_w"]),
            f_phys=float(pz_b["f_phys_w"]),
            f_mid=float(pz_b["f_mid_w"]),
            f_proj=float(pz_b["f_proj_w"]),
            dm_coshear=blend_results[f"{sb}_phys"]["dm_coshear"],
            dm_primary=blend_results[f"{sb}_proj"]["dm_primary"],
            dm_gal_star=blend_results[f"{sb}_proj"]["dm_gal_star"],
            mid_phys_weight=0.5,
        )
        pop_blend_summary[sb] = comb
        print(
            f"  [Pop Blend+Rsel] {sb}: dm_tot={1e3*comb['pop_dr1_dm_tot']:+.2f}+/-{1e3*comb['pop_dr1_dm_tot_err']:.2f} "
            f"(dm_shear={1e3*comb['pop_dr1_dm_shear']:+.2f}, dm_sel={1e3*comb['pop_dr1_dm_sel']:+.2f}) x1e-3, "
            f"mitigation={100*comb['coshear_mitigation_tot']:.1f}%",
            flush=True,
        )

    # Arm B2: Positive-R_sel DR1 vs narcissus.population morphology prior shift (exact Burst 9/10 samples!)
    print(f"\n[Burst 11 Stage 2] Arm B2: Positive-R_sel morphology sims (n_gals={n_morph_gals}/bin)...", flush=True)
    morph_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        rng_m = np.random.default_rng(3100 + b)
        n_avail_narc = len(b9_npz[f"narc_S{b}_hlr"])
        n_avail_dr1 = len(b9_npz[f"dr1_S{b}_hlr"])
        i_n = np.arange(n_morph_gals) if n_morph_gals <= n_avail_narc else _draw_indices(rng_m, n_avail_narc, n_morph_gals)
        i_d = np.arange(n_morph_gals) if n_morph_gals <= n_avail_dr1 else _draw_indices(rng_m, n_avail_dr1, n_morph_gals)

        morph_tasks.append(
            {
                "key": f"S{b}",
                "h_narc": b9_npz[f"narc_S{b}_hlr"][i_n].astype(np.float64) * hlr_preselect_scale,
                "n_narc": b9_npz[f"narc_S{b}_n"][i_n].astype(np.float64),
                "e_narc": b9_npz[f"narc_S{b}_e"][i_n].astype(np.float64),
                "h_dr1": b9_npz[f"dr1_S{b}_hlr"][i_d].astype(np.float64) * hlr_preselect_scale,
                "n_dr1": b9_npz[f"dr1_S{b}_n"][i_d].astype(np.float64),
                "e_dr1": b9_npz[f"dr1_S{b}_e"][i_d].astype(np.float64),
                "snr": np.clip(b9_npz[f"dr1_S{b}_snr"][i_d].astype(np.float64), 10.0, 200.0),
                "cuts": cuts_pos,
                "seed": 31000 + b,
            }
        )

    morph_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for k, res in ex.map(_run_morph_worker, morph_tasks):
            morph_results[k] = res
            dm = res["dm_dr1_sersic_vs_narcissus"]
            print(
                f"  [Morph+Rsel] {k}: narc R_sel={res['narcissus_sersic']['R_sel']:+.4f}, "
                f"DR1 R_sel={res['dr1_sersic']['R_sel']:+.4f} | "
                f"dm_tot={1e3*dm['dm_tot']:+.2f}+/-{1e3*dm['dm_tot_err']:.2f} "
                f"(dm_sh={1e3*dm['dm_shear']:+.2f}+/-{1e3*dm['dm_shear_err']:.2f}, "
                f"dm_sel={1e3*dm['dm_sel']:+.2f}+/-{1e3*dm['dm_sel_err']:.2f}) x1e-3",
                flush=True,
            )

    out = {
        "blinding_statement": (
            "STRICTLY BLIND: pure 90-degree CRN GalSim image simulations driven by single-object "
            "MegaCam star colors, Euclid DR1 morphology/photo-z (ZERO Q1!), and pair distributions ONLY."
        ),
        "runtime_sec": float(time.time() - t0),
        "config": {
            "n_chrom_gals": n_chrom_gals,
            "n_blend_pairs": n_blend_pairs,
            "n_morph_gals": n_morph_gals,
            "hlr_preselect_scale": hlr_preselect_scale,
            "calibrated_cuts": asdict(cuts_pos),
        },
        "universal_chromatic_correction_fit": asdict(univ_corr_fit),
        "chromatic_psf_sims": chrom_results,
        "positive_rsel_calibration": rsel_cal,
        "positive_rsel_blend_sims": blend_results,
        "positive_rsel_pop_blend_summary": pop_blend_summary,
        "positive_rsel_morphology_sims": morph_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Burst 11 Stage 2] Done in {time.time()-t0:.1f}s -> wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
