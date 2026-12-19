#!/usr/bin/env python3
"""Curiosity Delta Burst 10 (Stage 2): 90-degree CRN GalSim simulations for:
  1. Full R_tot = R_shear + R_sel selection-response decomposition for co-sheared physical
     pairs vs chance projections and Euclid DR1 vs narcissus.population morphology;
  2. MegaCam r-band chromatic PSF (Kolmogorov lambda^-0.2 seeing + Maunakea DCR) bulge-disk
     color-gradient shear bias Delta m_colorgrad(S1..S4) driven by Stage 1 DR1 x UNIONS data.

STRICT HARD BLINDING WALL:
- Pure synthetic GalSim image simulations driven by single-object DR1 morphology, aperture
  colors, and pair separation/flux-ratio distributions ONLY.
- ZERO real-data galaxy-galaxy E-mode shear auto-spectra or cosmology.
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

from narcissus.euclid_dr1_selection_colorgrad import (
    SelectionCuts,
    combine_dr1_blend_selection_bias,
    simulate_color_gradient_shear_bias,
    simulate_morphology_selection_and_shear_bias,
    simulate_selection_and_shear_blend_response,
)

BURST9_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_euclid_dr1_morphology_and_pairs.json")
BURST9_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
BURST10_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_color_gradients.json")
BURST10_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_cg_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_selection_and_colorgrad_sims.json")


def _run_blend_sel_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_selection_and_shear_blend_response(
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
        shear_est=task["shear_est"],
        cuts=task["cuts"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _run_morph_sel_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_morphology_selection_and_shear_bias(
        task["h_narc"],
        task["n_narc"],
        task["e_narc"],
        task["h_dr1"],
        task["n_dr1"],
        task["e_dr1"],
        snr=task["snr"],
        shear_est=task["shear_est"],
        cuts=task["cuts"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _run_cg_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_color_gradient_shear_bias(
        task["hlr"],
        task["n_vis"],
        task["e_abs"],
        task["gr"],
        delta_gr_bd=task["delta_gr_bd"],
        star_gr_ref=task["star_gr_ref"],
        snr=task["snr"],
        shear_est=task["shear_est"],
        zenith_deg=task["zenith_deg"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def main() -> None:
    t0 = time.time()
    n_workers = min(16, os.cpu_count() or 8)
    n_blend_pairs = int(os.environ.get("DELTA10_N_BLEND_PAIRS", "1200"))
    n_morph_gals = int(os.environ.get("DELTA10_N_MORPH_GALS", "1500"))
    n_cg_gals = int(os.environ.get("DELTA10_N_CG_GALS", "1500"))

    with open(BURST9_S1_JSON) as f:
        b9_s1 = json.load(f)
    b9_npz = np.load(BURST9_S1_NPZ)

    with open(BURST10_S1_JSON) as f:
        b10_s1 = json.load(f)
    b10_npz = np.load(BURST10_S1_NPZ)

    star_gr_ref = float(b10_s1["star_point_source_null"].get("g_minus_r", {}).get("med_w", 0.65))
    cuts_unions = SelectionCuts(snr_min=10.0, t_ratio_min=0.50, e_max=0.80, detect_peak_snr_min=4.5)
    cuts_strict = SelectionCuts(snr_min=12.0, t_ratio_min=0.707, e_max=0.80, detect_peak_snr_min=5.0)

    print(
        f"[Burst 10 Stage 2] Launching on {n_workers} workers "
        f"(n_blend={n_blend_pairs}, n_morph={n_morph_gals}, n_cg={n_cg_gals}, star g-r={star_gr_ref:.3f})...",
        flush=True,
    )

    # 1. Blend selection-response tasks (S1-S4 phys & proj, plus S4 KSB & strict cuts)
    blend_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        for ptag, seed_off in [("phys", 100), ("proj", 200)]:
            pref = f"pair_S{b}_{ptag}"
            n_use = min(n_blend_pairs, len(b9_npz[f"{pref}_sep"]))
            blend_tasks.append(
                {
                    "key": f"S{b}_{ptag}_REGAUSS",
                    "sep": b9_npz[f"{pref}_sep"][:n_use],
                    "fr": b9_npz[f"{pref}_fr"][:n_use],
                    "hlr1": b9_npz[f"{pref}_hlr1"][:n_use],
                    "hlr2": b9_npz[f"{pref}_hlr2"][:n_use],
                    "n1": b9_npz[f"{pref}_n1"][:n_use],
                    "n2": b9_npz[f"{pref}_n2"][:n_use],
                    "e1": b9_npz[f"{pref}_e1"][:n_use],
                    "e2": b9_npz[f"{pref}_e2"][:n_use],
                    "snr1": b9_npz[f"{pref}_snr1"][:n_use],
                    "galaxy_model": "sersic",
                    "shear_est": "REGAUSS",
                    "cuts": cuts_unions,
                    "seed": 10100 + 10 * b + seed_off,
                }
            )
    for ptag, seed_off in [("phys", 300), ("proj", 400)]:
        pref = f"pair_S4_{ptag}"
        n_use = min(n_blend_pairs, len(b9_npz[f"{pref}_sep"]))
        blend_tasks.append(
            {
                "key": f"S4_{ptag}_KSB",
                "sep": b9_npz[f"{pref}_sep"][:n_use],
                "fr": b9_npz[f"{pref}_fr"][:n_use],
                "hlr1": b9_npz[f"{pref}_hlr1"][:n_use],
                "hlr2": b9_npz[f"{pref}_hlr2"][:n_use],
                "n1": b9_npz[f"{pref}_n1"][:n_use],
                "n2": b9_npz[f"{pref}_n2"][:n_use],
                "e1": b9_npz[f"{pref}_e1"][:n_use],
                "e2": b9_npz[f"{pref}_e2"][:n_use],
                "snr1": b9_npz[f"{pref}_snr1"][:n_use],
                "galaxy_model": "sersic",
                "shear_est": "KSB",
                "cuts": cuts_unions,
                "seed": 10400 + seed_off,
            }
        )
        blend_tasks.append(
            {
                "key": f"S4_{ptag}_REGAUSS_strict",
                "sep": b9_npz[f"{pref}_sep"][:n_use],
                "fr": b9_npz[f"{pref}_fr"][:n_use],
                "hlr1": b9_npz[f"{pref}_hlr1"][:n_use],
                "hlr2": b9_npz[f"{pref}_hlr2"][:n_use],
                "n1": b9_npz[f"{pref}_n1"][:n_use],
                "n2": b9_npz[f"{pref}_n2"][:n_use],
                "e1": b9_npz[f"{pref}_e1"][:n_use],
                "e2": b9_npz[f"{pref}_e2"][:n_use],
                "snr1": b9_npz[f"{pref}_snr1"][:n_use],
                "galaxy_model": "sersic",
                "shear_est": "REGAUSS",
                "cuts": cuts_strict,
                "seed": 10500 + seed_off,
            }
        )

    # 2. Morphology selection-response tasks (S1-S4 REGAUSS + S4 KSB + S4 strict)
    morph_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        n_use = min(n_morph_gals, len(b9_npz[f"dr1_S{b}_hlr"]), len(b9_npz[f"narc_S{b}_hlr"]))
        morph_tasks.append(
            {
                "key": f"S{b}_REGAUSS",
                "h_narc": b9_npz[f"narc_S{b}_hlr"][:n_use],
                "n_narc": b9_npz[f"narc_S{b}_n"][:n_use],
                "e_narc": b9_npz[f"narc_S{b}_e"][:n_use],
                "h_dr1": b9_npz[f"dr1_S{b}_hlr"][:n_use],
                "n_dr1": b9_npz[f"dr1_S{b}_n"][:n_use],
                "e_dr1": b9_npz[f"dr1_S{b}_e"][:n_use],
                "snr": b9_npz[f"dr1_S{b}_snr"][:n_use],
                "shear_est": "REGAUSS",
                "cuts": cuts_unions,
                "seed": 10600 + 10 * b,
            }
        )
    n_use4 = min(n_morph_gals, len(b9_npz["dr1_S4_hlr"]), len(b9_npz["narc_S4_hlr"]))
    morph_tasks.append(
        {
            "key": "S4_KSB",
            "h_narc": b9_npz["narc_S4_hlr"][:n_use4],
            "n_narc": b9_npz["narc_S4_n"][:n_use4],
            "e_narc": b9_npz["narc_S4_e"][:n_use4],
            "h_dr1": b9_npz["dr1_S4_hlr"][:n_use4],
            "n_dr1": b9_npz["dr1_S4_n"][:n_use4],
            "e_dr1": b9_npz["dr1_S4_e"][:n_use4],
            "snr": b9_npz["dr1_S4_snr"][:n_use4],
            "shear_est": "KSB",
            "cuts": cuts_unions,
            "seed": 10690,
        }
    )

    # 3. Color-gradient shear bias tasks (S1-S4 empirical_pop & empirical_internal + S4 KSB + S4 stress)
    cg_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        bl = f"S{b}"
        n_use = min(n_cg_gals, len(b10_npz[f"{bl}_hlr"]))
        dgr_pop = float(b10_s1["by_bin"][bl]["color_vs_bt_regression"]["g_minus_r"].get("delta_c_bulge_minus_disk", 0.45))
        dgr_int = float(b10_s1["by_bin"][bl]["aperture_dilution_calibration"].get("inferred_internal_delta_gr_bd", 0.30))
        if not np.isfinite(dgr_pop) or dgr_pop <= 0.0:
            dgr_pop = 0.45
        if not np.isfinite(dgr_int) or dgr_int <= 0.0:
            dgr_int = 0.30
        dgr_int = float(np.clip(dgr_int, 0.05, 1.2))
        dgr_pop = float(np.clip(dgr_pop, 0.05, 1.2))

        for tag, amp, s_off in [("pop", dgr_pop, 0), ("internal", dgr_int, 50)]:
            cg_tasks.append(
                {
                    "key": f"{bl}_{tag}_REGAUSS",
                    "hlr": b10_npz[f"{bl}_hlr"][:n_use],
                    "n_vis": b10_npz[f"{bl}_n_vis"][:n_use],
                    "e_abs": b10_npz[f"{bl}_e_abs"][:n_use],
                    "gr": b10_npz[f"{bl}_gr"][:n_use],
                    "snr": b10_npz[f"{bl}_snr"][:n_use],
                    "delta_gr_bd": amp,
                    "star_gr_ref": star_gr_ref,
                    "shear_est": "REGAUSS",
                    "zenith_deg": 35.0,
                    "seed": 10800 + 10 * b + s_off,
                }
            )
    # S4 KSB cross-check + S4 extreme stress test (delta_gr_bd = 0.80)
    n_cg4 = min(n_cg_gals, len(b10_npz["S4_hlr"]))
    dgr_pop4 = float(np.clip(b10_s1["by_bin"]["S4"]["color_vs_bt_regression"]["g_minus_r"].get("delta_c_bulge_minus_disk", 0.40), 0.05, 1.2))
    cg_tasks.append(
        {
            "key": "S4_pop_KSB",
            "hlr": b10_npz["S4_hlr"][:n_cg4],
            "n_vis": b10_npz["S4_n_vis"][:n_cg4],
            "e_abs": b10_npz["S4_e_abs"][:n_cg4],
            "gr": b10_npz["S4_gr"][:n_cg4],
            "snr": b10_npz["S4_snr"][:n_cg4],
            "delta_gr_bd": dgr_pop4,
            "star_gr_ref": star_gr_ref,
            "shear_est": "KSB",
            "zenith_deg": 35.0,
            "seed": 10910,
        }
    )
    cg_tasks.append(
        {
            "key": "S4_stress0p8_REGAUSS",
            "hlr": b10_npz["S4_hlr"][:n_cg4],
            "n_vis": b10_npz["S4_n_vis"][:n_cg4],
            "e_abs": b10_npz["S4_e_abs"][:n_cg4],
            "gr": b10_npz["S4_gr"][:n_cg4],
            "snr": b10_npz["S4_snr"][:n_cg4],
            "delta_gr_bd": 0.80,
            "star_gr_ref": star_gr_ref,
            "shear_est": "REGAUSS",
            "zenith_deg": 45.0,
            "seed": 10920,
        }
    )

    blend_results: dict[str, Any] = {}
    morph_results: dict[str, Any] = {}
    cg_results: dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs_b = [pool.submit(_run_blend_sel_worker, t) for t in blend_tasks]
        futs_m = [pool.submit(_run_morph_sel_worker, t) for t in morph_tasks]
        futs_c = [pool.submit(_run_cg_worker, t) for t in cg_tasks]

        for fut in futs_b:
            k, res = fut.result()
            blend_results[k] = res
            print(
                f"  [blend_sel {k}] iso(R_sh={res['iso']['R_shear']:.3f}, R_sel={res['iso']['R_sel']:+.4f}) | "
                f"co(dm_tot={res['dm_coshear']['dm_tot']:+.4f}, dm_sh={res['dm_coshear']['dm_shear']:+.4f}, dm_sel={res['dm_coshear']['dm_sel']:+.4f}) | "
                f"prim(dm_tot={res['dm_primary']['dm_tot']:+.4f}, dm_sh={res['dm_primary']['dm_shear']:+.4f}, dm_sel={res['dm_primary']['dm_sel']:+.4f})",
                flush=True,
            )

        for fut in futs_m:
            k, res = fut.result()
            morph_results[k] = res
            d = res["dm_dr1_sersic_vs_narcissus"]
            print(
                f"  [morph_sel {k}] narc(R_sel={res['narcissus_sersic']['R_sel']:+.4f}) vs dr1(R_sel={res['dr1_sersic']['R_sel']:+.4f}) | "
                f"dm_tot={d['dm_tot']:+.4f}+/-{d['dm_tot_err']:.4f} (sh={d['dm_shear']:+.4f}, sel={d['dm_sel']:+.4f})",
                flush=True,
            )

        for fut in futs_c:
            k, res = fut.result()
            cg_results[k] = res
            print(
                f"  [colorgrad {k}] d(g-r)_BD={res['delta_gr_bd_input']:.2f}: "
                f"dm_cg_see={1e3*res['dm_colorgrad_seeing']:+.3f}e-3, "
                f"dm_cg_dcr={1e3*res['dm_colorgrad_dcr_single']:+.3f}e-3, "
                f"dm_cg_coadd={1e3*res['dm_colorgrad_full_coadd']:+.3f}+/-{1e3*res['dm_colorgrad_full_coadd_err']:.3f}e-3, "
                f"dm_gal_star={1e3*res['dm_gal_star_color']:+.3f}e-3",
                flush=True,
            )

    # Propagate blend selection decomposition to population-level S1-S4 (DR1 Wide VIS<25)
    population_dm_blend_sel: dict[str, Any] = {}
    for b in [1, 2, 3, 4]:
        bl = f"S{b}"
        r_phys = blend_results[f"{bl}_phys_REGAUSS"]
        r_proj = blend_results[f"{bl}_proj_REGAUSS"]
        pz_b = b9_s1["photoz_pair_decomp"]["by_tomo_bin"][bl]
        src_b = b9_s1["dr1_wide_vis25_census"]["by_bin"][bl]
        population_dm_blend_sel[bl] = combine_dr1_blend_selection_bias(
            f_unrec_gg=src_b["f_unrec_005_gg_w"],
            f_unrec_gs=src_b["f_unrec_005_gs_w"],
            f_phys=pz_b["f_phys_w"],
            f_mid=pz_b["f_mid_w"],
            f_proj=pz_b["f_proj_w"],
            dm_coshear=r_phys["dm_coshear"],
            dm_primary=r_proj["dm_primary"],
            dm_gal_star=r_proj["dm_gal_star"],
            mid_phys_weight=0.5,
        )

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst10_selection_and_cg_sims.py",
            "blinding_guard": "STRICTLY_BLIND_MOCK_SIMS_ONLY",
            "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
            "n_blend_pairs": n_blend_pairs,
            "n_morph_gals": n_morph_gals,
            "n_cg_gals": n_cg_gals,
            "star_gr_ref": star_gr_ref,
            "elapsed_sec": float(time.time() - t0),
        },
        "blend_selection_sims": blend_results,
        "population_dm_blend_sel": population_dm_blend_sel,
        "morphology_selection_sims": morph_results,
        "color_gradient_sims": cg_results,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Burst 10 Stage 2] Wrote {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)
    for b in [1, 2, 3, 4]:
        p = population_dm_blend_sel[f"S{b}"]
        print(
            f"  POP S{b}: dm_tot={1e3*p['pop_dr1_dm_tot']:+.2f}+/-{1e3*p['pop_dr1_dm_tot_err']:.2f}e-3 "
            f"(dm_shear={1e3*p['pop_dr1_dm_shear']:+.2f}e-3, dm_sel={1e3*p['pop_dr1_dm_sel']:+.2f}e-3, "
            f"mitigation={100*p['coshear_mitigation_tot']:.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
