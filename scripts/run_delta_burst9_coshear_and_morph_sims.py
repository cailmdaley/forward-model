#!/usr/bin/env python3
"""Curiosity Delta Burst 9 (Stage 2): narcissus 90-degree CRN GalSim image simulations for
co-sheared physical pairs vs differentially-sheared chance projections, and Euclid DR1
bulge+disk/Sersic morphology Delta m_morph vs narcissus.population.

STRICT HARD BLINDING WALL:
- Pure synthetic GalSim image simulations driven by single-object DR1 morphology and pair
  separation/flux-ratio distributions ONLY.
- ZERO real-data galaxy-galaxy E-mode shear auto-spectra or cosmology.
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

from narcissus.euclid_dr1_morphology import (
    combine_dr1_blend_bias,
    simulate_coshear_blend_response,
    simulate_morphology_shear_bias,
)

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_euclid_dr1_morphology_and_pairs.json")
STAGE1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_coshear_and_morph_sims.json")


def _run_blend_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_coshear_blend_response(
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
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def _run_morph_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    res = simulate_morphology_shear_bias(
        task["h_narc"],
        task["n_narc"],
        task["e_narc"],
        task["h_dr1"],
        task["n_dr1"],
        task["e_dr1"],
        snr=task["snr"],
        shear_est=task["shear_est"],
        seed=task["seed"],
    )
    return task["key"], asdict(res)


def main() -> None:
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    n_blend_pairs = int(os.environ.get("DELTA9_N_BLEND_PAIRS", "1000"))
    n_morph_gals = int(os.environ.get("DELTA9_N_MORPH_GALS", "1500"))

    with open(STAGE1_JSON) as f:
        s1 = json.load(f)
    npz = np.load(STAGE1_NPZ)

    print(
        f"[Burst 9 Stage 2] Launching GalSim 90-deg CRN sims on {n_workers} workers "
        f"(n_blend_pairs={n_blend_pairs}/stratum, n_morph_gals={n_morph_gals}/bin)...",
        flush=True,
    )

    # 1. Co-sheared physical pair vs chance-projection response tasks (S1-S4)
    # Run BOTH on physical-pair empirical kinematics AND on projection empirical kinematics,
    # plus a bulge+disk check on S4 to test blend x morphology interaction!
    blend_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        for ptag, seed_off in [("phys", 100), ("proj", 200)]:
            pref = f"pair_S{b}_{ptag}"
            n_avail = len(npz[f"{pref}_sep"])
            n_use = min(n_blend_pairs, n_avail)
            blend_tasks.append(
                {
                    "key": f"S{b}_{ptag}_sersic_REGAUSS",
                    "sep": npz[f"{pref}_sep"][:n_use],
                    "fr": npz[f"{pref}_fr"][:n_use],
                    "hlr1": npz[f"{pref}_hlr1"][:n_use],
                    "hlr2": npz[f"{pref}_hlr2"][:n_use],
                    "n1": npz[f"{pref}_n1"][:n_use],
                    "n2": npz[f"{pref}_n2"][:n_use],
                    "e1": npz[f"{pref}_e1"][:n_use],
                    "e2": npz[f"{pref}_e2"][:n_use],
                    "snr1": npz[f"{pref}_snr1"][:n_use],
                    "galaxy_model": "sersic",
                    "shear_est": "REGAUSS",
                    "seed": 9100 + 10 * b + seed_off,
                }
            )
    # Extra cross-check: KSB estimator on S4 physical + projection pairs, and bulge_disk on S4
    for ptag, seed_off in [("phys", 300), ("proj", 400)]:
        pref = f"pair_S4_{ptag}"
        n_use = min(n_blend_pairs, len(npz[f"{pref}_sep"]))
        blend_tasks.append(
            {
                "key": f"S4_{ptag}_sersic_KSB",
                "sep": npz[f"{pref}_sep"][:n_use],
                "fr": npz[f"{pref}_fr"][:n_use],
                "hlr1": npz[f"{pref}_hlr1"][:n_use],
                "hlr2": npz[f"{pref}_hlr2"][:n_use],
                "n1": npz[f"{pref}_n1"][:n_use],
                "n2": npz[f"{pref}_n2"][:n_use],
                "e1": npz[f"{pref}_e1"][:n_use],
                "e2": npz[f"{pref}_e2"][:n_use],
                "snr1": npz[f"{pref}_snr1"][:n_use],
                "galaxy_model": "sersic",
                "shear_est": "KSB",
                "seed": 9400 + seed_off,
            }
        )
        blend_tasks.append(
            {
                "key": f"S4_{ptag}_bulgedisk_REGAUSS",
                "sep": npz[f"{pref}_sep"][:n_use],
                "fr": npz[f"{pref}_fr"][:n_use],
                "hlr1": npz[f"{pref}_hlr1"][:n_use],
                "hlr2": npz[f"{pref}_hlr2"][:n_use],
                "n1": npz[f"{pref}_n1"][:n_use],
                "n2": npz[f"{pref}_n2"][:n_use],
                "e1": npz[f"{pref}_e1"][:n_use],
                "e2": npz[f"{pref}_e2"][:n_use],
                "snr1": npz[f"{pref}_snr1"][:n_use],
                "galaxy_model": "bulge_disk",
                "shear_est": "REGAUSS",
                "seed": 9500 + seed_off,
            }
        )

    # 2. Morphology shear bias tasks: S1-S4 under both REGAUSS and KSB
    morph_tasks: list[dict[str, Any]] = []
    for b in [1, 2, 3, 4]:
        for est, seed_off in [("REGAUSS", 0), ("KSB", 50)]:
            n_use = min(n_morph_gals, len(npz[f"dr1_S{b}_hlr"]), len(npz[f"narc_S{b}_hlr"]))
            morph_tasks.append(
                {
                    "key": f"S{b}_{est}",
                    "h_narc": npz[f"narc_S{b}_hlr"][:n_use],
                    "n_narc": npz[f"narc_S{b}_n"][:n_use],
                    "e_narc": npz[f"narc_S{b}_e"][:n_use],
                    "h_dr1": npz[f"dr1_S{b}_hlr"][:n_use],
                    "n_dr1": npz[f"dr1_S{b}_n"][:n_use],
                    "e_dr1": npz[f"dr1_S{b}_e"][:n_use],
                    "snr": npz[f"dr1_S{b}_snr"][:n_use],
                    "shear_est": est,
                    "seed": 9600 + 10 * b + seed_off,
                }
            )

    blend_results: dict[str, Any] = {}
    morph_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs_b = [pool.submit(_run_blend_worker, t) for t in blend_tasks]
        futs_m = [pool.submit(_run_morph_worker, t) for t in morph_tasks]
        for fut in futs_b:
            k, res = fut.result()
            blend_results[k] = res
            print(
                f"  [blend {k}] n={res['n_pairs_measured']}/{res['n_pairs_requested']} "
                f"dm_co={res['delta_m_coshear']:+.4f}, dm_prim={res['delta_m_primary']:+.4f}, "
                f"dm_rw={res['delta_m_resp_weighted']:+.4f}, R_comp={res['R_companion']:+.4f}, "
                f"R_pos={res['R_pos_inferred']:+.4f}",
                flush=True,
            )
        for fut in futs_m:
            k, res = fut.result()
            morph_results[k] = res
            print(
                f"  [morph {k}] n={res['n_measured']}/{res['n_requested']} "
                f"dm(DR1_ser-narc)={res['dm_dr1_sersic_vs_narcissus']:+.4f}+/-{res['dm_dr1_sersic_vs_narcissus_err']:.4f}, "
                f"dm(DR1_bd-narc)={res['dm_dr1_bd_vs_narcissus']:+.4f}+/-{res['dm_dr1_bd_vs_narcissus_err']:.4f}, "
                f"dm(DR1_bdk-narc)={res['dm_dr1_bdk_vs_narcissus']:+.4f}+/-{res['dm_dr1_bdk_vs_narcissus_err']:.4f}",
                flush=True,
            )

    # 3. Combine per-bin per-blend responses with 100% Euclid DR1 blend fractions & photo-z splits!
    # Use:
    #   (a) Primary: untruncated DR1 Wide North (VIS < 25.0, 46.1 deg^2) f_unrec(S1..S4)
    #   (b) Sensitivity: DR1 north_h225 (H < 22.5, 183.9 deg^2) f_unrec(S1..S4)
    # Use physical-pair kinematics for dm_coshear and projection kinematics for dm_primary / dm_resp_weighted!
    population_dm_blend: dict[str, dict[str, Any]] = {"dr1_wide_vis25": {}, "dr1_north_h225": {}}
    for b in [1, 2, 3, 4]:
        bl = f"S{b}"
        r_phys = blend_results[f"{bl}_phys_sersic_REGAUSS"]
        r_proj = blend_results[f"{bl}_proj_sersic_REGAUSS"]
        pz_b = s1["photoz_pair_decomp"]["by_tomo_bin"][bl]
        f_phys = pz_b["f_phys_w"]
        f_mid = pz_b["f_mid_w"]
        f_proj = pz_b["f_proj_w"]

        for catalog_key, src_dict in [
            ("dr1_wide_vis25", s1["dr1_wide_vis25_census"]["by_bin"][bl]),
            ("dr1_north_h225", s1["dr1_north_h225_f_unrec"][bl]),
        ]:
            population_dm_blend[catalog_key][bl] = combine_dr1_blend_bias(
                f_unrec_gg=src_dict["f_unrec_005_gg_w"],
                f_unrec_gs=src_dict["f_unrec_005_gs_w"],
                f_phys=f_phys,
                f_mid=f_mid,
                f_proj=f_proj,
                dm_coshear=r_phys["delta_m_coshear"],
                dm_primary=r_proj["delta_m_primary"],
                dm_resp_weighted=r_proj["delta_m_resp_weighted"],
                dm_gal_star=r_proj["delta_m_gal_star"],
                dm_coshear_err=r_phys["delta_m_coshear_err"],
                dm_primary_err=r_proj["delta_m_primary_err"],
                dm_resp_weighted_err=r_proj["delta_m_resp_weighted_err"],
                dm_gal_star_err=r_proj["delta_m_gal_star_err"],
                mid_phys_weight=0.5,
            )

    payload = {
        "metadata": {
            "script": "scripts/run_delta_burst9_coshear_and_morph_sims.py",
            "blinding_guard": "STRICTLY_BLIND_MOCK_SIMS_ONLY",
            "euclid_release": "EUCLID_DR1_ONLY_NO_Q1",
            "n_blend_pairs_per_stratum": n_blend_pairs,
            "n_morph_gals_per_bin": n_morph_gals,
            "elapsed_sec": float(time.time() - t0),
        },
        "blend_response_sims": blend_results,
        "population_dm_blend": population_dm_blend,
        "morphology_bias_sims": morph_results,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Burst 9 Stage 2] Wrote {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)
    for b in [1, 2, 3, 4]:
        p = population_dm_blend["dr1_wide_vis25"][f"S{b}"]
        print(
            f"  DR1 VIS<25 S{b}: naive_proj={1e3*p['dm_naive_proj']:+.1f}e-3 -> "
            f"DR1_weighted(prim)={1e3*p['dm_dr1_primary']:+.1f}e-3 "
            f"[bracket {1e3*p['dm_dr1_mid_as_proj']:+.1f}..{1e3*p['dm_dr1_mid_as_phys']:+.1f}], "
            f"resp_weighted={1e3*p['dm_dr1_resp_weighted']:+.1f}e-3, "
            f"mitigation={100*p['coshear_mitigation_fraction']:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
