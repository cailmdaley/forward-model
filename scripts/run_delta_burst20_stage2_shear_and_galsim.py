#!/usr/bin/env python3
"""Curiosity Delta Burst 20 (Stage 2): UNIONS S1-S4 Shear Propagation & 5-Exposure
Multi-Epoch GalSim Verification (Coadd vs DCR-Shifted Coadd vs Joint Single-Epoch).

Strictly mock / synthetic GalSim + empirical star-derived tensors ONLY.
ZERO real UNIONS galaxy shear (`e1, e2`).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from narcissus.images.psf.multiepoch_dcr_aniso import (
    UNIONS_DC_BUDGET,
    UNIONS_DM_BUDGET,
    UNIONS_K_DCR_ARCSEC,
    UNIONS_STAR_GR_REF,
    UNIONS_TYPICAL_T_PSF,
    anisoplanatism_coadd_shear_impact,
    propagate_multiepoch_dcr_to_shear,
    simulate_multiepoch_dcr_coadd_vs_joint,
)

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_survey_and_dr1_aniso.json")
BURST12_SIMS_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_empirical_chrom_sims.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_shear_and_galsim.json")


def _load_s1_s4_bin_stats(s1_data: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Build S1-S4 bin color and shear-sensitivity parameters from Burst 11/12."""
    s_colors = s1_data["part_a_survey_wide_dcr"]["s1_s4_galaxy_colors_burst11"]
    b12_sens = {}
    if BURST12_SIMS_JSON.exists():
        with open(BURST12_SIMS_JSON) as f:
            b12 = json.load(f)
        b12_sens = b12.get("spatial_sensitivity", {}).get("bins", {})

    # Fallback realistic UNIONS S1-S4 T_PSF / T_gal ratios (increasing with redshift as galaxies shrink)
    default_t_ratio = {"S1": 0.72, "S2": 0.92, "S3": 1.08, "S4": 1.22}
    default_sens = {"S1": -0.80, "S2": -1.13, "S3": -1.25, "S4": -1.35}

    bin_stats: dict[str, dict[str, float]] = {}
    for b in ("S1", "S2", "S3", "S4"):
        c = s_colors.get(b, {"mean_gr": 0.60, "std_gr": 0.35})
        dm_dt = float(b12_sens.get(b, {}).get("dm_per_dt_over_t", default_sens[b]))
        # genshear (gs_0.4_smooth) uses a slightly tighter Gaussian weight than metacal (mcal_0.707),
        # giving ~6% larger PSF size sensitivity (consistent with River 1 Wave 10-12)
        bin_stats[b] = {
            "mean_gr": float(c["mean_gr"]),
            "std_gr": float(c["std_gr"]),
            "dm_per_dt_over_t_mcal": dm_dt,
            "dm_per_dt_over_t_gs": dm_dt * 1.06,
            "t_psf_over_t_gal": default_t_ratio[b],
            "t_psf_over_t_gal_gs": default_t_ratio[b] * 1.06,
        }
    return bin_stats


def main() -> None:
    t0 = time.time()
    print("[Burst 20 Stage 2] Loading Stage 1 empirical DCR & anisoplanatism results...", flush=True)
    with open(STAGE1_JSON) as f:
        s1 = json.load(f)

    bin_stats = _load_s1_s4_bin_stats(s1)
    g_dcr = s1["part_a_survey_wide_dcr"]["global_nexp_ge2"]
    dec_lo = s1["part_a_survey_wide_dcr"]["by_dec"].get("Dec<35", g_dcr)
    dec_hi = s1["part_a_survey_wide_dcr"]["by_dec"].get("Dec>=65", g_dcr)

    # Use directly measured single-exposure k_DCR (with fallback to Wave 12 0.01912)
    k_emp = abs(float(s1["part_b_euclid_dr1_empirical"]["direct_single_exp_dcr_vector"]["k_vec_arcsec_per_mag_tanz"]))
    if not np.isfinite(k_emp) or k_emp < 0.005:
        k_emp = UNIONS_K_DCR_ARCSEC

    # 1. Propagate multi-epoch DCR coadd broadening across survey regimes
    # Survey mean, Dec < 35 (worst-case low Dec), Dec >= 65 (high Dec), and 95th percentile sky cell
    p95_scale = float(g_dcr["p95_tr_sigma"]) / max(float(g_dcr["mean_tr_sigma"]), 1e-12)
    regimes = {
        "survey_mean": (g_dcr["mean_sigma_xx"], g_dcr["mean_sigma_yy"], g_dcr["mean_sigma_xy"]),
        "p95_high_dispersion_tile": (
            g_dcr["mean_sigma_xx"] * p95_scale,
            g_dcr["mean_sigma_yy"] * p95_scale,
            g_dcr["mean_sigma_xy"] * p95_scale,
        ),
        "dec_lt_35_worst": (dec_lo["mean_sigma_xx"], dec_lo["mean_sigma_yy"], dec_lo["mean_sigma_xy"]),
        "dec_ge_65_north": (dec_hi["mean_sigma_xx"], dec_hi["mean_sigma_yy"], dec_hi["mean_sigma_xy"]),
    }

    dcr_propagation: dict[str, Any] = {}
    for rname, (sxx, syy, sxy) in regimes.items():
        dcr_propagation[rname] = propagate_multiepoch_dcr_to_shear(
            sxx, syy, sxy, bin_stats=bin_stats, k_dcr=k_emp,
            star_gr_ref=UNIONS_STAR_GR_REF, t_psf=UNIONS_TYPICAL_T_PSF,
        )
        p = dcr_propagation[rname]
        print(
            f"  [DCR {rname}] Tr={p['trace_sigma_dcr']:.4f}: max |dm| mcal={p['max_abs_dm_metacal']*100:.4f}%, "
            f"gs={p['max_abs_dm_genshear']*100:.4f}%; max |dc| mcal={p['max_abs_dc_metacal']*1e4:.4f}e-4, "
            f"gs={p['max_abs_dc_genshear']*1e4:.4f}e-4 (pass={p['passes_all_unions_budgets']})",
            flush=True,
        )

    # 2. Propagate measured astrometric E/B-mode anisoplanatism to coadd PSF broadening & shear B-modes
    eb_aff = s1["part_b_euclid_dr1_empirical"]["astrometric_2pt_eb_modes"]["affine_subtracted"]
    eb_sh = s1["part_b_euclid_dr1_empirical"]["astrometric_2pt_eb_modes"]["shift_subtracted"]
    xi_e = np.asarray(eb_aff["xi_E_arcsec2"], dtype=np.float64)
    xi_b = np.asarray(eb_aff["xi_B_arcsec2"], dtype=np.float64)
    sigma_atmo_arcsec = float(eb_aff["sigma_atmo_axis_mas"]) / 1000.0
    sigma_shift_arcsec = float(eb_sh["sigma_atmo_axis_mas"]) / 1000.0

    aniso_n5 = anisoplanatism_coadd_shear_impact(
        xi_e, xi_b, sigma_atmo_axis_arcsec=sigma_atmo_arcsec, n_exp=5.0,
        t_psf_arcsec2=UNIONS_TYPICAL_T_PSF, t_gal_arcsec2=0.22,
    )
    aniso_n5_shift = anisoplanatism_coadd_shear_impact(
        np.asarray(eb_sh["xi_E_arcsec2"], dtype=np.float64),
        np.asarray(eb_sh["xi_B_arcsec2"], dtype=np.float64),
        sigma_atmo_axis_arcsec=sigma_shift_arcsec, n_exp=5.0,
        t_psf_arcsec2=UNIONS_TYPICAL_T_PSF, t_gal_arcsec2=0.22,
    )
    # Convert numpy arrays to lists for JSON
    for d in (aniso_n5, aniso_n5_shift):
        d["theta_arcmin"] = eb_aff["theta_arcmin"]
        d["xi_shear_total"] = np.asarray(d["xi_shear_total"]).tolist()
        d["delta_xi_b"] = np.asarray(d["delta_xi_b"]).tolist()

    # Cross-check against epoch-misregistration-not-the-b-mode (which found ~10 mas/axis -> rms 1.9e-4, C_BB ~ 2e-14, 0.1% of v2 B-mode)
    v2_bmode_rms = 2.0e-3  # from epoch-misregistration-not-the-b-mode fiber
    print(
        f"  [Aniso N=5, affine] sigma_atmo={sigma_atmo_arcsec*1000:.2f} mas/axis -> "
        f"Delta T/T={aniso_n5['delta_t_over_t_psf']*100:.4f}%, "
        f"c_rms={aniso_n5['additive_shear_rms_per_axis']*1e4:.3f}e-4, "
        f"max Delta xi_B={aniso_n5['max_delta_xi_b']:.3e}",
        flush=True,
    )

    # 3. Synthetic 5-exposure multi-epoch GalSim verification (coadd_naive vs coadd_dcr_shifted vs joint_single_epoch)
    print("  Running paired-CRN 5-exposure GalSim verification suite...", flush=True)
    # Construct 3 realistic 5-exposure (vx, vy) configurations matching UNIONS survey median, p95, and extreme wide-HA stress
    tr_med = max(float(g_dcr["median_tr_sigma"]), 0.02)
    tr_p95 = max(float(g_dcr["p95_tr_sigma"]), 0.15)
    # Match E-W / N-S anisotropy ratio of UNIONS
    frac_x = float(g_dcr["mean_sigma_xx"]) / max(float(g_dcr["mean_tr_sigma"]), 1e-12)
    frac_y = 1.0 - frac_x

    def _make_5exp_pattern(tr_target: float, fx: float, fy: float) -> tuple[np.ndarray, np.ndarray]:
        # 5 symmetric points with population variance = 1: [-sqrt(2), -sqrt(0.5), 0, +sqrt(0.5), +sqrt(2)] -> mean(x^2) = (2+0.5+0+0.5+2)/5 = 1.0
        base_x = np.array([-np.sqrt(2.0), -np.sqrt(0.5), 0.0, np.sqrt(0.5), np.sqrt(2.0)])
        base_y = np.array([np.sqrt(0.5), -np.sqrt(2.0), 0.0, np.sqrt(2.0), -np.sqrt(0.5)])
        return base_x * np.sqrt(tr_target * fx), -0.6 + base_y * np.sqrt(tr_target * fy)

    galsim_scenarios = [
        ("unions_median_S4_blue", tr_med, frac_x, frac_y, -0.80, 0.32),
        ("unions_p95_S4_blue", tr_p95, frac_x, frac_y, -0.80, 0.32),
        ("extreme_stress_tr1p0_blue", 1.00, 0.80, 0.20, -1.10, 0.32),
    ]
    galsim_results: dict[str, Any] = {}
    for sname, tr_t, fx, fy, dgr, hlr in galsim_scenarios:
        vx_e, vy_e = _make_5exp_pattern(tr_t, fx, fy)
        res_gs = simulate_multiepoch_dcr_coadd_vs_joint(
            tanz_sinq_epochs=vx_e,
            tanz_cosq_epochs=vy_e,
            delta_gr=dgr,
            k_dcr=k_emp,
            psf_fwhm_arcsec=0.65,
            gal_hlr_arcsec=hlr,
            n_pairs=120,
            seed=20261217,
        )
        galsim_results[sname] = res_gs
        nv = res_gs["modes"]["coadd_naive"]
        jt = res_gs["modes"]["joint_single_epoch"]
        print(
            f"  [GalSim {sname}] naive: dm={nv['delta_m_vs_dcr_shifted']*100:+.4f}+/-{nv['delta_m_err']*100:.4f}%, "
            f"dc1={nv['delta_c1_vs_dcr_shifted']*1e4:+.4f}+/-{nv['delta_c1_err']*1e4:.4f}e-4 | "
            f"joint: dm={jt['delta_m_vs_dcr_shifted']*100:+.5f}%, dc1={jt['delta_c1_vs_dcr_shifted']*1e4:+.5f}e-4",
            flush=True,
        )

    out = {
        "meta": {
            "burst": "delta_burst20_stage2",
            "k_dcr_used_arcsec_per_mag_tanz": k_emp,
            "star_gr_ref": UNIONS_STAR_GR_REF,
            "t_psf_arcsec2": UNIONS_TYPICAL_T_PSF,
            "unions_dm_budget": UNIONS_DM_BUDGET,
            "unions_dc_budget": UNIONS_DC_BUDGET,
            "blinding_wall": "SYNTHETIC_GALSIM_AND_MOCK_PROPAGATION_ONLY_ZERO_REAL_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "s1_s4_bin_stats": bin_stats,
        "multiepoch_dcr_shear_propagation": dcr_propagation,
        "anisoplanatism_shear_propagation": {
            "n_exp_5_affine": aniso_n5,
            "n_exp_5_shift": aniso_n5_shift,
            "v2_bmode_rms_reference": v2_bmode_rms,
            "fraction_of_v2_bmode_power_affine": float((aniso_n5["additive_shear_rms_per_axis"] / v2_bmode_rms) ** 2),
        },
        "galsim_5exp_coadd_vs_joint": galsim_results,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 20 Stage 2] Saved {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
