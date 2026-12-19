#!/usr/bin/env python3
"""Curiosity Delta Burst 19 (Stage 2): Synthetic GalSim/HSM Faint-Star Forensics,
4-Mechanism Decomposition of the +2.3% Faint-Star Anomaly, and Mock S1-S4 Shear Propagation.

Reads Stage 1 real-data measurements (burst19_megacam_bfe_cti_faint.json), runs controlled
GalSim HSM faint-star injection sims across S/N = 20..500 (pure noise/centroiding, local sky
over-subtraction, and MegaCam star-selection Eddington truncation), decomposes the faint-end
(T_model - T_star)/T_model residual, and propagates surviving BFE + CTI + faint-flux PSF
residuals to mock S1-S4 metacal & genshear shear biases (Delta m, Delta c_1, Delta xi_+/xi_+).

STRICT HARD BLINDING WALL:
- Strictly synthetic GalSim mocks + Stage 1 star-only measurements.
- ZERO real UNIONS galaxy shear (e1, e2), ZERO unblinded cosmology, ZERO Euclid Q1.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import galsim
import numpy as np

from narcissus.images.psf.bfe_cti_faint import (
    MEGACAM_PIX_SCALE,
    UNIONS_DC_BUDGET,
    UNIONS_DM_BUDGET,
    decompose_faint_star_anomaly,
    propagate_bfe_cti_faint_to_shear,
    simulate_faint_star_hsm_suite,
)

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst19_megacam_bfe_cti_faint.json")
BURST12_S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_empirical_chrom_sims.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst19_hsm_sims_and_shear.json")


def _calibrate_mock_s1_s4_sensitivity(seed: int = 1909) -> dict[str, dict[str, float]]:
    """Direct GalSim 90-deg CRN paired-seed calibration of dm/(dT_PSF/T) and dc1/de1_PSF
    for S1-S4 mock galaxies under HSM/metacal-like deconvolution and Gaussian-weighted
    (genshear-like) moments. Strictly synthetic mocks!"""
    # Representative S1-S4 galaxy half-light radii (arcsec) matching UNIONS v2 <T_PSF/T_gal>
    bin_hlr = {"S1": 0.44, "S2": 0.36, "S3": 0.31, "S4": 0.27}
    psf_fwhm = 0.70
    psf_true = galsim.Moffat(beta=3.5, fwhm=psf_fwhm)
    # Perturbed model PSFs: +1% size error, and +0.005 e1 error
    dt_inj = 0.01
    de1_inj = 0.005
    psf_dt = galsim.Moffat(beta=3.5, fwhm=psf_fwhm * np.sqrt(1.0 + dt_inj))
    psf_de1 = galsim.Moffat(beta=3.5, fwhm=psf_fwhm).shear(g1=de1_inj, g2=0.0)

    rng = np.random.default_rng(seed)
    n_pairs = 60
    g_true = 0.02
    out: dict[str, dict[str, float]] = {}

    for bname, hlr in bin_hlr.items():
        # Draw 90-deg shape-noise-cancelled galaxy pairs convolved with psf_true,
        # measure deconvolved Regauss (metacal-like) and HSM-ratio (genshear-like) shear
        # under psf_true, psf_dt, and psf_de1.
        e_int = rng.normal(0.0, 0.22, size=(n_pairs, 2))
        e_mag = np.hypot(e_int[:, 0], e_int[:, 1])
        clip = np.minimum(1.0, 0.5 / np.maximum(e_mag, 1e-6))
        e_int *= clip[:, None]

        # Measure true PSF and model PSF moments
        p_true_im = psf_true.drawImage(nx=33, ny=33, scale=MEGACAM_PIX_SCALE)
        p_dt_im = psf_dt.drawImage(nx=33, ny=33, scale=MEGACAM_PIX_SCALE)
        p_de1_im = psf_de1.drawImage(nx=33, ny=33, scale=MEGACAM_PIX_SCALE)
        t_psf = 2.0 * (galsim.hsm.FindAdaptiveMom(p_true_im).moments_sigma * MEGACAM_PIX_SCALE) ** 2

        g1_base_mcal, g1_dt_mcal, g1_de1_mcal = [], [], []
        g1_base_gs, g1_dt_gs, g1_de1_gs = [], [], []
        t_gal_list = []

        for k in range(n_pairs):
            e1k, e2k = float(e_int[k, 0]), float(e_int[k, 1])
            for sign in (1.0, -1.0):
                gal = galsim.Exponential(half_light_radius=hlr).shear(g1=sign * e1k, g2=sign * e2k).shear(
                    g1=g_true, g2=0.0
                )
                obs_im = galsim.Convolve(gal, psf_true).drawImage(nx=45, ny=45, scale=MEGACAM_PIX_SCALE)
                m_obs = galsim.hsm.FindAdaptiveMom(obs_im)
                t_obs = 2.0 * (m_obs.moments_sigma * MEGACAM_PIX_SCALE) ** 2
                t_gal_list.append(max(t_obs - t_psf, 0.05))

                # Metacal-like: Regauss PSF deconvolution
                r0 = galsim.hsm.EstimateShear(obs_im, p_true_im, shear_est="REGAUSS", strict=False)
                rdt = galsim.hsm.EstimateShear(obs_im, p_dt_im, shear_est="REGAUSS", strict=False)
                rde = galsim.hsm.EstimateShear(obs_im, p_de1_im, shear_est="REGAUSS", strict=False)
                if r0.moments_status == 0 and rdt.moments_status == 0 and rde.moments_status == 0:
                    g1_base_mcal.append(0.5 * r0.corrected_e1)
                    g1_dt_mcal.append(0.5 * rdt.corrected_e1)
                    g1_de1_mcal.append(0.5 * rde.corrected_e1)

                # Genshear-like: KSB/linear-moment deconvolution (e_obs - R_psf e_psf) / (1 - T_psf/T_obs)
                m_pdt = galsim.hsm.FindAdaptiveMom(p_dt_im)
                m_pde = galsim.hsm.FindAdaptiveMom(p_de1_im)
                t_pdt = 2.0 * (m_pdt.moments_sigma * MEGACAM_PIX_SCALE) ** 2
                e1_obs = m_obs.observed_shape.g1
                g1_base_gs.append(e1_obs / max(1.0 - t_psf / t_obs, 0.1))
                g1_dt_gs.append(e1_obs / max(1.0 - t_pdt / t_obs, 0.1))
                g1_de1_gs.append((e1_obs - (t_psf / t_obs) * m_pde.observed_shape.g1) / max(1.0 - t_psf / t_obs, 0.1))

        # Multiplicative sensitivity dm / (dT_PSF/T) and additive sensitivity dc1 / de1_PSF
        m0_mc = np.mean(g1_base_mcal)
        dm_mc = (np.mean(g1_dt_mcal) - m0_mc) / m0_mc
        dc1_mc = np.mean(g1_de1_mcal) - m0_mc

        m0_gs = np.mean(g1_base_gs)
        dm_gs = (np.mean(g1_dt_gs) - m0_gs) / m0_gs
        dc1_gs = np.mean(g1_de1_gs) - m0_gs

        t_ratio = float(t_psf / np.mean(t_gal_list))
        out[bname] = {
            "t_psf_over_t_gal": t_ratio,
            "dm_per_dt_metacal": float(dm_mc / dt_inj),
            "dm_per_dt_genshear": float(dm_gs / dt_inj),
            "dc1_per_de1_metacal": float(dc1_mc / de1_inj),
            "dc1_per_de1_genshear": float(dc1_gs / de1_inj),
        }
    return out


def main() -> None:
    t0 = time.time()
    print("[Burst 19 Stage 2] Loading Stage 1 real-data measurements...", flush=True)
    with open(STAGE1_JSON) as f:
        s1 = json.load(f)

    # ---- 1. Synthetic GalSim HSM faint-star injection suite ----
    snr_grid = [20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 90.0, 110.0, 150.0, 200.0, 300.0, 500.0]
    print(f"[Burst 19 Stage 2] Running GalSim HSM faint-star suite across {len(snr_grid)} S/N bins...", flush=True)

    arm_pure_noise = simulate_faint_star_hsm_suite(
        snr_grid, psf_fwhm_arcsec=0.70, moffat_beta=3.5, n_realizations=600, sky_pedestal_sigma=0.0, seed=1901
    )
    arm_sky_m02 = simulate_faint_star_hsm_suite(
        snr_grid, psf_fwhm_arcsec=0.70, moffat_beta=3.5, n_realizations=400, sky_pedestal_sigma=-0.02, seed=1902
    )
    arm_sky_m05 = simulate_faint_star_hsm_suite(
        snr_grid, psf_fwhm_arcsec=0.70, moffat_beta=3.5, n_realizations=400, sky_pedestal_sigma=-0.05, seed=1903
    )
    arm_sky_m10 = simulate_faint_star_hsm_suite(
        snr_grid, psf_fwhm_arcsec=0.70, moffat_beta=3.5, n_realizations=400, sky_pedestal_sigma=-0.10, seed=1904
    )
    arm_edd_06 = simulate_faint_star_hsm_suite(
        snr_grid, psf_fwhm_arcsec=0.70, moffat_beta=3.5, n_realizations=500, upper_size_cut_frac=0.06, seed=1905
    )
    arm_edd_10 = simulate_faint_star_hsm_suite(
        snr_grid, psf_fwhm_arcsec=0.70, moffat_beta=3.5, n_realizations=500, upper_size_cut_frac=0.10, seed=1906
    )

    # Seeing sensitivity of pure HSM noise bias at S/N = [40, 60, 100, 200]
    arm_sharp = simulate_faint_star_hsm_suite(
        [40.0, 60.0, 100.0, 200.0], psf_fwhm_arcsec=0.55, moffat_beta=3.5, n_realizations=400, seed=1907
    )
    arm_broad = simulate_faint_star_hsm_suite(
        [40.0, 60.0, 100.0, 200.0], psf_fwhm_arcsec=0.85, moffat_beta=3.5, n_realizations=400, seed=1908
    )
    print(f"  GalSim HSM suite complete in {time.time() - t0:.1f}s", flush=True)

    # ---- 2. Quantitative 4-mechanism decomposition of the faint-star anomaly at r ~ 21.8-22.0 ----
    mag_prof = s1["faint_star_anomaly"]["mag_profile_20bin"]
    snr_prof = s1["faint_star_anomaly"]["snr_profile_14bin"]
    dr1_prof = s1["faint_star_anomaly"]["euclid_dr1_selection_profile"]

    # Reference bright bin (r = 18.4-19.0, S/N > 250) vs faintest bin (r = 21.8-22.0, S/N ~ 60-75)
    faint_bin = mag_prof[-1]  # 21.8-22.0
    bright_bins = [b for b in mag_prof if 18.4 <= b["mag_mid"] <= 19.2]
    ref_raw = float(np.mean([b["model_minus_star_raw"] for b in bright_bins]))
    ref_cc = float(np.mean([b["model_minus_star_color_ctrl"] for b in bright_bins]))
    ref_dr4 = float(np.mean([b["drho4_color_ctrl"] for b in bright_bins]))

    obs_raw_faint = float(faint_bin["model_minus_star_raw"] - ref_raw)
    obs_cc_faint = float(faint_bin["model_minus_star_color_ctrl"] - ref_cc)
    color_shift_contrib = obs_raw_faint - obs_cc_faint
    faint_snr = float(faint_bin["snr_mean"])
    obs_dr4_shift = float(faint_bin["drho4_color_ctrl"] - ref_dr4)

    # (a) HSM noise + centroiding bias at matched S/N (interpolated from arm_pure_noise)
    sim_snrs = np.array([r.snr_input for r in arm_pure_noise])
    sim_noise_dt = np.array([r.dt_over_t_mean for r in arm_pure_noise])
    sim_noise_r4 = np.array([r.drho4_mean for r in arm_pure_noise])
    hsm_noise_at_faint = float(np.interp(faint_snr, sim_snrs, sim_noise_dt))
    hsm_noise_r4_at_faint = float(np.interp(faint_snr, sim_snrs, sim_noise_r4))

    # (b) Sky over-subtraction sensitivity d(dt)/d(pedestal) and d(drho4)/d(pedestal) at matched S/N
    sim_m05_dt = np.array([r.dt_over_t_mean for r in arm_sky_m05])
    sim_m05_r4 = np.array([r.drho4_mean for r in arm_sky_m05])
    dt_per_neg_sigma = float(np.interp(faint_snr, sim_snrs, sim_m05_dt - sim_noise_dt) / 0.05)
    dr4_per_neg_sigma = float(np.interp(faint_snr, sim_snrs, sim_m05_r4 - sim_noise_r4) / 0.05)

    # Infer sky pedestal from observed drho4 shift (above pure noise)
    dr4_excess = obs_dr4_shift - hsm_noise_r4_at_faint
    if abs(dr4_per_neg_sigma) > 1e-6:
        inferred_neg_sky_sigma = float(max(0.0, dr4_excess / dr4_per_neg_sigma))
    else:
        inferred_neg_sky_sigma = 0.0
    # Cap sky contribution if drho4 doesn't support it
    sky_bias_from_dr4 = float(inferred_neg_sky_sigma * dt_per_neg_sigma)

    # (c) Empirical MegaCam star-selection Eddington bias from Euclid DR1 pure stars (21.75-22.0)
    dr1_faint = [b for b in dr1_prof if 21.5 <= b["mag_lo"] < 22.0]
    dr1_bright = [b for b in dr1_prof if 18.5 <= b["mag_lo"] < 19.5]
    edd_fwhm2_faint = float(np.nanmean([b["eddington_bias_fwhm2"] for b in dr1_faint]))
    edd_fwhm2_bright = float(np.nanmean([b["eddington_bias_fwhm2"] for b in dr1_bright]))
    edd_frad2_faint = float(np.nanmean([b["eddington_bias_frad2"] for b in dr1_faint]))
    edd_frad2_bright = float(np.nanmean([b["eddington_bias_frad2"] for b in dr1_bright]))
    edd_bias_empirical = float(edd_fwhm2_faint - edd_fwhm2_bright)
    edd_bias_frad2_empirical = float(edd_frad2_faint - edd_frad2_bright)

    # (d) Linear-in-flux BFE extrapolation from bright reference (r_ref=18.8) to faint (r=21.9)
    # flux19 = 10^{-0.4 * (r - 19.0)}
    bfe_slope_flux19 = float(s1["bfe"]["global_flux19_18_21"]["dt_rel"]["slope"])
    bfe_slope_flux19_se = float(s1["bfe"]["global_flux19_18_21"]["dt_rel"]["se"])
    f19_ref = 10.0 ** (-0.4 * (18.8 - 19.0))
    f19_faint = 10.0 ** (-0.4 * (21.9 - 19.0))
    # Since dt_rel = (T_star - T_psf)/T_psf increases with flux (bfe_slope_flux19 > 0),
    # (T_model - T_star)/T_model increases as flux falls: +bfe_slope_flux19 * (f19_ref - f19_faint)
    bfe_extrap_faint = float(bfe_slope_flux19 * (f19_ref - f19_faint))

    # Run 4-mechanism decomposition on the color-controlled faint excess
    # Use FLUX_RADIUS^2 (half-light radius squared) as the primary empirical Eddington bias
    # estimator because it closely tracks adaptive-moment T (unlike noisy peak-threshold FWHM_IMAGE^2).
    decomp_cc = decompose_faint_star_anomaly(
        obs_cc_faint,
        eddington_selection_bias=edd_bias_frad2_empirical,
        hsm_noise_bias=hsm_noise_at_faint,
        sky_oversubtraction_bias=sky_bias_from_dr4,
        bfe_extrapolation_bias=bfe_extrap_faint,
    )

    # ---- 3. Mock S1-S4 Shear Propagation (metacal vs genshear) ----
    print("[Burst 19 Stage 2] Calibrating mock S1-S4 metacal vs genshear sensitivities...", flush=True)
    sens_mock = _calibrate_mock_s1_s4_sensitivity(seed=1909)
    t_ratio_map = {b: sens_mock[b]["t_psf_over_t_gal"] for b in ["S1", "S2", "S3", "S4"]}

    # Effective BFE shift between PSFEx training stars (flux-weighted r_mean ~ 19.8, f19 ~ 0.479)
    # and faint S1-S4 galaxies (r ~ 22.5-24.5, f19 ~ 0.01-0.04)
    f19_train_star = 10.0 ** (-0.4 * (19.8 - 19.0))
    f19_gal_by_bin = {"S1": 0.040, "S2": 0.025, "S3": 0.016, "S4": 0.010}
    bfe_dg1_flux19 = float(s1["bfe"]["global_flux19_18_21"]["dg1"]["slope"])
    bfe_dg2_flux19 = float(s1["bfe"]["global_flux19_18_21"]["dg2"]["slope"])

    # Scenario A: True color-controlled BFE (PSFEx training stars -> S1-S4 galaxies)
    dt_bfe_bins = {b: bfe_slope_flux19 * (f19_train_star - f19_gal_by_bin[b]) for b in ["S1", "S2", "S3", "S4"]}
    de1_bfe_bins = {b: -bfe_dg1_flux19 * (f19_train_star - f19_gal_by_bin[b]) for b in ["S1", "S2", "S3", "S4"]}
    de2_bfe_bins = {b: -bfe_dg2_flux19 * (f19_train_star - f19_gal_by_bin[b]) for b in ["S1", "S2", "S3", "S4"]}
    prop_bfe = propagate_bfe_cti_faint_to_shear(
        dt_bfe_bins, de1_bfe_bins, de2_bfe_bins, t_psf_over_t_gal_by_bin=t_ratio_map
    )

    # Scenario B: 9-year CTI readout gradient (half-CCD amplitude = 0.5 * slope_yamp)
    cti_dt = 0.5 * float(s1["cti"]["global_yamp"]["dt_rel"]["slope"])
    cti_dg1 = 0.5 * float(s1["cti"]["global_yamp"]["dg1"]["slope"])
    cti_dg2 = 0.5 * float(s1["cti"]["global_yamp"]["dg2"]["slope"])
    prop_cti = propagate_bfe_cti_faint_to_shear(
        {b: cti_dt for b in ["S1", "S2", "S3", "S4"]},
        {b: cti_dg1 for b in ["S1", "S2", "S3", "S4"]},
        {b: cti_dg2 for b in ["S1", "S2", "S3", "S4"]},
        t_psf_over_t_gal_by_bin=t_ratio_map,
    )

    # Scenario C: Total surviving physical PSF error = BFE + CTI + max(0, unexplained faint residual)
    # Note: if Euclid DR1 ALL-star faint residual is smaller than unexplained residual, we also track it!
    dr1_all_faint_size = float(
        np.nanmean([b["fwhm2_rel_all"] for b in dr1_faint]) - np.nanmean([b["fwhm2_rel_all"] for b in dr1_bright])
    )
    surviving_faint_dt = float(max(0.0, decomp_cc["residual_unexplained"]))
    prop_total_surviving = propagate_bfe_cti_faint_to_shear(
        {b: dt_bfe_bins[b] + abs(cti_dt) + surviving_faint_dt for b in ["S1", "S2", "S3", "S4"]},
        {b: de1_bfe_bins[b] + cti_dg1 for b in ["S1", "S2", "S3", "S4"]},
        {b: de2_bfe_bins[b] + cti_dg2 for b in ["S1", "S2", "S3", "S4"]},
        t_psf_over_t_gal_by_bin=t_ratio_map,
    )

    # Scenario D (Counterfactual): What if the raw +2.3% faint-end excess were a REAL PSF error?
    prop_counterfactual_raw = propagate_bfe_cti_faint_to_shear(
        {b: obs_raw_faint for b in ["S1", "S2", "S3", "S4"]},
        de1_bfe_bins,
        de2_bfe_bins,
        t_psf_over_t_gal_by_bin=t_ratio_map,
    )

    out = {
        "meta": {
            "elapsed_s": float(time.time() - t0),
            "euclid_dr1_only": True,
            "zero_galaxy_shear": True,
        },
        "hsm_sims": {
            "pure_noise_fwhm070": [asdict(r) for r in arm_pure_noise],
            "sky_pedestal_m002": [asdict(r) for r in arm_sky_m02],
            "sky_pedestal_m005": [asdict(r) for r in arm_sky_m05],
            "sky_pedestal_m010": [asdict(r) for r in arm_sky_m10],
            "eddington_cut_006": [asdict(r) for r in arm_edd_06],
            "eddington_cut_010": [asdict(r) for r in arm_edd_10],
            "seeing_sharp_055": [asdict(r) for r in arm_sharp],
            "seeing_broad_085": [asdict(r) for r in arm_broad],
        },
        "faint_anomaly_decomposition": {
            "faint_bin_mag": [faint_bin["mag_lo"], faint_bin["mag_hi"]],
            "faint_bin_snr_mean": faint_snr,
            "obs_raw_faint_excess": obs_raw_faint,
            "obs_color_ctrl_faint_excess": obs_cc_faint,
            "chromatic_color_drift_contrib": color_shift_contrib,
            "obs_drho4_shift": obs_dr4_shift,
            "sim_noise_drho4_shift": hsm_noise_r4_at_faint,
            "dt_per_neg_sigma_sky": dt_per_neg_sigma,
            "drho4_per_neg_sigma_sky": dr4_per_neg_sigma,
            "inferred_neg_sky_sigma_from_drho4": inferred_neg_sky_sigma,
            "eddington_fwhm2_empirical": edd_bias_empirical,
            "eddington_frad2_empirical": edd_bias_frad2_empirical,
            "dr1_all_unbiased_fwhm2_faint_minus_bright": dr1_all_faint_size,
            "bfe_extrapolation_faint": bfe_extrap_faint,
            "bfe_slope_flux19": bfe_slope_flux19,
            "bfe_slope_flux19_se": bfe_slope_flux19_se,
            "decomposition_color_controlled": decomp_cc,
        },
        "mock_s1_s4_sensitivities": sens_mock,
        "shear_propagation": {
            "bfe_only": prop_bfe,
            "cti_only": prop_cti,
            "total_surviving_bfe_cti_faint": prop_total_surviving,
            "counterfactual_if_raw_2p3pct_were_real": prop_counterfactual_raw,
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 19 Stage 2] Saved {OUT_JSON} in {time.time() - t0:.1f}s", flush=True)
    print(
        f"  Faint anomaly (r=21.8-22.0, S/N={faint_snr:.1f}): "
        f"raw={obs_raw_faint*100:+.2f}%, color-ctrl={obs_cc_faint*100:+.2f}% "
        f"(color drift={color_shift_contrib*100:+.2f}%)",
        flush=True,
    )
    print(
        f"  Color-ctrl decomposition: Eddington(frad2)={edd_bias_frad2_empirical*100:+.2f}% "
        f"(fwhm2={edd_bias_empirical*100:+.2f}%), "
        f"HSM noise={hsm_noise_at_faint*100:+.2f}%, sky(drho4)={sky_bias_from_dr4*100:+.2f}%, "
        f"BFE extrap={bfe_extrap_faint*100:+.2f}%, residual={decomp_cc['residual_unexplained']*100:+.2f}%",
        flush=True,
    )
    print(
        f"  Shear BFE-only max |dm|={prop_bfe['summary']['max_abs_dm_metacal']*1e3:.2f}e-3 "
        f"(mcal), {prop_bfe['summary']['max_abs_dm_genshear']*1e3:.2f}e-3 (gs); "
        f"max |dc1|={prop_bfe['summary']['max_abs_dc1_metacal']*1e4:.2f}e-4",
        flush=True,
    )


if __name__ == "__main__":
    main()
