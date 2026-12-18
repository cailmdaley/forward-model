#!/usr/bin/env python3
"""Curiosity Delta Burst 25 (Stage 2): Coadd Smearing, Fake-Galaxy Leakage & Shear Budget Closure.

Pure synthetic GalSim mocks + TreeCorr 2pt closure ONLY
(ZERO real UNIONS galaxy shear, ZERO Euclid Q1).

Consumes Stage 1 empirical measurements (`burst25_proper_motion_forensics.json` &
`burst25_proper_motion_arrays.npz`) and computes:
  1. 5-exposure MegaCam coadd star smearing curves (mean uniform, mean bimodal 3+2,
     median bimodal 3+2) across drift = 0..1.5 arcsec.
  2. High-mu star -> "fake extended galaxy" leakage across r-mag and Galactic |b|
     for UNIONS shear sources (S1-S4) and frostz lenses.
  3. 5-exposure dithered coadd GalSim shear closure (`gs_0.4_smooth` decoupled
     fixed-centroid vs `mcal_0.707` self-centered metacal) for:
       - `null` (0x)
       - `epoch_mismatch_1x` (1x Euclid DR1 <-> UNIONS per-tile star-minus-galaxy offset)
       - `pm_psf_smearing_1x` (1x coadd-level PM PSF smearing)
       - `combined_1x` (both 1x)
       - `stress_10x` (10x scaled injection verifying pipeline sensitivity)
  4. Survey-wide 2-point angular correlation `Delta xi_+(theta) / xi_+(theta)` and
     Fourier E/B decomposition `sigma_B` across `theta in [3, 120] arcmin` from the
     spatially varying `dt_Euclid(RA, Dec) * solar-antapex` coherent offset field.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import treecorr

from narcissus.images.psf.proper_motion_forensics import (
    SOLAR_APEX_THICK_DISK_GAL,
    UNIONS_DC_BUDGET,
    UNIONS_DM_BUDGET,
    UNIONS_DXIP_BUDGET,
    ProperMotionBudgetInputs,
    estimate_fake_galaxy_leakage,
    simulate_pm_and_epoch_mismatch_shear_budget,
    simulate_pm_star_coadd_smearing_grid,
    solar_antapex_tangent_projection,
)

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_forensics.json")
STAGE1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_arrays.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_coadd_shear_budget.json")


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _fiducial_unions_xip(theta_arcmin: np.ndarray) -> np.ndarray:
    return 2.5e-5 * (np.asarray(theta_arcmin, dtype=np.float64) / 10.0) ** (-0.8)


def _compute_survey_2pt_and_eb(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    dt_euclid_yr: np.ndarray,
    sigma_t_yr: np.ndarray,
    *,
    dipole_amp_mas_yr: float,
    dc_per_arcsec2_gs: float,
    dg_pm_per_sigmat2: float,
    scale_factor: float = 1.0,
) -> dict[str, Any]:
    """Compute exact 2pt Delta xi_+(theta)/xi_+(theta) and B-mode sigma_B across UNIONS footprint.

    Projects the real UNIONS 9-year epoch map (`dt_euclid_yr`, `sigma_t_yr`) against the
    Galactic solar-antapex streaming field to construct per-pixel additive shear fields:
      - `c_epoch(ra, dec)`: quadratic fixed-centroid bias `dc_per_arcsec2_gs * (dx^2 - dy^2, 2 dx dy)`
        for decoupled `gs_0.4_smooth` under Recipe B per-tile star-shift registration.
      - `c_pm_psf(ra, dec)`: coherent coadd-PSF proper-motion smearing `dg_pm_per_sigmat2 * sigma_t^2`
        along `2 * pa_antapex` (applicable ONLY if coadd-level stars are used for PSF).
    """
    # Populate 80,000 synthetic galaxies across the covered UNIONS nside=128 pixels
    # so TreeCorr densely samples all scales theta in [3, 120] arcmin (nside=128 pixel spacing is 27.5').
    rng = np.random.default_rng(2525)
    n_syn = 80_000
    idx_s = rng.integers(0, len(ra_deg), size=n_syn)
    # Uniform jitter within +/-0.23 deg (~half nside=128 pixel width)
    dec_s = np.clip(dec_deg[idx_s] + rng.uniform(-0.23, 0.23, size=n_syn), -89.5, 89.5)
    ra_s = (ra_deg[idx_s] + rng.uniform(-0.23, 0.23, size=n_syn) / np.maximum(np.cos(np.deg2rad(dec_s)), 0.1)) % 360.0
    dt_s = dt_euclid_yr[idx_s]
    st_s = sigma_t_yr[idx_s]

    p_ra, p_dec, sin_lam, pa = solar_antapex_tangent_projection(
        ra_s, dec_s, v_apex_gal=SOLAR_APEX_THICK_DISK_GAL
    )
    # Coherent star-minus-galaxy centroid offset in arcsec at each UNIONS sky position
    dx_arcsec = scale_factor * (dipole_amp_mas_yr * 1.0e-3) * p_ra * dt_s
    dy_arcsec = scale_factor * (dipole_amp_mas_yr * 1.0e-3) * p_dec * dt_s

    # Decoupled gs_0.4_smooth additive shear from coherent centroid offset (quadratic in offset!)
    c1_ep = dc_per_arcsec2_gs * (dx_arcsec**2 - dy_arcsec**2)
    c2_ep = dc_per_arcsec2_gs * (2.0 * dx_arcsec * dy_arcsec)

    # Coadd-level PM PSF smearing additive shear (along 2 * pa_antapex, scaled by sin_lam^2 * sigma_t^2)
    amp_pm = (scale_factor**2) * dg_pm_per_sigmat2 * (st_s**2) * (sin_lam**2)
    c1_pm = amp_pm * np.cos(2.0 * pa)
    c2_pm = amp_pm * np.sin(2.0 * pa)

    def _run_treecorr(g1: np.ndarray, g2: np.ndarray) -> dict[str, Any]:
        cat = treecorr.Catalog(ra=ra_s, dec=dec_s, g1=g1, g2=g2, ra_units="deg", dec_units="deg")
        gg = treecorr.GGCorrelation(min_sep=3.0, max_sep=120.0, nbins=12, sep_units="arcmin", bin_slop=0.1)
        gg.process(cat)
        theta = gg.meanr
        xip = gg.xip
        xim = gg.xim
        xip_ref = _fiducial_unions_xip(theta)
        return {
            "theta_arcmin": theta.tolist(),
            "dxi_plus": xip.tolist(),
            "dxi_minus": xim.tolist(),
            "dxi_plus_over_xip_ref": (xip / xip_ref).tolist(),
            "max_abs_dxi_plus_over_xip": float(np.max(np.abs(xip / xip_ref))),
            "dxi_plus_10arcmin": float(np.interp(10.0, theta, xip)),
            "rms_c": float(np.sqrt(np.mean(g1**2 + g2**2))),
            "p95_abs_c": float(np.percentile(np.hypot(g1, g2), 95)),
        }

    # Exact 2D Fourier E/B decomposition on a 40 deg x 20 deg tangent patch in the main northern cap
    patch_m = (ra_s >= 150.0) & (ra_s <= 190.0) & (dec_s >= 35.0) & (dec_s <= 55.0)
    ng = 64

    def _eb_patch(g1: np.ndarray, g2: np.ndarray) -> dict[str, float]:
        if np.sum(patch_m) < 200:
            return {"rms_E": 0.0, "rms_B": 0.0, "b_fraction": 0.0}
        x = (ra_s[patch_m] - 150.0) / 40.0
        y = (dec_s[patch_m] - 35.0) / 20.0
        ix = np.clip((x * ng).astype(np.int64), 0, ng - 1)
        iy = np.clip((y * ng).astype(np.int64), 0, ng - 1)
        flat = iy * ng + ix
        cnt = np.bincount(flat, minlength=ng * ng).reshape(ng, ng).astype(np.float64)
        m1 = np.where(cnt > 0, np.bincount(flat, weights=g1[patch_m], minlength=ng * ng).reshape(ng, ng) / np.maximum(cnt, 1.0), 0.0)
        m2 = np.where(cnt > 0, np.bincount(flat, weights=g2[patch_m], minlength=ng * ng).reshape(ng, ng) / np.maximum(cnt, 1.0), 0.0)
        f1, f2 = np.fft.fft2(m1), np.fft.fft2(m2)
        kx, ky = np.fft.fftfreq(ng), np.fft.fftfreq(ng)
        kxx, kyy = np.meshgrid(kx, ky)
        phi = np.arctan2(kyy, kxx)
        fe = np.cos(2.0 * phi) * f1 + np.sin(2.0 * phi) * f2
        fb = -np.sin(2.0 * phi) * f1 + np.cos(2.0 * phi) * f2
        fe[0, 0] = 0.0
        fb[0, 0] = 0.0
        ve = float(np.sum(np.abs(fe) ** 2) / (ng**4))
        vb = float(np.sum(np.abs(fb) ** 2) / (ng**4))
        return {
            "rms_E": float(np.sqrt(max(ve, 0.0))),
            "rms_B": float(np.sqrt(max(vb, 0.0))),
            "b_fraction": float(vb / max(ve + vb, 1.0e-30)),
        }

    return {
        "scale_factor": float(scale_factor),
        "epoch_mismatch_gs04": {
            "gg": _run_treecorr(c1_ep, c2_ep),
            "eb": _eb_patch(c1_ep, c2_ep),
        },
        "pm_psf_smearing_coadd": {
            "gg": _run_treecorr(c1_pm, c2_pm),
            "eb": _eb_patch(c1_pm, c2_pm),
        },
    }


def main() -> None:
    t0 = time.time()
    log("Burst 25 Stage 2: Loading Stage 1 empirical measurements...")
    s1 = json.loads(STAGE1_JSON.read_text())
    arr = np.load(STAGE1_NPZ)

    sp_mu = np.hypot(arr["sp_mu_ra"].astype(np.float64), arr["sp_mu_dec"].astype(np.float64))
    sp_mag = arr["sp_mag"].astype(np.float64)
    sp_abs_b = arr["sp_abs_b"].astype(np.float64)
    map_dt_span = arr["map_dt_span"].astype(np.float64)
    map_sigma_t = arr["map_sigma_t"].astype(np.float64)
    map_dt_euclid = arr["map_dt_euclid_signed"].astype(np.float64)
    map_ra = arr["map_ra"].astype(np.float64)
    map_dec = arr["map_dec"].astype(np.float64)

    # 1. 5-exposure MegaCam coadd star smearing grid
    log("Computing 5-exposure GalSim coadd star smearing grid...")
    smear_grid = simulate_pm_star_coadd_smearing_grid(psf_fwhm_arcsec=0.68, n_exp=5)

    # 2. Fake-galaxy leakage across r-mag and Galactic |b|
    log("Estimating high-mu star -> fake extended galaxy leakage across r-mag and |b|...")
    # Typical UNIONS PSF-star / faint-star surface density ~1,500 deg^-2 at high |b| (scales ~1/sin|b|)
    leakage_overall = estimate_fake_galaxy_leakage(sp_mu, map_dt_span, smear_grid, star_density_deg2=1500.0, seed=2501)

    leakage_by_gal_b = {}
    for lo, hi, n_star_b in [(15.0, 35.0, 4000.0), (35.0, 50.0, 2000.0), (50.0, 65.0, 1300.0), (65.0, 90.0, 950.0)]:
        m = (sp_abs_b >= lo) & (sp_abs_b < hi)
        leakage_by_gal_b[f"absb_{int(lo)}_{int(hi)}"] = estimate_fake_galaxy_leakage(
            sp_mu[m], map_dt_span, smear_grid, star_density_deg2=n_star_b, seed=2502 + int(lo)
        )

    leakage_by_mag = {}
    for lo, hi in [(16.5, 18.5), (18.5, 19.5), (19.5, 20.5), (20.5, 21.5), (21.5, 23.0)]:
        m = (sp_mag >= lo) & (sp_mag < hi)
        if np.sum(m) >= 50:
            leakage_by_mag[f"r_{lo:.1f}_{hi:.1f}"] = estimate_fake_galaxy_leakage(
                sp_mu[m], map_dt_span, smear_grid, star_density_deg2=300.0, seed=2550 + int(lo * 10)
            )

    # 3. Synthetic 5-exposure dithered coadd GalSim shear closure (`gs_0.4_smooth` & `mcal_0.707`)
    # Extract empirical 1x inputs from Stage 1:
    # (a) Per-tile Euclid DR1 <-> UNIONS star-minus-galaxy epoch offset:
    #     Use the directly measured Euclid DR1 star-minus-galaxy antapex slope (mas/yr)
    #     over UNIONS's survey-wide median & p95 |t_Euclid - t_mean|!
    dip_sp = s1["self_pairs"]["dipole_dcr_sub_thick_disk"]
    dr1_slope_mas_yr = abs(float(s1["euclid_dr1_epoch_mismatch"]["star_minus_gal_par_vs_dt"]["slope_mas_yr"]))
    med_dt_euclid = float(s1["baseline_map"]["summary"]["abs_dt_euclid_yr"]["p50"])
    p95_dt_euclid = float(s1["baseline_map"]["summary"]["abs_dt_euclid_yr"]["p95"])
    epoch_dx_med_arcsec = (dr1_slope_mas_yr * 1.0e-3) * med_dt_euclid  # typical survey-median tile offset
    epoch_dx_p95_arcsec = (dr1_slope_mas_yr * 1.0e-3) * p95_dt_euclid  # worst 5% old-tile (2017-2019) offset

    # (b) Coadd-level PM PSF smearing (for PSF-selected stars dT/T < 25%)
    pm_sm = s1["pm_coadd_smearing"]["psf_selected_dT_lt_25pct"]
    pm_dT_over_T = float(pm_sm["mean_dT_over_T"])
    pm_dg_par = float(pm_sm["mean_dg_antapex_par"])

    log(
        f"Running 5-exposure GalSim shear budget closure (ZERO real UNIONS shear): "
        f"epoch_dx_med={epoch_dx_med_arcsec*1e3:.2f} mas, epoch_dx_p95={epoch_dx_p95_arcsec*1e3:.2f} mas, "
        f"pm_dT/T={pm_dT_over_T:.4e}, pm_dg_par={pm_dg_par:+.4e}"
    )
    inputs_med = ProperMotionBudgetInputs(
        epoch_dx_arcsec=epoch_dx_med_arcsec,
        epoch_dy_arcsec=0.0,
        pm_delta_T_over_T=pm_dT_over_T,
        pm_delta_g1=pm_dg_par,
        pm_delta_g2=0.0,
    )
    budget_med = simulate_pm_and_epoch_mismatch_shear_budget(
        inputs_med, n_gal=120, n_exp=5, stress_factor=10.0, seed=2525
    )

    # Also run worst-case 95th-percentile old-epoch tile (e.g. 2017-2018 MegaCam vs 2024.5 Euclid DR1)
    inputs_p95 = ProperMotionBudgetInputs(
        epoch_dx_arcsec=epoch_dx_p95_arcsec,
        epoch_dy_arcsec=0.0,
        pm_delta_T_over_T=pm_dT_over_T * 2.5,
        pm_delta_g1=pm_dg_par * 2.5,
        pm_delta_g2=0.0,
    )
    budget_p95 = simulate_pm_and_epoch_mismatch_shear_budget(
        inputs_p95, n_gal=80, n_exp=5, stress_factor=10.0, seed=2526
    )

    # Calibrate quadratic coefficient dc1_gs / dx^2 from the high-S/N stress_10x epoch arm
    # Run quick pure-epoch 10x arm to isolate exact dc1_gs / dx^2 coefficient cleanly
    dx_10x = 10.0 * max(epoch_dx_med_arcsec, 0.005)
    inp_cal = ProperMotionBudgetInputs(
        epoch_dx_arcsec=dx_10x, epoch_dy_arcsec=0.0, pm_delta_T_over_T=0.0, pm_delta_g1=0.0, pm_delta_g2=0.0
    )
    cal_res = simulate_pm_and_epoch_mismatch_shear_budget(inp_cal, n_gal=40, n_exp=5, stress_factor=1.0, seed=2527)
    dc1_cal = float(cal_res["arms"]["epoch_mismatch_1x"]["gs_0.4_smooth"]["delta_c1"])
    dc_per_arcsec2_gs = dc1_cal / (dx_10x**2)
    # Exact physical coherent coadd-PSF proper-motion shear per sigma_t^2 (yr^-2):
    # dg_PM = 0.5 * (mu_coherent)^2 * sigma_t^2 / T_PSF (for PSF-selected stars, T_PSF = 0.167 arcsec^2)
    # Calibrate directly to the directly measured DR1 slope / dipole amplitude:
    mu_coh_dipole = float(dr1_slope_mas_yr) / max(float(dip_sp["mean_sin_lambda"]), 0.5)
    dg_pm_per_sigmat2 = 0.5 * ((mu_coh_dipole * 1.0e-3) ** 2) / 0.167

    log(
        f"Running survey-wide 2pt TreeCorr & Fourier E/B closure "
        f"(dc/dx^2={dc_per_arcsec2_gs:+.3f} arcsec^-2, dg_pm/sigmat^2={dg_pm_per_sigmat2:.3e} yr^-2)..."
    )
    twopt_1x = _compute_survey_2pt_and_eb(
        map_ra,
        map_dec,
        map_dt_euclid,
        map_sigma_t,
        dipole_amp_mas_yr=mu_coh_dipole,
        dc_per_arcsec2_gs=dc_per_arcsec2_gs,
        dg_pm_per_sigmat2=dg_pm_per_sigmat2,
        scale_factor=1.0,
    )
    twopt_10x = _compute_survey_2pt_and_eb(
        map_ra,
        map_dec,
        map_dt_euclid,
        map_sigma_t,
        dipole_amp_mas_yr=mu_coh_dipole,
        dc_per_arcsec2_gs=dc_per_arcsec2_gs,
        dg_pm_per_sigmat2=dg_pm_per_sigmat2,
        scale_factor=10.0,
    )

    out = {
        "metadata": {
            "runtime_sec": float(time.time() - t0),
            "budgets": {
                "delta_m": UNIONS_DM_BUDGET,
                "delta_c": UNIONS_DC_BUDGET,
                "dxi_plus_over_xip": UNIONS_DXIP_BUDGET,
            },
            "calibrated_dc_per_arcsec2_gs04": float(dc_per_arcsec2_gs),
            "epoch_dx_med_mas": float(epoch_dx_med_arcsec * 1.0e3),
            "epoch_dx_p95_mas": float(epoch_dx_p95_arcsec * 1.0e3),
        },
        "smearing_grid": smear_grid,
        "fake_galaxy_leakage": {
            "overall": leakage_overall,
            "by_gal_b": leakage_by_gal_b,
            "by_mag": leakage_by_mag,
        },
        "shear_budget_median_tile": budget_med,
        "shear_budget_p95_old_tile": budget_p95,
        "survey_2pt_and_eb": {
            "empirical_1x": twopt_1x,
            "stress_10x": twopt_10x,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s.")
    for arm_k in ("epoch_mismatch_1x", "pm_psf_smearing_1x", "combined_1x", "stress_10x"):
        gs = budget_med["arms"][arm_k]["gs_0.4_smooth"]
        mc = budget_med["arms"][arm_k]["mcal_0.707"]
        log(
            f"  [{arm_k}] gs_0.4: dm={gs['delta_m']:+.2e}, |dc|={gs['abs_delta_c']:.2e} | "
            f"mcal_0.707: dm={mc['delta_m']:+.2e}, |dc|={mc['abs_delta_c']:.2e}"
        )


if __name__ == "__main__":
    main()
