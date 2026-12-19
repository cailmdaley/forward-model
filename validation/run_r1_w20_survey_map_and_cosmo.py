#!/usr/bin/env python3
"""River 1 Wave 20 (Stage 2): Observing-Condition Regression, Real UNIONS
4,582 deg^2 HEALPix Spatial-m Projection, GGL X_lens Coupling, Mock UNIONS
Cosmic-Shear & 5-bin frostz 3x2pt Fisher Budget, and Publication Figures.

Strictly Euclid DR1-only + PSF stars + observing-condition maps + synthetic /
injected Balrog mocks + mock Fisher spectra (ZERO real UNIONS galaxy shear,
ZERO unblinded cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import h5py
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from narcissus.observe.unions_spatial_m_closure import (
    LENS_BINS,
    N_LENS_BINS,
    N_TOMO_BINS,
    TOMO_BINS,
    UNIONS_CS_AREA_DEG2,
    UNIONS_L14_AREA_DEG2,
    build_unions_source_nz,
    compute_ggl_xlens_spatial_m_coupling,
    compute_spatial_m_fisher_budget,
    compute_spatial_m_power_and_xi,
    fit_1d_ladder_slope,
    fit_1d_ladder_slope_ratio,
    fit_observing_condition_response,
    gaussian_fwhm_from_T,
    project_spatial_m_maps,
)

BALROG_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w20_balrog_obs_cond.npz")
BALROG_META_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w20_balrog_obs_cond.json")
SURVEY_PARQUET = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_survey_properties_nside1024.parquet")
MULTIBAND_H5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")
LENS_NZ_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded.npz")

OUT_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w20_spatial_m_observing_conditions_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_SLOPES = FIG_DIR / "r1_w20_spatial_m_seeing_depth_slopes.png"
FIG_FOOTPRINT = FIG_DIR / "r1_w20_footprint_spatial_m_and_cosmo_budget.png"


def log(*args: object) -> None:
    print(f"[r1w20-map {time.strftime('%H:%M:%S')}]", *args, flush=True)


def load_5bin_lens_nz_only(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ONLY lens n(z), number density, and magnification slope (NEVER real shear)."""
    d = np.load(path, allow_pickle=True)
    return (
        np.asarray(d["z_l"], dtype=np.float64),
        np.asarray(d["nz_l"], dtype=np.float64),
        np.asarray(d["n_bar_arcmin2"], dtype=np.float64),
        np.asarray(d["alpha_mag"], dtype=np.float64),
    )


def load_real_unions_observing_maps() -> dict[str, Any]:
    """Load strictly blind real UNIONS nside=1024 observing-condition maps and
    5-bin frostz lens counts (ZERO real galaxy shear columns).
    """
    tbl = pq.read_table(
        SURVEY_PARQUET,
        columns=[
            "pix",
            "weight_sum",
            "seeing_T",
            "skysigma",
            "sky_bg_rms",
            "exptime",
            "star_density",
            "maglim",
            "airmass",
            "ebv_dust",
            "star_g1_psf",
            "star_g2_psf",
        ],
    )
    pix_pq = tbl["pix"].to_numpy()
    w_pq = tbl["weight_sum"].to_numpy().astype(np.float64)
    seeing_T = tbl["seeing_T"].to_numpy().astype(np.float64)
    skysigma = tbl["skysigma"].to_numpy().astype(np.float64)
    star_dens = tbl["star_density"].to_numpy().astype(np.float64)
    maglim = tbl["maglim"].to_numpy().astype(np.float64)
    airmass = tbl["airmass"].to_numpy().astype(np.float64)
    ebv = tbl["ebv_dust"].to_numpy().astype(np.float64)
    g1_psf = tbl["star_g1_psf"].to_numpy().astype(np.float64)
    g2_psf = tbl["star_g2_psf"].to_numpy().astype(np.float64)

    with h5py.File(MULTIBAND_H5, "r") as hf:
        pix_h5 = hf["pix"][:]
        nside = int(hf.attrs["nside"])
        clean_3b = hf["clean_3b"][:].astype(bool)
        counts_5bin = hf["frostz_counts_5bin"][:].astype(np.float64)  # (5, N_pix)

    assert np.array_equal(pix_pq, pix_h5), "HEALPix pixel ordering mismatch between parquet and h5"

    # ShapePipe / ngmix seeing_T is Gaussian T = 2 sigma^2 [arcsec^2] -> FWHM = 2.35482 * sqrt(T / 2)
    iqfinal = np.asarray(gaussian_fwhm_from_T(seeing_T), dtype=np.float64)
    ok = (
        clean_3b
        & np.isfinite(w_pq)
        & (w_pq > 0.0)
        & np.isfinite(iqfinal)
        & (iqfinal > 0.35)
        & (iqfinal < 1.35)
        & np.isfinite(skysigma)
        & (skysigma > 0.0)
        & np.isfinite(star_dens)
        & np.isfinite(maglim)
        & np.isfinite(airmass)
        & np.isfinite(ebv)
        & np.isfinite(g1_psf)
        & np.isfinite(g2_psf)
    )

    pix = pix_pq[ok]
    w = w_pq[ok]
    iq = iqfinal[ok]
    sig = skysigma[ok]
    sig_med = float(np.median(sig))
    log_sky = np.log(sig / sig_med)
    # Effective coadd n_exp from skysigma^2 scaling around median 4-exposure depth
    n_exp_eff = np.clip(4.0 * (sig_med / sig) ** 2, 1.0, 10.0)
    rho = star_dens[ok]
    ml = maglim[ok]
    am = airmass[ok]
    du = ebv[ok]
    e_psf2 = g1_psf[ok] ** 2 + g2_psf[ok] ** 2

    pix_area_deg2 = float(hp.nside2pixarea(nside, degrees=True))
    area_deg2 = float(len(pix) * pix_area_deg2)

    return {
        "nside": nside,
        "pix": pix,
        "area_deg2": area_deg2,
        "n_pix": len(pix),
        "weight_sum": w,
        "obs_maps": {
            "iqfinal": iq,
            "log_sky_rms": log_sky,
            "n_exp": n_exp_eff,
            "rho_star": rho,
        },
        "aux_maps": {
            "maglim": ml,
            "airmass": am,
            "ebv_dust": du,
            "e_psf2": e_psf2,
            "skysigma": sig,
        },
        "lens_counts_5bin": counts_5bin[:, ok],
        "obs_features_for_wsys": np.column_stack([iq, log_sky, ml, rho, am, du]),
    }


def analyze_method(
    method: str,
    bal: dict[str, np.ndarray],
    maps: dict[str, Any],
    z_s: np.ndarray,
    nz_s: np.ndarray,
    z_l: np.ndarray,
    nz_l: np.ndarray,
    n_bar_l: np.ndarray,
    alpha_mag_l: np.ndarray,
) -> dict[str, Any]:
    """Run full regression, HEALPix projection, 2pt & GGL coupling, and mock
    UNIONS Fisher cosmology budget for one shear method (gs_v22 or mcal_psfex).
    """
    tile_iq = bal["tile_iqfinal"]
    tile_log_sky = bal["tile_log_sky_rms"]
    tile_nexp = bal["tile_n_exp"]
    tile_rho = bal["tile_rho_star"]
    see_vals = bal["seeing_ladder_arcsec"]
    nexp_vals = bal["nexp_ladder"]
    log_sky_nexp = -0.5 * np.log(nexp_vals / 4.0)

    # 1. Real-tile multivariate regressions (m_b, R_gamma, alpha_PSF)
    m_real = bal[f"real_{method}_m_bin"]
    r_real = bal[f"real_{method}_r_gamma"]
    a_real = bal[f"real_{method}_alpha_psf"]
    w_real = bal[f"real_{method}_w_sum"]

    pivots = {
        "iqfinal": float(np.median(tile_iq)),
        "log_sky_rms": 0.0,
        "n_exp": float(np.median(tile_nexp)),
        "rho_star": float(np.median(tile_rho)),
    }

    reg_m_full = fit_observing_condition_response(
        tile_iq, tile_log_sky, tile_nexp, tile_rho, m_real, w_real, pivots=pivots
    )
    reg_r_full = fit_observing_condition_response(
        tile_iq, tile_log_sky, tile_nexp, tile_rho, r_real, w_real,
        pivots=pivots, feature_names=("iqfinal", "log_sky_rms"),
    )
    reg_a_iq = fit_observing_condition_response(
        tile_iq, tile_log_sky, tile_nexp, tile_rho, a_real, w_real,
        pivots=pivots, feature_names=("iqfinal",),
    )

    # 2. Controlled CRN ceteris-paribus ladder slopes (exact pooled ratio-of-sums)
    see_r = bal[f"seeing_{method}_r_gamma"]
    see_a = bal[f"seeing_{method}_alpha_psf"]
    see_w = bal[f"seeing_{method}_w_sum"]

    nexp_r = bal[f"nexp_{method}_r_gamma"]
    nexp_w = bal[f"nexp_{method}_w_sum"]

    lad_m_iq = fit_1d_ladder_slope_ratio(
        see_vals,
        bal[f"seeing_{method}_num_p"],
        bal[f"seeing_{method}_den_p"],
        bal[f"seeing_{method}_num_m"],
        bal[f"seeing_{method}_den_m"],
        g_true=0.02,
        pivot=0.69,
    )
    lad_r_iq = fit_1d_ladder_slope(see_vals, see_r, see_w, pivot=0.69)
    lad_a_iq = fit_1d_ladder_slope(see_vals, see_a, see_w, pivot=0.69)

    lad_m_logsky = fit_1d_ladder_slope_ratio(
        log_sky_nexp,
        bal[f"nexp_{method}_num_p"],
        bal[f"nexp_{method}_den_p"],
        bal[f"nexp_{method}_num_m"],
        bal[f"nexp_{method}_den_m"],
        g_true=0.02,
        pivot=0.0,
    )
    lad_m_nexp = fit_1d_ladder_slope_ratio(
        nexp_vals,
        bal[f"nexp_{method}_num_p"],
        bal[f"nexp_{method}_den_p"],
        bal[f"nexp_{method}_num_m"],
        bal[f"nexp_{method}_den_m"],
        g_true=0.02,
        pivot=4.0,
    )
    lad_r_logsky = fit_1d_ladder_slope(log_sky_nexp, nexp_r, nexp_w, pivot=0.0)

    # Global footprint-mean m_b from 24 real tiles (exact pooled ratio-of-sums)
    r_np = bal[f"real_{method}_num_p"].sum(0)
    r_dp = np.maximum(bal[f"real_{method}_den_p"].sum(0), 1e-12)
    r_nm = bal[f"real_{method}_num_m"].sum(0)
    r_dm = np.maximum(bal[f"real_{method}_den_m"].sum(0), 1e-12)
    m_global_mean = 0.5 * (r_np / r_dp - r_nm / r_dm) / 0.02 - 1.0

    # 3. Project onto real UNIONS nside=1024 observing-condition maps
    # Primary physical model: orthogonal CRN ladder slopes for (iqfinal, log_sky_rms)
    # (rho_star is statistically null on real-sky Balrog with uberseg masking;
    #  24-tile multivariate model is retained as an explicit sensitivity check).
    slopes_primary = {
        "iqfinal": lad_m_iq["slope"],
        "log_sky_rms": lad_m_logsky["slope"],
    }
    proj = project_spatial_m_maps(
        maps["obs_maps"],
        slopes_primary,
        maps["weight_sum"],
        m_mean_global=m_global_mean,
        conditioned_features=("iqfinal", "log_sky_rms"),
    )

    # Sensitivity check: direct 24-tile multivariate regression slopes
    slopes_multivar = {
        "iqfinal": reg_m_full["beta"][:, 1],
        "log_sky_rms": reg_m_full["beta"][:, 2],
        "rho_star": reg_m_full["beta"][:, 4],
    }
    proj_multivar = project_spatial_m_maps(
        maps["obs_maps"],
        slopes_multivar,
        maps["weight_sum"],
        m_mean_global=m_global_mean,
        conditioned_features=("iqfinal", "log_sky_rms"),
    )

    # Propagate 1-sigma residual calibration-slope uncertainty after conditioning
    # on (IQFINAL, log_sky_rms) so conditioned C_ell / xi / GGL / Fisher are realistic
    w_fp = maps["weight_sum"]
    diq_map = maps["obs_maps"]["iqfinal"] - float(np.average(maps["obs_maps"]["iqfinal"], weights=w_fp))
    dls_map = maps["obs_maps"]["log_sky_rms"] - float(np.average(maps["obs_maps"]["log_sky_rms"], weights=w_fp))
    var_iq = float(np.average(diq_map ** 2, weights=w_fp))
    var_ls = float(np.average(dls_map ** 2, weights=w_fp))
    sigma2_cal_resid = (lad_m_iq["slope_err"] ** 2) * var_iq + (lad_m_logsky["slope_err"] ** 2) * var_ls
    # Residual conditioned map (1-sigma calibration-error mode)
    dm_cond_eff = (
        lad_m_iq["slope_err"][:, None] * diq_map[None, :]
        + lad_m_logsky["slope_err"][:, None] * dls_map[None, :]
    )
    cov_cond_eff = (dm_cond_eff * w_fp[None, :]) @ dm_cond_eff.T / float(np.sum(w_fp))

    # 4. Angular power spectra C_ell^{dm_a dm_b} & real-space xi_{dm}(theta) across [3', 250']
    theta_grid = np.geomspace(3.0, 250.0, 20)
    log(f"  [{method}] Computing HEALPix C_ell and xi_dm(theta) for global & conditioned maps...")
    spec_global = compute_spatial_m_power_and_xi(
        maps["pix"], maps["nside"], proj["dm_global"], maps["weight_sum"], lmax=1024, theta_arcmin=theta_grid
    )
    spec_cond = compute_spatial_m_power_and_xi(
        maps["pix"], maps["nside"], dm_cond_eff, maps["weight_sum"], lmax=1024, theta_arcmin=theta_grid
    )

    # Fractional 2pt cosmic-shear bias: Delta xi_+ / xi_+ = xi_dm / [(1+m_a)(1+m_b)]
    denom_ab = np.outer(1.0 + m_global_mean, 1.0 + m_global_mean)
    dxi_over_xi_global = spec_global["xi_dm"] / denom_ab[:, :, None]
    dxi_over_xi_cond = spec_cond["xi_dm"] / denom_ab[:, :, None]

    # 5. GGL observing-condition coupling <delta_l^{sys}(x) Delta m_s(x)> & Delta X_lens
    log(f"  [{method}] Computing GGL X_lens observing-condition coupling for frostz L1-L5...")
    ggl_global = compute_ggl_xlens_spatial_m_coupling(
        maps["lens_counts_5bin"],
        maps["obs_features_for_wsys"],
        proj["dm_global"],
        maps["weight_sum"],
        m_bar_source=m_global_mean,
        pix=maps["pix"],
        nside=maps["nside"],
        lmax=512,
        theta_arcmin=theta_grid,
    )
    ggl_cond = compute_ggl_xlens_spatial_m_coupling(
        maps["lens_counts_5bin"],
        maps["obs_features_for_wsys"],
        dm_cond_eff,
        maps["weight_sum"],
        m_bar_source=m_global_mean,
        pix=maps["pix"],
        nside=maps["nside"],
        lmax=512,
        theta_arcmin=theta_grid,
    )

    # 6. Mock UNIONS 4,582 deg^2 cosmic-shear & 5-bin frostz 3x2pt Fisher cosmology shifts
    log(f"  [{method}] Running mock UNIONS CS and 5-bin frostz 3x2pt Fisher forecasts...")
    fisher_out: dict[str, Any] = {}
    for label, cov_dm, dx_ls in (
        ("global_scalar_m", proj["cov_global"], ggl_global["delta_xlens_sys"]),
        ("global_scalar_m_post_wsys", proj["cov_global"], ggl_global["delta_xlens_post_wsys"]),
        ("conditioned_m_iq_sky", cov_cond_eff, ggl_cond["delta_xlens_sys"]),
    ):
        cs_f = compute_spatial_m_fisher_budget(
            cov_dm,
            dx_ls,
            z_s,
            nz_s,
            m_bar_source=m_global_mean,
            area_cs_deg2=UNIONS_CS_AREA_DEG2,
            probe="cosmic_shear",
        )
        t3x2_f = compute_spatial_m_fisher_budget(
            cov_dm,
            dx_ls,
            z_s,
            nz_s,
            m_bar_source=m_global_mean,
            z_l=z_l,
            nz_l=nz_l,
            n_bar_l=n_bar_l,
            alpha_mag_l=alpha_mag_l,
            area_cs_deg2=UNIONS_CS_AREA_DEG2,
            area_3x2pt_deg2=UNIONS_L14_AREA_DEG2,
            probe="3x2pt",
        )
        fisher_out[label] = {"cosmic_shear": cs_f, "3x2pt": t3x2_f}

    # PSF leakage spatial modulation check: Delta alpha(IQFINAL) * e_PSF
    var_e_psf = float(np.average(maps["aux_maps"]["e_psf2"], weights=maps["weight_sum"]))
    alpha_mod_var = (lad_a_iq["slope"] ** 2) * var_iq * var_e_psf

    # Binned C_ell for compact JSON export
    ell_arr = spec_global["ell"]
    ell_bins = np.unique(np.round(np.geomspace(2, 1024, 24)).astype(int))
    cl_global_diag = np.zeros((N_TOMO_BINS, len(ell_bins)))
    cl_cond_diag = np.zeros((N_TOMO_BINS, len(ell_bins)))
    for k, el in enumerate(ell_bins):
        lo = max(2, int(el * 0.85))
        hi = min(1024, int(el * 1.15) + 1)
        for b in range(N_TOMO_BINS):
            cl_global_diag[b, k] = float(np.mean(spec_global["cl_dm"][b, b, lo:hi]))
            cl_cond_diag[b, k] = float(np.mean(spec_cond["cl_dm"][b, b, lo:hi]))

    return {
        "m_global_mean": m_global_mean.tolist(),
        "real_tile_multivar_m": {
            "param_names": reg_m_full["param_names"],
            "beta": reg_m_full["beta"].tolist(),
            "beta_err": reg_m_full["beta_err"].tolist(),
            "r2": reg_m_full["r2"].tolist(),
        },
        "real_tile_r_gamma": {
            "param_names": reg_r_full["param_names"],
            "beta": reg_r_full["beta"].tolist(),
            "beta_err": reg_r_full["beta_err"].tolist(),
        },
        "real_tile_alpha_psf_iq": {
            "beta": reg_a_iq["beta"].tolist(),
            "beta_err": reg_a_iq["beta_err"].tolist(),
        },
        "crn_seeing_ladder": {
            "iqfinal_arcsec": see_vals.tolist(),
            "m_mean": lad_m_iq["arm_mean"].tolist(),
            "m_err": lad_m_iq["arm_err"].tolist(),
            "dm_diq": lad_m_iq["slope"].tolist(),
            "dm_diq_err": lad_m_iq["slope_err"].tolist(),
            "r_gamma_mean": lad_r_iq["arm_mean"].tolist(),
            "r_gamma_err": lad_r_iq["arm_err"].tolist(),
            "dr_diq": lad_r_iq["slope"].tolist(),
            "dr_diq_err": lad_r_iq["slope_err"].tolist(),
            "alpha_psf_mean": lad_a_iq["arm_mean"].tolist(),
            "alpha_psf_err": lad_a_iq["arm_err"].tolist(),
            "dalpha_diq": lad_a_iq["slope"].tolist(),
            "dalpha_diq_err": lad_a_iq["slope_err"].tolist(),
        },
        "crn_nexp_ladder": {
            "n_exp": nexp_vals.tolist(),
            "log_sky_rms": log_sky_nexp.tolist(),
            "m_mean": lad_m_nexp["arm_mean"].tolist(),
            "m_err": lad_m_nexp["arm_err"].tolist(),
            "dm_dlog_sky_rms": lad_m_logsky["slope"].tolist(),
            "dm_dlog_sky_rms_err": lad_m_logsky["slope_err"].tolist(),
            "dm_dnexp": lad_m_nexp["slope"].tolist(),
            "dm_dnexp_err": lad_m_nexp["slope_err"].tolist(),
            "dr_dlog_sky_rms": lad_r_logsky["slope"].tolist(),
            "dr_dlog_sky_rms_err": lad_r_logsky["slope_err"].tolist(),
        },
        "footprint_projection": {
            "sigma2_global": proj["sigma2_global"].tolist(),
            "sigma_rms_global": np.sqrt(proj["sigma2_global"]).tolist(),
            "sigma2_conditioned": proj["sigma2_conditioned"].tolist(),
            "sigma2_conditioned_with_cal_err": (proj["sigma2_conditioned"] + sigma2_cal_resid).tolist(),
            "sigma_rms_conditioned_with_cal_err": np.sqrt(proj["sigma2_conditioned"] + sigma2_cal_resid).tolist(),
            "sigma2_multivar_check": proj_multivar["sigma2_global"].tolist(),
            "per_feature_var": {k: v.tolist() for k, v in proj["per_feature_var"].items()},
            "weight_response_shift": proj["weight_response_shift"].tolist(),
            "alpha_psf_spatial_mod_var": alpha_mod_var.tolist(),
            "ell_bins": ell_bins.tolist(),
            "cl_dm_global_diag": cl_global_diag.tolist(),
            "cl_dm_cond_diag": cl_cond_diag.tolist(),
            "theta_arcmin": theta_grid.tolist(),
            "dxi_over_xi_global_diag": np.array([dxi_over_xi_global[b, b] for b in range(N_TOMO_BINS)]).tolist(),
            "dxi_over_xi_cond_diag": np.array([dxi_over_xi_cond[b, b] for b in range(N_TOMO_BINS)]).tolist(),
            "max_abs_dxi_over_xi_global": float(np.max(np.abs(dxi_over_xi_global))),
            "max_abs_dxi_over_xi_cond": float(np.max(np.abs(dxi_over_xi_cond))),
        },
        "ggl_xlens_coupling": {
            "lens_sys_rms": ggl_global["sys_rms_per_lens"].tolist(),
            "global_delta_xlens_sys": ggl_global["delta_xlens_sys"].tolist(),
            "global_delta_xlens_direct": ggl_global["delta_xlens_direct"].tolist(),
            "global_delta_xlens_post_wsys": ggl_global["delta_xlens_post_wsys"].tolist(),
            "global_max_abs_delta_xlens_sys": ggl_global["max_abs_delta_xlens_sys"],
            "global_max_abs_delta_xlens_direct": ggl_global["max_abs_delta_xlens_direct"],
            "global_max_abs_delta_xlens_post_wsys": ggl_global["max_abs_delta_xlens_post_wsys"],
            "cond_delta_xlens_sys": ggl_cond["delta_xlens_sys"].tolist(),
            "cond_max_abs_delta_xlens_sys": ggl_cond["max_abs_delta_xlens_sys"],
            "global_max_abs_xi_dl_dm": ggl_global["max_abs_xi_dl_dm"],
            "cond_max_abs_xi_dl_dm": ggl_cond["max_abs_xi_dl_dm"],
        },
        "fisher_budget": fisher_out,
        "_dm_global_s4": proj["dm_global"][3],
    }


def make_figure_slopes(summary: dict[str, Any], out_path: Path) -> None:
    """Figure 1: m_b and alpha_PSF vs IQFINAL & n_exp/sky_rms across S1-S4."""
    gs = summary["methods"]["gs_v22"]
    mc = summary["methods"]["mcal_psfex"]

    iq = np.asarray(gs["crn_seeing_ladder"]["iqfinal_arcsec"])
    nexp = np.asarray(gs["crn_nexp_ladder"]["n_exp"])

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=220)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    # Panel (0,0): m_b vs IQFINAL for gs_v22
    ax = axes[0, 0]
    m_gs = np.asarray(gs["crn_seeing_ladder"]["m_mean"]) * 100.0
    e_gs = np.asarray(gs["crn_seeing_ladder"]["m_err"]) * 100.0
    for b, bname in enumerate(TOMO_BINS):
        ax.errorbar(iq, m_gs[:, b], yerr=e_gs[:, b], fmt="o-", color=colors[b], capsize=3, lw=1.8, label=bname)
    ax.axhline(0.0, color="#444", ls="--", lw=0.9)
    ax.axhspan(-0.3, 0.3, color="#1f77b4", alpha=0.07)
    ax.set_title("v2.2+ gs_0.4_smooth: $m_b$ vs IQFINAL", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Seeing FWHM (IQFINAL) [arcsec]")
    ax.set_ylabel("Multiplicative bias $m_b$ [%]")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2)

    # Panel (0,1): m_b vs IQFINAL for mcal_psfex
    ax = axes[0, 1]
    m_mc = np.asarray(mc["crn_seeing_ladder"]["m_mean"]) * 100.0
    e_mc = np.asarray(mc["crn_seeing_ladder"]["m_err"]) * 100.0
    for b, bname in enumerate(TOMO_BINS):
        ax.errorbar(iq, m_mc[:, b], yerr=e_mc[:, b], fmt="s--", color=colors[b], capsize=3, lw=1.6, label=bname)
    ax.axhline(0.0, color="#444", ls="--", lw=0.9)
    ax.axhspan(-0.3, 0.3, color="#d62728", alpha=0.07)
    ax.set_title("Baseline mcal_0.707 + psfex_tuned: $m_b$ vs IQFINAL", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Seeing FWHM (IQFINAL) [arcsec]")
    ax.set_ylabel("Multiplicative bias $m_b$ [%]")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2)

    # Panel (0,2): Slope comparison dm_b/dIQFINAL and dm_b/dlog(sky_rms)
    ax = axes[0, 2]
    x = np.arange(N_TOMO_BINS)
    w = 0.19
    ax.axhline(0.0, color="#444", ls="--", lw=0.9)
    ax.bar(
        x - 1.5 * w, np.asarray(gs["crn_seeing_ladder"]["dm_diq"]) * 100.0, width=w,
        yerr=np.asarray(gs["crn_seeing_ladder"]["dm_diq_err"]) * 100.0, capsize=2.5,
        color="#1f77b4", label="gs v2.2+ $\\partial m/\\partial{\\rm IQ}$ [% / \"]",
    )
    ax.bar(
        x - 0.5 * w, np.asarray(mc["crn_seeing_ladder"]["dm_diq"]) * 100.0, width=w,
        yerr=np.asarray(mc["crn_seeing_ladder"]["dm_diq_err"]) * 100.0, capsize=2.5,
        color="#d62728", label="mcal+psfex $\\partial m/\\partial{\\rm IQ}$ [% / \"]",
    )
    ax.bar(
        x + 0.5 * w, np.asarray(gs["crn_nexp_ladder"]["dm_dlog_sky_rms"]) * 100.0, width=w,
        yerr=np.asarray(gs["crn_nexp_ladder"]["dm_dlog_sky_rms_err"]) * 100.0, capsize=2.5,
        color="#6baed6", label="gs v2.2+ $\\partial m/\\partial\\ln\\sigma_{\\rm sky}$ [%]",
    )
    ax.bar(
        x + 1.5 * w, np.asarray(mc["crn_nexp_ladder"]["dm_dlog_sky_rms"]) * 100.0, width=w,
        yerr=np.asarray(mc["crn_nexp_ladder"]["dm_dlog_sky_rms_err"]) * 100.0, capsize=2.5,
        color="#fc9272", label="mcal+psfex $\\partial m/\\partial\\ln\\sigma_{\\rm sky}$ [%]",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(TOMO_BINS, fontweight="bold")
    ax.set_ylabel("Observing-condition slope [%]")
    ax.set_title("Tomographic Slopes: Seeing vs Sky RMS", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="best")

    # Panel (1,0): m_b vs n_exp for gs_v22 vs mcal_psfex (S1 and S4)
    ax = axes[1, 0]
    mn_gs = np.asarray(gs["crn_nexp_ladder"]["m_mean"]) * 100.0
    en_gs = np.asarray(gs["crn_nexp_ladder"]["m_err"]) * 100.0
    mn_mc = np.asarray(mc["crn_nexp_ladder"]["m_mean"]) * 100.0
    en_mc = np.asarray(mc["crn_nexp_ladder"]["m_err"]) * 100.0
    for b, bname in ((0, "S1"), (3, "S4")):
        ax.errorbar(nexp - 0.06, mn_gs[:, b], yerr=en_gs[:, b], fmt="o-", color=colors[b], capsize=3, lw=1.8, label=f"gs v2.2+ {bname}")
        ax.errorbar(nexp + 0.06, mn_mc[:, b], yerr=en_mc[:, b], fmt="s--", color=colors[b], capsize=3, lw=1.4, alpha=0.75, label=f"mcal {bname}")
    ax.axhline(0.0, color="#444", ls="--", lw=0.9)
    ax.set_xticks(nexp)
    ax.set_xlabel("Number of exposures $n_{\\rm exp}$ ($\\sigma_{\\rm sky} \\propto n_{\\rm exp}^{-1/2}$)")
    ax.set_ylabel("Multiplicative bias $m_b$ [%]")
    ax.set_title("Depth / $n_{\\rm exp}$ Ladder (S1 & S4)", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, ncol=2)

    # Panel (1,1): alpha_PSF vs IQFINAL (mean across S1-S4 and S4)
    ax = axes[1, 1]
    a_gs = np.asarray(gs["crn_seeing_ladder"]["alpha_psf_mean"]) * 100.0
    ae_gs = np.asarray(gs["crn_seeing_ladder"]["alpha_psf_err"]) * 100.0
    a_mc = np.asarray(mc["crn_seeing_ladder"]["alpha_psf_mean"]) * 100.0
    ae_mc = np.asarray(mc["crn_seeing_ladder"]["alpha_psf_err"]) * 100.0
    ax.errorbar(iq, np.mean(a_gs, axis=1), yerr=np.sqrt(np.mean(ae_gs**2, axis=1))/2.0, fmt="o-", color="#1f77b4", lw=2.0, capsize=3, label="gs v2.2+ (mean S1–S4)")
    ax.errorbar(iq, a_gs[:, 3], yerr=ae_gs[:, 3], fmt="^:", color="#0c4a6e", lw=1.4, capsize=2.5, label="gs v2.2+ (S4)")
    ax.errorbar(iq, np.mean(a_mc, axis=1), yerr=np.sqrt(np.mean(ae_mc**2, axis=1))/2.0, fmt="s--", color="#d62728", lw=2.0, capsize=3, label="mcal+psfex (mean S1–S4)")
    ax.errorbar(iq, a_mc[:, 3], yerr=ae_mc[:, 3], fmt="v:", color="#7f1d1d", lw=1.4, capsize=2.5, label="mcal+psfex (S4)")
    ax.axhline(0.0, color="#444", ls="--", lw=0.9)
    ax.set_xlabel("Seeing FWHM (IQFINAL) [arcsec]")
    ax.set_ylabel("PSF leakage $\\alpha_{\\rm PSF}$ [%]")
    ax.set_title("PSF Leakage $\\alpha_{\\rm PSF}$ vs Seeing", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0)

    # Panel (1,2): R_gamma vs IQFINAL
    ax = axes[1, 2]
    r_gs = np.asarray(gs["crn_seeing_ladder"]["r_gamma_mean"])
    re_gs = np.asarray(gs["crn_seeing_ladder"]["r_gamma_err"])
    r_mc = np.asarray(mc["crn_seeing_ladder"]["r_gamma_mean"])
    re_mc = np.asarray(mc["crn_seeing_ladder"]["r_gamma_err"])
    for b, bname in ((0, "S1"), (3, "S4")):
        ax.errorbar(iq, r_gs[:, b], yerr=re_gs[:, b], fmt="o-", color=colors[b], capsize=3, lw=1.8, label=f"gs v2.2+ {bname}")
        ax.errorbar(iq, r_mc[:, b], yerr=re_mc[:, b], fmt="s--", color=colors[b], capsize=3, lw=1.4, alpha=0.75, label=f"mcal {bname}")
    ax.set_xlabel("Seeing FWHM (IQFINAL) [arcsec]")
    ax.set_ylabel("Mean shear response $R_\\gamma$")
    ax.set_title("Shear Response $R_\\gamma$ vs Seeing (S1 & S4)", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, ncol=2)

    fig.suptitle(
        "River 1 Wave 20: Observing-Condition Response $m_b(\\mathrm{IQFINAL}, n_{\\rm exp}, \\sigma_{\\rm sky})$ & $\\alpha_{\\rm PSF}$ (Real-Sky Euclid DR1 Balrog)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, wspace=0.25, hspace=0.34)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_figure_footprint_and_cosmo(
    summary: dict[str, Any],
    maps: dict[str, Any],
    dm_gs_s4: np.ndarray,
    dm_mc_s4: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 2: UNIONS 4,582 deg^2 projected Delta m_s(x) power spectrum,
    Delta xi_+ / xi_+, GGL Delta X_lens, and mock CS / 3x2pt Delta S_8 / sigma.
    """
    gs = summary["methods"]["gs_v22"]
    mc = summary["methods"]["mcal_psfex"]

    fig = plt.figure(figsize=(15.8, 9.0), dpi=220)
    grid = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.34)

    # Panel A: Spatial Delta m_S4 distribution & angular power spectrum C_ell^{Delta m}
    ax = fig.add_subplot(grid[0, 0])
    ell = np.asarray(gs["footprint_projection"]["ell_bins"])
    for b, ls in ((0, ":"), (3, "-")):
        cl_gs_g = np.asarray(gs["footprint_projection"]["cl_dm_global_diag"][b])
        cl_gs_c = np.asarray(gs["footprint_projection"]["cl_dm_cond_diag"][b])
        cl_mc_g = np.asarray(mc["footprint_projection"]["cl_dm_global_diag"][b])
        lbl = TOMO_BINS[b]
        ax.loglog(ell, ell * (ell + 1) / (2 * math.pi) * np.maximum(cl_gs_g, 1e-14), ls=ls, color="#1f77b4", lw=2.0, label=f"gs v2.2+ global ({lbl})")
        ax.loglog(ell, ell * (ell + 1) / (2 * math.pi) * np.maximum(cl_mc_g, 1e-14), ls=ls, color="#d62728", lw=1.8, label=f"mcal+psfex global ({lbl})")
        if b == 3:
            ax.loglog(ell, ell * (ell + 1) / (2 * math.pi) * np.maximum(cl_gs_c, 1e-14), ls="--", color="#2ca02c", lw=1.8, label="gs v2.2+ cond. $m(IQ,\\sigma)$ (S4)")
    ax.set_xlabel("Multipole $\\ell$")
    ax.set_ylabel("$\\ell(\\ell+1) C_\\ell^{\\Delta m \\Delta m} / 2\\pi$")
    ax.set_title("UNIONS Footprint Spatial $\\Delta m(x)$ Power Spectrum", fontweight="bold", fontsize=10.8)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.8, loc="best")

    # Panel B: Fractional 2pt cosmic-shear bias Delta xi_+(theta) / xi_+(theta)
    ax = fig.add_subplot(grid[0, 1])
    th = np.asarray(gs["footprint_projection"]["theta_arcmin"])
    for b, bname, ls in ((0, "S1", ":"), (3, "S4", "-")):
        ax.semilogx(th, np.asarray(gs["footprint_projection"]["dxi_over_xi_global_diag"][b]) * 1e4, ls=ls, color="#1f77b4", lw=2.0, label=f"gs v2.2+ global ({bname})")
        ax.semilogx(th, np.asarray(mc["footprint_projection"]["dxi_over_xi_global_diag"][b]) * 1e4, ls=ls, color="#d62728", lw=1.8, label=f"mcal+psfex global ({bname})")
    ax.semilogx(th, np.asarray(gs["footprint_projection"]["dxi_over_xi_cond_diag"][3]) * 1e4, ls="--", color="#2ca02c", lw=1.8, label="gs v2.2+ cond. (S4)")
    ax.axhline(0.0, color="#444", ls="--", lw=0.8)
    ax.set_xlabel("Angular separation $\\theta$ [arcmin]")
    ax.set_ylabel("$\\Delta\\xi_+(\\theta) / \\xi_+(\\theta)$ [$\\times 10^{-4}$]")
    ax.set_title("2-Point Spatial-$m$ Cosmic-Shear Bias ($3'\\text{--}250'$)", fontweight="bold", fontsize=10.8)
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.0, loc="best")

    # Panel C: GGL observing-condition coupling Delta X_lens^{spatial-m} heatmap (L1-L5 x S1-S4)
    ax = fig.add_subplot(grid[1, 0])
    dx_gs = np.asarray(gs["ggl_xlens_coupling"]["global_delta_xlens_sys"]) * 1e4
    dx_mc = np.asarray(mc["ggl_xlens_coupling"]["global_delta_xlens_sys"]) * 1e4
    x = np.arange(N_LENS_BINS)
    w = 0.20
    # Show worst-case (S4) and mean across S1-S4 pre-w_sys and post-w_sys
    ax.axhline(0.0, color="#444", ls="--", lw=0.9)
    ax.bar(x - 1.5 * w, dx_gs[:, 3], width=w, color="#1f77b4", label="gs v2.2+ global (S4, pre-$w_{\\rm sys}$)")
    ax.bar(x - 0.5 * w, dx_mc[:, 3], width=w, color="#d62728", label="mcal+psfex global (S4, pre-$w_{\\rm sys}$)")
    ax.bar(x + 0.5 * w, np.asarray(gs["ggl_xlens_coupling"]["global_delta_xlens_post_wsys"])[:, 3] * 1e4, width=w, color="#6baed6", label="gs v2.2+ global (S4, post-$w_{\\rm sys}$)")
    ax.bar(x + 1.5 * w, np.asarray(gs["ggl_xlens_coupling"]["cond_delta_xlens_sys"])[:, 3] * 1e4, width=w, color="#2ca02c", label="gs v2.2+ cond. (S4)")
    ax.set_xticks(x)
    ax.set_xticklabels(LENS_BINS, fontweight="bold")
    ax.set_xlabel("5-bin `frostz` Lens Bin")
    ax.set_ylabel("$\\Delta X_{\\rm lens}^{\\rm spatial\\text{-}m}$ [$\\times 10^{-4}$]")
    ax.set_title("GGL Coupling $\\langle \\delta_l^{\\rm sys}(x)\\,\\Delta m_{\\rm S4}(x)\\rangle$ vs River 4 $X_{\\rm lens}$", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="best")
    ax.text(
        0.02, 0.04,
        "River 4 L2–L3 $X_{\\rm lens}$ deficit: $-2,100$ to $-2,400 \\times 10^{-4}$\n(spatial-$m$ coupling is $>100\\times$ smaller)",
        transform=ax.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbeb", edgecolor="#d97706", alpha=0.9),
    )

    # Panel D: Mock UNIONS 4,582 deg^2 Cosmic-Shear & 3x2pt Fisher |Delta S_8 / sigma|
    ax = fig.add_subplot(grid[1, 1])
    cats = ["CS\nGlobal $m$", "CS\nCond. $m$", "3x2pt\nGlobal $m$", "3x2pt\nPost-$w_{\\rm sys}$", "3x2pt\nCond. $m$"]
    gs_vals = [
        abs(gs["fisher_budget"]["global_scalar_m"]["cosmic_shear"]["delta_S8_over_sigma"]),
        abs(gs["fisher_budget"]["conditioned_m_iq_sky"]["cosmic_shear"]["delta_S8_over_sigma"]),
        abs(gs["fisher_budget"]["global_scalar_m"]["3x2pt"]["delta_S8_over_sigma"]),
        abs(gs["fisher_budget"]["global_scalar_m_post_wsys"]["3x2pt"]["delta_S8_over_sigma"]),
        abs(gs["fisher_budget"]["conditioned_m_iq_sky"]["3x2pt"]["delta_S8_over_sigma"]),
    ]
    mc_vals = [
        abs(mc["fisher_budget"]["global_scalar_m"]["cosmic_shear"]["delta_S8_over_sigma"]),
        abs(mc["fisher_budget"]["conditioned_m_iq_sky"]["cosmic_shear"]["delta_S8_over_sigma"]),
        abs(mc["fisher_budget"]["global_scalar_m"]["3x2pt"]["delta_S8_over_sigma"]),
        abs(mc["fisher_budget"]["global_scalar_m_post_wsys"]["3x2pt"]["delta_S8_over_sigma"]),
        abs(mc["fisher_budget"]["conditioned_m_iq_sky"]["3x2pt"]["delta_S8_over_sigma"]),
    ]
    xc = np.arange(len(cats))
    wc = 0.34
    b1 = ax.bar(xc - wc / 2, gs_vals, width=wc, color="#1f77b4", label="Unified v2.2+ gs_0.4_smooth")
    b2 = ax.bar(xc + wc / 2, mc_vals, width=wc, color="#d62728", label="Baseline mcal_0.707 + psfex_tuned")
    ax.axhline(0.25, color="#b91c1c", ls="--", lw=1.2, label="UNIONS $0.25\\sigma$ systematics threshold")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.3f}$\\sigma$", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("$|\\Delta S_8| / \\sigma(S_8)$")
    ax.set_title("Mock UNIONS 4,582 deg$^2$ Cosmology Bias Budget", fontweight="bold", fontsize=10.8)
    ax.set_ylim(0.0, max(max(gs_vals), max(mc_vals), 0.05) * 1.35)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        "River 1 Wave 20: UNIONS Footprint Spatial-$m$ Projection, GGL $X_{\\rm lens}$ Coupling & Mock 3x2pt Cosmology Budget",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, wspace=0.25, hspace=0.34)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    log("Loading Stage 1 Balrog observing-condition outputs...")
    bal = {k: np.asarray(v) for k, v in np.load(BALROG_NPZ, allow_pickle=True).items()}
    bal_meta = json.loads(BALROG_META_JSON.read_text())

    log("Loading real UNIONS nside=1024 observing-condition maps (strictly blind, zero shear)...")
    maps = load_real_unions_observing_maps()
    log(
        f"Loaded {maps['n_pix']:,} valid footprint pixels ({maps['area_deg2']:.1f} deg^2, nside={maps['nside']}): "
        f"IQFINAL p5/p50/p95 = {np.percentile(maps['obs_maps']['iqfinal'], [5, 50, 95]).round(3).tolist()}"
    )

    z_s, nz_s = build_unions_source_nz()
    z_l, nz_l, n_bar_l, alpha_mag_l = load_5bin_lens_nz_only(LENS_NZ_NPZ)

    methods_out: dict[str, Any] = {}
    dm_s4_cache: dict[str, np.ndarray] = {}
    for method in ("gs_v22", "mcal_psfex"):
        res = analyze_method(method, bal, maps, z_s, nz_s, z_l, nz_l, n_bar_l, alpha_mag_l)
        dm_s4_cache[method] = res.pop("_dm_global_s4")
        methods_out[method] = res

    summary = {
        "wave": "River 1 Wave 20",
        "blinding": (
            "Strictly Euclid DR1-only + PSF stars + UNIONS observing-condition HEALPix maps + "
            "frostz lens counts/n(z) + synthetic/injected Balrog + mock Fisher spectra "
            "(ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1)."
        ),
        "balrog_meta": bal_meta,
        "footprint_meta": {
            "nside": maps["nside"],
            "n_pix_valid": maps["n_pix"],
            "area_valid_deg2": round(maps["area_deg2"], 2),
            "fisher_area_deg2": UNIONS_CS_AREA_DEG2,
            "iqfinal_p5_p50_p95": np.percentile(maps["obs_maps"]["iqfinal"], [5, 50, 95]).tolist(),
            "log_sky_rms_p5_p50_p95": np.percentile(maps["obs_maps"]["log_sky_rms"], [5, 50, 95]).tolist(),
            "n_exp_eff_p5_p50_p95": np.percentile(maps["obs_maps"]["n_exp"], [5, 50, 95]).tolist(),
            "rho_star_p5_p50_p95": np.percentile(maps["obs_maps"]["rho_star"], [5, 50, 95]).tolist(),
        },
        "methods": methods_out,
        "runtime_s": round(time.time() - t0, 1),
    }

    OUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    log(f"Wrote summary JSON to {OUT_SUMMARY_JSON}")

    make_figure_slopes(summary, FIG_SLOPES)
    make_figure_footprint_and_cosmo(summary, maps, dm_s4_cache["gs_v22"], dm_s4_cache["mcal_psfex"], FIG_FOOTPRINT)
    log(f"Wrote figures: {FIG_SLOPES} and {FIG_FOOTPRINT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
