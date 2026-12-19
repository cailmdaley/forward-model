#!/usr/bin/env python3
"""Generate publication-grade PNG figures for Curiosity Delta Burst 20."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_survey_and_dr1_aniso.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_shear_and_galsim.json")
MAP_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst20_survey_dcr_map_nside256.npz")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

FIG1_PATH = FIG_DIR / "delta_b20_multiepoch_dcr_survey_and_stars.png"
FIG2_PATH = FIG_DIR / "delta_b20_astrometric_eb_anisoplanatism_and_shear.png"


def make_figure_1(s1: dict, s2: dict) -> None:
    """Figure 1: Survey-wide 16,872-exposure DCR dispersion map & Euclid DR1 pure-star detection."""
    m = np.load(MAP_NPZ)
    ra = m["ra_deg"]
    dec = m["dec_deg"]
    tr_sigma = m["tr_sigma"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=160)
    fig.suptitle(
        "Curiosity Delta Burst 20: Multi-Epoch DCR Coadd Dispersion Across 16,872 UNIONS Exposures & Euclid DR1 Pure Stars",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: Survey footprint map of Tr(Sigma_DCR)
    ax = axes[0, 0]
    vmax = float(np.percentile(tr_sigma, 98))
    sc = ax.scatter(
        ra, dec, c=np.clip(tr_sigma, 0.0, vmax), s=1.2, cmap="magma",
        rasterized=True, vmin=0.0, vmax=vmax,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.92)
    cbar.set_label(r"$\mathrm{Tr}(\Sigma_{\rm DCR}) = \mathrm{Var}[\tan z \sin q] + \mathrm{Var}[\tan z \cos q]$", fontsize=9.5)
    g_dcr = s1["part_a_survey_wide_dcr"]["global_nexp_ge2"]
    ax.set_xlabel("RA [deg]", fontsize=10)
    ax.set_ylabel("Dec [deg]", fontsize=10)
    ax.set_xlim(360, 0)
    ax.set_title(
        f"(a) UNIONS Footprint ({g_dcr['area_deg2']:.0f} deg², $N_{{\\rm exp}}\\geq 2$)\n"
        f"Mean $\\mathrm{{Tr}}(\\Sigma_{{\\rm DCR}})={g_dcr['mean_tr_sigma']:.3f}$, "
        f"p95 $={g_dcr['p95_tr_sigma']:.3f}$",
        fontsize=10.5,
    )
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Stratification by Dec — multi-epoch Tr(Sigma_DCR) vs static <tan^2 z> & anisotropy
    ax = axes[0, 1]
    by_dec = s1["part_a_survey_wide_dcr"]["by_dec"]
    labels = list(by_dec.keys())
    x = np.arange(len(labels))
    tr_vals = [by_dec[k]["mean_tr_sigma"] for k in labels]
    sxx_vals = [by_dec[k]["mean_sigma_xx"] for k in labels]
    syy_vals = [by_dec[k]["mean_sigma_yy"] for k in labels]
    stat_vals = [by_dec[k]["mean_static_tanz2"] for k in labels]

    w = 0.25
    ax.bar(x - w, sxx_vals, width=w, color="#1f77b4", label=r"Multi-epoch $\Sigma_{xx}$ (E–W)")
    ax.bar(x, syy_vals, width=w, color="#d62728", label=r"Multi-epoch $\Sigma_{yy}$ (N–S)")
    ax.bar(x + w, stat_vals, width=w, color="#7f7f7f", alpha=0.55, label=r"Static single-epoch $\langle \tan^2 z \rangle$")
    ax.plot(x - 0.5 * w, tr_vals, "ko-", ms=5, lw=1.4, label=r"Total multi-epoch $\mathrm{Tr}(\Sigma_{\rm DCR})$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Dimensionless DCR Variance / Moment", fontsize=10)
    ax.set_title("(b) Multi-Epoch Dispersion vs Static $\\langle\\tan^2 z\\rangle$ by Declination", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.3, ls=":")

    # Panel C: Direct Euclid DR1 pure-star single-exposure DCR vector & multi-epoch scatter
    ax = axes[1, 0]
    dcr_v = s1["part_b_euclid_dr1_empirical"]["direct_single_exp_dcr_vector"]
    me_sc = s1["part_b_euclid_dr1_empirical"]["multiepoch_star_scatter"]["by_color_bright_snr100"]

    c_keys = [k for k in ("blue_gr_lt_0.6", "mid_0.6_1.1", "red_gr_ge_1.1") if k in me_sc]
    c_labels = {"blue_gr_lt_0.6": "Blue\n(g-r < 0.6)", "mid_0.6_1.1": "Mid\n(0.6–1.1)", "red_gr_ge_1.1": "Red\n(g-r ≥ 1.1)"}
    xc = np.arange(len(c_keys))
    rms_raw = [me_sc[k]["rms_astrom_tot_arcsec"] * 1000.0 for k in c_keys]
    rms_corr = [me_sc[k]["rms_astrom_tot_dcr_corr_arcsec"] * 1000.0 for k in c_keys]
    rms_lo = [me_sc[k]["rms_low_tr_arcsec"] * 1000.0 for k in c_keys]
    rms_hi = [me_sc[k]["rms_high_tr_arcsec"] * 1000.0 for k in c_keys]

    w2 = 0.20
    ax.bar(xc - 1.5 * w2, rms_lo, width=w2, color="#4daf4a", label=r"Low $\mathrm{Tr}(\Sigma_{\rm DCR})$")
    ax.bar(xc - 0.5 * w2, rms_hi, width=w2, color="#e41a1c", label=r"High $\mathrm{Tr}(\Sigma_{\rm DCR})$")
    ax.bar(xc + 0.5 * w2, rms_raw, width=w2, color="#377eb8", label="All (raw affine)")
    ax.bar(xc + 1.5 * w2, rms_corr, width=w2, color="#984ea3", label="After DCR model corr.")
    ax.set_xticks(xc)
    ax.set_xticklabels([c_labels[k] for k in c_keys], fontsize=9.5)
    ax.set_ylabel("Multi-Epoch Centroid RMS [mas]", fontsize=10)
    ax.set_ylim(0.0, 22.0)
    ax.set_title(
        f"(c) Euclid DR1 Bright Pure Stars (SNR≥100): Direct DCR Detection\n"
        f"$k_{{\\rm NS}}={dcr_v['k_ns_arcsec_per_mag_tanz']:+.4f}$, "
        f"$k_{{\\rm EW}}={dcr_v['k_ew_arcsec_per_mag_tanz']:+.4f}$ \"/[mag·tan z] "
        f"({abs(dcr_v['k_vec_snr']):.0f}σ)",
        fontsize=10.0,
    )
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3, ls=":")

    # Panel D: Predicted coadd Delta T / T and |Delta e_1| across S1-S4
    ax = axes[1, 1]
    bins = ["S1", "S2", "S3", "S4"]
    xb = np.arange(len(bins))
    prop_mean = s2["multiepoch_dcr_shear_propagation"]["survey_mean"]["bins"]
    prop_p95 = s2["multiepoch_dcr_shear_propagation"]["p95_high_dispersion_tile"]["bins"]
    prop_dec = s2["multiepoch_dcr_shear_propagation"]["dec_lt_35_worst"]["bins"]

    dt_mean = [prop_mean[b]["delta_t_over_t_psf"] * 100.0 for b in bins]
    dt_p95 = [prop_p95[b]["delta_t_over_t_psf"] * 100.0 for b in bins]
    dt_dec = [prop_dec[b]["delta_t_over_t_psf"] * 100.0 for b in bins]

    w3 = 0.25
    ax.bar(xb - w3, dt_mean, width=w3, color="#1f77b4", label="Survey Mean")
    ax.bar(xb, dt_dec, width=w3, color="#ff7f0e", label="Dec < 35° Mean")
    ax.bar(xb + w3, dt_p95, width=w3, color="#d62728", label="95th-Percentile Tile")
    ax.set_xticks(xb)
    ax.set_xticklabels(bins, fontsize=10)
    ax.set_ylabel(r"Multi-Epoch DCR Coadd $\Delta T / T_{\rm PSF}$ [%]", fontsize=10)
    ax.set_title("(d) Predicted Multi-Epoch DCR Coadd PSF Broadening ($S_1$–$S_4$)", fontsize=10.5)
    ax.legend(fontsize=8.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.3, ls=":")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=160)
    plt.close(fig)
    print(f"Saved {FIG1_PATH}")


def make_figure_2(s1: dict, s2: dict) -> None:
    """Figure 2: Astrometric E/B-mode anisoplanatism (0.2'-30'), shear budgets, & 5-exp GalSim."""
    eb = s1["part_b_euclid_dr1_empirical"]["astrometric_2pt_eb_modes"]
    aff = eb["affine_subtracted"]
    sh = eb["shift_subtracted"]
    good_s = eb["good_seeing_affine"]
    poor_s = eb["poor_seeing_affine"]
    xnull = eb["cross_exposure_null_control"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=160)
    fig.suptitle(
        "Curiosity Delta Burst 20: Single-Exposure Astrometric E/B-Mode Anisoplanatism & UNIONS S1–S4 Shear Propagation",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    # Panel A: Spin-1 E/B-mode 2pt correlation (affine-subtracted) + cross-exposure null
    ax = axes[0, 0]
    th = np.asarray(aff["theta_arcmin"])
    xe = np.asarray(aff["xi_E_arcsec2"]) * 1e6  # mas^2
    xe_se = np.asarray(aff["xi_E_se"]) * 1e6
    xb = np.asarray(aff["xi_B_arcsec2"]) * 1e6
    xb_se = np.asarray(aff["xi_B_se"]) * 1e6
    th_x = np.asarray(xnull["theta_arcmin"])
    xe_x = np.asarray(xnull["xi_E_arcsec2"]) * 1e6

    ax.errorbar(th, xe, yerr=xe_se, fmt="o-", color="#1f77b4", ms=5, lw=1.6, capsize=2.5,
                label=r"Same-exp $\xi_E(\theta)$ (affine-sub, curl-free atmo)")
    ax.errorbar(th * 1.04, xb, yerr=xb_se, fmt="s--", color="#d62728", ms=4.5, lw=1.4, capsize=2.5,
                label=r"Same-exp $\xi_B(\theta)$ (affine-sub, div-free curl)")
    ax.plot(th_x, xe_x, "^:", color="#2ca02c", ms=4.5, lw=1.3,
            label=r"Cross-exp null $\xi_E^{\rm cross}(\theta)$ (static WCS)")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel(r"Angular Separation $\theta$ [arcmin]", fontsize=10)
    ax.set_ylabel(r"Astrometric 2pt Correlation [$\mathrm{mas}^2$]", fontsize=10)
    ax.set_title(
        f"(a) Single-Exposure Astrometric E/B-Modes vs Euclid DR1 VIS\n"
        f"({aff['n_exposures']} exposures; $\\sigma_{{\\rm atmo}}={aff['sigma_atmo_axis_mas']:.1f}$ mas/axis)",
        fontsize=10.2,
    )
    ax.legend(fontsize=8.3, loc="upper right", frameon=True)
    ax.grid(True, which="both", alpha=0.25, ls=":")

    # Panel B: Seeing stratification & shift-subtracted vs affine-subtracted
    ax = axes[0, 1]
    ax.errorbar(np.asarray(poor_s["theta_arcmin"]), np.asarray(poor_s["xi_E_arcsec2"]) * 1e6,
                yerr=np.asarray(poor_s["xi_E_se"]) * 1e6, fmt="o-", color="#d62728", ms=4.5, capsize=2,
                label=f"Poor seeing ($T_{{\\rm PSF}}\\geq$med): $\\sigma_{{\\rm atmo}}={poor_s['sigma_atmo_axis_mas']:.1f}$ mas")
    ax.errorbar(np.asarray(good_s["theta_arcmin"]) * 1.04, np.asarray(good_s["xi_E_arcsec2"]) * 1e6,
                yerr=np.asarray(good_s["xi_E_se"]) * 1e6, fmt="s-", color="#1f77b4", ms=4.5, capsize=2,
                label=f"Good seeing ($T_{{\\rm PSF}}<$med): $\\sigma_{{\\rm atmo}}={good_s['sigma_atmo_axis_mas']:.1f}$ mas")
    ax.plot(np.asarray(sh["theta_arcmin"]), np.asarray(sh["xi_E_arcsec2"]) * 1e6, "d:", color="#9467bd", ms=4, lw=1.3,
            label=f"Shift-only sub: $\\sigma_{{\\rm atmo}}={sh['sigma_atmo_axis_mas']:.1f}$ mas")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel(r"Angular Separation $\theta$ [arcmin]", fontsize=10)
    ax.set_ylabel(r"Astrometric E-Mode $\xi_E(\theta)$ [$\mathrm{mas}^2$]", fontsize=10)
    ax.set_title("(b) Seeing Dependence & WCS Affine vs Shift Subtraction", fontsize=10.5)
    ax.legend(fontsize=8.3, loc="upper right", frameon=True)
    ax.grid(True, which="both", alpha=0.25, ls=":")

    # Panel C: UNIONS S1-S4 Shear Budgets (|Delta m| and |Delta c_1|)
    ax = axes[1, 0]
    bins = ["S1", "S2", "S3", "S4"]
    xb_i = np.arange(len(bins))
    pm = s2["multiepoch_dcr_shear_propagation"]["survey_mean"]["bins"]
    p95 = s2["multiepoch_dcr_shear_propagation"]["p95_high_dispersion_tile"]["bins"]

    dm_mcal = [abs(pm[b]["dm_metacal"]) * 100.0 for b in bins]
    dm_gs = [abs(pm[b]["dm_genshear"]) * 100.0 for b in bins]
    dm_p95_gs = [abs(p95[b]["dm_genshear"]) * 100.0 for b in bins]

    w = 0.24
    ax.bar(xb_i - w, dm_mcal, width=w, color="#1f77b4", label=r"$|\Delta m|$ metacal (survey mean)")
    ax.bar(xb_i, dm_gs, width=w, color="#ff7f0e", label=r"$|\Delta m|$ genshear (survey mean)")
    ax.bar(xb_i + w, dm_p95_gs, width=w, color="#d62728", label=r"$|\Delta m|$ genshear (p95 tile)")
    ax.axhline(0.30, color="k", ls="--", lw=1.5, label="UNIONS 0.30% $|\\Delta m|$ budget")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.0)
    ax.set_xticks(xb_i)
    ax.set_xticklabels(bins, fontsize=10)
    ax.set_ylabel(r"Multiplicative Shear Bias $|\Delta m|$ [%]", fontsize=10)
    ax.set_title(
        f"(c) Multi-Epoch DCR Shear Bias vs UNIONS 0.3% Budget\n"
        f"(All bins & p95 tiles pass; max $|\\Delta c|={s2['multiepoch_dcr_shear_propagation']['p95_high_dispersion_tile']['max_abs_dc_genshear']*1e4:.2f}\\times 10^{{-4}}$ vs $3\\times 10^{{-4}}$)",
        fontsize=9.8,
    )
    ax.legend(fontsize=8.2, loc="lower right", frameon=True)
    ax.grid(axis="y", which="both", alpha=0.25, ls=":")

    # Panel D: Paired-CRN 5-exposure GalSim verification
    ax = axes[1, 1]
    gs = s2["galsim_5exp_coadd_vs_joint"]
    scens = ["unions_median_S4_blue", "unions_p95_S4_blue", "extreme_stress_tr1p0_blue"]
    slabels = ["UNIONS Median\n(S4 blue)", "UNIONS p95 Tile\n(S4 blue)", "Extreme Stress\n(Tr=1.0, Δ(g-r)=-1.1)"]
    xs = np.arange(len(scens))

    nv_dm = [abs(gs[k]["modes"]["coadd_naive"]["delta_m_vs_dcr_shifted"]) * 100.0 for k in scens]
    nv_err = [gs[k]["modes"]["coadd_naive"]["delta_m_err"] * 100.0 for k in scens]
    jt_dm = [abs(gs[k]["modes"]["joint_single_epoch"]["delta_m_vs_dcr_shifted"]) * 100.0 for k in scens]
    jt_err = [gs[k]["modes"]["joint_single_epoch"]["delta_m_err"] * 100.0 for k in scens]
    nv_dc1 = [abs(gs[k]["modes"]["coadd_naive"]["delta_c1_vs_dcr_shifted"]) * 1e4 for k in scens]

    w4 = 0.28
    ax.bar(xs - 0.5 * w4, nv_dm, yerr=nv_err, width=w4, color="#d62728", capsize=3,
           label="Naive SWarp coadd $|\\Delta m|$ [%]")
    ax.bar(xs + 0.5 * w4, np.maximum(jt_dm, 1e-5), yerr=jt_err, width=w4, color="#2ca02c", capsize=3,
           label="Joint single-epoch fit $|\\Delta m|$ [%]")
    ax.axhline(0.30, color="k", ls="--", lw=1.5, label="UNIONS 0.30% budget")
    for idx_s, dc_val in enumerate(nv_dc1):
        y_txt = max(nv_dm[idx_s], 1e-3) * (1.85 if idx_s == 2 else 1.35)
        ax.text(xs[idx_s] - 0.5 * w4, y_txt,
                f"$|\\Delta c_1|={dc_val:.2f}\\times 10^{{-4}}$", ha="center", fontsize=8.0, color="#8b0000")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 2.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=9.2)
    ax.set_ylabel(r"GalSim 5-Exposure $|\Delta m|$ [%]", fontsize=10)
    ax.set_title("(d) Paired-CRN 5-Exposure GalSim: Naive Coadd vs Joint Single-Epoch", fontsize=10.2)
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)
    ax.grid(axis="y", which="both", alpha=0.25, ls=":")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(FIG2_PATH, dpi=160)
    plt.close(fig)
    print(f"Saved {FIG2_PATH}")


def main() -> None:
    with open(STAGE1_JSON) as f:
        s1 = json.load(f)
    with open(STAGE2_JSON) as f:
        s2 = json.load(f)
    make_figure_1(s1, s2)
    make_figure_2(s1, s2)


if __name__ == "__main__":
    main()
