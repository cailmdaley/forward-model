#!/usr/bin/env python3
"""Generate publication-quality figures for Curiosity Delta Burst 12:
  1. delta_burst12_bfe_vs_chromaticity_decomposition.png
  2. delta_burst12_empirical_dm_chrom_closure.png
  3. delta_burst12_footprint_cl_and_xip_bias.png

STRICT HARD BLINDING WALL:
- Star catalogs, Euclid DR1 purity, synthetic 90-deg CRN GalSim sims, and analytic theory C_ell ONLY.
- ZERO real galaxy shear (e1, e2), ZERO real galaxy-galaxy E-mode shear auto-spectra or cosmology.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def make_fig1_bfe_vs_chromaticity(s1: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    hl = s1["bfe_vs_chromaticity_headline"]
    curve = s1["gr_14bin_curve"]
    alpha_all = s1["alpha_eff_fits"]["all_stars_np_ctrl"]["alpha_eff"]

    # Panel A: 14-bin dT/T(g-r) raw vs BFE-deconfounded vs faint vs alpha_eff vs Kolmogorov
    ax = axes[0]
    gr_m = np.array([r["gr_mid"] for r in curve])
    dt_raw = 1e3 * np.array([r["dt_raw_mean"] for r in curve])
    dt_ctrl = 1e3 * np.array([r["dt_ctrl_mean"] for r in curve])
    dt_faint = 1e3 * np.array([r["dt_faint_mean"] for r in curve])
    dt_kolm = 1e3 * np.array([r["dt_kolmogorov_model"] for r in curve])
    dt_emp = 1e3 * np.array([r["dt_alpha_eff_model"] for r in curve])
    # Anchor all curves to zero at gr ~ 0.95 for clean visual slope comparison
    i_ref = int(np.argmin(np.abs(gr_m - 0.95)))
    ax.plot(gr_m, dt_raw - dt_raw[i_ref], "o--", color="#94a3b8", lw=1.6, ms=4.5,
            label=f"Raw ({1e3*hl['raw_dt_slope_per_mag']:.2f}e-3/mag)")
    ax.plot(gr_m, dt_ctrl - dt_ctrl[i_ref], "s-", color="#0f766e", lw=2.3, ms=5.5,
            label=f"BFE-deconfounded ({1e3*hl['np_mag_ctrl_dt_slope_per_mag']:.2f}e-3/mag, {100*hl['true_chromatic_fraction']:.1f}%)")
    ax.plot(gr_m, dt_faint - dt_faint[i_ref], "^:", color="#0284c7", lw=1.6, ms=4.5,
            label=f"Faint MAG 20.5-22 ({1e3*hl['faint_20p5_22_ctrl_slope']:.2f}e-3/mag)")
    ax.plot(gr_m, dt_emp - dt_emp[i_ref], "-", color="#dc2626", lw=2.0,
            label=f"Pickles+DCR $\\alpha_{{\\rm eff}}={alpha_all:.3f}$")
    ax.plot(gr_m, dt_kolm - dt_kolm[i_ref], "--", color="#1e293b", lw=1.8,
            label=r"Kolmogorov $\alpha=-0.20$ + DCR (-6.32e-3/mag)")
    ax.axvline(1.15, color="#f59e0b", ls=":", lw=1.3, alpha=0.8)
    ax.text(1.17, 6.2, "M-dwarf\nregime", fontsize=8.5, color="#b45309")
    ax.axhline(0.0, color="#cbd5e1", lw=0.8)
    ax.set_xlabel("MegaCam Star $(g - r)$ [AB mag]")
    ax.set_ylabel(r"$(T_{\rm star} - T_{\rm PSF})/T_{\rm PSF}$ rel. to $g-r=0.95$ [$\times 10^{-3}$]")
    ax.set_title("A. 7.64M Stars: 91.8% True Chromaticity")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel B: Fine magnitude-stratified chromatic slopes + BFE profile
    ax = axes[1]
    ms = s1["mag_stratified_chromatic_slopes"]
    m_mid = np.array([r["mag_mid"] for r in ms])
    sl_all = 1e3 * np.array([r["slope_dt_dgr"] for r in ms])
    se_all = 1e3 * np.array([r["slope_dt_dgr_se"] for r in ms])
    sl_blue = 1e3 * np.array([r["slope_dt_dgr_blue"] for r in ms])
    sl_mdw = 1e3 * np.array([r["slope_dt_dgr_mdwarf"] for r in ms])
    ax.errorbar(m_mid, sl_all, yerr=se_all, fmt="o-", color="#0f766e", lw=2.0, ms=4.5, label="All stars ($0<g-r<1.8$)")
    ax.plot(m_mid, sl_blue, "s--", color="#2563eb", lw=1.7, ms=4.0, label="Blue/solar ($0.25<g-r<1.05$)")
    ax.plot(m_mid, sl_mdw, "d:", color="#dc2626", lw=1.7, ms=4.0, label="M-dwarfs ($1.15<g-r<1.60$)")
    ax.axhline(-6.316, color="#1e293b", ls="--", lw=1.4, label="Kolmogorov + DCR (-6.32)")
    ax.axhline(1e3 * hl["np_mag_ctrl_dt_slope_per_mag"], color="#0f766e", ls=":", lw=1.2, alpha=0.8)
    ax.set_xlabel("Exposure Star Magnitude `MAG` [r-band]")
    ax.set_ylabel(r"Within-Mag Chromatic Slope $d(\Delta T/T)/d(g-r)$ [$\times 10^{-3}$/mag]")
    ax.set_title(f"B. Within-Magnitude Chromaticity (BFE Confound = {100*hl['bfe_confound_fraction']:.1f}%)")
    ax.legend(loc="center left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel C: Physical Mechanism — Seeing 1/T_PSF scaling, Focal Plane flatness, Euclid DR1 clean stars
    ax = axes[2]
    sq = s1["seeing_quartile_strat"]
    inv_t = np.array([1.0 / r["t_psf_med"] for r in sq])
    s_q = 1e3 * np.array([r["slope_dt_dgr_ctrl"] for r in sq])
    se_q = 1e3 * np.array([r["slope_dt_dgr_ctrl_se"] for r in sq])
    # Fit a_atm + b_opt * (1/T_PSF)
    coef_t = np.polyfit(inv_t, s_q, 1)
    x_line = np.linspace(2.5, 9.0, 50)
    ax.errorbar(inv_t, s_q, yerr=se_q, fmt="o", color="#0f766e", ms=7, lw=2, capsize=3,
                label="Seeing quartiles Q1-Q4 (exposure-level)")
    ax.plot(x_line, np.polyval(coef_t, x_line), "-", color="#0f766e", lw=1.8,
            label=f"Fit: ${coef_t[1]:.2f} {coef_t[0]:+.2f}/T_{{\\rm PSF}}$")
    for r in sq:
        ax.annotate(f"FWHM {r['fwhm_med_arcsec']:.2f}\"", (1.0 / r["t_psf_med"], 1e3 * r["slope_dt_dgr_ctrl"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, color="#0f766e")
    # Overlay Euclid DR1 clean-star point (plp>0.90, ZERO Q1) at median 1/T_PSF ~ 5.5
    dr1 = s1["euclid_dr1_north_h225_xcheck"]
    ax.errorbar([5.55], [1e3 * dr1["dr1_clean_ctrl_slope"]], yerr=[1e3 * dr1["dr1_clean_ctrl_se"]],
                fmt="*", color="#dc2626", ms=11, capsize=3,
                label=f"Euclid DR1 clean ({dr1['n_dr1_clean_plp_gt_0p90']//1000}k, {100*dr1['purity_plp_gt_0p90']:.1f}% pure)")
    ax.axhline(-6.316, color="#1e293b", ls="--", lw=1.3, label="Kolmogorov + DCR (-6.32)")
    ax.set_xlabel(r"Inverse Seeing Size $1 / T_{\rm PSF}$ [arcsec$^{-2}$]")
    ax.set_ylabel(r"Mag-Controlled $d(\Delta T/T)/d(g-r)$ [$\times 10^{-3}$/mag]")
    ax.set_title("C. Seeing $1/T_{\\rm PSF}$ Scaling + Euclid DR1 Purity Check")
    ax.set_xlim(2.5, 9.0)
    ax.set_ylim(-17.0, -5.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2)
    ax.grid(alpha=0.22)

    fig.subplots_adjust(wspace=0.30)
    fig.suptitle(
        "Delta Burst 12: BFE vs True MegaCam Chromaticity on 7.64M Real UNIONS PSFEx Stars (+ Euclid DR1 184 deg$^2$, Zero Q1)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "delta_burst12_bfe_vs_chromaticity_decomposition.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_empirical_dm_closure(s2: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    sims = s2["sims"]
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    alpha_emp = s2["meta"]["alpha_empirical_bfe_deconfounded"]

    # Panel A: Uncorrected vs 1-color vs Global 2-color vs Tomographic 2-color (Empirical MegaCam alpha_eff)
    ax = axes[0]
    w = 0.16
    kolm_raw = [1e3 * sims[f"kolm_dz002_{b}_megacam_all_2col_tomo"]["dm_chrom_realistic"] for b in bins]
    kolm_2c = [1e3 * sims[f"kolm_dz002_{b}_megacam_all_2col_tomo"]["dm_chrom_corrected"] for b in bins]
    emp_raw = [1e3 * sims[f"emp_{b}_megacam_all_2col_tomo"]["dm_chrom_realistic"] for b in bins]
    emp_raw_e = [1e3 * sims[f"emp_{b}_megacam_all_2col_tomo"]["dm_chrom_realistic_err"] for b in bins]
    emp_1c = [1e3 * sims[f"emp_{b}_megacam_all_1col"]["dm_chrom_corrected"] for b in bins]
    emp_1c_e = [1e3 * sims[f"emp_{b}_megacam_all_1col"]["dm_chrom_corrected_err"] for b in bins]
    emp_2cg = [1e3 * sims[f"emp_{b}_megacam_all_2col_global"]["dm_chrom_corrected"] for b in bins]
    emp_2ct = [1e3 * sims[f"emp_{b}_megacam_all_2col_tomo"]["dm_chrom_corrected"] for b in bins]
    emp_2ct_e = [1e3 * sims[f"emp_{b}_megacam_all_2col_tomo"]["dm_chrom_corrected_err"] for b in bins]

    ax.axhspan(-3.0, 3.0, color="#fef3c7", alpha=0.35, label=r"UNIONS $\pm 0.3\%$ shear budget")
    ax.axhspan(-0.5, 0.5, color="#dcfce7", alpha=0.55, label=r"$\pm 0.05\%$ closure target")
    ax.axhline(0.0, color="#475569", lw=0.9)

    ax.bar(x - 2 * w, kolm_raw, width=w, color="#94a3b8", edgecolor="#475569", label=r"Kolm. $\alpha=-0.20$ uncorr.")
    ax.bar(x - 1 * w, emp_raw, width=w, yerr=emp_raw_e, color="#dc2626", edgecolor="#7f1d1d", capsize=2,
           label=f"Empirical $\\alpha_{{\\rm eff}}={alpha_emp:.3f}$ uncorr.")
    ax.bar(x + 0 * w, emp_1c, width=w, yerr=emp_1c_e, color="#f59e0b", edgecolor="#92400e", capsize=2,
           label=r"Emp. + 1-col $\delta T(g-r)$")
    ax.bar(x + 1 * w, emp_2cg, width=w, color="#3b82f6", edgecolor="#1e3a8a",
           label=r"Emp. + Global 2-col $\delta T(g-r,r-i)$")
    ax.bar(x + 2 * w, emp_2ct, width=w, yerr=emp_2ct_e, color="#0f766e", edgecolor="#134e4a", capsize=2,
           label=r"Emp. + Tomo 2-col $\delta T(g-r,r-i|S_b)$")

    # Annotate Kolmogorov dz=0.02 S2 closure
    ax.plot(x + 2 * w, kolm_2c, "k*", ms=8, label=r"Kolm. $dz=0.02$ Tomo 2-col")

    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylim(-4.3, 6.1)
    ax.set_ylabel(r"Chromatic PSF Multiplicative Bias $\Delta m_{\rm chrom}$ [$\times 10^{-3}$]")
    ax.set_title("A. Definitive Empirical-MegaCam $\\Delta m_{\\rm chrom}$ & $dz=0.02$ Closure")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.0)
    ax.grid(axis="y", alpha=0.22)

    # Panel B: Galactic-latitude |b| drift (low -> mid -> high |b|) uncorrected vs tomographic 2-color
    ax = axes[1]
    zones = ["low_b", "mid_b", "high_b"]
    z_x = np.arange(len(zones))
    z_lbl = ["Low $|b|<45^\\circ$\n($b_{\\rm med}=32^\\circ$)", "Mid $45-65^\\circ$\n($b_{\\rm med}=53^\\circ$)", "High $|b|\\geq 65^\\circ$\n($b_{\\rm med}=72^\\circ$)"]
    colors = {"S1": "#2563eb", "S2": "#9333ea", "S3": "#dc2626", "S4": "#059669"}
    ax.axhspan(-3.0, 3.0, color="#fef3c7", alpha=0.35)
    ax.axhspan(-0.5, 0.5, color="#dcfce7", alpha=0.55)
    ax.axhline(0.0, color="#475569", lw=0.9)

    for b in bins:
        y_u = [1e3 * sims[f"emp_{b}_{zn}_2col_tomo"]["dm_chrom_realistic"] for zn in zones]
        e_u = [1e3 * sims[f"emp_{b}_{zn}_2col_tomo"]["dm_chrom_realistic_err"] for zn in zones]
        y_c = [1e3 * sims[f"emp_{b}_{zn}_2col_tomo"]["dm_chrom_corrected"] for zn in zones]
        e_c = [1e3 * sims[f"emp_{b}_{zn}_2col_tomo"]["dm_chrom_corrected_err"] for zn in zones]
        ax.errorbar(z_x, y_u, yerr=e_u, fmt="o-", color=colors[b], lw=2.2, ms=6, capsize=3, label=f"{b} uncorr.")
        ax.errorbar(z_x, y_c, yerr=e_c, fmt="s--", color=colors[b], lw=1.4, ms=5, alpha=0.85, capsize=2, label=f"{b} tomo 2-col")

    ax.set_xticks(z_x)
    ax.set_xticklabels(z_lbl)
    ax.set_ylim(-4.5, 6.2)
    ax.set_ylabel(r"Empirical MegaCam $\Delta m_{\rm chrom}$ [$\times 10^{-3}$]")
    ax.set_title("B. Galactic-Latitude $|b|$ Drift: Uncorrected vs Tomographic 2-Color Closure")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.0)
    ax.grid(alpha=0.22)

    fig.suptitle(
        "Delta Burst 12: Definitive BFE-Deconfounded Empirical MegaCam Chromatic Shear Bias & Full S1-S4 Closure (Mock-Only)",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "delta_burst12_empirical_dm_chrom_closure.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_footprint_cl_xip(s3: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    tiers = s3["tiers"]
    bins = ["S1", "S2", "S3", "S4"]
    colors = {"S1": "#2563eb", "S2": "#9333ea", "S3": "#dc2626", "S4": "#059669"}

    # Panel A: Angular power spectrum of real UNIONS PSF-star color field C_ell^{Delta(g-r)}
    ax = axes[0]
    cl_dgr = np.array(s3["star_color_cl_dgr"])
    ells = np.arange(len(cl_dgr))
    sel = ells >= 2
    ax.loglog(ells[sel], ells[sel] * (ells[sel] + 1) * cl_dgr[sel] / (2 * np.pi), "o-", color="#0f766e", lw=2.0, ms=4)
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$\ell(\ell+1) C_\ell^{\Delta(g-r)} / (2\pi)$ [mag$^2$]")
    ax.set_title(f"A. Real UNIONS PSF-Star Color Power ({s3['meta']['footprint_area_deg2']:.0f} deg$^2$)")
    ax.text(
        0.05, 0.12,
        f"Footprint star $\\langle g-r\\rangle = {s3['meta']['star_gr_footprint_mean']:.3f}$\n"
        f"Spatial RMS $\\sigma(g-r) = {s3['meta']['star_gr_footprint_std']:.3f}$ mag\n"
        f"Peak power at $\\ell \\lesssim 15$ (Galactic $|b|$ drift)",
        transform=ax.transAxes, fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"),
    )
    ax.grid(True, which="both", alpha=0.22)

    # Panel B: 2D footprint Delta C_ell / C_ell (S1-S4, uncorrected vs 1-col vs tomo 2-col)
    ax = axes[1]
    ax.axhspan(-6.0, 6.0, color="#fef3c7", alpha=0.32, label=r"$\pm 0.6\%$ ($2\times$ shear budget)")
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.55, label=r"$\pm 0.1\%$ closure band")
    ax.axhline(0.0, color="#475569", lw=0.9)
    for b in bins:
        ru = tiers[b]["uncorrected"]
        r1 = tiers[b]["1col_global_ref"]
        r2 = tiers[b]["2col_tomo_local_ref"]
        ec = np.array(ru["ell_centers"])
        ax.errorbar(ec, 1e3 * np.array(ru["delta_cl_over_cl"]), yerr=1e3 * np.array(ru["delta_cl_over_cl_se"]),
                    fmt="o-", color=colors[b], lw=2.0, ms=4.5, capsize=2, label=f"{b} uncorr.")
        ax.plot(ec, 1e3 * np.array(r2["delta_cl_over_cl"]), "s--", color=colors[b], lw=1.3, ms=3.8, alpha=0.85,
                label=f"{b} tomo 2-col")
    # Highlight S3 1-color failure explicitly
    r1_s3 = tiers["S3"]["1col_global_ref"]
    ax.plot(r1_s3["ell_centers"], 1e3 * np.array(r1_s3["delta_cl_over_cl"]), "^:", color="#f59e0b", lw=2.0, ms=5.5,
            label="S3 1-col $\\delta T(g-r)$")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylim(-8.5, 9.8)
    ax.set_ylabel(r"2D Footprint $\Delta C_\ell^{EE} / C_\ell^{EE}$ [$\times 10^{-3}$]")
    ax.set_title("B. 2D Footprint Shear Power Bias $\\Delta C_\\ell / C_\\ell$ (Mock $C_\\ell$)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), ncol=2, frameon=True, framealpha=0.95, fontsize=7.5)
    ax.grid(alpha=0.22)

    # Panel C: Real-space Delta xi_+ / xi_+ across theta = 5' - 250'
    ax = axes[2]
    ax.axhspan(-6.0, 6.0, color="#fef3c7", alpha=0.32)
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.55)
    ax.axhline(0.0, color="#475569", lw=0.9)
    for b in bins:
        ru = tiers[b]["uncorrected"]
        r2 = tiers[b]["2col_tomo_local_ref"]
        th = np.array(ru["theta_arcmin"])
        ax.semilogx(th, 1e3 * np.array(ru["delta_xip_over_xip"]), "o-", color=colors[b], lw=2.0, ms=4.5, label=f"{b} uncorr.")
        ax.semilogx(th, 1e3 * np.array(r2["delta_xip_over_xip"]), "s--", color=colors[b], lw=1.3, ms=3.8, alpha=0.85, label=f"{b} tomo 2-col")
    r1_s3 = tiers["S3"]["1col_global_ref"]
    ax.semilogx(r1_s3["theta_arcmin"], 1e3 * np.array(r1_s3["delta_xip_over_xip"]), "^:", color="#f59e0b", lw=2.0, ms=5.5,
                label="S3 1-col $\\delta T(g-r)$")
    ax.set_xlabel(r"Angular Separation $\theta$ [arcmin]")
    ax.set_ylim(-8.5, 9.8)
    ax.set_ylabel(r"2D Footprint $\Delta \xi_+(\theta) / \xi_+(\theta)$ [$\times 10^{-3}$]")
    ax.set_title(r"C. Real-Space $\Delta \xi_+ / \xi_+$ (5'--250', Star Map + Mock $C_\ell$)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), ncol=2, frameon=True, framealpha=0.95, fontsize=7.5)
    ax.grid(True, which="both", alpha=0.22)
    fig.subplots_adjust(wspace=0.28)

    fig.suptitle(
        "Delta Burst 12: 2D Spatial Footprint Shear-Power Impact of Real UNIONS PSF-Star Color Drift (Strictly Blind / Mock $C_\\ell$)",
        fontsize=12.2, fontweight="bold", y=1.02,
    )
    out = FIG_DIR / "delta_burst12_footprint_cl_and_xip_bias.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _style()
    with open(DELTA_DIR / "burst12_bfe_and_chromaticity.json") as f:
        s1 = json.load(f)
    with open(DELTA_DIR / "burst12_empirical_chrom_sims.json") as f:
        s2 = json.load(f)
    with open(DELTA_DIR / "burst12_footprint_cl_xip.json") as f:
        s3 = json.load(f)

    f1 = make_fig1_bfe_vs_chromaticity(s1)
    f2 = make_fig2_empirical_dm_closure(s2)
    f3 = make_fig3_footprint_cl_xip(s3)
    print(f"Generated figures:\n  {f1}\n  {f2}\n  {f3}")


if __name__ == "__main__":
    main()
