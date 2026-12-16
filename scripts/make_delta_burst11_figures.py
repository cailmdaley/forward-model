#!/usr/bin/env python3
"""Generate publication-quality figures for Curiosity Delta Burst 11:
  1. delta_burst11_megacam_psf_stars_and_drift.png:
     Real UNIONS MegaCam PSFEx star (g-r, r-i) vs Burst 10 red DR1 M-dwarfs & UNIONS S1-S4
     galaxies, Galactic-latitude |b| spatial drift, DR1 point-source purity, and direct
     empirical real-star chromatic size slope d(dT/T)/d(g-r) vs Kolmogorov+DCR theory.
  2. delta_burst11_chromatic_psf_bias_and_correction.png:
     Realistic kcorrect/Pickles vs power-law Delta m_chrom(S1..S4) against real MegaCam PSF
     stars, spatial Delta m_chrom(|b|) drift across low/mid/high |b|, and cancellation to
     < 0.05% after per-object delta_T_PSF(g-r) correction.
  3. delta_burst11_positive_rsel_blends_and_morphology.png:
     UNIONS ngmix-faithful positive-R_sel (~+0.029) calibration curve, co-sheared blend
     Delta m_tot = Delta m_shear + Delta m_sel vs Burst 10 HSM negative-R_sel, and decisive
     DR1 vs narcissus.population morphology prior shift across S1-S4.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_megacam_psf_stars.json")
S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_chromatic_and_positive_rsel_sims.json")
B10_S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_selection_and_colorgrad_sims.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def make_fig1_stars_and_drift(s1: dict, s1_npz: np.lib.npyio.NpzFile) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: (g-r) distribution of real MegaCam PSFEx stars vs DR1-clean vs S1-S4 galaxies vs Burst 10 M-dwarfs
    ax = axes[0]
    bins = np.linspace(-0.2, 2.0, 56)
    ax.hist(s1_npz["stars_all_gr"], bins=bins, density=True, histtype="stepfilled", alpha=0.35, color="#1f77b4",
            label=f"MegaCam PSFEx stars (med={s1['star_summary']['accepted_psfex_stars']['gr_med']:.2f})")
    ax.hist(s1_npz["stars_dr1_clean_gr"], bins=bins, density=True, histtype="step", lw=1.8, color="#0d3b66", ls="--",
            label=f"DR1-clean PSF stars (med={s1['dr1_purity_crosscheck']['dr1_clean_plp90_colors']['gr_med']:.2f})")
    gal_colors = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    for b, col in zip([1, 2, 3, 4], gal_colors):
        g_med = s1["full_footprint_gals"][f"S{b}"]["gr_med"]
        ax.axvline(g_med, color=col, lw=1.8, ls="-", label=f"UNIONS S{b} gal med={g_med:.2f}")
    ax.axvline(1.306, color="#8b0000", lw=1.8, ls=":", label="Burst 10 DR1 M-dwarfs (1.31)")
    ax.set_xlabel("Extinction-corrected MegaCam $(g - r)$ [mag]")
    ax.set_ylabel("Normalized density")
    ax.set_title("A. Real MegaCam PSF Stars vs UNIONS S1–S4")
    ax.set_xlim(-0.1, 1.9)
    ax.legend(loc="upper left", frameon=True, framealpha=0.85, fontsize=8.0)

    # Panel B: Galactic-latitude |b| spatial drift of PSF stars & galaxies
    ax = axes[1]
    fine = [r for r in s1["galactic_latitude_fine_stars"] if r.get("n", 0) >= 20]
    b_m = [r["b_med"] for r in fine]
    gr_med = [r["gr_med"] for r in fine]
    gr_q25 = [r["gr_iqr"][0] for r in fine]
    gr_q75 = [r["gr_iqr"][1] for r in fine]
    f_md = [100.0 * r["f_mdwarf_gr_gt_1p1"] for r in fine]

    ax.fill_between(b_m, gr_q25, gr_q75, color="#1f77b4", alpha=0.20, label="PSF star IQR")
    ax.plot(b_m, gr_med, "o-", color="#1f77b4", lw=2.2, label="MegaCam PSF star median $(g-r)$")
    for b, col in zip([1, 2, 3, 4], gal_colors):
        zb_x = [s1["galactic_latitude_zones_stars"][z]["b_med"] for z in ("low_b", "mid_b", "high_b")]
        zb_y = [s1["galactic_latitude_zones_gals"][z][f"S{b}"]["gr_med"] for z in ("low_b", "mid_b", "high_b")]
        ax.plot(zb_x, zb_y, "s--", color=col, lw=1.4, ms=4.5, alpha=0.9, label=f"S{b} gal")
    ax.set_xlabel("Galactic latitude $|b|$ [deg]")
    ax.set_ylabel("Median $(g - r)$ [mag]")
    ax.set_title("B. Galactic-Latitude Drift (Disk vs Halo Stars)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.85)

    # Panel C: Direct empirical real-star chromatic PSF size residual dT/T vs (g - r)
    ax = axes[2]
    emp = s1["empirical_chromatic_dt"]
    bins_dt = emp["bins"]
    x_g = np.array([r["gr_mid"] for r in bins_dt])
    y_m = np.array([1e3 * r["dt_rel_mean"] for r in bins_dt])
    y_se = np.array([1e3 * r["dt_rel_se"] for r in bins_dt])
    ax.errorbar(x_g, y_m, yerr=y_se, fmt="o", color="#1f77b4", capsize=3, label="Real MegaCam PSF stars")

    x_line = np.linspace(0.2, 1.6, 50)
    x_ref = s1["star_summary"]["accepted_psfex_stars"]["gr_med"]
    y_ref = float(np.interp(x_ref, x_g, y_m))
    sl_emp = 1e3 * emp["empirical_slope_dt_per_mag"]
    sl_th = 1e3 * emp["theory_kolmogorov_dcr_slope_per_mag"]
    ax.plot(x_line, y_ref + sl_emp * (x_line - x_ref), "-", color="#1f77b4", lw=2.0,
            label=f"Empirical fit: {sl_emp:+.2f} $\\times 10^{{-3}}$/mag")
    ax.plot(x_line, y_ref + sl_th * (x_line - x_ref), "--", color="#d62728", lw=2.0,
            label=f"Kolmogorov+DCR theory: {sl_th:+.2f} $\\times 10^{{-3}}$/mag")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("MegaCam PSF star $(g - r)$ [mag]")
    ax.set_ylabel(r"$(T_{\rm star} - T_{\rm PSFEx}) / T_{\rm PSFEx}$ [$\times 10^{-3}$]")
    ax.set_title("C. Direct Real-Star Chromatic PSF Size Slope")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

    fig.suptitle(
        f"UNIONS MegaCam PSFEx Stars ({s1['star_summary']['accepted_psfex_stars']['n']:,} unique stars, "
        f"DR1 purity={100*s1['dr1_purity_crosscheck']['purity_plp_gt_0p90']:.1f}%): Color, $|b|$ Drift & Chromatic Size",
        fontsize=12.0,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_burst11_megacam_psf_stars_and_drift.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_chromatic_bias(s2: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    ch = s2["chromatic_psf_sims"]

    # Panel A: Real MegaCam PSF stars vs Burst 10 M-dwarfs & Realistic SED vs Power-law
    ax = axes[0]
    w = 0.25
    y_real = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_realistic"] for b in bins]
    e_real = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_realistic_err"] for b in bins]
    y_pl = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_powerlaw"] for b in bins]
    e_pl = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_powerlaw_err"] for b in bins]
    y_md = [1e3 * ch[f"{b}_burst10_dr1_mdwarf"]["dm_chrom_realistic"] for b in bins]
    e_md = [1e3 * ch[f"{b}_burst10_dr1_mdwarf"]["dm_chrom_realistic_err"] for b in bins]

    ax.bar(x - w, y_real, width=w, yerr=e_real, capsize=3, color="#1f77b4", label="Real MegaCam PSF stars (kcorrect+Pickles)")
    ax.bar(x, y_pl, width=w, yerr=e_pl, capsize=3, color="#6baed6", label="Real MegaCam PSF stars (power-law SED)")
    ax.bar(x + w, y_md, width=w, yerr=e_md, capsize=3, color="#d62728", alpha=0.75, label="Burst 10 red DR1 M-dwarfs (g-r=1.31)")
    ax.axhline(3.0, color="k", ls="--", lw=1.2, label="UNIONS 0.3% budget (±3.0)")
    ax.axhline(-3.0, color="k", ls="--", lw=1.2)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, bins)
    ax.set_ylabel(r"$\Delta m_{\rm chrom}$ [$\times 10^{-3}$]")
    ax.set_title("A. Integrated Chromatic Bias: Real Stars vs M-Dwarfs")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.85)

    # Panel B: Spatial Galactic-latitude drift Delta m_chrom(|b|)
    ax = axes[1]
    z_styles = [("low_b", r"Low $|b|<45^\circ$ (disk)", "#e76f51", "o-"),
                ("mid_b", r"Mid $45^\circ \leq |b| < 65^\circ$", "#2a9d8f", "s-"),
                ("high_b", r"High $|b| \geq 65^\circ$ (halo)", "#264653", "^-")]
    for zkey, zlab, col, fmt in z_styles:
        yv = [1e3 * ch[f"{b}_{zkey}"]["dm_chrom_realistic"] for b in bins]
        ev = [1e3 * ch[f"{b}_{zkey}"]["dm_chrom_realistic_err"] for b in bins]
        ax.errorbar(x, yv, yerr=ev, fmt=fmt, color=col, lw=2.0, capsize=3, label=zlab)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhspan(-0.5, 0.5, color="#2a9d8f", alpha=0.10, label="±0.05% target (±0.5)")
    ax.set_xticks(x, bins)
    ax.set_ylabel(r"$\Delta m_{\rm chrom}(|b|)$ [$\times 10^{-3}$]")
    ax.set_title("B. Spatial Drift Across Galactic Latitude $|b|$")
    ax.legend(loc="lower left", fontsize=8.2, framealpha=0.85)

    # Panel C: Per-object chromatic PSF size correction closure (1-color vs 2-color global vs tomographic 2-color)
    ax = axes[2]
    y_unc = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_realistic"] for b in bins]
    e_unc = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_realistic_err"] for b in bins]
    y_1c = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_corrected"] for b in bins]
    e_1c = [1e3 * ch[f"{b}_megacam_all"]["dm_chrom_corrected_err"] for b in bins]

    ax.errorbar(x - 0.18, y_unc, yerr=e_unc, fmt="o", color="#d62728", ms=7, capsize=3, label="Uncorrected (all $|b|$)")
    ax.errorbar(x - 0.06, y_1c, yerr=e_1c, fmt="d", color="#f4a261", ms=6.5, capsize=3, label="1-color $\\delta T(g-r)$ (fails S3/S4)")
    tc = s2.get("two_color_correction_sims", {})
    if f"S1_megacam_all_2col_global" in tc:
        y_2g = [1e3 * tc[f"{b}_megacam_all_2col_global"]["dm_chrom_corrected"] for b in bins]
        e_2g = [1e3 * tc[f"{b}_megacam_all_2col_global"]["dm_chrom_corrected_err"] for b in bins]
        y_2t = [1e3 * tc[f"{b}_megacam_all_2col_tomo"]["dm_chrom_corrected"] for b in bins]
        e_2t = [1e3 * tc[f"{b}_megacam_all_2col_tomo"]["dm_chrom_corrected_err"] for b in bins]
        y_2t_lo = [1e3 * tc[f"{b}_low_b_2col_tomo"]["dm_chrom_corrected"] for b in bins]
        y_2t_hi = [1e3 * tc[f"{b}_high_b_2col_tomo"]["dm_chrom_corrected"] for b in bins]
        ax.errorbar(x + 0.06, y_2g, yerr=e_2g, fmt="P", color="#457b9d", ms=6.5, capsize=3, label="Global 2-color $\\delta T(g-r, r-i)$")
        ax.errorbar(x + 0.18, y_2t, yerr=e_2t, fmt="s", color="#1b9e77", ms=7, capsize=3, label="Tomo 2-color $\\delta T(g-r, r-i | S_b)$")
        ax.plot(x + 0.18, y_2t_lo, "^", color="#e76f51", ms=4.5, alpha=0.85, label="Tomo 2-col (low $|b|$)")
        ax.plot(x + 0.18, y_2t_hi, "v", color="#264653", ms=4.5, alpha=0.85, label="Tomo 2-col (high $|b|$)")
    ax.axhspan(-0.5, 0.5, color="#1b9e77", alpha=0.14, label="±0.05% target (±0.5)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, bins)
    ax.set_ylabel(r"$\Delta m_{\rm chrom}$ [$\times 10^{-3}$]")
    ax.set_title("C. Per-Object $\\delta T_{\\rm PSF}$ Correction Closure")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.88)

    fig.suptitle(
        "MegaCam r-Band Chromatic PSF Shear Bias (4000A-Break kcorrect/Pickles SEDs, $|b|$ Drift & Correction)",
        fontsize=12.0,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_burst11_chromatic_psf_bias_and_correction.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_positive_rsel(s2: dict, b10: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))

    # Panel A: Calibration curve of UNIONS ngmix-faithful positive R_sel vs T_gal/T_PSF cut
    ax = axes[0]
    scan = s2["positive_rsel_calibration"]["scan"]
    ts = [r["t_ratio_min"] for r in scan]
    rs = [r["R_sel"] for r in scan]
    rse = [r["R_sel_err"] for r in scan]
    ax.errorbar(ts, rs, yerr=rse, fmt="o-", color="#1f77b4", lw=2.0, capsize=3, label=r"ngmix-like trace-$T$ (no $|e| \leq 0.8$)")
    ax.axhline(0.0287, color="#d62728", ls="--", lw=1.8, label="Real UNIONS v2.0.0 $R_{\\rm sel}=+0.0287$")
    ax.axhspan(0.025, 0.035, color="#d62728", alpha=0.12, label="Target band (+0.025..+0.035)")
    ax.axhline(0.0, color="k", lw=0.8)
    best_t = s2["positive_rsel_calibration"]["best_t_ratio_min"]
    ax.axvline(best_t, color="#1b9e77", ls=":", lw=1.6, label=f"Adopted cut $T/T_{{\\rm PSF}} \\geq {best_t:.2f}$")
    ax.set_xlabel(r"Lower size-ratio cut $(T_{\rm gal}/T_{\rm PSF})_{\min}$")
    ax.set_ylabel(r"Isolated-galaxy selection response $R_{\rm sel}$")
    ax.set_title("A. UNIONS Positive-$R_{\\rm sel}$ Calibration")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.85)

    # Panel B: Population DR1 blend Delta m_tot = Delta m_shear + Delta m_sel (Positive R_sel vs Burst 10 HSM)
    ax = axes[1]
    pop = s2["positive_rsel_pop_blend_summary"]
    b10_pop = b10["population_dm_blend_sel"]
    w = 0.24
    y_sh = [1e3 * pop[b]["pop_dr1_dm_shear"] for b in bins]
    y_sel = [1e3 * pop[b]["pop_dr1_dm_sel"] for b in bins]
    y_tot = [1e3 * pop[b]["pop_dr1_dm_tot"] for b in bins]
    e_tot = [1e3 * pop[b]["pop_dr1_dm_tot_err"] for b in bins]
    y_b10 = [1e3 * b10_pop[b]["pop_dr1_dm_tot"] for b in bins]
    e_b10 = [1e3 * b10_pop[b]["pop_dr1_dm_tot_err"] for b in bins]

    ax.bar(x - w, y_sh, width=w, color="#6baed6", label="Pos-$R_{\\rm sel}$ $\\Delta m_{\\rm shear}$")
    ax.bar(x, y_sel, width=w, color="#2a9d8f", label="Pos-$R_{\\rm sel}$ $\\Delta m_{\\rm sel}$")
    ax.errorbar(x + w, y_tot, yerr=e_tot, fmt="o", color="#0d3b66", ms=7, capsize=3, label="Pos-$R_{\\rm sel}$ $\\Delta m_{\\rm tot}$")
    ax.errorbar(x + w + 0.08, y_b10, yerr=e_b10, fmt="s", color="#d62728", ms=6, capsize=3, alpha=0.8, label="Burst 10 HSM ($R_{\\rm sel}<0$) $\\Delta m_{\\rm tot}$")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, bins)
    ax.set_ylabel(r"Population $\Delta m_{\rm blend}$ [$\times 10^{-3}$]")
    ax.set_title("B. Co-Sheared Blend Closure Under Positive $R_{\\rm sel}$")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.85)

    # Panel C: DR1 vs narcissus.population morphology prior shift (decisive tight jackknife!)
    ax = axes[2]
    ms = s2["positive_rsel_morphology_sims"]
    m_sh = [1e3 * ms[b]["dm_dr1_sersic_vs_narcissus"]["dm_shear"] for b in bins]
    e_sh = [1e3 * ms[b]["dm_dr1_sersic_vs_narcissus"]["dm_shear_err"] for b in bins]
    m_sel = [1e3 * ms[b]["dm_dr1_sersic_vs_narcissus"]["dm_sel"] for b in bins]
    e_sel = [1e3 * ms[b]["dm_dr1_sersic_vs_narcissus"]["dm_sel_err"] for b in bins]
    m_tot = [1e3 * ms[b]["dm_dr1_sersic_vs_narcissus"]["dm_tot"] for b in bins]
    e_tot_m = [1e3 * ms[b]["dm_dr1_sersic_vs_narcissus"]["dm_tot_err"] for b in bins]

    ax.errorbar(x - 0.14, m_sh, yerr=e_sh, fmt="^", color="#6baed6", ms=7, capsize=3, label="$\\Delta m_{\\rm shear}$ (DR1 vs narcissus)")
    ax.errorbar(x, m_sel, yerr=e_sel, fmt="v", color="#2a9d8f", ms=7, capsize=3, label="$\\Delta m_{\\rm sel}$ (DR1 vs narcissus)")
    ax.errorbar(x + 0.14, m_tot, yerr=e_tot_m, fmt="o", color="#0d3b66", ms=7, capsize=3, label="$\\Delta m_{\\rm tot}$ (tight JK)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x, bins)
    ax.set_ylabel(r"$\Delta m_{\rm morph}$ (DR1 vs narcissus) [$\times 10^{-3}$]")
    ax.set_title("C. DR1 Morphology Prior Shift Under Positive $R_{\\rm sel}$")
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.85)

    fig.suptitle(
        "UNIONS-Like Positive-$R_{\\rm sel}$ Closure for Co-Sheared Blends & Euclid DR1 Morphology Prior",
        fontsize=12.0,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_burst11_positive_rsel_blends_and_morphology.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(S1_JSON) as f:
        s1 = json.load(f)
    s1_npz = np.load(S1_NPZ)
    with open(S2_JSON) as f:
        s2 = json.load(f)
    with open(B10_S2_JSON) as f:
        b10 = json.load(f)

    make_fig1_stars_and_drift(s1, s1_npz)
    make_fig2_chromatic_bias(s2)
    make_fig3_positive_rsel(s2, b10)
    print(f"Wrote 3 Delta Burst 11 figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
