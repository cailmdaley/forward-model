#!/usr/bin/env python3
"""Generate publication-quality figures for Curiosity Delta Burst 10.

Outputs (strictly blind, Euclid DR1-only):
  1. /project/6001537/cmurray/holiday_watershed/figures/delta_burst10_selection_response_blends.png
  2. /project/6001537/cmurray/holiday_watershed/figures/delta_burst10_selection_response_morphology.png
  3. /project/6001537/cmurray/holiday_watershed/figures/delta_burst10_dr1_color_gradients_and_dm.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BURST9_S2 = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_coshear_and_morph_sims.json")
BURST10_S1 = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_dr1_color_gradients.json")
BURST10_S2 = Path("/project/6001537/cmurray/holiday_watershed/delta/burst10_selection_and_colorgrad_sims.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "figure.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_blend_selection(b9_s2: dict, b10_s2: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    w = 0.24

    # Left: Per-blend Delta m_shear vs Delta m_sel for co-sheared physical vs projection pairs
    co_sh = [100 * b10_s2["blend_selection_sims"][f"{b}_phys_REGAUSS"]["dm_coshear"]["dm_shear"] for b in bins]
    co_sel = [100 * b10_s2["blend_selection_sims"][f"{b}_phys_REGAUSS"]["dm_coshear"]["dm_sel"] for b in bins]
    co_tot = [100 * b10_s2["blend_selection_sims"][f"{b}_phys_REGAUSS"]["dm_coshear"]["dm_tot"] for b in bins]
    co_err = [100 * b10_s2["blend_selection_sims"][f"{b}_phys_REGAUSS"]["dm_coshear"]["dm_tot_err"] for b in bins]

    pr_sh = [100 * b10_s2["blend_selection_sims"][f"{b}_proj_REGAUSS"]["dm_primary"]["dm_shear"] for b in bins]
    pr_sel = [100 * b10_s2["blend_selection_sims"][f"{b}_proj_REGAUSS"]["dm_primary"]["dm_sel"] for b in bins]
    pr_tot = [100 * b10_s2["blend_selection_sims"][f"{b}_proj_REGAUSS"]["dm_primary"]["dm_tot"] for b in bins]
    pr_err = [100 * b10_s2["blend_selection_sims"][f"{b}_proj_REGAUSS"]["dm_primary"]["dm_tot_err"] for b in bins]

    ax1.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax1.bar(x - w, co_sh, width=w * 0.9, color="#1f77b4", alpha=0.82, label="Co-sheared phys: $\\Delta m_{\\rm shear}$")
    ax1.bar(x - w, co_sel, width=w * 0.9, bottom=co_sh, color="#6baed6", edgecolor="#08519c", hatch="///", alpha=0.9, label="Co-sheared phys: $\\Delta m_{\\rm sel}$")
    ax1.errorbar(x - w, co_tot, yerr=co_err, fmt="o", color="#08306b", ms=5.5, capsize=3, zorder=5, label="Co-sheared phys: $\\Delta m_{\\rm tot}$")

    ax1.bar(x + w, pr_sh, width=w * 0.9, color="#d62728", alpha=0.80, label="Chance projection: $\\Delta m_{\\rm shear}$")
    ax1.bar(x + w, pr_sel, width=w * 0.9, bottom=pr_sh, color="#fcae91", edgecolor="#a50f15", hatch="///", alpha=0.9, label="Chance projection: $\\Delta m_{\\rm sel}$")
    ax1.errorbar(x + w, pr_tot, yerr=pr_err, fmt="s", color="#67000d", ms=5.5, capsize=3, zorder=5, label="Chance projection: $\\Delta m_{\\rm tot}$")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bins)
    ax1.set_ylabel("Per-blend shear calibration bias $\\Delta m$ (%)")
    ax1.set_title("Per-Blend $R_{\\rm shear}$ vs $R_{\\rm sel}$ (UNIONS Cuts: SNR$\\geq$10, $T/T_{\\rm PSF}\\geq$0.5)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)
    ax1.grid(axis="y", alpha=0.25)

    # Right: Population-level UNIONS Delta m_blend (x 10^-3)
    pop_b9 = [1e3 * b9_s2["population_dm_blend"]["dr1_wide_vis25"][b]["dm_dr1_primary"] for b in bins]
    pop_b9_e = [1e3 * b9_s2["population_dm_blend"]["dr1_wide_vis25"][b]["dm_dr1_primary_err"] for b in bins]
    pop_tot = [1e3 * b10_s2["population_dm_blend_sel"][b]["pop_dr1_dm_tot"] for b in bins]
    pop_tot_e = [1e3 * b10_s2["population_dm_blend_sel"][b]["pop_dr1_dm_tot_err"] for b in bins]
    pop_sh = [1e3 * b10_s2["population_dm_blend_sel"][b]["pop_dr1_dm_shear"] for b in bins]
    pop_sel = [1e3 * b10_s2["population_dm_blend_sel"][b]["pop_dr1_dm_sel"] for b in bins]
    pop_naive = [1e3 * b10_s2["population_dm_blend_sel"][b]["pop_naive_proj_dm_tot"] for b in bins]

    ax2.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax2.axhspan(-3.0, 3.0, color="#2ca02c", alpha=0.10, label="UNIONS $\\pm 0.3\\%$ budget")
    ax2.plot(x, pop_naive, "k--^", lw=1.5, ms=5.5, alpha=0.7, label="Naive 100% projection ($R_{\\rm tot}$)")
    ax2.errorbar(x - 0.14, pop_b9, yerr=pop_b9_e, fmt="o-", color="#7f7f7f", lw=1.6, ms=6, capsize=3, label="Burst 9 DR1-weighted ($R_{\\rm sel}=0$)")
    ax2.errorbar(x + 0.04, pop_tot, yerr=pop_tot_e, fmt="D-", color="#1f77b4", lw=2.0, ms=6.5, capsize=3.5, label="Burst 10 DR1-weighted ($R_{\\rm tot}=R_{\\rm shear}+R_{\\rm sel}$)")
    ax2.bar(x + 0.24, pop_sel, width=0.18, color="#ff7f0e", alpha=0.85, label="Selection-response term $\\Delta m_{\\rm sel}^{\\rm pop}$")

    for i in range(len(bins)):
        ax2.annotate(
            f"{pop_tot[i]:+.1f}",
            (x[i] + 0.04, pop_tot[i]),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.5,
            color="#08306b",
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(bins)
    ax2.set_ylabel("Population $\\Delta m_{\\rm blend}$ ($\\times 10^{-3}$)")
    ax2.set_title("UNIONS Population $\\Delta m_{\\rm blend}$ ($S_1$–$S_4$): Pure $R_{\\rm shear}$ vs Full $R_{\\rm tot}$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Curiosity Delta Burst 10: Selection-Response ($R_{\\rm sel}$) Decomposition of Euclid DR1 Co-Sheared Blends", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "delta_burst10_selection_response_blends.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_morphology_selection(b10_s2: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    w = 0.24

    # Left: Selection response R_sel for narcissus.population vs DR1 Sersic vs DR1 Bulge+Disk
    rsel_narc = [b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["narcissus_sersic"]["R_sel"] for b in bins]
    rsel_narc_e = [b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["narcissus_sersic"]["R_sel_err"] for b in bins]
    rsel_dr1 = [b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dr1_sersic"]["R_sel"] for b in bins]
    rsel_dr1_e = [b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dr1_sersic"]["R_sel_err"] for b in bins]
    rsel_bd = [b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dr1_bulge_disk"]["R_sel"] for b in bins]
    rsel_bd_e = [b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dr1_bulge_disk"]["R_sel_err"] for b in bins]

    ax1.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax1.axhline(0.0287, color="#2ca02c", lw=1.4, ls=":", label="Real UNIONS v2.0.0 $R_{\\rm sel} = +0.0287$")
    ax1.bar(x - w, rsel_narc, yerr=rsel_narc_e, width=w * 0.9, color="#d62728", alpha=0.8, capsize=3, label="narcissus.population (default prior)")
    ax1.bar(x, rsel_dr1, yerr=rsel_dr1_e, width=w * 0.9, color="#1f77b4", alpha=0.85, capsize=3, label="Euclid DR1 Sersic")
    ax1.bar(x + w, rsel_bd, yerr=rsel_bd_e, width=w * 0.9, color="#9467bd", alpha=0.85, capsize=3, label="Euclid DR1 Bulge+Disk")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bins)
    ax1.set_ylabel("Selection response $R_{\\rm sel} = R_{\\rm tot} - R_{\\rm shear}$")
    ax1.set_title("Selection Response $R_{\\rm sel}$ Under UNIONS Cuts (SNR$\\geq$10, $T/T_{\\rm PSF}\\geq$0.5)")
    ax1.legend(loc="best", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Right: DR1 Sersic - narcissus.population shift decomposed into dm_shear, dm_sel, dm_tot
    dm_sh = [1e3 * b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"]["dm_shear"] for b in bins]
    dm_sh_e = [1e3 * b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"]["dm_shear_err"] for b in bins]
    dm_sel = [1e3 * b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"]["dm_sel"] for b in bins]
    dm_sel_e = [1e3 * b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"]["dm_sel_err"] for b in bins]
    dm_tot = [1e3 * b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"]["dm_tot"] for b in bins]
    dm_tot_e = [1e3 * b10_s2["morphology_selection_sims"][f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"]["dm_tot_err"] for b in bins]

    ax2.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax2.axhspan(-3.0, 3.0, color="#2ca02c", alpha=0.10, label="UNIONS $\\pm 0.3\\%$ budget")
    ax2.bar(x - w, dm_sh, yerr=dm_sh_e, width=w * 0.9, color="#1f77b4", alpha=0.85, capsize=3, label="$\\Delta m_{\\rm shear}$ (pure shear response)")
    ax2.bar(x, dm_sel, yerr=dm_sel_e, width=w * 0.9, color="#ff7f0e", alpha=0.88, capsize=3, label="$\\Delta m_{\\rm sel}$ (selection response)")
    ax2.bar(x + w, dm_tot, yerr=dm_tot_e, width=w * 0.9, color="#2b2b2b", alpha=0.88, capsize=3, label="$\\Delta m_{\\rm tot} = \\Delta m_{\\rm shear} + \\Delta m_{\\rm sel}$")

    for i in range(len(bins)):
        y_txt = dm_tot[i] + 5.0 if dm_tot[i] >= 0 else dm_tot[i] - 8.0
        ax2.annotate(
            f"{dm_tot[i]:+.1f}",
            (x[i] + w, y_txt),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(bins)
    ax2.set_ylabel("DR1 $-$ narcissus.population shift $\\Delta m_{\\rm morph}$ ($\\times 10^{-3}$)")
    ax2.set_title("Does $R_{\\rm sel}$ Cancel or Amplify the DR1 Morphology-Prior Shift?")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Curiosity Delta Burst 10: Selection-Response Decomposition of Euclid DR1 vs narcissus.population Morphology", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "delta_burst10_selection_response_morphology.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_color_gradients(b10_s1: dict, b10_s2: dict) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.0))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))

    # Panel 1: Empirical UNIONS GAaP 0.7"-1.0" radial color gradients + DR1 n_NIR - n_VIS
    d_gr = [1e3 * b10_s1["by_bin"][b]["all_star_subtracted"]["d_gr_07_10"]["mean_w"] for b in bins]
    d_gr_e = [1e3 * b10_s1["by_bin"][b]["all_star_subtracted"]["d_gr_07_10"]["se_w"] for b in bins]
    d_ri = [1e3 * b10_s1["by_bin"][b]["all_star_subtracted"]["d_ri_07_10"]["mean_w"] for b in bins]
    d_ri_e = [1e3 * b10_s1["by_bin"][b]["all_star_subtracted"]["d_ri_07_10"]["se_w"] for b in bins]
    d_gi = [1e3 * b10_s1["by_bin"][b]["all_star_subtracted"]["d_gi_07_10"]["mean_w"] for b in bins]
    d_gi_e = [1e3 * b10_s1["by_bin"][b]["all_star_subtracted"]["d_gi_07_10"]["se_w"] for b in bins]
    star_dgr = 1e3 * b10_s1["star_point_source_null"]["d_gr_07_10"]["mean_w"]

    ax1.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax1.axhline(star_dgr, color="#7f7f7f", lw=1.2, ls=":", label=f"DR1 star null $\\Delta(g-r)$ ({star_dgr:+.1f} mmag)")
    ax1.errorbar(x - 0.12, d_gr, yerr=d_gr_e, fmt="o-", color="#1f77b4", lw=1.8, ms=6, capsize=3, label="$\\Delta(g-r)_{0.7''-1.0''}$ (star-sub)")
    ax1.errorbar(x, d_ri, yerr=d_ri_e, fmt="s-", color="#d62728", lw=1.8, ms=6, capsize=3, label="$\\Delta(r-i)_{0.7''-1.0''}$ (star-sub)")
    ax1.errorbar(x + 0.12, d_gi, yerr=d_gi_e, fmt="^-", color="#9467bd", lw=1.8, ms=6, capsize=3, label="$\\Delta(g-i)_{0.7''-1.0''}$ (star-sub)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(bins)
    ax1.set_ylabel("Radial aperture color gradient (mmag, core $-$ outer)")
    ax1.set_title("UNIONS GAaP $0.7''-1.0''$ Radial Color Gradients")
    ax1.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Empirical bulge-minus-disk color contrast Delta(g-r)_BD & DR1 n_NIR - n_VIS
    pop_bd = [b10_s1["by_bin"][b]["color_vs_bt_regression"]["g_minus_r"]["delta_c_bulge_minus_disk"] for b in bins]
    pop_bd_e = [b10_s1["by_bin"][b]["color_vs_bt_regression"]["g_minus_r"]["delta_c_bulge_minus_disk_se"] for b in bins]
    int_bd = [b10_s1["by_bin"][b]["aperture_dilution_calibration"]["inferred_internal_delta_gr_bd"] for b in bins]
    dn_nir = [b10_s1["by_bin"][b]["all_star_subtracted"]["dn_nir_minus_vis"]["med_w"] for b in bins]

    w = 0.28
    ax2.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax2.bar(x - w / 2, pop_bd, yerr=pop_bd_e, width=w, color="#d62728", alpha=0.82, capsize=3, label="Pop. $\\Delta(g-r)_{B-D}$ ($n\\geq 2.5$ vs $n<1.5$)")
    ax2.bar(x + w / 2, int_bd, width=w, color="#1f77b4", alpha=0.85, label="Internal $\\Delta(g-r)_{B-D}$ (GAaP-calibrated)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bins)
    ax2.set_ylabel("Bulge $-$ Disk color contrast $\\Delta(g-r)_{B-D}$ (mag)")
    ax2.set_title("Empirical DR1 Bulge$-$Disk Color Contrast & $\\Delta n_{\\rm NIR-VIS}$")
    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    ax2_r.plot(x, dn_nir, "D--", color="#2ca02c", lw=1.8, ms=6, label="DR1 median $n_{\\rm NIR} - n_{\\rm VIS}$")
    ax2_r.set_ylabel("DR1 median $n_{\\rm NIR} - n_{\\rm VIS}$", color="#2ca02c")
    ax2_r.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.set_ylim(-0.08, 0.82)
    ax2_r.set_ylim(0.115, 0.220)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: MegaCam r-band chromatic PSF color-gradient shear bias Delta m_colorgrad (x 10^-3)
    cg_int = [1e3 * b10_s2["color_gradient_sims"][f"{b}_internal_REGAUSS"]["dm_colorgrad_full_coadd"] for b in bins]
    cg_int_e = [1e3 * b10_s2["color_gradient_sims"][f"{b}_internal_REGAUSS"]["dm_colorgrad_full_coadd_err"] for b in bins]
    cg_pop = [1e3 * b10_s2["color_gradient_sims"][f"{b}_pop_REGAUSS"]["dm_colorgrad_full_coadd"] for b in bins]
    cg_pop_e = [1e3 * b10_s2["color_gradient_sims"][f"{b}_pop_REGAUSS"]["dm_colorgrad_full_coadd_err"] for b in bins]
    cg_see = [1e3 * b10_s2["color_gradient_sims"][f"{b}_pop_REGAUSS"]["dm_colorgrad_seeing"] for b in bins]
    cg_dcr = [1e3 * b10_s2["color_gradient_sims"][f"{b}_pop_REGAUSS"]["dm_colorgrad_dcr_single"] for b in bins]
    gs_col = [1e3 * b10_s2["color_gradient_sims"][f"{b}_pop_REGAUSS"]["dm_gal_star_color"] for b in bins]
    gs_col_e = [1e3 * b10_s2["color_gradient_sims"][f"{b}_pop_REGAUSS"]["dm_gal_star_color_err"] for b in bins]

    ax3.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax3.axhspan(-3.0, 3.0, color="#2ca02c", alpha=0.14, label="UNIONS $\\pm 0.3\\%$ ($\\pm 3\\times10^{-3}$) budget")
    ax3.errorbar(x - 0.14, cg_int, yerr=cg_int_e, fmt="o-", color="#1f77b4", lw=1.8, ms=6, capsize=3, label="$\\Delta m_{\\rm CG}$ (GAaP internal, coadd)")
    ax3.errorbar(x - 0.04, cg_pop, yerr=cg_pop_e, fmt="s-", color="#d62728", lw=1.8, ms=6, capsize=3, label="$\\Delta m_{\\rm CG}$ (pop $B-D$ envelope, coadd)")
    ax3.plot(x + 0.06, cg_see, "^--", color="#ff7f0e", lw=1.3, ms=5, label="$\\Delta m_{\\rm CG}$ (seeing $\\lambda^{-0.2}$ only)")
    ax3.plot(x + 0.14, cg_dcr, "v:", color="#8c564b", lw=1.3, ms=5, label="$\\Delta m_{\\rm CG}$ (single-epoch DCR only)")
    ax3.errorbar(x + 0.22, gs_col, yerr=gs_col_e, fmt="D--", color="#7f7f7f", lw=1.3, ms=4.5, capsize=2.5, label="Integrated gal$-$star color bias")

    ax3.set_xticks(x)
    ax3.set_xticklabels(bins)
    ax3.set_ylabel("Chromatic shear bias $\\Delta m$ ($\\times 10^{-3}$)")
    ax3.set_title("MegaCam $r$-Band $\\Delta m_{\\rm colorgrad}$ ($S_1$–$S_4$) vs $0.3\\%$ Budget")
    ax3.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.6)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("Curiosity Delta Burst 10: Euclid DR1 ($184\\,{\\rm deg}^2$, Zero Q1) Bulge/Disk Color Gradients & MegaCam $r$-Band $\\Delta m_{\\rm colorgrad}$", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "delta_burst10_dr1_color_gradients_and_dm.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(BURST9_S2) as f:
        b9_s2 = json.load(f)
    with open(BURST10_S1) as f:
        b10_s1 = json.load(f)
    with open(BURST10_S2) as f:
        b10_s2 = json.load(f)

    p1 = make_fig1_blend_selection(b9_s2, b10_s2)
    p2 = make_fig2_morphology_selection(b10_s2)
    p3 = make_fig3_color_gradients(b10_s1, b10_s2)
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
