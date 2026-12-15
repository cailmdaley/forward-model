#!/usr/bin/env python3
"""Generate Curiosity Delta Burst 9 publication-quality figures (strictly blind, Euclid DR1 only)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_euclid_dr1_morphology_and_pairs.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_coshear_and_morph_sims.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_morphology_vs_narcissus(s1: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))

    dr1_b = s1["dr1_morphology"]["by_tomo_bin"]
    narc_b = s1["narcissus_population_baseline"]["by_tomo_z_h225"]
    narc_all = s1["narcissus_population_baseline"]["by_tomo_z_all"]

    # Panel A: Intrinsic ellipticity dispersion sigma_e
    ax = axes[0]
    y_dr1 = [dr1_b[b]["sigma_e_w"] for b in bins]
    y_narc = [narc_b[b]["sigma_e_w"] for b in bins]
    y_narc_all = [narc_all[b]["sigma_e_w"] for b in bins]
    ax.plot(x, y_dr1, "o-", color="#1b4965", lw=2.2, ms=7, label="Euclid DR1 VIS Sersic (184 deg²)")
    ax.plot(x, y_narc, "s--", color="#d95f02", lw=2.0, ms=6.5, label="narcissus.population (H<22.5)")
    ax.plot(x, y_narc_all, "^:", color="#7570b3", lw=1.6, ms=5.5, label="narcissus.population (all r<24.5)")
    for i in range(len(bins)):
        ax.annotate(f"{y_dr1[i]:.3f}", (x[i], y_dr1[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1b4965")
        ax.annotate(f"{y_narc[i]:.3f}", (x[i], y_narc[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#d95f02")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Intrinsic ellipticity dispersion $\sigma_e = \sqrt{\langle |e|^2 \rangle / 2}$")
    ax.set_title("A. Space-Resolved Intrinsic Ellipticity")
    ax.set_ylim(0.18, 0.30)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left")

    # Panel B: Circularised half-light radius r_50 (median + IQR)
    ax = axes[1]
    med_dr1 = [dr1_b[b]["hlr_circ_med_w"] for b in bins]
    p25_dr1 = [dr1_b[b]["hlr_circ_p16_p25_p50_p75_p84"][1] for b in bins]
    p75_dr1 = [dr1_b[b]["hlr_circ_p16_p25_p50_p75_p84"][3] for b in bins]
    med_narc = [narc_b[b]["hlr_circ_med_w"] for b in bins]
    p25_narc = [narc_b[b]["hlr_circ_p16_p25_p50_p75_p84"][1] for b in bins]
    p75_narc = [narc_b[b]["hlr_circ_p16_p25_p50_p75_p84"][3] for b in bins]

    ax.fill_between(x, p25_dr1, p75_dr1, color="#1b4965", alpha=0.16, label="DR1 IQR (25–75%)")
    ax.plot(x, med_dr1, "o-", color="#1b4965", lw=2.2, ms=7, label="Euclid DR1 median $r_{50,\\mathrm{circ}}$")
    ax.fill_between(x, p25_narc, p75_narc, color="#d95f02", alpha=0.14, label="narcissus IQR")
    ax.plot(x, med_narc, "s--", color="#d95f02", lw=2.0, ms=6.5, label="narcissus median $r_{50}$")
    for i in range(len(bins)):
        ax.annotate(f"{med_dr1[i]:.2f}\"", (x[i], med_dr1[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1b4965")
        ax.annotate(f"{med_narc[i]:.2f}\"", (x[i], med_narc[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#d95f02")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Circularised half-light radius $r_{50,\mathrm{circ}}$ [arcsec]")
    ax.set_title("B. Space-Resolved Galaxy Size (Median & IQR)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    # Panel C: Morphological mix (Disk n<1.5, Composite 1.5-2.5, Bulge n>=2.5)
    ax = axes[2]
    w_bar = 0.35
    d_dr1 = np.array([100 * dr1_b[b]["f_disk_lt1p5_w"] for b in bins])
    c_dr1 = np.array([100 * dr1_b[b]["f_composite_1p5_2p5_w"] for b in bins])
    b_dr1 = np.array([100 * dr1_b[b]["f_bulge_ge2p5_w"] for b in bins])

    d_narc = np.array([100 * narc_b[b]["f_disk_lt1p5_w"] for b in bins])
    c_narc = np.array([100 * narc_b[b]["f_composite_1p5_2p5_w"] for b in bins])
    b_narc = np.array([100 * narc_b[b]["f_bulge_ge2p5_w"] for b in bins])

    ax.bar(x - w_bar / 2, d_dr1, width=w_bar, color="#2a9d8f", label="DR1 Disk ($n<1.5$)")
    ax.bar(x - w_bar / 2, c_dr1, width=w_bar, bottom=d_dr1, color="#e9c46a", label=r"DR1 Comp ($1.5 \leq n < 2.5$)")
    ax.bar(x - w_bar / 2, b_dr1, width=w_bar, bottom=d_dr1 + c_dr1, color="#e76f51", label=r"DR1 Bulge ($n \geq 2.5$)")

    ax.bar(x + w_bar / 2, d_narc, width=w_bar, color="#2a9d8f", alpha=0.45, hatch="//", edgecolor="#1b4332", label="narcissus (hatched)")
    ax.bar(x + w_bar / 2, c_narc, width=w_bar, bottom=d_narc, color="#e9c46a", alpha=0.45, hatch="//", edgecolor="#7f5539")
    ax.bar(x + w_bar / 2, b_narc, width=w_bar, bottom=d_narc + c_narc, color="#e76f51", alpha=0.45, hatch="//", edgecolor="#9b2226")

    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel("Population fraction [%]")
    ax.set_ylim(0, 122)
    ax.set_title("C. Sersic Morphology Mix: DR1 vs narcissus")
    ax.legend(frameon=False, loc="upper right", fontsize=8.0, ncol=2)

    fig.suptitle(
        "Curiosity Delta Burst 9: Euclid DR1 (184 deg²) Space-Resolved Morphology vs narcissus.population (Strictly Blind)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "delta_burst9_dr1_morphology_vs_narcissus.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_physical_vs_projection_pairs(s1: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    pd_b = s1["photoz_pair_decomp"]["by_tomo_bin"]

    # Panel A: Stacked bar of phys (<0.05), mid (0.05-0.15), proj (>0.15)
    ax = axes[0]
    f_phys = np.array([100 * pd_b[b]["f_phys_w"] for b in bins])
    f_mid = np.array([100 * pd_b[b]["f_mid_w"] for b in bins])
    f_proj = np.array([100 * pd_b[b]["f_proj_w"] for b in bins])

    ax.bar(x, f_phys, width=0.58, color="#264653", label=r"Physical same-$z$ ($|\Delta z|/(1+z)<0.05$)")
    ax.bar(x, f_mid, width=0.58, bottom=f_phys, color="#e9c46a", label=r"Intermediate ($0.05 \leq |\Delta z|/(1+z) \leq 0.15$)")
    ax.bar(x, f_proj, width=0.58, bottom=f_phys + f_mid, color="#e76f51", label=r"Chance projection ($>0.15$)")
    for i in range(len(bins)):
        ax.text(x[i], f_phys[i] / 2, f"{f_phys[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(x[i], f_phys[i] + f_mid[i] + f_proj[i] / 2, f"{f_proj[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={pd_b[b]['n_pairs']:,})" for b in bins])
    ax.set_ylabel("Fraction of unrecognized blends [%]")
    ax.set_ylim(0, 126)
    ax.set_title("A. DR1 Photo-z Blend Decomposition (184 deg²)")
    ax.legend(frameon=False, loc="upper center", fontsize=8.0)

    # Panel B: Separation & Flux Ratio (Physical vs Projection)
    ax = axes[1]
    sep_phys = [pd_b[b]["phys"]["sep_p25_p50_p75"][1] for b in bins]
    sep_proj = [pd_b[b]["proj"]["sep_p25_p50_p75"][1] for b in bins]
    fr_phys = [pd_b[b]["phys"]["flux_ratio_p25_p50_p75"][1] for b in bins]
    fr_proj = [pd_b[b]["proj"]["flux_ratio_p25_p50_p75"][1] for b in bins]

    ax.plot(x, sep_phys, "o-", color="#264653", lw=2.2, ms=7, label=r"Physical med $\Delta\theta$ [arcsec]")
    ax.plot(x, sep_proj, "s--", color="#e76f51", lw=2.2, ms=6.5, label=r"Projection med $\Delta\theta$ [arcsec]")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Median pair separation $\Delta\theta$ [arcsec]")
    ax.set_ylim(0.75, 1.85)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(x, fr_phys, "^-", color="#2a9d8f", lw=1.8, ms=6, label=r"Physical med $f_2/f_1$")
    ax2.plot(x, fr_proj, "v:", color="#f4a261", lw=1.8, ms=6, label=r"Projection med $f_2/f_1$")
    ax2.set_ylabel(r"Median companion flux ratio $f_2/f_1$")
    ax2.set_ylim(0.15, 0.80)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=8.0)
    ax.set_title("B. Pair Separation & Flux Ratio")

    # Panel C: Single-object pair-axis alignment e_radial & e_cross null
    ax = axes[2]
    tags = ["sep_0p5_1p0", "sep_1p0_1p5", "sep_1p5_2p0"]
    labels = ['0.5–1.0"', '1.0–1.5"', '1.5–2.0"']
    xt = np.arange(len(tags))
    ma = s1["photoz_pair_decomp"]["matched_sep_fr_alignment"]

    er_p = [ma[t]["phys"]["e_radial_mean_w"] for t in tags]
    er_pe = [ma[t]["phys"]["e_radial_err"] for t in tags]
    er_j = [ma[t]["proj"]["e_radial_mean_w"] for t in tags]
    er_je = [ma[t]["proj"]["e_radial_err"] for t in tags]
    ex_p = [ma[t]["phys"]["e_cross_mean_w"] for t in tags]
    ex_pe = [ma[t]["phys"]["e_cross_err"] for t in tags]
    ex_j = [ma[t]["proj"]["e_cross_mean_w"] for t in tags]
    ex_je = [ma[t]["proj"]["e_cross_err"] for t in tags]

    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.errorbar(xt - 0.12, er_p, yerr=er_pe, fmt="o-", color="#264653", lw=2.0, capsize=3, label=r"Physical $\langle e_{\rm rad}\rangle$")
    ax.errorbar(xt + 0.12, er_j, yerr=er_je, fmt="s--", color="#e76f51", lw=2.0, capsize=3, label=r"Projection $\langle e_{\rm rad}\rangle$")
    ax.errorbar(xt - 0.12, ex_p, yerr=ex_pe, fmt="^", color="#264653", alpha=0.45, capsize=2, label=r"Physical $\langle e_{\times}\rangle$ (null)")
    ax.errorbar(xt + 0.12, ex_j, yerr=ex_je, fmt="v", color="#e76f51", alpha=0.45, capsize=2, label=r"Projection $\langle e_{\times}\rangle$ (null)")
    ax.set_xticks(xt)
    ax.set_xticklabels(labels)
    ax.set_xlabel(r"DR1 pair separation ($f_2/f_1 \geq 0.25$)")
    ax.set_ylabel("Mean UNIONS blob ellipticity along pair axis")
    ax.set_title("C. Pair-Axis Alignment & Parity Null")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best", fontsize=8.0)

    fig.suptitle(
        "Curiosity Delta Burst 9: Euclid DR1 Physical Same-z Pairs vs Chance Projections (184 deg², Strictly Blind)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "delta_burst9_dr1_physical_vs_projection_pairs.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_coshear_and_morphology_dm(s2: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))

    # Panel A: Per-blend shear-response decomposition (R_coshear, R_1, R_2, R_pos)
    ax = axes[0]
    bs = s2["blend_response_sims"]
    dm_co = [100 * bs[f"{b}_phys_sersic_REGAUSS"]["delta_m_coshear"] for b in bins]
    dm_co_e = [100 * bs[f"{b}_phys_sersic_REGAUSS"]["delta_m_coshear_err"] for b in bins]
    dm_pr = [100 * bs[f"{b}_proj_sersic_REGAUSS"]["delta_m_primary"] for b in bins]
    dm_pr_e = [100 * bs[f"{b}_proj_sersic_REGAUSS"]["delta_m_primary_err"] for b in bins]
    dm_rw = [100 * bs[f"{b}_proj_sersic_REGAUSS"]["delta_m_resp_weighted"] for b in bins]
    dm_rw_e = [100 * bs[f"{b}_proj_sersic_REGAUSS"]["delta_m_resp_weighted_err"] for b in bins]
    dm_ind = [100 * bs[f"{b}_proj_sersic_REGAUSS"]["delta_m_independent"] for b in bins]
    dm_ind_e = [100 * bs[f"{b}_proj_sersic_REGAUSS"]["delta_m_independent_err"] for b in bins]

    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.errorbar(x - 0.12, dm_co, yerr=dm_co_e, fmt="o-", color="#2a9d8f", lw=2.2, capsize=3, label=r"Co-sheared physical ($R_{\rm co}-R_{\rm iso}$)")
    ax.errorbar(x, dm_rw, yerr=dm_rw_e, fmt="D--", color="#457b9d", lw=2.0, capsize=3, label=r"Response-weighted ($R_1+R_2-R_{\rm iso}$)")
    ax.errorbar(x + 0.12, dm_pr, yerr=dm_pr_e, fmt="s-", color="#e76f51", lw=2.2, capsize=3, label=r"Chance proj. primary ($R_1-R_{\rm iso}$)")
    ax.errorbar(x + 0.22, dm_ind, yerr=dm_ind_e, fmt="^", color="#9b2226", ms=5.5, capsize=2, label=r"Indep. shears $(\gamma_1,\gamma_2)$ MC")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Per-blend shear bias $\Delta m$ [%]")
    ax.set_title("A. Per-Blend Shear Response (90° CRN)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)

    # Panel B: Population-level UNIONS Delta m_blend (100% DR1 VIS<25 + 184 deg^2 photo-z)
    ax = axes[1]
    pop_v25 = s2["population_dm_blend"]["dr1_wide_vis25"]
    naive = [1e3 * pop_v25[b]["dm_naive_proj"] for b in bins]
    naive_e = [1e3 * pop_v25[b]["dm_naive_proj_err"] for b in bins]
    dr1_p = [1e3 * pop_v25[b]["dm_dr1_primary"] for b in bins]
    dr1_pe = [1e3 * pop_v25[b]["dm_dr1_primary_err"] for b in bins]
    dr1_lo = [1e3 * pop_v25[b]["dm_dr1_mid_as_proj"] for b in bins]
    dr1_hi = [1e3 * pop_v25[b]["dm_dr1_mid_as_phys"] for b in bins]
    dr1_rw = [1e3 * pop_v25[b]["dm_dr1_resp_weighted"] for b in bins]
    dr1_co = [1e3 * pop_v25[b]["dm_all_coshear"] for b in bins]

    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.errorbar(x, naive, yerr=naive_e, fmt="s--", color="#e76f51", lw=2.0, capsize=3, label="Naive 100% chance projection")
    ax.fill_between(x, dr1_lo, dr1_hi, color="#1b4965", alpha=0.20, label="DR1 mid-z bracket")
    ax.errorbar(x, dr1_p, yerr=dr1_pe, fmt="o-", color="#1b4965", lw=2.4, ms=7, capsize=3, label="DR1-weighted phys+proj (primary)")
    ax.plot(x, dr1_rw, "D:", color="#457b9d", lw=1.9, ms=6, label="DR1-weighted (response-weighted)")
    ax.plot(x, dr1_co, "^:", color="#2a9d8f", lw=1.6, ms=5.5, label="100% co-sheared floor")
    for i in range(len(bins)):
        ax.annotate(f"{dr1_p[i]:+.1f}", (x[i], dr1_p[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, color="#1b4965", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Population $\Delta m_{\rm blend}$ [$\times 10^{-3}$]")
    ax.set_title("B. UNIONS DR1-Weighted $\\Delta m_{\\rm blend}(S_1..S_4)$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)

    # Panel C: Morphology-driven Delta m_morph (REGAUSS & KSB)
    ax = axes[2]
    ms = s2["morphology_bias_sims"]
    dm_ds_reg = [1e3 * ms[f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus"] for b in bins]
    dm_ds_reg_e = [1e3 * ms[f"{b}_REGAUSS"]["dm_dr1_sersic_vs_narcissus_err"] for b in bins]
    dm_bd_reg = [1e3 * ms[f"{b}_REGAUSS"]["dm_dr1_bd_vs_narcissus"] for b in bins]
    dm_bd_reg_e = [1e3 * ms[f"{b}_REGAUSS"]["dm_dr1_bd_vs_narcissus_err"] for b in bins]
    dm_bdk_reg = [1e3 * ms[f"{b}_REGAUSS"]["dm_dr1_bdk_vs_narcissus"] for b in bins]
    dm_bdk_reg_e = [1e3 * ms[f"{b}_REGAUSS"]["dm_dr1_bdk_vs_narcissus_err"] for b in bins]
    dm_bd_ksb = [1e3 * ms[f"{b}_KSB"]["dm_dr1_bd_vs_narcissus"] for b in bins]
    dm_bd_ksb_e = [1e3 * ms[f"{b}_KSB"]["dm_dr1_bd_vs_narcissus_err"] for b in bins]

    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.errorbar(x - 0.15, dm_ds_reg, yerr=dm_ds_reg_e, fmt="o-", color="#264653", lw=2.0, capsize=3, label="DR1 Sersic − narcissus (REGAUSS)")
    ax.errorbar(x - 0.05, dm_bd_reg, yerr=dm_bd_reg_e, fmt="s-", color="#2a9d8f", lw=2.0, capsize=3, label="DR1 Bulge+Disk − narcissus (REGAUSS)")
    ax.errorbar(x + 0.05, dm_bdk_reg, yerr=dm_bdk_reg_e, fmt="^--", color="#e9c46a", lw=1.8, capsize=3, label="DR1 B+D+Knots − narcissus (REGAUSS)")
    ax.errorbar(x + 0.15, dm_bd_ksb, yerr=dm_bd_ksb_e, fmt="D:", color="#e76f51", lw=1.8, capsize=3, label="DR1 Bulge+Disk − narcissus (KSB)")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Morphology shift $\Delta m_{\rm morph}$ [$\times 10^{-3}$]")
    ax.set_title("C. DR1 Morphology $\\Delta m_{\\rm morph}$ vs narcissus")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best", fontsize=7.8)

    fig.suptitle(
        "Curiosity Delta Burst 9: Co-Sheared Physical Pairs vs Chance Projections & DR1 Morphology $\\Delta m$ (Strictly Blind Mocks)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "delta_burst9_coshear_and_morphology_dm.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    with open(STAGE1_JSON) as f:
        s1 = json.load(f)
    with open(STAGE2_JSON) as f:
        s2 = json.load(f)
    p1 = make_fig1_morphology_vs_narcissus(s1)
    p2 = make_fig2_physical_vs_projection_pairs(s1)
    p3 = make_fig3_coshear_and_morphology_dm(s2)
    print("Generated figures:", p1, p2, p3, sep="\n  ")


if __name__ == "__main__":
    main()
