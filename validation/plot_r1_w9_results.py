#!/usr/bin/env python3
"""Plot River 1 Wave 9 co-sheared Euclid DR1 real-sky Balrog calibration figures.

Generates 3 publication-grade figures in `/project/6001537/cmurray/holiday_watershed/figures/`:
  1. `r1_w9_physical_decomposition_s1_s4.png`
  2. `r1_w9_coshear_mitigation_genshear_vs_metacal.png`
  3. `r1_w9_chromatic_psf_sensitivity.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w9_coshear_real_sky_balrog_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

BINS = ("S1", "S2", "S3", "S4")
KEY_ESTS = ("gs_0.4_smooth", "mcal_0.707", "mcal_0.4")
ALL_ESTS = ("mcal_0.707", "mcal_0.4", "gs_0.707", "gs_0.4", "gs_0.4_smooth")

EST_LABELS = {
    "mcal_0.707": "Metacal (>0.707)",
    "mcal_0.4": "Metacal (>0.4)",
    "gs_0.707": "genshear (>0.707)",
    "gs_0.4": "genshear (>0.4)",
    "gs_0.4_smooth": "genshear (>0.4 smooth)",
}
EST_COLORS = {
    "mcal_0.707": "#1f4e79",
    "mcal_0.4": "#5b9bd5",
    "gs_0.707": "#8c564b",
    "gs_0.4": "#d97706",
    "gs_0.4_smooth": "#15803d",
}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "figure.dpi": 180,
    })


def plot_physical_decomposition(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.1), constrained_layout=True)
    x = np.arange(len(BINS))

    # Panel (a): Sub-0.5% per-bin S1-S4 calibration on full DR1 co-sheared real sky vs nominal & syn
    ax = axes[0]
    ax.axhspan(-0.5, 0.5, color="#bbf7d0", alpha=0.40, zorder=0, label="±0.5% band")
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--", zorder=1)
    arm_specs = [
        ("syn_isolated__static_res_rbf", "Isolated syn sky", "o--", -0.18, 0.65),
        ("real_uberseg_nom__static_res_rbf", "Real uberseg sky (chance proj)", "s-", 0.0, 0.85),
        ("real_uberseg_dr1_coshear__static_res_rbf", "Real sky + DR1 co-shear pop", "D-", +0.18, 1.0),
    ]
    for arm, lbl, fmt, dx, alpha in arm_specs:
        vals = [100.0 * data["arms"][arm]["results"][b]["gs_0.4_smooth"]["m"] for b in BINS]
        errs = [100.0 * data["arms"][arm]["results"][b]["gs_0.4_smooth"]["m_err"] for b in BINS]
        ax.errorbar(
            x + dx, vals, yerr=errs, fmt=fmt, capsize=3, ms=5.5, lw=1.6, alpha=alpha,
            label=f"gs_0.4_smooth: {lbl}",
        )
    # Overlay mcal_0.707 on DR1 co-shear pop
    mc_v = [100.0 * data["arms"]["real_uberseg_dr1_coshear__static_res_rbf"]["results"][b]["mcal_0.707"]["m"] for b in BINS]
    mc_e = [100.0 * data["arms"]["real_uberseg_dr1_coshear__static_res_rbf"]["results"][b]["mcal_0.707"]["m_err"] for b in BINS]
    ax.errorbar(
        x + 0.28, mc_v, yerr=mc_e, fmt="^:", capsize=3, ms=5.5, lw=1.4,
        color=EST_COLORS["mcal_0.707"], label="mcal_0.707: Real sky + DR1 co-shear",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel("Multiplicative bias $m$ [%]")
    ax.set_title("(a) Sub-0.5% $S1$–$S4$ real-sky calibration")
    ax.legend(fontsize=7.8, loc="lower left")

    # Panel (b): Physical decomposition of real-sky m(S1-S4) for gs_0.4_smooth + uberseg sensitivity
    ax = axes[1]
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    w = 0.20
    m_iso = [100.0 * data["decomposition"][b]["gs_0.4_smooth"]["m_isolated_syn"] for b in BINS]
    m_iso_e = [100.0 * data["decomposition"][b]["gs_0.4_smooth"]["m_isolated_syn_err"] for b in BINS]
    dm_sky = [100.0 * data["decomposition"][b]["gs_0.4_smooth"]["dm_real_sky_chance_and_uberseg"]["delta_m"] for b in BINS]
    dm_sky_e = [100.0 * data["decomposition"][b]["gs_0.4_smooth"]["dm_real_sky_chance_and_uberseg"]["delta_m_err"] for b in BINS]
    dm_co = [100.0 * data["decomposition"][b]["gs_0.4_smooth"]["dm_dr1_coshear_pop_shift"]["delta_m"] for b in BINS]
    dm_co_e = [100.0 * data["decomposition"][b]["gs_0.4_smooth"]["dm_dr1_coshear_pop_shift"]["delta_m_err"] for b in BINS]
    dm_th = [100.0 * data["uberseg_sensitivity"][b]["gs_0.4_smooth"]["thresh25_minus_nom"]["delta_m"] for b in BINS]
    dm_th_e = [100.0 * data["uberseg_sensitivity"][b]["gs_0.4_smooth"]["thresh25_minus_nom"]["delta_m_err"] for b in BINS]
    dm_dl = [100.0 * data["uberseg_sensitivity"][b]["gs_0.4_smooth"]["dilate2_minus_nom"]["delta_m"] for b in BINS]
    dm_dl_e = [100.0 * data["uberseg_sensitivity"][b]["gs_0.4_smooth"]["dilate2_minus_nom"]["delta_m_err"] for b in BINS]

    ax.bar(x - 1.5 * w, m_iso, width=w, yerr=m_iso_e, capsize=2.5, color="#94a3b8", label="Isolated noise + PSF")
    ax.bar(x - 0.5 * w, dm_sky, width=w, yerr=dm_sky_e, capsize=2.5, color="#dc2626", alpha=0.85, label="Real sky + uberseg")
    ax.bar(x + 0.5 * w, dm_co, width=w, yerr=dm_co_e, capsize=2.5, color="#15803d", alpha=0.85, label="DR1 co-sheared phys pairs")
    ax.errorbar(x + 1.45 * w, dm_th, yerr=dm_th_e, fmt="o", ms=5, capsize=2.5, color="#7c3aed", label="Uberseg $\\sigma_{\\rm det}=2.5$ shift")
    ax.errorbar(x + 1.65 * w, dm_dl, yerr=dm_dl_e, fmt="s", ms=5, capsize=2.5, color="#ea580c", label="Uberseg dilate +2px shift")
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel("Bias contribution $\\Delta m$ [%]")
    ax.set_title("(b) Exact physical decomposition (gs_0.4_smooth)")
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel (c): Size-split Delta m_size closure (nominal real sky vs DR1 co-sheared pop)
    ax = axes[2]
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.45, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(KEY_ESTS):
        dx = (ei - 1) * 0.22
        v_nom = [100.0 * data["arms"]["real_uberseg_nom__static_res_rbf"]["results"][b][est]["delta_m_size"] for b in BINS]
        e_nom = [100.0 * data["arms"]["real_uberseg_nom__static_res_rbf"]["results"][b][est]["delta_m_size_err"] for b in BINS]
        v_pop = [100.0 * data["arms"]["real_uberseg_dr1_coshear__static_res_rbf"]["results"][b][est]["delta_m_size"] for b in BINS]
        e_pop = [100.0 * data["arms"]["real_uberseg_dr1_coshear__static_res_rbf"]["results"][b][est]["delta_m_size_err"] for b in BINS]
        ax.errorbar(x + dx - 0.04, v_nom, yerr=e_nom, fmt="o:", capsize=2.5, ms=4.5, lw=1.1, color=EST_COLORS[est], alpha=0.55)
        ax.errorbar(x + dx + 0.04, v_pop, yerr=e_pop, fmt="D-", capsize=2.5, ms=5.2, lw=1.5, color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel(r"Size-split $\Delta m_{\mathrm{size}} = m_{\mathrm{small}} - m_{\mathrm{large}}$ [%]")
    ax.set_title("(c) Size-split closure (dashed=nom, solid=+DR1)")
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle(
        "River 1 Wave 9: Sub-0.5% Real-Sky Balrog Calibration & Physical Decomposition (20 UNIONS tiles, 27k CRN pairs, Euclid DR1)",
        fontsize=12.2, fontweight="bold",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "r1_w9_physical_decomposition_s1_s4.png", dpi=180)
    plt.close(fig)


def plot_coshear_mitigation(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), constrained_layout=True)
    x = np.arange(len(BINS))

    # Panel (a): 100%-blend per-blend bias: unsheared vs co-sheared DR1 physical companion
    ax = axes[0]
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(KEY_ESTS):
        dx = (ei - 1) * 0.22
        v_un = [100.0 * data["coshear_mitigation"][b][est]["dm_unsheared"] for b in BINS]
        e_un = [100.0 * data["coshear_mitigation"][b][est]["dm_unsheared_err"] for b in BINS]
        v_co = [100.0 * data["coshear_mitigation"][b][est]["dm_coshear"] for b in BINS]
        e_co = [100.0 * data["coshear_mitigation"][b][est]["dm_coshear_err"] for b in BINS]
        ax.errorbar(
            x + dx - 0.04, v_un, yerr=e_un, fmt="o--", capsize=3, ms=5.0, lw=1.3,
            color=EST_COLORS[est], alpha=0.55, label=f"{EST_LABELS[est]} (unsheared)",
        )
        ax.errorbar(
            x + dx + 0.04, v_co, yerr=e_co, fmt="s-", capsize=3, ms=5.5, lw=1.7,
            color=EST_COLORS[est], label=f"{EST_LABELS[est]} (co-sheared)",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel("Per-blend multiplicative bias $\\Delta m_{\\mathrm{blend}}$ [%]")
    ax.set_title("(a) 100%-blend bias: unsheared vs co-sheared DR1 companion")
    ax.legend(fontsize=7.6, ncol=2, loc="lower left")

    # Panel (b): Co-shear mitigation fraction (%) vs Burst 9-11 GalSim Metacal range (33-61%)
    ax = axes[1]
    ax.axhspan(33.0, 61.0, color="#fef08a", alpha=0.45, zorder=0, label="Burst 9–11 GalSim Metacal range (33–61%)")
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(KEY_ESTS):
        dx = (ei - 1) * 0.18
        v_m = [100.0 * data["coshear_mitigation"][b][est]["mitigation_frac"] for b in BINS]
        e_m = [100.0 * data["coshear_mitigation"][b][est]["mitigation_frac_err"] for b in BINS]
        ax.errorbar(
            x + dx, v_m, yerr=e_m, fmt="D-", capsize=3, ms=6.0, lw=1.7,
            color=EST_COLORS[est], label=EST_LABELS[est],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel(r"Co-shear mitigation $1 - \Delta m_{\mathrm{coshear}} / \Delta m_{\mathrm{unsheared}}$ [%]")
    ax.set_title("(b) Real-sky co-shear cancellation: genshear vs metacal")
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        "River 1 Wave 9: Direct Real-Sky Co-Shear Cancellation of Euclid DR1 Physical Same-z Pairs (Noise-Replaced Uberseg)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(FIG_DIR / "r1_w9_coshear_mitigation_genshear_vs_metacal.png", dpi=180)
    plt.close(fig)


def plot_chromatic_sensitivity(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)
    x = np.arange(len(BINS))
    gs_ests = ("gs_0.707", "gs_0.4", "gs_0.4_smooth")

    # Panel (a): genshear unmitigated 4000A-break shift (zoomed to UNIONS +-0.30% budget)
    ax = axes[0]
    ax.axhspan(-0.30, 0.30, color="#fee2e2", alpha=0.45, zorder=0, label="UNIONS ±0.30% budget")
    ax.axhspan(-0.05, 0.05, color="#dcfce7", alpha=0.55, zorder=0, label="±0.05% target")
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(gs_ests):
        dx = (ei - 1) * 0.16
        vals = [100.0 * data["chromatic_sensitivity"][b][est]["unmitigated_minus_nom"]["delta_m"] for b in BINS]
        errs = [100.0 * data["chromatic_sensitivity"][b][est]["unmitigated_minus_nom"]["delta_m_err"] for b in BINS]
        ax.errorbar(x + dx, vals, yerr=errs, fmt="o-", capsize=3, ms=5.5, lw=1.6, color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylim(-0.35, 0.35)
    ax.set_ylabel(r"Chromatic shear bias $\Delta m_{\mathrm{chrom}}$ [%]")
    ax.set_title("(a) genshear: unmitigated 4000$\\AA$-break shift")
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel (b): genshear after Burst 11 2-color correction (zoomed to +-0.10%)
    ax = axes[1]
    ax.axhspan(-0.05, 0.05, color="#dcfce7", alpha=0.60, zorder=0, label="±0.05% target")
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(gs_ests):
        dx = (ei - 1) * 0.16
        vals = [100.0 * data["chromatic_sensitivity"][b][est]["two_color_corr_minus_nom"]["delta_m"] for b in BINS]
        errs = [100.0 * data["chromatic_sensitivity"][b][est]["two_color_corr_minus_nom"]["delta_m_err"] for b in BINS]
        ax.errorbar(x + dx, vals, yerr=errs, fmt="s-", capsize=3, ms=5.5, lw=1.6, color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylim(-0.08, 0.08)
    ax.set_ylabel(r"Residual $\Delta m_{\mathrm{chrom}}$ [%]")
    ax.set_title("(b) genshear: after 2-color $\\delta T_{\\mathrm{PSF}}(g-r, r-i | S_b)$")
    ax.legend(fontsize=8.0, loc="lower left")

    # Panel (c): genshear vs Metacal chromatic perturbation stability (unmitigated)
    ax = axes[2]
    ax.axhspan(-0.30, 0.30, color="#fee2e2", alpha=0.45, zorder=0, label="UNIONS ±0.30% budget")
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(("mcal_0.707", "mcal_0.4", "gs_0.4_smooth")):
        dx = (ei - 1) * 0.18
        vals = [100.0 * data["chromatic_sensitivity"][b][est]["unmitigated_minus_nom"]["delta_m"] for b in BINS]
        errs = [100.0 * data["chromatic_sensitivity"][b][est]["unmitigated_minus_nom"]["delta_m_err"] for b in BINS]
        ax.errorbar(x + dx, vals, yerr=errs, fmt="D-", capsize=3, ms=5.5, lw=1.6, color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x)
    ax.set_xticklabels(BINS)
    ax.set_ylabel(r"Unmitigated $\Delta m_{\mathrm{chrom}}$ [%]")
    ax.set_title("(c) Real-sky stability: Metacal vs genshear")
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle(
        "River 1 Wave 9: Exact-CRN MegaCam Chromatic PSF Sensitivity on Real UNIONS Sky (genshear vs metacal)",
        fontsize=12.0, fontweight="bold",
    )
    fig.savefig(FIG_DIR / "r1_w9_chromatic_psf_sensitivity.png", dpi=180)
    plt.close(fig)


def main() -> None:
    _style()
    data = json.loads(SUMMARY_JSON.read_text())
    plot_physical_decomposition(data)
    plot_coshear_mitigation(data)
    plot_chromatic_sensitivity(data)
    print("Wrote 3 Wave 9 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
