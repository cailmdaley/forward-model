#!/usr/bin/env python3
"""Generate publication-grade figures for River 1 Wave 11:
  1. r1_w11_alpha_psf_and_xi_plus_budget.png
  2. r1_w11_fom_pareto_and_astrom_stability.png

HARD BLINDING WALL: Strictly injected-mock Balrog + star-only MegaCam PSF
correlations. ZERO real galaxy shear (`e1, e2`) or cosmology!
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w11_practical_decoupled_centroiding_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
BINS = ("S1", "S2", "S3", "S4")


def _set_style() -> None:
    plt.rcParams.update({
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_fig1_alpha_and_budget(summary: dict) -> Path:
    recipes = summary["recipes"]
    budgets = summary["xi_plus_budgets_ge_3arcmin"]

    ordered = [
        ("mcal_0.707_coupled_round", "Metacal 0.707 (coupled)", "#b2182b"),
        ("baseline_coupled_round", "gs_0.4_smooth (coupled r)", "#d95f02"),
        ("baseline_true_cen", "gs_0.4_smooth (true center)", "#636363"),
        ("split_2_5_partial", "A: Partial 2→5 exp", "#fdae6b"),
        ("split_1_5_partial", "A: Partial 1→5 exp", "#e6ab02"),
        ("split_2_3_single", "A: Single-half 2→3 exp", "#6baed6"),
        ("split_2_3_cross", "A: Cross-coadd 2↔3 exp", "#2171b5"),
        ("split_2_2_cross", "A: Cross-coadd 2↔2 exp", "#08519c"),
        ("split_1_4_single", "A: Leave-1-out 1→4 exp", "#756bb1"),
        ("split_1_4_cross", "A: Cross-coadd 1↔4 exp", "#54278f"),
        ("ext_snr0p5_ast0p05", "B: Ext 0.5× S/N, 0.05″", "#74c476"),
        ("ext_snr1p0_ast0p05", "B: Ext 1× S/N, 0.05″", "#31a354"),
        ("ext_snr2p0_ast0p05", "B: Ext 2× S/N, 0.05″", "#006d2c"),
        ("ext_snr1p0_ast0p10", "B: Ext 1× S/N, 0.10″", "#41b6c4"),
        ("ext_snr5p0_ast0p02", "B: Euclid VIS (5×, 0.02″)", "#1b9e77"),
    ]
    ordered = [(k, lbl, col) for k, lbl, col in ordered if k in recipes]

    y_pos = np.arange(len(ordered))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.8), sharey=True)

    # Panel 1: alpha_PSF (pooled and S4)
    ax0 = axes[0]
    ax0.axvline(0.0, color="0.25", lw=1.0)
    ax0.axvspan(-0.006, 0.006, color="#d9f0d3", alpha=0.35, zorder=0, label="Clean target |α| < 0.006")
    for idx, (k, lbl, col) in enumerate(ordered):
        y = y_pos[idx]
        ap = recipes[k]["pooled"]["alpha_psf"]
        ep = recipes[k]["pooled"]["alpha_psf_err"]
        a4 = recipes[k]["S4"]["alpha_psf"]
        e4 = recipes[k]["S4"]["alpha_psf_err"]
        ax0.errorbar(ap, y + 0.14, xerr=ep, fmt="o", color=col, ms=5.8, lw=1.6, capsize=2.5,
                     label="Pooled (S1–S4)" if idx == 0 else None)
        ax0.errorbar(a4, y - 0.14, xerr=e4, fmt="s", color=col, mfc="white", ms=5.5, lw=1.4, capsize=2.2,
                     label="Faint bin S4" if idx == 0 else None)

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([lbl for _, lbl, _ in ordered])
    ax0.set_xlabel(r"PSF ellipticity leakage $\alpha_{\rm PSF} = d\langle \hat{g}\rangle / de_{\rm PSF}$")
    ax0.set_title(r"Tomographic $\alpha_{\rm PSF}$ (20-Tile Real Sky + Uberseg, ±$e_{\rm PSF}$ CRN)")
    ax0.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel 2: max |dxi_+/xi_+| (%) at theta >= 3'
    ax1 = axes[1]
    ax1.axvline(0.30, color="#b2182b", lw=1.6, ls="--", label="UNIONS 0.30% budget")
    h = 0.34
    for idx, (k, lbl, col) in enumerate(ordered):
        y = y_pos[idx]
        bp = budgets[k]["pooled"]["max_abs_frac_leakage"] * 100.0
        b4 = budgets[k]["S4"]["max_abs_frac_leakage"] * 100.0
        ax1.barh(y + h / 2, max(bp, 1e-4), height=h, color=col, alpha=0.90,
                 label="Pooled" if idx == 0 else None)
        ax1.barh(y - h / 2, max(b4, 1e-4), height=h, color=col, alpha=0.42, hatch="//", edgecolor=col,
                 label="S4 (faintest bin)" if idx == 0 else None)

    ax1.set_xscale("log")
    ax1.set_xlim(3e-3, 5.0)
    ax1.set_xlabel(r"Max $|\Delta\xi_+^{\rm leak} / \xi_+|$ at $\theta \geq 3'$ [%] (star-only MegaCam $\rho_0,\rho_2$)")
    ax1.set_title(r"Propagated UNIONS Coadd $\Delta\xi_+/\xi_+$ Budget ($\theta \geq 3'$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Subtle group dividers
    for ax in axes:
        ax.axhline(len(ordered) - 3.5, color="0.7", lw=0.8, ls=":")
        ax.axhline(len(ordered) - 10.5, color="0.7", lw=0.8, ls=":")

    fig.suptitle(
        "River 1 Wave 11: Practical Decoupled Centroiding for UNIONS v2.2+ genshear (Euclid DR1-Only)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w11_alpha_psf_and_xi_plus_budget.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_pareto_and_astrom(summary: dict) -> Path:
    recipes = summary["recipes"]
    c_gs = summary["contrasts_vs_coupled_gs"]
    c_mc = summary["contrasts_vs_mcal_0p707"]
    c_tr = summary["contrasts_vs_true_cen"]
    budgets = summary["xi_plus_budgets_ge_3arcmin"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1))

    # Panel A: Pareto frontier (Pooled FoM / Metacal vs |alpha_PSF| in S4)
    ax = axes[0]
    ax.axhline(1.0, color="#b2182b", lw=1.2, ls="--", label="mcal_0.707 FoM parity (1.0×)")
    gs_vs_mc = c_mc["baseline_coupled_round"]["pooled"]["fom_ratio"]
    ax.axhline(gs_vs_mc, color="#d95f02", lw=1.1, ls=":", label=f"Coupled gs_0.4_smooth ({gs_vs_mc:.3f}×)")
    ax.axvspan(0.0, 0.008, color="#d9f0d3", alpha=0.30, zorder=0, label="S4 budget pass zone")

    pts = [
        ("mcal_0.707_coupled_round", "Metacal 0.707", "#b2182b", "v", (5, 4)),
        ("baseline_coupled_round", "Coupled gs", "#d95f02", "^", (-46, 5)),
        ("split_2_5_partial", "A: 2→5 partial", "#fdae6b", "P", (5, 4)),
        ("split_1_5_partial", "A: 1→5 partial", "#e6ab02", "P", (5, 4)),
        ("split_2_3_single", "A: 2→3 single", "#6baed6", "o", (5, -10)),
        ("split_2_3_cross", "A: 2↔3 cross", "#2171b5", "s", (-16, -15)),
        ("split_2_2_cross", "A: 2↔2 cross", "#08519c", "D", (5, -2)),
        ("split_1_4_single", "A: 1→4 single", "#756bb1", "o", (5, 2)),
        ("split_1_4_cross", "A: 1↔4 cross", "#54278f", "s", (6, 2)),
        ("ext_snr0p5_ast0p05", "B: 0.5×, 0.05″", "#74c476", "o", (5, 3)),
        ("ext_snr1p0_ast0p05", "B: 1×, 0.05″", "#31a354", "s", (5, 3)),
        ("ext_snr2p0_ast0p05", "B: 2×, 0.05″", "#006d2c", "D", (-54, 10)),
        ("ext_snr1p0_ast0p10", "B: 1×, 0.10″", "#41b6c4", "X", (5, 3)),
        ("ext_snr5p0_ast0p02", "B: Euclid VIS", "#1b9e77", "*", (6, 6)),
    ]
    for k, lbl, col, mk, offset in pts:
        if k not in recipes:
            continue
        x = abs(recipes[k]["S4"]["alpha_psf"])
        y = c_mc[k]["pooled"]["fom_ratio"]
        ye = c_mc[k]["pooled"]["fom_ratio_err"]
        ms = 11.0 if mk == "*" else 6.8
        ax.errorbar(x, y, yerr=ye, fmt=mk, color=col, ms=ms, lw=1.3, capsize=2.0, zorder=4)
        ax.annotate(lbl, (x, y), xytext=offset, textcoords="offset points", fontsize=7.3, color=col)

    ax.set_xlabel(r"Faint-bin PSF leakage $|\alpha_{\rm PSF}({\rm S4})|$")
    ax.set_ylabel(r"Pooled $\mathrm{FoM} / \mathrm{FoM}(\mathrm{mcal\_0.707})$")
    ax.set_title("FoM vs PSF-Leakage Pareto Frontier")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: Recipe B m-bias & FoM retention vs astrometric jitter sigma_astrom (S/N_det/S/N_r = 1.0)
    ax1 = axes[1]
    ast_keys = [
        ("ext_snr1p0_ast0p00", 0.00),
        ("ext_snr1p0_ast0p02", 0.02),
        ("ext_snr1p0_ast0p05", 0.05),
        ("ext_snr1p0_ast0p10", 0.10),
    ]
    xs = np.array([v for _, v in ast_keys])
    dm_p = np.array([c_tr[k]["pooled"]["delta_m"] * 100.0 for k, _ in ast_keys])
    dme_p = np.array([c_tr[k]["pooled"]["delta_m_err"] * 100.0 for k, _ in ast_keys])
    dm_4 = np.array([c_tr[k]["S4"]["delta_m"] * 100.0 for k, _ in ast_keys])
    dme_4 = np.array([c_tr[k]["S4"]["delta_m_err"] * 100.0 for k, _ in ast_keys])
    fom_p = np.array([c_gs[k]["pooled"]["fom_ratio"] * 100.0 for k, _ in ast_keys])
    fome_p = np.array([c_gs[k]["pooled"]["fom_ratio_err"] * 100.0 for k, _ in ast_keys])

    ax1.axhline(0.0, color="0.3", lw=0.9)
    ax1.axhspan(-0.5, 0.5, color="#d9f0d3", alpha=0.30, zorder=0, label=r"$|\Delta m| < 0.5\%$ target")
    ax1.errorbar(xs, dm_p, yerr=dme_p, fmt="o-", color="#2171b5", lw=1.7, capsize=3, label=r"$\Delta m$ Pooled [%]")
    ax1.errorbar(xs, dm_4, yerr=dme_4, fmt="s--", color="#08519c", mfc="white", lw=1.4, capsize=2.5, label=r"$\Delta m$ S4 [%]")
    ax1.set_xlabel(r"Astrometric / color-gradient jitter $\sigma_{\rm astrom}$ [arcsec]")
    ax1.set_ylabel(r"Multiplicative shift $\Delta m$ vs true center [%]", color="#2171b5")
    ax1.tick_params(axis="y", labelcolor="#2171b5")
    ax1.set_title(r"Recipe B Stability vs $\sigma_{\rm astrom}$ ($\mathrm{S/N}_{\rm det}/\mathrm{S/N}_r=1$)")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.errorbar(xs, fom_p, yerr=fome_p, fmt="D-", color="#1b9e77", lw=1.7, capsize=3, label="FoM retention [%]")
    ax1r.set_ylabel("FoM retention vs coupled gs [%]", color="#1b9e77")
    ax1r.tick_params(axis="y", labelcolor="#1b9e77")
    ax1r.set_ylim(75.0, 105.0)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel C: Recipe B FoM retention & cen_rms vs S/N_det / S/N_r (at sigma_astrom = 0.05")
    ax2 = axes[2]
    snr_keys = [
        ("ext_snr0p5_ast0p05", 0.5),
        ("ext_snr1p0_ast0p05", 1.0),
        ("ext_snr2p0_ast0p05", 2.0),
        ("ext_snr5p0_ast0p05", 5.0),
    ]
    sx = np.array([v for _, v in snr_keys])
    sfom_p = np.array([c_gs[k]["pooled"]["fom_ratio"] * 100.0 for k, _ in snr_keys])
    sfome_p = np.array([c_gs[k]["pooled"]["fom_ratio_err"] * 100.0 for k, _ in snr_keys])
    sfom_4 = np.array([c_gs[k]["S4"]["fom_ratio"] * 100.0 for k, _ in snr_keys])
    sfome_4 = np.array([c_gs[k]["S4"]["fom_ratio_err"] * 100.0 for k, _ in snr_keys])
    scrms = np.array([recipes[k]["pooled"]["cen_rms_arcsec"] for k, _ in snr_keys])

    ax2.axhline(100.0, color="0.4", lw=1.0, ls=":")
    ax2.errorbar(sx, sfom_p, yerr=sfome_p, fmt="o-", color="#1b9e77", lw=1.8, capsize=3, label="Pooled FoM ret. (0.05″)")
    ax2.errorbar(sx, sfom_4, yerr=sfome_4, fmt="s--", color="#006d2c", mfc="white", lw=1.5, capsize=2.5, label="S4 FoM ret. (0.05″)")
    # Euclid VIS point
    if "ext_snr5p0_ast0p02" in recipes:
        vis_p = c_gs["ext_snr5p0_ast0p02"]["pooled"]["fom_ratio"] * 100.0
        ax2.plot(5.0, vis_p, marker="*", color="#e6ab02", ms=12.0, ls="none", zorder=5, label=f"Euclid VIS (5×, 0.02″): {vis_p:.1f}%")
    ax2.set_xscale("log")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(["0.5×", "1×", "2×", "5×"])
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xlabel(r"Detection-band S/N ratio $\mathrm{S/N}_{\rm det} / \mathrm{S/N}_r$")
    ax2.set_ylabel("FoM retention vs coupled gs [%]")
    ax2.set_ylim(75.0, 105.0)
    ax2.set_title(r"Recipe B Depth Scaling ($\sigma_{\rm astrom} = 0.05''$)")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(sx, scrms, "D:", color="#756bb1", lw=1.5, ms=5.0, label="Centroid RMS [arcsec]")
    ax2r.set_ylabel("Pooled centroid RMS [arcsec]", color="#756bb1")
    ax2r.tick_params(axis="y", labelcolor="#756bb1")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.suptitle(
        "River 1 Wave 11: FoM Retention, Astrometric Jitter Stability & Depth Scaling (20-Tile Real Sky + Uberseg)",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w11_fom_pareto_and_astrom_stability.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(DATA_JSON.read_text())
    p1 = plot_fig1_alpha_and_budget(summary)
    p2 = plot_fig2_pareto_and_astrom(summary)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
