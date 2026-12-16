#!/usr/bin/env python3
"""Plot River 1 Wave 8 multi-tile real-sky Balrog `genshear` vs `metacal` calibration figures.

Generates 3 publication-grade figures in `/project/6001537/cmurray/holiday_watershed/figures/`:
  1. `r1_w8_real_sky_balrog_m_and_fom.png`
  2. `r1_w8_tomographic_s1_s4_calibration.png`
  3. `r1_w8_psf_model_comparison_real_sky.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w8_real_sky_balrog_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

ESTIMATORS = ("mcal_0.707", "mcal_0.4", "gs_0.707", "gs_0.4", "gs_0.4_smooth")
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
BINS = ("S1", "S2", "S3", "S4")


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "figure.dpi": 180,
    })


def plot_hero_m_and_fom(data: dict) -> None:
    sky_arms = [
        ("syn_matched__exact_psf", "Synthetic sky\n(matched RMS)"),
        ("real_unmasked__exact_psf", "Real UNIONS sky\n(unmasked)"),
        ("real_uberseg__exact_psf", "Real UNIONS sky\n(uberseg masked)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    x = np.arange(len(sky_arms))
    offsets = np.linspace(-0.30, 0.30, len(ESTIMATORS))

    # Panel A: Multiplicative bias m [%]
    ax = axes[0]
    ax.axhspan(-0.5, 0.5, color="#bbf7d0", alpha=0.45, zorder=0, label="±0.5% target")
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.35, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--", zorder=1)
    for ei, est in enumerate(ESTIMATORS):
        vals = [100.0 * data["arms"][arm]["results"]["pooled"][est]["m"] for arm, _ in sky_arms]
        errs = [100.0 * data["arms"][arm]["results"]["pooled"][est]["m_err"] for arm, _ in sky_arms]
        ax.errorbar(
            x + offsets[ei], vals, yerr=errs, fmt="o-", capsize=3, ms=5.5, lw=1.4,
            color=EST_COLORS[est], label=EST_LABELS[est],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sky_arms])
    ax.set_ylabel("Multiplicative bias $m$ [%]")
    ax.set_title("(a) Pooled $m$ across sky arms (20 tiles, DR1)")
    ax.legend(fontsize=8.3, loc="lower left")

    # Panel B: Shear-info FoM ratio relative to mcal_0.707
    ax = axes[1]
    ax.axhline(1.0, color="0.3", lw=1.0, ls="--")
    for ei, est in enumerate(ESTIMATORS):
        vals = [data["fom_vs_mcal0707"]["pooled"][arm][est]["fom_ratio"] for arm, _ in sky_arms]
        errs = [data["fom_vs_mcal0707"]["pooled"][arm][est]["fom_ratio_err"] for arm, _ in sky_arms]
        ax.errorbar(
            x + offsets[ei], vals, yerr=errs, fmt="s-", capsize=3, ms=5.5, lw=1.4,
            color=EST_COLORS[est], label=EST_LABELS[est],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sky_arms])
    ax.set_ylabel(r"Effective shear-info $\mathrm{FoM} / \mathrm{FoM}(\mathrm{mcal}_{0.707})$")
    ax.set_title("(b) Shear-information FoM gain on real sky")

    # Panel C: Size-split Delta m_size [%] on real_uberseg vs syn_matched
    ax = axes[2]
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.4, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(ESTIMATORS):
        vals = [100.0 * data["arms"][arm]["results"]["pooled"][est]["delta_m_size"] for arm, _ in sky_arms]
        errs = [100.0 * data["arms"][arm]["results"]["pooled"][est]["delta_m_size_err"] for arm, _ in sky_arms]
        ax.errorbar(
            x + offsets[ei], vals, yerr=errs, fmt="D-", capsize=3, ms=5.2, lw=1.4,
            color=EST_COLORS[est], label=EST_LABELS[est],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sky_arms])
    ax.set_ylabel(r"Size-split $\Delta m_{\mathrm{size}} = m_{\mathrm{small}} - m_{\mathrm{large}}$ [%]")
    ax.set_title("(c) Size-split closure across sky arms")

    n_tiles = data["n_tiles"]
    n_pairs = data["n_pairs_total"]
    fig.suptitle(
        f"River 1 Wave 8: Multi-Tile Real-Sky Balrog Calibration ({n_tiles} real UNIONS tiles, "
        f"{n_pairs:,} CRN pairs, Euclid DR1 morphology)",
        fontsize=12.5, fontweight="bold",
    )
    out = FIG_DIR / "r1_w8_real_sky_balrog_m_and_fom.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_tomographic_s1_s4(data: dict) -> None:
    arm = "real_uberseg__static_res_rbf"
    focus = ("mcal_0.707", "mcal_0.4", "gs_0.4", "gs_0.4_smooth")
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), constrained_layout=True)
    x = np.arange(len(BINS))
    offsets = np.linspace(-0.22, 0.22, len(focus))

    # (a) m(S1-S4)
    ax = axes[0, 0]
    ax.axhspan(-0.5, 0.5, color="#bbf7d0", alpha=0.45, zorder=0)
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.35, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(focus):
        vals = [100.0 * data["arms"][arm]["results"][b][est]["m"] for b in BINS]
        errs = [100.0 * data["arms"][arm]["results"][b][est]["m_err"] for b in BINS]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="o-", capsize=3, ms=6, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels(BINS)
    ax.set_ylabel("Multiplicative bias $m$ [%]")
    ax.set_title("(a) Multiplicative bias $m$ per tomographic bin")
    ax.legend(fontsize=8.8)

    # (b) FoM per pair
    ax = axes[0, 1]
    for ei, est in enumerate(focus):
        vals = [data["arms"][arm]["results"][b][est]["fom_per_pair"] for b in BINS]
        errs = [data["arms"][arm]["results"][b][est]["fom_per_pair_err"] for b in BINS]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="s-", capsize=3, ms=6, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels(BINS)
    ax.set_ylabel("Effective shear information FoM / pair")
    ax.set_title("(b) Shear-information FoM per injected pair")

    # (c) PSF leakage alpha_psf
    ax = axes[1, 0]
    ax.axhspan(-0.01, 0.01, color="#dcfce7", alpha=0.4, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(focus):
        vals = [data["arms"][arm]["results"][b][est]["alpha_psf"] for b in BINS]
        errs = [data["arms"][arm]["results"][b][est]["alpha_psf_err"] for b in BINS]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="^-", capsize=3, ms=6, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels(BINS)
    ax.set_ylabel(r"Additive PSF leakage $\alpha_{\mathrm{PSF}}$")
    ax.set_title(r"(c) PSF ellipticity leakage $\alpha_{\mathrm{PSF}}$")

    # (d) Size-split Delta m_size
    ax = axes[1, 1]
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.4, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(focus):
        vals = [100.0 * data["arms"][arm]["results"][b][est]["delta_m_size"] for b in BINS]
        errs = [100.0 * data["arms"][arm]["results"][b][est]["delta_m_size_err"] for b in BINS]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="D-", capsize=3, ms=5.5, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels(BINS)
    ax.set_ylabel(r"Size-split $\Delta m_{\mathrm{size}}$ [%]")
    ax.set_title(r"(d) Size-split residual $\Delta m_{\mathrm{size}}$")

    fig.suptitle(
        "Tomographic S1–S4 Real-Sky Balrog Calibration (uberseg real UNIONS sky + static_res_rbf PSF, Euclid DR1)",
        fontsize=12.5, fontweight="bold",
    )
    out = FIG_DIR / "r1_w8_tomographic_s1_s4_calibration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_psf_comparison_real_sky(data: dict) -> None:
    psf_arms = [
        ("real_uberseg__exact_psf", "Exact PSF\n(oracle)"),
        ("real_uberseg__static_res_rbf", "static_res_rbf\n(production)"),
        ("real_uberseg__psfex_deg3", "psfex_deg3\n(comparison)"),
    ]
    focus = ("mcal_0.707", "mcal_0.4", "gs_0.4_smooth")
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), constrained_layout=True)
    x = np.arange(len(psf_arms))
    offsets = np.linspace(-0.18, 0.18, len(focus))

    # (a) m
    ax = axes[0]
    ax.axhspan(-0.5, 0.5, color="#bbf7d0", alpha=0.45, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(focus):
        vals = [100.0 * data["arms"][arm]["results"]["pooled"][est]["m"] for arm, _ in psf_arms]
        errs = [100.0 * data["arms"][arm]["results"]["pooled"][est]["m_err"] for arm, _ in psf_arms]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="o-", capsize=3, ms=6, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in psf_arms])
    ax.set_ylabel("Pooled multiplicative bias $m$ [%]")
    ax.set_title("(a) Pooled $m$ on uberseg real UNIONS sky")
    ax.legend(fontsize=8.8)

    # (b) alpha_psf
    ax = axes[1]
    ax.axhspan(-0.01, 0.01, color="#dcfce7", alpha=0.4, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(focus):
        vals = [data["arms"][arm]["results"]["pooled"][est]["alpha_psf"] for arm, _ in psf_arms]
        errs = [data["arms"][arm]["results"]["pooled"][est]["alpha_psf_err"] for arm, _ in psf_arms]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="^-", capsize=3, ms=6, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in psf_arms])
    ax.set_ylabel(r"Additive PSF leakage $\alpha_{\mathrm{PSF}}$")
    ax.set_title(r"(b) PSF leakage $\alpha_{\mathrm{PSF}}$ on real sky")

    # (c) Delta m_size
    ax = axes[2]
    ax.axhspan(-1.0, 1.0, color="#dcfce7", alpha=0.4, zorder=0)
    ax.axhline(0.0, color="0.25", lw=1.0, ls="--")
    for ei, est in enumerate(focus):
        vals = [100.0 * data["arms"][arm]["results"]["pooled"][est]["delta_m_size"] for arm, _ in psf_arms]
        errs = [100.0 * data["arms"][arm]["results"]["pooled"][est]["delta_m_size_err"] for arm, _ in psf_arms]
        ax.errorbar(x + offsets[ei], vals, yerr=errs, fmt="D-", capsize=3, ms=5.5, lw=1.5,
                    color=EST_COLORS[est], label=EST_LABELS[est])
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in psf_arms])
    ax.set_ylabel(r"Size-split $\Delta m_{\mathrm{size}}$ [%]")
    ax.set_title(r"(c) Size-split $\Delta m_{\mathrm{size}}$ on real sky")

    fig.suptitle(
        "PSF Interpolation Impact on Real UNIONS Balrog Sky (uberseg, 20 tiles, Euclid DR1 morphology)",
        fontsize=12.5, fontweight="bold",
    )
    out = FIG_DIR / "r1_w8_psf_model_comparison_real_sky.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(SUMMARY_JSON.read_text())
    plot_hero_m_and_fom(data)
    plot_tomographic_s1_s4(data)
    plot_psf_comparison_real_sky(data)


if __name__ == "__main__":
    main()
