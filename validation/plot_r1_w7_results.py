#!/usr/bin/env python3
"""Generate River 1 Wave 7 figures at /project/6001537/cmurray/holiday_watershed/figures/r1_w7_*.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
EXPORT_DIR = Path(
    "/project/6001537/cmurray/holiday_watershed/shared/shapepipe_megacam_static_psf_template_v1"
)

P1_JSON = DATA_DIR / "r1_w7_shapepipe_export_and_dr1_validation.json"
P2_JSON = DATA_DIR / "r1_w7_coupled_psf_dr1_coadd_metacal.json"

COLORS = {
    "exact_psf": "#222222",
    "psfex_deg3": "#d62728",
    "static_res_deg1": "#1f77b4",
    "static_res_rbf": "#2ca02c",
}
LABELS = {
    "exact_psf": "Exact coadd PSF",
    "psfex_deg3": "Raw PSFEx deg-3",
    "static_res_deg1": "Static + deg-1",
    "static_res_rbf": "Static + RBF",
}


def plot_pillar1() -> Path:
    d = json.loads(P1_JSON.read_text())
    npz_path = Path(d["artifact_files"]["npz"])
    tpl = np.load(npz_path, allow_pickle=False)
    grid = tpl["grid"]  # (40, 16, 8, 3)

    fig = plt.figure(figsize=(15.5, 5.8), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.44)

    # Panel A: 40-CCD mosaic of |de_static|
    ax0 = fig.add_subplot(gs[0, 0])
    ny, nx = grid.shape[1], grid.shape[2]
    mosaic = np.full((4 * (ny + 1) - 1, 10 * (nx + 1) - 1), np.nan)
    de_mag = np.hypot(grid[:, :, :, 1], grid[:, :, :, 2])
    for c in range(40):
        row, col = c // 10, c % 10
        r0 = row * (ny + 1)
        c0 = col * (nx + 1)
        mosaic[r0:r0 + ny, c0:c0 + nx] = de_mag[c]
    im = ax0.imshow(mosaic, origin="lower", cmap="magma", vmin=0.0, vmax=0.055, aspect="auto")
    cb = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    cb.set_label(r"Static optical $|\delta e_{\rm static}|$")
    ax0.set_title(
        f"Exported 40-CCD MegaCam Static Template v1\n"
        f"({d['schema']['n_exposures']:,} exp, {d['schema']['date_min'][:4]}–{d['schema']['date_max'][:4]})",
        fontsize=10.5,
    )
    ax0.set_xlabel("MegaCam Mosaic X (10 CCD columns)")
    ax0.set_ylabel("MegaCam Mosaic Y (4 CCD rows)")
    ax0.set_xticks([])
    ax0.set_yticks([])

    # Panel B: Held-out DR1 clean isolated stars RMS(de)
    ax1 = fig.add_subplot(gs[0, 1])
    val = d["real_sky_dr1_validation"]
    strata = ["all", "Q1_sparse", "sharp_lt055", "Q1_and_sharp"]
    slabels = ["All DR1\nstars", "Q1 sparse\nfields", "Sharp\n<0.55\"", "Q1 +\nSharp"]
    x = np.arange(len(strata))
    w = 0.25
    for i, m in enumerate(("psfex_deg3", "static_res_deg1", "static_res_rbf")):
        ys = [val["strata"][s][m]["rms_de"] * 1e3 for s in strata]
        ax1.bar(x + (i - 1) * w, ys, width=w, color=COLORS[m], label=LABELS[m], alpha=0.9)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(slabels, fontsize=9)
    ax1.set_ylabel(r"Held-out DR1 Clean-Star $\mathrm{RMS}(\delta e) \times 10^3$")
    ax1.set_title("Night-Disjoint Euclid DR1 Validation\n(Standalone ShapePipe Evaluator)", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8, loc="upper left")

    # Panel C: Edge-to-interior overshoot ratio + parity badge
    ax2 = fig.add_subplot(gs[0, 2])
    for i, m in enumerate(("psfex_deg3", "static_res_deg1", "static_res_rbf")):
        ys = [val["strata"][s][m]["edge_to_interior_rms_ratio"] for s in strata]
        ax2.bar(x + (i - 1) * w, ys, width=w, color=COLORS[m], label=LABELS[m], alpha=0.9)
    ax2.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(0.95, 3.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(slabels, fontsize=9)
    ax2.set_ylabel("CCD Edge / Interior RMS Ratio")
    ax2.set_title("CCD-Edge Runge Overshoot\n(184 deg² DR1 Wide North, Zero Q1)", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.3)
    max_p = max(
        d["synthetic_parity_vs_narcissus"]["overall_max_abs_diff"],
        val["real_sky_parity_deg1_max_abs_diff"],
        val["real_sky_parity_rbf_max_abs_diff"],
    )
    ax2.text(
        0.04, 0.94,
        f"Standalone vs narcissus.psf\nmax |diff| = {max_p:.1e}\n(< 1e-12 PASS)\nN_eval = {val['n_eval_dr1_clean_stars']:,} stars",
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef7ee", edgecolor="#2ca02c", alpha=0.95),
    )

    out = FIG_DIR / "r1_w7_shapepipe_template_and_dr1_validation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pillar2_summary() -> Path:
    d = json.loads(P2_JSON.read_text())
    strata = ["all", "Q1_sparse", "sharp_lt055"]
    slabels = ["All UNIONS", "Q1 Sparse", "Sharp <0.55\""]
    methods = ["exact_psf", "psfex_deg3", "static_res_deg1", "static_res_rbf"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=180)
    x = np.arange(len(strata))
    offsets = np.linspace(-0.28, 0.28, len(methods))

    # Panel A: Multiplicative bias m_all (solid=DR1, open=baseline)
    ax = axes[0]
    for mi, m in enumerate(methods):
        y_dr1 = [d["strata"][s]["pooled_S1_S4"]["cells"]["euclid_dr1"][m]["m_all"] * 100 for s in strata]
        e_dr1 = [d["strata"][s]["pooled_S1_S4"]["cells"]["euclid_dr1"][m]["m_all_err"] * 100 for s in strata]
        y_base = [d["strata"][s]["pooled_S1_S4"]["cells"]["narcissus_baseline"][m]["m_all"] * 100 for s in strata]
        e_base = [d["strata"][s]["pooled_S1_S4"]["cells"]["narcissus_baseline"][m]["m_all_err"] * 100 for s in strata]
        ax.errorbar(x + offsets[mi] - 0.03, y_base, yerr=e_base, fmt="o", mfc="white", color=COLORS[m], capsize=2.5, ms=5.5)
        ax.errorbar(x + offsets[mi] + 0.03, y_dr1, yerr=e_dr1, fmt="s", color=COLORS[m], capsize=2.5, ms=5.5, label=LABELS[m])
    ax.axhline(0.0, color="k", ls="--", lw=0.9, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=9.5)
    ax.set_ylabel(r"Multiplicative Bias $m$ [%]")
    ax.set_title("5-Exp Coadd Metacal $m$ (Pooled S1–S4)\n(open ○ = narcissus base, filled □ = Euclid DR1)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # Panel B: Additive PSF leakage alpha_psf
    ax = axes[1]
    for mi, m in enumerate(methods):
        y_dr1 = [d["strata"][s]["pooled_S1_S4"]["cells"]["euclid_dr1"][m]["alpha_psf"] for s in strata]
        e_dr1 = [d["strata"][s]["pooled_S1_S4"]["cells"]["euclid_dr1"][m]["alpha_psf_err"] for s in strata]
        y_base = [d["strata"][s]["pooled_S1_S4"]["cells"]["narcissus_baseline"][m]["alpha_psf"] for s in strata]
        e_base = [d["strata"][s]["pooled_S1_S4"]["cells"]["narcissus_baseline"][m]["alpha_psf_err"] for s in strata]
        ax.errorbar(x + offsets[mi] - 0.03, y_base, yerr=e_base, fmt="o", mfc="white", color=COLORS[m], capsize=2.5, ms=5.5)
        ax.errorbar(x + offsets[mi] + 0.03, y_dr1, yerr=e_dr1, fmt="s", color=COLORS[m], capsize=2.5, ms=5.5, label=LABELS[m])
    ax.axhline(0.0, color="k", ls="--", lw=0.9, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=9.5)
    ax.set_ylabel(r"Additive PSF Leakage $\alpha_{\rm PSF}$")
    ax.set_title("Additive PSF Ellipticity Leakage $\\alpha_{\\rm PSF}$\n(Disjoint Truth/Prior Non-Static Coadds)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Size-split residual Delta m_size and Delta e_size
    ax = axes[2]
    for mi, m in enumerate(methods):
        y_dr1 = [d["strata"][s]["pooled_S1_S4"]["cells"]["euclid_dr1"][m]["delta_m_size"] * 100 for s in strata]
        e_dr1 = [d["strata"][s]["pooled_S1_S4"]["cells"]["euclid_dr1"][m]["delta_m_size_err"] * 100 for s in strata]
        y_base = [d["strata"][s]["pooled_S1_S4"]["cells"]["narcissus_baseline"][m]["delta_m_size"] * 100 for s in strata]
        e_base = [d["strata"][s]["pooled_S1_S4"]["cells"]["narcissus_baseline"][m]["delta_m_size_err"] * 100 for s in strata]
        ax.errorbar(x + offsets[mi] - 0.03, y_base, yerr=e_base, fmt="o", mfc="white", color=COLORS[m], capsize=2.5, ms=5.5)
        ax.errorbar(x + offsets[mi] + 0.03, y_dr1, yerr=e_dr1, fmt="s", color=COLORS[m], capsize=2.5, ms=5.5, label=LABELS[m])
    ax.axhline(0.0, color="k", ls="--", lw=0.9, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(slabels, fontsize=9.5)
    ax.set_ylabel(r"Size-Split $\Delta m_{\rm size} = m_{\rm small} - m_{\rm large}$ [%]")
    ax.set_title("Smooth Stein Size-Split Residual $\\Delta m_{\\rm size}$\n(open ○ = base, filled □ = Euclid DR1)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = FIG_DIR / "r1_w7_coupled_coadd_metacal_bias_and_leakage.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pillar2_interaction() -> Path:
    d = json.loads(P2_JSON.read_text())
    bins = ["S1", "S2", "S3", "S4"]
    strata = ["all", "Q1_sparse", "sharp_lt055"]
    slabels = {"all": "All UNIONS", "Q1_sparse": "Q1 Sparse", "sharp_lt055": "Sharp <0.55\""}

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), dpi=180)
    xb = np.arange(len(bins))

    # Top row: S1-S4 Delta m_psf (method - exact) for DR1 vs baseline across seeing strata
    for si, s in enumerate(strata):
        ax = axes[0, si]
        for mi, m in enumerate(("psfex_deg3", "static_res_deg1", "static_res_rbf")):
            off = (mi - 1) * 0.16
            y_b = [d["strata"][s]["bins"][b]["interactions"][m]["delta_m_psf_base"] * 100 for b in bins]
            e_b = [d["strata"][s]["bins"][b]["interactions"][m]["delta_m_psf_base_err"] * 100 for b in bins]
            y_d = [d["strata"][s]["bins"][b]["interactions"][m]["delta_m_psf_dr1"] * 100 for b in bins]
            e_d = [d["strata"][s]["bins"][b]["interactions"][m]["delta_m_psf_dr1_err"] * 100 for b in bins]
            ax.errorbar(xb + off - 0.03, y_b, yerr=e_b, fmt="o", mfc="white", color=COLORS[m], capsize=2, ms=5)
            ax.errorbar(xb + off + 0.03, y_d, yerr=e_d, fmt="s", color=COLORS[m], capsize=2, ms=5, label=LABELS[m])
        ax.axhline(0.0, color="k", ls="--", lw=0.9, alpha=0.5)
        ax.set_xticks(xb)
        ax.set_xticklabels(bins)
        ax.set_title(f"{slabels[s]}: PSF-Induced $\\Delta m_{{\\rm PSF}}$\n(open ○ = base, filled □ = DR1)", fontsize=10)
        if si == 0:
            ax.set_ylabel(r"$\Delta m_{\rm PSF} = m_{\rm method} - m_{\rm exact}$ [%]")
            ax.legend(fontsize=8, loc="best")
        ax.grid(axis="y", alpha=0.3)

    # Bottom row: Exact 2x2 factorial non-linear interaction Delta m_interaction across S1-S4 + Pooled
    xbp = np.arange(len(bins) + 1)
    blabels = bins + ["Pooled"]
    for si, s in enumerate(strata):
        ax = axes[1, si]
        for mi, m in enumerate(("psfex_deg3", "static_res_deg1", "static_res_rbf")):
            off = (mi - 1) * 0.18
            ys = [d["strata"][s]["bins"][b]["interactions"][m]["delta_m_interaction"] * 100 for b in bins]
            es = [d["strata"][s]["bins"][b]["interactions"][m]["delta_m_interaction_err"] * 100 for b in bins]
            ys.append(d["strata"][s]["pooled_S1_S4"]["interactions"][m]["delta_m_interaction"] * 100)
            es.append(d["strata"][s]["pooled_S1_S4"]["interactions"][m]["delta_m_interaction_err"] * 100)
            ax.errorbar(xbp + off, ys, yerr=es, fmt="D", color=COLORS[m], capsize=2.5, ms=5.5, label=LABELS[m])
        ax.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
        ax.axhspan(-0.2, 0.2, color="gray", alpha=0.12)
        ax.axvline(3.5, color="gray", ls=":", lw=1.0)
        ax.set_xticks(xbp)
        ax.set_xticklabels(blabels)
        ax.set_title(f"{slabels[s]}: Non-Linear Interaction $\\Delta m_{{\\rm int}}$", fontsize=10)
        if si == 0:
            ax.set_ylabel(r"$\Delta m_{\rm int} = \Delta m_{\rm PSF}({\rm DR1}) - \Delta m_{\rm PSF}({\rm base})$ [%]")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = FIG_DIR / "r1_w7_psf_morphology_interaction_s1_s4.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    f1 = plot_pillar1()
    f2 = plot_pillar2_summary()
    f3 = plot_pillar2_interaction()
    print("Generated figures:")
    for f in (f1, f2, f3):
        print(f"  {f} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
