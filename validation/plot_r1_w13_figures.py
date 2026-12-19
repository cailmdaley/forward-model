#!/usr/bin/env python3
"""River 1 Wave 13: Generate 2 publication-grade figures summarizing:
  1. r1_w13_psf_benchmark_ladder_and_real_megacam.png
  2. r1_w13_observe_shear_selection_closure.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

LADDER_JSON = DATA_DIR / "r1_w13_psf_benchmark_ladder.json"
REAL_JSON = DATA_DIR / "r1_w13_real_megacam_scoring.json"
OBS_JSON = DATA_DIR / "r1_w13_observe_closure.json"

EST_ORDER = [
    "psfex_deg3",
    "psfex_deg2",
    "static_res_deg1",
    "static_res_rbf",
    "static_res_rbf_fp",
    "fp6_gp8",
]
EST_LABELS = {
    "psfex_deg3": "PSFEx poly3 (per-CCD)",
    "psfex_deg2": "PSFEx poly2 (per-CCD)",
    "static_res_deg1": "static_res_deg1 (ours)",
    "static_res_rbf": "static_res_rbf (ours)",
    "static_res_rbf_fp": "static_res_rbf_fp (cross-CCD)",
    "fp6_gp8": "fp6 + gp8 (Cail)",
}
EST_COLORS = {
    "psfex_deg3": "#d62728",
    "psfex_deg2": "#ff7f0e",
    "static_res_deg1": "#9467bd",
    "static_res_rbf": "#1f77b4",
    "static_res_rbf_fp": "#17becf",
    "fp6_gp8": "#2ca02c",
}
EST_MARKERS = {
    "psfex_deg3": "s",
    "psfex_deg2": "^",
    "static_res_deg1": "D",
    "static_res_rbf": "o",
    "static_res_rbf_fp": "P",
    "fp6_gp8": "*",
}


def plot_figure1(ladder: dict, real: dict) -> Path:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=220)

    levels = ladder["meta"]["levels"]
    lvl_short = [
        "1. Optics",
        "2. Atmo",
        "3. Jitter",
        "4. Chip\nEdges",
        "5. Drift",
        "6. Sparse\n+Bin",
        "7. Heldout\nPathol.",
    ]
    x = np.arange(len(levels))

    # Panel A: 7-level ladder rms_e + Wiener bound
    ax = axes[0, 0]
    for est in EST_ORDER:
        y = [ladder["ladder"][lv]["estimators"][est]["rms_e"] for lv in levels]
        yerr = [ladder["ladder"][lv]["estimators"][est]["rms_e_std"] for lv in levels]
        ax.errorbar(
            x, y, yerr=yerr, marker=EST_MARKERS[est], color=EST_COLORS[est],
            label=EST_LABELS[est], lw=2.0, ms=6.5, capsize=3, alpha=0.92,
        )
    wiener_y = [ladder["ladder"][lv]["estimators"]["fp6_gp8"]["wiener_rms_e"] for lv in levels]
    if any(np.isfinite(wiener_y)):
        ax.plot(x, wiener_y, "k--", lw=1.6, label="Theoretical Wiener bound", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lvl_short)
    ax.set_ylabel("PSF Ellipticity Residual RMS  $\\sigma(\\delta e)$")
    ax.set_title("A. 7-Level `psf.benchmark` Ladder: Ellipticity Residual RMS")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=2)

    # Panel B: Exposure-time scaling (20s-200s) on sparse_binaries + edge jump annotation
    ax = axes[0, 1]
    exptimes = ["20s", "60s", "200s"]
    ex_x = np.arange(len(exptimes))
    width = 0.13
    for i, est in enumerate(EST_ORDER):
        vals = [ladder["exptime_sweep"][et][est]["rms_e"] for et in exptimes]
        offset = (i - (len(EST_ORDER) - 1) / 2.0) * width
        ax.bar(ex_x + offset, vals, width=width * 0.92, color=EST_COLORS[est], label=EST_LABELS[est], alpha=0.9)
    ax.set_xticks(ex_x)
    ax.set_xticklabels(["20 s\n(fast atmo)", "60 s\n(medium)", "200 s\n(UNIONS r-band)"])
    ax.set_ylabel("Sparse-Field Ellipticity RMS  $\\sigma(\\delta e)$")
    ax.set_title("B. Exposure-Time Scaling (20s–200s) on `sparse_binaries`")
    ax.set_ylim(0, max(ladder["exptime_sweep"][et][e]["rms_e"] for et in exptimes for e in EST_ORDER) * 1.28)
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    # Inset text box with chip-edge jump RMS on level 6 (sparse_binaries)
    ej_lines = ["Chip-edge jump RMS (sparse_binaries):"]
    for est in ("psfex_deg3", "static_res_rbf", "static_res_rbf_fp", "fp6_gp8"):
        ej = ladder["ladder"]["sparse_binaries"]["estimators"][est]["edge_jump_rms_e"]
        ej_lines.append(f"  {est:17s}: {ej:.5f}")
    ax.text(
        0.98, 0.97, "\n".join(ej_lines), transform=ax.transAxes,
        ha="right", va="top", fontsize=8.0, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.92),
    )

    # Panel C: Held-out real UNIONS MegaCam DR1-clean stars (All vs Sparse CCDs)
    ax = axes[1, 0]
    rx = np.arange(len(EST_ORDER))
    w = 0.27
    all_e = [real["estimators"][e]["rms_e"] for e in EST_ORDER]
    sp_e = [real["estimators"][e]["rms_e_sparse_ccd"] for e in EST_ORDER]
    dt_e = [real["estimators"][e]["rms_dT_over_T"] for e in EST_ORDER]
    ax.bar(rx - w, all_e, width=w, color="#1f77b4", label="Real UNIONS All CCDs: $\\sigma(\\delta e)$")
    ax.bar(rx, sp_e, width=w, color="#d62728", alpha=0.85, label="Real UNIONS Sparse ($N_\\star\\leq 15$): $\\sigma(\\delta e)$")
    ax.bar(rx + w, dt_e, width=w, color="#2ca02c", alpha=0.85, label="Real UNIONS All CCDs: $\\sigma(\\delta T / T)$")
    for idx_e, (a_v, s_v) in enumerate(zip(all_e, sp_e)):
        ax.text(idx_e - w, a_v * 1.02, f"{a_v:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.text(idx_e, s_v * 1.02, f"{s_v:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90, color="#a00000")
    ax.set_xticks(rx)
    ax.set_xticklabels([e.replace("_", "\n") for e in EST_ORDER])
    ax.set_ylabel("Held-Out Real Star Residual RMS")
    n_te = real["meta"]["n_test_stars_dr1_clean"]
    n_ex = real["meta"]["n_eval_exposures"]
    ax.set_title(f"C. Real UNIONS MegaCam Held-Out Validation ({n_ex} exp, {n_te:,} DR1-clean stars)")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 35.0)
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: Synthetic Heldout vs Real MegaCam Ranking (Rowe delta_xi_+ 1'-10' & B-mode)
    ax = axes[1, 1]
    syn_dxi = [abs(ladder["ladder"]["heldout"]["estimators"][e]["delta_xi_plus_1_10_arcmin"]) for e in EST_ORDER]
    real_dxi = [abs(real["estimators"][e]["delta_xi_plus_1_10_arcmin"]) for e in EST_ORDER]
    syn_b = [abs(ladder["ladder"]["heldout"]["estimators"][e]["eb"]["shear_leak_B_mean"]) for e in EST_ORDER]
    w2 = 0.27
    ax.bar(rx - w2, syn_dxi, width=w2, color="#1f77b4", label="Synthetic `heldout` $|\\Delta\\xi_+|$ (1'–10')")
    ax.bar(rx, real_dxi, width=w2, color="#ff7f0e", label="Real MegaCam DR1 $|\\Delta\\xi_+|$ (1'–10')")
    ax.bar(rx + w2, syn_b, width=w2, color="#9467bd", label="Synthetic `heldout` Shear B-mode $|\\alpha^2 M_\\times^2|$")
    ax.set_yscale("log")
    ax.set_xticks(rx)
    ax.set_xticklabels([e.replace("_", "\n") for e in EST_ORDER])
    ax.set_ylabel("Cosmic-Shear 2-Point Residual Amplitude")
    ax.set_title("D. Synthetic `heldout` vs Real MegaCam Ranking ($\\Delta\\xi_+$ & B-Mode)")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "River 1 Wave 13: Static-Template-Residual MegaCam PSF vs Cail's `narcissus.images.psf.benchmark` (ac5e1db)",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = FIG_DIR / "r1_w13_psf_benchmark_ladder_and_real_megacam.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_figure2(obs: dict) -> Path:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=220)

    scenarios = ["benchmark_sparse_binaries", "benchmark_heldout", "real_megacam_dr1_heldout"]
    scen_labels = {
        "benchmark_sparse_binaries": "Benchmark: sparse_binaries",
        "benchmark_heldout": "Benchmark: heldout",
        "real_megacam_dr1_heldout": "Real MegaCam DR1 Held-Out",
    }
    scen_colors = {
        "benchmark_sparse_binaries": "#1f77b4",
        "benchmark_heldout": "#ff7f0e",
        "real_megacam_dr1_heldout": "#2ca02c",
    }
    x = np.arange(len(EST_ORDER))
    w = 0.25

    # Panel A: |Delta m| (%) vs UNIONS 0.30% budget
    ax = axes[0, 0]
    for i, sc in enumerate(scenarios):
        vals = [abs(obs["scenarios"][sc][e]["delta_m_pct"]) for e in EST_ORDER]
        ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=scen_colors[sc], label=scen_labels[sc], alpha=0.9)
    ax.axhline(0.30, color="#d62728", ls="--", lw=1.8, label="UNIONS $|\\Delta m|$ budget (0.30%)")
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("_", "\n") for e in EST_ORDER])
    ax.set_ylabel("$|\\Delta m|$  [%]")
    ax.set_title("A. Multiplicative Shear Closure ($R_{\\rm total}$ Shift) vs 0.30% Budget")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Additive shear bias |Delta c| (mean) and spatial RMS vs 3e-4 budget
    ax = axes[0, 1]
    for i, sc in enumerate(scenarios):
        vals = [obs["scenarios"][sc][e]["delta_c_norm"] for e in EST_ORDER]
        ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=scen_colors[sc], label=f"{scen_labels[sc]} $|\\Delta c|$", alpha=0.9)
    ax.axhline(3.0e-4, color="#d62728", ls="--", lw=1.8, label="UNIONS $|\\Delta c|$ budget ($3\\times 10^{-4}$)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("_", "\n") for e in EST_ORDER])
    ax.set_ylabel("Mean Additive Shear Bias  $|\\Delta c|$")
    ax.set_title("B. Mean Additive Shear Closure $|\\Delta c|$ vs $3\\times 10^{-4}$ Budget")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: Spatial additive RMS & Selection response shift Delta R_sel
    ax = axes[1, 0]
    for i, sc in enumerate(scenarios):
        vals = [obs["scenarios"][sc][e]["delta_c_spatial_rms"] for e in EST_ORDER]
        ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=scen_colors[sc], label=scen_labels[sc], alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("_", "\n") for e in EST_ORDER])
    ax.set_ylabel("Per-Galaxy PSF-Induced Shear RMS  $\\sigma(\\delta\\gamma)$")
    ax.set_title("C. Spatially Varying PSF-Residual Shear Leakage RMS")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: 2-Point Cosmic-Shear Closure (|Delta xi_+ / xi_+| and B-mode residual)
    ax = axes[1, 1]
    for i, sc in enumerate(scenarios):
        vals = [abs(obs["scenarios"][sc][e]["two_point"]["delta_xip_over_xip"]) * 100.0 for e in EST_ORDER]
        ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=scen_colors[sc], label=scen_labels[sc], alpha=0.9)
    ax.axhline(0.60, color="#d62728", ls="--", lw=1.6, label="$2\\times 0.30\\%$ ($\\Delta\\xi_+/\\xi_+ \\approx 2\\Delta m$)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([e.replace("_", "\n") for e in EST_ORDER])
    ax.set_ylabel("$|\\Delta\\xi_+ / \\xi_+|$  [%]  (1'–30')")
    ax.set_title("D. 2-Point Cosmic-Shear Closure $|\\Delta\\xi_+ / \\xi_+|$ (Paired-CRN Synthetic Sky)")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "River 1 Wave 13: End-to-End `narcissus.observe` (ac5e1db) Shear & Selection-Response Closure",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = FIG_DIR / "r1_w13_observe_shear_selection_closure.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    ladder = json.loads(LADDER_JSON.read_text())
    real = json.loads(REAL_JSON.read_text())
    obs = json.loads(OBS_JSON.read_text())

    p1 = plot_figure1(ladder, real)
    p2 = plot_figure2(obs)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
