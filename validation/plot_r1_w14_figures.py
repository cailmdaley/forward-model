#!/usr/bin/env python3
"""River 1 Wave 14: Generate 2 publication-grade figures summarizing:
  1. r1_w14_hybrid_psf_ladder_and_pareto.png
  2. r1_w14_observe_closure_and_real_megacam.png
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

LADDER_JSON = DATA_DIR / "r1_w14_psf_benchmark_ladder.json"
REAL_JSON = DATA_DIR / "r1_w14_real_megacam_scoring.json"
OBS_JSON = DATA_DIR / "r1_w14_observe_closure.json"

EST_ORDER = [
    "psfex_deg3",
    "static_res_deg1",
    "static_res_rbf_fp",
    "fp6_gp8",
    "static_res_gp8",
    "static_res_gp8_warm",
    "static_res_gp8_eb",
]
EST_LABELS = {
    "psfex_deg3": "PSFEx poly3",
    "static_res_deg1": "static_res_deg1",
    "static_res_rbf_fp": "static_res_rbf_fp",
    "fp6_gp8": "fp6 + gp8 (Cail)",
    "static_res_gp8": "static_res_gp8 (ours)",
    "static_res_gp8_warm": "static_res_gp8_warm (ours)",
    "static_res_gp8_eb": "static_res_gp8_eb (ours)",
}
EST_SHORT = {
    "psfex_deg3": "poly3",
    "static_res_deg1": "res_deg1",
    "static_res_rbf_fp": "res_rbf_fp",
    "fp6_gp8": "fp6_gp8",
    "static_res_gp8": "res_gp8",
    "static_res_gp8_warm": "res_gp8\n_warm",
    "static_res_gp8_eb": "res_gp8\n_eb",
}
EST_COLORS = {
    "psfex_deg3": "#d62728",
    "static_res_deg1": "#9467bd",
    "static_res_rbf_fp": "#17becf",
    "fp6_gp8": "#2ca02c",
    "static_res_gp8": "#1f77b4",
    "static_res_gp8_warm": "#003f88",
    "static_res_gp8_eb": "#ff7f0e",
}
EST_MARKERS = {
    "psfex_deg3": "s",
    "static_res_deg1": "D",
    "static_res_rbf_fp": "P",
    "fp6_gp8": "*",
    "static_res_gp8": "o",
    "static_res_gp8_warm": "v",
    "static_res_gp8_eb": "^",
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
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 11.0), dpi=220)

    levels = ladder["meta"]["levels"]
    n_keys = ladder["meta"]["n_keys"]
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

    # Panel A: 7-level ladder rms_e with CRN SE error bars
    ax = axes[0, 0]
    for est in EST_ORDER:
        y = [ladder["ladder"][lv]["estimators"][est]["rms_e"] for lv in levels]
        yerr = [ladder["ladder"][lv]["estimators"][est]["rms_e_se"] for lv in levels]
        ax.errorbar(
            x, y, yerr=yerr, marker=EST_MARKERS[est], color=EST_COLORS[est],
            label=EST_LABELS[est], lw=2.0, ms=6.5, capsize=3, alpha=0.92,
        )
    wiener_y = [ladder["ladder"][lv]["estimators"]["fp6_gp8"].get("wiener_rms_e", np.nan) for lv in levels]
    if any(np.isfinite(wiener_y)):
        ax.plot(x, wiener_y, "k--", lw=1.5, label="Wiener bound", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lvl_short)
    ax.set_ylabel(r"PSF Ellipticity Residual RMS  $\sigma(\delta e)$")
    ax.set_title(f"A. 7-Level `psf.benchmark` CRN Ladder ({n_keys} Seeds, Mean ± SE)")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=2)

    # Panel B: Paired CRN difference (estimator - fp6_gp8) on rms_e
    ax = axes[0, 1]
    compare_ests = ["static_res_deg1", "static_res_rbf_fp", "static_res_gp8", "static_res_gp8_warm", "static_res_gp8_eb"]
    offsets = np.linspace(-0.22, 0.22, len(compare_ests))
    for off, est in zip(offsets, compare_ests):
        y = [ladder["ladder"][lv]["paired_diff_vs_fp6_gp8"][est]["rms_e"]["mean"] * 1e3 for lv in levels]
        yerr = [ladder["ladder"][lv]["paired_diff_vs_fp6_gp8"][est]["rms_e"]["se"] * 1e3 for lv in levels]
        ax.errorbar(
            x + off, y, yerr=yerr, marker=EST_MARKERS[est], color=EST_COLORS[est],
            label=EST_LABELS[est], lw=1.6, ms=6.0, capsize=3, alpha=0.92,
        )
    ax.axhline(0.0, color="#2ca02c", ls="--", lw=1.6, label="fp6 + gp8 baseline (0)")
    ax.set_xticks(x)
    ax.set_xticklabels(lvl_short)
    ax.set_ylim(-1.3, 3.8)
    ax.set_ylabel(r"Paired $\Delta\sigma(\delta e) = \sigma_{\mathrm{est}} - \sigma_{\mathrm{fp6\_gp8}}$  [$\times 10^{-3}$]")
    ax.set_title("B. Paired CRN Difference vs `fp6_gp8` (Negative = Beats `fp6_gp8`)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, ncol=2)

    # Panel C: Real UNIONS MegaCam Accuracy vs Runtime Pareto Frontier
    ax = axes[1, 0]
    real_ests = ["static_res_deg1", "static_res_rbf_fp", "fp6_gp8", "static_res_gp8", "static_res_gp8_warm", "static_res_gp8_eb"]
    t_fp6 = real["estimators"]["fp6_gp8"]["runtime_s"]
    pareto_pts = []
    label_pos = {
        "static_res_deg1": (1.15, 0.01108, "left"),
        "static_res_rbf_fp": (1.10, 0.01053, "left"),
        "fp6_gp8": (125.0, 0.01032, "right"),
        "static_res_gp8_eb": (5.5, 0.01002, "right"),
        "static_res_gp8_warm": (22.0, 0.00953, "right"),
        "static_res_gp8": (90.0, 0.00992, "center"),
    }
    for est in real_ests:
        rec = real["estimators"][est]
        rt = rec["runtime_s"]
        re = rec["rms_e"]
        opt = rec["optics_rms_e"]
        sp = t_fp6 / max(rt, 1e-6)
        ms = 14 if est in ("fp6_gp8", "static_res_gp8_warm", "static_res_gp8_eb") else 10
        ax.scatter(
            rt, re, s=ms**2, marker=EST_MARKERS[est], color=EST_COLORS[est],
            edgecolors="black", linewidths=0.8, zorder=5, label=EST_LABELS[est],
        )
        tx, ty, ha = label_pos[est]
        tag = f"{est}\n({rt:.1f}s, {sp:.1f}×, opt={opt:.5f})"
        ax.annotate(
            tag, xy=(rt, re), xytext=(tx, ty),
            fontsize=8.0, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.8, alpha=0.75),
        )
        if est in ("static_res_rbf_fp", "static_res_gp8_eb", "static_res_gp8_warm"):
            pareto_pts.append((rt, re))
    pareto_pts.sort(key=lambda p: p[0])
    ax.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts], "k--", lw=1.4, alpha=0.65, label="Pareto frontier")
    ax.set_xscale("log")
    ax.set_xlim(0.4, 300.0)
    ax.set_ylim(0.00942, 0.01135)
    ax.set_xlabel("Wall-Clock Runtime across 40 MegaCam Exposures [s] (log scale)")
    ax.set_ylabel(r"Real UNIONS DR1-Clean Test Star $\sigma(\delta e)$")
    ax.set_title("C. Real MegaCam (5,012 DR1-Clean Stars): Accuracy vs Runtime Pareto")
    ax.grid(True, which="both", ls=":", alpha=0.45)

    # Panel D: Real UNIONS MegaCam Normalized Metrics Relative to fp6_gp8 = 1.0
    ax = axes[1, 1]
    bar_ests = ["static_res_rbf_fp", "fp6_gp8", "static_res_gp8", "static_res_gp8_warm", "static_res_gp8_eb"]
    metrics = [
        ("rms_e", r"$\sigma(\delta e)$"),
        ("rms_dT_over_T", r"$\sigma(\delta T/T)$"),
        ("rho1", r"$\rho_1\ (1'\text{--}10')$"),
        ("dxi_plus", r"$\Delta\xi_+\ (1'\text{--}10')$"),
    ]
    base = real["estimators"]["fp6_gp8"]
    base_vals = {
        "rms_e": base["rms_e"],
        "rms_dT_over_T": base["rms_dT_over_T"],
        "rho1": base["rho"]["rho1_mean_1_10"],
        "dxi_plus": base["delta_xi_plus_1_10_arcmin"],
    }
    mx = np.arange(len(metrics))
    w = 0.15
    for idx, est in enumerate(bar_ests):
        rec = real["estimators"][est]
        vals = [
            rec["rms_e"] / base_vals["rms_e"],
            rec["rms_dT_over_T"] / base_vals["rms_dT_over_T"],
            rec["rho"]["rho1_mean_1_10"] / base_vals["rho1"],
            rec["delta_xi_plus_1_10_arcmin"] / base_vals["dxi_plus"],
        ]
        bars = ax.bar(
            mx + (idx - 2) * w, vals, width=w * 0.92,
            color=EST_COLORS[est], label=EST_LABELS[est], edgecolor="black", linewidth=0.5, alpha=0.9,
        )
        if est == "static_res_gp8_warm":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{(v - 1.0)*100:+.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#003f88")
    ax.axhline(1.0, color="#2ca02c", ls="--", lw=1.5)
    ax.set_xticks(mx)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Ratio to `fp6_gp8` (< 1.0 = Beats `fp6_gp8`)")
    ax.set_ylim(0.0, 2.65)
    ax.set_title("D. Real MegaCam Metric Ratios vs `fp6_gp8` (All 3 Hybrids Beat `fp6_gp8`)")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, ncol=2)

    fig.suptitle(
        "River 1 Wave 14: Hybrid 9-Year MegaCam Static Template + Cail's `gp8` Atmospheric GP",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "r1_w14_hybrid_psf_ladder_and_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_figure2(obs: dict, real: dict) -> Path:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.8), dpi=220)

    ests = [e for e in EST_ORDER if e in obs["scenarios"]["benchmark_heldout"]]
    x = np.arange(len(ests))
    w = 0.36

    # Panel A: Multiplicative bias |Delta m| (%)
    ax = axes[0, 0]
    m_ho = [abs(obs["scenarios"]["benchmark_heldout"][e]["delta_m_pct"]) for e in ests]
    m_re = [abs(obs["scenarios"]["real_megacam_dr1_heldout"][e]["delta_m_pct"]) for e in ests]
    ax.bar(x - w / 2, m_ho, width=w, color="#1f77b4", edgecolor="black", lw=0.5, label="benchmark_heldout (5-exp coadd)")
    ax.bar(x + w / 2, m_re, width=w, color="#ff7f0e", edgecolor="black", lw=0.5, label="real_megacam_dr1_heldout (5-exp coadd)")
    ax.axhline(0.30, color="#d62728", ls="--", lw=1.8, label="UNIONS 0.30% budget")
    ax.set_xticks(x)
    ax.set_xticklabels([EST_SHORT[e] for e in ests])
    ax.set_ylabel(r"Multiplicative Shear Bias $|\Delta m|$ [%]")
    ax.set_title(r"A. `narcissus.observe` 5-Exposure Coadd $|\Delta m|$ vs 0.30% Budget")
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Additive bias |Delta c| & Spatial leakage RMS
    ax = axes[0, 1]
    c_ho = [obs["scenarios"]["benchmark_heldout"][e]["delta_c_norm"] for e in ests]
    c_re = [obs["scenarios"]["real_megacam_dr1_heldout"][e]["delta_c_norm"] for e in ests]
    s_re = [obs["scenarios"]["real_megacam_dr1_heldout"][e]["delta_c_spatial_rms"] for e in ests]
    ax.bar(x - w / 2, c_ho, width=w, color="#1f77b4", edgecolor="black", lw=0.5, label=r"Mean $|\Delta c|$ (`benchmark_heldout`)")
    ax.bar(x + w / 2, c_re, width=w, color="#2ca02c", edgecolor="black", lw=0.5, label=r"Mean $|\Delta c|$ (`real_megacam`)")
    ax.plot(x, s_re, "ko--", lw=1.5, ms=5.5, label=r"Spatial leakage RMS (`real_megacam`)")
    ax.axhline(3.0e-4, color="#d62728", ls="--", lw=1.8, label=r"UNIONS $3\times 10^{-4}$ budget")
    ax.set_xticks(x)
    ax.set_xticklabels([EST_SHORT[e] for e in ests])
    ax.set_ylabel(r"Additive Shear Bias $|\Delta c|$ & Spatial RMS")
    ax.set_title(r"B. `narcissus.observe` Additive Bias & Spatial Leakage RMS")
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: Two-point B-mode residual Delta xi_B
    ax = axes[1, 0]
    b_ho = [max(obs["scenarios"]["benchmark_heldout"][e]["two_point"]["resid_field_B_mapsq"], 1e-10) for e in ests]
    b_re = [max(obs["scenarios"]["real_megacam_dr1_heldout"][e]["two_point"]["resid_field_B_mapsq"], 1e-10) for e in ests]
    ax.bar(x - w / 2, b_ho, width=w, color="#1f77b4", edgecolor="black", lw=0.5, label="benchmark_heldout")
    ax.bar(x + w / 2, b_re, width=w, color="#9467bd", edgecolor="black", lw=0.5, label="real_megacam_dr1_heldout")
    ax.set_xticks(x)
    ax.set_xticklabels([EST_SHORT[e] for e in ests])
    ax.set_ylabel(r"Residual B-Mode Variance $\Delta\xi_B$ ($\langle M_\times^2\rangle$)")
    ax.set_title(r"C. `narcissus.observe` 2-Point Shear B-Mode Residual $\Delta\xi_B$")
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel D: Real MegaCam Static Optical Floor & CCD Edge Overshoot
    ax = axes[1, 1]
    real_ests = [e for e in ests if e != "psfex_deg3"]
    xr = np.arange(len(real_ests))
    opt_vals = [real["estimators"][e]["optics_rms_e"] * 1e3 for e in real_ests]
    edge_vals = [real["estimators"][e]["edge_to_interior_ratio"] for e in real_ests]
    bars = ax.bar(xr, opt_vals, width=0.45, color=[EST_COLORS[e] for e in real_ests], edgecolor="black", lw=0.6, alpha=0.88)
    for b, v in zip(bars, opt_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels([EST_SHORT[e] for e in real_ests])
    ax.set_ylabel(r"Residual Static Optical Floor $\sigma_{\mathrm{opt}}(\delta e)$ [$\times 10^{-3}$]")
    ax.set_ylim(0.0, 2.7)
    ax.set_title("D. Real MegaCam Static Optical Floor (Bars) & Edge/Interior Ratio (Line)")
    ax.grid(True, axis="y", ls=":", alpha=0.45)

    ax2 = ax.twinx()
    ax2.plot(xr, edge_vals, "ko-", lw=2.0, ms=6.5, label="Edge/Interior RMS ratio")
    ax2.axhline(1.0, color="gray", ls=":", lw=1.2)
    ax2.set_ylabel("CCD Edge / Interior Ellipticity RMS Ratio")
    ax2.set_ylim(0.95, 1.12)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.suptitle(
        "River 1 Wave 14: End-to-End `narcissus.observe` 5-Exposure Coadd Closure & MegaCam Optical Floor",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "r1_w14_observe_closure_and_real_megacam.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ladder = json.loads(LADDER_JSON.read_text())
    real = json.loads(REAL_JSON.read_text())
    obs = json.loads(OBS_JSON.read_text())
    f1 = plot_figure1(ladder, real)
    f2 = plot_figure2(obs, real)
    print(f"Wrote {f1}")
    print(f"Wrote {f2}")


if __name__ == "__main__":
    main()
