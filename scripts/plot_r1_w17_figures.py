#!/usr/bin/env python3
"""River 1 Wave 17: Generate 2 publication-grade figures summarizing:
  1. r1_w17_calibrated_psf_ladder.png
     Recalibrated d9ad857 7-level UNIONS sky-floor benchmark: Hybrid static_res_gp8
     (uncalibrated & sky-floor nugget+clip calibrated) vs fp6_gp8 vs Tuned PSFEx.
  2. r1_w17_real_megacam_pareto_and_closure.png
     40-Exposure Real UNIONS Euclid-DR1-Clean Accuracy-vs-Runtime Pareto Frontier
     & End-to-End narcissus.observe 5-Exposure Coadd Closure.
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

LADDER_JSON = DATA_DIR / "r1_w17_psf_benchmark_ladder.json"
REAL_JSON = DATA_DIR / "r1_w17_real_megacam_scoring.json"
OBS_JSON = DATA_DIR / "r1_w17_observe_closure.json"

EST_LABELS = {
    "psfex_deg3": "PSFEx poly3 (raw)",
    "psfex_tuned": "PSFEx tuned (PR #14)",
    "static_res_deg1": "static_res_deg1",
    "static_res_rbf_fp": "static_res_rbf_fp",
    "fp6_gp8": "fp6 + gp8 (Cail)",
    "static_res_gp8": "static_res_gp8",
    "static_res_gp8_warm": "static_res_gp8_warm",
    "static_res_gp8_eb": "static_res_gp8_eb",
    "static_res_gp8_warm_cal": "static_res_gp8_warm_cal",
    "static_res_gp8_eb_cal": "static_res_gp8_eb_cal",
}
EST_SHORT = {
    "psfex_deg3": "poly3",
    "psfex_tuned": "psfex\ntuned",
    "static_res_deg1": "res_deg1",
    "static_res_rbf_fp": "res_rbf\n_fp",
    "fp6_gp8": "fp6_gp8",
    "static_res_gp8": "res_gp8",
    "static_res_gp8_warm": "gp8\nwarm",
    "static_res_gp8_eb": "gp8\neb",
    "static_res_gp8_warm_cal": "gp8\nwarm_cal",
    "static_res_gp8_eb_cal": "gp8\neb_cal",
}
EST_COLORS = {
    "psfex_deg3": "#d62728",
    "psfex_tuned": "#e377c2",
    "static_res_deg1": "#9467bd",
    "static_res_rbf_fp": "#17becf",
    "fp6_gp8": "#2ca02c",
    "static_res_gp8": "#1f77b4",
    "static_res_gp8_warm": "#003f88",
    "static_res_gp8_eb": "#ff7f0e",
    "static_res_gp8_warm_cal": "#001d4a",
    "static_res_gp8_eb_cal": "#d95f02",
}
EST_MARKERS = {
    "psfex_deg3": "s",
    "psfex_tuned": "X",
    "static_res_deg1": "D",
    "static_res_rbf_fp": "P",
    "fp6_gp8": "*",
    "static_res_gp8": "o",
    "static_res_gp8_warm": "v",
    "static_res_gp8_eb": "^",
    "static_res_gp8_warm_cal": "h",
    "static_res_gp8_eb_cal": "d",
}


def plot_figure1(ladder: dict) -> Path:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=220)

    levels = ladder["meta"]["levels"]
    n_keys = ladder["meta"]["n_keys"]
    lvl_short = [
        "1. Optics",
        "2. Atmo\n+Fresh",
        "3. Jitter",
        "4. Chip\nEdges",
        "5. Drift",
        "6. Sparse\n+Bin",
        "7. Heldout\nPathol.",
    ]
    x = np.arange(len(levels))

    # Panel A: 7-level recalibrated ladder rms_e
    ax = axes[0, 0]
    plot_ests = [
        "psfex_deg3",
        "psfex_tuned",
        "static_res_rbf_fp",
        "fp6_gp8",
        "static_res_gp8",
        "static_res_gp8_warm",
        "static_res_gp8_warm_cal",
        "static_res_gp8_eb_cal",
    ]
    for est in plot_ests:
        y = [ladder["ladder"][lv]["estimators"][est]["rms_e"] for lv in levels]
        yerr = [ladder["ladder"][lv]["estimators"][est]["rms_e_se"] for lv in levels]
        ls = "--" if est.endswith("_cal") else "-"
        ax.errorbar(
            x, y, yerr=yerr, marker=EST_MARKERS[est], color=EST_COLORS[est],
            label=EST_LABELS[est], lw=1.9, ls=ls, ms=6.0, capsize=2.8, alpha=0.92,
        )
    w1 = [ladder["ladder"][lv]["estimators"]["fp6_gp8"].get("wiener_rms_e", np.nan) for lv in levels]
    wp = [ladder["ladder"][lv]["estimators"]["fp6_gp8"].get("wiener_pooled_rms_e", np.nan) for lv in levels]
    if any(np.isfinite(w1)):
        ax.plot(x, w1, "k:", lw=1.6, label="Wiener 1-exp bound", alpha=0.85)
    if any(np.isfinite(wp)):
        ax.plot(x, wp, "k--", lw=1.4, label="Wiener pooled bound", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(lvl_short)
    ax.set_ylabel(r"PSF Ellipticity Residual RMS  $\sigma(\delta e)$")
    ax.set_title(f"A. Recalibrated d9ad857 7-Level Sky-Floor Ladder ({n_keys} Seeds, Mean ± SE)")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)

    # Panel B: Paired CRN difference vs fp6_gp8
    ax = axes[0, 1]
    cmp_fp6 = [
        "psfex_tuned",
        "static_res_gp8",
        "static_res_gp8_warm",
        "static_res_gp8_eb",
        "static_res_gp8_warm_cal",
        "static_res_gp8_eb_cal",
    ]
    offsets = np.linspace(-0.24, 0.24, len(cmp_fp6))
    for off, est in zip(offsets, cmp_fp6):
        y = [ladder["ladder"][lv]["paired_diff_vs_fp6_gp8"][est]["rms_e"]["mean"] * 1e3 for lv in levels]
        yerr = [ladder["ladder"][lv]["paired_diff_vs_fp6_gp8"][est]["rms_e"]["se"] * 1e3 for lv in levels]
        ax.errorbar(
            x + off, y, yerr=yerr, marker=EST_MARKERS[est], color=EST_COLORS[est],
            label=EST_LABELS[est], lw=1.5, ms=5.5, capsize=2.5, alpha=0.92,
        )
    ax.axhline(0.0, color="#2ca02c", ls="--", lw=1.6, label="fp6_gp8 baseline (0)")
    ax.set_xticks(x)
    ax.set_xticklabels(lvl_short)
    ax.set_ylabel(r"Paired $\Delta\sigma(\delta e) = \sigma_{\mathrm{est}} - \sigma_{\mathrm{fp6\_gp8}}$  [$\times 10^{-3}$]")
    ax.set_title("B. Paired CRN Difference vs `fp6_gp8` (Negative = Beats `fp6_gp8`)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)

    # Panel C: Paired CRN difference vs psfex_tuned (PR #14)
    ax = axes[1, 0]
    cmp_tuned = [
        "fp6_gp8",
        "static_res_gp8",
        "static_res_gp8_warm",
        "static_res_gp8_warm_cal",
        "static_res_gp8_eb_cal",
    ]
    offsets_t = np.linspace(-0.22, 0.22, len(cmp_tuned))
    for off, est in zip(offsets_t, cmp_tuned):
        y = [ladder["ladder"][lv]["paired_diff_vs_psfex_tuned"][est]["rms_e"]["mean"] * 1e3 for lv in levels]
        yerr = [ladder["ladder"][lv]["paired_diff_vs_psfex_tuned"][est]["rms_e"]["se"] * 1e3 for lv in levels]
        ax.errorbar(
            x + off, y, yerr=yerr, marker=EST_MARKERS[est], color=EST_COLORS[est],
            label=EST_LABELS[est], lw=1.6, ms=5.8, capsize=2.5, alpha=0.92,
        )
    ax.axhline(0.0, color="#e377c2", ls="--", lw=1.6, label="psfex_tuned baseline (0)")
    ax.set_xticks(x)
    ax.set_xticklabels(lvl_short)
    ax.set_ylabel(r"Paired $\Delta\sigma(\delta e) = \sigma_{\mathrm{est}} - \sigma_{\mathrm{psfex\_tuned}}$  [$\times 10^{-3}$]")
    ax.set_title("C. Paired CRN Difference vs PR #14 `psfex_tuned` (Negative = Beats `psfex_tuned`)")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

    # Panel D: Sky-floor nugget + 3.5-sigma clipping calibration gain on noisy/binary levels
    ax = axes[1, 1]
    focus_lvls = ["drift", "sparse_binaries", "heldout"]
    focus_labels = ["5. Drift", "6. Sparse+Bin", "7. Heldout"]
    xf = np.arange(len(focus_lvls))
    w = 0.16
    cal_ests = [
        "psfex_tuned",
        "fp6_gp8",
        "static_res_gp8_warm",
        "static_res_gp8_warm_cal",
        "static_res_gp8_eb",
        "static_res_gp8_eb_cal",
    ]
    for idx, est in enumerate(cal_ests):
        vals = [ladder["ladder"][lv]["estimators"][est]["rms_e"] * 1e3 for lv in focus_lvls]
        errs = [ladder["ladder"][lv]["estimators"][est]["rms_e_se"] * 1e3 for lv in focus_lvls]
        bars = ax.bar(
            xf + (idx - 2.5) * w, vals, yerr=errs, width=w * 0.92,
            color=EST_COLORS[est], label=EST_LABELS[est], edgecolor="black", lw=0.5, capsize=2.5, alpha=0.9,
        )
        if est in ("static_res_gp8_warm_cal", "static_res_gp8_eb_cal"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(xf)
    ax.set_xticklabels(focus_labels)
    ax.set_ylim(0.0, 4.35)
    ax.set_ylabel(r"PSF Ellipticity Residual RMS  $\sigma(\delta e)$  [$\times 10^{-3}$]")
    ax.set_title("D. Sparse/Binary & Heldout Stress Test: Sky-Floor Nugget + 3.5σ Clipping")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)

    fig.suptitle(
        "River 1 Wave 17: Hybrid `static_res_gp8` vs Cail's PR #14 Sky-Floor Benchmark & Tuned PSFEx (`d9ad857`)",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "r1_w17_calibrated_psf_ladder.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_figure2(obs: dict, real: dict) -> Path:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=220)

    # Panel A: Real UNIONS MegaCam (40 exp, 5,012 Euclid DR1 stars) Accuracy vs Runtime Pareto
    ax = axes[0, 0]
    real_ests = [
        "psfex_tuned",
        "static_res_deg1",
        "static_res_rbf_fp",
        "fp6_gp8",
        "static_res_gp8",
        "static_res_gp8_warm",
        "static_res_gp8_eb",
        "static_res_gp8_warm_cal",
        "static_res_gp8_eb_cal",
    ]
    t_fp6 = real["estimators"]["fp6_gp8"]["runtime_s"]
    label_offsets = {
        "psfex_tuned": (1.6, 0.01092, "left"),
        "static_res_deg1": (1.5, 0.01112, "left"),
        "static_res_rbf_fp": (1.4, 0.01048, "left"),
        "fp6_gp8": (120.0, 0.01030, "right"),
        "static_res_gp8": (95.0, 0.00995, "center"),
        "static_res_gp8_warm": (26.0, 0.00997, "center"),
        "static_res_gp8_warm_cal": (42.0, 0.00953, "left"),
        "static_res_gp8_eb": (5.2, 0.00998, "right"),
        "static_res_gp8_eb_cal": (5.4, 0.00954, "right"),
    }
    pareto_pts = []
    for est in real_ests:
        rec = real["estimators"][est]
        rt = rec["runtime_s"]
        re = rec["rms_e"]
        opt = rec["optics_rms_e"]
        sp = t_fp6 / max(rt, 1e-6)
        ms = 13.5 if est in ("psfex_tuned", "fp6_gp8", "static_res_gp8_warm_cal", "static_res_gp8_eb_cal") else 9.5
        ax.scatter(
            rt, re, s=ms**2, marker=EST_MARKERS[est], color=EST_COLORS[est],
            edgecolors="black", linewidths=0.8, zorder=5, label=EST_LABELS[est],
        )
        tx, ty, ha = label_offsets[est]
        tag = f"{est}\n({rt:.1f}s, {sp:.1f}×, opt={opt:.5f})"
        ax.annotate(
            tag, xy=(rt, re), xytext=(tx, ty),
            fontsize=7.3, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.75, alpha=0.75),
        )
        if est in ("static_res_rbf_fp", "static_res_gp8_eb_cal", "static_res_gp8_warm"):
            pareto_pts.append((rt, re))
    pareto_pts.sort(key=lambda p: p[0])
    ax.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts], "k--", lw=1.4, alpha=0.7, label="Pareto frontier")
    ax.set_xscale("log")
    ax.set_xlim(0.45, 320.0)
    ax.set_ylim(0.00942, 0.01128)
    ax.set_xlabel("Wall-Clock Runtime across 40 MegaCam Exposures [s] (log scale)")
    ax.set_ylabel(r"Real UNIONS DR1-Clean Test Star $\sigma(\delta e)$")
    ax.set_title("A. Real MegaCam (5,012 Euclid DR1 Stars): Accuracy vs Runtime Pareto")
    ax.grid(True, which="both", ls=":", alpha=0.45)

    # Panel B: Real MegaCam Metric Ratios vs psfex_tuned = 1.0
    ax = axes[0, 1]
    bar_ests = ["psfex_tuned", "static_res_rbf_fp", "fp6_gp8", "static_res_gp8_warm_cal", "static_res_gp8_eb_cal"]
    metrics = [
        ("rms_e", r"$\sigma(\delta e)$"),
        ("rms_dT_over_T", r"$\sigma(\delta T/T)$"),
        ("rho1", r"$\rho_1\ (1'\text{--}10')$"),
        ("dxi_plus", r"$\Delta\xi_+\ (1'\text{--}10')$"),
        ("edge_int", "edge/int"),
    ]
    base = real["estimators"]["psfex_tuned"]
    base_vals = {
        "rms_e": base["rms_e"],
        "rms_dT_over_T": base["rms_dT_over_T"],
        "rho1": base["rho"]["rho1_mean_1_10"],
        "dxi_plus": base["delta_xi_plus_1_10_arcmin"],
        "edge_int": base["edge_to_interior_ratio"],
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
            rec["edge_to_interior_ratio"] / base_vals["edge_int"],
        ]
        bars = ax.bar(
            mx + (idx - 2) * w, vals, width=w * 0.92,
            color=EST_COLORS[est], label=EST_LABELS[est], edgecolor="black", lw=0.5, alpha=0.9,
        )
        if est == "static_res_gp8_eb_cal":
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.025, f"{(v - 1.0)*100:+.1f}%",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#d95f02",
                )
    ax.axhline(1.0, color="#e377c2", ls="--", lw=1.5)
    ax.set_xticks(mx)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Ratio to PR #14 `psfex_tuned` (< 1.0 = Beats `psfex_tuned`)")
    ax.set_ylim(0.0, 1.85)
    ax.set_title("B. Real MegaCam Metric Ratios vs PR #14 `psfex_tuned`")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=2)

    # Panel C: End-to-end narcissus.observe 5-exp coadd |Delta c| & spatial leakage RMS
    ax = axes[1, 0]
    obs_ests = [
        "psfex_tuned",
        "static_res_rbf_fp",
        "fp6_gp8",
        "static_res_gp8_warm",
        "static_res_gp8_eb",
        "static_res_gp8_warm_cal",
        "static_res_gp8_eb_cal",
    ]
    xo = np.arange(len(obs_ests))
    wb = 0.34
    c_ho = [obs["scenarios"]["benchmark_heldout"][e]["delta_c_norm"] for e in obs_ests]
    c_re = [obs["scenarios"]["real_megacam_dr1_heldout"][e]["delta_c_norm"] for e in obs_ests]
    s_re = [obs["scenarios"]["real_megacam_dr1_heldout"][e]["delta_c_spatial_rms"] for e in obs_ests]
    ax.bar(xo - wb / 2, c_ho, width=wb, color="#1f77b4", edgecolor="black", lw=0.5, label=r"Mean $|\Delta c|$ (`d9ad857` heldout)")
    ax.bar(xo + wb / 2, c_re, width=wb, color="#2ca02c", edgecolor="black", lw=0.5, label=r"Mean $|\Delta c|$ (`real_megacam`)")
    ax.plot(xo, s_re, "ko--", lw=1.6, ms=5.5, label=r"Spatial leakage RMS (`real_megacam`)")
    ax.axhline(3.0e-4, color="#d62728", ls="--", lw=1.8, label=r"UNIONS $3\times 10^{-4}$ budget")
    ax.set_xticks(xo)
    ax.set_xticklabels([EST_SHORT[e] for e in obs_ests])
    ax.set_ylabel(r"Additive Shear Bias $|\Delta c|$ & Spatial RMS")
    ax.set_title("C. `narcissus.observe` 5-Exp Coadd Additive Bias & Spatial Leakage")
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: End-to-end narcissus.observe 2-point B-mode residual Delta xi_B & |Delta xi_+/xi_+|
    ax = axes[1, 1]
    b_ho = [max(obs["scenarios"]["benchmark_heldout"][e]["two_point"]["resid_field_B_mapsq"], 1e-10) for e in obs_ests]
    b_re = [max(obs["scenarios"]["real_megacam_dr1_heldout"][e]["two_point"]["resid_field_B_mapsq"], 1e-10) for e in obs_ests]
    ax.bar(xo - wb / 2, b_ho, width=wb, color="#1f77b4", edgecolor="black", lw=0.5, label=r"$\Delta\xi_B$ (`d9ad857` heldout)")
    ax.bar(xo + wb / 2, b_re, width=wb, color="#9467bd", edgecolor="black", lw=0.5, label=r"$\Delta\xi_B$ (`real_megacam`)")
    ax.set_xticks(xo)
    ax.set_xticklabels([EST_SHORT[e] for e in obs_ests])
    ax.set_ylabel(r"Residual B-Mode Variance $\Delta\xi_B$ ($\langle M_\times^2\rangle$)")
    ax.set_title(r"D. `narcissus.observe` 5-Exp Coadd 2-Point Shear B-Mode Residual $\Delta\xi_B$")
    ax.set_yscale("log")
    ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "River 1 Wave 17: Real UNIONS MegaCam Pareto Frontier (5,012 DR1 Stars) & 5-Exposure Coadd Closure",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "r1_w17_real_megacam_pareto_and_closure.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    ladder = json.loads(LADDER_JSON.read_text())
    real = json.loads(REAL_JSON.read_text())
    obs = json.loads(OBS_JSON.read_text())
    f1 = plot_figure1(ladder)
    f2 = plot_figure2(obs, real)
    print(f"Wrote {f1}")
    print(f"Wrote {f2}")


if __name__ == "__main__":
    main()
