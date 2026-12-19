#!/usr/bin/env python3
"""Curiosity Delta Burst 23 (Stage 3): Translate Empirical Euclid DR1 VIS x DESI DR1
Red-vs-Blue Satellite IA Measurements into `narcissus.fields.alignments` /
`narcissus.galaxies.halo_alignments` Priors, Forecast Mock UNIONS `Delta S_8 / sigma`
Impact, Export Strict-JSON Summary, and Render 2 Publication-Grade Figures.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.measure.satellite_ia import (  # noqa: E402
    forecast_unions_satellite_ia_shift,
    translate_to_narcissus_halo_ia,
)

STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst23_stage2_ia_forensics.json")
OUT_SUMMARY = Path("/project/6001537/cmurray/holiday_watershed/data/delta_burst23_dr1_desi_satellite_ia_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "delta_burst23_fig1_dr1_desi_satellite_ia.png"
FIG2_PATH = FIG_DIR / "delta_burst23_fig2_narcissus_prior_and_unions_impact.png"

COL_RED = "#B2182B"
COL_BLUE = "#2166AC"
COL_GRAY = "#525252"
COL_DARK = "#16202E"
COL_GREEN = "#1B7837"
COL_ORANGE = "#D95F02"


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def _arr(vals):
    return np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)


def make_fig1(s2: dict) -> None:
    prof = s2["profiles"]
    meta = s2["metadata"]
    lens = s2["lensing_sign_calibration"]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11.5,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 1.0,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # --- Panel A: Red vs Blue <gamma_+(r_p)> + velocity-offset null ---
    ax = axes[0]
    rp = _arr(prof["red_sersic"]["rp_mid"])
    ax.axvspan(0.05, 1.0, color="#F4EFEA", alpha=0.75, zorder=0, label="1-halo regime ($r_p < 1\\,h^{-1}\\mathrm{Mpc}$)")
    ax.axvline(1.0, color="#8C7B70", ls="--", lw=1.0, zorder=1)
    ax.axhline(0.0, color="k", lw=0.9, ls="-", alpha=0.6, zorder=1)

    # Slight horizontal offsets for visual clarity
    ax.errorbar(
        rp * 0.94, _arr(prof["red_sersic"]["gamma_t"]), yerr=_arr(prof["red_sersic"]["err_t"]),
        fmt="o-", color=COL_RED, lw=1.8, ms=5.5, capsize=3, zorder=5,
        label=f"Red satellites (Sersic VIS, 1h: {prof['red_sersic']['fit_1h_0p05_1']['mean']:+.4f}±{prof['red_sersic']['fit_1h_0p05_1']['err']:.4f}, {prof['red_sersic']['fit_1h_0p05_1']['snr']:+.1f}σ)",
    )
    ax.errorbar(
        rp * 1.06, _arr(prof["blue_sersic"]["gamma_t"]), yerr=_arr(prof["blue_sersic"]["err_t"]),
        fmt="s-", color=COL_BLUE, lw=1.8, ms=5.5, capsize=3, zorder=5,
        label=f"Blue satellites (Sersic VIS, 1h: {prof['blue_sersic']['fit_1h_0p05_1']['mean']:+.4f}±{prof['blue_sersic']['fit_1h_0p05_1']['err']:.4f}, {prof['blue_sersic']['fit_1h_0p05_1']['snr']:+.1f}σ)",
    )
    ax.errorbar(
        rp * 0.98, _arr(prof["red_early_sersic"]["gamma_t"]), yerr=_arr(prof["red_early_sersic"]["err_t"]),
        fmt="^:", color="#67001F", lw=1.1, ms=4.5, alpha=0.8, capsize=2, zorder=4,
        label=f"Red early-type ($n\\geq 2$, 1h: {prof['red_early_sersic']['fit_1h_0p05_1']['mean']:+.4f}±{prof['red_early_sersic']['fit_1h_0p05_1']['err']:.4f})",
    )
    ax.errorbar(
        rp * 1.02, _arr(prof["blue_disc_sersic"]["gamma_t"]), yerr=_arr(prof["blue_disc_sersic"]["err_t"]),
        fmt="v:", color="#053061", lw=1.1, ms=4.5, alpha=0.8, capsize=2, zorder=4,
        label=f"Blue late-type discs ($n<2$, 1h: {prof['blue_disc_sersic']['fit_1h_0p05_1']['mean']:+.4f}±{prof['blue_disc_sersic']['fit_1h_0p05_1']['err']:.4f})",
    )
    ax.errorbar(
        rp, _arr(prof["null_fg_dv_lt_m3000"]["gamma_t"]), yerr=_arr(prof["null_fg_dv_lt_m3000"]["err_t"]),
        fmt="d--", color=COL_GRAY, lw=1.1, ms=4.2, alpha=0.85, capsize=2, zorder=3,
        label=f"Fg vel-offset null ($-15<\\Delta v/10^3<-3$ km/s, 1h: {prof['null_fg_dv_lt_m3000']['fit_1h_0p05_1']['snr']:+.1f}σ)",
    )

    ax.set_xscale("log")
    ax.set_xlim(0.042, 12.0)
    ax.set_xlabel("Projected separation $r_p$ [$h^{-1}\\mathrm{Mpc}$]")
    ax.set_ylabel("Mean tangential alignment $\\langle \\gamma_+(r_p) \\rangle$  (radial $< 0$, tangential $> 0$)")
    ax.set_title(
        f"Euclid DR1 Wide North VIS $\\times$ DESI DR1 ($N_{{\\rm spec}}={meta['matched_specz_vis_total']:,}$, $|\\Delta v|\\leq 1000$ km/s)"
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(True, which="major", alpha=0.25)

    # --- Panel B: Systematics, Sign Calibration & Null Scorecard ---
    ax2 = axes[1]
    l_fit = lens["bg_ggl_control"]["sersic_fit"]

    rows = [
        ("Bg spec-z GGL ($\\Delta v>3000$)\n(1h positive lensing check)", prof["lensing_bg_dv_gt_p3000"]["fit_1h_0p05_1"]["mean"], prof["lensing_bg_dv_gt_p3000"]["fit_1h_0p05_1"]["err"], COL_GREEN),
        ("Bg Euclid GGL (0.05–0.6)\n(unmatched 20.5–21.5)", l_fit["mean"], l_fit["err"], COL_GREEN),
        ("Red early 2h ($1$–$10$ Mpc/h)", prof["red_early_sersic"]["fit_2h_1_10"]["mean"], prof["red_early_sersic"]["fit_2h_1_10"]["err"], "#67001F"),
        ("Red 1h ($|\\Delta v|\\leq 1000$)", prof["red_sersic"]["fit_1h_0p05_1"]["mean"], prof["red_sersic"]["fit_1h_0p05_1"]["err"], COL_RED),
        ("Red 1h unblended ($0.1$–$1$)", prof["red_unblended_sersic"]["fit_1h_0p1_1"]["mean"], prof["red_unblended_sersic"]["fit_1h_0p1_1"]["err"], COL_RED),
        ("Red 2h fg ($z_{\\rm sat}<z_{\\rm host}$)", prof["red_fg_dv_lt0"]["fit_2h_1_10"]["mean"], prof["red_fg_dv_lt0"]["fit_2h_1_10"]["err"], "#D6604D"),
        ("Red 2h bg ($z_{\\rm sat}>z_{\\rm host}$)", prof["red_bg_dv_gt0"]["fit_2h_1_10"]["mean"], prof["red_bg_dv_gt0"]["fit_2h_1_10"]["err"], "#D6604D"),
        ("Blue 1h ($|\\Delta v|\\leq 1000$)", prof["blue_sersic"]["fit_1h_0p05_1"]["mean"], prof["blue_sersic"]["fit_1h_0p05_1"]["err"], COL_BLUE),
        ("Blue 1h unblended ($0.1$–$1$)", prof["blue_unblended_sersic"]["fit_1h_0p1_1"]["mean"], prof["blue_unblended_sersic"]["fit_1h_0p1_1"]["err"], COL_BLUE),
        ("Blue disc 2h ($1$–$10$ Mpc/h)", prof["blue_disc_sersic"]["fit_2h_1_10"]["mean"], prof["blue_disc_sersic"]["fit_2h_1_10"]["err"], "#053061"),
        ("Cross null $\\langle\\gamma_\\times\\rangle$ (Red 1h)", prof["red_sersic"]["fit_x_1h"]["mean"], prof["red_sersic"]["fit_x_1h"]["err"], COL_GRAY),
        ("Cross null $\\langle\\gamma_\\times\\rangle$ (Blue 1h)", prof["blue_sersic"]["fit_x_1h"]["mean"], prof["blue_sersic"]["fit_x_1h"]["err"], COL_GRAY),
        ("Fg vel-offset null ($\\Delta v<-3000$)", prof["null_fg_dv_lt_m3000"]["fit_1h_0p05_1"]["mean"], prof["null_fg_dv_lt_m3000"]["fit_1h_0p05_1"]["err"], COL_GRAY),
    ]
    y_pos = np.arange(len(rows))[::-1]
    ax2.axvline(0.0, color="k", lw=0.9, ls="-", alpha=0.65)
    for yp, (lbl, m, e, col) in zip(y_pos, rows):
        if m is not None and e is not None and np.isfinite(m) and np.isfinite(e):
            ax2.errorbar(m, yp, xerr=e, fmt="o", color=col, ms=5.5, capsize=3, lw=1.6)
            snr = m / e if e > 0 else 0.0
            ax2.text(
                m + e + 0.0005, yp, f"{snr:+.1f}σ",
                va="center", ha="left", fontsize=8.0, color=col,
            )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax2.set_xlabel("1-halo mean $\\langle\\gamma_+\\rangle$ or $\\langle\\gamma_\\times\\rangle$  (radial $< 0$, lensing $> 0$)")
    ax2.set_title("Sign Calibration, Lensing Symmetry & Null Controls")
    ax2.grid(True, axis="x", alpha=0.25)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig2(tr: dict, fc_best: dict, fc_95: dict, fc_w15: dict, s2: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # --- Panel A: Empirical narcissus.galaxies.halo_alignments a_s constraints vs Wave 15 & literature ---
    ax = axes[0]
    rb_1h = s2["profiles"]["red_bright_host_sersic"]["fit_1h_0p05_1"]
    labels = [
        "Red satellites\n(all hosts)",
        "Red satellites\n(bright $M_r<-21.2$)",
        "Blue satellites\n(all hosts)",
        "UNIONS mix $a_{s,\\mathrm{eff}}$\n($f_{\\rm red}=0.25$)",
        "Wave 15 fiducial\n($a_{s,\\mathrm{red}}=0.04$)",
        "Wave 15 mix\n($a_{s,\\mathrm{eff}}=0.0138$)",
    ]
    vals = [
        tr["a_s_red"],
        -rb_1h["mean"],
        tr["a_s_blue"],
        tr["a_s_eff_unions"],
        0.040,
        fc_w15["a_s_wave15_eff"],
    ]
    errs = [
        tr["err_a_s_red"],
        rb_1h["err"],
        tr["err_a_s_blue"],
        tr["err_a_s_eff_unions"],
        0.0,
        0.0,
    ]
    cols = [COL_RED, "#67001F", COL_BLUE, COL_DARK, "#D95F02", "#7570B3"]
    x = np.arange(len(labels))
    ax.axhline(0.0, color="k", lw=0.9, alpha=0.6)
    ax.axhspan(0.005, 0.025, color=COL_RED, alpha=0.08, label="Literature / hydro-sim red sat. range ($0.005$–$0.025$)")
    for xi, v, e, c in zip(x, vals, errs, cols):
        if e > 0:
            ax.errorbar(xi, v, yerr=e, fmt="o", color=c, ms=7.5, capsize=4, lw=2.0, zorder=5)
            ax.errorbar(xi, v, yerr=1.96 * e, fmt="none", color=c, lw=1.0, alpha=0.5, capsize=2, zorder=4)
        else:
            ax.scatter([xi], [v], marker="D", s=65, color=c, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(-0.008, 0.048)
    ax.set_ylabel("Satellite radial alignment $a_s = -\\langle\\gamma_+\\rangle_{\\rm 1h}$  (radial $> 0$)")
    ax.set_title("Empirical `narcissus.galaxies.halo_alignments` Prior vs Wave 15")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)
    ax.grid(True, axis="y", alpha=0.25)

    # --- Panel B: Mock UNIONS |Delta S_8 / sigma| impact across probes ---
    ax2 = axes[1]
    probes = ["5-bin 3×2pt\n($R_{\\min}=6\\,h^{-1}\\mathrm{Mpc}$)", "Cosmic Shear 2pt\n($\\theta \\geq 3'$)", "Beyond-2pt SBI\n($N_{\\rm side}=1024$)"]
    y_best = [
        abs(fc_best["delta_s8_sigma_3x2pt_6mpch"]),
        abs(fc_best["delta_s8_sigma_cs_2pt"]),
        abs(fc_best["delta_s8_sigma_b2pt_nside1024"]),
    ]
    y_95 = [
        abs(fc_95["delta_s8_sigma_3x2pt_6mpch"]),
        abs(fc_95["delta_s8_sigma_cs_2pt"]),
        abs(fc_95["delta_s8_sigma_b2pt_nside1024"]),
    ]
    y_w15 = [
        abs(fc_w15["delta_s8_sigma_3x2pt_6mpch"]),
        abs(fc_w15["delta_s8_sigma_cs_2pt"]),
        abs(fc_w15["delta_s8_sigma_b2pt_nside1024"]),
    ]
    xp = np.arange(len(probes))
    w = 0.25
    b1 = ax2.bar(xp - w, y_best, width=w, color=COL_BLUE, label=f"Empirical best-fit ($a_{{s,\\mathrm{{eff}}}}={tr['a_s_eff_unions']:+.4f}$)")
    b2 = ax2.bar(xp, y_95, width=w, color=COL_RED, label=f"Empirical 95% upper ($|a_{{s,\\mathrm{{eff}}}}|\\leq {tr['a_s_eff_unions_95_abs']:.4f}$)")
    b3 = ax2.bar(xp + w, y_w15, width=w, color=COL_ORANGE, alpha=0.85, label="River 3 Wave 15 fiducial ($a_{s,\\mathrm{eff}}=0.0138$)")
    ax2.axhline(0.30, color="k", ls="--", lw=1.4, label="UNIONS systematic budget ($0.30\\sigma$)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.006, f"{h:.3f}σ", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(probes, fontsize=9.2)
    ax2.set_ylim(0.0, max(0.35, max(y_95 + y_w15) * 1.25))
    ax2.set_ylabel("Mock UNIONS cosmology shift $|\\Delta S_8| / \\sigma(S_8)$")
    ax2.set_title("Propagated 1-Halo Satellite IA Impact on Mock UNIONS Probes")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)
    ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG2_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    s2 = json.loads(STAGE2_JSON.read_text())
    prof = s2["profiles"]

    # Primary 1-halo (0.05-1.0 Mpc/h) red & blue Sersic VIS measurements
    red_1h = prof["red_sersic"]["fit_1h_0p05_1"]
    blue_1h = prof["blue_sersic"]["fit_1h_0p05_1"]
    red_1h_clean = prof["red_unblended_sersic"]["fit_1h_0p1_1"]
    blue_1h_clean = prof["blue_unblended_sersic"]["fit_1h_0p1_1"]

    tr_primary = translate_to_narcissus_halo_ia(
        gamma_t_1h_red=red_1h["mean"],
        err_1h_red=red_1h["err"],
        gamma_t_1h_blue=blue_1h["mean"],
        err_1h_blue=blue_1h["err"],
        f_red_unions=0.25,
        f_sat_unions=0.25,
        responsivity=1.0,
    )
    tr_unblended = translate_to_narcissus_halo_ia(
        gamma_t_1h_red=red_1h_clean["mean"],
        err_1h_red=red_1h_clean["err"],
        gamma_t_1h_blue=blue_1h_clean["mean"],
        err_1h_blue=blue_1h_clean["err"],
        f_red_unions=0.25,
        f_sat_unions=0.25,
        responsivity=1.0,
    )

    fc_best = forecast_unions_satellite_ia_shift(tr_primary["a_s_eff_unions"])
    fc_95 = forecast_unions_satellite_ia_shift(tr_primary["a_s_eff_unions_95_abs"])
    fc_w15 = forecast_unions_satellite_ia_shift(0.25 * 0.04 + 0.75 * 0.005)

    # Red-vs-blue 1-halo difference significance
    diff_rb = float(red_1h["mean"] - blue_1h["mean"])
    err_rb = float(math.hypot(red_1h["err"], blue_1h["err"]))
    snr_rb = diff_rb / err_rb if err_rb > 0 else float("nan")

    # Foreground vs background lensing-deconfounding symmetry check (|dv| <= 1000 km/s)
    red_fg = prof["red_fg_dv_lt0"]["fit_1h_0p05_1"]
    red_bg = prof["red_bg_dv_gt0"]["fit_1h_0p05_1"]
    diff_red_fg_bg = float(red_fg["mean"] - red_bg["mean"])
    err_red_fg_bg = float(math.hypot(red_fg["err"], red_bg["err"]))

    blue_fg = prof["blue_fg_dv_lt0"]["fit_1h_0p05_1"]
    blue_bg = prof["blue_bg_dv_gt0"]["fit_1h_0p05_1"]
    diff_blue_fg_bg = float(blue_fg["mean"] - blue_bg["mean"])
    err_blue_fg_bg = float(math.hypot(blue_fg["err"], blue_bg["err"]))

    summary = {
        "metadata": s2["metadata"],
        "lensing_sign_calibration": s2["lensing_sign_calibration"],
        "key_1h_2h_measurements": {
            "red_1h": red_1h,
            "red_2h": prof["red_sersic"]["fit_2h_1_10"],
            "blue_1h": blue_1h,
            "blue_2h": prof["blue_sersic"]["fit_2h_1_10"],
            "red_early_1h": prof["red_early_sersic"]["fit_1h_0p05_1"],
            "blue_disc_1h": prof["blue_disc_sersic"]["fit_1h_0p05_1"],
            "red_minus_blue_1h": {"diff": diff_rb, "err": err_rb, "snr": snr_rb},
            "red_fg_minus_bg_1h": {"diff": diff_red_fg_bg, "err": err_red_fg_bg, "snr": diff_red_fg_bg / err_red_fg_bg},
            "blue_fg_minus_bg_1h": {"diff": diff_blue_fg_bg, "err": err_blue_fg_bg, "snr": diff_blue_fg_bg / err_blue_fg_bg},
            "red_unblended_0p1_1": red_1h_clean,
            "blue_unblended_0p1_1": blue_1h_clean,
            "red_mer_1h": prof["red_mer"]["fit_1h_0p05_1"],
            "blue_mer_1h": prof["blue_mer"]["fit_1h_0p05_1"],
            "red_rich_grp3_1h": prof["red_rich_grp3_sersic"]["fit_1h_0p05_1"],
            "blue_rich_grp3_1h": prof["blue_rich_grp3_sersic"]["fit_1h_0p05_1"],
            "null_vel_offset_fg_1h": prof["null_fg_dv_lt_m3000"]["fit_1h_0p05_1"],
            "lensing_vel_offset_bg_1h": prof["lensing_bg_dv_gt_p3000"]["fit_1h_0p05_1"],
            "null_cross_red_1h": prof["red_sersic"]["fit_x_1h"],
            "null_cross_blue_1h": prof["blue_sersic"]["fit_x_1h"],
            "red_early_2h": prof["red_early_sersic"]["fit_2h_1_10"],
            "blue_disc_2h": prof["blue_disc_sersic"]["fit_2h_1_10"],
            "red_bright_host_1h": prof["red_bright_host_sersic"]["fit_1h_0p05_1"],
            "blue_bright_host_1h": prof["blue_bright_host_sersic"]["fit_1h_0p05_1"],
            "red_fg_2h": prof["red_fg_dv_lt0"]["fit_2h_1_10"],
            "red_bg_2h": prof["red_bg_dv_gt0"]["fit_2h_1_10"],
        },
        "narcissus_halo_ia_prior": {
            "primary_0p05_1": tr_primary,
            "unblended_0p1_1": tr_unblended,
            "wave15_fiducial": {"a_s_red": 0.04, "a_s_blue": 0.005, "f_red": 0.25, "f_sat": 0.25, "a_s_eff": 0.01375},
        },
        "mock_unions_impact": {
            "empirical_best_fit": fc_best,
            "empirical_95_upper": fc_95,
            "wave15_fiducial": fc_w15,
        },
        "figures": {
            "fig1": str(FIG1_PATH),
            "fig2": str(FIG2_PATH),
        },
    }

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(sanitize_json(summary), indent=2, allow_nan=False))

    make_fig1(s2)
    make_fig2(tr_primary, fc_best, fc_95, fc_w15, s2)
    print(f"Wrote strict JSON summary -> {OUT_SUMMARY}")
    print(f"Wrote Fig 1 -> {FIG1_PATH}")
    print(f"Wrote Fig 2 -> {FIG2_PATH}")
    print(json.dumps(sanitize_json(summary["key_1h_2h_measurements"]), indent=2))
    print(json.dumps(sanitize_json(summary["narcissus_halo_ia_prior"]["primary_0p05_1"]), indent=2))
    print(json.dumps(sanitize_json(summary["mock_unions_impact"]), indent=2))


if __name__ == "__main__":
    main()
