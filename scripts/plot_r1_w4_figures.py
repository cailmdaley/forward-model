#!/usr/bin/env python3
"""Generate publication-grade River 1 Wave 4 figures.

HARD BLINDING WALL: Plots ONLY star/PSF diagnostics, mock coadd image simulations,
star-galaxy PSF leakage alpha / gamma_t,x around PSF stars, and pure B-mode COSEBIs B_n.
ZERO real galaxy-galaxy E-mode shear auto-spectra or cosmology.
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
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_psf_ellipticity_closure() -> None:
    d = json.loads((DATA_DIR / "r1_w4_megacam_psf_ellipticity_120exp.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Variance decomposition (Full 16,872-exp survey vs 120-exp subset)
    ax = axes[0]
    fs = d["variance_decomposition_full_survey"]
    s120 = d["variance_decomposition_120exp"]
    labels = ["Static 40-CCD\nFP Optics", "Zenith / DCR\n($\\tan^2 z$)", "Wind / Dome\nTelemetry", "Coherent Exp.\nTracking", "Intra-Exp.\nAtm+Opt"]
    vals_fs = [
        100 * fs["frac_var_static_fp"],
        100 * fs["frac_var_zenith_dcr"],
        100 * fs["frac_var_wind_telemetry"],
        100 * fs["frac_var_coherent_tracking_resid"],
        100 * fs["frac_var_intra_exposure_atm_opt"],
    ]
    vals_120 = [
        100 * s120["frac_var_static_fp"],
        100 * s120["frac_var_zenith_dcr"],
        100 * s120["frac_var_wind_telemetry"],
        100 * s120["frac_var_coherent_tracking_resid"],
        100 * s120["frac_var_intra_exposure_atm_opt"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, vals_fs, width=w, color="#2b5c8f", label=f"Full survey ({fs['n_exposures']:,} exp)")
    b2 = ax.bar(x + w / 2, vals_120, width=w, color="#e07a5f", label=f"120-exp subset ({s120['n_exposures']} exp)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Share of $\\langle e_1^2 + e_2^2 \\rangle$ Variance [%]")
    ax.set_title("A. MegaCam PSF Ellipticity Variance Budget")
    ax.set_ylim(0, max(max(vals_fs), max(vals_120)) + 8)
    ax.legend(frameon=False)

    # Panel B: OOF GriddedPsfField closure (e_rms & T/T_real)
    ax = axes[1]
    fm = d["forward_model_oof_closure"]
    modes = ["Real MegaCam\n(113.7k stars)", "Wave 3 Baseline\n(Dome Only)", "Wave 4 Det.\n(FP+DCR+Wind)", "Wave 4 Closed\n(+Tracking)"]
    erms = [fm["real_e_rms"], fm["w3_baseline_e_rms"], fm["w4_det_only_e_rms"], fm["w4_closed_e_rms"]]
    colors = ["#222222", "#8d99ae", "#3d85c6", "#2a9d8f"]
    bars = ax.bar(np.arange(len(modes)), erms, color=colors, width=0.58)
    ax.axhline(fm["real_e_rms"], color="#222222", ls="--", lw=1.1, alpha=0.7)
    for bar, v in zip(bars, erms):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.0012, f"{v:.4f}\n({v/fm['real_e_rms']:.2f}×)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(modes)))
    ax.set_xticklabels(modes, fontsize=8.2)
    ax.set_ylabel("Out-of-Sample PSF $e_{\\mathrm{rms}}$")
    ax.set_title(f"B. 120-Exp 5-Fold Night-CV Closure ($T/T_{{\\mathrm{{real}}}}={fm['w4_T_over_Treal_median']:.3f}$)")
    ax.set_ylim(0, max(erms) * 1.24)

    # Panel C: Per-exposure e_rms distribution (Real vs W3 vs W4 Closed)
    ax = axes[2]
    pe = d["per_exposure"]
    e_real = np.array([r["real_e_rms"] for r in pe])
    e_w3 = np.array([r["w3_e_rms"] for r in pe])
    e_w4 = np.array([r["w4_e_rms"] for r in pe])
    bins = np.linspace(0.015, 0.095, 20)
    ax.hist(e_real, bins=bins, histtype="step", lw=2.2, color="#222222", label=f"Real (med {np.median(e_real):.3f})")
    ax.hist(e_w3, bins=bins, alpha=0.45, color="#8d99ae", label=f"W3 baseline (med {np.median(e_w3):.3f})")
    ax.hist(e_w4, bins=bins, alpha=0.55, color="#2a9d8f", label=f"W4 closed (med {np.median(e_w4):.3f})")
    ax.set_xlabel("Per-Exposure PSF $e_{\\mathrm{rms}}$")
    ax.set_ylabel("Number of Exposures (120 total, 105 nights)")
    ax.set_title("C. Per-Exposure $e_{\\mathrm{rms}}$ Distribution Closure")
    ax.legend(frameon=False)

    fig.suptitle("River 1 Wave 4 — MegaCam Focal-Plane PSF Ellipticity Closure (Strict 5-Fold Night-Grouped CV, Zero Per-Exposure Rescaling)", fontsize=12, fontweight="bold")
    out = FIG_DIR / "r1_w4_megacam_psf_ellipticity_closure_120exp.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_coadd_psf_and_genshear() -> None:
    d = json.loads((DATA_DIR / "r1_w4_coadd_psf_and_genshear_sizesplit.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), constrained_layout=True)

    # Panel A: Coadd PSF recovery interior vs CCD-edge coverage jump
    ax = axes[0]
    cp = d["coadd_psf_propagation"]
    int_r = cp["interior_5exp_recovery"]
    edg_r = cp["ccdedge_jump_recovery"]
    metrics = ["$|\\delta T/T|$ RMS", "$|\\delta e|$ RMS"]
    v_int = [int_r["dT_over_T_rms"], int_r["de_rms"]]
    v_edg = [edg_r["dT_over_T_rms"], edg_r["de_rms"]]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, v_int, width=w, color="#2a9d8f", label=f"Interior $N_{{\\mathrm{{exp}}}}=5$ ({100*cp['frac_interior_5exp']:.1f}%)")
    b2 = ax.bar(x + w / 2, v_edg, width=w, color="#e76f51", label=f"CCD-Edge $N_{{\\mathrm{{exp}}}}<5$ ({100*cp['frac_ccdedge_lt5exp']:.1f}%)")
    for bar, v in zip(b1, v_int):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    for bar, v in zip(b2, v_edg):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    bm_sm = cp["bmode_cosebis_from_coadd_psf_residuals"]["small_0p5_5"]
    ax.text(
        0.44, 0.56,
        f"Small-scale ($<5'$) B-mode COSEBI:\n"
        f"max$|B_n(\\delta e_{{\\mathrm{{PSF}}}})| = {bm_sm['max_abs_B_n_de_psf']:.1e}$\n"
        f"Leaked ($\\alpha=0.02$): ${bm_sm['max_abs_B_n_leaked_alpha0p02']:.1e}$\n"
        f"($\\ll 10^{{-11}}$ UNIONS noise floor)",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Smooth Coadd PSF Model Residual RMS")
    ax.set_title("A. 5-Exp Dithered Coadd PSF & $<5'$ B-Mode Test")
    ax.set_ylim(0, max(v_edg) * 1.25)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: genshear smooth Stein size-split m_small, m_large, Delta_m on 5-exp coadds
    ax = axes[1]
    gs = d["genshear_coadd_calibration"]
    keys = [
        ("coadd5_isolated_exact_psf", "5-exp Isolated\n(Exact PSF)"),
        ("coadd5_blended_exact_psf", "5-exp Blended\n(Exact PSF)"),
        ("coadd5_blended_ccdedge_jump", "5-exp Blended\n(+CCD-Edge Jump)"),
        ("coadd5_blended_raw_psfex_dT", "5-exp Blended\n(+Raw PSFEx dT/T)"),
        ("coadd5_blended_db4_static_corr", "5-exp Blended\n(+DB4 Static Corr)"),
    ]
    y = np.arange(len(keys))
    ax.axvspan(-0.005, 0.005, color="#2a9d8f", alpha=0.14, label="$|\\Delta m|<0.005$ target")
    ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
    for i, (k, _) in enumerate(keys):
        r = gs[k]
        ax.errorbar(r["m_small"], i + 0.16, xerr=r["m_small_err"], fmt="o", color="#3d85c6", ms=5, label="$m_{\\mathrm{small}}$" if i == 0 else None)
        ax.errorbar(r["m_large"], i, xerr=r["m_large_err"], fmt="s", color="#e07a5f", ms=5, label="$m_{\\mathrm{large}}$" if i == 0 else None)
        ax.errorbar(r["delta_m"], i - 0.16, xerr=r["delta_m_err"], fmt="D", color="#222222", ms=5, label="$\\Delta m = m_L - m_S$" if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in keys], fontsize=8.3)
    ax.set_xlabel("Multiplicative Bias $m$ / Differential $\\Delta m$")
    ax.set_title("B. 5-Exp Coadd genshear Smooth Stein Size-Split")
    ax.set_xlim(-0.045, 0.045)
    ax.legend(frameon=False, loc="lower left", fontsize=7.8)

    # Panel C: Common-random-number (CRN) shifts delta(m_all) & delta(Delta m)
    ax = axes[2]
    base = gs["coadd5_blended_exact_psf"]
    jump = gs["coadd5_blended_ccdedge_jump"]
    raw = gs["coadd5_blended_raw_psfex_dT"]
    db4 = gs["coadd5_blended_db4_static_corr"]
    crn_labels = ["CCD-Edge\nCoverage Jump", "Raw PSFEx\n$dT/T=+1.27\\%$", "DB4 Static Corr\n$dT/T=+0.05\\%$"]
    dm_all_shift = [jump["m_all"] - base["m_all"], raw["m_all"] - jump["m_all"], db4["m_all"] - jump["m_all"]]
    ddm_shift = [jump["delta_m"] - base["delta_m"], raw["delta_m"] - jump["delta_m"], db4["delta_m"] - jump["delta_m"]]
    xc = np.arange(3)
    b1 = ax.bar(xc - 0.18, dm_all_shift, width=0.34, color="#2b5c8f", label="$\\delta m_{\\mathrm{all}}$ (CRN)")
    b2 = ax.bar(xc + 0.18, ddm_shift, width=0.34, color="#e76f51", label="$\\delta(\\Delta m)$ (CRN)")
    ax.axhline(0.0, color="#333333", lw=1.0)
    ax.axhspan(-0.005, 0.005, color="#2a9d8f", alpha=0.14)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.0005 if v >= 0 else -0.0005
            ax.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.4f}", ha="center", va=va, fontsize=8)
    ax.set_xticks(xc)
    ax.set_xticklabels(crn_labels, fontsize=8.5)
    ax.set_ylabel("CRN Multiplicative Shift")
    ax.set_title("C. CRN Differential Sensitivity (22.5× DB4 Reduction)")
    ax.set_ylim(-0.014, 0.014)
    ax.legend(frameon=False)

    fig.suptitle("River 1 Wave 4 — Multi-Exposure (5-Exp) Dithered MegaCam Coadd PSF Propagation & genshear Size-Split Calibration", fontsize=12, fontweight="bold")
    out = FIG_DIR / "r1_w4_coadd_psf_and_genshear_sizesplit.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_real_unions_blind_nulls() -> None:
    d = json.loads((DATA_DIR / "r1_w4_real_unions_blind_sizesplit_nulls.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)

    # Panel A: Direct PSF leakage Delta_alpha (smooth Stein vs hard-cut across all_tomo & bin1..4)
    ax = axes[0]
    ar = d["direct_psf_leakage_alpha"]
    scopes = ["all_tomo", "bin1", "bin2", "bin3", "bin4"]
    slabels = ["All Tomo\n(84.7M)", "Bin 1", "Bin 2", "Bin 3", "Bin 4"]
    x = np.arange(len(scopes))
    da_h = [ar[s]["hard_delta_alpha"]["delta_alpha"] for s in scopes]
    da_he = [ar[s]["hard_delta_alpha"]["delta_alpha_err"] for s in scopes]
    da_s = [ar[s]["smooth_delta_alpha"]["delta_alpha"] for s in scopes]
    da_se = [ar[s]["smooth_delta_alpha"]["delta_alpha_err"] for s in scopes]
    ax.errorbar(x - 0.14, da_h, yerr=da_he, fmt="o-", color="#8d99ae", capsize=3, lw=1.6, label="Hard-cut ($T/T_{\\mathrm{PSF}} \\lessgtr 1.74$)")
    ax.errorbar(x + 0.14, da_s, yerr=da_se, fmt="s-", color="#2a9d8f", capsize=3, lw=1.8, label="Smooth Stein ($\\delta=0.075$)")
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(slabels)
    ax.set_ylabel("$\\Delta\\alpha = \\alpha_{\\mathrm{large}} - \\alpha_{\\mathrm{small}}$")
    ax.set_title("A. Real UNIONS v2.0.0 Direct PSF Leakage $\\Delta\\alpha$")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Scale-dependent star-galaxy alpha(theta) = xi_+^{gp} / xi_+^{pp} (strictly star x gal!)
    ax = axes[1]
    sg = d["star_galaxy_cross_nulls"]
    th = np.array(sg["xi_pp_theta_arcmin"])
    for mode, col, ls, lbl in [
        ("hard_small", "#8d99ae", "--", "Hard Small"),
        ("hard_large", "#8d99ae", ":", "Hard Large"),
        ("smooth_small", "#3d85c6", "-", "Smooth Stein Small"),
        ("smooth_large", "#e76f51", "-", "Smooth Stein Large"),
    ]:
        a_th = np.array([np.nan if v is None else v for v in sg[mode]["alpha_theta"]], dtype=np.float64)
        a_er = np.array([np.nan if v is None else v for v in sg[mode]["alpha_theta_err"]], dtype=np.float64)
        ok = np.isfinite(a_th) & np.isfinite(a_er) & (np.abs(a_th) < 0.25)
        ax.errorbar(th[ok], a_th[ok], yerr=a_er[ok], fmt="o", ls=ls, color=col, ms=3.5, lw=1.3, alpha=0.9, label=lbl)
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("$\\theta$ [arcmin]")
    ax.set_ylabel("$\\alpha(\\theta) = \\xi_+^{gp}(\\theta) / \\xi_+^{pp}(\\theta)$")
    ax.set_title("B. PSF-Star × Galaxy Leakage $\\alpha(\\theta)$ (5.57M Stars)")
    ax.set_ylim(-0.08, 0.08)
    ax.legend(frameon=False, ncol=2, fontsize=7.8)

    # Panel C: Pure B-mode COSEBIs B_n / sigma(B_n) (0.5'-250', n=1..6) — STRICTLY BLIND!
    ax = axes[2]
    bm = d["pure_bmode_cosebis"]
    modes_n = np.arange(1, 7)
    offsets = [-0.21, -0.07, +0.07, +0.21]
    specs = [
        ("hard_small", "#8d99ae", "o", "Hard Small"),
        ("hard_large", "#5c677d", "^", "Hard Large"),
        ("smooth_small", "#3d85c6", "s", "Smooth Small"),
        ("smooth_large", "#e76f51", "D", "Smooth Large"),
    ]
    ax.axhspan(-2.0, 2.0, color="#2a9d8f", alpha=0.10)
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    for (mkey, col, mk, lbl), off in zip(specs, offsets):
        bn = np.array(bm[mkey]["full_0p5_250"]["B_n"][:6])
        er = np.array(bm[mkey]["full_0p5_250"]["B_n_err_sn"][:6])
        pte = bm[mkey]["full_0p5_250"]["stats_n6"]["pte"]
        ax.errorbar(modes_n + off, bn / np.maximum(er, 1e-30), yerr=1.0, fmt=mk, color=col, ms=4.8, capsize=2, label=f"{lbl} ($p={pte:.2f}$)")
    ax.set_xticks(modes_n)
    ax.set_xlabel("Pure B-Mode COSEBI Order $n$ ($0.5'\\text{--}250'$)")
    ax.set_ylabel("$B_n / \\sigma_{\\mathrm{SN}}(B_n)$")
    ax.set_title("C. Strictly Blind Pure B-Mode COSEBIs ($B_n$ Only)")
    ax.set_ylim(-3.8, 3.8)
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")

    fig.suptitle("River 1 Wave 4 — Strictly Blind Real UNIONS v2.0.0 Size-Split Nulls (84.7M Galaxies, Zero Galaxy-Galaxy E-Modes)", fontsize=12, fontweight="bold")
    out = FIG_DIR / "r1_w4_real_unions_blind_sizesplit_nulls.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig1_psf_ellipticity_closure()
    make_fig2_coadd_psf_and_genshear()
    if (DATA_DIR / "r1_w4_real_unions_blind_sizesplit_nulls.json").exists():
        make_fig3_real_unions_blind_nulls()
    else:
        print("Skipping Fig 3 until r1_w4_real_unions_blind_sizesplit_nulls.json finishes.")
