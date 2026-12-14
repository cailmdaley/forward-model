#!/usr/bin/env python3
"""Generate publication-grade figures for River 1 Wave 2:
  1. /project/6001537/cmurray/holiday_watershed/figures/r1_w2_physical_psf_benchmark.png
  2. /project/6001537/cmurray/holiday_watershed/figures/r1_w2_sizesplit_metacal_calibration.png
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
STYLE = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river1-w2/docs/assets/narcissus.mplstyle")


def apply_style() -> None:
    if STYLE.exists():
        plt.style.use(str(STYLE))
    plt.rcParams.update({
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })


def plot_pillar1() -> None:
    d = json.loads((DATA_DIR / "r1_w2_physical_psf_benchmark.json").read_text())
    pa = d["part_a_gridded_vs_direct"]
    pb = d["part_b_physical_vs_real_exposures"]
    pcd = d["part_cd_static_template_and_mock_s8"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: GriddedPsfField accuracy & speedup + real-exposure T comparison
    ax = axes[0]
    labels = ["3x5", "5x9", "9x17"]
    x = np.arange(len(labels))
    rms_de1 = [pa["grids"][k]["rms_de1"] * 1e4 for k in labels]
    rms_dt = [pa["grids"][k]["rms_dT_over_T"] * 1e4 for k in labels]
    speedup = [pa["grids"][k]["speedup_vs_direct"] for k in labels]

    w = 0.34
    b1 = ax.bar(x - w / 2, rms_de1, width=w, color="#2b6cb0", label=r"RMS $\delta e_1$ ($\times 10^{-4}$)")
    b2 = ax.bar(x + w / 2, rms_dt, width=w, color="#dd6b20", label=r"RMS $\delta T/T$ ($\times 10^{-4}$)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n({speedup[i]/1e3:.0f}k×)" for i, k in enumerate(labels)])
    ax.set_ylabel(r"Grid interpolation error ($\times 10^{-4}$)")
    ax.set_xlabel("GriddedPsfField resolution (streaming speedup vs direct)")
    ax.set_title("A. GriddedPsfField Accuracy & Speed\n(Real MegaCam WCS, 6 CCDs)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    # Inset summary box for Part B real-exposure telemetry
    txt_b = (
        f"6 Real MegaCam Exp:\n"
        f"Atm-only $T/T_{{real}}$ = {pb['median_ratio_atm_to_real']:.2f}\n"
        f"Dome-cal $T/T_{{real}}$ = {pb['median_ratio_dome_to_real']:.2f}\n"
        f"Dome floor $\\approx$ {pb['median_fwhm_dome_equiv_arcsec']:.2f}\""
    )
    ax.text(
        0.04, 0.56, txt_b, transform=ax.transAxes, fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7fafc", ec="#cbd5e0", alpha=0.95),
    )

    # Panel B: Sky-coadded Rowe |rho_5| and |rho_3| on 1'-120'
    ax = axes[1]
    rowe = pcd["sky_coadded_rowe"]
    th = np.asarray(rowe["raw_psfex"]["theta_arcmin"])

    styles = [
        ("raw_psfex", "Raw PSFEx", "#c53030", "-", "o"),
        ("size_only_static", "PSFEx + Size-Only Static", "#2f855a", "-", "s"),
        ("full_e_and_T_static", "PSFEx + Full (e,T) Static", "#805ad5", "--", "^"),
    ]
    for key, lab, col, ls, mk in styles:
        r5 = np.abs(np.asarray(rowe[key]["rho5"]))
        ax.loglog(th, np.maximum(r5, 1e-12), ls=ls, marker=mk, ms=4.5, lw=1.8, color=col, label=lab)
    ax.axvspan(1.0, 60.0, color="#edf2f7", alpha=0.55, zorder=0)
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"Sky-coadded $|\rho_5(\theta)|$")
    sup = pcd["suppression_1_60_arcmin"]
    ax.set_title(
        f"B. Real MegaCam Reserve Stars (11.2M)\n"
        f"Size-only template cuts $\\rho_5$ {sup['rho5_median_reduction_1_60_arcmin']:.0f}×, $\\rho_3$ {sup['rho3_median_reduction_1_60_arcmin']:.1f}×"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True)

    # Panel C: Strictly mock cosmic-shear per-term Fisher dS8/sigma (alpha=0.02)
    ax = axes[2]
    mc = pcd["mock_cosmic_shear"]
    s8b = mc["s8_bias"]
    # Plot |dxi_+/sigma| for size-error terms (rho3+rho4+rho5) vs total, and annotate per-term dS8
    for key, lab, col, ls, mk in styles:
        dxi_sig = np.abs(np.asarray(s8b[key]["alpha_0.02"]["dxi_size_over_sigma"]))
        ds8_sz = s8b[key]["alpha_0.02"]["delta_S8_size_sigma"]
        ax.semilogx(
            th, dxi_sig, ls=ls, marker=mk, ms=4.5, lw=1.8, color=col,
            label=f"{lab} ($\\Delta S_8^{{\\rm size}}={ds8_sz:+.2f}\\sigma$)",
        )
    ax.axhline(0.1, color="#718096", ls="--", lw=1.0, label=r"$0.1\sigma$ budget")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"Mock PSF-size $|\Delta\xi_+^{(\rho_3+\rho_4+\rho_5)}(\theta)| / \sigma_{\xi_+}$")
    ax.set_title("C. Strictly Mock 5,000 deg² Cosmic Shear\nPSF-Size Bias ($\\alpha=0.02$: $-2.06\\sigma \\to -0.16\\sigma$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    fig.suptitle(
        "River 1 Wave 2 — narcissus.psf.physical GriddedPsfField & Size-Only Static Template Benchmark (Strictly Blind)",
        fontsize=11.5, fontweight="bold",
    )
    out_path = FIG_DIR / "r1_w2_physical_psf_benchmark.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_pillar2() -> None:
    d = json.loads((DATA_DIR / "r1_w2_sizesplit_metacal.json").read_text())
    arms = d["arms"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    # Panel A: Selection-response anatomy on isolated & blended_cosheared (median_Tratio)
    ax = axes[0]
    cats = ["Isolated\nSmall", "Isolated\nLarge", "Blended\nSmall", "Blended\nLarge"]
    arm_keys = [("isolated", "small"), ("isolated", "large"), ("blended_cosheared", "small"), ("blended_cosheared", "large")]
    x = np.arange(len(cats))
    rs_outer, rs_split, r_gamma = [], [], []
    for ak, half in arm_keys:
        m = arms[ak]["metacal"]["median_Tratio"]
        dec = m[f"R_S_{half}_decomp"]
        rs_outer.append(dec["R_S_outer_only"])
        rs_split.append(dec["R_S_split_only"])
        r_gamma.append(m[f"R_gamma_{half}"])

    w = 0.28
    ax.bar(x - w, rs_outer, width=w, color="#4a5568", label=r"$R_{S,\mathrm{outer}}$ ($S/N, T_{\min}$)")
    ax.bar(x, rs_split, width=w, color="#e53e3e", label=r"$R_{S,\mathrm{split}}$ (size-cut boundary)")
    ax.bar(x + w, np.asarray(rs_outer) + np.asarray(rs_split), width=w, color="#2b6cb0", label=r"$R_{S,\mathrm{total}}$")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Metacal selection response $R_S$")
    ax.set_title("A. Why Naive Size-Splits Break:\nOpposite-Sign Split-Boundary $R_S$")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best", frameon=True)

    # Panel B: Delta m = m_large - m_small across estimators (Isolated, Median T/T_PSF & R_e=4.6 kpc/h)
    ax = axes[1]
    est_labels = ["$R_\\gamma$ only\n(no $R_S$)", "$R_\\gamma + R_{S,\\mathrm{glob}}$", "Per-half\n$R_\\gamma + R_{S,\\mathrm{half}}$", "genshear\nsmooth $R_w$"]
    x = np.arange(len(est_labels))
    iso_med = arms["isolated"]["metacal"]["median_Tratio"]["estimators"]
    iso_re = arms["isolated"]["metacal"]["Re_phys_split"]["estimators"]
    re_val = arms["isolated"]["re_split_kpc_h"]
    iso_gs = arms["isolated"]["genshear_smooth_split"]

    dm_med = [iso_med["R_gamma_only"]["delta_m"], iso_med["global_Rs"]["delta_m"], iso_med["per_half_full"]["delta_m"], iso_gs["delta_m"]]
    err_med = [iso_med["R_gamma_only"]["delta_m_err"], iso_med["global_Rs"]["delta_m_err"], iso_med["per_half_full"]["delta_m_err"], iso_gs["delta_m_err"]]

    dm_re = [iso_re["R_gamma_only"]["delta_m"], iso_re["global_Rs"]["delta_m"], iso_re["per_half_full"]["delta_m"], np.nan]
    err_re = [iso_re["R_gamma_only"]["delta_m_err"], iso_re["global_Rs"]["delta_m_err"], iso_re["per_half_full"]["delta_m_err"], np.nan]

    ax.axhspan(-0.01, 0.01, color="#c6f6d5", alpha=0.65, label=r"Target $|\Delta m| < 0.01$")
    ax.axhspan(0.15, 0.25, color="#fed7d7", alpha=0.45, label="Real UNIONS BG residual (15–25%)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.errorbar(x - 0.12, dm_med, yerr=err_med, fmt="o", ms=6.5, lw=1.8, capsize=3.5, color="#2b6cb0", label="50/50 median $T/T_{\\rm PSF}$")
    ax.errorbar(x[:3] + 0.12, dm_re[:3], yerr=err_re[:3], fmt="s", ms=6.5, lw=1.8, capsize=3.5, color="#dd6b20", label=f"Physical $R_e = {re_val:.2f}\\,\\mathrm{{kpc}}/h$")
    ax.set_xticks(x)
    ax.set_xticklabels(est_labels)
    ax.set_ylabel(r"$\Delta m = m_{\mathrm{large}} - m_{\mathrm{small}}$")
    ax.set_title("B. Isolated Mock Calibration Closure\n(narcissus.population UNIONS r-band)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel C: Blending impact across arms (Isolated vs Co-sheared vs Un-sheared neighbours)
    ax = axes[2]
    arm_order = ["isolated", "blended_cosheared", "blended_unsheared_nbr"]
    arm_names = ["Isolated", "Blended\n(co-sheared)", "Blended\n(un-sheared nbr)"]
    x = np.arange(len(arm_order))
    dm_rg = [arms[a]["metacal"]["median_Tratio"]["estimators"]["R_gamma_only"]["delta_m"] for a in arm_order]
    er_rg = [arms[a]["metacal"]["median_Tratio"]["estimators"]["R_gamma_only"]["delta_m_err"] for a in arm_order]
    dm_full = [arms[a]["metacal"]["median_Tratio"]["estimators"]["per_half_full"]["delta_m"] for a in arm_order]
    er_full = [arms[a]["metacal"]["median_Tratio"]["estimators"]["per_half_full"]["delta_m_err"] for a in arm_order]
    dm_gs = [arms[a]["genshear_smooth_split"]["delta_m"] for a in arm_order]
    er_gs = [arms[a]["genshear_smooth_split"]["delta_m_err"] for a in arm_order]

    ax.axhspan(-0.01, 0.01, color="#c6f6d5", alpha=0.65, label=r"$|\Delta m| < 0.01$")
    ax.axhspan(0.15, 0.25, color="#fed7d7", alpha=0.45, label="UNIONS BG 15–25%")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.errorbar(x - 0.16, dm_rg, yerr=er_rg, fmt="^", ms=6.5, lw=1.8, capsize=3.5, color="#c53030", label=r"Metacal $R_\gamma$ only")
    ax.errorbar(x, dm_full, yerr=er_full, fmt="o", ms=6.5, lw=1.8, capsize=3.5, color="#2f855a", label=r"Metacal per-half $R_\gamma + R_S$")
    ax.errorbar(x + 0.16, dm_gs, yerr=er_gs, fmt="D", ms=5.8, lw=1.8, capsize=3.5, color="#805ad5", label=r"genshear smooth $R_w$")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_names)
    ax.set_ylabel(r"$\Delta m = m_{\mathrm{large}} - m_{\mathrm{small}}$")
    ax.set_title("C. Blending + Selection Decomposition\n(UNIONS $r<26.5$ Neighbours, $65\\,\\mathrm{arcmin}^{-2}$)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best", frameon=True, fontsize=7.6)

    fig.suptitle(
        "River 1 Wave 2 — Size-Split Metacal Selection-Response & Blending Calibration (Strictly Mock-Based)",
        fontsize=11.5, fontweight="bold",
    )
    out_path = FIG_DIR / "r1_w2_sizesplit_metacal_calibration.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    apply_style()
    plot_pillar1()
    plot_pillar2()


if __name__ == "__main__":
    main()
