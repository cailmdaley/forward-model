#!/usr/bin/env python3
"""Generate publication-grade figures for Curiosity Delta Burst 18:
  1. delta_burst18_bandpass_tomography.png
  2. delta_burst18_vis_and_seeing_scaling.png

Reads /project/6001537/cmurray/holiday_watershed/delta/burst18_desi_qso_forensics.json
(strictly stars & DESI DR1 quasars + Euclid DR1 MER/VIS ONLY, zero galaxy shear, zero Q1).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst18_desi_qso_forensics.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1 = FIG_DIR / "delta_burst18_bandpass_tomography.png"
FIG2 = FIG_DIR / "delta_burst18_vis_and_seeing_scaling.png"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def make_fig1_bandpass_tomography(data: dict) -> None:
    s1 = data["stage1_bandpass_tomography"]
    g = s1["z_fine_grid"]
    z_g = np.array(g["z"])
    lam_qso = np.array(g["lam_eff_qso_nm"])
    lam_cont = np.array(g["lam_eff_cont_nm"])
    lam_star = np.array(g["lam_eff_star_at_gr_nm"])
    dt_qso = np.array(g["dt_qso_total"]) * 1e3
    dt_cont = np.array(g["dt_cont_total"]) * 1e3
    dt_line = np.array(g["dt_line_jump"]) * 1e3

    rows_all = s1["z_bins_all_psf"]
    rows_br = s1["z_bins_bright_r_lt_20_psf"]
    lt_all = s1["line_tracking_tests"]["all_psf_z_ge_1p5"]
    lt_br = s1["line_tracking_tests"]["bright_r_lt_20_z_ge_1p5"]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 10.8), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.25, 1.05]})

    # Emission-line transit windows across MegaCam r (5600-7000 A)
    line_bands = [
        (1.00, 1.50, "Mg II", "#d95f02"),
        (1.93, 2.67, "C III]", "#7570b3"),
        (2.61, 3.52, "C IV", "#1b9e77"),
        (3.61, 4.45, "Lyα+IGM", "#e7298a"),
    ]
    for ax in axes:
        for zlo, zhi, lname, col in line_bands:
            ax.axvspan(zlo, zhi, color=col, alpha=0.075, lw=0)

    # Panel A: lambda_eff(z) in MegaCam r
    ax = axes[0]
    ax.plot(z_g, lam_qso, color="#1f77b4", lw=2.2, label="QSO composite SED (continuum + emission lines + IGM)")
    ax.plot(z_g, lam_cont, color="#1f77b4", lw=1.3, ls="--", alpha=0.75, label="QSO continuum only (EW = 0)")
    ax.plot(z_g, lam_star, color="#d62728", lw=1.6, ls=":", label="Smooth stellar SED at matched synthetic (g - r)")
    lam_ref = data["blue_end_star_calibration"]["lam_star_ref_nm"]
    ax.axhline(lam_ref, color="0.35", lw=1.0, ls="-.", label=f"Mean UNIONS PSF star ($\\lambda_{{\\rm eff}} = {lam_ref:.1f}$ nm)")
    for zlo, zhi, lname, col in line_bands:
        ax.text(0.5 * (zlo + zhi), 648.5, lname, ha="center", va="top", fontsize=9.0, fontweight="bold", color=col)
    ax.set_ylabel(r"MegaCam $r$ $\lambda_{\rm eff}(z)$ [nm]")
    ax.set_ylim(618, 651)
    ax.set_title("Curiosity Delta Burst 18 — MegaCam $r$ Emission-Line Bandpass Tomography Across 66,804 DESI DR1 Quasars", fontweight="bold")
    ax.legend(loc="lower left", ncol=2, framealpha=0.92)

    # Panel B: Observed vs Predicted dT/T(z)
    ax = axes[1]
    z_a = np.array([r["mean_z"] for r in rows_all])
    y_a = np.array([r["obs_dt_bfe_ctrl"] * 1e3 for r in rows_all])
    e_a = np.array([r["obs_dt_bfe_ctrl_se"] * 1e3 for r in rows_all])
    z_b = np.array([r["mean_z"] for r in rows_br])
    y_b = np.array([r["obs_dt_bfe_ctrl"] * 1e3 for r in rows_br])
    e_b = np.array([r["obs_dt_bfe_ctrl_se"] * 1e3 for r in rows_br])
    p_st_b = np.array([r["pred_star_pl"] * 1e3 for r in rows_br])

    ax.errorbar(z_a, y_a, yerr=e_a, fmt="o-", color="0.45", ms=4.2, lw=1.2, alpha=0.85, label="All DESI DR1 PSF QSOs (BFE-controlled)")
    ax.errorbar(z_b, y_b, yerr=e_b, fmt="s-", color="#08519c", ms=5.0, lw=1.6, label="Bright $r < 20$ DESI DR1 PSF QSOs")
    ax.plot(z_g, dt_qso, color="#e6550d", lw=2.3, label=r"Zero-free-param QSO SED prediction ($\alpha_{\rm eff} = -0.4293$)")
    ax.plot(z_b, p_st_b, color="#d62728", lw=1.5, ls=":", label=r"Smooth power-law star SED at matched $(g-r)$")
    # Euclid DR1 ultra-pure bright point
    vis_up = data["stage2_euclid_dr1_vis"]["qso_highz_ge_1p5_purity_cuts"]["ultra_pure_vis_pt_bright_lt_20"]
    ax.errorbar(
        [vis_up["mean_z"]],
        [vis_up["obs_dt_bfe_ctrl"] * 1e3],
        yerr=[vis_up["obs_dt_bfe_ctrl_se"] * 1e3],
        fmt="*",
        color="#2ca02c",
        ms=12,
        mec="k",
        mew=0.6,
        zorder=6,
        label=f"Euclid DR1 ultra-pure $r<20$ ($z\\geq 1.5$): $+{vis_up['obs_dt_bfe_ctrl']*1e3:.2f}\\pm{vis_up['obs_dt_bfe_ctrl_se']*1e3:.2f}\\times 10^{{-3}}$",
    )
    ax.set_ylabel(r"BFE-Controlled $\Delta(\delta T / T)$ [$\times 10^{-3}$]")
    ax.set_ylim(-2, 42)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel C: Detrended emission-line sawtooth tracking at z >= 1.5
    ax = axes[2]
    m_a = (z_a >= 1.5) & (z_a <= 3.6)
    m_b = (z_b >= 1.5) & (z_b <= 3.6)
    ya_det = (
        np.array([r["obs_dt_bfe_ctrl"] - r["pred_qso_cont"] for r in rows_all])[m_a]
        - (lt_all["c0_baseline_at_z2p2"] + lt_all["c1_z_slope"] * (z_a[m_a] - 2.2))
    ) * 1e3
    yb_det = (
        np.array([r["obs_dt_bfe_ctrl"] - r["pred_qso_cont"] for r in rows_br])[m_b]
        - (lt_br["c0_baseline_at_z2p2"] + lt_br["c1_z_slope"] * (z_b[m_b] - 2.2))
    ) * 1e3
    ax.axhline(0.0, color="0.4", lw=1.0)
    ax.plot(z_g, dt_line, color="#e6550d", lw=2.3, label=r"Predicted emission-line sawtooth $\Delta(\delta T/T)_{\rm line}(z)$ ($\gamma = 1$)")
    ax.errorbar(
        z_a[m_a], ya_det, yerr=e_a[m_a], fmt="o", color="0.35", ms=4.5, alpha=0.85,
        label=f"All PSF QSOs ($\\gamma_{{\\rm line}} = {lt_all['gamma_line_amplitude']:.2f} \\pm {lt_all['gamma_line_se']:.2f}$, {lt_all['gamma_line_amplitude']/lt_all['gamma_line_se']:.1f}$\\sigma$)",
    )
    ax.errorbar(
        z_b[m_b], yb_det, yerr=e_b[m_b], fmt="s", color="#08519c", ms=5.0,
        label=f"Bright $r<20$ QSOs ($\\gamma_{{\\rm line}} = {lt_br['gamma_line_amplitude']:.2f} \\pm {lt_br['gamma_line_se']:.2f}$, {lt_br['gamma_line_amplitude']/lt_br['gamma_line_se']:.1f}$\\sigma$)",
    )
    ax.annotate(
        f"C IV blue$-$red edge jump:\nAll: $+{lt_all['civ_blue_minus_red_obs']*1e3:.2f}\\pm{lt_all['civ_blue_minus_red_se']*1e3:.2f}\\times 10^{{-3}}$\n"
        f"Bright: $+{lt_br['civ_blue_minus_red_obs']*1e3:.2f}\\pm{lt_br['civ_blue_minus_red_se']*1e3:.2f}\\times 10^{{-3}}$\n"
        f"Pred: $+{lt_br['civ_blue_minus_red_pred_qso_sed']*1e3:.2f}\\times 10^{{-3}}$",
        xy=(2.78, 3.0),
        xytext=(1.55, -5.8),
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff7ec", "ec": "#e6550d", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#e6550d", "lw": 1.2},
    )
    ax.set_xlabel("DESI DR1 Spectroscopic Redshift $z$")
    ax.set_ylabel(r"Detrended Line Sawtooth [$\times 10^{-3}$]")
    ax.set_xlim(0.35, 4.35)
    ax.set_ylim(-6.8, 7.4)
    ax.legend(loc="upper left", framealpha=0.92)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG1}")


def make_fig2_vis_and_seeing(data: dict) -> None:
    vis = data["stage2_euclid_dr1_vis"]
    s3 = data["stage3_seeing_mag_variability"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4))

    # Panel A: Euclid DR1 VIS (0.1") morphology vs redshift compared to matched blue stars
    ax = axes[0, 0]
    z_keys = ["z_lt_1", "z_1_2", "z_2_3", "z_ge_3"]
    z_lbls = ["$z < 1$", "$1 \\leq z < 2$", "$2 \\leq z < 3$", "$z \\geq 3$"]
    fr_meds = [vis["qso_by_z"][k]["vis_flux_radius_med"] for k in z_keys]
    fr_gt_p90 = [vis["qso_by_z"][k]["frac_fr_gt_star_p90"] * 100.0 for k in z_keys]
    comp2 = [vis["qso_by_z"][k]["comp_frac_2p0as"] * 100.0 for k in z_keys]
    st_blue = vis["matched_stars_blue_gr_lt_0p6"]

    x = np.arange(len(z_keys))
    bars = ax.bar(x - 0.18, fr_gt_p90, width=0.35, color="#3182bd", label="VIS $R_{\\rm flux} >$ Star $P_{90}$ [%]")
    ax.bar(x + 0.18, comp2, width=0.35, color="#e6550d", label="Euclid DR1 $<2''$ companion [%]")
    ax.axhline(st_blue["frac_fr_gt_star_p90"] * 100.0, color="#3182bd", ls="--", lw=1.3, label=f"Matched blue stars $R_{{\\rm flux}}>P_{{90}}$ ({st_blue['frac_fr_gt_star_p90']*100:.1f}%)")
    ax.axhline(st_blue["comp_frac_2p0as"] * 100.0, color="#e6550d", ls=":", lw=1.3, label=f"Matched blue stars $<2''$ comp ({st_blue['comp_frac_2p0as']*100:.1f}%)")
    for xi, fm, fg in zip(x, fr_meds, fr_gt_p90):
        ax.text(xi - 0.18, max(fg, 4.5) + 1.8, f"med\n{fm:.3f}", ha="center", va="bottom", fontsize=8.2, color="#08519c")
    ax.set_xticks(x)
    ax.set_xticklabels(z_lbls)
    ax.set_ylabel("Fraction of DESI QSOs [%]")
    ax.set_ylim(0, 82)
    ax.set_title("A. Euclid DR1 VIS ($0.1''$) Morphology & $<2''$ Companions (ZERO Q1)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # Panel B: Waterfall closure of high-z (z >= 1.5) Euclid DR1 QSOs
    ax = axes[0, 1]
    cuts = [
        ("All DR1\n$z\\geq 1.5$", vis["qso_highz_ge_1p5_purity_cuts"]["all_matched"], "#6baed6"),
        ("PLP $>0.90$\n(Burst 14)", vis["qso_highz_ge_1p5_purity_cuts"]["plp_gt_0p90"], "#4292c6"),
        ("Ultra-pure\nVIS pt", vis["qso_highz_ge_1p5_purity_cuts"]["ultra_pure_vis_pt"], "#2171b5"),
        ("Ultra-pure\n$r<20$", vis["qso_highz_ge_1p5_purity_cuts"]["ultra_pure_vis_pt_bright_lt_20"], "#084594"),
        ("Matched\nblue stars", vis["matched_stars_mag_19_21p5_blue"], "#2ca02c"),
    ]
    xb = np.arange(len(cuts))
    vals = [c[1]["obs_dt_bfe_ctrl"] * 1e3 for c in cuts]
    errs = [c[1]["obs_dt_bfe_ctrl_se"] * 1e3 for c in cuts]
    cols = [c[2] for c in cuts]
    ax.bar(xb, vals, yerr=errs, capsize=4, color=cols, alpha=0.88, edgecolor="0.2", lw=0.7)
    p_qso_ref = vis["qso_highz_ge_1p5_purity_cuts"]["ultra_pure_vis_pt_bright_lt_20"]["pred_qso_sed"] * 1e3
    ax.axhline(p_qso_ref, color="#e6550d", lw=2.2, ls="--", label=f"QSO SED prediction ($\\alpha_{{\\rm eff}}=-0.4293$): $+{p_qso_ref:.2f}\\times 10^{{-3}}$")
    ax.axhline(6.72, color="#d62728", lw=1.4, ls=":", label="Burst 14 Pickles-star prediction: $+6.72\\times 10^{-3}$")
    for xi, v, e in zip(xb, vals, errs):
        ax.text(xi, v + e + 0.45, f"+{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in cuts], fontsize=8.8)
    ax.set_ylabel(r"Observed $\Delta(\delta T / T)_{\rm BFE-ctrl}$ [$\times 10^{-3}$]")
    ax.set_ylim(0, 21.5)
    ax.set_title("B. Closure of Euclid DR1 High-$z$ QSOs vs Matched Blue Stars", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    # Panel C: Decisive Seeing-Scaling Test (1/T_PSF vs constant dT/T)
    ax = axes[1, 0]
    for sk, col, mk, lbl in [
        ("high_z_faint_ge_20p5_emp_star_resid", "#d95f02", "o", "Faint $r\\geq 20.5$ ($z\\geq 1.5$)"),
        ("high_z_ge_1p5_qso_sed_resid", "#1b9e77", "s", "All PSF ($z\\geq 1.5$)"),
        ("high_z_bright_lt_20_qso_sed_resid", "#08519c", "^", "Bright $r<20$ ($z\\geq 1.5$)"),
    ]:
        sr = s3["seeing_scaling"][sk]
        qb = sr["quantiles_6bin"]
        inv_tp = np.array([1.0 / r["t_psf_mean"] for r in qb])
        yr = np.array([r["dt_rel_resid"] * 1e3 for r in qb])
        er = np.array([r["dt_rel_resid_se"] * 1e3 for r in qb])
        ax.errorbar(inv_tp, yr, yerr=er, fmt=mk, color=col, ms=5.8, capsize=3, label=lbl)
        # Overlay pure 1/T_PSF fit for faint sample
        if "faint" in sk:
            wf = sr["wls_fit"]
            xline = np.linspace(inv_tp.min() * 0.92, inv_tp.max() * 1.05, 50)
            ax.plot(
                xline,
                (wf["t_only_arcsec2"] * xline) * 1e3,
                color=col,
                ls="--",
                lw=1.8,
                label=f"Pure $1/T_{{\\rm PSF}}$ halo: $T_{{\\rm host}}={wf['t_only_arcsec2']*1e3:.2f}\\times 10^{{-3}}$ as$^2$ (FWHM {wf['fwhm_equiv_halo_only_arcsec']:.3f}'', $\\Delta\\chi^2={wf['delta_chi2_halo_vs_mult']:+.0f}$)",
            )
    ax.axhline(0.0, color="0.35", lw=1.0)
    ax.set_xlabel(r"Inverse Seeing $1 / T_{\rm PSF}$ [arcsec$^{-2}$]  (Poor $\leftarrow$ Seeing $\rightarrow$ Sharp)")
    ax.set_ylabel(r"Chromatic-Subtracted $\Delta(\delta T / T)_{\rm resid}$ [$\times 10^{-3}$]")
    ax.set_ylim(-2.5, 22.5)
    ax.set_title("C. Decisive Seeing-Scaling Test ($1/T_{\\rm PSF}$ Halo vs Constant)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.1, framealpha=0.92)

    # Panel D: Magnitude + 4th-moment kurtosis drho4 + Variability null check
    ax = axes[1, 1]
    ms = s3["mag_strat_high_z_ge_1p5"]
    mmag = np.array([r["mean_mag"] for r in ms])
    rq = np.array([r["resid_qso_sed"] * 1e3 for r in ms])
    eq = np.array([r["resid_qso_sed_se"] * 1e3 for r in ms])
    r4 = np.array([r["drho4_mean"] * 1e3 for r in ms])
    e4 = np.array([r["drho4_se"] * 1e3 for r in ms])

    ax.axhline(0.0, color="0.35", lw=1.0)
    ax.axhspan(-1.5, 1.5, color="#2ca02c", alpha=0.10, label=r"$\pm 0.15\%$ closure band")
    ax.errorbar(mmag, rq, yerr=eq, fmt="o-", color="#08519c", lw=2.0, ms=5.8, capsize=3, label=r"$\Delta(\delta T/T)$ minus QSO SED [$\times 10^{-3}$]")
    ax.errorbar(mmag, r4, yerr=e4, fmt="D--", color="#984ea3", lw=1.6, ms=5.2, capsize=3, label=r"4th-moment kurtosis $\delta\rho_4$ [$\times 10^{-3}$]")
    ax.set_xlabel("MegaCam $r$ Magnitude (High-$z$ $z \\geq 1.5$ DESI PSF QSOs)")
    ax.set_ylabel(r"Residual Size & Kurtosis [$\times 10^{-3}$]")
    ax.set_ylim(-4.5, 18.5)
    ax.set_title("D. AGN Luminosity Scaling, Wing Kurtosis $\\delta\\rho_4$, & Variability Null", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    # Compact variability summary callout
    vb = s3["variability_high_z_ge_1p5"]["epoch_sigma_mag_bins"]
    lb = s3["variability_high_z_ge_1p5"]["longterm_delta_r_bins"]
    ax.text(
        0.97,
        0.06,
        f"Variability null ($z\\geq 1.5$):\n"
        f"$\\sigma_{{\\rm mag}}<0.03$: $+{vb[0]['resid_emp_star']*1e3:.2f}\\pm{vb[0]['resid_emp_star_se']*1e3:.2f}\\times 10^{{-3}}$\n"
        f"$\\sigma_{{\\rm mag}}\\geq 0.20$: $+{vb[-1]['resid_emp_star']*1e3:.2f}\\pm{vb[-1]['resid_emp_star_se']*1e3:.2f}\\times 10^{{-3}}$\n"
        f"$|\\Delta r_{{\\rm long}}|<0.05$ vs $\\geq 0.35$: $+{lb[0]['resid_emp_star']*1e3:.2f}$ vs $+{lb[-1]['resid_emp_star']*1e3:.2f}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f7f7f7", "ec": "0.5", "alpha": 0.94},
    )

    fig.suptitle("Curiosity Delta Burst 18 — Euclid DR1 VIS ($0.1''$) Decomposition & Seeing/Luminosity Forensics", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG2}")


def main() -> None:
    _setup_style()
    with open(IN_JSON) as f:
        data = json.load(f)
    make_fig1_bandpass_tomography(data)
    make_fig2_vis_and_seeing(data)


if __name__ == "__main__":
    main()
