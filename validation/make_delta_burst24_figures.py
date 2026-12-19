#!/usr/bin/env python3
"""Curiosity Delta Burst 24: Generate 2 Publication-Grade Figures.

Figure 1: /project/6001537/cmurray/holiday_watershed/figures/delta_b24_detector_astrometry_forensics.png
  Detector-Frame MegaCam e2v 42-90 Astrometric Residuals:
  (A) 1D Lithographic Reticle Stitching Profiles along X (amp x=1024 & 512 px boundaries) & Y,
  (B) 1D Fourier Amplitude Spectrum vs 50 Null Shuffles (256, 512, 1024 px targets),
  (C) Circular Tree-Ring Radial Profile & 95% CL Upper Bound (CCD center & wafer candidates),
  (D) CCD Edge-Rolloff Electric Field Delta_n(d_edge) & Region Split (Inner vs Outer vs Ears).

Figure 2: /project/6001537/cmurray/holiday_watershed/figures/delta_b24_psf_crosscheck_and_shear_budget.png
  Cross-Check with 11.19M MegaCam PSF Moments & 5-Exposure Dithered Coadd Shear Budget:
  (A) 2D Detector-Frame Astrometric Pixel Shear gamma_pix1 vs 11.19M MegaCam PSF delta_e1,
  (B) 1D Detector-X PSF Moment Profile (Raw vs 40-CCD Static Template Subtracted),
  (C) 5-Exposure Dithered Coadd genshear vs metacal |Delta m| & |Delta c| (1x Empirical & 10x Stress) vs UNIONS Budgets,
  (D) 2-Point Angular Correlation |Delta xi_+(theta)| / xi_+(theta) & B-Mode (1-Exp vs 5-Exp Dither Cancellation).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_megacam_ccd_silicon_forensics.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_coadd_shear_budget.json")
MAPS_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_megacam_ccd_silicon_maps.npz")

FIG1_PATH = Path("/project/6001537/cmurray/holiday_watershed/figures/delta_b24_detector_astrometry_forensics.png")
FIG2_PATH = Path("/project/6001537/cmurray/holiday_watershed/figures/delta_b24_psf_crosscheck_and_shear_budget.png")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def make_figure1(s1: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=180)
    st = s1["stitching_hf"]
    tr = s1["treering_hf"]
    er = s1["edge_rolloff_hf"]
    er_pre = s1["edge_rolloff_prepoly"]
    meta = s1["metadata"]

    # Panel A: 1D Lithographic Reticle Stitching along X
    ax = axes[0, 0]
    xc = np.asarray(st["x_centers_px"])
    dx = np.asarray(st["dx_of_x_mpx"])
    dxe = np.asarray(st["dx_of_x_err_mpx"])
    dy = np.asarray(st["dy_of_x_mpx"])
    dye = np.asarray(st["dy_of_x_err_mpx"])

    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    for b in (512, 1024, 1536):
        ax.axvline(b, color="#d62728" if b == 1024 else "#999999", lw=1.2 if b == 1024 else 0.8, ls=":" if b != 1024 else "-.", alpha=0.8)
    ax.fill_between(xc, dx - dxe, dx + dxe, color="#1f77b4", alpha=0.22)
    ax.plot(xc, dx, color="#1f77b4", lw=1.4, label=r"$\Delta x(x)$ [mpx]")
    ax.fill_between(xc, dy - dye, dy + dye, color="#ff7f0e", alpha=0.20)
    ax.plot(xc, dy, color="#ff7f0e", lw=1.2, label=r"$\Delta y(x)$ [mpx]")
    step1024 = [s for s in st["steps_dx_at_x"] if s["boundary"] == 1024.0][0]
    ax.text(
        0.03,
        0.95,
        f"Amp boundary x=1024:\n$\\Delta x$ step = {step1024['step_mpx']:+.2f} ± {step1024['err_mpx']:.2f} mpx ({step1024['snr']:+.1f}$\\sigma$)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel("Active CCD X [pixels] (32 px overscan removed)")
    ax.set_ylabel("High-frequency astrometric residual [millipixels]")
    ax.set_title("A. Lithographic Stitching & Amp-Boundary Profile (40-CCD Stack)")
    ax.legend(loc="lower right", frameon=True)

    # Panel B: 1D Fourier Amplitude Spectrum along X vs 50 Null Shuffles
    ax = axes[0, 1]
    fx = s1["stitching_hf"]["fourier_dx_x"]
    fy = s1["stitching_hf"]["fourier_dy_y"]
    freqs_x = np.asarray(fx["freqs_inv_px"])
    amp_x = np.asarray(fx["amp_mpx"])
    p95_x = np.asarray(fx["null_p95_mpx"])
    med_x = np.asarray(fx["null_median_mpx"])
    ok_f = freqs_x > 0
    per_x = 1.0 / freqs_x[ok_f]
    ax.plot(per_x, amp_x[ok_f], color="#1f77b4", lw=1.5, label=r"Observed $|\widehat{\Delta x}(k_x)|$")
    ax.plot(per_x, med_x[ok_f], color="#555555", lw=1.0, ls="--", label="Null shuffle median (N=50)")
    ax.fill_between(per_x, 0.0, p95_x[ok_f], color="#888888", alpha=0.22, label="Null shuffle 95% band")
    for per in (256, 512, 1024):
        ax.axvline(per, color="#d62728", lw=0.9, ls=":", alpha=0.75)
        ax.text(per * 1.03, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else 1.0, f"{per} px", fontsize=8, color="#d62728", rotation=90, va="top")
    ax.set_xscale("log")
    ax.set_xlim(32, 2200)
    t512 = fx["targets"].get("period_512px", {})
    t1024 = fx["targets"].get("period_1024px", {})
    ax.text(
        0.03,
        0.95,
        f"512 px: {t512.get('amp_mpx', np.nan):.2f} mpx (95% UL < {t512.get('upper_limit_95_mpx', np.nan):.2f} mpx)\n"
        f"1024 px: {t1024.get('amp_mpx', np.nan):.2f} mpx (95% UL < {t1024.get('upper_limit_95_mpx', np.nan):.2f} mpx)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel("Spatial wavelength $\\lambda_x$ [pixels]")
    ax.set_ylabel("Sinusoidal Fourier amplitude [millipixels]")
    ax.set_title("B. 1D Fourier Reticle-Ripple Spectrum vs Null Shuffles")
    ax.legend(loc="upper right", frameon=True)

    # Panel C: Circular Tree-Ring Radial Profile & 95% CL Upper Bound
    ax = axes[1, 0]
    cen = tr["centers"]["ccd_center"]
    wsw = tr["centers"]["wafer_sw"]
    rc = np.asarray(cen["r_centers_px"])
    dr = np.asarray(cen["dr_mpx"])
    dre = np.asarray(cen["dr_err_mpx"])
    dt = np.asarray(cen["dt_mpx"])
    dte = np.asarray(cen["dt_err_mpx"])
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.fill_between(rc, dr - dre, dr + dre, color="#2ca02c", alpha=0.22)
    ax.plot(rc, dr, color="#2ca02c", lw=1.5, label=r"Radial $\Delta r(r)$ (CCD center)")
    ax.fill_between(rc, dt - dte, dt + dte, color="#9467bd", alpha=0.16)
    ax.plot(rc, dt, color="#9467bd", lw=1.1, ls="--", label=r"Tangential $\Delta t(r)$ (null control)")
    ax.text(
        0.03,
        0.95,
        f"CCD-center tree-ring 95% UL: < {cen['tree_ring_ul95_mpx']:.2f} mpx\n"
        f"Off-chip wafer SW 95% UL: < {wsw['tree_ring_ul95_mpx']:.2f} mpx\n"
        f"(DECam tree rings: ~50–150 mpx)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel("Radius from CCD center $r$ [pixels]")
    ax.set_ylabel("Radial / tangential displacement [millipixels]")
    ax.set_title("C. Circular Tree-Ring Silicon Impurity Harmonics")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: CCD Edge-Rolloff Electric Field (Stacked + Inner/Outer/Ears split)
    ax = axes[1, 1]
    dc = np.asarray(er["d_centers_px"])
    dn_hf = np.asarray(er["stacked"]["dn_mpx"])
    dne_hf = np.asarray(er["stacked"]["dn_err_mpx"])
    dn_pre = np.asarray(er_pre["stacked"]["dn_mpx"])
    dne_pre = np.asarray(er_pre["stacked"]["dn_err_mpx"])
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.axvline(100.0, color="#888888", lw=0.9, ls=":")
    ax.errorbar(dc, dn_hf, yerr=dne_hf, fmt="o-", color="#d62728", lw=1.6, ms=4.5, capsize=2.5, label="All 40 CCDs (deg-3 poly sub)")
    ax.errorbar(dc + 2.5, dn_pre, yerr=dne_pre, fmt="s--", color="#1f77b4", lw=1.1, ms=3.8, alpha=0.75, capsize=2.0, label="All 40 CCDs (pre-poly, DCR sub)")
    for reg_k, col_r, mk in (("inner", "#2ca02c", "^"), ("outer", "#ff7f0e", "v"), ("ears", "#9467bd", "d")):
        rg = er["by_region"].get(reg_k, {})
        if "dn_mpx" in rg:
            ax.plot(dc, rg["dn_mpx"], marker=mk, ms=3.5, lw=0.9, alpha=0.7, color=col_r, label=f"{reg_k.capitalize()} CCDs")
    ef = er["stacked"]["exp_fit"]
    ax.text(
        0.35,
        0.95,
        f"Exp fit: $A = {ef.get('amp_mpx', np.nan):+.1f} \\pm {ef.get('amp_err_mpx', np.nan):.1f}$ mpx\n"
        f"$L = {ef.get('length_px', np.nan):.1f} \\pm {ef.get('length_err_px', np.nan):.1f}$ px",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel("Distance to nearest CCD edge $d_{\\rm edge}$ [pixels]")
    ax.set_ylabel("Outward normal displacement $\\Delta_n$ [millipixels]")
    ax.set_title("D. CCD Edge-Rolloff Electric Field & Focal-Plane Region Split")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle(
        f"MegaCam e2v 42-90 CCD Silicon Astrometric Forensics via Euclid DR1 VIS "
        f"({meta['n_dr1_megacam_matches_clean']:,} matched star-exposures, 40 CCDs, ZERO Q1)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    FIG1_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=180)
    plt.close(fig)


def make_figure2(s1: dict, s2: dict, maps: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=180)
    meta = s1["metadata"]

    # Panel A: 2D Pixel-Distortion Shear gamma_pix1 vs 11.19M MegaCam PSF delta_e1
    ax = axes[0, 0]
    g1_map = np.asarray(maps["gamma1_hf"]) * 1e4  # units of 10^-4
    de1_map = np.asarray(maps["psf_2d_means"][0]) * 1e4
    de1_tpl = np.asarray(maps["psf_2d_means"][3]) * 1e4
    ok = np.isfinite(g1_map) & np.isfinite(de1_map)
    ax.scatter(g1_map[ok], de1_map[ok], s=10, alpha=0.35, color="#1f77b4", label=r"Raw PSF $\delta e_1$ vs $\gamma_{{\rm pix},1}$")
    ax.scatter(g1_map[ok], de1_tpl[ok], s=10, alpha=0.35, color="#2ca02c", label=r"Static-tpl-sub $\delta e_1$ vs $\gamma_{{\rm pix},1}$")
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.axvline(0.0, color="#666666", lw=0.8, ls="--")
    cc_raw = s1["cross_checks"]["gamma1_vs_de1_raw"]
    cc_tpl = s1["cross_checks"]["gamma1_vs_de1_tplsub"]
    cc_ph = s1["cross_checks"]["kappa_vs_dm_phot"]
    ax.text(
        0.03,
        0.95,
        f"$\\gamma_{{\\mathrm{{pix}},1}}$ vs $\\delta e_1$ (raw): $r={cc_raw['r']:+.3f}$ ($p={cc_raw['p_two_sided']:.2f}$)\n"
        f"$\\gamma_{{\\mathrm{{pix}},1}}$ vs $\\delta e_1$ (tpl-sub): $r={cc_tpl['r']:+.3f}$ ($p={cc_tpl['p_two_sided']:.2f}$)\n"
        f"$\\kappa_{{\\mathrm{{pix}}}}$ vs $\\delta m_{{\\mathrm{{phot}}}}$: $r={cc_ph['r']:+.3f}$ ($p={cc_ph['p_two_sided']:.2f}$)",
        transform=ax.transAxes,
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel(r"Astrometric pixel shear $\gamma_{{\rm pix},1}$ [$\times 10^{-4}$]")
    ax.set_ylabel(r"11.19M MegaCam PSF $\delta e_1$ [$\times 10^{-4}$]")
    ax.set_title("A. 2D Cross-Check: Pixel Shear vs 11.19M PSF Moments")
    ax.legend(loc="lower right", frameon=True)

    # Panel B: 1D Detector-X PSF Moment Profile (Raw vs Static Template Subtracted)
    ax = axes[0, 1]
    p1d = s1["psf_moments_1d"]
    xc = np.asarray(p1d["x_centers_px"])
    xm = np.asarray(p1d["x_mean"])
    xe = np.asarray(p1d["x_err"])
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.axvline(1024.0, color="#d62728", lw=1.0, ls="-.", alpha=0.75)
    ax.fill_between(xc, (xm[0] - xe[0]) * 1e4, (xm[0] + xe[0]) * 1e4, color="#1f77b4", alpha=0.22)
    ax.plot(xc, xm[0] * 1e4, color="#1f77b4", lw=1.4, label=r"Raw $\delta e_1(x)$ (PSFEx)")
    ax.fill_between(xc, (xm[3] - xe[3]) * 1e4, (xm[3] + xe[3]) * 1e4, color="#2ca02c", alpha=0.22)
    ax.plot(xc, xm[3] * 1e4, color="#2ca02c", lw=1.4, label=r"After 40-CCD static template")
    ax.plot(xc, xm[2] * 1e3, color="#ff7f0e", lw=1.1, ls=":", label=r"Raw $\delta T/T$ [$\times 10^{-3}$]")
    ax.plot(xc, xm[5] * 1e3, color="#9467bd", lw=1.1, ls="--", label=r"Static-tpl-sub $\delta T/T$ [$\times 10^{-3}$]")
    abs_e1 = s1["static_template_absorption"]["de1"]["var_absorbed_frac_vs_raw"] * 100.0
    abs_dt = s1["static_template_absorption"]["dt_rel"]["var_absorbed_frac_vs_raw"] * 100.0
    ax.text(
        0.03,
        0.95,
        f"Static template 2D variance absorbed:\n$\\delta e_1$: {abs_e1:.1f}%, $\\delta T/T$: {abs_dt:.1f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel("Active CCD X [pixels]")
    ax.set_ylabel(r"PSF residual $\delta e_1$ [$\times 10^{-4}$] / $\delta T/T$ [$\times 10^{-3}$]")
    ax.set_title("B. 11.19M PSF Moments Along X & Static-Template Absorption")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel C: 5-Exposure Dithered Coadd Shear Budget (genshear & metacal, 1x & 10x stress)
    ax = axes[1, 0]
    cm = s2["coadd_mock_denoised_signal"]
    d1 = cm["deltas"]["empirical_1x"]
    d10 = cm["deltas"]["stress_10x"]
    labels = [
        "genshear\n$|\\Delta m|$ (1x)",
        "metacal\n$|\\Delta m|$ (1x)",
        "genshear\n$|\\Delta m|$ (10x)",
        "metacal\n$|\\Delta m|$ (10x)",
        "genshear\n$|\\Delta c|$ (1x)",
        "metacal\n$|\\Delta c|$ (1x)",
        "genshear\n$|\\Delta c|$ (10x)",
        "metacal\n$|\\Delta c|$ (10x)",
    ]
    # Normalize each bar to its UNIONS budget (0.3% for |Delta m|, 3e-4 for |Delta c|)
    vals = [
        abs(d1["genshear_dm"]) / 3e-3,
        abs(d1["metacal_dm"]) / 3e-3,
        abs(d10["genshear_dm"]) / 3e-3,
        abs(d10["metacal_dm"]) / 3e-3,
        max(abs(d1["genshear_dc1"]), abs(d1["genshear_dc2"])) / 3e-4,
        max(abs(d1["metacal_dc1"]), abs(d1["metacal_dc2"])) / 3e-4,
        max(abs(d10["genshear_dc1"]), abs(d10["genshear_dc2"])) / 3e-4,
        max(abs(d10["metacal_dc1"]), abs(d10["metacal_dc2"])) / 3e-4,
    ]
    errs = [
        d1["genshear_dm_err"] / 3e-3,
        d1["metacal_dm_err"] / 3e-3,
        d10["genshear_dm_err"] / 3e-3,
        d10["metacal_dm_err"] / 3e-3,
        max(d1["genshear_dc1_err"], d1["genshear_dc2_err"]) / 3e-4,
        max(d1["metacal_dc1_err"], d1["metacal_dc2_err"]) / 3e-4,
        max(d10["genshear_dc1_err"], d10["genshear_dc2_err"]) / 3e-4,
        max(d10["metacal_dc1_err"], d10["metacal_dc2_err"]) / 3e-4,
    ]
    colors = ["#1f77b4", "#2ca02c", "#aec7e8", "#98df8a", "#d62728", "#ff7f0e", "#ff9896", "#ffbb78"]
    xpos = np.arange(len(labels))
    vals_plot = [max(v, 2e-4) for v in vals]
    ax.bar(xpos, vals_plot, color=colors, edgecolor="#333333", lw=0.7)
    ax.errorbar(xpos, vals_plot, yerr=errs, fmt="none", ecolor="#222222", lw=1.0, capsize=2.5)
    ax.axhline(1.0, color="#d62728", lw=1.5, ls="--", label="UNIONS budget (1.0x: $|\\Delta m|=0.3\\%$, $|\\Delta c|=3\\times 10^{-4}$)")
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 3.0)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Fraction of UNIONS shear budget (log scale)")
    ax.set_title("C. 5-Exp Dithered Coadd Shear Budget (1x Empirical & 10x Stress)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel D: 2-Point Angular Correlation |Delta xi_+| / xi_+ (1-Exp vs 5-Exp Dithered)
    ax = axes[1, 1]
    tp = s2["twopt_denoised_signal"]
    tp_raw = s2["twopt_raw_map"]
    th = np.asarray(tp["gg_5exp"]["theta_arcmin"])
    r1 = np.abs(np.asarray(tp["gg_1exp"]["dxi_plus_over_xip_ref"])) * 100.0
    r5 = np.abs(np.asarray(tp["gg_5exp"]["dxi_plus_over_xip_ref"])) * 100.0
    r5_raw = np.abs(np.asarray(tp_raw["gg_5exp"]["dxi_plus_over_xip_ref"])) * 100.0
    ax.plot(th, np.maximum(r1, 1e-8), "o-", color="#ff7f0e", lw=1.5, label="1-exposure (signal RMS)")
    ax.plot(th, np.maximum(r5, 1e-8), "s-", color="#1f77b4", lw=1.7, label="5-exp dithered coadd (signal RMS)")
    ax.plot(th, np.maximum(r5_raw, 1e-8), "^--", color="#9467bd", lw=1.2, alpha=0.8, label="5-exp dithered (raw map conservative UL)")
    ax.axhline(0.30, color="#d62728", lw=1.4, ls="--", label="UNIONS 0.30% $\\Delta\\xi_+/\\xi_+$ budget")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2.5, 130.0)
    ax.set_ylim(1e-8, 2.0)
    eb5 = tp["eb_5exp"]
    ax.text(
        0.03,
        0.05,
        f"5-exp B-mode RMS: $\\sigma_B = {eb5['rms_B']:.2e}$ (B-frac = {eb5['b_fraction']*100:.0f}%)\n"
        f"Max $|\\Delta\\xi_+/\\xi_+|$ (5-exp): {tp['gg_5exp']['max_abs_dxi_plus_over_xip']*100:.2e}%",
        transform=ax.transAxes,
        va="bottom",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#cccccc"),
    )
    ax.set_xlabel("Angular separation $\\theta$ [arcmin]")
    ax.set_ylabel(r"$|\Delta \xi_+(\theta)| / \xi_+^{\rm fid}(\theta)$ [%]")
    ax.set_title("D. 2-Point Shear Impact & 5-Exposure Dither Cancellation")
    ax.legend(loc="center right", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"MegaCam CCD Silicon Distortion: 11.19M PSF Cross-Check & 5-Exp Dithered Coadd Shear Budget",
        fontsize=11.8,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    FIG2_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2_PATH, dpi=180)
    plt.close(fig)


def main() -> None:
    _style()
    s1 = json.loads(STAGE1_JSON.read_text())
    s2 = json.loads(STAGE2_JSON.read_text())
    maps = dict(np.load(MAPS_NPZ))
    make_figure1(s1)
    make_figure2(s1, s2, maps)
    print(f"Saved {FIG1_PATH} and {FIG2_PATH}")


if __name__ == "__main__":
    main()
