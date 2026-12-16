#!/usr/bin/env python3
"""Generate publication-grade figures for Curiosity Delta Burst 14:
  1. delta_burst14_40ccd_focalplane_chromatic_map.png
  2. delta_burst14_desi_qso_verification.png
  3. delta_burst14_focalplane_shear_impact.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

S1_JSON = DELTA_DIR / "burst14_40ccd_chromatic_optics.json"
S2_JSON = DELTA_DIR / "burst14_desi_qso_verification.json"
S3_JSON = DELTA_DIR / "burst14_focalplane_shear_impact.json"


def _draw_40ccd_mosaic(
    ax: plt.Axes,
    per_ccd: list[dict],
    values: np.ndarray,
    *,
    cmap: str = "coolwarm",
    vmin: float | None = None,
    vmax: float | None = None,
    cbar_label: str = "",
    title: str = "",
    fmt: str = "{:.1f}",
) -> None:
    vals = np.asarray(values, dtype=np.float64)
    if vmin is None:
        vmin = float(np.nanpercentile(vals, 5))
    if vmax is None:
        vmax = float(np.nanpercentile(vals, 95))
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap)

    w_ccd, h_ccd = 0.90, 1.90
    for c in per_ccd:
        cid = int(c["ccd_nb"])
        row = int(c["row"])
        col = int(c["col"])
        val = float(vals[cid])
        x0 = col - 0.5 * w_ccd
        y0 = row * 2.10 - 0.5 * h_ccd
        color = cm(norm(val))
        edge = "#111111" if cid < 36 else "#1f77b4"
        lw = 1.0 if cid < 36 else 1.8
        rect = patches.Rectangle((x0, y0), w_ccd, h_ccd, facecolor=color, edgecolor=edge, linewidth=lw)
        ax.add_patch(rect)
        # Choose legible text color based on luminance
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        tc = "white" if lum < 0.48 else "black"
        ax.text(
            col,
            row * 2.10 + 0.30,
            f"{cid}",
            ha="center",
            va="center",
            fontsize=6.5,
            color=tc,
            fontweight="bold",
        )
        ax.text(
            col,
            row * 2.10 - 0.32,
            fmt.format(val),
            ha="center",
            va="center",
            fontsize=6.2,
            color=tc,
        )

    ax.set_xlim(-1.7, 9.7)
    ax.set_ylim(-1.3, 7.6)
    ax.set_aspect("equal")
    ax.set_xticks(range(-1, 10))
    ax.set_xticklabels(["Ear", "0", "1", "2", "3", "4", "5", "6", "7", "8", "Ear"], fontsize=8)
    ax.set_yticks([0.0, 2.1, 4.2, 6.3])
    ax.set_yticklabels(["Row 0\n(Outer)", "Row 1\n(Inner)", "Row 2\n(Inner)", "Row 3\n(Outer)"], fontsize=8)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=8.5)
    cb.ax.tick_params(labelsize=8)


def make_fig1_40ccd(s1: dict) -> None:
    per_ccd = s1["per_ccd"]
    dt_sl = np.array([1e3 * c["fwl_slopes"]["dt_rel"]["slope"] for c in per_ccd])
    t_psf = np.array([c["means"]["t_psf"][0] for c in per_ccd])
    t_psf_pct = 100.0 * (t_psf - np.mean(t_psf)) / np.mean(t_psf)

    fig = plt.figure(figsize=(18.5, 5.9), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.05], wspace=0.42)

    # Panel A: 40-CCD chromatic slope map
    ax1 = fig.add_subplot(gs[0, 0])
    med_sl = float(np.median(dt_sl))
    span_sl = max(1.5, float(np.max(np.abs(dt_sl - med_sl))) * 1.05)
    _draw_40ccd_mosaic(
        ax1,
        per_ccd,
        dt_sl,
        cmap="RdBu_r",
        vmin=med_sl - span_sl,
        vmax=med_sl + span_sl,
        cbar_label=r"FWL $\mathrm{d}(\delta T/T)/\mathrm{d}(g-r)$ [$10^{-3}$/mag]",
        title="A. 40-CCD Chromatic PSF Slope",
        fmt="{:.1f}",
    )

    # Panel B: 40-CCD isotropic PSF size step map (delta T_PSF / <T_PSF> in %)
    ax2 = fig.add_subplot(gs[0, 1])
    span_t = max(2.0, float(np.max(np.abs(t_psf_pct))) * 1.05)
    _draw_40ccd_mosaic(
        ax2,
        per_ccd,
        t_psf_pct,
        cmap="PuOr_r",
        vmin=-span_t,
        vmax=span_t,
        cbar_label=r"$\Delta \langle T_{\rm PSF}\rangle / \langle T_{\rm PSF}\rangle$ [%]",
        title="B. 40-CCD Isotropic PSF Size Step",
        fmt="{:+.1f}%",
    )

    # Panel C: Radial profile of chromatic size slope + tangential chromatic ellipticity
    ax3 = fig.add_subplot(gs[0, 2])
    rp = s1["radial_profile"]
    r_mid = np.array([p["r_mid_deg"] for p in rp])
    sl_r = np.array([1e3 * p["fwl_slopes"]["dt_rel"]["slope"] for p in rp])
    se_r = np.array([1e3 * p["fwl_slopes"]["dt_rel"]["se"] for p in rp])
    dgt_r = np.array([1e3 * p["fwl_slopes"]["dg_t"]["slope"] for p in rp])
    dgt_se = np.array([1e3 * p["fwl_slopes"]["dg_t"]["se"] for p in rp])

    ax3.errorbar(r_mid, sl_r, yerr=se_r, fmt="o-", color="#1b4f72", lw=1.8, ms=5.5, capsize=3, label=r"Radial $\mathrm{d}(\delta T/T)/\mathrm{d}(g-r)$")
    mc = s1["model_comparison_dt_slope"]
    r_grid = np.linspace(0.0, 0.72, 100)
    ax3.axhline(1e3 * mc["uniform_slope"], color="#555555", ls="--", lw=1.2, label=f"Uniform ({1e3*mc['uniform_slope']:.2f})")
    ax3.plot(
        r_grid,
        1e3 * (mc["radial_quad_c0"] + mc["radial_quad_c2_per_deg2"] * r_grid**2),
        color="#c0392b",
        ls="-.",
        lw=1.5,
        label=rf"Radial $c_0 + c_2 r^2$ ($\Delta\chi^2={mc['uniform_chi2']-mc['radial_quad_chi2']:.1f}$)",
    )
    if "tilt_2d_chi2" in mc:
        ax3.text(
            0.04,
            0.06,
            f"2D Tilt ($c_x={1e3*mc['tilt_2d_cx_per_deg']:+.2f}$, $c_y={1e3*mc['tilt_2d_cy_per_deg']:+.2f}$)\n"
            f"$\\Delta\\chi^2={mc['uniform_chi2']-mc['tilt_2d_chi2']:.0f}$ ($>23\\sigma$), $\\sigma_{{\\rm chip}}={1e3*mc['tilt_2d_resid_chip_scatter']:.2f}\\times10^{{-3}}$",
            transform=ax3.transAxes,
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7", edgecolor="#b7950b", alpha=0.92),
        )
    ax3.set_xlabel(r"Focal-Plane Radius $r_{\rm fp}$ [deg]", fontsize=9.5)
    ax3.set_ylabel(r"Chromatic Size Slope [$10^{-3}$ / mag]", fontsize=9.5, color="#1b4f72")
    ax3.tick_params(axis="y", labelcolor="#1b4f72", labelsize=8.5)
    ax3.tick_params(axis="x", labelsize=8.5)
    ax3.grid(alpha=0.25)

    ax3b = ax3.twinx()
    ax3b.errorbar(r_mid + 0.008, dgt_r, yerr=dgt_se, fmt="s--", color="#d35400", lw=1.3, ms=4.5, capsize=2.5, label=r"$\mathrm{d}(\delta g_t)/\mathrm{d}(g-r)$")
    ax3b.axhline(0.0, color="#d35400", ls=":", lw=0.8, alpha=0.6)
    ax3b.set_ylabel(r"Tangential Chromatic $\mathrm{d}(\delta g_t)/\mathrm{d}(g-r)$ [$10^{-3}$ / mag]", fontsize=9.0, color="#d35400")
    ax3b.tick_params(axis="y", labelcolor="#d35400", labelsize=8.5)

    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right", framealpha=0.92)
    ax3.set_title("C. Radial Chromatic Slope & Tangential Ellipticity", fontsize=10.5, fontweight="bold", pad=8)

    n_obs = s1["meta"]["n_clean_star_exposures"]
    fig.suptitle(
        f"CFHT MegaCam 40-CCD Focal-Plane Chromatic Optics & Outer-Row PSF Steps ({n_obs/1e6:.1f}M Star-Exposures, FWL Mag-Controlled)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    out = FIG_DIR / "delta_burst14_40ccd_focalplane_chromatic_map.png"
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_qso(s2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=180)

    # Panel A: High-z DESI QSOs vs (g-r) color + zero-free-parameter predictions
    gb = [b for b in s2["gr_bins_highz_psf_morph"] if b.get("n_obs", 0) >= 20]
    gr_m = np.array([b["mean_gr"] for b in gb])
    obs_m = np.array([1e3 * b["obs_dt_bfe_ctrl"] for b in gb])
    obs_se = np.array([1e3 * b["obs_dt_bfe_ctrl_se"] for b in gb])
    pred_emp = np.array([1e3 * b["pred_emp_alpha"] for b in gb])
    pred_kol = np.array([1e3 * b["pred_kolm"] for b in gb])

    ax1.errorbar(gr_m, obs_m, yerr=obs_se, fmt="o", color="#1b4f72", ms=6.5, lw=1.8, capsize=3.5, label=r"DESI DR1 QSOs ($z \geq 1.2$, PSF, BFE-ctrl)")
    ax1.plot(gr_m, pred_emp, "-", color="#c0392b", lw=2.2, label=r"Zero-free-param pred: $\alpha_{\rm eff} = -0.4293$ (Burst 12)")
    ax1.plot(gr_m, pred_kol, "--", color="#27ae60", lw=1.8, label=r"Zero-free-param pred: Kolmogorov $\alpha = -0.20$ + DCR")

    # Overlay Bright r<20 high-z QSOs and Euclid DR1 pure point-source high-z QSOs (ZERO Q1)
    br_q = s2.get("subsets", {}).get("high_z_ge_1p5_psf_bright_lt_20", {})
    if br_q.get("n_obs", 0) >= 20:
        ax1.errorbar(
            [br_q["mean_gr"]],
            [1e3 * br_q["obs_dt_bfe_ctrl"]],
            yerr=[1e3 * br_q["obs_dt_bfe_ctrl_se"]],
            fmt="s",
            color="#e67e22",
            ms=7.0,
            capsize=4,
            zorder=5,
            label=rf"Bright $r<20$ QSOs ($z \geq 1.5$, $n={br_q['n_obj']:,}$)",
        )
    dr1_q = s2.get("euclid_dr1_north_h225_qso_purity", {}).get("dr1_pure_point_high_z_ge_1p5", {})
    if dr1_q.get("n_obs", 0) >= 10:
        ax1.errorbar(
            [dr1_q["mean_gr"]],
            [1e3 * dr1_q["obs_dt_bfe_ctrl"]],
            yerr=[1e3 * dr1_q["obs_dt_bfe_ctrl_se"]],
            fmt="D",
            color="#8e44ad",
            ms=7.5,
            capsize=4,
            zorder=6,
            label=rf"Euclid DR1-pure QSOs ($z \geq 1.5$, $n={dr1_q['n_obj']}$)",
        )

    ax1.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax1.set_ylim(-5.5, 26.5)
    ax1.set_xlabel(r"Quasar Color $(g-r)$ [mag]", fontsize=10)
    ax1.set_ylabel(r"MegaCam PSF Size Residual $\delta T / T$ [$10^{-3}$]", fontsize=10)
    ax1.set_title("A. High-$z$ DESI DR1 Quasars vs Zero-Free-Parameter Predictions", fontsize=10.5, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.0, loc="lower left", framealpha=0.94)

    # Panel B: Redshift evolution dT/T(z) from z=0.1 to z=3.6
    zb = [b for b in s2["z_bins_psf_morph"] if b.get("n_obs", 0) >= 20]
    z_m = np.array([b["mean_z"] for b in zb])
    z_obs = np.array([1e3 * b["obs_dt_bfe_ctrl"] for b in zb])
    z_se = np.array([1e3 * b["obs_dt_bfe_ctrl_se"] for b in zb])
    z_emp = np.array([1e3 * b["pred_emp_alpha"] for b in zb])
    z_kol = np.array([1e3 * b["pred_kolm"] for b in zb])

    ax2.axvspan(0.0, 0.8, color="#f9e79f", alpha=0.35, label="Low-$z$ host-galaxy regime ($z < 0.8$)")
    ax2.errorbar(z_m, z_obs, yerr=z_se, fmt="o-", color="#1b4f72", ms=6.0, lw=1.6, capsize=3, label="Observed DESI QSOs (PSF, BFE-ctrl)")
    ax2.plot(z_m, z_emp, "s-", color="#c0392b", ms=5.0, lw=1.9, label=r"Predicted $\alpha_{\rm eff} = -0.4293$ (zero free params)")
    ax2.plot(z_m, z_kol, "^--", color="#27ae60", ms=4.8, lw=1.5, label=r"Predicted Kolmogorov $\alpha = -0.20$")
    ax2.axhline(10.0, color="#7f8c8d", ls=":", lw=1.1, label="Classic '+1% high-$z$ QSO excess' benchmark")
    ax2.set_xlabel(r"Spectroscopic Redshift $z_{\rm DESI}$", fontsize=10)
    ax2.set_ylabel(r"MegaCam PSF Size Residual $\delta T / T$ [$10^{-3}$]", fontsize=10)
    ax2.set_title("B. Resolving the '+1% High-$z$ Quasar Size Excess' Across Redshift", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    n_q = s2["meta"]["n_clean_obj"]
    n_obs = s2["meta"]["n_clean_obs"]
    fig.suptitle(
        f"Independent DESI DR1 Quasar Verification of Empirical MegaCam Chromatic PSF ({n_q:,} Unique QSOs, {n_obs:,} Exposures)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    out = FIG_DIR / "delta_burst14_desi_qso_verification.png"
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_shear_impact(s3: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=180)
    bins = ["S1", "S2", "S3", "S4"]
    colors = ["#2980b9", "#27ae60", "#c0392b", "#8e44ad"]
    ccds = np.arange(40)

    # Panel A: Per-CCD residual multiplicative bias dm_resid(CCD) under uniform 2-color correction
    ax1.axhspan(-1.5, 1.5, color="#d4efdf", alpha=0.45, label=r"Target $< 0.15\%$ ($1.5 \times 10^{-3}$)")
    ax1.axhline(3.0, color="#c0392b", ls="--", lw=1.1, label=r"UNIONS $0.30\%$ shear budget")
    ax1.axhline(-3.0, color="#c0392b", ls="--", lw=1.1)
    ax1.axhline(0.0, color="#444444", ls=":", lw=0.9)
    for bname, col in zip(bins, colors):
        dm_ccd = 1e3 * np.array(s3["bins"][bname]["per_ccd_dm_uniform_all"])
        ax1.plot(ccds, dm_ccd, "o-", color=col, ms=3.8, lw=1.3, alpha=0.9, label=f"{bname} (uniform 2-color)")
    ax1.axvline(8.5, color="#888888", ls=":", lw=0.8)
    ax1.axvline(26.5, color="#888888", ls=":", lw=0.8)
    ax1.axvline(35.5, color="#1f77b4", ls="--", lw=1.0)
    ax1.text(4.0, 2.55, "Row 0\n(Outer)", ha="center", fontsize=7.5, color="#555555")
    ax1.text(17.5, 2.55, "Rows 1-2\n(Inner)", ha="center", fontsize=7.5, color="#555555")
    ax1.text(31.0, 2.55, "Row 3\n(Outer)", ha="center", fontsize=7.5, color="#555555")
    ax1.text(37.5, 2.55, "Ears", ha="center", fontsize=7.5, color="#1f77b4")
    ax1.set_xlabel("MegaCam CCD Number (0–39)", fontsize=10)
    ax1.set_ylabel(r"Per-CCD Residual $\Delta m_{\rm chrom}$ [$10^{-3}$]", fontsize=10)
    ax1.set_title("A. Per-CCD Residual Shear Bias Under Uniform 2-Color Correction", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(-3.4, 3.4)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8, loc="lower left", ncol=2, framealpha=0.92)

    # Panel B: 2D Footprint max |Delta C_ell / C_ell| across S1-S4
    x = np.arange(len(bins))
    w = 0.20
    tiers = [
        ("uniform_2col", "Uniform 2-color (baseline)", "#2980b9"),
        ("uniform_2col_5exp_coadd_rms", "+ 5-exp coadd CCD RMS", "#27ae60"),
        ("uniform_2col_outer_row", "+ Outer-row offset", "#f39c12"),
        ("uniform_2col_worst_ccd", "+ Worst single CCD", "#c0392b"),
    ]
    for ti, (tkey, tlab, tcol) in enumerate(tiers):
        vals = [1e3 * s3["bins"][b]["footprint_cl_comparison"][tkey]["max_abs_delta_cl_over_cl"] for b in bins]
        ax2.bar(x + (ti - 1.5) * w, vals, width=w, color=tcol, alpha=0.88, label=tlab)

    ax2.axhline(1.5, color="#27ae60", ls="--", lw=1.2, label=r"$0.15\%$ ($1.5 \times 10^{-3}$) target")
    ax2.axhline(3.0, color="#c0392b", ls=":", lw=1.2, label=r"$0.30\%$ ($3.0 \times 10^{-3}$) budget")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bins, fontsize=10)
    ax2.set_ylabel(r"2D Footprint $\max|\Delta C_\ell / C_\ell|$ [$10^{-3}$]", fontsize=10)
    ax2.set_title(r"B. Mock 2D Footprint $\Delta C_\ell / C_\ell$: Uniform vs 40-CCD Template", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    verdict = "Uniform 2-Color Sufficient (<0.15%)" if s3["all_bins_uniform_2col_sufficient_below_0p15pct"] else "40-CCD / Radial Template Recommended"
    fig.suptitle(
        f"Mock S1–S4 Chromatic Shear-Bias Propagation Across 40 MegaCam CCDs — {verdict}",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    out = FIG_DIR / "delta_burst14_focalplane_shear_impact.png"
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(S1_JSON) as f:
        s1 = json.load(f)
    with open(S2_JSON) as f:
        s2 = json.load(f)
    with open(S3_JSON) as f:
        s3 = json.load(f)
    make_fig1_40ccd(s1)
    make_fig2_qso(s2)
    make_fig3_shear_impact(s3)


if __name__ == "__main__":
    main()
