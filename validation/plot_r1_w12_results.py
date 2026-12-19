#!/usr/bin/env python3
"""Generate publication-grade figures for River 1 Wave 12:
  1. r1_w12_real_sky_astrom_dcr_and_colorknot.png:
     Real-sky UNIONS MegaCam r vs Euclid DR1 VIS (183.9 deg^2, 674k stars + 1.03M S1-S4)
     & Legacy DR9N (g/r/z, Dec 32-80): astrometric scatter (raw vs affine), coherent N-S DCR
     vs (g-r)*tan(z) & band scaling, and galaxy color-knot excess across S1-S4 & Sersic.
  2. r1_w12_balrog_empirical_offset_scorecard.png:
     20-tile real-sky Balrog genshear (gs_0.4_smooth) scorecard under empirical raw vs
     affine/DCR-corrected offsets vs coherent DCR stress test & Wave 11 2<->3 fallback:
     Delta m, additive Delta c_1, S4 Delta xi_+/xi_+ vs 0.30% budget, and FoM retention.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w12_real_sky_astrom_dcr_census.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w12_empirical_offset_balrog_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")

BINS = ("S1", "S2", "S3", "S4")


def plot_fig1_real_sky_census(c: dict[str, object]) -> Path:
    vis = c["unions_r_vs_euclid_dr1_vis"]
    leg = c["unions_r_vs_legacy_dr9n_wide_dec32_80"]
    dcr_tbl = c["physical_dcr_band_scaling"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=180)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.86, bottom=0.17)

    # Panel A: Astrometric 1D MAD scatter across Stars and S1-S4 (VIS raw, VIS affine, VIS isolated, Legacy g/r/z)
    ax = axes[0]
    cats = ["Stars\n(674k)", "S1", "S2", "S3", "S4"]
    x = np.arange(len(cats))
    w = 0.22

    vis_raw = [vis["stars_raw"]["mad_1d"]] + [vis["galaxies_by_bin"][b]["raw"]["mad_1d"] for b in BINS]
    vis_aff = [vis["stars_cv_affine"]["mad_1d"]] + [vis["galaxies_by_bin"][b]["tile_affine"]["mad_1d"] for b in BINS]
    vis_iso = [vis["stars_bright_affine_floor"]["mad_1d"]] + [vis["galaxies_by_bin"][b]["tile_affine_isolated"]["mad_1d"] for b in BINS]
    leg_raw = [leg["per_tile_galaxy_offsets_fallback"]["tile_mu_rad_p50"]] + [
        leg["galaxies_by_bin"][b]["raw"]["mad_1d"] for b in BINS
    ]

    ax.bar(x - 1.5 * w, vis_raw, w, color="#2b5c8f", label="VIS raw")
    ax.bar(x - 0.5 * w, vis_aff, w, color="#5698c6", label="VIS + tile affine")
    ax.bar(x + 0.5 * w, vis_iso, w, color="#93c5e8", label="VIS affine (isolated >1.5\")")
    ax.bar(x + 1.5 * w, leg_raw, w, color="#e07b39", label="Legacy DR9N g/r/z raw")
    ax.axhline(0.05, color="#c0392b", ls="--", lw=1.4, label="Wave 11 0.05\" threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("1D Centroid Scatter (MAD-σ, arcsec)", fontsize=10)
    ax.set_title("A. Real-Sky Astrometric Scatter (183.9 deg²)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 0.095)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Coherent N-S DCR across bands & S1-S4 before/after DCR correction
    ax = axes[1]
    bands = ["VIS", "i", "z", "g", "u"]
    s50 = [abs(dcr_tbl[b]["shift_delta_gr_m0p5_dec50_arcsec"]) * 1000.0 for b in bands]
    s70 = [abs(dcr_tbl[b]["shift_delta_gr_m0p5_dec70_arcsec"]) * 1000.0 for b in bands]
    xb = np.arange(len(bands))
    ax.bar(xb - 0.18, s50, 0.36, color="#3b8ea5", label="Dec 50° (tan z = 0.58)")
    ax.bar(xb + 0.18, s70, 0.36, color="#1d3557", label="Dec 70° (tan z = 1.20)")
    ax.axhline(50.0, color="#c0392b", ls="--", lw=1.2, alpha=0.8, label="50 mas threshold")
    ax.set_xticks(xb)
    ax.set_xticklabels(["Euclid\nVIS", "PS1/HSC\ni", "HSC/LS\nz", "HSC/LS\ng", "CFIS\nu"], fontsize=9.5)
    ax.set_ylabel("|Coherent N–S DCR Shift| (mas) for Δ(g−r)=−0.5", fontsize=9.5)
    ax.set_title("B. Maunakea Differential DCR vs MegaCam r", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 56)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    # Annotate 382-sigma empirical anchor
    slope_y = vis["dcr_stars_gr_affine"]["slope_y"]
    slope_ye = vis["dcr_stars_gr_affine"]["slope_y_err"]
    slope_x = vis["dcr_stars_gr_affine"]["slope_x"]
    ax.text(
        0.04, 0.72,
        f"Empirical DR1 star DCR anchor:\n"
        f"N–S: {slope_y*1000:+.2f} ± {slope_ye*1000:.2f} mas/(mag·tan z)\n"
        f"E–W null: {slope_x*1000:+.2f} mas/(mag·tan z)",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f6f9", edgecolor="#8da0cb"),
    )

    # Panel C: Quadrature Decomposition — Star Floor + Photon Noise + Intrinsic Color-Knot Excess
    ax = axes[2]
    snr_keys = list(vis["color_knot_by_snr_isolated"].keys())
    labels_q = ["Q1\n(SNR 10–24)", "Q2\n(24–41)", "Q3\n(41–87)", "Q4\n(87–500)"]
    xq = np.arange(len(snr_keys))
    tot_v = [vis["color_knot_by_snr_isolated"][k]["sigma_gal_1d"] * 1000.0 for k in snr_keys]
    phot_v = [vis["color_knot_by_snr_isolated"][k]["sigma_phot_1d"] * 1000.0 for k in snr_keys]
    ck_v = [vis["color_knot_by_snr_isolated"][k]["sigma_color_knot_1d"] * 1000.0 for k in snr_keys]
    star_fl = vis["stars_bright_affine_floor"]["mad_1d"] * 1000.0

    ax.plot(xq, tot_v, "o-", color="#1d3557", lw=2.0, label="Total isolated gal (1D MAD)")
    ax.plot(xq, ck_v, "s-", color="#d95f02", lw=2.0, label="Excess over star + phot (upper bound)")
    ax.plot(xq, phot_v, "^--", color="#4daf4a", lw=1.6, label="MegaCam r photon floor")
    ax.axhline(star_fl, color="#7570b3", ls=":", lw=1.6, label=f"Bright star floor ({star_fl:.1f} mas)")
    ax.set_xticks(xq)
    ax.set_xticklabels(labels_q, fontsize=8.8)
    ax.set_ylabel("1D Centroid Scatter (mas)", fontsize=10)
    ax.set_title("C. Color-Knot Floor vs SNR & Morphology", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Annotate Sersic split
    ms = vis["color_knot_by_sersic_isolated"]
    ax.text(
        0.04, 0.06,
        f"DR1 VIS Sérsic split (isolated):\n"
        f"Disk (n<1.5): {ms['disk_n_lt_1p5']['sigma_color_knot_1d']*1000:.1f} mas\n"
        f"Bulge (n≥2.5): {ms['bulge_n_ge_2p5']['sigma_color_knot_1d']*1000:.1f} mas\n"
        f"High-SNR Q4 floor: {ck_v[-1]:.1f} mas",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8f0", edgecolor="#e07b39"),
    )

    fig.suptitle(
        "UNIONS MegaCam r vs Euclid DR1 VIS & Legacy DR9N: Real-Sky Astrometry, DCR & Color-Knot Forensics",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "r1_w12_real_sky_astrom_dcr_and_colorknot.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig2_balrog_scorecard(b: dict[str, object]) -> Path:
    arms_order = [
        ("baseline_true_cen", "True center\n(ideal)"),
        ("baseline_coupled_round", "Coupled r\n(fails)"),
        ("vis_emp_raw", "VIS raw\n(unaligned)"),
        ("vis_emp_affine", "VIS +\ntile affine"),
        ("vis_emp_affine_dcr", "VIS + affine\n+ DCR corr"),
        ("ground_grz_emp_raw", "Ground g/r/z\nraw"),
        ("ground_grz_emp_affine", "Ground g/r/z\n+ affine"),
        ("ground_g_dcr_uncorr", "Ground g\n(uncorr DCR)"),
        ("ground_u_dcr_extreme", "Ground u\n(extreme DCR)"),
        ("coherent_dcr_0p05_stress", "Coherent\nΔy=+0.05\""),
    ]
    labels = [lbl for _, lbl in arms_order]
    keys = [k for k, _ in arms_order]
    y = np.arange(len(keys))

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.8), dpi=180, sharey=True)
    plt.subplots_adjust(wspace=0.14, left=0.12, right=0.98, top=0.86, bottom=0.13)

    colors = [
        "#2ca02c", "#d62728", "#1f77b4", "#3182bd", "#08519c",
        "#ff7f0e", "#d95f02", "#9467bd", "#8c564b", "#e377c2",
    ]

    # Panel 1: S4 Δξ_+/ξ_+ (%) vs 0.30% budget
    ax = axes[0]
    xi_s4 = [b["xi_plus_budgets_ge_3arcmin"][k]["S4"]["max_abs_frac_leakage_pct"] for k in keys]
    ax.barh(y, xi_s4, color=colors, height=0.65, alpha=0.9)
    ax.axvline(0.30, color="#c0392b", ls="--", lw=1.6, label="0.30% budget")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("S4 max |Δξ₊/ξ₊| (%) [θ ≥ 3′]", fontsize=9.5)
    ax.set_title("A. S4 PSF Leakage Budget", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel 2: Pooled Δc_1 (additive N-S shear bias, x1e4)
    ax = axes[1]
    dc1 = [b["contrasts_vs_true_cen"][k]["pooled"]["delta_c1"] * 1e4 for k in keys]
    dc1_e = [b["contrasts_vs_true_cen"][k]["pooled"]["delta_c1_err"] * 1e4 for k in keys]
    ax.errorbar(dc1, y, xerr=dc1_e, fmt="o", color="#1d3557", ecolor="#457b9d", elinewidth=1.6, capsize=3)
    for yi, v, col in zip(y, dc1, colors):
        ax.plot(v, yi, "o", color=col, ms=7)
    ax.axvline(0.0, color="k", lw=1.0, ls=":")
    ax.axvspan(-3.0, 3.0, color="#2ca02c", alpha=0.10, label="±3×10⁻⁴ target")
    ax.set_xlabel("Pooled Δc₁ vs true center (×10⁻⁴)", fontsize=9.5)
    ax.set_title("B. Coherent N–S Additive Shear Δc₁", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(axis="x", alpha=0.25)

    # Panel 3: Pooled Δm vs true center (%)
    ax = axes[2]
    dm = [b["contrasts_vs_true_cen"][k]["pooled"]["delta_m"] * 100.0 for k in keys]
    dm_e = [b["contrasts_vs_true_cen"][k]["pooled"]["delta_m_err"] * 100.0 for k in keys]
    ax.errorbar(dm, y, xerr=dm_e, fmt="o", color="#1d3557", ecolor="#457b9d", elinewidth=1.6, capsize=3)
    for yi, v, col in zip(y, dm, colors):
        ax.plot(v, yi, "o", color=col, ms=7)
    ax.axvline(0.0, color="k", lw=1.0, ls=":")
    ax.axvspan(-0.3, 0.3, color="#2ca02c", alpha=0.10, label="±0.3% band")
    ax.set_xlabel("Pooled Δm vs true center (%)", fontsize=9.5)
    ax.set_title("C. Multiplicative Bias Shift Δm", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel 4: Pooled FoM retention vs true center (%) + Wave 11 2<->3 fallback line
    ax = axes[3]
    fom_r = [b["contrasts_vs_true_cen"][k]["pooled"]["fom_ratio"] * 100.0 for k in keys]
    fom_e = [b["contrasts_vs_true_cen"][k]["pooled"]["fom_ratio_err"] * 100.0 for k in keys]
    ax.barh(y, fom_r, xerr=fom_e, color=colors, height=0.65, alpha=0.9, capsize=2.5)
    ax.axvline(100.0, color="k", lw=1.0, ls=":")
    ax.axvline(94.6, color="#d95f02", lw=1.5, ls="--", label="Wave 11 2↔3 fallback (94.6%)")
    ax.axvline(87.3, color="#7f7f7f", lw=1.4, ls="-.", label="mcal_0.707 (87.3%)")
    ax.set_xlim(82, 103)
    ax.set_xlabel("Pooled FoM Retention vs true center (%)", fontsize=9.5)
    ax.set_title("D. Statistical Power (FoM Retention)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "20-Tile Real-Sky Balrog genshear (gs_0.4_smooth) Scorecard Under Empirical Real-Sky Offsets & Coherent DCR",
        fontsize=12.5, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "r1_w12_balrog_empirical_offset_scorecard.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    c = json.loads(STAGE1_JSON.read_text())
    b = json.loads(STAGE2_JSON.read_text())
    f1 = plot_fig1_real_sky_census(c)
    f2 = plot_fig2_balrog_scorecard(b)
    print(f"Wrote:\n  {f1}\n  {f2}")


if __name__ == "__main__":
    main()
