#!/usr/bin/env python3
"""Generate 2 publication-grade figures for Curiosity Delta Burst 19:
  1. delta_b19_megacam_40ccd_bfe_and_cti.png
  2. delta_b19_faint_psf_anomaly_and_shear.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from narcissus.images.psf.bfe_cti_faint import (
    UNIONS_DC_BUDGET,
    UNIONS_DM_BUDGET,
    megacam_ccd_layout,
)

S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst19_megacam_bfe_cti_faint.json")
S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst19_hsm_sims_and_shear.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")


def _draw_40ccd_map(ax: plt.Axes, values: np.ndarray, title: str, cbar_label: str, cmap: str, vmin: float, vmax: float) -> None:
    ccds = np.arange(40, dtype=np.int32)
    rows, cols, _, _ = megacam_ccd_layout(ccds)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap)

    for ccd, r, c, val in zip(ccds, rows, cols, values):
        color = cm(norm(val)) if np.isfinite(val) else "#cccccc"
        rect = Rectangle((c - 0.46, 3 - r - 0.46), 0.92, 0.92, facecolor=color, edgecolor="#222222", linewidth=0.6)
        ax.add_patch(rect)
        txt_col = "white" if (np.isfinite(val) and abs(norm(val) - 0.5) > 0.32) else "black"
        ax.text(c, 3 - r + 0.14, f"{ccd}", ha="center", va="center", fontsize=6.0, color=txt_col, fontweight="bold")
        if np.isfinite(val):
            ax.text(c, 3 - r - 0.18, f"{val:+.2f}", ha="center", va="center", fontsize=5.3, color=txt_col)

    ax.set_xlim(-1.6, 9.6)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xticks(range(-1, 10))
    ax.set_xticklabels(["E", "0", "1", "2", "3", "4", "5", "6", "7", "8", "E"], fontsize=8)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["Row 3 (S)", "Row 2 (S)", "Row 1 (N)", "Row 0 (N)"], fontsize=8)
    ax.axhline(1.5, color="#111111", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label(cbar_label, fontsize=8.5)
    cb.ax.tick_params(labelsize=8)


def make_fig1(s1: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    plt.subplots_adjust(wspace=0.26, hspace=0.30, left=0.07, right=0.95, top=0.92, bottom=0.07)

    # Panel A: 40-CCD BFE size slope d(dT/T)/dmag (x10^-3/mag)
    bfe_40 = s1["bfe"]["per_ccd_mag_18_21"]
    dt_40 = np.array([r["dt_rel"]["slope"] * 1e3 for r in bfe_40])
    vlim_a = max(3.5, float(np.nanpercentile(np.abs(dt_40), 95)) * 1.15)
    _draw_40ccd_map(
        axes[0, 0],
        dt_40,
        "A. 40-CCD Color-Controlled BFE Size Slope d(δT/T)/dmag (r=18–21)",
        "d(δT/T)/dmag  [×10⁻³ mag⁻¹]",
        "RdBu_r",
        -vlim_a,
        vlim_a,
    )

    # Panel B: 40-CCD BFE ellipticity anisotropy (dg1/dmag vs dg2/dmag)
    ax = axes[0, 1]
    dg1_40 = np.array([r["dg1"]["slope"] * 1e4 for r in bfe_40])
    dg1_se = np.array([r["dg1"]["se"] * 1e4 for r in bfe_40])
    dg2_40 = np.array([r["dg2"]["slope"] * 1e4 for r in bfe_40])
    dg2_se = np.array([r["dg2"]["se"] * 1e4 for r in bfe_40])
    _, _, regs, amp_sign = megacam_ccd_layout(np.arange(40))

    for mask, lbl, col, mk in [
        (amp_sign > 0, "North half (rows 0–1, ears 36–37)", "#1f77b4", "o"),
        (amp_sign < 0, "South half (rows 2–3, ears 38–39)", "#d62728", "s"),
    ]:
        ax.errorbar(
            dg1_40[mask],
            dg2_40[mask],
            xerr=dg1_se[mask],
            yerr=dg2_se[mask],
            fmt=mk,
            color=col,
            alpha=0.80,
            markersize=5.5,
            elinewidth=0.9,
            capsize=2,
            label=lbl,
        )

    g_bfe = s1["bfe"]["global_mag_18_21"]
    d_bfe = s1["bfe"]["euclid_dr1_xcheck"]
    ax.errorbar(
        g_bfe["dg1"]["slope"] * 1e4,
        g_bfe["dg2"]["slope"] * 1e4,
        xerr=g_bfe["dg1"]["se"] * 1e4,
        yerr=g_bfe["dg2"]["se"] * 1e4,
        fmt="*",
        color="black",
        markersize=12,
        zorder=10,
        label=f"All 40 CCDs ({g_bfe['dg1']['slope']*1e4:+.2f}, {g_bfe['dg2']['slope']*1e4:+.2f})",
    )
    if np.isfinite(d_bfe["dg1"]["slope"]):
        ax.errorbar(
            d_bfe["dg1"]["slope"] * 1e4,
            d_bfe["dg2"]["slope"] * 1e4,
            xerr=d_bfe["dg1"]["se"] * 1e4,
            yerr=d_bfe["dg2"]["se"] * 1e4,
            fmt="D",
            color="#2ca02c",
            markersize=7.5,
            zorder=9,
            label=f"Euclid DR1 pure ({d_bfe['dg1']['slope']*1e4:+.2f}, {d_bfe['dg2']['slope']*1e4:+.2f})",
        )
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Serial vs Parallel BFE:  d(δe₁)/dmag  [×10⁻⁴ mag⁻¹]", fontsize=9.5)
    ax.set_ylabel("Diagonal BFE:  d(δe₂)/dmag  [×10⁻⁴ mag⁻¹]", fontsize=9.5)
    ax.set_title("B. BFE Ellipticity Anisotropy Across All 40 CCDs", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: 40-CCD CTI raw-Y slope d(de1)/dy_raw (North vs South amplifier-flip test)
    cti_yraw = s1["cti"]["per_ccd_yraw"]
    cti_dg1_raw = np.array([r["dg1"]["slope"] * 1e4 for r in cti_yraw])
    vlim_c = max(4.0, float(np.nanpercentile(np.abs(cti_dg1_raw), 95)) * 1.15)
    _draw_40ccd_map(
        axes[1, 0],
        cti_dg1_raw,
        "C. 40-CCD CTI Test: d(δe₁)/dy_raw (N vs S Amplifier Flip)",
        "d(δe₁)/dy_raw  [×10⁻⁴ / CCD height]",
        "PiYG",
        -vlim_c,
        vlim_c,
    )

    # Panel D: 9-year (2017-2025) CTI readout trail evolution
    ax = axes[1, 1]
    yrs = np.array([r["group"] for r in s1["cti"]["by_year_2017_2025"]], dtype=float)
    y_dg1 = np.array([r["dg1"]["slope"] * 1e4 for r in s1["cti"]["by_year_2017_2025"]])
    y_dg1_se = np.array([r["dg1"]["se"] * 1e4 for r in s1["cti"]["by_year_2017_2025"]])
    y_dg2 = np.array([r["dg2"]["slope"] * 1e4 for r in s1["cti"]["by_year_2017_2025"]])
    y_dg2_se = np.array([r["dg2"]["se"] * 1e4 for r in s1["cti"]["by_year_2017_2025"]])

    ax.errorbar(yrs - 0.08, y_dg1, yerr=y_dg1_se, fmt="o-", color="#1f77b4", capsize=3, lw=1.4, label="d(δe₁)/dy_amp (parallel CTI)")
    ax.errorbar(yrs + 0.08, y_dg2, yerr=y_dg2_se, fmt="s--", color="#ff7f0e", capsize=3, lw=1.2, alpha=0.85, label="d(δe₂)/dy_amp (45° null)")

    drift = s1["cti"]["nine_year_drift"]["dg1_yamp_drift"]
    xm = np.mean(yrs)
    ym = np.nanmean(y_dg1)
    xg = np.linspace(2016.7, 2025.3, 50)
    yg = ym + (drift["slope_per_yr"] * 1e4) * (xg - xm)
    ax.plot(xg, yg, color="#1f77b4", ls=":", lw=1.6, label=f"9-yr drift: {drift['slope_per_yr']*1e4:+.2f}±{drift['se_per_yr']*1e4:.2f} ×10⁻⁴/yr")
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Observing Epoch (Year)", fontsize=9.5)
    ax.set_ylabel("CTI Slope d(δe)/dy_amp  [×10⁻⁴ / CCD height]", fontsize=9.5)
    ax.set_title("D. 9-Year (2017–2025) MegaCam CTI Evolution", fontsize=10.5, fontweight="bold")
    ax.set_xticks(yrs)
    ax.set_xticklabels([str(int(y)) for y in yrs], fontsize=8.5)
    ax.legend(fontsize=8.0, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    meta = s1["meta"]
    fig.suptitle(
        f"Curiosity Delta Burst 19: MegaCam 40-CCD BFE Anisotropy & 9-Year CTI Forensics\n"
        f"({meta['n_stars_with_color']/1e6:.2f}M Color-Controlled Stars, {meta['n_exposures_meta']:,} Exposures, Euclid DR1 Verified)",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )
    out_path = FIG_DIR / "delta_b19_megacam_40ccd_bfe_and_cti.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def make_fig2(s1: dict, s2: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    plt.subplots_adjust(wspace=0.26, hspace=0.32, left=0.07, right=0.96, top=0.91, bottom=0.08)

    # Panel A: Faint-star (T_model - T_star)/T_model vs r magnitude (Raw, Color-Ctrl, DR1 All vs Acc)
    ax = axes[0, 0]
    mp = s1["faint_star_anomaly"]["mag_profile_20bin"]
    m_x = np.array([r["mag_mid"] for r in mp])
    raw_y = np.array([r["model_minus_star_raw"] * 100 for r in mp])
    cc_y = np.array([r["model_minus_star_color_ctrl"] * 100 for r in mp])
    # Zero-point align at r=18.5-19.1 bright anchor for clean visual comparison
    ref_m = (m_x >= 18.4) & (m_x <= 19.2)
    raw_y = raw_y - np.nanmean(raw_y[ref_m])
    cc_y = cc_y - np.nanmean(cc_y[ref_m])

    ax.plot(m_x, raw_y, "o-", color="#d62728", lw=1.8, ms=4.5, label="UNIONS PSFEx stars (raw)")
    ax.plot(m_x, cc_y, "s-", color="#1f77b4", lw=1.8, ms=4.5, label="UNIONS PSFEx stars (2D color-ctrl)")

    # Overlay Euclid DR1 pure-star empirical Eddington selection bias (ALL - ACCEPTED in FLUX_RADIUS^2)
    dp = s1["faint_star_anomaly"]["euclid_dr1_selection_profile"]
    dm = np.array([r["mag_mid"] for r in dp])
    ok_d = (dm >= 18.0) & (dm <= 22.0)
    d_edd = np.array([r["eddington_bias_frad2"] * 100 for r in dp])
    d_hsm = np.array([r["hsm_model_minus_star_dr1"] * 100 for r in dp])
    d_ref = (dm >= 18.5) & (dm <= 19.5)
    d_edd = d_edd - np.nanmean(d_edd[d_ref])
    d_hsm = d_hsm - np.nanmean(d_hsm[d_ref])
    ax.plot(dm[ok_d], d_hsm[ok_d], "^--", color="#9467bd", lw=1.6, ms=5.0, label="Euclid DR1 pure stars in catalogs/stars (HSM)")
    ax.plot(dm[ok_d], d_edd[ok_d], "D-", color="#2ca02c", lw=1.8, ms=5.0, label="Euclid DR1 empirical Eddington bias (FLUX_RADIUS²)")

    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("MegaCam r Magnitude", fontsize=9.5)
    ax.set_ylabel("(T_model − T_star) / T_model  [%]", fontsize=9.5)
    ax.set_title("A. Faint-Star PSF Size Anomaly vs Euclid DR1 Selection", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: GalSim HSM synthetic faint-star oracle vs real UNIONS S/N curve
    ax = axes[0, 1]
    sp = s1["faint_star_anomaly"]["snr_profile_14bin"]
    s_x = np.array([r["snr_mean"] for r in sp])
    s_y = np.array([r["model_minus_star_color_ctrl"] * 100 for r in sp])
    s_ref = s_x >= 200.0
    s_y = s_y - np.nanmean(s_y[s_ref])

    sims = s2["hsm_sims"]
    def _sim_xy(key: str) -> tuple[np.ndarray, np.ndarray]:
        arr = sims[key]
        return np.array([r["snr_input"] for r in arr]), np.array([r["dt_over_t_mean"] * 100 for r in arr])

    ax.plot(s_x, s_y, "ko-", lw=2.0, ms=5.0, zorder=10, label="Real UNIONS stars (2D color-ctrl)")
    for key, lbl, col, ls in [
        ("pure_noise_fwhm070", "GalSim HSM pure noise + centroid", "#1f77b4", "-"),
        ("sky_pedestal_m005", "GalSim HSM + sky −0.05σ_sky", "#ff7f0e", "--"),
        ("sky_pedestal_m010", "GalSim HSM + sky −0.10σ_sky", "#d62728", "--"),
        ("eddington_cut_006", "GalSim HSM + 6% upper-size cut", "#2ca02c", "-."),
    ]:
        xs, ys = _sim_xy(key)
        ax.plot(xs, ys, ls=ls, color=col, lw=1.6, label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(25, 550)
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.axvline(100, color="gray", ls="--", lw=0.9, alpha=0.7)
    ax.text(104, ax.get_ylim()[1] * 0.85, "S/N=100", fontsize=7.8, color="gray")
    ax.set_xlabel("Star Signal-to-Noise Ratio (S/N)", fontsize=9.5)
    ax.set_ylabel("(T_model − T_star) / T_model  [%]", fontsize=9.5)
    ax.set_title("B. GalSim HSM Faint-Star Injection Oracle vs Real Data", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax.grid(alpha=0.25, which="both")

    # Panel C: 4-Mechanism Decomposition at r = 21.8-22.0
    ax = axes[1, 0]
    dec_meta = s2["faint_anomaly_decomposition"]
    dec = dec_meta["decomposition_color_controlled"]
    labels = [
        "Raw\nExcess",
        "Color\nDrift",
        "Color-Ctrl\nExcess",
        "Eddington\nSelection",
        "HSM Noise\n+Centroid",
        "Sky Over-\nSub (ρ₄)",
        "BFE→0\nExtrap.",
        "Residual\nUnexpl.",
    ]
    vals = [
        dec_meta["obs_raw_faint_excess"] * 100,
        dec_meta["chromatic_color_drift_contrib"] * 100,
        dec["observed_excess"] * 100,
        dec["eddington_selection"] * 100,
        dec["hsm_noise_centroid"] * 100,
        dec["sky_oversubtraction"] * 100,
        dec["bfe_extrapolation"] * 100,
        dec["residual_unexplained"] * 100,
    ]
    colors = ["#444444", "#8c564b", "#1f77b4", "#2ca02c", "#17becf", "#ff7f0e", "#9467bd", "#d62728"]
    xpos = np.arange(len(labels))
    bars = ax.bar(xpos, vals, color=colors, edgecolor="#222222", linewidth=0.7, width=0.68)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.04 if v >= 0 else -0.04
        ax.text(b.get_x() + b.get_width() / 2.0, v + off, f"{v:+.2f}%", ha="center", va=va, fontsize=7.6, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(min(vals) - 0.35, max(vals) + 0.35)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("ΔT/T Contribution at r=21.8–22.0  [%]", fontsize=9.5)
    ax.set_title("C. Mechanism Breakdown of Faint-Star PSF Size Excess", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Mock S1-S4 Shear-Bias Scorecard (metacal vs genshear vs UNIONS 0.3% budget)
    ax = axes[1, 1]
    sp_prop = s2["shear_propagation"]
    bins = ["S1", "S2", "S3", "S4"]
    xb = np.arange(len(bins))
    w = 0.20

    bfe_mc = [abs(sp_prop["bfe_only"]["bins"][b]["metacal"]["dm"]) * 1e3 for b in bins]
    bfe_gs = [abs(sp_prop["bfe_only"]["bins"][b]["genshear"]["dm"]) * 1e3 for b in bins]
    tot_mc = [abs(sp_prop["total_surviving_bfe_cti_faint"]["bins"][b]["metacal"]["dm"]) * 1e3 for b in bins]
    cf_mc = [abs(sp_prop["counterfactual_if_raw_2p3pct_were_real"]["bins"][b]["metacal"]["dm"]) * 1e3 for b in bins]

    ax.bar(xb - 1.5 * w, bfe_mc, width=w, color="#1f77b4", edgecolor="#222", lw=0.6, label="BFE-only (metacal)")
    ax.bar(xb - 0.5 * w, bfe_gs, width=w, color="#17becf", edgecolor="#222", lw=0.6, label="BFE-only (genshear)")
    ax.bar(xb + 0.5 * w, tot_mc, width=w, color="#2ca02c", edgecolor="#222", lw=0.6, label="Total surviving BFE+CTI+faint")
    ax.bar(xb + 1.5 * w, cf_mc, width=w, color="#d62728", alpha=0.45, edgecolor="#222", lw=0.6, hatch="//", label="Counterfactual if raw +1.86% real")

    ax.axhline(UNIONS_DM_BUDGET * 1e3, color="#d62728", ls="--", lw=1.6, label="UNIONS |Δm| = 0.3% (3×10⁻³) budget")
    ax.set_xticks(xb)
    ax.set_xticklabels(bins, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("|Δm|  [×10⁻³]", fontsize=9.5)
    ax.set_title("D. Mock S1–S4 Multiplicative Shear Bias (metacal vs genshear)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.4, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Curiosity Delta Burst 19: Solving the Faint-Star PSF Size Anomaly & Mock S1–S4 Shear Propagation",
        fontsize=12.0,
        fontweight="bold",
        y=0.97,
    )
    out_path = FIG_DIR / "delta_b19_faint_psf_anomaly_and_shear.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    with open(S1_JSON) as f:
        s1 = json.load(f)
    with open(S2_JSON) as f:
        s2 = json.load(f)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = make_fig1(s1)
    p2 = make_fig2(s1, s2)
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
