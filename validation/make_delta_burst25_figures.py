#!/usr/bin/env python3
"""Generate publication-grade figures for Curiosity Delta Burst 25.

Outputs:
  1. /project/6001537/cmurray/holiday_watershed/figures/delta_b25_proper_motion_dipole_and_epoch_map.png
  2. /project/6001537/cmurray/holiday_watershed/figures/delta_b25_coadd_smearing_and_epoch_budget.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_forensics.json")
STAGE1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_arrays.npz")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst25_coadd_shear_budget.json")

FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "delta_b25_proper_motion_dipole_and_epoch_map.png"
FIG2_PATH = FIG_DIR / "delta_b25_coadd_smearing_and_epoch_budget.png"


def make_figure1(s1: dict, arr: np.lib.npyio.NpzFile) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.25, left=0.07, right=0.96, top=0.91, bottom=0.08)

    # Panel A: 9-year UNIONS footprint map of dt_span (yr)
    ax = axes[0, 0]
    ra = arr["map_ra"]
    dec = arr["map_dec"]
    dt_span = arr["map_dt_span"]
    sc = ax.scatter(ra, dec, c=dt_span, s=2.2, cmap="viridis", vmin=0.0, vmax=6.5, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.92)
    cb.set_label(r"Coadd baseline $\Delta t_{\rm span}$ [yr]", fontsize=9)
    ax.set_xlabel("RA [deg]", fontsize=10)
    ax.set_ylabel("Dec [deg]", fontsize=10)
    ax.invert_xaxis()
    bmap_s = s1["baseline_map"]["summary"]
    ax.set_title(
        f"(a) 9-yr UNIONS Multi-Epoch Baseline ({s1['baseline_map']['area_covered_deg2']:.0f} deg²)\n"
        f"med $\\Delta t_{{\\rm span}}={bmap_s['dt_span_yr_multi']['p50']:.2f}$ yr, "
        f"med $\\sigma_t={bmap_s['sigma_t_yr_multi']['p50']:.2f}$ yr, "
        f"$f(\\geq 2\\,\\mathrm{{yr}})={100*bmap_s['frac_dt_span_ge_2yr']:.0f}\\%$",
        fontsize=10,
    )
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Distributions of dt_span, sigma_t, and |t_mean - t_Euclid|
    ax = axes[0, 1]
    sigma_t = arr["map_sigma_t"]
    abs_dt_euc = np.abs(arr["map_dt_euclid_signed"])
    bins = np.linspace(0.0, 8.0, 41)
    ax.hist(dt_span, bins=bins, density=True, histtype="step", lw=2.0, color="#1f77b4", label=r"$\Delta t_{\rm span} = t_{\max}-t_{\min}$")
    ax.hist(sigma_t, bins=bins, density=True, histtype="step", lw=2.0, color="#d62728", label=r"$\sigma_t = \mathrm{std}(t_i)$")
    ax.hist(abs_dt_euc, bins=bins, density=True, histtype="stepfilled", alpha=0.22, color="#2ca02c", lw=1.6, edgecolor="#2ca02c", label=r"$|t_{\rm mean} - t_{\rm Euclid\ DR1}|$")
    ax.axvline(bmap_s["abs_dt_euclid_yr"]["p50"], color="#2ca02c", ls="--", lw=1.2)
    ax.set_xlabel("Time baseline [yr]", fontsize=10)
    ax.set_ylabel("Footprint density [yr$^{-1}$]", fontsize=10)
    ax.set_title(
        f"(b) Multi-Epoch & Euclid DR1 (2024.5) Epoch-Gap Distributions\n"
        f"med $|t_{{\\rm mean}}-t_{{\\rm Euclid}}|={bmap_s['abs_dt_euclid_yr']['p50']:.2f}$ yr "
        f"(p95 = {bmap_s['abs_dt_euclid_yr']['p95']:.2f} yr)",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")
    ax.grid(alpha=0.25, ls=":")

    # Panel C: Galactic Solar-Reflex Proper-Motion Dipole vs r-mag & Galactic |b|
    ax = axes[1, 0]
    by_mag = s1["self_pairs"]["by_mag"]
    mag_labels, m_par, e_par, m_orth, e_orth = [], [], [], [], []
    for k, v in by_mag.items():
        if v["dipole"].get("valid"):
            lo, hi = k.replace("r_", "").split("_")
            mag_labels.append(f"{lo}–{hi}")
            m_par.append(v["dipole"]["mu_par_mas_yr"])
            e_par.append(v["dipole"]["mu_par_err_mas_yr"])
            m_orth.append(v["dipole"]["mu_orth_mas_yr"])
            e_orth.append(v["dipole"]["mu_orth_err_mas_yr"])
    x = np.arange(len(mag_labels))
    ax.axhline(0.0, color="k", lw=0.9, ls="--")
    ax.errorbar(x - 0.08, m_par, yerr=e_par, fmt="o-", color="#1f77b4", lw=1.8, ms=6, capsize=3, label=r"Antapex parallel $\langle\mu_\parallel\rangle$ (solar reflex)")
    ax.errorbar(x + 0.08, m_orth, yerr=e_orth, fmt="s--", color="#ff7f0e", lw=1.5, ms=5.5, capsize=3, label=r"Orthogonal null $\langle\mu_\perp\rangle$")
    dip_all = s1["self_pairs"]["dipole_dcr_sub_thick_disk"]
    ax.set_xticks(x)
    ax.set_xticklabels(mag_labels, fontsize=9)
    ax.set_xlabel("MegaCam $r$-band magnitude bin", fontsize=10)
    ax.set_ylabel("Mean proper motion [mas yr$^{-1}$]", fontsize=10)
    ax.set_title(
        f"(c) Positive Control: Galactic Solar-Reflex Dipole ($N={dip_all['n']:,}$)\n"
        f"$\\mu_\\parallel = {dip_all['mu_par_mas_yr']:+.2f}\\pm{dip_all['mu_par_err_mas_yr']:.2f}$ "
        f"({dip_all['mu_par_snr']:+.1f}$\\sigma$), "
        f"$\\mu_\\perp = {dip_all['mu_orth_mas_yr']:+.2f}\\pm{dip_all['mu_orth_err_mas_yr']:.2f}$ mas/yr",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")
    ax.grid(alpha=0.25, ls=":")

    # Panel D: Direct Euclid DR1 VIS <-> UNIONS per-tile star vs static-galaxy shift vs dt_Euclid
    ax = axes[1, 1]
    t_dt = arr["tile_dt"]
    t_st = arr["tile_st_par"]
    t_gl = arr["tile_gl_par"]
    t_df = arr["tile_diff_par"]
    em = s1["euclid_dr1_epoch_mismatch"]
    ax.axhline(0.0, color="k", lw=0.9, ls="--")
    ax.scatter(t_dt, t_st, s=14, alpha=0.45, color="#1f77b4", label="Euclid DR1 − UNIONS pure stars (per-tile median)")
    ax.scatter(t_dt, t_gl, s=14, alpha=0.45, color="#7f7f7f", marker="^", label="Static Euclid DR1 galaxies (null control)")
    ax.scatter(t_dt, t_df, s=18, alpha=0.75, color="#d62728", marker="D", label="Star − Galaxy residual (Recipe B epoch bias)")

    if len(t_dt) >= 5:
        xfit = np.linspace(float(np.min(t_dt)), float(np.max(t_dt)), 50)
        f_df = em["star_minus_gal_par_vs_dt"]
        f_gl = em["static_gal_par_vs_dt"]
        if np.isfinite(f_df["slope_mas_yr"]):
            ax.plot(xfit, f_df["slope_mas_yr"] * xfit + f_df["intercept_mas"], color="#d62728", lw=2.0)
        if np.isfinite(f_gl["slope_mas_yr"]):
            ax.plot(xfit, f_gl["slope_mas_yr"] * xfit + f_gl["intercept_mas"], color="#555555", lw=1.4, ls=":")

    f_df = em["star_minus_gal_par_vs_dt"]
    f_gl = em["static_gal_par_vs_dt"]
    ax.set_xlabel(r"Epoch gap $\Delta t = t_{\rm Euclid\ DR1} - t_{\rm UNIONS,tile}$ [yr]", fontsize=10)
    ax.set_ylabel(r"Antapex-projected shift $\Delta\theta_\parallel$ [mas]", fontsize=10)
    ax.set_title(
        f"(d) Euclid DR1 VIS $\\leftrightarrow$ UNIONS Per-Tile Epoch Offset ({em['n_tiles_common']} tiles)\n"
        f"Star$-$Gal slope = ${f_df['slope_mas_yr']:+.2f}\\pm{f_df['err_slope_mas_yr']:.2f}$ mas/yr "
        f"(Static gal: ${f_gl['slope_mas_yr']:+.2f}\\pm{f_gl['err_slope_mas_yr']:.2f}$)",
        fontsize=10,
    )
    ax.legend(fontsize=8.0, frameon=True, loc="best")
    ax.grid(alpha=0.25, ls=":")

    fig.suptitle(
        "Curiosity Delta Burst 25: 9-Year UNIONS Proper-Motion Baseline, Solar-Reflex Dipole & Euclid DR1 Epoch Offset",
        fontsize=12.5,
        fontweight="bold",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=180)
    plt.close(fig)


def make_figure2(s1: dict, s2: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    plt.subplots_adjust(hspace=0.33, wspace=0.26, left=0.07, right=0.96, top=0.91, bottom=0.08)

    # Panel A: 5-exposure coadd star smearing curves (T_excess/T_PSF and |g|) vs drift
    ax = axes[0, 0]
    sg = s2["smearing_grid"]
    drift = np.asarray(sg["drift_arcsec_grid"])
    styles = {
        "mean_uniform": ("#1f77b4", "-", "Mean coadd (uniform 5 epochs)"),
        "mean_bimodal_3_2": ("#d62728", "--", "Mean coadd (bimodal 3+2 epochs)"),
        "median_bimodal_3_2": ("#2ca02c", ":", "Median/SWarp coadd (bimodal 3+2)"),
    }
    for key, (col, ls, lab) in styles.items():
        reg = sg["regimes"][key]
        ax.plot(drift, reg["T_excess_over_Tpsf"], color=col, ls=ls, lw=2.0, label=lab)
    ax.axhline(0.15, color="#8c564b", ls="-.", lw=1.1, label=r"$T_{\rm ex}/T_{\rm PSF}=0.15$ (loose $gs_{0.4}$ cut)")
    ax.axhline(0.50, color="#9467bd", ls="-.", lw=1.1, label=r"$T_{\rm ex}/T_{\rm PSF}=0.50$ ($mcal_{0.707}$ cut)")
    ax.set_xlabel(r"Total multi-epoch stellar drift $\mu\,\Delta t_{\rm span}$ [arcsec]", fontsize=10)
    ax.set_ylabel(r"Coadd size excess $(T_{\rm star,coadd}-T_{\rm PSF})/T_{\rm PSF}$", fontsize=10)
    ax.set_ylim(-0.05, 2.2)
    ax.set_title("(a) 5-Exposure Coadd Star Smearing vs Proper-Motion Drift", fontsize=10)
    ax.legend(fontsize=8.0, frameon=True, loc="upper left")
    ax.grid(alpha=0.25, ls=":")

    # Panel B: Fake-galaxy leakage vs Galactic |b| for shear sources and frostz lenses
    ax = axes[0, 1]
    l_b = s2["fake_galaxy_leakage"]["by_gal_b"]
    b_labs, src_015, src_050, lens_015 = [], [], [], []
    for k, v in l_b.items():
        lo, hi = k.replace("absb_", "").split("_")
        b_labs.append(f"{lo}°–{hi}°")
        r_u = v["regimes"]["mean_uniform"]
        src_015.append(100.0 * r_u["shear_source_contam_T0p15"])
        src_050.append(100.0 * r_u["shear_source_contam_T0p50"])
        lens_015.append(100.0 * r_u["lens_contam_T0p15"])
    xb = np.arange(len(b_labs))
    w = 0.25
    ax.bar(xb - w, src_015, width=w, color="#1f77b4", label=r"Shear sources ($T_{\rm ex}/T_{\rm PSF}>0.15$)")
    ax.bar(xb, src_050, width=w, color="#2ca02c", label=r"Shear sources ($T_{\rm ex}/T_{\rm PSF}>0.50$)")
    ax.bar(xb + w, lens_015, width=w, color="#ff7f0e", label=r"frostz lenses ($T_{\rm ex}/T_{\rm PSF}>0.15$)")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labs, fontsize=9)
    ax.set_xlabel(r"Galactic latitude $|b|$", fontsize=10)
    ax.set_ylabel("Fake-galaxy contamination [%]", fontsize=10)
    ov = s2["fake_galaxy_leakage"]["overall"]["regimes"]["mean_uniform"]
    ax.set_title(
        f"(b) High-$\\mu$ Star $\\rightarrow$ Fake-Galaxy Leakage vs $|b|$\n"
        f"Survey avg: {100*ov['shear_source_contam_T0p15']:.4f}% (sources, 0.15), "
        f"{100*ov['lens_contam_T0p15']:.3f}% (lenses, 0.15)",
        fontsize=10,
    )
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")
    ax.grid(alpha=0.25, ls=":", which="both")

    # Panel C: Synthetic 5-exposure GalSim shear bias closure (|dm| and |dc|) vs UNIONS budgets
    ax = axes[1, 0]
    arms = s2["shear_budget_median_tile"]["arms"]
    arm_keys = ["epoch_mismatch_1x", "pm_psf_smearing_1x", "combined_1x", "stress_10x"]
    arm_labels = ["Epoch 1×\n(Recipe B)", "PM PSF 1×\n(coadd star)", "Combined\n1×", "Stress\n10×"]
    gs_dc = [max(arms[k]["gs_0.4_smooth"]["abs_delta_c"], 1.0e-9) for k in arm_keys]
    mc_dc = [max(arms[k]["mcal_0.707"]["abs_delta_c"], 1.0e-9) for k in arm_keys]
    gs_dm = [max(abs(arms[k]["gs_0.4_smooth"]["delta_m"]), 1.0e-9) for k in arm_keys]
    mc_dm = [max(abs(arms[k]["mcal_0.707"]["delta_m"]), 1.0e-9) for k in arm_keys]
    xa = np.arange(len(arm_keys))
    bw = 0.19
    ax.bar(xa - 1.5 * bw, gs_dc, width=bw, color="#1f77b4", label=r"$gs_{0.4}$ $|\Delta c|$")
    ax.bar(xa - 0.5 * bw, mc_dc, width=bw, color="#aec7e8", label=r"$mcal_{0.707}$ $|\Delta c|$")
    ax.bar(xa + 0.5 * bw, gs_dm, width=bw, color="#d62728", label=r"$gs_{0.4}$ $|\Delta m|$")
    ax.bar(xa + 1.5 * bw, mc_dm, width=bw, color="#ff9896", label=r"$mcal_{0.707}$ $|\Delta m|$")
    ax.axhline(3.0e-4, color="#1f77b4", ls="--", lw=1.3, label=r"UNIONS $|\Delta c|$ budget ($3\times10^{-4}$)")
    ax.axhline(3.0e-3, color="#d62728", ls="--", lw=1.3, label=r"UNIONS $|\Delta m|$ budget ($0.30\%$)")
    ax.set_yscale("log")
    ax.set_ylim(1.0e-8, 5.0e-2)
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylabel("Shear bias amplitude", fontsize=10)
    ax.set_title("(c) 5-Exp GalSim Mock Closure: $gs_{0.4}$ vs $mcal_{0.707}$ (1× & 10× Stress)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=True, ncol=2, loc="upper left")
    ax.grid(alpha=0.25, ls=":", which="both")

    # Panel D: Survey-wide 2-point Delta xi_+(theta) / xi_+(theta) & B-mode closure
    ax = axes[1, 1]
    tp1 = s2["survey_2pt_and_eb"]["empirical_1x"]
    tp10 = s2["survey_2pt_and_eb"]["stress_10x"]
    th = np.asarray(tp1["epoch_mismatch_gs04"]["gg"]["theta_arcmin"])
    r_ep1 = np.abs(tp1["epoch_mismatch_gs04"]["gg"]["dxi_plus_over_xip_ref"])
    r_pm1 = np.abs(tp1["pm_psf_smearing_coadd"]["gg"]["dxi_plus_over_xip_ref"])
    r_ep10 = np.abs(tp10["epoch_mismatch_gs04"]["gg"]["dxi_plus_over_xip_ref"])
    r_pm10 = np.abs(tp10["pm_psf_smearing_coadd"]["gg"]["dxi_plus_over_xip_ref"])

    ax.loglog(th, np.maximum(r_ep1, 1.0e-12), "o-", color="#1f77b4", lw=2.0, ms=5, label=r"Recipe B epoch offset 1× ($gs_{0.4}$)")
    ax.loglog(th, np.maximum(r_pm1, 1.0e-12), "s-", color="#d62728", lw=2.0, ms=5, label=r"Coadd PM PSF smearing 1×")
    ax.loglog(th, np.maximum(r_ep10, 1.0e-12), "o--", color="#1f77b4", alpha=0.55, lw=1.3, ms=4, label=r"Recipe B epoch offset 10× stress")
    ax.loglog(th, np.maximum(r_pm10, 1.0e-12), "s--", color="#d62728", alpha=0.55, lw=1.3, ms=4, label=r"Coadd PM PSF smearing 10× stress")
    ax.axhline(0.01, color="k", ls="--", lw=1.3, label=r"UNIONS $1\%$ $\Delta\xi_+/\xi_+$ budget")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]", fontsize=10)
    ax.set_ylabel(r"$|\Delta\xi_+(\theta)| / \xi_+^{\rm fid}(\theta)$", fontsize=10)
    ax.set_title(
        f"(d) Survey-Wide 2pt Closure & B-Mode Floor\n"
        f"1× max $|\\Delta\\xi_+/\\xi_+|$: epoch={tp1['epoch_mismatch_gs04']['gg']['max_abs_dxi_plus_over_xip']:.2e}, "
        f"PM-PSF={tp1['pm_psf_smearing_coadd']['gg']['max_abs_dxi_plus_over_xip']:.2e}",
        fontsize=10,
    )
    ax.legend(fontsize=7.8, frameon=True, loc="lower right")
    ax.grid(alpha=0.25, ls=":", which="both")

    fig.suptitle(
        "Curiosity Delta Burst 25: Multi-Epoch Coadd Smearing, Fake-Galaxy Leakage & UNIONS v2.2+ Shear Budget",
        fontsize=12.5,
        fontweight="bold",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2_PATH, dpi=180)
    plt.close(fig)


def main() -> None:
    s1 = json.loads(STAGE1_JSON.read_text())
    arr = np.load(STAGE1_NPZ)
    s2 = json.loads(STAGE2_JSON.read_text())
    make_figure1(s1, arr)
    make_figure2(s1, s2)
    print(f"Saved {FIG1_PATH} and {FIG2_PATH}")


if __name__ == "__main__":
    main()
