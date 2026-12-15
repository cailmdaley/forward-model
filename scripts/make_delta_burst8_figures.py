#!/usr/bin/env python3
"""Generate publication-grade figures for Curiosity Delta Burst 8:
Euclid Q1 (0.16") x UNIONS v2.0.0 (0.7") Unrecognized-Blend Forensics & Delta m_blend Forecast.

All figures are strictly blind (single-object morphology, cross-match counts, star-galaxy
PSF leakage alpha, and mock GalSim image simulations only).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst8_euclid_q1_blend_forensics.json")
DR1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst8_euclid_dr1_xval.json")
DATA_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst8_euclid_q1_blend_distributions.npz")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")


def set_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
        "savefig.bbox": "tight",
    })


def make_fig1_census(d: dict, dist: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # Panel A: f_blend by tomographic bin S1-S4
    ax = axes[0, 0]
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    w = 0.20

    u05 = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_005_w"] for b in bins]
    u05_e = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_005_w_err"] for b in bins]
    u10 = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_010_w"] for b in bins]
    u10_e = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_010_w_err"] for b in bins]
    u25 = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_025_w"] for b in bins]
    u25_e = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_025_w_err"] for b in bins]
    gs05 = [100 * d["census"]["by_tomo_bin"][b]["f_unrec_005_galstar_w"] for b in bins]
    r05 = [100 * d["census"]["by_tomo_bin"][b]["f_raw_005_w"] for b in bins]
    p05 = [100 * d["poisson_and_clustering"]["by_tomo"][b]["f_poisson_005_w"] for b in bins]

    ax.bar(x - w, u05, width=w, yerr=u05_e, color="#1f77b4", label=r"Unrec. $f_2/f_1 > 0.05$", capsize=3)
    ax.bar(x, u10, width=w, yerr=u10_e, color="#ff7f0e", label=r"Unrec. $f_2/f_1 > 0.10$", capsize=3)
    ax.bar(x + w, u25, width=w, yerr=u25_e, color="#2ca02c", label=r"Unrec. $f_2/f_1 > 0.25$", capsize=3)
    ax.plot(x - w, r05, "ko--", lw=1.4, ms=5, label=r"All Euclid pairs ($>0.05$)")
    ax.plot(x - w, p05, "s:", color="#d62728", lw=1.6, ms=5.5, label=r"EDF-N Poisson ($>0.05$)")
    ax.bar(x - w, gs05, width=w, color="#9467bd", alpha=0.85, label=r"Gal-star ($>0.05$)")

    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Weighted blend fraction $f_{\rm blend}$ [%]")
    ax.set_title("A. Euclid Q1 (0.16\") Unrecognized Blends across S1–S4")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    # Panel B: f_blend vs r-band magnitude & SNR
    ax = axes[0, 1]
    mag_keys = list(d["census"]["by_mag_r"].keys())
    mx = np.arange(len(mag_keys))
    m_u05 = [100 * d["census"]["by_mag_r"][k]["f_unrec_005_w"] for k in mag_keys]
    m_u05_e = [100 * d["census"]["by_mag_r"][k]["f_unrec_005_w_err"] for k in mag_keys]
    m_u10 = [100 * d["census"]["by_mag_r"][k]["f_unrec_010_w"] for k in mag_keys]
    m_u25 = [100 * d["census"]["by_mag_r"][k]["f_unrec_025_w"] for k in mag_keys]
    ax.errorbar(mx, m_u05, yerr=m_u05_e, fmt="o-", color="#1f77b4", lw=2, label=r"$f_2/f_1 > 0.05$")
    ax.plot(mx, m_u10, "s--", color="#ff7f0e", lw=1.8, label=r"$f_2/f_1 > 0.10$")
    ax.plot(mx, m_u25, "^:", color="#2ca02c", lw=1.8, label=r"$f_2/f_1 > 0.25$")
    ax.set_xticks(mx)
    ax.set_xticklabels([f"r={k}" for k in mag_keys], rotation=15)
    ax.set_ylabel(r"Weighted $f_{\rm unrec}$ [%]")
    ax.set_title("B. Unrecognized Blend Fraction vs r-band Magnitude (S1–S4)")
    ax.legend(loc="best")

    # Panel C: f_blend vs SIZE_RATIO (T/T_PSF) and Local Density Quintiles
    ax = axes[1, 0]
    sz_keys = list(d["census"]["by_size_ratio"].keys())
    sx = np.arange(len(sz_keys))
    s_u05 = [100 * d["census"]["by_size_ratio"][k]["f_unrec_005_w"] for k in sz_keys]
    s_u05_e = [100 * d["census"]["by_size_ratio"][k]["f_unrec_005_w_err"] for k in sz_keys]
    q_keys = list(d["census"]["by_local_density_quintile"].keys())
    q_u05 = [100 * d["census"]["by_local_density_quintile"][k]["f_unrec_005_w"] for k in q_keys]
    q_u05_e = [100 * d["census"]["by_local_density_quintile"][k]["f_unrec_005_w_err"] for k in q_keys]

    ax.errorbar(sx - 0.08, s_u05, yerr=s_u05_e, fmt="o-", color="#1f77b4", lw=2, label=r"By $T/T_{\rm PSF}$ bin")
    ax.errorbar(sx + 0.08, q_u05, yerr=q_u05_e, fmt="s--", color="#d62728", lw=2, label="By 30\" Euclid density quintile Q1–Q5")
    ax.set_xticks(sx)
    ax.set_xticklabels([f"{sk}\n({qk})" for sk, qk in zip(sz_keys, q_keys)], fontsize=8.5)
    ax.set_xlabel(r"$T/T_{\rm PSF}$ bin (top) / Local 30$''$ density quintile (bottom)")
    ax.set_ylabel(r"Weighted $f_{\rm unrec}$ ($f_2/f_1 > 0.05$) [%]")
    ax.set_title(r"C. Size ($T/T_{\rm PSF}$) and Local-Density Dependence")
    ax.legend(loc="upper left")

    # Panel D: Physical proof — Astrometric Centroid Pull toward Unrecognized Companion
    ax = axes[1, 1]
    pull = dist["centroid_pull"]
    fr = dist["dom_unrec_fr"]
    ok = np.isfinite(pull) & (np.abs(pull) < 0.8)
    ax.hist(pull[ok & (fr > 0.05) & (fr <= 0.25)], bins=50, density=True, histtype="step", lw=2,
            color="#1f77b4", label=r"$0.05 < f_2/f_1 \leq 0.25$")
    ax.hist(pull[ok & (fr > 0.25)], bins=50, density=True, histtype="stepfilled", alpha=0.35,
            color="#d62728", edgecolor="#d62728", lw=1.8, label=r"$f_2/f_1 > 0.25$")
    ax.axvline(0.0, color="k", ls=":", lw=1.2)
    med_hi = float(np.median(pull[ok & (fr > 0.25)]))
    med_lo = float(np.median(pull[ok & (fr > 0.05) & (fr <= 0.25)]))
    ax.axvline(med_lo, color="#1f77b4", ls="--", lw=1.5, label=f"Med (0.05–0.25): {med_lo:+.3f}\"")
    ax.axvline(med_hi, color="#d62728", ls="--", lw=1.5, label=f"Med (>0.25): {med_hi:+.3f}\"")
    ax.set_xlabel(r"Projected UNIONS centroid pull toward Euclid companion [arcsec]")
    ax.set_ylabel("Probability density")
    ax.set_title("D. Physical Proof: Centroid Pull Toward Unrecognized Companion")
    ax.legend(loc="upper right")

    fig.suptitle(
        f"Curiosity Delta Burst 8: Euclid Q1 (0.16\") × UNIONS v2.0.0 (0.7\") Unrecognized-Blend Census in EDF-N "
        f"(N={d['astrometry_qa']['n_matched']:,}, strictly blind)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout()
    out = FIG_DIR / "delta_burst8_edfn_blend_census.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2_clustering_and_leakage(d: dict, dr1: dict, dist: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # Panel A: Small-scale angular clustering excess 1 + w(theta)
    ax = axes[0]
    rp = d["poisson_and_clustering"]["radial_profile_S1_S4"]
    mids = [r["sep_mid"] for r in rp]
    w05 = [r["one_plus_w_005"] for r in rp]
    w10 = [r["one_plus_w_010"] for r in rp]
    ax.plot(mids, w05, "o-", color="#1f77b4", lw=2.2, ms=6.5, label=r"EDF-N Q1 / Poisson ($f_2/f_1 > 0.05$)")
    ax.plot(mids, w10, "s--", color="#d62728", lw=2.0, ms=6.0, label=r"EDF-N Q1 / Poisson ($f_2/f_1 > 0.10$)")
    ax.axvspan(0.2, 0.5, color="gray", alpha=0.14, label="Euclid MER deblend floor (<0.5\")")
    ax.axhline(1.0, color="k", ls=":", lw=1.4, label="Uncorrelated Poisson / Balrog (1.0)")
    ax.annotate(
        f"DR1 S4 (184 deg²):\n1+w = {dr1['poisson_and_clustering']['S4']['clustering_excess_ratio_raw_005']:.2f}×\n"
        f"phz same-z = {100*dr1['direct_photoz_pair_decomp']['S4']['f_same_z_005_w']:.1f}%",
        xy=(0.95, 1.98), xytext=(1.22, 1.72),
        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e7", ec="#d62728", alpha=0.92),
    )
    ax.set_xlabel(r"Euclid pair separation $\Delta\theta$ [arcsec]")
    ax.set_ylabel(r"Small-scale clustering excess $1 + w(\theta)$")
    ax.set_title(r"A. Real Sky vs Poisson Clustering ($<2''$)")
    ax.legend(loc="lower right", fontsize=8.2)

    # Panel B: Separation distribution EDF-N unrecognized blends vs 18-tile Balrog
    ax = axes[1]
    u_sep = dist["dom_unrec_sep"]
    b_sep = dist["balrog_d1"]
    bins_s = np.linspace(0.2, 2.0, 19)
    ax.hist(u_sep, bins=bins_s, density=True, histtype="stepfilled", alpha=0.35,
            color="#1f77b4", edgecolor="#1f77b4", lw=2.0, label="EDF-N Euclid Unrec. Blends")
    ax.hist(b_sep, bins=bins_s, density=True, histtype="step", lw=2.2, ls="--",
            color="#d62728", label="18-tile MegaCam Balrog (ground-det)")
    ax.set_xlabel(r"Companion separation $\Delta\theta$ [arcsec]")
    ax.set_ylabel("Normalized density")
    ax.set_title(r"B. Pair Separation $P(\Delta\theta)$: Real vs Balrog")
    ax.legend(loc="upper left")

    # Panel C: Strictly blind single-object PSF leakage alpha_blend vs alpha_iso
    ax = axes[2]
    ml = d["morphology_and_psf_leakage"]
    labels = ["DR1 S1–S4\n(184 deg²)", "Q1 S1–S4\n(27 deg²)", "r=22–23", "r=23–24", "r>24"]
    x = np.arange(len(labels))
    a_iso = [
        dr1["psf_leakage_S1_S4"]["iso"]["alpha"],
        ml["S1_S4_iso"]["alpha"],
        ml["by_mag_r_all_cal"]["22-23.0"]["iso"]["alpha"],
        ml["by_mag_r_all_cal"]["23-24.0"]["iso"]["alpha"],
        ml["by_mag_r_all_cal"]["24-25.5"]["iso"]["alpha"],
    ]
    a_iso_e = [
        dr1["psf_leakage_S1_S4"]["iso"]["alpha_err"],
        ml["S1_S4_iso"]["alpha_err"],
        ml["by_mag_r_all_cal"]["22-23.0"]["iso"]["alpha_err"],
        ml["by_mag_r_all_cal"]["23-24.0"]["iso"]["alpha_err"],
        ml["by_mag_r_all_cal"]["24-25.5"]["iso"]["alpha_err"],
    ]
    a_bl = [
        dr1["psf_leakage_S1_S4"]["unrec_005"]["alpha"],
        ml["S1_S4_unrec_005"]["alpha"],
        ml["by_mag_r_all_cal"]["22-23.0"]["unrec_005"]["alpha"],
        ml["by_mag_r_all_cal"]["23-24.0"]["unrec_005"]["alpha"],
        ml["by_mag_r_all_cal"]["24-25.5"]["unrec_005"]["alpha"],
    ]
    a_bl_e = [
        dr1["psf_leakage_S1_S4"]["unrec_005"]["alpha_err"],
        ml["S1_S4_unrec_005"]["alpha_err"],
        ml["by_mag_r_all_cal"]["22-23.0"]["unrec_005"]["alpha_err"],
        ml["by_mag_r_all_cal"]["23-24.0"]["unrec_005"]["alpha_err"],
        ml["by_mag_r_all_cal"]["24-25.5"]["unrec_005"]["alpha_err"],
    ]

    ax.errorbar(x - 0.12, a_iso, yerr=a_iso_e, fmt="o", color="#2ca02c", ms=6.5, capsize=3, label="Isolated (Euclid clean)")
    ax.errorbar(x + 0.12, a_bl, yerr=a_bl_e, fmt="s", color="#d62728", ms=6.5, capsize=3, label=r"Unrec. blend ($f_2/f_1 > 0.05$)")
    ax.axvline(1.5, color="gray", ls="--", lw=1.0)
    ax.axhline(0.0, color="k", ls=":", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel(r"Single-object PSF leakage $\alpha$")
    ax.set_title(r"C. Blind PSF Leakage $\alpha_{\rm blend}$ vs $\alpha_{\rm iso}$")
    ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "Curiosity Delta Burst 8: Small-Scale Clustering (Q1 + DR1 184 deg²) vs Balrog & Blind PSF Leakage",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = FIG_DIR / "delta_burst8_clustering_vs_balrog_and_leakage.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3_dm_forecast(d: dict, dr1: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    bins = ["S1", "S2", "S3", "S4"]
    x = np.arange(len(bins))
    fc = d["delta_m_blend_forecast"]

    # Panel A: Per-blend Delta m in 90-deg CRN GalSim sims
    ax = axes[0]
    dm_sz = [100 * fc[b]["per_blend_delta_m_same_z"] for b in bins]
    dm_sz_e = [100 * fc[b]["per_blend_delta_m_same_z_err"] for b in bins]
    dm_dz = [100 * fc[b]["per_blend_delta_m_diff_z"] for b in bins]
    dm_dz_e = [100 * fc[b]["per_blend_delta_m_diff_z_err"] for b in bins]
    dm_gs = [100 * fc[b]["per_blend_delta_m_gal_star"] for b in bins]
    dm_gs_e = [100 * fc[b]["per_blend_delta_m_gal_star_err"] for b in bins]

    ax.errorbar(x - 0.15, dm_sz, yerr=dm_sz_e, fmt="o-", color="#2ca02c", lw=2, capsize=3, label=r"Same-$z$ physical pair (both sheared)")
    ax.errorbar(x, dm_dz, yerr=dm_dz_e, fmt="s-", color="#d62728", lw=2, capsize=3, label=r"Diff-$z$ projection ($g_2=0$)")
    ax.errorbar(x + 0.15, dm_gs, yerr=dm_gs_e, fmt="^-", color="#9467bd", lw=2, capsize=3, label=r"Gal-star blend ($g_{\star}=0$)")
    ax.axhline(0.0, color="k", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Per-blend shear bias $\Delta m_{\rm per\text{-}blend}$ [%]")
    ax.set_title(r"A. 90° CRN GalSim Per-Blend Response (EDF-N Empirical Pairs)")
    ax.legend(loc="best")

    # Panel B: Net population-level UNIONS Delta m_blend(S1-S4) forecast
    ax = axes[1]
    net_fid = [1e3 * fc[b]["net_delta_m_fiducial"] for b in bins]
    net_fid_e = [1e3 * fc[b]["net_delta_m_fiducial_err"] for b in bins]
    net_dz = [1e3 * fc[b]["net_delta_m_all_diff_z"] for b in bins]
    net_sz = [1e3 * fc[b]["net_delta_m_all_same_z"] for b in bins]
    # DR1 photo-z-informed forecast using direct DR1 f_same_z(|dz|/(1+z)<0.05)
    net_dr1_phz = []
    for b in bins:
        fsz = dr1["direct_photoz_pair_decomp"][b]["f_same_z_005_w"]
        fgg = fc[b]["f_unrec_005_galgal_w"]
        fgs = fc[b]["f_unrec_005_galstar_w"]
        val = fgg * (fsz * fc[b]["per_blend_delta_m_same_z"] + (1.0 - fsz) * fc[b]["per_blend_delta_m_diff_z"]) + fgs * fc[b]["per_blend_delta_m_gal_star"]
        net_dr1_phz.append(1e3 * val)

    ax.fill_between(x, net_dz, net_sz, color="#1f77b4", alpha=0.16, label=r"Bracket: 100% diff-$z$ to 100% same-$z$")
    ax.errorbar(x, net_fid, yerr=net_fid_e, fmt="o-", color="#1f77b4", lw=2.2, ms=6.5, capsize=4,
                label=r"Clustering-excess split ($1+w$)")
    ax.plot(x, net_dr1_phz, "D-", color="#ff7f0e", lw=2.4, ms=7,
            label=r"DR1 photo-$z$ split ($|\Delta z|/(1+z)<0.05$)")
    ax.axhspan(-5.0, 5.0, color="gray", alpha=0.10, label=r"$\pm 5\times 10^{-3}$ calibration reference")
    ax.axhline(0.0, color="k", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Net UNIONS $\Delta m_{\rm blend}$ [$\times 10^{-3}$]")
    ax.set_title(r"B. Forecast UNIONS $\Delta m_{\rm blend}(z_{\rm bin})$ (Q1 + DR1 photo-$z$)")
    ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "Curiosity Delta Burst 8: narcissus 90° CRN Image-Sim Multiplicative Shear Bias Forecast",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out = FIG_DIR / "delta_burst8_narcissus_dm_blend_forecast.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_JSON) as f:
        d = json.load(f)
    with open(DR1_JSON) as f:
        dr1 = json.load(f)
    dist = dict(np.load(DATA_NPZ))
    f1 = make_fig1_census(d, dist)
    f2 = make_fig2_clustering_and_leakage(d, dr1, dist)
    f3 = make_fig3_dm_forecast(d, dr1)
    print(f"Wrote figures:\n  {f1}\n  {f2}\n  {f3}")


if __name__ == "__main__":
    main()
