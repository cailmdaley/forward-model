#!/usr/bin/env python3
"""Generate publication-grade figures for River 1 Wave 3.

HARD BLINDING WALL: Strictly mock image simulations and real MegaCam reserve-star PSF
diagnostics + mock cosmic-shear propagation. Zero real galaxy shear or cosmology.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE_PATH = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river1-w3/docs/assets/narcissus.mplstyle")
P1_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_strata.json")
P2_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_megacam_dome_psf_60exp.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")


def plot_pillar1() -> Path:
    d = json.loads(P1_JSON.read_text())
    sc = d["scenarios"]

    # Panel A: SNR, seeing, and blending strata
    rows_a = [
        ("0.65\" Iso (All SNR)", sc["seeing065_isolated"]["snr_strata"]["snr_all"]),
        ("0.65\" Iso (Faint 10–22)", sc["seeing065_isolated"]["snr_strata"]["snr_faint"]),
        ("0.65\" Iso (Bright 22–500)", sc["seeing065_isolated"]["snr_strata"]["snr_bright"]),
        ("0.65\" Blend (All SNR)", sc["seeing065_blended"]["snr_strata"]["snr_all"]),
        ("0.65\" Blend (Faint 10–22)", sc["seeing065_blended"]["snr_strata"]["snr_faint"]),
        ("0.65\" Blend (Bright 22–500)", sc["seeing065_blended"]["snr_strata"]["snr_bright"]),
        ("0.55\" Good Seeing (Iso)", sc["seeing055_isolated"]["snr_strata"]["snr_all"]),
        ("0.55\" Good Seeing (Blend)", sc["seeing055_blended"]["snr_strata"]["snr_all"]),
        ("0.85\" Poor Seeing (Iso)", sc["seeing085_isolated"]["snr_strata"]["snr_all"]),
        ("0.85\" Poor Seeing (Blend)", sc["seeing085_blended"]["snr_strata"]["snr_all"]),
    ]

    # Panel B: Injected MegaCam PSF-size residuals (raw PSFEx vs Delta Burst 4 static-corrected)
    rows_b = [
        ("Zero PSF dT/T (Iso)", sc["seeing065_isolated"]["snr_strata"]["snr_all"]),
        ("Raw PSFEx dT/T (Iso)", sc["psfres_raw_psfex_isolated"]["snr_strata"]["snr_all"]),
        ("DB4 Static Corr (Iso)", sc["psfres_static_corr_isolated"]["snr_strata"]["snr_all"]),
        ("Zero PSF dT/T (Blend)", sc["seeing065_blended"]["snr_strata"]["snr_all"]),
        ("Raw PSFEx dT/T (Blend)", sc["psfres_raw_psfex_blended"]["snr_strata"]["snr_all"]),
        ("DB4 Static Corr (Blend)", sc["psfres_static_corr_blended"]["snr_strata"]["snr_all"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A
    ax = axes[0]
    y_a = np.arange(len(rows_a))[::-1]
    ax.axvspan(-0.005, 0.005, color="#2a9d8f", alpha=0.14, label=r"$|\Delta m| < 0.005$ target")
    ax.axvline(0.0, color="0.3", lw=0.9, ls="--")
    for idx, (lab, r) in enumerate(rows_a):
        yi = y_a[idx]
        ax.errorbar(r["m_small"], yi + 0.18, xerr=r["m_small_err"], fmt="o", ms=5.5, color="#264653", label=r"$m_{\rm small}$" if idx == 0 else None)
        ax.errorbar(r["m_large"], yi, xerr=r["m_large_err"], fmt="s", ms=5.5, color="#e76f51", label=r"$m_{\rm large}$" if idx == 0 else None)
        ax.errorbar(r["delta_m"], yi - 0.18, xerr=r["delta_m_err"], fmt="D", ms=5.5, color="#2a9d8f", label=r"$\Delta m = m_{\rm large} - m_{\rm small}$" if idx == 0 else None)
    ax.set_yticks(y_a)
    ax.set_yticklabels([r[0] for r in rows_a], fontsize=9)
    ax.set_xlabel(r"Multiplicative bias $m$, $\Delta m$ (genshear smooth Stein split)")
    ax.set_title("A. genshear Smooth Size-Split Across SNR, Seeing & Blending Strata")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: CRN PSF-size-residual differential shift δm and additive leakage c1 (Raw PSFEx vs DB4 Static)
    ax2 = axes[1]
    base_iso = sc["seeing065_isolated"]["snr_strata"]["snr_all"]
    base_bld = sc["seeing065_blended"]["snr_strata"]["snr_all"]
    crn_rows = [
        ("Raw PSFEx (Iso)", sc["psfres_raw_psfex_isolated"]["snr_strata"]["snr_all"], base_iso),
        ("DB4 Static (Iso)", sc["psfres_static_corr_isolated"]["snr_strata"]["snr_all"], base_iso),
        ("Raw PSFEx (Blend)", sc["psfres_raw_psfex_blended"]["snr_strata"]["snr_all"], base_bld),
        ("DB4 Static (Blend)", sc["psfres_static_corr_blended"]["snr_strata"]["snr_all"], base_bld),
    ]
    y_b = np.arange(len(crn_rows))[::-1]
    ax2.axvspan(-0.005, 0.005, color="#2a9d8f", alpha=0.14, label=r"$|\delta(\Delta m)| < 0.005$ target")
    ax2.axvline(0.0, color="0.3", lw=0.9, ls="--")
    for idx, (lab, r, b) in enumerate(crn_rows):
        yi = y_b[idx]
        dm_sm = r["m_small"] - b["m_small"]
        dm_lg = r["m_large"] - b["m_large"]
        ddm = r["delta_m"] - b["delta_m"]
        dc1_sm = 1e3 * (r["c1_small"] - b["c1_small"])
        dc1_lg = 1e3 * (r["c1_large"] - b["c1_large"])
        ax2.plot(dm_sm, yi + 0.18, "o", ms=7, color="#264653", label=r"$\delta m_{\rm small}$ (CRN)" if idx == 0 else None)
        ax2.plot(dm_lg, yi, "s", ms=7, color="#e76f51", label=r"$\delta m_{\rm large}$ (CRN)" if idx == 0 else None)
        ax2.plot(ddm, yi - 0.18, "D", ms=7.5, color="#2a9d8f", label=r"$\delta(\Delta m)$ (CRN)" if idx == 0 else None)
        ax2.annotate(
            rf"$\delta(\Delta m)={ddm:+.4f}$" + "\n" + rf"$\delta c_1=({dc1_sm:+.2f},{dc1_lg:+.2f})\times 10^{{-3}}$",
            xy=(max(dm_sm, dm_lg, ddm, 0.002) + 0.0015, yi),
            va="center",
            fontsize=7.6,
            color="0.15",
        )
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([r[0] for r in crn_rows], fontsize=9)
    ax2.set_xlabel(r"CRN PSF-induced shift $\delta m$, $\delta(\Delta m)$ vs zero PSF residual")
    ax2.set_title("B. Injected MegaCam PSF-Size Residuals (Raw PSFEx vs DB4 Static)")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=8.0, frameon=True)
    ax2.grid(axis="x", alpha=0.25)
    lo, hi = ax2.get_xlim()
    ax2.set_xlim(min(lo, -0.022), max(hi, 0.018) + 0.018)

    fig.suptitle(
        f"River 1 Wave 3 (Strictly Mock UNIONS r-band, {d['config']['n_pairs']:,} 90° pairs/arm): "
        f"genshear Smooth Stein Size-Split Calibration",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "r1_w3_genshear_sizesplit_strata.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_pillar2() -> Path:
    d = json.loads(P2_JSON.read_text())
    exps = d["exposures"]
    dimm = np.array([e["dimm_arcsec"] for e in exps])
    am = np.array([e["airmass"] for e in exps])
    az = np.array([e["domeaz_deg"] for e in exps])
    r_atm = np.array([e["ratio_T_atm_only"] for e in exps])
    r_const = np.array([e["ratio_T_const_dome"] for e in exps])
    r_cond = np.array([e["ratio_T_cond_grid"] for e in exps])
    r_cond_tpl = np.array([e["ratio_T_cond_grid_tpl"] for e in exps])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Panel A: T_model / T_real vs DIMM seeing across 60 real exposures (strictly OOF)
    ax = axes[0]
    ax.axhline(1.0, color="0.25", lw=1.0, ls="--")
    ax.axhspan(0.9, 1.1, color="#2a9d8f", alpha=0.10)
    ax.scatter(dimm, r_atm, s=26, alpha=0.55, color="#8d99ae", marker="^", label=f"Atm-only (med={np.median(r_atm):.2f})")
    ax.scatter(dimm, r_const, s=26, alpha=0.55, color="#e9c46a", marker="s", label=f"Const dome OOF (med={np.median(r_const):.2f})")
    ax.scatter(dimm, r_cond, s=34, alpha=0.85, color="#2a9d8f", marker="o", label=f"Cond GriddedPsf OOF (med={np.median(r_cond):.2f})")
    ax.set_xlabel("MKWC DIMM seeing [arcsec]")
    ax.set_ylabel(r"Exposure median $T_{\rm model} / T_{\rm real}$")
    ax.set_title("A. 60 Real Exposures: Size Recovery vs DIMM (5-Fold Night CV)")
    ax.set_ylim(0.25, 2.05)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Conditioned GriddedPsfField T/T_real vs airmass colored by azimuth/rotator angle
    ax = axes[1]
    ax.axhline(1.0, color="0.25", lw=1.0, ls="--")
    ax.axhspan(0.9, 1.1, color="#2a9d8f", alpha=0.10)
    sc_plot = ax.scatter(am, r_cond_tpl, c=az, cmap="twilight", vmin=0, vmax=360, s=42, edgecolors="0.2", lw=0.4)
    cb = plt.colorbar(sc_plot, ax=ax, pad=0.02)
    cb.set_label("Dome / Rotator Azimuth [deg]", fontsize=8.5)
    ts = d["exposure_T_ratio_summary"]["cond_gridded_psf_plus_static_oof"]
    es = d["exposure_e_rms_summary"]
    ax.text(
        0.04, 0.05,
        f"OOF T/T_real = {ts['median']:.3f} (IQR {ts['iqr']:.3f})\n"
        f"Real e_rms = {es['real_e_rms_median']:.4f}, Sim = {es['sim_grid_e_rms_median']:.4f}\n"
        f"Resid e_rms = {es['resid_e_rms_grid_plus_static_median']:.4f}",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.92),
    )
    ax.set_xlabel("Airmass $X = \\sec z$")
    ax.set_ylabel(r"$T_{\rm cond+static} / T_{\rm real}$ (OOF)")
    ax.set_title("B. Stability vs Airmass & Dome Azimuth (No Ad-Hoc Rescaling)")
    ax.set_ylim(0.55, 1.55)
    ax.grid(alpha=0.25)

    # Panel C: Strictly mock cosmic-shear Delta S8 (PSFEx raw vs DB4 size-only static template on 60 exposures)
    ax = axes[2]
    s8 = d["mock_cosmic_shear"]["s8_bias"]
    alphas = ["alpha_0.01", "alpha_0.02", "alpha_0.05"]
    a_labels = [r"$\alpha=0.01$", r"$\alpha=0.02$", r"$\alpha=0.05$"]
    x_pos = np.arange(len(alphas))
    raw_sz = [s8["raw_psfex"][a]["delta_S8_size_sigma"] for a in alphas]
    cor_sz = [s8["psfex_size_static"][a]["delta_S8_size_sigma"] for a in alphas]
    w = 0.35
    ax.axhline(0.0, color="0.25", lw=0.9)
    ax.axhspan(-0.5, 0.5, color="#2a9d8f", alpha=0.12, label=r"$|\Delta S_8| < 0.5\sigma$")
    ax.bar(x_pos - w / 2, raw_sz, width=w, color="#e76f51", label="Raw PSFEx (size terms $\\rho_{3..5}$)")
    ax.bar(x_pos + w / 2, cor_sz, width=w, color="#2a9d8f", label="PSFEx + OOF DB4 Size Static")
    for xi, rv, cv in zip(x_pos, raw_sz, cor_sz):
        ax.text(xi - w / 2, rv - 0.15 if rv < 0 else rv + 0.12, f"{rv:+.2f}σ", ha="center", va="top" if rv < 0 else "bottom", fontsize=7.5)
        ax.text(xi + w / 2, cv - 0.15 if cv < 0 else cv + 0.12, f"{cv:+.2f}σ", ha="center", va="top" if cv < 0 else "bottom", fontsize=7.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(a_labels, fontsize=8.5)
    ax.set_ylabel(r"Mock UNIONS Size-Term $\Delta S_8 / \sigma_{S_8}$")
    ax.set_title("C. 60-Exp Rowe $\\rho_3$–$\\rho_5$ Propagated to Mock $\\Delta S_8$")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    dm = d["fitted_dome_model"]
    fig.suptitle(
        f"River 1 Wave 3 (Strictly Star/Mock-Based, 60 Real MegaCam Exposures, {d['config']['n_stars_total']:,} Reserve Stars): "
        f"atm_scale={dm['atm_scale']:.2f}, FWHM_dome0={dm['fwhm_dome0_arcsec']:.2f}\"",
        fontsize=11.0,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "r1_w3_megacam_dome_psf_60exp.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_pillar1()
    p2 = plot_pillar2()
    print(f"Wrote figures:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
