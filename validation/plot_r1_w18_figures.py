#!/usr/bin/env python3
"""River 1 Wave 18: Generate 2 publication-grade PNG figures:
  1. r1_w18_recipe_b_static_registration_closure.png
  2. r1_w18_unified_v22_genshear_scorecard.png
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

S1_JSON = DATA_DIR / "r1_w18_recipe_b_static_reg_benchmark.json"
S1_NPZ = DATA_DIR / "r1_w18_recipe_b_static_reg_arrays.npz"
S2_JSON = DATA_DIR / "r1_w18_unified_v22_balrog_closure.json"


def make_figure1_registration() -> None:
    with open(S1_JSON) as f:
        s1 = json.load(f)
    arr = np.load(S1_NPZ)
    dt = np.asarray(arr["tile_dt"], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
    plt.subplots_adjust(wspace=0.28, bottom=0.15, top=0.86, left=0.06, right=0.98)

    # Panel A: Per-tile residual parallel to Galactic antapex vs dt_Euclid
    ax = axes[0]
    styles = [
        ("baseline_star_shift", "Baseline: unprop. stars (broken)", "#d62728", "o", 0.35),
        ("fix_b_dipole_debiased_stars", "Fix B: solar-reflex debiased stars", "#ff7f0e", "s", 0.35),
        ("fix_a_static_galaxy_nodcr", "Fix A (no DCR): static DR1 galaxies", "#9467bd", "^", 0.35),
        ("fix_a_static_galaxy", "Fix A (+DCR): static DR1 galaxies", "#1f77b4", "D", 0.45),
    ]
    x_line = np.linspace(float(np.min(dt)), float(np.max(dt)), 50)
    for key, label, col, mk, alp in styles:
        y = np.asarray(arr[f"{key}_par"], dtype=np.float64)
        ax.scatter(dt, y, s=9, alpha=alp, color=col, marker=mk, edgecolors="none")
        fit = s1["methods"][key]["par_vs_dt"]
        y_line = fit["intercept"] + fit["slope"] * x_line
        ax.plot(
            x_line, y_line, color=col, lw=2.2,
            label=f"{label}\n({fit['slope']:+.2f}±{fit['err_slope']:.2f} mas/yr)",
        )
    ax.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax.set_xlabel(r"Epoch gap $\Delta t = t_{\rm Euclid\ DR1} - t_{\rm UNIONS}$ [yr]")
    ax.set_ylabel(r"Held-out tile residual $\Delta x_{\parallel}$ (antapex) [mas]")
    ax.set_title(f"A. {s1['metadata']['n_tiles_common']}-Tile Solar-Reflex Drift Collapse")
    ax.set_ylim(-28, 36)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel B: Propagated |Delta c| vs UNIONS 3e-4 budget (median & p95 old tiles)
    ax = axes[1]
    order = [
        ("baseline_star_shift", "Broken\nStars"),
        ("fix_b_dipole_debiased_stars", "Fix B\nDipole"),
        ("fix_a_static_galaxy_nodcr", "Fix A\n(no DCR)"),
        ("fix_a_static_galaxy", "Fix A\n(+ DCR)"),
    ]
    x = np.arange(len(order) + 1)
    dc_med = [max(s1["methods"][k]["abs_dc_median_dt"], 1e-7) for k, _ in order] + [
        max(s1["ground_coepoch_immunity"].get("implied_dc_median", 1e-7), 1e-7)
    ]
    dc_p95 = [max(s1["methods"][k]["abs_dc_p95_dt"], 1e-7) for k, _ in order] + [
        max(s1["ground_coepoch_immunity"].get("implied_dc_p95", 1e-7), 1e-7)
    ]
    labels_b = [lbl for _, lbl in order] + ["Ground\nCo-epoch"]
    w = 0.36
    ax.bar(x - w / 2, dc_med, width=w, color="#4c78a8", label="Median UNIONS (4.15 yr)")
    ax.bar(x + w / 2, dc_p95, width=w, color="#e45756", label="p95 Old Tiles (7.23 yr)")
    ax.axhline(3.0e-4, color="k", ls="--", lw=1.6, label=r"UNIONS $|\Delta c|$ budget ($3\times10^{-4}$)")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 5e-3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=8.3)
    ax.set_ylabel(r"Propagated fixed-centroid $|\Delta c|$ (`gs_0.4_smooth`)")
    ax.set_title("B. Additive Shear Budget Closure")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Fix A sparse-tile sample-size noise penalty & RMS scatter
    ax = axes[2]
    sp = s1["sparse_tile_penalty_fix_a"]
    keys_sp = list(sp.keys())
    x_sp = np.arange(len(keys_sp))
    med_r = [sp[k]["median_rad_mas"] for k in keys_sp]
    p95_r = [sp[k]["p95_rad_mas"] for k in keys_sp]
    cnts = [sp[k]["n_tiles"] for k in keys_sp]
    labels_sp = [f"{k.replace('ngal_', '').replace('_', '–').replace('ge–', '≥')}\n(n={c})" for k, c in zip(keys_sp, cnts)]
    ax.bar(x_sp - 0.18, med_r, width=0.35, color="#1f77b4", label="Median tile residual [mas]")
    ax.bar(x_sp + 0.18, p95_r, width=0.35, color="#aec7e8", label="p95 tile residual [mas]")
    ax.axhline(11.2, color="#d62728", ls=":", lw=1.5, label="3e-4 budget equiv. (11.2 mas)")
    ax.set_xticks(x_sp)
    ax.set_xticklabels(labels_sp, fontsize=8.2)
    ax.set_xlabel(r"Training static DR1 galaxies per tile ($N_{\rm gal,train}$)")
    ax.set_ylabel("Held-out radial tile residual [mas]")
    ax.set_title("C. Fix A Sparse-Tile Noise Penalty")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"River 1 Wave 18: Static-Galaxy Recipe B Registration Closure Across {s1['metadata']['n_tiles_common']} Euclid DR1 Wide North Tiles",
        fontsize=12.5, fontweight="bold",
    )
    out_path = FIG_DIR / "r1_w18_recipe_b_static_registration_closure.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_figure2_scorecard() -> None:
    with open(S2_JSON) as f:
        s2 = json.load(f)
    sc = s2["scorecard"]
    ct = s2["nonlinear_cross_terms"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=180)
    plt.subplots_adjust(wspace=0.30, bottom=0.20, top=0.85, left=0.06, right=0.98)

    configs = [
        ("mcal_psfex_fiducial", "mcal\n(psfex)"),
        ("mcal_static_gp8_v22", "mcal\n(v2.2+)"),
        ("gs_baseline_broken", "gs base\n(broken)"),
        ("gs_only_psf", "+PSF\nonly"),
        ("gs_only_reg_fixa", "+FixA\nonly"),
        ("gs_only_chrom", "+Chrom\nonly"),
        ("gs_only_weights", "+Wts\nonly"),
        ("gs_unified_v22_fixa", "gs v2.2+\n(Fix A)"),
        ("gs_unified_v22_oracle", "gs v2.2+\n(oracle)"),
    ]
    x = np.arange(len(configs))

    # Panel A: Multiplicative bias |m| vs 0.30% budget (pooled & error bars)
    ax = axes[0]
    m_vals = [sc[k]["pooled"]["m"] * 1e2 for k, _ in configs]
    m_errs = [sc[k]["pooled"]["m_err"] * 1e2 for k, _ in configs]
    colors = ["#7f7f7f", "#525252", "#d62728", "#ff9896", "#ffbb78", "#98df8a", "#c5b0d5", "#1f77b4", "#2ca02c"]
    ax.bar(x, m_vals, yerr=m_errs, capsize=3, color=colors, edgecolor="k", lw=0.6)
    ax.axhspan(-0.30, 0.30, color="#2ca02c", alpha=0.12, label="UNIONS ±0.30% budget")
    ax.axhline(0.30, color="#2ca02c", ls="--", lw=1.2)
    ax.axhline(-0.30, color="#2ca02c", ls="--", lw=1.2)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in configs], fontsize=7.5, rotation=20)
    ax.set_ylabel("Pooled multiplicative bias $m$ [%]")
    ax.set_title("A. End-to-End 20-Tile Balrog $m$")
    ax.legend(fontsize=8.0, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Additive shear |Delta c| (median & p95 old tiles) + FoM
    ax = axes[1]
    dc_med = [max(sc[k]["budget"]["abs_dc_median_tiles"], 1.1e-7) for k, _ in configs]
    dc_p95 = [max(sc[k]["budget"]["abs_dc_p95_tiles"], 1.1e-7) for k, _ in configs]
    w = 0.36
    ax.bar(x - w / 2, dc_med, width=w, color="#4c78a8", label="|Δc| median tiles")
    ax.bar(x + w / 2, dc_p95, width=w, color="#e45756", label="|Δc| p95 old tiles")
    ax.axhline(3.0e-4, color="k", ls="--", lw=1.5, label=r"UNIONS $3\times10^{-4}$ budget")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 6e-3)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in configs], fontsize=7.5, rotation=20)
    ax.set_ylabel(r"Propagated additive shear $|\Delta c|$")
    ax.set_title("B. Additive Shear & Epoch-Gap Closure")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 2D (S_8, Omega_m) FoM and non-linear cross-term check
    ax = axes[2]
    foms = [sc[k]["fisher"]["fom_s8_om"] for k, _ in configs]
    bars = ax.bar(x, foms, color=colors, edgecolor="k", lw=0.6)
    ax.set_ylim(1050, 1275)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in configs], fontsize=7.5, rotation=20)
    ax.set_ylabel(r"UNIONS 4-bin 2D $(S_8, \Omega_m)$ FoM")
    ax.set_title("C. Cosmology FoM & Cross-Term Audit")
    ax.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, foms):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 4, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2)

    ct_m = ct["pooled_shear"]["m"]["nonlinear_cross_term"]
    ct_c1 = ct["pooled_shear"]["c1"]["nonlinear_cross_term"]
    ct_fom = ct["fisher_fom"]["fom_s8_om"]["nonlinear_cross_term"]
    ax.text(
        0.03, 0.96,
        f"4-upgrade cross-terms:\n"
        f"Δm_cross = {ct_m:+.4f}, Δc1_cross = {ct_c1:+.1e}\n"
        f"ΔFoM_cross = {ct_fom:+.1f} (-0.65%)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="#888"),
    )

    gain = s2["headline_gains"]["gs_v22_vs_mcal_psfex_fom_gain_pct"]
    fig.suptitle(
        f"River 1 Wave 18: Unified UNIONS v2.2+ Decoupled genshear Stack Closure (20-Tile Real-Sky Balrog, +{gain:.1f}% FoM vs mcal)",
        fontsize=12.2, fontweight="bold",
    )
    out_path = FIG_DIR / "r1_w18_unified_v22_genshear_scorecard.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_figure1_registration()
    make_figure2_scorecard()
