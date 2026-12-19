#!/usr/bin/env python3
"""Generate publication-quality figures for River 1 Wave 5:
1. r1_w5_real_star_psf_interp_bench.png
2. r1_w5_coadd_bmode_reproduction_and_mitigation.png
3. r1_w5_coadd_sizesplit_and_sharp_seeing.png

HARD BLINDING WALL: Strictly star/PSF diagnostics, pure B-modes, and mock simulations.
Zero real galaxy-galaxy E-modes or cosmology.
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
REAL_JSON = DATA_DIR / "r1_w5_real_star_psf_interp_bench.json"
MOCK_JSON = DATA_DIR / "r1_w5_coadd_sparse_psf_bmode_mock.json"

COLORS = {
    "psfex_deg3": "#c0392b",
    "psfex_deg2": "#e67e22",
    "static_res_deg1": "#1f77b4",
    "static_res_deg2_ridge": "#16a085",
    "static_res_rbf": "#8e44ad",
    "prod_psfex_ref_4x_stars": "#555555",
}
LABELS = {
    "psfex_deg3": "Per-CCD Poly deg-3 (PSFEx-like)",
    "psfex_deg2": "Per-CCD Poly deg-2 (PSFEx-like)",
    "static_res_deg1": "Static 40-CCD + deg-1 residual",
    "static_res_deg2_ridge": "Static 40-CCD + deg-2 ridge",
    "static_res_rbf": "Static 40-CCD + Matérn-3/2 RBF",
    "prod_psfex_ref_4x_stars": "Prod PSFEx ref (~4× stars)",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })


def plot_fig1_real_star_bench(real: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Controlled N_train scaling on 1,500 dense real CCDs
    ax = axes[0]
    sc = real["controlled_ntrain_scaling"]
    ngrid = np.array(sc["n_train_grid"], dtype=float)
    for m, mk in [("psfex_deg3", "o"), ("psfex_deg2", "s"), ("static_res_deg1", "^"), ("static_res_rbf", "D")]:
        y_de = [sc["curves"][str(int(n))][m]["sigma_de_mad"] for n in ngrid]
        ax.plot(ngrid, y_de, marker=mk, lw=2.2, ms=6.5, color=COLORS[m], label=LABELS[m])
    ax.axvspan(7.5, 20.0, color="#fdebd0", alpha=0.45, zorder=0, label="Sparse CCD (<20 stars)")
    ax.set_xlabel("Training stars per CCD ($N_{\\rm train}$)")
    ax.set_ylabel("Held-out $\\sigma_{\\rm MAD}(\\delta e)$")
    ax.set_title("A. Controlled $N_{\\rm train}$ Scaling (1,500 Real CCDs)")
    ax.set_xticks(ngrid)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Stratified real-star MAD(de) & edge overshoot across Q1, Sparse<20, Sharp<0.55", Sparse+Sharp, Q4
    ax = axes[1]
    strata = [
        ("star_density_Q1_sparsest", "Q1\nSparsest"),
        ("ccd_sparse_lt20", "CCD\n$N<20$"),
        ("sparse_lt20_and_sharp_lt0p55", "Sparse &\n$<0.55''$"),
        ("seeing_sharp_lt0p55", "Sharp\n$<0.55''$"),
        ("star_density_Q4_densest", "Q4\nDensest"),
    ]
    x = np.arange(len(strata))
    w = 0.20
    plot_m = ["psfex_deg3", "psfex_deg2", "static_res_deg1", "static_res_rbf"]
    for i, m in enumerate(plot_m):
        vals = [real["strata_summary"][k]["methods"][m]["sigma_de_mad"] for k, _ in strata]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=COLORS[m], label=LABELS[m], edgecolor="white", lw=0.5)
    # Annotate Q1 reduction factor
    v_q1_d3 = real["strata_summary"]["star_density_Q1_sparsest"]["methods"]["psfex_deg3"]["sigma_de_mad"]
    v_q1_s1 = real["strata_summary"]["star_density_Q1_sparsest"]["methods"]["static_res_deg1"]["sigma_de_mad"]
    ax.annotate(
        f"{v_q1_d3 / v_q1_s1:.2f}× tighter\n(p95: 9.3×)",
        xy=(0 + 0.5 * w, v_q1_s1), xytext=(0.45, v_q1_d3 * 0.90),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.4),
        fontsize=8.8, fontweight="bold", color="#1f77b4",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in strata])
    ax.set_ylabel("Held-out $\\sigma_{\\rm MAD}(\\delta e)$")
    ax.set_title("B. Real UNIONS Reserve Stars (2.52M, 5-Fold Night CV)")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Real UNIONS reserve-star Rowe rho_1(theta) in Q1 sparsest vs Q4 densest
    ax = axes[2]
    rb = real["rowe_and_bmode_q1_vs_q4"]
    for m, ls in [("psfex_deg3", "-"), ("psfex_deg2", "--"), ("static_res_deg1", "-"), ("static_res_rbf", ":")]:
        r_q1 = rb["Q1_sparsest"][m]
        th = np.array(r_q1["theta_arcmin"])
        rho1 = np.abs(np.array(r_q1["rho1_xip"]))
        ax.loglog(th, rho1, ls=ls, lw=2.2, color=COLORS[m], label=f"Q1 {LABELS[m].split('(')[0].strip()}")
    # Reference Q4 static_res_deg1
    r_q4 = rb["Q4_densest"]["static_res_deg1"]
    ax.loglog(r_q4["theta_arcmin"], np.abs(r_q4["rho1_xip"]), ls="-.", lw=1.6, color="#2c3e50", alpha=0.8, label="Q4 Static + deg-1")
    ax.axvspan(0.5, 5.0, color="#fadbd8", alpha=0.4, zorder=0, label="Sub-5' B-mode band")
    ax.set_xlabel("Angular separation $\\theta$ [arcmin]")
    ax.set_ylabel("$|\\rho_1(\\theta)| = |\\langle \\delta e \\, \\delta e \\rangle_+|$")
    ax.set_title("C. Real Reserve-Star Rowe $\\rho_1(\\theta)$ (Q1 vs Q4)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.0)

    fig.suptitle(
        "River 1 Wave 5 · Real UNIONS MegaCam Sparse-Star & Sharp-Seeing PSF Interpolation (16,872 Exp, 433 Nights, Strictly Star-Only)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w5_real_star_psf_interp_bench.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_coadd_bmodes(real: dict, mock: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    pa = mock["part_a_coadd_bmode_mocks"]
    r_ap = np.array(pa["r_ap_arcmin"])

    # Panel A: 5-exposure dithered coadd mock <M_x^2(R)> (Q1 sparse 12 vs Q4 dense 80)
    ax = axes[0]
    m_r = r_ap >= 1.2
    for m, mk in [("psfex_deg3", "o"), ("psfex_deg2", "s"), ("static_res_deg1", "^"), ("static_res_rbf", "D")]:
        d_q1 = pa["regimes"]["Q1_sparse_12"]["methods"][m]
        y = np.maximum(np.array(d_q1["mx2_mean"])[m_r], 1e-10)
        ye = np.array(d_q1["mx2_se"])[m_r]
        ax.errorbar(r_ap[m_r], y, yerr=ye, marker=mk, lw=2.0, ms=5.5, capsize=2.5, color=COLORS[m], label=f"Q1 (12/CCD) {LABELS[m].split('(')[0].strip()}")
    d_q4 = pa["regimes"]["Q4_dense_80"]["methods"]["psfex_deg3"]
    ax.plot(r_ap[m_r], np.maximum(np.array(d_q4["mx2_mean"])[m_r], 1e-10), ls="--", lw=1.8, color="#2c3e50", label="Q4 (80/CCD) Poly deg-3")
    ax.axvline(3.2, color="#7f8c8d", ls=":", lw=1.4, label="MegaCam CCD half-width (3.2')")
    ax.axvspan(3.0, 4.2, color="#fadbd8", alpha=0.4, zorder=0, label="Delta Burst 7 B-mode peak")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 8e-4)
    ax.set_xlabel("Aperture radius $R$ [arcmin]")
    ax.set_ylabel("Coadd PSF-leakage $\\langle M_\\times^2(R) \\rangle$")
    ax.set_title("A. 5-Exp Coadd Mock B-Mode (48 Tiles, 33.3 deg$^2$)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.8)

    # Panel B: Pure B-mode bandpowers C_ell^BB from 48-tile coadd mocks
    ax = axes[1]
    ell = np.array(pa["ell_centers"])
    for m, mk in [("psfex_deg3", "o"), ("psfex_deg2", "s"), ("static_res_deg1", "^"), ("static_res_rbf", "D")]:
        d_q1 = pa["regimes"]["Q1_sparse_12"]["methods"][m]
        y = np.maximum(np.abs(np.array(d_q1["cl_bb_mean"])), 1e-15)
        ax.loglog(ell, ell * (ell + 1) * y / (2 * np.pi), marker=mk, lw=2.0, ms=5.5, color=COLORS[m], label=LABELS[m].split("(")[0].strip())
    d_q4_c = pa["regimes"]["Q4_dense_80"]["methods"]["psfex_deg3"]
    y4 = np.maximum(np.abs(np.array(d_q4_c["cl_bb_mean"])), 1e-15)
    ax.loglog(ell, ell * (ell + 1) * y4 / (2 * np.pi), ls="--", lw=1.8, color="#2c3e50", label="Q4 (80/CCD) Poly deg-3")
    ax.axvspan(889, 2121, color="#fadbd8", alpha=0.4, zorder=0, label="Burst 7 $C_\\ell^{BB}$ peak ($\\ell=889$–$2121$)")
    ax.set_xlabel("Multipole $\\ell$")
    ax.set_ylabel("$\\ell(\\ell+1)|C_\\ell^{BB}| / (2\\pi)$")
    ax.set_title("B. Coadd Mock Pure B-Mode Bandpowers $C_\\ell^{BB}$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.0)

    # Panel C: Real UNIONS reserve-star pure B-mode <M_x^2(R)> of de (Q1 sparsest & Sharp seeing)
    ax = axes[2]
    rb = real["rowe_and_bmode_q1_vs_q4"]
    r_real = np.array(rb["Q1_sparsest"]["psfex_deg3"]["r_ap_arcmin"])
    for m, mk in [("psfex_deg3", "o"), ("psfex_deg2", "s"), ("static_res_deg1", "^"), ("static_res_rbf", "D")]:
        dq = rb["Q1_sparsest"][m]
        y = np.maximum(np.array(dq["de_mx2"]), 1e-10)
        ye = np.array(dq["de_mx2_err"])
        ax.errorbar(r_real, y, yerr=ye, marker=mk, lw=2.0, ms=5.5, capsize=2.5, color=COLORS[m], label=f"Q1 {LABELS[m].split('(')[0].strip()}")
    dq4 = rb["Q4_densest"]["static_res_deg1"]
    ax.plot(r_real, np.maximum(dq4["de_mx2"], 1e-10), ls="-.", lw=1.7, color="#2c3e50", label="Q4 Static + deg-1")
    ax.axvspan(3.0, 4.2, color="#fadbd8", alpha=0.4, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 1e-4)
    ax.set_xlabel("Aperture radius $R$ [arcmin]")
    ax.set_ylabel("Real Reserve-Star $\\langle M_\\times^2(R) \\rangle_{\\delta e}$")
    ax.set_title("C. Real UNIONS Reserve-Star Pure B-Mode (Q1 vs Q4)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.0)

    fig.suptitle(
        "River 1 Wave 5 · Sub-5' B-Mode Reproduction in Sparse-Star Coadd Mocks & Real Reserve-Star Verification (Strictly Blind)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w5_coadd_bmode_reproduction_and_mitigation.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_sizesplit_and_edges(real: dict, mock: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Panel A: 5-exposure genshear smooth size-split CRN shift delta(Delta m) across sparse/dense PSF arms
    ax = axes[0]
    arms = mock["part_b_coadd_genshear_sizesplit"]["arms"]
    arm_order = [
        ("truth_zero_resid", "Truth\n(zero resid)", "#2c3e50"),
        ("Q1_sparse12_psfex_deg3", "Q1 (12/CCD)\nPoly deg-3", COLORS["psfex_deg3"]),
        ("Q1_sparse12_psfex_deg2", "Q1 (12/CCD)\nPoly deg-2", COLORS["psfex_deg2"]),
        ("Q1_sparse12_static_res_deg1", "Q1 (12/CCD)\nStatic+deg-1", COLORS["static_res_deg1"]),
        ("Q1_sparse12_static_res_rbf", "Q1 (12/CCD)\nStatic+RBF", COLORS["static_res_rbf"]),
        ("Q4_dense80_psfex_deg3", "Q4 (80/CCD)\nPoly deg-3", "#7f8c8d"),
    ]
    y_pos = np.arange(len(arm_order))
    dm_vals = [arms[k]["delta_m"] for k, _, _ in arm_order]
    dm_errs = [arms[k]["delta_m_err"] for k, _, _ in arm_order]
    crn_vals = [arms[k]["crn_shift_delta_m_vs_truth"] for k, _, _ in arm_order]
    cols = [c for _, _, c in arm_order]

    ax.axvline(0.0, color="#7f8c8d", ls="--", lw=1.2)
    ax.axvspan(-0.005, 0.005, color="#d5f5e3", alpha=0.45, label="$|\\Delta m| < 0.005$ target")
    for i, (dm, err, crn, col) in enumerate(zip(dm_vals, dm_errs, crn_vals, cols)):
        ax.errorbar(dm, i, xerr=err, fmt="o", ms=7.5, lw=2.2, capsize=4, color=col)
        if i > 0:
            ax.text(dm + err + 0.0008, i, f"CRN $\\delta(\\Delta m)={crn:+.4f}$", va="center", fontsize=8.5, color=col, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in arm_order])
    ax.invert_yaxis()
    ax.set_xlim(-0.028, 0.046)
    ax.set_xlabel("Smooth Stein size-split $\\Delta m = m_{\\rm large} - m_{\\rm small}$")
    ax.set_title("A. 5-Exp Coadd Mock Size-Split Residual (3,000 Gal/Arm, CRN)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: CCD-edge residual overshoot ratio (edge_frac < 0.12 vs interior) across strata
    ax = axes[1]
    strata = [
        ("star_density_Q1_sparsest", "Q1 Sparsest"),
        ("ccd_sparse_lt20", "CCD $N<20$"),
        ("sparse_lt20_and_sharp_lt0p55", "Sparse & $<0.55''$"),
        ("seeing_sharp_lt0p55", "Sharp $<0.55''$"),
        ("star_density_Q4_densest", "Q4 Densest"),
    ]
    x = np.arange(len(strata))
    w = 0.20
    for i, m in enumerate(["psfex_deg3", "psfex_deg2", "static_res_deg1", "static_res_rbf"]):
        ratios = [real["strata_summary"][k]["methods"][m]["edge_overshoot_de_ratio"] for k, _ in strata]
        ax.bar(x + (i - 1.5) * w, ratios, width=w, color=COLORS[m], label=LABELS[m].split("(")[0].strip(), edgecolor="white")
    ax.axhline(1.0, color="#2c3e50", ls="--", lw=1.2, label="Uniform (no edge overshoot)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in strata], rotation=12, ha="right")
    ax.set_ylim(0.0, 8.2)
    ax.set_ylabel("CCD Edge / Interior $\\sigma_{\\rm RMS}(\\delta e)$ Ratio")
    ax.set_title("B. CCD-Edge Runge Overshoot Elimination (Real UNIONS Stars)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.3)

    fig.suptitle(
        "River 1 Wave 5 · Coadd Size-Split Mitigation & Sharp-Seeing CCD-Edge Overshoot Elimination",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w5_coadd_sizesplit_and_sharp_seeing.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    real = json.loads(REAL_JSON.read_text())
    mock = json.loads(MOCK_JSON.read_text())
    p1 = plot_fig1_real_star_bench(real)
    p2 = plot_fig2_coadd_bmodes(real, mock)
    p3 = plot_fig3_sizesplit_and_edges(real, mock)
    print("Generated figures:")
    for p in (p1, p2, p3):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
