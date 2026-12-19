#!/usr/bin/env python3
"""Generate publication-grade figures for Curiosity Delta Burst 15.

Reads strictly from Stage 1 (`burst15_weight_edges_and_stars.json`,
`burst15_real_edge_stamps.npz`) and Stage 2 (`burst15_nexp_shear_sims.json`)
and writes 3 PNGs to `/project/6001537/cmurray/holiday_watershed/figures/`:
  1. `delta_burst15_nexp_footprint_geometry.png`
  2. `delta_burst15_psf_star_edge_residuals.png`
  3. `delta_burst15_mock_shear_bias.png`

HARD BLINDING WALL: Strictly weight maps, PSF stars, and injected mocks (ZERO real galaxy shear).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
STAGE1_JSON = DELTA_DIR / "burst15_weight_edges_and_stars.json"
STAGE1_NPZ = DELTA_DIR / "burst15_real_edge_stamps.npz"
STAGE2_JSON = DELTA_DIR / "burst15_nexp_shear_sims.json"


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 160,
        "savefig.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def make_fig1_footprint_geometry(s1: dict, npz: np.lib.npyio.NpzFile) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1))
    extent = [0.0, 31.0, 0.0, 31.0]  # 10000 px * 0.18577" / 60 = 30.96 arcmin

    # Panel A: Weight map with detected vertical/horizontal macro steps
    w_ds = npz["viz_w_ds"]
    med_w = float(np.median(w_ds[w_ds > 0]))
    w_norm = np.where(w_ds > 0, w_ds / med_w, np.nan)
    im0 = axes[0].imshow(w_norm, origin="lower", extent=extent, cmap="viridis", vmin=0.35, vmax=1.85)
    ev = npz["viz_edge_v_ds"]
    eh = npz["viz_edge_h_ds"]
    yy, xx = np.mgrid[0:w_ds.shape[0], 0:w_ds.shape[1]]
    sc = 31.0 / w_ds.shape[0]
    axes[0].scatter(xx[ev] * sc, yy[ev] * sc, s=0.35, c="#ff3b30", alpha=0.75, label="Vertical (N–S) step", rasterized=True)
    axes[0].scatter(xx[eh] * sc, yy[eh] * sc, s=0.35, c="#00e5ff", alpha=0.85, label="Horizontal (E–W) step", rasterized=True)
    axes[0].set_title(f"Real UNIONS Coadd Weight Map ({s1['viz_tile']})")
    axes[0].set_xlabel("X [arcmin] (E–W)")
    axes[0].set_ylabel("Y [arcmin] (N–S)")
    axes[0].grid(False)
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
    cb0.set_label(r"$W(x,y) / \mathrm{median}(W)$")
    axes[0].legend(loc="upper right", markerscale=8, framealpha=0.88)

    # Panel B: Distance-to-edge map
    d_ds = np.clip(npz["viz_dist_any_ds"], 0.0, 15.0)
    im1 = axes[1].imshow(d_ds, origin="lower", extent=extent, cmap="magma_r", vmin=0.0, vmax=15.0)
    axes[1].set_title(r"Distance to Nearest Macro $N_{\rm exp}$ Step ($d_{\rm edge}$)")
    axes[1].set_xlabel("X [arcmin] (E–W)")
    axes[1].set_ylabel("Y [arcmin] (N–S)")
    axes[1].grid(False)
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)
    cb1.set_label(r"$d_{\rm edge}$ [arcsec] (capped at $15''$)")

    # Panel C: 24-tile UNIONS footprint cumulative area fraction
    r_keys = ["0.0", "1.0", "2.0", "3.0", "5.0", "10.0"]
    r_vals = np.array([float(k) for k in r_keys])
    for kind, label, color, ls in (
        ("frac_any", "Macro CCD-gap/dither: Any edge", "#1f2937", "-"),
        ("frac_vert", "Macro: Vertical (N–S) edge", "#d62728", "-"),
        ("frac_horiz", "Macro: Horizontal (E–W) edge", "#1f77b4", "-"),
    ):
        y = np.array([100.0 * s1["footprint_macro"][kind][k]["mean"] for k in r_keys])
        ye = np.array([100.0 * s1["footprint_macro"][kind][k]["se"] for k in r_keys])
        axes[2].plot(r_vals, y, marker="o", lw=2.2, color=color, ls=ls, label=label)
        axes[2].fill_between(r_vals, y - ye, y + ye, color=color, alpha=0.18)

    y_raw = np.array([100.0 * s1["footprint_raw"]["frac_any"][k]["mean"] for k in r_keys])
    axes[2].plot(r_vals, y_raw, marker="s", lw=1.5, color="#7f7f7f", ls="--", label="All raw weight steps (incl. bad cols/CRs)")
    axes[2].set_title(f"UNIONS Footprint Area Within $d_{{\\rm edge}}$ ({s1['n_tiles']} Tiles)")
    axes[2].set_xlabel(r"Distance threshold $r$ [arcsec]")
    axes[2].set_ylabel(r"Footprint area fraction $f(d_{\rm edge} \leq r)$ [%]")
    axes[2].set_xlim(-0.3, 10.4)
    axes[2].set_ylim(0.0, 100.0)
    axes[2].legend(loc="lower right", framealpha=0.92)

    # Annotate key numbers at 3" and 5"
    f3 = 100.0 * s1["footprint_macro"]["frac_any"]["3.0"]["mean"]
    f5 = 100.0 * s1["footprint_macro"]["frac_any"]["5.0"]["mean"]
    axes[2].annotate(
        f"$d\\leq 3''$: {f3:.1f}%\n$d\\leq 5''$: {f5:.1f}%",
        xy=(3.0, f3), xytext=(0.6, 62.0),
        arrowprops=dict(arrowstyle="->", color="#1f2937", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1f2937", alpha=0.95),
        fontsize=9.2,
    )

    fig.tight_layout()
    out = FIG_DIR / "delta_burst15_nexp_footprint_geometry.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_star_residuals(s1: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    profs = s1["star_edge_profiles"]
    # Use finite bins up to 25" plus >25" plotted at x=30"
    def _extract(orient: str):
        rows = [p for p in profs if p["orientation"] == orient and p["n_stars"] >= 5]
        x = np.array([
            0.5 * (p["d_lo_arcsec"] + p["d_hi_arcsec"]) if p["d_hi_arcsec"] < 100 else 32.0
            for p in rows
        ])
        return rows, x

    # Panel A: Mean dT/T vs d_edge
    for orient, col, mk, lbl in (
        ("all", "#1f2937", "o", "All edges"),
        ("vertical", "#d62728", "^", "Vertical (N–S) nearest"),
        ("horizontal", "#1f77b4", "s", "Horizontal (E–W) nearest"),
    ):
        rows, x = _extract(orient)
        y = np.array([1e3 * p["mean_dt_over_t"] for p in rows])
        ye = np.array([1e3 * p["se_dt_over_t"] for p in rows])
        axes[0].errorbar(x, y, yerr=ye, marker=mk, lw=1.8, capsize=3, color=col, label=lbl)
    axes[0].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[0].set_xscale("symlog", linthresh=5.0)
    axes[0].set_title(r"Coadd PSF-Star Size Residual $\langle \delta T / T \rangle$")
    axes[0].set_xlabel(r"Distance to nearest macro $N_{\rm exp}$ step $d_{\rm edge}$ [arcsec]")
    axes[0].set_ylabel(r"$\langle \delta T / T \rangle$ [$\times 10^{-3}$]")
    axes[0].legend(loc="best")

    # Panel B: Mean de1 & de2 vs d_edge (Vertical vs Horizontal)
    for orient, col, mk, lbl_e1 in (
        ("vertical", "#d62728", "^", r"$\delta e_1$ (Vertical N–S edge)"),
        ("horizontal", "#1f77b4", "s", r"$\delta e_1$ (Horizontal E–W edge)"),
    ):
        rows, x = _extract(orient)
        y1 = np.array([1e4 * p["mean_de1"] for p in rows])
        y1e = np.array([1e4 * p["se_de1"] for p in rows])
        axes[1].errorbar(x, y1, yerr=y1e, marker=mk, lw=1.9, capsize=3, color=col, label=lbl_e1)
    rows_a, x_a = _extract("all")
    y2 = np.array([1e4 * p["mean_de2"] for p in rows_a])
    y2e = np.array([1e4 * p["se_de2"] for p in rows_a])
    axes[1].errorbar(x_a, y2, yerr=y2e, marker="o", lw=1.5, ls="--", capsize=3, color="#2ca02c", label=r"$\delta e_2$ (All edges)")
    axes[1].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[1].set_xscale("symlog", linthresh=5.0)
    axes[1].set_title(r"Coadd PSF-Star Ellipticity Residuals $\langle \delta e_1 \rangle, \langle \delta e_2 \rangle$")
    axes[1].set_xlabel(r"Distance to nearest macro $N_{\rm exp}$ step $d_{\rm edge}$ [arcsec]")
    axes[1].set_ylabel(r"Mean PSF ellipticity residual [$\times 10^{-4}$]")
    axes[1].legend(loc="best")

    # Panel C: Residual RMS inflation near edges vs interior
    rms_dt = np.array([1e3 * p["rms_dt_over_t"] for p in rows_a])
    rms_e1 = np.array([1e3 * p["rms_de1"] for p in rows_a])
    rms_e2 = np.array([1e3 * p["rms_de2"] for p in rows_a])
    axes[2].plot(x_a, rms_dt, marker="o", lw=2.0, color="#1f2937", label=r"RMS($\delta T / T$) [$\times 10^{-3}$]")
    axes[2].plot(x_a, rms_e1, marker="^", lw=2.0, color="#d62728", label=r"RMS($\delta e_1$) [$\times 10^{-3}$]")
    axes[2].plot(x_a, rms_e2, marker="s", lw=2.0, color="#2ca02c", label=r"RMS($\delta e_2$) [$\times 10^{-3}$]")
    axes[2].set_xscale("symlog", linthresh=5.0)
    axes[2].set_title(r"PSF Residual Scatter (Smooth Coadd Poly3 vs Stars)")
    axes[2].set_xlabel(r"Distance to nearest macro $N_{\rm exp}$ step $d_{\rm edge}$ [arcsec]")
    axes[2].set_ylabel(r"Residual RMS [$\times 10^{-3}$]")
    axes[2].legend(loc="best")

    pur = 100.0 * s1["euclid_dr1_star_purity"]["purity_non_extended"]
    fig.suptitle(
        f"Real UNIONS Coadd PSF-Star Residuals Across {s1['n_tiles']} Tiles "
        f"({s1['n_stars_total']:,} stars; {pur:.2f}% Euclid DR1 Wide North purity, ZERO Q1)",
        fontsize=12.0, y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "delta_burst15_psf_star_edge_residuals.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_mock_shear_bias(s2: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
    d_syn = np.array(s2["synth_dists_arcsec"], dtype=float)
    d_real = np.array(s2["real_dists_arcsec"], dtype=float)

    # Panel A: Induced additive shear bias de1(d_edge) for pure noise & random PSF steps
    # Shows the 10-sigma mcal weight-step e1 dipole at d=1" vs gs_0.4_smooth's clean null!
    for arm, orient, lbl, col, mk, ls in (
        ("pure_noise_5to4", "vertical", "mcal: Noise 5→4 (Vert N–S)", "#1f77b4", "o", "-"),
        ("pure_noise_5to4", "horizontal", "mcal: Noise 5→4 (Horiz E–W)", "#1f77b4", "s", ":"),
        ("pure_noise_5to3", "vertical", "mcal: Noise 5→3 (Vert N–S)", "#ff7f0e", "^", "-"),
        ("pure_noise_5to3", "horizontal", "mcal: Noise 5→3 (Horiz E–W)", "#ff7f0e", "v", ":"),
    ):
        yv = np.array([1e4 * s2["arms"][arm][orient][f"{d:.1f}"]["mcal_0.707"]["de1"] for d in d_syn])
        ye = np.array([1e4 * s2["arms"][arm][orient][f"{d:.1f}"]["mcal_0.707"]["de1_err"] for d in d_syn])
        axes[0].errorbar(d_syn, yv, yerr=ye, marker=mk, lw=1.7, ls=ls, capsize=2.5, color=col, label=lbl)
    for arm, lbl, col, mk in (
        ("pure_noise_5to4", "gs_0.4_smooth: Noise 5→4 (Vert)", "#2ca02c", "D"),
        ("pure_noise_5to3", "gs_0.4_smooth: Noise 5→3 (Vert)", "#d62728", "P"),
    ):
        yv = np.array([1e4 * s2["arms"][arm]["vertical"][f"{d:.1f}"]["gs_0.4_smooth"]["de1"] for d in d_syn])
        ye = np.array([1e4 * s2["arms"][arm]["vertical"][f"{d:.1f}"]["gs_0.4_smooth"]["de1_err"] for d in d_syn])
        axes[0].errorbar(d_syn, yv, yerr=ye, marker=mk, lw=1.8, ls="--", capsize=2.5, color=col, label=lbl)

    axes[0].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[0].axhspan(-5.0, 5.0, color="#2ca02c", alpha=0.10, label=r"$\pm 5\times 10^{-4}$ null band")
    axes[0].set_ylim(-42.0, 42.0)
    axes[0].set_title(r"Additive Bias $\Delta e_1(d_{\rm edge})$: mcal Dipole vs gs Null")
    axes[0].set_xlabel(r"Distance to $N_{\rm exp}$ step $d_{\rm edge}$ [arcsec]")
    axes[0].set_ylabel(r"$\Delta e_1$ [$\times 10^{-4}$]")
    axes[0].legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    # Panel B: Induced multiplicative bias dm1(d_edge) for gs_0.4_smooth across all synthetic arms
    for arm, lbl, col, mk, ls in (
        ("pure_noise_5to4", "gs: Pure noise 5→4 (Vert)", "#1f77b4", "o", "-"),
        ("pure_noise_5to3", "gs: Pure noise 5→3 (Vert)", "#ff7f0e", "s", "-"),
        ("pure_psf_5to4_rand", "gs: Random PSF jump 5→4 (Vert)", "#2ca02c", "^", "-"),
        ("pure_psf_5to4_rand", "gs: Random PSF jump 5→4 (Horiz)", "#2ca02c", "v", "--"),
    ):
        ym = np.array([100.0 * s2["arms"][arm]["vertical" if "Vert" in lbl else "horizontal"][f"{d:.1f}"]["gs_0.4_smooth"]["dm1"] for d in d_syn])
        ye = np.array([100.0 * s2["arms"][arm]["vertical" if "Vert" in lbl else "horizontal"][f"{d:.1f}"]["gs_0.4_smooth"]["dm1_err"] for d in d_syn])
        axes[1].errorbar(d_syn, ym, yerr=ye, marker=mk, lw=1.8, ls=ls, capsize=2.8, color=col, label=lbl)

    axes[1].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[1].axhspan(-0.10, 0.10, color="#d62728", alpha=0.08, label=r"$\pm 0.10\%$ action gate")
    axes[1].axhspan(-0.05, 0.05, color="#2ca02c", alpha=0.10, label=r"$\pm 0.05\%$ clean null")
    axes[1].set_ylim(-0.16, 0.22)
    axes[1].set_title(r"Multiplicative Bias $\Delta m_1(d_{\rm edge})$ (`gs_0.4_smooth`)")
    axes[1].set_xlabel(r"Distance to $N_{\rm exp}$ step $d_{\rm edge}$ [arcsec]")
    axes[1].set_ylabel(r"$\Delta m_1$ [%]")
    axes[1].legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel C: Footprint-weighted UNIONS bias projection (bar chart with SEs)
    proj = s2["footprint_projections"]
    arms_p = ["pure_noise_5to4", "pure_noise_5to3", "pure_psf_5to4_rand", "combined_real_tile"]
    arm_labels = ["Noise\n5→4", "Noise\n5→3", "PSF Jump\n5→4 (rand)", "Combined\nReal Tile"]
    x_pos = np.arange(len(arms_p))
    width = 0.34

    m_mcal = [100.0 * proj[a]["mcal_0.707"]["mean_dm_iso"] for a in arms_p]
    e_mcal = [100.0 * proj[a]["mcal_0.707"]["se_dm_iso"] for a in arms_p]
    m_gs = [100.0 * proj[a]["gs_0.4_smooth"]["mean_dm_iso"] for a in arms_p]
    e_gs = [100.0 * proj[a]["gs_0.4_smooth"]["se_dm_iso"] for a in arms_p]

    axes[2].bar(x_pos - width / 2, m_mcal, width, yerr=e_mcal, capsize=3, color="#1f77b4", alpha=0.85, label="mcal_0.707")
    axes[2].bar(x_pos + width / 2, m_gs, width, yerr=e_gs, capsize=3, color="#d62728", alpha=0.85, label="gs_0.4_smooth")
    axes[2].axhline(0.0, color="k", lw=1.0)
    axes[2].axhline(+0.10, color="#d62728", ls="--", lw=1.1, label=r"$\pm 0.10\%$ action gate")
    axes[2].axhline(-0.10, color="#d62728", ls="--", lw=1.1)
    axes[2].axhspan(-0.05, 0.05, color="#2ca02c", alpha=0.12, label=r"$\pm 0.05\%$ clean null")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(arm_labels)
    axes[2].set_ylabel(r"Footprint-weighted $\langle \Delta m_{\rm iso} \rangle$ [%]")
    axes[2].set_title(r"UNIONS Footprint-Weighted $\langle \Delta m \rangle$ Verdict")
    axes[2].legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Controlled 90°-CRN Injected-Mock Shear Bias Across MegaCam $N_{{\\rm exp}}$ Steps "
        f"({s2['n_pairs']:,} Euclid DR1 Pairs/Arm, ZERO Q1)",
        fontsize=12.0, y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "delta_burst15_mock_shear_bias.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s1 = json.loads(STAGE1_JSON.read_text())
    npz = np.load(STAGE1_NPZ)
    s2 = json.loads(STAGE2_JSON.read_text())

    f1 = make_fig1_footprint_geometry(s1, npz)
    f2 = make_fig2_star_residuals(s1)
    f3 = make_fig3_mock_shear_bias(s2)
    print(f"Generated figures:\n  {f1}\n  {f2}\n  {f3}", flush=True)


if __name__ == "__main__":
    main()
