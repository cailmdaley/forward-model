#!/usr/bin/env python3
"""Generate publication-grade figures for River 1 Wave 10:
  1. r1_w10_alpha_psf_snr_tratio_decomposition.png
  2. r1_w10_centering_sky_psf_decomposition_s1_s4.png
  3. r1_w10_coadd_xi_plus_and_bmode_budget.png

HARD BLINDING WALL: Strictly injected-mock Balrog + star-only MegaCam PSF
correlations. ZERO real galaxy shear (`e1, e2`) or cosmology!
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w10_genshear_psf_leakage_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
BINS = ("S1", "S2", "S3", "S4")


def _set_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _extract_curve(arm_dict: dict, table_key: str, est: str, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ys, yerrs = [], []
    for k in keys:
        d = arm_dict[table_key].get(k, {}).get(est, None)
        if d is None or not np.isfinite(d.get("alpha_psf", np.nan)):
            ys.append(np.nan)
            yerrs.append(np.nan)
        else:
            ys.append(float(d["alpha_psf"]))
            yerrs.append(float(d["alpha_psf_err"]))
    return np.asarray(ys), np.asarray(yerrs)


def plot_fig1_snr_tratio(summary: dict) -> Path:
    arms = summary["arms_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)

    snr_keys = ["7-12", "12-20", "20-35", "35-60", "60-100"]
    snr_x = np.array([9.5, 16.0, 27.5, 47.5, 80.0])
    tr_keys = ["0.3-0.5", "0.5-0.707", "0.707-1", "1-1.4", "1.4-2"]
    tr_x = np.array([0.40, 0.60, 0.85, 1.20, 1.70])

    specs = [
        ("gs_0.3_deep", "real_uberseg__static_res_rbf__true_cen", "snr_true_all", "tratio_true_all",
         "genshear (deep) — True center", "#1b9e77", "o", "-"),
        ("gs_0.3_deep", "real_uberseg__static_res_rbf__decoupled_indep", "snr_true_all", "tratio_true_all",
         "genshear (deep) — Decoupled centroid", "#2b8cbe", "s", "--"),
        ("gs_0.3_deep", "real_uberseg__static_res_rbf__coupled_round", "snr_true_det", "tratio_true_det",
         "genshear (deep) — Coupled round det+cen", "#08519c", "^", "-"),
        ("gs_0.3_deep", "real_uberseg__static_res_rbf__coupled_psf", "snr_true_det", "tratio_true_det",
         "genshear (deep) — Coupled PSF-matched", "#756bb1", "D", ":"),
        ("mcal_0.3_deep", "real_uberseg__static_res_rbf__true_cen", "snr_true_all", "tratio_true_all",
         "Metacal (deep) — True center", "#e6ab02", "o", "--"),
        ("mcal_0.3_deep", "real_uberseg__static_res_rbf__coupled_round", "snr_true_det", "tratio_true_det",
         "Metacal (deep) — Coupled round det+cen", "#d95f02", "^", "-"),
        ("mcal_0.707", "real_uberseg__static_res_rbf__coupled_round", "snr_true_det", "tratio_true_det",
         "Metacal (0.707) — Coupled round det+cen", "#b2182b", "v", "-."),
    ]

    for est, arm_k, skey, tkey, lbl, col, mk, ls in specs:
        y_s, e_s = _extract_curve(arms[arm_k], skey, est, snr_keys)
        y_t, e_t = _extract_curve(arms[arm_k], tkey, est, tr_keys)
        # Mask bins where an estimator's own hard cut leaves near-zero support (e.g. mcal_0.707 at S/N 7-12)
        bad_s = ~np.isfinite(e_s) | (e_s > 0.25)
        y_s = np.where(bad_s, np.nan, y_s)
        e_s = np.where(bad_s, np.nan, e_s)
        bad_t = ~np.isfinite(e_t) | (e_t > 0.25)
        y_t = np.where(bad_t, np.nan, y_t)
        e_t = np.where(bad_t, np.nan, e_t)
        axes[0].errorbar(snr_x, y_s, yerr=e_s, label=lbl, color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, capsize=2.5)
        axes[1].errorbar(tr_x, y_t, yerr=e_t, label=lbl, color=col, marker=mk, ls=ls, lw=1.7, ms=5.5, capsize=2.5)

    for ax in axes:
        ax.axhline(0.0, color="0.3", lw=1.0, ls="-")
        ax.axhspan(-0.01, 0.01, color="0.88", alpha=0.35, zorder=0)
        ax.set_ylim(-0.23, 0.18)

    axes[0].set_xscale("log")
    axes[0].xaxis.set_minor_locator(plt.NullLocator())
    axes[0].set_xticks(snr_x)
    axes[0].set_xticklabels(snr_keys)
    axes[0].set_xlabel(r"True (noise-independent) matched-filter $\mathrm{S/N}_{\rm true}$")
    axes[0].set_ylabel(r"PSF ellipticity leakage $\alpha_{\rm PSF} = d\langle \hat{g}\rangle / de_{\rm PSF}$")
    axes[0].set_title(r"PSF Leakage vs $\mathrm{S/N}_{\rm true}$ (20-Tile Real Sky + Uberseg)")

    axes[1].set_xticks(tr_x)
    axes[1].set_xticklabels(tr_keys)
    axes[1].set_xlabel(r"True (noise-independent) size ratio $T_{\rm gal} / T_{\rm PSF}$")
    axes[1].set_title(r"PSF Leakage vs $T_{\rm gal}/T_{\rm PSF}$ (20-Tile Real Sky + Uberseg)")
    axes[1].legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.suptitle(
        "River 1 Wave 10: Real-Sky Balrog PSF Leakage & Centering-Noise Scaling (Euclid DR1-Only, ±e_PSF CRN)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w10_alpha_psf_snr_tratio_decomposition.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_tomo_decomp(summary: dict) -> Path:
    arms = summary["arms_summary"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    scopes = ("S1", "S2", "S3", "S4", "pooled")
    x = np.arange(len(scopes))

    # Panel A: Centering & detection decomposition on real sky + static_res_rbf
    ax = axes[0]
    regimes = [
        ("real_uberseg__static_res_rbf__true_cen", "tomo_all", "gs_0.4_smooth", "gs_0.4_smooth: True center", "#1b9e77", "o", -0.24),
        ("real_uberseg__static_res_rbf__decoupled_indep", "tomo_all", "gs_0.4_smooth", "gs_0.4_smooth: Decoupled cen", "#2b8cbe", "s", -0.12),
        ("real_uberseg__static_res_rbf__coupled_round", "tomo_det", "gs_0.4_smooth", "gs_0.4_smooth: Coupled round", "#08519c", "^", 0.00),
        ("real_uberseg__static_res_rbf__coupled_psf", "tomo_det", "gs_0.4_smooth", "gs_0.4_smooth: Coupled PSF-match", "#756bb1", "D", 0.12),
        ("real_uberseg__static_res_rbf__coupled_round", "tomo_det", "mcal_0.707", "mcal_0.707: Coupled round", "#d95f02", "v", 0.24),
    ]
    for arm_k, tkey, est, lbl, col, mk, dx in regimes:
        y = [arms[arm_k][tkey][sc][est]["alpha_psf"] for sc in scopes]
        ye = [arms[arm_k][tkey][sc][est]["alpha_psf_err"] for sc in scopes]
        ax.errorbar(x + dx, y, yerr=ye, fmt=mk, color=col, label=lbl, ms=6.0, capsize=2.5, lw=1.4)
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(scopes)
    ax.set_ylabel(r"$\alpha_{\rm PSF}$")
    ax.set_title("A. Centering & Detection Regime (Real Sky)")
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel B: Real-sky uberseg vs clean Gaussian sky
    ax = axes[1]
    sky_cmp = [
        ("syn_gauss__static_res_rbf__true_cen", "tomo_all", "gs_0.4_smooth", "gs_0.4_smooth: Gauss sky (true)", "#66c2a5", "o", -0.20),
        ("real_uberseg__static_res_rbf__true_cen", "tomo_all", "gs_0.4_smooth", "gs_0.4_smooth: Real uberseg (true)", "#1b9e77", "s", -0.07),
        ("syn_gauss__static_res_rbf__coupled_round", "tomo_det", "gs_0.4_smooth", "gs_0.4_smooth: Gauss sky (coupled)", "#6baed6", "^", 0.07),
        ("real_uberseg__static_res_rbf__coupled_round", "tomo_det", "gs_0.4_smooth", "gs_0.4_smooth: Real uberseg (coupled)", "#08519c", "D", 0.20),
        ("syn_gauss__static_res_rbf__coupled_round", "tomo_det", "mcal_0.707", "mcal_0.707: Gauss sky (coupled)", "#fdae6b", "v", -0.14),
        ("real_uberseg__static_res_rbf__coupled_round", "tomo_det", "mcal_0.707", "mcal_0.707: Real uberseg (coupled)", "#d95f02", "P", 0.14),
    ]
    for arm_k, tkey, est, lbl, col, mk, dx in sky_cmp:
        y = [arms[arm_k][tkey][sc][est]["alpha_psf"] for sc in scopes]
        ye = [arms[arm_k][tkey][sc][est]["alpha_psf_err"] for sc in scopes]
        ax.errorbar(x + dx, y, yerr=ye, fmt=mk, color=col, label=lbl, ms=5.8, capsize=2.3, lw=1.3)
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(scopes)
    ax.set_title("B. Real-Sky Uberseg vs Clean Gaussian Sky")
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel C: PSF model residual coupling (static_res_rbf vs raw psfex_deg3)
    ax = axes[2]
    psf_cmp = [
        ("real_uberseg__static_res_rbf__true_cen", "tomo_all", "gs_0.4_smooth", "gs_0.4_smooth: static_res_rbf (true)", "#1b9e77", "o", -0.20),
        ("real_uberseg__psfex_deg3__true_cen", "tomo_all", "gs_0.4_smooth", "gs_0.4_smooth: raw psfex_deg3 (true)", "#a6761d", "s", -0.07),
        ("real_uberseg__static_res_rbf__coupled_round", "tomo_det", "gs_0.4_smooth", "gs_0.4_smooth: static_res_rbf (coupled)", "#08519c", "^", 0.07),
        ("real_uberseg__psfex_deg3__coupled_round", "tomo_det", "gs_0.4_smooth", "gs_0.4_smooth: raw psfex_deg3 (coupled)", "#e7298a", "D", 0.20),
        ("real_uberseg__psfex_deg3__coupled_round", "tomo_det", "mcal_0.707", "mcal_0.707: raw psfex_deg3 (coupled)", "#b2182b", "v", 0.27),
    ]
    for arm_k, tkey, est, lbl, col, mk, dx in psf_cmp:
        y = [arms[arm_k][tkey][sc][est]["alpha_psf"] for sc in scopes]
        ye = [arms[arm_k][tkey][sc][est]["alpha_psf_err"] for sc in scopes]
        ax.errorbar(x + dx, y, yerr=ye, fmt=mk, color=col, label=lbl, ms=5.8, capsize=2.3, lw=1.3)
    ax.axhline(0.0, color="0.3", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(scopes)
    ax.set_title("C. PSF Model Coupling (static_res_rbf vs psfex_deg3)")
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        "River 1 Wave 10: Tomographic S1–S4 PSF Leakage Decomposition (`gs_0.4_smooth` vs `mcal_0.707`)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w10_centering_sky_psf_decomposition_s1_s4.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_xi_and_bmode_budget(summary: dict) -> Path:
    budgets = summary["xi_plus_and_bmode_budgets_ge_3arcmin"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Panel A: Max |dxi_+/xi_+| on theta >= 3' across S1-S4 (leakage-only: alpha^2 rho0 + 2 alpha beta rho2)
    ax = axes[0]
    scopes = ("S1", "S2", "S3", "S4", "pooled")
    x = np.arange(len(scopes))
    bar_specs = [
        ("static_res_rbf__true_cen", "gs_0.4_smooth", "gs_0.4_smooth (true cen)", "#1b9e77", -0.30),
        ("static_res_rbf__decoupled_indep", "gs_0.4_smooth", "gs_0.4_smooth (decoupled)", "#2b8cbe", -0.15),
        ("static_res_rbf__coupled_round_det", "gs_0.4_smooth", "gs_0.4_smooth (coupled round)", "#08519c", 0.00),
        ("static_res_rbf__coupled_psf_det", "gs_0.4_smooth", "gs_0.4_smooth (coupled PSF)", "#756bb1", 0.15),
        ("static_res_rbf__coupled_round_det", "mcal_0.707", "mcal_0.707 (coupled round)", "#d95f02", 0.30),
    ]
    w = 0.14
    for skey, est, lbl, col, dx in bar_specs:
        vals = [100.0 * float(budgets[skey][sc][est]["max_abs_frac_leakage"]) for sc in scopes]
        ax.bar(x + dx, vals, width=w, color=col, label=lbl, alpha=0.90)
    ax.axhline(0.30, color="#b2182b", lw=1.8, ls="--", label="UNIONS 0.30% systematics budget")
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 40.0)
    ax.set_xticks(x)
    ax.set_xticklabels(scopes)
    ax.set_ylabel(r"Max $|\Delta\xi_+^{\rm leak} / \xi_+|$ on $\theta \geq 3'$ [%]")
    ax.set_title(r"A. Propagated PSF-Leakage Budget ($\alpha^2 \rho_0 + 2\alpha\beta\rho_2$)")
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel B: Coadd aperture-mass B-mode <M_x^2(R_ap)> from alpha^2 M_x^2(e_p) vs beta^2 M_x^2(de_p)
    ax = axes[1]
    b_ref = budgets["static_res_rbf__coupled_round_det"]["pooled"]["gs_0.4_smooth"]
    r_ap = np.asarray(b_ref["r_ap_arcmin"], dtype=np.float64)
    for skey, est, lbl, col, mk, ls in [
        ("static_res_rbf__coupled_round_det", "gs_0.4_smooth", r"$\alpha^2 M_\times^2(e_p)$: gs_0.4_smooth (coupled)", "#08519c", "^", "-"),
        ("static_res_rbf__decoupled_indep", "gs_0.4_smooth", r"$\alpha^2 M_\times^2(e_p)$: gs_0.4_smooth (decoupled)", "#2b8cbe", "s", "--"),
        ("static_res_rbf__coupled_round_det", "mcal_0.707", r"$\alpha^2 M_\times^2(e_p)$: mcal_0.707 (coupled)", "#d95f02", "v", "-"),
    ]:
        mx_l = np.abs(np.asarray(budgets[skey]["pooled"][est]["mx2_leakage"], dtype=np.float64))
        ax.plot(r_ap, np.maximum(mx_l, 1e-12), marker=mk, color=col, ls=ls, lw=1.8, ms=6.0, label=lbl)

    # Also plot the PSF residual floor beta^2 M_x^2(de_p) for static_res_rbf
    mx_tot = np.asarray(b_ref["mx2_total"], dtype=np.float64)
    mx_lk = np.asarray(b_ref["mx2_leakage"], dtype=np.float64)
    mx_de = np.abs(mx_tot - mx_lk)
    ax.plot(r_ap, np.maximum(mx_de, 1e-12), marker="o", color="0.25", ls=":", lw=1.8, ms=5.5,
            label=r"PSF residual floor $\beta^2 |M_\times^2(\delta e_p)|$ (`static_res_rbf`)")

    ax.set_yscale("log")
    ax.set_xlabel(r"Aperture radius $R_{\rm ap}$ [arcmin]")
    ax.set_ylabel(r"$|\langle M_\times^2(R_{\rm ap})\rangle|$ (star-only MegaCam)")
    ax.set_title("B. Predicted Coadd B-Mode Contribution vs PSF Residual Floor")
    ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.suptitle(
        "River 1 Wave 10: Mock UNIONS Coadd Δξ_+/ξ_+ and B-Mode Systematics Budget (Star-Only MegaCam ρ₀, ρ₁, ρ₂)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w10_coadd_xi_plus_and_bmode_budget.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(DATA_JSON.read_text())
    p1 = plot_fig1_snr_tratio(summary)
    p2 = plot_fig2_tomo_decomp(summary)
    p3 = plot_fig3_xi_and_bmode_budget(summary)
    print(f"Generated figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
