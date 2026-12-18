#!/usr/bin/env python3
"""River 1 Wave 19 (Stage 2): Mock UNIONS Cosmic-Shear & 5-bin frostz 3x2pt
Fisher Cosmology Propagation and Publication Figures for 4x4 M_ab & n_eff(z).

Strictly mock data vectors via `narcissus.cosmology.spectra.angular_cls`
(reads ONLY lens `z_l`, `nz_l`, `n_bar_arcmin2`, `alpha_mag` from the frozen
5-bin `frostz` lens bundle — ZERO real UNIONS galaxy shear, ZERO unblinded
cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.observe.unions_tomographic_blending import (
    N_TOMO_BINS,
    TOMO_BINS,
    UNIONS_CS_AREA_DEG2,
    UNIONS_L14_AREA_DEG2,
    build_unions_source_nz,
    compute_effective_nz_and_dz_blend,
    compute_mock_unions_fisher_budget,
)

BALROG_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w19_tomographic_balrog_mab.json")
LENS_NZ_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_blinded.npz")
OUT_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w19_tomographic_mab_and_blend_nz_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_MAB = FIG_DIR / "r1_w19_tomographic_mab_matrix_comparison.png"
FIG_COSMO = FIG_DIR / "r1_w19_blend_nz_shift_and_cosmology_budget.png"


def log(*args: object) -> None:
    print(f"[r1w19-cosmo {time.strftime('%H:%M:%S')}]", *args, flush=True)


def load_5bin_lens_nz_only(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ONLY lens n(z), density, and magnification slope (NEVER real shear)."""
    d = np.load(path, allow_pickle=True)
    z_l = np.asarray(d["z_l"], dtype=np.float64)
    nz_l = np.asarray(d["nz_l"], dtype=np.float64)  # (301, 5)
    n_bar_l = np.asarray(d["n_bar_arcmin2"], dtype=np.float64)
    alpha_mag = np.asarray(d["alpha_mag"], dtype=np.float64)
    return z_l, nz_l, n_bar_l, alpha_mag


def make_figure_mab_comparison(balrog: dict[str, Any], out_path: Path) -> None:
    """Figure 1: Side-by-side 4x4 M_ab heatmaps + off-diagonal leakage & linearity closure."""
    gs = balrog["methods"]["gs_v22"]
    mc = balrog["methods"]["mcal_psfex"]
    gs_iso = balrog["methods"]["gs_v22_iso"]
    mc_iso = balrog["methods"]["mcal_psfex_iso"]

    M_gs = np.asarray(gs["M_ab"], dtype=np.float64)
    E_gs = np.asarray(gs["M_ab_err"], dtype=np.float64)
    M_mc = np.asarray(mc["M_ab"], dtype=np.float64)
    E_mc = np.asarray(mc["M_ab_err"], dtype=np.float64)

    fig = plt.figure(figsize=(15.8, 6.4), dpi=220)
    gs_grid = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.40)

    # Panel A & B: 4x4 (M_ab - I_ab) in percent so both diagonal m_a and off-diagonal M_{a!=b} pop clearly
    D_gs = (M_gs - np.eye(4)) * 100.0
    D_mc = (M_mc - np.eye(4)) * 100.0
    vmax = max(float(np.max(np.abs(D_gs))), float(np.max(np.abs(D_mc))), 3.5)

    for panel_idx, (title, M_mat, E_mat, D_mat) in enumerate(
        [
            ("Unified UNIONS v2.2+ gs_0.4_smooth\n$(M_{ab} - \\delta_{ab})$ [%]", M_gs, E_gs, D_gs),
            ("Baseline mcal_0.707 + psfex_tuned\n$(M_{ab} - \\delta_{ab})$ [%]", M_mc, E_mc, D_mc),
        ]
    ):
        ax = fig.add_subplot(gs_grid[0, panel_idx])
        im = ax.imshow(D_mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper")
        ax.set_xticks(range(4))
        ax.set_xticklabels(TOMO_BINS, fontsize=10, fontweight="bold")
        ax.set_yticks(range(4))
        ax.set_yticklabels(TOMO_BINS, fontsize=10, fontweight="bold")
        ax.set_xlabel("Sheared redshift slice $b$ ($\\gamma_b$)", fontsize=10)
        if panel_idx == 0:
            ax.set_ylabel("Measured primary bin $a$ ($\\langle g_a \\rangle$)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

        for a in range(4):
            for b in range(4):
                val = D_mat[a, b]
                err = E_mat[a, b] * 100.0
                txt = f"{val:+.2f}%\n$\\pm${err:.2f}%"
                color = "white" if abs(val) > 0.55 * vmax else "black"
                weight = "bold" if a == b else "normal"
                ax.text(b, a, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight=weight)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("$M_{ab} - \\delta_{ab}$ [%]", fontsize=9)

    # Panel C: Off-diagonal sum M_{a,off} and Linearity Closure residual sum_b M_ab - (1 + m_a^unif)
    ax_c = fig.add_subplot(gs_grid[0, 2])
    x = np.arange(4)
    w = 0.18

    off_gs = np.asarray(gs["offdiag_sum"]) * 100.0
    off_gs_e = np.asarray(gs["offdiag_sum_err"]) * 100.0
    off_mc = np.asarray(mc["offdiag_sum"]) * 100.0
    off_mc_e = np.asarray(mc["offdiag_sum_err"]) * 100.0
    lin_gs = np.asarray(gs["linearity_residual"]) * 100.0
    lin_gs_e = np.asarray(gs["linearity_residual_err"]) * 100.0
    lin_mc = np.asarray(mc["linearity_residual"]) * 100.0
    lin_mc_e = np.asarray(mc["linearity_residual_err"]) * 100.0

    ax_c.axhline(0.0, color="#444444", lw=1.0, ls="--")
    ax_c.bar(x - 1.5 * w, off_gs, width=w, yerr=off_gs_e, capsize=3, color="#1f77b4", label="gs v2.2+ $\\sum_{b\\neq a} M_{ab}$")
    ax_c.bar(x - 0.5 * w, off_mc, width=w, yerr=off_mc_e, capsize=3, color="#d62728", label="mcal+psfex $\\sum_{b\\neq a} M_{ab}$")
    ax_c.errorbar(
        x + 0.6 * w, lin_gs, yerr=lin_gs_e, fmt="o", color="#0c4a6e", capsize=3, markersize=5,
        label="gs v2.2+ lin. residual ($\\Sigma M - R_{\\rm unif}$)",
    )
    ax_c.errorbar(
        x + 1.4 * w, lin_mc, yerr=lin_mc_e, fmt="s", color="#7f1d1d", capsize=3, markersize=5,
        label="mcal+psfex lin. residual",
    )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(TOMO_BINS, fontsize=10, fontweight="bold")
    ax_c.set_ylabel("Response amplitude [%]", fontsize=10)
    ax_c.set_xlabel("Measured tomographic bin $a$", fontsize=10)
    ax_c.set_title("Off-Diagonal Cross-Bin Leakage &\nLinearity Closure ($\\sum_b M_{ab} = 1 + m_a^{\\rm unif}$)", fontsize=10.5, fontweight="bold", pad=10)
    ax_c.grid(axis="y", alpha=0.25)
    ax_c.legend(fontsize=7.8, loc="best", framealpha=0.92)

    # Annotate Frobenius & isolated control null
    iso_note = (
        f"Off-diag Frobenius: gs={gs['offdiag_frob']*100:.2f}%±{gs['offdiag_frob_err']*100:.2f}% "
        f"vs mcal={mc['offdiag_frob']*100:.2f}%±{mc['offdiag_frob_err']*100:.2f}%\n"
        f"Isolated control off-diag: gs={gs_iso['offdiag_frob']*100:.3f}%, mcal={mc_iso['offdiag_frob']*100:.3f}%"
    )
    ax_c.text(
        0.02, 0.02, iso_note, transform=ax_c.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.suptitle(
        "River 1 Wave 19: 20-Tile Real-Sky Euclid DR1 Tomographic 4×4 Shear-Response Matrix $M_{ab}$ Closure",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {out_path}")


def make_figure_nz_and_cosmology(summary: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Delta z_blend across S1-S4 + mock UNIONS cosmic-shear & 3x2pt
    Delta S_8/sigma and Delta Omega_m/sigma before/after n_eff(z) calibration.
    """
    gs = summary["balrog_mab"]["gs_v22"]
    mc = summary["balrog_mab"]["mcal_psfex"]
    cosmo = summary["mock_cosmology_propagation"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=220)

    # Panel A: Delta z_blend,a across S1-S4
    ax0 = axes[0]
    x = np.arange(4)
    w = 0.30
    dz_gs = np.asarray(gs["dz_blend"]) * 1e3
    dz_gs_e = np.asarray(gs["dz_blend_err"]) * 1e3
    dz_mc = np.asarray(mc["dz_blend"]) * 1e3
    dz_mc_e = np.asarray(mc["dz_blend_err"]) * 1e3

    ax0.axhline(0.0, color="#444444", lw=1.0, ls="--")
    ax0.bar(x - w / 2, dz_gs, width=w, yerr=dz_gs_e, capsize=3, color="#1f77b4", label="Unified UNIONS v2.2+ gs_0.4_smooth")
    ax0.bar(x + w / 2, dz_mc, width=w, yerr=dz_mc_e, capsize=3, color="#d62728", label="Baseline mcal_0.707 + psfex_tuned")
    ax0.set_xticks(x)
    ax0.set_xticklabels(TOMO_BINS, fontsize=10, fontweight="bold")
    ax0.set_ylabel("$\\Delta z_{{\\rm blend}, a} = \\langle z \\rangle_{{\\rm eff}, a} - \\langle z \\rangle_a$ [$\\times 10^{-3}$]", fontsize=10)
    ax0.set_xlabel("Tomographic source bin $a$", fontsize=10)
    ax0.set_title("Blending-Induced Mean Redshift Shift\n$\\Delta z_{{\\rm blend}, a}$ (MacCrann+22)", fontsize=10.5, fontweight="bold")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(fontsize=8.2, loc="best")

    # Panel B & C: Cosmology bias (Delta S_8 / sigma and Delta Omega_m / sigma) for CS and 3x2pt
    for p_idx, (probe_key, probe_label) in enumerate(
        [("cosmic_shear", "UNIONS 4,582 deg² Cosmic Shear"), ("3x2pt", "UNIONS 5-bin frostz 3×2pt")]
    ):
        ax = axes[p_idx + 1]
        scenarios = ["naive_unif_m_only", "mean_dz_blend_only", "exact_neff_closure"]
        scen_labels = ["Naive $m_{\\rm unif}$-only\n(ignore $M_{a\\neq b}$)", "Mean-shift\n$\\Delta z_{\\rm blend}$ only", "Exact $n_{\\rm eff}(z)$\nclosure"]

        gs_s8 = [abs(cosmo["gs_v22"][probe_key]["scenarios"][s]["delta_S8_sigma"]) for s in scenarios]
        mc_s8 = [abs(cosmo["mcal_psfex"][probe_key]["scenarios"][s]["delta_S8_sigma"]) for s in scenarios]
        gs_om = [abs(cosmo["gs_v22"][probe_key]["scenarios"][s]["delta_Om_sigma"]) for s in scenarios]
        mc_om = [abs(cosmo["mcal_psfex"][probe_key]["scenarios"][s]["delta_Om_sigma"]) for s in scenarios]

        xs = np.arange(len(scenarios))
        bw = 0.19
        ax.axhline(0.30, color="#15803d", lw=1.2, ls=":", label="UNIONS $0.3\\sigma$ budget")
        ax.bar(xs - 1.5 * bw, gs_s8, width=bw, color="#1f77b4", label="gs v2.2+ $|\\Delta S_8/\\sigma|$")
        ax.bar(xs - 0.5 * bw, mc_s8, width=bw, color="#d62728", label="mcal+psfex $|\\Delta S_8/\\sigma|$")
        ax.bar(xs + 0.5 * bw, gs_om, width=bw, color="#60a5fa", hatch="//", edgecolor="#1e3a8a", label="gs v2.2+ $|\\Delta \\Omega_m/\\sigma|$")
        ax.bar(xs + 1.5 * bw, mc_om, width=bw, color="#fca5a5", hatch="//", edgecolor="#7f1d1d", label="mcal+psfex $|\\Delta \\Omega_m/\\sigma|$")

        ax.set_xticks(xs)
        ax.set_xticklabels(scen_labels, fontsize=8.8)
        ax.set_ylabel("Mock cosmology parameter bias [$\\sigma$]", fontsize=10)
        ax.set_title(f"{probe_label}\n(Mock Fisher Propagation)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ymax = max(max(gs_s8 + mc_s8 + gs_om + mc_om) * 1.35, 0.40)
        ax.set_ylim(0.0, ymax)
        if p_idx == 0:
            ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

        # Annotate FoM comparison (with measured jackknife calibration priors)
        fom_gs = cosmo["gs_v22"][probe_key]["fom_s8_om"]
        fom_mc = cosmo["mcal_psfex"][probe_key]["fom_s8_om"]
        gain = (fom_gs / fom_mc - 1.0) * 100.0
        ax.text(
            0.03, 0.94,
            f"FoM($S_8, \\Omega_m$):\ngs v2.2+: {fom_gs:.0f}\nmcal+psfex: {fom_mc:.0f} ({gain:+.1f}%)",
            transform=ax.transAxes, va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )

    fig.suptitle(
        "River 1 Wave 19: Blending-Induced $\\Delta z_{\\rm blend}$ & Mock UNIONS Cosmology Calibration Budget",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--balrog-json", type=Path, default=BALROG_JSON)
    parser.add_argument("--lens-nz-npz", type=Path, default=LENS_NZ_NPZ)
    parser.add_argument("--out-json", type=Path, default=OUT_SUMMARY_JSON)
    args = parser.parse_args()

    t0 = time.time()
    with open(args.balrog_json) as f:
        balrog = json.load(f)

    z_s, nz_s = build_unions_source_nz()
    z_l, nz_l, n_bar_l, alpha_mag_l = load_5bin_lens_nz_only(args.lens_nz_npz)
    log(f"Loaded 5-bin frostz lens n(z): shape={nz_l.shape}, n_bar={n_bar_l.round(3)}, alpha_mag={alpha_mag_l.round(3)}")

    # Fiducial UNIONS photo-z prior floor (0.015) combined in quadrature with measured jackknife sigma(dz_blend)
    BASE_DZ_PRIOR = 0.015
    PROD_M_PRIOR = np.full(N_TOMO_BINS, 0.005, dtype=np.float64)

    cosmo_out: dict[str, Any] = {}
    for mkey in ("gs_v22", "mcal_psfex"):
        m = balrog["methods"][mkey]
        M_ab = np.asarray(m["M_ab"], dtype=np.float64)
        n_eff_s = np.asarray(m["n_eff_arcmin2"], dtype=np.float64)
        # Shear shape noise per galaxy is sigma_gamma = sigma_e / R_total (response-calibrated!)
        sigma_e_raw = np.asarray(m["sigma_e"], dtype=np.float64)
        r_tot = np.maximum(np.asarray(m["R_total"], dtype=np.float64), 1e-3)
        sigma_gamma_s = sigma_e_raw / r_tot

        # Measured 20-tile jackknife calibration priors (with photo-z floor)
        sig_m_jk = np.maximum(np.asarray(m["m_unif_from_M_err"], dtype=np.float64), 0.002)
        sig_dz_jk = np.hypot(BASE_DZ_PRIOR, np.asarray(m["dz_blend_err"], dtype=np.float64))

        log(
            f"Running mock UNIONS Cosmic Shear & 5-bin 3x2pt Fisher for {mkey} "
            f"(sigma_gamma={sigma_gamma_s.round(3)}, n_eff={n_eff_s.round(3)})..."
        )
        cs_res = compute_mock_unions_fisher_budget(
            M_ab, z_s, nz_s,
            n_eff_s=n_eff_s, sigma_e_s=sigma_gamma_s,
            sigma_m_prior=sig_m_jk, sigma_dz_s_prior=sig_dz_jk,
            area_cs_deg2=UNIONS_CS_AREA_DEG2,
            probe="cosmic_shear",
        )
        x3_res = compute_mock_unions_fisher_budget(
            M_ab, z_s, nz_s,
            n_eff_s=n_eff_s, sigma_e_s=sigma_gamma_s,
            sigma_m_prior=sig_m_jk, sigma_dz_s_prior=sig_dz_jk,
            z_l=z_l, nz_l=nz_l, n_bar_l=n_bar_l, alpha_mag_l=alpha_mag_l,
            area_cs_deg2=UNIONS_CS_AREA_DEG2,
            area_3x2pt_deg2=UNIONS_L14_AREA_DEG2,
            probe="3x2pt",
        )
        # Also evaluate with equal production m-prior (0.5%) to isolate pure shape-noise + dz_blend effect
        cs_eq = compute_mock_unions_fisher_budget(
            M_ab, z_s, nz_s,
            n_eff_s=n_eff_s, sigma_e_s=sigma_gamma_s,
            sigma_m_prior=PROD_M_PRIOR, sigma_dz_s_prior=sig_dz_jk,
            area_cs_deg2=UNIONS_CS_AREA_DEG2,
            probe="cosmic_shear",
        )
        x3_eq = compute_mock_unions_fisher_budget(
            M_ab, z_s, nz_s,
            n_eff_s=n_eff_s, sigma_e_s=sigma_gamma_s,
            sigma_m_prior=PROD_M_PRIOR, sigma_dz_s_prior=sig_dz_jk,
            z_l=z_l, nz_l=nz_l, n_bar_l=n_bar_l, alpha_mag_l=alpha_mag_l,
            area_cs_deg2=UNIONS_CS_AREA_DEG2,
            area_3x2pt_deg2=UNIONS_L14_AREA_DEG2,
            probe="3x2pt",
        )
        cosmo_out[mkey] = {
            "sigma_gamma_used": sigma_gamma_s.tolist(),
            "sigma_m_prior_jk": sig_m_jk.tolist(),
            "sigma_dz_prior_jk": sig_dz_jk.tolist(),
            "cosmic_shear": cs_res,
            "3x2pt": x3_res,
            "cosmic_shear_equal_mprior": cs_eq,
            "3x2pt_equal_mprior": x3_eq,
        }
        for pk, r in (("CS", cs_res), ("3x2pt", x3_res)):
            nv = r["scenarios"]["naive_unif_m_only"]
            md = r["scenarios"]["mean_dz_blend_only"]
            ex = r["scenarios"]["exact_neff_closure"]
            log(
                f"  [{mkey} {pk}] sigS8={r['sigma_s8']:.5f}, sigOm={r['sigma_om']:.5f}, FoM={r['fom_s8_om']:.1f} | "
                f"naive=({nv['delta_S8_sigma']:+.3f}, {nv['delta_Om_sigma']:+.3f})sig, "
                f"mean_dz=({md['delta_S8_sigma']:+.3f}, {md['delta_Om_sigma']:+.3f})sig, "
                f"exact=({ex['delta_S8_sigma']:+.3f}, {ex['delta_Om_sigma']:+.3f})sig"
            )

    summary = {
        "schema_version": "r1_w19_tomographic_mab_v1",
        "blinding": "STRICTLY Euclid DR1-only morphology/pairs + PSF stars + synthetic/injected Balrog + mock Limber Fisher spectra (ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1)",
        "metadata": balrog["metadata"],
        "balrog_mab": balrog["methods"],
        "mock_cosmology_propagation": cosmo_out,
        "headline_comparison": {
            "offdiag_frob_ratio_gs_over_mcal": (
                balrog["methods"]["gs_v22"]["offdiag_frob"]
                / max(balrog["methods"]["mcal_psfex"]["offdiag_frob"], 1e-12)
            ),
            "cs_fom_gain_pct_gs_vs_mcal": (
                cosmo_out["gs_v22"]["cosmic_shear"]["fom_s8_om"]
                / cosmo_out["mcal_psfex"]["cosmic_shear"]["fom_s8_om"]
                - 1.0
            ) * 100.0,
            "3x2pt_fom_gain_pct_gs_vs_mcal": (
                cosmo_out["gs_v22"]["3x2pt"]["fom_s8_om"]
                / cosmo_out["mcal_psfex"]["3x2pt"]["fom_s8_om"]
                - 1.0
            ) * 100.0,
            "runtime_sec": float(time.time() - t0),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Wrote reusable summary for Rivers 3 & 4 to {args.out_json}")

    make_figure_mab_comparison(balrog, FIG_MAB)
    make_figure_nz_and_cosmology(summary, FIG_COSMO)


if __name__ == "__main__":
    main()
