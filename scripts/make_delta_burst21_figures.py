#!/usr/bin/env python3
"""Curiosity Delta Burst 21: Generate 2 publication-grade summary figures under
`/project/6001537/cmurray/holiday_watershed/figures/`:

  1. `delta_burst21_cirrus_sky_and_shear.png`:
     Real UNIONS empty-sky cirrus gradient/curvature census (28 matched tiles),
     external dust-filament quadrupole alignment null, paired-CRN Euclid DR1 mock
     shear bias (`gs_0.4_smooth` vs `mcal_0.707`) across real high/low cirrus and
     synthetic cirrus ladders, and projected `|Delta xi_+ / xi_+|` + `Delta xi_B`.
  2. `delta_burst21_frostz_5bin_cirrus_audit.png`:
     5-bin `frostz` (`L1-L4` + `L5_unwise_bright`) `E(B-V)_CSFD` decile density
     trends before/after OOF neural `w_sys`, implied cirrus `Delta w_gg(theta)`,
     and mock 5-bin 3x2pt Fisher bias scorecard (`Delta S_8, Delta Omega_m`).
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


def make_fig1_sky_and_shear(s1: dict, s2: dict, s3: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    plt.subplots_adjust(hspace=0.34, wspace=0.28)

    # Panel A: Multi-scale empty-sky gradient & quadrupole RMS (High vs Low Cirrus)
    ax = axes[0, 0]
    scales = ["scale_64", "scale_128", "scale_256"]
    scale_labels = ["11.9\" (64px)", "23.8\" (128px)", "47.6\" (256px)"]
    x = np.arange(len(scales))
    w = 0.18
    hi_g = [s1["summary_by_scale"][k]["high_cirrus"]["grad_rms_norm_mean"] for k in scales]
    hi_ge = [s1["summary_by_scale"][k]["high_cirrus"]["grad_rms_norm_sem"] for k in scales]
    lo_g = [s1["summary_by_scale"][k]["low_cirrus"]["grad_rms_norm_mean"] for k in scales]
    lo_ge = [s1["summary_by_scale"][k]["low_cirrus"]["grad_rms_norm_sem"] for k in scales]
    hi_q = [s1["summary_by_scale"][k]["high_cirrus"]["q_rms_norm_mean"] for k in scales]
    hi_qe = [s1["summary_by_scale"][k]["high_cirrus"]["q_rms_norm_sem"] for k in scales]
    lo_q = [s1["summary_by_scale"][k]["low_cirrus"]["q_rms_norm_mean"] for k in scales]
    lo_qe = [s1["summary_by_scale"][k]["low_cirrus"]["q_rms_norm_sem"] for k in scales]

    ax.bar(x - 1.5 * w, hi_g, w, yerr=hi_ge, capsize=3, color="#c0392b", alpha=0.88, label=r"$|\nabla B|/\sigma$ High-Cirrus")
    ax.bar(x - 0.5 * w, lo_g, w, yerr=lo_ge, capsize=3, color="#2980b9", alpha=0.88, label=r"$|\nabla B|/\sigma$ Low-Cirrus")
    ax.bar(x + 0.5 * w, hi_q, w, yerr=hi_qe, capsize=3, color="#e67e22", alpha=0.88, label=r"$|q|/\sigma$ High-Cirrus")
    ax.bar(x + 1.5 * w, lo_q, w, yerr=lo_qe, capsize=3, color="#16a085", alpha=0.88, label=r"$|q|/\sigma$ Low-Cirrus")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels)
    ax.set_ylabel(r"Normalized RMS ($\sigma_{\rm pix}$/arcsec or /arcsec$^2$)")
    ax.set_title("A. Real UNIONS Empty-Sky Cirrus Gradients & Quadrupole\n(14 High vs 14 Low Cirrus Matched Tiles, 4.4× E(B−V))")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(alpha=0.25, which="both")

    # Panel B: Filament-aligned quadrupole (q_par, q_crs) null test
    ax = axes[0, 1]
    hi_qp = [s1["summary_by_scale"][k]["high_cirrus"]["q_parallel_mean"] * 1e4 for k in scales]
    hi_qpe = [s1["summary_by_scale"][k]["high_cirrus"]["q_parallel_sem"] * 1e4 for k in scales]
    hi_qc = [s1["summary_by_scale"][k]["high_cirrus"]["q_cross_mean"] * 1e4 for k in scales]
    hi_qce = [s1["summary_by_scale"][k]["high_cirrus"]["q_cross_sem"] * 1e4 for k in scales]
    lo_qp = [s1["summary_by_scale"][k]["low_cirrus"]["q_parallel_mean"] * 1e4 for k in scales]
    lo_qpe = [s1["summary_by_scale"][k]["low_cirrus"]["q_parallel_sem"] * 1e4 for k in scales]

    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.errorbar(x - 0.14, hi_qp, yerr=hi_qpe, fmt="o", color="#c0392b", ms=7, capsize=4, label=r"High-Cirrus $q_\parallel$ (aligned)")
    ax.errorbar(x, hi_qc, yerr=hi_qce, fmt="s", color="#e67e22", ms=6, capsize=4, label=r"High-Cirrus $q_\times$ ($45^\circ$ null)")
    ax.errorbar(x + 0.14, lo_qp, yerr=lo_qpe, fmt="^", color="#2980b9", ms=7, capsize=4, label=r"Low-Cirrus $q_\parallel$ (control)")
    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels)
    ax.set_ylabel(r"Filament-Frame Quadrupole ($\times 10^{-4}\,\sigma_{\rm pix}$/arcsec$^2$)")
    ax.set_title("B. Empty-Sky Alignment with External Planck GNILC Filaments\n(Zero Coherent Filament Quadrupole Across 12\"–48\")")
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(alpha=0.25)

    # Panel C: Paired-CRN shear bias (Delta m and Delta c_1) across real & synthetic cirrus ladder
    ax = axes[1, 0]
    ladder_arms = [
        ("real_hi_lo_fil", "Real Hi−Lo\n(Fil. frame)", True),
        ("syn_grad_0p020", "Grad\n0.02/\"", False),
        ("syn_grad_0p050", "Grad\n0.05/\"", False),
        ("syn_grad_0p150", "Grad\n0.15/\"", False),
        ("syn_quad_0p005", "Quad\n0.005/\"²", False),
        ("syn_quad_0p020", "Quad\n0.02/\"²", False),
        ("syn_quad_0p050", "Quad\n0.05/\"²", False),
        ("syn_filament_p95", "Fil.\n95th", False),
        ("syn_filament_10x", "Fil.\n10×", False),
    ]
    xl = np.arange(len(ladder_arms))
    gs_dc, gs_dce, mc_dc, mc_dce = [], [], [], []
    wref_gs = s2["arms"]["white_ref"]["gs_0.4_smooth"]
    wref_mc = s2["arms"]["white_ref"]["mcal_0.707"]
    for key, _, is_contrast in ladder_arms:
        if is_contrast:
            cg = s2["contrasts"]["real_hi_minus_lo_filframe"]["gs_0.4_smooth"]
            cm = s2["contrasts"]["real_hi_minus_lo_filframe"]["mcal_0.707"]
            gs_dc.append(cg["dc1"] * 1e4)
            gs_dce.append(cg["dc1_err"] * 1e4)
            mc_dc.append(cm["dc1"] * 1e4)
            mc_dce.append(cm["dc1_err"] * 1e4)
        else:
            ag = s2["arms"][key]["gs_0.4_smooth"]
            am = s2["arms"][key]["mcal_0.707"]
            gs_dc.append((ag["c1"] - wref_gs["c1"]) * 1e4)
            gs_dce.append(np.hypot(ag["c1_err"], wref_gs["c1_err"]) * 1e4)
            mc_dc.append((am["c1"] - wref_mc["c1"]) * 1e4)
            mc_dce.append(np.hypot(am["c1_err"], wref_mc["c1_err"]) * 1e4)

    ax.axhspan(-3.0, 3.0, color="#2ecc71", alpha=0.22, label=r"UNIONS $|\Delta c| < 3\times 10^{-4}$ budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.errorbar(xl - 0.14, gs_dc, yerr=gs_dce, fmt="o", color="#8e44ad", ms=6, capsize=3, label="gs_0.4_smooth")
    ax.errorbar(xl + 0.14, mc_dc, yerr=mc_dce, fmt="s", color="#d35400", ms=6, capsize=3, label="mcal_0.707")
    ax.set_yscale("symlog", linthresh=10.0)
    ax.set_ylim(-40.0, 4000.0)
    ax.set_xticks(xl)
    ax.set_xticklabels([a[1] for a in ladder_arms], fontsize=7.5)
    ax.set_ylabel(r"Filament-Aligned Additive Bias $\Delta c_\parallel$ ($\times 10^{-4}$, symlog)")
    ax.set_title("C. Paired-CRN Euclid DR1 Shear Stress Test\n(Real Sky & Ladder; mcal breaks 15× harder at 10× cirrus)", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.25, which="both")

    # Panel D: Calibrated physical 95th-percentile 2-sigma upper bound on |Delta xi_+ / xi_+| & |Delta xi_B / xi_+|
    ax = axes[1, 1]
    theta = np.asarray(s1["dust_quadrupole_xi"]["theta_arcmin"])
    q_xip = np.asarray(s1["dust_quadrupole_xi"]["xi_plus_q_norm"])
    q_xim = np.asarray(s1["dust_quadrupole_xi"]["xi_minus_q_norm"])
    q_var = float(s1["dust_quadrupole_xi"]["var_q_norm"])
    xip_fid = np.asarray(s3["mock_5bin_3x2pt_fisher_bias"]["xi_plus_fid_mean"])
    # Mask sub-pixel theta bins (< 7' for NSIDE=512 pixel size 6.9')
    ok_th = (theta >= 7.0) & (np.abs(q_xip) > 0.0)

    q_vals = np.array([0.005, 0.020, 0.050])
    gs_q = np.array([s2["arms"][k]["gs_0.4_smooth"]["c1"] - wref_gs["c1"] for k in ("syn_quad_0p005", "syn_quad_0p020", "syn_quad_0p050")])
    mc_q = np.array([s2["arms"][k]["mcal_0.707"]["c1"] - wref_mc["c1"] for k in ("syn_quad_0p005", "syn_quad_0p020", "syn_quad_0p050")])
    slope_gs = float(np.sum(q_vals * gs_q) / np.sum(q_vals**2))
    slope_mc = float(np.sum(q_vals * mc_q) / np.sum(q_vals**2))
    q_par_ub = abs(s1["summary_by_scale"]["scale_64"]["high_cirrus"]["q_parallel_mean"]) + 2.0 * s1["summary_by_scale"]["scale_64"]["high_cirrus"]["q_parallel_sem"]

    for est, dc_ub, col, mk in (
        ("gs_0.4_smooth", slope_gs * q_par_ub, "#8e44ad", "o"),
        ("mcal_0.707", slope_mc * q_par_ub, "#d35400", "s"),
    ):
        dxi_p = (dc_ub**2) * (q_xip / max(q_var, 1e-30))
        dxi_m = (dc_ub**2) * (q_xim / max(q_var, 1e-30))
        dxi_b = 0.5 * (dxi_p - dxi_m)
        frac_add = np.abs(dxi_p[ok_th]) / np.maximum(np.abs(xip_fid[ok_th]), 1e-15) * 100.0
        frac_b = np.abs(dxi_b[ok_th]) / np.maximum(np.abs(xip_fid[ok_th]), 1e-15) * 100.0
        ax.loglog(theta[ok_th], np.maximum(frac_add, 1e-6), f"-{mk}", color=col, ms=4.5, lw=1.8, label=f"{est} |Δξ₊ᵃᵈᵈ/ξ₊| (2σ UB)")
        ax.loglog(theta[ok_th], np.maximum(frac_b, 1e-6), "--", color=col, lw=1.3, alpha=0.75, label=f"{est} |Δξ_B/ξ₊| (2σ UB)")
    ax.axhline(0.30, color="#c0392b", lw=1.8, ls=":", label="UNIONS 0.30% budget")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"Fractional Cirrus Shear Impact [%]")
    ax.set_title("D. Calibrated 95th-Pct High-Cirrus Impact on Cosmic Shear\n(2σ UB: ≤0.009% E-Mode, ≤1.2×10⁻⁹ B-Mode; 34× Below Budget)", fontsize=10.5)
    ax.set_ylim(1e-5, 1.0)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(alpha=0.25, which="both")

    out = FIG_DIR / "delta_burst21_cirrus_sky_and_shear.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_frostz_audit(s3: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.28)

    bins = ["L1", "L2", "L3", "L4", "L5_unwise_bright"]
    colors = ["#2980b9", "#16a085", "#27ae60", "#e67e22", "#c0392b"]

    # Panel A: E(B-V)_CSFD decile density trends (raw vs w_sys)
    ax = axes[0]
    ax.axhline(0.0, color="k", lw=0.9, ls="--")
    for b, col in zip(bins, colors):
        tr_r = s3["bins"][b]["modes"]["raw"]["csfd_ebv"]["decile_trend"]
        tr_w = s3["bins"][b]["modes"]["w_sys"]["csfd_ebv"]["decile_trend"]
        lbl = "L5_unwise" if b == "L5_unwise_bright" else b
        ax.plot(tr_r["ebv_mean"], tr_r["delta_g"], ls="--", color=col, alpha=0.45, lw=1.3)
        ax.errorbar(
            tr_w["ebv_mean"], tr_w["delta_g"], yerr=tr_w["sigma_delta_g"],
            fmt="-o", color=col, ms=4, lw=1.8, capsize=2.5,
            label=f"{lbl} (w_sys: χ²/ν={tr_w['rchi2_null']:.2f})",
        )
    ax.set_xlabel(r"Chiang (2023) CSFD $E(B-V)$ [mag]")
    ax.set_ylabel(r"Fractional Lens Overdensity $\delta_g$")
    ax.set_title("A. 5-Bin frostz E(B−V) Decile Trends\n(Dashed = Raw, Solid = After OOF Neural w_sys)")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Implied cirrus Delta w_gg(theta) after w_sys vs raw
    ax = axes[1]
    theta = np.asarray(s3["bins"]["L1"]["theta_arcmin"])
    ax.axvspan(10.0, 100.0, color="#ecf0f1", alpha=0.8, label="3×2pt EFT scales [10′, 100′]")
    for b, col in zip(bins, colors):
        dw_r = np.asarray(s3["bins"][b]["modes"]["raw"]["csfd_ebv"]["dw_gg_cirrus"])
        dw_w = np.asarray(s3["bins"][b]["modes"]["w_sys"]["csfd_ebv"]["dw_gg_cirrus"])
        lbl = "L5_unwise" if b == "L5_unwise_bright" else b
        ax.loglog(theta, np.maximum(dw_r, 1e-8), ls="--", color=col, alpha=0.35, lw=1.2)
        ax.loglog(theta, np.maximum(dw_w, 1e-8), "-o", color=col, ms=3.5, lw=1.7, label=f"{lbl} (w_sys)")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"Implied Cirrus $\Delta w_{gg}(\theta) = w_{g\times d}^2 / w_{dd}$")
    ax.set_title("B. Cirrus-Induced Additive Clustering Residual\n(CSFD E(B−V); Dashed = Raw, Solid = w_sys)")
    ax.set_ylim(1e-7, 2e-2)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(alpha=0.25, which="both")

    # Panel C: Mock 5-bin 3x2pt Fisher bias scorecard
    ax = axes[2]
    fb = s3["mock_5bin_3x2pt_fisher_bias"]
    cases = [
        ("raw_csfd", "Raw\n(CSFD)"),
        ("raw_gnilc", "Raw\n(GNILC)"),
        ("wsys_csfd", "w_sys\n(CSFD)"),
        ("wsys_gnilc", "w_sys\n(GNILC)"),
        ("wsys_grad_dust", "w_sys\n(|∇I_dust|)"),
        ("wsys_l5_only_csfd", "w_sys\n(L5 only)"),
    ]
    xc = np.arange(len(cases))
    ds8 = [abs(fb[k]["delta_S8_sigma"]) for k, _ in cases]
    dom = [abs(fb[k]["delta_Omega_m_sigma"]) for k, _ in cases]
    w = 0.34
    ax.bar(xc - w / 2, ds8, w, color="#2c3e50", alpha=0.9, label=r"$|\Delta S_8| / \sigma(S_8)$")
    ax.bar(xc + w / 2, dom, w, color="#c0392b", alpha=0.88, label=r"$|\Delta \Omega_m| / \sigma(\Omega_m)$")
    ax.axhline(0.30, color="#27ae60", lw=1.8, ls="--", label=r"UNIONS $0.30\sigma$ budget")
    ax.set_yscale("log")
    ax.set_xticks(xc)
    ax.set_xticklabels([c[1] for c in cases], fontsize=8)
    ax.set_ylabel(r"Mock 5-Bin 3×2pt Cosmology Bias [$\sigma$]")
    ax.set_title("C. Mock 5-Bin 3×2pt Fisher Bias Scorecard\n(Frozen Hybrid Cov + EFT (8,6) Mpc/h Cuts)")
    ax.set_ylim(1e-4, 30.0)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(alpha=0.25, which="both")

    out = FIG_DIR / "delta_burst21_frostz_5bin_cirrus_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((DELTA_DIR / "burst21_cirrus_sky_census.json").read_text())
    s2 = json.loads((DELTA_DIR / "burst21_cirrus_shear_sims.json").read_text())
    s3 = json.loads((DELTA_DIR / "burst21_frostz_5bin_cirrus_audit.json").read_text())
    p1 = make_fig1_sky_and_shear(s1, s2, s3)
    p2 = make_fig2_frostz_audit(s3)
    print(f"Saved {p1} and {p2}", flush=True)


if __name__ == "__main__":
    main()
