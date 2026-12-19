#!/usr/bin/env python3
"""River 1 Wave 21 (Stage 2): Pooled Ratio-of-Sums Closure, Mock UNIONS
4,582 deg^2 Cosmic-Shear Fisher Propagation, JSON Summary Export & Figures.

Strictly Euclid DR1-only + PSF stars + single-exposure observing metadata +
synthetic/injected Balrog mocks + mock Fisher spectra (ZERO real UNIONS galaxy
shear, ZERO unblinded cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.observe.unions_multiepoch_genshear import (
    DELTA_IQ_LADDER_ARCSEC,
    ESTIMATOR_LABELS,
    ESTIMATOR_NAMES,
    N_TOMO_BINS,
    TOMO_BINS,
    UNIONS_C_BUDGET,
    UNIONS_CS_AREA_DEG2,
    UNIONS_DS8_BUDGET,
    UNIONS_M_BUDGET,
    UNIONS_N_EFF_FID,
    UNIONS_SIGMA_E_FID,
    UNIONS_XI_BUDGET,
    pooled_shear_metrics,
    propagate_multiepoch_to_unions_fisher,
)

BALROG_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_balrog_multiepoch.npz")
DIST_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_tiles_dist.npz")
META_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_stacks_meta.json")

OUT_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_multiepoch_vs_coadd_genshear_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_LADDER = FIG_DIR / "r1_w21_unions_stack_heterogeneity_and_bias_ladder.png"
FIG_FOM = FIG_DIR / "r1_w21_multiepoch_vs_coadd_fom_and_cosmo_budget.png"


def log(*args: object) -> None:
    print(f"[r1w21-cosmo {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _compute_subset_metrics(
    data: Any,
    est: str,
    mask: np.ndarray,
    g_true: float,
) -> dict[str, float]:
    """Compute exact pooled ratio-of-sums metrics for one estimator on a boolean mask."""
    sids = data["stack_id"][mask]
    e1_psf_eff = data["e1_psf_eff"][mask]

    e1_p = data[f"{est}__g_pos__e1"][mask]
    e1_m = data[f"{est}__g_neg__e1"][mask]
    w_p = data[f"{est}__g_pos__w"][mask]
    w_m = data[f"{est}__g_neg__w"][mask]

    e1_pp = data[f"{est}__psf_pos__e1"][mask]
    e2_pp = data[f"{est}__psf_pos__e2"][mask]
    w_pp = data[f"{est}__psf_pos__w"][mask]
    e1_pm = data[f"{est}__psf_neg__e1"][mask]
    w_pm = data[f"{est}__psf_neg__w"][mask]

    if est != "me_mcal_0707":
        R11_p = data[f"{est}__g_pos__R11"][mask]
        R11_m = data[f"{est}__g_neg__R11"][mask]
        R11_pp = data[f"{est}__psf_pos__R11"][mask]
        R11_pm = data[f"{est}__psf_neg__R11"][mask]
        R_ns = 0.5 * (data[f"{est}__psf_pos__R11"][mask] + data[f"{est}__psf_pos__R22"][mask])
    else:
        # Metacalibration exact R = <R_gamma>_{sel} + R_sel on the subset
        rg = data[f"{est}__psf_pos__r_gamma"][mask]
        sel_1p = data[f"{est}__psf_pos__sel_1p"][mask].astype(bool)
        sel_1m = data[f"{est}__psf_pos__sel_1m"][mask].astype(bool)
        sel_ns = (w_pp > 0.5) & np.isfinite(e1_pp)
        ok_rg = sel_ns & np.isfinite(rg)
        r_gamma_bar = float(np.mean(rg[ok_rg])) if np.any(ok_rg) else 0.7
        ok_1p = sel_1p & np.isfinite(e1_pp)
        ok_1m = sel_1m & np.isfinite(e1_pp)
        if np.any(ok_1p) and np.any(ok_1m):
            r_sel = (float(np.mean(e1_pp[ok_1p])) - float(np.mean(e1_pp[ok_1m]))) / 0.02
        else:
            r_sel = 0.0
        r_eff = max(r_gamma_bar + r_sel, 0.1)
        R11_p = w_p * r_eff
        R11_m = w_m * r_eff
        R11_pp = w_pp * r_eff
        R11_pm = w_pm * r_eff
        R_ns = w_pp * r_eff

    return pooled_shear_metrics(
        e1_p, e1_m, w_p, w_m, R11_p, R11_m, g_true, sids,
        e1_psf_pos=e1_pp, e1_psf_neg=e1_pm,
        w_psf_pos=w_pp, w_psf_neg=w_pm,
        R11_psf_pos=R11_pp, R11_psf_neg=R11_pm,
        e1_psf_eff=e1_psf_eff,
        e1_ns=e1_pp, e2_ns=e2_pp, w_ns=w_pp, R_ns=R_ns,
    )


def make_figures(
    summary: dict[str, Any],
    dist: Any,
) -> None:
    """Generate the two publication-grade Wave 21 PNG figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
    })

    colors = {
        "coadd_gs_exact_psf": "#1f77b4",
        "coadd_gs_naive_psf": "#d62728",
        "coadd_gs_seeing_wgt": "#2ca02c",
        "me_gs_decoupled": "#9467bd",
        "me_mcal_0707": "#ff7f0e",
    }
    markers = {
        "coadd_gs_exact_psf": "o",
        "coadd_gs_naive_psf": "X",
        "coadd_gs_seeing_wgt": "s",
        "me_gs_decoupled": "D",
        "me_mcal_0707": "^",
    }
    short_labels = {
        "coadd_gs_exact_psf": "Coadd gs (exact w_k PSF)",
        "coadd_gs_naive_psf": "Coadd gs (naive 1/N PSF)",
        "coadd_gs_seeing_wgt": "Coadd gs (seeing-wgt)",
        "me_gs_decoupled": "Multi-epoch gs (Recipe B)",
        "me_mcal_0707": "Multi-epoch mcal_0.707",
    }

    # --- Figure 1: Empirical UNIONS stack heterogeneity + Delta_IQ bias ladder ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)

    # Panel (0, 0): Empirical within-tile Delta IQ_exp distribution
    ax = axes[0, 0]
    diq = dist["delta_iq"]
    emp_s = summary["empirical_survey"]["delta_iq_arcsec"]
    ax.hist(diq, bins=45, range=(0.0, 0.70), color="#3b6ea5", alpha=0.78, edgecolor="white", linewidth=0.4)
    for pct, lbl, col in [("p25", "Q1/Q2", "#555555"), ("p50", "Median", "#111111"), ("p75", "Q3/Q4", "#555555"), ("p95", "P95", "#d62728")]:
        v = emp_s[pct]
        ax.axvline(v, color=col, linestyle="--" if pct != "p50" else "-", linewidth=1.4)
        ax.text(v + 0.008, ax.get_ylim()[1] * (0.88 if pct != "p75" else 0.76), f"{lbl}\n{v:.2f}\"", color=col, fontsize=8.5)
    ax.set_xlabel(r"Within-tile seeing spread $\Delta \mathrm{IQ}_{\rm exp} = \max(\mathrm{IQ}_k) - \min(\mathrm{IQ}_k)$ [arcsec]")
    ax.set_ylabel("UNIONS CFIS tiles ($n_{\\rm exp} \\in \\{3,4,5\\}$)")
    ax.set_title(f"Empirical UNIONS Seeing Heterogeneity (N = {summary['empirical_survey']['n_tiles_total']:,} tiles)")
    ax.grid(alpha=0.25)

    # Panel (0, 1): Empirical within-tile Delta e_PSF & weight ratio
    ax = axes[0, 1]
    de = dist["delta_e_psf"]
    wr = np.clip(dist["w_ratio"], 1.0, 12.0)
    hb = ax.hexbin(diq, de, gridsize=35, extent=(0.0, 0.65, 0.0, 0.16), cmap="viridis", mincnt=1)
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Tile count")
    ax.axhline(summary["empirical_survey"]["delta_e_psf"]["p50"], color="white", ls="--", lw=1.2)
    ax.axvline(emp_s["p50"], color="white", ls="--", lw=1.2)
    ax.set_xlabel(r"Within-tile $\Delta \mathrm{IQ}_{\rm exp}$ [arcsec]")
    ax.set_ylabel(r"Within-tile $\Delta e_{\rm PSF} = \max_{j,k}|e_{{\rm PSF},j} - e_{{\rm PSF},k}|$")
    ax.set_title(
        f"PSF Ellipticity Spread vs Seeing Spread (median $w_{{\\max}}/w_{{\\min}}$ = "
        f"{summary['empirical_survey']['w_ratio']['p50']:.2f})"
    )
    ax.grid(alpha=0.25)

    # Panel (1, 0): Multiplicative bias m(%) across controlled Delta_IQ ladder
    ax = axes[1, 0]
    x_lad = np.array(DELTA_IQ_LADDER_ARCSEC, dtype=np.float64)
    ax.axhspan(-UNIONS_M_BUDGET * 100, UNIONS_M_BUDGET * 100, color="#2ca02c", alpha=0.12, label="UNIONS $|m| < 0.30\\%$ budget")
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    offsets = np.linspace(-0.008, 0.008, len(ESTIMATOR_NAMES))
    for off, est in zip(offsets, ESTIMATOR_NAMES):
        ys = [100.0 * summary["ladder"][f"{d:.2f}"][est]["all"]["m"] for d in DELTA_IQ_LADDER_ARCSEC]
        ye = [100.0 * summary["ladder"][f"{d:.2f}"][est]["all"]["m_err"] for d in DELTA_IQ_LADDER_ARCSEC]
        ax.errorbar(
            x_lad + off, ys, yerr=ye,
            color=colors[est], marker=markers[est], lw=1.8, ms=6.5, capsize=3,
            label=short_labels[est],
        )
    ax.set_xlabel(r"Controlled within-tile $\Delta \mathrm{IQ}_{\rm exp}$ [arcsec]")
    ax.set_ylabel(r"Multiplicative shear bias $m$ [%]")
    ax.set_title("Multiplicative Bias $m$ Across Seeing-Heterogeneity Ladder ($S_1$–$S_4$)")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel (1, 1): PSF leakage alpha_PSF and |Delta c| across controlled Delta_IQ ladder
    ax = axes[1, 1]
    ax.axhspan(0.0, UNIONS_C_BUDGET * 1e4, color="#2ca02c", alpha=0.12, label=r"UNIONS $|\Delta c| < 3\times 10^{-4}$ budget")
    for off, est in zip(offsets, ESTIMATOR_NAMES):
        ys = [1e4 * summary["ladder"][f"{d:.2f}"][est]["all"]["abs_delta_c"] for d in DELTA_IQ_LADDER_ARCSEC]
        ax.plot(
            x_lad + off, ys,
            color=colors[est], marker=markers[est], lw=1.8, ms=6.5,
            label=short_labels[est],
        )
    ax.set_xlabel(r"Controlled within-tile $\Delta \mathrm{IQ}_{\rm exp}$ [arcsec]")
    ax.set_ylabel(r"Effective additive bias $|\Delta c| \times 10^4$")
    ax.set_title(r"Additive Bias $|\Delta c| = \sqrt{c_0^2 + (\alpha_{\rm PSF}\sigma_{e,{\rm PSF}})^2}$ vs $\Delta \mathrm{IQ}_{\rm exp}$")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)

    fig.suptitle("River 1 Wave 21: UNIONS Multi-Epoch Exposure Heterogeneity & Shear Bias Ladder", fontsize=13, fontweight="bold")
    fig.savefig(FIG_LADDER, dpi=180)
    plt.close(fig)

    # --- Figure 2: Per-bin S1-S4 m_b, Delta xi_+/xi_+, FoM & Cosmo Budget ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)

    # Panel (0, 0): Per-bin S1-S4 m_b on empirical UNIONS stacks
    ax = axes[0, 0]
    xb = np.arange(N_TOMO_BINS, dtype=np.float64)
    ax.axhspan(-UNIONS_M_BUDGET * 100, UNIONS_M_BUDGET * 100, color="#2ca02c", alpha=0.12, label="UNIONS $|m| < 0.30\\%$ budget")
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    boffs = np.linspace(-0.24, 0.24, len(ESTIMATOR_NAMES))
    for off, est in zip(boffs, ESTIMATOR_NAMES):
        ys = [100.0 * summary["empirical_balrog"][est]["by_bin"][b]["m"] for b in TOMO_BINS]
        ye = [100.0 * summary["empirical_balrog"][est]["by_bin"][b]["m_err"] for b in TOMO_BINS]
        ax.errorbar(
            xb + off, ys, yerr=ye,
            color=colors[est], marker=markers[est], lw=1.6, ms=6.5, capsize=3,
            label=short_labels[est],
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(TOMO_BINS)
    ax.set_ylabel(r"Multiplicative bias $m_b$ [%]")
    ax.set_title("Empirical UNIONS Stacks: Tomographic $m_b$ ($S_1$–$S_4$)")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel (0, 1): Fractional 2pt cosmic-shear bias |Delta xi_+ / xi_+| (%)
    ax = axes[0, 1]
    ax.axhspan(0.0, UNIONS_XI_BUDGET * 100, color="#2ca02c", alpha=0.12, label="UNIONS $|\\Delta \\xi_+/\\xi_+| < 0.30\\%$")
    for off, est in zip(boffs, ESTIMATOR_NAMES):
        ys = [100.0 * abs(summary["empirical_balrog"][est]["by_bin"][b]["delta_xi_frac"]) for b in TOMO_BINS]
        ax.bar(xb + off, ys, width=0.11, color=colors[est], alpha=0.85, label=short_labels[est])
    ax.set_xticks(xb)
    ax.set_xticklabels(TOMO_BINS)
    ax.set_ylabel(r"$|\Delta \xi_+ / \xi_+|$ [%]")
    ax.set_title(r"2-Point Cosmic-Shear Fractional Bias $|\Delta \xi_+ / \xi_+|$")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25, axis="y")

    # Panel (1, 0): Relative (S_8, Omega_m) FoM and |Delta S_8 / sigma|
    ax = axes[1, 0]
    y_pos = np.arange(len(ESTIMATOR_NAMES))
    fom_ref = summary["fisher_4582deg2"]["coadd_gs_exact_psf"]["FoM_S8_Om"]
    fom_rel = [summary["fisher_4582deg2"][e]["FoM_S8_Om"] / fom_ref for e in ESTIMATOR_NAMES]
    ds8 = [abs(summary["fisher_4582deg2"][e]["delta_S8_over_sigma"]) for e in ESTIMATOR_NAMES]
    bar_cols = [colors[e] for e in ESTIMATOR_NAMES]
    bars = ax.barh(y_pos, fom_rel, color=bar_cols, alpha=0.82, height=0.55)
    ax.axvline(1.0, color="#1f77b4", ls="--", lw=1.2)
    for bi, (fr, d8) in enumerate(zip(fom_rel, ds8)):
        ax.text(fr + 0.015, bi, f"{fr:.3f}x  (|ΔS₈/σ|={d8:.3f})", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_labels[e] for e in ESTIMATOR_NAMES])
    ax.set_xlim(0.0, max(fom_rel) * 1.48)
    ax.set_xlabel(r"Relative UNIONS $4,582\ {\rm deg}^2$ Cosmic-Shear $(S_8, \Omega_m)$ FoM")
    ax.set_title(r"Cosmological Precision (FoM) & Bias ($|\Delta S_8/\sigma| < 0.25$)")
    ax.grid(alpha=0.25, axis="x")

    # Panel (1, 1): Compute cost vs differential |Delta S_8 / sigma| architecture trade-off
    ax = axes[1, 1]
    t_ref = summary["timings_ms_per_obj"]["coadd_gs_exact_psf"]
    ann_offsets = {
        "coadd_gs_exact_psf": (12, -20),
        "coadd_gs_naive_psf": (12, -16),
        "coadd_gs_seeing_wgt": (12, 10),
        "me_gs_decoupled": (12, 10),
        "me_mcal_0707": (-118, -22),
    }
    diff_fisher = summary["paired_vs_me_gs_fisher"]
    for est in ESTIMATOR_NAMES:
        t_rel = summary["timings_ms_per_obj"][est] / max(t_ref, 1e-9)
        d8 = abs(diff_fisher[est]["delta_S8_over_sigma"])
        f_r = summary["fisher_4582deg2"][est]["FoM_S8_Om"] / fom_ref
        ax.scatter(t_rel, d8, s=180 * f_r, color=colors[est], marker=markers[est], edgecolor="black", linewidth=0.7, zorder=4)
        ax.annotate(
            f"{short_labels[est]}\n({t_rel:.1f}x, FoM={f_r:.3f}x)",
            (t_rel, d8),
            textcoords="offset points",
            xytext=ann_offsets[est],
            fontsize=8.0,
        )
    ax.axhspan(0.0, UNIONS_DS8_BUDGET, color="#2ca02c", alpha=0.12, label=r"UNIONS $|\Delta S_8/\sigma| < 0.25$ budget")
    ax.set_xscale("log")
    ax.set_ylim(-0.08, max(abs(diff_fisher[e]["delta_S8_over_sigma"]) for e in ESTIMATOR_NAMES) * 1.22)
    ax.set_xlabel("Relative shear-measurement compute cost (coadd gs = 1.0x)")
    ax.set_ylabel(r"Architecture shift $|\Delta S_8 / \sigma|$ vs multi-epoch gs")
    ax.set_title("Architecture Trade-Off: Shift vs Compute Cost (size $\\propto$ FoM)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25, which="both")

    fig.suptitle("River 1 Wave 21: Multi-Epoch vs Coadd genshear — FoM, Budget Closure & Architecture Verdict", fontsize=13, fontweight="bold")
    fig.savefig(FIG_FOM, dpi=180)
    plt.close(fig)
    log(f"Saved figures: {FIG_LADDER} and {FIG_FOM}")


def main() -> None:
    t0 = time.perf_counter()
    log("Loading Stage 1 Balrog arrays and empirical stack metadata...")
    data = np.load(BALROG_NPZ, allow_pickle=True)
    dist = np.load(DIST_NPZ, allow_pickle=True)
    meta = json.loads(META_JSON.read_text())

    g_true = float(meta["g_true"])
    is_emp = data["is_empirical"].astype(bool)
    bin_id = data["bin_id"].astype(np.int32)
    stratum = data["stratum"].astype(str)

    # 1. Empirical UNIONS stack metrics (all, per-bin S1-S4, and Q1-Q4 + P95)
    emp_balrog: dict[str, Any] = {}
    for est in ESTIMATOR_NAMES:
        all_m = _compute_subset_metrics(data, est, is_emp, g_true)
        by_bin: dict[str, Any] = {}
        for b_i, b_name in enumerate(TOMO_BINS):
            by_bin[b_name] = _compute_subset_metrics(data, est, is_emp & (bin_id == b_i), g_true)
        by_stratum: dict[str, Any] = {}
        for st_name in ("Q1", "Q2", "Q3", "Q4", "P95_extreme"):
            m_st = is_emp & (stratum == st_name)
            if np.any(m_st):
                by_stratum[st_name] = _compute_subset_metrics(data, est, m_st, g_true)
        emp_balrog[est] = {
            "all": all_m,
            "by_bin": by_bin,
            "by_stratum": by_stratum,
        }

    # 2. Controlled Delta_IQ_exp ladder metrics
    ladder_res: dict[str, Any] = {}
    for diq in DELTA_IQ_LADDER_ARCSEC:
        key = f"{diq:.2f}"
        st_name = f"ladder_dIQ_{diq:.2f}"
        m_lad = (~is_emp) & (stratum == st_name)
        ladder_res[key] = {}
        for est in ESTIMATOR_NAMES:
            all_l = _compute_subset_metrics(data, est, m_lad, g_true)
            by_bin_l = {
                b_name: _compute_subset_metrics(data, est, m_lad & (bin_id == b_i), g_true)
                for b_i, b_name in enumerate(TOMO_BINS)
            }
            ladder_res[key][est] = {"all": all_l, "by_bin": by_bin_l}

    # 3. Mock UNIONS 4,582 deg^2 cosmic-shear Fisher propagation
    # Anchor coadd_gs_exact_psf to fiducial UNIONS (n_eff, sigma_e) and scale all others by exact measured ratios
    ref_est = "coadd_gs_exact_psf"
    ref_neff_frac = np.array([emp_balrog[ref_est]["by_bin"][b]["n_eff_frac"] for b in TOMO_BINS], dtype=np.float64)
    ref_sige = np.array([emp_balrog[ref_est]["by_bin"][b]["sigma_e"] for b in TOMO_BINS], dtype=np.float64)

    fisher_out: dict[str, Any] = {}
    budget_table: dict[str, Any] = {}
    for est in ESTIMATOR_NAMES:
        m_vec = [emp_balrog[est]["by_bin"][b]["m"] for b in TOMO_BINS]
        a_vec = [emp_balrog[est]["by_bin"][b]["alpha_psf"] for b in TOMO_BINS]
        c_vec = [emp_balrog[est]["by_bin"][b]["abs_delta_c"] for b in TOMO_BINS]
        xi_vec = [abs(emp_balrog[est]["by_bin"][b]["delta_xi_frac"]) for b in TOMO_BINS]

        neff_f = np.array([emp_balrog[est]["by_bin"][b]["n_eff_frac"] for b in TOMO_BINS], dtype=np.float64)
        sige_m = np.array([emp_balrog[est]["by_bin"][b]["sigma_e"] for b in TOMO_BINS], dtype=np.float64)

        neff_scaled = np.asarray(UNIONS_N_EFF_FID) * (neff_f / np.maximum(ref_neff_frac, 1e-6))
        sige_scaled = np.asarray(UNIONS_SIGMA_E_FID) * (sige_m / np.maximum(ref_sige, 1e-6))

        f_res = propagate_multiepoch_to_unions_fisher(
            m_vec, a_vec, neff_scaled, sige_scaled, area_deg2=UNIONS_CS_AREA_DEG2
        )
        f_res["n_eff_scaled_arcmin2"] = neff_scaled.tolist()
        f_res["sigma_e_scaled"] = sige_scaled.tolist()
        fisher_out[est] = f_res

        max_m = max(abs(x) for x in m_vec)
        max_c = max(c_vec)
        max_xi = max(xi_vec)
        abs_ds8 = abs(float(f_res["delta_S8_over_sigma"]))
        budget_table[est] = {
            "label": ESTIMATOR_LABELS[est],
            "m_all": float(emp_balrog[est]["all"]["m"]),
            "m_all_err": float(emp_balrog[est]["all"]["m_err"]),
            "max_abs_m_bin": float(max_m),
            "max_abs_delta_c_bin": float(max_c),
            "max_abs_delta_xi_frac_bin": float(max_xi),
            "abs_delta_S8_over_sigma": abs_ds8,
            "FoM_S8_Om": float(f_res["FoM_S8_Om"]),
            "passes_m_0p30pct": bool(max_m < UNIONS_M_BUDGET),
            "passes_c_3e4": bool(max_c < UNIONS_C_BUDGET),
            "passes_xi_0p30pct": bool(max_xi < UNIONS_XI_BUDGET),
            "passes_ds8_0p25sig": bool(abs_ds8 < UNIONS_DS8_BUDGET),
            "passes_all_budgets": bool(
                (max_m < UNIONS_M_BUDGET)
                and (max_c < UNIONS_C_BUDGET)
                and (max_xi < UNIONS_XI_BUDGET)
                and (abs_ds8 < UNIONS_DS8_BUDGET)
            ),
        }

    # Add relative FoM and relative compute cost + exact paired differences vs me_gs_decoupled
    fom_ref = fisher_out[ref_est]["FoM_S8_Om"]
    t_ref = meta["timings_ms_per_obj"][ref_est]
    for est in ESTIMATOR_NAMES:
        budget_table[est]["relative_FoM"] = float(fisher_out[est]["FoM_S8_Om"] / fom_ref)
        budget_table[est]["relative_compute_cost"] = float(meta["timings_ms_per_obj"][est] / max(t_ref, 1e-9))

    # Exact paired difference Delta m = m(est) - m(me_gs_decoupled) with leave-one-stack-out jackknife
    paired_vs_me_gs: dict[str, Any] = {}
    paired_vs_me_gs_fisher: dict[str, Any] = {}
    emp_sids = np.unique(data["stack_id"][is_emp])
    for est in ESTIMATOR_NAMES:
        dm_all = emp_balrog[est]["all"]["m"] - emp_balrog["me_gs_decoupled"]["all"]["m"]
        jks = []
        for s_excl in emp_sids:
            mk = is_emp & (data["stack_id"] != s_excl)
            m_e = _compute_subset_metrics(data, est, mk, g_true)["m"]
            m_r = _compute_subset_metrics(data, "me_gs_decoupled", mk, g_true)["m"]
            jks.append(m_e - m_r)
        jks_a = np.asarray(jks, dtype=np.float64)
        dm_err = float(math.sqrt(((len(emp_sids) - 1.0) / len(emp_sids)) * float(np.sum((jks_a - np.mean(jks_a)) ** 2))))
        dm_by_bin = {
            b: float(emp_balrog[est]["by_bin"][b]["m"] - emp_balrog["me_gs_decoupled"]["by_bin"][b]["m"])
            for b in TOMO_BINS
        }
        dm_by_stratum = {
            st: float(emp_balrog[est]["by_stratum"][st]["m"] - emp_balrog["me_gs_decoupled"]["by_stratum"][st]["m"])
            for st in ("Q1", "Q2", "Q3", "Q4", "P95_extreme")
            if st in emp_balrog[est]["by_stratum"]
        }
        paired_vs_me_gs[est] = {
            "delta_m_all": float(dm_all),
            "delta_m_all_err": dm_err,
            "delta_m_by_bin": dm_by_bin,
            "delta_m_by_stratum": dm_by_stratum,
            "abs_delta_c_all": float(emp_balrog[est]["all"]["abs_delta_c"]),
            "passes_diff_m_0p30pct": bool(abs(dm_all) < UNIONS_M_BUDGET),
            "passes_all_c_3e4": bool(emp_balrog[est]["all"]["abs_delta_c"] < UNIONS_C_BUDGET),
        }
        # Propagate differential (Delta m_b, alpha_PSF,b) to mock UNIONS 4,582 deg^2 cosmic shear
        dm_vec = [dm_by_bin[b] for b in TOMO_BINS]
        a_vec = [emp_balrog[est]["by_bin"][b]["alpha_psf"] for b in TOMO_BINS]
        f_diff = propagate_multiepoch_to_unions_fisher(
            dm_vec,
            a_vec,
            fisher_out[est]["n_eff_scaled_arcmin2"],
            fisher_out[est]["sigma_e_scaled"],
            area_deg2=UNIONS_CS_AREA_DEG2,
        )
        paired_vs_me_gs_fisher[est] = f_diff

    summary = {
        "wave": "River 1 Wave 21",
        "blinding_contract": "Strictly Euclid DR1-only + PSF stars + single-exposure observing metadata + synthetic/injected Balrog mocks + mock Fisher spectra (ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1)",
        "budgets": {
            "m": UNIONS_M_BUDGET,
            "abs_delta_c": UNIONS_C_BUDGET,
            "delta_xi_frac": UNIONS_XI_BUDGET,
            "abs_delta_S8_over_sigma": UNIONS_DS8_BUDGET,
        },
        "empirical_survey": meta["empirical_survey"],
        "timings_ms_per_obj": meta["timings_ms_per_obj"],
        "empirical_balrog": emp_balrog,
        "ladder": ladder_res,
        "fisher_4582deg2": fisher_out,
        "budget_summary": budget_table,
        "paired_vs_me_gs": paired_vs_me_gs,
        "paired_vs_me_gs_fisher": paired_vs_me_gs_fisher,
        "wall_seconds_stage1": float(meta["wall_seconds"]),
        "wall_seconds_stage2": float(time.perf_counter() - t0),
    }

    OUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_SUMMARY_JSON}")

    make_figures(summary, dist)

    # Print crisp summary table to stdout
    log("=== WAVE 21 BUDGET & ARCHITECTURE SUMMARY (Empirical UNIONS Stacks) ===")
    for est in ESTIMATOR_NAMES:
        bt = budget_table[est]
        log(
            f"  {est:22s}: m_all={100*bt['m_all']:+.3f}±{100*bt['m_all_err']:.3f}%, "
            f"max|m_b|={100*bt['max_abs_m_bin']:.3f}%, max|Δc|={bt['max_abs_delta_c_bin']:.2e}, "
            f"max|Δξ/ξ|={100*bt['max_abs_delta_xi_frac_bin']:.3f}%, "
            f"|ΔS8/σ|={bt['abs_delta_S8_over_sigma']:.3f}, "
            f"FoM={bt['relative_FoM']:.3f}x, cost={bt['relative_compute_cost']:.1f}x, "
            f"PASS={bt['passes_all_budgets']}"
        )


if __name__ == "__main__":
    main()
