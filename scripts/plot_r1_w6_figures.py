#!/usr/bin/env python3
"""Generate publication-grade figures for River 1 Wave 6.

Reads:
  - /project/6001537/cmurray/holiday_watershed/data/r1_w6_epoch_template_and_real_coadd.json
  - /project/6001537/cmurray/holiday_watershed/data/r1_w6_realistic_coadd_bmode_budget.json
  - /project/6001537/cmurray/holiday_watershed/data/r1_w6_euclid_dr1_psf_purity_stress.json

Writes:
  - /project/6001537/cmurray/holiday_watershed/figures/r1_w6_epoch_template_drift_and_cv.png
  - /project/6001537/cmurray/holiday_watershed/figures/r1_w6_real_sky_and_mock_coadd_bmode_budget.png
  - /project/6001537/cmurray/holiday_watershed/figures/r1_w6_euclid_dr1_psf_star_purity_stress.png

HARD BLINDING WALL: Strictly star/PSF diagnostics, pure B-mode statistics, Euclid DR1
star/galaxy purity, and mock simulations ONLY. ZERO real galaxy E-mode shear or cosmology.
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

EPOCH_JSON = DATA_DIR / "r1_w6_epoch_template_and_real_coadd.json"
COADD_JSON = DATA_DIR / "r1_w6_realistic_coadd_bmode_budget.json"
DR1_JSON = DATA_DIR / "r1_w6_euclid_dr1_psf_purity_stress.json"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 160,
})


def make_fig1_epoch_drift_and_cv(d: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    epochs = d["metadata"]["epochs"]
    td = d["template_drift"]

    # Panel A: 8x8 pairwise drift heatmap
    ax = axes[0]
    mat = np.array(td["pairwise_rms_de"], dtype=float) * 1e3  # in units of 10^-3
    for i, ep in enumerate(epochs):
        mat[i, i] = td["epoch_summary"][ep]["null_split_half_rms_de"] * 1e3 / np.sqrt(2.0)
    im = ax.imshow(mat, cmap="viridis", origin="lower", vmin=0.0, vmax=max(10.0, float(np.nanmax(mat))))
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels(epochs, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(epochs)))
    ax.set_yticklabels(epochs, fontsize=8.5)
    for i in range(len(epochs)):
        for j in range(len(epochs)):
            val = mat[i, j]
            col = "white" if val < 0.6 * np.nanmax(mat) else "black"
            txt = f"{val:.1f}" if i != j else f"({val:.1f})"
            ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=7.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"Pairwise $\mathrm{RMS}(\Delta e)$ [$\times 10^{-3}$]")
    ax.set_title("A. 40-CCD Optical Template Drift (2017–2025)\n(diagonal: within-epoch noise floor)")

    # Panel B: Epoch vs global drift + Pearson r
    ax = axes[1]
    x = np.arange(len(epochs))
    vs_g = [td["epoch_summary"][ep]["rms_de_vs_global"] * 1e3 for ep in epochs]
    null_n = [td["epoch_summary"][ep]["null_split_half_rms_de"] * 1e3 / np.sqrt(2.0) for ep in epochs]
    phys = [td["epoch_summary"][ep]["true_physical_drift_rms_de"] * 1e3 for ep in epochs]
    corr1 = [td["epoch_summary"][ep]["corr_de1_vs_global"] for ep in epochs]

    w = 0.27
    ax.bar(x - w, vs_g, width=w, color="#2b6cb0", label=r"Raw $\mathrm{RMS}(\Delta e)$ vs global")
    ax.bar(x, null_n, width=w, color="#a0aec0", label=r"Noise floor (split-half / $\sqrt{2}$)")
    ax.bar(x + w, phys, width=w, color="#dd6b20", label=r"Physical drift (quadrature)")
    ax.set_xticks(x)
    ax.set_xticklabels(epochs, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel(r"40-CCD Template $\mathrm{RMS}(\Delta e)$ [$\times 10^{-3}$]")
    ax.set_ylim(0, max(vs_g) * 1.48)
    ax.grid(axis="y", alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(x, corr1, "o-", color="#2f855a", lw=1.8, ms=5, label=r"Pearson $r(\delta e_1)$ vs global")
    ax2.set_ylabel(r"Spatial correlation $r(\delta e_1)$", color="#2f855a")
    ax2.set_ylim(0.90, 1.015)
    ax2.tick_params(axis="y", colors="#2f855a")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.3, ncol=2)
    ax.set_title("B. Yearly Drift vs Global Template\n(r = 0.949–0.992 across 9 years)")

    # Panel C: Strict 5-fold night-grouped CV across strata
    ax = axes[2]
    strata = ["all", "Q1_sparse", "sharp_lt055", "Q1_and_sharp"]
    slabels = ["All\n(2.81M)", "Q1 Sparse\n(325k)", "Sharp <0.55\"\n(195k)", "Q1 + Sharp\n(30k)"]
    methods = [
        ("psfex_deg3", "PSFEx deg-3", "#e53e3e"),
        ("static_res_deg1", "Global static + deg-1", "#2b6cb0"),
        ("static_res_rbf", "Global static + RBF", "#319795"),
        ("epoch_res_deg1", "Yearly epoch + deg-1", "#805ad5"),
        ("rolling_res_deg1", "±180d rolling + deg-1", "#dd6b20"),
    ]
    xs = np.arange(len(strata))
    bw = 0.15
    for k, (mkey, mlbl, col) in enumerate(methods):
        vals = [d["cv_metrics"][st][mkey]["sigma_mad_de"] * 1e3 for st in strata]
        ax.bar(xs + (k - 2) * bw, vals, width=bw, color=col, label=mlbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels, fontsize=8.5)
    ax.set_ylabel(r"Held-out $\sigma_{\mathrm{MAD}}(\delta e)$ [$\times 10^{-3}$]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax.set_title("C. Strict 5-Fold Night-Grouped CV\n(Single survey-wide template matches/beats epoch)")

    fig.suptitle(
        "River 1 Wave 6: MegaCam 40-CCD Optical Template Stability (16,872 Exposures, 433 Nights, 2017–2025)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w6_epoch_template_drift_and_cv.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_coadd_bmode_budget(d_real: dict, d_mock: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    db7_all = d_real["metadata"]["db7_reference"]["all_mx2_4arcmin"]
    db7_all_e = d_real["metadata"]["db7_reference"]["all_mx2_4arcmin_err"]
    db7_q1 = d_real["metadata"]["db7_reference"]["Q1_mx2_4arcmin"]
    db7_q1_e = d_real["metadata"]["db7_reference"]["Q1_mx2_4arcmin_err"]

    styles = {
        "prod_psfex": ("UNIONS prod PSFEx (q1,q2)", "#718096", ":", "s"),
        "psfex_deg3": ("PSFEx deg-3 (held-out)", "#e53e3e", "-", "o"),
        "static_res_deg1": ("Global static + deg-1", "#2b6cb0", "-", "^"),
        "static_res_rbf": ("Global static + RBF", "#319795", "--", "v"),
        "epoch_res_deg1": ("Yearly epoch + deg-1", "#805ad5", "-.", "D"),
    }

    # Panel A: Direct Real-Sky Multi-Exposure Coadd <M_x^2(R)> in Q1 sparse
    ax = axes[0]
    rc = d_real["real_coadd_bmodes"]["Q1_sparse_real_coadd_allvisits"]
    for m, (lbl, col, ls, mk) in styles.items():
        if m not in rc:
            continue
        r = np.array(rc[m]["r_ap_arcmin"])
        y = np.abs(np.array(rc[m]["de_mx2"]))
        ye = np.array(rc[m]["de_mx2_err"])
        ax.errorbar(r, np.maximum(y, 1e-9), yerr=ye, color=col, ls=ls, marker=mk, ms=4.5, lw=1.6, label=lbl, capsize=2)
    ax.axhspan(db7_q1 - db7_q1_e, db7_q1 + db7_q1_e, color="#f6ad55", alpha=0.25)
    ax.axhline(db7_q1, color="#c05621", ls="--", lw=1.5, label=f"DB7 obs Q1 (4'): {db7_q1:.2e}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Aperture radius $R$ [arcmin]")
    ax.set_ylabel(r"$|\langle M_\times^2(R) \rangle|$ of PSF residuals")
    ax.set_title("A. Real-Sky Coadd Reserve Stars (Q1 Sparse)\nDirect seeing-weighted multi-visit stacking")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center left", fontsize=7.3, frameon=True)

    # Panel B: Realistic Non-Prior-Equals-Truth 5-Exposure Coadd Mock (UNIONS_all & UNIONS_Q1_sparse)
    ax = axes[1]
    r_m = np.array(d_mock["metadata"]["r_ap_arcmin"])
    for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf", "epoch_res_deg1"):
        lbl, col, ls, mk = styles[m]
        y_q1 = np.abs(np.array(d_mock["regimes"]["UNIONS_Q1_sparse"]["methods"][m]["mx2_mean"]))
        ye_q1 = np.array(d_mock["regimes"]["UNIONS_Q1_sparse"]["methods"][m]["mx2_sem"])
        ax.errorbar(r_m, np.maximum(y_q1, 1e-10), yerr=ye_q1, color=col, ls=ls, marker=mk, ms=4.5, lw=1.7, label=lbl, capsize=2)
    ax.axhspan(db7_q1 - db7_q1_e, db7_q1 + db7_q1_e, color="#f6ad55", alpha=0.25)
    ax.axhline(db7_q1, color="#c05621", ls="--", lw=1.5, label=f"DB7 obs Q1 (4'): {db7_q1:.2e}")
    ax.axhline(db7_all, color="#2d3748", ls=":", lw=1.3, label=f"DB7 obs All (4'): {db7_all:.2e}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Aperture radius $R$ [arcmin]")
    ax.set_ylabel(r"Coadd $|\langle M_\times^2(R) \rangle|$ (64 tiles, 44.4 deg$^2$)")
    ax.set_title("B. Realistic 5-Exp Coadd Mock (Q1 Sparse)\nDisjoint truth/prior nights + epoch drift")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center left", fontsize=7.3, frameon=True)

    # Panel C: Summary <M_x^2(4')> budget across all 4 realistic UNIONS regimes vs DB7 observed
    ax = axes[2]
    reg_keys = ["UNIONS_all", "UNIONS_Q1_sparse", "UNIONS_Q4_dense", "UNIONS_sharp_lt055"]
    reg_lbls = ["UNIONS\nAll", "UNIONS\nQ1 Sparse", "UNIONS\nQ4 Dense", "UNIONS\nSharp <0.55\""]
    m_keys = ["psfex_deg3", "static_res_deg1", "static_res_rbf", "epoch_res_deg1"]
    xs = np.arange(len(reg_keys))
    bw = 0.18
    for k, m in enumerate(m_keys):
        lbl, col, _, _ = styles[m]
        vals = [max(abs(d_mock["regimes"][rk]["methods"][m]["mx2_4arcmin"]), 1e-10) for rk in reg_keys]
        ax.bar(xs + (k - 1.5) * bw, vals, width=bw, color=col, label=lbl)
    # Plot DB7 observed reference markers per regime
    obs_y = [d_mock["regimes"][rk]["db7_obs_mx2_4"] for rk in reg_keys]
    obs_e = [d_mock["regimes"][rk]["db7_obs_mx2_4_err"] for rk in reg_keys]
    ax.errorbar(xs, obs_y, yerr=obs_e, fmt="k*", ms=10, capsize=4, lw=1.5, zorder=10, label="DB7 obs UNIONS (4')")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(reg_lbls, fontsize=8.5)
    ax.set_ylabel(r"$|\langle M_\times^2(4') \rangle|$ Budget")
    ax.set_title("C. Realistic Coadd 4' B-Mode Budget vs DB7\n(Empirical UNIONS star density & seeing)")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.suptitle(
        "River 1 Wave 6: Real-Sky & Realistic Non-Prior-Equals-Truth Coadd <5' B-Mode Budget vs Delta Burst 7",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w6_real_sky_and_mock_coadd_bmode_budget.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_dr1_purity_stress(d: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))

    # Panel A: Euclid DR1 Wide North (VIS<25 & 184 deg^2) contamination vs magnitude and seeing
    ax = axes[0]
    c_vis = d["census_dr1_wide_vis25"]
    c_184 = d["census_dr1_north_184deg2"]
    mag_bins = ["r<19", "19-20", "20-21", "21-22"]
    see_bins = ["sharp_lt055", "good_055_070", "med_070_085", "poor_gt085"]
    see_lbls = ["<0.55\"", "0.55–0.70\"", "0.70–0.85\"", ">0.85\""]

    x_m = np.arange(len(mag_bins))
    gal_vis = [100.0 * c_vis["by_mag"][b].get("frac_total_nonstar", 0.0) for b in mag_bins]
    bin_vis = [100.0 * c_vis["by_mag"][b].get("frac_close_pair_or_binary", 0.0) for b in mag_bins]
    gal_184 = [100.0 * c_184["by_mag"][b].get("frac_total_nonstar", 0.0) for b in mag_bins]

    ax.bar(x_m - 0.18, gal_vis, width=0.32, color="#e53e3e", label="DR1 VIS<25 non-star (gal+amb)")
    ax.bar(x_m - 0.18, bin_vis, bottom=gal_vis, width=0.32, color="#ed8936", alpha=0.85, label="DR1 VIS<25 close pair/binary (<1.5\")")
    ax.plot(x_m + 0.18, gal_184, "ko--", ms=5, lw=1.5, label="DR1 184 deg² (H<22.5) non-star")
    ax.set_xticks(x_m)
    ax.set_xticklabels(mag_bins, fontsize=8.5)
    ax.set_xlabel("UNIONS r-band magnitude")
    ax.set_ylabel("PSF star sample contamination [%]")
    ax.set_title("A. Euclid DR1 Wide North PSF-Star Purity\n(46.1 deg² VIS<25 & 184 deg² H<22.5; NO Q1)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel B: Real-exposure DR1-purification ablation in DR1 Wide North
    ax = axes[1]
    ab = d["real_exposure_dr1_ablation"]["strata"]
    strata = ["all", "sparse_ntrain_lt20", "sharp_lt055"]
    slbls = ["All DR1\nCCDs", "Sparse\n(N_tr < 20)", "Sharp Seeing\n(<0.55\")"]
    xs = np.arange(len(strata))
    bw = 0.13
    plot_items = [
        ("psfex_deg3", "unpurified", "PSFEx deg-3 (unpurified)", "#e53e3e", 1.0),
        ("psfex_deg3", "dr1_clean_only", "PSFEx deg-3 (DR1-purified)", "#fc8181", 0.85),
        ("static_res_deg1", "unpurified", "Static+deg-1 (unpurified)", "#2b6cb0", 1.0),
        ("static_res_deg1", "dr1_clean_only", "Static+deg-1 (DR1-purified)", "#90cdf4", 0.85),
        ("static_res_rbf", "unpurified", "Static+RBF (unpurified)", "#319795", 1.0),
        ("static_res_rbf", "dr1_clean_only", "Static+RBF (DR1-purified)", "#81e6d9", 0.85),
    ]
    for k, (m, arm, lbl, col, alp) in enumerate(plot_items):
        vals = [ab[st][arm][m]["sigma_mad_de"] * 1e3 for st in strata]
        ax.bar(xs + (k - 2.5) * bw, vals, width=bw, color=col, alpha=alp, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=8.5)
    ax.set_ylabel(r"Held-out clean-star $\sigma_{\mathrm{MAD}}(\delta e)$ [$\times 10^{-3}$]")
    ax.set_ylim(0, 26.5)
    ax.set_title("B. Real-Exposure DR1-Purification Ablation\n(Evaluated on DR1-confirmed isolated stars)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, ncol=2)

    # Panel C: Controlled DR1 contaminant stress test on 5-exposure coadd <M_x^2(4')>
    ax = axes[2]
    st = d["controlled_contamination_stress"]
    flbls = ["0pct_clean", "dr1_nonstar", "dr1_gal_plus_bin", "2pct", "5pct", "10pct"]
    fvals = [100.0 * st["f_contam_grid"][k] for k in flbls]
    # Sort by f_contam for clean line plotting
    order = np.argsort(fvals)
    f_sorted = [fvals[i] for i in order]
    k_sorted = [flbls[i] for i in order]

    m_styles = [
        ("psfex_deg3", "PSFEx deg-3", "#e53e3e", "o"),
        ("static_res_deg1", "Global static + deg-1", "#2b6cb0", "^"),
        ("static_res_rbf", "Global static + RBF", "#319795", "v"),
    ]
    for regime, ls, tag in (("Q1_sparse_12", "-", "Q1 12/CCD"), ("sharp_sparse_lt055", "--", "Sharp <0.55\"")):
        for m, mlbl, col, mk in m_styles:
            y = [max(abs(st["regimes"][regime][k]["methods"][m]["mx2_4arcmin"]), 1e-10) for k in k_sorted]
            ye = [st["regimes"][regime][k]["methods"][m]["mx2_4arcmin_sem"] for k in k_sorted]
            ax.errorbar(f_sorted, y, yerr=ye, color=col, ls=ls, marker=mk, ms=4.5, lw=1.6,
                        label=f"{mlbl} ({tag})", capsize=2)
    f_real_ns = 100.0 * st["f_contam_grid"]["dr1_nonstar"]
    f_real_all = 100.0 * st["f_contam_grid"]["dr1_gal_plus_bin"]
    ax.axvline(f_real_ns, color="#718096", ls=":", lw=1.2)
    ax.axvline(f_real_all, color="#c05621", ls=":", lw=1.2)
    ax.text(f_real_ns + 0.15, 2e-4, f"DR1 gal\n({f_real_ns:.2f}%)", fontsize=7.2, color="#4a5568")
    ax.text(f_real_all + 0.15, 2e-5, f"DR1 gal+bin\n({f_real_all:.1f}%)", fontsize=7.2, color="#c05621")
    ax.set_yscale("log")
    ax.set_xlabel("Empirical DR1 contaminant fraction in PSF stars [%]")
    ax.set_ylabel(r"5-Exp Coadd $|\langle M_\times^2(4') \rangle|$")
    ax.set_title("C. Coadd <5' B-Mode vs DR1 Contaminant Fraction\n(Empirical DR1 gal+binary perturbations)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=6.9, frameon=True, ncol=1)

    fig.suptitle(
        "River 1 Wave 6: Euclid DR1 Wide North PSF-Star Purity Stress Test (Strictly Euclid DR1, Zero Q1)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "r1_w6_euclid_dr1_psf_star_purity_stress.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d_epoch = json.loads(EPOCH_JSON.read_text())
    d_coadd = json.loads(COADD_JSON.read_text())
    d_dr1 = json.loads(DR1_JSON.read_text())

    f1 = make_fig1_epoch_drift_and_cv(d_epoch)
    f2 = make_fig2_coadd_bmode_budget(d_epoch, d_coadd)
    f3 = make_fig3_dr1_purity_stress(d_dr1)
    print(f"Wrote figures:\n  {f1}\n  {f2}\n  {f3}")


if __name__ == "__main__":
    main()
