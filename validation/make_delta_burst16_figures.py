#!/usr/bin/env python3
"""Generate publication-grade figures for Curiosity Delta Burst 16:
1. `delta_burst16_sky_pnoise_and_acf.png`:
   - Panel A: Measured 24-tile mean real UNIONS MegaCam 2D `P_noise(k_x, k_y) / sigma_pix^2`
   - Panel B: Radial `P_noise(k) / sigma_pix^2` vs white noise, overlaid with `gs_0.4_smooth`
     and `mcal_0.707` Fourier weight kernels & effective variance ratios
   - Panel C: Pixel-pixel spatial autocorrelation `xi_noise(dx, dy)` (`dx, dy in [-4, +4]` px)
   - Panel D: Per-tile directional noise anisotropy `e_noise_1` (mid-k) vs declination `CRVAL2`
     (colored by `IQFINAL` seeing), plus `P_lowk` vs `N_exp` annotation
2. `delta_burst16_shear_bias_and_fom.png`:
   - Panel A: Multiplicative shear bias shift `dm_1` & `dm_2` (%) relative to pure white noise
     across all Lanczos-3 correlated noise, WCS-distorted, correlated-fixnoise, and real empty
     UNIONS sky regimes for `gs_0.4_smooth` vs `mcal_0.707`
   - Panel B: Anisotropic multiplicative bias `dm_1 - dm_2` (%) and additive bias `de_1` (1e-4)
   - Panel C: Relative shape-noise `d(sigma_e)/sigma_e` (%) and effective `d(FoM)/FoM` (%) shift

HARD BLINDING WALL: Strictly empty sky patches, coadd WCS headers, and injected Euclid-DR1
mocks ONLY. ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded or plotted.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.images.psf.coadd_boundary_forensics import MEGAMCAM_PIXEL_SCALE_ARCSEC

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
STAGE1_JSON = DELTA_DIR / "burst16_sky_noise_census.json"
STAGE1_NPZ = DELTA_DIR / "burst16_real_empty_sky_stamps.npz"
STAGE2_JSON = DELTA_DIR / "burst16_correlated_noise_shear_sims.json"


def _set_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def make_figure1_sky_pnoise_and_acf() -> Path:
    with open(STAGE1_JSON, "r") as f:
        s1 = json.load(f)
    d = np.load(STAGE1_NPZ)

    p2d = d["p2d_mean"].astype(np.float64)
    acf = d["acf_mean"].astype(np.float64)
    lags = d["acf_lags"].astype(int)
    k_bins = d["k_radial_bins"].astype(np.float64)
    p_rad = d["p_radial_mean"].astype(np.float64)
    p_std = d["p_radial_std"].astype(np.float64)
    agg = s1["aggregate"]
    eff = agg["eff_var_ratio_mean_p2d"]

    n_patches_tot = s1.get("total_patches", s1.get("total_patches_128", 0))
    ps = s1.get("patch_size", 64)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.6))
    fig.suptitle(
        f"Real UNIONS CFIS Coadd Sky Noise ({s1['n_tiles']} Tiles, {n_patches_tot} {ps}×{ps} Patches): "
        r"SWarp Lanczos-3 $P_{\rm noise}(k_x, k_y)$ & $\xi_{\rm noise}(\Delta x, \Delta y)$",
        fontsize=11.5, fontweight="bold", y=0.985,
    )

    # Panel A: 2D P_noise(kx, ky) / sigma_pix^2
    ax = axes[0, 0]
    im = ax.imshow(
        p2d,
        origin="lower",
        extent=[-1.0, 1.0, -1.0, 1.0],
        cmap="viridis",
        vmin=0.0,
        vmax=max(1.5, float(np.percentile(p2d, 99.5))),
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$P_{\rm noise}(k_x, k_y) / \sigma_{\rm pix}^2$")
    # Overlay circle at |k| = 0.5 pi (approximate galaxy/PSF support edge)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0.45 * np.cos(th), 0.45 * np.sin(th), "--", color="white", lw=1.2, alpha=0.85, label=r"$|k| = 0.45\pi$ (galaxy support)")
    ax.set_xlabel(r"$k_x / \pi$ [Nyquist units]")
    ax.set_ylabel(r"$k_y / \pi$ [Nyquist units]")
    ax.set_title(
        f"A. 2D Sky-Noise Power Spectrum\n"
        f"$P_{{\\rm low\\text{{-}}k}}/\\sigma_{{\\rm pix}}^2 = {agg['p_lowk_ratio_mean']:.3f} \\pm {agg['p_lowk_ratio_std']:.3f}$, "
        f"$P_{{\\rm high\\text{{-}}k}}/\\sigma_{{\\rm pix}}^2 = {agg['p_highk_ratio_mean']:.3f}$"
    )
    ax.legend(loc="upper right", frameon=True, facecolor="black", labelcolor="white", framealpha=0.55)

    # Panel B: Radial P(k) vs estimator Fourier weight kernels
    ax = axes[0, 1]
    ok = np.isfinite(p_rad) & (k_bins <= np.pi * 1.15)
    kn = k_bins[ok] / np.pi
    ax.axhline(1.0, color="#666666", ls="--", lw=1.2, label=r"White noise ($P(k)/\sigma_{\rm pix}^2 = 1$)")
    ax.fill_between(kn, p_rad[ok] - p_std[ok], p_rad[ok] + p_std[ok], color="#1f77b4", alpha=0.22)
    ax.plot(kn, p_rad[ok], "-o", color="#1f77b4", lw=2.0, ms=4.2, label="UNIONS 24-tile mean ± tile SD")

    # Overlay normalized Fourier weight envelopes W_eff(k) for gs_0.4_smooth & mcal_0.707
    k_grid = np.linspace(0.0, 1.15, 250)
    k_arc = (k_grid * np.pi) / MEGAMCAM_PIXEL_SCALE_ARCSEC
    sig_psf = 0.70 / 2.354820045
    sig_gam_gs = sig_psf * 1.15
    sig2_w_gs = sig_gam_gs ** 2 + 0.40 ** 2
    w_gs_b = np.exp(-(max(sig_gam_gs ** 2 - sig_psf ** 2, 0.0) + sig2_w_gs) * (k_arc ** 2)) * ((2.0 - sig2_w_gs * k_arc ** 2) ** 2)
    w_gs_b /= np.max(w_gs_b)
    w_gs_a = np.exp(-(max(sig_gam_gs ** 2 - sig_psf ** 2, 0.0) + sig2_w_gs) * (k_arc ** 2)) * ((k_arc ** 2) ** 2)
    w_gs_a /= np.max(w_gs_a)
    w_mc = np.exp(-(max((sig_psf * 1.05) ** 2 - sig_psf ** 2, 0.0) + 0.50 ** 2) * (k_arc ** 2))
    w_mc /= np.max(w_mc)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.fill_between(k_grid, 0, w_gs_a, color="#d62728", alpha=0.14, label=r"`gs_0.4_smooth` $|K\,\tilde{k}_A|^2$")
    ax2.plot(k_grid, w_gs_a, color="#d62728", lw=1.4, ls="-.")
    ax2.plot(k_grid, w_mc, color="#2ca02c", lw=1.6, ls=":", label=r"`mcal_0.707` $|K\,\tilde{W}|^2$")
    ax2.set_ylabel("Normalized Fourier weight support", color="#444444")
    ax2.set_ylim(0.0, 1.25)

    ax.set_xlabel(r"$|k| / \pi$ [Nyquist units]")
    ax.set_ylabel(r"$P_{\rm noise}(|k|) / \sigma_{\rm pix}^2$")
    ax.set_xlim(0.0, 1.15)
    ax.set_ylim(0.0, max(1.65, float(np.nanmax(p_rad[ok] + p_std[ok])) * 1.12))
    ax.set_title(
        f"B. Radial $P(k)$ vs Estimator Support\n"
        f"$\\sigma^2_{{\\rm eff}}/\\sigma^2_{{\\rm white}}$: `gs_B`={eff['gs_moment_b_ratio']:.3f}, "
        f"`gs_A1`={eff['gs_moment_a1_ratio']:.3f}, `mcal`={eff['mcal_reconv_ratio']:.3f}"
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3, framealpha=0.88)

    # Panel C: 2D Spatial Autocorrelation xi_noise(dx, dy)
    ax = axes[1, 0]
    # Mask zero-lag = 1.0 in colormap scaling so off-zero lags are crisp, and annotate all cells
    acf_disp = acf.copy()
    c_idx = len(lags) // 2
    vmax_off = max(0.15, float(np.max(np.abs(np.where(np.eye(len(lags)) == 0, acf_disp, 0.0)))) * 1.15)
    acf_disp[c_idx, c_idx] = np.nan
    cmap_div = plt.cm.RdBu_r.copy()
    cmap_div.set_bad("#222222")
    im_c = ax.imshow(
        acf_disp,
        origin="lower",
        extent=[lags[0] - 0.5, lags[-1] + 0.5, lags[0] - 0.5, lags[-1] + 0.5],
        cmap=cmap_div,
        vmin=-vmax_off,
        vmax=vmax_off,
    )
    cbar_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.04)
    cbar_c.set_label(r"$\xi_{\rm noise}(\Delta x, \Delta y) / \xi(0, 0)$")
    for iy, dy in enumerate(lags):
        for ix, dx in enumerate(lags):
            val = acf[iy, ix]
            if dx == 0 and dy == 0:
                ax.text(dx, dy, "1.00", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
            elif abs(dx) <= 2 and abs(dy) <= 2:
                col = "white" if abs(val) > 0.55 * vmax_off else "black"
                ax.text(dx, dy, f"{val:+.2f}" if max(abs(dx), abs(dy)) == 2 else f"{val:+.3f}", ha="center", va="center", color=col, fontsize=6.8)
    ax.set_xticks(lags)
    ax.set_yticks(lags)
    ax.set_xlabel(r"$\Delta x$ [pixels]")
    ax.set_ylabel(r"$\Delta y$ [pixels]")
    ax.set_title(
        f"C. Pixel-Pixel Autocorrelation $\\xi_{{\\rm noise}}(\\Delta x, \\Delta y)$\n"
        f"$\\rho(1,0)={agg['rho_10_mean']:+.4f}$, $\\rho(0,1)={agg['rho_01_mean']:+.4f}$, "
        f"$\\rho(1,1)={agg['rho_11_mean']:+.4f}$, $\\rho(2,0)={agg['rho_20_mean']:+.4f}$"
    )

    # Panel D: Per-tile anisotropy e_noise_1 (mid-k) vs Dec (CRVAL2)
    ax = axes[1, 1]
    tiles = s1["tiles"]
    decs = np.array([t["dec"] for t in tiles])
    e1s = np.array([t["e_noise_1_midk"] for t in tiles])
    iqs = np.array([t["iqfinal"] for t in tiles])
    sc = ax.scatter(decs, e1s * 100.0, c=iqs, cmap="plasma", s=58, edgecolors="k", linewidths=0.5, zorder=3)
    cb_d = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb_d.set_label("Tile seeing `IQFINAL` [arcsec]")
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    ax.axhline(agg["e_noise_1_midk_mean"] * 100.0, color="#1f77b4", ls="-", lw=1.4,
               label=f"Mean $e_{{\\rm noise,1}} = {agg['e_noise_1_midk_mean']*100:+.2f} \\pm {agg['e_noise_1_midk_se']*100:.2f}\\%$")
    c_dec = s1["correlations"]["e_noise_1_midk_vs_dec"]
    ax.set_xlabel("Tile Declination `CRVAL2` [deg]")
    ax.set_ylabel(r"Directional noise anisotropy $e_{\rm noise,1}$ [%]")
    ax.set_title(
        f"D. Directional Anisotropy vs Declination\n"
        f"Pearson $r = {c_dec['pearson_r']:+.2f}$ ($p = {c_dec['pearson_p']:.2f}$), "
        f"worst $|e_{{\\rm noise,1}}| = {agg['e_noise_1_midk_max_abs']*100:.2f}\\%$"
    )
    ax.legend(loc="best", frameon=True, framealpha=0.88)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "delta_burst16_sky_pnoise_and_acf.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def make_figure2_shear_bias_and_fom() -> Path:
    with open(STAGE2_JSON, "r") as f:
        s2 = json.load(f)

    diffs = s2["diffs_vs_white"]
    spec = s2["special_diffs"]

    arm_order = [
        ("lanczos_iso_pixvar", "Lanczos-3 iso\n(pix var)"),
        ("lanczos_emp_pixvar", "Lanczos-3 emp\n(pix var)"),
        ("lanczos_emp_apervar_scaled", "Lanczos-3 emp\n(aper var)"),
        ("lanczos_emp_sigma_eff", "Lanczos-3 emp\n(pass σ_eff)"),
        ("lanczos_aniso_worst", "Worst-tile\naniso"),
        ("lanczos_aniso_stress", "Stress aniso\n(e_noise=+10%)"),
        ("lanczos_wcs_distorted", "Lanczos-3 +\n1.5% WCS"),
        ("real_empty_sky_pixvar", "Real UNIONS sky\n(pix var)"),
        ("real_empty_sky_wgtvar", "Real UNIONS sky\n(wgt var)"),
    ]
    arm_order = [(k, lbl) for k, lbl in arm_order if k in diffs]
    n_arms = len(arm_order)
    y = np.arange(n_arms)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.8), sharey=True)
    fig.suptitle(
        f"Controlled 90°-CRN Euclid-DR1 Mock Forensics ({s2['n_pairs']} Pairs = {s2['n_objects_per_arm']} Galaxies/Arm): "
        "Correlated Coadd Noise & WCS Shear Impact (`gs_0.4_smooth` vs `mcal_0.707`)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )

    c_gs = "#1f77b4"
    c_mc = "#d62728"

    # Panel A: Isotropic multiplicative bias shift dm_iso = 0.5*(dm1 + dm2) (%)
    ax = axes[0]
    ax.axvspan(-0.1, 0.1, color="#2ca02c", alpha=0.12, label="±0.1% threshold")
    ax.axvspan(-0.05, 0.05, color="#2ca02c", alpha=0.18, label="±0.05% clean null")
    ax.axvline(0.0, color="#444444", lw=1.0, ls="--")

    for i, (k, _) in enumerate(arm_order):
        if "gs_0.4_smooth" in diffs[k]:
            d = diffs[k]["gs_0.4_smooth"]
            ax.errorbar(
                d["dm_iso"] * 100.0, i - 0.15, xerr=d["dm_iso_err"] * 100.0,
                fmt="o", color=c_gs, ms=6.0, capsize=3, lw=1.6,
                label="`gs_0.4_smooth`" if i == 0 else None,
            )
        if "mcal_0.707" in diffs[k]:
            d = diffs[k]["mcal_0.707"]
            ax.errorbar(
                d["dm_iso"] * 100.0, i + 0.15, xerr=d["dm_iso_err"] * 100.0,
                fmt="s", color=c_mc, ms=5.8, capsize=3, lw=1.6,
                label="`mcal_0.707`" if i == 0 else None,
            )
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in arm_order])
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta m_{\rm iso} = \frac{1}{2}(\Delta m_1 + \Delta m_2)$ vs white [%]")
    ax.set_title("A. Multiplicative Bias Shift")
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.9)

    # Panel B: Anisotropic multiplicative bias (dm1 - dm2) (%)
    ax = axes[1]
    ax.axvspan(-0.1, 0.1, color="#2ca02c", alpha=0.12)
    ax.axvline(0.0, color="#444444", lw=1.0, ls="--")
    for i, (k, _) in enumerate(arm_order):
        if "gs_0.4_smooth" in diffs[k]:
            d = diffs[k]["gs_0.4_smooth"]
            ax.errorbar(
                d["dm_aniso"] * 100.0, i - 0.15, xerr=d["dm_aniso_err"] * 100.0,
                fmt="o", color=c_gs, ms=6.0, capsize=3, lw=1.6,
            )
        if "mcal_0.707" in diffs[k]:
            d = diffs[k]["mcal_0.707"]
            ax.errorbar(
                d["dm_aniso"] * 100.0, i + 0.15, xerr=d["dm_aniso_err"] * 100.0,
                fmt="s", color=c_mc, ms=5.8, capsize=3, lw=1.6,
            )
    ax.set_xlabel(r"Anisotropic $\Delta m_1 - \Delta m_2$ vs white [%]")
    ax.set_title("B. Anisotropic Shear Bias ($\\Delta m_1 - \\Delta m_2$)")

    # Panel C: Relative FoM shift (%) and sigma_e shift (%)
    ax = axes[2]
    ax.axvline(0.0, color="#444444", lw=1.0, ls="--")
    for i, (k, _) in enumerate(arm_order):
        if "gs_0.4_smooth" in diffs[k]:
            d = diffs[k]["gs_0.4_smooth"]
            ax.barh(i - 0.17, d["fom_rel_diff"] * 100.0, height=0.30, color=c_gs, alpha=0.82,
                    label="`gs_0.4_smooth` ΔFoM" if i == 0 else None)
        if "mcal_0.707" in diffs[k]:
            d = diffs[k]["mcal_0.707"]
            ax.barh(i + 0.17, d["fom_rel_diff"] * 100.0, height=0.30, color=c_mc, alpha=0.82,
                    label="`mcal_0.707` ΔFoM" if i == 0 else None)
    ax.set_xlabel(r"Relative $\Delta\mathrm{FoM} / \mathrm{FoM}_{\rm white}$ [%]")
    ax.set_title("C. Effective Shear FoM Shift")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # Footnote summarizing Metacal correlated vs white fixnoise differential
    mc_fix = spec["mcal_corr_fixnoise_vs_white_fixnoise"]
    fig.text(
        0.5, 0.01,
        f"Metacal correlated vs white fix-noise (`use_noise_image=True` vs `False` on Lanczos-3 stamps): "
        f"Δm_iso = {mc_fix['dm_iso']*100:+.3f} ± {mc_fix['dm_iso_err']*100:.3f}%, "
        f"Δ(m1-m2) = {mc_fix['dm_aniso']*100:+.3f} ± {mc_fix['dm_aniso_err']*100:.3f}%, "
        f"Δσ_e = {mc_fix['sigma_e_rel_diff']*100:+.2f}%, ΔFoM = {mc_fix['fom_rel_diff']*100:+.2f}%",
        ha="center", fontsize=9.2, style="italic", color="#333333",
    )

    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.945])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "delta_burst16_shear_bias_and_fom.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    _set_style()
    p1 = make_figure1_sky_pnoise_and_acf()
    p2 = make_figure2_shear_bias_and_fom()
    print(f"Generated:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
