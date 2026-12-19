"""Generate publication figures for the 3x2pt closure-to-cosmology validation.

Reads compact JSON/NPZ outputs in `validation/results/closure/` and writes four figures
to `docs/figures/` using `docs/assets/narcissus.mplstyle`:

- `closure_recovery.png`: ensemble parameter recovery (NUTS vs Laplace) and
  the failing controls (no magnification; wrong mask).
- `closure_calibration.png`: Simulation-Based Calibration PIT rank histograms
  and 68% / 95% credible-interval coverage across all 64 mocks.
- `closure_scalecuts.png`: parameter bias and reduced chi^2 as a function of
  clustering/GGL and cosmic-shear maximum multipole ell_max.
- `closure_covariance.png`: ensemble spectra over theory (including per-shell
  clipping ablation and wrong-mask excess), analytic vs empirical covariance
  standard deviations, and correlation matrix comparison.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results" / "closure"
FIGURES = ROOT / "docs" / "figures"

plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

PARAM_ORDER = ["omega_m", "sigma_8", "S_8", "A_IA", "eta_IA", "b0", "b1", "b2"]
PARAM_LABELS = {
    "omega_m": r"$\Omega_m$",
    "sigma_8": r"$\sigma_8$",
    "S_8": r"$S_8$",
    "A_IA": r"$A_{\rm IA}$",
    "eta_IA": r"$\eta_{\rm IA}$",
    "b0": r"$b_1^{(1)}$",
    "b1": r"$b_1^{(2)}$",
    "b2": r"$b_1^{(3)}$",
}
# Index mapping into the 8-column arrays [omega_m, sigma_8, A_IA, eta_IA, b0, b1, b2, S_8]
COL_IDX = {
    "omega_m": 0,
    "sigma_8": 1,
    "A_IA": 2,
    "eta_IA": 3,
    "b0": 4,
    "b1": 5,
    "b2": 6,
    "S_8": 7,
}


def plot_recovery(summary: dict, ens: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1.0]))

    fid = summary["fits"]["fiducial"]
    nomag = summary["fits"]["nomag"]
    bad = summary["fits"].get("badmask")
    has_fid_nuts = "nuts" in fid
    has_nomag_nuts = "nuts" in nomag

    y = np.arange(len(PARAM_ORDER))
    ax1.axvspan(-0.25, 0.25, color="C0", alpha=0.08, label=r"$\pm 0.25\sigma$")
    ax1.axvline(0.0, color="#5b6470", lw=0.9, ls="--")

    fid_key = "nuts" if has_fid_nuts else "laplace"
    b_fid = np.array([fid[fid_key][p]["bias_sigma"] for p in PARAM_ORDER])
    e_fid = np.array([fid[fid_key][p]["err_sigma"] for p in PARAM_ORDER])
    ax1.errorbar(
        b_fid, y + 0.16, xerr=e_fid, fmt="o", color="C0",
        label=f"Fiducial ({'NUTS' if has_fid_nuts else 'Laplace'}, N={fid['n_mocks']})",
    )

    if has_fid_nuts:
        b_lap = np.array([fid["laplace"][p]["bias_sigma"] for p in PARAM_ORDER])
        e_lap = np.array([fid["laplace"][p]["err_sigma"] for p in PARAM_ORDER])
        ax1.errorbar(
            b_lap, y - 0.01, xerr=e_lap, fmt="s", mfc="white", color="C2",
            label="Fiducial (MAP + Laplace)",
        )

    nm_key = "nuts" if has_nomag_nuts else "laplace"
    b_nm = np.array([nomag[nm_key][p]["bias_sigma"] for p in PARAM_ORDER])
    e_nm = np.array([nomag[nm_key][p]["err_sigma"] for p in PARAM_ORDER])
    ax1.errorbar(
        b_nm, y - 0.18, xerr=e_nm, fmt="D", color="C1",
        label="Control 1: no magnification",
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels([PARAM_LABELS[p] for p in PARAM_ORDER])
    ax1.invert_yaxis()
    ax1.set_xlim(-1.68, 1.32)
    ax1.set_xlabel(r"Ensemble mean bias $(\bar{\hat{\theta}} - \theta_{\rm true}) / \bar{\sigma}_\theta$")
    ax1.set_title("Parameter recovery across 64 mocks")
    ax1.legend(loc="lower right", framealpha=0.92)

    # Right panel: (Omega_m, S_8) single-mock posterior means for fiducial vs no-magnification
    fid_arr = np.asarray(ens["fiducial"]["mean_nuts" if "mean_nuts" in ens["fiducial"] else "map_ext"])
    nm_arr = np.asarray(ens["nomag"]["mean_nuts" if "mean_nuts" in ens["nomag"] else "map_ext"])
    om_true = fid[fid_key]["omega_m"]["true"]
    s8_true = fid[fid_key]["S_8"]["true"]

    ax2.scatter(fid_arr[:, 0], fid_arr[:, 7], s=22, alpha=0.55, color="C0", label="Fiducial mocks")
    ax2.scatter(nm_arr[:, 0], nm_arr[:, 7], s=22, alpha=0.55, marker="D", color="C1", label="No-magnification control")
    ax2.errorbar(
        fid_arr[:, 0].mean(), fid_arr[:, 7].mean(),
        xerr=fid_arr[:, 0].std(ddof=1) / math.sqrt(len(fid_arr)),
        yerr=fid_arr[:, 7].std(ddof=1) / math.sqrt(len(fid_arr)),
        fmt="o", color="C0", mec="#0c121b", ms=7, lw=1.8, zorder=5, label="Fiducial mean",
    )
    ax2.errorbar(
        nm_arr[:, 0].mean(), nm_arr[:, 7].mean(),
        xerr=nm_arr[:, 0].std(ddof=1) / math.sqrt(len(nm_arr)),
        yerr=nm_arr[:, 7].std(ddof=1) / math.sqrt(len(nm_arr)),
        fmt="D", color="C1", mec="#0c121b", ms=7, lw=1.8, zorder=5, label="No-mag mean",
    )
    ax2.axvline(om_true, color="#5b6470", lw=0.9, ls="--")
    ax2.axhline(s8_true, color="#5b6470", lw=0.9, ls="--")
    ax2.scatter([om_true], [s8_true], marker="*", s=130, color="#0c121b", zorder=6, label="Input truth")

    if bad is not None:
        chi2_bad = bad["chi2_map_mean"]
        dof_bad = bad["dof"]
        ax2.text(
            0.03, 0.03,
            f"Control 2 (uniform mask, depth ignored):\n"
            f"$\\bar{{\\chi}}^2/\\mathrm{{dof}} = {chi2_bad:.0f}/{dof_bad}$ ($\\Omega_m \\to 0.15$ prior edge)",
            transform=ax2.transAxes, va="bottom", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f5ef", edgecolor="#d4cfc2"),
        )

    ax2.set_ylim(0.811, 0.854)
    ax2.set_xlabel(r"$\Omega_m$")
    ax2.set_ylabel(r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$")
    ax2.set_title(r"Single-mock $(\Omega_m, S_8)$ estimates")
    ax2.legend(loc="upper right", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIGURES / "closure_recovery.png")
    plt.close(fig)


def plot_calibration(summary: dict, ens: dict) -> None:
    fid = summary["fits"]["fiducial"]
    nomag = summary["fits"]["nomag"]
    n_mocks = fid["n_mocks"]

    fig = plt.figure(figsize=(10.8, 7.0))
    gs_top = fig.add_gridspec(2, 4, left=0.07, right=0.98, top=0.93, bottom=0.41, hspace=0.46, wspace=0.26)
    gs_bot = fig.add_gridspec(1, 1, left=0.07, right=0.98, top=0.26, bottom=0.09)

    pit = np.asarray(ens["fiducial"]["pit"])  # (N, 8)
    n_bins = 8
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    exp_cnt = n_mocks / n_bins
    sd_cnt = math.sqrt(n_mocks * (1.0 / n_bins) * (1.0 - 1.0 / n_bins))

    for idx, pname in enumerate(PARAM_ORDER):
        ax = fig.add_subplot(gs_top[idx // 4, idx % 4])
        cidx = COL_IDX[pname]
        vals = pit[:, cidx]
        ax.axhspan(max(0.0, exp_cnt - 1.96 * sd_cnt), exp_cnt + 1.96 * sd_cnt, color="C0", alpha=0.12)
        ax.axhline(exp_cnt, color="#5b6470", ls="--", lw=0.9)
        ax.hist(vals, bins=edges, color="C0", alpha=0.78, edgecolor="white", linewidth=0.8)
        ks_p = fid["nuts"][pname]["pit_ks_p"]
        ax.set_title(f"{PARAM_LABELS[pname]}  ($p_{{\\rm KS}}={ks_p:.2f}$)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, max(exp_cnt * 2.3, 18.0))
        if idx % 4 == 0:
            ax.set_ylabel("Mocks")
        if idx >= 4:
            ax.set_xlabel("PIT rank")

    ax_cov = fig.add_subplot(gs_bot[0, 0])
    x = np.arange(len(PARAM_ORDER))
    w = 0.26
    cov68_fid = np.array([fid["nuts"][p]["cov68"] for p in PARAM_ORDER])
    cov95_fid = np.array([fid["nuts"][p]["cov95"] for p in PARAM_ORDER])
    err68 = np.sqrt(0.6827 * (1.0 - 0.6827) / n_mocks)
    err95 = np.sqrt(0.9545 * (1.0 - 0.9545) / n_mocks)

    ax_cov.axhline(0.6827, color="C0", ls="--", lw=0.9)
    ax_cov.axhspan(0.6827 - err68, 0.6827 + err68, color="C0", alpha=0.09)
    ax_cov.axhline(0.9545, color="C2", ls="--", lw=0.9)
    ax_cov.axhspan(0.9545 - err95, 0.9545 + err95, color="C2", alpha=0.09)

    ax_cov.errorbar(
        x - w / 2, cov68_fid, yerr=np.sqrt(cov68_fid * (1 - cov68_fid) / n_mocks),
        fmt="o", color="C0", label="Fiducial NUTS: 68% CI",
    )
    ax_cov.errorbar(
        x + w / 2, cov95_fid, yerr=np.sqrt(cov95_fid * (1 - cov95_fid) / n_mocks),
        fmt="s", color="C2", label="Fiducial NUTS: 95% CI",
    )
    if "nuts" in nomag:
        cov68_nm = np.array([nomag["nuts"][p]["cov68"] for p in PARAM_ORDER])
        ax_cov.scatter(x - w / 2, cov68_nm, marker="D", s=34, color="C1", zorder=4, label="No-mag control: 68% CI")

    ax_cov.set_xticks(x)
    ax_cov.set_xticklabels([PARAM_LABELS[p] for p in PARAM_ORDER])
    ax_cov.set_ylim(0.15, 1.07)
    ax_cov.set_ylabel("Empirical coverage")
    ax_cov.set_title("Credible-interval coverage across 64 mocks (shaded: $1\\sigma$ binomial bands around 68.3% and 95.4%)")
    ax_cov.legend(loc="lower left", ncol=3, framealpha=0.92)

    fig.savefig(FIGURES / "closure_calibration.png")
    plt.close(fig)


def plot_scalecuts(sc: dict, diag: dict | None = None) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(10.6, 5.8), sharex="col",
        gridspec_kw=dict(height_ratios=[2.3, 1.0], hspace=0.12, wspace=0.18),
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.11)

    show_params = [("omega_m", "C0", "o"), ("S_8", "C1", "s"), ("A_IA", "C2", "^"), ("b1", "C3", "D")]

    handles_top, labels_top = [], []
    for col, (rows, key_x, fid_cut, xlabel, title) in enumerate([
        (sc["scan_g"], "lmax_g", 380, r"Clustering & GGL cut $\ell_{\max, g}$", r"Varying $\ell_{\max, g}$ ($\ell_{\max, E} = 1250$)"),
        (sc["scan_e"], "lmax_e", 1250, r"Cosmic-shear cut $\ell_{\max, E}$", r"Varying $\ell_{\max, E}$ ($\ell_{\max, g} = 380$)"),
    ]):
        ax_top, ax_bot = axes[0, col], axes[1, col]
        xs = np.array([r[key_x] for r in rows], dtype=float)
        xs = np.minimum(xs, 1536.0)
        ax_top.axhspan(-0.25, 0.25, color="C0", alpha=0.08)
        ax_top.axhline(0.0, color="#5b6470", lw=0.9, ls="--")
        ax_top.axvline(fid_cut, color="#5b6470", lw=1.0, ls=":")
        ax_bot.axvline(fid_cut, color="#5b6470", lw=1.0, ls=":")

        for k, (pname, color, marker) in enumerate(show_params):
            shift = (k - 1.5) * 0.015 * (xs.max() - xs.min())
            bs = np.array([r["params"][pname]["bias_sigma"] for r in rows])
            es = np.array([r["params"][pname]["err_sigma"] for r in rows])
            h = ax_top.errorbar(xs + shift, bs, yerr=es, fmt=f"-{marker}", color=color, ms=4.5, label=PARAM_LABELS[pname])
            if col == 0:
                handles_top.append(h)
                labels_top.append(PARAM_LABELS[pname])

        if col == 1 and diag is not None and "reduced_shear_paired_4mocks" in diag:
            fs = diag["reduced_shear_paired_4mocks"]["fisher_shifts"]
            rs_x = np.array([min(int(k), 1536) for k in fs.keys()], dtype=float)
            rs_y = np.array([v["delta_S8_sigma"] for v in fs.values()], dtype=float)
            order = np.argsort(rs_x)
            (h_rs,) = ax_top.plot(
                rs_x[order], rs_y[order], "--", color="#5b6470", lw=1.4,
                label=r"Reduced shear alone (Fisher $\Delta S_8$)",
            )
            ax_top.legend([h_rs], [r"Reduced shear alone (Fisher $\Delta S_8$)"], loc="upper left", framealpha=0.92)

        chi2_red = np.array([r["mean_chi2"] / r["dof"] for r in rows])
        ax_bot.axhline(1.0, color="#5b6470", lw=0.9, ls="--")
        ax_bot.plot(xs, chi2_red, "-o", color="C0", ms=4.5)
        ax_bot.set_xlabel(xlabel)
        ax_top.set_title(title)
        if col == 0:
            ax_top.set_ylabel(r"MAP mean bias $(\bar{\hat{\theta}} - \theta_{\rm true}) / \bar{\sigma}_\theta$")
            ax_bot.set_ylabel(r"$\bar{\chi}^2 / \mathrm{dof}$")
        ax_bot.set_ylim(0.85, 1.15)

    fig.legend(
        handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.53, 0.97),
        ncol=4, frameon=False,
    )
    fig.savefig(FIGURES / "closure_scalecuts.png")
    plt.close(fig)


def plot_covariance(cov: dict) -> None:
    mats = np.load(RESULTS / "cov_matrices.npz")
    corr_ana = mats["corr_ana"]
    corr_emp = mats["corr_emp"]

    fig = plt.figure(figsize=(11.6, 8.2))
    gs = fig.add_gridspec(
        2, 2, left=0.08, right=0.97, top=0.94, bottom=0.08,
        height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.38,
    )

    ell_eff = np.asarray(cov["ell_eff"])
    mct = cov["mean_cl_over_th"]

    # Panel A: Ensemble mean C_b / theory across probes + per-shell clipping ablation
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(1.0, color="#5b6470", lw=0.9, ls="--")
    ax1.axhspan(0.99, 1.01, color="C0", alpha=0.08)

    ax1.errorbar(ell_eff[:6] * 0.97, mct["gg_auto"][1], yerr=mct["gg_auto_err"][1], fmt="o-", color="C0", label=r"$C_\ell^{gg}$ (lens 2, projected)")
    ax1.errorbar(ell_eff[:6] * 1.03, mct["gE_b1"][2], yerr=mct["gE_b1_err"][2], fmt="s-", color="C2", label=r"$C_\ell^{gE}$ (lens 2 $\times$ src 3)")
    ax1.errorbar(ell_eff[:10], mct["EE_auto"][2], yerr=mct["EE_auto_err"][2], fmt="^-", color="C5", label=r"$C_\ell^{EE}$ (src 3)")

    abl = cov.get("ablation_pershell", {})
    if abl:
        ax1.plot(ell_eff[:6], abl["gg_b1_pershell_over_th"], "D--", color="C1", label=r"$C_\ell^{gg}$ (unprojected per-shell)")
    ax1.set_xscale("log")
    ax1.set_ylim(0.70, 1.08)
    ax1.set_xlabel(r"Effective multipole $\ell_{\rm eff}$")
    ax1.set_ylabel(r"$\bar{C}_b^{\rm mock} / C_b^{\rm spectra}$")
    ax1.set_title("Ensemble bandpowers over theory & clipping fix")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), framealpha=0.92)

    # Panel B: Empirical / analytic covariance diagonal ratio vs ell
    ax2 = fig.add_subplot(gs[0, 1])
    sig_r = np.asarray(cov["sigma_ratio_all"])
    sel_pair = np.asarray(cov["sel_pair"])
    sel_bp = np.asarray(cov["sel_bp"])
    n_mocks = cov["n_mocks"]
    sd_expected = 1.0 / math.sqrt(2.0 * (n_mocks - 1))

    ax2.axhline(1.0, color="#5b6470", lw=0.9, ls="--")
    ax2.axhspan(1.0 - sd_expected, 1.0 + sd_expected, color="C0", alpha=0.10, label=r"$\pm 1/\sqrt{2(N-1)}$")

    is_gg = sel_pair < 6
    is_ge = (sel_pair >= 6) & (sel_pair < 18)
    is_ee = sel_pair >= 18
    for mask_p, color, marker, lbl in [
        (is_gg, "C0", "o", f"$gg$ (med {cov['sigma_ratio_gg']:.2f})"),
        (is_ge, "C2", "s", f"$gE$ (med {cov['sigma_ratio_gE']:.2f})"),
        (is_ee, "C5", "^", f"$EE$ (med {cov['sigma_ratio_EE']:.2f})"),
    ]:
        ells_p = ell_eff[sel_bp[mask_p]]
        vals_p = sig_r[mask_p]
        ax2.scatter(ells_p, vals_p, s=16, alpha=0.55, color=color, marker=marker, label=lbl)

    ax2.set_xscale("log")
    ax2.set_ylim(0.70, 1.56)
    ax2.set_xlabel(r"Effective multipole $\ell_{\rm eff}$")
    ax2.set_ylabel(r"$\sigma_{\rm emp} / \sigma_{\rm NaMaster}$")
    ax2.set_title("Empirical 64-mock vs analytic Gaussian error bars")
    ax2.legend(loc="upper right", ncol=2, framealpha=0.92)

    # Panel C (bottom-left): Combined correlation matrix (upper = analytic, lower = 64-mock empirical)
    ax3 = fig.add_subplot(gs[1, 0])
    comb = np.triu(corr_ana) + np.tril(corr_emp, -1)
    im = ax3.imshow(comb, cmap="RdBu_r", vmin=-0.6, vmax=0.6, origin="upper", aspect="equal")
    for b in (18, 90):
        ax3.axhline(b - 0.5, color="#0c121b", lw=0.7)
        ax3.axvline(b - 0.5, color="#0c121b", lw=0.7)
    ax3.set_xticks([9, 54, 140])
    ax3.set_xticklabels(["$gg$", "$gE$", "$EE$"])
    ax3.set_yticks([9, 54, 140])
    ax3.set_yticklabels(["$gg$", "$gE$", "$EE$"])
    ax3.set_title("Correlation matrix (upper: analytic, lower: mock)")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03, label="Correlation")

    # Panel D (bottom-right): Wrong-mask control vs fiducial on clustering gg
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axhline(1.0, color="#5b6470", lw=0.9, ls="--")
    for i, color in enumerate(["C0", "C2", "C5"]):
        ax4.plot(ell_eff[:6], mct["gg_badmask_auto"][i], "D--", color=color, label=f"Uniform mask: lens {i+1}")
        ax4.errorbar(ell_eff[:6], mct["gg_auto"][i], yerr=mct["gg_auto_err"][i], fmt="o-", color=color, alpha=0.85)
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_ylim(0.85, 19.0)
    ax4.set_xlabel(r"Effective multipole $\ell_{\rm eff}$")
    ax4.set_ylabel(r"$\bar{C}_b^{gg} / C_b^{\rm spectra}$")
    ax4.set_title("Depth-weighted (solid) vs uniform mask (dashed)")
    ax4.legend(loc="upper right", framealpha=0.92)

    fig.savefig(FIGURES / "closure_covariance.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS / "summary.json").read_text())
    ens = json.loads((RESULTS / "ensemble_fits.json").read_text())
    cov = json.loads((RESULTS / "covariance.json").read_text())
    sc_path = RESULTS / "scalecuts.json"
    diag_path = RESULTS / "diagnostics.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else None

    plot_recovery(summary, ens)
    if "pit" in ens.get("fiducial", {}):
        plot_calibration(summary, ens)
    if sc_path.exists():
        plot_scalecuts(json.loads(sc_path.read_text()), diag=diag)
    plot_covariance(cov)
    print(f"Wrote closure figures to {FIGURES}", flush=True)


if __name__ == "__main__":
    main()
