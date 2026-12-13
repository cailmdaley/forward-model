"""Figures for the ray-tracing validation and landscape pages, from the JSON in results/.

Reads results/raytrace_takahashi.json, results/raytrace_tomography.json, results/raytrace_cmb.json
and results/landscape/raytrace.json; writes docs/figures/raytrace_*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
FIG = ROOT / "docs" / "figures"


def _centres(edges):
    e = np.asarray(edges, dtype=float)
    return np.sqrt(e[:-1] * e[1:])


def _stage4_sigma(cl, ell_edges, fsky, n_eff, sigma_e):
    """Fractional Gaussian error of a band power for one tomographic bin."""
    e = np.asarray(ell_edges, dtype=float)
    n_modes = fsky * (e[1:] ** 2 - e[:-1] ** 2)
    noise = sigma_e**2 / (n_eff * (180.0 * 60.0 / np.pi) ** 2)
    return np.sqrt(2.0 / n_modes) * (np.asarray(cl) + noise) / np.asarray(cl)


def _theory():
    path = ROOT / "results" / "raytrace_theory.json"
    return json.loads(path.read_text()) if path.exists() else None


COLOURS = {"born_point": "C0", "born_quad": "C1", "takahashi": "C2", "narcissus_lenslens": "C2",
           "narcissus_rt": "C3", "theory": "0.4"}
LABELS = {"born_point": "Born, plane centres", "born_quad": "Born, 16-node cells (default)",
          "takahashi": "published (lens-lens only)", "narcissus_lenslens": "narcissus lens-lens only",
          "narcissus_rt": "narcissus ray traced"}


def plot_takahashi() -> None:
    rep = json.loads((ROOT / "results" / "raytrace_takahashi.json").read_text())
    theory = _theory()
    edges = np.asarray(rep["ell_edges"], dtype=float)
    ell = _centres(edges)
    show = [s for s in rep["sources"] if s["zs_file"] in (4, 9, 16, 25)]
    fig, axes = plt.subplots(3, len(show), figsize=(3.3 * len(show), 8.6), sharex=True, sharey="row")
    for j, src in enumerate(show):
        ref = np.asarray(src["cl"]["narcissus_rt"])
        sigma = _stage4_sigma(src["cl"]["takahashi"], edges, rep["fsky"], rep["n_eff"], rep["sigma_e"]) * np.asarray(src["cl"]["takahashi"])
        ax = axes[0, j]
        ax.axhspan(-1, 1, color="0.9", lw=0)
        for k in ("born_point", "born_quad", "takahashi"):
            ax.plot(ell, (np.asarray(src["cl"][k]) - ref) / sigma, color=COLOURS[k], label=LABELS[k])
        ax.set_title(f"$z_s = {src['z_source']:.2f}$")
        ax = axes[1, j]
        tak = np.asarray(src["cl"]["takahashi"])
        for k in ("born_point", "narcissus_lenslens", "narcissus_rt"):
            ax.loglog(ell, np.asarray(src["diff_cl"][k]) / tak, color=COLOURS[k], label=LABELS[k])
        ax = axes[2, j]
        ax.loglog(ell, np.asarray(src["takahashi_omega"]), color=COLOURS["takahashi"], lw=3, alpha=0.5, label="published")
        ax.loglog(ell, np.asarray(src["narcissus_rt_omega"]), color=COLOURS["narcissus_rt"], label="narcissus ray traced")
        if theory is not None:
            th = theory["sources"][f"zs{src['zs_file']}"]
            ax.loglog(theory["ell"], th["cl_omega"], color=COLOURS["theory"], ls=":", label="Pratten & Lewis (2016)")
        ax.set_xlabel(r"multipole $\ell$")
    axes[0, 0].set_ylabel("$\\Delta C_\\ell$ vs ray traced\n[Stage-IV $\\sigma$, one bin]")
    axes[1, 0].set_ylabel("$C_\\ell^{\\Delta\\kappa} / C_\\ell^{\\kappa}$\nagainst published map")
    axes[2, 0].set_ylabel(r"rotation $C_\ell^{\omega\omega}$")
    for i in range(3):
        axes[i, -1].legend(fontsize="x-small")
    fig.savefig(FIG / "raytrace_takahashi.png", dpi=150)
    plt.close(fig)


def plot_one_point() -> None:
    rep = json.loads((ROOT / "results" / "raytrace_takahashi.json").read_text())
    src = next(s for s in rep["sources"] if s["zs_file"] == 25)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for col, key in enumerate(("noiseless_2arcmin", "noisy_2arcmin")):
        one = src["one_point"][key]
        nu = 0.5 * (np.asarray(one["nu_edges"][:-1]) + np.asarray(one["nu_edges"][1:]))
        for k in ("born_point", "takahashi"):
            st = one["stats"][k]
            d = np.asarray(st["delta_over_sigma_vs_narcissus_rt"])
            chi2 = st["chi2_vs_narcissus_rt"]
            axes[0, col].plot(nu, d[4:24], marker="o", ms=3, color=COLOURS[k],
                              label=f"{LABELS[k]}: $\\Delta\\chi^2 = {chi2['pdf']:.1f}$")
            axes[1, col].plot(nu, d[24:44], marker="o", ms=3, color=COLOURS[k],
                              label=f"{LABELS[k]}: $\\Delta\\chi^2 = {chi2['peaks']:.1f}$")
        for ax in axes[:, col]:
            ax.axhspan(-1, 1, color="0.9", lw=0)
            ax.axhline(0, color="0.5", lw=0.5)
            ax.legend(fontsize="x-small")
        axes[0, col].set_title(("noiseless" if col == 0 else "Stage-IV shape noise") + ", 2 arcmin Gaussian smoothing",
                               fontsize="medium")
        axes[1, col].set_xlabel(r"$\nu = \kappa / \sigma_\kappa$")
    axes[0, 0].set_ylabel("PDF difference\n[Stage-IV $\\sigma$ per bin]")
    axes[1, 0].set_ylabel("peak-count difference\n[Stage-IV $\\sigma$ per bin]")
    fig.savefig(FIG / "raytrace_one_point.png", dpi=150)
    plt.close(fig)


def plot_positions() -> None:
    rep = json.loads((ROOT / "results" / "raytrace_takahashi.json").read_text())
    ell = _centres(rep["ell_edges"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for src in rep["sources"]:
        pc = src.get("position_choice")
        if pc is None or src["zs_file"] not in (9, 16, 25):
            continue
        line, = ax.plot(ell, np.asarray(pc["shearE_remapped_over_raytraced"]) - 1.0,
                        label=f"unlensed shear moved to observed positions, $z_s = {src['z_source']:.2f}$")
        ax.plot(ell, np.asarray(pc["shearE_born_over_raytraced"]) - 1.0, ls="--", color=line.get_color(),
                label=f"Born shear at observed positions, $z_s = {src['z_source']:.2f}$")
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_xlim(20, 3000)  # above, the remapped fields lose power to the l = 6000 band limit of the evaluation
    ax.set_xlabel(r"multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{EE} / C_\ell^{EE,\rm ray\ traced} - 1$")
    ax.legend(fontsize="x-small")
    fig.savefig(FIG / "raytrace_positions.png", dpi=150)
    plt.close(fig)


def plot_cmb() -> None:
    rep = json.loads((ROOT / "results" / "raytrace_cmb.json").read_text())
    ell = _centres(rep["ell_edges"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for k, lab in (("full", "ray traced"), ("lenslens", "lens-lens only")):
        axes[0].plot(ell, np.asarray(rep[k]["kappa_over_born"]) - 1.0, label=lab)
        axes[1].loglog(ell, np.asarray(rep[k]["omega_cl"]), label=f"rotation, {lab}")
    axes[1].loglog(ell, np.asarray(rep["takahashi_omega_cl"]), ls=":", label="rotation, published (planes to $z = 1100$)")
    axes[1].loglog(ell, np.asarray(rep["kappa_born_cl"]), color="0.5", label=r"Born $\kappa$")
    axes[0].axhline(0, color="0.5", lw=0.5)
    axes[0].set_xscale("log")
    for ax in axes:
        ax.set_xlim(10, 3000)  # the ray-traced planes are band-limited at l = 4096
    axes[0].set_xlabel(r"multipole $\ell$")
    axes[1].set_xlabel(r"multipole $\ell$")
    axes[0].set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{\kappa\kappa,\rm Born} - 1$")
    axes[1].set_ylabel(r"$C_\ell$")
    axes[0].legend(fontsize="small")
    axes[1].legend(fontsize="x-small")
    fig.savefig(FIG / "raytrace_cmb.png", dpi=150)
    plt.close(fig)


def plot_landscape() -> None:
    rows = json.loads((ROOT / "results" / "landscape" / "raytrace.json").read_text())
    rows = [r for r in rows if r["problem"].endswith("nside 2048")]
    codes = list(dict.fromkeys(r["code"] for r in rows))
    value = lambda c, m: next((r["value"] for r in rows if r["code"] == c and r["metric"] == m), np.nan)
    bands = ("100_1000", "1000_2000", "2000_3000")
    centres = np.array([np.sqrt(100 * 1000), np.sqrt(1000 * 2000), np.sqrt(2000 * 3000)])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    order = sorted(codes, key=lambda c: value(c, "wall_time"))
    axes[0].barh(range(len(order)), [value(c, "wall_time") for c in order], color="C0")
    axes[0].set_yticks(range(len(order)), order, fontsize="small")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("wall time, one source plane through 16 shells at nside 2048 [s]")
    for c in codes:
        if c == "narcissus_rt":
            continue
        ratio = [value(c, f"cl_ratio_vs_narcissus_rt_{b}") - 1.0 for b in bands]
        style = "-" if c.startswith("dorian") else ":"
        axes[1].plot(centres, ratio, style, marker="o", ms=3, label=c)
    axes[1].axhline(0, color="0.5", lw=0.5)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"multipole $\ell$ (band centre)")
    axes[1].set_ylabel(r"$C_\ell^{\kappa\kappa} / C_\ell^{\kappa\kappa,\rm narcissus\ ray\ traced} - 1$")
    axes[1].legend(fontsize="x-small")
    fig.savefig(FIG / "raytrace_landscape.png", dpi=150)
    plt.close(fig)


def plot_tomography() -> None:
    rep = json.loads((ROOT / "results" / "raytrace_tomography.json").read_text())
    sv = rep["surveys"]["euclid_like"]
    n_bins = sv["n_bins"]
    pairs = [(a, b) for a in range(n_bins) for b in range(a, n_bins)]
    ell = _centres(sv["band_edges"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "born_point_vs_narcissus_rt", "Born (plane centres) / ray traced"),
                           (axes[1], "takahashi_vs_narcissus_rt", "published (lens-lens only) / ray traced")):
        for b in range(n_bins):
            p = pairs.index((b, b))
            ax.plot(ell, np.asarray(sv["band_ratio"][key][p]) - 1.0, color=plt.cm.viridis(b / (n_bins - 1)),
                    label=f"bin {b + 1}" if ax is axes[0] else None)
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(title, fontsize="medium")
        ax.set_xlabel(r"multipole $\ell$")
    axes[0].set_ylabel(r"$C_\ell^{ii}$ ratio $- 1$")
    axes[0].legend(fontsize="x-small", ncol=2)
    fig.savefig(FIG / "raytrace_tomography.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for f in (plot_takahashi, plot_one_point, plot_positions, plot_cmb, plot_tomography, plot_landscape):
        try:
            f()
        except FileNotFoundError as err:
            print(f"{f.__name__}: skipped, {err.filename} missing")


if __name__ == "__main__":
    main()
