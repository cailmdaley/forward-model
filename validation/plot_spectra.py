"""Figures for the `spectra` tool page and its landscape benchmark.

Reads `validation/results/spectra_<part>.npz`, `validation/results/spectra_validation.json` and
`validation/results/landscape/spectra.json` (from `validate_spectra.py` and `bench_spectra.py`) and
writes `docs/figures/spectra_*.png`.

    python validation/plot_spectra.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))


def _sigma(ref: np.ndarray, noise: np.ndarray, nmodes: np.ndarray) -> np.ndarray:
    tot = ref + np.diag(noise)[..., None]
    return np.sqrt((np.einsum("iil,jjl->ijl", tot, tot) + ref**2) / nmodes)


def _chi2_per_ell(cl, ref, noise, nmodes):
    cov = np.moveaxis(ref, -1, 0) + np.diag(noise)[None]
    x = np.einsum("lij,ljk->lik", np.moveaxis(cl - ref, -1, 0), np.linalg.inv(cov))
    return nmodes * np.einsum("lij,lji->l", x, x)


def plot_n5k() -> None:
    d = np.load(RESULTS / "spectra_n5k.npz")
    ells, bench, noise = d["n5k_ells"], d["n5k_bench"], d["n5k_noise"]
    nmodes = list(ells[1:] ** 2 - ells[:-1] ** 2)
    nmodes.append((ells[-1] ** 2 / ells[-2]) ** 2 - ells[-1] ** 2)
    nmodes = 0.4 * 0.5 * np.asarray(nmodes, dtype=float)
    sigma = _sigma(bench, noise, nmodes)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.8))
    blocks = {"clustering": np.s_[:10, :10], "galaxy-galaxy lensing": np.s_[:10, 10:], "cosmic shear": np.s_[10:, 10:]}
    for label, key, ls in [("Limber", "n5k_cl_ell_limber_0", "--"), ("narcissus, exact below $\\ell = 800$", "n5k_cl_ell_limber_800", "-")]:
        dev = np.abs(d[key] - bench) / sigma
        for c, (name, sl) in enumerate(blocks.items()):
            ax0.plot(ells, dev[sl].reshape(-1, ells.size).max(axis=0), ls, color=f"C{c}", label=f"{name}" if ls == "-" else None)
    ax0.plot([], [], "k--", label="Limber")
    ax0.plot([], [], "k-", label="narcissus")
    ax0.set(xscale="log", yscale="log", xlabel=r"multipole $\ell$", ylabel=r"max $|\Delta C_\ell| / \sigma(C_\ell)$ over the block")
    ax0.axhline(0.1, color="0.6", lw=0.8)
    ax0.legend(loc="lower left", ncol=2, fontsize=7)
    for c, (label, key) in enumerate([("Limber", "n5k_cl_ell_limber_0"), ("exact below $\\ell$ = 200", "n5k_cl_ell_limber_200"), ("exact below $\\ell$ = 800 (default)", "n5k_cl_ell_limber_800")]):
        ax1.plot(ells, np.cumsum(_chi2_per_ell(d[key], bench, noise, nmodes)), color=f"C{c}", label=label)
    ax1.axhline(1.0, color="0.6", lw=0.8)
    ax1.set(xscale="log", yscale="log", xlabel=r"multipole $\ell$", ylabel=r"cumulative spurious $\Delta\chi^2$", ylim=(1e-3, 200))
    ax1.legend(loc="lower right")
    fig.savefig(FIGURES / "spectra_n5k.png")
    plt.close(fig)


def plot_landscape() -> None:
    rows = json.loads((RESULTS / "landscape" / "spectra.json").read_text())
    n5k = [r for r in rows if r["problem"].startswith("N5K")]
    families = ["narcissus", "CCL", "jax-cosmo", "pylevin", "LimberJack", "N5K FKEM entry", "N5K Levin entry", "N5K MATTER entry"]
    colours = [f"C{i}" for i in range(6)] + ["#0c121b", "#8a8f98"]
    colour = lambda code: colours[next(i for i, f in enumerate(families) if code.startswith(f))]
    marker = lambda hw: "s" if "GPU" in hw else ("o" if hw.endswith(" 1 cores") else "^")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labels = {}
    for r in n5k:
        if r["metric"] != "wall_time_data_vector":
            continue
        chi2 = [q["value"] for q in n5k if q["code"] == r["code"] and q["hardware"] == r["hardware"] and q["metric"] == "n5k_spurious_chi2"][0]
        exact = "non-Limber" in r["code"] or "FKEM" in r["code"] or "entry" in r["code"]
        ax.plot(chi2, r["value"], marker(r["hardware"]), ms=6, mec=colour(r["code"]), mfc=colour(r["code"]) if exact else "none")
        if exact:
            label = r["code"].split(" (")[1].rstrip(")").replace("non-Limber below ell", "exact below").replace("precompute_splines", "splines")
            key = (colour(r["code"]), r["hardware"], round(chi2, 3), round(r["value"], 1))  # identical configurations share one label
            labels.setdefault(key, [chi2, r["value"], []])[2].append(label.replace("target ", ""))
    for (c, hw, x, _), (chi2, t, names) in labels.items():
        # the lower of two neighbouring points of one family is labelled below, on the side away from its other neighbours
        near = [v for k, v in labels.items() if k[:2] == (c, hw) and (v[0], v[1]) != (chi2, t) and 1 / 1.3 < v[0] / chi2 < 1.3]
        below = any(v[1] > t for v in near)
        left = below and any(v[0] > chi2 and v[1] < t for v in near)
        ax.annotate(", ".join(names), (chi2, t), xytext=((-5 if left else 5), (-9 if below else 3)), ha="right" if left else "left",
                    textcoords="offset points", fontsize=6, color="0.3")
    for f in families:
        ax.scatter([], [], color=colour(f), marker="o", label=f)
    for hw, m in [("1 core", "o"), ("8 cores", "^"), ("A100 1g.5gb slice", "s")]:
        ax.scatter([], [], color="0.5", marker=m, label=hw)
    ax.plot([], [], "o", mec="0.5", mfc="none", label="open: Limber only")
    ax.axvline(1.0, color="0.6", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel=r"N5K spurious $\Delta\chi^2$ (LSST Y10)", ylabel="wall time per data vector [s]")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(FIGURES / "spectra_landscape.png")
    plt.close(fig)


def plot_mocks() -> None:
    d = np.load(RESULTS / "spectra_mocks.npz")
    mean, err, th, lim, sh, edges = d["mocks_mean"], d["mocks_err"], d["mocks_theory"], d["mocks_limber"], d["mocks_shells"], d["mocks_edges"]
    centres = np.sqrt(edges[:-1] * edges[1:])
    band = lambda c: np.array([c[lo:hi].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    band_err = lambda e: np.array([np.sqrt(np.sum(e[lo:hi] ** 2)) / (hi - lo) for lo, hi in zip(edges[:-1], edges[1:])])
    panels = [((0, 0), "clustering, bin 1"), ((0, 1), "bin 1 x bin 2 (magnification)"), ((1, 2), "galaxy-galaxy lensing"), ((3, 4), "source 2 x CMB lensing")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for ax, ((i, j), title) in zip(axes.ravel(), panels):
        ref = band(th[i, j])
        ax.errorbar(centres, band(mean[i, j]) / ref, band_err(err[i, j]) / np.abs(ref), fmt="o", ms=3, color="C0", label="mocks")
        ax.plot(centres, band(lim[i, j]) / ref, color="C1", label="Limber")
        if j < 4:
            ax.plot(centres, band(sh[i, j]) / ref, color="C2", ls="--", label="projection of the mock shells")
        ax.axhline(1.0, color="0.4", lw=0.8)
        ax.set(xscale="log", title=title)
        ax.set_ylim(*np.clip(ax.get_ylim(), 0.5, 1.5))
    for ax in axes[1]:
        ax.set_xlabel(r"multipole $\ell$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$C_\ell$ / theory (non-Limber)")
    axes[0, 0].legend(loc="lower left")
    fig.savefig(FIGURES / "spectra_mocks.png")
    plt.close(fig)


def plot_ccl() -> None:
    d = np.load(RESULTS / "spectra_ccl.npz")
    ells = d["ccl_ells"]
    names = ["clustering", "galaxy-galaxy lensing", "cosmic shear", "galaxy x CMB lensing", "shear x CMB lensing", "CMB lensing"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in zip(axes, ["ccl_limber_without_rsd_max_dev_over_sigma", "ccl_limber_with_rsd_max_dev_over_sigma"], ["without", "with"]):
        for c, (name, dev) in enumerate(zip(names, d[key])):
            ax.plot(ells, dev, color=f"C{c}", label=name)
        ax.axhline(0.1, color="0.6", lw=0.8)
        ax.set(xscale="log", yscale="log", xlabel=r"multipole $\ell$", title=f"Limber, {title} redshift-space distortions")
    axes[0].set_ylabel(r"max $|\Delta C_\ell| / \sigma(C_\ell)$ over the block")
    axes[1].legend(loc="upper right", fontsize=7)
    fig.savefig(FIGURES / "spectra_ccl.png")
    plt.close(fig)


def plot_real() -> None:
    d = np.load(RESULTS / "spectra_real.npz")
    theta = d["real_theta_deg"] * 60
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for c, (kind, label) in enumerate([("w", r"$w(\theta)$"), ("gamma_t", r"$\gamma_t(\theta)$"), ("xi_plus", r"$\xi_+(\theta)$"), ("xi_minus", r"$\xi_-(\theta)$")]):
        ref = d[f"real_{kind}_ref"]
        ax.plot(theta, np.abs(d[f"real_{kind}_ours"] / ref - 1), color=f"C{c}", label=f"{label}, narcissus")
        ax.plot(theta, np.abs(d[f"real_{kind}_ccl"] / ref - 1), color=f"C{c}", ls=":", label=f"{label}, CCL")
    ax.axvline(60.0, color="0.6", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel=r"$\theta$ [arcmin]", ylabel="|relative difference| to the direct sum")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(FIGURES / "spectra_real.png")
    plt.close(fig)


def plot_physics() -> None:
    d = np.load(RESULTS / "spectra_physics.npz")
    ells = d["physics_ells"]
    labels = ["cosmic shear, source bin 5", "clustering, lens bin 5", "lens 5 x source 5"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (name, title) in zip(axes, [("log10_T_AGN", r"baryonic feedback, $\partial \ln C_\ell / \partial \log_{10} T_{\rm AGN}$"), ("m_nu", r"neutrino mass, $\partial \ln C_\ell / \partial \sum m_\nu$ [eV$^{-1}$]")]):
        for c, label in enumerate(labels):
            ax.plot(ells, d[f"physics_{name}_dlncl_jvp"][c], color=f"C{c}", label=f"{label}, autodiff")
            ax.plot(ells[::4], d[f"physics_{name}_dlncl_fd"][c][::4], "o", ms=3, color=f"C{c}")
        ax.set(xscale="log", xlabel=r"multipole $\ell$", title=title)
    axes[0].plot([], [], "ko", ms=3, label="finite differences")
    axes[0].legend(fontsize=7)
    fig.savefig(FIGURES / "spectra_physics.png")
    plt.close(fig)


def plot_tatt() -> None:
    d = np.load(RESULTS / "spectra_tatt.npz")
    ells = d["tatt_ells"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    pick = ells[::6]
    for c, (term, label, sign) in enumerate([("gi", "$-C^{GI}_\\ell$", -1), ("ii", "$C^{II}_\\ell$", 1)]):
        for model, ls in [("tatt", "-"), ("nla", "--")]:
            ax.plot(ells, sign * ells * d[f"tatt_{model}_{term}_ours"][2, 2], ls, color=f"C{c}", label=f"{label}, {model.upper()}")
            ax.plot(pick, sign * pick * d[f"tatt_{model}_{term}_ccl"][2, 2][::6], "o", ms=3, mfc="none", color=f"C{c}")
    ax.plot([], [], "ko", ms=3, mfc="none", label="CCL + FAST-PT")
    ax.set(xscale="log", yscale="log", xlabel=r"multipole $\ell$", ylabel=r"$\ell\, C_\ell$", title="alignment terms, source bin 3")
    ax.legend(fontsize=7)
    ax = axes[1]
    for c, (name, dev) in enumerate(zip(["clustering", "galaxy-galaxy lensing", "cosmic shear"], d["tatt_tatt_bias_max_dev_over_sigma"])):
        ax.plot(ells, dev, color=f"C{c}", label=name)
    ax.plot(ells, d["tatt_tatt_bias_ccl_omitted_over_sigma"], color="C1", ls=":", label=r"$C_1 \times$ higher-order bias, absent in CCL")
    ax.axhline(0.1, color="0.6", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel=r"multipole $\ell$", ylabel=r"max $|\Delta C_\ell| / \sigma(C_\ell)$ over the block", title="TATT and one-loop bias, against CCL")
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(FIGURES / "spectra_tatt.png")
    plt.close(fig)


def plot_bias() -> None:
    d = np.load(RESULTS / "spectra_tatt.npz")
    ells, linear = d["tatt_ells"], d["tatt_term_linear"]
    labels = {"b2": "$b_2$", "bs": "$b_s$", "b3nl": r"$b_{3\rm nl}$", "bk2": "$b_{k^2}$", "p_shot": r"$P_{\rm shot}$"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, (ax, title) in enumerate(zip(axes, ["clustering, lens bin 5", "galaxy-galaxy lensing, lens bin 5 × source bin 5"])):
        for c, (name, label) in enumerate(labels.items()):
            if i == 1 and name == "p_shot":
                continue
            ax.plot(ells, 100 * d[f"tatt_term_{name}_ours"][i] / linear[i], color=f"C{c}", label=label)
            ax.plot(ells[::6], 100 * (d[f"tatt_term_{name}_ccl"][i] / linear[i])[::6], "o", ms=3, mfc="none", color=f"C{c}")
        ax.set(xscale="log", xlabel=r"multipole $\ell$", title=title)
        ax.axhline(0.0, color="0.6", lw=0.8)
    axes[0].plot([], [], "ko", ms=3, mfc="none", label="CCL + FAST-PT")
    axes[0].set(ylabel=r"term / linear-bias $C_\ell$ [%]")
    axes[0].legend(fontsize=7)
    fig.savefig(FIGURES / "spectra_bias.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (plot_n5k, plot_landscape, plot_mocks, plot_ccl, plot_real, plot_physics, plot_tatt, plot_bias):
        fn()
