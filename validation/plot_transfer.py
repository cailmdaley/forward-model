"""Figures for `docs/tools/transfer.md` from validation/results/transfer_validation.json and validation/results/transfer_sp_trends.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("docs/assets/narcissus.mplstyle")
RES = Path("validation/results")
FIG = Path("docs/figures")
LABELS = {
    "dmag_g": r"$\Delta m_g$", "dmag_r": r"$\Delta m_r$", "dmag_i": r"$\Delta m_i$", "dmag_z": r"$\Delta m_z$",
    "log_flux_err_i": r"$\log_{10}\sigma_{F,i}$", "log_s2n": r"$\log_{10}(S/N - 10)$",
    "log_T_ratio": r"$\log_{10}(T/T_{\rm PSF} - 0.5)$",
}
SP_LABELS = {
    "depth_i": r"10$\sigma$ depth $i$ [mag]", "depth_g": r"10$\sigma$ depth $g$ [mag]",
    "depth_r": r"10$\sigma$ depth $r$ [mag]", "depth_z": r"10$\sigma$ depth $z$ [mag]",
    "fwhm_i": r"seeing FWHM $i$ [arcsec]", "fwhm_g": r"seeing FWHM $g$ [arcsec]",
    "sky_i": r"sky noise $i$ [ADU]", "sky_g": r"sky noise $g$ [ADU]", "airmass": "airmass $i$",
    "ebv": r"$E(B-V)$ [mag]", "stars": r"$\log_{10}(1 + n_{\rm Gaia})$",
}


def detection(v):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rel = v["detection"]["reliability"]
    n = np.array(rel["count"])
    ok = n > 1000
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="0.6", lw=1)
    ax.plot(np.array(rel["mean_p"])[ok], np.array(rel["frequency"])[ok], "o-", label="held-out injections")
    ax.set(xlabel=r"predicted $P_{\rm det}$", ylabel="detected fraction",
           title=f"Calibration (ECE = {v['detection']['ece']:.4f}, AUC = {v['detection']['auc']:.3f})")
    ax.legend()
    c = v["completeness"]
    e = np.array(c["edges"])
    cen = 0.5 * (e[1:] + e[:-1])
    ax = axes[1]
    t = np.array(c["depth_terciles"])
    for j, (o, p) in enumerate(zip(c["observed"], c["predicted"])):
        lab = f"depth {t[j]:.2f}–{t[j + 1]:.2f}"
        ax.plot(cen, o, "o", ms=3, color=f"C{j}", label=f"Balrog, {lab}")
        ax.plot(cen, p, "-", color=f"C{j}", label=f"emulator, {lab}")
    ax.set(xlabel="true $i$ magnitude", ylabel="detected fraction", title=r"Completeness by $i$-band 10$\sigma$ depth")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "transfer_detection.png", dpi=150)


def measurement(v):
    keys = ["dmag_g", "dmag_i", "log_flux_err_i", "log_s2n", "log_T_ratio"]
    fig, axes = plt.subplots(2, len(keys), figsize=(3.2 * len(keys), 6))
    for j, k in enumerate(keys):
        c = v["conditional"][k]
        e = np.array(c["edges"])
        cen = 0.5 * (e[1:] + e[:-1])
        o, m = np.array(c["observed"]), np.array(c["emulated"])
        ax = axes[0, j]
        ax.fill_between(cen, o[:, 0], o[:, 2], color="0.8", label="Balrog 16–84%")
        ax.plot(cen, o[:, 1], "k-", label="Balrog median")
        ax.plot(cen, m[:, 1], "C0--", label="emulator median")
        ax.plot(cen, m[:, 0], "C0:", label="emulator 16, 84%")
        ax.plot(cen, m[:, 2], "C0:")
        ax.set(xlabel="true $i$ magnitude", ylabel=LABELS[k])
        if j == 0:
            ax.legend()
        h = np.array(v["pit"][k]["hist"])
        ax = axes[1, j]
        edges = np.linspace(0, 1, len(h) + 1)
        ax.step(edges, np.append(h, h[-1]), where="post", color="C0", label="emulator PIT")
        ax.axhline(1, color="0.5", lw=1)
        ax.set(xlabel=f"PIT of {LABELS[k]}", ylabel="density", ylim=(0.85, 1.15),
               title=f"KS = {v['pit'][k]['ks']:.3f}")
    fig.tight_layout()
    fig.savefig(FIG / "transfer_measurement.png", dpi=150)


def sp_trends(t):
    names = ["depth_i", "fwhm_i", "sky_i", "airmass", "ebv", "stars"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    tr = t["trends"]["all"]
    for ax, k in zip(axes.ravel(), names):
        r = tr[k]
        c = np.array(r["center"])
        ax.errorbar(c, r["data"], r["data_err"], fmt="ko", ms=3, label="MagLim++ data (unweighted)")
        ax.plot(c, r["des_weight_model"], "C1-", label="DES weights (1/w)")
        ax.errorbar(c, r["balrog_tier0"], r["balrog_tier0_err"], fmt="C2s", ms=3, alpha=0.7,
                    label="Balrog, unweighted tier")
        ax.plot(c, r["emulator_tier0"], "C0--", label="emulator, uniform deep-field population")
        chi = t["chi2"]["all"][k]
        ax.set(xlabel=SP_LABELS[k],
               title=rf"$\chi^2_{{10}}$: emulator {chi['data_vs_emulator_tier0']:.0f}, "
                     rf"Balrog {chi['data_vs_balrog_tier0']:.0f}, flat {chi['data_vs_flat']:.0f}")
        ax.axhline(1, color="0.6", lw=1)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$n / \langle n \rangle$")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "transfer_sp_trends.png", dpi=150)


def selection(res, maps):
    import healpy as hp

    nside = res["nside"]
    b = "maglim_bin2"
    fig = plt.figure(figsize=(13, 8.8))
    for k, (key, title) in enumerate([(f"emulator_{b}", "emulator: selected fraction / mean"),
                                      (f"des_weight_model_{b}", "DES weights: contamination model 1/w")]):
        m = np.full(hp.nside2npix(nside), hp.UNSEEN)
        m[maps["pixels"]] = maps[key]
        hp.cartview(m, fig=fig.number, sub=(2, 2, k + 1), lonra=[-60, 100], latra=[-68, 8], rot=(20, 0),
                    min=0.93, max=1.07, title=f"MagLim++ bin 3, {title}", unit=r"$n/\langle n \rangle$",
                    cmap="RdBu_r", margins=(0.04, 0.08, 0.04, 0.05))
    ax = fig.add_subplot(2, 2, 3)
    for j in range(6):
        r = res["bins"][f"maglim_bin{j}"]
        ax.plot(r["z"], r["nz_des"], color=f"C{j}", lw=1, ls="--")
        ax.plot(r["z"], r["nz_emulator"], color=f"C{j}", label=f"bin {j + 1}")
    ax.set(xlabel="redshift $z$", ylabel="$n(z)$", xlim=(0, 1.4),
           title="Emulated (solid) and DES published (dashed) lens $n(z)$")
    ax.legend(ncol=2)
    ax = fig.add_subplot(2, 2, 4)
    for j in (0, 2, 5):
        r = res["bins"][f"maglim_bin{j}"]
        e = np.array(r["ell_edges"])
        ell = np.sqrt(e[1:] * e[:-1])
        pred = np.array(r["cl_contaminated"]) - np.array(r["cl_clean"])
        data = np.array(r["cl_data_unweighted"]) - np.array(r["cl_data_weighted"])
        ax.plot(ell, pred / np.array(r["cl_clean"]), color=f"C{j}", label=f"bin {j + 1}: emulator, expected_cls")
        ax.plot(ell, data / np.array(r["cl_clean"]), "o", color=f"C{j}", ms=3,
                label=f"bin {j + 1}: data, unweighted $-$ weighted")
    ax.axhline(0, color="0.6", lw=1)
    ax.set(xscale="log", xlabel=r"multipole $\ell$", ylabel=r"$\Delta C_\ell / C_\ell^{\rm clean}$",
           title="Clustering contamination from observing conditions")
    ax.legend()
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.07, top=0.94, wspace=0.22, hspace=0.45)
    fig.savefig(FIG / "transfer_selection.png", dpi=150)


if __name__ == "__main__":
    if (RES / "transfer_validation.json").exists():
        v = json.loads((RES / "transfer_validation.json").read_text())
        detection(v)
        measurement(v)
    if (RES / "transfer_selection.json").exists():
        selection(json.loads((RES / "transfer_selection.json").read_text()), np.load(RES / "transfer_selection_maps.npz"))
    if (RES / "transfer_sp_trends.json").exists():
        sp_trends(json.loads((RES / "transfer_sp_trends.json").read_text()))
