"""Figures for docs/tools/skymaps.md and docs/validation/landscape/survey-maps.md.

Reads validation/results/skymaps_validation.json, validation/results/skymaps_validation_hist.npz,
validation/results/skymaps_bass_r_nside256.npz, validation/results/skymaps_synthetic_maps.npz
and validation/results/skymaps_bench.json; writes docs/figures/skymaps_validation.png,
docs/figures/skymaps_maps.png and docs/figures/skymaps_landscape.png.

Run: sbatch --account=<account> --mem=4G --time=00:10:00 validation/slurm/run.sh python validation/plot_skymaps.py
"""

from __future__ import annotations

import json
from pathlib import Path

import hpgeom as hpg
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("docs/assets/narcissus.mplstyle")

val = json.loads(Path("validation/results/skymaps_validation.json").read_text())
hist = np.load("validation/results/skymaps_validation_hist.npz")


def _steps(ax, bins, counts, **kw):
    return ax.step(bins, np.r_[counts, counts[-1]], where="post", **kw)


def _style_legend(ax, styles, loc="upper left"):
    """One legend entry per band colour and per line style, in the empty upper-left corner."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=f"C{i}", label=b) for i, b in enumerate("grz")]
    handles += [Line2D([], [], color="0.3", ls=ls, label=lab) for ls, lab in zip(("-", "--"), styles)]
    ax.legend(handles=handles, loc=loc)


def validation_figure():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    ax = axes[0]
    bins = hist["ccd_bins"]
    for band in "grz":
        beta = val["ccd_depth"][band]["moffat_beta_matching_psfdepth"]
        (line,) = _steps(ax, bins, hist[f"ccd_{band}_gauss"], label=f"{band}, Gaussian")
        _steps(ax, bins, hist[f"ccd_{band}_moffat"], ls="--", color=line.get_color(),
               label=rf"{band}, Moffat $\beta={beta:.1f}$")
    ax.set_xlabel("model depth $-$ PSFEx depth per CCD [mag]")
    ax.set_ylabel("CCDs")
    ax.set_title("Per-CCD 5σ point-source depth")
    _style_legend(ax, ("Gaussian", "Moffat"), loc="upper right")

    ax = axes[1]
    bins = hist["pw_bins"]
    for band in "grz":
        (line,) = _steps(ax, bins, hist[f"pw_{band}_median"], label=f"{band}, per-position median")
        _steps(ax, bins, hist[f"pw_{band}_mean"], ls="--", color=line.get_color(), label=f"{band}, area mean")
    ax.set_xlabel("narcissus $-$ DESI pixweight PSFDEPTH [mag]")
    ax.set_ylabel("nside-256 pixels")
    ax.set_title("Depth maps, LS DR9 north")
    _style_legend(ax, ("per-position median", "area mean"))

    ax = axes[2]
    rows = val["extinction"]["sf11_bands"]
    systems = (("SDSS", "sdss2010-", "ugriz"), ("DECam", "decam2014-", "grizY"), ("PS1", "panstarrs-", "grizy"),
               ("LS DR9\nBASS, MzLS", None, ("BASS-g", "BASS-r", "MzLS-z")), ("Landolt", "bessell-", "V"))
    ticks = []
    x0 = 0.0
    for label, prefix, bands in systems:
        names = [prefix + b for b in bands] if prefix else list(bands)
        xs = x0 + np.arange(len(names))
        ys = [100.0 * rows[n]["rel_diff_ck7000"] for n in names]
        ax.plot(xs, ys, "o", color="C0" if not label.startswith("LS") else "C1")
        for x, y, n in zip(xs, ys, names):
            ax.annotate(n.split("-")[-1], (x, y), xytext=(0, 5), textcoords="offset points", ha="center")
        ticks.append((xs.mean(), label))
        x0 += len(names) + 2.5
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.15, hi + 0.35)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_ylabel("narcissus / published $-$ 1 [%]")
    ax.set_title(r"Band coefficients $A_b/E(B-V)_{\rm SFD}$, SF11 recipe")
    fig.tight_layout()
    fig.savefig("docs/figures/skymaps_validation.png")


def _cart(ax, nside, pixels, values, lon, lat, **kw):
    """Rasterise sparse NEST values on an RA/Dec grid."""
    ra, dec = np.meshgrid(np.linspace(*lon, 900), np.linspace(*lat, 500))
    pix = hpg.angle_to_pixel(nside, ra.ravel(), dec.ravel(), nest=True)
    pos = np.searchsorted(pixels, pix).clip(0, pixels.size - 1)
    img = np.where(pixels[pos] == pix, values[pos], np.nan).reshape(ra.shape)
    return ax.imshow(img, origin="lower", extent=[*lon, *lat], aspect="auto", **kw)


def maps_figure():
    ls = np.load("validation/results/skymaps_bass_r_nside256.npz")
    syn = np.load("validation/results/skymaps_synthetic_maps.npz")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    to_mag = lambda iv: 22.5 - 2.5 * np.log10(5.0 / np.sqrt(iv))  # noqa: E731
    lon, lat = (180.0, 230.0), (33.0, 60.0)
    vmin, vmax = 23.2, 24.4
    im = _cart(axes[0], 256, ls["pixels"], to_mag(ls["psfdepth"]), lon, lat, vmin=vmin, vmax=vmax)
    _cart(axes[1], 256, np.sort(ls["pixweight_pixels"]),
          to_mag(ls["pixweight_psfdepth"][np.argsort(ls["pixweight_pixels"])]), lon, lat, vmin=vmin, vmax=vmax)
    for ax, title in zip(axes[:2], ("narcissus, from 66,741 BASS r CCDs", "DESI pixweight (coadd randoms)")):
        ax.set_xlim(lon[1], lon[0])
        ax.set_xlabel("RA [deg]")
        ax.set_ylabel("Dec [deg]")
        ax.set_title(title)
    fig.colorbar(im, ax=axes[:2], label="r 5σ point-source depth [AB mag]", shrink=0.9)
    im = _cart(axes[2], 4096, syn["pixels"], syn["psfdepth_mag"], (152.0, 156.0), (21.5, 24.0))
    axes[2].set_xlim(156.0, 152.0)
    axes[2].set_xlabel("RA [deg]")
    axes[2].set_ylabel("Dec [deg]")
    axes[2].set_title("Synthetic MegaCam-like survey, 3 passes")
    fig.colorbar(im, ax=axes[2], label="r 5σ depth [AB mag]")
    fig.savefig("docs/figures/skymaps_maps.png", bbox_inches="tight")


def landscape_figure():
    path = Path("validation/results/skymaps_bench.json")
    if not path.exists():
        return
    b = json.loads(path.read_text())
    labels, ours, theirs, names = [], [], [], []
    for key, label, other in (("patch", "990 CCDs\nnside 32768", "decasu"), ("full", "66,741 CCDs\nnside 4096", "decasu")):
        labels.append(label)
        ours.append(b[key]["narcissus_wall_s"])
        theirs.append(b[key]["decasu_wall_s"] + b[key].get("decasu_degrade_s", 0.0))
        names.append(other)
    labels.append("$10^7$ randoms")
    ours.append(b["randoms"]["narcissus_s"])
    theirs.append(b["randoms"]["healsparse_fast_s"])
    names.append("healsparse")
    labels.append("SFD map\nnside 1024")
    ours.append(b["dust"]["narcissus_s"])
    theirs.append(b["dust"]["dustmaps_s"])
    names.append("dustmaps")
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - 0.2, ours, 0.4, label="narcissus.survey.skymaps (1 process)")
    ax.bar(x + 0.2, theirs, 0.4, label="competitor (decasu: 8 processes)")
    for xi, n, t in zip(x, names, theirs):
        ax.annotate(n, (xi + 0.2, t), ha="center", va="bottom")
    ax.set_xticks(x, labels)
    ax.set_yscale("log")
    ax.set_ylabel("wall time [s]")
    ax.legend()
    fig.tight_layout()
    fig.savefig("docs/figures/skymaps_landscape.png")


validation_figure()
maps_figure()
landscape_figure()
