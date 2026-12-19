"""Figure for the UNIONS exposure maps in docs/tools/skymaps.md.

Reads the maps written by validation/validate_unions_exposures.py under
/scratch/cdaley/narcissus-campaign/survey-maps/unions and writes
docs/figures/skymaps_unions.png: exposure count over the sky in u and r
(Mollweide, RA increasing to the left, as in Gwyn et al. 2025, Fig. 1), the
dither pattern in a 4 x 2 deg window, the site-seeing map and its distribution
against the published r image quality, the DR6 stellar size against site
seeing, and DR6 catalogue depth against total exposure time.

Run: sbatch --account=<account> --mem=8G --time=00:15:00 validation/slurm/run.sh python validation/plot_unions_exposures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import hpgeom as hpg
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("docs/assets/narcissus.mplstyle")
OUT = Path("/scratch/cdaley/narcissus-campaign/survey-maps/unions")
RES = json.loads(Path("validation/results/unions_exposures_validation.json").read_text())


def lookup(maps, nside, ra, dec, key):
    pix = hpg.angle_to_pixel(nside, ra.ravel(), dec.ravel(), nest=True)
    pos = np.searchsorted(maps["pixels"], pix).clip(0, maps["pixels"].size - 1)
    val = np.where(maps["pixels"][pos] == pix, maps[key][pos], np.nan)
    return val.reshape(ra.shape)


def sky(fig, cell, maps, key, title, label, vmin, vmax, mask=None):
    ax = fig.add_subplot(cell, projection="mollweide")
    lon = np.linspace(-np.pi, np.pi, 1200)
    lat = np.linspace(-np.pi / 2, np.pi / 2, 600)
    LON, LAT = np.meshgrid(lon, lat)
    ra, dec = (180.0 - np.degrees(LON)) % 360.0, np.degrees(LAT)
    v = lookup(maps, 1024, ra, dec, key)
    if mask is not None:
        v = np.where(lookup(maps, 1024, ra, dec, mask) > 0.5, v, np.nan)
    im = ax.pcolormesh(LON, LAT, np.where(np.isfinite(v) & (v > 0), v, np.nan), vmin=vmin, vmax=vmax,
                       shading="auto", rasterized=True)
    # RA labels in the empty southern sky rather than across the footprint on the equator.
    ax.set_xticks(np.radians([-120, -60, 0, 60, 120]), [])
    for lon_deg, text in zip((-120, -60, 0, 60, 120), ("300°", "240°", "180°", "120°", "60°")):
        ax.text(np.radians(lon_deg), np.radians(-48), text, ha="center", va="center")
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]), ["−60°", "−30°", "0°", "30°", "60°"])
    ax.set_title(title, pad=14)
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.7, pad=0.07, label=label)


def main():
    maps = {b: np.load(OUT / f"cfis_{b}_nside1024.npz") for b in ("u", "r")}
    fig = plt.figure(figsize=(16, 13.5))
    grid = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.3)
    sky(fig, grid[0, 0], maps["u"], "nexp", "CFIS u: exposures per position", "exposure count (RA to the left)", 0, 10)
    sky(fig, grid[0, 1], maps["r"], "nexp", "CFIS r: exposures per position", "exposure count (RA to the left)", 0, 10)

    ax = fig.add_subplot(grid[0, 2])
    zoom = np.load(OUT / "cfis_r_zoom_nside8192.npz")
    ra0, dec0 = 185.0, 40.0
    ra_z, dec_z = np.meshgrid(np.linspace(ra0 + 2.0, ra0 - 2.0, 1200), np.linspace(dec0 - 1.0, dec0 + 1.0, 600))
    im = ax.imshow(lookup(zoom, 8192, ra_z, dec_z, "nexp"), origin="lower", aspect="auto", interpolation="nearest",
                   extent=[ra0 + 2.0, ra0 - 2.0, dec0 - 1.0, dec0 + 1.0], vmin=0, vmax=6)
    ax.set_xlabel("RA [deg]")
    ax.set_ylabel("Dec [deg]")
    ax.set_title("CFIS r: dither pattern, nside 8192")
    fig.colorbar(im, ax=ax, label="exposure count")

    sky(fig, grid[1, 0], maps["r"], "site_seeing", "CFIS r: site seeing scaled to r and air mass",
        "mean FWHM over exposures [arcsec]", 0.4, 1.0, mask="site_seeing_fraction")

    ax = fig.add_subplot(grid[1, 1])
    s = np.load(OUT / "site_seeing_exposures_r.npz")["seeing"]
    s = s[np.isfinite(s)]
    bins = np.linspace(0.2, 1.6, 71)
    counts, _, _ = ax.hist(s, bins, histtype="stepfilled", alpha=0.6, label=f"site DIMM, scaled ({s.size} exposures)")
    top = 1.05 * counts.max()  # percentile lines stop below the legend
    pub = RES["published_r_image_quality"]
    for q, ls in (("p10", ":"), ("median", "-"), ("p90", ":")):
        ax.vlines(pub[q], 0, top, color="C1", ls=ls, label="UNIONS r image quality (10, 50, 90%)" if q == "median" else None)
    for q, v in zip(("p10", "median", "p90"), np.percentile(s, [10, 50, 90])):
        ax.vlines(v, 0, top, color="C0", ls="-" if q == "median" else ":")
    ax.set_ylim(0, 1.4 * top)
    ax.set_xlabel("FWHM [arcsec]")
    ax.set_ylabel("exposures")
    ax.set_title("CFIS r: seeing per exposure")
    ax.legend(loc="upper right", framealpha=1.0)

    ax = fig.add_subplot(grid[1, 2])
    d = np.load(OUT / "seeing_vs_stars_r.npz")
    ax.plot(d["site"], d["stars"], ".", ms=2, alpha=0.4)
    lim = [0.4, 0.8]
    ax.plot(lim, lim, color="0.5", lw=0.8, label="equal")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("site seeing map, mean over exposures [arcsec]")
    ax.set_ylabel("DR6 star FWHM, 2 × half-light radius [arcsec]")
    ax.set_title("CFIS r: seeing map against the coadd")
    ax.legend(loc="upper left")

    for k, band in enumerate(("u", "r")):
        ax = fig.add_subplot(grid[2, k])
        d = np.load(OUT / f"depth_vs_exptime_{band}.npz")
        ax.plot(d["texp"], d["depth"], ".", ms=2, alpha=0.4)
        t = np.geomspace(d["texp"].min(), d["texp"].max(), 50)
        ax.plot(t, np.median(d["depth"]) + 1.25 * np.log10(t / np.median(d["texp"])), color="C1",
                label=r"background-limited, $1.25\,\log_{10} T$")
        ax.set_xscale("log")
        ticks = [v for v in (100, 150, 200, 300, 500, 700, 1000, 1500) if d["texp"].min() <= v <= d["texp"].max()]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("total exposure time per pixel [s]")
        ax.set_ylabel(f"DR6 5σ GAaP depth, {band} [AB mag]")
        ax.set_title(f"CFIS {band}: depth against exposure time")
        ax.legend(loc="lower right")

    ax = fig.add_subplot(grid[2, 2])
    m = maps["r"]
    ra_z, dec_z = np.meshgrid(np.linspace(227.0, 201.0, 800), np.linspace(41.0, 55.5, 450))
    a = lookup(m, 1024, ra_z, dec_z, "skyprobe_absorption")
    im = ax.imshow(np.where(a > 0, a, np.nan), origin="lower", aspect="auto", extent=[227.0, 201.0, 41.0, 55.5],
                   vmin=0.0, vmax=0.3)
    ax.set_xlabel("RA [deg]")
    ax.set_ylabel("Dec [deg]")
    ax.set_title("CFIS r: SkyProbe absorption (headers)")
    fig.colorbar(im, ax=ax, label="mean absorption over exposures [mag]")
    fig.savefig("docs/figures/skymaps_unions.png")


if __name__ == "__main__":
    main()
