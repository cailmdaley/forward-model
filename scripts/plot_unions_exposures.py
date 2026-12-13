"""Figure for the UNIONS exposure maps in docs/tools/skymaps.md.

Reads the maps written by scripts/validate_unions_exposures.py under
/scratch/cdaley/narcissus-campaign/survey-maps/unions and writes
docs/figures/skymaps_unions.png: exposure count over the sky in u and r (Mollweide,
RA increasing to the left, as in Gwyn et al. 2025, Fig. 1), the dither pattern
in a 2 x 4 deg window, and DR6 catalogue depth against total exposure time.

Run: sbatch --account=<account> --mem=8G --time=00:15:00 slurm/run.sh python scripts/plot_unions_exposures.py
"""

from __future__ import annotations

from pathlib import Path

import hpgeom as hpg
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("docs/assets/narcissus.mplstyle")
OUT = Path("/scratch/cdaley/narcissus-campaign/survey-maps/unions")


def lookup(maps, nside, ra, dec, key):
    pix = hpg.angle_to_pixel(nside, ra.ravel(), dec.ravel(), nest=True)
    pos = np.searchsorted(maps["pixels"], pix).clip(0, maps["pixels"].size - 1)
    val = np.where(maps["pixels"][pos] == pix, maps[key][pos], np.nan)
    return val.reshape(ra.shape)


def main():
    maps = {b: np.load(OUT / f"cfis_{b}_nside1024.npz") for b in ("u", "r")}
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.9, 1.0, 1.0], hspace=0.38, wspace=0.32)
    lon = np.linspace(-np.pi, np.pi, 1400)
    lat = np.linspace(-np.pi / 2, np.pi / 2, 700)
    LON, LAT = np.meshgrid(lon, lat)
    ra_grid = (180.0 - np.degrees(LON)) % 360.0  # RA increases to the left
    dec_grid = np.degrees(LAT)
    for i, band in enumerate(("u", "r")):
        ax = fig.add_subplot(grid[i, 0], projection="mollweide")
        n = lookup(maps[band], 1024, ra_grid, dec_grid, "nexp")
        im = ax.pcolormesh(LON, LAT, np.where(n > 0, n, np.nan), vmin=0, vmax=10, shading="auto", rasterized=True)
        ax.set_xticks(np.radians([-120, -60, 0, 60, 120]), ["300°", "240°", "180°", "120°", "60°"])
        ax.set_title(f"CFIS {band}: exposures per position", pad=18)
        fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.08, label="exposure count (RA increases to the left)")

        ax = fig.add_subplot(grid[i, 1])
        ra0, dec0 = 185.0, 40.0
        zoom = np.load(OUT / f"cfis_{band}_zoom_nside8192.npz")
        ra_z, dec_z = np.meshgrid(np.linspace(ra0 + 2.0, ra0 - 2.0, 1200), np.linspace(dec0 - 1.0, dec0 + 1.0, 600))
        n = lookup(zoom, 8192, ra_z, dec_z, "nexp")
        im = ax.imshow(n, origin="lower", extent=[ra0 + 2.0, ra0 - 2.0, dec0 - 1.0, dec0 + 1.0], vmin=0, vmax=6,
                       aspect="auto", interpolation="nearest")
        ax.set_xlabel("RA [deg]")
        ax.set_ylabel("Dec [deg]")
        ax.set_title(f"CFIS {band}: dither pattern, nside 8192")
        fig.colorbar(im, ax=ax, label="exposure count")

        ax = fig.add_subplot(grid[i, 2])
        d = np.load(OUT / f"depth_vs_exptime_{band}.npz")
        ax.plot(d["texp"], d["depth"], ".", ms=2, alpha=0.4)
        t = np.geomspace(d["texp"].min(), d["texp"].max(), 50)
        ax.plot(t, np.median(d["depth"]) + 1.25 * np.log10(t / np.median(d["texp"])), color="C1",
                label=r"depth $\propto 1.25\,\log_{10} T$")
        ax.set_xscale("log")
        ticks = [v for v in (100, 150, 200, 300, 500, 700, 1000, 1500) if d["texp"].min() <= v <= d["texp"].max()]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("total exposure time per pixel [s]")
        ax.set_ylabel(f"DR6 5σ GAaP depth, {band} [AB mag]")
        ax.set_title(f"CFIS {band}: depth against exposure time")
        ax.legend(loc="lower right")
    fig.savefig("docs/figures/skymaps_unions.png")


if __name__ == "__main__":
    main()
