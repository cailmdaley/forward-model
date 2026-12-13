"""Check cell coadds against the MegaPipe tile coadd on the same pixels: registration, flux scale, noise, PSF.

For N cells spread over a tile:
* the sub-pixel offset between our cell and the MegaPipe coadd cut-out (phase cross-correlation, 1/50 px);
* the flux scale, as the robust slope of ours against MegaPipe on pixels above 5 sigma;
* our pixel noise (std of the coadd noise image) against the MAD of the blank-sky residual image - the noise image;
* the coadd PSF size and ellipticity (HSM adaptive moments) and the number of epochs.
Writes check.json and a figure of one cell: MegaPipe, ours, difference, PSF.

Usage: python check_cells.py TILE OUTDIR [--n 25]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402

import cellcoadd as cc  # noqa: E402


def main():
    import galsim
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.registration import phase_cross_correlation

    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("outdir")
    ap.add_argument("--n", type=int, default=25)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tile = cc.Tile(args.tile)
    ccds, _ = cc.load_ccds(tile, Path(tempfile.mkdtemp()))
    boxes = cc.ccd_boxes(tile, ccds)
    coadd = fits.getdata(cc.UNIONS / "tiles" / f"CFIS.{tile.name}.r.fits").astype(np.float64)
    n = tile.ncell
    rng = np.random.RandomState(2)
    picks = [(int(i), int(j)) for i, j in rng.randint(2, n - 2, (args.n, 2))]
    rows = []
    shown = False
    for i, j in picks:
        cell = cc.make_cell(tile, ccds, boxes, i, j, rng)
        if cell is None:
            rows.append(dict(i=i, j=j, ne=0))
            continue
        mp = coadd[cell.oy:cell.oy + cc.CELL, cell.ox:cell.ox + cc.CELL]
        mp = mp - np.median(mp)
        ours = cell.image.astype(np.float64)
        shift, _, _ = phase_cross_correlation(mp, ours, upsample_factor=50)
        s = cell.sigma
        hi = (ours > 5 * s) & (mp > 5 * np.std(mp[np.abs(mp) < 3 * np.std(mp)]))
        slope = float(np.median(mp[hi] / ours[hi])) if hi.sum() > 30 else np.nan
        resid = ours - cell.noise
        blank = np.abs(ours) < 2.5 * s
        p = galsim.Image(cell.psf, scale=tile.scale)
        m = galsim.hsm.FindAdaptiveMom(p, strict=False)
        fwhm = 2.3548 * m.moments_sigma * tile.scale
        rows.append(dict(i=i, j=j, ne=len(cell.epochs), dy=float(shift[0]), dx=float(shift[1]), flux_mp_over_ours=slope,
                         sigma_noise_image=s, sigma_data_mad=float(cc.mad_sigma(ours[blank])),
                         psf_fwhm=float(fwhm), psf_e1=float(m.observed_shape.e1), psf_e2=float(m.observed_shape.e2),
                         affine_res_max=float(max(e[4] for e in cell.epochs)),
                         masked_max=float(max(e[3] for e in cell.epochs))))
        if not shown and len(cell.epochs) >= 3:
            shown = True
            fig, ax = plt.subplots(1, 4, figsize=(12, 3.2))
            v = 5 * s
            for a, im, t in ((ax[0], mp, "MegaPipe coadd"), (ax[1], ours, f"cell coadd ({len(cell.epochs)} epochs)"),
                             (ax[2], mp / slope - ours if np.isfinite(slope) else mp - ours,
                              "MegaPipe/scale − cell")):
                a.imshow(im, origin="lower", cmap="gray_r", vmin=-v, vmax=4 * v)
                a.set_title(t, fontsize=9)
                a.set_xticks([])
                a.set_yticks([])
            for a in ax[:3]:
                a.add_patch(plt.Rectangle((cc.BUF, cc.BUF), cc.CENTRAL, cc.CENTRAL, fill=False, ec="#2a78d6", lw=1))
            ax[3].imshow(np.log10(np.clip(cell.psf, 1e-5, None)), origin="lower", cmap="viridis")
            ax[3].set_title(f"coadd PSF (log), FWHM {fwhm:.2f}″", fontsize=9)
            ax[3].set_xticks([])
            ax[3].set_yticks([])
            fig.tight_layout()
            fig.savefig(out / f"cell_{tile.name}.png")
            plt.close(fig)
    ok = [r for r in rows if r.get("ne", 0) > 0]
    summ = {k: [float(np.nanmedian([r[k] for r in ok])), float(np.nanstd([r[k] for r in ok]))]
            for k in ("dx", "dy", "flux_mp_over_ours", "psf_fwhm", "sigma_noise_image", "sigma_data_mad", "ne")}
    summ["n_cells"], summ["n_empty"] = len(rows), len(rows) - len(ok)
    (out / f"check_{tile.name}.json").write_text(json.dumps(dict(summary=summ, cells=rows), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
