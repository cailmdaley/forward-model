"""Is the noise in our coadd cells correlated the way metadetect's correction noise assumes?

metadetect corrects with pizza-cutter's noise cutouts: white noise drawn from each SE weight map and
coadded exactly like the image. If the real sky noise in the image cutout is correlated differently, or
has a different amplitude, the correction misses, and the selection response at the S/N and size cuts
moves (the looser-cuts catalogue thread's leading candidate for our 4% response deficit, 7 Dec).

Per cell, on sky pixels (bmask 0, weight > 0, away from S/N > 2 sources dilated by 3 px), for image
and noise alike: variance x weight, and the autocorrelation at lags (dy, dx).
usage: python coadd_noise_corr.py MEDS_DIR [NPROC]  -> MEDS_DIR/coadd_noise_corr.json
"""
import glob
import json
import sys
from multiprocessing import Pool

import meds
import numpy as np
from scipy.ndimage import binary_dilation

LAGS = [(0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (0, 5)]


def rho(a, good, dy, dx):
    ny, nx = a.shape
    x, y = a[:ny - dy, :nx - dx], a[dy:, dx:]
    ok = good[:ny - dy, :nx - dx] & good[dy:, dx:]
    return float(np.mean(x[ok] * y[ok]) / np.mean(a[good] ** 2))


def one(args):
    path, lo, hi = args
    m = meds.MEDS(path)
    rows = []
    for i in range(lo, hi):
        if m["ncutout"][i] < 1:
            continue
        im, w, nz, bm = (m.get_cutout(i, 0, type=t) for t in ("image", "weight", "noise", "bmask"))
        good = (bm == 0) & (w > 0)
        if good.mean() < 0.5:
            continue
        src = binary_dilation(np.where(good, im * np.sqrt(np.where(good, w, 0)), 0) > 2, iterations=3)
        sky = good & ~src
        if sky.sum() < 5000:
            continue
        r = dict(slice=int(i), sky_frac=float(sky.mean()))
        for name, a in (("image", im), ("noise", nz)):
            a = np.where(sky, a - np.median(a[sky]), 0)
            r[f"{name}_var_w"] = float(np.median((a[sky] ** 2) * w[sky]))
            for dy, dx in LAGS:
                r[f"{name}_rho_{dy}{dx}"] = rho(a, sky, dy, dx)
        rows.append(r)
    return rows


def main():
    d = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = {}
    for path in sorted(glob.glob(f"{d}/*_meds-pizza-slices.fits.fz")):
        band = path.split("_")[-2]
        m = meds.MEDS(path)
        filled = np.flatnonzero(m["ncutout"] > 0)
        lo, hi = int(filled.min()), int(filled.max()) + 1
        chunks = [(path, a, min(a + 50, hi)) for a in range(lo, hi, 50)]
        with Pool(nproc) as p:
            rows = [r for part in p.map(one, chunks) for r in part]
        s = {"n_cells": len(rows)}
        for k in rows[0]:
            if k.startswith(("image_", "noise_")):
                v = np.array([r[k] for r in rows])
                s[k] = [float(np.median(v)), float(np.std(v) / np.sqrt(len(v)))]
        s["var_ratio_image_over_noise"] = float(np.median([r["image_var_w"] / r["noise_var_w"] for r in rows]))
        out[band] = s
        print(band, json.dumps({k: (round(v[0], 4) if isinstance(v, list) else v) for k, v in s.items()}), flush=True)
    json.dump(out, open(f"{d}/coadd_noise_corr.json", "w"), indent=1)


if __name__ == "__main__":
    main()
