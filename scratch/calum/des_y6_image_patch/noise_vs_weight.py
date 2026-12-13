"""Does the weight map tell the truth about the pixel noise?

Our S/N is 1-2% below DES's in i and z with more epochs than DES. One candidate is that CP's weight maps
claim a larger sigma than the pixels have (on DES's public CCD, CP weights are 15.49x DES's against 15.95
from the flux ratio: CP sigma 1.5% larger). metadetect's S/N, and the coadd weighting, take sigma from
the weights, so a weight that overstates sigma lowers our S/N without lowering the depth.

Statistic, per CCD: on sky pixels (unmasked, w > 0, away from sources), the difference of neighbouring
pixels divided by sqrt(1/w1 + 1/w2) has unit width if the weights are right. q = 1.4826 MAD of that.
q < 1 means the weight overstates sigma. Lags 1 and 4 along x, to see pixel-to-pixel correlation.

  python noise_vs_weight.py ref                 # DES Final Cut vs CP on exposure 572501 CCD 1
  python noise_vs_weight.py tile TILE [NPROC]   # every SE file of the tile -> data/TILE/qa/noise_vs_weight.json
"""
import glob
import json
import os
import re
import sys

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation

HERE = os.path.dirname(os.path.abspath(__file__))


def q_stat(img, wgt, good, lag):
    """1.4826 MAD of lag-differences normalised by the weights, on pairs where both pixels are good."""
    a, b = img[:, :-lag], img[:, lag:]
    wa, wb = wgt[:, :-lag], wgt[:, lag:]
    ok = good[:, :-lag] & good[:, lag:]
    z = (a[ok] - b[ok]) / np.sqrt(1 / wa[ok] + 1 / wb[ok])
    z = z - np.median(z)
    return float(1.4826 * np.median(np.abs(z))), int(ok.sum())


def sky_pixels(img_minus_bkg, wgt, msk):
    good = (msk == 0) & (wgt > 0) & np.isfinite(img_minus_bkg)
    snr = np.where(good, img_minus_bkg * np.sqrt(np.where(good, wgt, 0)), 0)
    src = binary_dilation(snr > 2.0, iterations=3)
    return good & ~src


def stats(img_minus_bkg, wgt, msk):
    good = sky_pixels(img_minus_bkg, wgt, msk)
    q1, n1 = q_stat(img_minus_bkg, wgt, good, 1)
    q4, n4 = q_stat(img_minus_bkg, wgt, good, 4)
    return dict(q_lag1=q1, q_lag4=q4, npair=n1, sky_frac=float(good.mean()),
                wgt_median=float(np.median(wgt[good])))


def ref():
    sys.path.insert(0, HERE)
    import compare_desdm_cp as c
    with fits.open(c.DES_IM) as f:
        sci, msk, wgt = (f[e].data.astype(float) for e in ("sci", "msk", "wgt"))
    with fits.open(c.DES_BKG) as f:
        bkg = f[1].data.astype(float)
    cp = {k: f"{HERE}/ref/c4d_160909_015537_{k}_z_ls9.fits.fz" for k in ("ooi", "oow", "ood")}
    with fits.open(cp["ooi"]) as fi, fits.open(cp["oow"]) as fw, fits.open(cp["ood"]) as fd:
        ext = next(h.name for h in fi[1:] if h.header.get("CCDNUM") == 1)
        cim, cwt, cdq = (fi[ext].data.astype(float), fw[ext].data.astype(float), fd[ext].data)
    from sep import Background
    cbkg = Background(cim.astype("f4"), mask=(cdq != 0) | (cwt <= 0), bw=256, bh=256, fw=3, fh=3).back()
    # CP pixel (x, y) is DES pixel (x+1, y+1); use pixels good in both so the two see the same sky.
    sci, msk, wgt, bkg = (a[1:-1, 1:-1] for a in (sci, msk, wgt, bkg))
    both = (msk == 0) & (cdq == 0)
    des_sky = sky_pixels(sci - bkg, wgt, np.where(both, 0, 1))
    cp_sky = sky_pixels(cim - cbkg, cwt, np.where(both, 0, 1))
    common = np.where(des_sky & cp_sky, 0, 1)
    out = {"des_finalcut": stats(sci - bkg, wgt, common), "cp_ls9": stats(cim - cbkg, cwt, common)}
    out["cp_over_des_q_lag1"] = out["cp_ls9"]["q_lag1"] / out["des_finalcut"]["q_lag1"]
    print(json.dumps(out, indent=1))
    with open(f"{HERE}/ref/noise_vs_weight_572501_c01.json", "w") as f:
        json.dump(out, f, indent=1)


def one_se(path):
    m = re.search(r"D(\d+)_(\w)_c(\d+)_cp", os.path.basename(path))
    with fits.open(path) as f:
        sci, msk, wgt, bkg = (f[e].data.astype(float) for e in ("sci", "msk", "wgt", "bkg"))
    return dict(expnum=int(m[1]), band=m[2], ccd=int(m[3]), **stats(sci - bkg, wgt, msk))


def tile(name, nproc):
    from multiprocessing import Pool
    files = sorted(glob.glob(f"{HERE}/data/{name}/se/D*_cp.fits"))
    with Pool(nproc) as p:
        rows = p.map(one_se, files, chunksize=4)
    out = {"rows": rows, "by_band": {}}
    for band in sorted({r["band"] for r in rows}):
        q = np.array([r["q_lag1"] for r in rows if r["band"] == band])
        q4 = np.array([r["q_lag4"] for r in rows if r["band"] == band])
        out["by_band"][band] = dict(n=len(q), q_lag1_median=float(np.median(q)), q_lag4_median=float(np.median(q4)),
                                    q_lag1_p05_p95=[float(np.percentile(q, 5)), float(np.percentile(q, 95))])
    print(json.dumps(out["by_band"], indent=1))
    os.makedirs(f"{HERE}/data/{name}/qa", exist_ok=True)
    with open(f"{HERE}/data/{name}/qa/noise_vs_weight.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref()
    else:
        tile(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
