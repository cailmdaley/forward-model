"""Compare DES's Final Cut reduction of one CCD with the Community Pipeline reduction of the same CCD.

The DES CCD is the public test file in beckermr/des-test-data (exposure 572501, z, CCD 1).
Writes ref/compare_572501_c01.json and prints headers that fix the adapter's layout.
"""
import json
import os
import sys

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_tile_cp import API, download, version_rank  # noqa: E402

D = "/project/6001537/cmurray/des_y6_redo/image_patch/ref"
T = f"{D}/des-test-data/DESDATA/des-pizza-slices-y6-test/DES2041-5248/sources-z"
DES_IM = f"{T}/OPS/finalcut/Y5A1/r3624/20160908/D00572501/p01/red/immask/D00572501_z_c01_r3624p01_immasked.fits.fz"
DES_BKG = f"{T}/OPS/finalcut/Y5A1/r3624/20160908/D00572501/p01/red/bkg/D00572501_z_c01_r3624p01_bkg.fits.fz"
PIFF = f"{T}/ACT/finalcut/Y6A2_PIFF/20160908-r5473/D00572501/p01/psf/D00572501_z_c01_r5473p01_piff-model.fits"
DES_MAGZP = 31.269437789916992
KEYS = ["CCDNUM", "DETPOS", "EXTNAME", "MAGZERO", "MAGZPT", "SKYSUB", "SKYLEVEL", "SKYBRITE", "SKYSIGMA",
        "SATURATE", "SATURATA", "SATURATB", "GAINA", "GAINB", "FWHM", "WCSDIM", "CTYPE1", "CTYPE2",
        "PV1_7", "PLVER", "PROCTYPE", "PRODTYPE", "BUNIT", "DESBLEED", "DESSKYSB", "PHOTFLAG", "NAXIS1", "NAXIS2"]


def show(tag, h):
    print(tag, {k: h.get(k) for k in KEYS if k in h}, flush=True)


def cp_files(expnum):
    body = {"outfields": ["md5sum", "archive_filename", "original_filename", "url", "filesize",
                          "prod_type", "exposure", "ifilter"],
            "search": [["instrument", "decam"], ["proposal", "2012B-0001"], ["proc_type", "instcal"],
                       ["original_filename", f"{expnum:08d}", "icontains"]]}
    rows = requests.post(f"{API}/adv_search/find/?rectype=file&limit=100", json=body, timeout=300).json()[1:]
    print("CP files for", expnum, [r["archive_filename"].split("/")[-1] for r in rows], flush=True)
    best = max((r for r in rows if r["prod_type"] == "image"), key=version_rank)
    stem = best["archive_filename"].split("/")[-1].replace("_ooi_", "_oo{}_")
    out = {}
    for r in rows:
        name = r["archive_filename"].split("/")[-1]
        for code, prod in (("i", "image"), ("w", "wtmap"), ("d", "dqmask")):
            if name == stem.format(code):
                out[prod] = download(r, D)[0]
    return out


def main():
    res = {}
    with fits.open(DES_IM) as f:
        print("DES HDUs", [(h.name, h.data.shape if h.data is not None else None) for h in f], flush=True)
        for h in f[1:]:
            show(f"DES {h.name}", h.header)
        sci = f["sci"].data.astype(float)
        msk = f["msk"].data.astype(np.int64)
        wgt = f["wgt"].data.astype(float)
        des_hdr = f["sci"].header
    with fits.open(DES_BKG) as f:
        print("DES bkg HDUs", [h.name for h in f], flush=True)
        bkg = f["sci"].data.astype(float)
    with fits.open(PIFF) as f:
        print("PIFF HDUs", [h.name for h in f], flush=True)
        for h in f:
            print("PIFF", h.name, {k: h.header[k] for k in list(h.header)[:40] if not k.startswith(("TTYPE", "TFORM", "NAXIS", "TUNIT"))}, flush=True)
    bits = {int(b): int(((msk & (1 << b)) != 0).sum()) for b in range(16) if ((msk & (1 << b)) != 0).any()}
    print("DES mask bit counts", bits, flush=True)
    good = msk == 0
    res["des"] = {"sci_median": float(np.median(sci[good])), "bkg_median": float(np.median(bkg)),
                  "wgt_median": float(np.median(wgt[good])), "mask_bits": bits, "magzp": DES_MAGZP,
                  "sci_minus_bkg_median": float(np.median((sci - bkg)[good]))}

    cp = cp_files(572501)
    with fits.open(cp["image"]) as fi, fits.open(cp["wtmap"]) as fw, fits.open(cp["dqmask"]) as fd:
        show("CP primary", fi[0].header)
        ext = next(h.name for h in fi[1:] if h.header.get("CCDNUM") == 1)
        show("CP image", fi[ext].header)
        show("CP wtmap", fw[ext].header)
        show("CP dqmask", fd[ext].header)
        cim = fi[ext].data.astype(float)
        cwt = fw[ext].data.astype(float)
        cdq = fd[ext].data
        cp_hdr = fi[ext].header
        cp_magzp = fi[0].header.get("MAGZERO", cp_hdr.get("MAGZERO"))
        print("CP primary, all keys", {k: fi[0].header[k] for k in fi[0].header
                                       if k not in ("COMMENT", "HISTORY", "")}, flush=True)
    print("CP dq values", dict(zip(*[x.tolist() for x in np.unique(cdq, return_counts=True)])), flush=True)
    print("shapes DES", sci.shape, "CP", cim.shape, flush=True)

    # astrometry: same pixel in both headers, offset on the sky
    wd, wc = WCS(des_hdr), WCS(cp_hdr)
    yy, xx = np.mgrid[100:sci.shape[0]:400, 100:sci.shape[1]:400]
    rd = wd.all_pix2world(xx.ravel(), yy.ravel(), 0)
    xc, yc = wc.all_world2pix(rd[0], rd[1], 0)
    dx, dy = xc - xx.ravel(), yc - yy.ravel()
    res["astrometry_pix_offset"] = {"dx_median": float(np.median(dx)), "dy_median": float(np.median(dy)),
                                    "dx_rms_after_median": float(np.std(dx - np.median(dx))),
                                    "dy_rms_after_median": float(np.std(dy - np.median(dy)))}
    print("astrometry", res["astrometry_pix_offset"], flush=True)

    # CP trims one pixel from every edge (4094x2046 against 4096x2048), and the astrometry
    # above puts CP pixel (x, y) on DES pixel (x+1, y+1): crop DES to CP's footprint.
    if cim.shape == (sci.shape[0] - 2, sci.shape[1] - 2):
        sci, bkg, msk, wgt = (a[1:-1, 1:-1] for a in (sci, bkg, msk, wgt))
        good = msk == 0
    if cim.shape == sci.shape:
        sig = np.sqrt(1 / np.median(wgt[good]))
        trials = {}
        for sx in range(-2, 3):
            for sy in range(-2, 3):
                cs = np.roll(np.roll(cim, -sy, 0), -sx, 1)
                both = good & (np.roll(np.roll(cdq, -sy, 0), -sx, 1) == 0)
                a = (sci - bkg)[both]
                b = cs[both] - np.median(cs[both])
                bright = a > 20 * sig
                r = b[bright] / a[bright]
                trials[(sx, sy)] = (float(np.median(r)), float(np.median(np.abs(r - np.median(r)))))
        (sx, sy), (ratio, mad) = min(trials.items(), key=lambda kv: kv[1][1])
        print("pixel shift trials (ratio, MAD)", trials, flush=True)
        cim_s = np.roll(np.roll(cim, -sy, 0), -sx, 1)
        cdq_s = np.roll(np.roll(cdq, -sy, 0), -sx, 1)
        both = good & (cdq_s == 0)
        res["pixels"] = {"best_pixel_shift": [sx, sy], "ratio_mad_at_best": mad,
                         "cp_median": float(np.median(cim_s[both])),
                         "flux_ratio_cp_over_des_bright": float(ratio),
                         "predicted_ratio_from_zeropoints": float(10 ** (0.4 * ((cp_magzp or np.nan) - DES_MAGZP))),
                         "cp_magzp": cp_magzp,
                         "mask_agree_frac": float(((msk == 0) == (cdq_s == 0)).mean()),
                         "des_masked_frac": float((msk != 0).mean()), "cp_masked_frac": float((cdq_s != 0).mean()),
                         "wgt_ratio_median": float(np.median(cwt[both] / wgt[both]))}
        print("pixels", res["pixels"], flush=True)
    json.dump(res, open(f"{D}/compare_572501_c01.json", "w"), indent=1)


if __name__ == "__main__":
    main()
