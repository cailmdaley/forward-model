"""Fit a Y6-style Piff PSF model to every CCD epoch of one tile and record the QA pizza-cutter cuts on.

DES's Y6 Piff models are not public; their star selection is (the public Piff star file
lists each PSF star's exposure, CCD, position and DES magnitudes, split into train and
reserve). The public train table is truncated, so a CCD takes every DES PSF star of its
band that falls on it from any exposure (band_stars), and Piff holds out its own 20%, the
fraction DES reserved (49 of 244 in the test model). DES's model
settings are read from the one public
Y6 model file (des-test-data, 572501 z CCD 1, read with piff.read): PixelGrid 17x17 at 0.30"
with Lanczos(3), BasisPolynomial in (u, v, colour) of orders (3, 3, 1), Chisq outliers at
prob 6.33e-5 with at most 1% removed, chisq_thresh 0.1, max_iter 30, 32-pixel stamps.
The colour is g-i for g, r, i and i-z for z, the keys pizza-cutter's v15 psf_kwargs evaluate.
That test model (campaign r5473) is keyed on GI_COLOR even in z; we follow the v15 config,
written for the later Y6A2_PIFF_V3 campaign.

usage: python run_piff_tile.py TILE BAND [--ntasks N --task K] [--qa-only]
reads data/TILE/info/TILE_BAND_info.yaml; writes data/TILE/piff/*.fits and
data/TILE/info/TILE_BAND_piff_KKK.yaml (piff_path and piff_info per CCD epoch), which
merge_piff_info.py folds into the info yaml
"""
import argparse
import os
import sys
import tempfile

import fitsio
import galsim
import numpy as np
import piff
import pyarrow.dataset as ds
import yaml
from astropy.io.fits import Header
from astropy.wcs import WCS
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

HERE = os.path.dirname(os.path.abspath(__file__))
COLOR = {"g": ("GI_COLOR", "G_MAG", "I_MAG"), "r": ("GI_COLOR", "G_MAG", "I_MAG"),
         "i": ("GI_COLOR", "G_MAG", "I_MAG"), "z": ("IZ_COLOR", "I_MAG", "Z_MAG")}


def psf_config(colkey):
    return {
        "type": "Simple",
        "model": {"type": "PixelGrid", "scale": 0.30, "size": 17},
        "interp": {"type": "BasisPolynomial", "order": [3, 3, 1], "keys": ["u", "v", colkey], "solver": "scipy"},
        "outliers": {"type": "Chisq", "prob": 6.334248366623993e-05, "max_remove": 0.01},
        "chisq_thresh": 0.1,
        "max_iter": 30,
    }


_UNION = {}


def fits_header(h):
    return Header.fromstring("".join(r["card_string"].ljust(80) for r in h.records()))


def band_stars(band, c1, c2):
    """DES's PSF stars in one band, one row per object, over every exposure in the public file.

    The public train table is cut to the reserve table's length (both nrows 109,789,926), which
    leaves train stars on only 26% of CCD epochs; elsewhere a CCD has its ~15 reserve stars,
    under v15's min_nstar of 30. A star DES chose on one exposure is in general a PSF star on
    the others, so each CCD takes every star of the union that falls on it: 90-135 per CCD,
    containing 99-100% of the CCD's own public stars.
    """
    if band not in _UNION:
        t = ds.dataset([f"{HERE}/des_public/region/piff_train.parquet",
                        f"{HERE}/des_public/region/piff_reserve.parquet"]).to_table(
            columns=["RA", "DEC", "BAND", "COADD_OBJECT_ID", c1, c2]).to_pandas()
        t = t[t.BAND.astype(str).str.strip() == band]
        t["col"] = t[c1] - t[c2]
        t = t[np.isfinite(t.col) & (np.abs(t.col) < 10)]
        _UNION[band] = t.groupby("COADD_OBJECT_ID")[["RA", "DEC", "col"]].mean()
    return _UNION[band]


def des_stars(src, colkey, c1, c2, hdr, msk):
    """The union stars on this CCD whose core (4 px) has no masked pixel, e.g. saturation."""
    u = band_stars(src["band"], c1, c2)
    w = WCS(hdr)
    ny, nx = msk.shape
    rc, dc = w.all_pix2world(nx / 2, ny / 2, 0)
    near = u[(np.abs(u.DEC - dc) < 0.25) & (np.abs((u.RA - rc) * np.cos(np.radians(dc))) < 0.25)]
    x, y = w.all_world2pix(near.RA.values, near.DEC.values, 0)
    ok = (x > 16) & (x < nx - 17) & (y > 16) & (y < ny - 17)
    ix, iy = np.round(x[ok]).astype(int), np.round(y[ok]).astype(int)
    clean = np.array([not msk[b - 4:b + 5, a - 4:a + 5].any() for a, b in zip(ix, iy)], dtype=bool)
    near = near[ok][clean]
    return near.RA.values, near.DEC.values, near.col.values


def fit_one(src, outdir, tmp, qa_only=False):
    colkey, c1, c2 = COLOR[src["band"]]
    stem = os.path.basename(src["image_path"]).replace(".fits", "")
    out = f"{outdir}/{stem}_piff-model.fits"
    with fitsio.FITS(src["image_path"]) as f:
        hdr = f["sci"].read_header()
        msk = f["msk"].read()
        ra, dec, col = des_stars(src, colkey, c1, c2, fits_header(hdr), msk)
        if len(ra) < 10:
            return out, None, f"only {len(ra)} DES PSF stars"
        if qa_only:
            return out, model_qa(piff.read(out), src, colkey, col), None
        im = f["sci"].read() - f["bkg"].read()
        wgt = f["wgt"].read()
    img = f"{tmp}/{stem}_in.fits"
    cat = f"{tmp}/{stem}_cat.fits"
    with fitsio.FITS(img, "rw", clobber=True) as f:
        f.write(im.astype("f4"), header=hdr)
        f.write(wgt.astype("f4"))
        f.write((msk != 0).astype("i2"))
    c = np.zeros(len(ra), dtype=[("ra", "f8"), ("dec", "f8"), (colkey, "f8")])
    c["ra"], c["dec"], c[colkey] = ra, dec, col
    fitsio.write(cat, c, clobber=True)

    config = {
        "input": {"image_file_name": img, "image_hdu": 0, "weight_hdu": 1, "badpix_hdu": 2,
                  "cat_file_name": cat, "ra_col": "ra", "dec_col": "dec", "ra_units": "deg", "dec_units": "deg",
                  "property_cols": [colkey], "stamp_size": 32,
                  "chipnum": int(src["ccdnum"])},  # pizza-cutter draws with chipnum=ccdnum
        "select": {"min_snr": 20, "hsm_size_reject": 4, "reserve_frac": 0.2, "seed": 1234},
        "psf": psf_config(colkey),
        "output": {"file_name": out},
        "verbose": 0,
    }
    piff.piffify(config)
    return out, model_qa(piff.read(out), src, colkey, col), None


def model_qa(psf, src, colkey, col):
    """The QA pizza-cutter's piff cuts read, from the model's HSM moments (DES's PIFF_HSM_MODEL_QA).

    The stars in a saved Piff file keep their positions and colours but not their pixels,
    so T is measured on the model drawn at each fitted star, in arcsec^2 through the local WCS.
    """
    stars = [s for s in psf.stars if not s.is_flagged and not s.is_reserve]
    T = []
    for s in stars:
        try:
            im = psf.draw(x=s.x, y=s.y, chipnum=int(src["ccdnum"]), **{colkey: s.data.properties[colkey]})
            T.append(2 * im.FindAdaptiveMom(use_sky_coords=True).moments_sigma ** 2)
        except galsim.GalSimError:
            pass
    nx, ny = 2048, 4096
    cimg = psf.draw(x=nx / 2, y=ny / 2, chipnum=int(src["ccdnum"]), **{colkey: float(np.median(col))})
    sig = cimg.FindAdaptiveMom(use_sky_coords=True).moments_sigma
    info = dict(expnum=int(src["expnum"]), ccdnum=int(src["ccdnum"]), desdm_flags=0, nstar=len(stars),
                fwhm_cen=float(2.3548 * sig), star_t_mean=float(np.mean(T)) if T else np.nan,
                star_t_std=float(np.std(T)) if T else np.nan)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("band")
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--qa-only", action="store_true", help="recompute QA from existing model files")
    a = ap.parse_args()
    D = f"{DATA}/{a.tile}"
    outdir = f"{D}/piff"
    os.makedirs(outdir, exist_ok=True)
    info = yaml.safe_load(open(f"{D}/info/{a.tile}_{a.band}_info.yaml"))
    srcs = info["src_info"][a.task::a.ntasks]
    res = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
        for s in srcs:
            try:
                out, pinfo, err = fit_one(s, outdir, tmp, a.qa_only)
            except Exception as e:  # one bad CCD must not stop the tile; it is flagged instead
                out, pinfo, err = None, None, repr(e)
            res[s["filename"]] = dict(piff_path=out if pinfo else None, piff_info=pinfo, error=err)
            print(s["filename"], pinfo if pinfo else err, flush=True)
    with open(f"{D}/info/{a.tile}_{a.band}_piff_{a.task:03d}.yaml", "w") as f:
        yaml.safe_dump(res, f)


if __name__ == "__main__":
    sys.exit(main())
