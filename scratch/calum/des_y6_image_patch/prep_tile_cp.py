"""Turn the Community Pipeline (CP) exposures fetched for one DES tile into the inputs pizza-cutter reads.

pizza-cutter was written for DESDM's Final Cut layout: one file per CCD with SCI/MSK/WGT
extensions on a 4096x2048 grid, DES mask bits, a background image, a SCAMP .head file,
a per-CCD zero point, a Gaia star file and a coadd tile WCS. This writes that layout from CP files:

- CP trims one pixel from every edge (4094x2046). We pad back to 4096x2048, flag the pad
  EDGE, and shift CRPIX by one, so DES pixel conventions (tape bumps, position_offset=1) hold.
  Checked on exposure 572501 CCD 1: CP pixel (x, y) = DES pixel (x+1, y+1) to 0.035 px rms.
- CP data-quality codes become DES bits, following legacypipe's remap of the same codes:
  1, 2, 6 bad pixel -> BPM; 3 saturated -> SATURATE; 4 bleed -> TRAIL; 5 cosmic ray -> CRAY;
  7, 8 transient/streak -> STREAK.
- CP ls9 images carry no zero point. Each CCD's is measured from DES's own PSF stars on that
  CCD (public Piff star file: EXPNUM, CCDNUM, X, Y and the star's DES magnitude), with a
  large aperture: magzp = median(mag + 2.5 log10 flux). CCDs with fewer than 5 stars take
  the exposure's median.
- CP ooi pixels are ADU and keep the sky (median 1398 ADU on 572501 CCD 1, equal to the
  primary's SKYSUB). The BKG extension is a sep background (256-pixel mesh, masked pixels
  excluded) that pizza-cutter subtracts; DES instead removes a focal-plane PCA sky and then a
  residual background, so this is one of the reduction differences the gate measures.
- Scale check on 572501 CCD 1: CP/DES bright-pixel ratio 0.25042 (0.1% scatter), so the CP
  zero point there is 31.2694 + 2.5 log10(0.25042) = 29.767; CP weights are 15.49x DES's
  against 15.95 expected from that ratio (CP sigma 1.5% larger).
- The coadd WCS comes from the header of DES DR2's public coadd of the tile; the pixels are
  not needed, so a zero image with that header stands in.
- WCS: pizza-cutter is run with single_epoch.wcs_type=image (the CP header TPV, Gaia-tied in
  ls9); the .head file carries the same WCS because pizza-cutter loads it regardless.
- Piff: not run here. piff_path is left empty and piff_info carries the star count and FWHM;
  run_piff_tile.py fills both.

usage: python prep_tile_cp.py TILE [--bands r,i,z]
writes data/TILE/se/D<expnum>_<band>_c<ccd>_cp.fits (SCI, MSK, WGT, BKG), TILE_..._scamp.ohead files,
data/TILE/info/TILE_<band>_info.yaml, data/TILE/info/TILE_coadd_wcs.fits, data/TILE/info/TILE_gaia.fits
"""
import argparse
import io
import json
import os
import re
import sys

import fitsio
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import requests
import sep
import yaml
from astropy.io import fits
from astropy.wcs import WCS
from astropy.utils.exceptions import AstropyWarning
import warnings
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

# CP headers carry a non-standard provenance card on every CCD; astropy warns on each
warnings.simplefilter("ignore", AstropyWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
MAGZP_REF = 30.0
DES_SHAPE = (4096, 2048)
# CP ood code -> DES bit
CP_TO_DES = {1: 1, 2: 1, 6: 1, 3: 2, 4: 64, 5: 16, 7: 1024, 8: 1024}
EDGE = 512
DR2_TILES = "https://desdr-server.ncsa.illinois.edu/despublic/dr2_tiles/{t}/"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_REGION = os.path.join(HERE, "patch", "gaia_dr2_G19_region.fits")  # RA 28.5-44.5, Dec -9.5-0.5
STAR_MAG = {"g": "G_MAG", "r": "R_MAG", "i": "I_MAG", "z": "Z_MAG"}


def fits_headers(url, nhdu=2, chunk=1 << 16):
    """Read the first nhdu headers of a remote FITS file without fetching its data."""
    buf = b""
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        it = r.iter_content(chunk)
        hdrs, pos = [], 0
        while len(hdrs) < nhdu:
            while True:
                end = buf.find(b"END" + b" " * 77, pos)
                if end >= 0 and (end - pos) % 80 == 0:
                    break
                buf += next(it)
            hlen = (end + 80 - pos + 2879) // 2880 * 2880
            h = fits.Header.fromstring(buf[pos:pos + hlen].decode("ascii"))
            hdrs.append(h)
            ndata = 0
            if h.get("NAXIS", 0) > 0:
                ndata = abs(h["BITPIX"]) // 8 * int(np.prod([h[f"NAXIS{i}"] for i in range(1, h["NAXIS"] + 1)]))
                ndata += h.get("PCOUNT", 0)
            pos += hlen + (ndata + 2879) // 2880 * 2880
            if len(hdrs) < nhdu:
                while len(buf) < pos:
                    buf += next(it)
    return hdrs


def write_coadd_wcs(tile, band, path):
    """A zero image carrying the DR2 coadd header: pizza-cutter needs the tile's WCS and shape only."""
    # the processing request number in the file name differs from tile to tile: read it off the listing
    url = DR2_TILES.format(t=tile)
    listing = requests.get(url, timeout=120).text
    name = re.search(rf'href="({tile}_r\d+p\d+_{band}\.fits\.fz)"', listing).group(1)
    h = fits_headers(url + name)[1]
    keep = {k: h[k] for k in h if re.match(r"(CTYPE|CRPIX|CRVAL|CD\d_|CUNIT|PV\d_|EQUINOX|RADESYS|LONPOLE|LATPOLE)", k)}
    ny, nx = h["ZNAXIS2"], h["ZNAXIS1"]
    hdr = fitsio.FITSHDR([{"name": k, "value": v} for k, v in keep.items()])
    if os.path.exists(path):
        os.remove(path)
    fitsio.write(path, np.zeros((ny, nx), dtype="i2"), header=hdr, extname="sci", compress="RICE")
    return (ny, nx), WCS(fits.Header(keep))


def tile_corners(wcs, shape, pad=0.05):
    ny, nx = shape
    ra, dec = wcs.all_pix2world([0, nx, nx, 0], [0, 0, ny, ny], 0)
    return ra.min() - pad, ra.max() + pad, dec.min() - pad, dec.max() + pad


def write_gaia(box, path):
    """Gaia DR2, as DES used for its star masks (G < 18 is all the mask uses; keep to 19)."""
    if os.path.exists(path):
        return
    if os.path.exists(GAIA_REGION):
        # The patch's tiles cut from one region file: 197 queries to ESA's TAP failed with 503s.
        a = fitsio.read(GAIA_REGION)
        a = a[(a["ra"] >= box[0]) & (a["ra"] <= box[1]) & (a["dec"] >= box[2]) & (a["dec"] <= box[3])]
        fitsio.write(path, a, clobber=True)
        print(f"gaia: {len(a)} stars G<19, from {GAIA_REGION}", flush=True)
        return
    q = (f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr2.gaia_source WHERE ra BETWEEN {box[0]} AND {box[1]} "
         f"AND dec BETWEEN {box[2]} AND {box[3]} AND phot_g_mean_mag < 19")
    r = requests.post(GAIA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=600)
    r.raise_for_status()
    a = np.genfromtxt(io.StringIO(r.text), delimiter=",", names=True)
    assert len(a) < 50000, "Gaia sync TAP truncates at 50,000 rows"
    out = np.zeros(len(a), dtype=[("ra", "f8"), ("dec", "f8"), ("phot_g_mean_mag", "f4")])
    for k in out.dtype.names:
        out[k] = a[k]
    fitsio.write(path, out, clobber=True)
    print(f"gaia: {len(out)} stars G<19", flush=True)


def load_des_stars(box, band):
    f = ((pc.field("RA") >= box[0]) & (pc.field("RA") <= box[1]) &
         (pc.field("DEC") >= box[2]) & (pc.field("DEC") <= box[3]))
    t = ds.dataset([f"{HERE}/des_public/region/piff_train.parquet",
                    f"{HERE}/des_public/region/piff_reserve.parquet"]).to_table(
        columns=["RA", "DEC", "X", "Y", "EXPNUM", "CCDNUM", "BAND", STAR_MAG[band]], filter=f).to_pandas()
    t["BAND"] = t["BAND"].astype(str).str.strip()
    t = t[t.BAND == band]
    return {k: g for k, g in t.groupby(["EXPNUM", "CCDNUM"])}


def ccd_zeropoint(img, msk, wgt, stars, wcs, magcol, fwhm_pix):
    """Median of mag + 2.5 log10(aperture flux) over DES's PSF stars on this CCD.

    Positions come from the stars' RA/Dec through the CP WCS (not DES's X, Y, which are in
    DES's own astrometric solution). Aperture radius 3 FWHM, at least 10 pixels.
    """
    if stars is None or len(stars) == 0:
        return np.nan, 0
    x, y = wcs.all_world2pix(stars.RA.values, stars.DEC.values, 0)
    r = max(10.0, 3.0 * fwhm_pix)
    ok = (x > r + 2) & (x < img.shape[1] - r - 2) & (y > r + 2) & (y < img.shape[0] - r - 2)
    x, y, mag = x[ok], y[ok], stars[magcol].values[ok]
    if len(x) == 0:
        return np.nan, 0
    err = np.where(wgt > 0, 1 / np.sqrt(np.maximum(wgt, 1e-30)), 0)
    flux, ferr, flag = sep.sum_circle(img, x, y, r, err=err, mask=msk != 0, gain=None)
    good = (flag == 0) & (flux > 0) & (flux / np.maximum(ferr, 1e-30) > 50) & np.isfinite(mag) & (mag > 0) & (mag < 30)
    if good.sum() == 0:
        return np.nan, 0
    zp = mag[good] + 2.5 * np.log10(flux[good])
    return float(np.median(zp)), int(good.sum())


def ccd_overlaps(wcs, box):
    ny, nx = 4094, 2046
    ra, dec = wcs.all_pix2world([0, nx, nx, 0, nx / 2], [0, 0, ny, ny, ny / 2], 0)
    return not (ra.max() < box[0] or ra.min() > box[1] or dec.max() < box[2] or dec.min() > box[3])


def pad(a, fill):
    out = np.full(DES_SHAPE, fill, dtype=a.dtype)
    out[1:-1, 1:-1] = a
    return out


def des_mask(dq):
    m = np.zeros(dq.shape, dtype="i4")
    for code, bit in CP_TO_DES.items():
        m[dq == code] |= bit
    unknown = (dq != 0) & ~np.isin(dq, list(CP_TO_DES))
    m[unknown] |= 1
    return m, int(unknown.sum())


def scamp_head(hdr):
    keys = [k for k in hdr if re.match(r"(CTYPE|CRPIX|CRVAL|CD\d_|CUNIT|PV\d_|EQUINOX|RADESYS|WCSDIM)", k)]
    lines = [fits.Card(k, hdr[k]).image for k in keys] + ["END".ljust(80)]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("--bands", default="r,i,z")
    a = ap.parse_args()

    D = f"{DATA}/{a.tile}"
    se_dir, info_dir = f"{D}/se", f"{D}/info"
    os.makedirs(se_dir, exist_ok=True)
    os.makedirs(info_dir, exist_ok=True)
    sel = json.load(open(f"{D}/selected.json"))
    by_stamp = {}
    for r in sel:
        stamp = re.sub(r"_o\w{2}_", "_", os.path.basename(r["archive_filename"]))
        e = by_stamp.setdefault(stamp, {"band": r["band"], "expnum": r["expnum"]})
        e[r["prod_type"]] = os.path.join(D, os.path.basename(r["archive_filename"]))
    by_exp = {}
    for e in by_stamp.values():
        if e["expnum"] is None and os.path.exists(e.get("image", "")):
            e["expnum"] = int(fitsio.read_header(e["image"], ext=0)["EXPNUM"])
        if e["expnum"] is not None:
            by_exp[(e["band"], int(e["expnum"]))] = e

    shape, cwcs = write_coadd_wcs(a.tile, "r", f"{info_dir}/{a.tile}_coadd_wcs.fits")
    box = tile_corners(cwcs, shape)
    print("tile box (with 0.05 deg pad)", box, flush=True)
    write_gaia(box, f"{info_dir}/{a.tile}_gaia.fits")
    # geometry of the unique region, from DES's own objects on this tile (pizza-cutter-metadetect cuts to it)
    ivd = json.load(open(f"{D}/inputs_vs_des.json"))
    unique = ivd["box"]
    # DES's own input list: the (band, expnum, ccd) of every CCD epoch with a Y6 PSF star on the
    # tile. CP exposures DES left out (its exposure QA) are dropped; DES ones CP lacks are logged.
    des_ccds = {(r["BAND"], int(r["EXPNUM"]), int(r["CCDNUM"])) for r in ivd["des_inputs"]}
    written = set()

    ledger, skipped = [], []
    for band in a.bands.split(","):
        stars = load_des_stars(box, band)
        src = []
        for (b, expnum), files in sorted(by_exp.items()):
            if b != band:
                continue
            if not all(os.path.exists(files.get(p, "")) for p in ("image", "wtmap", "dqmask")):
                print(f"SKIP {expnum} {band}: files missing (see failed.json)", flush=True)
                skipped.append([band, int(expnum)])
                continue
            fi, fw, fd = (fits.open(files[p]) for p in ("image", "wtmap", "dqmask"))
            exp_rows = []
            for hdu in fi[1:]:
                h = hdu.header
                ccd = int(h["CCDNUM"])
                w = WCS(h)
                if (band, int(expnum), ccd) not in des_ccds or not ccd_overlaps(w, box):
                    continue
                img = hdu.data.astype("f4")
                wgt = fw[h["EXTNAME"]].data.astype("f4")
                dq = fd[h["EXTNAME"]].data
                msk, n_unknown = des_mask(dq)
                fwhm = float(h.get("FWHM", 4.0))
                bkg = sep.Background(img, mask=(msk != 0) | (wgt <= 0), bw=256, bh=256, fw=3, fh=3).back().astype("f4")
                # CP leaves the sky in (~1400 ADU/pixel): measure stars on the background-subtracted image
                zp, nzp = ccd_zeropoint(img - bkg, msk, wgt, stars.get((expnum, ccd)), w, STAR_MAG[band], fwhm)
                exp_rows.append(dict(ccd=ccd, hdr=h, img=img, wgt=wgt, msk=msk, bkg=bkg,
                                     zp=zp, nzp=nzp, fwhm=fwhm, n_unknown=n_unknown))
            for f in (fi, fw, fd):
                f.close()
            if not exp_rows:
                continue
            zps = [r["zp"] for r in exp_rows if r["nzp"] >= 5]
            exp_zp = float(np.median(zps)) if zps else np.nan
            for r in exp_rows:
                zp = r["zp"] if r["nzp"] >= 5 else exp_zp
                stem = f"D{expnum:08d}_{band}_c{r['ccd']:02d}_cp"
                path = f"{se_dir}/{stem}.fits"
                hdr = fitsio.FITSHDR([{"name": k, "value": r["hdr"][k]} for k in r["hdr"]
                                      if re.match(r"(CTYPE|CRVAL|CD\d_|CUNIT|PV\d_|EQUINOX|RADESYS|CCDNUM|DETPOS|FWHM|SATURAT|GAIN)", k)])
                for k in ("CRPIX1", "CRPIX2"):
                    hdr[k] = r["hdr"][k] + 1  # padding shifts every pixel by one
                if np.isfinite(zp):
                    hdr["MAGZP"] = zp
                hdr["CPSRC"] = os.path.basename(files["image"])
                m = pad(r["msk"], EDGE)
                if os.path.exists(path):
                    os.remove(path)
                with fitsio.FITS(path, "rw", clobber=True) as f:
                    f.write(pad(r["img"], 0), header=hdr, extname="sci", compress="RICE", qlevel=16,
                            qmethod="SUBTRACTIVE_DITHER_2")
                    f.write(m, header=hdr, extname="msk", compress="RICE")
                    f.write(pad(r["wgt"], 0), header=hdr, extname="wgt", compress="RICE", qlevel=16,
                            qmethod="SUBTRACTIVE_DITHER_2")
                    f.write(pad(r["bkg"], 0), extname="bkg", compress="RICE", qlevel=16,
                            qmethod="SUBTRACTIVE_DITHER_2")
                hd = fits.Header({k: hdr[k] for k in hdr.keys()})
                # pizza-cutter's check_info wants DES's names: TILE..._<band>_c<ccd>_scamp.ohead
                head = f"{se_dir}/{a.tile}_{stem.replace('_cp', '')}_scamp.ohead"
                with open(head, "w") as f:
                    f.write(scamp_head(hd))
                ok = np.isfinite(zp)
                src.append(dict(
                    band=band, expnum=int(expnum), ccdnum=r["ccd"], tilename=a.tile,
                    filename=os.path.basename(path), path=se_dir,
                    image_path=path, image_ext="sci", weight_path=path, weight_ext="wgt",
                    bmask_path=path, bmask_ext="msk", bkg_path=path, bkg_ext="bkg",
                    head_path=head, psfex_path=None, piff_path=None,
                    image_shape=list(DES_SHAPE), position_offset=1,
                    magzp=float(zp) if ok else 0.0, scale=float(10 ** (0.4 * (MAGZP_REF - zp))) if ok else 0.0,
                    # image_flags 1: no zero point; pizza-cutter drops any nonzero
                    image_flags=0 if ok else 1,
                    piff_info=dict(expnum=int(expnum), ccdnum=r["ccd"], desdm_flags=0, nstar=0,
                                   fwhm_cen=r["fwhm"] * 0.263, star_t_mean=np.nan, star_t_std=np.nan,
                                   exp_star_t_mean=np.nan, exp_star_t_std=np.nan),
                ))
                written.add((band, int(expnum), r["ccd"]))
                ledger.append(dict(band=band, expnum=int(expnum), ccd=r["ccd"], zp=zp, nzp=r["nzp"],
                                   exp_zp=exp_zp, fwhm_pix=r["fwhm"], n_unknown_dq=r["n_unknown"]))
            print(f"{band} {expnum}: {len(exp_rows)} CCDs, exposure zp {exp_zp:.3f} from {len(zps)} CCDs, "
                  f"CCD scatter {np.std(zps) if len(zps) > 1 else np.nan:.3f}", flush=True)

        # check_info wants the coadd path to end _<band>.fits; all bands share one WCS file
        coadd = f"{a.tile}_coadd_{band}.fits"
        if not os.path.lexists(f"{info_dir}/{coadd}"):
            os.symlink(f"{a.tile}_coadd_wcs.fits", f"{info_dir}/{coadd}")
        info = dict(
            tilename=a.tile, band=band, path=info_dir, filename=coadd,
            image_path=f"{info_dir}/{coadd}", image_ext="sci",
            image_shape=list(shape), position_offset=1, magzp=MAGZP_REF, scale=1.0, image_flags=0,
            gaia_stars_file=f"{info_dir}/{a.tile}_gaia.fits",
            crossra0="N", uramin=unique[0], uramax=unique[1], udecmin=unique[2], udecmax=unique[3],
            src_info=src,
        )
        with open(f"{info_dir}/{a.tile}_{band}_info.yaml", "w") as f:
            yaml.safe_dump(info, f, sort_keys=False)
        print(f"{band}: {len(src)} CCD epochs written", flush=True)

    missing = sorted(k for k in des_ccds - written if k[0] in a.bands.split(","))
    print(f"DES CCD epochs without a CP counterpart: {len(missing)} of {len(des_ccds)}: {missing}", flush=True)
    # one call preps some bands; keep the other bands' rows
    bands = set(a.bands.split(","))
    prev = json.load(open(f"{D}/prep_ledger.json")) if os.path.exists(f"{D}/prep_ledger.json") else {}
    keep = lambda rows, b: [r for r in prev.get(rows, []) if b(r) not in bands]
    out = {"ccds": keep("ccds", lambda r: r["band"]) + ledger,
           "des_ccds_missing": keep("des_ccds_missing", lambda r: r[0]) + [list(m) for m in missing],
           "exposures_skipped": keep("exposures_skipped", lambda r: r[0]) + skipped}
    json.dump(out, open(f"{D}/prep_ledger.json", "w"), indent=1, default=float)
    if skipped:
        print(f"WARNING: {len(skipped)} selected exposures skipped for missing files: {skipped}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
