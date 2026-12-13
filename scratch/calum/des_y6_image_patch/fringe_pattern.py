"""Is there a fixed pixel-scale pattern shared by CP exposures of one CCD (fringe template or flat noise)?

For pairs of exposures of the same band on the same CCD, correlate the lag-1 x-differences of the sky
pixels (normalised by the weights). Independent noise gives 0; a shared template of variance fraction f
gives about f. r has no fringe correction in CP and is the control.
  python fringe_pattern.py TILE [NPAIR_PER_BAND]  -> data/TILE/qa/fringe_pattern.json
"""
import glob, itertools, json, os, re, sys
import numpy as np
from astropy.io import fits
from noise_vs_weight import sky_pixels

HERE = os.path.dirname(os.path.abspath(__file__))


def hp(path):
    with fits.open(path) as f:
        sci, msk, wgt, bkg = (f[e].data.astype(float) for e in ("sci", "msk", "wgt", "bkg"))
    d = sci - bkg
    good = sky_pixels(d, wgt, msk)
    z = (d[:, 1:] - d[:, :-1]) / np.sqrt(1 / np.where(wgt[:, 1:] > 0, wgt[:, 1:], 1) + 1 / np.where(wgt[:, :-1] > 0, wgt[:, :-1], 1))
    return z, good[:, 1:] & good[:, :-1]


def main(tile, npair):
    files = sorted(glob.glob(f"{HERE}/data/{tile}/se/D*_cp.fits"))
    by = {}
    for p in files:
        m = re.search(r"D(\d+)_(\w)_c(\d+)_cp", p)
        by.setdefault((m[2], int(m[3])), []).append(p)
    out = {}
    for band in "griz":
        rows = []
        for (b, ccd), ps in sorted(by.items(), key=lambda kv: -len(kv[1])):
            if b != band or len(ps) < 2:
                continue
            (z1, g1), (z2, g2) = hp(ps[0]), hp(ps[1])
            ok = g1 & g2
            a, c = z1[ok], z2[ok]
            # robust: clip at 4 sigma before correlating
            k = (np.abs(a) < 4) & (np.abs(c) < 4)
            rho = float(np.corrcoef(a[k], c[k])[0, 1])
            rows.append(dict(ccd=ccd, files=[os.path.basename(x) for x in ps[:2]], rho=rho, n=int(k.sum())))
            print(band, ccd, rows[-1]["files"], f"rho={rho:+.4f} n={k.sum()}", flush=True)
            if len(rows) >= npair:
                break
        out[band] = dict(rows=rows, rho_mean=float(np.mean([r["rho"] for r in rows])) if rows else None)
    with open(f"{HERE}/data/{tile}/qa/fringe_pattern.json", "w") as f:
        json.dump(out, f, indent=1)
    print({b: out[b]["rho_mean"] for b in out})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
