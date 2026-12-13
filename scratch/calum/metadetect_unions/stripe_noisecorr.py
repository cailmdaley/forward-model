"""Is the sky noise on the stripe CCDs correlated, anisotropically, in a way the white noise image cannot cancel?
For every exposure-CCD of a tile: blank-sky pixel autocorrelation at lags (dx,dy) = (1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),
normalised by the variance, and the noise anisotropy (c10-c01)/(c10+c01+2) and (c11-c1m1)/(...). Also per CCD quarter in x,
and the CD-matrix rotation of the CCD relative to north (the cell frame).
Usage: stripe_noisecorr.py TILE EXP CCD"""
import sys, os, tempfile, json
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
from scipy import ndimage
import cellcoadd as cc

tname, E, C = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tile = cc.Tile(tname)
tmp = Path(os.environ.get("SLURM_TMPDIR", tempfile.mkdtemp()))
ccds, missing = cc.load_ccds(tile, tmp)
LAGS = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)]


def corr(img, m, dx, dy):
    ny, nx = img.shape
    a = img[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
    b = img[max(0, dy):ny - max(0, -dy) or None, max(0, dx):nx - max(0, -dx) or None]
    ma = m[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
    mb = m[max(0, dy):ny - max(0, -dy) or None, max(0, dx):nx - max(0, -dx) or None]
    k = ma & mb
    return float((a[k] * b[k]).mean())


def stats(img, m):
    v = float((img[m] ** 2).mean())
    c = {f"{dx},{dy}": corr(img, m, dx, dy) / v for dx, dy in LAGS}
    an1 = (c["1,0"] - c["0,1"]); an2 = (c["1,1"] - c["1,-1"])
    return dict(c=c, an1=an1, an2=an2)


rows = []
for c in ccds:
    s = c.sigma_raw
    m = ~c.bad & ~ndimage.binary_dilation(np.abs(c.img) > 3 * s, iterations=4)
    img = np.where(m, c.img, 0.0)
    r = stats(img, m)
    q = []
    for k in range(4):
        x0, x1 = k * c.nx // 4, (k + 1) * c.nx // 4
        mm = np.zeros_like(m); mm[:, x0:x1] = m[:, x0:x1]
        qq = stats(img, mm); q.append((round(qq["an1"], 4), round(qq["an2"], 4)))
    cd = c.wcs.wcs.cd if c.wcs.wcs.has_cd() else c.wcs.wcs.get_pc()
    rot = float(np.degrees(np.arctan2(cd[0, 1], cd[1, 1])))
    sus = (c.e == E and c.ccd == C)
    rows.append(dict(e=c.e, ccd=c.ccd, sus=sus, sigma=float(s), rot=rot, **r, quarters=q))
an1 = np.array([r["an1"] for r in rows]); an2 = np.array([r["an2"] for r in rows])
print(f"{tname}: {len(rows)} exposure-CCDs; anisotropy an1 median {np.median(an1):+.4f} (1-99% {np.percentile(an1,1):+.4f}..{np.percentile(an1,99):+.4f}),"
      f" an2 median {np.median(an2):+.4f} ({np.percentile(an2,1):+.4f}..{np.percentile(an2,99):+.4f})")
c10 = np.array([r["c"]["1,0"] for r in rows]); c01 = np.array([r["c"]["0,1"] for r in rows])
print(f"c10 median {np.median(c10):.4f}, c01 median {np.median(c01):.4f}")
for r in sorted(rows, key=lambda r: -abs(r["an1"]) - abs(r["an2"]))[:6] + [r for r in rows if r["sus"]]:
    print(("SUSPECT " if r['sus'] else "        ") + f"{r['e']}/{r['ccd']:2d} sigma {r['sigma']:.2f} rot {r['rot']:+.1f} "
          + " ".join(f"{k}:{v:+.4f}" for k, v in r['c'].items()) + f" an1 {r['an1']:+.4f} an2 {r['an2']:+.4f} quarters {r['quarters']}")
same_exp = [r for r in rows if r["e"] == E and not r["sus"]]
print("same exposure other CCDs: an1 median %+.4f an2 median %+.4f" % (np.median([r['an1'] for r in same_exp]), np.median([r['an2'] for r in same_exp])))
json.dump(rows, open(f"/scratch/cmurray/mdet/runs/check/resid/noisecorr_{tname}.json", "w"))
