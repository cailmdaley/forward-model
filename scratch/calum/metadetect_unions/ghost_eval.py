"""Ghost veto by geometry: on each tile's cell grid, 'diffuse' cells are those whose coadd is filled with light above
the lsb clip (lsb_rms NaN) or whose smoothed residual mean is high (lsb_mean > MCUT). Connected regions of at least
SMIN diffuse cells (a pupil ghost is ~300; a galaxy or star halo a few) are vetoed, dilated by D cells to take in the
ring. Shear-independent: it uses only the unsheared coadd. Usage: python ghost_eval.py LSBDIR PRODDIR"""
import sys, glob
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
from astropy.io import fits
from scipy import ndimage
import build_cat as BC

lsbdir, prod = sys.argv[1:3]
data = {}
for f in sorted(glob.glob(f"{lsbdir}/mdet_*.fits")):
    t = Path(f).stem.split("_", 1)[1]
    c = fits.open(f)["CELLS"].data
    n = int(c["i"].max()) + 1
    has = np.zeros((n, n), bool); has[c["j"], c["i"]] = c["ne"] > 0
    L = np.full((n, n), 0.0); L[c["j"], c["i"]] = c["lsb_rms"]
    M = np.full((n, n), 0.0); M[c["j"], c["i"]] = c["lsb_mean"]
    d = fits.open(f"{prod}/mdet_{t}.fits")["NOSHEAR"].data
    d = d[BC.select(d, "gauss")]; d = d[~BC.masked(d["ra"], d["dec"])]
    big = np.zeros((n, n)); tot = np.zeros((n, n))
    b = d["gauss_T_ratio"] > 5
    np.add.at(big, (d["cell_j"][b], d["cell_i"][b]), 1); np.add.at(tot, (d["cell_j"], d["cell_i"]), 1)
    data[t] = (has, L, M, big, tot)
    print(t, "NaN-lsb cells among coadded:", int((has & ~np.isfinite(L)).sum()))
for mcut in (3, 5):
    for smin in (20, 50):
        for D in (3, 5):
            print(f"-- mean>{mcut}, size>={smin}, dilate {D}")
            for t, (has, L, M, big, tot) in data.items():
                diff = has & (~np.isfinite(L) | (np.nan_to_num(M) > mcut))
                lab, k = ndimage.label(diff)
                sizes = ndimage.sum(diff, lab, range(1, k + 1))
                keep = np.isin(lab, 1 + np.flatnonzero(sizes >= smin))
                veto = ndimage.binary_dilation(keep, iterations=D) & has
                print(f"   {t}: veto {veto.sum()/has.sum()*100:5.2f}% cells, regions {int((sizes>=smin).sum())}, "
                      f"removes large {big[veto].sum()/max(big.sum(),1)*100:5.1f}% all {tot[veto].sum()/tot.sum()*100:5.1f}%;"
                      f" kept objs {int(tot[~veto].sum())}")
