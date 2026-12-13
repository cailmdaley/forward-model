"""Choose the lsb veto threshold: per-cell lsb statistics (runs/lsb, --coadd-only) against the production run's count
of large detections (T/Tpsf > 5, selected, unmasked) in the same cell.
Usage: python lsb_eval.py LSBDIR PRODDIR OUT.png"""
import sys, glob
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
from astropy.io import fits
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build_cat as BC

lsbdir, prod, outp = sys.argv[1:4]
files = sorted(glob.glob(f"{lsbdir}/mdet_*.fits"))
fig, ax = plt.subplots(len(files), 3, figsize=(12, 3.2 * len(files)), squeeze=False)
allr, allm, allbig, alln, alltile = [], [], [], [], []
for r, f in enumerate(files):
    t = Path(f).stem.split("_", 1)[1]
    c = fits.open(f)["CELLS"].data
    c = c[c["ne"] > 0]
    d = fits.open(f"{prod}/mdet_{t}.fits")["NOSHEAR"].data
    d = d[BC.select(d, "gauss")]
    d = d[~BC.masked(d["ra"], d["dec"])]
    n = int(c["i"].max()) + 1
    big = np.zeros((n, n)); tot = np.zeros((n, n))
    np.add.at(big, (d["cell_j"][d["gauss_T_ratio"] > 5], d["cell_i"][d["gauss_T_ratio"] > 5]), 1)
    np.add.at(tot, (d["cell_j"], d["cell_i"]), 1)
    L = np.full((n, n), np.nan); L[c["j"], c["i"]] = c["lsb_rms"]
    M = np.full((n, n), np.nan); M[c["j"], c["i"]] = c["lsb_mean"]
    allr.append(c["lsb_rms"]); allm.append(c["lsb_mean"]); allbig.append(big[c["j"], c["i"]])
    alln.append(tot[c["j"], c["i"]]); alltile.append(np.full(len(c), t))
    ax[r, 0].imshow(big, origin="lower", vmax=4, cmap="magma"); ax[r, 0].set_title(f"{t}: large detections per cell", fontsize=8)
    ax[r, 1].imshow(L, origin="lower", vmin=0.5, vmax=4, cmap="magma"); ax[r, 1].set_title("lsb_rms", fontsize=8)
    ax[r, 2].imshow(M, origin="lower", vmin=-3, vmax=3, cmap="RdBu_r"); ax[r, 2].set_title("lsb_mean", fontsize=8)
fig.tight_layout(); fig.savefig(outp, dpi=60)
R, Mn, B, N, T = map(np.concatenate, (allr, allm, allbig, alln, alltile))
print("lsb_rms quantiles over all cells 50/90/99/99.9:", np.percentile(R, [50, 90, 99, 99.9]).round(2))
for t in np.unique(T):
    m = T == t
    print(f"{t}: cells {m.sum()} rms50 {np.median(R[m]):.2f} rms99 {np.percentile(R[m],99):.2f} "
          f"large-obj {int(B[m].sum())}  objs {int(N[m].sum())}")
print("threshold scan (rms > x): fraction of cells cut, fraction of large objects removed, of all objects removed")
for x in (1.5, 2, 2.5, 3, 4, 6):
    k = R > x
    print(f"  x={x}: cells {k.mean()*100:6.2f}%  large {B[k].sum()/B.sum()*100:6.1f}%  all {N[k].sum()/N.sum()*100:6.1f}%")
for x in (1.5, 2, 3):
    k = np.abs(Mn) > x
    print(f"  |mean|>{x}: cells {k.mean()*100:6.2f}%  large {B[k].sum()/B.sum()*100:6.1f}%  all {N[k].sum()/N.sum()*100:6.1f}%")
