"""Where in a tile metadetect's spurious shear lives: per cell-block maps of object density, smoothed g1 and g2, and
the large-object (T/Tpsf>5) density, with the ghost-vetoed cells marked. Usage: xi_map.py RUNDIR OUT.png TILE..."""
import sys
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
from astropy.io import fits
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build_cat as BC

rundir, outp, tiles = sys.argv[1], sys.argv[2], sys.argv[3:]
fig, ax = plt.subplots(len(tiles), 5, figsize=(19, 3.8 * len(tiles)), squeeze=False)
for r, t in enumerate(tiles):
    c, _ = BC.load(rundir, "gauss", [t], types=("noshear",), veto=False, ghost=False)
    ns = c["noshear"]
    cells = fits.open(f"{rundir}/mdet_{t}.fits")["CELLS"].data
    n = int(cells["i"].max()) + 1
    gk = BC.ghost_cells(cells, int(t.replace(".", "")))
    G = np.zeros((n, n)); G[(gk % 1000), (gk // 1000) % 1000] = 1
    def grid(v=None, sel=None):
        m = np.ones(len(ns["g1"]), bool) if sel is None else sel
        H = np.zeros((n, n)); np.add.at(H, (ns["cell_j"][m], ns["cell_i"][m]), 1 if v is None else v[m])
        return H
    N = grid(); big = grid(sel=ns["T_ratio"] > 5)
    sm = lambda A: ndimage.gaussian_filter(A, 2)
    g1 = sm(grid(ns["g1"])) / np.maximum(sm(N), 1e-3); g2 = sm(grid(ns["g2"])) / np.maximum(sm(N), 1e-3)
    for k, (A, lab, kw) in enumerate([(N, "objects / cell", dict(vmax=np.percentile(N, 99.5), cmap="magma")),
                                      (big, "T/Tpsf>5 / cell", dict(vmax=3, cmap="magma")),
                                      (g1, "<g1> smoothed (2 cells)", dict(vmin=-0.08, vmax=0.08, cmap="RdBu_r")),
                                      (g2, "<g2> smoothed", dict(vmin=-0.08, vmax=0.08, cmap="RdBu_r")),
                                      (G, "ghost veto", dict(vmin=0, vmax=1, cmap="Greys"))]):
        ax[r, k].imshow(A, origin="lower", **kw); ax[r, k].set_title(f"{t}: {lab}", fontsize=9)
fig.tight_layout(); fig.savefig(outp, dpi=60)
