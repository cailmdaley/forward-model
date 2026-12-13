"""Class-B diagnosis: which exposures carry the excess detections, and are they noise peaks or doubled objects.

For each tile: per-cell object density (S/N>10, T/Tpsf>0.5, gauss) against the pilot median; for each exposure, the
mean density of the cells it enters vs the tile's other cells; the S/N distribution; and the nearest-neighbour
separation distribution (doubled images give a peak at the epoch offset).
Usage: python classb_diag.py RUNDIR TILE [TILE...]
"""
import sys
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

rundir, tiles = sys.argv[1], sys.argv[2:]
for t in tiles:
    with fits.open(f"{rundir}/mdet_{t}.fits") as h:
        ns, cells, ep = h["NOSHEAR"].data, h["CELLS"].data, h["EPOCHS"].data
    ok = (ns["gauss_flags"] == 0) & (ns["gauss_s2n"] > 10) & (ns["gauss_T_ratio"] > 0.5) & (ns["mfrac"] < 0.1)
    s = ns[ok]
    key = s["cell_i"] * 1000 + s["cell_j"]
    ck = cells["i"] * 1000 + cells["j"]
    cnt = np.bincount(np.searchsorted(np.sort(ck), key), minlength=len(ck))
    order = np.argsort(ck)
    dens = np.zeros(len(ck)); dens[order] = cnt
    good = cells["ne"] > 0
    print(f"== {t}: n={ok.sum()} cells={good.sum()} per-cell median {np.median(dens[good]):.1f} "
          f"p90 {np.percentile(dens[good],90):.1f}; ne mean {cells['ne'][good].mean():.2f}; "
          f"sigma median {np.median(cells['sigma'][good]):.3g}")
    print("   s2n quantiles 10/50/90:", np.percentile(s["gauss_s2n"], [10, 50, 90]).round(1),
          " T_ratio 50:", np.median(s["gauss_T_ratio"]).round(2))
    xy = np.c_[s["tile_x"], s["tile_y"]].astype(float)
    d, _ = cKDTree(xy).query(xy, 2)
    hist, edges = np.histogram(d[:, 1], bins=[0, 3, 6, 9, 12, 15, 20, 30, 50, 100])
    print("   NN sep (px) hist:", dict(zip(edges[:-1].astype(int), hist)))
    dmap = dict(zip(ck, dens))
    rows = []
    for e in np.unique(ep["exp"]):
        m = ep["exp"] == e
        ink = set((ep["i"][m] * 1000 + ep["j"][m]).tolist())
        inn = np.array([dmap.get(k, 0) for k in ink])
        out = np.array([dmap[k] for k in ck[good] if k not in ink])
        rows.append((e, m.sum(), inn.mean(), out.mean() if len(out) else np.nan,
                     np.median(ep["affine_res"][m]), np.median(ep["w"][m])))
    rows.sort(key=lambda r: -r[2] + r[3])
    for r in rows[:8]:
        print(f"   exp {r[0]}: cells {r[1]:5d} dens in {r[2]:6.1f} out {r[3]:6.1f} affres {r[4]:.3g} w {r[5]:.3g}")
