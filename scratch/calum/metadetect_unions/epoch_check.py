"""Check sim_epoch's per-epoch render against sim.py's exact-PSF render on a few cells of one tile.

The shear-arm difference (p - m) cancels the noise, so per-epoch and coadd-PSF renders can be compared directly;
they should agree up to the PSF's variation across the cell and between epochs, and the interpolation at masks.
Usage: python epoch_check.py TILE NCELL
"""
import sys, os, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
import cellcoadd as cc, sim, sim_epoch

tile = cc.Tile(sys.argv[1]); n = int(sys.argv[2])
tmp = Path(os.environ.get("SLURM_TMPDIR", tempfile.mkdtemp()))
ccds, _ = cc.load_ccds(tile, tmp); boxes = cc.ccd_boxes(tile, ccds)
m = (tile.ncell - 1) / 2
cells = sorted([(i, j) for j in range(tile.ncell) for i in range(tile.ncell)], key=lambda ij: (ij[0]-m)**2+(ij[1]-m)**2)[:n]
for i, j in cells:
    rng = np.random.RandomState(i * 1009 + j)
    sc = sim.scene(rng, tile.scale, cc.CELL)
    ox, oy = tile.cell_origin(i, j)
    t0 = time.time()
    cell = cc.make_cell(tile, ccds, boxes, i, j, rng, render=sim_epoch.make_render(sc, ox, oy, tile.scale))
    t1 = time.time()
    if cell is None:
        print(i, j, "no cell"); continue
    d_ep = cell.arms["p"] - cell.arms["m"]
    full = cell.arms["p"] - cell.noise * 0
    d_ex = sim.render(sc, sim.SHEAR, cell.psf, tile.scale, cc.CELL) - sim.render(sc, -sim.SHEAR, cell.psf, tile.scale, cc.CELL)
    ex_p = sim.render(sc, sim.SHEAR, cell.psf, tile.scale, cc.CELL)
    c = (cell.mfrac < 1e-3)
    c[:cc.BUF] = c[-cc.BUF:] = False
    c[:, :cc.BUF] = c[:, -cc.BUF:] = False
    r = np.abs(d_ep - d_ex); r[~c] = 0
    yx = np.unravel_index(np.argmax(r), r.shape)
    print(f"  mfrac mean {cell.mfrac.mean():.3f}, clean central px {c.sum()}, worst clean resid {r.max():.3g} at {yx}, "
          f"exact there {d_ex[yx]:.3g}")
    # flux: noiseless exact vs per-epoch (with noise) -- sums over the central region
    print(f"cell {i},{j} ne={len(cell.epochs)} t={t1-t0:.1f}s  diff rms exact {d_ex[c].std():.3g} epoch {d_ep[c].std():.3g} "
          f"resid {(d_ep-d_ex)[c].std():.3g}  corr {np.corrcoef(d_ep[c].ravel(), d_ex[c].ravel())[0,1]:.4f}  "
          f"flux ratio {cell.arms['p'][c].sum()/ex_p[c].sum():.4f} (noise sum {cell.noise[c].sum():.3g}) sigma {cell.sigma:.3g}", flush=True)
