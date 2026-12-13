import sys, os, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np, galsim
import cellcoadd as cc, sim, sim_epoch
tile = cc.Tile("242.293")
tmp = Path(os.environ.get("SLURM_TMPDIR", tempfile.mkdtemp()))
ccds, _ = cc.load_ccds(tile, tmp); boxes = cc.ccd_boxes(tile, ccds)
def mom(a):
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(a, scale=tile.scale), strict=False)
    return m.moments_centroid.x, m.moments_centroid.y, m.observed_shape.g1, m.observed_shape.g2, m.moments_sigma
for pos in [(0., 0.), (5.3, -3.7)]:
  for bulge in (False,):
    sc = dict(mag=np.array([19.0]), r50=np.array([0.6]), e=np.array([[0.2, 0.1]]), bulge=np.array([bulge]),
              pos=np.array([pos]), smag=np.zeros(0), spos=np.zeros((0, 2)))
    i = j = 48
    ox, oy = tile.cell_origin(i, j)
    rng = np.random.RandomState(1)
    cell = cc.make_cell(tile, ccds, boxes, i, j, rng, render=sim_epoch.make_render(sc, ox, oy, tile.scale))
    for arm, g in (("p", .02), ("m", -.02)):
        ex = sim.render(sc, g, cell.psf, tile.scale, cc.CELL)
        ep = cell.arms[arm] - (cell.arms["p"] + cell.arms["m"]) * 0  # noise included
        print(pos, arm, "exact", np.round(mom(ex), 4), "epoch", np.round(mom(ep), 4), "flux", round(ep.sum() / ex.sum(), 4))
    print("psf mom", np.round(mom(cell.psf), 4), [e[:2] for e in cell.epochs])
