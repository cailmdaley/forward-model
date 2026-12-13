import sys, os, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np, galsim
import cellcoadd as cc, sim, sim_epoch
tile = cc.Tile("242.293")
tmp = Path(os.environ.get("SLURM_TMPDIR", tempfile.mkdtemp()))
ccds, _ = cc.load_ccds(tile, tmp); boxes = cc.ccd_boxes(tile, ccds)
def mom(a, x, y):
    x, y = int(round(x)), int(round(y))
    s = a[y - 20:y + 21, x - 20:x + 21]
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(s), strict=False)
    return np.round([m.moments_centroid.x - 1 + x - 20, m.moments_centroid.y - 1 + y - 20, m.observed_shape.g1,
                     m.observed_shape.g2, m.moments_sigma, s.sum()], 3)
i, j = 48, 47
ox, oy = tile.cell_origin(i, j)
for kind, pos in [("star", (12.0, -9.0)), ("gal", (12.0, -9.0)), ("star", (-14.0, 15.0)), ("gal", (0.0, 0.0))]:
    if kind == "star":
        sc = dict(mag=np.zeros(0), r50=np.zeros(0), e=np.zeros((0, 2)), bulge=np.zeros(0, bool), pos=np.zeros((0, 2)),
                  smag=np.array([19.0]), spos=np.array([pos]))
    else:
        sc = dict(mag=np.array([19.0]), r50=np.array([0.6]), e=np.array([[0.2, 0.1]]), bulge=np.array([False]),
                  pos=np.array([pos]), smag=np.zeros(0), spos=np.zeros((0, 2)))
    cell = cc.make_cell(tile, ccds, boxes, i, j, np.random.RandomState(1), render=sim_epoch.make_render(sc, ox, oy, tile.scale))
    for arm, g in (("p", .02),):
        ex = sim.render(sc, g, cell.psf, tile.scale, cc.CELL)
        x, y = np.array(sim.SHEAR and galsim.Shear(g1=g).getMatrix() @ np.array(pos)) / tile.scale + 99.5
        print(kind, pos, "expect", np.round([x, y], 3), "exact", mom(ex, x, y), "epoch", mom(cell.arms[arm], x, y), flush=True)
