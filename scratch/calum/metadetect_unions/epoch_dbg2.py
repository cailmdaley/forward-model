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
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(a), strict=False)
    return np.round([m.moments_centroid.x - 1, m.moments_centroid.y - 1, m.observed_shape.g1, m.observed_shape.g2, m.moments_sigma], 4)
sc = dict(mag=np.array([19.0]), r50=np.array([0.6]), e=np.array([[0.2, 0.1]]), bulge=np.array([False]),
          pos=np.array([[0., 0.]]), smag=np.zeros(0), spos=np.zeros((0, 2)))
i = j = 48
ox, oy = tile.cell_origin(i, j)
R = sim_epoch.make_render(sc, ox, oy, tile.scale)
pad = cc.LANCZOS_A + 2
cand = np.flatnonzero((boxes[:, 0] <= ox - pad) & (boxes[:, 1] >= ox + cc.CELL - 1 + pad) &
                      (boxes[:, 2] <= oy - pad) & (boxes[:, 3] >= oy + cc.CELL - 1 + pad))
cg, rg = np.meshgrid(np.arange(cc.CELL, dtype=float), np.arange(cc.CELL, dtype=float))
for k in cand:
    c = ccds[k]
    A, b, res = cc.affine(tile, c, ox, oy)
    sx = A[0, 0] * cg + A[0, 1] * rg + b[0]; sy = A[1, 0] * cg + A[1, 1] * rg + b[1]
    cxm, cym = 0.5 * (sx.min() + sx.max()), 0.5 * (sy.min() + sy.max())
    half = int(np.ceil(max(sx.max() - sx.min(), sy.max() - sy.min()) / 2)) + cc.LANCZOS_A + 2
    ic, jc = int(round(cxm)), int(round(cym))
    shape = (2 * half + 1, 2 * half + 1)
    img = R(c, A, b, (ic - half, jc - half), shape)["p"]
    x0, y0 = A @ np.array([99.5, 99.5]) + b
    lx, ly = sx - (ic - half), sy - (jc - half)
    w = cc.warp(img, lx, ly) * abs(np.linalg.det(A))
    p = cc.eval_psfex(c.psf_basis, c.psf_info, x0 + 1, y0 + 1)
    print(c.e, c.ccd, "res", round(res, 4), "expect ccd", np.round([x0 - (ic - half), y0 - (jc - half)], 3),
          "got", mom(img), "| warped", mom(w), "flux", round(w.sum() * c.fscale / 10 ** (-0.4 * (19 - 30)), 4),
          "| psfex", mom(p), "det", round(np.linalg.det(A), 4))
