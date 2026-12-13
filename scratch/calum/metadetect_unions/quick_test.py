"""Smoke test without data: one synthetic 200-px cell (Gaussian PSF 0.7", white noise) through sim + metadetect."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np, galsim
import cellcoadd as cc, run_tile as rt, sim

scale = 0.1858
psf = galsim.Gaussian(fwhm=0.7).drawImage(nx=51, ny=51, scale=scale).array
psf /= psf.sum()
rng = np.random.RandomState(3)
sigma = 0.6       # coadd units (zp 30); UNIONS r ~ 24.5 at 5 sigma in 2" aperture-ish
cell = cc.Cell(0, 0, 0, 0, None, rng.normal(0, sigma, (200, 200)).astype(np.float32),
               rng.normal(0, sigma, (200, 200)).astype(np.float32), np.zeros((200, 200), np.float32), psf, sigma, [])
class T:  # minimal tile
    scale = 0.1858
    def in_unique(self, x, y): return np.ones(len(x), bool)
    class wcs:
        @staticmethod
        def all_pix2world(x, y, o): return np.asarray(x), np.asarray(y)
tile = T()
sc = sim.scene(np.random.RandomState(4), scale, 200)
t0 = time.time()
img = sim.render(sc, 0.02, psf, scale, 200) + cell.noise
t1 = time.time()
out = rt.measure(tile, cell, img, cell.noise2, np.random.RandomState(5))
t2 = time.time()
d = out["noshear"]["data"]
print(f"{len(sc['mag'])} galaxies in scene; render {t1-t0:.1f}s, metadetect {t2-t1:.1f}s; kept {len(d)} noshear")
print(d.dtype.names)
for k in ("wmom", "pgauss", "gauss"):
    ok = d[f"{k}_flags"] == 0
    print(k, ok.sum(), "s2n median", np.median(d[f"{k}_s2n"][ok]) if ok.any() else None)

import cProfile, pstats
for k in range(2):
    t0 = time.time(); out = rt.measure(tile, cell, img, cell.noise2, np.random.RandomState(6 + k)); print(f"repeat {k}: {time.time()-t0:.2f}s")
pr = cProfile.Profile(); pr.enable(); rt.measure(tile, cell, img, cell.noise2, np.random.RandomState(9)); pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
