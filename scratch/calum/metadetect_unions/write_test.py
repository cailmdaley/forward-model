"""Exercise run_tile.write on edge cases (empty cells, zero-row types) without data."""
import sys, types
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np, tempfile
import run_tile as rt
dt = [("wmom_g", "f8", (2,)), ("wmom_g_cov", "f8", (2, 2)), ("wmom_band_flux", "f8"), ("x1", "f4")]
full = np.zeros(3, dt); empty = np.zeros(0, dt)
def o(d): return dict(data=d, ra=np.zeros(len(d)), dec=np.zeros(len(d)), x=np.zeros(len(d)), y=np.zeros(len(d)))
results = {(0, 0): {t: o(full) for t in rt.TYPES}, (0, 1): {t: o(empty) for t in rt.TYPES}, (1, 1): None,
           (1, 0): {t: None for t in rt.TYPES}}
metas = {k: dict(ne=2, sigma=1.0, t_coadd=1.0, t_mdet=1.0, mfrac_mean=0.0, epochs=[(1, 2, 0.5, 0.0, 0.001)]) for k in results}
class T: name = "000.000"
args = types.SimpleNamespace(nproc=1, sim=False)
p = rt.write(T(), results, metas, tempfile.mkdtemp(), args, 1.0)
from astropy.io import fits
h = fits.open(p); print([ (x.name, len(x.data) if x.data is not None else 0) for x in h])
results2 = {(0, 0): {f"{s}_{t}": o(full) for s in "pm" for t in rt.TYPES}}
args.sim = True
p = rt.write(T(), results2, {(0, 0): metas[(0, 0)]}, tempfile.mkdtemp(), args, 1.0)
print([x.name for x in fits.open(p)])
