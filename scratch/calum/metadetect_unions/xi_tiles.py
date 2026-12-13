"""Per tile: small-scale shear auto-correlation (0.5'-4') of metadetect and of v2, to find where metadetect's
xi excess lives. Calibrated md shears with the global R; v2 as delivered. Means removed per tile.
Usage: python xi_tiles.py RUNDIR OUT.json"""
import sys, glob, json
from pathlib import Path
HERE = Path("/scratch/cmurray/mdet/wt/research/metadetect")
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
import treecorr
import build_cat as BC
import compare as C

rundir, outp = sys.argv[1], sys.argv[2]
tiles = [Path(f).stem.split("_", 1)[1] for f in sorted(glob.glob(f"{rundir}/mdet_*.fits"))]
md, _ = BC.load(rundir, "gauss", tiles)
C.des_weights(md)
Rinv = np.linalg.inv(C.response(md))
ns = md["noshear"]
g = (Rinv @ np.stack([ns["g1"], ns["g2"]])).T
v2, _ = C.load_v2(tiles)
cfg = dict(min_sep=0.5, max_sep=4.0, nbins=3, sep_units="arcmin", bin_slop=0.0)
rows = []
for t in tiles:
    tk = int(t.replace(".", ""))
    out = dict(tile=t)
    for name, m, e1, e2, w, ra, dec in (
            ("md", ns["tile"] == tk, g[:, 0], g[:, 1], ns["w"], ns["ra"], ns["dec"]),
            ("v2", v2["TILE_KEY"] == tk, v2["e1"], v2["e2"], v2["w_des"], v2["RA"], v2["Dec"])):
        if m.sum() < 200:
            continue
        a1 = e1[m] - np.average(e1[m], weights=w[m]); a2 = e2[m] - np.average(e2[m], weights=w[m])
        cat = treecorr.Catalog(ra=ra[m], dec=dec[m], g1=a1, g2=a2, w=w[m], ra_units="deg", dec_units="deg")
        gg = treecorr.GGCorrelation(**cfg); gg.process(cat)
        wt = gg.weight
        out[name + "_xip"] = float(np.sum(gg.xip * wt) / wt.sum())
        out[name + "_xim"] = float(np.sum(gg.xim * wt) / wt.sum())
        out[name + "_err"] = float(np.sqrt(1.0 / np.sum(wt / np.maximum(gg.varxip, 1e-30) * 0 + 1 / np.maximum(gg.varxip, 1e-30))))
        out[name + "_n"] = int(m.sum())
    rows.append(out)
    print(json.dumps(out), flush=True)
Path(outp).write_text(json.dumps(rows, indent=1))
