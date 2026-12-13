"""Maps of the class-B excess: masked, selected metadetect noshear density on the tile, the large (T/Tpsf>5) subset,
and v2's density on the same tile. Usage: python classb_map.py RUNDIR OUT.png TILE [TILE...]"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import build_cat as BC
import compare as C

rundir, outp, tiles = sys.argv[1], sys.argv[2], sys.argv[3:]
md, _ = BC.load(rundir, "gauss", tiles, types=("noshear",), veto=False)
v2, _ = C.load_v2(tiles)
ns = md["noshear"]
fig, ax = plt.subplots(len(tiles), 4, figsize=(16, 4 * len(tiles)), squeeze=False)
for r, t in enumerate(tiles):
    tk = int(t.replace(".", ""))
    m = ns["tile"] == tk
    ra, dec = ns["ra"][m], ns["dec"][m]
    big = ns["T_ratio"][m] > 5
    rng = [[ra.min(), ra.max()], [dec.min(), dec.max()]]
    mv = (v2["RA"] > rng[0][0]) & (v2["RA"] < rng[0][1]) & (v2["Dec"] > rng[1][0]) & (v2["Dec"] < rng[1][1])
    b = 60
    for k, (x, y, lab) in enumerate([(ra, dec, f"md all ({m.sum()})"), (ra[big], dec[big], f"md T/Tpsf>5 ({big.sum()})"),
                                     (v2["RA"][mv], v2["Dec"][mv], f"v2 ({mv.sum()})")]):
        h = ax[r, k].hist2d(x, y, bins=b, range=rng, cmap="magma", vmax=np.percentile(np.histogram2d(ra, dec, b, rng)[0], 99))
        ax[r, k].set_title(f"{t}: {lab}", fontsize=9); ax[r, k].invert_xaxis()
    a = ax[r, 3]
    a.hist(np.log10(ns["T_ratio"][m]), 60, histtype="step", label="md")
    a.hist(np.log10(ns["s2n"][m]), 60, histtype="step", label="md log s2n")
    a.legend(fontsize=8); a.set_title("log T/Tpsf, log S/N", fontsize=9)
fig.tight_layout(); fig.savefig(outp, dpi=70)
