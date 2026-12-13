"""Per tile of the patch, the CCD epochs lost to v15's Piff-failure test.

n_lost: CCD epochs pizza-cutter actually dropped ("ignoring image ... non-zero Piff flags"), from the tile's
run log (patch/jobs.tsv maps tile to run job). n_flagged: piff_grid_qa's whole-CCD version of the test,
from qa.tar. On the pilot every lost CCD is flagged, but 25 of 44 flagged CCDs were kept by pizza-cutter.
usage: python patch_piff_losses.py  -> patch/piff_losses.tsv
"""
import glob
import io
import os
import re
import tarfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
runjob = {}
for line in open(f"{HERE}/patch/jobs.tsv"):
    t, _, r, _ = line.rstrip("\n").split("\t")
    runjob[t] = r  # the last line for a tile wins


def lost(tile):
    log = f"{HERE}/patch/logs/ip-run-{runjob.get(tile)}.out"
    if not os.path.exists(log):
        return None
    out = set()
    for l in open(log):
        m = re.search(r"se/D(\d+)_(\w)_c(\d+)_cp\.fits due to non-zero Piff flags", l)
        if m:
            out.add((m[2], int(m[1]), int(m[3])))
    return out


rows = []
for qa in sorted(glob.glob(f"{HERE}/patch/tiles/*/qa.tar")):
    tile = qa.split("/")[-2]
    gone = lost(tile)
    with tarfile.open(qa) as t:
        for m in t.getmembers():
            if m.name.endswith("_piff_grid.parquet"):
                d = pd.read_parquet(io.BytesIO(t.extractfile(m).read()))
                band = m.name.split("_")[-3]
                rows.append(dict(tile=tile, band=band, n_ccd_epochs=len(d), n_flagged=int(d.flagged.sum()),
                                 n_lost=None if gone is None else sum(1 for x in gone if x[0] == band),
                                 n_nan_flagged=int((d.flagged & (d.n_nan > 0)).sum())))
out = pd.DataFrame(rows)
out.to_csv(f"{HERE}/patch/piff_losses.tsv", sep="\t", index=False)
print(out.to_string(index=False))
tot = out.groupby("band")[["n_ccd_epochs", "n_lost", "n_flagged"]].sum()
tot["frac_lost"] = tot.n_lost / tot.n_ccd_epochs
print(f"\n{out.tile.nunique()} tiles\n{tot}")
