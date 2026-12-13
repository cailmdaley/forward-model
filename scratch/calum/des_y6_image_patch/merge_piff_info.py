"""Fold run_piff_tile.py's per-task results into the pizza-cutter info yaml of one tile and band.

Sets piff_path and piff_info on each CCD epoch, adds the exposure-level star T mean and
scatter that Y6's piff cuts may use, and flags (image_flags 2) CCDs whose fit failed.
usage: python merge_piff_info.py TILE BAND
"""
import glob
import sys

import numpy as np
import yaml
import os
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

tile, band = sys.argv[1:3]
D = f"{DATA}/{tile}/info"
info = yaml.safe_load(open(f"{D}/{tile}_{band}_info.yaml"))
res = {}
for fn in sorted(glob.glob(f"{D}/{tile}_{band}_piff_[0-9][0-9][0-9].yaml")):
    res.update(yaml.safe_load(open(fn)))

by_exp = {}
for r in res.values():
    if r["piff_info"]:
        by_exp.setdefault(r["piff_info"]["expnum"], []).append(r["piff_info"]["star_t_mean"])

nfail = 0
for s in info["src_info"]:
    r = res.get(s["filename"])
    if not r or not r["piff_info"]:
        s["piff_path"] = None
        s["image_flags"] |= 2
        s["piff_info"]["desdm_flags"] = 1
        nfail += 1
        continue
    p = dict(r["piff_info"])
    t = np.array(by_exp[p["expnum"]], dtype=float)
    p["exp_star_t_mean"] = float(np.nanmean(t))
    p["exp_star_t_std"] = float(np.nanstd(t))
    s["piff_path"] = r["piff_path"]
    s["piff_info"] = p
    s["image_flags"] &= ~2

with open(f"{D}/{tile}_{band}_info.yaml", "w") as f:
    yaml.safe_dump(info, f, sort_keys=False)
print(f"{tile} {band}: {len(info['src_info']) - nfail} CCD epochs with Piff, {nfail} failed or missing")
