"""Which (expnum, ccdnum, band) went into DES's Y6 cell coadds of one tile, against the CP exposures we fetched.

DES's list comes from the public Piff star file: every PSF star carries the exposure and CCD
it was measured on. The tile's footprint comes from the public metadetect objects with that tilename.
usage: python inputs_vs_des.py TILE  -> data/TILE/inputs_vs_des.json
"""
import json
import sys

import numpy as np
import pyarrow.dataset as ds
import pyarrow.compute as pc
import os
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

tile = sys.argv[1]
R = "des_public/region"
obj = ds.dataset([f"{R}/metadetect_noshear_tomo_bin_{b}.parquet" for b in range(4)]).to_table(
    columns=["ra", "dec"], filter=pc.field("tilename") == tile)
ra, dec = obj["ra"].to_numpy(), obj["dec"].to_numpy()
box = [float(ra.min()), float(ra.max()), float(dec.min()), float(dec.max())]
print(tile, "objects", len(ra), "box", box, flush=True)

f = ((pc.field("RA") >= box[0]) & (pc.field("RA") <= box[1]) &
     (pc.field("DEC") >= box[2]) & (pc.field("DEC") <= box[3]))
stars = ds.dataset([f"{R}/piff_train.parquet", f"{R}/piff_reserve.parquet"]).to_table(
    columns=["EXPNUM", "CCDNUM", "BAND"], filter=f).to_pandas()
stars["BAND"] = stars["BAND"].astype(str).str.strip()
des = stars.groupby(["BAND", "EXPNUM", "CCDNUM"]).size().reset_index(name="nstar")
des_exp = {b: set(des.loc[des.BAND == b, "EXPNUM"].astype(int)) for b in sorted(des.BAND.unique())}

sel = json.load(open(f"{DATA}/{tile}/selected.json"))
ours = {}
for r in sel:
    if r["prod_type"] == "image" and r["expnum"] is not None:
        ours.setdefault(r["band"], set()).add(int(r["expnum"]))

out = {"tile": tile, "box": box, "n_objects": int(len(ra)), "bands": {}}
for b in sorted(set(des_exp) | set(ours)):
    d, o = des_exp.get(b, set()), ours.get(b, set())
    out["bands"][b] = {"des_exposures": len(d), "ours": len(o), "both": len(d & o),
                       "des_only": sorted(d - o), "ours_only": sorted(o - d),
                       "des_ccd_epochs": int((des.BAND == b).sum())}
    print(b, out["bands"][b], flush=True)
out["des_inputs"] = des.astype({"EXPNUM": int, "CCDNUM": int, "nstar": int}).to_dict("records")
json.dump(out, open(f"{DATA}/{tile}/inputs_vs_des.json", "w"), indent=1)
