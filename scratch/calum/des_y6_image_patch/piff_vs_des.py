"""Score our Piff models against DES's: size and shape of each model at DES's own PSF stars.

The public star file carries, for every DES PSF star, DES's model T and g1, g2 there
(T_MODEL, G1_MODEL, G2_MODEL) and the star's own (T_DATA, ...). We draw our model of the same
CCD epoch at each star with its colour and measure it the same way (HSM, sky coordinates).
usage: python piff_vs_des.py TILE BAND
writes data/TILE/qa/TILE_BAND_piff_vs_des.parquet (one row per star) and .json (per-CCD summary)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import piff
import pyarrow.dataset as ds
import yaml

from run_piff_tile import COLOR, HERE
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

tile, band = sys.argv[1:3]
D = f"{DATA}/{tile}"
info = yaml.safe_load(open(f"{D}/info/{tile}_{band}_info.yaml"))
colkey, c1, c2 = COLOR[band]
t = ds.dataset([f"{HERE}/des_public/region/piff_train.parquet",
                f"{HERE}/des_public/region/piff_reserve.parquet"]).to_table(
    columns=["EXPNUM", "CCDNUM", "BAND", "X", "Y", c1, c2,
             "T_MODEL", "G1_MODEL", "G2_MODEL", "T_DATA", "G1_DATA", "G2_DATA"]).to_pandas()
t = t[t.BAND.astype(str).str.strip() == band]
t["col"] = t[c1] - t[c2]
t = t[np.isfinite(t.col) & (np.abs(t.col) < 10)]
groups = t.groupby(["EXPNUM", "CCDNUM"])

rows, summ = [], []
for s in info["src_info"]:
    if not s.get("piff_path") or (s["expnum"], s["ccdnum"]) not in groups.groups:
        continue
    psf = piff.read(s["piff_path"])
    st = groups.get_group((s["expnum"], s["ccdnum"]))
    for _, r in st.iterrows():
        m = psf.draw(x=r.X, y=r.Y, chipnum=s["ccdnum"], **{colkey: r.col}).FindAdaptiveMom(
            use_sky_coords=True, strict=False)
        if m.moments_status != 0:
            continue
        rows.append(dict(expnum=s["expnum"], ccdnum=s["ccdnum"], x=r.X, y=r.Y, col=r.col,
                         T=2 * m.moments_sigma ** 2, g1=m.observed_shape.g1, g2=m.observed_shape.g2,
                         T_MODEL=r.T_MODEL, G1_MODEL=r.G1_MODEL, G2_MODEL=r.G2_MODEL,
                         T_DATA=r.T_DATA, G1_DATA=r.G1_DATA, G2_DATA=r.G2_DATA))
out = pd.DataFrame(rows)
out["dT"] = out["T"] / out.T_MODEL - 1
out["dg1"] = out.g1 - out.G1_MODEL
out["dg2"] = out.g2 - out.G2_MODEL
os.makedirs(f"{D}/qa", exist_ok=True)
out.to_parquet(f"{D}/qa/{tile}_{band}_piff_vs_des.parquet")
per = out.groupby(["expnum", "ccdnum"]).agg(n=("dT", "size"), dT=("dT", "median"),
                                            dg1=("dg1", "mean"), dg2=("dg2", "mean"))
res = dict(tile=tile, band=band, n_ccd=len(per), n_star=len(out),
           dT_median=float(out.dT.median()), dT_ccd_p5_p95=per.dT.quantile([.05, .95]).tolist(),
           dg1_mean=float(out.dg1.mean()), dg2_mean=float(out.dg2.mean()),
           dg1_std=float(out.dg1.std()), dg2_std=float(out.dg2.std()),
           des_model_minus_data_dT=float((out.T_MODEL / out.T_DATA - 1).median()),
           worst_ccds=per.sort_values("dT", key=abs).tail(5).reset_index().to_dict("records"))
json.dump(res, open(f"{D}/qa/{tile}_{band}_piff_vs_des.json", "w"), indent=1)
print(json.dumps(res, indent=1))
