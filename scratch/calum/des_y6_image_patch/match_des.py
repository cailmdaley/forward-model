"""Match our metadetection catalogue of one tile to DES's public one, object by object.

DES's public catalogue already has their cuts and joint mask applied, so the direction that is
meaningful before we apply the same cuts is DES -> ours: every DES object should be among our
detections, at the same position, with a similar shape. Both catalogues are the noshear step.
usage: python match_des.py TILE MDET_FITS [--slices A:B] [--radius ARCSEC]
writes MDET_FITS's directory/match_des.parquet (DES objects with their match) and .json
"""
import argparse
import json
import os

import fitsio
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["ra", "dec", "slice_id", "gauss_s2n", "gauss_T_ratio", "gauss_g_1", "gauss_g_2", "pgauss_T",
        "mfrac", "mdet_flags", "pgauss_band_flux_r", "pgauss_band_flux_i", "pgauss_band_flux_z"]
NODERED = ["pgauss_band_flux_r_nodered", "pgauss_band_flux_i_nodered", "pgauss_band_flux_z_nodered"]


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


ap = argparse.ArgumentParser()
ap.add_argument("tile")
ap.add_argument("mdet")
ap.add_argument("--slices")
ap.add_argument("--radius", type=float, default=1.0)
a = ap.parse_args()

des = ds.dataset([f"{HERE}/des_public/region/metadetect_noshear_tomo_bin_{b}.parquet" for b in range(4)]).to_table(
    columns=COLS + NODERED, filter=pc.field("tilename") == a.tile).to_pandas()
r = fitsio.read(a.mdet)
r = r[np.char.strip(r["mdet_step"].astype(str)) == "noshear"]
ours = pd.DataFrame({c: r[c].astype(r[c].dtype.newbyteorder("="))
                     for c in r.dtype.names if r[c].ndim == 1 and r[c].dtype.kind != "U"})
# each object is detected in every slice that overlaps it; keep the copy whose own slice it is,
# as DES's catalogue does (MASK_SLICEDUPE 2**3, MASK_TILEDUPE 2**4 in pizza_cutter_metadetect.masks)
n_all = len(ours)
ours = ours[(ours.mask_flags & (2**3 | 2**4)) == 0]
# the raw catalogue has no mdet_flags (DES's post-processing builds it); the fit and mask flags stand in
ours["mdet_flags"] = ours.gauss_flags | ours.pgauss_flags | ours.mask_flags
if a.slices:
    s0, s1 = map(int, a.slices.split(":"))
    des = des[(des.slice_id >= s0) & (des.slice_id < s1)]
    ours = ours[(ours.slice_id >= s0) & (ours.slice_id < s1)]

d, j = cKDTree(unit(ours.ra.values, ours.dec.values)).query(unit(des.ra.values, des.dec.values))
sep = np.degrees(d) * 3600
ok = sep < a.radius
m = des.reset_index(drop=True).add_prefix("des_")
o = ours.iloc[j].reset_index(drop=True)
for c in COLS:
    if c in o:
        m[c] = np.where(ok, o[c].values, np.nan)
m["sep"] = sep
m["matched"] = ok
out = os.path.join(os.path.dirname(a.mdet), "match_des")
m.to_parquet(out + ".parquet")

mm = m[ok]
dg = np.r_[mm.gauss_g_1 - mm.des_gauss_g_1, mm.gauss_g_2 - mm.des_gauss_g_2]
res = dict(
    tile=a.tile, slices=a.slices, radius_arcsec=a.radius, n_des=len(des), n_ours_noshear=n_all, n_ours_noshear_nodupe=len(ours),
    des_matched_frac=float(ok.mean()), sep_median_arcsec=float(np.median(sep[ok])),
    ours_flagged_among_matched=float((mm.mdet_flags != 0).mean()),
    dg1_mean=float((mm.gauss_g_1 - mm.des_gauss_g_1).mean()), dg2_mean=float((mm.gauss_g_2 - mm.des_gauss_g_2).mean()),
    dg_std=float(dg.std()), g_std_des=float(np.r_[mm.des_gauss_g_1, mm.des_gauss_g_2].std()),
    s2n_ratio_median=float(np.median(mm.gauss_s2n / mm.des_gauss_s2n)),
    T_ratio_median=float(np.median(mm.pgauss_T / mm.des_pgauss_T)),
    # ours are not dereddened; DES's plain fluxes are
    flux_ratio_median={b: float(np.median(mm[f"pgauss_band_flux_{b}"] / mm[f"des_pgauss_band_flux_{b}_nodered"]))
                       for b in "riz"},
    unmatched_des_s2n_median=float(np.median(m.des_gauss_s2n[~ok])) if (~ok).any() else None,
)
json.dump(res, open(out + ".json", "w"), indent=1)
print(json.dumps(res, indent=1))
