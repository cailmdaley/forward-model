"""Independent recomputation of the DES0226-0416 tile comparison (ours vs DES public).

Written from scratch; does not use match_gate.py or any gate output.
"""
import glob
import json
import numpy as np
import fitsio
import pyarrow.parquet as pq
import pyarrow.compute as pc
import healsparse
from scipy.spatial import cKDTree
from des_y6utils.mdet import _make_mdet_cuts_raw_v6, _compute_asinh_mags

TILE = "DES0226-0416"
RANGES = ["0-1000", "1000-2000", "2000-3000", "3000-4000", "4000-4500", "4500-5000",
          "5000-5500", "5500-6000", "6000-7000", "7000-8000", "8000-9000", "9000-9801"]
STEPS = ["noshear", "1p", "1m", "2p", "2m"]
CUTKW = dict(min_s2n=10, n_terr=0, min_t_ratio=0.5, max_mfrac=0.1, max_s2n=np.inf, max_t=20.0)
OUR_COLS = ["slice_id", "mdet_step", "ra", "dec", "mask_flags", "psfrec_flags", "gauss_flags",
            "pgauss_T_flags", "pgauss_band_flux_flags_g", "pgauss_band_flux_flags_r",
            "pgauss_band_flux_flags_i", "pgauss_band_flux_flags_z", "shear_bands", "pgauss_s2n",
            "gauss_s2n", "mfrac", "pgauss_band_flux_g", "pgauss_band_flux_r", "pgauss_band_flux_i",
            "pgauss_band_flux_z", "pgauss_T", "pgauss_T_err", "gauss_T_ratio", "gauss_T_err",
            "gauss_psf_T", "gauss_g_1", "gauss_g_2"]
DES_COLS = ["ra", "dec", "gauss_g_1", "gauss_g_2", "gauss_s2n", "pgauss_band_flux_i",
            "pgauss_band_flux_i_nodered", "pgauss_band_flux_g_nodered", "pgauss_band_flux_r_nodered",
            "pgauss_band_flux_z_nodered", "slice_id", "tilename", "mfrac", "gauss_T_ratio",
            "gauss_psf_T"]

out = {}

# ---------------- ours ----------------
files = []
for r in RANGES:
    f = glob.glob(f"data/{TILE}/pizza-{r}/{TILE}_metadetect-v10_mdetcat_range*.fits")
    assert len(f) == 1, (r, f)
    files.append(f[0])
parts = [fitsio.read(f, columns=OUR_COLS, ext="cat") for f in files]
ours_all = np.concatenate(parts)
ours_all["mdet_step"] = np.char.strip(ours_all["mdet_step"])
ours_all["shear_bands"] = np.char.strip(ours_all["shear_bands"])
print("ours raw rows", len(ours_all), "steps", np.unique(ours_all["mdet_step"], return_counts=True))
print("shear_bands values", np.unique(ours_all["shear_bands"], return_counts=True))
print("slice_id range", ours_all["slice_id"].min(), ours_all["slice_id"].max(),
      "n unique", len(np.unique(ours_all["slice_id"])))

dedup = (ours_all["mask_flags"] & (2**3 | 2**4)) == 0
ours_dd = ours_all[dedup]
print("after bit 3|4 dedup", len(ours_dd))

print("reading joint mask")
hmap = healsparse.HealSparseMap.read("des_public/masks/jointmask_DESY6_2024-06-04.hsp")

ours = {}
for s in STEPS:
    d = ours_dd[ours_dd["mdet_step"] == s]
    mcut = _make_mdet_cuts_raw_v6(d, **CUTKW)
    mmask = hmap.get_values_pos(d["ra"], d["dec"], valid_mask=True)
    keep = mcut & mmask
    print(f"ours {s}: dedup {len(d)} cuts {mcut.sum()} mask {mmask.sum()} both {keep.sum()}")
    ours[s] = d[keep]
    out[f"ours_n_{s}"] = int(keep.sum())

# ---------------- DES ----------------
des = {}
for s in STEPS:
    t = pq.read_table(f"des_public/region/metadetect_notomo_{s}.parquet", columns=DES_COLS,
                      filters=[("tilename", "=", TILE)])
    des[s] = {c: t.column(c).to_numpy() for c in DES_COLS if c != "tilename"}
    out[f"des_n_{s}"] = int(t.num_rows)
    print(f"DES {s}: {t.num_rows}")

# DES objects should all be inside the joint mask too
dn = des["noshear"]
inm = hmap.get_values_pos(dn["ra"], dn["dec"], valid_mask=True)
out["des_noshear_frac_in_jointmask"] = float(inm.mean())

# raw-flux check
mag_i_nodered = _compute_asinh_mags(dn["pgauss_band_flux_i_nodered"], 2)
mag_i_dered = _compute_asinh_mags(dn["pgauss_band_flux_i"], 2)
out["des_n_magi_nodered_ge_24.7"] = int(np.sum(mag_i_nodered >= 24.7))
out["des_n_magi_dered_ge_24.7"] = int(np.sum(mag_i_dered >= 24.7))
out["des_max_magi_nodered"] = float(np.nanmax(mag_i_nodered))
out["des_max_magi_dered"] = float(np.nanmax(mag_i_dered))
for b, k in zip("grz", [0, 1, 3]):
    m = _compute_asinh_mags(dn[f"pgauss_band_flux_{b}_nodered"], k)
    out[f"des_max_mag{b}_nodered"] = float(np.nanmax(m))
out["des_min_gauss_s2n"] = float(dn["gauss_s2n"].min())
out["des_max_mfrac"] = float(dn["mfrac"].max())

# ---------------- matching ----------------
def unitvec(ra, dec):
    ra = np.radians(ra); dec = np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

R1 = 2 * np.sin(np.radians(1.0 / 3600) / 2)  # chord length for 1 arcsec
o = ours["noshear"]
ND = len(dn["ra"])
xo = unitvec(o["ra"], o["dec"]); xd = unitvec(dn["ra"], dn["dec"])
to = cKDTree(xo); td = cKDTree(xd)
d_do, i_do = to.query(xd, k=1)  # for each DES, nearest ours
d_od, i_od = td.query(xo, k=1)  # for each ours, nearest DES
des_has = d_do < R1
ours_has = d_od < R1
out["N_ours"] = len(o); out["N_des"] = ND; out["ratio_ours_over_des"] = len(o) / ND
out["frac_des_with_ours_1as"] = float(des_has.mean())
out["frac_ours_with_des_1as"] = float(ours_has.mean())

# mutual nearest pairs within 1"
jd = np.arange(ND)
mutual = des_has & (i_od[i_do] == jd)
pd_ = jd[mutual]; po = i_do[mutual]
out["n_mutual_pairs"] = int(mutual.sum())
sep_as = np.degrees(2 * np.arcsin(d_do[mutual] / 2)) * 3600
out["pair_sep_median_arcsec"] = float(np.median(sep_as))
for c in ["gauss_g_1", "gauss_g_2"]:
    diff = o[c][po] - dn[c][pd_]
    out[f"mean_diff_{c}"] = float(diff.mean())
    out[f"se_diff_{c}"] = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    out[f"median_diff_{c}"] = float(np.median(diff))
    out[f"mean_ours_{c}_pairs"] = float(o[c][po].mean())
    out[f"mean_des_{c}_pairs"] = float(dn[c][pd_].mean())
    out[f"corr_{c}_pairs"] = float(np.corrcoef(o[c][po], dn[c][pd_])[0, 1])
rs = o["gauss_s2n"][po] / dn["gauss_s2n"][pd_]
out["median_s2n_ratio_ours_over_des"] = float(np.median(rs))
out["s2n_ratio_p16_p84"] = [float(np.percentile(rs, 16)), float(np.percentile(rs, 84))]

# ---------------- response ----------------
def resp(cat):
    g1p = cat["1p"]["gauss_g_1"].mean(); g1m = cat["1m"]["gauss_g_1"].mean()
    g2p = cat["2p"]["gauss_g_2"].mean(); g2m = cat["2m"]["gauss_g_2"].mean()
    return (g1p - g1m) / 0.02, (g2p - g2m) / 0.02

r11o, r22o = resp(ours); r11d, r22d = resp(des)
out.update(R11_ours=float(r11o), R22_ours=float(r22o), R11_des=float(r11d), R22_des=float(r22d))
# also: mean shear (noshear) corrected by response
out["mean_g1_ours_noshear"] = float(ours["noshear"]["gauss_g_1"].mean())
out["mean_g2_ours_noshear"] = float(ours["noshear"]["gauss_g_2"].mean())
out["mean_g1_des_noshear"] = float(dn["gauss_g_1"].mean())
out["mean_g2_des_noshear"] = float(dn["gauss_g_2"].mean())
# slices with no rows at all in ours vs DES objects there
missing = np.setdiff1d(np.arange(9801), np.unique(ours_all["slice_id"]))
out["ours_n_slices_with_no_rows"] = int(len(missing))
out["ours_missing_slices"] = missing.tolist()
out["des_noshear_in_missing_slices"] = int(np.isin(dn["slice_id"], missing).sum())
out["des_noshear_matched_frac_in_missing_slices"] = float(des_has[np.isin(dn["slice_id"], missing)].mean()) if np.isin(dn["slice_id"], missing).any() else None
# DES slice_id coverage, for sanity
out["des_slice_id_min_max"] = [int(dn["slice_id"].min()), int(dn["slice_id"].max())]

print(json.dumps(out, indent=1))
with open("verify/indep_gate_result.json", "w") as f:
    json.dump(out, f, indent=1)
