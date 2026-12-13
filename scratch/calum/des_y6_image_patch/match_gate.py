"""Score the image-patch gate on one tile: our metadetection catalogue, with DES's cuts, against DES's.

Ours: every array chunk's catalogue of the tile, home copies only (not MASK_SLICEDUPE/TILEDUPE),
with DES's raw v6 source cuts (des_y6utils.mdet._make_mdet_cuts_raw_v6 with v6's arguments) and
the public Y6 joint mask, which is what DES's public catalogue carries. The v6 cuts' own
mdet mask (BNL only, unreachable so far) is replaced by the joint mask; say so beside the result.
DES: the public no-tomography catalogue (every object passing DES's cuts, binned or not).

Gate numbers (constitution): objects match to >98% both ways; counts within 1%; mean response
within 0.5%; shape difference zero mean within its error. Response is per catalogue, from the
sheared steps with the same cuts: R11 = (<g1>_1p - <g1>_1m) / 0.02, likewise R22.

usage: python match_gate.py TILE [--radius ARCSEC] [--null SEED] [--run DIR]
  -> DIR/gate/ (DIR default data/TILE): gate.json (against DES) or null-sSEED.json (against our own second seed)
"""
import argparse
import glob
import json
import os
import re

import fitsio
import healsparse
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from des_y6utils.mdet import _compute_asinh_mags, _compute_dered_flux_fac, _make_mdet_cuts_raw_v6
from scipy.spatial import cKDTree
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = dict(min_s2n=10, n_terr=0, min_t_ratio=0.5, max_mfrac=0.1, max_s2n=np.inf, max_t=20.0)
STEPS = ["noshear", "1p", "1m", "2p", "2m"]
DUPE = 2**3 | 2**4


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def ebv_from_des(des_noshear):
    """E(B-V) at DES's objects, exactly as DES dereddened them (SFD 4096, i-band coefficient 1.196).

    The SFD healsparse map des_y6utils reads is served only from BNL, unreachable so far; the
    public catalogue carries both fluxes, so the map value at each DES object is recoverable.
    """
    d = des_noshear
    ok = (d.pgauss_band_flux_i > 0) & (d.pgauss_band_flux_i_nodered > 0)
    ebv = 2.5 * np.log10(d.pgauss_band_flux_i[ok] / d.pgauss_band_flux_i_nodered[ok]) / 1.196
    return cKDTree(unit(d.ra.values[ok], d.dec.values[ok])), ebv.values


def deredden(d, tree, ebv):
    """des_y6utils.mdet.add_extinction_correction_columns, with E(B-V) from the nearest DES object."""
    _, j = tree.query(unit(d["ra"], d["dec"]))
    for k, b in enumerate("griz"):
        fac = _compute_dered_flux_fac(k, ebv[j])
        d[f"pgauss_band_flux_{b}"] *= fac
        d[f"pgauss_band_flux_err_{b}"] *= fac
    return d


def ours(tile, run, jmask, tree, ebv, dered, seed=None):
    # griz runs (riz tests are named metadetect-v10-riz); the tile seed, or pizza-*-sSEED for another
    cats = sorted(glob.glob(f"{run}/pizza-*-*/{tile}_metadetect-v10_mdetcat_range*.fits"))
    dirs = [os.path.basename(os.path.dirname(c)) for c in cats]
    cats = [c for c, dname in zip(cats, dirs)
            if (dname.endswith(f"-s{seed}") if seed else "-s" not in dname)]
    d = np.concatenate([fitsio.read(c) for c in cats])
    sl = np.unique(d["slice_id"])
    per = [np.unique(fitsio.read(c, columns=["slice_id"])["slice_id"]) for c in cats]
    assert sum(len(p) for p in per) == len(sl), "slice ranges overlap: " + ", ".join(cats)
    d = d[(d["mask_flags"] & DUPE) == 0]
    if dered:
        d = deredden(d, tree, ebv)
    keep = _make_mdet_cuts_raw_v6(d, **V6) & jmask.get_values_pos(d["ra"], d["dec"], valid_mask=True)
    raw = d[np.char.strip(d["mdet_step"].astype(str)) == "noshear"]  # before cuts, for the diagnosis
    d = d[keep]
    step = np.char.strip(d["mdet_step"].astype(str))
    ranges = []
    for c in cats:
        a0, a1 = re.search(r"range(\d+)-(\d+)", c).groups()
        ranges.append((int(a0), int(a1) + 1))
    return {s: d[step == s] for s in STEPS}, cats, len(sl), ranges, raw


def des(tile):
    out = {}
    for s in STEPS:
        t = ds.dataset(f"{HERE}/des_public/region/metadetect_notomo_{s}.parquet").to_table(
            filter=pc.field("tilename") == tile)
        out[s] = t.to_pandas()
    return out


def response(c, drop=None, block=500):
    """R11, R22 from the sheared steps; drop=k leaves out slice block k (for the jackknife)."""
    def m(step, col):
        x = c[step]
        sid = np.asarray(x["slice_id"])
        keep = np.ones(len(sid), bool) if drop is None else (sid // block != drop)
        return np.mean(np.asarray(x[col])[keep])
    return (m("1p", "gauss_g_1") - m("1m", "gauss_g_1")) / 0.02, (m("2p", "gauss_g_2") - m("2m", "gauss_g_2")) / 0.02


def jackknife(o, d, nblock=20):
    """Jackknife over slice blocks of R11, R22 and R_ratio (blocks in common to both catalogues)."""
    rows = []
    for k in range(nblock):
        ro, rd = response(o, k), response(d, k)
        rows.append([ro[0] - rd[0], ro[1] - rd[1], (ro[0] + ro[1]) / (rd[0] + rd[1])])
    rows = np.array(rows)
    return np.sqrt((nblock - 1) / nblock * ((rows - rows.mean(0)) ** 2).sum(0))


def why_unmatched(dn, m_do, raw, jmask, radius):
    """For DES objects with no counterpart in our cut catalogue: is there one before cuts, and which cut drops it."""
    u = dn[~m_do]
    dd, j = cKDTree(unit(raw["ra"], raw["dec"])).query(unit(u.ra.values, u.dec.values))
    found = dd < np.radians(radius / 3600)
    c = raw[j[found]]
    mag_i = _compute_asinh_mags(c["pgauss_band_flux_i"], 2)
    tests = [("flags", (c["gauss_flags"] != 0) | (c["pgauss_T_flags"] != 0) | (c["mask_flags"] != 0)
              | (c["psfrec_flags"] != 0) | np.any([c[f"pgauss_band_flux_flags_{b}"] != 0 for b in "griz"], 0)),
             ("s2n<10", c["gauss_s2n"] <= 10), ("T_ratio<0.5", c["gauss_T_ratio"] < 0.5),
             ("mfrac>=0.1", c["mfrac"] >= 0.1), ("i>=24.7", ~(mag_i < 24.7)),
             ("joint mask", ~jmask.get_values_pos(c["ra"], c["dec"], valid_mask=True))]
    first = np.full(len(c), "other v6 cut", dtype=object)
    for name, t in tests[::-1]:
        first[t] = name
    out = {"n_unmatched": int(len(u)), "no_detection_within_radius": int((~found).sum())}
    out.update({k: int(v) for k, v in zip(*np.unique(first, return_counts=True))})
    near = {"s2n 10-12": int(((c["gauss_s2n"] > 10) & (c["gauss_s2n"] < 12)).sum()),
            "T_ratio 0.5-0.6": int(((c["gauss_T_ratio"] >= 0.5) & (c["gauss_T_ratio"] < 0.6)).sum())}
    return out, near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--run", help="directory holding the pizza-*/ outputs (default data/TILE); writes DIR/gate/")
    # DES cut on dereddened fluxes: the public catalogue's dereddened i reaches 24.698 against the
    # 24.7 limit while its raw i reaches 24.729, and raw g and z also exceed their limits
    ap.add_argument("--raw", dest="dered", action="store_false", help="cut on raw fluxes instead")
    ap.add_argument("--null", metavar="SEED", help="score ours against our own run with coadd seed SEED, "
                    "in place of DES: the noise-realisation null for every gate number")
    a = ap.parse_args()
    run = os.path.abspath(a.run or f"{DATA}/{a.tile}")
    jmask = healsparse.HealSparseMap.read(f"{HERE}/des_public/masks/jointmask_DESY6_2024-06-04.hsp")
    d = des(a.tile)
    tree, ebv = ebv_from_des(d["noshear"])
    o, cats, nslice, ranges, raw = ours(a.tile, run, jmask, tree, ebv, a.dered)
    if a.null:
        o2, cats2, _, ranges2, _ = ours(a.tile, run, jmask, tree, ebv, a.dered, seed=a.null)
        cov = lambda rr, sid: np.any([(sid >= a0) & (sid < a1) for a0, a1 in rr], 0)
        both = np.arange(9801)[cov(ranges, np.arange(9801)) & cov(ranges2, np.arange(9801))]
        # contiguous runs of slices covered by both runs, as (start, stop) ranges
        brk = np.flatnonzero(np.diff(both) != 1)
        common = [(int(a0), int(a1) + 1) for a0, a1 in zip(np.r_[both[0], both[brk + 1]], np.r_[both[brk], both[-1]])]
        d = {s: pd.DataFrame({c: o2[s][c].astype(o2[s][c].dtype.newbyteorder("="))
                              for c in ["ra", "dec", "slice_id", "gauss_g_1", "gauss_g_2", "gauss_s2n",
                                        "gauss_T_ratio"] + [f"pgauss_band_flux{e}_{b}" for b in "riz"
                                                            for e in ("", "_err")]}).assign(
            pgauss_band_flux_i_nodered=lambda x: x.pgauss_band_flux_i) for s in STEPS}
        keep = lambda arr: np.any([(arr["slice_id"] >= a0) & (arr["slice_id"] < a1) for a0, a1 in common], 0)
        o = {s: o[s][keep(o[s])] for s in STEPS}
        raw = raw[keep(raw)]
        ranges = common
    # DES restricted to the slices our catalogues cover
    for s in STEPS:
        inr = np.zeros(len(d[s]), bool)
        for a0, a1 in ranges:
            inr |= (d[s].slice_id.values >= a0) & (d[s].slice_id.values < a1)
        d[s] = d[s][inr]
    # were DES's magnitude cuts made on dereddened fluxes? then some raw i mags exceed 24.7
    raw_i = _compute_asinh_mags(d["noshear"].pgauss_band_flux_i_nodered.values, 2)
    on, dn = o["noshear"], d["noshear"]
    uo, ud = unit(on["ra"], on["dec"]), unit(dn.ra.values, dn.dec.values)
    r = np.radians(a.radius / 3600)
    d_do, j_do = cKDTree(uo).query(ud)
    d_od, j_od = cKDTree(ud).query(uo)
    m_do, m_od = d_do < r, d_od < r
    # mutual nearest pairs
    mutual = m_do & (j_od[j_do] == np.arange(len(dn)))
    # fluxes and their errors split an S/N difference into signal and noise
    pcols = ["ra", "dec", "gauss_g_1", "gauss_g_2", "gauss_s2n", "gauss_T_ratio", "slice_id"] + [
        f"pgauss_band_flux{e}_{b}" for b in "riz" for e in ("", "_err")]
    pairs = pd.DataFrame({"des_" + c: dn[c].values[mutual] for c in pcols})
    for c in pcols:
        pairs[c] = on[c][j_do[mutual]]
    tag = f"null-s{a.null}" if a.null else "gate"
    os.makedirs(f"{run}/gate", exist_ok=True)
    pairs.to_parquet(f"{run}/gate/{tag}_matched.parquet")
    dg1 = pairs.gauss_g_1 - pairs.des_gauss_g_1
    dg2 = pairs.gauss_g_2 - pairs.des_gauss_g_2
    ro, rd = response(o), response(d)
    je = jackknife(o, d)
    why, near = why_unmatched(dn, m_do, raw, jmask, a.radius)
    res = dict(
        tile=a.tile, n_slices_with_objects=nslice, catalogues=[os.path.relpath(c, HERE) for c in cats], radius_arcsec=a.radius,
        cuts=("des_y6utils raw v6 on " + ("dereddened (E(B-V) from DES's flux ratios)" if a.dered else "raw")
              + " fluxes + public joint mask (v6's own mdet mask not used)"),
        slice_ranges=ranges,
        des_frac_raw_i_fainter_than_24p7=float((raw_i >= 24.7).mean()), ebv_median=float(np.median(ebv)),
        n_ours=len(on), n_des=len(dn), count_ratio=len(on) / len(dn),
        frac_des_matched=float(m_do.mean()), frac_ours_matched=float(m_od.mean()), n_mutual=int(mutual.sum()),
        dg1_mean=float(dg1.mean()), dg2_mean=float(dg2.mean()),
        dg_mean_err=float(np.r_[dg1, dg2].std() / np.sqrt(len(dg1))),
        R11_ours=ro[0], R22_ours=ro[1], R11_des=rd[0], R22_des=rd[1],
        R_ratio=float((ro[0] + ro[1]) / (rd[0] + rd[1])),
        jackknife_err=dict(dR11=float(je[0]), dR22=float(je[1]), R_ratio=float(je[2])),
        des_unmatched_first_failed_cut=why, des_unmatched_counterpart_near_cut_edge=near,
        s2n_ratio_median=float(np.median(pairs.gauss_s2n / pairs.des_gauss_s2n)),
        gate=dict(match_both_ways_gt98=bool(m_do.mean() > 0.98 and m_od.mean() > 0.98),
                  counts_within_1pct=bool(abs(len(on) / len(dn) - 1) < 0.01),
                  response_within_0p5pct=bool(abs((ro[0] + ro[1]) / (rd[0] + rd[1]) - 1) < 0.005)),
    )
    res["reference"] = f"ours, coadd seed {a.null}" if a.null else "DES public no-tomo catalogue"
    json.dump(res, open(f"{run}/gate/{tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
