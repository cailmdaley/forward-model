"""Is our 2% S/N deficit against DES the epochs? Slice by slice, our nepoch against DES's.

nepoch_<band> is a property of the slice (every object of a slice carries its coadd's epoch
count), in DES's public catalogue and in ours. For each matched pair (gate/<tag>_matched.parquet)
we look up both slices' riz epochs and ask whether the S/N ratio ours/DES follows the epoch
difference. If equal-depth epochs, S/N ~ sqrt(n_riz) for sky-limited sources, so the expected
ratio is sqrt(n_ours / n_des).

usage: python epoch_depth.py TILE [--run DIR]   (DIR holds pizza-*/ and gate/, default data/TILE)
  -> DIR/gate/epoch_depth.json
"""
import argparse
import glob
import json
import os

import fitsio
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

HERE = os.path.dirname(os.path.abspath(__file__))
B = "riz"


def per_slice(rows):
    """One row per slice: its nepoch in each band (the first row; they are equal within a slice)."""
    df = pd.DataFrame({c: np.asarray(rows[c]).astype(int) for c in ["slice_id"] + [f"nepoch_{b}" for b in B]})
    return df.drop_duplicates("slice_id").set_index("slice_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("--run")
    a = ap.parse_args()
    run = a.run or f"{HERE}/data/{a.tile}"
    cats = [c for c in sorted(glob.glob(f"{run}/pizza-*-*/{a.tile}_metadetect-v10_mdetcat_range*.fits"))
            if "-s" not in os.path.basename(os.path.dirname(c))]
    cols = ["slice_id", "mdet_step"] + [f"nepoch_{b}" for b in B]
    o = np.concatenate([fitsio.read(c, columns=cols) for c in cats])
    o = o[np.char.strip(o["mdet_step"].astype(str)) == "noshear"]
    ours = per_slice(o)
    t = ds.dataset(f"{HERE}/des_public/region/metadetect_notomo_noshear.parquet").to_table(
        columns=["slice_id"] + [f"nepoch_{b}" for b in B], filter=pc.field("tilename") == a.tile).to_pandas()
    des = per_slice(t)
    s = ours.join(des, lsuffix="_o", rsuffix="_d", how="inner")
    out = {"tile": a.tile, "run": os.path.relpath(run, HERE), "n_slices_both": len(s), "per_band": {}}
    for b in B:
        d = s[f"nepoch_{b}_o"] - s[f"nepoch_{b}_d"]
        out["per_band"][b] = {"mean_ours": s[f"nepoch_{b}_o"].mean(), "mean_des": s[f"nepoch_{b}_d"].mean(),
                              "diff_counts": {int(k): int(v) for k, v in d.value_counts().sort_index().items()}}
    s["n_o"] = sum(s[f"nepoch_{b}_o"] for b in B)
    s["n_d"] = sum(s[f"nepoch_{b}_d"] for b in B)

    m = pd.read_parquet(f"{run}/gate/gate_matched.parquet")
    m = m.join(s[["n_o", "n_d"]], on="des_slice_id", how="inner")
    m["ratio"] = m.gauss_s2n / m.des_gauss_s2n
    m["pred"] = np.sqrt(m.n_o / m.n_d)
    m["dn"] = m.n_o - m.n_d
    rows = []
    for dn, g in m.groupby("dn"):
        if len(g) < 30:
            continue
        r = g.ratio.values
        boot = [np.median(np.random.default_rng(k).choice(r, len(r))) for k in range(200)]
        rows.append(dict(dn_riz=int(dn), n_pairs=len(g), median_ratio=float(np.median(r)), err=float(np.std(boot)),
                         median_pred=float(g.pred.median())))
    out["by_riz_epoch_diff"] = rows
    out["all"] = dict(n_pairs=len(m), median_ratio=float(m.ratio.median()), median_pred=float(m.pred.median()))
    same = m[m.dn == 0]
    out["same_epochs"] = dict(n_pairs=len(same), median_ratio=float(same.ratio.median()))
    # signal or noise: pgauss flux and flux-error ratios per band, over all pairs. Not on subsets
    # with "the same epoch count as DES": those select slices by which epochs they hold, and gave
    # a spurious z noise excess on run 1.
    if "pgauss_band_flux_r" in m:
        out["flux_and_err"] = {}
        for b in B:
            g = m[m[f"des_pgauss_band_flux_{b}"] > 10 * m[f"des_pgauss_band_flux_err_{b}"]]
            f = g[f"pgauss_band_flux_{b}"] / g[f"des_pgauss_band_flux_{b}"]
            e = g[f"pgauss_band_flux_err_{b}"] / g[f"des_pgauss_band_flux_err_{b}"]
            out["flux_and_err"][b] = dict(n_pairs=len(g), median_flux_ratio=float(f.median()),
                                          median_err_ratio=float(e.median()), median_snr_ratio=float((f / e).median()))
        # does the band's S/N follow the band's own epoch difference? If every epoch had equal
        # depth, snr_ours/snr_des = sqrt(n_ours/n_des). S/N, not the flux error, since a zero-point
        # offset scales flux and error together (run 1's r flux is a flat 1.6% low). Fit
        # log(ratio) = a + s*log(pred) over all pairs: exp(a) is the ratio at equal epochs, s=1 if
        # epochs are equal-depth. by_dn subsets are selected by which epochs a slice holds: read
        # them as a picture, not a measurement.
        m2 = m.join(s[[f"nepoch_{b}_{k}" for b in B for k in "od"]], on="des_slice_id")
        out["snr_vs_band_epochs"] = {}
        for b in B:
            g = m2[(m2[f"des_pgauss_band_flux_{b}"] > 10 * m2[f"des_pgauss_band_flux_err_{b}"])
                   & (m2[f"nepoch_{b}_o"] > 0) & (m2[f"nepoch_{b}_d"] > 0)]
            e = np.log((g[f"pgauss_band_flux_{b}"] / g[f"pgauss_band_flux_err_{b}"])
                       / (g[f"des_pgauss_band_flux_{b}"] / g[f"des_pgauss_band_flux_err_{b}"])).values
            p = 0.5 * np.log(g[f"nepoch_{b}_o"] / g[f"nepoch_{b}_d"]).values
            slope, icpt = np.polyfit(p, e, 1)
            bs = np.std([np.polyfit(p[i], e[i], 1) for i in
                         (np.random.default_rng(k).integers(0, len(e), len(e)) for k in range(200))], axis=0)
            dn = (g[f"nepoch_{b}_o"] - g[f"nepoch_{b}_d"]).values
            by = {int(k): dict(n=int((dn == k).sum()), median_snr_ratio=float(np.exp(np.median(e[dn == k]))),
                               pred=float(np.exp(np.median(p[dn == k]))))
                  for k in np.unique(dn) if (dn == k).sum() >= 30}
            out["snr_vs_band_epochs"][b] = dict(
                n_pairs=len(g), frac_fewer_epochs=float((dn < 0).mean()), frac_more_epochs=float((dn > 0).mean()),
                slope=float(slope), slope_err=float(bs[0]),
                snr_ratio_at_equal_epochs=float(np.exp(icpt)), its_err=float(np.exp(icpt) * bs[1]), by_dn=by)
    with open(f"{run}/gate/epoch_depth.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
