"""Is PSFEx wrong on the two edge CCDs that carry the stripes (2099946/0 on 263.286, 2104271/1 on 255.286)?
Per exposure-CCD mean star-minus-PSFEx residual in HSM g and fractional T, for the suspects against a reference
distribution of every CCD in a random sample of exposures (and the same CCD number in other exposures).
Usage: stripe_starres.py [NEXP]"""
import sys, json, h5py, numpy as np
SPP = "/project/def-mjhudson/cdaley/sp-products/latest/full_starcat_latest.hdf5"
SUS = {("2099946", 0): "263.286", ("2104271", 1): "255.286"}
nexp = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rows = []
def stats(d):
    dg1 = d["HSM_G1_STAR"] - d["HSM_G1_PSF"]; dg2 = d["HSM_G2_STAR"] - d["HSM_G2_PSF"]
    dT = (d["HSM_T_STAR"] - d["HSM_T_PSF"]) / d["HSM_T_PSF"]
    n = len(d)
    return dict(n=n, dg1=float(dg1.mean()), dg2=float(dg2.mean()), dT=float(np.median(dT)),
                e1=float(d["HSM_G1_PSF"].mean()), e2=float(d["HSM_G2_PSF"].mean()),
                sdg=float(np.hypot(dg1.std(), dg2.std()) / np.sqrt(2 * max(n, 1))))
with h5py.File(SPP, "r") as f:
    g = f["exposures"]; ks = list(g)
    rng = np.random.default_rng(1)
    pick = set(rng.choice(ks, min(nexp, len(ks)), replace=False).tolist()) | {e for e, _ in SUS}
    for e in pick:
        d = g[e][...]
        d = d[(d["HSM_FLAG_PSF"] == 0) & (d["HSM_FLAG_STAR"] == 0)]
        for c in np.unique(d["CCD_NB"]):
            dd = d[d["CCD_NB"] == c]
            if len(dd) < 5: continue
            r = stats(dd); r.update(exp=e, ccd=int(c)); rows.append(r)
            if (e, int(c)) in SUS:
                for acc in (0, 1):
                    da = dd[dd["ACCEPTED"] == acc]
                    if len(da) >= 3: print(e, c, "ACCEPTED", acc, json.dumps(stats(da)))
dg = np.array([np.hypot(r["dg1"], r["dg2"]) for r in rows]); dT = np.array([r["dT"] for r in rows])
ccd = np.array([r["ccd"] for r in rows]); n = np.array([r["n"] for r in rows])
print(f"reference: {len(rows)} exposure-CCDs, median n {np.median(n):.0f}")
print(f"|<dg>| percentiles 50/90/99/99.9: {np.percentile(dg,[50,90,99,99.9]).round(4).tolist()}")
print(f"dT/T percentiles 1/50/99: {np.percentile(dT,[1,50,99]).round(4).tolist()}")
for (e, c), t in SUS.items():
    r = [x for x in rows if x["exp"] == e and x["ccd"] == c][0]
    a = np.hypot(r["dg1"], r["dg2"])
    same = dg[ccd == c]
    print(f"{t} {e}/{c}: n={r['n']} <dg>=({r['dg1']:+.4f},{r['dg2']:+.4f}) +- {r['sdg']:.4f} |<dg>|={a:.4f} "
          f"rank {100*(dg<a).mean():.1f}% of all, {100*(same<a).mean():.1f}% of CCD {c}; dT/T={r['dT']:+.4f}; "
          f"PSF e=({r['e1']:+.3f},{r['e2']:+.3f})")
    others = [x for x in rows if x["exp"] == e]
    print("   same exposure, other CCDs |<dg>| median", np.median([np.hypot(x["dg1"], x["dg2"]) for x in others]).round(4))
