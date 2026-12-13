"""Per tile, two runs side by side (vetoes on): n, R11, R22, <g1>, and metadetect's xi+ over 0.5-4' (means removed).
Usage: python sat_check.py RUN_A RUN_B TILE..."""
import sys
sys.path.insert(0, "/scratch/cmurray/mdet/wt/research/metadetect/shims"); sys.path.insert(0, "/scratch/cmurray/mdet/wt/research/metadetect")
import numpy as np, treecorr
import build_cat as BC
a, b, tiles = sys.argv[1], sys.argv[2], sys.argv[3:]
acc = {a: [], b: []}
for t in tiles:
    line = [t]
    for run in (a, b):
        c, _ = BC.load(run, "gauss", [t])
        R11 = (c["1p"]["g1"].mean() - c["1m"]["g1"].mean()) / 0.02
        R22 = (c["2p"]["g2"].mean() - c["2m"]["g2"].mean()) / 0.02
        ns = c["noshear"]
        g1 = ns["g1"] - ns["g1"].mean(); g2 = ns["g2"] - ns["g2"].mean()
        cat = treecorr.Catalog(ra=ns["ra"], dec=ns["dec"], g1=g1, g2=g2, ra_units="deg", dec_units="deg")
        gg = treecorr.GGCorrelation(min_sep=0.5, max_sep=4, nbins=1, sep_units="arcmin"); gg.process(cat)
        acc[run].append((len(ns["g1"]), R11, R22, ns["g1"].mean(), gg.xip[0]))
        line.append(f"n {len(ns['g1']):6d} R {R11:.3f} {R22:.3f} g1 {ns['g1'].mean():+.4f} xi {gg.xip[0]:+.2e}")
    print(" | ".join(line), flush=True)
for run in (a, b):
    v = np.array(acc[run])
    print(run, f"sum n {int(v[:,0].sum())}  mean R {v[:,1].mean():.3f} {v[:,2].mean():.3f}  n-weighted <g1> {np.average(v[:,3], weights=v[:,0]):+.4f}  "
          f"median xi {np.median(v[:,4]):.2e}  mean xi {v[:,4].mean():.2e}")
