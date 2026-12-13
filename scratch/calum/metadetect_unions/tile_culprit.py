"""Which exposure-CCD carries a tile's spurious shear? For each exposure-CCD in EPOCHS, the mean noshear g1, g2 of the
final-cut objects in the cells it covers against those it does not, in sigma; and for the top culprit, the faint/large
breakdown that marked the 263.286/255.286 stripes (S/N < 20, T/Tpsf > 1). Ghost veto on, as in compare.py.
Usage: tile_culprit.py RUNDIR TILE..."""
import sys
sys.path.insert(0, "shims"); sys.path.insert(0, ".")
import numpy as np
from astropy.io import fits
import build_cat as BC

R = sys.argv[1]
for t in sys.argv[2:]:
    c, _ = BC.load(R, "gauss", [t], types=("noshear",))
    ns = c["noshear"]
    ep = fits.open(f"{R}/mdet_{t}.fits")["EPOCHS"].data
    key = ns["cell_i"] * 1000 + ns["cell_j"]
    g1, g2 = ns["g1"], ns["g2"]
    sg = np.hypot(g1.std(), g2.std()) / np.sqrt(2)
    print(f"== {t}: N {len(g1)}  <g1> {g1.mean()*1e3:+.1f}  <g2> {g2.mean()*1e3:+.1f} (1e-3, +-{sg/np.sqrt(len(g1))*1e3:.1f})"
          f"  ne per cell {len(ep)/len(np.unique(ep['i']*1000+ep['j'])):.2f}")
    rows = []
    for e, cc in sorted(set(zip(ep["exp"].tolist(), ep["ccd"].tolist()))):
        s = (ep["exp"] == e) & (ep["ccd"] == cc)
        m = np.isin(key, np.unique(ep["i"][s] * 1000 + ep["j"][s]))
        if m.sum() < 200 or (~m).sum() < 200:
            continue
        d1 = g1[m].mean() - g1[~m].mean(); d2 = g2[m].mean() - g2[~m].mean()
        se = sg * np.sqrt(1 / m.sum() + 1 / (~m).sum())
        rows.append((np.hypot(d1, d2) / se, e, cc, m.sum(), d1, d2, g1[m].mean(), g2[m].mean()))
    rows.sort(reverse=True)
    for z, e, cc, n, d1, d2, m1, m2 in rows[:4]:
        print(f"   {e}/{cc:2d}: n {n:6d}  in-out dg ({d1*1e3:+6.1f},{d2*1e3:+6.1f})e-3  {z:5.1f} sigma   in <g> ({m1*1e3:+.1f},{m2*1e3:+.1f})")
    z, e, cc = rows[0][:3]
    s = (ep["exp"] == e) & (ep["ccd"] == cc)
    m = np.isin(key, np.unique(ep["i"][s] * 1000 + ep["j"][s]))
    for lab, k in (("S/N<20 & T/Tpsf>1", (ns["s2n"] < 20) & (ns["T_ratio"] > 1)), ("rest", ~((ns["s2n"] < 20) & (ns["T_ratio"] > 1)))):
        a, b = m & k, ~m & k
        area = m.sum() / max(1, (m & ~k).sum() + a.sum())
        print(f"   top CCD, {lab}: in {a.sum()} obj <g> ({g1[a].mean()*1e3:+.1f},{g2[a].mean()*1e3:+.1f})  out {b.sum()} <g> ({g1[b].mean()*1e3:+.1f},{g2[b].mean()*1e3:+.1f})"
              f"  density in/out per cell {a.sum()/len(np.unique(key[m])):.1f}/{b.sum()/max(1,len(np.unique(key[~m]))):.1f}")
