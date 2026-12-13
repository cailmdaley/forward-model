# Residual-tile diagnostic (263.286, 255.286 on runs/sat): which exposure-CCD carries the stripe, and whether v2 shares it.
import sys; sys.path.insert(0,"shims"); sys.path.insert(0,".")
import numpy as np; from astropy.io import fits; import build_cat as BC
R="/scratch/cmurray/mdet/runs/sat"
for t,comp in [("263.286","g1"),("255.286","g2")]:
    c,_=BC.load(R,"gauss",[t],types=("noshear",),veto=False,ghost=False); ns=c["noshear"]
    ep=fits.open(f"{R}/mdet_{t}.fits")["EPOCHS"].data
    key=ns["cell_i"]*1000+ns["cell_j"]; g=ns[comp]
    print(t,comp,"all",len(g),round(g.mean()*1e3,2),"+-",round(g.std()/np.sqrt(len(g))*1e3,2))
    rows=[]
    for e in np.unique(ep["exp"]):
        ck=np.unique(ep["i"][ep["exp"]==e]*1000+ep["j"][ep["exp"]==e]); m=np.isin(key,ck)
        if m.sum()<500: continue
        for cc in np.unique(ep["ccd"][ep["exp"]==e]):
            s=(ep["exp"]==e)&(ep["ccd"]==cc); ck2=np.unique(ep["i"][s]*1000+ep["j"][s]); m2=np.isin(key,ck2)
            if m2.sum()<300: continue
            mu=g[m2].mean(); se=g[m2].std()/np.sqrt(m2.sum()); rows.append((mu/se,e,cc,m2.sum(),mu*1e3,len(ck2)))
    rows.sort()
    for r in rows[:4]+rows[-3:]: print("  z %.1f exp %d ccd %d n %d mean %.1fe-3 cells %d"%r)
