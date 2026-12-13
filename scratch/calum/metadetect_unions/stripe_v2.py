# Residual-tile diagnostic (263.286, 255.286 on runs/sat): which exposure-CCD carries the stripe, and whether v2 shares it.
import sys; sys.path.insert(0,"shims"); sys.path.insert(0,".")
import numpy as np; from astropy.io import fits; import build_cat as BC, compare as CP
R="/scratch/cmurray/mdet/runs/sat"
for t,comp,E,C in [("263.286","1",2099946,0),("255.286","2",2104271,1)]:
    c,_=BC.load(R,"gauss",[t],types=("noshear",),veto=False,ghost=False); ns=c["noshear"]
    ep=fits.open(f"{R}/mdet_{t}.fits")["EPOCHS"].data
    s=(ep["exp"]==E)&(ep["ccd"]==C); ck=set(ep["i"][s]*1000+ep["j"][s])
    inn=np.array([k in ck for k in ns["cell_i"]*1000+ns["cell_j"]])
    v2,_=CP.load_v2([t])
    i,d=CP.match(ns["ra"],ns["dec"],v2["RA"],v2["Dec"],0.5)
    ok=i>=0
    for lab,m in [("in",inn&ok),("out",~inn&ok)]:
        g=ns["g"+comp][m]; e=v2["e"+comp][i[m]]; p=v2["e"+comp+"_PSF"][i[m]]
        se=lambda a:a.std()/np.sqrt(len(a))*1e3
        print(t,"comp",comp,lab,m.sum(),"md %.1f+-%.1f  v2 %.1f+-%.1f  v2 e_PSF %.1f e-3"%(g.mean()*1e3,se(g),e.mean()*1e3,se(e),p.mean()*1e3))
