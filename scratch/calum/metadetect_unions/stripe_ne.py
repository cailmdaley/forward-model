# Residual-tile diagnostic (263.286, 255.286 on runs/sat): which exposure-CCD carries the stripe, and whether v2 shares it.
import sys; sys.path.insert(0,"shims"); sys.path.insert(0,".")
import numpy as np; from astropy.io import fits; import build_cat as BC
R="/scratch/cmurray/mdet/runs/sat"
for t,comp,E,C in [("263.286","g1",2099946,0),("255.286","g2",2104271,1)]:
    c,_=BC.load(R,"gauss",[t],types=("noshear",),veto=False,ghost=False); ns=c["noshear"]
    f=fits.open(f"{R}/mdet_{t}.fits"); ep=f["EPOCHS"].data; ce=f["CELLS"].data
    ne={a*1000+b:n for a,b,n in zip(ce["i"],ce["j"],ce["ne"])}
    s=(ep["exp"]==E)&(ep["ccd"]==C); ck=set(ep["i"][s]*1000+ep["j"][s]); w=dict(((a*1000+b),ww) for a,b,ww in zip(ep["i"][s],ep["j"][s],ep["w"][s]))
    key=ns["cell_i"]*1000+ns["cell_j"]; g=ns[comp]
    inn=np.array([k in ck for k in key]); nek=np.array([ne.get(k,0) for k in key])
    for n in [1,2,3,4]:
        for lab,m in [("in",inn),("out",~inn)]:
            mm=m&(nek==n)
            if mm.sum()>50: print(t,lab,"ne",n,mm.sum(),"%.1f +- %.1f e-3"%(g[mm].mean()*1e3,g[mm].std()/np.sqrt(mm.sum())*1e3))
