# Residual-tile diagnostic (263.286, 255.286 on runs/sat): which exposure-CCD carries the stripe, and whether v2 shares it.
import sys; sys.path.insert(0,"shims"); sys.path.insert(0,".")
import numpy as np; from astropy.io import fits; import build_cat as BC, compare as CP
R=sys.argv[4] if len(sys.argv)>4 else "/scratch/cmurray/mdet/runs/sat"
t,E,C=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
c,_=BC.load(R,"gauss",[t],types=("noshear",),veto=False,ghost=False); ns=c["noshear"]
ep=fits.open(f"{R}/mdet_{t}.fits")["EPOCHS"].data
s=(ep["exp"]==E)&(ep["ccd"]==C); ck=set(ep["i"][s]*1000+ep["j"][s])
inn=np.array([k in ck for k in ns["cell_i"]*1000+ns["cell_j"]])
v2,_=CP.load_v2([t]); i,d=CP.match(ns["ra"],ns["dec"],v2["RA"],v2["Dec"],0.5); un=i<0
print("keys",list(ns.keys()))
for lab,m in [("in un",inn&un),("in matched",inn&~un),("out un",~inn&un),("out matched",~inn&~un)]:
    print(lab,m.sum(),"g1 %.3f g2 %.3f |g| med %.2f s2n med %.1f Tr med %.2f"%(ns["g1"][m].mean(),ns["g2"][m].mean(),np.median(np.hypot(ns["g1"][m],ns["g2"][m])),np.median(ns["s2n"][m]),np.median(ns["T_ratio"][m])))
m=inn&un
np.save(f"/scratch/cmurray/mdet/stripe_un_{t}.npy",np.c_[ns["ra"][m],ns["dec"][m],ns["g1"][m],ns["g2"][m],ns["cell_i"][m],ns["cell_j"][m]])
