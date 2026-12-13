"""Per tile, unvetoed: sheared-catalogue sizes, near-line junk, response and mean shear, for two run directories."""
import sys; sys.path.insert(0,"shims"); sys.path.insert(0,".")
import numpy as np, build_cat as BC
tiles=open("/scratch/cmurray/mdet/recon_tiles.txt").read().split()
for t in tiles:
    line=[t]
    for d in sys.argv[1:]:
        c,_=BC.load(d,"gauss",[t],veto=False)
        n={k:len(c[k]["g1"]) for k in BC.TYPES}
        junk=sum((np.hypot(c[k]["g1"],c[k]["g2"])>0.95).sum() for k in BC.TYPES)
        R11=(c["1p"]["g1"].mean()-c["1m"]["g1"].mean())/0.02; R22=(c["2p"]["g2"].mean()-c["2m"]["g2"].mean())/0.02
        asym=max(abs(n["1p"]-n["1m"]),abs(n["2p"]-n["2m"]))/n["noshear"]
        line.append("n %5d asym %.3f junk %4d R %.3f %.3f g1 %+.4f"%(n["noshear"],asym,junk,R11,R22,c["noshear"]["g1"].mean()))
    print(" | ".join(line),flush=True)
