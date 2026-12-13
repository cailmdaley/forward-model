"""Per tile: n, R11, R22, <g1> without and with the ghost veto (|g| junk veto off). Usage: ghost_R.py PROD LSBDIR TILE..."""
import sys
sys.path.insert(0, "shims"); sys.path.insert(0, ".")
import numpy as np
import build_cat as BC

prod, lsb, tiles = sys.argv[1], sys.argv[2], sys.argv[3:]
for t in tiles:
    line = [t]
    for g in (False, True):
        c, _ = BC.load(prod, "gauss", [t], veto=False, ghost=g, lsb_dir=lsb)
        R11 = (c["1p"]["g1"].mean() - c["1m"]["g1"].mean()) / 0.02
        R22 = (c["2p"]["g2"].mean() - c["2m"]["g2"].mean()) / 0.02
        n = {k: len(c[k]["g1"]) for k in BC.TYPES}
        asym = max(abs(n["1p"] - n["1m"]), abs(n["2p"] - n["2m"])) / n["noshear"]
        line.append("n %5d asym %.3f R %.3f %.3f g1 %+.4f" % (n["noshear"], asym, R11, R22, c["noshear"]["g1"].mean()))
    print(" | ".join(line), flush=True)
