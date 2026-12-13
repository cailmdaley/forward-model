import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
from astropy.io import fits
import build_cat as BC
from validation.realdata2.masks import HspMask
masks = {b: HspMask(BC.MASK_DIR / f"mask_ugriz_nside131072_n{b}.hsp") for b in (256,1024,2048)}
for t in sys.argv[1:]:
    d = fits.open(f"/scratch/cmurray/mdet/runs/prod/mdet_{t}.fits")["NOSHEAR"].data
    d = d[BC.select(d, "gauss")]
    kept = ~BC.masked(d["ra"], d["dec"])
    big = kept & (d["gauss_T_ratio"] > 5)
    small = kept & (d["gauss_T_ratio"] < 2)
    print(t, "kept", kept.sum(), "big", big.sum())
    for b, M in masks.items():
        f = M(d["ra"], d["dec"])
        print(f"  bit {b:5d}: big {f[big].mean():.3f}  small {f[small].mean():.3f}  all-selected {f.mean():.3f}")
