import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); sys.path.insert(0, str(HERE))
import numpy as np
from astropy.io import fits
import build_cat as BC
from validation.realdata2.masks import HspMask
M = HspMask(BC.MASK_DIR / "mask_ugriz_nside131072_n128.hsp")
M.row_bits = 8 * 131072
M._row = lambda r: M._rows.setdefault(r, np.asarray(M.h["SPARSE"].section[r * 131072:(r + 1) * 131072], np.uint8))
for t in sys.argv[1:]:
    d = fits.open(f"/scratch/cmurray/mdet/runs/prod/mdet_{t}.fits")["NOSHEAR"].data
    d = d[BC.select(d, "gauss")]
    kept = ~BC.masked(d["ra"], d["dec"]); big = kept & (d["gauss_T_ratio"] > 5); small = kept & (d["gauss_T_ratio"] < 2)
    f = M(d["ra"], d["dec"])
    print(t, f"bit 128: big {f[big].mean():.3f} small {f[small].mean():.3f} all {f.mean():.3f}")
