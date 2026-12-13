"""The REX-edge selection response from the catalogue alone (census.parquet), as a check on the image sims.

legacypipe DR10.0.1 _select_model keeps EXP/DEV over the PSF/REX choice when
    x = (max(d_exp, d_dev) - d_keep) / max(12, 0.01 d_psf) > 1,   d_keep = d_rex if REX beat PSF, else d_psf.
The EXP-over-REX gain is the ellipticity's alone (REX has a free size), so near small e it scales as e^2, and
at the threshold d ln x / de = 2 / e. A shear along the major axis moves e by g cos 2phi, and the component
measured along it is c = e cos 2phi, so the e cancels:
    R_S = (1/N) sum c d[in class]/dg = 2 cos^2 2phi p(ln x = 0) -> p(ln x = 0) averaged over orientation,
p the density per class galaxy in ln x at the edge. One-sided estimate (REX galaxies are not in the sample):
the fraction of the class with 0 < ln x <= eps, over eps. The noise part of x is treated as scaling with it
(as in the magnification thread's TYPE != PSF response).

    python boundary_rex_catalogue.py census.parquet OUT.json
"""
import json, sys
import numpy as np
import pandas as pd

C = pd.read_parquet(sys.argv[1])
C = C[C.join_ok & (C.structure == 'disc')].copy()  # every size cell the census holds
rex_wins = (C.d_rex - 3) > (C.d_psf - 2)  # nparams rex 3, psf 2 (the PSF/REX step, ignoring its 1 % clause)
d_keep = np.where(rex_wins, C.d_rex, C.d_psf)
C['lnx'] = np.log(np.clip((np.maximum(C.d_exp, C.d_dev) - d_keep) / np.maximum(12.0, 0.01 * C.d_psf), 1e-9, None))
EPS = (0.1, 0.2, 0.4)
out = dict(check_all_above=float((C.lnx > 0).mean()), eps=EPS, cells={})
for (z, s), q in C.groupby(['z_bin', 's']):
    out['cells'][f'z{z}_s{s}'] = dict(n=len(q), **{f'R_S_{e}': float(((q.lnx > 0) & (q.lnx <= e)).mean() / e) for e in EPS},
                                      err_0p2=float(np.sqrt(((q.lnx > 0) & (q.lnx <= 0.2)).sum()) / len(q) / 0.2))
out['all'] = {f'R_S_{e}': float(((C.lnx > 0) & (C.lnx <= e)).mean() / e) for e in EPS}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(out, indent=1))
