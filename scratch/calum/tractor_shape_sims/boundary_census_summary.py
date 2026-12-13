"""How many LSx blue discs in the 4-8.5 kpc cells sit near DR10's EXP/SER boundary (census.parquet).

d = d_ser - max(d_exp, d_dev); SER kept when d >= 25. A one-parameter nested improvement under noise has
sd(d) ~ sqrt(2 (1 + 2 lambda)) (non-central chi2 with 1 dof), ~10 at the threshold; 'near' is reported in bands
of d and of the S/N-free pull (d - 25) / sd. Also: the SER n = 1.5 class edge and DEV-vs-EXP.

    python boundary_census_summary.py census.parquet OUT.json
"""
import json, sys
import numpy as np
import pandas as pd

C = pd.read_parquet(sys.argv[1])
C = C[C.join_ok].copy()
C['d'] = C.m_ser + 25.0
C['sd'] = np.sqrt(2 * (1 + 2 * np.clip(C.d, 0, None)))
C['pull'] = (C.d - 25) / C.sd
out = dict(n_all=len(C), structure=C.structure.value_counts().to_dict())
D = C[(C.structure == 'disc') & C.s.between(1, 4)]
out['n_disc_4_8.5kpc'] = len(D)


def bands(q):
    o = dict(n=len(q), frac_SER=float((q.TYPE == 'SER').mean()))
    for lo, hi in ((15, 35), (5, 50), (0, 75)):
        o[f'd_in_{lo}_{hi}'] = float(q.d.between(lo, hi).mean())
    for k in (1, 2):
        o[f'|pull|<{k}'] = float((q.pull.abs() < k).mean())
    o['d_quantiles_10_25_50_75_90'] = [float(x) for x in np.nanpercentile(q.d, [10, 25, 50, 75, 90])]
    ser = q[q.TYPE == 'SER']
    o['SER_n_lt1'] = float((ser.SERSIC < 1).mean()) if len(ser) else np.nan
    o['SER_n_in_1.3_1.5'] = float(ser.SERSIC.between(1.3, 1.5).mean()) if len(ser) else np.nan
    o['SER_at_lower_limit_n0.5'] = float((ser.SERSIC < 0.5 + 1e-3).mean()) if len(ser) else np.nan
    o['EXP_dev_close'] = float(((q.TYPE == 'EXP') & ((q.d_exp - q.d_dev).abs() < 25)).mean())
    o['median_snr'] = float(q.snr_r.median())
    return o


out['all_cells'] = bands(D)
out['by_z'] = {int(z): bands(q) for z, q in D.groupby('z_bin')}
out['by_cell'] = {f'z{z}_s{s}': bands(q) for (z, s), q in D.groupby(['z_bin', 's'])}
out['by_snr'] = {str(k): bands(q) for k, q in D.groupby(pd.cut(D.snr_r, [0, 100, 200, 400, 1e5]))}
out['north'] = {str(k): bands(q) for k, q in D.groupby('north')}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(out, indent=1))
