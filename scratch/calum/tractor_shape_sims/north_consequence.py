"""The consequence fits (analyse.consequence) with north galaxies on the DECaLS brick nearest their seeing
(as grid v2) and on the DR9 north brick 1493p527, for the structures simulated there.

    DESW=runs/desweight_v2.json python north_consequence.py runs/grid_v2_decals.jsonl runs/grid_v2_des.jsonl --north runs/grid_north.jsonl --out <dir>
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import analyse as A

p = argparse.ArgumentParser()
p.add_argument('grid', nargs='+')
p.add_argument('--north', required=True)
p.add_argument('--out', required=True)
p.add_argument('--cat', default='/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
p.add_argument('--szd', default='/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json')
a = p.parse_args()
cat = pd.read_parquet(a.cat)
north = A.is_north(cat.ra, cat.dec)
sel = (cat.colour_tilt == 'blue') & cat.has_shape.astype(bool) & (cat.structure == 'disc') & cat.z_bin.isin([0, 1, 2])
print('north fraction of the blue discs: %.3f' % north[sel.to_numpy()].mean())
df0, _ = A.load(a.grid)
dfn, _ = A.load([a.north])
dfn = dfn[dfn.brick == A.NORTH_BRICK]
summ = {}
for struct in sorted(dfn.struct.unique()):
    res = {}
    for tag, df in (('decals_only', df0), ('with_north', pd.concat([df0, dfn], ignore_index=True))):
        out = Path(a.out) / tag
        out.mkdir(parents=True, exist_ok=True)
        D, fits = A.consequence(df, cat, a.szd, out, struct)
        res[tag] = dict(chi2={m: round(f['chi2'], 2) for m, f in fits.items()}, aK=D.aK.round(4).tolist(),
                        Rtot=D.Rtot.round(4).tolist(), pred_size=np.round(fits['size']['pred'], 5).tolist(),
                        pred_location=np.round(fits['location']['pred'], 5).tolist(),
                        dln_a_des_tr=D['dln_a_des_tr'].round(4).tolist() if 'dln_a_des_tr' in D else None)
    d, w = res['decals_only'], res['with_north']
    res['shift'] = dict(dlnaK_cells=np.round(np.log(np.array(w['aK']) / np.array(d['aK'])), 4).tolist(),
                        dRtot_cells=np.round(np.array(w['Rtot']) - np.array(d['Rtot']), 4).tolist())
    summ[struct] = res
json.dump(summ, open(Path(a.out) / 'north_consequence.json', 'w'), indent=1)
for s, r in summ.items():
    print(s, 'chi2 decals_only', r['decals_only']['chi2'], 'with_north', r['with_north']['chi2'])
    print('  dln aK per cell', r['shift']['dlnaK_cells'])
    print('  dRtot per cell', r['shift']['dRtot_cells'])
