"""Same-galaxy bin differences (--same truths) on (res, S/N) cells kept as disc-class kernels in every bin of
that galaxy, so the paired difference does not depend on which cells each bin kept. Refit kernels only.

    DESW=... python check_common_cells.py --grid <grid>_multi.jsonl --truth <dir> --v2 <v2 jsonl...>
"""
import argparse
import json
import numpy as np
import analyse as A
from analyse_real import load_real

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--grid', required=True)
    p.add_argument('--truth', required=True)
    p.add_argument('--v2', nargs='+', required=True)
    p.add_argument('--brick', default='0267p062')
    a = p.parse_args()
    meta = {m['ident']: m for m in json.load(open(f'{a.truth}/meta.json'))}
    M, _, _ = load_real(a.grid)
    v2, _ = A.load(a.v2)
    an = v2[(v2.brick == a.brick) & (v2.struct == 'exp_q50')].set_index(['res', 'snr'])
    M = M[M.k.notna() & (M.cls0 == 'disc') & M.aK.notna()].copy()
    M['aK_exp'] = [float(an.aK.get((r, s), np.nan)) for r, s in zip(M.res, M.snr)]
    M['dln'] = np.log(M.aK / M.aK_exp)
    M['gal'] = M.ident.map(lambda i: (meta[i]['field'], meta[i]['hst_id']))
    M['zbin'] = M.ident.map(lambda i: meta[i]['zbin'])
    W = M.pivot_table(index=['gal', 'res', 'snr'], columns='zbin', values='dln').dropna()  # kept in every bin
    for name, sel in (('small', W.index.get_level_values('res') <= 1.0), ('large', W.index.get_level_values('res') >= 2.0)):
        q = W[sel]
        g = q.groupby(level='gal').median()
        for b1, b2 in ((0, 1), (1, 2), (0, 2)):
            d = g[b2] - g[b1]
            print(f'{name} z{b2}-z{b1}: {100 * d.mean():+.2f} +- {100 * d.std() / np.sqrt(len(d)):.2f} %  ({len(d)} galaxies, {len(q)} common cells)')
