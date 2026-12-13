"""Does the per-bin CANDELS kernel track the galaxy's own redshift z_C (evolution) or the LSx bin z_L
(rest-frame bands, the sample)? Joins analyse_candels' galaxy_aK_vs_exp.csv from several truth sets
(each galaxy's median ln(a_K / a_K,exp disc) over its kept disc kernels) and fits
    dln = c0 + c_C (z_C - 0.8) + c_L (z_L - 0.263)
with a bootstrap over HST galaxies (a galaxy that fills several bins is resampled as one). The --same set
gives the z_L effect alone, paired by galaxy.

    python candels_zc_zl.py --sets sf=<dir>/galaxy_aK_vs_exp.csv s125=... zc08=... --out <json>
"""
import argparse
import json
import numpy as np
import pandas as pd


Y = 'dln'


def fit(G):
    G = G[G[Y].notna()]
    X = np.column_stack([np.ones(len(G)), G.z_C - 0.8, G.z_L - 0.263])
    return np.linalg.lstsq(X, G[Y].to_numpy(), rcond=None)[0]


def boot(G, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = G.gal.unique()
    grp = {k: G[G.gal == k] for k in keys}
    cf = [fit(pd.concat([grp[k] for k in rng.choice(keys, len(keys))])) for _ in range(n)]
    return np.std(cf, 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sets', nargs='+', required=True, help='name=path')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    parts = []
    for s in a.sets:
        name, path = s.split('=', 1)
        G = pd.read_csv(path)
        G['set'] = name
        G['field'] = G['field'].fillna('COSMOS')
        G['hst_id'] = G['hst_id'].fillna(G.ident % 100000).astype(int)
        parts.append(G)
    G = pd.concat(parts, ignore_index=True)
    G['gal'] = G.field + ':' + G.hst_id.astype(str)
    G['tilt'] = G.dln_large - G.dln_small  # how much steeper a_K rises with res than the exp disc's
    res = {}
    for Y in ('dln', 'dln_small', 'dln_large', 'tilt'):  # module-level loop: fit() reads this Y
        out = dict(n=int(len(G)), n_galaxies=int(G.gal.nunique()))
        out['by_set_bin'] = {f'{s}/z{int(b)}': dict(n=int(len(q)), mean=float(q[Y].mean()), sem=float(q[Y].std() / np.sqrt(q[Y].notna().sum())),
                                                   z_C=float(q.z_C.median()), stretch=float(q.stretch.median()))
                             for (s, b), q in G.groupby(['set', 'zbin'])}
        cf, err = fit(G), boot(G)
        out['joint'] = dict(names=['c0 (z_C 0.8, z_L 0.263)', 'c_C', 'c_L'], coef=cf.tolist(), err=err.tolist())
        for s, q in G.groupby('set'):
            if q.z_L.nunique() > 1 and q.z_C.std() > 0.02:
                c, e = fit(q), boot(q, 1000)
                out[f'fit_{s}'] = dict(coef=c.tolist(), err=e.tolist())
        # same galaxies in several bins: paired bin differences (z_L alone)
        sm = G[G.groupby(['set', 'gal']).zbin.transform('nunique') > 1]
        if len(sm):
            W = sm.pivot_table(index=['set', 'gal'], columns='zbin', values=Y)
            pr = {}
            for b1, b2 in ((0, 1), (1, 2), (0, 2)):
                if b1 in W and b2 in W:
                    d = (W[b2] - W[b1]).dropna()
                    pr[f'z{b2}-z{b1}'] = dict(n=int(len(d)), mean=float(d.mean()), sem=float(d.std() / np.sqrt(len(d))))
            out['same_galaxy_bin_differences'] = pr
        res[Y] = out
    out = res
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))
