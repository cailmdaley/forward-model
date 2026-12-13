"""Summarise boundary.py: does DR10's EXP/SER choice add only scatter, or a bias, to the shape response?

Per pair (same noise, reduced shear +g and -g along the major axis, dir 0, or at 45 deg, dir 1), with c the
ellipticity component along the shear (e1g for dir 0, e2g for dir 1) in the galaxy frame:
  R_sel  = (c_+ - c_-) / 2g / C      each side with the model DR10 chose for it (the catalogue)
  R_fix  = the same, both sides with the model chosen for the unsheared fit (forced fits from one_blob)
  R_exp, R_ser = both sides forced EXP, forced SER
C = 1 - e0^2 (dir 0), 1 + e0^2 (dir 1), e0 the noiseless catalogue |e|: the catalogue-level ellipse response.
R_sel - R_fix is the jump term: shear-driven type changes times the EXP-SER shape difference.
  dP_SER/dg = ([SER at +g] - [SER at -g]) / 2g, and its predicted bias dP_SER/dg x (c_SER - c_EXP) / C.
Only pairs with both sides in the LSx disc class (EXP, or SER n < 1.5) enter R_sel, R_fix and the jump term.
The catalogue response of the class mean, selection included, is cat_resp's T (and f = T / F).

    python boundary_analyse.py sims.jsonl census.parquet OUTDIR
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '.')

rows = [json.loads(l) for l in open(sys.argv[1])]
err = [r for r in rows if 'error' in r]
rows = [r for r in rows if 'error' not in r]
OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)


def in_class(f):
    return f.get('type') == 'EXP' or (f.get('type') == 'SER' and f.get('n', 9) < 1.5)


def comp(f, d):
    return f.get('e1g' if d == 0 else 'e2g', np.nan)


def model(f, name):
    return f.get(name.lower(), {}) if name in ('EXP', 'SER', 'DEV') else {}


pairs, gals = [], []
for r in rows:
    g = r['g']
    nl = r['noiseless']
    e0 = np.hypot(nl['0'].get('e1g', np.nan), nl['0'].get('e2g', np.nan))
    m0 = nl['0'].get('m', np.nan)
    jump0 = model(nl['0'], 'SER').get('e1g', np.nan) - model(nl['0'], 'EXP').get('e1g', np.nan)
    dlnr0 = np.log(model(nl['0'], 'SER').get('re', np.nan) / model(nl['0'], 'EXP').get('re', np.nan))
    gals.append(dict(jid=r['jid'], truth=r['truth'], z=r['z'], s=r['s'], stratum=r['stratum'], d_obs=r['d_obs'],
                     type_obs=r['type_obs'], m0=m0, type0=nl['0'].get('type'), n_true=float(r['struct'].split('n')[-1]) if r['truth'] == 'ser' else np.nan,
                     jump0=jump0 / (1 - e0 ** 2), dlnr0=dlnr0, e0=e0, res=r['res'], snr=r['snr'],
                     noiseless_flip=nl['p'].get('type') != nl['m'].get('type')))
    for x in r['real']:
        z0 = x['0']
        for d in (0, 1):
            p, m = x[f'{d}_p'], x[f'{d}_m']
            C = (1 - e0 ** 2) if d == 0 else (1 + e0 ** 2)
            t0 = z0.get('type')
            rec = dict(jid=r['jid'], truth=r['truth'], z=r['z'], s=r['s'], stratum=r['stratum'], d=d, m0=m0, R=r['R'],
                       m_noisy=z0.get('m', np.nan), t0=t0, tp=p.get('type'), tm=m.get('type'),
                       cls0=in_class(z0), clsp=in_class(p), clsm=in_class(m),
                       c0=(0.0 if z0.get('type') == 'REX' else comp(z0, d) / C))
            rec['sel'] = (comp(p, d) - comp(m, d)) / (2 * g) / C
            if t0 in ('EXP', 'SER', 'DEV'):
                rec['fix'] = (comp(model(p, t0), d) - comp(model(m, t0), d)) / (2 * g) / C
            rec['exp'] = (comp(model(p, 'EXP'), d) - comp(model(m, 'EXP'), d)) / (2 * g) / C
            rec['ser'] = (comp(model(p, 'SER'), d) - comp(model(m, 'SER'), d)) / (2 * g) / C
            rec['dP'] = ((p.get('type') == 'SER') - (m.get('type') == 'SER')) / (2 * g)
            rec['jump'] = (comp(model(z0, 'SER'), d) - comp(model(z0, 'EXP'), d)) / C
            rec['flip'] = p.get('type') != m.get('type')
            # raw (no C) per-pair terms of the catalogue response: a side out of the class counts 0, REX has e = 0
            cp = comp(p, d) if in_class(p) else 0.0
            cm = comp(m, d) if in_class(m) else 0.0
            rec['T'] = (cp - cm) / (2 * g)
            rec['F'] = ((comp(model(p, t0), d) - comp(model(m, t0), d)) / (2 * g)) if in_class(z0) else 0.0
            rec['rexside'] = 'REX' in (p.get('type'), m.get('type'), t0)
            pairs.append(rec)
P = pd.DataFrame(pairs)
G = pd.DataFrame(gals)
P.to_csv(f'{OUT}/pairs.csv', index=False)
G.to_csv(f'{OUT}/gals.csv', index=False)


def mean_err(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(a.mean()), float(a.std() / np.sqrt(len(a)))) if len(a) > 1 else (np.nan, np.nan)


def summ(q):
    """q: pairs. Galaxy-level means first (pairs of one galaxy share a truth), then over galaxies."""
    both = q[q.clsp & q.clsm & q.cls0]
    per = both.groupby('jid').agg(sel=('sel', 'mean'), fix=('fix', 'mean'), exp=('exp', 'mean'), ser=('ser', 'mean'),
                                  dP=('dP', 'mean'), flip=('flip', 'mean'),
                                  pred=('dP', lambda s: np.nanmean(s * both.loc[s.index, 'jump'])))
    per['diff'] = per.sel - per.fix
    o = {k: mean_err(per[k]) for k in ('sel', 'fix', 'diff', 'pred', 'exp', 'ser', 'dP', 'flip')}
    # scatter per pair: the jump's added variance
    o['sd_sel'], o['sd_fix'] = float(np.nanstd(both.sel)), float(np.nanstd(both.fix))
    o['n_gal'], o['n_pair'] = int(per.shape[0]), int(len(both))
    o.update(cat_resp(q))
    o['frac_out_class'] = float(1 - q.cls0.mean())
    o['frac_REX0'] = float((q.t0 == 'REX').mean())
    return o


def cat_resp(q, nboot=300):
    """The catalogue response of the disc-class mean e, metacal-style (R_gamma over the zero-shear class plus R_S):
    T = sum over all pairs ([in class at +g] c_+ - [in class at -g] c_-) / 2g / N_class(0), raw per direction and
    then averaged over the two directions (the orientation average an alignment sees). F: the same with both sides
    frozen at the zero-shear type, over the zero-shear class (no selection). S = T - F, the selection and jump
    part; S_rex its pairs with a REX side. f = T / F is the factor on the no-selection response.
    Bootstrap over galaxies."""
    df = pd.DataFrame(dict(jid=q.jid.to_numpy(), d=q.d.to_numpy(), T=np.nan_to_num(q['T'].to_numpy()),
                           F=np.nan_to_num(q['F'].to_numpy()), n0=q.cls0.to_numpy().astype(float),
                           Tr=np.nan_to_num(q['T'].to_numpy()) * q.rexside.to_numpy(), Fr=np.nan_to_num(q['F'].to_numpy()) * q.rexside.to_numpy()))
    per = df.groupby(['jid', 'd']).sum().unstack('d').fillna(0.0)
    dirs = sorted(df.d.unique())

    def est(t):
        v = {}
        for k in ('T', 'F', 'Tr', 'Fr'):
            v[k] = float(np.mean([t[(k, d)].sum() / max(t[('n0', d)].sum(), 1) for d in dirs]))
        return [v['T'], v['F'], v['T'] - v['F'], v['Tr'] - v['Fr'], v['T'] / v['F']]
    val = est(per)
    rng = np.random.default_rng(1)
    bs = np.array([est(per.iloc[rng.integers(0, len(per), len(per))]) for _ in range(nboot)])
    sd = bs.std(0)
    return {k: (val[i], float(sd[i])) for i, k in enumerate(('T', 'F', 'S', 'S_rex', 'f'))}


P['g'] = rows[0]['g'] if rows else np.nan
res = dict(errors=len(err), n_rows=len(rows))
res['by_truth'] = {t: summ(P[P.truth == t]) for t in P.truth.unique()}
edges = [-np.inf, -20, -10, -3, 3, 10, 30, 100, np.inf]
P['mbin'] = pd.cut(P.m0 - 25, edges).astype(str)
res['ser_by_noiseless_margin'] = {b: summ(q) for b, q in P[P.truth == 'ser'].groupby('mbin')}
res['ser_rand_by_cell'] = {f'z{z}_s{s}': summ(q) for (z, s), q in P[(P.truth == 'ser') & (P.stratum == 'rand')].groupby(['z', 's'])}
res['ser_rand_by_dir'] = {f'dir{d}': summ(q) for d, q in P[(P.truth == 'ser') & (P.stratum == 'rand')].groupby('d')}
# noiseless
res['noiseless'] = {t: dict(n=int(len(q)), frac_flip=float(q.noiseless_flip.mean()),
                            jump0_median=float(np.nanmedian(q.jump0)), jump0_p16_84=[float(np.nanpercentile(q.jump0, 16)), float(np.nanpercentile(q.jump0, 84))],
                            dlnr0_median=float(np.nanmedian(q.dlnr0)),
                            m0_minus25_p16_50_84=[float(x) for x in np.nanpercentile(q.m0 - 25, [16, 50, 84])])
                    for t, q in G.groupby('truth')}
# tuning check: noiseless margin against the observed one
s = G[G.truth == 'ser']
res['tuning'] = dict(median_m0_minus_dobs=float(np.nanmedian(s.m0 - s.d_obs)), corr=float(np.corrcoef(s.m0.fillna(0), s.d_obs)[0, 1]))
json.dump(res, open(f'{OUT}/boundary_summary.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
