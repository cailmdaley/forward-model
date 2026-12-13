"""Summarise rex_edge.py: the catalogue response of the LSx disc class with both sides of DR10's REX edge populated.

Per accepted job and direction d (0: along the truth's major axis, 1: at 45 deg), c the ellipticity component along
the shear in the truth frame, a side outside the disc class counting 0 (REX has e = 0):
  t_d = ([in class at +g] c_+ - [in class at -g] c_-) / 2g             (raw, no 1 - e^2)
  f_d = (c_+ - c_-) / 2g with both sides forced to the zero-shear model   (disc jobs only: no selection)
Each cell's catalogue response of the class mean, metacal-style, with each class weighted by its census count
(w = N_REX / N_disc of the cell; every disc job is in the class at zero shear, no REX job is):
  T = <t>_disc + w <t>_rex,   F = <f>_disc,   f = T / F,
  S_in  = w <t>_rex / F    (REX galaxies sheared into the class: the side the earlier sims lacked),
  S_out = (<t>_disc - <f>_disc) / F   (disc galaxies sheared out of it, and type jumps).
Bootstrap over jobs within each class.
Also: the two-sided catalogue estimate of the same edge from the census DCHISQ (density of both classes in
ln x at the EXP-over-REX threshold, per disc galaxy), beside the one-sided one of boundary_rex_catalogue.py.

    python rex_analyse.py sims.jsonl counts.json census_rex.parquet OUTDIR
"""
import json, os, sys
import numpy as np
import pandas as pd

rows = [json.loads(l) for l in open(sys.argv[1])]
err = [r for r in rows if 'error' in r]
rows = [r for r in rows if 'error' not in r]
counts = json.load(open(sys.argv[2]))
OUT = sys.argv[4]
os.makedirs(OUT, exist_ok=True)


def in_class(f):
    return f.get('type') == 'EXP' or (f.get('type') == 'SER' and f.get('n', 9) < 1.5)


def comp(f, d):
    v = f.get('e1g' if d == 0 else 'e2g', np.nan)
    return 0.0 if f.get('type') == 'REX' else v


J = []
for r in rows:
    tries = r['tries']
    rec = dict(jid=r['jid'], cls=r['cls'], z=r['z'], s=r['s'], res=r['res'], snr=r['snr'], ntry=len(tries),
               accepted=r['accepted'], first_type=tries[0]['type'])
    if r['accepted']:
        g = r['g']
        nl, z0 = r['noiseless'], r['0']
        rec.update(ident=r['ident'], q0=r['q0'], eps0=r['eps0'], taper_over_fwhm=r['taper_over_fwhm'],
                   type_nl=nl.get('type'), nl_class=in_class(nl), nl_rex=nl.get('type') == 'REX',
                   extra_class=float(np.mean([in_class(x) for x in r['extra']])),
                   extra_rex=float(np.mean([x.get('type') == 'REX' for x in r['extra']])), type0=z0.get('type'),
                   res_obs=r['res_obs'])
        for d in (0, 1):
            p, m = r[f'{d}_p'], r[f'{d}_m']
            cp = comp(p, d) if in_class(p) else 0.0
            cm = comp(m, d) if in_class(m) else 0.0
            rec[f't{d}'] = (cp - cm) / (2 * g)
            rec[f'inp{d}'], rec[f'inm{d}'] = in_class(p), in_class(m)
            rec[f'cp{d}'], rec[f'cm{d}'] = comp(p, d), comp(m, d)
            t0 = z0.get('type')
            if r['cls'] == 'disc' and t0 in ('EXP', 'SER', 'DEV'):
                k = t0.lower()
                rec[f'f{d}'] = (comp(p.get(k, {}), d) - comp(m.get(k, {}), d)) / (2 * g)
            # the REX choice itself, for the edge: was any side REX?
            rec[f'rexside{d}'] = 'REX' in (p.get('type'), m.get('type'), t0)
        rec['t'] = np.nanmean([rec['t0'], rec['t1']])
        rec['f'] = np.nanmean([rec.get('f0', np.nan), rec.get('f1', np.nan)])
    J.append(rec)
J = pd.DataFrame(J)
J.to_csv(f'{OUT}/jobs.csv', index=False)
A = J[J.accepted]


def mean_err(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(a.mean()), float(a.std() / np.sqrt(len(a)))) if len(a) > 1 else (np.nan, np.nan)


def resp(D, X, w, nboot=400, seed=1):
    """T, F, f, S_in, S_out for disc jobs D and REX jobs X with weight w = N_REX / N_disc; bootstrap."""
    D = D[np.isfinite(D.f)]  # T and F over the same disc jobs (review: f is NaN when a forced model is missing, ~1 %)
    td, fd, tx = D.t.to_numpy(float), D.f.to_numpy(float), X.t.to_numpy(float)

    def est(a, b, c):
        F = np.nanmean(b)
        T = a.mean() + (w * c.mean() if len(c) else 0.0)
        return [T, F, T / F, (w * c.mean() if len(c) else 0.0) / F, (a.mean() - F) / F]
    v = est(td, fd, tx)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(td), len(td))
        j = rng.integers(0, len(tx), len(tx)) if len(tx) else np.array([], int)
        bs.append(est(td[i], fd[i], tx[j]))
    sd = np.nanstd(np.array(bs), 0)
    return {k: (float(v[n]), float(sd[n])) for n, k in enumerate(('T', 'F', 'f', 'S_in', 'S_out'))}


def describe(X):
    """REX-side detail: acceptance, noiseless type, noise-only crossing, entry under shear and the entrants' e."""
    o = dict(n=int(len(X)))
    if not len(X):
        return o
    o['nl_rex'] = float(X.nl_rex.mean())
    o['nl_class'] = float(X.nl_class.mean())
    o['extra_noise_to_class'] = float(X.extra_class.mean())
    o['extra_noise_stays_rex'] = float(X.extra_rex.mean())
    for d in (0, 1):
        ent = np.concatenate([X[f'cp{d}'][X[f'inp{d}']].to_numpy(), -X[f'cm{d}'][X[f'inm{d}']].to_numpy()])
        o[f'p_enter_dir{d}'] = float((X[f'inp{d}'].mean() + X[f'inm{d}'].mean()) / 2)
        o[f'dP_enter_dg_dir{d}'] = float((X[f'inp{d}'].astype(float) - X[f'inm{d}'].astype(float)).mean() / (2 * rows[0]['g']))
        o[f'entrant_c_signed_median_dir{d}'] = float(np.median(ent)) if len(ent) else np.nan
        o[f'mean_t_dir{d}'] = mean_err(X[f't{d}'])
    o['mean_t'] = mean_err(X.t)
    o['by_noiseless'] = {('nl_rex' if k else 'nl_not_rex'): dict(n=int(len(q)), mean_t=mean_err(q.t)) for k, q in X.groupby('nl_rex')}
    return o


res = dict(errors=len(err), n_rows=len(rows), n_accepted=int(A.shape[0]))
res['acceptance'] = {c: dict(frac=float(q.accepted.mean()), mean_tries=float(q.ntry.mean()),
                             first_try_type=q.first_type.value_counts(normalize=True).round(3).to_dict())
                     for c, q in J.groupby('cls')}
res['cells'] = {}
for (z, s), q in A.groupby(['z', 's']):
    key = f'z{z}_s{s}'
    D, X = q[q.cls == 'disc'], q[q.cls == 'rex']
    w = counts[key]['rex'] / max(counts[key]['disc'], 1)
    if len(D) < 5:
        continue
    Xn = X[X.res_obs >= 0.3]  # sensitivity: REX galaxies whose res was clipped up to 0.3 left out
    res['cells'][key] = dict(w=w, n_disc=int(len(D)), n_rex=int(len(X)), **resp(D, X, w), rex=describe(X),
                             S_in_noclip=resp(D, Xn, w)['S_in'], f_noclip=resp(D, Xn, w)['f'],
                             f_nan_disc=float(D.f.isna().mean()))
# pooled over size cells in each z bin and overall: census-weighted (each cell by its disc count)
for name, sel in [(f'z{z}', lambda k, z=z: k.startswith(f'z{z}_')) for z in (0, 1, 2)] + [('all', lambda k: True),
                  ('s0', lambda k: k.endswith('_s0')), ('s1_5', lambda k: not k.endswith('_s0'))]:
    ks = [k for k in res['cells'] if sel(k)]
    nd = np.array([counts[k]['disc'] for k in ks], float)
    agg = {}
    for v in ('T', 'F', 'S_in', 'S_out'):
        x = np.array([res['cells'][k][v][0] for k in ks])
        e = np.array([res['cells'][k][v][1] for k in ks])
        agg[v] = (float((nd * x).sum() / nd.sum()), float(np.sqrt((nd ** 2 * e ** 2).sum()) / nd.sum()))
    agg['f'] = (agg['T'][0] / agg['F'][0], float(np.hypot(agg['T'][1] / agg['F'][0], agg['T'][0] * agg['F'][1] / agg['F'][0] ** 2)))
    x = np.array([res['cells'][k]['f_noclip'][0] for k in ks])
    agg['f_noclip'] = float((nd * x).sum() / nd.sum())
    res[f'pooled_{name}'] = agg
res['rex_all'] = describe(A[A.cls == 'rex'])

# two-sided catalogue estimate of the edge from the census
C = pd.read_parquet(sys.argv[3])
C = C[C.join_ok & C.s.between(0, 5)].copy()
C['cls'] = np.where(C.TYPE == 'REX', 'rex', np.where(C.structure == 'disc', 'disc', 'other'))  # other: bulgy, outside the class
rex_wins = (C.d_rex - 3) > (C.d_psf - 2)
d_keep = np.where(rex_wins, C.d_rex, C.d_psf)
C['x'] = (np.maximum(C.d_exp, C.d_dev) - d_keep) / np.maximum(12.0, 0.01 * C.d_psf)
res['catalogue_check'] = dict(disc_x_above_1=float((C[C.cls == 'disc'].x > 1).mean()), rex_x_below_1=float((C[C.cls == 'rex'].x <= 1).mean()))
# Just above the threshold only a share p_disc of galaxies is in the disc class (the rest are bulgy SER/DEV fits),
# so a REX galaxy pushed over it enters the class with that probability: R_S_two_sided weights the REX side by it.
EPS = 0.2
res['catalogue'] = {}
for (z, s), q in C.groupby(['z_bin', 's']):
    nd = (q.cls == 'disc').sum()
    lnx = np.log(np.clip(q.x, 1e-9, None))
    above = ((q.cls == 'disc') & (lnx > 0) & (lnx <= EPS)).sum()
    below = ((q.cls == 'rex') & (lnx > -EPS) & (lnx <= 0)).sum()
    allabove = ((q.cls != 'rex') & (lnx > 0) & (lnx <= EPS)).sum()
    p_disc = above / max(allabove, 1)
    narrow = {}
    for e in (0.05, 0.1, 0.4):
        a = ((q.cls == 'disc') & (lnx > 0) & (lnx <= e)).sum()
        b = ((q.cls == 'rex') & (lnx > -e) & (lnx <= 0)).sum()
        narrow[f'above_{e}'], narrow[f'below_{e}'] = float(a / nd / e), float(b / nd / e)
    res['catalogue'][f'z{z}_s{s}'] = dict(n_disc=int(nd), n_rex=int((q.cls == 'rex').sum()), **narrow,
                                          R_S_one_sided=float(above / nd / EPS), R_S_below=float(below / nd / EPS),
                                          p_disc_above=float(p_disc), total_above_over_below=float(allabove / max(below, 1)),
                                          R_S_two_sided=float((above + p_disc * below) / nd / (2 * EPS)),
                                          err_two_sided=float(np.sqrt(above + p_disc ** 2 * below) / nd / (2 * EPS)))
json.dump(res, open(f'{OUT}/rex_summary.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ('cells', 'catalogue')}, indent=1, default=float))
print(pd.DataFrame({k: {'w': v['w'], 'nD': v['n_disc'], 'nX': v['n_rex'], 'f': v['f'][0], 'f_err': v['f'][1], 'S_in': v['S_in'][0],
                        'S_in_err': v['S_in'][1], 'S_out': v['S_out'][0], 'cat2': res['catalogue'].get(k, {}).get('R_S_two_sided'),
                        'cat1': res['catalogue'].get(k, {}).get('R_S_one_sided')} for k, v in res['cells'].items()}).T.round(3).to_string())
