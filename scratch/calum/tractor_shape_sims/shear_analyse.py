"""Summarise shear.py: per adisc cell, DR10's d ln SHAPE_R/dγ and de/dγ against the catalogue-level
(deconvolved-ellipse) expectation: d ln a/dγ = cos 2φ (1 along the major axis, 0 at 45°),
dε/dγ = 1 − ε² along and 1 + ε² at 45°, for ε = (a − b)/(a + b)."""
import json, sys
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
err = [r for r in rows if 'error' in r]
rows = [r for r in rows if 'error' not in r]
SHAPED = ('EXP', 'DEV', 'SER')
per = []  # one entry per galaxy: means over its noise realisations
for r in rows:
    g = r['g']
    e_true = (1 - r['q']) / (1 + r['q'])
    v = dict(lnR0=[], lnR1=[], e10=[], e21=[], flips=0, n=0, rex=0)
    for x in r['real']:
        for d in '01':
            z, p, m = x[d + '_0'], x[d + '_p'], x[d + '_m']
            v['n'] += 1
            v['rex'] += z['type'] == 'REX'
            v['flips'] += len({z['type'], p['type'], m['type']}) > 1
            if p['type'] in SHAPED and m['type'] in SHAPED and p['type'] == m['type']:
                dlr = (np.log(p['re']) - np.log(m['re'])) / (2 * g)
                if d == '0':
                    v['lnR0'].append(dlr); v['e10'].append((p['e1g'] - m['e1g']) / (2 * g) / (1 - e_true ** 2))
                else:
                    v['lnR1'].append(dlr); v['e21'].append((p['e2g'] - m['e2g']) / (2 * g) / (1 + e_true ** 2))
    per.append(dict(z=r['z'], s=r['s'], **{k: (np.mean(v[k]) if v[k] else np.nan) for k in ('lnR0', 'lnR1', 'e10', 'e21')},
                    flip=v['flips'] / v['n'], rex=v['rex'] / v['n'], res=r['res'], snr=r['snr']))


def summ(sel):
    out = {}
    for k in ('lnR0', 'lnR1', 'e10', 'e21', 'flip', 'rex'):
        a = np.array([p[k] for p in sel], float)
        a = a[np.isfinite(a)]
        out[k] = (float(a.mean()), float(a.std() / np.sqrt(len(a)))) if len(a) > 1 else (np.nan, np.nan)
    out['n'] = len(sel)
    return out


res = {f'z{z}_s{s}': summ([p for p in per if p['z'] == z and p['s'] == s]) for z in (0, 1, 2) for s in (1, 2)}
res['all'] = summ(per)
lo = [p for p in per if p['res'] < 0.8]
res['res<0.8'] = summ(lo)
res['res>=0.8'] = summ([p for p in per if p['res'] >= 0.8])
res['errors'] = len(err)
res['note'] = ('lnR0: d ln SHAPE_R/dγ along the major axis (catalogue 1); lnR1: at 45° (catalogue 0); '
               'e10, e21: de/dγ over the catalogue value (1 ∓ ε²), i.e. the DR10 response; mean ± error over galaxies')
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[2], 'w'), indent=1)
