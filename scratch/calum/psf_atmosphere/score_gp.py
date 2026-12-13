"""Score gp.py's models on held-out stars. Residual d = star - model in (e1, e2, t) at each held-out star.
  MSE        mean of d^2 per component (star noise is common to all models, so differences are model error)
  xi+(r)     <d_e . d_e'> over pairs of held-out stars in one exposure (no star noise at r > 0): what rho1 sees
  xi_tt(r)   <d_t d_t'>
Pairs are summed over exposures; errors by bootstrap over exposures (n = 140). Subsets: sharp seeing (lowest third of
T_exp), and stars on CCDs with fewer than 30 training stars.
  python score_gp.py [gp7 gp8 ...] -> out/score_gp[_gp7_gp8].npz, prints the table. Named extra runs restrict the
  exposures to those every named run has (a 10-exposure test scores 10).
"""
import sys, glob, numpy as np
EXTRA = sys.argv[1:]
R = []
for f in sorted(glob.glob('out/gp_[0-9]*.npy')): R += list(np.load(f, allow_pickle=True))
# other model files (gp2/gp3) merged by exposure name
for pat in ['out/gp3_[0-9]*.npy', 'out/gp4_[0-9]*.npy', 'out/gp5_[0-9]*.npy'] + ['out/%s_[0-9]*.npy' % e for e in EXTRA]:
    extra = {}
    for f in sorted(glob.glob(pat)):
        for r in np.load(f, allow_pickle=True): extra[r['name']] = r
    for r in R:
        if r['name'] in extra: r.update({k: v for k, v in extra[r['name']].items() if k not in ('name',)})
    R = [r for r in R if not extra or r['name'] in extra]
# score stars: drop stars whose own size is > 30% off the exposure median (binaries, blends): same set for every model
for r in R:
    keep = abs(r['F'][:, 2]) < 0.3
    for k in list(r):
        v = r[k]
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) and k not in ('ntrain_ccd', 'nb_dt'): r[k] = v[keep]
# derived: the mean of PSFEx and the GP-with-neighbours prediction, and e from PSFEx with size from the GP
for r in R:
    r['MIX_1'] = 0.5*(r['PX'] + r['NB3_1'])
    r['HYB_1'] = np.concatenate([r['PX'][:, :2], r['NB3_1'][:, 2:]], 1)
    if 'NB4_1' in r:
        r['MIX4_1'] = 0.5*(r['PX'] + r['NB4_1']); r['MIXF_1'] = 0.5*(r['FP'] + r['NB4_1'])
        if 'NB7_1' in r: r['MIX7_1'] = 0.5*(r['PX'] + r['NB7_1'])
        if 'cmag' in r:   # PSFEx and fp6 given gp8's star-size-vs-magnitude curve, for a fair comparison
            add = np.stack([0*r['cmag'], 0*r['cmag'], r['cmag']], 1)
            r['PXm_1'] = r['PX'] + add; r['FPm_1'] = r['FP'] + add; r['MIX8_1'] = 0.5*(r['PXm_1'] + r['NB8_1'])
        for w in (0.35, 0.65): r['MIX4w%02d_1' % (100*w)] = w*r['PX'] + (1 - w)*r['NB4_1']
ne = len(R); print('exposures', ne)
RB = np.array([0.4, 1, 5, 10, 30, 60]); NB = len(RB) - 1
keys = [k for k in R[0] if k in ('PX', 'FP') or k.endswith(('_1', '_0.25', '_0.1')) and not k.startswith('th_') and k[:3] != 'IN_']
Texp = np.array([r['Texp'] for r in R]); sharp = Texp <= np.percentile(Texp, 33.3)
def pairs(r, d, sel):
    U = r['U'][sel]; d = d[sel]; n = len(U)
    iu = np.triu_indices(n, 1); rr = np.hypot(*(U[iu[0]] - U[iu[1]]).T)
    k = np.searchsorted(RB, rr) - 1; m = (k >= 0) & (k < NB)
    a, b, k = d[iu[0][m]], d[iu[1][m]], k[m]
    return np.stack([np.bincount(k, minlength=NB), np.bincount(k, (a[:, :2]*b[:, :2]).sum(1), NB), np.bincount(k, a[:, 2]*b[:, 2], NB)])
out = {}
for key in keys:
    P = np.zeros((ne, 3, NB)); MS = np.zeros((ne, 4)); MSs = np.zeros((ne, 4))
    for i, r in enumerate(R):
        d = r['F'] - (r['PX'] if key == 'PX' else r[key]); sel = np.ones(len(d), bool)
        P[i] = pairs(r, d, sel)
        MS[i] = [len(d), (d[:, 0]**2).sum(), (d[:, 1]**2).sum(), (d[:, 2]**2).sum()]
        sp = r['ntrain_ccd'][r['ccd']] < 30
        MSs[i] = [sp.sum(), (d[sp, 0]**2).sum(), (d[sp, 1]**2).sum(), (d[sp, 2]**2).sum()]
    out[key] = dict(P=P, MS=MS, MSs=MSs)
rng = np.random.default_rng(0); BS = rng.integers(0, ne, (300, ne))
def stat(o, w):
    P = (o['P']*w[:, None, None]).sum(0); MS = (o['MS']*w[:, None]).sum(0); MSs = (o['MSs']*w[:, None]).sum(0)
    return np.concatenate([P[1]/P[0], P[2]/P[0], MS[1:]/MS[0], MSs[1:]/max(MSs[0], 1)])
names = ['xi+ %g-%g' % (RB[j], RB[j+1]) for j in range(NB)] + ['xtt %g-%g' % (RB[j], RB[j+1]) for j in range(NB)] + \
        ['mse e1', 'mse e2', 'mse t', 'sparse e1', 'sparse e2', 'sparse t']
res = {}
for sub, wsel in (('all', np.ones(ne)), ('sharp', sharp.astype(float))):
    print('\n==== %s exposures (%d)' % (sub, wsel.sum()))
    ref = out['PX']
    for key in keys:
        o = out[key]; v = stat(o, wsel); bs = np.array([stat(o, np.bincount(b, minlength=ne)*wsel) for b in BS])
        dv = bs - np.array([stat(ref, np.bincount(b, minlength=ne)*wsel) for b in BS])   # paired difference with PSFEx
        res[(sub, key)] = (v, bs.std(0), dv.mean(0), dv.std(0))
    print('%-14s' % 'model' + ''.join('%12s' % n[:11] for n in names))
    for key in keys:
        v, e, dm, de = res[(sub, key)]
        print('%-14s' % key + ''.join('%12.3e' % x for x in v))
        print('%-14s' % ' d vs PX' + ''.join('%12s' % ('%+.1f' % (dm[j]/de[j]) if de[j] > 0 else '') for j in range(len(v))))
np.savez('out/score_gp%s.npz' % ''.join('_' + e for e in EXTRA), names=np.array(names), keys=np.array(keys), RB=RB,
         **{'%s|%s' % k: np.array(v) for k, v in res.items()})
