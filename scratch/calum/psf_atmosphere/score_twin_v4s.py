"""Score twin_v4s.py: xi+ (e) and xi_tt (t) of each model's residual against the twin's truth, at held-out stars (s) and
galaxy points (g), in bins 0.4-1, 1-5, 5-10, 10-60 arcmin; MSE per component (e: mean of e1, e2) and mean residual t.
Errors: bootstrap over exposures (1000 resamples); 'vs PSFEx' rows give model - PSFEx with the paired bootstrap error.
  python score_twin_v4s.py [bf] -> out/score_twin_v4s[_bf].txt (stdout), out/score_twin_v4s[_bf].npz
"""
import sys, glob, numpy as np
tag = '_bf' if 'bf' in sys.argv[1:] else ''
R = []
for f in sorted(glob.glob('/scratch/cmurray/psfatm/twin_v4s/twin_v4s%s_[0-9]*.npy' % tag)): R += list(np.load(f, allow_pickle=True))
ne = len(R); models = ['P3', 'GP', 'GPw', 'GPw_true', 'PSFEx', 'PSFEx+GPw']
BINS = ['0.4-1', '1-5', '5-10', '10-60']; IDX = [[1], [2], [3], [4, 5]]    # twin.py's RB = 0.1, 0.4, 1, 5, 10, 30, 60
rng = np.random.default_rng(0); W = np.vstack([np.ones(ne), np.array([np.bincount(b, minlength=ne) for b in rng.integers(0, ne, (1000, ne))])])
def stat(m, where):
    P = np.array([r[m][where] for r in R]); P = np.stack([P[:, :, i].sum(-1) for i in IDX], -1)     # (ne, 3, 4)
    S = np.einsum('be,ekn->bkn', W, P); xi = S[:, 1:]/np.maximum(S[:, :1], 1)                      # (nb, 2, 4): xi+, xi_tt
    n = np.array([r['n_test' if where == 's' else 'n_gal'] for r in R]); M = np.array([r[m]['mse_' + where] for r in R])
    mse = (W @ M)/(W @ n)[:, None]; mse = np.stack([mse[:, :2].mean(1), mse[:, 2]], 1)                # (nb, 2): e, t
    mt = (W @ (np.array([r[m]['mean_' + where][2] for r in R])*n))/(W @ n)
    return np.concatenate([xi.reshape(len(W), -1), mse, mt[:, None]], 1)                            # (nb, 8 + 2 + 1)
cols = ['xi+ ' + b for b in BINS] + ['xitt ' + b for b in BINS] + ['MSE e', 'MSE t', 'mean dt']
print('v4s twins, %d exposures (%s); BF %s. Residual = model - truth. xi in 1e-6, MSE in 1e-6, mean dt in 1e-3.'
      % (ne, ' '.join(r['name'] for r in R), 'kept' if R[0]['keep_bf'] else 'divided out'))
print('train stars per exp %s (PSFEx set %s, accepted/loaded %s); test stars %s; galaxy points %s; psfex draw failures (s, g, train) %s'
      % ([r['n_train'] for r in R], [r['n_psfex_train'] for r in R], [tuple(r['psfex_acc_load']) for r in R],
         [r['n_test'] for r in R], [r['n_gal'] for r in R], [r['n_psfex_fail'] for r in R]))
out = {}
for where, lab in (('g', 'galaxy points'), ('s', 'held-out stars')):
    V = {m: stat(m, where) for m in models}
    print('\n==== %s' % lab); print('%-18s' % 'model' + ''.join('%17s' % c for c in cols))
    sc = np.r_[np.full(10, 1e6), 1e3]
    for m in models:
        v = V[m]*sc; out[where + '|' + m] = V[m][0]; out[where + '|' + m + '|err'] = V[m][1:].std(0)
        print('%-18s' % m + ''.join('%8.2f ±%6.2f ' % (v[0, j], v[1:, j].std()) for j in range(len(cols))))
    for m in models:
        if m == 'PSFEx': continue
        d = (V[m] - V['PSFEx'])*sc; out[where + '|' + m + '-PSFEx'] = d[0]/sc; out[where + '|' + m + '-PSFEx|err'] = d[1:].std(0)/sc
        print('%-18s' % ('  %s - PSFEx' % m) + ''.join('%8.2f ±%6.2f ' % (d[0, j], d[1:, j].std()) for j in range(len(cols))))
np.savez('out/score_twin_v4s%s.npz' % tag, cols=np.array(cols), exps=np.array([r['name'] for r in R]), **out)
