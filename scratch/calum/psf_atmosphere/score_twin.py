"""Score twin.py: xi+ (ellipticity) and xi_tt (size) of each model's residual against the twin's truth, at held-out stars
(s) and galaxy positions (g), trained on noisy or on true star moments. Errors: bootstrap over exposures.
  python score_twin.py -> out/score_twin.txt (stdout), out/score_twin.npz
"""
import glob, numpy as np
R = []
for f in sorted(glob.glob('out/twin_[0-9]*.npy')): R += list(np.load(f, allow_pickle=True))
ne = len(R); RB = np.array([0.1, 0.4, 1, 5, 10, 30, 60]); NB = len(RB) - 1
models = [k.rsplit('_', 1)[0] for k in R[0] if k.endswith('_true')]
rng = np.random.default_rng(0); W = np.vstack([np.ones(ne), np.array([np.bincount(b, minlength=ne) for b in rng.integers(0, ne, (300, ne))])])
def xi(key, where, col):
    P = np.array([r[key][where] for r in R])                  # (ne, 3, NB)
    S = np.einsum('be,ekn->bkn', W, P); return S[:, col]/np.maximum(S[:, 0], 1)
bins = ['%g-%g' % (RB[j], RB[j+1]) for j in range(NB)]
print('exposures %d; xi+ of the residual against truth by separation [arcmin]; +- bootstrap over exposures' % ne)
out = {}
for where, lab in (('s', 'held-out stars'), ('g', 'galaxy positions')):
    for col, stat in ((1, 'xi+ (e)'), (2, 'xi_tt (t)')):
        print('\n==== %s, %s' % (lab, stat)); print('%-14s' % 'model' + ''.join('%20s' % b for b in bins))
        for m in models:
            for src in ('noisy', 'true'):
                v = xi('%s_%s' % (m, src), where, col); out['%s|%s|%s|%s' % (where, col, m, src)] = v
                print('%-14s' % ('%s %s' % (m, src)) + ''.join('%11.2e ±%7.1e' % (v[0, j], v[1:, j].std()) for j in range(NB)))
            d = out['%s|%s|%s|noisy' % (where, col, m)] - out['%s|%s|%s|true' % (where, col, m)]
            print('%-14s' % ('  fit noise') + ''.join('%11.2e ±%7.1e' % (d[0, j], d[1:, j].std()) for j in range(NB)))
np.savez('out/score_twin.npz', bins=np.array(bins), **{k: v[0] for k, v in out.items()}, **{k + '|err': v[1:].std(0) for k, v in out.items()})
