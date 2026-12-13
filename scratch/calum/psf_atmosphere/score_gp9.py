"""Score gp9 (GP on top of PSFEx-0.7) against p07Ap, gp8 and released PSFEx on the scored set C of vs_river.py, in the one
star measurement both threads share (sky-frame HSM on the same vignettes): residual = star - model, no mapping.
C: the build thread's run-1 reserve stars (peak < 2e4, g-i in range) that are also in this thread's held-out fifth.
rho1 = xi+ of the residual over all same-exposure pairs of C, by separation; errors by night-block bootstrap, paired.
Also writes out/gp9_preds.npz for the build thread: expnum, stack2 row, sky_P7 and sky_P7M (g1, g2, T) at every
held-out star gp9 predicted.
  python score_gp9.py -> out/score_gp9.json (stdout: the table)
"""
import glob, json, numpy as np
from scipy.spatial import cKDTree

G = {}
for f in glob.glob('out/gp9_[0-9]*.npy'):
    for r in np.load(f, allow_pickle=True): G[int(r['name'])] = r
X8 = np.load('out/gp_preds_for_megacam.npz')
M = np.load('out/expmeta.npz'); NIGHT = dict(zip(M['names'].astype(np.int64), M['night']))
BINS = np.array([0.4, 1., 5., 10., 60.]); BN = ['0.4-1', '1-5', '5-10', '10-60']; nb = len(BN)
MODELS = ['r1', 'p07Ap', 'W8', 'P7', 'P7M']

S = {k: [] for k in ['exp', 'X', 'snr', 'star'] + MODELS}
EXPORT = {k: [] for k in ('expnum', 'srow', 'sky_P7', 'sky_P7M')}
for E, r in sorted(G.items()):
    z = np.load('/scratch/cmurray/psf_improved/stack2/exp-%d.npz' % E)
    for k in ('sky_P7', 'sky_P7M'): EXPORT[k].append(r[k])
    EXPORT['expnum'].append(np.full(len(r['srow']), E)); EXPORT['srow'].append(r['srow'])
    gi = z['gi']; inC = z['r1_reserve'][r['srow']] & (z['peak'][r['srow']] < 2e4) & (~np.isfinite(gi[r['srow']]) | ((gi[r['srow']] > 0) & (gi[r['srow']] < 3.5)))
    sr = r['srow'][inC]; n = len(sr)
    sel = np.flatnonzero(X8['expnum'] == E); lut = dict(zip(X8['row'][sel], sel)); k8 = np.array([lut.get(q, -1) for q in r['row'][inC]])
    w8 = np.full((n, 3), np.nan); h = k8 >= 0; w8[h] = np.c_[X8['W8_g1'][k8[h]], X8['W8_g2'][k8[h]], X8['W8_T'][k8[h]]]
    ra, de = z['XWIN_WORLD'][sr], z['YWIN_WORLD'][sr]
    S['X'].append(np.c_[np.cos(np.radians(de))*np.cos(np.radians(ra)), np.cos(np.radians(de))*np.sin(np.radians(ra)), np.sin(np.radians(de))])
    S['exp'].append(np.full(n, E)); S['snr'].append(z['SNR_WIN'][sr]); S['star'].append(z['star'][sr, :3])
    S['r1'].append(z['r1'][sr, :3]); S['p07Ap'].append(z['p07Ap'][sr, :3]); S['W8'].append(w8)
    S['P7'].append(r['sky_P7'][inC]); S['P7M'].append(r['sky_P7M'][inC])
S = {k: np.concatenate(v).astype(float) if k != 'exp' else np.concatenate(v) for k, v in S.items()}
EXPORT = {k: np.concatenate(v) for k, v in EXPORT.items()}
EXPORT['readme'] = np.array('gp9 (GP with S/N-weighted noise on star - p07Ap, no magnitude curve, trained on stack2 stars away from '
                            'this thread\'s held-out fifth) at held-out stars: expnum, srow = row of stack2/exp-<expnum>.npz, '
                            'sky_P7 / sky_P7M = (g1, g2, T) in stack2 star units. P7: Matern + per-CCD constant and gradient; '
                            'P7M: plus wavefront modes. psf_atmosphere/gp9.py')
np.savez_compressed('out/gp9_preds.npz', **EXPORT)

ok = np.isfinite(S['star']).all(1) & (S['star'][:, 2] > 0)
for m in MODELS: ok &= np.isfinite(S[m]).all(1) & (S[m][:, 2] > 0)
S = {k: v[ok] for k, v in S.items()}
RES = {m: np.c_[S['star'][:, 0] - S[m][:, 0], S['star'][:, 1] - S[m][:, 1], S['star'][:, 2]/S[m][:, 2] - 1] for m in MODELS}
exps = np.unique(S['exp']); ei = np.searchsorted(exps, S['exp']); ne = len(exps)
nights = np.array([NIGHT.get(e, -1 - i) for i, e in enumerate(exps)]); un, ni = np.unique(nights, return_inverse=True)
rng = np.random.default_rng(1); BOOT = np.array([np.bincount(rng.integers(0, len(un), len(un)), minlength=len(un))[ni] for _ in range(300)], float)
I, J, B = [], [], []
for e in range(ne):
    k = np.flatnonzero(ei == e)
    if len(k) < 2: continue
    pp = cKDTree(S['X'][k]).query_pairs(2*np.sin(np.radians(BINS[-1]/60)/2), output_type='ndarray')
    a, b = k[pp[:, 0]], k[pp[:, 1]]; d = np.degrees(2*np.arcsin(np.linalg.norm(S['X'][a] - S['X'][b], axis=1)/2))*60
    bb = np.searchsorted(BINS, d) - 1; g = (bb >= 0) & (bb < nb); I.append(a[g]); J.append(b[g]); B.append(bb[g])
I, J, B = map(np.concatenate, (I, J, B))
def score(r, sub):
    o = sub[I] & sub[J]; v = (r[I, 0]*r[J, 0] + r[I, 1]*r[J, 1])[o]
    num = np.zeros((ne, nb)); den = np.zeros((ne, nb)); np.add.at(num, (ei[I][o], B[o]), v); np.add.at(den, (ei[I][o], B[o]), 1.)
    t = np.zeros(ne); tn = np.zeros(ne); np.add.at(t, ei[sub], r[sub, 2]**2); np.add.at(tn, ei[sub], 1.)
    return num.sum(0)/den.sum(0), (BOOT @ num)/(BOOT @ den), t.sum()/tn.sum(), (BOOT @ t)/(BOOT @ tn)
out = dict(bins=BN, n_exp=int(ne), sets={})
for sn, sub in (('C', np.ones(len(ei), bool)), ('C_hi', S['snr'] > 120)):
    sc = {m: score(RES[m], sub) for m in MODELS}; ref = sc['p07Ap']; out['sets'][sn] = {}
    print('\n== %s: %d stars, %d exposures; rho1 x1e-6 (diff vs p07Ap, paired sd); dT2 = mean (dT/T)^2 x1e-4' % (sn, sub.sum(), ne))
    for m in MODELS:
        v, bt, tv, tb = sc[m]; dsd = (bt - ref[1]).std(0); tsd = (tb - ref[3]).std()
        print('%-6s' % m + ''.join('  %s %6.2f (%+5.2f ± %4.2f)' % (BN[i], 1e6*v[i], 1e6*(v[i] - ref[0][i]), 1e6*dsd[i]) for i in range(nb))
              + '  dT2 %.3f (%+.3f ± %.3f)' % (1e4*tv, 1e4*(tv - ref[2]), 1e4*tsd))
        out['sets'][sn][m] = dict(n=int(sub.sum()), rho1=v.tolist(), rho1_sd=bt.std(0).tolist(), d_vs_p07Ap=(v - ref[0]).tolist(),
                                  d_vs_p07Ap_sd=dsd.tolist(), dT2=float(tv), dT2_d_vs_p07Ap=float(tv - ref[2]), dT2_d_sd=float(tsd))
json.dump(out, open('out/score_gp9.json', 'w'), indent=1)
