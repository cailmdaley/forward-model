"""Why stamp+A's paired PSF size is noisy: compare per-galaxy PSF moments of stamp+A against stamp, row by row."""
import glob, numpy as np, h5py
C = '/scratch/cmurray/psf_improved/cache/campaign'
def load(k):
    f = h5py.File(glob.glob(f'{C}/{k}/products/final_cat_*.hdf5')[0], 'r'); g = f['patches'][list(f['patches'])[0]]
    cols = ['NUMBER', 'NGMIX_T_PSF_ORIG_NOSHEAR', 'NGMIX_G1_PSF_ORIG_NOSHEAR', 'NGMIX_G2_PSF_ORIG_NOSHEAR', 'NGMIX_FLAGS_NOSHEAR', 'NGMIX_N_EPOCH', 'N_EPOCH']
    t = sorted(g); o = {c: np.concatenate([g[x][c] for x in t]) for c in cols if c in g[t[0]].dtype.names}
    o['tile'] = np.concatenate([np.full(len(g[x]), i) for i, x in enumerate(t)]); return o, t
S, ts = load('5f99f071450b'); A, ta = load('763948d6a24f')
assert ts == ta and np.array_equal(S['NUMBER'], A['NUMBER'])
ok = (S['NGMIX_FLAGS_NOSHEAR'] == 0) & (A['NGMIX_FLAGS_NOSHEAR'] == 0) & (S['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0) & (A['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0)
r = A['NGMIX_T_PSF_ORIG_NOSHEAR'][ok] / S['NGMIX_T_PSF_ORIG_NOSHEAR'][ok] - 1
dg = np.hypot(A['NGMIX_G1_PSF_ORIG_NOSHEAR'][ok] - S['NGMIX_G1_PSF_ORIG_NOSHEAR'][ok], A['NGMIX_G2_PSF_ORIG_NOSHEAR'][ok] - S['NGMIX_G2_PSF_ORIG_NOSHEAR'][ok])
print('rows ok', ok.sum(), 'of', len(ok))
print('T_PSF ratio-1 quantiles [.001 .01 .05 .5 .95 .99 .999]:', np.round(np.quantile(r, [.001, .01, .05, .5, .95, .99, .999]), 4), 'mean', r.mean())
print('|dg_PSF| quantiles:', np.round(np.quantile(dg, [.5, .9, .99, .999]), 4))
bad = (np.abs(r) > 0.05) | (dg > 0.02); print('outliers (|dT|>5% or |dg|>0.02):', bad.sum(), bad.mean())
tl = S['tile'][ok]
for i in np.argsort(-np.bincount(tl[bad], minlength=len(ts)))[:8]:
    print(' tile', ts[i], 'outliers', (bad & (tl == i)).sum(), 'of', (tl == i).sum())
if 'NGMIX_N_EPOCH' in S: print('n_epoch differs:', (S['NGMIX_N_EPOCH'] != A['NGMIX_N_EPOCH']).mean())
