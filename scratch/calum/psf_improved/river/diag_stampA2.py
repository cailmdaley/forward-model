"""Which exposure-CCDs differ between stamp and stamp+A: CCDs present in each validation star catalogue, ACCEPTED, and
the per-CCD mean PSF size of reserve stars."""
import glob, numpy as np, h5py
C = '/scratch/cmurray/psf_improved/cache/campaign'
def sc(k):
    f = h5py.File(glob.glob(f'{C}/{k}/products/full_starcat_*.hdf5')[0], 'r')['exposures']
    return {e: f[e][:] for e in f}
S, A = sc('5f99f071450b'), sc('763948d6a24f')
print('exposures', len(S), len(A), 'cols', A[list(A)[0]].dtype.names)
ccdcol = [c for c in A[list(A)[0]].dtype.names if c.upper() in ('CCD_NB', 'CCD', 'CCD_ID', 'EXT')][0]
tot = 0
for e in sorted(set(S) | set(A)):
    s, a = S.get(e), A.get(e)
    if s is None or a is None: print(e, 'missing in', 'stamp' if s is None else 'stamp+A'); continue
    cs, ca = set(np.unique(s[ccdcol])), set(np.unique(a[ccdcol]))
    accs = set(np.unique(s[ccdcol][s['ACCEPTED'] != 0])); acca = set(np.unique(a[ccdcol][a['ACCEPTED'] != 0]))
    dT = []
    for c in sorted(cs & ca):
        ts, ta = s['HSM_T_PSF'][s[ccdcol] == c], a['HSM_T_PSF'][a[ccdcol] == c]
        if len(ts) and len(ta): dT.append((c, np.median(ta) / np.median(ts) - 1))
    big = [(c, round(float(d), 3)) for c, d in dT if abs(d) > 0.03]
    if cs != ca or accs != acca or big:
        tot += len(big); print(e, 'ccds only stamp', sorted(cs - ca), 'only A', sorted(ca - cs), 'accepted-only stamp', sorted(accs - acca),
                               'accepted-only A', sorted(acca - accs), 'big dT', big)
print('CCDs with |median T_PSF ratio - 1| > 3%:', tot)
