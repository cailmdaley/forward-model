"""stamp+A accepts 24 exposure-CCDs whose PSF stamp rejected: are those PSFs good? Reserve-star residuals there vs elsewhere."""
import glob, numpy as np, h5py
C = '/scratch/cmurray/psf_improved/cache/campaign'
def sc(k):
    f = h5py.File(glob.glob(f'{C}/{k}/products/full_starcat_*.hdf5')[0], 'r')['exposures']
    return np.concatenate([f[e][:] for e in sorted(f)])
S, A = sc('5f99f071450b'), sc('763948d6a24f')
acc = lambda d: {(int(e), int(c)) for e, c in zip(d['EXP_ID'][d['ACCEPTED'] != 0], d['CCD_NB'][d['ACCEPTED'] != 0])}
new = acc(A) - acc(S); print('newly accepted exposure-CCDs', len(new))
key = np.array([(int(e), int(c)) in new for e, c in zip(A['EXP_ID'], A['CCD_NB'])])
ok = (A['HSM_FLAG_PSF'] == 0) & (A['HSM_FLAG_STAR'] == 0) & (A['ACCEPTED'] != 0)
dT = (A['HSM_T_STAR'] - A['HSM_T_PSF']) / A['HSM_T_STAR']; q = np.hypot(A['HSM_G1_STAR'] - A['HSM_G1_PSF'], A['HSM_G2_STAR'] - A['HSM_G2_PSF'])
for nm, m in (('new CCDs', ok & key), ('other CCDs', ok & ~key)):
    print('%-10s stars %6d  dT median %+.4f mean %+.4f  |q| median %.4f 90%% %.4f  T_PSF median %.3f' % (nm, m.sum(), np.median(dT[m]), np.mean(dT[m]),
          np.median(q[m]), np.quantile(q[m], .9), np.median(A['HSM_T_PSF'][m])))
for e, c in sorted(new):
    m = ok & (A['EXP_ID'] == e) & (A['CCD_NB'] == c)
    if m.sum(): print(' ', e, c, 'n', m.sum(), 'dT med %+.3f' % np.median(dT[m]), '|q| med %.4f' % np.median(q[m]), 'T_PSF/exp median %.3f' % (np.median(A['HSM_T_PSF'][m]) / np.median(A['HSM_T_PSF'][ok & (A['EXP_ID'] == e)])))
# stamp's raw starcat on those CCDs: present but rejected?
ks = np.array([(int(e), int(c)) in new for e, c in zip(S['EXP_ID'], S['CCD_NB'])]); print('stamp rows on those CCDs', ks.sum(), 'accepted', (S['ACCEPTED'][ks] != 0).sum())
