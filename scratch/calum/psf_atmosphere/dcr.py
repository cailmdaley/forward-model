"""Is the zenith-pointing whole-field PSF elongation chromatic (refraction) or not (flexure)? On fit5's 140 exposures,
per star: e along the zenith direction (e_z) against Gaia BP-RP, within each exposure (exposure mean removed), and
the slope against tan^2 z. Read only: /scratch/cmurray/starsel/fit5/.
  python dcr.py -> out/dcr.npz"""
import glob, numpy as np
M = np.load('out/expmeta.npz'); pos = {n: i for i, n in enumerate(M['names'])}
fp = np.load('/project/6001537/cmurray/megacam_fp_psf/out/fp.npz'); J = fp['coef'][:, :, 1:]
U_, s_, Vt = np.linalg.svd(J); J = U_ @ Vt
rows = []
for f in sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz')):
    z = np.load(f); name = f.split('-')[-1][:-4]; i = pos.get(name)
    if i is None: continue
    s = z['star']; c = z['c_bp_rp']; cc = z['c_ccd'].astype(int)
    ok = np.isfinite(s).all(1) & np.isfinite(c) & (s[:, 2] > 0) & z['c_g_clean'] & (c > 0) & (c < 3.5)
    if ok.sum() < 50: continue
    Jc = J[cc[ok]]; e1, e2 = s[ok, 0], s[ok, 1]
    m = np.zeros((ok.sum(), 2, 2)); m[:, 0, 0] = 1 + e1; m[:, 1, 1] = 1 - e1; m[:, 0, 1] = m[:, 1, 0] = e2
    mp = np.einsum('nij,njk,nlk->nil', Jc, m, Jc); tr = mp[:, 0, 0] + mp[:, 1, 1]
    u1, u2 = (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
    pz = M['phi_zen'][i]; ez = u1*np.cos(2*pz) + u2*np.sin(2*pz); ex = -u1*np.sin(2*pz) + u2*np.cos(2*pz)
    t = s[ok, 2]/np.median(s[ok, 2]) - 1
    # within-exposure slopes against colour, with CCD means removed (the field pattern varies by CCD, colour does not)
    def slope(y):
        yc = y - (np.bincount(cc[ok], y, 40)/np.maximum(np.bincount(cc[ok], minlength=40), 1))[cc[ok]]
        xc = c[ok] - (np.bincount(cc[ok], c[ok], 40)/np.maximum(np.bincount(cc[ok], minlength=40), 1))[cc[ok]]
        b = (xc*yc).sum()/(xc*xc).sum(); r = yc - b*xc; return b, np.sqrt((r**2).sum()/(xc*xc).sum()/(len(r) - 41))
    bz, sz = slope(ez); bx, sx = slope(ex); bt, st = slope(t)
    am = M['AIRMASS'][i]; rows.append([am, np.sqrt(max(am**2 - 1, 0)), bz, sz, bx, sx, bt, st, ez.mean(), ok.sum()])
R = np.array(rows); np.savez('out/dcr.npz', R=R, cols=np.array(['airmass', 'tanz', 'bz', 'sz', 'bx', 'sx', 'bt', 'st', 'ezmean', 'n']))
print('exposures', len(R), 'stars per exposure', np.median(R[:, 9]))
w = 1/R[:, 3]**2
for lo, hi in ((1, 1.15), (1.15, 1.3), (1.3, 1.5), (1.5, 3)):
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    if m.sum() < 3: continue
    def wm(b, s): ww = 1/s[m]**2; return (b[m]*ww).sum()/ww.sum(), 1/np.sqrt(ww.sum())
    print('airmass %.2f-%.2f n=%3d: d e_zenith/d(BP-RP) = %+.4f +- %.4f | d e_45/d(BP-RP) = %+.4f +- %.4f | d t/d(BP-RP) = %+.4f +- %.4f | mean e_z %.3f' % (
        lo, hi, m.sum(), *wm(R[:, 2], R[:, 3]), *wm(R[:, 4], R[:, 5]), *wm(R[:, 6], R[:, 7]), R[m, 8].mean()))
A = np.stack([np.ones(len(R)), R[:, 1]**2], 1); W = np.diag(w)
b = np.linalg.solve(A.T @ W @ A, A.T @ W @ R[:, 2]); cov = np.linalg.inv(A.T @ W @ A)
print('fit d e_z/d(BP-RP) = a + b tan^2 z: a = %+.4f +- %.4f, b = %+.4f +- %.4f' % (b[0], np.sqrt(cov[0, 0]), b[1], np.sqrt(cov[1, 1])))
