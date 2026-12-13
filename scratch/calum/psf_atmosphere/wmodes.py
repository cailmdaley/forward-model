import sys, time, numpy as np
t0 = time.time()

STRIDE = 1
MF = '/project/6001537/cmurray/megacam_fp_psf/'
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
fp = np.load(MF + 'out/fp.npz'); M = np.load('out/expmeta.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64); ne = exp.max() + 1
x, y = z['x'].astype(float), z['y'].astype(float)
u, v = fp['u'].astype(float), fp['v'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(float) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
snr = z['snr'].astype(float); ra, dec = z['ra'], z['dec']; del z
Ts = Tp/(1 - dT); s1, s2 = q1 + p1, q2 + p2
good = np.isfinite(Ts + s1 + s2 + u + v) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & (Ts > 0)
keep_exp = np.zeros(ne, bool); keep_exp[::STRIDE] = True
good &= keep_exp[exp]
idx = np.where(good)[0]
exp, ccd, x, y, u, v, q1, q2, dT, Ts, s1, s2, snr, ra, dec = (a[idx] for a in (exp, ccd, x, y, u, v, q1, q2, dT, Ts, s1, s2, snr, ra, dec))
N = len(exp); print('stars kept', N, 'load %.0f s' % (time.time() - t0), flush=True)

# pixel -> (u, v) for ellipticities: M' = J M J^T with M = [[1+e1, e2], [e2, 1-e1]]
J = fp['coef'][:, :, 1:]                                  # (40, 2[u,v], 2[x,y])
_U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt    # orthogonal part only: rotation/reflection. The full Jacobian's anisotropic
                                               # scale (0.993-1.0) would add a fake e ~0.005 to residuals (bug found 9 Dec)
def rot(e1, e2):
    Jc = J[ccd]; m = np.zeros((len(e1), 2, 2)); m[:, 0, 0] = 1 + e1; m[:, 1, 1] = 1 - e1; m[:, 0, 1] = m[:, 1, 0] = e2
    mp = np.einsum('nij,njk,nlk->nil', Jc, m, Jc); tr = mp[:, 0, 0] + mp[:, 1, 1]
    return (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
s1, s2 = rot(s1, s2); r1, r2 = rot(q1, q2)               # star e and PSFEx residual in the focal-plane frame
# exposure medians
order = np.argsort(exp, kind='stable'); bnd = np.searchsorted(exp[order], np.arange(ne + 1))
Tmed = np.full(ne, np.nan)
for e in range(ne):
    s = order[bnd[e]:bnd[e+1]]
    if len(s): Tmed[e] = np.median(Ts[s])
t = Ts/Tmed[exp] - 1
raw = np.stack([s1, s2, t], 1)
cnt = np.bincount(exp, minlength=ne).astype(float)
def emean(F): return np.stack([np.bincount(exp, F[:, j], ne) for j in range(3)], 1)/np.maximum(cnt, 1)[:, None]
fine = ccd*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
cen = raw - emean(raw)[exp]
nf = np.bincount(fine, minlength=1280).astype(float)
S = np.stack([np.bincount(fine, cen[:, j], 1280) for j in range(3)], 1)/np.maximum(nf, 1)[:, None]
st = raw - S[fine]
L0 = st - emean(st)[exp]
# instrument modes: coarse cells (CCD x 2 x 4), two random star halves per exposure -> noise-free cross-covariance
coarse = ccd*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3)
rng = np.random.default_rng(3); h = rng.integers(0, 2, N)
# ---- within-CCD structure: L0 minus each exposure's per-CCD mean, binned in fine cells (CCD x 4 x 8)
key_ec = exp*40 + ccd; cec = np.bincount(key_ec, minlength=ne*40).astype(float)
W = L0 - np.stack([np.bincount(key_ec, L0[:, j], ne*40) for j in range(3)], 1)[key_ec]/np.maximum(cec, 1)[key_ec, None]
# same for the PSFEx residual (r1, r2, size residual dT relative) for comparison: what is left after PSFEx
rng = np.random.default_rng(5); h = rng.integers(0, 2, N)
def maps(F, m, cols):
    k = exp[m]*1280 + fine[m]; c = np.bincount(k, minlength=ne*1280).astype(np.float32).reshape(ne, 1280)
    X = np.concatenate([np.bincount(k, F[m, j], ne*1280).astype(np.float32).reshape(ne, 1280) for j in cols], 1)
    C = np.concatenate([c]*len(cols), 1); return np.where(C > 0, X/np.maximum(C, 1), 0).astype(np.float32), (C > 0).astype(np.float32)
res = {}
def pca(XA, OA, XB, OB, sel):
    num = XA[sel].T @ XB[sel]; den = OA[sel].T @ OB[sel]
    C = (num + num.T)/2/np.maximum((den + den.T)/2, 1); w, V = np.linalg.eigh(C.astype(float)); o = np.argsort(w)[::-1]
    return w[o], V[:, o], np.trace(C)
for name, cols in (('e', (0, 1)), ('t', (2,))):
    XA, OA = maps(W, h == 0, cols); XB, OB = maps(W, h == 1, cols)
    w, V, tr = pca(XA, OA, XB, OB, slice(None))
    print(name, 'noise-free within-CCD variance per cell (trace/ncell) %.3e' % (tr/len(w)))
    print(name, 'top 15 eigenvalues / trace:', np.round(w[:15]/tr, 3))
    print(name, 'most negative 5 / trace (noise scale):', np.round(w[-5:]/tr, 3))
    # stability: modes from even vs odd exposures; principal angles of the top-k subspaces
    ev = np.arange(ne) % 2 == 0
    we, Ve, _ = pca(XA, OA, XB, OB, ev); wo, Vo, _ = pca(XA, OA, XB, OB, ~ev)
    for k in (1, 3, 5, 10, 15):
        sv = np.linalg.svd(Ve[:, :k].T @ Vo[:, :k], compute_uv=False)
        print(name, 'k=%d even/odd subspace overlap (mean cos^2): %.3f' % (k, np.mean(sv**2)))
    # how much of the odd half's noise-free variance the even half's modes capture
    for k in (5, 10, 20):
        P = Ve[:, :k]; num = XA[~ev] @ P; num2 = XB[~ev] @ P
        print(name, 'k=%d: even modes capture %.3f of odd-half noise-free variance' % (k, (num*num2).sum()/ (XA[~ev]*XB[~ev]).sum()))
    res[name] = dict(w=w, V=V[:, :60].astype(np.float32), tr=tr)
# how the within-CCD structure persists between consecutive exposures (fine-cell maps, cross of different exposures)
np.savez('out/wmodes.npz', **{'%s_%s' % (n, k): v for n in res for k, v in res[n].items()})
print('done %.0f s' % (time.time() - t0))
