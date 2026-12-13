"""Coherence of the MegaCam PSF field within and across exposures, on the 16,872 UNIONS v2.0.0 exposures' reserve stars.

Per star the measured PSF is (e1, e2, t) with t = T/T_exp - 1 (T_exp the exposure's median star T); ellipticities are
rotated from pixel axes into the focal plane (u east, v north) with each CCD's Jacobian (all CCDs are mirror images
of the sky: e2 flips). Five "levels" of the field:
  raw   the star's own moments
  st    minus the static focal-plane map (survey mean of the exposure-centred field in CCD x 4 x 8 cells)
  L0    st minus the exposure's mean: what varies across the field in one exposure
  LK    L0 minus K per-exposure instrument modes (noise-free PCA of coarse-cell maps across exposures: tilt, focus)
  px    the PSFEx residual (star minus PSFEx at the star): what the current model misses
Within each exposure: star pairs binned in separation r and accumulated as xi+ = <e.e'>, xi- (rotated by 4 phi),
xi_tt = <t t'>, and the cos 2phi / sin 2phi quadrupoles of xi+ and xi_tt (phi in the u,v plane) for the anisotropy.
Across exposures: pairs of exposures at given lag (consecutive, 2, 3-5, 6-20 in the night, other nights), stars
crossed at focal-plane separation r, giving how much of the field persists.
  python coh.py [K=3] [stride=1] -> out/coh.npz
"""
import sys, time, numpy as np
t0 = time.time()
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 1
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
def cellmap(F, m):
    key = exp[m]*320 + coarse[m]; c = np.bincount(key, minlength=ne*320).astype(float)
    out = np.stack([np.bincount(key, F[m, j], ne*320) for j in range(3)], 1)
    mean = out/np.maximum(c, 1)[:, None]; return mean.reshape(ne, 320, 3), c.reshape(ne, 320)
mA, cA = cellmap(L0, h == 0); mB, cB = cellmap(L0, h == 1)
ok = (cA > 0) & (cB > 0)
full = ok.all(1) | (ok.mean(1) > 0.9)
XA = np.where(ok[:, :, None], mA, 0)[full].reshape(full.sum(), -1); XB = np.where(ok[:, :, None], mB, 0)[full].reshape(full.sum(), -1)
C = (XA.T @ XB + XB.T @ XA)/2/full.sum()
w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
print('mode eigenvalues (frac of trace of noise-free cov):', np.round(w[:8]/np.trace(C), 3), flush=True)
modes = V[:, :K].reshape(320, 3, K)                      # per coarse cell, per field component
LK = L0.copy(); amps = np.zeros((ne, K))
Xm = modes[coarse]                                       # (N, 3, K)
for e in range(ne):
    s = order[bnd[e]:bnd[e+1]]
    if len(s) < 30: continue
    A = Xm[s].reshape(-1, K); b = L0[s].reshape(-1)
    a = np.linalg.lstsq(A, b, rcond=None)[0]; amps[e] = a
    LK[s] -= (Xm[s] @ a)
px = np.stack([r1, r2, dT/(1 - dT)], 1)                  # t residual = Ts/Tp - 1, with dT = (Ts - Tp)/Ts
LEV = {'raw': raw, 'st': st, 'L0': L0, 'LK': LK, 'px': px}
print('fields built %.0f s' % (time.time() - t0), flush=True)

# separation bins [arcmin]
RB = np.geomspace(0.25, 80, 21); NR = len(RB) - 1; RC = np.sqrt(RB[1:]*RB[:-1])
Q = ('n', 'xip', 'xim', 'xtt', 'xip_c', 'xip_s', 'xtt_c', 'xtt_s', 'xet')
within = {L: np.zeros((ne, len(Q), NR)) for L in LEV}
onept = {L: np.zeros((ne, 3, 2)) for L in LEV}       # mean and variance per component
FALL = np.concatenate([LEV[L] for L in LEV], 1)        # (N, 3*nlev): all levels at once
NL = len(LEV)
def acc(sa, sb, same):
    """pair sums over stars sa x sb (all levels); same=True -> unique pairs i<j. Returns (nlev, nQ, NR)"""
    ua, va, ub, vb = u[sa], v[sa], u[sb], v[sb]
    du = ub[None, :] - ua[:, None]; dv = vb[None, :] - va[:, None]
    if same:
        ia, ib = np.triu_indices(len(sa), 1); du, dv = du[ia, ib], dv[ia, ib]
    else:
        ia, ib = np.indices(du.shape); ia, ib, du, dv = ia.ravel(), ib.ravel(), du.ravel(), dv.ravel()
    r = np.hypot(du, dv); k = np.searchsorted(RB, r) - 1; m = (k >= 0) & (k < NR)
    k, ia, ib, du, dv = k[m], ia[m], ib[m], du[m], dv[m]
    phi = np.arctan2(dv, du); c2, s2_ = np.cos(2*phi), np.sin(2*phi); c4, s4 = np.cos(4*phi), np.sin(4*phi)
    A, B = FALL[sa][ia], FALL[sb][ib]
    res = np.zeros((NL, len(Q), NR)); res[:, 0] = np.bincount(k, minlength=NR)
    for l in range(NL):
        a, b = A[:, 3*l:3*l+3], B[:, 3*l:3*l+3]
        xp = a[:, 0]*b[:, 0] + a[:, 1]*b[:, 1]
        xm = (a[:, 0]*b[:, 0] - a[:, 1]*b[:, 1])*c4 + (a[:, 0]*b[:, 1] + a[:, 1]*b[:, 0])*s4
        tt = a[:, 2]*b[:, 2]
        et = 0.5*(a[:, 0]*b[:, 2] + a[:, 2]*b[:, 0])*c2 + 0.5*(a[:, 1]*b[:, 2] + a[:, 2]*b[:, 1])*s2_   # e radial to the pair x t
        for j, w_ in enumerate((xp, xm, tt, xp*c2, xp*s2_, tt*c2, tt*s2_, et)):
            res[l, j + 1] = np.bincount(k, w_, NR)
    return res
def job_within(e):
    s = order[bnd[e]:bnd[e+1]]
    if len(s) < 30: return e, None
    return e, acc(s, s, True)
def job_across(ef):
    e, f = ef; return acc(order[bnd[e]:bnd[e+1]], order[bnd[f]:bnd[f+1]], False)
import multiprocessing as mp, os
NCPU = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
pool = mp.get_context('fork').Pool(NCPU)
for e, r_ in pool.imap_unordered(job_within, range(ne), chunksize=50):
    if r_ is None: continue
    s = order[bnd[e]:bnd[e+1]]
    for l, (L, F) in enumerate(LEV.items()):
        within[L][e] = r_[l]; onept[L][e, :, 0] = F[s].mean(0); onept[L][e, :, 1] = F[s].var(0)
print('within done %.0f s' % (time.time() - t0), flush=True)

# across exposures: same night, by lag in exposure number; and different nights
names = M['names'].astype(np.int64); night = M['night']; mjd = M['MJD_OBS']
have = np.where(cnt >= 30)[0]
lagcls = {'1': (1, 1), '2': (2, 2), '3-5': (3, 5), '6-20': (6, 20)}
pairs = {}
pos = {n: i for i, n in enumerate(names)}
for lab, (a, b) in lagcls.items():
    pl = []
    for e in have:
        for d in range(a, b + 1):
            f = pos.get(names[e] + d)
            if f is not None and cnt[f] >= 30 and night[f] == night[e]: pl.append((e, f))
    pairs[lab] = np.array(pl, dtype=np.int64).reshape(-1, 2)
ee = rng.choice(have, 6000); ff = rng.choice(have, 6000); mk = night[ee] != night[ff]
pairs['night'] = np.stack([ee[mk], ff[mk]], 1)
NPAIR = 2000
across = {}; across_dt = {}
for lab, pl in pairs.items():
    if len(pl) > NPAIR: pl = pl[rng.choice(len(pl), NPAIR, replace=False)]
    pairs[lab] = pl
    across[lab] = {L: np.zeros((len(pl), len(Q), NR)) for L in LEV}
    across_dt[lab] = (mjd[pl[:, 1]] - mjd[pl[:, 0]])*1440
    for j, r_ in enumerate(pool.imap(job_across, [tuple(x) for x in pl], chunksize=20)):
        for l, L in enumerate(LEV): across[lab][L][j] = r_[l]
    print('across', lab, len(pl), 'median dt %.1f min' % np.median(across_dt[lab]), '%.0f s' % (time.time() - t0), flush=True)

# measurement noise: per-star variance vs 1/snr^2 after removing a local (CCD-cell) mean, per level
out = dict(RB=RB, RC=RC, Q=np.array(Q), K=K, mode_ev=w[:20]/np.trace(C), modes=modes, amps=amps, S=S, Tmed=Tmed, cnt=cnt, stride=STRIDE)
for L in LEV:
    out['w_' + L] = within[L]; out['p_' + L] = onept[L]
    for lab in pairs: out['a_%s_%s' % (lab, L)] = across[lab][L]
for lab in pairs: out['pairs_' + lab] = pairs[lab]; out['dt_' + lab] = across_dt[lab]
# per-exposure snr-binned residual variance of px (noise model)
sb = np.digitize(snr, [50, 80, 120, 200, 400, 1e9])
out['snr_var'] = np.array([[px[sb == b, j].var() for j in range(3)] for b in range(6)])
out['snr_med'] = np.array([np.median(snr[sb == b]) for b in range(6)])
np.savez('out/coh%s.npz' % ('' if STRIDE == 1 else '_s%d' % STRIDE), **out)
print('done %.0f s' % (time.time() - t0))
