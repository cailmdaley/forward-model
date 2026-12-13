"""Focal-plane PSF model for MegaCam, in moment space, cross-fitted, scored on held-out reserve stars.

Second moments add under convolution, so per star we model (T, M1, M2) = (T, e1 T, e2 T) [arcsec^2]: an
instrumental pattern plus an atmospheric term simply sum there. Two families:
  pure  : star moments = instrument(x, state) + per-exposure atmospheric polynomial over the focal plane
  hybrid: star moments = PSFEx + instrument_residual(x, state) [+ per-exposure polynomial]
Instrument pieces, learned on one half of the exposures (fold) and applied to the other:
  static  mean pattern on fine cells (CCD x 4 x 8), each exposure's field mean removed first
  state   per coarse cell (CCD x 2 x 4), linear in z_e: gravity in the tube frame (HA, dec), elevation^2,
          ambient temperature, humidity, hours into the night, and one dummy per semester
  modes   leading eigenvectors of the cross-covariance of two independent star halves (noise-free) of the
          coarse-cell residual after static+state; coefficients fitted per exposure
Each test exposure's reserve stars are split at random into A (fit the per-exposure terms) and B (score).
Writes out/model_<tag>.npz: for every B star of every exposure, residual e1, e2, dT/T under each variant.
  python model.py [poly_order=2] [K=6]"""
import sys, time, numpy as np
t0 = time.time()
P = int(sys.argv[1]) if len(sys.argv) > 1 else 2
K = int(sys.argv[2]) if len(sys.argv) > 2 else 6
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
fp = np.load('out/fp.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64); ne = exp.max() + 1
x, y = z['x'].astype(float), z['y'].astype(float); u, v = fp['u'].astype(float), fp['v'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
sT = Tp/(1 - dT); s1, s2 = q1 + p1, q2 + p2
S = np.stack([sT, s1*sT, s2*sT], 1)           # star moments
PX = np.stack([Tp, p1*Tp, p2*Tp], 1)          # PSFEx at the star
good = np.isfinite(S).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
print('stars', len(exp), 'kept', good.mean(), flush=True)
fine = ccd*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
coarse = ccd*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3)
nf, nc = fine.max() + 1, coarse.max() + 1
rng = np.random.default_rng(20261208)
fold = rng.integers(0, 2, ne)                 # exposure fold
quart = rng.integers(0, 4, len(exp))          # star quarter: 0, 1 = A1, A2 (fit); 2, 3 = B1, B2 (score)
half = quart % 2                              # for the instrument's cross-half covariance (learned on other exposures)

# --- exposure state features
lat = np.radians(19.8253); H = np.radians(st['ha']); d = np.radians(st['dec0'])
gx = np.cos(lat)*np.sin(H); gy = np.sin(lat)*np.cos(d) - np.cos(lat)*np.sin(d)*np.cos(H)
gz = np.sin(lat)*np.sin(d) + np.cos(lat)*np.cos(d)*np.cos(H)
mjd = st['mjd']; night = np.floor(mjd - 10/24 + 0.5).astype(int)
first = {}
for n_, m_ in zip(night, mjd): first[n_] = min(first.get(n_, 1e9), m_)
hrs = np.array([(m_ - first[n_])*24 for n_, m_ in zip(night, mjd)])
temp = np.where(np.isfinite(st['temp']), st['temp'], np.nanmean(st['temp']))
hum = np.where(np.isfinite(st['hum']), st['hum'], np.nanmean(st['hum']))
cont = np.stack([gx, gy, gz, gz**2, temp, hum, hrs], 1)
cont = (cont - cont.mean(0))/cont.std(0)
yr = (mjd - 51544.5)/365.25 + 2000; sem = np.floor(yr*2).astype(int); sem -= sem.min()
D = np.eye(sem.max() + 1)[sem]
Z = np.concatenate([cont, D], 1); nz = Z.shape[1]
feat_names = ['gx', 'gy', 'gz', 'gz2', 'temp', 'hum', 'hrs'] + ['sem%d' % i for i in range(D.shape[1])]
print('features', nz, 'semesters', D.sum(0).astype(int).tolist(), flush=True)

def cellmean(vals, key, nkey, w=None):
    s = np.zeros((nkey, vals.shape[1])); n = np.bincount(key, w, nkey)
    for j in range(vals.shape[1]): s[:, j] = np.bincount(key, vals[:, j]*(1 if w is None else w), nkey)
    return s, n

def poly(uu, vv, p):
    a, b = uu/60, vv/60   # degrees
    return np.stack([a**i*b**j for i in range(p + 1) for j in range(p + 1 - i)], 1)

def learn(F, tr):
    """Instrument model for field array F (nstar x 3) on training-fold stars tr."""
    # remove each exposure's mean over its stars
    s, n = cellmean(F[tr], exp[tr], ne); emean = s/np.maximum(n, 1)[:, None]
    G = F - emean[exp]
    s, n = cellmean(G[tr], fine[tr], nf); mu = s/np.maximum(n, 1)[:, None]
    R = G - mu[fine]
    # per exposure x coarse cell means, then per-cell weighted ridge regression on Z
    key = exp*nc + coarse
    s, n = cellmean(R[tr], key[tr], ne*nc); n = n.reshape(ne, nc); m = (s/np.maximum(n.reshape(-1), 1)[:, None]).reshape(ne, nc, 3)
    beta = np.zeros((nc, nz, 3))
    for c in range(nc):
        w = n[:, c]
        A = (Z*w[:, None]).T @ Z + 1e-2*np.eye(nz)*max(w.sum(), 1)/ne
        beta[c] = np.linalg.solve(A, (Z*w[:, None]).T @ m[:, c, :])
    R2 = R - np.einsum('sz,szk->sk', Z[exp], beta[coarse])
    # modes from cross-covariance of independent star halves (A x B), per exposure x coarse cell
    mats = []
    for h in (0, 1):
        sel = tr & (half == h)
        s, n = cellmean(R2[sel], key[sel], ne*nc); n = n.reshape(ne, nc)
        mats.append(((s/np.maximum(n.reshape(-1), 1)[:, None]).reshape(ne, nc*3), np.repeat(n, 3, axis=1) > 0))
    (XA, okA), (XB, okB) = mats
    ok = okA & okB; XA = np.where(ok, XA, 0); XB = np.where(ok, XB, 0)
    C = XA.T @ XB; C = (C + C.T)/2
    norm = ok.T.astype(float) @ ok.astype(float)
    C = C/np.maximum(norm, 1)
    ev, V = np.linalg.eigh(C); o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
    return dict(mu=mu, beta=beta, modes=V[:, :12].reshape(nc, 3, 12), ev=ev[:40], trace=np.trace(C))

def to_e(M):
    return M[:, 1]/M[:, 0], M[:, 2]/M[:, 0], M[:, 0]

out = {}
variants = ['psfex', 'p_static', 'p_state', 'p_modes', 'h_corr', 'h_full', 'h_poly']
res = {k: np.full((len(exp), 3), np.nan, np.float32) for k in variants}
learned = {}
for f in (0, 1):
    tr = good & (fold[exp] != f); te = good & (fold[exp] == f)
    Lp = learn(S, tr); Lh = learn(S - PX, tr)
    learned[f] = (Lp, Lh)
    print('fold', f, 'learned', time.time() - t0, 'pure eig', np.round(Lp['ev'][:8]/Lp['trace'], 3), 'hybrid eig', np.round(Lh['ev'][:8]/Lh['trace'], 3), flush=True)
    order = np.argsort(exp, kind='stable'); b = np.searchsorted(exp[order], np.arange(ne + 1))
    for e in np.where(fold == f)[0]:
        idx = order[b[e]:b[e+1]]; idx = idx[te[idx]]
        if len(idx) < 20: continue
        for qa, qb in ((0, 2), (1, 3)):
            A_ = idx[quart[idx] == qa]; B_ = idx[quart[idx] == qb]
            if len(A_) < 10 or len(B_) < 3: continue
            es, e1, e2 = S[B_], *[None]*2
            se1, se2, sTT = es[:, 1]/es[:, 0], es[:, 2]/es[:, 0], es[:, 0]
            def score(Mmod, name):
                m1, m2, mT = to_e(Mmod)
                res[name][B_] = np.stack([se1 - m1, se2 - m2, (sTT - mT)/sTT], 1)
            score(PX[B_], 'psfex')
            for fam, L, base in (('p', Lp, np.zeros_like(S)), ('h', Lh, PX)):
                inst = L['mu'][fine] if False else None
                def instr(ii, state=True):
                    r = L['mu'][fine[ii]] + base[ii]
                    if state: r = r + np.einsum('z,szk->sk', Z[e], L['beta'][coarse[ii]])
                    return r
                def fitpoly(ii, jj, Kk, p, state=True):
                    # per-exposure: polynomial of order p in each field (+ Kk shared modes), fitted on A stars ii, predicted at jj
                    IA, IB = instr(ii, state), instr(jj, state)
                    YA = S[ii] - IA
                    PA, PB = poly(u[ii], v[ii], p), poly(u[jj], v[jj], p); npo = PA.shape[1]
                    nA = len(ii)
                    X = np.zeros((3*nA, 3*npo + Kk))
                    for k in range(3): X[k*nA:(k+1)*nA, k*npo:(k+1)*npo] = PA
                    if Kk:
                        Md = L['modes'][coarse[ii]][:, :, :Kk]   # nA x 3 x Kk
                        for k in range(3): X[k*nA:(k+1)*nA, 3*npo:] = Md[:, k, :]
                    c, *_ = np.linalg.lstsq(X, YA.T.reshape(-1), rcond=None)
                    pred = IB.copy()
                    for k in range(3): pred[:, k] += PB @ c[k*npo:(k+1)*npo]
                    if Kk: pred += np.einsum('skm,m->sk', L['modes'][coarse[jj]][:, :, :Kk], c[3*npo:])
                    return pred
                if fam == 'p':
                    score(fitpoly(A_, B_, 0, P, state=False), 'p_static')
                    score(fitpoly(A_, B_, 0, P), 'p_state')
                    score(fitpoly(A_, B_, K, P), 'p_modes')
                else:
                    score(instr(B_), 'h_corr')
                    score(fitpoly(A_, B_, K, 0), 'h_full')
                    score(fitpoly(A_, B_, K, P), 'h_poly')
    print('fold', f, 'scored', time.time() - t0, flush=True)

B = np.isfinite(res['psfex'][:, 0])
for k in variants:
    r = res[k][B]
    print('%-9s mean e1 %.2e e2 %.2e dT %.2e | rms e %.5f dT %.5f' % (k, *r.mean(0), np.sqrt((r[:, :2]**2).mean()), np.sqrt((r[:, 2]**2).mean())))
np.savez('out/model_P%d_K%d_x.npz' % (P, K), idx=np.where(B)[0], quart=quart[B], fold=fold, feat_names=feat_names,
         **{k: res[k][B] for k in variants},
         **{'%s_%s_%d' % (fam, nm, f): learned[f][j][nm] for f in (0, 1) for j, fam in enumerate('ph') for nm in ('mu', 'beta', 'modes', 'ev', 'trace')})
print('done', time.time() - t0)
