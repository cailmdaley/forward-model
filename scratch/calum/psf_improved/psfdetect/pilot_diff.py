"""Paired view of the moment proxy (twin, SIMULATED): round-1.0 against a PSF-kernel run. Objects both detect carry
the same u (same pixels, same position), so the filters differ only through the objects one of them alone detects.
Prints, with a delete-one-tile jackknife: the difference of alpha_u and of the mean-u slope, and the round-only and
kernel-only subsets.  python pilot_diff.py RUN"""
import sys, numpy as np
from scipy.spatial import cKDTree
O = '/scratch/cmurray/psf_improved/psfdetect'
A = dict(np.load(f'{O}/proxy-twin-round-1.0.npz')); B = dict(np.load(f'{O}/proxy-twin-{sys.argv[1]}.npz'))
def ok(D): return np.isfinite(D['u1']) & np.isfinite(D['u2']) & (np.abs(D['u1']) < 5) & (np.abs(D['u2']) < 5)
def onlyin(X, Y):
    out = np.zeros(len(X['ra']), bool)
    for t in np.unique(X['tile']):
        mx, my = X['tile'] == t, Y['tile'] == t
        d, _ = cKDTree(np.c_[Y['ra'][my], Y['dec'][my]]).query(np.c_[X['ra'][mx], X['dec'][mx]])
        out[np.where(mx)[0]] = d > 0.3 / 3600
    return out
A['only'] = onlyin(A, B); B['only'] = onlyin(B, A)
def stats(D, m):
    u1, u2, p1, p2 = D['u1'][m], D['u2'][m], D['p1'][m], D['p2'][m]
    a = (np.sum((u1-u1.mean())*(p1-p1.mean())) + np.sum((u2-u2.mean())*(p2-p2.mean()))) / (np.sum((p1-p1.mean())**2) + np.sum((p2-p2.mean())**2))
    s = (np.sum(u1*p1) + np.sum(u2*p2)) / (np.sum(p1**2) + np.sum(p2**2))
    return np.array([a, s, u2.mean()])
def jk(f):
    full = f(None); ts = np.unique(A['tile'])
    j = np.array([f(t) for t in ts]); n = len(ts)
    return full, np.sqrt((n-1)/n*np.sum((j-j.mean(0))**2, 0))
sel = lambda D, t, extra=True: ok(D) & extra & (True if t is None else D['tile'] != t)
f = lambda t: stats(B, sel(B, t)) - stats(A, sel(A, t))
v, e = jk(f); print(f'{sys.argv[1]} minus round-1.0: alpha_u {v[0]:+.3f}+-{e[0]:.3f}  slope(u on p, no mean) {v[1]:+.3f}+-{e[1]:.3f}  mean u2 {v[2]:+.4f}+-{e[2]:.4f}')
for lab, D in (('round-only', A), (f'{sys.argv[1]}-only', B)):
    v, e = jk(lambda t: stats(D, sel(D, t, D['only'])))
    print(f'{lab:22s} N={int((ok(D)&D["only"]).sum()):6d}  alpha_u {v[0]:+.3f}+-{e[0]:.3f}  slope {v[1]:+.3f}+-{e[1]:.3f}  mean u2 {v[2]:+.4f}+-{e[2]:.4f}')
