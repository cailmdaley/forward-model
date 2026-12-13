"""Per-exposure amplitudes of the PSF's recurring focal-plane modes, and how much of them telescope state predicts.

For every exposure: star moments (T, M1, M2) minus the exposure mean and the static pattern (fold-0 model), averaged
into coarse cells, and the 8 leading fold-0 modes fitted by least squares (cell weights = star counts), on each star
half separately (A, B) so that the noise-free variance of each amplitude is cov(a_A, a_B). Then each amplitude is
regressed on state (gravity components, gz^2, temperature, humidity, hours into the night, semester), cross-validated
by exposure fold; R^2 is quoted against the noise-free variance. Also against FWHM and DIMM/MASS (atmosphere).
  python modecoef.py out/model_P2_K6.npz -> out/modecoef.npz"""
import sys, numpy as np
M = np.load(sys.argv[1]); z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64); ne = exp.max() + 1
x, y = z['x'].astype(float), z['y'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
sT = Tp/(1 - dT); S = np.stack([sT, (q1 + p1)*sT, (q2 + p2)*sT], 1)
good = np.isfinite(S).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
fine = ccd*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
coarse = ccd*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3); nc = 320
mu = M['p_mu_0']; modes = M['p_modes_0'][:, :, :8].reshape(nc*3, 8); fold = M['fold']
emean = np.stack([np.bincount(exp[good], S[good, k], ne) for k in range(3)], 1)/np.maximum(np.bincount(exp[good], None, ne), 1)[:, None]
G = S - emean[exp] - mu[fine]
half = np.random.default_rng(7).integers(0, 2, len(exp))
amps = np.full((2, ne, 8), np.nan)
for h in (0, 1):
    sel = good & (half == h); key = exp[sel]*nc + coarse[sel]
    n = np.bincount(key, None, ne*nc).reshape(ne, nc)
    m = np.stack([np.bincount(key, G[sel, k], ne*nc) for k in range(3)], -1).reshape(ne, nc, 3)/np.maximum(n, 1)[..., None]
    for e in range(ne):
        w = np.repeat(n[e], 3).astype(float) if False else np.tile(n[e][:, None], (1, 3)).reshape(-1).astype(float)
        if (n[e] > 0).sum() < 60: continue
        A = modes*np.sqrt(w)[:, None]; b = m[e].reshape(-1)*np.sqrt(w)
        amps[h, e] = np.linalg.lstsq(A, b, rcond=None)[0]
ok = np.isfinite(amps).all((0, 2))
aA, aB = amps[0][ok], amps[1][ok]; a = (aA + aB)/2
sig_var = np.array([np.cov(aA[:, k], aB[:, k])[0, 1] for k in range(8)])
print('exposures', ok.sum(), 'noise-free variance of mode amplitudes', np.round(sig_var, 6), 'raw var', np.round(a.var(0), 6))
# state features (as model.py)
lat = np.radians(19.8253); H = np.radians(st['ha']); d = np.radians(st['dec0'])
gx = np.cos(lat)*np.sin(H); gy = np.sin(lat)*np.cos(d) - np.cos(lat)*np.sin(d)*np.cos(H); gz = np.sin(lat)*np.sin(d) + np.cos(lat)*np.cos(d)*np.cos(H)
mjd = st['mjd']; night = np.floor(mjd - 10/24 + 0.5).astype(int)
first = {}
for n_, m_ in zip(night, mjd): first[n_] = min(first.get(n_, 1e9), m_)
hrs = np.array([(m_ - first[n_])*24 for n_, m_ in zip(night, mjd)])
temp = np.where(np.isfinite(st['temp']), st['temp'], np.nanmean(st['temp'])); hum = np.where(np.isfinite(st['hum']), st['hum'], np.nanmean(st['hum']))
sem = np.floor(((mjd - 51544.5)/365.25 + 2000)*2).astype(int); sem -= sem.min(); D = np.eye(sem.max() + 1)[sem]
def stdz(c): c = np.asarray(c, float); return (c - c.mean(0))/c.std(0)
sets = {'gravity': stdz(np.stack([gx, gy, gz, gz**2], 1)), 'thermal': stdz(np.stack([temp, hum, hrs], 1)), 'epoch': D,
        'gravity+thermal': stdz(np.stack([gx, gy, gz, gz**2, temp, hum, hrs], 1))}
sets['state (all)'] = np.concatenate([sets['gravity+thermal'], D], 1)
night_ids = np.unique(night, return_inverse=True)[1]
sets['night (one offset per night)'] = np.eye(night_ids.max() + 1)[night_ids]
fw = st['fwhm']; dimm = st['dimm']
out = {'sig_var': sig_var, 'amps': amps, 'ok': ok}
f = fold[ok]
for nm, Z in sets.items():
    Z = Z[ok]; Z1 = np.concatenate([Z, np.ones((len(Z), 1))], 1); r2 = []
    for k in range(8):
        pred = np.zeros(len(f))
        for t in (0, 1):
            tr, te = f != t, f == t
            # fit target: mean of halves; ridge
            AtA = Z1[tr].T @ Z1[tr] + 1e-3*np.eye(Z1.shape[1])*len(Z1[tr])/100
            c = np.linalg.solve(AtA, Z1[tr].T @ a[tr, k]); pred[te] = Z1[te] @ c
        # explained noise-free variance: cov(pred, aA) + cov(pred, aB) - var(pred), over noise-free variance
        r2.append((np.cov(pred, aA[:, k])[0, 1] + np.cov(pred, aB[:, k])[0, 1] - pred.var())/sig_var[k])
    out['r2_' + nm] = np.array(r2)
    print('%-28s R2 (noise-free, cross-validated) modes 1-8:' % nm, np.round(r2, 2), flush=True)
for nm, v in (('FWHM', fw), ('DIMM', dimm)):
    vv = v[ok]; m = np.isfinite(vv)
    print('corr of mode amplitudes with', nm, np.round([np.corrcoef(vv[m], a[m, k])[0, 1] for k in range(8)], 2))
# night-to-night vs within-night: fraction of noise-free variance that is a per-night offset (no cross-validation: upper bound)
np.savez('out/modecoef.npz', night=night, hrs=hrs, mjd=mjd, **out)
