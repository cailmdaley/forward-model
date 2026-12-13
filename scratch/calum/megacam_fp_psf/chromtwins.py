"""Fixed and random parts of the PSF's colour dependence, scored against truth in the GalSim twins.

A PSF built from stars is wrong at galaxy colours (idealised-megacam-psf-simulation/chromatic-psf-bias-at-galaxy-colours):
too small, and too round along the zenith, by a constant per exposure. A colour slope learned per exposure from ~2,400
noisy stars removes the mean but leaves a per-exposure scatter. Here the slope's physics is learned across the survey
(fixed part) and each exposure's deviation from it is shrunk by its survey variance (random part).

Per exposure, on the training stars' noisy moments Y = (g1, g2, T) in the sky frame, with a per-CCD quadratic in position
(the simulation's poly_noisy, score.py) plus a term linear in the SED slope beta about the stars' mean, k (beta - b0):
  none     no colour term
  free     k fitted per exposure (the simulation's poly_col)
  pooled   k from the survey law fitted on the other night-fold: size k_T = a_T T_mean; shape along the zenith
           k_z = a_z + b_z tan^2 z, across it 0, rotated by the exposure's zenith direction
  hier     k ridge-fitted per exposure with prior mean = pooled and prior variance = the noise-free survey scatter of
           (free - pooled) on the other fold (cross-covariance of two disjoint star halves)
Scored at the galaxy points, model at each galaxy's own beta minus g_true: per-exposure mean residual along/across the
zenith and in dT/T (the part that is a constant per exposure and sets the large-scale floor), its survey mean, and the
mean over exposures of the squared per-exposure mean <dg>^2. Errors: delete-one-exposure jackknife.

  python chromtwins.py SIMDIR OUT.npz      (SIMDIR: /scratch/cmurray/psfideal/v2 or v3c_dcr)
"""
import sys, glob, ast, numpy as np
sys.path.insert(0, '/project/6001537/cmurray/psf_ideal_sims')
from score import fit_predict

simdir, outf = sys.argv[1], sys.argv[2]
E = []
for f in sorted(glob.glob(f'{simdir}/sim-*.npz')):
    z = np.load(f, allow_pickle=True); meta = eval(z['meta'].item(), {'nan': np.nan, 'np': np, '__builtins__': {}})   # as score.py: some metas hold nan
    s = z['s_noisy'].astype(float); ok = z['s_train'] & np.isfinite(s[:, :3]).all(1) & (s[:, 3] == 0) & (s[:, 2] > 0)
    g = z['g_true'].astype(float); okg = np.isfinite(g[:, :3]).all(1)
    zd = z['zdir']; phi = np.arctan2(zd[1], zd[0])
    E.append(dict(name=f, X=meta['airmass'], tz2=meta['airmass']**2 - 1, night=meta['night'], c2=np.cos(2*phi), s2=np.sin(2*phi),
                  su=z['s_u'][ok], sv=z['s_v'][ok], sc=z['s_ccd'][ok], sb=z['s_beta'][ok], Y=s[ok, :3],
                  half=np.random.default_rng(len(E)).integers(0, 2, ok.sum()),
                  gu=z['g_u'][okg], gv=z['g_v'][okg], gc=z['g_ccd'][okg], gb=z['g_beta'][okg], G=g[okg, :3]))
ne = len(E); print(ne, 'exposures; stars/exp %.0f, galaxies/exp %.0f' % (np.mean([len(e['Y']) for e in E]), np.mean([len(e['G']) for e in E])), flush=True)
nights = np.unique([str(e['night']) for e in E]); nf = {n: i % 2 for i, n in enumerate(np.random.default_rng(3).permutation(nights))}
fold = np.array([nf[str(e['night'])] for e in E])

def zrot(e, kz, kx):
    """shear slope along/across the zenith -> (k_g1, k_g2) in the sky frame."""
    return kz*e['c2'] - kx*e['s2'], kz*e['s2'] + kx*e['c2']

def fit_k(e, sel, prior=None):
    """per-CCD quadratic + linear-in-beta term, alternating 3 passes; prior = (mean k(3), var k(3)) gives a ridge on k."""
    u, v, c, b, Y = e['su'][sel], e['sv'][sel], e['sc'][sel], e['sb'][sel], e['Y'][sel]; b0 = e['sb'].mean(); k = np.zeros(3) if prior is None else prior[0].copy()
    for _ in range(4):
        r = Y - fit_predict(u, v, c, Y - np.outer(b - b0, k), u, v, c); x = b - b0
        if prior is None: k = (x @ r)/(x @ x)
        else:
            w = 1/np.var(r - np.outer(x, k), 0)          # per-star noise of each component
            k = (w*(x @ r) + prior[0]/prior[1])/(w*(x @ x) + 1/prior[1])
    return k

def predict(e, k):
    b0 = e['sb'].mean(); Y = e['Y'] - np.outer(e['sb'] - b0, k)
    return fit_predict(e['su'], e['sv'], e['sc'], Y, e['gu'], e['gv'], e['gc']) + np.outer(e['gb'] - b0, k)

# free slopes on all training stars and on two halves (for the noise-free scatter)
for e in E:
    e['k_free'] = fit_k(e, np.ones(len(e['Y']), bool))
    e['k_h'] = [fit_k(e, e['half'] == h) for h in (0, 1)]
    e['Tm'] = e['Y'][:, 2].mean()
def law(F):
    """survey law from fold F's free slopes: size slope as a fraction of T; zenith shear a + b tan^2 z; across 0."""
    I = np.where(fold == F)[0]
    aT = np.mean([E[i]['k_free'][2]/E[i]['Tm'] for i in I])
    kz = np.array([E[i]['k_free'][0]*E[i]['c2'] + E[i]['k_free'][1]*E[i]['s2'] for i in I]); A = np.c_[np.ones(len(I)), [E[i]['tz2'] for i in I]]
    az, bz = np.linalg.lstsq(A, kz, rcond=None)[0]
    pooled = lambda e: np.array([*zrot(e, az + bz*e['tz2'], 0.0), aT*e['Tm']])
    d0 = np.array([E[i]['k_h'][0] - pooled(E[i]) for i in I]); d1 = np.array([E[i]['k_h'][1] - pooled(E[i]) for i in I])
    tau2 = np.array([max(np.cov(d0[:, j], d1[:, j])[0, 1], 1e-12) for j in range(3)])
    return pooled, tau2, (aT, az, bz)
laws = {F: law(F) for F in (0, 1)}
for F in (0, 1): print('fold %d law: size slope %.4f of T per unit beta; zenith shear slope %.2e + %.2e tan^2 z; prior sd %s' % (F, *laws[F][2], np.array2string(np.sqrt(laws[F][1]), precision=2)), flush=True)

models = ('none', 'free', 'pooled', 'hier')
R = {m: [] for m in models}
for i, e in enumerate(E):
    pooled, tau2, _ = laws[1 - fold[i]]; kp = pooled(e)
    ks = {'none': np.zeros(3), 'free': e['k_free'], 'pooled': kp, 'hier': fit_k(e, np.ones(len(e['Y']), bool), (kp, tau2))}
    for m in models:
        d = predict(e, ks[m]) - e['G']; dz = d[:, 0]*e['c2'] + d[:, 1]*e['s2']; dx = -d[:, 0]*e['s2'] + d[:, 1]*e['c2']
        R[m].append([dz.mean(), dx.mean(), (d[:, 2]/e['G'][:, 2]).mean(), d[:, 0].mean(), d[:, 1].mean(), np.sqrt(np.mean(d[:, 0]**2 + d[:, 1]**2))])
R = {m: np.array(v) for m, v in R.items()}
def jk(f, A):
    full = f(A); j = np.array([f(np.delete(A, i, 0)) for i in range(len(A))]); return full, np.sqrt((len(A) - 1)*np.mean((j - j.mean(0))**2, 0))
out = {}
print('%-7s %-22s %-22s %-22s %-24s %-12s' % ('model', 'mean dg along zenith', 'mean dg across', 'mean dT/T', '<|<dg>_exp|^2> (floor)', 'scatter dg_z'))
for m in models:
    A = R[m]; (mz, ez), (mx, ex), (mt, et) = jk(lambda a: a[:, 0].mean(), A), jk(lambda a: a[:, 1].mean(), A), jk(lambda a: a[:, 2].mean(), A)
    P, eP = jk(lambda a: np.mean(a[:, 3]**2 + a[:, 4]**2), A)
    out[m] = dict(mz=(mz, ez), mx=(mx, ex), mt=(mt, et), P=(P, eP), sz=A[:, 0].std(), rms=A[:, 5].mean())
    print('%-7s %+.2e ± %.1e      %+.2e ± %.1e      %+.2e ± %.1e      %.2e ± %.1e          %.2e' % (m, mz, ez, mx, ex, mt, et, P, eP, A[:, 0].std()))
np.savez(outf, R=np.array([R[m] for m in models]), models=np.array(models), fold=fold, laws=np.array([laws[F][2] for F in (0, 1)]),
         tau2=np.array([laws[F][1] for F in (0, 1)]), names=np.array([e['name'] for e in E]))
