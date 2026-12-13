"""The colour x zenith term on real stars: fixed survey law plus shrunk per-exposure deviation, on top of PSFEx.

fit5's 140 exposures (variant box_<cen|pha>, a hashed fifth of stars held out of every PSFEx fit). Per star, the residual
star - PSFEx in the sky frame, projected along (z) and across (x) the exposure's zenith (geometry as
psf_atmosphere/dcr.py: per-CCD WCS Jacobian from fp.npz, phi_zen from psf_atmosphere/out/expmeta.npz, read only), and
dT/T. Colour x = Gaia BP-RP, clean single stars with 0 < x < 3.5.

Colour slope k = (k_z, k_x, k_T) per exposure from the TRAINING stars' residuals with CCD means removed (PSFEx already
holds each CCD's mean colour), then models as chromtwins.py: none / free / pooled (law from the other night-fold:
k_z = a + b tan^2 z, k_x = 0, k_T = const) / hier (free shrunk toward pooled, prior = noise-free survey scatter).
v2 (9 Dec): the survey law (fixed part) is learned on the other fold's held-out stars, because PSFEx's training stars
under-report the colour slope by ~20% (it fits them); the per-exposure part is the training-star slope scaled up by that
factor f and shrunk toward the law. tan^2 z from the telescope altitude.
Corrected residual at a held-out star: d - k (x - xbar_train,ccd).
Scores on held-out stars (c_test & box selection & colour): per exposure the residual slope against colour left after
the correction, and blue - mean: mean corrected residual of held-out stars bluer than BP-RP 1.0 minus the mean of all
held-out stars (blue stars sit closest to the galaxies' colours). Reported: survey mean (bias) with exposure jackknife,
and noise-free power <b_A b_B> between two halves of the held-out stars.

  python realcolour.py <cen|pha> -> out/realcolour_<ren>.npz
"""
import sys, glob, numpy as np
REN = sys.argv[1]
M = np.load('/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz'); pos = {n: i for i, n in enumerate(M['names'])}
fp = np.load('out/fp.npz'); J = fp['coef'][:, :, 1:]; U_, s_, Vt = np.linalg.svd(J); J = U_ @ Vt
def sky(cc, g1, g2):
    m = np.zeros((len(g1), 2, 2)); m[:, 0, 0] = 1 + g1; m[:, 1, 1] = 1 - g1; m[:, 0, 1] = m[:, 1, 0] = g2
    mp = np.einsum('nij,njk,nlk->nil', J[cc], m, J[cc]); tr = mp[:, 0, 0] + mp[:, 1, 1]
    return (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
E = []
for f in sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz')):
    z = np.load(f); name = f.split('-')[-1][:-4]; i = pos.get(name)
    if i is None: continue
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    s, m, x, cc = z['star'], z[f'box_{REN}'], z['c_bp_rp'], z['c_ccd'].astype(int)
    ok = np.isfinite(s).all(1) & np.isfinite(m).all(1) & (s[:, 2] > 0) & (m[:, 2] > 0) & np.isfinite(x) & z['c_g_clean'] & (x > 0) & (x < 3.5)
    tr = ok & z['all_sel_box'][meas] & ~z['c_test']; te = ok & z['all_sel_box'][meas] & z['c_test']
    if tr.sum() < 200 or te.sum() < 40: continue
    su1, su2 = sky(cc[ok], s[ok, 0], s[ok, 1]); mu1, mu2 = sky(cc[ok], m[ok, 0], m[ok, 1]); pz = M['phi_zen'][i]
    d1, d2 = su1 - mu1, su2 - mu2
    D = np.c_[d1*np.cos(2*pz) + d2*np.sin(2*pz), -d1*np.sin(2*pz) + d2*np.cos(2*pz), (s[ok, 2] - m[ok, 2])/s[ok, 2]]
    tz2 = 1/np.tan(np.radians(M['alt'][i]))**2      # tan^2 z from the telescope altitude: AIRMASS is missing for 38 of the 140
    E.append(dict(D=D, x=x[ok], cc=cc[ok], tr=tr[ok], te=te[ok], h=(z['c_hb'][ok] // 5) % 2, half=np.random.default_rng(len(E)).integers(0, 2, ok.sum()),
                  tz2=tz2, night=M['night'][i]))
ne = len(E); print(ne, 'exposures; colour-ok training %.0f, held-out %.0f per exposure' % (np.mean([e['tr'].sum() for e in E]), np.mean([e['te'].sum() for e in E])), flush=True)
nights = np.unique([e['night'] for e in E]); nf = {n: j % 2 for j, n in enumerate(np.random.default_rng(3).permutation(nights))}
fold = np.array([nf[e['night']] for e in E])

def ccdmean_x(e, sel):
    n = np.maximum(np.bincount(e['cc'][sel], minlength=40), 1); return np.bincount(e['cc'][sel], e['x'][sel], 40)/n
def fit_k(e, sel, prior=None):
    xc = e['x'][sel] - ccdmean_x(e, sel)[e['cc'][sel]]; Dm = np.stack([np.bincount(e['cc'][sel], e['D'][sel, j], 40) for j in range(3)], 1)/np.maximum(np.bincount(e['cc'][sel], minlength=40), 1)[:, None]
    Dc = e['D'][sel] - Dm[e['cc'][sel]]; k = (xc @ Dc)/(xc @ xc)
    if prior is None: return k
    w = 1/np.var(Dc - np.outer(xc, k), 0); return (w*(xc @ Dc) + prior[0]/prior[1])/(w*(xc @ xc) + 1/prior[1])
for e in E:
    e['k_free'] = fit_k(e, e['tr']); e['k_h'] = [fit_k(e, e['tr'] & (e['half'] == hh)) for hh in (0, 1)]; e['k_res'] = fit_k(e, e['te'])
def law(F):
    """From fold F's held-out stars (stand-ins for production's reserve stars, which PSFEx never fitted): the survey law
    k_z = a + b tan^2 z, k_x = c, k_T = aT; and the factor f by which PSFEx's own training stars under-report each slope."""
    I = np.where(fold == F)[0]; Kr = np.array([E[i]['k_res'] for i in I]); Kt = np.array([E[i]['k_free'] for i in I])
    A = np.c_[np.ones(len(I)), [E[i]['tz2'] for i in I]]; a, b = np.linalg.lstsq(A, Kr[:, 0], rcond=None)[0]; c = Kr[:, 1].mean(); aT = Kr[:, 2].mean()
    f = Kr.mean(0)/Kt.mean(0)
    pooled = lambda e: np.array([a + b*e['tz2'], c, aT])
    d0 = np.array([f*E[i]['k_h'][0] - pooled(E[i]) for i in I]); d1 = np.array([f*E[i]['k_h'][1] - pooled(E[i]) for i in I])
    tau2 = np.array([max(np.cov(d0[:, j], d1[:, j])[0, 1], 1e-14) for j in range(3)]); return pooled, tau2, (a, b, c, aT), f
laws = {F: law(F) for F in (0, 1)}
for F in (0, 1): print('fold %d law (from held-out stars): dg_z/d(BP-RP) = %+.2e %+.2e tan^2 z, dg_x %+.2e, dT/T %+.4f per mag; training under-report f = %s; prior sd %s' % (
    F, *laws[F][2], np.array2string(laws[F][3], precision=2), np.array2string(np.sqrt(laws[F][1]), formatter={'float': lambda v: '%.1e' % v})), flush=True)

models = ('none', 'free', 'free x f', 'pooled', 'hier'); S = {m: [] for m in models}
for i, e in enumerate(E):
    pooled, tau2, _, f = laws[1 - fold[i]]; kp = pooled(e)
    # hier: training-star slope de-attenuated by f, shrunk toward the pooled law (ridge in the de-attenuated units)
    kh = f*fit_k(e, e['tr'], (kp/f, tau2/f**2))
    ks = {'none': np.zeros(3), 'free': e['k_free'], 'free x f': f*e['k_free'], 'pooled': kp, 'hier': kh}
    xbar = ccdmean_x(e, e['tr'])[e['cc']]
    for mname in models:
        Dc = e['D'] - np.outer(e['x'] - xbar, ks[mname]); te = e['te']
        xs = e['x'][te] - e['x'][te].mean(); slope = (xs @ (Dc[te] - Dc[te].mean(0)))/(xs @ xs)
        bm = []
        for hh in (0, 1):
            t = te & (e['h'] == hh); b = t & (e['x'] < 1.0)
            bm.append(Dc[b].mean(0) - Dc[t].mean(0) if b.sum() >= 5 else np.full(3, np.nan))
        S[mname].append(np.r_[slope, bm[0], bm[1]])
S = {m: np.array(v) for m, v in S.items()}
def jk(f, A):
    full = f(A); j = np.array([f(np.delete(A, i, 0)) for i in range(len(A))]); return full, np.sqrt((len(A) - 1)*np.mean((j - j.mean(0))**2, 0))
print('held-out stars, after each colour model (z = along zenith, x = across, T = dT/T):')
out = {}
for mname in models:
    A = S[mname]; ok = np.isfinite(A).all(1); A = A[ok]
    sl, esl = jk(lambda a: a[:, :3].mean(0), A)
    bias, eb = jk(lambda a: (a[:, 3:6] + a[:, 6:9]).mean(0)/2, A)
    pw, ep = jk(lambda a: (a[:, 3:6]*a[:, 6:9]).mean(0), A)
    out[mname] = np.array([sl, esl, bias, eb, pw, ep])
    print('%-8s residual slope per mag z %+.1e±%.1e x %+.1e±%.1e T %+.1e±%.1e | blue-minus-mean z %+.1e±%.1e T %+.1e±%.1e | power z %.1e±%.1e T %.1e±%.1e' % (
        mname, sl[0], esl[0], sl[1], esl[1], sl[2], esl[2], bias[0], eb[0], bias[2], eb[2], pw[0], ep[0], pw[2], ep[2]), flush=True)
np.savez('out/realcolour_%s.npz' % REN, models=np.array(models), **out, laws=np.array([laws[F][2] for F in (0, 1)]), tau2=np.array([laws[F][1] for F in (0, 1)]))
