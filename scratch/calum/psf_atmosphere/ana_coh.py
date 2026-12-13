"""Read coh.py's pair sums and summarise: stacked correlation functions per field level, per-exposure coherence
(amplitude, half-width, anisotropy), anisotropy against the projected wind with a within-night shuffle null, the
variance budget by scale, and persistence across exposures by lag.
  python ana_coh.py [out/coh.npz] -> out/ana_coh.npz, prints a summary
"""
import sys, numpy as np
fn = sys.argv[1] if len(sys.argv) > 1 else 'out/coh.npz'
C = np.load(fn); M = np.load('out/expmeta.npz')
RB, RC = C['RB'], C['RC']; Q = list(C['Q']); NR = len(RC); LEV = ['raw', 'st', 'L0', 'LK', 'px']
cnt = C['cnt']; use = cnt >= 30; ne = len(cnt)
iq = {q: i for i, q in enumerate(Q)}
def xi(W, q, w=None):
    w = np.ones(len(W)) if w is None else w
    n = (W[:, iq['n']]*w[:, None]).sum(0); return (W[:, iq[q]]*w[:, None]).sum(0)/np.maximum(n, 1)
out = {}
print('exposures used', use.sum(), 'of', ne)
print('mode eigenvalue fractions', np.round(C['mode_ev'][:6], 3))
print('\nstacked xi+ [1e-5] and xi_tt [1e-5] by level; r [arcmin]:', np.round(RC, 2))
for L in LEV:
    W = C['w_' + L][use]
    out['xip_' + L] = xi(W, 'xip'); out['xtt_' + L] = xi(W, 'xtt'); out['xim_' + L] = xi(W, 'xim')
    print('%-4s xi+ ' % L, ' '.join('%6.2f' % v for v in out['xip_' + L]*1e5))
    print('%-4s xitt' % L, ' '.join('%6.2f' % v for v in out['xtt_' + L]*1e5))
# one-point variances and means (component-summed for e)
for L in LEV:
    P = C['p_' + L][use]
    out['var_' + L] = np.array([P[:, 0, 1].mean() + P[:, 1, 1].mean(), P[:, 2, 1].mean()])
    out['meansq_' + L] = np.array([(P[:, 0, 0]**2 + P[:, 1, 0]**2).mean(), (P[:, 2, 0]**2).mean()])
    print('%-4s one-point var e %.3e  t %.3e ; <mean^2> e %.3e t %.3e' % ((L,) + tuple(out['var_' + L]) + tuple(out['meansq_' + L])))
# star measurement noise from the PSFEx residual variance against S/N: var = a + b/snr^2
sv, sm = C['snr_var'], C['snr_med']
for j, nm in enumerate(('e1', 'e2', 't')):
    A = np.stack([np.ones(6), 1/sm**2], 1); a, b = np.linalg.lstsq(A, sv[:, j], rcond=None)[0]
    print('noise model %s: var = %.2e + %.1f/snr^2 (snr bins %s)' % (nm, a, b, np.round(sm).astype(int).tolist()))
out['snr_var'] = sv; out['snr_med'] = sm

# per-exposure summaries on level LK (e) and L0 (t)
def pex(L, q):
    W = C['w_' + L]; n = W[:, iq['n']]; return W[:, iq[q]]/np.maximum(n, 1), n
xp, n = pex('LK', 'xip'); xc, _ = pex('LK', 'xip_c'); xs, _ = pex('LK', 'xip_s')
def band(a, n, lo, hi):
    m = (RC >= lo) & (RC < hi); return (a[:, m]*n[:, m]).sum(1)/np.maximum(n[:, m].sum(1), 1)
amp1 = band(xp, n, 0.5, 2); amp10 = band(xp, n, 5, 15); amp30 = band(xp, n, 20, 50)
A2 = band(xc, n, 0.5, 10) + 1j*band(xs, n, 0.5, 10)
ani = A2/np.maximum(band(xp, n, 0.5, 10), 1e-12); phi_xi = 0.5*np.angle(A2)
out.update(amp1=amp1, amp10=amp10, amp30=amp30, A2=A2, phi_xi=phi_xi, ani=ani)
# anisotropy against wind and zenith directions, weighted by |A2|; null by shuffling within nights
night = M['night']; pw, pz = M['phi_wind'], M['phi_zen']; ws = M['WINDSPED']
def align(phi_ref, sel):
    w = np.abs(A2[sel]); return (w*np.cos(2*(phi_xi[sel] - phi_ref[sel]))).sum()/w.sum()
rng = np.random.default_rng(1)
def shuffle_within(x, sel):
    y = x.copy(); idx = np.where(sel)[0]
    for nt in np.unique(night[idx]):
        k = idx[night[idx] == nt]; y[k] = x[rng.permutation(k)]
    return y
for lab, sel in (('all', use & np.isfinite(pw)), ('wind>10', use & np.isfinite(pw) & (ws > 10)), ('wind>20', use & np.isfinite(pw) & (ws > 20))):
    if sel.sum() < 20: continue
    obs = align(pw, sel); nul = np.array([align(shuffle_within(pw, sel), sel) for _ in range(200)])
    obz = align(pz, sel); nuz = np.array([align(shuffle_within(pz, sel), sel) for _ in range(200)])
    print('anisotropy vs wind [%s, n=%d]: <cos2(phi_xi-phi_wind)> = %.3f; within-night shuffle %.3f +- %.3f | vs zenith %.3f; shuffle %.3f +- %.3f'
          % (lab, sel.sum(), obs, nul.mean(), nul.std(), obz, nuz.mean(), nuz.std()))
    out['align_' + lab] = np.array([obs, nul.mean(), nul.std(), obz, nuz.mean(), nuz.std()])
# the exposure-mean PSF ellipticity (whole-field term: guiding, wind shake, refraction) on level st
em = C['p_st'][:, :2, 0]; emag = np.hypot(*em.T); phi_em = 0.5*np.arctan2(em[:, 1], em[:, 0]); out.update(emean=em)
def align_e(phi_ref, sel):
    w = emag[sel]; return (w*np.cos(2*(phi_em[sel] - phi_ref[sel]))).sum()/w.sum()
for lab, sel in (('all', use & np.isfinite(pw)), ('wind>20', use & np.isfinite(pw) & (ws > 20))):
    o = align_e(pw, sel); nl = np.array([align_e(shuffle_within(pw, sel), sel) for _ in range(200)])
    oz = align_e(pz, sel); nz = np.array([align_e(shuffle_within(pz, sel), sel) for _ in range(200)])
    print('exposure-mean e orientation [%s n=%d]: vs wind %.3f (shuffle %.3f +- %.3f); vs zenith %.3f (shuffle %.3f +- %.3f)' % (lab, sel.sum(), o, nl.mean(), nl.std(), oz, nz.mean(), nz.std()))
    out['emean_align_' + lab] = np.array([o, nl.mean(), nl.std(), oz, nz.mean(), nz.std()])
# relation to conditions
def spear(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m])); return np.corrcoef(ra, rb)[0, 1], m.sum()
cond = dict(T_med=M['T_med'], dimm=M['dimm'], mass=M['mass'], gl=M['gl'], wind=ws, airmass=M['AIRMASS'], exptime=M['EXPTIME'],
            hrs=M['hrs'], inv_vT=1/np.maximum(ws, 0.5)/M['EXPTIME'], focus=M['TELFOCUS'])
print('\nSpearman with conditions (LK, e):')
for k, c in cond.items():
    r1, m1 = spear(amp1[use], c[use]); r10, _ = spear(amp10[use], c[use]); ra, _ = spear(np.abs(ani[use]), c[use])
    re_, _ = spear(emag[use], c[use])
    print('  %-8s n=%5d  amp(0.5-2) %+.2f  amp(5-15) %+.2f  |anisotropy| %+.2f  |mean e| %+.2f' % (k, m1, r1, r10, ra, re_))
# variance budget by scale on level st (static removed, exposure mean kept), e summed over components
for L in ('st', 'LK', 'px'):
    v1 = out['var_' + L][0] if L != 'st' else out['var_st'][0] + out['meansq_st'][0]
    x = out['xip_' + L]; f = lambda r: np.interp(np.log(r), np.log(RC), x)
    x0 = x[0]
    parts = dict(noise_subspacing=v1 - x0, below5=x0 - f(5), r5_30=f(5) - f(30), above30=f(30))
    print('budget %-3s e (total %.2e):' % (L, v1), {k: '%.0f%%' % (100*v/v1) for k, v in parts.items()})
    out['budget_' + L] = np.array([v1] + list(parts.values()))
# across exposures
print('\nacross exposures, cross xi+ / auto xi+ by lag (focal-plane separation bins 0.5-2, 5-15, 20-50 arcmin):')
for L in LEV:
    for lab in ('1', '2', '3-5', '6-20', 'night'):
        k = 'a_%s_%s' % (lab, L)
        if k not in C.files or len(C[k]) == 0: continue
        Wc = C[k]; xc_ = Wc[:, iq['xip']].sum(0)/np.maximum(Wc[:, iq['n']].sum(0), 1); tc_ = Wc[:, iq['xtt']].sum(0)/np.maximum(Wc[:, iq['n']].sum(0), 1)
        out['cross_%s_%s' % (lab, L)] = xc_; out['crosst_%s_%s' % (lab, L)] = tc_
        bb = lambda a, lo, hi: a[(RC >= lo) & (RC < hi)].mean()
        print('  %-4s lag %-5s n=%4d dt %6.1f min | e: %s | t: %s' % (L, lab, len(Wc), np.median(C['dt_' + lab]),
              ' '.join('%5.2f' % (bb(xc_, lo, hi)/bb(out['xip_' + L], lo, hi)) for lo, hi in ((0.5, 2), (5, 15), (20, 50))),
              ' '.join('%5.2f' % (bb(tc_, lo, hi)/bb(out['xtt_' + L], lo, hi)) for lo, hi in ((0.5, 2), (5, 15), (20, 50)))))
np.savez(fn.replace('coh', 'ana_coh'), RC=RC, use=use, **{k: v for k, v in out.items()})
