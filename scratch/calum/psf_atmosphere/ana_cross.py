"""Persistence of the focal-plane PSF field between exposures of one night, against elapsed time and pointing change,
and the anisotropy of the part that does not persist (the fresh, per-exposure part) against the projected wind.
Persistence for a set of exposure pairs: P = sum cross / sqrt(sum auto_e * sum auto_f), pair sums from coh.py over
focal-plane separations 0.5-15 arcmin (xi+ for e, xi_tt for t). Fresh anisotropy of exposure e with its successor f:
quadrupole of (auto_e - cross_ef), orientation compared with the wind on the focal plane; null = wind shuffled within night.
  python ana_cross.py -> out/ana_cross.npz
"""
import numpy as np
C = np.load('out/coh.npz'); M = np.load('out/expmeta.npz')
Q = list(C['Q']); iq = {q: i for i, q in enumerate(Q)}; RC = C['RC']; band = (RC >= 0.5) & (RC < 15)
mjd = M['MJD_OBS']; night = M['night']; alt = M['alt']; az = M['az']; ra0, dec0 = M['ra0'], M['dec0']
out = {}
def sums(W, q): return (W[..., iq[q], :][..., band]).sum(-1)
rng = np.random.default_rng(5)
for L in ('L0', 'LK', 'px'):
    Wa = C['w_' + L]
    for comp, q in (('e', 'xip'), ('t', 'xtt')):
        X, A1, A2, DT, DP, DAZ = [], [], [], [], [], []
        for lab in ('1', '2', '3-5', '6-20'):
            pl = C['pairs_' + lab]; Wc = C['a_%s_%s' % (lab, L)]
            if len(pl) == 0: continue
            # normalise by pair counts so cross and auto are per-pair means in the same band
            xc = sums(Wc, q)/np.maximum(sums(Wc, 'n'), 1)
            ae = sums(Wa[pl[:, 0]], q)/np.maximum(sums(Wa[pl[:, 0]], 'n'), 1); af = sums(Wa[pl[:, 1]], q)/np.maximum(sums(Wa[pl[:, 1]], 'n'), 1)
            X.append(xc); A1.append(ae); A2.append(af); DT.append(abs(mjd[pl[:, 1]] - mjd[pl[:, 0]])*1440)
            c1 = np.radians(dec0[pl[:, 0]]); c2 = np.radians(dec0[pl[:, 1]])
            DP.append(np.degrees(np.arccos(np.clip(np.sin(c1)*np.sin(c2) + np.cos(c1)*np.cos(c2)*np.cos(np.radians(ra0[pl[:, 1]] - ra0[pl[:, 0]])), -1, 1))))
            DAZ.append(abs(alt[pl[:, 1]] - alt[pl[:, 0]]))
        X, A1, A2, DT, DP, DAZ = map(np.concatenate, (X, A1, A2, DT, DP, DAZ))
        def pers(m):
            if m.sum() < 30: return np.nan, np.nan
            v = X[m].sum()/np.sqrt(A1[m].sum()*A2[m].sum())
            bs = [X[m][b].sum()/np.sqrt(A1[m][b].sum()*A2[m][b].sum()) for b in rng.integers(0, m.sum(), (200, m.sum()))]
            return v, np.std(bs)
        tb = [0, 4, 8, 15, 30, 60, 120, 600]
        res_t = [pers((DT >= tb[i]) & (DT < tb[i+1])) for i in range(len(tb) - 1)]
        same = DP < 0.2   # same field (dithers): pointing moved < 0.2 deg
        print('%-3s %s persistence by elapsed time [min] %s:' % (L, comp, tb), ' '.join('%.2f+-%.2f' % r for r in res_t))
        print('      same field (<0.2 deg) %.2f+-%.2f (n=%d) | moved >1 deg %.2f+-%.2f (n=%d) | within 4-15 min: same %.2f+-%.2f, moved>1 %.2f+-%.2f' % (
            *pers(same), same.sum(), *pers(DP > 1), (DP > 1).sum(), *pers(same & (DT > 4) & (DT < 15)), *pers((DP > 1) & (DT > 4) & (DT < 15))))
        out['pers_t_%s_%s' % (L, comp)] = np.array(res_t); out['tb'] = np.array(tb)
        out['pairs_%s_%s' % (L, comp)] = np.stack([X, A1, A2, DT, DP, DAZ], 1)
# fresh anisotropy against wind, lag-1 pairs, level L0 and LK
pw, pz = M['phi_wind'], M['phi_zen']; ws = M['WINDSPED']
def shuffle_within(x, idx):
    y = x.copy()
    for nt in np.unique(night[idx]):
        k = idx[night[idx] == nt]; y[k] = x[rng.permutation(k)]
    return y
for L in ('L0', 'LK'):
    pl = C['pairs_1']; Wc = C['a_1_' + L]; Wa = C['w_' + L][pl[:, 0]]
    n_a, n_c = sums(Wa, 'n'), sums(Wc, 'n')
    A2f = (sums(Wa, 'xip_c')/n_a - sums(Wc, 'xip_c')/n_c) + 1j*(sums(Wa, 'xip_s')/n_a - sums(Wc, 'xip_s')/n_c)
    A2a = sums(Wa, 'xip_c')/n_a + 1j*sums(Wa, 'xip_s')/n_a
    e = pl[:, 0]
    for lab, A2 in (('fresh', A2f), ('total', A2a)):
        for sl, m in (('all', np.isfinite(pw[e])), ('wind>20', np.isfinite(pw[e]) & (ws[e] > 20))):
            ph = 0.5*np.angle(A2[m]); w = np.abs(A2[m]); ee = e[m]
            al = lambda ref: (w*np.cos(2*(ph - ref[ee]))).sum()/w.sum()
            nul = np.array([al(shuffle_within(pw, np.unique(ee))) for _ in range(200)])
            nz = np.array([al(shuffle_within(pz, np.unique(ee))) for _ in range(200)])
            print('%s %-5s anisotropy [%s n=%d]: vs wind %.3f (shuffle %.3f+-%.3f) | vs zenith %.3f (shuffle %.3f+-%.3f)' % (
                L, lab, sl, m.sum(), al(pw), nul.mean(), nul.std(), al(pz), nz.mean(), nz.std()))
            out['ani_%s_%s_%s' % (L, lab, sl)] = np.array([al(pw), nul.mean(), nul.std(), al(pz), nz.mean(), nz.std()])
np.savez('out/ana_cross.npz', **out)
