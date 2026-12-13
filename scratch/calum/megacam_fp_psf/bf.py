"""Is the ordinary-seeing size offset brighter-fatter, noise bias, or neither?

Star size residual dT = (T_star - T_psfex)/T_star on the v2 reserve stars, three ways:
 (1) by magnitude in 0.25-mag bins, raw and with each exposure's mean removed (pure within-exposure flux dependence),
     split by seeing (FWHM < 0.6", 0.6-0.75", > 0.75").
 (2) Within-exposure slope of dT against flux F = 10^(-0.4 mag) and against peak flux F/T_exp. Brighter-fatter scales
     with charge per pixel, so its slope against peak flux is the same in every seeing class, and its slope against
     flux falls as 1/T. Noise bias scales with SNR instead.
 (3) A 2D split: bins of peak flux x bins of SNR. At fixed peak flux, SNR varies with sky and exposure time; at fixed
     SNR, peak flux varies. Whichever axis dT follows is the mechanism.
  python bf.py -> out/bf.npz"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); mag = z['mag'].astype(float); snr = z['snr'].astype(float)
dT, q1, q2, p1, p2 = (z[k].astype(float) for k in ('dT', 'q1', 'q2', 'p1', 'p2'))
good = np.isfinite(dT) & np.isfinite(mag) & np.isfinite(snr) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & (snr > 0)
exp, mag, snr, dT, q1, q2 = exp[good], mag[good], snr[good], dT[good], q1[good], q2[good]
del z
ne = st['fwhm'].size; fw = st['fwhm'][exp]; Tm = st['Tmed'][exp]
n_e = np.bincount(exp, None, ne)
def demean(v):
    return v - (np.bincount(exp, v, ne)/np.maximum(n_e, 1))[exp]
dTd, q1d = demean(dT), demean(q1)
F = 10**(-0.4*(mag - 20)); P = F/Tm          # flux and peak-flux proxies (relative units)
classes = (('sharp', fw < 0.6), ('mid', (fw >= 0.6) & (fw < 0.75)), ('broad', fw >= 0.75))
out = {}
mb = np.arange(15.0, 23.01, 0.25); mc = (mb[1:] + mb[:-1])/2; out['mag_c'] = mc
print('stars %d, exposures %d; mag 1/50/99 pct %.2f %.2f %.2f' % (len(dT), (n_e > 0).sum(), *np.percentile(mag, [1, 50, 99])))
for cn, c in classes:
    i = np.digitize(mag[c], mb) - 1; ok = (i >= 0) & (i < len(mc))
    n = np.bincount(i[ok], None, len(mc))
    for nm, v in (('dT', dT), ('dTd', dTd), ('q1d', q1d)):
        m = np.bincount(i[ok], v[c][ok], len(mc))/np.maximum(n, 1)
        s = np.sqrt(np.bincount(i[ok], v[c][ok]**2, len(mc))/np.maximum(n, 1) - m**2)/np.sqrt(np.maximum(n, 1))
        out[f'{nm}_{cn}'] = m; out[f'{nm}_{cn}_err'] = s
    out[f'n_{cn}'] = n
    print(f'\n[{cn}] n={c.sum()}  mag | n | dT raw | dT within-exposure (x1e-3)')
    for k in range(len(mc)):
        if n[k] > 2000:
            print('  %5.2f %8d  %+7.2f  %+7.2f ± %.2f' % (mc[k], n[k], 1e3*out[f'dT_{cn}'][k], 1e3*out[f'dTd_{cn}'][k], 1e3*out[f'dTd_{cn}_err'][k]))
# (2) pooled within-exposure slopes, with exposure-bootstrap errors
def slope(x, y, sel, nb=100):
    xd = demean_sel(x, sel); yd = demean_sel(y, sel)
    a = np.bincount(exp[sel], xd*yd, ne); b = np.bincount(exp[sel], xd*xd, ne)
    rng = np.random.default_rng(1); u = np.where(b > 0)[0]
    bs = [a[k].sum()/b[k].sum() for k in (rng.choice(u, len(u)) for _ in range(nb))]
    return a.sum()/b.sum(), np.std(bs)
def demean_sel(v, sel):
    n = np.bincount(exp[sel], None, ne); return v[sel] - (np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1))[exp[sel]]
print('\nwithin-exposure slopes of dT (stars brighter than mag 21.5 and fainter than 16.5, to stay linear and unsaturated)')
lin = (mag < 21.5) & (mag > 16.5)
for cn, c in classes:
    sF = slope(F, dT, c & lin); sP = slope(P, dT, c & lin); sS = slope(1/snr, dT, c & lin)
    out[f'slopeF_{cn}'], out[f'slopeP_{cn}'], out[f'slopeInvSNR_{cn}'] = sF, sP, sS
    print('  %-5s median T %.3f  d dT/dF %+.2e±%.1e  d dT/dP %+.2e±%.1e  d dT/d(1/SNR) %+.2e±%.1e' % (cn, np.median(Tm[c]), *sF, *sP, *sS))
# (3) peak flux x SNR, within-exposure dT, all seeing
pb = np.percentile(P, np.linspace(0, 100, 7)); sb = np.percentile(snr, np.linspace(0, 100, 7))
ip = np.clip(np.digitize(P, pb) - 1, 0, 5); js = np.clip(np.digitize(snr, sb) - 1, 0, 5)
k = ip*6 + js; n = np.bincount(k, None, 36); m = np.bincount(k, dTd, 36)/np.maximum(n, 1)
out['grid_dTd'] = m.reshape(6, 6); out['grid_n'] = n.reshape(6, 6); out['grid_pb'] = pb; out['grid_sb'] = sb
print('\nwithin-exposure dT x1e-3: rows peak-flux sextile (low->high), columns SNR sextile (low->high); blank if n<3000')
for a in range(6):
    print('  ' + ' '.join('%+6.2f' % (1e3*m[a*6 + b]) if n[a*6 + b] >= 3000 else '      ' for b in range(6)))
np.savez('out/bf.npz', **{k: np.array(v) for k, v in out.items()})
