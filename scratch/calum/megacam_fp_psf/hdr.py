"""What the CFHT primary headers (meta/cadc_headers.csv) say about the PSF, from our own data only.

(1) Per-exposure PSFEx offset (dM1, dM2 = e*T residual, ordinary seeing, split halves A/B): noise-free R^2 of header groups,
    cross-validated in night-grouped folds, night-bootstrap errors.
(2) Frozen flow: does the exposure's mean PSF ellipticity (model p1, p2) or the offset line up with the wind as seen on the sky?
    Spin-2 template at the wind's position angle on the sky, PA = parallactic angle + (wind azimuth - telescope azimuth),
    both signs of the rotation tried; amplitude scaled by wind speed.
(3) Size: FWHM^2 regressed on DIMM^2 (outside seeing), mirror - air and dome - outside temperature (positive parts), wind speed.
(4) Focal-plane mode amplitudes (out/modecoef.npz, halves A/B) against focus error (TELFOCUS - model) and truss temperatures.
  python hdr.py -> out/hdr.npz"""
import numpy as np, csv
st = np.load('out/exp_state.npz'); mc = np.load('out/modecoef.npz'); names = st['names']; ne = len(names)
rows = {r['id']: r for r in csv.DictReader(open('meta/cadc_headers.csv'))}
def col(k):
    v = np.array([float(rows[n][k]) if n in rows and rows[n][k] not in ('', None) and rows[n][k].lstrip('-').replace('.', '', 1).isdigit() else np.nan for n in names])
    v[(v < -9000) | (abs(v) > 500)] = np.nan if k not in ('TELFOCUS',) else v[(v < -9000) | (abs(v) > 500)]
    return v
H = {k: col(k) for k in ('TELFOCUS', 'CALFOCUS', 'DEFOCUS', 'AIRMASS', 'TELALT', 'DOMEAZ', 'ROTANGLE', 'WINDSCR', 'TESPMIRE', 'TESPMIRW',
                         'TESPMIRS', 'TEAPMCLW', 'TEATRNGE', 'TEATRNGW', 'TESTTRSH', 'TESTTRNM', 'TESTTREM', 'TESTTRWM', 'TESTTRSL', 'TESTTRSE',
                         'TEA6FOOT', 'TEA2INCH', 'TEMPERAT', 'WINDSPED', 'WINDDIR', 'RELHUMID', 'ISUSTDVX', 'ISUSTDVY', 'TCSSEHA', 'TCSSEDEC')}
H['TELFOCUS'][H['TELFOCUS'] < -9000] = np.nan
focerr = H['TELFOCUS']/1000 - H['CALFOCUS'] - np.nan_to_num(H['DEFOCUS'])          # mm, actual minus model
tmir = np.nanmean(np.stack([H['TESPMIRE'], H['TESPMIRW'], H['TESPMIRS']]), 0)
dTmir = tmir - H['TEA6FOOT']; dTdome = H['TEA6FOOT'] - H['TEMPERAT']
truss = np.nanmean(np.stack([H[k] for k in ('TESTTRSH', 'TESTTRNM', 'TESTTREM', 'TESTTRWM', 'TESTTRSL', 'TESTTRSE')]), 0)
truss_grad = H['TESTTRSH'] - H['TESTTRSL']; ring_grad = H['TEATRNGE'] - H['TEATRNGW']
# parallactic angle from HA (deg), dec, latitude; telescope azimuth from alt/HA/dec
lat = np.radians(19.825252); ha = np.radians(st['ha']*15 if np.nanmax(abs(st['ha'])) < 13 else st['ha']); dec = np.radians(st['dec0'])
q = np.arctan2(np.sin(ha), np.tan(lat)*np.cos(dec) - np.sin(dec)*np.cos(ha))
az = np.arctan2(np.sin(ha), np.cos(ha)*np.sin(lat) - np.tan(dec)*np.cos(lat)) + np.pi      # from north through east
rel = np.radians(H['WINDDIR']) - az
dd = np.degrees(np.angle(np.exp(1j*(az - np.radians(H['DOMEAZ'])))))
print('check: computed telescope azimuth minus DOMEAZ, median |diff| %.1f deg, 90 pct %.1f' % (np.nanmedian(abs(dd)), np.nanpercentile(abs(dd), 90)), flush=True)
out = {}
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
exp = z['exp'].astype(np.int64); q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp')); del z
sT = Tp/(1 - dT); dM1 = (q1 + p1)*sT - p1*Tp; dM2 = (q2 + p2)*sT - p2*Tp
good = np.isfinite(dM1) & np.isfinite(dM2) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
h = np.random.default_rng(5).integers(0, 2, len(exp))
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
E1, E2 = em(p1, good)[0], em(p2, good)[0]
night = mc['night']; rng = np.random.default_rng(2); un = np.unique(night); fo = dict(zip(un, rng.integers(0, 5, len(un)))); fold = np.array([fo[n] for n in night])
def cvpred(F, a, m):
    F = F.copy(); F[~np.isfinite(F)] = np.nan; mu = np.nanmean(F[m], 0); sd = np.nanstd(F[m], 0); Fs = np.nan_to_num((F - mu)/np.where(sd > 0, sd, 1))
    p = np.full(ne, np.nan)
    for f in range(5):
        tr, te = m & (fold != f), m & (fold == f)
        c = np.linalg.lstsq(np.c_[np.ones(tr.sum()), Fs[tr]], a[tr], rcond=None)[0]; p[te] = np.c_[np.ones(te.sum()), Fs[te]] @ c
    return p
def r2_boot(preds, a, b, m, nb=200):
    idx = np.where(m)[0]; k = np.unique(night[idx], return_inverse=True)[1]; nk = k.max() + 1; mem = [idx[k == j] for j in range(nk)]
    def stat(ii): var = np.cov(a[ii], b[ii])[0, 1]; return [np.cov(p[ii], b[ii])[0, 1]/var for p in preds.values()]
    s0 = stat(idx); bs = np.array([stat(np.concatenate([mem[j] for j in rng.integers(0, nk, nk)])) for _ in range(nb)])
    return dict(zip(preds, zip(s0, bs.std(0))))
wind_s2 = lambda sgn: np.stack([H['WINDSPED']*np.cos(2*(q + sgn*rel)), H['WINDSPED']*np.sin(2*(q + sgn*rel))], 1)
groups = {'focus error': np.c_[focerr, abs(focerr)],
          'mirror/dome dT': np.c_[dTmir, dTdome],
          'truss T and gradients': np.c_[truss, truss_grad, ring_grad],
          'wind speed, windscreen': np.c_[H['WINDSPED'], H['WINDSCR']],
          'wind spin-2 (+)': wind_s2(1), 'wind spin-2 (-)': wind_s2(-1),
          'guiding: ISU, servo': np.c_[H['ISUSTDVX'], H['ISUSTDVY'], abs(H['TCSSEHA']), abs(H['TCSSEDEC'])],
          'PSF e': np.c_[E1, E2]}
groups['all headers'] = np.concatenate([groups[k] for k in groups if k not in ('PSF e', 'wind spin-2 (-)')], 1)
groups['all headers + PSF e'] = np.concatenate([groups['all headers'], groups['PSF e']], 1)
import sys
SKIP1 = 'skip1' in sys.argv
print('(1) per-exposure offset, ordinary seeing: noise-free R^2 (night-grouped CV, night bootstrap)')
for nm, v in (() if SKIP1 else (('dM1', dM1), ('dM2', dM2))):
    (a, na), (b, nb) = em(v, good & (h == 0)), em(v, good & (h == 1))
    m = (st['fwhm'] >= 0.6) & (na > 20) & (nb > 20)
    preds = {g: cvpred(F, a, m) for g, F in groups.items()}
    r = r2_boot(preds, a, b, m); out[f'off_{nm}'] = r
    print('  %s n=%d  ' % (nm, m.sum()) + '  '.join('%s %.3f±%.3f' % (g, *r[g]) for g in groups), flush=True)
print('(2) frozen flow: the exposure mean PSF ellipticity (all seeing) against the wind template; R^2 of (E1,E2) jointly')
mall = np.isfinite(E1) & np.isfinite(H['WINDSPED']) & np.isfinite(H['WINDDIR'])
for sgn in (1, -1):
    W = wind_s2(sgn); tot = 0; expl = 0
    for E, k in ((E1, 0), (E2, 1)):
        p = cvpred(W, E, mall); tot += np.var(E[mall]); expl += np.var(E[mall]) - np.var(E[mall] - p[mall])
    # projection: mean of e . unit wind template, by wind speed
    ang = 2*(q + sgn*rel); proj = E1*np.cos(ang) + E2*np.sin(ang)
    sb = [(0, 10), (10, 20), (20, 30), (30, 100)]
    pr = ['%d-%d kn: %+.2e±%.1e (n=%d)' % (lo, hi, np.mean(proj[mall & (H['WINDSPED'] >= lo) & (H['WINDSPED'] < hi)]),
          np.std(proj[mall & (H['WINDSPED'] >= lo) & (H['WINDSPED'] < hi)])/np.sqrt((mall & (H['WINDSPED'] >= lo) & (H['WINDSPED'] < hi)).sum()),
          (mall & (H['WINDSPED'] >= lo) & (H['WINDSPED'] < hi)).sum()) for lo, hi in sb]
    ctrl = []
    for lo, hi in sb:
        sel = np.where(mall & (H['WINDSPED'] >= lo) & (H['WINDSPED'] < hi))[0]; real = np.mean(proj[sel]); null = []
        for _ in range(200):
            wd = np.radians(H['WINDDIR'][rng.permutation(sel)]); a2 = 2*(q[sel] + sgn*(wd - az[sel]))
            null.append(np.mean(E1[sel]*np.cos(a2) + E2[sel]*np.sin(a2)))
        ctrl.append('%d-%d kn: real %+.2e, shuffled %+.2e±%.1e, excess %.1f sigma' % (lo, hi, real, np.mean(null), np.std(null), (real - np.mean(null))/np.std(null)))
    print('    control (wind direction shuffled within speed bin): ' + ' | '.join(ctrl), flush=True)
    out[f'wind_{sgn}'] = (expl/tot, pr, ctrl)
    print('  sign %+d: R^2 %.4f | mean PSF e along wind, by wind speed: %s' % (sgn, expl/tot, ' | '.join(pr)), flush=True)
print('(3) size: FWHM^2 [arcsec^2] = a DIMM^2 + c0 + c_mir max(dTmir,0) + c_dome max(dTdome,0) + c_w windspeed')
F2 = st['fwhm']**2; D2 = st['dimm']**2
m = np.isfinite(F2) & np.isfinite(D2) & np.isfinite(dTmir) & np.isfinite(dTdome) & np.isfinite(H['WINDSPED']) & (st['dimm'] > 0)
X = np.c_[D2[m], np.ones(m.sum()), np.maximum(dTmir[m], 0), np.maximum(dTdome[m], 0), H['WINDSPED'][m]]
c, *_ = np.linalg.lstsq(X, F2[m], rcond=None)
keys = np.unique(night[m], return_inverse=True)[1]; nk = keys.max() + 1; idx = np.where(m)[0]
bs = []
for _ in range(200):
    sel = np.concatenate([np.where(keys == j)[0] for j in rng.integers(0, nk, nk)]); bs.append(np.linalg.lstsq(X[sel], F2[m][sel], rcond=None)[0])
ce = np.std(bs, 0); out['size_coef'] = (c, ce)
print('  n=%d  a %.3f±%.3f  c0 %.4f±%.4f  c_mir %.4f±%.4f /K  c_dome %.4f±%.4f /K  c_wind %.5f±%.5f /kn' % (m.sum(), *np.ravel(np.c_[c, ce])))
for nmv, arr in (('mirror - air', dTmir), ('dome(6ft) - outside', dTdome)):
    print('  %s: median %+.2f K, 10/90 pct %+.2f / %+.2f K' % (nmv, np.nanmedian(arr[m]), *np.nanpercentile(arr[m], [10, 90])))
contrib = {'outside seeing': np.median(c[0]*D2[m]), 'mirror': np.median(c[2]*np.maximum(dTmir[m], 0)), 'dome': np.median(c[3]*np.maximum(dTdome[m], 0)),
           'wind': np.median(c[4]*H['WINDSPED'][m]), 'constant': c[1]}
print('  median contributions to FWHM^2 (median FWHM^2 %.3f): ' % np.median(F2[m]) + '  '.join('%s %.3f' % kv for kv in contrib.items()))
out['size_contrib'] = contrib
print('(4) focal-plane mode amplitudes vs focus error and truss temperatures: noise-free R^2 (night-grouped CV)')
A, B = mc['amps'][0], mc['amps'][1]; okm = mc['ok'].astype(bool)
for j in range(3):
    a, b = A[:, j], B[:, j]; m = okm & np.isfinite(a) & np.isfinite(b)
    preds = {'focus error': cvpred(groups['focus error'], a, m), 'truss T': cvpred(groups['truss T and gradients'], a, m),
             'mirror/dome dT': cvpred(groups['mirror/dome dT'], a, m), 'all headers': cvpred(groups['all headers'], a, m)}
    r = r2_boot(preds, a, b, m, nb=100); out[f'mode{j+1}'] = r
    print('  mode %d: ' % (j + 1) + '  '.join('%s %.3f±%.3f' % (g, *r[g]) for g in preds), flush=True)
np.savez('out/hdr.npz', **{k: np.array(v, dtype=object) for k, v in out.items()})
