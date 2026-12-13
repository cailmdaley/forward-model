"""Size budget per exposure: delivered FWHM^2 against the Maunakea seeing monitor.

DIMM gives the whole-atmosphere seeing on a 7 m tower beside CFHT; MASS the free atmosphere above ~0.5 km.
Both at 500 nm and zenith: scaled to MegaCam r (MP9602, ~640 nm) by lambda^-0.2 and to the exposure's airmass by X^0.6.
Fits FWHM^2 = a s_FA^2 + b s_GL^2 + c, with s_GL^2 = s_DIMM^{5/3}... (turbulence adds as s^{5/3}; we also try s^2),
robustly (Huber, via IRLS). The intercept c is the part of FWHM^2 the atmosphere outside the dome does not explain:
optics, focus, dome seeing, guiding, charge diffusion and pixel. Also: residual against elevation, temperature, time.
  python size_budget.py -> out/size_budget.json"""
import json, numpy as np
st = np.load('out/exp_state.npz')
f2 = st['fwhm']**2; X = 1/np.sin(np.radians(st['elev']))
k = (500/640)**0.2*X**0.6
dimm, mass = st['dimm']*k, st['mass']*k
ok = np.isfinite(f2) & np.isfinite(dimm) & np.isfinite(mass) & (dimm > 0.2) & (mass > 0.05) & (dimm < 2.5)
print('exposures with both monitors', ok.sum(), 'of', len(f2))
gl53 = np.clip(dimm**(5/3) - mass**(5/3), 0, None)**(3/5)
out = {'n': int(ok.sum()), 'fwhm_median': float(np.nanmedian(st['fwhm'])), 'dimm_r_median': float(np.median(dimm[ok])),
       'mass_r_median': float(np.median(mass[ok])), 'gl_r_median': float(np.median(gl53[ok]))}
def huber(A, y, c=1.5):
    w = np.ones(len(y))
    for _ in range(30):
        b = np.linalg.lstsq(A*np.sqrt(w)[:, None], y*np.sqrt(w), rcond=None)[0]
        r = y - A @ b; s = 1.4826*np.median(abs(r)); w = np.minimum(1, c*s/np.maximum(abs(r), 1e-12))
    # bootstrap by night
    return b, r, s
night = np.floor(st['mjd'] - 10/24 + 0.5).astype(int)
def boot(A, y, nb=200):
    nights = np.unique(night[ok]); rng = np.random.default_rng(1); bs = []
    idx_by = {n_: np.where(night[ok] == n_)[0] for n_ in nights}
    for _ in range(nb):
        pick = np.concatenate([idx_by[n_] for n_ in rng.choice(nights, len(nights))])
        bs.append(huber(A[pick], y[pick])[0])
    return np.std(bs, 0)
y = f2[ok]
for name, cols in (('dimm', [dimm[ok]**2]), ('mass+gl', [mass[ok]**2, gl53[ok]**2])):
    A = np.stack(cols + [np.ones(ok.sum())], 1)
    b, r, s = huber(A, y); e = boot(A, y)
    pred_atm = A[:, :-1] @ b[:-1]
    out[name] = {'coef': b.tolist(), 'err': e.tolist(), 'robust_rms': float(s),
                 'inst_frac_of_fwhm2_median': float(np.median(b[-1]/y)),
                 'inst_fwhm_arcsec': float(np.sqrt(max(b[-1], 0)))}
    print(name, 'coef', np.round(b, 4), '+-', np.round(e, 4), 'robust rms', round(s, 4), 'instrument FWHM', out[name]['inst_fwhm_arcsec'],
          'median instrument share of FWHM^2', out[name]['inst_frac_of_fwhm2_median'])
    # residual trends
    for v in ('elev', 'temp', 'hum'):
        vv = st[v][ok]; m = np.isfinite(vv)
        out[name]['corr_resid_'+v] = float(np.corrcoef(vv[m], r[m])[0, 1])
    yr = (st['mjd'][ok] - 51544.5)/365.25 + 2000
    out[name]['resid_by_year'] = {int(t): float(np.median(r[np.floor(yr) == t])) for t in np.unique(np.floor(yr))}
    print('  residual corr with elev/temp/hum', [round(out[name]['corr_resid_'+v], 3) for v in ('elev', 'temp', 'hum')], 'by year', {k_: round(v_, 3) for k_, v_ in out[name]['resid_by_year'].items()})
# binned relation for the figure
bins = np.quantile(dimm[ok], np.linspace(0, 1, 16))
ib = np.digitize(dimm[ok], bins[1:-1])
out['binned'] = {'dimm': [float(np.median(dimm[ok][ib == i])) for i in range(15)], 'fwhm': [float(np.median(st['fwhm'][ok][ib == i])) for i in range(15)],
                 'fwhm16': [float(np.percentile(st['fwhm'][ok][ib == i], 16)) for i in range(15)], 'fwhm84': [float(np.percentile(st['fwhm'][ok][ib == i], 84)) for i in range(15)],
                 'mass': [float(np.median(mass[ok][ib == i])) for i in range(15)]}
json.dump(out, open('out/size_budget.json', 'w'), indent=1)
