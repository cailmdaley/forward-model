"""Per-exposure telescope state and per-exposure x focal-plane-cell moment matrices.

Per star: star moments s = q + p (e1, e2; HSM, sky frame) and T_star = T_psf / (1 - dT); PSFEx model p, T_psf at
the star; residuals q, dT. Cells: CCD x 2 x 4 (layout.py). Per exposure: median FWHM (Gaussian-equivalent from
median T_star), MJD at mid-exposure, elevation, ambient temperature, humidity (CADC), hour angle and declination of
the pointing, DIMM and MASS seeing (500 nm, zenith) as the median within +-10 min of mid-exposure (else NaN).
  python cells.py   -> out/exp_state.npz, out/cells.npz"""
import numpy as np, csv
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
fp = np.load('out/fp.npz')
names = z['names']; exp = z['exp']; cell = fp['cell'].astype(int)
ne = len(names); ncell = cell.max() + 1
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
s1, s2, sT = q1 + p1, q2 + p2, Tp/(1 - dT)
print('T_psf percentiles', np.percentile(Tp, [1, 50, 99]), 'dT', np.percentile(dT, [1, 50, 99]), flush=True)

# exposure state
rows = {r['observationID']: r for r in csv.DictReader(open('meta/cadc_meta.csv'))}
g = lambda k: np.array([float(rows[n][k]) if n in rows and rows[n][k] not in ('', None) else np.nan for n in names])
mjd0, texp, elev, temp, hum = g('time_bounds_lower'), g('time_exposure'), g('environment_elevation'), g('environment_ambientTemp'), g('environment_humidity')
band = np.array([rows[n]['energy_bandpassName'] if n in rows else '' for n in names])
mjd = mjd0 + texp/2/86400
ra0, dec0 = fp['ra0'], fp['dec0']
# local sidereal time at CFHT (longitude -155.4681 deg)
d = mjd - 51544.5
gmst = (280.46061837 + 360.98564736629*d) % 360
lst = (gmst - 155.4681) % 360
ha = ((lst - ra0 + 180) % 360) - 180   # degrees, + west
lat = np.radians(19.8253)
alt_calc = np.degrees(np.arcsin(np.sin(lat)*np.sin(np.radians(dec0)) + np.cos(lat)*np.cos(np.radians(dec0))*np.cos(np.radians(ha))))
print('elevation CADC - computed: median %.3f, 99%% |diff| %.3f' % (np.nanmedian(elev - alt_calc), np.nanpercentile(abs(elev - alt_calc), 99)), flush=True)
med = lambda v: np.bincount(exp, v, ne)/np.maximum(np.bincount(exp, None, ne), 1)
nst = np.bincount(exp, None, ne)
Tmed = np.array([np.nan]*ne)
order = np.argsort(exp, kind='stable'); bounds = np.searchsorted(exp[order], np.arange(ne + 1))
for e in range(ne):
    seg = sT[order[bounds[e]:bounds[e+1]]]
    if len(seg): Tmed[e] = np.median(seg)
fwhm = 2.3548*np.sqrt(Tmed/2)
m = np.load('meta/mkwc.npz')
def match(t, s):
    o = np.argsort(t); t, s = t[o], s[o]; out = np.full(ne, np.nan)
    lo = np.searchsorted(t, mjd - 10/1440); hi = np.searchsorted(t, mjd + 10/1440)
    for e in range(ne):
        if hi[e] > lo[e]: out[e] = np.median(s[lo[e]:hi[e]])
    return out
dimm, mass = match(m['t_dimm'], m['s_dimm']), match(m['t_mass'], m['s_mass'])
print('exposures', ne, 'bands', dict(zip(*np.unique(band, return_counts=True))), 'with DIMM', np.isfinite(dimm).sum(), 'with MASS', np.isfinite(mass).sum(), flush=True)
np.savez('out/exp_state.npz', names=names, mjd=mjd, texp=texp, elev=elev, temp=temp, hum=hum, ha=ha, dec0=dec0, ra0=ra0,
         fwhm=fwhm, Tmed=Tmed, nstar=nst, dimm=dimm, mass=mass, band=band)

# cell matrices
key = exp.astype(np.int64)*ncell + cell
n = np.bincount(key, None, ne*ncell).reshape(ne, ncell)
mats = {}
for nm, v in (('s1', s1), ('s2', s2), ('sT', sT), ('p1', p1), ('p2', p2), ('Tp', Tp), ('q1', q1), ('q2', q2), ('dT', dT)):
    mats[nm] = (np.bincount(key, v, ne*ncell).reshape(ne, ncell)/np.maximum(n, 1)).astype(np.float32)
# cell centres in the focal plane
cu = np.bincount(cell, fp['u'], ncell)/np.maximum(np.bincount(cell, None, ncell), 1)
cv = np.bincount(cell, fp['v'], ncell)/np.maximum(np.bincount(cell, None, ncell), 1)
np.savez('out/cells.npz', n=n.astype(np.int16), cu=cu, cv=cv, **mats)
print('cells', ncell, 'mean stars per cell per exposure', n.mean(), 'empty fraction', (n == 0).mean())
