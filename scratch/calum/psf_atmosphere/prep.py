"""Per-exposure table for the atmospheric-coherence study: pointing, weather, seeing monitor, and the wind direction
projected onto the MegaCam focal plane. One row per v2.0.0 exposure, in stars_flat order.

Wind: WINDDIR is where the wind comes from (deg east of north, CFHT weather tower). A layer moving horizontally with
the wind sweeps across the beam; its image-plane direction is the horizontal motion vector projected perpendicular to
the line of sight, then expressed as a position angle on the sky (astropy, refraction off). MegaPrime has no rotator,
so the focal plane keeps (u east, v north) and phi_wind = atan2(dv, du) of that direction, defined mod 180 deg.
  python prep.py -> out/expmeta.npz
"""
import csv, numpy as np, astropy.units as U
from astropy.coordinates import SkyCoord, AltAz, EarthLocation, ICRS
from astropy.time import Time

MF = '/project/6001537/cmurray/megacam_fp_psf/'
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
names = z['names']; ne = len(names); exp = z['exp']
Tp, dT = z['Tp'].astype(float), z['dT'].astype(float)
Ts = Tp/(1 - dT)
nstar = np.bincount(exp, minlength=ne)
T_med = np.array([np.nan]*ne)
order = np.argsort(exp, kind='stable'); b = np.searchsorted(exp[order], np.arange(ne + 1))
for e in range(ne):
    s = Ts[order[b[e]:b[e+1]]]; s = s[np.isfinite(s)]
    if len(s): T_med[e] = np.median(s)
fp = np.load(MF + 'out/fp.npz'); ra0, dec0 = fp['ra0'], fp['dec0']
mc = np.load(MF + 'out/modecoef.npz'); night = mc['night']; hrs = mc['hrs']

H = {r['EXPNUM']: r for r in csv.DictReader(open(MF + 'meta/cadc_headers.csv'))}
def col(k):
    v = np.array([float(H[n][k]) if H[n][k] not in ('', 'nan') else np.nan for n in names]); v[v < -999] = np.nan; return v
out = {k: col(k) for k in ('MJD-OBS', 'EXPTIME', 'AIRMASS', 'TELALT', 'DOMEAZ', 'TELFOCUS', 'WINDSPED', 'WINDDIR',
                            'TEMPERAT', 'RELHUMID', 'TEAMIRCO', 'WDSEEMED', 'PRESSURE')}
mjd = out['MJD-OBS']

loc = EarthLocation.from_geodetic(-155.4681*U.deg, 19.8253*U.deg, 4204*U.m)
t = Time(mjd, format='mjd', scale='utc')
aa = AltAz(obstime=t, location=loc)
p = SkyCoord(ra=ra0*U.deg, dec=dec0*U.deg, frame='icrs').transform_to(aa)
alt, az = p.alt.rad, p.az.rad
P = np.stack([np.cos(alt)*np.sin(az), np.cos(alt)*np.cos(az), np.sin(alt)], 1)        # ENU unit vector
amov = np.radians(out['WINDDIR'] + 180.)
W = np.stack([np.sin(amov), np.cos(amov), 0*amov], 1)
Wp = W - (W*P).sum(1)[:, None]*P
frac = np.linalg.norm(Wp, axis=1)            # fraction of the wind that is transverse to the beam
P2 = P + 1e-3*Wp/np.maximum(frac, 1e-9)[:, None]; P2 /= np.linalg.norm(P2, axis=1)[:, None]
alt2, az2 = np.arcsin(P2[:, 2]), np.arctan2(P2[:, 0], P2[:, 1])
q = SkyCoord(alt=alt2*U.rad, az=az2*U.rad, frame=aa).transform_to(ICRS())
c0 = SkyCoord(ra=ra0*U.deg, dec=dec0*U.deg, frame='icrs')
pa = c0.position_angle(q).rad                   # east of north
phi_wind = np.arctan2(np.cos(pa), np.sin(pa))   # angle in (u=east, v=north) plane
# zenith direction on the focal plane (parallactic), for refraction / pointing confounds
Pz = P + 1e-3*(np.array([0, 0, 1.]) - P[:, 2:3]*P); Pz /= np.linalg.norm(Pz, axis=1)[:, None]
qz = SkyCoord(alt=np.arcsin(Pz[:, 2])*U.rad, az=np.arctan2(Pz[:, 0], Pz[:, 1])*U.rad, frame=aa).transform_to(ICRS())
paz = c0.position_angle(qz).rad; phi_zen = np.arctan2(np.cos(paz), np.sin(paz))
# check the astropy altitude against the header
print('alt - TELALT [deg]: median %.3f, rms %.3f' % (np.nanmedian(np.degrees(alt) - out['TELALT']), np.nanstd(np.degrees(alt) - out['TELALT'])))

mk = np.load(MF + 'meta/mkwc.npz')
def nearest(tq, ts, s, tol=10/1440):
    o = np.argsort(ts); ts, s = ts[o], s[o]; i = np.clip(np.searchsorted(ts, tq), 1, len(ts) - 1)
    j = np.where(abs(ts[i] - tq) < abs(ts[i-1] - tq), i, i - 1); v = s[j].astype(float); v[abs(ts[j] - tq) > tol] = np.nan; return v
mid = mjd + out['EXPTIME']/2/86400
dimm = nearest(mid, mk['t_dimm'], mk['s_dimm']); mass = nearest(mid, mk['t_mass'], mk['s_mass'])
gl = np.where(dimm**(5/3) > mass**(5/3), dimm**(5/3) - mass**(5/3), 0)**(3/5)   # ground-layer seeing, 500 nm zenith
gl[~(np.isfinite(dimm) & np.isfinite(mass))] = np.nan
print('matched dimm %.2f mass %.2f; median dimm %.2f mass %.2f GL %.2f' % (np.isfinite(dimm).mean(), np.isfinite(mass).mean(),
      np.nanmedian(dimm), np.nanmedian(mass), np.nanmedian(gl)))
np.savez('out/expmeta.npz', names=names, nstar=nstar, T_med=T_med, ra0=ra0, dec0=dec0, night=night, hrs=hrs,
         alt=np.degrees(alt), az=np.degrees(az), phi_wind=phi_wind, wind_frac=frac, phi_zen=phi_zen, dimm=dimm, mass=mass, gl=gl,
         **{k.replace('-', '_'): v for k, v in out.items()})
print('wrote out/expmeta.npz', ne)
