"""Maunakea seeing monitor (MKAM, between CFHT and Gemini) nightly DIMM and MASS seeing at 500 nm, zenith,
HST timestamps, for every night with a UNIONS v2.0.0 exposure. Files are named by the UT date of the morning.
Packed into one npz: t_dimm/s_dimm, t_mass/s_mass (t as MJD UTC).
  python meta/get_mkwc.py meta/cadc_meta.csv meta/mkwc.npz"""
import sys, time, urllib.request, numpy as np, datetime as dt
mjd = np.loadtxt(sys.argv[1], delimiter=',', skiprows=1, usecols=1)
# night label = UT date of the following morning: HST evening + 10 h; shift by -0.5 d so a night maps to one date then +1
ut_dates = sorted({(dt.datetime(1858, 11, 17) + dt.timedelta(days=float(m) - 10/24 + 0.5)).date() for m in mjd})
# HST = UT-10; the night's file is the UT date of local morning = local date of evening + 1
out = {k: [] for k in ('t_dimm', 's_dimm', 't_mass', 's_mass')}
def mjd_of(y, mo, d, h, mi, s):
    return (dt.datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)) - dt.datetime(1858, 11, 17)).total_seconds()/86400 + 10/24
miss = 0
for j, day in enumerate(ut_dates):
    for inst in ('dimm', 'mass'):
        u = f"http://mkwc.ifa.hawaii.edu/current/seeing/{inst}/{day:%Y%m%d}.{inst}.dat"
        try:
            txt = urllib.request.urlopen(u, timeout=60).read().decode()
        except Exception:
            miss += 1; continue
        for line in txt.splitlines():
            p = line.split()
            if len(p) < 7: continue
            try:
                out['t_'+inst].append(mjd_of(*p[:6])); out['s_'+inst].append(float(p[6]))
            except ValueError: pass
        time.sleep(0.5)
    if j % 100 == 0: print(j, len(ut_dates), day, 'missing files', miss, flush=True)
np.savez(sys.argv[2], nights=np.array([str(d) for d in ut_dates]), **{k: np.array(v) for k, v in out.items()})
print('done', len(ut_dates), 'nights', {k: len(v) for k, v in out.items()}, 'missing', miss)
