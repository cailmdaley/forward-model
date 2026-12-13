"""Copied from unions_shear_systematics/starsel/gaia_fetch.py; EXPDIR points at the g2c25 field.
Gaia DR3 sources around each test exposure (cone of 0.85 deg about the pointing; MegaCam's field is ~1 deg
square), from ESA's TAP service. Run on the login node (compute nodes have no network); one small query per
exposure.  Writes gaia.npz: one concatenated table with the exposure id per row.

  python gaia_fetch.py exposures.csv gaia.npz
"""
import os, sys, io, csv, time, urllib.request, urllib.parse
import numpy as np
from astropy.io import fits

COLS = ("source_id, ra, dec, phot_g_mean_mag, bp_rp, phot_bp_mean_mag, phot_rp_mean_mag, parallax, parallax_error, pmra, "
        "pmra_error, pmdec, pmdec_error, ruwe, astrometric_excess_noise, astrometric_excess_noise_sig, "
        "phot_bp_rp_excess_factor, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude, astrometric_params_solved, "
        "duplicated_source, classprob_dsc_combmod_star, classprob_dsc_combmod_galaxy, classprob_dsc_combmod_quasar, "
        "in_qso_candidates, in_galaxy_candidates, non_single_star")
URL = "https://gea.esac.esa.int/tap-server/tap/sync"
EXPDIR = os.environ.get("EXPDIR", "/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/exposures")   # default g2c25 (read only)


def tap(adql, tries=5):
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode()
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, data=data), timeout=600) as r:
                return r.read().decode()
        except Exception as e:
            print("retry", k, e, flush=True); time.sleep(20 * (k + 1))
    raise RuntimeError(adql)


exps = [r["exp"] for r in csv.DictReader(open(sys.argv[1]))]
names = [c.strip() for c in COLS.split(",")]
rows, eid, cen = [], [], []
for n, E in enumerate(exps):
    h = fits.getheader(f"{EXPDIR}/{E}p.fits.fz", 0)
    ra, dec = float(h["RA_DEG"]), float(h["DEC_DEG"])
    txt = tap(f"SELECT {COLS} FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.85))")
    a = np.genfromtxt(io.StringIO(txt), delimiter=",", names=True, dtype=None, encoding=None)
    a = np.atleast_1d(a)
    rows.append(a); eid.append(np.full(len(a), int(E))); cen.append((int(E), ra, dec))
    print(n, E, ra, dec, len(a), flush=True)
out = {}
for nm in names:
    col = np.concatenate([np.asarray(a[nm]) for a in rows])
    if col.dtype.kind in "US":     # booleans come back as 'True'/'False' or 'true'/'false'
        col = np.char.lower(col.astype(str)) == "true"
    out[nm] = col
out["exp"] = np.concatenate(eid)
out["centres"] = np.array(cen)
np.savez(sys.argv[2], **out)
