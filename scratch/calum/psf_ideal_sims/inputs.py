"""Realistic inputs for the idealised MegaCam r-band PSF simulation, each with its source.

Every number here is either measured on UNIONS by the sibling threads, taken from a cited paper, or marked ASSUMED.
The per-exposure inputs come from the 140 exposures refitted by psf-star-selection-from-des-y6 (fit5), so each
simulated exposure has a real twin: same stars (positions, magnitudes, S/N, colours, PSFEx train/test flags), same
exposure time, airmass, pointing and weather, and the delivered size of its real stars.
"""
import csv, glob, os, functools, numpy as np

FIT5 = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))
HDR = '/project/6001537/cmurray/megacam_fp_psf/meta/cadc_headers.csv'
MKWC = '/project/6001537/cmurray/megacam_fp_psf/meta/mkwc.npz'
POPS = '/project/6001537/cmurray/colour_psf/pops.npz'

# --- site and telescope -------------------------------------------------------------------------------------------
LAT = 19.8253                       # CFHT latitude [deg]
DIAM = 3.58                         # primary [m]; CFHT MegaPrime specs page
OBSC = 0.38                         # prime-focus unit: two 67.5 cm-radius circles (specs page) -> ~1.35 m / 3.58 m
NSTRUT, STRUT = 4, 0.05             # four 5 cm vanes (specs page)
PIX = 0.187                         # MegaCam pixel [arcsec]; sibling layout.py measures 0.1870 centre .. 0.1831 edge
BAND = (566.0, 714.0)               # MegaCam r (new) 50% edges [nm], specs page; top-hat ASSUMED
LAM0 = 640.0                        # reference wavelength [nm]
DIFF_SIGMA = 0.04                   # charge diffusion Gaussian sigma [arcsec] (~3 um); ASSUMED, not measured
BF_MAX = 0.01                       # brighter-fatter: +1% in T for the brightest PSF stars (megacam-psf thread, bf*.py)

# --- atmosphere ---------------------------------------------------------------------------------------------------
# Free atmosphere: median Cn^2 dh [m^(1/3)] per MASS layer at Maunakea 13N, Els et al. 2009 PASP 121, 527
# (arXiv:0904.1865, table 3); altitudes above the site [km]. The ground layer (their '0 km', 2.41e-13) is taken per
# exposure from the MKAM DIMM minus MASS instead.
FREE_H = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
FREE_J = np.array([5.11e-15, 2.46e-15, 8.98e-16, 1.72e-14, 6.21e-15, 2.03e-14])
# Ground layer vertical structure: 'first few tens of metres' (Chun et al. 2009, MNRAS 394, 1121; qualitative).
# Split ASSUMED: 60% at 25 m, 40% at 200 m. Sensitivity is a knob (GL_H, GL_W).
GL_H = np.array([0.025, 0.200]); GL_W = np.array([0.6, 0.4])
L0 = 25.5                           # outer scale [m], median, Ono et al. 2017 MNRAS 465, 4931 (arXiv:1610.05049)
KCRIT = 0.2                         # GalSim second-kick split (default); convergence to be checked
DOME_SPEED = 1.0                    # dome/mirror layer drift [m/s]; ASSUMED


def bufton(h_asl_km):
    """Wind speed [m/s] vs altitude above sea level, Bufton 1973 (Appl. Opt. 12, 1785) model; ASSUMED for Maunakea."""
    return 5.0 + 30.0 * np.exp(-((h_asl_km - 9.4) / 4.8) ** 2)


def J_of_seeing(fwhm_500):
    """Integrated Cn^2 [m^(1/3)] for a Kolmogorov seeing FWHM [arcsec] at 500 nm, zenith."""
    r0 = 0.98 * 500e-9 / np.radians(fwhm_500 / 3600)
    k = 2 * np.pi / 500e-9
    return r0 ** (-5 / 3) / (0.423 * k ** 2)


def r0_of_J(J):
    k = 2 * np.pi / 500e-9
    return (0.423 * k ** 2 * J) ** (-3 / 5)


# --- optics (waves at LAM0, Noll Zernikes; field radius normalised to 1 at 0.6 deg) ---------------------------------
# ASSUMED starting values, to be calibrated against the measured static map (6% of T rms) and the tilt-against-focus
# modes (45/13/7% of exposure-to-exposure variance) of megacam-psf-atmosphere-vs-telescope.
OPT = dict(
    defocus_curv=0.10,              # field curvature: z4 += c r^2
    astig_const=(0.04, 0.04),       # (z5, z6) constant
    astig_field=0.25,               # third-order astigmatism: (z5, z6) += a (2xy, x^2 - y^2)
    coma_field=0.12,                # third-order coma: (z7, z8) += b (y, x)
    night_piston=0.15,              # per-night defocus offset rms
    night_tilt=0.25,                # per-night focal-plane tilt rms at the field edge (z4 += tx x + ty y)
)
FIELD_R = 0.6 * 3600                # arcsec


OPTFIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'optfit.npz')


@functools.lru_cache(1)
def optfit():
    """The optics fitted to the real stars (optfit.py), or None to use the ASSUMED OPT values."""
    if os.environ.get('OPTICS', 'fit') != 'fit' or not os.path.exists(OPTFIT):
        return None
    z = np.load(OPTFIT)
    ct = z['ccd_T'] if 'ccd_T' in z.files else np.zeros(len(z['ccd_defocus']))
    return dict(glob=z['glob'], nights=z['nights'], night_state=z['night_state'], ccdz=z['ccd_defocus'],
                ccdT=ct - ct.min())             # isotropic per-CCD blur must be >= 0; the dome layer absorbs the shift


def zernikes(u, v, night, ccd=None):
    """Noll aberrations [waves] at focal-plane position (u, v) [arcsec] for a night's (piston, tx, ty)."""
    x, y = u / FIELD_R, v / FIELD_R
    p, tx, ty = night
    z = np.zeros(12)
    F = optfit()
    if F is not None:
        cu, a5, a6, af, cf, ar = F['glob']
        z[4] = p + tx * x + ty * y + cu * (x * x + y * y) + (F['ccdz'][ccd] if ccd is not None else 0.0)
        z[5] = a5 + af * 2 * x * y + ar * (x * x - y * y)
        z[6] = a6 + af * (x * x - y * y) - ar * 2 * x * y
        z[7] = cf * y; z[8] = cf * x
        return z
    z[4] = p + tx * x + ty * y + OPT['defocus_curv'] * (x * x + y * y)
    z[5] = OPT['astig_const'][0] + OPT['astig_field'] * 2 * x * y
    z[6] = OPT['astig_const'][1] + OPT['astig_field'] * (x * x - y * y)
    z[7] = OPT['coma_field'] * y
    z[8] = OPT['coma_field'] * x
    return z


def ccd_T(ccd):
    """Extra isotropic T [arcsec^2] of a CCD (fitted; e.g. charge diffusion or thickness), 0 without a fit."""
    F = optfit()
    return float(F['ccdT'][ccd]) if F is not None and ccd is not None else 0.0


def night_state(night_id):
    F = optfit()
    if F is not None and night_id in F['nights']:
        return tuple(F['night_state'][int(np.flatnonzero(F['nights'] == night_id)[0])])
    rng = np.random.default_rng(int(night_id) * 7919 + 3)
    return (rng.normal(0, OPT['night_piston']), rng.normal(0, OPT['night_tilt']), rng.normal(0, OPT['night_tilt']))


# --- per-exposure inputs ------------------------------------------------------------------------------------------
@functools.lru_cache(1)
def headers():
    out = {}
    for r in csv.DictReader(open(HDR)):
        out[int(r['EXPNUM'])] = r
    return out


def enu_basis(alt, az):
    """Line of sight s and the sky-plane unit vectors toward west and north, in local (E, N, Up)."""
    a, A, phi = np.radians(alt), np.radians(az), np.radians(LAT)
    s = np.array([np.cos(a) * np.sin(A), np.cos(a) * np.cos(A), np.sin(a)])
    pole = np.array([0.0, np.cos(phi), np.sin(phi)])
    eN = pole - (pole @ s) * s; eN /= np.linalg.norm(eN)
    eE = np.cross(eN, s)        # increasing RA (checked: due south at the meridian -> +E)
    return s, -eE, eN


def project(vec_enu, alt, az):
    """A horizontal (or any) ENU vector projected on the sky plane, as (west, north) components."""
    _, eW, eN = enu_basis(alt, az)
    return float(vec_enu @ eW), float(vec_enu @ eN)


def seeing_at(t, which, mk):
    tt, ss = mk['t_' + which], mk['s_' + which]
    m = np.abs(tt - t) < 10 / 1440
    return float(np.median(ss[m])) if m.any() else np.nan


def gnomonic(ra, dec, ra0, dec0):
    """(west, north) offsets [arcsec]."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / c
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return -np.degrees(x) * 3600, np.degrees(y) * 3600


SPEC = os.environ.get('SPEC', 'real')    # 'real': measured spectra and throughput (stage 2); 'powerlaw': stage 1


def sed_beta_from_gi(gi):
    """Power-law f_lambda ~ lambda^beta matching an AB g-i colour (g 475 nm, i 770 nm): g-i = 2.5 (beta+2) log10(770/475),
    so redder objects have larger beta. Within r only the slope matters; stellar absorption features are ignored (ASSUMED).
    The v2 run (array 29905298, /scratch/cmurray/psfideal/v2) used the inverted sign, -2 - (g-i)/..., which reverses every
    colour-dependent PSF effect; its inputs.py is kept at /scratch/cmurray/psfideal/inputs_v2_backup.py."""
    return -2.0 + np.asarray(gi) / (2.5 * np.log10(770 / 475))


def exposure(f, ngal=3000, seed=0):
    """Everything the simulation needs for one fit5 exposure."""
    z = np.load(f)
    expnum = int(os.path.basename(f)[4:-4])
    h = headers()[expnum]
    rng = np.random.default_rng(expnum + seed)
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    sb = z['all_sel_box'][meas]
    s = z['star']
    ok = np.isfinite(s).all(1) & (s[:, 2] > 0) & (z['c_SNR_WIN'] > 0)
    ra, dec = z['c_XWIN_WORLD'], z['c_YWIN_WORLD']
    ra0, dec0 = np.median(ra[ok]), np.median(dec[ok])
    u, v = gnomonic(ra, dec, ra0, dec0)
    # colours: Gaia BP-RP -> g-i via a linear map (ASSUMED g-i ~ 1.5 (BP-RP) - 0.4), else draw from the star population
    pop = np.load(POPS)
    gi = 1.5 * z['c_bp_rp'] - 0.4
    bad = ~np.isfinite(gi)
    gi[bad] = rng.choice(pop['star_gi'], bad.sum())
    # galaxy points: uniform in each CCD's star footprint, mapped to (u, v) by a linear fit to the stars
    A = np.column_stack([z['xfp'][ok], z['yfp'][ok], np.ones(ok.sum())])
    cu = np.linalg.lstsq(A, u[ok], rcond=None)[0]; cv = np.linalg.lstsq(A, v[ok], rcond=None)[0]
    ccd = z['c_ccd']
    gx, gy, gc = [], [], []
    ccds = np.unique(ccd[ok]); per = ngal // len(ccds) + 1
    for c in ccds:
        m = ok & (ccd == c)
        x0, x1 = np.percentile(z['xfp'][m], [1, 99]); y0, y1 = np.percentile(z['yfp'][m], [1, 99])
        gx.append(rng.uniform(x0, x1, per)); gy.append(rng.uniform(y0, y1, per)); gc.append(np.full(per, c))
    gx, gy, gc = map(np.concatenate, (gx, gy, gc))
    gu = cu[0] * gx + cu[1] * gy + cu[2]; gv = cv[0] * gx + cv[1] * gy + cv[2]
    e = pop['gal_gi_edges']; p = pop['gal_gi_hist'] / pop['gal_gi_hist'].sum()
    ggi = rng.choice(0.5 * (e[1:] + e[:-1]), len(gu), p=p)
    # spectra. SPEC=real (stage 2): each star takes the Pickles dwarf matching its measured Gaia BP-RP, each galaxy
    # point a redshifted CWW template with the drawn g-i (spectra.py); 'beta' is then only the observable colour
    # (the SED's synthetic g-i) for colour-aware PSF models. SPEC=powerlaw is stage 1. A separate generator keeps
    # positions and screens identical between the two.
    if SPEC == 'real':
        import spectra as SP
        rng2 = np.random.default_rng(expnum + seed + 7919)
        bprp = np.array(z['c_bp_rp'], float); nb = ~np.isfinite(bprp)
        bprp[nb] = rng2.choice(bprp[~nb & ok], nb.sum())
        s_sp = SP.star_index(bprp); g_sp = SP.gal_index(ggi, rng2)
        s_beta, g_beta = sed_beta_from_gi(SP.GI[s_sp]), sed_beta_from_gi(SP.GI[g_sp])
    else:
        s_beta, g_beta = sed_beta_from_gi(gi), sed_beta_from_gi(ggi); s_sp, g_sp = s_beta, g_beta
    # conditions
    mk = np.load(MKWC)
    t = float(h['MJD-OBS']) + float(h['EXPTIME']) / 2 / 86400
    X = float(h['AIRMASS']); alt, az = float(h['TELALT']), float(h['DOMEAZ'])
    dimm, mass = seeing_at(t, 'dimm', mk), seeing_at(t, 'mass', mk)
    T_real = float(np.median(s[ok & sb & ~z['c_test'], 2]))
    return dict(expnum=expnum, night=int(np.floor(float(h['MJD-OBS']) - 10 / 24)), exptime=float(h['EXPTIME']),
                airmass=X, alt=alt, az=az, wind=0.5144 * max(float(h['WINDSPED']), 0.0),   # knots (ASSUMED unit)
                winddir=float(h['WINDDIR']), temp=float(h['TEMPERAT']), pressure=float(h['PRESSURE']),
                dimm=dimm, mass=mass, T_real=T_real,
                star=dict(u=u[ok], v=v[ok], ccd=ccd[ok], mag=z['c_MAG_AUTO'][ok], snr=z['c_SNR_WIN'][ok],
                          beta=s_beta[ok], sp=s_sp[ok], train=(sb & ~z['c_test'])[ok], test=z['c_test'][ok],
                          selbox=sb[ok], real=s[ok, :3], psfex=z['box_pha'][ok, :3]),
                gal=dict(u=gu, v=gv, ccd=gc, beta=g_beta, sp=g_sp))
