"""Measured inputs for the spectral part of the light path (stage 2: no power laws, no top-hat).

Throughput: SVO CFHT/MegaCam.r, the 2015 r filter (MP9602) times mirror, optics, CCD and 1.25 airmasses of atmosphere
  (inputs_data/svo_MegaCam.r.dat; reference: MegaPipe filter page).
Stars: Pickles (1998) dwarfs O5V-M6V (inputs_data/pickles/, STScI CDBS), chosen by synthetic Gaia BP-RP (Vega)
  through the Gaia DR3 passbands (SVO GAIA/GAIA3.Gbp, Grp), so a star's measured BP-RP picks its spectrum directly.
"""
import os, numpy as np, galsim
from astropy.io import fits
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs_data')


def _tab(name):
    a = np.loadtxt(os.path.join(D, name)); return a[:, 0] / 10, a[:, 1]          # nm, throughput


RW, RT = _tab('svo_MegaCam.r.dat')
BANDPASS = galsim.Bandpass(galsim.LookupTable(RW, RT, interpolant='linear'), 'nm')
_bp, _rp = _tab('svo_GAIA3.Gbp.dat'), _tab('svo_GAIA3.Grp.dat')
_vega = np.loadtxt(os.path.join(galsim.meta_data.share_dir, 'SEDs', 'vega.txt'))     # nm, flambda


def _phot(w, f, band):
    """Photon-count integral of flambda f(w [nm]) through band (w, T)."""
    t = np.interp(w, band[0], band[1], left=0, right=0)
    return np.trapz(f * t * w, w)


def bp_rp(w, f):
    v = lambda band: _phot(_vega[:, 0], _vega[:, 1], band)
    return -2.5 * np.log10(_phot(w, f, _bp) / v(_bp)) + 2.5 * np.log10(_phot(w, f, _rp) / v(_rp))


def pickles():
    """List of (sptype, wave nm, flambda, BP-RP) for the solar-metallicity dwarfs, sorted by colour."""
    idx = fits.getdata(os.path.join(D, 'pickles', 'pickles_uk.fits'))
    out = []
    for name, sp in idx[:45]:
        sp = sp.strip()
        if sp[0] in 'wr':
            continue
        t = fits.getdata(os.path.join(D, 'pickles', name.strip() + '.fits'))
        w, f = t['WAVELENGTH'] / 10.0, t['FLUX'].astype(float)
        m = (w > 300) & (w < 1100)
        out.append((sp, w[m], f[m], bp_rp(w[m], f[m])))
    return sorted(out, key=lambda r: r[3])


def lam_eff_r(w, f):
    """Photon-weighted mean wavelength in r through the measured throughput."""
    t = np.interp(w, RW, RT, left=0, right=0)
    return np.trapz(f * t * w * w, w) / np.trapz(f * t * w, w)


def seeing_T(w, f, expo=-0.4):
    """Relative PSF size <lambda^expo> over the star's r-band photons (Kolmogorov: T ~ lambda^-0.4)."""
    t = np.interp(w, RW, RT, left=0, right=0)
    return np.trapz(f * t * w * (w / 640.0) ** expo, w) / np.trapz(f * t * w, w)


# ---- the table of spectra the sim draws from: index -> (wave nm, flambda); stars first, then galaxies ----
_SH = galsim.meta_data.share_dir
_g, _i = (np.loadtxt(os.path.join(_SH, 'bandpasses', f'LSST_{b}.dat')).T for b in 'gi')     # nm, throughput (AB colours)
_W = np.arange(300.0, 1100.5, 0.5)


def g_i(w, f):
    """AB g-i through the LSST g and i curves (the population histograms' colour)."""
    ab = lambda band: np.trapz(np.interp(_W, band[0], band[1], left=0, right=0) / _W, _W)    # flat f_nu: flambda ~ 1/w^2
    ph = lambda band: np.trapz(np.interp(_W, w, f) * np.interp(_W, band[0], band[1], left=0, right=0) * _W, _W)
    return -2.5 * np.log10(ph(_g) / ab(_g)) + 2.5 * np.log10(ph(_i) / ab(_i))


def _build():
    stars = pickles()
    tab = [(w, f) for _, w, f, _ in stars]
    sbr = np.array([c for *_, c in stars])
    gal, zs, ty = [], [], []
    for t in ('E', 'Sbc', 'Scd', 'Im'):
        a = np.loadtxt(os.path.join(_SH, 'SEDs', f'CWW_{t}_ext.sed'))
        for z in np.arange(0.0, 1.601, 0.05):
            w = a[:, 0] / 10 * (1 + z)
            gal.append((_W, np.interp(_W, w, a[:, 1]))); zs.append(z); ty.append(t)
    gi = np.array([g_i(w, f) for w, f in tab + gal])
    return tab + gal, len(tab), sbr, gi, np.array(zs), np.array(ty)


TABLE, NSTAR, STAR_BPRP, GI, GAL_Z, GAL_TYPE = _build()
# prior over galaxy redshift for a UNIONS-depth r sample, ASSUMED: n(z) ~ z^2 exp(-(z/0.45)^1.5), median ~0.6;
# the four templates equally likely. Only used to choose among templates that share an observed g-i.
GAL_PRIOR = GAL_Z ** 2 * np.exp(-(GAL_Z / 0.45) ** 1.5) + 1e-6


def star_index(bprp):
    """Pickles dwarf nearest in synthetic BP-RP to each measured BP-RP."""
    return np.abs(np.asarray(bprp)[:, None] - STAR_BPRP[None]).argmin(1)


def gal_index(gi_target, rng):
    """A (template, z) for each target g-i: among grid entries within 0.1 mag, by the prior; else the nearest."""
    ggi = GI[NSTAR:]; out = np.empty(len(gi_target), int)
    for k, c in enumerate(gi_target):
        m = np.abs(ggi - c) < 0.1
        out[k] = rng.choice(np.where(m)[0], p=GAL_PRIOR[m] / GAL_PRIOR[m].sum()) if m.any() else np.abs(ggi - c).argmin()
    return out + NSTAR


_SED = {}


def sed(idx):
    if idx not in _SED:
        w, f = TABLE[idx]; m = (w >= RW[0] - 5) & (w <= RW[-1] + 5)
        _SED[idx] = galsim.SED(galsim.LookupTable(w[m], f[m] / f[m].max(), interpolant='linear'), 'nm', 'flambda')
    return _SED[idx]


def lam_eff(idx):
    return float(lam_eff_r(*TABLE[idx]))
