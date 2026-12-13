"""Forward model of one MegaCam r-band exposure, with a known truth at every step.

  python sim.py OUTDIR NPROC IEXP [IEXP ...]        (IEXP indexes inputs.FIT5, the 140 refitted UNIONS exposures)

Light path, each step switchable through the env var OFF (comma list of: free, ground, dome, optics, dcr, diffusion, bf):
  1. atmosphere: GalSim AtmosphericScreens, frozen flow, von Karman L0 = 25.5 m, geometric photon shooting with
     GalSim's second kick for scales below k_max = KCRIT / r0. Free atmosphere = Els et al. 2009 13N profile scaled
     to the MKAM MASS reading at the exposure; ground layer = MKAM DIMM - MASS, at 25 m and 200 m; dome + mirror =
     a pupil-plane layer whose strength closes the exposure's real delivered size (median HSM T of its PSF stars).
     Line-of-sight distance and r0 scale with airmass; layer winds projected on the sky plane at the pointing.
  2. refraction: each photon gets a wavelength from its source SED x the r band and is displaced toward the zenith
     by R(lambda) - R(640 nm) (GalSim get_refraction, site pressure and temperature from the header).
  3. optics: an OpticalScreen per position with field-dependent Noll Zernikes (inputs.zernikes), per-night tilt and
     piston of the focal plane against focus.
  4. detector: charge diffusion (Gaussian), pixel (photons binned at 0.187"), brighter-fatter on star T (moment level).
Outputs per exposure, summary statistics only: HSM (g1, g2, T) in sky coordinates (u west, v north) for
  stars: truth (1e6 photons, no sky noise), noisy (sky noise at the star's real SNR_WIN), instrument-only;
  galaxy points: truth and instrument-only, at galaxy SEDs.
'Instrument-only' is the same PSF with the atmospheric screens evaluated at the field centre: it holds the optics, the
refraction and the detector at the position, so 'truth - instrument' is the atmosphere's field-dependent part.
"""
import sys, os, time, numpy as np, galsim
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inputs as I

OFF = set(filter(None, os.environ.get('OFF', '').split(',')))
NPHOT = int(float(os.environ.get('NPHOT', '1e6')))
NGAL = int(os.environ.get('NGAL', '3000'))
NSTAR_MAX = int(os.environ.get('NSTAR_MAX', '100000'))
SCREEN_SCALE = float(os.environ.get('SCREEN_SCALE', '0.5'))
KCRIT = float(os.environ.get('KCRIT', str(I.KCRIT)))
STAMP = 33
SAVE_STAMPS = os.environ.get('SAVE_STAMPS') == '1'   # also write each star's noisy stamp (stamps-EXP.npz), for image-level PSF models
# GAL_ONLY=1: draw only the galaxy points' true PSF, as images (gpsf-EXP.npz), for rendering galaxies through it. The
# screens and seeds are those of a full run, so each image is the PSF whose moments that run saved as g_true, drawn
# with GPSF_PHOT photons (more than NPHOT, so the moments differ from g_true by photon noise only; 'hsm' holds them).
GAL_ONLY = os.environ.get('GAL_ONLY') == '1'
SNR_SCALE = float(os.environ.get('SNR_SCALE', '1'))   # star S/N x this: same photons, less sky noise (noise-vs-structure test)
GPSF_PHOT = int(float(os.environ.get('GPSF_PHOT', '4e6')))
WAVE = np.linspace(I.BAND[0] - 1, I.BAND[1] + 1, 300)
BANDPASS = galsim.Bandpass(galsim.LookupTable([I.BAND[0] - 1, I.BAND[0], I.BAND[1], I.BAND[1] + 1], [0, 1, 1, 0],
                                              interpolant='linear'), 'nm')
G = {}   # per-process globals, set before the fork


if I.SPEC == 'real':      # stage 2: measured throughput and spectra; the key is an index into spectra.TABLE
    import spectra as SP
    BANDPASS = SP.BANDPASS
    sed = lambda key: SP.sed(int(key))
    lam_eff = lambda key: SP.lam_eff(int(key))
else:                     # stage 1: power law f_lambda ~ lambda^beta in a top-hat band; the key is beta
    def sed(beta):
        return galsim.SED(galsim.LookupTable(WAVE, (WAVE / 640.0) ** beta), 'nm', 'flambda')

    def lam_eff(beta):
        w = np.linspace(*I.BAND, 200); p = (w / 640.0) ** beta * w          # photons ~ f_lambda * lambda
        return float((w * p).sum() / p.sum())


class DCR(galsim.PhotonOp):
    """Shift each photon toward the zenith by R(lambda) - R(LAM0); (zW, zN) the zenith direction on the sky."""
    def __init__(self, zenith_deg, zdir, pressure_kpa, temp_k):
        self.z = zenith_deg * galsim.degrees; self.zdir = zdir; self.p = pressure_kpa; self.t = temp_k
        self.r0 = galsim.dcr.get_refraction(I.LAM0, self.z, pressure=self.p, temperature=self.t, H2O_pressure=0.1)

    def applyTo(self, photon_array, local_wcs=None, rng=None):
        r = galsim.dcr.get_refraction(photon_array.wavelength, self.z, pressure=self.p, temperature=self.t,
                                      H2O_pressure=0.1) - self.r0
        d = np.degrees(r) * 3600 / I.PIX                                    # pixels
        photon_array.x += d * self.zdir[0]; photon_array.y += d * self.zdir[1]


def layers(E, rng, J_dome):
    """[(alt_km_along_los, J_eff, vW, vN, size_m)] for the exposure; J_eff includes the airmass."""
    X, T = E['airmass'], E['exptime']
    out = []
    Jf = I.FREE_J * (I.J_of_seeing(E['mass']) / I.FREE_J.sum() if np.isfinite(E['mass']) else 1.0)
    Jdimm = I.J_of_seeing(E['dimm']) if np.isfinite(E['dimm']) else I.FREE_J.sum() + 2.41e-13
    Jg = max(Jdimm - Jf.sum(), 0.1 * Jdimm) * E.get('gl_scale', 1.0)
    Jf = Jf * E.get('atm_scale', 1.0); Jg = Jg * E.get('atm_scale', 1.0)
    toward = np.radians(E['winddir'] + 180)
    vg = E['wind'] * np.array([np.sin(toward), np.cos(toward), 0.0])
    if 'ground' not in OFF:
        for h, w in zip(I.GL_H, I.GL_W):
            out.append((h, w * Jg, *I.project(vg, E['alt'], E['az'])))
    if 'free' not in OFF:
        for h, J in zip(I.FREE_H, Jf):
            if h < 3:
                d = toward; sp = I.bufton(4.2 + h)
            else:
                d = np.radians(90 + rng.normal(0, 30)); sp = I.bufton(4.2 + h)
            out.append((h, J, *I.project(sp * np.array([np.sin(d), np.cos(d), 0.0]), E['alt'], E['az'])))
    if 'dome' not in OFF and J_dome > 0:
        d = rng.uniform(0, 2 * np.pi)
        out.append((0.0, J_dome, I.DOME_SPEED * np.cos(d), I.DOME_SPEED * np.sin(d)))
    res = []
    for h, J, vW, vN in out:
        fov = h * X * 1000 * np.radians(1.3)
        size = I.DIAM + fov + np.hypot(vW, vN) * T + 20
        size = float(min(4096, 64 * np.ceil(size / 64)))
        res.append((h * X, J * X, vW, vN, size))
    return res


def build(E, J_dome, seed, kmax=None):
    L = layers(E, np.random.default_rng(seed), J_dome)
    J = sum(l[1] for l in L)
    r0_500 = I.r0_of_J(J)
    if kmax is None:
        kmax = KCRIT / (r0_500 * (I.LAM0 / 500) ** 1.2)
    scr = [galsim.AtmosphericScreen(screen_size=s, screen_scale=SCREEN_SCALE, altitude=h, r0_500=I.r0_of_J(Jl),
                                    L0=I.L0, vx=vW, vy=vN, rng=galsim.BaseDeviate(seed + 17 * i))
           for i, (h, Jl, vW, vN, s) in enumerate(L)]
    return dict(screens=scr, r0_500=r0_500, kmax=kmax, layers=L, wrap=[l[4] >= 4096 for l in L])


_SK = {}


def second_kick(lam, r0_500, kmax):
    key = (round(lam), round(r0_500, 5), round(kmax, 5))
    if key not in _SK:
        r0 = r0_500 * (lam / 500) ** 1.2
        _SK[key] = galsim.SecondKick(lam=lam, r0=r0, diam=I.DIAM, obscuration=I.OBSC, kcrit=kmax * r0)
    return _SK[key]


def draw(u, v, beta, seed, nphot, atm_at_centre=False, ccd=None):
    """HSM (g1, g2, T [arcsec^2], flag) of the PSF at (u, v) [arcsec] for an SED slope beta; plus the image."""
    A, E = G['atm'], G['E']
    rng = galsim.BaseDeviate(seed)
    scr = list(A['screens'])
    if 'optics' not in OFF:
        z = I.zernikes(u, v, G['night'], ccd)
        scr.append(galsim.OpticalScreen(diam=I.DIAM, aberrations=z.tolist(), obscuration=I.OBSC, lam_0=I.LAM0))
    psl = galsim.PhaseScreenList(scr)
    lam = lam_eff(beta) if 'chromseeing' not in OFF else I.LAM0
    sk = second_kick(round(lam / 5) * 5, A['r0_500'], A['kmax'])
    r0_lam0 = A['r0_500'] * (I.LAM0 / 500) ** 1.2
    th = (0.0, 0.0) if atm_at_centre else (u, v)
    psf = galsim.PhaseScreenPSF(psl, lam=I.LAM0, aper=G['aper'], exptime=E['exptime'],
                                theta=(th[0] * galsim.arcsec, th[1] * galsim.arcsec),
                                second_kick=sk, kcrit=A['kmax'] * r0_lam0)
    sig2 = (0.0 if 'diffusion' in OFF else I.DIFF_SIGMA ** 2) + ('optics' not in OFF) * I.ccd_T(ccd) / 2
    obj = galsim.Convolve(psf, galsim.Gaussian(sigma=np.sqrt(sig2))) if sig2 > 0 else psf
    ops = [] if 'dcr' in OFF else [galsim.WavelengthSampler(sed(beta), BANDPASS), G['dcr']]
    ud = galsim.UniformDeviate(rng)
    im = obj.drawImage(nx=STAMP, ny=STAMP, scale=I.PIX, method='phot', n_photons=nphot, rng=rng,
                       offset=(ud() - 0.5, ud() - 0.5), photon_ops=ops)
    m = galsim.hsm.FindAdaptiveMom(im, strict=False, use_sky_coords=True)
    if m.error_message:
        return (np.nan, np.nan, np.nan, 1), im
    return (m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma ** 2, 0), im


def hsm_noisy(im, snr, seed):
    im = im.copy()
    var = im.addNoiseSNR(galsim.GaussianNoise(galsim.BaseDeviate(seed)), snr=float(snr) * SNR_SCALE, preserve_flux=True)
    if SAVE_STAMPS:
        G['last_noisy'] = (im.array.astype(np.float32), var)
    m = galsim.hsm.FindAdaptiveMom(im, strict=False, use_sky_coords=True)
    if m.error_message:
        return (np.nan, np.nan, np.nan, 1)
    return (m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma ** 2, 0)


def work(task):
    kind, i = task
    seed = G['seed'] * 1000003 + (0 if kind == 'star' else 500000) + i
    if kind == 'star':
        S = G['E']['star']
        c = int(S['ccd'][i])
        tr, im = draw(S['u'][i], S['v'][i], S['sp'][i], seed, NPHOT, ccd=c)
        no = hsm_noisy(im, S['snr'][i], seed + 7)
        ins, _ = draw(S['u'][i], S['v'][i], S['sp'][i], seed + 11, NPHOT, atm_at_centre=True, ccd=c)
        if SAVE_STAMPS:
            return kind, i, tr, no, ins, G['last_noisy']
        return kind, i, tr, no, ins
    S = G['E']['gal']
    c = int(S['ccd'][i])
    if GAL_ONLY:
        tr, im = draw(S['u'][i], S['v'][i], S['sp'][i], seed, GPSF_PHOT, ccd=c)
        return kind, i, tr, (np.nan,) * 4, (np.nan,) * 4, im.array.astype(np.float32) / im.array.sum()
    tr, _ = draw(S['u'][i], S['v'][i], S['sp'][i], seed, NPHOT, ccd=c)
    ins, _ = draw(S['u'][i], S['v'][i], S['sp'][i], seed + 11, NPHOT, atm_at_centre=True, ccd=c)
    return kind, i, tr, (np.nan,) * 4, ins


def centre_T(E, J_dome, seed, kmax, n=24):
    """Median HSM T over n of the exposure's training-star positions (what T_real is the median of)."""
    G['atm'] = build(E, J_dome, seed, kmax)
    S = E['star']; idx = np.flatnonzero(S['train'])
    idx = np.random.default_rng(seed).choice(idx, min(n, len(idx)), replace=False)
    Ts = [draw(S['u'][i], S['v'][i], S['sp'][i], seed + k, 300000, ccd=int(S['ccd'][i]))[0][2]
          for k, i in enumerate(idx)]
    return float(np.nanmedian(Ts))


def setup(iexp, seed=0):
    E = I.exposure(I.FIT5[iexp], ngal=NGAL, seed=seed)
    G['E'] = E; G['seed'] = E['expnum'] + seed
    G['night'] = I.night_state(E['night']) if 'optics' not in OFF else (0, 0, 0)
    G['aper'] = galsim.Aperture(diam=I.DIAM, obscuration=I.OBSC, nstruts=I.NSTRUT, strut_thick=I.STRUT / I.DIAM,
                                lam=I.LAM0, oversampling=0.5, pad_factor=0.5)
    s, zW, zN = I.enu_basis(E['alt'], E['az'])
    zdir = np.array([zW @ np.array([0, 0, 1.0]), zN @ np.array([0, 0, 1.0])]); zdir /= np.linalg.norm(zdir)
    G['dcr'] = DCR(90 - E['alt'], zdir, E['pressure'] / 10, E['temp'] + 273.15)
    E['zdir'] = zdir
    # close the delivered size with the dome/mirror layer (secant in log J on the field-centre T)
    t0 = time.time()
    base = build(E, 0.0, G['seed'])
    kmax = base['kmax']
    T0 = centre_T(E, 0.0, G['seed'], kmax)
    Jatm = sum(l[1] for l in base['layers']) / E['airmass']
    target = E['T_real']
    E['atm_scale'] = 1.0
    if T0 >= target:
        # the monitor (or the median profile, when the monitor has no reading) overshoots the delivered size:
        # scale the whole atmosphere down to it, no dome layer
        J_dome = 0.0; E['dimm_high'] = True
        for _ in range(4):
            E['atm_scale'] *= (target / T0) ** (5 / 6)
            T0 = centre_T(E, 0.0, G['seed'], kmax)
        Jatm = sum(l[1] for l in build(E, 0.0, G['seed'], kmax)['layers']) / E['airmass']
    elif 'dome' in OFF:
        J_dome = 0.0; E['dimm_high'] = False
    else:
        Jt = Jatm * (target / T0) ** (5 / 6)
        for _ in range(3):
            Td = centre_T(E, max(Jt - Jatm, 0.0), G['seed'], kmax)
            Jt = max(Jt * (target / Td) ** (5 / 6), Jatm)
        J_dome = max(Jt - Jatm, 0.0)
        E['dimm_high'] = False
    G['atm'] = build(E, J_dome, G['seed'], kmax)
    E['T_centre'] = centre_T(E, J_dome, G['seed'], kmax)
    E['J_dome'], E['J_atm'] = J_dome, Jatm
    print('exp %d  X %.2f  t %.0fs  dimm %.2f mass %.2f  T_real %.4f  T0(no dome) %.4f  T_sim %.4f  J_dome/J_atm %.2f'
          '  layers %d  wrap %s  setup %.0fs' % (E['expnum'], E['airmass'], E['exptime'], E['dimm'], E['mass'], target,
                                                T0, E['T_centre'], J_dome / Jatm, len(G['atm']['layers']),
                                                sum(G['atm']['wrap']), time.time() - t0), flush=True)
    return E


def run(outdir, nproc, iexp):
    t0 = time.time()
    E = setup(iexp)
    ns = 0 if GAL_ONLY else min(len(E['star']['u']), NSTAR_MAX)
    tasks = [('star', i) for i in range(ns)] + [('gal', i) for i in range(len(E['gal']['u']))]
    if GAL_ONLY:
        ng = len(E['gal']['u']); gim = np.zeros((ng, STAMP, STAMP), np.float32); gres = np.full((ng, 4), np.nan)
        with Pool(nproc) as p:
            for kind, i, tr, no, ins, a in p.imap_unordered(work, tasks, chunksize=8):
                gim[i], gres[i] = a, tr
        np.savez(os.path.join(outdir, 'gpsf-%d.npz' % E['expnum']), img=gim, hsm=gres.astype(np.float32),
                 g_u=E['gal']['u'], g_v=E['gal']['v'], g_ccd=E['gal']['ccd'], g_sp=E['gal']['sp'], zdir=E['zdir'],
                 nphot=GPSF_PHOT, off=','.join(sorted(OFF)), spec=I.SPEC)
        print('exp %d done: %d galaxy PSF images, %.0f s' % (E['expnum'], ng, time.time() - t0), flush=True)
        return
    res = {'star': np.full((ns, 3, 4), np.nan), 'gal': np.full((len(E['gal']['u']), 3, 4), np.nan)}
    stamps = np.zeros((ns, STAMP, STAMP), np.float32) if SAVE_STAMPS else None; svar = np.full(ns, np.nan)
    with Pool(nproc) as p:
        for kind, i, tr, no, ins, *st in p.imap_unordered(work, tasks, chunksize=8):
            res[kind][i] = [tr, no, ins]
            if st:
                stamps[i], svar[i] = st[0]
    S = {k: np.asarray(v)[:ns] for k, v in E['star'].items()}
    # brighter-fatter on stars (moment level): T * (1 + BF_MAX * flux / flux(brightest PSF star mag 16.5))
    bf = 0.0 if 'bf' in OFF else I.BF_MAX * 10 ** (-0.4 * (S['mag'] - 16.5))
    res['star'][:, 0, 2] *= 1 + bf; res['star'][:, 1, 2] *= 1 + bf
    meta = {k: E[k] for k in ('expnum', 'night', 'exptime', 'airmass', 'alt', 'az', 'wind', 'winddir', 'dimm', 'mass',
                              'T_real', 'T_centre', 'J_dome', 'J_atm', 'dimm_high', 'atm_scale')}
    lay = np.array(G['atm']['layers'])
    np.savez(os.path.join(outdir, 'sim-%d.npz' % E['expnum']), meta=str(meta), layers=lay, zdir=E['zdir'],
             night=np.array(G['night']), off=','.join(sorted(OFF)),
             optics=np.r_[I.optfit()['glob'], I.optfit()['ccdz']] if I.optfit() is not None else np.zeros(0),
             s_u=S['u'], s_v=S['v'], s_ccd=S['ccd'], s_mag=S['mag'], s_snr=S['snr'], s_beta=S['beta'], s_sp=S['sp'], g_sp=E['gal']['sp'], spec=I.SPEC,
             s_train=S['train'], s_test=S['test'], s_selbox=S['selbox'], s_real=S['real'], s_psfex=S['psfex'],
             s_true=res['star'][:, 0].astype(np.float32), s_noisy=res['star'][:, 1].astype(np.float32),
             s_instr=res['star'][:, 2].astype(np.float32),
             g_u=E['gal']['u'], g_v=E['gal']['v'], g_ccd=E['gal']['ccd'], g_beta=E['gal']['beta'],
             g_true=res['gal'][:, 0].astype(np.float32), g_instr=res['gal'][:, 2].astype(np.float32))
    if SAVE_STAMPS:     # unit-flux noisy star images on the 0.187" grid, axes (v, u); var = per-pixel noise variance
        np.savez(os.path.join(outdir, 'stamps-%d.npz' % E['expnum']), stamp=stamps, var=svar)
    print('exp %d done: %d stars, %d galaxy points, %.0f s' % (E['expnum'], ns, len(E['gal']['u']), time.time() - t0),
          flush=True)


if __name__ == '__main__':
    outdir, nproc = sys.argv[1], int(sys.argv[2])
    os.makedirs(outdir, exist_ok=True)
    for a in sys.argv[3:]:
        run(outdir, nproc, int(a))
