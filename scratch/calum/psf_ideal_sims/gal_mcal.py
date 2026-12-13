"""Galaxies with a known shear, rendered through a twin's true PSF at their own spectra, measured by ShapePipe's metacal.

  python gal_mcal.py GPSF_DIR PSFEX_WORK OUT.npz NPROC [EVERY] [EXPNUM ...]   (in the ShapePipe container: job_sp.sh)

GPSF_DIR holds gpsf-EXP.npz from `GAL_ONLY=1 sim.py` (the noiseless true PSF image at each galaxy point, at that
galaxy's spectrum, through atmosphere, refraction, optics, diffusion and pixel). PSFEX_WORK holds PSFEx's models from
psfex_fit.py on the same twin's star stamps ('none' skips them). Every EVERY-th galaxy point is used.

At each point: exponential galaxies of half-light radius HLR, intrinsic |e| = 0.2 in a ring of 2, sheared by
g1 = +-G, convolved with the true PSF image, near noiseless (same noise for the +-G pair, so it cancels). Metacal
(ShapePipe's do_ngmix_metacal, fitgauss reconvolution) is handed as PSF either
  'true'  : the true PSF image itself (what metacal does with a perfect PSF model), or
  'psfex' : PSFEx's model at the point (the CCD's .psf, as ShapePipe would use it).
SKIP_TRUE=1 runs only 'psfex' (seeds and galaxies are identical, so 'true' can be taken from an earlier run with the
same GPSF_DIR and EVERY: gal_mcal_read.py TRUE_FROM=that.npz). m1 comes from the +-G pairs; c1, c2 from their mean. 'psfex' minus 'true' at the same point is the PSF-model error's
effect on shear, which is the quantity the error budget predicts as m = dT_P/T_gal, c = -(T_P/T_gal) dg_P.
Galaxy colour gradients are ignored: the whole galaxy has one spectrum.
"""
import sys, os, glob, itertools, numpy as np, galsim
from concurrent.futures import ProcessPoolExecutor   # a killed worker raises BrokenProcessPool; Pool.map would hang
from shapepipe.modules.ngmix_package import ngmix as spng

PIX, G, SIG, FLUX, NS = 0.187, 0.02, 1e-3, 1e4, 51
HLR = np.array([0.30, 0.40, 0.65])          # T_gal/T_PSF ~ 0.8, 1.2, 2.7 at 0.7" seeing
JAC = galsim.JacobianWCS(PIX, 0, 0, PIX)
OFF0 = 3000.0
W = {}
SKIP_TRUE = os.environ.get('SKIP_TRUE') == '1'


def hsm(a):
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(a, scale=PIX), strict=False)
    if m.error_message:
        return np.nan, np.nan, np.nan
    return m.observed_shape.g1, m.observed_shape.g2, 2 * (m.moments_sigma * PIX) ** 2


def pad(a):
    out = np.zeros((NS, NS)); o = (NS - a.shape[0]) // 2
    out[o:o + a.shape[0], o:o + a.shape[1]] = a
    return out / out.sum()


def mcal(im, pim, seed):
    s = spng.Postage_stamp(); s.epoch_failures = []
    s.gals.append(im); s.psfs.append(pim); s.weights.append(np.full((NS, NS), 1 / SIG ** 2))
    s.flags.append(np.zeros((NS, NS), dtype=np.int32)); s.jacobs.append(JAC)
    s.offsets.append(np.array([0.0, 0.0])); s.psf_offsets.append(None)
    rng = np.random.RandomState(seed)
    rd = spng.do_ngmix_metacal(s, spng.get_prior(PIX, rng), FLUX, rng)
    r = rd.resdict
    return [r['noshear']['g'][0], r['noshear']['g'][1], (r['1p']['g'][0] - r['1m']['g'][0]) / 0.02,
            (r['2p']['g'][1] - r['2m']['g'][1]) / 0.02, r['noshear']['T'], float(rd.orig['T_psf'])]


def one(task):
    """task: (exposure key, point index, seed) -> array [model, size, orient, sign, 6]"""
    e, i, seed = task
    P = W[e]
    ptrue = pad(P['img'][i])
    models = {'true': ptrue}
    if P['psfex'] is not None and P['psfex'][i] is not None:
        models['psfex'] = P['psfex'][i]
    psf_obj = galsim.InterpolatedImage(galsim.Image(ptrue, scale=PIX), x_interpolant='lanczos5')
    out = np.full((2, len(HLR), 2, 2, 6), np.nan)
    rs = np.random.RandomState(seed); th0 = rs.uniform(0, np.pi)
    for (k, h), o in itertools.product(enumerate(HLR), range(2)):
        a = th0 + o * np.pi / 2
        noise = rs.normal(0, SIG, (NS, NS))
        for si, gs in enumerate((+G, -G)):
            gal = galsim.Exponential(half_light_radius=h, flux=FLUX).shear(e1=0.2 * np.cos(2 * a), e2=0.2 * np.sin(2 * a))
            gal = gal.shear(g1=gs, g2=0.0)
            im = galsim.Convolve(gal, psf_obj).drawImage(nx=NS, ny=NS, wcs=JAC, method='no_pixel').array + noise
            for mi, mk in enumerate(('true', 'psfex')):
                if mk not in models or (SKIP_TRUE and mk == 'true'):
                    continue
                try:
                    out[mi, k, o, si] = mcal(im, models[mk], seed + 1000 * k + 10 * o + si)
                except Exception as ex:
                    print('fail', e, i, mk, h, repr(ex)[:120], flush=True)
    return e, i, out


def load(gfile, work, every):
    import galsim.des
    e = os.path.basename(gfile)[5:-4]; z = np.load(gfile)
    idx = np.arange(1, len(z['g_u']), every)          # odd points, as psfex_fit.py scores
    P = dict(img=z['img'], idx=idx, zdir=z['zdir'], hsm_true=z['hsm'], psfex=None, sp=z['g_sp'])
    if work != 'none':
        P['psfex'] = [None] * len(z['g_u'])
        for c in np.unique(z['g_ccd'][idx]):
            pf = os.path.join(work, 'e%s_c%02d.psf' % (e, c))
            if not os.path.exists(pf):
                continue
            d = galsim.des.DES_PSFEx(pf); uc, vc = np.load(pf[:-4] + '_centre.npy')
            for i in idx[z['g_ccd'][idx] == c]:
                pos = galsim.PositionD((z['g_u'][i] - uc) / PIX + OFF0, (z['g_v'][i] - vc) / PIX + OFF0)
                a = d.getPSF(pos).drawImage(nx=33, ny=33, scale=1.0, method='no_pixel').array
                P['psfex'][i] = pad(a)
    return e, P


if __name__ == '__main__':
    gdir, work, outp, nproc = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    every = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    want = set(sys.argv[6:])
    for f in sorted(glob.glob(gdir + '/gpsf-*.npz')):
        if want and os.path.basename(f)[5:-4] not in want:
            continue
        e, P = load(f, work, every); W[e] = P
    tasks = [(e, int(i), int(e) * 7 + int(i)) for e in W for i in W[e]['idx']]
    print('%d exposures, %d points, %d metacal calls per point' % (len(W), len(tasks), 2 * len(HLR) * 4), flush=True)
    with ProcessPoolExecutor(nproc) as p:
        res = list(p.map(one, tasks, chunksize=4))
    save = {'hlr': HLR, 'G': G}
    for e in W:
        rows = [(i, o) for ee, i, o in res if ee == e]
        idx = np.array([r[0] for r in rows])
        P = W[e]
        mh = np.array([hsm(P['psfex'][i][9:42, 9:42]) if P['psfex'] is not None and P['psfex'][i] is not None
                       else (np.nan,) * 3 for i in idx])
        save.update({f'{e}_idx': idx, f'{e}_res': np.array([r[1] for r in rows]), f'{e}_zdir': P['zdir'],
                     f'{e}_hsm_true': P['hsm_true'][idx], f'{e}_hsm_psfex': mh, f'{e}_sp': P['sp'][idx]})
    np.savez(outp, **save)
    print('saved', outp, flush=True)
