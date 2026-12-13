"""How a PSF-model error propagates through ShapePipe's metacalibration, as a function of galaxy size.

  python mcal_psferr.py OUT.npz NPROC

Exponential galaxies (|e| = 0.2, 4 orientations, sheared by g = +-0.02 in g1 and in g2: shape noise cancels) through a
Kolmogorov PSF of FWHM 0.70" with ellipticity (0.02, 0.01) on 0.187" pixels, near noiseless (pixel noise 1e-3 of a
flux 1e4). Measured by ShapePipe's do_ngmix_metacal (the clone at ~/code/shapepipe-colour, fitgauss reconvolution).
The PSF model handed to metacal is the truth, or the truth with one error:
  dT   dilated so that its T is 1% larger (scale sqrt(1.01))
  de1  sheared by g1 = 0.005
  de2  sheared by g2 = 0.005
  dT_round   1% larger in T with the PSF made round (separates the size error from the PSF-ellipticity cross term)
Per size it returns m and c for each variant (relative to 'true'), and the catalogue's T, T_PSF (reconvolution and
original), so the bias can be read against either definition of T/T_PSF. Prediction in the Gaussian, unweighted-moment
limit (derived in the fiber): m = dT_P / T_gal, c = -(T_P / T_gal) de_P - (dT_P / T_gal) e_P.
"""
import sys, itertools, numpy as np, galsim
from multiprocessing import Pool
from shapepipe.modules.ngmix_package import ngmix as spng

NS, PIX, FWHM, EP, G, SIG = 51, 0.187, 0.70, (0.02, 0.01), 0.02, 1e-3
HLR = np.array([0.05, 0.08, 0.11, 0.14, 0.18, 0.22, 0.27, 0.33, 0.40, 0.50, 0.65, 0.85])
VAR = {'true': (1.0, 0, 0, False), 'dT': (1.01, 0, 0, False), 'de1': (1.0, 0.005, 0, False),
       'de2': (1.0, 0, 0.005, False), 'dT_round': (1.01, 0, 0, True), 'true_round': (1.0, 0, 0, True)}
JAC = galsim.JacobianWCS(PIX, 0, 0, PIX)


def psf(scaleT, dg1, dg2, round_):
    p = galsim.Kolmogorov(fwhm=FWHM)
    if not round_:
        p = p.shear(g1=EP[0], g2=EP[1])
    return p.dilate(np.sqrt(scaleT)).shear(g1=dg1, g2=dg2) if (dg1 or dg2) else p.dilate(np.sqrt(scaleT))


def one(task):
    ih, seed = task
    rs = np.random.RandomState(seed)
    out = {}
    for v, (sT, d1, d2, rnd) in VAR.items():
        ptrue = psf(1.0, 0, 0, rnd)
        pim = psf(sT, d1, d2, rnd).drawImage(nx=NS, ny=NS, wcs=JAC).array
        rows = []
        for rot, comp, gs in itertools.product(range(4), (0, 1), (+G, -G)):
            a = rot * np.pi / 4
            gal = galsim.Exponential(half_light_radius=HLR[ih], flux=1e4).shear(e1=0.2 * np.cos(2 * a), e2=0.2 * np.sin(2 * a))
            gal = gal.shear(g1=gs if comp == 0 else 0., g2=gs if comp == 1 else 0.)
            im = galsim.Convolve(gal, ptrue).drawImage(nx=NS, ny=NS, wcs=JAC).array + rs.normal(0, SIG, (NS, NS))
            s = spng.Postage_stamp(); s.epoch_failures = []
            s.gals.append(im); s.psfs.append(pim); s.weights.append(np.full((NS, NS), 1 / SIG ** 2))
            s.flags.append(np.zeros((NS, NS), dtype=np.int32)); s.jacobs.append(JAC)
            s.offsets.append(np.array([0.0, 0.0])); s.psf_offsets.append(None)
            rng = np.random.RandomState(seed + 13)
            try:
                r = spng.do_ngmix_metacal(s, spng.get_prior(PIX, rng), 1e4, rng)
                rd = r.resdict
                Trc, Tor = float(r.reconv['T_psf']), float(r.orig['T_psf'])
                rows.append([rd['noshear']['g'][0], rd['noshear']['g'][1],
                             (rd['1p']['g'][0] - rd['1m']['g'][0]) / 0.02, (rd['2p']['g'][1] - rd['2m']['g'][1]) / 0.02,
                             rd['noshear']['T'], Trc, Tor, comp, gs])
            except Exception as ex:
                print('fail', ih, v, repr(ex)[:200], flush=True)
                rows.append([np.nan] * 7 + [comp, gs])
        out[v] = np.array(rows)
    return ih, out


if __name__ == '__main__':
    outp, nproc = sys.argv[1], int(sys.argv[2])
    with Pool(nproc) as p:
        res = p.map(one, [(i, 1000 + i) for i in range(len(HLR))])
    R = {v: np.array([dict(res)[i][v] for i in range(len(HLR))]) for v in VAR}
    tp = galsim.Kolmogorov(fwhm=FWHM).drawImage(nx=NS, ny=NS, wcs=JAC)
    Tpsf_hsm = 2 * galsim.hsm.FindAdaptiveMom(tp).moments_sigma ** 2 * PIX ** 2
    np.savez(outp, hlr=HLR, Tpsf_hsm=Tpsf_hsm, **{'r_' + v: R[v] for v in VAR})
    # quick summary: m, c per size from the +-g pairs
    print('Tpsf (HSM) %.4f' % Tpsf_hsm)
    for i, h in enumerate(HLR):
        line = 'hlr %.2f' % h
        base = None
        for v in VAR:
            a = R[v][i]
            m1 = a[:, 7] == 0
            gp, gm = a[m1 & (a[:, 8] > 0)], a[m1 & (a[:, 8] < 0)]
            Rm = np.nanmean(np.r_[gp[:, 2], gm[:, 2]])
            gamma = (np.nanmean(gp[:, 0]) - np.nanmean(gm[:, 0])) / 2 / Rm
            c1 = np.nanmean(np.r_[gp[:, 0], gm[:, 0]]) / Rm
            c2 = np.nanmean(a[:, 1]) / np.nanmean(a[:, 3])
            if v == 'true': line += ' T %.4f Trc %.4f Tor %.4f R %.3f' % (np.nanmean(a[:, 4]), np.nanmean(a[:, 5]), np.nanmean(a[:, 6]), Rm)
            line += ' | %s m %+.4f c %+.5f %+.5f' % (v, gamma / G - 1, c1, c2)
        print(line, flush=True)
