"""Shear information per galaxy through ground and space PSFs: the Cramer-Rao bound, at equal depth.

  python cramer_rao.py OUT.npz

A round exponential galaxy of half-light radius r, flux 1, is drawn through each PSF + pixel. The Fisher information
for g1 is F = sum_pix (dI/dg1)^2 / sigma_pix^2, with sky-limited noise of equal density per arcsec^2 for every
instrument (sigma_pix^2 = s p^2), so only PSF and pixel differ. F is reported as the fraction R(r) of the information
in the same galaxy with no PSF and fine pixels: R = 1 means the instrument loses nothing. Also the matched-filter
detection S/N relative to the PSF-free value. Undersampled cases are averaged over sub-pixel centres.

PSFs (FWHM of the pixel-free PSF; see the fiber for sources):
  unions_med   Kolmogorov 0.58"  (HSM T of the median simulated/real fit5 exposure, 0.142 arcsec^2), 0.187" pixels
  unions_good  Kolmogorov 0.53"  (25th percentile, T 0.131), 0.187"
  unions_bad   Kolmogorov 0.68"  (90th percentile, T 0.198), 0.187"
  unions_fine  as unions_med with 0.05" pixels: the pixel question
  euclid_vis   Airy 1.2 m, obscuration 0.3 (ASSUMED), lambda 715 nm, x Gaussian to FWHM 0.17", 0.1" pixels
  roman_h      Airy 2.36 m, obscuration 0.32, lambda 1580 nm, 0.11" pixels (single exposure, undersampled)
  roman_h_dith as roman_h with 0.055" pixels (the dithered combination's effective sampling, ASSUMED ideal)
"""
import sys, numpy as np, galsim

HLR = np.array([0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3])
DG = 0.01


def kolm(fwhm): return galsim.Kolmogorov(fwhm=fwhm)


def fwhm(obj):
    return obj.drawImage(nx=512, ny=512, scale=0.002, method='no_pixel').calculateFWHM()


def euclid():
    a = galsim.Airy(lam=715, diam=1.2, obscuration=0.3, scale_unit=galsim.arcsec)
    f0 = fwhm(a)
    sig = np.sqrt(max(0.17 ** 2 - f0 ** 2, 1e-6)) / 2.355
    return galsim.Convolve(a, galsim.Gaussian(sigma=sig))


PSFS = {
    'unions_med': (kolm(0.58), 0.187), 'unions_good': (kolm(0.53), 0.187), 'unions_bad': (kolm(0.68), 0.187),
    'unions_fine': (kolm(0.58), 0.05), 'euclid_vis': (euclid(), 0.1),
    'roman_h': (galsim.Airy(lam=1580, diam=2.36, obscuration=0.32, scale_unit=galsim.arcsec), 0.11),
    'roman_h_dith': (galsim.Airy(lam=1580, diam=2.36, obscuration=0.32, scale_unit=galsim.arcsec), 0.055),
}


def info(psf, pix, r, offsets):
    """Fisher info for g1 and matched-filter S/N^2, per unit noise density (s = 1), averaged over offsets."""
    n = int(np.ceil(max(8 * r + 4 * 1.0, 3.0) / pix)) | 1
    F = S = 0.0
    for off in offsets:
        ims = []
        for g in (-DG, 0, DG):
            gal = galsim.Exponential(half_light_radius=r, flux=1.0).shear(g1=g, g2=0)
            obj = galsim.Convolve(gal, psf) if psf is not None else gal
            ims.append(obj.drawImage(nx=n, ny=n, scale=pix, offset=off,
                                     method='auto' if psf is not None else 'no_pixel').array)
        d = (ims[2] - ims[0]) / (2 * DG)
        F += (d ** 2).sum() / pix ** 2; S += (ims[1] ** 2).sum() / pix ** 2
    return F / len(offsets), S / len(offsets)


def main(out):
    res = {'hlr': HLR}
    ideal = np.array([info(None, min(0.01, r / 15), r, [(0, 0)]) for r in HLR])
    res['ideal'] = ideal
    print('fraction of shear information kept, R = F / F(no PSF, fine pixels); detection (S/N)^2 fraction in ()')
    print('%-13s' % 'hlr"' + ''.join('%13.3g' % r for r in HLR))
    for k, (psf, pix) in PSFS.items():
        offs = [(0, 0), (0.25, 0.25), (0.5, 0.5), (0.5, 0)] if pix > 0.08 else [(0, 0)]
        v = np.array([info(psf, pix, r, offs) for r in HLR])
        res[k] = v
        print('%-13s' % k + ''.join('%7.3f(%4.2f)' % (a, b) for a, b in v / ideal))
    for k, (psf, pix) in PSFS.items():
        res[k + '_fwhm'] = fwhm(psf)
        m = galsim.hsm.FindAdaptiveMom(psf.drawImage(nx=96, ny=96, scale=pix))
        res[k + '_T'] = 2 * (m.moments_sigma * pix) ** 2
        print('%-13s FWHM %.3f"  HSM T (pixelised) %.4f arcsec^2' % (k, res[k + '_fwhm'], res[k + '_T']))
    np.savez(out, **res)


if __name__ == '__main__':
    main(sys.argv[1])
