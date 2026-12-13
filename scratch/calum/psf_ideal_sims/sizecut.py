"""PSF-model error -> shear systematic for galaxies of each size, from the simulation's floors at galaxy points.

  python sizecut.py SCORE.npz [NEXP]

For a galaxy with x = T_gal / T_PSF,orig, metacal turns a PSF-model error into (finding metacal-psf-error-amplification)
  c = -(1/x) dg_P - (1/x)(dT/T)_P g_P,     m = (1/x) (dT/T)_P.
So the additive correlation it adds to xi+ is xi_add(theta) = x^-2 <dg_P dg_P>(theta) / NEXP  (the PSF error of
different epochs is independent for its noise and atmospheric parts; NEXP = 1 gives a single exposure, NEXP = 3 is
UNIONS r's typical depth, ASSUMED), and the mean multiplicative bias is m = (1/x) <(dT/T)_P> over exposures,
with an rms spread between exposures. x for the v2 cut: T/T_PSF,reconv = 0.707 -> x_orig ~ 0.77 (reconv/orig 1.09).
"""
import sys, numpy as np
X = np.array([0.1, 0.2, 0.3, 0.5, 0.77, 1.0, 2.0, 4.0])
WIDE = ('1-5', '10-60', '>60')


def main(f, nexp=3):
    z = np.load(f, allow_pickle=True)
    models = [k[:-4] for k in z.files if k.endswith('_per')]
    out = {}
    print('xi_add = x^-2 <dg dg> / %d   and   m = <dT/T>/x  (rms over exposures)' % nexp)
    for m in models:
        per = z[m + '_per']                       # per exposure: mean de1, de2, dT/T, std de1, de2, dT/T
        mT, sT = per[:, 2].mean(), per[:, 2].std()
        print('\n%s   <dT/T> = %+.2e (rms over exposures %.1e)' % (m, mT, sT))
        print('   x    ' + ''.join('%22s' % ('xi_add ' + k) for k in WIDE) + '%12s %12s' % ('m mean', 'm rms'))
        for x in X:
            row = [z[f'{m}_e_{k}'] / x ** 2 / nexp for k in WIDE]
            err = [z[f'{m}_e_{k}_err'] / x ** 2 / nexp for k in WIDE]
            out[(m, x)] = row + [mT / x, sT / x]
            print('  %4.2f ' % x + ''.join('%13.2e+-%.1e' % (a, b) for a, b in zip(row, err)) +
                  '%12.1e %12.1e' % (mT / x, sT / x))
    return out


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
