"""Truth images from the COSMOS F814W < 23.5 training sample (Mandelbaum et al.; the GalSim/GREAT3 set),
without GalSim. Runs in the intrinsic_alignments venv on nibi.

Each stamp is deconvolved by its own HST PSF in Fourier space and multiplied by a Gaussian taper of
FWHM TAPER (arcsec at the native 0.03"/px), so the truth is the galaxy convolved with that Gaussian:
band-limited, with the HST noise kept finite. The taper scales with the galaxy when it is rescaled, so
its size relative to the galaxy (r_half / TAPER, recorded) is what limits how sharp the truth is.
Saved per galaxy: the truth T and its spectral gradients on the native grid, its isophotal half-light
semi-major axis, the half-light region's centroid, axis ratio and position angle, and catalogue values.

    python prep_cosmos.py --n 48 --nmax 2.0 --rmin 15 --magmax 21.5 --out /project/6001537/cmurray/tractor_sims/cosmos/truth_discs
"""
import argparse
import json
import os
import numpy as np
from astropy.io import fits

D = '/project/6001537/cmurray/tractor_sims/cosmos/COSMOS_23.5_training_sample'
PIX = 0.03
TAPER = 0.15  # arcsec FWHM at native scale


def deconvolve(img, psf, taper_pix):
    M = int(2 ** np.ceil(np.log2(2 * max(img.shape + psf.shape))))
    G = np.zeros((M, M))
    h, w = img.shape
    G[M // 2 - h // 2:M // 2 - h // 2 + h, M // 2 - w // 2:M // 2 - w // 2 + w] = img
    P = np.zeros((M, M))
    ph, pw = psf.shape
    py, px = np.unravel_index(np.argmax(psf), psf.shape)  # PSF peak to index 0: no shift of the galaxy
    P[:ph, :pw] = psf / psf.sum()
    P = np.roll(P, (-py, -px), axis=(0, 1))
    k = np.fft.fftfreq(M)
    kk = np.hypot(k[None, :], k[:, None])
    sig = taper_pix / 2.3548
    Tk = np.exp(-0.5 * (2 * np.pi * kk * sig) ** 2)
    Pk = np.fft.fft2(P)
    good = np.abs(Pk) > 1e-4
    F = np.where(good, np.fft.fft2(G) * Tk / np.where(good, Pk, 1), 0)
    gain = float(np.max(np.where(good, Tk / np.maximum(np.abs(Pk), 1e-12), 0)))
    T = np.real(np.fft.ifft2(F))
    Tx = np.real(np.fft.ifft2(F * 2j * np.pi * k[None, :]))  # d/dx (columns), per pixel
    Ty = np.real(np.fft.ifft2(F * 2j * np.pi * k[:, None]))
    sl = (slice(M // 2 - h // 2, M // 2 - h // 2 + h), slice(M // 2 - w // 2, M // 2 - w // 2 + w))
    return T[sl], Tx[sl], Ty[sl], gain


def half_light(T):
    """Isophotal half-light region: semi-major axis (px), centroid, axis ratio, PA (rad, x toward y)."""
    y, x = np.mgrid[:T.shape[0], :T.shape[1]].astype(float)
    f = T.ravel()
    o = np.argsort(f)[::-1]
    c = np.cumsum(f[o])
    sel = o[:np.searchsorted(c, 0.5 * f.sum()) + 1]
    xs, ys, ws = x.ravel()[sel], y.ravel()[sel], f[sel]
    cx, cy = np.average(xs, weights=ws), np.average(ys, weights=ws)
    Q = np.cov(np.vstack([xs, ys]), bias=True)  # uniform region: moments a^2/4, b^2/4
    w, V = np.linalg.eigh(Q)
    a, b = 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0])
    return dict(r_half_px=float(a), cx=float(cx), cy=float(cy), q=float(b / a),
                pa=float(np.arctan2(V[1, 1], V[0, 1])), npix_half=int(len(sel)))


def synthetic_exp(q=0.5, rh_px=40.0, pa=0.3, size=401):
    """An exponential disc on the native grid, tapered as the COSMOS truths are: calibrates the shell-shear
    kernel against the analytic one (tsims.experiment, struct exp_q50)."""
    y, x = np.mgrid[:size, :size] - size // 2
    c, s = np.cos(pa), np.sin(pa)
    xa, ya = c * x + s * y, -s * x + c * y
    rs = rh_px / 1.6783
    img = np.exp(-np.hypot(xa, ya / q) / rs)
    psf = np.zeros((31, 31)); psf[15, 15] = 1.0
    return img, psf


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=48)
    p.add_argument('--nmin', type=float, default=0.0)
    p.add_argument('--nmax', type=float, default=2.0)
    p.add_argument('--rmin', type=float, default=15.0, help='min Sersic-fit R_half (major, px)')
    p.add_argument('--zmin', type=float, default=0.1)
    p.add_argument('--zmax', type=float, default=1.2)
    p.add_argument('--magmax', type=float, default=21.5,
                   help='F814W cut: fainter stamps carry HST noise that becomes static structure in the truth')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', required=True)
    p.add_argument('--synthetic', action='store_true', help='write only the synthetic exp disc (ident 0)')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.synthetic:
        img, psf = synthetic_exp()
        T, Tx, Ty, gain = deconvolve(img, psf, TAPER / PIX)
        m = dict(index=-1, ident=0, zphot=0.0, sersic_n=1.0, sersic_q=0.5, sersic_rhalf_px=40.0, mag=0.0, noise_var=0.0,
                 shape=list(T.shape), taper_arcsec=TAPER, deconv_gain_max=gain, **half_light(T))
        m['rhalf_over_taper'] = m['r_half_px'] * PIX / TAPER
        np.savez_compressed(f'{a.out}/0.npz', T=T.astype(np.float32), Tx=Tx.astype(np.float32), Ty=Ty.astype(np.float32))
        json.dump([m], open(f'{a.out}/meta.json', 'w'), indent=1)
        print(m)
        return
    cat = fits.getdata(f'{D}/real_galaxy_catalog_23.5.fits')
    fit = fits.getdata(f'{D}/real_galaxy_catalog_23.5_fits.fits')
    sel_ok = np.ones(len(cat), bool)
    sf = f'{D}/real_galaxy_catalog_23.5_selection.fits'
    if os.path.exists(sf):  # GalSim's exclusion flags (bad stamps, failed fits), as COSMOSCatalog applies them
        s = fits.getdata(sf)
        names = s.columns.names
        if 'sn_ellip_gauss' in names:
            sel_ok &= s['sn_ellip_gauss'] >= 20
        if 'min_mask_dist_pixels' in names:
            sel_ok &= s['min_mask_dist_pixels'] > 11
        if 'average_mask_adjacent_pixel_count' in names:
            sel_ok &= s['average_mask_adjacent_pixel_count'] / s['peak_image_pixel_count'] < 0.2
    n, r = fit['SERSICFIT'][:, 2], fit['SERSICFIT'][:, 1]
    z = fit['ZPHOT']
    pool = np.flatnonzero(sel_ok & (cat['MAG'] < a.magmax) & (fit['viable_sersic'] == 1) & (n >= a.nmin) & (n < a.nmax) & (r >= a.rmin) & (z > a.zmin) & (z < a.zmax))
    print('pool', len(pool), 'of', len(cat))
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(pool, size=min(a.n, len(pool)), replace=False)
    meta = []
    for i in pick:
        row = cat[i]
        with fits.open(f"{D}/{row['GAL_FILENAME'].strip()}") as h:
            img = h[int(row['GAL_HDU'])].data.astype(float) - float(row['NOISE_MEAN'])
        with fits.open(f"{D}/{row['PSF_FILENAME'].strip()}") as h:
            psf = h[int(row['PSF_HDU'])].data.astype(float)
        T, Tx, Ty, gain = deconvolve(img, psf, TAPER / PIX)
        hl = half_light(T)
        m = dict(index=int(i), ident=int(row['IDENT']), zphot=float(z[i]), sersic_n=float(n[i]),
                 sersic_q=float(fit['SERSICFIT'][i, 3]), sersic_rhalf_px=float(r[i]), mag=float(row['MAG']),
                 noise_var=float(row['NOISE_VARIANCE']), shape=list(T.shape), taper_arcsec=TAPER,
                 deconv_gain_max=gain, **hl)
        m['rhalf_over_taper'] = hl['r_half_px'] * PIX / TAPER
        np.savez_compressed(f"{a.out}/{m['ident']}.npz", T=T.astype(np.float32), Tx=Tx.astype(np.float32),
                            Ty=Ty.astype(np.float32))
        meta.append(m)
        print(m['ident'], 'n %.2f q %.2f r_half %.1f px (sersic %.1f) z %.2f r/taper %.1f gain %.1f' %
              (m['sersic_n'], m['q'], m['r_half_px'], m['sersic_rhalf_px'], m['zphot'], m['rhalf_over_taper'], gain))
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
