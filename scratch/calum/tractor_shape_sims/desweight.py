"""Ring-response kernel of a Gaussian-weighted-moment ellipticity, the kind DES Y6 metadetect
('gauss') measures, on the same truth galaxies as the Tractor grid. The image is the truth
convolved with a round Gaussian of FWHM 1.07" (the DES metacal reconvolution PSF, gauss_psf_T,
from the DES validation lane), sampled at 0.263" (DES pixels); the weight is a round Gaussian of
FWHM w. The Y6 weight width is not verified here, so several are shown. Runs in the venv (no Tractor).
"""
import json
import sys
import numpy as np

sys.path.insert(0, '.')
from tsims import truth as T
from tsims.experiment import build_galaxy, NODES

PIX = 0.263
PSF_FWHM = 1.07


def image(gal, N, s=5):
    j = (np.arange(N * s) - (N // 2) * s) / s * PIX
    u, v = np.meshgrid(j, j)
    f = gal.surface_brightness(u, v, 'r')
    # cell averages near the centre, as tsims.render (point samples over-weight a de Vaucouleurs cusp)
    c, h, m = (N // 2) * s, 6, 11
    sub = (np.arange(m) - (m - 1) / 2) / (m * s) * PIX
    for iy in range(c - h, c + h + 1):
        for ix in range(c - h, c + h + 1):
            sx, sy = np.meshgrid(j[ix] + sub, j[iy] + sub)
            f[iy, ix] = gal.surface_brightness(sx, sy, 'r').mean()
    f = f / f.sum()  # unit flux, perturbed or not: a pure shape response
    F = np.fft.fft2(np.fft.ifftshift(f))
    k = np.fft.fftfreq(N, 1 / N).astype(int)
    kf = np.where(k < 0, k + N * s, k)
    G = F[np.ix_(kf, kf)]
    kk = np.fft.fftfreq(N, PIX)  # cycles / arcsec
    sig = PSF_FWHM / 2.3548
    P = np.exp(-2 * np.pi ** 2 * sig ** 2 * (kk[None, :] ** 2 + kk[:, None] ** 2))
    return np.fft.fftshift(np.real(np.fft.ifft2(G * P)))


def wmom_e(img, w_fwhm):
    N = img.shape[0]
    x = (np.arange(N) - N // 2) * PIX
    X, Y = np.meshgrid(x, x)
    W = np.exp(-0.5 * (X ** 2 + Y ** 2) / (w_fwhm / 2.3548) ** 2) * img
    qxx, qyy, qxy = (W * X * X).sum(), (W * Y * Y).sum(), (W * X * Y).sum()
    chi = complex(qxx - qyy, 2 * qxy) / (qxx + qyy)
    # pixel x, y here are u, v (east, north) directly; chi -> g = chi / (1 + sqrt(1 - |chi|^2))
    return chi / (1 + np.sqrt(1 - abs(chi) ** 2))


def kernel(struct, r_half, w_fwhm, eps=0.02, pa=0.3):
    N = int(2 * np.ceil(max(8 * r_half, 6) / PIX))
    gal = build_galaxy(struct, r_half, pa, 1.0)
    sh = T.Shells(NODES)
    k = np.zeros(len(NODES))
    for i in range(len(NODES)):
        acc = 0.0
        for unit in (1.0, 1j):
            r = []
            for sg in (1, -1):
                gal.pert = (sh, i, sg * eps * unit * np.exp(2j * pa))
                r.append(wmom_e(image(gal, N), w_fwhm) * np.exp(-2j * pa))
            d = (r[0] - r[1]) / (2 * eps)
            acc += (d.real if unit == 1.0 else d.imag)
        gal.pert = None
        k[i] = acc / 2
    return k


if __name__ == '__main__':
    out = []
    for struct in ('exp_q50', 'bd30'):
        for rh in (0.5, 1.0, 1.5, 2.5, 4.0, 6.0):
            for w in (1.2, 2.0, 3.0):
                k = kernel(struct, rh, w)
                aK = float(np.exp(np.sum(k * np.log(NODES)) / k.sum()))
                out.append(dict(struct=struct, r_half=rh, w_fwhm=w, k=k.tolist(), aK=aK, Rtot=float(k.sum())))
                print(struct, rh, w, 'aK %.2f  sum %.2f' % (aK, k.sum()), flush=True)
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
