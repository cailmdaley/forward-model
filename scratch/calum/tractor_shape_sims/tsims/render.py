"""Render a truth galaxy into survey exposures: truth x effective (PsfEx) PSF, sampled at pixel centres.

Each exposure is rendered on its camera's own pixel grid, given by a nominal CD matrix: the CCD's CD
snapped to the nearest axis-aligned orientation (all DR10 DECam CCDs share one to 0.15 deg; the DR9
90Prime and Mosaic3 CCDs of brick 1493p527 to 0.3 deg, with the opposite parity to DECam) and its
scale rounded to 1 mas (DECam 0.262, Mosaic3 0.260, 90Prime 0.453 arcsec). One grid per camera
lets exposures share rendered blocks. The truth is point-sampled on a grid s times finer, its Fourier
transform cut to the coarse band (exact decimation for a band-limited image), multiplied by the PSF's
transform and a phase shift for the exposure's sub-pixel offset, and transformed back. The PsfEx
image is itself the pixel-convolved (effective) PSF, so no further pixel convolution is applied.
"""
import numpy as np

PIX = 0.262  # arcsec / pixel of the brick (target) grid, on which legacypipe detects and segments
CD = np.array([[0.0, PIX], [-PIX, 0.0]]) / 3600.0  # deg / pixel, the target grid (DECam orientation)


def nominal_cd(cd):
    """A CCD's CD matrix (deg / pixel) snapped to axis-aligned, with its scale rounded to 1 mas."""
    cd = np.asarray(cd, float)
    s = round(float(np.sqrt(abs(np.linalg.det(cd)))) * 3600, 3) / 3600
    out = np.zeros((2, 2))
    if abs(cd[0, 0]) + abs(cd[1, 1]) > abs(cd[0, 1]) + abs(cd[1, 0]):
        out[0, 0], out[1, 1] = np.sign(cd[0, 0]) * s, np.sign(cd[1, 1]) * s
    else:
        out[0, 1], out[1, 0] = np.sign(cd[0, 1]) * s, np.sign(cd[1, 0]) * s
    return out


def pix_to_uv(dx, dy, cd=CD):
    """Pixel offsets -> (u east, v north) arcsec through cd."""
    u = (cd[0, 0] * dx + cd[0, 1] * dy) * 3600
    v = (cd[1, 0] * dx + cd[1, 1] * dy) * 3600
    return u, v


def lowpass_block(gal_fn, N, s, cd=CD):
    """Fourier block (N x N) of the truth sampled on an s-times finer grid, centred at pixel (N/2, N/2).
    gal_fn(u, v) returns flux per coarse pixel (surface brightness x pixel area)."""
    j = (np.arange(N * s) - (N // 2) * s) / s
    dx, dy = np.meshgrid(j, j)  # dx along columns (x), dy along rows (y)
    u, v = pix_to_uv(dx, dy, cd)
    f = gal_fn(u, v)
    # Cell averages, not point values, near the centre: a point sample of a de Vaucouleurs cusp
    # over-weights it (by ~70 % for a 0.3" bulge at s = 7). 11 x 11 sub-points per fine cell.
    c, h, m = (N // 2) * s, 6, 11
    sub = (np.arange(m) - (m - 1) / 2) / (m * s)
    for iy in range(c - h, c + h + 1):
        for ix in range(c - h, c + h + 1):
            sx, sy = np.meshgrid(j[ix] + sub, j[iy] + sub)
            f[iy, ix] = gal_fn(*pix_to_uv(sx, sy, cd)).mean()
    F = np.fft.fft2(np.fft.ifftshift(f))  # centre pixel to index 0
    k = np.fft.fftfreq(N, 1 / N).astype(int)  # coarse frequency indices, -N/2 .. N/2-1
    kf = np.where(k < 0, k + N * s, k)
    return F[np.ix_(kf, kf)] / s ** 2


def psf_ft(psf_img, N):
    """FT of an odd-sized centred PSF image embedded in N x N with its centre at index 0."""
    m = psf_img.shape[0]
    P = np.zeros((N, N))
    c = N // 2
    h = m // 2
    if m > N:
        psf_img = psf_img[h - c:h - c + N, h - c:h - c + N]
        m, h = psf_img.shape[0], psf_img.shape[0] // 2
    P[c - h:c - h + m, c - h:c - h + m] = psf_img
    return np.fft.fft2(np.fft.ifftshift(P))


def image_from_block(G, PF, dx, dy):
    """Convolved image (N x N), galaxy centre at (N/2 + dx, N/2 + dy)."""
    N = G.shape[0]
    k = np.fft.fftfreq(N)
    ph = np.exp(-2j * np.pi * (k[None, :] * dx + k[:, None] * dy))
    return np.fft.fftshift(np.real(np.fft.ifft2(G * PF * ph)))  # index 0 back to N/2
