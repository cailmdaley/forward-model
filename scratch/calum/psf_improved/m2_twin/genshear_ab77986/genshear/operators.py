"""Fourier-space geometry and the shear generator L_Gamma for one object's epochs.

Conventions
-----------
* Every stamp is held in FFT order: the stamp's central pixel ((N - 1)/2, (N - 1)/2)
  is moved to index 0 (``ifftshift``; N must be odd so that the grid is symmetric
  under 90-degree rotations, which the additive-bias construction relies on).
* Arrays are [row, col] = [y, x]; x is the column offset from the central pixel.
* An object's epochs are stacked on a leading axis E.  All per-epoch geometry is
  precomputed once (``epoch_geometry``) so that the estimator and Stein code only
  multiply arrays.
* Shear is defined in the sky frame (u, v) = J (x, y), J the local WCS Jacobian
  (GalSim convention, arcsec/pixel).  A sky shear S acts on pixel coordinates as
  J^-1 S J, so for the shear generator A_c (c = 1: diag(1, -1); c = 2: [[0, 1],
  [1, 0]]) the pixel-space generator is J^-1 A_c J.  Writing k_sky = J^-T k, a
  pre-PSF scene sheared by g has Fourier transform I(M^T k), M = J^-1 S J, so

      d/dg_c I~(k) = grad_k I~ . (J^T A_c k_sky).

* After reconvolution the image is X = Gamma (x) scene with Gamma round in the sky
  (variance sig2_gamma arcsec^2), so grad_k I~ = (grad_k X~ - X~ grad_k ln Gamma~)/Gamma~
  and grad_k ln Gamma~ = -sig2_gamma J^-1 k_sky.  This is L_Gamma of note 20 sec. 1.1,
  bounded because it never divides by the PSF:

      (L_c X)~ = FFT(-i x X) v_x + FFT(-i y X) v_y - X~ (grad ln Gamma~ . v),   v = J^T A_c k_sky.

Inner products of real images are evaluated in Fourier space by Parseval,
<a, b> = sum_k Re(conj(a~) b~) / N^2, summed over epochs: the Stein trace is a sum
over all epochs' pixels because the noise and L are block diagonal in epochs.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    """Pixel offsets and wavenumbers of an odd N x N stamp in FFT order."""

    x: jnp.ndarray   # (N, N) column offset from the central pixel
    y: jnp.ndarray   # (N, N) row offset
    kx: jnp.ndarray  # (N, N) 2 pi fftfreq along columns
    ky: jnp.ndarray  # (N, N)


def make_grid(n: int, dtype=jnp.float32) -> Grid:
    if n % 2 != 1:
        raise ValueError(f"stamp size must be odd (90-degree symmetric grid), got {n}")
    f = np.fft.fftfreq(n)
    y, x = np.meshgrid(f * n, f * n, indexing="ij")
    ky, kx = np.meshgrid(2 * np.pi * f, 2 * np.pi * f, indexing="ij")
    return Grid(*(jnp.asarray(a, dtype) for a in (x, y, kx, ky)))


def to_fft_order(img):
    """Centred stamp (centre pixel (N-1)/2) -> FFT order (centre at index 0)."""
    return jnp.fft.ifftshift(img, axes=(-2, -1))


def rot90_fft(a, k: int = 1):
    """Rotate FFT-order arrays (last two axes) by k x 90 degrees about index 0."""
    return jnp.fft.ifftshift(jnp.rot90(jnp.fft.fftshift(a, axes=(-2, -1)), k, axes=(-2, -1)), axes=(-2, -1))


class EpochGeometry(NamedTuple):
    """Per-epoch arrays (leading axis E) needed by models, moments and L_Gamma."""

    ku: jnp.ndarray      # (E, N, N) sky wavevector J^-T k (rad/arcsec)
    kv: jnp.ndarray
    base: jnp.ndarray    # (E, N, N) complex: Gamma~(k) exp(-i k.d), d the object's offset from the centre pixel
    gam: jnp.ndarray     # (E, N, N) Gamma~(k), round in the sky
    vx: jnp.ndarray      # (2, E, N, N) generator velocity J^T A_c k_sky, x part, per shear component c
    vy: jnp.ndarray
    gv: jnp.ndarray      # (2, E, N, N) grad ln Gamma~ . v
    sky_offset: jnp.ndarray  # (E, 2) J d: the object's sky offset from the centre pixel, arcsec


def epoch_geometry(grid: Grid, jac, offset, sig2_gamma) -> EpochGeometry:
    """Geometry of E epochs: jac (E, 2, 2) arcsec/pix, offset (E, 2) pixels (x, y), sig2_gamma (E,) arcsec^2."""
    ji = jnp.linalg.inv(jac)                                         # (E, 2, 2)
    kx, ky = grid.kx[None], grid.ky[None]
    ku = ji[:, 0, 0, None, None] * kx + ji[:, 1, 0, None, None] * ky
    kv = ji[:, 0, 1, None, None] * kx + ji[:, 1, 1, None, None] * ky
    s2 = sig2_gamma[:, None, None]
    gam = jnp.exp(-0.5 * s2 * (ku * ku + kv * kv))
    ph = -(kx * offset[:, 0, None, None] + ky * offset[:, 1, None, None])
    base = gam * (jnp.cos(ph) + 1j * jnp.sin(ph))
    glx = -s2 * (ji[:, 0, 0, None, None] * ku + ji[:, 0, 1, None, None] * kv)
    gly = -s2 * (ji[:, 1, 0, None, None] * ku + ji[:, 1, 1, None, None] * kv)
    vxs, vys = [], []
    for au, av in ((ku, -kv), (kv, ku)):                             # A_1 k_sky, A_2 k_sky
        vxs.append(jac[:, 0, 0, None, None] * au + jac[:, 1, 0, None, None] * av)
        vys.append(jac[:, 0, 1, None, None] * au + jac[:, 1, 1, None, None] * av)
    vx, vy = jnp.stack(vxs), jnp.stack(vys)
    return EpochGeometry(ku=ku, kv=kv, base=base, gam=gam, vx=vx, vy=vy, gv=glx[None] * vx + gly[None] * vy,
                         sky_offset=jnp.einsum("eij,ej->ei", jac, offset))


def shear_generator(wk, grid: Grid, geo: EpochGeometry):
    """(L_c w)~ for both shear components c, from w~ (E, N, N) -> (2, E, N, N)."""
    w = jnp.fft.ifft2(wk).real
    fx = jnp.fft.fft2(-1j * grid.x * w)
    fy = jnp.fft.fft2(-1j * grid.y * w)
    return fx[None] * geo.vx + fy[None] * geo.vy - wk[None] * geo.gv


def embed(a, m: int):
    """Real FFT-order images (..., n, n) -> (..., m, m), m >= n odd: the same pixels about the centre, zeros
    outside (``crop`` is its inverse and its adjoint)."""
    n = a.shape[-1]
    if m == n:
        return a
    p = (m - n) // 2
    c = jnp.fft.fftshift(a, axes=(-2, -1))
    c = jnp.pad(c, [(0, 0)] * (a.ndim - 2) + [(p, p), (p, p)])
    return jnp.fft.ifftshift(c, axes=(-2, -1))


def crop(a, n: int):
    """Real FFT-order images (..., m, m) -> the central (..., n, n), FFT order."""
    m = a.shape[-1]
    if m == n:
        return a
    p = (m - n) // 2
    c = jnp.fft.fftshift(a, axes=(-2, -1))[..., p:p + n, p:p + n]
    return jnp.fft.ifftshift(c, axes=(-2, -1))


def embed_k(ak, m: int):
    """``embed`` for real images given as full-plane Fourier arrays."""
    if ak.shape[-1] == m:
        return ak
    return jnp.fft.fft2(embed(jnp.fft.ifft2(ak).real, m))


def crop_k(ak, n: int):
    """``crop`` for real images given as full-plane Fourier arrays."""
    if ak.shape[-1] == n:
        return ak
    return jnp.fft.fft2(crop(jnp.fft.ifft2(ak).real, n))


def edge_taper(n: int, width: int, dtype=jnp.float32):
    """Separable raised-cosine taper of an n x n FFT-order stamp: 1 except in the outer ``width`` pixels of
    each side, where it falls to (just above) 0 at the last pixel.  90-degree symmetric."""
    h = (n - 1) // 2
    r = np.abs(np.fft.fftfreq(n) * n)
    x = np.clip((r - (h - width)) / (width + 1.0), 0.0, 1.0)
    t = 0.5 * (1.0 + np.cos(np.pi * x)) if width > 0 else np.ones(n)
    return jnp.asarray(np.outer(t, t), dtype)


def half_plane(a):
    """Columns 0..N//2 of FFT-order arrays (..., N, N): all of a real image's spectrum."""
    return a[..., :a.shape[-1] // 2 + 1]


def full_plane(h, n: int):
    """Inverse of ``half_plane`` for the spectrum of a real image (Hermitian symmetry):
    X(ky, kx) = conj X(-ky, -kx) fills columns N//2+1..N-1."""
    rows = ((-np.arange(n)) % n).astype(np.int32)
    cols = (n - np.arange(n // 2 + 1, n)).astype(np.int32)     # source columns n//2 .. 1
    right = jnp.conj(jnp.take(jnp.take(h, jnp.asarray(rows), axis=-2), jnp.asarray(cols), axis=-1))
    return jnp.concatenate([h, right], axis=-1)


def inner(a, b):
    """Real-space inner product of real images given as Fourier arrays (..., E, N, N), summed over epochs."""
    n2 = a.shape[-1] * a.shape[-2]
    return jnp.sum(a.real * b.real + a.imag * b.imag, axis=(-3, -2, -1)) / n2
