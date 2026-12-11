"""Differentiable HEALPix spherical harmonic transforms backed by ducc0 via jaxbind.

Provides spin-0 and spin-2 `alm2map`, `adjoint_alm2map`, `map2alm`, and
`adjoint_map2alm` as JAX functions with exact JVP and VJP, usable under
`jax.jit`, `jax.grad`, and `jax.vmap`.

All `alm` arrays use HEALPix m-major triangular packing (`m = 0..lmax`,
`l = m..lmax`) with `m = 0` modes real. Maps use HEALPix RING ordering.

HEALPix quadrature note
-----------------------
HEALPix pixel centers do not form an exact quadrature grid on the sphere, so
`Y^T W Y != I`, where `Y` is `alm2map`, `Y^T` is `adjoint_alm2map`, and `W` is
the diagonal quadrature weight matrix (uniform pixel area `4*pi / npix` by
default, or user-supplied ring/pixel weights). `map2alm` evaluates `niter`
steps of Richardson iteration:

    a_0 = Y^T (W m)
    a_k = a_{k-1} + Y^T (W (m - Y a_{k-1}))

Because `map2alm` is composed purely of linear `Y`, `Y^T`, and fixed diagonal
weights `W`, JAX computes the exact algebraic derivative (and adjoint) of the
evaluated discrete operator `M_k = sum_{j=0}^{niter} (I - Y^T W Y)^j Y^T W`,
at a reverse-pass cost of `niter + 1` syntheses and `niter` adjoint syntheses.
"""

from __future__ import annotations

from functools import lru_cache
import math

import ducc0
import jax
import jax.numpy as jnp
from jaxbind.contrib.jaxducc0 import get_healpix_sht
import numpy as np


def expand_ring_weights(nside: int, ring_weights: np.ndarray) -> np.ndarray:
    """Expand HEALPix `2 * nside` northern ring weights into full `(npix,)` quadrature weights."""
    ring_weights = np.asarray(ring_weights, dtype=np.float64).ravel()
    if ring_weights.shape[0] != 2 * nside:
        raise ValueError(f"Expected {2 * nside} ring weights, got {ring_weights.shape[0]}")
    npix = nside2npix(nside)
    om = 4.0 * math.pi / npix
    hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    nrings = len(hpx["ringstart"])
    out = np.empty(npix, dtype=np.float64)
    for r in range(nrings):
        idx = min(r, nrings - 1 - r)
        s, nphi = int(hpx["ringstart"][r]), int(hpx["nphi"][r])
        out[s : s + nphi] = om * (1.0 + ring_weights[idx])
    return out


def expand_pixel_weights(nside: int, compressed_weights: np.ndarray) -> np.ndarray:
    """Expand HEALPix 1/8th-octant compressed pixel weights into full `(npix,)` quadrature weights."""
    pw_comp = np.asarray(compressed_weights, dtype=np.float64).ravel()
    npix = nside2npix(nside)
    om = 4.0 * math.pi / npix
    hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    nrings = len(hpx["ringstart"])
    out = np.empty(npix, dtype=np.float64)
    pos = 0
    for r in range(2 * nside):
        nphi = int(hpx["nphi"][r])
        shifted = float(hpx["phi0"][r]) > 1e-12
        q = nphi // 4
        n_u = (q + 1) // 2 if shifted else (q // 2 + 1)
        vals = pw_comp[pos : pos + n_u]
        pos += n_u
        k = np.arange(q)
        idx = np.minimum(k, (q - 1 - k) if shifted else (q - k))
        ring_vals = np.tile(vals[idx], 4)
        s_n = int(hpx["ringstart"][r])
        out[s_n : s_n + nphi] = om * (1.0 + ring_vals)
        r_s = nrings - 1 - r
        if r_s != r:
            s_s = int(hpx["ringstart"][r_s])
            out[s_s : s_s + nphi] = om * (1.0 + ring_vals)
    if pos != pw_comp.shape[0]:
        raise ValueError(f"Compressed weight length {pw_comp.shape[0]} != expected {pos}")
    return out


def nalm(lmax: int, mmax: int | None = None) -> int:
    """Return the number of complex spherical harmonic coefficients."""
    if mmax is None:
        mmax = lmax
    return ((mmax + 1) * (mmax + 2)) // 2 + (mmax + 1) * (lmax - mmax)


def npix2nside(npix: int) -> int:
    """Return HEALPix nside from number of pixels."""
    nside_sq, rem = divmod(npix, 12)
    nside = math.isqrt(nside_sq)
    if rem != 0 or nside * nside != nside_sq or (nside & (nside - 1)) != 0 or nside < 1:
        raise ValueError(f"Invalid HEALPix npix={npix}")
    return nside


def nside2npix(nside: int) -> int:
    """Return number of pixels for a HEALPix nside."""
    return 12 * nside * nside


def alm_size_to_lmax(size: int) -> int:
    """Infer triangular lmax (mmax == lmax) from complex alm length."""
    # size = (lmax + 1) * (lmax + 2) // 2
    disc = 1 + 8 * size
    root = math.isqrt(disc)
    if root * root != disc or (root - 3) % 2 != 0:
        raise ValueError(f"alm length {size} does not match triangular (lmax+1)(lmax+2)/2")
    return (root - 3) // 2


@lru_cache(maxsize=64)
def alm_ell_m(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ell, m)` index arrays in HEALPix m-major ordering for `mmax == lmax`."""
    ells = []
    ms = []
    for m in range(lmax + 1):
        ls = np.arange(m, lmax + 1, dtype=np.int32)
        ells.append(ls)
        ms.append(np.full(ls.shape, m, dtype=np.int32))
    return np.concatenate(ells), np.concatenate(ms)


@lru_cache(maxsize=64)
def _cached_sht(nside: int, lmax: int, spin: int, nthreads: int):
    return get_healpix_sht(nside, lmax, lmax, spin=spin, nthreads=nthreads)


def _real_dtype(dtype) -> jnp.dtype:
    dtype = jnp.dtype(dtype)
    if dtype == jnp.complex64:
        return jnp.float32
    if dtype == jnp.complex128:
        return jnp.float64
    return dtype


def _complex_dtype(dtype) -> jnp.dtype:
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float32:
        return jnp.complex64
    if dtype == jnp.float64:
        return jnp.complex128
    return dtype


def complex_alm_to_real(alm: jax.Array, lmax: int) -> jax.Array:
    """Pack complex HEALPix `alm` into the isometric real vector expected by jaxbind.

    For `m = 0`, keeps `Re(alm)`. For `m > 0`, scales `(Re(alm), Im(alm))` by
    `sqrt(2)` and interleaves them so the Euclidean dot product on the packed
    real vector equals the spherical-harmonic inner product
    `sum_{l} a_{l0} b_{l0} + 2 sum_{m>0, l} Re(a_{lm}^* b_{lm})`.
    """
    rdtype = _real_dtype(alm.dtype)
    sqrt2 = jnp.asarray(math.sqrt(2.0), dtype=rdtype)
    m0 = jnp.real(alm[..., : lmax + 1]).astype(rdtype)
    mp = alm[..., lmax + 1 :]
    re = jnp.real(mp).astype(rdtype) * sqrt2
    im = jnp.imag(mp).astype(rdtype) * sqrt2
    mp_real = jnp.stack([re, im], axis=-1).reshape(alm.shape[:-1] + (-1,))
    return jnp.concatenate([m0, mp_real], axis=-1)


def real_to_complex_alm(realalm: jax.Array, lmax: int) -> jax.Array:
    """Unpack the isometric real vector back to complex HEALPix `alm`."""
    rdtype = _real_dtype(realalm.dtype)
    inv_sqrt2 = jnp.asarray(math.sqrt(0.5), dtype=rdtype)
    m0 = realalm[..., : lmax + 1]
    mp = realalm[..., lmax + 1 :].reshape(realalm.shape[:-1] + (-1, 2))
    m0_c = jax.lax.complex(m0, jnp.zeros_like(m0))
    mp_c = jax.lax.complex(mp[..., 0] * inv_sqrt2, mp[..., 1] * inv_sqrt2)
    return jnp.concatenate([m0_c, mp_c], axis=-1)


def alm_inner_product(a: jax.Array, b: jax.Array, lmax: int | None = None) -> jax.Array:
    """Real spherical-harmonic inner product `sum_{m=0} Re(a* b) + 2 sum_{m>0} Re(a* b)`."""
    if lmax is None:
        lmax = alm_size_to_lmax(a.shape[-1])
    m0 = jnp.sum(jnp.real(jnp.conj(a[..., : lmax + 1]) * b[..., : lmax + 1]))
    mp = jnp.sum(jnp.real(jnp.conj(a[..., lmax + 1 :]) * b[..., lmax + 1 :]))
    return m0 + 2.0 * mp


def almxfl(alm: jax.Array, fl: jax.Array, lmax: int | None = None) -> jax.Array:
    """Multiply HEALPix `alm` by an `ell`-dependent filter `fl`."""
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    ell, _ = alm_ell_m(lmax)
    fl = jnp.asarray(fl)
    if fl.shape[0] <= lmax:
        fl = jnp.pad(fl, (0, lmax + 1 - fl.shape[0]))
    return alm * fl[ell]


def alm2cl(
    alm1: jax.Array,
    alm2: jax.Array | None = None,
    lmax: int | None = None,
) -> jax.Array:
    """Compute angular power spectrum `C_ell` from HEALPix `alm` array(s)."""
    if alm2 is None:
        alm2 = alm1
    if lmax is None:
        lmax = alm_size_to_lmax(alm1.shape[-1])
    ell, m = alm_ell_m(lmax)
    weights = jnp.where(jnp.asarray(m) == 0, 1.0, 2.0)
    prod = jnp.real(jnp.conj(alm1) * alm2) * weights
    ell_idx = jnp.asarray(ell)
    denom = 2.0 * jnp.arange(lmax + 1, dtype=prod.dtype) + 1.0
    if prod.ndim == 1:
        return jax.ops.segment_sum(prod, ell_idx, num_segments=lmax + 1) / denom
    # Vectorize over leading axes
    flat = prod.reshape((-1, prod.shape[-1]))
    sums = jax.vmap(lambda x: jax.ops.segment_sum(x, ell_idx, num_segments=lmax + 1))(flat)
    return sums.reshape(prod.shape[:-1] + (lmax + 1,)) / denom


def _check_spin(spin: int) -> int:
    if spin not in (0, 2):
        raise ValueError(f"Only spin 0 and spin 2 are supported, got spin={spin}")
    return 1 if spin == 0 else 2


def alm2map(
    alm: jax.Array,
    nside: int,
    lmax: int | None = None,
    *,
    spin: int = 0,
    nthreads: int = 1,
) -> jax.Array:
    """Synthesize HEALPix RING map(s) from complex spherical harmonic coefficients.

    For `spin=0`, `alm` has shape `(nalm,)` and output has shape `(npix,)`.
    For `spin=2`, `alm` has shape `(2, nalm)` (`[E, B]`) and output has shape
    `(2, npix)` (`[Q, U]` / `[gamma1, gamma2]` in HEALPix convention).
    """
    ncomp = _check_spin(spin)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    squeeze = spin == 0 and alm.ndim == 1
    alm_2d = alm[None, :] if squeeze else alm
    if alm_2d.shape != (ncomp, nalm(lmax)):
        raise ValueError(f"Expected alm shape {(ncomp, nalm(lmax))}, got {alm_2d.shape}")

    realalm = complex_alm_to_real(alm_2d, lmax)
    sht = _cached_sht(nside, lmax, spin, nthreads)
    (maps,) = sht(realalm)
    return maps[0] if squeeze else maps


def adjoint_alm2map(
    maps: jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    nthreads: int = 1,
) -> jax.Array:
    """Exact spherical-harmonic adjoint of `alm2map` (`ducc0.sht.adjoint_synthesis`).

    Satisfies `<alm2map(a), m>_pix == <a, adjoint_alm2map(m)>_alm` to machine precision.
    For `spin=0`, `maps` has shape `(npix,)` and output has shape `(nalm,)`.
    For `spin=2`, `maps` has shape `(2, npix)` and output has shape `(2, nalm)`.
    """
    ncomp = _check_spin(spin)
    squeeze = spin == 0 and maps.ndim == 1
    maps_2d = maps[None, :] if squeeze else maps
    nside = npix2nside(maps_2d.shape[-1])
    if maps_2d.shape != (ncomp, nside2npix(nside)):
        raise ValueError(
            f"Expected map shape {(ncomp, nside2npix(nside))}, got {maps_2d.shape}"
        )

    n_real = 2 * nalm(lmax) - lmax - 1
    sht = _cached_sht(nside, lmax, spin, nthreads)
    sht_T = jax.linear_transpose(
        lambda r: sht(r)[0],
        jax.ShapeDtypeStruct((ncomp, n_real), maps_2d.dtype),
    )
    (realalm,) = sht_T(maps_2d)
    alm = real_to_complex_alm(realalm, lmax)
    return alm[0] if squeeze else alm


def _resolve_weights(npix: int, dtype, weights: jax.Array | None) -> jax.Array:
    if weights is None:
        return jnp.asarray(4.0 * math.pi / npix, dtype=dtype)
    return jnp.asarray(weights, dtype=dtype)


def map2alm(
    maps: jax.Array,
    lmax: int,
    *,
    spin: int = 0,
    niter: int = 3,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Analyze HEALPix RING map(s) into complex spherical harmonic coefficients.

    Uses `niter` Richardson iterations with quadrature weights `weights`
    (uniform `4*pi / npix` when `weights is None`). Matches `healpy.map2alm`
    for identical weights and iteration count.
    """
    _check_spin(spin)
    npix = maps.shape[-1]
    nside = npix2nside(npix)
    w = _resolve_weights(npix, maps.dtype, weights)

    alm = adjoint_alm2map(maps * w, lmax, spin=spin, nthreads=nthreads)
    for _ in range(niter):
        residual = maps - alm2map(alm, nside, lmax=lmax, spin=spin, nthreads=nthreads)
        alm = alm + adjoint_alm2map(residual * w, lmax, spin=spin, nthreads=nthreads)
    return alm


def adjoint_map2alm(
    alm: jax.Array,
    nside: int,
    lmax: int | None = None,
    *,
    spin: int = 0,
    niter: int = 3,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Exact adjoint of `map2alm` with respect to `<., .>_alm` and `<., .>_pix`.

    Satisfies `<map2alm(m), a>_alm == <m, adjoint_map2alm(a)>_pix` to machine precision.
    """
    _check_spin(spin)
    if lmax is None:
        lmax = alm_size_to_lmax(alm.shape[-1])
    npix = nside2npix(nside)
    rdtype = _real_dtype(alm.dtype)
    w = _resolve_weights(npix, rdtype, weights)

    # M_k = sum_{j=0}^{niter} R^j Y^T W  =>  M_k^T = W Y sum_{j=0}^{niter} R^j
    # where R = I - Y^T W Y is self-adjoint under <., .>_alm.
    r = alm
    acc = alm
    for _ in range(niter):
        proj = alm2map(r, nside, lmax=lmax, spin=spin, nthreads=nthreads)
        r = r - adjoint_alm2map(proj * w, lmax, spin=spin, nthreads=nthreads)
        acc = acc + r
    return alm2map(acc, nside, lmax=lmax, spin=spin, nthreads=nthreads) * w
