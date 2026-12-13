"""Clustered galaxy catalogues from spherical matter shells.

Turns the matter shells of a `narcissus` lightcone into the galaxy samples of a
3x2pt analysis. The expected count of galaxies per HEALPix pixel
(`expected_counts`) is a differentiable function of the matter field, the
galaxy bias, the redshift distribution `n(z)`, the magnification slope and the
visibility. `sample_galaxies` draws a discrete catalogue from it: Poisson
counts, positions either uniform within pixels or following the band-limited
field exactly (rejection against a per-pixel envelope), and true redshifts by
exact inversion of the shell-restricted `n(z)`. The catalogue can then be moved
to redshift space (`shell_velocities`, `observed_redshifts`) and lensed
(`lens_galaxies`: deflection, convergence, shear and magnification at each
galaxy's own redshift), and a halo-occupation prescription places central and
satellite galaxies in haloes drawn from the same shells
(`sample_halo_galaxies`).

Every random draw is driven by an explicit JAX PRNG key and is reproducible
independently of the number of threads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Callable, Literal, Sequence
import warnings

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from .theory import C_KMS, Cosmology, RadialWindow, comoving_distance, hubble_e, linear_growth

__all__ = [
    "ARCMIN2_SPHERE",
    "GalaxyCatalog",
    "LensedGalaxies",
    "restrict_nz",
    "effective_bias",
    "shell_average",
    "linear_bias",
    "loglinear_bias",
    "quadratic_bias",
    "tidal_field",
    "expected_counts",
    "sample_galaxies",
    "sample_redshifts",
    "sample_uniform_randoms",
    "shell_velocities",
    "observed_redshifts",
    "lens_galaxies",
    "HaloGalaxyCatalog",
    "sample_halo_galaxies",
]

ARCMIN2_SPHERE = (4.0 * math.pi) * (180.0 / math.pi) ** 2 * 3600.0
"""Solid angle of the full sphere in square arcminutes."""

BiasModel = Literal["linear", "loglinear", "quadratic"] | Callable[..., np.ndarray]
ShellParam = float | Callable[[np.ndarray], np.ndarray] | np.ndarray | jax.Array

_CHUNK = 1 << 20
_ENVELOPE_MARGIN = 1.25
_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)


@dataclass(frozen=True)
class GalaxyCatalog:
    """Galaxy catalogue drawn from lightcone matter shells.

    Attributes
    ----------
    ra, dec
        Positions in degrees (`ra` in `[0, 360)`, `dec` in `[-90, 90]`), shape `(N,)`.
    z
        True (cosmological) redshifts, shape `(N,)`.
    shell
        0-indexed matter shell each galaxy was drawn from, shape `(N,)`.
    shell_counts
        Number of galaxies drawn in each shell, shape `(S,)`.
    """

    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    shell: np.ndarray
    shell_counts: np.ndarray

    @property
    def size(self) -> int:
        return int(self.ra.shape[0])


@dataclass(frozen=True)
class HaloGalaxyCatalog(GalaxyCatalog):
    """Galaxy catalogue from a halo-occupation draw (`sample_halo_galaxies`).

    Attributes
    ----------
    central
        `True` for central galaxies, `False` for satellites, shape `(N,)`.
    halo
        Index of the host halo within this draw, shape `(N,)`.
    halo_mass
        Host halo mass `M_200m` in solar masses, shape `(N,)`.
    v_los
        Line-of-sight virial velocity in units of `c` (zero for centrals),
        shape `(N,)`; pass to `observed_redshifts` for fingers of god.
    """

    central: np.ndarray
    halo: np.ndarray
    halo_mass: np.ndarray
    v_los: np.ndarray


@dataclass(frozen=True)
class LensedGalaxies:
    """Lensing quantities at each galaxy's own source redshift (`lens_galaxies`).

    Attributes
    ----------
    ra, dec
        Observed (deflected) positions in degrees, shape `(N,)`.
    kappa
        Convergence, shape `(N,)`.
    gamma1, gamma2
        Shear components in the HEALPix spin-2 convention, shape `(N,)`.
    magnification
        `mu = 1 / ((1 - kappa)^2 - |gamma|^2)`, shape `(N,)`: multiply fluxes by
        `mu` and sizes by `sqrt(mu)`.
    """

    ra: np.ndarray
    dec: np.ndarray
    kappa: np.ndarray
    gamma1: np.ndarray
    gamma2: np.ndarray
    magnification: np.ndarray


# ---------------------------------------------------------------------------
# Redshift distributions per shell
# ---------------------------------------------------------------------------


def restrict_nz(
    z: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    shell: RadialWindow,
) -> tuple[np.ndarray, jax.Array]:
    """Restrict a redshift distribution to a shell window, `n_s(z) = W_s(z) n(z)`.

    Evaluates the product on the union of the `z` grid (inside the window
    support) and the window nodes `shell.za`, matching `glass.restrict`.
    Differentiable with respect to `nz`.

    Returns
    -------
    z_s, nz_s
        Union grid (NumPy) and restricted distribution on it (JAX if `nz` is JAX).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    za = np.asarray(shell.za, dtype=np.float64)
    wa = np.asarray(shell.wa, dtype=np.float64)
    in_shell = (z_arr >= za[0]) & (z_arr <= za[-1])
    z_union = np.unique(np.concatenate([za, z_arr[in_shell]]))
    w_union = np.interp(z_union, za, wa, left=0.0, right=0.0)
    if isinstance(nz, jax.Array):
        return z_union, jnp.interp(z_union, z_arr, nz, left=0.0, right=0.0) * w_union
    nz_union = np.interp(z_union, z_arr, np.asarray(nz, dtype=np.float64), left=0.0, right=0.0)
    return z_union, nz_union * w_union


def effective_bias(
    z: np.ndarray | jax.Array,
    bz: np.ndarray | jax.Array,
    shell: RadialWindow,
    *,
    nz: np.ndarray | jax.Array | None = None,
) -> float:
    """Window-averaged (and optionally `n(z)`-weighted) bias of a shell (`glass.effective_bias`)."""
    z_arr = np.asarray(z, dtype=np.float64)
    bz_arr = np.asarray(bz, dtype=np.float64)
    if nz is None:
        nz = np.ones_like(z_arr)
        za = np.asarray(shell.za, dtype=np.float64)
        z_arr = np.unique(np.concatenate([za, z_arr]))
        bz_arr = np.interp(z_arr, np.asarray(z, dtype=np.float64), bz_arr)
        nz = np.ones_like(z_arr)
    z_u, w_u = restrict_nz(z_arr, np.asarray(nz, dtype=np.float64), shell)
    norm = float(np.trapezoid(w_u, z_u))
    if norm <= 0.0:
        return float(np.interp(float(shell.zeff), z_arr, bz_arr))
    return float(np.trapezoid(np.interp(z_u, z_arr, bz_arr) * w_u, z_u) / norm)


def shell_average(
    param: ShellParam,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
) -> jax.Array:
    """Per-shell value of a redshift-dependent parameter, shape `(S,)`.

    A scalar is broadcast; a length-`S` array is returned as is; a callable
    `f(z)` is averaged over each shell with weight `n_s(z) = W_s(z) n(z)` (at the
    shell's effective redshift where `n_s` vanishes). Differentiable with respect
    to `nz`, to array values, and to any JAX parameters a callable closes over.
    """
    n_shells = len(shells)
    if callable(param):
        vals = []
        for sh in shells:
            z_s, nz_s = restrict_nz(z_nz, jnp.asarray(nz), sh)
            norm = jnp.trapezoid(nz_s, z_s)
            f_s = jnp.asarray(param(z_s))
            f_eff = jnp.asarray(param(np.asarray([float(sh.zeff)])))[0]
            safe = jnp.where(norm > 0.0, norm, 1.0)
            vals.append(jnp.where(norm > 0.0, jnp.trapezoid(f_s * nz_s, z_s) / safe, f_eff))
        return jnp.stack(vals)
    arr = jnp.asarray(param, dtype=jnp.result_type(float))
    if arr.ndim == 0:
        return jnp.full((n_shells,), arr)
    if arr.shape != (n_shells,):
        raise ValueError(f"Expected scalar, callable, or length-{n_shells} array; got shape {arr.shape}")
    return arr


def _shell_densities(
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float | jax.Array,
) -> jax.Array:
    """Surface density per shell `ngal * int n_s / sum_s int n_s` in arcmin^-2, shape `(S,)`."""
    nz_j = jnp.asarray(nz)
    weights = []
    for sh in shells:
        z_s, nz_s = restrict_nz(z_nz, nz_j, sh)
        weights.append(jnp.trapezoid(nz_s, z_s))
    w = jnp.stack(weights)
    return jnp.asarray(ngal) * w / jnp.sum(w)


# ---------------------------------------------------------------------------
# Bias models
# ---------------------------------------------------------------------------


def _xp(*arrays):
    return jnp if any(isinstance(a, jax.Array) for a in arrays) else np


def linear_bias(delta, b1):
    """Linear bias `delta_g = b1 * delta` (`glass.linear_bias`). Differentiable."""
    return b1 * delta


def loglinear_bias(delta, b1):
    """Log-linear bias `1 + delta_g = (1 + delta)^b1` (`glass.loglinear_bias`). Differentiable."""
    xp = _xp(delta, b1)
    return xp.expm1(b1 * xp.log1p(xp.maximum(delta, -1.0 + 1e-15)))


def quadratic_bias(delta, b1, b2, bs2=0.0, *, s2=None, delta2_mean=None, s2_mean=None):
    """Second-order local and tidal bias on a shell.

    `delta_g = b1 delta + (b2 / 2) (delta^2 - <delta^2>) + (bs2 / 2) (s^2 - <s^2>)`,
    where `s^2 = s_ab s_ab` is the squared traceless tidal tensor of the shell's
    angular density field (`tidal_field`). The means default to the averages
    of the given maps, so `<delta_g> = 0` over the full sky. Differentiable.

    Parameters
    ----------
    delta
        Matter overdensity, any shape.
    b1, b2, bs2
        Linear, quadratic and tidal bias coefficients.
    s2
        Squared tidal field `s^2` with the shape of `delta` (required when `bs2 != 0`).
    delta2_mean, s2_mean
        Means `<delta^2>` and `<s^2>` to subtract (default: the means of the inputs).
    """
    xp = _xp(delta, b1, b2, bs2, s2)
    d2m = xp.mean(delta * delta) if delta2_mean is None else delta2_mean
    out = b1 * delta + 0.5 * b2 * (delta * delta - d2m)
    if s2 is not None:
        s2m = xp.mean(s2) if s2_mean is None else s2_mean
        out = out + 0.5 * bs2 * (s2 - s2m)
    return out


def tidal_field(
    delta_alm: jax.Array,
    nside: int,
    *,
    lmax: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Squared traceless tidal field `s^2 = s_ab s_ab` of a shell, as a HEALPix RING map.

    With `nabla^2 phi = delta` on the sphere, `s_ab = (nabla_a nabla_b - g_ab nabla^2 / 2) phi`;
    its spin-2 components are half the shear field of a convergence equal to
    `delta`, so `s^2 = |gamma[delta]|^2 / 2` with
    `gamma_lm = -sqrt((l + 2)(l - 1) / (l (l + 1))) delta_lm`.
    Differentiable with respect to `delta_alm` (shape `(nalm,)`).
    """
    from . import lensing, sht

    if lmax is None:
        lmax = sht.alm_size_to_lmax(delta_alm.shape[-1])
    gamma_alm = lensing.kappa_alm_to_shear_alm(jnp.asarray(delta_alm), lmax=lmax)
    g = sht.alm2map(gamma_alm, nside, lmax=lmax, spin=2, nthreads=nthreads)
    return 0.5 * (g[0] * g[0] + g[1] * g[1])


def _resolve_bias_model(bias_model: BiasModel) -> Callable[..., np.ndarray]:
    if callable(bias_model):
        return bias_model
    models = {"linear": linear_bias, "loglinear": loglinear_bias, "quadratic": quadratic_bias}
    if bias_model not in models:
        raise ValueError(f"bias_model must be one of {sorted(models)} or callable; got {bias_model!r}")
    return models[bias_model]


def _bias_params(bias, shells, z_nz, nz) -> jax.Array:
    """Per-shell bias parameters `(S, k)` from a parameter or a tuple of `k` parameters."""
    params = bias if isinstance(bias, tuple) else (bias,)
    return jnp.stack([shell_average(p, shells, z_nz, nz) for p in params], axis=1)


# ---------------------------------------------------------------------------
# Expected counts
# ---------------------------------------------------------------------------


def _count_factor(xp, delta, params, model, *, s2=None, means=None, kappa=None, c_mag=None, vis=None):
    """`max(1 + delta_g, 0) * max(1 + c_mag kappa, 0) * vis` for one shell."""
    if model is quadratic_bias:
        dg = model(delta, *params, s2=s2, delta2_mean=means[0], s2_mean=means[1])
    else:
        dg = model(delta, *params)
        if means is not None:
            dg = dg - means[0]
    fac = xp.maximum(1.0 + dg, 0.0)
    if kappa is not None:
        fac = fac * xp.maximum(1.0 + c_mag * kappa, 0.0)
    if vis is not None:
        fac = fac * xp.maximum(vis, 0.0)
    return fac


def expected_counts(
    deltas: jax.Array,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float | jax.Array,
    *,
    bias: ShellParam | tuple[ShellParam, ...] = 1.0,
    bias_model: BiasModel = "linear",
    tidal: jax.Array | None = None,
    kappa: jax.Array | None = None,
    mag_alpha: ShellParam | None = None,
    visibility: jax.Array | None = None,
    remove_monopole: bool = False,
) -> jax.Array:
    """Expected number of galaxies per HEALPix pixel in each shell. Differentiable.

    `lambda_s(p) = nbar_s A_pix max(1 + delta_g,s(p), 0) max(1 + 2 (alpha_s - 1) kappa_s(p), 0) vis(p)`,
    with `nbar_s = ngal int n_s(z) dz / sum_s int n_s(z) dz`, `A_pix` the pixel
    area in arcmin^2 and `delta_g,s` the bias model applied to shell `s`.
    Summing over shells gives the expected count map of the whole sample.
    The draw in `sample_galaxies` is Poisson in exactly this quantity.

    Differentiable (JAX) with respect to `deltas`, `nz`, `ngal`, bias
    parameters (arrays, or JAX parameters a callable closes over), `tidal`,
    `kappa`, `mag_alpha` and `visibility`.

    Parameters
    ----------
    deltas
        Matter overdensity HEALPix RING maps, shape `(S, npix)`.
    shells
        `S` radial windows (`theory.RadialWindow`).
    z_nz, nz
        Redshift grid and distribution `n(z)` (any normalisation).
    ngal
        Total surface density of the sample over the full sky in arcmin^-2.
    bias
        Bias parameter(s), each a scalar, a callable `b(z)` (averaged over each
        shell with `n_s(z)`), or a length-`S` array. A tuple gives several
        parameters, e.g. `(b1, b2, bs2)` for `"quadratic"`.
    bias_model
        `"linear"`, `"loglinear"`, `"quadratic"` (`quadratic_bias`), or a
        callable `f(delta, *params)` returning `delta_g`.
    tidal
        Squared tidal fields `s^2` per shell, shape `(S, npix)` (`tidal_field`),
        for the `"quadratic"` model's tidal term.
    kappa
        Convergence per shell, shape `(S, npix)`, for magnification of the counts.
    mag_alpha
        Magnification slope `alpha` (counts scale as `1 + 2 (alpha - 1) kappa`;
        `2 (alpha - 1) = 5 s - 2`); scalar, callable or length-`S` array.
    visibility
        Visibility in `[0, 1]`, shape `(npix,)` or `(S, npix)`.
    remove_monopole
        Subtract the full-sky mean of `delta_g` in each shell (`glass.positions_from_delta`).

    Returns
    -------
    lam
        Expected counts, shape `(S, npix)`.
    """
    deltas = jnp.asarray(deltas)
    n_shells, npix = deltas.shape
    nbar = _shell_densities(shells, z_nz, nz, ngal) * (ARCMIN2_SPHERE / npix)
    params = _bias_params(bias, shells, z_nz, nz)
    model = _resolve_bias_model(bias_model)
    c_mag = None if mag_alpha is None else 2.0 * (shell_average(mag_alpha, shells, z_nz, nz) - 1.0)
    vis = None if visibility is None else jnp.asarray(visibility)
    out = []
    for s in range(n_shells):
        d = deltas[s]
        s2 = None if tidal is None else jnp.asarray(tidal)[s]
        if model is quadratic_bias:
            means = (jnp.mean(d * d), None if s2 is None else jnp.mean(s2))
        elif remove_monopole:
            means = (jnp.mean(model(d, *params[s])),)
        else:
            means = None
        fac = _count_factor(
            jnp,
            d,
            params[s],
            model,
            s2=s2,
            means=means,
            kappa=None if kappa is None else jnp.asarray(kappa)[s],
            c_mag=None if c_mag is None else c_mag[s],
            vis=None if vis is None else (vis[s] if vis.ndim == 2 else vis),
        )
        out.append(nbar[s] * fac)
    return jnp.stack(out)


# ---------------------------------------------------------------------------
# Discrete draws
# ---------------------------------------------------------------------------


def _seed_words(key: jax.Array) -> tuple[int, ...]:
    return tuple(int(w) for w in np.asarray(jax.random.bits(key, shape=(4,), dtype=jnp.uint32)))


def _generator(words: tuple[int, ...], *spawn: int) -> np.random.Generator:
    return np.random.Generator(np.random.SFC64(np.random.SeedSequence(words, spawn_key=spawn)))


def _parallel(fn, items, nthreads: int) -> list:
    if nthreads <= 1 or len(items) <= 1:
        return [fn(it) for it in items]
    with ThreadPoolExecutor(nthreads) as ex:
        return list(ex.map(fn, items))


def _chunks(n: int) -> list[tuple[int, int, int]]:
    return [(c, i, min(i + _CHUNK, n)) for c, i in enumerate(range(0, n, _CHUNK))]


def _pix_to_radec(
    nside: int, ipix: np.ndarray, u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map RING pixels and in-pixel face coordinates `(u, v)` in `[0, 1)` to `(ra, dec)` degrees.

    The HEALPix projection is equal-area in face coordinates, so uniform `(u, v)`
    gives positions uniform in solid angle inside the pixel.
    """
    n = ipix.shape[0]
    if n == 0:
        return np.empty(0), np.empty(0)
    xyf = ducc0.healpix.Healpix_Base(int(nside), "RING").pix2xyf(ipix)
    x = xyf[:, 0] + u
    y = xyf[:, 1] + v
    face = xyf[:, 2]
    jr = _JRLL[face] * nside - x - y
    jp = _JPLL[face]
    cos_th = np.empty(n)
    phi = np.empty(n)
    north = jr < nside
    south = jr > 3 * nside
    eq = ~(north | south)
    if np.any(north):
        r = jr[north]
        cos_th[north] = 1.0 - r * r / (3.0 * nside * nside)
        phi[north] = (0.25 * math.pi) * (jp[north] + (x[north] - y[north]) / r)
    if np.any(eq):
        cos_th[eq] = (2.0 * nside - jr[eq]) * (2.0 / (3.0 * nside))
        phi[eq] = (0.25 * math.pi / nside) * (jp[eq] * nside + (x[eq] - y[eq]))
    if np.any(south):
        r = 4 * nside - jr[south]
        cos_th[south] = -1.0 + r * r / (3.0 * nside * nside)
        phi[south] = (0.25 * math.pi) * (jp[south] + (x[south] - y[south]) / r)
    ra = np.degrees(np.mod(phi, 2.0 * math.pi))
    dec = np.degrees(np.arcsin(np.clip(cos_th, -1.0, 1.0)))
    return ra, dec


def _draw_in_pixels(rate_fn, npix: int, words: tuple[int, ...], stream: tuple[int, ...], nthreads: int):
    """Poisson counts per pixel at `rate_fn(i, j)` and uniform positions inside each pixel.

    Returns `(ipix, ra, dec, u)` with one extra uniform `u` per point (for thinning).
    """
    nside = int(round(math.sqrt(npix / 12.0)))

    def work(chunk):
        c, i, j = chunk
        rng = _generator(words, *stream, c)
        counts = rng.poisson(rate_fn(i, j))
        nzp = np.flatnonzero(counts)
        ipix = np.repeat(nzp + i, counts[nzp])
        uvw = rng.random((3, ipix.shape[0]))
        ra, dec = _pix_to_radec(nside, ipix, uvw[0], uvw[1])
        return ipix, ra, dec, uvw[2]

    parts = _parallel(work, _chunks(npix), nthreads)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def _neighbour_max(values: np.ndarray, nthreads: int) -> np.ndarray:
    """Maximum of a RING map over each pixel and its (up to 8) neighbours."""
    npix = values.shape[0]
    hb = ducc0.healpix.Healpix_Base(int(round(math.sqrt(npix / 12.0))), "RING")

    def work(chunk):
        _, i, j = chunk
        nb = hb.neighbors(np.arange(i, j, dtype=np.int64))
        vals = values[np.where(nb >= 0, nb, np.arange(i, j)[:, None])]
        return np.maximum(values[i:j], vals.max(axis=1))

    return np.concatenate(_parallel(work, _chunks(npix), nthreads))


def _pdf_tables(z: np.ndarray, pdf: np.ndarray):
    z = np.asarray(z, dtype=np.float64)
    p = np.maximum(np.asarray(pdf, dtype=np.float64), 0.0)
    seg = 0.5 * (p[:-1] + p[1:]) * np.diff(z)
    total = float(np.sum(seg))
    if total <= 0.0:
        raise ValueError("PDF integral must be strictly positive")
    cdf = np.concatenate([[0.0], np.cumsum(seg / total)])
    cdf[-1] = 1.0
    return z, p, seg / total, cdf


def _invert_piecewise_linear(u: np.ndarray, tables) -> np.ndarray:
    """Exact inverse CDF of a piecewise-linear PDF at uniforms `u`."""
    z, p, area, cdf = tables
    dz = np.diff(z)
    idx = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, len(dz) - 1)
    a = area[idx]
    t = np.clip(np.where(a > 0.0, (u - cdf[idx]) / np.where(a > 0.0, a, 1.0), 0.0), 0.0, 1.0)
    p0 = p[idx]
    p1 = p[idx + 1]
    # Root of (p1 - p0) s^2 + 2 p0 s - t (p0 + p1) = 0, stable at p0 == p1 and p0 == 0
    denom = p0 + np.sqrt(np.maximum(p0 * p0 + t * (p1 * p1 - p0 * p0), 0.0))
    s = np.where(denom > 0.0, t * (p0 + p1) / np.where(denom > 0.0, denom, 1.0), t)
    return z[idx] + s * dz[idx]


def _draw_redshifts(n: int, tables, words, stream, nthreads: int) -> np.ndarray:
    def work(chunk):
        c, i, j = chunk
        return _invert_piecewise_linear(_generator(words, *stream, c).random(j - i), tables)

    if n == 0:
        return np.empty(0)
    return np.concatenate(_parallel(work, _chunks(n), nthreads))


def sample_redshifts(
    count: int,
    z: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    key: jax.Array,
    *,
    nthreads: int = 1,
) -> np.ndarray:
    """Draw `count` redshifts from the piecewise-linear distribution `(z, nz)` by exact inversion."""
    tables = _pdf_tables(np.asarray(z), np.asarray(nz))
    return _draw_redshifts(int(count), tables, _seed_words(key), (0,), nthreads)


def _healpix_values(maps: np.ndarray | None, s: int) -> np.ndarray | None:
    if maps is None:
        return None
    return maps[s] if maps.ndim == 2 else maps


def sample_galaxies(
    deltas: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float,
    key: jax.Array,
    *,
    bias: ShellParam | tuple[ShellParam, ...] = 1.0,
    bias_model: BiasModel = "linear",
    tidal: np.ndarray | None = None,
    kappa_shells: np.ndarray | jax.Array | None = None,
    mag_alpha: ShellParam | None = None,
    visibility: np.ndarray | jax.Array | None = None,
    remove_monopole: bool = False,
    delta_alm: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
) -> GalaxyCatalog:
    """Draw a clustered galaxy catalogue with true redshifts from matter shells.

    Galaxy counts are Poisson in the expected counts of `expected_counts` (same
    arguments). Positions are uniform within each HEALPix pixel unless
    `delta_alm` is given, in which case they follow the band-limited field
    exactly: candidates are drawn at an envelope rate (1.25 times the largest
    expected count among the pixel and its neighbours) and kept with
    probability `lambda(x) / envelope`, where `lambda(x)` uses the matter field
    synthesised at the candidate's exact position. True redshifts are drawn
    from each shell's `n_s(z) = W_s(z) n(z)` by exact inversion.

    Not differentiable (discrete draws); see `expected_counts` for the
    differentiable path. Reproducible for a given `key` at any `nthreads`.

    Parameters
    ----------
    deltas, shells, z_nz, nz, ngal, bias, bias_model, tidal, visibility, remove_monopole
        As in `expected_counts`.
    key
        JAX PRNG key.
    kappa_shells, mag_alpha
        Convergence maps `(S, npix)` and magnification slope, as `kappa` and
        `mag_alpha` in `expected_counts`.
    delta_alm
        Harmonic coefficients of `deltas`, shape `(S, nalm)`. When given, the
        matter field is evaluated at each candidate's exact position (the
        other fields at its pixel) and positions carry no pixel window.
    nthreads
        Threads for the draws and transforms.

    Returns
    -------
    GalaxyCatalog
    """
    deltas_np = np.asarray(deltas)
    n_shells, npix = deltas_np.shape
    if len(shells) != n_shells:
        raise ValueError(f"Expected {n_shells} shells, got {len(shells)}")
    nbar = np.asarray(_shell_densities(shells, z_nz, nz, ngal)) * (ARCMIN2_SPHERE / npix)
    params = np.asarray(_bias_params(bias, shells, z_nz, nz))
    model = _resolve_bias_model(bias_model)
    c_mag = None if mag_alpha is None else 2.0 * (np.asarray(shell_average(mag_alpha, shells, z_nz, nz)) - 1.0)
    kappa_np = None if kappa_shells is None else np.asarray(kappa_shells)
    vis_np = None if visibility is None else np.asarray(visibility)
    tidal_np = None if tidal is None else np.asarray(tidal)
    alm_np = None if delta_alm is None else np.asarray(delta_alm)
    words = _seed_words(key)

    out_ra, out_dec, out_z = [], [], []
    shell_counts = np.zeros(n_shells, dtype=np.int64)
    for s in range(n_shells):
        if nbar[s] <= 0.0:
            out_ra.append(np.empty(0)), out_dec.append(np.empty(0)), out_z.append(np.empty(0))
            continue
        d_s = deltas_np[s]
        s2_s = None if tidal_np is None else tidal_np[s]
        k_s = None if kappa_np is None else kappa_np[s]
        v_s = _healpix_values(vis_np, s)
        means = _shell_means(model, d_s, params[s], s2_s, remove_monopole, nthreads)
        cm = None if c_mag is None else float(c_mag[s])

        def factor(delta, sel, _s2=s2_s, _k=k_s, _v=v_s, _p=params[s], _m=means, _cm=cm):
            # `sel` is a pixel slice or an array of pixel indices
            return _count_factor(
                np,
                delta.astype(np.float64, copy=False),
                tuple(_p),
                model,
                s2=None if _s2 is None else _s2[sel],
                means=_m,
                kappa=None if _k is None else _k[sel],
                c_mag=_cm,
                vis=None if _v is None else _v[sel],
            )

        def lam_pix(i, j, _d=d_s, _n=nbar[s], _f=factor):
            return _n * _f(_d[i:j], slice(i, j))

        if alm_np is None:
            _, ra, dec, _ = _draw_in_pixels(lam_pix, npix, words, (s, 0), nthreads)
        else:
            ra, dec = _thin_to_field(lam_pix, factor, nbar[s], alm_np[s], npix, words, s, nthreads)
        z_s, nz_s = restrict_nz(z_nz, np.asarray(nz, dtype=np.float64), shells[s])
        z_draw = _draw_redshifts(ra.shape[0], _pdf_tables(z_s, nz_s), words, (s, 1), nthreads)
        out_ra.append(ra), out_dec.append(dec), out_z.append(z_draw)
        shell_counts[s] = ra.shape[0]

    return GalaxyCatalog(
        ra=np.concatenate(out_ra),
        dec=np.concatenate(out_dec),
        z=np.concatenate(out_z),
        shell=np.repeat(np.arange(n_shells, dtype=np.int32), shell_counts),
        shell_counts=shell_counts,
    )


def _alm_lmax(nalm: int) -> int:
    return int(round((math.sqrt(8 * nalm + 1) - 3) / 2))


def _shell_means(model, delta, params, s2, remove_monopole: bool, nthreads: int):
    """Full-sky means the bias model subtracts, computed in threaded chunks."""

    def chunk_sum(fn):
        n = delta.shape[0]
        return float(sum(_parallel(lambda ch: float(np.sum(fn(ch[1], ch[2]))), _chunks(n), nthreads))) / n

    if model is quadratic_bias:
        d2 = chunk_sum(lambda i, j: delta[i:j].astype(np.float64) ** 2)
        s2m = None if s2 is None else chunk_sum(lambda i, j: s2[i:j].astype(np.float64))
        return (d2, s2m)
    if remove_monopole:
        return (chunk_sum(lambda i, j: model(delta[i:j].astype(np.float64), *params)),)
    return None


def _thin_to_field(lam_pix, factor, nbar, alm, npix, words, s, nthreads):
    """Positions following the band-limited field: envelope draw, then rejection."""
    lam_map = np.concatenate(_parallel(lambda ch: lam_pix(ch[1], ch[2]), _chunks(npix), nthreads))
    envelope = _ENVELOPE_MARGIN * _neighbour_max(lam_map, nthreads)
    del lam_map
    ipix, ra, dec, u = _draw_in_pixels(lambda i, j: envelope[i:j], npix, words, (s, 0), nthreads)
    loc = np.column_stack([np.radians(90.0 - dec), np.radians(ra)])
    d_pts = ducc0.sht.synthesis_general(
        alm=np.asarray(alm, dtype=np.complex128)[None],
        spin=0,
        lmax=_alm_lmax(alm.shape[-1]),
        loc=loc,
        epsilon=1e-7,
        nthreads=nthreads,
    )[0]
    del loc
    lam_pts = nbar * factor(d_pts, ipix)
    env_pts = envelope[ipix]
    over = int(np.count_nonzero(lam_pts > env_pts))
    if over:
        warnings.warn(
            f"shell {s}: {over} of {ipix.size} candidates exceed their envelope; "
            "their acceptance is capped at 1",
            stacklevel=3,
        )
    keep = u * env_pts < lam_pts
    return ra[keep], dec[keep]


def sample_uniform_randoms(
    ngal: float,
    key: jax.Array,
    *,
    visibility: np.ndarray | jax.Array | None = None,
    z_nz: np.ndarray | jax.Array | None = None,
    nz: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Unclustered random positions `(ra, dec)` in degrees and optional redshifts.

    With a HEALPix `visibility` map, the counts are Poisson in
    `ngal * A_pix * visibility` with uniform positions inside each pixel;
    otherwise positions are uniform over the sphere.
    """
    words = _seed_words(key)
    if visibility is None:
        rng = _generator(words, 0)
        n_tot = int(rng.poisson(ARCMIN2_SPHERE * float(ngal)))
        ra = rng.uniform(0.0, 360.0, size=n_tot)
        dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n_tot)))
    else:
        vis = np.asarray(visibility)
        npix = vis.shape[0]
        nbar = ARCMIN2_SPHERE / npix * float(ngal)
        _, ra, dec, _ = _draw_in_pixels(
            lambda i, j: nbar * np.maximum(vis[i:j].astype(np.float64), 0.0), npix, words, (0,), nthreads
        )
    if z_nz is None or nz is None:
        return ra, dec, None
    tables = _pdf_tables(np.asarray(z_nz), np.asarray(nz))
    return ra, dec, _draw_redshifts(ra.shape[0], tables, words, (1,), nthreads)


# ---------------------------------------------------------------------------
# Fields along the line of sight: velocities, lensing
# ---------------------------------------------------------------------------


def _radial_basis(shells: Sequence[RadialWindow], z: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition-of-unity weights `B_i(z) = W_i(z) / sum_j W_j(z)` as `(index, weight)` per shell.

    For triangular windows (`theory.linear_windows`) this is linear interpolation
    between the shells' effective redshifts.
    """
    z = np.asarray(z, dtype=np.float64)
    total = np.zeros_like(z)
    raw = []
    for sh in shells:
        za = np.asarray(sh.za, dtype=np.float64)
        idx = np.flatnonzero((z > za[0]) & (z < za[-1]) | (z == float(sh.zeff)))
        w = np.interp(z[idx], za, np.asarray(sh.wa, dtype=np.float64), left=0.0, right=0.0)
        total[idx] += w
        raw.append((idx, w))
    return [(idx, np.where(total[idx] > 0.0, w / np.where(total[idx] > 0.0, total[idx], 1.0), 0.0)) for idx, w in raw]


def _synthesis_at(alm: np.ndarray, spin: int, ra: np.ndarray, dec: np.ndarray, nthreads: int) -> np.ndarray:
    """Evaluate `alm` (`(ncomp, nalm)`) at `(ra, dec)` degrees with no pixel window."""
    if ra.shape[0] == 0:
        return np.zeros((alm.shape[0], 0))
    loc = np.column_stack([np.radians(90.0 - dec), np.radians(np.mod(ra, 360.0))])
    return ducc0.sht.synthesis_general(
        alm=np.ascontiguousarray(alm, dtype=np.complex128),
        spin=spin,
        lmax=_alm_lmax(alm.shape[-1]),
        loc=loc,
        epsilon=1e-8,
        nthreads=nthreads,
    )


def _interpolate_shells(alm_fn, shells, ra, dec, z, ncomp: int, nthreads: int) -> np.ndarray:
    """`sum_i B_i(z) F_i(ra, dec)` for shell fields given as `alm_fn(i) -> (spin, alm)`."""
    out = np.zeros((ncomp, ra.shape[0]))
    for i, (idx, w) in enumerate(_radial_basis(shells, z)):
        if idx.size == 0:
            continue
        spin, alm = alm_fn(i)
        out[:, idx] += w * _synthesis_at(alm, spin, ra[idx], dec[idx], nthreads)
    return out


def _background(cosmo: Cosmology, z: np.ndarray):
    """Comoving distance (Mpc), growth `D`, growth rate `f` and `H / c` (Mpc^-1) on `z`."""
    zj = jnp.asarray(z, dtype=jnp.float64)
    chi = np.asarray(comoving_distance(cosmo, zj), dtype=np.float64)
    growth = np.asarray(linear_growth(cosmo, zj), dtype=np.float64)
    eps = 1e-4
    lna = -np.log1p(z)
    d_hi = np.asarray(linear_growth(cosmo, jnp.asarray(np.expm1(-(lna + eps)))), dtype=np.float64)
    d_lo = np.asarray(linear_growth(cosmo, jnp.asarray(np.expm1(-(lna - eps)))), dtype=np.float64)
    rate = (np.log(d_hi) - np.log(d_lo)) / (2.0 * eps)
    h_over_c = np.asarray(hubble_e(cosmo, zj), dtype=np.float64) * (100.0 * float(cosmo.h) / C_KMS)
    return chi, growth, rate, h_over_c


def _power_integrals(x0: np.ndarray, x1: np.ndarray, n: np.ndarray) -> np.ndarray:
    """`int_x0^x1 x^n dx` for each segment (columns) and power (rows)."""
    n = n[:, None]
    np1 = n + 1.0
    safe = np.where(np1 == 0.0, 1.0, np1)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        val = (x1[None, :] ** np1 - x0[None, :] ** np1) / safe
    return np.where(np1 == 0.0, np.log(x1 / x0)[None, :], val)


def _velocity_kernel(shells, cosmo: Cosmology, lmax: int, n_grid: int = 4096) -> np.ndarray:
    """Linear map `K[l, t, i]` from shell overdensities `delta_i,lm` to `v_r / c` at node `t`."""
    za = np.concatenate([np.asarray(sh.za, dtype=np.float64) for sh in shells])
    z_grid = np.linspace(za.min(), za.max(), n_grid)
    zeff = np.array([float(sh.zeff) for sh in shells])
    z_all = np.unique(np.concatenate([z_grid, zeff]))
    chi, growth, rate, h_over_c = _background(cosmo, z_all)
    basis = np.zeros((len(shells), z_all.size))
    for i, (idx, w) in enumerate(_radial_basis(shells, z_all)):
        basis[i, idx] = w
    g = basis / growth[None, :]  # delta(chi', t) = D_t sum_i delta_i B_i(chi') / D(chi')
    ell = np.arange(lmax + 1, dtype=np.float64)
    kern = np.zeros((lmax + 1, len(shells), len(shells)))
    for t, zt in enumerate(zeff):
        k = int(np.searchsorted(z_all, zt))
        chi_t = chi[k]
        x = chi / chi_t
        x0, x1 = x[:-1], x[1:]
        slope = (g[:, 1:] - g[:, :-1]) / (x1 - x0)
        icpt = g[:, :-1] - slope * x0
        inner = np.arange(x0.size) < k
        # x < 1: (l + 1) / (2l + 1) int x^(l+2) g dx ; x > 1: -l / (2l + 1) int x^(1-l) g dx
        pa = _power_integrals(x0[inner], x1[inner], ell + 2.0)
        pa1 = _power_integrals(x0[inner], x1[inner], ell + 3.0)
        pb = _power_integrals(x0[~inner], x1[~inner], 1.0 - ell)
        pb1 = _power_integrals(x0[~inner], x1[~inner], 2.0 - ell)
        ia = pa @ icpt[:, inner].T + pa1 @ slope[:, inner].T
        ib = pb @ icpt[:, ~inner].T + pb1 @ slope[:, ~inner].T
        dphi = chi_t * growth[k] * (((ell + 1.0) / (2.0 * ell + 1.0))[:, None] * ia - (ell / (2.0 * ell + 1.0))[:, None] * ib)
        a_t = 1.0 / (1.0 + zt)
        kern[:, t, :] = -a_t * h_over_c[k] * rate[k] * dphi
    return kern


def shell_velocities(
    delta_alm: jax.Array,
    shells: Sequence[RadialWindow],
    cosmo: Cosmology,
    *,
    lmax: int | None = None,
) -> jax.Array:
    """Linear-theory radial peculiar velocity `v_r / c` at each shell's effective redshift.

    The shells define a three-dimensional overdensity
    `delta(chi, n) = sum_i delta_i(n) B_i(chi)` (`B_i` the shell windows
    normalised to sum to one; linear interpolation in redshift for triangular
    windows), evolved to a common time with the linear growth factor. The
    velocity potential solves `nabla^2 Phi = delta` with the radial Green's
    function `-r_<^l / ((2l + 1) r_>^(l + 1))` for each multipole, integrated
    exactly over the piecewise-linear profile, and
    `v_r = -a H f d Phi / d chi`. Positive `v_r` is away from the observer.

    Differentiable with respect to `delta_alm` (the map is linear); not with
    respect to the cosmology.

    Parameters
    ----------
    delta_alm
        Shell overdensity harmonic coefficients, shape `(S, nalm)`.
    shells
        The `S` radial windows of the shells.
    cosmo
        Cosmology for distances, growth and expansion rate.
    lmax
        Band limit of the velocity field (default: that of `delta_alm`).

    Returns
    -------
    v_alm
        Harmonic coefficients of `v_r / c` at each shell's effective redshift,
        shape `(S, nalm(lmax))`.
    """
    from . import sht

    delta_alm = jnp.asarray(delta_alm)
    lmax_in = sht.alm_size_to_lmax(delta_alm.shape[-1])
    lmax = lmax_in if lmax is None else int(lmax)
    if lmax < lmax_in:
        ell_in, m_in = sht.alm_ell_m(lmax_in)
        delta_alm = delta_alm[:, np.flatnonzero(ell_in <= lmax)]
    kern = _velocity_kernel(shells, cosmo, lmax)
    ell_idx, _ = sht.alm_ell_m(lmax)
    n_shells = len(shells)
    rows = []
    for t in range(n_shells):
        acc = jnp.zeros(delta_alm.shape[-1], dtype=delta_alm.dtype)
        scale = np.max(np.abs(kern[:, t, :]))
        for i in range(n_shells):
            if np.max(np.abs(kern[:, t, i])) > 1e-12 * scale:
                acc = acc + jnp.asarray(kern[ell_idx, t, i]) * delta_alm[i]
        rows.append(acc)
    return jnp.stack(rows)


def observed_redshifts(
    z: np.ndarray,
    ra: np.ndarray,
    dec: np.ndarray,
    v_alm: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    *,
    v_los: np.ndarray | None = None,
    nthreads: int = 1,
) -> np.ndarray:
    """Redshift-space (observed) redshifts `1 + z_obs = (1 + z)(1 + v_r / c)`.

    The radial velocity at each galaxy is the shell velocity field
    (`shell_velocities`) evaluated at its exact position and interpolated
    between shells with the same radial basis, plus an optional extra
    line-of-sight velocity `v_los` (in units of `c`, per galaxy), such as the
    virial motions of satellites (`HaloGalaxyCatalog.v_los`) that produce
    fingers of god.

    Not differentiable (evaluation at discrete positions).
    """
    z = np.asarray(z, dtype=np.float64)
    v_np = np.asarray(v_alm)
    v = _interpolate_shells(
        lambda i: (0, v_np[i][None]),
        shells,
        np.asarray(ra, dtype=np.float64),
        np.asarray(dec, dtype=np.float64),
        z,
        1,
        nthreads,
    )[0]
    if v_los is not None:
        v = v + np.asarray(v_los, dtype=np.float64)
    return (1.0 + z) * (1.0 + v) - 1.0


def _displace(ra: np.ndarray, dec: np.ndarray, a_theta: np.ndarray, a_phi: np.ndarray):
    """Move points along great circles by the angle `|a|` (radians) towards `(a_theta, a_phi)`."""
    th = np.radians(90.0 - dec)
    ph = np.radians(ra)
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    d = np.hypot(a_theta, a_phi)
    sinc = np.where(d > 0.0, np.sin(d) / np.where(d > 0.0, d, 1.0), 1.0)
    cd = np.cos(d)
    x = cd * st * cp + sinc * (a_theta * ct * cp - a_phi * sp)
    y = cd * st * sp + sinc * (a_theta * ct * sp + a_phi * cp)
    zc = cd * ct - sinc * a_theta * st
    ra_new = np.degrees(np.mod(np.arctan2(y, x), 2.0 * math.pi))
    dec_new = np.degrees(np.arcsin(np.clip(zc / np.sqrt(x * x + y * y + zc * zc), -1.0, 1.0)))
    return ra_new, dec_new


def lens_galaxies(
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    kappa_alm: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    *,
    nthreads: int = 1,
) -> LensedGalaxies:
    """Lens each galaxy by the convergence of its own source redshift.

    `kappa_alm[i]` is the Born convergence for sources at shell `i`'s effective
    redshift (`lensing.born_convergence` maps, then `lensing.kappa_to_alm`);
    the fields at a galaxy are interpolated between shells with the radial
    basis of `shell_velocities`. From the lensing potential
    `psi_lm = -2 kappa_lm / (l (l + 1))`, the deflection `alpha = grad psi` moves
    the unlensed position `beta` to `theta = beta + alpha(beta)` along a great
    circle (first order in the deflection, which reproduces the `1 - 2 kappa`
    dilution of number density). Convergence and shear are evaluated at
    `beta`; `mu = 1 / ((1 - kappa)^2 - |gamma|^2)`.

    For a flux-limited sample, draw galaxies deeper than the limit, multiply
    fluxes by `mu` (and sizes by `sqrt(mu)`), and apply the cut: the counts
    then carry magnification bias with the sample's own slope.

    Not differentiable (evaluation at discrete positions).
    """
    from . import lensing, sht

    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    k_np = np.asarray(kappa_alm)
    lmax = _alm_lmax(k_np.shape[-1])
    ell_idx, _ = sht.alm_ell_m(lmax)
    ell = np.arange(lmax + 1, dtype=np.float64)
    shear_fl = np.asarray(lensing.kappa_to_shear_factor(lmax))[ell_idx]
    # spin-1 E-mode of grad(psi) is sqrt(l (l + 1)) psi_lm = -2 kappa_lm / sqrt(l (l + 1))
    defl_fl = np.where(ell > 0, -2.0 / np.sqrt(np.maximum(ell * (ell + 1.0), 1.0)), 0.0)[ell_idx]
    zero = np.zeros(k_np.shape[-1], dtype=np.complex128)

    kap = _interpolate_shells(lambda i: (0, k_np[i][None]), shells, ra, dec, z, 1, nthreads)[0]
    gam = _interpolate_shells(
        lambda i: (2, np.stack([shear_fl * k_np[i], zero])), shells, ra, dec, z, 2, nthreads
    )
    alpha = _interpolate_shells(
        lambda i: (1, np.stack([defl_fl * k_np[i], zero])), shells, ra, dec, z, 2, nthreads
    )
    ra_obs, dec_obs = _displace(ra, dec, alpha[0], alpha[1])
    mu = 1.0 / ((1.0 - kap) ** 2 - gam[0] ** 2 - gam[1] ** 2)
    return LensedGalaxies(ra=ra_obs, dec=dec_obs, kappa=kap, gamma1=gam[0], gamma2=gam[1], magnification=mu)


# ---------------------------------------------------------------------------
# Halo occupation on the shells
# ---------------------------------------------------------------------------

_RHO_CRIT_H2 = 2.77536627e11  # critical density today in Msun / Mpc^3 / h^2
_G_MPC_KMS2 = 4.30091727e-9  # Newton's constant in Mpc (km/s)^2 / Msun


def _duffy_concentration(mass: np.ndarray, z: np.ndarray, h: float) -> np.ndarray:
    """Duffy et al. (2008) full-sample `c_200m(M, z)`."""
    return 10.14 * (mass / (2e12 / h)) ** -0.081 * (1.0 + z) ** -1.01


def sample_halo_galaxies(
    deltas: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    cosmo: Cosmology,
    z_halo: np.ndarray,
    log10_mass: np.ndarray,
    halo_density: np.ndarray,
    halo_bias: np.ndarray,
    key: jax.Array,
    *,
    log10_m_min: float,
    sigma_log10_m: float,
    log10_m0: float,
    log10_m1: float,
    alpha_sat: float,
    concentration: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    visibility: np.ndarray | jax.Array | None = None,
    delta_alm: np.ndarray | jax.Array | None = None,
    nthreads: int = 1,
) -> HaloGalaxyCatalog:
    """Central and satellite galaxies in haloes drawn from the matter shells.

    Haloes of each mass bin are a Poisson sample of the shells with linear bias
    `b_h(M, z)` and comoving density `dn/dlog10 M` (`sample_galaxies`, so
    positions are exact when `delta_alm` is given). Each halo hosts a central
    with probability `<N_c> = [1 + erf((log10 M - log10_m_min) / sigma_log10_m)] / 2`
    and, if it has one, a Poisson number of satellites with mean
    `((M - M_0) / M_1)^alpha_sat` (Zheng et al. 2007). Satellites follow an NFW
    profile truncated at `r_200m` (concentration `c_200m(M, z)`, Duffy et al.
    2008 by default) in three dimensions, which displaces them on the sky and
    in redshift, and carry a Gaussian line-of-sight velocity of dispersion
    `sqrt(G M / (2 r_200m))`.

    Not differentiable (discrete draws).

    Parameters
    ----------
    deltas, shells
        Matter shells `(S, npix)` and their radial windows.
    cosmo
        Cosmology for distances and the mean matter density.
    z_halo, log10_mass
        Redshift grid `(Z,)` and equally spaced mass-bin centres `(M,)` (`log10` of `M_200m` in solar masses).
    halo_density
        Comoving halo mass function `dn/dlog10 M` in Mpc^-3, shape `(Z, M)`.
    halo_bias
        Linear halo bias, shape `(Z, M)`.
    key
        JAX PRNG key.
    log10_m_min, sigma_log10_m, log10_m0, log10_m1, alpha_sat
        Halo-occupation parameters (masses in `log10` solar masses).
    concentration
        Optional `c_200m(M, z)`.
    visibility, delta_alm, nthreads
        As in `sample_galaxies`.

    Returns
    -------
    HaloGalaxyCatalog
    """
    from scipy.special import erf, lambertw

    z_halo = np.asarray(z_halo, dtype=np.float64)
    log10_mass = np.asarray(log10_mass, dtype=np.float64)
    dlog = float(np.mean(np.diff(log10_mass))) if log10_mass.size > 1 else 1.0
    chi, _, _, h_over_c = _background(cosmo, z_halo)
    sr_to_arcmin2 = (180.0 * 60.0 / math.pi) ** 2
    rho_m = float(cosmo.omega_m) * _RHO_CRIT_H2 * float(cosmo.h) ** 2
    conc = concentration or (lambda m, z: _duffy_concentration(m, z, float(cosmo.h)))
    words = _seed_words(key)

    parts = []
    n_haloes = 0
    for m, lgm in enumerate(log10_mass):
        nz_bin = np.asarray(halo_density, dtype=np.float64)[:, m] * dlog * chi**2 / h_over_c
        ngal = 0.0
        for sh in shells:
            z_s, nz_s = restrict_nz(z_halo, nz_bin, sh)
            ngal += float(np.trapezoid(nz_s, z_s)) / sr_to_arcmin2
        if ngal <= 0.0:
            continue
        b_m = np.asarray(halo_bias, dtype=np.float64)[:, m]
        haloes = sample_galaxies(
            deltas,
            shells,
            z_halo,
            nz_bin,
            ngal,
            jax.random.fold_in(key, m),
            bias=lambda z, _b=b_m: np.interp(z, z_halo, _b),
            visibility=visibility,
            delta_alm=delta_alm,
            nthreads=nthreads,
        )
        nh = haloes.size
        if nh == 0:
            continue
        mass = 10.0**lgm
        rng = _generator(words, 1, m)
        p_cen = 0.5 * (1.0 + erf((lgm - log10_m_min) / sigma_log10_m))
        has_cen = rng.random(nh) < p_cen
        lam_sat = ((mass - 10.0**log10_m0) / 10.0**log10_m1) ** alpha_sat if mass > 10.0**log10_m0 else 0.0
        n_sat = np.where(has_cen, rng.poisson(lam_sat, size=nh), 0)

        host = np.repeat(np.arange(nh), n_sat)
        zh = haloes.z[host]
        chi_h = np.interp(zh, z_halo, chi)
        hc_h = np.interp(zh, z_halo, h_over_c)
        r200 = (3.0 * mass / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
        c = np.asarray(conc(np.full(host.size, mass), zh), dtype=np.float64)
        m_c = np.log1p(c) - c / (1.0 + c)
        q = rng.random(host.size) * m_c
        x = -1.0 / np.real(lambertw(-np.exp(-q - 1.0))) - 1.0
        r = x * r200 / c
        mu = rng.uniform(-1.0, 1.0, host.size)
        phi = rng.uniform(0.0, 2.0 * math.pi, host.size)
        r_perp = r * np.sqrt(1.0 - mu * mu) / chi_h
        ra_s, dec_s = _displace(haloes.ra[host], haloes.dec[host], r_perp * np.cos(phi), r_perp * np.sin(phi))
        z_s = zh + r * mu * hc_h
        sigma = math.sqrt(_G_MPC_KMS2 * mass / (2.0 * r200)) * np.sqrt(1.0 + zh) / C_KMS
        v_s = sigma * rng.standard_normal(host.size)

        cen = np.flatnonzero(has_cen)
        parts.append(
            dict(
                ra=np.concatenate([haloes.ra[cen], ra_s]),
                dec=np.concatenate([haloes.dec[cen], dec_s]),
                z=np.concatenate([haloes.z[cen], z_s]),
                shell=np.concatenate([haloes.shell[cen], haloes.shell[host]]),
                central=np.concatenate([np.ones(cen.size, bool), np.zeros(host.size, bool)]),
                halo=n_haloes + np.concatenate([cen, host]),
                halo_mass=np.full(cen.size + host.size, mass),
                v_los=np.concatenate([np.zeros(cen.size), v_s]),
            )
        )
        n_haloes += nh

    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else None
    if cols is None:
        empty = np.empty(0)
        cols = dict(ra=empty, dec=empty, z=empty, shell=np.empty(0, np.int32), central=np.empty(0, bool),
                    halo=np.empty(0, np.int64), halo_mass=empty, v_los=empty)
    return HaloGalaxyCatalog(
        shell_counts=np.bincount(cols["shell"], minlength=len(shells)).astype(np.int64),
        **cols,
    )
