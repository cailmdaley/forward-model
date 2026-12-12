"""Clustered galaxy sampling from spherical matter shells.

Draws Poisson galaxy positions and true redshifts tracing lognormal matter
shells, with configurable galaxy bias `b(z)`, optional lensing magnification
of the number counts, and an optional HEALPix visibility mask. Every random
draw is driven by an explicit JAX PRNG key.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Sequence

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from .theory import RadialWindow

ARCMIN2_SPHERE = (4.0 * math.pi) * (180.0 / math.pi) ** 2 * 3600.0

_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)

BiasModel = Literal["linear", "loglinear"] | Callable[[np.ndarray, float], np.ndarray]


@dataclass(frozen=True)
class GalaxyCatalog:
    """Simulated galaxy catalogue drawn from lightcone matter shells.

    Attributes
    ----------
    ra, dec
        ICRS positions in degrees (`ra` in `[0, 360)`, `dec` in `[-90, 90]`).
    z
        True galaxy redshifts.
    shell
        0-indexed matter shell from which each galaxy was drawn.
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


def _rng_from_key(key: jax.Array) -> np.random.Generator:
    """Derive a deterministic NumPy Generator from an explicit JAX PRNG key."""
    seed_words = np.asarray(jax.random.bits(key, shape=(4,), dtype=jnp.uint32), dtype=np.uint32)
    return np.random.default_rng(np.random.SeedSequence(seed_words))


def linear_bias(delta: np.ndarray, b: float) -> np.ndarray:
    """Linear galaxy bias `delta_g = b * delta`."""
    return float(b) * np.asarray(delta, dtype=np.float64)


def loglinear_bias(delta: np.ndarray, b: float) -> np.ndarray:
    """Log-linear galaxy bias `1 + delta_g = (1 + delta)**b`."""
    d = np.asarray(delta, dtype=np.float64)
    return np.expm1(float(b) * np.log1p(np.maximum(d, -1.0 + 1e-15)))


def _resolve_bias_model(bias_model: BiasModel) -> Callable[[np.ndarray, float], np.ndarray]:
    if callable(bias_model):
        return bias_model
    if bias_model == "linear":
        return linear_bias
    if bias_model == "loglinear":
        return loglinear_bias
    raise ValueError(f"bias_model must be 'linear', 'loglinear', or callable; got {bias_model!r}")


def restrict_nz(
    z: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    shell: RadialWindow,
) -> tuple[np.ndarray, np.ndarray]:
    """Restrict a redshift distribution `n(z)` to a shell window `W_s(z) * n(z)`.

    Evaluates the product on the union of `z` (within `[za[0], za[-1]]`) and
    `shell.za`, matching `glass.restrict`.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    nz_arr = np.asarray(nz, dtype=np.float64)
    za = np.asarray(shell.za, dtype=np.float64)
    wa = np.asarray(shell.wa, dtype=np.float64)

    in_shell = (z_arr >= za[0]) & (z_arr <= za[-1])
    z_union = np.unique(np.concatenate([za, z_arr[in_shell]]))
    nz_interp = np.interp(z_union, z_arr, nz_arr, left=0.0, right=0.0)
    wa_interp = np.interp(z_union, za, wa, left=0.0, right=0.0)
    return z_union, nz_interp * wa_interp


def effective_bias(
    z: np.ndarray | jax.Array,
    bz: np.ndarray | jax.Array,
    shell: RadialWindow,
    *,
    nz: np.ndarray | jax.Array | None = None,
) -> float:
    """Window-averaged (and optionally `n(z)`-weighted) effective bias for a shell."""
    z_arr = np.asarray(z, dtype=np.float64)
    bz_arr = np.asarray(bz, dtype=np.float64)
    if nz is None:
        z_grid, weight = np.asarray(shell.za, dtype=np.float64), np.asarray(shell.wa, dtype=np.float64)
        in_shell = (z_arr >= z_grid[0]) & (z_arr <= z_grid[-1])
        z_u = np.unique(np.concatenate([z_grid, z_arr[in_shell]]))
        w_u = np.interp(z_u, z_grid, weight, left=0.0, right=0.0)
    else:
        z_u, w_u = restrict_nz(z_arr, nz, shell)
    norm = float(np.trapezoid(w_u, z_u))
    if norm <= 0.0:
        return float(np.interp(float(shell.zeff), z_arr, bz_arr))
    b_u = np.interp(z_u, z_arr, bz_arr)
    return float(np.trapezoid(b_u * w_u, z_u) / norm)


def _sample_piecewise_linear_rng(
    count: int,
    z: np.ndarray,
    pdf: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact inverse-CDF sampling from a piecewise-linear PDF `(z, pdf)`."""
    if count == 0:
        return np.empty(0, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    p = np.maximum(np.asarray(pdf, dtype=np.float64), 0.0)
    dz = np.diff(z)
    seg_area = 0.5 * (p[:-1] + p[1:]) * dz
    total = float(np.sum(seg_area))
    if total <= 0.0:
        raise ValueError("PDF integral must be strictly positive")
    cdf = np.empty(len(z), dtype=np.float64)
    cdf[0] = 0.0
    np.cumsum(seg_area / total, out=cdf[1:])
    cdf[-1] = 1.0

    u = rng.uniform(0.0, 1.0, size=count)
    idx = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, len(dz) - 1)
    area_i = seg_area[idx] / total
    t = np.where(area_i > 0.0, (u - cdf[idx]) / np.where(area_i > 0.0, area_i, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)

    p0 = p[idx]
    p1 = p[idx + 1]
    # Exact root of (p1 - p0) s^2 + 2 p0 s - t (p0 + p1) = 0, stable at p0 == p1 and p0 == 0
    disc = np.maximum(p0 * p0 + t * (p1 * p1 - p0 * p0), 0.0)
    denom = p0 + np.sqrt(disc)
    s = np.where(denom > 0.0, t * (p0 + p1) / np.where(denom > 0.0, denom, 1.0), t)
    return z[idx] + s * dz[idx]


def sample_redshifts(
    count: int,
    z: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    key: jax.Array,
) -> np.ndarray:
    """Sample `count` redshifts from piecewise-linear distribution `(z, nz)`."""
    return _sample_piecewise_linear_rng(int(count), np.asarray(z), np.asarray(nz), _rng_from_key(key))


def _healpix_pix_rand_radec(
    nside: int,
    ipix: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample uniform solid-angle `(ra, dec)` in degrees inside RING HEALPix pixels."""
    n = int(ipix.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    hb = ducc0.healpix.Healpix_Base(int(nside), "RING")
    xyf = hb.pix2xyf(ipix.astype(np.int64, copy=False))
    u = rng.uniform(0.0, 1.0, size=n)
    v = rng.uniform(0.0, 1.0, size=n)

    x = xyf[:, 0].astype(np.float64) + u
    y = xyf[:, 1].astype(np.float64) + v
    face = xyf[:, 2]

    jr = _JRLL[face] * nside - x - y
    nl4 = 4 * nside
    cos_th = np.empty(n, dtype=np.float64)
    phi = np.empty(n, dtype=np.float64)

    north = jr < nside
    south = jr > 3 * nside
    eq = ~(north | south)

    if np.any(north):
        jr_n = jr[north]
        cos_th[north] = 1.0 - (jr_n * jr_n) / (3.0 * nside * nside)
        phi[north] = (0.25 * math.pi) * (_JPLL[face[north]] + (x[north] - y[north]) / jr_n)

    if np.any(eq):
        cos_th[eq] = (2.0 * nside - jr[eq]) * (2.0 / (3.0 * nside))
        phi[eq] = (0.25 * math.pi / nside) * (_JPLL[face[eq]] * nside + (x[eq] - y[eq]))

    if np.any(south):
        jr_s = nl4 - jr[south]
        cos_th[south] = -1.0 + (jr_s * jr_s) / (3.0 * nside * nside)
        phi[south] = (0.25 * math.pi) * (_JPLL[face[south]] + (x[south] - y[south]) / jr_s)

    ra = np.degrees(np.mod(phi, 2.0 * math.pi))
    dec = np.degrees(np.arcsin(np.clip(cos_th, -1.0, 1.0)))
    return ra, dec


def _resolve_shell_param(
    param: float | Callable[[np.ndarray], np.ndarray] | np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    restricted: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Resolve scalar, callable `f(z)`, or per-shell array into shape `(S,)`."""
    n_shells = len(shells)
    if callable(param):
        vals = np.empty(n_shells, dtype=np.float64)
        for s, (z_s, nz_s) in enumerate(restricted):
            norm = float(np.trapezoid(nz_s, z_s))
            if norm > 0.0:
                vals[s] = float(np.trapezoid(np.asarray(param(z_s), dtype=np.float64) * nz_s, z_s) / norm)
            else:
                vals[s] = float(param(np.asarray([float(shells[s].zeff)], dtype=np.float64))[0])
        return vals
    arr = np.asarray(param, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n_shells, float(arr), dtype=np.float64)
    if arr.shape != (n_shells,):
        raise ValueError(f"Expected scalar, callable, or length-{n_shells} array; got shape {arr.shape}")
    return arr


def sample_positions_from_delta(
    delta: np.ndarray | jax.Array,
    ngal: float,
    key: jax.Array,
    *,
    bias: float = 1.0,
    bias_model: BiasModel = "linear",
    kappa: np.ndarray | jax.Array | None = None,
    mag_alpha: float | None = None,
    visibility: np.ndarray | jax.Array | None = None,
    remove_monopole: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Poisson-sample galaxy `(ra, dec)` in degrees from a single HEALPix RING matter map.

    Expected number count per pixel is
    `n_bar_pix * max(1 + delta_g, 0) * max(1 + 2 * (mag_alpha - 1) * kappa, 0) * visibility`.
    """
    d = np.asarray(delta, dtype=np.float64)
    npix = int(d.shape[0])
    nside = int(round(math.sqrt(npix / 12.0)))
    if 12 * nside * nside != npix:
        raise ValueError(f"delta length {npix} is not a valid HEALPix npix (12 * nside^2)")

    b_fn = _resolve_bias_model(bias_model)
    delta_g = b_fn(d, float(bias))
    if remove_monopole:
        delta_g = delta_g - float(np.mean(delta_g))

    mean_per_pix = (ARCMIN2_SPHERE / npix) * float(ngal)
    lam = mean_per_pix * np.maximum(1.0 + delta_g, 0.0)

    if kappa is not None and mag_alpha is not None:
        c_mag = 2.0 * (float(mag_alpha) - 1.0)
        if c_mag != 0.0:
            lam = lam * np.maximum(1.0 + c_mag * np.asarray(kappa, dtype=np.float64), 0.0)

    if visibility is not None:
        lam = lam * np.maximum(np.asarray(visibility, dtype=np.float64), 0.0)

    rng = _rng_from_key(key)
    counts = rng.poisson(lam)
    nz_pix = np.flatnonzero(counts)
    if nz_pix.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ipix = np.repeat(nz_pix, counts[nz_pix])
    return _healpix_pix_rand_radec(nside, ipix, rng)


def sample_galaxies(
    deltas: np.ndarray | jax.Array,
    shells: Sequence[RadialWindow],
    z_nz: np.ndarray | jax.Array,
    nz: np.ndarray | jax.Array,
    ngal: float,
    key: jax.Array,
    *,
    bias: float | Callable[[np.ndarray], np.ndarray] | np.ndarray | jax.Array = 1.0,
    bias_model: BiasModel = "linear",
    kappa_shells: np.ndarray | jax.Array | None = None,
    mag_alpha: float | Callable[[np.ndarray], np.ndarray] | np.ndarray | jax.Array | None = None,
    visibility: np.ndarray | jax.Array | None = None,
    remove_monopole: bool = False,
) -> GalaxyCatalog:
    """Sample clustered galaxy positions and true redshifts from matter shells.

    Partitions `n(z)` across `shells` by exact window restriction
    `n_s(z) = W_s(z) * n(z)`, Poisson-samples the biased (and optionally
    magnified) galaxy density in each shell, and draws true redshifts within
    each shell from `n_s(z)`.

    Parameters
    ----------
    deltas
        Matter overdensity HEALPix RING maps of shape `(S, npix)`.
    shells
        Sequence of `S` radial windows (`theory.RadialWindow` or compatible).
    z_nz, nz
        1D redshift grid and redshift distribution `n(z)` (normalised internally
        over the shell support so the total expected surface density equals `ngal`).
    ngal
        Total expected galaxy number density in `arcmin^-2` over the full sky
        (multiplied by `visibility` if supplied).
    key
        Explicit JAX PRNG key.
    bias
        Galaxy bias `b(z)`: scalar, callable `b(z)`, or per-shell array `(S,)`.
    bias_model
        `"linear"` (`delta_g = b * delta`), `"loglinear"`
        (`1 + delta_g = (1 + delta)**b`), or a callable `f(delta, b)`.
    kappa_shells
        Optional convergence HEALPix RING maps `(S, npix)` (e.g. from
        `lensing.born_convergence`) for lensing magnification of the counts.
    mag_alpha
        Magnification slope `alpha(z)` such that
        `delta_mag = 2 * (alpha - 1) * kappa = (5 * s - 2) * kappa`
        (`alpha = 1` gives zero magnification). Scalar, callable `alpha(z)`,
        or per-shell array `(S,)`.
    visibility
        Optional HEALPix RING footprint/visibility map of shape `(npix,)` or
        `(S, npix)` with values in `[0, 1]`.
    remove_monopole
        If `True`, subtract the full-sky mean of `delta_g` in each shell before
        computing expected counts, matching `glass.positions_from_delta`.
    """
    deltas_np = np.asarray(deltas, dtype=np.float64)
    n_shells, npix = deltas_np.shape
    if len(shells) != n_shells:
        raise ValueError(f"Expected {n_shells} shells, got {len(shells)}")

    if kappa_shells is not None:
        kappa_np = np.asarray(kappa_shells, dtype=np.float64)
        if kappa_np.shape != (n_shells, npix):
            raise ValueError(f"kappa_shells shape {kappa_np.shape} != {(n_shells, npix)}")
    else:
        kappa_np = None

    vis_np = None if visibility is None else np.asarray(visibility, dtype=np.float64)

    restricted = [restrict_nz(z_nz, nz, sh) for sh in shells]
    shell_weights = np.array(
        [float(np.trapezoid(nz_s, z_s)) for z_s, nz_s in restricted], dtype=np.float64
    )
    total_w = float(np.sum(shell_weights))
    if total_w <= 0.0:
        raise ValueError("n(z) has zero overlap with the provided shells")
    ngal_shells = float(ngal) * (shell_weights / total_w)

    bias_shells = _resolve_shell_param(bias, shells, restricted)
    alpha_shells = (
        None if mag_alpha is None else _resolve_shell_param(mag_alpha, shells, restricted)
    )

    ra_parts: list[np.ndarray] = []
    dec_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    sh_parts: list[np.ndarray] = []
    shell_counts = np.zeros(n_shells, dtype=np.int64)

    for s in range(n_shells):
        if ngal_shells[s] <= 0.0:
            continue
        k_s = jax.random.fold_in(key, s)
        k_pos, k_z = jax.random.split(k_s)
        vis_s = None if vis_np is None else (vis_np[s] if vis_np.ndim == 2 else vis_np)
        kap_s = None if kappa_np is None else kappa_np[s]
        alp_s = None if alpha_shells is None else float(alpha_shells[s])

        ra_s, dec_s = sample_positions_from_delta(
            deltas_np[s],
            float(ngal_shells[s]),
            k_pos,
            bias=float(bias_shells[s]),
            bias_model=bias_model,
            kappa=kap_s,
            mag_alpha=alp_s,
            visibility=vis_s,
            remove_monopole=remove_monopole,
        )
        n_s = int(ra_s.shape[0])
        shell_counts[s] = n_s
        if n_s == 0:
            continue

        z_s_grid, nz_s_grid = restricted[s]
        z_s = sample_redshifts(n_s, z_s_grid, nz_s_grid, k_z)

        ra_parts.append(ra_s)
        dec_parts.append(dec_s)
        z_parts.append(z_s)
        sh_parts.append(np.full(n_s, s, dtype=np.int32))

    if not ra_parts:
        empty_f = np.empty(0, dtype=np.float64)
        return GalaxyCatalog(
            ra=empty_f,
            dec=empty_f,
            z=empty_f,
            shell=np.empty(0, dtype=np.int32),
            shell_counts=shell_counts,
        )

    return GalaxyCatalog(
        ra=np.concatenate(ra_parts),
        dec=np.concatenate(dec_parts),
        z=np.concatenate(z_parts),
        shell=np.concatenate(sh_parts),
        shell_counts=shell_counts,
    )


def sample_uniform_randoms(
    ngal: float,
    key: jax.Array,
    *,
    visibility: np.ndarray | jax.Array | None = None,
    z_nz: np.ndarray | jax.Array | None = None,
    nz: np.ndarray | jax.Array | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Sample unclustered random positions `(ra, dec)` and optional redshifts `z`.

    If `visibility` (HEALPix RING map) is given, draws Poisson counts per pixel
    proportional to `visibility` with exact uniform sub-pixel positions.
    Otherwise draws uniformly over the full sphere.
    """
    k_pos, k_z = jax.random.split(key)
    rng = _rng_from_key(k_pos)

    if visibility is None:
        n_exp = ARCMIN2_SPHERE * float(ngal)
        n_tot = int(rng.poisson(n_exp))
        ra = rng.uniform(0.0, 360.0, size=n_tot)
        sin_dec = rng.uniform(-1.0, 1.0, size=n_tot)
        dec = np.degrees(np.arcsin(sin_dec))
    else:
        vis = np.maximum(np.asarray(visibility, dtype=np.float64), 0.0)
        npix = int(vis.shape[0])
        nside = int(round(math.sqrt(npix / 12.0)))
        if 12 * nside * nside != npix:
            raise ValueError(f"visibility length {npix} is not 12 * nside^2")
        lam = (ARCMIN2_SPHERE / npix) * float(ngal) * vis
        counts = rng.poisson(lam)
        nz_pix = np.flatnonzero(counts)
        if nz_pix.size == 0:
            ra = np.empty(0, dtype=np.float64)
            dec = np.empty(0, dtype=np.float64)
        else:
            ipix = np.repeat(nz_pix, counts[nz_pix])
            ra, dec = _healpix_pix_rand_radec(nside, ipix, rng)

    if z_nz is not None and nz is not None:
        z = sample_redshifts(int(ra.shape[0]), z_nz, nz, k_z)
    else:
        z = None
    return ra, dec, z
