"""Tomographic angular power spectra: the theory data vector of 3x2pt and 6x2pt analyses.

A tracer is a description of an observed field in tomographic bins: galaxy number counts
(`NumberCounts`: linear bias, redshift-space distortions, lensing magnification), cosmic
shear (`WeakLensing`: with nonlinear-alignment intrinsic alignments) and CMB lensing
convergence (`CMBLensing`). `angular_cls` turns a list of tracers into every auto- and
cross-spectrum `C_ell^{ab}` for a cosmology and a matter power spectrum `P(k, z)`;
`correlation` turns spectra into the bin-averaged real-space statistics `w(theta)`,
`gamma_t(theta)` and `xi_+/-(theta)`, and `bandpower_windows` bins them into band powers.

Every field is a sum of terms `Delta_ell^a(k) = F(ell) int dchi K_a(chi) J_ell(k chi)`, where
`K_a` is a radial kernel per unit comoving distance, `J_ell` is `j_ell` (density),
`j_ell''` (redshift-space distortions) or `j_ell / x^2` (lensing and alignments, through the
Poisson equation), and `F(ell)` is `1`, `ell (ell + 1)` (convergence) or
`sqrt((ell + 2)! / (ell - 2)!)` (spin-2 shear), as in CCL (Chisari et al. 2019). Then

    C_ell^{ab} = (2 / pi) int dk k^2 P(k) Delta_ell^a(k) Delta_ell^b(k),

with unequal-time power taken as `sqrt(P(k, z_1) P(k, z_2))`. The Limber approximation
evaluates it for all multipoles with the full nonlinear `P(k, z)`; below `ell_limber` the
difference between the exact projection and Limber is added for the linear power spectrum,
whose time dependence is separable, `P_lin(k, z) = D(z)^2 P_lin(k, 0)`, so the exact
projection is a single FFTLog per term (the FKEM scheme of Fang et al. 2020, used by CCL).

Everything is a JAX function of the cosmology, the bias, magnification and alignment
parameters, and the redshift distributions, so `jax.grad` and `jax.jacfwd` differentiate
the full data vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import loggamma

from narcissus.theory import C_KMS, Cosmology, growth_rate, hubble_e, linear_growth

__all__ = [
    "NumberCounts",
    "WeakLensing",
    "CMBLensing",
    "angular_cls",
    "shift_stretch_nz",
    "correlation",
    "bandpower_windows",
]

PkFn = Callable[[Cosmology, jax.Array, jax.Array], jax.Array]

# C_1 rho_crit of the nonlinear-alignment model (Brown et al. 2002; Bridle & King 2007)
C1_RHO_CRIT = 0.0134
# Redshift of the CMB last-scattering surface
Z_CMB = 1089.9

# Bessel-derivative type and multipole factor of each kernel family
_DER = {"density": 0, "rsd": 2, "convergence": -1, "shear": -1}
# FFTLog bias exponent per Bessel-derivative type: inside the Mellin strip of every ell >= 0
# (ell >= 1 for j_ell / x^2), with the transfer function decaying at both ends of the k grid
_NU = {0: 0.0, 2: 0.0, -1: -0.5}


# ---------------------------------------------------------------------------
# Tracers
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NumberCounts:
    """Galaxy number counts in tomographic bins.

    The observed overdensity is `b(z) delta + delta_RSD + (5 s - 2) kappa`: linear galaxy
    bias, linear redshift-space distortions (Kaiser) and lensing magnification.

    Parameters
    ----------
    z
        Redshift grid of `nz`, shape `(n_z,)`.
    nz
        Redshift distributions, shape `(n_bins, n_z)`; each is normalised to unit integral.
    bias
        Linear galaxy bias: scalar, per bin `(n_bins,)`, or `b(z)` on `z`, `(n_bins, n_z)`.
    magnification_slope
        Slope `s = d log10 N / dm` of the cumulative number counts at the flux limit, in the
        same shapes as `bias`; `None` omits magnification.
    rsd
        Include linear redshift-space distortions.
    """

    z: jax.Array
    nz: jax.Array
    bias: jax.Array | float = 1.0
    magnification_slope: jax.Array | float | None = None
    rsd: bool = field(default=False, metadata=dict(static=True))

    def _kernels(self, bg: _Background) -> dict[str, jax.Array]:
        n = _nz_on_grid(self.z, self.nz, bg.z)
        out = {"density": _on_grid(self.bias, self.z, bg.z, n.shape) * n * bg.h_over_c}
        if self.rsd:
            out["rsd"] = -bg.rate * n * bg.h_over_c
        if self.magnification_slope is not None:
            s = _on_grid(self.magnification_slope, self.z, bg.z, n.shape)
            out["convergence"] = _lensing_efficiency((5.0 * s - 2.0) * n, bg)
        return out


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WeakLensing:
    """Cosmic shear (E-mode) in tomographic bins, with nonlinear-alignment intrinsic alignments.

    The intrinsic shear is `-A_IA C1 rho_crit Omega_m / D(z) ((1 + z) / (1 + z0))^eta`
    times the tidal field of the matter (the NLA model of Bridle & King 2007, as in CCL).

    Parameters
    ----------
    z
        Redshift grid of `nz`, shape `(n_z,)`.
    nz
        Redshift distributions, shape `(n_bins, n_z)`; each is normalised to unit integral.
    ia_amplitude
        Alignment amplitude `A_IA`: scalar or per bin `(n_bins,)`; `None` omits alignments.
    ia_eta
        Power-law index `eta` of the alignment redshift dependence.
    ia_z0
        Pivot redshift `z0` of the alignment redshift dependence.
    """

    z: jax.Array
    nz: jax.Array
    ia_amplitude: jax.Array | float | None = None
    ia_eta: jax.Array | float = 0.0
    ia_z0: jax.Array | float = 0.62

    def _kernels(self, bg: _Background) -> dict[str, jax.Array]:
        n = _nz_on_grid(self.z, self.nz, bg.z)
        kernel = _lensing_efficiency(n, bg)
        if self.ia_amplitude is not None:
            amp = jnp.reshape(jnp.asarray(self.ia_amplitude), (-1, 1))
            evolution = ((1.0 + bg.z) / (1.0 + self.ia_z0)) ** self.ia_eta
            ia = -amp * (C1_RHO_CRIT * bg.omega_m / bg.growth) * evolution
            kernel = kernel + ia * n * bg.h_over_c
        return {"shear": kernel}


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CMBLensing:
    """CMB lensing convergence, one field with source plane at `z_source`."""

    z_source: float = field(default=Z_CMB, metadata=dict(static=True))

    def _kernels(self, bg: _Background) -> dict[str, jax.Array]:
        chi_s = bg.chi[-1]
        q = bg.lens * (1.0 + bg.z) * bg.chi * (chi_s - bg.chi) / chi_s
        return {"convergence": q[None, :]}


Tracer = NumberCounts | WeakLensing | CMBLensing


def _n_fields(tracer: Tracer) -> int:
    return 1 if isinstance(tracer, CMBLensing) else tracer.nz.shape[0]


# ---------------------------------------------------------------------------
# Background on the integration grid
# ---------------------------------------------------------------------------


class _Background(NamedTuple):
    z: np.ndarray  # (n,) integration grid
    chi: jax.Array  # (n,) comoving distance [Mpc]
    h_over_c: jax.Array  # (n,) H(z) / c [Mpc^-1]
    growth: jax.Array  # (n,) D(z), D(0) = 1
    rate: jax.Array  # (n,) f(z) = d ln D / d ln a
    weights: jax.Array  # (n,) trapezoid weights in chi [Mpc]
    lens: jax.Array  # 3/2 Omega_m (H0 / c)^2 [Mpc^-2]
    omega_m: jax.Array


def _z_grid(z_max: float, n_z: int, z_source: float | None) -> np.ndarray:
    """Integration grid: log-spaced below `z = 0.05`, uniform up to `z_max`, then uniform in
    `ln(1 + z)` up to `z_source`.

    The log-spaced start resolves lensing kernels, which grow linearly in `chi`, where the
    Limber integrand of low multipoles peaks (a few tens of Mpc).
    """
    uniform = np.linspace(0.0, z_max, n_z)
    z = np.concatenate([[0.0], np.geomspace(1e-4, 0.05, 48)[:-1], uniform[uniform >= 0.05]])
    if z_source is None:
        return z
    n_tail = max(int(math.ceil(np.log((1.0 + z_source) / (1.0 + z_max)) / 0.01)), 2)
    tail = np.geomspace(1.0 + z_max, 1.0 + z_source, n_tail + 1)[1:] - 1.0
    return np.concatenate([z, tail])


def _background(cosmo: Cosmology, z: np.ndarray) -> _Background:
    h_over_c = hubble_e(cosmo, jnp.asarray(z)) * (100.0 * cosmo.h / C_KMS)
    u = np.log1p(z)
    integrand = (1.0 + z) / h_over_c
    chi = jnp.concatenate(
        [jnp.zeros(1), jnp.cumsum(0.5 * np.diff(u) * (integrand[1:] + integrand[:-1]))]
    )
    dchi = jnp.diff(chi)
    weights = 0.5 * (jnp.concatenate([dchi, jnp.zeros(1)]) + jnp.concatenate([jnp.zeros(1), dchi]))
    lens = 1.5 * cosmo.omega_m * (100.0 * cosmo.h / C_KMS) ** 2
    return _Background(
        z=z,
        chi=chi,
        h_over_c=h_over_c,
        growth=linear_growth(cosmo, jnp.asarray(z)),
        rate=growth_rate(cosmo, jnp.asarray(z)),
        weights=weights,
        lens=lens,
        omega_m=jnp.asarray(cosmo.omega_m),
    )


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    dx = np.diff(x)
    return 0.5 * (np.concatenate([dx, [0.0]]) + np.concatenate([[0.0], dx]))


def _interp_cubic(x: jax.Array, xp: jax.Array, fp: jax.Array) -> jax.Array:
    """Cubic Hermite interpolation of `fp(xp)` at `x` with three-point slopes; zero outside `xp`.

    Third-order accurate where linear interpolation is second-order (which biases the
    integral of a squared peaked kernel by about `(h / sigma)^2 / 8`); differentiable with
    respect to `x`, `xp` and `fp`.
    """
    xp, fp = jnp.asarray(xp), jnp.asarray(fp)
    h = jnp.diff(xp)
    d = jnp.diff(fp) / h
    slopes = jnp.concatenate([d[:1], (d[:-1] * h[1:] + d[1:] * h[:-1]) / (h[:-1] + h[1:]), d[-1:]])
    i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, xp.shape[0] - 2)
    t = (x - xp[i]) / h[i]
    y = (
        (1.0 + 2.0 * t) * (1.0 - t) ** 2 * fp[i]
        + t * (1.0 - t) ** 2 * h[i] * slopes[i]
        + t * t * (3.0 - 2.0 * t) * fp[i + 1]
        + t * t * (t - 1.0) * h[i] * slopes[i + 1]
    )
    return jnp.where((x >= xp[0]) & (x <= xp[-1]), y, 0.0)


def _nz_on_grid(z: jax.Array, nz: jax.Array, z_grid: np.ndarray) -> jax.Array:
    """Interpolate `(n_bins, n_z)` distributions onto `z_grid` and normalise each to unit integral."""
    n = jax.vmap(lambda row: _interp_cubic(z_grid, z, row))(jnp.atleast_2d(nz))
    return n / (n @ _trapezoid_weights(z_grid))[:, None]


def _on_grid(value, z: jax.Array, z_grid: np.ndarray, shape: tuple[int, int]) -> jax.Array:
    """Broadcast a scalar, per-bin `(n_bins,)` or on-`z` `(n_bins, n_z)` parameter to `shape`."""
    value = jnp.asarray(value)
    if value.ndim == 2:
        return jax.vmap(lambda row: _interp_cubic(z_grid, z, row))(value)
    return jnp.broadcast_to(jnp.reshape(value, (-1, 1)), shape)


def _lensing_efficiency(n: jax.Array, bg: _Background) -> jax.Array:
    """Lensing kernel `q(chi) = 3/2 Omega_m (H0/c)^2 (chi / a) int_z dz' n(z') (1 - chi / chi')`.

    `n` has shape `(n_bins, n)` on the integration grid; the integrals are reverse cumulative
    trapezoids, so the cost is linear in the grid size.
    """
    dz = np.diff(bg.z)
    inv_chi = jnp.where(bg.chi > 0.0, 1.0 / jnp.where(bg.chi > 0.0, bg.chi, 1.0), 0.0)

    def tail_integral(g):
        seg = 0.5 * dz * (g[:, 1:] + g[:, :-1])
        rev = jnp.cumsum(seg[:, ::-1], axis=1)[:, ::-1]
        return jnp.concatenate([rev, jnp.zeros((g.shape[0], 1))], axis=1)

    a = tail_integral(n)
    b = tail_integral(n * inv_chi)
    return bg.lens * (1.0 + bg.z) * bg.chi * (a - bg.chi * b)


# ---------------------------------------------------------------------------
# Angular power spectra
# ---------------------------------------------------------------------------


def angular_cls(
    cosmo: Cosmology,
    tracers: Sequence[Tracer],
    ell: np.ndarray,
    pk_fn: PkFn,
    *,
    pk_lin_fn: PkFn | None = None,
    pk_cb_fn: PkFn | None = None,
    ell_limber: int = 200,
    z_max: float = 4.0,
    n_z: int = 801,
) -> jax.Array:
    """Every auto- and cross-spectrum of the fields in `tracers`.

    Parameters
    ----------
    cosmo
        Cosmological parameters (`theory.Cosmology`, a JAX pytree).
    tracers
        Sequence of `NumberCounts`, `WeakLensing` and `CMBLensing`. Their fields, one per
        tomographic bin (one for CMB lensing), are numbered in order.
    ell
        Integer multipoles, shape `(n_ell,)`, static (a NumPy array).
    pk_fn
        Nonlinear matter power spectrum `(cosmo, k, z) -> P(k, z)` in Mpc^3 for `k` in
        Mpc^-1, with the `theory.shell_cls_from_pk` contract (e.g. `theory.make_cloelib_pk`,
        whose `"mead2020_feedback"` model carries baryonic feedback through
        `cosmo.log10_T_AGN`). If it has a `z_max` attribute (`theory.CloelibPowerSpectrum`,
        `theory.TabulatedPowerSpectrum`), `P` above `z_max` is `P(k, z_max)` scaled by the
        linear growth squared.
    pk_lin_fn
        Linear matter power spectrum with the same contract. When given, multipoles up to
        `ell_limber` get the exact (non-Limber) projection; otherwise all are Limber.
    pk_cb_fn
        Power spectrum of cold dark matter and baryons, used for the density and
        redshift-space-distortion terms of number counts (galaxies trace CDM and baryons,
        not neutrinos); cross-spectra with lensing use `sqrt(P_cb P)`. Default `pk_fn`.
    ell_limber
        Largest multipole that receives the non-Limber correction.
    z_max
        Upper end of the redshift integration grid; distributions are truncated there.
    n_z
        Number of points of the uniform redshift grid on `[0, z_max]`. CMB lensing extends
        the grid to its source redshift with steps of 0.01 in `ln(1 + z)`.

    Returns
    -------
    cls
        Array of shape `(N, N, n_ell)`, `N` the total number of fields; dimensionless.

    Notes
    -----
    Differentiable with respect to `cosmo`, every array field of the tracers (bias,
    magnification slope, alignment parameters, `nz` and its redshift grid `z`) and the
    tables inside `pk_fn`.
    """
    ell = np.asarray(ell, dtype=np.int64)
    z_source = max((t.z_source for t in tracers if isinstance(t, CMBLensing)), default=None)
    zg = _z_grid(z_max, n_z, z_source)
    bg = _background(cosmo, zg)

    tables = _kernel_tables(tracers, bg)
    pk_cb_fn = pk_fn if pk_cb_fn is None else pk_cb_fn

    nodes, interp = _nodes(ell)
    k = (nodes[:, None] + 0.5) / _safe_chi(bg.chi)[None, :]
    sp = _sqrt_pk(cosmo, pk_fn, k, bg)
    sp_cb = sp if pk_cb_fn is pk_fn else _sqrt_pk(cosmo, pk_cb_fn, k, bg)
    w = jnp.where(bg.chi > 0.0, bg.weights / _safe_chi(bg.chi) ** 2, 0.0)
    cls = _apply(interp, _limber(tables, bg.chi, w, nodes, sp_cb, sp, bg.growth))

    ell_nl = ell[ell <= ell_limber]
    if pk_lin_fn is not None and ell_nl.size:
        nodes_nl, interp_nl = _nodes(ell_nl)
        p_lin0 = lambda kk: jnp.reshape(pk_lin_fn(cosmo, jnp.ravel(kk), 0.0), jnp.shape(kk))
        dcl = _apply(interp_nl, _nonlimber_correction(tables, bg, nodes_nl, p_lin0))
        cls = cls.at[..., : ell_nl.size].add(dcl) if np.all(np.diff(ell) >= 0) else cls + _scatter(
            dcl, ell <= ell_limber
        )
    return cls


def _scatter(dcl: jax.Array, mask: np.ndarray) -> jax.Array:
    """Place `(N, N, mask.sum())` values at the positions where `mask` is true."""
    return jnp.zeros(dcl.shape[:-1] + mask.shape, dtype=dcl.dtype).at[..., np.flatnonzero(mask)].set(dcl)


def _kernel_tables(tracers: Sequence[Tracer], bg: _Background) -> dict[str, jax.Array]:
    """Stack every tracer's kernels into `(N, n)` tables, one per kernel family."""
    n_total = sum(_n_fields(t) for t in tracers)
    tables: dict[str, jax.Array] = {}
    start = 0
    for tracer in tracers:
        stop = start + _n_fields(tracer)
        for name, kernel in tracer._kernels(bg).items():
            table = tables.get(name, jnp.zeros((n_total, bg.z.size)))
            tables[name] = table.at[start:stop].add(kernel)
        start = stop
    return tables


def _safe_chi(chi: jax.Array) -> jax.Array:
    return jnp.where(chi > 0.0, chi, chi[1])


def _sqrt_pk(cosmo: Cosmology, pk_fn: PkFn, k: jax.Array, bg: _Background) -> jax.Array:
    """`sqrt(P(k, z))` at `k` of shape `(n_ell, n)` on the grid, growth-extrapolated past `pk_fn.z_max`."""
    z_max_pk = getattr(pk_fn, "z_max", None)
    z_eval = bg.z if z_max_pk is None else np.minimum(bg.z, z_max_pk)
    pk = pk_fn(cosmo, k.T, jnp.asarray(z_eval)).T
    if z_max_pk is not None and np.any(bg.z > z_max_pk):
        pk = pk * (bg.growth / linear_growth(cosmo, jnp.asarray(z_eval))) ** 2
    return jnp.sqrt(jnp.maximum(pk, 0.0))


def _ell_factor(name: str, ell: np.ndarray) -> np.ndarray:
    ell = ell.astype(np.float64)
    if name == "convergence":
        return ell * (ell + 1.0)
    if name == "shear":
        return np.sqrt(np.maximum((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0), 0.0))
    return np.ones_like(ell)


def _limber(
    tables: dict[str, jax.Array],
    chi: jax.Array,
    weights: jax.Array,
    ell: np.ndarray,
    sqrt_pk_cb: jax.Array,
    sqrt_pk: jax.Array,
    growth: jax.Array | float = 1.0,
) -> jax.Array:
    """Limber spectra `int dchi / chi^2 K_a K_b P((ell + 1/2) / chi, z)`, shape `(N, N, n_ell)`.

    `tables` hold the kernels on `chi`, `weights` the quadrature weights including `1 / chi^2`,
    and `sqrt_pk_cb`, `sqrt_pk` the root power spectra `(n_ell, n_chi)` at `k = (ell + 1/2) / chi`
    and the redshift of `chi`. `growth` (the linear growth on `chi`) carries the
    redshift-space-distortion terms, which the Limber form evaluates at rescaled
    distances, to the time of those distances.
    """
    nu = ell + 0.5
    integrand = 0.0
    for name, table in tables.items():
        factor = _ell_factor(name, ell) / (nu**2 if _DER[name] == -1 else 1.0)
        if name == "rsd":
            kernel = _rsd_limber_kernel(table * growth, chi, ell) / growth
        else:
            kernel = table[:, None, :]
        sqrt_pk_name = sqrt_pk_cb if name in ("density", "rsd") else sqrt_pk
        integrand = integrand + factor[None, :, None] * kernel * sqrt_pk_name[None]
    return jnp.einsum("alz,blz,z->abl", integrand, integrand, weights)


def _rsd_limber_kernel(table: jax.Array, chi: jax.Array, ell: np.ndarray) -> jax.Array:
    """Limber form of the `j_ell''` kernel, shape `(N, n_ell, n)`.

    Uses `j'' = c_- j_{ell-2} + c_0 j_ell + c_+ j_{ell+2}` and evaluates each term at its own
    Limber distance `chi (L + 1/2) / (ell + 1/2)`.
    """
    l = ell.astype(np.float64)
    coef = {
        -2: l * (l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 1.0)),
        0: -(2.0 * l * l + 2.0 * l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 3.0)),
        2: (l + 1.0) * (l + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)),
    }
    out = 0.0
    for shift, c in coef.items():
        big_l = l + shift
        valid = big_l >= 0
        ratio = np.where(valid, (big_l + 0.5) / (l + 0.5), 1.0)
        weight = np.where(valid, c * np.sqrt((2.0 * l + 1.0) / np.where(valid, 2.0 * big_l + 1.0, 1.0)), 0.0)
        x = chi[None, :] * ratio[:, None]  # (n_ell, n)
        shifted = jax.vmap(lambda row: _interp_cubic(x, chi, row))(table)
        out = out + weight[None, :, None] * shifted
    return out


# ---------------------------------------------------------------------------
# Non-Limber correction (FFTLog, separable linear power)
# ---------------------------------------------------------------------------


class _FFTLogGrid(NamedTuple):
    chi: np.ndarray  # (n,) log-spaced comoving distance [Mpc]
    k: np.ndarray  # (n,) log-spaced wavenumber [Mpc^-1]
    eta: np.ndarray  # (n // 2 + 1,) Mellin frequencies
    window: np.ndarray  # (n // 2 + 1,) taper of the highest frequencies
    taper: np.ndarray  # (n,) taper of the kernels below 10 Mpc
    dlnx: float


@lru_cache(maxsize=1)
def _fftlog_grid(n: int = 1024, chi_min: float = 0.5, k_min: float = 1e-6, log_range: float = 17.7) -> _FFTLogGrid:
    """Log-spaced `chi` and `k` grids for the FFTLog projection.

    The highest eighth of the Mellin frequencies is tapered to suppress ringing (the
    `c_window` of McEwen et al. 2016). Kernels are tapered to zero between 1 and 10 Mpc
    (`z < 0.0023`), which removes the slowly decaying high-`k` tail that lensing kernels,
    linear in `chi` near the observer, would otherwise alias across the periodic grid.
    """
    dlnx = log_range / n
    x = np.exp(np.arange(n) * dlnx)
    m = np.arange(n // 2 + 1)
    n_cut = n // 8
    theta = np.clip((m[-1] - m) / n_cut, 0.0, 1.0)
    window = np.where(m > m[-1] - n_cut, theta - np.sin(2.0 * np.pi * theta) / (2.0 * np.pi), 1.0)
    chi = chi_min * x
    t = np.clip(np.log(chi) / np.log(10.0), 0.0, 1.0)
    taper = t - np.sin(2.0 * np.pi * t) / (2.0 * np.pi)
    return _FFTLogGrid(chi=chi, k=k_min * x, eta=2.0 * np.pi * m / log_range, window=window, taper=taper, dlnx=dlnx)


def _log_mellin_j(ell: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`ln int_0^inf x^(s-1) j_ell(x) dx = ln[sqrt(pi) 2^(s-2) Gamma((ell+s)/2) / Gamma((3+ell-s)/2)]`."""
    return 0.5 * np.log(np.pi) + (s - 2.0) * np.log(2.0) + loggamma(0.5 * (ell + s)) - loggamma(0.5 * (3.0 + ell - s))


@lru_cache(maxsize=32)
def _mellin_kernel(ell: tuple[int, ...], der: int) -> np.ndarray:
    """Mellin transform of `J_ell` at `s = 1 - nu + i eta`, times the grid phase and window, `(n_ell, n_m)`.

    `j_ell / x^2` is `M_ell(s - 2)`; `j_ell''` is the exact combination
    `c_- j_{ell-2} + c_0 j_ell + c_+ j_{ell+2}`, whose Mellin transforms all converge at
    `nu = 0` for every `ell >= 0`.
    """
    grid = _fftlog_grid()
    l = np.asarray(ell, dtype=np.float64)[:, None]
    s = 1.0 - _NU[der] + 1j * grid.eta[None, :]
    if der == 0:
        m = np.exp(_log_mellin_j(l, s))
    elif der == -1:
        m = np.exp(_log_mellin_j(l, s - 2.0))
    else:
        c_minus = l * (l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 1.0))
        c_zero = -(2.0 * l * l + 2.0 * l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 3.0))
        c_plus = (l + 1.0) * (l + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0))
        m_minus = np.where(l >= 2, np.exp(_log_mellin_j(np.maximum(l - 2.0, 0.0), s)), 0.0)
        m = c_minus * m_minus + c_zero * np.exp(_log_mellin_j(l, s)) + c_plus * np.exp(_log_mellin_j(l + 2.0, s))
    phase = np.exp(-1j * grid.eta * np.log(grid.chi[0] * grid.k[0]))
    return m * (phase * grid.window)[None, :]


def _nonlimber_correction(
    tables: dict[str, jax.Array],
    bg: _Background,
    ell: np.ndarray,
    p_lin0: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Exact minus Limber projection of the separable linear spectrum, shape `(N, N, n_ell)`.

    With `P_lin(k, z) = D(z)^2 P_lin(k, 0)`, each term's transfer function
    `Delta_ell(k) = int dchi K(chi) D(chi) J_ell(k chi)` is one FFTLog: the kernel times
    `chi^nu` is expanded in powers `chi^(i eta)`, each of which projects analytically.
    """
    grid = _fftlog_grid()
    on_grid = {
        name: jax.vmap(lambda row: _interp_cubic(grid.chi, bg.chi, row))(table * bg.growth)
        * grid.taper
        for name, table in tables.items()
    }

    # Limber projection of the same kernels on the same grid, so the difference is the
    # projection alone (rectangle rule in ln chi), over the distances the Limber spectra
    # of `angular_cls` integrate (the redshift-space-distortion kernel is evaluated at
    # rescaled distances, which can fall beyond them)
    sp_lim = jnp.sqrt(p_lin0((ell[:, None] + 0.5) / grid.chi[None, :]))
    w_lim = jnp.where(grid.chi <= bg.chi[-1], grid.dlnx / grid.chi, 0.0)
    cl_limber = _limber(on_grid, jnp.asarray(grid.chi), w_lim, ell, sp_lim, sp_lim)

    ell_t = tuple(int(e) for e in ell)
    transfer = 0.0
    for name, f in on_grid.items():
        der = _DER[name]
        coeff = jnp.fft.rfft(f * grid.chi ** _NU[der], axis=-1)
        mellin = jnp.asarray(_mellin_kernel(ell_t, der))
        delta = jnp.fft.irfft(jnp.conj(coeff[:, None, :] * mellin[None]), n=grid.chi.size, axis=-1)
        factor = _ell_factor(name, ell)[None, :, None] * grid.k ** (_NU[der] - 1.0)
        transfer = transfer + factor * delta
    transfer = transfer * jnp.sqrt(p_lin0(jnp.asarray(grid.k)))
    w = (2.0 / np.pi) * grid.dlnx * grid.k**3
    cl_exact = jnp.einsum("alk,blk,k->abl", transfer, transfer, w)
    return cl_exact - cl_limber


# ---------------------------------------------------------------------------
# Multipole nodes
# ---------------------------------------------------------------------------


def _nodes(ell: np.ndarray, *, dense_below: int = 30, per_decade: int = 40) -> tuple[np.ndarray, np.ndarray | None]:
    """Multipoles at which to evaluate spectra, and the spline matrix from them to `ell`.

    Spectra are computed at `ell` itself when that is cheaper than at every integer up to
    `dense_below` plus `per_decade` log-spaced nodes; otherwise they are computed at the
    nodes and interpolated by a cubic spline in `ln(ell + 1)`.
    """
    lo, hi = int(ell.min()), int(ell.max())
    dense = np.arange(lo, min(hi, dense_below) + 1)
    if hi > dense_below:
        n_log = max(int(math.ceil(per_decade * np.log10(hi / max(dense_below, lo)))), 2)
        sparse = np.round(np.geomspace(max(dense_below, lo), hi, n_log)).astype(np.int64)
        nodes = np.unique(np.concatenate([dense, sparse]))
    else:
        nodes = dense
    if ell.size <= nodes.size:
        return ell, None
    x = np.log1p(nodes.astype(np.float64))
    spline = CubicSpline(x, np.eye(nodes.size), axis=0)
    return nodes, np.asarray(spline(np.log1p(ell.astype(np.float64))))


def _apply(interp: np.ndarray | None, values: jax.Array) -> jax.Array:
    return values if interp is None else jnp.einsum("...k,lk->...l", values, jnp.asarray(interp))


# ---------------------------------------------------------------------------
# Redshift distributions
# ---------------------------------------------------------------------------


def shift_stretch_nz(
    z: jax.Array,
    nz: jax.Array,
    *,
    shift: jax.Array | float = 0.0,
    stretch: jax.Array | float = 1.0,
) -> jax.Array:
    """Shift and stretch redshift distributions about their means.

    Returns `n'(z) = n((z - <z> - shift) / stretch + <z>) / stretch` on the same grid, the
    standard parametrisation of photometric-redshift uncertainty (mean shift and width).

    Parameters
    ----------
    z
        Redshift grid, shape `(n_z,)`.
    nz
        Distributions, shape `(n_bins, n_z)`.
    shift, stretch
        Scalars or per-bin arrays `(n_bins,)`.

    Returns
    -------
    Array of shape `(n_bins, n_z)`, differentiable with respect to `nz`, `shift` and `stretch`.
    """
    nz = jnp.atleast_2d(nz)
    mean = jnp.trapezoid(nz * z, z, axis=-1) / jnp.trapezoid(nz, z, axis=-1)
    shift = jnp.broadcast_to(jnp.asarray(shift), mean.shape)
    stretch = jnp.broadcast_to(jnp.asarray(stretch), mean.shape)

    def one(row, m, dz, s):
        return _interp_cubic((z - m - dz) / s + m, z, row) / s

    return jax.vmap(one)(nz, mean, shift, stretch)


# ---------------------------------------------------------------------------
# Real space and band powers
# ---------------------------------------------------------------------------

_SPINS = {"w": (0, 0), "gamma_t": (2, 0), "xi_plus": (2, 2), "xi_minus": (2, -2)}


def correlation(cl: jax.Array, theta_edges: np.ndarray, kind: str) -> jax.Array:
    """Bin-averaged real-space correlation functions on the curved sky.

    `xi(theta) = sum_ell (2 ell + 1) / (4 pi) C_ell d^ell_{m1 m2}(theta)`, averaged over each
    angular bin with weight `sin(theta)` (pair counts of a uniform field):

    - `"w"`: galaxy clustering `w(theta)`, `d_00 = P_ell`, from `C^{gg}`;
    - `"gamma_t"`: tangential shear, `d_20`, from `C^{gE}` (galaxy-shear);
    - `"xi_plus"`, `"xi_minus"`: shear correlations, `d_22` and `d_2-2`, from `C^{EE}`.

    Parameters
    ----------
    cl
        Spectra at every multipole `0 .. lmax`, shape `(..., lmax + 1)`.
    theta_edges
        Bin edges in degrees, shape `(n_theta + 1,)`, static.
    kind
        One of `"w"`, `"gamma_t"`, `"xi_plus"`, `"xi_minus"`.

    Returns
    -------
    Array of shape `(..., n_theta)`; linear in `cl`, so differentiable.
    """
    lmax = cl.shape[-1] - 1
    edges = tuple(float(t) for t in np.asarray(theta_edges))
    return cl @ jnp.asarray(_correlation_matrix(edges, lmax, kind)).T


@lru_cache(maxsize=16)
def _correlation_matrix(theta_edges: tuple[float, ...], lmax: int, kind: str) -> np.ndarray:
    """`(n_theta, lmax + 1)` matrix of bin-averaged `(2 ell + 1) / (4 pi) d^ell_{m1 m2}`.

    The Wigner d-functions follow the three-term recurrence in `ell` (stable for all
    `ell`), evaluated on Gauss-Legendre nodes in `cos(theta)` within each bin, with enough
    nodes to resolve `lmax` oscillations across the widest bin.
    """
    m1, m2 = _SPINS[kind]
    edges = np.radians(np.asarray(theta_edges))
    x_lo, x_hi = np.cos(edges[1:]), np.cos(edges[:-1])
    n_gl = int(max(16, math.ceil(2.0 * lmax * np.max(np.diff(edges)) / np.pi) + 16))
    gx, gw = np.polynomial.legendre.leggauss(n_gl)
    x = 0.5 * (x_hi - x_lo)[:, None] * gx[None, :] + 0.5 * (x_hi + x_lo)[:, None]
    w = gw[None, :] / 2.0  # each row sums to one: the sin(theta)-weighted bin average

    out = np.zeros((len(x_lo), lmax + 1))
    l0 = max(abs(m1), abs(m2))
    if l0 == 0:
        d_prev, d_cur = np.zeros_like(x), np.ones_like(x)
    elif (m1, m2) == (2, 2):
        d_prev, d_cur = np.zeros_like(x), ((1.0 + x) / 2.0) ** 2
    elif (m1, m2) == (2, -2):
        d_prev, d_cur = np.zeros_like(x), ((1.0 - x) / 2.0) ** 2
    else:
        d_prev, d_cur = np.zeros_like(x), np.sqrt(3.0 / 8.0) * (1.0 - x * x)
    for l in range(l0, lmax + 1):
        out[:, l] = (2 * l + 1) / (4.0 * np.pi) * np.sum(w * d_cur, axis=1)
        if l == lmax:
            break
        if l == 0:
            d_prev, d_cur = d_cur, x.copy()
            continue
        a = (2 * l + 1) * (l * (l + 1) * x - m1 * m2)
        b = (l + 1) * math.sqrt((l * l - m1 * m1) * (l * l - m2 * m2))
        c = l * math.sqrt(((l + 1) ** 2 - m1 * m1) * ((l + 1) ** 2 - m2 * m2))
        d_prev, d_cur = d_cur, (a * d_cur - b * d_prev) / c
    return out


def bandpower_windows(ell_edges: np.ndarray, lmax: int) -> np.ndarray:
    """Top-hat band-power windows with equal weight per multipole, shape `(n_bands, lmax + 1)`.

    Band `b` averages `C_ell` over `ell_edges[b] <= ell < ell_edges[b + 1]`, as NaMaster's
    `NmtBin.from_edges`; band powers are `cl @ windows.T`.
    """
    ell = np.arange(lmax + 1)
    edges = np.asarray(ell_edges)
    inside = (ell[None, :] >= edges[:-1, None]) & (ell[None, :] < edges[1:, None])
    return inside / inside.sum(axis=1, keepdims=True)
