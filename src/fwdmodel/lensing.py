"""Differentiable Born multi-plane convergence and spherical kappa-to-shear transforms.

Matches GLASS's `MultiPlaneConvergence`, `multi_plane_matrix`, and
`from_convergence(..., shear=True)` conventions while keeping the forward
pipeline pure JAX and end-to-end differentiable.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import sht


def shell_lensing_weight(za: jax.Array, wa: jax.Array, zeff: float | jax.Array) -> jax.Array:
    """Effective redshift width `integral(wa dz) / wa(zeff)` matching GLASS `add_window`."""
    za = jnp.asarray(za)
    wa = jnp.asarray(wa)
    return jnp.trapezoid(wa, za) / jnp.interp(zeff, za, wa)


def flat_lcdm_background(
    z: jax.Array,
    omega_m0: float | jax.Array,
    omega_de0: float | jax.Array | None = None,
    *,
    n_quad: int = 32,
) -> tuple[jax.Array, jax.Array]:
    """Return dimensionless `(chi(z), H(z)/H0)` for flat LCDM via Gauss-Legendre quadrature."""
    z = jnp.asarray(z)
    dtype = z.dtype
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    ode0 = (1.0 - om0) if omega_de0 is None else jnp.asarray(omega_de0, dtype=dtype)

    def e_func(zv):
        return jnp.sqrt(om0 * (1.0 + zv) ** 3 + ode0)

    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    nodes_j = jnp.asarray(nodes, dtype=dtype)
    weights_j = jnp.asarray(weights, dtype=dtype)

    # Map [-1, 1] to [0, z_i] for each z_i
    half_z = 0.5 * z[..., None]
    z_grid = half_z * (nodes_j + 1.0)
    chi = jnp.sum(weights_j / e_func(z_grid), axis=-1) * (0.5 * z)
    return chi, e_func(z)


def _transverse_distance_between(
    x1: jax.Array, x2: jax.Array, omega_k0: jax.Array
) -> jax.Array:
    """Dimensionless transverse comoving distance D_M(z1, z2) / D_H from D_M(z)/D_H."""
    return x2 * jnp.sqrt(1.0 + omega_k0 * x1 * x1) - x1 * jnp.sqrt(1.0 + omega_k0 * x2 * x2)


def _born_recurrence_coeffs(
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-shell `(t_i, f_i)` coefficients of the Born three-term recurrence.

    Matches `glass.MultiPlaneConvergence.add_plane`:
        kappa[i] = (1 - t_i) * kappa[i - 2] + t_i * kappa[i - 1] + f_i * delta[i - 1]
    with `kappa[-1] = kappa[-2] = 0`, `delta[-1] = 0`.
    """
    z_eff = jnp.asarray(z_eff)
    dtype = z_eff.dtype
    w_lens = jnp.asarray(w_lens, dtype=dtype)
    chi = jnp.asarray(chi, dtype=dtype)
    h_over_h0 = jnp.asarray(h_over_h0, dtype=dtype)
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    ok0 = jnp.asarray(omega_k0, dtype=dtype)

    n_shells = z_eff.shape[0]
    t_list = []
    f_list = []

    z2 = jnp.asarray(0.0, dtype=dtype)
    z3 = jnp.asarray(0.0, dtype=dtype)
    x2 = jnp.asarray(0.0, dtype=dtype)
    x3 = jnp.asarray(0.0, dtype=dtype)
    e2 = jnp.asarray(1.0, dtype=dtype)
    e3 = jnp.asarray(1.0, dtype=dtype)
    w2 = jnp.asarray(0.0, dtype=dtype)
    w3 = jnp.asarray(0.0, dtype=dtype)
    r23 = jnp.asarray(1.0, dtype=dtype)

    for i in range(n_shells):
        x1, x2, x3 = x2, x3, chi[i]
        z2, z3 = z3, z_eff[i]
        e2, e3 = e3, h_over_h0[i]
        w2, w3 = w3, w_lens[i]

        r12 = r23
        r13 = _transverse_distance_between(x1, x3, ok0) / x3
        r23 = _transverse_distance_between(x2, x3, ok0) / x3
        t_i = r13 / r12

        f_i = 1.5 * om0 * (x2 * r23) * ((1.0 + z2) / e2) * w2
        t_list.append(t_i)
        f_list.append(f_i)

    return jnp.stack(t_list), jnp.stack(f_list)


def born_convergence(
    delta_shells: jax.Array,
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array = 0.0,
) -> jax.Array:
    """Compute multi-plane Born convergence maps `(S, ...)` from matter shells `(S, ...)`.

    Parameters
    ----------
    delta_shells
        Matter overdensity shells with leading axis of length `n_shells`.
    z_eff
        Effective redshift of each shell (strictly increasing).
    w_lens
        Lensing weight of each shell (`integral(wa dz) / wa(zeff)`).
    chi
        Dimensionless transverse comoving distance `D_M(z_eff) / D_H` per shell.
    h_over_h0
        Dimensionless Hubble rate `H(z_eff) / H_0` per shell.
    omega_m0
        Present-day total matter density parameter `Omega_m0`.
    omega_k0
        Present-day curvature density parameter `Omega_k0` (default `0.0`).

    Returns
    -------
    kappa_shells
        Born convergence field at each shell's source plane, same shape as `delta_shells`.
    """
    delta_shells = jnp.asarray(delta_shells)
    t_arr, f_arr = _born_recurrence_coeffs(
        z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0
    )
    n_shells = delta_shells.shape[0]
    zeros = jnp.zeros_like(delta_shells[0])
    kappa2 = zeros
    kappa3 = zeros
    delta3 = zeros
    kappas = []
    for i in range(n_shells):
        delta2, delta3 = delta3, delta_shells[i]
        kappa_next = (1.0 - t_arr[i]) * kappa2 + t_arr[i] * kappa3 + f_arr[i] * delta2
        kappa2, kappa3 = kappa3, kappa_next
        kappas.append(kappa3)
    return jnp.stack(kappas, axis=0)


def born_weights_matrix(
    z_eff: jax.Array,
    w_lens: jax.Array,
    chi: jax.Array,
    h_over_h0: jax.Array,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array = 0.0,
) -> jax.Array:
    """Return strictly lower-triangular `(S, S)` Born transfer matrix `W` (`kappa = W @ delta`).

    Matches `glass.multi_plane_matrix`.
    """
    n_shells = jnp.asarray(z_eff).shape[0]
    eye = jnp.eye(n_shells, dtype=jnp.asarray(z_eff).dtype)
    return born_convergence(eye, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0)


def kappa_to_shear_factor(
    lmax: int,
    *,
    pixwin_ratio: jax.Array | None = None,
    dtype=jnp.float64,
) -> jax.Array:
    """Spherical spin-2 Kaiser-Squires factor `-sqrt((l+2)(l-1) / (l(l+1)))` for `l >= 2`.

    Matches `glass.from_convergence(..., shear=True)`. When `pixwin_ratio` (`pw2 / pw0`)
    is provided, multiplies by it to match `glass.from_convergence(..., discretized=True)`.
    """
    ell = jnp.arange(lmax + 1, dtype=dtype)
    valid = ell >= 2.0
    ell_safe = jnp.where(valid, ell, 2.0)
    fl = jnp.where(
        valid,
        -jnp.sqrt((ell_safe + 2.0) * (ell_safe - 1.0) / (ell_safe * (ell_safe + 1.0))),
        0.0,
    )
    if pixwin_ratio is not None:
        fl = fl * jnp.asarray(pixwin_ratio, dtype=dtype)[: lmax + 1]
    return fl


def kappa_alm_to_shear_alm(
    kappa_alm: jax.Array,
    *,
    lmax: int | None = None,
    pixwin_ratio: jax.Array | None = None,
) -> jax.Array:
    """Convert scalar convergence `kappa_alm` `(nalm,)` to spin-2 `[E_lm, B_lm]` `(2, nalm)`."""
    if lmax is None:
        lmax = sht.alm_size_to_lmax(kappa_alm.shape[-1])
    rdtype = jnp.float32 if kappa_alm.dtype == jnp.complex64 else jnp.float64
    fl = kappa_to_shear_factor(lmax, pixwin_ratio=pixwin_ratio, dtype=rdtype)
    e_alm = sht.almxfl(kappa_alm, fl, lmax=lmax)
    b_alm = jnp.zeros_like(e_alm)
    return jnp.stack([e_alm, b_alm], axis=0)


def kappa_to_shear(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    niter: int = 3,
    weights: jax.Array | None = None,
    pixwin_ratio: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Transform a HEALPix convergence map `(npix,)` to spin-2 shear `(2, npix)` (`[gamma1, gamma2]`).

    Follows the HEALPix spin-2 sign convention matching `glass.from_convergence(..., shear=True)`
    where `gamma = gamma1 + 1j * gamma2`.
    """
    nside = sht.npix2nside(kappa.shape[-1])
    if lmax is None:
        lmax = 3 * nside - 1
    kappa_alm = sht.map2alm(
        kappa, lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads
    )
    shear_alm = kappa_alm_to_shear_alm(kappa_alm, lmax=lmax, pixwin_ratio=pixwin_ratio)
    return sht.alm2map(shear_alm, nside, lmax=lmax, spin=2, nthreads=nthreads)
