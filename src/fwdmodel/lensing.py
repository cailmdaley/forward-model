"""Differentiable Born multi-plane convergence and spherical kappa-to-shear transforms.

Matches GLASS's `MultiPlaneConvergence`, `multi_plane_matrix`, and
`from_convergence(..., shear=True)` conventions while keeping the forward
pipeline pure JAX and end-to-end differentiable.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import cmb, sht


def shell_lensing_weight(za: jax.Array, wa: jax.Array, zeff: float | jax.Array) -> jax.Array:
    """Effective redshift width `integral(wa dz) / wa(zeff)` matching GLASS `add_window`."""
    za = jnp.asarray(za)
    wa = jnp.asarray(wa)
    return jnp.trapezoid(wa, za) / jnp.interp(zeff, za, wa)


def flat_lcdm_background(
    z: jax.Array,
    omega_m0: float | jax.Array,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    *,
    n_quad: int = 32,
) -> tuple[jax.Array, jax.Array]:
    """Return dimensionless `(chi(z), H(z)/H0)` for flat LCDM via Gauss-Legendre quadrature.

    Integrates in `u = (1 + z)^(-1/2)` so the integrand is smooth and bounded
    from `z = 0` through recombination (`z_* ~ 1090`).
    """
    z = jnp.asarray(z)
    dtype = z.dtype
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    or0 = jnp.asarray(omega_r0, dtype=dtype)
    ode0 = (1.0 - om0 - or0) if omega_de0 is None else jnp.asarray(omega_de0, dtype=dtype)

    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    nodes_j = jnp.asarray(nodes, dtype=dtype)
    weights_j = jnp.asarray(weights, dtype=dtype)

    # Substitute u = (1 + z)^(-1/2): dz / E(z) = 2 du / sqrt(or0 / u^2 + om0 + ode0 * u^6)
    u_min = (1.0 + z) ** (-0.5)
    half_du = 0.5 * (1.0 - u_min)
    u_grid = u_min[..., None] + half_du[..., None] * (nodes_j + 1.0)
    integrand = 2.0 / jnp.sqrt(or0 / (u_grid * u_grid) + om0 + ode0 * (u_grid**6))
    chi = jnp.sum(weights_j * integrand, axis=-1) * half_du

    zp1 = 1.0 + z
    h_over_h0 = jnp.sqrt(or0 * (zp1**4) + om0 * (zp1**3) + ode0)
    return chi, h_over_h0


def _transverse_distance_between(
    x1: jax.Array, x2: jax.Array, omega_k0: jax.Array
) -> jax.Array:
    """Dimensionless transverse comoving distance D_M(z1, z2) / D_H from D_M(z)/D_H."""
    return x2 * jnp.sqrt(1.0 + omega_k0 * x1 * x1) - x1 * jnp.sqrt(1.0 + omega_k0 * x2 * x2)


def born_recurrence_coeffs(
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


_born_recurrence_coeffs = born_recurrence_coeffs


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
        Present-day total matter density parameter `Omega_m0` for total-matter
        shells `delta_tot` (e.g. from `camb_matter_shell_cls(..., target="delta_tot")`).
        Note that `glass.ext.camb.matter_cls` returns CAMB `"counts"` (CDM-only
        `delta_cdm`) spectra, which inflate lensing power by `(1 - f_nu)^-2` at
        `k >> k_fs` plus a redshift-dependent CDM-vs-baryon lag (`+0.2–0.7%`) when
        weighted by total `Omega_m0`.
    omega_k0
        Present-day curvature density parameter `Omega_k0` (default `0.0`).

    Returns
    -------
    kappa_shells
        Born convergence field at each shell's source plane, same shape as `delta_shells`.
    """
    delta_shells = jnp.asarray(delta_shells)
    t_arr, f_arr = born_recurrence_coeffs(
        z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0
    )
    map_dtype = delta_shells.dtype
    t_arr = t_arr.astype(map_dtype)
    f_arr = f_arr.astype(map_dtype)
    one = jnp.asarray(1.0, dtype=map_dtype)
    n_shells = delta_shells.shape[0]
    delta_list = [x[0] for x in jnp.split(delta_shells, n_shells, axis=0)]
    zeros = jnp.zeros_like(delta_list[0])
    kappa2 = zeros
    kappa3 = zeros
    delta3 = zeros
    kappas = []
    for i in range(n_shells):
        delta2, delta3 = delta3, delta_list[i]
        kappa_next = (one - t_arr[i]) * kappa2 + t_arr[i] * kappa3 + f_arr[i] * delta2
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


def _chi_to_z(
    chi_target: jax.Array,
    omega_m0: float | jax.Array,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    *,
    n_quad: int = 32,
) -> jax.Array:
    """Invert `flat_lcdm_background` via 4 Newton iterations from a log-spaced table."""
    chi_target = jnp.asarray(chi_target)
    dtype = chi_target.dtype
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    or0 = jnp.asarray(omega_r0, dtype=dtype)
    ode0 = (1.0 - om0 - or0) if omega_de0 is None else jnp.asarray(omega_de0, dtype=dtype)
    z_tab = jnp.asarray(np.concatenate([[0.0], np.geomspace(1e-6, 1500.0, 128)]), dtype=dtype)
    chi_tab, _ = flat_lcdm_background(z_tab, om0, omega_de0=ode0, omega_r0=or0, n_quad=n_quad)
    z = jnp.interp(chi_target, chi_tab, z_tab)
    for _ in range(4):
        chi_cur, e_cur = flat_lcdm_background(z, om0, omega_de0=ode0, omega_r0=or0, n_quad=n_quad)
        z = jnp.where(chi_target > 0.0, jnp.maximum(z - (chi_cur - chi_target) * e_cur, 0.0), 0.0)
    return z


def _parse_chi_edges(chi_edges: jax.Array) -> tuple[jax.Array, jax.Array]:
    arr = jnp.asarray(chi_edges)
    if arr.ndim == 1:
        if arr.shape[0] < 2:
            raise ValueError(f"chi_edges must have at least 2 entries, got shape {arr.shape}")
        return arr[:-1], arr[1:]
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0], arr[:, 1]
    raise ValueError(f"Expected chi_edges shape (S + 1,) or (S, 2), got {arr.shape}")


def born_quadrature_weights(
    chi_edges: jax.Array,
    chi_sources: float | jax.Array,
    omega_m0: float | jax.Array,
    *,
    omega_k0: float | jax.Array = 0.0,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    z_of_chi: Callable[[jax.Array], jax.Array] | None = None,
    n_quad: int = 16,
) -> jax.Array:
    """Integrate Born lensing weights over truncated shell supports `[chi_lo, min(chi_hi, chi_s)]`.

    Uses `n_quad`-node Gauss-Legendre quadrature (default 16) on each shell's
    truncated support so the integrand never crosses the `1 - chi / chi_s` kink.

    Parameters
    ----------
    chi_edges
        Dimensionless shell boundaries `D_M / D_H` of shape `(S + 1,)` (contiguous
        shells) or `(S, 2)` (`[chi_lo, chi_hi]` per shell).
    chi_sources
        Dimensionless source comoving distance(s) `D_M(z_s) / D_H`, scalar or shape `(...)`.
    omega_m0, omega_k0, omega_de0, omega_r0
        Cosmological density parameters (`omega_de0` defaults to `1 - omega_m0 - omega_r0`).
    z_of_chi
        Optional callable mapping dimensionless `chi` to redshift `z(chi)`.
        Defaults to exact Newton inversion of `flat_lcdm_background`.
    n_quad
        Number of Gauss-Legendre quadrature nodes per shell (default `16`).

    Returns
    -------
    weights
        Born lensing weights of shape `(*chi_sources.shape, S)`.
    """
    chi_lo, chi_hi = _parse_chi_edges(chi_edges)
    dtype = chi_lo.dtype
    chi_s = jnp.asarray(chi_sources, dtype=dtype)
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    ok0 = jnp.asarray(omega_k0, dtype=dtype)

    nodes, gl_w = np.polynomial.legendre.leggauss(int(n_quad))
    nodes_j = jnp.asarray(nodes, dtype=dtype)
    gl_w_j = jnp.asarray(gl_w, dtype=dtype)

    src_ndim = chi_s.ndim
    lo = chi_lo.reshape((1,) * src_ndim + (chi_lo.shape[0],))
    hi = chi_hi.reshape((1,) * src_ndim + (chi_hi.shape[0],))
    xs = chi_s[..., None]

    upper = jnp.maximum(lo, jnp.minimum(hi, xs))
    half = 0.5 * (upper - lo)
    mid = 0.5 * (upper + lo)
    chi_q = mid[..., None] + half[..., None] * nodes_j  # (*src_shape, S, n_quad)

    if z_of_chi is None:
        z_q = _chi_to_z(chi_q, om0, omega_de0=omega_de0, omega_r0=omega_r0)
    else:
        z_q = jnp.asarray(z_of_chi(chi_q), dtype=dtype)

    active = (xs > lo) & (hi > lo)
    xs_safe = jnp.where(active, xs, jnp.asarray(1.0, dtype=dtype))[..., None]
    r_q = _transverse_distance_between(chi_q, xs_safe, ok0) / xs_safe
    integrand = (1.0 + z_q) * chi_q * r_q
    integral = jnp.sum(gl_w_j * integrand, axis=-1) * half
    return jnp.where(active, 1.5 * om0 * integral, jnp.asarray(0.0, dtype=dtype))


def born_source_weights(
    nz_weights: jax.Array,
    z_eff: jax.Array | None,
    w_lens: jax.Array | None,
    chi: jax.Array | None,
    h_over_h0: jax.Array | None,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array = 0.0,
    *,
    chi_edges: jax.Array | None = None,
    chi_sources: jax.Array | None = None,
    z_of_chi: Callable[[jax.Array], jax.Array] | None = None,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    n_quad: int = 16,
) -> jax.Array:
    """Return effective Born shell weights `(..., S)` for source-bin weights `nz_weights`.

    Normalizes `nz_weights` to sum to 1 along its last axis and contracts with the
    Born transfer matrix. When `chi_edges` is `None`, uses the GLASS three-term
    point-sampled transfer matrix `born_weights_matrix` (`nz_weights` shape `(..., S)`).
    When `chi_edges` is provided, integrates each shell over truncated support
    `[chi_lo, min(chi_hi, chi_s)]` with `n_quad`-node Gauss-Legendre quadrature
    (`born_quadrature_weights`) at source distances `chi_sources` (defaulting to `chi`).
    """
    if chi_edges is not None:
        src_chi = chi if chi_sources is None else chi_sources
        if src_chi is None:
            raise ValueError("Provide chi or chi_sources when chi_edges is set")
        w_mat = born_quadrature_weights(
            chi_edges,
            src_chi,
            omega_m0,
            omega_k0=omega_k0,
            omega_de0=omega_de0,
            omega_r0=omega_r0,
            z_of_chi=z_of_chi,
            n_quad=n_quad,
        )
    else:
        assert z_eff is not None and w_lens is not None and chi is not None and h_over_h0 is not None
        w_mat = born_weights_matrix(z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0)
    nw = jnp.asarray(nz_weights, dtype=w_mat.dtype)
    nw = nw / jnp.sum(nw, axis=-1, keepdims=True)
    return jnp.tensordot(nw, w_mat, axes=(-1, 0))


def born_cmb_weights(
    z_eff: jax.Array | None,
    w_lens: jax.Array | None,
    chi: jax.Array | None,
    h_over_h0: jax.Array | None,
    chi_cmb: float | jax.Array,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array = 0.0,
    *,
    chi_edges: jax.Array | None = None,
    z_of_chi: Callable[[jax.Array], jax.Array] | None = None,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    n_quad: int = 16,
) -> jax.Array:
    """Born convergence weights `(S,)` for a CMB source plane at `chi_cmb = D_M(z_*) / D_H`.

    When `chi_edges` is `None`, evaluates GLASS's point-sampled equivalent of
    `MultiPlaneConvergence.add_plane(zeros, z_cmb)`:
    `1.5 * omega_m0 * (chi_j * D_M(z_j, z_*) / D_M(z_*)) * ((1 + z_j) / E_j) * w_j`.
    When `chi_edges` is provided, integrates each shell over truncated support
    `[chi_lo, min(chi_hi, chi_cmb)]` with `n_quad`-node Gauss-Legendre quadrature.
    """
    if chi_edges is not None:
        return born_quadrature_weights(
            chi_edges,
            chi_cmb,
            omega_m0,
            omega_k0=omega_k0,
            omega_de0=omega_de0,
            omega_r0=omega_r0,
            z_of_chi=z_of_chi,
            n_quad=n_quad,
        )
    assert z_eff is not None and w_lens is not None and chi is not None and h_over_h0 is not None
    z_eff = jnp.asarray(z_eff)
    dtype = z_eff.dtype
    w_lens = jnp.asarray(w_lens, dtype=dtype)
    chi = jnp.asarray(chi, dtype=dtype)
    h_over_h0 = jnp.asarray(h_over_h0, dtype=dtype)
    x_cmb = jnp.asarray(chi_cmb, dtype=dtype)
    om0 = jnp.asarray(omega_m0, dtype=dtype)
    ok0 = jnp.asarray(omega_k0, dtype=dtype)

    r_j_cmb = _transverse_distance_between(chi, x_cmb, ok0) / x_cmb
    return 1.5 * om0 * (chi * r_j_cmb) * ((1.0 + z_eff) / h_over_h0) * w_lens


def _resolve_cmb_tail_cl(
    cl_cmb_full: jax.Array | None,
    shell_cls: jax.Array | None,
    w_cmb: jax.Array,
    cl_tail: jax.Array | None,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
) -> jax.Array | None:
    if cl_cmb_full is not None or shell_cls is not None:
        if cl_tail is not None:
            raise ValueError("Provide either (cl_cmb_full, shell_cls) or cl_tail, not both")
        if cl_cmb_full is None or shell_cls is None:
            raise ValueError(
                "Both cl_cmb_full and shell_cls are required to compute the power-matched residual tail"
            )
        return cmb.tail_power_spectrum(
            cl_cmb_full,
            shell_cls,
            w_cmb,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
        )
    return cl_tail


def born_cmb_convergence(
    delta_shells: jax.Array,
    z_eff: jax.Array | None,
    w_lens: jax.Array | None,
    chi: jax.Array | None,
    h_over_h0: jax.Array | None,
    chi_cmb: float | jax.Array,
    omega_m0: float | jax.Array,
    omega_k0: float | jax.Array = 0.0,
    *,
    chi_edges: jax.Array | None = None,
    z_of_chi: Callable[[jax.Array], jax.Array] | None = None,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    n_quad: int = 16,
    cl_cmb_full: jax.Array | None = None,
    shell_cls: jax.Array | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    cl_tail: jax.Array | None = None,
    tail_latents: jax.Array | None = None,
    tail_key: jax.Array | None = None,
    lmax: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Compute CMB lensing convergence at `chi_cmb` from matter shells plus optional `z > z_max` tail.

    The Born contribution sums all `S` simulated matter shells weighted by
    `born_cmb_weights` (point-sampled when `chi_edges is None`, or 16-node
    truncated-support Gauss-Legendre quadrature when `chi_edges` is supplied).
    By default, passing `(cl_cmb_full, shell_cls)` adds an independent Gaussian
    tail synthesized from the power-matched residual
    `cmb.tail_power_spectrum(cl_cmb_full, shell_cls, w_cmb, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell)`
    using explicit `tail_latents` or `tail_key`, avoiding the `-0.5%` tapering
    outer-shell deficit of a hard redshift split at `z_outer`. An explicit
    `cl_tail` may be supplied instead. Works on both 1D HEALPix and 2D GL maps.
    """
    delta_shells = jnp.asarray(delta_shells)
    weights_f64 = born_cmb_weights(
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        chi_cmb,
        omega_m0,
        omega_k0=omega_k0,
        chi_edges=chi_edges,
        z_of_chi=z_of_chi,
        omega_de0=omega_de0,
        omega_r0=omega_r0,
        n_quad=n_quad,
    )
    kappa = jnp.tensordot(weights_f64.astype(delta_shells.dtype), delta_shells, axes=(0, 0))
    eff_cl_tail = _resolve_cmb_tail_cl(
        cl_cmb_full,
        shell_cls,
        weights_f64,
        cl_tail,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
    )
    if eff_cl_tail is not None:
        if kappa.ndim == 1:
            grid_key = "healpix"
            nside: int | None = sht.npix2nside(kappa.shape[-1])
            gl_dims: tuple[int, int] | None = None
        elif kappa.ndim == 2:
            grid_key = "gl"
            nside = None
            gl_dims = (kappa.shape[0], kappa.shape[1])
        else:
            raise ValueError(f"Expected 1D HEALPix or 2D GL kappa map, got shape {kappa.shape}")
        tail = _cmb_tail_map(
            eff_cl_tail,
            grid_key=grid_key,
            nside=nside,
            gl_dims=gl_dims,
            dtype=kappa.dtype,
            tail_latents=tail_latents,
            tail_key=tail_key,
            lmax=lmax,
            nthreads=nthreads,
        )
        kappa = kappa + tail
    return kappa


class BornLensingResult(NamedTuple):
    """Output pytree of `born_lensing`: per-shell, projected-source, and CMB convergence."""

    kappa_shells: jax.Array | None
    kappa_sources: jax.Array | None = None
    kappa_cmb: jax.Array | None = None


def born_lensing(
    delta_shells: jax.Array,
    z_eff: jax.Array | None,
    w_lens: jax.Array | None,
    chi: jax.Array | None,
    h_over_h0: jax.Array | None,
    omega_m0: float | jax.Array,
    *,
    omega_k0: float | jax.Array = 0.0,
    chi_edges: jax.Array | None = None,
    chi_sources: jax.Array | None = None,
    z_of_chi: Callable[[jax.Array], jax.Array] | None = None,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    n_quad: int = 16,
    nz_weights: jax.Array | None = None,
    chi_cmb: float | jax.Array | None = None,
    cl_cmb_full: jax.Array | None = None,
    shell_cls: jax.Array | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    cl_tail: jax.Array | None = None,
    tail_latents: jax.Array | None = None,
    tail_key: jax.Array | None = None,
    lmax: int | None = None,
    nthreads: int = 1,
    return_shells: bool = True,
) -> BornLensingResult:
    """Compute Born convergence for matter shells, optional source bins, and CMB plane.

    Parameters
    ----------
    delta_shells
        Matter overdensity shells `(S, npix)` (or `(S, ...)`).
    z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0
        Shell effective redshifts, lensing weights, dimensionless comoving distances,
        Hubble rates, and background density parameters.
    chi_edges, chi_sources, z_of_chi, omega_de0, omega_r0, n_quad
        Optional shell boundaries `(S + 1,)` or `(S, 2)` and quadrature options for
        truncated-support `n_quad`-node Gauss-Legendre Born weights (`born_quadrature_weights`).
    nz_weights
        Optional source-bin weights of shape `(S,)` or `(B, S)` (or `(..., M)` when
        `chi_sources` has length `M`). Normalized to sum to 1 along its last axis.
    chi_cmb
        Optional dimensionless transverse comoving distance `D_M(z_*) / D_H` of the
        CMB last-scattering surface (`z_* ~ 1090`).
    cl_cmb_full, shell_cls, ncorr, ncorr_full_below_ell
        Full CMB convergence spectrum and shell matter spectra `(S, S, nl)` for
        the power-matched residual `z > z_max` tail (`cmb.tail_power_spectrum`).
    cl_tail, tail_latents, tail_key, lmax, nthreads
        Optional explicit tail spectrum override and Gaussian tail synthesis options.
    return_shells
        If `False`, skips materializing the `(S, ...)` per-shell convergence stack and
        contracts `nz_weights` directly via `born_source_weights`.
    """
    delta_arr = jnp.asarray(delta_shells)
    kappa_shells = None
    if return_shells:
        if chi_edges is not None:
            if chi is None:
                raise ValueError("chi is required when return_shells=True with chi_edges")
            w_mat = born_quadrature_weights(
                chi_edges,
                chi,
                omega_m0,
                omega_k0=omega_k0,
                omega_de0=omega_de0,
                omega_r0=omega_r0,
                z_of_chi=z_of_chi,
                n_quad=n_quad,
            ).astype(delta_arr.dtype)
            kappa_shells = jnp.tensordot(w_mat, delta_arr, axes=(1, 0))
        else:
            assert z_eff is not None and w_lens is not None and chi is not None and h_over_h0 is not None
            kappa_shells = born_convergence(
                delta_arr, z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0
            )
    kappa_sources = None
    if nz_weights is not None:
        if kappa_shells is not None and chi_sources is None:
            nw = jnp.asarray(nz_weights, dtype=kappa_shells.dtype)
            nw = nw / jnp.sum(nw, axis=-1, keepdims=True)
            kappa_sources = jnp.tensordot(nw, kappa_shells, axes=(-1, 0))
        else:
            w_src = born_source_weights(
                nz_weights,
                z_eff,
                w_lens,
                chi,
                h_over_h0,
                omega_m0,
                omega_k0=omega_k0,
                chi_edges=chi_edges,
                chi_sources=chi_sources,
                z_of_chi=z_of_chi,
                omega_de0=omega_de0,
                omega_r0=omega_r0,
                n_quad=n_quad,
            ).astype(delta_arr.dtype)
            kappa_sources = jnp.tensordot(w_src, delta_arr, axes=(-1, 0))
    kappa_cmb = None
    if chi_cmb is not None:
        kappa_cmb = born_cmb_convergence(
            delta_arr,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            chi_cmb,
            omega_m0,
            omega_k0=omega_k0,
            chi_edges=chi_edges,
            z_of_chi=z_of_chi,
            omega_de0=omega_de0,
            omega_r0=omega_r0,
            n_quad=n_quad,
            cl_cmb_full=cl_cmb_full,
            shell_cls=shell_cls,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
            cl_tail=cl_tail,
            tail_latents=tail_latents,
            tail_key=tail_key,
            lmax=lmax,
            nthreads=nthreads,
        )
    return BornLensingResult(
        kappa_shells=kappa_shells,
        kappa_sources=kappa_sources,
        kappa_cmb=kappa_cmb,
    )


def _cmb_tail_map(
    cl_tail: jax.Array,
    *,
    grid_key: str,
    nside: int | None,
    gl_dims: tuple[int, int] | None,
    dtype,
    tail_latents: jax.Array | None,
    tail_key: jax.Array | None,
    lmax: int | None,
    nthreads: int,
) -> jax.Array:
    if grid_key == "healpix":
        assert nside is not None
        return cmb.gaussian_map(
            cl_tail,
            nside,
            latents=tail_latents,
            key=tail_key,
            lmax=lmax,
            dtype=dtype,
            nthreads=nthreads,
        )
    assert gl_dims is not None
    tail_alm = cmb.gaussian_alm(
        cl_tail,
        latents=tail_latents,
        key=tail_key,
        lmax=lmax,
        dtype=dtype,
    )
    return sht.alm2map_gl(
        tail_alm,
        lmax=sht.alm_size_to_lmax(tail_alm.shape[-1]),
        spin=0,
        ntheta=gl_dims[0],
        nphi=gl_dims[1],
        nthreads=nthreads,
    )


def stream_born_convergence(
    alms: jax.Array,
    variances: jax.Array,
    weights: jax.Array,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    checkpoint: bool = True,
    nthreads: int = 1,
) -> jax.Array:
    """Stream correlated Gaussian `alms` `(S, nalm)` through lognormal + Born accumulation.

    Synthesizes one shell at a time inside `jax.lax.scan` (checkpointed by default)
    so reverse-mode differentiation never holds `(S, *map_shape)` arrays in memory.
    When `gen_lmax > lmax` (inferred automatically when `alms` has a higher bandlimit
    than `lmax`), accumulates shells on an anti-aliased Gauss-Legendre grid and
    low-pass filters each accumulated convergence map once at the end onto the
    output `grid` at `lmax`.

    Parameters
    ----------
    alms
        Correlated Gaussian shell `alm` array of shape `(S, nalm)`.
    variances
        Per-shell Gaussian point variance of shape `(S,)`.
    weights
        Linear shell combination weights of shape `(S,)` (returns one map) or
        `(K, S)` (returns `K` projected maps simultaneously in a single SHT pass).
    nside
        HEALPix resolution (required when `grid="healpix"`).
    lmax
        Output maximum multipole (inferred from `alms.shape[-1]` when `None`).
    gen_lmax
        Synthesis maximum multipole matching `alms` (inferred from `alms.shape[-1]` when `None`).
    shifts
        Scalar or length-`S` lognormal shift parameter.
    grid
        `"healpix"` or `"GL"`.
    gl_oversample
        Oversampling factor for `grid="GL"`.
    checkpoint
        If `True` (default), wraps each scan shell step in `jax.checkpoint` so
        reverse-mode memory scales with one shell map rather than `S` maps.
    nthreads
        Number of `ducc0` threads.
    """
    alms = jnp.asarray(alms)
    n_shells = alms.shape[0]
    alm_lmax = sht.alm_size_to_lmax(alms.shape[-1])
    lmax_eff = alm_lmax if lmax is None else int(lmax)
    gen_lmax_eff = alm_lmax if gen_lmax is None else int(gen_lmax)
    if gen_lmax_eff != alm_lmax:
        raise ValueError(f"gen_lmax={gen_lmax_eff} does not match alms lmax={alm_lmax}")
    if gen_lmax_eff < lmax_eff:
        raise ValueError(f"gen_lmax ({gen_lmax_eff}) must be >= lmax ({lmax_eff})")
    use_oversample = gen_lmax_eff > lmax_eff

    rdtype = sht._real_dtype(alms.dtype)
    variances_arr = jnp.asarray(variances, dtype=rdtype)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))
    weights_arr = jnp.asarray(weights, dtype=rdtype)
    if weights_arr.ndim == 1:
        single_out = True
        w_scan = weights_arr  # (S,)
    elif weights_arr.ndim == 2:
        single_out = False
        w_scan = jnp.swapaxes(weights_arr, 0, 1)  # (S, K)
    else:
        raise ValueError(f"Expected 1D (S,) or 2D (K, S) weights, got shape {weights_arr.shape}")

    grid_key = grid.lower()
    if grid_key == "healpix":
        if nside is None:
            raise ValueError("nside is required when grid='healpix'")
        out_gl_dims = None
    elif grid_key == "gl":
        out_gl_dims = sht.gl_shape(lmax_eff, oversample=gl_oversample)
    else:
        raise ValueError(f"Unsupported grid={grid!r}; expected 'healpix' or 'GL'")

    if use_oversample:
        l_eff = max(math.ceil(gl_oversample * gen_lmax_eff), gen_lmax_eff + (lmax_eff + 1) // 2)
        scan_gl_dims: tuple[int, int] | None = sht.gl_shape(l_eff, oversample=1.0)
        scan_map_shape: tuple[int, ...] = scan_gl_dims
    elif grid_key == "gl":
        assert out_gl_dims is not None
        scan_gl_dims = out_gl_dims
        scan_map_shape = out_gl_dims
    else:
        assert nside is not None
        scan_gl_dims = None
        scan_map_shape = (sht.nside2npix(nside),)

    half = jnp.asarray(0.5, dtype=rdtype)
    acc_shape = scan_map_shape if single_out else (weights_arr.shape[0],) + scan_map_shape
    init_acc = jnp.zeros(acc_shape, dtype=rdtype)

    def _step(kappa_acc, xs):
        alm_i, var_i, shift_i, w_i = xs
        if scan_gl_dims is not None:
            g_map = sht.alm2map_gl(
                alm_i,
                lmax=gen_lmax_eff,
                spin=0,
                ntheta=scan_gl_dims[0],
                nphi=scan_gl_dims[1],
                nthreads=nthreads,
            )
        else:
            assert nside is not None
            g_map = sht.alm2map(alm_i, nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
        delta_i = shift_i * jnp.expm1(g_map - half * var_i)
        if single_out:
            return kappa_acc + w_i * delta_i, None
        w_bcast = w_i.reshape((w_i.shape[0],) + (1,) * len(scan_map_shape))
        return kappa_acc + w_bcast * delta_i[None, ...], None

    scan_body = jax.checkpoint(_step) if checkpoint else _step
    kappa_out, _ = jax.lax.scan(
        scan_body,
        init_acc,
        (alms, variances_arr, shifts_arr, w_scan),
    )
    if not use_oversample:
        return kappa_out

    def _project_one(k_hi: jax.Array) -> jax.Array:
        k_alm = sht.map2alm_gl(k_hi, lmax_eff, spin=0, nthreads=nthreads)
        if grid_key == "gl":
            assert out_gl_dims is not None
            return sht.alm2map_gl(
                k_alm,
                lmax=lmax_eff,
                spin=0,
                ntheta=out_gl_dims[0],
                nphi=out_gl_dims[1],
                nthreads=nthreads,
            )
        assert nside is not None
        return sht.alm2map(k_alm, nside, lmax=lmax_eff, spin=0, nthreads=nthreads)

    if single_out:
        return _project_one(kappa_out)
    return jnp.stack([_project_one(kappa_out[k]) for k in range(kappa_out.shape[0])], axis=0)


def stream_born_lensing(
    alms: jax.Array,
    variances: jax.Array,
    z_eff: jax.Array | None,
    w_lens: jax.Array | None,
    chi: jax.Array | None,
    h_over_h0: jax.Array | None,
    omega_m0: float | jax.Array,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    omega_k0: float | jax.Array = 0.0,
    chi_edges: jax.Array | None = None,
    chi_sources: jax.Array | None = None,
    z_of_chi: Callable[[jax.Array], jax.Array] | None = None,
    omega_de0: float | jax.Array | None = None,
    omega_r0: float | jax.Array = 0.0,
    n_quad: int = 16,
    nz_weights: jax.Array | None = None,
    chi_cmb: float | jax.Array | None = None,
    cl_cmb_full: jax.Array | None = None,
    shell_cls: jax.Array | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    cl_tail: jax.Array | None = None,
    tail_latents: jax.Array | None = None,
    tail_key: jax.Array | None = None,
    checkpoint: bool = True,
    nthreads: int = 1,
) -> BornLensingResult:
    """Memory-efficient streaming Born lensing directly from correlated Gaussian `alms`.

    Uses a single checkpointed `jax.lax.scan` over matter shells to project
    source-bin convergence (`kappa_sources`) and/or CMB lensing (`kappa_cmb`)
    without materializing `(S, *map_shape)` shell stacks. Supports both
    GLASS point-sampled weights (`chi_edges=None`) and truncated-support
    `n_quad`-node Gauss-Legendre weights (`chi_edges` provided), as well as
    `gen_lmax > lmax` anti-aliased oversampling and `(cl_cmb_full, shell_cls)`
    power-matched CMB tails on both HEALPix and GL grids.
    """
    alms = jnp.asarray(alms)
    n_shells = alms.shape[0]
    alm_lmax = sht.alm_size_to_lmax(alms.shape[-1])
    lmax_eff = alm_lmax if lmax is None else int(lmax)
    gen_lmax_eff = alm_lmax if gen_lmax is None else int(gen_lmax)
    rdtype = sht._real_dtype(alms.dtype)
    variances_arr = jnp.asarray(variances, dtype=rdtype)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))

    rows: list[jax.Array] = []
    src_ndim: int | None = None
    n_src = 0
    if nz_weights is not None:
        w_src = born_source_weights(
            nz_weights,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            omega_m0,
            omega_k0=omega_k0,
            chi_edges=chi_edges,
            chi_sources=chi_sources,
            z_of_chi=z_of_chi,
            omega_de0=omega_de0,
            omega_r0=omega_r0,
            n_quad=n_quad,
        ).astype(rdtype)
        src_ndim = w_src.ndim
        if w_src.ndim == 1:
            rows.append(w_src[None, :])
            n_src = 1
        elif w_src.ndim == 2:
            rows.append(w_src)
            n_src = w_src.shape[0]
        else:
            raise ValueError(f"Expected 1D or 2D nz_weights, got shape {w_src.shape}")
    elif chi_cmb is None:
        if chi_edges is not None:
            if chi is None:
                raise ValueError("chi is required when nz_weights and chi_cmb are None with chi_edges")
            w_last = born_quadrature_weights(
                chi_edges,
                jnp.asarray(chi)[-1],
                omega_m0,
                omega_k0=omega_k0,
                omega_de0=omega_de0,
                omega_r0=omega_r0,
                z_of_chi=z_of_chi,
                n_quad=n_quad,
            ).astype(rdtype)
        else:
            assert z_eff is not None and w_lens is not None and chi is not None and h_over_h0 is not None
            w_last = born_weights_matrix(
                z_eff, w_lens, chi, h_over_h0, omega_m0, omega_k0=omega_k0
            )[-1].astype(rdtype)
        rows.append(w_last[None, :])
        src_ndim = 1
        n_src = 1

    has_cmb = chi_cmb is not None
    w_cmb_f64: jax.Array | None = None
    if has_cmb:
        w_cmb_f64 = born_cmb_weights(
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            chi_cmb,
            omega_m0,
            omega_k0=omega_k0,
            chi_edges=chi_edges,
            z_of_chi=z_of_chi,
            omega_de0=omega_de0,
            omega_r0=omega_r0,
            n_quad=n_quad,
        )
        rows.append(w_cmb_f64.astype(rdtype)[None, :])

    w_all = jnp.concatenate(rows, axis=0)  # (K, S)
    # Without a CMB plane and under strictly lower-triangular point Born weights,
    # shell S-1 has identically zero weight and can be skipped.
    if not has_cmb and chi_edges is None and n_shells > 1:
        alms_use = alms[:-1]
        vars_use = variances_arr[:-1]
        shifts_use = shifts_arr[:-1]
        w_use = w_all[:, :-1]
    else:
        alms_use = alms
        vars_use = variances_arr
        shifts_use = shifts_arr
        w_use = w_all

    if w_use.shape[0] == 1:
        maps_1 = stream_born_convergence(
            alms_use,
            vars_use,
            w_use[0],
            nside=nside,
            lmax=lmax_eff,
            gen_lmax=gen_lmax_eff,
            shifts=shifts_use,
            grid=grid,
            gl_oversample=gl_oversample,
            checkpoint=checkpoint,
            nthreads=nthreads,
        )
        kappa_sources = maps_1 if n_src == 1 and src_ndim == 1 else (maps_1[None, ...] if n_src == 1 else None)
        kappa_cmb = maps_1 if (has_cmb and n_src == 0) else None
    else:
        maps_k = stream_born_convergence(
            alms_use,
            vars_use,
            w_use,
            nside=nside,
            lmax=lmax_eff,
            gen_lmax=gen_lmax_eff,
            shifts=shifts_use,
            grid=grid,
            gl_oversample=gl_oversample,
            checkpoint=checkpoint,
            nthreads=nthreads,
        )
        if n_src == 0:
            kappa_sources = None
        elif src_ndim == 1:
            kappa_sources = maps_k[0]
        else:
            kappa_sources = maps_k[:n_src]
        kappa_cmb = maps_k[-1] if has_cmb else None

    if has_cmb:
        assert w_cmb_f64 is not None
        eff_cl_tail = _resolve_cmb_tail_cl(
            cl_cmb_full,
            shell_cls,
            w_cmb_f64,
            cl_tail,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full_below_ell,
        )
        if eff_cl_tail is not None:
            assert kappa_cmb is not None
            grid_key = grid.lower()
            gl_dims = (kappa_cmb.shape[0], kappa_cmb.shape[1]) if grid_key == "gl" else None
            tail = _cmb_tail_map(
                eff_cl_tail,
                grid_key=grid_key,
                nside=nside,
                gl_dims=gl_dims,
                dtype=kappa_cmb.dtype,
                tail_latents=tail_latents,
                tail_key=tail_key,
                lmax=lmax_eff,
                nthreads=nthreads,
            )
            kappa_cmb = kappa_cmb + tail

    return BornLensingResult(
        kappa_shells=None,
        kappa_sources=kappa_sources,
        kappa_cmb=kappa_cmb,
    )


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


def _resolve_hpx_analysis(
    nside: int,
    niter: int | None,
    weights: jax.Array | str | None,
) -> tuple[jax.Array | np.ndarray | None, int]:
    """Resolve HEALPix `map2alm` quadrature weights and iteration count.

    Default (`weights="pixel"`) uses HEALPix full pixel weights with `niter=1`
    (3 SHTs, <1e-7 RMS error vs exact truth) when pixel weights are available on
    disk, and falls back to uniform weights with `niter=3` otherwise.
    """
    if isinstance(weights, str):
        key = weights.lower()
        if key == "pixel":
            if sht.has_pixel_weights(nside):
                w = sht.load_pixel_weights(nside)
                return w, (1 if niter is None else int(niter))
            return None, (3 if niter is None else int(niter))
        if key == "uniform":
            return None, (3 if niter is None else int(niter))
        raise ValueError(f"Unsupported weights={weights!r}; expected 'pixel', 'uniform', None, or array")
    return weights, (3 if niter is None else int(niter))


def kappa_to_alm(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    nthreads: int = 1,
) -> jax.Array:
    """Analyze a convergence map (2D GL `(ntheta, nphi)` or 1D HEALPix `(npix,)`) to `kappa_alm`."""
    kappa = jnp.asarray(kappa)
    if kappa.ndim == 2:
        if lmax is None:
            lmax = kappa.shape[0] - 1
        return sht.map2alm_gl(kappa, lmax, spin=0, nthreads=nthreads)
    if kappa.ndim == 1:
        nside = sht.npix2nside(kappa.shape[0])
        if lmax is None:
            lmax = 3 * nside - 1
        w, eff_niter = _resolve_hpx_analysis(nside, niter, weights)
        return sht.map2alm(kappa, lmax, spin=0, niter=eff_niter, weights=w, nthreads=nthreads)
    raise ValueError(f"Expected 1D HEALPix or 2D GL kappa map, got shape {kappa.shape}")


def kappa_to_shear_alm(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    pixwin_ratio: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Transform a convergence map (2D GL or 1D HEALPix) directly to spin-2 `[E_lm, B_lm]` `(2, nalm)`."""
    kappa_alm = kappa_to_alm(kappa, lmax=lmax, niter=niter, weights=weights, nthreads=nthreads)
    lmax_eff = sht.alm_size_to_lmax(kappa_alm.shape[-1])
    return kappa_alm_to_shear_alm(kappa_alm, lmax=lmax_eff, pixwin_ratio=pixwin_ratio)


def kappa_to_shear(
    kappa: jax.Array,
    *,
    lmax: int | None = None,
    nside: int | None = None,
    niter: int | None = None,
    weights: jax.Array | str | None = "pixel",
    pixwin_ratio: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Transform a convergence map to spin-2 shear (`[gamma1, gamma2]` in HEALPix convention).

    Accepts either a 1D HEALPix map `(npix,)` or a 2D Gauss-Legendre map `(ntheta, nphi)`.
    - For HEALPix input, defaults to pixel-weighted analysis (`weights="pixel"`, `niter=1`,
      3 SHTs, <1e-7 accuracy; pass `niter=0` for 1-pass GLASS-equivalent analysis or
      `weights="uniform"` for uniform-weight Richardson iteration).
    - For GL input, performs exact 1-pass `sht.map2alm_gl`, then synthesizes onto HEALPix
      if `nside` is given, or onto the input GL grid if `nside is None`.
    """
    kappa = jnp.asarray(kappa)
    shear_alm = kappa_to_shear_alm(
        kappa,
        lmax=lmax,
        niter=niter,
        weights=weights,
        pixwin_ratio=pixwin_ratio,
        nthreads=nthreads,
    )
    lmax_eff = sht.alm_size_to_lmax(shear_alm.shape[-1])
    if nside is not None:
        return sht.alm2map(shear_alm, nside, lmax=lmax_eff, spin=2, nthreads=nthreads)
    if kappa.ndim == 1:
        return sht.alm2map(
            shear_alm, sht.npix2nside(kappa.shape[0]), lmax=lmax_eff, spin=2, nthreads=nthreads
        )
    return sht.alm2map_gl(
        shear_alm,
        lmax=lmax_eff,
        spin=2,
        ntheta=kappa.shape[0],
        nphi=kappa.shape[1],
        nthreads=nthreads,
    )


def camb_matter_shell_cls(
    pars,
    lmax: int,
    shells,
    *,
    target: str = "delta_tot",
    limber: bool = True,
    limber_lmin: int = 100,
    kmax: float = 20.0,
    n_k: int = 200,
) -> np.ndarray:
    """Compute symmetric `(S, S, lmax + 1)` matter shell `C_ell` via CAMB for a chosen perturbation variable.

    CAMB's `SplinedSourceWindow(source_type="counts")` with `counts_density=True`
    (used by `glass.ext.camb.matter_cls`) projects synchronous-gauge CDM overdensity
    `delta_cdm` rather than total matter `delta_tot` or CDM+baryon `delta_nonu`.
    For `target != "delta_cdm"`, this attaches the exact scale- and redshift-dependent
    transfer ratio `bias_kz(k, z) = sqrt(P_target(k, z) / P_cdm(k, z))` to each
    `SplinedSourceWindow`, producing true `delta_tot` (for lensing with total
    `Omega_m0`) or `delta_nonu` (CDM+baryon) shell spectra across all scales and
    redshifts, including the neutrino free-streaming transition.

    Parameters
    ----------
    pars
        Configured `camb.CAMBparams` instance.
    lmax
        Maximum multipole (inclusive).
    shells
        Sequence of radial windows, each either a GLASS `RadialWindow` (with `.za`,
        `.wa`) or a `(za, wa)` tuple.
    target
        CAMB transfer variable to project: `"delta_tot"` (default, total matter for
        lensing), `"delta_nonu"` (CDM + baryons), or `"delta_cdm"` (matches
        `glass.ext.camb.matter_cls`).
    limber, limber_lmin
        Passed to `pars.SourceTerms.limber_windows` and `limber_phi_lmin`.
    kmax, n_k
        Maximum wavenumber `[Mpc^-1]` and log-spaced grid size for `bias_kz(k, z)`.
        The high-`k` asymptotic ratio at `kmax` is extended flat to `1e4 Mpc^-1` so
        low-redshift shells never exceed the `k_bias` table bounds.
    """
    import camb

    windows_zw = [
        (np.asarray(w.za, dtype=np.float64), np.asarray(w.wa, dtype=np.float64))
        if hasattr(w, "za")
        else (np.asarray(w[0], dtype=np.float64), np.asarray(w[1], dtype=np.float64))
        for w in shells
    ]
    n_shells = len(windows_zw)

    want_nl = pars.NonLinear in (camb.model.NonLinear_pk, camb.model.NonLinear_both)
    z_max_shells = max(float(np.max(za)) for za, _ in windows_zw)

    if target != "delta_cdm":
        pk_target = camb.get_matter_power_interpolator(
            pars,
            nonlinear=want_nl,
            hubble_units=False,
            k_hunit=False,
            kmax=kmax,
            zmax=z_max_shells + 0.1,
            var1=target,
            var2=target,
        )
        pk_cdm = camb.get_matter_power_interpolator(
            pars,
            nonlinear=want_nl,
            hubble_units=False,
            k_hunit=False,
            kmax=kmax,
            zmax=z_max_shells + 0.1,
            var1="delta_cdm",
            var2="delta_cdm",
        )
        k_lo = max(float(pk_target.kmin), float(pk_cdm.kmin), 1e-5)
        k_hi = min(float(pk_target.kmax), float(pk_cdm.kmax), kmax)
        k_eval = np.geomspace(k_lo, k_hi, n_k)
        # Pad ends flat so SetTable2DBias covers any k required by low-z or high-l shells
        k_bias = np.concatenate([[1e-6], k_eval, [1e4]])

    p = pars.copy()
    p.WantTransfer = False
    p.WantCls = True
    p.Want_CMB = False
    p.min_l = 1
    p.set_for_lmax(lmax)
    p.NonLinear = pars.NonLinear
    p.SourceTerms.limber_windows = limber
    p.SourceTerms.limber_phi_lmin = limber_lmin
    p.SourceTerms.counts_density = True
    p.SourceTerms.counts_redshift = False
    p.SourceTerms.counts_lensing = False
    p.SourceTerms.counts_velocity = False
    p.SourceTerms.counts_radial = False
    p.SourceTerms.counts_timedelay = False
    p.SourceTerms.counts_ISW = False
    p.SourceTerms.counts_potential = False
    p.SourceTerms.counts_evolve = False

    source_windows = []
    for za, wa in windows_zw:
        if target == "delta_cdm":
            sw = camb.sources.SplinedSourceWindow(z=za, W=wa, source_type="counts")
        else:
            p_t = pk_target.P(za, k_eval, grid=True).T  # (n_k, n_z)
            p_c = pk_cdm.P(za, k_eval, grid=True).T
            ratio = np.sqrt(np.maximum(p_t, 0.0) / np.maximum(p_c, 1e-300))
            bkz = np.ascontiguousarray(
                np.vstack([ratio[:1, :], ratio, ratio[-1:, :]]),
                dtype=np.float64,
            )
            sw = camb.sources.SplinedSourceWindow(
                z=za, W=wa, k_bias=k_bias, bias_kz=bkz, source_type="counts"
            )
        source_windows.append(sw)
    p.SourceWindows = source_windows

    d = camb.get_results(p).get_source_cls_dict(lmax=lmax, raw_cl=True)
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(i + 1):
            c_ij = np.asarray(d[f"W{i + 1}xW{j + 1}"], dtype=np.float64)[: lmax + 1]
            cls[i, j] = c_ij
            cls[j, i] = c_ij
    return cls
