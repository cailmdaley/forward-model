"""Differentiable correlated lognormal spherical shell synthesis.

Pure functional pipeline mapping target angular power spectra `shell_cls`
and explicit real white-noise `latents` to correlated lognormal HEALPix
matter shells, with no internal RNG.

Includes a differentiable Gauss-Newton solver matching `glass.grf.solve`
(`solve_gaussian_spectrum` / `solve_gaussian_spectra`), backed by `ducc0`
Gauss-Legendre `m = 0` Legendre transforms via `jaxbind` and exact implicit
differentiation (JVP and VJP) via `jax.lax.custom_linear_solve`.
"""

from __future__ import annotations

from functools import lru_cache, partial
import math

import ducc0
import jax
import jax.numpy as jnp
from jaxbind import get_linear_call, load_kwargs
import numpy as np

from . import sht

_R2C = {
    np.dtype(np.float32): np.dtype(np.complex64),
    np.dtype(np.float64): np.dtype(np.complex128),
}


def _gl_syn_impl(out, args, kwargs_dump):
    (x,) = args
    kw = load_kwargs(kwargs_dump)
    n = x.shape[0]
    alm = x.astype(_R2C[x.dtype])[None, :]
    res = ducc0.sht.synthesis_2d(
        alm=alm,
        lmax=n - 1,
        mmax=0,
        spin=0,
        geometry="GL",
        ntheta=n,
        nphi=1,
        nthreads=kw["nthreads"],
    )
    out[0][...] = res[0, :, 0]


def _gl_adj_impl(out, args, kwargs_dump):
    (x,) = args
    kw = load_kwargs(kwargs_dump)
    n = x.shape[0]
    res = ducc0.sht.adjoint_synthesis_2d(
        map=x[None, :, None],
        lmax=n - 1,
        mmax=0,
        spin=0,
        geometry="GL",
        nthreads=kw["nthreads"],
    )
    out[0][...] = res[0, :].real


def _gl_abstract(*args, **kwargs):
    (x,) = args
    return ((x.shape, x.dtype),)


_gl_syn_prim = get_linear_call(_gl_syn_impl, _gl_adj_impl, _gl_abstract, _gl_abstract)
_gl_adj_prim = get_linear_call(_gl_adj_impl, _gl_syn_impl, _gl_abstract, _gl_abstract)


@lru_cache(maxsize=64)
def _gl_weights(n: int) -> np.ndarray:
    """Return Gauss-Legendre ring quadrature weights summing to 4*pi."""
    return np.asarray(ducc0.sht.get_gridweights("GL", n), dtype=np.float64)


def _gl_syn(a: jax.Array, nthreads: int = 1) -> jax.Array:
    (out,) = _gl_syn_prim(a, nthreads=nthreads)
    return out


def _gl_adj(xi: jax.Array, nthreads: int = 1) -> jax.Array:
    (out,) = _gl_adj_prim(xi, nthreads=nthreads)
    return out


def cl2corr(cl: jax.Array, *, nthreads: int = 1) -> jax.Array:
    """Transform angular power spectrum `C_ell` to correlation `xi(theta)` on GL nodes."""
    n = cl.shape[0]
    ell = jnp.arange(n, dtype=cl.dtype)
    sqrt_d = jnp.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
    return _gl_syn(sqrt_d * cl, nthreads=nthreads)


def corr2cl(corr: jax.Array, *, nthreads: int = 1) -> jax.Array:
    """Transform correlation `xi(theta)` on GL nodes back to `C_ell`."""
    n = corr.shape[0]
    ell = jnp.arange(n, dtype=corr.dtype)
    inv_sqrt_d = jnp.sqrt((4.0 * math.pi) / (2.0 * ell + 1.0))
    w_gl = jnp.asarray(_gl_weights(n), dtype=corr.dtype)
    return inv_sqrt_d * _gl_adj(w_gl * corr, nthreads=nthreads)


def cl2var(cl: jax.Array) -> jax.Array:
    """Compute zero-lag point variance `sum_ell (2*ell + 1) / (4*pi) * C_ell`."""
    ell = jnp.arange(cl.shape[-1], dtype=cl.dtype)
    return jnp.sum(((2.0 * ell + 1.0) / (4.0 * math.pi)) * cl, axis=-1)


def _scale_relerr(fl: jax.Array, cl: jax.Array) -> jax.Array:
    """Relative error guarded against zero crossings in cross-spectra."""
    cl_max = jnp.maximum(jnp.max(jnp.abs(cl)), jnp.asarray(1e-30, dtype=cl.dtype))
    denom = jnp.abs(cl) + jnp.asarray(1e-12, dtype=cl.dtype) * cl_max
    return jnp.max(jnp.abs(fl) / denom)


def _pcg_spd(matvec, precond, b: jax.Array, tol: float = 1e-12, maxiter: int = 60) -> jax.Array:
    """Preconditioned conjugate gradient for a symmetric positive-definite linear operator."""
    b_norm = jnp.linalg.norm(b)

    def _solve(_):
        x0 = jnp.zeros_like(b)
        r0 = b
        z0 = precond(r0)
        p0 = z0
        rz0 = jnp.dot(r0, z0)
        tol_abs = jnp.asarray(tol, dtype=b.dtype) * b_norm

        def cond(state):
            _, r, _, _, it = state
            return (it < maxiter) & (jnp.linalg.norm(r) > tol_abs)

        def body(state):
            x, r, p, rz, it = state
            ap = matvec(p)
            pap = jnp.dot(p, ap)
            alpha = jnp.where(pap > 0.0, rz / jnp.where(pap > 0.0, pap, 1.0), 0.0)
            x_new = x + alpha * p
            r_new = r - alpha * ap
            z_new = precond(r_new)
            rz_new = jnp.dot(r_new, z_new)
            beta = jnp.where(rz > 0.0, rz_new / jnp.where(rz > 0.0, rz, 1.0), 0.0)
            p_new = z_new + beta * p
            return (x_new, r_new, p_new, rz_new, it + 1)

        x_sol, _, _, _, _ = jax.lax.while_loop(cond, body, (x0, r0, p0, rz0, jnp.int32(0)))
        return x_sol

    return jax.lax.cond(b_norm == 0.0, lambda _: jnp.zeros_like(b), _solve, operand=None)


@partial(jax.custom_jvp, nondiff_argnums=(2, 3, 4, 5, 6))
def _solve_single_cl_core(
    cl: jax.Array,
    shift_prod: jax.Array,
    pad: int,
    cltol: float,
    maxiter: int,
    fix_monopole: bool,
    nthreads: int,
) -> jax.Array:
    """Gauss-Newton solver for `P_n L^{-1}(shift_prod * expm1(L(Z_N G))) = cl`."""
    n = cl.shape[0]
    dtype = cl.dtype
    mask = jnp.ones(n, dtype=dtype)
    if fix_monopole:
        mask = mask.at[0].set(0.0)

    # Direct band-limited inverse as initial guess (matching glass.grf.compute)
    xi_init = cl2corr(cl, nthreads=nthreads)
    arg = jnp.maximum(1.0 + xi_init / shift_prod, jnp.asarray(1e-12, dtype=dtype))
    gl0 = corr2cl(jnp.log(arg), nthreads=nthreads) * mask

    def eval_residual(gl):
        gt = cl2corr(jnp.pad(gl, (0, pad)), nthreads=nthreads)
        rl = corr2cl(shift_prod * jnp.expm1(gt), nthreads=nthreads)[:n]
        fl = (rl - cl) * mask
        return gt, fl, _scale_relerr(fl, cl)

    gt0, fl0, err0 = eval_residual(gl0)

    def outer_cond(state):
        _, _, _, err, it, converged = state
        return (it < maxiter) & (err > cltol) & (~converged)

    def outer_body(state):
        gl, gt, fl, err, it, _ = state
        ft = cl2corr(jnp.pad(fl, (0, pad)), nthreads=nthreads)
        dt = shift_prod * jnp.exp(gt)
        xl0 = -corr2cl(ft / dt, nthreads=nthreads)[:n] * mask

        # Backtracking line search halving the Gauss-Newton step until error decreases
        def ls_cond(ls_state):
            _, _, _, err_try, ls_it, improved = ls_state
            return (~improved) & (ls_it < 25)

        def ls_body(ls_state):
            xl, _, _, _, ls_it, _ = ls_state
            gl_try = gl + xl
            gt_try, fl_try, err_try = eval_residual(gl_try)
            improved = err_try <= err
            xl_next = jnp.where(improved, xl, 0.5 * xl)
            return (xl_next, gt_try, fl_try, err_try, ls_it + 1, improved)

        init_ls = (xl0, gt, fl, err, jnp.int32(0), jnp.bool_(False))
        xl_acc, gt_new, fl_new, err_new, _, improved = jax.lax.while_loop(
            ls_cond, ls_body, init_ls
        )
        gl_new = jnp.where(improved, gl + xl_acc, gl)
        gt_new = jnp.where(improved, gt_new, gt)
        fl_new = jnp.where(improved, fl_new, fl)
        err_new = jnp.where(improved, err_new, err)
        step_small = _scale_relerr(xl_acc, gl_new) <= cltol
        done = (~improved) | step_small
        return (gl_new, gt_new, fl_new, err_new, it + 1, done)

    init_state = (gl0, gt0, fl0, err0, jnp.int32(0), jnp.bool_(False))
    gl_star, _, _, _, _, _ = jax.lax.while_loop(outer_cond, outer_body, init_state)
    return gl_star


@_solve_single_cl_core.defjvp
def _solve_single_cl_jvp(
    pad: int,
    cltol: float,
    maxiter: int,
    fix_monopole: bool,
    nthreads: int,
    primals,
    tangents,
):
    cl, shift_prod = primals
    cl_dot, shift_prod_dot = tangents

    gl_star = _solve_single_cl_core(
        cl, shift_prod, pad, cltol, maxiter, fix_monopole, nthreads
    )

    n = cl.shape[0]
    n_pad = n + pad
    dtype = cl.dtype
    mask = jnp.ones(n, dtype=dtype)
    if fix_monopole:
        mask = mask.at[0].set(0.0)

    ell_n = jnp.arange(n, dtype=dtype)
    sqrt_d = jnp.sqrt((2.0 * ell_n + 1.0) / (4.0 * math.pi))
    inv_sqrt_d = 1.0 / sqrt_d
    w_gl = jnp.asarray(_gl_weights(n_pad), dtype=dtype)

    gt = cl2corr(jnp.pad(gl_star, (0, pad)), nthreads=nthreads)
    fprime = shift_prod * jnp.exp(gt)
    rl = corr2cl(shift_prod * jnp.expm1(gt), nthreads=nthreads)[:n]

    # Implicit equation: J_G dG = mask * (cl_dot - (rl / shift_prod) * shift_prod_dot)
    # Using J_G = D_n^{-1/2} S D_n^{1/2}, where S is symmetric positive-definite:
    #   S(y) = mask * (S_GL^T (w_gl * fprime * S_GL(pad(mask * y))))[:n] + (1 - mask) * y
    def s_matvec(y):
        y_pad = jnp.pad(y * mask, (0, pad))
        z = _gl_syn(y_pad, nthreads=nthreads)
        out = _gl_adj(w_gl * fprime * z, nthreads=nthreads)[:n]
        return out * mask + y * (1.0 - mask)

    def s_precond(r):
        r_pad = jnp.pad(r * mask, (0, pad))
        z = _gl_syn(r_pad, nthreads=nthreads)
        out = _gl_adj((w_gl / fprime) * z, nthreads=nthreads)[:n]
        return out * mask + r * (1.0 - mask)

    rhs = mask * (cl_dot - (rl / shift_prod) * shift_prod_dot)
    rhs_scaled = sqrt_d * rhs

    y_sol = jax.lax.custom_linear_solve(
        s_matvec,
        rhs_scaled,
        solve=lambda mv, b: _pcg_spd(mv, s_precond, b),
        symmetric=True,
    )
    gl_dot = inv_sqrt_d * y_sol
    return gl_star, gl_dot


def solve_gaussian_spectrum(
    cl: jax.Array,
    shift1: float | jax.Array = 1.0,
    shift2: float | jax.Array | None = None,
    *,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Solve for the Gaussian spectrum `G_ell` whose lognormal transform reproduces `cl`.

    Differentiable with respect to `cl`, `shift1`, and `shift2` under `jax.jvp`
    and `jax.grad`/`jax.vjp` via implicit differentiation.
    """
    cl = jnp.asarray(cl)
    n = cl.shape[0]
    if pad is None:
        pad = 2 * n
    if shift2 is None:
        shift2 = shift1
    shift_prod = jnp.asarray(shift1, dtype=cl.dtype) * jnp.asarray(shift2, dtype=cl.dtype)
    if fix_monopole is None:
        fix_monopole = True
    return _solve_single_cl_core(
        cl, shift_prod, int(pad), float(cltol), int(maxiter), bool(fix_monopole), int(nthreads)
    )


def gaussian_to_lognormal_spectrum(
    gl: jax.Array,
    shift1: float | jax.Array = 1.0,
    shift2: float | jax.Array | None = None,
    *,
    pad: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Evaluate the lognormal angular spectrum realized by Gaussian spectrum `gl`.

    Computes `P_n L^{-1}(shift1 * shift2 * expm1(L(pad(gl))))` using the same
    padded Gauss-Legendre Legendre transform as `solve_gaussian_spectrum`.
    """
    gl = jnp.asarray(gl)
    n = gl.shape[0]
    if pad is None:
        pad = 2 * n
    if shift2 is None:
        shift2 = shift1
    shift_prod = jnp.asarray(shift1, dtype=gl.dtype) * jnp.asarray(shift2, dtype=gl.dtype)
    gt = cl2corr(jnp.pad(gl, (0, int(pad))), nthreads=int(nthreads))
    return corr2cl(shift_prod * jnp.expm1(gt), nthreads=int(nthreads))[:n]


def solve_gaussian_spectra(
    shell_cls: jax.Array,
    shifts: float | jax.Array = 1.0,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool = True,
    nthreads: int = 1,
) -> jax.Array:
    """Solve for the symmetric `(S, S, lmax + 1)` matrix of Gaussian shell spectra.

    Solves the lower triangle `(i, j)` with `i - j <= ncorr` (or all `j <= i`
    when `ncorr is None`) across all multipoles, and zeroes pairs beyond `ncorr`
    at `ell >= ncorr_full_below_ell`. When `ncorr_full_below_ell > 0` and
    `ncorr` truncates distant pairs, solves distant pairs (`i - j > ncorr`) on
    `ell < ncorr_full_below_ell` so low-ell full-Cholesky correlation retains
    negative distant-shell cross-correlations.
    """
    shell_cls = jnp.asarray(shell_cls)
    n_shells, _, n_ell = shell_cls.shape
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=shell_cls.dtype), (n_shells,))
    if pad is None:
        pad = 2 * n_ell
    l_cut = max(0, min(int(ncorr_full_below_ell), n_ell))
    if ncorr is None or l_cut >= n_ell:
        max_lag = n_shells - 1
    else:
        max_lag = min(int(ncorr), n_shells - 1)

    band_i: list[int] = []
    band_j: list[int] = []
    far_i: list[int] = []
    far_j: list[int] = []
    for i in range(n_shells):
        for j in range(i + 1):
            if i - j <= max_lag:
                band_i.append(i)
                band_j.append(j)
            elif l_cut > 0:
                far_i.append(i)
                far_j.append(j)

    gls = jnp.zeros_like(shell_cls)
    if band_i:
        bi = np.asarray(band_i, dtype=np.int32)
        bj = np.asarray(band_j, dtype=np.int32)
        cls_band = shell_cls[bi, bj]
        sp_band = shifts_arr[bi] * shifts_arr[bj]
        gl_band = jax.lax.map(
            lambda pair: _solve_single_cl_core(
                pair[0],
                pair[1],
                int(pad),
                float(cltol),
                int(maxiter),
                bool(fix_monopole),
                int(nthreads),
            ),
            (cls_band, sp_band),
        )
        gls = gls.at[bi, bj].set(gl_band)
        off = bi != bj
        if np.any(off):
            gls = gls.at[bj[off], bi[off]].set(gl_band[off])

    if far_i:
        fi = np.asarray(far_i, dtype=np.int32)
        fj = np.asarray(far_j, dtype=np.int32)
        cls_far = shell_cls[fi, fj, :l_cut]
        sp_far = shifts_arr[fi] * shifts_arr[fj]
        pad_low = 2 * l_cut
        gl_far = jax.lax.map(
            lambda pair: _solve_single_cl_core(
                pair[0],
                pair[1],
                int(pad_low),
                float(cltol),
                int(maxiter),
                bool(fix_monopole),
                int(nthreads),
            ),
            (cls_far, sp_far),
        )
        gls = gls.at[fi, fj, :l_cut].set(gl_far)
        gls = gls.at[fj, fi, :l_cut].set(gl_far)

    return gls


# Smallest eigenvalue allowed in the shells' Gaussian correlation matrix.
CORRELATION_FLOOR = 0.01


def ensure_positive_definite(
    gls: jax.Array,
    *,
    floor: float = CORRELATION_FLOOR,
) -> tuple[jax.Array, jax.Array]:
    """Shrink off-diagonal shell cross-spectra where the correlation matrix dips below `floor`.

    Thin nearby shells are strongly lognormal on small scales, where their
    Gaussianised neighbour correlations can lose positive definiteness. At each
    multipole where the smallest eigenvalue of the correlation matrix falls
    below `floor`, every off-diagonal cross-spectrum is scaled by the single
    factor that raises the minimum eigenvalue to `floor`; diagonal auto-spectra
    never change.

    Pure JAX function, differentiable with respect to `gls`.

    Returns
    -------
    gls_pd
        Symmetric `(S, S, nl)` regularized Gaussian shell spectra.
    factor
        Per-multipole cross-spectrum shrinkage factor of shape `(nl,)` in `(0, 1]`.
    """
    gls = jnp.asarray(gls)
    dtype = gls.dtype
    n_shells = gls.shape[0]
    g = jnp.moveaxis(gls, -1, 0)  # (nl, S, S)
    diag = jnp.diagonal(g, axis1=-2, axis2=-1)  # (nl, S)
    active = diag > 0.0
    scale = jnp.sqrt(jnp.where(active, diag, 1.0))
    eye = jnp.eye(n_shells, dtype=dtype)[None, :, :]
    active2d = active[:, :, None] & active[:, None, :]
    corr = jnp.where(active2d, g / (scale[:, :, None] * scale[:, None, :]), 0.0)
    corr = corr + jnp.where(active[:, :, None], 0.0, eye)
    corr = 0.5 * (corr + jnp.swapaxes(corr, -1, -2))

    smallest = jnp.linalg.eigvalsh(corr)[:, 0]  # (nl,)
    floor_j = jnp.asarray(floor, dtype=dtype)
    need = smallest < floor_j
    denom = jnp.maximum(1.0 - jnp.minimum(smallest, 1.0 - 1e-6), 1e-6)
    factor = jnp.where(need, (1.0 - floor_j) / denom, jnp.ones_like(smallest))

    off_diag = 1.0 - jnp.eye(n_shells, dtype=dtype)[None, :, :]
    mult = jnp.eye(n_shells, dtype=dtype)[None, :, :] + off_diag * factor[:, None, None]
    gls_pd = jnp.moveaxis(g * mult, 0, -1)
    return gls_pd, factor


def _safe_cholesky_per_ell(gls: jax.Array) -> jax.Array:
    """Compute lower-triangular Cholesky factor `(lmax + 1, S, S)` with safe zero-mode handling."""
    # gls: (S, S, nl) -> g: (nl, S, S)
    g = jnp.moveaxis(gls, -1, 0)
    n_shells = g.shape[-1]
    diag = jnp.diagonal(g, axis1=-2, axis2=-1)  # (nl, S)
    active = diag > 0.0
    active2d = active[:, :, None] & active[:, None, :]
    eye = jnp.eye(n_shells, dtype=g.dtype)[None, :, :]
    g_safe = jnp.where(active2d, g, 0.0) + jnp.where(active[:, :, None], 0.0, eye)
    chol_safe = jnp.linalg.cholesky(g_safe)
    return jnp.where(active[:, :, None], chol_safe, 0.0)


def iternorm_weights(gls: jax.Array, ncorr: int) -> list[jax.Array]:
    """Compute banded conditional-Gaussian weights matching `glass.fields.iternorm`.

    Returns a list of length `S`; entry `i` has shape `(lmax + 1, min(i, ncorr) + 1)`
    ordered from oldest correlated latent `i - min(i, ncorr)` to current latent `i`.
    """
    n_shells, _, nl = gls.shape
    dtype = gls.dtype
    k = int(ncorr)
    m = jnp.zeros((nl, k, k), dtype=dtype)
    a = jnp.zeros((nl, k), dtype=dtype)
    s = jnp.ones((nl,), dtype=dtype)
    weights: list[jax.Array] = []

    for i in range(n_shells):
        if i > 0:
            atm = (a[:, None, :] @ m)  # (nl, 1, k)
            m_pad = jnp.concatenate([m, jnp.zeros((nl, m.shape[-2], 1), dtype=dtype)], axis=-1)
            u = jnp.where(s > 0.0, jnp.ones((nl,), dtype=dtype), jnp.zeros((nl,), dtype=dtype))
            r = jnp.concatenate([-atm, u[:, None, None]], axis=-1)
            s_safe = jnp.where(s > 0.0, s, jnp.ones((nl,), dtype=dtype))
            r = r / s_safe[:, None, None]
            m = jnp.concatenate([m_pad, r], axis=-2)
            m = m[:, m.shape[-2] - k :, m.shape[-1] - k :]

        # Build correlation vector c of length k ordered oldest -> newest (lags k..1)
        c_cols = []
        for lag in range(k, 0, -1):
            j = i - lag
            if j >= 0:
                c_cols.append(gls[i, j])
            else:
                c_cols.append(jnp.zeros((nl,), dtype=dtype))
        c = jnp.stack(c_cols, axis=-1) if k > 0 else jnp.zeros((nl, 0), dtype=dtype)

        a = (m @ c[:, :, None])[:, :, 0]
        s_sq = gls[i, i] - jnp.sum(a * a, axis=-1)
        s_pos = s_sq > 0.0
        s = jnp.where(s_pos, jnp.sqrt(jnp.where(s_pos, s_sq, 1.0)), 0.0)

        w_full = jnp.concatenate([a, s[:, None]], axis=-1)  # (nl, k + 1)
        n_used = min(i, k) + 1
        weights.append(w_full[:, (k + 1) - n_used :])

    return weights


_iternorm_weights = iternorm_weights


def correlate_latents(
    gls: jax.Array,
    latents: jax.Array,
    lmax: int | None = None,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
) -> jax.Array:
    """Correlate real white-noise `latents` of shape `(S, n_real)` into complex `alms` `(S, nalm)`.

    Each entry of `latents` is an independent standard normal variate `N(0, 1)`,
    packed in the isometric real harmonic ordering of `sht.real_to_complex_alm`.
    Preserves `latents.dtype` (`float32 -> complex64`, `float64 -> complex128`)
    while computing the small 1D spectral factorization in `gls.dtype`.

    When `ncorr` is set and `ncorr_full_below_ell > 0`, multipoles
    `ell < ncorr_full_below_ell` use the full `(S, S)` Cholesky factor while
    `ell >= ncorr_full_below_ell` use banded `iternorm` of lag `ncorr`.
    """
    gls = jnp.asarray(gls)
    latents = jnp.asarray(latents)
    rdtype = sht._real_dtype(latents.dtype)
    n_shells, _, nl = gls.shape
    if lmax is None:
        lmax = nl - 1
    gls_use = gls[:, :, : lmax + 1]
    u = sht.real_to_complex_alm(latents, lmax)  # (S, nalm)
    u_list = [x[0] for x in jnp.split(u, n_shells, axis=0)]
    ell, _ = sht.alm_ell_m(lmax)
    ell_j = jnp.asarray(ell)
    l_cut = max(0, min(int(ncorr_full_below_ell), lmax + 1))

    if ncorr is None or ncorr >= n_shells - 1 or l_cut >= lmax + 1:
        chol = _safe_cholesky_per_ell(gls_use).astype(rdtype)  # (lmax+1, S, S)
        alms = []
        for i in range(n_shells):
            acc = u_list[0] * chol[ell_j, i, 0]
            for j in range(1, i + 1):
                acc = acc + u_list[j] * chol[ell_j, i, j]
            alms.append(acc)
        return jnp.stack(alms, axis=0)

    if l_cut == 0:
        weights = iternorm_weights(gls_use, int(ncorr))
        alms = []
        for i in range(n_shells):
            w_i = weights[i].astype(rdtype)  # (lmax+1, n_used)
            n_used = w_i.shape[-1]
            j0 = i - n_used + 1
            acc = u_list[j0] * w_i[ell_j, 0]
            for r in range(1, n_used):
                acc = acc + u_list[j0 + r] * w_i[ell_j, r]
            alms.append(acc)
        return jnp.stack(alms, axis=0)

    # Hybrid: full (S, S) Cholesky for ell < l_cut, banded iternorm for ell >= l_cut.
    weights_hi = iternorm_weights(gls_use[:, :, l_cut:], int(ncorr))
    alms_list = []
    for i in range(n_shells):
        w_hi = weights_hi[i].astype(rdtype)
        n_used = w_hi.shape[-1]
        w_i = jnp.concatenate([jnp.zeros((l_cut, n_used), dtype=rdtype), w_hi], axis=0)
        j0 = i - n_used + 1
        acc = u_list[j0] * w_i[ell_j, 0]
        for r in range(1, n_used):
            acc = acc + u_list[j0 + r] * w_i[ell_j, r]
        alms_list.append(acc)
    alms = jnp.stack(alms_list, axis=0)

    low_idx = np.flatnonzero(ell < l_cut)
    ell_low = jnp.asarray(ell[low_idx])
    chol_low = _safe_cholesky_per_ell(gls_use[:, :, :l_cut]).astype(rdtype)  # (l_cut, S, S)
    u_low = u[:, low_idx]  # (S, n_low)
    alms_low = jax.vmap(lambda ek, uk: chol_low[ek] @ uk, in_axes=(0, 1), out_axes=1)(
        ell_low, u_low
    )
    return alms.at[:, low_idx].set(alms_low)


def _oversampled_gl_shape(lmax: int, gen_lmax: int, gl_oversample: float) -> tuple[int, int]:
    """Return `(ntheta, nphi)` for anti-aliased GL synthesis at `gen_lmax` filtered to `lmax`.

    Enforces `2 * ntheta - 1 >= 2 * gen_lmax + lmax` so quadratic mode-mixing products
    of a `gen_lmax`-bandlimited Gaussian field have zero quadrature aliasing onto `ell <= lmax`.
    """
    l_eff = max(math.ceil(gl_oversample * gen_lmax), gen_lmax + (lmax + 1) // 2)
    return sht.gl_shape(l_eff, oversample=1.0)


def gaussian_alms_to_lognormal_shells(
    alms: jax.Array,
    variances: jax.Array,
    nside: int | None = None,
    *,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    shifts: float | jax.Array = 1.0,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    nthreads: int = 1,
) -> jax.Array:
    """Synthesize Gaussian `alms` `(S, nalm)` to maps and apply the lognormal transform.

    For each shell `i`:
        g_i = alm2map(alms[i], ...)
        delta_i = shifts[i] * (exp(g_i - variances[i] / 2) - 1)

    When `gen_lmax > lmax`, synthesizes `g_i` at `gen_lmax` on an anti-aliased
    Gauss-Legendre grid (`2 * ntheta - 1 >= 2 * gen_lmax + lmax`), applies the
    lognormal transform there, extracts unaliased harmonics up to `lmax` via exact
    single-pass `sht.map2alm_gl`, and synthesizes the bandlimited map onto the
    requested output `grid`.

    Parameters
    ----------
    lmax
        Output maximum multipole (defaults to `alm_size_to_lmax(alms.shape[-1])`).
    gen_lmax
        Synthesis maximum multipole matching `alms` (defaults to `alm_size_to_lmax(alms.shape[-1])`).
        Setting `gen_lmax > lmax` (e.g. `3 * nside - 1` with `lmax = 2 * nside`)
        suppresses high-`ell` mode-mixing aliasing from `exp(g)`.
    grid
        `"healpix"` (default, requires `nside`, returns `(S, 12 * nside**2)`) or
        `"GL"` (Gauss-Legendre 2D grid, returns `(S, ntheta, nphi)`).
    gl_oversample
        Oversampling factor for `grid="GL"` (`ntheta = ceil(gl_oversample * lmax) + 1`).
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
    rdtype = sht._real_dtype(alms.dtype)
    variances_arr = jnp.asarray(variances, dtype=rdtype)
    shifts_arr = jnp.broadcast_to(jnp.asarray(shifts, dtype=rdtype), (n_shells,))
    half = jnp.asarray(0.5, dtype=rdtype)

    grid_key = grid.lower()
    if grid_key == "healpix":
        if nside is None:
            raise ValueError("nside is required when grid='healpix'")
    elif grid_key != "gl":
        raise ValueError(f"Unsupported grid={grid!r}; expected 'healpix' or 'GL'")

    use_oversample = gen_lmax_eff > lmax_eff
    gen_gl_dims = (
        _oversampled_gl_shape(lmax_eff, gen_lmax_eff, gl_oversample) if use_oversample else None
    )

    alms_list = [x[0] for x in jnp.split(alms, n_shells, axis=0)]
    shells = []
    for i in range(n_shells):
        if use_oversample:
            assert gen_gl_dims is not None
            g_map = sht.alm2map_gl(
                alms_list[i],
                lmax=gen_lmax_eff,
                spin=0,
                ntheta=gen_gl_dims[0],
                nphi=gen_gl_dims[1],
                nthreads=nthreads,
            )
            delta_hi = shifts_arr[i] * jnp.expm1(g_map - half * variances_arr[i])
            alm_lo = sht.map2alm_gl(delta_hi, lmax_eff, spin=0, nthreads=nthreads)
            if grid_key == "gl":
                delta = sht.alm2map_gl(
                    alm_lo, lmax=lmax_eff, spin=0, oversample=gl_oversample, nthreads=nthreads
                )
            else:
                assert nside is not None
                delta = sht.alm2map(alm_lo, nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
        elif grid_key == "gl":
            g_map = sht.alm2map_gl(
                alms_list[i], lmax=lmax_eff, spin=0, oversample=gl_oversample, nthreads=nthreads
            )
            delta = shifts_arr[i] * jnp.expm1(g_map - half * variances_arr[i])
        else:
            assert nside is not None
            g_map = sht.alm2map(alms_list[i], nside, lmax=lmax_eff, spin=0, nthreads=nthreads)
            delta = shifts_arr[i] * jnp.expm1(g_map - half * variances_arr[i])
        shells.append(delta)
    return jnp.stack(shells, axis=0)


def lognormal_shells(
    shell_cls: jax.Array,
    latents: jax.Array,
    nside: int | None = None,
    *,
    shifts: float | jax.Array = 1.0,
    lmax: int | None = None,
    gen_lmax: int | None = None,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
    pad: int | None = None,
    cltol: float = 1e-10,
    maxiter: int = 30,
    fix_monopole: bool = True,
    grid: str = "healpix",
    gl_oversample: float = 1.0,
    dtype=None,
    nthreads: int = 1,
) -> jax.Array:
    """Generate correlated lognormal matter shells from target `shell_cls` and `latents`.

    Pure function with no internal RNG, differentiable with respect to both
    `shell_cls` and `latents`.

    Parameters
    ----------
    shell_cls
        Symmetric target angular power spectra of shape `(n_shells, n_shells, nl)`.
    latents
        Independent standard-normal real harmonic latents of shape `(n_shells, n_real)`,
        where `n_real = 2 * sht.nalm(gen_lmax) - gen_lmax - 1` (`gen_lmax` defaults to `lmax`).
    nside
        HEALPix resolution parameter (required when `grid="healpix"`, ignored for `grid="GL"`).
    shifts
        Scalar or length-`n_shells` lognormal shift parameter `lambda`.
    lmax
        Output maximum multipole (defaults to `shell_cls.shape[-1] - 1`).
    gen_lmax
        Optional oversampled synthesis multipole (`>= lmax`, e.g. `3 * nside - 1`
        with `lmax = 2 * nside`). Solves and correlates Gaussian shells up to
        `gen_lmax`, evaluates `exp(g)` on an anti-aliased GL grid, and low-pass
        filters to `lmax` on the output grid to suppress mode-mixing aliasing.
    ncorr
        Maximum shell lag to correlate (`None` correlates all shells via Cholesky).
    ncorr_full_below_ell
        Multipole threshold below which full `(S, S)` Cholesky correlation is used
        even when `ncorr` is set (default `0`, pure banded `iternorm`). Setting
        e.g. `ncorr_full_below_ell=50` retains negative distant-shell cross-correlations
        at low `ell`.
    pad, cltol, maxiter, fix_monopole
        Parameters for the Gauss-Newton Gaussian-spectrum solver (always solved in
        `float64` when `jax_enable_x64=True`).
    grid
        Internal spherical grid: `"healpix"` (default) or `"GL"` (Gauss-Legendre 2D grid).
    gl_oversample
        Oversampling factor for `grid="GL"` (`>= 1.0`).
    dtype
        Optional real output dtype (`jnp.float32` or `jnp.float64`); defaults to `latents.dtype`.
    nthreads
        Number of threads passed to `ducc0`.

    Returns
    -------
    delta_shells
        Correlated lognormal overdensity maps of shape `(n_shells, 12 * nside**2)` for
        `grid="healpix"`, or `(n_shells, ntheta, nphi)` for `grid="GL"`.
    """
    shell_cls = jnp.asarray(shell_cls)
    latents = jnp.asarray(latents)
    if lmax is None:
        lmax = shell_cls.shape[-1] - 1
    lmax_eff = int(lmax)
    gen_lmax_eff = lmax_eff if gen_lmax is None else int(gen_lmax)
    if gen_lmax_eff < lmax_eff:
        raise ValueError(f"gen_lmax ({gen_lmax_eff}) must be >= lmax ({lmax_eff})")
    if shell_cls.shape[-1] <= gen_lmax_eff:
        raise ValueError(
            f"shell_cls has nl={shell_cls.shape[-1]}, need at least gen_lmax + 1 = {gen_lmax_eff + 1}"
        )
    solve_dtype = jnp.float64 if jax.config.jax_enable_x64 else shell_cls.dtype
    cls_use = shell_cls[:, :, : gen_lmax_eff + 1].astype(solve_dtype)
    gls = solve_gaussian_spectra(
        cls_use,
        shifts=shifts,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
        pad=pad,
        cltol=cltol,
        maxiter=maxiter,
        fix_monopole=fix_monopole,
        nthreads=nthreads,
    )
    target_dtype = sht._real_dtype(latents.dtype) if dtype is None else jnp.dtype(dtype)
    latents_use = latents.astype(target_dtype)
    alms = correlate_latents(
        gls,
        latents_use,
        lmax=gen_lmax_eff,
        ncorr=ncorr,
        ncorr_full_below_ell=ncorr_full_below_ell,
    )
    diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T  # (S, gen_lmax + 1)
    variances = cl2var(diag_gls).astype(target_dtype)
    return gaussian_alms_to_lognormal_shells(
        alms,
        variances,
        nside,
        lmax=lmax_eff,
        gen_lmax=gen_lmax_eff,
        shifts=shifts,
        grid=grid,
        gl_oversample=gl_oversample,
        nthreads=nthreads,
    )
