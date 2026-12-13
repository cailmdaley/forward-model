"""The B-Stein response with an exact trace.

For X = mean + n_X, n_X ~ N(0, Sigma_X), and any smooth estimator e(X), Stein's lemma
gives E[grad e . L n_X] = E[Tr(L Sigma_X H_e)], so

    R^_cc' = grad e_c . L_c' X  -  Tr(L_c' Sigma_X H_{e_c})

has E[R^] = dE[e]/dg exactly (note 20 sec. 1.1), with no added noise and no probes.

An "estimator" here may have any number of outputs c (the ellipticity, the selection-weighted
ellipticity w e, ln S/N, ...): every function below works per output row.

Both estimators expose their pixel Hessian in low-rank form (note 20 sec. 1.2),

    H_{e_c} = G^T C_c G + G^T V_c + V_c^T G,

G: r images (rows g_b), C_c: r x r, V_c: r images or absent.  For a p-parameter MAP fit
r = p and the rank is <= 2p; for the pole-free moments r = 3 and V = 0.  Then

    Tr(L Sigma H_{e_c}) = sum_bd C_c,bd <g_d, L Sigma g_b> + sum_b <V_c,b, L Sigma g_b> + <g_b, L Sigma V_c,b>

costs r (+ 2r) applications of L Sigma, each a few FFTs per epoch, and it is exact (it
agrees with a brute-force pixel Hessian to 1e-14 in float64, Phase 2 and the tests).
All images are Fourier arrays over the object's epochs; <,> sums over epochs because
Sigma_X and L are block diagonal in epochs.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp

from genshear.operators import embed, embed_k, full_plane, inner, shear_generator


class LowRank(NamedTuple):
    """Value, gradient and low-rank Hessian of a multi-output estimator e(X).

    V is given either explicitly or factorised as V_c,i = sum_j Dv_ji Vf_c,j (the unrolled
    fit: Vf are the q = K p vectors v_kb of its steps, Dv = du_kb/dy_i), never both."""

    e: jnp.ndarray                 # (n_out,)  outputs; the first two are the ellipticity
    grad: jnp.ndarray              # (n_out, E, N, N) Fourier
    G: jnp.ndarray                 # (r, E, N, N) Fourier
    C: jnp.ndarray                 # (n_out, r, r)
    V: Optional[jnp.ndarray]       # (n_out, r, E, N, N) Fourier, or None
    Dv: Optional[jnp.ndarray] = None   # (q, r)
    Vf: Optional[jnp.ndarray] = None   # (n_out, q, E, N, N//2+1) Fourier, half plane (operators.half_plane)


def embed_lowrank(lr: LowRank, m: int) -> LowRank:
    """The same estimator seen on a larger (m x m) operator grid.

    e depends only on the central n x n pixels (its footprint), so its gradient and Hessian on the larger
    grid are those on the footprint with zeros outside: H_m = P^T H_n P, P the crop.  Every pixel vector is
    embedded; the coefficients (C, Dv) are unchanged.  Traces with L Sigma on the m grid then see the
    shear generator and the noise of the real, non-periodic neighbourhood of the footprint."""
    n = lr.G.shape[-1]
    if m == n:
        return lr
    vf = None if lr.Vf is None else jnp.fft.rfft2(embed(jnp.fft.irfft2(lr.Vf, s=(n, n)), m))
    v = None if lr.V is None else embed_k(lr.V, m)
    return lr._replace(grad=embed_k(lr.grad, m), G=embed_k(lr.G, m), V=v, Vf=vf)


def explicit_V(lr: LowRank):
    """V (2, r, E, N, N) of either representation, or None."""
    if lr.Vf is None:
        return lr.V
    return jnp.einsum("ji,cjexy->ciexy", lr.Dv, full_plane(lr.Vf, lr.G.shape[-1]))


def naive_response(lr: LowRank, xk, grid, geo):
    """grad e_c . L_c' X, (2, 2)."""
    lx = shear_generator(xk, grid, geo)                          # (2c', E, N, N)
    return inner(lr.grad[:, None], lx[None])


def stein_trace(lr: LowRank, sigma_op, grid, geo):
    """Tr(L_c' Sigma H_{e_c}), (2, 2) indexed [c, c'].  A scan over the r vectors keeps
    memory at O(r) images (r is 4 + 6K for the fit)."""
    lsig = lambda v: shear_generator(sigma_op(v), grid, geo)    # (2c', E, N, N)
    V = explicit_V(lr)

    def body(acc, b):
        P = lsig(lr.G[b])                                        # L_c' Sigma g_b
        A_b = inner(lr.G[:, None], P[None])                      # (r_d, 2c') = <g_d, L_c' Sigma g_b>
        t = jnp.einsum("cd,dk->ck", lr.C[:, b, :], A_b)
        if V is not None:
            t = t + inner(V[:, b, None], P[None])                # <V_c,b, L_c' Sigma g_b>
            Q = jax.vmap(lsig)(V[:, b])                          # (2c, 2c', E, N, N)
            t = t + inner(lr.G[b][None, None], Q)                # <g_b, L_c' Sigma V_c,b>
        return acc + t, None

    T, _ = jax.lax.scan(body, jnp.zeros((lr.e.shape[0], 2), lr.e.dtype), jnp.arange(lr.G.shape[0]))
    return T


def cross_trace(a, b, sigma_op, grid, geo):
    """Tr(L_c' Sigma a b^T) = <b, L_c' Sigma a> for single images a, b (E, N, N) Fourier, (2,) over c'.

    The mixed terms of the Hessian of a product: H_{b(s) h} contains b'(grad s grad h^T + grad h grad s^T)
    and b'' grad s grad s^T, whose traces are these (``validation.calib.smooth`` composes them)."""
    return inner(b[None], shear_generator(sigma_op(a), grid, geo))


def half_trace(lr: LowRank, sigma_op):
    """1/2 Tr(Sigma H_{e_c}) for a symmetric Sigma, (2,): the Price term for one shear component."""
    S = jax.vmap(sigma_op)(lr.G)                                 # (r_b, E, N, N)
    A = inner(lr.G[:, None], S[None])                            # (r_d, r_b)
    t = jnp.einsum("cbd,db->c", lr.C, A)
    V = explicit_V(lr)
    if V is not None:
        t = t + 2.0 * jnp.sum(inner(V, S[None]), axis=1)
    return 0.5 * t


def _half_weights(n, dtype):
    """Parseval weights of the half plane (columns 0..N//2 of an odd N): column 0 once, the others
    twice, over N^2.  Spectra of real images are Hermitian, so this is the full-plane inner product."""
    h = n // 2 + 1
    return jnp.where(jnp.arange(h) == 0, 1.0, 2.0).astype(dtype) / n ** 2


def _flat(a):
    """(n, ...) complex -> (n, 2 prod(...)) real, so that inner products become one GEMM."""
    a = a.reshape(a.shape[0], -1)
    return jnp.concatenate([a.real, a.imag], axis=1)


def stein_trace_stationary(lr: LowRank, spectrum, grid, geo):
    """Tr(L_c' Sigma H_{e_c}) for a stationary Sigma (spectrum (E, N, N)), (2, 2) indexed [c, c'].

    The same quantity as ``stein_trace(lr, stationary_op(spectrum), ...)``, organised for speed:
    real FFTs on the half plane (images are real), every operator application batched, and every
    inner product one matrix product.  L Sigma is applied to the r vectors g_b and (if V is
    factorised) to the 2q vectors Vf; with V_c,i = sum_j Dv_ji Vf_c,j,

        sum_i <V_c,i, L Sigma g_i> = sum_ij Dv_ji <Vf_c,j, L Sigma g_i>,
        sum_i <g_i, L Sigma V_c,i> = sum_ij Dv_ji <g_i, L Sigma Vf_c,j>.
    """
    n = spectrum.shape[-1]
    h = n // 2 + 1
    hw = _half_weights(n, spectrum.dtype)
    half = lambda a: a[..., :h]
    S, vx, vy, gv = half(spectrum), half(geo.vx), half(geo.vy), half(geo.gv)

    def lsig(v):                   # (m, E, N, h) -> (m, 2c', E, N, h)
        sv = S * v
        s = jnp.fft.irfft2(sv, s=(n, n))
        px = -1j * jnp.fft.rfft2(grid.x * s)
        py = -1j * jnp.fft.rfft2(grid.y * s)
        return px[:, None] * vx[None] + py[:, None] * vy[None] - sv[:, None] * gv[None]

    G = half(lr.G)
    r = G.shape[0]
    Gw = _flat(G * hw)                                               # (r, P) with the Parseval weights
    Z = lsig(G)                                                      # (r_b, 2c', ...) = L_c' Sigma g_b
    GG = (Gw @ _flat(Z.reshape((2 * r,) + Z.shape[2:])).T).reshape(r, r, 2)   # [d, b, c'] = <g_d, L_c' Sigma g_b>
    T = jnp.einsum("cbd,dbk->ck", lr.C, GG)
    Dv, Vf = (lr.Dv, lr.Vf) if lr.Vf is not None else (jnp.eye(r, dtype=GG.dtype), lr.V)
    if Vf is not None:
        Vf = half(Vf)                                                # no-op if already on the half plane
        q = Vf.shape[1]
        n_out = Vf.shape[0]
        Vflat = Vf.reshape((n_out * q,) + Vf.shape[2:])
        VZ = (_flat(Vflat * hw) @ _flat(Z.reshape((2 * r,) + Z.shape[2:])).T).reshape(n_out, q, r, 2)   # [c, j, i, c']
        AV = lsig(Vflat)                                             # (n q, 2c', ...) = L_c' Sigma Vf_c,j
        GA = (Gw @ _flat(AV.reshape((2 * n_out * q,) + AV.shape[2:])).T).reshape(r, n_out, q, 2)     # [i, c, j, c']
        T = T + jnp.einsum("ji,cjik->ck", Dv, VZ) + jnp.einsum("ji,icjk->ck", Dv, GA)
    return T
