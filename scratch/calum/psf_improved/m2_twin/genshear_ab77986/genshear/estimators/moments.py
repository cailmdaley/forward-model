"""Pole-free weighted moments, joint over epochs.

    m_j = sum_e alpha_e <kern_j,e, X_e>,   (A_1, A_2, B) = m,   e_c = A_c / sqrt(B^2 + kappa^2).

The kernels are a Gaussian weight W(u) times (u^2 - v^2, 2uv, u^2 + v^2) in sky
coordinates u = J (x - d) about the object's position, with weight variance
sig2_gamma,e + size2 (Gamma of that epoch plus a typical galaxy size, as in Phase 2).
alpha_e = 1/Var(<b_e, X_e>) is the inverse-variance weight of an epoch's B, and
kappa = kfac sqrt(Var B) = kfac sqrt(sum alpha_e).  With one epoch this is Phase 2's
estimator up to an overall scale of (A, B, kappa), which e does not see.

Why sqrt(B^2 + kappa^2): the toy's A/(B + kappa) has a pole where B + kappa < 0, which
gave its Stein term infinite variance (note 11 #3); this form is smooth and bounded
(|e| <= |A|/kappa), with a Stein-term tail index of 10-30 in Phase 2.

The Hessian is low rank in closed form: with g_j = alpha kern_j,
H_{e_c} = f'(g_c g_B^T + g_B g_c^T) + A_c f'' g_B g_B^T, f(B) = (B^2 + kappa^2)^(-1/2).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from genshear.operators import Grid, inner
from genshear.stein import LowRank


def kernels(grid: Grid, jac, offset, sig2_w, with_flux=False):
    """Fourier transforms of (a_1, a_2, b) per epoch, (3, E, N, N); sky units (arcsec^2).
    ``with_flux``: also the weight itself (a Gaussian-weighted flux, unit peak), (4, E, N, N)."""
    dx = grid.x[None] - offset[:, 0, None, None]
    dy = grid.y[None] - offset[:, 1, None, None]
    u = jac[:, 0, 0, None, None] * dx + jac[:, 0, 1, None, None] * dy
    v = jac[:, 1, 0, None, None] * dx + jac[:, 1, 1, None, None] * dy
    w = jnp.exp(-0.5 * (u * u + v * v) / sig2_w[:, None, None])
    k = [w * (u * u - v * v), w * 2 * u * v, w * (u * u + v * v)] + ([w] if with_flux else [])
    return jnp.fft.fft2(jnp.stack(k))


def epoch_weights(kern, spectrum, kfac):
    """alpha_e = 1/Var(<b_e, X_e>) and kappa = kfac sqrt(Var B) for the combined B."""
    n2 = spectrum.shape[-1] * spectrum.shape[-2]
    var_b = jnp.sum(spectrum * jnp.abs(kern[2]) ** 2, axis=(-2, -1)) / n2      # (E,)
    alpha = 1.0 / var_b
    return alpha, kfac * jnp.sqrt(jnp.sum(alpha))


def lowrank(xk, kern, alpha, kappa) -> LowRank:
    g = kern * alpha[None, :, None, None]                    # (3, E, N, N)  d m_j / dX
    m = inner(g, xk[None])                                   # (3,)
    A, B = m[:2], m[2]
    q = B * B + kappa * kappa
    f = q ** -0.5
    f1 = -B * q ** -1.5
    f2 = (2 * B * B - kappa * kappa) * q ** -2.5
    grad = f * g[:2] + (A * f1)[:, None, None, None] * g[2][None]
    zero = jnp.zeros((), f.dtype)
    C = jnp.stack([jnp.array([[zero, zero, f1], [zero, zero, zero], [f1, zero, A[0] * f2]]),
                   jnp.array([[zero, zero, zero], [zero, zero, f1], [zero, f1, A[1] * f2]])])
    return LowRank(e=A * f, grad=grad, G=g, C=C, V=None)


def flux_weights(kern_flux, spectrum):
    """beta_e = 1/Var(<w_e, X_e>) for the Gaussian-weighted flux of each epoch, (E,)."""
    n2 = spectrum.shape[-1] * spectrum.shape[-2]
    return 1.0 / (jnp.sum(spectrum * jnp.abs(kern_flux) ** 2, axis=(-2, -1)) / n2)


def projections(kern4, alpha, beta):
    """The 5 projection vectors (A_1, A_2, B) with weights alpha and (F_w, B_w) with beta, (5, E, N, N)."""
    a = alpha[None, :, None, None]
    b = beta[None, :, None, None]
    return jnp.concatenate([kern4[:3] * a, kern4[3:4] * b, kern4[2:3] * b])


def ellipticity_from_projections(m, kappa):
    return m[:2] * (m[2] * m[2] + kappa * kappa) ** -0.5


def lowrank_projections(xk, G, out_fn) -> LowRank:
    """Any smooth out_fn(m) of linear projections m = <G, X>: grad and Hessian by autodiff in m
    (H = G^T C G, rank <= len(G), V = 0).  The moments with selection use the 5 projections above."""
    m = inner(G, xk[None])
    grad_m = jax.jacrev(out_fn)(m)                             # (n_out, r)
    C = jax.hessian(out_fn)(m)                                 # (n_out, r, r)
    return LowRank(e=out_fn(m), grad=jnp.einsum("ci,iexy->cexy", grad_m, G), G=G, C=C, V=None)
