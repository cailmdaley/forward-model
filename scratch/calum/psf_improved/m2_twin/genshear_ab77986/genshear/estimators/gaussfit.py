"""MAP elliptical-Gaussian fit, joint over epochs, with its exact low-rank pixel Hessian.

Model (sky frame): u = (ln F, ln s2, eta_1, eta_2, u0, v0), flux F (ADU), covariance
s2 S(eps) S(eps)^T (arcsec^2) with eps the reduced-shear ellipticity, centroid offset
(u0, v0) (arcsec) from the object's nominal position.  In epoch e it is rendered in the
reconvolved space, i.e. convolved with Gamma_e, on that epoch's pixel grid through its
Jacobian.  The posterior is

    Phi(u, X) = sum_e 1/2 <X_e - M_e(u), W_e (X_e - M_e(u))> - log p(u),

with W_e(k) = 1/(S_e(k) + floor max S_e) a fixed stationary weight matched to the
noise of X_e (a white weight on this correlated noise left 20-30% of fits unconverged in
Phase 2; any fixed W defines a valid estimator).  The epochs' relative weights come out
of W_e: inverse noise variance.

Why a joint fit and not per-epoch fits combined linearly: the fit is nonlinear, so it
should see the object's full S/N.  At UNIONS depth an SNR-10 galaxy is SNR 4-6 per
exposure, where a single-epoch MAP is badly non-Gaussian, fails to converge more often,
and needs a large Stein correction with heavy tails.  The joint fit keeps the trace
exact (the Hessian rank is still <= 2p, summed over all epochs' pixels) at the same cost
per epoch.

The estimator is smooth by construction (note 41: rare unconverged or saddle-point fits
give the Stein response infinite variance, and removing them is a selection).  e(X) is
the output of a fixed map with no data-dependent branch, clip or convergence test:

1. a smooth initialiser from four linear projections of X: the weighted amplitude of a
   prior-mean template (ln F, soft-clamped with tanh) and pole-free weighted moments
   (eta = chi/2); size at the prior mean, centroid 0;
2. ``gn_steps`` Levenberg-damped Gauss-Newton steps u <- u - b(M(u)^-1 grad Phi(u)) with
   M = J^T W J + P + lambda_k diag(J^T W J + P), P a fixed positive-definite curvature
   of the prior, lambda_k a fixed decreasing schedule, and b a smooth per-component step
   bound.  M is positive definite everywhere, so every step is defined and smooth;
   grad Phi is exact, so the fixed point is the MAP.

Its derivatives are those of this unrolled map, exactly, converged or not.  X enters the
map only through the four initial projections and, at each step k, through
s_k = J(u_k)^T W X.  With y = (those 4 + p K projections), the pixel Hessian is

    H_e = sum_ij C_ij f_i f_j^T + sum_i (f_i V_i^T + V_i f_i^T),

f_i the pixel vectors of the projections, C = d2e/dy2, and V_i = sum_kb (du_kb/dy_i) v_kb
with v_kb = W d/du_b (J(u_k) lambda_k), lambda_k = de/ds_k (the projection vectors also
move with u_k).  C, du/dy and lambda come from autodiff of the map in the small y-space,
using second-order Taylor models of (M, grad Phi) at each iterate, which are exact to
the order needed.  This is ``stein.LowRank`` with r = 4 + p K.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from genshear.operators import EpochGeometry, full_plane, half_plane, inner
from genshear.stein import LowRank

EMAX = 0.9
NPAR = 6


class Prior(NamedTuple):
    """Gaussian prior on ln F and ln s2, ellipticity prior of rms sigma_e per component, round centroid prior.

    Defaults are broad and UNIONS-like (F in ADU at ZP 30; s2 = sigma^2 in arcsec^2).
    The prior only changes the estimator's variance, never the calibration (Phase 1).
    """

    lnflux_mean: float = float(np.log(200.0))
    lnflux_sd: float = 1.5
    lnsize2_mean: float = float(np.log(0.09))
    lnsize2_sd: float = 1.0
    sigma_e: float = 0.26
    centroid_sd: float = 0.1

    def vector(self):
        return np.array([self.lnflux_mean, self.lnflux_sd, self.lnsize2_mean, self.lnsize2_sd,
                         _sig0_for(self.sigma_e), self.centroid_sd])


def _e_prior_unnorm(r, sig0):
    return (1 - r ** 2) ** 2 * np.exp(-r ** 2 / (2 * sig0 ** 2)) * (r < EMAX)


def _sig0_for(sigma_e):
    """Parameter of p(eps) ~ (1 - |eps|^2)^2 exp(-|eps|^2 / 2 sig0^2) giving rms sigma_e per component."""
    r = np.linspace(0, EMAX, 20001)
    lo, hi = 0.02, 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p = r * _e_prior_unnorm(r, mid)
        s = np.sqrt(np.trapezoid(p * r ** 2, r) / np.trapezoid(p, r) / 2)
        lo, hi = (mid, hi) if s < sigma_e else (lo, mid)
    return 0.5 * (lo + hi)


def eta_to_eps(eta1, eta2):
    """Unbounded eta -> |eps| < EMAX, smoothly."""
    s = eta1 * eta1 + eta2 * eta2
    t = jax.lax.rsqrt(1.0 + s / EMAX ** 2)
    return t * eta1, t * eta2, s


CENTROID_MAX = 0.5   # arcsec: the model centroid is bounded smoothly to this distance from the stamp centre (notes/35)


def centroid(u):
    """Model centroid offset from the stamp centre (arcsec): c = c_max tanh(u_c / c_max).

    A smooth bound by construction (notes/35): with only a Gaussian prior (sd 0.1") a bright compact neighbour 1-2"
    away can pull the fit onto itself (real UNIONS stamps: the centroid ran 1.5-2" off, the size collapsed to a
    point, and the 8 steps ended unconverged with huge R^).  Within ~0.15" of the centre c = u to 1%."""
    return CENTROID_MAX * jnp.tanh(u[4:6] / CENTROID_MAX)


def ellipticity(u):
    e1, e2, _ = eta_to_eps(u[2], u[3])
    return jnp.stack([e1, e2])


def sky_covariance(u):
    e1, e2, _ = eta_to_eps(u[2], u[3])
    den = 1.0 - e1 * e1 - e2 * e2
    sst = jnp.array([[(1 + e1) ** 2 + e2 ** 2, 2 * e2], [2 * e2, (1 - e1) ** 2 + e2 ** 2]]) / den
    return jnp.exp(u[1]) * sst


def profile_k(u, ku, kv):
    """F exp(-k^T Q k / 2) exp(-i k . (u0, v0)) on sky wavevectors (no PSF)."""
    q = sky_covariance(u)
    kq = q[0, 0] * ku * ku + 2 * q[0, 1] * ku * kv + q[1, 1] * kv * kv
    c = centroid(u)
    ph = -(ku * c[0] + kv * c[1])
    return jnp.exp(u[0]) * jnp.exp(-0.5 * kq) * (jnp.cos(ph) + 1j * jnp.sin(ph))


def model_k(u, geo: EpochGeometry):
    """Fourier transform of the model in every epoch's reconvolved space, (E, N, N)."""
    return profile_k(u, geo.ku, geo.kv) * geo.base


def log_prior(u, pv):
    mu_f, s_f, mu_s, s_s, sig0, s_cen = pv[0], pv[1], pv[2], pv[3], pv[4], pv[5]
    e1, e2, s = eta_to_eps(u[2], u[3])
    r2 = e1 * e1 + e2 * e2
    lp = -0.5 * ((u[0] - mu_f) / s_f) ** 2 - 0.5 * ((u[1] - mu_s) / s_s) ** 2
    lp = lp + 2 * jnp.log1p(-r2) - r2 / (2 * sig0 ** 2) - 2 * jnp.log1p(s / EMAX ** 2)
    return lp - 0.5 * (u[4] * u[4] + u[5] * u[5]) / s_cen ** 2


def neg_post(u, xk, w, pv, geo):
    """Phi(u, X); chi^2 by Parseval with the stationary weight W(k)."""
    n2 = xk.shape[-1] * xk.shape[-2]
    r = xk - model_k(u, geo)
    return 0.5 / n2 * jnp.sum(w * (r.real ** 2 + r.imag ** 2)) - log_prior(u, pv)


STEP_BOUND = np.array([1.0, 1.0, 0.5, 0.5, 0.2, 0.2])     # soft cap per step: ln F, ln s2, eta, arcsec


def prior_curvature(pv):
    """Fixed positive-definite stand-in for -d2 log p/du2 (exact for ln F, ln s2 and the
    centroid; the ellipticity prior's curvature at eta = 0)."""
    c_eta = 1.0 / pv[4] ** 2 + 4.0 + 4.0 / EMAX ** 2
    return jnp.diag(jnp.stack([1.0 / pv[1] ** 2, 1.0 / pv[3] ** 2, c_eta, c_eta, 1.0 / pv[5] ** 2, 1.0 / pv[5] ** 2]))


def init_vectors(xk, w, pv, geo, moment_kernels):
    """Pixel vectors f (Fourier, (4, E, N, N)) of the initialiser's projections m = <f, X>:
    the template amplitude and the alpha-weighted moments (A_1, A_2, B)."""
    ut = jnp.zeros(NPAR, xk.real.dtype).at[1].set(pv[2])
    t = model_k(ut, geo)
    n2 = xk.shape[-1] * xk.shape[-2]
    wt = w * t / (jnp.sum(w * jnp.abs(t) ** 2) / n2)
    return jnp.concatenate([wt[None], moment_kernels])


def initial_point(m, pv, kappa, init=None):
    """Smooth u_0 from the initialiser's projections.

    ``init=None`` (pre-v2): m = (amplitude, A_1, A_2, B); ln F from the amplitude of a template at the prior-mean
    size, ln s2 at the prior mean.
    ``init=(sig2_w, sig2_gamma, sum_beta)`` (moments initialiser, notes/35): m = (amplitude, A_1, A_2, B, F_w, B_w)
    with F_w, B_w the beta-weighted Gaussian-weighted flux and r^2 moment (weight variance sig2_w per axis, beta_e
    = 1/Var<w, X_e>).  For a round Gaussian of per-axis variance S^2 (after Gamma), t = B_w/(2 sig2_w F_w) =
    S^2/(S^2 + sig2_w), so S^2 = sig2_w t/(1 - t), s2 = S^2 - sig2_gamma and F = F_w/(sum_beta (1 - t)).  Every
    step is pole-free and smooth: F_w enters through F_w/(F_w^2 + c^2) with c = 2 sd(F_w), t is soft-clipped to
    (0.02, 0.98), s2 has a smooth floor of 0.01 arcsec^2, and ln F, ln s2 are soft-clamped to the prior mean +- 3 sd.
    In every case the ellipticity starts from the pole-free moments and the centroid at 0."""
    lo = jnp.exp(pv[0] - 3 * pv[1])
    zero = jnp.zeros((), m.dtype)
    eta = 0.5 * m[1:3] / jnp.sqrt(m[3] ** 2 + kappa ** 2)
    if init is None:
        lnf = pv[0] + 3 * pv[1] * jnp.tanh((0.5 * jnp.log(m[0] ** 2 + lo ** 2) - pv[0]) / (3 * pv[1]))
        return jnp.stack([lnf, pv[2] + zero, eta[0], eta[1], zero, zero])
    sig2_w, sig2_gamma, sum_beta = init
    fw, bw = m[4], m[5]
    c2 = 4.0 * sum_beta
    t = bw * fw / (fw * fw + c2) / (2.0 * sig2_w)
    k, eps = 20.0, 0.02
    tc = eps + (1 - 2 * eps) * (jax.nn.softplus(k * t) - jax.nn.softplus(k * (t - 1.0))) / k
    s_im = sig2_w * tc / (1.0 - tc)
    d = s_im - sig2_gamma
    s2 = 0.5 * (d + jnp.sqrt(d * d + 0.01 ** 2))
    lns = pv[2] + 3 * pv[3] * jnp.tanh((jnp.log(s2) - pv[2]) / (3 * pv[3]))
    flux = fw / (sum_beta * (1.0 - tc))
    lnf = pv[0] + 3 * pv[1] * jnp.tanh((0.5 * jnp.log(flux ** 2 + lo ** 2) - pv[0]) / (3 * pv[1]))
    return jnp.stack([lnf, lns, eta[0], eta[1], zero, zero])


def _step_parts(u, xk, w, pv, geo, lam):
    """(M(u) flattened, grad Phi(u)): the two functions of u that one step uses."""
    n2 = xk.shape[-1] * xk.shape[-2]
    J = jax.jacfwd(lambda uu: model_k(uu, geo))(u).reshape(-1, u.shape[0])
    gn = (jnp.conj(J).T @ ((w.reshape(-1) / n2)[:, None] * J)).real + prior_curvature(pv)
    M = gn + lam * jnp.diag(jnp.diag(gn))
    g = jax.grad(neg_post)(u, xk, w, pv, geo)
    return jnp.concatenate([M.reshape(-1), g])


def _step(u, parts, xi):
    p = u.shape[0]
    M, g = parts[:p * p].reshape(p, p), parts[p * p:]
    d = jnp.linalg.solve(M, g - xi)
    return u - d * jax.lax.rsqrt(1.0 + (d / jnp.asarray(STEP_BOUND, d.dtype)) ** 2)


def damping_schedule(n_steps, lam0):
    return lam0 * 0.3 ** np.arange(n_steps) + 1e-4


def _first_derivatives(f, u):
    """df/du, (out, p), one direction at a time (jacfwd would hold p pixel-sized Jacobians)."""
    eye = jnp.eye(u.shape[0], dtype=u.dtype)
    return jax.lax.map(lambda t: jax.jvp(f, (u,), (t,))[1], eye).T


def _second_derivatives(f, u):
    """d2f/du_c du_d, (out, p, p), one pair at a time: nesting jacfwd would hold a
    pixel-sized p^3 tensor (third derivatives of the model) per object at once."""
    p = u.shape[0]
    pairs = np.array([(c, d) for c in range(p) for d in range(c, p)])
    eye = jnp.eye(p, dtype=u.dtype)
    second = lambda cd: jax.jvp(lambda v: jax.jvp(f, (v,), (eye[cd[0]],))[1], (u,), (eye[cd[1]],))[1]
    vals = jax.lax.map(second, jnp.asarray(pairs))                      # (pairs, out)
    h = jnp.zeros((vals.shape[1], p, p), u.dtype)
    h = h.at[:, pairs[:, 0], pairs[:, 1]].set(vals.T)
    return h.at[:, pairs[:, 1], pairs[:, 0]].set(vals.T)


def solve(xk, w, pv, geo, m0, kappa, n_steps, lam0, taylor=True, init=None):
    """Run the map; return the final u, the iterates u_0..u_{K-1} and (if ``taylor``)
    second-order Taylor coefficients of the step parts at each iterate."""
    def body(u, lam):
        f = lambda uu: _step_parts(uu, xk, w, pv, geo, lam)
        val = f(u)
        coef = (val, _first_derivatives(f, u), _second_derivatives(f, u)) if taylor else ()
        return _step(u, val, 0.0), (u, coef)

    u0 = initial_point(m0, pv, kappa, init)
    u, (us, coef) = jax.lax.scan(body, u0, jnp.asarray(damping_schedule(n_steps, lam0), xk.real.dtype))
    return u, us, coef


def _reduced_map(y, m0, pv, kappa, us, taylor, out_fn=None, init=None, conv=False):
    """The map as a function of perturbations y of its projections, with each step's parts
    replaced by their Taylor model about the actual iterate: exact to second order at y = 0.
    Returns out_fn(final u) (default: the ellipticity), the iterates and None.

    ``conv``: the last row of ``us`` is the final point u_K (the map was run one step further only to get the step
    parts there); the K steps are applied, and the decrement sqrt(g^T M^-1 g) of the step parts at u_K (a smooth
    function of the projections, step K's included) is returned third and passed to out_fn(u, dec)."""
    K, p = us.shape
    vals, jacs, hess = taylor
    n0 = m0.shape[0]
    xi = y[n0:].reshape(K, p)
    u = initial_point(m0 + y[:n0], pv, kappa, init)

    def parts_at(u, k):
        d = u - us[k]
        return vals[k] + jacs[k] @ d + 0.5 * jnp.einsum("oij,i,j->o", hess[k], d, d)

    def body(u, k):
        return _step(u, parts_at(u, k), xi[k]), u

    if not conv:
        u, hist = jax.lax.scan(body, u, jnp.arange(K))
        return (ellipticity if out_fn is None else out_fn)(u), hist, None
    u, hist = jax.lax.scan(body, u, jnp.arange(K - 1))
    parts = parts_at(u, K - 1)
    M, g = parts[:p * p].reshape(p, p), parts[p * p:] - xi[K - 1]
    dec = jnp.sqrt(jnp.abs(g @ jnp.linalg.solve(M, g)) + 1e-30)
    out = ellipticity(u) if out_fn is None else out_fn(u, dec)
    return out, jnp.concatenate([hist, u[None]]), dec


def lowrank_reference(xk, w, pv, geo, moment_kernels, kappa, n_steps, lam0, init=None, conv=False):
    """Reference implementation of ``lowrank`` (autodiff through pixel arrays at every step; about
    100x slower).  Kept for the tests: both must agree to rounding."""
    f_init = init_vectors(xk, w, pv, geo, moment_kernels)
    m0 = inner(f_init, xk[None])
    u, us, taylor = solve(xk, w, pv, geo, m0, kappa, n_steps + int(conv), lam0, init=init)
    if conv:
        u = us[-1]
    K, p = us.shape
    n0 = m0.shape[0]
    y0 = jnp.zeros(n0 + K * p, xk.real.dtype)
    e_fn = lambda y: _reduced_map(y, m0, pv, kappa, us, taylor, init=init, conv=conv)[0]
    grad_y = jax.jacrev(e_fn)(y0)                                              # (2, d)
    C = jax.hessian(e_fn)(y0)                                                  # (2, d, d)
    D = jax.jacfwd(lambda y: _reduced_map(y, m0, pv, kappa, us, taylor, init=init, conv=conv)[1])(y0)  # (K, p, d)
    lam = grad_y[:, n0:].reshape(2, K, p)
    jac = lambda uu: jnp.moveaxis(jax.jacfwd(lambda v: model_k(v, geo))(uu), -1, 0)          # (p, E, N, N)
    WJ = w * jax.vmap(jac)(us)                                                                # (K, p, E, N, N)
    G = jnp.concatenate([f_init, WJ.reshape((K * p,) + WJ.shape[2:])])
    jl = lambda uu, l: jax.jvp(lambda v: model_k(v, geo), (uu,), (l,))[1]

    def add_step(V, k):           # V_c,i += sum_b (du_kb/dy_i) v_kb,c,  v_kb,c = W d/du_b (J(u_k) lambda_kc)
        v = jax.vmap(lambda l: jnp.moveaxis(jax.jacfwd(lambda uu: jl(uu, l))(us[k]), -1, 0))(lam[:, k])
        return V + jnp.einsum("bi,cbexy->ciexy", D[k], w * v), None

    V, _ = jax.lax.scan(add_step, jnp.zeros((2,) + G.shape, G.dtype), jnp.arange(K))
    return u, LowRank(e=ellipticity(u), grad=jnp.einsum("ci,iexy->cexy", grad_y, G), G=G, C=C, V=V)


# ------------------------------------------------------------------------------------------------
# Fast exact derivatives of the unrolled map.
#
# In the Fourier domain the model is m(u, k) = base(k) exp(u0 + phi(u) . psi_q(k) - i c . psi_l(k)),
# with psi_q = (ku^2, 2 ku kv, kv^2), psi_l = (ku, kv), phi = -1/2 e^{u1} (S11, S12, S22)(eta) and c the
# centroid: log m is linear in five fixed k-features.  So at an iterate u* the step parts
# (M(u), grad Phi(u)) for u = u* + d are sums over pixels of fixed weights,
#     w_R = W |m*|^2 / N^2   and   w_X = W conj(m*) X / N^2,
# times exp(delta(d) . psi) times polynomials in psi.  Truncating the exponential at second order
# gives a function of d that equals the step parts to O(d^3): its value, first and second derivatives
# at d = 0 are exact.  The pixel work per step is one pass computing moment tables of w_R and w_X
# against monomials ku^a kv^b (a + b <= 8); everything else is small algebra, differentiated by JAX.
# The step's projection vectors W J(u_k) and the Hessian's V vectors W d_b(J(u_k) lambda_k) are closed
# forms m (polynomial in psi).  The map, and hence e, is the same as ``solve``'s, to rounding.
# ------------------------------------------------------------------------------------------------
_PSI_EXP = ((2, 0, 1.0), (1, 1, 2.0), (0, 2, 1.0), (1, 0, 1.0), (0, 1, 1.0))     # psi_i = coef ku^a kv^b
_ALPHA = np.eye(NPAR)[0]
_MON_DEG = 8
_MONOMIALS = [(a, b) for a in range(_MON_DEG + 1) for b in range(_MON_DEG + 1 - a)]
_MON_INDEX = {ab: i for i, ab in enumerate(_MONOMIALS)}


def _tensor_gather(comps, order):
    """Static gather (index into the monomial table, coefficient, parity) for the tensor
    sum w psi_i1 ... psi_in over components ``comps`` (indices into psi), shape (len(comps),)*order."""
    shape = (len(comps),) * order
    idx, coef, odd = np.zeros(shape, np.int32), np.zeros(shape), np.zeros(shape, bool)
    for multi in np.ndindex(*shape):
        a = b = 0
        c = 1.0
        for m in multi:
            ea, eb, ec = _PSI_EXP[comps[m]]
            a, b, c = a + ea, b + eb, c * ec
        idx[multi], coef[multi], odd[multi] = _MON_INDEX[(a, b)], c, (a + b) % 2 == 1
    return idx, coef, odd


_Q, _L, _ALL = (0, 1, 2), (3, 4), (0, 1, 2, 3, 4)
_GATHER_T = [_tensor_gather(_Q, n) for n in range(5)]                       # sum w_R psi_q^n
_GATHER_L = [_tensor_gather(_L + _Q, n + 2) for n in range(3)]              # sum w_R psi_l psi_l psi_q^n (sliced below)
_GATHER_U = [_tensor_gather(_ALL, n) for n in range(4)]                     # sum w_X psi^n


def phi_q(u):
    """(3,): -1/2 e^{u1} (S11, S12, S22) of the normalised shape matrix."""
    e1, e2, _ = eta_to_eps(u[2], u[3])
    den = 1.0 - e1 * e1 - e2 * e2
    return -0.5 * jnp.exp(u[1]) * jnp.stack([((1 + e1) ** 2 + e2 ** 2) / den, 2 * e2 / den, ((1 - e1) ** 2 + e2 ** 2) / den])


class Features(NamedTuple):
    """Per-object fixed arrays for the fast path (scaled wavevectors kappa = sqrt(s2) k)."""

    psi: jnp.ndarray     # (5, E, N, N) psi in scaled units: (ku^2, 2 ku kv, kv^2, ku, kv) s2^(1, 1, 1, 1/2, 1/2)
    mon: jnp.ndarray     # (n_mon, P) monomials kappa_u^a kappa_v^b on the half plane, P = E N (N//2+1)
    hw: jnp.ndarray      # (N//2+1,) half-plane Parseval weights (without 1/N^2)
    s2: jnp.ndarray      # () the scale, arcsec^2


def features(geo: EpochGeometry, s2):
    rs = jnp.sqrt(s2)
    ku, kv = geo.ku * rs, geo.kv * rs
    psi = jnp.stack([ku * ku, 2 * ku * kv, kv * kv, ku, kv])
    h = ku.shape[-1] // 2 + 1
    kuh, kvh = ku[..., :h].reshape(-1), kv[..., :h].reshape(-1)
    pu = [jnp.ones_like(kuh)]
    pv = [jnp.ones_like(kvh)]
    for _ in range(_MON_DEG):
        pu.append(pu[-1] * kuh)
        pv.append(pv[-1] * kvh)
    mon = jnp.stack([pu[a] * pv[b] for a, b in _MONOMIALS])
    hw = jnp.where(jnp.arange(h) == 0, 1.0, 2.0).astype(ku.dtype)
    return Features(psi=psi, mon=mon, hw=hw, s2=s2)


def _gather(table, g, imag_table=None):
    idx, coef, odd = g
    idx, coef = jnp.asarray(idx, jnp.int32), jnp.asarray(coef, table.dtype)
    out = table[idx] * coef
    if imag_table is None:
        return out
    zero = jnp.zeros((), table.dtype)
    return jnp.where(odd, zero, out) + 1j * jnp.where(odd, imag_table[idx] * coef, zero)


def local_tensors(u, xk, w, geo: EpochGeometry, ft: Features):
    """Moment tensors of w_R and w_X at u: one pass over the pixels (the half plane)."""
    n = xk.shape[-1]
    h = n // 2 + 1
    m = model_k(u, EpochGeometry(*(a[..., :h] if a.ndim >= 3 and a.shape[-1] == n else a for a in geo)))
    wh = w[..., :h] / n ** 2 * ft.hw
    wr = (wh * (m.real ** 2 + m.imag ** 2)).reshape(-1)
    wx = (wh * jnp.conj(m) * xk[..., :h]).reshape(-1)
    tab = jnp.stack([wr, wx.real, wx.imag]) @ ft.mon.T                  # (3, n_mon)
    T = [_gather(tab[0], g) for g in _GATHER_T]
    L = [_gather(tab[0], g)[:2, :2] for g in _GATHER_L]
    L = [L[0], L[1][..., 2:], L[2][..., 2:, 2:]]                         # psi_l psi_l (psi_q)^n
    U = [_gather(tab[1], g, tab[2]) for g in _GATHER_U]
    return T, L, U


def parts_local(d, uk, tens, pv, lam, s2):
    """(M(u), grad Phi(u)) at u = uk + d from the moment tensors at uk, exact to O(d^3)."""
    T, L, U = tens
    u = uk + d
    rs = jnp.sqrt(s2)
    dphi = (phi_q(u) - phi_q(uk)) / s2
    S0 = T[0] + 2 * dphi @ T[1] + 2 * dphi @ T[2] @ dphi
    S1 = T[1] + 2 * T[2] @ dphi + 2 * jnp.einsum("abc,b,c->a", T[3], dphi, dphi)
    S2 = T[2] + 2 * jnp.einsum("abc,c->ab", T[3], dphi) + 2 * jnp.einsum("abcd,c,d->ab", T[4], dphi, dphi)
    SL = L[0] + 2 * jnp.einsum("ija,a->ij", L[1], dphi) + 2 * jnp.einsum("ijab,a,b->ij", L[2], dphi, dphi)
    beta = jax.jacfwd(phi_q)(u) / s2                                      # (3, p)
    gam = jax.jacfwd(centroid)(u) / rs                                    # (2, p)
    alpha = jnp.asarray(_ALPHA, u.dtype)
    bS1 = beta.T @ S1
    gn = jnp.exp(2 * d[0]) * (jnp.outer(alpha, alpha) * S0 + jnp.outer(alpha, bS1) + jnp.outer(bS1, alpha)
                              + beta.T @ S2 @ beta + gam.T @ SL @ gam) + prior_curvature(pv)
    M = gn + lam * jnp.diag(jnp.diag(gn))
    model_grad = jnp.exp(2 * d[0]) * (alpha * S0 + bS1)
    z = jnp.concatenate([dphi, 1j * (centroid(u) - centroid(uk)) / rs])
    b = jnp.concatenate([beta, 1j * gam], axis=0)                          # (5, p)
    poly0 = U[0] + z @ U[1] + 0.5 * z @ U[2] @ z
    poly1 = U[1] + U[2] @ z + 0.5 * jnp.einsum("ijk,j,k->i", U[3], z, z)
    data = jnp.exp(d[0]) * (alpha * poly0 + b.T @ poly1).real
    g = model_grad - data - jax.grad(log_prior)(u, pv)
    return jnp.concatenate([M.reshape(-1), g])


def solve_fast(xk, w, pv, geo, m0, kappa, n_steps, lam0, ft: Features, init=None):
    """``solve`` with the step parts and their Taylor coefficients from the moment tensors."""
    def body(u, lam):
        tens = local_tensors(u, xk, w, geo, ft)
        f = lambda d: parts_local(d, u, tens, pv, lam, ft.s2)
        d0 = jnp.zeros_like(u)
        val = f(d0)
        coef = (val, jax.jacfwd(f)(d0), jax.jacfwd(jax.jacfwd(f))(d0))
        return _step(u, val, 0.0), (u, coef)

    u0 = initial_point(m0, pv, kappa, init)
    u, (us, coef) = jax.lax.scan(body, u0, jnp.asarray(damping_schedule(n_steps, lam0), xk.real.dtype))
    return u, us, coef


def _feature_maps(u, ft: Features):
    """F_a = d log m / du_a (p, E, N, N) and the closed form of d_b F_a contracted later."""
    beta = jax.jacfwd(phi_q)(u) / ft.s2                                  # (3, p)
    gam = jax.jacfwd(centroid)(u) / jnp.sqrt(ft.s2)
    F = jnp.asarray(_ALPHA, u.dtype)[:, None, None, None] + jnp.einsum("ja,jexy->aexy", beta, ft.psi[:3]) \
        - 1j * jnp.einsum("ja,jexy->aexy", gam, ft.psi[3:])
    return F


def lowrank(xk, w, pv, geo, moment_kernels, kappa, n_steps, lam0, s2=None, out_fn=None, init=None, conv=False):
    """Run the fit and return (u, LowRank) with the exact derivatives of the unrolled map.

    V is returned factorised (``LowRank.Dv``, ``LowRank.Vf``): V_c = sum_kb (du_kb/dy) v_kb,c, with the
    v_kb,c on the half plane (``operators.half_plane``).

    ``out_fn(u_final)`` returns the output function uu -> (n_out,) (default: the ellipticity).  Any
    smooth function of the final parameters works, because X enters only through the projections y;
    the factory gets the actual final u, about which it may Taylor-expand pixel sums (exact to the
    second order that the Hessian needs).

    ``conv`` (notes/35): the map is run one step further to get the step parts at the final point; out_fn(u_final)
    must then return uu, dec -> outputs, and lowrank returns (u, LowRank, dec) with dec the final decrement (the
    same smooth function of the pixels that the outputs see)."""
    if s2 is None:
        s2 = jnp.exp(pv[2]).astype(xk.real.dtype)
    ft = features(geo, s2)
    f_init = init_vectors(xk, w, pv, geo, moment_kernels)
    m0 = inner(f_init, xk[None])
    u, us, taylor = solve_fast(xk, w, pv, geo, m0, kappa, n_steps + int(conv), lam0, ft, init=init)
    if conv:
        u = us[-1]
    K, p = us.shape
    n0 = m0.shape[0]
    y0 = jnp.zeros(n0 + K * p, xk.real.dtype)
    of = None if out_fn is None else out_fn(u)
    e_fn = lambda y: _reduced_map(y, m0, pv, kappa, us, taylor, of, init, conv)[0]
    grad_y = jax.jacrev(e_fn)(y0)                                              # (n_out, d)
    C = jax.hessian(e_fn)(y0)                                                  # (n_out, d, d)
    D = jax.jacfwd(lambda y: _reduced_map(y, m0, pv, kappa, us, taylor, init=init, conv=conv)[1])(y0)  # (K, p, d)
    n_out = grad_y.shape[0]
    lam = grad_y[:, n0:].reshape(n_out, K, p)
    hphi = jax.vmap(jax.hessian(phi_q))(us) / s2                                # (K, 3, p, p)
    geo_h = EpochGeometry(*(half_plane(a) if a.ndim >= 3 and a.shape[-1] == xk.shape[-1] else a for a in geo))
    w_h, psi_h = half_plane(w), half_plane(ft.psi)

    def per_step(uk, lk, hk):                    # on the half plane: the trace only needs that
        mw = w_h * model_k(uk, geo_h)                                           # W m(u_k)
        beta = jax.jacfwd(phi_q)(uk) / s2
        gam = jax.jacfwd(centroid)(uk) / jnp.sqrt(s2)
        hc = jax.hessian(centroid)(uk) / jnp.sqrt(s2)                           # (2, p, p)
        F = jnp.asarray(_ALPHA, uk.dtype)[:, None, None, None] + jnp.tensordot(beta.T, psi_h[:3], 1) \
            - 1j * jnp.tensordot(gam.T, psi_h[3:], 1)                           # (p, E, N, h) d log m/du
        WJ = mw[None] * F
        lF = jnp.tensordot(lk, F, 1)                                            # (2c, ...) lambda . F
        dF = jnp.tensordot(jnp.einsum("ca,jab->cbj", lk, hk), psi_h[:3], 1) \
            - 1j * jnp.tensordot(jnp.einsum("ca,jab->cbj", lk, hc), psi_h[3:], 1)  # (2c, p, ...) sum_a lambda_a d_b F_a
        v = mw[None, None] * (lF[:, None] * F[None] + dF)                       # (n_out, p, E, N, h)
        return WJ, v

    WJ, v = jax.vmap(per_step, in_axes=(0, 1, 0))(us, lam, hphi)               # (K, p, ...), (K, 2, p, ...)
    n = xk.shape[-1]
    G = jnp.concatenate([f_init, full_plane(WJ.reshape((K * p,) + WJ.shape[2:]), n)])
    Vf = jnp.moveaxis(v, 1, 0).reshape((n_out, K * p) + v.shape[3:])           # half plane
    lr = LowRank(e=e_fn(y0), grad=jnp.einsum("ci,iexy->cexy", grad_y, G), G=G, C=C, V=None,
                 Dv=D.reshape(K * p, -1), Vf=Vf)
    if conv:
        return u, lr, _reduced_map(y0, m0, pv, kappa, us, taylor, of, init, conv)[2]
    return u, lr


def decrement_fast(u, xk, w, pv, geo, s2=None):
    """``decrement`` from the moment tensors (one pixel pass)."""
    if s2 is None:
        s2 = jnp.exp(pv[2]).astype(xk.real.dtype)
    ft = features(geo, s2)
    parts = parts_local(jnp.zeros_like(u), u, local_tensors(u, xk, w, geo, ft), pv, 0.0, s2)
    p = u.shape[0]
    M, g = parts[:p * p].reshape(p, p), parts[p * p:]
    return jnp.sqrt(jnp.abs(g @ jnp.linalg.solve(M, g)))


def decrement(u, xk, w, pv, geo):
    """sqrt(g^T M^-1 g) at the final point (undamped): a diagnostic, not used by the estimator."""
    parts = _step_parts(u, xk, w, pv, geo, 0.0)
    p = u.shape[0]
    M, g = parts[:p * p].reshape(p, p), parts[p * p:]
    return jnp.sqrt(jnp.abs(g @ jnp.linalg.solve(M, g)))


def native_model_and_shear_derivative(u, geo: EpochGeometry, psi):
    """Plug-in mu and d mu/dg for the Price term: the fitted model rendered with each epoch's
    PSF psi~ (E, N, N), real space (E, N, N), and its derivative with respect to a sky shear
    about the stamp centre (the origin L_Gamma uses), (2, E, N, N)."""
    def render(g):
        s = jnp.array([[1.0 + g[0], g[1]], [g[1], 1.0 - g[0]]]) * jax.lax.rsqrt(1.0 - g[0] ** 2 - g[1] ** 2)
        ku = s[0, 0] * geo.ku + s[1, 0] * geo.kv                  # S^T k_sky
        kv = s[0, 1] * geo.ku + s[1, 1] * geo.kv
        ph = -(ku * geo.sky_offset[:, 0, None, None] + kv * geo.sky_offset[:, 1, None, None])
        return jnp.fft.ifft2(profile_k(u, ku, kv) * (jnp.cos(ph) + 1j * jnp.sin(ph)) * psi).real

    g0 = jnp.zeros(2, u.dtype)
    mu = render(g0)
    dmu = jnp.stack([jax.jvp(render, (g0,), (jnp.eye(2, dtype=u.dtype)[c],))[1] for c in range(2)])
    return mu, dmu
