"""Smooth peak-weight (SPW) detection from an object's epochs, calibrated by Stein.

Ported from research/selection/field.py (notes/40 sec. 1.2-1.3, 3.3); notes/34 for the package design.

What it computes
----------------
A detection weight W(X) for one stamp set (an object's epochs, centred on a noise-independent position: a
lattice point in the simulations, a cell centre in data).  The estimator then returns h = W w e (``w`` the
measured-S/N-and-size selection), and Stein's response of the product,

    R^[W h] = W R^[h] + h R^[W] - Tr(L Sigma (grad W grad h^T + grad h grad W^T)),

is exactly dE[W h]/dg whenever W is C^2 in X.  The detection response (how the probability of detecting a
galaxy changes with shear, and how the peak moves) is the h R^[W] and cross terms.

The detection field.  nu(y) = sum_e beta_e (G_d * X_e)(x_e(y)): each epoch's reconvolved image (round Gamma_e)
filtered by a round sky-frame Gaussian G_d (``sigma_d``) and evaluated at the sky point y (arcsec from the
stamp's nominal position; x_e(y) = d_e + J_e^-1 y in the epoch's pixels) by exact Fourier interpolation.  This
is a coadd built linearly from the epochs without resampling; beta_e = inverse-variance weights.  Its noise
sigma_nu, and those of its second derivatives (sigma_2, sigma_tr), are fixed numbers of the PSFs and noise.

Peaks.  The continuous maxima y_p of nu (grad nu = 0, Hessian negative definite) near the stamp centre, each
weighted

    W_p = S((nu_p/sigma_nu - lo)/(hi - lo)) * S((kappa_p/(k0 sigma_2))^2) * S((-tr H_p/sigma_tr - 0.5)/1.5)
          * S((r_out^2 - |y_p|^2)/(r_out^2 - r_in^2)),       W = sum_p W_p,

S the C^2 quintic smoothstep (exactly 0 below 0, 1 above 1), kappa = det H/sqrt(tr^2 + (0.1 sigma_tr)^2) the
curvature significance.  Why each factor is what it is (notes/40):
* threshold: a smoothstep, not a step (a hard threshold has a surface delta in its Hessian that Stein misses;
  notes/40 run A: m unusable, Hill alpha 0.6);
* gate: a peak can also appear or vanish by merging with a saddle (a fold).  There kappa^2 ~ s, s the
  data-space distance to the merger, so a gate smooth in kappa^2 is C^2 (one in kappa is only C^1 and gives the
  Stein term a log-divergent variance), and in units of its noise so the transition is equally wide at every
  brightness (the scale-free q-gate of run A had heavy tails for faint peaks);
* position window: smooth in |y|^2, about the noise-independent stamp centre.  With a plateau much wider than
  the centroid noise, a galaxy's own peak always sits on it, so E[W] is translation invariant and L about the
  stamp centre is the right generator (the motion of the peak is inside grad W through dy_p/dX).

Smoothness by construction: W is C^2 iff every way a peak can enter or leave the sum has zero weight there.
Threshold, fold and window are covered by the factors above.  The remaining way is algorithmic: the search
must find EVERY continuous peak with non-zero weight, whatever its sub-pixel position (grid local maxima do
not: in blends a peak on a brighter neighbour's slope is intermittently not a grid maximum and flickers;
notes/40 table 1.3).  So candidates are all points of a fixed sky grid (noise-independent) whose one-step
Newton prediction is a maximum within half a grid step, above a pre-threshold below ``lo``; each is refined by
damped Newton on the exact nu, continuous peaks found from several grid points are merged by position, and a
peak counts only if the remaining Newton step is < 1e-3 grid steps (a gradient test alone accepted points on
near-fold ridges in research, 1 image in 3e5, T ~ 2e4).  ``n_peaks`` peaks are kept by height; the extra
output ``det_dropped`` is the largest nu/sigma_nu among merged peaks that were not kept (must stay < lo).

Positions.  Where positions enter non-smoothly they are noise-independent: the stamp centre (window centre,
the shape fit's seed) and the candidate grid.  The noisy positions y_p enter only smoothly: y_p is two exact
Newton steps from a stop-gradient start t0 at the converged peak, so its derivatives are the implicit ones,
dy/dX = -H^-1 d(grad nu)/dX.  (In data, the stamps are cut on a noise-independent cell lattice; with the
shape fit seeded at the cell centre this measures the cell's galaxy: blends and cells holding several
galaxies need the per-peak measurement of notes/40, which this module does not do yet.)

Exact trace.  W_p depends on X only through 10 linear functionals at y_p: nu, its gradient (2), Hessian (3)
and third derivatives (4) (the last because y_p moves).  So H_W has rank <= 10 n_peaks; with Q an orthonormal
basis of those functionals' pixel vectors and M = d2 W(X + Q a)/da2, H_W = Q M Q^T exactly and the trace is
sum_ab M_ab <q_b, L Sigma q_a>, done by ``stein.stein_trace_stationary``.  Checked against a brute-force pixel
Hessian in float64 (tests/genshear/test_detection.py), with moving peaks and fractional weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from genshear.operators import EpochGeometry, Grid
from genshear.stein import LowRank


@dataclass(frozen=True)
class Detection:
    sigma_d: float = 0.28                      # arcsec: detection filter (1.5 px at 0.187"/px, notes/40)
    threshold: tuple[float, float] = (4.0, 6.0)   # smoothstep in nu/sigma_nu from lo to hi
    k0: float = 2.0                            # curvature gate scale, units of sigma_2 (notes/40 run B best)
    window: tuple[float, float] = (1.0, 1.5)   # arcsec: position window plateau / outer radius
    n_peaks: int = 3                           # peaks kept per stamp (by height)
    n_cand: int = 12                           # candidates refined
    pre: float = 2.5                           # candidate pre-threshold (sigma_nu), below threshold[0]
    grid_step: float = 0.187                   # arcsec: candidate grid spacing
    newton_iters: int = 25

    def __post_init__(self):
        if not self.pre < self.threshold[0] < self.threshold[1]:
            raise ValueError("need pre < lo < hi")
        if not 0 < self.window[0] < self.window[1]:
            raise ValueError("need 0 < r_in < r_out")


def smoothstep(x):
    """C^2 quintic step: 0 for x <= 0, 1 for x >= 1."""
    t = jnp.clip(x, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


# jet functionals: polynomial in (i ku, i kv) of orders 0..3, as (a, b) exponents
_JET = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))


class Field(NamedTuple):
    """The detection field of one object: per-epoch data spectra and geometry."""

    A: jnp.ndarray       # (E, N, N) complex: beta_e G_d~ X~_e / N^2
    ku: jnp.ndarray      # (E, N, N) sky wavevectors
    kv: jnp.ndarray
    kx: jnp.ndarray      # (N,) pixel wavenumbers (FFT order) along columns / rows
    jinv: jnp.ndarray    # (E, 2, 2) J^-1
    offset: jnp.ndarray  # (E, 2) object position d_e (x, y) pixels from the centre pixel
    gfilt: jnp.ndarray   # (E, N, N) beta_e G_d~ (real)
    s_nu: jnp.ndarray
    s_2: jnp.ndarray
    s_tr: jnp.ndarray


def field(xk, spectrum, geo: EpochGeometry, grid: Grid, jac, offset, det: Detection) -> Field:
    n2 = xk.shape[-1] * xk.shape[-2]
    k2 = geo.ku ** 2 + geo.kv ** 2
    g = jnp.exp(-0.5 * det.sigma_d ** 2 * k2)
    var0 = jnp.sum(g * g * spectrum, axis=(-2, -1)) / n2
    beta = (1.0 / var0) / jnp.sum(1.0 / var0)
    w2 = beta[:, None, None] ** 2 * g * g * spectrum / n2
    s_nu = jnp.sqrt(jnp.sum(w2))
    s_2 = jnp.sqrt(jnp.sum(w2 * 0.5 * (geo.ku ** 4 + geo.kv ** 4)))
    s_tr = jnp.sqrt(jnp.sum(w2 * k2 * k2))
    gf = beta[:, None, None] * g
    return Field(A=gf * xk / n2, ku=geo.ku, kv=geo.kv, kx=grid.kx[0], jinv=jnp.linalg.inv(jac), offset=offset,
                 gfilt=gf, s_nu=s_nu, s_2=s_2, s_tr=s_tr)


def _poly(f: Field, orders):
    """(len(orders), E, N, N) complex: (i ku)^a (i kv)^b."""
    return jnp.stack([(1j * f.ku) ** a * (1j * f.kv) ** b for a, b in orders])


def _pixel_coords(f: Field, y):
    """Epoch pixel coordinates x_e(y) = d_e + J_e^-1 y, (P, E, 2), for sky points y (P, 2)."""
    return f.offset[None] + jnp.einsum("eij,pj->pei", f.jinv, y)


def evaluate(f: Field, A, y, orders=_JET[:6]):
    """Re sum_e sum_k A_e(k) poly(k) exp(i k . x_e(y)) for sky points y (P, 2): (len(orders), P).
    Separable in the pixel wavenumbers: x_e(y) is a pixel position, so exp(i k.x) = exp(i kx x) exp(i ky y)."""
    xy = _pixel_coords(f, y)                                           # (P, E, 2)
    ex = jnp.exp(1j * f.kx[None, None, :] * xy[..., 0:1])              # (P, E, N) columns
    ey = jnp.exp(1j * f.kx[None, None, :] * xy[..., 1:2])              # (P, E, N) rows
    B = _poly(f, orders) * A[None]                                     # (K, E, Ny, Nx)
    T = jnp.einsum("keyx,pex->kpey", B, ex)
    return jnp.einsum("kpey,pey->kp", T, ey).real


def jet(f: Field, A, y):
    """nu, grad (2), Hessian (2, 2) at one sky point y (2,)."""
    v = evaluate(f, A, y[None])[:, 0]
    return v[0], v[1:3], jnp.array([[v[3], v[4]], [v[4], v[5]]])


def _newton_dir(g, H):
    det = H[0, 0] * H[1, 1] - H[0, 1] ** 2
    nd = (det > 0) & (H[0, 0] < 0)
    return -jnp.linalg.solve(jnp.where(nd, H, -jnp.eye(2, dtype=H.dtype)), g), nd


def refine(f: Field, A, y0, det: Detection):
    """Damped Newton from y0 to a continuous maximum (fixed iteration count); (y, converged)."""
    lam_min = 1e-12

    def body(_, y):
        _, g, H = jet(f, A, y)
        step, nd = _newton_dir(g, H)
        step_g = g / jnp.maximum(jnp.max(jnp.abs(jnp.diag(H))), lam_min)
        step = jnp.where(nd, step, step_g)
        nrm = jnp.max(jnp.abs(step))
        return y + step * jnp.minimum(1.0, 0.5 * det.grid_step / jnp.maximum(nrm, lam_min))

    y = jax.lax.fori_loop(0, det.newton_iters, body, y0)
    _, g, H = jet(f, A, y)
    step, nd = _newton_dir(g, H)
    ok = nd & (jnp.max(jnp.abs(step)) < 1e-3 * det.grid_step)
    return y, ok


def candidate_grid(det: Detection):
    """Fixed sky grid (noise-independent) covering the window plus one step, (P, 2) arcsec."""
    h = int(np.ceil(det.window[1] / det.grid_step)) + 1
    t = np.arange(-h, h + 1) * det.grid_step
    u, v = np.meshgrid(t, t, indexing="ij")
    keep = u ** 2 + v ** 2 <= (det.window[1] + det.grid_step) ** 2
    return np.stack([u[keep], v[keep]], 1)


def find_peaks(f: Field, det: Detection, pts=None, inside=None):
    """Continuous peaks near the stamp centre: (y (n_peaks, 2), ok (n_peaks,), diagnostics).

    All non-smooth choices here (which grid points, merging, truncation) only decide which peaks are
    refined; a peak's position and weight are smooth functions of X once found.  Completeness is the
    requirement: ``dropped`` reports the largest height among merged peaks that were not kept.

    ``pts`` (P, 2) replaces the default candidate grid and ``inside(y) -> bool`` the default acceptance region
    (|y| < r_out + 2 grid steps); both must be noise-independent (``genshear.cells`` uses a cell's support)."""
    pts = jnp.asarray(candidate_grid(det) if pts is None else pts, f.A.real.dtype)
    v = evaluate(f, f.A, pts)                                          # (6, P)
    g = v[1:3].T
    H = jnp.stack([jnp.stack([v[3], v[4]], -1), jnp.stack([v[4], v[5]], -1)], -2)     # (P, 2, 2)
    dh = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] ** 2
    nd = (dh > 0) & (H[:, 0, 0] < 0)
    t = -jnp.linalg.solve(jnp.where(nd[:, None, None], H, -jnp.eye(2, dtype=H.dtype)[None]), g[..., None])[..., 0]
    pred = v[0] + 0.5 * jnp.sum(g * t, -1)
    near = jnp.max(jnp.abs(t), -1) < 0.5 * det.grid_step
    cand = nd & (jnp.max(jnp.abs(t), -1) < 1.5 * det.grid_step) & (pred > det.pre * f.s_nu)
    score = jnp.where(cand, pred / f.s_nu + jnp.where(near, 1e4, 0.0), -jnp.inf)
    # non-maximum suppression on the predicted positions (several grid points predict the same peak)
    m = min(4 * det.n_cand, pts.shape[0])
    vals, idx = jax.lax.top_k(score, m)
    yp = pts[idx] + t[idx]
    dp = jnp.sqrt(jnp.sum((yp[:, None] - yp[None]) ** 2, -1))
    earlier = jnp.tril(jnp.ones((m, m), bool), -1)
    sup = jnp.any((dp < 0.5 * det.grid_step) & earlier & jnp.isfinite(vals)[None, :], axis=1)
    vals2, i2 = jax.lax.top_k(jnp.where(sup, -jnp.inf, vals), det.n_cand)
    idx = idx[i2]
    valid = jnp.isfinite(vals2)
    y, ok = jax.vmap(lambda y0: refine(f, f.A, y0, det))(pts[idx] + t[idx])
    region = (jnp.sum(y * y, -1) < (det.window[1] + 2 * det.grid_step) ** 2) if inside is None else jax.vmap(inside)(y)
    ok = ok & valid & region
    # one representative per continuous peak (first in candidate order)
    d = jnp.sqrt(jnp.sum((y[:, None] - y[None]) ** 2, -1))
    earlier = jnp.tril(jnp.ones((det.n_cand, det.n_cand), bool), -1)
    own = ok & ~jnp.any((d < 0.3 * det.grid_step) & earlier & ok[None, :], axis=1)
    hgt = jax.vmap(lambda yy: jet(f, f.A, yy)[0])(y)
    sc = jnp.where(own, hgt, -jnp.inf)
    v2, i2 = jax.lax.top_k(sc, det.n_peaks)
    keep = jnp.isfinite(v2)
    dropped = jnp.max(jnp.where(own, hgt, -jnp.inf).at[i2].set(-jnp.inf)) / f.s_nu
    diag = dict(det_ncand=jnp.sum(cand), det_npeak=jnp.sum(own), det_dropped=jnp.maximum(dropped, -99.0),
                det_truncated=(jnp.sum(jnp.isfinite(vals) & ~sup) > det.n_cand).astype(f.A.real.dtype))
    return y[i2], keep, diag


def peak_gates(f: Field, A, y0, det: Detection):
    """The peak near the stop-gradient start y0 (two exact Newton steps): its threshold x curvature x trace gates
    (everything in W_p but the position window), nu/sigma_nu and its position y."""
    y = jax.lax.stop_gradient(y0)
    for _ in range(2):
        _, g, H = jet(f, A, y)
        y = y - jnp.linalg.solve(H, g)
    nu, _, H = jet(f, A, y)
    tr = H[0, 0] + H[1, 1]
    dh = H[0, 0] * H[1, 1] - H[0, 1] ** 2
    kap = dh / jnp.sqrt(tr * tr + (0.1 * f.s_tr) ** 2)
    lo, hi = det.threshold
    w = smoothstep((nu / f.s_nu - lo) / (hi - lo)) \
        * smoothstep((kap / (det.k0 * f.s_2)) ** 2) * smoothstep((-tr / f.s_tr - 0.5) / 1.5)
    return w, nu / f.s_nu, y


def peak_weight(f: Field, A, y0, det: Detection):
    """W_p of the peak near the stop-gradient start y0 (two exact Newton steps), and (nu/sigma, y)."""
    w, snr, y = peak_gates(f, A, y0, det)
    r_in, r_out = det.window
    return w * smoothstep((r_out ** 2 - jnp.sum(y * y)) / (r_out ** 2 - r_in ** 2)), snr, y


def functional_vectors(f: Field, y):
    """Pixel vectors (Fourier, (10, E, N, N)) of the 10 jet functionals at sky point y: <q, X> = jet value.
    For a(X) = Re sum c(k) X~(k), q~ = N^2 conj(c) (``operators.inner`` is Parseval with 1/N^2)."""
    n2 = f.A.shape[-1] * f.A.shape[-2]
    xy = _pixel_coords(f, y[None])[0]                                  # (E, 2)
    ph = jnp.exp(1j * (f.kx[None, None, :] * xy[:, 0, None, None] + f.kx[None, :, None] * xy[:, 1, None, None]))
    c = _poly(f, _JET) * (f.gfilt * ph)[None] / n2
    return n2 * jnp.conj(c)


def _orthonormal(V):
    """Orthonormal basis (w.r.t. ``inner``) of the span of V (r, E, N, N) complex Fourier arrays of real images."""
    n2 = V.shape[-1] * V.shape[-2]
    flat = V.reshape(V.shape[0], -1)
    R = jnp.concatenate([flat.real, flat.imag], 1) / jnp.sqrt(n2)
    q, _ = jnp.linalg.qr(R.T)                                          # (2P, r)
    q = q.T * jnp.sqrt(n2)
    P = flat.shape[1]
    return (q[:, :P] + 1j * q[:, P:]).reshape(V.shape)


def weight_lowrank(xk, spectrum, geo: EpochGeometry, grid: Grid, jac, offset, det: Detection):
    """W(X) with its gradient and exact low-rank Hessian (``stein.LowRank`` with one output), and diagnostics."""
    f = field(xk, spectrum, geo, grid, jac, offset, det)
    n2 = xk.shape[-1] * xk.shape[-2]
    y0, keep, diag = find_peaks(f, det)
    y0 = jax.lax.stop_gradient(y0)

    def one(yp, kp):
        Q = _orthonormal(functional_vectors(f, yp))                    # (10, E, N, N)

        def wa(a):
            xa = xk + jnp.einsum("a,aexy->exy", a, Q)
            return peak_weight(f, f.gfilt * xa / n2, yp, det)[0]

        a0 = jnp.zeros(Q.shape[0], xk.real.dtype)
        w, snr, yy = peak_weight(f, f.A, yp, det)
        gr, M = jax.grad(wa)(a0), jax.hessian(wa)(a0)
        return jnp.where(kp, w, 0.0), jnp.where(kp, gr, 0.0), jnp.where(kp, M, 0.0), Q, snr, yy

    w, gr, M, Q, snr, yy = jax.vmap(one)(y0, keep)
    r = Q.shape[0] * Q.shape[1]
    Qf = Q.reshape((r,) + Q.shape[2:])
    grad = jnp.einsum("pa,paexy->exy", gr, Q)
    C = jax.scipy.linalg.block_diag(*[M[i] for i in range(M.shape[0])])[None]
    lr = LowRank(e=jnp.sum(w)[None], grad=grad[None], G=Qf, C=C, V=None)
    main = jnp.argmax(jnp.where(keep, snr, -jnp.inf))
    diag.update(det_w=jnp.sum(w), det_snr=jnp.where(jnp.any(keep), snr[main], 0.0),
                det_y=jnp.where(jnp.any(keep), yy[main], jnp.zeros(2, yy.dtype)), det_nw=jnp.sum(w > 1e-6))
    return lr, diag

