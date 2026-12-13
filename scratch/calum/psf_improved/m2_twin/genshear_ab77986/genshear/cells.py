"""Detection on a sky lattice of cells, with per-peak Moments: the Stein-compatible measurement for data.

notes/51 P1 (design), notes/61 sec. 2 (this implementation and its validation on UNIONS).

Why.  On data there is no truth position to centre a stamp on, and a catalogue position (SExtractor's windowed
centroid on the coadd) is a function of the same noise: a C2 input that Stein does not see.  So stamps are cut at
noise-independent points -- the centres of a fixed sky lattice of cells -- and every galaxy is found and measured
inside its cell by smooth functions of the pixels:

    f_j(X) = sum_p  omega_j(y_p) * Z(y_p) * D_p(X) * w_p(X) * e_p(X)

* p runs over the continuous peaks y_p(X) of the detection field nu (``genshear.detection``: the same field, peak
  search, threshold, curvature and trace gates D_p);
* omega_j is cell j's window, a C^2 partition of unity of the sky: sum_j omega_j(y) = 1 for every y, so each peak
  is counted once over the lattice, and the sum over cells is translation invariant (so L about each stamp's own
  centre is the right generator for the total);
* Z is a smooth geometric exclusion around listed positions (Gaia stars: C0 inputs), 0 within r_in, 1 beyond r_out;
* e_p, w_p are the pole-free Moments (``estimators.moments``) and their smooth S/N and size selection
  (``genshear.selection``), measured with the Gaussian weight centred ON THE PEAK y_p (the per-peak measurement
  of notes/34 sec. 5 / notes/40), so a cell holding several galaxies measures each of them.

Every factor is a smooth function of X (C^2), so R^[f_j] = grad f_j . L X - Tr(L Sigma H_{f_j}) is exactly
dE[f_j]/dg, the detection and selection responses included; nothing noise-dependent is cut.

Exact trace.  For one peak, f depends on X only through linear functionals at y_p: the 10 jet functionals of nu
(orders 0-3), the 5 moment projections (A_1, A_2, B, F_w, B_w) and their 10 first derivatives in y.  With Q an
orthonormal basis of those 25 pixel vectors, H_f = Q M Q^T with M = d^2 f(X + Q a)/da^2 at a = 0 (the peak position
is two exact Newton steps from a stop-gradient start, so its derivatives are the implicit ones), and the trace is
the usual low-rank one (``stein.stein_trace_stationary``).  Checked against a brute-force pixel Hessian
(tests/genshear/test_cells.py).

The origin of the shear (the tilt).  L is about each stamp's centre, but omega_j and Z depend on absolute
position, so the per-cell responses add up to the response about a common origin only up to
-h tr(A grad s(Y)) per peak (h = f/(omega Z), s(Y) = sum_j omega_j(Y) c_j - Y the partition's periodic sawtooth): zero
on average over sub-cell positions, but O(|e|) noise per peak in the transitions.  The exact local fix is to take the
position factors about the peak: R^ gains tilt_j = -h grad(omega_j Z)(y_p) . (A_c' y_p), and then the sum over
cells is the common-origin response (noiselessly to machine precision, tests/genshear/test_cells.py).  Masks and the
window are C0 functions of observed position; their response under a shear about the galaxy itself is zero.

Per-peak outputs.  The n_peaks slots of a cell are returned separately, each with its own exact response (the
slots' functions are separate, so their responses add up to the cell's).  Which physical peak occupies which slot
is a discrete choice (by height), but the sum over slots is smooth; per-slot values are what a catalogue needs
(positions for correlation functions, CCD positions for null tests).

Source Poisson noise and the Price term (``CellConfig.gain``; notes/20 sec. 1.4).  With per-pixel variance
sigma^2 + mu/gain, Sigma_X gains K diag(mu/gain) K^H and R^ gains the Price term 1/2 Tr(Sigma'_c H).  mu and dmu/dg
are plug-ins: a Gaussian per found peak, its flux, size and ellipticity from that peak's own moments (the
smooth moments initialiser of notes/35), rendered with each epoch's PSF and sheared about the stamp centre.  Both
pieces are returned separately (``T_poisson``, ``price``), so an analysis can be done with and without them.

Inputs per cell (host side, noise-independent): the stamps of every epoch cut at the cell centre (any sub-pixel
offset), ``frame`` (2, 2) mapping a local sky offset (u, v) arcsec (the epochs' Jacobian frame) to the lattice's
plane (xi, eta) arcsec, and up to K exclusion positions in (u, v) arcsec.  The epoch drop rule is geometric at the
cell centre, with a radius covering the cell's support plus the moments' reach (``CellConfig.mask_radius``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from typing import NamedTuple

from genshear import detection, noise, psf, selection, stein
from genshear.api import Config, grid_sizes
from genshear.detection import Detection, smoothstep
from genshear.estimators import gaussfit, moments
from genshear.interface import StampBatch
from genshear.multiepoch import embed_psf, epoch_keys, prepare, usable_epochs
from genshear.operators import crop, inner, make_grid, to_fft_order
from genshear.selection import Selection

N_RESP = 6          # outputs with a response: W w e (2), W e (2), w e (2)
FAR = 1.0e3         # arcsec: an exclusion slot that excludes nothing


@dataclass(frozen=True)
class CellConfig:
    """The cell measurement (all fixed numbers).  ``base`` carries the estimator's settings (Moments; its
    ``detection`` sets the field, threshold and gates -- its radial ``window`` is replaced by the cell window --
    and its ``selection`` the S/N and size windows)."""

    base: Config = field(default_factory=lambda: Config(estimator="moments", detection=Detection(n_peaks=3)))
    spacing: float = 2.4             # arcsec: lattice spacing a
    transition: float = 0.3          # arcsec: half-width h of the window's transition (plateau |t| < a/2 - h)
    exclude_radius: tuple[float, float] = (0.6, 1.0)   # arcsec: exclusion Z = 0 inside r_in, 1 beyond r_out
    gain: float | None = None        # e-/ADU: source Poisson noise and the Price term (plug-in Gaussians)
    mask_radius: float = 20.0        # px: an epoch with a masked pixel this close to the cell centre is dropped
    batch_size: int = 64
    epoch_budget: int | None = 256

    def __post_init__(self):
        if self.base.estimator != "moments" or self.base.detection is None:
            raise ValueError("cells measure per-peak Moments with detection")
        if not 0 < self.transition < self.spacing / 2:
            raise ValueError("need 0 < transition < spacing/2")

    @property
    def support(self) -> float:
        """Half-width (arcsec, lattice plane) of a cell window's support."""
        return 0.5 * self.spacing + self.transition


def window_1d(t, spacing, transition):
    """b(t): 1 on |t| < a/2 - h, 1 - S((|t| - a/2 + h)/2h) across the transition, 0 beyond a/2 + h.  With the
    quintic smoothstep's S(x) + S(1 - x) = 1, b(t) + b(t - a) = 1 on [0, a]: a C^2 partition of unity of the line."""
    x = (jnp.abs(t) - (0.5 * spacing - transition)) / (2.0 * transition)
    return 1.0 - smoothstep(x)


def cell_window(y, frame, cfg: CellConfig):
    """omega(y) for a sky offset y (u, v) arcsec from the cell centre: b(xi) b(eta), (xi, eta) = frame y."""
    t = frame @ y
    return window_1d(t[0], cfg.spacing, cfg.transition) * window_1d(t[1], cfg.spacing, cfg.transition)


def exclusion(y, stars, cfg: CellConfig):
    """Z(y) = prod_s S((|y - y_s|^2 - r_in^2)/(r_out^2 - r_in^2)) over exclusion positions stars (K, 2)."""
    r_in, r_out = cfg.exclude_radius
    d2 = jnp.sum((y[None] - stars) ** 2, -1)
    return jnp.prod(smoothstep((d2 - r_in ** 2) / (r_out ** 2 - r_in ** 2)))


def candidate_points(cfg: CellConfig):
    """The candidate grid: every point of the detection grid within the circle that circumscribes the cell's
    support (any frame rotation), plus one grid step."""
    det = cfg.base.detection
    r = np.sqrt(2.0) * cfg.support + det.grid_step
    return detection.candidate_grid(replace(det, window=(0.5 * r, r - det.grid_step)))


def _projections(grid, jac, offset, sig2_w, alpha, beta, y):
    """The 5 moment projection vectors (Fourier, (5, E, N, N)) with the Gaussian weight centred on the sky offset y
    (arcsec) from the cell centre: pixel position offset_e + J_e^-1 y in each epoch."""
    off = offset + jnp.einsum("eij,j->ei", jnp.linalg.inv(jac), y)
    return moments.projections(moments.kernels(grid, jac, off, sig2_w, with_flux=True), alpha, beta)


def _peak_quantities(m, kappa, beta, size_cut, sel: Selection):
    """e, w, ln S/N from the 5 projections (as ``multiepoch._moments_outputs``)."""
    sd_f = jnp.sqrt(jnp.sum(beta))
    ln_lo, ln_hi, d_lo, d_hi = size_cut
    e = moments.ellipticity_from_projections(m, kappa)
    f = jnp.maximum(m[3], 1e-3 * sd_f)
    ln_snr = jnp.log(f / sd_f)
    ln_rho = jnp.log(jnp.maximum(m[4] / f, 1e-6))
    if sel is None:
        w = jnp.ones((), m.dtype)
    else:
        w = selection.window(ln_snr, np.log(sel.snr[0]), np.log(sel.snr[1]), sel.delta) \
            * selection.window(ln_rho, ln_lo, ln_hi, d_lo, d_hi)
    return e, w, ln_snr, ln_rho


def _orthonormal(V):
    return detection._orthonormal(V)


def gauss_native(u, yc, geo, psi):
    """Plug-in native-space model of one peak (an elliptical Gaussian, parameters u as ``estimators.gaussfit``,
    centroid ignored) at sky offset yc from the stamp's centre pixel's nominal position, and its derivative with
    respect to a sky shear about the stamp centre: (E, M, M), (2, E, M, M) real."""
    u = u.at[4].set(0.0).at[5].set(0.0)

    def render(g):
        s = jnp.array([[1.0 + g[0], g[1]], [g[1], 1.0 - g[0]]]) * jax.lax.rsqrt(1.0 - g[0] ** 2 - g[1] ** 2)
        ku = s[0, 0] * geo.ku + s[1, 0] * geo.kv
        kv = s[0, 1] * geo.ku + s[1, 1] * geo.kv
        pos = geo.sky_offset + yc[None]
        ph = -(ku * pos[:, 0, None, None] + kv * pos[:, 1, None, None])
        return jnp.fft.ifft2(gaussfit.profile_k(u, ku, kv) * (jnp.cos(ph) + 1j * jnp.sin(ph)) * psi).real

    g0 = jnp.zeros(2, u.dtype)
    mu = render(g0)
    dmu = jnp.stack([jax.jvp(render, (g0,), (jnp.eye(2, dtype=u.dtype)[c],))[1] for c in range(2)])
    return mu, dmu


PRICE_PRIOR = gaussfit.Prior(lnflux_sd=4.0, lnsize2_sd=2.0)     # a broad clamp for the plug-in model only


class CellContext(NamedTuple):
    """Everything per cell that the per-peak function needs besides the data (all fixed for the cell)."""

    fld: detection.Field
    alpha: jnp.ndarray
    beta: jnp.ndarray
    kappa: jnp.ndarray
    size_cut: tuple
    sig2_w: jnp.ndarray
    jac: jnp.ndarray
    offset: jnp.ndarray
    frame: jnp.ndarray
    stars: jnp.ndarray


def cell_context(p, psfs, jac, offset, frame, stars, grid, cfg: CellConfig) -> CellContext:
    """The cell's constants from its prepared epochs ``p`` (``multiepoch.prepare``): the detection field geometry,
    the moments' epoch weights alpha, beta and kappa (computed with the weight at the cell centre, so they are
    constants of the noise model, not functions of the peak position) and the size-window thresholds."""
    base = cfg.base
    n = grid.x.shape[-1]
    m_psf = jax.vmap(lambda ps: psf.adaptive_moments(ps, grid))(crop(psfs, n))
    t_psf = selection.psf_trace(m_psf, jac)
    sig2_w = p.sig2_gamma + base.moments_size2
    kern_c = moments.kernels(grid, jac, offset, sig2_w, with_flux=True)
    alpha, kappa = moments.epoch_weights(kern_c[:3], p.spectrum, base.moments_kfac)
    beta = moments.flux_weights(kern_c[3], p.spectrum)
    sel = base.selection if base.selection is not None else Selection()
    size_cut = selection.moments_size_thresholds(sel, t_psf, p.sig2_gamma, sig2_w, beta)
    fld = detection.field(p.xk, p.spectrum, p.geo, grid, jac, offset, base.detection)
    return CellContext(fld=fld, alpha=alpha, beta=beta, kappa=kappa, size_cut=size_cut, sig2_w=sig2_w, jac=jac,
                       offset=offset, frame=frame, stars=stars)


def peak_outputs(ctx: CellContext, xk, yp, grid, cfg: CellConfig):
    """The peak near the stop-gradient start yp, for data xk: (the N_RESP responded outputs
    (W w e, W e, w e), values (W, w, e, ln S/N, ln rho, nu/sigma_nu, y, D, m))."""
    det, sel = cfg.base.detection, cfg.base.selection
    n2 = xk.shape[-1] * xk.shape[-2]
    D, snr, y = detection.peak_gates(ctx.fld, ctx.fld.gfilt * xk / n2, yp, det)
    posfac = lambda yy: cell_window(yy, ctx.frame, cfg) * exclusion(yy, ctx.stars, cfg)
    pf, gpf = jax.value_and_grad(posfac)(y)
    Wd = D * pf
    m = inner(_projections(grid, ctx.jac, ctx.offset, ctx.sig2_w, ctx.alpha, ctx.beta, y), xk[None])
    e, w, ln_snr, ln_rho = _peak_quantities(m, ctx.kappa, ctx.beta, ctx.size_cut, sel)
    resp = jnp.concatenate([Wd * w * e, Wd * e, w * e])
    # tilt: the position factors (window x exclusion) taken about the peak, not the cell centre (module docstring)
    h = jnp.concatenate([D * w * e, D * e, jnp.zeros(2, e.dtype)])
    ay = jnp.stack([jnp.stack([y[0], -y[1]]), jnp.stack([y[1], y[0]])])                  # A_c' y, c' = 1, 2
    tilt = -h[:, None] * (ay @ gpf)[None, :]
    return resp, (Wd, w, e, ln_snr, ln_rho, snr, y, D, m, tilt)


def peak_lowrank(ctx: CellContext, xk, yp, kp, grid, cfg: CellConfig):
    """``stein.LowRank`` of one peak's responded outputs (zero if kp is False) and its values."""
    proj = lambda y: _projections(grid, ctx.jac, ctx.offset, ctx.sig2_w, ctx.alpha, ctx.beta, y)
    V = jnp.concatenate([detection.functional_vectors(ctx.fld, yp), proj(yp),
                         jnp.moveaxis(jax.jacfwd(proj)(yp), -1, 1).reshape((-1,) + xk.shape)])
    Q = _orthonormal(V)                                                          # (25, E, N, N)
    fa = lambda a: peak_outputs(ctx, xk + jnp.einsum("a,aexy->exy", a, Q), yp, grid, cfg)[0]
    a0 = jnp.zeros(Q.shape[0], xk.real.dtype)
    val, aux = peak_outputs(ctx, xk, yp, grid, cfg)
    gr = jax.jacrev(fa)(a0)                                                      # (N_RESP, 25)
    M = jax.hessian(fa)(a0)                                                      # (N_RESP, 25, 25)
    z = lambda t: jnp.where(kp, t, jnp.zeros_like(t))
    lr = stein.LowRank(e=z(val), grad=jnp.einsum("ca,aexy->cexy", z(gr), Q), G=Q, C=z(M), V=None)
    return lr, jax.tree_util.tree_map(z, aux)


def find_cell_peaks(ctx: CellContext, cfg: CellConfig):
    """Peaks whose cell window is non-zero: (y0 (n_peaks, 2), keep, diagnostics)."""
    inside = lambda y: cell_window(y, ctx.frame, cfg) > 0.0
    return detection.find_peaks(ctx.fld, cfg.base.detection, pts=candidate_points(cfg), inside=inside)


def price_ops(ctx: CellContext, m, y, keep, beta_sig, geo_s, kern_s, psi_s, gain):
    """(Sigma_poisson op, [Sigma'_1, Sigma'_2] ops, mu) from plug-in Gaussians of the found peaks."""
    sig2_w, sig2_gamma = beta_sig
    pv = jnp.asarray(PRICE_PRIOR.vector(), m.real.dtype)
    sb = jnp.sum(ctx.beta)
    init = (jnp.sum(ctx.beta * sig2_w) / sb, jnp.sum(ctx.beta * sig2_gamma) / sb, sb)

    def model(mm, yy, kp):
        u = gaussfit.initial_point(jnp.concatenate([jnp.zeros(1, mm.dtype), mm]), pv, ctx.kappa, init=init)
        mu, dmu = gauss_native(u, yy, geo_s, psi_s)
        return jnp.where(kp, mu, 0.0), jnp.where(kp, dmu, 0.0)

    mus, dmus = jax.vmap(model)(m, y, keep)
    mu, dmu = jnp.sum(mus, 0), jnp.sum(dmus, 0)
    op_p = noise.diagonal_op(kern_s, jnp.maximum(mu, 0.0) / gain)
    ops_c = [noise.diagonal_op(kern_s, dmu[c] / gain) for c in range(2)]
    return op_p, ops_c, mu


def measure_cell(images, masks, psfs, jac, offset, sigma, keys, frame, stars, grid, cfg: CellConfig, grid_op):
    """One cell: per-slot outputs (n_peaks leading axis) and diagnostics."""
    p = prepare(images, masks, psfs, jac, offset, sigma, keys, grid, cfg.base, 1.0, grid_op)
    ctx = cell_context(p, psfs, jac, offset, frame, stars, grid, cfg)
    y0, keep, diag = find_cell_peaks(ctx, cfg)
    y0 = jax.lax.stop_gradient(y0)
    lrs, aux = jax.vmap(lambda yp, kp: peak_lowrank(ctx, p.xk, yp, kp, grid, cfg))(y0, keep)
    Wd, w, e, ln_snr, ln_rho, snr, y, D, m, tilt = aux
    # Stein terms on the operator grid
    if p.op is None:
        xk_s, spec_s, geo_s, grid_s, kern_s, psi_s = p.xk, p.spectrum, p.geo, grid, p.kern, p.psi
        emb = lambda lr: lr
    else:
        o = p.op
        xk_s, spec_s, geo_s, grid_s, kern_s, psi_s = o.xk, o.spectrum, o.geo, o.grid, o.kern, o.psi
        emb = lambda lr: stein.embed_lowrank(lr, grid_s.x.shape[-1])
    lrs_s = jax.vmap(emb)(lrs)
    r_naive = jax.vmap(lambda lr: stein.naive_response(lr, xk_s, grid_s, geo_s))(lrs_s)          # (P, 6, 2)
    t_stat = jax.vmap(lambda lr: stein.stein_trace_stationary(lr, spec_s, grid_s, geo_s))(lrs_s)
    out = dict(R_naive=r_naive, T_stat=t_stat, tilt=tilt, W=Wd, w=w, e=e, f=lrs.e, lnsnr=ln_snr, ln_rho=ln_rho, nu=snr, y=y,
               D=D, flux_w=m[:, 3], keep=keep.astype(xk_s.real.dtype),
               omega=jax.vmap(lambda yy: cell_window(yy, frame, cfg))(y),
               excl=jax.vmap(lambda yy: exclusion(yy, stars, cfg))(y))
    if cfg.gain is not None:
        op_p, ops_c, mu = price_ops(ctx, m, y, keep, (ctx.sig2_w, p.sig2_gamma), geo_s, kern_s, psi_s, cfg.gain)
        out["T_poisson"] = jax.vmap(lambda lr: stein.stein_trace(lr, op_p, grid_s, geo_s))(lrs_s)
        out["price"] = jax.vmap(lambda lr: jnp.stack([stein.half_trace(lr, op) for op in ops_c], axis=1))(lrs_s)
        out["mu_peak"] = jnp.max(mu)
    out.update(diag)
    return out


def detect_cell(images, masks, psfs, jac, offset, sigma, keys, frame, stars, grid, cfg: CellConfig, grid_op):
    """Pass 1: the same cell function's detection weights only (no derivatives).  A cell whose slots all have W = 0
    contributes exactly 0 to f and to R^ (the smoothsteps vanish with their first two derivatives), so pass 2 can
    skip it: an exact shortcut."""
    p = prepare(images, masks, psfs, jac, offset, sigma, keys, grid, cfg.base, 1.0, grid_op)
    ctx = cell_context(p, psfs, jac, offset, frame, stars, grid, cfg)
    y0, keep, diag = find_cell_peaks(ctx, cfg)
    aux = jax.vmap(lambda yp: peak_outputs(ctx, p.xk, yp, grid, cfg)[1])(y0)
    Wd = jnp.where(keep, aux[0], 0.0)
    return dict(W=Wd, nu=jnp.where(keep, aux[5], 0.0), keep=keep.astype(Wd.dtype), **diag)


@partial(jax.jit, static_argnames=("cfg", "detect_only"))
def _measure_batch(images, masks, psfs, jac, offset, sigma, seed_hi, seed_lo, ep_index, frame, stars, cfg,
                   detect_only=False):
    n_in = images.shape[-1]
    n_est, n_op = grid_sizes(n_in, cfg.base)
    grid = make_grid(n_est, images.dtype)
    grid_op = None if n_op == n_est else make_grid(n_op, images.dtype)

    def one(im, ma, ps, ja, of, si, hi, lo, idx, fr, st):
        keys = epoch_keys(hi, lo, idx)
        fn = detect_cell if detect_only else measure_cell
        return fn(to_fft_order(im), to_fft_order(ma), to_fft_order(ps), ja, of, si, keys, fr, st, grid, cfg, grid_op)

    return jax.vmap(one)(images, masks, psfs, jac, offset, sigma, seed_hi, seed_lo, ep_index, frame, stars)


def detect_cells(batch: StampBatch, cfg: CellConfig, frame, stars=None) -> dict:
    """Pass 1 (``detect_cell``): per-slot W, nu, keep and the detection diagnostics; same inputs as measure_cells."""
    return measure_cells(batch, cfg, frame, stars, _detect_only=True)


def measure_cells(batch: StampBatch, cfg: CellConfig, frame, stars=None, _detect_only=False) -> dict:
    """Measure every cell of ``batch`` (one 'object' per cell, its stamps cut at the cell centre).

    frame: (n_cell, 2, 2) local (u, v) -> lattice (xi, eta); stars: (n_cell, K, 2) exclusion positions in (u, v)
    arcsec from the cell centre (pad with ``FAR``), or None.

    Returns per-slot arrays (n_cell, n_peaks, ...): ``f`` the 6 outputs (W w e1, W w e2, W e1, W e2, w e1, w e2),
    ``R`` their exact responses (6, 2) without source noise, ``R_naive``, ``T_stat``, ``tilt`` (R = R_naive - T_stat +
    tilt), with
    ``gain`` also ``T_poisson`` and ``price`` (R_poisson = R - T_poisson + price); the values W (detection x window
    x exclusion), w, e, lnsnr, ln_rho, nu (peak height / sigma_nu), y (peak offset (u, v) arcsec), D (detection gates),
    omega, excl; per cell ``n_epoch_used``, ``flags`` (1: no usable epoch) and the detection diagnostics."""
    batch.validate()
    base = cfg.base
    n_obj, size = batch.n_obj, batch.images.shape[-1]
    dt = np.dtype(base.dtype)
    frame = np.asarray(frame, float)
    stars = np.full((n_obj, 1, 2), FAR) if stars is None else np.asarray(stars, float)
    usable = usable_epochs(batch.masks, batch.centres, cfg.mask_radius)
    obj_of_epoch = np.repeat(np.arange(n_obj), batch.n_epoch)
    index_in_obj = np.arange(len(obj_of_epoch)) - batch.obj_start[obj_of_epoch]
    n_used = np.bincount(obj_of_epoch, usable, n_obj).astype(int)
    psfs = embed_psf(batch.psfs, size)
    seed = np.asarray(batch.seed, np.uint64)
    seed_hi, seed_lo = (seed >> np.uint64(32)).astype(np.uint32), (seed & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    offset = np.stack([batch.centres[:, 1], batch.centres[:, 0]], 1) - (size - 1) / 2.0
    jit_cfg = replace(cfg, batch_size=0, epoch_budget=None, mask_radius=0.0)
    pending = []
    for n_ep in np.unique(n_used[n_used > 0]):
        bs = cfg.batch_size if cfg.epoch_budget is None else \
            max(1, min(cfg.batch_size, 2 ** int(np.log2(max(1, cfg.epoch_budget // n_ep)))))
        objs = np.flatnonzero(n_used == n_ep)
        sel = np.flatnonzero(usable & (n_used[obj_of_epoch] == n_ep)).reshape(len(objs), n_ep)
        for s in range(0, len(objs), bs):
            o, ep = objs[s:s + bs], sel[s:s + bs]
            pad = np.concatenate([np.arange(len(o)), np.full(bs - len(o), len(o) - 1)])
            o_p, ep_p = o[pad], ep[pad]
            pending.append((o, _measure_batch(
                jnp.asarray(batch.images[ep_p], dt), jnp.asarray(batch.masks[ep_p]), jnp.asarray(psfs[ep_p], dt),
                jnp.asarray(batch.jacobians[ep_p], dt), jnp.asarray(offset[ep_p], dt),
                jnp.asarray(batch.sigma[ep_p], dt), jnp.asarray(seed_hi[o_p]), jnp.asarray(seed_lo[o_p]),
                jnp.asarray(index_in_obj[ep_p], jnp.int32), jnp.asarray(frame[o_p], dt),
                jnp.asarray(stars[o_p], dt), jit_cfg, _detect_only)))
    out: dict[str, np.ndarray] = {}
    for o, res in pending:
        for k, v in res.items():
            v = np.asarray(v, np.float64)[:len(o)]
            if k not in out:
                out[k] = np.zeros((n_obj,) + v.shape[1:])
            out[k][o] = v
    if not out:
        return dict(n_epoch_used=n_used, flags=np.ones(n_obj, int))
    if _detect_only:
        out["n_epoch_used"] = n_used
        return out
    out["R"] = out["R_naive"] - out["T_stat"] + out["tilt"]
    good = n_used > 0
    finite = np.isfinite(out["f"]).all((1, 2)) & np.isfinite(out["R"]).all((1, 2, 3))
    out["flags"] = np.where(~good, 1, np.where(finite, 0, 2))
    out["n_epoch_used"] = n_used
    return out
