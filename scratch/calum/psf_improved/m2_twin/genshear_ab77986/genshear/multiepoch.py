"""One object, all its epochs: from stamps to (e, R).

The estimator is joint over epochs (see ``estimators.gaussfit`` for why), so an
object's epochs are processed together: each epoch is reconvolved to its own round
Gamma, symmetrised, and enters one likelihood (or one set of moments); Stein's trace
then runs over all epochs' pixels.  Objects are batched by their number of usable
epochs so that every jitted call has static shapes.

Masks (note 41).  An epoch with any masked pixel (flag, cosmic ray, off-CCD) within
``mask_radius`` pixels of the object is dropped: 8 px for the fit, 12 px for the
wider-weight moments.  Masked pixels further out are filled with fresh noise of the
epoch's sigma, which keeps the noise model, and so Stein, exact.  This gives Delta m
consistent with 0 at UNIONS mask rates for a sigma_gamma cost of x1.023; every variant
that keeps masked pixels near the galaxy (noise fill, inpainting, masked weights in X)
was biased by 2-15% per affected galaxy, so none is offered.

Padding (notes/34).  ``prepare`` with ``grid_op`` reconvolves the tapered, zero-padded input on the operator
grid and crops X to the estimator's footprint; ``measure_object`` embeds the estimator's low-rank derivatives in
the operator grid before every Stein term, so L X and L Sigma see the stamp's real, non-periodic surroundings.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from genshear import detection, noise, psf, selection, stein
from genshear.estimators import gaussfit, moments
from genshear.operators import EpochGeometry, Grid, crop, crop_k, edge_taper, embed, epoch_geometry, inner


class OperatorSpace(NamedTuple):
    """The reconvolved data on the operator grid (larger than the estimator's footprint), where L and the
    noise covariance act.  The estimator's X is the central crop of ``xk``."""

    xk: jnp.ndarray        # (E, M, M) X~ on the operator grid
    spectrum: jnp.ndarray  # (E, M, M) its noise spectrum (exact on the footprint and its neighbourhood)
    geo: EpochGeometry
    kern: jnp.ndarray      # (E, M, M) K~ on the operator grid (the Price term's source-noise covariance)
    s_add: jnp.ndarray     # (E, M, M) the symmetrising part of the spectrum
    psi: jnp.ndarray       # (E, M, M) Psi~ on the operator grid
    grid: Grid


class Prepared(NamedTuple):
    """An object's epochs in reconvolved space."""

    xk: jnp.ndarray        # (E, N, N) X~ = K~ D~ + symmetrising noise, on the estimator's footprint
    weight: jnp.ndarray    # (E, N, N) likelihood weight W(k)
    spectrum: jnp.ndarray  # (E, N, N) total noise spectrum of X (periodic-stamp model; defines the estimator)
    s_add: jnp.ndarray     # (E, N, N) symmetrising part of it
    kern: jnp.ndarray      # (E, N, N) K~
    psi: jnp.ndarray       # (E, N, N) Psi~
    geo: EpochGeometry
    sig2_gamma: jnp.ndarray  # (E,)
    op: OperatorSpace | None = None   # None: the footprint is the whole (periodic) stamp


def epoch_keys(seed_hi, seed_lo, ep_index):
    """Per-epoch keys from the object's 64-bit seed and the epoch's index within the object,
    so the added noise is the same in every shear branch and does not depend on which other
    epochs were dropped."""
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), seed_hi), seed_lo)
    return jax.vmap(lambda i: jax.random.split(jax.random.fold_in(key, i)))(ep_index)    # (E, 2, key)


def _spectra(kern, sigma, symmetrise):
    s_x = sigma[:, None, None] ** 2 * jnp.abs(kern) ** 2
    s_add = noise.symmetrising_spectrum(s_x) if symmetrise else jnp.zeros_like(s_x)
    return s_x + s_add, s_add


def prepare(images, masks, psfs, jac, offset, sigma, keys, grid: Grid, cfg, sign=1.0, grid_op: Grid | None = None) \
        -> Prepared:
    """images, masks, psfs: (E, M, M) in FFT order (M the input stamp size); jac (E, 2, 2); offset (E, 2) pixels;
    sigma (E,); sign (+-1) multiplies all the noise drawn here (antithetic simulations, ``StampBatch.noise_sign``).

    ``grid`` is the estimator's footprint (N <= M).  With ``grid_op`` (size M' >= M, padded), the data are
    tapered over their outer ``cfg.edge_taper`` pixels, zero-padded to M', reconvolved there, and X is the
    central N x N crop: the operator L, the reconvolution and the noise see a non-periodic neighbourhood of the
    footprint (notes/34).  Without it, N = M and everything is periodic on the stamp (the pre-v1 behaviour)."""
    # noise is always drawn in float32 so that the realisation does not depend on the working dtype
    fill = sign * jax.vmap(lambda k: jax.random.normal(k, images.shape[1:], jnp.float32))(keys[:, 1]).astype(images.dtype)
    d = jnp.where(masks, sigma[:, None, None] * fill, images)
    n = grid.x.shape[-1]
    psf_est = crop(psfs, n)
    sig2_gamma = jax.vmap(lambda p, j: psf.gamma_variance(p, j, grid, cfg.gamma_scale))(psf_est, jac)
    geo = epoch_geometry(grid, jac, offset, sig2_gamma)
    kern = psf.reconvolution_kernel(psf_est, geo.gam)
    spec, s_add = _spectra(kern, sigma, cfg.symmetrise)
    weight = 1.0 / (spec + cfg.weight_floor * jnp.max(spec, axis=(-2, -1), keepdims=True))
    if grid_op is None:
        xk = kern * jnp.fft.fft2(d) + sign * jax.vmap(noise.draw_stationary)(keys[:, 0], s_add)
        return Prepared(xk=xk, weight=weight, spectrum=spec, s_add=s_add, kern=kern, psi=jnp.fft.fft2(psf_est),
                        geo=geo, sig2_gamma=sig2_gamma)
    m_op = grid_op.x.shape[-1]
    d_op = embed(d * edge_taper(d.shape[-1], cfg.edge_taper, d.dtype), m_op)
    geo_op = epoch_geometry(grid_op, jac, offset, sig2_gamma)
    kern_op = psf.reconvolution_kernel(embed(psfs, m_op), geo_op.gam)
    spec_op, s_add_op = _spectra(kern_op, sigma, cfg.symmetrise)
    xk_op = kern_op * jnp.fft.fft2(d_op) + sign * jax.vmap(noise.draw_stationary)(keys[:, 0], s_add_op)
    xk = crop_k(xk_op, n)
    return Prepared(xk=xk, weight=weight, spectrum=spec, s_add=s_add, kern=kern, psi=jnp.fft.fft2(psf_est),
                    geo=geo, sig2_gamma=sig2_gamma, op=OperatorSpace(xk=xk_op, spectrum=spec_op, geo=geo_op,
                                                                     kern=kern_op, s_add=s_add_op,
                                                                     psi=jnp.fft.fft2(embed(psfs, m_op)),
                                                                     grid=grid_op))


def taper(grid: Grid, r0: float, r1: float):
    """Fixed real-space apodisation about the stamp centre: 1 inside r0, raised cosine to 0 at r1 (pixels).
    90-degree symmetric (the grid is)."""
    r = jnp.sqrt(grid.x ** 2 + grid.y ** 2)
    t = 0.5 * (1.0 + jnp.cos(jnp.pi * jnp.clip((r - r0) / (r1 - r0), 0.0, 1.0)))
    return t.astype(grid.x.dtype)


def _taper_full(a, t):
    return jnp.fft.fft2(t * jnp.fft.ifft2(a).real)


def taper_lowrank(lr: stein.LowRank, t) -> stein.LowRank:
    """The derivatives of e(T X) with respect to X, from those of e with respect to X' = T X:
    every pixel vector is multiplied by T (real, diagonal), the coefficients are unchanged."""
    n = lr.G.shape[-1]
    vf = None if lr.Vf is None else jnp.fft.rfft2(t * jnp.fft.irfft2(lr.Vf, s=(n, n)))
    v = None if lr.V is None else _taper_full(lr.V, t)
    return lr._replace(grad=_taper_full(lr.grad, t), G=_taper_full(lr.G, t), V=v, Vf=vf)


def convergence_weight(dec, lo_hi):
    """C^2 smoothstep in ln(decrement): 1 below lo, 0 above hi (notes/35)."""
    lo, hi = lo_hi
    return detection.smoothstep((np.log(hi) - jnp.log(dec)) / (np.log(hi) - np.log(lo)))


def _gauss_outputs(sel, t_psf, weight, spectrum, geo, conv=None):
    """Output factory for the fit with selection: u -> (e_1, e_2, w e_1, w e_2, ln S/N).  With ``conv`` = (lo, hi)
    the outputs are functions of (u, dec) and w includes the convergence weight of the fit's final decrement."""
    def factory(uf):
        q0, gq, hq = selection.gauss_ln_snr_taylor(uf, weight, spectrum, geo, gaussfit.profile_k)

        def quantities(uu):
            d = uu - uf
            ln_snr = uu[0] + q0 + gq @ d + 0.5 * d @ hq @ d
            e1, e2, _ = gaussfit.eta_to_eps(uu[2], uu[3])
            r2 = e1 * e1 + e2 * e2
            ln_ratio = uu[1] + jnp.log(2.0 * (1.0 + r2) / (1.0 - r2)) - jnp.log(t_psf)
            return ln_snr, ln_ratio, selection.weight(ln_snr, ln_ratio, sel)

        def f(uu, dec=None):
            e = gaussfit.ellipticity(uu)
            ln_snr, _, w = quantities(uu)
            if conv is not None:
                w = w * convergence_weight(dec, conv)
            return jnp.concatenate([e, w * e, ln_snr[None]])
        f.quantities = quantities
        return f
    return factory


def _moments_outputs(sel, kappa, beta, size_cut):
    """Output function of the 5 projections (A_1, A_2, B, F_w, B_w) with selection, and its quantities."""
    sd_f = jnp.sqrt(jnp.sum(beta))                 # sd of F_w = sum beta_e <w_e, X_e>
    ln_lo, ln_hi, d_lo, d_hi = size_cut

    def quantities(m):
        f = jnp.maximum(m[3], 1e-3 * sd_f)       # S/N floor 1e-3: w < 1e-50 long before it binds
        ln_snr = jnp.log(f / sd_f)
        ln_rho = jnp.log(jnp.maximum(m[4] / f, 1e-6))
        w = selection.window(ln_snr, np.log(sel.snr[0]), np.log(sel.snr[1]), sel.delta) \
            * selection.window(ln_rho, ln_lo, ln_hi, d_lo, d_hi)
        return ln_snr, ln_rho, w

    def f(m):
        e = moments.ellipticity_from_projections(m, kappa)
        ln_snr, _, w = quantities(m)
        return jnp.concatenate([e, w * e, ln_snr[None]])
    f.quantities = quantities
    return f


def measure_object(images, masks, psfs, jac, offset, sigma, keys, grid: Grid, cfg, sign=1.0, grid_op: Grid | None = None):
    """e, R = R_naive - T (+ Price) and diagnostics for one object.

    With ``cfg.selection`` the estimator has five outputs, (e, w e, ln S/N), all differentiated
    exactly: ``Rw`` = R^[w e] is the response of the selected sum including the selection response,
    and (R_lnsnr, P_lnsnr, Q_lnsnr) are the pieces from which a smooth bin b(ln S/N) composes
    R^[b w e] after the fact (``validation.calib.smooth``)."""
    p = prepare(images, masks, psfs, jac, offset, sigma, keys, grid, cfg, sign, grid_op)
    sel = cfg.selection
    tap = None if cfg.apodize is None else taper(grid, *cfg.apodize)
    out = {}
    if sel is not None:
        m_psf = jax.vmap(lambda ps: psf.adaptive_moments(ps, grid))(crop(psfs, grid.x.shape[-1]))
        t_psf = selection.psf_trace(m_psf, jac)
        out["T_psf"] = t_psf
    # pole-free moments: the moments estimator itself, and the gaussfit initialiser
    sig2_w = p.sig2_gamma + cfg.moments_size2
    gauss_moments_init = cfg.estimator == "gaussfit" and cfg.gn_init == "moments"
    kern = moments.kernels(grid, jac, offset, sig2_w,
                           with_flux=(sel is not None and cfg.estimator == "moments") or gauss_moments_init)
    alpha, kappa = moments.epoch_weights(kern[:3], p.spectrum, cfg.moments_kfac)
    xk_est = p.xk if tap is None else _taper_full(p.xk, tap)
    if cfg.estimator == "gaussfit":
        pv = jnp.asarray(cfg.prior.vector(), images.dtype)
        conv = cfg.conv_weight if sel is not None else None
        factory = None if sel is None else _gauss_outputs(sel, t_psf, p.weight, p.spectrum, p.geo, conv)
        mk = kern[:3] * alpha[None, :, None, None]
        init = None
        if gauss_moments_init:      # notes/35: size and flux from the Gaussian-weighted flux and r^2 moment
            beta = moments.flux_weights(kern[3], p.spectrum)
            mk = jnp.concatenate([mk, kern[3:4] * beta[None, :, None, None], kern[2:3] * beta[None, :, None, None]])
            sb = jnp.sum(beta)
            init = (jnp.sum(beta * sig2_w) / sb, jnp.sum(beta * p.sig2_gamma) / sb, sb)
        res = gaussfit.lowrank(xk_est, p.weight, pv, p.geo, mk, kappa, cfg.gn_steps, cfg.damping, out_fn=factory,
                               init=init, conv=conv is not None)
        u, lr = res[0], res[1]
        if tap is not None:
            lr = taper_lowrank(lr, tap)
        out.update(decrement=gaussfit.decrement_fast(u, xk_est, p.weight, pv, p.geo), flux=jnp.exp(u[0]),
                   size2=jnp.exp(u[1]))
        if sel is not None:
            ln_snr, ln_ratio, w = factory(u).quantities(u)
            if conv is not None:
                wc = convergence_weight(res[2], conv)
                w = w * wc
                out.update(w_conv=wc, dec_conv=res[2])
    elif sel is None:
        lr = moments.lowrank(xk_est, kern, alpha, kappa)
        if tap is not None:
            lr = taper_lowrank(lr, tap)
    else:
        beta = moments.flux_weights(kern[3], p.spectrum)
        size_cut = selection.moments_size_thresholds(sel, t_psf, p.sig2_gamma, sig2_w, beta)
        G = moments.projections(kern, alpha, beta)
        if tap is not None:
            G = _taper_full(G, tap)
        f = _moments_outputs(sel, kappa, beta, size_cut)
        lr = moments.lowrank_projections(p.xk, G, f)
        ln_snr, ln_ratio, w = f.quantities(inner(G, p.xk[None]))
        out["ln_rho"] = ln_ratio
    # Stein's terms act on the operator grid: L X and L Sigma there, the estimator's vectors embedded
    if p.op is None:
        xk_s, spec_s, geo_s, grid_s, lr_s = p.xk, p.spectrum, p.geo, grid, lr
        kern_s, sadd_s, psi_s = p.kern, p.s_add, p.psi
    else:
        xk_s, spec_s, geo_s, grid_s = p.op.xk, p.op.spectrum, p.op.geo, p.op.grid
        kern_s, sadd_s, psi_s = p.op.kern, p.op.s_add, p.op.psi
        lr_s = stein.embed_lowrank(lr, grid_s.x.shape[-1])
    sigma_op = noise.stationary_op(spec_s)
    r_naive = stein.naive_response(lr_s, xk_s, grid_s, geo_s)
    price_ops = None
    if cfg.estimator == "gaussfit" and cfg.gain is not None:
        # source Poisson noise: Sigma_X = K diag(sigma^2 + mu/gain) K^H + Sigma_add, and the Price term
        # 1/2 Tr(Sigma'_c' H) with Sigma'_c' = K diag(d mu/d g_c'/gain) K^H, mu the fitted model rendered with the
        # epoch's PSF -- on the operator grid when padded (notes/35), so it sees the real neighbourhood
        mu, dmu = gaussfit.native_model_and_shear_derivative(u, geo_s, psi_s)
        sigma_op = noise.poisson_op(kern_s, sigma, mu, cfg.gain, sadd_s)
        price_ops = [noise.diagonal_op(kern_s, dmu[c] / cfg.gain) for c in range(2)]
        price = jnp.stack([stein.half_trace(lr_s, op) for op in price_ops], axis=1)        # [c, c']
        R = r_naive - stein.stein_trace(lr_s, sigma_op, grid_s, geo_s) + price
    else:
        R = r_naive - stein.stein_trace_stationary(lr_s, spec_s, grid_s, geo_s)
    out.update(e=lr.e[:2], R=R[:2], R_naive=r_naive[:2], max_abs_K=jnp.max(jnp.abs(p.kern)))
    ct = lambda a, b: stein.cross_trace(a, b, sigma_op, grid_s, geo_s)
    if sel is not None:
        gs = lr_s.grad[4]
        out.update(w=w, Rw=R[2:4], lnsnr=ln_snr, R_lnsnr=R[4],
                   P_lnsnr=jnp.stack([ct(lr_s.grad[2 + c], gs) + ct(gs, lr_s.grad[2 + c]) for c in range(2)]),
                   Q_lnsnr=ct(gs, gs))
        if cfg.estimator == "gaussfit":
            out["ln_size_ratio"] = ln_ratio
    if cfg.detection is not None:
        # h = (w e) or e; the estimator returns W h with R^[W h] = W R^[h] + h R^[W] - cross traces
        lr_d, diag = detection.weight_lowrank(p.xk, p.spectrum, p.geo, grid, jac, offset, cfg.detection)
        lr_ds = lr_d if p.op is None else stein.embed_lowrank(lr_d, grid_s.x.shape[-1])
        W = lr_d.e[0]
        n_w = stein.naive_response(lr_ds, xk_s, grid_s, geo_s)[0]                         # (2,) over c'
        if price_ops is None:
            r_w = n_w - stein.stein_trace_stationary(lr_ds, spec_s, grid_s, geo_s)[0]
        else:
            r_w = n_w - stein.stein_trace(lr_ds, sigma_op, grid_s, geo_s)[0] \
                + jnp.stack([stein.half_trace(lr_ds, op)[0] for op in price_ops])
        hi = jnp.array((2, 3) if sel is not None else (0, 1))
        h, Rh = lr.e[hi], R[hi]
        gw = lr_ds.grad[0]
        cross = jnp.stack([ct(gw, lr_s.grad[c]) + ct(lr_s.grad[c], gw) for c in hi])       # [c, c']
        if price_ops is not None:     # 1/2 Tr(Sigma' (grad W grad h^T + grad h grad W^T)) = <grad W, Sigma' grad h>
            cross = cross - jnp.stack([jnp.stack([inner(gw, op(lr_s.grad[c])) for op in price_ops]) for c in hi])
        out.update(w=W * (w if sel is not None else 1.0), Rw=W * Rh + h[:, None] * r_w[None] - cross,
                   Rw_fixdet=W * Rh, Rw_naive=W * r_naive[hi] + h[:, None] * n_w[None], R_det=r_w, **diag)
        if sel is not None:
            out.update(w_sel=w, Rw_sel=R[2:4])
    return out


def usable_epochs(masks, centres, radius):
    """True for epochs with no masked pixel within ``radius`` pixels of the object (numpy, host side)."""
    usable = np.ones(len(masks), bool)
    hit = np.flatnonzero(masks.any(axis=(-2, -1)))          # only epochs with a mask need the geometry
    rows, cols = np.mgrid[:masks.shape[-2], :masks.shape[-1]]
    d2 = (rows[None] - centres[hit, 0, None, None]) ** 2 + (cols[None] - centres[hit, 1, None, None]) ** 2
    usable[hit] = ~np.any(masks[hit] & (d2 < radius ** 2), axis=(-2, -1))
    return usable


def embed_psf(psfs, n):
    """Centred PSF images (Np x Np) -> centred N x N (crop or zero-pad about the central pixel)."""
    npsf = psfs.shape[-1]
    if npsf % 2 != 1:
        raise ValueError(f"PSF image size must be odd (centred on its central pixel), got {npsf}")
    if npsf == n:
        return psfs
    h = (min(n, npsf) - 1) // 2
    out = np.zeros(psfs.shape[:-2] + (n, n), psfs.dtype)
    cs, cd = (npsf - 1) // 2, (n - 1) // 2
    out[..., cd - h:cd + h + 1, cd - h:cd + h + 1] = psfs[..., cs - h:cs + h + 1, cs - h:cs + h + 1]
    return out
