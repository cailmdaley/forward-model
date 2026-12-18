"""Differentiable beyond-2pt weak-lensing summary statistics in pure JAX.

Provides smooth, JAX-differentiable (`jax.grad`, `jax.jacfwd`, `jax.jit`) summary
statistics for masked HEALPix convergence/shear fields and 2D flat-sky patches:

1. **Multi-scale aperture-mass ($M_{\\rm ap}$) / smoothed $\\kappa$ peak counts**
   via harmonic Gaussian or compensated Difference-of-Gaussians (DoG) filtering,
   8-neighbour soft local-maximum weights, and difference-of-sigmoids soft binning.
2. **1-pt convergence PDF & central moments** (mean, variance, skewness, excess
   kurtosis, and soft-binned PDF on the exact survey mask).
3. **Wavelet / Scattering Transform (ST) $S_1, S_2$**:
   - Spherical dyadic Starlet/DoG scattering transform on masked HEALPix maps using
     `narcissus.sht` (exact adjoints).
   - 2D flat-sky oriented Morlet wavelet scattering transform using `jnp.fft`.

All spherical harmonic transforms go through `narcissus.sht` (`ducc0` wrapped as
JAX primitives with exact adjoints).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody, sht

ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class BalrogCrowdingParams:
    """Differentiable 4-parameter density-coupled Balrog crowding/blending model.

    Models linear and second-order (quadratic) density-coupled systematic effects
    measured in real MegaCam Balrog injections (River 3 Wave 2/8):

    - `c_m`: linear density-coupled multiplicative shear bias amplitude in overdense
      regions, `m_blend(x) = c_m * x_pos + c_m2 * (x_pos**2 - x_pos)`, where
      `x_pos = softplus_beta * softplus(x / softplus_beta)`.
    - `c_n`: linear density-coupled effective source-density / shape-noise modulation
      amplitude, `sigma_e_obs(x) = sigma_e / sqrt(n_eff_ratio(x))`, where
      `n_eff_ratio(x) = f_min + (1 - f_min) * exp((c_n * x_clip + c_n2 * x_clip**2) / (1 - f_min))`.
    - `c_m2`: quadratic density-coupled multiplicative shear bias curvature
      (defaults to `0.0` for backward compatibility with the 2-parameter linear model).
    - `c_n2`: quadratic density-coupled effective source-density curvature
      (defaults to `0.0` for backward compatibility with the 2-parameter linear model).

    When `c_m = c_n = c_m2 = c_n2 = 0`, `apply_balrog_crowding` is the exact identity.
    """

    c_m: float | jax.Array = 0.0
    c_n: float | jax.Array = 0.0
    c_m2: float | jax.Array = 0.0
    c_n2: float | jax.Array = 0.0

    def tree_flatten(self):
        return (self.c_m, self.c_n, self.c_m2, self.c_n2), ()

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


def apply_balrog_crowding(
    g1: jax.Array,
    g2: jax.Array,
    noise1: jax.Array,
    noise2: jax.Array,
    crowding_proxy: jax.Array,
    params: BalrogCrowdingParams,
    *,
    crowding_std: float | jax.Array | None = None,
    softplus_beta: float = 0.25,
    min_neff_ratio: float = 0.5,
    clip_sigma: float = 3.0,
) -> tuple[jax.Array, jax.Array]:
    """Apply differentiable density-coupled Balrog crowding/blending to shear maps.

    Parameters
    ----------
    g1, g2
        True shear components (footprint pixels or full-sky HEALPix maps, any
        broadcastable shape, e.g. `(n_bins, n_pix)` or `(n_pix,)`).
    noise1, noise2
        Additive shape-noise realizations matching `g1, g2` (zero crowding baseline).
    crowding_proxy
        Local foreground overdensity or convergence proxy field correlated with
        galaxy crowding (same shape as `g1` or broadcastable to `g1`).
    params
        `BalrogCrowdingParams(c_m, c_n)` nuisance parameters.
    crowding_std
        Fixed fiducial standard deviation normalizing `crowding_proxy`. Pass a
        fixed fiducial scalar when differentiating through `crowding_proxy`; if
        `None`, uses `stop_gradient(std(crowding_proxy))`.
    softplus_beta
        Smoothness width of the positive-overdensity ramp (`beta -> 0` recovers
        `max(x, 0)`).
    min_neff_ratio
        Strict lower floor on effective source-density ratio (`0 < f_min < 1`),
        preventing singular shape-noise variance in extreme environments.
    clip_sigma
        Smooth `tanh` saturation scale (in units of `crowding_std`) for the
        density modulation exponent so `exp(...)` remains well-conditioned.

    Returns
    -------
    e1_obs, e2_obs
        Observed shear components with density-coupled blending bias and
        crowding-modulated shape noise.
    """
    g1 = jnp.asarray(g1)
    g2 = jnp.asarray(g2)
    noise1 = jnp.asarray(noise1, dtype=g1.dtype)
    noise2 = jnp.asarray(noise2, dtype=g1.dtype)
    proxy = jnp.asarray(crowding_proxy, dtype=g1.dtype)

    if crowding_std is None:
        std = jax.lax.stop_gradient(jnp.maximum(jnp.std(proxy), 1e-12))
    else:
        std = jnp.asarray(crowding_std, dtype=g1.dtype)

    x = proxy / jnp.maximum(std, 1e-12)
    beta = jnp.asarray(softplus_beta, dtype=g1.dtype)
    # Smooth positive-overdensity ramp (C^infty everywhere; x_pos -> max(x, 0) as beta -> 0).
    x_pos = beta * jax.nn.softplus(x / beta)
    c_m = jnp.asarray(params.c_m, dtype=g1.dtype)
    c_n = jnp.asarray(params.c_n, dtype=g1.dtype)
    c_m2 = jnp.asarray(params.c_m2, dtype=g1.dtype)
    c_n2 = jnp.asarray(params.c_n2, dtype=g1.dtype)

    m_blend = c_m * x_pos + c_m2 * (x_pos * x_pos - x_pos)

    clip = jnp.asarray(clip_sigma, dtype=g1.dtype)
    x_clip = clip * jnp.tanh(x / clip)
    f_min = jnp.asarray(min_neff_ratio, dtype=g1.dtype)
    span = jnp.asarray(1.0, dtype=g1.dtype) - f_min
    # Exact value 1.0 and exact linear slope 1.0 at c_n = c_n2 = 0, strictly > f_min everywhere.
    u_n = c_n * x_clip + c_n2 * (x_clip * x_clip)
    exponent = jnp.clip(u_n / span, -10.0, 10.0)
    neff_ratio = f_min + span * jnp.exp(exponent)
    noise_scale = 1.0 / jnp.sqrt(neff_ratio)

    e1_obs = (1.0 + m_blend) * g1 + noise_scale * noise1
    e2_obs = (1.0 + m_blend) * g2 + noise_scale * noise2
    return e1_obs, e2_obs


def nbody_tomographic_convergence(
    cosmo: theory.Cosmology,
    delta_shells: jax.Array,
    chi_edges: jax.Array | np.ndarray,
    z_grid: jax.Array | np.ndarray,
    nz_bins: jax.Array | np.ndarray,
    *,
    a_ia: float | jax.Array = 0.0,
    eta_ia: float | jax.Array = 0.0,
    z_pivot: float = 0.62,
    a_bar: float | jax.Array = 0.0,
    k_bar_hmpc: float | jax.Array = 0.4,
    bar_power: float | jax.Array = 2.0,
    bar_rebound: float | jax.Array = 0.0,
    k_rebound_hmpc: float | jax.Array = 2.5,
    nside: int | None = None,
    lmax: int | None = None,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Project `narcissus.nbody` matter shells into tomographic convergence maps.

    Composes `narcissus.nbody` lightcone shells `(S, npix)` with exact
    `narcissus.lensing.born_source_weights`, NLA intrinsic alignments matching
    `narcissus.spectra.WeakLensing`, and optional scale-dependent baryonic
    feedback suppression `W_bar(ell; A_bar, k_bar * chi(z_bar_b))`.

    Also returns a physically correlated foreground projected overdensity map
    `delta_fg` `(npix,)` weighted by the combined low-z source/lens kernel
    (`z < 0.8`) for density-coupled Balrog crowding forward-modeling.

    Parameters
    ----------
    cosmo
        `narcissus.theory.Cosmology` pytree.
    delta_shells
        `(S, npix)` HEALPix RING surface-density contrast shells from
        `nbody.lpt_shells` or `nbody.pm_shells`.
    chi_edges
        `(S + 1,)` comoving shell edges in Mpc (matching `nbody`).
    z_grid
        `(M,)` redshift grid for `nz_bins`.
    nz_bins
        `(n_bins, M)` tomographic source redshift distributions.
    a_ia, eta_ia, z_pivot
        NLA intrinsic-alignment amplitude, redshift slope, and pivot redshift.
    a_bar, k_bar_hmpc
        Smooth baryonic feedback suppression amplitude (`0` = dark-matter only)
        and characteristic scale `k_bar` in `h / Mpc`.
    nside, lmax, nthreads
        HEALPix resolution and harmonic cutoff used only when `a_bar` is
        traced or nonzero.

    Returns
    -------
    kappa_bins
        `(n_bins, npix)` tomographic convergence maps (with IA and baryons).
    delta_fg
        `(npix,)` projected foreground matter overdensity proxy (`z <= 0.8`).
    """
    shells = jnp.asarray(delta_shells)
    dtype = shells.dtype
    edges_mpc = jnp.asarray(chi_edges, dtype=jnp.float64)
    z_arr = jnp.asarray(z_grid, dtype=jnp.float64)
    nz = jnp.asarray(nz_bins, dtype=jnp.float64)
    if nz.ndim == 1:
        nz = nz[None, :]

    bg = nbody.background(cosmo)
    d_h = theory.C_KMS / 100.0 / jnp.asarray(cosmo.h, dtype=jnp.float64)

    chi_mid_mpc = 0.5 * (edges_mpc[:-1] + edges_mpc[1:])
    a_mid = bg.a_of_chi(chi_mid_mpc)
    z_eff = 1.0 / a_mid - 1.0
    e_mid = bg.at(bg.e, a_mid)
    d1_mid = bg.at(bg.d1, a_mid)

    chi_edges_dh = edges_mpc / d_h
    chi_mid_dh = chi_mid_mpc / d_h
    w_lens = jnp.diff(chi_edges_dh) * e_mid

    # Source distances on z_grid
    a_src = 1.0 / (1.0 + z_arr)
    chi_src_mpc = bg.at(bg.chi, a_src)
    chi_src_dh = chi_src_mpc / d_h
    dz = jnp.gradient(z_arr)
    nz_norm = nz / jnp.maximum(jnp.sum(nz * dz[None, :], axis=-1, keepdims=True), 1e-30)
    nz_weights = nz_norm * dz[None, :]

    w_born = lensing.born_source_weights(
        nz_weights,
        z_eff,
        w_lens,
        chi_mid_dh,
        e_mid,
        cosmo.omega_m,
        chi_sources=chi_src_dh,
        quadrature=True,
        chi_edges=chi_edges_dh,
    )

    # NLA intrinsic alignment weights per shell: C1(z_s) * int_{shell s} n_b(z) dz
    z_lo = 1.0 / bg.a_of_chi(edges_mpc[:-1]) - 1.0
    z_hi = 1.0 / bg.a_of_chi(edges_mpc[1:]) - 1.0
    in_shell = (z_arr[None, :] >= z_lo[:, None]) & (z_arr[None, :] < z_hi[:, None])
    # (n_bins, S) fraction of each bin's n(z) inside each shell
    shell_frac = jnp.einsum("bm,sm->bs", nz_weights, in_shell.astype(jnp.float64))
    a_ia_arr = jnp.asarray(a_ia, dtype=jnp.float64)
    eta_ia_arr = jnp.asarray(eta_ia, dtype=jnp.float64)
    c1_shell = (
        -a_ia_arr
        * ((1.0 + z_eff) / (1.0 + float(z_pivot))) ** eta_ia_arr
        * theory.C1_RHO_CRIT
        * jnp.asarray(cosmo.omega_m, dtype=jnp.float64)
        / jnp.maximum(d1_mid, 1e-6)
    )
    w_ia = shell_frac * c1_shell[None, :]

    w_tot = (w_born + w_ia).astype(dtype)
    kappa_bins = jnp.einsum("bs,sp->bp", w_tot, shells)

    # Foreground projected overdensity proxy (z <= 0.8), weighted by total n(z)
    nz_tot = jnp.mean(nz_weights, axis=0)
    fg_mask = (z_arr <= 0.8).astype(jnp.float64)
    fg_shell = jnp.einsum("m,sm->s", nz_tot * fg_mask, in_shell.astype(jnp.float64))
    fg_shell = fg_shell / jnp.maximum(jnp.sum(fg_shell), 1e-12)
    delta_fg = jnp.einsum("s,sp->p", fg_shell.astype(dtype), shells)

    # Optional harmonic baryonic feedback suppression per tomographic bin
    a_bar_arr = jnp.asarray(a_bar, dtype=jnp.float64)
    k_bar_arr = jnp.asarray(k_bar_hmpc, dtype=jnp.float64)
    bar_pow_arr = jnp.asarray(bar_power, dtype=jnp.float64)
    bar_reb_arr = jnp.asarray(bar_rebound, dtype=jnp.float64)
    k_reb_arr = jnp.asarray(k_rebound_hmpc, dtype=jnp.float64)
    apply_bar = (
        isinstance(a_bar, jax.core.Tracer)
        or isinstance(k_bar_hmpc, jax.core.Tracer)
        or isinstance(bar_rebound, jax.core.Tracer)
        or (float(a_bar) != 0.0)
        or (float(bar_rebound) != 0.0)
    )
    if apply_bar:
        npix = shells.shape[-1]
        nside_use = int(hp.npix2nside(npix)) if nside is None else int(nside)
        lmax_use = (2 * nside_use) if lmax is None else int(lmax)
        ell = jnp.arange(lmax_use + 1, dtype=jnp.float64)
        ell_idx = _alm_ell_indices(lmax_use)
        chi_bar_bins = jnp.sum(nz_weights * chi_src_mpc[None, :], axis=-1)  # Mpc
        k_bar_mpc = k_bar_arr * jnp.asarray(cosmo.h, dtype=jnp.float64)
        ell_bar_bins = jnp.maximum(k_bar_mpc * chi_bar_bins, 100.0)
        k_reb_mpc = k_reb_arr * jnp.asarray(cosmo.h, dtype=jnp.float64)
        ell_reb_bins = jnp.maximum(k_reb_mpc * chi_bar_bins, 200.0)
        use_reb = isinstance(bar_rebound, jax.core.Tracer) or (float(bar_rebound) != 0.0)

        out_bins = []
        for b in range(kappa_bins.shape[0]):
            x_pow = (ell / ell_bar_bins[b]) ** bar_pow_arr
            w_bar = jnp.exp(-0.5 * a_bar_arr * (x_pow / (1.0 + x_pow)))
            if use_reb:
                y_reb = (ell / ell_reb_bins[b]) ** 2.0
                w_bar = w_bar * (1.0 + 0.5 * bar_reb_arr * (y_reb / (1.0 + y_reb)))
            w_bar = w_bar.astype(dtype)
            alm_b = sht.map2alm(kappa_bins[b], lmax=lmax_use, spin=0, nthreads=nthreads)
            out_bins.append(
                sht.alm2map(alm_b * w_bar[ell_idx], nside=nside_use, lmax=lmax_use, spin=0, nthreads=nthreads)
            )
        kappa_bins = jnp.stack(out_bins, axis=0)

    return kappa_bins, delta_fg


def nbody_lens_overdensity(
    cosmo: theory.Cosmology,
    delta_shells: jax.Array,
    chi_edges: jax.Array | np.ndarray,
    z_grid: jax.Array | np.ndarray,
    nz_lens_bins: jax.Array | np.ndarray,
    *,
    b1: float | Sequence[float] | jax.Array = 1.0,
) -> jax.Array:
    """Project `narcissus.nbody` matter shells into tomographic lens overdensity maps.

    Composes `narcissus.nbody` lightcone shells `(S, npix)` with normalized lens
    redshift distributions `nz_lens_bins` `(n_lens, M)` and linear galaxy bias `b1`
    (scalar or per-bin array of shape `(n_lens,)`), returning `(n_lens, npix)`
    projected galaxy overdensity maps `delta_g`.
    """
    shells = jnp.asarray(delta_shells)
    dtype = shells.dtype
    edges_mpc = jnp.asarray(chi_edges, dtype=jnp.float64)
    z_arr = jnp.asarray(z_grid, dtype=jnp.float64)
    nz = jnp.asarray(nz_lens_bins, dtype=jnp.float64)
    if nz.ndim == 1:
        nz = nz[None, :]
    n_lens = nz.shape[0]

    bg = nbody.background(cosmo)
    z_lo = 1.0 / bg.a_of_chi(edges_mpc[:-1]) - 1.0
    z_hi = 1.0 / bg.a_of_chi(edges_mpc[1:]) - 1.0
    dz = jnp.gradient(z_arr)
    nz_norm = nz / jnp.maximum(jnp.sum(nz * dz[None, :], axis=-1, keepdims=True), 1e-30)
    nz_weights = nz_norm * dz[None, :]

    in_shell = (z_arr[None, :] >= z_lo[:, None]) & (z_arr[None, :] < z_hi[:, None])
    shell_frac = jnp.einsum("bm,sm->bs", nz_weights, in_shell.astype(jnp.float64))
    shell_frac = shell_frac / jnp.maximum(jnp.sum(shell_frac, axis=-1, keepdims=True), 1e-30)

    b1_arr = jnp.broadcast_to(jnp.asarray(b1, dtype=jnp.float64), (n_lens,))
    w_lens = (b1_arr[:, None] * shell_frac).astype(dtype)
    return jnp.einsum("bs,sp->bp", w_lens, shells)


def tomographic_3x2pt_spectra(
    kappa_maps: jax.Array,
    delta_g_maps: jax.Array,
    *,
    lmax: int,
    mask_lens: jax.Array,
    mask_src: jax.Array,
    ell_edges_gg: Sequence[int] = (30, 80, 160, 280, 450),
    ell_edges_gk: Sequence[int] = (30, 80, 160, 280, 450),
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Compute differentiable binned pseudo-`C_ell^{gg}` and `C_ell^{g kappa}` on survey masks.

    Parameters
    ----------
    kappa_maps
        `(n_src, npix)` tomographic weak-lensing convergence maps.
    delta_g_maps
        `(n_lens, npix)` tomographic lens galaxy overdensity maps.
    lmax
        Maximum spherical harmonic multipole.
    mask_lens, mask_src
        Binary or apodized HEALPix masks `(npix,)` for lenses and sources.
    ell_edges_gg, ell_edges_gk
        Bandpower bin edges for galaxy-galaxy and galaxy-lensing spectra.
    nthreads
        Thread count for `narcissus.sht`.

    Returns
    -------
    cl_gg : jax.Array
        Shape `(n_lens, n_ell_gg)` auto-clustering bandpowers per lens bin.
    cl_gk : jax.Array
        Shape `(n_lens, n_src, n_ell_gk)` galaxy-galaxy lensing cross bandpowers.
    """
    kaps = jnp.asarray(kappa_maps)
    dgs = jnp.asarray(delta_g_maps, dtype=kaps.dtype)
    dtype = kaps.dtype
    n_lens = dgs.shape[0]
    n_src = kaps.shape[0]

    ell_idx_arr, m_idx = hp.Alm.getlm(int(lmax))
    ell_idx_j = jnp.asarray(ell_idx_arr, dtype=jnp.int32)
    m_weight = jnp.asarray(np.where(m_idx == 0, 1.0, 2.0), dtype=dtype)
    ell_arr = jnp.arange(int(lmax) + 1, dtype=dtype)

    f_sky_gg = jnp.maximum(jnp.mean(mask_lens * mask_lens), 1e-6)
    f_sky_gk = jnp.maximum(jnp.mean(mask_lens * mask_src), 1e-6)
    edges_gg = [int(e) for e in ell_edges_gg]
    edges_gk = [int(e) for e in ell_edges_gk]

    alm_g = [
        sht.map2alm(dgs[i] * mask_lens, lmax=lmax, spin=0, nthreads=nthreads)
        for i in range(n_lens)
    ]
    alm_k = [
        sht.map2alm(kaps[a] * mask_src, lmax=lmax, spin=0, nthreads=nthreads)
        for a in range(n_src)
    ]

    gg_list = []
    for i in range(n_lens):
        pow_gg = (jnp.real(alm_g[i]) ** 2 + jnp.imag(alm_g[i]) ** 2) * m_weight
        cl_sum = jnp.zeros(int(lmax) + 1, dtype=dtype).at[ell_idx_j].add(pow_gg)
        cl_i = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky_gg)
        gg_list.append(
            jnp.stack([jnp.mean(cl_i[lo:hi]) for lo, hi in zip(edges_gg[:-1], edges_gg[1:])], axis=0)
        )

    gk_rows = []
    for i in range(n_lens):
        row = []
        for a in range(n_src):
            pow_gk = (
                jnp.real(alm_g[i]) * jnp.real(alm_k[a]) + jnp.imag(alm_g[i]) * jnp.imag(alm_k[a])
            ) * m_weight
            cl_sum = jnp.zeros(int(lmax) + 1, dtype=dtype).at[ell_idx_j].add(pow_gk)
            cl_ia = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky_gk)
            row.append(
                jnp.stack([jnp.mean(cl_ia[lo:hi]) for lo, hi in zip(edges_gk[:-1], edges_gk[1:])], axis=0)
            )
        gk_rows.append(jnp.stack(row, axis=0))

    return jnp.stack(gg_list, axis=0), jnp.stack(gk_rows, axis=0)


def compose_fullshape_3x2pt_beyond2pt_fisher(
    param_names: Sequence[str],
    fisher_blocks: dict[str, tuple[Sequence[str], np.ndarray]],
    prior_sigmas: dict[str, float] | None = None,
    *,
    bias_blocks: dict[str, tuple[Sequence[str], np.ndarray]] | None = None,
) -> dict[str, object]:
    """Combine independent or conditional Fisher blocks on a shared parameter space.

    Parameters
    ----------
    param_names
        Ordered sequence of active parameter names in the joint space.
    fisher_blocks
        Mapping `name -> (block_param_names, F_block)` where each `F_block` is
        a `(p_b, p_b)` Fisher matrix on `block_param_names` (subset of `param_names`).
    prior_sigmas
        Optional Gaussian prior standard deviations `{param_name: sigma}`.
    bias_blocks
        Optional mapping `shift_name -> (block_param_names, score_vector)` where
        `score_vector = J_block^T P_block delta_d_block` is the Fisher score shift.

    Returns
    -------
    dict
        Contains `params`, `fisher`, `param_cov`, `param_corr`, `sigmas`,
        `fom_s8_om` (when `S_8` and `Omega_m` are present), and `biases`.
    """
    names = list(param_names)
    idx_map = {p: i for i, p in enumerate(names)}
    n_p = len(names)
    f_tot = np.zeros((n_p, n_p), dtype=np.float64)

    for _, (b_names, f_b) in fisher_blocks.items():
        b_idx = [idx_map[p] for p in b_names if p in idx_map]
        b_loc = [j for j, p in enumerate(b_names) if p in idx_map]
        if not b_idx:
            continue
        sub = np.asarray(f_b, dtype=np.float64)[np.ix_(b_loc, b_loc)]
        f_tot[np.ix_(b_idx, b_idx)] += sub

    if prior_sigmas:
        for p, sig in prior_sigmas.items():
            if p in idx_map and np.isfinite(sig) and float(sig) > 0.0:
                f_tot[idx_map[p], idx_map[p]] += 1.0 / (float(sig) ** 2)

    p_cov = np.linalg.inv(f_tot)
    sigmas = {p: float(np.sqrt(max(p_cov[i, i], 0.0))) for i, p in enumerate(names)}
    diag_s = np.maximum(np.sqrt(np.maximum(np.diag(p_cov), 0.0)), 1e-30)
    corr = p_cov / np.outer(diag_s, diag_s)

    fom_s8_om = None
    if "S_8" in idx_map and "Omega_m" in idx_map:
        i0, i1 = idx_map["S_8"], idx_map["Omega_m"]
        c2 = p_cov[np.ix_([i0, i1], [i0, i1])]
        fom_s8_om = float(1.0 / math.sqrt(max(float(np.linalg.det(c2)), 1e-30)))

    biases: dict[str, dict[str, dict[str, float]]] = {}
    if bias_blocks:
        for sname, (b_names, score_b) in bias_blocks.items():
            score_full = np.zeros(n_p, dtype=np.float64)
            s_arr = np.asarray(score_b, dtype=np.float64)
            for j, p in enumerate(b_names):
                if p in idx_map:
                    score_full[idx_map[p]] += s_arr[j]
            dtheta = p_cov @ score_full
            biases[sname] = {
                "delta": {p: float(dtheta[i]) for i, p in enumerate(names)},
                "delta_over_sigma": {
                    p: float(dtheta[i] / max(sigmas[p], 1e-12)) for i, p in enumerate(names)
                },
            }

    return {
        "params": names,
        "fisher": f_tot.tolist(),
        "param_cov": p_cov.tolist(),
        "param_corr": corr.tolist(),
        "sigmas": sigmas,
        "fom_s8_om": fom_s8_om,
        "biases": biases,
    }


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TomographicBeyond2ptSummary:
    """JAX pytree holding tomographic 2pt + beyond-2pt summary statistics."""

    cl_binned: jax.Array  # (n_pairs, n_ell_bins) auto & cross 2pt
    peak_counts: jax.Array  # (n_bins, n_scales, n_peak_bins)
    pdf_bins: jax.Array  # (n_bins, n_scales, n_pdf_bins)
    moments: jax.Array  # (n_bins, n_scales, 4)
    st_s1: jax.Array  # (n_bins, n_st_scales)
    st_s2: jax.Array  # (n_bins, n_st_pairs)
    cross_moments: jax.Array  # (n_cross_pairs, n_scales, 2) -> <k_i^2 k_j>, <k_i k_j^2>
    cross_st_s1: jax.Array  # (n_cross_pairs, n_st_scales) -> <|W k_i| |W k_j|>

    def tree_flatten(self):
        children = (
            self.cl_binned,
            self.peak_counts,
            self.pdf_bins,
            self.moments,
            self.st_s1,
            self.st_s2,
            self.cross_moments,
            self.cross_st_s1,
        )
        return children, ()

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)

    def as_vector(self) -> jax.Array:
        return jnp.concatenate(
            [
                self.cl_binned.ravel(),
                self.peak_counts.ravel(),
                self.pdf_bins.ravel(),
                self.moments.ravel(),
                self.st_s1.ravel(),
                self.st_s2.ravel(),
                self.cross_moments.ravel(),
                self.cross_st_s1.ravel(),
            ]
        )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Beyond2ptSummary:
    """JAX pytree holding 2pt + beyond-2pt summary statistics for one convergence field."""

    cl_binned: jax.Array  # shape (n_ell_bins,)
    peak_counts: jax.Array  # shape (n_scales, n_peak_bins)
    pdf_bins: jax.Array  # shape (n_scales, n_pdf_bins)
    moments: jax.Array  # shape (n_scales, 4) -> (mean, var, skew, excess_kurt)
    st_s1: jax.Array  # shape (n_st_scales,)
    st_s2: jax.Array  # shape (n_st_pairs,)

    def tree_flatten(self):
        children = (
            self.cl_binned,
            self.peak_counts,
            self.pdf_bins,
            self.moments,
            self.st_s1,
            self.st_s2,
        )
        return children, ()

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)

    def as_vector(self) -> jax.Array:
        """Concatenate all summary statistics into a single 1D JAX vector."""
        return jnp.concatenate(
            [
                self.cl_binned.ravel(),
                self.peak_counts.ravel(),
                self.pdf_bins.ravel(),
                self.moments.ravel(),
                self.st_s1.ravel(),
                self.st_s2.ravel(),
            ]
        )


def _alm_ell_indices(lmax: int) -> np.ndarray:
    """Return the multipole `ell` for each packed `ducc0`/`healpy` alm entry."""
    ell, _ = hp.Alm.getlm(int(lmax))
    return ell.astype(np.int32)


def gaussian_beam(lmax: int, theta_arcmin: float) -> jax.Array:
    """Isotropic Gaussian harmonic smoothing kernel `exp(-0.5 * ell * (ell + 1) * sigma^2)`.

    Here `theta_arcmin` is the Gaussian smoothing radius `sigma` in arcminutes.
    """
    ell = jnp.arange(int(lmax) + 1, dtype=jnp.float64)
    sigma_rad = float(theta_arcmin) * ARCMIN_TO_RAD
    return jnp.exp(-0.5 * ell * (ell + 1.0) * (sigma_rad**2))


def aperture_mass_beam(
    lmax: int,
    theta_arcmin: float,
    *,
    ratio: float = 2.0,
) -> jax.Array:
    """Compensated Difference-of-Gaussians (DoG) aperture-mass filter in harmonic space.

    `W(ell; theta) = W_G(ell; theta) - W_G(ell; ratio * theta)`.
    Zero-mean (`W(0) = 0`), removing the mass-sheet degeneracy and map monopole.
    """
    return gaussian_beam(lmax, theta_arcmin) - gaussian_beam(lmax, float(ratio) * float(theta_arcmin))


def starlet_bandpass_beams(
    lmax: int,
    theta_scales_arcmin: Sequence[float],
) -> tuple[jax.Array, ...]:
    """Dyadic isotropic band-pass wavelet filters `W_G(theta_j) - W_G(2 * theta_j)`."""
    return tuple(aperture_mass_beam(lmax, float(th), ratio=2.0) for th in theta_scales_arcmin)


def smooth_healpix_map(
    field: jax.Array,
    *,
    nside: int,
    lmax: int,
    beam: jax.Array,
    nthreads: int = 1,
) -> jax.Array:
    """Apply an isotropic harmonic filter `beam[ell]` to a HEALPix map (differentiable)."""
    alm = sht.map2alm(field, lmax=lmax, spin=0, nthreads=nthreads)
    ell_idx = _alm_ell_indices(lmax)
    alm_f = alm * jnp.asarray(beam, dtype=field.dtype)[ell_idx]
    return sht.alm2map(alm_f, nside=nside, lmax=lmax, spin=0, nthreads=nthreads)


def shear_to_kappa_e(
    q_map: jax.Array,
    u_map: jax.Array,
    *,
    nside: int,
    lmax: int,
    nthreads: int = 1,
) -> jax.Array:
    """Differentiable spherical Kaiser-Squires E-mode convergence from spin-2 `(Q, U)` maps.

    Inverts `gamma_E(ell) = -sqrt((ell + 2)(ell - 1) / (ell(ell + 1))) * kappa(ell)`
    for `ell >= 2`, zeroing monopole and dipole (`ell < 2`). Matches `narcissus.lensing`.
    """
    qu = jnp.stack([q_map, u_map], axis=0)
    eb_alm = sht.map2alm(qu, lmax=lmax, spin=2, nthreads=nthreads)
    alm_e = eb_alm[0]
    ell = jnp.asarray(_alm_ell_indices(lmax), dtype=q_map.dtype)
    num = ell * (ell + 1.0)
    den = jnp.where(ell >= 2.0, (ell + 2.0) * (ell - 1.0), 1.0)
    inv_factor = jnp.where(ell >= 2.0, -jnp.sqrt(num / den), 0.0)
    kappa_alm = alm_e * inv_factor
    return sht.alm2map(kappa_alm, nside=nside, lmax=lmax, spin=0, nthreads=nthreads)


def pseudo_cl_binned(
    field: jax.Array,
    *,
    nside: int,
    lmax: int,
    ell_edges: Sequence[int],
    f_sky: float = 1.0,
    nthreads: int = 1,
) -> jax.Array:
    """Differentiable binned pseudo-`C_ell` power spectrum of a (masked) HEALPix map."""
    alm = sht.map2alm(field, lmax=lmax, spin=0, nthreads=nthreads)
    ell_idx, m_idx = hp.Alm.getlm(int(lmax))
    # Weight m=0 by 1 and m>0 by 2 for full-sky real-field alm sum
    m_weight = jnp.asarray(np.where(m_idx == 0, 1.0, 2.0), dtype=field.dtype)
    power = (jnp.real(alm) ** 2 + jnp.imag(alm) ** 2) * m_weight
    ell_jnp = jnp.asarray(ell_idx, dtype=jnp.int32)
    cl_sum = jnp.zeros(int(lmax) + 1, dtype=field.dtype).at[ell_jnp].add(power)
    ell_arr = jnp.arange(int(lmax) + 1, dtype=field.dtype)
    cl = cl_sum / ((2.0 * ell_arr + 1.0) * float(f_sky))

    edges = [int(e) for e in ell_edges]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        bins.append(jnp.mean(cl[lo:hi]))
    return jnp.stack(bins, axis=0)


def soft_histogram(
    values: jax.Array,
    bin_edges: jax.Array,
    *,
    weights: jax.Array | None = None,
    bandwidth: float = 0.15,
) -> jax.Array:
    """Differentiable soft-binned histogram using difference of logistic sigmoids.

    For each bin `[a_k, b_k]`, membership is
    `sigmoid((x - a_k) / h) - sigmoid((x - b_k) / h)`,
    which is C^infinity smooth, satisfies partition of unity across contiguous bins,
    and converges to `np.histogram` as `bandwidth -> 0`.
    """
    x = jnp.asarray(values).ravel()
    edges = jnp.asarray(bin_edges, dtype=x.dtype)
    h = jnp.asarray(bandwidth, dtype=x.dtype)
    # shape (n_samples, n_edges)
    cdf = jax.nn.sigmoid((x[:, None] - edges[None, :]) / h)
    # bin membership: shape (n_samples, n_bins)
    membership = cdf[:, :-1] - cdf[:, 1:]
    if weights is None:
        return jnp.sum(membership, axis=0)
    w = jnp.asarray(weights, dtype=x.dtype).ravel()
    return jnp.sum(membership * w[:, None], axis=0)


def healpix_interior_neighbors(
    nside: int,
    footprint_pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute interior HEALPix pixels and their 8 in-footprint neighbors.

    Restricts to pixels whose 8 HEALPix RING neighbors all exist (`>= 0`) and lie
    inside `footprint_pixels`, eliminating mask-boundary artefacts in peak counts.

    Returns
    -------
    interior_pixels : np.ndarray, shape (n_int,)
    neighbor_indices : np.ndarray, shape (n_int, 8)
    """
    nside_i = int(nside)
    npix = hp.nside2npix(nside_i)
    fp = np.asarray(footprint_pixels, dtype=np.int64)
    in_fp = np.zeros(npix, dtype=bool)
    in_fp[fp] = True

    nbrs = hp.get_all_neighbours(nside_i, fp)  # shape (8, n_fp)
    valid = (nbrs >= 0) & in_fp[np.where(nbrs >= 0, nbrs, 0)]
    interior_mask = np.all(valid, axis=0)

    interior_pixels = fp[interior_mask].astype(np.int32)
    neighbor_indices = nbrs[:, interior_mask].T.astype(np.int32)
    return interior_pixels, neighbor_indices


def soft_peak_weights(
    field: jax.Array,
    interior_pixels: jax.Array | np.ndarray,
    neighbor_indices: jax.Array | np.ndarray,
    *,
    temperature: float | jax.Array = 0.05,
) -> jax.Array:
    """Smooth differentiable local-maximum weight in `(0, 1)` for each interior pixel.

    `w_peak(p) = prod_{q in N_8(p)} sigmoid((field[p] - field[q]) / temperature)`.
    Approaches the exact 8-neighbor local-maximum indicator as `temperature -> 0`.
    """
    center = field[interior_pixels]  # (n_int,)
    nbr_vals = field[neighbor_indices]  # (n_int, 8)
    diff = (center[:, None] - nbr_vals) / jnp.asarray(temperature, dtype=field.dtype)
    return jnp.prod(jax.nn.sigmoid(diff), axis=1)


def hard_peak_counts(
    field: np.ndarray | jax.Array,
    interior_pixels: np.ndarray,
    neighbor_indices: np.ndarray,
    bin_edges: jax.Array | np.ndarray | Sequence[float],
    *,
    sigma_ref: float = 1.0,
) -> np.ndarray:
    """Exact non-differentiable 8-neighbor local-maximum histogram (validation oracle)."""
    f = np.asarray(field, dtype=np.float64)
    center = f[interior_pixels]
    nbr_max = np.max(f[neighbor_indices], axis=1)
    is_peak = center > nbr_max
    snr = center[is_peak] / float(sigma_ref)
    counts, _ = np.histogram(snr, bins=np.asarray(bin_edges, dtype=np.float64))
    return counts.astype(np.float64)


def soft_peak_counts(
    field: jax.Array,
    interior_pixels: jax.Array | np.ndarray,
    neighbor_indices: jax.Array | np.ndarray,
    bin_edges: jax.Array | Sequence[float],
    *,
    sigma_ref: float | jax.Array = 1.0,
    temperature: float = 0.05,
    bandwidth: float = 0.15,
) -> jax.Array:
    """Differentiable peak-height distribution on a masked HEALPix map.

    Parameters
    ----------
    field : jax.Array, shape (npix,)
        Smoothed convergence or aperture-mass map.
    interior_pixels : array, shape (n_int,)
        Interior footprint pixels from `healpix_interior_neighbors`.
    neighbor_indices : array, shape (n_int, 8)
        8-neighbor HEALPix indices for each interior pixel.
    bin_edges : array, shape (n_bins + 1,)
        SNR bin edges in units of `sigma_ref`.
    sigma_ref : float
        Fixed fiducial field standard deviation used to normalize `SNR = field / sigma_ref`.
    temperature : float
        Soft local-maximum temperature in SNR units (scaled by `sigma_ref`).
    bandwidth : float
        Soft-histogram sigmoid width in SNR units.
    """
    sig = jnp.asarray(sigma_ref, dtype=field.dtype)
    w_peak = soft_peak_weights(
        field,
        interior_pixels,
        neighbor_indices,
        temperature=jnp.asarray(temperature, dtype=field.dtype) * sig,
    )
    snr = field[interior_pixels] / sig
    return soft_histogram(
        snr,
        jnp.asarray(bin_edges, dtype=field.dtype),
        weights=w_peak,
        bandwidth=bandwidth,
    )


def one_point_moments(
    field: jax.Array,
    pixels: jax.Array | np.ndarray,
    *,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Differentiable `(mean, variance, skewness, excess_kurtosis)` on masked pixels."""
    x = field[pixels]
    if weights is None:
        mu = jnp.mean(x)
        dx = x - mu
        m2 = jnp.mean(dx**2)
        m3 = jnp.mean(dx**3)
        m4 = jnp.mean(dx**4)
    else:
        w = jnp.asarray(weights, dtype=x.dtype)
        w_sum = jnp.maximum(jnp.sum(w), 1e-30)
        mu = jnp.sum(w * x) / w_sum
        dx = x - mu
        m2 = jnp.sum(w * dx**2) / w_sum
        m3 = jnp.sum(w * dx**3) / w_sum
        m4 = jnp.sum(w * dx**4) / w_sum
    m2_safe = jnp.maximum(m2, 1e-30)
    skew = m3 / (m2_safe**1.5)
    ex_kurt = m4 / (m2_safe**2) - 3.0
    return jnp.stack([mu, m2, skew, ex_kurt], axis=0)


def one_point_pdf(
    field: jax.Array,
    pixels: jax.Array | np.ndarray,
    bin_edges: jax.Array | Sequence[float],
    *,
    sigma_ref: float | jax.Array = 1.0,
    weights: jax.Array | None = None,
    bandwidth: float = 0.15,
    density: bool = True,
) -> jax.Array:
    """Differentiable soft-binned 1-pt convergence PDF on masked pixels."""
    sig = jnp.asarray(sigma_ref, dtype=field.dtype)
    snr = field[pixels] / sig
    edges = jnp.asarray(bin_edges, dtype=field.dtype)
    hist = soft_histogram(snr, edges, weights=weights, bandwidth=bandwidth)
    if not density:
        return hist
    widths = edges[1:] - edges[:-1]
    total = jnp.sum(weights) if weights is not None else jnp.asarray(snr.size, dtype=field.dtype)
    return hist / (jnp.maximum(total, 1e-30) * widths)


def _smooth_abs(x: jax.Array, eps: jax.Array) -> jax.Array:
    """C^infinity smooth modulus `sqrt(x^2 + eps^2) - eps` (differentiable at 0)."""
    return jnp.sqrt(x * x + eps * eps) - eps


def soft_wavelet_l1_norm(
    field: jax.Array,
    pixels: jax.Array | np.ndarray,
    bin_edges: jax.Array | np.ndarray | Sequence[float],
    *,
    sigma_ref: float | jax.Array = 1.0,
    bandwidth: float = 0.15,
    eps_rel: float = 1e-3,
) -> jax.Array:
    """Differentiable multi-scale wavelet L1-norm binned by SNR on masked HEALPix pixels.

    Computes `(1 / N_pix) * sum_{p in pixels} |u_p|_eps * w_k(u_p)` for `u_p = field[p] / sigma_ref`
    across SNR bins `bin_edges` (Ajani et al. 2021), capturing both underdense void (`u < 0`)
    and overdense halo-core (`u > 0`) baryonic mass redistribution across every interior pixel.
    """
    sig = jnp.asarray(sigma_ref, dtype=field.dtype)
    snr = field[pixels] / jnp.maximum(sig, 1e-30)
    eps = jnp.asarray(eps_rel, dtype=field.dtype)
    weights = _smooth_abs(snr, eps)
    hist = soft_histogram(
        snr,
        jnp.asarray(bin_edges, dtype=field.dtype),
        weights=weights,
        bandwidth=bandwidth,
    )
    return hist / jnp.maximum(jnp.asarray(snr.size, dtype=field.dtype), 1.0)


def _scattering_from_wavelet_maps(
    wavelet_maps: Sequence[jax.Array],
    *,
    beams: Sequence[jax.Array],
    nside: int,
    lmax: int,
    interior_pixels: jax.Array | np.ndarray,
    mask: jax.Array | None,
    eps: jax.Array,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    n_scales = len(wavelet_maps)
    ell_idx = _alm_ell_indices(lmax)
    mod_maps = [_smooth_abs(w_map, eps) for w_map in wavelet_maps]
    s1 = jnp.stack([jnp.mean(m[interior_pixels]) for m in mod_maps], axis=0)

    s2_list = []
    for j1 in range(n_scales - 1):
        m1 = mod_maps[j1]
        mu1 = jnp.mean(m1[interior_pixels])
        centered = m1 - mu1
        if mask is not None:
            centered = centered * mask
        alm1 = sht.map2alm(centered, lmax=lmax, spin=0, nthreads=nthreads)
        for j2 in range(j1 + 1, n_scales):
            b_j2 = jnp.asarray(beams[j2], dtype=m1.dtype)[ell_idx]
            w12 = sht.alm2map(alm1 * b_j2, nside=nside, lmax=lmax, spin=0, nthreads=nthreads)
            s2_list.append(jnp.mean(_smooth_abs(w12, eps)[interior_pixels]))

    s2 = jnp.stack(s2_list, axis=0) if s2_list else jnp.zeros((0,), dtype=s1.dtype)
    return s1, s2


def spherical_scattering_transform(
    field: jax.Array,
    *,
    nside: int,
    lmax: int,
    theta_scales_arcmin: Sequence[float],
    interior_pixels: jax.Array | np.ndarray,
    mask: jax.Array | None = None,
    eps_rel: float = 1e-3,
    nthreads: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable spherical wavelet scattering transform `(S_1, S_2)` on HEALPix.

    Uses dyadic compensated DoG wavelets `psi_j(ell)` at scales `theta_scales_arcmin`:
    - `I_j = field * psi_j`
    - `S_1(j) = mean_{p in interior} |I_j(p)|_eps`
    - `S_2(j_1, j_2) = mean_{p in interior} | ((|I_{j_1}|_eps - mu_{j_1}) * mask) * psi_{j_2} |_eps`
      for all scale pairs `0 <= j_1 < j_2 < J`.

    Subtracting the footprint mean `mu_{j_1}` before the second wavelet convolution
    prevents the survey mask step from dominating `S_2`.
    """
    beams = starlet_bandpass_beams(lmax, theta_scales_arcmin)
    ell_idx = _alm_ell_indices(lmax)
    alm0 = sht.map2alm(field, lmax=lmax, spin=0, nthreads=nthreads)
    f_std = jnp.sqrt(jnp.var(field[interior_pixels]) + 1e-24)
    eps = jnp.asarray(eps_rel, dtype=field.dtype) * f_std
    w_maps = [
        sht.alm2map(
            alm0 * jnp.asarray(b, dtype=field.dtype)[ell_idx],
            nside=nside,
            lmax=lmax,
            spin=0,
            nthreads=nthreads,
        )
        for b in beams
    ]
    return _scattering_from_wavelet_maps(
        w_maps,
        beams=beams,
        nside=nside,
        lmax=lmax,
        interior_pixels=interior_pixels,
        mask=mask,
        eps=eps,
        nthreads=nthreads,
    )


def flat_sky_morlet_bank(
    ny: int,
    nx: int,
    *,
    n_scales: int = 4,
    n_orientations: int = 4,
    xi0: float = 0.75 * math.pi,
    sigma0: float = 0.8,
) -> jax.Array:
    """Build a 2D Fourier-space oriented Morlet wavelet bank, shape `(J, L, ny, nx)`."""
    ky = 2.0 * math.pi * jnp.fft.fftfreq(int(ny))
    kx = 2.0 * math.pi * jnp.fft.fftfreq(int(nx))
    ky_grid, kx_grid = jnp.meshgrid(ky, kx, indexing="ij")

    bank = []
    for j in range(int(n_scales)):
        scale = 2.0**j
        sig = float(sigma0) * scale
        xi = float(xi0) / scale
        orient_list = []
        for l_idx in range(int(n_orientations)):
            theta = math.pi * l_idx / int(n_orientations)
            k_par = kx_grid * math.cos(theta) + ky_grid * math.sin(theta)
            k_perp = -kx_grid * math.sin(theta) + ky_grid * math.cos(theta)
            # Zero-mean Morlet wavelet in Fourier space
            g_shift = jnp.exp(-0.5 * sig * sig * ((k_par - xi) ** 2 + k_perp**2))
            g_zero = jnp.exp(-0.5 * sig * sig * (k_par**2 + k_perp**2))
            beta = jnp.exp(-0.5 * (sig * xi) ** 2)
            psi_hat = g_shift - beta * g_zero
            orient_list.append(psi_hat)
        bank.append(jnp.stack(orient_list, axis=0))
    return jnp.stack(bank, axis=0)


def flat_sky_scattering_transform(
    field_2d: jax.Array,
    *,
    n_scales: int = 4,
    n_orientations: int = 4,
    eps_rel: float = 1e-3,
    wavelet_bank: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable 2D flat-sky oriented Morlet scattering transform `(S_1, S_2)`.

    Returns rotation-averaged first-order `S_1(j)` of shape `(n_scales,)` and
    second-order `S_2(j_1, j_2)` of shape `(n_scales * (n_scales - 1) // 2,)`
    for `0 <= j_1 < j_2 < n_scales`.
    """
    f = jnp.asarray(field_2d)
    ny, nx = f.shape
    if wavelet_bank is None:
        wavelet_bank = flat_sky_morlet_bank(
            ny, nx, n_scales=n_scales, n_orientations=n_orientations
        ).astype(f.dtype)
    j_max, l_max = wavelet_bank.shape[:2]

    f_std = jnp.sqrt(jnp.var(f) + 1e-24)
    eps = jnp.asarray(eps_rel, dtype=f.dtype) * f_std

    f_hat = jnp.fft.fft2(f)
    # First-order wavelet modulus maps: shape (J, L, ny, nx)
    u1_complex = jnp.fft.ifft2(f_hat[None, None, :, :] * wavelet_bank)
    u1_mod = jnp.sqrt(jnp.real(u1_complex) ** 2 + jnp.imag(u1_complex) ** 2 + eps * eps) - eps
    s1 = jnp.mean(u1_mod, axis=(1, 2, 3))

    s2_list = []
    for j1 in range(j_max - 1):
        u1_hat = jnp.fft.fft2(u1_mod[j1])  # (L, ny, nx)
        for j2 in range(j1 + 1, j_max):
            # Pair every orientation l1 with every l2 and rotation-average
            u2_complex = jnp.fft.ifft2(
                u1_hat[:, None, :, :] * wavelet_bank[j2][None, :, :, :]
            )
            u2_mod = (
                jnp.sqrt(jnp.real(u2_complex) ** 2 + jnp.imag(u2_complex) ** 2 + eps * eps) - eps
            )
            s2_list.append(jnp.mean(u2_mod))

    s2 = jnp.stack(s2_list, axis=0) if s2_list else jnp.zeros((0,), dtype=f.dtype)
    return s1, s2


def beyond2pt_summary(
    kappa_map: jax.Array,
    *,
    nside: int,
    lmax: int,
    interior_pixels: jax.Array | np.ndarray,
    neighbor_indices: jax.Array | np.ndarray,
    mask: jax.Array,
    theta_scales_arcmin: Sequence[float] = (2.0, 4.0, 8.0, 16.0),
    ell_edges: Sequence[int] = (30, 60, 110, 180, 280, 420, 620, 900, 1300, 1800),
    peak_bin_edges: Sequence[float] = (-2.0, -1.0, 0.0, 0.75, 1.5, 2.25, 3.0, 4.0, 6.0),
    pdf_bin_edges: Sequence[float] = (-3.5, -2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5, 3.5, 5.0),
    sigma_refs: Sequence[float] | None = None,
    filter_type: str = "map",
    temperature: float = 0.08,
    bandwidth: float = 0.15,
    nthreads: int = 1,
) -> Beyond2ptSummary:
    """Compute full differentiable 2pt + peaks + 1-pt PDF + moments + scattering summary.

    Applies `mask` to `kappa_map` before harmonic transforms so the entire summary is
    a clean, end-to-end differentiable function of the convergence field on the exact
    survey footprint. Pass fixed `sigma_refs` (rather than `None`) when matching
    `jax.grad` against finite differences, since `sigma_refs=None` stops gradients
    through the adaptive per-scale normalization.
    """
    masked_kappa = kappa_map * mask
    alm0 = sht.map2alm(masked_kappa, lmax=lmax, spin=0, nthreads=nthreads)
    ell_idx = _alm_ell_indices(lmax)
    f_sky = jnp.maximum(jnp.mean(mask), 1e-6)
    ell_idx_arr, m_idx = hp.Alm.getlm(int(lmax))
    m_weight = jnp.asarray(np.where(m_idx == 0, 1.0, 2.0), dtype=kappa_map.dtype)
    power = (jnp.real(alm0) ** 2 + jnp.imag(alm0) ** 2) * m_weight
    cl_sum = jnp.zeros(int(lmax) + 1, dtype=kappa_map.dtype).at[
        jnp.asarray(ell_idx_arr, dtype=jnp.int32)
    ].add(power)
    ell_arr = jnp.arange(int(lmax) + 1, dtype=kappa_map.dtype)
    cl = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky)
    edges_i = [int(e) for e in ell_edges]
    cl_b = jnp.stack([jnp.mean(cl[lo:hi]) for lo, hi in zip(edges_i[:-1], edges_i[1:])], axis=0)

    peak_list = []
    pdf_list = []
    mom_list = []
    sm_maps = []
    beams_used = []
    for i, th in enumerate(theta_scales_arcmin):
        if filter_type == "map":
            beam = aperture_mass_beam(lmax, float(th), ratio=2.0)
        elif filter_type == "gaussian":
            beam = gaussian_beam(lmax, float(th))
        else:
            raise ValueError(f"Unknown filter_type {filter_type!r}; expected 'map' or 'gaussian'.")
        beams_used.append(beam)
        b_j = jnp.asarray(beam, dtype=kappa_map.dtype)[ell_idx]
        sm_map = sht.alm2map(alm0 * b_j, nside=nside, lmax=lmax, spin=0, nthreads=nthreads)
        sm_maps.append(sm_map)

        if sigma_refs is None:
            sig_ref = jax.lax.stop_gradient(jnp.maximum(jnp.std(sm_map[interior_pixels]), 1e-12))
        else:
            sig_ref = jnp.asarray(sigma_refs[i], dtype=kappa_map.dtype)

        peak_list.append(
            soft_peak_counts(
                sm_map,
                interior_pixels,
                neighbor_indices,
                peak_bin_edges,
                sigma_ref=sig_ref,
                temperature=temperature,
                bandwidth=bandwidth,
            )
        )
        pdf_list.append(
            one_point_pdf(
                sm_map,
                interior_pixels,
                pdf_bin_edges,
                sigma_ref=sig_ref,
                bandwidth=bandwidth,
                density=True,
            )
        )
        mom_list.append(one_point_moments(sm_map, interior_pixels))

    if filter_type == "map":
        f_std = jnp.sqrt(jnp.var(masked_kappa[interior_pixels]) + 1e-24)
        eps = jnp.asarray(1e-3, dtype=kappa_map.dtype) * f_std
        s1, s2 = _scattering_from_wavelet_maps(
            sm_maps,
            beams=beams_used,
            nside=nside,
            lmax=lmax,
            interior_pixels=interior_pixels,
            mask=mask,
            eps=eps,
            nthreads=nthreads,
        )
    else:
        s1, s2 = spherical_scattering_transform(
            masked_kappa,
            nside=nside,
            lmax=lmax,
            theta_scales_arcmin=theta_scales_arcmin,
            interior_pixels=interior_pixels,
            mask=mask,
            nthreads=nthreads,
        )

    return Beyond2ptSummary(
        cl_binned=cl_b,
        peak_counts=jnp.stack(peak_list, axis=0),
        pdf_bins=jnp.stack(pdf_list, axis=0),
        moments=jnp.stack(mom_list, axis=0),
        st_s1=s1,
        st_s2=s2,
    )


def tomographic_beyond2pt_summary(
    kappa_maps: jax.Array,
    *,
    nside: int,
    lmax: int,
    interior_pixels: jax.Array | np.ndarray,
    neighbor_indices: jax.Array | np.ndarray,
    mask: jax.Array,
    theta_scales_arcmin: Sequence[float] = (4.0, 8.0, 16.0),
    ell_edges: Sequence[int] = (30, 80, 160, 280, 450, 700, 1000),
    peak_bin_edges: Sequence[float] = (-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 5.5),
    pdf_bin_edges: Sequence[float] = (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 5.0),
    sigma_refs: jax.Array | np.ndarray | Sequence[Sequence[float]] | None = None,
    filter_type: str = "map",
    temperature: float = 0.08,
    bandwidth: float = 0.18,
    nthreads: int = 1,
) -> TomographicBeyond2ptSummary:
    """Compute differentiable tomographic 2pt + auto & cross-bin beyond-2pt summary.

    Computes all `n_bins * (n_bins + 1) / 2` auto- and cross-bin pseudo-C_ell
    bandpowers, per-bin multi-scale aperture-mass peak counts, 1-pt PDFs,
    central moments, and spherical wavelet scattering transforms `(S_1, S_2)`,
    plus cross-bin third-order moments (`<k_i^2 k_j>`, `<k_i k_j^2>`) and
    cross-bin wavelet modulus correlations (`<|W_s k_i| |W_s k_j|>`) for every
    pair `0 <= i < j < n_bins`.
    """
    kaps = jnp.asarray(kappa_maps)
    if kaps.ndim != 2:
        raise ValueError(f"Expected kappa_maps shape (n_bins, npix), got {kaps.shape}.")
    n_bins = kaps.shape[0]
    dtype = kaps.dtype

    ell_idx_arr, m_idx = hp.Alm.getlm(int(lmax))
    ell_idx_j = jnp.asarray(ell_idx_arr, dtype=jnp.int32)
    m_weight = jnp.asarray(np.where(m_idx == 0, 1.0, 2.0), dtype=dtype)
    ell_arr = jnp.arange(int(lmax) + 1, dtype=dtype)
    f_sky = jnp.maximum(jnp.mean(mask), 1e-6)
    edges_i = [int(e) for e in ell_edges]

    beams_used = []
    for th in theta_scales_arcmin:
        if filter_type == "map":
            beams_used.append(aperture_mass_beam(lmax, float(th), ratio=2.0))
        elif filter_type == "gaussian":
            beams_used.append(gaussian_beam(lmax, float(th)))
        else:
            raise ValueError(f"Unknown filter_type {filter_type!r}; expected 'map' or 'gaussian'.")

    alms = []
    sm_maps_all: list[list[jax.Array]] = []
    sig_refs_all: list[list[jax.Array]] = []
    eps_all: list[jax.Array] = []
    peak_bins_list = []
    pdf_bins_list = []
    mom_bins_list = []
    s1_bins_list = []
    s2_bins_list = []

    for b in range(n_bins):
        mk = kaps[b] * mask
        alm_b = sht.map2alm(mk, lmax=lmax, spin=0, nthreads=nthreads)
        alms.append(alm_b)

        sm_b = []
        sig_b = []
        pk_b = []
        pd_b = []
        mm_b = []
        for s_idx, beam in enumerate(beams_used):
            b_j = jnp.asarray(beam, dtype=dtype)[ell_idx_arr]
            sm = sht.alm2map(alm_b * b_j, nside=nside, lmax=lmax, spin=0, nthreads=nthreads)
            sm_b.append(sm)
            if sigma_refs is None:
                sig_ref = jax.lax.stop_gradient(jnp.maximum(jnp.std(sm[interior_pixels]), 1e-12))
            else:
                sig_ref = jnp.asarray(sigma_refs[b][s_idx], dtype=dtype)
            sig_b.append(sig_ref)

            pk_b.append(
                soft_peak_counts(
                    sm,
                    interior_pixels,
                    neighbor_indices,
                    peak_bin_edges,
                    sigma_ref=sig_ref,
                    temperature=temperature,
                    bandwidth=bandwidth,
                )
            )
            pd_b.append(
                one_point_pdf(
                    sm,
                    interior_pixels,
                    pdf_bin_edges,
                    sigma_ref=sig_ref,
                    bandwidth=bandwidth,
                    density=True,
                )
            )
            mm_b.append(one_point_moments(sm, interior_pixels))

        sm_maps_all.append(sm_b)
        sig_refs_all.append(sig_b)
        peak_bins_list.append(jnp.stack(pk_b, axis=0))
        pdf_bins_list.append(jnp.stack(pd_b, axis=0))
        mom_bins_list.append(jnp.stack(mm_b, axis=0))

        f_std = jnp.sqrt(jnp.var(mk[interior_pixels]) + 1e-24)
        eps_b = jnp.asarray(1e-3, dtype=dtype) * f_std
        eps_all.append(eps_b)
        if filter_type == "map":
            s1_b, s2_b = _scattering_from_wavelet_maps(
                sm_b,
                beams=beams_used,
                nside=nside,
                lmax=lmax,
                interior_pixels=interior_pixels,
                mask=mask,
                eps=eps_b,
                nthreads=nthreads,
            )
        else:
            s1_b, s2_b = spherical_scattering_transform(
                mk,
                nside=nside,
                lmax=lmax,
                theta_scales_arcmin=theta_scales_arcmin,
                interior_pixels=interior_pixels,
                mask=mask,
                nthreads=nthreads,
            )
        s1_bins_list.append(s1_b)
        s2_bins_list.append(s2_b)

    # All auto + cross pseudo-C_ell^{ij} (0 <= i <= j < n_bins)
    cl_pairs = []
    for i in range(n_bins):
        for j in range(i, n_bins):
            cross_pow = (
                jnp.real(alms[i]) * jnp.real(alms[j]) + jnp.imag(alms[i]) * jnp.imag(alms[j])
            ) * m_weight
            cl_sum = jnp.zeros(int(lmax) + 1, dtype=dtype).at[ell_idx_j].add(cross_pow)
            cl_ij = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky)
            cl_b = jnp.stack(
                [jnp.mean(cl_ij[lo:hi]) for lo, hi in zip(edges_i[:-1], edges_i[1:])], axis=0
            )
            cl_pairs.append(cl_b)

    # Cross-bin non-Gaussian 3rd moments and cross-bin wavelet modulus correlations (i < j)
    cross_mom_list = []
    cross_st_list = []
    for i in range(n_bins):
        for j in range(i + 1, n_bins):
            cm_scales = []
            cs_scales = []
            for s_idx in range(len(beams_used)):
                xi = sm_maps_all[i][s_idx][interior_pixels]
                xj = sm_maps_all[j][s_idx][interior_pixels]
                zi = (xi - jnp.mean(xi)) / sig_refs_all[i][s_idx]
                zj = (xj - jnp.mean(xj)) / sig_refs_all[j][s_idx]
                m_iij = jnp.mean(zi * zi * zj)
                m_ijj = jnp.mean(zi * zj * zj)
                cm_scales.append(jnp.stack([m_iij, m_ijj], axis=0))

                ai = _smooth_abs(xi, eps_all[i])
                aj = _smooth_abs(xj, eps_all[j])
                cs_scales.append(jnp.mean(ai * aj))
            cross_mom_list.append(jnp.stack(cm_scales, axis=0))
            cross_st_list.append(jnp.stack(cs_scales, axis=0))

    n_scales = len(beams_used)
    if cross_mom_list:
        cross_moments = jnp.stack(cross_mom_list, axis=0)
        cross_st_s1 = jnp.stack(cross_st_list, axis=0)
    else:
        cross_moments = jnp.zeros((0, n_scales, 2), dtype=dtype)
        cross_st_s1 = jnp.zeros((0, n_scales), dtype=dtype)

    return TomographicBeyond2ptSummary(
        cl_binned=jnp.stack(cl_pairs, axis=0),
        peak_counts=jnp.stack(peak_bins_list, axis=0),
        pdf_bins=jnp.stack(pdf_bins_list, axis=0),
        moments=jnp.stack(mom_bins_list, axis=0),
        st_s1=jnp.stack(s1_bins_list, axis=0),
        st_s2=jnp.stack(s2_bins_list, axis=0),
        cross_moments=cross_moments,
        cross_st_s1=cross_st_s1,
    )
