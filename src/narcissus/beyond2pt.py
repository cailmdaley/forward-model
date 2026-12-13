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

from narcissus import sht

ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)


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
    bin_edges: np.ndarray | Sequence[float],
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
