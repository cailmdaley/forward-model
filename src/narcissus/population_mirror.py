"""End-to-end differentiable bridge from `narcissus.population` to UNIONS 3x2pt & 3D full-shape.

Composes `narcissus.population` (UNIONS DR6-tuned multi-band `u,g,r,i,z` galaxies,
Pickles main-sequence stars, and quasars), `narcissus.galaxies`, `narcissus.wsys`,
`narcissus.spectra`, and `narcissus.fullshape` into a pure-JAX forward-model mirror:

- Differentiable multi-band Bayesian template photo-z (`differentiable_photoz`)
  producing smooth `(z_phot, sigma_z, odds)` directly from `SedTables`.
- Exact JAX-differentiable magnification response `alpha_mag(z)` through
  `population.observe()` + `frostz`-like multi-band selection, separating flux
  magnification, photo-z quality-cut SNR response, and size-magnification / GAaP
  aperture coupling.
- Real UNIONS spatial survey-property injection (`spatial_noise_from_unions_sp`)
  mapping multi-band depth, seeing, and dust maps into per-object `NoiseModel`
  and extinction arrays.
- Strictly mock-based propagation of size-split blue/red intrinsic alignments and
  unrejected Pickles-star contamination into UNIONS 3x2pt and joint 3x2pt + 3D
  `narcissus.fullshape` `P_ell(k)` Fisher forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import spectra
from narcissus.galaxies import population as pop
from narcissus.cosmology.theory import Cosmology, nonlinear_matter_power

__all__ = [
    "UNIONS_BANDS",
    "FROSTZ_BIN_EDGES_5",
    "UNIONS_EXTINCTION_R",
    "unions_default_noise",
    "flux_to_ab_mag",
    "PhotoZEstimate",
    "build_sed_mixture_grid",
    "differentiable_photoz",
    "FrostzSelectionParams",
    "soft_frostz_selection",
    "hard_frostz_selection",
    "MagnificationResponse",
    "differentiable_magnification_alpha",
    "fd_magnification_alpha",
    "naive_number_count_slope",
    "spatial_noise_from_unions_sp",
    "PopulationSplitSummary",
    "summarize_population_splits_and_stars",
    "FisherBiasResult",
    "linear_fisher_bias",
]

UNIONS_BANDS: tuple[str, ...] = (
    "cfht_megacam-u",
    "hsc2017-g",
    "cfht_megacam-r",
    "panstarrs-i",
    "hsc2017-z",
)
"""Canonical 5-band UNIONS DR6 filter sequence `(u, g, r, i, z)`."""

FROSTZ_BIN_EDGES_5: tuple[float, ...] = (0.20, 0.33, 0.46, 0.59, 0.72, 0.85)
"""Five tomographic lens redshift bin edges used in UNIONS `frostz` 3x2pt."""

# Standard Schlafly & Finkbeiner (2011) R_V = 3.1 extinction coefficients A_b / E(B-V)
UNIONS_EXTINCTION_R: np.ndarray = np.array([4.239, 3.303, 2.285, 1.698, 1.263], dtype=np.float64)


def unions_default_noise(*, depth_scatter: float = 0.0) -> pop.NoiseModel:
    """UNIONS DR6-tuned `NoiseModel` matching `docs/tools/population.md`.

    Parameters
    ----------
    depth_scatter
        Log-normal depth scatter per band. Set to `0.0` when injecting explicit
        spatial depth maps, or `0.2` for the unclustered footprint-averaged model.
    """
    return pop.NoiseModel(
        sky_noise=jnp.array([0.044, 0.016, 0.023, 0.054, 0.058], dtype=jnp.float64),
        aperture=jnp.array([2.1, 11.4, 1e3, 1e3, 1.9], dtype=jnp.float64),
        poisson_scale=jnp.zeros(5, dtype=jnp.float64),
        depth_scatter=jnp.full(5, depth_scatter, dtype=jnp.float64),
        psf_hlr=jnp.asarray(0.34, dtype=jnp.float64),
        psf_scatter=jnp.asarray(0.046 if depth_scatter > 0.0 else 0.0, dtype=jnp.float64),
        radius_scale=jnp.asarray(1.0, dtype=jnp.float64),
        radius_noise=jnp.asarray(0.0, dtype=jnp.float64),
    )


def flux_to_ab_mag(flux: jax.Array, *, floor: float = 1e-6) -> jax.Array:
    """Smooth AB magnitude ``22.5 - 2.5 log10(max(flux, floor))`` from nanomaggies."""
    safe = jnp.maximum(flux, floor)
    return 22.5 - 2.5 * jnp.log10(safe)


# ---------------------------------------------------------------------------
# Differentiable multi-band template photo-z
# ---------------------------------------------------------------------------


class PhotoZEstimate(NamedTuple):
    """Differentiable Bayesian template photo-z summary for ``N`` objects."""

    z_phot: jax.Array  # (N,) posterior mean redshift
    sigma_z: jax.Array  # (N,) posterior standard deviation
    odds: jax.Array  # (N,) posterior mass within +/- 0.06*(1 + z_phot)
    p_z: jax.Array  # (N, Z_g) normalized posterior on z_grid


def build_sed_mixture_grid(
    tables: pop.SedTables,
    z_grid: np.ndarray | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Build a bank of 9 physically spanning SED mixtures on ``z_grid`` from ``SedTables``.

    Mixtures span the 5 Blanton & Roweis (2007) templates in `tables.galaxy`
    (from quiescent elliptical to starburst) so single-template ML amplitude
    marginalization reproduces continuous Dirichlet SED mixtures cleanly.

    Returns
    -------
    z_grid_jnp
        Shape ``(Z_g,)``.
    templates
        Band fluxes on ``z_grid``, shape ``(K, Z_g, B)`` with ``K = 9``.
    """
    if z_grid is None:
        z_grid_np = np.linspace(0.04, 1.50, 74, dtype=np.float64)
    else:
        z_grid_np = np.asarray(z_grid, dtype=np.float64)

    # 9 normalized mixtures across the 5 kcorrect templates (0=oldest/reddest .. 4=bluest)
    weights = np.array(
        [
            [0.85, 0.10, 0.05, 0.00, 0.00],
            [0.60, 0.25, 0.10, 0.05, 0.00],
            [0.35, 0.35, 0.20, 0.10, 0.00],
            [0.15, 0.40, 0.25, 0.15, 0.05],
            [0.05, 0.25, 0.35, 0.25, 0.10],
            [0.00, 0.15, 0.30, 0.35, 0.20],
            [0.00, 0.05, 0.20, 0.45, 0.30],
            [0.00, 0.00, 0.10, 0.40, 0.50],
            [0.00, 0.00, 0.05, 0.20, 0.75],
        ],
        dtype=np.float64,
    )
    # tables.galaxy has shape (T=5, Z_tab, B)
    z_tab = np.asarray(tables.z, dtype=np.float64)
    gal_tab = np.asarray(tables.galaxy, dtype=np.float64)
    n_t, _, n_b = gal_tab.shape
    gal_interp = np.empty((n_t, z_grid_np.size, n_b), dtype=np.float64)
    for t in range(n_t):
        for b in range(n_b):
            gal_interp[t, :, b] = np.interp(z_grid_np, z_tab, gal_tab[t, :, b])

    mix = np.einsum("kt,tzb->kzb", weights, gal_interp)
    # Normalize each (k, z) template to unit RMS across bands for numerical conditioning
    norm = np.sqrt(np.mean(mix**2, axis=-1, keepdims=True)) + 1e-12
    mix = mix / norm
    return jnp.asarray(z_grid_np, dtype=jnp.float64), jnp.asarray(mix, dtype=jnp.float64)


@partial(jax.jit, static_argnames=("odds_halfwidth", "odds_softness", "chi2_scale"))
def differentiable_photoz(
    flux: jax.Array,
    flux_err: jax.Array,
    z_grid: jax.Array,
    templates: jax.Array,
    *,
    odds_halfwidth: float = 0.06,
    odds_softness: float = 0.015,
    chi2_scale: float = 1.0,
) -> PhotoZEstimate:
    """Exact JAX-differentiable Bayesian template-fitting photo-z on multi-band fluxes.

    For each object ``i``, template ``k``, and redshift ``g``, analytically solves
    for the non-negative optimal flux scale ``A_{i,k,g}`` minimizing
    ``chi2 = sum_b (f_{i,b} - A T_{k,g,b})^2 / sigma_{i,b}^2``, marginalizes over
    templates with a mild volume/magnitude prior, and returns smooth posterior
    moments ``(z_phot, sigma_z, odds, p_z)``.
    """
    inv_var = 1.0 / jnp.maximum(flux_err**2, 1e-12)  # (N, B)
    # Pre-multiply fluxes by inverse variance: (N, B)
    f_iv = flux * inv_var
    # Numerator: sum_b f_b T_{k,g,b} / sigma_b^2 -> (N, K, Z)
    num = jnp.einsum("nb,kzb->nkz", f_iv, templates)
    # Denominator: sum_b T_{k,g,b}^2 / sigma_b^2 -> (N, K, Z)
    den = jnp.einsum("nb,kzb->nkz", inv_var, templates**2) + 1e-12
    amp = jnp.maximum(num / den, 1e-8)

    # chi2 = sum_b f_b^2 / sigma_b^2 - 2 A num + A^2 den
    f2_iv = jnp.sum(flux**2 * inv_var, axis=-1)[:, None, None]  # (N, 1, 1)
    chi2 = jnp.maximum(f2_iv - 2.0 * amp * num + (amp**2) * den, 0.0)

    # Mild z-volume prior p(z) ~ z * exp(-z / 0.6) to break extreme low/high-z degeneracies
    log_prior_z = jnp.log(jnp.maximum(z_grid, 1e-3)) - z_grid / 0.6  # (Z,)
    log_like = -0.5 * chi2 / chi2_scale + log_prior_z[None, None, :]  # (N, K, Z)
    log_pz = jax.scipy.special.logsumexp(log_like, axis=1)  # (N, Z)
    p_z = jax.nn.softmax(log_pz, axis=-1)

    z_phot = jnp.sum(p_z * z_grid[None, :], axis=-1)
    var_z = jnp.sum(p_z * (z_grid[None, :] - z_phot[:, None]) ** 2, axis=-1)
    sigma_z = jnp.sqrt(jnp.maximum(var_z, 1e-10))

    # Smooth odds: posterior mass within +/- odds_halfwidth * (1 + z_phot)
    dz = jnp.abs(z_grid[None, :] - z_phot[:, None])
    hw = odds_halfwidth * (1.0 + z_phot[:, None])
    w_odds = jax.nn.sigmoid((hw - dz) / odds_softness)
    odds = jnp.sum(p_z * w_odds, axis=-1)
    return PhotoZEstimate(z_phot=z_phot, sigma_z=sigma_z, odds=odds, p_z=p_z)


def photoz_batched(
    flux: np.ndarray,
    flux_err: np.ndarray,
    z_grid: jax.Array,
    templates: jax.Array,
    *,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run `differentiable_photoz` in memory-safe batches, returning NumPy `(z_phot, sigma_z, odds)`."""
    n = int(flux.shape[0])
    z_phot = np.empty(n, dtype=np.float64)
    sigma_z = np.empty(n, dtype=np.float64)
    odds = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        est = differentiable_photoz(
            jnp.asarray(flux[start:stop], dtype=jnp.float64),
            jnp.asarray(flux_err[start:stop], dtype=jnp.float64),
            z_grid,
            templates,
        )
        z_phot[start:stop] = np.asarray(est.z_phot)
        sigma_z[start:stop] = np.asarray(est.sigma_z)
        odds[start:stop] = np.asarray(est.odds)
    return z_phot, sigma_z, odds


# ---------------------------------------------------------------------------
# frostz-like multi-band selection & exact differentiable alpha_mag(z)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrostzSelectionParams:
    """Parameters of a `frostz`-like multi-band photometric lens selection."""

    i_min: float = 17.5
    i_max: float = 22.5
    sigma_z_max: float = 0.035
    odds_min: float = 0.70
    bin_edges: tuple[float, ...] = FROSTZ_BIN_EDGES_5
    i_band: int = 3
    tau_mag: float = 0.04
    tau_sigma: float = 0.0025
    tau_odds: float = 0.03
    tau_z: float = 0.008
    use_quality_cut: bool = True


def soft_frostz_selection(
    flux_obs: jax.Array,
    pz: PhotoZEstimate,
    sel: FrostzSelectionParams,
) -> jax.Array:
    """Smooth differentiable selection probability per object and lens bin, shape ``(N, n_bins)``."""
    mag_i = flux_to_ab_mag(flux_obs[:, sel.i_band])
    s_mag = jax.nn.sigmoid((sel.i_max - mag_i) / sel.tau_mag) * jax.nn.sigmoid(
        (mag_i - sel.i_min) / sel.tau_mag
    )
    if sel.use_quality_cut:
        sig_rel = pz.sigma_z / (1.0 + pz.z_phot)
        s_qual = jax.nn.sigmoid((sel.sigma_z_max - sig_rel) / sel.tau_sigma) * jax.nn.sigmoid(
            (pz.odds - sel.odds_min) / sel.tau_odds
        )
    else:
        s_qual = jnp.ones_like(s_mag)
    s_base = s_mag * s_qual

    edges = jnp.asarray(sel.bin_edges, dtype=jnp.float64)
    z_lo = edges[:-1][None, :]
    z_hi = edges[1:][None, :]
    zp = pz.z_phot[:, None]
    s_bin = jax.nn.sigmoid((zp - z_lo) / sel.tau_z) * jax.nn.sigmoid((z_hi - zp) / sel.tau_z)
    return s_base[:, None] * s_bin


def hard_frostz_selection(
    flux_obs: np.ndarray,
    z_phot: np.ndarray,
    sigma_z: np.ndarray,
    odds: np.ndarray,
    sel: FrostzSelectionParams,
) -> np.ndarray:
    """Exact boolean selection mask per object and lens bin, shape ``(N, n_bins)``."""
    mag_i = 22.5 - 2.5 * np.log10(np.maximum(flux_obs[:, sel.i_band], 1e-6))
    base = (mag_i > sel.i_min) & (mag_i < sel.i_max)
    if sel.use_quality_cut:
        base = base & ((sigma_z / (1.0 + z_phot)) <= sel.sigma_z_max) & (odds >= sel.odds_min)
    edges = np.asarray(sel.bin_edges, dtype=np.float64)
    n_bins = edges.size - 1
    out = np.zeros((flux_obs.shape[0], n_bins), dtype=bool)
    for b in range(n_bins):
        out[:, b] = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
    return out


class MagnificationResponse(NamedTuple):
    """Tomographic magnification response across lens bins."""

    dlnN_dkappa: np.ndarray  # d ln N_cat / d kappa
    alpha_mag: np.ndarray  # 0.5 * d ln N_cat / d kappa (DES / River 2 convention)
    c_mag: np.ndarray  # d ln N_cat / d kappa - 2 = 2*(alpha_mag - 1) = 5*s_eff - 2
    s_eff: np.ndarray  # 0.2 * d ln N_cat / d kappa
    bin_counts: np.ndarray  # effective counts per bin


def differentiable_magnification_alpha(
    flux_true: jax.Array,
    hlr_true: jax.Array,
    key: jax.Array,
    noise: pop.NoiseModel,
    z_grid: jax.Array,
    templates: jax.Array,
    sel: FrostzSelectionParams,
    *,
    include_size_mag: bool = True,
    detection_band: int = 2,
) -> MagnificationResponse:
    """Exact JAX autodiff magnification response ``alpha_mag(z)`` through ``observe`` + photo-z.

    Differentiates ``ln(sum_i S_{i,b}(kappa))`` with respect to convergence ``kappa``
    at ``kappa = 0`` using forward-mode AD (`jax.jacfwd`), holding the random
    photometric noise draws fixed (pathwise / common-random-numbers estimator).
    """
    flux_j = jnp.asarray(flux_true, dtype=jnp.float64)
    hlr_j = jnp.asarray(hlr_true, dtype=jnp.float64)

    def _log_counts(kappa: jax.Array) -> jax.Array:
        mu = (1.0 - kappa) ** (-2.0)
        f_k = mu * flux_j
        r_k = jnp.sqrt(mu) * hlr_j if include_size_mag else hlr_j
        obs = pop.observe(f_k, r_k, key, noise, detection_band=detection_band)
        pz = differentiable_photoz(obs.flux, obs.flux_err, z_grid, templates)
        weights = soft_frostz_selection(obs.flux, pz, sel)
        return jnp.log(jnp.maximum(jnp.sum(weights, axis=0), 1e-12))

    kappa0 = jnp.asarray(0.0, dtype=jnp.float64)
    log_n0 = _log_counts(kappa0)
    dlnN = jax.jacfwd(_log_counts)(kappa0)
    dlnN_np = np.asarray(dlnN, dtype=np.float64)
    return MagnificationResponse(
        dlnN_dkappa=dlnN_np,
        alpha_mag=0.5 * dlnN_np,
        c_mag=dlnN_np - 2.0,
        s_eff=0.2 * dlnN_np,
        bin_counts=np.exp(np.asarray(log_n0, dtype=np.float64)),
    )


def fd_magnification_alpha(
    flux_true: jax.Array,
    hlr_true: jax.Array,
    key: jax.Array,
    noise: pop.NoiseModel,
    z_grid: jax.Array,
    templates: jax.Array,
    sel: FrostzSelectionParams,
    *,
    dkappa: float = 0.01,
    include_size_mag: bool = True,
    soft: bool = False,
    detection_band: int = 2,
) -> MagnificationResponse:
    """Central finite-difference magnification response at ``+/- dkappa`` (common random numbers)."""
    flux_j = jnp.asarray(flux_true, dtype=jnp.float64)
    hlr_j = jnp.asarray(hlr_true, dtype=jnp.float64)

    def _counts(kappa: float) -> np.ndarray:
        mu = (1.0 - kappa) ** (-2.0)
        f_k = mu * flux_j
        r_k = math.sqrt(mu) * hlr_j if include_size_mag else hlr_j
        obs = pop.observe(f_k, r_k, key, noise, detection_band=detection_band)
        pz = differentiable_photoz(obs.flux, obs.flux_err, z_grid, templates)
        if soft:
            w = soft_frostz_selection(obs.flux, pz, sel)
            return np.asarray(jnp.sum(w, axis=0), dtype=np.float64)
        mask = hard_frostz_selection(
            np.asarray(obs.flux),
            np.asarray(pz.z_phot),
            np.asarray(pz.sigma_z),
            np.asarray(pz.odds),
            sel,
        )
        return np.sum(mask, axis=0).astype(np.float64)

    n0 = _counts(0.0)
    np_ = _counts(+dkappa)
    nm_ = _counts(-dkappa)
    dlnN = (np_ - nm_) / (2.0 * dkappa * np.maximum(n0, 1.0))
    return MagnificationResponse(
        dlnN_dkappa=dlnN,
        alpha_mag=0.5 * dlnN,
        c_mag=dlnN - 2.0,
        s_eff=0.2 * dlnN,
        bin_counts=n0,
    )


def naive_number_count_slope(
    mag_i: np.ndarray,
    z_phot: np.ndarray,
    bin_edges: Sequence[float] = FROSTZ_BIN_EDGES_5,
    *,
    i_max: float = 22.5,
    dm: float = 0.25,
    base_mask: np.ndarray | None = None,
) -> MagnificationResponse:
    """Naive single-band number-count slope ``s = d log10 N(<m) / dm`` at ``i_max``."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    n_bins = edges.size - 1
    if base_mask is None:
        base = np.isfinite(mag_i) & np.isfinite(z_phot)
    else:
        base = np.asarray(base_mask, dtype=bool)
    s_eff = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        in_z = base & (z_phot >= edges[b]) & (z_phot < edges[b + 1])
        n0 = float(np.sum(in_z & (mag_i < i_max)))
        n_hi = float(np.sum(in_z & (mag_i < i_max + dm)))
        n_lo = float(np.sum(in_z & (mag_i < i_max - dm)))
        counts[b] = n0
        s_eff[b] = (math.log10(max(n_hi, 1.0)) - math.log10(max(n_lo, 1.0))) / (2.0 * dm)
    dlnN = 5.0 * s_eff
    return MagnificationResponse(
        dlnN_dkappa=dlnN,
        alpha_mag=0.5 * dlnN,
        c_mag=dlnN - 2.0,
        s_eff=s_eff,
        bin_counts=counts,
    )


# ---------------------------------------------------------------------------
# Spatial survey-property injection (UNIONS NSIDE=1024 -> per-object NoiseModel)
# ---------------------------------------------------------------------------


def spatial_noise_from_unions_sp(
    sp_features: np.ndarray,
    feature_names: Sequence[str],
    base_noise: pop.NoiseModel | None = None,
    *,
    extinction_scale: float = 1.0,
    clip_depth_mag: float = 1.2,
) -> tuple[pop.NoiseModel, np.ndarray]:
    """Map UNIONS survey-property features ``(N, N_feat)`` to per-object ``NoiseModel`` & dust.

    Reads ``depth_u, depth_g, depth_r, depth_i, depth_z``, ``seeing_T``, and
    ``ebv_dust`` from the feature matrix and returns:
    - ``noise``: `pop.NoiseModel` with per-object ``sky_noise`` of shape ``(N, 5)``
      and ``psf_hlr`` of shape ``(N,)`` (zero extra random `depth_scatter`/`psf_scatter`).
    - ``dust_atten``: multiplicative Galactic dust transmission factor ``10^(-0.4 A_b)``
      of shape ``(N, 5)`` to apply to intrinsic fluxes before `observe()`.
    """
    if base_noise is None:
        base_noise = unions_default_noise(depth_scatter=0.0)
    name_to_idx = {str(n): i for i, n in enumerate(feature_names)}
    X = np.asarray(sp_features, dtype=np.float64)
    n = X.shape[0]

    depth_cols = ["depth_u", "depth_g", "depth_r", "depth_i", "depth_z"]
    base_sky = np.asarray(base_noise.sky_noise, dtype=np.float64)
    sky_noise = np.empty((n, 5), dtype=np.float64)
    for b, col in enumerate(depth_cols):
        if col in name_to_idx:
            d = X[:, name_to_idx[col]]
            med = float(np.nanmedian(d[np.isfinite(d)])) if np.any(np.isfinite(d)) else 0.0
            dd = np.where(np.isfinite(d), d - med, 0.0)
            dd = np.clip(dd, -clip_depth_mag, clip_depth_mag)
            # Shallower pixel (dd < 0) -> larger sky_noise by 10^(-0.4 * dd)
            sky_noise[:, b] = base_sky[b] * (10.0 ** (-0.4 * dd))
        else:
            sky_noise[:, b] = base_sky[b]

    if "seeing_T" in name_to_idx:
        t_col = X[:, name_to_idx["seeing_T"]]
        med_t = float(np.nanmedian(t_col[np.isfinite(t_col) & (t_col > 0)]))
        t_safe = np.where(np.isfinite(t_col) & (t_col > 0.05), t_col, med_t)
        # Gaussian HLR = 1.1774 * sqrt(T / 2); normalize to base_noise.psf_hlr at median T
        psf_hlr = float(base_noise.psf_hlr) * np.sqrt(t_safe / max(med_t, 1e-6))
    else:
        psf_hlr = np.full(n, float(base_noise.psf_hlr), dtype=np.float64)

    if "ebv_dust" in name_to_idx and extinction_scale > 0.0:
        ebv = X[:, name_to_idx["ebv_dust"]]
        ebv = np.where(np.isfinite(ebv), np.clip(ebv, 0.0, 0.5), 0.0)
        a_mag = extinction_scale * ebv[:, None] * UNIONS_EXTINCTION_R[None, :]
        dust_atten = 10.0 ** (-0.4 * a_mag)
    else:
        dust_atten = np.ones((n, 5), dtype=np.float64)

    noise = pop.NoiseModel(
        sky_noise=jnp.asarray(sky_noise, dtype=jnp.float64),
        aperture=base_noise.aperture,
        poisson_scale=base_noise.poisson_scale,
        depth_scatter=jnp.zeros(5, dtype=jnp.float64),
        psf_hlr=jnp.asarray(psf_hlr, dtype=jnp.float64),
        psf_scatter=jnp.asarray(0.0, dtype=jnp.float64),
        radius_scale=base_noise.radius_scale,
        radius_noise=base_noise.radius_noise,
    )
    return noise, dust_atten


# ---------------------------------------------------------------------------
# Size-split blue/red IA & Pickles-star contamination summaries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PopulationSplitSummary:
    """Summary of blue-small / blue-large / red galaxies and Pickles-star contamination."""

    z_grid: np.ndarray
    nz_all: np.ndarray
    nz_blue_small: np.ndarray
    nz_blue_large: np.ndarray
    nz_red: np.ndarray
    f_blue_small: float
    f_blue_large: float
    f_red: float
    median_blue_radius_arcsec: float
    mean_z_blue_small: float
    mean_z_blue_large: float
    mean_z_red: float
    f_star_total: float
    star_mag_edges: np.ndarray
    f_star_by_mag: np.ndarray
    a1_eff_z: np.ndarray


def summarize_population_splits_and_stars(
    field: pop.Population,
    obs: pop.Observation,
    *,
    r_band: int = 2,
    r_min: float = 18.0,
    r_max: float = 24.5,
    star_radius_cut: float = 0.37,
    a1_red: float = 1.5,
    a1_blue_small: float = -0.35,
    a1_blue_large: float = 1.15,
    z_grid: np.ndarray | None = None,
) -> PopulationSplitSummary:
    """Extract blue size-split populations, effective ``A1(z)``, and Pickles-star leakage.

    All inputs come strictly from mock `narcissus.population` draws + `observe()`.
    Objects passing ``r_min < m_r < r_max`` and morphological extendedness
    ``obs.radius > star_radius_cut`` enter the mock weak-lensing source sample;
    stars passing that cut quantify unrejected Pickles-star contamination.
    """
    if z_grid is None:
        z_grid = np.linspace(0.02, 2.20, 110, dtype=np.float64)
    else:
        z_grid = np.asarray(z_grid, dtype=np.float64)

    flux_obs = np.asarray(obs.flux, dtype=np.float64)
    rad_obs = np.asarray(obs.radius, dtype=np.float64)
    mag_r = 22.5 - 2.5 * np.log10(np.maximum(flux_obs[:, r_band], 1e-6))

    in_r = (mag_r > r_min) & (mag_r < r_max)
    is_ext = in_r & (rad_obs > star_radius_cut)

    obj_type = np.asarray(field.object_type)
    pop_idx = np.asarray(field.population)
    z = np.asarray(field.z, dtype=np.float64)

    gal_ext = is_ext & (obj_type == 0)
    star_ext = is_ext & (obj_type == 1)

    blue_ext = gal_ext & (pop_idx == 0)
    red_ext = gal_ext & (pop_idx == 1)

    med_r_blue = float(np.median(rad_obs[blue_ext])) if np.any(blue_ext) else star_radius_cut
    blue_small = blue_ext & (rad_obs <= med_r_blue)
    blue_large = blue_ext & (rad_obs > med_r_blue)

    def _kde_nz(z_vals: np.ndarray) -> np.ndarray:
        if z_vals.size == 0:
            return np.zeros_like(z_grid)
        edges = np.empty(z_grid.size + 1, dtype=np.float64)
        dz = z_grid[1] - z_grid[0]
        edges[0] = z_grid[0] - 0.5 * dz
        edges[1:-1] = 0.5 * (z_grid[:-1] + z_grid[1:])
        edges[-1] = z_grid[-1] + 0.5 * dz
        h, _ = np.histogram(z_vals, bins=edges)
        h = h.astype(np.float64)
        area = float(np.trapezoid(h, z_grid))
        return h / max(area, 1e-12)

    n_gal = max(int(np.sum(gal_ext)), 1)
    n_ext_all = max(int(np.sum(is_ext)), 1)
    f_bs = float(np.sum(blue_small)) / n_gal
    f_bl = float(np.sum(blue_large)) / n_gal
    f_red = float(np.sum(red_ext)) / n_gal
    f_star_tot = float(np.sum(star_ext)) / n_ext_all

    nz_bs = _kde_nz(z[blue_small])
    nz_bl = _kde_nz(z[blue_large])
    nz_red = _kde_nz(z[red_ext])
    nz_all = f_bs * nz_bs + f_bl * nz_bl + f_red * nz_red
    nz_all = nz_all / max(float(np.trapezoid(nz_all, z_grid)), 1e-12)

    num_a1 = f_bs * nz_bs * a1_blue_small + f_bl * nz_bl * a1_blue_large + f_red * nz_red * a1_red
    den_a1 = f_bs * nz_bs + f_bl * nz_bl + f_red * nz_red
    a1_eff = np.where(den_a1 > 1e-8, num_a1 / np.maximum(den_a1, 1e-8), 0.0)

    star_mag_edges = np.array([18.0, 20.0, 21.5, 22.5, 23.5, 24.0, 24.5], dtype=np.float64)
    f_star_by_mag = np.zeros(star_mag_edges.size - 1, dtype=np.float64)
    for k in range(star_mag_edges.size - 1):
        in_m = is_ext & (mag_r >= star_mag_edges[k]) & (mag_r < star_mag_edges[k + 1])
        n_m = int(np.sum(in_m))
        f_star_by_mag[k] = float(np.sum(in_m & (obj_type == 1))) / max(n_m, 1)

    return PopulationSplitSummary(
        z_grid=z_grid,
        nz_all=nz_all,
        nz_blue_small=nz_bs,
        nz_blue_large=nz_bl,
        nz_red=nz_red,
        f_blue_small=f_bs,
        f_blue_large=f_bl,
        f_red=f_red,
        median_blue_radius_arcsec=med_r_blue,
        mean_z_blue_small=float(np.mean(z[blue_small])) if np.any(blue_small) else 0.0,
        mean_z_blue_large=float(np.mean(z[blue_large])) if np.any(blue_large) else 0.0,
        mean_z_red=float(np.mean(z[red_ext])) if np.any(red_ext) else 0.0,
        f_star_total=f_star_tot,
        star_mag_edges=star_mag_edges,
        f_star_by_mag=f_star_by_mag,
        a1_eff_z=a1_eff,
    )


# ---------------------------------------------------------------------------
# Linear Fisher & systematic bias engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FisherBiasResult:
    """Linear Fisher uncertainties and systematic parameter biases."""

    param_names: tuple[str, ...]
    sigma: np.ndarray  # marginalized 1-sigma uncertainties
    bias: np.ndarray  # parameter bias delta_theta = F^-1 J^T C^-1 delta_d
    bias_sigma: np.ndarray  # bias / sigma
    delta_chi2: float  # delta_d^T C^-1 delta_d
    cov_params: np.ndarray  # F^-1
    fom_s8_om: float  # 1 / sqrt(det Cov(S8, Omega_m)) when both present, else 0.0


def linear_fisher_bias(
    jacobian: np.ndarray,
    cov_data: np.ndarray,
    delta_data: np.ndarray,
    param_names: Sequence[str],
    prior_sigma: Sequence[float | None] | None = None,
) -> FisherBiasResult:
    """Compute marginalized uncertainties and systematic bias from Jacobian, covariance, and residual."""
    J = np.asarray(jacobian, dtype=np.float64)  # (N_data, N_param)
    C = np.asarray(cov_data, dtype=np.float64)
    dd = np.asarray(delta_data, dtype=np.float64)

    C_inv_J = np.linalg.solve(C, J)
    C_inv_dd = np.linalg.solve(C, dd)
    F = J.T @ C_inv_J
    if prior_sigma is not None:
        for i, ps in enumerate(prior_sigma):
            if ps is not None and ps > 0.0:
                F[i, i] += 1.0 / (float(ps) ** 2)

    cov_p = np.linalg.inv(F)
    sigma = np.sqrt(np.maximum(np.diag(cov_p), 1e-30))
    bias = cov_p @ (J.T @ C_inv_dd)
    dchi2 = float(dd @ C_inv_dd)

    names = tuple(param_names)
    fom = 0.0
    if "S8" in names and "Omega_m" in names:
        i0, i1 = names.index("S8"), names.index("Omega_m")
        sub = cov_p[np.ix_([i0, i1], [i0, i1])]
        det = float(np.linalg.det(sub))
        if det > 0.0:
            fom = 1.0 / math.sqrt(det)

    return FisherBiasResult(
        param_names=names,
        sigma=sigma,
        bias=bias,
        bias_sigma=bias / sigma,
        delta_chi2=dchi2,
        cov_params=cov_p,
        fom_s8_om=fom,
    )
