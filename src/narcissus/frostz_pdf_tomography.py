"""Full-p(z) continuous frostz tomography and inverse-variance weighting for 3x2pt lenses.

Provides exact weighting operators, correlated inter-bin shot-noise covariance,
posterior calibration diagnostics (PIT, CRPS, outlier fractions), flux-perturbed
magnification slopes, and multi-probe 3x2pt Gaussian Knox covariance + Fisher/bias
tools for comparing hard point-estimate lens binning against soft p(z)-weighted,
inverse-variance weighted, and smooth radial-basis tomography.

Strictly designed for 3x2pt lens tomography and catalogue understanding (never
for production cosmic-shear source n(z)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import erf


# ---------------------------------------------------------------------------
# 1. Tomographic weighting operators
# ---------------------------------------------------------------------------


def _trap_weights_np(z_grid: np.ndarray) -> np.ndarray:
    z = np.asarray(z_grid, dtype=np.float64)
    if z.ndim != 1 or len(z) < 2:
        raise ValueError("z_grid must be a 1D array with at least 2 points.")
    mid = 0.5 * (z[2:] - z[:-2])
    first = 0.5 * (z[1:2] - z[0:1])
    last = 0.5 * (z[-1:] - z[-2:-1])
    return np.concatenate([first, mid, last])


def normalize_pz(pz: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """Normalize per-galaxy posterior densities ``pz`` (N, Nz) so ``int p(z) dz = 1``."""
    p = np.maximum(np.asarray(pz, dtype=np.float64), 0.0)
    tw = _trap_weights_np(z_grid)
    norm = np.sum(p * tw[None, :], axis=-1, keepdims=True)
    return np.where(norm > 0.0, p / np.maximum(norm, 1e-30), 0.0)


def hard_bin_weights(
    z_point: np.ndarray,
    bin_edges: Sequence[float],
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Hard disjoint indicator weights ``(N, B)`` from a point redshift estimate.

    Galaxy ``g`` gets weight 1 in bin ``b`` if ``edges[b] <= z_point[g] < edges[b+1]``
    (with the upper edge inclusive on the last bin) and ``mask[g]`` is True.
    """
    z = np.asarray(z_point, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be strictly increasing 1D array of length >= 2.")
    n_gal = len(z)
    n_bins = len(edges) - 1
    valid = np.isfinite(z) if mask is None else (np.isfinite(z) & np.asarray(mask, dtype=bool))
    w = np.zeros((n_gal, n_bins), dtype=np.float64)
    for b in range(n_bins):
        if b < n_bins - 1:
            in_b = valid & (z >= edges[b]) & (z < edges[b + 1])
        else:
            in_b = valid & (z >= edges[b]) & (z <= edges[b + 1])
        w[in_b, b] = 1.0
    return w


def _cumulative_cdf_trap(pz: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """Compute cumulative integral ``F(z_k) = int_{z_0}^{z_k} p(z) dz`` on ``z_grid``."""
    p = normalize_pz(pz, z_grid)
    z = np.asarray(z_grid, dtype=np.float64)
    dz = np.diff(z)
    seg = 0.5 * (p[:, :-1] + p[:, 1:]) * dz[None, :]
    cdf = np.zeros_like(p)
    cdf[:, 1:] = np.cumsum(seg, axis=-1)
    # Rescale exact total to 1.0 to eliminate floating-point drift
    tot = cdf[:, -1:]
    cdf = np.where(tot > 0.0, cdf / np.maximum(tot, 1e-30), 0.0)
    return cdf


def _interp_cdf_1d_batch(cdf: np.ndarray, z_grid: np.ndarray, z_eval: np.ndarray) -> np.ndarray:
    """Evaluate batch CDF ``(N, Nz)`` at scalar/1D points ``z_eval`` via linear interpolation."""
    z = np.asarray(z_grid, dtype=np.float64)
    ze = np.asarray(z_eval, dtype=np.float64)
    idx = np.searchsorted(z, ze, side="right") - 1
    idx = np.clip(idx, 0, len(z) - 2)
    z0 = z[idx]
    z1 = z[idx + 1]
    t = np.clip((ze - z0) / np.maximum(z1 - z0, 1e-30), 0.0, 1.0)
    out = (1.0 - t)[None, :] * cdf[:, idx] + t[None, :] * cdf[:, idx + 1]
    out = np.where(ze[None, :] <= z[0], 0.0, out)
    out = np.where(ze[None, :] >= z[-1], 1.0, out)
    return out


def soft_pz_integral_weights(
    pz: np.ndarray,
    z_grid: np.ndarray,
    bin_edges: Sequence[float],
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Exact soft posterior-integral weights ``w_b(g) = int_{z_b,min}^{z_b,max} p_g(z) dz``.

    Uses exact piecewise-linear CDF interpolation at the bin edges so adjacent
    bins sum to the exact total probability inside ``[edges[0], edges[-1]]``
    with zero grid-boundary discretization error.
    """
    edges = np.asarray(bin_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be strictly increasing 1D array of length >= 2.")
    cdf = _cumulative_cdf_trap(pz, z_grid)
    cdf_edges = _interp_cdf_1d_batch(cdf, z_grid, edges)
    w = np.maximum(np.diff(cdf_edges, axis=-1), 0.0)
    if mask is not None:
        w = np.where(np.asarray(mask, dtype=bool)[:, None], w, 0.0)
    return w


def gaussian_summary_soft_weights(
    z_center: np.ndarray,
    sigma_z: np.ndarray,
    bin_edges: Sequence[float],
    *,
    mask: np.ndarray | None = None,
    min_sigma: float = 1e-4,
) -> np.ndarray:
    """Parametric Gaussian-CDF soft bin weights from ``(z50, sigma_z)`` summaries.

    Computes ``w_b(g) = Phi((z_{b,max} - z_g)/sigma_g) - Phi((z_{b,min} - z_g)/sigma_g)``.
    In the limit ``sigma_z -> 0``, converges strictly to ``hard_bin_weights``.
    """
    zc = np.asarray(z_center, dtype=np.float64)
    sz = np.maximum(np.asarray(sigma_z, dtype=np.float64), min_sigma)
    edges = np.asarray(bin_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be strictly increasing 1D array of length >= 2.")
    inv_s2 = 1.0 / (np.sqrt(2.0) * sz[:, None])
    cdf_edges = 0.5 * (1.0 + erf((edges[None, :] - zc[:, None]) * inv_s2))
    w = np.maximum(np.diff(cdf_edges, axis=-1), 0.0)
    valid = np.isfinite(zc) & np.isfinite(sz)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    return np.where(valid[:, None], w, 0.0)


def inverse_variance_soft_weights(
    base_weights: np.ndarray,
    sigma_z: np.ndarray,
    *,
    sigma_0: float = 0.02,
    gamma: float = 1.0,
    z_ref: np.ndarray | None = None,
    normalize_1pz: bool = True,
) -> np.ndarray:
    """Inverse-variance weighted soft tomography weights.

    Applies ``w_b^opt(g) = base_weights[g, b] / (sig_eff[g]^2 + sigma_0^2)^gamma``,
    where ``sig_eff = sigma_z / (1 + z_ref)`` if ``normalize_1pz`` and ``z_ref``
    is provided, else ``sigma_z``. Setting ``gamma = 0.0`` recovers ``base_weights``.
    """
    w = np.asarray(base_weights, dtype=np.float64)
    sz = np.asarray(sigma_z, dtype=np.float64)
    if normalize_1pz and z_ref is not None:
        sz_eff = sz / np.maximum(1.0 + np.asarray(z_ref, dtype=np.float64), 1e-6)
    else:
        sz_eff = sz
    if gamma == 0.0:
        return w.copy()
    denom = np.maximum(sz_eff**2 + float(sigma_0) ** 2, 1e-12) ** float(gamma)
    scale = np.where(np.isfinite(denom), 1.0 / denom, 0.0)
    return w * scale[:, None]


def smooth_radial_basis_weights(
    pz: np.ndarray,
    z_grid: np.ndarray,
    z_min: float,
    z_max: float,
    n_modes: int,
    *,
    basis: str = "bspline",
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project per-galaxy ``p_g(z)`` onto ``n_modes`` smooth continuous radial basis functions.

    Parameters
    ----------
    basis : {"bspline", "kl"}
        - ``"bspline"``: non-negative partition-of-unity triangular/hat B-spline modes
          spanning ``[z_min, z_max]`` (smooth overlapping soft bins).
        - ``"kl"``: non-negative-shifted or orthonormal Karhunen-Loeve eigenmodes of the
          empirical ``p_g(z)`` covariance on ``[z_min, z_max]``.

    Returns
    -------
    weights : (N, n_modes) ndarray
        Per-galaxy mode projection weights ``w_m(g) = int phi_m(z) p_g(z) dz``.
    basis_matrix : (n_modes, Nz) ndarray
        Basis functions ``phi_m(z)`` evaluated on ``z_grid``.
    """
    p = normalize_pz(pz, z_grid)
    z = np.asarray(z_grid, dtype=np.float64)
    tw = _trap_weights_np(z)
    in_range = (z >= z_min) & (z <= z_max)

    if basis == "bspline":
        # Non-negative piecewise-linear (degree-1 B-spline) partition of unity on [z_min, z_max]
        knots = np.linspace(z_min, z_max, n_modes)
        phi = np.zeros((n_modes, len(z)), dtype=np.float64)
        if n_modes == 1:
            phi[0, in_range] = 1.0
        else:
            step = knots[1] - knots[0]
            for m in range(n_modes):
                phi[m] = np.maximum(1.0 - np.abs(z - knots[m]) / step, 0.0)
                phi[m] = np.where(in_range, phi[m], 0.0)
        weights = (p * tw[None, :]) @ phi.T
    elif basis == "kl":
        # Karhunen-Loeve eigenmodes of p(z) restricted to [z_min, z_max]
        valid = np.ones(len(p), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        p_sub = p[valid][:, in_range]
        tw_sub = tw[in_range]
        # Weighted covariance C_{ab} = sqrt(tw_a) Cov(p_a, p_b) sqrt(tw_b)
        mean_p = np.mean(p_sub, axis=0, keepdims=True)
        dp = (p_sub - mean_p) * np.sqrt(tw_sub)[None, :]
        cov = (dp.T @ dp) / max(len(p_sub) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:n_modes]
        # Build non-negative tilted modes: mean + c * eigenmode, or pure eigenmodes
        phi = np.zeros((n_modes, len(z)), dtype=np.float64)
        for m, idx in enumerate(order):
            vec = eigvecs[:, idx] / np.sqrt(np.maximum(tw_sub, 1e-30))
            # Fix sign convention so peak is positive
            if vec[np.argmax(np.abs(vec))] < 0:
                vec = -vec
            phi[m, in_range] = vec
        weights = (p * tw[None, :]) @ phi.T
    else:
        raise ValueError(f"Unknown basis {basis!r}; expected 'bspline' or 'kl'.")

    if mask is not None:
        weights = np.where(np.asarray(mask, dtype=bool)[:, None], weights, 0.0)
    return weights, phi


# ---------------------------------------------------------------------------
# 2. Exact correlated shot-noise covariance & empirical diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShotNoiseSummary:
    """Exact Poisson shot-noise covariance and effective densities for weighted bins."""

    n_shot_sr: np.ndarray  # (B, B) exact N_{bb'}^{shot} in steradians
    corr_matrix: np.ndarray  # (B, B) shot-noise correlation r_{bb'}^{shot}
    n_eff_sr: np.ndarray  # (B,) 1 / N_{bb}^{shot} in sr^-1
    n_eff_arcmin2: np.ndarray  # (B,) in arcmin^-2
    sum_w: np.ndarray  # (B,) sum_g w_b(g)
    sum_w2: np.ndarray  # (B,) sum_g w_b(g)^2
    max_offdiag_corr: float


SR_TO_ARCMIN2 = (180.0 / np.pi * 60.0) ** 2


def correlated_shot_noise_matrix(
    weights: np.ndarray,
    omega_sky_sr: float,
) -> ShotNoiseSummary:
    """Compute the exact inter-bin correlated Poisson shot-noise matrix ``N_{bb'}^{shot}``.

    For weighted galaxy overdensity fields ``delta_b(n) = sum_g w_b(g) delta(n - n_g) / Wbar_b - 1``
    with ``Wbar_b = (sum_g w_b(g)) / Omega_sky``, the exact Poisson shot-noise angular
    power spectrum between bins ``b`` and ``b'`` is:

    .. math::
        N_{bb'}^{\\rm shot} = \\frac{\\sum_g w_b(g) w_{b'}(g)}{(\\sum_g w_b(g))(\\sum_g w_{b'}(g))} \\Omega_{\\rm sky}

    On the diagonal ``b = b'``, ``N_{bb}^{shot} = 1 / n_{eff, b}`` where
    ``n_{eff, b} = (sum_g w_b)^2 / (sum_g w_b^2) / Omega_sky``.
    For hard disjoint bins, ``w_b(g) w_{b'}(g) = 0`` for ``b != b'``, so ``N_{bb'}^{shot}``
    is strictly diagonal.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("weights must have shape (N_gal, N_bins).")
    if omega_sky_sr <= 0.0:
        raise ValueError("omega_sky_sr must be positive.")

    sum_w = np.sum(w, axis=0)
    gram = w.T @ w  # (B, B) exact sum_g w_b(g) w_{b'}(g)
    denom = np.outer(sum_w, sum_w)
    n_shot = np.where(denom > 0.0, (gram / np.maximum(denom, 1e-30)) * float(omega_sky_sr), np.inf)

    diag = np.diag(n_shot)
    inv_sqrt_diag = np.where(np.isfinite(diag) & (diag > 0.0), 1.0 / np.sqrt(diag), 0.0)
    corr = n_shot * np.outer(inv_sqrt_diag, inv_sqrt_diag)
    np.fill_diagonal(corr, 1.0)
    n_eff_sr = np.where(np.isfinite(diag) & (diag > 0.0), 1.0 / diag, 0.0)
    n_eff_arcmin2 = n_eff_sr / SR_TO_ARCMIN2

    n_bins = w.shape[1]
    if n_bins > 1:
        off = np.abs(corr[~np.eye(n_bins, dtype=bool)])
        max_off = float(np.max(off))
    else:
        max_off = 0.0

    return ShotNoiseSummary(
        n_shot_sr=n_shot,
        corr_matrix=corr,
        n_eff_sr=n_eff_sr,
        n_eff_arcmin2=n_eff_arcmin2,
        sum_w=sum_w,
        sum_w2=np.diag(gram),
        max_offdiag_corr=max_off,
    )


def posterior_calibration_metrics(
    pz: np.ndarray,
    z_grid: np.ndarray,
    z_true: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute exact PIT, CRPS, 68% coverage, sigma_NMAD, and outlier fractions."""
    zt = np.asarray(z_true, dtype=np.float64)
    valid = np.isfinite(zt) & (zt > 0.0)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    p = normalize_pz(pz[valid], z_grid)
    zt = zt[valid]
    z = np.asarray(z_grid, dtype=np.float64)
    dz_grid = np.diff(z)

    cdf = _cumulative_cdf_trap(p, z)
    # PIT = F_g(z_true_g) via linear interpolation
    idx = np.clip(np.searchsorted(z, zt, side="right") - 1, 0, len(z) - 2)
    t = np.clip((zt - z[idx]) / np.maximum(z[idx + 1] - z[idx], 1e-30), 0.0, 1.0)
    rows = np.arange(len(zt))
    pit = (1.0 - t) * cdf[rows, idx] + t * cdf[rows, idx + 1]

    # Exact CRPS = int (F(z) - 1(z >= z_true))^2 dz via trapezoidal rule on z_grid
    step = (z[None, :] >= zt[:, None]).astype(np.float64)
    sq_err = (cdf - step) ** 2
    crps_i = np.sum(0.5 * (sq_err[:, :-1] + sq_err[:, 1:]) * dz_grid[None, :], axis=-1)

    # Quantiles (z16, z50, z84) from CDF
    def _quant(q: float) -> np.ndarray:
        hi = np.clip(np.argmax(cdf >= q, axis=-1), 1, len(z) - 1)
        lo = hi - 1
        c0 = cdf[rows, lo]
        c1 = cdf[rows, hi]
        frac = np.clip((q - c0) / np.maximum(c1 - c0, 1e-12), 0.0, 1.0)
        return z[lo] + frac * (z[hi] - z[lo])

    z16 = _quant(0.15865525)
    z50 = _quant(0.5)
    z84 = _quant(0.84134475)
    rel = (z50 - zt) / (1.0 + zt)
    med = float(np.median(rel))
    nmad = float(1.4826 * np.median(np.abs(rel - med)))
    cov68 = float(np.mean((zt >= z16) & (zt <= z84)))
    eta10 = float(np.mean(np.abs(rel) > 0.10))
    eta15 = float(np.mean(np.abs(rel) > 0.15))

    # KS distance of PIT against Uniform(0, 1)
    pit_sorted = np.sort(pit)
    u = (np.arange(len(pit)) + 0.5) / len(pit)
    pit_ks = float(np.max(np.abs(pit_sorted - u)))

    return {
        "n_gal": int(len(zt)),
        "pit_mean": float(np.mean(pit)),
        "pit_std": float(np.std(pit)),
        "pit_ks": pit_ks,
        "crps_mean": float(np.mean(crps_i)),
        "crps_median": float(np.median(crps_i)),
        "cov68": cov68,
        "bias_median": med,
        "sigma_nmad": nmad,
        "eta_0p10": eta10,
        "eta_0p15": eta15,
    }


def weighted_nz_diagnostics(
    weights: np.ndarray,
    z_true: np.ndarray,
    z_grid_eval: np.ndarray,
    *,
    bin_edges: Sequence[float] | None = None,
    n_bootstrap: int = 200,
    seed: int = 20261215,
) -> dict[str, np.ndarray]:
    """Compute true weighted ``n_b(z)``, widths, outlier tails, and bootstrap calibration errors."""
    w = np.asarray(weights, dtype=np.float64)
    zt = np.asarray(z_true, dtype=np.float64)
    zg = np.asarray(z_grid_eval, dtype=np.float64)
    n_bins = w.shape[1]

    # Bin edges for histogram on z_grid_eval
    dz = np.diff(zg)
    hist_edges = np.concatenate([[zg[0] - 0.5 * dz[0]], 0.5 * (zg[:-1] + zg[1:]), [zg[-1] + 0.5 * dz[-1]]])
    bin_widths = np.diff(hist_edges)

    nz_mat = np.zeros((n_bins, len(zg)), dtype=np.float64)
    z_mean = np.zeros(n_bins, dtype=np.float64)
    z_std = np.zeros(n_bins, dtype=np.float64)
    z_sig68 = np.zeros(n_bins, dtype=np.float64)
    eta_out_0p15 = np.zeros(n_bins, dtype=np.float64)
    out_of_bin_frac = np.zeros(n_bins, dtype=np.float64)
    sigma_dz_boot = np.zeros(n_bins, dtype=np.float64)
    sigma_stretch_boot = np.zeros(n_bins, dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_gal = len(zt)
    boot_idx = rng.integers(0, n_gal, size=(n_bootstrap, n_gal)) if n_bootstrap > 0 else None

    for b in range(n_bins):
        wb = np.maximum(w[:, b], 0.0)
        sw = float(np.sum(wb))
        if sw <= 0.0:
            continue
        hist, _ = np.histogram(zt, bins=hist_edges, weights=wb)
        nz_b = hist / (sw * bin_widths)
        nz_mat[b] = nz_b
        mu = float(np.sum(wb * zt) / sw)
        var = float(np.sum(wb * (zt - mu) ** 2) / sw)
        sd = float(np.sqrt(max(var, 0.0)))
        z_mean[b] = mu
        z_std[b] = sd

        order = np.argsort(zt)
        cw = np.cumsum(wb[order]) / sw
        z16 = float(np.interp(0.15865525, cw, zt[order]))
        z84 = float(np.interp(0.84134475, cw, zt[order]))
        z_sig68[b] = 0.5 * (z84 - z16)
        eta_out_0p15[b] = float(np.sum(wb * (np.abs(zt - mu) / (1.0 + mu) > 0.15)) / sw)

        if bin_edges is not None and len(bin_edges) == n_bins + 1:
            lo, hi = float(bin_edges[b]), float(bin_edges[b + 1])
            out_of_bin_frac[b] = float(np.sum(wb * ((zt < lo) | (zt > hi))) / sw)

        if boot_idx is not None:
            wb_b = wb[boot_idx]  # (n_boot, N)
            zt_b = zt[boot_idx]
            sw_b = np.maximum(np.sum(wb_b, axis=1), 1e-30)
            mu_b = np.sum(wb_b * zt_b, axis=1) / sw_b
            sd_b = np.sqrt(np.maximum(np.sum(wb_b * (zt_b - mu_b[:, None]) ** 2, axis=1) / sw_b, 0.0))
            sigma_dz_boot[b] = float(np.std(mu_b, ddof=1))
            sigma_stretch_boot[b] = float(np.std(sd_b / max(sd, 1e-6), ddof=1))

    return {
        "nz": nz_mat,
        "z_mean": z_mean,
        "z_std": z_std,
        "z_sig68": z_sig68,
        "eta_out_0p15": eta_out_0p15,
        "out_of_bin_frac": out_of_bin_frac,
        "sigma_dz_boot": sigma_dz_boot,
        "sigma_stretch_boot": sigma_stretch_boot,
    }


def flux_perturbed_alpha_mag(
    weights_0: np.ndarray,
    weights_plus: np.ndarray,
    weights_minus: np.ndarray,
    dkappa: float,
) -> np.ndarray:
    """Exact finite-difference effective magnification slope ``alpha_mag`` per bin.

    Under convergence ``kappa``, fluxes scale as ``f -> f * (1 + 2 * kappa)``.
    The weighted galaxy count response ``d ln W_b / d kappa = 2 * alpha_{mag, b}``
    so that the magnification bias factor in ``delta_g`` is ``2 * (alpha_mag - 1)``.
    """
    if dkappa <= 0.0:
        raise ValueError("dkappa must be positive.")
    w0 = np.sum(np.asarray(weights_0, dtype=np.float64), axis=0)
    wp = np.sum(np.asarray(weights_plus, dtype=np.float64), axis=0)
    wm = np.sum(np.asarray(weights_minus, dtype=np.float64), axis=0)
    return np.where(w0 > 0.0, (wp - wm) / (4.0 * float(dkappa) * np.maximum(w0, 1e-30)), np.nan)


# ---------------------------------------------------------------------------
# 3. Multi-probe 3x2pt Gaussian Knox covariance & Fisher/bias tools
# ---------------------------------------------------------------------------


def shift_stretch_nz(
    z_grid: np.ndarray,
    nz: np.ndarray,
    *,
    dz: float = 0.0,
    stretch: float = 1.0,
) -> np.ndarray:
    """Apply shift ``dz`` and width stretch ``stretch`` around the mean of ``n(z)``."""
    z = np.asarray(z_grid, dtype=np.float64)
    n = np.maximum(np.asarray(nz, dtype=np.float64), 0.0)
    norm = float(np.trapezoid(n, z))
    if norm <= 0.0:
        return np.zeros_like(n)
    n = n / norm
    z_mean = float(np.trapezoid(z * n, z))
    z_eval = z_mean + (z - z_mean - float(dz)) / max(float(stretch), 0.1)
    n_out = np.interp(z_eval, z, n, left=0.0, right=0.0)
    norm_out = float(np.trapezoid(n_out, z))
    return n_out / max(norm_out, 1e-30)


def knox_3x2pt_covariance(
    cl_gg: np.ndarray,
    cl_gk: np.ndarray,
    cl_kk: np.ndarray,
    n_shot_gg: np.ndarray,
    n_shot_kk: np.ndarray,
    ell_eff: np.ndarray,
    delta_ell: np.ndarray,
    f_sky: float,
    *,
    include_offdiag_shot: bool = True,
    include_cross_gg: bool = True,
) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    """Exact Gaussian Knox multi-probe 3x2pt covariance matrix with correlated lens shot noise.

    Parameters
    ----------
    cl_gg : (N_L, N_L, N_ell) ndarray
        Galaxy clustering angular power spectra ``C_ell^{g_i g_j}``.
    cl_gk : (N_L, N_S, N_ell) ndarray
        Galaxy-galaxy lensing angular power spectra ``C_ell^{g_i kappa_a}``.
    cl_kk : (N_S, N_S, N_ell) ndarray
        Cosmic shear convergence angular power spectra ``C_ell^{kappa_a kappa_b}``.
    n_shot_gg : (N_L, N_L) ndarray
        Exact lens shot-noise matrix ``N_{ij}^{shot}`` in steradians.
    n_shot_kk : (N_S,) or (N_S, N_S) ndarray
        Source shape-noise ``sigma_e^2 / n_s`` per source bin (diagonal or matrix).
    ell_eff, delta_ell : (N_ell,) ndarrays
        Effective multipoles and bin widths.
    f_sky : float
        Sky fraction ``Omega_sky / (4 pi)``.
    include_offdiag_shot : bool, default True
        If False, zeroes the off-diagonal terms of ``n_shot_gg`` (naive diagonal
        shot-noise assumption, for direct A/B ablation).
    include_cross_gg : bool, default True
        Whether the data vector includes off-diagonal lens clustering ``C_ell^{g_i g_j} (i < j)``.

    Returns
    -------
    cov : (N_data, N_data) ndarray
        Block-diagonal-in-ell Gaussian Knox covariance matrix for the stacked data vector
        ordered by pair then ell.
    pairs : list of (probe, idx1, idx2)
        Metadata describing each pair block in the stacked data vector.
    """
    n_l = cl_gg.shape[0]
    n_s = cl_kk.shape[0]
    n_ell = len(ell_eff)

    shot_gg = np.asarray(n_shot_gg, dtype=np.float64).copy()
    if not include_offdiag_shot:
        shot_gg = np.diag(np.diag(shot_gg))
    shot_kk = np.asarray(n_shot_kk, dtype=np.float64)
    if shot_kk.ndim == 1:
        shot_kk = np.diag(shot_kk)

    # Assemble full (N_L + N_S, N_L + N_S, N_ell) observed spectrum C_tilde
    n_tot = n_l + n_s
    c_tilde = np.zeros((n_tot, n_tot, n_ell), dtype=np.float64)
    c_tilde[:n_l, :n_l, :] = cl_gg + shot_gg[:, :, None]
    c_tilde[:n_l, n_l:, :] = cl_gk
    c_tilde[n_l:, :n_l, :] = np.swapaxes(cl_gk, 0, 1)
    c_tilde[n_l:, n_l:, :] = cl_kk + shot_kk[:, :, None]

    # Build ordered list of data-vector pairs (in unified field indices 0..n_tot-1)
    pairs: list[tuple[str, int, int]] = []
    field_pairs: list[tuple[int, int]] = []
    for i in range(n_l):
        j_end = n_l if include_cross_gg else i + 1
        for j in range(i, j_end):
            pairs.append(("gg", i, j))
            field_pairs.append((i, j))
    for i in range(n_l):
        for a in range(n_s):
            pairs.append(("gk", i, a))
            field_pairs.append((i, n_l + a))
    for a in range(n_s):
        for b in range(a, n_s):
            pairs.append(("kk", a, b))
            field_pairs.append((n_l + a, n_l + b))

    n_pairs = len(pairs)
    n_modes = (2.0 * np.asarray(ell_eff, dtype=np.float64) + 1.0) * np.asarray(delta_ell, dtype=np.float64) * float(f_sky)
    inv_modes = 1.0 / np.maximum(n_modes, 1e-30)

    cov = np.zeros((n_pairs * n_ell, n_pairs * n_ell), dtype=np.float64)
    for p1, (a, b) in enumerate(field_pairs):
        s1 = p1 * n_ell
        for p2 in range(p1, n_pairs):
            c, d = field_pairs[p2]
            s2 = p2 * n_ell
            diag_vals = inv_modes * (
                c_tilde[a, c, :] * c_tilde[b, d, :] + c_tilde[a, d, :] * c_tilde[b, c, :]
            )
            idx = np.arange(n_ell)
            cov[s1 + idx, s2 + idx] = diag_vals
            if p2 != p1:
                cov[s2 + idx, s1 + idx] = diag_vals

    return cov, pairs


def pack_3x2pt_vector(
    cl_gg: np.ndarray,
    cl_gk: np.ndarray,
    cl_kk: np.ndarray,
    pairs: Sequence[tuple[str, int, int]],
) -> np.ndarray:
    """Flatten ``(cl_gg, cl_gk, cl_kk)`` according to ``pairs`` returned by ``knox_3x2pt_covariance``."""
    blocks = []
    for probe, i, j in pairs:
        if probe == "gg":
            blocks.append(cl_gg[i, j, :])
        elif probe == "gk":
            blocks.append(cl_gk[i, j, :])
        elif probe == "kk":
            blocks.append(cl_kk[i, j, :])
        else:
            raise ValueError(f"Unknown probe {probe!r}")
    return np.concatenate(blocks, axis=0)


def fisher_forecast_and_bias(
    jacobian: np.ndarray,
    cov: np.ndarray,
    *,
    prior_precision: np.ndarray | None = None,
    delta_data: np.ndarray | None = None,
    cosmo_indices: tuple[int, int] = (0, 1),
) -> dict[str, np.ndarray | float]:
    """Compute Fisher matrix, parameter covariance, 2D FoM, and linear systematic bias.

    Parameters
    ----------
    jacobian : (N_data, N_params) ndarray
        Derivatives ``d(mu) / d(theta)``.
    cov : (N_data, N_data) ndarray
        Data-vector covariance matrix.
    prior_precision : (N_params, N_params) ndarray, optional
        Gaussian prior inverse covariance added to the Fisher matrix.
    delta_data : (N_data,) ndarray, optional
        Data-vector misspecification ``mu_true - mu_model`` for linear bias calculation.
    cosmo_indices : tuple[int, int], default (0, 1)
        Parameter indices for the 2D ``(S_8, Omega_m)`` Figure of Merit
        ``FoM = 1 / sqrt(det(Sigma_2x2))``.
    """
    J = np.asarray(jacobian, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64)
    Cinv_J = np.linalg.solve(C, J)
    F = J.T @ Cinv_J
    if prior_precision is not None:
        F = F + np.asarray(prior_precision, dtype=np.float64)
    F = 0.5 * (F + F.T)
    param_cov = np.linalg.inv(F)
    sigma = np.sqrt(np.maximum(np.diag(param_cov), 0.0))

    i0, i1 = cosmo_indices
    sub = param_cov[np.ix_([i0, i1], [i0, i1])]
    det_sub = float(np.linalg.det(sub))
    fom = 1.0 / np.sqrt(max(det_sub, 1e-30))

    out: dict[str, np.ndarray | float] = {
        "fisher": F,
        "param_cov": param_cov,
        "sigma": sigma,
        "fom": float(fom),
    }
    if delta_data is not None:
        dmu = np.asarray(delta_data, dtype=np.float64)
        Cinv_dmu = np.linalg.solve(C, dmu)
        bias = param_cov @ (J.T @ Cinv_dmu)
        out["bias"] = bias
        out["bias_sigma"] = bias / np.maximum(sigma, 1e-30)
        # 2D Mahalanobis shift in (S_8, Omega_m)
        db2 = bias[[i0, i1]]
        out["bias_2d_chi2"] = float(db2 @ np.linalg.solve(sub, db2))
    return out


__all__ = [
    "SR_TO_ARCMIN2",
    "ShotNoiseSummary",
    "correlated_shot_noise_matrix",
    "fisher_forecast_and_bias",
    "flux_perturbed_alpha_mag",
    "gaussian_summary_soft_weights",
    "hard_bin_weights",
    "inverse_variance_soft_weights",
    "knox_3x2pt_covariance",
    "normalize_pz",
    "pack_3x2pt_vector",
    "posterior_calibration_metrics",
    "shift_stretch_nz",
    "smooth_radial_basis_weights",
    "soft_pz_integral_weights",
    "weighted_nz_diagnostics",
]
