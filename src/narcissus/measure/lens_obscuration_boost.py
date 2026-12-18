"""Euclid DR1-resolved boost factors, MegaCam lens-light source obscuration,
Balrog lens-halo shear-response bias, and mock 3x2pt X_lens / Fisher propagation.

Provides pure, jaxtyping+beartype-checked analysis primitives for:
1. Decomposing ground-based vs space-resolved radial lens-source density ratios
   B_ground(theta) and B_space(theta) into physical lens-source clustering boost
   (B_space - 1) and ground-based lens-light / blending source obscuration
   (1 - B_ground / B_space) with leave-one-out patch jackknife covariances.
2. Projecting native-grid Balrog (e1, e2) measurements into lens-centric
   tangential / cross shear (e_t, e_x) and summarizing radial completeness
   f_det(theta), multiplicative shear bias shift Delta m_halo(theta), and
   tangential additive shear leakage Delta gamma_t(theta).
3. Propagating boost-factor dilution, obscuration-biased boost correction, and
   lens-halo shear-response bias into gamma_t(theta), Fisher (Delta S_8, Delta Omega_m)
   shifts, and implied effective Delta X_lens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
import numpy as np


@dataclass(frozen=True)
class BoostObscurationResult:
    """Jackknife-calibrated radial boost and obscuration decomposition."""

    theta_arcmin: Float[np.ndarray, "nbins"]
    b_ground: Float[np.ndarray, "nbins"]
    b_ground_err: Float[np.ndarray, "nbins"]
    b_space: Float[np.ndarray, "nbins"]
    b_space_err: Float[np.ndarray, "nbins"]
    physical_boost: Float[np.ndarray, "nbins"]
    physical_boost_err: Float[np.ndarray, "nbins"]
    ratio_ground_to_space: Float[np.ndarray, "nbins"]
    ratio_err: Float[np.ndarray, "nbins"]
    obscuration: Float[np.ndarray, "nbins"]
    obscuration_err: Float[np.ndarray, "nbins"]
    cov_obscuration: Float[np.ndarray, "nbins nbins"]


@dataclass(frozen=True)
class HaloShearBinSummary:
    """Radial lens-halo Balrog shear-response summary for one estimator."""

    theta_arcsec: Float[np.ndarray, "nr"]
    f_det: Float[np.ndarray, "nr"]
    f_det_err: Float[np.ndarray, "nr"]
    f_det_rel: Float[np.ndarray, "nr"]
    f_det_rel_err: Float[np.ndarray, "nr"]
    m_halo: Float[np.ndarray, "nr"]
    m_halo_err: Float[np.ndarray, "nr"]
    dm_halo: Float[np.ndarray, "nr"]
    dm_halo_err: Float[np.ndarray, "nr"]
    dgammat_add: Float[np.ndarray, "nr"]
    dgammat_add_err: Float[np.ndarray, "nr"]
    dgammac_add: Float[np.ndarray, "nr"]
    dgammac_add_err: Float[np.ndarray, "nr"]
    f_det_rand: float
    m_rand: float
    m_rand_err: float


@dataclass(frozen=True)
class FisherXlensBudget:
    """Mock 3x2pt Fisher parameter shifts and implied effective X_lens."""

    delta_params: Float[np.ndarray, "npar"]
    sigma_params: Float[np.ndarray, "npar"]
    delta_sigma_params: Float[np.ndarray, "npar"]
    delta_chi2: float
    delta_xlens_fixed_cosmo: float
    sigma_xlens_fixed_cosmo: float
    delta_xlens_marginalized: float
    sigma_xlens_marginalized: float


@jaxtyped(typechecker=beartype)
def _jackknife_mean_and_cov(
    jk_samples: Float[np.ndarray, "npatch nbins"],
) -> tuple[Float[np.ndarray, "nbins"], Float[np.ndarray, "nbins nbins"]]:
    """Compute leave-one-out jackknife mean and covariance across patches."""
    n_p = jk_samples.shape[0]
    if n_p < 2:
        mean = np.nanmean(jk_samples, axis=0)
        return mean, np.zeros((mean.size, mean.size), dtype=np.float64)
    if np.all(np.isfinite(jk_samples)):
        mean = np.mean(jk_samples, axis=0)
        diff = jk_samples - mean[None, :]
        cov = ((n_p - 1.0) / float(n_p)) * (diff.T @ diff)
        return mean, cov
    mean = np.full(jk_samples.shape[1], np.nan, dtype=np.float64)
    for j in range(jk_samples.shape[1]):
        fin = np.isfinite(jk_samples[:, j])
        if np.any(fin):
            mean[j] = float(np.mean(jk_samples[fin, j]))
    diff = np.where(np.isfinite(jk_samples), jk_samples - mean[None, :], 0.0)
    cov = ((n_p - 1.0) / float(n_p)) * (diff.T @ diff)
    return mean, cov


@jaxtyped(typechecker=beartype)
def compute_jackknife_boost_decomposition(
    theta_arcmin: Float[np.ndarray, "nbins"],
    dd_ground_jk: Float[np.ndarray, "npatch nbins"],
    dr_ground_jk: Float[np.ndarray, "npatch nbins"],
    dd_space_jk: Float[np.ndarray, "npatch nbins"],
    dr_space_jk: Float[np.ndarray, "npatch nbins"],
    *,
    norm_ground_jk: Float[np.ndarray, "npatch"] | None = None,
    norm_space_jk: Float[np.ndarray, "npatch"] | None = None,
    eps: float = 1e-12,
) -> BoostObscurationResult:
    """Decompose ground vs space-resolved radial density ratios using patch jackknife.

    Each row ``p`` of ``dd_*_jk`` / ``dr_*_jk`` is the leave-one-out pair-weight sum
    excluding sky patch ``p``. If ``norm_*_jk`` is provided, it is the ratio
    ``(sum w_R / sum w_L)`` for leave-one-out patch ``p``; otherwise ``dd_*_jk`` and
    ``dr_*_jk`` are assumed already normalized so ``B = dd / dr``.
    """
    n_p, _ = dd_ground_jk.shape
    ng = np.ones(n_p, dtype=np.float64) if norm_ground_jk is None else np.asarray(norm_ground_jk, dtype=np.float64)
    ns = np.ones(n_p, dtype=np.float64) if norm_space_jk is None else np.asarray(norm_space_jk, dtype=np.float64)

    b_g_jk = np.where(dr_ground_jk > eps, (dd_ground_jk / np.maximum(dr_ground_jk, eps)) * ng[:, None], np.nan)
    b_s_jk = np.where(dr_space_jk > eps, (dd_space_jk / np.maximum(dr_space_jk, eps)) * ns[:, None], np.nan)
    valid_ratio = np.isfinite(b_g_jk) & np.isfinite(b_s_jk) & (b_s_jk > 1e-4)
    ratio_jk = np.where(valid_ratio, b_g_jk / np.where(valid_ratio, b_s_jk, 1.0), np.nan)
    obs_jk = 1.0 - ratio_jk
    phys_jk = b_s_jk - 1.0

    b_g, cov_bg = _jackknife_mean_and_cov(b_g_jk)
    b_s, cov_bs = _jackknife_mean_and_cov(b_s_jk)
    phys, cov_phys = _jackknife_mean_and_cov(phys_jk)
    ratio, cov_ratio = _jackknife_mean_and_cov(ratio_jk)
    obs, cov_obs = _jackknife_mean_and_cov(obs_jk)

    return BoostObscurationResult(
        theta_arcmin=np.asarray(theta_arcmin, dtype=np.float64),
        b_ground=b_g,
        b_ground_err=np.sqrt(np.maximum(np.diag(cov_bg), 0.0)),
        b_space=b_s,
        b_space_err=np.sqrt(np.maximum(np.diag(cov_bs), 0.0)),
        physical_boost=phys,
        physical_boost_err=np.sqrt(np.maximum(np.diag(cov_phys), 0.0)),
        ratio_ground_to_space=ratio,
        ratio_err=np.sqrt(np.maximum(np.diag(cov_ratio), 0.0)),
        obscuration=obs,
        obscuration_err=np.sqrt(np.maximum(np.diag(cov_obs), 0.0)),
        cov_obscuration=cov_obs,
    )


@jaxtyped(typechecker=beartype)
def project_tangential_cross_shear(
    e1: Float[np.ndarray, "n"],
    e2: Float[np.ndarray, "n"],
    phi_rad: Float[np.ndarray, "n"],
) -> tuple[Float[np.ndarray, "n"], Float[np.ndarray, "n"]]:
    """Project Cartesian (e1, e2) into lens-centric tangential and cross components.

    Here ``phi_rad`` is the position angle of the source relative to the lens
    measured counter-clockwise from the +x (e1 > 0) axis. Tangential shear is
    positive for elongation perpendicular to the lens-source separation vector:

        e_t = -(e1 * cos(2 phi) + e2 * sin(2 phi))
        e_x =  (e1 * sin(2 phi) - e2 * cos(2 phi))
    """
    c2 = np.cos(2.0 * phi_rad)
    s2 = np.sin(2.0 * phi_rad)
    e_t = -(e1 * c2 + e2 * s2)
    e_x = e1 * s2 - e2 * c2
    return e_t, e_x


@jaxtyped(typechecker=beartype)
def summarize_balrog_lens_halo_response(
    theta_arcsec: Float[np.ndarray, "nr"],
    det_halo: Bool[np.ndarray, "ntiles nr npairs"],
    det_rand: Bool[np.ndarray, "ntiles nrand"],
    gamma_t_plus: Float[np.ndarray, "ntiles nr npairs"],
    gamma_t_minus: Float[np.ndarray, "ntiles nr npairs"],
    gamma_t_zero: Float[np.ndarray, "ntiles nr npairs"],
    gamma_x_zero: Float[np.ndarray, "ntiles nr npairs"],
    gamma_rand_plus: Float[np.ndarray, "ntiles nrand"],
    gamma_rand_minus: Float[np.ndarray, "ntiles nrand"],
    *,
    g_step: float = 0.02,
) -> HaloShearBinSummary:
    """Summarize Balrog lens-halo completeness, multiplicative bias shift, and
    tangential/cross additive shear leakage with leave-one-tile-out jackknife errors.

    Inputs ``gamma_t_plus`` / ``gamma_t_minus`` are already response-calibrated
    shear estimates (e.g. ``e_1 / R``) on the ``+g_step`` and ``-g_step`` CRN arms
    (averaged across 90-deg rotated pairs). Entries where ``~det_*`` are ignored.
    """
    n_tiles, n_r, _ = det_halo.shape
    if n_tiles < 2:
        raise ValueError("Need at least 2 tiles for leave-one-tile-out jackknife.")
    if g_step <= 0.0:
        raise ValueError("g_step must be positive.")

    def _tile_m(det: np.ndarray, gp: np.ndarray, gm: np.ndarray) -> float:
        ok = det & np.isfinite(gp) & np.isfinite(gm)
        if not np.any(ok):
            return float("nan")
        ghat = 0.5 * (np.mean(gp[ok]) - np.mean(gm[ok]))
        return float(ghat / g_step - 1.0)

    def _tile_mean(det: np.ndarray, val: np.ndarray) -> float:
        ok = det & np.isfinite(val)
        if not np.any(ok):
            return float("nan")
        return float(np.mean(val[ok]))

    f_det_jk = np.empty((n_tiles, n_r), dtype=np.float64)
    f_rel_jk = np.empty((n_tiles, n_r), dtype=np.float64)
    m_halo_jk = np.empty((n_tiles, n_r), dtype=np.float64)
    dm_halo_jk = np.empty((n_tiles, n_r), dtype=np.float64)
    dgt_jk = np.empty((n_tiles, n_r), dtype=np.float64)
    dgx_jk = np.empty((n_tiles, n_r), dtype=np.float64)
    f_rand_jk = np.empty(n_tiles, dtype=np.float64)
    m_rand_jk = np.empty(n_tiles, dtype=np.float64)

    all_idx = np.arange(n_tiles)
    for t in range(n_tiles):
        keep = all_idx != t
        f_r = float(np.mean(det_rand[keep]))
        m_r = _tile_m(det_rand[keep], gamma_rand_plus[keep], gamma_rand_minus[keep])
        f_rand_jk[t] = f_r
        m_rand_jk[t] = m_r
        for ir in range(n_r):
            f_h = float(np.mean(det_halo[keep, ir, :]))
            m_h = _tile_m(det_halo[keep, ir, :], gamma_t_plus[keep, ir, :], gamma_t_minus[keep, ir, :])
            f_det_jk[t, ir] = f_h
            f_rel_jk[t, ir] = f_h / max(f_r, 1e-12)
            m_halo_jk[t, ir] = m_h
            dm_halo_jk[t, ir] = m_h - m_r
            dgt_jk[t, ir] = _tile_mean(det_halo[keep, ir, :], gamma_t_zero[keep, ir, :])
            dgx_jk[t, ir] = _tile_mean(det_halo[keep, ir, :], gamma_x_zero[keep, ir, :])

    f_det, cov_fd = _jackknife_mean_and_cov(f_det_jk)
    f_rel, cov_fr = _jackknife_mean_and_cov(f_rel_jk)
    m_halo, cov_mh = _jackknife_mean_and_cov(m_halo_jk)
    dm_halo, cov_dm = _jackknife_mean_and_cov(dm_halo_jk)
    dgt, cov_dgt = _jackknife_mean_and_cov(dgt_jk)
    dgx, cov_dgx = _jackknife_mean_and_cov(dgx_jk)

    m_rand_mean = float(np.mean(m_rand_jk))
    m_rand_err = float(np.sqrt(((n_tiles - 1.0) / float(n_tiles)) * np.sum((m_rand_jk - m_rand_mean) ** 2)))

    return HaloShearBinSummary(
        theta_arcsec=np.asarray(theta_arcsec, dtype=np.float64),
        f_det=f_det,
        f_det_err=np.sqrt(np.maximum(np.diag(cov_fd), 0.0)),
        f_det_rel=f_rel,
        f_det_rel_err=np.sqrt(np.maximum(np.diag(cov_fr), 0.0)),
        m_halo=m_halo,
        m_halo_err=np.sqrt(np.maximum(np.diag(cov_mh), 0.0)),
        dm_halo=dm_halo,
        dm_halo_err=np.sqrt(np.maximum(np.diag(cov_dm), 0.0)),
        dgammat_add=dgt,
        dgammat_add_err=np.sqrt(np.maximum(np.diag(cov_dgt), 0.0)),
        dgammac_add=dgx,
        dgammac_add_err=np.sqrt(np.maximum(np.diag(cov_dgx), 0.0)),
        f_det_rand=float(np.mean(f_rand_jk)),
        m_rand=m_rand_mean,
        m_rand_err=m_rand_err,
    )


@jaxtyped(typechecker=beartype)
def propagate_boost_obscuration_to_gammat(
    gammat_true: Float[np.ndarray, "ntheta"],
    b_space: Float[np.ndarray, "ntheta"],
    b_ground: Float[np.ndarray, "ntheta"],
    *,
    dm_halo: Float[np.ndarray, "ntheta"] | None = None,
    dgammat_add: Float[np.ndarray, "ntheta"] | None = None,
    mode: Literal[
        "uncorrected_boost",
        "obscuration_biased_boost",
        "balrog_halo_shear",
        "combined_uncorrected_boost_and_halo",
        "combined_obscuration_and_halo",
    ] = "obscuration_biased_boost",
) -> Float[np.ndarray, "ntheta"]:
    """Compute the systematic shift Delta gamma_t(theta) = gamma_t_obs - gamma_t_true.

    Modes:
    - ``uncorrected_boost``: physical clustering dilution when no boost correction
      is applied: ``gamma_t_obs = gamma_t_true / B_space``.
    - ``obscuration_biased_boost``: applying the ground-based boost factor
      ``B_ground`` to a diluted signal without correcting for lens-light obscuration:
      ``gamma_t_obs = (gamma_t_true / B_space) * B_ground``.
    - ``balrog_halo_shear``: lens-halo shear-response bias only:
      ``Delta gamma_t = dm_halo * gamma_t_true + dgammat_add``.
    - ``combined_uncorrected_boost_and_halo``: both uncorrected boost dilution and
      Balrog halo shear bias.
    - ``combined_obscuration_and_halo``: obscuration-biased boost correction plus
      Balrog halo shear bias.
    """
    dm = np.zeros_like(gammat_true) if dm_halo is None else dm_halo
    dg = np.zeros_like(gammat_true) if dgammat_add is None else dgammat_add
    bs = np.maximum(b_space, 1e-6)
    bg = np.maximum(b_ground, 1e-6)

    if mode == "uncorrected_boost":
        return gammat_true * (1.0 / bs - 1.0)
    if mode == "obscuration_biased_boost":
        return gammat_true * (bg / bs - 1.0)
    if mode == "balrog_halo_shear":
        return dm * gammat_true + dg
    if mode == "combined_uncorrected_boost_and_halo":
        return gammat_true * ((1.0 + dm) / bs - 1.0) + dg
    if mode == "combined_obscuration_and_halo":
        return gammat_true * ((1.0 + dm) * (bg / bs) - 1.0) + dg
    raise ValueError(f"Unknown mode: {mode}")


@jaxtyped(typechecker=beartype)
def compute_fisher_cosmology_and_xlens_shift(
    delta_dv: Float[np.ndarray, "nd"],
    jacobian: Float[np.ndarray, "nd npar"],
    inv_cov: Float[np.ndarray, "nd nd"],
    gt_mask: Bool[np.ndarray, "nd"],
    dv_fid: Float[np.ndarray, "nd"],
    *,
    prior_prec: Float[np.ndarray, "npar npar"] | None = None,
) -> FisherXlensBudget:
    """Propagate a systematic data-vector shift into Fisher parameter biases and
    implied effective X_lens (both at fixed cosmology and marginalized over all
    cosmology + nuisance parameters).
    """
    n_par = jacobian.shape[1]
    fisher = jacobian.T @ inv_cov @ jacobian
    if prior_prec is not None:
        fisher = fisher + prior_prec
    cov_par = np.linalg.inv(fisher)
    rhs = jacobian.T @ (inv_cov @ delta_dv)
    delta_par = cov_par @ rhs
    sigma_par = np.sqrt(np.maximum(np.diag(cov_par), 0.0))
    delta_sigma = delta_par / np.maximum(sigma_par, 1e-30)
    delta_chi2 = float(delta_dv @ inv_cov @ delta_dv)

    # Fixed-cosmology X_lens template: d(dv)/dX_lens = gamma_t_fid on gt_mask, 0 elsewhere
    t_xlens = np.where(gt_mask, dv_fid, 0.0)
    f_xx = float(t_xlens @ inv_cov @ t_xlens)
    if f_xx > 0.0:
        dxlens_fixed = float((t_xlens @ inv_cov @ delta_dv) / f_xx)
        sxlens_fixed = float(1.0 / np.sqrt(f_xx))
    else:
        dxlens_fixed = 0.0
        sxlens_fixed = float("nan")

    # Jointly marginalized [params, X_lens] Fisher matrix
    j_aug = np.column_stack([jacobian, t_xlens])
    f_aug = j_aug.T @ inv_cov @ j_aug
    if prior_prec is not None:
        p_aug = np.zeros((n_par + 1, n_par + 1), dtype=np.float64)
        p_aug[:n_par, :n_par] = prior_prec
        f_aug = f_aug + p_aug
    cov_aug = np.linalg.inv(f_aug)
    rhs_aug = j_aug.T @ (inv_cov @ delta_dv)
    delta_aug = cov_aug @ rhs_aug
    dxlens_marg = float(delta_aug[-1])
    sxlens_marg = float(np.sqrt(max(float(cov_aug[-1, -1]), 0.0)))

    return FisherXlensBudget(
        delta_params=delta_par,
        sigma_params=sigma_par,
        delta_sigma_params=delta_sigma,
        delta_chi2=delta_chi2,
        delta_xlens_fixed_cosmo=dxlens_fixed,
        sigma_xlens_fixed_cosmo=sxlens_fixed,
        delta_xlens_marginalized=dxlens_marg,
        sigma_xlens_marginalized=sxlens_marg,
    )
