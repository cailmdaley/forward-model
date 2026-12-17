"""Unified 3D full-shape P_ell(k) + 2D 3x2pt + beyond-2pt mirror and 3D-2D cross-covariance.

Connects `narcissus.nbody`, `narcissus.beyond2pt`, `narcissus.fullshape.joint`,
and `narcissus.population_mirror` on shared 3D particle-mesh realizations so that
the exact same 3D density field generates BOTH:

1. 3D redshift-space galaxy power spectrum multipoles P_0(k), P_2(k) (with exact
   Kaiser + nonlinear PM velocity-dispersion RSD along the survey line of sight),
2. 2D tomographic lensing convergence, galaxy-galaxy lensing, and beyond-2pt
   statistics on the curved-sky UNIONS x DESI/LSx overlap lightcone.

Provides:
- `pm_redshift_space_multipoles`: pure-JAX 3D P_0(k), P_2(k) from `nbody.pm_particles`
- `analytic_cross_cov_pk3d_cl2d`: analytic Gaussian transverse (k_par = 0) Wick
  cross-covariance between 3D P_ell(k) and 2D C_L^{g kappa}, C_L^{kappa kappa}
- `ssc_variance_sphere` and `ssc_covariance_3d2d`: Takada & Hu (2013) super-sample
  covariance (SSC) coupling 3D P_ell(k) and 2D lensing / beyond-2pt
- `assemble_joint_3d2d_covariance`: PSD-verified assembly comparing block-diagonal,
  analytic Gaussian, empirical N-body (Ledoit-Wolf / Hartlap), empirical + SSC,
  and shuffled-seed null controls
- `joint_fisher_and_bias`: full joint Fisher matrix & linear bias without
  block-diagonal factorization
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.fullshape import joint


def _cic_window_1d(k_1d: jax.Array, cell: float) -> jax.Array:
    """1D cloud-in-cell assignment window sinc(k * cell / 2)^2."""
    x = 0.5 * k_1d * cell
    return jnp.where(jnp.abs(x) < 1e-6, 1.0 - (x**2) / 3.0, (jnp.sin(x) / jnp.where(jnp.abs(x) < 1e-6, 1.0, x)) ** 2)


def pm_redshift_space_multipoles(
    cosmo: theory.Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    z_eff: float,
    los_vec: Sequence[float] | jax.Array,
    b1: float,
    k_edges: Sequence[float] | np.ndarray,
    nbar_3d: float | None = None,
    key: jax.Array | None = None,
    a_init: float = 0.1,
    n_steps: int = 6,
    mesh_factor: int = 2,
    n_grid: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Measure 3D redshift-space galaxy P_0(k), P_2(k) from the same PM field as `pm_shells`.

    Evolves `delta` to `a_final = 1 / (1 + z_eff)` via `nbody.pm_particles`, constructs
    the biased redshift-space galaxy density contrast
        delta_g^s = (b1 - 1) * delta_m^{real} + delta_m^{RSD},
    which reproduces exact linear Kaiser RSD `(b1 + f mu^2) delta_m` plus nonlinear
    PM fingers-of-god velocity dispersion, deconvolves the CIC window, optionally adds
    real-space Gaussian shot noise with power `1 / nbar_3d`, and bins `P_0(k)` and
    `P_2(k)` along unit line-of-sight vector `los_vec`.

    Returns `(k_centers, p0, p2)` in `Mpc^-1` and `Mpc^3`.
    """
    n_part = int(delta.shape[0])
    ng = int(n_grid) if n_grid is not None else n_part
    a_final = 1.0 / (1.0 + float(z_eff))
    bg = nbody.background(cosmo)

    x, p = nbody.pm_particles(
        cosmo,
        delta,
        box_size=float(box_size),
        a_final=a_final,
        a_init=float(a_init),
        n_steps=int(n_steps),
        mesh_factor=int(mesh_factor),
    )

    los = jnp.asarray(los_vec, dtype=x.dtype)
    los = los / jnp.maximum(jnp.linalg.norm(los), 1e-12)

    # Exact comoving RSD displacement: p = a^2 E dx/dln a => ds_par = (p . los) / (a^2 E)
    e_a = bg.at(bg.e, jnp.asarray(a_final, dtype=jnp.float64))
    denom = jnp.asarray(a_final * a_final, dtype=x.dtype) * e_a.astype(x.dtype)
    ds_par = jnp.sum(p * los[None, :], axis=-1) / denom
    x_rsd = x + ds_par[:, None] * los[None, :]

    cell = float(box_size) / ng
    ones = jnp.ones(x.shape[0], dtype=x.dtype)
    mean_per_cell = jnp.asarray((n_part / ng) ** 3, dtype=x.dtype)

    rho_real = nbody._cic_paint(x, ones, ng, cell).reshape(ng, ng, ng) / mean_per_cell - 1.0
    rho_rsd = nbody._cic_paint(x_rsd, ones, ng, cell).reshape(ng, ng, ng) / mean_per_cell - 1.0
    delta_g = (jnp.asarray(b1, dtype=x.dtype) - 1.0) * rho_real + rho_rsd

    p_shot = 0.0
    if nbar_3d is not None and float(nbar_3d) > 0.0:
        p_shot = 1.0 / float(nbar_3d)
        if key is not None:
            v_cell = cell**3
            sig_cell = math.sqrt(p_shot / v_cell)
            delta_g = delta_g + jnp.asarray(sig_cell, dtype=x.dtype) * jax.random.normal(
                key, (ng, ng, ng), dtype=x.dtype
            )

    # 3D rfftn and CIC deconvolution
    dk = jnp.fft.rfftn(delta_g.astype(jnp.float64))
    kx = 2.0 * math.pi * jnp.fft.fftfreq(ng, d=cell)
    ky = 2.0 * math.pi * jnp.fft.fftfreq(ng, d=cell)
    kz = 2.0 * math.pi * jnp.fft.rfftfreq(ng, d=cell)

    wx = _cic_window_1d(kx, cell)[:, None, None]
    wy = _cic_window_1d(ky, cell)[None, :, None]
    wz = _cic_window_1d(kz, cell)[None, None, :]
    w_cic = jnp.maximum(wx * wy * wz, 1e-3)
    dk_deconv = dk / w_cic

    # Power per mode in Mpc^3
    v_box = float(box_size) ** 3
    pk_3d = (v_box / (float(ng) ** 6)) * (jnp.abs(dk_deconv) ** 2)

    # Mode multiplicity for rfftn along last axis (kz = 0 and Nyquist have weight 1, others 2)
    mult_z = jnp.full(kz.shape, 2.0, dtype=jnp.float64)
    mult_z = mult_z.at[0].set(1.0)
    if ng % 2 == 0:
        mult_z = mult_z.at[-1].set(1.0)
    mult = jnp.broadcast_to(mult_z[None, None, :], pk_3d.shape)

    k_mag = jnp.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    los64 = los.astype(jnp.float64)
    k_dot_los = (
        kx[:, None, None] * los64[0]
        + ky[None, :, None] * los64[1]
        + kz[None, None, :] * los64[2]
    )
    mu = jnp.where(k_mag > 0.0, k_dot_los / jnp.where(k_mag > 0.0, k_mag, 1.0), 0.0)
    l2 = 0.5 * (3.0 * mu * mu - 1.0)

    edges = np.asarray(k_edges, dtype=np.float64)
    n_bins = edges.size - 1
    k_centers = 0.5 * (edges[:-1] + edges[1:])

    # Assign each Fourier mode to a k-bin
    bin_idx = jnp.digitize(k_mag.ravel(), jnp.asarray(edges, dtype=jnp.float64)) - 1
    valid = (k_mag.ravel() > 0.0) & (bin_idx >= 0) & (bin_idx < n_bins)
    safe_idx = jnp.where(valid, bin_idx, 0)
    w_mode = jnp.where(valid, mult.ravel(), 0.0)
    p_flat = pk_3d.ravel()
    l2_flat = l2.ravel()

    n_modes = jnp.zeros(n_bins, dtype=jnp.float64).at[safe_idx].add(w_mode)
    sum_p0 = jnp.zeros(n_bins, dtype=jnp.float64).at[safe_idx].add(w_mode * p_flat)
    sum_p2 = jnp.zeros(n_bins, dtype=jnp.float64).at[safe_idx].add(w_mode * p_flat * l2_flat)

    denom_modes = jnp.maximum(n_modes, 1.0)
    p0 = sum_p0 / denom_modes - p_shot
    p2 = 5.0 * (sum_p2 / denom_modes)
    return jnp.asarray(k_centers, dtype=jnp.float64), p0, p2


def lensing_kernel_chi(
    cosmo: theory.Cosmology,
    z_grid: np.ndarray,
    nz_src: np.ndarray,
    chi_eval: float,
) -> float:
    """Compute weak-lensing efficiency W_kappa(chi) in Mpc^-1 at comoving distance `chi_eval`."""
    z_arr = np.asarray(z_grid, dtype=np.float64)
    nz_arr = np.asarray(nz_src, dtype=np.float64)
    nz_norm = nz_arr / max(float(np.trapezoid(nz_arr, z_arr)), 1e-30)

    bg = nbody.background(cosmo)
    chi_grid = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_arr)), dtype=np.float64)
    a_eval = float(bg.a_of_chi(jnp.asarray(chi_eval)))
    # Integrate int_{chi_eval}^inf dz n(z) (chi(z) - chi_eval) / chi(z)
    mask = chi_grid > chi_eval
    if not np.any(mask):
        return 0.0
    integrand = np.where(mask, nz_norm * (chi_grid - chi_eval) / np.maximum(chi_grid, 1e-12), 0.0)
    q_int = float(np.trapezoid(integrand, z_arr))
    c_km_s = 299792.458
    h0_mpc = 100.0 * float(cosmo.h) / c_km_s  # Mpc^-1
    return 1.5 * float(cosmo.omega_m) * (h0_mpc**2) * (chi_eval / max(a_eval, 1e-6)) * q_int


def analytic_cross_cov_pk3d_cl2d(
    params: joint.JointParams,
    *,
    k_edges: np.ndarray,
    ell_edges_gk: np.ndarray,
    ell_edges_kk: np.ndarray,
    z_eff: float,
    z_lo: float,
    z_hi: float,
    z_grid: np.ndarray,
    nz_src_bins: np.ndarray,
    area_3d_deg2: float,
    area_2d_src_deg2: float,
    area_overlap_deg2: float,
    nbar_3d: float,
    ells_3d: Sequence[int] = (0, 2),
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic Gaussian transverse (k_par = 0) cross-covariance between 3D P_ell(k) and 2D C_L.

    Returns
    -------
    cov_pk_gk : ndarray, shape `(len(ells_3d) * n_k, n_src * n_ell_gk)`
        Cross-covariance `Cov(P_ell(k), C_L^{g_a kappa_s})` for lens bin `a`
        across all source bins `s = 0..n_src-1` and `ell_edges_gk` bins.
    cov_pk_kk : ndarray, shape `(len(ells_3d) * n_k, n_src_pairs * n_ell_kk)`
        Cross-covariance `Cov(P_ell(k), C_L^{kappa_s kappa_s'})` for all upper-triangular
        source pairs `(s, s')` and `ell_edges_kk` bins.
    """
    cosmo = params.cosmo
    chi_lo = float(theory.comoving_distance(cosmo, jnp.asarray(z_lo)))
    chi_hi = float(theory.comoving_distance(cosmo, jnp.asarray(z_hi)))
    chi_eff = float(theory.comoving_distance(cosmo, jnp.asarray(z_eff)))
    dchi = max(chi_hi - chi_lo, 1.0)

    sr_per_deg2 = (math.pi / 180.0) ** 2
    omega_3d = float(area_3d_deg2) * sr_per_deg2
    omega_src = float(area_2d_src_deg2) * sr_per_deg2
    omega_ov = float(area_overlap_deg2) * sr_per_deg2
    v_3d = (omega_3d / 3.0) * (chi_hi**3 - chi_lo**3)
    f_ov_gk = omega_ov / max(omega_3d, 1e-30)
    f_ov_kk = omega_ov / max(math.sqrt(omega_3d * omega_src), 1e-30)

    k_e = np.asarray(k_edges, dtype=np.float64)
    k_c = 0.5 * (k_e[:-1] + k_e[1:])
    dk = np.diff(k_e)
    n_k = k_c.size
    n_ell3 = len(ells_3d)

    k_j = jnp.asarray(k_c, dtype=jnp.float64)
    f_out = float(params.photoz.f_out)
    p_gg_mu0 = np.asarray(joint.galaxy_auto_power_3d(params, k_j, z_eff, matter_type="cb"), dtype=np.float64)
    p_gg_eff = p_gg_mu0 * ((1.0 - f_out) ** 2) + 1.0 / float(nbar_3d)
    p_gm = np.asarray(joint.galaxy_matter_power_3d(params, k_j, z_eff, matter_type="total"), dtype=np.float64) * (
        1.0 - f_out
    )

    n_modes_3d = v_3d * (k_c**2) * dk / (2.0 * math.pi * math.pi)
    l_zero = {0: 1.0, 2: -0.5, 4: 0.375}

    n_src = int(nz_src_bins.shape[0])
    w_kappas = np.array([lensing_kernel_chi(cosmo, z_grid, nz_src_bins[s], chi_eff) for s in range(n_src)])

    # 1) P_ell(k) x C_L^{g kappa}
    l_gk = np.asarray(ell_edges_gk, dtype=np.float64)
    n_lgk = l_gk.size - 1
    cov_pk_gk = np.zeros((n_ell3 * n_k, n_src * n_lgk), dtype=np.float64)
    for j in range(n_lgk):
        l0, l1 = float(l_gk[j]), float(l_gk[j + 1])
        n_2d_j = omega_ov * (l1**2 - l0**2) / (4.0 * math.pi)
        k_l0, k_l1 = l0 / chi_eff, l1 / chi_eff
        for i in range(n_k):
            lo = max(float(k_e[i]), k_l0)
            hi = min(float(k_e[i + 1]), k_l1)
            if hi <= lo:
                continue
            n_2d_ov = omega_ov * ((hi * chi_eff) ** 2 - (lo * chi_eff) ** 2) / (4.0 * math.pi)
            geom = (n_2d_ov / max(n_modes_3d[i] * n_2d_j, 1e-30)) * 2.0 * f_ov_gk
            for s in range(n_src):
                base = geom * p_gg_eff[i] * (w_kappas[s] / (chi_eff**2)) * p_gm[i]
                for a_idx, ell in enumerate(ells_3d):
                    cov_pk_gk[a_idx * n_k + i, s * n_lgk + j] = (2 * ell + 1) * l_zero[int(ell)] * base

    # 2) P_ell(k) x C_L^{kappa kappa}
    l_kk = np.asarray(ell_edges_kk, dtype=np.float64)
    n_lkk = l_kk.size - 1
    pairs_kk = [(s1, s2) for s1 in range(n_src) for s2 in range(s1, n_src)]
    cov_pk_kk = np.zeros((n_ell3 * n_k, len(pairs_kk) * n_lkk), dtype=np.float64)
    for j in range(n_lkk):
        l0, l1 = float(l_kk[j]), float(l_kk[j + 1])
        n_2d_j = omega_src * (l1**2 - l0**2) / (4.0 * math.pi)
        k_l0, k_l1 = l0 / chi_eff, l1 / chi_eff
        for i in range(n_k):
            lo = max(float(k_e[i]), k_l0)
            hi = min(float(k_e[i + 1]), k_l1)
            if hi <= lo:
                continue
            n_2d_ov = omega_ov * ((hi * chi_eff) ** 2 - (lo * chi_eff) ** 2) / (4.0 * math.pi)
            geom = (n_2d_ov / max(n_modes_3d[i] * n_2d_j, 1e-30)) * 2.0 * f_ov_kk
            for p_idx, (s1, s2) in enumerate(pairs_kk):
                base = geom * (w_kappas[s1] * w_kappas[s2] * dchi / (chi_eff**2)) * (p_gm[i] ** 2)
                for a_idx, ell in enumerate(ells_3d):
                    cov_pk_kk[a_idx * n_k + i, p_idx * n_lkk + j] = (2 * ell + 1) * l_zero[int(ell)] * base

    return cov_pk_gk, cov_pk_kk


def ssc_variance_sphere(cosmo: theory.Cosmology, v_eff_mpc3: float, z_eff: float) -> float:
    """Linear super-sample density variance sigma_b^2(V, z) for a spherical top-hat of volume V."""
    r_sph = (3.0 * float(v_eff_mpc3) / (4.0 * math.pi)) ** (1.0 / 3.0)
    k = np.geomspace(1e-4, 2.0 / max(r_sph, 1.0) * 50.0, 512)
    pk = np.asarray(theory.linear_matter_power(cosmo, jnp.asarray(k, dtype=jnp.float64), float(z_eff)), dtype=np.float64)
    x = k * r_sph
    w_th = np.where(x < 1e-4, 1.0 - (x**2) / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / (x**3))
    integrand = (k**2) * pk * (w_th**2) / (2.0 * math.pi * math.pi)
    return float(np.trapezoid(integrand, k))


def ssc_covariance_3d2d(
    d_2d_mean: np.ndarray,
    d_3d_mean: np.ndarray,
    *,
    sigma_b2: float,
    resp_2d_scale: float = 2.0,
    resp_3d_scale: float = 2.2,
    b2pt_slice: slice | None = None,
    resp_b2pt_scale: float = 1.5,
) -> np.ndarray:
    """Takada & Hu (2013) rank-1 super-sample covariance (SSC) coupling 2D and 3D observables.

    Uses standard beat-coupling + halo-sample-variance response amplitudes:
      - `d ln P_ell / d delta_b ~ 2.2` (Li, Hu & Takada 2014; ~68/21 - 1/3 - dlnP/dlnk ~ 2.2)
      - `d ln C_ell / d delta_b ~ 2.0` (projected lensing & GGL response)
      - `d O_b2pt / d delta_b ~ resp_b2pt_scale * O_b2pt` (beyond-2pt non-Gaussian response)
    Returns a PSD `(n_2d + n_3d, n_2d + n_3d)` matrix `sigma_b2 * r @ r.T`.
    """
    r_2d = resp_2d_scale * np.asarray(d_2d_mean, dtype=np.float64).copy()
    if b2pt_slice is not None:
        r_2d[b2pt_slice] = resp_b2pt_scale * np.asarray(d_2d_mean[b2pt_slice], dtype=np.float64)
    r_3d = resp_3d_scale * np.asarray(d_3d_mean, dtype=np.float64)
    r = np.concatenate([r_2d, r_3d], axis=0)
    return float(sigma_b2) * np.outer(r, r)


def ledoit_wolf_corr(r: np.ndarray, n_samples: int) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf linear shrinkage of a correlation matrix toward the identity."""
    p = r.shape[0]
    tr_r2 = float(np.sum(r**2))
    tr_r_sq = float(np.trace(r) ** 2)
    num = (1.0 - 2.0 / p) * tr_r2 + tr_r_sq
    den = (n_samples + 1.0 - 2.0 / p) * (tr_r2 - tr_r_sq / p)
    rho = float(np.clip(num / max(den, 1e-30), 0.0, 1.0))
    return (1.0 - rho) * r + rho * np.eye(p), rho


@dataclass(frozen=True)
class JointCovarianceResult:
    """Assembled joint 2D+3D covariance and precision matrix with conditioning diagnostics."""

    cov: np.ndarray
    prec: np.ndarray
    mode: str
    min_eig: float
    cond_number: float
    shrinkage_rho: float
    hartlap_factor: float
    max_abs_cross_r: float
    rms_cross_r: float


def assemble_joint_3d2d_covariance(
    mocks_2d: np.ndarray,
    mocks_3d: np.ndarray,
    cov_3d_analytic: np.ndarray,
    *,
    mode: str = "empirical_lw",
    cov_cross_analytic: np.ndarray | None = None,
    cov_ssc: np.ndarray | None = None,
    shuffle_seed: int = 12345,
    cross_shrinkage: float | None = None,
    use_hartlap_2d: bool = True,
) -> JointCovarianceResult:
    """Assemble a PSD-verified joint `(2D, 3D)` covariance and precision matrix.

    Parameters
    ----------
    mocks_2d : `(N, n_2d)` empirical N-body 2D realizations.
    mocks_3d : `(N, n_3d)` empirical N-body 3D realizations from the SAME `delta` fields.
    cov_3d_analytic : `(n_3d, n_3d)` exact-volume analytic 3D covariance from `fullshape.joint`.
    mode : one of:
        - `"block_diag"`: zero 3D-2D cross-covariance (Wave 5 baseline).
        - `"analytic_gauss"`: analytic Gaussian transverse (k_par = 0) cross-covariance.
        - `"empirical_lw"`: Ledoit-Wolf shrunk empirical N-body correlation structure,
          with 2D variances from N-body and 3D variances scaled to exact `cov_3d_analytic`.
        - `"empirical_lw_ssc"`: `"empirical_lw"` plus Takada & Hu SSC covariance `cov_ssc`.
        - `"empirical_raw"`: unshrunk empirical cross-block (with PSD floor if needed).
        - `"shuffled_null"`: randomly permutes 3D mock indices relative to 2D to measure
          spurious finite-mock noise bias at matched dimension and shrinkage.
    """
    n_mocks, n_2d = mocks_2d.shape
    n_3d = mocks_3d.shape[1]
    assert mocks_3d.shape[0] == n_mocks, "mocks_2d and mocks_3d must have same N"

    # 2D empirical correlation + variances
    std_2d = np.maximum(np.std(mocks_2d, axis=0, ddof=1), 1e-30)
    z_2d = (mocks_2d - np.mean(mocks_2d, axis=0, keepdims=True)) / std_2d
    r_22 = (z_2d.T @ z_2d) / (n_mocks - 1)
    r_22_lw, rho_22 = ledoit_wolf_corr(r_22, n_mocks)

    # 3D analytic variances & correlation
    std_3d_an = np.sqrt(np.maximum(np.diag(cov_3d_analytic), 1e-30))
    r_33_an = (cov_3d_analytic / std_3d_an[:, None]) / std_3d_an[None, :]

    # 3D empirical standardized realizations (optionally shuffled for null control)
    m3 = mocks_3d
    if mode == "shuffled_null":
        rng = np.random.default_rng(int(shuffle_seed))
        m3 = mocks_3d[rng.permutation(n_mocks)]
    std_3d_emp = np.maximum(np.std(m3, axis=0, ddof=1), 1e-30)
    z_3d = (m3 - np.mean(m3, axis=0, keepdims=True)) / std_3d_emp
    r_23_emp = (z_2d.T @ z_3d) / (n_mocks - 1)  # (n_2d, n_3d)

    # Full empirical correlation for joint LW shrinkage coefficient
    z_all = np.concatenate([z_2d, z_3d], axis=1)
    r_all_emp = (z_all.T @ z_all) / (n_mocks - 1)
    _, rho_all = ledoit_wolf_corr(r_all_emp, n_mocks)

    rho_used = float(rho_22)
    hartlap = max((n_mocks - n_2d - 2.0) / (n_mocks - 1.0), 0.05) if use_hartlap_2d else 1.0

    if mode == "block_diag":
        cov_22 = (r_22_lw * std_2d[:, None]) * std_2d[None, :] if not use_hartlap_2d else (
            (r_22 * std_2d[:, None]) * std_2d[None, :]
        )
        cov_23 = np.zeros((n_2d, n_3d), dtype=np.float64)
        cov = np.block([[cov_22, cov_23], [cov_23.T, cov_3d_analytic]])
        r_cross = np.zeros((n_2d, n_3d), dtype=np.float64)
    elif mode == "analytic_gauss":
        assert cov_cross_analytic is not None, "cov_cross_analytic required for analytic_gauss"
        cov_22 = (r_22_lw * std_2d[:, None]) * std_2d[None, :] if not use_hartlap_2d else (
            (r_22 * std_2d[:, None]) * std_2d[None, :]
        )
        cov_23 = np.asarray(cov_cross_analytic, dtype=np.float64)
        cov = np.block([[cov_22, cov_23], [cov_23.T, cov_3d_analytic]])
        r_cross = (cov_23 / std_2d[:, None]) / std_3d_an[None, :]
    elif mode in ("empirical_lw", "empirical_lw_ssc", "shuffled_null", "empirical_raw"):
        # Keep the 2D auto-block identical (`r_22_lw` with `rho_22`) across all LW modes so that
        # shrinkage-level differences are never conflated with the physical 3D-2D cross-covariance.
        if mode == "empirical_raw":
            r_22_use = r_22
            r_23_use = r_23_emp
            rho_used = 0.0
        else:
            r_22_use = r_22_lw
            rho_used = float(rho_22)
            # Soft-threshold empirical cross-correlations at 1.5 / sqrt(N) to suppress finite-N noise
            # while preserving the physical transverse & non-Gaussian 3D-2D signal (unless cross_shrinkage is set).
            if cross_shrinkage is not None:
                r_23_use = (1.0 - float(cross_shrinkage)) * r_23_emp
            else:
                tau = 1.5 / math.sqrt(float(n_mocks))
                r_23_use = np.sign(r_23_emp) * np.maximum(np.abs(r_23_emp) - tau, 0.0)
        # Use exact-volume 3D analytic correlation on the 3D auto-block + matched 2D & 3D-2D blocks
        r_joint = np.block([[r_22_use, r_23_use], [r_23_use.T, r_33_an]])
        r_joint = 0.5 * (r_joint + r_joint.T)
        # Ensure strict PSD if combining analytic 3D auto-block with empirical cross-block
        evals, evecs = np.linalg.eigh(r_joint)
        min_ev_floor = 1e-3
        if float(np.min(evals)) < min_ev_floor:
            evals_clip = np.maximum(evals, min_ev_floor)
            r_joint = (evecs * evals_clip[None, :]) @ evecs.T
            d_norm = np.sqrt(np.maximum(np.diag(r_joint), 1e-30))
            r_joint = (r_joint / d_norm[:, None]) / d_norm[None, :]
        std_joint = np.concatenate([std_2d, std_3d_an], axis=0)
        cov = (r_joint * std_joint[:, None]) * std_joint[None, :]
        if mode == "empirical_lw_ssc":
            assert cov_ssc is not None, "cov_ssc required for empirical_lw_ssc"
            cov = cov + np.asarray(cov_ssc, dtype=np.float64)
        r_cross = r_23_use
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    cov = 0.5 * (cov + cov.T)
    std_tot = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    r_tot = (cov / std_tot[:, None]) / std_tot[None, :]
    r_tot = 0.5 * (r_tot + r_tot.T)
    eigs = np.linalg.eigvalsh(r_tot)
    min_eig = float(np.min(eigs))
    cond = float(np.max(eigs) / max(min_eig, 1e-30))

    r_inv = np.linalg.pinv(r_tot, rcond=1e-10)
    # Apply Hartlap correction only to the 2D-only unshrunk modes; LW-shrunk modes use hartlap=1.0
    if mode in ("block_diag", "analytic_gauss") and use_hartlap_2d:
        # Scale 2D block precision by Hartlap while keeping analytic 3D precision unpenalized
        scale_vec = np.concatenate([np.full(n_2d, math.sqrt(hartlap)), np.ones(n_3d)])
        r_inv = r_inv * np.outer(scale_vec, scale_vec)
    elif mode == "empirical_raw":
        hartlap = max((n_mocks - (n_2d + n_3d) - 2.0) / (n_mocks - 1.0), 0.05)
        r_inv = hartlap * r_inv
    else:
        hartlap = 1.0

    prec = (r_inv / std_tot[:, None]) / std_tot[None, :]
    prec = 0.5 * (prec + prec.T)
    return JointCovarianceResult(
        cov=cov,
        prec=prec,
        mode=mode,
        min_eig=min_eig,
        cond_number=cond,
        shrinkage_rho=rho_used,
        hartlap_factor=hartlap,
        max_abs_cross_r=float(np.max(np.abs(r_cross))) if r_cross.size else 0.0,
        rms_cross_r=float(np.sqrt(np.mean(r_cross**2))) if r_cross.size else 0.0,
    )


def joint_fisher_and_bias(
    jac: np.ndarray,
    prec: np.ndarray,
    param_names: Sequence[str],
    priors: dict[str, float | None],
    delta_d: np.ndarray | None = None,
    s8_name: str = "S_8",
    om_name: str = "Omega_m",
) -> dict:
    """Compute full joint Fisher matrix, marginalized errors, (S_8, Omega_m) FoM, and linear bias."""
    names = list(param_names)
    fisher = jac.T @ prec @ jac
    for i, p in enumerate(names):
        sig = priors.get(p)
        if sig is not None and sig > 0.0:
            fisher[i, i] += 1.0 / (float(sig) ** 2)
    fisher = 0.5 * (fisher + fisher.T)
    cov_p = np.linalg.pinv(fisher, rcond=1e-12)
    sigmas = {p: float(math.sqrt(max(cov_p[i, i], 0.0))) for i, p in enumerate(names)}

    fom = 0.0
    if s8_name in names and om_name in names:
        i_s8, i_om = names.index(s8_name), names.index(om_name)
        sub = cov_p[np.ix_([i_s8, i_om], [i_s8, i_om])]
        det = float(np.linalg.det(sub))
        fom = 1.0 / math.sqrt(max(det, 1e-30))

    out = {
        "param_names": names,
        "fisher": fisher,
        "param_cov": cov_p,
        "sigmas": sigmas,
        "fom_s8_om": float(fom),
    }
    if delta_d is not None:
        dd = np.asarray(delta_d, dtype=np.float64)
        dtheta = cov_p @ (jac.T @ (prec @ dd))
        out["bias"] = {p: float(dtheta[i]) for i, p in enumerate(names)}
        out["bias_sigma"] = {p: float(dtheta[i] / max(sigmas[p], 1e-30)) for i, p in enumerate(names)}
        out["delta_chi2"] = float(dd @ (prec @ dd))
    return out
