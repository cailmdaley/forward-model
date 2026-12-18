"""River 1 Wave 19: Tomographic 4x4 shear-response matrix ``M_ab`` and
blending-induced effective ``n(z)`` shift closure for unified UNIONS v2.2+
decoupled ``genshear`` vs ``metacal`` on Euclid DR1 Balrog.

Implements the MacCrann+22 (DES Y3) / Mau+26 (DES Y6) redshift-selective
sheared-slice Balrog formalism for UNIONS tomographic bins ``S1-S4``:

  1. **Companion Population & Redshift-Selective Shear Geometry:**
     Euclid DR1 Wide North (Delta Burst 9) unrecognized-blend fractions
     ``f_unrec(S1-S4)`` decomposed into same-``z`` co-sheared physical pairs
     (``b = a``, shearing both companion profile and separation vector) and
     cross-bin chance projections (``b != a``, shearing companion profile by
     ``gamma_b`` with unsheared separation vector).
  2. **4x4 Tomographic Shear-Response Matrix ``M_ab = d<g_a> / dgamma_b``:**
     Exact extraction from 90-deg CRN ``+-gamma_b`` slice arms with delete-1
     tile jackknife covariance, diagonal calibration ``m_a^diag = M_aa - 1``,
     uniform-shear row sum ``m_a^unif = sum_b M_ab - 1``, off-diagonal leakage
     ``M_{a != b}``, and linearity closure ``sum_b M_ab == 1 + m_a^{unif}``.
  3. **MacCrann+22 Effective ``n_eff(z)`` & ``Delta z_blend``:**
     ``n_{eff,a}(z) = sum_b M_ab n_b(z) / sum_b M_ab`` and
     ``Delta z_{blend,a} = <z>_{eff,a} - <z>_a`` with full jackknife
     uncertainties and covariance.
  4. **Mock UNIONS Cosmology Propagation:**
     Exact Fisher propagation of ``(M_ab, m_a^unif, Delta z_{blend,a}, n_{eff,a}(z))``
     into UNIONS 4,582.4 deg^2 cosmic shear and 5-bin ``frostz`` 3x2pt mock
     forecasts (using ``narcissus.cosmology.spectra.angular_cls``), quantifying
     ``(Delta S_8 / sigma, Delta Omega_m / sigma)`` under naive uniform-``m``
     only, mean-shift ``Delta z_blend`` only, and exact ``n_eff(z)`` mitigation.

Strictly Euclid DR1-only + PSF stars + synthetic/injected Balrog mocks
(ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Survey, Euclid DR1 blend, and UNIONS v2.2+ constants (strictly DR1-only)
# ---------------------------------------------------------------------------
TOMO_BINS: tuple[str, ...] = ("S1", "S2", "S3", "S4")
N_TOMO_BINS: int = 4

UNIONS_CS_AREA_DEG2: float = 4582.41
UNIONS_L14_AREA_DEG2: float = 3722.43
UNIONS_L5_AREA_DEG2: float = 3073.17
ARCMIN2_PER_SR: float = (180.0 / math.pi * 60.0) ** 2

# UNIONS SOM fiducial mean redshifts & parent densities (unions_photometry_nz.json & Wave 18)
UNIONS_SOM_MEAN_Z: tuple[float, ...] = (0.3636, 0.5621, 0.7790, 0.9992)
UNIONS_SOM_SIGMA_Z: tuple[float, ...] = (0.115, 0.125, 0.145, 0.195)
PARENT_DENSITY_PER_BIN: tuple[float, ...] = (1.30, 1.55, 1.65, 1.95)

# Delta Burst 9 Euclid DR1 Wide North (VIS < 25.0) unrecognized-blend & physical-pair fractions
DR1_F_UNREC: dict[str, float] = {
    "S1": 0.06875447749796497,
    "S2": 0.07176086439016068,
    "S3": 0.11304867903115419,
    "S4": 0.17824799624177110,
}
DR1_F_PHYS_STRICT: dict[str, float] = {
    "S1": 0.34117882509283953,
    "S2": 0.39555435315882810,
    "S3": 0.37800000000000000,
    "S4": 0.51563063884668180,
}
DR1_F_MID: dict[str, float] = {
    "S1": 0.20907469405611873,
    "S2": 0.28963772770974060,
    "S3": 0.27700000000000000,
    "S4": 0.34162432530046033,
}
# Wave 9 primary convention: f_phys_eff = f_phys_strict + 0.5 * f_mid
DR1_P_PHYS: dict[str, float] = {
    b: DR1_F_UNREC[b] * (DR1_F_PHYS_STRICT[b] + 0.5 * DR1_F_MID[b]) for b in TOMO_BINS
}
DR1_P_PROJ: dict[str, float] = {
    b: max(DR1_F_UNREC[b] - DR1_P_PHYS[b], 0.0) for b in TOMO_BINS
}

# Wave 17 real-sky held-out MegaCam PSF residual statistics (5,012 DR1-clean stars)
W17_PSF_MODELS: dict[str, dict[str, float]] = {
    "psfex_tuned": {
        "rms_e": 0.0109064,
        "rms_dT_over_T": 0.0457440,
        "optics_rms_e": 0.0008928,
        "jitter_rms_e": 0.0009650,
        "white_rms_e": 0.0088274,
        "shrinkage_slope_e": -0.0616978,
    },
    "static_res_gp8_eb_cal": {
        "rms_e": 0.0096835,
        "rms_dT_over_T": 0.0273555,
        "optics_rms_e": 0.0,
        "jitter_rms_e": 0.0008485,
        "white_rms_e": 0.0084552,
        "shrinkage_slope_e": -0.0678048,
    },
}

# Burst 12 empirical 2-color tomographic chromatic PSF fits
B12_GR_REF: float = 1.2592101097106934
B12_RI_REF: float = 0.4806244224309921
B12_CHROMATIC_2COL_TOMO: dict[str, dict[str, float]] = {
    "S1": {
        "c0": -0.0002872902241195042,
        "c1": -0.004705493795008907,
        "c2": -0.007263380931701043,
        "rms_after": 0.00236913,
    },
    "S2": {
        "c0": -0.00226169174452127,
        "c1": -0.006423390270519009,
        "c2": -0.006739765465416833,
        "rms_after": 0.00302557,
    },
    "S3": {
        "c0": -0.0069988297592979915,
        "c1": -0.007052853028685408,
        "c2": -0.014962326745649403,
        "rms_after": 0.00398805,
    },
    "S4": {
        "c0": -0.006030381854836349,
        "c1": -0.009915935460160105,
        "c2": -0.005090606287682136,
        "rms_after": 0.00353992,
    },
}

# Wave 16 empirically calibrated 9-parameter smooth weight coefficients
W16_SMOOTH_WEIGHT_PHI_GS: tuple[float, ...] = (
    -0.5491371061401981,
    -0.18994123075520225,
    0.06990398023948198,
    -0.13937190577034558,
    0.02817808368795439,
    0.14387242330760522,
    -0.21058741421312424,
    0.3365747288218996,
    -0.13359000899873794,
)

# Wave 18 Stage 1 Fix A static-galaxy Recipe B residual scatter (mas)
W18_FIXA_SCATTER_MAS: float = 1.4014654813037202
W18_FIXA_COH_MED_MAS: float = 0.2478880982886691


# ---------------------------------------------------------------------------
# Part 1: Euclid DR1 Companion Population & Redshift-Selective Shear Geometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompanionPopulationMatrix:
    """Tomographic companion probability table for primary bins ``S1-S4``."""

    p_iso: np.ndarray        # (4,) isolated probability (no unrecognized blend)
    p_phys: np.ndarray       # (4,) same-z physical companion probability (b = a)
    p_proj_mat: np.ndarray   # (4, 4) chance-projection probability P(comp in b | primary in a), 0 on diag

    @property
    def p_proj_total(self) -> np.ndarray:
        return np.sum(self.p_proj_mat, axis=1)


def build_companion_bin_probability_matrix(
    f_unrec: Mapping[str, float] | None = None,
    p_phys: Mapping[str, float] | None = None,
    parent_density: Sequence[float] = PARENT_DENSITY_PER_BIN,
) -> CompanionPopulationMatrix:
    """Build the 4x4 Euclid DR1 companion-bin assignment matrix.

    For each primary bin ``a``, a galaxy is:
      - isolated with probability ``1 - f_unrec[a]``,
      - blended with a same-``z`` co-sheared physical companion (``b = a``)
        with probability ``p_phys[a]``,
      - blended with a chance-projection companion in another bin ``b != a``
        with probability ``(f_unrec[a] - p_phys[a]) * n_b / sum_{b' != a} n_{b'}``.
    """
    fu_map = DR1_F_UNREC if f_unrec is None else f_unrec
    pp_map = DR1_P_PHYS if p_phys is None else p_phys
    dens = np.asarray(parent_density, dtype=np.float64)
    if dens.shape != (N_TOMO_BINS,) or np.any(dens <= 0.0):
        raise ValueError("parent_density must be 4 positive numbers")

    p_iso = np.zeros(N_TOMO_BINS, dtype=np.float64)
    p_phys_arr = np.zeros(N_TOMO_BINS, dtype=np.float64)
    p_proj_mat = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)

    for a, bname in enumerate(TOMO_BINS):
        fu = float(fu_map[bname])
        pp = float(pp_map[bname])
        if not (0.0 <= pp <= fu <= 1.0):
            raise ValueError(f"Invalid blend probabilities for {bname}: p_phys={pp}, f_unrec={fu}")
        p_iso[a] = 1.0 - fu
        p_phys_arr[a] = pp
        p_proj_a = fu - pp
        other_sum = float(np.sum(dens) - dens[a])
        for b in range(N_TOMO_BINS):
            if b != a:
                p_proj_mat[a, b] = p_proj_a * (dens[b] / other_sum)

    return CompanionPopulationMatrix(p_iso=p_iso, p_phys=p_phys_arr, p_proj_mat=p_proj_mat)


@dataclass(frozen=True)
class SelectiveShearGeometry:
    """Sheared primary & companion geometry for a single Balrog realization."""

    primary_g1: float
    comp_g1: float
    dx_comp_arcsec: float
    dy_comp_arcsec: float
    changed_from_noshear: bool


def apply_selective_shear_to_companion(
    primary_bin: int,
    comp_bin: int,
    is_physical_pair: bool,
    sep_arcsec: float,
    pos_angle_rad: float,
    gamma_bins: Sequence[float],
) -> SelectiveShearGeometry:
    """Compute exact redshift-selective shear geometry for a primary + optional companion.

    Parameters
    ----------
    primary_bin : int
        Tomographic bin index ``a in {0, 1, 2, 3}`` of the primary galaxy.
    comp_bin : int
        Tomographic bin index ``b in {0, 1, 2, 3}`` of the companion, or ``-1``
        if the primary galaxy has no injected companion.
    is_physical_pair : bool
        If True (same-``z`` physical pair, ``comp_bin == primary_bin``), both
        the companion's intrinsic profile AND the separation vector
        ``(dx, dy)`` are co-sheared by ``gamma_bins[comp_bin]``. If False
        (chance projection), only the companion profile is sheared by
        ``gamma_bins[comp_bin]`` while ``(dx, dy)`` is unperturbed.
    sep_arcsec, pos_angle_rad : float
        Unperturbed primary-to-companion angular separation (arcsec) and
        position angle (rad).
    gamma_bins : sequence of 4 floats
        Applied ``g1`` shear in each tomographic slice ``(S1, S2, S3, S4)``.
    """
    gb = np.asarray(gamma_bins, dtype=np.float64)
    if gb.shape != (N_TOMO_BINS,):
        raise ValueError(f"gamma_bins must have length {N_TOMO_BINS}, got {gb.shape}")
    if not (0 <= primary_bin < N_TOMO_BINS):
        raise ValueError(f"Invalid primary_bin={primary_bin}")

    g_prim = float(gb[primary_bin])
    if comp_bin < 0:
        return SelectiveShearGeometry(
            primary_g1=g_prim,
            comp_g1=0.0,
            dx_comp_arcsec=0.0,
            dy_comp_arcsec=0.0,
            changed_from_noshear=(g_prim != 0.0),
        )

    if not (0 <= comp_bin < N_TOMO_BINS):
        raise ValueError(f"Invalid comp_bin={comp_bin}")
    g_comp = float(gb[comp_bin])
    dx = float(sep_arcsec * math.cos(pos_angle_rad))
    dy = float(sep_arcsec * math.sin(pos_angle_rad))
    if is_physical_pair:
        # Co-sheared separation vector under g1 (linearized lensing Jacobian diag(1+g1, 1-g1))
        dx = dx * (1.0 + g_comp)
        dy = dy * (1.0 - g_comp)

    changed = (g_prim != 0.0) or (g_comp != 0.0)
    return SelectiveShearGeometry(
        primary_g1=g_prim,
        comp_g1=g_comp,
        dx_comp_arcsec=dx,
        dy_comp_arcsec=dy,
        changed_from_noshear=changed,
    )


def quadratic_smooth_weight_np(
    snr: np.ndarray,
    size_ratio: np.ndarray,
    phi: Sequence[float] = W16_SMOOTH_WEIGHT_PHI_GS,
) -> np.ndarray:
    """Wave 16 empirically calibrated 9-parameter smooth weight ``w(SNR, T/T_PSF)``."""
    s = np.clip(np.asarray(snr, dtype=np.float64), 1e-3, 1e4)
    r = np.clip(np.asarray(size_ratio, dtype=np.float64), 1e-3, 1e3)
    ls = np.log10(s) - 1.3
    lr = np.log10(r) - 0.0
    p = np.asarray(phi, dtype=np.float64)
    z = (
        p[0]
        + p[1] * ls
        + p[2] * lr
        + p[3] * ls * ls
        + p[4] * ls * lr
        + p[5] * lr * lr
        + p[6] * ls * ls * ls
        + p[7] * lr * lr * lr
        + p[8] * ls * ls * lr
    )
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def chromatic_dT_over_T_2col_correction(
    gr: np.ndarray,
    ri: np.ndarray,
    bin_name: str,
) -> np.ndarray:
    """Burst 12 empirical 2-color chromatic PSF size correction ``dT_PSF / T_PSF``."""
    c = B12_CHROMATIC_2COL_TOMO[bin_name]
    return (
        c["c0"]
        + c["c1"] * (np.asarray(gr, dtype=np.float64) - B12_GR_REF)
        + c["c2"] * (np.asarray(ri, dtype=np.float64) - B12_RI_REF)
    )


def chromatic_dT_over_T_true(
    gr: np.ndarray,
    ri: np.ndarray,
    bin_name: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """True galaxy chromatic PSF size shift = 2-color mean + Burst 12 residual scatter."""
    mean_dt = chromatic_dT_over_T_2col_correction(gr, ri, bin_name)
    if rng is None:
        return mean_dt
    sig = B12_CHROMATIC_2COL_TOMO[bin_name]["rms_after"]
    return mean_dt + rng.normal(0.0, sig, size=mean_dt.shape)


# ---------------------------------------------------------------------------
# Part 2: 4x4 Tomographic Response Matrix M_ab & Tile Jackknife Covariance
# ---------------------------------------------------------------------------
def _ratio_estimate_from_sums(
    num_p: np.ndarray,
    den_p: np.ndarray,
    num_m: np.ndarray,
    den_m: np.ndarray,
    g_step: float,
) -> np.ndarray:
    """Compute ``M = (g_hat(+g) - g_hat(-g)) / (2 * g_step)`` from weighted sums."""
    gp = num_p / np.where(np.abs(den_p) > 1e-18, den_p, np.nan)
    gm = num_m / np.where(np.abs(den_m) > 1e-18, den_m, np.nan)
    return (gp - gm) / (2.0 * g_step)


def jackknife_mean_and_cov(replicates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Delete-1 jackknife mean, 1-sigma std, and full covariance from ``(n_jk, ...)`` array."""
    arr = np.asarray(replicates, dtype=np.float64)
    n_jk = arr.shape[0]
    if n_jk < 2:
        raise ValueError(f"Need at least 2 jackknife replicates, got {n_jk}")
    flat = arr.reshape(n_jk, -1)
    mean_flat = np.mean(flat, axis=0)
    diff = flat - mean_flat[None, :]
    cov = ((n_jk - 1.0) / n_jk) * (diff.T @ diff)
    std = np.sqrt(np.maximum(np.diag(cov), 0.0)).reshape(arr.shape[1:])
    return mean_flat.reshape(arr.shape[1:]), std, cov


def extract_tomographic_response_matrix(
    tile_slice_num_p: np.ndarray,
    tile_slice_den_p: np.ndarray,
    tile_slice_num_m: np.ndarray,
    tile_slice_den_m: np.ndarray,
    tile_unif_num_p: np.ndarray,
    tile_unif_den_p: np.ndarray,
    tile_unif_num_m: np.ndarray,
    tile_unif_den_m: np.ndarray,
    *,
    g_step: float = 0.02,
) -> dict[str, Any]:
    """Extract the 4x4 tomographic shear-response matrix ``M_ab = d<g_a> / dgamma_b``
    and full delete-1 tile jackknife covariance.

    Parameters
    ----------
    tile_slice_num_p, tile_slice_den_p, tile_slice_num_m, tile_slice_den_m : ndarray
        Shape ``(n_tiles, 4, 4)`` weighted shear numerator ``sum(w * e1)`` and
        response denominator ``sum(w * R11)`` for primary bin ``a`` (axis 1)
        when tomographic slice ``b`` (axis 2) is sheared by ``+g_step`` / ``-g_step``.
    tile_unif_num_p, tile_unif_den_p, tile_unif_num_m, tile_unif_den_m : ndarray
        Shape ``(n_tiles, 4)`` weighted sums for the uniform-shear arm where all
        four slices are simultaneously sheared by ``+g_step`` / ``-g_step``.
    g_step : float
        Applied shear amplitude (default ``0.02``).

    Returns
    -------
    dict
        Contains ``M_ab`` (4x4), ``M_ab_err`` (4x4), ``M_ab_cov`` (16x16),
        ``M_ab_jk`` (n_tiles, 4, 4), ``m_diag``, ``m_unif_from_M``,
        ``m_unif_direct``, ``linearity_residual``, ``linearity_zscore``,
        ``offdiag_sum``, ``offdiag_l1``, and ``offdiag_frob``.
    """
    sp_n = np.asarray(tile_slice_num_p, dtype=np.float64)
    sp_d = np.asarray(tile_slice_den_p, dtype=np.float64)
    sm_n = np.asarray(tile_slice_num_m, dtype=np.float64)
    sm_d = np.asarray(tile_slice_den_m, dtype=np.float64)
    up_n = np.asarray(tile_unif_num_p, dtype=np.float64)
    up_d = np.asarray(tile_unif_den_p, dtype=np.float64)
    um_n = np.asarray(tile_unif_num_m, dtype=np.float64)
    um_d = np.asarray(tile_unif_den_m, dtype=np.float64)

    n_tiles = sp_n.shape[0]
    if sp_n.shape != (n_tiles, N_TOMO_BINS, N_TOMO_BINS):
        raise ValueError(f"Expected slice sums of shape (n_tiles, 4, 4), got {sp_n.shape}")
    if up_n.shape != (n_tiles, N_TOMO_BINS):
        raise ValueError(f"Expected unif sums of shape (n_tiles, 4), got {up_n.shape}")

    # Full-sample point estimates
    tot_sp_n = np.sum(sp_n, axis=0)
    tot_sp_d = np.sum(sp_d, axis=0)
    tot_sm_n = np.sum(sm_n, axis=0)
    tot_sm_d = np.sum(sm_d, axis=0)
    M_full = _ratio_estimate_from_sums(tot_sp_n, tot_sp_d, tot_sm_n, tot_sm_d, g_step)

    tot_up_n = np.sum(up_n, axis=0)
    tot_up_d = np.sum(up_d, axis=0)
    tot_um_n = np.sum(um_n, axis=0)
    tot_um_d = np.sum(um_d, axis=0)
    R_unif_direct = _ratio_estimate_from_sums(tot_up_n, tot_up_d, tot_um_n, tot_um_d, g_step)

    # Delete-1 tile jackknife replicates
    M_jk = np.empty((n_tiles, N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
    R_unif_direct_jk = np.empty((n_tiles, N_TOMO_BINS), dtype=np.float64)
    for t in range(n_tiles):
        M_jk[t] = _ratio_estimate_from_sums(
            tot_sp_n - sp_n[t],
            tot_sp_d - sp_d[t],
            tot_sm_n - sm_n[t],
            tot_sm_d - sm_d[t],
            g_step,
        )
        R_unif_direct_jk[t] = _ratio_estimate_from_sums(
            tot_up_n - up_n[t],
            tot_up_d - up_d[t],
            tot_um_n - um_n[t],
            tot_um_d - um_d[t],
            g_step,
        )

    _, M_err, M_cov = jackknife_mean_and_cov(M_jk)
    R_unif_from_M = np.sum(M_full, axis=1)
    R_unif_from_M_jk = np.sum(M_jk, axis=2)
    _, R_unif_from_M_err, _ = jackknife_mean_and_cov(R_unif_from_M_jk)
    _, R_unif_direct_err, _ = jackknife_mean_and_cov(R_unif_direct_jk)

    # Paired linearity closure residual: sum_b M_ab - (1 + m_a^{unif, direct})
    lin_res = R_unif_from_M - R_unif_direct
    lin_res_jk = R_unif_from_M_jk - R_unif_direct_jk
    _, lin_res_err, _ = jackknife_mean_and_cov(lin_res_jk)
    safe_err = np.where(lin_res_err > 1e-12, lin_res_err, 1.0)
    lin_z = np.where(lin_res_err > 1e-12, lin_res / safe_err, 0.0)

    # Diagonal & off-diagonal summaries
    diag_mask = np.eye(N_TOMO_BINS, dtype=bool)
    off_mask = ~diag_mask
    m_diag = np.diag(M_full) - 1.0
    m_diag_err = np.diag(M_err)

    offdiag_sum = np.sum(np.where(off_mask, M_full, 0.0), axis=1)
    offdiag_sum_jk = np.sum(np.where(off_mask[None, :, :], M_jk, 0.0), axis=2)
    _, offdiag_sum_err, _ = jackknife_mean_and_cov(offdiag_sum_jk)

    offdiag_l1 = np.sum(np.where(off_mask, np.abs(M_full), 0.0), axis=1)
    offdiag_frob = float(np.sqrt(np.sum(np.where(off_mask, M_full**2, 0.0))))
    offdiag_frob_jk = np.sqrt(np.sum(np.where(off_mask[None, :, :], M_jk**2, 0.0), axis=(1, 2)))
    _, offdiag_frob_err_arr, _ = jackknife_mean_and_cov(offdiag_frob_jk[:, None])

    return {
        "n_tiles": int(n_tiles),
        "g_step": float(g_step),
        "M_ab": M_full,
        "M_ab_err": M_err,
        "M_ab_cov": M_cov,
        "M_ab_jk": M_jk,
        "m_diag": m_diag,
        "m_diag_err": m_diag_err,
        "m_unif_from_M": R_unif_from_M - 1.0,
        "m_unif_from_M_err": R_unif_from_M_err,
        "m_unif_direct": R_unif_direct - 1.0,
        "m_unif_direct_err": R_unif_direct_err,
        "linearity_residual": lin_res,
        "linearity_residual_err": lin_res_err,
        "linearity_zscore": lin_z,
        "passes_linearity_2sigma": bool(np.all(np.abs(lin_z) <= 2.0)),
        "offdiag_sum": offdiag_sum,
        "offdiag_sum_err": offdiag_sum_err,
        "offdiag_l1": offdiag_l1,
        "offdiag_frob": offdiag_frob,
        "offdiag_frob_err": float(offdiag_frob_err_arr[0]),
    }


# ---------------------------------------------------------------------------
# Part 3: MacCrann+22 Effective n_eff(z) & Delta z_blend Closure
# ---------------------------------------------------------------------------
def build_unions_source_nz(
    z_grid: np.ndarray | None = None,
    mean_z: Sequence[float] = UNIONS_SOM_MEAN_Z,
    sigma_z: Sequence[float] = UNIONS_SOM_SIGMA_Z,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct smooth, normalized UNIONS ``S1-S4`` tomographic source ``n(z)``
    matched to the SOM fiducial mean redshifts ``(0.3636, 0.5621, 0.7790, 0.9992)``.

    Uses a mild gamma-skewed Smail-Gaussian profile with exact numerical
    re-centering so each bin's integral is 1 and its mean matches ``mean_z`` to
    ``< 1e-4``.
    """
    zg = np.linspace(0.0, 2.5, 501, dtype=np.float64) if z_grid is None else np.asarray(z_grid, dtype=np.float64)
    nz = np.zeros((N_TOMO_BINS, len(zg)), dtype=np.float64)
    for b in range(N_TOMO_BINS):
        zm = float(mean_z[b])
        sz = float(sigma_z[b])
        # Asymmetric positive-support profile peaked near zm with mild high-z tail
        mu = zm
        for _ in range(15):
            raw = np.where(zg > 0.01, (zg / max(mu, 0.05)) ** 1.2 * np.exp(-0.5 * ((zg - mu) / sz) ** 2), 0.0)
            norm = float(np.trapezoid(raw, zg)) if hasattr(np, "trapezoid") else float(np.trapz(raw, zg))
            p = raw / max(norm, 1e-18)
            z_cur = float(np.trapezoid(zg * p, zg)) if hasattr(np, "trapezoid") else float(np.trapz(zg * p, zg))
            mu += 0.8 * (zm - z_cur)
        nz[b] = p
    return zg, nz


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> Any:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)


def compute_effective_nz_and_dz_blend(
    M_ab: np.ndarray,
    z_grid: np.ndarray,
    nz_base: np.ndarray,
    *,
    M_ab_jk: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute MacCrann+22 effective redshift distributions ``n_{eff,a}(z)`` and
    blending-induced mean-redshift shifts ``Delta z_{blend,a}``.

    .. math::
        n_{\\mathrm{eff},a}(z) = \\frac{\\sum_b M_{ab}\\, n_b(z)}{\\sum_b M_{ab}},
        \\qquad
        \\Delta z_{\\mathrm{blend},a} = \\langle z \\rangle_{\\mathrm{eff},a} - \\langle z \\rangle_a.
    """
    M = np.asarray(M_ab, dtype=np.float64)
    zg = np.asarray(z_grid, dtype=np.float64)
    nz = np.asarray(nz_base, dtype=np.float64)
    if M.shape != (N_TOMO_BINS, N_TOMO_BINS):
        raise ValueError(f"M_ab must be (4, 4), got {M.shape}")
    if nz.shape != (N_TOMO_BINS, len(zg)):
        raise ValueError(f"nz_base must be (4, len(z_grid)), got {nz.shape}")

    # Normalize baseline n_b(z)
    norms = _trapz(nz, zg, axis=1)
    nz_norm = nz / norms[:, None]
    z_mean_base = _trapz(nz_norm * zg[None, :], zg, axis=1)
    z_var_base = _trapz(nz_norm * (zg[None, :] - z_mean_base[:, None]) ** 2, zg, axis=1)
    z_std_base = np.sqrt(np.maximum(z_var_base, 0.0))

    row_sum = np.sum(M, axis=1)
    nz_eff = (M @ nz_norm) / row_sum[:, None]
    z_mean_eff = _trapz(nz_eff * zg[None, :], zg, axis=1)
    z_var_eff = _trapz(nz_eff * (zg[None, :] - z_mean_eff[:, None]) ** 2, zg, axis=1)
    z_std_eff = np.sqrt(np.maximum(z_var_eff, 0.0))

    dz_blend = z_mean_eff - z_mean_base
    dsigma_z_blend = z_std_eff - z_std_base

    out: dict[str, Any] = {
        "z_grid": zg,
        "nz_base": nz_norm,
        "nz_eff": nz_eff,
        "z_mean_base": z_mean_base,
        "z_mean_eff": z_mean_eff,
        "dz_blend": dz_blend,
        "z_std_base": z_std_base,
        "z_std_eff": z_std_eff,
        "dsigma_z_blend": dsigma_z_blend,
    }

    if M_ab_jk is not None:
        M_jk = np.asarray(M_ab_jk, dtype=np.float64)
        n_jk = M_jk.shape[0]
        dz_jk = np.empty((n_jk, N_TOMO_BINS), dtype=np.float64)
        for t in range(n_jk):
            rs_t = np.sum(M_jk[t], axis=1)
            # Exact linear identity: <z>_{eff,a} = sum_b M_ab <z>_b / sum_b M_ab
            dz_jk[t] = (M_jk[t] @ z_mean_base) / rs_t - z_mean_base
        _, dz_err, dz_cov = jackknife_mean_and_cov(dz_jk)
        out["dz_blend_err"] = dz_err
        out["dz_blend_cov"] = dz_cov
    else:
        out["dz_blend_err"] = np.zeros(N_TOMO_BINS, dtype=np.float64)
        out["dz_blend_cov"] = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)

    return out


# ---------------------------------------------------------------------------
# Part 4: Mock UNIONS Cosmic-Shear & 5-bin frostz 3x2pt Fisher Propagation
# ---------------------------------------------------------------------------
def shift_nz_array(z_grid: np.ndarray, nz: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """Shift each tomographic ``n_a(z)`` by ``dz_a`` (``n_a(z - dz_a)``) and renormalize."""
    zg = np.asarray(z_grid, dtype=np.float64)
    nz_arr = np.asarray(nz, dtype=np.float64)
    dz_arr = np.asarray(dz, dtype=np.float64)
    out = np.empty_like(nz_arr)
    for b in range(nz_arr.shape[0]):
        shifted = np.interp(zg - dz_arr[b], zg, nz_arr[b], left=0.0, right=0.0)
        area = float(_trapz(shifted, zg))
        out[b] = shifted / max(area, 1e-18)
    return out


def _gaussian_cl_covariance_block(
    cl_full: np.ndarray,
    pairs: list[tuple[int, int]],
    n_modes: np.ndarray,
) -> np.ndarray:
    """Build exact Gaussian covariance matrix for a list of field pairs ``(i, j)``
    from the ``(N, N, n_ell)`` total (signal + noise) spectrum matrix.
    """
    n_pairs = len(pairs)
    n_ell = cl_full.shape[2]
    n_d = n_pairs * n_ell
    cov = np.zeros((n_d, n_d), dtype=np.float64)
    for p1, (i, j) in enumerate(pairs):
        for p2, (k, l) in enumerate(pairs):
            # Knox / Gaussian cross-covariance per ell
            c_val = (cl_full[i, k] * cl_full[j, l] + cl_full[i, l] * cl_full[j, k]) / n_modes
            for l_idx in range(n_ell):
                cov[p1 * n_ell + l_idx, p2 * n_ell + l_idx] = c_val[l_idx]
    return cov


def compute_mock_unions_fisher_budget(
    M_ab: np.ndarray,
    z_s: np.ndarray,
    nz_s: np.ndarray,
    *,
    n_eff_s: Sequence[float] = (1.97, 2.08, 2.22, 2.15),
    sigma_e_s: Sequence[float] = (0.26, 0.26, 0.26, 0.26),
    sigma_m_prior: Sequence[float] = (0.005, 0.005, 0.005, 0.005),
    sigma_dz_s_prior: Sequence[float] = (0.015, 0.015, 0.015, 0.015),
    z_l: np.ndarray | None = None,
    nz_l: np.ndarray | None = None,
    n_bar_l: Sequence[float] = (0.20, 0.24, 0.28, 0.22, 0.12),
    b_lens_fid: Sequence[float] = (1.35, 1.55, 1.75, 1.95, 2.25),
    alpha_mag_l: Sequence[float] = (1.8, 2.1, 2.4, 2.8, 5.429),
    area_cs_deg2: float = UNIONS_CS_AREA_DEG2,
    area_3x2pt_deg2: float = UNIONS_L14_AREA_DEG2,
    probe: str = "cosmic_shear",
    ell_min: float = 30.0,
    ell_max_cs: float = 2000.0,
    ell_max_lens: float = 400.0,
    n_ell: int = 24,
) -> dict[str, Any]:
    """Propagate a 4x4 tomographic blending matrix ``M_ab`` into UNIONS mock
    cosmic-shear or 5-bin ``frostz`` 3x2pt Fisher forecasts using exact Limber
    spectra from ``narcissus.cosmology.spectra.angular_cls``.

    Evaluates three strictly mock calibration scenarios:
      - ``naive_unif_m_only``: analyst corrects ``1 + m_a^unif`` only, ignoring
        off-diagonal ``M_{a != b}`` / ``n_{eff,a}(z)``.
      - ``mean_dz_blend_only``: analyst corrects ``1 + m_a^unif`` AND shifts
        ``n_a(z)`` by ``Delta z_{blend,a}`` (testing higher-order tail residual).
      - ``exact_neff_closure``: analyst uses exact ``n_{eff,a}(z)`` and
        ``1 + m_a^unif`` (must close to ``0.000 sigma`` bias).
    """
    import jax.numpy as jnp
    from narcissus.cosmology import spectra as nspec
    from narcissus.cosmology import theory as ntheory

    M = np.asarray(M_ab, dtype=np.float64)
    eff = compute_effective_nz_and_dz_blend(M, z_s, nz_s)
    nz_s_base = eff["nz_base"]
    nz_s_eff = eff["nz_eff"]
    dz_blend = eff["dz_blend"]
    m_unif = np.sum(M, axis=1) - 1.0
    nz_s_shifted = shift_nz_array(z_s, nz_s_base, dz_blend)

    edges = np.geomspace(ell_min, ell_max_cs, n_ell + 1)
    ell_centers = np.unique(np.round(np.sqrt(edges[:-1] * edges[1:])).astype(np.int64))
    n_ell_eff = len(ell_centers)
    # Effective bin widths for Gaussian mode counting
    log_e = np.log(ell_centers.astype(np.float64))
    dlog_e = np.gradient(log_e)
    d_ell = ell_centers.astype(np.float64) * dlog_e

    # Fiducial cosmology & nonlinear P(k, z)
    cosmo_fid = ntheory.Cosmology(
        omega_m=0.30,
        omega_b=0.049,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.81,
    )
    pk_fn = ntheory.nonlinear_matter_power

    # Lens setup if 3x2pt
    use_3x2 = (probe == "3x2pt")
    if use_3x2:
        if z_l is None or nz_l is None:
            raise ValueError("z_l and nz_l are required when probe='3x2pt'")
        z_l_arr = np.asarray(z_l, dtype=np.float64)
        nz_l_arr = np.asarray(nz_l, dtype=np.float64)
        if nz_l_arr.shape[0] == len(z_l_arr):
            nz_l_arr = nz_l_arr.T  # (n_l, n_z)
        n_l = nz_l_arr.shape[0]
        # Normalize lens n(z)
        nz_l_arr = nz_l_arr / _trapz(nz_l_arr, z_l_arr, axis=1)[:, None]
        b_l_fid = np.asarray(b_lens_fid[:n_l], dtype=np.float64)
        n_bar_l_arr = np.asarray(n_bar_l[:n_l], dtype=np.float64)
        # Magnification slope s = (alpha_mag + 2) / 5 in CCL/narcissus convention (5s - 2 = alpha_mag)
        s_mag_l = (np.asarray(alpha_mag_l[:n_l], dtype=np.float64) + 2.0) / 5.0
    else:
        n_l = 0
        z_l_arr = np.zeros(0)
        nz_l_arr = np.zeros((0, 0))
        b_l_fid = np.zeros(0)
        n_bar_l_arr = np.zeros(0)
        s_mag_l = np.zeros(0)

    n_s = N_TOMO_BINS
    n_eff_s_arr = np.asarray(n_eff_s, dtype=np.float64)
    sig_e_arr = np.asarray(sigma_e_s, dtype=np.float64)

    # Parameter vector: (S8, Om, A_IA, m_0..m_3, dz_s0..dz_s3 [, b_0..b_{n_l-1}])
    # Parameterize S8 = sigma8 * sqrt(Om / 0.30)
    theta_names = (
        ["S8", "Omega_m", "A_IA"]
        + [f"m_{b}" for b in TOMO_BINS]
        + [f"dz_{b}" for b in TOMO_BINS]
        + ([f"b_L{i+1}" for i in range(n_l)] if use_3x2 else [])
    )
    theta0 = np.array(
        [0.81, 0.30, 0.5] + [0.0] * n_s + [0.0] * n_s + (list(b_l_fid) if use_3x2 else []),
        dtype=np.float64,
    )

    # Build data vector ordering & per-pair scale masks
    pairs: list[tuple[int, int]] = []
    pair_ell_max: list[float] = []
    pair_fsky: list[float] = []
    f_sky_cs = area_cs_deg2 / 41252.96125
    f_sky_3x2 = area_3x2pt_deg2 / 41252.96125

    if use_3x2:
        # Ordering in angular_cls: [L0..L_{n_l-1}, S0..S3]
        for i in range(n_l):
            pairs.append((i, i))
            pair_ell_max.append(ell_max_lens)
            pair_fsky.append(f_sky_3x2)
        for i in range(n_l):
            for j in range(n_s):
                pairs.append((i, n_l + j))
                pair_ell_max.append(ell_max_lens)
                pair_fsky.append(f_sky_3x2)
        for i in range(n_s):
            for j in range(i, n_s):
                pairs.append((n_l + i, n_l + j))
                pair_ell_max.append(ell_max_cs)
                pair_fsky.append(f_sky_cs)
    else:
        for i in range(n_s):
            for j in range(i, n_s):
                pairs.append((i, j))
                pair_ell_max.append(ell_max_cs)
                pair_fsky.append(f_sky_cs)

    def _compute_cls(
        theta: np.ndarray,
        source_nz_override: np.ndarray | None = None,
        source_m_override: np.ndarray | None = None,
    ) -> np.ndarray:
        s8, om, a_ia = float(theta[0]), float(theta[1]), float(theta[2])
        m_vec = theta[3 : 3 + n_s] if source_m_override is None else source_m_override
        dz_vec = theta[3 + n_s : 3 + 2 * n_s]
        sig8 = s8 / math.sqrt(om / 0.30)
        cosmo = ntheory.Cosmology(
            omega_m=om,
            omega_b=cosmo_fid.omega_b,
            h=cosmo_fid.h,
            n_s=cosmo_fid.n_s,
            sigma_8=sig8,
        )
        nz_cur = nz_s_base if source_nz_override is None else source_nz_override
        if np.any(dz_vec != 0.0):
            nz_cur = shift_nz_array(z_s, nz_cur, dz_vec)
        wl = nspec.WeakLensing(
            z=jnp.asarray(z_s),
            nz=jnp.asarray(nz_cur),
            a1=jnp.full(n_s, a_ia),
        )
        if use_3x2:
            b_vec = theta[3 + 2 * n_s : 3 + 2 * n_s + n_l]
            nc = nspec.NumberCounts(
                z=jnp.asarray(z_l_arr),
                nz=jnp.asarray(nz_l_arr),
                bias=jnp.asarray(b_vec),
                magnification_slope=jnp.asarray(s_mag_l),
            )
            tracers = [nc, wl]
        else:
            tracers = [wl]
        cls = np.asarray(
            nspec.angular_cls(
                cosmo,
                tracers,
                ell_centers,
                pk_fn,
                ell_limber=-1,
                z_max=2.5,
                n_z=401,
            ),
            dtype=np.float64,
        )
        # Apply multiplicative shear bias (1 + m_a) to shear fields
        scale = np.ones(cls.shape[0], dtype=np.float64)
        scale[n_l : n_l + n_s] = 1.0 + m_vec
        cls = cls * scale[:, None, None] * scale[None, :, None]
        return cls

    # Fiducial spectra + shot/shape noise for Gaussian covariance
    cls_fid = _compute_cls(theta0)
    cls_tot = cls_fid.copy()
    if use_3x2:
        for i in range(n_l):
            cls_tot[i, i, :] += 1.0 / (n_bar_l_arr[i] * ARCMIN2_PER_SR)
    for j in range(n_s):
        cls_tot[n_l + j, n_l + j, :] += (sig_e_arr[j] ** 2) / (n_eff_s_arr[j] * ARCMIN2_PER_SR)

    # Mask to valid scale cuts
    keep_idx: list[int] = []
    for p_idx, (_, _) in enumerate(pairs):
        for l_idx, ell_val in enumerate(ell_centers):
            if ell_val <= pair_ell_max[p_idx]:
                keep_idx.append(p_idx * n_ell_eff + l_idx)
    keep_mask = np.asarray(keep_idx, dtype=np.int64)

    def _pack(cls_mat: np.ndarray) -> np.ndarray:
        vec = np.empty(len(pairs) * n_ell_eff, dtype=np.float64)
        for p_idx, (i, j) in enumerate(pairs):
            vec[p_idx * n_ell_eff : (p_idx + 1) * n_ell_eff] = cls_mat[i, j, :]
        return vec[keep_mask]

    # Build exact Gaussian covariance using per-pair effective f_sky (geometric mean for cross)
    n_d_all = len(pairs) * n_ell_eff
    cov_all = np.zeros((n_d_all, n_d_all), dtype=np.float64)
    for p1, (i, j) in enumerate(pairs):
        for p2, (k, l) in enumerate(pairs):
            f_eff = math.sqrt(pair_fsky[p1] * pair_fsky[p2])
            n_modes_eff = (2.0 * ell_centers + 1.0) * d_ell * f_eff
            c_val = (cls_tot[i, k] * cls_tot[j, l] + cls_tot[i, l] * cls_tot[j, k]) / n_modes_eff
            for l_idx in range(n_ell_eff):
                cov_all[p1 * n_ell_eff + l_idx, p2 * n_ell_eff + l_idx] = c_val[l_idx]
    cov = cov_all[np.ix_(keep_mask, keep_mask)]
    cinv = np.linalg.inv(cov)

    # Central finite-difference Jacobian J = d(dv) / d(theta)
    n_p = len(theta0)
    eps = np.array(
        [2e-3, 2e-3, 1e-2] + [1e-3] * n_s + [2e-3] * n_s + ([5e-3] * n_l if use_3x2 else []),
        dtype=np.float64,
    )
    jac = np.empty((len(keep_mask), n_p), dtype=np.float64)
    for k in range(n_p):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[k] += eps[k]
        tm[k] -= eps[k]
        jac[:, k] = (_pack(_compute_cls(tp)) - _pack(_compute_cls(tm))) / (2.0 * eps[k])

    # Priors: weak cosmology/IA/bias priors + calibration priors on m_b and dz_b
    prior_sig = np.array(
        [0.20, 0.10, 2.0]
        + list(sigma_m_prior[:n_s])
        + list(sigma_dz_s_prior[:n_s])
        + ([1.0] * n_l if use_3x2 else []),
        dtype=np.float64,
    )
    fisher = jac.T @ cinv @ jac + np.diag(1.0 / (prior_sig**2))
    param_cov = np.linalg.inv(fisher)
    sigma_s8 = float(math.sqrt(param_cov[0, 0]))
    sigma_om = float(math.sqrt(param_cov[1, 1]))
    fom_s8_om = float(1.0 / math.sqrt(max(float(np.linalg.det(param_cov[:2, :2])), 1e-30)))

    # True sky data vector under exact 4x4 M_ab (i.e. n_{eff,a}(z) + (1 + m_a^unif))
    dv_true_sky = _pack(_compute_cls(theta0, source_nz_override=nz_s_eff, source_m_override=m_unif))

    # Scenario A: Naive m_unif-only (analyst applies 1 + m_a^unif but keeps unshifted n_a(z))
    dv_naive_m = _pack(_compute_cls(theta0, source_nz_override=nz_s_base, source_m_override=m_unif))
    # Scenario B: Mean-shift Delta z_blend only (1 + m_a^unif + n_a(z - dz_blend))
    dv_mean_dz = _pack(_compute_cls(theta0, source_nz_override=nz_s_shifted, source_m_override=m_unif))
    # Scenario C: Exact n_eff(z) closure (1 + m_a^unif + n_{eff,a}(z))
    dv_exact_neff = dv_true_sky.copy()

    def _fisher_bias(dv_model: np.ndarray) -> dict[str, float]:
        delta_dv = dv_true_sky - dv_model
        dtheta = param_cov @ (jac.T @ (cinv @ delta_dv))
        chi2 = float(delta_dv @ cinv @ delta_dv)
        return {
            "delta_S8": float(dtheta[0]),
            "delta_Om": float(dtheta[1]),
            "delta_S8_sigma": float(dtheta[0] / sigma_s8),
            "delta_Om_sigma": float(dtheta[1] / sigma_om),
            "delta_chi2": chi2,
        }

    return {
        "probe": probe,
        "theta_names": theta_names,
        "n_data": int(len(keep_mask)),
        "sigma_s8": sigma_s8,
        "sigma_om": sigma_om,
        "fom_s8_om": fom_s8_om,
        "scenarios": {
            "naive_unif_m_only": _fisher_bias(dv_naive_m),
            "mean_dz_blend_only": _fisher_bias(dv_mean_dz),
            "exact_neff_closure": _fisher_bias(dv_exact_neff),
        },
    }
