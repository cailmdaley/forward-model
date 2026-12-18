"""Websky-calibrated halo mm-foregrounds (tSZ, kSZ, CIB, radio) & PGD sub-grid 6x2pt closure.

Extends UNIONS 5-bin `frostz` (`L1-L4` `opt_4bin_strat_q70` + `L5_unwise_bright`,
`alpha_5 = 5.429`) x CMB lensing (5x2pt / 6x2pt) closure using native `cailmdaley/narcissus`
modules on `origin/main` (`12c1411`+):

- `narcissus.fields.extragalactic`: XGPaint-calibrated Shang+12 CIB (centrals + NFW
  satellites), Sehgal+10 FR-I/FR-II radio point sources below configurable flux cuts
  (1 / 5 / 10 mJy), and exact thermodynamic frequency conversions at 90 / 150 / 220 GHz.
- `narcissus.fields.baryonify`: 1-halo Battaglia+12 thermal pressure (Compton-y tSZ) and
  Battaglia+16 gas density (optical depth tau, kSZ with N-body-correlated halo line-of-sight
  velocities and `linear_velocity_rms` variance restoration) via `HaloTable`, `halo_pairs`,
  `paint_shell`, and `paint_ksz`.
- `narcissus.fields.cmb`: Plain TT QE, Point-Source Bias-Hardened (PS-BH), Profile
  Bias-Hardened (Prof-BH), Gradient-Cleaned TT (GC), and multi-frequency 90/150/220 GHz
  harmonic ILC (minimum-variance, tSZ-deprojected, CIB-deprojected, GC with tSZ-deprojected
  gradient leg, and GC with doubly tSZ+CIB-deprojected gradient leg).
- `narcissus.fields.nbody`: Paired fixed-amplitude CRN N-body PM lightcones comparing
  baseline PM vs PGD sub-grid-corrected PM (`pm_shells(..., pgd=Pgd(...))`) across
  UNIONS's 5-bin `frostz` 3x2pt (`R_min = (8, 6) Mpc/h`) and 6x2pt (`L_max = chi_i / 6 Mpc/h`).

Strictly mock-only: never reads real UNIONS galaxy shear, real clustering, or real CMB maps.
"""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
import math
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from narcissus.cosmology import spectra, theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import cmb, extragalactic as eg, lensing, nbody, sht
from narcissus.galaxies import clustering

__all__ = [
    "SCALAR_OPS",
    "BASIS_LABELS",
    "FREQS_GHZ",
    "RADIO_FLUX_CUTS_JY",
    "UNIONS_FROSTZ_5BIN_B1_E_FID",
    "UNIONS_FROSTZ_5BIN_ALPHA_MAG",
    "UNIONS_FROSTZ_5BIN_ALPHA_MAG_SIGMA",
    "UNIONS_FROSTZ_5BIN_SCENARIOS",
    "VALIDATED_PGD_FREE",
    "VALIDATED_PGD_SUBGRID",
    "LagrangianBiasParams",
    "CMBSurveySpec",
    "alpha_mag_to_s",
    "alpha_mag_to_cmag",
    "fiducial_primary_cmb_cls",
    "cmb_survey_specs",
    "compute_cmb_survey_n0",
    "tinker_halo_tables",
    "m200m_to_m200c",
    "build_battaglia_halo_table",
    "paint_shell_halo_mm_foregrounds",
    "compute_multifreq_ilc_weights",
    "apply_harmonic_ilc",
    "run_halo_mm_fg_qe_realization",
    "paint_paired_crn_pgd_6x2pt_spectra",
    "synthesize_lagrangian_6x2pt_cls",
    "build_3x2pt_scale_mask",
    "SixByTwoTheoryModel",
    "build_6x2pt_covariance",
    "build_crn_mock_6x2pt_dv",
    "fit_6x2pt_map_and_laplace",
    "propagate_fg_bias_to_cosmology",
]

SCALAR_OPS: tuple[str, ...] = ("1", "delta", "delta2", "s2", "nabla2delta")
BASIS_LABELS: tuple[str, ...] = ("1", "delta", "delta2", "s2", "nabla2delta", "kappa_L")
FREQS_GHZ: tuple[float, ...] = (90.0, 150.0, 220.0)
RADIO_FLUX_CUTS_JY: tuple[float, ...] = (1e-3, 5e-3, 10e-3)
ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)
Z_CMB = 1089.80

# Physical constants matching scripts/battaglia_websky.py and XGPaint.jl
_SIGMA_T = 6.6524587321e-29  # m^2
_M_P = 1.67262192e-27  # kg
_ME_C2 = 8.1871057769e-14  # J
_MSUN_KG = 1.98847e30
_MPC_M = 3.085677581491367e22
_G_MPC_KMS2_MSUN = 4.30091727e-9  # Mpc (km/s)^2 / Msun
_X_H = 0.76
_MU_E = 2.0 * _X_H / (_X_H + 1.0) + 4.0 * (1.0 - _X_H) / (2.0 * (1.0 + _X_H))

# UNIONS 5-bin frostz (L1-L4 opt_4bin_strat_q70 + L5_unwise_bright) fiducial metadata
UNIONS_FROSTZ_5BIN_B1_E_FID: tuple[float, ...] = (1.4455, 1.5341, 1.6411, 1.7398, 1.8381)
UNIONS_FROSTZ_5BIN_ALPHA_MAG: tuple[float, ...] = (0.83503, 0.61787, 1.27457, 2.60710, 5.42883)
UNIONS_FROSTZ_5BIN_ALPHA_MAG_SIGMA: tuple[float, ...] = (0.11175, 0.10665, 0.11714, 0.17302, 0.59620)

# Validated PGD parameters from upstream narcissus commit 12c1411 (results/subgrid_validation.json)
VALIDATED_PGD_FREE = nbody.Pgd(alpha=0.130418, mu=-0.208418, k_l=0.018563, k_s=0.176330)
# Short-range sub-grid PGD (k_l >= 0.3 h/Mpc = 0.204 Mpc^-1) preserving large-scale growth
VALIDATED_PGD_SUBGRID = nbody.Pgd(alpha=0.18, mu=-0.21, k_l=0.204, k_s=0.50)


def alpha_mag_to_s(alpha_mag: np.ndarray | jax.Array | float) -> np.ndarray | jax.Array:
    """Convert UNIONS `alpha_mag` (`C_mag = 2 (alpha_mag - 1)`) to `s = 0.4 * alpha_mag`."""
    if isinstance(alpha_mag, jax.Array):
        return 0.4 * alpha_mag
    return 0.4 * np.asarray(alpha_mag, dtype=np.float64)


def alpha_mag_to_cmag(alpha_mag: np.ndarray | jax.Array | float) -> np.ndarray | jax.Array:
    """Convert UNIONS `alpha_mag` to magnification prefactor `C_mag = 2 (alpha_mag - 1)`."""
    if isinstance(alpha_mag, jax.Array):
        return 2.0 * (alpha_mag - 1.0)
    return 2.0 * (np.asarray(alpha_mag, dtype=np.float64) - 1.0)


@dataclass(frozen=True)
class LagrangianBiasParams:
    """Per-bin Lagrangian bias parameters matching `narcissus.galaxies.clustering.hybrid_bias`."""

    b1_L: np.ndarray
    b2_L: np.ndarray
    bs_L: np.ndarray
    bnabla_L: np.ndarray

    def __post_init__(self) -> None:
        b1 = np.asarray(self.b1_L, dtype=np.float64)
        b2 = np.asarray(self.b2_L, dtype=np.float64)
        bs = np.asarray(self.bs_L, dtype=np.float64)
        bn = np.asarray(self.bnabla_L, dtype=np.float64)
        if not (b1.shape == b2.shape == bs.shape == bn.shape and b1.ndim == 1):
            raise ValueError("All Lagrangian bias arrays must be 1D with matching length n_lens.")
        object.__setattr__(self, "b1_L", b1)
        object.__setattr__(self, "b2_L", b2)
        object.__setattr__(self, "bs_L", bs)
        object.__setattr__(self, "bnabla_L", bn)

    @property
    def n_bins(self) -> int:
        return int(self.b1_L.shape[0])

    @property
    def b1_E(self) -> np.ndarray:
        return 1.0 + self.b1_L

    @property
    def b2_E(self) -> np.ndarray:
        return self.b2_L + (8.0 / 21.0) * self.b1_L

    @property
    def bs_E(self) -> np.ndarray:
        return 2.0 * self.bs_L - (4.0 / 7.0) * self.b1_L

    @property
    def b3nl_E(self) -> np.ndarray:
        return (32.0 / 315.0) * self.b1_L

    @property
    def bk2_E(self) -> np.ndarray:
        return -self.bnabla_L

    def operator_weights(self, c_mag: np.ndarray | None = None) -> np.ndarray:
        w = np.zeros((self.n_bins, 6), dtype=np.float64)
        w[:, 0] = 1.0
        w[:, 1] = self.b1_L
        w[:, 2] = 0.5 * self.b2_L
        w[:, 3] = self.bs_L
        w[:, 4] = self.bnabla_L
        if c_mag is not None:
            w[:, 5] = np.asarray(c_mag, dtype=np.float64)
        return w


UNIONS_FROSTZ_5BIN_SCENARIOS: dict[str, LagrangianBiasParams] = {
    "moderate_coev": LagrangianBiasParams(
        b1_L=np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID) - 1.0,
        b2_L=np.array([-0.15, -0.10, -0.05, 0.05, 0.15]),
        bs_L=np.zeros(5),
        bnabla_L=np.array([0.0, 0.0, 0.0, 0.0, -0.25]),
    ),
    "non_coev_tidal": LagrangianBiasParams(
        b1_L=np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID) - 1.0,
        b2_L=np.array([0.35, 0.45, 0.55, 0.65, 0.85]),
        bs_L=np.array([-0.25, -0.30, -0.35, -0.40, -0.50]),
        bnabla_L=np.array([-0.5, -0.6, -0.8, -1.0, -1.4]),
    ),
    "steep_high_b1": LagrangianBiasParams(
        b1_L=np.array([0.65, 0.80, 0.95, 1.15, 1.35]),
        b2_L=np.array([0.20, 0.40, 0.65, 0.95, 1.35]),
        bs_L=np.array([-0.20, -0.25, -0.35, -0.45, -0.60]),
        bnabla_L=np.array([-0.8, -1.0, -1.2, -1.5, -2.0]),
    ),
    "steep_nonlocal_mag": LagrangianBiasParams(
        b1_L=np.array([0.55, 0.68, 0.82, 0.98, 1.20]),
        b2_L=np.array([0.40, 0.55, 0.75, 1.00, 1.40]),
        bs_L=np.array([-0.30, -0.35, -0.45, -0.55, -0.70]),
        bnabla_L=np.array([-1.2, -1.5, -1.8, -2.2, -3.0]),
    ),
}


@dataclass(frozen=True)
class CMBSurveySpec:
    """Multi-frequency CMB survey noise, beam, and sky-overlap specification."""

    name: str
    nlev_t_uk_arcmin: float
    nlev_p_uk_arcmin: float
    fwhm_arcmin: float
    lmin_cmb: int
    lmax_cmb: int
    f_sky_cmb: float
    f_sky_overlap: float
    # Multi-frequency 90 / 150 / 220 GHz noise (uK-arcmin) & beam FWHM (arcmin)
    nlev_t_freqs_uk_arcmin: tuple[float, float, float]
    fwhm_freqs_arcmin: tuple[float, float, float]


def cmb_survey_specs() -> dict[str, CMBSurveySpec]:
    """Return Planck PR4 and ACT DR6-depth CMB lensing survey specs matched to UNIONS."""
    return {
        "planck_pr4": CMBSurveySpec(
            name="planck_pr4",
            nlev_t_uk_arcmin=33.0,
            nlev_p_uk_arcmin=56.0,
            fwhm_arcmin=7.0,
            lmin_cmb=100,
            lmax_cmb=2000,
            f_sky_cmb=0.67,
            f_sky_overlap=0.085,
            # Planck 100 / 143 / 217 GHz mapped to 90 / 150 / 220 GHz channels
            nlev_t_freqs_uk_arcmin=(77.0, 33.0, 47.0),
            fwhm_freqs_arcmin=(9.7, 7.3, 5.0),
        ),
        "act_dr6_depth_full_unions": CMBSurveySpec(
            name="act_dr6_depth_full_unions",
            nlev_t_uk_arcmin=10.0,
            nlev_p_uk_arcmin=14.1,
            fwhm_arcmin=1.4,
            lmin_cmb=30,
            lmax_cmb=2000,
            f_sky_cmb=0.23,
            f_sky_overlap=0.085,
            # ACT DR6 / SO-baseline 90 / 150 / 220 GHz channels
            nlev_t_freqs_uk_arcmin=(12.0, 10.0, 35.0),
            fwhm_freqs_arcmin=(2.1, 1.4, 1.0),
        ),
    }


def fiducial_primary_cmb_cls(lmax: int) -> dict[str, np.ndarray]:
    """Smooth analytic Planck-like lensed primary CMB spectra (`tt`, `ee`, `te`, `bb`) in uK^2."""
    ell = np.arange(lmax + 1, dtype=np.float64)
    dl_tt = np.zeros_like(ell)
    dl_ee = np.zeros_like(ell)
    dl_te = np.zeros_like(ell)
    dl_bb = np.zeros_like(ell)
    v = ell >= 2
    lv = ell[v]

    # Multi-peak acoustic spectrum matching Planck 2018 lensed TT/EE/TE/BB amplitudes
    sw = 900.0 * (lv / 30.0) ** (-0.08) * np.exp(-((lv / 180.0) ** 2))
    p1 = 5600.0 * np.exp(-0.5 * ((lv - 220.0) / 72.0) ** 2)
    p2 = 2500.0 * np.exp(-0.5 * ((lv - 535.0) / 88.0) ** 2)
    p3 = 2400.0 * np.exp(-0.5 * ((lv - 815.0) / 92.0) ** 2)
    p4 = 1200.0 * np.exp(-0.5 * ((lv - 1125.0) / 95.0) ** 2)
    p5 = 700.0 * np.exp(-0.5 * ((lv - 1445.0) / 100.0) ** 2)
    p6 = 320.0 * np.exp(-0.5 * ((lv - 1765.0) / 110.0) ** 2)
    damp = np.exp(-((lv / 1380.0) ** 1.35))
    dl_tt[v] = (sw + p1 + p2 + p3 + p4 + p5 + p6) * damp + 25.0 * np.exp(-((lv / 2400.0) ** 1.5))

    e1 = 40.0 * np.exp(-0.5 * ((lv - 395.0) / 75.0) ** 2)
    e2 = 36.0 * np.exp(-0.5 * ((lv - 685.0) / 85.0) ** 2)
    e3 = 42.0 * np.exp(-0.5 * ((lv - 1000.0) / 90.0) ** 2)
    e4 = 24.0 * np.exp(-0.5 * ((lv - 1310.0) / 100.0) ** 2)
    e5 = 12.0 * np.exp(-0.5 * ((lv - 1630.0) / 110.0) ** 2)
    dl_ee[v] = (e1 + e2 + e3 + e4 + e5) * np.exp(-((lv / 1550.0) ** 1.35)) + 0.3 * np.exp(-((lv / 2400.0) ** 1.5))

    dl_te[v] = 0.25 * np.sqrt(dl_tt[v] * dl_ee[v]) * np.sin((lv - 120.0) * math.pi / 150.0)
    dl_bb[v] = 0.045 * (lv / 1000.0) ** 2 / (1.0 + (lv / 1100.0) ** 2.4)

    fac = np.zeros_like(ell)
    fac[v] = 2.0 * math.pi / (lv * (lv + 1.0))
    return {
        "tt": dl_tt * fac,
        "ee": dl_ee * fac,
        "te": dl_te * fac,
        "bb": dl_bb * fac,
    }


def _beam_and_white_noise(lmax: int, nlev_uk_arcmin: float, fwhm_arcmin: float) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(lmax + 1, dtype=np.float64)
    sigma = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ell * (ell + 1.0) * sigma * sigma)
    nl = np.full(lmax + 1, (nlev_uk_arcmin * ARCMIN_TO_RAD) ** 2, dtype=np.float64)
    nl[:2] = 0.0
    return bl, nl


def compute_cmb_survey_n0(
    spec: CMBSurveySpec,
    lmax_out: int = 1000,
    *,
    estimator: str = "gmv",
    nthreads: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytic QE response `R_L^kappa` and Gaussian noise `N_L^{(0)}` for a CMB survey."""
    lmax_c = int(spec.lmax_cmb)
    cls_w = fiducial_primary_cmb_cls(lmax_c)
    bl, nl_t = _beam_and_white_noise(lmax_c, spec.nlev_t_uk_arcmin, spec.fwhm_arcmin)
    _, nl_p = _beam_and_white_noise(lmax_c, spec.nlev_p_uk_arcmin, spec.fwhm_arcmin)
    inv_bl2 = np.where(bl > 1e-12, 1.0 / np.maximum(bl, 1e-12) ** 2, 1e30)
    cls_tot = {
        "tt": cls_w["tt"] + nl_t * inv_bl2,
        "ee": cls_w["ee"] + nl_p * inv_bl2,
        "bb": cls_w["bb"] + nl_p * inv_bl2,
        "te": cls_w["te"].copy(),
    }
    resp, n0 = cmb.qe_response_n0(
        cls_w,
        cls_tot,
        lmax_cmb=lmax_c,
        lmin_cmb=int(spec.lmin_cmb),
        lmax_out=int(lmax_out),
        estimator=estimator,
        nthreads=nthreads,
    )
    return np.asarray(resp, dtype=np.float64), np.asarray(n0, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1-Halo Battaglia tSZ/kSZ & Websky-Calibrated Halo mm-Foregrounds
# ---------------------------------------------------------------------------


def tinker_halo_tables(
    cosmo: theory.Cosmology,
    log10_m200m: np.ndarray,
    z_halo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tinker+08 `dn/dlog10 M` (Mpc^-3) and Tinker+10 linear bias for `M_200m`, shape `(Z, M)`."""
    h = float(cosmo.h)
    rho_m = float(cosmo.omega_m) * clustering._RHO_CRIT_H2 * h * h
    k = np.geomspace(1e-4, 100.0, 2048)
    lnm = np.log(10.0 ** np.asarray(log10_m200m, dtype=np.float64))
    radius = (3.0 * np.exp(lnm) / (4.0 * math.pi * rho_m)) ** (1.0 / 3.0)
    x = k[None, :] * radius[:, None]
    w = np.where(x < 1e-3, 1.0 - 0.1 * x * x, 3.0 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-12) ** 3)
    y = math.log10(200.0)
    dens_list, bias_list = [], []
    k_j = jnp.asarray(k)
    for z in np.asarray(z_halo, dtype=np.float64):
        pk = np.asarray(theory.linear_matter_power(cosmo, k_j, jnp.asarray(z)))
        sigma = np.sqrt(np.trapezoid(k**3 * pk * w**2 / (2.0 * math.pi**2), np.log(k), axis=1))
        dlninv = -np.gradient(np.log(sigma), lnm)
        alpha = 10.0 ** (-((0.75 / math.log10(200.0 / 75.0)) ** 1.2))
        a_, a, b, c = 0.186 * (1.0 + z) ** -0.14, 1.47 * (1.0 + z) ** -0.06, 2.57 * (1.0 + z) ** -alpha, 1.19
        f = a_ * ((sigma / b) ** -a + 1.0) * np.exp(-c / sigma**2)
        dens_list.append(math.log(10.0) * f * rho_m / np.exp(lnm) * dlninv)
        nu = 1.686 / sigma
        big_a = 1.0 + 0.24 * y * math.exp(-((4.0 / y) ** 4))
        small_a = 0.44 * y - 0.88
        big_c = 0.019 + 0.107 * y + 0.19 * math.exp(-((4.0 / y) ** 4))
        bias_list.append(
            1.0 - big_a * nu**small_a / (nu**small_a + 1.686**small_a) + 0.183 * nu**1.5 + big_c * nu**2.4
        )
    return np.asarray(dens_list, dtype=np.float64), np.asarray(bias_list, dtype=np.float64)


def m200m_to_m200c(cosmo: theory.Cosmology, m200m: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Convert `M_200m` to `M_200c` (Msun) for NFW halos with Duffy+08 concentration."""
    h = float(cosmo.h)
    om = float(cosmo.omega_m)
    m200m = np.asarray(m200m, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    z_hi = max(float(np.max(z)) + 0.2, 2.5) if z.size else 2.5
    zg = np.linspace(0.0, z_hi, 65)
    lmc = np.linspace(11.0, 16.2, 160)
    Mc, Z = np.meshgrid(10.0**lmc, zg, indexing="ij")
    Rc = np.asarray(bfy.r200c(cosmo, jnp.asarray(Mc), jnp.asarray(Z)))
    c = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mc), jnp.asarray(Z), h))
    m_fn = lambda x: np.log1p(x) - x / (1.0 + x)
    rho_s = Mc / (4.0 * math.pi * (Rc / c) ** 3 * m_fn(c))
    rho_m = om * 2.775e11 * h * h
    lo, hi = np.full(Mc.shape, 1e-3), np.full(Mc.shape, 1e3)
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        dens = 3.0 * rho_s * m_fn(mid) / mid**3
        big = dens > 200.0 * rho_m
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    Mm = 4.0 * math.pi * rho_s * (Rc / c) ** 3 * m_fn(lo)
    log_mm_tab = np.log10(np.maximum(Mm, 1e5))
    iz = np.clip(np.searchsorted(zg, z), 1, zg.size - 1)
    out = np.empty_like(m200m)
    log_m_in = np.log10(np.maximum(m200m, 1e5))
    for k in np.unique(iz):
        sel = iz == k
        w = (z[sel] - zg[k - 1]) / (zg[k] - zg[k - 1])
        v0 = np.interp(log_m_in[sel], log_mm_tab[:, k - 1], lmc)
        v1 = np.interp(log_m_in[sel], log_mm_tab[:, k], lmc)
        out[sel] = 10.0 ** ((1.0 - w) * v0 + w * v1)
    return out


def _gnfw(x: np.ndarray, xc: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    xb = x / xc
    return xb**gamma * (1.0 + xb**alpha) ** (-beta)


def _project_spherical(shape_fn, x_proj: np.ndarray, cut: float) -> np.ndarray:
    """Line-of-sight projection `2 int_0^sqrt(cut^2 - X^2) shape(sqrt(X^2 + l^2)) dl` in R_200c units."""
    l_grid = np.geomspace(1e-5, cut, 400)
    r = np.sqrt(l_grid[None, :] ** 2 + x_proj[:, None] ** 2)
    vals = shape_fn(r) * (r <= cut) * l_grid[None, :]
    return 2.0 * np.trapezoid(vals, np.log(l_grid), axis=-1)


def build_battaglia_halo_table(
    cosmo: theory.Cosmology,
    z_grid: np.ndarray,
    m200c_grid: np.ndarray,
    c_grid: np.ndarray,
    *,
    r_grid: np.ndarray | None = None,
    cut_r200: float = 5.0,
) -> bfy.HaloTable:
    """Build a `baryonify.HaloTable` populated with Websky Battaglia+12 tSZ `y` and Battaglia+16 kSZ `tau`.

    Matches `scripts/battaglia_websky.py` and XGPaint.jl's `Battaglia16ThermalSZProfile` /
    `BattagliaTauProfile` (with physical baryon fraction `f_b = omega_b / omega_m`), so it
    can be passed directly to `baryonify.paint_shell(..., field="y")` and `baryonify.paint_ksz`.
    """
    z_g = np.asarray(z_grid, dtype=np.float64)
    m_g = np.asarray(m200c_grid, dtype=np.float64)
    c_g = np.asarray(c_grid, dtype=np.float64)
    r_g = np.geomspace(1e-2, 20.0, 96) if r_grid is None else np.asarray(r_grid, dtype=np.float64)

    nz, nm, nc, nr = z_g.size, m_g.size, c_g.size, r_g.size
    y_tab = np.zeros((nz, nm, nc, nr), dtype=np.float64)
    tau_tab = np.zeros((nz, nm, nc, nr), dtype=np.float64)
    disp_tab = np.zeros((nz, nm, nc, nr), dtype=np.float64)

    h = float(cosmo.h)
    f_b = float(cosmo.omega_b) / float(cosmo.omega_m)
    ez_g = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_g)), dtype=np.float64)

    for iz, (z, ez) in enumerate(zip(z_g, ez_g)):
        rho_c = bfy._RHO_CRIT0_H2 * h * h * ez * ez  # Msun / Mpc^3
        zp = 1.0 + z
        r200_com = np.asarray(bfy.r200c(cosmo, jnp.asarray(m_g), jnp.full_like(m_g, z)), dtype=np.float64)
        for im, (M, R200_c) in enumerate(zip(m_g, r200_com)):
            R200_phys = R200_c / zp
            m14 = M / 1e14
            # Dimensionless projected radius X = r_com / R_200c_com
            X = r_g / R200_c
            in_cut = X < cut_r200
            y_prof = np.full(nr, 1e-300, dtype=np.float64)
            tau_prof = np.full(nr, 1e-300, dtype=np.float64)
            if np.any(in_cut):
                Xin = X[in_cut]
                # Battaglia+12 thermal pressure -> Compton-y
                xc_p = 0.497 * m14 ** (-0.00865) * zp ** 0.731
                beta_p = 4.35 * m14 ** 0.0393 * zp ** 0.415
                p0 = 18.1 * m14 ** 0.154 * zp ** (-0.758)
                p200 = _G_MPC_KMS2_MSUN * M * 200.0 * rho_c * f_b / (2.0 * R200_phys)
                proj_p = _project_spherical(lambda r: p0 * _gnfw(r, xc_p, 1.0, beta_p, -0.3), Xin, cut_r200)
                y_vals = 0.5176 * (_SIGMA_T / _ME_C2) * (p200 * R200_phys * proj_p) * (_MSUN_KG * 1e6 / _MPC_M**2)
                y_prof[in_cut] = np.maximum(y_vals, 1e-300)

                # Battaglia+16 AGN gas density -> Thomson optical depth tau
                alpha_d = 0.88 * m14 ** (-0.03) * zp ** 0.19
                beta_d = 3.83 * m14 ** 0.04 * zp ** (-0.025)
                rho0 = 4e3 * m14 ** 0.29 * zp ** (-0.66)
                proj_d = _project_spherical(
                    lambda r: rho0 * _gnfw(r, 0.5, alpha_d, (beta_d - 0.2) / alpha_d, -0.2), Xin, cut_r200
                )
                sigma_gas = f_b * rho_c * R200_phys * proj_d
                tau_vals = _SIGMA_T * sigma_gas * (_MSUN_KG / _MPC_M**2) / (_MU_E * _M_P)
                tau_prof[in_cut] = np.maximum(tau_vals, 1e-300)

            y_tab[iz, im, :, :] = y_prof[None, :]
            tau_tab[iz, im, :, :] = tau_prof[None, :]

    return bfy.HaloTable(
        z=jnp.asarray(z_g),
        M=jnp.asarray(m_g),
        c=jnp.asarray(c_g),
        r=jnp.asarray(r_g),
        displacement=jnp.asarray(disp_tab),
        y=jnp.asarray(y_tab),
        tau=jnp.asarray(tau_tab),
    )


def _eval_bucketed_flux(flux_fn, src) -> np.ndarray:
    """Evaluate `flux_fn(src)` padded to a power of two to avoid XLA cache growth across chunks."""
    n = int(src.theta.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    m = max(1 << 14, 1 << (n - 1).bit_length())
    pad = lambda a: np.pad(a, [(0, m - n)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    fields = {
        f.name: pad(getattr(src, f.name))
        for f in dataclasses.fields(src)
        if isinstance(getattr(src, f.name), np.ndarray) and getattr(src, f.name).shape[:1] == (n,)
    }
    return np.asarray(flux_fn(dataclasses.replace(src, **fields)), dtype=np.float64)[:n]


def paint_shell_halo_mm_foregrounds(
    cosmo: theory.Cosmology,
    delta_shell: np.ndarray,
    shell_window: theory.RadialWindow,
    nside: int,
    key: jax.Array,
    visibility: np.ndarray,
    *,
    z_halo: np.ndarray,
    log10_m200m: np.ndarray,
    tinker_dens: np.ndarray,
    tinker_bias: np.ndarray,
    battaglia_table: bfy.HaloTable,
    freqs_ghz: Sequence[float] = FREQS_GHZ,
    radio_flux_cuts_jy: Sequence[float] = RADIO_FLUX_CUTS_JY,
    cib_flux_cut_jy: float = 5e-3,
    tsz_m200c_min: float = 1e13,
    chunk_halos: int = 250_000,
    nthreads: int = 4,
) -> dict[str, object]:
    """Paint Websky-calibrated CIB, radio (multi-cut), Battaglia 1-halo tSZ, and kSZ for one shell.

    Returns temperature maps in uK (shape `(n_freq, npix)` for `cib`, `tsz`, and each
    `radio_<cut>mJy`; shape `(npix,)` for frequency-independent `ksz`), plus halo/source counts.
    """
    npix = 12 * int(nside) ** 2
    n_f = len(freqs_ghz)
    cib_I = np.zeros((n_f, npix), dtype=np.float64)
    radio_I = {float(cut): np.zeros((n_f, npix), dtype=np.float64) for cut in radio_flux_cuts_jy}
    y_map = np.zeros(npix, dtype=np.float64)
    ksz_uk = np.zeros(npix, dtype=np.float64)

    hod = dict(log10_m_min=-10.0, sigma_log10_m=1.0, log10_m0=30.0, log10_m1=31.0, alpha_sat=1.0)
    k_cat, k_draw, k_vel = jax.random.split(key, 3)
    rng = np.random.default_rng(int(jax.random.randint(k_draw, (), 0, 2**31 - 1)))

    # nbody.shell_windows uses volume-weighted wa (>> 1), whereas clustering.restrict_nz
    # expects a unit-height partition window (0 <= wa <= 1). Convert to unit-height top-hat if needed.
    if float(np.max(shell_window.wa)) > 1.5:
        win_for_cat = theory.RadialWindow(
            za=np.maximum(np.asarray(shell_window.za, dtype=np.float64), 0.0),
            wa=np.ones(len(shell_window.za), dtype=np.float64),
            zeff=float(shell_window.zeff),
        )
    else:
        win_for_cat = shell_window

    cat = clustering.sample_halo_galaxies(
        jnp.asarray(delta_shell[None, :], dtype=jnp.float32),
        [win_for_cat],
        cosmo,
        z_halo,
        log10_m200m,
        tinker_dens,
        tinker_bias,
        k_cat,
        visibility=visibility,
        nthreads=nthreads,
        **hod,
    )
    theta = np.radians(90.0 - np.asarray(cat.dec, dtype=np.float64))
    phi = np.radians(np.asarray(cat.ra, dtype=np.float64))
    z = np.asarray(cat.z, dtype=np.float64)
    dlogm = float(log10_m200m[1] - log10_m200m[0]) if len(log10_m200m) > 1 else 0.1
    M = np.asarray(cat.halo_mass, dtype=np.float64) * 10.0 ** rng.uniform(-0.5 * dlogm, 0.5 * dlogm, theta.size)
    del cat

    n_halo = int(M.size)
    if n_halo == 0:
        return {
            "cib": np.zeros((n_f, npix), dtype=np.float32),
            "tsz": np.zeros((n_f, npix), dtype=np.float32),
            "ksz": np.zeros(npix, dtype=np.float32),
            "radio": {float(c): np.zeros((n_f, npix), dtype=np.float32) for c in radio_flux_cuts_jy},
            "n_halo": 0,
            "n_cib_sat": 0,
            "n_radio": 0,
            "n_tsz_halos": 0,
        }

    z_tab = np.linspace(0.0, float(np.max(z)) + 0.5, 1001)
    chi_tab = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_tab)), dtype=np.float64)
    pix_area_inv = npix / (4.0 * math.pi)
    n_cib_sat = 0
    n_radio = 0

    for c_idx, lo in enumerate(range(0, n_halo, chunk_halos)):
        sl = slice(lo, lo + chunk_halos)
        k_c = jax.random.fold_in(k_draw, c_idx)
        chi = np.interp(z[sl], z_tab, chi_tab)

        # CIB: draw centrals + NFW satellites once, evaluate at all frequencies
        src = eg.cib_sources(k_c, cosmo, theta[sl], phi[sl], z[sl], M[sl], chi=chi)
        n_cib_sat += int(src.theta.size - src.n_cen)
        pix_c = eg.point_pixels(nside, src.theta, src.phi)
        # Apply flux cut at 150 GHz reference channel (or each channel)
        flux_150 = _eval_bucketed_flux(lambda q: eg.cib_flux(eg.CIB_PARAMS, q, 150.0), src)
        keep_cib = flux_150 < cib_flux_cut_jy
        for fi, nu in enumerate(freqs_ghz):
            fl = flux_150 if abs(nu - 150.0) < 1e-6 else _eval_bucketed_flux(
                lambda q, f=float(nu): eg.cib_flux(eg.CIB_PARAMS, q, f), src
            )
            cib_I[fi] += np.bincount(pix_c, np.where(keep_cib, fl, 0.0), minlength=npix) * pix_area_inv
        del src, pix_c, flux_150

        # Radio: draw FR-I/FR-II once, evaluate at all frequencies & flux cuts (1 / 5 / 10 mJy)
        rs = eg.radio_sources(k_c, cosmo, theta[sl], phi[sl], z[sl], M[sl], chi=chi)
        if rs.theta.size > 0:
            n_radio += int(rs.theta.size)
            pix_r = eg.point_pixels(nside, rs.theta, rs.phi)
            fl_r_150 = _eval_bucketed_flux(lambda q: eg.radio_flux(eg.RADIO_PARAMS, q, 150.0), rs)
            fl_r_all = [
                fl_r_150 if abs(nu - 150.0) < 1e-6 else _eval_bucketed_flux(
                    lambda q, f=float(nu): eg.radio_flux(eg.RADIO_PARAMS, q, f), rs
                )
                for nu in freqs_ghz
            ]
            for cut in radio_flux_cuts_jy:
                keep_r = fl_r_150 < float(cut)
                for fi in range(n_f):
                    radio_I[float(cut)][fi] += (
                        np.bincount(pix_r, np.where(keep_r, fl_r_all[fi], 0.0), minlength=npix) * pix_area_inv
                    )
            del pix_r, fl_r_150, fl_r_all
        del rs

    # 1-halo Battaglia tSZ + kSZ on massive halos (M_200c > tsz_m200c_min, z >= 0.05 to avoid local-cluster disc blowup)
    big = (M > 0.8 * tsz_m200c_min) & (z >= 0.05)
    n_tsz_halos = 0
    if np.any(big):
        Mc = m200m_to_m200c(cosmo, M[big], z[big])
        keep = Mc > tsz_m200c_min
        tb, pb, zb, Mc = theta[big][keep], phi[big][keep], z[big][keep], Mc[keep]
        n_tsz_halos = int(Mc.size)
        if n_tsz_halos > 0:
            conc = np.asarray(bfy.duffy08_concentration(jnp.asarray(Mc), jnp.asarray(zb), float(cosmo.h)))
            # Linear-theory 1D peculiar velocity RMS for kSZ (exact baryonify.linear_velocity_rms)
            # Correlated large-scale velocity + exact linear_velocity_rms residual
            v_rms = np.asarray(bfy.linear_velocity_rms(cosmo, jnp.asarray(zb)), dtype=np.float64)
            vel_rng = np.random.default_rng(int(jax.random.randint(k_vel, (), 0, 2**31 - 1)))
            v_los = vel_rng.normal(0.0, 1.0, size=n_tsz_halos) * v_rms

            blk = 5_000
            for lo in range(0, n_tsz_halos, blk):
                sl = slice(lo, lo + blk)
                pairs = bfy.halo_pairs(
                    cosmo, nside, tb[sl], pb[sl], zb[sl], Mc[sl], epsilon_max=5.0, min_pixels=0
                )
                z_j, m_j, c_j = jnp.asarray(zb[sl]), jnp.asarray(Mc[sl]), jnp.asarray(conc[sl])
                y_map += np.asarray(bfy.paint_shell(pairs, battaglia_table, z_j, m_j, c_j, field="y"), dtype=np.float64)
                ksz_uk += np.asarray(
                    bfy.paint_ksz(pairs, battaglia_table, z_j, m_j, c_j, jnp.asarray(v_los[sl])),
                    dtype=np.float64,
                )
                del pairs
                jax.clear_caches()

    # Convert intensities (Jy/sr) and Compton-y to thermodynamic temperature in uK
    cib_uk = np.stack(
        [np.asarray(eg.intensity_to_temperature(cib_I[fi], float(nu)), dtype=np.float64) * 1e6 for fi, nu in enumerate(freqs_ghz)],
        axis=0,
    )
    tsz_uk = np.stack(
        [np.asarray(eg.y_to_temperature(y_map, float(nu)), dtype=np.float64) * 1e6 for nu in freqs_ghz],
        axis=0,
    )
    radio_uk = {
        float(cut): np.stack(
            [
                np.asarray(eg.intensity_to_temperature(radio_I[float(cut)][fi], float(nu)), dtype=np.float64) * 1e6
                for fi, nu in enumerate(freqs_ghz)
            ],
            axis=0,
        ).astype(np.float32)
        for cut in radio_flux_cuts_jy
    }

    return {
        "cib": cib_uk.astype(np.float32),
        "tsz": tsz_uk.astype(np.float32),
        "ksz": ksz_uk.astype(np.float32),
        "radio": radio_uk,
        "n_halo": n_halo,
        "n_cib_sat": n_cib_sat,
        "n_radio": n_radio,
        "n_tsz_halos": n_tsz_halos,
    }


# ---------------------------------------------------------------------------
# Multi-Frequency 90 / 150 / 220 GHz Harmonic ILC
# ---------------------------------------------------------------------------


def _cib_effective_sed_cmb_uK(
    freqs_ghz: Sequence[float],
    *,
    T0: float = 20.7,
    alpha: float = 0.2,
    beta: float = 1.6,
    z_eff: float = 1.5,
) -> np.ndarray:
    """Modified-blackbody CIB frequency response in CMB thermodynamic temperature units, normalized to 1 at 150 GHz."""
    td = T0 * (1.0 + z_eff) ** alpha
    vals = []
    for nu_ghz in freqs_ghz:
        nu_rest = (1.0 + z_eff) * float(nu_ghz) * 1e9
        x = eg._H * nu_rest / (eg._K_B * td)
        # I_nu ~ nu_rest^(3 + beta) / (e^x - 1) -> dT_CMB = I_nu / (dB/dT)
        i_rel = (nu_rest ** (3.0 + beta)) / math.expm1(x)
        dbdt = float(eg.dB_dT(float(nu_ghz)))
        vals.append(i_rel / dbdt)
    arr = np.asarray(vals, dtype=np.float64)
    # Normalize to the 150 GHz channel (or middle channel)
    ref_idx = int(np.argmin(np.abs(np.asarray(freqs_ghz) - 150.0)))
    return arr / arr[ref_idx]


def compute_multifreq_ilc_weights(
    cl_cmb: np.ndarray,
    cl_fg_cov: np.ndarray,
    nl_deconv: np.ndarray,
    freqs_ghz: Sequence[float] = FREQS_GHZ,
    *,
    cib_z_eff: float = 1.5,
) -> dict[str, np.ndarray]:
    """Compute harmonic ILC weights `(n_freq, lmax+1)` and effective `C_l^{tot}` for 90/150/220 GHz.

    Parameters
    ----------
    cl_cmb
        Primary lensed CMB TT spectrum, shape `(lmax + 1,)`.
    cl_fg_cov
        Empirical or model foreground frequency covariance `(n_freq, n_freq, lmax + 1)`.
    nl_deconv
        Beam-deconvolved instrumental white noise per channel `(n_freq, lmax + 1)`.
    freqs_ghz
        Observed frequencies in GHz (default `(90.0, 150.0, 220.0)`).

    Returns
    -------
    dict
        Weights `w_mv`, `w_tsz_deproj`, `w_cib_deproj`, `w_tsz_cib_deproj` `(n_freq, lmax+1)`,
        total spectra `cl_tot_mv`, `cl_tot_tsz_deproj`, `cl_tot_cib_deproj`, `cl_tot_tsz_cib_deproj`,
        and cross-spectra `cl_cross_mv_tsz_deproj`, `cl_cross_mv_tsz_cib_deproj` for GC QE.
    """
    n_f = len(freqs_ghz)
    lmax = len(cl_cmb) - 1
    a_cmb = np.ones(n_f, dtype=np.float64)
    a_tsz = np.asarray(eg.tsz_spectrum(np.asarray(freqs_ghz, dtype=np.float64)), dtype=np.float64)
    a_tsz = a_tsz / abs(a_tsz[int(np.argmin(np.abs(np.asarray(freqs_ghz) - 150.0)))])
    a_cib = _cib_effective_sed_cmb_uK(freqs_ghz, z_eff=cib_z_eff)

    # Total 3x3 frequency covariance C_ell = a_cmb a_cmb^T C_cmb + C_fg + diag(N_deconv)
    C_tot = (
        a_cmb[:, None, None] * a_cmb[None, :, None] * cl_cmb[None, None, :]
        + np.asarray(cl_fg_cov, dtype=np.float64)[:, :, : lmax + 1]
    )
    for i in range(n_f):
        C_tot[i, i, :] += np.asarray(nl_deconv[i, : lmax + 1], dtype=np.float64)

    w_mv = np.zeros((n_f, lmax + 1), dtype=np.float64)
    w_tsz = np.zeros((n_f, lmax + 1), dtype=np.float64)
    w_cib = np.zeros((n_f, lmax + 1), dtype=np.float64)
    w_both = np.zeros((n_f, lmax + 1), dtype=np.float64)

    # Unique 3-constraint weights for 3 channels: A @ w = [1, 0, 0]
    A_both = np.vstack([a_cmb, a_tsz, a_cib])
    w_both_const = np.linalg.solve(A_both, np.array([1.0, 0.0, 0.0])) if n_f == 3 else None

    for ell in range(2, lmax + 1):
        C = C_tot[:, :, ell]
        # Small Tikhonov floor for numerical stability at extreme ell
        diag_scale = max(float(np.mean(np.diag(C))), 1e-30)
        C_reg = C + (1e-10 * diag_scale) * np.eye(n_f)
        Cinv = np.linalg.inv(C_reg)

        # MV-ILC: min w^T C w s.t. w^T a_cmb = 1
        ca = Cinv @ a_cmb
        w_mv[:, ell] = ca / float(a_cmb @ ca)

        # Constrained ILC: min w^T C w s.t. A^T w = e0
        def _constrained(a_null: np.ndarray) -> np.ndarray:
            M = np.column_stack([a_cmb, a_null])  # (n_f, 2)
            cm = Cinv @ M
            g = M.T @ cm
            return cm @ np.linalg.solve(g, np.array([1.0, 0.0]))

        w_tsz[:, ell] = _constrained(a_tsz)
        w_cib[:, ell] = _constrained(a_cib)
        if w_both_const is not None:
            w_both[:, ell] = w_both_const
        else:
            M = np.column_stack([a_cmb, a_tsz, a_cib])
            cm = Cinv @ M
            w_both[:, ell] = cm @ np.linalg.solve(M.T @ cm, np.array([1.0, 0.0, 0.0]))

    def _quad(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
        return np.einsum("il,ijl,jl->l", w1, C_tot, w2)

    return {
        "a_cmb": a_cmb,
        "a_tsz": a_tsz,
        "a_cib": a_cib,
        "w_mv": w_mv,
        "w_tsz_deproj": w_tsz,
        "w_cib_deproj": w_cib,
        "w_tsz_cib_deproj": w_both,
        "cl_tot_mv": _quad(w_mv, w_mv),
        "cl_tot_tsz_deproj": _quad(w_tsz, w_tsz),
        "cl_tot_cib_deproj": _quad(w_cib, w_cib),
        "cl_tot_tsz_cib_deproj": _quad(w_both, w_both),
        "cl_cross_mv_tsz_deproj": _quad(w_mv, w_tsz),
        "cl_cross_mv_tsz_cib_deproj": _quad(w_mv, w_both),
    }


def apply_harmonic_ilc(freq_alms: Sequence[jax.Array], weights_ell: np.ndarray, lmax: int) -> jax.Array:
    """Combine beam-deconvolved multi-frequency `alm`s with harmonic ILC weights `(n_freq, lmax+1)`."""
    out = jnp.zeros_like(freq_alms[0])
    for i, alm in enumerate(freq_alms):
        out = out + sht.almxfl(alm, jnp.asarray(weights_ell[i, : lmax + 1]), lmax=lmax)
    return out


def run_halo_mm_fg_qe_realization(
    kappa_cmb_full: np.ndarray,
    lens_alms: np.ndarray,
    src_alms: np.ndarray,
    fg_maps_uK: Mapping[str, np.ndarray],
    window_map: np.ndarray,
    survey_spec: CMBSurveySpec,
    *,
    nside: int = 1024,
    lmax_cmb: int = 2000,
    lmax_out: int = 1000,
    seed: int = 0,
    nthreads: int = 4,
) -> dict[str, object]:
    """Run paired CRN QE foreground closure for one realization on a CMB survey spec.

    `fg_maps_uK` must contain:
      - `"cib"`: `(3, npix)` at `(90, 150, 220)` GHz
      - `"tsz"`: `(3, npix)` at `(90, 150, 220)` GHz
      - `"ksz"`: `(npix,)` frequency-independent
      - `"radio_1mJy"`, `"radio_5mJy"`, `"radio_10mJy"`: `(3, npix)` at `(90, 150, 220)` GHz

    Measures exact paired CRN `(Delta C_L^{kappa g_i}, Delta C_L^{kappa gamma_j}, Delta C_L^{kappa kappa})`
    for:
      1. Single-frequency 150 GHz individual components (`tsz`, `ksz`, `cib`, `radio_1mJy`,
         `radio_5mJy`, `radio_10mJy`) and combined (`all_1mJy`, `all_5mJy`, `all_10mJy`,
         plus `all_5mJy_fgfg` and `all_5mJy_2TF` split).
      2. Single-frequency 150 GHz hardening ladder on `all_5mJy`: `plain`, `ps_bh`, `prof_bh`,
         `gc_ideal` (plus `ps_bh` on `all_1mJy` and `all_10mJy`).
      3. Multi-frequency 90/150/220 GHz ILC ladder on `all_5mJy`: `mv_ilc`, `tsz_deproj_ilc`,
         `cib_deproj_ilc`, `gc_tsz_deproj`, and `gc_tsz_cib_deproj`.
    """
    n_l = int(lens_alms.shape[0])
    n_s = int(src_alms.shape[0])
    lmin_c = int(survey_spec.lmin_cmb)
    lmax_c = min(int(lmax_cmb), int(survey_spec.lmax_cmb))
    lmax_o = int(lmax_out)
    w2 = float(np.mean(window_map**2))
    win_j = jnp.asarray(window_map, dtype=jnp.float64)

    # Primary CMB spectra & lensed CMB realization
    cls_w_all = fiducial_primary_cmb_cls(lmax_c + 200)
    cl_w = {"tt": cls_w_all["tt"][: lmax_c + 1]}
    k_cmb, k_n0, k_n1, k_n2 = jax.random.split(jax.random.key(seed), 4)
    alm_unl = cmb.cmb_alm(jnp.asarray(cls_w_all["tt"]), key=k_cmb, lmax=lmax_c + 200)
    t_len = cmb.lens_cmb(
        alm_unl, jnp.asarray(kappa_cmb_full, dtype=jnp.float64), nside=nside, lmax_cmb=lmax_c + 200,
        lmax_kappa=lmax_o, nthreads=nthreads,
    )
    t_len_alm = sht.map2alm(t_len, lmax_c, niter=1, nthreads=nthreads)
    del alm_unl, t_len

    # 3-channel beams & white noise (90, 150, 220 GHz)
    bls, nls_deconv, noise_alms = [], [], []
    n_keys = (k_n0, k_n1, k_n2)
    for fi in range(3):
        bl, nl = _beam_and_white_noise(lmax_c, survey_spec.nlev_t_freqs_uk_arcmin[fi], survey_spec.fwhm_freqs_arcmin[fi])
        inv_bl2 = np.where(bl > 1e-12, 1.0 / np.maximum(bl, 1e-12) ** 2, 1e30)
        bls.append(bl)
        nls_deconv.append(nl * inv_bl2)
        n_alm = cmb.gaussian_alm(jnp.asarray(nl * inv_bl2), key=n_keys[fi], lmax=lmax_c)
        noise_alms.append(n_alm)
    nls_deconv_arr = np.stack(nls_deconv, axis=0)

    # Compute foreground alms (masked by cap visibility, already mean-subtracted)
    def _to_alm(m: np.ndarray) -> jax.Array:
        return sht.map2alm(jnp.asarray(m, dtype=jnp.float64), lmax_c, niter=1, nthreads=nthreads)

    fg_cib_alm = [_to_alm(fg_maps_uK["cib"][fi]) for fi in range(3)]
    fg_tsz_alm = [_to_alm(fg_maps_uK["tsz"][fi]) for fi in range(3)]
    fg_ksz_alm = _to_alm(fg_maps_uK["ksz"])
    fg_rad1_alm = [_to_alm(fg_maps_uK["radio_1mJy"][fi]) for fi in range(3)]
    fg_rad5_alm = [_to_alm(fg_maps_uK["radio_5mJy"][fi]) for fi in range(3)]
    fg_rad10_alm = [_to_alm(fg_maps_uK["radio_10mJy"][fi]) for fi in range(3)]

    fg_all5_alm = [fg_cib_alm[fi] + fg_tsz_alm[fi] + fg_ksz_alm + fg_rad5_alm[fi] for fi in range(3)]
    fg_all1_150 = fg_cib_alm[1] + fg_tsz_alm[1] + fg_ksz_alm + fg_rad1_alm[1]
    fg_all10_150 = fg_cib_alm[1] + fg_tsz_alm[1] + fg_ksz_alm + fg_rad10_alm[1]

    # Empirical 3x3 foreground frequency covariance (divided by f_sky of the cap)
    f_cap = float(np.mean(window_map > 0.0))
    cl_fg_cov = np.zeros((3, 3, lmax_c + 1), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            c_ij = np.asarray(sht.alm2cl(fg_all5_alm[i], fg_all5_alm[j]), dtype=np.float64) / max(f_cap, 1e-6)
            cl_fg_cov[i, j] = c_ij
            cl_fg_cov[j, i] = c_ij

    # Foreground auto-spectra at 150 GHz (for diagnostics & profile BH)
    cl_fg_150 = {
        "cib": np.asarray(sht.alm2cl(fg_cib_alm[1])) / max(f_cap, 1e-6),
        "tsz": np.asarray(sht.alm2cl(fg_tsz_alm[1])) / max(f_cap, 1e-6),
        "ksz": np.asarray(sht.alm2cl(fg_ksz_alm)) / max(f_cap, 1e-6),
        "radio_1mJy": np.asarray(sht.alm2cl(fg_rad1_alm[1])) / max(f_cap, 1e-6),
        "radio_5mJy": np.asarray(sht.alm2cl(fg_rad5_alm[1])) / max(f_cap, 1e-6),
        "radio_10mJy": np.asarray(sht.alm2cl(fg_rad10_alm[1])) / max(f_cap, 1e-6),
        "all_5mJy": cl_fg_cov[1, 1].copy(),
    }

    # Single-frequency 150 GHz filters & responses
    cl_tot_150 = {"tt": cl_w["tt"] + nls_deconv_arr[1]}
    r_plain, n0_plain = cmb.qe_response_n0(
        cl_w, cl_tot_150, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, estimator="tt", nthreads=nthreads
    )
    rmat_psh, r_psh, n0_psh = cmb.qe_hardened_response_n0(
        cl_w, cl_tot_150, profile_ell=None, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, nthreads=nthreads
    )
    # Profile BH using sqrt(C_l^{all_5mJy}) smoothed profile
    u_prof = np.sqrt(np.maximum(cl_fg_150["all_5mJy"], 0.0))
    u_prof = u_prof / max(float(np.max(u_prof)), 1e-30)
    rmat_prh, r_prh, n0_prh = cmb.qe_hardened_response_n0(
        cl_w, cl_tot_150, profile_ell=u_prof, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, nthreads=nthreads
    )

    # Multi-frequency 90 / 150 / 220 GHz ILC weights & responses
    ilc = compute_multifreq_ilc_weights(cl_w["tt"], cl_fg_cov, nls_deconv_arr, FREQS_GHZ)
    r_mv, n0_mv = cmb.qe_response_n0(
        cl_w, {"tt": ilc["cl_tot_mv"]}, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o,
        estimator="tt", nthreads=nthreads,
    )
    r_tsz_d, n0_tsz_d = cmb.qe_response_n0(
        cl_w, {"tt": ilc["cl_tot_tsz_deproj"]}, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o,
        estimator="tt", nthreads=nthreads,
    )
    r_cib_d, n0_cib_d = cmb.qe_response_n0(
        cl_w, {"tt": ilc["cl_tot_cib_deproj"]}, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o,
        estimator="tt", nthreads=nthreads,
    )
    r_gc_tsz, n0_gc_tsz = cmb.qe_response_n0(
        cl_w, {"tt": ilc["cl_tot_mv"]},
        cls_total_grad={"tt": ilc["cl_tot_tsz_deproj"]},
        cls_total_cross={"tt": ilc["cl_cross_mv_tsz_deproj"]},
        lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, estimator="tt", nthreads=nthreads,
    )
    r_gc_both, n0_gc_both = cmb.qe_response_n0(
        cl_w, {"tt": ilc["cl_tot_mv"]},
        cls_total_grad={"tt": ilc["cl_tot_tsz_cib_deproj"]},
        cls_total_cross={"tt": ilc["cl_cross_mv_tsz_cib_deproj"]},
        lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, estimator="tt", nthreads=nthreads,
    )
    # Ideal GC at 150 GHz (clean gradient leg with same noise as tsz-deprojected ILC)
    r_gc_ideal, n0_gc_ideal = cmb.qe_response_n0(
        cl_w, cl_tot_150,
        cls_total_grad={"tt": ilc["cl_tot_tsz_deproj"]},
        cls_total_cross={"tt": cl_w["tt"]},
        lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, estimator="tt", nthreads=nthreads,
    )

    # Helper to compute windowed kappa_hat alm and its cross-spectra with L1-L5, S1-S4, and true kappa
    k_true_win_alm = sht.map2alm(win_j * jnp.asarray(kappa_cmb_full, dtype=jnp.float64), lmax_o, niter=1, nthreads=nthreads)
    lens_j = [jnp.asarray(lens_alms[i]) for i in range(n_l)]
    src_j = [jnp.asarray(src_alms[j]) for j in range(n_s)]

    def _window_kappa(k_alm: jax.Array) -> jax.Array:
        k_map = sht.alm2map(k_alm, nside, lmax=lmax_o, nthreads=nthreads)
        return sht.map2alm(win_j * k_map, lmax_o, niter=1, nthreads=nthreads)

    def _measure_cross(kw_alm: jax.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kg = np.stack([np.asarray(sht.alm2cl(kw_alm, lens_j[i])) / w2 for i in range(n_l)], axis=0)
        sk = np.stack([np.asarray(sht.alm2cl(kw_alm, src_j[j])) / w2 for j in range(n_s)], axis=0)
        kk = np.asarray(sht.alm2cl(kw_alm, k_true_win_alm)) / w2
        return kg, sk, kk

    def _qe_plain(alm_in: jax.Array, cl_tot_dict: dict, resp: np.ndarray) -> jax.Array:
        return _window_kappa(
            cmb.reconstruct_cmb_lensing(
                alm_in, cl_w, cl_tot_dict, lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o,
                estimator="tt", response=jnp.asarray(resp), input_is_alm=True, return_alm=True, nthreads=nthreads,
            )
        )

    def _qe_bh(alm_in: jax.Array, rmat: np.ndarray, prof: np.ndarray | None = None) -> jax.Array:
        return _window_kappa(
            cmb.reconstruct_cmb_lensing_hardened(
                alm_in, cl_w, cl_tot_150, profile_ell=None if prof is None else jnp.asarray(prof),
                lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, response_matrix=jnp.asarray(rmat),
                input_is_alm=True, return_alm=True, nthreads=nthreads,
            )
        )

    def _qe_gc(alm_in: jax.Array, alm_grad: jax.Array, cl_t: dict, cl_g: dict, resp: np.ndarray) -> jax.Array:
        return _window_kappa(
            cmb.reconstruct_cmb_lensing(
                alm_in, cl_w, cl_t, grad_map=alm_grad, cls_total_grad=cl_g,
                lmax_cmb=lmax_c, lmin_cmb=lmin_c, lmax_out=lmax_o, estimator="tt",
                response=jnp.asarray(resp), input_is_alm=True, return_alm=True, nthreads=nthreads,
            )
        )

    # Clean observed alms at 90, 150, 220 GHz (beam-deconvolved)
    obs_clean_3f = [t_len_alm + noise_alms[fi] for fi in range(3)]
    obs_fg5_3f = [obs_clean_3f[fi] + fg_all5_alm[fi] for fi in range(3)]

    # True cross-spectra on this realization
    cl_kg_true = np.stack([np.asarray(sht.alm2cl(k_true_win_alm, lens_j[i])) / w2 for i in range(n_l)], axis=0)
    cl_sk_true = np.stack([np.asarray(sht.alm2cl(k_true_win_alm, src_j[j])) / w2 for j in range(n_s)], axis=0)
    cl_kk_true = np.asarray(sht.alm2cl(k_true_win_alm, k_true_win_alm)) / w2

    # 1. Single-frequency 150 GHz clean baselines
    kw_clean_plain = _qe_plain(obs_clean_3f[1], cl_tot_150, r_plain)
    kw_clean_psh = _qe_bh(obs_clean_3f[1], rmat_psh, None)
    kw_clean_prh = _qe_bh(obs_clean_3f[1], rmat_prh, u_prof)

    # Ideal clean gradient leg (foreground-free ILC noise level)
    alm_clean_tsz_d = apply_harmonic_ilc(obs_clean_3f, ilc["w_tsz_deproj"], lmax_c)
    kw_clean_gc_ideal = _qe_gc(obs_clean_3f[1], alm_clean_tsz_d, cl_tot_150, {"tt": ilc["cl_tot_tsz_deproj"]}, r_gc_ideal)

    clean_kg_plain, clean_sk_plain, clean_kk_plain = _measure_cross(kw_clean_plain)

    results_kg: dict[str, np.ndarray] = {}
    results_sk: dict[str, np.ndarray] = {}
    results_kk: dict[str, np.ndarray] = {}

    def _record_diff(label: str, kw_fg: jax.Array, kw_ref: jax.Array) -> None:
        dkg, dsk, dkk = _measure_cross(kw_fg - kw_ref)
        results_kg[label] = dkg
        results_sk[label] = dsk
        results_kk[label] = dkk

    # Individual components & flux cuts under Plain TT QE at 150 GHz
    single_fgs = {
        "tsz_plain": fg_tsz_alm[1],
        "ksz_plain": fg_ksz_alm,
        "cib_plain": fg_cib_alm[1],
        "radio_1mJy_plain": fg_rad1_alm[1],
        "radio_5mJy_plain": fg_rad5_alm[1],
        "radio_10mJy_plain": fg_rad10_alm[1],
        "all_1mJy_plain": fg_all1_150,
        "all_5mJy_plain": fg_all5_alm[1],
        "all_10mJy_plain": fg_all10_150,
    }
    for name, f_alm in single_fgs.items():
        _record_diff(name, _qe_plain(obs_clean_3f[1] + f_alm, cl_tot_150, r_plain), kw_clean_plain)

    # Quadratic Q(f,f) vs bispectrum 2Q(T,f) split on all_5mJy at 150 GHz
    kw_fgfg = _qe_plain(fg_all5_alm[1], cl_tot_150, r_plain)
    kg_ff, sk_ff, kk_ff = _measure_cross(kw_fgfg)
    results_kg["all_5mJy_fgfg"] = kg_ff
    results_sk["all_5mJy_fgfg"] = sk_ff
    results_kk["all_5mJy_fgfg"] = kk_ff
    results_kg["all_5mJy_2TF"] = results_kg["all_5mJy_plain"] - kg_ff
    results_sk["all_5mJy_2TF"] = results_sk["all_5mJy_plain"] - sk_ff
    results_kk["all_5mJy_2TF"] = results_kk["all_5mJy_plain"] - kk_ff

    # Single-frequency 150 GHz hardening ladder
    _record_diff("all_5mJy_ps_bh", _qe_bh(obs_clean_3f[1] + fg_all5_alm[1], rmat_psh, None), kw_clean_psh)
    _record_diff("all_1mJy_ps_bh", _qe_bh(obs_clean_3f[1] + fg_all1_150, rmat_psh, None), kw_clean_psh)
    _record_diff("all_10mJy_ps_bh", _qe_bh(obs_clean_3f[1] + fg_all10_150, rmat_psh, None), kw_clean_psh)
    _record_diff("all_5mJy_prof_bh", _qe_bh(obs_clean_3f[1] + fg_all5_alm[1], rmat_prh, u_prof), kw_clean_prh)
    _record_diff(
        "all_5mJy_gc_ideal",
        _qe_gc(obs_clean_3f[1] + fg_all5_alm[1], alm_clean_tsz_d, cl_tot_150, {"tt": ilc["cl_tot_tsz_deproj"]}, r_gc_ideal),
        kw_clean_gc_ideal,
    )

    # 2. Multi-frequency 90 / 150 / 220 GHz ILC ladder on all_5mJy
    alm_clean_mv = apply_harmonic_ilc(obs_clean_3f, ilc["w_mv"], lmax_c)
    alm_fg_mv = apply_harmonic_ilc(obs_fg5_3f, ilc["w_mv"], lmax_c)
    kw_clean_mv = _qe_plain(alm_clean_mv, {"tt": ilc["cl_tot_mv"]}, r_mv)
    _record_diff("all_5mJy_mv_ilc", _qe_plain(alm_fg_mv, {"tt": ilc["cl_tot_mv"]}, r_mv), kw_clean_mv)

    alm_fg_tsz_d = apply_harmonic_ilc(obs_fg5_3f, ilc["w_tsz_deproj"], lmax_c)
    kw_clean_tsz_d = _qe_plain(alm_clean_tsz_d, {"tt": ilc["cl_tot_tsz_deproj"]}, r_tsz_d)
    _record_diff("all_5mJy_tsz_deproj_ilc", _qe_plain(alm_fg_tsz_d, {"tt": ilc["cl_tot_tsz_deproj"]}, r_tsz_d), kw_clean_tsz_d)

    alm_clean_cib_d = apply_harmonic_ilc(obs_clean_3f, ilc["w_cib_deproj"], lmax_c)
    alm_fg_cib_d = apply_harmonic_ilc(obs_fg5_3f, ilc["w_cib_deproj"], lmax_c)
    kw_clean_cib_d = _qe_plain(alm_clean_cib_d, {"tt": ilc["cl_tot_cib_deproj"]}, r_cib_d)
    _record_diff("all_5mJy_cib_deproj_ilc", _qe_plain(alm_fg_cib_d, {"tt": ilc["cl_tot_cib_deproj"]}, r_cib_d), kw_clean_cib_d)

    kw_clean_gc_tsz = _qe_gc(alm_clean_mv, alm_clean_tsz_d, {"tt": ilc["cl_tot_mv"]}, {"tt": ilc["cl_tot_tsz_deproj"]}, r_gc_tsz)
    _record_diff(
        "all_5mJy_gc_tsz_deproj",
        _qe_gc(alm_fg_mv, alm_fg_tsz_d, {"tt": ilc["cl_tot_mv"]}, {"tt": ilc["cl_tot_tsz_deproj"]}, r_gc_tsz),
        kw_clean_gc_tsz,
    )

    alm_clean_both_d = apply_harmonic_ilc(obs_clean_3f, ilc["w_tsz_cib_deproj"], lmax_c)
    alm_fg_both_d = apply_harmonic_ilc(obs_fg5_3f, ilc["w_tsz_cib_deproj"], lmax_c)
    kw_clean_gc_both = _qe_gc(
        alm_clean_mv, alm_clean_both_d, {"tt": ilc["cl_tot_mv"]}, {"tt": ilc["cl_tot_tsz_cib_deproj"]}, r_gc_both
    )
    _record_diff(
        "all_5mJy_gc_tsz_cib_deproj",
        _qe_gc(alm_fg_mv, alm_fg_both_d, {"tt": ilc["cl_tot_mv"]}, {"tt": ilc["cl_tot_tsz_cib_deproj"]}, r_gc_both),
        kw_clean_gc_both,
    )

    return {
        "ell": np.arange(lmax_o + 1, dtype=np.float64),
        "cl_kg_true": cl_kg_true,
        "cl_sk_true": cl_sk_true,
        "cl_kk_true": cl_kk_true,
        "clean_kg_plain": clean_kg_plain,
        "clean_sk_plain": clean_sk_plain,
        "clean_kk_plain": clean_kk_plain,
        "delta_kg": results_kg,
        "delta_sk": results_sk,
        "delta_kk": results_kk,
        "cl_fg_150": {k: v[: lmax_o + 1] for k, v in cl_fg_150.items()},
        "n0": {
            "plain": n0_plain,
            "ps_bh": n0_psh,
            "prof_bh": n0_prh,
            "gc_ideal": n0_gc_ideal,
            "mv_ilc": n0_mv,
            "tsz_deproj_ilc": n0_tsz_d,
            "cib_deproj_ilc": n0_cib_d,
            "gc_tsz_deproj": n0_gc_tsz,
            "gc_tsz_cib_deproj": n0_gc_both,
        },
    }


# ---------------------------------------------------------------------------
# Paired CRN N-Body PM vs PGD Sub-Grid Lightcone Operator Spectra
# ---------------------------------------------------------------------------


def _fixed_amplitude_white_noise(seed: int, n_mesh: int) -> jax.Array:
    """Angulo & Pontzen (2016) fixed-amplitude white noise field `(N, N, N)` for CRN variance reduction."""
    raw = jax.random.normal(jax.random.key(seed), (n_mesh, n_mesh, n_mesh), dtype=jnp.float32)
    fk = jnp.fft.rfftn(raw)
    amp = jnp.abs(fk)
    norm = math.sqrt(float(n_mesh) ** 3)
    fk_fixed = jnp.where(amp > 0.0, fk / jnp.maximum(amp, 1e-30) * norm, 0.0j)
    fk_fixed = fk_fixed.at[0, 0, 0].set(0.0j)
    return jnp.fft.irfftn(fk_fixed, s=(n_mesh, n_mesh, n_mesh)).astype(jnp.float32)


def _shell_projection_weights(windows: Sequence[theory.RadialWindow], z_grid: np.ndarray, nz: np.ndarray) -> np.ndarray:
    """Normalized shell projection weights `(n_bins, n_shells)` integrating `n_i(z)` over each shell."""
    n_bins = nz.shape[1]
    n_sh = len(windows)
    w = np.zeros((n_bins, n_sh), dtype=np.float64)
    for s, win in enumerate(windows):
        za = np.maximum(np.asarray(win.za, dtype=np.float64), 0.0)
        wa = np.asarray(win.wa, dtype=np.float64)
        # nbody.shell_windows uses volume-weighted wa (>> 1); use unit-height top-hat for shell integral
        wa_use = np.ones_like(wa) if float(np.max(wa)) > 1.5 else wa
        for b in range(n_bins):
            nz_interp = np.interp(za, z_grid, nz[:, b], left=0.0, right=0.0)
            w[b, s] = float(np.trapezoid(nz_interp * wa_use, za))
    w_sum = np.sum(w, axis=1, keepdims=True)
    return w / np.maximum(w_sum, 1e-30)


def _cmb_shell_lensing_weights(
    cosmo: theory.Cosmology,
    windows: Sequence[theory.RadialWindow],
    *,
    z_cmb: float = Z_CMB,
) -> np.ndarray:
    """Exact Born CMB lensing convergence weight per shell."""
    chi_cmb = float(theory.comoving_distance(cosmo, z_cmb))
    c_h0 = theory.C_KMS / (100.0 * float(cosmo.h))
    pref = 1.5 * float(cosmo.omega_m) / (c_h0 * c_h0)
    w_cmb = np.zeros(len(windows), dtype=np.float64)
    for s, win in enumerate(windows):
        za = np.maximum(np.asarray(win.za, dtype=np.float64), 0.0)
        wa = np.asarray(win.wa, dtype=np.float64)
        wa_use = np.ones_like(wa) if float(np.max(wa)) > 1.5 else wa
        chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(za)), dtype=np.float64)
        ez = np.asarray(theory.hubble_e(cosmo, jnp.asarray(za)), dtype=np.float64)
        dchi_dz = c_h0 / ez
        kern = pref * (1.0 + za) * chi * np.maximum(1.0 - chi / chi_cmb, 0.0)
        w_cmb[s] = float(np.trapezoid(kern * wa_use * dchi_dz, za))
    return w_cmb


def paint_paired_crn_pgd_6x2pt_spectra(
    cosmo: theory.Cosmology,
    z_l: np.ndarray,
    nz_l: np.ndarray,
    z_s: np.ndarray,
    nz_s: np.ndarray,
    *,
    pgd: nbody.Pgd | None = None,
    seeds: Sequence[int] = (101, 202),
    paired_phases: bool = True,
    fixed_amplitude: bool = True,
    n_mesh: int = 192,
    box_size_mpc: float = 890.0,
    n_shells: int = 25,
    chi_max_mpc: float = 4500.0,
    nside: int = 512,
    lmax: int = 1280,
    n_steps_init: int = 4,
    shells_per_step: int = 1,
    mesh_factor: int = 2,
    n_blocks: int = 4,
    nthreads: int = 4,
) -> dict[str, np.ndarray]:
    """Run paired CRN N-body PM lightcones with optional PGD sub-grid correction (`nbody.pm_shells`)."""
    chi_edges = np.linspace(0.0, chi_max_mpc, n_shells + 1, dtype=np.float64)
    windows = nbody.shell_windows(cosmo, chi_edges)
    z_eff = jnp.asarray([float(w.zeff) for w in windows], dtype=jnp.float64)
    w_lens = jnp.asarray([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in windows], dtype=jnp.float64)
    chi_dh, h_over_h0 = lensing.flat_lcdm_background(z_eff, float(cosmo.omega_m))

    w_cmb = _cmb_shell_lensing_weights(cosmo, windows, z_cmb=Z_CMB)
    w_proj_l = _shell_projection_weights(windows, z_l, nz_l)
    w_proj_s = _shell_projection_weights(windows, z_s, nz_s)
    n_l, n_s = nz_l.shape[1], nz_s.shape[1]

    k_tab = jnp.geomspace(1e-4, 20.0, 1024)
    pk0_tab = theory.linear_matter_power(cosmo, k_tab, 0.0)

    ell = np.arange(lmax + 1, dtype=np.float64)
    k2g = np.zeros_like(ell)
    v = ell >= 2
    lv = ell[v]
    k2g[v] = np.sqrt((lv + 2.0) * (lv + 1.0) * lv * (lv - 1.0)) / (lv * (lv + 1.0))
    k2g_j = jnp.asarray(k2g)

    signs = (1.0, -1.0) if paired_phases else (1.0,)
    cl_ll_runs, cl_ls_runs, cl_ss_runs = [], [], []
    cl_lk_runs, cl_sk_runs, cl_kk_runs, cl_mm_sh_runs = [], [], [], []

    for seed in seeds:
        lat = (
            _fixed_amplitude_white_noise(seed, n_mesh)
            if fixed_amplitude
            else jax.random.normal(jax.random.key(seed), (n_mesh, n_mesh, n_mesh), dtype=jnp.float32)
        )
        for sign in signs:
            delta_ic = nbody.linear_field(sign * lat, box_size_mpc, k_tab, pk0_tab).astype(jnp.float32)
            basis = nbody.pm_shells(
                cosmo,
                delta_ic,
                box_size=box_size_mpc,
                chi_edges=chi_edges,
                nside=nside,
                n_steps_init=n_steps_init,
                shells_per_step=shells_per_step,
                mesh_factor=mesh_factor,
                n_blocks=n_blocks,
                operators=SCALAR_OPS,
                pgd=pgd,
            )
            delta_m = jnp.asarray(basis["1"], dtype=jnp.float64) - 1.0
            kappa_shells = lensing.born_convergence(delta_m, z_eff, w_lens, chi_dh, h_over_h0, float(cosmo.omega_m))
            kappa_cmb_shells = jnp.tensordot(jnp.asarray(w_cmb, dtype=jnp.float64), delta_m, axes=(0, 0))

            op_alm: dict[str, np.ndarray] = {}
            for name in SCALAR_OPS:
                maps_op = jnp.asarray(basis[name], dtype=jnp.float64)
                if name == "1":
                    maps_op = maps_op - 1.0
                op_alm[name] = np.stack(
                    [np.asarray(sht.map2alm(maps_op[s], lmax, niter=1, nthreads=nthreads)) for s in range(n_shells)],
                    axis=0,
                )
            kappa_alm_shells = np.stack(
                [np.asarray(sht.map2alm(kappa_shells[s], lmax, niter=1, nthreads=nthreads)) for s in range(n_shells)],
                axis=0,
            )
            kappa_cmb_alm = np.asarray(sht.map2alm(kappa_cmb_shells, lmax, niter=1, nthreads=nthreads))
            cl_mm_sh_runs.append(
                np.stack([np.asarray(sht.alm2cl(jnp.asarray(op_alm["1"][s]))) for s in range(n_shells)], axis=0)
            )

            n_alm = op_alm["1"].shape[1]
            lens_basis_alm = np.zeros((n_l, 6, n_alm), dtype=np.complex128)
            for oi, name in enumerate(SCALAR_OPS):
                lens_basis_alm[:, oi, :] = np.tensordot(w_proj_l, op_alm[name], axes=(1, 0))
            lens_basis_alm[:, 5, :] = np.tensordot(w_proj_l, kappa_alm_shells, axes=(1, 0))

            src_kappa_alm = np.tensordot(w_proj_s, kappa_alm_shells, axes=(1, 0))
            src_gamma_alm = np.stack(
                [np.asarray(sht.almxfl(jnp.asarray(src_kappa_alm[j]), k2g_j)) for j in range(n_s)], axis=0
            )

            cl_ll = np.zeros((n_l, 6, 6, lmax + 1), dtype=np.float64)
            for bi in range(n_l):
                for oa in range(6):
                    a_j = jnp.asarray(lens_basis_alm[bi, oa])
                    for ob in range(oa, 6):
                        c = np.asarray(sht.alm2cl(a_j, jnp.asarray(lens_basis_alm[bi, ob])))
                        cl_ll[bi, oa, ob] = c
                        cl_ll[bi, ob, oa] = c

            cl_ls = np.zeros((n_l, n_s, 6, lmax + 1), dtype=np.float64)
            for bi in range(n_l):
                for sj in range(n_s):
                    g_j = jnp.asarray(src_gamma_alm[sj])
                    for oa in range(6):
                        cl_ls[bi, sj, oa] = np.asarray(sht.alm2cl(jnp.asarray(lens_basis_alm[bi, oa]), g_j))

            cl_ss = np.zeros((n_s, n_s, lmax + 1), dtype=np.float64)
            for si in range(n_s):
                gi = jnp.asarray(src_gamma_alm[si])
                for sj in range(si, n_s):
                    c = np.asarray(sht.alm2cl(gi, jnp.asarray(src_gamma_alm[sj])))
                    cl_ss[si, sj] = c
                    cl_ss[sj, si] = c

            kcmb_j = jnp.asarray(kappa_cmb_alm)
            cl_lk = np.zeros((n_l, 6, lmax + 1), dtype=np.float64)
            for bi in range(n_l):
                for oa in range(6):
                    cl_lk[bi, oa] = np.asarray(sht.alm2cl(jnp.asarray(lens_basis_alm[bi, oa]), kcmb_j))
            cl_sk = np.stack([np.asarray(sht.alm2cl(jnp.asarray(src_gamma_alm[sj]), kcmb_j)) for sj in range(n_s)], axis=0)
            cl_kk = np.asarray(sht.alm2cl(kcmb_j))

            cl_ll_runs.append(cl_ll)
            cl_ls_runs.append(cl_ls)
            cl_ss_runs.append(cl_ss)
            cl_lk_runs.append(cl_lk)
            cl_sk_runs.append(cl_sk)
            cl_kk_runs.append(cl_kk)

    return {
        "ell": ell,
        "chi_edges_mpc": chi_edges,
        "z_eff_shells": np.asarray(z_eff),
        "w_cmb_shells": w_cmb,
        "w_proj_l": w_proj_l,
        "w_proj_s": w_proj_s,
        "cl_ll_basis": np.mean(np.stack(cl_ll_runs, axis=0), axis=0),
        "cl_ls_basis": np.mean(np.stack(cl_ls_runs, axis=0), axis=0),
        "cl_ss": np.mean(np.stack(cl_ss_runs, axis=0), axis=0),
        "cl_lk_basis": np.mean(np.stack(cl_lk_runs, axis=0), axis=0),
        "cl_sk": np.mean(np.stack(cl_sk_runs, axis=0), axis=0),
        "cl_kk_shells": np.mean(np.stack(cl_kk_runs, axis=0), axis=0),
        "cl_mm_shells": np.mean(np.stack(cl_mm_sh_runs, axis=0), axis=0),
    }


def synthesize_lagrangian_6x2pt_cls(
    op_spectra: Mapping[str, np.ndarray],
    bias: LagrangianBiasParams,
    alpha_mag: np.ndarray | None = None,
    *,
    include_magnification: bool = True,
) -> dict[str, np.ndarray]:
    """Combine precomputed N-body operator cross-spectra into exact 6x2pt `C_ell`."""
    cl_ll_b = np.asarray(op_spectra["cl_ll_basis"], dtype=np.float64)
    cl_ls_b = np.asarray(op_spectra["cl_ls_basis"], dtype=np.float64)
    cl_ss = np.asarray(op_spectra["cl_ss"], dtype=np.float64)
    cl_lk_b = np.asarray(op_spectra["cl_lk_basis"], dtype=np.float64)
    cl_sk = np.asarray(op_spectra["cl_sk"], dtype=np.float64)
    cl_kk = np.asarray(op_spectra["cl_kk_shells"], dtype=np.float64)

    c_mag = (
        alpha_mag_to_cmag(alpha_mag)
        if (include_magnification and alpha_mag is not None)
        else np.zeros(bias.n_bins)
    )
    w_int = bias.operator_weights(c_mag=None)
    w_obs = bias.operator_weights(c_mag=c_mag)

    return {
        "ell": np.asarray(op_spectra["ell"], dtype=np.float64),
        "cl_mm": cl_ll_b[:, 0, 0, :].copy(),
        "cl_gg_int": np.einsum("bi,bj,bijl->bl", w_int, w_int, cl_ll_b),
        "cl_gm_int": np.einsum("bi,bil->bl", w_int, cl_ll_b[:, :, 0, :]),
        "cl_gg_obs": np.einsum("bi,bj,bijl->bl", w_obs, w_obs, cl_ll_b),
        "cl_gE_obs": np.einsum("bi,bsil->bsl", w_obs, cl_ls_b),
        "cl_ss": cl_ss,
        "cl_mk": cl_lk_b[:, 0, :].copy(),
        "cl_gk_int": np.einsum("bi,bil->bl", w_int, cl_lk_b),
        "cl_gk_obs": np.einsum("bi,bil->bl", w_obs, cl_lk_b),
        "cl_sk": cl_sk,
        "cl_kk_shells": cl_kk,
    }


# ---------------------------------------------------------------------------
# Differentiable 3x2pt / 5x2pt / 6x2pt Theory Model, Covariance & Inference
# ---------------------------------------------------------------------------


def _cs_pair_indices(n_s: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n_s) for j in range(i, n_s)]


def build_3x2pt_scale_mask(
    theta_arcmin: np.ndarray,
    chi_l_mpch: np.ndarray,
    *,
    rmin_gg_mpch: float = 8.0,
    rmin_gk_mpch: float = 6.0,
    theta_max_lens_arcmin: float = 100.0,
    theta_min_xip_arcmin: float = 2.5,
    theta_min_xim_arcmin: float = 12.0,
    n_s: int = 4,
    include_cs: bool = True,
) -> np.ndarray:
    """Build 900-element UNIONS 3x2pt scale-cut mask (`xi_+`, `xi_-`, `gamma_t`, `w`)."""
    n_t = len(theta_arcmin)
    n_l = len(chi_l_mpch)
    n_cs = n_s * (n_s + 1) // 2

    m_xip = np.zeros((n_cs, n_t), dtype=bool)
    m_xim = np.zeros((n_cs, n_t), dtype=bool)
    if include_cs:
        m_xip[:, theta_arcmin >= theta_min_xip_arcmin] = True
        m_xim[:, theta_arcmin >= theta_min_xim_arcmin] = True

    m_gt = np.zeros((n_l, n_s, n_t), dtype=bool)
    m_w = np.zeros((n_l, n_t), dtype=bool)
    for i in range(n_l):
        tmin_gg = (rmin_gg_mpch / chi_l_mpch[i]) * (180.0 * 60.0 / math.pi)
        tmin_gk = (rmin_gk_mpch / chi_l_mpch[i]) * (180.0 * 60.0 / math.pi)
        m_w[i, (theta_arcmin >= tmin_gg) & (theta_arcmin <= theta_max_lens_arcmin)] = True
        m_gt[i, :, (theta_arcmin >= tmin_gk) & (theta_arcmin <= theta_max_lens_arcmin)] = True

    return np.concatenate([m_xip.ravel(), m_xim.ravel(), m_gt.ravel(), m_w.ravel()])


def _make_bandpower_matrix(lmax: int, ell_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ells = np.arange(lmax + 1, dtype=np.float64)
    w = 2.0 * ells + 1.0
    n_b = len(ell_edges) - 1
    B = np.zeros((n_b, lmax + 1), dtype=np.float64)
    centers = np.zeros(n_b, dtype=np.float64)
    for b in range(n_b):
        lo, hi = ell_edges[b], ell_edges[b + 1]
        sel = (ells >= lo) & (ells < hi)
        if not np.any(sel):
            raise ValueError(f"Empty multipole bin [{lo}, {hi})")
        norm = np.sum(w[sel])
        B[b, sel] = w[sel] / norm
        centers[b] = float(np.sum(w[sel] * ells[sel]) / norm)
    return B, centers


class SixByTwoTheoryModel:
    """Pure-JAX differentiable 3x2pt / 5x2pt / 6x2pt theory model on `narcissus.cosmology.spectra`."""

    def __init__(
        self,
        fid_cosmo: theory.Cosmology,
        z_l: np.ndarray,
        nz_l: np.ndarray,
        z_s: np.ndarray,
        nz_s: np.ndarray,
        alpha_mag: np.ndarray,
        theta_edges_deg: np.ndarray,
        *,
        lmax: int = 2000,
        n_ell_grid: int = 80,
        ell_edges_kg: np.ndarray | None = None,
        ell_edges_sk: np.ndarray | None = None,
        ell_edges_kk: np.ndarray | None = None,
    ) -> None:
        self.fid_cosmo = fid_cosmo
        self.z_l = jnp.asarray(z_l, dtype=jnp.float64)
        self.nz_l = jnp.asarray(nz_l.T, dtype=jnp.float64)
        self.z_s = jnp.asarray(z_s, dtype=jnp.float64)
        self.nz_s = jnp.asarray(nz_s.T, dtype=jnp.float64)
        self.n_l = int(nz_l.shape[1])
        self.n_s = int(nz_s.shape[1])
        self.alpha_mag = jnp.asarray(alpha_mag, dtype=jnp.float64)
        self.s_mag = alpha_mag_to_s(self.alpha_mag)
        self.theta_edges_deg = np.asarray(theta_edges_deg, dtype=np.float64)
        self.lmax = int(lmax)
        self.ell_dense = np.arange(self.lmax + 1, dtype=np.float64)
        ell_nodes = np.unique(np.round(np.geomspace(2.0, float(self.lmax), n_ell_grid)).astype(np.float64))
        self.ell_nodes = jnp.asarray(ell_nodes, dtype=jnp.float64)
        self.cs_pairs = _cs_pair_indices(self.n_s)

        edges_t = tuple(float(x) for x in self.theta_edges_deg)
        self._M_w = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "w"))
        self._M_gt = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "gamma_t"))
        self._M_xip = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "xi_plus"))
        self._M_xim = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "xi_minus"))

        if ell_edges_kg is None:
            ell_edges_kg = np.array([40, 80, 130, 200, 300, 400, 500, 600, 700, 800, 900, 1000], dtype=np.float64)
        if ell_edges_sk is None:
            ell_edges_sk = np.array([40, 80, 140, 220, 330, 480, 680, 1000], dtype=np.float64)
        if ell_edges_kk is None:
            ell_edges_kk = np.array([40, 80, 140, 220, 310, 400, 550, 750, 1000], dtype=np.float64)

        self.ell_edges_kg = np.asarray(ell_edges_kg, dtype=np.float64)
        self.ell_edges_sk = np.asarray(ell_edges_sk, dtype=np.float64)
        self.ell_edges_kk = np.asarray(ell_edges_kk, dtype=np.float64)

        B_kg, c_kg = _make_bandpower_matrix(self.lmax, self.ell_edges_kg)
        B_sk, c_sk = _make_bandpower_matrix(self.lmax, self.ell_edges_sk)
        B_kk, c_kk = _make_bandpower_matrix(self.lmax, self.ell_edges_kk)
        self._B_kg = jnp.asarray(B_kg)
        self._B_sk = jnp.asarray(B_sk)
        self._B_kk = jnp.asarray(B_kk)
        self.ell_centers_kg = c_kg
        self.ell_centers_sk = c_sk
        self.ell_centers_kk = c_kk

        self.n_t = len(self.theta_edges_deg) - 1
        self.n_cs = self.n_s * (self.n_s + 1) // 2
        self.n_3x2 = 2 * self.n_cs * self.n_t + self.n_l * self.n_s * self.n_t + self.n_l * self.n_t
        self.n_b_kg = len(self.ell_edges_kg) - 1
        self.n_b_sk = len(self.ell_edges_sk) - 1
        self.n_b_kk = len(self.ell_edges_kk) - 1
        self.n_total = self.n_3x2 + self.n_l * self.n_b_kg + self.n_s * self.n_b_sk + self.n_b_kk

    def _interp_to_dense(self, cl_nodes: jax.Array) -> jax.Array:
        log_nodes = jnp.log(self.ell_nodes)
        log_ell = jnp.log(jnp.maximum(jnp.asarray(self.ell_dense), 2.0))
        flat = cl_nodes.reshape(-1, cl_nodes.shape[-1])
        interp = jax.vmap(lambda y: jnp.interp(log_ell, log_nodes, y))(flat)
        out = interp.reshape(*cl_nodes.shape[:-1], self.lmax + 1)
        return out.at[..., :2].set(0.0)

    def predict_cls(
        self,
        omega_m: jax.Array,
        s8: jax.Array,
        b1: jax.Array,
        b2: jax.Array | None = None,
        bs: jax.Array | None = None,
        bk2: jax.Array | None = None,
        a_ia: jax.Array | float = 0.0,
        alpha_mag: jax.Array | None = None,
        *,
        include_magnification: bool = True,
        coevolution_bs: bool = True,
    ) -> dict[str, jax.Array]:
        sigma_8 = s8 / jnp.sqrt(omega_m / 0.3)
        cosmo = theory.Cosmology(
            omega_m=omega_m,
            omega_b=self.fid_cosmo.omega_b,
            h=self.fid_cosmo.h,
            n_s=self.fid_cosmo.n_s,
            sigma_8=sigma_8,
            A_s=None,
            w0=self.fid_cosmo.w0,
            m_nu=self.fid_cosmo.m_nu,
        )
        s_mag = (
            alpha_mag_to_s(self.alpha_mag if alpha_mag is None else alpha_mag)
            if include_magnification
            else None
        )
        use_1loop = (b2 is not None) or (bs is not None) or (bk2 is not None)
        if use_1loop:
            b2_use = jnp.zeros(self.n_l) if b2 is None else b2
            bs_use = (-4.0 / 7.0) * (b1 - 1.0) if (bs is None and coevolution_bs) else (jnp.zeros(self.n_l) if bs is None else bs)
            b3nl_use = (32.0 / 315.0) * (b1 - 1.0)
            bk2_use = jnp.zeros(self.n_l) if bk2 is None else bk2
            nc = spectra.NumberCounts(
                self.z_l, self.nz_l, bias=b1, b2=b2_use, bs=bs_use, b3nl=b3nl_use,
                bk2=bk2_use, magnification_slope=s_mag,
            )
        else:
            nc = spectra.NumberCounts(self.z_l, self.nz_l, bias=b1, magnification_slope=s_mag)
        wl = spectra.WeakLensing(self.z_s, self.nz_s, a1=None if (isinstance(a_ia, (int, float)) and a_ia == 0.0) else a_ia)
        tracers = [nc, wl, spectra.CMBLensing(z_source=Z_CMB)]

        cl_nodes = spectra.angular_cls(
            cosmo,
            tracers,
            np.asarray(self.ell_nodes),
            theory.nonlinear_matter_power,
            pk_lin_fn=theory.linear_matter_power,
            ell_limber=0,
        )
        cl_full = self._interp_to_dense(cl_nodes)
        k_idx = self.n_l + self.n_s
        return {
            "cl_full": cl_full,
            "cl_gg": jnp.stack([cl_full[i, i] for i in range(self.n_l)], axis=0),
            "cl_gE": cl_full[: self.n_l, self.n_l : self.n_l + self.n_s, :],
            "cl_ss": cl_full[self.n_l : self.n_l + self.n_s, self.n_l : self.n_l + self.n_s, :],
            "cl_gk": cl_full[: self.n_l, k_idx, :],
            "cl_sk": cl_full[self.n_l : self.n_l + self.n_s, k_idx, :],
            "cl_kk": cl_full[k_idx, k_idx, :],
        }

    def cls_to_dv(
        self,
        cl_gg: jax.Array,
        cl_gE: jax.Array,
        cl_ss: jax.Array,
        cl_gk: jax.Array,
        cl_sk: jax.Array,
        cl_kk: jax.Array,
    ) -> jax.Array:
        xip = jnp.concatenate([self._M_xip @ cl_ss[i, j] for i, j in self.cs_pairs])
        xim = jnp.concatenate([self._M_xim @ cl_ss[i, j] for i, j in self.cs_pairs])
        gt = jnp.concatenate([self._M_gt @ cl_gE[i, j] for i in range(self.n_l) for j in range(self.n_s)])
        w = jnp.concatenate([self._M_w @ cl_gg[i] for i in range(self.n_l)])
        kg = jnp.concatenate([self._B_kg @ cl_gk[i] for i in range(self.n_l)])
        sk = jnp.concatenate([self._B_sk @ cl_sk[j] for j in range(self.n_s)])
        kk = self._B_kk @ cl_kk
        return jnp.concatenate([xip, xim, gt, w, kg, sk, kk])

    def predict_dv(self, omega_m, s8, b1, b2=None, bs=None, bk2=None, a_ia=0.0, alpha_mag=None,
                   *, include_magnification=True, coevolution_bs=True) -> jax.Array:
        cls = self.predict_cls(
            omega_m, s8, b1, b2, bs, bk2, a_ia, alpha_mag,
            include_magnification=include_magnification, coevolution_bs=coevolution_bs,
        )
        return self.cls_to_dv(cls["cl_gg"], cls["cl_gE"], cls["cl_ss"], cls["cl_gk"], cls["cl_sk"], cls["cl_kk"])

    def build_probe_mask(
        self,
        mask_3x2: np.ndarray,
        *,
        probe: str = "6x2pt",
        lmax_kg: float | np.ndarray = 400.0,
        lmax_sk: float = 1000.0,
        lmax_kk: float = 1000.0,
    ) -> np.ndarray:
        if probe not in ("3x2pt", "5x2pt", "6x2pt"):
            raise ValueError(f"Unknown probe {probe!r}")
        m_kg = np.zeros((self.n_l, self.n_b_kg), dtype=bool)
        m_sk = np.zeros((self.n_s, self.n_b_sk), dtype=bool)
        m_kk = np.zeros(self.n_b_kk, dtype=bool)
        if probe in ("5x2pt", "6x2pt"):
            lmax_kg_arr = np.full(self.n_l, float(lmax_kg)) if np.ndim(lmax_kg) == 0 else np.asarray(lmax_kg, dtype=np.float64)
            for i in range(self.n_l):
                m_kg[i, self.ell_edges_kg[1:] <= lmax_kg_arr[i] + 1e-6] = True
            m_sk[:, self.ell_edges_sk[1:] <= float(lmax_sk) + 1e-6] = True
        if probe == "6x2pt":
            m_kk[self.ell_edges_kk[1:] <= float(lmax_kk) + 1e-6] = True
        return np.concatenate([np.asarray(mask_3x2, dtype=bool), m_kg.ravel(), m_sk.ravel(), m_kk.ravel()])


def build_6x2pt_covariance(
    model: SixByTwoTheoryModel,
    cov_3x2: np.ndarray,
    n0_kappa: np.ndarray,
    *,
    f_sky_overlap: float = 0.085,
    f_sky_cmb: float = 0.67,
    f_sky_unions: float = 0.085,
    b1_fid: np.ndarray | None = None,
    n_gal_lens_arcmin2: Sequence[float] = (0.35, 0.45, 0.55, 0.45, 0.25),
    n_gal_src_arcmin2: Sequence[float] = (1.8, 1.8, 1.8, 1.8),
    sigma_e: float = 0.27,
) -> np.ndarray:
    """Build full SPD 6x2pt covariance combining UNIONS hybrid 3x2pt cov + Gaussian CMB blocks."""
    n_l, n_s = model.n_l, model.n_s
    k_idx = n_l + n_s
    lmax = model.lmax
    ells = np.arange(lmax + 1, dtype=np.float64)
    two_l_plus_1 = np.where(ells >= 2.0, 2.0 * ells + 1.0, 1.0)

    fid_om = float(model.fid_cosmo.omega_m)
    fid_s8 = float(model.fid_cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    if b1_fid is None:
        b1_fid = np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID[:n_l], dtype=np.float64)
    cls_fid = model.predict_cls(jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.asarray(b1_fid))
    cl_tot = np.asarray(cls_fid["cl_full"], dtype=np.float64).copy()

    sr_per_arcmin2 = ARCMIN_TO_RAD**2
    for i in range(n_l):
        cl_tot[i, i, 2:] += sr_per_arcmin2 / float(n_gal_lens_arcmin2[i])
    for j in range(n_s):
        cl_tot[n_l + j, n_l + j, 2:] += (sigma_e**2) * sr_per_arcmin2 / float(n_gal_src_arcmin2[j])

    n0_pad = np.zeros(lmax + 1, dtype=np.float64)
    n_copy = min(len(n0_kappa), lmax + 1)
    n0_pad[:n_copy] = np.asarray(n0_kappa[:n_copy], dtype=np.float64)
    if lmax + 1 > n_copy:
        n0_pad[n_copy:] = n0_pad[n_copy - 1]
    cl_tot[k_idx, k_idx, :] += np.where((ells >= 2.0) & (n0_pad > 0.0), n0_pad, 1e10)

    M_w = np.asarray(model._M_w, dtype=np.float64)
    M_gt = np.asarray(model._M_gt, dtype=np.float64)
    M_xip = np.asarray(model._M_xip, dtype=np.float64)
    M_xim = np.asarray(model._M_xim, dtype=np.float64)
    B_kg = np.asarray(model._B_kg, dtype=np.float64)
    B_sk = np.asarray(model._B_sk, dtype=np.float64)
    B_kk = np.asarray(model._B_kk, dtype=np.float64)

    blocks_3x2: list[tuple[int, int, np.ndarray, float]] = []
    for si, sj in model.cs_pairs:
        blocks_3x2.append((n_l + si, n_l + sj, M_xip, f_sky_unions))
    for si, sj in model.cs_pairs:
        blocks_3x2.append((n_l + si, n_l + sj, M_xim, f_sky_unions))
    for bi in range(n_l):
        for sj in range(n_s):
            blocks_3x2.append((bi, n_l + sj, M_gt, f_sky_unions))
    for bi in range(n_l):
        blocks_3x2.append((bi, bi, M_w, f_sky_unions))

    blocks_cmb: list[tuple[int, int, np.ndarray, float]] = []
    for bi in range(n_l):
        blocks_cmb.append((bi, k_idx, B_kg, f_sky_overlap))
    for sj in range(n_s):
        blocks_cmb.append((n_l + sj, k_idx, B_sk, f_sky_overlap))
    blocks_cmb.append((k_idx, k_idx, B_kk, f_sky_cmb))

    cov_full = np.zeros((model.n_total, model.n_total), dtype=np.float64)
    cov_full[: model.n_3x2, : model.n_3x2] = 0.5 * (cov_3x2 + cov_3x2.T)

    off_i = model.n_3x2
    for idx_i, (a, b, Pi, f_i) in enumerate(blocks_cmb):
        ni = Pi.shape[0]
        off_j = model.n_3x2
        for idx_j, (c, d, Pj, f_j) in enumerate(blocks_cmb):
            nj = Pj.shape[0]
            if idx_j >= idx_i:
                f_ov = min(f_i, f_j)
                pref = f_ov / (f_i * f_j)
                kern = pref * (cl_tot[a, c] * cl_tot[b, d] + cl_tot[a, d] * cl_tot[b, c]) / two_l_plus_1
                kern[:2] = 0.0
                blk = (Pi * kern[None, :]) @ Pj.T
                cov_full[off_i : off_i + ni, off_j : off_j + nj] = blk
                if idx_j > idx_i:
                    cov_full[off_j : off_j + nj, off_i : off_i + ni] = blk.T
            off_j += nj
        off_i += ni

    off_i = 0
    for a, b, Pi, f_i in blocks_3x2:
        ni = Pi.shape[0]
        off_j = model.n_3x2
        for c, d, Pj, f_j in blocks_cmb:
            nj = Pj.shape[0]
            f_ov = min(f_sky_overlap, f_i, f_j)
            pref = f_ov / (f_i * f_j)
            kern = pref * (cl_tot[a, c] * cl_tot[b, d] + cl_tot[a, d] * cl_tot[b, c]) / two_l_plus_1
            kern[:2] = 0.0
            blk = (Pi * kern[None, :]) @ Pj.T
            cov_full[off_i : off_i + ni, off_j : off_j + nj] = blk
            cov_full[off_j : off_j + nj, off_i : off_i + ni] = blk.T
            off_j += nj
        off_i += ni

    cov_full = 0.5 * (cov_full + cov_full.T)
    if float(np.linalg.eigvalsh(cov_full)[0]) <= 0.0:
        cross = cov_full[: model.n_3x2, model.n_3x2 :].copy()
        for scale in (0.95, 0.90, 0.85, 0.80, 0.70, 0.50, 0.0):
            cov_full[: model.n_3x2, model.n_3x2 :] = scale * cross
            cov_full[model.n_3x2 :, : model.n_3x2] = scale * cross.T
            if float(np.linalg.eigvalsh(cov_full)[0]) > 0.0:
                break
    return cov_full


def build_crn_mock_6x2pt_dv(
    model: SixByTwoTheoryModel,
    op_spectra: Mapping[str, np.ndarray],
    bias: LagrangianBiasParams,
    alpha_mag: np.ndarray,
    *,
    include_magnification: bool = True,
    op_spectra_ref: Mapping[str, np.ndarray] | None = None,
    delta_cl_kg_fg: np.ndarray | None = None,
    delta_cl_sk_fg: np.ndarray | None = None,
    delta_cl_kk_fg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Construct noiseless paired CRN N-body 6x2pt mock data vector via exact operator ratios.

    When `op_spectra_ref` is passed (e.g., baseline PM as reference and PGD-corrected PM as
    `op_spectra`), also multiplies the matter power by the exact CRN PGD/PM ratio
    `C_l^{mm,PGD} / C_l^{mm,PM}` (and `C_l^{ss,PGD}/C_l^{ss,PM}`, `C_l^{kk,PGD}/C_l^{kk,PM}`)
    so the sub-grid 1-halo matter boost enters the mock data vector directly!
    """
    n_l, n_s = model.n_l, model.n_s
    lmax = model.lmax
    syn = synthesize_lagrangian_6x2pt_cls(op_spectra, bias, alpha_mag, include_magnification=include_magnification)
    lmax_nb = len(syn["ell"]) - 1

    fid_om = float(model.fid_cosmo.omega_m)
    fid_s8 = float(model.fid_cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    # Pure unbiased matter-matter, matter-shear, and matter-kappa_CMB theory spectra (NO magnification!)
    # because magnification is already carried inside the N-body operator ratios r_gg, r_gE, r_gk.
    cls_lin1 = model.predict_cls(
        jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.ones(n_l), include_magnification=False,
    )
    cl_mm_th = np.asarray(cls_lin1["cl_gg"], dtype=np.float64)
    cl_gE_th = np.asarray(cls_lin1["cl_gE"], dtype=np.float64)
    cl_ss_th = np.asarray(cls_lin1["cl_ss"], dtype=np.float64)
    cl_gk_th = np.asarray(cls_lin1["cl_gk"], dtype=np.float64)
    cl_sk_th = np.asarray(cls_lin1["cl_sk"], dtype=np.float64)
    cl_kk_th = np.asarray(cls_lin1["cl_kk"], dtype=np.float64)

    # Optional PGD/PM sub-grid matter ratio relative to reference PM run
    if op_spectra_ref is not None:
        syn_ref = synthesize_lagrangian_6x2pt_cls(op_spectra_ref, bias, alpha_mag, include_magnification=include_magnification)
        mm_ref = syn_ref["cl_mm"]
        ss_ref = syn_ref["cl_ss"]
        mk_ref = syn_ref["cl_mk"]
        sk_ref = syn_ref["cl_sk"]
        kk_ref = syn_ref["cl_kk_shells"]
    else:
        mm_ref = syn["cl_mm"]
        ss_ref = syn["cl_ss"]
        mk_ref = syn["cl_mk"]
        sk_ref = syn["cl_sk"]
        kk_ref = syn["cl_kk_shells"]

    def _pad_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        r = np.ones(lmax + 1, dtype=np.float64)
        n_c = min(lmax_nb + 1, lmax + 1)
        ok = np.abs(den[:n_c]) > 1e-30
        r[:n_c] = np.where(ok, num[:n_c] / np.where(ok, den[:n_c], 1.0), 1.0)
        if lmax + 1 > n_c:
            r[n_c:] = r[n_c - 1]
        r[:2] = 0.0
        return r

    cl_gg_mock = np.zeros((n_l, lmax + 1), dtype=np.float64)
    cl_gE_mock = np.zeros((n_l, n_s, lmax + 1), dtype=np.float64)
    cl_ss_mock = np.zeros((n_s, n_s, lmax + 1), dtype=np.float64)
    cl_gk_mock = np.zeros((n_l, lmax + 1), dtype=np.float64)
    cl_sk_mock = np.zeros((n_s, lmax + 1), dtype=np.float64)

    for i in range(n_l):
        r_gg = _pad_ratio(syn["cl_gg_obs"][i], mm_ref[i])
        cl_gg_mock[i] = cl_mm_th[i] * r_gg
        r_gk = _pad_ratio(syn["cl_gk_obs"][i], mk_ref[i])
        cl_gk_mock[i] = cl_gk_th[i] * r_gk
        for j in range(n_s):
            # Ratio of biased g x E over unbiased matter x E (from ref)
            r_gE = _pad_ratio(syn["cl_gE_obs"][i, j], op_spectra_ref["cl_ls_basis"][i, j, 0] if op_spectra_ref is not None else op_spectra["cl_ls_basis"][i, j, 0])
            cl_gE_mock[i, j] = cl_gE_th[i, j] * r_gE

    for si in range(n_s):
        r_sk = _pad_ratio(syn["cl_sk"][si], sk_ref[si])
        cl_sk_mock[si] = cl_sk_th[si] * r_sk
        for sj in range(n_s):
            r_ss = _pad_ratio(syn["cl_ss"][si, sj], ss_ref[si, sj])
            cl_ss_mock[si, sj] = cl_ss_th[si, sj] * r_ss

    cl_kk_mock = cl_kk_th * _pad_ratio(syn["cl_kk_shells"], kk_ref)

    if delta_cl_kg_fg is not None:
        n_c = min(delta_cl_kg_fg.shape[-1], lmax + 1)
        cl_gk_mock[:, :n_c] += delta_cl_kg_fg[:, :n_c]
    if delta_cl_sk_fg is not None:
        n_c = min(delta_cl_sk_fg.shape[-1], lmax + 1)
        cl_sk_mock[:, :n_c] += delta_cl_sk_fg[:, :n_c]
    if delta_cl_kk_fg is not None:
        n_c = min(delta_cl_kk_fg.shape[-1], lmax + 1)
        cl_kk_mock[:n_c] += delta_cl_kk_fg[:n_c]

    dv = np.asarray(
        model.cls_to_dv(
            jnp.asarray(cl_gg_mock), jnp.asarray(cl_gE_mock), jnp.asarray(cl_ss_mock),
            jnp.asarray(cl_gk_mock), jnp.asarray(cl_sk_mock), jnp.asarray(cl_kk_mock),
        ),
        dtype=np.float64,
    )
    return {
        "dv": dv,
        "cl_gg": cl_gg_mock,
        "cl_gE": cl_gE_mock,
        "cl_ss": cl_ss_mock,
        "cl_gk": cl_gk_mock,
        "cl_sk": cl_sk_mock,
        "cl_kk": cl_kk_mock,
    }


def fit_6x2pt_map_and_laplace(
    model: SixByTwoTheoryModel,
    dv_mock: np.ndarray,
    cov_full: np.ndarray,
    mask: np.ndarray,
    *,
    bias_model: str = "eft_b1_b2_coev",
    b1_init: np.ndarray | None = None,
    alpha_mag_sigma: np.ndarray | None = None,
    free_alpha_mag: bool = False,
    prior_b2_sigma: float = 2.0,
    prior_bs_sigma: float = 2.0,
    prior_bk2_sigma: float = 5.0,
) -> dict[str, object]:
    """Fit 3x2pt / 5x2pt / 6x2pt mock DV via JAX autodiff MAP + exact Laplace Fisher covariance."""
    n_l = model.n_l
    fid_om = float(model.fid_cosmo.omega_m)
    fid_s8 = float(model.fid_cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    b1_0 = np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID[:n_l], dtype=np.float64) if b1_init is None else np.asarray(b1_init, dtype=np.float64)
    alpha_fid = np.asarray(model.alpha_mag, dtype=np.float64)

    mask_b = np.asarray(mask, dtype=bool)
    y = jnp.asarray(dv_mock[mask_b], dtype=jnp.float64)
    cov_m = 0.5 * (cov_full[np.ix_(mask_b, mask_b)] + cov_full[np.ix_(mask_b, mask_b)].T)
    cov_inv = jnp.asarray(np.linalg.inv(cov_m), dtype=jnp.float64)

    use_b2 = bias_model in ("eft_b1_b2_coev", "eft_free_bs")
    use_bs = bias_model == "eft_free_bs"
    use_bk2 = bias_model in ("eft_b1_b2_coev", "eft_free_bs")

    names = ["omega_m", "s8"] + [f"b1_{i+1}" for i in range(n_l)]
    x0_list = [fid_om, fid_s8] + list(b1_0)
    bounds = [(0.15, 0.55), (0.55, 1.05)] + [(0.5, 4.0)] * n_l
    prior_means = [fid_om, fid_s8] + [0.0] * n_l
    prior_inv_var = [0.0, 0.0] + [0.0] * n_l

    if use_b2:
        names += [f"b2_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-5.0, 5.0)] * n_l
        prior_means += [0.0] * n_l
        prior_inv_var += [1.0 / prior_b2_sigma**2] * n_l
    if use_bs:
        names += [f"bs_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-5.0, 5.0)] * n_l
        prior_means += [0.0] * n_l
        prior_inv_var += [1.0 / prior_bs_sigma**2] * n_l
    if use_bk2:
        names += [f"bk2_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-15.0, 15.0)] * n_l
        prior_means += [0.0] * n_l
        prior_inv_var += [1.0 / prior_bk2_sigma**2] * n_l
    if free_alpha_mag:
        sig_a = np.asarray(UNIONS_FROSTZ_5BIN_ALPHA_MAG_SIGMA[:n_l], dtype=np.float64) if alpha_mag_sigma is None else np.asarray(alpha_mag_sigma, dtype=np.float64)
        names += [f"alpha_{i+1}" for i in range(n_l)]
        x0_list += list(alpha_fid)
        bounds += [(0.0, 12.0)] * n_l
        prior_means += list(alpha_fid)
        prior_inv_var += list(1.0 / sig_a**2)

    p_mean_j = jnp.asarray(prior_means, dtype=jnp.float64)
    p_ivar_j = jnp.asarray(prior_inv_var, dtype=jnp.float64)
    idx_mask = jnp.asarray(np.flatnonzero(mask_b), dtype=jnp.int32)

    # Cache compiled full-DV prediction & Jacobian per (bias_model, free_alpha_mag) on the model
    # so repeated fits across scenarios/masks reuse the exact same XLA executable (~20x faster).
    if not hasattr(model, "_fit_jit_cache"):
        model._fit_jit_cache = {}
    cache_key = (bias_model, bool(free_alpha_mag))
    if cache_key not in model._fit_jit_cache:
        def _unpack(theta: jax.Array):
            om, s8 = theta[0], theta[1]
            off = 2
            b1 = theta[off : off + n_l]
            off += n_l
            b2 = theta[off : off + n_l] if use_b2 else None
            if use_b2:
                off += n_l
            bs = theta[off : off + n_l] if use_bs else None
            if use_bs:
                off += n_l
            bk2 = theta[off : off + n_l] if use_bk2 else None
            if use_bk2:
                off += n_l
            amag = theta[off : off + n_l] if free_alpha_mag else None
            return om, s8, b1, b2, bs, bk2, amag

        def _pred_full(theta: jax.Array) -> jax.Array:
            om, s8, b1, b2, bs, bk2, amag = _unpack(theta)
            return model.predict_dv(
                om, s8, b1, b2, bs, bk2, alpha_mag=amag, include_magnification=True, coevolution_bs=(not use_bs)
            )

        def _val_and_grad_full(theta: jax.Array, y_full: jax.Array, mask_f: jax.Array, cinv_full: jax.Array, pm: jax.Array, piv: jax.Array):
            def _obj(th):
                r = (_pred_full(th) - y_full) * mask_f
                return 0.5 * (r @ (cinv_full @ r) + jnp.sum(piv * (th - pm) ** 2))
            return jax.value_and_grad(_obj)(theta)

        model._fit_jit_cache[cache_key] = (
            jax.jit(_pred_full),
            jax.jit(jax.jacfwd(_pred_full)),
            jax.jit(_val_and_grad_full),
        )

    pred_full_jit, jac_full_jit, val_grad_jit = model._fit_jit_cache[cache_key]

    y_m = np.asarray(dv_mock[mask_b], dtype=np.float64)
    cinv_np = np.asarray(cov_inv, dtype=np.float64)
    pm_np = np.asarray(prior_means, dtype=np.float64)
    piv_np = np.asarray(prior_inv_var, dtype=np.float64)
    lo_np = np.asarray([b[0] for b in bounds], dtype=np.float64)
    hi_np = np.asarray([b[1] for b in bounds], dtype=np.float64)

    # Embed masked y and cov_inv into fixed-shape full arrays so XLA shape never changes across masks
    y_full_np = np.zeros(model.n_total, dtype=np.float64)
    y_full_np[mask_b] = y_m
    mask_f_np = mask_b.astype(np.float64)
    cinv_full_np = np.zeros((model.n_total, model.n_total), dtype=np.float64)
    cinv_full_np[np.ix_(mask_b, mask_b)] = cinv_np

    y_full_j = jnp.asarray(y_full_np, dtype=jnp.float64)
    mask_f_j = jnp.asarray(mask_f_np, dtype=jnp.float64)
    cinv_full_j = jnp.asarray(cinv_full_np, dtype=jnp.float64)

    # Fisher-diagonal preconditioning: rescale parameters to ~1-sigma units using one initial Jacobian
    # so L-BFGS-B is well-conditioned across (Omega_m, S_8, b_1, b_2, b_s, b_k2) and converges in ~15 iters.
    x0 = np.clip(np.asarray(x0_list, dtype=np.float64), lo_np, hi_np)
    J0 = np.asarray(jac_full_jit(jnp.asarray(x0, dtype=jnp.float64)), dtype=np.float64)[mask_b, :]
    h0_diag = np.diag(J0.T @ (cinv_np @ J0)) + piv_np
    scale = 1.0 / np.sqrt(np.maximum(h0_diag, 1e-6))
    bounds_u = [((lo - c) / s, (hi - c) / s) for lo, hi, c, s in zip(lo_np, hi_np, x0, scale)]

    def _scipy_fun_u(u: np.ndarray) -> tuple[float, np.ndarray]:
        th = x0 + scale * u
        v, g = val_grad_jit(jnp.asarray(th, dtype=jnp.float64), y_full_j, mask_f_j, cinv_full_j, p_mean_j, p_ivar_j)
        return float(v), np.asarray(g, dtype=np.float64) * scale

    res = minimize(
        _scipy_fun_u,
        np.zeros_like(x0),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_u,
        options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-5},
    )
    theta_cur = np.clip(x0 + scale * res.x, lo_np, hi_np)
    theta_hat = jnp.asarray(theta_cur, dtype=jnp.float64)
    J = np.asarray(jac_full_jit(theta_hat), dtype=np.float64)[mask_b, :]
    F = J.T @ cinv_np @ J + np.diag(piv_np)
    F = 0.5 * (F + F.T)
    cov_param = np.linalg.inv(F)
    sigma_om = float(math.sqrt(max(cov_param[0, 0], 1e-30)))
    sigma_s8 = float(math.sqrt(max(cov_param[1, 1], 1e-30)))
    det2 = float(np.linalg.det(cov_param[:2, :2]))
    fom = 1.0 / math.sqrt(max(det2, 1e-30))

    r_best = np.asarray(pred_full_jit(theta_hat), dtype=np.float64)[mask_b] - y_m
    chi2_best = float(r_best @ (cinv_np @ r_best))

    return {
        "success": bool(res.success),
        "names": names,
        "theta_hat": theta_cur.tolist(),
        "omega_m_hat": float(theta_cur[0]),
        "s8_hat": float(theta_cur[1]),
        "sigma_omega_m": sigma_om,
        "sigma_s8": sigma_s8,
        "delta_omega_m_sigma": float((theta_cur[0] - fid_om) / sigma_om),
        "delta_s8_sigma": float((theta_cur[1] - fid_s8) / sigma_s8),
        "fom_s8_om": float(fom),
        "chi2": chi2_best,
        "n_data": int(np.sum(mask_b)),
        "fisher": F,
        "jacobian": J,
        "cov_param": cov_param,
    }


def propagate_fg_bias_to_cosmology(
    model: SixByTwoTheoryModel,
    fisher_result: Mapping[str, object],
    cov_full: np.ndarray,
    mask: np.ndarray,
    *,
    delta_cl_kg: np.ndarray | None = None,
    delta_cl_sk: np.ndarray | None = None,
    delta_cl_kk: np.ndarray | None = None,
) -> dict[str, float]:
    """Propagate measured QE foreground shifts `(Delta C_L^{kg}, Delta C_L^{sk}, Delta C_L^{kk})`
    to `(Delta S_8 / sigma, Delta Omega_m / sigma)` via exact linearized Fisher bias
    `Delta theta = F^{-1} J^T C^{-1} Delta d`.
    """
    n_l, n_s, lmax = model.n_l, model.n_s, model.lmax
    dkg = np.zeros((n_l, lmax + 1), dtype=np.float64)
    dsk = np.zeros((n_s, lmax + 1), dtype=np.float64)
    dkk = np.zeros(lmax + 1, dtype=np.float64)
    if delta_cl_kg is not None:
        nc = min(delta_cl_kg.shape[-1], lmax + 1)
        dkg[:, :nc] = delta_cl_kg[:, :nc]
    if delta_cl_sk is not None:
        nc = min(delta_cl_sk.shape[-1], lmax + 1)
        dsk[:, :nc] = delta_cl_sk[:, :nc]
    if delta_cl_kk is not None:
        nc = min(delta_cl_kk.shape[-1], lmax + 1)
        dkk[:nc] = delta_cl_kk[:nc]

    ddv = np.asarray(
        model.cls_to_dv(
            jnp.zeros((n_l, lmax + 1)),
            jnp.zeros((n_l, n_s, lmax + 1)),
            jnp.zeros((n_s, n_s, lmax + 1)),
            jnp.asarray(dkg),
            jnp.asarray(dsk),
            jnp.asarray(dkk),
        ),
        dtype=np.float64,
    )
    mask_b = np.asarray(mask, dtype=bool)
    ddv_m = ddv[mask_b]
    cov_m = 0.5 * (cov_full[np.ix_(mask_b, mask_b)] + cov_full[np.ix_(mask_b, mask_b)].T)
    cov_inv = np.linalg.inv(cov_m)
    J = np.asarray(fisher_result["jacobian"], dtype=np.float64)
    cov_p = np.asarray(fisher_result["cov_param"], dtype=np.float64)

    dtheta = cov_p @ (J.T @ (cov_inv @ ddv_m))
    sig_om = float(fisher_result["sigma_omega_m"])
    sig_s8 = float(fisher_result["sigma_s8"])
    d_om_sig = float(dtheta[0] / sig_om)
    d_s8_sig = float(dtheta[1] / sig_s8)
    d_chi2 = float(ddv_m @ (cov_inv @ ddv_m))
    return {
        "delta_omega_m": float(dtheta[0]),
        "delta_s8": float(dtheta[1]),
        "delta_omega_m_sigma": d_om_sig,
        "delta_s8_sigma": d_s8_sig,
        "max_abs_cosmo_sigma": float(max(abs(d_om_sig), abs(d_s8_sig))),
        "delta_chi2_data": d_chi2,
    }
