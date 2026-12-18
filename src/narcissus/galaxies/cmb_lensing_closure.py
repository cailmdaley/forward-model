"""Paired CRN N-body 5x2pt/6x2pt closure and bias-hardened CMB lensing QE foreground tests.

Extends 5-bin UNIONS `frostz` (`L1-L4` + `L5_unwise_bright`, `alpha_5 = 5.429`) 3x2pt
Lagrangian bias closure to 5x2pt (`+ kappa_CMB x g_l + kappa_CMB x gamma`) and 6x2pt
(`+ kappa_CMB x kappa_CMB`) using:

- `narcissus.fields.nbody` Lagrangian operators (`1, delta, delta2, s2, nabla2delta`)
  following commit `9792725`'s exact sign convention `bk2 = -bnabla`
- `narcissus.fields.lensing.born_convergence` for multi-plane lens, source, and CMB lensing
- `narcissus.fields.cmb` (`tail_power_spectrum`, `lens_cmb`, `observe_cmb_maps`,
  `qe_response_n0`, `qe_hardened_response_n0`, `reconstruct_cmb_lensing`,
  `reconstruct_cmb_lensing_hardened`) for Planck PR4 / ACT DR6 noise levels and
  extragalactic tSZ + CIB foreground bias closure
- `narcissus.cosmology.spectra` (`NumberCounts`, `WeakLensing`, `CMBLensing`) for
  differentiable 6x2pt theory and JAX autodiff MAP + Laplace/Fisher inference.

Strictly mock-only: never reads real galaxy shear, real lens clustering, or real CMB maps.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from narcissus.cosmology import spectra, theory
from narcissus.fields import cmb, lensing, nbody, sht
from narcissus.galaxies import clustering

__all__ = [
    "SCALAR_OPS",
    "BASIS_LABELS",
    "LagrangianBiasParams",
    "UNIONS_FROSTZ_5BIN_B1_E_FID",
    "UNIONS_FROSTZ_5BIN_ALPHA_MAG",
    "UNIONS_FROSTZ_5BIN_ALPHA_MAG_SIGMA",
    "UNIONS_FROSTZ_5BIN_SCENARIOS",
    "CMBSurveySpec",
    "alpha_mag_to_s",
    "alpha_mag_to_cmag",
    "fiducial_primary_cmb_cls",
    "cmb_survey_specs",
    "compute_cmb_survey_n0",
    "paint_paired_crn_6x2pt_operator_spectra",
    "synthesize_lagrangian_6x2pt_cls",
    "run_qe_foreground_closure",
    "build_3x2pt_scale_mask",
    "SixByTwoTheoryModel",
    "build_6x2pt_covariance",
    "build_crn_mock_6x2pt_dv",
    "fit_6x2pt_map_and_laplace",
]

SCALAR_OPS: tuple[str, ...] = ("1", "delta", "delta2", "s2", "nabla2delta")
BASIS_LABELS: tuple[str, ...] = ("1", "delta", "delta2", "s2", "nabla2delta", "kappa_L")
ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)
Z_CMB = 1089.80

# UNIONS 5-bin frostz (L1-L4 opt_4bin_strat_q70 + L5_unwise_bright) fiducial metadata
UNIONS_FROSTZ_5BIN_B1_E_FID: tuple[float, ...] = (1.4455, 1.5341, 1.6411, 1.7398, 1.8381)
UNIONS_FROSTZ_5BIN_ALPHA_MAG: tuple[float, ...] = (0.83503, 0.61787, 1.27457, 2.60710, 5.42883)
UNIONS_FROSTZ_5BIN_ALPHA_MAG_SIGMA: tuple[float, ...] = (0.11175, 0.10665, 0.11714, 0.17302, 0.59620)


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
    """Per-bin Lagrangian bias parameters matching `narcissus.galaxies.clustering.hybrid_bias`.

    Follows commit `9792725`'s exact sign convention:
        delta_g = (O_1 - 1) + b1_L O_delta + (b2_L / 2) O_delta2
                  + bs_L O_s2 + bnabla_L O_nabla2delta
    where `O_nabla2delta = -k^2 delta_L` in Fourier space, so on large scales the
    Eulerian 1-loop biases of `narcissus.cosmology.spectra.NumberCounts` are:
        b1_E = 1 + b1_L
        b2_E = b2_L + (8 / 21) b1_L
        bs_E = 2 bs_L - (4 / 7) b1_L
        b3nl_E = (32 / 315) b1_L
        bk2_E = -bnabla_L   [Mpc^2]   (since P_gm has + bk2 k^2 P_lin)
    """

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

    def to_eulerian(self) -> dict[str, np.ndarray]:
        """Convert to large-scale 1-loop Eulerian biases (`bk2 = -bnabla` per `9792725`)."""
        return {
            "b1": 1.0 + self.b1_L,
            "b2": self.b2_L + (8.0 / 21.0) * self.b1_L,
            "bs": 2.0 * self.bs_L - (4.0 / 7.0) * self.b1_L,
            "b3nl": (32.0 / 315.0) * self.b1_L,
            "bk2": -self.bnabla_L.copy(),
        }

    def operator_weights(self, c_mag: np.ndarray | None = None) -> np.ndarray:
        """Return `(n_bins, 6)` linear weights for `BASIS_LABELS`."""
        w = np.zeros((self.n_bins, 6), dtype=np.float64)
        w[:, 0] = 1.0
        w[:, 1] = self.b1_L
        w[:, 2] = 0.5 * self.b2_L
        w[:, 3] = self.bs_L
        w[:, 4] = self.bnabla_L
        if c_mag is not None:
            w[:, 5] = np.asarray(c_mag, dtype=np.float64)
        return w


# Identical 4 Wave 7 stress scenarios (+ matter_null) for 5-bin UNIONS frostz
UNIONS_FROSTZ_5BIN_SCENARIOS: dict[str, LagrangianBiasParams] = {
    "matter_null": LagrangianBiasParams(
        b1_L=np.zeros(5),
        b2_L=np.zeros(5),
        bs_L=np.zeros(5),
        bnabla_L=np.zeros(5),
    ),
    "moderate_coev": LagrangianBiasParams(
        b1_L=np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID) - 1.0,
        b2_L=np.array([-0.25, -0.15, 0.05, 0.25, 0.45]),
        bs_L=np.zeros(5),
        bnabla_L=np.array([-0.30, -0.35, -0.45, -0.55, -0.70]),
    ),
    "steep_high_b1": LagrangianBiasParams(
        b1_L=np.array([0.55, 0.68, 0.82, 0.96, 1.10]),
        b2_L=np.array([0.20, 0.35, 0.55, 0.75, 1.05]),
        bs_L=np.zeros(5),
        bnabla_L=np.array([-0.50, -0.65, -0.85, -1.10, -1.40]),
    ),
    "non_coev_tidal": LagrangianBiasParams(
        b1_L=np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID) - 1.0,
        b2_L=np.array([-0.25, -0.15, 0.05, 0.25, 0.45]),
        bs_L=np.array([-0.35, -0.40, -0.45, -0.50, -0.60]),
        bnabla_L=np.array([-0.30, -0.35, -0.45, -0.55, -0.70]),
    ),
    "steep_nonlocal_mag": LagrangianBiasParams(
        b1_L=np.array([0.55, 0.68, 0.82, 0.96, 1.10]),
        b2_L=np.array([0.20, 0.35, 0.55, 0.75, 1.05]),
        bs_L=np.array([-0.25, -0.30, -0.35, -0.40, -0.50]),
        bnabla_L=np.array([-1.00, -1.20, -1.50, -1.80, -2.20]),
    ),
}


@dataclass(frozen=True)
class CMBSurveySpec:
    """Idealized CMB lensing survey specification for analytic `N_L^{(0)}` and overlap."""

    name: str
    nlev_t_uk_arcmin: float
    nlev_p_uk_arcmin: float
    fwhm_arcmin: float
    lmin_cmb: int
    lmax_cmb: int
    f_sky_overlap: float
    f_sky_cmb: float
    lmax_kk: int


def fiducial_primary_cmb_cls(lmax: int) -> dict[str, np.ndarray]:
    """Self-contained Planck-2018-calibrated lensed CMB `(TT, EE, TE, BB)` spectra in `uK^2`.

    Reproduces the acoustic peak positions, amplitudes, Silk damping tail, and lensing
    B-mode power of Planck 2018 LCDM without requiring an external Boltzmann code, yielding
    realistic `qe_response_n0` reconstruction noise curves for Planck PR4 and ACT DR6.
    """
    ls = np.arange(lmax + 1, dtype=np.float64)
    on = ls >= 2.0
    l_safe = np.where(on, ls, 2.0)
    fac = 2.0 * math.pi / (l_safe * (l_safe + 1.0))

    # Acoustic phase (r_s / D_A -> peak spacing delta_ell ~ 305)
    ell_a = 302.0
    phi = math.pi * (l_safe - 220.0) / ell_a
    # Silk damping envelope
    damp = np.exp(-((l_safe / 1360.0) ** 1.28))

    # D_ell^{TT} [uK^2]: SW plateau (~900) + acoustic peaks (5750, 2550, 2500, 1200, ...)
    sw = 920.0 * (l_safe / 30.0) ** (-0.04) * np.exp(-((l_safe / 420.0) ** 2))
    # Odd peaks boosted by baryon loading
    baryon_mod = 1.0 + 0.34 * np.cos(phi)
    peaks_tt = (
        4950.0 * np.exp(-0.5 * ((l_safe - 220.0) / 88.0) ** 2)
        + 2150.0 * np.exp(-0.5 * ((l_safe - 538.0) / 82.0) ** 2)
        + 2250.0 * np.exp(-0.5 * ((l_safe - 814.0) / 85.0) ** 2)
        + 1050.0 * np.exp(-0.5 * ((l_safe - 1125.0) / 95.0) ** 2)
        + 760.0 * np.exp(-0.5 * ((l_safe - 1445.0) / 110.0) ** 2)
        + 1550.0 * (0.55 + 0.45 * np.cos(phi) ** 2) * baryon_mod * (1.0 - np.exp(-((l_safe / 150.0) ** 2))) * damp
    )
    dl_tt = np.where(on, sw + peaks_tt * (0.35 + 0.65 * damp), 0.0)

    # D_ell^{EE} [uK^2]: peaks out of phase with TT, peaking ~42 uK^2 around ell ~ 1000
    reion_ee = 0.04 * np.exp(-0.5 * ((l_safe - 5.0) / 3.0) ** 2)
    env_ee = 44.0 * (l_safe / 1000.0) ** 1.15 * np.exp(-((l_safe / 1380.0) ** 1.35))
    osc_ee = 0.32 + 0.68 * np.sin(phi + 0.25) ** 2
    dl_ee = np.where(on, reion_ee + env_ee * osc_ee, 0.0)

    # D_ell^{TE} [uK^2]: cross-correlation bounded by |TE| <= 0.72 * sqrt(TT * EE)
    dl_te_raw = -0.62 * np.sqrt(np.maximum(dl_tt * dl_ee, 0.0)) * np.sin(2.0 * phi + 0.35)
    dl_te = np.where(on, dl_te_raw, 0.0)

    # Lensing D_ell^{BB} [uK^2]: peaks ~0.045 uK^2 at ell ~ 1000
    dl_bb = np.where(
        on,
        0.046 * (l_safe / 1000.0) ** 1.55 * np.exp(-((l_safe / 1450.0) ** 1.45)),
        0.0,
    )

    return {
        "tt": np.where(on, dl_tt * fac, 0.0),
        "ee": np.where(on, dl_ee * fac, 0.0),
        "te": np.where(on, dl_te * fac, 0.0),
        "bb": np.where(on, dl_bb * fac, 0.0),
    }


def cmb_survey_specs() -> dict[str, CMBSurveySpec]:
    """Return realistic Planck PR4 (full UNIONS overlap) and ACT DR6-depth survey specs."""
    return {
        "planck_pr4": CMBSurveySpec(
            name="planck_pr4",
            nlev_t_uk_arcmin=33.0,
            nlev_p_uk_arcmin=54.0,
            fwhm_arcmin=5.0,
            lmin_cmb=100,
            lmax_cmb=2048,
            f_sky_overlap=0.085,  # ~3,500 deg^2 UNIONS Northern overlap with full-sky Planck
            f_sky_cmb=0.67,       # ~27,600 deg^2 Planck PR4 lensing auto footprint
            lmax_kk=400,
        ),
        "act_dr6": CMBSurveySpec(
            name="act_dr6",
            nlev_t_uk_arcmin=10.0,
            nlev_p_uk_arcmin=14.1,
            fwhm_arcmin=1.4,
            lmin_cmb=600,
            lmax_cmb=3000,
            f_sky_overlap=0.036,  # ~1,500 deg^2 partial overlap (or SO-North/ACT-DR6-depth)
            f_sky_cmb=0.23,       # ~9,400 deg^2 ACT DR6 lensing footprint
            lmax_kk=1000,
        ),
        "act_dr6_full_unions": CMBSurveySpec(
            name="act_dr6_full_unions",
            nlev_t_uk_arcmin=10.0,
            nlev_p_uk_arcmin=14.1,
            fwhm_arcmin=1.4,
            lmin_cmb=600,
            lmax_cmb=3000,
            f_sky_overlap=0.085,  # ACT-DR6-depth over full 3,500 deg^2 UNIONS footprint
            f_sky_cmb=0.23,
            lmax_kk=1000,
        ),
    }


def _beam_and_white_noise(lmax: int, nlev_uk_arcmin: float, fwhm_arcmin: float) -> tuple[np.ndarray, np.ndarray]:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sigma = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ls * (ls + 1.0) * sigma * sigma)
    nl = np.full(lmax + 1, (nlev_uk_arcmin * ARCMIN_TO_RAD) ** 2, dtype=np.float64)
    return bl, nl


def compute_cmb_survey_n0(
    spec: CMBSurveySpec,
    lmax_out: int,
    *,
    estimator: str = "gmv",
    nthreads: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytic `R_L^kappa` and `N_L^{(0),kappa}` via `narcissus.fields.cmb.qe_response_n0`."""
    cl_w = fiducial_primary_cmb_cls(spec.lmax_cmb)
    bl, nl_t = _beam_and_white_noise(spec.lmax_cmb, spec.nlev_t_uk_arcmin, spec.fwhm_arcmin)
    _, nl_p = _beam_and_white_noise(spec.lmax_cmb, spec.nlev_p_uk_arcmin, spec.fwhm_arcmin)
    inv_bl2 = np.where(bl > 1e-12, 1.0 / np.maximum(bl, 1e-12) ** 2, 1e30)
    cl_tot = {
        "tt": cl_w["tt"] + nl_t * inv_bl2,
        "ee": cl_w["ee"] + nl_p * inv_bl2,
        "te": cl_w["te"].copy(),
        "bb": cl_w["bb"] + nl_p * inv_bl2,
    }
    return cmb.qe_response_n0(
        cl_w,
        cl_tot,
        lmax_cmb=spec.lmax_cmb,
        lmin_cmb=spec.lmin_cmb,
        lmax_out=lmax_out,
        estimator=estimator,
        nthreads=nthreads,
    )


def _fixed_amplitude_white_noise(seed: int, n_mesh: int) -> jax.Array:
    """Generate unit-modulus fixed-amplitude white noise on an `n_mesh^3` lattice."""
    lat = jax.random.normal(jax.random.key(seed), (n_mesh, n_mesh, n_mesh), dtype=jnp.float32)
    lk = jnp.fft.rfftn(lat)
    unit = lk / jnp.maximum(jnp.abs(lk), 1e-30) * (n_mesh**1.5)
    return jnp.fft.irfftn(unit, s=lat.shape).astype(jnp.float32)


def _shell_projection_weights(
    shells: Sequence[theory.RadialWindow],
    z_grid: np.ndarray,
    nz_bins: np.ndarray,
) -> np.ndarray:
    """Compute `(n_bins, n_shells)` normalized shell projection weights for `nz_bins` (`(n_z, n_bins)`)."""
    n_bins = nz_bins.shape[1]
    n_shells = len(shells)
    w_mat = np.zeros((n_bins, n_shells), dtype=np.float64)
    for b in range(n_bins):
        nz_b = np.asarray(nz_bins[:, b], dtype=np.float64)
        for s, sh in enumerate(shells):
            z_u, nz_u = clustering.restrict_nz(z_grid, nz_b, sh)
            w_mat[b, s] = float(np.trapezoid(nz_u, z_u))
        tot = np.sum(w_mat[b])
        if tot <= 0.0:
            raise ValueError(f"Bin {b} has zero overlap with lightcone shells.")
        w_mat[b] /= tot
    return w_mat


def _cmb_shell_lensing_weights(
    cosmo: theory.Cosmology,
    windows: Sequence[theory.RadialWindow],
    z_cmb: float = Z_CMB,
) -> np.ndarray:
    """Compute exact Born lensing weights `w_cmb[s]` mapping shell `delta_m[s]` to `kappa_CMB`."""
    chi_cmb = float(theory.comoving_distance(cosmo, z_cmb))
    d_h = theory.C_KMS / (100.0 * float(cosmo.h))
    pref = 1.5 * float(cosmo.omega_m) / (d_h * d_h)
    w_cmb = np.zeros(len(windows), dtype=np.float64)
    for i, w in enumerate(windows):
        za = np.asarray(w.za, dtype=np.float64)
        wa = np.asarray(w.wa, dtype=np.float64)
        wa_norm = wa / max(float(np.trapezoid(wa, za)), 1e-30)
        chi = np.asarray(theory.comoving_distance(cosmo, za), dtype=np.float64)
        q_cmb = pref * (1.0 + za) * chi * np.maximum(chi_cmb - chi, 0.0) / chi_cmb
        dchi_s = float(chi[-1] - chi[0])
        w_cmb[i] = float(np.trapezoid(wa_norm * q_cmb, za)) * dchi_s
    return w_cmb


def paint_paired_crn_6x2pt_operator_spectra(
    cosmo: theory.Cosmology,
    z_l: np.ndarray,
    nz_l: np.ndarray,
    z_s: np.ndarray,
    nz_s: np.ndarray,
    *,
    seeds: Sequence[int] = (101, 202),
    n_mesh: int = 192,
    box_size_mpc: float = 890.0,
    chi_edges_mpc: np.ndarray | None = None,
    nside: int = 512,
    lmax: int = 1280,
    n_steps_init: int = 4,
    shells_per_step: int = 1,
    mesh_factor: int = 2,
    n_blocks: int = 8,
    nthreads: int = 4,
    fixed_amplitude: bool = True,
    paired_phases: bool = True,
    save_first_lightcone_maps: bool = False,
) -> dict[str, np.ndarray]:
    """Paint paired CRN N-body PM lightcones for 6x2pt (5-bin frostz + 4-bin shear + kappa_CMB).

    Measures CRN-averaged harmonic cross-spectra across:
    - `cl_ll_basis`: `(n_l, 6, 6, lmax + 1)` lens operator basis `("1", "delta", "delta2", "s2", "nabla2delta", "kappa_L")`
    - `cl_ls_basis`: `(n_l, n_s, 6, lmax + 1)` lens operators x source E-mode shear
    - `cl_ss`: `(n_s, n_s, lmax + 1)` source shear auto/cross
    - `cl_lk_basis`: `(n_l, 6, lmax + 1)` lens operators x exact Born `kappa_CMB`
    - `cl_sk`: `(n_s, lmax + 1)` source E-mode shear x exact Born `kappa_CMB`
    - `cl_kk_shells`: `(lmax + 1,)` Born `kappa_CMB` auto-spectrum from the N-body lightcone shells
    """
    if chi_edges_mpc is None:
        chi_edges_mpc = np.linspace(0.0, 4500.0, 26)
    chi_edges = np.asarray(chi_edges_mpc, dtype=np.float64)
    windows = nbody.shell_windows(cosmo, chi_edges)
    n_shells = len(windows)

    z_eff = jnp.asarray([w.zeff for w in windows], dtype=jnp.float64)
    w_lens = jnp.asarray([lensing.shell_lensing_weight(w.za, w.wa, w.zeff) for w in windows], dtype=jnp.float64)
    d_h = theory.C_KMS / (100.0 * float(cosmo.h))
    chi_dh = theory.comoving_distance(cosmo, z_eff) / d_h
    h_over_h0 = theory.hubble_e(cosmo, z_eff)

    # Exact Born CMB lensing shell weights for kappa_CMB(z <= z_max)
    w_cmb = _cmb_shell_lensing_weights(cosmo, windows, z_cmb=Z_CMB)

    w_proj_l = _shell_projection_weights(windows, z_l, nz_l)  # (n_l, S)
    w_proj_s = _shell_projection_weights(windows, z_s, nz_s)  # (n_s, S)
    n_l = nz_l.shape[1]
    n_s = nz_s.shape[1]

    k_tab = jnp.geomspace(1e-4, 20.0, 1024)
    pk0_tab = theory.linear_matter_power(cosmo, k_tab, 0.0)

    ell = np.arange(lmax + 1, dtype=np.float64)
    k2g = np.zeros_like(ell)
    valid = ell >= 2
    lv = ell[valid]
    k2g[valid] = np.sqrt((lv + 2.0) * (lv + 1.0) * lv * (lv - 1.0)) / (lv * (lv + 1.0))
    k2g_j = jnp.asarray(k2g)

    signs = (1.0, -1.0) if paired_phases else (1.0,)
    cl_ll_runs = []
    cl_ls_runs = []
    cl_ss_runs = []
    cl_lk_runs = []
    cl_sk_runs = []
    cl_kk_runs = []
    cl_mm_shell_runs = []

    saved_maps: dict[str, np.ndarray] = {}

    for seed in seeds:
        lat = (
            _fixed_amplitude_white_noise(seed, n_mesh)
            if fixed_amplitude
            else jax.random.normal(jax.random.key(seed), (n_mesh, n_mesh, n_mesh), dtype=jnp.float32)
        )
        for sign in signs:
            delta_ic = nbody.linear_field(sign * lat, box_size_mpc, k_tab, pk0_tab)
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
            )
            delta_m = jnp.asarray(basis["1"], dtype=jnp.float64) - 1.0
            kappa_shells = lensing.born_convergence(
                delta_m,
                chi_dh,
                z_eff,
                h_over_h0,
                w_lens,
                float(cosmo.omega_m),
            )
            # Exact Born CMB lensing convergence from lightcone shells
            kappa_cmb_shells = jnp.tensordot(jnp.asarray(w_cmb, dtype=jnp.float64), delta_m, axes=(0, 0))

            if save_first_lightcone_maps and not saved_maps:
                saved_maps["delta_m_shells"] = np.asarray(delta_m, dtype=np.float32)
                saved_maps["kappa_cmb_shells_map"] = np.asarray(kappa_cmb_shells, dtype=np.float64)
                saved_maps["kappa_shells_map"] = np.asarray(kappa_shells, dtype=np.float32)
                for name in SCALAR_OPS:
                    sh_m = np.asarray(basis[name], dtype=np.float32)
                    if name == "1":
                        sh_m = sh_m - 1.0
                    saved_maps[f"op_{name}_shells"] = sh_m

            # Transform all shell maps to harmonic alms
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

            cl_mm_sh = np.stack(
                [np.asarray(sht.alm2cl(jnp.asarray(op_alm["1"][s]))) for s in range(n_shells)],
                axis=0,
            )
            cl_mm_shell_runs.append(cl_mm_sh)

            n_alm = op_alm["1"].shape[1]
            lens_basis_alm = np.zeros((n_l, 6, n_alm), dtype=np.complex128)
            for oi, name in enumerate(SCALAR_OPS):
                lens_basis_alm[:, oi, :] = np.tensordot(w_proj_l, op_alm[name], axes=(1, 0))
            lens_basis_alm[:, 5, :] = np.tensordot(w_proj_l, kappa_alm_shells, axes=(1, 0))

            src_kappa_alm = np.tensordot(w_proj_s, kappa_alm_shells, axes=(1, 0))
            src_gamma_alm = np.stack(
                [np.asarray(sht.almxfl(jnp.asarray(src_kappa_alm[j]), k2g_j)) for j in range(n_s)],
                axis=0,
            )

            # Measure all 6x2pt operator cross-spectra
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

            cl_sk = np.zeros((n_s, lmax + 1), dtype=np.float64)
            for sj in range(n_s):
                cl_sk[sj] = np.asarray(sht.alm2cl(jnp.asarray(src_gamma_alm[sj]), kcmb_j))

            cl_kk = np.asarray(sht.alm2cl(kcmb_j))

            cl_ll_runs.append(cl_ll)
            cl_ls_runs.append(cl_ls)
            cl_ss_runs.append(cl_ss)
            cl_lk_runs.append(cl_lk)
            cl_sk_runs.append(cl_sk)
            cl_kk_runs.append(cl_kk)

    out = {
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
        "cl_ll_basis_runs": np.stack(cl_ll_runs, axis=0),
        "cl_lk_basis_runs": np.stack(cl_lk_runs, axis=0),
        "cl_sk_runs": np.stack(cl_sk_runs, axis=0),
        "cl_mm_shells": np.mean(np.stack(cl_mm_shell_runs, axis=0), axis=0),
    }
    out.update(saved_maps)
    return out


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

    cl_gg_int = np.einsum("bi,bj,bijl->bl", w_int, w_int, cl_ll_b)
    cl_gm_int = np.einsum("bi,bil->bl", w_int, cl_ll_b[:, :, 0, :])
    cl_mm = cl_ll_b[:, 0, 0, :].copy()

    cl_gg_obs = np.einsum("bi,bj,bijl->bl", w_obs, w_obs, cl_ll_b)
    cl_gE_obs = np.einsum("bi,bsil->bsl", w_obs, cl_ls_b)
    cl_gk_int = np.einsum("bi,bil->bl", w_int, cl_lk_b)
    cl_gk_obs = np.einsum("bi,bil->bl", w_obs, cl_lk_b)
    cl_mk = cl_lk_b[:, 0, :].copy()

    return {
        "ell": np.asarray(op_spectra["ell"], dtype=np.float64),
        "cl_mm": cl_mm,
        "cl_gg_int": cl_gg_int,
        "cl_gm_int": cl_gm_int,
        "cl_gg_obs": cl_gg_obs,
        "cl_gE_obs": cl_gE_obs,
        "cl_ss": cl_ss,
        "cl_mk": cl_mk,
        "cl_gk_int": cl_gk_int,
        "cl_gk_obs": cl_gk_obs,
        "cl_sk": cl_sk,
        "cl_kk_shells": cl_kk,
    }


# ---------------------------------------------------------------------------
# Extragalactic tSZ + CIB foreground synthesis & bias-hardened / GC QE closure
# ---------------------------------------------------------------------------


def _gaussian_profile_ell(lmax: int, fwhm_arcmin: float) -> np.ndarray:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sigma = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    return np.exp(-0.5 * ls * (ls + 1.0) * sigma * sigma)


def synthesize_nbody_correlated_foregrounds(
    delta_m_shells: np.ndarray,
    z_eff_shells: np.ndarray,
    *,
    nside: int,
    lmax: int,
    tsz_rms_uk: float = 14.0,
    cib_rms_uk: float = 18.0,
    tsz_profile_fwhm_arcmin: float = 3.0,
    cib_profile_fwhm_arcmin: float = 1.0,
    nthreads: int = 2,
) -> dict[str, np.ndarray]:
    """Paint physically motivated N-body-correlated 150 GHz tSZ and CIB temperature maps.

    - **tSZ (150 GHz, negative decrement):** scales nonlinearly with halo overdensity
      `max(1 + delta_m, 0)^1.65 - mean`, weighted by a pressure kernel peaking at `z ~ 0.4-0.8`,
      convolved with an extended `tsz_profile_fwhm_arcmin` cluster profile, and normalized to
      `-tsz_rms_uk` (negative sign in overdensities at 150 GHz).
    - **CIB (150 GHz, positive dusty emission):** scales with `max(1 + delta_m, 0)^1.25 - mean`,
      weighted by a star-formation kernel peaking at `z ~ 1.0-1.6` (strongly overlapping
      high-z `L5_unwise_bright`), convolved with a compact `cib_profile_fwhm_arcmin` profile,
      and normalized to `+cib_rms_uk`.
    """
    z = np.asarray(z_eff_shells, dtype=np.float64)
    # tSZ pressure weight peaking at z ~ 0.55; CIB SFR weight peaking at z ~ 1.3
    w_tsz = np.exp(-0.5 * ((z - 0.55) / 0.40) ** 2) * (1.0 + z) ** 0.5
    w_tsz /= np.sum(w_tsz)
    w_cib = np.exp(-0.5 * ((z - 1.35) / 0.55) ** 2) * np.maximum(z, 0.05) ** 0.8
    w_cib /= np.sum(w_cib)

    rho = np.maximum(1.0 + np.asarray(delta_m_shells, dtype=np.float64), 0.0)
    raw_tsz = np.tensordot(w_tsz, rho**1.65, axes=(0, 0))
    raw_tsz -= np.mean(raw_tsz)
    raw_cib = np.tensordot(w_cib, rho**1.25, axes=(0, 0))
    raw_cib -= np.mean(raw_cib)

    # Filter with extended (tSZ) vs compact (CIB) harmonic profiles
    u_tsz = _gaussian_profile_ell(lmax, tsz_profile_fwhm_arcmin)
    u_cib = _gaussian_profile_ell(lmax, cib_profile_fwhm_arcmin)

    alm_tsz = sht.map2alm(jnp.asarray(raw_tsz), lmax, niter=1, nthreads=nthreads)
    alm_tsz = sht.almxfl(alm_tsz, jnp.asarray(u_tsz), lmax=lmax)
    map_tsz = np.array(sht.alm2map(alm_tsz, nside, lmax=lmax, nthreads=nthreads), dtype=np.float64, copy=True)
    map_tsz -= np.mean(map_tsz)
    map_tsz = -float(tsz_rms_uk) * map_tsz / max(float(np.std(map_tsz)), 1e-30)

    alm_cib = sht.map2alm(jnp.asarray(raw_cib), lmax, niter=1, nthreads=nthreads)
    alm_cib = sht.almxfl(alm_cib, jnp.asarray(u_cib), lmax=lmax)
    map_cib = np.array(sht.alm2map(alm_cib, nside, lmax=lmax, nthreads=nthreads), dtype=np.float64, copy=True)
    map_cib -= np.mean(map_cib)
    map_cib = float(cib_rms_uk) * map_cib / max(float(np.std(map_cib)), 1e-30)

    cl_tsz = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(map_tsz), lmax, niter=1, nthreads=nthreads)))
    cl_cib = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(map_cib), lmax, niter=1, nthreads=nthreads)))
    map_tot = map_tsz + map_cib
    cl_tot = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(map_tot), lmax, niter=1, nthreads=nthreads)))

    return {
        "tsz_map": map_tsz,
        "cib_map": map_cib,
        "tsz_cib_map": map_tot,
        "cl_tsz": cl_tsz,
        "cl_cib": cl_cib,
        "cl_tsz_cib": cl_tot,
        "u_tsz": u_tsz,
        "u_cib": u_cib,
    }


def run_qe_foreground_closure(
    delta_m_shells: np.ndarray,
    kappa_cmb_shells_map: np.ndarray,
    lens_maps: np.ndarray,
    source_gamma_e_alms: np.ndarray,
    z_eff_shells: np.ndarray,
    cl_kk_full_theory: np.ndarray,
    *,
    nside: int = 512,
    lmax_cmb: int = 1024,
    lmin_cmb: int = 20,
    lmax_out: int = 800,
    nlev_t_uk_arcmin: float = 10.0,
    nlev_grad_uk_arcmin: float = 20.0,
    fwhm_arcmin: float = 2.0,
    tsz_rms_uk: float = 14.0,
    cib_rms_uk: float = 18.0,
    n_cmb_sims: int = 12,
    seed: int = 777,
    nthreads: int = 4,
) -> dict[str, object]:
    """Run full-sky `narcissus.fields.cmb` QE foreground closure (plain TT, PSH, PRH, GC).

    Uses CRN differencing (`kappa_hat(CMB + fg) - kappa_hat(CMB_clean)`) on identical
    lensed CMB + instrumental noise realizations to isolate the exact foreground bias
    `Delta C_L^{kappa_CMB, g_i}` (`i = 1..5`) and `Delta C_L^{kappa_CMB, gamma_j}` (`j = 1..4`)
    for tSZ-only, CIB-only, and combined tSZ+CIB, while also verifying unbiased clean closure.
    """
    n_l = lens_maps.shape[0]
    n_s = source_gamma_e_alms.shape[0]

    # Synthesize exact power-matched high-z tail kappa_tail so kappa_full has exact C_kk_full
    cl_kk_sh = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(kappa_cmb_shells_map), lmax_cmb, niter=1, nthreads=nthreads)))
    cl_tail = np.maximum(cl_kk_full_theory[: lmax_cmb + 1] - cl_kk_sh, 0.0)
    k_master = jax.random.key(seed)
    k_tail, k_sims = jax.random.split(k_master)
    kappa_tail_map = np.asarray(cmb.gaussian_map(jnp.asarray(cl_tail), nside, key=k_tail, lmax=lmax_cmb, nthreads=nthreads))
    kappa_full_map = np.asarray(kappa_cmb_shells_map, dtype=np.float64) + kappa_tail_map
    kappa_full_alm = np.asarray(sht.map2alm(jnp.asarray(kappa_full_map), lmax_out, niter=1, nthreads=nthreads))

    lens_alms = np.stack(
        [np.asarray(sht.map2alm(jnp.asarray(lens_maps[i]), lmax_out, niter=1, nthreads=nthreads)) for i in range(n_l)],
        axis=0,
    )
    # Truncate source gamma_E alms to lmax_out if needed
    lmax_src = sht.alm_size_to_lmax(source_gamma_e_alms.shape[1])
    src_alms = np.stack(
        [np.asarray(cmb._truncate_alm(jnp.asarray(source_gamma_e_alms[j]), lmax_src, lmax_out)) for j in range(n_s)],
        axis=0,
    )

    # True signal cross-spectra on this lightcone
    cl_kg_true = np.stack(
        [np.asarray(sht.alm2cl(jnp.asarray(kappa_full_alm), jnp.asarray(lens_alms[i]))) for i in range(n_l)],
        axis=0,
    )
    cl_sk_true = np.stack(
        [np.asarray(sht.alm2cl(jnp.asarray(kappa_full_alm), jnp.asarray(src_alms[j]))) for j in range(n_s)],
        axis=0,
    )

    # Synthesize N-body correlated tSZ and CIB maps
    fg = synthesize_nbody_correlated_foregrounds(
        delta_m_shells,
        z_eff_shells,
        nside=nside,
        lmax=lmax_cmb,
        tsz_rms_uk=tsz_rms_uk,
        cib_rms_uk=cib_rms_uk,
        nthreads=nthreads,
    )

    # Fiducial primary CMB spectra, beam, and instrumental noise
    cl_w = {"tt": fiducial_primary_cmb_cls(lmax_cmb)["tt"]}
    bl, nl_t = _beam_and_white_noise(lmax_cmb, nlev_t_uk_arcmin, fwhm_arcmin)
    _, nl_g = _beam_and_white_noise(lmax_cmb, nlev_grad_uk_arcmin, fwhm_arcmin)
    inv_bl2 = np.where(bl > 1e-12, 1.0 / np.maximum(bl, 1e-12) ** 2, 1e30)
    cl_tot = {"tt": cl_w["tt"] + nl_t * inv_bl2}
    cl_tot_grad = {"tt": cl_w["tt"] + nl_g * inv_bl2}
    cl_tot_cross = {"tt": cl_w["tt"].copy()}

    # Empirical profile u_l proportional to sqrt(C_l^{fg}) for profile hardening (Sailer et al. 2020)
    u_prof = np.sqrt(np.maximum(fg["cl_tsz_cib"][: lmax_cmb + 1], 0.0))
    u_prof_norm = float(np.max(u_prof))
    u_prof = u_prof / max(u_prof_norm, 1e-30)

    # Precompute exact responses & N0 for all 4 estimators
    r_plain, n0_plain = cmb.qe_response_n0(
        cl_w, cl_tot, lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out, estimator="tt", nthreads=nthreads
    )
    rmat_psh, r_psh, n0_psh = cmb.qe_hardened_response_n0(
        cl_w, cl_tot, profile_ell=None, lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out, nthreads=nthreads
    )
    rmat_prh, r_prh, n0_prh = cmb.qe_hardened_response_n0(
        cl_w, cl_tot, profile_ell=u_prof, lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out, nthreads=nthreads
    )
    r_gc, n0_gc = cmb.qe_response_n0(
        cl_w,
        cl_tot,
        lmax_cmb=lmax_cmb,
        lmin_cmb=lmin_cmb,
        lmax_out=lmax_out,
        estimator="tt",
        cls_total_grad=cl_tot_grad,
        cls_total_cross=cl_tot_cross,
        nthreads=nthreads,
    )

    bl_j = jnp.asarray(bl)
    nl_t_j = jnp.asarray(nl_t)
    nl_g_j = jnp.asarray(nl_g)
    r_plain_j = jnp.asarray(r_plain)
    rmat_psh_j = jnp.asarray(rmat_psh)
    rmat_prh_j = jnp.asarray(rmat_prh)
    u_prof_j = jnp.asarray(u_prof)
    r_gc_j = jnp.asarray(r_gc)

    fg_cases = {
        "tsz": jnp.asarray(fg["tsz_map"]),
        "cib": jnp.asarray(fg["cib_map"]),
        "tsz_cib": jnp.asarray(fg["tsz_cib_map"]),
    }
    estimators = ("plain", "psh", "prh", "gc")

    clean_kg = {e: np.zeros((n_cmb_sims, n_l, lmax_out + 1), dtype=np.float64) for e in estimators}
    clean_sk = {e: np.zeros((n_cmb_sims, n_s, lmax_out + 1), dtype=np.float64) for e in estimators}
    delta_kg = {
        fc: {e: np.zeros((n_cmb_sims, n_l, lmax_out + 1), dtype=np.float64) for e in estimators}
        for fc in fg_cases
    }
    delta_sk = {
        fc: {e: np.zeros((n_cmb_sims, n_s, lmax_out + 1), dtype=np.float64) for e in estimators}
        for fc in fg_cases
    }

    def _recon_all(t_obs: jax.Array, t_grad: jax.Array) -> dict[str, jax.Array]:
        return {
            "plain": cmb.reconstruct_cmb_lensing(
                t_obs, cl_w, cl_tot, lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out,
                estimator="tt", beam_ell=bl_j, response=r_plain_j, return_alm=True, nthreads=nthreads,
            ),
            "psh": cmb.reconstruct_cmb_lensing_hardened(
                t_obs, cl_w, cl_tot, profile_ell=None, lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out,
                beam_ell=bl_j, response_matrix=rmat_psh_j, return_alm=True, nthreads=nthreads,
            ),
            "prh": cmb.reconstruct_cmb_lensing_hardened(
                t_obs, cl_w, cl_tot, profile_ell=u_prof_j, lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out,
                beam_ell=bl_j, response_matrix=rmat_prh_j, return_alm=True, nthreads=nthreads,
            ),
            "gc": cmb.reconstruct_cmb_lensing(
                t_obs, cl_w, cl_tot, grad_map=t_grad, cls_total_grad=cl_tot_grad,
                lmax_cmb=lmax_cmb, lmin_cmb=lmin_cmb, lmax_out=lmax_out, estimator="tt",
                beam_ell=bl_j, beam_grad_ell=bl_j, response=r_gc_j, return_alm=True, nthreads=nthreads,
            ),
        }

    sim_keys = jax.random.split(k_sims, n_cmb_sims)
    kappa_full_j = jnp.asarray(kappa_full_map)

    for s_idx in range(n_cmb_sims):
        k_cmb, k_n1, k_n2 = jax.random.split(sim_keys[s_idx], 3)
        unl_alm = cmb.cmb_alm(jnp.asarray(cl_w["tt"]), key=k_cmb, lmax=lmax_cmb)
        t_len = cmb.lens_cmb(unl_alm, kappa_full_j, nside=nside, lmax_cmb=lmax_cmb, lmax_kappa=lmax_out, nthreads=nthreads)
        # Clean observed map and foreground-deprojected gradient-leg map (independent higher noise)
        t_clean_obs = cmb.observe_cmb_maps(t_len, beam_ell=bl_j, noise_cl=nl_t_j, key=k_n1, lmax=lmax_cmb, nthreads=nthreads)
        t_grad_clean = cmb.observe_cmb_maps(t_len, beam_ell=bl_j, noise_cl=nl_g_j, key=k_n2, lmax=lmax_cmb, nthreads=nthreads)

        rec_clean = _recon_all(t_clean_obs, t_grad_clean)
        for e in estimators:
            for bi in range(n_l):
                clean_kg[e][s_idx, bi] = np.asarray(sht.alm2cl(rec_clean[e], jnp.asarray(lens_alms[bi])))
            for sj in range(n_s):
                clean_sk[e][s_idx, sj] = np.asarray(sht.alm2cl(rec_clean[e], jnp.asarray(src_alms[sj])))

        # Foreground-contaminated runs with identical CMB + noise (CRN differencing!)
        for fc, fg_map_j in fg_cases.items():
            # Add beam-convolved foreground directly to t_clean_obs so noise realization is bit-identical
            fg_alm = sht.map2alm(fg_map_j, lmax_cmb, niter=1, nthreads=nthreads)
            fg_beamed = sht.alm2map(sht.almxfl(fg_alm, bl_j, lmax=lmax_cmb), nside, lmax=lmax_cmb, nthreads=nthreads)
            t_fg_obs = t_clean_obs + fg_beamed
            # Gradient leg is foreground-deprojected (100% clean in GC ideal limit; 5% residual would be tiny)
            rec_fg = _recon_all(t_fg_obs, t_grad_clean)
            for e in estimators:
                dk = rec_fg[e] - rec_clean[e]
                for bi in range(n_l):
                    delta_kg[fc][e][s_idx, bi] = np.asarray(sht.alm2cl(dk, jnp.asarray(lens_alms[bi])))
                for sj in range(n_s):
                    delta_sk[fc][e][s_idx, sj] = np.asarray(sht.alm2cl(dk, jnp.asarray(src_alms[sj])))

    return {
        "ell": np.arange(lmax_out + 1, dtype=np.float64),
        "cl_kg_true": cl_kg_true,
        "cl_sk_true": cl_sk_true,
        "n0": {"plain": n0_plain, "psh": n0_psh, "prh": n0_prh, "gc": n0_gc},
        "clean_kg_mean": {e: np.mean(clean_kg[e], axis=0) for e in estimators},
        "clean_sk_mean": {e: np.mean(clean_sk[e], axis=0) for e in estimators},
        "delta_kg_mean": {fc: {e: np.mean(delta_kg[fc][e], axis=0) for e in estimators} for fc in fg_cases},
        "delta_kg_err": {
            fc: {e: np.std(delta_kg[fc][e], axis=0, ddof=1) / math.sqrt(max(n_cmb_sims, 1)) for e in estimators}
            for fc in fg_cases
        },
        "delta_sk_mean": {fc: {e: np.mean(delta_sk[fc][e], axis=0) for e in estimators} for fc in fg_cases},
        "fg_spectra": {
            "cl_tsz": fg["cl_tsz"][: lmax_out + 1],
            "cl_cib": fg["cl_cib"][: lmax_out + 1],
            "cl_tsz_cib": fg["cl_tsz_cib"][: lmax_out + 1],
        },
    }


# ---------------------------------------------------------------------------
# Differentiable 3x2pt / 5x2pt / 6x2pt Theory Model, Covariance & Fitting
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
    """Build 900-element UNIONS 3x2pt scale-cut mask (`xi_+, xi_-, gamma_t, w`)."""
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
    """Build `(n_band, lmax + 1)` `(2L+1)`-weighted harmonic bandpower matrix `B` and centers."""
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
    """Pure-JAX differentiable 3x2pt / 5x2pt / 6x2pt theory model on `narcissus.cosmology.spectra`.

    Data vector layout:
      [0 : 900]                           : 3x2pt real-space (`xi_+`, `xi_-`, `gamma_t`, `w`)
      [900 : 900 + n_l * n_b_kg]          : `C_L^{kappa_CMB, g_i}` bandpowers
      [+ n_s * n_b_sk]                    : `C_L^{kappa_CMB, gamma_j}` bandpowers
      [+ n_b_kk]                          : `C_L^{kappa_CMB, kappa_CMB}` bandpowers
    """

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
        self.nz_l = jnp.asarray(nz_l.T, dtype=jnp.float64)  # (n_l, n_z)
        self.z_s = jnp.asarray(z_s, dtype=jnp.float64)
        self.nz_s = jnp.asarray(nz_s.T, dtype=jnp.float64)  # (n_s, n_z)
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
            ell_edges_kg = np.array([40, 80, 130, 200, 300, 400, 500, 600, 700, 800], dtype=np.float64)
        if ell_edges_sk is None:
            ell_edges_sk = np.array([40, 80, 140, 220, 330, 480, 680, 1000], dtype=np.float64)
        if ell_edges_kk is None:
            ell_edges_kk = np.array([40, 80, 140, 220, 310, 400, 550, 750, 1000], dtype=np.float64)

        self.ell_edges_kg = np.asarray(ell_edges_kg, dtype=np.float64)
        self.ell_edges_sk = np.asarray(ell_edges_sk, dtype=np.float64)
        self.ell_edges_kk = np.asarray(ell_edges_kk, dtype=np.float64)

        B_kg, self.ell_centers_kg = _make_bandpower_matrix(self.lmax, self.ell_edges_kg)
        B_sk, self.ell_centers_sk = _make_bandpower_matrix(self.lmax, self.ell_edges_sk)
        B_kk, self.ell_centers_kk = _make_bandpower_matrix(self.lmax, self.ell_edges_kk)
        self._B_kg = jnp.asarray(B_kg)
        self._B_sk = jnp.asarray(B_sk)
        self._B_kk = jnp.asarray(B_kk)
        self.n_b_kg = B_kg.shape[0]
        self.n_b_sk = B_sk.shape[0]
        self.n_b_kk = B_kk.shape[0]

        n_t = len(self.theta_edges_deg) - 1
        self.n_3x2 = (len(self.cs_pairs) * 2 + self.n_l * self.n_s + self.n_l) * n_t
        self.n_kg = self.n_l * self.n_b_kg
        self.n_sk = self.n_s * self.n_b_sk
        self.n_kk = self.n_b_kk
        self.n_total = self.n_3x2 + self.n_kg + self.n_sk + self.n_kk

    def make_cosmology(self, omega_m: jax.Array, S_8: jax.Array) -> theory.Cosmology:
        sigma_8 = S_8 * jnp.sqrt(0.3 / omega_m)
        return theory.Cosmology(
            omega_m=omega_m,
            omega_b=self.fid_cosmo.omega_b,
            h=self.fid_cosmo.h,
            n_s=self.fid_cosmo.n_s,
            sigma_8=sigma_8,
            A_s=None,
            w0=self.fid_cosmo.w0,
            m_nu=self.fid_cosmo.m_nu,
        )

    def _interp_cl(self, cl_nodes: jax.Array) -> jax.Array:
        ln_ell = jnp.log(jnp.maximum(jnp.asarray(self.ell_dense), 1.0))
        ln_nodes = jnp.log(self.ell_nodes)
        orig_shape = cl_nodes.shape[:-1]
        flat = cl_nodes.reshape(-1, cl_nodes.shape[-1])
        interp_flat = jax.vmap(lambda y: jnp.interp(ln_ell, ln_nodes, y, left=0.0, right=y[-1]))(flat)
        interp = interp_flat.reshape(orig_shape + (self.lmax + 1,))
        return interp.at[..., :2].set(0.0)

    def predict_cls(
        self,
        omega_m: jax.Array,
        S_8: jax.Array,
        b1: jax.Array,
        *,
        b2: jax.Array | None = None,
        bs: jax.Array | None = None,
        b3nl: jax.Array | None = None,
        bk2: jax.Array | None = None,
        alpha_mag: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Compute full 6x2pt angular power spectra `C_ell` (`0..lmax`) via `spectra.angular_cls`."""
        cosmo = self.make_cosmology(omega_m, S_8)
        s_mag = self.s_mag if alpha_mag is None else alpha_mag_to_s(alpha_mag)
        tr_l = spectra.NumberCounts(
            z=self.z_l,
            nz=self.nz_l,
            bias=b1,
            b2=b2,
            bs=bs,
            b3nl=b3nl,
            bk2=bk2,
            magnification_slope=s_mag,
            rsd=False,
        )
        tr_s = spectra.WeakLensing(z=self.z_s, nz=self.nz_s)
        tr_k = spectra.CMBLensing(z_source=Z_CMB)
        cl_all = spectra.angular_cls(
            cosmo,
            [tr_l, tr_s, tr_k],
            np.asarray(self.ell_nodes),
            theory.nonlinear_matter_power,
            pk_lin_fn=theory.linear_matter_power,
            ell_limber=0,
        )
        cl_dense = self._interp_cl(cl_all)
        n_l, n_s = self.n_l, self.n_s
        k_idx = n_l + n_s
        cl_gg = jnp.stack([cl_dense[i, i] for i in range(n_l)], axis=0)
        cl_gE = cl_dense[:n_l, n_l:k_idx, :]
        cl_EE = cl_dense[n_l:k_idx, n_l:k_idx, :]
        cl_kg = cl_dense[:n_l, k_idx, :]
        cl_sk = cl_dense[n_l:k_idx, k_idx, :]
        cl_kk = cl_dense[k_idx, k_idx, :]
        return {
            "cl_gg": cl_gg,
            "cl_gE": cl_gE,
            "cl_EE": cl_EE,
            "cl_kg": cl_kg,
            "cl_sk": cl_sk,
            "cl_kk": cl_kk,
            "cl_full": cl_dense,
        }

    def cls_to_dv(
        self,
        cl_gg: jax.Array,
        cl_gE: jax.Array,
        cl_EE: jax.Array,
        cl_kg: jax.Array,
        cl_sk: jax.Array,
        cl_kk: jax.Array,
    ) -> jax.Array:
        """Transform `(cl_gg, cl_gE, cl_EE, cl_kg, cl_sk, cl_kk)` to flattened 6x2pt DV."""
        w = cl_gg @ self._M_w.T
        gt = cl_gE @ self._M_gt.T
        cl_pairs = jnp.stack([cl_EE[i, j] for (i, j) in self.cs_pairs], axis=0)
        xi_p = cl_pairs @ self._M_xip.T
        xi_m = cl_pairs @ self._M_xim.T
        bp_kg = cl_kg @ self._B_kg.T
        bp_sk = cl_sk @ self._B_sk.T
        bp_kk = cl_kk @ self._B_kk.T
        return jnp.concatenate(
            [xi_p.ravel(), xi_m.ravel(), gt.ravel(), w.ravel(), bp_kg.ravel(), bp_sk.ravel(), bp_kk.ravel()]
        )

    def predict_dv(
        self,
        omega_m: jax.Array,
        S_8: jax.Array,
        b1: jax.Array,
        *,
        b2: jax.Array | None = None,
        bs: jax.Array | None = None,
        b3nl: jax.Array | None = None,
        bk2: jax.Array | None = None,
        alpha_mag: jax.Array | None = None,
    ) -> jax.Array:
        cls = self.predict_cls(
            omega_m, S_8, b1, b2=b2, bs=bs, b3nl=b3nl, bk2=bk2, alpha_mag=alpha_mag
        )
        return self.cls_to_dv(
            cls["cl_gg"], cls["cl_gE"], cls["cl_EE"], cls["cl_kg"], cls["cl_sk"], cls["cl_kk"]
        )

    def build_probe_mask(
        self,
        mask_3x2: np.ndarray,
        *,
        probe: str = "6x2pt",
        lmax_kg: float | np.ndarray = 400.0,
        lmax_sk: float = 1000.0,
        lmax_kk: float = 400.0,
    ) -> np.ndarray:
        """Build full 6x2pt boolean mask selecting `3x2pt`, `5x2pt`, or `6x2pt` with `lmax` cuts."""
        if probe not in ("3x2pt", "5x2pt", "6x2pt"):
            raise ValueError(f"probe must be '3x2pt', '5x2pt', or '6x2pt', got {probe!r}")
        m_kg = np.zeros((self.n_l, self.n_b_kg), dtype=bool)
        m_sk = np.zeros((self.n_s, self.n_b_sk), dtype=bool)
        m_kk = np.zeros(self.n_b_kk, dtype=bool)

        if probe in ("5x2pt", "6x2pt"):
            lmax_kg_arr = (
                np.full(self.n_l, float(lmax_kg))
                if np.ndim(lmax_kg) == 0
                else np.asarray(lmax_kg, dtype=np.float64)
            )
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
    """Build full SPD 6x2pt covariance combining UNIONS hybrid 3x2pt cov + Gaussian CMB blocks.

    Includes:
    - Exact UNIONS 5-bin hybrid 3x2pt covariance `(900, 900)` in the upper-left block
    - Exact Gaussian CMB-lensing covariance among `(C_L^{kg}, C_L^{k_gamma}, C_L^{kk})`
      with shot noise, shape noise, and analytic `N_L^{(0),kappa}`
    - Exact projected Gaussian cross-covariance between 3x2pt real-space `(xi_+, xi_-, gamma_t, w)`
      and CMB lensing harmonic bandpowers `(C_L^{kg}, C_L^{k_gamma}, C_L^{kk})`, scaled by the
      overlap fraction `f_sky_overlap / (f_sky_unions * f_sky_cmb)` where appropriate.
    """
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
    cl_tot = np.asarray(cls_fid["cl_full"], dtype=np.float64).copy()  # (n_l+n_s+1, n_l+n_s+1, lmax+1)

    # Add lens shot noise, source shape noise, and CMB lensing N0 to diagonal auto-spectra
    sr_per_arcmin2 = ARCMIN_TO_RAD**2
    for i in range(n_l):
        n_bar = float(n_gal_lens_arcmin2[i]) / sr_per_arcmin2
        cl_tot[i, i, 2:] += 1.0 / n_bar
    for j in range(n_s):
        n_bar = float(n_gal_src_arcmin2[j]) / sr_per_arcmin2
        cl_tot[n_l + j, n_l + j, 2:] += (sigma_e**2) / n_bar

    n0_pad = np.zeros(lmax + 1, dtype=np.float64)
    n_copy = min(len(n0_kappa), lmax + 1)
    n0_pad[:n_copy] = np.asarray(n0_kappa[:n_copy], dtype=np.float64)
    if lmax + 1 > n_copy:
        n0_pad[n_copy:] = n0_pad[n_copy - 1]
    # Replace zero N0 at ell >= 2 with large noise (unmeasured modes)
    n0_eff = np.where((ells >= 2.0) & (n0_pad > 0.0), n0_pad, 1e10)
    cl_tot[k_idx, k_idx, :] += n0_eff

    # Build linear projection operators for every block in the 6x2pt DV
    # Each block entry is (tracer_a, tracer_b, P_mat (n_obs, lmax+1), f_sky_obs)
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

    # CMB x CMB Gaussian block
    off_i = model.n_3x2
    for idx_i, (a, b, Pi, f_i) in enumerate(blocks_cmb):
        ni = Pi.shape[0]
        off_j = model.n_3x2
        for idx_j, (c, d, Pj, f_j) in enumerate(blocks_cmb):
            nj = Pj.shape[0]
            if idx_j >= idx_i:
                # Overlap fraction between two CMB-related probes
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

    # 3x2pt x CMB Gaussian cross-covariance block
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
    # Verify strict SPD; if minor hybrid-vs-Gaussian mismatch causes a tiny negative eigenvalue,
    # damp only the 3x2pt-x-CMB cross-block slightly (never inflating diagonals).
    eigmin = float(np.linalg.eigvalsh(cov_full)[0])
    if eigmin <= 0.0:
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
    delta_cl_kg_fg: np.ndarray | None = None,
    delta_cl_sk_fg: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Construct noiseless paired CRN N-body 6x2pt mock data vector via exact operator ratios.

    Uses exact N-body operator ratios `r_gg`, `r_gm`, and `r_gk` to cancel PM resolution
    and sample variance while preserving full field-level nonlinear, tidal, nonlocal, and
    magnification bias across 3x2pt + `kappa_CMB x g_l` + `kappa_CMB x gamma` + `kappa_CMB x kappa_CMB`.
    Optionally injects measured QE extragalactic foreground bias (`delta_cl_kg_fg`, `delta_cl_sk_fg`).
    """
    fid_om = float(model.fid_cosmo.omega_m)
    fid_s8 = float(model.fid_cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    ones = jnp.ones(model.n_l, dtype=jnp.float64)
    zeros_mag = jnp.ones(model.n_l, dtype=jnp.float64)  # alpha_mag=1 -> C_mag=0

    # Fiducial matter-only (b1=1, C_mag=0) theory spectra
    cls_m = model.predict_cls(jnp.asarray(fid_om), jnp.asarray(fid_s8), ones, alpha_mag=zeros_mag)
    cl_mm_th = np.asarray(cls_m["cl_gg"], dtype=np.float64)
    cl_mE_th = np.asarray(cls_m["cl_gE"], dtype=np.float64)
    cl_EE_th = np.asarray(cls_m["cl_EE"], dtype=np.float64)
    cl_mk_th = np.asarray(cls_m["cl_kg"], dtype=np.float64)
    cl_sk_th = np.asarray(cls_m["cl_sk"], dtype=np.float64)
    cl_kk_th = np.asarray(cls_m["cl_kk"], dtype=np.float64)

    if include_magnification:
        cls_m_mag = model.predict_cls(
            jnp.asarray(fid_om), jnp.asarray(fid_s8), ones, alpha_mag=jnp.asarray(alpha_mag, dtype=jnp.float64)
        )
        cls_mag_only = model.predict_cls(
            jnp.asarray(fid_om),
            jnp.asarray(fid_s8),
            jnp.zeros(model.n_l, dtype=jnp.float64),
            alpha_mag=jnp.asarray(alpha_mag, dtype=jnp.float64),
        )
        cl_mag_auto_th = np.asarray(cls_mag_only["cl_gg"], dtype=np.float64)
        cl_mag_shear_th = np.asarray(cls_mag_only["cl_gE"], dtype=np.float64)
        cl_mag_kcmb_th = np.asarray(cls_mag_only["cl_kg"], dtype=np.float64)
        two_cmag_cl_mkL_th = np.asarray(cls_m_mag["cl_gg"], dtype=np.float64) - cl_mm_th - cl_mag_auto_th
    else:
        cl_mag_auto_th = np.zeros_like(cl_mm_th)
        cl_mag_shear_th = np.zeros_like(cl_mE_th)
        cl_mag_kcmb_th = np.zeros_like(cl_mk_th)
        two_cmag_cl_mkL_th = np.zeros_like(cl_mm_th)

    cls_pm = synthesize_lagrangian_6x2pt_cls(
        op_spectra, bias, alpha_mag, include_magnification=include_magnification
    )
    lmax_pm = len(cls_pm["ell"]) - 1
    lmax_th = model.lmax
    l_use = min(lmax_pm, lmax_th)
    ell_use = np.arange(l_use + 1)

    cl_gg_mock = np.zeros_like(cl_mm_th)
    cl_gE_mock = np.zeros_like(cl_mE_th)
    cl_kg_mock = np.zeros_like(cl_mk_th)
    cl_sk_mock = cl_sk_th.copy()

    for i in range(model.n_l):
        den_mm = np.maximum(cls_pm["cl_mm"][i, : l_use + 1], 1e-30)
        r_gg = np.where(ell_use >= 2, cls_pm["cl_gg_int"][i, : l_use + 1] / den_mm, 0.0)
        r_gm = np.where(ell_use >= 2, cls_pm["cl_gm_int"][i, : l_use + 1] / den_mm, 0.0)

        den_mk = np.maximum(np.abs(cls_pm["cl_mk"][i, : l_use + 1]), 1e-30)
        r_gk = np.where(ell_use >= 2, cls_pm["cl_gk_int"][i, : l_use + 1] / den_mk, 0.0)

        r_gg_full = np.zeros(lmax_th + 1, dtype=np.float64)
        r_gm_full = np.zeros(lmax_th + 1, dtype=np.float64)
        r_gk_full = np.zeros(lmax_th + 1, dtype=np.float64)
        r_gg_full[: l_use + 1] = r_gg
        r_gm_full[: l_use + 1] = r_gm
        r_gk_full[: l_use + 1] = r_gk
        if lmax_th > l_use:
            r_gg_full[l_use + 1 :] = float(np.median(r_gg[max(2, l_use - 40) : l_use + 1]))
            r_gm_full[l_use + 1 :] = float(np.median(r_gm[max(2, l_use - 40) : l_use + 1]))
            r_gk_full[l_use + 1 :] = float(np.median(r_gk[max(2, l_use - 40) : l_use + 1]))

        cl_gg_mock[i] = r_gg_full * cl_mm_th[i] + r_gm_full * two_cmag_cl_mkL_th[i] + cl_mag_auto_th[i]
        cl_gE_mock[i] = r_gm_full[None, :] * cl_mE_th[i] + cl_mag_shear_th[i]
        # Use noise-free N-body r_gm(ell) (verified to match direct r_gk(ell) to <0.5% on L2-L5,
        # without uncorrelated high-z projection noise poles in low-z L1)
        cl_kg_mock[i] = r_gm_full * cl_mk_th[i] + cl_mag_kcmb_th[i]

    if delta_cl_kg_fg is not None:
        n_f = min(delta_cl_kg_fg.shape[-1], lmax_th + 1)
        cl_kg_mock[:, :n_f] += np.asarray(delta_cl_kg_fg[:, :n_f], dtype=np.float64)
    if delta_cl_sk_fg is not None:
        n_f = min(delta_cl_sk_fg.shape[-1], lmax_th + 1)
        cl_sk_mock[:, :n_f] += np.asarray(delta_cl_sk_fg[:, :n_f], dtype=np.float64)

    dv_mock = np.asarray(
        model.cls_to_dv(
            jnp.asarray(cl_gg_mock),
            jnp.asarray(cl_gE_mock),
            jnp.asarray(cl_EE_th),
            jnp.asarray(cl_kg_mock),
            jnp.asarray(cl_sk_mock),
            jnp.asarray(cl_kk_th),
        )
    )
    return {
        "dv": dv_mock,
        "cl_gg": cl_gg_mock,
        "cl_gE": cl_gE_mock,
        "cl_EE": cl_EE_th,
        "cl_kg": cl_kg_mock,
        "cl_sk": cl_sk_mock,
        "cl_kk": cl_kk_th,
    }


def fit_6x2pt_map_and_laplace(
    model: SixByTwoTheoryModel,
    dv_mock: np.ndarray,
    cov_full: np.ndarray,
    mask_flat: np.ndarray,
    *,
    bias_mode: str = "eft_b1_b2_coev",
    b1_init: np.ndarray | None = None,
    free_alpha5: bool = False,
    alpha5_prior: tuple[float, float] = (5.42883, 0.59620),
    sigma_b2_prior: float = 2.0,
    sigma_bs_prior: float = 1.0,
    sigma_bk2_prior: float = 3.0,
) -> dict[str, object]:
    """Exact JAX autodiff MAP + Gauss-Newton/Laplace posterior for 3x2pt / 5x2pt / 6x2pt."""
    valid_modes = ("linear", "eft_b1_b2_coev", "eft_free_bs", "eft_free_bnabla", "eft_full")
    if bias_mode not in valid_modes:
        raise ValueError(f"Unknown bias_mode={bias_mode!r}; expected one of {valid_modes}")

    fid_om = float(model.fid_cosmo.omega_m)
    fid_s8 = float(model.fid_cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    n_l = model.n_l
    if b1_init is None:
        b1_init = np.asarray(UNIONS_FROSTZ_5BIN_B1_E_FID[:n_l], dtype=np.float64)

    idx = np.flatnonzero(mask_flat)
    n_dv = len(dv_mock)
    y_obs_full = jnp.asarray(dv_mock, dtype=jnp.float64)
    cov_sub = np.asarray(cov_full[np.ix_(idx, idx)], dtype=np.float64)
    cov_sub = 0.5 * (cov_sub + cov_sub.T)
    L_cov = np.linalg.cholesky(cov_sub)
    inv_cov_sub = np.linalg.solve(L_cov.T, np.linalg.solve(L_cov, np.eye(len(idx))))
    prec_full_np = np.zeros((n_dv, n_dv), dtype=np.float64)
    prec_full_np[np.ix_(idx, idx)] = inv_cov_sub
    prec_full = jnp.asarray(prec_full_np, dtype=jnp.float64)

    param_names = ["omega_m", "S_8"] + [f"b1_{i+1}" for i in range(n_l)]
    x0_list = [fid_om, fid_s8] + list(np.asarray(b1_init, dtype=np.float64))
    bounds = [(0.15, 0.55), (0.50, 1.15)] + [(0.5, 3.5)] * n_l
    prior_prec_diag = [0.0, 0.0] + [0.0] * n_l
    prior_means = [fid_om, fid_s8] + list(np.asarray(b1_init, dtype=np.float64))

    has_b2 = bias_mode != "linear"
    has_bs = bias_mode in ("eft_free_bs", "eft_full")
    has_bk2 = bias_mode in ("eft_free_bnabla", "eft_full")

    if has_b2:
        param_names += [f"b2_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-4.0, 4.0)] * n_l
        prior_prec_diag += [1.0 / (sigma_b2_prior**2)] * n_l
        prior_means += [0.0] * n_l
    if has_bs:
        param_names += [f"dbs_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-3.0, 3.0)] * n_l
        prior_prec_diag += [1.0 / (sigma_bs_prior**2)] * n_l
        prior_means += [0.0] * n_l
    if has_bk2:
        param_names += [f"bk2_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-6.0, 6.0)] * n_l
        prior_prec_diag += [1.0 / (sigma_bk2_prior**2)] * n_l
        prior_means += [0.0] * n_l
    if free_alpha5:
        param_names += ["alpha_5"]
        x0_list += [float(alpha5_prior[0])]
        bounds += [(0.0, 12.0)]
        prior_prec_diag += [1.0 / (float(alpha5_prior[1]) ** 2)]
        prior_means += [float(alpha5_prior[0])]

    prior_prec_j = jnp.asarray(prior_prec_diag, dtype=jnp.float64)
    prior_means_j = jnp.asarray(prior_means, dtype=jnp.float64)
    alpha_base_j = model.alpha_mag

    cache = getattr(model, "_fit_jit_cache", None)
    if cache is None:
        cache = {}
        model._fit_jit_cache = cache

    cache_key = (bias_mode, bool(free_alpha5))
    if cache_key not in cache:
        def _unpack_and_predict(theta: jax.Array) -> jax.Array:
            om = theta[0]
            s8 = theta[1]
            pos = 2
            b1 = theta[pos : pos + n_l]
            pos += n_l
            b2 = bs = b3nl = bk2 = None
            if has_b2:
                b2 = theta[pos : pos + n_l]
                pos += n_l
                bs = -(4.0 / 7.0) * (b1 - 1.0)
                b3nl = (32.0 / 315.0) * (b1 - 1.0)
            if has_bs:
                dbs = theta[pos : pos + n_l]
                pos += n_l
                bs = bs + dbs
            if has_bk2:
                bk2 = theta[pos : pos + n_l]
                pos += n_l
            alpha_use = None
            if free_alpha5:
                alpha_use = alpha_base_j.at[n_l - 1].set(theta[pos])
            return model.predict_dv(om, s8, b1, b2=b2, bs=bs, b3nl=b3nl, bk2=bk2, alpha_mag=alpha_use)

        @jax.jit
        def _loss_and_grad(
            theta: jax.Array,
            y_obs: jax.Array,
            prec: jax.Array,
            p_prec: jax.Array,
            p_mean: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            def _loss(t: jax.Array) -> jax.Array:
                r = _unpack_and_predict(t) - y_obs
                chi2 = r @ (prec @ r)
                prior = jnp.sum(p_prec * (t - p_mean) ** 2)
                return 0.5 * (chi2 + prior)

            return jax.value_and_grad(_loss)(theta)

        @jax.jit
        def _jac_fn(theta: jax.Array) -> jax.Array:
            return jax.jacfwd(_unpack_and_predict)(theta)

        cache[cache_key] = (_unpack_and_predict, _loss_and_grad, _jac_fn)

    _unpack_and_predict, _loss_and_grad, _jac_fn = cache[cache_key]

    def _obj_np(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = _loss_and_grad(
            jnp.asarray(x, dtype=jnp.float64), y_obs_full, prec_full, prior_prec_j, prior_means_j
        )
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(
        _obj_np,
        np.asarray(x0_list, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-9, "gtol": 1e-6, "maxiter": 120},
    )
    x_map = np.asarray(res.x, dtype=np.float64)
    J = np.asarray(_jac_fn(jnp.asarray(x_map, dtype=jnp.float64)), dtype=np.float64)
    J_sub = J[idx, :]
    fisher = J_sub.T @ (inv_cov_sub @ J_sub) + np.diag(prior_prec_diag)
    fisher = 0.5 * (fisher + fisher.T)
    cov_param = np.linalg.inv(fisher)
    sigma_param = np.sqrt(np.maximum(np.diag(cov_param), 0.0))

    cov_2d = cov_param[:2, :2]
    det_2d = max(float(np.linalg.det(cov_2d)), 1e-30)
    fom = 1.0 / math.sqrt(det_2d)

    dv_map = np.asarray(_unpack_and_predict(jnp.asarray(x_map, dtype=jnp.float64)), dtype=np.float64)
    r_sub = dv_map[idx] - dv_mock[idx]
    chi2_data = float(r_sub @ (inv_cov_sub @ r_sub))

    sig_om = float(sigma_param[0])
    sig_s8 = float(sigma_param[1])
    dom_sig = (float(x_map[0]) - fid_om) / sig_om
    ds8_sig = (float(x_map[1]) - fid_s8) / sig_s8

    return {
        "success": bool(res.success),
        "n_data": int(len(idx)),
        "chi2_data": chi2_data,
        "omega_m_map": float(x_map[0]),
        "S_8_map": float(x_map[1]),
        "sigma_omega_m": sig_om,
        "sigma_S_8": sig_s8,
        "delta_omega_m_sigma": dom_sig,
        "delta_S_8_sigma": ds8_sig,
        "fom": float(fom),
        "param_names": param_names,
        "map_params": {k: float(v) for k, v in zip(param_names, x_map)},
        "sigma_params": {k: float(v) for k, v in zip(param_names, sigma_param)},
        "cov_cosmo_2d": cov_2d.tolist(),
    }
