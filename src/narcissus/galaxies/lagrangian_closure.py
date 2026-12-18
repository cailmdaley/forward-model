"""Field-level Lagrangian bias N-body closure for tomographic 3x2pt analyses.

Uses `narcissus.fields.nbody` Lagrangian operator shells (`1`, `delta`, `delta2`,
`s2`, `nabla2delta`), `narcissus.fields.lensing.born_convergence`, and
`narcissus.cosmology.spectra` to:

1. Paint paired common-random-number (CRN) fixed-amplitude N-body PM lightcones
   with all five scalar Lagrangian bias operators and multi-plane Born lensing
   convergence, projecting them onto arbitrary tomographic lens and source `n(z)`.
2. Synthesize exact scale-dependent effective bias `b_eff(ell)` and galaxy-matter
   cross-correlation `r_cc(ell)` across any Lagrangian bias and magnification
   (`alpha_mag`, where `C_mag = 2 * (alpha_mag - 1) = 5s - 2`) prescription,
   decomposing `|r_cc(ell) - 1|` by quadratic (`b2`), tidal (`bs`), nonlocal
   (`bnabla`), and magnification-x-nonlinear-bias cross-terms.
3. Run fast, pure-JAX autodiff MAP + Fisher/Laplace (and optional NUTS) 2x2pt and
   3x2pt cosmology recovery (`S_8`, `Omega_m`) on CRN-averaged N-body mock data
   vectors to establish pre-unblinding minimum safe scale cuts `R_min` under
   linear vs 1-loop Eulerian bias models.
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
from narcissus.fields import lensing, nbody, sht
from narcissus.galaxies import clustering

__all__ = [
    "SCALAR_OPS",
    "LagrangianBiasParams",
    "UNIONS_FROSTZ_5BIN_ALPHA_MAG",
    "UNIONS_FROSTZ_5BIN_B1_E_FID",
    "UNIONS_FROSTZ_5BIN_SCENARIOS",
    "alpha_mag_to_s",
    "alpha_mag_to_cmag",
    "paint_paired_crn_operator_spectra",
    "synthesize_lagrangian_3x2pt_cls",
    "measure_beff_and_rcc",
    "decompose_rcc_operators",
    "build_3x2pt_scale_mask",
    "ThreeByTwoTheoryModel",
    "build_crn_mock_3x2pt_dv",
    "fit_3x2pt_map_and_laplace",
]

SCALAR_OPS: tuple[str, ...] = ("1", "delta", "delta2", "s2", "nabla2delta")
# Index order in projected lens operator basis: 5 scalar ops + Born kappa_L
BASIS_LABELS: tuple[str, ...] = ("1", "delta", "delta2", "s2", "nabla2delta", "kappa_L")
ARCMIN_TO_RAD = math.pi / (180.0 * 60.0)

# UNIONS 5-bin frostz (L1-L4 opt_4bin_strat_q70 + L5_unwise_bright) metadata
UNIONS_FROSTZ_5BIN_B1_E_FID: tuple[float, ...] = (1.4455, 1.5341, 1.6411, 1.7398, 1.8381)
UNIONS_FROSTZ_5BIN_ALPHA_MAG: tuple[float, ...] = (0.83503, 0.61787, 1.27457, 2.60710, 5.42883)
UNIONS_FROSTZ_5BIN_ALPHA_MAG_SIGMA: tuple[float, ...] = (0.11175, 0.10665, 0.11714, 0.17302, 0.59620)


def alpha_mag_to_s(alpha_mag: np.ndarray | jax.Array | float) -> np.ndarray | jax.Array:
    """Convert UNIONS `alpha_mag` (`C_mag = 2 (alpha_mag - 1)`) to `s = d log10 N / dm` (`5s - 2 = C_mag`)."""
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
    """Per-bin Lagrangian bias parameters in `clustering.hybrid_bias` (`anzu` / `aemulus_heft`) conventions.

    The galaxy overdensity is:
        delta_g = (1 + delta_m) - 1 + b1_L O_delta + (b2_L / 2) O_delta2 + bs_L O_s2 + bnabla_L O_nabla2delta

    On large scales, the corresponding Eulerian 1-loop biases of `spectra.NumberCounts` are:
        b1_E = 1 + b1_L
        b2_E = b2_L + (8 / 21) b1_L
        bs_E = 2 bs_L - (4 / 7) b1_L
        b3nl_E = (32 / 315) b1_L
        bk2_E = -bnabla_L  [Mpc^2]  (since `nabla2delta` is `-k^2 delta_L` in Fourier space)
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
        """Convert to large-scale 1-loop Eulerian biases matching `spectra.NumberCounts`."""
        b1_e = 1.0 + self.b1_L
        b2_e = self.b2_L + (8.0 / 21.0) * self.b1_L
        bs_e = 2.0 * self.bs_L - (4.0 / 7.0) * self.b1_L
        b3nl_e = (32.0 / 315.0) * self.b1_L
        bk2_e = -self.bnabla_L.copy()
        return {
            "b1": b1_e,
            "b2": b2_e,
            "bs": bs_e,
            "b3nl": b3nl_e,
            "bk2": bk2_e,
        }

    def operator_weights(self, c_mag: np.ndarray | None = None) -> np.ndarray:
        """Return `(n_bins, 6)` linear combination weights for `BASIS_LABELS`."""
        w = np.zeros((self.n_bins, 6), dtype=np.float64)
        w[:, 0] = 1.0
        w[:, 1] = self.b1_L
        w[:, 2] = 0.5 * self.b2_L
        w[:, 3] = self.bs_L
        w[:, 4] = self.bnabla_L
        if c_mag is not None:
            w[:, 5] = np.asarray(c_mag, dtype=np.float64)
        return w


# Standard stress scenarios for 5-bin UNIONS frostz (L1-L4 + L5_unwise_bright)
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


def paint_paired_crn_operator_spectra(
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
) -> dict[str, np.ndarray]:
    """Paint paired CRN N-body PM lightcones with all 5 scalar Lagrangian operators and Born lensing.

    Returns CRN-averaged harmonic auto- and cross-spectra of the projected tomographic lens
    operator basis (`("1", "delta", "delta2", "s2", "nabla2delta", "kappa_L")`) and source
    E-mode shear (`gamma_E_src`), along with per-realization spectra for variance estimation.
    """
    if chi_edges_mpc is None:
        chi_edges_mpc = np.linspace(0.0, 4500.0, 26)
    chi_edges = np.asarray(chi_edges_mpc, dtype=np.float64)
    windows = nbody.shell_windows(cosmo, chi_edges)
    n_shells = len(windows)

    # Precompute Born lensing recurrence geometry on shells
    z_eff = jnp.asarray([w.zeff for w in windows], dtype=jnp.float64)
    w_lens = jnp.asarray([lensing.shell_lensing_weight(w.za, w.wa, w.zeff) for w in windows], dtype=jnp.float64)
    d_h = theory.C_KMS / (100.0 * float(cosmo.h))
    chi_dh = theory.comoving_distance(cosmo, z_eff) / d_h
    h_over_h0 = theory.hubble_e(cosmo, z_eff)

    # Tomographic shell projection weights
    w_proj_l = _shell_projection_weights(windows, z_l, nz_l)  # (n_l, S)
    w_proj_s = _shell_projection_weights(windows, z_s, nz_s)  # (n_s, S)
    n_l = nz_l.shape[1]
    n_s = nz_s.shape[1]

    # Linear power spectrum table for nbody.linear_field (in Mpc^-1 and Mpc^3)
    k_tab = jnp.geomspace(1e-4, 20.0, 1024)
    pk0_tab = theory.linear_matter_power(cosmo, k_tab, 0.0)

    # Kappa -> E-mode shear multipole factor: sqrt((l+2)(l+1)l(l-1)) / (l(l+1))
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
    cl_mm_shell_runs = []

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
            # Spherical harmonic transform of each scalar operator shell
            op_alm = {}
            for name in SCALAR_OPS:
                field = basis[name] - (1.0 if name == "1" else 0.0)
                op_alm[name] = np.stack(
                    [np.asarray(sht.map2alm(jnp.asarray(field[s]), lmax, nthreads=nthreads)) for s in range(n_shells)],
                    axis=0,
                )
            del basis, delta_ic

            # Shell matter auto-spectra for PM resolution diagnostics
            cl_mm_s = np.stack([np.asarray(sht.alm2cl(jnp.asarray(op_alm["1"][s]))) for s in range(n_shells)], axis=0)
            cl_mm_shell_runs.append(cl_mm_s)

            # Born convergence in harmonic space (linear across shells!)
            kappa_alm_shells = np.asarray(
                lensing.born_convergence(
                    jnp.asarray(op_alm["1"]), z_eff, w_lens, chi_dh, h_over_h0, float(cosmo.omega_m)
                )
            )

            # Project lens operator basis (n_l, 6, n_alm)
            n_alm = op_alm["1"].shape[1]
            lens_basis_alm = np.zeros((n_l, 6, n_alm), dtype=np.complex128)
            for oi, name in enumerate(SCALAR_OPS):
                lens_basis_alm[:, oi, :] = np.tensordot(w_proj_l, op_alm[name], axes=(1, 0))
            lens_basis_alm[:, 5, :] = np.tensordot(w_proj_l, kappa_alm_shells, axes=(1, 0))

            # Project source shear E-mode alms (n_s, n_alm)
            src_kappa_alm = np.tensordot(w_proj_s, kappa_alm_shells, axes=(1, 0))
            src_gamma_alm = np.stack(
                [np.asarray(sht.almxfl(jnp.asarray(src_kappa_alm[j]), k2g_j)) for j in range(n_s)],
                axis=0,
            )

            # Measure all operator cross-spectra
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

            cl_ll_runs.append(cl_ll)
            cl_ls_runs.append(cl_ls)
            cl_ss_runs.append(cl_ss)

    cl_ll_runs_arr = np.stack(cl_ll_runs, axis=0)
    cl_ls_runs_arr = np.stack(cl_ls_runs, axis=0)
    cl_ss_runs_arr = np.stack(cl_ss_runs, axis=0)
    cl_mm_shell_arr = np.stack(cl_mm_shell_runs, axis=0)

    return {
        "ell": ell,
        "chi_edges_mpc": chi_edges,
        "z_eff_shells": np.asarray(z_eff),
        "w_proj_l": w_proj_l,
        "w_proj_s": w_proj_s,
        "cl_ll_basis": np.mean(cl_ll_runs_arr, axis=0),
        "cl_ls_basis": np.mean(cl_ls_runs_arr, axis=0),
        "cl_ss": np.mean(cl_ss_runs_arr, axis=0),
        "cl_ll_basis_runs": cl_ll_runs_arr,
        "cl_ls_basis_runs": cl_ls_runs_arr,
        "cl_ss_runs": cl_ss_runs_arr,
        "cl_mm_shells": np.mean(cl_mm_shell_arr, axis=0),
    }


def synthesize_lagrangian_3x2pt_cls(
    op_spectra: Mapping[str, np.ndarray],
    bias: LagrangianBiasParams,
    alpha_mag: np.ndarray | None = None,
    *,
    include_magnification: bool = True,
) -> dict[str, np.ndarray]:
    """Combine precomputed operator cross-spectra into exact 3x2pt `C_ell` for any Lagrangian bias."""
    cl_ll_b = np.asarray(op_spectra["cl_ll_basis"], dtype=np.float64)  # (n_l, 6, 6, lmax+1)
    cl_ls_b = np.asarray(op_spectra["cl_ls_basis"], dtype=np.float64)  # (n_l, n_s, 6, lmax+1)
    cl_ss = np.asarray(op_spectra["cl_ss"], dtype=np.float64)  # (n_s, n_s, lmax+1)

    c_mag = alpha_mag_to_cmag(alpha_mag) if (include_magnification and alpha_mag is not None) else np.zeros(bias.n_bins)
    w_int = bias.operator_weights(c_mag=None)  # (n_l, 6), kappa_L weight = 0
    w_obs = bias.operator_weights(c_mag=c_mag)  # (n_l, 6), includes C_mag * kappa_L

    # Intrinsic galaxy-galaxy, galaxy-matter, matter-matter
    cl_gg_int = np.einsum("bi,bj,bijl->bl", w_int, w_int, cl_ll_b)
    cl_gm_int = np.einsum("bi,bil->bl", w_int, cl_ll_b[:, :, 0, :])
    cl_mm = cl_ll_b[:, 0, 0, :].copy()

    # Observed (with magnification) galaxy-galaxy, galaxy-matter, galaxy-shear
    cl_gg_obs = np.einsum("bi,bj,bijl->bl", w_obs, w_obs, cl_ll_b)
    cl_gm_obs = np.einsum("bi,bil->bl", w_obs, cl_ll_b[:, :, 0, :])
    cl_gE_int = np.einsum("bi,bsil->bsl", w_int, cl_ls_b)
    cl_gE_obs = np.einsum("bi,bsil->bsl", w_obs, cl_ls_b)
    cl_mE = cl_ls_b[:, :, 0, :].copy()

    # Magnification x nonlinear-bias cross-term in C_ell^{gg}:
    # 2 C_mag * (C_ell^{g_int, kappa_L} - b1_E * C_ell^{m, kappa_L})
    b1_e = 1.0 + bias.b1_L
    cl_gint_kL = np.einsum("bi,bil->bl", w_int, cl_ll_b[:, :, 5, :])
    cl_m_kL = cl_ll_b[:, 0, 5, :]
    cl_gg_mag_x_nl = 2.0 * c_mag[:, None] * (cl_gint_kL - b1_e[:, None] * cl_m_kL)

    return {
        "ell": np.asarray(op_spectra["ell"], dtype=np.float64),
        "cl_mm": cl_mm,
        "cl_gg_int": cl_gg_int,
        "cl_gm_int": cl_gm_int,
        "cl_gg_obs": cl_gg_obs,
        "cl_gm_obs": cl_gm_obs,
        "cl_gE_int": cl_gE_int,
        "cl_gE_obs": cl_gE_obs,
        "cl_mE": cl_mE,
        "cl_ss": cl_ss,
        "cl_gg_mag_x_nl": cl_gg_mag_x_nl,
    }


def measure_beff_and_rcc(
    cls_dict: Mapping[str, np.ndarray],
    *,
    observed: bool = False,
    ell_edges: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Measure scale-dependent `b_eff(ell) = sqrt(C_gg / C_mm)` and `r_cc(ell) = C_gm / sqrt(C_gg C_mm)`."""
    ell = np.asarray(cls_dict["ell"], dtype=np.float64)
    cl_mm = np.asarray(cls_dict["cl_mm"], dtype=np.float64)
    cl_gg = np.asarray(cls_dict["cl_gg_obs" if observed else "cl_gg_int"], dtype=np.float64)
    cl_gm = np.asarray(cls_dict["cl_gm_obs" if observed else "cl_gm_int"], dtype=np.float64)

    if ell_edges is None:
        ell_edges = np.unique(np.round(np.geomspace(10.0, ell[-1], 24)).astype(int))

    n_l = cl_mm.shape[0]
    n_b = len(ell_edges) - 1
    ell_mid = np.zeros(n_b, dtype=np.float64)
    b_eff = np.zeros((n_l, n_b), dtype=np.float64)
    r_cc = np.zeros((n_l, n_b), dtype=np.float64)
    w_mode = 2.0 * ell + 1.0

    for j in range(n_b):
        sel = (ell >= ell_edges[j]) & (ell < ell_edges[j + 1])
        w = w_mode[sel]
        ell_mid[j] = float(np.sum(w * ell[sel]) / np.sum(w))
        for i in range(n_l):
            c_mm = float(np.sum(w * cl_mm[i, sel]) / np.sum(w))
            c_gg = float(np.sum(w * cl_gg[i, sel]) / np.sum(w))
            c_gm = float(np.sum(w * cl_gm[i, sel]) / np.sum(w))
            b_eff[i, j] = np.sqrt(max(c_gg, 1e-30) / max(c_mm, 1e-30))
            r_cc[i, j] = c_gm / np.sqrt(max(c_gg * c_mm, 1e-60))

    return {"ell_mid": ell_mid, "ell_edges": ell_edges, "b_eff": b_eff, "r_cc": r_cc}


def decompose_rcc_operators(
    op_spectra: Mapping[str, np.ndarray],
    bias: LagrangianBiasParams,
    alpha_mag: np.ndarray,
    *,
    ell_edges: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Decompose `b_eff(ell)` and `r_cc(ell)` by turning on Lagrangian operators incrementally."""
    z0 = np.zeros(bias.n_bins)
    configs = {
        "b1_only": (LagrangianBiasParams(bias.b1_L, z0, z0, z0), False),
        "b1_b2": (LagrangianBiasParams(bias.b1_L, bias.b2_L, z0, z0), False),
        "b1_b2_bs": (LagrangianBiasParams(bias.b1_L, bias.b2_L, bias.bs_L, z0), False),
        "full_intrinsic": (bias, False),
        "full_with_mag": (bias, True),
    }
    out = {}
    for name, (b_cfg, use_mag) in configs.items():
        cls = synthesize_lagrangian_3x2pt_cls(op_spectra, b_cfg, alpha_mag, include_magnification=use_mag)
        out[name] = measure_beff_and_rcc(cls, observed=use_mag, ell_edges=ell_edges)
    return out


# ---------------------------------------------------------------------------
# 2x2pt & 3x2pt theory model, scale cuts, and MAP / Laplace closure
# ---------------------------------------------------------------------------


def build_3x2pt_scale_mask(
    theta_arcmin: np.ndarray,
    chi_lens_mpch: np.ndarray,
    *,
    r_min_gg_mpch: float = 8.0,
    r_min_gk_mpch: float = 6.0,
    theta_max_lens_arcmin: float = 100.0,
    xi_plus_min_arcmin: float = 2.5,
    xi_minus_min_arcmin: float = 12.0,
    xi_max_arcmin: float = 250.0,
    n_source: int = 4,
    include_cosmic_shear: bool = True,
) -> dict[str, np.ndarray]:
    """Build boolean scale-cut masks for `(xi_p, xi_m, gt, w)` matching UNIONS 3x2pt conventions."""
    th = np.asarray(theta_arcmin, dtype=np.float64)
    n_l = len(chi_lens_mpch)
    n_cs_pairs = n_source * (n_source + 1) // 2

    mask_xip = np.zeros((n_cs_pairs, len(th)), dtype=bool)
    mask_xim = np.zeros((n_cs_pairs, len(th)), dtype=bool)
    if include_cosmic_shear:
        mask_xip[:] = (th >= xi_plus_min_arcmin) & (th <= xi_max_arcmin)
        mask_xim[:] = (th >= xi_minus_min_arcmin) & (th <= xi_max_arcmin)

    mask_gt = np.zeros((n_l, n_source, len(th)), dtype=bool)
    mask_w = np.zeros((n_l, len(th)), dtype=bool)
    for k in range(n_l):
        th_min_w = (r_min_gg_mpch / float(chi_lens_mpch[k])) / ARCMIN_TO_RAD
        th_min_gt = (r_min_gk_mpch / float(chi_lens_mpch[k])) / ARCMIN_TO_RAD
        mask_w[k] = (th >= th_min_w) & (th <= theta_max_lens_arcmin)
        mask_gt[k, :] = (th >= th_min_gt) & (th <= theta_max_lens_arcmin)

    flat = np.concatenate([mask_xip.ravel(), mask_xim.ravel(), mask_gt.ravel(), mask_w.ravel()])
    return {"xi_p": mask_xip, "xi_m": mask_xim, "gt": mask_gt, "w": mask_w, "flat": flat}


def _cs_pair_indices(n_source: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n_source) for j in range(i, n_source)]


class ThreeByTwoTheoryModel:
    """Fast, differentiable pure-JAX 3x2pt theory model built on `narcissus.cosmology.spectra`."""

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
        n_ell_grid: int = 64,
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
        # Log-spaced multipole nodes for fast spectra.angular_cls evaluation, interpolated to 0..lmax
        ell_nodes = np.unique(np.round(np.geomspace(2.0, float(self.lmax), n_ell_grid)).astype(np.float64))
        self.ell_nodes = jnp.asarray(ell_nodes, dtype=jnp.float64)
        self.cs_pairs = _cs_pair_indices(self.n_s)

        # Precompute correlation transform matrices (n_theta, lmax + 1)
        edges_t = tuple(float(x) for x in self.theta_edges_deg)
        self._M_w = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "w"))
        self._M_gt = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "gamma_t"))
        self._M_xip = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "xi_plus"))
        self._M_xim = jnp.asarray(spectra._correlation_matrix(edges_t, self.lmax, "xi_minus"))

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
        """Interpolate `(..., n_nodes)` spectra to `(..., lmax + 1)` (zero at ell < 2)."""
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
        """Compute full 3x2pt angular power spectra `C_ell` (`0..lmax`) via `narcissus.cosmology.spectra`."""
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
        # Pure Limber (ell_limber=0) for fast, smooth differentiable evaluation on UNIONS scales
        cl_all = spectra.angular_cls(
            cosmo,
            [tr_l, tr_s],
            np.asarray(self.ell_nodes, dtype=float),
            theory.nonlinear_matter_power,
            pk_lin_fn=theory.linear_matter_power,
            ell_limber=0,
        )
        cl_dense = self._interp_cl(cl_all)  # (n_l + n_s, n_l + n_s, lmax + 1)
        n_l = self.n_l
        cl_gg = jnp.stack([cl_dense[i, i] for i in range(n_l)], axis=0)
        cl_gE = cl_dense[:n_l, n_l:, :]
        cl_EE = cl_dense[n_l:, n_l:, :]
        return {"cl_gg": cl_gg, "cl_gE": cl_gE, "cl_EE": cl_EE}

    def cls_to_dv(self, cl_gg: jax.Array, cl_gE: jax.Array, cl_EE: jax.Array) -> jax.Array:
        """Transform `(cl_gg, cl_gE, cl_EE)` (`0..lmax`) to flattened 900-element real-space DV."""
        w = cl_gg @ self._M_w.T  # (n_l, n_theta)
        gt = cl_gE @ self._M_gt.T  # (n_l, n_s, n_theta)
        cl_pairs = jnp.stack([cl_EE[i, j] for (i, j) in self.cs_pairs], axis=0)  # (10, lmax + 1)
        xi_p = cl_pairs @ self._M_xip.T
        xi_m = cl_pairs @ self._M_xim.T
        return jnp.concatenate([xi_p.ravel(), xi_m.ravel(), gt.ravel(), w.ravel()])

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
        return self.cls_to_dv(cls["cl_gg"], cls["cl_gE"], cls["cl_EE"])


def build_crn_mock_3x2pt_dv(
    model: ThreeByTwoTheoryModel,
    op_spectra: Mapping[str, np.ndarray],
    bias: LagrangianBiasParams,
    alpha_mag: np.ndarray,
    *,
    include_magnification: bool = True,
) -> dict[str, np.ndarray]:
    """Construct the CRN-calibrated N-body Lagrangian-bias 3x2pt mock data vector.

    Applies the exact CRN N-body intrinsic operator transfer ratios
    `R_gg(ell) = C_gg_int^PM / C_mm^PM` and `R_gm(ell) = C_gm_int^PM / C_mm^PM`
    onto the fiducial-cosmology matter-matter, matter-shear, and matter-magnification
    theory spectra, and adds the exact magnification auto (`C_mag^2 C_kLkL`) and
    magnification-shear (`C_mag C_kL_gammaS`) spectra without dividing by small
    foreground `C_mE` terms. This cancels PM force-resolution suppression in `P_mm`
    while preserving 100% of the field-level Lagrangian nonlinear bias (`b2`, `bs`,
    `bnabla`, `r_cc != 1`) and magnification-x-nonlinear-bias cross-terms. In the
    unbiased matter limit (`b1_L = b2_L = bs_L = bnabla_L = 0`), `R_gg == R_gm == 1`
    and the mock matches fiducial theory identically even with steep magnification.
    """
    fid_om = float(model.fid_cosmo.omega_m)
    fid_s8 = float(model.fid_cosmo.sigma_8) * math.sqrt(fid_om / 0.3)

    # Fiducial unbiased matter spectra (b1=1, no magnification)
    cls_th_m = model.predict_cls(
        jnp.asarray(fid_om),
        jnp.asarray(fid_s8),
        jnp.ones(model.n_l),
        alpha_mag=jnp.ones(model.n_l),  # alpha_mag=1 -> C_mag = 0
    )
    cl_mm_th = np.asarray(cls_th_m["cl_gg"])  # (n_l, lmax+1)
    cl_mE_th = np.asarray(cls_th_m["cl_gE"])  # (n_l, n_s, lmax+1)
    cl_EE_th = np.asarray(cls_th_m["cl_EE"])  # (n_s, n_s, lmax+1)

    if include_magnification:
        alpha_j = jnp.asarray(alpha_mag, dtype=jnp.float64)
        cls_mag_only = model.predict_cls(
            jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.zeros(model.n_l), alpha_mag=alpha_j
        )
        cls_m_mag = model.predict_cls(
            jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.ones(model.n_l), alpha_mag=alpha_j
        )
        cl_mag_auto_th = np.asarray(cls_mag_only["cl_gg"])  # C_mag^2 C_kLkL
        cl_mag_shear_th = np.asarray(cls_mag_only["cl_gE"])  # C_mag C_kL_gammaS
        two_cmag_cl_mkL_th = np.asarray(cls_m_mag["cl_gg"]) - cl_mm_th - cl_mag_auto_th
    else:
        cl_mag_auto_th = np.zeros_like(cl_mm_th)
        cl_mag_shear_th = np.zeros_like(cl_mE_th)
        two_cmag_cl_mkL_th = np.zeros_like(cl_mm_th)

    # Synthesize N-body CRN Lagrangian spectra up to lmax_pm
    cls_pm = synthesize_lagrangian_3x2pt_cls(
        op_spectra, bias, alpha_mag, include_magnification=include_magnification
    )
    lmax_pm = len(cls_pm["ell"]) - 1
    lmax_th = model.lmax
    l_use = min(lmax_pm, lmax_th)
    ell_use = np.arange(l_use + 1)

    cl_gg_mock = np.zeros_like(cl_mm_th)
    cl_gE_mock = np.zeros_like(cl_mE_th)

    for i in range(model.n_l):
        den = np.maximum(cls_pm["cl_mm"][i, : l_use + 1], 1e-30)
        r_gg = np.where(ell_use >= 2, cls_pm["cl_gg_int"][i, : l_use + 1] / den, 0.0)
        r_gm = np.where(ell_use >= 2, cls_pm["cl_gm_int"][i, : l_use + 1] / den, 0.0)

        r_gg_full = np.zeros(lmax_th + 1, dtype=np.float64)
        r_gm_full = np.zeros(lmax_th + 1, dtype=np.float64)
        r_gg_full[: l_use + 1] = r_gg
        r_gm_full[: l_use + 1] = r_gm
        if lmax_th > l_use:
            r_gg_full[l_use + 1 :] = float(np.median(r_gg[max(2, l_use - 40) : l_use + 1]))
            r_gm_full[l_use + 1 :] = float(np.median(r_gm[max(2, l_use - 40) : l_use + 1]))

        cl_gg_mock[i] = r_gg_full * cl_mm_th[i] + r_gm_full * two_cmag_cl_mkL_th[i] + cl_mag_auto_th[i]
        cl_gE_mock[i] = r_gm_full[None, :] * cl_mE_th[i] + cl_mag_shear_th[i]

    dv_mock = np.asarray(
        model.cls_to_dv(jnp.asarray(cl_gg_mock), jnp.asarray(cl_gE_mock), jnp.asarray(cl_EE_th))
    )
    return {
        "dv": dv_mock,
        "cl_gg": cl_gg_mock,
        "cl_gE": cl_gE_mock,
        "cl_EE": cl_EE_th,
    }


def fit_3x2pt_map_and_laplace(
    model: ThreeByTwoTheoryModel,
    dv_mock: np.ndarray,
    cov_total: np.ndarray,
    mask_flat: np.ndarray,
    *,
    bias_mode: str = "linear",
    b1_init: np.ndarray | None = None,
    free_alpha5: bool = False,
    alpha5_prior: tuple[float, float] = (5.42883, 0.59620),
    sigma_b2_prior: float = 2.0,
    sigma_bs_prior: float = 1.0,
    sigma_bk2_prior: float = 3.0,
) -> dict[str, object]:
    """Find exact MAP and Laplace/Fisher posterior for `(Omega_m, S_8)` + nuisance biases.

    Supported `bias_mode` values:
    - `"linear"`: free `b1` per bin (5), `b2 = bs = b3nl = bk2 = 0`
    - `"eft_b1_b2_coev"`: free `b1, b2` per bin (10), co-evolution `bs = -4/7 (b1-1)`, `b3nl = 32/315 (b1-1)`
    - `"eft_free_bs"`: free `b1, b2, bs` per bin (15), co-evolution `b3nl`
    - `"eft_free_bnabla"`: free `b1, b2, bk2` per bin (15), co-evolution `bs, b3nl`
    - `"eft_full"`: free `b1, b2, bs, bk2` per bin (20), co-evolution `b3nl`
    """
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
    cov_sub = np.asarray(cov_total[np.ix_(idx, idx)], dtype=np.float64)
    cov_sub = 0.5 * (cov_sub + cov_sub.T)
    L_cov = np.linalg.cholesky(cov_sub)
    inv_cov_sub = np.linalg.solve(L_cov.T, np.linalg.solve(L_cov, np.eye(len(idx))))
    prec_full_np = np.zeros((n_dv, n_dv), dtype=np.float64)
    prec_full_np[np.ix_(idx, idx)] = inv_cov_sub
    prec_full = jnp.asarray(prec_full_np, dtype=jnp.float64)

    # Parameter packing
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
        param_names += [f"dbs_{i+1}" for i in range(n_l)]  # deviation from co-evolution
        x0_list += [0.0] * n_l
        bounds += [(-3.0, 3.0)] * n_l
        prior_prec_diag += [1.0 / (sigma_bs_prior**2)] * n_l
        prior_means += [0.0] * n_l
    if has_bk2:
        param_names += [f"bk2_{i+1}" for i in range(n_l)]
        x0_list += [0.0] * n_l
        bounds += [(-8.0, 8.0)] * n_l
        prior_prec_diag += [1.0 / (sigma_bk2_prior**2)] * n_l
        prior_means += [0.0] * n_l
    if free_alpha5:
        param_names += ["alpha_5"]
        x0_list += [float(alpha5_prior[0])]
        bounds += [(1.0, 10.0)]
        prior_prec_diag += [1.0 / (float(alpha5_prior[1]) ** 2)]
        prior_means += [float(alpha5_prior[0])]

    prior_prec = jnp.asarray(prior_prec_diag, dtype=jnp.float64)
    prior_mu = jnp.asarray(prior_means, dtype=jnp.float64)

    # Cache compiled JAX functions on the model instance keyed by (bias_mode, free_alpha5)
    if not hasattr(model, "_fit_cache"):
        model._fit_cache = {}
    cache_key = (bias_mode, bool(free_alpha5))
    if cache_key not in model._fit_cache:
        def _predict_full(theta: jax.Array) -> jax.Array:
            om, s8 = theta[0], theta[1]
            pos = 2
            b1 = theta[pos : pos + n_l]
            pos += n_l
            b2 = bs = b3nl = bk2 = None
            if has_b2:
                b2 = theta[pos : pos + n_l]
                pos += n_l
                bs_coev, b3nl = spectra.coevolution_bias(b1)
                bs = bs_coev
            if has_bs:
                dbs = theta[pos : pos + n_l]
                pos += n_l
                bs = bs + dbs
            if has_bk2:
                bk2 = theta[pos : pos + n_l]
                pos += n_l
            alpha = None
            if free_alpha5:
                a5 = theta[pos]
                alpha = model.alpha_mag.at[-1].set(a5)
            return model.predict_dv(om, s8, b1, b2=b2, bs=bs, b3nl=b3nl, bk2=bk2, alpha_mag=alpha)

        def _neg_log_post(theta: jax.Array, y_full: jax.Array, p_full: jax.Array, pr_p: jax.Array, pr_m: jax.Array) -> jax.Array:
            pred = _predict_full(theta)
            r = y_full - pred
            chi2 = r @ (p_full @ r)
            prior = jnp.sum(pr_p * (theta - pr_m) ** 2)
            return 0.5 * (chi2 + prior)

        model._fit_cache[cache_key] = (
            jax.jit(_predict_full),
            jax.jit(jax.value_and_grad(_neg_log_post)),
            jax.jit(jax.jacfwd(_predict_full)),
        )

    predict_jit, val_and_grad, jac_fn = model._fit_cache[cache_key]

    def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_and_grad(jnp.asarray(x, dtype=jnp.float64), y_obs_full, prec_full, prior_prec, prior_mu)
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(
        obj,
        np.asarray(x0_list, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 80},
    )
    x_map = np.asarray(res.x, dtype=np.float64)
    pred_map = np.asarray(predict_jit(jnp.asarray(x_map)))
    resid = np.asarray(dv_mock[idx] - pred_map[idx], dtype=np.float64)
    chi2_map = float(resid @ (inv_cov_sub @ resid))

    # Gauss-Newton / Fisher covariance at MAP: F = J^T C^-1 J + P_prior
    J_full = np.asarray(jac_fn(jnp.asarray(x_map)), dtype=np.float64)
    J_map = J_full[idx, :]
    fisher = J_map.T @ inv_cov_sub @ J_map + np.diag(prior_prec_diag)
    fisher = 0.5 * (fisher + fisher.T)
    cov_post = np.linalg.inv(fisher)
    cov_cosmo = cov_post[:2, :2]

    sigma_om = float(np.sqrt(cov_cosmo[0, 0]))
    sigma_s8 = float(np.sqrt(cov_cosmo[1, 1]))
    d_om = float(x_map[0] - fid_om)
    d_s8 = float(x_map[1] - fid_s8)
    det_cosmo = float(np.linalg.det(cov_cosmo))
    fom = float(1.0 / np.sqrt(max(det_cosmo, 1e-30)))

    return {
        "bias_mode": bias_mode,
        "success": bool(res.success),
        "n_data": int(len(idx)),
        "n_params": len(param_names),
        "param_names": param_names,
        "x_map": x_map.tolist(),
        "omega_m_map": float(x_map[0]),
        "S_8_map": float(x_map[1]),
        "d_omega_m": d_om,
        "d_S_8": d_s8,
        "sigma_omega_m": sigma_om,
        "sigma_S_8": sigma_s8,
        "d_omega_m_sigma": d_om / sigma_om,
        "d_S_8_sigma": d_s8 / sigma_s8,
        "chi2_map": chi2_map,
        "fom_s8_om": fom,
        "cov_cosmo": cov_cosmo.tolist(),
    }
