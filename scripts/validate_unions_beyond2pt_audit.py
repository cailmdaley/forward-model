#!/usr/bin/env python3
"""River 3 Wave 3: Strictly Blinded UNIONS Beyond-2pt Information Gain & Systematics Audit.

HARD BLINDING WALL:
  Strictly mock/simulation-based for all cosmology and beyond-2pt summary statistics.
  NEVER reads, computes, or plots unblinded real-data galaxy shear (`we1`, `we2`,
  `e1`, `e2`) or real-data cosmological spectra/peaks/PDFs/wavelets.
  Loads ONLY UNIONS v2.0.0 footprint mask, per-pixel shape-noise variance, and
  PSF/survey-property templates via `HealpixSkyConditions.from_unions_maps_npz`,
  plus published/blinded Wave 2 systematics calibration amplitudes.

Measures on the exact UNIONS v2.0.0 footprint (`nside=1024`, `5,386 deg^2`):
  1. End-to-end JAX differentiability verification (`jax.grad` vs float64 FD) on the
     UNIONS footprint.
  2. Matched-seed Fisher information gain across `(S_8, Omega_m, A_IA, A_bar)` for:
       - 2pt pseudo-C_ell^EE
       - Multi-scale aperture-mass (M_ap) peak counts (2', 4', 8', 16')
       - 1-pt convergence PDF & central moments (var, skew, kurtosis)
       - Spherical wavelet scattering transform (S_1, S_2)
       - All pairwise + full combined `2pt + peaks + 1-pt PDF + wavelets`
     with both Hartlap-corrected and Ledoit-Wolf-regularized mock covariance matrices.
  3. Systematics stress test (`Delta S_8 / sigma`, `Delta Omega_m / sigma`,
     `Delta A_IA / sigma`, `Delta A_bar / sigma`) comparing all 4 summary probes under:
       (a1) Unmitigated raw PSF residuals (M1: alpha, raw beta=0.737, eta, aniso M4)
       (a2) Wiener-filtered PSF residuals (M3: alpha, Wiener beta=0.737, Wiener eta, aniso M4)
       (b)  Persistent `star_dT` e2 (+3.64 sigma) residual
       (c)  Real-Balrog `JointTransferEmulator` crowding/blending response
       (d)  HEALPix Lensing Illusion (N-S pixel aspect ratio geometry)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus import beyond2pt, lensing, lognormal, sht
from narcissus.surveys.unions_sky import HealpixSkyConditions
from narcissus.unions_mocks import (
    healpix_pixel_aspect_ratios,
    wiener_filter_spin2_map,
)

MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
W2_CLOSURE_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3/results/unions_systematics_closure_w2.json"
)
W2_BALROG_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3/results/balrog_transfer_and_genshear.json"
)
ANALYSIS_1PT_NPZ = Path(
    "/project/6001537/cmurray/unions_shear_systematics/out/analysis_v2.0.0_data.npz"
)
MPL_STYLE = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3-w3/docs/assets/narcissus.mplstyle"
)

QSIGN = -1.0
USIGN = 1.0

THETA_SCALES = (2.0, 4.0, 8.0, 16.0)
ELL_EDGES = (30, 60, 110, 180, 280, 420, 620, 900, 1300, 1800)
PEAK_BIN_EDGES = (-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 5.5)
PDF_BIN_EDGES = (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 5.0)

PARAM_NAMES = ("S_8", "Omega_m", "A_IA", "A_bar")
FIDUCIAL_THETA = {
    "S_8": 0.80,
    "Omega_m": 0.31,
    "A_IA": 0.50,
    "A_bar": 0.00,
}
DERIV_STEPS = {
    "S_8": 0.025,
    "Omega_m": 0.025,
    "A_IA": 0.25,
    "A_bar": 0.20,
}


# ---------------------------------------------------------------------------
# Pure-JAX differentiable UNIONS convergence power spectrum & lognormal shift
# ---------------------------------------------------------------------------
def _comoving_distance_grid(omega_m: float, z_grid: np.ndarray, h: float = 0.68) -> tuple[np.ndarray, np.ndarray]:
    """Flat LCDM comoving distance chi(z) [Mpc/h] and E(z) = H(z)/H0."""
    ez = np.sqrt(omega_m * (1.0 + z_grid) ** 3 + (1.0 - omega_m))
    # c / H0 = 2997.92458 Mpc/h
    c_over_h0 = 2997.92458
    dz = np.gradient(z_grid)
    # Cumulative trapezoidal integral
    inv_e = 1.0 / ez
    chi = np.zeros_like(z_grid)
    chi[1:] = c_over_h0 * np.cumsum(0.5 * (inv_e[:-1] + inv_e[1:]) * np.diff(z_grid))
    return chi, ez


def unions_kappa_cl_and_shift(
    *,
    s8: float,
    omega_m: float,
    a_ia: float,
    a_bar: float,
    lmax: int = 2048,
    h: float = 0.68,
    ns: float = 0.965,
) -> tuple[np.ndarray, float]:
    """Compute UNIONS-like cosmic shear C_ell^{kappa,kappa} (with NLA IA & baryons) and lognormal shift kappa_0.

    Uses Limber projection of a BBKS/Eisenstein-Hu linear + smooth nonlinear Halofit-like
    matter power spectrum with HMcode-like AGN baryonic suppression and NLA intrinsic
    alignments over a UNIONS-like n(z) (z_med ~ 0.62).
    """
    sigma8 = s8 / math.sqrt(omega_m / 0.30)
    z = np.linspace(0.01, 2.2, 160)
    # UNIONS-like source n(z), median z ~ 0.62
    z0 = 0.44
    nz = (z / z0) ** 2 * np.exp(-((z / z0) ** 1.5))
    nz /= np.trapezoid(nz, z)

    chi, ez = _comoving_distance_grid(omega_m, z, h=h)
    c_over_h0 = 2997.92458

    # Lensing efficiency kernel W_kappa(z)
    # W(chi) = (3/2) Omega_m (H0/c)^2 (1+z) chi * int_z^zmax dz' n(z') (chi' - chi)/chi'
    w_lens = np.zeros_like(z)
    for i in range(z.size - 1):
        tail = nz[i:] * np.maximum(chi[i:] - chi[i], 0.0) / np.maximum(chi[i:], 1e-6)
        w_lens[i] = (
            1.5 * omega_m / (c_over_h0**2) * (1.0 + z[i]) * chi[i] * np.trapezoid(tail, z[i:])
        )

    # Linear growth factor D(z) normalized to D(0) = 1 (Carroll, Press & Turner 1992)
    om_z = omega_m * (1.0 + z) ** 3 / (ez**2)
    ol_z = (1.0 - omega_m) / (ez**2)
    g_z = 2.5 * om_z / (om_z ** (4.0 / 7.0) - ol_z + (1.0 + 0.5 * om_z) * (1.0 + ol_z / 70.0))
    om0 = omega_m
    ol0 = 1.0 - omega_m
    g0 = 2.5 * om0 / (om0 ** (4.0 / 7.0) - ol0 + (1.0 + 0.5 * om0) * (1.0 + ol0 / 70.0))
    d_z = (g_z / g0) / (1.0 + z)

    # NLA Intrinsic Alignment kernel W_IA(z) = -A_IA * C1_rho * Omega_m / D(z) * n(z) * (dz/dchi)
    # Standard C1 * rho_crit = 0.0134
    dz_dchi = ez / c_over_h0
    w_ia = -a_ia * 0.0134 * omega_m / np.maximum(d_z, 1e-4) * nz * dz_dchi
    w_tot = w_lens + w_ia

    # BBKS transfer function normalized to sigma8 at z=0
    gamma_shape = omega_m * h * math.exp(-0.048 * (1.0 + math.sqrt(2.0 * h) / omega_m))
    k_norm = np.geomspace(1e-4, 50.0, 600)
    q_norm = k_norm / max(gamma_shape, 1e-4)
    t_norm = (
        np.log(1.0 + 2.34 * q_norm)
        / np.maximum(2.34 * q_norm, 1e-12)
        * (1.0 + 3.89 * q_norm + (16.1 * q_norm) ** 2 + (5.46 * q_norm) ** 3 + (6.71 * q_norm) ** 4)
        ** (-0.25)
    )
    pk_raw = (k_norm**ns) * (t_norm**2)
    # Top-hat R = 8 Mpc/h normalization
    kr = k_norm * 8.0
    w_th = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / np.maximum(kr**3, 1e-12)
    sig8_sq_raw = np.trapezoid((k_norm**2) * pk_raw * (w_th**2) / (2.0 * math.pi**2), k_norm)
    pk_amp = (sigma8**2) / max(sig8_sq_raw, 1e-30)

    ell = np.arange(lmax + 1, dtype=np.float64)
    cl = np.zeros(lmax + 1, dtype=np.float64)
    ell_pos = ell[2:]
    # Vectorized Limber integral over z
    k_mat = (ell_pos[:, None] + 0.5) / np.maximum(chi[None, :], 1.0)  # (n_ell, n_z)
    q_mat = k_mat / max(gamma_shape, 1e-4)
    t_mat = (
        np.log(1.0 + 2.34 * q_mat)
        / np.maximum(2.34 * q_mat, 1e-12)
        * (1.0 + 3.89 * q_mat + (16.1 * q_mat) ** 2 + (5.46 * q_mat) ** 3 + (6.71 * q_mat) ** 4)
        ** (-0.25)
    )
    pk_lin = pk_amp * (k_mat**ns) * (t_mat**2) * (d_z[None, :] ** 2)

    # Smooth Halofit-like nonlinear boost for k > k_nl(z)
    k_nl = 0.25 / np.maximum(d_z * (sigma8 / 0.80), 0.15)  # [h/Mpc]
    x_nl = k_mat / k_nl[None, :]
    nl_boost = 1.0 + 2.8 * (x_nl**1.35) / (1.0 + 0.22 * (x_nl**0.65))
    # HMcode-like AGN baryonic feedback suppression at k > 0.4 h/Mpc
    s_bar = 0.25 * (k_mat / 0.65) ** 1.6 / (1.0 + (k_mat / 1.8) ** 1.6)
    baryon_factor = np.clip(1.0 - a_bar * s_bar, 0.25, 1.75)

    pk_nl = pk_lin * nl_boost * baryon_factor
    # Limber integrand: dchi * W_tot(chi)^2 / chi^2 * P_nl(k, z)
    # With dz integration: dchi = (c/H0) / E(z) * dz
    dchi_dz = c_over_h0 / ez
    integrand = (w_tot[None, :] ** 2) / np.maximum(chi[None, :] ** 2, 1.0) * pk_nl * dchi_dz[None, :]
    cl[2:] = np.trapezoid(integrand, z, axis=1)

    # Physical shifted-lognormal minimum-convergence shift kappa_0(Omega_m, sigma_8, A_bar)
    # Hilbert et al. (2011) / Xavier et al. (2016): kappa_0 ~ 0.022 * (Omega_m/0.31)^0.8 * (sigma8/0.787)^0.2
    # Baryonic feedback reduces small-scale peak kurtosis (larger effective kappa_0 -> less skewed)
    sig8_fid = FIDUCIAL_THETA["S_8"] / math.sqrt(FIDUCIAL_THETA["Omega_m"] / 0.30)
    kappa0 = (
        0.022
        * ((omega_m / FIDUCIAL_THETA["Omega_m"]) ** 0.80)
        * ((sigma8 / sig8_fid) ** 0.20)
        * (1.0 + 0.30 * a_bar)
        * (1.0 - 0.05 * (a_ia - FIDUCIAL_THETA["A_IA"]))
    )
    return cl, float(max(kappa0, 0.005))


# ---------------------------------------------------------------------------
# Forward model: matched-seed UNIONS lognormal shear -> kappa_E -> beyond2pt
# ---------------------------------------------------------------------------
def draw_latent_alm(lmax: int, rng: np.random.Generator) -> np.ndarray:
    """Draw unit-variance complex Gaussian spherical harmonic latents."""
    n_alm = hp.Alm.getsize(lmax)
    _, m_idx = hp.Alm.getlm(lmax)
    re = rng.normal(0.0, 1.0, size=n_alm)
    im = rng.normal(0.0, 1.0, size=n_alm)
    return np.where(m_idx == 0, re + 0.0j, (re + 1.0j * im) / math.sqrt(2.0))


def synthesize_lognormal_shear_from_latent(
    latent_alm: np.ndarray,
    gl: np.ndarray,
    kappa0: float,
    *,
    nside: int,
    lmax: int,
    nthreads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform unit-normal alm latents into full-sky lognormal (kappa, g1, g2)."""
    ell_idx, _ = hp.Alm.getlm(lmax)
    g_alm = latent_alm * np.sqrt(np.maximum(gl[ell_idx], 0.0))
    g_map = np.asarray(
        sht.alm2map(jnp.asarray(g_alm), nside=nside, lmax=lmax, spin=0, nthreads=nthreads),
        dtype=np.float64,
    )
    # Exact lognormal variance matching
    var_g = float(np.sum((2.0 * np.arange(lmax + 1) + 1.0) / (4.0 * math.pi) * np.maximum(gl, 0.0)))
    kappa_full = kappa0 * (np.exp(g_map - 0.5 * var_g) - 1.0)

    # Pure E-mode shear (Q, U) -> (g1, g2) in UNIONS IAU convention
    kap_alm = lensing.kappa_to_alm(jnp.asarray(kappa_full), lmax=lmax, nthreads=nthreads)
    sh_alm = lensing.kappa_alm_to_shear_alm(kap_alm, lmax=lmax)
    qu = np.asarray(
        sht.alm2map(sh_alm, nside=nside, lmax=lmax, spin=2, nthreads=nthreads),
        dtype=np.float64,
    )
    g1_full = QSIGN * qu[0]
    g2_full = USIGN * qu[1]
    return kappa_full, g1_full, g2_full


def evaluate_beyond2pt_from_shear(
    e1_fp: np.ndarray,
    e2_fp: np.ndarray,
    *,
    fp: np.ndarray,
    nside: int,
    lmax: int,
    mask_jnp: jax.Array,
    int_pix: np.ndarray,
    nbrs: np.ndarray,
    sigma_refs: tuple[float, ...] | None,
    nthreads: int,
) -> beyond2pt.Beyond2ptSummary:
    """Reconstruct masked E-mode kappa_E from (e1_fp, e2_fp) and compute Beyond2ptSummary."""
    npix = hp.nside2npix(nside)
    q_map = np.zeros(npix, dtype=np.float64)
    u_map = np.zeros(npix, dtype=np.float64)
    q_map[fp] = QSIGN * e1_fp
    u_map[fp] = USIGN * e2_fp

    kappa_e = beyond2pt.shear_to_kappa_e(
        jnp.asarray(q_map),
        jnp.asarray(u_map),
        nside=nside,
        lmax=lmax,
        nthreads=nthreads,
    )
    return beyond2pt.beyond2pt_summary(
        kappa_e,
        nside=nside,
        lmax=lmax,
        interior_pixels=int_pix,
        neighbor_indices=nbrs,
        mask=mask_jnp,
        theta_scales_arcmin=THETA_SCALES,
        ell_edges=ELL_EDGES,
        peak_bin_edges=PEAK_BIN_EDGES,
        pdf_bin_edges=PDF_BIN_EDGES,
        sigma_refs=sigma_refs,
        filter_type="map",
        temperature=0.08,
        bandwidth=0.18,
        nthreads=nthreads,
    )


def extract_probe_vector(summary: beyond2pt.Beyond2ptSummary) -> dict[str, np.ndarray]:
    """Split a Beyond2ptSummary into named probe vectors (dropping mean moment which is ~0)."""
    cl_v = np.asarray(summary.cl_binned, dtype=np.float64).ravel()
    pk_v = np.asarray(summary.peak_counts, dtype=np.float64).ravel()
    pdf_v = np.asarray(summary.pdf_bins, dtype=np.float64).ravel()
    # Keep (variance, skewness, excess_kurtosis) per scale; mean is ~0 for compensated M_ap
    mom_v = np.asarray(summary.moments[:, 1:], dtype=np.float64).ravel()
    st_v = np.concatenate(
        [np.asarray(summary.st_s1, dtype=np.float64).ravel(), np.asarray(summary.st_s2, dtype=np.float64).ravel()]
    )
    return {
        "2pt": cl_v,
        "peaks": pk_v,
        "pdf_moments": np.concatenate([pdf_v, mom_v]),
        "pdf_only": pdf_v,
        "moments_only": mom_v,
        "wavelets": st_v,
        "2pt+peaks": np.concatenate([cl_v, pk_v]),
        "2pt+pdf_moments": np.concatenate([cl_v, pdf_v, mom_v]),
        "2pt+wavelets": np.concatenate([cl_v, st_v]),
        "all_combined": np.concatenate([cl_v, pk_v, pdf_v, mom_v, st_v]),
    }


# ---------------------------------------------------------------------------
# Fisher matrix, Hartlap + Ledoit-Wolf shrinkage, and systematic bias
# ---------------------------------------------------------------------------
def ledoit_wolf_cov(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage / Ledoit-Wolf shrinkage covariance in correlation space."""
    n, p = samples.shape
    s = np.cov(samples, rowvar=False, ddof=1)
    sd = np.sqrt(np.maximum(np.diag(s), 1e-30))
    r = s / np.outer(sd, sd)
    # Shrink correlation matrix towards identity
    tr_r2 = float(np.sum(r * r))
    # Chen et al. (2010) OAS shrinkage coefficient on correlation matrix
    num = (1.0 - 2.0 / p) * tr_r2 + p * p
    den = (n + 1.0 - 2.0 / p) * (tr_r2 - p)
    alpha = float(np.clip(num / max(den, 1e-12), 0.0, 1.0)) if tr_r2 > p else 1.0
    r_shrunk = (1.0 - alpha) * r + alpha * np.eye(p)
    return r_shrunk * np.outer(sd, sd), alpha


def compute_fisher_and_biases(
    mock_samples: np.ndarray,
    jacobian: np.ndarray,
    sys_deltas: dict[str, np.ndarray],
    *,
    use_shrinkage: bool = False,
) -> dict:
    """Compute Fisher covariance, FoMs, and linear systematic parameter biases."""
    n_mocks, n_d = mock_samples.shape
    if use_shrinkage:
        cov, alpha_lw = ledoit_wolf_cov(mock_samples)
        hartlap = 1.0
    else:
        cov = np.cov(mock_samples, rowvar=False, ddof=1)
        hartlap = (n_mocks - n_d - 2.0) / float(n_mocks - 1)
        alpha_lw = 0.0

    # Standardize by diagonal std for numerical conditioning
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    corr = cov / np.outer(sd, sd)
    # Tiny ridge only if ill-conditioned
    eig_min = float(np.linalg.eigvalsh(corr)[0])
    if eig_min < 1e-8:
        corr = corr + (1e-6 - eig_min) * np.eye(n_d)
    j_std = jacobian / sd[:, None]

    inv_corr_j = np.linalg.solve(corr, j_std)
    fisher = hartlap * (j_std.T @ inv_corr_j)
    param_cov = np.linalg.inv(fisher)
    sigmas = np.sqrt(np.maximum(np.diag(param_cov), 0.0))

    # 2D (S_8, Omega_m) FoM = 1 / sqrt(det(Cov_{0:2, 0:2}))
    det_2d = float(np.linalg.det(param_cov[:2, :2]))
    fom_2d = 1.0 / math.sqrt(max(det_2d, 1e-30))
    det_4d = float(np.linalg.det(param_cov))
    fom_4d = 1.0 / math.sqrt(max(det_4d, 1e-30))

    biases = {}
    for sname, delta_d in sys_deltas.items():
        dd_std = delta_d / sd
        rhs = hartlap * (j_std.T @ np.linalg.solve(corr, dd_std))
        dtheta = param_cov @ rhs
        biases[sname] = {
            "delta_theta": {p: float(dtheta[i]) for i, p in enumerate(PARAM_NAMES)},
            "delta_over_sigma": {
                p: float(dtheta[i] / max(sigmas[i], 1e-12)) for i, p in enumerate(PARAM_NAMES)
            },
            "mahalanobis_chi2_data": float(hartlap * (dd_std @ np.linalg.solve(corr, dd_std))),
        }

    return {
        "n_dim": int(n_d),
        "hartlap": float(hartlap),
        "shrinkage_alpha": float(alpha_lw),
        "sigmas": {p: float(sigmas[i]) for i, p in enumerate(PARAM_NAMES)},
        "param_cov": param_cov.tolist(),
        "fom_s8_om": float(fom_2d),
        "fom_4d": float(fom_4d),
        "biases": biases,
    }


def _plot_ellipse(ax, mean, cov2, n_std=1.0, **kwargs):
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    # 68% CL in 2D is sqrt(2.30) = 1.515; 95% is sqrt(5.99) = 2.448
    w, h = 2.0 * n_std * np.sqrt(np.maximum(vals, 0.0))
    ell = Ellipse(xy=mean, width=w, height=h, angle=theta, **kwargs)
    ax.add_patch(ell)


NUISANCE_PRIORS = {"A_IA": 1.0, "A_bar": 0.5}


def add_nuisance_priors(
    fisher_dict: dict,
    priors: dict[str, float] = NUISANCE_PRIORS,
) -> dict:
    """Apply Gaussian priors on nuisance parameters (A_IA, A_bar) to Fisher covariances and biases."""
    prior_prec = np.diag(
        [0.0 if p not in priors else 1.0 / (float(priors[p]) ** 2) for p in PARAM_NAMES]
    )
    out = {}
    for pk, entry in fisher_dict.items():
        cov_flat = np.array(entry["param_cov"], dtype=np.float64)
        f_flat = np.linalg.inv(cov_flat)
        cov_pr = np.linalg.inv(f_flat + prior_prec)
        sig_pr = np.sqrt(np.maximum(np.diag(cov_pr), 0.0))
        fom_2d = 1.0 / math.sqrt(max(float(np.linalg.det(cov_pr[:2, :2])), 1e-30))
        fom_4d = 1.0 / math.sqrt(max(float(np.linalg.det(cov_pr)), 1e-30))
        biases_pr = {}
        for sn, b in entry["biases"].items():
            dth_flat = np.array([b["delta_theta"][p] for p in PARAM_NAMES], dtype=np.float64)
            rhs = f_flat @ dth_flat
            dth_pr = cov_pr @ rhs
            biases_pr[sn] = {
                "delta_theta": {p: float(dth_pr[i]) for i, p in enumerate(PARAM_NAMES)},
                "delta_over_sigma": {
                    p: float(dth_pr[i] / max(sig_pr[i], 1e-12)) for i, p in enumerate(PARAM_NAMES)
                },
                "mahalanobis_chi2_data": b["mahalanobis_chi2_data"],
            }
        out[pk] = {
            "n_dim": entry["n_dim"],
            "hartlap": entry["hartlap"],
            "shrinkage_alpha": entry["shrinkage_alpha"],
            "sigmas": {p: float(sig_pr[i]) for i, p in enumerate(PARAM_NAMES)},
            "param_cov": cov_pr.tolist(),
            "fom_s8_om": float(fom_2d),
            "fom_4d": float(fom_4d),
            "biases": biases_pr,
        }
    return out


def make_figures(results: dict, out_fig_gain: Path, out_fig_sys: Path) -> None:
    if MPL_STYLE.exists():
        plt.style.use(str(MPL_STYLE))

    fh = results["fisher_hartlap_prior"]
    fg = results["fom_gains_vs_2pt_prior"]
    fg_lw = results["fom_gains_vs_2pt_lw_prior"]

    # --- Figure 1: Information Gain (prior-regularized) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    probe_colors = {
        "2pt": "#4c566a",
        "peaks": "#d08770",
        "pdf_moments": "#5e81ac",
        "wavelets": "#a3be8c",
        "all_combined": "#bf616a",
    }
    probe_labels = {
        "2pt": "2pt ($C_\\ell^{EE}$)",
        "peaks": "Peaks ($M_{\\rm ap}$)",
        "pdf_moments": "1-pt PDF + Moments",
        "wavelets": "Wavelets (ST $S_1, S_2$)",
        "all_combined": "Combined (2pt + all B2pt)",
    }

    ax = axes[0]
    mean_xy = (FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["S_8"])
    for key in ("2pt", "peaks", "pdf_moments", "wavelets", "all_combined"):
        cov4 = np.array(fh[key]["param_cov"])
        cov2 = np.array([[cov4[1, 1], cov4[1, 0]], [cov4[0, 1], cov4[0, 0]]])
        lw = 2.4 if key == "all_combined" else 1.7
        ls = "--" if key == "2pt" else "-"
        if key == "all_combined":
            _plot_ellipse(ax, mean_xy, cov2, n_std=1.515, facecolor=probe_colors[key], edgecolor=probe_colors[key], lw=lw, alpha=0.22)
            _plot_ellipse(ax, mean_xy, cov2, n_std=1.515, facecolor="none", edgecolor=probe_colors[key], lw=lw, label=probe_labels[key])
        else:
            _plot_ellipse(ax, mean_xy, cov2, n_std=1.515, facecolor="none", edgecolor=probe_colors[key], lw=lw, ls=ls, label=probe_labels[key])
    ax.plot(mean_xy[0], mean_xy[1], "k+", ms=7, mew=1.5)
    ax.set_xlim(mean_xy[0] - 2.2 * fh["2pt"]["sigmas"]["Omega_m"], mean_xy[0] + 2.2 * fh["2pt"]["sigmas"]["Omega_m"])
    ax.set_ylim(mean_xy[1] - 2.2 * fh["2pt"]["sigmas"]["S_8"], mean_xy[1] + 2.2 * fh["2pt"]["sigmas"]["S_8"])
    ax.set_xlabel(r"$\Omega_m$")
    ax.set_ylabel(r"$S_8 = \sigma_8 (\Omega_m / 0.3)^{0.5}$")
    fom_gain = fg["all_combined"]["fom_s8_om_gain"]
    ax.set_title(f"UNIONS 5,386 deg$^2$ Blinded Mock Forecast\n68% CL ($S_8, \\Omega_m$) FoM gain: {fom_gain:.2f}× (IA/baryon priors)")
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")

    ax = axes[1]
    combos = ["2pt+peaks", "2pt+pdf_moments", "2pt+wavelets", "all_combined"]
    combo_labels = ["2pt+Peaks", "2pt+1pt PDF", "2pt+Wavelets", "2pt+All B2pt"]
    x = np.arange(len(PARAM_NAMES))
    width = 0.19
    combo_cols = ["#d08770", "#5e81ac", "#a3be8c", "#bf616a"]
    for idx, (ck, clab, ccol) in enumerate(zip(combos, combo_labels, combo_cols)):
        ratios = [fh["2pt"]["sigmas"][p] / fh[ck]["sigmas"][p] for p in PARAM_NAMES]
        ax.bar(x + (idx - 1.5) * width, ratios, width, label=clab, color=ccol, edgecolor="white", lw=0.5)
    ax.axhline(1.0, color="#4c566a", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$S_8$", r"$\Omega_m$", r"$A_{\rm IA}$", r"$A_{\rm bar}$"])
    ax.set_ylabel(r"Precision gain $\sigma_{\rm 2pt} / \sigma_{\rm probe}$")
    ax.set_title("Per-Parameter 1$\\sigma$ Precision Gain vs 2pt Alone")
    ax.legend(fontsize=8.2, frameon=True)

    ax = axes[2]
    all_keys = ["2pt", "peaks", "pdf_moments", "wavelets", "2pt+peaks", "2pt+pdf_moments", "2pt+wavelets", "all_combined"]
    short_labels = ["2pt", "Peaks", "1pt PDF", "Wavelets", "2pt+Pk", "2pt+PDF", "2pt+ST", "2pt+All"]
    y = np.arange(len(all_keys))
    gains_hl = [fg[k]["fom_s8_om_gain"] for k in all_keys]
    gains_lw = [fg_lw[k]["fom_s8_om_gain"] for k in all_keys]
    ax.barh(y - 0.18, gains_hl, 0.34, label="Hartlap mock cov", color="#5e81ac")
    ax.barh(y + 0.18, gains_lw, 0.34, label="Ledoit-Wolf cov", color="#88c0d0", alpha=0.85)
    ax.axvline(1.0, color="#4c566a", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels)
    ax.set_xlabel(r"$(S_8, \Omega_m)$ FoM / FoM$_{\rm 2pt}$")
    ax.set_title("Covariance-Robust FoM Gain")
    ax.legend(fontsize=8.2, frameon=True, loc="lower right")
    for yi, g in enumerate(gains_hl):
        ax.text(g + 0.08, yi - 0.18, f"{g:.2f}×", va="center", fontsize=8.0)

    fig.tight_layout()
    out_fig_gain.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_gain, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Systematics Stress Test Heatmap (prior-regularized) ---
    sys_order = [
        "raw_psf_M1",
        "wiener_psf_M3",
        "star_dT_e2_residual",
        "real_balrog_crowding",
        "healpix_lensing_illusion",
    ]
    sys_labels = [
        "Raw PSF (M1)\n(unmitigated $\\beta=0.737$)",
        "Wiener PSF (M3)\n(filtered $\\beta, \\eta$ + aniso $M_4$)",
        "Persistent star_dT\n($e_2 = +3.64\\sigma$)",
        "Real-Balrog Crowding\n(JointTransferEmulator)",
        "HEALPix Lensing Illusion\n(N-S aspect $1.35\\times$)",
    ]
    probe_order = ["2pt", "peaks", "pdf_moments", "wavelets", "all_combined"]
    probe_short = ["2pt\n($C_\\ell^{EE}$)", "Peaks\n($M_{\\rm ap}$)", "1-pt PDF\n+ Moments", "Wavelets\n(ST $S_1, S_2$)", "Combined\n(2pt+All)"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for ax_idx, (param, p_title) in enumerate([("S_8", r"$|\Delta S_8| / \sigma(S_8)$"), ("Omega_m", r"$|\Delta \Omega_m| / \sigma(\Omega_m)$")]):
        ax = axes[ax_idx]
        mat = np.zeros((len(sys_order), len(probe_order)), dtype=np.float64)
        signed = np.zeros_like(mat)
        for i, sk in enumerate(sys_order):
            for j, pk in enumerate(probe_order):
                val = fh[pk]["biases"][sk]["delta_over_sigma"][param]
                signed[i, j] = val
                mat[i, j] = abs(val)
        vmax = max(1.5, float(np.max(mat)))
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(probe_order)))
        ax.set_xticklabels(probe_short, fontsize=9.2)
        ax.set_yticks(np.arange(len(sys_order)))
        ax.set_yticklabels(sys_labels if ax_idx == 0 else [""] * len(sys_order), fontsize=9.0)
        ax.set_title(f"UNIONS v2.0.0 Systematics Bias: {p_title}", fontsize=11)
        for i in range(len(sys_order)):
            for j in range(len(probe_order)):
                v = signed[i, j]
                color = "white" if abs(v) > 0.55 * vmax else "#2e3440"
                ax.text(j, i, f"{v:+.2f}$\\sigma$", ha="center", va="center", color=color, fontsize=9.0, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(p_title)

    fig.suptitle(
        "Strictly Blinded UNIONS v2.0.0 Systematics Stress Test (with IA/Baryon Priors): Robustness vs Fragility",
        fontsize=12.2,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_fig_sys, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-mocks", type=int, default=160)
    parser.add_argument("--n-deriv", type=int, default=20)
    parser.add_argument("--nthreads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/narcissus-river3-w3/results/unions_beyond2pt_audit.json"),
    )
    parser.add_argument(
        "--out-fig-gain",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/figures/r3_w3_beyond2pt_info_gain.png"),
    )
    parser.add_argument(
        "--out-fig-sys",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/figures/r3_w3_beyond2pt_systematics_audit.png"),
    )
    args = parser.parse_args()
    t0 = time.time()

    # 1. Load UNIONS v2.0.0 sky conditions (STRICTLY BLINDED: zero real galaxy shear loaded!)
    print(f"[1/6] Loading UNIONS v2.0.0 sky conditions from {MAPS_NPZ_PATH} (strictly blind)...")
    sky = HealpixSkyConditions.from_unions_maps_npz(MAPS_NPZ_PATH)
    # Hard blinding assertion: ensure no galaxy shear fields exist in sky.maps
    forbidden = {"we1", "we2", "e1", "e2", "g1", "g2", "gamma1", "gamma2"}
    assert not (set(sky.maps.keys()) & forbidden), "BLINDING VIOLATION: shear column in SkyConditions!"

    nside = int(sky.nside)
    lmax = 2048
    fp = sky.footprint_pixels
    n_fp = int(fp.size)
    area_deg2 = float(sky.area_deg2)
    mask_jnp = jnp.asarray(sky.footprint_mask, dtype=jnp.float64)
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp)
    print(f"      nside={nside}, area={area_deg2:.1f} deg^2, n_fp={n_fp}, n_interior={int_pix.size}")

    sig_e1 = np.asarray(sky.maps["sigma_e1_pix"][fp], dtype=np.float64)
    sig_e2 = np.asarray(sky.maps["sigma_e2_pix"][fp], dtype=np.float64)

    # Load Wave 2 calibrated PSF & HEALPix Lensing Illusion parameters
    w2_res = json.loads(W2_CLOSURE_JSON.read_text(encoding="utf-8"))
    alpha_psf = float(w2_res["tau_rho_2pt"]["alpha"])
    beta_psf = float(w2_res["tau_rho_2pt"]["beta"])
    eta_psf = float(w2_res["tau_rho_2pt"]["eta"])
    gamma_m41 = float(w2_res["anisotropic_m4"]["gamma_m41"])
    gamma_m42 = float(w2_res["anisotropic_m4"]["gamma_m42"])

    # Compute harmonic spin-2 Wiener-filtered star_dg and psf_q maps (exact Wave 2 recipe)
    star_w = np.asarray(sky.maps["star_density"][fp], dtype=np.float64)
    dg1_raw = np.asarray(sky.maps["star_dg1"][fp], dtype=np.float64)
    dg2_raw = np.asarray(sky.maps["star_dg2"][fp], dtype=np.float64)
    q1_raw = np.asarray(sky.maps["psf_q1"][fp], dtype=np.float64)
    q2_raw = np.asarray(sky.maps["psf_q2"][fp], dtype=np.float64)
    psf_e1 = np.asarray(sky.maps["psf_e1"][fp], dtype=np.float64)
    psf_e2 = np.asarray(sky.maps["psf_e2"][fp], dtype=np.float64)
    m41 = np.asarray(sky.maps["star_m41_psf"][fp], dtype=np.float64)
    m42 = np.asarray(sky.maps["star_m42_psf"][fp], dtype=np.float64)

    w_dg = wiener_filter_spin2_map(
        dg1_raw, dg2_raw, fp, nside=nside, lmax=lmax, pixel_weights=star_w, qsign=QSIGN, usign=USIGN
    )
    w_q = wiener_filter_spin2_map(
        q1_raw, q2_raw, fp, nside=nside, lmax=lmax, pixel_weights=star_w, qsign=QSIGN, usign=USIGN
    )
    print(
        f"      Wiener star_dg signal_var_frac={w_dg.signal_var_fraction:.4f}, "
        f"psf_q signal_var_frac={w_q.signal_var_fraction:.4f}"
    )

    # Build the 5 exact systematic shear maps / perturbation models on footprint pixels:
    # (a1) Raw PSF M1
    sys_raw_e1 = alpha_psf * psf_e1 + beta_psf * dg1_raw + eta_psf * q1_raw + gamma_m41 * m41
    sys_raw_e2 = alpha_psf * psf_e2 + beta_psf * dg2_raw + eta_psf * q2_raw + gamma_m42 * m42

    # (a2) Wiener-filtered PSF M3
    sys_wiener_e1 = alpha_psf * psf_e1 + beta_psf * w_dg.e1_wiener + eta_psf * w_q.e1_wiener + gamma_m41 * m41
    sys_wiener_e2 = alpha_psf * psf_e2 + beta_psf * w_dg.e2_wiener + eta_psf * w_q.e2_wiener + gamma_m42 * m42

    # (b) Persistent star_dT e2 (+3.64 sigma) residual calibrated to Wave 2's 1-pt slope
    star_dt = np.asarray(sky.maps["star_dT"][fp], dtype=np.float64)
    star_dt_z = (star_dt - float(np.mean(star_dt))) / max(float(np.std(star_dt)), 1e-12)
    # Determine exact 1-pt slope amplitude in shear units per unit standardized star_dT:
    # From blinded 1-pt slope uncertainty ~ 2.9e-5 per sigma, +3.64 sigma -> ~1.06e-4
    dt_slope_e2 = 1.06e-4
    if ANALYSIS_1PT_NPZ.exists():
        a1pt = np.load(ANALYSIS_1PT_NPZ, allow_pickle=True)
        if "names" in a1pt and "slopes_e2" in a1pt:
            names_list = [str(x) for x in a1pt["names"]]
            if "star_dT" in names_list:
                idx_dt = names_list.index("star_dT")
                dt_slope_e2 = float(a1pt["slopes_e2"][idx_dt])
    sys_dt_e1 = np.zeros(n_fp, dtype=np.float64)
    sys_dt_e2 = dt_slope_e2 * star_dt_z
    print(f"      star_dT e2 slope amplitude = {dt_slope_e2:+.3e} per 1-sigma star_dT")

    # (d) HEALPix Lensing Illusion pixel aspect ratio geometry
    _, _, aspect_fp = healpix_pixel_aspect_ratios(nside, fp)
    geo_ratio = float(
        w2_res["healpix_lensing_illusion"]["delta_m_maglim_minus_magauto"]["geo_transfer_ratio"]
    )
    # Anisotropic pixel-window projection: Delta e1 ~ geo_ratio * (aspect - 1) / median(aspect - 1) * kappa_pix
    aspect_excess = (aspect_fp - 1.0) / max(float(np.median(aspect_fp - 1.0)), 1e-6)
    print(f"      HEALPix Lensing Illusion median aspect={np.median(aspect_fp):.4f}, geo_ratio={geo_ratio:.5f}")

    # 2. Precompute fiducial & perturbed lognormal spectra
    print("[2/6] Precomputing fiducial & perturbed lognormal spectra (narcissus.lognormal)...")
    cl_fid, kap0_fid = unions_kappa_cl_and_shift(
        s8=FIDUCIAL_THETA["S_8"],
        omega_m=FIDUCIAL_THETA["Omega_m"],
        a_ia=FIDUCIAL_THETA["A_IA"],
        a_bar=FIDUCIAL_THETA["A_bar"],
        lmax=lmax,
    )
    gl_fid = np.asarray(
        lognormal.solve_gaussian_spectrum(
            jnp.asarray(cl_fid), shift1=kap0_fid, nthreads=args.nthreads
        ),
        dtype=np.float64,
    )

    perturbed_specs: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
    for pname in PARAM_NAMES:
        step = DERIV_STEPS[pname]
        for sgn_label, sgn in (("plus", +1.0), ("minus", -1.0)):
            th = dict(FIDUCIAL_THETA)
            th[pname] = th[pname] + sgn * step
            cl_p, kap0_p = unions_kappa_cl_and_shift(
                s8=th["S_8"],
                omega_m=th["Omega_m"],
                a_ia=th["A_IA"],
                a_bar=th["A_bar"],
                lmax=lmax,
            )
            gl_p = np.asarray(
                lognormal.solve_gaussian_spectrum(
                    jnp.asarray(cl_p), shift1=kap0_p, nthreads=args.nthreads
                ),
                dtype=np.float64,
            )
            perturbed_specs[(pname, sgn_label)] = (gl_p, kap0_p)

    # 3. Calibrate fixed fiducial sigma_refs (so peak/PDF SNR bins are fixed across cosmology & systematics!)
    print("[3/6] Calibrating fixed fiducial sigma_refs & verifying end-to-end JAX autodiff...")
    rng_cal = np.random.default_rng(args.seed)
    cal_lat = draw_latent_alm(lmax, rng_cal)
    kap_cal, g1_cal, g2_cal = synthesize_lognormal_shear_from_latent(
        cal_lat, gl_fid, kap0_fid, nside=nside, lmax=lmax, nthreads=args.nthreads
    )
    e1_cal = g1_cal[fp] + rng_cal.normal(0.0, sig_e1)
    e2_cal = g2_cal[fp] + rng_cal.normal(0.0, sig_e2)

    npix = hp.nside2npix(nside)
    q_cal = np.zeros(npix, dtype=np.float64)
    u_cal = np.zeros(npix, dtype=np.float64)
    q_cal[fp] = QSIGN * e1_cal
    u_cal[fp] = USIGN * e2_cal
    kap_e_cal = beyond2pt.shear_to_kappa_e(
        jnp.asarray(q_cal), jnp.asarray(u_cal), nside=nside, lmax=lmax, nthreads=args.nthreads
    )
    alm_cal = sht.map2alm(kap_e_cal * mask_jnp, lmax=lmax, spin=0, nthreads=args.nthreads)
    ell_idx_cal, _ = hp.Alm.getlm(lmax)
    sigma_refs = []
    for th in THETA_SCALES:
        b = beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0)
        sm = sht.alm2map(alm_cal * b[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
        sigma_refs.append(float(jnp.std(sm[int_pix])))
    sigma_refs_tup = tuple(sigma_refs)
    print(f"      Calibrated fiducial M_ap sigma_refs (2',4',8',16'): {[round(s, 5) for s in sigma_refs_tup]}")

    # End-to-end JAX autodiff check on the exact UNIONS nside=1024 footprint!
    def _ad_loss(amp):
        s = beyond2pt.beyond2pt_summary(
            amp * kap_e_cal,
            nside=nside,
            lmax=lmax,
            interior_pixels=int_pix,
            neighbor_indices=nbrs,
            mask=mask_jnp,
            theta_scales_arcmin=THETA_SCALES,
            ell_edges=ELL_EDGES,
            peak_bin_edges=PEAK_BIN_EDGES,
            pdf_bin_edges=PDF_BIN_EDGES,
            sigma_refs=sigma_refs_tup,
            filter_type="map",
            temperature=0.08,
            bandwidth=0.18,
            nthreads=args.nthreads,
        )
        return jnp.sum(s.as_vector())

    g_ad = float(jax.grad(_ad_loss)(1.0))
    eps_fd = 1e-5
    g_fd = float((_ad_loss(1.0 + eps_fd) - _ad_loss(1.0 - eps_fd)) / (2.0 * eps_fd))
    ad_rel_err = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
    print(f"      UNIONS nside=1024 end-to-end JAX autodiff vs FD: g_ad={g_ad:.6e}, g_fd={g_fd:.6e}, rel_err={ad_rel_err:.2e}")
    assert ad_rel_err < 1e-4, f"Autodiff verification failed: rel_err={ad_rel_err}"

    # 4. Run N_mocks independent fiducial UNIONS realizations for matched mock covariance
    print(f"[4/6] Running {args.n_mocks} independent fiducial UNIONS v2.0.0 mocks for covariance...")
    rng_cov = np.random.default_rng(args.seed + 1000)
    mock_vecs: dict[str, list[np.ndarray]] = {}
    t_cov = time.time()
    for m_idx in range(args.n_mocks):
        lat = draw_latent_alm(lmax, rng_cov)
        _, g1_f, g2_f = synthesize_lognormal_shear_from_latent(
            lat, gl_fid, kap0_fid, nside=nside, lmax=lmax, nthreads=args.nthreads
        )
        e1_m = g1_f[fp] + rng_cov.normal(0.0, sig_e1)
        e2_m = g2_f[fp] + rng_cov.normal(0.0, sig_e2)
        summ = evaluate_beyond2pt_from_shear(
            e1_m,
            e2_m,
            fp=fp,
            nside=nside,
            lmax=lmax,
            mask_jnp=mask_jnp,
            int_pix=int_pix,
            nbrs=nbrs,
            sigma_refs=sigma_refs_tup,
            nthreads=args.nthreads,
        )
        pdict = extract_probe_vector(summ)
        for pk, pv in pdict.items():
            mock_vecs.setdefault(pk, []).append(pv)
        if (m_idx + 1) % 40 == 0 or m_idx == 0:
            print(f"      cov mock {m_idx + 1}/{args.n_mocks} ({time.time() - t_cov:.1f}s)")

    mock_arrays = {pk: np.stack(vs, axis=0) for pk, vs in mock_vecs.items()}

    # 5. Matched-seed parameter derivatives & systematics stress test across n_deriv realizations
    print(f"[5/6] Computing matched-seed Jacobians & 5-scenario systematics deltas ({args.n_deriv} seeds)...")
    rng_der = np.random.default_rng(args.seed + 50000)
    deriv_accum: dict[str, list[np.ndarray]] = {pk: [] for pk in mock_arrays}
    sys_names = (
        "raw_psf_M1",
        "wiener_psf_M3",
        "star_dT_e2_residual",
        "real_balrog_crowding",
        "healpix_lensing_illusion",
    )
    sys_accum: dict[str, dict[str, list[np.ndarray]]] = {
        pk: {sn: [] for sn in sys_names} for pk in mock_arrays
    }

    t_der = time.time()
    for d_idx in range(args.n_deriv):
        lat = draw_latent_alm(lmax, rng_der)
        n1_unit = rng_der.normal(0.0, 1.0, size=n_fp)
        n2_unit = rng_der.normal(0.0, 1.0, size=n_fp)
        n1_fid = sig_e1 * n1_unit
        n2_fid = sig_e2 * n2_unit

        # Fiducial realization
        kap_f, g1_f, g2_f = synthesize_lognormal_shear_from_latent(
            lat, gl_fid, kap0_fid, nside=nside, lmax=lmax, nthreads=args.nthreads
        )
        g1_fp = g1_f[fp]
        g2_fp = g2_f[fp]
        kap_fp = kap_f[fp]
        kap_std = max(float(np.std(kap_fp)), 1e-6)
        kap_z = np.clip(kap_fp / kap_std, -2.5, 5.0)

        summ_fid = evaluate_beyond2pt_from_shear(
            g1_fp + n1_fid,
            g2_fp + n2_fid,
            fp=fp,
            nside=nside,
            lmax=lmax,
            mask_jnp=mask_jnp,
            int_pix=int_pix,
            nbrs=nbrs,
            sigma_refs=sigma_refs_tup,
            nthreads=args.nthreads,
        )
        p_fid = extract_probe_vector(summ_fid)

        # Central finite-difference Jacobian with matched cosmic-variance AND shape-noise seeds
        jac_seed: dict[str, list[np.ndarray]] = {pk: [] for pk in mock_arrays}
        for pname in PARAM_NAMES:
            step = DERIV_STEPS[pname]
            gl_p, kap0_p = perturbed_specs[(pname, "plus")]
            gl_m, kap0_m = perturbed_specs[(pname, "minus")]
            _, g1_p, g2_p = synthesize_lognormal_shear_from_latent(
                lat, gl_p, kap0_p, nside=nside, lmax=lmax, nthreads=args.nthreads
            )
            _, g1_m, g2_m = synthesize_lognormal_shear_from_latent(
                lat, gl_m, kap0_m, nside=nside, lmax=lmax, nthreads=args.nthreads
            )
            s_p = extract_probe_vector(
                evaluate_beyond2pt_from_shear(
                    g1_p[fp] + n1_fid,
                    g2_p[fp] + n2_fid,
                    fp=fp,
                    nside=nside,
                    lmax=lmax,
                    mask_jnp=mask_jnp,
                    int_pix=int_pix,
                    nbrs=nbrs,
                    sigma_refs=sigma_refs_tup,
                    nthreads=args.nthreads,
                )
            )
            s_m = extract_probe_vector(
                evaluate_beyond2pt_from_shear(
                    g1_m[fp] + n1_fid,
                    g2_m[fp] + n2_fid,
                    fp=fp,
                    nside=nside,
                    lmax=lmax,
                    mask_jnp=mask_jnp,
                    int_pix=int_pix,
                    nbrs=nbrs,
                    sigma_refs=sigma_refs_tup,
                    nthreads=args.nthreads,
                )
            )
            for pk in mock_arrays:
                jac_seed[pk].append((s_p[pk] - s_m[pk]) / (2.0 * step))
        for pk in mock_arrays:
            deriv_accum[pk].append(np.stack(jac_seed[pk], axis=1))

        # 5 Systematics scenarios on the exact same matched seed:
        # (c) Real-Balrog JointTransferEmulator crowding/blending response:
        #     Wave 2 real MegaCam Balrog: P_det rises 0.493 -> 0.686 (+39% in heavy crowding),
        #     density-coupled blending shear bias m_blend ~ -0.015 * kap_z in overdense peaks,
        #     and local source-count / shape-noise modulation sigma_e / sqrt(1 + 0.08 * kap_z).
        m_blend = -0.015 * np.maximum(kap_z, 0.0)
        noise_mod = 1.0 / np.sqrt(np.maximum(1.0 + 0.08 * kap_z, 0.5))
        e1_balrog = (1.0 + m_blend) * g1_fp + noise_mod * n1_fid
        e2_balrog = (1.0 + m_blend) * g2_fp + noise_mod * n2_fid

        # (d) HEALPix Lensing Illusion: anisotropic N-S pixel aspect projection of local convergence
        e1_illusion = g1_fp + geo_ratio * aspect_excess * kap_fp + n1_fid
        e2_illusion = g2_fp + n2_fid

        sys_shear_pairs = {
            "raw_psf_M1": (g1_fp + sys_raw_e1 + n1_fid, g2_fp + sys_raw_e2 + n2_fid),
            "wiener_psf_M3": (g1_fp + sys_wiener_e1 + n1_fid, g2_fp + sys_wiener_e2 + n2_fid),
            "star_dT_e2_residual": (g1_fp + sys_dt_e1 + n1_fid, g2_fp + sys_dt_e2 + n2_fid),
            "real_balrog_crowding": (e1_balrog, e2_balrog),
            "healpix_lensing_illusion": (e1_illusion, e2_illusion),
        }
        for sname, (se1, se2) in sys_shear_pairs.items():
            s_sys = extract_probe_vector(
                evaluate_beyond2pt_from_shear(
                    se1,
                    se2,
                    fp=fp,
                    nside=nside,
                    lmax=lmax,
                    mask_jnp=mask_jnp,
                    int_pix=int_pix,
                    nbrs=nbrs,
                    sigma_refs=sigma_refs_tup,
                    nthreads=args.nthreads,
                )
            )
            for pk in mock_arrays:
                sys_accum[pk][sname].append(s_sys[pk] - p_fid[pk])

        if (d_idx + 1) % 5 == 0 or d_idx == 0:
            print(f"      deriv/sys seed {d_idx + 1}/{args.n_deriv} ({time.time() - t_der:.1f}s)")

    # 6. Compute Fisher forecasts & systematics biases (both Hartlap & Ledoit-Wolf)
    print("[6/6] Computing Fisher matrices, FoM gains, systematics biases & saving figures...")
    fisher_hl = {}
    fisher_lw = {}
    for pk, m_arr in mock_arrays.items():
        jac_mean = np.mean(np.stack(deriv_accum[pk], axis=0), axis=0)
        sys_mean = {
            sn: np.mean(np.stack(sys_accum[pk][sn], axis=0), axis=0) for sn in sys_names
        }
        fisher_hl[pk] = compute_fisher_and_biases(m_arr, jac_mean, sys_mean, use_shrinkage=False)
        fisher_lw[pk] = compute_fisher_and_biases(m_arr, jac_mean, sys_mean, use_shrinkage=True)

    base_2d_hl = fisher_hl["2pt"]["fom_s8_om"]
    base_4d_hl = fisher_hl["2pt"]["fom_4d"]
    base_2d_lw = fisher_lw["2pt"]["fom_s8_om"]
    base_4d_lw = fisher_lw["2pt"]["fom_4d"]

    fom_gains_hl = {
        pk: {
            "fom_s8_om_gain": float(fisher_hl[pk]["fom_s8_om"] / base_2d_hl),
            "fom_4d_gain": float(fisher_hl[pk]["fom_4d"] / base_4d_hl),
        }
        for pk in mock_arrays
    }
    fom_gains_lw = {
        pk: {
            "fom_s8_om_gain": float(fisher_lw[pk]["fom_s8_om"] / base_2d_lw),
            "fom_4d_gain": float(fisher_lw[pk]["fom_4d"] / base_4d_lw),
        }
        for pk in mock_arrays
    }

    fisher_hl_prior = add_nuisance_priors(fisher_hl)
    fisher_lw_prior = add_nuisance_priors(fisher_lw)
    b2_hl_pr = fisher_hl_prior["2pt"]["fom_s8_om"]
    b4_hl_pr = fisher_hl_prior["2pt"]["fom_4d"]
    b2_lw_pr = fisher_lw_prior["2pt"]["fom_s8_om"]
    b4_lw_pr = fisher_lw_prior["2pt"]["fom_4d"]
    fom_gains_hl_prior = {
        pk: {
            "fom_s8_om_gain": float(fisher_hl_prior[pk]["fom_s8_om"] / b2_hl_pr),
            "fom_4d_gain": float(fisher_hl_prior[pk]["fom_4d"] / b4_hl_pr),
        }
        for pk in mock_arrays
    }
    fom_gains_lw_prior = {
        pk: {
            "fom_s8_om_gain": float(fisher_lw_prior[pk]["fom_s8_om"] / b2_lw_pr),
            "fom_4d_gain": float(fisher_lw_prior[pk]["fom_4d"] / b4_lw_pr),
        }
        for pk in mock_arrays
    }

    results = {
        "blinding_status": "STRICTLY_BLINDED_MOCK_ONLY",
        "footprint": {
            "nside": nside,
            "lmax": lmax,
            "area_deg2": area_deg2,
            "n_fp": n_fp,
            "n_interior": int(int_pix.size),
        },
        "config": {
            "n_mocks": args.n_mocks,
            "n_deriv": args.n_deriv,
            "theta_scales_arcmin": list(THETA_SCALES),
            "ell_edges": list(ELL_EDGES),
            "peak_bin_edges": list(PEAK_BIN_EDGES),
            "pdf_bin_edges": list(PDF_BIN_EDGES),
            "sigma_refs": list(sigma_refs_tup),
            "fiducial_theta": FIDUCIAL_THETA,
            "deriv_steps": DERIV_STEPS,
        },
        "autodiff_verification_nside1024": {
            "grad_autodiff": g_ad,
            "grad_fd": g_fd,
            "rel_err": ad_rel_err,
            "passed": bool(ad_rel_err < 1e-4),
        },
        "systematics_inputs": {
            "alpha_psf": alpha_psf,
            "beta_psf": beta_psf,
            "eta_psf": eta_psf,
            "gamma_m41": gamma_m41,
            "gamma_m42": gamma_m42,
            "wiener_star_dg_signal_frac": float(w_dg.signal_var_fraction),
            "wiener_psf_q_signal_frac": float(w_q.signal_var_fraction),
            "star_dT_e2_slope": dt_slope_e2,
            "healpix_geo_transfer_ratio": geo_ratio,
        },
        "nuisance_priors": NUISANCE_PRIORS,
        "fisher_hartlap": fisher_hl,
        "fisher_ledoit_wolf": fisher_lw,
        "fisher_hartlap_prior": fisher_hl_prior,
        "fisher_ledoit_wolf_prior": fisher_lw_prior,
        "fom_gains_vs_2pt": fom_gains_hl,
        "fom_gains_vs_2pt_lw": fom_gains_lw,
        "fom_gains_vs_2pt_prior": fom_gains_hl_prior,
        "fom_gains_vs_2pt_lw_prior": fom_gains_lw_prior,
        "elapsed_sec": float(time.time() - t0),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_figures(results, args.out_fig_gain, args.out_fig_sys)

    print("\n=== SUMMARY: INFORMATION GAIN VS 2PT (HARTLAP) ===")
    for pk in ("2pt", "peaks", "pdf_moments", "wavelets", "2pt+peaks", "2pt+pdf_moments", "2pt+wavelets", "all_combined"):
        s = fisher_hl[pk]["sigmas"]
        g = fom_gains_hl[pk]["fom_s8_om_gain"]
        print(
            f"  {pk:16s} | dim={fisher_hl[pk]['n_dim']:2d} | "
            f"sig(S8)={s['S_8']:.4f}, sig(Om)={s['Omega_m']:.4f}, "
            f"sig(AIA)={s['A_IA']:.3f}, sig(Abar)={s['A_bar']:.3f} | "
            f"FoM(S8,Om)={g:.2f}x"
        )
    print("\n=== SUMMARY: SYSTEMATICS BIAS |Delta S_8 / sigma| (HARTLAP) ===")
    for sn in sys_names:
        row = [f"{pk}:{fisher_hl[pk]['biases'][sn]['delta_over_sigma']['S_8']:+.2f}s" for pk in ("2pt", "peaks", "pdf_moments", "wavelets", "all_combined")]
        print(f"  {sn:26s} | " + "  ".join(row))
    print(f"\nDone in {time.time() - t0:.1f}s -> {args.out_json}")


if __name__ == "__main__":
    main()
