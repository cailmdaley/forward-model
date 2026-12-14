#!/usr/bin/env python3
"""River 3 Wave 4: Tomographic narcissus.nbody Beyond-2pt & Self-Calibrating Balrog Crowding.

HARD BLINDING WALL:
  Strictly mock/simulation-based for all cosmology and beyond-2pt summary statistics.
  NEVER reads, computes, or plots unblinded real-data galaxy shear (`we1`, `we2`,
  `e1`, `e2`) or real-data cosmological spectra/peaks/PDFs/wavelets.
  Loads ONLY:
    - UNIONS v2.0.0 footprint mask & per-pixel shape-noise variance via
      `HealpixSkyConditions.from_unions_maps_npz` (asserted free of galaxy shear).
    - Empirical real MegaCam Balrog injection calibration from Wave 2
      (`r3_w2_real_megacam_balrog_18tiles.parquet` and `balrog_transfer_and_genshear.json`).

Execution modes (supports parallel Slurm job arrays):
  - `--mode prep`: calibrate UNIONS mask/noise, 3-bin n(z), 18-tile Balrog priors,
    `narcissus.spectra` theory, `sigma_refs`, `fg_std`, PM shell spectra -> matched
    lognormal `gl_pd`, and end-to-end UNIONS `jax.grad` vs FD check; save `prep.npz`.
  - `--mode shard --shard-id K`: run `n_mocks_shard` independent PM N-body mocks,
    `n_mocks_shard` matched lognormal mocks, and `n_deriv_shard` matched-seed 6-param
    Jacobian & Balrog crowding injections; save `shard_K.npz`.
  - `--mode aggregate --n-shards S`: merge all shards (`240` PM mocks, `240` LN mocks,
    `18` derivative seeds), compute Hartlap & Ledoit-Wolf Fisher forecasts, 3-strategy
    Balrog crowding mitigation audit (exact + nonlinearly misspecified), Balrog
    tile-count scaling `N_tiles*`, JSON output, and 3 publication figures.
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
import pyarrow.parquet as pq
from scipy.special import erf

jax.config.update("jax_enable_x64", True)

from narcissus import beyond2pt, lognormal, nbody, sht, spectra, theory
from narcissus.surveys.unions_sky import HealpixSkyConditions

MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
W2_BALROG_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3/results/balrog_transfer_and_genshear.json"
)
MPL_STYLE = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/docs/assets/narcissus.mplstyle"
)

QSIGN = -1.0
USIGN = 1.0

# 3-bin UNIONS-like tomographic source setup (combined z_med ~ 0.62)
# Compact, full-rank data vector: n_dim(all_tomo_b2pt) = 114 << n_mocks = 240 (hartlap ~ 0.52)
N_BINS = 3
THETA_SCALES = (8.0, 16.0, 32.0)  # well-resolved at nside=512 (pixel ~ 6.87')
ELL_EDGES = (30, 100, 220, 400, 650, 950)  # 5 ell bins x 6 pairs = 30
PEAK_BIN_EDGES = (-0.5, 1.0, 2.5, 5.0)  # 3 SNR bins x 3 scales x 3 tomo bins = 27
PDF_BIN_EDGES = (-2.5, -0.5, 0.5, 2.5)  # 3 PDF bins; we use var+skew (18) + high/low PDF (9) = 27

COSMO_PARAMS = ("S_8", "Omega_m", "A_IA", "A_bar")
ALL_PARAMS = ("S_8", "Omega_m", "A_IA", "A_bar", "c_m", "c_n")

FIDUCIAL_THETA = {
    "S_8": 0.80,
    "Omega_m": 0.31,
    "A_IA": 0.50,
    "A_bar": 0.00,
    "c_m": -0.015,  # calibrated to Wave 2/3 real MegaCam Balrog crowding response
    "c_n": 0.080,  # calibrated to Wave 2/3 real MegaCam Balrog crowding density modulation
}
DERIV_STEPS = {
    "S_8": 0.025,
    "Omega_m": 0.025,
    "A_IA": 0.25,
    "A_bar": 0.20,
    "c_m": 0.0075,
    "c_n": 0.025,
}
ASTRO_PRIORS = {
    "A_IA": 1.0,
    "A_bar": 0.5,
}


def make_unions_tomo_nz(n_z: int = 160) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Build 3 realistic UNIONS tomographic source redshift distributions (combined z_med ~ 0.62)."""
    z = np.linspace(0.02, 1.80, n_z)
    z0 = 0.44
    nz_tot = (z / z0) ** 2 * np.exp(-((z / z0) ** 1.5))
    nz_tot /= np.trapezoid(nz_tot, z)

    cdf = np.cumsum(0.5 * (nz_tot[:-1] + nz_tot[1:]) * np.diff(z))
    cdf = np.concatenate([[0.0], cdf])
    z_cuts = [0.0, float(np.interp(1.0 / 3.0, cdf, z)), float(np.interp(2.0 / 3.0, cdf, z)), 3.0]

    sig_z = 0.05 * (1.0 + z)
    bins = []
    z_means = []
    for b in range(N_BINS):
        lo, hi = z_cuts[b], z_cuts[b + 1]
        p_in = 0.5 * (
            erf((hi - z) / (math.sqrt(2.0) * sig_z)) - erf((lo - z) / (math.sqrt(2.0) * sig_z))
        )
        nz_b = nz_tot * np.maximum(p_in, 0.0)
        nz_b /= np.trapezoid(nz_b, z)
        bins.append(nz_b)
        z_means.append(float(np.trapezoid(z * nz_b, z)))
    return z, np.stack(bins, axis=0), z_means


def calibrate_balrog_crowding_priors_from_18tiles() -> dict:
    """Measure empirical 18-tile real MegaCam Balrog crowding slopes and jackknife uncertainties."""
    t = pq.read_table(BALROG_PARQUET_PATH)
    cols = [
        "tile_id",
        "arm",
        "neighbor_sb",
        "gs_0.4_smooth_1p_e1",
        "gs_0.4_smooth_1m_e1",
        "gs_0.4_smooth_1p_w",
        "gs_0.4_smooth_1m_w",
        "gs_0.4_smooth_1p_Rw11",
        "gs_0.4_smooth_1m_Rw11",
        "gs_0.4_smooth_1p_flags",
        "gs_0.4_smooth_1m_flags",
    ]
    d = {k: np.asarray(t[k]) for k in cols}
    arm_sel = d["arm"] == "real_balrog_uberseg"
    clean_sel = arm_sel & (d["gs_0.4_smooth_1p_flags"] == 0) & (d["gs_0.4_smooth_1m_flags"] == 0)

    nsb = d["neighbor_sb"][clean_sel]
    med_pos = float(np.median(nsb[nsb > 0]))
    c_raw = np.log1p(np.maximum(nsb, 0.0) / med_pos)
    c_z = (c_raw - float(np.mean(c_raw))) / max(float(np.std(c_raw)), 1e-12)

    w = 0.5 * (d["gs_0.4_smooth_1p_w"][clean_sel] + d["gs_0.4_smooth_1m_w"][clean_sel])
    de = 0.5 * (d["gs_0.4_smooth_1p_e1"][clean_sel] - d["gs_0.4_smooth_1m_e1"][clean_sel]) / 0.02
    rw = 0.5 * (d["gs_0.4_smooth_1p_Rw11"][clean_sel] + d["gs_0.4_smooth_1m_Rw11"][clean_sel])
    tiles = d["tile_id"][clean_sel]
    ut = np.unique(tiles)
    n_tiles_ref = int(len(ut))

    def _fit_m_slope(mask_sub: np.ndarray) -> float:
        lo = mask_sub & (c_z <= 0.0)
        hi = mask_sub & (c_z > 0.5)
        m_lo = float(np.sum(w[lo] * de[lo]) / np.sum(rw[lo]) - 1.0)
        m_hi = float(np.sum(w[hi] * de[hi]) / np.sum(rw[hi]) - 1.0)
        dc = float(np.mean(c_z[hi]) - np.mean(c_z[lo]))
        return (m_hi - m_lo) / max(dc, 1e-6)

    slope_m = _fit_m_slope(np.ones(len(c_z), dtype=bool))
    jk_m = np.array([_fit_m_slope(tiles != ti) for ti in ut], dtype=np.float64)
    sigma_cm_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_m - np.mean(jk_m)) ** 2))))

    nsb_all = d["neighbor_sb"][arm_sel]
    det_all = (
        (d["gs_0.4_smooth_1p_flags"][arm_sel] == 0) & (d["gs_0.4_smooth_1m_flags"][arm_sel] == 0)
    ).astype(np.float64)
    tiles_all = d["tile_id"][arm_sel]
    c_all = np.log1p(np.maximum(nsb_all, 0.0) / med_pos)
    c_all_z = (c_all - float(np.mean(c_all))) / max(float(np.std(c_all)), 1e-12)

    def _fit_det_slope(mask_sub: np.ndarray) -> float:
        lo = mask_sub & (c_all_z <= 0.0)
        hi = mask_sub & (c_all_z > 0.5)
        p_lo = float(np.mean(det_all[lo]))
        p_hi = float(np.mean(det_all[hi]))
        dc = float(np.mean(c_all_z[hi]) - np.mean(c_all_z[lo]))
        return (p_hi / max(p_lo, 1e-6) - 1.0) / max(dc, 1e-6)

    slope_det = _fit_det_slope(np.ones(len(c_all_z), dtype=bool))
    jk_d = np.array([_fit_det_slope(tiles_all != ti) for ti in ut], dtype=np.float64)
    sigma_cn_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_d - np.mean(jk_d)) ** 2))))

    w2_balrog = json.loads(W2_BALROG_JSON.read_text(encoding="utf-8"))
    cb = w2_balrog["transfer_emulator_validation"]["crowding_bin_calibration"]
    p_iso = float(cb["isolated"]["det_rate_true"])
    p_mod = float(cb["moderate_blend"]["det_rate_true"])
    p_hvy = float(cb["heavy_blend"]["det_rate_true"])
    nl_frac = ((p_hvy - p_mod) - (p_mod - p_iso)) / max(abs(p_hvy - p_iso), 1e-6)

    return {
        "n_tiles_ref": n_tiles_ref,
        "n_selected_galaxies": int(np.sum(clean_sel)),
        "empirical_dm_dcz": float(slope_m),
        "sigma_cm_18tiles": float(sigma_cm_18),
        "empirical_dln_neff_dcz": float(slope_det),
        "sigma_cn_18tiles": float(sigma_cn_18),
        "w2_pdet_isolated": p_iso,
        "w2_pdet_moderate": p_mod,
        "w2_pdet_heavy": p_hvy,
        "w2_nonlinear_curvature_frac": float(nl_frac),
    }


def make_cosmo(s8: float, omega_m: float, h: float = 0.68, omega_b: float = 0.049, n_s: float = 0.965) -> theory.Cosmology:
    sigma8 = float(s8) / math.sqrt(float(omega_m) / 0.30)
    return theory.Cosmology(
        omega_m=float(omega_m),
        omega_b=float(omega_b),
        h=float(h),
        n_s=float(n_s),
        sigma_8=sigma8,
        A_s=None,
        m_nu=0.0,
    )


def degrade_unions_mask_and_noise(
    sky: HealpixSkyConditions, target_nside: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Degrade UNIONS v2.0.0 nside=1024 mask & shape noise cleanly to target_nside."""
    npix_hi = hp.nside2npix(int(sky.nside))
    npix_lo = hp.nside2npix(int(target_nside))
    ratio = (int(sky.nside) // int(target_nside)) ** 2

    mask_hi_nest = hp.reorder(np.asarray(sky.footprint_mask, dtype=np.float64), r2n=True)
    ivar1_hi = np.zeros(npix_hi, dtype=np.float64)
    ivar2_hi = np.zeros(npix_hi, dtype=np.float64)
    fp_hi = sky.footprint_pixels
    ivar1_hi[fp_hi] = 1.0 / np.maximum(np.asarray(sky.maps["sigma_e1_pix"][fp_hi], dtype=np.float64) ** 2, 1e-12)
    ivar2_hi[fp_hi] = 1.0 / np.maximum(np.asarray(sky.maps["sigma_e2_pix"][fp_hi], dtype=np.float64) ** 2, 1e-12)
    ivar1_hi_nest = hp.reorder(ivar1_hi, r2n=True)
    ivar2_hi_nest = hp.reorder(ivar2_hi, r2n=True)

    frac_lo_nest = mask_hi_nest.reshape(npix_lo, ratio).mean(axis=1)
    ivar1_lo_nest = ivar1_hi_nest.reshape(npix_lo, ratio).sum(axis=1)
    ivar2_lo_nest = ivar2_hi_nest.reshape(npix_lo, ratio).sum(axis=1)

    frac_lo = hp.reorder(frac_lo_nest, n2r=True)
    ivar1_lo = hp.reorder(ivar1_lo_nest, n2r=True)
    ivar2_lo = hp.reorder(ivar2_lo_nest, n2r=True)

    mask_lo = (frac_lo >= 0.5).astype(np.float64)
    fp_lo = np.flatnonzero(mask_lo > 0.5).astype(np.int64)
    sig_e1_bin = np.sqrt(float(N_BINS) / np.maximum(ivar1_lo[fp_lo], 1e-12))
    sig_e2_bin = np.sqrt(float(N_BINS) / np.maximum(ivar2_lo[fp_lo], 1e-12))
    area_deg2 = float(fp_lo.size * hp.nside2pixarea(target_nside, degrees=True))
    return mask_lo, fp_lo, sig_e1_bin, sig_e2_bin, area_deg2


def kappa_to_shear_maps(
    kappa_bins: jax.Array, *, nside: int, lmax: int, nthreads: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Convert tomographic convergence maps `(n_bins, npix)` to spin-2 shear `(g1, g2)`."""
    ell_idx, _ = hp.Alm.getlm(int(lmax))
    ell = np.asarray(ell_idx, dtype=np.float64)
    num = np.where(ell >= 2.0, (ell + 2.0) * (ell - 1.0), 0.0)
    den = np.where(ell >= 2.0, ell * (ell + 1.0), 1.0)
    factor = jnp.asarray(np.where(ell >= 2.0, -np.sqrt(num / den), 0.0), dtype=jnp.float64)
    zeros_b = jnp.zeros(len(ell_idx), dtype=jnp.complex128)

    g1_list = []
    g2_list = []
    for b in range(kappa_bins.shape[0]):
        alm_k = sht.map2alm(kappa_bins[b].astype(jnp.float64), lmax=lmax, spin=0, nthreads=nthreads)
        eb = jnp.stack([alm_k * factor, zeros_b], axis=0)
        qu = sht.alm2map(eb, nside=nside, lmax=lmax, spin=2, nthreads=nthreads)
        g1_list.append(QSIGN * np.asarray(qu[0], dtype=np.float64))
        g2_list.append(USIGN * np.asarray(qu[1], dtype=np.float64))
    return np.stack(g1_list, axis=0), np.stack(g2_list, axis=0)


def shear_fp_to_tomo_summary(
    e1_fp: np.ndarray | jax.Array,
    e2_fp: np.ndarray | jax.Array,
    *,
    fp: np.ndarray,
    nside: int,
    lmax: int,
    mask_jnp: jax.Array,
    int_pix: np.ndarray,
    nbrs: np.ndarray,
    sigma_refs: np.ndarray,
    nthreads: int = 1,
) -> beyond2pt.TomographicBeyond2ptSummary:
    npix = hp.nside2npix(int(nside))
    e1_j = jnp.asarray(e1_fp, dtype=jnp.float64)
    e2_j = jnp.asarray(e2_fp, dtype=jnp.float64)
    fp_j = jnp.asarray(fp, dtype=jnp.int32)
    kap_list = []
    for b in range(e1_j.shape[0]):
        q_map = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * e1_j[b])
        u_map = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * e2_j[b])
        kap_list.append(
            beyond2pt.shear_to_kappa_e(q_map, u_map, nside=nside, lmax=lmax, nthreads=nthreads)
        )
    kap_maps = jnp.stack(kap_list, axis=0)
    return beyond2pt.tomographic_beyond2pt_summary(
        kap_maps,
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


def extract_tomo_probe_vectors(s: beyond2pt.TomographicBeyond2ptSummary) -> dict[str, np.ndarray]:
    """Split a `TomographicBeyond2ptSummary` into compact, full-rank probe combinations."""
    cl = np.asarray(s.cl_binned, dtype=np.float64)  # (6, 5) -> 30
    pk = np.asarray(s.peak_counts, dtype=np.float64)  # (3, 3, 3) -> 27
    pdf = np.asarray(s.pdf_bins, dtype=np.float64)  # (3, 3, 3) -> use high tail pdf[:,:,2] (9)
    mom = np.asarray(s.moments, dtype=np.float64)  # (3, 3, 4) -> use var & skew mom[:,:,1:3] (18)
    s1 = np.asarray(s.st_s1, dtype=np.float64)  # (3, 3) -> 9
    s2 = np.asarray(s.st_s2, dtype=np.float64)  # (3, 3) -> 9
    cmom = np.asarray(s.cross_moments, dtype=np.float64)  # (3, 3, 2) -> sym cross-skew at 8',16' (6)
    cst = np.asarray(s.cross_st_s1, dtype=np.float64)  # (3, 3) -> cross-ST at 8',16' (6)

    v_2pt = cl.ravel()  # 30
    v_2pt_auto = cl[[0, 3, 5]].ravel()  # 15
    v_peaks = pk.ravel()  # 27
    v_pdf = np.concatenate([mom[:, :, 1:3].ravel(), pdf[:, :, 2].ravel()])  # 27
    v_st = np.concatenate([s1.ravel(), s2.ravel()])  # 18
    sym_cmom = 0.5 * (cmom[:, :2, 0] + cmom[:, :2, 1])  # (3, 2) -> 6
    v_cross_b2pt = np.concatenate([sym_cmom.ravel(), cst[:, :2].ravel()])  # 12

    # Scale-cut / coarse-wavelet-only mitigation: drop finest 8' scale (index 0)
    v_coarse_st = np.concatenate([s1[:, 1:].ravel(), s2[:, 2:].ravel(), cst[:, 1:].ravel()])  # 15

    return {
        "2pt_auto_only": v_2pt_auto,
        "2pt": v_2pt,
        "peaks": v_peaks,
        "pdf_moments": v_pdf,
        "wavelets": v_st,
        "2pt+peaks": np.concatenate([v_2pt, v_peaks]),
        "2pt+pdf_moments": np.concatenate([v_2pt, v_pdf]),
        "2pt+wavelets": np.concatenate([v_2pt, v_st]),
        "2pt+coarse_wavelets": np.concatenate([v_2pt, v_coarse_st]),
        "2pt+auto_b2pt": np.concatenate([v_2pt, v_peaks, v_pdf, v_st]),  # 102
        "all_tomo_b2pt": np.concatenate([v_2pt, v_peaks, v_pdf, v_st, v_cross_b2pt]),  # 114
    }


def ledoit_wolf_corr(r: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """Scale-invariant OAS Ledoit-Wolf shrinkage of a correlation matrix toward I."""
    p = r.shape[0]
    tr_r2 = float(np.sum(r**2))
    tr_r_sq = float(np.trace(r) ** 2)
    num = (1.0 - 2.0 / p) * tr_r2 + tr_r_sq
    den = (n + 1.0 - 2.0 / p) * (tr_r2 - tr_r_sq / p)
    rho = float(np.clip(num / max(den, 1e-30), 0.0, 1.0))
    return (1.0 - rho) * r + rho * np.eye(p), rho


def invert_mock_cov(mock_samples: np.ndarray, *, use_shrinkage: bool = False) -> tuple[np.ndarray, float]:
    """Scale-invariant precision matrix via correlation-space inversion (D^-1 R^-1 D^-1).

    Inverting in correlation space prevents pinv from falsely truncating low-variance
    2pt C_ell modes (~1e-18) when concatenated with high-variance peak counts (~1e4).
    """
    n_mocks, n_dim = mock_samples.shape
    std = np.maximum(np.std(mock_samples, axis=0, ddof=1), 1e-30)
    z = (mock_samples - np.mean(mock_samples, axis=0, keepdims=True)) / std
    r = (z.T @ z) / (n_mocks - 1)
    if use_shrinkage:
        r_reg, rho = ledoit_wolf_corr(r, n_mocks)
        r_inv = np.linalg.pinv(r_reg, rcond=1e-10)
        prec = (r_inv / std[:, None]) / std[None, :]
        return prec, float(rho)
    hartlap = max((n_mocks - n_dim - 2.0) / (n_mocks - 1.0), 0.05)
    r_inv = hartlap * np.linalg.pinv(r, rcond=1e-10)
    prec = (r_inv / std[:, None]) / std[None, :]
    return prec, float(hartlap)


def fisher_metrics(
    prec: np.ndarray,
    jac: np.ndarray,
    param_names: tuple[str, ...],
    prior_sigmas: dict[str, float] | None = None,
    delta_d_dict: dict[str, np.ndarray] | None = None,
) -> dict:
    f_mat = jac.T @ prec @ jac
    if prior_sigmas:
        for idx, pname in enumerate(param_names):
            if pname in prior_sigmas and np.isfinite(prior_sigmas[pname]) and prior_sigmas[pname] > 0:
                f_mat[idx, idx] += 1.0 / (prior_sigmas[pname] ** 2)
    p_cov = np.linalg.inv(f_mat)
    sigmas = {p: float(np.sqrt(max(p_cov[i, i], 0.0))) for i, p in enumerate(param_names)}
    cov_s8_om = p_cov[:2, :2]
    det_2d = max(float(np.linalg.det(cov_s8_om)), 1e-30)
    fom_s8_om = float(1.0 / math.sqrt(det_2d))
    corr = p_cov / np.outer(np.sqrt(np.diag(p_cov)), np.sqrt(np.diag(p_cov)))

    biases = {}
    if delta_d_dict:
        for sname, dd in delta_d_dict.items():
            dtheta = p_cov @ (jac.T @ (prec @ dd))
            biases[sname] = {
                "delta": {p: float(dtheta[i]) for i, p in enumerate(param_names)},
                "delta_over_sigma": {p: float(dtheta[i] / max(sigmas[p], 1e-12)) for i, p in enumerate(param_names)},
            }

    return {
        "params": list(param_names),
        "sigmas": sigmas,
        "fom_s8_om": fom_s8_om,
        "param_cov": p_cov.tolist(),
        "param_corr": corr.tolist(),
        "biases": biases,
    }


def apply_nonlinear_balrog_crowding_misspecified(
    g1: np.ndarray,
    g2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    delta_fg: np.ndarray,
    fg_std: float,
    c_m: float,
    c_n: float,
    nl_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinearly misspecified real-Balrog crowding injection (no inverse crime!)."""
    x = delta_fg / max(fg_std, 1e-12)
    x_pos = 0.25 * np.log1p(np.exp(np.clip(x / 0.25, -40.0, 40.0)))
    quad_m = 0.20 * nl_frac * (x_pos**2 - x_pos)
    m_blend = c_m * (x_pos + quad_m)

    x_clip = 3.0 * np.tanh(x / 3.0)
    quad_n = 0.20 * nl_frac * (x_clip**2)
    u = c_n * (x_clip + quad_n)
    neff_ratio = 0.5 + 0.5 * np.exp(np.clip(u / 0.5, -10.0, 10.0))
    noise_scale = 1.0 / np.sqrt(neff_ratio)
    return (1.0 + m_blend) * g1 + noise_scale * n1, (1.0 + m_blend) * g2 + noise_scale * n2


def _plot_ellipse(ax, mean_xy, cov2, n_std=1.515, **kwargs):
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2.0 * n_std * np.sqrt(np.maximum(vals, 1e-30))
    ell = Ellipse(xy=mean_xy, width=w, height=h, angle=theta, **kwargs)
    ax.add_patch(ell)
    return ell


def make_figures(results: dict, out_dir: Path) -> dict[str, str]:
    if MPL_STYLE.exists():
        plt.style.use(str(MPL_STYLE))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Figure 1: N-body vs 2LPT vs Lognormal + Tomographic Beyond-2pt FoM
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    cmp = results["model_comparison"]

    ax = axes[0]
    bins_x = np.arange(N_BINS)
    w_bar = 0.25
    sk_pm = [cmp["pm"]["skewness_8arcmin"][b] for b in range(N_BINS)]
    sk_lpt = [cmp["lpt"]["skewness_8arcmin"][b] for b in range(N_BINS)]
    sk_ln = [cmp["lognormal"]["skewness_8arcmin"][b] for b in range(N_BINS)]
    ax.bar(bins_x - w_bar, sk_pm, w_bar, label="nbody PM (N-body)", color="#bf616a")
    ax.bar(bins_x, sk_lpt, w_bar, label="nbody 2LPT", color="#d08770")
    ax.bar(bins_x + w_bar, sk_ln, w_bar, label="Matched Lognormal", color="#5e81ac")
    ax.set_xticks(bins_x)
    ax.set_xticklabels([f"Bin {b}\n($\\bar{{z}}={results['z_means'][b]:.2f}$)" for b in range(N_BINS)])
    ax.set_ylabel(r"Noiseless $\kappa$ Skewness at $\theta_s = 8'$")
    ax.set_title("Gravitational Non-Gaussianity:\nPM N-body vs 2LPT vs Lognormal")
    ax.legend(fontsize=8.2, frameon=True)

    ax = axes[1]
    fh = results["fisher_pm_hl_4p"]
    mean_xy = (FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["S_8"])
    contour_specs = [
        ("2pt", "Tomographic 2pt ($C_\\ell^{ij}$)", "#4c566a", "--", 1.7),
        ("2pt+wavelets", "2pt + Wavelets (ST)", "#a3be8c", "-", 1.7),
        ("2pt+auto_b2pt", "2pt + Auto Beyond-2pt", "#5e81ac", "-", 1.8),
        ("all_tomo_b2pt", "2pt + Auto & Cross-Bin B2pt", "#bf616a", "-", 2.3),
    ]
    for key, lab, col, ls, lw in contour_specs:
        c4 = np.array(fh[key]["param_cov"])
        c2 = np.array([[c4[1, 1], c4[1, 0]], [c4[0, 1], c4[0, 0]]])
        if key == "all_tomo_b2pt":
            _plot_ellipse(ax, mean_xy, c2, facecolor=col, edgecolor=col, lw=lw, alpha=0.20)
            _plot_ellipse(ax, mean_xy, c2, facecolor="none", edgecolor=col, lw=lw, label=lab)
        else:
            _plot_ellipse(ax, mean_xy, c2, facecolor="none", edgecolor=col, lw=lw, ls=ls, label=lab)
    ax.plot(mean_xy[0], mean_xy[1], "k+", ms=7, mew=1.5)
    sig_om = fh["2pt"]["sigmas"]["Omega_m"]
    sig_s8 = fh["2pt"]["sigmas"]["S_8"]
    ax.set_xlim(mean_xy[0] - 2.3 * sig_om, mean_xy[0] + 2.3 * sig_om)
    ax.set_ylim(mean_xy[1] - 2.3 * sig_s8, mean_xy[1] + 2.3 * sig_s8)
    ax.set_xlabel(r"$\Omega_m$")
    ax.set_ylabel(r"$S_8 = \sigma_8 (\Omega_m / 0.3)^{0.5}$")
    g_pm = results["fom_gains_pm_hl_4p"]["all_tomo_b2pt"]
    ax.set_title(f"Tomographic nbody PM UNIONS Forecast\n68% CL FoM gain: {g_pm:.2f}× (Hartlap) over Tomo 2pt")
    ax.legend(fontsize=8.0, frameon=True, loc="upper right")

    ax = axes[2]
    keys_bar = ["2pt", "2pt+peaks", "2pt+pdf_moments", "2pt+wavelets", "2pt+auto_b2pt", "all_tomo_b2pt"]
    labs_bar = ["Tomo 2pt", "2pt+Peaks", "2pt+1pt PDF", "2pt+Wavelets", "2pt+Auto B2pt", "2pt+All+Cross"]
    y = np.arange(len(keys_bar))
    g_pm_hl = [results["fom_gains_pm_hl_4p"][k] for k in keys_bar]
    g_pm_lw = [results["fom_gains_pm_lw_4p"][k] for k in keys_bar]
    g_ln_hl = [results["fom_gains_ln_hl_4p"][k] for k in keys_bar]
    ax.barh(y - 0.25, g_pm_hl, 0.23, label="nbody PM (Hartlap)", color="#bf616a")
    ax.barh(y, g_pm_lw, 0.23, label="nbody PM (Ledoit-Wolf)", color="#d08770")
    ax.barh(y + 0.25, g_ln_hl, 0.23, label="Lognormal (Hartlap)", color="#5e81ac", alpha=0.85)
    ax.axvline(1.0, color="#4c566a", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labs_bar)
    ax.set_xlabel(r"$(S_8, \Omega_m)$ FoM / FoM$_{\rm tomo\,2pt}$")
    ax.set_title("PM N-body vs Lognormal FoM Gain")
    ax.legend(fontsize=7.8, frameon=True, loc="lower right")
    for yi, gv in enumerate(g_pm_hl):
        ax.text(gv + 0.05, yi - 0.25, f"{gv:.2f}×", va="center", fontsize=7.8)

    fig.tight_layout()
    p1 = out_dir / "r3_w4_nbody_tomo_beyond2pt_fom.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["nbody_fom"] = str(p1)

    # Figure 2: Balrog Crowding Mitigation Comparison (3 Strategies)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    mit = results["crowding_mitigation"]
    strat_order = [
        ("unmitigated", "Unmitigated\n(2pt+All B2pt)"),
        ("wavelet_scale_cut", "Scale-Cut\n(Coarse ST)"),
        ("fwd_model_selfcal", "Fwd-Model\n(Self-Cal)"),
        ("fwd_model_18tiles", "Fwd-Model\n(18 Tiles)"),
        ("fwd_model_100tiles", "Fwd-Model\n(100 Tiles)"),
    ]
    x_s = np.arange(len(strat_order))
    w_s = 0.34

    ax = axes[0]
    b_s8_ex = [abs(mit[k]["bias_exact"]["S_8"]) for k, _ in strat_order]
    b_s8_nl = [abs(mit[k]["bias_nonlinear"]["S_8"]) for k, _ in strat_order]
    ax.bar(x_s - w_s / 2, b_s8_ex, w_s, label="2-param Balrog injection", color="#5e81ac")
    ax.bar(x_s + w_s / 2, b_s8_nl, w_s, label="Nonlinear misspecified injection", color="#bf616a")
    ax.axhline(0.3, color="#2e3440", ls="--", lw=1.1, label=r"0.3$\sigma$ unbiased threshold")
    ax.set_xticks(x_s)
    ax.set_xticklabels([lab for _, lab in strat_order], fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel(r"Residual $|\Delta S_8| / \sigma(S_8)$")
    ax.set_title(r"$S_8$ Bias Across Mitigation Strategies")
    ax.legend(fontsize=7.8, frameon=True)
    for xi, vn in enumerate(b_s8_nl):
        ax.text(xi + w_s / 2, vn + 0.03, f"{vn:.2f}$\\sigma$", ha="center", va="bottom", fontsize=7.5)

    ax = axes[1]
    b_om_ex = [abs(mit[k]["bias_exact"]["Omega_m"]) for k, _ in strat_order]
    b_om_nl = [abs(mit[k]["bias_nonlinear"]["Omega_m"]) for k, _ in strat_order]
    ax.bar(x_s - w_s / 2, b_om_ex, w_s, label="2-param Balrog injection", color="#5e81ac")
    ax.bar(x_s + w_s / 2, b_om_nl, w_s, label="Nonlinear misspecified injection", color="#bf616a")
    ax.axhline(0.3, color="#2e3440", ls="--", lw=1.1, label=r"0.3$\sigma$ unbiased threshold")
    ax.set_xticks(x_s)
    ax.set_xticklabels([lab for _, lab in strat_order], fontsize=8.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel(r"Residual $|\Delta \Omega_m| / \sigma(\Omega_m)$")
    ax.set_title(r"$\Omega_m$ Bias Across Mitigation Strategies")
    ax.legend(fontsize=7.8, frameon=True)
    for xi, vn in enumerate(b_om_nl):
        ax.text(xi + w_s / 2, vn + 0.03, f"{vn:.2f}$\\sigma$", ha="center", va="bottom", fontsize=7.5)

    ax = axes[2]
    foms = [mit[k]["fom_gain_vs_2pt"] for k, _ in strat_order]
    cols = ["#b48ead", "#a3be8c", "#ebcb8b", "#88c0d0", "#5e81ac"]
    ax.bar(x_s, foms, 0.55, color=cols, edgecolor="#2e3440", lw=0.7)
    ax.axhline(1.0, color="#4c566a", ls="--", lw=1.0, label="Tomographic 2pt baseline (1.0×)")
    ax.set_xticks(x_s)
    ax.set_xticklabels([lab for _, lab in strat_order], fontsize=8.0)
    ax.set_ylabel(r"Retained $(S_8, \Omega_m)$ FoM / FoM$_{\rm tomo\,2pt}$")
    ax.set_title("Retained Cosmological FoM Gain")
    for xi, fv in enumerate(foms):
        ax.text(xi, fv + 0.04, f"{fv:.2f}×", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, loc="lower right")

    fig.suptitle(
        f"Strictly Blinded nbody PM Balrog Crowding Mitigation Audit (UNIONS {results['config']['area_deg2']:,.0f} deg$^2$, 3-Bin Tomography)",
        fontsize=12.0,
        y=1.02,
    )
    fig.tight_layout()
    p2 = out_dir / "r3_w4_balrog_crowding_mitigation.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["crowding_mitigation"] = str(p2)

    # Figure 3: Balrog Tile-Count Requirement & Parameter Correlation Matrix
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    ts = results["balrog_tile_scaling"]
    n_grid = np.array([row["n_tiles"] for row in ts["curve"]], dtype=np.float64)
    fom_ret = np.array([row["fom_retention_pct"] for row in ts["curve"]], dtype=np.float64)
    s8_inf = np.array([row["sigma_s8_inflation_pct"] for row in ts["curve"]], dtype=np.float64)

    ax = axes[0]
    ax.plot(n_grid, fom_ret, "o-", color="#5e81ac", lw=2.2, ms=6, label="FoM$(S_8, \\Omega_m)$ retention (% of perfect cal)")
    ax.axhline(95.0, color="#bf616a", ls="--", lw=1.2, label="95% retention (sub-dominant threshold)")
    ax.axvline(18, color="#d08770", ls=":", lw=1.5, label="Wave 2 real MegaCam Balrog (18 tiles)")
    ax.axvline(100, color="#a3be8c", ls="-.", lw=1.5, label="100-tile campaign target")
    ax.set_xscale("log")
    ax.set_xlabel(r"Number of Real MegaCam Balrog Calibration Tiles $N_{\rm tiles}$")
    ax.set_ylabel("Retained $(S_8, \\Omega_m)$ FoM (%)")
    ax.set_title(
        f"Balrog Calibration Scaling: $N_{{\\rm tiles}}^* \\approx {ts['n_tiles_for_95pct_fom']}$ tiles for $\\geq 95\\%$ FoM"
    )
    ax.set_ylim(min(70.0, float(np.min(fom_ret)) - 5.0), 102.0)
    ax.legend(fontsize=8.0, frameon=True, loc="center right")
    ax2 = ax.twinx()
    ax2.plot(n_grid, s8_inf, "s--", color="#bf616a", alpha=0.8, lw=1.5, ms=5, label=r"$\sigma(S_8)$ inflation (%)")
    ax2.set_ylabel(r"$\sigma(S_8)$ inflation vs perfect Balrog (%)", color="#bf616a")
    ax2.tick_params(axis="y", labelcolor="#bf616a")

    ax = axes[1]
    corr = np.array(results["crowding_mitigation"]["fwd_model_18tiles"]["param_corr"], dtype=np.float64)
    plabs = [r"$S_8$", r"$\Omega_m$", r"$A_{\rm IA}$", r"$A_{\rm bar}$", r"$c_m$", r"$c_n$"]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(plabs)))
    ax.set_yticks(np.arange(len(plabs)))
    ax.set_xticklabels(plabs, fontsize=9.5)
    ax.set_yticklabels(plabs, fontsize=9.5)
    for i in range(len(plabs)):
        for j in range(len(plabs)):
            v = corr[i, j]
            c = "white" if abs(v) > 0.55 else "#2e3440"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color=c, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Posterior correlation $r_{ij}$")
    ax.set_title("Joint 6-Parameter Posterior Correlation\n(Tomographic 2pt+All B2pt + 18-Tile Balrog Prior)")

    fig.tight_layout()
    p3 = out_dir / "r3_w4_balrog_tile_scaling.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["tile_scaling"] = str(p3)
    return paths


def run_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)
    chi_edges = np.linspace(100.0, 3700.0, n_shells + 1)

    print(f"[PREP 1/4] Loading UNIONS v2.0.0 mask & noise (strictly blind) -> nside={nside}, lmax={lmax}...")
    sky = HealpixSkyConditions.from_unions_maps_npz(MAPS_NPZ_PATH)
    forbidden = {"we1", "we2", "e1", "e2", "g1", "g2", "gamma1", "gamma2"}
    assert not (set(sky.maps.keys()) & forbidden), "BLINDING VIOLATION: shear column in SkyConditions!"

    mask_lo, fp_lo, sig_e1_bin, sig_e2_bin, area_deg2 = degrade_unions_mask_and_noise(sky, nside)
    mask_jnp = jnp.asarray(mask_lo, dtype=jnp.float64)
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp_lo)
    n_fp = int(fp_lo.size)
    z_grid, nz_bins, z_means = make_unions_tomo_nz()
    balrog_cal = calibrate_balrog_crowding_priors_from_18tiles()
    print(f"      area={area_deg2:.1f} deg^2, n_fp={n_fp}, n_interior={int_pix.size}, z_means={[round(x,3) for x in z_means]}")

    print("[PREP 2/4] Computing narcissus.spectra tomographic weak-lensing theory (NLA/TATT)...")
    cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    ell_th = np.arange(2, lmax + 1, dtype=np.int64)
    wl_tracer = spectra.WeakLensing(
        z=jnp.asarray(z_grid), nz=jnp.asarray(nz_bins), a1=FIDUCIAL_THETA["A_IA"], z_pivot=0.62
    )
    cl_spectra_fid = np.asarray(
        spectra.angular_cls(cosmo_fid, [wl_tracer], ell_th, theory.nonlinear_matter_power, ell_limber=0),
        dtype=np.float64,
    )

    @jax.jit
    def _run_pm(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        return nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4
        )

    @jax.jit
    def _run_lpt(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        return nbody.lpt_shells(cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside, n_blocks=4)

    print(f"[PREP 3/4] Running {args.n_prep_mocks} fiducial PM & 2LPT lightcones for shell spectra, sigma_refs & skewness...")
    pm_shell_cl = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    pm_kappa_cl = np.zeros((N_BINS, N_BINS, lmax + 1), dtype=np.float64)
    pm_skew_8 = np.zeros(N_BINS, dtype=np.float64)
    lpt_skew_8 = np.zeros(N_BINS, dtype=np.float64)
    ell_idx_cal, _ = hp.Alm.getlm(lmax)
    bm_8 = beyond2pt.aperture_mass_beam(lmax, THETA_SCALES[0], ratio=2.0)

    kap_cal = None
    fg_cal = None
    for idx in range(args.n_prep_mocks):
        lat = jax.random.normal(jax.random.key(args.seed + idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sh_pm = _run_pm(lat)
        sh_lpt = _run_lpt(lat)
        kp_pm, fg_pm = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_pm, chi_edges, z_grid, nz_bins, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        kp_lpt, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_lpt, chi_edges, z_grid, nz_bins, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        if idx == 0:
            kap_cal = kp_pm
            fg_cal = fg_pm
        alms_sh = [hp.map2alm(np.asarray(sh_pm[s], dtype=np.float64), lmax=lmax) for s in range(n_shells)]
        for s1 in range(n_shells):
            for s2 in range(s1, n_shells):
                c12 = hp.alm2cl(alms_sh[s1], alms_sh[s2])
                pm_shell_cl[s1, s2] += c12 / args.n_prep_mocks
                if s2 != s1:
                    pm_shell_cl[s2, s1] += c12 / args.n_prep_mocks
        for b1 in range(N_BINS):
            alm_b1 = hp.map2alm(np.asarray(kp_pm[b1], dtype=np.float64), lmax=lmax)
            sm_p = sht.alm2map(jnp.asarray(alm_b1) * bm_8[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            pm_skew_8[b1] += float(beyond2pt.one_point_moments(sm_p, int_pix)[2]) / args.n_prep_mocks

            alm_l1 = hp.map2alm(np.asarray(kp_lpt[b1], dtype=np.float64), lmax=lmax)
            sm_l = sht.alm2map(jnp.asarray(alm_l1) * bm_8[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            lpt_skew_8[b1] += float(beyond2pt.one_point_moments(sm_l, int_pix)[2]) / args.n_prep_mocks

            for b2 in range(b1, N_BINS):
                alm_b2 = hp.map2alm(np.asarray(kp_pm[b2], dtype=np.float64), lmax=lmax) if b2 != b1 else alm_b1
                c12 = hp.alm2cl(alm_b1, alm_b2)
                pm_kappa_cl[b1, b2] += c12 / args.n_prep_mocks
                if b2 != b1:
                    pm_kappa_cl[b2, b1] += c12 / args.n_prep_mocks
        print(f"      prep lightcone {idx + 1}/{args.n_prep_mocks} ({time.time() - t0:.1f}s)")

    # Solve matched lognormal Gaussian shell spectra ONCE
    gl_shells = lognormal.solve_gaussian_spectra(
        jnp.asarray(pm_shell_cl, dtype=jnp.float64), shifts=jnp.ones(n_shells, dtype=jnp.float64), nthreads=args.nthreads
    )
    gl_pd_arr, _ = lognormal.ensure_positive_definite(gl_shells)
    gl_pd = np.asarray(gl_pd_arr, dtype=np.float64)
    ln_variances = np.asarray([float(lognormal.cl2var(jnp.asarray(gl_pd[i, i]))) for i in range(n_shells)], dtype=np.float64)

    # Measure matched lognormal skewness on args.n_prep_mocks realizations
    ln_skew_8 = np.zeros(N_BINS, dtype=np.float64)
    gl_pd_j = jnp.asarray(gl_pd, dtype=jnp.float64)
    ln_var_j = jnp.asarray(ln_variances, dtype=jnp.float64)
    for idx in range(args.n_prep_mocks):
        lat_ln = lognormal.white_noise_latents(jax.random.key(args.seed + 500 + idx), lmax, (n_shells,))
        alms_g = lognormal.correlate_latents(gl_pd_j, lat_ln, lmax=lmax)
        sh_ln = lognormal.gaussian_alms_to_lognormal_shells(
            alms_g, ln_var_j, nside=nside, lmax=lmax, shifts=jnp.ones(n_shells, dtype=jnp.float64), nthreads=args.nthreads
        )
        kp_ln, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_ln, chi_edges, z_grid, nz_bins, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        for b in range(N_BINS):
            alm_b = sht.map2alm(kp_ln[b].astype(jnp.float64), lmax=lmax, spin=0, nthreads=args.nthreads)
            sm_b = sht.alm2map(alm_b * bm_8[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            ln_skew_8[b] += float(beyond2pt.one_point_moments(sm_b, int_pix)[2]) / args.n_prep_mocks

    # Calibrate fixed fiducial sigma_refs and fg_std
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 10)
    g1_cal, g2_cal = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    n1_cal = rng_cal.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e1_bin[None, :]
    n2_cal = rng_cal.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e2_bin[None, :]
    e1_cal = g1_cal[:, fp_lo] + n1_cal
    e2_cal = g2_cal[:, fp_lo] + n2_cal

    npix = hp.nside2npix(nside)
    sigma_refs = np.zeros((N_BINS, len(THETA_SCALES)), dtype=np.float64)
    for b in range(N_BINS):
        q_b = np.zeros(npix, dtype=np.float64)
        u_b = np.zeros(npix, dtype=np.float64)
        q_b[fp_lo] = QSIGN * e1_cal[b]
        u_b[fp_lo] = USIGN * e2_cal[b]
        ke_b = beyond2pt.shear_to_kappa_e(jnp.asarray(q_b), jnp.asarray(u_b), nside=nside, lmax=lmax, nthreads=args.nthreads)
        alm_b = sht.map2alm(ke_b * mask_jnp, lmax=lmax, spin=0, nthreads=args.nthreads)
        for s_idx, th in enumerate(THETA_SCALES):
            bm = beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0)
            sm = sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            sigma_refs[b, s_idx] = float(jnp.std(sm[int_pix]))

    # End-to-end JAX autodiff check on UNIONS footprint wrt (c_m, c_n)
    print("[PREP 4/4] Verifying end-to-end UNIONS JAX autodiff vs float64 FD wrt (c_m, c_n)...")
    g1_fp_j = jnp.asarray(g1_cal[:, fp_lo], dtype=jnp.float64)
    g2_fp_j = jnp.asarray(g2_cal[:, fp_lo], dtype=jnp.float64)
    n1_fp_j = jnp.asarray(n1_cal, dtype=jnp.float64)
    n2_fp_j = jnp.asarray(n2_cal, dtype=jnp.float64)
    fg_fp_j = jnp.asarray(fg_cal[fp_lo], dtype=jnp.float64)[None, :]

    def _crowding_ad_loss(cm, cn):
        oe1, oe2 = beyond2pt.apply_balrog_crowding(
            g1_fp_j, g2_fp_j, n1_fp_j, n2_fp_j, fg_fp_j,
            beyond2pt.BalrogCrowdingParams(c_m=cm, c_n=cn), crowding_std=fg_std,
        )
        s = shear_fp_to_tomo_summary(
            oe1, oe2, fp=fp_lo, nside=nside, lmax=lmax, mask_jnp=mask_jnp,
            int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
        )
        return jnp.sum(s.as_vector())

    g_cm_ad, g_cn_ad = jax.grad(_crowding_ad_loss, argnums=(0, 1))(FIDUCIAL_THETA["c_m"], FIDUCIAL_THETA["c_n"])
    eps_fd = 1e-5
    g_cm_fd = float(
        (_crowding_ad_loss(FIDUCIAL_THETA["c_m"] + eps_fd, FIDUCIAL_THETA["c_n"])
         - _crowding_ad_loss(FIDUCIAL_THETA["c_m"] - eps_fd, FIDUCIAL_THETA["c_n"])) / (2.0 * eps_fd)
    )
    g_cn_fd = float(
        (_crowding_ad_loss(FIDUCIAL_THETA["c_m"], FIDUCIAL_THETA["c_n"] + eps_fd)
         - _crowding_ad_loss(FIDUCIAL_THETA["c_m"], FIDUCIAL_THETA["c_n"] - eps_fd)) / (2.0 * eps_fd)
    )
    rel_cm = abs(float(g_cm_ad) - g_cm_fd) / max(abs(g_cm_fd), 1e-12)
    rel_cn = abs(float(g_cn_ad) - g_cn_fd) / max(abs(g_cn_fd), 1e-12)
    print(f"      Autodiff vs FD: rel_err(c_m)={rel_cm:.2e}, rel_err(c_n)={rel_cn:.2e}")
    assert rel_cm < 1e-4 and rel_cn < 1e-4, f"Autodiff failed: {rel_cm}, {rel_cn}"

    ell_band = (ell_th >= 100) & (ell_th <= 300)
    spectra_ratio = {
        f"bin{b}": float(np.median(pm_kappa_cl[b, b, 2:lmax + 1][ell_band] / np.maximum(cl_spectra_fid[b, b][ell_band], 1e-30)))
        for b in range(N_BINS)
    }

    args.shard_dir.mkdir(parents=True, exist_ok=True)
    prep_path = args.shard_dir / "prep.npz"
    np.savez_compressed(
        prep_path,
        mask_lo=mask_lo,
        fp_lo=fp_lo,
        int_pix=int_pix,
        nbrs=nbrs,
        sig_e1_bin=sig_e1_bin,
        sig_e2_bin=sig_e2_bin,
        area_deg2=np.array(area_deg2),
        z_grid=z_grid,
        nz_bins=nz_bins,
        z_means=np.array(z_means),
        chi_edges=chi_edges,
        sigma_refs=sigma_refs,
        fg_std=np.array(fg_std),
        gl_pd=gl_pd,
        ln_variances=ln_variances,
        pm_skew_8=pm_skew_8,
        lpt_skew_8=lpt_skew_8,
        ln_skew_8=ln_skew_8,
        balrog_cal_json=np.array(json.dumps(balrog_cal)),
        spectra_ratio_json=np.array(json.dumps(spectra_ratio)),
        autodiff_json=np.array(json.dumps({
            "g_cm_ad": float(g_cm_ad), "g_cm_fd": float(g_cm_fd), "rel_err_cm": float(rel_cm),
            "g_cn_ad": float(g_cn_ad), "g_cn_fd": float(g_cn_fd), "rel_err_cn": float(rel_cn),
        })),
    )
    print(f"PREP DONE in {time.time() - t0:.1f}s -> {prep_path}")


def run_shard(args: argparse.Namespace) -> None:
    t0 = time.time()
    sid = int(args.shard_id)
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)

    prep = np.load(args.shard_dir / "prep.npz", allow_pickle=False)
    mask_lo = prep["mask_lo"]
    mask_jnp = jnp.asarray(mask_lo, dtype=jnp.float64)
    fp_lo = prep["fp_lo"]
    int_pix = prep["int_pix"]
    nbrs = prep["nbrs"]
    sig_e1_bin = prep["sig_e1_bin"]
    sig_e2_bin = prep["sig_e2_bin"]
    z_grid = prep["z_grid"]
    nz_bins = prep["nz_bins"]
    chi_edges = prep["chi_edges"]
    sigma_refs = prep["sigma_refs"]
    fg_std = float(prep["fg_std"])
    gl_pd_j = jnp.asarray(prep["gl_pd"], dtype=jnp.float64)
    ln_var_j = jnp.asarray(prep["ln_variances"], dtype=jnp.float64)
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    nl_frac = float(balrog_cal["w2_nonlinear_curvature_frac"])
    n_fp = int(fp_lo.size)
    n_shells = len(chi_edges) - 1

    cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)

    pert_cosmo_pk = {}
    for pname in COSMO_PARAMS:
        step = DERIV_STEPS[pname]
        for sgn_lab, sgn in (("plus", +1.0), ("minus", -1.0)):
            th = dict(FIDUCIAL_THETA)
            th[pname] = th[pname] + sgn * step
            c_p = make_cosmo(th["S_8"], th["Omega_m"])
            pk_p = theory.linear_matter_power(c_p, k_lin, 0.0)
            pert_cosmo_pk[(pname, sgn_lab)] = (c_p, pk_p, th)

    @jax.jit
    def _run_pm(lat, c, pk):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk)
        return nbody.pm_shells(
            c, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4
        )

    print(f"[SHARD {sid}] Running {args.n_mocks_shard} PM mocks + {args.n_mocks_shard} LN mocks + {args.n_deriv_shard} deriv seeds...")
    rng_cov = np.random.default_rng(args.seed + 100000 * (sid + 1))
    pm_vecs: dict[str, list[np.ndarray]] = {}
    ln_vecs: dict[str, list[np.ndarray]] = {}

    for m_idx in range(args.n_mocks_shard):
        gid = sid * args.n_mocks_shard + m_idx
        lat = jax.random.normal(jax.random.key(args.seed + 10000 + gid), (n_part, n_part, n_part), dtype=jnp.float32)
        sh_pm = _run_pm(lat, cosmo_fid, pk_lin_fid)
        kp_pm, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_pm, chi_edges, z_grid, nz_bins, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        g1_m, g2_m = kappa_to_shear_maps(kp_pm, nside=nside, lmax=lmax, nthreads=args.nthreads)
        e1_m = g1_m[:, fp_lo] + rng_cov.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e1_bin[None, :]
        e2_m = g2_m[:, fp_lo] + rng_cov.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e2_bin[None, :]
        pdict = extract_tomo_probe_vectors(
            shear_fp_to_tomo_summary(
                e1_m, e2_m, fp=fp_lo, nside=nside, lmax=lmax, mask_jnp=mask_jnp,
                int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
            )
        )
        for k_p, v_p in pdict.items():
            pm_vecs.setdefault(k_p, []).append(v_p)

        # Matched-spectra lognormal mock
        lat_ln = lognormal.white_noise_latents(jax.random.key(args.seed + 30000 + gid), lmax, (n_shells,))
        alms_g = lognormal.correlate_latents(gl_pd_j, lat_ln, lmax=lmax)
        sh_ln = lognormal.gaussian_alms_to_lognormal_shells(
            alms_g, ln_var_j, nside=nside, lmax=lmax, shifts=jnp.ones(n_shells, dtype=jnp.float64), nthreads=args.nthreads
        )
        kp_ln, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_ln, chi_edges, z_grid, nz_bins, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        g1_l, g2_l = kappa_to_shear_maps(kp_ln, nside=nside, lmax=lmax, nthreads=args.nthreads)
        e1_l = g1_l[:, fp_lo] + rng_cov.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e1_bin[None, :]
        e2_l = g2_l[:, fp_lo] + rng_cov.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e2_bin[None, :]
        pdict_l = extract_tomo_probe_vectors(
            shear_fp_to_tomo_summary(
                e1_l, e2_l, fp=fp_lo, nside=nside, lmax=lmax, mask_jnp=mask_jnp,
                int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
            )
        )
        for k_p, v_p in pdict_l.items():
            ln_vecs.setdefault(k_p, []).append(v_p)

        if (m_idx + 1) % 10 == 0 or m_idx == 0:
            print(f"      [SHARD {sid}] mock {m_idx + 1}/{args.n_mocks_shard} ({time.time() - t0:.1f}s)")

    # Matched-seed 6-param derivatives + Balrog crowding injections
    rng_der = np.random.default_rng(args.seed + 500000 * (sid + 1))
    deriv_accum: dict[str, list[np.ndarray]] = {k: [] for k in pm_vecs}
    crowd_ex_accum: dict[str, list[np.ndarray]] = {k: [] for k in pm_vecs}
    crowd_nl_accum: dict[str, list[np.ndarray]] = {k: [] for k in pm_vecs}

    for d_idx in range(args.n_deriv_shard):
        gdid = sid * args.n_deriv_shard + d_idx
        lat = jax.random.normal(jax.random.key(args.seed + 60000 + gdid), (n_part, n_part, n_part), dtype=jnp.float32)
        n1_fid = rng_der.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e1_bin[None, :]
        n2_fid = rng_der.normal(0.0, 1.0, size=(N_BINS, n_fp)) * sig_e2_bin[None, :]

        sh_f = _run_pm(lat, cosmo_fid, pk_lin_fid)
        kp_f, fg_f = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_f, chi_edges, z_grid, nz_bins, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        g1_f, g2_f = kappa_to_shear_maps(kp_f, nside=nside, lmax=lmax, nthreads=args.nthreads)
        g1_fp, g2_fp = g1_f[:, fp_lo], g2_f[:, fp_lo]
        fg_fp = np.asarray(fg_f[fp_lo], dtype=np.float64)[None, :]

        p_unc = extract_tomo_probe_vectors(
            shear_fp_to_tomo_summary(
                g1_fp + n1_fid, g2_fp + n2_fid, fp=fp_lo, nside=nside, lmax=lmax,
                mask_jnp=mask_jnp, int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
            )
        )
        e1_ex, e2_ex = beyond2pt.apply_balrog_crowding(
            g1_fp, g2_fp, n1_fid, n2_fid, fg_fp,
            beyond2pt.BalrogCrowdingParams(c_m=FIDUCIAL_THETA["c_m"], c_n=FIDUCIAL_THETA["c_n"]),
            crowding_std=fg_std,
        )
        p_ex = extract_tomo_probe_vectors(
            shear_fp_to_tomo_summary(
                e1_ex, e2_ex, fp=fp_lo, nside=nside, lmax=lmax,
                mask_jnp=mask_jnp, int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
            )
        )
        e1_nl, e2_nl = apply_nonlinear_balrog_crowding_misspecified(
            g1_fp, g2_fp, n1_fid, n2_fid, fg_fp, fg_std, FIDUCIAL_THETA["c_m"], FIDUCIAL_THETA["c_n"], nl_frac
        )
        p_nl = extract_tomo_probe_vectors(
            shear_fp_to_tomo_summary(
                e1_nl, e2_nl, fp=fp_lo, nside=nside, lmax=lmax,
                mask_jnp=mask_jnp, int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
            )
        )
        for k_p in pm_vecs:
            crowd_ex_accum[k_p].append(p_ex[k_p] - p_unc[k_p])
            crowd_nl_accum[k_p].append(p_nl[k_p] - p_unc[k_p])

        jac_seed: dict[str, list[np.ndarray]] = {k: [] for k in pm_vecs}
        for pname in ALL_PARAMS:
            step = DERIV_STEPS[pname]
            if pname in ("S_8", "Omega_m"):
                c_p, pk_p, th_p = pert_cosmo_pk[(pname, "plus")]
                c_m_c, pk_m_c, th_m = pert_cosmo_pk[(pname, "minus")]
                sh_p = _run_pm(lat, c_p, pk_p)
                sh_m = _run_pm(lat, c_m_c, pk_m_c)
                kp_p, _ = beyond2pt.nbody_tomographic_convergence(c_p, sh_p, chi_edges, z_grid, nz_bins, a_ia=th_p["A_IA"], a_bar=th_p["A_bar"])
                kp_m, _ = beyond2pt.nbody_tomographic_convergence(c_m_c, sh_m, chi_edges, z_grid, nz_bins, a_ia=th_m["A_IA"], a_bar=th_m["A_bar"])
                g1_p, g2_p = kappa_to_shear_maps(kp_p, nside=nside, lmax=lmax, nthreads=args.nthreads)
                g1_m, g2_m = kappa_to_shear_maps(kp_m, nside=nside, lmax=lmax, nthreads=args.nthreads)
                e1_p, e2_p = g1_p[:, fp_lo] + n1_fid, g2_p[:, fp_lo] + n2_fid
                e1_m, e2_m = g1_m[:, fp_lo] + n1_fid, g2_m[:, fp_lo] + n2_fid
            elif pname in ("A_IA", "A_bar"):
                _, _, th_p = pert_cosmo_pk[(pname, "plus")]
                _, _, th_m = pert_cosmo_pk[(pname, "minus")]
                kp_p, _ = beyond2pt.nbody_tomographic_convergence(
                    cosmo_fid, sh_f, chi_edges, z_grid, nz_bins, a_ia=th_p["A_IA"], a_bar=th_p["A_bar"], nside=nside, lmax=lmax, nthreads=args.nthreads
                )
                kp_m, _ = beyond2pt.nbody_tomographic_convergence(
                    cosmo_fid, sh_f, chi_edges, z_grid, nz_bins, a_ia=th_m["A_IA"], a_bar=th_m["A_bar"], nside=nside, lmax=lmax, nthreads=args.nthreads
                )
                g1_p, g2_p = kappa_to_shear_maps(kp_p, nside=nside, lmax=lmax, nthreads=args.nthreads)
                g1_m, g2_m = kappa_to_shear_maps(kp_m, nside=nside, lmax=lmax, nthreads=args.nthreads)
                e1_p, e2_p = g1_p[:, fp_lo] + n1_fid, g2_p[:, fp_lo] + n2_fid
                e1_m, e2_m = g1_m[:, fp_lo] + n1_fid, g2_m[:, fp_lo] + n2_fid
            else:
                cm_p = step if pname == "c_m" else 0.0
                cm_m = -step if pname == "c_m" else 0.0
                cn_p = step if pname == "c_n" else 0.0
                cn_m = -step if pname == "c_n" else 0.0
                e1_p, e2_p = beyond2pt.apply_balrog_crowding(
                    g1_fp, g2_fp, n1_fid, n2_fid, fg_fp, beyond2pt.BalrogCrowdingParams(c_m=cm_p, c_n=cn_p), crowding_std=fg_std
                )
                e1_m, e2_m = beyond2pt.apply_balrog_crowding(
                    g1_fp, g2_fp, n1_fid, n2_fid, fg_fp, beyond2pt.BalrogCrowdingParams(c_m=cm_m, c_n=cn_m), crowding_std=fg_std
                )

            sp = extract_tomo_probe_vectors(
                shear_fp_to_tomo_summary(
                    e1_p, e2_p, fp=fp_lo, nside=nside, lmax=lmax, mask_jnp=mask_jnp, int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
                )
            )
            sm = extract_tomo_probe_vectors(
                shear_fp_to_tomo_summary(
                    e1_m, e2_m, fp=fp_lo, nside=nside, lmax=lmax, mask_jnp=mask_jnp, int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads
                )
            )
            for k_p in pm_vecs:
                jac_seed[k_p].append((sp[k_p] - sm[k_p]) / (2.0 * step))

        for k_p in pm_vecs:
            deriv_accum[k_p].append(np.stack(jac_seed[k_p], axis=1))
        print(f"      [SHARD {sid}] deriv seed {d_idx + 1}/{args.n_deriv_shard} ({time.time() - t0:.1f}s)")

    out_dict = {}
    for k_p in pm_vecs:
        out_dict[f"pm__{k_p}"] = np.stack(pm_vecs[k_p], axis=0)
        out_dict[f"ln__{k_p}"] = np.stack(ln_vecs[k_p], axis=0)
        out_dict[f"jac__{k_p}"] = np.stack(deriv_accum[k_p], axis=0)
        out_dict[f"cex__{k_p}"] = np.stack(crowd_ex_accum[k_p], axis=0)
        out_dict[f"cnl__{k_p}"] = np.stack(crowd_nl_accum[k_p], axis=0)
    shard_path = args.shard_dir / f"shard_{sid}.npz"
    np.savez_compressed(shard_path, **out_dict)
    print(f"SHARD {sid} DONE in {time.time() - t0:.1f}s -> {shard_path}")


def run_aggregate(args: argparse.Namespace) -> None:
    t0 = time.time()
    prep = np.load(args.shard_dir / "prep.npz", allow_pickle=False)
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    spectra_ratio = json.loads(str(prep["spectra_ratio_json"]))
    autodiff_info = json.loads(str(prep["autodiff_json"]))
    z_means = prep["z_means"].tolist()

    shards = [np.load(args.shard_dir / f"shard_{sid}.npz", allow_pickle=False) for sid in range(args.n_shards)]
    probe_names = sorted({k.split("__", 1)[1] for k in shards[0].files if k.startswith("pm__")})

    pm_mock_arrays = {pk: np.concatenate([s[f"pm__{pk}"] for s in shards], axis=0) for pk in probe_names}
    ln_mock_arrays = {pk: np.concatenate([s[f"ln__{pk}"] for s in shards], axis=0) for pk in probe_names}
    jac_mean = {pk: np.mean(np.concatenate([s[f"jac__{pk}"] for s in shards], axis=0), axis=0) for pk in probe_names}
    dd_exact = {pk: np.mean(np.concatenate([s[f"cex__{pk}"] for s in shards], axis=0), axis=0) for pk in probe_names}
    dd_nl = {pk: np.mean(np.concatenate([s[f"cnl__{pk}"] for s in shards], axis=0), axis=0) for pk in probe_names}

    n_mocks_tot = int(pm_mock_arrays["2pt"].shape[0])
    n_deriv_tot = int(sum(s["jac__2pt"].shape[0] for s in shards))
    print(f"[AGGREGATE] Loaded {args.n_shards} shards: {n_mocks_tot} PM mocks, {n_mocks_tot} LN mocks, {n_deriv_tot} deriv seeds")

    fisher_pm_hl_4p = {}
    fisher_pm_lw_4p = {}
    fisher_ln_hl_4p = {}
    fisher_ln_lw_4p = {}
    cov_diag_info = {}
    for pk in probe_names:
        prec_hl, h_fac = invert_mock_cov(pm_mock_arrays[pk], use_shrinkage=False)
        prec_lw, rho_lw = invert_mock_cov(pm_mock_arrays[pk], use_shrinkage=True)
        prec_ln_hl, _ = invert_mock_cov(ln_mock_arrays[pk], use_shrinkage=False)
        prec_ln_lw, rho_ln = invert_mock_cov(ln_mock_arrays[pk], use_shrinkage=True)
        cov_diag_info[pk] = {
            "n_dim": int(pm_mock_arrays[pk].shape[1]),
            "n_mocks": n_mocks_tot,
            "hartlap_factor": h_fac,
            "lw_shrinkage_pm": rho_lw,
            "lw_shrinkage_ln": rho_ln,
        }
        j4 = jac_mean[pk][:, :4]
        dd_map = {"exact": dd_exact[pk], "nonlinear": dd_nl[pk]}
        fisher_pm_hl_4p[pk] = fisher_metrics(prec_hl, j4, COSMO_PARAMS, ASTRO_PRIORS, dd_map)
        fisher_pm_lw_4p[pk] = fisher_metrics(prec_lw, j4, COSMO_PARAMS, ASTRO_PRIORS, dd_map)
        fisher_ln_hl_4p[pk] = fisher_metrics(prec_ln_hl, j4, COSMO_PARAMS, ASTRO_PRIORS, dd_map)
        fisher_ln_lw_4p[pk] = fisher_metrics(prec_ln_lw, j4, COSMO_PARAMS, ASTRO_PRIORS, dd_map)

    base_pm_hl = fisher_pm_hl_4p["2pt"]["fom_s8_om"]
    base_pm_lw = fisher_pm_lw_4p["2pt"]["fom_s8_om"]
    base_ln_hl = fisher_ln_hl_4p["2pt"]["fom_s8_om"]
    base_ln_lw = fisher_ln_lw_4p["2pt"]["fom_s8_om"]

    fom_gains_pm_hl_4p = {pk: float(fisher_pm_hl_4p[pk]["fom_s8_om"] / base_pm_hl) for pk in probe_names}
    fom_gains_pm_lw_4p = {pk: float(fisher_pm_lw_4p[pk]["fom_s8_om"] / base_pm_lw) for pk in probe_names}
    fom_gains_ln_hl_4p = {pk: float(fisher_ln_hl_4p[pk]["fom_s8_om"] / base_ln_hl) for pk in probe_names}
    fom_gains_ln_lw_4p = {pk: float(fisher_ln_lw_4p[pk]["fom_s8_om"] / base_ln_lw) for pk in probe_names}

    # Crowding mitigation audit using Hartlap-corrected full-rank PM precision (n_dim=114 vs n_mocks=240!)
    prec_all, _ = invert_mock_cov(pm_mock_arrays["all_tomo_b2pt"], use_shrinkage=False)
    prec_cut, _ = invert_mock_cov(pm_mock_arrays["2pt+coarse_wavelets"], use_shrinkage=False)
    j6_all = jac_mean["all_tomo_b2pt"]
    j4_cut = jac_mean["2pt+coarse_wavelets"][:, :4]

    # For an unbiased 6-param forward model centered on the Balrog-calibrated truth c_true,
    # the exact-model residual is identically zero (d_exact(c_true) - m(theta_0, c_true) = 0),
    # and the true nonlinear misspecification residual is d_nl(c_true) - d_exact(c_true)
    # (avoiding any spurious O(c_true^2) Taylor truncation artifact from J_c(0) @ c_true).
    dd_exact_resid = np.zeros_like(dd_exact["all_tomo_b2pt"])
    dd_nl_resid = dd_nl["all_tomo_b2pt"] - dd_exact["all_tomo_b2pt"]

    sig_cm_18 = float(balrog_cal["sigma_cm_18tiles"])
    sig_cn_18 = float(balrog_cal["sigma_cn_18tiles"])

    def _eval_6p_prior(n_tiles: int | None) -> dict:
        priors = dict(ASTRO_PRIORS)
        if n_tiles is not None and n_tiles > 0:
            scale = math.sqrt(float(balrog_cal["n_tiles_ref"]) / float(n_tiles))
            priors["c_m"] = sig_cm_18 * scale
            priors["c_n"] = sig_cn_18 * scale
        res = fisher_metrics(
            prec_all, j6_all, ALL_PARAMS, priors, {"exact": dd_exact_resid, "nonlinear": dd_nl_resid}
        )
        return {
            "fom_s8_om": res["fom_s8_om"],
            "fom_gain_vs_2pt": float(res["fom_s8_om"] / base_pm_hl),
            "sigmas": res["sigmas"],
            "param_corr": res["param_corr"],
            "bias_exact": res["biases"]["exact"]["delta_over_sigma"],
            "bias_nonlinear": res["biases"]["nonlinear"]["delta_over_sigma"],
        }

    unmit = fisher_pm_hl_4p["all_tomo_b2pt"]
    wcut = fisher_metrics(
        prec_cut, j4_cut, COSMO_PARAMS, ASTRO_PRIORS,
        {"exact": dd_exact["2pt+coarse_wavelets"], "nonlinear": dd_nl["2pt+coarse_wavelets"]},
    )

    crowding_mitigation = {
        "unmitigated": {
            "fom_s8_om": unmit["fom_s8_om"],
            "fom_gain_vs_2pt": float(unmit["fom_s8_om"] / base_pm_hl),
            "sigmas": unmit["sigmas"],
            "bias_exact": unmit["biases"]["exact"]["delta_over_sigma"],
            "bias_nonlinear": unmit["biases"]["nonlinear"]["delta_over_sigma"],
        },
        "wavelet_scale_cut": {
            "fom_s8_om": wcut["fom_s8_om"],
            "fom_gain_vs_2pt": float(wcut["fom_s8_om"] / base_pm_hl),
            "sigmas": wcut["sigmas"],
            "bias_exact": wcut["biases"]["exact"]["delta_over_sigma"],
            "bias_nonlinear": wcut["biases"]["nonlinear"]["delta_over_sigma"],
        },
        "fwd_model_selfcal": _eval_6p_prior(None),
        "fwd_model_18tiles": _eval_6p_prior(18),
        "fwd_model_100tiles": _eval_6p_prior(100),
    }

    fom_perfect = unmit["fom_s8_om"]
    s8_perfect = unmit["sigmas"]["S_8"]
    tile_grid = [5, 10, 18, 30, 50, 75, 100, 150, 200, 350, 500]
    curve = []
    n_tiles_95 = 500
    found_95 = False
    for nt in tile_grid:
        ev = _eval_6p_prior(nt)
        ret_pct = 100.0 * ev["fom_s8_om"] / fom_perfect
        s8_inf_pct = 100.0 * (ev["sigmas"]["S_8"] / s8_perfect - 1.0)
        if ret_pct >= 95.0 and not found_95:
            n_tiles_95 = nt
            found_95 = True
        curve.append(
            {
                "n_tiles": nt,
                "fom_s8_om": ev["fom_s8_om"],
                "fom_gain_vs_2pt": ev["fom_gain_vs_2pt"],
                "fom_retention_pct": float(ret_pct),
                "sigma_s8": ev["sigmas"]["S_8"],
                "sigma_om": ev["sigmas"]["Omega_m"],
                "sigma_s8_inflation_pct": float(s8_inf_pct),
            }
        )

    results = {
        "config": {
            "nside": int(args.nside),
            "lmax": 2 * int(args.nside),
            "n_part": int(args.n_part),
            "box_mpc": float(args.box_mpc),
            "n_shells": int(args.n_shells),
            "n_bins": N_BINS,
            "area_deg2": float(prep["area_deg2"]),
            "n_fp": int(prep["fp_lo"].size),
            "n_interior": int(prep["int_pix"].size),
            "n_mocks": n_mocks_tot,
            "n_deriv": n_deriv_tot,
            "theta_scales_arcmin": list(THETA_SCALES),
            "ell_edges": list(ELL_EDGES),
            "hard_blinding_wall": True,
        },
        "z_means": z_means,
        "balrog_18tile_calibration": balrog_cal,
        "autodiff_check_unions": autodiff_info,
        "spectra_vs_pm_ratio_ell100_300": spectra_ratio,
        "model_comparison": {
            "pm": {"skewness_8arcmin": prep["pm_skew_8"].tolist()},
            "lpt": {"skewness_8arcmin": prep["lpt_skew_8"].tolist()},
            "lognormal": {"skewness_8arcmin": prep["ln_skew_8"].tolist()},
        },
        "cov_diagnostics": cov_diag_info,
        "fisher_pm_hl_4p": fisher_pm_hl_4p,
        "fisher_pm_lw_4p": fisher_pm_lw_4p,
        "fisher_ln_hl_4p": fisher_ln_hl_4p,
        "fisher_ln_lw_4p": fisher_ln_lw_4p,
        "fom_gains_pm_hl_4p": fom_gains_pm_hl_4p,
        "fom_gains_pm_lw_4p": fom_gains_pm_lw_4p,
        "fom_gains_ln_hl_4p": fom_gains_ln_hl_4p,
        "fom_gains_ln_lw_4p": fom_gains_ln_lw_4p,
        "crowding_mitigation": crowding_mitigation,
        "balrog_tile_scaling": {
            "n_tiles_for_95pct_fom": int(n_tiles_95),
            "curve": curve,
        },
        "elapsed_sec": float(time.time() - t0),
    }

    fig_paths = make_figures(results, args.fig_dir)
    results["figures"] = fig_paths
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"AGGREGATE DONE in {results['elapsed_sec']:.1f}s -> {args.out_json}")
    print(
        f"Headline PM Tomo FoM gain: {fom_gains_pm_hl_4p['all_tomo_b2pt']:.2f}x (HL, hartlap={cov_diag_info['all_tomo_b2pt']['hartlap_factor']:.3f}) / "
        f"{fom_gains_pm_lw_4p['all_tomo_b2pt']:.2f}x (LW) vs Lognormal {fom_gains_ln_hl_4p['all_tomo_b2pt']:.2f}x (HL)"
    )
    print(
        f"Crowding NL-misspec bias (dS8/s, dOm/s): "
        f"unmit=({crowding_mitigation['unmitigated']['bias_nonlinear']['S_8']:+.2f}, {crowding_mitigation['unmitigated']['bias_nonlinear']['Omega_m']:+.2f}), "
        f"wcut=({crowding_mitigation['wavelet_scale_cut']['bias_nonlinear']['S_8']:+.2f}, {crowding_mitigation['wavelet_scale_cut']['bias_nonlinear']['Omega_m']:+.2f}), "
        f"fwd18=({crowding_mitigation['fwd_model_18tiles']['bias_nonlinear']['S_8']:+.2f}, {crowding_mitigation['fwd_model_18tiles']['bias_nonlinear']['Omega_m']:+.2f}), "
        f"fwd100=({crowding_mitigation['fwd_model_100tiles']['bias_nonlinear']['S_8']:+.2f}, {crowding_mitigation['fwd_model_100tiles']['bias_nonlinear']['Omega_m']:+.2f}), "
        f"N_tiles*(95% FoM)={n_tiles_95}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prep", "shard", "aggregate"), required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=6)
    parser.add_argument("--n-prep-mocks", type=int, default=8)
    parser.add_argument("--n-mocks-shard", type=int, default=40)
    parser.add_argument("--n-deriv-shard", type=int, default=3)
    parser.add_argument("--nside", type=int, default=512)
    parser.add_argument("--n-part", type=int, default=128)
    parser.add_argument("--box-mpc", type=float, default=1200.0)
    parser.add_argument("--n-shells", type=int, default=12)
    parser.add_argument("--nthreads", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/results/shards"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/results/unions_nbody_beyond2pt_crowding.json"),
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/figures"),
    )
    args = parser.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode == "shard":
        run_shard(args)
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
