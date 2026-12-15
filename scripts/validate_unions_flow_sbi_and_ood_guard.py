#!/usr/bin/env python3
"""River 3 Wave 10: Normalizing-Flow SBI Calibration & Out-of-Prior Model-Misspecification OOD Guard.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections;
zero real galaxy shear is ever read, computed, or plotted).

Modes:
  - `prep`          : Build `prep.npz` (UNIONS mask/noise, 18->30-tile quadratic Balrog
                      calibration, exact Wave 9 3,600 nuisance-varied suite parameters,
                      and 4x100 = 400 out-of-prior misspecification stress suite parameters).
  - `nuis_suite`    : Generate 3,600 nuisance-varied mocks (3,000 train + 300 val + 300 test;
                      72 shards x 50) matching Wave 9 seeds identically.
  - `misspec_suite` : Generate 400 strictly held-out misspecification mocks (8 shards x 50):
                      100 each of baryons_agn, nonlinear_bias_b2, megacam_sparse_psf, and
                      catastrophic_photoz.
  - `analyze`       : Bundle compact reusable archive, run Pillar 1 (RQ-NSF Flow NPE vs
                      Wave 9 MDN NPE + NeuralSummaryCompressor on exact 300 held-out test mocks),
                      run Pillar 2 (misspecification bias/coverage + zero-shot PreUnblindingOODGuard
                      ROC/TPR@5%FPR), save JSON results, and generate 3 publication figures.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy.special import erf
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)

from narcissus import (
    beyond2pt,
    nbody,
    sbi_mirror as sm,
    sht,
    theory,
    unified_mirror as um,
)
from narcissus.surveys.unions_sky import HealpixSkyConditions

# --- Strictly Blinded Paths (mask + shape-noise variance + synthetic Balrog injections ONLY) ---
MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
REUSABLE_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w10_nuis3600_misspec400.npz"
)

# --- Survey & Observable Configuration (exact Wave 9 match) ---
N_SRC_BINS = 3
N_LENS_BINS = 2
THETA_SCALES = (4.0, 8.0, 16.0)
ELL_EDGES_KK = np.array([30.0, 90.0, 180.0, 320.0, 560.0, 950.0], dtype=np.float64)
ELL_EDGES_GG = np.array([30.0, 110.0, 260.0, 520.0, 950.0], dtype=np.float64)
ELL_EDGES_GK = np.array([30.0, 110.0, 260.0, 520.0, 950.0], dtype=np.float64)
PEAK_BIN_EDGES = np.array([-0.5, 0.8, 2.0, 5.5], dtype=np.float64)
PDF_BIN_EDGES = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)

K_EDGES_3D = np.linspace(0.02, 0.20, 19, dtype=np.float64)
N_K_3D = K_EDGES_3D.size - 1
DESI_OVERLAP_FRAC = 0.65

QSIGN = 1.0
USIGN = -1.0

FIDUCIAL_THETA = {
    "S_8": 0.790,
    "Omega_m": 0.315,
    "h": 0.674,
    "n_s": 0.965,
    "w_0": -1.0,
    "m_nu": 0.06,
    "A_IA": 0.50,
    "eta_IA": 0.0,
    "A_bar": 0.0,
    "b1_0": 1.35,
    "b1_1": 1.85,
}

LENS_BINS_SPEC = [
    {"name": "desi_bgs_lowz", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2": 0.60, "bs2": -0.20, "nbar_3d": 4.0e-4},
    {"name": "desi_lrg_midz", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.85, "b2": 0.85, "bs2": -0.35, "nbar_3d": 3.0e-4},
]

SBI_PRIOR_BOUNDS = ((0.70, 0.88), (0.24, 0.40))

N_NUIS_TRAIN = 3000
N_NUIS_VAL = 300
N_NUIS_TEST = 300
N_NUIS_TOTAL = N_NUIS_TRAIN + N_NUIS_VAL + N_NUIS_TEST  # 3,600

MISSPEC_MODES = (
    "baryons_agn",
    "nonlinear_bias_b2",
    "megacam_sparse_psf",
    "catastrophic_photoz",
)
MISSPEC_LABELS = {
    "baryons_agn": "Baryonic AGN (A_bar=0.35, k>0.3)",
    "nonlinear_bias_b2": "Nonlinear Bias (b2, b_s2)",
    "megacam_sparse_psf": "MegaCam Sparse-Star PSF (<5')",
    "catastrophic_photoz": "Catastrophic Photo-z (5% tail)",
}
N_PER_MISSPEC = 100
N_MISSPEC_TOTAL = len(MISSPEC_MODES) * N_PER_MISSPEC  # 400

NUIS_PARAM_NAMES = (
    "S_8", "Omega_m",
    "A_IA", "eta_IA", "b1_0", "b1_1",
    "c_m", "c_n", "c_m2", "c_n2",
    "dz_src_0", "dz_src_1", "dz_src_2",
    "dz_lens_0", "dz_lens_1",
)


def make_cosmo(s8: float, om: float, h: float, ns: float, w0: float, mnu: float) -> theory.Cosmology:
    sig8 = float(s8) / math.sqrt(float(om) / 0.3)
    return theory.Cosmology(
        omega_m=float(om),
        omega_b=0.049,
        h=float(h),
        n_s=float(ns),
        sigma_8=sig8,
        A_s=None,
        w0=float(w0),
        m_nu=float(mnu),
    )


def make_unions_source_and_lens_nz() -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray, list[float]]:
    z = np.linspace(0.01, 2.2, 220)
    nz_tot = (z**1.55) * np.exp(-((z / 0.46) ** 1.35))
    nz_tot /= np.trapezoid(nz_tot, z)
    cdf = np.cumsum(0.5 * (nz_tot[:-1] + nz_tot[1:]) * np.diff(z))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    z_edges = [0.0] + [float(np.interp(q, cdf, z)) for q in (1.0 / 3.0, 2.0 / 3.0)] + [2.2]

    src_bins, src_means = [], []
    for b in range(N_SRC_BINS):
        lo, hi = z_edges[b], z_edges[b + 1]
        sig_z = 0.05 * (1.0 + 0.5 * (lo + min(hi, 1.4)))
        p_in = 0.5 * (erf((hi - z) / (math.sqrt(2.0) * sig_z)) - erf((lo - z) / (math.sqrt(2.0) * sig_z)))
        nz_b = nz_tot * np.maximum(p_in, 0.0)
        nz_b /= np.trapezoid(nz_b, z)
        src_bins.append(nz_b)
        src_means.append(float(np.trapezoid(z * nz_b, z)))

    lens_bins, lens_means = [], []
    for spec in LENS_BINS_SPEC:
        sig_edge = 0.015
        p_l = 0.5 * (
            erf((spec["z_hi"] - z) / (math.sqrt(2.0) * sig_edge))
            - erf((spec["z_lo"] - z) / (math.sqrt(2.0) * sig_edge))
        )
        nz_l = np.maximum(p_l, 0.0) * (z**1.2)
        nz_l /= np.trapezoid(nz_l, z)
        lens_bins.append(nz_l)
        lens_means.append(float(np.trapezoid(z * nz_l, z)))

    return z, np.stack(src_bins, axis=0), src_means, np.stack(lens_bins, axis=0), lens_means


def shift_nz_bins(z_grid: np.ndarray, nz_bins: np.ndarray, dz_vec: np.ndarray) -> np.ndarray:
    out = np.zeros_like(nz_bins, dtype=np.float64)
    for b in range(nz_bins.shape[0]):
        shifted = np.interp(z_grid - float(dz_vec[b]), z_grid, nz_bins[b], left=0.0, right=0.0)
        area = float(np.trapezoid(shifted, z_grid))
        out[b] = shifted / max(area, 1e-12)
    return out


def inject_catastrophic_photoz_outliers(
    z_grid: np.ndarray,
    nz_src: np.ndarray,
    nz_lens: np.ndarray,
    *,
    f_out: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a 5% bimodal catastrophic photo-z outlier tail into source & lens n(z) bins."""
    def _gauss(mu: float, sig: float) -> np.ndarray:
        g = np.exp(-0.5 * ((z_grid - mu) / sig) ** 2)
        return g / max(float(np.trapezoid(g, z_grid)), 1e-12)

    src_out = np.zeros_like(nz_src, dtype=np.float64)
    # Realistic bimodal Balmer/Lyman break confusion tails across tomographic bins
    src_tails = [
        _gauss(1.05, 0.12),                              # bin 0: high-z interlopers
        0.5 * _gauss(0.18, 0.05) + 0.5 * _gauss(1.25, 0.12),  # bin 1: split low/high interlopers
        _gauss(0.24, 0.07),                              # bin 2: low-z interlopers
    ]
    for b in range(nz_src.shape[0]):
        mix = (1.0 - f_out) * nz_src[b] + f_out * src_tails[b]
        src_out[b] = mix / max(float(np.trapezoid(mix, z_grid)), 1e-12)

    lens_out = np.zeros_like(nz_lens, dtype=np.float64)
    lens_tails = [_gauss(0.75, 0.09), _gauss(0.95, 0.10)]
    for b in range(nz_lens.shape[0]):
        mix = (1.0 - f_out) * nz_lens[b] + f_out * lens_tails[b]
        lens_out[b] = mix / max(float(np.trapezoid(mix, z_grid)), 1e-12)
    return src_out, lens_out


def calibrate_balrog_quadratic_priors_from_18tiles() -> dict:
    """Measure empirical 18-tile real MegaCam Balrog linear AND quadratic crowding slopes + JK errors."""
    t = pq.read_table(BALROG_PARQUET_PATH)
    cols = [
        "tile_id", "arm", "neighbor_sb",
        "gs_0.4_smooth_1p_e1", "gs_0.4_smooth_1m_e1",
        "gs_0.4_smooth_1p_w", "gs_0.4_smooth_1m_w",
        "gs_0.4_smooth_1p_Rw11", "gs_0.4_smooth_1m_Rw11",
        "gs_0.4_smooth_1p_flags", "gs_0.4_smooth_1m_flags",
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

    b_edges = (-10.0, 0.0, 0.9, 10.0)

    def _fit_m_lin_quad(mask_sub: np.ndarray) -> tuple[float, float]:
        lo = mask_sub & (c_z <= 0.0)
        hi = mask_sub & (c_z > 0.5)
        m_lo = float(np.sum(w[lo] * de[lo]) / np.sum(rw[lo]) - 1.0)
        m_hi = float(np.sum(w[hi] * de[hi]) / np.sum(rw[hi]) - 1.0)
        dc = float(np.mean(c_z[hi]) - np.mean(c_z[lo]))
        slope_lin = (m_hi - m_lo) / max(dc, 1e-6)

        x_pos_all = 0.25 * np.log1p(np.exp(np.clip(c_z / 0.25, -40.0, 40.0)))
        xs, ms = [], []
        for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
            sel = mask_sub & (c_z > b0) & (c_z <= b1)
            xs.append(float(np.mean(x_pos_all[sel])))
            ms.append(float(np.sum(w[sel] * de[sel]) / np.sum(rw[sel]) - 1.0))
        xs_a = np.asarray(xs, dtype=np.float64)
        ms_a = np.asarray(ms, dtype=np.float64)
        coef = np.linalg.solve(np.column_stack([np.ones(3), xs_a, xs_a**2 - xs_a]), ms_a)
        return slope_lin, float(coef[2])

    slope_m, quad_m = _fit_m_lin_quad(np.ones(len(c_z), dtype=bool))
    jk_m_lin, jk_m_quad = [], []
    for ti in ut:
        sl, qm = _fit_m_lin_quad(tiles != ti)
        jk_m_lin.append(sl)
        jk_m_quad.append(qm)
    jk_m_lin_a = np.asarray(jk_m_lin, dtype=np.float64)
    jk_m_quad_a = np.asarray(jk_m_quad, dtype=np.float64)
    sigma_cm_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_m_lin_a - np.mean(jk_m_lin_a)) ** 2))))
    sigma_cm2_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_m_quad_a - np.mean(jk_m_quad_a)) ** 2))))

    nsb_all = d["neighbor_sb"][arm_sel]
    det_all = (
        (d["gs_0.4_smooth_1p_flags"][arm_sel] == 0) & (d["gs_0.4_smooth_1m_flags"][arm_sel] == 0)
    ).astype(np.float64)
    tiles_all = d["tile_id"][arm_sel]
    c_all = np.log1p(np.maximum(nsb_all, 0.0) / med_pos)
    c_all_z = (c_all - float(np.mean(c_all))) / max(float(np.std(c_all)), 1e-12)

    def _fit_det_lin_quad(mask_sub: np.ndarray) -> tuple[float, float]:
        lo = mask_sub & (c_all_z <= 0.0)
        hi = mask_sub & (c_all_z > 0.5)
        p_lo = float(np.mean(det_all[lo]))
        p_hi = float(np.mean(det_all[hi]))
        dc = float(np.mean(c_all_z[hi]) - np.mean(c_all_z[lo]))
        slope_lin = (p_hi / max(p_lo, 1e-6) - 1.0) / max(dc, 1e-6)

        x_clip_all = 3.0 * np.tanh(c_all_z / 3.0)
        xs, ln_ps = [], []
        for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
            sel = mask_sub & (c_all_z > b0) & (c_all_z <= b1)
            xs.append(float(np.mean(x_clip_all[sel])))
            p_b = float(np.mean(det_all[sel]))
            ratio_b = p_b / max(p_lo, 1e-6)
            ln_ps.append(0.5 * math.log(max(2.0 * ratio_b - 1.0, 0.05)))
        xs_a = np.asarray(xs, dtype=np.float64)
        ys_a = np.asarray(ln_ps, dtype=np.float64)
        coef = np.linalg.solve(np.column_stack([np.ones(3), xs_a, xs_a**2]), ys_a)
        return slope_lin, float(coef[2])

    slope_det, quad_det = _fit_det_lin_quad(np.ones(len(c_all_z), dtype=bool))
    jk_d_lin, jk_d_quad = [], []
    for ti in ut:
        sl, qd = _fit_det_lin_quad(tiles_all != ti)
        jk_d_lin.append(sl)
        jk_d_quad.append(qd)
    jk_d_lin_a = np.asarray(jk_d_lin, dtype=np.float64)
    jk_d_quad_a = np.asarray(jk_d_quad, dtype=np.float64)
    sigma_cn_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_d_lin_a - np.mean(jk_d_lin_a)) ** 2))))
    sigma_cn2_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_d_quad_a - np.mean(jk_d_quad_a)) ** 2))))

    scale_30 = math.sqrt(float(n_tiles_ref) / 30.0)
    return {
        "n_tiles_ref": n_tiles_ref,
        "empirical_cm": float(slope_m),
        "sigma_cm_30tiles": float(sigma_cm_18 * scale_30),
        "empirical_cm2": float(quad_m),
        "sigma_cm2_30tiles": float(sigma_cm2_18 * scale_30),
        "empirical_cn": float(slope_det),
        "sigma_cn_30tiles": float(sigma_cn_18 * scale_30),
        "empirical_cn2": float(quad_det),
        "sigma_cn2_30tiles": float(sigma_cn2_18 * scale_30),
    }


def degrade_unions_mask_and_noise(
    sky: HealpixSkyConditions, target_nside: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    npix_hi = hp.nside2npix(int(sky.nside))
    npix_lo = hp.nside2npix(int(target_nside))
    ratio = (int(sky.nside) // int(target_nside)) ** 2

    mask_hi_nest = hp.reorder(np.asarray(sky.footprint_mask, dtype=np.float64), r2n=True)
    ivar1_hi = np.zeros(npix_hi, dtype=np.float64)
    ivar2_hi = np.zeros(npix_hi, dtype=np.float64)
    fp_hi = sky.footprint_pixels
    ivar1_hi[fp_hi] = 1.0 / np.maximum(np.asarray(sky.maps["sigma_e1_pix"][fp_hi], dtype=np.float64) ** 2, 1e-12)
    ivar2_hi[fp_hi] = 1.0 / np.maximum(np.asarray(sky.maps["sigma_e2_pix"][fp_hi], dtype=np.float64) ** 2, 1e-12)

    frac_lo = hp.reorder(mask_hi_nest.reshape(npix_lo, ratio).mean(axis=1), n2r=True)
    ivar1_lo = hp.reorder(hp.reorder(ivar1_hi, r2n=True).reshape(npix_lo, ratio).sum(axis=1), n2r=True)
    ivar2_lo = hp.reorder(hp.reorder(ivar2_hi, r2n=True).reshape(npix_lo, ratio).sum(axis=1), n2r=True)

    mask_lo = (frac_lo >= 0.5).astype(np.float64)
    fp_lo = np.flatnonzero(mask_lo > 0.5).astype(np.int64)
    sig_e1_bin = np.sqrt(float(N_SRC_BINS) / np.maximum(ivar1_lo[fp_lo], 1e-12))
    sig_e2_bin = np.sqrt(float(N_SRC_BINS) / np.maximum(ivar2_lo[fp_lo], 1e-12))
    pix_deg2 = float(hp.nside2pixarea(target_nside, degrees=True))
    area_unions_deg2 = float(fp_lo.size * pix_deg2)

    theta_fp, _ = hp.pix2ang(target_nside, fp_lo)
    dec_fp = 90.0 - np.rad2deg(theta_fp)
    dec_cut = float(np.percentile(dec_fp, 100.0 * (1.0 - DESI_OVERLAP_FRAC)))
    mask_lens = np.zeros(npix_lo, dtype=np.float64)
    lens_pix = fp_lo[dec_fp >= dec_cut]
    mask_lens[lens_pix] = 1.0
    area_overlap_deg2 = float(lens_pix.size * pix_deg2)

    vx, vy, vz = hp.pix2vec(target_nside, lens_pix)
    los_vec = np.array([float(np.mean(vx)), float(np.mean(vy)), float(np.mean(vz))], dtype=np.float64)
    los_vec /= max(float(np.linalg.norm(los_vec)), 1e-12)
    return mask_lo, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, los_vec, area_unions_deg2, area_overlap_deg2


def compute_lens_shot_noise_std(cosmo: theory.Cosmology, nside: int) -> np.ndarray:
    pix_sr = float(hp.nside2pixarea(nside, degrees=False))
    stds = []
    for spec in LENS_BINS_SPEC:
        chi_lo = float(theory.comoving_distance(cosmo, jnp.asarray(spec["z_lo"])))
        chi_hi = float(theory.comoving_distance(cosmo, jnp.asarray(spec["z_hi"])))
        v_pix = (pix_sr / 3.0) * (chi_hi**3 - chi_lo**3)
        n_gal_pix = max(spec["nbar_3d"] * v_pix, 1.0)
        stds.append(1.0 / math.sqrt(n_gal_pix))
    return np.asarray(stds, dtype=np.float64)


def kappa_to_shear_maps(
    kappa_bins: jax.Array, *, nside: int, lmax: int, nthreads: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    ell_idx, _ = hp.Alm.getlm(int(lmax))
    ell = np.asarray(ell_idx, dtype=np.float64)
    num = np.where(ell >= 2.0, (ell + 2.0) * (ell - 1.0), 0.0)
    den = np.where(ell >= 2.0, ell * (ell + 1.0), 1.0)
    factor = jnp.asarray(np.where(ell >= 2.0, -np.sqrt(num / den), 0.0), dtype=jnp.float64)
    zeros_b = jnp.zeros(len(ell_idx), dtype=jnp.complex128)
    g1_list, g2_list = [], []
    for b in range(kappa_bins.shape[0]):
        alm_k = sht.map2alm(kappa_bins[b].astype(jnp.float64), lmax=lmax, spin=0, nthreads=nthreads)
        eb = jnp.stack([alm_k * factor, zeros_b], axis=0)
        qu = sht.alm2map(eb, nside=nside, lmax=lmax, spin=2, nthreads=nthreads)
        g1_list.append(QSIGN * np.asarray(qu[0], dtype=np.float64))
        g2_list.append(USIGN * np.asarray(qu[1], dtype=np.float64))
    return np.stack(g1_list, axis=0), np.stack(g2_list, axis=0)


def measure_2d_vector(
    e1_fp: np.ndarray,
    e2_fp: np.ndarray,
    dg_obs: np.ndarray,
    *,
    fp: np.ndarray,
    nside: int,
    lmax: int,
    mask_src_j: jax.Array,
    mask_lens_j: jax.Array,
    int_pix: np.ndarray,
    nbrs: np.ndarray,
    sigma_refs: np.ndarray,
    nthreads: int = 1,
) -> np.ndarray:
    """Compute the 146-D 2D mock vector: [kk(30), gg(8), gk(24), peaks(27), pdf(27), st(18), cross_b2pt(12)]."""
    npix = hp.nside2npix(int(nside))
    fp_j = jnp.asarray(fp, dtype=jnp.int32)
    kap_list = []
    for b in range(N_SRC_BINS):
        q_map = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * jnp.asarray(e1_fp[b], dtype=jnp.float64))
        u_map = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * jnp.asarray(e2_fp[b], dtype=jnp.float64))
        kap_list.append(beyond2pt.shear_to_kappa_e(q_map, u_map, nside=nside, lmax=lmax, nthreads=nthreads))
    kap_maps = jnp.stack(kap_list, axis=0)

    s = beyond2pt.tomographic_beyond2pt_summary(
        kap_maps,
        nside=nside,
        lmax=lmax,
        interior_pixels=int_pix,
        neighbor_indices=nbrs,
        mask=mask_src_j,
        theta_scales_arcmin=THETA_SCALES,
        ell_edges=ELL_EDGES_KK,
        peak_bin_edges=PEAK_BIN_EDGES,
        pdf_bin_edges=PDF_BIN_EDGES,
        sigma_refs=sigma_refs,
        filter_type="map",
        temperature=0.08,
        bandwidth=0.18,
        nthreads=nthreads,
    )
    cl_gg, cl_gk = beyond2pt.tomographic_3x2pt_spectra(
        kap_maps,
        jnp.asarray(dg_obs, dtype=jnp.float64),
        lmax=lmax,
        mask_lens=mask_lens_j,
        mask_src=mask_src_j,
        ell_edges_gg=ELL_EDGES_GG,
        ell_edges_gk=ELL_EDGES_GK,
        nthreads=nthreads,
    )

    v_kk = np.asarray(s.cl_binned, dtype=np.float64).ravel()  # 30
    v_gg = np.asarray(cl_gg, dtype=np.float64).ravel()  # 8
    v_gk = np.asarray(cl_gk, dtype=np.float64).ravel()  # 24
    v_pk = np.asarray(s.peak_counts, dtype=np.float64).ravel()  # 27
    v_pdf = np.concatenate(
        [np.asarray(s.moments, dtype=np.float64)[:, :, 1:3].ravel(), np.asarray(s.pdf_bins, dtype=np.float64)[:, :, 2].ravel()]
    )  # 27
    v_st = np.concatenate([np.asarray(s.st_s1, dtype=np.float64).ravel(), np.asarray(s.st_s2, dtype=np.float64).ravel()])  # 18
    cmom = np.asarray(s.cross_moments, dtype=np.float64)
    cst = np.asarray(s.cross_st_s1, dtype=np.float64)
    v_cross = np.concatenate([(0.5 * (cmom[:, :2, 0] + cmom[:, :2, 1])).ravel(), cst[:, :2].ravel()])  # 12
    return np.concatenate([v_kk, v_gg, v_gk, v_pk, v_pdf, v_st, v_cross])  # 146


def pm_redshift_space_multipoles_nonlinear(
    cosmo: theory.Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    z_eff: float,
    los_vec: jax.Array,
    b1: float,
    b2: float,
    bs2: float,
    k_edges: np.ndarray,
    nbar_3d: float,
    key: jax.Array,
    n_steps: int = 6,
    mesh_factor: int = 2,
) -> jax.Array:
    """3D redshift-space galaxy P_0(k), P_2(k) with field-level quadratic + tidal bias (b2, bs2)."""
    n_part = int(delta.shape[0])
    ng = n_part
    a_final = 1.0 / (1.0 + float(z_eff))
    bg = nbody.background(cosmo)

    x, p = nbody.pm_particles(
        cosmo, delta, box_size=float(box_size), a_final=a_final,
        a_init=0.1, n_steps=int(n_steps), mesh_factor=int(mesh_factor),
    )
    los = jnp.asarray(los_vec, dtype=x.dtype)
    los = los / jnp.maximum(jnp.linalg.norm(los), 1e-12)
    e_a = bg.at(bg.e, jnp.asarray(a_final, dtype=jnp.float64))
    denom = jnp.asarray(a_final * a_final, dtype=x.dtype) * e_a.astype(x.dtype)
    ds_par = jnp.sum(p * los[None, :], axis=-1) / denom
    x_rsd = x + ds_par[:, None] * los[None, :]

    cell = float(box_size) / ng
    ones = jnp.ones(x.shape[0], dtype=x.dtype)
    mean_per_cell = jnp.asarray((n_part / ng) ** 3, dtype=x.dtype)
    rho_real = nbody._cic_paint(x, ones, ng, cell).reshape(ng, ng, ng) / mean_per_cell - 1.0
    rho_rsd = nbody._cic_paint(x_rsd, ones, ng, cell).reshape(ng, ng, ng) / mean_per_cell - 1.0

    # Quadratic bias delta^2 - <delta^2>
    rho_sq = rho_real * rho_real
    delta_sq = rho_sq - jnp.mean(rho_sq)

    # Tidal tensor s^2 = sum_{ij} (K_{ij} delta)^2 - (1/3) delta^2 via 3D FFT
    dk_m = jnp.fft.rfftn(rho_real.astype(jnp.float32))
    kx = (2.0 * math.pi * jnp.fft.fftfreq(ng, d=cell)).astype(jnp.float32)
    ky = (2.0 * math.pi * jnp.fft.fftfreq(ng, d=cell)).astype(jnp.float32)
    kz = (2.0 * math.pi * jnp.fft.rfftfreq(ng, d=cell)).astype(jnp.float32)
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    inv_k2 = jnp.where(k2 > 0.0, 1.0 / jnp.where(k2 > 0.0, k2, 1.0), 0.0)
    k_vecs = [kx[:, None, None], ky[None, :, None], kz[None, None, :]]
    s2 = jnp.zeros_like(rho_real)
    for i in range(3):
        for j in range(i, 3):
            fac = k_vecs[i] * k_vecs[j] * inv_k2 - (1.0 / 3.0 if i == j else 0.0)
            s_ij = jnp.fft.irfftn(dk_m * fac, s=(ng, ng, ng))
            s2 = s2 + (1.0 if i == j else 2.0) * (s_ij * s_ij)
    s2_c = s2 - jnp.mean(s2)

    delta_g = (
        (jnp.asarray(b1, dtype=x.dtype) - 1.0) * rho_real
        + rho_rsd
        + 0.5 * jnp.asarray(b2, dtype=x.dtype) * delta_sq
        + jnp.asarray(bs2, dtype=x.dtype) * s2_c
    )

    p_shot = 1.0 / float(nbar_3d)
    sig_cell = math.sqrt(p_shot / (cell**3))
    delta_g = delta_g + jnp.asarray(sig_cell, dtype=x.dtype) * jax.random.normal(key, (ng, ng, ng), dtype=x.dtype)

    dk = jnp.fft.rfftn(delta_g.astype(jnp.float64))
    kx64 = 2.0 * math.pi * jnp.fft.fftfreq(ng, d=cell)
    ky64 = 2.0 * math.pi * jnp.fft.fftfreq(ng, d=cell)
    kz64 = 2.0 * math.pi * jnp.fft.rfftfreq(ng, d=cell)
    w_cic = jnp.maximum(
        um._cic_window_1d(kx64, cell)[:, None, None]
        * um._cic_window_1d(ky64, cell)[None, :, None]
        * um._cic_window_1d(kz64, cell)[None, None, :],
        1e-3,
    )
    dk_deconv = dk / w_cic
    pk_3d = ((float(box_size) ** 3) / (float(ng) ** 6)) * (jnp.abs(dk_deconv) ** 2)

    mult_z = jnp.full(kz64.shape, 2.0, dtype=jnp.float64).at[0].set(1.0)
    if ng % 2 == 0:
        mult_z = mult_z.at[-1].set(1.0)
    mult = jnp.broadcast_to(mult_z[None, None, :], pk_3d.shape)

    k_mag = jnp.sqrt(kx64[:, None, None] ** 2 + ky64[None, :, None] ** 2 + kz64[None, None, :] ** 2)
    los64 = los.astype(jnp.float64)
    k_dot_los = kx64[:, None, None] * los64[0] + ky64[None, :, None] * los64[1] + kz64[None, None, :] * los64[2]
    mu = jnp.where(k_mag > 0.0, k_dot_los / jnp.where(k_mag > 0.0, k_mag, 1.0), 0.0)
    l2 = 0.5 * (3.0 * mu * mu - 1.0)

    k_ed = jnp.asarray(k_edges, dtype=jnp.float64)
    n_k = k_ed.size - 1
    p0_list, p2_list = [], []
    for b in range(n_k):
        in_bin = (k_mag >= k_ed[b]) & (k_mag < k_ed[b + 1])
        w_b = mult * in_bin.astype(jnp.float64)
        w_sum = jnp.maximum(jnp.sum(w_b), 1.0)
        p0_list.append(jnp.sum(w_b * pk_3d) / w_sum - p_shot)
        p2_list.append(5.0 * jnp.sum(w_b * pk_3d * l2) / w_sum)
    return jnp.concatenate([jnp.stack(p0_list), jnp.stack(p2_list)], axis=0)


def inject_megacam_sparse_psf_residual(
    e1_fp: np.ndarray,
    e2_fp: np.ndarray,
    fg_fp: np.ndarray,
    fg_std: float,
    *,
    fp_lo: np.ndarray,
    nside: int,
    lmax: int,
    nthreads: int,
    rng: np.random.Generator,
    sigma_psf: float = 0.0085,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject realistic MegaCam <5' sparse-star PSF interpolation residual leakage into mock shear."""
    ell_idx, m_idx = hp.Alm.getlm(lmax)
    ell = ell_idx.astype(np.float64)
    # Small-scale (< 5') bandpass centered around ell ~ 750 (Delta Burst 7 / River 1 Wave 4 regime)
    bp = np.exp(-0.5 * ((ell - 750.0) / 180.0) ** 2) * (ell >= 350.0)
    # Generate coherent E + B PSF residual field shared across tomographic bins (focal-plane systematic)
    n_alm = ell.size
    re_e = rng.normal(0.0, 1.0, size=n_alm) * bp
    im_e = np.where(m_idx == 0, 0.0, rng.normal(0.0, 1.0, size=n_alm) * bp)
    re_b = rng.normal(0.0, 1.0, size=n_alm) * bp * 0.7
    im_b = np.where(m_idx == 0, 0.0, rng.normal(0.0, 1.0, size=n_alm) * bp * 0.7)
    alm_e = jnp.asarray(re_e + 1j * im_e)
    alm_b = jnp.asarray(re_b + 1j * im_b)
    q_psf, u_psf = sht.alm2map(jnp.stack([alm_e, alm_b], axis=0), nside=nside, lmax=lmax, spin=2, nthreads=nthreads)
    p1 = np.asarray(QSIGN * q_psf, dtype=np.float64)[fp_lo]
    p2 = np.asarray(USIGN * u_psf, dtype=np.float64)[fp_lo]
    rms = math.sqrt(0.5 * (float(np.var(p1)) + float(np.var(p2))))
    mod = 1.0 + 0.20 * np.clip(fg_fp / max(fg_std, 1e-12), -2.5, 2.5)
    p1 = p1 * (sigma_psf / max(rms, 1e-12)) * mod
    p2 = p2 * (sigma_psf / max(rms, 1e-12)) * mod
    # Faint higher-z bins experience slightly stronger PSF leakage (~1.0, 1.15, 1.30)
    bin_scales = np.array([1.0, 1.15, 1.30], dtype=np.float64)[:, None]
    return e1_fp + bin_scales * p1[None, :], e2_fp + bin_scales * p2[None, :]


def _atomic_save_npz(tmp_dir: Path, final_path: Path, **arrays) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"{final_path.stem}_{int(time.time() * 1e6)}.npz"
    np.savez_compressed(tmp_file, **arrays)
    shutil.move(str(tmp_file), str(final_path))


def _sample_nuis_thetas(rng: np.random.Generator, cosmo_pts: np.ndarray, balrog_cal: dict) -> np.ndarray:
    n_tot = cosmo_pts.shape[0]
    a_ia = np.clip(rng.normal(0.50, 0.50, size=n_tot), -1.5, 2.5)
    eta_ia = np.clip(rng.normal(0.0, 1.0, size=n_tot), -3.0, 3.0)
    b1_0 = np.clip(rng.normal(1.35, 0.20, size=n_tot), 0.75, 2.00)
    b1_1 = np.clip(rng.normal(1.85, 0.25, size=n_tot), 1.10, 2.60)
    c_m = rng.normal(balrog_cal["empirical_cm"], balrog_cal["sigma_cm_30tiles"], size=n_tot)
    c_n = rng.normal(balrog_cal["empirical_cn"], balrog_cal["sigma_cn_30tiles"], size=n_tot)
    c_m2 = rng.normal(balrog_cal["empirical_cm2"], balrog_cal["sigma_cm2_30tiles"], size=n_tot)
    c_n2 = rng.normal(balrog_cal["empirical_cn2"], balrog_cal["sigma_cn2_30tiles"], size=n_tot)
    dz_src = np.clip(rng.normal(0.0, 0.015, size=(n_tot, N_SRC_BINS)), -0.06, 0.06)
    dz_lens = np.clip(rng.normal(0.0, 0.005, size=(n_tot, N_LENS_BINS)), -0.02, 0.02)
    return np.column_stack([
        cosmo_pts, a_ia, eta_ia, b1_0, b1_1, c_m, c_n, c_m2, c_n2, dz_src, dz_lens
    ])


def run_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)

    print(f"[PREP] Loading UNIONS v2.0.0 mask & noise (strictly blind) -> nside={nside}...")
    sky = HealpixSkyConditions.from_unions_maps_npz(MAPS_NPZ_PATH)
    assert not any(k in sky.maps for k in ("we1", "we2", "e1", "e2", "g1", "g2")), "BLINDING VIOLATION!"
    mask_src, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, los_vec, area_unions, area_overlap = (
        degrade_unions_mask_and_noise(sky, target_nside=nside)
    )
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp_lo)
    z_grid, nz_src, z_src_means, nz_lens, z_lens_means = make_unions_source_and_lens_nz()
    balrog_cal = calibrate_balrog_quadratic_priors_from_18tiles()

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    lens_shot_std = compute_lens_shot_noise_std(cosmo_fid, nside)
    chi_edges = np.linspace(200.0, 5100.0, n_shells + 1)

    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)

    @jax.jit
    def _run_pm(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        return nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )

    lat0 = jax.random.normal(jax.random.key(args.seed), (n_part, n_part, n_part), dtype=jnp.float32)
    sh0 = _run_pm(lat0)
    kap_cal, fg_cal = beyond2pt.nbody_tomographic_convergence(
        cosmo_fid, sh0, chi_edges, z_grid, nz_src, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
    )
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 999)
    g1_c, g2_c = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    n1_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
    n2_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]
    npix = hp.nside2npix(nside)
    fp_j = jnp.asarray(fp_lo, dtype=jnp.int32)
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    ell_idx_cal, _ = hp.Alm.getlm(lmax)
    sigma_refs = np.zeros((N_SRC_BINS, len(THETA_SCALES)), dtype=np.float64)
    for b in range(N_SRC_BINS):
        q = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * jnp.asarray(g1_c[b, fp_lo] + n1_c[b]))
        u = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * jnp.asarray(g2_c[b, fp_lo] + n2_c[b]))
        ke_b = beyond2pt.shear_to_kappa_e(q, u, nside=nside, lmax=lmax, nthreads=args.nthreads)
        alm_b = sht.map2alm(ke_b * mask_src_j, lmax=lmax, spin=0, nthreads=args.nthreads)
        for s_idx, th in enumerate(THETA_SCALES):
            bm = beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0)
            sm_map = sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            sigma_refs[b, s_idx] = float(jnp.std(sm_map[int_pix]))

    # 1) Exact Wave 9 3,600 nuisance-varied suite (3,000 train + 300 val + 300 test)
    lo = np.array([SBI_PRIOR_BOUNDS[0][0], SBI_PRIOR_BOUNDS[1][0]], dtype=np.float64)
    hi = np.array([SBI_PRIOR_BOUNDS[0][1], SBI_PRIOR_BOUNDS[1][1]], dtype=np.float64)
    sampler_nuis = qmc.Sobol(d=2, scramble=True, seed=args.seed + 4026)
    u_nuis_tv = sampler_nuis.random(N_NUIS_TRAIN + N_NUIS_VAL)
    rng_nuis = np.random.default_rng(args.seed + 4027)
    u_nuis_tv = u_nuis_tv[rng_nuis.permutation(u_nuis_tv.shape[0])]
    u_nuis_te = rng_nuis.uniform(0.0, 1.0, size=(N_NUIS_TEST, 2))
    cosmo_nuis = lo[None, :] + np.concatenate([u_nuis_tv, u_nuis_te], axis=0) * (hi - lo)[None, :]
    nuis_suite_thetas = _sample_nuis_thetas(rng_nuis, cosmo_nuis, balrog_cal)

    # 2) Wave 10 4x100 = 400 out-of-prior misspecification stress suite (independent test draws)
    rng_mis = np.random.default_rng(args.seed + 8026)
    # Draw interior-biased cosmology points ([0.72, 0.86] x [0.255, 0.375]) so posterior shifts aren't clipped by box edges
    lo_m = np.array([0.72, 0.255], dtype=np.float64)
    hi_m = np.array([0.86, 0.375], dtype=np.float64)
    cosmo_mis = lo_m[None, :] + rng_mis.uniform(0.0, 1.0, size=(N_MISSPEC_TOTAL, 2)) * (hi_m - lo_m)[None, :]
    misspec_thetas = _sample_nuis_thetas(rng_mis, cosmo_mis, balrog_cal)
    misspec_mode_ids = np.repeat(np.arange(len(MISSPEC_MODES), dtype=np.int32), N_PER_MISSPEC)

    _atomic_save_npz(
        Path(args.tmp_dir),
        Path(args.shard_dir) / "prep.npz",
        mask_src=mask_src,
        mask_lens=mask_lens,
        fp_lo=fp_lo,
        sig_e1_bin=sig_e1_bin,
        sig_e2_bin=sig_e2_bin,
        los_vec=los_vec,
        int_pix=int_pix,
        nbrs=nbrs,
        z_grid=z_grid,
        nz_src=nz_src,
        z_src_means=np.asarray(z_src_means),
        nz_lens=nz_lens,
        z_lens_means=np.asarray(z_lens_means),
        lens_shot_std=lens_shot_std,
        chi_edges=chi_edges,
        sigma_refs=sigma_refs,
        fg_std=np.asarray(fg_std),
        area_unions=np.asarray(area_unions),
        area_overlap=np.asarray(area_overlap),
        balrog_cal_json=np.asarray(json.dumps(balrog_cal)),
        nuis_suite_thetas=nuis_suite_thetas,
        misspec_thetas=misspec_thetas,
        misspec_mode_ids=misspec_mode_ids,
    )
    print(f"[PREP] Saved {Path(args.shard_dir) / 'prep.npz'} ({time.time() - t0:.1f}s)")


def run_mock_suite_shard(args: argparse.Namespace, suite: str) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")
    mask_src = prep["mask_src"]
    mask_lens = prep["mask_lens"]
    fp_lo = prep["fp_lo"]
    sig_e1_bin = prep["sig_e1_bin"]
    sig_e2_bin = prep["sig_e2_bin"]
    los_vec = prep["los_vec"]
    int_pix = prep["int_pix"]
    nbrs = prep["nbrs"]
    z_grid = prep["z_grid"]
    nz_src_fid = prep["nz_src"]
    nz_lens_fid = prep["nz_lens"]
    lens_shot_std = prep["lens_shot_std"]
    chi_edges = prep["chi_edges"]
    sigma_refs = prep["sigma_refs"]
    fg_std = float(prep["fg_std"])

    if suite == "nuis_suite":
        thetas_all = prep["nuis_suite_thetas"]
        mode_ids_all = None
        seed_base = 2_000_000  # exact Wave 9 match
    elif suite == "misspec_suite":
        thetas_all = prep["misspec_thetas"]
        mode_ids_all = prep["misspec_mode_ids"]
        seed_base = 3_000_000
    else:
        raise ValueError(f"Unknown suite: {suite}")

    shard_id = int(args.shard_id)
    n_per_shard = int(args.n_per_shard)
    i0 = shard_id * n_per_shard
    i1 = min(i0 + n_per_shard, thetas_all.shape[0])
    n_loc = i1 - i0
    if n_loc <= 0:
        print(f"[{suite.upper()} shard {shard_id:03d}] Empty slice [{i0}:{i1}], skipping.")
        return

    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    mask_lens_j = jnp.asarray(mask_lens, dtype=jnp.float64)
    lens_pix = np.flatnonzero(mask_lens > 0.5)
    npix = hp.nside2npix(nside)
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    los_j = jnp.asarray(los_vec, dtype=jnp.float32)

    @jax.jit
    def _run_pm_linear(lat, omega_m, sigma_8, b1_0, b1_1, shot_key0, shot_key1):
        c = theory.Cosmology(
            omega_m=omega_m, omega_b=0.049, h=FIDUCIAL_THETA["h"], n_s=FIDUCIAL_THETA["n_s"],
            sigma_8=sigma_8, A_s=None, w0=FIDUCIAL_THETA["w_0"], m_nu=FIDUCIAL_THETA["m_nu"],
        )
        pk = theory.linear_matter_power(c, k_lin, 0.0)
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk)
        shells = nbody.pm_shells(
            c, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )
        _, p0_0, p2_0 = um.pm_redshift_space_multipoles(
            c, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"],
            los_vec=los_j, b1=b1_0, k_edges=K_EDGES_3D,
            nbar_3d=LENS_BINS_SPEC[0]["nbar_3d"], key=shot_key0, n_steps=6, mesh_factor=2,
        )
        _, p0_1, p2_1 = um.pm_redshift_space_multipoles(
            c, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"],
            los_vec=los_j, b1=b1_1, k_edges=K_EDGES_3D,
            nbar_3d=LENS_BINS_SPEC[1]["nbar_3d"], key=shot_key1, n_steps=6, mesh_factor=2,
        )
        return shells, jnp.concatenate([p0_0, p2_0, p0_1, p2_1], axis=0)

    @jax.jit
    def _run_pm_nonlinear_b2(lat, omega_m, sigma_8, b1_0, b1_1, shot_key0, shot_key1):
        c = theory.Cosmology(
            omega_m=omega_m, omega_b=0.049, h=FIDUCIAL_THETA["h"], n_s=FIDUCIAL_THETA["n_s"],
            sigma_8=sigma_8, A_s=None, w0=FIDUCIAL_THETA["w_0"], m_nu=FIDUCIAL_THETA["m_nu"],
        )
        pk = theory.linear_matter_power(c, k_lin, 0.0)
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk)
        shells = nbody.pm_shells(
            c, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )
        pk0 = pm_redshift_space_multipoles_nonlinear(
            c, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"],
            los_vec=los_j, b1=b1_0, b2=LENS_BINS_SPEC[0]["b2"], bs2=LENS_BINS_SPEC[0]["bs2"],
            k_edges=K_EDGES_3D, nbar_3d=LENS_BINS_SPEC[0]["nbar_3d"], key=shot_key0,
        )
        pk1 = pm_redshift_space_multipoles_nonlinear(
            c, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"],
            los_vec=los_j, b1=b1_1, b2=LENS_BINS_SPEC[1]["b2"], bs2=LENS_BINS_SPEC[1]["bs2"],
            k_edges=K_EDGES_3D, nbar_3d=LENS_BINS_SPEC[1]["nbar_3d"], key=shot_key1,
        )
        return shells, jnp.concatenate([pk0, pk1], axis=0)

    thetas_loc = thetas_all[i0:i1]
    vecs_2d = np.zeros((n_loc, 146), dtype=np.float64)
    vecs_3d = np.zeros((n_loc, 4 * N_K_3D), dtype=np.float64)

    for loc_i in range(n_loc):
        g_idx = i0 + loc_i
        row = thetas_loc[loc_i]
        mode_name = MISSPEC_MODES[int(mode_ids_all[g_idx])] if mode_ids_all is not None else "in_dist"

        s8_i, om_i = float(row[0]), float(row[1])
        sig8_i = s8_i / math.sqrt(om_i / 0.3)
        c_i = make_cosmo(s8_i, om_i, FIDUCIAL_THETA["h"], FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"])
        a_ia_i, eta_ia_i = float(row[2]), float(row[3])
        b1_0_i, b1_1_i = float(row[4]), float(row[5])
        cm_i, cn_i, cm2_i, cn2_i = float(row[6]), float(row[7]), float(row[8]), float(row[9])
        nz_src_i = shift_nz_bins(z_grid, nz_src_fid, row[10:13])
        nz_lens_i = shift_nz_bins(z_grid, nz_lens_fid, row[13:15])

        if mode_name == "catastrophic_photoz":
            nz_src_i, nz_lens_i = inject_catastrophic_photoz_outliers(z_grid, nz_src_i, nz_lens_i, f_out=0.05)

        lat = jax.random.normal(jax.random.key(args.seed + seed_base + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sk0 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx + 1)

        if mode_name == "nonlinear_bias_b2":
            shells, pk3d_vec = _run_pm_nonlinear_b2(
                lat, jnp.asarray(om_i), jnp.asarray(sig8_i), jnp.asarray(b1_0_i), jnp.asarray(b1_1_i), sk0, sk1
            )
        else:
            shells, pk3d_vec = _run_pm_linear(
                lat, jnp.asarray(om_i), jnp.asarray(sig8_i), jnp.asarray(b1_0_i), jnp.asarray(b1_1_i), sk0, sk1
            )

        a_bar_use = 0.35 if mode_name == "baryons_agn" else 0.0
        kap, fg = beyond2pt.nbody_tomographic_convergence(
            c_i, shells, chi_edges, z_grid, nz_src_i,
            a_ia=a_ia_i, eta_ia=eta_ia_i, a_bar=a_bar_use, k_bar_hmpc=0.30,
            nside=nside, lmax=lmax, nthreads=args.nthreads,
        )
        if mode_name == "nonlinear_bias_b2":
            # Field-level 2D quadratic galaxy bias on projected shells
            sh_sq = shells * shells
            sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)
            dg_lin = beyond2pt.nbody_lens_overdensity(c_i, shells, chi_edges, z_grid, nz_lens_i, b1=(b1_0_i, b1_1_i))
            dg_q = beyond2pt.nbody_lens_overdensity(
                c_i, sh_nl, chi_edges, z_grid, nz_lens_i,
                b1=(0.5 * LENS_BINS_SPEC[0]["b2"], 0.5 * LENS_BINS_SPEC[1]["b2"]),
            )
            dg = dg_lin + dg_q
        else:
            dg = beyond2pt.nbody_lens_overdensity(c_i, shells, chi_edges, z_grid, nz_lens_i, b1=(b1_0_i, b1_1_i))

        g1, g2 = kappa_to_shear_maps(kap, nside=nside, lmax=lmax, nthreads=args.nthreads)
        rng = np.random.default_rng(args.seed + seed_base + 600_000 + g_idx)
        n1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        n2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

        cr = beyond2pt.BalrogCrowdingParams(c_m=cm_i, c_n=cn_i, c_m2=cm2_i, c_n2=cn2_i)
        fg_fp = np.asarray(fg[fp_lo], dtype=np.float64)
        e1_j, e2_j = beyond2pt.apply_balrog_crowding(
            jnp.asarray(g1[:, fp_lo]), jnp.asarray(g2[:, fp_lo]),
            jnp.asarray(n1), jnp.asarray(n2),
            jnp.asarray(fg_fp), cr, crowding_std=fg_std,
        )
        e1_fp, e2_fp = np.asarray(e1_j, dtype=np.float64), np.asarray(e2_j, dtype=np.float64)

        if mode_name == "megacam_sparse_psf":
            e1_fp, e2_fp = inject_megacam_sparse_psf_residual(
                e1_fp, e2_fp, fg_fp, fg_std,
                fp_lo=fp_lo, nside=nside, lmax=lmax, nthreads=args.nthreads, rng=rng, sigma_psf=0.0085,
            )

        dg_obs = np.asarray(dg, dtype=np.float64).copy()
        for lb in range(N_LENS_BINS):
            noise_l = np.zeros(npix, dtype=np.float64)
            noise_l[lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)
            dg_obs[lb] += noise_l

        vecs_2d[loc_i] = measure_2d_vector(
            e1_fp, e2_fp, dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix=int_pix,
            nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
        )
        vecs_3d[loc_i] = np.asarray(pk3d_vec, dtype=np.float64)
        if (loc_i + 1) % 10 == 0 or (loc_i + 1) == n_loc:
            print(f"[{suite.upper()} shard {shard_id:03d}] {loc_i + 1}/{n_loc} ({time.time() - t0:.1f}s)")

    out_path = shard_dir / f"{suite}_shard_{shard_id:03d}.npz"
    save_kw = {"thetas": thetas_loc, "vecs_2d": vecs_2d, "vecs_3d": vecs_3d}
    if mode_ids_all is not None:
        save_kw["mode_ids"] = mode_ids_all[i0:i1]
    _atomic_save_npz(Path(args.tmp_dir), out_path, **save_kw)
    print(f"[{suite.upper()} shard {shard_id:03d}] Saved {out_path} ({time.time() - t0:.1f}s)")


def _extract_probe_features(
    d_all: np.ndarray,
    d_mean: np.ndarray,
    b_moped: np.ndarray,
    std_ref: np.ndarray,
    include_b2pt: bool,
) -> np.ndarray:
    diff = d_all - d_mean[None, :]
    t_moped = diff @ b_moped.T
    z_all = diff / np.maximum(std_ref[None, :], 1e-30)
    f_kk = np.sqrt(np.mean(z_all[:, :30] ** 2, axis=1, keepdims=True))
    f_gk = np.sqrt(np.mean(z_all[:, 30:54] ** 2, axis=1, keepdims=True))
    if include_b2pt:
        f_b2 = np.sqrt(np.mean(z_all[:, 54:138] ** 2, axis=1, keepdims=True))
        f_3d = np.sqrt(np.mean(z_all[:, 138:] ** 2, axis=1, keepdims=True))
        return np.concatenate([t_moped, f_kk, f_gk, f_b2, f_3d], axis=1)
    f_3d = np.sqrt(np.mean(z_all[:, 54:] ** 2, axis=1, keepdims=True))
    return np.concatenate([t_moped, f_kk, f_gk, f_3d], axis=1)


def _fit_binned_cosmo_cov_2d_moped(
    th_cosmo_tr: np.ndarray,
    m_tr: np.ndarray,
    n_bins_1d: int = 3,
) -> tuple[sm.PolynomialMeanEmulator, sm.CosmologyCovarianceEmulator]:
    """Fit nuisance-marginalized 2D MOPED mean + smooth SPD C(theta) strictly on training mocks."""
    mean_emu = sm.PolynomialMeanEmulator.fit(th_cosmo_tr, m_tr, degree=2, ridge=1e-4)
    resid = m_tr - mean_emu.predict(th_cosmo_tr)
    s8_edges = np.quantile(th_cosmo_tr[:, 0], np.linspace(0.0, 1.0, n_bins_1d + 1))
    om_edges = np.quantile(th_cosmo_tr[:, 1], np.linspace(0.0, 1.0, n_bins_1d + 1))
    s8_edges[-1] += 1e-6
    om_edges[-1] += 1e-6

    anc_th, anc_cov = [], []
    for i in range(n_bins_1d):
        for j in range(n_bins_1d):
            sel = (
                (th_cosmo_tr[:, 0] >= s8_edges[i]) & (th_cosmo_tr[:, 0] < s8_edges[i + 1])
                & (th_cosmo_tr[:, 1] >= om_edges[j]) & (th_cosmo_tr[:, 1] < om_edges[j + 1])
            )
            anc_th.append(np.mean(th_cosmo_tr[sel], axis=0))
            anc_cov.append(np.cov(resid[sel], rowvar=False))
    cov_emu = sm.CosmologyCovarianceEmulator.fit(
        np.stack(anc_th, axis=0), np.stack(anc_cov, axis=0), degree=2, ridge=1e-4
    )
    return mean_emu, cov_emu


def _make_figures(results: dict, plot_data: dict, fig_dir: Path) -> list[str]:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
    })
    fig_paths = []

    # ------------------------------------------------------------------
    # Figure 1: Pillar 1 — Flow NPE vs Wave 9 MDN NPE Calibration Closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Joint 2D TARP coverage curves (unified+b2pt)
    ax = axes[0]
    p1_u = results["pillar1_flow_vs_mdn"]["unified_3x2pt_3d_b2pt"]
    cred = np.asarray(p1_u["mdn_moped"]["tarp"]["credibility_levels"])
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    for key, lbl, col, ls in [
        ("mdn_moped", "Wave 9 MDN (MOPED)", "#d95f02", "-."),
        ("flow_moped", "Flow RQ-NSF (MOPED)", "#1b9e77", "-"),
        ("flow_neural", "Flow RQ-NSF (MOPED+Neural)", "#7570b3", "-"),
    ]:
        t = p1_u[key]["tarp"]
        ecp = np.asarray(t["ecp_mean"])
        std = np.asarray(t["ecp_std"])
        ax.plot(cred, ecp, color=col, ls=ls, lw=2.0,
                label=f"{lbl}\nIAE={t['integrated_abs_error']:.4f}, KS p={t['ks_pvalue']:.2f}")
        ax.fill_between(cred, ecp - std, ecp + std, color=col, alpha=0.12)
    ax.axvspan(0.15, 0.65, color="#f0e442", alpha=0.12, label="Wave 9 mid-cred dip zone")
    ax.set_xlabel("Credibility level (1 - alpha)")
    ax.set_ylabel("Empirical coverage (TARP)")
    ax.set_title("A. Unified+b2pt Joint 2D TARP (300 Held-Out)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel B: Epistemic width ratio (SBI/RMSE) for S_8 and Omega_m
    ax = axes[1]
    models = ["mdn_moped", "flow_moped", "flow_neural"]
    mlbls = ["Wave 9 MDN\n(MOPED)", "Flow RQ-NSF\n(MOPED)", "Flow RQ-NSF\n(MOPED+Neural)"]
    x_pos = np.arange(len(models))
    w = 0.34
    s8_ep = [p1_u[m]["metrics"]["epistemic_width_ratio"]["S_8"] for m in models]
    om_ep = [p1_u[m]["metrics"]["epistemic_width_ratio"]["Omega_m"] for m in models]
    b1 = ax.bar(x_pos - w / 2, s8_ep, width=w, color="#1f77b4", label=r"$S_8$ (SBI $\sigma$ / RMSE)")
    b2 = ax.bar(x_pos + w / 2, om_ep, width=w, color="#e7298a", label=r"$\Omega_m$ (SBI $\sigma$ / RMSE)")
    ax.axhline(1.0, color="k", ls="--", lw=1.1, label="Ideal (1.00x)")
    ax.axhline(1.10, color="#666666", ls=":", lw=1.0, label="Target <= 1.10x")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(mlbls)
    ax.set_ylabel("Epistemic Width Ratio (Median Post Std / RMSE)")
    ax.set_title("B. Epistemic Tightening (13-Nuisance Amortized)")
    ax.set_ylim(0.8, max(max(s8_ep), max(om_ep)) + 0.14)
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-mock beyond-2pt FoM gain distribution (best Flow vs Wave 9 MDN)
    ax = axes[2]
    best_key = results["pillar1_flow_vs_mdn"]["selected_flow_model"]
    ratios_flow = plot_data["fom_ratios"][best_key]
    ratios_mdn = plot_data["fom_ratios"]["mdn_moped"]
    bins = np.linspace(0.75, 1.55, 25)
    ax.hist(ratios_mdn, bins=bins, alpha=0.45, color="#d95f02", edgecolor="#a64800",
            label=f"Wave 9 MDN (med {np.median(ratios_mdn):.3f}x)")
    ax.hist(ratios_flow, bins=bins, alpha=0.60, color="#1b9e77", edgecolor="#0f5c45",
            label=f"Flow ({best_key}, med {np.median(ratios_flow):.3f}x)")
    ax.axvline(1.0, color="k", ls="--", lw=1.1)
    ax.axvline(float(np.median(ratios_flow)), color="#1b9e77", ls="-", lw=2.0)
    ax.set_xlabel(r"Per-Mock FoM Ratio (Unified+b2pt / 2pt-only)")
    ax.set_ylabel("Held-Out Test Mocks")
    ax.set_title("C. Beyond-2pt FoM Gain Under 13 Nuisances")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)
    ax.grid(alpha=0.25)

    fig.suptitle("River 3 Wave 10 (Strictly Mock): Pure-JAX RQ-NSF Normalizing Flow vs MDN NPE Calibration", y=1.01, fontsize=12)
    fig.tight_layout()
    p1_path = fig_dir / "r3_w10_flow_vs_mdn_tarp_sbc.png"
    fig.savefig(p1_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p1_path))

    # ------------------------------------------------------------------
    # Figure 2: Pillar 2 — Out-of-Prior Model-Misspecification Bias & Coverage
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    p2_m = results["pillar2_misspecification"]["per_mode"]
    mode_names = list(MISSPEC_MODES)
    short_lbls = ["Baryons\n(AGN)", "Nonlinear\nBias (b2)", "MegaCam\nPSF (<5')", "Catastrophic\nPhoto-z (5%)"]
    x_m = np.arange(len(mode_names))
    w = 0.20

    methods = [
        ("flow_unified", "Flow SBI (Unified+b2pt)", "#1b9e77"),
        ("mdn_unified", "MDN SBI (Unified+b2pt)", "#d95f02"),
        ("flow_2pt", "Flow SBI (2pt-only)", "#7570b3"),
        ("cth_gauss_2pt", "C(theta) Gauss (2pt-only)", "#e7298a"),
    ]

    # Panel A: Delta S_8 / sigma (clipped to [-12, 12] for readability with exact value labels)
    ax = axes[0]
    for idx, (mkey, mlbl, col) in enumerate(methods):
        raw_vals = [p2_m[mn][mkey]["sbc"]["per_param"]["S_8"]["mean_bias_sigma"] for mn in mode_names]
        vals = [float(np.clip(v, -12.0, 12.0)) for v in raw_vals]
        bars = ax.bar(x_m + (idx - 1.5) * w, vals, width=w, color=col, label=mlbl)
        for b, rv, v in zip(bars, raw_vals, vals):
            if abs(rv) > 12.0:
                ax.text(b.get_x() + b.get_width() / 2, v + (0.3 if v > 0 else -0.4),
                        f"{rv:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=6.8, rotation=90)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhline(1.0, color="#666", ls=":", lw=0.9)
    ax.axhline(-1.0, color="#666", ls=":", lw=0.9)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(-14.5, 14.5)
    ax.set_ylabel(r"Mean Bias $\Delta S_8 / \sigma$ (clipped at $\pm 12\sigma$)")
    ax.set_title(r"A. $S_8$ Bias Under Unmodeled Systematics")
    ax.legend(loc="lower left", frameon=True, fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Delta Omega_m / sigma (clipped to [-12, 12] for readability with exact value labels)
    ax = axes[1]
    for idx, (mkey, mlbl, col) in enumerate(methods):
        raw_vals = [p2_m[mn][mkey]["sbc"]["per_param"]["Omega_m"]["mean_bias_sigma"] for mn in mode_names]
        vals = [float(np.clip(v, -12.0, 12.0)) for v in raw_vals]
        bars = ax.bar(x_m + (idx - 1.5) * w, vals, width=w, color=col, label=mlbl)
        for b, rv, v in zip(bars, raw_vals, vals):
            if abs(rv) > 12.0:
                ax.text(b.get_x() + b.get_width() / 2, v + (0.3 if v > 0 else -0.4),
                        f"{rv:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=6.8, rotation=90)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhline(1.0, color="#666", ls=":", lw=0.9)
    ax.axhline(-1.0, color="#666", ls=":", lw=0.9)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(-14.5, 14.5)
    ax.set_ylabel(r"Mean Bias $\Delta \Omega_m / \sigma$ (clipped at $\pm 12\sigma$)")
    ax.set_title(r"B. $\Omega_m$ Bias Under Unmodeled Systematics")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Joint TARP 68% Coverage degradation
    ax = axes[2]
    for idx, (mkey, mlbl, col) in enumerate(methods):
        vals = [100.0 * p2_m[mn][mkey]["tarp"]["ecp_68"] for mn in mode_names]
        ax.bar(x_m + (idx - 1.5) * w, vals, width=w, color=col, label=mlbl)
    ax.axhline(68.27, color="k", ls="--", lw=1.2, label="Nominal 68.3%")
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbls)
    ax.set_ylabel("Joint 2D TARP 68% Coverage (%)")
    ax.set_title("C. Joint Coverage Degradation (No Retraining)")
    ax.set_ylim(0, 85)
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("River 3 Wave 10 (Strictly Mock): Out-of-Prior Misspecification Stress Suite (4 x 100 N-Body Mocks)", y=1.01, fontsize=12)
    fig.tight_layout()
    p2_path = fig_dir / "r3_w10_misspec_bias_and_coverage.png"
    fig.savefig(p2_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p2_path))

    # ------------------------------------------------------------------
    # Figure 3: Pillar 2 — Zero-Shot Pre-Unblinding OOD Guard ROC & Scores
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    ood_res = results["pillar2_ood_guard"]
    mode_cols = {
        "baryons_agn": "#1b9e77",
        "nonlinear_bias_b2": "#d95f02",
        "megacam_sparse_psf": "#7570b3",
        "catastrophic_photoz": "#e7298a",
    }

    # Panel A: ROC curves for combined OOD guard across all 4 systematics
    ax = axes[0]
    s_in = plot_data["ood_scores_test"]["combined_max_z"]
    for mn in mode_names:
        s_ood = plot_data["ood_scores_misspec"][mn]["combined_max_z"]
        # Build exact ROC curve
        all_thr = np.sort(np.unique(np.concatenate([s_in, s_ood])))[::-1]
        fprs = np.array([np.mean(s_in >= t) for t in all_thr])
        tprs = np.array([np.mean(s_ood >= t) for t in all_thr])
        fprs = np.concatenate([[0.0], fprs, [1.0]])
        tprs = np.concatenate([[0.0], tprs, [1.0]])
        roc_m = ood_res["per_mode"][mn]["combined_max_z"]
        ax.plot(fprs, tprs, color=mode_cols[mn], lw=2.1,
                label=f"{MISSPEC_LABELS[mn]}\nAUC={roc_m['auroc']:.3f}, TPR@5%={100*roc_m['tpr_at_target_fpr']:.0f}%")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.axvline(0.05, color="#cc0000", ls=":", lw=1.3, label="5% FPR gate")
    ax.set_xlabel("False Positive Rate (300 Held-Out In-Dist Mocks)")
    ax.set_ylabel("True Positive Rate (OOD Detection)")
    ax.set_title("A. Zero-Shot Pre-Unblinding OOD Guard ROC")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)
    ax.grid(alpha=0.25)

    # Panel B: Combined score distributions vs 5% FPR validation threshold
    ax = axes[1]
    thr_5 = ood_res["val_thresholds_5pct"]["combined_max_z"]
    lo_s = float(np.quantile(s_in, 0.01))
    hi_s = float(min(np.quantile(np.concatenate([plot_data["ood_scores_misspec"][mn]["combined_max_z"] for mn in mode_names]), 0.96), 25.0))
    hi_s = max(hi_s, thr_5 + 4.0)
    bins_s = np.linspace(lo_s, hi_s, 32)
    ax.hist(np.clip(s_in, lo_s, hi_s), bins=bins_s, density=True, alpha=0.55, color="#333333", label="In-dist test (300)")
    for mn in mode_names:
        s_ood = np.clip(plot_data["ood_scores_misspec"][mn]["combined_max_z"], lo_s, hi_s)
        ax.hist(s_ood, bins=bins_s, density=True, histtype="step", lw=1.9, color=mode_cols[mn], label=mn)
    ax.axvline(thr_5, color="#cc0000", ls="--", lw=1.6, label=f"Val 5% FPR thr ({thr_5:.2f})")
    ax.set_xlabel("Combined OOD Score (max robust z-score)")
    ax.set_ylabel("Density")
    ax.set_title("B. In-Dist vs Misspecified Score Distributions")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel C: Component AUROC / TPR@5%FPR heatmap
    ax = axes[2]
    comp_keys = ["mahalanobis", "flow_nll", "ppc_chi2", "ppc_energy", "probe_tension", "combined_max_z"]
    comp_lbls = ["Maha(x)", "Flow -logp", "PPC chi2", "PPC Energy", "Probe Tens.", "Comb Max"]
    mat_tpr = np.zeros((len(mode_names), len(comp_keys)), dtype=np.float64)
    mat_auc = np.zeros((len(mode_names), len(comp_keys)), dtype=np.float64)
    for r, mn in enumerate(mode_names):
        for c, ck in enumerate(comp_keys):
            mat_tpr[r, c] = 100.0 * ood_res["per_mode"][mn][ck]["tpr_at_target_fpr"]
            mat_auc[r, c] = ood_res["per_mode"][mn][ck]["auroc"]
    im = ax.imshow(mat_tpr, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    for r in range(len(mode_names)):
        for c in range(len(comp_keys)):
            txt_col = "white" if mat_tpr[r, c] > 65.0 else "black"
            ax.text(c, r, f"{mat_tpr[r, c]:.0f}%\n({mat_auc[r, c]:.2f})",
                    ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
    ax.set_xticks(np.arange(len(comp_keys)))
    ax.set_xticklabels(comp_lbls, rotation=22, ha="right", fontsize=8.2)
    ax.set_yticks(np.arange(len(mode_names)))
    ax.set_yticklabels(["Baryons", "NL Bias", "PSF <5'", "Photo-z 5%"])
    ax.set_title("C. TPR@5%FPR (AUROC) by OOD Channel")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("TPR at 5% FPR (%)")

    fig.suptitle("River 3 Wave 10 (Strictly Mock): Automated Zero-Shot Pre-Unblinding OOD Guard", y=1.01, fontsize=12)
    fig.tight_layout()
    p3_path = fig_dir / "r3_w10_ood_guard_roc_and_scores.png"
    fig.savefig(p3_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p3_path))
    return fig_paths


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.from_archive and REUSABLE_ARCHIVE_PATH.exists():
        print(f"[ARCHIVE] Loading compact 4,000-mock bundle from {REUSABLE_ARCHIVE_PATH}")
        arc = np.load(REUSABLE_ARCHIVE_PATH)
        nuis_thetas = arc["nuis_thetas"]
        nuis_2d = arc["nuis_2d"]
        nuis_3d = arc["nuis_3d"]
        mis_thetas = arc["misspec_thetas"]
        mis_2d = arc["misspec_2d"]
        mis_3d = arc["misspec_3d"]
        mis_mode_ids = arc["misspec_mode_ids"]
        balrog_cal = json.loads(str(arc["balrog_cal_json"]))
        area_unions = float(arc["area_unions"])
        area_overlap = float(arc["area_overlap"])
    else:
        prep = np.load(shard_dir / "prep.npz")
        area_unions = float(prep["area_unions"])
        area_overlap = float(prep["area_overlap"])
        balrog_cal = json.loads(str(prep["balrog_cal_json"]))

        def _load_suite(prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
            files = sorted(shard_dir.glob(f"{prefix}_shard_*.npz"))
            if not files:
                raise FileNotFoundError(f"No shards found for {prefix} in {shard_dir}")
            th, v2, v3, mids = [], [], [], []
            for f in files:
                z = np.load(f)
                th.append(z["thetas"])
                v2.append(z["vecs_2d"])
                v3.append(z["vecs_3d"])
                if "mode_ids" in z:
                    mids.append(z["mode_ids"])
            return (
                np.concatenate(th, axis=0),
                np.concatenate(v2, axis=0),
                np.concatenate(v3, axis=0),
                np.concatenate(mids, axis=0) if mids else None,
            )

        nuis_thetas, nuis_2d, nuis_3d, _ = _load_suite("nuis_suite")
        mis_thetas, mis_2d, mis_3d, mis_mode_ids = _load_suite("misspec_suite")
        assert nuis_thetas.shape[0] == N_NUIS_TOTAL, f"Expected {N_NUIS_TOTAL}, got {nuis_thetas.shape[0]}"
        assert mis_thetas.shape[0] == N_MISSPEC_TOTAL, f"Expected {N_MISSPEC_TOTAL}, got {mis_thetas.shape[0]}"
        assert mis_mode_ids is not None

        # Save compact reusable mock archive so future waves can reuse all 4,000 mocks directly
        _atomic_save_npz(
            Path(args.tmp_dir),
            REUSABLE_ARCHIVE_PATH,
            nuis_thetas=nuis_thetas,
            nuis_2d=nuis_2d,
            nuis_3d=nuis_3d,
            misspec_thetas=mis_thetas,
            misspec_2d=mis_2d,
            misspec_3d=mis_3d,
            misspec_mode_ids=mis_mode_ids,
            balrog_cal_json=np.asarray(json.dumps(balrog_cal)),
            area_unions=np.asarray(area_unions),
            area_overlap=np.asarray(area_overlap),
        )
        print(f"[ARCHIVE] Saved compact reusable 4,000-mock bundle to {REUSABLE_ARCHIVE_PATH}")

    th_nuis_tr = nuis_thetas[:N_NUIS_TRAIN]
    th_nuis_va = nuis_thetas[N_NUIS_TRAIN : N_NUIS_TRAIN + N_NUIS_VAL]
    th_nuis_te = nuis_thetas[N_NUIS_TRAIN + N_NUIS_VAL :]
    th_cosmo_tr = th_nuis_tr[:, :2]
    th_cosmo_va = th_nuis_va[:, :2]
    th_cosmo_te = th_nuis_te[:, :2]

    th_fid_15 = np.array([
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"],
        FIDUCIAL_THETA["A_IA"], FIDUCIAL_THETA["eta_IA"],
        FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"],
        balrog_cal["empirical_cm"], balrog_cal["empirical_cn"],
        balrog_cal["empirical_cm2"], balrog_cal["empirical_cn2"],
        0.0, 0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float64)

    # =========================================================================
    # PILLAR 1: RQ-NSF Flow NPE vs Wave 9 MDN NPE on exact 300 held-out mocks
    # =========================================================================
    print("[PILLAR 1] Training Flow RQ-NSF NPE vs Wave 9 MDN NPE + Neural Compressor...")
    pillar1 = {}
    trained_models = {}
    foms_by_model: dict[str, dict[str, np.ndarray]] = {"mdn_moped": {}, "flow_moped": {}, "flow_neural": {}}

    for probe_name, inc_b2pt in [("2pt_only_3x2pt_3d", False), ("unified_3x2pt_3d_b2pt", True)]:
        if inc_b2pt:
            y_all = np.concatenate([nuis_2d, nuis_3d], axis=1)
            y_mis = np.concatenate([mis_2d, mis_3d], axis=1)
        else:
            y_all = np.concatenate([nuis_2d[:, :54], nuis_3d], axis=1)
            y_mis = np.concatenate([mis_2d[:, :54], mis_3d], axis=1)

        y_tr = y_all[:N_NUIS_TRAIN]
        y_va = y_all[N_NUIS_TRAIN : N_NUIS_TRAIN + N_NUIS_VAL]
        y_te = y_all[N_NUIS_TRAIN + N_NUIS_VAL :]

        # Exact Wave 9 MOPED compressor fit strictly on 3,000 training mocks
        comp = sm.fit_multiparam_moped_compressor(
            th_nuis_tr, y_tr, theta_fid=th_fid_15, n_cosmo=2, degree=1, ridge=1e-3, lw_shrink=0.05
        )
        b_sel = np.vstack([comp["b_marg_cosmo"], comp["b_moped"][[0, 1, 2, 3, 4, 5, 7]]])
        t_tr = _extract_probe_features(y_tr, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_va = _extract_probe_features(y_va, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_te = _extract_probe_features(y_te, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_mis = _extract_probe_features(y_mis, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)

        # Lightweight nonlinear neural summary compressor fit strictly on train/val
        # Input: full 15-parameter MOPED + probe-RMS (prevents high-D raw overfitting on 218-D)
        m15_tr = _extract_probe_features(y_tr, comp["d_mean"], comp["b_moped"], comp["std_res"], inc_b2pt)
        m15_va = _extract_probe_features(y_va, comp["d_mean"], comp["b_moped"], comp["std_res"], inc_b2pt)
        m15_te = _extract_probe_features(y_te, comp["d_mean"], comp["b_moped"], comp["std_res"], inc_b2pt)
        m15_mis = _extract_probe_features(y_mis, comp["d_mean"], comp["b_moped"], comp["std_res"], inc_b2pt)
        ncomp = sm.NeuralSummaryCompressor.train(
            m15_tr, th_cosmo_tr, m15_va, th_cosmo_va,
            d_summary=2, hidden_dims=(64, 32), n_epochs=450, batch_size=128,
            lr=1.5e-3, weight_decay=1e-2, patience=55, seed=7001 + (100 if inc_b2pt else 0),
        )
        tn_tr = np.concatenate([t_tr, ncomp.compress(m15_tr)], axis=1)
        tn_va = np.concatenate([t_va, ncomp.compress(m15_va)], axis=1)
        tn_te = np.concatenate([t_te, ncomp.compress(m15_te)], axis=1)
        tn_mis = np.concatenate([t_mis, ncomp.compress(m15_mis)], axis=1)

        # 1) Wave 9 Baseline MDN NPE (10-member ensemble)
        mdn = sm.ConditionalMDNEnsemble.train(
            t_tr, th_cosmo_tr, t_va, th_cosmo_va, SBI_PRIOR_BOUNDS,
            n_ensemble=10, n_comp=6, hidden_dims=(64, 64), n_epochs=800, batch_size=128,
            lr=2e-3, weight_decay=5e-4, patience=80, seed=5026,
        )
        s_mdn_te = mdn.sample(t_te, n_samples=2000, seed=505)

        # 2) Pure-JAX RQ-NSF Flow NPE on identical MOPED+RMS features (compact 4-layer RQ-NSF)
        flow_m = sm.ConditionalSplineFlowEnsemble.train(
            t_tr, th_cosmo_tr, t_va, th_cosmo_va, SBI_PRIOR_BOUNDS,
            n_ensemble=10, n_layers=4, n_bins=8, bound=5.0, hidden_dims=(48, 48),
            n_epochs=700, batch_size=128, lr=1.5e-3, weight_decay=5e-4, patience=70, seed=6026,
        )
        s_flow_m_te = flow_m.sample(t_te, n_samples=2000, seed=505)

        # 3) Pure-JAX RQ-NSF Flow NPE on MOPED + NeuralSummaryCompressor features
        flow_n = sm.ConditionalSplineFlowEnsemble.train(
            tn_tr, th_cosmo_tr, tn_va, th_cosmo_va, SBI_PRIOR_BOUNDS,
            n_ensemble=10, n_layers=4, n_bins=8, bound=5.0, hidden_dims=(48, 48),
            n_epochs=700, batch_size=128, lr=1.5e-3, weight_decay=5e-4, patience=70, seed=6526,
        )
        s_flow_n_te = flow_n.sample(tn_te, n_samples=2000, seed=505)

        probe_dict = {
            "n_dim_data": int(y_all.shape[1]),
            "n_dim_moped_features": int(t_tr.shape[1]),
            "n_dim_neural_features": int(tn_tr.shape[1]),
            "neural_compressor_val_loss": float(ncomp.val_loss),
        }
        for mkey, samps, vlosses in [
            ("mdn_moped", s_mdn_te, mdn.val_losses),
            ("flow_moped", s_flow_m_te, flow_m.val_losses),
            ("flow_neural", s_flow_n_te, flow_n.val_losses),
        ]:
            sbc = sm.sbc_rank_test(samps, th_cosmo_te, ("S_8", "Omega_m"))
            tarp = sm.tarp_coverage_test(samps, th_cosmo_te, seed=606)
            met = sm.posterior_summary_metrics(samps, th_cosmo_te, ("S_8", "Omega_m"))
            probe_dict[mkey] = {
                "sbc": sbc,
                "tarp": tarp,
                "metrics": met,
                "val_losses": [float(v) for v in vlosses],
            }
            # Per-mock FoMs
            foms = np.array([
                1.0 / math.sqrt(max(float(np.linalg.det(np.cov(samps[i], rowvar=False))), 1e-30))
                for i in range(N_NUIS_TEST)
            ])
            foms_by_model[mkey][probe_name] = foms
            print(
                f"       [{probe_name} | {mkey}] S8_ep={met['epistemic_width_ratio']['S_8']:.3f}x, "
                f"Om_ep={met['epistemic_width_ratio']['Omega_m']:.3f}x | "
                f"TARP 68/95={100*tarp['ecp_68']:.1f}%/{100*tarp['ecp_95']:.1f}%, "
                f"IAE={tarp['integrated_abs_error']:.4f}, KS_p={tarp['ks_pvalue']:.3f} | "
                f"FoM={met['median_fom_2d']:.0f}"
            )

        pillar1[probe_name] = probe_dict
        trained_models[probe_name] = {
            "comp": comp, "b_sel": b_sel, "ncomp": ncomp,
            "mdn": mdn, "flow_m": flow_m, "flow_n": flow_n,
            "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "y_mis": y_mis,
            "t_tr": t_tr, "t_va": t_va, "t_te": t_te, "t_mis": t_mis,
            "tn_tr": tn_tr, "tn_va": tn_va, "tn_te": tn_te, "tn_mis": tn_mis,
            "s_mdn_te": s_mdn_te, "s_flow_m_te": s_flow_m_te, "s_flow_n_te": s_flow_n_te,
        }

    # Select best Flow model on unified+b2pt by calibration (TARP IAE) + Om epistemic tightening
    u_fm = pillar1["unified_3x2pt_3d_b2pt"]["flow_moped"]
    u_fn = pillar1["unified_3x2pt_3d_b2pt"]["flow_neural"]
    score_fm = u_fm["tarp"]["integrated_abs_error"] + 0.05 * max(u_fm["metrics"]["epistemic_width_ratio"]["Omega_m"] - 1.0, 0.0)
    score_fn = u_fn["tarp"]["integrated_abs_error"] + 0.05 * max(u_fn["metrics"]["epistemic_width_ratio"]["Omega_m"] - 1.0, 0.0)
    selected_flow_key = "flow_neural" if score_fn <= score_fm else "flow_moped"
    pillar1["selected_flow_model"] = selected_flow_key

    fom_ratios = {}
    pillar1["beyond2pt_fom_gains"] = {}
    for mkey in ("mdn_moped", "flow_moped", "flow_neural"):
        r = foms_by_model[mkey]["unified_3x2pt_3d_b2pt"] / np.maximum(foms_by_model[mkey]["2pt_only_3x2pt_3d"], 1e-30)
        fom_ratios[mkey] = r
        pillar1["beyond2pt_fom_gains"][mkey] = {
            "median_per_mock_gain": float(np.median(r)),
            "iqr_per_mock_gain": [float(np.quantile(r, 0.25)), float(np.quantile(r, 0.75))],
            "frac_positive_gain": float(np.mean(r > 1.0)),
            "ratio_of_medians": float(
                np.median(foms_by_model[mkey]["unified_3x2pt_3d_b2pt"])
                / max(float(np.median(foms_by_model[mkey]["2pt_only_3x2pt_3d"])), 1e-30)
            ),
        }
    print(f"[PILLAR 1] Selected production Flow model: {selected_flow_key}")

    # =========================================================================
    # PILLAR 2A: Out-of-Prior Model-Misspecification Stress Suite (No Retraining)
    # =========================================================================
    print("[PILLAR 2A] Evaluating Flow/MDN SBI vs C(theta) Gaussian under 4 unmodeled systematics...")
    tu = trained_models["unified_3x2pt_3d_b2pt"]
    t2 = trained_models["2pt_only_3x2pt_3d"]

    use_neural = selected_flow_key == "flow_neural"
    flow_u = tu["flow_n"] if use_neural else tu["flow_m"]
    flow_2 = t2["flow_n"] if use_neural else t2["flow_m"]
    xu_tr = tu["tn_tr"] if use_neural else tu["t_tr"]
    xu_va = tu["tn_va"] if use_neural else tu["t_va"]
    xu_te = tu["tn_te"] if use_neural else tu["t_te"]
    xu_mis = tu["tn_mis"] if use_neural else tu["t_mis"]
    x2_mis = t2["tn_mis"] if use_neural else t2["t_mis"]
    su_te = tu["s_flow_n_te"] if use_neural else tu["s_flow_m_te"]

    # Build nuisance-marginalized 2D MOPED C(theta) Gaussian (2pt_only) strictly on 3,000 training mocks
    m2_tr = (t2["y_tr"] - t2["comp"]["d_mean"][None, :]) @ t2["comp"]["b_marg_cosmo"].T
    m2_te = (t2["y_te"] - t2["comp"]["d_mean"][None, :]) @ t2["comp"]["b_marg_cosmo"].T
    m2_mis = (t2["y_mis"] - t2["comp"]["d_mean"][None, :]) @ t2["comp"]["b_marg_cosmo"].T
    mean_emu_2, cov_emu_2 = _fit_binned_cosmo_cov_2d_moped(th_cosmo_tr, m2_tr, n_bins_1d=3)

    # Evaluate C(theta) Gaussian (2pt_only) on in-dist test mocks for clean reference
    gau_2_te = sm.gaussian_posterior_grid_2d_cosmo_cov(
        m2_te, mean_emu_2, cov_emu_2, SBI_PRIOR_BOUNDS, n_grid=80, n_samples=2000, batch_grid=128, seed=701
    )
    in_dist_ref = {
        "flow_unified": {
            "sbc": sm.sbc_rank_test(su_te, th_cosmo_te, ("S_8", "Omega_m")),
            "tarp": sm.tarp_coverage_test(su_te, th_cosmo_te, seed=606),
            "metrics": sm.posterior_summary_metrics(su_te, th_cosmo_te, ("S_8", "Omega_m")),
        },
        "cth_gauss_2pt": {
            "sbc": sm.sbc_rank_test(gau_2_te["samples"], th_cosmo_te, ("S_8", "Omega_m")),
            "tarp": sm.tarp_coverage_test(gau_2_te["samples"], th_cosmo_te, seed=606),
            "metrics": sm.posterior_summary_metrics(gau_2_te["samples"], th_cosmo_te, ("S_8", "Omega_m")),
        },
    }

    # Sample posteriors for all 400 misspecified mocks (zero retraining!)
    s_flow_u_mis = flow_u.sample(xu_mis, n_samples=2000, seed=801)
    s_mdn_u_mis = tu["mdn"].sample(tu["t_mis"], n_samples=2000, seed=802)
    s_flow_2_mis = flow_2.sample(x2_mis, n_samples=2000, seed=803)
    gau_2_mis = sm.gaussian_posterior_grid_2d_cosmo_cov(
        m2_mis, mean_emu_2, cov_emu_2, SBI_PRIOR_BOUNDS, n_grid=80, n_samples=2000, batch_grid=128, seed=804
    )
    s_gau_2_mis = gau_2_mis["samples"]

    per_mode_misspec = {}
    for m_id, m_name in enumerate(MISSPEC_MODES):
        sel = mis_mode_ids == m_id
        th_m = mis_thetas[sel, :2]
        mode_res = {"n_mocks": int(np.sum(sel))}
        for mkey, samps_all in [
            ("flow_unified", s_flow_u_mis),
            ("mdn_unified", s_mdn_u_mis),
            ("flow_2pt", s_flow_2_mis),
            ("cth_gauss_2pt", s_gau_2_mis),
        ]:
            sm_m = samps_all[sel]
            sbc_m = sm.sbc_rank_test(sm_m, th_m, ("S_8", "Omega_m"))
            tarp_m = sm.tarp_coverage_test(sm_m, th_m, seed=808)
            met_m = sm.posterior_summary_metrics(sm_m, th_m, ("S_8", "Omega_m"))
            mode_res[mkey] = {"sbc": sbc_m, "tarp": tarp_m, "metrics": met_m}
        per_mode_misspec[m_name] = mode_res
        fu = mode_res["flow_unified"]
        cg = mode_res["cth_gauss_2pt"]
        print(
            f"       [{m_name}] Flow(uni) bias=({fu['sbc']['per_param']['S_8']['mean_bias_sigma']:+.2f}s, "
            f"{fu['sbc']['per_param']['Omega_m']['mean_bias_sigma']:+.2f}s) TARP68={100*fu['tarp']['ecp_68']:.1f}% | "
            f"C(th)2pt bias=({cg['sbc']['per_param']['S_8']['mean_bias_sigma']:+.2f}s, "
            f"{cg['sbc']['per_param']['Omega_m']['mean_bias_sigma']:+.2f}s) TARP68={100*cg['tarp']['ecp_68']:.1f}%"
        )

    # =========================================================================
    # PILLAR 2B: Automated Zero-Shot Pre-Unblinding OOD Guard
    # =========================================================================
    print("[PILLAR 2B] Fitting & calibrating zero-shot PreUnblindingOODGuard strictly on train+val...")
    probe_slices_unified = {
        "cl_kk": slice(0, 30),
        "3x2pt_2d": slice(0, 62),
        "b2pt": slice(62, 146),
        "p3d": slice(146, 218),
    }
    su_va = flow_u.sample(xu_va, n_samples=500, seed=901)
    ood_guard = sm.PreUnblindingOODGuard.fit(
        xu_tr, tu["y_tr"], th_cosmo_tr,
        xu_va, tu["y_va"], su_va,
        probe_slices=probe_slices_unified,
        lw_shrink_x=0.02, lw_shrink_data=0.05, n_ppc_draws=48,
        flow_layers=4, flow_epochs=350, seed=909,
    )
    sc_test = ood_guard.score(xu_te, tu["y_te"], su_te, seed=910)
    sc_mis_all = ood_guard.score(xu_mis, tu["y_mis"], s_flow_u_mis, seed=911)

    ood_per_mode = {}
    ood_scores_misspec_plot = {}
    for m_id, m_name in enumerate(MISSPEC_MODES):
        sel = mis_mode_ids == m_id
        ood_scores_misspec_plot[m_name] = {k: v[sel] for k, v in sc_mis_all.items()}
        m_dict = {}
        for ck in sc_test.keys():
            roc = sm.compute_roc_metrics(sc_test[ck], sc_mis_all[ck][sel], target_fpr=0.05)
            # Also report exact TPR & FPR at the validation-calibrated 5% threshold (strictly zero-shot)
            vthr = ood_guard.val_thresholds_5pct[ck]
            roc["val_calibrated_threshold_5pct"] = float(vthr)
            roc["test_fpr_at_val_5pct"] = float(np.mean(sc_test[ck] > vthr))
            roc["ood_tpr_at_val_5pct"] = float(np.mean(sc_mis_all[ck][sel] > vthr))
            m_dict[ck] = roc
        ood_per_mode[m_name] = m_dict
        cm = m_dict["combined_max_z"]
        print(
            f"       [OOD {m_name}] CombMax AUROC={cm['auroc']:.3f}, "
            f"TPR@5%FPR={100*cm['tpr_at_target_fpr']:.1f}% "
            f"(val-cal TPR={100*cm['ood_tpr_at_val_5pct']:.1f}% @ test FPR={100*cm['test_fpr_at_val_5pct']:.1f}%)"
        )

    results = {
        "meta": {
            "wave": "River 3 Wave 10",
            "strictly_mock_based": True,
            "hard_blinding_wall_enforced": True,
            "area_unions_deg2": area_unions,
            "area_desi_overlap_deg2": area_overlap,
            "n_nuis_train": N_NUIS_TRAIN,
            "n_nuis_val": N_NUIS_VAL,
            "n_nuis_test": N_NUIS_TEST,
            "n_misspec_per_mode": N_PER_MISSPEC,
            "misspec_modes": list(MISSPEC_MODES),
            "reusable_archive": str(REUSABLE_ARCHIVE_PATH),
            "elapsed_sec": float(time.time() - t0),
        },
        "pillar1_flow_vs_mdn": pillar1,
        "pillar2_misspecification": {
            "in_dist_reference": in_dist_ref,
            "per_mode": per_mode_misspec,
        },
        "pillar2_ood_guard": {
            "marginal_flow_val_loss": float(ood_guard.marginal_flow.val_loss),
            "cal_medians": ood_guard.cal_medians,
            "cal_mads": ood_guard.cal_mads,
            "val_thresholds_5pct": ood_guard.val_thresholds_5pct,
            "per_mode": ood_per_mode,
        },
    }

    plot_data = {
        "fom_ratios": fom_ratios,
        "ood_scores_test": sc_test,
        "ood_scores_misspec": ood_scores_misspec_plot,
    }
    fig_paths = _make_figures(results, plot_data, fig_dir)
    results["meta"]["figures"] = fig_paths
    results["meta"]["elapsed_sec"] = float(time.time() - t0)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[DONE] Wrote {out_json} and {len(fig_paths)} figures in {time.time() - t0:.1f}s.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prep", "nuis_suite", "misspec_suite", "analyze"], required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-per-shard", type=int, default=50)
    p.add_argument("--nside", type=int, default=512)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=1200.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--nthreads", type=int, default=24)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument("--out-json", type=str, default="results/unions_flow_sbi_and_ood_guard.json")
    p.add_argument("--fig-dir", type=str, default="/project/6001537/cmurray/holiday_watershed/figures")
    p.add_argument("--from-archive", action="store_true")
    args = p.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode in ("nuis_suite", "misspec_suite"):
        run_mock_suite_shard(args, args.mode)
    elif args.mode == "analyze":
        run_analyze(args)


if __name__ == "__main__":
    main()
