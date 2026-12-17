#!/usr/bin/env python3
"""River 3 Wave 11: 16-Nuisance Baryon, Nonlinear-Bias & Euclid-DR1-Blend-Calibrated Flow SBI Mirror.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections;
zero real galaxy shear is ever read, computed, or plotted).

Extends the Wave 9-10 13-nuisance unified 3D + 2D + beyond-2pt N-body PM forward model
with three physical nuisance dimensions (16 nuisances + 2 cosmology = 18 parameters):
  14. AGN baryonic feedback amplitude `A_bar ~ U(0.0, 0.60)` (`k_bar = 0.25 h/Mpc`),
  15. Quadratic + tidal nonlinear galaxy bias `alpha_b2 ~ N(0.75, 0.50)` in 3D + 2D lenses,
  16. Euclid-DR1-calibrated unrecognized-blend multiplicative shear bias amplitude
      `alpha_blend ~ N(1.0, 0.25)` anchored strictly to the Euclid DR1 MER/VIS
      Wide North forecast (`-1.5% to -4.5%` across `S1-S4`).

Modes:
  - `prep`         : Build `prep.npz` (UNIONS mask/noise, 18->30-tile quadratic Balrog
                     calibration, 6,000 16-nuisance suite parameters, and 5x100 = 500
                     stress-test suite parameters).
  - `nuis_suite`   : Generate 6,000 16-nuisance mocks (5,200 train + 400 val + 400 test;
                     100 shards x 60).
  - `stress_suite` : Generate 500 strictly held-out stress-test mocks (10 shards x 50):
                     100 each of baryons_agn, nonlinear_bias_b2, megacam_sparse_psf,
                     catastrophic_photoz, and extreme_baryon_blend.
  - `analyze`      : Bundle compact reusable archive, run strict validation-only Flow NPE
                     model selection (zero test-set peeking), evaluate 2D & 3D
                     `(S_8, Omega_m, A_bar)` calibration & beyond-2pt FoM gain, verify
                     post-marginalization stress-test closure, evaluate upgraded
                     `PreUnblindingOODGuard` with dedicated `probe_tension` alarm channel,
                     save JSON results, and generate 3 publication figures.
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

from narcissus import beyond2pt, sbi_mirror as sm, unified_mirror as um
from narcissus.cosmology import theory
from narcissus.fields import nbody, sht
from narcissus.contracts.conditions import HealpixSkyConditions
from narcissus.survey.surveys.unions_sky import load_unions_maps_npz

# --- Strictly Blinded Paths (mask + shape-noise variance + synthetic Balrog injections ONLY) ---
MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
REUSABLE_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w11_nuis6000_stress500.npz"
)

# --- Survey & Observable Configuration ---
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

K_BAR_HMPC = 0.25
A_BAR_BOUNDS = (0.0, 0.60)
BLEND_PRIOR = sm.EuclidDR1BlendPrior()

FIDUCIAL_THETA = {
    "S_8": 0.790,
    "Omega_m": 0.315,
    "h": 0.674,
    "n_s": 0.965,
    "w_0": -1.0,
    "m_nu": 0.06,
    "A_IA": 0.50,
    "eta_IA": 0.0,
    "b1_0": 1.35,
    "b1_1": 1.85,
    "A_bar": 0.30,
    "alpha_b2": 0.75,
    "alpha_blend": 1.00,
}

LENS_BINS_SPEC = [
    {"name": "desi_bgs_lowz", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2_ref": 0.60, "bs2_ref": -0.20, "nbar_3d": 4.0e-4},
    {"name": "desi_lrg_midz", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.85, "b2_ref": 0.85, "bs2_ref": -0.35, "nbar_3d": 3.0e-4},
]

SBI_PRIOR_BOUNDS_2D = ((0.70, 0.88), (0.24, 0.40))
SBI_PRIOR_BOUNDS_3D = ((0.70, 0.88), (0.24, 0.40), A_BAR_BOUNDS)

N_NUIS_TRAIN = 5200
N_NUIS_VAL = 400
N_NUIS_TEST = 400
N_NUIS_TOTAL = N_NUIS_TRAIN + N_NUIS_VAL + N_NUIS_TEST  # 6,000

STRESS_MODES = (
    "baryons_agn",
    "nonlinear_bias_b2",
    "megacam_sparse_psf",
    "catastrophic_photoz",
    "extreme_baryon_blend",
)
STRESS_LABELS = {
    "baryons_agn": "AGN Baryons (A_bar=0.35, in-prior)",
    "nonlinear_bias_b2": "Nonlinear Bias (b2/bs2=1.0x, in-prior)",
    "megacam_sparse_psf": "MegaCam Sparse-Star PSF (<5', OOD)",
    "catastrophic_photoz": "Catastrophic Photo-z (5% tail, OOD)",
    "extreme_baryon_blend": "Extreme Baryon+Blend (A_bar=0.85, OOD)",
}
N_PER_STRESS = 100
N_STRESS_TOTAL = len(STRESS_MODES) * N_PER_STRESS  # 500

# 2 cosmology + 16 nuisances = 18 parameters
NUIS16_PARAM_NAMES = (
    "S_8", "Omega_m",
    "A_IA", "eta_IA", "b1_0", "b1_1",
    "c_m", "c_n", "c_m2", "c_n2",
    "dz_src_0", "dz_src_1", "dz_src_2",
    "dz_lens_0", "dz_lens_1",
    "A_bar", "alpha_b2", "alpha_blend",
)

# Wave 10 reference biases for before/after comparison plot
WAVE10_REF_BIAS = {
    "baryons_agn": (-1.01, -4.33),
    "nonlinear_bias_b2": (+1.58, +2.93),
    "megacam_sparse_psf": (-12.0, -12.0),  # prior-wall saturated
    "catastrophic_photoz": (-1.86, -1.91),
}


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
    src_tails = [
        _gauss(1.05, 0.12),
        0.5 * _gauss(0.18, 0.05) + 0.5 * _gauss(1.25, 0.12),
        _gauss(0.24, 0.07),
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
    b1: float | jax.Array,
    b2: float | jax.Array,
    bs2: float | jax.Array,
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

    rho_sq = rho_real * rho_real
    delta_sq = rho_sq - jnp.mean(rho_sq)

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
    bp = np.exp(-0.5 * ((ell - 750.0) / 180.0) ** 2) * (ell >= 350.0)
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
    bin_scales = np.array([1.0, 1.15, 1.30], dtype=np.float64)[:, None]
    return e1_fp + bin_scales * p1[None, :], e2_fp + bin_scales * p2[None, :]


def _atomic_save_npz(tmp_dir: Path, final_path: Path, **arrays) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"{final_path.stem}_{int(time.time() * 1e6)}.npz"
    np.savez_compressed(tmp_file, **arrays)
    shutil.move(str(tmp_file), str(final_path))


def _sample_nuis16_thetas(
    rng: np.random.Generator,
    cosmo_pts: np.ndarray,
    balrog_cal: dict,
    *,
    a_bar_override: np.ndarray | None = None,
) -> np.ndarray:
    """Sample 16 physical nuisances (13 Wave 9-10 + A_bar, alpha_b2, alpha_blend) for each cosmology draw."""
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
    a_bar = (
        rng.uniform(A_BAR_BOUNDS[0], A_BAR_BOUNDS[1], size=n_tot)
        if a_bar_override is None
        else np.asarray(a_bar_override, dtype=np.float64)
    )
    alpha_b2 = np.clip(rng.normal(0.75, 0.50, size=n_tot), -0.50, 2.00)
    alpha_blend = BLEND_PRIOR.sample_alpha(rng, n_tot)
    return np.column_stack([
        cosmo_pts, a_ia, eta_ia, b1_0, b1_1, c_m, c_n, c_m2, c_n2, dz_src, dz_lens,
        a_bar, alpha_b2, alpha_blend,
    ])


def run_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)

    print(f"[PREP] Loading UNIONS v2.0.0 mask & noise (strictly blind) -> nside={nside}...")
    sky = load_unions_maps_npz(MAPS_NPZ_PATH)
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
        cosmo_fid, sh0, chi_edges, z_grid, nz_src,
        a_ia=FIDUCIAL_THETA["A_IA"], a_bar=FIDUCIAL_THETA["A_bar"], k_bar_hmpc=K_BAR_HMPC,
        nside=nside, lmax=lmax, nthreads=args.nthreads,
    )
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 999)
    g1_c, g2_c = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    g1_c, g2_c = BLEND_PRIOR.apply_to_shear(g1_c, g2_c, FIDUCIAL_THETA["alpha_blend"])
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

    # 1) 6,000 16-nuisance mocks: 3D Sobol over (S_8, Omega_m, A_bar) for train+val, pure random for test
    lo3 = np.array([SBI_PRIOR_BOUNDS_3D[0][0], SBI_PRIOR_BOUNDS_3D[1][0], SBI_PRIOR_BOUNDS_3D[2][0]], dtype=np.float64)
    hi3 = np.array([SBI_PRIOR_BOUNDS_3D[0][1], SBI_PRIOR_BOUNDS_3D[1][1], SBI_PRIOR_BOUNDS_3D[2][1]], dtype=np.float64)
    sampler_3d = qmc.Sobol(d=3, scramble=True, seed=args.seed + 11026)
    u_tv = sampler_3d.random(N_NUIS_TRAIN + N_NUIS_VAL)
    rng_nuis = np.random.default_rng(args.seed + 11027)
    u_tv = u_tv[rng_nuis.permutation(u_tv.shape[0])]
    u_te = rng_nuis.uniform(0.0, 1.0, size=(N_NUIS_TEST, 3))
    pts3 = lo3[None, :] + np.concatenate([u_tv, u_te], axis=0) * (hi3 - lo3)[None, :]
    nuis_suite_thetas = _sample_nuis16_thetas(rng_nuis, pts3[:, :2], balrog_cal, a_bar_override=pts3[:, 2])

    # 2) 5x100 = 500 strictly held-out stress-test suite (interior cosmology box so shifts aren't clipped)
    rng_st = np.random.default_rng(args.seed + 15026)
    lo_m = np.array([0.72, 0.255], dtype=np.float64)
    hi_m = np.array([0.86, 0.375], dtype=np.float64)
    cosmo_st = lo_m[None, :] + rng_st.uniform(0.0, 1.0, size=(N_STRESS_TOTAL, 2)) * (hi_m - lo_m)[None, :]
    stress_thetas = _sample_nuis16_thetas(rng_st, cosmo_st, balrog_cal)
    stress_mode_ids = np.repeat(np.arange(len(STRESS_MODES), dtype=np.int32), N_PER_STRESS)

    # Set exact physical parameters for each stress mode
    for m_id, m_name in enumerate(STRESS_MODES):
        sel = stress_mode_ids == m_id
        if m_name == "baryons_agn":
            stress_thetas[sel, 15] = 0.35  # exact Wave 10 AGN feedback amplitude (now inside prior!)
        elif m_name == "nonlinear_bias_b2":
            stress_thetas[sel, 16] = 1.00  # exact Wave 10 b2=(0.60,0.85), bs2=(-0.20,-0.35) (now inside prior!)
        elif m_name == "extreme_baryon_blend":
            stress_thetas[sel, 15] = 0.85  # extreme AGN beyond [0.0, 0.60] prior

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
        stress_thetas=stress_thetas,
        stress_mode_ids=stress_mode_ids,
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
        seed_base = 5_000_000
    elif suite == "stress_suite":
        thetas_all = prep["stress_thetas"]
        mode_ids_all = prep["stress_mode_ids"]
        seed_base = 6_000_000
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
    def _run_pm_unified(lat, omega_m, sigma_8, b1_0, b1_1, alpha_b2, shot_key0, shot_key1):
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
            los_vec=los_j, b1=b1_0,
            b2=alpha_b2 * LENS_BINS_SPEC[0]["b2_ref"],
            bs2=alpha_b2 * LENS_BINS_SPEC[0]["bs2_ref"],
            k_edges=K_EDGES_3D, nbar_3d=LENS_BINS_SPEC[0]["nbar_3d"], key=shot_key0,
        )
        pk1 = pm_redshift_space_multipoles_nonlinear(
            c, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"],
            los_vec=los_j, b1=b1_1,
            b2=alpha_b2 * LENS_BINS_SPEC[1]["b2_ref"],
            bs2=alpha_b2 * LENS_BINS_SPEC[1]["bs2_ref"],
            k_edges=K_EDGES_3D, nbar_3d=LENS_BINS_SPEC[1]["nbar_3d"], key=shot_key1,
        )
        return shells, jnp.concatenate([pk0, pk1], axis=0)

    thetas_loc = thetas_all[i0:i1]
    vecs_2d = np.zeros((n_loc, 146), dtype=np.float64)
    vecs_3d = np.zeros((n_loc, 4 * N_K_3D), dtype=np.float64)

    for loc_i in range(n_loc):
        g_idx = i0 + loc_i
        row = thetas_loc[loc_i]
        mode_name = STRESS_MODES[int(mode_ids_all[g_idx])] if mode_ids_all is not None else "in_dist"

        s8_i, om_i = float(row[0]), float(row[1])
        sig8_i = s8_i / math.sqrt(om_i / 0.3)
        c_i = make_cosmo(s8_i, om_i, FIDUCIAL_THETA["h"], FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"])
        a_ia_i, eta_ia_i = float(row[2]), float(row[3])
        b1_0_i, b1_1_i = float(row[4]), float(row[5])
        cm_i, cn_i, cm2_i, cn2_i = float(row[6]), float(row[7]), float(row[8]), float(row[9])
        nz_src_i = shift_nz_bins(z_grid, nz_src_fid, row[10:13])
        nz_lens_i = shift_nz_bins(z_grid, nz_lens_fid, row[13:15])
        a_bar_i = float(row[15])
        alpha_b2_i = float(row[16])
        alpha_blend_i = float(row[17])

        if mode_name == "catastrophic_photoz":
            nz_src_i, nz_lens_i = inject_catastrophic_photoz_outliers(z_grid, nz_src_i, nz_lens_i, f_out=0.05)

        lat = jax.random.normal(jax.random.key(args.seed + seed_base + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sk0 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx + 1)

        shells, pk3d_vec = _run_pm_unified(
            lat, jnp.asarray(om_i), jnp.asarray(sig8_i),
            jnp.asarray(b1_0_i), jnp.asarray(b1_1_i), jnp.asarray(alpha_b2_i), sk0, sk1
        )

        # Smooth baryonic feedback suppression at k > 0.25 h/Mpc
        kap, fg = beyond2pt.nbody_tomographic_convergence(
            c_i, shells, chi_edges, z_grid, nz_src_i,
            a_ia=a_ia_i, eta_ia=eta_ia_i, a_bar=a_bar_i, k_bar_hmpc=K_BAR_HMPC,
            nside=nside, lmax=lmax, nthreads=args.nthreads,
        )

        # Field-level 2D linear + quadratic galaxy bias on projected shells
        sh_sq = shells * shells
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)
        dg_lin = beyond2pt.nbody_lens_overdensity(c_i, shells, chi_edges, z_grid, nz_lens_i, b1=(b1_0_i, b1_1_i))
        dg_q = beyond2pt.nbody_lens_overdensity(
            c_i, sh_nl, chi_edges, z_grid, nz_lens_i,
            b1=(0.5 * alpha_b2_i * LENS_BINS_SPEC[0]["b2_ref"], 0.5 * alpha_b2_i * LENS_BINS_SPEC[1]["b2_ref"]),
        )
        dg = dg_lin + dg_q

        g1, g2 = kappa_to_shear_maps(kap, nside=nside, lmax=lmax, nthreads=args.nthreads)

        # Apply Euclid-DR1-calibrated unrecognized-blend multiplicative bias
        if mode_name == "extreme_baryon_blend":
            # Severe high-z tomographic blend mismatch well outside the DR1 calibration prior
            g1, g2 = BLEND_PRIOR.apply_to_shear(g1, g2, alpha_blend_i, dm_override=(-0.005, -0.025, -0.095))
        else:
            g1, g2 = BLEND_PRIOR.apply_to_shear(g1, g2, alpha_blend_i)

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
    f_gg_gk = np.sqrt(np.mean(z_all[:, 30:62] ** 2, axis=1, keepdims=True))
    if include_b2pt:
        f_b2 = np.sqrt(np.mean(z_all[:, 62:146] ** 2, axis=1, keepdims=True))
        f_3d = np.sqrt(np.mean(z_all[:, 146:] ** 2, axis=1, keepdims=True))
        return np.concatenate([t_moped, f_kk, f_gg_gk, f_b2, f_3d], axis=1)
    f_3d = np.sqrt(np.mean(z_all[:, 62:] ** 2, axis=1, keepdims=True))
    return np.concatenate([t_moped, f_kk, f_gg_gk, f_3d], axis=1)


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
        "legend.fontsize": 8.2,
        "figure.dpi": 180,
    })
    fig_paths = []

    # ------------------------------------------------------------------
    # Figure 1: 16-Nuisance Flow Calibration, Beyond-2pt FoM & (S_8, A_bar) Degeneracy
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    p1 = results["pillar1_16nuis_flow"]
    sel_key = p1["selected_model"]
    u_sel = p1["unified_3x2pt_3d_b2pt"][sel_key]
    p2_sel = p1["2pt_only_3x2pt_3d"][sel_key]

    # Panel A: Joint 2D TARP coverage curves
    ax = axes[0]
    cred = np.asarray(u_sel["tarp"]["credibility_levels"])
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    for lbl, d_m, col, ls in [
        (f"16-nuis Unified+b2pt ({sel_key})", u_sel, "#1b9e77", "-"),
        (f"16-nuis 2pt-only ({sel_key})", p2_sel, "#7570b3", "-."),
    ]:
        t = d_m["tarp"]
        ecp = np.asarray(t["ecp_mean"])
        std = np.asarray(t["ecp_std"])
        ax.plot(cred, ecp, color=col, ls=ls, lw=2.1,
                label=f"{lbl}\nIAE={t['integrated_abs_error']:.4f}, KS p={t['ks_pvalue']:.2f}")
        ax.fill_between(cred, ecp - std, ecp + std, color=col, alpha=0.13)
    ax.set_xlabel("Credibility level (1 - alpha)")
    ax.set_ylabel("Empirical coverage (TARP)")
    ax.set_title("A. 16-Nuisance Joint 2D TARP (400 Held-Out)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel B: Per-mock beyond-2pt FoM gain + epistemic width inset text
    ax = axes[1]
    r_2d = plot_data["fom_ratios_2d"]
    r_3d = plot_data["fom_ratios_3d"]
    bins = np.linspace(0.75, 1.85, 28)
    ax.hist(r_2d, bins=bins, alpha=0.60, color="#1b9e77", edgecolor="#0f5c45",
            label=f"2D (S8, Om) FoM gain\nmed {np.median(r_2d):.3f}x ({100*np.mean(r_2d>1):.0f}% > 1)")
    ax.hist(r_3d, bins=bins, alpha=0.45, color="#d95f02", edgecolor="#8c3b00",
            label=f"3D (S8, Om, A_bar) FoM gain\nmed {np.median(r_3d):.3f}x ({100*np.mean(r_3d>1):.0f}% > 1)")
    ax.axvline(1.0, color="k", ls="--", lw=1.1)
    ax.axvline(float(np.median(r_2d)), color="#1b9e77", ls="-", lw=2.0)
    ax.axvline(float(np.median(r_3d)), color="#d95f02", ls="-", lw=1.8)
    s8_ep = u_sel["metrics"]["epistemic_width_ratio"]["S_8"]
    om_ep = u_sel["metrics"]["epistemic_width_ratio"]["Omega_m"]
    ax.text(
        0.97, 0.62,
        f"Epistemic width:\nS8 = {s8_ep:.3f}x\nOm = {om_ep:.3f}x",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax.set_xlabel("Per-Mock FoM Ratio (Unified+b2pt / 2pt-only)")
    ax.set_ylabel("Held-Out Test Mocks")
    ax.set_title("B. Beyond-2pt FoM Retained Under 16 Nuisances")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel C: (S_8, A_bar) baryon degeneracy breaking (example held-out mock posterior)
    ax = axes[2]
    s3_2pt = plot_data["example_3d_2pt"]
    s3_uni = plot_data["example_3d_uni"]
    th_ex = plot_data["example_3d_truth"]
    ax.scatter(s3_2pt[:, 2], s3_2pt[:, 0], s=7, alpha=0.25, color="#7570b3", label="2pt-only (3x2pt+3D)")
    ax.scatter(s3_uni[:, 2], s3_uni[:, 0], s=7, alpha=0.35, color="#1b9e77", label="Unified+b2pt (peaks+MFs+ST)")
    ax.scatter([th_ex[2]], [th_ex[0]], marker="*", s=180, color="#cc0000", zorder=5, label="Mock truth")
    b3 = results["pillar1_baryon_degeneracy_3d"]
    ax.text(
        0.03, 0.97,
        f"Mean corr(S8, A_bar):\n  2pt: {b3['2pt_only']['mean_corr_s8_abar']:+.3f}\n"
        f"  uni+b2pt: {b3['unified_b2pt']['mean_corr_s8_abar']:+.3f}\n"
        f"Med sig(A_bar): {b3['2pt_only']['median_sigma_abar']:.3f} -> {b3['unified_b2pt']['median_sigma_abar']:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax.set_xlabel(r"AGN Baryonic Feedback Amplitude $A_{\rm bar}$")
    ax.set_ylabel(r"$S_8$")
    ax.set_title(r"C. Breaking $(S_8, A_{\rm bar})$ Degeneracy with Beyond-2pt")
    ax.set_xlim(A_BAR_BOUNDS[0], A_BAR_BOUNDS[1])
    ax.set_ylim(SBI_PRIOR_BOUNDS_2D[0][0], SBI_PRIOR_BOUNDS_2D[0][1])
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    fig.suptitle("River 3 Wave 11 (Strictly Mock): 16-Nuisance Baryon + b2 + Euclid-DR1-Blend RQ-NSF Flow SBI", y=1.01, fontsize=12)
    fig.tight_layout()
    p1_path = fig_dir / "r3_w11_16nuis_flow_calibration_and_baryon_degeneracy.png"
    fig.savefig(p1_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p1_path))

    # ------------------------------------------------------------------
    # Figure 2: Post-Marginalization Stress-Test Closure (Wave 10 vs Wave 11)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    p2_m = results["pillar2_stress_closure"]["per_mode"]
    mode_names = list(STRESS_MODES)
    short_lbls = ["AGN Baryons\n(in-prior)", "NL Bias b2\n(in-prior)", "MegaCam\nPSF (<5')", "Catastrophic\nPhoto-z (5%)", "Extreme Bar.\n+Blend (OOD)"]
    x_m = np.arange(len(mode_names))
    w = 0.25

    # Panel A: S_8 bias (Wave 10 unmodeled vs Wave 11 16-nuis Flow vs Wave 11 C(theta) 2pt)
    ax = axes[0]
    w10_s8 = [WAVE10_REF_BIAS.get(mn, (np.nan, np.nan))[0] for mn in mode_names]
    w11_u_s8 = [p2_m[mn]["flow_unified"]["sbc"]["per_param"]["S_8"]["mean_bias_sigma"] for mn in mode_names]
    w11_c_s8 = [p2_m[mn]["cth_gauss_2pt"]["sbc"]["per_param"]["S_8"]["mean_bias_sigma"] for mn in mode_names]

    ax.bar(x_m - w, [np.clip(v, -8, 8) if np.isfinite(v) else 0.0 for v in w10_s8], width=w,
           color="#999999", alpha=0.75, label="Wave 10 (13-nuis, unmodeled)")
    b_u = ax.bar(x_m, [np.clip(v, -8, 8) for v in w11_u_s8], width=w, color="#1b9e77", label="Wave 11 Flow (16-nuis uni+b2pt)")
    b_c = ax.bar(x_m + w, [np.clip(v, -8, 8) for v in w11_c_s8], width=w, color="#e7298a", label="Wave 11 C(th) Gauss (2pt-only)")
    for bars, raws in ((b_u, w11_u_s8), (b_c, w11_c_s8)):
        for bar, rv in zip(bars, raws):
            if abs(rv) > 8.0:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + (0.25 if v > 0 else -0.35),
                        f"{rv:+.1f}", ha="center", va="bottom" if v > 0 else "top", fontsize=7.0, rotation=90)
    ax.axhspan(-0.5, 0.5, color="#1b9e77", alpha=0.12, label="Target |bias| < 0.5s")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbls, fontsize=8.3)
    ax.set_ylim(-9.5, 9.5)
    ax.set_ylabel(r"Mean Bias $\Delta S_8 / \sigma$ (clipped at $\pm 8\sigma$)")
    ax.set_title(r"A. $S_8$ Bias Closure: Wave 10 $\rightarrow$ Wave 11")
    ax.legend(loc="lower left", frameon=True, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Omega_m bias
    ax = axes[1]
    w10_om = [WAVE10_REF_BIAS.get(mn, (np.nan, np.nan))[1] for mn in mode_names]
    w11_u_om = [p2_m[mn]["flow_unified"]["sbc"]["per_param"]["Omega_m"]["mean_bias_sigma"] for mn in mode_names]
    w11_c_om = [p2_m[mn]["cth_gauss_2pt"]["sbc"]["per_param"]["Omega_m"]["mean_bias_sigma"] for mn in mode_names]

    ax.bar(x_m - w, [np.clip(v, -8, 8) if np.isfinite(v) else 0.0 for v in w10_om], width=w,
           color="#999999", alpha=0.75, label="Wave 10 (13-nuis, unmodeled)")
    b_u = ax.bar(x_m, [np.clip(v, -8, 8) for v in w11_u_om], width=w, color="#1b9e77", label="Wave 11 Flow (16-nuis uni+b2pt)")
    b_c = ax.bar(x_m + w, [np.clip(v, -8, 8) for v in w11_c_om], width=w, color="#e7298a", label="Wave 11 C(th) Gauss (2pt-only)")
    for bars, raws in ((b_u, w11_u_om), (b_c, w11_c_om)):
        for bar, rv in zip(bars, raws):
            if abs(rv) > 8.0:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + (0.25 if v > 0 else -0.35),
                        f"{rv:+.1f}", ha="center", va="bottom" if v > 0 else "top", fontsize=7.0, rotation=90)
    ax.axhspan(-0.5, 0.5, color="#1b9e77", alpha=0.12, label="Target |bias| < 0.5s")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbls, fontsize=8.3)
    ax.set_ylim(-9.5, 9.5)
    ax.set_ylabel(r"Mean Bias $\Delta \Omega_m / \sigma$ (clipped at $\pm 8\sigma$)")
    ax.set_title(r"B. $\Omega_m$ Bias Closure: Wave 10 $\rightarrow$ Wave 11")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Joint 2D TARP 68% Coverage
    ax = axes[2]
    for idx, (mkey, mlbl, col) in enumerate([
        ("flow_unified", "Flow SBI (16-nuis uni+b2pt)", "#1b9e77"),
        ("flow_2pt", "Flow SBI (16-nuis 2pt-only)", "#7570b3"),
        ("cth_gauss_2pt", "C(th) Gauss (2pt-only)", "#e7298a"),
    ]):
        vals = [100.0 * p2_m[mn][mkey]["tarp"]["ecp_68"] for mn in mode_names]
        ax.bar(x_m + (idx - 1) * w, vals, width=w, color=col, label=mlbl)
    ax.axhline(68.27, color="k", ls="--", lw=1.2, label="Nominal 68.3%")
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_lbls, fontsize=8.3)
    ax.set_ylabel("Joint 2D TARP 68% Coverage (%)")
    ax.set_title("C. Joint Coverage Under 5 Stress Modes")
    ax.set_ylim(0, 90)
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("River 3 Wave 11 (Strictly Mock): Post-Marginalization Stress-Test Closure (5 x 100 N-Body Mocks)", y=1.01, fontsize=12)
    fig.tight_layout()
    p2_path = fig_dir / "r3_w11_post_marginalization_stress_closure.png"
    fig.savefig(p2_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p2_path))

    # ------------------------------------------------------------------
    # Figure 3: Upgraded PreUnblindingOODGuard (Dedicated probe_tension + Dual Gate)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    ood_res = results["pillar2_ood_guard"]
    mode_cols = {
        "baryons_agn": "#1b9e77",
        "nonlinear_bias_b2": "#66a61e",
        "megacam_sparse_psf": "#7570b3",
        "catastrophic_photoz": "#e7298a",
        "extreme_baryon_blend": "#d95f02",
    }

    # Panel A: ROC curves for dedicated probe_tension vs dual_gate_z on OOD modes
    ax = axes[0]
    s_in_pt = plot_data["ood_scores_test"]["probe_tension"]
    s_in_dg = plot_data["ood_scores_test"]["dual_gate_z"]
    for mn in ("megacam_sparse_psf", "extreme_baryon_blend", "catastrophic_photoz"):
        for ck, s_in_c, ls, tag in [
            ("probe_tension", s_in_pt, "-", "PT"),
            ("dual_gate_z", s_in_dg, "--", "Dual"),
        ]:
            s_ood = plot_data["ood_scores_stress"][mn][ck]
            all_thr = np.sort(np.unique(np.concatenate([s_in_c, s_ood])))[::-1]
            fprs = np.concatenate([[0.0], [np.mean(s_in_c >= t) for t in all_thr], [1.0]])
            tprs = np.concatenate([[0.0], [np.mean(s_ood >= t) for t in all_thr], [1.0]])
            roc_m = ood_res["per_mode"][mn][ck]
            ax.plot(fprs, tprs, color=mode_cols[mn], ls=ls, lw=1.9,
                    label=f"{mn[:11]} ({tag}): AUC={roc_m['auroc']:.2f}, TPR={100*roc_m['tpr_at_target_fpr']:.0f}%")
    ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
    ax.axvline(0.05, color="#cc0000", ls=":", lw=1.3, label="5% FPR gate")
    ax.set_xlabel("False Positive Rate (400 Held-Out In-Dist Mocks)")
    ax.set_ylabel("True Positive Rate (OOD Detection)")
    ax.set_title("A. Dedicated probe_tension vs Dual-Gate ROC")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", frameon=True, fontsize=7.1)
    ax.grid(alpha=0.25)

    # Panel B: Dedicated probe_tension score distributions (in-dist vs in-prior vs OOD)
    ax = axes[1]
    thr_pt = ood_res["val_thresholds_5pct"]["probe_tension"]
    lo_s = 0.0
    hi_s = float(min(np.quantile(np.concatenate([plot_data["ood_scores_stress"][mn]["probe_tension"] for mn in mode_names]), 0.96), 25.0))
    hi_s = max(hi_s, thr_pt + 4.0)
    bins_s = np.linspace(lo_s, hi_s, 32)
    ax.hist(np.clip(s_in_pt, lo_s, hi_s), bins=bins_s, density=True, alpha=0.50, color="#333333", label="In-dist test (400)")
    for mn in mode_names:
        s_ood = np.clip(plot_data["ood_scores_stress"][mn]["probe_tension"], lo_s, hi_s)
        ax.hist(s_ood, bins=bins_s, density=True, histtype="step", lw=1.8, color=mode_cols[mn], label=mn)
    ax.axvline(thr_pt, color="#cc0000", ls="--", lw=1.6, label=f"Val 5% FPR thr ({thr_pt:.2f})")
    ax.set_xlabel("Dedicated Cross-Probe Tension Score")
    ax.set_ylabel("Density")
    ax.set_title("B. probe_tension: In-Prior Quiet vs OOD Alarm")
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel C: Channel x Mode TPR@5%FPR (AUROC) heatmap
    ax = axes[2]
    comp_keys = ["mahalanobis", "flow_nll", "ppc_chi2", "probe_tension", "combined_max_z", "dual_gate_z"]
    comp_lbls = ["Maha(x)", "Flow -logp", "PPC chi2", "Probe Tens.", "Comb Max", "Dual Gate"]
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
                    ha="center", va="center", fontsize=7.4, color=txt_col, fontweight="bold")
    ax.set_xticks(np.arange(len(comp_keys)))
    ax.set_xticklabels(comp_lbls, rotation=22, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(mode_names)))
    ax.set_yticklabels(["AGN (in)", "NL b2 (in)", "PSF <5'", "Photo-z 5%", "Ext Bar+Bl"])
    ax.set_title("C. TPR@5%FPR (AUROC) by OOD Channel")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("TPR at 5% FPR (%)")

    fig.suptitle("River 3 Wave 11 (Strictly Mock): Upgraded PreUnblindingOODGuard with Dedicated probe_tension Alarm", y=1.01, fontsize=12)
    fig.tight_layout()
    p3_path = fig_dir / "r3_w11_ood_guard_probe_tension_and_roc.png"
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
        print(f"[ARCHIVE] Loading compact 6,500-mock bundle from {REUSABLE_ARCHIVE_PATH}")
        arc = np.load(REUSABLE_ARCHIVE_PATH)
        nuis_thetas = arc["nuis_thetas"]
        nuis_2d = arc["nuis_2d"]
        nuis_3d = arc["nuis_3d"]
        st_thetas = arc["stress_thetas"]
        st_2d = arc["stress_2d"]
        st_3d = arc["stress_3d"]
        st_mode_ids = arc["stress_mode_ids"]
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
        st_thetas, st_2d, st_3d, st_mode_ids = _load_suite("stress_suite")
        assert nuis_thetas.shape[0] == N_NUIS_TOTAL, f"Expected {N_NUIS_TOTAL}, got {nuis_thetas.shape[0]}"
        assert st_thetas.shape[0] == N_STRESS_TOTAL, f"Expected {N_STRESS_TOTAL}, got {st_thetas.shape[0]}"
        assert st_mode_ids is not None

        _atomic_save_npz(
            Path(args.tmp_dir),
            REUSABLE_ARCHIVE_PATH,
            nuis_thetas=nuis_thetas,
            nuis_2d=nuis_2d,
            nuis_3d=nuis_3d,
            stress_thetas=st_thetas,
            stress_2d=st_2d,
            stress_3d=st_3d,
            stress_mode_ids=st_mode_ids,
            balrog_cal_json=np.asarray(json.dumps(balrog_cal)),
            area_unions=np.asarray(area_unions),
            area_overlap=np.asarray(area_overlap),
        )
        print(f"[ARCHIVE] Saved compact reusable 6,500-mock bundle to {REUSABLE_ARCHIVE_PATH}")

    th_nuis_tr = nuis_thetas[:N_NUIS_TRAIN]
    th_nuis_va = nuis_thetas[N_NUIS_TRAIN : N_NUIS_TRAIN + N_NUIS_VAL]
    th_nuis_te = nuis_thetas[N_NUIS_TRAIN + N_NUIS_VAL :]
    th_cosmo_tr = th_nuis_tr[:, :2]
    th_cosmo_va = th_nuis_va[:, :2]
    th_cosmo_te = th_nuis_te[:, :2]
    th_3d_tr = th_nuis_tr[:, [0, 1, 15]]
    th_3d_va = th_nuis_va[:, [0, 1, 15]]
    th_3d_te = th_nuis_te[:, [0, 1, 15]]

    th_fid_18 = np.array([
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"],
        FIDUCIAL_THETA["A_IA"], FIDUCIAL_THETA["eta_IA"],
        FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"],
        balrog_cal["empirical_cm"], balrog_cal["empirical_cn"],
        balrog_cal["empirical_cm2"], balrog_cal["empirical_cn2"],
        0.0, 0.0, 0.0, 0.0, 0.0,
        FIDUCIAL_THETA["A_bar"], FIDUCIAL_THETA["alpha_b2"], FIDUCIAL_THETA["alpha_blend"],
    ], dtype=np.float64)

    # =========================================================================
    # PILLAR 1: 16-Nuisance Flow SBI (Strict Validation-Only Model Selection!)
    # =========================================================================
    print("[PILLAR 1] Training 16-nuisance RQ-NSF Flow candidates (strict val-NLL selection)...")
    candidate_specs = {
        "flow_4l_h48": dict(n_ensemble=10, n_layers=4, n_bins=8, bound=5.0, hidden_dims=(48, 48),
                            n_epochs=750, batch_size=128, lr=1.5e-3, weight_decay=1e-3, patience=75,
                            use_logit_prior=False, seed=11026),
        "flow_4l_h64": dict(n_ensemble=10, n_layers=4, n_bins=8, bound=5.0, hidden_dims=(64, 64),
                            n_epochs=750, batch_size=128, lr=1.5e-3, weight_decay=1e-3, patience=75,
                            use_logit_prior=False, seed=11526),
        "flow_6l_h48": dict(n_ensemble=10, n_layers=6, n_bins=8, bound=5.0, hidden_dims=(48, 48),
                            n_epochs=750, batch_size=128, lr=1.2e-3, weight_decay=1e-3, patience=75,
                            use_logit_prior=False, seed=12026),
    }

    pillar1: dict = {}
    trained_models: dict = {}
    foms_2d_by_model: dict[str, dict[str, np.ndarray]] = {k: {} for k in candidate_specs}

    for probe_name, inc_b2pt in [("2pt_only_3x2pt_3d", False), ("unified_3x2pt_3d_b2pt", True)]:
        if inc_b2pt:
            y_all = np.concatenate([nuis_2d, nuis_3d], axis=1)
            y_st = np.concatenate([st_2d, st_3d], axis=1)
        else:
            # 2pt_only: exact 62-D 2D 3x2pt [kk(30), gg(8), gk(24)] + 72-D 3D P0/P2 = 134-D
            y_all = np.concatenate([nuis_2d[:, :62], nuis_3d], axis=1)
            y_st = np.concatenate([st_2d[:, :62], st_3d], axis=1)

        y_tr = y_all[:N_NUIS_TRAIN]
        y_va = y_all[N_NUIS_TRAIN : N_NUIS_TRAIN + N_NUIS_VAL]
        y_te = y_all[N_NUIS_TRAIN + N_NUIS_VAL :]

        # 18-parameter MOPED compressor fit strictly on 5,200 training mocks
        comp = sm.fit_multiparam_moped_compressor(
            th_nuis_tr, y_tr, theta_fid=th_fid_18, n_cosmo=2, degree=1, ridge=1e-3, lw_shrink=0.05
        )
        # Include nuisance-marginalized cosmology MOPED + cosmology/IA/bias/crowding/baryon/b2/blend MOPED
        b_sel = np.vstack([comp["b_marg_cosmo"], comp["b_moped"][[0, 1, 2, 3, 4, 5, 7, 15, 16, 17]]])
        t_tr = _extract_probe_features(y_tr, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_va = _extract_probe_features(y_va, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_te = _extract_probe_features(y_te, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_st = _extract_probe_features(y_st, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)

        probe_dict: dict = {
            "n_dim_data": int(y_all.shape[1]),
            "n_dim_moped_features": int(t_tr.shape[1]),
        }
        models_p = {}
        samps_te_p = {}
        for ckey, ckw in candidate_specs.items():
            flow = sm.ConditionalSplineFlowEnsemble.train(
                t_tr, th_cosmo_tr, t_va, th_cosmo_va, SBI_PRIOR_BOUNDS_2D, **ckw
            )
            # Exact ensemble validation NLL in physical parameter units (strictly validation-only!)
            val_nll_phys = float(-np.mean(flow.log_prob(t_va, th_cosmo_va)))
            s_te = flow.sample(t_te, n_samples=2000, seed=505)
            sbc = sm.sbc_rank_test(s_te, th_cosmo_te, ("S_8", "Omega_m"))
            tarp = sm.tarp_coverage_test(s_te, th_cosmo_te, seed=606)
            met = sm.posterior_summary_metrics(s_te, th_cosmo_te, ("S_8", "Omega_m"))
            probe_dict[ckey] = {
                "val_nll_physical": val_nll_phys,
                "member_val_losses": [float(v) for v in flow.val_losses],
                "sbc": sbc,
                "tarp": tarp,
                "metrics": met,
            }
            models_p[ckey] = flow
            samps_te_p[ckey] = s_te
            foms = np.array([
                1.0 / math.sqrt(max(float(np.linalg.det(np.cov(s_te[i], rowvar=False))), 1e-30))
                for i in range(N_NUIS_TEST)
            ])
            foms_2d_by_model[ckey][probe_name] = foms
            print(
                f"       [{probe_name} | {ckey}] valNLL={val_nll_phys:.4f} | "
                f"S8_ep={met['epistemic_width_ratio']['S_8']:.3f}x, Om_ep={met['epistemic_width_ratio']['Omega_m']:.3f}x | "
                f"TARP 68/95={100*tarp['ecp_68']:.1f}%/{100*tarp['ecp_95']:.1f}%, "
                f"IAE={tarp['integrated_abs_error']:.4f}, KS_p={tarp['ks_pvalue']:.3f} | FoM={met['median_fom_2d']:.0f}"
            )

        pillar1[probe_name] = probe_dict
        trained_models[probe_name] = {
            "comp": comp, "b_sel": b_sel, "models": models_p, "samps_te": samps_te_p,
            "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "y_st": y_st,
            "t_tr": t_tr, "t_va": t_va, "t_te": t_te, "t_st": t_st,
        }

    # STRICT VALIDATION-ONLY MODEL SELECTION (zero test-set peeking!)
    val_nlls_u = {ck: pillar1["unified_3x2pt_3d_b2pt"][ck]["val_nll_physical"] for ck in candidate_specs}
    selected_key = min(val_nlls_u, key=val_nlls_u.get)
    pillar1["selected_model"] = selected_key
    pillar1["selection_criterion"] = "minimum_ensemble_validation_nll_physical_strict_no_test_peeking"
    pillar1["validation_nll_comparison_unified"] = val_nlls_u
    print(f"[PILLAR 1] Strictly validation-selected production Flow model: {selected_key} (val NLL = {val_nlls_u[selected_key]:.4f})")

    fom_ratios_2d = (
        foms_2d_by_model[selected_key]["unified_3x2pt_3d_b2pt"]
        / np.maximum(foms_2d_by_model[selected_key]["2pt_only_3x2pt_3d"], 1e-30)
    )
    pillar1["beyond2pt_fom_gain_2d"] = {
        "median_per_mock_gain": float(np.median(fom_ratios_2d)),
        "iqr_per_mock_gain": [float(np.quantile(fom_ratios_2d, 0.25)), float(np.quantile(fom_ratios_2d, 0.75))],
        "frac_positive_gain": float(np.mean(fom_ratios_2d > 1.0)),
        "ratio_of_medians": float(
            np.median(foms_2d_by_model[selected_key]["unified_3x2pt_3d_b2pt"])
            / max(float(np.median(foms_2d_by_model[selected_key]["2pt_only_3x2pt_3d"])), 1e-30)
        ),
    }

    # =========================================================================
    # PILLAR 1B: 3D (S_8, Omega_m, A_bar) Flow SBI — Baryon Degeneracy Breaking
    # =========================================================================
    print("[PILLAR 1B] Training 3D (S_8, Omega_m, A_bar) Flow SBI to quantify baryon degeneracy breaking...")
    tu = trained_models["unified_3x2pt_3d_b2pt"]
    t2 = trained_models["2pt_only_3x2pt_3d"]
    use_logit_sel = candidate_specs[selected_key]["use_logit_prior"]
    flow3d_kw = dict(
        n_ensemble=8, n_layers=4, n_bins=8, bound=5.5, hidden_dims=(64, 64),
        n_epochs=600, batch_size=128, lr=1.5e-3, weight_decay=5e-4, patience=60,
        use_logit_prior=use_logit_sel,
    )
    flow3d_2pt = sm.ConditionalSplineFlowEnsemble.train(
        t2["t_tr"], th_3d_tr, t2["t_va"], th_3d_va, SBI_PRIOR_BOUNDS_3D, seed=13026, **flow3d_kw
    )
    flow3d_uni = sm.ConditionalSplineFlowEnsemble.train(
        tu["t_tr"], th_3d_tr, tu["t_va"], th_3d_va, SBI_PRIOR_BOUNDS_3D, seed=13526, **flow3d_kw
    )
    s3_2pt_te = flow3d_2pt.sample(t2["t_te"], n_samples=2000, seed=611)
    s3_uni_te = flow3d_uni.sample(tu["t_te"], n_samples=2000, seed=611)

    def _summarize_3d_baryon(samps3: np.ndarray, truth3: np.ndarray) -> tuple[dict, np.ndarray]:
        n_m = samps3.shape[0]
        corrs_s8_ab = np.zeros(n_m)
        sig_ab = np.zeros(n_m)
        foms3 = np.zeros(n_m)
        for i in range(n_m):
            c = np.cov(samps3[i], rowvar=False)
            corrs_s8_ab[i] = c[0, 2] / max(math.sqrt(max(c[0, 0] * c[2, 2], 1e-30)), 1e-30)
            sig_ab[i] = math.sqrt(max(c[2, 2], 1e-30))
            foms3[i] = 1.0 / math.sqrt(max(float(np.linalg.det(c)), 1e-30))
        sbc3 = sm.sbc_rank_test(samps3, truth3, ("S_8", "Omega_m", "A_bar"))
        tarp3 = sm.tarp_coverage_test(samps3, truth3, seed=612)
        return {
            "mean_corr_s8_abar": float(np.mean(corrs_s8_ab)),
            "median_corr_s8_abar": float(np.median(corrs_s8_ab)),
            "median_sigma_abar": float(np.median(sig_ab)),
            "median_fom_3d": float(np.median(foms3)),
            "sbc": sbc3,
            "tarp": tarp3,
        }, foms3

    b3_2pt, foms3_2pt = _summarize_3d_baryon(s3_2pt_te, th_3d_te)
    b3_uni, foms3_uni = _summarize_3d_baryon(s3_uni_te, th_3d_te)
    fom_ratios_3d = foms3_uni / np.maximum(foms3_2pt, 1e-30)
    baryon_degen_3d = {
        "2pt_only": b3_2pt,
        "unified_b2pt": b3_uni,
        "sigma_abar_reduction_frac": float(1.0 - b3_uni["median_sigma_abar"] / max(b3_2pt["median_sigma_abar"], 1e-30)),
        "fom_3d_median_per_mock_gain": float(np.median(fom_ratios_3d)),
        "fom_3d_frac_positive_gain": float(np.mean(fom_ratios_3d > 1.0)),
    }
    print(
        f"       [3D Baryon Degeneracy] corr(S8, A_bar): 2pt={b3_2pt['mean_corr_s8_abar']:+.3f} -> "
        f"uni+b2pt={b3_uni['mean_corr_s8_abar']:+.3f} | sig(A_bar): {b3_2pt['median_sigma_abar']:.3f} -> "
        f"{b3_uni['median_sigma_abar']:.3f} ({100*baryon_degen_3d['sigma_abar_reduction_frac']:+.1f}%) | "
        f"3D FoM gain={baryon_degen_3d['fom_3d_median_per_mock_gain']:.3f}x"
    )

    # Pick an interior mock near fiducial for the Panel C contour scatter
    ex_idx = int(np.argmin(np.sum(((th_3d_te - np.array([0.79, 0.315, 0.35])) / np.array([0.05, 0.05, 0.15])) ** 2, axis=1)))

    # =========================================================================
    # PILLAR 2A: Post-Marginalization Stress-Test Closure (5 x 100 Mocks)
    # =========================================================================
    print("[PILLAR 2A] Evaluating 16-nuisance Flow SBI vs C(theta) Gaussian on 5 stress modes...")
    flow_u = tu["models"][selected_key]
    flow_2 = t2["models"][selected_key]
    su_te = tu["samps_te"][selected_key]

    m2_tr = (t2["y_tr"] - t2["comp"]["d_mean"][None, :]) @ t2["comp"]["b_marg_cosmo"].T
    m2_te = (t2["y_te"] - t2["comp"]["d_mean"][None, :]) @ t2["comp"]["b_marg_cosmo"].T
    m2_st = (t2["y_st"] - t2["comp"]["d_mean"][None, :]) @ t2["comp"]["b_marg_cosmo"].T
    mean_emu_2, cov_emu_2 = _fit_binned_cosmo_cov_2d_moped(th_cosmo_tr, m2_tr, n_bins_1d=3)

    gau_2_te = sm.gaussian_posterior_grid_2d_cosmo_cov(
        m2_te, mean_emu_2, cov_emu_2, SBI_PRIOR_BOUNDS_2D, n_grid=80, n_samples=2000, batch_grid=128, seed=701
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

    s_flow_u_st = flow_u.sample(tu["t_st"], n_samples=2000, seed=801)
    s_flow_2_st = flow_2.sample(t2["t_st"], n_samples=2000, seed=803)
    gau_2_st = sm.gaussian_posterior_grid_2d_cosmo_cov(
        m2_st, mean_emu_2, cov_emu_2, SBI_PRIOR_BOUNDS_2D, n_grid=80, n_samples=2000, batch_grid=128, seed=804
    )
    s_gau_2_st = gau_2_st["samples"]

    per_mode_stress = {}
    for m_id, m_name in enumerate(STRESS_MODES):
        sel = st_mode_ids == m_id
        th_m = st_thetas[sel, :2]
        mode_res = {"n_mocks": int(np.sum(sel))}
        for mkey, samps_all in [
            ("flow_unified", s_flow_u_st),
            ("flow_2pt", s_flow_2_st),
            ("cth_gauss_2pt", s_gau_2_st),
        ]:
            sm_m = samps_all[sel]
            mode_res[mkey] = {
                "sbc": sm.sbc_rank_test(sm_m, th_m, ("S_8", "Omega_m")),
                "tarp": sm.tarp_coverage_test(sm_m, th_m, seed=808),
                "metrics": sm.posterior_summary_metrics(sm_m, th_m, ("S_8", "Omega_m")),
            }
        per_mode_stress[m_name] = mode_res
        fu = mode_res["flow_unified"]
        cg = mode_res["cth_gauss_2pt"]
        print(
            f"       [{m_name}] Flow(uni) bias=({fu['sbc']['per_param']['S_8']['mean_bias_sigma']:+.2f}s, "
            f"{fu['sbc']['per_param']['Omega_m']['mean_bias_sigma']:+.2f}s) TARP68={100*fu['tarp']['ecp_68']:.1f}% | "
            f"C(th)2pt bias=({cg['sbc']['per_param']['S_8']['mean_bias_sigma']:+.2f}s, "
            f"{cg['sbc']['per_param']['Omega_m']['mean_bias_sigma']:+.2f}s) TARP68={100*cg['tarp']['ecp_68']:.1f}%"
        )

    # =========================================================================
    # PILLAR 2B: Upgraded PreUnblindingOODGuard (Dedicated probe_tension Alarm)
    # =========================================================================
    print("[PILLAR 2B] Fitting & calibrating upgraded PreUnblindingOODGuard strictly on train+val...")
    probe_slices_unified = {
        "cl_kk": slice(0, 30),
        "3x2pt_2d": slice(0, 62),
        "b2pt": slice(62, 146),
        "p3d": slice(146, 218),
    }
    su_va = flow_u.sample(tu["t_va"], n_samples=500, seed=901)
    ood_guard = sm.PreUnblindingOODGuard.fit(
        tu["t_tr"], tu["y_tr"], th_cosmo_tr,
        tu["t_va"], tu["y_va"], su_va,
        probe_slices=probe_slices_unified,
        lw_shrink_x=0.02, lw_shrink_data=0.05, n_ppc_draws=48,
        flow_layers=4, flow_epochs=350, seed=909,
    )
    alarms_te = ood_guard.evaluate_alarms(tu["t_te"], tu["y_te"], su_te, seed=910)
    alarms_st = ood_guard.evaluate_alarms(tu["t_st"], tu["y_st"], s_flow_u_st, seed=911)
    sc_test = alarms_te["scores"]
    sc_st_all = alarms_st["scores"]

    ood_per_mode = {}
    ood_scores_stress_plot = {}
    for m_id, m_name in enumerate(STRESS_MODES):
        sel = st_mode_ids == m_id
        ood_scores_stress_plot[m_name] = {k: v[sel] for k, v in sc_st_all.items()}
        m_dict = {}
        for ck in sc_test.keys():
            roc = sm.compute_roc_metrics(sc_test[ck], sc_st_all[ck][sel], target_fpr=0.05)
            vthr = ood_guard.val_thresholds_5pct[ck]
            roc["val_calibrated_threshold_5pct"] = float(vthr)
            roc["test_fpr_at_val_5pct"] = float(np.mean(sc_test[ck] > vthr))
            roc["ood_tpr_at_val_5pct"] = float(np.mean(sc_st_all[ck][sel] > vthr))
            m_dict[ck] = roc
        m_dict["alarm_rates_val_5pct"] = {
            "alarm_combined_max": float(np.mean(alarms_st["alarm_combined_max"][sel])),
            "alarm_probe_tension": float(np.mean(alarms_st["alarm_probe_tension"][sel])),
            "alarm_dual_5pct": float(np.mean(alarms_st["alarm_dual_5pct"][sel])),
            "alarm_any_primary": float(np.mean(alarms_st["alarm_any_primary"][sel])),
        }
        ood_per_mode[m_name] = m_dict
        pt = m_dict["probe_tension"]
        dg = m_dict["dual_gate_z"]
        print(
            f"       [OOD {m_name}] probe_tension AUROC={pt['auroc']:.3f}, TPR@5%={100*pt['tpr_at_target_fpr']:.1f}% | "
            f"dual_gate AUROC={dg['auroc']:.3f}, TPR@5%={100*dg['tpr_at_target_fpr']:.1f}% "
            f"(test FPR={100*dg['test_fpr_at_val_5pct']:.1f}%)"
        )

    results = {
        "meta": {
            "wave": "River 3 Wave 11",
            "strictly_mock_based": True,
            "hard_blinding_wall_enforced": True,
            "euclid_dr1_blend_anchor": {
                "dr1_s1_s4_ref": list(BLEND_PRIOR.dr1_s1_s4_ref),
                "mapped_3bin_dm_fid": list(BLEND_PRIOR.dm_fid_bins),
                "alpha_blend_prior": f"N({BLEND_PRIOR.alpha_mean}, {BLEND_PRIOR.alpha_std}) clipped [{BLEND_PRIOR.alpha_min}, {BLEND_PRIOR.alpha_max}]",
            },
            "baryon_prior": f"A_bar ~ U({A_BAR_BOUNDS[0]}, {A_BAR_BOUNDS[1]}), k_bar = {K_BAR_HMPC} h/Mpc",
            "nonlinear_bias_prior": "alpha_b2 ~ N(0.75, 0.50) clipped [-0.50, 2.00] scaling (b2_ref, bs2_ref) in 3D+2D",
            "n_nuisance_params": 16,
            "param_names": list(NUIS16_PARAM_NAMES),
            "area_unions_deg2": area_unions,
            "area_desi_overlap_deg2": area_overlap,
            "n_nuis_train": N_NUIS_TRAIN,
            "n_nuis_val": N_NUIS_VAL,
            "n_nuis_test": N_NUIS_TEST,
            "n_stress_per_mode": N_PER_STRESS,
            "stress_modes": list(STRESS_MODES),
            "reusable_archive": str(REUSABLE_ARCHIVE_PATH),
            "elapsed_sec": float(time.time() - t0),
        },
        "pillar1_16nuis_flow": pillar1,
        "pillar1_baryon_degeneracy_3d": baryon_degen_3d,
        "pillar2_stress_closure": {
            "in_dist_reference": in_dist_ref,
            "per_mode": per_mode_stress,
        },
        "pillar2_ood_guard": {
            "marginal_flow_val_loss": float(ood_guard.marginal_flow.val_loss),
            "cal_medians": ood_guard.cal_medians,
            "cal_mads": ood_guard.cal_mads,
            "val_thresholds_5pct": ood_guard.val_thresholds_5pct,
            "in_dist_test_alarm_fpr": {
                "alarm_combined_max": float(np.mean(alarms_te["alarm_combined_max"])),
                "alarm_probe_tension": float(np.mean(alarms_te["alarm_probe_tension"])),
                "alarm_dual_5pct": float(np.mean(alarms_te["alarm_dual_5pct"])),
                "alarm_any_primary": float(np.mean(alarms_te["alarm_any_primary"])),
            },
            "per_mode": ood_per_mode,
        },
    }

    plot_data = {
        "fom_ratios_2d": fom_ratios_2d,
        "fom_ratios_3d": fom_ratios_3d,
        "example_3d_2pt": s3_2pt_te[ex_idx],
        "example_3d_uni": s3_uni_te[ex_idx],
        "example_3d_truth": th_3d_te[ex_idx],
        "ood_scores_test": sc_test,
        "ood_scores_stress": ood_scores_stress_plot,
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
    p.add_argument("--mode", choices=["prep", "nuis_suite", "stress_suite", "analyze"], required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-per-shard", type=int, default=60)
    p.add_argument("--nside", type=int, default=512)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=1200.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--nthreads", type=int, default=24)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument("--out-json", type=str, default="results/unions_baryon_b2_blend_sbi.json")
    p.add_argument("--fig-dir", type=str, default="/project/6001537/cmurray/holiday_watershed/figures")
    p.add_argument("--from-archive", action="store_true")
    args = p.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode in ("nuis_suite", "stress_suite"):
        run_mock_suite_shard(args, args.mode)
    elif args.mode == "analyze":
        run_analyze(args)


if __name__ == "__main__":
    main()
