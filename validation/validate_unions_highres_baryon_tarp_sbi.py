#!/usr/bin/env python3
"""River 3 Wave 12: High-Resolution nside=1024 Baryon Degeneracy Breaking, DR1 R_sel Blend Prior & 2D TARP Closure.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections;
zero real galaxy shear is ever read, computed, or plotted).

Extends River 3 Wave 11 (`nside=512`, `ell <= 950`, `theta >= 4'`) to native `nside=1024`
(`ell <= 2000`, smoothing scales down to `theta = 1.8'`, plus differentiable multi-scale
wavelet L1-norm via `beyond2pt.soft_wavelet_l1_norm`), upgrades `EuclidDR1BlendPrior` to
Delta Burst 9-10's verified Euclid DR1-only co-shear + `R_sel` calibration (`-1.235%` to
`-3.954%` across `S1-S4`, zero Q1), closes Wave 11's mild 2D TARP under-coverage via
strictly validation-only latent-temperature calibration (`calibrate_flow_temperature_tarp`),
and evaluates `PreUnblindingOODGuard` on a new `baryon_profile_shape_misspec` stress test
where the AGN suppression scale `k_bar` and profile steepness differ from the fiducial
`A_bar` template.

Modes:
  - `prep`         : Build `prep.npz` (UNIONS nside=1024 mask/noise, 18->30-tile quadratic
                     Balrog calibration, 16-nuisance suite parameters, and 5x100 = 500
                     stress-test suite parameters).
  - `nuis_suite`   : Generate strictly-mock 16-nuisance `nside=1024` lightcones.
  - `stress_suite` : Generate 500 strictly held-out stress-test mocks (100 each of
                     `baryons_agn`, `baryon_profile_shape_misspec`, `megacam_sparse_psf`,
                     `extreme_baryon_blend`, and `catastrophic_photoz`).
  - `analyze`      : Bundle compact reusable archive, run strict validation-only Flow NPE
                     model selection + validation-only TARP temperature calibration,
                     compare `nside=1024` (`ell <= 2000`, `theta >= 1.8'` + L1-norm) vs
                     exact `lowres_like` (`ell <= 950`, `theta >= 4'`) on identical seeds
                     and vs Wave 11 `nside=512`, evaluate `PreUnblindingOODGuard` on all
                     5 stress modes, save JSON results, and generate 3 publication figures.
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
    "/project/6001537/cmurray/holiday_watershed/data/r3_w12_highres1024_nuis_stress.npz"
)

# --- Survey & Observable Configuration (High-Res nside=1024 + Exact Low-Res Subset) ---
N_SRC_BINS = 3
N_LENS_BINS = 2
# Scale 0 = 1.8' (high-res halo-core scale, FWHM=4.2', DoG peak ell~1300); scales 1..3 = Wave 11 (4', 8', 16')
THETA_SCALES = (1.8, 4.0, 8.0, 16.0)
N_SCALES = len(THETA_SCALES)
# First 5 bins [30..950] match Wave 11 nside=512 identically; bins 5..6 extend to ell=2000
ELL_EDGES_KK = np.array([30.0, 90.0, 180.0, 320.0, 560.0, 950.0, 1400.0, 2000.0], dtype=np.float64)
N_ELL_KK = ELL_EDGES_KK.size - 1  # 7
ELL_EDGES_GG = np.array([30.0, 110.0, 260.0, 520.0, 950.0], dtype=np.float64)
ELL_EDGES_GK = np.array([30.0, 110.0, 260.0, 520.0, 950.0], dtype=np.float64)
PEAK_BIN_EDGES = np.array([-0.5, 0.8, 2.0, 5.5], dtype=np.float64)
L1_BIN_EDGES = np.array([-3.0, -1.0, 0.0, 1.5, 4.5], dtype=np.float64)
PDF_BIN_EDGES = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)

K_EDGES_3D = np.linspace(0.02, 0.20, 19, dtype=np.float64)
N_K_3D = K_EDGES_3D.size - 1
DESI_OVERLAP_FRAC = 0.65

QSIGN = 1.0
USIGN = -1.0

# Exact 2D vector layout (total = 248-D):
#   v_kk    : 6 * 7 = 42  [0 : 42]
#   v_gg    : 2 * 4 =  8  [42 : 50]
#   v_gk    : 6 * 4 = 24  [50 : 74]  --> exact high-res 2D 3x2pt = 74-D ([0:74])
#   v_pk    : 3 * 4 * 3 = 36 [74 : 110]
#   v_l1    : 3 * 4 * 4 = 48 [110 : 158]  (multi-scale wavelet L1-norm)
#   v_pdf   : 3 * 4 * 3 = 36 [158 : 194]  (var, skew, high-SNR PDF bin per bin & scale)
#   v_st    : 3 * 4 + 3 * 6 = 30 [194 : 224]  (st_s1: 12, st_s2: 18)
#   v_cross : 3 * 4 + 3 * 4 = 24 [224 : 248]  (cross_mom: 12, cross_st_s1: 12)
DIM_2D_2PT = 74
DIM_2D_TOTAL = 248
DIM_3D_TOTAL = 4 * N_K_3D  # 72

K_BAR_HMPC = 0.25
BAR_POWER_FID = 2.0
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

STRESS_MODES = (
    "baryons_agn",
    "baryon_profile_shape_misspec",
    "megacam_sparse_psf",
    "extreme_baryon_blend",
    "catastrophic_photoz",
)
STRESS_LABELS = {
    "baryons_agn": "AGN Baryons (in-prior control)",
    "baryon_profile_shape_misspec": "Baryon Profile Shape (k_bar=0.70, p=3.5, OOD)",
    "megacam_sparse_psf": "MegaCam Sparse-Star PSF (<5', OOD)",
    "extreme_baryon_blend": "Extreme Baryon+Blend (A_bar=0.85, OOD)",
    "catastrophic_photoz": "Catastrophic Photo-z (5% tail, OOD)",
}
N_PER_STRESS = 100
N_STRESS_TOTAL = len(STRESS_MODES) * N_PER_STRESS  # 500

NUIS16_PARAM_NAMES = (
    "S_8", "Omega_m",
    "A_IA", "eta_IA", "b1_0", "b1_1",
    "c_m", "c_n", "c_m2", "c_n2",
    "dz_src_0", "dz_src_1", "dz_src_2",
    "dz_lens_0", "dz_lens_1",
    "A_bar", "alpha_b2", "alpha_blend",
)

# Published Wave 11 nside=512 (ell <= 950, theta >= 4') reference benchmarks
WAVE11_NSIDE512_REF = {
    "fom_gain_2d_median": 1.085,
    "sigma_abar_2pt": 0.072,
    "sigma_abar_b2pt": 0.070,
    "sigma_abar_reduction_frac": 0.026,
    "fom_gain_3d_median": 0.991,
    "tarp_ecp_68": 0.621,
    "tarp_ecp_95": 0.946,
    "tarp_iae": 0.0477,
    "tarp_ks_p": 0.025,
}


def build_lowres_like_2d_indices() -> tuple[np.ndarray, np.ndarray]:
    """Return exact 2D column indices matching Wave 11 nside=512 (ell<=950, theta in {4',8',16'}, no L1)."""
    # 2pt: first 5 ell bins of each of the 6 kk pairs (30) + all gg (8) + all gk (24) = 62
    idx_kk_lo = [p * N_ELL_KK + e for p in range(6) for e in range(5)]
    idx_2pt_lo = idx_kk_lo + list(range(42, 74))
    assert len(idx_2pt_lo) == 62

    # b2pt: scales s in {1, 2, 3} (4', 8', 16') matching Wave 11's 84-D beyond-2pt vector
    # peaks: offset 74, shape (3, 4, 3) -> take s in {1,2,3} -> 27
    idx_pk_lo = [74 + (b * N_SCALES + s) * 3 + k for b in range(3) for s in (1, 2, 3) for k in range(3)]
    # pdf+moments: offset 158, layout [moments(3,4,2)=24, pdf_hi(3,4)=12] -> take s in {1,2,3} -> 27
    idx_mom_lo = [158 + (b * N_SCALES + s) * 2 + m for b in range(3) for s in (1, 2, 3) for m in range(2)]
    idx_pdf_lo = [158 + 24 + b * N_SCALES + s for b in range(3) for s in (1, 2, 3)]
    # st: offset 194, layout [s1(3,4)=12, s2(3,6)=18] -> s2 pairs for (1,2), (1,3), (2,3) are indices 3, 4, 5
    idx_s1_lo = [194 + b * N_SCALES + s for b in range(3) for s in (1, 2, 3)]
    idx_s2_lo = [194 + 12 + b * 6 + p for b in range(3) for p in (3, 4, 5)]
    # cross: offset 224, layout [cross_mom(3,4)=12, cross_st(3,4)=12] -> take s in {1,2} (4', 8', matching Wave 11 :2) -> 12
    idx_cm_lo = [224 + c * N_SCALES + s for c in range(3) for s in (1, 2)]
    idx_cs_lo = [224 + 12 + c * N_SCALES + s for c in range(3) for s in (1, 2)]

    idx_b2_lo = idx_pk_lo + idx_mom_lo + idx_pdf_lo + idx_s1_lo + idx_s2_lo + idx_cm_lo + idx_cs_lo
    assert len(idx_b2_lo) == 84
    return np.asarray(idx_2pt_lo, dtype=np.int64), np.asarray(idx_2pt_lo + idx_b2_lo, dtype=np.int64)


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


def prepare_unions_mask_and_noise(
    sky: HealpixSkyConditions, target_nside: int = 1024
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Build target_nside UNIONS footprint mask and per-bin shape-noise variance maps (strictly blind)."""
    npix_hi = hp.nside2npix(int(sky.nside))
    npix_lo = hp.nside2npix(int(target_nside))
    assert int(sky.nside) >= int(target_nside), f"Sky nside {sky.nside} < target {target_nside}"
    ratio = (int(sky.nside) // int(target_nside)) ** 2

    if ratio == 1:
        mask_lo = (np.asarray(sky.footprint_mask, dtype=np.float64) >= 0.5).astype(np.float64)
        fp_lo = np.flatnonzero(mask_lo > 0.5).astype(np.int64)
        sig1_all = np.asarray(sky.maps["sigma_e1_pix"], dtype=np.float64)
        sig2_all = np.asarray(sky.maps["sigma_e2_pix"], dtype=np.float64)
        sig_e1_bin = np.sqrt(float(N_SRC_BINS)) * np.maximum(sig1_all[fp_lo], 1e-6)
        sig_e2_bin = np.sqrt(float(N_SRC_BINS)) * np.maximum(sig2_all[fp_lo], 1e-6)
    else:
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


@jax.jit
def _pixel_b2pt_jit(
    sm_map: jax.Array,
    int_pix: jax.Array,
    nbrs: jax.Array,
    sig_r: jax.Array,
    peak_edges: jax.Array,
    l1_edges: jax.Array,
    pdf_edges: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused multi-threaded XLA kernel for peaks, wavelet L1-norm, moments, and high-SNR PDF."""
    pk = beyond2pt.soft_peak_counts(
        sm_map, int_pix, nbrs, peak_edges, sigma_ref=sig_r, temperature=0.08, bandwidth=0.18
    )
    l1 = beyond2pt.soft_wavelet_l1_norm(
        sm_map, int_pix, l1_edges, sigma_ref=sig_r, bandwidth=0.18, eps_rel=1e-3
    )
    m4 = beyond2pt.one_point_moments(sm_map, int_pix)
    p3 = beyond2pt.one_point_pdf(sm_map, int_pix, pdf_edges, sigma_ref=sig_r, bandwidth=0.18, density=True)
    return pk, l1, m4[1:3], p3[2]


def measure_2d_vector_highres(
    e1_fp: np.ndarray,
    e2_fp: np.ndarray,
    dg_obs: np.ndarray,
    *,
    fp: np.ndarray,
    nside: int,
    lmax: int,
    mask_src_j: jax.Array,
    mask_lens_j: jax.Array,
    int_pix_j: jax.Array,
    nbrs_j: jax.Array,
    sigma_refs: np.ndarray,
    beams_dog: list[jax.Array],
    ell_idx_arr: np.ndarray,
    m_weight_j: jax.Array,
    peak_edges_j: jax.Array,
    l1_edges_j: jax.Array,
    pdf_edges_j: jax.Array,
    nthreads: int = 1,
) -> np.ndarray:
    """Compute the 248-D nside=1024 2D mock vector reusing alms (zero redundant map2alm SHTs).

    Layout (248-D):
      [0:42]    v_kk    (6 pairs x 7 ell bins up to ell=2000)
      [42:50]   v_gg    (2 lens bins x 4 ell bins up to ell=950)
      [50:74]   v_gk    (2x3 lens-source pairs x 4 ell bins up to ell=950)
      [74:110]  v_pk    (3 bins x 4 scales (1.8',4',8',16') x 3 SNR bins)
      [110:158] v_l1    (3 bins x 4 scales x 4 SNR bins wavelet L1-norm)
      [158:194] v_pdf   (3x4x2 [var, skew] + 3x4 [high-SNR PDF bin])
      [194:224] v_st    (3x4 st_s1 + 3x6 st_s2)
      [224:248] v_cross (3x4 cross_mom + 3x4 cross_st_s1)
    """
    npix = hp.nside2npix(int(nside))
    fp_j = jnp.asarray(fp, dtype=jnp.int32)
    ell_idx_j = jnp.asarray(ell_idx_arr, dtype=jnp.int32)
    ell_arr = jnp.arange(int(lmax) + 1, dtype=jnp.float64)
    f_sky_src = jnp.maximum(jnp.mean(mask_src_j), 1e-6)
    f_sky_gg = jnp.maximum(jnp.mean(mask_lens_j * mask_lens_j), 1e-6)
    f_sky_gk = jnp.maximum(jnp.mean(mask_lens_j * mask_src_j), 1e-6)

    # 1. Spin-2 Kaiser-Squires E-mode convergence and masked alms (computed once per bin)
    alms_k = []
    sm_maps_all: list[list[jax.Array]] = []
    eps_all: list[jax.Array] = []
    pk_all, l1_all, mom_all, pdf_hi_all, s1_all, s2_all = [], [], [], [], [], []

    for b in range(N_SRC_BINS):
        q_map = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * jnp.asarray(e1_fp[b], dtype=jnp.float64))
        u_map = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * jnp.asarray(e2_fp[b], dtype=jnp.float64))
        ke_b = beyond2pt.shear_to_kappa_e(q_map, u_map, nside=nside, lmax=lmax, nthreads=nthreads)
        mk = ke_b * mask_src_j
        alm_b = sht.map2alm(mk, lmax=lmax, spin=0, nthreads=nthreads)
        alms_k.append(alm_b)

        f_std = jnp.sqrt(jnp.var(mk[int_pix_j]) + 1e-24)
        eps_b = jnp.asarray(1e-3, dtype=jnp.float64) * f_std
        eps_all.append(eps_b)

        sm_b, pk_b, l1_b, mom_b, pdf_b = [], [], [], [], []
        for s_idx, bm in enumerate(beams_dog):
            sm_map = sht.alm2map(alm_b * bm[ell_idx_arr], nside=nside, lmax=lmax, spin=0, nthreads=nthreads)
            sm_b.append(sm_map)
            sig_r = jnp.asarray(sigma_refs[b, s_idx], dtype=jnp.float32)
            pk_i, l1_i, mom_i, pdf_i = _pixel_b2pt_jit(
                sm_map.astype(jnp.float32), int_pix_j, nbrs_j, sig_r,
                peak_edges_j, l1_edges_j, pdf_edges_j,
            )
            pk_b.append(pk_i.astype(jnp.float64))
            l1_b.append(l1_i.astype(jnp.float64))
            mom_b.append(mom_i.astype(jnp.float64))
            pdf_b.append(pdf_i.astype(jnp.float64))

        sm_maps_all.append(sm_b)
        pk_all.append(jnp.stack(pk_b, axis=0))
        l1_all.append(jnp.stack(l1_b, axis=0))
        mom_all.append(jnp.stack(mom_b, axis=0))
        pdf_hi_all.append(jnp.stack(pdf_b, axis=0))

        s1_b, s2_b = beyond2pt._scattering_from_wavelet_maps(
            sm_b, beams=beams_dog, nside=nside, lmax=lmax, interior_pixels=int_pix_j,
            mask=mask_src_j, eps=eps_b, nthreads=nthreads,
        )
        s1_all.append(s1_b)
        s2_all.append(s2_b)

    # 2. Pseudo-C_ell^{kk} up to ell=2000 (6 pairs x 7 bins = 42)
    edges_kk = [int(e) for e in ELL_EDGES_KK]
    cl_kk_list = []
    for i in range(N_SRC_BINS):
        for j in range(i, N_SRC_BINS):
            cp = (jnp.real(alms_k[i]) * jnp.real(alms_k[j]) + jnp.imag(alms_k[i]) * jnp.imag(alms_k[j])) * m_weight_j
            cl_sum = jnp.zeros(int(lmax) + 1, dtype=jnp.float64).at[ell_idx_j].add(cp)
            cl_ij = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky_src)
            cl_kk_list.append(jnp.stack([jnp.mean(cl_ij[lo:hi]) for lo, hi in zip(edges_kk[:-1], edges_kk[1:])]))
    v_kk = np.asarray(jnp.stack(cl_kk_list, axis=0), dtype=np.float64).ravel()  # 42

    # 3. Pseudo-C_ell^{gg} and C_ell^{gk} up to ell=950 (reusing alms_k!)
    alms_g = [
        sht.map2alm(jnp.asarray(dg_obs[i], dtype=jnp.float64) * mask_lens_j, lmax=lmax, spin=0, nthreads=nthreads)
        for i in range(N_LENS_BINS)
    ]
    edges_gg = [int(e) for e in ELL_EDGES_GG]
    edges_gk = [int(e) for e in ELL_EDGES_GK]
    gg_list, gk_list = [], []
    for i in range(N_LENS_BINS):
        pgg = (jnp.real(alms_g[i]) ** 2 + jnp.imag(alms_g[i]) ** 2) * m_weight_j
        cl_s = jnp.zeros(int(lmax) + 1, dtype=jnp.float64).at[ell_idx_j].add(pgg)
        cl_i = cl_s / ((2.0 * ell_arr + 1.0) * f_sky_gg)
        gg_list.append(jnp.stack([jnp.mean(cl_i[lo:hi]) for lo, hi in zip(edges_gg[:-1], edges_gg[1:])]))
        for a in range(N_SRC_BINS):
            pgk = (jnp.real(alms_g[i]) * jnp.real(alms_k[a]) + jnp.imag(alms_g[i]) * jnp.imag(alms_k[a])) * m_weight_j
            cl_s = jnp.zeros(int(lmax) + 1, dtype=jnp.float64).at[ell_idx_j].add(pgk)
            cl_ia = cl_s / ((2.0 * ell_arr + 1.0) * f_sky_gk)
            gk_list.append(jnp.stack([jnp.mean(cl_ia[lo:hi]) for lo, hi in zip(edges_gk[:-1], edges_gk[1:])]))
    v_gg = np.asarray(jnp.stack(gg_list, axis=0), dtype=np.float64).ravel()  # 8
    v_gk = np.asarray(jnp.stack(gk_list, axis=0), dtype=np.float64).ravel()  # 24

    # 4. Cross-bin non-Gaussian 3rd moments and cross-bin wavelet modulus correlations (3 pairs x 4 scales)
    cm_list, cs_list = [], []
    for i in range(N_SRC_BINS):
        for j in range(i + 1, N_SRC_BINS):
            cm_s, cs_s = [], []
            for s_idx in range(N_SCALES):
                xi = sm_maps_all[i][s_idx][int_pix_j]
                xj = sm_maps_all[j][s_idx][int_pix_j]
                zi = (xi - jnp.mean(xi)) / float(sigma_refs[i, s_idx])
                zj = (xj - jnp.mean(xj)) / float(sigma_refs[j, s_idx])
                cm_s.append(0.5 * (jnp.mean(zi * zi * zj) + jnp.mean(zi * zj * zj)))
                ai = beyond2pt._smooth_abs(xi, eps_all[i])
                aj = beyond2pt._smooth_abs(xj, eps_all[j])
                cs_s.append(jnp.mean(ai * aj))
            cm_list.append(jnp.stack(cm_s, axis=0))
            cs_list.append(jnp.stack(cs_s, axis=0))

    v_pk = np.asarray(jnp.stack(pk_all, axis=0), dtype=np.float64).ravel()  # 36
    v_l1 = np.asarray(jnp.stack(l1_all, axis=0), dtype=np.float64).ravel()  # 48
    v_pdf = np.concatenate([
        np.asarray(jnp.stack(mom_all, axis=0), dtype=np.float64).ravel(),
        np.asarray(jnp.stack(pdf_hi_all, axis=0), dtype=np.float64).ravel(),
    ])  # 36
    v_st = np.concatenate([
        np.asarray(jnp.stack(s1_all, axis=0), dtype=np.float64).ravel(),
        np.asarray(jnp.stack(s2_all, axis=0), dtype=np.float64).ravel(),
    ])  # 30
    v_cross = np.concatenate([
        np.asarray(jnp.stack(cm_list, axis=0), dtype=np.float64).ravel(),
        np.asarray(jnp.stack(cs_list, axis=0), dtype=np.float64).ravel(),
    ])  # 24
    out = np.concatenate([v_kk, v_gg, v_gk, v_pk, v_l1, v_pdf, v_st, v_cross])
    assert out.shape == (DIM_2D_TOTAL,), f"Expected {DIM_2D_TOTAL}, got {out.shape}"
    return out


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
    bp = np.exp(-0.5 * ((ell - 900.0) / 260.0) ** 2) * (ell >= 350.0)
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
    n_train, n_val, n_test = int(args.n_train), int(args.n_val), int(args.n_test)

    print(f"[PREP] Loading UNIONS v2.0.0 mask & noise (strictly blind) -> nside={nside}, box={box_mpc} Mpc...")
    sky = load_unions_maps_npz(MAPS_NPZ_PATH)
    assert not any(k in sky.maps for k in ("we1", "we2", "e1", "e2", "g1", "g2")), "BLINDING VIOLATION!"
    mask_src, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, los_vec, area_unions, area_overlap = (
        prepare_unions_mask_and_noise(sky, target_nside=nside)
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
        a_ia=FIDUCIAL_THETA["A_IA"], a_bar=FIDUCIAL_THETA["A_bar"],
        k_bar_hmpc=K_BAR_HMPC, bar_power=BAR_POWER_FID,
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
    sigma_refs = np.zeros((N_SRC_BINS, N_SCALES), dtype=np.float64)
    for b in range(N_SRC_BINS):
        q = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * jnp.asarray(g1_c[b, fp_lo] + n1_c[b]))
        u = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * jnp.asarray(g2_c[b, fp_lo] + n2_c[b]))
        ke_b = beyond2pt.shear_to_kappa_e(q, u, nside=nside, lmax=lmax, nthreads=args.nthreads)
        alm_b = sht.map2alm(ke_b * mask_src_j, lmax=lmax, spin=0, nthreads=args.nthreads)
        for s_idx, th in enumerate(THETA_SCALES):
            bm = beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0)
            sm_map = sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            sigma_refs[b, s_idx] = float(jnp.std(sm_map[int_pix]))

    # 1) 16-nuisance mock suite: 3D Sobol over (S_8, Omega_m, A_bar) for train+val, pure random for test
    lo3 = np.array([SBI_PRIOR_BOUNDS_3D[0][0], SBI_PRIOR_BOUNDS_3D[1][0], SBI_PRIOR_BOUNDS_3D[2][0]], dtype=np.float64)
    hi3 = np.array([SBI_PRIOR_BOUNDS_3D[0][1], SBI_PRIOR_BOUNDS_3D[1][1], SBI_PRIOR_BOUNDS_3D[2][1]], dtype=np.float64)
    sampler_3d = qmc.Sobol(d=3, scramble=True, seed=args.seed + 12026)
    u_tv = sampler_3d.random(n_train + n_val)
    rng_nuis = np.random.default_rng(args.seed + 12027)
    u_tv = u_tv[rng_nuis.permutation(u_tv.shape[0])]
    u_te = rng_nuis.uniform(0.0, 1.0, size=(n_test, 3))
    pts3 = lo3[None, :] + np.concatenate([u_tv, u_te], axis=0) * (hi3 - lo3)[None, :]
    nuis_suite_thetas = _sample_nuis16_thetas(rng_nuis, pts3[:, :2], balrog_cal, a_bar_override=pts3[:, 2])

    # 2) 5x100 = 500 strictly held-out stress-test suite (interior cosmology box)
    rng_st = np.random.default_rng(args.seed + 16026)
    lo_m = np.array([0.72, 0.255], dtype=np.float64)
    hi_m = np.array([0.86, 0.375], dtype=np.float64)
    cosmo_st = lo_m[None, :] + rng_st.uniform(0.0, 1.0, size=(N_STRESS_TOTAL, 2)) * (hi_m - lo_m)[None, :]
    stress_thetas = _sample_nuis16_thetas(rng_st, cosmo_st, balrog_cal)
    stress_mode_ids = np.repeat(np.arange(len(STRESS_MODES), dtype=np.int32), N_PER_STRESS)

    for m_id, m_name in enumerate(STRESS_MODES):
        sel = stress_mode_ids == m_id
        if m_name == "baryons_agn":
            stress_thetas[sel, 15] = 0.35
        elif m_name == "baryon_profile_shape_misspec":
            stress_thetas[sel, 15] = 0.65  # steeper high-k halo-core ejection (k_bar=0.70, bar_power=3.5)
        elif m_name == "extreme_baryon_blend":
            stress_thetas[sel, 15] = 0.85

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
        n_train=np.asarray(n_train),
        n_val=np.asarray(n_val),
        n_test=np.asarray(n_test),
    )
    print(
        f"[PREP] Saved {Path(args.shard_dir) / 'prep.npz'} | nside={nside}, fp={fp_lo.size}, "
        f"int={int_pix.size}, n_nuis={n_train}+{n_val}+{n_test}, sigma_refs[0]={sigma_refs[0]} ({time.time() - t0:.1f}s)"
    )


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
        seed_base = 7_000_000
    elif suite == "stress_suite":
        thetas_all = prep["stress_thetas"]
        mode_ids_all = prep["stress_mode_ids"]
        seed_base = 8_000_000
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

    ell_idx_arr, m_idx = hp.Alm.getlm(int(lmax))
    m_weight_j = jnp.asarray(np.where(m_idx == 0, 1.0, 2.0), dtype=jnp.float64)
    beams_dog = [beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0) for th in THETA_SCALES]
    int_pix_j = jnp.asarray(int_pix, dtype=jnp.int32)
    nbrs_j = jnp.asarray(nbrs, dtype=jnp.int32)
    peak_edges_j = jnp.asarray(PEAK_BIN_EDGES, dtype=jnp.float32)
    l1_edges_j = jnp.asarray(L1_BIN_EDGES, dtype=jnp.float32)
    pdf_edges_j = jnp.asarray(PDF_BIN_EDGES, dtype=jnp.float32)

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
    vecs_2d = np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64)
    vecs_3d = np.zeros((n_loc, DIM_3D_TOTAL), dtype=np.float64)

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

        # Baryon suppression: fiducial (k_bar=0.25, p=2) vs profile-shape misspecification (k_bar=0.70, p=3.5)
        if mode_name == "baryon_profile_shape_misspec":
            k_bar_use, p_bar_use = 0.70, 3.5
        else:
            k_bar_use, p_bar_use = K_BAR_HMPC, BAR_POWER_FID

        kap, fg = beyond2pt.nbody_tomographic_convergence(
            c_i, shells, chi_edges, z_grid, nz_src_i,
            a_ia=a_ia_i, eta_ia=eta_ia_i, a_bar=a_bar_i,
            k_bar_hmpc=k_bar_use, bar_power=p_bar_use,
            nside=nside, lmax=lmax, nthreads=args.nthreads,
        )

        sh_sq = shells * shells
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)
        dg_lin = beyond2pt.nbody_lens_overdensity(c_i, shells, chi_edges, z_grid, nz_lens_i, b1=(b1_0_i, b1_1_i))
        dg_q = beyond2pt.nbody_lens_overdensity(
            c_i, sh_nl, chi_edges, z_grid, nz_lens_i,
            b1=(0.5 * alpha_b2_i * LENS_BINS_SPEC[0]["b2_ref"], 0.5 * alpha_b2_i * LENS_BINS_SPEC[1]["b2_ref"]),
        )
        dg = dg_lin + dg_q

        g1, g2 = kappa_to_shear_maps(kap, nside=nside, lmax=lmax, nthreads=args.nthreads)

        if mode_name == "extreme_baryon_blend":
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

        vecs_2d[loc_i] = measure_2d_vector_highres(
            e1_fp, e2_fp, dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
            nbrs_j=nbrs_j, sigma_refs=sigma_refs, beams_dog=beams_dog,
            ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
            peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
            nthreads=args.nthreads,
        )
        vecs_3d[loc_i] = np.asarray(pk3d_vec, dtype=np.float64)
        if loc_i == 0 or (loc_i + 1) % 5 == 0 or (loc_i + 1) == n_loc:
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
    *,
    n_kk: int,
    n_2pt_2d: int,
    n_2d_tot: int,
    include_b2pt: bool,
) -> np.ndarray:
    diff = d_all - d_mean[None, :]
    t_moped = diff @ b_moped.T
    z_all = diff / np.maximum(std_ref[None, :], 1e-30)
    f_kk = np.sqrt(np.mean(z_all[:, :n_kk] ** 2, axis=1, keepdims=True))
    f_gg_gk = np.sqrt(np.mean(z_all[:, n_kk:n_2pt_2d] ** 2, axis=1, keepdims=True))
    if include_b2pt:
        f_b2 = np.sqrt(np.mean(z_all[:, n_2pt_2d:n_2d_tot] ** 2, axis=1, keepdims=True))
        f_3d = np.sqrt(np.mean(z_all[:, n_2d_tot:] ** 2, axis=1, keepdims=True))
        return np.concatenate([t_moped, f_kk, f_gg_gk, f_b2, f_3d], axis=1)
    f_3d = np.sqrt(np.mean(z_all[:, n_2pt_2d:] ** 2, axis=1, keepdims=True))
    return np.concatenate([t_moped, f_kk, f_gg_gk, f_3d], axis=1)


def _summarize_3d_baryon(samps3: np.ndarray, truth3: np.ndarray) -> tuple[dict, np.ndarray]:
    n_m = samps3.shape[0]
    corrs_s8_ab = np.zeros(n_m)
    sig_ab = np.zeros(n_m)
    sig_s8 = np.zeros(n_m)
    foms3 = np.zeros(n_m)
    for i in range(n_m):
        c = np.cov(samps3[i], rowvar=False)
        corrs_s8_ab[i] = c[0, 2] / max(math.sqrt(max(c[0, 0] * c[2, 2], 1e-30)), 1e-30)
        sig_ab[i] = math.sqrt(max(c[2, 2], 1e-30))
        sig_s8[i] = math.sqrt(max(c[0, 0], 1e-30))
        foms3[i] = 1.0 / math.sqrt(max(float(np.linalg.det(c)), 1e-30))
    sbc3 = sm.sbc_rank_test(samps3, truth3, ("S_8", "Omega_m", "A_bar"))
    tarp3 = sm.tarp_coverage_test(samps3, truth3, seed=612)
    return {
        "mean_corr_s8_abar": float(np.mean(corrs_s8_ab)),
        "median_corr_s8_abar": float(np.median(corrs_s8_ab)),
        "median_sigma_abar": float(np.median(sig_ab)),
        "median_sigma_s8": float(np.median(sig_s8)),
        "median_fom_3d": float(np.median(foms3)),
        "sbc": sbc3,
        "tarp": tarp3,
    }, foms3


def _make_figures(results: dict, plot_data: dict, fig_dir: Path) -> list[str]:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "figure.dpi": 180,
    })
    fig_paths = []

    # ------------------------------------------------------------------
    # Figure 1: High-Res nside=1024 vs nside=512 (S_8, Omega_m, A_bar) Baryon Degeneracy & FoM
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    b3_hi = results["pillar1_highres1024"]["baryon_degeneracy_3d"]
    b3_lo = results["pillar1_lowres_ablation"]["baryon_degeneracy_3d"]

    # Panel A: Per-mock 2D & 3D FoM gain distributions (nside=1024 vs lowres_like)
    ax = axes[0]
    r2_hi = plot_data["fom_ratios_2d_hi"]
    r3_hi = plot_data["fom_ratios_3d_hi"]
    r3_lo = plot_data["fom_ratios_3d_lo"]
    bins = np.linspace(0.75, 1.95, 28)
    ax.hist(r2_hi, bins=bins, alpha=0.55, color="#1b9e77", edgecolor="#0f5c45",
            label=f"nside=1024 2D FoM\nmed {np.median(r2_hi):.3f}x ({100*np.mean(r2_hi>1):.0f}% > 1)")
    ax.hist(r3_hi, bins=bins, alpha=0.48, color="#d95f02", edgecolor="#8c3b00",
            label=f"nside=1024 3D FoM\nmed {np.median(r3_hi):.3f}x ({100*np.mean(r3_hi>1):.0f}% > 1)")
    ax.hist(r3_lo, bins=bins, histtype="step", lw=2.0, ls="--", color="#7570b3",
            label=f"Low-res cut 3D FoM\nmed {np.median(r3_lo):.3f}x")
    ax.axvline(1.0, color="k", ls=":", lw=1.2)
    ax.set_xlabel("Per-Mock FoM Ratio (Unified+b2pt / 2pt-only)")
    ax.set_ylabel("Held-Out Test Mocks")
    ax.set_title("A. Beyond-2pt 2D & 3D FoM Gain at nside=1024")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel B: Direct sigma(A_bar) comparison: Wave 11 nside=512 vs lowres_like vs nside=1024
    ax = axes[1]
    labels = ["Wave 11\nnside=512\n(ell<=950, >=4')", "Same Seeds\nLow-Res Cut\n(ell<=950, >=4')", "Wave 12\nnside=1024\n(ell<=2000, >=1.8'+L1)"]
    sig_2pt = [WAVE11_NSIDE512_REF["sigma_abar_2pt"], b3_lo["2pt_only"]["median_sigma_abar"], b3_hi["2pt_only"]["median_sigma_abar"]]
    sig_uni = [WAVE11_NSIDE512_REF["sigma_abar_b2pt"], b3_lo["unified_b2pt"]["median_sigma_abar"], b3_hi["unified_b2pt"]["median_sigma_abar"]]
    red_pct = [
        100.0 * WAVE11_NSIDE512_REF["sigma_abar_reduction_frac"],
        100.0 * b3_lo["sigma_abar_reduction_frac"],
        100.0 * b3_hi["sigma_abar_reduction_frac"],
    ]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, sig_2pt, width=w, color="#7570b3", label="2pt-only (3x2pt+3D)")
    ax.bar(x + w / 2, sig_uni, width=w, color="#1b9e77", label="Unified+b2pt (peaks+L1+ST)")
    for i in range(3):
        ymax = max(sig_2pt[i], sig_uni[i])
        ax.text(x[i], ymax + 0.0025, f"{-red_pct[i]:+.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold",
                color="#0f5c45" if red_pct[i] > 0 else "#b2182b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(r"Median Posterior $\sigma(A_{\rm bar})$")
    ax.set_title(r"B. $\sigma(A_{\rm bar})$ Tightening: nside=512 vs nside=1024")
    ax.set_ylim(0, max(sig_2pt + sig_uni) * 1.24)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Example held-out (S_8, A_bar) posterior at nside=1024
    ax = axes[2]
    s3_2 = plot_data["example_3d_2pt_hi"]
    s3_u = plot_data["example_3d_uni_hi"]
    th_ex = plot_data["example_3d_truth"]
    ax.scatter(s3_2[:, 2], s3_2[:, 0], s=7, alpha=0.24, color="#7570b3", label="nside=1024 2pt-only")
    ax.scatter(s3_u[:, 2], s3_u[:, 0], s=7, alpha=0.34, color="#1b9e77", label="nside=1024 Unified+b2pt+L1")
    ax.scatter([th_ex[2]], [th_ex[0]], marker="*", s=180, color="#cc0000", zorder=5, label="Mock truth")
    ax.text(
        0.03, 0.97,
        f"nside=1024 corr(S8, A_bar):\n  2pt: {b3_hi['2pt_only']['mean_corr_s8_abar']:+.3f}\n"
        f"  uni+b2pt: {b3_hi['unified_b2pt']['mean_corr_s8_abar']:+.3f}\n"
        f"Med sig(A_bar): {b3_hi['2pt_only']['median_sigma_abar']:.3f} -> {b3_hi['unified_b2pt']['median_sigma_abar']:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax.set_xlabel(r"AGN Baryonic Feedback Amplitude $A_{\rm bar}$")
    ax.set_ylabel(r"$S_8$")
    ax.set_title(r"C. Held-Out $(S_8, A_{\rm bar})$ Posterior at nside=1024")
    ax.set_xlim(A_BAR_BOUNDS[0], A_BAR_BOUNDS[1])
    ax.set_ylim(SBI_PRIOR_BOUNDS_2D[0][0], SBI_PRIOR_BOUNDS_2D[0][1])
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.suptitle("River 3 Wave 12 (Strictly Mock): nside=1024 Baryon Degeneracy Breaking & Wavelet L1-Norm", y=1.01, fontsize=12)
    fig.tight_layout()
    p1_path = fig_dir / "r3_w12_highres1024_baryon_degeneracy_and_fom.png"
    fig.savefig(p1_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p1_path))

    # ------------------------------------------------------------------
    # Figure 2: 2D TARP Coverage Closure (Raw vs Validation-Calibrated Temperature)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    tc = results["pillar2_tarp_closure"]
    t_raw = tc["test_raw"]["tarp"]
    t_cal = tc["test_calibrated"]["tarp"]
    t_2pt = tc["test_2pt_calibrated"]["tarp"]
    cred = np.asarray(t_cal["credibility_levels"])

    # Panel A: Held-out test 2D TARP before vs after calibration
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    for lbl, t, col, ls in [
        ("Raw Flow (tau=1.00)", t_raw, "#d95f02", "-."),
        (f"Val-Cal Flow (tau={tc['best_temperature_unified']:.2f})", t_cal, "#1b9e77", "-"),
        (f"Val-Cal 2pt-only (tau={tc['best_temperature_2pt']:.2f})", t_2pt, "#7570b3", ":"),
    ]:
        ecp = np.asarray(t["ecp_mean"])
        std = np.asarray(t["ecp_std"])
        ax.plot(cred, ecp, color=col, ls=ls, lw=2.1,
                label=f"{lbl}\n68/95={100*t['ecp_68']:.1f}/{100*t['ecp_95']:.1f}%, IAE={t['integrated_abs_error']:.4f}, KS p={t['ks_pvalue']:.2f}")
        ax.fill_between(cred, ecp - std, ecp + std, color=col, alpha=0.12)
    ax.set_xlabel("Credibility level (1 - alpha)")
    ax.set_ylabel("Empirical coverage (TARP)")
    ax.set_title("A. Held-Out Test 2D TARP Closure (Zero Peeking)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=True, fontsize=7.4)
    ax.grid(alpha=0.25)

    # Panel B: Strictly validation-only temperature scan
    ax = axes[1]
    scan = tc["val_calibration_unified"]["scan"]
    taus = np.array([r["temperature"] for r in scan])
    iaes = np.array([r["iae"] for r in scan])
    eps = np.array([r["max_epistemic_width"] for r in scan])
    ax2 = ax.twinx()
    l1 = ax.plot(taus, iaes, "o-", color="#1b9e77", lw=2.0, label="Val TARP IAE")
    l2 = ax2.plot(taus, eps, "s--", color="#e7298a", lw=1.8, label="Val Max Epistemic Width")
    ax2.axhline(1.10, color="#e7298a", ls=":", lw=1.2, alpha=0.8)
    ax.axvline(tc["best_temperature_unified"], color="k", ls="--", lw=1.3, label=f"Selected tau*={tc['best_temperature_unified']:.2f}")
    ax.set_xlabel(r"Latent Base Temperature $\tau$")
    ax.set_ylabel("Validation TARP IAE", color="#1b9e77")
    ax2.set_ylabel("Validation Max Epistemic Width Ratio", color="#e7298a")
    ax.set_title("B. Validation-Only Latent Temperature Scan")
    lines = l1 + l2 + [ax.axvline(tc["best_temperature_unified"], color="k", ls="--", lw=1.3)]
    ax.legend(lines[:2], [ln.get_label() for ln in lines[:2]], loc="upper center", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel C: Summary bar comparison against targets
    ax = axes[2]
    m_cal = tc["test_calibrated"]["metrics"]
    sbc_cal = tc["test_calibrated"]["sbc"]["per_param"]
    metric_names = ["TARP\necp_68", "TARP\necp_95", "Epist.\nS8/1.0", "Epist.\nOm/1.0", "SBC KS\np(S8)", "SBC KS\np(Om)"]
    vals = [
        t_cal["ecp_68"],
        t_cal["ecp_95"],
        m_cal["epistemic_width_ratio"]["S_8"],
        m_cal["epistemic_width_ratio"]["Omega_m"],
        sbc_cal["S_8"]["ks_pvalue"],
        sbc_cal["Omega_m"]["ks_pvalue"],
    ]
    cols = ["#1b9e77", "#1b9e77", "#386cb0", "#386cb0", "#7570b3", "#7570b3"]
    ax.bar(np.arange(len(metric_names)), vals, color=cols, alpha=0.85)
    ax.axhline(0.6827, color="#1b9e77", ls=":", lw=1.0, alpha=0.7)
    ax.axhline(0.9545, color="#1b9e77", ls="--", lw=1.0, alpha=0.7)
    ax.axhline(1.10, color="#b2182b", ls="--", lw=1.1, label="1.10x epistemic cap")
    for idx_v, v in enumerate(vals):
        ax.text(idx_v, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(np.arange(len(metric_names)))
    ax.set_xticklabels(metric_names, fontsize=8.2)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Diagnostic Value")
    ax.set_title("C. Held-Out Test Calibration & Epistemic Closure")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("River 3 Wave 12: 2D TARP Coverage Closure via Strictly Validation-Only Latent Calibration", y=1.01, fontsize=12)
    fig.tight_layout()
    p2_path = fig_dir / "r3_w12_tarp_coverage_closure.png"
    fig.savefig(p2_path, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p2_path))

    # ------------------------------------------------------------------
    # Figure 3: Baryon-Profile Shape Misspecification & OOD Guard ROC
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    st_res = results["pillar2_stress_and_ood"]["stress_bias_per_mode"]
    ood_res = results["pillar2_stress_and_ood"]["ood_guard"]["per_mode"]
    mode_names = list(STRESS_MODES)
    short_lbls = ["AGN Baryons\n(in-prior)", "Baryon Shape\n(k=0.7,p=3.5)", "MegaCam\nPSF (<5')", "Extreme Bar.\n+Blend", "Catastrophic\nPhoto-z"]
    xm = np.arange(len(mode_names))
    w = 0.34

    # Panel A: Cosmology bias (S_8 and Omega_m) across all 5 stress modes
    ax = axes[0]
    b_s8 = [st_res[m]["flow_unified"]["sbc"]["per_param"]["S_8"]["mean_bias_sigma"] for m in mode_names]
    b_om = [st_res[m]["flow_unified"]["sbc"]["per_param"]["Omega_m"]["mean_bias_sigma"] for m in mode_names]
    ax.bar(xm - w / 2, np.clip(b_s8, -6, 6), width=w, color="#1b9e77", label=r"$\Delta S_8 / \sigma$")
    ax.bar(xm + w / 2, np.clip(b_om, -6, 6), width=w, color="#d95f02", label=r"$\Delta \Omega_m / \sigma$")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhspan(-0.5, 0.5, color="#1b9e77", alpha=0.10, label=r"$\pm 0.5\sigma$ target")
    ax.set_xticks(xm)
    ax.set_xticklabels(short_lbls, fontsize=8.0)
    ax.set_ylabel(r"Mean Cosmology Bias ($\sigma$)")
    ax.set_title("A. Post-Marginalization Bias on 5 Stress Modes")
    ax.set_ylim(-6.5, 4.0)
    ax.legend(loc="lower left", frameon=True, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: OOD AUROC across channels (flow_nll, probe_tension, dual_gate_z)
    ax = axes[1]
    channels = [("flow_nll", "#386cb0", "Flow NLL"), ("probe_tension", "#e7298a", "Probe Tension"), ("dual_gate_z", "#1b9e77", "Dual-Gate Z")]
    wc = 0.25
    for idx_c, (ck, col, lbl) in enumerate(channels):
        vals_c = [ood_res[m][ck]["auroc"] for m in mode_names]
        ax.bar(xm + (idx_c - 1) * wc, vals_c, width=wc, color=col, label=lbl)
    ax.axhline(0.5, color="k", ls="--", lw=1.0, label="Random (0.50)")
    ax.set_xticks(xm)
    ax.set_xticklabels(short_lbls, fontsize=8.0)
    ax.set_ylabel("OOD Detection AUROC")
    ax.set_title("B. Zero-Shot OOD Guard AUROC (nside=1024)")
    ax.set_ylim(0.35, 1.06)
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: ROC curves for key OOD stress modes using dual_gate_z
    ax = axes[2]
    sc_te = plot_data["ood_scores_test"]["dual_gate_z"]
    for m_name, col, lbl in [
        ("megacam_sparse_psf", "#e7298a", "MegaCam PSF (<5')"),
        ("extreme_baryon_blend", "#d95f02", "Extreme Baryon+Blend"),
        ("baryon_profile_shape_misspec", "#1b9e77", "Baryon Profile Shape"),
        ("catastrophic_photoz", "#7570b3", "Catastrophic Photo-z"),
        ("baryons_agn", "#999999", "In-Prior AGN Control"),
    ]:
        sc_o = plot_data["ood_scores_stress"][m_name]["dual_gate_z"]
        thrs = np.quantile(np.concatenate([sc_te, sc_o]), np.linspace(1.0, 0.0, 200))
        fpr = np.array([np.mean(sc_te > t) for t in thrs])
        tpr = np.array([np.mean(sc_o > t) for t in thrs])
        au = ood_res[m_name]["dual_gate_z"]["auroc"]
        t5 = ood_res[m_name]["dual_gate_z"]["tpr_at_target_fpr"]
        ax.plot(fpr, tpr, lw=2.0, color=col, label=f"{lbl} (AUROC={au:.2f}, TPR@5%={100*t5:.0f}%)")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0)
    ax.axvline(0.05, color="k", ls=":", lw=1.0)
    ax.set_xlabel("False Positive Rate (Held-Out In-Dist Test)")
    ax.set_ylabel("True Positive Rate (Stress Mocks)")
    ax.set_title("C. Dual-Gate OOD ROC Curves")
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax.grid(alpha=0.25)

    fig.suptitle("River 3 Wave 12 (Strictly Mock): Baryon-Profile Misspecification & Pre-Unblinding OOD Guard", y=1.01, fontsize=12)
    fig.tight_layout()
    p3_path = fig_dir / "r3_w12_baryon_shape_misspec_and_ood_roc.png"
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
        print(f"[ARCHIVE] Loading compact nside=1024 mock bundle from {REUSABLE_ARCHIVE_PATH}")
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
        n_train = int(arc["n_train"])
        n_val = int(arc["n_val"])
        n_test = int(arc["n_test"])
    else:
        prep = np.load(shard_dir / "prep.npz")
        area_unions = float(prep["area_unions"])
        area_overlap = float(prep["area_overlap"])
        balrog_cal = json.loads(str(prep["balrog_cal_json"]))
        n_train = int(prep["n_train"])
        n_val = int(prep["n_val"])
        n_test = int(prep["n_test"])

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
        assert nuis_thetas.shape[0] == n_train + n_val + n_test
        assert st_thetas.shape[0] == N_STRESS_TOTAL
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
            n_train=np.asarray(n_train),
            n_val=np.asarray(n_val),
            n_test=np.asarray(n_test),
        )
        print(f"[ARCHIVE] Saved compact reusable nside=1024 bundle to {REUSABLE_ARCHIVE_PATH}")

    assert nuis_2d.shape[1] == DIM_2D_TOTAL and nuis_3d.shape[1] == DIM_3D_TOTAL
    th_nuis_tr = nuis_thetas[:n_train]
    th_nuis_va = nuis_thetas[n_train : n_train + n_val]
    th_nuis_te = nuis_thetas[n_train + n_val :]
    th_cosmo_tr, th_cosmo_va, th_cosmo_te = th_nuis_tr[:, :2], th_nuis_va[:, :2], th_nuis_te[:, :2]
    th_3d_tr, th_3d_va, th_3d_te = th_nuis_tr[:, [0, 1, 15]], th_nuis_va[:, [0, 1, 15]], th_nuis_te[:, [0, 1, 15]]

    th_fid_18 = np.array([
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"],
        FIDUCIAL_THETA["A_IA"], FIDUCIAL_THETA["eta_IA"],
        FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"],
        balrog_cal["empirical_cm"], balrog_cal["empirical_cn"],
        balrog_cal["empirical_cm2"], balrog_cal["empirical_cn2"],
        0.0, 0.0, 0.0, 0.0, 0.0,
        FIDUCIAL_THETA["A_bar"], FIDUCIAL_THETA["alpha_b2"], FIDUCIAL_THETA["alpha_blend"],
    ], dtype=np.float64)

    idx_lo_2pt, idx_lo_all = build_lowres_like_2d_indices()

    def _build_probe_bundle(y_all: np.ndarray, y_st: np.ndarray, *, n_kk: int, n_2pt_2d: int, n_2d_tot: int, inc_b2pt: bool) -> dict:
        y_tr = y_all[:n_train]
        y_va = y_all[n_train : n_train + n_val]
        y_te = y_all[n_train + n_val :]
        comp = sm.fit_multiparam_moped_compressor(
            th_nuis_tr, y_tr, theta_fid=th_fid_18, n_cosmo=2, degree=1, ridge=1e-3, lw_shrink=0.05
        )
        b_sel = np.vstack([comp["b_marg_cosmo"], comp["b_moped"][[0, 1, 2, 3, 4, 5, 7, 15, 16, 17]]])
        kw = dict(n_kk=n_kk, n_2pt_2d=n_2pt_2d, n_2d_tot=n_2d_tot, include_b2pt=inc_b2pt)
        return {
            "comp": comp,
            "y_tr": y_tr, "y_va": y_va, "y_te": y_te, "y_st": y_st,
            "t_tr": _extract_probe_features(y_tr, comp["d_mean"], b_sel, comp["std_res"], **kw),
            "t_va": _extract_probe_features(y_va, comp["d_mean"], b_sel, comp["std_res"], **kw),
            "t_te": _extract_probe_features(y_te, comp["d_mean"], b_sel, comp["std_res"], **kw),
            "t_st": _extract_probe_features(y_st, comp["d_mean"], b_sel, comp["std_res"], **kw),
        }

    # Exact high-res (nside=1024) and low-res-cut (ell<=950, theta>=4') bundles on identical seeds
    b_hi_2pt = _build_probe_bundle(
        np.concatenate([nuis_2d[:, :DIM_2D_2PT], nuis_3d], axis=1),
        np.concatenate([st_2d[:, :DIM_2D_2PT], st_3d], axis=1),
        n_kk=42, n_2pt_2d=74, n_2d_tot=74, inc_b2pt=False,
    )
    b_hi_uni = _build_probe_bundle(
        np.concatenate([nuis_2d, nuis_3d], axis=1),
        np.concatenate([st_2d, st_3d], axis=1),
        n_kk=42, n_2pt_2d=74, n_2d_tot=248, inc_b2pt=True,
    )
    b_lo_2pt = _build_probe_bundle(
        np.concatenate([nuis_2d[:, idx_lo_2pt], nuis_3d], axis=1),
        np.concatenate([st_2d[:, idx_lo_2pt], st_3d], axis=1),
        n_kk=30, n_2pt_2d=62, n_2d_tot=62, inc_b2pt=False,
    )
    b_lo_uni = _build_probe_bundle(
        np.concatenate([nuis_2d[:, idx_lo_all], nuis_3d], axis=1),
        np.concatenate([st_2d[:, idx_lo_all], st_3d], axis=1),
        n_kk=30, n_2pt_2d=62, n_2d_tot=146, inc_b2pt=True,
    )
    assert b_hi_2pt["y_tr"].shape[1] == 146 and b_hi_uni["y_tr"].shape[1] == 320
    assert b_lo_2pt["y_tr"].shape[1] == 134 and b_lo_uni["y_tr"].shape[1] == 218

    # =========================================================================
    # PILLAR 1: Strict Validation-Only Flow Selection + 2D & 3D Degeneracy Breaking
    # =========================================================================
    print("[PILLAR 1] Training nside=1024 RQ-NSF Flow candidates (strict validation-only selection)...")
    candidate_specs = {
        "flow_4l_h48": dict(n_ensemble=10, n_layers=4, n_bins=8, bound=5.0, hidden_dims=(48, 48),
                            n_epochs=750, batch_size=128, lr=1.5e-3, weight_decay=1e-3, patience=75,
                            use_logit_prior=False, seed=12026),
        "flow_4l_h64": dict(n_ensemble=10, n_layers=4, n_bins=8, bound=5.0, hidden_dims=(64, 64),
                            n_epochs=750, batch_size=128, lr=1.5e-3, weight_decay=2e-3, patience=75,
                            use_logit_prior=False, seed=12526),
        "flow_6l_h48": dict(n_ensemble=10, n_layers=6, n_bins=8, bound=5.0, hidden_dims=(48, 48),
                            n_epochs=750, batch_size=128, lr=1.2e-3, weight_decay=2e-3, patience=75,
                            use_logit_prior=False, seed=13026),
    }

    cand_models_u, cand_models_2 = {}, {}
    val_nlls_u = {}
    cand_val_summary = {}
    for ckey, ckw in candidate_specs.items():
        f_u = sm.ConditionalSplineFlowEnsemble.train(
            b_hi_uni["t_tr"], th_cosmo_tr, b_hi_uni["t_va"], th_cosmo_va, SBI_PRIOR_BOUNDS_2D, **ckw
        )
        f_2 = sm.ConditionalSplineFlowEnsemble.train(
            b_hi_2pt["t_tr"], th_cosmo_tr, b_hi_2pt["t_va"], th_cosmo_va, SBI_PRIOR_BOUNDS_2D, **ckw
        )
        vn_u = float(-np.mean(f_u.log_prob(b_hi_uni["t_va"], th_cosmo_va)))
        vn_2 = float(-np.mean(f_2.log_prob(b_hi_2pt["t_va"], th_cosmo_va)))
        s_va_u = f_u.sample(b_hi_uni["t_va"], n_samples=1000, seed=401)
        tarp_va_u = sm.tarp_coverage_test(s_va_u, th_cosmo_va, seed=402)
        val_nlls_u[ckey] = vn_u
        cand_models_u[ckey] = f_u
        cand_models_2[ckey] = f_2
        cand_val_summary[ckey] = {
            "val_nll_unified": vn_u,
            "val_nll_2pt": vn_2,
            "val_tarp_iae_unified": float(tarp_va_u["integrated_abs_error"]),
            "val_tarp_ecp68_unified": float(tarp_va_u["ecp_68"]),
            "val_tarp_ks_p_unified": float(tarp_va_u["ks_pvalue"]),
        }
        print(
            f"       [{ckey}] valNLL(uni)={vn_u:.4f}, valNLL(2pt)={vn_2:.4f} | "
            f"valTARP 68={100*tarp_va_u['ecp_68']:.1f}%, IAE={tarp_va_u['integrated_abs_error']:.4f}, KS_p={tarp_va_u['ks_pvalue']:.3f}"
        )

    # Strictly validation-only model selection (zero test-set exposure)
    selected_key = min(val_nlls_u, key=val_nlls_u.get)
    flow_u = cand_models_u[selected_key]
    flow_2 = cand_models_2[selected_key]
    print(f"[PILLAR 1] Validation-selected Flow: {selected_key} (val NLL = {val_nlls_u[selected_key]:.4f})")

    # Strictly validation-only latent-temperature TARP calibration (evaluated ONCE on held-out test!)
    print("[PILLAR 2A] Running strictly validation-only latent-temperature TARP calibration...")
    cal_u = sm.calibrate_flow_temperature_tarp(
        flow_u, b_hi_uni["t_va"], th_cosmo_va,
        temp_grid=np.linspace(0.90, 1.24, 18), n_samples=1500, max_epistemic_width=1.10, seed=701,
    )
    cal_2 = sm.calibrate_flow_temperature_tarp(
        flow_2, b_hi_2pt["t_va"], th_cosmo_va,
        temp_grid=np.linspace(0.90, 1.24, 18), n_samples=1500, max_epistemic_width=1.10, seed=702,
    )
    tau_u = float(cal_u["best_temperature"])
    tau_2 = float(cal_2["best_temperature"])
    print(
        f"       [VAL CAL] unified tau*={tau_u:.3f} (val IAE {cal_u['val_raw']['iae']:.4f} -> {cal_u['val_calibrated']['iae']:.4f}, "
        f"KS p {cal_u['val_raw']['ks_pvalue']:.3f} -> {cal_u['val_calibrated']['ks_pvalue']:.3f}) | "
        f"2pt tau*={tau_2:.3f}"
    )

    # Single held-out test evaluation (raw vs calibrated)
    su_te_raw = flow_u.sample(b_hi_uni["t_te"], n_samples=2000, seed=505, temperature=1.0)
    su_te_cal = flow_u.sample(b_hi_uni["t_te"], n_samples=2000, seed=505, temperature=tau_u)
    s2_te_cal = flow_2.sample(b_hi_2pt["t_te"], n_samples=2000, seed=505, temperature=tau_2)

    def _eval_2d(samps, truth):
        return {
            "sbc": sm.sbc_rank_test(samps, truth, ("S_8", "Omega_m")),
            "tarp": sm.tarp_coverage_test(samps, truth, seed=606),
            "metrics": sm.posterior_summary_metrics(samps, truth, ("S_8", "Omega_m")),
        }

    eval_u_raw = _eval_2d(su_te_raw, th_cosmo_te)
    eval_u_cal = _eval_2d(su_te_cal, th_cosmo_te)
    eval_2_cal = _eval_2d(s2_te_cal, th_cosmo_te)
    print(
        f"       [TEST RAW]  TARP 68/95={100*eval_u_raw['tarp']['ecp_68']:.1f}%/{100*eval_u_raw['tarp']['ecp_95']:.1f}%, "
        f"IAE={eval_u_raw['tarp']['integrated_abs_error']:.4f}, KS_p={eval_u_raw['tarp']['ks_pvalue']:.3f}, "
        f"ep=({eval_u_raw['metrics']['epistemic_width_ratio']['S_8']:.3f}x, {eval_u_raw['metrics']['epistemic_width_ratio']['Omega_m']:.3f}x)"
    )
    print(
        f"       [TEST CAL]  TARP 68/95={100*eval_u_cal['tarp']['ecp_68']:.1f}%/{100*eval_u_cal['tarp']['ecp_95']:.1f}%, "
        f"IAE={eval_u_cal['tarp']['integrated_abs_error']:.4f}, KS_p={eval_u_cal['tarp']['ks_pvalue']:.3f}, "
        f"ep=({eval_u_cal['metrics']['epistemic_width_ratio']['S_8']:.3f}x, {eval_u_cal['metrics']['epistemic_width_ratio']['Omega_m']:.3f}x)"
    )

    foms_2d_u = np.array([1.0 / math.sqrt(max(float(np.linalg.det(np.cov(su_te_cal[i], rowvar=False))), 1e-30)) for i in range(n_test)])
    foms_2d_2 = np.array([1.0 / math.sqrt(max(float(np.linalg.det(np.cov(s2_te_cal[i], rowvar=False))), 1e-30)) for i in range(n_test)])
    fom_ratios_2d_hi = foms_2d_u / np.maximum(foms_2d_2, 1e-30)

    # Low-res ablation (2D) on identical seeds using the exact same selected architecture
    ckw_sel = candidate_specs[selected_key]
    flow_lo_u = sm.ConditionalSplineFlowEnsemble.train(b_lo_uni["t_tr"], th_cosmo_tr, b_lo_uni["t_va"], th_cosmo_va, SBI_PRIOR_BOUNDS_2D, **ckw_sel)
    flow_lo_2 = sm.ConditionalSplineFlowEnsemble.train(b_lo_2pt["t_tr"], th_cosmo_tr, b_lo_2pt["t_va"], th_cosmo_va, SBI_PRIOR_BOUNDS_2D, **ckw_sel)
    s_lo_u = flow_lo_u.sample(b_lo_uni["t_te"], n_samples=2000, seed=505)
    s_lo_2 = flow_lo_2.sample(b_lo_2pt["t_te"], n_samples=2000, seed=505)
    foms_2d_lo_u = np.array([1.0 / math.sqrt(max(float(np.linalg.det(np.cov(s_lo_u[i], rowvar=False))), 1e-30)) for i in range(n_test)])
    foms_2d_lo_2 = np.array([1.0 / math.sqrt(max(float(np.linalg.det(np.cov(s_lo_2[i], rowvar=False))), 1e-30)) for i in range(n_test)])
    fom_ratios_2d_lo = foms_2d_lo_u / np.maximum(foms_2d_lo_2, 1e-30)

    # =========================================================================
    # PILLAR 1B: 3D (S_8, Omega_m, A_bar) Flow SBI — High-Res vs Low-Res on Identical Seeds
    # =========================================================================
    print("[PILLAR 1B] Training 3D (S_8, Omega_m, A_bar) Flow SBI for nside=1024 AND low-res cut...")
    flow3d_kw = dict(
        n_ensemble=8, n_layers=4, n_bins=8, bound=5.5, hidden_dims=(64, 64),
        n_epochs=650, batch_size=128, lr=1.5e-3, weight_decay=1e-3, patience=65,
        use_logit_prior=False,
    )
    f3_hi_2 = sm.ConditionalSplineFlowEnsemble.train(b_hi_2pt["t_tr"], th_3d_tr, b_hi_2pt["t_va"], th_3d_va, SBI_PRIOR_BOUNDS_3D, seed=14026, **flow3d_kw)
    f3_hi_u = sm.ConditionalSplineFlowEnsemble.train(b_hi_uni["t_tr"], th_3d_tr, b_hi_uni["t_va"], th_3d_va, SBI_PRIOR_BOUNDS_3D, seed=14526, **flow3d_kw)
    f3_lo_2 = sm.ConditionalSplineFlowEnsemble.train(b_lo_2pt["t_tr"], th_3d_tr, b_lo_2pt["t_va"], th_3d_va, SBI_PRIOR_BOUNDS_3D, seed=15026, **flow3d_kw)
    f3_lo_u = sm.ConditionalSplineFlowEnsemble.train(b_lo_uni["t_tr"], th_3d_tr, b_lo_uni["t_va"], th_3d_va, SBI_PRIOR_BOUNDS_3D, seed=15526, **flow3d_kw)

    s3_hi_2 = f3_hi_2.sample(b_hi_2pt["t_te"], n_samples=2000, seed=611)
    s3_hi_u = f3_hi_u.sample(b_hi_uni["t_te"], n_samples=2000, seed=611)
    s3_lo_2 = f3_lo_2.sample(b_lo_2pt["t_te"], n_samples=2000, seed=611)
    s3_lo_u = f3_lo_u.sample(b_lo_uni["t_te"], n_samples=2000, seed=611)

    b3_hi_2, foms3_hi_2 = _summarize_3d_baryon(s3_hi_2, th_3d_te)
    b3_hi_u, foms3_hi_u = _summarize_3d_baryon(s3_hi_u, th_3d_te)
    b3_lo_2, foms3_lo_2 = _summarize_3d_baryon(s3_lo_2, th_3d_te)
    b3_lo_u, foms3_lo_u = _summarize_3d_baryon(s3_lo_u, th_3d_te)

    fom_ratios_3d_hi = foms3_hi_u / np.maximum(foms3_hi_2, 1e-30)
    fom_ratios_3d_lo = foms3_lo_u / np.maximum(foms3_lo_2, 1e-30)

    baryon_3d_hi = {
        "2pt_only": b3_hi_2,
        "unified_b2pt": b3_hi_u,
        "sigma_abar_reduction_frac": float(1.0 - b3_hi_u["median_sigma_abar"] / max(b3_hi_2["median_sigma_abar"], 1e-30)),
        "fom_3d_median_per_mock_gain": float(np.median(fom_ratios_3d_hi)),
        "fom_3d_iqr_per_mock_gain": [float(np.quantile(fom_ratios_3d_hi, 0.25)), float(np.quantile(fom_ratios_3d_hi, 0.75))],
        "fom_3d_frac_positive_gain": float(np.mean(fom_ratios_3d_hi > 1.0)),
    }
    baryon_3d_lo = {
        "2pt_only": b3_lo_2,
        "unified_b2pt": b3_lo_u,
        "sigma_abar_reduction_frac": float(1.0 - b3_lo_u["median_sigma_abar"] / max(b3_lo_2["median_sigma_abar"], 1e-30)),
        "fom_3d_median_per_mock_gain": float(np.median(fom_ratios_3d_lo)),
        "fom_3d_iqr_per_mock_gain": [float(np.quantile(fom_ratios_3d_lo, 0.25)), float(np.quantile(fom_ratios_3d_lo, 0.75))],
        "fom_3d_frac_positive_gain": float(np.mean(fom_ratios_3d_lo > 1.0)),
    }
    print(
        f"       [3D HIGH-RES nside=1024] sig(A_bar): {b3_hi_2['median_sigma_abar']:.4f} -> {b3_hi_u['median_sigma_abar']:.4f} "
        f"({-100*baryon_3d_hi['sigma_abar_reduction_frac']:+.1f}%) | 3D FoM gain={baryon_3d_hi['fom_3d_median_per_mock_gain']:.3f}x"
    )
    print(
        f"       [3D LOW-RES  cut<=950]   sig(A_bar): {b3_lo_2['median_sigma_abar']:.4f} -> {b3_lo_u['median_sigma_abar']:.4f} "
        f"({-100*baryon_3d_lo['sigma_abar_reduction_frac']:+.1f}%) | 3D FoM gain={baryon_3d_lo['fom_3d_median_per_mock_gain']:.3f}x"
    )

    ex_idx = int(np.argmin(np.sum(((th_3d_te - np.array([0.79, 0.315, 0.35])) / np.array([0.05, 0.05, 0.15])) ** 2, axis=1)))

    # =========================================================================
    # PILLAR 2B: Stress Tests & PreUnblindingOODGuard (including Baryon-Profile Shape Misspec)
    # =========================================================================
    print("[PILLAR 2B] Evaluating calibrated Flow + PreUnblindingOODGuard on 5 stress modes...")
    s_flow_u_st = flow_u.sample(b_hi_uni["t_st"], n_samples=2000, seed=801, temperature=tau_u)
    s_flow_2_st = flow_2.sample(b_hi_2pt["t_st"], n_samples=2000, seed=803, temperature=tau_2)

    stress_bias_per_mode = {}
    for m_id, m_name in enumerate(STRESS_MODES):
        sel = st_mode_ids == m_id
        th_m = st_thetas[sel, :2]
        stress_bias_per_mode[m_name] = {
            "n_mocks": int(np.sum(sel)),
            "flow_unified": _eval_2d(s_flow_u_st[sel], th_m),
            "flow_2pt": _eval_2d(s_flow_2_st[sel], th_m),
        }
        fu = stress_bias_per_mode[m_name]["flow_unified"]["sbc"]["per_param"]
        print(
            f"       [STRESS {m_name}] Flow(uni) bias=({fu['S_8']['mean_bias_sigma']:+.2f}s, {fu['Omega_m']['mean_bias_sigma']:+.2f}s)"
        )

    probe_slices_highres = {
        "cl_kk": slice(0, 42),
        "3x2pt_2d": slice(0, 74),
        "b2pt": slice(74, 248),
        "p3d": slice(248, 320),
    }
    su_va_cal = flow_u.sample(b_hi_uni["t_va"], n_samples=500, seed=901, temperature=tau_u)
    ood_guard = sm.PreUnblindingOODGuard.fit(
        b_hi_uni["t_tr"], b_hi_uni["y_tr"], th_cosmo_tr,
        b_hi_uni["t_va"], b_hi_uni["y_va"], su_va_cal,
        probe_slices=probe_slices_highres,
        lw_shrink_x=0.02, lw_shrink_data=0.05, n_ppc_draws=48,
        flow_layers=4, flow_epochs=350, seed=909,
    )
    alarms_te = ood_guard.evaluate_alarms(b_hi_uni["t_te"], b_hi_uni["y_te"], su_te_cal, seed=910)
    alarms_st = ood_guard.evaluate_alarms(b_hi_uni["t_st"], b_hi_uni["y_st"], s_flow_u_st, seed=911)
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
        fn = m_dict["flow_nll"]
        pt = m_dict["probe_tension"]
        dg = m_dict["dual_gate_z"]
        print(
            f"       [OOD {m_name}] flow_nll AUROC={fn['auroc']:.3f} (TPR@5%={100*fn['tpr_at_target_fpr']:.1f}%) | "
            f"probe_tension AUROC={pt['auroc']:.3f} (TPR@5%={100*pt['tpr_at_target_fpr']:.1f}%) | "
            f"dual_gate AUROC={dg['auroc']:.3f} (TPR@5%={100*dg['tpr_at_target_fpr']:.1f}%, testFPR={100*dg['test_fpr_at_val_5pct']:.1f}%)"
        )

    results = {
        "meta": {
            "wave": "River 3 Wave 12",
            "strictly_mock_based": True,
            "hard_blinding_wall_enforced": True,
            "nside": int(args.nside),
            "lmax": 2 * int(args.nside),
            "box_mpc": float(args.box_mpc),
            "theta_scales_arcmin": list(THETA_SCALES),
            "ell_edges_kk": ELL_EDGES_KK.tolist(),
            "euclid_dr1_blend_anchor": {
                "source": "Delta Burst 9-10 Euclid DR1 Wide North MER/VIS (183.9 deg^2, co-shear + R_sel, zero Q1)",
                "dr1_s1_s4_ref": list(BLEND_PRIOR.dr1_s1_s4_ref),
                "mapped_3bin_dm_fid": list(BLEND_PRIOR.dm_fid_bins),
            },
            "baryon_prior": f"A_bar ~ U({A_BAR_BOUNDS[0]}, {A_BAR_BOUNDS[1]}), k_bar={K_BAR_HMPC} h/Mpc, bar_power={BAR_POWER_FID}",
            "n_nuis_train": n_train,
            "n_nuis_val": n_val,
            "n_nuis_test": n_test,
            "n_stress_per_mode": N_PER_STRESS,
            "area_unions_deg2": area_unions,
            "area_desi_overlap_deg2": area_overlap,
            "reusable_archive": str(REUSABLE_ARCHIVE_PATH),
            "wave11_nside512_reference": WAVE11_NSIDE512_REF,
        },
        "pillar1_highres1024": {
            "n_dim_2pt_only": int(b_hi_2pt["y_tr"].shape[1]),
            "n_dim_unified_b2pt": int(b_hi_uni["y_tr"].shape[1]),
            "selected_model": selected_key,
            "selection_criterion": "minimum_ensemble_validation_nll_physical_strict_no_test_peeking",
            "candidate_validation_summary": cand_val_summary,
            "beyond2pt_fom_gain_2d": {
                "median_per_mock_gain": float(np.median(fom_ratios_2d_hi)),
                "iqr_per_mock_gain": [float(np.quantile(fom_ratios_2d_hi, 0.25)), float(np.quantile(fom_ratios_2d_hi, 0.75))],
                "frac_positive_gain": float(np.mean(fom_ratios_2d_hi > 1.0)),
                "ratio_of_medians": float(np.median(foms_2d_u) / max(float(np.median(foms_2d_2)), 1e-30)),
                "median_fom_unified": float(np.median(foms_2d_u)),
                "median_fom_2pt_only": float(np.median(foms_2d_2)),
            },
            "baryon_degeneracy_3d": baryon_3d_hi,
        },
        "pillar1_lowres_ablation": {
            "n_dim_2pt_only": int(b_lo_2pt["y_tr"].shape[1]),
            "n_dim_unified_b2pt": int(b_lo_uni["y_tr"].shape[1]),
            "beyond2pt_fom_gain_2d": {
                "median_per_mock_gain": float(np.median(fom_ratios_2d_lo)),
                "iqr_per_mock_gain": [float(np.quantile(fom_ratios_2d_lo, 0.25)), float(np.quantile(fom_ratios_2d_lo, 0.75))],
                "frac_positive_gain": float(np.mean(fom_ratios_2d_lo > 1.0)),
                "ratio_of_medians": float(np.median(foms_2d_lo_u) / max(float(np.median(foms_2d_lo_2)), 1e-30)),
            },
            "baryon_degeneracy_3d": baryon_3d_lo,
        },
        "pillar2_tarp_closure": {
            "best_temperature_unified": tau_u,
            "best_temperature_2pt": tau_2,
            "val_calibration_unified": cal_u,
            "val_calibration_2pt": cal_2,
            "test_raw": eval_u_raw,
            "test_calibrated": eval_u_cal,
            "test_2pt_calibrated": eval_2_cal,
        },
        "pillar2_stress_and_ood": {
            "stress_bias_per_mode": stress_bias_per_mode,
            "ood_guard": {
                "marginal_flow_val_loss": float(ood_guard.marginal_flow.val_loss),
                "val_thresholds_5pct": ood_guard.val_thresholds_5pct,
                "in_dist_test_alarm_fpr": {
                    "alarm_combined_max": float(np.mean(alarms_te["alarm_combined_max"])),
                    "alarm_probe_tension": float(np.mean(alarms_te["alarm_probe_tension"])),
                    "alarm_dual_5pct": float(np.mean(alarms_te["alarm_dual_5pct"])),
                    "alarm_any_primary": float(np.mean(alarms_te["alarm_any_primary"])),
                },
                "per_mode": ood_per_mode,
            },
        },
    }

    plot_data = {
        "fom_ratios_2d_hi": fom_ratios_2d_hi,
        "fom_ratios_3d_hi": fom_ratios_3d_hi,
        "fom_ratios_3d_lo": fom_ratios_3d_lo,
        "example_3d_2pt_hi": s3_hi_2[ex_idx],
        "example_3d_uni_hi": s3_hi_u[ex_idx],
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
    p.add_argument("--n-per-shard", type=int, default=30)
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=900.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=400)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--nthreads", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument("--out-json", type=str, default="results/unions_highres_baryon_tarp_sbi.json")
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
