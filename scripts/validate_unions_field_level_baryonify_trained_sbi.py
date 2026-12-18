#!/usr/bin/env python3
"""River 3 Wave 15: Field-Level Schneider19 Baryonify-Trained nside=1024 UNIONS genshear Flow SBI Mirror.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections
and River 1 Wave 9 strictly Euclid DR1-only calibration summaries; zero real galaxy shear
is ever read, computed, or plotted).

Directly closes the scientific gap discovered in River 3 Wave 14 (Pruned #24):
  1. Trains matched 2pt-only (146-D) and 2pt + beyond-2pt (320-D) RQ-NSF Conditional
     Spline Flow SBI posteriors directly on physical field-level `narcissus.fields.baryonify`
     Schneider19 halo-shell displacements across a broad physical feedback prior
     (log10 M_c in [12.2, 15.2], theta_ej in [1.6, 7.6]) while marginalizing all 15
     UNIONS systematics (n(z) shifts, A_IA, eta_IA, b1, alpha_b2, quadratic Balrog
     crowding, Euclid DR1 blend prior, and 2-color MegaCam chromatic PSF residual).
  2. Infers both 2D (S_8, Omega_m) and 4D (S_8, Omega_m, log10 M_c, theta_ej) posteriors,
     quantifying exact 2D/3D/4D FoM gains of beyond-2pt (wavelet L1 + kappa peaks + PDF +
     scattering) over 2pt-only and calibrating 2D & 4D TARP coverage on 100%-independent
     held-out test lightcones.
  3. Evaluates closure across 12 paired CRN nside=1024 stress regimes (50 lightcones each):
     the 8 Wave 14 archived regimes (dmo_nla_control, BAHAMAS-7.6/7.8/8.0, infusion
     delta-NLA/TATT, 1-loop TATT, combined baryonify+infusion TATT) plus 4 newly generated
     CRN-matched regimes on the identical 50 seeds: fixed noise-free `ia_halo_cen_sat_fixed`
     & `combined_baryonify_halo_ia_fixed` (closing Wave 14's documented caveat), within-prior
     gas-profile-shape mismatch (`baryonify_alt_profile`), and native Schneider25
     out-of-family physical baryonification (`baryonify_s25_oof`), testing both cosmology
     robustness and `PreUnblindingOODGuard` detection.
"""

from __future__ import annotations

import argparse
from functools import partial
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
    field_level_stress as fls,
    sbi_mirror as sm,
    unified_mirror as um,
)
from narcissus.cosmology import theory
from narcissus.fields import alignments, baryonify as bfy, lensing, nbody, sht
from narcissus.contracts.conditions import HealpixSkyConditions
from narcissus.survey.surveys.unions_sky import load_unions_maps_npz

# --- Strictly Blinded Paths (mask + shape-noise variance + synthetic Balrog ONLY) ---
MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
R1_W9_BALROG_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w9_coshear_real_sky_balrog_summary.json"
)
WAVE14_MOCK_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w14_field_level_baryonify_ia_stress_mocks.npz"
)
WAVE14_SUMMARY_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w14_field_level_baryonify_ia_sbi_summary.json"
)
WAVE15_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w15_field_level_baryonify_trained_sbi.npz"
)

# --- Survey & Observable Configuration (Exact Wave 13/14 nside=1024 Geometry) ---
N_SRC_BINS = 3
N_LENS_BINS = 2
THETA_SCALES = (1.8, 4.0, 8.0, 16.0)
N_SCALES = len(THETA_SCALES)
ELL_EDGES_KK = np.array([30.0, 90.0, 180.0, 320.0, 560.0, 950.0, 1400.0, 2000.0], dtype=np.float64)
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

DIM_2D_2PT = 74   # 42 kk + 8 gg + 24 gk
DIM_2D_TOTAL = 248
DIM_3D_TOTAL = 4 * N_K_3D  # 72

# Physical Schneider19 field-level baryonification prior
LOG10_MC_BOUNDS = (12.2, 15.2)
THETA_EJ_BOUNDS = (1.6, 7.6)
SBI_PRIOR_BOUNDS_2D = ((0.70, 0.88), (0.24, 0.40))
SBI_PRIOR_BOUNDS_4D = ((0.70, 0.88), (0.24, 0.40), LOG10_MC_BOUNDS, THETA_EJ_BOUNDS)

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
    "log10_mc": 13.8,
    "theta_ej": 4.2,
    "alpha_b2": 0.75,
    "alpha_blend": 1.00,
}

LENS_BINS_SPEC = [
    {"name": "desi_bgs_lowz", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2_ref": 0.60, "bs2_ref": -0.20, "nbar_3d": 4.0e-4},
    {"name": "desi_lrg_midz", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.85, "b2_ref": 0.85, "bs2_ref": -0.35, "nbar_3d": 3.0e-4},
]

# Parameter columns (19 total):
# 0:S_8, 1:Omega_m, 2:log10_mc, 3:theta_ej, 4:A_IA, 5:eta_IA, 6:b1_0, 7:b1_1,
# 8:c_m, 9:c_n, 10:c_m2, 11:c_n2, 12..14:dz_src_0..2, 15..16:dz_lens_0..1,
# 17:alpha_b2, 18:alpha_blend_gs
PARAM_NAMES = (
    "S_8", "Omega_m", "log10_mc", "theta_ej",
    "A_IA", "eta_IA", "b1_0", "b1_1",
    "c_m", "c_n", "c_m2", "c_n2",
    "dz_src_0", "dz_src_1", "dz_src_2",
    "dz_lens_0", "dz_lens_1",
    "alpha_b2", "alpha_blend_gs",
)

W14_REUSED_STRESS_MODES = (
    "dmo_nla_control",
    "baryonify_weak",
    "baryonify_fiducial",
    "baryonify_strong",
    "ia_delta_nla",
    "ia_infusion_tatt",
    "ia_tatt_1loop",
    "combined_baryonify_infusion_ia",
)

W15_EXTRA_STRESS_MODES = (
    "ia_halo_cen_sat_fixed",
    "combined_baryonify_halo_ia_fixed",
    "baryonify_alt_profile",
    "baryonify_s25_oof",
)

ALL_STRESS_MODES = W14_REUSED_STRESS_MODES + W15_EXTRA_STRESS_MODES

STRESS_LABELS = {
    "dmo_nla_control": "DMO + NLA (CRN control)",
    "baryonify_weak": "S19 Weak (BAHAMAS-7.6)",
    "baryonify_fiducial": "S19 Fiducial (BAHAMAS-7.8)",
    "baryonify_strong": "S19 Strong (BAHAMAS-8.0)",
    "ia_delta_nla": "Infusion δ-NLA",
    "ia_infusion_tatt": "Infusion TATT",
    "ia_tatt_1loop": "1-Loop TATT",
    "combined_baryonify_infusion_ia": "Comb: S19-7.8 + Infusion TATT",
    "ia_halo_cen_sat_fixed": "Halo Cen+Sat IA (fixed noise-free)",
    "combined_baryonify_halo_ia_fixed": "Comb: S19-7.8 + Halo IA (fixed)",
    "baryonify_alt_profile": "Alt S19 Profile (steep β, flat γ/δ)",
    "baryonify_s25_oof": "Schneider25 OOF (native model='s25')",
}

# True (log10 M_c, theta_ej) for feedback recovery evaluation
BARYON_TRUTHS = {
    "baryonify_weak": (13.2, 3.0),
    "baryonify_fiducial": (13.8, 4.2),
    "baryonify_strong": (14.5, 6.0),
    "combined_baryonify_infusion_ia": (13.8, 4.2),
    "combined_baryonify_halo_ia_fixed": (13.8, 4.2),
    "baryonify_alt_profile": (13.8, 4.2),
}


def make_cosmo(s8: float, om: float, h: float = 0.674, ns: float = 0.965, w0: float = -1.0, mnu: float = 0.06) -> theory.Cosmology:
    sig8 = float(s8) / math.sqrt(float(om) / 0.3)
    return theory.Cosmology(
        omega_m=float(om), omega_b=0.049, h=float(h), n_s=float(ns),
        sigma_8=sig8, A_s=None, w0=float(w0), m_nu=float(mnu),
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
    out = np.empty_like(nz_bins)
    for b in range(nz_bins.shape[0]):
        shifted = np.interp(z_grid - float(dz_vec[b]), z_grid, nz_bins[b], left=0.0, right=0.0)
        area = float(np.trapezoid(shifted, z_grid))
        out[b] = shifted / max(area, 1e-12)
    return out


def calibrate_balrog_quadratic_priors_from_18tiles() -> dict:
    """Measure empirical 18-tile synthetic MegaCam Balrog linear & quadratic crowding slopes + JK uncertainties."""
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
    tiles_clean = d["tile_id"][clean_sel]
    ut = np.unique(tiles_clean)
    n_tiles_ref = int(ut.size)

    w = 0.5 * (d["gs_0.4_smooth_1p_w"][clean_sel] + d["gs_0.4_smooth_1m_w"][clean_sel])
    de = 0.5 * (d["gs_0.4_smooth_1p_e1"][clean_sel] - d["gs_0.4_smooth_1m_e1"][clean_sel]) / 0.02
    rw = 0.5 * (d["gs_0.4_smooth_1p_Rw11"][clean_sel] + d["gs_0.4_smooth_1m_Rw11"][clean_sel])
    b_edges = (-10.0, 0.0, 0.9, 10.0)
    x_pos_all = 0.25 * np.log1p(np.exp(np.clip(c_z / 0.25, -40.0, 40.0)))

    def _fit_m_lin_quad(mask_sub: np.ndarray) -> tuple[float, float]:
        lo = mask_sub & (c_z <= 0.0)
        hi = mask_sub & (c_z > 0.5)
        m_lo = float(np.sum(w[lo] * de[lo]) / np.sum(rw[lo]) - 1.0)
        m_hi = float(np.sum(w[hi] * de[hi]) / np.sum(rw[hi]) - 1.0)
        dc = float(np.mean(c_z[hi]) - np.mean(c_z[lo]))
        slope_lin = (m_hi - m_lo) / max(dc, 1e-6)
        xs, ms = [], []
        for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
            sel = mask_sub & (c_z > b0) & (c_z <= b1)
            xs.append(float(np.mean(x_pos_all[sel])))
            ms.append(float(np.sum(w[sel] * de[sel]) / np.sum(rw[sel]) - 1.0))
        coef = np.linalg.solve(np.column_stack([np.ones(3), xs, np.asarray(xs) ** 2 - np.asarray(xs)]), ms)
        return slope_lin, float(coef[2])

    slope_m, quad_m = _fit_m_lin_quad(np.ones(len(c_z), dtype=bool))
    jk_m_lin, jk_m_quad = [], []
    for ti in ut:
        sl, qd = _fit_m_lin_quad(tiles_clean != ti)
        jk_m_lin.append(sl)
        jk_m_quad.append(qd)
    jk_m_lin_a = np.asarray(jk_m_lin, dtype=np.float64)
    jk_m_quad_a = np.asarray(jk_m_quad, dtype=np.float64)
    sigma_cm_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_m_lin_a - np.mean(jk_m_lin_a)) ** 2))))
    sigma_cm2_18 = float(math.sqrt((n_tiles_ref - 1) / n_tiles_ref * float(np.sum((jk_m_quad_a - np.mean(jk_m_quad_a)) ** 2))))

    nsb_all = d["neighbor_sb"][arm_sel]
    tiles_all = d["tile_id"][arm_sel]
    det_all = ((d["gs_0.4_smooth_1p_flags"][arm_sel] == 0) & (d["gs_0.4_smooth_1m_flags"][arm_sel] == 0)).astype(np.float64)
    c_all = np.log1p(np.maximum(nsb_all, 0.0) / med_pos)
    c_all_z = (c_all - float(np.mean(c_all))) / max(float(np.std(c_all)), 1e-12)
    x_clip_all = 3.0 * np.tanh(c_all_z / 3.0)

    def _fit_det_lin_quad(mask_sub: np.ndarray) -> tuple[float, float]:
        lo = mask_sub & (c_all_z <= 0.0)
        hi = mask_sub & (c_all_z > 0.5)
        p_lo = float(np.mean(det_all[lo]))
        p_hi = float(np.mean(det_all[hi]))
        dc = float(np.mean(c_all_z[hi]) - np.mean(c_all_z[lo]))
        slope_lin = (p_hi / max(p_lo, 1e-6) - 1.0) / max(dc, 1e-6)
        xs, ys = [], []
        for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
            sel = mask_sub & (c_all_z > b0) & (c_all_z <= b1)
            xs.append(float(np.mean(x_clip_all[sel])))
            ratio_b = float(np.mean(det_all[sel])) / max(p_lo, 1e-6)
            ys.append(0.5 * math.log(max(2.0 * ratio_b - 1.0, 0.05)))
        coef = np.linalg.solve(np.column_stack([np.ones(3), xs, np.asarray(xs) ** 2]), ys)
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
    npix_hi = hp.nside2npix(int(sky.nside))
    npix_lo = hp.nside2npix(int(target_nside))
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
        stds.append(1.0 / math.sqrt(max(spec["nbar_3d"] * v_pix, 1.0)))
    return np.asarray(stds, dtype=np.float64)


def kappa_to_shear_maps(
    kappa_bins: jax.Array, *, nside: int, lmax: int, nthreads: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    q_list, u_list = [], []
    for b in range(kappa_bins.shape[0]):
        qu = lensing.kappa_to_shear(kappa_bins[b].astype(jnp.float64), nside=int(nside), lmax=int(lmax), nthreads=int(nthreads))
        q_list.append(np.asarray(qu[0], dtype=np.float64))
        u_list.append(np.asarray(qu[1], dtype=np.float64))
    return np.stack(q_list, axis=0), np.stack(u_list, axis=0)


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
    alms_g_precomp: list[jax.Array] | None = None,
    nthreads: int = 1,
) -> np.ndarray:
    """Compute exact 248-D nside=1024 Wave 13/14 2D summary vector."""
    npix = hp.nside2npix(int(nside))
    fp_j = jnp.asarray(fp, dtype=jnp.int32)
    ell_idx_j = jnp.asarray(ell_idx_arr, dtype=jnp.int32)
    ell_arr = jnp.arange(int(lmax) + 1, dtype=jnp.float64)
    f_sky_src = jnp.maximum(jnp.mean(mask_src_j), 1e-6)
    f_sky_gg = jnp.maximum(jnp.mean(mask_lens_j * mask_lens_j), 1e-6)
    f_sky_gk = jnp.maximum(jnp.mean(mask_lens_j * mask_src_j), 1e-6)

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

    edges_kk = [int(e) for e in ELL_EDGES_KK]
    cl_kk_list = []
    for i in range(N_SRC_BINS):
        for j in range(i, N_SRC_BINS):
            cp = (jnp.real(alms_k[i]) * jnp.real(alms_k[j]) + jnp.imag(alms_k[i]) * jnp.imag(alms_k[j])) * m_weight_j
            cl_sum = jnp.zeros(int(lmax) + 1, dtype=jnp.float64).at[ell_idx_j].add(cp)
            cl_ij = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky_src)
            cl_kk_list.append(jnp.stack([jnp.mean(cl_ij[lo:hi]) for lo, hi in zip(edges_kk[:-1], edges_kk[1:])]))
    v_kk = np.asarray(jnp.stack(cl_kk_list, axis=0), dtype=np.float64).ravel()

    alms_g = alms_g_precomp if alms_g_precomp is not None else [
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
    v_gg = np.asarray(jnp.stack(gg_list, axis=0), dtype=np.float64).ravel()
    v_gk = np.asarray(jnp.stack(gk_list, axis=0), dtype=np.float64).ravel()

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

    v_pk = np.asarray(jnp.stack(pk_all, axis=0), dtype=np.float64).ravel()
    v_l1 = np.asarray(jnp.stack(l1_all, axis=0), dtype=np.float64).ravel()
    v_pdf = np.concatenate([
        np.asarray(jnp.stack(mom_all, axis=0), dtype=np.float64).ravel(),
        np.asarray(jnp.stack(pdf_hi_all, axis=0), dtype=np.float64).ravel(),
    ])
    v_st = np.concatenate([
        np.asarray(jnp.stack(s1_all, axis=0), dtype=np.float64).ravel(),
        np.asarray(jnp.stack(s2_all, axis=0), dtype=np.float64).ravel(),
    ])
    v_cross = np.concatenate([
        np.asarray(jnp.stack(cm_list, axis=0), dtype=np.float64).ravel(),
        np.asarray(jnp.stack(cs_list, axis=0), dtype=np.float64).ravel(),
    ])
    vec = np.concatenate([v_kk, v_gg, v_gk, v_pk, v_l1, v_pdf, v_st, v_cross])
    assert vec.size == DIM_2D_TOTAL, f"Expected {DIM_2D_TOTAL}, got {vec.size}"
    return vec


def _pm_3d_basis_fields(
    cosmo: theory.Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    z_eff: float,
    los: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute reusable 3D nonlinear basis fields (rho_real, rho_rsd, delta_sq, s2_c) at z_eff."""
    n_part = int(delta.shape[0])
    ng = n_part
    a_final = 1.0 / (1.0 + float(z_eff))
    bg = nbody.background(cosmo)

    x, p = nbody.pm_particles(
        cosmo, delta, box_size=float(box_size), a_final=a_final,
        a_init=0.1, n_steps=4, mesh_factor=2,
    )
    los_u = jnp.asarray(los, dtype=x.dtype)
    los_u = los_u / jnp.maximum(jnp.linalg.norm(los_u), 1e-12)
    e_a = bg.at(bg.e, jnp.asarray(a_final, dtype=jnp.float64))
    denom = jnp.asarray(a_final * a_final, dtype=x.dtype) * e_a.astype(x.dtype)
    ds_par = jnp.sum(p * los_u[None, :], axis=-1) / denom
    x_rsd = x + ds_par[:, None] * los_u[None, :]

    cell = float(box_size) / float(ng)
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
    return rho_real, rho_rsd, delta_sq, s2_c


@partial(jax.jit, static_argnames=("box_size",))
def _pk3d_from_basis(
    rho_real: jax.Array,
    rho_rsd: jax.Array,
    delta_sq: jax.Array,
    s2_c: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    bs2: jax.Array,
    nbar_3d: jax.Array,
    los: jax.Array,
    key: jax.Array,
    box_size: float = 900.0,
) -> jax.Array:
    """Fast 3D redshift-space P_0, P_2 from precomputed PM basis fields."""
    ng = int(rho_real.shape[0])
    cell = float(box_size) / float(ng)
    dtype = rho_real.dtype
    delta_g = (
        (b1.astype(dtype) - 1.0) * rho_real
        + rho_rsd
        + 0.5 * b2.astype(dtype) * delta_sq
        + bs2.astype(dtype) * s2_c
    )
    p_shot = 1.0 / nbar_3d
    sig_cell = jnp.sqrt(p_shot / (cell**3))
    delta_g = delta_g + sig_cell.astype(dtype) * jax.random.normal(key, (ng, ng, ng), dtype=dtype)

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

    k_ed = jnp.asarray(K_EDGES_3D, dtype=jnp.float64)
    p0_list, p2_list = [], []
    for b in range(N_K_3D):
        in_bin = (k_mag >= k_ed[b]) & (k_mag < k_ed[b + 1])
        w_b = mult * in_bin.astype(jnp.float64)
        w_sum = jnp.maximum(jnp.sum(w_b), 1.0)
        p0_list.append(jnp.sum(w_b * pk_3d) / w_sum - p_shot)
        p2_list.append(5.0 * jnp.sum(w_b * pk_3d * l2) / w_sum)
    return jnp.concatenate([jnp.stack(p0_list), jnp.stack(p2_list)], axis=0)


def _load_balrog_gs_prior() -> sm.EuclidDR1BlendPrior:
    if R1_W9_BALROG_JSON_PATH.exists():
        return sm.EuclidDR1BlendPrior.from_balrog_summary(
            R1_W9_BALROG_JSON_PATH, estimator="genshear", ref_estimator="mcal_0.707"
        )
    return sm.EuclidDR1BlendPrior.from_estimator("genshear", ref_estimator="mcal_0.707")


def _atomic_save_npz(tmp_dir: Path, final_path: Path, **arrays) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"{final_path.stem}_{int(time.time() * 1e6)}.npz"
    np.savez_compressed(tmp_file, **arrays)
    shutil.move(str(tmp_file), str(final_path))


def _build_lightcone_plan(
    n_train_lc: int,
    k_train: int,
    n_val_lc: int,
    k_val: int,
    n_test_lc: int,
    k_test: int,
    *,
    balrog_cal: dict,
    bp_gs: sm.EuclidDR1BlendPrior,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic Sobol cosmology + nuisance plan for train/val/test lightcones.

    Returns
    -------
    lc_cosmo : (n_lc, 2) array of (S_8, Omega_m)
    lc_split : (n_lc,) int64 array (0=train, 1=val, 2=test)
    lc_k : (n_lc,) int64 array of draws per lightcone
    thetas_all : (n_tot, 19) full parameter matrix aligned with (lc_idx, draw_k)
    """
    n_lc = int(n_train_lc + n_val_lc + n_test_lc)
    sampler = qmc.Sobol(d=2, scramble=True, seed=int(seed) + 101)
    u = sampler.random(n_lc)
    s8_lo, s8_hi = SBI_PRIOR_BOUNDS_2D[0]
    om_lo, om_hi = SBI_PRIOR_BOUNDS_2D[1]
    lc_cosmo = np.column_stack([
        s8_lo + u[:, 0] * (s8_hi - s8_lo),
        om_lo + u[:, 1] * (om_hi - om_lo),
    ])
    # Shuffle Sobol order so train/val/test each cover the full 2D prior uniformly
    rng = np.random.default_rng(int(seed) + 202)
    perm = rng.permutation(n_lc)
    lc_cosmo = lc_cosmo[perm]

    lc_split = np.concatenate([
        np.zeros(n_train_lc, dtype=np.int64),
        np.ones(n_val_lc, dtype=np.int64),
        np.full(n_test_lc, 2, dtype=np.int64),
    ])
    lc_k = np.concatenate([
        np.full(n_train_lc, k_train, dtype=np.int64),
        np.full(n_val_lc, k_val, dtype=np.int64),
        np.full(n_test_lc, k_test, dtype=np.int64),
    ])

    n_tot = int(np.sum(lc_k))
    cosmo_rep = np.repeat(lc_cosmo, lc_k, axis=0)

    # Stratified Latin-hypercube / uniform draws for (log10 M_c, theta_ej) across each lightcone's K draws
    mc_lo, mc_hi = LOG10_MC_BOUNDS
    te_lo, te_hi = THETA_EJ_BOUNDS
    log10_mc = np.empty(n_tot, dtype=np.float64)
    theta_ej = np.empty(n_tot, dtype=np.float64)
    pos = 0
    for lc_i in range(n_lc):
        k_i = int(lc_k[lc_i])
        if k_i > 1:
            # Stratified across K bins in both log10_mc and theta_ej for variance-reduced baryon gradients
            u_mc = (np.arange(k_i) + rng.uniform(0.0, 1.0, size=k_i)) / float(k_i)
            u_te = (rng.permutation(k_i) + rng.uniform(0.0, 1.0, size=k_i)) / float(k_i)
        else:
            u_mc = rng.uniform(0.0, 1.0, size=1)
            u_te = rng.uniform(0.0, 1.0, size=1)
        log10_mc[pos:pos + k_i] = mc_lo + u_mc * (mc_hi - mc_lo)
        theta_ej[pos:pos + k_i] = te_lo + u_te * (te_hi - te_lo)
        pos += k_i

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
    alpha_b2 = np.clip(rng.normal(0.75, 0.50, size=n_tot), -0.50, 2.00)
    alpha_blend_gs = bp_gs.sample_alpha(rng, n_tot)

    thetas = np.column_stack([
        cosmo_rep[:, 0], cosmo_rep[:, 1], log10_mc, theta_ej,
        a_ia, eta_ia, b1_0, b1_1,
        c_m, c_n, c_m2, c_n2,
        dz_src, dz_lens, alpha_b2, alpha_blend_gs,
    ])
    assert thetas.shape == (n_tot, len(PARAM_NAMES))
    return lc_cosmo, lc_split, lc_k, thetas


def run_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)

    bp_gs = _load_balrog_gs_prior()
    sky = load_unions_maps_npz(MAPS_NPZ_PATH)
    assert not any(k in sky.maps for k in ("we1", "we2", "e1", "e2", "g1", "g2")), "BLINDING VIOLATION!"
    mask_src, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, los_vec, area_unions, area_overlap = (
        prepare_unions_mask_and_noise(sky, target_nside=nside)
    )
    fp_buf = fls.buffered_footprint_pixels(nside, fp_lo, buffer_deg=2.0)
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp_lo)
    z_grid, nz_src, _, nz_lens, _ = make_unions_source_and_lens_nz()
    balrog_cal = calibrate_balrog_quadratic_priors_from_18tiles()

    cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])
    lens_shot_std = compute_lens_shot_noise_std(cosmo_fid, nside)
    chi_edges = np.linspace(200.0, 5100.0, n_shells + 1)

    # Exact Wave 14 seed=20261217 sigma_refs_gs & fg_std calibration so 248-D vectors are 100% matched!
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    delta0 = nbody.linear_field(
        jax.random.normal(jax.random.key(args.seed), (n_part, n_part, n_part), dtype=jnp.float32),
        box_mpc, k_lin, pk_lin_fid,
    )
    sh0 = nbody.pm_shells(
        cosmo_fid, delta0, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
        n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
    )
    kap_cal, fg_cal = beyond2pt.nbody_tomographic_convergence(
        cosmo_fid, sh0, chi_edges, z_grid, nz_src,
        a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.35,
        k_bar_hmpc=10.0 ** (-0.45), bar_power=2.0,
        nside=nside, lmax=lmax, nthreads=args.nthreads,
    )
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 999)
    q_c0, u_c0 = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    g1_c0, g2_c0 = QSIGN * q_c0, USIGN * u_c0
    u1_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
    u2_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

    npix = hp.nside2npix(nside)
    fp_j = jnp.asarray(fp_lo, dtype=jnp.int32)
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    ell_idx_cal, _ = hp.Alm.getlm(lmax)
    beams_dog = beyond2pt.starlet_bandpass_beams(lmax, THETA_SCALES)

    ns = np.asarray(bp_gs.noise_scale_bins, dtype=np.float64)[:, None]
    g1_b, g2_b = bp_gs.apply_to_shear(g1_c0[:, fp_lo], g2_c0[:, fp_lo], 1.0)
    sigma_refs_gs = np.zeros((N_SRC_BINS, N_SCALES), dtype=np.float64)
    for b in range(N_SRC_BINS):
        q_m = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * jnp.asarray(g1_b[b] + ns[b] * u1_c[b]))
        u_m = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * jnp.asarray(g2_b[b] + ns[b] * u2_c[b]))
        ke_b = beyond2pt.shear_to_kappa_e(q_m, u_m, nside=nside, lmax=lmax, nthreads=args.nthreads)
        alm_b = sht.map2alm(ke_b * mask_src_j, lmax=lmax, spin=0, nthreads=args.nthreads)
        for s_idx, bm in enumerate(beams_dog):
            sm_m = np.asarray(sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads))
            sigma_refs_gs[b, s_idx] = max(float(np.std(sm_m[int_pix])), 1e-6)

    # Precompute 3D S19TableGrid (4 x 7 x 7 = 196 nodes) ONCE for all training shards!
    t_grid = time.time()
    s19_grid = fls.build_s19_table_grid(
        cosmo_fid,
        omega_m_nodes=np.linspace(0.24, 0.40, 4),
        log10_mc_nodes=np.linspace(LOG10_MC_BOUNDS[0], LOG10_MC_BOUNDS[1], 7),
        theta_ej_nodes=np.linspace(THETA_EJ_BOUNDS[0], THETA_EJ_BOUNDS[1], 7),
        mu_beta=0.21,
        proj_cutoff=150.0,
        n_grid=512,
    )
    print(f"[PREP] Built 3D S19TableGrid {s19_grid.displacement_grid.shape} in {time.time() - t_grid:.1f}s", flush=True)

    # Build deterministic lightcone plan for train/val/test
    lc_cosmo, lc_split, lc_k, thetas_all = _build_lightcone_plan(
        args.n_train_lc, args.k_train, args.n_val_lc, args.k_val, args.n_test_lc, args.k_test,
        balrog_cal=balrog_cal, bp_gs=bp_gs, seed=args.seed,
    )

    shard_dir = Path(args.shard_dir)
    save_kw = dict(
        mask_src=mask_src,
        mask_lens=mask_lens,
        fp_lo=fp_lo,
        fp_buf=fp_buf,
        int_pix=int_pix,
        nbrs=nbrs,
        sig_e1_bin=sig_e1_bin,
        sig_e2_bin=sig_e2_bin,
        los_vec=los_vec,
        z_grid=z_grid,
        nz_src=nz_src,
        nz_lens=nz_lens,
        lens_shot_std=lens_shot_std,
        chi_edges=chi_edges,
        fg_std=np.asarray(fg_std),
        sigma_refs_gs=sigma_refs_gs,
        area_unions=np.asarray(area_unions),
        area_overlap=np.asarray(area_overlap),
        balrog_cal_json=np.asarray(json.dumps(balrog_cal)),
        lc_cosmo=lc_cosmo,
        lc_split=lc_split,
        lc_k=lc_k,
        thetas_all=thetas_all,
    )
    save_kw.update(s19_grid.to_npz_dict())
    _atomic_save_npz(Path(args.tmp_dir), shard_dir / "prep.npz", **save_kw)
    print(
        f"[PREP] Saved prep.npz -> {shard_dir / 'prep.npz'} "
        f"(n_lc={lc_cosmo.shape[0]}, n_mocks={thetas_all.shape[0]}, {time.time()-t0:.1f}s)",
        flush=True,
    )


def run_train_shard(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")
    nside = int(args.nside)
    lmax = 2 * nside
    npix = hp.nside2npix(nside)
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)

    mask_src = prep["mask_src"]
    mask_lens = prep["mask_lens"]
    fp_lo = prep["fp_lo"]
    fp_buf = prep["fp_buf"]
    int_pix = prep["int_pix"]
    nbrs = prep["nbrs"]
    sig_e1_bin = prep["sig_e1_bin"]
    sig_e2_bin = prep["sig_e2_bin"]
    los_vec = prep["los_vec"]
    z_grid = prep["z_grid"]
    nz_src = prep["nz_src"]
    nz_lens = prep["nz_lens"]
    lens_shot_std = prep["lens_shot_std"]
    chi_edges = prep["chi_edges"]
    fg_std = float(prep["fg_std"])
    sigma_refs_gs = prep["sigma_refs_gs"]
    lc_cosmo = prep["lc_cosmo"]
    lc_split = prep["lc_split"]
    lc_k = prep["lc_k"]
    thetas_all = prep["thetas_all"]
    s19_grid = fls.S19TableGrid.from_npz(prep)

    n_lc_tot = int(lc_cosmo.shape[0])
    lc_offsets = np.concatenate([[0], np.cumsum(lc_k)])
    if args.lc_indices:
        lc_indices = [int(x) for x in args.lc_indices.split(",") if x.strip()]
    else:
        tr_all = np.flatnonzero(lc_split == 0)
        va_all = np.flatnonzero(lc_split == 1)
        te_all = np.flatnonzero(lc_split == 2)
        sel_lcs = np.concatenate([
            tr_all[:int(args.max_lc_train)] if int(args.max_lc_train) > 0 else tr_all,
            va_all[:int(args.max_lc_val)] if int(args.max_lc_val) > 0 else va_all,
            te_all[:int(args.max_lc_test)] if int(args.max_lc_test) > 0 else te_all,
        ])
        n_shards = max(int(args.n_shards), 1)
        lc_indices = [int(sel_lcs[idx]) for idx in range(int(args.shard_id), sel_lcs.size, n_shards)]
    if len(lc_indices) == 0:
        print(f"[TRAIN_SHARD {args.shard_id}] Nothing to do.")
        return

    lens_pix = np.flatnonzero(mask_lens > 0.5).astype(np.int64)
    bp_gs = _load_balrog_gs_prior()
    ns_gs = np.asarray(bp_gs.noise_scale_bins, dtype=np.float64)[:, None]
    chrom_2col = sm.MegaCamChromaticPSFResidual.from_mode("tomo_2color")
    los_j = jnp.asarray(los_vec, dtype=jnp.float32)

    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    mask_lens_j = jnp.asarray(mask_lens, dtype=jnp.float64)
    int_pix_j = jnp.asarray(int_pix, dtype=jnp.int32)
    nbrs_j = jnp.asarray(nbrs, dtype=jnp.int32)
    beams_dog = beyond2pt.starlet_bandpass_beams(lmax, THETA_SCALES)
    ell_idx_arr, m_idx_arr = hp.Alm.getlm(lmax)
    m_weight_j = jnp.asarray(np.where(m_idx_arr == 0, 1.0, 2.0), dtype=jnp.float64)
    peak_edges_j = jnp.asarray(PEAK_BIN_EDGES, dtype=jnp.float32)
    l1_edges_j = jnp.asarray(L1_BIN_EDGES, dtype=jnp.float32)
    pdf_edges_j = jnp.asarray(PDF_BIN_EDGES, dtype=jnp.float32)
    k_lin = jnp.geomspace(1e-4, 20.0, 512)

    @jax.jit
    def _run_pm_and_3d_basis(lat, omega_m, sigma_8):
        cosmo = theory.Cosmology(
            omega_m=omega_m, omega_b=0.049, h=0.674, n_s=0.965,
            sigma_8=sigma_8, A_s=None, w0=-1.0, m_nu=0.06,
        )
        pk_lin = theory.linear_matter_power(cosmo, k_lin, 0.0)
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin)
        shells = nbody.pm_shells(
            cosmo, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )
        b0 = _pm_3d_basis_fields(cosmo, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"], los=los_j)
        b1 = _pm_3d_basis_fields(cosmo, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"], los=los_j)
        return shells, b0, b1

    def _draw_indices_for_lc(lc_i: int) -> list[int]:
        k_full = int(lc_k[lc_i])
        sp_i = int(lc_split[lc_i])
        if sp_i == 0 and int(args.max_k_train) > 0:
            k_use = min(k_full, int(args.max_k_train))
        elif sp_i == 1 and int(args.max_k_val) > 0:
            k_use = min(k_full, int(args.max_k_val))
        else:
            k_use = k_full
        if k_use == k_full:
            return list(range(k_full))
        # Evenly spaced across stratified log10_mc order so full baryon prior is covered
        return [int(round(x)) for x in np.linspace(0, k_full - 1, k_use)]

    n_loc_mocks = int(sum(len(_draw_indices_for_lc(i)) for i in lc_indices))

    vecs_2d = np.zeros((n_loc_mocks, DIM_2D_TOTAL), dtype=np.float64)
    vecs_3d = np.zeros((n_loc_mocks, DIM_3D_TOTAL), dtype=np.float64)
    thetas_loc = np.zeros((n_loc_mocks, len(PARAM_NAMES)), dtype=np.float64)
    lc_ids_loc = np.zeros(n_loc_mocks, dtype=np.int64)
    split_ids_loc = np.zeros(n_loc_mocks, dtype=np.int64)

    loc_m = 0
    for lc_i in lc_indices:
        tl = time.time()
        s8_i, om_i = float(lc_cosmo[lc_i, 0]), float(lc_cosmo[lc_i, 1])
        sig8_i = s8_i / math.sqrt(om_i / 0.3)
        cosmo_i = make_cosmo(s8_i, om_i)
        draw_sel = _draw_indices_for_lc(lc_i)
        k_i = len(draw_sel)
        sp_i = int(lc_split[lc_i])

        lat = jax.random.normal(jax.random.key(args.seed + 1_000_000 + lc_i), (n_part, n_part, n_part), dtype=jnp.float32)
        shells_j, basis_0, basis_1 = _run_pm_and_3d_basis(lat, jnp.asarray(om_i, dtype=jnp.float64), jnp.asarray(sig8_i, dtype=jnp.float64))
        shells_dmo = np.asarray(shells_j, dtype=np.float64)

        # Precompute squared shell for quadratic lens bias (shared across K draws)
        sh_sq = shells_j * shells_j
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)

        # Peak-abundance-matched halos in buffered UNIONS footprint (shared across K draws on this lightcone)
        halos = fls.sample_lightcone_halos_from_shells(
            cosmo_i, shells_dmo, chi_edges, nside=nside, fp_buf=fp_buf,
            log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000,
            seed=args.seed + 2_000_000 + lc_i,
        )

        # Interpolate K Schneider19 HaloTables & baryonify ONCE sharing HaloPairs!
        draw_tables = {}
        draw_thetas = []
        base_m = int(lc_offsets[lc_i])
        for k_idx, orig_k in enumerate(draw_sel):
            th = thetas_all[base_m + orig_k]
            draw_thetas.append((orig_k, th))
            draw_tables[f"d{k_idx}"] = s19_grid.interpolate(om_i, float(th[2]), float(th[3]))

        bary_shells_dict = fls.baryonify_lightcone_shells(
            cosmo_i, shells_dmo, halos, draw_tables, nside=nside, epsilon_max=12.0, chunk=1 << 20,
        )
        # Precompute shell windows & effective redshifts once per lightcone for fast linear NLA
        win_i = fls.nbody_shell_windows_from_chi(cosmo_i, chi_edges)
        bg_i = nbody.background(cosmo_i)
        z_eff_i = jnp.asarray(1.0 / bg_i.a_of_chi(jnp.asarray(0.5 * (chi_edges[:-1] + chi_edges[1:]))) - 1.0, dtype=jnp.float64)

        # Evaluate each of the K draws with independent nuisances & independent survey noise
        for k_idx, (orig_k, th) in enumerate(draw_thetas):
            g_m = base_m + orig_k
            a_ia, eta_ia = float(th[4]), float(th[5])
            b1_0, b1_1 = float(th[6]), float(th[7])
            cr_k = beyond2pt.BalrogCrowdingParams(c_m=float(th[8]), c_n=float(th[9]), c_m2=float(th[10]), c_n2=float(th[11]))
            dz_src = th[12:15]
            dz_lens = th[15:17]
            alpha_b2 = float(th[17])
            alpha_blend = float(th[18])

            nz_src_k = shift_nz_bins(z_grid, nz_src, dz_src)
            nz_lens_k = shift_nz_bins(z_grid, nz_lens, dz_lens)

            # 3D P(k) from reusable PM basis fields
            sk0 = jax.random.key(args.seed + 3_000_000 + 2 * g_m)
            sk1 = jax.random.key(args.seed + 3_000_000 + 2 * g_m + 1)
            p3d_0 = _pk3d_from_basis(
                basis_0[0], basis_0[1], basis_0[2], basis_0[3],
                jnp.asarray(b1_0), jnp.asarray(alpha_b2 * LENS_BINS_SPEC[0]["b2_ref"]),
                jnp.asarray(LENS_BINS_SPEC[0]["bs2_ref"]), jnp.asarray(LENS_BINS_SPEC[0]["nbar_3d"]),
                los_j, sk0, box_size=box_mpc,
            )
            p3d_1 = _pk3d_from_basis(
                basis_1[0], basis_1[1], basis_1[2], basis_1[3],
                jnp.asarray(b1_1), jnp.asarray(alpha_b2 * LENS_BINS_SPEC[1]["b2_ref"]),
                jnp.asarray(LENS_BINS_SPEC[1]["bs2_ref"]), jnp.asarray(LENS_BINS_SPEC[1]["nbar_3d"]),
                los_j, sk1, box_size=box_mpc,
            )
            vecs_3d[loc_m] = np.asarray(jnp.concatenate([p3d_0, p3d_1], axis=0), dtype=np.float64)

            # 2D lens galaxy overdensity + shot noise
            dg_lin = beyond2pt.nbody_lens_overdensity(cosmo_i, shells_j, chi_edges, z_grid, nz_lens_k, b1=(b1_0, b1_1))
            dg_q = beyond2pt.nbody_lens_overdensity(
                cosmo_i, sh_nl, chi_edges, z_grid, nz_lens_k,
                b1=(0.5 * alpha_b2 * LENS_BINS_SPEC[0]["b2_ref"], 0.5 * alpha_b2 * LENS_BINS_SPEC[1]["b2_ref"]),
            )
            rng_k = np.random.default_rng(args.seed + 4_000_000 + g_m)
            dg_obs = np.asarray(dg_lin + dg_q, dtype=np.float64).copy()
            for lb in range(N_LENS_BINS):
                noise_l = np.zeros(npix, dtype=np.float64)
                noise_l[lens_pix] = rng_k.normal(0.0, lens_shot_std[lb], lens_pix.size)
                dg_obs[lb] += noise_l

            # 2D lensing convergence from baryonified shells + linear NLA IA on DMO shells (single kappa_to_shear!)
            sh_bary = jnp.asarray(bary_shells_dict[f"d{k_idx}"], dtype=jnp.float64)
            kap_lens, fg_map = beyond2pt.nbody_tomographic_convergence(
                cosmo_i, sh_bary, chi_edges, z_grid, nz_src_k,
                a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads,
            )
            fg_fp = np.asarray(fg_map[fp_lo], dtype=np.float64)
            w_nz_k = alignments.shell_nz_weights(win_i, z_grid, jnp.asarray(nz_src_k))
            c1_k = alignments.nla_amplitude(cosmo_i, z_eff_i, a_ia=a_ia, eta=eta_ia)
            ki_nla = alignments.intrinsic_convergence(jnp.asarray(shells_dmo), c1_k, weights=w_nz_k)
            q_tot, u_tot = kappa_to_shear_maps(kap_lens + ki_nla, nside=nside, lmax=lmax, nthreads=args.nthreads)

            # Independent UNIONS shape noise + Euclid DR1 blend + 2-color chromatic PSF + quadratic Balrog crowding
            u1 = rng_k.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
            u2 = rng_k.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]
            e1_b, e2_b = bp_gs.apply_to_shear(QSIGN * q_tot[:, fp_lo], USIGN * u_tot[:, fp_lo], alpha_blend)
            e1_c, e2_c = chrom_2col.apply_to_shear(e1_b, e2_b)
            e1_j, e2_j = beyond2pt.apply_balrog_crowding(
                jnp.asarray(e1_c), jnp.asarray(e2_c),
                jnp.asarray(ns_gs * u1), jnp.asarray(ns_gs * u2),
                jnp.asarray(fg_fp), cr_k, crowding_std=fg_std,
            )
            vecs_2d[loc_m] = measure_2d_vector_highres(
                np.asarray(e1_j, dtype=np.float64), np.asarray(e2_j, dtype=np.float64),
                dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
                mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
                nbrs_j=nbrs_j, sigma_refs=sigma_refs_gs, beams_dog=beams_dog,
                ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
                peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
                nthreads=args.nthreads,
            )
            thetas_loc[loc_m] = th
            lc_ids_loc[loc_m] = lc_i
            split_ids_loc[loc_m] = sp_i
            loc_m += 1

        print(
            f"[TRAIN_SHARD {args.shard_id}] lc {lc_i} (split={sp_i}, K={k_i}, S8={s8_i:.3f}, Om={om_i:.3f}) "
            f"done in {time.time() - tl:.1f}s ({loc_m}/{n_loc_mocks} mocks)",
            flush=True,
        )
        # Incremental checkpoint after each lightcone so partial progress is always preserved
        out_path = shard_dir / f"{args.shard_prefix}_{int(args.shard_id):03d}.npz"
        _atomic_save_npz(
            Path(args.tmp_dir),
            out_path,
            vecs_2d=vecs_2d[:loc_m],
            vecs_3d=vecs_3d[:loc_m],
            thetas=thetas_loc[:loc_m],
            lc_ids=lc_ids_loc[:loc_m],
            split_ids=split_ids_loc[:loc_m],
        )

    out_path = shard_dir / f"{args.shard_prefix}_{int(args.shard_id):03d}.npz"
    print(f"[TRAIN_SHARD {args.shard_id}] Completed {out_path} ({n_loc_mocks} mocks in {time.time()-t0:.1f}s)", flush=True)


def run_stress_extra_shard(args: argparse.Namespace) -> None:
    """Generate the 4 new/fixed CRN stress modes on the EXACT same 50 seeds as Wave 14."""
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")
    nside = int(args.nside)
    lmax = 2 * nside
    npix = hp.nside2npix(nside)
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)

    mask_src = prep["mask_src"]
    mask_lens = prep["mask_lens"]
    fp_lo = prep["fp_lo"]
    fp_buf = prep["fp_buf"]
    int_pix = prep["int_pix"]
    nbrs = prep["nbrs"]
    sig_e1_bin = prep["sig_e1_bin"]
    sig_e2_bin = prep["sig_e2_bin"]
    z_grid = prep["z_grid"]
    nz_src = prep["nz_src"]
    nz_lens = prep["nz_lens"]
    lens_shot_std = prep["lens_shot_std"]
    chi_edges = prep["chi_edges"]
    fg_std = float(prep["fg_std"])
    sigma_refs_gs = prep["sigma_refs_gs"]
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))

    lens_pix = np.flatnonzero(mask_lens > 0.5).astype(np.int64)
    bp_gs = _load_balrog_gs_prior()
    ns_gs = np.asarray(bp_gs.noise_scale_bins, dtype=np.float64)[:, None]
    chrom_2col = sm.MegaCamChromaticPSFResidual.from_mode("tomo_2color")
    cr_fid = beyond2pt.BalrogCrowdingParams(
        c_m=balrog_cal["empirical_cm"],
        c_n=balrog_cal["empirical_cn"],
        c_m2=balrog_cal["empirical_cm2"],
        c_n2=balrog_cal["empirical_cn2"],
    )

    cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)

    # Precompute 3 tables: fiducial S19 (for combined_baryonify_halo_ia_fixed), alt S19 profile, and native S25 OOF
    t_tab = time.time()
    stress_tables = {
        "baryonify_fiducial": fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_fiducial"], proj_cutoff=150.0, n_grid=1024),
        "baryonify_alt_profile": fls.build_s19_regime_table(cosmo_fid, fls.ALT_BARYONIFY_REGIMES["baryonify_alt_profile"], proj_cutoff=150.0, n_grid=1024),
        "baryonify_s25_oof": fls.build_s25_table(cosmo_fid, proj_cutoff=150.0, n_grid=1024),
    }
    print(f"[STRESS_EXTRA {args.shard_id}] Built 3 stress HaloTables (S19-fid, S19-alt, S25-OOF) in {time.time()-t_tab:.1f}s", flush=True)

    @jax.jit
    def _run_pm_shells(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        return nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )

    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    mask_lens_j = jnp.asarray(mask_lens, dtype=jnp.float64)
    int_pix_j = jnp.asarray(int_pix, dtype=jnp.int32)
    nbrs_j = jnp.asarray(nbrs, dtype=jnp.int32)
    beams_dog = beyond2pt.starlet_bandpass_beams(lmax, THETA_SCALES)
    ell_idx_arr, m_idx_arr = hp.Alm.getlm(lmax)
    m_weight_j = jnp.asarray(np.where(m_idx_arr == 0, 1.0, 2.0), dtype=jnp.float64)
    peak_edges_j = jnp.asarray(PEAK_BIN_EDGES, dtype=jnp.float32)
    l1_edges_j = jnp.asarray(L1_BIN_EDGES, dtype=jnp.float32)
    pdf_edges_j = jnp.asarray(PDF_BIN_EDGES, dtype=jnp.float32)

    i_start = int(args.shard_id) * int(args.stress_per_shard)
    i_end = min(i_start + int(args.stress_per_shard), int(args.n_stress))
    n_loc = max(0, i_end - i_start)
    if n_loc == 0:
        print(f"[STRESS_EXTRA {args.shard_id}] Nothing to do.")
        return

    vecs_2d = {m: np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64) for m in W15_EXTRA_STRESS_MODES}

    def _fin(q_tot, u_tot, u1, u2, fg_fp, dg_obs, alms_g):
        e1_b, e2_b = bp_gs.apply_to_shear(QSIGN * q_tot[:, fp_lo], USIGN * u_tot[:, fp_lo], FIDUCIAL_THETA["alpha_blend"])
        e1_c, e2_c = chrom_2col.apply_to_shear(e1_b, e2_b)
        e1_j, e2_j = beyond2pt.apply_balrog_crowding(
            jnp.asarray(e1_c), jnp.asarray(e2_c),
            jnp.asarray(ns_gs * u1), jnp.asarray(ns_gs * u2),
            jnp.asarray(fg_fp), cr_fid, crowding_std=fg_std,
        )
        return measure_2d_vector_highres(
            np.asarray(e1_j, dtype=np.float64), np.asarray(e2_j, dtype=np.float64),
            dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
            nbrs_j=nbrs_j, sigma_refs=sigma_refs_gs, beams_dog=beams_dog,
            ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
            peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
            alms_g_precomp=alms_g, nthreads=args.nthreads,
        )

    for loc_i, g_idx in enumerate(range(i_start, i_end)):
        tl = time.time()
        # Exact Wave 14 CRN seeds!
        lat = jax.random.normal(jax.random.key(args.seed + 50_000 + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        shells_j = _run_pm_shells(lat)
        shells_dmo = np.asarray(shells_j, dtype=np.float64)

        sh_sq = shells_j * shells_j
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)
        dg_lin = beyond2pt.nbody_lens_overdensity(
            cosmo_fid, shells_j, chi_edges, z_grid, nz_lens, b1=(FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"])
        )
        dg_q = beyond2pt.nbody_lens_overdensity(
            cosmo_fid, sh_nl, chi_edges, z_grid, nz_lens,
            b1=(0.5 * FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[0]["b2_ref"],
                0.5 * FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[1]["b2_ref"]),
        )
        rng = np.random.default_rng(args.seed + 700_000 + g_idx)
        dg_obs = np.asarray(dg_lin + dg_q, dtype=np.float64).copy()
        for lb in range(N_LENS_BINS):
            noise_l = np.zeros(npix, dtype=np.float64)
            noise_l[lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)
            dg_obs[lb] += noise_l
        alms_g = [
            sht.map2alm(jnp.asarray(dg_obs[lb], dtype=jnp.float64) * mask_lens_j, lmax=lmax, spin=0, nthreads=args.nthreads)
            for lb in range(N_LENS_BINS)
        ]
        u1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        u2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

        kap_dmo, fg_dmo = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, shells_j, chi_edges, z_grid, nz_src, a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads
        )
        fg_fp = np.asarray(fg_dmo[fp_lo], dtype=np.float64)
        q_dmo, u_dmo = kappa_to_shear_maps(kap_dmo, nside=nside, lmax=lmax, nthreads=args.nthreads)

        halos = fls.sample_lightcone_halos_from_shells(
            cosmo_fid, shells_dmo, chi_edges, nside=nside, fp_buf=fp_buf,
            log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000,
            seed=args.seed + 800_000 + g_idx,
        )
        bary_shells = fls.baryonify_lightcone_shells(
            cosmo_fid, shells_dmo, halos, stress_tables, nside=nside, epsilon_max=16.0, chunk=1 << 20,
        )

        q_b, u_b = {}, {}
        for b_key in ("baryonify_fiducial", "baryonify_alt_profile", "baryonify_s25_oof"):
            kap_b, _ = beyond2pt.nbody_tomographic_convergence(
                cosmo_fid, jnp.asarray(bary_shells[b_key], dtype=jnp.float64), chi_edges, z_grid, nz_src,
                a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads,
            )
            q_b[b_key], u_b[b_key] = kappa_to_shear_maps(kap_b, nside=nside, lmax=lmax, nthreads=args.nthreads)

        q_nla, u_nla = fls.compute_ia_shear_maps(
            cosmo_fid, shells_dmo, chi_edges, z_grid, nz_src, halos,
            nside=nside, lmax=lmax, fp_pixels=fp_lo, mode="nla",
            a1=FIDUCIAL_THETA["A_IA"], nthreads=args.nthreads,
        )
        # Fixed noise-free correlated central expectation + NFW satellites!
        q_hal, u_hal = fls.compute_ia_shear_maps(
            cosmo_fid, shells_dmo, chi_edges, z_grid, nz_src, halos,
            nside=nside, lmax=lmax, fp_pixels=fp_lo, mode="halo_cen_sat",
            a1=FIDUCIAL_THETA["A_IA"], bias_ta=1.0, a2=-0.75,
            f_red=0.30, f_sat=0.25, a_c_red=1.50, a_s_red=0.040, a_s_blue=0.010,
            nthreads=args.nthreads, seed=args.seed + 900_000 + 10 * g_idx,
        )

        # Sanity-check CRN pairing on g_idx == 0 against Wave 14 archive
        if g_idx == 0 and WAVE14_MOCK_ARCHIVE_PATH.exists():
            w14_ctrl0 = np.load(WAVE14_MOCK_ARCHIVE_PATH)["vecs_2d_dmo_nla_control"][0]
            ctrl0_check = _fin(q_dmo + q_nla, u_dmo + u_nla, u1, u2, fg_fp, dg_obs, alms_g)
            max_rel = float(np.max(np.abs(ctrl0_check - w14_ctrl0) / np.maximum(np.abs(w14_ctrl0), 1e-12)))
            print(f"[STRESS_EXTRA 0] CRN pairing check vs Wave 14 dmo_nla_control[0]: max_rel_diff = {max_rel:.3e}", flush=True)

        vecs_2d["ia_halo_cen_sat_fixed"][loc_i] = _fin(q_dmo + q_hal, u_dmo + u_hal, u1, u2, fg_fp, dg_obs, alms_g)
        vecs_2d["combined_baryonify_halo_ia_fixed"][loc_i] = _fin(
            q_b["baryonify_fiducial"] + q_hal, u_b["baryonify_fiducial"] + u_hal, u1, u2, fg_fp, dg_obs, alms_g
        )
        vecs_2d["baryonify_alt_profile"][loc_i] = _fin(
            q_b["baryonify_alt_profile"] + q_nla, u_b["baryonify_alt_profile"] + u_nla, u1, u2, fg_fp, dg_obs, alms_g
        )
        vecs_2d["baryonify_s25_oof"][loc_i] = _fin(
            q_b["baryonify_s25_oof"] + q_nla, u_b["baryonify_s25_oof"] + u_nla, u1, u2, fg_fp, dg_obs, alms_g
        )
        print(f"[STRESS_EXTRA {args.shard_id}] mock {g_idx} ({loc_i+1}/{n_loc}) done in {time.time()-tl:.1f}s", flush=True)

    out_path = shard_dir / f"stress_extra_shard_{int(args.shard_id):03d}.npz"
    save_kw = {f"vecs_2d_{m}": vecs_2d[m] for m in W15_EXTRA_STRESS_MODES}
    _atomic_save_npz(Path(args.tmp_dir), out_path, **save_kw)
    print(f"[STRESS_EXTRA {args.shard_id}] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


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


def _fit_flow_pair(
    d_tr: np.ndarray,
    d_va: np.ndarray,
    d_te: np.ndarray,
    th_moped_tr: np.ndarray,
    th_target_tr: np.ndarray,
    th_target_va: np.ndarray,
    prior_bounds: tuple[tuple[float, float], ...],
    *,
    n_2d_tot: int,
    include_b2pt: bool,
    seed: int,
    n_ensemble: int = 5,
    n_epochs: int = 450,
) -> dict:
    comp = sm.fit_multiparam_moped_compressor(th_moped_tr, d_tr, degree=2, ridge=1e-3, lw_shrink=0.05)
    d_mean = np.mean(d_tr, axis=0)
    std_ref = np.maximum(np.std(d_tr, axis=0, ddof=1), 1e-12)

    def _fe(d_arr: np.ndarray) -> np.ndarray:
        return _extract_probe_features(
            d_arr, d_mean, comp["b_moped"], std_ref,
            n_kk=42, n_2pt_2d=DIM_2D_2PT, n_2d_tot=n_2d_tot, include_b2pt=include_b2pt,
        )

    x_tr, x_va, x_te = _fe(d_tr), _fe(d_va), _fe(d_te)
    # Right-size spline flow capacity to training set size to prevent overfitting
    h_dims = (32, 32) if d_tr.shape[0] < 600 else (48, 48)
    n_lay = 3 if d_tr.shape[0] < 600 else 4
    n_b = 6 if d_tr.shape[0] < 600 else 8
    wd = 2.5e-4 if d_tr.shape[0] < 600 else 1e-4
    bs = 64 if d_tr.shape[0] < 600 else 128
    flow = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_target_tr, x_va, th_target_va, prior_bounds,
        n_ensemble=n_ensemble, n_layers=n_lay, n_bins=n_b, hidden_dims=h_dims,
        lr=2.5e-3, n_epochs=n_epochs, batch_size=bs, weight_decay=wd, seed=seed,
    )
    return {"flow": flow, "fe": _fe, "x_tr": x_tr, "x_va": x_va, "x_te": x_te}


def _compute_foms_nd(samps: np.ndarray, cols: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-mock det(Cov)^(-1/2) FoM and marginal stds on specified parameter columns."""
    n_m = samps.shape[0]
    d = len(cols)
    foms = np.zeros(n_m, dtype=np.float64)
    sigs = np.zeros((n_m, d), dtype=np.float64)
    for i in range(n_m):
        sub = samps[i][:, list(cols)]
        c = np.cov(sub, rowvar=False)
        if c.ndim == 0:
            c = np.array([[float(c)]])
        sigs[i] = np.sqrt(np.maximum(np.diag(c), 1e-30))
        foms[i] = 1.0 / math.sqrt(max(float(np.linalg.det(c)), 1e-30))
    return foms, sigs


def _summarize_bias(samps: np.ndarray, truth: np.ndarray, names: tuple[str, ...]) -> dict:
    means = np.mean(samps, axis=1)
    stds = np.maximum(np.std(samps, axis=1, ddof=1), 1e-12)
    z = (means - truth) / stds
    out = {}
    for j, nm in enumerate(names):
        out[nm] = {
            "mean_posterior": float(np.mean(means[:, j])),
            "mean_bias": float(np.mean(means[:, j] - truth[:, j])),
            "mean_bias_sigma": float(np.mean(z[:, j])),
            "se_bias_sigma": float(np.std(z[:, j], ddof=1) / math.sqrt(z.shape[0])),
            "median_sigma": float(np.median(stds[:, j])),
        }
    return out


def _summarize_crn_shift(samps_mod: np.ndarray, samps_ref: np.ndarray, names: tuple[str, ...]) -> dict:
    m_mod = np.mean(samps_mod, axis=1)
    m_ref = np.mean(samps_ref, axis=1)
    sd_ref = np.maximum(np.std(samps_ref, axis=1, ddof=1), 1e-12)
    dz = (m_mod - m_ref) / sd_ref
    out = {}
    for j, nm in enumerate(names):
        out[nm] = {
            "crn_shift_mean": float(np.mean(m_mod[:, j] - m_ref[:, j])),
            "crn_shift_sigma": float(np.mean(dz[:, j])),
            "crn_shift_se_sigma": float(np.std(dz[:, j], ddof=1) / math.sqrt(dz.shape[0])),
            "max_abs_shift_sigma": float(np.max(np.abs(dz[:, j]))),
        }
    return out


def _empirical_hpd_coverage_2d(samps: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    n_m = samps.shape[0]
    d2 = np.zeros(n_m, dtype=np.float64)
    for i in range(n_m):
        mu = np.mean(samps[i, :, :2], axis=0)
        cov = np.cov(samps[i, :, :2], rowvar=False) + 1e-12 * np.eye(2)
        diff = truth[i, :2] - mu
        d2[i] = float(diff @ np.linalg.solve(cov, diff))
    return {
        "cov_68": float(np.mean(d2 <= 2.2957489)),
        "cov_95": float(np.mean(d2 <= 6.1800743)),
        "median_mahalanobis_sigma": float(np.sqrt(np.median(d2))),
        "mean_mahalanobis_chi2": float(np.mean(d2)),
    }


def _empirical_hpd_coverage_4d(samps: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    # chi2(df=4) thresholds: 68.27% -> 4.7195, 95.45% -> 9.7156
    n_m = samps.shape[0]
    d2 = np.zeros(n_m, dtype=np.float64)
    for i in range(n_m):
        mu = np.mean(samps[i, :, :4], axis=0)
        cov = np.cov(samps[i, :, :4], rowvar=False) + 1e-12 * np.eye(4)
        diff = truth[i, :4] - mu
        d2[i] = float(diff @ np.linalg.solve(cov, diff))
    return {
        "cov_68": float(np.mean(d2 <= 4.7195)),
        "cov_95": float(np.mean(d2 <= 9.7156)),
        "mean_mahalanobis_chi2": float(np.mean(d2)),
    }


def _make_figures(results: dict, plot_data: dict, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_paths: list[str] = []
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "figure.dpi": 180})

    w14_res = plot_data.get("w14_summary")

    # =========================================================================
    # Figure 1: Wave 14 (2-param filter) vs Wave 15 (field-level baryonify SBI)
    #           Cosmology Bias (Delta S_8 / sigma, Delta Omega_m / sigma) & HPD
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    comp_modes = [
        "baryonify_weak",
        "baryonify_fiducial",
        "baryonify_strong",
        "ia_infusion_tatt",
        "combined_baryonify_infusion_ia",
        "ia_halo_cen_sat_fixed",
        "combined_baryonify_halo_ia_fixed",
        "baryonify_alt_profile",
        "baryonify_s25_oof",
    ]
    short_lbl = {
        "baryonify_weak": "S19 Weak\n(7.6)",
        "baryonify_fiducial": "S19 Fid\n(7.8)",
        "baryonify_strong": "S19 Strong\n(8.0)",
        "ia_infusion_tatt": "Infusion\nTATT",
        "combined_baryonify_infusion_ia": "Comb:\n7.8+TATT",
        "ia_halo_cen_sat_fixed": "Halo IA\n(fixed)",
        "combined_baryonify_halo_ia_fixed": "Comb:\n7.8+Halo",
        "baryonify_alt_profile": "Alt S19\nProfile",
        "baryonify_s25_oof": "S25\nOOF",
    }
    x = np.arange(len(comp_modes))
    w = 0.27

    # Panel A: S_8 absolute bias (Wave 14 2-param b2pt vs Wave 15 2pt-only vs Wave 15 2pt+b2pt)
    ax = axes[0]
    s8_w14 = []
    for m in comp_modes:
        if w14_res and m in w14_res["sbi_stress_results"]:
            s8_w14.append(w14_res["sbi_stress_results"][m]["unified_b2pt_2d"]["crn_shift"]["S_8"]["crn_shift_sigma"])
        else:
            s8_w14.append(np.nan)
    s8_w15_2pt = [results["sbi_stress_results"][m]["2pt_only_2d"]["abs_bias"]["S_8"]["mean_bias_sigma"] for m in comp_modes]
    s8_w15_b2 = [results["sbi_stress_results"][m]["unified_b2pt_2d"]["abs_bias"]["S_8"]["mean_bias_sigma"] for m in comp_modes]

    ax.bar(x - w, np.nan_to_num(s8_w14, nan=0.0), width=w, color="#cccccc", edgecolor="#666666", hatch="//", label="W14 2-param filter (2pt+b2pt)")
    ax.bar(x, s8_w15_2pt, width=w, color="#7570b3", label="W15 Baryonify-SBI (2pt-only)")
    ax.bar(x + w, s8_w15_b2, width=w, color="#1b9e77", label="W15 Baryonify-SBI (2pt+b2pt)")
    ax.axhspan(-0.3, 0.3, color="#1b9e77", alpha=0.14, label="±0.3σ budget")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in comp_modes], fontsize=7.5)
    ax.set_ylabel(r"Cosmology Bias $\Delta S_8 / \sigma(S_8)$")
    ax.set_title(r"A. $S_8$ Bias Closure: W14 Filter vs W15 Field-Level SBI")
    ax.legend(loc="lower left", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Omega_m bias
    ax = axes[1]
    om_w14 = []
    for m in comp_modes:
        if w14_res and m in w14_res["sbi_stress_results"]:
            om_w14.append(w14_res["sbi_stress_results"][m]["unified_b2pt_2d"]["crn_shift"]["Omega_m"]["crn_shift_sigma"])
        else:
            om_w14.append(np.nan)
    om_w15_2pt = [results["sbi_stress_results"][m]["2pt_only_2d"]["abs_bias"]["Omega_m"]["mean_bias_sigma"] for m in comp_modes]
    om_w15_b2 = [results["sbi_stress_results"][m]["unified_b2pt_2d"]["abs_bias"]["Omega_m"]["mean_bias_sigma"] for m in comp_modes]
    ax.bar(x - w, np.nan_to_num(om_w14, nan=0.0), width=w, color="#cccccc", edgecolor="#666666", hatch="//", label="W14 2-param filter")
    ax.bar(x, om_w15_2pt, width=w, color="#7570b3", label="W15 2pt-only")
    ax.bar(x + w, om_w15_b2, width=w, color="#1b9e77", label="W15 2pt+b2pt")
    ax.axhspan(-0.3, 0.3, color="#1b9e77", alpha=0.14)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in comp_modes], fontsize=7.5)
    ax.set_ylabel(r"Cosmology Bias $\Delta \Omega_m / \sigma(\Omega_m)$")
    ax.set_title(r"B. $\Omega_m$ Bias Across Baryonify, Fixed Halo-IA & OOF")
    ax.legend(loc="best", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 95% 2D HPD coverage (W14 vs W15)
    ax = axes[2]
    hpd_w14 = []
    for m in comp_modes:
        if w14_res and m in w14_res["sbi_stress_results"]:
            hpd_w14.append(100.0 * w14_res["sbi_stress_results"][m]["hpd_coverage_2d_unified"]["cov_95"])
        else:
            hpd_w14.append(np.nan)
    hpd_w15_2pt = [100.0 * results["sbi_stress_results"][m]["hpd_coverage_2d_2pt"]["cov_95"] for m in comp_modes]
    hpd_w15_b2 = [100.0 * results["sbi_stress_results"][m]["hpd_coverage_2d_unified"]["cov_95"] for m in comp_modes]
    ax.bar(x - w, np.nan_to_num(hpd_w14, nan=0.0), width=w, color="#cccccc", edgecolor="#666666", hatch="//", label="W14 2-param filter")
    ax.bar(x, hpd_w15_2pt, width=w, color="#7570b3", label="W15 2pt-only")
    ax.bar(x + w, hpd_w15_b2, width=w, color="#1b9e77", label="W15 2pt+b2pt")
    ax.axhline(95.45, color="k", ls="--", lw=1.0, label="Nominal 95.4%")
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in comp_modes], fontsize=7.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Empirical 2D 95% HPD Coverage [%]")
    ax.set_title("C. 2D 95% HPD Coverage Restoration")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "UNIONS nside=1024 Field-Level Baryonify-Trained Flow SBI vs Wave 14 2-Param Filter (Strictly Mock, Euclid DR1-Only)",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p1 = fig_dir / "r3_w15_wave14_vs_wave15_cosmo_bias_and_hpd.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p1))

    # =========================================================================
    # Figure 2: 4D Posterior Degeneracy Breaking (2pt vs 2pt+b2pt) & TARP
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))

    # Panel A: Stacked 2D (S_8, log10 M_c) posterior on BAHAMAS-7.8 fiducial (2pt_only vs 2pt+b2pt)
    ax = axes[0]
    s4_2pt = plot_data["samps_4d_fid_2pt"]  # (n_stress, n_samp, 4)
    s4_b2 = plot_data["samps_4d_fid_b2"]
    # Plot representative single-mock posterior scatter + 1-sigma/2-sigma covariance ellipses (mean across mocks)
    for arr, col, lbl in ((s4_2pt, "#7570b3", "2pt-only (146-D)"), (s4_b2, "#1b9e77", "2pt+b2pt (320-D)")):
        pts = arr[0]
        ax.scatter(pts[::4, 0], pts[::4, 2], s=6, alpha=0.22, color=col, rasterized=True)
        mu = np.mean(np.mean(arr[:, :, [0, 2]], axis=1), axis=0)
        cov = np.mean([np.cov(arr[i][:, [0, 2]], rowvar=False) for i in range(arr.shape[0])], axis=0)
        vals, vecs = np.linalg.eigh(cov)
        ang = np.linspace(0, 2 * math.pi, 180)
        for rad, ls in ((math.sqrt(2.2957), "-"), (math.sqrt(6.1801), "--")):
            ell = (vecs * (rad * np.sqrt(np.maximum(vals, 1e-12)))) @ np.vstack([np.cos(ang), np.sin(ang)])
            ax.plot(mu[0] + ell[0], mu[1] + ell[1], color=col, ls=ls, lw=1.8, label=lbl if ls == "-" else None)
    ax.axvline(FIDUCIAL_THETA["S_8"], color="k", ls=":", lw=1.0)
    ax.axhline(13.8, color="k", ls=":", lw=1.0)
    ax.scatter([FIDUCIAL_THETA["S_8"]], [13.8], color="k", marker="*", s=110, zorder=10, label="BAHAMAS-7.8 Truth")
    ax.set_xlabel(r"$S_8$")
    ax.set_ylabel(r"$\log_{10}(M_c / M_\odot)$")
    ax.set_title(r"A. $(S_8, \log_{10} M_c)$ Degeneracy Breaking (BAHAMAS-7.8)")
    ax.legend(loc="best", frameon=True, fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel B: FoM gain bars (2D, 3D baryon-cosmo, 4D) & marginal sigma ratios
    ax = axes[1]
    fm = results["fom_summary"]
    metrics_lbl = [
        "2D FoM\n(S8, Ωm)",
        "3D FoM\n(S8, Mc, θej)",
        "4D FoM\n(S8, Ωm, Mc, θej)",
        "1/σ(S8)",
        "1/σ(log10 Mc)",
        "1/σ(θej)",
    ]
    ratios = [
        fm["unified_b2pt_2d"]["median_fom_2d"] / max(fm["2pt_only_2d"]["median_fom_2d"], 1e-12),
        fm["unified_b2pt_4d"]["median_fom_3d_s8_bary"] / max(fm["2pt_only_4d"]["median_fom_3d_s8_bary"], 1e-12),
        fm["unified_b2pt_4d"]["median_fom_4d"] / max(fm["2pt_only_4d"]["median_fom_4d"], 1e-12),
        fm["2pt_only_2d"]["median_sigma_s8"] / max(fm["unified_b2pt_2d"]["median_sigma_s8"], 1e-12),
        fm["2pt_only_4d"]["median_sigma_log10_mc"] / max(fm["unified_b2pt_4d"]["median_sigma_log10_mc"], 1e-12),
        fm["2pt_only_4d"]["median_sigma_theta_ej"] / max(fm["unified_b2pt_4d"]["median_sigma_theta_ej"], 1e-12),
    ]
    xm = np.arange(len(metrics_lbl))
    bars = ax.bar(xm, ratios, color=["#1b9e77", "#d95f02", "#e7298a", "#7570b3", "#66a61e", "#e6ab02"], alpha=0.88)
    ax.axhline(1.0, color="k", ls="--", lw=1.0)
    for b_i, val in zip(bars, ratios):
        ax.text(b_i.get_x() + b_i.get_width() / 2.0, val + 0.03, f"{val:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics_lbl, fontsize=7.8)
    ax.set_ylabel("Ratio: (2pt + beyond-2pt) / (2pt-only)")
    ax.set_title("B. Beyond-2pt Precision & FoM Gain Under Physical Baryons")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Held-out independent test TARP coverage curves (2D and 4D, raw & calibrated)
    ax = axes[2]
    alpha_grid = plot_data["tarp_alpha"]
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Ideal")
    for key_p, col, ls, lbl in (
        ("tarp_2d_raw", "#7570b3", ":", f"2D raw (KS p={results['held_out_tarp']['2d_unified_raw']['ks_pvalue']:.2f})"),
        ("tarp_2d_cal", "#1b9e77", "-", f"2D cal τ*={results['held_out_tarp']['2d_unified_cal']['best_temperature']:.2f} (p={results['held_out_tarp']['2d_unified_cal']['ks_pvalue']:.2f})"),
        ("tarp_4d_raw", "#e6ab02", ":", f"4D raw (KS p={results['held_out_tarp']['4d_unified_raw']['ks_pvalue']:.2f})"),
        ("tarp_4d_cal", "#d95f02", "-", f"4D cal τ*={results['held_out_tarp']['4d_unified_cal']['best_temperature']:.2f} (p={results['held_out_tarp']['4d_unified_cal']['ks_pvalue']:.2f})"),
    ):
        ax.plot(alpha_grid, plot_data[key_p], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_xlabel("Nominal Credibility Level α")
    ax.set_ylabel("Empirical Coverage Probability (ECP)")
    ax.set_title(f"C. Held-Out 2D & 4D TARP ({results['suite_config']['n_test_independent']} Indep. Lightcones)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Joint 4D (S8, Ωm, log10 Mc, θej) Degeneracy Breaking & TARP Calibration (Field-Level Baryonify Flow SBI)",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p2 = fig_dir / "r3_w15_4d_degeneracy_breaking_and_tarp.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p2))

    # =========================================================================
    # Figure 3: Physical Feedback Recovery & PreUnblindingOODGuard on OOF Stress
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.3))

    # Panel A: log10 M_c recovery across BAHAMAS-7.6 / 7.8 / 8.0
    ax = axes[0]
    b_modes = ["baryonify_weak", "baryonify_fiducial", "baryonify_strong"]
    true_mc = [BARYON_TRUTHS[m][0] for m in b_modes]
    rec_mc_2pt = [results["sbi_stress_results"][m]["2pt_only_4d"]["abs_bias"]["log10_mc"]["mean_posterior"] for m in b_modes]
    sig_mc_2pt = [results["sbi_stress_results"][m]["2pt_only_4d"]["abs_bias"]["log10_mc"]["median_sigma"] for m in b_modes]
    rec_mc_b2 = [results["sbi_stress_results"][m]["unified_b2pt_4d"]["abs_bias"]["log10_mc"]["mean_posterior"] for m in b_modes]
    sig_mc_b2 = [results["sbi_stress_results"][m]["unified_b2pt_4d"]["abs_bias"]["log10_mc"]["median_sigma"] for m in b_modes]
    ax.plot([12.8, 14.9], [12.8, 14.9], "k--", lw=1.0, label="1:1 Truth")
    ax.errorbar(np.array(true_mc) - 0.04, rec_mc_2pt, yerr=sig_mc_2pt, fmt="s", color="#7570b3", capsize=4, label="2pt-only (146-D)")
    ax.errorbar(np.array(true_mc) + 0.04, rec_mc_b2, yerr=sig_mc_b2, fmt="o", color="#1b9e77", capsize=4, label="2pt+b2pt (320-D)")
    ax.set_xlabel(r"True $\log_{10}(M_c / M_\odot)$")
    ax.set_ylabel(r"Inferred $\log_{10}(M_c / M_\odot)$ (mean ± 1-mock σ)")
    ax.set_title(r"A. Feedback Mass Scale $\log_{10} M_c$ Recovery")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel B: theta_ej recovery across BAHAMAS-7.6 / 7.8 / 8.0
    ax = axes[1]
    true_te = [BARYON_TRUTHS[m][1] for m in b_modes]
    rec_te_2pt = [results["sbi_stress_results"][m]["2pt_only_4d"]["abs_bias"]["theta_ej"]["mean_posterior"] for m in b_modes]
    sig_te_2pt = [results["sbi_stress_results"][m]["2pt_only_4d"]["abs_bias"]["theta_ej"]["median_sigma"] for m in b_modes]
    rec_te_b2 = [results["sbi_stress_results"][m]["unified_b2pt_4d"]["abs_bias"]["theta_ej"]["mean_posterior"] for m in b_modes]
    sig_te_b2 = [results["sbi_stress_results"][m]["unified_b2pt_4d"]["abs_bias"]["theta_ej"]["median_sigma"] for m in b_modes]
    ax.plot([2.2, 6.8], [2.2, 6.8], "k--", lw=1.0, label="1:1 Truth")
    ax.errorbar(np.array(true_te) - 0.08, rec_te_2pt, yerr=sig_te_2pt, fmt="s", color="#7570b3", capsize=4, label="2pt-only (146-D)")
    ax.errorbar(np.array(true_te) + 0.08, rec_te_b2, yerr=sig_te_b2, fmt="o", color="#1b9e77", capsize=4, label="2pt+b2pt (320-D)")
    ax.set_xlabel(r"True Ejection Radius $\theta_{\mathrm{ej}}$")
    ax.set_ylabel(r"Inferred $\theta_{\mathrm{ej}}$ (mean ± 1-mock σ)")
    ax.set_title(r"B. Ejection Radius $\theta_{\mathrm{ej}}$ Recovery")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel C: PreUnblindingOODGuard AUROC on OOF / IA stress regimes (vs BAHAMAS-7.8 CRN baseline)
    ax = axes[2]
    ood_modes = [
        "baryonify_weak",
        "baryonify_strong",
        "baryonify_alt_profile",
        "baryonify_s25_oof",
        "ia_infusion_tatt",
        "combined_baryonify_infusion_ia",
        "ia_halo_cen_sat_fixed",
        "combined_baryonify_halo_ia_fixed",
    ]
    xo = np.arange(len(ood_modes))
    wo = 0.25
    au_pt = [results["ood_guard_vs_fiducial_unified_b2pt"][m]["probe_tension"]["auroc"] for m in ood_modes]
    au_fn = [results["ood_guard_vs_fiducial_unified_b2pt"][m]["flow_nll"]["auroc"] for m in ood_modes]
    au_cb = [results["ood_guard_vs_fiducial_unified_b2pt"][m]["combined_max_z"]["auroc"] for m in ood_modes]
    ax.bar(xo - wo, au_pt, width=wo, color="#7570b3", label="probe_tension")
    ax.bar(xo, au_fn, width=wo, color="#d95f02", label="flow_nll")
    ax.bar(xo + wo, au_cb, width=wo, color="#1b9e77", label="combined_max_z")
    ax.axhline(0.5, color="k", ls=":", lw=0.9)
    ax.set_xticks(xo)
    ax.set_xticklabels([short_lbl[m] for m in ood_modes], fontsize=7.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("CRN AUROC (vs S19-7.8 In-Model Baseline)")
    ax.set_title("C. PreUnblindingOODGuard on Profile Mismatch & IA")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Physical Baryon Feedback Parameter Recovery & Out-of-Prior Profile OOD Detection (Strictly Mock)",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p3 = fig_dir / "r3_w15_feedback_recovery_and_ood_guard.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p3))

    return fig_paths


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")

    # 1. Assemble all train/val/test baryonify shards (deduplicating by lightcone ID)
    train_shards = (
        sorted(shard_dir.glob("train_shard_*.npz"))
        + sorted(shard_dir.glob("extra_train_*.npz"))
        + sorted(shard_dir.glob("valtest_shard_*.npz"))
        + sorted(shard_dir.glob("test_only_*.npz"))
    )
    assert len(train_shards) > 0, f"No train_shard_*.npz found in {shard_dir}"
    v2d_l, v3d_l, th_l, lc_l, sp_l = [], [], [], [], []
    seen_lcs: set[int] = set()
    for sp in train_shards:
        z = np.load(sp)
        lc_arr = np.asarray(z["lc_ids"], dtype=np.int64)
        # Keep only unseen lightcones so no duplicate mocks ever enter
        keep = np.array([int(x) not in seen_lcs for x in lc_arr], dtype=bool)
        if not np.any(keep):
            continue
        seen_lcs.update(int(x) for x in np.unique(lc_arr[keep]))
        v2d_l.append(z["vecs_2d"][keep])
        v3d_l.append(z["vecs_3d"][keep])
        th_l.append(z["thetas"][keep])
        lc_l.append(lc_arr[keep])
        sp_l.append(z["split_ids"][keep])
    vecs_2d_all = np.concatenate(v2d_l, axis=0)
    vecs_3d_all = np.concatenate(v3d_l, axis=0)
    thetas_all = np.concatenate(th_l, axis=0)
    lc_ids_all = np.concatenate(lc_l, axis=0)
    split_ids_all = np.concatenate(sp_l, axis=0)

    # Verify strict lightcone disjointness across train (0), val (1), test (2)
    tr_mask = split_ids_all == 0
    va_mask = split_ids_all == 1
    te_mask = split_ids_all == 2
    assert len(set(lc_ids_all[tr_mask]).intersection(set(lc_ids_all[va_mask]))) == 0, "Train/Val lightcone leak!"
    assert len(set(lc_ids_all[tr_mask]).intersection(set(lc_ids_all[te_mask]))) == 0, "Train/Test lightcone leak!"
    assert len(set(lc_ids_all[va_mask]).intersection(set(lc_ids_all[te_mask]))) == 0, "Val/Test lightcone leak!"
    n_tr, n_va, n_te = int(np.sum(tr_mask)), int(np.sum(va_mask)), int(np.sum(te_mask))
    n_lc_tr = int(np.unique(lc_ids_all[tr_mask]).size)
    n_lc_va = int(np.unique(lc_ids_all[va_mask]).size)
    n_lc_te = int(np.unique(lc_ids_all[te_mask]).size)
    print(f"[ANALYZE] Loaded {vecs_2d_all.shape[0]} baryonify mocks: train={n_tr} ({n_lc_tr} LCs), val={n_va} ({n_lc_va} LCs), test={n_te} ({n_lc_te} indep. LCs)", flush=True)

    # 2. Load 8 reused Wave 14 CRN stress modes + 4 new/fixed Wave 15 CRN stress modes
    # Match exact CRN lightcone indices of completed stress_extra_shard_{id}.npz files!
    extra_shards = sorted(shard_dir.glob("stress_extra_shard_*.npz"))
    assert len(extra_shards) > 0, f"No stress_extra_shard_*.npz found in {shard_dir}"
    stress_idx_list = []
    for sp in extra_shards:
        sid = int(sp.stem.split("_")[-1])
        s0 = sid * int(args.stress_per_shard)
        n_loc_s = int(np.load(sp)[f"vecs_2d_{W15_EXTRA_STRESS_MODES[0]}"].shape[0])
        stress_idx_list.extend(range(s0, s0 + n_loc_s))
    stress_indices = np.asarray(stress_idx_list, dtype=np.int64)
    n_stress = int(stress_indices.size)
    print(f"[ANALYZE] Paired CRN stress suite: {n_stress} lightcones (indices {stress_indices[0]}..{stress_indices[-1]})", flush=True)

    w14_arch = np.load(WAVE14_MOCK_ARCHIVE_PATH)
    stress_3d = np.asarray(w14_arch["vecs_3d"], dtype=np.float64)[stress_indices]
    stress_2d: dict[str, np.ndarray] = {}
    for m in W14_REUSED_STRESS_MODES:
        stress_2d[m] = np.asarray(w14_arch[f"vecs_2d_{m}"], dtype=np.float64)[stress_indices]

    for m in W15_EXTRA_STRESS_MODES:
        stress_2d[m] = np.concatenate([np.load(sp)[f"vecs_2d_{m}"] for sp in extra_shards], axis=0)
        assert stress_2d[m].shape == (n_stress, DIM_2D_TOTAL), f"Shape mismatch for {m}: {stress_2d[m].shape}"

    # Save compact reusable Wave 15 archive
    arch_kw = dict(
        vecs_2d=vecs_2d_all,
        vecs_3d=vecs_3d_all,
        thetas=thetas_all,
        lc_ids=lc_ids_all,
        split_ids=split_ids_all,
        stress_3d=stress_3d,
    )
    for m in W15_EXTRA_STRESS_MODES:
        arch_kw[f"stress_2d_{m}"] = stress_2d[m]
    _atomic_save_npz(Path(args.tmp_dir), WAVE15_ARCHIVE_PATH, **arch_kw)
    print(f"[ANALYZE] Saved reusable archive -> {WAVE15_ARCHIVE_PATH}", flush=True)

    # 3. Assemble 2pt+b2pt (320-D) vs 2pt-only (146-D) data vectors
    d_uni = np.concatenate([vecs_2d_all, vecs_3d_all], axis=1)
    d_2pt = np.concatenate([vecs_2d_all[:, :DIM_2D_2PT], vecs_3d_all], axis=1)

    # MOPED compression over key cosmology + physical baryon + IA + bias + blend directions
    # cols: S_8(0), Omega_m(1), log10_mc(2), theta_ej(3), A_IA(4), b1_0(6), b1_1(7), alpha_b2(17), alpha_blend_gs(18)
    moped_cols = [0, 1, 2, 3, 4, 6, 7, 17, 18]
    th2_tr, th2_va, th2_te = thetas_all[tr_mask, :2], thetas_all[va_mask, :2], thetas_all[te_mask, :2]
    th4_tr, th4_va, th4_te = thetas_all[tr_mask, :4], thetas_all[va_mask, :4], thetas_all[te_mask, :4]

    print("[ANALYZE] Training matched 2D & 4D Field-Level Baryonify Flow SBI ensembles (2pt-only vs 2pt+b2pt)...", flush=True)
    fit_2d_uni = _fit_flow_pair(
        d_uni[tr_mask], d_uni[va_mask], d_uni[te_mask], thetas_all[tr_mask][:, moped_cols],
        th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D, n_2d_tot=DIM_2D_TOTAL, include_b2pt=True, seed=1501,
    )
    fit_2d_2pt = _fit_flow_pair(
        d_2pt[tr_mask], d_2pt[va_mask], d_2pt[te_mask], thetas_all[tr_mask][:, moped_cols],
        th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D, n_2d_tot=DIM_2D_2PT, include_b2pt=False, seed=1502,
    )
    fit_4d_uni = _fit_flow_pair(
        d_uni[tr_mask], d_uni[va_mask], d_uni[te_mask], thetas_all[tr_mask][:, moped_cols],
        th4_tr, th4_va, SBI_PRIOR_BOUNDS_4D, n_2d_tot=DIM_2D_TOTAL, include_b2pt=True, seed=1503,
    )
    fit_4d_2pt = _fit_flow_pair(
        d_2pt[tr_mask], d_2pt[va_mask], d_2pt[te_mask], thetas_all[tr_mask][:, moped_cols],
        th4_tr, th4_va, SBI_PRIOR_BOUNDS_4D, n_2d_tot=DIM_2D_2PT, include_b2pt=False, seed=1504,
    )

    # 4. Validation-only TARP temperature calibration for 2D & 4D (zero test peeking!)
    cal_2d_uni = sm.calibrate_flow_temperature_tarp(
        fit_2d_uni["flow"], fit_2d_uni["x_va"], th2_va,
        temp_grid=(0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20), n_samples=1000, seed=1510,
    )
    cal_2d_2pt = sm.calibrate_flow_temperature_tarp(
        fit_2d_2pt["flow"], fit_2d_2pt["x_va"], th2_va,
        temp_grid=(0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20), n_samples=1000, seed=1511,
    )
    cal_4d_uni = sm.calibrate_flow_temperature_tarp(
        fit_4d_uni["flow"], fit_4d_uni["x_va"], th4_va,
        temp_grid=(0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20), n_samples=1000, seed=1512,
    )
    cal_4d_2pt = sm.calibrate_flow_temperature_tarp(
        fit_4d_2pt["flow"], fit_4d_2pt["x_va"], th4_va,
        temp_grid=(0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20), n_samples=1000, seed=1513,
    )
    tau_2d_uni = float(cal_2d_uni["best_temperature"])
    tau_2d_2pt = float(cal_2d_2pt["best_temperature"])
    tau_4d_uni = float(cal_4d_uni["best_temperature"])
    tau_4d_2pt = float(cal_4d_2pt["best_temperature"])

    # Held-out independent test posteriors & TARP
    s_te_2d_uni_raw = fit_2d_uni["flow"].sample(fit_2d_uni["x_te"], n_samples=1500, seed=1520)
    s_te_2d_uni_cal = fit_2d_uni["flow"].sample(fit_2d_uni["x_te"], n_samples=1500, seed=1520, temperature=tau_2d_uni)
    s_te_2d_2pt_cal = fit_2d_2pt["flow"].sample(fit_2d_2pt["x_te"], n_samples=1500, seed=1521, temperature=tau_2d_2pt)
    s_te_4d_uni_raw = fit_4d_uni["flow"].sample(fit_4d_uni["x_te"], n_samples=1500, seed=1522)
    s_te_4d_uni_cal = fit_4d_uni["flow"].sample(fit_4d_uni["x_te"], n_samples=1500, seed=1522, temperature=tau_4d_uni)
    s_te_4d_2pt_cal = fit_4d_2pt["flow"].sample(fit_4d_2pt["x_te"], n_samples=1500, seed=1523, temperature=tau_4d_2pt)

    tarp_2d_raw = sm.tarp_coverage_test(s_te_2d_uni_raw, th2_te, seed=1525)
    tarp_2d_cal = sm.tarp_coverage_test(s_te_2d_uni_cal, th2_te, seed=1525)
    tarp_2d_2pt_cal = sm.tarp_coverage_test(s_te_2d_2pt_cal, th2_te, seed=1525)
    tarp_4d_raw = sm.tarp_coverage_test(s_te_4d_uni_raw, th4_te, seed=1526)
    tarp_4d_cal = sm.tarp_coverage_test(s_te_4d_uni_cal, th4_te, seed=1526)
    tarp_4d_2pt_cal = sm.tarp_coverage_test(s_te_4d_2pt_cal, th4_te, seed=1526)

    # 5. FoM & Degeneracy Breaking Summary (2D, 3D S8+baryons, 4D)
    fom_2d_u, sig_2d_u = _compute_foms_nd(s_te_2d_uni_cal, (0, 1))
    fom_2d_2, sig_2d_2 = _compute_foms_nd(s_te_2d_2pt_cal, (0, 1))
    fom_4d_u, sig_4d_u = _compute_foms_nd(s_te_4d_uni_cal, (0, 1, 2, 3))
    fom_4d_2, sig_4d_2 = _compute_foms_nd(s_te_4d_2pt_cal, (0, 1, 2, 3))
    fom_3d_u, _ = _compute_foms_nd(s_te_4d_uni_cal, (0, 2, 3))
    fom_3d_2, _ = _compute_foms_nd(s_te_4d_2pt_cal, (0, 2, 3))

    fom_summary = {
        "unified_b2pt_2d": {
            "median_fom_2d": float(np.median(fom_2d_u)),
            "median_sigma_s8": float(np.median(sig_2d_u[:, 0])),
            "median_sigma_om": float(np.median(sig_2d_u[:, 1])),
        },
        "2pt_only_2d": {
            "median_fom_2d": float(np.median(fom_2d_2)),
            "median_sigma_s8": float(np.median(sig_2d_2[:, 0])),
            "median_sigma_om": float(np.median(sig_2d_2[:, 1])),
        },
        "unified_b2pt_4d": {
            "median_fom_4d": float(np.median(fom_4d_u)),
            "median_fom_3d_s8_bary": float(np.median(fom_3d_u)),
            "median_sigma_s8": float(np.median(sig_4d_u[:, 0])),
            "median_sigma_om": float(np.median(sig_4d_u[:, 1])),
            "median_sigma_log10_mc": float(np.median(sig_4d_u[:, 2])),
            "median_sigma_theta_ej": float(np.median(sig_4d_u[:, 3])),
        },
        "2pt_only_4d": {
            "median_fom_4d": float(np.median(fom_4d_2)),
            "median_fom_3d_s8_bary": float(np.median(fom_3d_2)),
            "median_sigma_s8": float(np.median(sig_4d_2[:, 0])),
            "median_sigma_om": float(np.median(sig_4d_2[:, 1])),
            "median_sigma_log10_mc": float(np.median(sig_4d_2[:, 2])),
            "median_sigma_theta_ej": float(np.median(sig_4d_2[:, 3])),
        },
        "gains_b2pt_over_2pt": {
            "fom_2d_ratio": float(np.median(fom_2d_u) / max(np.median(fom_2d_2), 1e-12)),
            "fom_3d_s8_bary_ratio": float(np.median(fom_3d_u) / max(np.median(fom_3d_2), 1e-12)),
            "fom_4d_ratio": float(np.median(fom_4d_u) / max(np.median(fom_4d_2), 1e-12)),
            "sigma_s8_reduction_pct": float(100.0 * (1.0 - np.median(sig_2d_u[:, 0]) / max(np.median(sig_2d_2[:, 0]), 1e-12))),
            "sigma_log10_mc_reduction_pct": float(100.0 * (1.0 - np.median(sig_4d_u[:, 2]) / max(np.median(sig_4d_2[:, 2]), 1e-12))),
            "sigma_theta_ej_reduction_pct": float(100.0 * (1.0 - np.median(sig_4d_u[:, 3]) / max(np.median(sig_4d_2[:, 3]), 1e-12))),
        },
    }

    # 6. Fit PreUnblindingOODGuard on BOTH unified_b2pt and 2pt_only
    print("[ANALYZE] Fitting PreUnblindingOODGuard (unified_b2pt & 2pt_only)...", flush=True)
    s_va_uni = fit_2d_uni["flow"].sample(fit_2d_uni["x_va"], n_samples=400, seed=1530, temperature=tau_2d_uni)
    guard_uni = sm.PreUnblindingOODGuard.fit(
        fit_2d_uni["x_tr"], d_uni[tr_mask], th2_tr,
        fit_2d_uni["x_va"], d_uni[va_mask], s_va_uni,
        probe_slices={"2pt_2d": slice(0, DIM_2D_2PT), "b2pt_2d": slice(DIM_2D_2PT, DIM_2D_TOTAL), "pk_3d": slice(DIM_2D_TOTAL, DIM_2D_TOTAL + DIM_3D_TOTAL)},
        n_ppc_draws=32, flow_layers=4, flow_epochs=250, seed=1531,
    )
    sc_te_uni = guard_uni.evaluate_alarms(fit_2d_uni["x_te"], d_uni[te_mask], s_te_2d_uni_cal, seed=1532)["scores"]

    s_va_2pt = fit_2d_2pt["flow"].sample(fit_2d_2pt["x_va"], n_samples=400, seed=1533, temperature=tau_2d_2pt)
    guard_2pt = sm.PreUnblindingOODGuard.fit(
        fit_2d_2pt["x_tr"], d_2pt[tr_mask], th2_tr,
        fit_2d_2pt["x_va"], d_2pt[va_mask], s_va_2pt,
        probe_slices={"2pt_2d": slice(0, DIM_2D_2PT), "pk_3d": slice(DIM_2D_2PT, DIM_2D_2PT + DIM_3D_TOTAL)},
        n_ppc_draws=32, flow_layers=4, flow_epochs=250, seed=1534,
    )
    sc_te_2pt = guard_2pt.evaluate_alarms(fit_2d_2pt["x_te"], d_2pt[te_mask], s_te_2d_2pt_cal, seed=1535)["scores"]

    # 7. Evaluate all 12 paired CRN stress modes
    print("[ANALYZE] Evaluating all 12 paired CRN field-level stress modes...", flush=True)
    truth_2d = np.tile(np.array([FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"]]), (n_stress, 1))
    samps_all = {k: {} for k in ("unified_b2pt_2d", "2pt_only_2d", "unified_b2pt_4d", "2pt_only_4d")}
    ood_vs_te_u, ood_vs_te_2, sc_all_u, sc_all_2, obs_res = {}, {}, {}, {}, {}

    for m in ALL_STRESS_MODES:
        dm_uni = np.concatenate([stress_2d[m], stress_3d], axis=1)
        dm_2pt = np.concatenate([stress_2d[m][:, :DIM_2D_2PT], stress_3d], axis=1)

        xm_u2 = fit_2d_uni["fe"](dm_uni)
        xm_2p2 = fit_2d_2pt["fe"](dm_2pt)
        xm_u4 = fit_4d_uni["fe"](dm_uni)
        xm_2p4 = fit_4d_2pt["fe"](dm_2pt)

        samps_all["unified_b2pt_2d"][m] = fit_2d_uni["flow"].sample(xm_u2, n_samples=1500, seed=1540, temperature=tau_2d_uni)
        samps_all["2pt_only_2d"][m] = fit_2d_2pt["flow"].sample(xm_2p2, n_samples=1500, seed=1541, temperature=tau_2d_2pt)
        samps_all["unified_b2pt_4d"][m] = fit_4d_uni["flow"].sample(xm_u4, n_samples=1500, seed=1542, temperature=tau_4d_uni)
        samps_all["2pt_only_4d"][m] = fit_4d_2pt["flow"].sample(xm_2p4, n_samples=1500, seed=1543, temperature=tau_4d_2pt)

        sc_all_u[m] = guard_uni.evaluate_alarms(xm_u2, dm_uni, samps_all["unified_b2pt_2d"][m], seed=1550)["scores"]
        ood_vs_te_u[m] = {
            ch: sm.compute_roc_metrics(sc_te_uni[ch], sc_all_u[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }
        sc_all_2[m] = guard_2pt.evaluate_alarms(xm_2p2, dm_2pt, samps_all["2pt_only_2d"][m], seed=1551)["scores"]
        ood_vs_te_2[m] = {
            ch: sm.compute_roc_metrics(sc_te_2pt[ch], sc_all_2[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }
        if m != "dmo_nla_control":
            obs_res[m] = fls.summarize_observable_residuals(stress_2d[m], stress_2d["dmo_nla_control"])

    # CRN-matched OOD AUROC against in-model BAHAMAS-7.8 fiducial baseline
    ood_vs_fid_u, ood_vs_fid_2 = {}, {}
    for m in ALL_STRESS_MODES:
        ood_vs_fid_u[m] = {
            ch: sm.compute_roc_metrics(sc_all_u["baryonify_fiducial"][ch], sc_all_u[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }
        ood_vs_fid_2[m] = {
            ch: sm.compute_roc_metrics(sc_all_2["baryonify_fiducial"][ch], sc_all_2[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }

    sbi_stress_results = {}
    for m in ALL_STRESS_MODES:
        sbi_stress_results[m] = {}
        mc_true, te_true = BARYON_TRUTHS.get(m, (FIDUCIAL_THETA["log10_mc"], FIDUCIAL_THETA["theta_ej"]))
        truth_4d_m = np.tile(np.array([FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], mc_true, te_true]), (n_stress, 1))
        for k_model in ("unified_b2pt_2d", "2pt_only_2d"):
            sbi_stress_results[m][k_model] = {
                "abs_bias": _summarize_bias(samps_all[k_model][m], truth_2d, ("S_8", "Omega_m")),
                "crn_shift_vs_fid": _summarize_crn_shift(
                    samps_all[k_model][m], samps_all[k_model]["baryonify_fiducial"], ("S_8", "Omega_m")
                ),
                "crn_shift_vs_dmo": _summarize_crn_shift(
                    samps_all[k_model][m], samps_all[k_model]["dmo_nla_control"], ("S_8", "Omega_m")
                ),
            }
        for k_model in ("unified_b2pt_4d", "2pt_only_4d"):
            sbi_stress_results[m][k_model] = {
                "abs_bias": _summarize_bias(samps_all[k_model][m], truth_4d_m, ("S_8", "Omega_m", "log10_mc", "theta_ej")),
                "crn_shift_vs_fid": _summarize_crn_shift(
                    samps_all[k_model][m], samps_all[k_model]["baryonify_fiducial"], ("S_8", "Omega_m", "log10_mc", "theta_ej")
                ),
            }
        sbi_stress_results[m]["hpd_coverage_2d_unified"] = _empirical_hpd_coverage_2d(samps_all["unified_b2pt_2d"][m], truth_2d)
        sbi_stress_results[m]["hpd_coverage_2d_2pt"] = _empirical_hpd_coverage_2d(samps_all["2pt_only_2d"][m], truth_2d)
        if m in BARYON_TRUTHS:
            sbi_stress_results[m]["hpd_coverage_4d_unified"] = _empirical_hpd_coverage_4d(samps_all["unified_b2pt_4d"][m], truth_4d_m)
            sbi_stress_results[m]["hpd_coverage_4d_2pt"] = _empirical_hpd_coverage_4d(samps_all["2pt_only_4d"][m], truth_4d_m)

    def _tarp_dict(td: dict, tau: float | None = None) -> dict:
        out = {
            "ecp_68": float(td["ecp_68"]),
            "ecp_95": float(td["ecp_95"]),
            "iae": float(td["integrated_abs_error"]),
            "ks_pvalue": float(td["ks_pvalue"]),
        }
        if tau is not None:
            out["best_temperature"] = float(tau)
        return out

    results = {
        "suite_config": {
            "nside": int(args.nside),
            "n_part": int(args.n_part),
            "box_mpc": float(args.box_mpc),
            "n_shells": int(args.n_shells),
            "n_train_mocks": n_tr,
            "n_val_mocks": n_va,
            "n_test_independent": n_te,
            "n_lightcones_train_val_test": [n_lc_tr, n_lc_va, n_lc_te],
            "n_stress": n_stress,
            "strictly_mock": True,
            "euclid_dr1_only": True,
            "baryon_prior_log10_mc": list(LOG10_MC_BOUNDS),
            "baryon_prior_theta_ej": list(THETA_EJ_BOUNDS),
            "halo_method": "peak_abundance_matched_sheth_tormen_hmf_log10M_13.5_15.3",
            "s19_table_grid_shape": list(prep["s19grid_displacement_grid"].shape),
        },
        "fom_summary": fom_summary,
        "held_out_tarp": {
            "2d_unified_raw": _tarp_dict(tarp_2d_raw),
            "2d_unified_cal": _tarp_dict(tarp_2d_cal, tau_2d_uni),
            "2d_2pt_cal": _tarp_dict(tarp_2d_2pt_cal, tau_2d_2pt),
            "4d_unified_raw": _tarp_dict(tarp_4d_raw),
            "4d_unified_cal": _tarp_dict(tarp_4d_cal, tau_4d_uni),
            "4d_2pt_cal": _tarp_dict(tarp_4d_2pt_cal, tau_4d_2pt),
        },
        "observable_residuals": obs_res,
        "sbi_stress_results": sbi_stress_results,
        "ood_guard_vs_test_unified_b2pt": ood_vs_te_u,
        "ood_guard_vs_test_2pt_only": ood_vs_te_2,
        "ood_guard_vs_fiducial_unified_b2pt": ood_vs_fid_u,
        "ood_guard_vs_fiducial_2pt_only": ood_vs_fid_2,
        "analyze_runtime_s": float(time.time() - t0),
    }

    w14_summary = None
    if WAVE14_SUMMARY_JSON_PATH.exists():
        with open(WAVE14_SUMMARY_JSON_PATH) as f:
            w14_summary = json.load(f)

    plot_data = {
        "w14_summary": w14_summary,
        "samps_4d_fid_2pt": samps_all["2pt_only_4d"]["baryonify_fiducial"],
        "samps_4d_fid_b2": samps_all["unified_b2pt_4d"]["baryonify_fiducial"],
        "tarp_alpha": np.asarray(tarp_2d_raw["credibility_levels"], dtype=np.float64),
        "tarp_2d_raw": np.asarray(tarp_2d_raw["ecp_mean"], dtype=np.float64),
        "tarp_2d_cal": np.asarray(tarp_2d_cal["ecp_mean"], dtype=np.float64),
        "tarp_4d_raw": np.asarray(tarp_4d_raw["ecp_mean"], dtype=np.float64),
        "tarp_4d_cal": np.asarray(tarp_4d_cal["ecp_mean"], dtype=np.float64),
    }
    fig_paths = _make_figures(results, plot_data, Path(args.fig_dir))
    results["figure_paths"] = fig_paths

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ANALYZE] Wrote summary JSON -> {out_json} and {len(fig_paths)} figures in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("prep", "train_shard", "stress_extra_shard", "analyze"), required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=8)
    p.add_argument("--shard-prefix", type=str, default="train_shard")
    p.add_argument("--lc-indices", type=str, default="")
    p.add_argument("--max-k-train", type=int, default=10)
    p.add_argument("--max-k-val", type=int, default=6)
    p.add_argument("--max-lc-train", type=int, default=40)
    p.add_argument("--max-lc-val", type=int, default=8)
    p.add_argument("--max-lc-test", type=int, default=48)
    p.add_argument("--n-train-lc", type=int, default=80)
    p.add_argument("--k-train", type=int, default=10)
    p.add_argument("--n-val-lc", type=int, default=25)
    p.add_argument("--k-val", type=int, default=6)
    p.add_argument("--n-test-lc", type=int, default=100)
    p.add_argument("--k-test", type=int, default=1)
    p.add_argument("--stress-per-shard", type=int, default=10)
    p.add_argument("--n-stress", type=int, default=50)
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=900.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--nthreads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument(
        "--out-json",
        type=str,
        default="/project/6001537/cmurray/holiday_watershed/data/r3_w15_field_level_baryonify_trained_sbi_summary.json",
    )
    p.add_argument("--fig-dir", type=str, default="/project/6001537/cmurray/holiday_watershed/figures")
    args = p.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode == "train_shard":
        run_train_shard(args)
    elif args.mode == "stress_extra_shard":
        run_stress_extra_shard(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()
