#!/usr/bin/env python3
"""River 3 Wave 16: GPU-Scaled PGD + Field-Level Schneider19 Baryonify + Empirical DR1xDESI Halo-IA
nside=1024 UNIONS genshear Beyond-2pt Flow SBI Mirror on narcissus d9ad857.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections
and River 1 Wave 9 / Curiosity Delta Burst 23 strictly Euclid DR1-only calibration
summaries; zero real UNIONS galaxy shear and zero Euclid Q1 data are ever read,
computed, or plotted).

Capabilities united on H100 GPUs (`gpubase_bygpu_b1` via `~/bin/sbatch-fair`):
  1. Native upstream PGD sub-grid matter (`narcissus` `12c1411` `ArrayLike` PGD parameters
     in `nbody.pm_shells(..., pgd=...)`), marginalized over its calibrated Takahashi/emulator
     uncertainty envelope (`alpha_scale in [0.65, 1.35]`, `mu in [-0.40, 0.00]`) and tested
     directly via `pgd_off_vs_on` CRN stress modes.
  2. Physical field-level `narcissus.fields.baryonify` via reusable 3D `S19TableGrid`
     (`log10 M_c in [12.2, 15.2]`, `theta_ej in [1.6, 7.6]`, `epsilon_max = 16.0` uniformly
     across training and stress mocks) with `return_jax=True` keeping baryonified shells
     resident on GPU.
  3. Curiosity Delta Burst 23 empirical Euclid DR1 x DESI DR1 halo-IA prior
     (`|a_s,eff| <= 0.0030`, `f_red=0.25`, `f_sat=0.25`) marginalized alongside 2-halo NLA
     `(A_IA, eta_IA)` via exact linear unit-amplitude satellite IA maps.
  4. Scaled `~1,440-1,600`-mock training + 80 independent test lightcones closing finite-sample
     epistemic width (`<= 1.06x`), 2D/4D TARP (`KS p > 0.05`), exact 2D/4D FoM gain, and
     40-lightcone 12-mode paired CRN stress closure + `flow_nll` OOD detection.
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
    field_level_stress as fls,
    sbi_mirror as sm,
)
from narcissus.cosmology import theory
from narcissus.fields import alignments, baryonify as bfy, lensing, nbody, sht
from narcissus.survey.surveys.unions_sky import load_unions_maps_npz

# --- Strictly Blinded Paths (mask + shape-noise variance + synthetic Balrog + DR1 summaries ONLY) ---
MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
R1_W9_BALROG_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w9_coshear_real_sky_balrog_summary.json"
)
BURST23_IA_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/delta_burst23_dr1_desi_satellite_ia_summary.json"
)
WAVE15_SUMMARY_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w15_field_level_baryonify_trained_sbi_summary.json"
)
WAVE16_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w16_gpu_pgd_baryonify_halo_ia_sbi.npz"
)
PILOT_BENCHMARK_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w16_gpu_pilot_benchmark.json"
)

# --- Survey & Observable Configuration (Exact nside=1024 UNIONS Geometry) ---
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

PGD_PRIOR = fls.PgdPrior()
HALO_IA_PRIOR = fls.EmpiricalDR1DESIHaloIAPrior()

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
    "pgd_alpha_scale": 1.00,
    "pgd_mu": float(PGD_PRIOR.mu_fid),
    "a_s_eff": 0.0030,  # Burst 23 empirical 95% upper bound for conservative stress check
}

LENS_BINS_SPEC = [
    {"name": "desi_bgs_lowz", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2_ref": 0.60, "bs2_ref": -0.20, "nbar_3d": 4.0e-4},
    {"name": "desi_lrg_midz", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.85, "b2_ref": 0.85, "bs2_ref": -0.35, "nbar_3d": 3.0e-4},
]

# Parameter columns (22 total):
# 0:S_8, 1:Omega_m, 2:log10_mc, 3:theta_ej, 4:A_IA, 5:eta_IA, 6:b1_0, 7:b1_1,
# 8:c_m, 9:c_n, 10:c_m2, 11:c_n2, 12..14:dz_src_0..2, 15..16:dz_lens_0..1,
# 17:alpha_b2, 18:alpha_blend_gs, 19:pgd_alpha_scale, 20:pgd_mu, 21:a_s_eff
PARAM_NAMES = (
    "S_8", "Omega_m", "log10_mc", "theta_ej",
    "A_IA", "eta_IA", "b1_0", "b1_1",
    "c_m", "c_n", "c_m2", "c_n2",
    "dz_src_0", "dz_src_1", "dz_src_2",
    "dz_lens_0", "dz_lens_1",
    "alpha_b2", "alpha_blend_gs",
    "pgd_alpha_scale", "pgd_mu", "a_s_eff",
)

STRESS_MODES = (
    "dmo_nla_pgd_on",
    "pgd_off_dmo_nla",
    "pgd_off_baryonify_fiducial",
    "baryonify_weak",
    "baryonify_fiducial",
    "baryonify_strong",
    "baryonify_s25_native",
    "baryonify_alt_profile",
    "baryonify_extreme_ood",
    "ia_halo_dr1_desi_empirical",
    "ia_infusion_tatt",
    "combined_pgd_baryonify_ia",
)

STRESS_LABELS = {
    "dmo_nla_pgd_on": "DMO + PGD ON + NLA",
    "pgd_off_dmo_nla": "PGD OFF + DMO + NLA",
    "pgd_off_baryonify_fiducial": "PGD OFF + S19-7.8 (neglecting PGD)",
    "baryonify_weak": "PGD ON + S19 Weak (BAHAMAS-7.6)",
    "baryonify_fiducial": "PGD ON + S19 Fiducial (BAHAMAS-7.8)",
    "baryonify_strong": "PGD ON + S19 Strong (BAHAMAS-8.0)",
    "baryonify_s25_native": "PGD ON + Native S25 (model='s25')",
    "baryonify_alt_profile": "PGD ON + Alt S19 (steep β, flat γ/δ)",
    "baryonify_extreme_ood": "PGD ON + Extreme OOD S19 (M_c=15.8, θ=10)",
    "ia_halo_dr1_desi_empirical": "PGD ON + S19-7.8 + DR1×DESI Halo IA (a_s=0.003)",
    "ia_infusion_tatt": "PGD ON + S19-7.8 + Infusion TATT",
    "combined_pgd_baryonify_ia": "Comb: PGD + S19-7.8 + TATT + DR1×DESI Halo IA",
}

BARYON_TRUTHS = {
    "baryonify_weak": (13.2, 3.0),
    "baryonify_fiducial": (13.8, 4.2),
    "baryonify_strong": (14.5, 6.0),
    "pgd_off_baryonify_fiducial": (13.8, 4.2),
    "baryonify_alt_profile": (13.8, 4.2),
    "ia_halo_dr1_desi_empirical": (13.8, 4.2),
    "ia_infusion_tatt": (13.8, 4.2),
    "combined_pgd_baryonify_ia": (13.8, 4.2),
}


def make_cosmo(s8: float, om: float, h: float = 0.674, ns: float = 0.965, w0: float = -1.0, mnu: float = 0.06) -> theory.Cosmology:
    sig8 = float(s8) / math.sqrt(float(om) / 0.3)
    return theory.Cosmology(
        omega_m=float(om), omega_b=0.049, h=float(h), n_s=float(ns),
        sigma_8=sig8, A_s=None, w0=float(w0), m_nu=float(mnu),
    )


def make_unions_source_and_lens_nz() -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray, list[float]]:
    z = np.linspace(0.01, 2.20, 440, dtype=np.float64)
    z0 = 0.36
    nz_tot = (z / z0) ** 2 * np.exp(-((z / z0) ** 1.35))
    nz_tot /= np.trapezoid(nz_tot, z)
    src_edges = [0.15, 0.45, 0.72, 1.30]
    nz_src = []
    for zlo, zhi in zip(src_edges[:-1], src_edges[1:]):
        sig = 0.045 * (1.0 + 0.5 * (zlo + zhi))
        w = 0.5 * (erf((z - zlo) / (math.sqrt(2.0) * sig)) - erf((z - zhi) / (math.sqrt(2.0) * sig)))
        p = np.maximum(nz_tot * w, 0.0)
        p /= np.trapezoid(p, z)
        nz_src.append(p)
    nz_src_arr = np.stack(nz_src, axis=0)
    z_mean_src = [float(np.trapezoid(z * p, z)) for p in nz_src_arr]

    nz_lens = []
    for spec in LENS_BINS_SPEC:
        zlo, zhi = spec["z_lo"], spec["z_hi"]
        sig = 0.015 * (1.0 + 0.5 * (zlo + zhi))
        w = 0.5 * (erf((z - zlo) / (math.sqrt(2.0) * sig)) - erf((z - zhi) / (math.sqrt(2.0) * sig)))
        p = np.maximum((z**1.5) * w, 0.0)
        p /= np.trapezoid(p, z)
        nz_lens.append(p)
    nz_lens_arr = np.stack(nz_lens, axis=0)
    z_mean_lens = [float(np.trapezoid(z * p, z)) for p in nz_lens_arr]
    return z, nz_src_arr, z_mean_src, nz_lens_arr, z_mean_lens


def shift_nz_bins(z_grid: np.ndarray, nz_bins: np.ndarray, dz_vec: np.ndarray) -> np.ndarray:
    out = np.empty_like(nz_bins)
    for b in range(nz_bins.shape[0]):
        p = np.interp(z_grid - float(dz_vec[b]), z_grid, nz_bins[b], left=0.0, right=0.0)
        area = float(np.trapezoid(p, z_grid))
        out[b] = p / area if area > 1e-12 else nz_bins[b]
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


def prepare_unions_mask_and_noise(sky, *, target_nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    nside_hi = int(sky.nside)
    npix_lo = hp.nside2npix(int(target_nside))
    fp_hi = np.asarray(sky.footprint_mask, dtype=np.float64)
    w_hi = np.nan_to_num(np.asarray(sky.maps["weight_sum"], dtype=np.float64), nan=0.0)
    sig1_hi = np.nan_to_num(np.asarray(sky.maps["sigma_e1_pix"], dtype=np.float64), nan=0.0)
    sig2_hi = np.nan_to_num(np.asarray(sky.maps["sigma_e2_pix"], dtype=np.float64), nan=0.0)
    w2e1_hi = (sig1_hi * w_hi) ** 2
    w2e2_hi = (sig2_hi * w_hi) ** 2

    if nside_hi != target_nside:
        ratio = (nside_hi // target_nside) ** 2
        fp_lo_f = hp.ud_grade(fp_hi, target_nside, order_in="RING", order_out="RING")
        w_lo = hp.ud_grade(w_hi, target_nside, order_in="RING", order_out="RING") * ratio
        w2e1_lo = hp.ud_grade(w2e1_hi, target_nside, order_in="RING", order_out="RING") * ratio
        w2e2_lo = hp.ud_grade(w2e2_hi, target_nside, order_in="RING", order_out="RING") * ratio
    else:
        fp_lo_f, w_lo, w2e1_lo, w2e2_lo = fp_hi, w_hi, w2e1_hi, w2e2_hi

    mask_src = (fp_lo_f > 0.5) & (w_lo > 0.0)
    fp_lo = np.flatnonzero(mask_src).astype(np.int64)
    sig_e1_tot = np.sqrt(np.maximum(w2e1_lo[fp_lo], 0.0)) / np.maximum(w_lo[fp_lo], 1e-12)
    sig_e2_tot = np.sqrt(np.maximum(w2e2_lo[fp_lo], 0.0)) / np.maximum(w_lo[fp_lo], 1e-12)
    sig_e1_bin = sig_e1_tot * math.sqrt(float(N_SRC_BINS))
    sig_e2_bin = sig_e2_tot * math.sqrt(float(N_SRC_BINS))

    theta_fp, phi_fp = hp.pix2ang(int(target_nside), fp_lo)
    ra_fp = np.degrees(phi_fp)
    dec_fp = 90.0 - np.degrees(theta_fp)
    dec_cut = float(np.quantile(dec_fp, DESI_OVERLAP_FRAC))
    mask_lens = np.zeros(npix_lo, dtype=np.float64)
    mask_lens[fp_lo[dec_fp <= dec_cut]] = 1.0

    # Mean line-of-sight unit vector of footprint for 3D RSD
    vec_fp = np.column_stack([
        np.sin(theta_fp) * np.cos(phi_fp),
        np.sin(theta_fp) * np.sin(phi_fp),
        np.cos(theta_fp),
    ])
    los = np.mean(vec_fp, axis=0)
    los /= max(float(np.linalg.norm(los)), 1e-12)

    pix_deg2 = hp.nside2pixarea(int(target_nside), degrees=True)
    area_unions = float(fp_lo.size) * pix_deg2
    area_overlap = float(np.sum(mask_lens > 0.5)) * pix_deg2
    return (
        mask_src.astype(np.float64), mask_lens, fp_lo,
        sig_e1_bin, sig_e2_bin, los.astype(np.float64), area_unions, area_overlap,
    )


def compute_lens_shot_noise_std(cosmo: theory.Cosmology, nside: int) -> np.ndarray:
    pix_sr = hp.nside2pixarea(int(nside), degrees=False)
    stds = []
    for spec in LENS_BINS_SPEC:
        chi_lo = float(theory.comoving_distance(cosmo, jnp.asarray(spec["z_lo"])))
        chi_hi = float(theory.comoving_distance(cosmo, jnp.asarray(spec["z_hi"])))
        vol_pix = (1.0 / 3.0) * (chi_hi**3 - chi_lo**3) * pix_sr
        n_pix = max(float(spec["nbar_3d"]) * vol_pix, 1.0)
        stds.append(1.0 / math.sqrt(n_pix))
    return np.asarray(stds, dtype=np.float64)


def kappa_to_shear_maps(
    kappa_bins: jax.Array, *, nside: int, lmax: int, nthreads: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    cpu_dev = jax.devices("cpu")[0]
    kb_np = np.asarray(kappa_bins, dtype=np.float64)
    npix = hp.nside2npix(int(nside))
    q_list, u_list = [], []
    with jax.default_device(cpu_dev):
        w_pix = jnp.full(npix, 4.0 * math.pi / float(npix), dtype=jnp.float64)
        for b in range(kb_np.shape[0]):
            qu = lensing.kappa_to_shear(
                jnp.asarray(kb_np[b], dtype=jnp.float64), nside=int(nside), lmax=int(lmax),
                niter=0, weights=w_pix, nthreads=int(nthreads),
            )
            q_list.append(np.asarray(qu[0], dtype=np.float64))
            u_list.append(np.asarray(qu[1], dtype=np.float64))
    return np.stack(q_list, axis=0), np.stack(u_list, axis=0)


@jax.jit
def _born_conv_jit(
    omega_m: jax.Array,
    sigma_8: jax.Array,
    shells: jax.Array,
    chi_edges: jax.Array,
    z_grid: jax.Array,
    nz_src: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    cosmo = theory.Cosmology(
        omega_m=omega_m, omega_b=0.049, h=0.674, n_s=0.965,
        sigma_8=sigma_8, A_s=None, w0=-1.0, m_nu=0.06,
    )
    return beyond2pt.nbody_tomographic_convergence(
        cosmo, shells, chi_edges, z_grid, nz_src, a_ia=0.0, a_bar=0.0,
    )


@jax.jit
def _lens_od_jit(
    omega_m: jax.Array,
    sigma_8: jax.Array,
    shells: jax.Array,
    chi_edges: jax.Array,
    z_grid: jax.Array,
    nz_lens: jax.Array,
    b0: jax.Array,
    b1: jax.Array,
) -> jax.Array:
    cosmo = theory.Cosmology(
        omega_m=omega_m, omega_b=0.049, h=0.674, n_s=0.965,
        sigma_8=sigma_8, A_s=None, w0=-1.0, m_nu=0.06,
    )
    return beyond2pt.nbody_lens_overdensity(
        cosmo, shells, chi_edges, z_grid, nz_lens, b1=(b0, b1),
    )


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
    """Compute exact 248-D nside=1024 2D summary vector (2pt + peaks + wavelet L1 + PDF + scattering)."""
    import ducc0

    gpu_dev = jax.devices()[0]
    nside_i = int(nside)
    lmax_i = int(lmax)
    npix = hp.nside2npix(nside_i)
    fp_cpu = np.asarray(fp, dtype=np.int64)
    int_pix_np = np.asarray(int_pix_j, dtype=np.int64)
    mask_src_np = np.asarray(mask_src_j, dtype=np.float64)
    mask_lens_np = np.asarray(mask_lens_j, dtype=np.float64)
    beams_dog_np = [np.asarray(bm, dtype=np.float64) for bm in beams_dog]
    ell_idx_j = jnp.asarray(ell_idx_arr, dtype=jnp.int32)
    ell_arr = jnp.arange(lmax_i + 1, dtype=jnp.float64)
    f_sky_src = jnp.maximum(jnp.mean(mask_src_j), 1e-6)
    f_sky_gg = jnp.maximum(jnp.mean(mask_lens_j * mask_lens_j), 1e-6)
    f_sky_gk = jnp.maximum(jnp.mean(mask_lens_j * mask_src_j), 1e-6)

    # Precompute ducc0 HEALPix geometry once for all SHTs in this call
    hpx_base = ducc0.healpix.Healpix_Base(nside_i, "RING")
    sht_info = hpx_base.sht_info()
    pix_w = 4.0 * math.pi / float(npix)
    ell_ks_np = np.arange(lmax_i + 1, dtype=np.float64)
    ks_fac_np = np.where(
        ell_ks_np >= 2.0,
        np.sqrt(np.maximum((ell_ks_np + 2.0) * (ell_ks_np - 1.0), 0.0) / np.maximum(ell_ks_np * (ell_ks_np + 1.0), 1.0)),
        0.0,
    )
    ks_fac_alm = ks_fac_np[ell_idx_arr]
    beams_alm = [bm[ell_idx_arr] for bm in beams_dog_np]

    def _ducc_map2alm_s0(m_1d: np.ndarray) -> np.ndarray:
        return ducc0.sht.adjoint_synthesis(
            map=(m_1d * pix_w)[None, :], lmax=lmax_i, spin=0, nthreads=int(nthreads), **sht_info
        )[0]

    def _ducc_alm2map_s0(a_1d: np.ndarray) -> np.ndarray:
        return ducc0.sht.synthesis(
            alm=a_1d[None, :], lmax=lmax_i, spin=0, nthreads=int(nthreads), **sht_info
        )[0]

    def _ducc_qu2eb(q_1d: np.ndarray, u_1d: np.ndarray) -> np.ndarray:
        # Match narcissus.fields.sht spin-2 convention: Q, -U (or check sign — sht.py passes [q, u])
        return ducc0.sht.adjoint_synthesis(
            map=np.stack([q_1d * pix_w, u_1d * pix_w], axis=0),
            lmax=lmax_i, spin=2, nthreads=int(nthreads), **sht_info
        )

    alms_k = []
    sm_maps_np: list[list[np.ndarray]] = []
    eps_all_np: list[float] = []
    pk_all, l1_all, mom_all, pdf_hi_all, s1_all, s2_all = [], [], [], [], [], []

    for b in range(N_SRC_BINS):
        q_np = np.zeros(npix, dtype=np.float64)
        u_np = np.zeros(npix, dtype=np.float64)
        q_np[fp_cpu] = QSIGN * np.asarray(e1_fp[b], dtype=np.float64)
        u_np[fp_cpu] = USIGN * np.asarray(e2_fp[b], dtype=np.float64)
        alm_eb = _ducc_qu2eb(q_np, u_np)
        ke_b = _ducc_alm2map_s0(alm_eb[0] * ks_fac_alm)
        mk_np = ke_b * mask_src_np
        alm_b_np = _ducc_map2alm_s0(mk_np)
        eps_b = 1e-3 * math.sqrt(float(np.var(mk_np[int_pix_np])) + 1e-24)
        eps_all_np.append(eps_b)

        sm_b_np = [_ducc_alm2map_s0(alm_b_np * bm_a) for bm_a in beams_alm]
        sm_maps_np.append(sm_b_np)

        # Scattering S1, S2: compute smooth |w| only on footprint pixels (9x less work!)
        s1_b = np.empty(N_SCALES, dtype=np.float64)
        s2_list = []
        mod_fp = []
        for s_idx in range(N_SCALES):
            w_fp = sm_b_np[s_idx][fp_cpu]
            m_fp = np.sqrt(w_fp * w_fp + eps_b * eps_b)
            mod_fp.append(m_fp)
            w_int = sm_b_np[s_idx][int_pix_np]
            s1_b[s_idx] = float(np.mean(np.sqrt(w_int * w_int + eps_b * eps_b)))
        for j1 in range(N_SCALES - 1):
            w_int = sm_b_np[j1][int_pix_np]
            mu1 = float(np.mean(np.sqrt(w_int * w_int + eps_b * eps_b)))
            centered = np.zeros(npix, dtype=np.float64)
            centered[fp_cpu] = (mod_fp[j1] - mu1) * mask_src_np[fp_cpu]
            alm1 = _ducc_map2alm_s0(centered)
            for j2 in range(j1 + 1, N_SCALES):
                w12 = _ducc_alm2map_s0(alm1 * beams_alm[j2])[int_pix_np]
                s2_list.append(float(np.mean(np.sqrt(w12 * w12 + eps_b * eps_b))))
        s1_all.append(s1_b)
        s2_all.append(np.asarray(s2_list, dtype=np.float64))

        alms_k.append(jax.device_put(alm_b_np, gpu_dev))
        pk_b, l1_b, mom_b, pdf_b = [], [], [], []
        for s_idx in range(N_SCALES):
            sm_map_j = jax.device_put(sm_b_np[s_idx].astype(np.float32), gpu_dev)
            sig_r = jnp.asarray(sigma_refs[b, s_idx], dtype=jnp.float32)
            pk_i, l1_i, mom_i, pdf_i = _pixel_b2pt_jit(
                sm_map_j, int_pix_j, nbrs_j, sig_r,
                peak_edges_j, l1_edges_j, pdf_edges_j,
            )
            pk_b.append(np.asarray(pk_i, dtype=np.float64))
            l1_b.append(np.asarray(l1_i, dtype=np.float64))
            mom_b.append(np.asarray(mom_i, dtype=np.float64))
            pdf_b.append(np.asarray(pdf_i, dtype=np.float64))

        pk_all.append(np.stack(pk_b, axis=0))
        l1_all.append(np.stack(l1_b, axis=0))
        mom_all.append(np.stack(mom_b, axis=0))
        pdf_hi_all.append(np.stack(pdf_b, axis=0))

    edges_kk = [int(e) for e in ELL_EDGES_KK]
    cl_kk_list = []
    for i in range(N_SRC_BINS):
        for j in range(i, N_SRC_BINS):
            cp = (jnp.real(alms_k[i]) * jnp.real(alms_k[j]) + jnp.imag(alms_k[i]) * jnp.imag(alms_k[j])) * m_weight_j
            cl_sum = jnp.zeros(lmax_i + 1, dtype=jnp.float64).at[ell_idx_j].add(cp)
            cl_ij = cl_sum / ((2.0 * ell_arr + 1.0) * f_sky_src)
            cl_kk_list.append(jnp.stack([jnp.mean(cl_ij[lo:hi]) for lo, hi in zip(edges_kk[:-1], edges_kk[1:])]))
    v_kk = np.asarray(jnp.stack(cl_kk_list, axis=0), dtype=np.float64).ravel()

    if alms_g_precomp is not None:
        alms_g = [jax.device_put(np.asarray(a), gpu_dev) for a in alms_g_precomp]
    else:
        alms_g = [
            jax.device_put(_ducc_map2alm_s0(np.asarray(dg_obs[i], dtype=np.float64) * mask_lens_np), gpu_dev)
            for i in range(N_LENS_BINS)
        ]

    edges_gg = [int(e) for e in ELL_EDGES_GG]
    edges_gk = [int(e) for e in ELL_EDGES_GK]
    gg_list, gk_list = [], []
    for i in range(N_LENS_BINS):
        pgg = (jnp.real(alms_g[i]) ** 2 + jnp.imag(alms_g[i]) ** 2) * m_weight_j
        cl_s = jnp.zeros(lmax_i + 1, dtype=jnp.float64).at[ell_idx_j].add(pgg)
        cl_i = cl_s / ((2.0 * ell_arr + 1.0) * f_sky_gg)
        gg_list.append(jnp.stack([jnp.mean(cl_i[lo:hi]) for lo, hi in zip(edges_gg[:-1], edges_gg[1:])]))
        for a in range(N_SRC_BINS):
            pgk = (jnp.real(alms_g[i]) * jnp.real(alms_k[a]) + jnp.imag(alms_g[i]) * jnp.imag(alms_k[a])) * m_weight_j
            cl_s = jnp.zeros(lmax_i + 1, dtype=jnp.float64).at[ell_idx_j].add(pgk)
            cl_ia = cl_s / ((2.0 * ell_arr + 1.0) * f_sky_gk)
            gk_list.append(jnp.stack([jnp.mean(cl_ia[lo:hi]) for lo, hi in zip(edges_gk[:-1], edges_gk[1:])]))
    v_gg = np.asarray(jnp.stack(gg_list, axis=0), dtype=np.float64).ravel()
    v_gk = np.asarray(jnp.stack(gk_list, axis=0), dtype=np.float64).ravel()

    cm_list, cs_list = [], []
    for i in range(N_SRC_BINS):
        for j in range(i + 1, N_SRC_BINS):
            cm_s, cs_s = [], []
            for s_idx in range(N_SCALES):
                xi = sm_maps_np[i][s_idx][int_pix_np]
                xj = sm_maps_np[j][s_idx][int_pix_np]
                zi = (xi - float(np.mean(xi))) / float(sigma_refs[i, s_idx])
                zj = (xj - float(np.mean(xj))) / float(sigma_refs[j, s_idx])
                cm_s.append(0.5 * (float(np.mean(zi * zi * zj)) + float(np.mean(zi * zj * zj))))
                ai = np.sqrt(xi * xi + eps_all_np[i] ** 2)
                aj = np.sqrt(xj * xj + eps_all_np[j] ** 2)
                cs_s.append(float(np.mean(ai * aj)))
            cm_list.append(np.asarray(cm_s, dtype=np.float64))
            cs_list.append(np.asarray(cs_s, dtype=np.float64))

    v_pk = np.stack(pk_all, axis=0).ravel()
    v_l1 = np.stack(l1_all, axis=0).ravel()
    v_pdf = np.concatenate([
        np.stack(mom_all, axis=0).ravel(),
        np.stack(pdf_hi_all, axis=0).ravel(),
    ])
    v_st = np.concatenate([
        np.stack(s1_all, axis=0).ravel(),
        np.stack(s2_all, axis=0).ravel(),
    ])
    v_cross = np.concatenate([
        np.stack(cm_list, axis=0).ravel(),
        np.stack(cs_list, axis=0).ravel(),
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
    n = delta.shape[0]
    d_z = theory.linear_growth(cosmo, jnp.asarray(z_eff), normalized=True)
    f_z = theory.growth_rate(cosmo, jnp.asarray(z_eff))
    d_lin = (delta * d_z).astype(jnp.float32)

    dk = jnp.fft.rfftn(d_lin)
    kx = jnp.fft.fftfreq(n, d=box_size / n) * (2.0 * math.pi)
    kz = jnp.fft.rfftfreq(n, d=box_size / n) * (2.0 * math.pi)
    k2 = kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2
    k2_safe = jnp.where(k2 > 0, k2, 1.0)
    k_los = kx[:, None, None] * los[0] + kx[None, :, None] * los[1] + kz[None, None, :] * los[2]
    mu2 = jnp.where(k2 > 0, (k_los**2) / k2_safe, 0.0)

    # Tidal shear squared s^2
    ks = (kx[:, None, None], kx[None, :, None], kz[None, None, :])
    s2_real = jnp.zeros_like(d_lin)
    for i in range(3):
        for j in range(3):
            kron = 1.0 / 3.0 if i == j else 0.0
            kij = jnp.where(k2 > 0, ks[i] * ks[j] / k2_safe - kron, 0.0)
            s_ij = jnp.fft.irfftn(dk * kij, s=(n, n, n))
            s2_real = s2_real + s_ij * s_ij
    s2_real = s2_real - jnp.mean(s2_real)

    d2_real = d_lin * d_lin - jnp.mean(d_lin * d_lin)
    dk_rsd = dk * (f_z * mu2)
    return dk, jnp.fft.rfftn(d2_real), jnp.fft.rfftn(s2_real), dk_rsd


@jax.jit
def _pk3d_from_basis(
    dk: jax.Array,
    dk2: jax.Array,
    dks2: jax.Array,
    dk_rsd: jax.Array,
    b1: jax.Array,
    b2: jax.Array,
    bs2: jax.Array,
    nbar: jax.Array,
    los: jax.Array,
    key: jax.Array,
    *,
    box_size: float = 900.0,
) -> jax.Array:
    n = dk.shape[0]
    dg_k = b1 * dk + 0.5 * b2 * dk2 + 0.5 * bs2 * dks2 + dk_rsd
    kx = jnp.fft.fftfreq(n, d=box_size / n) * (2.0 * math.pi)
    kz = jnp.fft.rfftfreq(n, d=box_size / n) * (2.0 * math.pi)
    k2 = kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2
    kmag = jnp.sqrt(k2)
    k_los = kx[:, None, None] * los[0] + kx[None, :, None] * los[1] + kz[None, None, :] * los[2]
    mu2 = jnp.where(k2 > 0, (k_los**2) / jnp.where(k2 > 0, k2, 1.0), 0.0)
    l2 = 0.5 * (3.0 * mu2 - 1.0)

    vol = box_size**3
    cell_norm = vol / float(n**6)
    shot = 1.0 / jnp.maximum(nbar, 1e-8)
    pk_raw = (jnp.real(dg_k) ** 2 + jnp.imag(dg_k) ** 2) * cell_norm

    edges = jnp.asarray(K_EDGES_3D, dtype=jnp.float32)
    p0_list, p2_list = [], []
    # Add realistic Gaussian mode-count shot noise variance
    noise_u = jax.random.normal(key, (2, N_K_3D), dtype=jnp.float32)
    for idx in range(N_K_3D):
        m = (kmag >= edges[idx]) & (kmag < edges[idx + 1])
        w = jnp.where(m, 1.0, 0.0)
        cnt = jnp.maximum(jnp.sum(w), 1.0)
        p0_m = jnp.sum(pk_raw * w) / cnt
        p2_m = 5.0 * jnp.sum(pk_raw * l2 * w) / cnt
        sig_p0 = jnp.sqrt(2.0 / cnt) * (p0_m + shot)
        sig_p2 = jnp.sqrt(10.0 / cnt) * (p0_m + shot)
        p0_list.append(p0_m + sig_p0 * noise_u[0, idx])
        p2_list.append(p2_m + sig_p2 * noise_u[1, idx])
    return jnp.concatenate([jnp.stack(p0_list), jnp.stack(p2_list)], axis=0)


def _load_balrog_gs_prior() -> sm.EuclidDR1BlendPrior:
    return sm.EuclidDR1BlendPrior.from_balrog_summary(R1_W9_BALROG_JSON_PATH, estimator="gs_0.4_smooth")


def _atomic_save_npz(tmp_dir: Path, final_path: Path, **arrays) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{final_path.stem}_{time.time_ns()}.npz"
    np.savez(tmp_path, **arrays)
    shutil.move(str(tmp_path), str(final_path))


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic Sobol cosmology + PGD + baryonify + empirical halo-IA plan."""
    n_lc = int(n_train_lc + n_val_lc + n_test_lc)
    sampler = qmc.Sobol(d=4, scramble=True, seed=int(seed) + 101)
    u = sampler.random(n_lc)
    s8_lo, s8_hi = SBI_PRIOR_BOUNDS_2D[0]
    om_lo, om_hi = SBI_PRIOR_BOUNDS_2D[1]
    pa_lo, pa_hi = PGD_PRIOR.alpha_scale_bounds
    pm_lo, pm_hi = PGD_PRIOR.mu_bounds

    lc_cosmo = np.column_stack([
        s8_lo + u[:, 0] * (s8_hi - s8_lo),
        om_lo + u[:, 1] * (om_hi - om_lo),
    ])
    lc_pgd = np.column_stack([
        pa_lo + u[:, 2] * (pa_hi - pa_lo),
        pm_lo + u[:, 3] * (pm_hi - pm_lo),
    ])

    rng = np.random.default_rng(int(seed) + 202)
    perm = rng.permutation(n_lc)
    lc_cosmo = lc_cosmo[perm]
    lc_pgd = lc_pgd[perm]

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
    pgd_rep = np.repeat(lc_pgd, lc_k, axis=0)

    mc_lo, mc_hi = LOG10_MC_BOUNDS
    te_lo, te_hi = THETA_EJ_BOUNDS
    log10_mc = np.empty(n_tot, dtype=np.float64)
    theta_ej = np.empty(n_tot, dtype=np.float64)
    pos = 0
    for lc_i in range(n_lc):
        k_i = int(lc_k[lc_i])
        if k_i > 1:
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
    # Burst 23 empirical DR1xDESI 1-halo UNIONS-mix satellite IA prior: |a_s,eff| <= 0.0030
    as_lo, as_hi = HALO_IA_PRIOR.a_s_eff_bounds
    a_s_eff = rng.uniform(as_lo, as_hi, size=n_tot)

    thetas = np.column_stack([
        cosmo_rep[:, 0], cosmo_rep[:, 1], log10_mc, theta_ej,
        a_ia, eta_ia, b1_0, b1_1,
        c_m, c_n, c_m2, c_n2,
        dz_src, dz_lens, alpha_b2, alpha_blend_gs,
        pgd_rep[:, 0], pgd_rep[:, 1], a_s_eff,
    ])
    assert thetas.shape == (n_tot, len(PARAM_NAMES))
    return lc_cosmo, lc_pgd, lc_split, lc_k, thetas


def run_pilot(args: argparse.Namespace) -> None:
    """5-minute H100 GPU benchmark + exact CPU-GPU parity check (< 1e-4 relative summary parity)."""
    t0 = time.time()
    backend = jax.default_backend()
    devs = [str(d) for d in jax.devices()]
    print(f"[PILOT] JAX {jax.__version__} backend={backend} devices={devs}", flush=True)

    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)
    chi_edges = np.linspace(200.0, 5100.0, n_shells + 1)

    prep_path = Path(args.shard_dir) / "prep.npz"
    if prep_path.exists():
        prep = np.load(prep_path)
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
        chi_edges = prep["chi_edges"]
        cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])
        print(f"[PILOT] Loaded precomputed geometry from {prep_path} in {time.time()-t0:.1f}s", flush=True)
    else:
        sky = load_unions_maps_npz(MAPS_NPZ_PATH)
        assert not any(k in sky.maps for k in ("we1", "we2", "e1", "e2", "g1", "g2")), "BLINDING VIOLATION!"
        mask_src, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, los_vec, _, _ = prepare_unions_mask_and_noise(
            sky, target_nside=nside
        )
        fp_buf = fls.buffered_footprint_pixels(nside, fp_lo, buffer_deg=2.0)
        int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp_lo)
        z_grid, nz_src, _, nz_lens, _ = make_unions_source_and_lens_nz()
        cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])

    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    pgd_fid = PGD_PRIOR.make_pgd(1.0, PGD_PRIOR.mu_fid, as_jax=True)

    # 1. Benchmark PM + PGD on GPU (compile + steady-state)
    @jax.jit
    def _pm_pgd_gpu(lat, pgd):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin)
        return nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4, pgd=pgd,
        )

    lat_np = np.asarray(jax.random.normal(jax.random.key(args.seed + 77), (n_part, n_part, n_part), dtype=jnp.float32))
    t_c0 = time.time()
    print("[PILOT] Starting pm_pgd_gpu compile...", flush=True)
    sh_gpu = _pm_pgd_gpu(jnp.asarray(lat_np), pgd_fid).block_until_ready()
    t_pm_compile = time.time() - t_c0
    print(f"[PILOT] pm_pgd_gpu compile={t_pm_compile:.2f}s", flush=True)

    t_c1 = time.time()
    sh_gpu2 = _pm_pgd_gpu(jnp.asarray(lat_np), pgd_fid).block_until_ready()
    t_pm_steady = time.time() - t_c1
    print(f"[PILOT] pm_pgd_gpu steady={t_pm_steady:.2f}s", flush=True)
    sh_gpu_np = np.asarray(sh_gpu2, dtype=np.float64)

    # 2. Benchmark halos + S19 table + K=10 baryonify (return_jax=True) + unit satellite IA
    t_h0 = time.time()
    halos = fls.sample_lightcone_halos_from_shells(
        cosmo_fid, sh_gpu_np, chi_edges, nside=nside, fp_buf=fp_buf,
        log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000, seed=args.seed + 88,
    )
    t_halos = time.time() - t_h0
    print(f"[PILOT] halos={t_halos:.2f}s (total halos={sum(h.mass.size for h in halos)})", flush=True)

    t_tab0 = time.time()
    tab_fid = fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_fiducial"], proj_cutoff=150.0, n_grid=512)
    tab_wk = fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_weak"], proj_cutoff=150.0, n_grid=512)
    tab_st = fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_strong"], proj_cutoff=150.0, n_grid=512)
    t_tab = time.time() - t_tab0
    print(f"[PILOT] 3 S19 tables={t_tab:.2f}s", flush=True)

    t_bfy0 = time.time()
    draw_tabs = {f"d{k}": (tab_fid if k % 3 == 0 else (tab_wk if k % 3 == 1 else tab_st)) for k in range(10)}
    bary_gpu = fls.baryonify_lightcone_shells(
        cosmo_fid, sh_gpu2, halos, draw_tabs, nside=nside, epsilon_max=12.0, chunk=1 << 20, return_jax=True
    )
    bary_gpu["d0"].block_until_ready()
    t_bfy_k10 = time.time() - t_bfy0
    print(f"[PILOT] baryonify_k10_gpu={t_bfy_k10:.2f}s", flush=True)

    t_ia0 = time.time()
    g1_sat_u, g2_sat_u = fls.compute_unit_satellite_ia_maps(
        cosmo_fid, chi_edges, z_grid, nz_src, halos, nside=nside, fp_pixels=fp_lo, f_sat=HALO_IA_PRIOR.f_sat, seed=args.seed + 99
    )
    t_sat_ia = time.time() - t_ia0
    print(f"[PILOT] unit_sat_ia={t_sat_ia:.2f}s", flush=True)

    # 3. Benchmark summary vector extraction (lensing + SHT + GPU pixel b2pt)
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
    sigma_refs_dummy = np.full((N_SRC_BINS, N_SCALES), 0.015, dtype=np.float64)

    chi_edges_j = jnp.asarray(chi_edges, dtype=jnp.float64)
    z_grid_j = jnp.asarray(z_grid, dtype=jnp.float64)
    nz_src_j = jnp.asarray(nz_src, dtype=jnp.float64)
    nz_lens_j = jnp.asarray(nz_lens, dtype=jnp.float64)
    om_fid_j = jnp.asarray(cosmo_fid.omega_m, dtype=jnp.float64)
    s8_fid_j = jnp.asarray(cosmo_fid.sigma_8, dtype=jnp.float64)

    def _summary_from_shells(sh_bary_j, sh_dmo_j, dg_obs_np, u1_np, u2_np):
        kap_l, _ = _born_conv_jit(om_fid_j, s8_fid_j, sh_bary_j, chi_edges_j, z_grid_j, nz_src_j)
        q_l, u_l = kappa_to_shear_maps(kap_l, nside=nside, lmax=lmax, nthreads=args.nthreads)
        e1_fp = QSIGN * (q_l[:, fp_lo] + 0.0030 * g1_sat_u[:, fp_lo]) + u1_np
        e2_fp = USIGN * (u_l[:, fp_lo] + 0.0030 * g2_sat_u[:, fp_lo]) + u2_np
        return measure_2d_vector_highres(
            e1_fp, e2_fp, dg_obs_np, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
            nbrs_j=nbrs_j, sigma_refs=sigma_refs_dummy, beams_dog=beams_dog,
            ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
            peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
            nthreads=args.nthreads,
        )

    rng_p = np.random.default_rng(args.seed + 123)
    dg_obs_p = np.asarray(
        _lens_od_jit(om_fid_j, s8_fid_j, sh_gpu2, chi_edges_j, z_grid_j, nz_lens_j, jnp.asarray(1.35), jnp.asarray(1.85)),
        dtype=np.float64,
    )
    u1_p = rng_p.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
    u2_p = rng_p.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

    t_s0 = time.time()
    vec_gpu = _summary_from_shells(bary_gpu["d0"], sh_gpu2, dg_obs_p, u1_p, u2_p)
    t_sum_first = time.time() - t_s0
    print(f"[PILOT] summary_first={t_sum_first:.2f}s", flush=True)

    t_s1 = time.time()
    vec_gpu_2 = _summary_from_shells(bary_gpu["d1"], sh_gpu2, dg_obs_p, u1_p, u2_p)
    t_sum_steady = time.time() - t_s1
    print(f"[PILOT] summary_steady={t_sum_steady:.2f}s", flush=True)

    # 4. Exact CPU-GPU parity check on identical seed (nside=1024 pm_shells + PGD + baryonify + summary)
    cpu_dev = jax.devices("cpu")[0]
    t_cpu0 = time.time()
    print("[PILOT] Starting CPU parity check...", flush=True)
    with jax.default_device(cpu_dev):
        k_lin_c = jnp.geomspace(1e-4, 20.0, 512)
        pk_lin_c = theory.linear_matter_power(cosmo_fid, k_lin_c, 0.0)
        pgd_c = PGD_PRIOR.make_pgd(1.0, PGD_PRIOR.mu_fid, as_jax=True)
        delta_c = nbody.linear_field(jnp.asarray(lat_np), box_mpc, k_lin_c, pk_lin_c)
        sh_cpu = nbody.pm_shells(
            cosmo_fid, delta_c, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4, pgd=pgd_c,
        ).block_until_ready()
        sh_cpu_np = np.asarray(sh_cpu, dtype=np.float64)
        tab_fid_c = fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_fiducial"], proj_cutoff=150.0, n_grid=512)
        bary_cpu = fls.baryonify_lightcone_shells(
            cosmo_fid, sh_cpu_np, halos, {"d0": tab_fid_c}, nside=nside, epsilon_max=12.0, chunk=1 << 20, return_jax=False
        )
        kap_c, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, jnp.asarray(bary_cpu["d0"], dtype=jnp.float64), chi_edges, z_grid, nz_src,
            a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads
        )
        q_c, u_c = kappa_to_shear_maps(kap_c, nside=nside, lmax=lmax, nthreads=args.nthreads)
        e1_c = QSIGN * (q_c[:, fp_lo] + 0.0030 * g1_sat_u[:, fp_lo]) + u1_p
        e2_c = USIGN * (u_c[:, fp_lo] + 0.0030 * g2_sat_u[:, fp_lo]) + u2_p
        vec_cpu = measure_2d_vector_highres(
            e1_c, e2_c, dg_obs_p, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=jnp.asarray(mask_src, dtype=jnp.float64),
            mask_lens_j=jnp.asarray(mask_lens, dtype=jnp.float64),
            int_pix_j=jnp.asarray(int_pix, dtype=jnp.int32),
            nbrs_j=jnp.asarray(nbrs, dtype=jnp.int32),
            sigma_refs=sigma_refs_dummy,
            beams_dog=[jnp.asarray(np.asarray(b)) for b in beams_dog],
            ell_idx_arr=ell_idx_arr,
            m_weight_j=jnp.asarray(np.where(m_idx_arr == 0, 1.0, 2.0), dtype=jnp.float64),
            peak_edges_j=jnp.asarray(PEAK_BIN_EDGES, dtype=jnp.float32),
            l1_edges_j=jnp.asarray(L1_BIN_EDGES, dtype=jnp.float32),
            pdf_edges_j=jnp.asarray(PDF_BIN_EDGES, dtype=jnp.float32),
            nthreads=args.nthreads,
        )
    t_cpu_total = time.time() - t_cpu0

    sh_max_abs = float(np.max(np.abs(sh_gpu_np - sh_cpu_np)))
    sh_rms_rel = float(np.linalg.norm(sh_gpu_np - sh_cpu_np) / max(np.linalg.norm(sh_cpu_np), 1e-12))
    bary_gpu_np = np.asarray(bary_gpu["d0"], dtype=np.float64)
    bary_rms_rel = float(np.linalg.norm(bary_gpu_np - bary_cpu["d0"]) / max(np.linalg.norm(bary_cpu["d0"]), 1e-12))
    denom = np.maximum(np.abs(vec_cpu), 1e-10)
    vec_rel_diff = np.abs(vec_gpu - vec_cpu) / denom
    max_rel_summary = float(np.max(vec_rel_diff))
    med_rel_summary = float(np.median(vec_rel_diff))
    est_lc_k10_s = t_pm_steady + t_halos + t_bfy_k10 + t_sat_ia + 10.0 * t_sum_steady

    bench = {
        "jax_version": jax.__version__,
        "backend": backend,
        "devices": devs,
        "nside": nside,
        "n_part": n_part,
        "n_shells": n_shells,
        "nthreads": int(args.nthreads),
        "timing_seconds": {
            "pm_pgd_gpu_compile": round(t_pm_compile, 3),
            "pm_pgd_gpu_steady": round(t_pm_steady, 3),
            "halos_per_lc": round(t_halos, 3),
            "s19_3tables_gpu": round(t_tab, 3),
            "baryonify_k10_gpu": round(t_bfy_k10, 3),
            "unit_sat_ia_per_lc": round(t_sat_ia, 3),
            "summary_first": round(t_sum_first, 3),
            "summary_steady": round(t_sum_steady, 3),
            "est_full_lc_k10_gpu_s": round(est_lc_k10_s, 2),
            "cpu_1draw_parity_s": round(t_cpu_total, 2),
            "est_1600_mocks_gpu_hours": round((160.0 * est_lc_k10_s) / 3600.0, 2),
        },
        "cpu_gpu_parity": {
            "shells_max_abs_diff": sh_max_abs,
            "shells_rms_rel_diff": sh_rms_rel,
            "baryonified_shells_rms_rel_diff": bary_rms_rel,
            "summary_248d_max_rel_diff": max_rel_summary,
            "summary_248d_median_rel_diff": med_rel_summary,
            "passes_1e4_parity": bool(max_rel_summary < 1e-4),
        },
        "total_pilot_wall_s": round(time.time() - t0, 2),
    }
    PILOT_BENCHMARK_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    PILOT_BENCHMARK_JSON_PATH.write_text(json.dumps(bench, indent=2))
    print(json.dumps(bench, indent=2), flush=True)
    assert max_rel_summary < 1e-4, f"CPU-GPU parity failed: max_rel_summary={max_rel_summary:.3e}"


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

    # Calibrate sigma_refs_gs & fg_std with PGD ON at fiducial cosmology
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    pgd_fid = PGD_PRIOR.make_pgd(1.0, PGD_PRIOR.mu_fid, as_jax=True)
    delta0 = nbody.linear_field(
        jax.random.normal(jax.random.key(args.seed), (n_part, n_part, n_part), dtype=jnp.float32),
        box_mpc, k_lin, pk_lin_fid,
    )
    sh0 = nbody.pm_shells(
        cosmo_fid, delta0, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
        n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4, pgd=pgd_fid,
    )
    kap_cal, fg_cal = beyond2pt.nbody_tomographic_convergence(
        cosmo_fid, sh0, chi_edges, z_grid, nz_src,
        a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads,
    )
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 999)
    q_c0, u_c0 = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    g1_c0, g2_c0 = QSIGN * q_c0, USIGN * u_c0
    u1_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
    u2_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

    npix = hp.nside2npix(nside)
    cpu_dev = jax.devices("cpu")[0]
    ell_idx_cal, _ = hp.Alm.getlm(lmax)
    beams_dog = beyond2pt.starlet_bandpass_beams(lmax, THETA_SCALES)

    ns = np.asarray(bp_gs.noise_scale_bins, dtype=np.float64)[:, None]
    g1_b, g2_b = bp_gs.apply_to_shear(g1_c0[:, fp_lo], g2_c0[:, fp_lo], 1.0)
    sigma_refs_gs = np.zeros((N_SRC_BINS, N_SCALES), dtype=np.float64)
    with jax.default_device(cpu_dev):
        mask_src_c = jnp.asarray(mask_src, dtype=jnp.float64)
        beams_c = [jnp.asarray(np.asarray(bm, dtype=np.float64)) for bm in beams_dog]
        for b in range(N_SRC_BINS):
            q_np = np.zeros(npix, dtype=np.float64)
            u_np = np.zeros(npix, dtype=np.float64)
            q_np[fp_lo] = QSIGN * (g1_b[b] + ns[b] * u1_c[b])
            u_np[fp_lo] = USIGN * (g2_b[b] + ns[b] * u2_c[b])
            ke_b = beyond2pt.shear_to_kappa_e(jnp.asarray(q_np), jnp.asarray(u_np), nside=nside, lmax=lmax, nthreads=args.nthreads)
            alm_b = sht.map2alm(ke_b * mask_src_c, lmax=lmax, spin=0, nthreads=args.nthreads)
            for s_idx, bm in enumerate(beams_c):
                sm_m = np.asarray(sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads))
                sigma_refs_gs[b, s_idx] = max(float(np.std(sm_m[int_pix])), 1e-6)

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

    lc_cosmo, lc_pgd, lc_split, lc_k, thetas_all = _build_lightcone_plan(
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
        lc_pgd=lc_pgd,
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
    print(f"[TRAIN_SHARD {args.shard_id}] backend={jax.default_backend()} devices={jax.devices()}", flush=True)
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
    lc_pgd = prep["lc_pgd"]
    lc_split = prep["lc_split"]
    lc_k = prep["lc_k"]
    thetas_all = prep["thetas_all"]
    s19_grid = fls.S19TableGrid.from_npz(prep)

    lc_offsets = np.concatenate([[0], np.cumsum(lc_k)])
    n_lc_tot = int(lc_cosmo.shape[0])
    lc_start = max(int(args.lc_start), 0)
    lc_end = n_lc_tot if int(args.lc_end) <= 0 else min(int(args.lc_end), n_lc_tot)
    n_shards = max(int(args.n_shards), 1)
    lc_indices = [i for i in range(lc_start + int(args.shard_id), lc_end, n_shards)]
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
    def _run_pm_pgd_and_3d_basis(lat, omega_m, sigma_8, pgd_alpha, pgd_mu):
        cosmo = theory.Cosmology(
            omega_m=omega_m, omega_b=0.049, h=0.674, n_s=0.965,
            sigma_8=sigma_8, A_s=None, w0=-1.0, m_nu=0.06,
        )
        pgd = nbody.Pgd(
            alpha=pgd_alpha, mu=pgd_mu,
            k_l=jnp.asarray(PGD_PRIOR.k_l_fid, dtype=jnp.float64),
            k_s=jnp.asarray(PGD_PRIOR.k_s_fid, dtype=jnp.float64),
        )
        pk_lin = theory.linear_matter_power(cosmo, k_lin, 0.0)
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin)
        shells = nbody.pm_shells(
            cosmo, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4, pgd=pgd,
        )
        b0 = _pm_3d_basis_fields(cosmo, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"], los=los_j)
        b1 = _pm_3d_basis_fields(cosmo, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"], los=los_j)
        return shells, b0, b1

    n_loc_mocks = int(sum(int(lc_k[i]) for i in lc_indices))
    vecs_2d = np.zeros((n_loc_mocks, DIM_2D_TOTAL), dtype=np.float64)
    vecs_3d = np.zeros((n_loc_mocks, DIM_3D_TOTAL), dtype=np.float64)
    thetas_loc = np.zeros((n_loc_mocks, len(PARAM_NAMES)), dtype=np.float64)
    lc_ids_loc = np.zeros(n_loc_mocks, dtype=np.int64)
    split_ids_loc = np.zeros(n_loc_mocks, dtype=np.int64)

    loc_m = 0
    for lc_i in lc_indices:
        tl = time.time()
        s8_i, om_i = float(lc_cosmo[lc_i, 0]), float(lc_cosmo[lc_i, 1])
        pgd_sc_i, pgd_mu_i = float(lc_pgd[lc_i, 0]), float(lc_pgd[lc_i, 1])
        sig8_i = s8_i / math.sqrt(om_i / 0.3)
        cosmo_i = make_cosmo(s8_i, om_i)
        k_i = int(lc_k[lc_i])
        sp_i = int(lc_split[lc_i])

        lat = jax.random.normal(jax.random.key(args.seed + 1_000_000 + lc_i), (n_part, n_part, n_part), dtype=jnp.float32)
        shells_j, basis_0, basis_1 = _run_pm_pgd_and_3d_basis(
            lat,
            jnp.asarray(om_i, dtype=jnp.float64),
            jnp.asarray(sig8_i, dtype=jnp.float64),
            jnp.asarray(PGD_PRIOR.alpha_fid * pgd_sc_i, dtype=jnp.float64),
            jnp.asarray(pgd_mu_i, dtype=jnp.float64),
        )
        shells_dmo = np.asarray(shells_j, dtype=np.float64)

        sh_sq = shells_j * shells_j
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)

        halos = fls.sample_lightcone_halos_from_shells(
            cosmo_i, shells_dmo, chi_edges, nside=nside, fp_buf=fp_buf,
            log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000,
            seed=args.seed + 2_000_000 + lc_i,
        )

        # Compute unit-amplitude 1-halo satellite IA maps ONCE per lightcone (linear in a_s_eff!)
        g1_sat_u, g2_sat_u = fls.compute_unit_satellite_ia_maps(
            cosmo_i, chi_edges, z_grid, nz_src, halos,
            nside=nside, fp_pixels=fp_lo, f_sat=HALO_IA_PRIOR.f_sat,
            seed=args.seed + 5_000_000 + lc_i,
        )
        g1_sat_fp = g1_sat_u[:, fp_lo]
        g2_sat_fp = g2_sat_u[:, fp_lo]

        draw_tables = {}
        draw_thetas = []
        base_m = int(lc_offsets[lc_i])
        for k_idx in range(k_i):
            th = thetas_all[base_m + k_idx]
            draw_thetas.append((k_idx, th))
            draw_tables[f"d{k_idx}"] = s19_grid.interpolate(om_i, float(th[2]), float(th[3]))

        # Keep baryonified shells on GPU device (return_jax=True) with uniform epsilon_max=12.0
        bary_shells_dict = fls.baryonify_lightcone_shells(
            cosmo_i, shells_j, halos, draw_tables, nside=nside, epsilon_max=12.0, chunk=1 << 20, return_jax=True,
        )

        win_i = fls.nbody_shell_windows_from_chi(cosmo_i, chi_edges)
        bg_i = nbody.background(cosmo_i)
        z_eff_i = jnp.asarray(1.0 / bg_i.a_of_chi(jnp.asarray(0.5 * (chi_edges[:-1] + chi_edges[1:]))) - 1.0, dtype=jnp.float64)

        for k_idx, th in draw_thetas:
            g_m = base_m + k_idx
            a_ia, eta_ia = float(th[4]), float(th[5])
            b1_0, b1_1 = float(th[6]), float(th[7])
            cr_k = beyond2pt.BalrogCrowdingParams(c_m=float(th[8]), c_n=float(th[9]), c_m2=float(th[10]), c_n2=float(th[11]))
            dz_src = th[12:15]
            dz_lens = th[15:17]
            alpha_b2 = float(th[17])
            alpha_blend = float(th[18])
            a_s_eff_k = float(th[21])

            nz_src_k = shift_nz_bins(z_grid, nz_src, dz_src)
            nz_lens_k = shift_nz_bins(z_grid, nz_lens, dz_lens)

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

            dg_lin = _lens_od_jit(
                jnp.asarray(om_i, dtype=jnp.float64), jnp.asarray(sig8_i, dtype=jnp.float64),
                shells_j, jnp.asarray(chi_edges, dtype=jnp.float64), jnp.asarray(z_grid, dtype=jnp.float64),
                jnp.asarray(nz_lens_k, dtype=jnp.float64), jnp.asarray(b1_0, dtype=jnp.float64), jnp.asarray(b1_1, dtype=jnp.float64),
            )
            dg_q = _lens_od_jit(
                jnp.asarray(om_i, dtype=jnp.float64), jnp.asarray(sig8_i, dtype=jnp.float64),
                sh_nl, jnp.asarray(chi_edges, dtype=jnp.float64), jnp.asarray(z_grid, dtype=jnp.float64),
                jnp.asarray(nz_lens_k, dtype=jnp.float64),
                jnp.asarray(0.5 * alpha_b2 * LENS_BINS_SPEC[0]["b2_ref"], dtype=jnp.float64),
                jnp.asarray(0.5 * alpha_b2 * LENS_BINS_SPEC[1]["b2_ref"], dtype=jnp.float64),
            )
            rng_k = np.random.default_rng(args.seed + 4_000_000 + g_m)
            dg_obs = np.asarray(dg_lin + dg_q, dtype=np.float64).copy()
            for lb in range(N_LENS_BINS):
                noise_l = np.zeros(npix, dtype=np.float64)
                noise_l[lens_pix] = rng_k.normal(0.0, lens_shot_std[lb], lens_pix.size)
                dg_obs[lb] += noise_l

            sh_bary_j = bary_shells_dict[f"d{k_idx}"]
            kap_lens, fg_map = _born_conv_jit(
                jnp.asarray(om_i, dtype=jnp.float64), jnp.asarray(sig8_i, dtype=jnp.float64),
                sh_bary_j, jnp.asarray(chi_edges, dtype=jnp.float64), jnp.asarray(z_grid, dtype=jnp.float64),
                jnp.asarray(nz_src_k, dtype=jnp.float64),
            )
            fg_fp = np.asarray(fg_map[fp_lo], dtype=np.float64)
            w_nz_k = alignments.shell_nz_weights(win_i, z_grid, jnp.asarray(nz_src_k))
            c1_k = alignments.nla_amplitude(cosmo_i, z_eff_i, a_ia=a_ia, eta=eta_ia)
            ki_nla = alignments.intrinsic_convergence(shells_j, c1_k, weights=w_nz_k)
            q_tot, u_tot = kappa_to_shear_maps(kap_lens + ki_nla, nside=nside, lmax=lmax, nthreads=args.nthreads)

            # Add Burst 23 empirical 1-halo satellite IA shear linearly on footprint
            q_fp = q_tot[:, fp_lo] + a_s_eff_k * g1_sat_fp
            u_fp = u_tot[:, fp_lo] + a_s_eff_k * g2_sat_fp

            u1 = rng_k.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
            u2 = rng_k.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]
            e1_b, e2_b = bp_gs.apply_to_shear(QSIGN * q_fp, USIGN * u_fp, alpha_blend)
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
            f"[TRAIN_SHARD {args.shard_id}] lc {lc_i} (split={sp_i}, K={k_i}, S8={s8_i:.3f}, Om={om_i:.3f}, "
            f"pgd_sc={pgd_sc_i:.2f}) done in {time.time() - tl:.1f}s ({loc_m}/{n_loc_mocks} mocks)",
            flush=True,
        )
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

    print(f"[TRAIN_SHARD {args.shard_id}] Completed {n_loc_mocks} mocks in {time.time()-t0:.1f}s", flush=True)


def run_stress_shard(args: argparse.Namespace) -> None:
    """Generate 40 paired CRN stress lightcones across all 12 Wave 16 PGD/baryonify/IA modes on H100."""
    t0 = time.time()
    print(f"[STRESS_SHARD {args.shard_id}] backend={jax.default_backend()} devices={jax.devices()}", flush=True)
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
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))

    lens_pix = np.flatnonzero(mask_lens > 0.5).astype(np.int64)
    bp_gs = _load_balrog_gs_prior()
    ns_gs = np.asarray(bp_gs.noise_scale_bins, dtype=np.float64)[:, None]
    chrom_2col = sm.MegaCamChromaticPSFResidual.from_mode("tomo_2color")
    los_j = jnp.asarray(los_vec, dtype=jnp.float32)
    cr_fid = beyond2pt.BalrogCrowdingParams(
        c_m=balrog_cal["empirical_cm"],
        c_n=balrog_cal["empirical_cn"],
        c_m2=balrog_cal["empirical_cm2"],
        c_n2=balrog_cal["empirical_cn2"],
    )

    cosmo_fid = make_cosmo(FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"])
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    pgd_fid = PGD_PRIOR.make_pgd(1.0, PGD_PRIOR.mu_fid, as_jax=True)

    # Precompute all 6 HaloTables once per shard
    t_tab = time.time()
    stress_tables = {
        "baryonify_weak": fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_weak"], proj_cutoff=150.0, n_grid=1024),
        "baryonify_fiducial": fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_fiducial"], proj_cutoff=150.0, n_grid=1024),
        "baryonify_strong": fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_strong"], proj_cutoff=150.0, n_grid=1024),
        "baryonify_s25_native": fls.build_s25_table(cosmo_fid, proj_cutoff=150.0, n_grid=1024),
        "baryonify_alt_profile": fls.build_s19_regime_table(cosmo_fid, fls.ALT_BARYONIFY_REGIMES["baryonify_alt_profile"], proj_cutoff=150.0, n_grid=1024),
        "baryonify_extreme_ood": fls.build_s19_regime_table(cosmo_fid, fls.ALT_BARYONIFY_REGIMES["baryonify_extreme_ood"], proj_cutoff=150.0, n_grid=1024),
    }
    print(f"[STRESS_SHARD {args.shard_id}] Built 6 stress HaloTables in {time.time()-t_tab:.1f}s", flush=True)

    @jax.jit
    def _run_pm_pair_and_3d(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        sh_on = nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4, pgd=pgd_fid,
        )
        sh_off = nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4, pgd=None,
        )
        b0 = _pm_3d_basis_fields(cosmo_fid, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"], los=los_j)
        b1 = _pm_3d_basis_fields(cosmo_fid, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"], los=los_j)
        return sh_on, sh_off, b0, b1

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

    if args.stress_indices:
        g_indices = [int(x) for x in args.stress_indices.split(",") if x.strip()]
    else:
        i_start = int(args.shard_id) * int(args.stress_per_shard)
        i_end = min(i_start + int(args.stress_per_shard), int(args.n_stress))
        g_indices = list(range(i_start, i_end))
    n_loc = len(g_indices)
    if n_loc == 0:
        print(f"[STRESS_SHARD {args.shard_id}] Nothing to do.")
        return

    vecs_2d = {m: np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64) for m in STRESS_MODES}
    vecs_3d = np.zeros((n_loc, DIM_3D_TOTAL), dtype=np.float64)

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

    for loc_i, g_idx in enumerate(g_indices):
        tl = time.time()
        lat = jax.random.normal(jax.random.key(args.seed + 50_000 + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sh_on_j, sh_off_j, b0, b1 = _run_pm_pair_and_3d(lat)
        sh_on_np = np.asarray(sh_on_j, dtype=np.float64)
        sh_off_np = np.asarray(sh_off_j, dtype=np.float64)

        # 3D P(k) shared across all CRN stress modes on this lightcone
        sk0 = jax.random.key(args.seed + 600_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + 600_000 + 2 * g_idx + 1)
        p3d_0 = _pk3d_from_basis(
            b0[0], b0[1], b0[2], b0[3],
            jnp.asarray(FIDUCIAL_THETA["b1_0"]), jnp.asarray(FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[0]["b2_ref"]),
            jnp.asarray(LENS_BINS_SPEC[0]["bs2_ref"]), jnp.asarray(LENS_BINS_SPEC[0]["nbar_3d"]),
            los_j, sk0, box_size=box_mpc,
        )
        p3d_1 = _pk3d_from_basis(
            b1[0], b1[1], b1[2], b1[3],
            jnp.asarray(FIDUCIAL_THETA["b1_1"]), jnp.asarray(FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[1]["b2_ref"]),
            jnp.asarray(LENS_BINS_SPEC[1]["bs2_ref"]), jnp.asarray(LENS_BINS_SPEC[1]["nbar_3d"]),
            los_j, sk1, box_size=box_mpc,
        )
        vecs_3d[loc_i] = np.asarray(jnp.concatenate([p3d_0, p3d_1], axis=0), dtype=np.float64)

        # Shared CRN lens noise + source shape noise
        rng = np.random.default_rng(args.seed + 700_000 + g_idx)
        lens_noise = np.zeros((N_LENS_BINS, npix), dtype=np.float64)
        for lb in range(N_LENS_BINS):
            lens_noise[lb, lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)
        u1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        u2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

        chi_ed_j = jnp.asarray(chi_edges, dtype=jnp.float64)
        z_g_j = jnp.asarray(z_grid, dtype=jnp.float64)
        nz_s_j = jnp.asarray(nz_src, dtype=jnp.float64)
        nz_l_j = jnp.asarray(nz_lens, dtype=jnp.float64)
        om_f_j = jnp.asarray(cosmo_fid.omega_m, dtype=jnp.float64)
        s8_f_j = jnp.asarray(cosmo_fid.sigma_8, dtype=jnp.float64)

        def _lens_from_shells(sh_j):
            sq = sh_j * sh_j
            nl = sq - jnp.mean(sq, axis=-1, keepdims=True)
            d_lin = _lens_od_jit(
                om_f_j, s8_f_j, sh_j, chi_ed_j, z_g_j, nz_l_j,
                jnp.asarray(FIDUCIAL_THETA["b1_0"], dtype=jnp.float64),
                jnp.asarray(FIDUCIAL_THETA["b1_1"], dtype=jnp.float64),
            )
            d_q = _lens_od_jit(
                om_f_j, s8_f_j, nl, chi_ed_j, z_g_j, nz_l_j,
                jnp.asarray(0.5 * FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[0]["b2_ref"], dtype=jnp.float64),
                jnp.asarray(0.5 * FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[1]["b2_ref"], dtype=jnp.float64),
            )
            dg = np.asarray(d_lin + d_q, dtype=np.float64) + lens_noise
            with jax.default_device(jax.devices("cpu")[0]):
                mask_l_c = jnp.asarray(mask_lens, dtype=jnp.float64)
                alms = [
                    sht.map2alm(jnp.asarray(dg[lb], dtype=jnp.float64) * mask_l_c, lmax=lmax, spin=0, niter=0, nthreads=args.nthreads)
                    for lb in range(N_LENS_BINS)
                ]
            return dg, alms

        dg_on, alms_on = _lens_from_shells(sh_on_j)
        dg_off, alms_off = _lens_from_shells(sh_off_j)

        # PGD ON convergence & halos
        kap_on_dmo, fg_on = _born_conv_jit(om_f_j, s8_f_j, sh_on_j, chi_ed_j, z_g_j, nz_s_j)
        fg_on_fp = np.asarray(fg_on[fp_lo], dtype=np.float64)
        q_on_dmo, u_on_dmo = kappa_to_shear_maps(kap_on_dmo, nside=nside, lmax=lmax, nthreads=args.nthreads)

        halos_on = fls.sample_lightcone_halos_from_shells(
            cosmo_fid, sh_on_np, chi_edges, nside=nside, fp_buf=fp_buf,
            log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000,
            seed=args.seed + 800_000 + g_idx,
        )
        bary_on = fls.baryonify_lightcone_shells(
            cosmo_fid, sh_on_j, halos_on, stress_tables, nside=nside, epsilon_max=12.0, chunk=1 << 20, return_jax=True,
        )
        q_b, u_b = {}, {}
        for b_key in stress_tables:
            kap_b, _ = _born_conv_jit(om_f_j, s8_f_j, bary_on[b_key], chi_ed_j, z_g_j, nz_s_j)
            q_b[b_key], u_b[b_key] = kappa_to_shear_maps(kap_b, nside=nside, lmax=lmax, nthreads=args.nthreads)

        # PGD OFF convergence & fiducial baryonification (exact PGD off-vs-on comparison)
        kap_off_dmo, fg_off = _born_conv_jit(om_f_j, s8_f_j, sh_off_j, chi_ed_j, z_g_j, nz_s_j)
        fg_off_fp = np.asarray(fg_off[fp_lo], dtype=np.float64)
        q_off_dmo, u_off_dmo = kappa_to_shear_maps(kap_off_dmo, nside=nside, lmax=lmax, nthreads=args.nthreads)
        halos_off = fls.sample_lightcone_halos_from_shells(
            cosmo_fid, sh_off_np, chi_edges, nside=nside, fp_buf=fp_buf,
            log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000,
            seed=args.seed + 800_000 + g_idx,
        )
        bary_off_fid = fls.baryonify_lightcone_shells(
            cosmo_fid, sh_off_j, halos_off, {"baryonify_fiducial": stress_tables["baryonify_fiducial"]},
            nside=nside, epsilon_max=12.0, chunk=1 << 20, return_jax=True,
        )["baryonify_fiducial"]
        kap_off_fid, _ = _born_conv_jit(om_f_j, s8_f_j, bary_off_fid, chi_ed_j, z_g_j, nz_s_j)
        q_off_fid, u_off_fid = kappa_to_shear_maps(kap_off_fid, nside=nside, lmax=lmax, nthreads=args.nthreads)

        # IA maps: NLA (on & off), Infusion TATT (on), Burst 23 empirical 1-halo satellite IA (on)
        q_nla_on, u_nla_on = fls.compute_ia_shear_maps(
            cosmo_fid, sh_on_np, chi_edges, z_grid, nz_src, halos_on,
            nside=nside, lmax=lmax, fp_pixels=fp_lo, mode="nla",
            a1=FIDUCIAL_THETA["A_IA"], nthreads=args.nthreads,
        )
        q_nla_off, u_nla_off = fls.compute_ia_shear_maps(
            cosmo_fid, sh_off_np, chi_edges, z_grid, nz_src, halos_off,
            nside=nside, lmax=lmax, fp_pixels=fp_lo, mode="nla",
            a1=FIDUCIAL_THETA["A_IA"], nthreads=args.nthreads,
        )
        q_tatt, u_tatt = fls.compute_ia_shear_maps(
            cosmo_fid, sh_on_np, chi_edges, z_grid, nz_src, halos_on,
            nside=nside, lmax=lmax, fp_pixels=fp_lo, mode="infusion_tatt",
            a1=FIDUCIAL_THETA["A_IA"], bias_ta=1.0, a2=-0.75, nthreads=args.nthreads,
        )
        g1_sat_u, g2_sat_u = fls.compute_unit_satellite_ia_maps(
            cosmo_fid, chi_edges, z_grid, nz_src, halos_on,
            nside=nside, fp_pixels=fp_lo, f_sat=HALO_IA_PRIOR.f_sat,
            seed=args.seed + 900_000 + g_idx,
        )
        a_s_hi = float(HALO_IA_PRIOR.a_s_eff_95_abs)  # 0.0030 empirical 95% upper bound

        vecs_2d["dmo_nla_pgd_on"][loc_i] = _fin(q_on_dmo + q_nla_on, u_on_dmo + u_nla_on, u1, u2, fg_on_fp, dg_on, alms_on)
        vecs_2d["pgd_off_dmo_nla"][loc_i] = _fin(q_off_dmo + q_nla_off, u_off_dmo + u_nla_off, u1, u2, fg_off_fp, dg_off, alms_off)
        vecs_2d["pgd_off_baryonify_fiducial"][loc_i] = _fin(q_off_fid + q_nla_off, u_off_fid + u_nla_off, u1, u2, fg_off_fp, dg_off, alms_off)
        for b_key in ("baryonify_weak", "baryonify_fiducial", "baryonify_strong", "baryonify_s25_native", "baryonify_alt_profile", "baryonify_extreme_ood"):
            vecs_2d[b_key][loc_i] = _fin(q_b[b_key] + q_nla_on, u_b[b_key] + u_nla_on, u1, u2, fg_on_fp, dg_on, alms_on)
        vecs_2d["ia_halo_dr1_desi_empirical"][loc_i] = _fin(
            q_b["baryonify_fiducial"] + q_nla_on + a_s_hi * g1_sat_u,
            u_b["baryonify_fiducial"] + u_nla_on + a_s_hi * g2_sat_u,
            u1, u2, fg_on_fp, dg_on, alms_on,
        )
        vecs_2d["ia_infusion_tatt"][loc_i] = _fin(
            q_b["baryonify_fiducial"] + q_tatt, u_b["baryonify_fiducial"] + u_tatt,
            u1, u2, fg_on_fp, dg_on, alms_on,
        )
        vecs_2d["combined_pgd_baryonify_ia"][loc_i] = _fin(
            q_b["baryonify_fiducial"] + q_tatt + a_s_hi * g1_sat_u,
            u_b["baryonify_fiducial"] + u_tatt + a_s_hi * g2_sat_u,
            u1, u2, fg_on_fp, dg_on, alms_on,
        )
        print(f"[STRESS_SHARD {args.shard_id}] mock {g_idx} ({loc_i+1}/{n_loc}) done in {time.time()-tl:.1f}s", flush=True)

        out_path = shard_dir / f"stress_shard_{int(args.shard_id):03d}.npz"
        save_kw = {f"vecs_2d_{m}": vecs_2d[m][:loc_i + 1] for m in STRESS_MODES}
        save_kw["vecs_3d"] = vecs_3d[:loc_i + 1]
        _atomic_save_npz(Path(args.tmp_dir), out_path, **save_kw)

    print(f"[STRESS_SHARD {args.shard_id}] Completed {n_loc} stress LCs in {time.time()-t0:.1f}s", flush=True)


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
    f_3d = np.sqrt(np.mean(z_all[:, n_2d_tot:] ** 2, axis=1, keepdims=True))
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
    n_epochs: int = 500,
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
    h_dims = (48, 48) if d_tr.shape[0] >= 800 else (32, 32)
    n_lay = 4 if d_tr.shape[0] >= 800 else 3
    n_b = 8 if d_tr.shape[0] >= 800 else 6
    wd = 1.0e-4 if d_tr.shape[0] >= 800 else 2.5e-4
    bs = 128 if d_tr.shape[0] >= 800 else 64
    flow = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_target_tr, x_va, th_target_va, prior_bounds,
        n_ensemble=n_ensemble, n_layers=n_lay, n_bins=n_b, hidden_dims=h_dims,
        lr=2.0e-3, n_epochs=n_epochs, batch_size=bs, weight_decay=wd, seed=seed,
    )
    return {"flow": flow, "fe": _fe, "x_tr": x_tr, "x_va": x_va, "x_te": x_te}


def _compute_epistemic_width_ratio(
    flow: sm.ConditionalSplineFlowEnsemble,
    x_eval: np.ndarray,
    *,
    n_samples_per_member: int = 400,
    seed: int = 0,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Measure ensemble epistemic inflation sigma_total / mean(sigma_member) per parameter."""
    member_means = []
    member_vars = []
    for m_idx, member in enumerate(flow.members):
        s_m = member.sample(x_eval, n_samples=n_samples_per_member, seed=seed + 1000 * m_idx, temperature=temperature)
        member_means.append(np.mean(s_m, axis=1))  # (N, D)
        member_vars.append(np.var(s_m, axis=1, ddof=1))  # (N, D)
    m_means = np.stack(member_means, axis=0)  # (M, N, D)
    m_vars = np.stack(member_vars, axis=0)    # (M, N, D)
    var_aleatoric = np.mean(m_vars, axis=0)
    var_epistemic = np.var(m_means, axis=0, ddof=0)
    ratio = np.sqrt((var_aleatoric + var_epistemic) / np.maximum(var_aleatoric, 1e-30))
    return {
        "median_ratio_per_dim": [float(np.median(ratio[:, d])) for d in range(ratio.shape[1])],
        "mean_ratio_per_dim": [float(np.mean(ratio[:, d])) for d in range(ratio.shape[1])],
        "max_median_ratio": float(np.max(np.median(ratio, axis=0))),
    }


def _compute_foms_nd(samps: np.ndarray, cols: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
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


def _empirical_hpd_coverage(samps: np.ndarray, truth: np.ndarray, dim: int) -> dict[str, float]:
    thr68 = 2.2957489 if dim == 2 else 4.7195
    thr95 = 6.1800743 if dim == 2 else 9.7156
    n_m = samps.shape[0]
    d2 = np.zeros(n_m, dtype=np.float64)
    for i in range(n_m):
        mu = np.mean(samps[i, :, :dim], axis=0)
        cov = np.cov(samps[i, :, :dim], rowvar=False) + 1e-12 * np.eye(dim)
        diff = truth[i, :dim] - mu
        d2[i] = float(diff @ np.linalg.solve(cov, diff))
    return {
        "cov_68": float(np.mean(d2 <= thr68)),
        "cov_95": float(np.mean(d2 <= thr95)),
        "median_mahalanobis_sigma": float(np.sqrt(np.median(d2))),
        "mean_mahalanobis_chi2": float(np.mean(d2)),
    }


def _make_figures(results: dict, plot_data: dict, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
    })
    paths: list[str] = []

    # --- Figure 1: GPU-Scaled 1,200+-Mock Epistemic Width, 2D/4D TARP Closure & FoM Gain ---
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0))

    # Panel (a): 2D & 4D TARP empirical coverage curves on independent held-out test LCs
    ax = axes[0]
    alphas = np.linspace(0.0, 1.0, 51)
    ax.plot(alphas, alphas, "k--", lw=1.2, alpha=0.7, label="Ideal calibration")
    ax.fill_between(alphas, np.clip(alphas - 0.05, 0, 1), np.clip(alphas + 0.05, 0, 1), color="gray", alpha=0.12)
    for key, col, ls, lbl in (
        ("tarp_2d_b2pt", "#1b6ca8", "-", "2D (S8, Ωm) 2pt+b2pt"),
        ("tarp_2d_2pt", "#6baed6", "--", "2D (S8, Ωm) 2pt_only"),
        ("tarp_4d_b2pt", "#d95f02", "-", "4D (S8, Ωm, Mc, θej) 2pt+b2pt"),
        ("tarp_4d_2pt", "#fdae6b", "--", "4D (S8, Ωm, Mc, θej) 2pt_only"),
    ):
        td = plot_data[key]
        ax.plot(td["credibility_levels"], td["ecp_mean"], color=col, ls=ls, lw=2.0, label=f"{lbl} (p={td['ks_pvalue']:.2f})")
    ax.set_xlabel("Nominal credibility level α")
    ax.set_ylabel("Empirical TARP coverage ECP(α)")
    ax.set_title(f"(a) Held-Out 2D & 4D TARP (N_test={results['counts']['n_test']} ind. LCs)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax.grid(True, alpha=0.25)

    # Panel (b): Epistemic width closure (Wave 15 vs Wave 16 GPU-scaled)
    ax = axes[1]
    w16_ep = results["epistemic_width"]
    cats = ["S_8\n(2D)", "Ω_m\n(2D)", "S_8\n(4D)", "Ω_m\n(4D)", "log10 M_c\n(4D)", "θ_ej\n(4D)"]
    vals_b2 = [
        w16_ep["2d_b2pt"]["S_8"],
        w16_ep["2d_b2pt"]["Omega_m"],
        w16_ep["4d_b2pt"]["S_8"],
        w16_ep["4d_b2pt"]["Omega_m"],
        w16_ep["4d_b2pt"]["log10_mc"],
        w16_ep["4d_b2pt"]["theta_ej"],
    ]
    vals_2pt = [
        w16_ep["2d_2pt"]["S_8"],
        w16_ep["2d_2pt"]["Omega_m"],
        w16_ep["4d_2pt"]["S_8"],
        w16_ep["4d_2pt"]["Omega_m"],
        w16_ep["4d_2pt"]["log10_mc"],
        w16_ep["4d_2pt"]["theta_ej"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w / 2, vals_2pt, width=w, color="#6baed6", edgecolor="k", lw=0.6, label="W16 GPU 2pt_only")
    ax.bar(x + w / 2, vals_b2, width=w, color="#1b6ca8", edgecolor="k", lw=0.6, label="W16 GPU 2pt+b2pt")
    ax.axhline(1.06, color="#d62728", ls="--", lw=1.3, label="Target ≤ 1.06×")
    ax.axhspan(1.09, 1.15, color="#ff7f0e", alpha=0.18, label="W15 CPU range (1.09–1.15×)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.42, 1.48)
    ax.set_ylabel("Epistemic width ratio median(σ_post) / RMSE")
    ax.set_title(f"(b) Epistemic Width Closure (N_train={results['counts']['n_train']})")
    ax.legend(loc="upper right", ncol=2, fontsize=7.2)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel (c): 2D & 4D FoM gain (2pt+b2pt vs 2pt_only) + Wave 15 comparison
    ax = axes[2]
    fom = results["fom_comparison"]
    labels_f = ["2D (S8, Ωm)\nFoM Gain", "4D (S8, Ωm, Mc, θej)\nFoM Gain", "σ(S8) Shrink\n(2pt+b2pt)", "σ(Ωm) Shrink\n(2pt+b2pt)"]
    w16_gains = [
        fom["fom_2d_gain_pct"],
        fom["fom_4d_gain_pct"],
        -fom["sigma_s8_change_pct"],
        -fom["sigma_om_change_pct"],
    ]
    w15_gains = [52.5, 7.6, 13.3, 27.0]
    xf = np.arange(len(labels_f))
    ax.bar(xf - w / 2, w15_gains, width=w, color="#bdbdbd", edgecolor="k", lw=0.6, label="W15 CPU (327 mocks)")
    ax.bar(xf + w / 2, w16_gains, width=w, color="#2ca02c", edgecolor="k", lw=0.6, label=f"W16 H100 ({results['counts']['n_total']} mocks)")
    for i, val in enumerate(w16_gains):
        if val >= 0.0:
            ax.text(i + w / 2, val + 1.5, f"{val:+.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        else:
            ax.text(i + w / 2, val - 1.5, f"{val:+.1f}%", ha="center", va="top", fontsize=8, fontweight="bold")
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_ylim(min(min(w16_gains) - 10.0, -18.0), max(max(w16_gains), max(w15_gains)) + 15.0)
    ax.set_xticks(xf)
    ax.set_xticklabels(labels_f, fontsize=8.3)
    ax.set_ylabel("Improvement (%)")
    ax.set_title("(c) Beyond-2pt Degeneracy Breaking Gain")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "River 3 Wave 16: GPU-Scaled PGD + Field-Level Baryonify + Empirical DR1×DESI Halo-IA Flow SBI",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    p1 = str(fig_dir / "r3_w16_gpu_scaled_tarp_epistemic_and_fom.png")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths.append(p1)

    # --- Figure 2: Paired-CRN Stress Closure across PGD, BAHAMAS-7.6/7.8/8.0, Native S25 & Empirical Halo IA ---
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    modes_plot = [
        "baryonify_weak",
        "baryonify_fiducial",
        "baryonify_strong",
        "baryonify_s25_native",
        "baryonify_alt_profile",
        "ia_halo_dr1_desi_empirical",
        "ia_infusion_tatt",
        "combined_pgd_baryonify_ia",
        "pgd_off_baryonify_fiducial",
        "pgd_off_dmo_nla",
        "baryonify_extreme_ood",
    ]
    y_pos = np.arange(len(modes_plot))
    s8_b2 = [results["stress_closure"][m]["b2pt_4d"]["bias"]["S_8"]["mean_bias_sigma"] for m in modes_plot]
    s8_b2_se = [results["stress_closure"][m]["b2pt_4d"]["bias"]["S_8"]["se_bias_sigma"] for m in modes_plot]
    s8_2p = [results["stress_closure"][m]["2pt_4d"]["bias"]["S_8"]["mean_bias_sigma"] for m in modes_plot]
    s8_2p_se = [results["stress_closure"][m]["2pt_4d"]["bias"]["S_8"]["se_bias_sigma"] for m in modes_plot]
    om_b2 = [results["stress_closure"][m]["b2pt_4d"]["bias"]["Omega_m"]["mean_bias_sigma"] for m in modes_plot]
    om_b2_se = [results["stress_closure"][m]["b2pt_4d"]["bias"]["Omega_m"]["se_bias_sigma"] for m in modes_plot]

    ax = axes[0]
    ax.axvspan(-0.25, 0.25, color="#2ca02c", alpha=0.14, label="Target |ΔS_8| < 0.25σ")
    ax.axvline(0.0, color="k", lw=0.9)
    ax.errorbar(s8_2p, y_pos - 0.16, xerr=s8_2p_se, fmt="s", color="#6baed6", ms=5.5, capsize=3, label="S_8 bias (2pt_only)")
    ax.errorbar(s8_b2, y_pos + 0.02, xerr=s8_b2_se, fmt="o", color="#1b6ca8", ms=6.5, capsize=3, label="S_8 bias (2pt+b2pt)")
    ax.errorbar(om_b2, y_pos + 0.20, xerr=om_b2_se, fmt="^", color="#d95f02", ms=5.5, capsize=3, label="Ω_m bias (2pt+b2pt)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([STRESS_LABELS[m] for m in modes_plot], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Posterior bias (mean − truth) / σ")
    ax.set_title(f"(a) 40-LC Paired CRN Cosmology Closure (PGD + Baryonify + Halo IA)")
    ax.legend(loc="lower left", fontsize=8.0)
    ax.grid(True, axis="x", alpha=0.25)

    # Panel (b): 95% HPD coverage & flow_nll OOD AUROC
    ax = axes[1]
    hpd95 = [100.0 * results["stress_closure"][m]["b2pt_4d"]["hpd_2d"]["cov_95"] for m in modes_plot]
    auroc = [results["stress_closure"][m]["ood_guard"]["flow_nll_auroc_vs_fid"] for m in modes_plot]
    ax.barh(y_pos - 0.16, hpd95, height=0.30, color="#2ca02c", alpha=0.82, edgecolor="k", lw=0.5, label="2D 95% HPD coverage (%)")
    ax.barh(y_pos + 0.16, [100.0 * a for a in auroc], height=0.30, color="#9467bd", alpha=0.82, edgecolor="k", lw=0.5, label="flow_nll OOD AUROC (×100)")
    ax.axvline(95.0, color="#2ca02c", ls="--", lw=1.0, alpha=0.7)
    ax.axvline(50.0, color="#9467bd", ls=":", lw=1.0, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["" for _ in modes_plot])
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Percentage (%) / AUROC × 100")
    ax.set_title("(b) 95% HPD Coverage & flow_nll OOD Detection")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.0, frameon=True)
    ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        "River 3 Wave 16: Paired-CRN Stress Closure — PGD Sub-Grid Matter, BAHAMAS/S25 & Empirical DR1×DESI Halo IA",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    p2 = str(fig_dir / "r3_w16_crn_stress_pgd_baryonify_halo_ia.png")
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths.append(p2)
    return paths


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    print(f"[ANALYZE] backend={jax.default_backend()} devices={jax.devices()}", flush=True)
    shard_dir = Path(args.shard_dir)

    # 1. Load & merge all training/val/test shards (train_shard_* + valtest_shard_*)
    tr_files = sorted(set(list(shard_dir.glob(f"{args.shard_prefix}_*.npz")) + list(shard_dir.glob("valtest_shard_*.npz"))))
    assert len(tr_files) > 0, f"No training shards found in {shard_dir}"
    v2_list, v3_list, th_list, lc_list, sp_list = [], [], [], [], []
    seen_lcs: set[int] = set()
    for f in tr_files:
        d = np.load(f)
        lids = d["lc_ids"]
        keep = np.array([int(x) not in seen_lcs for x in lids], dtype=bool)
        if not np.any(keep):
            continue
        seen_lcs.update(int(x) for x in lids[keep])
        v2_list.append(d["vecs_2d"][keep])
        v3_list.append(d["vecs_3d"][keep])
        th_list.append(d["thetas"][keep])
        lc_list.append(lids[keep])
        sp_list.append(d["split_ids"][keep])
    vecs_2d = np.concatenate(v2_list, axis=0)
    vecs_3d = np.concatenate(v3_list, axis=0)
    thetas = np.concatenate(th_list, axis=0)
    lc_ids = np.concatenate(lc_list, axis=0)
    split_ids = np.concatenate(sp_list, axis=0)

    tr_m = split_ids == 0
    va_m = split_ids == 1
    te_m = split_ids == 2
    assert len(set(lc_ids[tr_m]).intersection(set(lc_ids[va_m]))) == 0, "Train/val LC overlap!"
    assert len(set(lc_ids[tr_m]).intersection(set(lc_ids[te_m]))) == 0, "Train/test LC overlap!"
    assert len(set(lc_ids[va_m]).intersection(set(lc_ids[te_m]))) == 0, "Val/test LC overlap!"

    n_tr, n_va, n_te = int(np.sum(tr_m)), int(np.sum(va_m)), int(np.sum(te_m))
    print(f"[ANALYZE] Merged {len(tr_files)} train shards: train={n_tr}, val={n_va}, test={n_te}, total={vecs_2d.shape[0]}", flush=True)

    # 2. Load & merge all 40-LC stress shards
    st_files = sorted(shard_dir.glob("stress_shard_*.npz"))
    assert len(st_files) > 0, f"No stress shards found in {shard_dir}"
    stress_2d = {m: np.concatenate([np.load(f)[f"vecs_2d_{m}"] for f in st_files], axis=0) for m in STRESS_MODES}
    stress_3d = np.concatenate([np.load(f)["vecs_3d"] for f in st_files], axis=0)
    n_stress = int(stress_3d.shape[0])
    print(f"[ANALYZE] Merged {len(st_files)} stress shards: n_stress={n_stress} across {len(STRESS_MODES)} modes", flush=True)

    # Save reusable compact archive
    arch_kw = dict(vecs_2d=vecs_2d, vecs_3d=vecs_3d, thetas=thetas, lc_ids=lc_ids, split_ids=split_ids, stress_3d=stress_3d)
    for m in STRESS_MODES:
        arch_kw[f"stress_2d_{m}"] = stress_2d[m]
    _atomic_save_npz(Path(args.tmp_dir), WAVE16_ARCHIVE_PATH, **arch_kw)

    # Build 2pt_only (74 + 72 = 146-D) and 2pt+b2pt (248 + 72 = 320-D) data vectors
    d_2pt = np.concatenate([vecs_2d[:, :DIM_2D_2PT], vecs_3d], axis=1)
    d_b2 = np.concatenate([vecs_2d, vecs_3d], axis=1)

    th_moped = thetas[:, :8]  # S8, Om, log10_mc, theta_ej, A_IA, eta_IA, b1_0, b1_1
    th_2d = thetas[:, :2]
    th_4d = thetas[:, :4]

    # 3. Train matched 5-member RQ-NSF Flow ensembles (2D & 4D, 2pt_only vs 2pt+b2pt)
    fit_2d_2pt = _fit_flow_pair(
        d_2pt[tr_m], d_2pt[va_m], d_2pt[te_m], th_moped[tr_m], th_2d[tr_m], th_2d[va_m],
        SBI_PRIOR_BOUNDS_2D, n_2d_tot=DIM_2D_2PT, include_b2pt=False, seed=args.seed + 11,
    )
    fit_2d_b2 = _fit_flow_pair(
        d_b2[tr_m], d_b2[va_m], d_b2[te_m], th_moped[tr_m], th_2d[tr_m], th_2d[va_m],
        SBI_PRIOR_BOUNDS_2D, n_2d_tot=DIM_2D_TOTAL, include_b2pt=True, seed=args.seed + 22,
    )
    fit_4d_2pt = _fit_flow_pair(
        d_2pt[tr_m], d_2pt[va_m], d_2pt[te_m], th_moped[tr_m], th_4d[tr_m], th_4d[va_m],
        SBI_PRIOR_BOUNDS_4D, n_2d_tot=DIM_2D_2PT, include_b2pt=False, seed=args.seed + 33,
    )
    fit_4d_b2 = _fit_flow_pair(
        d_b2[tr_m], d_b2[va_m], d_b2[te_m], th_moped[tr_m], th_4d[tr_m], th_4d[va_m],
        SBI_PRIOR_BOUNDS_4D, n_2d_tot=DIM_2D_TOTAL, include_b2pt=True, seed=args.seed + 44,
    )

    # 4. Calibrate validation temperature (strictly zero test-set peeking!) and evaluate held-out TARP
    def _eval_tarp(fit_obj, th_va_t, th_te_t, pnames: tuple[str, ...], seed_off: int):
        cal_res = sm.calibrate_flow_temperature_tarp(
            fit_obj["flow"], fit_obj["x_va"], th_va_t,
            param_names=pnames,
            temp_grid=(0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15),
            n_samples=1000, max_epistemic_width=1.06, seed=args.seed + seed_off,
        )
        tau_star = float(cal_res["best_temperature"])
        s_raw = fit_obj["flow"].sample(fit_obj["x_te"], n_samples=1500, seed=args.seed + seed_off + 1, temperature=1.0)
        s_cal = fit_obj["flow"].sample(fit_obj["x_te"], n_samples=1500, seed=args.seed + seed_off + 2, temperature=tau_star)
        t_raw = sm.tarp_coverage_test(s_raw, th_te_t, seed=args.seed + seed_off + 3)
        t_cal = sm.tarp_coverage_test(s_cal, th_te_t, seed=args.seed + seed_off + 4)
        met_cal = sm.posterior_summary_metrics(s_cal, th_te_t, param_names=pnames)
        return tau_star, s_cal, t_raw, t_cal, met_cal["epistemic_width_ratio"]

    p2 = ("S_8", "Omega_m")
    p4 = ("S_8", "Omega_m", "log10_mc", "theta_ej")
    tau_2d_2pt, s_te_2d_2pt, tarp_2d_2pt_raw, tarp_2d_2pt_cal, ep_2d_2pt = _eval_tarp(fit_2d_2pt, th_2d[va_m], th_2d[te_m], p2, 100)
    tau_2d_b2, s_te_2d_b2, tarp_2d_b2_raw, tarp_2d_b2_cal, ep_2d_b2 = _eval_tarp(fit_2d_b2, th_2d[va_m], th_2d[te_m], p2, 200)
    tau_4d_2pt, s_te_4d_2pt, tarp_4d_2pt_raw, tarp_4d_2pt_cal, ep_4d_2pt = _eval_tarp(fit_4d_2pt, th_4d[va_m], th_4d[te_m], p4, 300)
    tau_4d_b2, s_te_4d_b2, tarp_4d_b2_raw, tarp_4d_b2_cal, ep_4d_b2 = _eval_tarp(fit_4d_b2, th_4d[va_m], th_4d[te_m], p4, 400)

    # 5. Epistemic width ratio on held-out test set (canonical median(sigma_post) / RMSE)
    epistemic = {
        "2d_2pt": ep_2d_2pt,
        "2d_b2pt": ep_2d_b2,
        "4d_2pt": ep_4d_2pt,
        "4d_b2pt": ep_4d_b2,
    }

    # 6. 2D & 4D FoM comparison on independent test set
    fom2_2pt, sig2_2pt = _compute_foms_nd(s_te_2d_2pt, (0, 1))
    fom2_b2, sig2_b2 = _compute_foms_nd(s_te_2d_b2, (0, 1))
    fom4_2pt, sig4_2pt = _compute_foms_nd(s_te_4d_2pt, (0, 1, 2, 3))
    fom4_b2, sig4_b2 = _compute_foms_nd(s_te_4d_b2, (0, 1, 2, 3))
    fom_cmp = {
        "fom_2d_2pt_median": float(np.median(fom2_2pt)),
        "fom_2d_b2pt_median": float(np.median(fom2_b2)),
        "fom_2d_gain_pct": float(100.0 * (np.median(fom2_b2) / np.median(fom2_2pt) - 1.0)),
        "fom_2d_ratio_median_per_mock": float(np.median(fom2_b2 / fom2_2pt)),
        "fom_4d_2pt_median": float(np.median(fom4_2pt)),
        "fom_4d_b2pt_median": float(np.median(fom4_b2)),
        "fom_4d_gain_pct": float(100.0 * (np.median(fom4_b2) / np.median(fom4_2pt) - 1.0)),
        "sigma_s8_2pt_median": float(np.median(sig2_2pt[:, 0])),
        "sigma_s8_b2pt_median": float(np.median(sig2_b2[:, 0])),
        "sigma_s8_change_pct": float(100.0 * (np.median(sig2_b2[:, 0]) / np.median(sig2_2pt[:, 0]) - 1.0)),
        "sigma_om_2pt_median": float(np.median(sig2_2pt[:, 1])),
        "sigma_om_b2pt_median": float(np.median(sig2_b2[:, 1])),
        "sigma_om_change_pct": float(100.0 * (np.median(sig2_b2[:, 1]) / np.median(sig2_2pt[:, 1]) - 1.0)),
        "sigma_mc_4d_2pt_median": float(np.median(sig4_2pt[:, 2])),
        "sigma_mc_4d_b2pt_median": float(np.median(sig4_b2[:, 2])),
        "sigma_tej_4d_2pt_median": float(np.median(sig4_2pt[:, 3])),
        "sigma_tej_4d_b2pt_median": float(np.median(sig4_b2[:, 3])),
    }

    # 7. Paired 40-LC CRN Stress Suite + MarginalSplineFlow flow_nll OOD Guard
    ood_flow = sm.MarginalSplineFlow.train(
        fit_4d_b2["x_tr"], fit_4d_b2["x_va"],
        n_layers=4, n_bins=6, hidden_dims=(32, 32), lr=2.5e-3, n_epochs=350, batch_size=128, seed=args.seed + 600,
    )
    truth_fid_4d = np.tile(np.array([FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], 13.8, 4.2]), (n_stress, 1))
    s_stress_b2_4d, s_stress_2p_4d, nll_b2_4d = {}, {}, {}
    for m in STRESS_MODES:
        dm_2pt = np.concatenate([stress_2d[m][:, :DIM_2D_2PT], stress_3d], axis=1)
        dm_b2 = np.concatenate([stress_2d[m], stress_3d], axis=1)
        xm_2pt = fit_4d_2pt["fe"](dm_2pt)
        xm_b2 = fit_4d_b2["fe"](dm_b2)
        s_stress_2p_4d[m] = fit_4d_2pt["flow"].sample(xm_2pt, n_samples=1500, seed=args.seed + 700, temperature=tau_4d_2pt)
        s_stress_b2_4d[m] = fit_4d_b2["flow"].sample(xm_b2, n_samples=1500, seed=args.seed + 701, temperature=tau_4d_b2)
        # Marginal flow_nll OOD score: -log p(x)
        nll_b2_4d[m] = -np.asarray(ood_flow.log_prob(xm_b2), dtype=np.float64)

    def _auroc_tpr(scores_ood: np.ndarray, scores_ref: np.ndarray) -> tuple[float, float]:
        # Mann-Whitney U AUROC & TPR at 5% FPR on reference
        auroc = float(np.mean(scores_ood[:, None] > scores_ref[None, :]) + 0.5 * np.mean(scores_ood[:, None] == scores_ref[None, :]))
        thr95 = float(np.quantile(scores_ref, 0.95))
        tpr05 = float(np.mean(scores_ood > thr95))
        return auroc, tpr05

    nll_ref_fid = nll_b2_4d["baryonify_fiducial"]
    stress_closure = {}
    for m in STRESS_MODES:
        tr_m_4d = truth_fid_4d.copy()
        if m in BARYON_TRUTHS:
            tr_m_4d[:, 2] = BARYON_TRUTHS[m][0]
            tr_m_4d[:, 3] = BARYON_TRUTHS[m][1]
        auroc_fid, tpr_fid = _auroc_tpr(nll_b2_4d[m], nll_ref_fid)
        ref_key = "dmo_nla_pgd_on" if m in ("dmo_nla_pgd_on", "pgd_off_dmo_nla") else "baryonify_fiducial"
        stress_closure[m] = {
            "label": STRESS_LABELS[m],
            "b2pt_4d": {
                "bias": _summarize_bias(s_stress_b2_4d[m], tr_m_4d, ("S_8", "Omega_m", "log10_mc", "theta_ej")),
                "crn_shift_vs_ref": _summarize_crn_shift(s_stress_b2_4d[m], s_stress_b2_4d[ref_key], ("S_8", "Omega_m", "log10_mc", "theta_ej")),
                "hpd_2d": _empirical_hpd_coverage(s_stress_b2_4d[m], tr_m_4d, dim=2),
                "hpd_4d": _empirical_hpd_coverage(s_stress_b2_4d[m], tr_m_4d, dim=4),
            },
            "2pt_4d": {
                "bias": _summarize_bias(s_stress_2p_4d[m], tr_m_4d, ("S_8", "Omega_m", "log10_mc", "theta_ej")),
                "crn_shift_vs_ref": _summarize_crn_shift(s_stress_2p_4d[m], s_stress_2p_4d[ref_key], ("S_8", "Omega_m", "log10_mc", "theta_ej")),
                "hpd_2d": _empirical_hpd_coverage(s_stress_2p_4d[m], tr_m_4d, dim=2),
            },
            "ood_guard": {
                "mean_flow_nll": float(np.mean(nll_b2_4d[m])),
                "flow_nll_auroc_vs_fid": auroc_fid,
                "flow_nll_tpr_at_5pct_vs_fid": tpr_fid,
            },
        }

    # Load pilot benchmark if present
    pilot_bench = json.loads(PILOT_BENCHMARK_JSON_PATH.read_text()) if PILOT_BENCHMARK_JSON_PATH.exists() else {}

    def _tarp_summary(td: dict, tau: float) -> dict:
        return {
            "tau_star": tau,
            "ecp_68": float(td["ecp_68"]),
            "ecp_95": float(td["ecp_95"]),
            "iae": float(td["integrated_abs_error"]),
            "ks_p": float(td["ks_pvalue"]),
        }

    results = {
        "metadata": {
            "wave": "River 3 Wave 16",
            "narcissus_base": "d9ad857 (incl. 12c1411 PGD sub-grid matter + fields.baryonify)",
            "zero_real_unions_shear": True,
            "euclid_dr1_only": True,
            "nside": int(args.nside),
            "n_part": int(args.n_part),
            "box_mpc": float(args.box_mpc),
            "n_shells": int(args.n_shells),
            "epsilon_max_uniform": 12.0,
            "pgd_prior": {
                "alpha_fid": PGD_PRIOR.alpha_fid,
                "mu_fid": PGD_PRIOR.mu_fid,
                "k_l_fid": PGD_PRIOR.k_l_fid,
                "k_s_fid": PGD_PRIOR.k_s_fid,
                "alpha_scale_bounds": list(PGD_PRIOR.alpha_scale_bounds),
                "mu_bounds": list(PGD_PRIOR.mu_bounds),
            },
            "halo_ia_prior_burst23": {
                "a_s_eff_bounds": list(HALO_IA_PRIOR.a_s_eff_bounds),
                "f_red": HALO_IA_PRIOR.f_red,
                "f_sat": HALO_IA_PRIOR.f_sat,
            },
        },
        "counts": {
            "n_train": n_tr,
            "n_val": n_va,
            "n_test": n_te,
            "n_total": int(vecs_2d.shape[0]),
            "n_train_lc": int(len(set(lc_ids[tr_m]))),
            "n_val_lc": int(len(set(lc_ids[va_m]))),
            "n_test_lc": int(len(set(lc_ids[te_m]))),
            "n_stress_lc": n_stress,
        },
        "gpu_pilot_benchmark": pilot_bench,
        "tarp": {
            "2d_2pt_raw": _tarp_summary(tarp_2d_2pt_raw, 1.0),
            "2d_2pt_cal": _tarp_summary(tarp_2d_2pt_cal, tau_2d_2pt),
            "2d_b2pt_raw": _tarp_summary(tarp_2d_b2_raw, 1.0),
            "2d_b2pt_cal": _tarp_summary(tarp_2d_b2_cal, tau_2d_b2),
            "4d_2pt_raw": _tarp_summary(tarp_4d_2pt_raw, 1.0),
            "4d_2pt_cal": _tarp_summary(tarp_4d_2pt_cal, tau_4d_2pt),
            "4d_b2pt_raw": _tarp_summary(tarp_4d_b2_raw, 1.0),
            "4d_b2pt_cal": _tarp_summary(tarp_4d_b2_cal, tau_4d_b2),
        },
        "epistemic_width": epistemic,
        "fom_comparison": fom_cmp,
        "stress_closure": stress_closure,
    }

    plot_data = {
        "tarp_2d_2pt": tarp_2d_2pt_cal,
        "tarp_2d_b2pt": tarp_2d_b2_cal,
        "tarp_4d_2pt": tarp_4d_2pt_cal,
        "tarp_4d_b2pt": tarp_4d_b2_cal,
    }
    fig_paths = _make_figures(results, plot_data, Path(args.fig_dir))
    results["figures"] = fig_paths

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[ANALYZE] Wrote {out_json} and {len(fig_paths)} figures in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("pilot", "prep", "train_shard", "stress_shard", "analyze"), required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=8)
    p.add_argument("--shard-prefix", type=str, default="train_shard")
    p.add_argument("--lc-start", type=int, default=0)
    p.add_argument("--lc-end", type=int, default=-1)
    p.add_argument("--n-train-lc", type=int, default=120)
    p.add_argument("--k-train", type=int, default=10)
    p.add_argument("--n-val-lc", type=int, default=20)
    p.add_argument("--k-val", type=int, default=8)
    p.add_argument("--n-test-lc", type=int, default=80)
    p.add_argument("--k-test", type=int, default=1)
    p.add_argument("--stress-per-shard", type=int, default=10)
    p.add_argument("--n-stress", type=int, default=40)
    p.add_argument("--stress-indices", type=str, default="")
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=900.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--nthreads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--shard-dir", type=str, default="/project/6001537/cmurray/holiday_watershed/data/r3_w16_shards")
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument(
        "--out-json",
        type=str,
        default="/project/6001537/cmurray/holiday_watershed/data/r3_w16_gpu_pgd_baryonify_halo_ia_sbi_summary.json",
    )
    p.add_argument("--fig-dir", type=str, default="/project/6001537/cmurray/holiday_watershed/figures")
    args = p.parse_args()

    if args.mode == "pilot":
        run_pilot(args)
    elif args.mode == "prep":
        run_prep(args)
    elif args.mode == "train_shard":
        run_train_shard(args)
    elif args.mode == "stress_shard":
        run_stress_shard(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()
