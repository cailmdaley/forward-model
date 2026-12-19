#!/usr/bin/env python3
"""River 3 Wave 13: Real-Sky Balrog genshear vs metacal, Empirical MegaCam Chromatic PSF & 2-Param Baryon SBI Mirror.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections
and River 1 Wave 9 / Delta Burst 12-14 strictly Euclid DR1-only calibration summaries;
zero real galaxy shear is ever read, computed, or plotted).

Extends River 3 Wave 12 (`nside=1024`, `ell <= 2000`, `theta >= 1.8'` + differentiable
wavelet L1-norm) across two unified pillars:
  - Pillar A: Ingests River 1 Wave 9's 27k-pair real-sky Balrog `gs_0.4_smooth` vs
    `mcal_0.707` blend & shape-noise calibration (`r1_w9_coshear_real_sky_balrog_summary.json`,
    strictly Euclid DR1-only, zero Q1) and Delta Burst 12/14's empirical MegaCam
    `alpha_eff = -0.4293` chromatic PSF residual (`uncorrected`, `uncorrected_high_b`,
    `naive_1color`, `tomo_2color`) on paired CRN `nside=1024` N-body lightcones.
  - Pillar B: Extends the 16-nuisance simulator to a 17-nuisance 2-parameter flexible
    baryon profile `(A_bar, log10 k_bar)` to close Wave 12's `baryon_profile_shape_misspec`
    (`k_bar=0.70, bar_power=3.5, A_bar=0.65`) and an out-of-family hydro-like rebound
    stress profile (`baryon_hydro_oof`), while preserving clean 2D TARP coverage and
    quantifying exact `sigma(S_8)` & FoM trade-offs against `2pt_only` and 1-param `A_bar`.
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

# --- Strictly Blinded Paths (mask + shape-noise variance + synthetic Balrog ONLY) ---
MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
R1_W9_BALROG_JSON_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w9_coshear_real_sky_balrog_summary.json"
)
REUSABLE_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w13_balrog_chromatic_2param_baryon_sbi.npz"
)

# --- Survey & Observable Configuration (High-Res nside=1024) ---
N_SRC_BINS = 3
N_LENS_BINS = 2
THETA_SCALES = (1.8, 4.0, 8.0, 16.0)
N_SCALES = len(THETA_SCALES)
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

DIM_2D_2PT = 74   # 42 kk + 8 gg + 24 gk
DIM_2D_TOTAL = 248
DIM_3D_TOTAL = 4 * N_K_3D  # 72

# 2-Parameter Flexible Baryon Prior (A_bar, log10 k_bar [h/Mpc])
K_BAR_FID_HMPC = 0.25
LOG10_K_BAR_FID = math.log10(K_BAR_FID_HMPC)  # -0.60206
BAR_POWER_FID = 2.0
A_BAR_BOUNDS = (0.0, 0.80)
LOG10_K_BAR_BOUNDS = (-0.80, 0.10)  # k_bar in [0.158, 1.259] h/Mpc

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
    "A_bar": 0.35,
    "log10_k_bar": -0.45,
    "alpha_b2": 0.75,
    "alpha_blend": 1.00,
}

LENS_BINS_SPEC = [
    {"name": "desi_bgs_lowz", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2_ref": 0.60, "bs2_ref": -0.20, "nbar_3d": 4.0e-4},
    {"name": "desi_lrg_midz", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.85, "b2_ref": 0.85, "bs2_ref": -0.35, "nbar_3d": 3.0e-4},
]

SBI_PRIOR_BOUNDS_2D = ((0.70, 0.88), (0.24, 0.40))
SBI_PRIOR_BOUNDS_4D = ((0.70, 0.88), (0.24, 0.40), A_BAR_BOUNDS, LOG10_K_BAR_BOUNDS)

# Chromatic PSF CRN modes (evaluated on identical 100 lightcones = shard 0 of stress_suite)
CHROM_MODES = ("none", "uncorrected", "uncorrected_high_b", "naive_1color", "tomo_2color")
# Non-chromatic stress modes (100 lightcones each = shards 1, 2, 3 of stress_suite)
BARYON_PSF_STRESS_MODES = (
    "baryon_profile_shape_misspec",
    "baryon_hydro_oof",
    "megacam_sparse_psf",
)
N_PER_STRESS = 100
N_STRESS_LIGHTCONES = 4 * N_PER_STRESS  # 100 CRN chromatic + 3x100 stress = 400 PM lightcones

# Parameter columns (20 total: 2 cosmo + 17 nuisances for gs + paired alpha_blend_mcal):
# 0:S_8, 1:Omega_m, 2:A_IA, 3:eta_IA, 4:b1_0, 5:b1_1, 6:c_m, 7:c_n, 8:c_m2, 9:c_n2,
# 10..12:dz_src_0..2, 13..14:dz_lens_0..1, 15:A_bar, 16:log10_k_bar, 17:alpha_b2,
# 18:alpha_blend_gs, 19:alpha_blend_mcal
NUIS17_PARAM_NAMES = (
    "S_8", "Omega_m",
    "A_IA", "eta_IA", "b1_0", "b1_1",
    "c_m", "c_n", "c_m2", "c_n2",
    "dz_src_0", "dz_src_1", "dz_src_2",
    "dz_lens_0", "dz_lens_1",
    "A_bar", "log10_k_bar", "alpha_b2",
    "alpha_blend_gs", "alpha_blend_mcal",
)

# Wave 12 1-parameter A_bar (fixed k_bar=0.25, p=2.0) published reference
WAVE12_1PARAM_REF = {
    "baryon_shape_misspec_s8_bias_sigma": 1.83,
    "baryon_shape_misspec_om_bias_sigma": -1.36,
    "baryon_shape_misspec_probe_tension_auroc": 0.813,
    "tarp_ecp_68": 0.680,
    "tarp_ecp_95": 0.952,
    "tarp_iae": 0.0036,
    "tarp_ks_p": 0.251,
}


def make_cosmo(s8: float, om: float, h: float, ns: float, w0: float, mnu: float) -> theory.Cosmology:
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
    out = np.zeros_like(nz_bins, dtype=np.float64)
    for b in range(nz_bins.shape[0]):
        shifted = np.interp(z_grid - float(dz_vec[b]), z_grid, nz_bins[b], left=0.0, right=0.0)
        area = float(np.trapezoid(shifted, z_grid))
        out[b] = shifted / max(area, 1e-12)
    return out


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
    """Compute the 248-D nside=1024 2D mock vector reusing alms (optionally reusing lens alms_g)."""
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
    out = np.concatenate([v_kk, v_gg, v_gk, v_pk, v_l1, v_pdf, v_st, v_cross])
    assert out.shape == (DIM_2D_TOTAL,)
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


def _sample_nuis17_thetas(
    rng: np.random.Generator,
    cosmo_pts: np.ndarray,
    balrog_cal: dict,
    bp_gs: sm.EuclidDR1BlendPrior,
    bp_mc: sm.EuclidDR1BlendPrior,
    *,
    a_bar_override: np.ndarray | None = None,
    log10_kbar_override: np.ndarray | None = None,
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
    log10_kbar = (
        rng.uniform(LOG10_K_BAR_BOUNDS[0], LOG10_K_BAR_BOUNDS[1], size=n_tot)
        if log10_kbar_override is None
        else np.asarray(log10_kbar_override, dtype=np.float64)
    )
    alpha_b2 = np.clip(rng.normal(0.75, 0.50, size=n_tot), -0.50, 2.00)
    alpha_blend_gs = bp_gs.sample_alpha(rng, n_tot)
    alpha_blend_mc = bp_mc.sample_alpha(rng, n_tot)
    return np.column_stack([
        cosmo_pts, a_ia, eta_ia, b1_0, b1_1, c_m, c_n, c_m2, c_n2,
        dz_src, dz_lens, a_bar, log10_kbar, alpha_b2, alpha_blend_gs, alpha_blend_mc,
    ])


def _load_balrog_priors() -> tuple[sm.EuclidDR1BlendPrior, sm.EuclidDR1BlendPrior]:
    if R1_W9_BALROG_JSON_PATH.exists():
        bp_gs = sm.EuclidDR1BlendPrior.from_balrog_summary(
            R1_W9_BALROG_JSON_PATH, estimator="genshear", ref_estimator="mcal_0.707"
        )
        bp_mc = sm.EuclidDR1BlendPrior.from_balrog_summary(
            R1_W9_BALROG_JSON_PATH, estimator="metacal", ref_estimator="mcal_0.707"
        )
    else:
        bp_gs = sm.EuclidDR1BlendPrior.from_estimator("genshear", ref_estimator="mcal_0.707")
        bp_mc = sm.EuclidDR1BlendPrior.from_estimator("metacal", ref_estimator="mcal_0.707")
    return bp_gs, bp_mc


def run_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)
    n_train, n_val, n_test = int(args.n_train), int(args.n_val), int(args.n_test)

    bp_gs, bp_mc = _load_balrog_priors()
    print(f"[PREP] Loaded R1 W9 Euclid DR1-only Balrog priors:")
    print(f"       gs_0.4_smooth: dm={bp_gs.dm_fid_bins}, alpha_std={bp_gs.alpha_std:.4f}, noise_scale={bp_gs.noise_scale_bins}")
    print(f"       mcal_0.707   : dm={bp_mc.dm_fid_bins}, alpha_std={bp_mc.alpha_std:.4f}, noise_scale={bp_mc.noise_scale_bins}")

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
        k_bar_hmpc=10.0 ** FIDUCIAL_THETA["log10_k_bar"], bar_power=BAR_POWER_FID,
        nside=nside, lmax=lmax, nthreads=args.nthreads,
    )
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 999)
    g1_c0, g2_c0 = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    u1_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
    u2_c = rng_cal.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

    npix = hp.nside2npix(nside)
    fp_j = jnp.asarray(fp_lo, dtype=jnp.int32)
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    ell_idx_cal, _ = hp.Alm.getlm(lmax)

    def _measure_sigma_refs(bp: sm.EuclidDR1BlendPrior) -> np.ndarray:
        g1_b, g2_b = bp.apply_to_shear(g1_c0, g2_c0, 1.0)
        ns = np.asarray(bp.noise_scale_bins, dtype=np.float64)[:, None]
        sr = np.zeros((N_SRC_BINS, N_SCALES), dtype=np.float64)
        for b in range(N_SRC_BINS):
            q = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(QSIGN * jnp.asarray(g1_b[b, fp_lo] + ns[b] * u1_c[b]))
            u = jnp.zeros(npix, dtype=jnp.float64).at[fp_j].set(USIGN * jnp.asarray(g2_b[b, fp_lo] + ns[b] * u2_c[b]))
            ke_b = beyond2pt.shear_to_kappa_e(q, u, nside=nside, lmax=lmax, nthreads=args.nthreads)
            alm_b = sht.map2alm(ke_b * mask_src_j, lmax=lmax, spin=0, nthreads=args.nthreads)
            for s_idx, th in enumerate(THETA_SCALES):
                bm = beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0)
                sm_map = sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
                sr[b, s_idx] = float(jnp.std(sm_map[int_pix]))
        return sr

    sigma_refs_gs = _measure_sigma_refs(bp_gs)
    sigma_refs_mc = _measure_sigma_refs(bp_mc)

    # 1) 17-nuisance 2-param baryon suite: 4D Sobol over (S_8, Omega_m, A_bar, log10 k_bar)
    lo4 = np.array([b[0] for b in SBI_PRIOR_BOUNDS_4D], dtype=np.float64)
    hi4 = np.array([b[1] for b in SBI_PRIOR_BOUNDS_4D], dtype=np.float64)
    sampler_4d = qmc.Sobol(d=4, scramble=True, seed=args.seed + 13026)
    u_tv = sampler_4d.random(n_train + n_val)
    rng_nuis = np.random.default_rng(args.seed + 13027)
    u_tv = u_tv[rng_nuis.permutation(u_tv.shape[0])]
    u_te = rng_nuis.uniform(0.0, 1.0, size=(n_test, 4))
    pts4 = lo4[None, :] + np.concatenate([u_tv, u_te], axis=0) * (hi4 - lo4)[None, :]
    nuis_suite_thetas = _sample_nuis17_thetas(
        rng_nuis, pts4[:, :2], balrog_cal, bp_gs, bp_mc,
        a_bar_override=pts4[:, 2], log10_kbar_override=pts4[:, 3],
    )

    # 2) Stress suite (400 PM lightcones):
    #    [0:100]   CRN chromatic PSF lightcones (evaluated under all 5 CHROM_MODES)
    #    [100:200] baryon_profile_shape_misspec (A_bar=0.65, k_bar=0.70, bar_power=3.5)
    #    [200:300] baryon_hydro_oof (A_bar=0.55, k_bar=0.45, bar_power=2.6, bar_rebound=0.40, k_reb=2.2)
    #    [300:400] megacam_sparse_psf (OOD sanity check)
    rng_st = np.random.default_rng(args.seed + 17026)
    lo_m = np.array([0.72, 0.255], dtype=np.float64)
    hi_m = np.array([0.86, 0.375], dtype=np.float64)
    cosmo_st = lo_m[None, :] + rng_st.uniform(0.0, 1.0, size=(N_STRESS_LIGHTCONES, 2)) * (hi_m - lo_m)[None, :]
    stress_thetas = _sample_nuis17_thetas(rng_st, cosmo_st, balrog_cal, bp_gs, bp_mc)
    # Override baryon params for specific stress blocks
    stress_thetas[100:200, 15] = 0.65
    stress_thetas[100:200, 16] = math.log10(0.70)
    stress_thetas[200:300, 15] = 0.55
    stress_thetas[200:300, 16] = math.log10(0.45)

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
        sigma_refs_gs=sigma_refs_gs,
        sigma_refs_mc=sigma_refs_mc,
        fg_std=np.asarray(fg_std),
        area_unions=np.asarray(area_unions),
        area_overlap=np.asarray(area_overlap),
        balrog_cal_json=np.asarray(json.dumps(balrog_cal)),
        nuis_suite_thetas=nuis_suite_thetas,
        stress_thetas=stress_thetas,
        n_train=np.asarray(n_train),
        n_val=np.asarray(n_val),
        n_test=np.asarray(n_test),
    )
    print(
        f"[PREP] Saved {Path(args.shard_dir) / 'prep.npz'} | nside={nside}, fp={fp_lo.size}, "
        f"n_nuis={n_train}+{n_val}+{n_test}, n_stress_lc={N_STRESS_LIGHTCONES} ({time.time() - t0:.1f}s)"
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
    sigma_refs_gs = prep["sigma_refs_gs"]
    sigma_refs_mc = prep["sigma_refs_mc"]
    fg_std = float(prep["fg_std"])

    bp_gs, bp_mc = _load_balrog_priors()
    ns_gs = np.asarray(bp_gs.noise_scale_bins, dtype=np.float64)[:, None]
    ns_mc = np.asarray(bp_mc.noise_scale_bins, dtype=np.float64)[:, None]
    chrom_models = {m: sm.MegaCamChromaticPSFResidual.from_mode(m) for m in CHROM_MODES}

    if suite == "nuis_suite":
        thetas_all = prep["nuis_suite_thetas"]
        seed_base = 13_000_000
    elif suite == "stress_suite":
        thetas_all = prep["stress_thetas"]
        seed_base = 14_000_000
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
    vecs_3d = np.zeros((n_loc, DIM_3D_TOTAL), dtype=np.float64)
    if suite == "nuis_suite":
        vecs_2d_gs = np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64)
        vecs_2d_mc = np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64)
    else:
        is_chrom_shard = (i1 <= N_PER_STRESS)
        assert is_chrom_shard or (i0 >= N_PER_STRESS), (
            f"Stress shard [{i0}:{i1}] straddles N_PER_STRESS={N_PER_STRESS}; choose n_per_shard dividing {N_PER_STRESS}"
        )
        if is_chrom_shard:
            vecs_2d_chrom = {m: np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64) for m in CHROM_MODES}
        else:
            vecs_2d_st = np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64)

    for loc_i in range(n_loc):
        g_idx = i0 + loc_i
        row = thetas_loc[loc_i]
        s8_i, om_i = float(row[0]), float(row[1])
        sig8_i = s8_i / math.sqrt(om_i / 0.3)
        c_i = make_cosmo(s8_i, om_i, FIDUCIAL_THETA["h"], FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"])
        a_ia_i, eta_ia_i = float(row[2]), float(row[3])
        b1_0_i, b1_1_i = float(row[4]), float(row[5])
        cm_i, cn_i, cm2_i, cn2_i = float(row[6]), float(row[7]), float(row[8]), float(row[9])
        nz_src_i = shift_nz_bins(z_grid, nz_src_fid, row[10:13])
        nz_lens_i = shift_nz_bins(z_grid, nz_lens_fid, row[13:15])
        a_bar_i = float(row[15])
        k_bar_i = 10.0 ** float(row[16])
        alpha_b2_i = float(row[17])
        alpha_blend_gs_i = float(row[18])
        alpha_blend_mc_i = float(row[19])

        # Determine baryon profile shape for stress blocks
        p_bar_use, bar_reb_use, k_reb_use = BAR_POWER_FID, 0.0, 2.5
        if suite == "stress_suite":
            if 100 <= g_idx < 200:
                p_bar_use = 3.5  # Wave 12 baryon_profile_shape_misspec (k_bar=0.70, p=3.5, A_bar=0.65)
            elif 200 <= g_idx < 300:
                p_bar_use, bar_reb_use, k_reb_use = 2.6, 0.40, 2.2  # out-of-family hydro rebound

        lat = jax.random.normal(jax.random.key(args.seed + seed_base + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sk0 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx + 1)

        shells, pk3d_vec = _run_pm_unified(
            lat, jnp.asarray(om_i), jnp.asarray(sig8_i),
            jnp.asarray(b1_0_i), jnp.asarray(b1_1_i), jnp.asarray(alpha_b2_i), sk0, sk1,
        )

        kap, fg = beyond2pt.nbody_tomographic_convergence(
            c_i, shells, chi_edges, z_grid, nz_src_i,
            a_ia=a_ia_i, eta_ia=eta_ia_i, a_bar=a_bar_i,
            k_bar_hmpc=k_bar_i, bar_power=p_bar_use,
            bar_rebound=bar_reb_use, k_rebound_hmpc=k_reb_use,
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

        rng = np.random.default_rng(args.seed + seed_base + 600_000 + g_idx)
        u1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        u2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

        dg_obs = np.asarray(dg, dtype=np.float64).copy()
        for lb in range(N_LENS_BINS):
            noise_l = np.zeros(npix, dtype=np.float64)
            noise_l[lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)
            dg_obs[lb] += noise_l

        # Precompute lens alms once per lightcone (reused across paired estimators / chromatic modes!)
        alms_g = [
            sht.map2alm(jnp.asarray(dg_obs[lb], dtype=jnp.float64) * mask_lens_j, lmax=lmax, spin=0, nthreads=args.nthreads)
            for lb in range(N_LENS_BINS)
        ]

        cr = beyond2pt.BalrogCrowdingParams(c_m=cm_i, c_n=cn_i, c_m2=cm2_i, c_n2=cn2_i)
        fg_fp = np.asarray(fg[fp_lo], dtype=np.float64)

        if suite == "nuis_suite":
            # Paired CRN evaluation: gs_0.4_smooth AND mcal_0.707 on the exact same lightcone!
            g1_gs, g2_gs = bp_gs.apply_to_shear(g1[:, fp_lo], g2[:, fp_lo], alpha_blend_gs_i)
            e1_gs_j, e2_gs_j = beyond2pt.apply_balrog_crowding(
                jnp.asarray(g1_gs), jnp.asarray(g2_gs),
                jnp.asarray(ns_gs * u1), jnp.asarray(ns_gs * u2),
                jnp.asarray(fg_fp), cr, crowding_std=fg_std,
            )
            vecs_2d_gs[loc_i] = measure_2d_vector_highres(
                np.asarray(e1_gs_j, dtype=np.float64), np.asarray(e2_gs_j, dtype=np.float64),
                dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
                mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
                nbrs_j=nbrs_j, sigma_refs=sigma_refs_gs, beams_dog=beams_dog,
                ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
                peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
                alms_g_precomp=alms_g, nthreads=args.nthreads,
            )

            g1_mc, g2_mc = bp_mc.apply_to_shear(g1[:, fp_lo], g2[:, fp_lo], alpha_blend_mc_i)
            e1_mc_j, e2_mc_j = beyond2pt.apply_balrog_crowding(
                jnp.asarray(g1_mc), jnp.asarray(g2_mc),
                jnp.asarray(ns_mc * u1), jnp.asarray(ns_mc * u2),
                jnp.asarray(fg_fp), cr, crowding_std=fg_std,
            )
            vecs_2d_mc[loc_i] = measure_2d_vector_highres(
                np.asarray(e1_mc_j, dtype=np.float64), np.asarray(e2_mc_j, dtype=np.float64),
                dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
                mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
                nbrs_j=nbrs_j, sigma_refs=sigma_refs_mc, beams_dog=beams_dog,
                ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
                peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
                alms_g_precomp=alms_g, nthreads=args.nthreads,
            )
        else:
            g1_gs, g2_gs = bp_gs.apply_to_shear(g1[:, fp_lo], g2[:, fp_lo], alpha_blend_gs_i)
            if is_chrom_shard:
                for cmode in CHROM_MODES:
                    g1_c, g2_c = chrom_models[cmode].apply_to_shear(g1_gs, g2_gs)
                    e1_j, e2_j = beyond2pt.apply_balrog_crowding(
                        jnp.asarray(g1_c), jnp.asarray(g2_c),
                        jnp.asarray(ns_gs * u1), jnp.asarray(ns_gs * u2),
                        jnp.asarray(fg_fp), cr, crowding_std=fg_std,
                    )
                    vecs_2d_chrom[cmode][loc_i] = measure_2d_vector_highres(
                        np.asarray(e1_j, dtype=np.float64), np.asarray(e2_j, dtype=np.float64),
                        dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
                        mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
                        nbrs_j=nbrs_j, sigma_refs=sigma_refs_gs, beams_dog=beams_dog,
                        ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
                        peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
                        alms_g_precomp=alms_g, nthreads=args.nthreads,
                    )
            else:
                e1_j, e2_j = beyond2pt.apply_balrog_crowding(
                    jnp.asarray(g1_gs), jnp.asarray(g2_gs),
                    jnp.asarray(ns_gs * u1), jnp.asarray(ns_gs * u2),
                    jnp.asarray(fg_fp), cr, crowding_std=fg_std,
                )
                e1_fp, e2_fp = np.asarray(e1_j, dtype=np.float64), np.asarray(e2_j, dtype=np.float64)
                if 300 <= g_idx < 400:
                    e1_fp, e2_fp = inject_megacam_sparse_psf_residual(
                        e1_fp, e2_fp, fg_fp, fg_std,
                        fp_lo=fp_lo, nside=nside, lmax=lmax, nthreads=args.nthreads, rng=rng, sigma_psf=0.0085,
                    )
                vecs_2d_st[loc_i] = measure_2d_vector_highres(
                    e1_fp, e2_fp, dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
                    mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix_j=int_pix_j,
                    nbrs_j=nbrs_j, sigma_refs=sigma_refs_gs, beams_dog=beams_dog,
                    ell_idx_arr=ell_idx_arr, m_weight_j=m_weight_j,
                    peak_edges_j=peak_edges_j, l1_edges_j=l1_edges_j, pdf_edges_j=pdf_edges_j,
                    alms_g_precomp=alms_g, nthreads=args.nthreads,
                )

        vecs_3d[loc_i] = np.asarray(pk3d_vec, dtype=np.float64)
        if loc_i == 0 or (loc_i + 1) % 5 == 0 or (loc_i + 1) == n_loc:
            print(f"[{suite.upper()} shard {shard_id:03d}] {loc_i + 1}/{n_loc} ({time.time() - t0:.1f}s)")

    out_path = shard_dir / f"{suite}_shard_{shard_id:03d}.npz"
    if suite == "nuis_suite":
        _atomic_save_npz(
            Path(args.tmp_dir), out_path,
            thetas=thetas_loc, vecs_2d_gs=vecs_2d_gs, vecs_2d_mc=vecs_2d_mc, vecs_3d=vecs_3d,
        )
    elif is_chrom_shard:
        save_kw = {"thetas": thetas_loc, "vecs_3d": vecs_3d}
        for cmode in CHROM_MODES:
            save_kw[f"vecs_2d_{cmode}"] = vecs_2d_chrom[cmode]
        _atomic_save_npz(Path(args.tmp_dir), out_path, **save_kw)
    else:
        _atomic_save_npz(
            Path(args.tmp_dir), out_path,
            thetas=thetas_loc, vecs_2d=vecs_2d_st, vecs_3d=vecs_3d,
        )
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


def _compute_foms_2d(samps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_m = samps.shape[0]
    foms = np.zeros(n_m)
    sig_s8 = np.zeros(n_m)
    sig_om = np.zeros(n_m)
    for i in range(n_m):
        c = np.cov(samps[i, :, :2], rowvar=False)
        sig_s8[i] = math.sqrt(max(c[0, 0], 1e-30))
        sig_om[i] = math.sqrt(max(c[1, 1], 1e-30))
        foms[i] = 1.0 / math.sqrt(max(float(np.linalg.det(c)), 1e-30))
    return foms, sig_s8, sig_om


def _summarize_bias(samps: np.ndarray, truth: np.ndarray, names: tuple[str, ...]) -> dict:
    means = np.mean(samps, axis=1)
    stds = np.maximum(np.std(samps, axis=1, ddof=1), 1e-12)
    z = (means - truth) / stds
    out = {}
    for j, nm in enumerate(names):
        out[nm] = {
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


def _fit_flow_pair(
    d_tr: np.ndarray,
    d_va: np.ndarray,
    d_te: np.ndarray,
    th_moped_tr: np.ndarray,
    th_target_tr: np.ndarray,
    th_target_va: np.ndarray,
    prior_bounds: tuple[tuple[float, float], ...],
    *,
    include_b2pt: bool,
    seed: int,
    n_ensemble: int = 5,
    n_epochs: int = 450,
) -> dict:
    """Fit MOPED + ConditionalSplineFlowEnsemble strictly on train+val (zero test-set peeking)."""
    comp = sm.fit_multiparam_moped_compressor(th_moped_tr, d_tr, degree=2, ridge=1e-3, lw_shrink=0.05)
    d_mean = np.mean(d_tr, axis=0)
    std_ref = np.maximum(np.std(d_tr, axis=0, ddof=1), 1e-12)
    n_2d_tot = DIM_2D_TOTAL if include_b2pt else DIM_2D_2PT

    def _fe(d_arr: np.ndarray) -> np.ndarray:
        return _extract_probe_features(
            d_arr, d_mean, comp["b_moped"], std_ref,
            n_kk=42, n_2pt_2d=DIM_2D_2PT, n_2d_tot=n_2d_tot, include_b2pt=include_b2pt,
        )

    x_tr, x_va, x_te = _fe(d_tr), _fe(d_va), _fe(d_te)
    flow = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_target_tr, x_va, th_target_va, prior_bounds,
        n_ensemble=n_ensemble, n_layers=4, n_bins=8, hidden_dims=(48, 48),
        n_epochs=n_epochs, batch_size=128, lr=1.5e-3, weight_decay=2e-3,
        patience=55, use_logit_prior=True, seed=seed,
    )
    val_nll = float(-np.mean(flow.log_prob(x_va, th_target_va)))
    return {
        "flow": flow,
        "fe": _fe,
        "x_tr": x_tr,
        "x_va": x_va,
        "x_te": x_te,
        "val_nll": val_nll,
        "fisher_preserved_frac": comp["fisher_preserved_frac"].tolist(),
    }


def _make_figures(results: dict, plot_data: dict, fig_dir: Path) -> list[str]:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.0,
        "figure.dpi": 180,
    })
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_paths = []

    # ------------------------------------------------------------------
    # Figure 1: Pillar A — genshear vs metacal Real-Sky Balrog & Chromatic PSF Cosmology Impact
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))

    # Panel A: Paired CRN Chromatic PSF cosmology shifts (S_8, Omega_m, A_bar)
    ax = axes[0]
    cm_order = ("uncorrected", "uncorrected_high_b", "naive_1color", "tomo_2color")
    cm_labels = ["Uncorrected\nAll |b|", "Uncorrected\nHigh |b|", "Naive 1-Color\nδT(g-r)", "Tomo 2-Color\nδT(g-r,r-i|Sb)"]
    x = np.arange(len(cm_order))
    w = 0.25
    crn_ch = results["pillarA_chromatic_psf"]["crn_shifts_4d"]
    s8_sh = [crn_ch[m]["S_8"]["crn_shift_sigma"] for m in cm_order]
    s8_se = [crn_ch[m]["S_8"]["crn_shift_se_sigma"] for m in cm_order]
    om_sh = [crn_ch[m]["Omega_m"]["crn_shift_sigma"] for m in cm_order]
    om_se = [crn_ch[m]["Omega_m"]["crn_shift_se_sigma"] for m in cm_order]
    ab_sh = [crn_ch[m]["A_bar"]["crn_shift_sigma"] for m in cm_order]
    ab_se = [crn_ch[m]["A_bar"]["crn_shift_se_sigma"] for m in cm_order]

    ax.bar(x - w, s8_sh, width=w, yerr=s8_se, capsize=3, color="#d95f02", label=r"$\Delta S_8 / \sigma$")
    ax.bar(x, om_sh, width=w, yerr=om_se, capsize=3, color="#7570b3", label=r"$\Delta \Omega_m / \sigma$")
    ax.bar(x + w, ab_sh, width=w, yerr=ab_se, capsize=3, color="#1b9e77", label=r"$\Delta A_{\rm bar} / \sigma$")
    ax.axhspan(-0.1, 0.1, color="#1b9e77", alpha=0.12, label="0.1σ target band")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cm_labels, fontsize=8.3)
    ax.set_ylabel(r"Paired CRN Posterior Shift ($\Delta\theta / \sigma$)")
    ax.set_title(r"A. MegaCam $\alpha_{\rm eff}=-0.429$ Chromatic PSF Bias")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Per-mock paired FoM ratio gs_0.4_smooth / mcal_0.707
    ax = axes[1]
    r_uni = plot_data["gs_over_mc_fom_uni"]
    r_2pt = plot_data["gs_over_mc_fom_2pt"]
    bins = np.linspace(0.70, 2.00, 28)
    ax.hist(r_uni, bins=bins, alpha=0.58, color="#1b9e77", edgecolor="#0f5c45",
            label=f"Unified+b2pt+L1\nmed {np.median(r_uni):.3f}x ({100*np.mean(r_uni>1):.0f}% > 1)")
    ax.hist(r_2pt, bins=bins, histtype="step", lw=2.2, ls="--", color="#7570b3",
            label=f"2pt-only (146-D)\nmed {np.median(r_2pt):.3f}x ({100*np.mean(r_2pt>1):.0f}% > 1)")
    ax.axvline(1.0, color="k", ls=":", lw=1.2)
    ax.set_xlabel(r"Per-Mock 2D FoM Ratio ($\mathrm{gs\_0.4\_smooth} / \mathrm{mcal\_0.707}$)")
    ax.set_ylabel(f"Held-Out Test Mocks ({results['suite_config']['n_test']})")
    ax.set_title("B. Real-Sky Balrog SBI FoM: genshear vs metacal")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel C: Summary bar of sigma(S_8) & 2D FoM for gs_0.4_smooth vs mcal_0.707
    ax = axes[2]
    pa = results["pillarA_genshear_vs_metacal"]
    cats = ["2pt-only\nmcal_0.707", "2pt-only\ngs_0.4_smooth", "Unified+b2pt\nmcal_0.707", "Unified+b2pt\ngs_0.4_smooth"]
    foms_bar = [
        pa["mcal_2pt_only"]["median_fom_2d"],
        pa["genshear_2pt_only"]["median_fom_2d"],
        pa["mcal_unified_b2pt"]["median_fom_2d"],
        pa["genshear_unified_b2pt"]["median_fom_2d"],
    ]
    colors_bar = ["#9e9ac8", "#7570b3", "#66c2a4", "#1b9e77"]
    bars = ax.bar(np.arange(4), foms_bar, color=colors_bar, edgecolor="#333333", lw=0.8)
    for idx_b, val in enumerate(foms_bar):
        ax.text(idx_b, val + max(foms_bar) * 0.02, f"{val:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel(r"Median 2D $(S_8, \Omega_m)$ FoM")
    ax.set_ylim(0, max(foms_bar) * 1.20)
    ax.set_title("C. End-to-End 2D FoM under DR1 Real-Sky Balrog")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("River 3 Wave 13 (Strictly Mock, Euclid DR1-Only): Real-Sky Balrog genshear vs metacal & Empirical Chromatic PSF", y=1.01, fontsize=11.5)
    fig.tight_layout()
    p1 = fig_dir / "r3_w13_balrog_genshear_vs_metacal_and_chromatic_psf.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p1))

    # ------------------------------------------------------------------
    # Figure 2: Pillar B — 1-Param A_bar vs 2-Param (A_bar, k_bar) Baryon Closure & FoM Trade-off
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
    pb = results["pillarB_2param_baryon"]

    # Panel A: Bias collapse on baryon_profile_shape_misspec and baryon_hydro_oof
    ax = axes[0]
    stress_cats = [
        "Wave 12\n1-param\n(shape)",
        "Matched\n1-param\n(shape)",
        "Wave 13\n2-param\n(shape)",
        "Matched\n1-param\n(hydro)",
        "Wave 13\n2-param\n(hydro)",
    ]
    s8_b = [
        WAVE12_1PARAM_REF["baryon_shape_misspec_s8_bias_sigma"],
        pb["stress_closure"]["baryon_profile_shape_misspec"]["fixed_kbar_1param"]["S_8"]["mean_bias_sigma"],
        pb["stress_closure"]["baryon_profile_shape_misspec"]["free_kbar_2param"]["S_8"]["mean_bias_sigma"],
        pb["stress_closure"]["baryon_hydro_oof"]["fixed_kbar_1param"]["S_8"]["mean_bias_sigma"],
        pb["stress_closure"]["baryon_hydro_oof"]["free_kbar_2param"]["S_8"]["mean_bias_sigma"],
    ]
    om_b = [
        WAVE12_1PARAM_REF["baryon_shape_misspec_om_bias_sigma"],
        pb["stress_closure"]["baryon_profile_shape_misspec"]["fixed_kbar_1param"]["Omega_m"]["mean_bias_sigma"],
        pb["stress_closure"]["baryon_profile_shape_misspec"]["free_kbar_2param"]["Omega_m"]["mean_bias_sigma"],
        pb["stress_closure"]["baryon_hydro_oof"]["fixed_kbar_1param"]["Omega_m"]["mean_bias_sigma"],
        pb["stress_closure"]["baryon_hydro_oof"]["free_kbar_2param"]["Omega_m"]["mean_bias_sigma"],
    ]
    x = np.arange(len(stress_cats))
    w = 0.34
    ax.bar(x - w / 2, s8_b, width=w, color="#d95f02", label=r"$S_8$ bias ($\sigma$)")
    ax.bar(x + w / 2, om_b, width=w, color="#7570b3", label=r"$\Omega_m$ bias ($\sigma$)")
    ax.axhspan(-0.3, 0.3, color="#1b9e77", alpha=0.14, label="±0.3σ closure target")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(stress_cats, fontsize=7.6)
    ax.set_ylabel(r"Mean Cosmology Bias ($\Delta\theta / \sigma$)")
    ax.set_title("A. Baryon-Shape Misspecification Bias Collapse")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: sigma(S_8) & 2D FoM trade-off (1-param vs 2-param, 2pt_only vs unified+b2pt)
    ax = axes[1]
    tr = pb["fom_tradeoff_1param_vs_2param"]
    t_labels = ["2-param\n2pt-only", "2-param\nUnified+b2pt", "1-param slice\nUnified+b2pt"]
    t_fom = [
        tr["2param_2pt_only"]["median_fom_2d"],
        tr["2param_unified_b2pt"]["median_fom_2d"],
        tr["1param_fixed_kbar_slice_unified"]["median_fom_2d"],
    ]
    t_s8 = [
        tr["2param_2pt_only"]["median_sigma_s8"],
        tr["2param_unified_b2pt"]["median_sigma_s8"],
        tr["1param_fixed_kbar_slice_unified"]["median_sigma_s8"],
    ]
    bars = ax.bar(np.arange(3), t_fom, color=["#7570b3", "#1b9e77", "#66a61e"], edgecolor="#333333", lw=0.8)
    for i_b, (fv, sv) in enumerate(zip(t_fom, t_s8)):
        ax.text(i_b, fv + max(t_fom) * 0.02, f"FoM {fv:,.0f}\nσ(S8)={sv:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(t_labels, fontsize=8.5)
    ax.set_ylabel(r"Median 2D $(S_8, \Omega_m)$ FoM")
    ax.set_ylim(0, max(t_fom) * 1.24)
    ax.set_title(r"B. FoM Cost of Freeing $k_{\rm bar}$ & Beyond-2pt Recovery")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Example held-out (A_bar, log10 k_bar) posterior at nside=1024
    ax = axes[2]
    s4_2 = plot_data["example_4d_2pt"]
    s4_u = plot_data["example_4d_uni"]
    th_ex = plot_data["example_4d_truth"]
    ax.scatter(s4_2[:, 2], s4_2[:, 3], s=8, alpha=0.22, color="#7570b3", label="nside=1024 2pt-only")
    ax.scatter(s4_u[:, 2], s4_u[:, 3], s=8, alpha=0.35, color="#1b9e77", label="nside=1024 Unified+b2pt+L1")
    ax.scatter([th_ex[2]], [th_ex[3]], marker="*", s=190, color="#cc0000", zorder=5, label="Mock truth")
    ax.set_xlabel(r"Baryon Amplitude $A_{\rm bar}$")
    ax.set_ylabel(r"$\log_{10}(k_{\rm bar} / [h\,\mathrm{Mpc}^{-1}])$")
    ax.set_xlim(A_BAR_BOUNDS[0], A_BAR_BOUNDS[1])
    ax.set_ylim(LOG10_K_BAR_BOUNDS[0], LOG10_K_BAR_BOUNDS[1])
    ax.set_title(r"C. Held-Out $(A_{\rm bar}, \log_{10} k_{\rm bar})$ Posterior")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.suptitle("River 3 Wave 13 (Strictly Mock): 2-Parameter Baryon Profile Closure & Beyond-2pt FoM Recovery", y=1.01, fontsize=11.5)
    fig.tight_layout()
    p2 = fig_dir / "r3_w13_2param_baryon_shape_closure_and_fom.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p2))

    # ------------------------------------------------------------------
    # Figure 3: 17-Nuisance 2D TARP Coverage Closure & OOD Guard ROC
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
    tc = results["pillarB_2param_baryon"]["tarp_closure_2d"]

    # Panel A: 2D TARP curves (gs_0.4_smooth raw & calibrated, mcal_0.707 raw)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k:", lw=1.2, label="Ideal calibration")
    for key_t, lbl, col, ls in (
        ("gs_raw", f"gs 17-nuis raw (IAE={tc['gs_raw']['integrated_abs_error']:.4f}, p={tc['gs_raw']['ks_pvalue']:.2f})", "#1b9e77", "-"),
        ("gs_cal", f"gs 17-nuis cal τ*={tc['best_temperature_gs']:.2f} (IAE={tc['gs_cal']['integrated_abs_error']:.4f}, p={tc['gs_cal']['ks_pvalue']:.2f})", "#d95f02", "--"),
        ("mc_raw", f"mcal 17-nuis raw (IAE={tc['mc_raw']['integrated_abs_error']:.4f}, p={tc['mc_raw']['ks_pvalue']:.2f})", "#7570b3", "-."),
    ):
        a_grid = np.asarray(tc[key_t]["credibility_levels"], dtype=np.float64)
        ecp = np.asarray(tc[key_t]["ecp_mean"], dtype=np.float64)
        ax.plot(a_grid, ecp, ls=ls, lw=2.0, color=col, label=lbl)
    ax.set_xlabel(r"Nominal Credibility $\alpha$")
    ax.set_ylabel(r"Empirical Coverage Probability (ECP)")
    ax.set_title(f"A. 17-Nuisance 2D TARP Coverage Closure ({results['suite_config']['n_test']} Test)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel B: SBC marginal rank histograms for S_8 and Omega_m (17-nuisance gs)
    ax = axes[1]
    sbc_gs = results["pillarB_2param_baryon"]["sbc_2d_gs"]
    edges = np.linspace(0.0, 1.0, 11)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h_s8 = np.asarray(sbc_gs["per_param"]["S_8"]["rank_hist"], dtype=np.float64)
    h_om = np.asarray(sbc_gs["per_param"]["Omega_m"]["rank_hist"], dtype=np.float64)
    exp_cnt = float(np.sum(h_s8)) / len(h_s8)
    ax.bar(centers - 0.02, h_s8, width=0.04, alpha=0.75, color="#1b9e77",
           label=f"S_8 (cov68={100*sbc_gs['per_param']['S_8']['coverage_68']:.1f}%, p={sbc_gs['per_param']['S_8']['ks_pvalue']:.2f})")
    ax.bar(centers + 0.02, h_om, width=0.04, alpha=0.75, color="#7570b3",
           label=f"Ω_m (cov68={100*sbc_gs['per_param']['Omega_m']['coverage_68']:.1f}%, p={sbc_gs['per_param']['Omega_m']['ks_pvalue']:.2f})")
    ax.axhline(exp_cnt, color="k", ls="--", lw=1.1, label="Uniform expectation")
    ax.axhspan(exp_cnt - 2 * math.sqrt(exp_cnt), exp_cnt + 2 * math.sqrt(exp_cnt), color="gray", alpha=0.15)
    ax.set_xlabel("SBC Fractional Rank")
    ax.set_ylabel("Test Mocks per Bin")
    ax.set_title("B. 17-Nuisance Marginal SBC Rank Uniformity")
    ax.legend(loc="lower center", frameon=True, fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: PreUnblindingOODGuard AUROC across stress modes
    ax = axes[2]
    ood = results["ood_guard_17nuis"]["stress_modes"]
    omodes = list(ood.keys())
    olabels = [m.replace("baryon_profile_shape_misspec", "Baryon shape\n(in 2-param)").replace("baryon_hydro_oof", "Hydro rebound\n(OOF)").replace("megacam_sparse_psf", "MegaCam PSF\n(OOD)").replace("chrom_uncorrected_high_b", "Chrom uncorr\n(high |b|)").replace("chrom_tomo_2color", "Chrom 2-color\n(mitigated)") for m in omodes]
    au_pt = [ood[m]["probe_tension"]["auroc"] for m in omodes]
    au_dg = [ood[m]["dual_gate_z"]["auroc"] for m in omodes]
    au_fn = [ood[m]["flow_nll"]["auroc"] for m in omodes]
    xo = np.arange(len(omodes))
    w = 0.25
    ax.bar(xo - w, au_pt, width=w, color="#d95f02", label="probe_tension")
    ax.bar(xo, au_dg, width=w, color="#1b9e77", label="dual_gate_z")
    ax.bar(xo + w, au_fn, width=w, color="#7570b3", label="flow_nll")
    ax.axhline(0.5, color="k", ls=":", lw=1.0)
    ax.set_xticks(xo)
    ax.set_xticklabels(olabels, fontsize=7.5)
    ax.set_ylim(0.35, 1.06)
    ax.set_ylabel("OOD AUROC (0.5 = in-distribution)")
    ax.set_title("C. PreUnblindingOODGuard on 17-Nuisance Mirror")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("River 3 Wave 13 (Strictly Mock): 17-Nuisance 2D TARP Coverage Closure, SBC & OOD Guard", y=1.01, fontsize=11.5)
    fig.tight_layout()
    p3 = fig_dir / "r3_w13_17nuis_tarp_coverage_closure.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p3))
    return fig_paths


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")
    n_train = int(prep["n_train"])
    n_val = int(prep["n_val"])
    n_test = int(prep["n_test"])
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    bp_gs, bp_mc = _load_balrog_priors()

    # Load and stitch nuis_suite shards
    nuis_shards = sorted(shard_dir.glob("nuis_suite_shard_*.npz"))
    assert len(nuis_shards) > 0, f"No nuis_suite shards in {shard_dir}"
    th_list, gs_list, mc_list, v3_list = [], [], [], []
    for p in nuis_shards:
        z = np.load(p)
        th_list.append(z["thetas"])
        gs_list.append(z["vecs_2d_gs"])
        mc_list.append(z["vecs_2d_mc"])
        v3_list.append(z["vecs_3d"])
    nuis_thetas = np.concatenate(th_list, axis=0)
    nuis_2d_gs = np.concatenate(gs_list, axis=0)
    nuis_2d_mc = np.concatenate(mc_list, axis=0)
    nuis_3d = np.concatenate(v3_list, axis=0)
    assert nuis_thetas.shape[0] == n_train + n_val + n_test, f"Expected {n_train+n_val+n_test}, got {nuis_thetas.shape[0]}"

    # Load and stitch stress shards cleanly regardless of n_per_shard (dividing N_PER_STRESS=100)
    stress_shards = sorted(shard_dir.glob("stress_suite_shard_*.npz"))
    assert len(stress_shards) > 0, f"No stress_suite shards in {shard_dir}"
    ch_th_l, ch_3d_l = [], []
    ch_2d_l = {m: [] for m in CHROM_MODES}
    other_th_l, other_2d_l, other_3d_l = [], [], []
    for p in stress_shards:
        z = np.load(p)
        if "vecs_2d_none" in z.files:
            ch_th_l.append(z["thetas"])
            ch_3d_l.append(z["vecs_3d"])
            for m in CHROM_MODES:
                ch_2d_l[m].append(z[f"vecs_2d_{m}"])
        else:
            other_th_l.append(z["thetas"])
            other_2d_l.append(z["vecs_2d"])
            other_3d_l.append(z["vecs_3d"])
    chrom_thetas = np.concatenate(ch_th_l, axis=0)
    chrom_3d = np.concatenate(ch_3d_l, axis=0)
    chrom_2d = {m: np.concatenate(ch_2d_l[m], axis=0) for m in CHROM_MODES}
    other_th_all = np.concatenate(other_th_l, axis=0)
    other_2d_all = np.concatenate(other_2d_l, axis=0)
    other_3d_all = np.concatenate(other_3d_l, axis=0)
    assert chrom_thetas.shape[0] == N_PER_STRESS
    assert other_th_all.shape[0] == len(BARYON_PSF_STRESS_MODES) * N_PER_STRESS

    stress_other = {}
    for s_idx, s_name in enumerate(BARYON_PSF_STRESS_MODES):
        sl_s = slice(s_idx * N_PER_STRESS, (s_idx + 1) * N_PER_STRESS)
        stress_other[s_name] = {
            "thetas": other_th_all[sl_s],
            "vecs_2d": other_2d_all[sl_s],
            "vecs_3d": other_3d_all[sl_s],
        }

    # Archive compact reusable dataset
    arch_kw = {
        "nuis_thetas": nuis_thetas,
        "nuis_2d_gs": nuis_2d_gs,
        "nuis_2d_mc": nuis_2d_mc,
        "nuis_3d": nuis_3d,
        "chrom_thetas": chrom_thetas,
        "chrom_3d": chrom_3d,
        "balrog_cal_json": prep["balrog_cal_json"],
        "area_unions": prep["area_unions"],
        "area_overlap": prep["area_overlap"],
        "n_train": np.asarray(n_train),
        "n_val": np.asarray(n_val),
        "n_test": np.asarray(n_test),
    }
    for m in CHROM_MODES:
        arch_kw[f"chrom_2d_{m}"] = chrom_2d[m]
    for s_name in BARYON_PSF_STRESS_MODES:
        arch_kw[f"stress_{s_name}_thetas"] = stress_other[s_name]["thetas"]
        arch_kw[f"stress_{s_name}_2d"] = stress_other[s_name]["vecs_2d"]
        arch_kw[f"stress_{s_name}_3d"] = stress_other[s_name]["vecs_3d"]
    _atomic_save_npz(Path(args.tmp_dir), REUSABLE_ARCHIVE_PATH, **arch_kw)
    print(f"[ANALYZE] Archived compact dataset -> {REUSABLE_ARCHIVE_PATH} ({time.time() - t0:.1f}s)")

    # Exact train / val / test splits (ZERO test-set peeking!)
    sl_tr = slice(0, n_train)
    sl_va = slice(n_train, n_train + n_val)
    sl_te = slice(n_train + n_val, n_train + n_val + n_test)

    # Full unified+b2pt (320-D) vs exact 2pt_only (146-D = 74 2D 3x2pt + 72 3D)
    d_gs_uni = np.concatenate([nuis_2d_gs, nuis_3d], axis=1)
    d_gs_2pt = np.concatenate([nuis_2d_gs[:, :DIM_2D_2PT], nuis_3d], axis=1)
    d_mc_uni = np.concatenate([nuis_2d_mc, nuis_3d], axis=1)
    d_mc_2pt = np.concatenate([nuis_2d_mc[:, :DIM_2D_2PT], nuis_3d], axis=1)

    # MOPED compression targets: (S_8, Omega_m, A_IA, b1_0, b1_1, A_bar, log10_k_bar, alpha_b2, alpha_blend)
    moped_cols_gs = [0, 1, 2, 4, 5, 15, 16, 17, 18]
    moped_cols_mc = [0, 1, 2, 4, 5, 15, 16, 17, 19]
    th2_tr, th2_va, th2_te = nuis_thetas[sl_tr, :2], nuis_thetas[sl_va, :2], nuis_thetas[sl_te, :2]
    th4_cols = [0, 1, 15, 16]
    th4_tr = nuis_thetas[sl_tr][:, th4_cols]
    th4_va = nuis_thetas[sl_va][:, th4_cols]
    th4_te = nuis_thetas[sl_te][:, th4_cols]

    print("[ANALYZE] Training 2D (S_8, Omega_m) Flows for gs_0.4_smooth & mcal_0.707 (unified+b2pt & 2pt_only)...")
    fit_gs_2d_uni = _fit_flow_pair(
        d_gs_uni[sl_tr], d_gs_uni[sl_va], d_gs_uni[sl_te],
        nuis_thetas[sl_tr][:, moped_cols_gs], th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D,
        include_b2pt=True, seed=1301,
    )
    fit_gs_2d_2pt = _fit_flow_pair(
        d_gs_2pt[sl_tr], d_gs_2pt[sl_va], d_gs_2pt[sl_te],
        nuis_thetas[sl_tr][:, moped_cols_gs], th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D,
        include_b2pt=False, seed=1302,
    )
    fit_mc_2d_uni = _fit_flow_pair(
        d_mc_uni[sl_tr], d_mc_uni[sl_va], d_mc_uni[sl_te],
        nuis_thetas[sl_tr][:, moped_cols_mc], th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D,
        include_b2pt=True, seed=1303,
    )
    fit_mc_2d_2pt = _fit_flow_pair(
        d_mc_2pt[sl_tr], d_mc_2pt[sl_va], d_mc_2pt[sl_te],
        nuis_thetas[sl_tr][:, moped_cols_mc], th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D,
        include_b2pt=False, seed=1304,
    )

    print("[ANALYZE] Training 4D (S_8, Omega_m, A_bar, log10_k_bar) Flows for Pillar B...")
    fit_gs_4d_uni = _fit_flow_pair(
        d_gs_uni[sl_tr], d_gs_uni[sl_va], d_gs_uni[sl_te],
        nuis_thetas[sl_tr][:, moped_cols_gs], th4_tr, th4_va, SBI_PRIOR_BOUNDS_4D,
        include_b2pt=True, seed=1305,
    )
    fit_gs_4d_2pt = _fit_flow_pair(
        d_gs_2pt[sl_tr], d_gs_2pt[sl_va], d_gs_2pt[sl_te],
        nuis_thetas[sl_tr][:, moped_cols_gs], th4_tr, th4_va, SBI_PRIOR_BOUNDS_4D,
        include_b2pt=False, seed=1306,
    )

    # Strictly validation-only TARP temperature calibration for 2D gs_0.4_smooth Flow
    print("[ANALYZE] Running strictly validation-only 2D TARP calibration...")
    tarp_cal_gs = sm.calibrate_flow_temperature_tarp(
        fit_gs_2d_uni["flow"], fit_gs_2d_uni["x_va"], th2_va,
        param_names=("S_8", "Omega_m"), temp_grid=np.linspace(0.90, 1.18, 15),
        n_samples=1000, max_epistemic_width=1.10, seed=1310,
    )
    tau_gs = float(tarp_cal_gs["best_temperature"])

    # Evaluate once on held-out test set (400 mocks)
    s_gs_2d_raw = fit_gs_2d_uni["flow"].sample(fit_gs_2d_uni["x_te"], n_samples=1500, seed=1320, temperature=1.0)
    s_gs_2d_cal = fit_gs_2d_uni["flow"].sample(fit_gs_2d_uni["x_te"], n_samples=1500, seed=1320, temperature=tau_gs)
    s_gs_2pt = fit_gs_2d_2pt["flow"].sample(fit_gs_2d_2pt["x_te"], n_samples=1500, seed=1321, temperature=1.0)
    s_mc_2d = fit_mc_2d_uni["flow"].sample(fit_mc_2d_uni["x_te"], n_samples=1500, seed=1322, temperature=1.0)
    s_mc_2pt = fit_mc_2d_2pt["flow"].sample(fit_mc_2d_2pt["x_te"], n_samples=1500, seed=1323, temperature=1.0)

    s_gs_4d_uni = fit_gs_4d_uni["flow"].sample(fit_gs_4d_uni["x_te"], n_samples=1500, seed=1324, temperature=1.0)
    s_gs_4d_2pt = fit_gs_4d_2pt["flow"].sample(fit_gs_4d_2pt["x_te"], n_samples=1500, seed=1325, temperature=1.0)

    # Pillar A.1: genshear vs metacal FoM & bias on identical 400 held-out lightcones
    fom_gs_uni, s8_gs_uni, om_gs_uni = _compute_foms_2d(s_gs_2d_raw)
    fom_gs_2pt, s8_gs_2pt, om_gs_2pt = _compute_foms_2d(s_gs_2pt)
    fom_mc_uni, s8_mc_uni, om_mc_uni = _compute_foms_2d(s_mc_2d)
    fom_mc_2pt, s8_mc_2pt, om_mc_2pt = _compute_foms_2d(s_mc_2pt)
    r_gs_mc_uni = fom_gs_uni / np.maximum(fom_mc_uni, 1e-12)
    r_gs_mc_2pt = fom_gs_2pt / np.maximum(fom_mc_2pt, 1e-12)
    r_b2_gs = fom_gs_uni / np.maximum(fom_gs_2pt, 1e-12)
    r_b2_mc = fom_mc_uni / np.maximum(fom_mc_2pt, 1e-12)

    # Pillar A.2: Empirical MegaCam chromatic PSF bias on 100 paired CRN lightcones
    print("[ANALYZE] Evaluating Pillar A empirical MegaCam chromatic PSF residuals on 100 CRN lightcones...")
    chrom_samps_4d = {}
    chrom_samps_2d = {}
    for m in CHROM_MODES:
        d_c = np.concatenate([chrom_2d[m], chrom_3d], axis=1)
        xc_4 = fit_gs_4d_uni["fe"](d_c)
        xc_2 = fit_gs_2d_uni["fe"](d_c)
        chrom_samps_4d[m] = fit_gs_4d_uni["flow"].sample(xc_4, n_samples=1500, seed=1330, temperature=1.0)
        chrom_samps_2d[m] = fit_gs_2d_uni["flow"].sample(xc_2, n_samples=1500, seed=1331, temperature=1.0)

    chrom_crn_4d = {
        m: _summarize_crn_shift(chrom_samps_4d[m][:, :, :3], chrom_samps_4d["none"][:, :, :3], ("S_8", "Omega_m", "A_bar"))
        for m in CHROM_MODES if m != "none"
    }
    chrom_crn_2d = {
        m: _summarize_crn_shift(chrom_samps_2d[m], chrom_samps_2d["none"], ("S_8", "Omega_m"))
        for m in CHROM_MODES if m != "none"
    }
    chrom_abs_4d = {
        m: _summarize_bias(chrom_samps_4d[m][:, :, :3], chrom_thetas[:, [0, 1, 15]], ("S_8", "Omega_m", "A_bar"))
        for m in CHROM_MODES
    }

    # Pillar B: 1-param (fixed k_bar=0.25 slice) vs 2-param (free k_bar) on held-out test & stress mocks
    print("[ANALYZE] Evaluating Pillar B 1-param vs 2-param baryon closure & FoM trade-off...")
    # Conditional 1-param slice on first 200 held-out test mocks (fast, high precision)
    s_1p_te_slice, ess_te = sm.flow_conditional_slice_posterior(
        fit_gs_4d_uni["flow"], fit_gs_4d_uni["x_te"][:200],
        fixed_indices=(3,), fixed_values=(LOG10_K_BAR_FID,),
        n_samples=1200, n_proposal=2500, seed=1340,
    )
    fom_4d_uni, s8_4d_uni, om_4d_uni = _compute_foms_2d(s_gs_4d_uni)
    fom_4d_2pt, s8_4d_2pt, om_4d_2pt = _compute_foms_2d(s_gs_4d_2pt)
    fom_1p_sl, s8_1p_sl, om_1p_sl = _compute_foms_2d(s_1p_te_slice)

    stress_closure = {}
    stress_samps_2d_for_ood = {}
    for s_name in ("baryon_profile_shape_misspec", "baryon_hydro_oof"):
        d_s = np.concatenate([stress_other[s_name]["vecs_2d"], stress_other[s_name]["vecs_3d"]], axis=1)
        th_s2 = stress_other[s_name]["thetas"][:, :2]
        xs_4 = fit_gs_4d_uni["fe"](d_s)
        xs_2 = fit_gs_2d_uni["fe"](d_s)
        s_free_4 = fit_gs_4d_uni["flow"].sample(xs_4, n_samples=1500, seed=1350, temperature=1.0)
        s_free_2 = fit_gs_2d_uni["flow"].sample(xs_2, n_samples=1500, seed=1351, temperature=1.0)
        s_fix_1p, ess_s = sm.flow_conditional_slice_posterior(
            fit_gs_4d_uni["flow"], xs_4,
            fixed_indices=(3,), fixed_values=(LOG10_K_BAR_FID,),
            n_samples=1200, n_proposal=2500, seed=1352,
        )
        stress_samps_2d_for_ood[s_name] = s_free_2
        stress_closure[s_name] = {
            "free_kbar_2param": _summarize_bias(s_free_4[:, :, :2], th_s2, ("S_8", "Omega_m")),
            "free_kbar_2d_flow": _summarize_bias(s_free_2, th_s2, ("S_8", "Omega_m")),
            "fixed_kbar_1param": _summarize_bias(s_fix_1p[:, :, :2], th_s2, ("S_8", "Omega_m")),
            "median_slice_ess": float(np.median(ess_s)),
        }

    # 2D TARP & SBC closure on 17-nuisance suite
    tarp_gs_raw = sm.tarp_coverage_test(s_gs_2d_raw, th2_te, seed=1360)
    tarp_gs_cal = sm.tarp_coverage_test(s_gs_2d_cal, th2_te, seed=1360)
    tarp_mc_raw = sm.tarp_coverage_test(s_mc_2d, th2_te, seed=1360)
    tarp_4d_uni = sm.tarp_coverage_test(s_gs_4d_uni, th4_te, seed=1361)
    sbc_gs_raw = sm.sbc_rank_test(s_gs_2d_raw, th2_te, ("S_8", "Omega_m"))
    sbc_mc_raw = sm.sbc_rank_test(s_mc_2d, th2_te, ("S_8", "Omega_m"))
    met_gs_raw = sm.posterior_summary_metrics(s_gs_2d_raw, th2_te, ("S_8", "Omega_m"))
    met_gs_cal = sm.posterior_summary_metrics(s_gs_2d_cal, th2_te, ("S_8", "Omega_m"))
    met_mc_raw = sm.posterior_summary_metrics(s_mc_2d, th2_te, ("S_8", "Omega_m"))

    # PreUnblindingOODGuard on 17-nuisance gs_0.4_smooth mirror (calibrated strictly on train+val)
    print("[ANALYZE] Fitting & evaluating PreUnblindingOODGuard on 17-nuisance mirror...")
    s_va_gs = fit_gs_2d_uni["flow"].sample(fit_gs_2d_uni["x_va"], n_samples=400, seed=1370)
    probe_slices = {
        "2pt_2d": slice(0, DIM_2D_2PT),
        "b2pt_2d": slice(DIM_2D_2PT, DIM_2D_TOTAL),
        "pk_3d": slice(DIM_2D_TOTAL, DIM_2D_TOTAL + DIM_3D_TOTAL),
    }
    guard = sm.PreUnblindingOODGuard.fit(
        fit_gs_2d_uni["x_tr"], d_gs_uni[sl_tr], th2_tr,
        fit_gs_2d_uni["x_va"], d_gs_uni[sl_va], s_va_gs,
        probe_slices=probe_slices, n_ppc_draws=32, flow_layers=4, flow_epochs=250, seed=1371,
    )
    al_te = guard.evaluate_alarms(fit_gs_2d_uni["x_te"], d_gs_uni[sl_te], s_gs_2d_raw, seed=1372)
    sc_te = al_te["scores"]
    test_fpr = {k: float(np.mean(v)) for k, v in al_te["per_channel_alarms"].items()}

    # Evaluate OOD guard on stress modes + chromatic high-|b| & 2-color
    d_psf = np.concatenate([stress_other["megacam_sparse_psf"]["vecs_2d"], stress_other["megacam_sparse_psf"]["vecs_3d"]], axis=1)
    x_psf = fit_gs_2d_uni["fe"](d_psf)
    s_psf = fit_gs_2d_uni["flow"].sample(x_psf, n_samples=600, seed=1373)

    ood_eval_inputs = {
        "baryon_profile_shape_misspec": (
            fit_gs_2d_uni["fe"](np.concatenate([stress_other["baryon_profile_shape_misspec"]["vecs_2d"], stress_other["baryon_profile_shape_misspec"]["vecs_3d"]], axis=1)),
            np.concatenate([stress_other["baryon_profile_shape_misspec"]["vecs_2d"], stress_other["baryon_profile_shape_misspec"]["vecs_3d"]], axis=1),
            stress_samps_2d_for_ood["baryon_profile_shape_misspec"],
        ),
        "baryon_hydro_oof": (
            fit_gs_2d_uni["fe"](np.concatenate([stress_other["baryon_hydro_oof"]["vecs_2d"], stress_other["baryon_hydro_oof"]["vecs_3d"]], axis=1)),
            np.concatenate([stress_other["baryon_hydro_oof"]["vecs_2d"], stress_other["baryon_hydro_oof"]["vecs_3d"]], axis=1),
            stress_samps_2d_for_ood["baryon_hydro_oof"],
        ),
        "megacam_sparse_psf": (x_psf, d_psf, s_psf),
        "chrom_uncorrected_high_b": (
            fit_gs_2d_uni["fe"](np.concatenate([chrom_2d["uncorrected_high_b"], chrom_3d], axis=1)),
            np.concatenate([chrom_2d["uncorrected_high_b"], chrom_3d], axis=1),
            chrom_samps_2d["uncorrected_high_b"],
        ),
        "chrom_tomo_2color": (
            fit_gs_2d_uni["fe"](np.concatenate([chrom_2d["tomo_2color"], chrom_3d], axis=1)),
            np.concatenate([chrom_2d["tomo_2color"], chrom_3d], axis=1),
            chrom_samps_2d["tomo_2color"],
        ),
    }
    ood_stress_summary = {}
    for m_name, (xm, dm, sm_draw) in ood_eval_inputs.items():
        al_m = guard.evaluate_alarms(xm, dm, sm_draw, seed=1375)
        sc_m = al_m["scores"]
        ood_stress_summary[m_name] = {
            ch: sm.compute_roc_metrics(sc_te[ch], sc_m[ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }

    results = {
        "schema_version": "unions.r3_w13_balrog_chromatic_2param_baryon_sbi.v1",
        "euclid_dr1_only": True,
        "blinding_wall": "100%_STRICTLY_MOCK_BASED_ZERO_REAL_GALAXY_SHEAR",
        "suite_config": {
            "nside": int(args.nside),
            "lmax": 2 * int(args.nside),
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "n_stress_lightcones": N_STRESS_LIGHTCONES,
            "area_unions_deg2": float(prep["area_unions"]),
            "area_overlap_deg2": float(prep["area_overlap"]),
            "a_bar_bounds": list(A_BAR_BOUNDS),
            "log10_k_bar_bounds": list(LOG10_K_BAR_BOUNDS),
            "balrog_cal": balrog_cal,
            "bp_genshear": {
                "estimator": bp_gs.estimator,
                "dm_fid_bins": list(bp_gs.dm_fid_bins),
                "alpha_std": bp_gs.alpha_std,
                "noise_scale_bins": list(bp_gs.noise_scale_bins),
            },
            "bp_metacal": {
                "estimator": bp_mc.estimator,
                "dm_fid_bins": list(bp_mc.dm_fid_bins),
                "alpha_std": bp_mc.alpha_std,
                "noise_scale_bins": list(bp_mc.noise_scale_bins),
            },
        },
        "pillarA_chromatic_psf": {
            "crn_shifts_4d": chrom_crn_4d,
            "crn_shifts_2d": chrom_crn_2d,
            "abs_bias_4d": chrom_abs_4d,
            "tomo_2color_closes_below_0p1sigma": bool(
                abs(chrom_crn_4d["tomo_2color"]["S_8"]["crn_shift_sigma"]) < 0.10
                and abs(chrom_crn_4d["tomo_2color"]["Omega_m"]["crn_shift_sigma"]) < 0.10
            ),
        },
        "pillarA_genshear_vs_metacal": {
            "genshear_unified_b2pt": {
                "median_fom_2d": float(np.median(fom_gs_uni)),
                "median_sigma_s8": float(np.median(s8_gs_uni)),
                "median_sigma_om": float(np.median(om_gs_uni)),
                "val_nll": fit_gs_2d_uni["val_nll"],
                "bias": _summarize_bias(s_gs_2d_raw, th2_te, ("S_8", "Omega_m")),
                "epistemic_width_ratio": met_gs_raw["epistemic_width_ratio"],
            },
            "genshear_2pt_only": {
                "median_fom_2d": float(np.median(fom_gs_2pt)),
                "median_sigma_s8": float(np.median(s8_gs_2pt)),
                "median_sigma_om": float(np.median(om_gs_2pt)),
                "val_nll": fit_gs_2d_2pt["val_nll"],
            },
            "mcal_unified_b2pt": {
                "median_fom_2d": float(np.median(fom_mc_uni)),
                "median_sigma_s8": float(np.median(s8_mc_uni)),
                "median_sigma_om": float(np.median(om_mc_uni)),
                "val_nll": fit_mc_2d_uni["val_nll"],
                "bias": _summarize_bias(s_mc_2d, th2_te, ("S_8", "Omega_m")),
                "epistemic_width_ratio": met_mc_raw["epistemic_width_ratio"],
            },
            "mcal_2pt_only": {
                "median_fom_2d": float(np.median(fom_mc_2pt)),
                "median_sigma_s8": float(np.median(s8_mc_2pt)),
                "median_sigma_om": float(np.median(om_mc_2pt)),
                "val_nll": fit_mc_2d_2pt["val_nll"],
            },
            "fom_ratio_genshear_over_mcal_unified_median": float(np.median(r_gs_mc_uni)),
            "fom_ratio_genshear_over_mcal_unified_frac_gt1": float(np.mean(r_gs_mc_uni > 1.0)),
            "fom_ratio_genshear_over_mcal_2pt_median": float(np.median(r_gs_mc_2pt)),
            "fom_ratio_genshear_over_mcal_2pt_frac_gt1": float(np.mean(r_gs_mc_2pt > 1.0)),
            "b2pt_fom_gain_genshear_median": float(np.median(r_b2_gs)),
            "b2pt_fom_gain_genshear_frac_gt1": float(np.mean(r_b2_gs > 1.0)),
            "b2pt_fom_gain_mcal_median": float(np.median(r_b2_mc)),
            "b2pt_fom_gain_mcal_frac_gt1": float(np.mean(r_b2_mc > 1.0)),
        },
        "pillarB_2param_baryon": {
            "stress_closure": stress_closure,
            "fom_tradeoff_1param_vs_2param": {
                "2param_2pt_only": {
                    "median_fom_2d": float(np.median(fom_4d_2pt)),
                    "median_sigma_s8": float(np.median(s8_4d_2pt)),
                    "median_sigma_om": float(np.median(om_4d_2pt)),
                },
                "2param_unified_b2pt": {
                    "median_fom_2d": float(np.median(fom_4d_uni)),
                    "median_sigma_s8": float(np.median(s8_4d_uni)),
                    "median_sigma_om": float(np.median(om_4d_uni)),
                },
                "1param_fixed_kbar_slice_unified": {
                    "median_fom_2d": float(np.median(fom_1p_sl)),
                    "median_sigma_s8": float(np.median(s8_1p_sl)),
                    "median_sigma_om": float(np.median(om_1p_sl)),
                    "median_slice_ess": float(np.median(ess_te)),
                },
                "fom_cost_free_kbar_vs_1param_ratio": float(np.median(fom_4d_uni[:200] / np.maximum(fom_1p_sl, 1e-12))),
                "sigma_s8_inflation_free_kbar_ratio": float(np.median(s8_4d_uni[:200] / np.maximum(s8_1p_sl, 1e-12))),
                "b2pt_recovery_over_2pt_2param_ratio": float(np.median(fom_4d_uni / np.maximum(fom_4d_2pt, 1e-12))),
            },
            "tarp_closure_2d": {
                "best_temperature_gs": tau_gs,
                "gs_raw": tarp_gs_raw,
                "gs_cal": tarp_gs_cal,
                "mc_raw": tarp_mc_raw,
                "gs_4d": tarp_4d_uni,
                "epistemic_width_gs_raw": met_gs_raw["epistemic_width_ratio"],
                "epistemic_width_gs_cal": met_gs_cal["epistemic_width_ratio"],
                "epistemic_width_mc_raw": met_mc_raw["epistemic_width_ratio"],
            },
            "sbc_2d_gs": sbc_gs_raw,
            "sbc_2d_mc": sbc_mc_raw,
        },
        "ood_guard_17nuis": {
            "heldout_test_fpr": test_fpr,
            "stress_modes": ood_stress_summary,
        },
        "wave12_1param_ref": WAVE12_1PARAM_REF,
        "runtime_sec": float(time.time() - t0),
    }

    # Pick representative interior test mock for Figure 2C
    ex_idx = int(np.argmin(np.abs(th4_te[:, 0] - 0.79) + np.abs(th4_te[:, 2] - 0.40) + np.abs(th4_te[:, 3] + 0.35)))
    plot_data = {
        "gs_over_mc_fom_uni": r_gs_mc_uni,
        "gs_over_mc_fom_2pt": r_gs_mc_2pt,
        "example_4d_2pt": s_gs_4d_2pt[ex_idx],
        "example_4d_uni": s_gs_4d_uni[ex_idx],
        "example_4d_truth": th4_te[ex_idx],
    }

    fig_paths = _make_figures(results, plot_data, Path(args.fig_dir))
    results["figures"] = fig_paths

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[ANALYZE] Saved results -> {out_json} and figures {fig_paths} ({time.time() - t0:.1f}s)")


def main() -> None:
    p = argparse.ArgumentParser(description="River 3 Wave 13: Real-sky Balrog + Chromatic PSF + 2-Param Baryon SBI")
    p.add_argument("--mode", choices=("prep", "nuis_suite", "stress_suite", "analyze"), required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-per-shard", type=int, default=100)
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=900.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--n-train", type=int, default=2400)
    p.add_argument("--n-val", type=int, default=400)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--nthreads", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--fig-dir", type=str, required=True)
    args = p.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode in ("nuis_suite", "stress_suite"):
        run_mock_suite_shard(args, args.mode)
    elif args.mode == "analyze":
        run_analyze(args)


if __name__ == "__main__":
    main()
