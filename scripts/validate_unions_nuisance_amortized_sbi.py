#!/usr/bin/env python3
"""River 3 Wave 9: Cosmology-dependent covariance vs non-Gaussianity & Nuisance-amortized SBI.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections;
zero real galaxy shear is ever read, computed, or plotted).

Modes:
  - `prep`        : Build `prep.npz` (UNIONS mask/noise, 18->30-tile quadratic Balrog
                    calibration, 9-anchor covariance grid, 1,200 fixed-nuisance Sobol+test,
                    and 3,600 nuisance-varied Sobol+test parameter suites).
  - `anchors`     : Generate 1,800 N-body PM mocks across 9 anchor cosmologies (36 shards x 50).
  - `fixed_sobol` : Generate 1,200 fixed-nuisance Sobol+test mocks (24 shards x 50).
  - `nuis_suite`  : Generate 3,600 nuisance-varied mocks (3,000 train + 300 val + 300 test;
                    72 shards x 50) simultaneously varying (S_8, Omega_m) + 13 nuisances.
  - `analyze`     : Run Pillar 1 (Fixed-C vs C(theta) vs SBI decomposition on identical 200
                    held-out mocks), Pillar 2 (nuisance-amortized SBI/SBC/TARP on 3,000 train /
                    300 test mocks + N_train scaling ablation), save JSON results, and generate
                    3 publication figures (`r3_w9_*.png`).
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
W2_BALROG_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3/results/balrog_transfer_and_genshear.json"
)

# --- Survey & Observable Configuration (matched to River 3 Wave 7 & Wave 8) ---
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
    {"name": "desi_bgs_lowz", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2": -0.35, "nbar_3d": 4.0e-4},
    {"name": "desi_lrg_midz", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.85, "b2": -0.20, "nbar_3d": 3.0e-4},
]

# SBI Cosmology prior box (wide > 8 sigma around fiducial (0.79, 0.315), matched to Wave 8)
SBI_PRIOR_BOUNDS = ((0.70, 0.88), (0.24, 0.40))

# Pillar 1: 3x3 anchor grid for smooth SPD cosmology-dependent covariance C(S_8, Omega_m)
ANCHOR_S8 = np.array([0.72, 0.79, 0.86], dtype=np.float64)
ANCHOR_OM = np.array([0.255, 0.315, 0.375], dtype=np.float64)
N_PER_ANCHOR = 200
N_ANCHOR_TOTAL = len(ANCHOR_S8) * len(ANCHOR_OM) * N_PER_ANCHOR  # 1,800

# Pillar 1 fixed-nuisance Sobol+test suite (exact Wave 8 matched baseline)
N_FIXED_TRAIN = 900
N_FIXED_VAL = 100
N_FIXED_TEST = 200
N_FIXED_TOTAL = N_FIXED_TRAIN + N_FIXED_VAL + N_FIXED_TEST  # 1,200

# Pillar 2 nuisance-amortized suite (3,000 train + 300 val + 300 strictly held-out test)
N_NUIS_TRAIN = 3000
N_NUIS_VAL = 300
N_NUIS_TEST = 300
N_NUIS_TOTAL = N_NUIS_TRAIN + N_NUIS_VAL + N_NUIS_TEST  # 3,600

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
    """Shift each tomographic n(z) bin by +dz (mean redshift shifts by +dz) and renormalize."""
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


def _atomic_save_npz(tmp_dir: Path, final_path: Path, **arrays) -> None:
    """Write compressed NPZ to `$SLURM_TMPDIR` first, then move atomically to `final_path`."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"{final_path.stem}_{int(time.time() * 1e6)}.npz"
    np.savez_compressed(tmp_file, **arrays)
    shutil.move(str(tmp_file), str(final_path))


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
    print(
        f"       UNIONS={area_unions:.1f} deg^2, DESI overlap={area_overlap:.1f} deg^2, "
        f"LOS={np.round(los_vec, 3)}"
    )
    print(
        f"       Balrog 30-tile prior: c_m={balrog_cal['empirical_cm']:+.5f}+/-{balrog_cal['sigma_cm_30tiles']:.5f}, "
        f"c_m2={balrog_cal['empirical_cm2']:+.5f}+/-{balrog_cal['sigma_cm2_30tiles']:.5f}, "
        f"c_n={balrog_cal['empirical_cn']:+.4f}+/-{balrog_cal['sigma_cn_30tiles']:.4f}, "
        f"c_n2={balrog_cal['empirical_cn2']:+.4f}+/-{balrog_cal['sigma_cn2_30tiles']:.4f}"
    )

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

    # 1) Pillar 1: 3x3 anchor grid (9 anchors x 200 mocks = 1,800 mocks)
    aa, bb = np.meshgrid(ANCHOR_S8, ANCHOR_OM, indexing="ij")
    anchor_grid = np.stack([aa.ravel(), bb.ravel()], axis=-1)  # (9, 2), index 4 is (0.79, 0.315)
    anchor_ids = np.repeat(np.arange(anchor_grid.shape[0], dtype=np.int32), N_PER_ANCHOR)
    anchor_thetas = anchor_grid[anchor_ids]  # (1800, 2)

    # 2) Pillar 1: 1,200 fixed-nuisance Sobol+test suite (900 train + 100 val + 200 test)
    lo = np.array([SBI_PRIOR_BOUNDS[0][0], SBI_PRIOR_BOUNDS[1][0]], dtype=np.float64)
    hi = np.array([SBI_PRIOR_BOUNDS[0][1], SBI_PRIOR_BOUNDS[1][1]], dtype=np.float64)
    sampler_fix = qmc.Sobol(d=2, scramble=True, seed=args.seed + 3026)
    u_fix_tv = sampler_fix.random(N_FIXED_TRAIN + N_FIXED_VAL)
    rng_fix = np.random.default_rng(args.seed + 3027)
    u_fix_tv = u_fix_tv[rng_fix.permutation(u_fix_tv.shape[0])]
    u_fix_te = rng_fix.uniform(0.0, 1.0, size=(N_FIXED_TEST, 2))
    fixed_sobol_thetas = lo[None, :] + np.concatenate([u_fix_tv, u_fix_te], axis=0) * (hi - lo)[None, :]

    # 3) Pillar 2: 3,600 nuisance-varied suite (3,000 train + 300 val + 300 strictly held-out test)
    sampler_nuis = qmc.Sobol(d=2, scramble=True, seed=args.seed + 4026)
    u_nuis_tv = sampler_nuis.random(N_NUIS_TRAIN + N_NUIS_VAL)
    rng_nuis = np.random.default_rng(args.seed + 4027)
    u_nuis_tv = u_nuis_tv[rng_nuis.permutation(u_nuis_tv.shape[0])]
    u_nuis_te = rng_nuis.uniform(0.0, 1.0, size=(N_NUIS_TEST, 2))
    cosmo_nuis = lo[None, :] + np.concatenate([u_nuis_tv, u_nuis_te], axis=0) * (hi - lo)[None, :]  # (3600, 2)

    # Sample 13 astrophysical + observational nuisances from identical prior for train, val, and test
    n_tot = N_NUIS_TOTAL
    a_ia = np.clip(rng_nuis.normal(0.50, 0.50, size=n_tot), -1.5, 2.5)
    eta_ia = np.clip(rng_nuis.normal(0.0, 1.0, size=n_tot), -3.0, 3.0)
    b1_0 = np.clip(rng_nuis.normal(1.35, 0.20, size=n_tot), 0.75, 2.00)
    b1_1 = np.clip(rng_nuis.normal(1.85, 0.25, size=n_tot), 1.10, 2.60)
    # Quadratic Balrog priors centered on the 30-tile calibrated mean (Wave 8 audit recommendation)
    c_m = rng_nuis.normal(balrog_cal["empirical_cm"], balrog_cal["sigma_cm_30tiles"], size=n_tot)
    c_n = rng_nuis.normal(balrog_cal["empirical_cn"], balrog_cal["sigma_cn_30tiles"], size=n_tot)
    c_m2 = rng_nuis.normal(balrog_cal["empirical_cm2"], balrog_cal["sigma_cm2_30tiles"], size=n_tot)
    c_n2 = rng_nuis.normal(balrog_cal["empirical_cn2"], balrog_cal["sigma_cn2_30tiles"], size=n_tot)
    # Photo-z source shifts (3 bins) and spectroscopic-calibrated lens shifts (2 bins)
    dz_src = np.clip(rng_nuis.normal(0.0, 0.015, size=(n_tot, N_SRC_BINS)), -0.06, 0.06)
    dz_lens = np.clip(rng_nuis.normal(0.0, 0.005, size=(n_tot, N_LENS_BINS)), -0.02, 0.02)

    nuis_suite_thetas = np.column_stack([
        cosmo_nuis, a_ia, eta_ia, b1_0, b1_1, c_m, c_n, c_m2, c_n2, dz_src, dz_lens
    ])  # (3600, 15)

    nuis_prior_spec = {
        "S_8": {"dist": "uniform", "bounds": list(SBI_PRIOR_BOUNDS[0])},
        "Omega_m": {"dist": "uniform", "bounds": list(SBI_PRIOR_BOUNDS[1])},
        "A_IA": {"dist": "normal_clipped", "mean": 0.50, "std": 0.50, "clip": [-1.5, 2.5]},
        "eta_IA": {"dist": "normal_clipped", "mean": 0.0, "std": 1.0, "clip": [-3.0, 3.0]},
        "b1_0": {"dist": "normal_clipped", "mean": 1.35, "std": 0.20, "clip": [0.75, 2.00]},
        "b1_1": {"dist": "normal_clipped", "mean": 1.85, "std": 0.25, "clip": [1.10, 2.60]},
        "c_m": {"dist": "normal", "mean": balrog_cal["empirical_cm"], "std": balrog_cal["sigma_cm_30tiles"]},
        "c_n": {"dist": "normal", "mean": balrog_cal["empirical_cn"], "std": balrog_cal["sigma_cn_30tiles"]},
        "c_m2": {"dist": "normal", "mean": balrog_cal["empirical_cm2"], "std": balrog_cal["sigma_cm2_30tiles"]},
        "c_n2": {"dist": "normal", "mean": balrog_cal["empirical_cn2"], "std": balrog_cal["sigma_cn2_30tiles"]},
        "dz_src_0..2": {"dist": "normal_clipped", "mean": 0.0, "std": 0.015, "clip": [-0.06, 0.06]},
        "dz_lens_0..1": {"dist": "normal_clipped", "mean": 0.0, "std": 0.005, "clip": [-0.02, 0.02]},
    }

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
        nuis_prior_json=np.asarray(json.dumps(nuis_prior_spec)),
        anchor_grid=anchor_grid,
        anchor_ids=anchor_ids,
        anchor_thetas=anchor_thetas,
        fixed_sobol_thetas=fixed_sobol_thetas,
        nuis_suite_thetas=nuis_suite_thetas,
    )
    print(f"[PREP] Saved {Path(args.shard_dir) / 'prep.npz'} ({time.time() - t0:.1f}s)")


def run_mock_suite_shard(args: argparse.Namespace, suite: str) -> None:
    """Unified sharded N-body PM mock generator for `anchors`, `fixed_sobol`, or `nuis_suite`."""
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

    if suite == "anchors":
        thetas_all = prep["anchor_thetas"]
        ids_all = prep["anchor_ids"]
        seed_base = 100_000
    elif suite == "fixed_sobol":
        thetas_all = prep["fixed_sobol_thetas"]
        ids_all = None
        seed_base = 1_000_000
    elif suite == "nuis_suite":
        thetas_all = prep["nuis_suite_thetas"]
        ids_all = None
        seed_base = 2_000_000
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
    def _run_shared_pm_cosmo(lat, omega_m, sigma_8, b1_0, b1_1, shot_key0, shot_key1):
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

    thetas_loc = thetas_all[i0:i1]
    vecs_2d = np.zeros((n_loc, 146), dtype=np.float64)
    vecs_3d = np.zeros((n_loc, 4 * N_K_3D), dtype=np.float64)

    for loc_i in range(n_loc):
        g_idx = i0 + loc_i
        row = thetas_loc[loc_i]
        s8_i, om_i = float(row[0]), float(row[1])
        sig8_i = s8_i / math.sqrt(om_i / 0.3)
        c_i = make_cosmo(s8_i, om_i, FIDUCIAL_THETA["h"], FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"])

        if suite == "nuis_suite":
            a_ia_i, eta_ia_i = float(row[2]), float(row[3])
            b1_0_i, b1_1_i = float(row[4]), float(row[5])
            cm_i, cn_i, cm2_i, cn2_i = float(row[6]), float(row[7]), float(row[8]), float(row[9])
            nz_src_i = shift_nz_bins(z_grid, nz_src_fid, row[10:13])
            nz_lens_i = shift_nz_bins(z_grid, nz_lens_fid, row[13:15])
        else:
            a_ia_i, eta_ia_i = FIDUCIAL_THETA["A_IA"], FIDUCIAL_THETA["eta_IA"]
            b1_0_i, b1_1_i = FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"]
            cm_i, cn_i, cm2_i, cn2_i = 0.0, 0.0, 0.0, 0.0
            nz_src_i, nz_lens_i = nz_src_fid, nz_lens_fid

        lat = jax.random.normal(jax.random.key(args.seed + seed_base + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sk0 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + seed_base + 300_000 + 2 * g_idx + 1)
        shells, pk3d_vec = _run_shared_pm_cosmo(
            lat, jnp.asarray(om_i), jnp.asarray(sig8_i), jnp.asarray(b1_0_i), jnp.asarray(b1_1_i), sk0, sk1
        )

        kap, fg = beyond2pt.nbody_tomographic_convergence(
            c_i, shells, chi_edges, z_grid, nz_src_i,
            a_ia=a_ia_i, eta_ia=eta_ia_i, a_bar=0.0,
        )
        dg = beyond2pt.nbody_lens_overdensity(
            c_i, shells, chi_edges, z_grid, nz_lens_i,
            b1=(b1_0_i, b1_1_i),
        )
        g1, g2 = kappa_to_shear_maps(kap, nside=nside, lmax=lmax, nthreads=args.nthreads)
        rng = np.random.default_rng(args.seed + seed_base + 600_000 + g_idx)
        n1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        n2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

        if suite == "nuis_suite":
            cr = beyond2pt.BalrogCrowdingParams(c_m=cm_i, c_n=cn_i, c_m2=cm2_i, c_n2=cn2_i)
            e1_j, e2_j = beyond2pt.apply_balrog_crowding(
                jnp.asarray(g1[:, fp_lo]), jnp.asarray(g2[:, fp_lo]),
                jnp.asarray(n1), jnp.asarray(n2),
                jnp.asarray(np.asarray(fg[fp_lo], dtype=np.float64)), cr, crowding_std=fg_std,
            )
            e1_fp, e2_fp = np.asarray(e1_j, dtype=np.float64), np.asarray(e2_j, dtype=np.float64)
        else:
            e1_fp = g1[:, fp_lo] + n1
            e2_fp = g2[:, fp_lo] + n2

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
    if ids_all is not None:
        save_kw["anchor_ids"] = ids_all[i0:i1]
    _atomic_save_npz(Path(args.tmp_dir), out_path, **save_kw)
    print(f"[{suite.upper()} shard {shard_id:03d}] Saved {out_path} ({time.time() - t0:.1f}s)")


def _lw_cov_and_prec(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    n = y.shape[0]
    mu = np.mean(y, axis=0)
    sd = np.maximum(np.std(y, axis=0, ddof=1), 1e-30)
    z = (y - mu[None, :]) / sd[None, :]
    r_emp = (z.T @ z) / max(n - 1, 1)
    r_lw, rho_lw = um.ledoit_wolf_corr(r_emp, n)
    cov = (r_lw * sd[:, None]) * sd[None, :]
    cov = 0.5 * (cov + cov.T)
    r_inv = np.linalg.pinv(r_lw, rcond=1e-10)
    prec = (r_inv / sd[:, None]) / sd[None, :]
    prec = 0.5 * (prec + prec.T)
    eigs = np.linalg.eigvalsh(0.5 * (r_lw + r_lw.T))
    min_eig = float(np.min(eigs))
    cond = float(np.max(eigs) / max(min_eig, 1e-30))
    return cov, prec, float(rho_lw), min_eig, cond


def _extract_probe_features(
    d_all: np.ndarray,
    d_mean: np.ndarray,
    b_moped: np.ndarray,
    std_ref: np.ndarray,
    include_b2pt: bool,
) -> np.ndarray:
    """Combine MOPED scores with per-probe whitened RMS excursion features."""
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


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    prep = np.load(shard_dir / "prep.npz")
    area_unions = float(prep["area_unions"])
    area_overlap = float(prep["area_overlap"])
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    nuis_prior_spec = json.loads(str(prep["nuis_prior_json"]))
    anchor_grid = prep["anchor_grid"]  # (9, 2)

    anc_files = sorted(shard_dir.glob("anchors_shard_*.npz"))
    fix_files = sorted(shard_dir.glob("fixed_sobol_shard_*.npz"))
    nuis_files = sorted(shard_dir.glob("nuis_suite_shard_*.npz"))
    assert len(anc_files) > 0 and len(fix_files) > 0 and len(nuis_files) > 0, "Missing shard files!"

    anc_thetas = np.concatenate([np.load(f)["thetas"] for f in anc_files], axis=0)
    anc_ids = np.concatenate([np.load(f)["anchor_ids"] for f in anc_files], axis=0)
    anc_2d_full = np.concatenate([np.load(f)["vecs_2d"] for f in anc_files], axis=0)
    anc_3d = np.concatenate([np.load(f)["vecs_3d"] for f in anc_files], axis=0)

    fix_thetas = np.concatenate([np.load(f)["thetas"] for f in fix_files], axis=0)
    fix_2d_full = np.concatenate([np.load(f)["vecs_2d"] for f in fix_files], axis=0)
    fix_3d = np.concatenate([np.load(f)["vecs_3d"] for f in fix_files], axis=0)

    nuis_thetas = np.concatenate([np.load(f)["thetas"] for f in nuis_files], axis=0)
    nuis_2d_full = np.concatenate([np.load(f)["vecs_2d"] for f in nuis_files], axis=0)
    nuis_3d = np.concatenate([np.load(f)["vecs_3d"] for f in nuis_files], axis=0)

    # Drop redundant 2D C_ell^{gg} (indices 30:38) when combining with 3D P_ell(k) -> 138-D 2D vector
    idx_2d = np.concatenate([np.arange(0, 30), np.arange(38, 146)])
    anc_2d = anc_2d_full[:, idx_2d]
    fix_2d = fix_2d_full[:, idx_2d]
    nuis_2d = nuis_2d_full[:, idx_2d]

    print(
        f"[ANALYZE] Loaded {anc_thetas.shape[0]} anchor mocks (9 cosmologies), "
        f"{fix_thetas.shape[0]} fixed-nuisance mocks, {nuis_thetas.shape[0]} nuisance-varied mocks."
    )
    assert anc_thetas.shape[0] == N_ANCHOR_TOTAL, f"Expected {N_ANCHOR_TOTAL} anchor mocks, got {anc_thetas.shape[0]}"
    assert fix_thetas.shape[0] == N_FIXED_TOTAL, f"Expected {N_FIXED_TOTAL} fixed mocks, got {fix_thetas.shape[0]}"
    assert nuis_thetas.shape[0] == N_NUIS_TOTAL, f"Expected {N_NUIS_TOTAL} nuis mocks, got {nuis_thetas.shape[0]}"

    # =========================================================================
    # PILLAR 1: Cosmology-Dependent C(theta) vs Fixed-C vs SBI Decomposition
    # =========================================================================
    print("[PILLAR 1] Building SPD C(S_8, Omega_m) emulator & comparing Fixed-C vs C(theta) vs SBI...")
    th_fix_tr = fix_thetas[:N_FIXED_TRAIN]
    th_fix_va = fix_thetas[N_FIXED_TRAIN : N_FIXED_TRAIN + N_FIXED_VAL]
    th_fix_te = fix_thetas[N_FIXED_TRAIN + N_FIXED_VAL :]

    pillar1 = {}
    p1_plot_data = {}

    for probe_name, inc_b2pt in [("2pt_only_3x2pt_3d", False), ("unified_3x2pt_3d_b2pt", True)]:
        if inc_b2pt:
            y_anc = np.concatenate([anc_2d, anc_3d], axis=1)  # (1800, 210)
            y_fix = np.concatenate([fix_2d, fix_3d], axis=1)  # (1200, 210)
        else:
            y_anc = np.concatenate([anc_2d[:, :54], anc_3d], axis=1)  # (1800, 126)
            y_fix = np.concatenate([fix_2d[:, :54], fix_3d], axis=1)  # (1200, 126)

        y_fix_tr = y_fix[:N_FIXED_TRAIN]
        y_fix_va = y_fix[N_FIXED_TRAIN : N_FIXED_TRAIN + N_FIXED_VAL]
        y_fix_te = y_fix[N_FIXED_TRAIN + N_FIXED_VAL :]

        # Compute LW-shrunk SPD covariances at all 9 anchor cosmologies
        n_anc = anchor_grid.shape[0]
        cov_anchors = np.zeros((n_anc, y_anc.shape[1], y_anc.shape[1]), dtype=np.float64)
        anchor_rhos = []
        anchor_min_eigs = []
        anchor_std_ratios = []
        for k in range(n_anc):
            sel = anc_ids == k
            ck, _, rk, mek, _ = _lw_cov_and_prec(y_anc[sel])
            cov_anchors[k] = ck
            anchor_rhos.append(rk)
            anchor_min_eigs.append(mek)

        # Center anchor (index 4 = (0.79, 0.315)) is the fixed-covariance baseline
        center_idx = 4
        cov_fid, prec_fid, rho_fid, min_eig_fid, cond_fid = _lw_cov_and_prec(y_anc[anc_ids == center_idx])
        std_fid = np.sqrt(np.maximum(np.diag(cov_fid), 1e-30))
        d_mean_fid = np.mean(y_anc[anc_ids == center_idx], axis=0)

        for k in range(n_anc):
            std_k = np.sqrt(np.maximum(np.diag(cov_anchors[k]), 1e-30))
            anchor_std_ratios.append(float(np.median(std_k / std_fid)))

        cov_emu = sm.CosmologyCovarianceEmulator.fit(anchor_grid, cov_anchors, degree=2, ridge=1e-4)
        cov_emu_diag = cov_emu.anchor_fit_diagnostics(anchor_grid, cov_anchors)

        # Fit degree-2 mean emulator on anchors + fixed_train+val (2,800 mocks -> near-zero emulator residual!)
        mean_emu = sm.PolynomialMeanEmulator.fit(
            np.concatenate([anc_thetas, th_fix_tr, th_fix_va], axis=0),
            np.concatenate([y_anc, y_fix_tr, y_fix_va], axis=0),
            degree=2, ridge=1e-3,
        )
        # Also fit Wave-8-matched 1,000-mock mean emulator as an ablation to isolate emulator error
        mean_emu_1k = sm.PolynomialMeanEmulator.fit(
            np.concatenate([th_fix_tr, th_fix_va], axis=0),
            np.concatenate([y_fix_tr, y_fix_va], axis=0),
            degree=2, ridge=1e-3,
        )

        # 1) Full-D Fixed-covariance Gaussian posterior on 200 held-out test mocks
        gau_fix = sm.gaussian_posterior_grid_2d(
            y_fix_te, mean_emu, prec_fid, SBI_PRIOR_BOUNDS, n_grid=100, n_samples=2000, seed=101
        )
        gau_fix_1k = sm.gaussian_posterior_grid_2d(
            y_fix_te, mean_emu_1k, prec_fid, SBI_PRIOR_BOUNDS, n_grid=100, n_samples=2000, seed=101
        )

        # 2) Full-D Cosmology-dependent C(theta) Gaussian posterior on identical 200 held-out test mocks
        gau_cth = sm.gaussian_posterior_grid_2d_cosmo_cov(
            y_fix_te, mean_emu, cov_emu, SBI_PRIOR_BOUNDS,
            n_grid=80, n_samples=2000, batch_grid=128, include_logdet=True, seed=102,
        )

        # 3) Exact pure 2D linear MOPED space (D=2 << N=200/anchor -> noiseless unshrunk C(theta)!)
        th_c = np.array([[FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"]]])
        eps_fd = 1e-3
        jac_s8 = (mean_emu.predict(th_c + np.array([[eps_fd, 0.0]])) - mean_emu.predict(th_c - np.array([[eps_fd, 0.0]])))[0] / (2 * eps_fd)
        jac_om = (mean_emu.predict(th_c + np.array([[0.0, eps_fd]])) - mean_emu.predict(th_c - np.array([[0.0, eps_fd]])))[0] / (2 * eps_fd)
        b_moped, fisher_frac = sm.moped_compression_matrix(np.column_stack([jac_s8, jac_om]), prec_fid, cov=cov_fid)

        # Pure 2D linear MOPED coordinates (100% Fisher-preserving, zero nonlinear RMS distortion)
        m_anc = (y_anc - d_mean_fid[None, :]) @ b_moped.T
        m_tr = (y_fix_tr - d_mean_fid[None, :]) @ b_moped.T
        m_va = (y_fix_va - d_mean_fid[None, :]) @ b_moped.T
        m_te = (y_fix_te - d_mean_fid[None, :]) @ b_moped.T

        # Unshrunk exact 2x2 anchor covariances (N=200 >> D=2 -> zero shrinkage noise!)
        cov_anc_comp = np.stack([np.cov(m_anc[anc_ids == k], rowvar=False) for k in range(n_anc)], axis=0)
        cov_fid_c = cov_anc_comp[center_idx]
        prec_fid_c = np.linalg.inv(cov_fid_c)
        rho_fid_c = 0.0
        cov_emu_comp = sm.CosmologyCovarianceEmulator.fit(anchor_grid, cov_anc_comp, degree=2, ridge=1e-5)
        cov_emu_comp_diag = cov_emu_comp.anchor_fit_diagnostics(anchor_grid, cov_anc_comp)
        mean_emu_comp = sm.PolynomialMeanEmulator.fit(
            np.concatenate([anc_thetas, th_fix_tr, th_fix_va], axis=0),
            np.concatenate([m_anc, m_tr, m_va], axis=0),
            degree=2, ridge=1e-5,
        )
        gau_comp_fix = sm.gaussian_posterior_grid_2d(
            m_te, mean_emu_comp, prec_fid_c, SBI_PRIOR_BOUNDS, n_grid=100, n_samples=2000, seed=103
        )
        gau_comp_cth = sm.gaussian_posterior_grid_2d_cosmo_cov(
            m_te, mean_emu_comp, cov_emu_comp, SBI_PRIOR_BOUNDS,
            n_grid=100, n_samples=2000, batch_grid=256, include_logdet=True, seed=104,
        )

        # 4) Pure-JAX MDN NPE (SBI) on identical 200 held-out test mocks (MOPED + probe RMS)
        t_tr = _extract_probe_features(y_fix_tr, d_mean_fid, b_moped, std_fid, inc_b2pt)
        t_va = _extract_probe_features(y_fix_va, d_mean_fid, b_moped, std_fid, inc_b2pt)
        t_te = _extract_probe_features(y_fix_te, d_mean_fid, b_moped, std_fid, inc_b2pt)
        mdn_fix = sm.ConditionalMDNEnsemble.train(
            t_tr, th_fix_tr, t_va, th_fix_va, SBI_PRIOR_BOUNDS,
            n_ensemble=5, n_comp=6, hidden_dims=(64, 64), n_epochs=500, batch_size=64,
            lr=2e-3, weight_decay=2e-3, patience=60, seed=2026,
        )
        sbi_samps = mdn_fix.sample(t_te, n_samples=2000, seed=202)

        # Evaluate SBC, TARP, and summary metrics for all posteriors
        sbc_fix = sm.sbc_rank_test(gau_fix["samples"], th_fix_te, ("S_8", "Omega_m"))
        sbc_fix_1k = sm.sbc_rank_test(gau_fix_1k["samples"], th_fix_te, ("S_8", "Omega_m"))
        sbc_cth = sm.sbc_rank_test(gau_cth["samples"], th_fix_te, ("S_8", "Omega_m"))
        sbc_c_fix = sm.sbc_rank_test(gau_comp_fix["samples"], th_fix_te, ("S_8", "Omega_m"))
        sbc_c_cth = sm.sbc_rank_test(gau_comp_cth["samples"], th_fix_te, ("S_8", "Omega_m"))
        sbc_sbi = sm.sbc_rank_test(sbi_samps, th_fix_te, ("S_8", "Omega_m"))

        tarp_fix = sm.tarp_coverage_test(gau_fix["samples"], th_fix_te, seed=404)
        tarp_fix_1k = sm.tarp_coverage_test(gau_fix_1k["samples"], th_fix_te, seed=404)
        tarp_cth = sm.tarp_coverage_test(gau_cth["samples"], th_fix_te, seed=404)
        tarp_c_fix = sm.tarp_coverage_test(gau_comp_fix["samples"], th_fix_te, seed=404)
        tarp_c_cth = sm.tarp_coverage_test(gau_comp_cth["samples"], th_fix_te, seed=404)
        tarp_sbi = sm.tarp_coverage_test(sbi_samps, th_fix_te, seed=404)

        met_fix = sm.posterior_summary_metrics(gau_fix["samples"], th_fix_te, ("S_8", "Omega_m"))
        met_cth = sm.posterior_summary_metrics(gau_cth["samples"], th_fix_te, ("S_8", "Omega_m"))
        met_c_fix = sm.posterior_summary_metrics(gau_comp_fix["samples"], th_fix_te, ("S_8", "Omega_m"))
        met_c_cth = sm.posterior_summary_metrics(gau_comp_cth["samples"], th_fix_te, ("S_8", "Omega_m"))
        met_sbi = sm.posterior_summary_metrics(sbi_samps, th_fix_te, ("S_8", "Omega_m"))

        # Quantify fraction of Gaussian under-coverage cured by noiseless compressed C(theta)
        # vs irreducible higher-order non-Gaussianity (and full-D C(theta) shrinkage trap)
        def _cured_frac(val_fix: float, val_cth: float, target: float) -> float:
            def_fix = max(target - val_fix, 0.0)
            if def_fix < 1e-6:
                return 0.0
            return float(np.clip((val_cth - val_fix) / def_fix, -1.0, 1.5))

        def _excess_cured_frac(val_fix: float, val_cth: float, target: float) -> float:
            exc_fix = max(val_fix - target, 0.0)
            if exc_fix < 1e-6:
                return 0.0
            return float(np.clip((val_fix - val_cth) / exc_fix, -1.0, 1.5))

        c68_cf = 0.5 * (sbc_c_fix["per_param"]["S_8"]["coverage_68"] + sbc_c_fix["per_param"]["Omega_m"]["coverage_68"])
        c68_cc = 0.5 * (sbc_c_cth["per_param"]["S_8"]["coverage_68"] + sbc_c_cth["per_param"]["Omega_m"]["coverage_68"])
        c95_cf = 0.5 * (sbc_c_fix["per_param"]["S_8"]["coverage_95"] + sbc_c_fix["per_param"]["Omega_m"]["coverage_95"])
        c95_cc = 0.5 * (sbc_c_cth["per_param"]["S_8"]["coverage_95"] + sbc_c_cth["per_param"]["Omega_m"]["coverage_95"])
        rz_cf = 0.5 * (sbc_c_fix["per_param"]["S_8"]["rms_zscore"] + sbc_c_fix["per_param"]["Omega_m"]["rms_zscore"])
        rz_cc = 0.5 * (sbc_c_cth["per_param"]["S_8"]["rms_zscore"] + sbc_c_cth["per_param"]["Omega_m"]["rms_zscore"])

        decomp = {
            "compressed_cov68_deficit_cured_by_C_theta_frac": _cured_frac(c68_cf, c68_cc, 0.6827),
            "compressed_cov95_deficit_cured_by_C_theta_frac": _cured_frac(c95_cf, c95_cc, 0.9545),
            "compressed_rmsz_excess_cured_by_C_theta_frac": _excess_cured_frac(rz_cf, rz_cc, 1.0),
            "compressed_tarp_iae_reduced_by_C_theta_frac": _excess_cured_frac(tarp_c_fix["integrated_abs_error"], tarp_c_cth["integrated_abs_error"], 0.0),
            "irreducible_cov68_deficit_after_C_theta": float(0.6827 - c68_cc),
            "irreducible_cov95_deficit_after_C_theta": float(0.9545 - c95_cc),
            "irreducible_rmsz_after_C_theta": float(rz_cc),
            "full_dim_cov68_fix": float(0.5 * (sbc_fix["per_param"]["S_8"]["coverage_68"] + sbc_fix["per_param"]["Omega_m"]["coverage_68"])),
            "full_dim_cov68_cth": float(0.5 * (sbc_cth["per_param"]["S_8"]["coverage_68"] + sbc_cth["per_param"]["Omega_m"]["coverage_68"])),
        }

        pillar1[probe_name] = {
            "n_dim_data": int(y_anc.shape[1]),
            "n_dim_compressed": int(m_anc.shape[1]),
            "anchor_lw_rhos": anchor_rhos,
            "anchor_min_corr_eigs": anchor_min_eigs,
            "anchor_median_std_ratio_vs_fid": anchor_std_ratios,
            "cov_emulator_diagnostics": cov_emu_diag,
            "cov_emulator_compressed_diagnostics": cov_emu_comp_diag,
            "compressed_fid_lw_rho": float(rho_fid_c),
            "cosmo_cov_min_grid_eig": float(gau_cth["min_grid_eig"]),
            "moped_fisher_preserved_frac": fisher_frac.tolist(),
            "fixed_cov_gaussian": {"sbc": sbc_fix, "tarp": tarp_fix, "metrics": met_fix},
            "fixed_cov_gaussian_1k_emu_ablation": {"sbc": sbc_fix_1k, "tarp": tarp_fix_1k},
            "cosmo_cov_gaussian": {"sbc": sbc_cth, "tarp": tarp_cth, "metrics": met_cth},
            "compressed_fixed_cov_gaussian": {"sbc": sbc_c_fix, "tarp": tarp_c_fix, "metrics": met_c_fix},
            "compressed_cosmo_cov_gaussian": {"sbc": sbc_c_cth, "tarp": tarp_c_cth, "metrics": met_c_cth},
            "sbi_mdn": {"sbc": sbc_sbi, "tarp": tarp_sbi, "metrics": met_sbi, "val_losses": [float(v) for v in mdn_fix.val_losses]},
            "decomposition": decomp,
        }
        p1_plot_data[probe_name] = {
            "anchor_std_ratios": np.asarray(anchor_std_ratios).reshape(len(ANCHOR_S8), len(ANCHOR_OM)),
        }
        print(
            f"       [{probe_name}] Pure 2D MOPED (D={m_anc.shape[1]}, unshrunk) 68% cov: "
            f"FixC={c68_cf:.3f} -> C(th)={c68_cc:.3f} -> "
            f"SBI={0.5 * (sbc_sbi['per_param']['S_8']['coverage_68'] + sbc_sbi['per_param']['Omega_m']['coverage_68']):.3f} | "
            f"TARP IAE: FixC={tarp_c_fix['integrated_abs_error']:.3f}, C(th)={tarp_c_cth['integrated_abs_error']:.3f} (p={tarp_c_cth['ks_pvalue']:.3f}), "
            f"SBI={tarp_sbi['integrated_abs_error']:.3f} (p={tarp_sbi['ks_pvalue']:.3f}) | "
            f"C(th) cures {100*decomp['compressed_cov68_deficit_cured_by_C_theta_frac']:.1f}% of cov68 deficit"
        )

    # =========================================================================
    # PILLAR 2: Nuisance-Amortized SBI/SBC/TARP on 3,000 Train / 300 Test Mocks
    # =========================================================================
    print("[PILLAR 2] Training Nuisance-Amortized SBI on 3,000 mocks & running SBC/TARP on 300 held-out mocks...")
    th_nuis_full_tr = nuis_thetas[:N_NUIS_TRAIN]
    th_nuis_full_va = nuis_thetas[N_NUIS_TRAIN : N_NUIS_TRAIN + N_NUIS_VAL]
    th_nuis_full_te = nuis_thetas[N_NUIS_TRAIN + N_NUIS_VAL :]

    th_cosmo_tr = th_nuis_full_tr[:, :2]
    th_cosmo_va = th_nuis_full_va[:, :2]
    th_cosmo_te = th_nuis_full_te[:, :2]

    th_fid_15 = np.array([
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"],
        FIDUCIAL_THETA["A_IA"], FIDUCIAL_THETA["eta_IA"],
        FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"],
        balrog_cal["empirical_cm"], balrog_cal["empirical_cn"],
        balrog_cal["empirical_cm2"], balrog_cal["empirical_cn2"],
        0.0, 0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float64)

    pillar2 = {}
    p2_plot_data = {}

    for probe_name, inc_b2pt in [("2pt_only_3x2pt_3d", False), ("unified_3x2pt_3d_b2pt", True)]:
        if inc_b2pt:
            y_all = np.concatenate([nuis_2d, nuis_3d], axis=1)  # (3600, 210)
        else:
            y_all = np.concatenate([nuis_2d[:, :54], nuis_3d], axis=1)  # (3600, 126)

        y_tr = y_all[:N_NUIS_TRAIN]
        y_va = y_all[N_NUIS_TRAIN : N_NUIS_TRAIN + N_NUIS_VAL]
        y_te = y_all[N_NUIS_TRAIN + N_NUIS_VAL :]

        # Fit 15-parameter + nuisance-marginalized MOPED compressor strictly on training mocks
        comp = sm.fit_multiparam_moped_compressor(
            th_nuis_full_tr, y_tr, theta_fid=th_fid_15, n_cosmo=2, degree=1, ridge=1e-3, lw_shrink=0.05
        )
        # Compact, high-SNR feature bank: 2 nuisance-marginalized cosmology MOPED modes +
        # 7 dominant raw MOPED modes (S_8, Om, A_IA, eta_IA, b1_0, b1_1, c_n) + per-probe RMS
        b_sel = np.vstack([comp["b_marg_cosmo"], comp["b_moped"][[0, 1, 2, 3, 4, 5, 7]]])
        t_tr = _extract_probe_features(y_tr, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_va = _extract_probe_features(y_va, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)
        t_te = _extract_probe_features(y_te, comp["d_mean"], b_sel, comp["std_res"], inc_b2pt)

        # Full 3,000-mock 10-member MDN NPE ensemble targeting marginal (S_8, Omega_m)
        mdn_3k = sm.ConditionalMDNEnsemble.train(
            t_tr, th_cosmo_tr, t_va, th_cosmo_va, SBI_PRIOR_BOUNDS,
            n_ensemble=10, n_comp=6, hidden_dims=(64, 64), n_epochs=800, batch_size=128,
            lr=2e-3, weight_decay=5e-4, patience=80, seed=5026,
        )
        samps_3k = mdn_3k.sample(t_te, n_samples=2000, seed=505)

        sbc_3k = sm.sbc_rank_test(samps_3k, th_cosmo_te, ("S_8", "Omega_m"))
        tarp_3k = sm.tarp_coverage_test(samps_3k, th_cosmo_te, seed=606)
        met_3k = sm.posterior_summary_metrics(samps_3k, th_cosmo_te, ("S_8", "Omega_m"))

        # Training-size scaling ablation (N_train = 900 vs 1,800 vs 3,000 on identical 300 held-out test mocks)
        scaling = {}
        for n_sub in (900, 1800, 3000):
            if n_sub == 3000:
                scaling["3000"] = {"sbc": sbc_3k, "tarp": tarp_3k, "metrics": met_3k}
                continue
            comp_sub = sm.fit_multiparam_moped_compressor(
                th_nuis_full_tr[:n_sub], y_tr[:n_sub], theta_fid=th_fid_15, n_cosmo=2, degree=1, ridge=1e-3, lw_shrink=0.05
            )
            b_sel_sub = np.vstack([comp_sub["b_marg_cosmo"], comp_sub["b_moped"][[0, 1, 2, 3, 4, 5, 7]]])
            ts_tr = _extract_probe_features(y_tr[:n_sub], comp_sub["d_mean"], b_sel_sub, comp_sub["std_res"], inc_b2pt)
            ts_va = _extract_probe_features(y_va, comp_sub["d_mean"], b_sel_sub, comp_sub["std_res"], inc_b2pt)
            ts_te = _extract_probe_features(y_te, comp_sub["d_mean"], b_sel_sub, comp_sub["std_res"], inc_b2pt)
            mdn_sub = sm.ConditionalMDNEnsemble.train(
                ts_tr, th_cosmo_tr[:n_sub], ts_va, th_cosmo_va, SBI_PRIOR_BOUNDS,
                n_ensemble=5, n_comp=6, hidden_dims=(64, 64), n_epochs=800, batch_size=128,
                lr=2e-3, weight_decay=5e-4, patience=80, seed=5026 + n_sub,
            )
            samps_sub = mdn_sub.sample(ts_te, n_samples=2000, seed=505)
            scaling[str(n_sub)] = {
                "sbc": sm.sbc_rank_test(samps_sub, th_cosmo_te, ("S_8", "Omega_m")),
                "tarp": sm.tarp_coverage_test(samps_sub, th_cosmo_te, seed=606),
                "metrics": sm.posterior_summary_metrics(samps_sub, th_cosmo_te, ("S_8", "Omega_m")),
            }

        pillar2[probe_name] = {
            "n_dim_data": int(y_all.shape[1]),
            "n_dim_features": int(t_tr.shape[1]),
            "n_train": N_NUIS_TRAIN,
            "n_val": N_NUIS_VAL,
            "n_test": N_NUIS_TEST,
            "n_nuisances_amortized": len(NUIS_PARAM_NAMES) - 2,
            "moped_fisher_preserved_frac": comp["fisher_preserved_frac"].tolist(),
            "mdn_3k_val_losses": [float(v) for v in mdn_3k.val_losses],
            "sbc": sbc_3k,
            "tarp": tarp_3k,
            "metrics": met_3k,
            "n_train_scaling": scaling,
        }
        p2_plot_data[probe_name] = {
            "samples": samps_3k,
            "theta_true": th_cosmo_te,
        }
        print(
            f"       [{probe_name}] Nuisance-amortized SBI (3k): "
            f"bias S8={sbc_3k['per_param']['S_8']['mean_bias_sigma']:+.3f}sig, "
            f"Om={sbc_3k['per_param']['Omega_m']['mean_bias_sigma']:+.3f}sig | "
            f"TARP 68/95={tarp_3k['ecp_68']:.3f}/{tarp_3k['ecp_95']:.3f} (KS p={tarp_3k['ks_pvalue']:.3f}) | "
            f"epistemic std/RMSE: S8={met_3k['epistemic_width_ratio']['S_8']:.3f}, Om={met_3k['epistemic_width_ratio']['Omega_m']:.3f} | "
            f"median FoM={met_3k['median_fom_2d']:.1f}"
        )

    # Exact per-mock marginal (S_8, Omega_m) FoM gain of unified+b2pt over 2pt_only under full nuisance marginalization
    s_2pt = p2_plot_data["2pt_only_3x2pt_3d"]["samples"]
    s_uni = p2_plot_data["unified_3x2pt_3d_b2pt"]["samples"]
    foms_2pt = np.array([1.0 / math.sqrt(max(float(np.linalg.det(np.cov(s_2pt[i], rowvar=False))), 1e-30)) for i in range(N_NUIS_TEST)])
    foms_uni = np.array([1.0 / math.sqrt(max(float(np.linalg.det(np.cov(s_uni[i], rowvar=False))), 1e-30)) for i in range(N_NUIS_TEST)])
    fom_ratios = foms_uni / np.maximum(foms_2pt, 1e-30)

    pillar2["marginal_fom_gain_unified_over_2pt"] = {
        "median_fom_2pt": float(np.median(foms_2pt)),
        "median_fom_unified": float(np.median(foms_uni)),
        "ratio_of_medians": float(np.median(foms_uni) / max(float(np.median(foms_2pt)), 1e-30)),
        "median_per_mock_fom_gain": float(np.median(fom_ratios)),
        "iqr_per_mock_fom_gain": [float(np.quantile(fom_ratios, 0.25)), float(np.quantile(fom_ratios, 0.75))],
        "frac_mocks_with_positive_gain": float(np.mean(fom_ratios > 1.0)),
    }
    print(
        f"       [PILLAR 2 FoM GAIN] Marginal (S_8, Omega_m) FoM under 13-nuisance amortization: "
        f"2pt={np.median(foms_2pt):.1f} -> unified+b2pt={np.median(foms_uni):.1f} "
        f"(median gain = {np.median(fom_ratios):.3f}x, +{100*(np.median(fom_ratios)-1):.1f}%)"
    )

    results = {
        "strictly_mock_based": True,
        "blinding_wall_verified": True,
        "n_anchor_mocks": int(anc_thetas.shape[0]),
        "n_fixed_mocks": int(fix_thetas.shape[0]),
        "n_nuisance_mocks": int(nuis_thetas.shape[0]),
        "area_unions_deg2": area_unions,
        "area_overlap_deg2": area_overlap,
        "sbi_prior_bounds": {"S_8": list(SBI_PRIOR_BOUNDS[0]), "Omega_m": list(SBI_PRIOR_BOUNDS[1])},
        "balrog_30tile_calibration": balrog_cal,
        "nuisance_prior_spec": nuis_prior_spec,
        "pillar1_cosmo_cov_vs_nongaussian": pillar1,
        "pillar2_nuisance_amortized_sbi": pillar2,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ANALYZE] Saved {out_json}")

    # =========================================================================
    # FIGURES (3 publication-grade figures in fig_dir)
    # =========================================================================
    _make_figure_cosmo_cov_decomp(results, p1_plot_data, fig_dir / "r3_w9_cosmo_cov_vs_nongaussian_decomp.png")
    _make_figure_nuisance_sbi_coverage(results, p2_plot_data, fig_dir / "r3_w9_nuisance_amortized_sbi_tarp_sbc.png")
    _make_figure_nuisance_fom_contours(results, p2_plot_data, fom_ratios, fig_dir / "r3_w9_nuisance_amortized_fom_contours.png")
    print(f"[ANALYZE] Generated all 3 figures in {fig_dir} ({time.time() - t0:.1f}s)")


def _make_figure_cosmo_cov_decomp(results: dict, p1_plot_data: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    p_uni = results["pillar1_cosmo_cov_vs_nongaussian"]["unified_3x2pt_3d_b2pt"]
    p_2pt = results["pillar1_cosmo_cov_vs_nongaussian"]["2pt_only_3x2pt_3d"]

    # Panel (a): Joint 2D TARP coverage curves (Fixed-C vs C(theta) vs SBI)
    ax = axes[0]
    cred = np.asarray(p_uni["sbi_mdn"]["tarp"]["credibility_levels"])
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7, label="Ideal calibration")
    for key, lbl, col, ls in [
        ("fixed_cov_gaussian", "Full-D Fixed-$C$ Gauss", "#dc2626", "--"),
        ("compressed_fixed_cov_gaussian", "MOPED Fixed-$C$ Gauss", "#ea580c", "-"),
        ("compressed_cosmo_cov_gaussian", "MOPED $C(\\theta)$ Gauss", "#eab308", "-"),
        ("sbi_mdn", "Pure-JAX SBI (unified+b2pt)", "#2563eb", "-"),
    ]:
        t = p_uni[key]["tarp"]
        ecp = np.asarray(t["ecp_mean"])
        err = np.asarray(t["ecp_std"])
        ax.plot(cred, ecp, ls=ls, color=col, lw=2.1, label=f"{lbl} (p={t['ks_pvalue']:.2f})")
        if key in ("compressed_cosmo_cov_gaussian", "sbi_mdn"):
            ax.fill_between(cred, np.clip(ecp - err, 0, 1), np.clip(ecp + err, 0, 1), color=col, alpha=0.14)
    ax.set_xlabel("Nominal credibility level $1 - \\alpha$")
    ax.set_ylabel("Empirical coverage probability (TARP)")
    ax.set_title("(a) Joint 2D TARP: Fixed-$C$ vs $C(\\theta)$ vs SBI")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel (b): Marginal 68% & 95% coverage decomposition
    ax = axes[1]
    methods = ["Full-D\nFixed-$C$", "MOPED\nFixed-$C$", "MOPED\n$C(\\theta)$", "Pure-JAX\nSBI"]
    mkeys = ["fixed_cov_gaussian", "compressed_fixed_cov_gaussian", "compressed_cosmo_cov_gaussian", "sbi_mdn"]
    x = np.arange(len(methods))
    w = 0.26
    c68_2pt = [0.5 * (p_2pt[k]["sbc"]["per_param"]["S_8"]["coverage_68"] + p_2pt[k]["sbc"]["per_param"]["Omega_m"]["coverage_68"]) for k in mkeys]
    c68_uni = [0.5 * (p_uni[k]["sbc"]["per_param"]["S_8"]["coverage_68"] + p_uni[k]["sbc"]["per_param"]["Omega_m"]["coverage_68"]) for k in mkeys]
    c95_uni = [0.5 * (p_uni[k]["sbc"]["per_param"]["S_8"]["coverage_95"] + p_uni[k]["sbc"]["per_param"]["Omega_m"]["coverage_95"]) for k in mkeys]

    ax.bar(x - w, c68_2pt, width=w, color="#0d9488", alpha=0.85, label="2pt only (68% cov)")
    ax.bar(x, c68_uni, width=w, color="#2563eb", alpha=0.88, label="Unified+b2pt (68% cov)")
    ax.bar(x + w, c95_uni, width=w, color="#6366f1", alpha=0.55, label="Unified+b2pt (95% cov)")
    ax.axhline(0.6827, color="#1e3a8a", ls="--", lw=1.2, label="Nominal 68.3%")
    ax.axhline(0.9545, color="#4338ca", ls=":", lw=1.2, label="Nominal 95.5%")
    for xi, v in zip(x, c68_uni):
        ax.text(xi, v + 0.015, f"{100*v:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#1e3a8a")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.8)
    ax.set_ylim(0.35, 1.08)
    ax.set_ylabel("Empirical Marginal Coverage")
    ax.set_title("(b) $C(\\theta)$ Cure vs Irreducible Non-Gaussianity")
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Anchor covariance amplitude scaling across (S_8, Omega_m)
    ax = axes[2]
    grid_uni = p1_plot_data["unified_3x2pt_3d_b2pt"]["anchor_std_ratios"]
    im = ax.imshow(
        grid_uni.T, origin="lower", aspect="auto", cmap="viridis",
        extent=[ANCHOR_S8[0] - 0.035, ANCHOR_S8[-1] + 0.035, ANCHOR_OM[0] - 0.03, ANCHOR_OM[-1] + 0.03],
    )
    for i, s8 in enumerate(ANCHOR_S8):
        for j, om in enumerate(ANCHOR_OM):
            ax.text(s8, om, f"{grid_uni[i, j]:.2f}$\\times$", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Median $\\sigma(\\theta) / \\sigma_{\\rm fid}$")
    ax.set_xlabel("$S_8$")
    ax.set_ylabel("$\\Omega_m$")
    ax.set_title("(c) 9-Anchor Covariance Scaling (Unified+b2pt)")

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _make_figure_nuisance_sbi_coverage(results: dict, p2_plot_data: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    p_2pt = results["pillar2_nuisance_amortized_sbi"]["2pt_only_3x2pt_3d"]
    p_uni = results["pillar2_nuisance_amortized_sbi"]["unified_3x2pt_3d_b2pt"]

    # Panel (a): Joint 2D TARP coverage on 300 held-out nuisance-varied mocks
    ax = axes[0]
    cred = np.asarray(p_uni["tarp"]["credibility_levels"])
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7, label="Ideal calibration")
    ax.fill_between(cred, np.clip(cred - 0.03, 0, 1), np.clip(cred + 0.03, 0, 1), color="#94a3b8", alpha=0.18, label="$\\pm 3\\%$ target band")
    for pdata, lbl, col in [
        (p_2pt, "2pt only (3k NPE)", "#0d9488"),
        (p_uni, "Unified+b2pt (3k NPE)", "#2563eb"),
    ]:
        t = pdata["tarp"]
        ecp = np.asarray(t["ecp_mean"])
        err = np.asarray(t["ecp_std"])
        ax.plot(cred, ecp, color=col, lw=2.3, label=f"{lbl}: 68%={100*t['ecp_68']:.1f}%, p={t['ks_pvalue']:.2f}")
        ax.fill_between(cred, np.clip(ecp - err, 0, 1), np.clip(ecp + err, 0, 1), color=col, alpha=0.14)
    ax.set_xlabel("Nominal credibility level $1 - \\alpha$")
    ax.set_ylabel("Empirical coverage probability (TARP)")
    ax.set_title("(a) Nuisance-Amortized TARP (300 Held-Out Mocks)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel (b): Marginal SBC rank histograms for S_8 and Omega_m (unified+b2pt)
    ax = axes[1]
    edges = np.asarray(p_uni["sbc"]["per_param"]["S_8"]["rank_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = 0.42 * (edges[1] - edges[0])
    h_s8 = np.asarray(p_uni["sbc"]["per_param"]["S_8"]["rank_hist"])
    h_om = np.asarray(p_uni["sbc"]["per_param"]["Omega_m"]["rank_hist"])
    expected = p_uni["n_test"] / len(h_s8)
    ax.bar(centers - w / 2, h_s8, width=w, color="#2563eb", alpha=0.85, label=f"$S_8$ (KS p={p_uni['sbc']['per_param']['S_8']['ks_pvalue']:.2f})")
    ax.bar(centers + w / 2, h_om, width=w, color="#7c3aed", alpha=0.78, label=f"$\\Omega_m$ (KS p={p_uni['sbc']['per_param']['Omega_m']['ks_pvalue']:.2f})")
    ax.axhline(expected, color="#0f172a", ls="--", lw=1.2, label="Uniform expectation")
    ax.axhspan(expected - 2 * math.sqrt(expected), expected + 2 * math.sqrt(expected), color="#94a3b8", alpha=0.18, label="$\\pm 2\\sigma$ Poisson")
    ax.set_xlabel("SBC normalized rank")
    ax.set_ylabel("Count (out of 300 held-out mocks)")
    ax.set_title("(b) Marginal SBC Rank Uniformity (Unified+b2pt)")
    ax.legend(frameon=False, fontsize=8.0, loc="lower center")
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Held-out S_8 recovery across 300 nuisance-varied mocks
    ax = axes[2]
    s_uni = p2_plot_data["unified_3x2pt_3d_b2pt"]["samples"]
    th_te = p2_plot_data["unified_3x2pt_3d_b2pt"]["theta_true"]
    m_s8 = np.mean(s_uni[:, :, 0], axis=1)
    e_s8 = np.std(s_uni[:, :, 0], axis=1, ddof=1)
    ax.errorbar(th_te[:, 0], m_s8, yerr=e_s8, fmt="o", ms=3.0, alpha=0.55, elinewidth=0.8, color="#2563eb", ecolor="#93c5fd")
    ax.plot([0.70, 0.88], [0.70, 0.88], "k--", lw=1.3)
    b_s8 = p_uni["sbc"]["per_param"]["S_8"]["mean_bias_sigma"]
    se_s8 = p_uni["sbc"]["per_param"]["S_8"]["se_bias_sigma"]
    ep_s8 = p_uni["metrics"]["epistemic_width_ratio"]["S_8"]
    ax.text(
        0.04, 0.94,
        f"$\\Delta S_8 = {b_s8:+.3f} \\pm {se_s8:.3f}\\sigma$\n"
        f"RMSE = {p_uni['metrics']['empirical_rmse']['S_8']:.4f}\n"
        f"SBI / RMSE = {ep_s8:.2f}$\\times$",
        transform=ax.transAxes, va="top", fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cbd5e1"},
    )
    ax.set_xlabel("True $S_8$ (with 13 varied nuisances)")
    ax.set_ylabel("Nuisance-amortized SBI posterior $S_8$")
    ax.set_title("(c) Unbiased Held-Out $S_8$ Recovery")
    ax.grid(alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _make_figure_nuisance_fom_contours(
    results: dict, p2_plot_data: dict, fom_ratios: np.ndarray, out_path: Path
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    s_2pt = p2_plot_data["2pt_only_3x2pt_3d"]["samples"]
    s_uni = p2_plot_data["unified_3x2pt_3d_b2pt"]["samples"]
    th_te = p2_plot_data["unified_3x2pt_3d_b2pt"]["theta_true"]

    # Panel (a): Representative held-out nuisance-varied posterior contour (closest to fiducial)
    ax = axes[0]
    dist = np.linalg.norm((th_te - np.array([0.79, 0.315])) / np.array([0.02, 0.02]), axis=1)
    rep = int(np.argmin(dist))
    for samps, col, lbl in [
        (s_2pt[rep], "#0d9488", "2pt only (3x2pt+3D, 13 nuis)"),
        (s_uni[rep], "#2563eb", "Unified+b2pt (13 nuis)"),
    ]:
        h, xe, ye = np.histogram2d(samps[:, 0], samps[:, 1], bins=32)
        xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
        hf = np.sort(h.ravel())[::-1]
        cdf = np.cumsum(hf) / np.sum(hf)
        lv68 = hf[np.searchsorted(cdf, 0.6827)]
        lv95 = hf[np.searchsorted(cdf, 0.9545)]
        ax.contour(xc, yc, h.T, levels=[lv95, lv68], colors=[col, col], linestyles=["--", "-"], linewidths=[1.5, 2.3])
        ax.plot([], [], color=col, lw=2.3, label=lbl)
    ax.scatter([th_te[rep, 0]], [th_te[rep, 1]], marker="*", s=160, color="#dc2626", zorder=6, label="Mock truth")
    ax.set_xlabel("$S_8$")
    ax.set_ylabel("$\\Omega_m$")
    ax.set_title("(a) Marginal Posterior (13 Nuisances Amortized)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel (b): Per-mock FoM gain distribution across 300 held-out nuisance-varied mocks
    ax = axes[1]
    med_gain = float(np.median(fom_ratios))
    ax.hist(fom_ratios, bins=26, color="#2563eb", alpha=0.78, edgecolor="white")
    ax.axvline(1.0, color="#64748b", ls="--", lw=1.3, label="Parity ($1.0\\times$)")
    ax.axvline(med_gain, color="#dc2626", ls="-", lw=2.0, label=f"Median gain = {med_gain:.2f}$\\times$ (+{100*(med_gain-1):.1f}%)")
    ax.set_xlabel("Per-mock marginal FoM ratio: $\\mathrm{FoM}_{\\rm unified+b2pt} / \\mathrm{FoM}_{\\rm 2pt}$")
    ax.set_ylabel("Count (out of 300 held-out mocks)")
    ax.set_title("(b) Beyond-2pt FoM Gain Under Full Nuisances")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Epistemic broadening tightening vs N_train (900 -> 1,800 -> 3,000)
    ax = axes[2]
    ns = [900, 1800, 3000]
    sc_uni = results["pillar2_nuisance_amortized_sbi"]["unified_3x2pt_3d_b2pt"]["n_train_scaling"]
    sc_2pt = results["pillar2_nuisance_amortized_sbi"]["2pt_only_3x2pt_3d"]["n_train_scaling"]
    ep_s8_uni = [sc_uni[str(n)]["metrics"]["epistemic_width_ratio"]["S_8"] for n in ns]
    ep_om_uni = [sc_uni[str(n)]["metrics"]["epistemic_width_ratio"]["Omega_m"] for n in ns]
    ep_s8_2pt = [sc_2pt[str(n)]["metrics"]["epistemic_width_ratio"]["S_8"] for n in ns]
    ax.plot(ns, ep_s8_uni, "o-", color="#2563eb", lw=2.2, ms=7, label="Unified+b2pt $S_8$")
    ax.plot(ns, ep_om_uni, "s-", color="#7c3aed", lw=2.2, ms=7, label="Unified+b2pt $\\Omega_m$")
    ax.plot(ns, ep_s8_2pt, "^--", color="#0d9488", lw=1.8, ms=6.5, label="2pt only $S_8$")
    ax.axhline(1.0, color="#0f172a", ls=":", lw=1.2, label="Ideal $1.00\\times$ (zero epistemic inflation)")
    ax.axhspan(1.0, 1.15, color="#10b981", alpha=0.10, label="Target $1.00\\text{--}1.15\\times$")
    ax.set_xticks(ns)
    ax.set_xlabel("Training mocks $N_{\\rm train}$")
    ax.set_ylabel("Epistemic ratio: $\\mathrm{median}(\\sigma_{\\rm SBI}) / \\mathrm{RMSE}$")
    ax.set_title("(c) Epistemic Broadening Tightening with $N_{\\rm train}$")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="River 3 Wave 9: C(theta) vs non-Gaussianity & Nuisance-amortized SBI.")
    p.add_argument("--mode", choices=["prep", "anchors", "fixed_sobol", "nuis_suite", "analyze"], required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-per-shard", type=int, default=50)
    p.add_argument("--nside", type=int, default=512)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=1200.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--nthreads", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--fig-dir", type=str, required=True)
    args = p.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode in ("anchors", "fixed_sobol", "nuis_suite"):
        run_mock_suite_shard(args, args.mode)
    elif args.mode == "analyze":
        run_analyze(args)


if __name__ == "__main__":
    main()
