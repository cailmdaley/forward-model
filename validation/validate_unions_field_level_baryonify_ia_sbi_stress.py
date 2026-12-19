#!/usr/bin/env python3
"""River 3 Wave 14: Physical Field-Level Baryonify & Halo/Infusion IA Stress-Test of UNIONS nside=1024 Flow SBI Mirror.

Strictly mock-based validation script (Hard Blinding Wall enforced: reads ONLY UNIONS
v2.0.0 footprint mask & shape-noise variance maps + synthetic MegaCam Balrog injections
and River 1 Wave 9 / Delta Burst 12-14 strictly Euclid DR1-only calibration summaries;
zero real galaxy shear is ever read, computed, or plotted).

Bridges the verified Wave 13 `nside=1024` UNIONS `genshear` 2-parameter `(A_bar, log10 k_bar)`
+ NLA Flow SBI mirror onto native upstream `cailmdaley/narcissus` `origin/main` field-level
physics:
  1. Physical field-level Schneider19 halo shell baryonification (`narcissus.fields.baryonify`):
     weak / BAHAMAS-7.6, fiducial / BAHAMAS-7.8, strong / BAHAMAS-8.0 vs matched DMO CRN control.
  2. Field-level non-NLA intrinsic alignments (`narcissus.fields.alignments` &
     `narcissus.galaxies.halo_alignments`): density-weighted NLA, projected-shell infusion TATT,
     1-loop TATT, and halo-based central+satellite IA (UNIONS red/blue fractions) vs linear NLA CRN.
  3. Combined realistic UNIONS v2.2+ `genshear` stress mocks (`baryonify_fiducial` + infusion TATT
     and `baryonify_fiducial` + halo central+satellite IA).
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

jax.config.update("jax_enable_x64", True)

from narcissus import (
    beyond2pt,
    field_level_stress as fls,
    sbi_mirror as sm,
    unified_mirror as um,
)
from narcissus.cosmology import theory
from narcissus.fields import alignments, lensing, nbody, sht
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
WAVE13_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w13_balrog_chromatic_2param_baryon_sbi.npz"
)
WAVE14_MOCK_ARCHIVE_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w14_field_level_baryonify_ia_stress_mocks.npz"
)

# --- Survey & Observable Configuration (Exact Wave 13 nside=1024 Geometry) ---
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

A_BAR_BOUNDS = (0.0, 0.80)
LOG10_K_BAR_BOUNDS = (-0.80, 0.10)
SBI_PRIOR_BOUNDS_2D = ((0.70, 0.88), (0.24, 0.40))
SBI_PRIOR_BOUNDS_4D = ((0.70, 0.88), (0.24, 0.40), A_BAR_BOUNDS, LOG10_K_BAR_BOUNDS)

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

STRESS_MODES = (
    "dmo_nla_control",
    "baryonify_weak",
    "baryonify_fiducial",
    "baryonify_strong",
    "ia_delta_nla",
    "ia_infusion_tatt",
    "ia_tatt_1loop",
    "ia_halo_cen_sat",
    "combined_baryonify_infusion_ia",
    "combined_baryonify_halo_ia",
)

STRESS_LABELS = {
    "dmo_nla_control": "DMO + NLA (CRN control)",
    "baryonify_weak": "Baryonify S19 Weak (BAHAMAS-7.6)",
    "baryonify_fiducial": "Baryonify S19 Fiducial (BAHAMAS-7.8)",
    "baryonify_strong": "Baryonify S19 Strong (BAHAMAS-8.0)",
    "ia_delta_nla": "Infusion δ-NLA (b_TA=1.0)",
    "ia_infusion_tatt": "Infusion TATT (b_TA=1.0, A2=-0.75)",
    "ia_tatt_1loop": "1-Loop TATT (b_TA=1.0, A2=-0.75)",
    "ia_halo_cen_sat": "Halo Central+Sat IA (UNIONS f_red=0.30)",
    "combined_baryonify_infusion_ia": "Combined: Baryonify-7.8 + Infusion TATT",
    "combined_baryonify_halo_ia": "Combined: Baryonify-7.8 + Halo IA",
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


def calibrate_balrog_quadratic_priors_from_18tiles() -> dict:
    """Measure empirical 18-tile synthetic MegaCam Balrog linear & quadratic crowding slopes."""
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
    b_edges = (-10.0, 0.0, 0.9, 10.0)

    lo = c_z <= 0.0
    hi = c_z > 0.5
    m_lo = float(np.sum(w[lo] * de[lo]) / np.sum(rw[lo]) - 1.0)
    m_hi = float(np.sum(w[hi] * de[hi]) / np.sum(rw[hi]) - 1.0)
    dc = float(np.mean(c_z[hi]) - np.mean(c_z[lo]))
    slope_m = (m_hi - m_lo) / max(dc, 1e-6)

    x_pos_all = 0.25 * np.log1p(np.exp(np.clip(c_z / 0.25, -40.0, 40.0)))
    xs, ms = [], []
    for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
        sel = (c_z > b0) & (c_z <= b1)
        xs.append(float(np.mean(x_pos_all[sel])))
        ms.append(float(np.sum(w[sel] * de[sel]) / np.sum(rw[sel]) - 1.0))
    coef_m = np.linalg.solve(np.column_stack([np.ones(3), xs, np.asarray(xs) ** 2 - np.asarray(xs)]), ms)

    nsb_all = d["neighbor_sb"][arm_sel]
    det_all = ((d["gs_0.4_smooth_1p_flags"][arm_sel] == 0) & (d["gs_0.4_smooth_1m_flags"][arm_sel] == 0)).astype(np.float64)
    c_all = np.log1p(np.maximum(nsb_all, 0.0) / med_pos)
    c_all_z = (c_all - float(np.mean(c_all))) / max(float(np.std(c_all)), 1e-12)
    lo_a, hi_a = c_all_z <= 0.0, c_all_z > 0.5
    p_lo, p_hi = float(np.mean(det_all[lo_a])), float(np.mean(det_all[hi_a]))
    slope_det = (p_hi / max(p_lo, 1e-6) - 1.0) / max(float(np.mean(c_all_z[hi_a]) - np.mean(c_all_z[lo_a])), 1e-6)
    x_clip = 3.0 * np.tanh(c_all_z / 3.0)
    xs_d, ys_d = [], []
    for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
        sel = (c_all_z > b0) & (c_all_z <= b1)
        xs_d.append(float(np.mean(x_clip[sel])))
        ratio_b = float(np.mean(det_all[sel])) / max(p_lo, 1e-6)
        ys_d.append(0.5 * math.log(max(2.0 * ratio_b - 1.0, 0.05)))
    coef_d = np.linalg.solve(np.column_stack([np.ones(3), xs_d, np.asarray(xs_d) ** 2]), ys_d)

    return {
        "empirical_cm": float(slope_m),
        "empirical_cm2": float(coef_m[2]),
        "empirical_cn": float(slope_det),
        "empirical_cn2": float(coef_d[2]),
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
    """Convert convergence maps to HEALPix spin-2 (Q, U) shear maps (matching lensing.kappa_to_shear)."""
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
    """Compute exact 248-D nside=1024 Wave 13 2D summary vector."""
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


def _scale_cut_keep_mask_2d() -> np.ndarray:
    """Boolean mask on the 248-D 2D vector dropping the smallest 1.8' scale (s_idx=0) from beyond-2pt."""
    keep = np.ones(DIM_2D_TOTAL, dtype=bool)
    # Peaks: (3, 4, 3) at [74:110]
    m_pk = np.ones((3, 4, 3), dtype=bool)
    m_pk[:, 0, :] = False
    keep[74:110] = m_pk.ravel()
    # L1: (3, 4, 4) at [110:158]
    m_l1 = np.ones((3, 4, 4), dtype=bool)
    m_l1[:, 0, :] = False
    keep[110:158] = m_l1.ravel()
    # Moments: (3, 4, 2) at [158:182]
    m_mo = np.ones((3, 4, 2), dtype=bool)
    m_mo[:, 0, :] = False
    keep[158:182] = m_mo.ravel()
    # PDF: (3, 4) at [182:194]
    m_pd = np.ones((3, 4), dtype=bool)
    m_pd[:, 0] = False
    keep[182:194] = m_pd.ravel()
    # S1: (3, 4) at [194:206]
    m_s1 = np.ones((3, 4), dtype=bool)
    m_s1[:, 0] = False
    keep[194:206] = m_s1.ravel()
    # S2: (3, 6) at [206:224] — pairs (0,1),(0,2),(0,3),(1,2),(1,3),(2,3); drop pairs with scale 0
    m_s2 = np.ones((3, 6), dtype=bool)
    m_s2[:, :3] = False
    keep[206:224] = m_s2.ravel()
    # Cross moments & cross L1: (3, 4) each at [224:236] and [236:248]
    m_cr = np.ones((3, 4), dtype=bool)
    m_cr[:, 0] = False
    keep[224:236] = m_cr.ravel()
    keep[236:248] = m_cr.ravel()
    return keep


def _pk3d_from_pm_field(
    cosmo: theory.Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    z_eff: float,
    b1: float,
    b2: float,
    bs2: float,
    nbar_3d: float,
    los: jax.Array,
    k_edges: np.ndarray,
    key: jax.Array,
) -> jax.Array:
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
    p0_list, p2_list = [], []
    for b in range(k_ed.size - 1):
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

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    lens_shot_std = compute_lens_shot_noise_std(cosmo_fid, nside)
    chi_edges = np.linspace(200.0, 5100.0, n_shells + 1)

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
        a_ia=FIDUCIAL_THETA["A_IA"], a_bar=FIDUCIAL_THETA["A_bar"],
        k_bar_hmpc=10.0 ** FIDUCIAL_THETA["log10_k_bar"], bar_power=2.0,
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

    shard_dir = Path(args.shard_dir)
    _atomic_save_npz(
        Path(args.tmp_dir),
        shard_dir / "prep.npz",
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
    )
    print(f"[PREP] Saved prep.npz -> {shard_dir / 'prep.npz'} (fp_lo={fp_lo.size}, fp_buf={fp_buf.size}, {time.time()-t0:.1f}s)")


def run_stress_shard(args: argparse.Namespace) -> None:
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

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    los_j = jnp.asarray(los_vec, dtype=jnp.float32)

    # Precompute Schneider19 HaloTables & 1-loop TATT shell spectra ONCE per shard!
    t_tab = time.time()
    s19_tables = {
        name: fls.build_s19_regime_table(cosmo_fid, reg, proj_cutoff=150.0, n_grid=1024)
        for name, reg in fls.S19_REGIMES.items()
    }
    windows_fid = fls.nbody_shell_windows_from_chi(cosmo_fid, chi_edges)
    cls_dd_fid = theory.shell_cls(cosmo_fid, windows_fid, lmax)
    k_pt = np.geomspace(1e-4, 50.0, 512)
    pk_pt = np.asarray(theory.linear_matter_power(cosmo_fid, jnp.asarray(k_pt), 0.0), dtype=np.float64)
    basis_pk_fid = {
        k_name: np.asarray(v, dtype=np.float64)
        for k_name, v in alignments.tatt_basis_pk(k_pt, pk_pt).items()
    }
    basis_cls_fid = alignments.tatt_shell_spectra(cosmo_fid, windows_fid, lmax, k_pt, basis_pk_fid)
    tatt_precomp = (cls_dd_fid, basis_cls_fid)
    print(f"[SHARD {args.shard_id}] Built 3 Schneider19 HaloTables + TATT spectra in {time.time() - t_tab:.1f}s")

    @jax.jit
    def _run_pm_fid(lat, sk0, sk1):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        shells = nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )
        p0_0 = _pk3d_from_pm_field(
            cosmo_fid, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"],
            b1=FIDUCIAL_THETA["b1_0"],
            b2=FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[0]["b2_ref"],
            bs2=LENS_BINS_SPEC[0]["bs2_ref"],
            nbar_3d=LENS_BINS_SPEC[0]["nbar_3d"],
            los=los_j, k_edges=K_EDGES_3D, key=sk0,
        )
        p0_1 = _pk3d_from_pm_field(
            cosmo_fid, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"],
            b1=FIDUCIAL_THETA["b1_1"],
            b2=FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[1]["b2_ref"],
            bs2=LENS_BINS_SPEC[1]["bs2_ref"],
            nbar_3d=LENS_BINS_SPEC[1]["nbar_3d"],
            los=los_j, k_edges=K_EDGES_3D, key=sk1,
        )
        return shells, jnp.concatenate([p0_0, p0_1], axis=0)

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

    i_start = int(args.shard_id) * int(args.n_per_shard)
    i_end = min(i_start + int(args.n_per_shard), int(args.n_stress))
    n_loc = max(0, i_end - i_start)
    if n_loc == 0:
        print(f"[SHARD {args.shard_id}] Nothing to do.")
        return

    vecs_2d = {m: np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64) for m in STRESS_MODES}
    vecs_3d = np.zeros((n_loc, DIM_3D_TOTAL), dtype=np.float64)
    halo_counts = np.zeros(n_loc, dtype=np.int64)

    def _finalize_and_measure(q_tot: np.ndarray, u_tot: np.ndarray, u1: np.ndarray, u2: np.ndarray, fg_fp: np.ndarray, dg_obs: np.ndarray, alms_g: list[jax.Array]) -> np.ndarray:
        e1_raw = QSIGN * q_tot[:, fp_lo]
        e2_raw = USIGN * u_tot[:, fp_lo]
        e1_b, e2_b = bp_gs.apply_to_shear(e1_raw, e2_raw, FIDUCIAL_THETA["alpha_blend"])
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
        lat = jax.random.normal(jax.random.key(args.seed + 50_000 + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sk0 = jax.random.key(args.seed + 350_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + 350_000 + 2 * g_idx + 1)
        shells_j, pk3d_j = _run_pm_fid(lat, sk0, sk1)
        shells_dmo = np.asarray(shells_j, dtype=np.float64)
        vecs_3d[loc_i] = np.asarray(pk3d_j, dtype=np.float64)

        # Lens galaxy maps (shared across all 10 CRN shear modes)
        sh_sq = shells_j * shells_j
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)
        dg_lin = beyond2pt.nbody_lens_overdensity(
            cosmo_fid, shells_j, chi_edges, z_grid, nz_lens,
            b1=(FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"]),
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

        # Shared shape noise realization across all 10 paired CRN modes
        u1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        u2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]

        # Pure gravitational lensing convergence for DMO (a_ia=0, a_bar=0)
        kap_dmo_lens, fg_dmo = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, shells_j, chi_edges, z_grid, nz_src,
            a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads,
        )
        fg_fp = np.asarray(fg_dmo[fp_lo], dtype=np.float64)
        q_dmo_lens, u_dmo_lens = kappa_to_shear_maps(kap_dmo_lens, nside=nside, lmax=lmax, nthreads=args.nthreads)

        # Peak-abundance-matched halos in buffered UNIONS footprint (shared across baryonify & halo IA!)
        halos = fls.sample_lightcone_halos_from_shells(
            cosmo_fid, shells_dmo, chi_edges, nside=nside, fp_buf=fp_buf,
            log10_m_min=13.5, log10_m_max=15.3, max_halos_per_shell=10_000,
            seed=args.seed + 800_000 + g_idx,
        )
        halo_counts[loc_i] = int(sum(hc.mass.size for hc in halos))

        # 1. Native narcissus.fields.baryonify across 3 Schneider19 feedback regimes (shared HaloPairs!)
        bary_shells = fls.baryonify_lightcone_shells(
            cosmo_fid, shells_dmo, halos, s19_tables, nside=nside, epsilon_max=16.0, chunk=1 << 20,
        )
        q_bary_lens, u_bary_lens = {}, {}
        for b_name in ("baryonify_weak", "baryonify_fiducial", "baryonify_strong"):
            kap_b, _ = beyond2pt.nbody_tomographic_convergence(
                cosmo_fid, jnp.asarray(bary_shells[b_name], dtype=jnp.float64), chi_edges, z_grid, nz_src,
                a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads,
            )
            q_bary_lens[b_name], u_bary_lens[b_name] = kappa_to_shear_maps(
                kap_b, nside=nside, lmax=lmax, nthreads=args.nthreads,
            )

        # 2. Native narcissus.fields.alignments & galaxies.halo_alignments IA shear maps
        ia_shear = {}
        for ia_mode in ("nla", "delta_nla", "infusion_tatt", "tatt_1loop", "halo_cen_sat"):
            ia_shear[ia_mode] = fls.compute_ia_shear_maps(
                cosmo_fid, shells_dmo, chi_edges, z_grid, nz_src, halos,
                nside=nside, lmax=lmax, fp_pixels=fp_lo, mode=ia_mode,
                a1=FIDUCIAL_THETA["A_IA"], bias_ta=1.0, a2=-0.75,
                f_red=0.30, f_sat=0.25, a_c_red=1.50, a_s_red=0.040, a_s_blue=0.010,
                tatt_precomp=tatt_precomp, nthreads=args.nthreads, seed=args.seed + 900_000 + 10 * g_idx,
            )

        # Evaluate all 10 paired CRN modes!
        q_nla, u_nla = ia_shear["nla"]
        vecs_2d["dmo_nla_control"][loc_i] = _finalize_and_measure(
            q_dmo_lens + q_nla, u_dmo_lens + u_nla, u1, u2, fg_fp, dg_obs, alms_g
        )
        for b_name in ("baryonify_weak", "baryonify_fiducial", "baryonify_strong"):
            vecs_2d[b_name][loc_i] = _finalize_and_measure(
                q_bary_lens[b_name] + q_nla, u_bary_lens[b_name] + u_nla, u1, u2, fg_fp, dg_obs, alms_g
            )
        for ia_key, mode_name in (
            ("delta_nla", "ia_delta_nla"),
            ("infusion_tatt", "ia_infusion_tatt"),
            ("tatt_1loop", "ia_tatt_1loop"),
            ("halo_cen_sat", "ia_halo_cen_sat"),
        ):
            qi, ui = ia_shear[ia_key]
            vecs_2d[mode_name][loc_i] = _finalize_and_measure(
                q_dmo_lens + qi, u_dmo_lens + ui, u1, u2, fg_fp, dg_obs, alms_g
            )

        # Combined realistic UNIONS v2.2+ genshear stress mocks
        q_inf, u_inf = ia_shear["infusion_tatt"]
        q_hal, u_hal = ia_shear["halo_cen_sat"]
        vecs_2d["combined_baryonify_infusion_ia"][loc_i] = _finalize_and_measure(
            q_bary_lens["baryonify_fiducial"] + q_inf, u_bary_lens["baryonify_fiducial"] + u_inf,
            u1, u2, fg_fp, dg_obs, alms_g,
        )
        vecs_2d["combined_baryonify_halo_ia"][loc_i] = _finalize_and_measure(
            q_bary_lens["baryonify_fiducial"] + q_hal, u_bary_lens["baryonify_fiducial"] + u_hal,
            u1, u2, fg_fp, dg_obs, alms_g,
        )
        print(f"[SHARD {args.shard_id}] mock {g_idx} ({loc_i+1}/{n_loc}, halos={halo_counts[loc_i]:,}) done in {time.time()-tl:.1f}s", flush=True)

    save_kw = {"vecs_3d": vecs_3d, "halo_counts": halo_counts}
    for m in STRESS_MODES:
        save_kw[f"vecs_2d_{m}"] = vecs_2d[m]
    out_path = shard_dir / f"stress_shard_{int(args.shard_id):03d}.npz"
    _atomic_save_npz(Path(args.tmp_dir), out_path, **save_kw)
    print(f"[SHARD {args.shard_id}] Saved {out_path} ({time.time() - t0:.1f}s)")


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
    flow = sm.ConditionalSplineFlowEnsemble.train(
        x_tr, th_target_tr, x_va, th_target_va, prior_bounds,
        n_ensemble=n_ensemble, n_layers=4, n_bins=8, hidden_dims=(48, 48),
        lr=2.5e-3, n_epochs=n_epochs, batch_size=128, weight_decay=1e-4, seed=seed,
    )
    return {"flow": flow, "fe": _fe, "x_tr": x_tr, "x_va": x_va, "x_te": x_te}


def _compute_foms_2d(samps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_m = samps.shape[0]
    foms, sig_s8, sig_om = np.zeros(n_m), np.zeros(n_m), np.zeros(n_m)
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
    """Empirical 2D Mahalanobis HPD coverage at 68.27% (chi2=2.2957) and 95.45% (chi2=6.1801) for fixed-truth suites."""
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


def _make_figures(results: dict, plot_data: dict, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_paths: list[str] = []
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "figure.dpi": 180})

    stress_plot_modes = [m for m in STRESS_MODES if m != "dmo_nla_control"]
    short_lbl = {
        "baryonify_weak": "S19 Weak\n(7.6)",
        "baryonify_fiducial": "S19 Fid\n(7.8)",
        "baryonify_strong": "S19 Strong\n(8.0)",
        "ia_delta_nla": "Infusion\nδ-NLA",
        "ia_infusion_tatt": "Infusion\nTATT",
        "ia_tatt_1loop": "1-Loop\nTATT",
        "ia_halo_cen_sat": "Halo\nCen+Sat",
        "combined_baryonify_infusion_ia": "Comb:\nBfy+Inf",
        "combined_baryonify_halo_ia": "Comb:\nBfy+Halo",
    }

    # --- Figure 1: Observable Residuals (C_ell, wavelet L1, kappa peaks) & Cosmology Bias ---
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))

    # Panel A: Single-mock multivariate SNR of CRN residuals in C_ell, kappa peaks, wavelet L1
    ax = axes[0]
    x = np.arange(len(stress_plot_modes))
    w = 0.26
    snr_cl = [results["observable_residuals"][m]["cl_kk"]["single_mock_snr"] for m in stress_plot_modes]
    snr_pk = [results["observable_residuals"][m]["kappa_peaks"]["single_mock_snr"] for m in stress_plot_modes]
    snr_l1 = [results["observable_residuals"][m]["wavelet_l1"]["single_mock_snr"] for m in stress_plot_modes]
    ax.bar(x - w, snr_cl, width=w, color="#7570b3", label=r"$C_\ell^{\kappa\kappa}$ (2pt)")
    ax.bar(x, snr_pk, width=w, color="#d95f02", label=r"$\kappa$ Peaks (b2pt)")
    ax.bar(x + w, snr_l1, width=w, color="#1b9e77", label=r"Wavelet $L_1$ (b2pt)")
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in stress_plot_modes], fontsize=7.5)
    ax.set_ylabel("Single-Mock Multivariate Shift SNR")
    ax.set_title("A. Field-Level Signal in 2pt vs Beyond-2pt")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Paired CRN S_8 bias (Delta S_8 / sigma) for 2pt_only vs 2pt+b2pt vs scale-cut
    ax = axes[1]
    s8_2pt = [results["sbi_stress_results"][m]["2pt_only_2d"]["crn_shift"]["S_8"]["crn_shift_sigma"] for m in stress_plot_modes]
    s8_b2 = [results["sbi_stress_results"][m]["unified_b2pt_2d"]["crn_shift"]["S_8"]["crn_shift_sigma"] for m in stress_plot_modes]
    s8_sc = [results["sbi_stress_results"][m]["scalecut_b2pt_2d"]["crn_shift"]["S_8"]["crn_shift_sigma"] for m in stress_plot_modes]
    ax.bar(x - w, s8_2pt, width=w, color="#7570b3", label="2pt-only (146-D)")
    ax.bar(x, s8_b2, width=w, color="#1b9e77", label="2pt+b2pt (320-D)")
    ax.bar(x + w, s8_sc, width=w, color="#e6ab02", label=r"Scale-cut ($\theta \geq 4'$)")
    ax.axhspan(-0.3, 0.3, color="#1b9e77", alpha=0.14, label="±0.3σ budget")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in stress_plot_modes], fontsize=7.5)
    ax.set_ylabel(r"Paired CRN Shift $\Delta S_8 / \sigma(S_8)$")
    ax.set_title(r"B. $S_8$ Bias under Field-Level Baryonify & IA")
    ax.legend(loc="best", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired CRN Omega_m bias (Delta Omega_m / sigma)
    ax = axes[2]
    om_2pt = [results["sbi_stress_results"][m]["2pt_only_2d"]["crn_shift"]["Omega_m"]["crn_shift_sigma"] for m in stress_plot_modes]
    om_b2 = [results["sbi_stress_results"][m]["unified_b2pt_2d"]["crn_shift"]["Omega_m"]["crn_shift_sigma"] for m in stress_plot_modes]
    om_sc = [results["sbi_stress_results"][m]["scalecut_b2pt_2d"]["crn_shift"]["Omega_m"]["crn_shift_sigma"] for m in stress_plot_modes]
    ax.bar(x - w, om_2pt, width=w, color="#7570b3", label="2pt-only (146-D)")
    ax.bar(x, om_b2, width=w, color="#1b9e77", label="2pt+b2pt (320-D)")
    ax.bar(x + w, om_sc, width=w, color="#e6ab02", label=r"Scale-cut ($\theta \geq 4'$)")
    ax.axhspan(-0.3, 0.3, color="#1b9e77", alpha=0.14, label="±0.3σ budget")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in stress_plot_modes], fontsize=7.5)
    ax.set_ylabel(r"Paired CRN Shift $\Delta \Omega_m / \sigma(\Omega_m)$")
    ax.set_title(r"C. $\Omega_m$ Bias under Field-Level Baryonify & IA")
    ax.legend(loc="best", frameon=True, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "River 3 Wave 14 (Strictly Mock, nside=1024, Euclid DR1-Only): Field-Level Baryonify & Halo/Infusion IA Residuals and Cosmology Bias",
        y=1.01, fontsize=11.5,
    )
    fig.tight_layout()
    p1 = fig_dir / "r3_w14_field_level_residuals_and_cosmo_bias.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p1))

    # --- Figure 2: PreUnblindingOODGuard ROC / AUROC & 2D/4D TARP Calibration ---
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2))

    # Panel A: OOD AUROC vs matched DMO+NLA CRN control (probe_tension, flow_nll, dual_gate_z) on 2pt+b2pt
    ax = axes[0]
    ood_crn_u = results["ood_guard_vs_crn_control_unified_b2pt"]
    ood_crn_2 = results["ood_guard_vs_crn_control_2pt_only"]
    au_pt = [ood_crn_u[m]["probe_tension"]["auroc"] for m in stress_plot_modes]
    au_fl = [ood_crn_u[m]["flow_nll"]["auroc"] for m in stress_plot_modes]
    au_dg = [ood_crn_u[m]["dual_gate_z"]["auroc"] for m in stress_plot_modes]
    ax.bar(x - w, au_pt, width=w, color="#1b9e77", label="probe_tension")
    ax.bar(x, au_fl, width=w, color="#d95f02", label="flow_nll")
    ax.bar(x + w, au_dg, width=w, color="#7570b3", label="dual_gate_z")
    ax.axhline(0.5, color="k", ls=":", lw=1.0, label="Null (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in stress_plot_modes], fontsize=7.5)
    ax.set_ylim(0.35, 1.06)
    ax.set_ylabel("OOD AUROC vs DMO+NLA CRN (2pt+b2pt)")
    ax.set_title("A. PreUnblindingOODGuard Detection Power (CRN)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: OOD TPR@5% FPR vs matched DMO+NLA CRN control (unified_b2pt vs 2pt_only combined_max_z)
    ax = axes[1]
    tpr_b2 = [100.0 * ood_crn_u[m]["combined_max_z"]["tpr_at_target_fpr"] for m in stress_plot_modes]
    tpr_2p = [100.0 * ood_crn_2[m]["combined_max_z"]["tpr_at_target_fpr"] for m in stress_plot_modes]
    w2 = 0.36
    ax.bar(x - w2 / 2, tpr_2p, width=w2, color="#7570b3", label="2pt-only (146-D)")
    ax.bar(x + w2 / 2, tpr_b2, width=w2, color="#1b9e77", label="2pt+b2pt (320-D)")
    ax.axhline(5.0, color="k", ls=":", lw=1.0, label="Nominal 5% FPR")
    ax.set_xticks(x)
    ax.set_xticklabels([short_lbl[m] for m in stress_plot_modes], fontsize=7.5)
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Single-Mock TPR at 5% FPR (%)")
    ax.set_title("B. Combined OOD Alarm Rate: 2pt vs Beyond-2pt")
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Empirical 2D HPD 68%/95% coverage across stress modes (fixed-truth) + held-out TARP note
    ax = axes[2]
    all_cov_modes = list(STRESS_MODES)
    cov_lbls = ["DMO+NLA\nCtrl"] + [short_lbl[m] for m in stress_plot_modes]
    xc = np.arange(len(all_cov_modes))
    c68_b2 = [100.0 * results["sbi_stress_results"][m]["hpd_coverage_2d_unified"]["cov_68"] for m in all_cov_modes]
    c95_b2 = [100.0 * results["sbi_stress_results"][m]["hpd_coverage_2d_unified"]["cov_95"] for m in all_cov_modes]
    c68_2p = [100.0 * results["sbi_stress_results"][m]["hpd_coverage_2d_2pt"]["cov_68"] for m in all_cov_modes]
    ax.bar(xc - w, c68_2p, width=w, color="#7570b3", label="2pt-only 68% HPD")
    ax.bar(xc, c68_b2, width=w, color="#1b9e77", label="2pt+b2pt 68% HPD")
    ax.bar(xc + w, c95_b2, width=w, color="#e6ab02", alpha=0.8, label="2pt+b2pt 95% HPD")
    ax.axhline(68.3, color="#1b9e77", ls="--", lw=1.1, label="Nominal 68.3%")
    ax.axhline(95.4, color="#e6ab02", ls=":", lw=1.1, label="Nominal 95.4%")
    ax.set_xticks(xc)
    ax.set_xticklabels(cov_lbls, fontsize=6.8)
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Empirical 2D Posterior Coverage (%)")
    t2 = results["held_out_tarp"]["2d_unified_cal"]
    ax.set_title(f"C. Stress Coverage (Held-out 2D TARP: {100*t2['ecp_68']:.1f}%/{100*t2['ecp_95']:.1f}%)")
    ax.legend(loc="lower left", frameon=True, fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "River 3 Wave 14 (Strictly Mock): PreUnblindingOODGuard ROC & TARP Calibration under Field-Level Baryonify + IA",
        y=1.01, fontsize=11.5,
    )
    fig.tight_layout()
    p2 = fig_dir / "r3_w14_ood_guard_roc_and_tarp_calibration.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p2))

    # --- Figure 3: 4D Baryon Parameter Absorption & Beyond-2pt Scale-Cut Mitigation ---
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))

    # Panel A: Inferred (A_bar, log10 k_bar) across DMO -> Weak -> Fiducial -> Strong S19
    ax = axes[0]
    b_modes = ["dmo_nla_control", "baryonify_weak", "baryonify_fiducial", "baryonify_strong"]
    b_cols = ["#4daf4a", "#377eb8", "#ff7f00", "#e41a1c"]
    for bm, col in zip(b_modes, b_cols):
        r4 = results["sbi_stress_results"][bm]["unified_b2pt_4d"]["abs_bias"]
        ab_m, ab_s = r4["A_bar"]["mean_posterior"], r4["A_bar"]["median_sigma"]
        kb_m, kb_s = r4["log10_k_bar"]["mean_posterior"], r4["log10_k_bar"]["median_sigma"]
        ax.errorbar(
            [ab_m], [kb_m], xerr=[ab_s / math.sqrt(results["suite_config"]["n_stress"])],
            yerr=[kb_s / math.sqrt(results["suite_config"]["n_stress"])],
            fmt="o", ms=9, color=col, capsize=4, label=f"{STRESS_LABELS[bm]}",
        )
    ax.set_xlabel(r"Inferred Mean $A_{\rm bar}$ (4D Flow SBI)")
    ax.set_ylabel(r"Inferred Mean $\log_{10}(k_{\rm bar}/[h\,\mathrm{Mpc}^{-1}])$")
    ax.set_xlim(0.0, 0.80)
    ax.set_ylim(-0.80, 0.10)
    ax.set_title(r"A. 2-Param $(A_{\rm bar}, k_{\rm bar})$ Absorption of S19")
    ax.legend(loc="best", frameon=True, fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel B: Fractional C_ell^{kk} ratio vs ell for S19 weak/fiducial/strong (bin 2 auto)
    ax = axes[1]
    ell_cen = 0.5 * (ELL_EDGES_KK[:-1] + ELL_EDGES_KK[1:])
    for bm, col, lbl in (
        ("baryonify_weak", "#377eb8", "S19 Weak (7.6)"),
        ("baryonify_fiducial", "#ff7f00", "S19 Fiducial (7.8)"),
        ("baryonify_strong", "#e41a1c", "S19 Strong (8.0)"),
        ("ia_infusion_tatt", "#7570b3", "Infusion TATT"),
        ("ia_halo_cen_sat", "#e7298a", "Halo Cen+Sat IA"),
    ):
        # Bin 2 auto is the last 7 elements of the 42-element cl_kk vector (pairs: 00,01,02,11,12,22)
        frac_42 = np.asarray(results["observable_residuals"][bm]["cl_kk"]["per_bin_frac_shift"], dtype=np.float64)
        ax.plot(ell_cen, 1.0 + frac_42[35:42], marker="o", lw=2.0, color=col, label=lbl)
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$ (High-$z$ Bin 3 Auto $C_\ell^{\kappa\kappa}$)")
    ax.set_ylabel(r"$C_\ell^{\rm stress} / C_\ell^{\rm DMO+NLA}$")
    ax.set_title(r"B. Field-Level $C_\ell^{\kappa\kappa}$ Scale Dependence")
    ax.legend(loc="lower left", frameon=True, fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel C: FoM vs Max |Delta S_8 / sigma| mitigation trade-off (2pt-only vs full b2pt vs scale-cut b2pt)
    ax = axes[2]
    cfg_names = ["2pt-only\n(146-D)", "Scale-cut b2pt\n(θ ≥ 4')", "Full 2pt+b2pt\n(320-D)"]
    fom_vals = [
        results["fom_summary"]["2pt_only_2d"]["median_fom_2d"],
        results["fom_summary"]["scalecut_b2pt_2d"]["median_fom_2d"],
        results["fom_summary"]["unified_b2pt_2d"]["median_fom_2d"],
    ]
    max_b = [
        max(abs(results["sbi_stress_results"][m][k]["crn_shift"]["S_8"]["crn_shift_sigma"]) for m in stress_plot_modes)
        for k in ("2pt_only_2d", "scalecut_b2pt_2d", "unified_b2pt_2d")
    ]
    bars = ax.bar(np.arange(3), fom_vals, color=["#7570b3", "#e6ab02", "#1b9e77"], edgecolor="#333333", lw=0.8)
    for ib, (fv, mb) in enumerate(zip(fom_vals, max_b)):
        ax.text(ib, fv + max(fom_vals) * 0.02, f"FoM {fv:,.0f}\nmax |ΔS8|={mb:.2f}σ", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(cfg_names, fontsize=8.5)
    ax.set_ylim(0, max(fom_vals) * 1.26)
    ax.set_ylabel(r"Held-Out Median 2D $(S_8, \Omega_m)$ FoM")
    ax.set_title("C. FoM vs Worst-Case Stress Bias Mitigation")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "River 3 Wave 14 (Strictly Mock): 2-Param Baryon Absorption of Schneider19 & Scale-Cut Mitigation",
        y=1.01, fontsize=11.5,
    )
    fig.tight_layout()
    p3 = fig_dir / "r3_w14_baryonify_ia_4d_posterior_and_mitigation.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(str(p3))
    return fig_paths


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    shards = sorted(shard_dir.glob("stress_shard_*.npz"))
    assert len(shards) > 0, f"No stress_shard_*.npz files in {shard_dir}"

    stress_2d = {m: [] for m in STRESS_MODES}
    stress_3d_l, hc_l = [], []
    for p in shards:
        z = np.load(p)
        stress_3d_l.append(z["vecs_3d"])
        hc_l.append(z["halo_counts"])
        for m in STRESS_MODES:
            stress_2d[m].append(z[f"vecs_2d_{m}"])
    stress_3d = np.concatenate(stress_3d_l, axis=0)
    halo_counts = np.concatenate(hc_l, axis=0)
    stress_2d = {m: np.concatenate(stress_2d[m], axis=0) for m in STRESS_MODES}
    n_stress = int(stress_3d.shape[0])

    # Archive compact stress mock dataset
    arch_kw = {"vecs_3d": stress_3d, "halo_counts": halo_counts}
    for m in STRESS_MODES:
        arch_kw[f"vecs_2d_{m}"] = stress_2d[m]
    _atomic_save_npz(Path(args.tmp_dir), WAVE14_MOCK_ARCHIVE_PATH, **arch_kw)
    print(f"[ANALYZE] Stitched {n_stress} paired CRN stress lightcones (mean halos={np.mean(halo_counts):,.0f}) -> {WAVE14_MOCK_ARCHIVE_PATH}")

    # Load Wave 13 17-nuisance training/val/test suite (zero test peeking!)
    w13 = np.load(WAVE13_ARCHIVE_PATH, allow_pickle=True)
    n_train, n_val, n_test = int(w13["n_train"]), int(w13["n_val"]), int(w13["n_test"])
    nuis_thetas = np.asarray(w13["nuis_thetas"], dtype=np.float64)
    nuis_2d_gs = np.asarray(w13["nuis_2d_gs"], dtype=np.float64)
    nuis_3d = np.asarray(w13["nuis_3d"], dtype=np.float64)

    sl_tr = slice(0, n_train)
    sl_va = slice(n_train, n_train + n_val)
    sl_te = slice(n_train + n_val, n_train + n_val + n_test)

    keep_sc = _scale_cut_keep_mask_2d()
    n_2d_sc = int(np.sum(keep_sc))

    d_uni = np.concatenate([nuis_2d_gs, nuis_3d], axis=1)
    d_2pt = np.concatenate([nuis_2d_gs[:, :DIM_2D_2PT], nuis_3d], axis=1)
    d_sc = np.concatenate([nuis_2d_gs[:, keep_sc], nuis_3d], axis=1)

    moped_cols = [0, 1, 2, 4, 5, 15, 16, 17, 18]
    th2_tr, th2_va, th2_te = nuis_thetas[sl_tr, :2], nuis_thetas[sl_va, :2], nuis_thetas[sl_te, :2]
    th4_cols = [0, 1, 15, 16]
    th4_tr, th4_va, th4_te = nuis_thetas[sl_tr][:, th4_cols], nuis_thetas[sl_va][:, th4_cols], nuis_thetas[sl_te][:, th4_cols]

    print("[ANALYZE] Training Wave 13 2-param (A_bar, log10 k_bar) + NLA Flow SBI ensembles...")
    fit_2d_uni = _fit_flow_pair(
        d_uni[sl_tr], d_uni[sl_va], d_uni[sl_te], nuis_thetas[sl_tr][:, moped_cols],
        th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D, n_2d_tot=DIM_2D_TOTAL, include_b2pt=True, seed=1401,
    )
    fit_2d_2pt = _fit_flow_pair(
        d_2pt[sl_tr], d_2pt[sl_va], d_2pt[sl_te], nuis_thetas[sl_tr][:, moped_cols],
        th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D, n_2d_tot=DIM_2D_2PT, include_b2pt=False, seed=1402,
    )
    fit_2d_sc = _fit_flow_pair(
        d_sc[sl_tr], d_sc[sl_va], d_sc[sl_te], nuis_thetas[sl_tr][:, moped_cols],
        th2_tr, th2_va, SBI_PRIOR_BOUNDS_2D, n_2d_tot=n_2d_sc, include_b2pt=True, seed=1403,
    )
    fit_4d_uni = _fit_flow_pair(
        d_uni[sl_tr], d_uni[sl_va], d_uni[sl_te], nuis_thetas[sl_tr][:, moped_cols],
        th4_tr, th4_va, SBI_PRIOR_BOUNDS_4D, n_2d_tot=DIM_2D_TOTAL, include_b2pt=True, seed=1404,
    )
    fit_4d_2pt = _fit_flow_pair(
        d_2pt[sl_tr], d_2pt[sl_va], d_2pt[sl_te], nuis_thetas[sl_tr][:, moped_cols],
        th4_tr, th4_va, SBI_PRIOR_BOUNDS_4D, n_2d_tot=DIM_2D_2PT, include_b2pt=False, seed=1405,
    )

    # Held-out test FoM & TARP baseline
    s_te_uni = fit_2d_uni["flow"].sample(fit_2d_uni["x_te"], n_samples=1500, seed=1410)
    s_te_2pt = fit_2d_2pt["flow"].sample(fit_2d_2pt["x_te"], n_samples=1500, seed=1411)
    s_te_sc = fit_2d_sc["flow"].sample(fit_2d_sc["x_te"], n_samples=1500, seed=1412)
    s_te_4d_uni = fit_4d_uni["flow"].sample(fit_4d_uni["x_te"], n_samples=1500, seed=1413)
    s_te_4d_2pt = fit_4d_2pt["flow"].sample(fit_4d_2pt["x_te"], n_samples=1500, seed=1414)

    fom_summary = {}
    for k_f, samps in (
        ("unified_b2pt_2d", s_te_uni),
        ("2pt_only_2d", s_te_2pt),
        ("scalecut_b2pt_2d", s_te_sc),
    ):
        foms, ss8, som = _compute_foms_2d(samps)
        fom_summary[k_f] = {
            "median_fom_2d": float(np.median(foms)),
            "median_sigma_s8": float(np.median(ss8)),
            "median_sigma_om": float(np.median(som)),
        }

    # Validation-only TARP temperature calibration on 2D unified flow (zero test peeking!)
    cal_2d = sm.calibrate_flow_temperature_tarp(
        fit_2d_uni["flow"], fit_2d_uni["x_va"], th2_va,
        temp_grid=(0.90, 0.95, 1.00, 1.05, 1.10, 1.15), n_samples=1000, seed=1418,
    )
    tau_star_2d = float(cal_2d["best_temperature"])
    s_te_uni_cal = fit_2d_uni["flow"].sample(fit_2d_uni["x_te"], n_samples=1500, seed=1419, temperature=tau_star_2d)
    tarp_te_2d = sm.tarp_coverage_test(s_te_uni, th2_te, seed=1420)
    tarp_te_2d_cal = sm.tarp_coverage_test(s_te_uni_cal, th2_te, seed=1420)
    tarp_te_4d = sm.tarp_coverage_test(s_te_4d_uni, th4_te, seed=1421)

    # Fit PreUnblindingOODGuard on BOTH unified_b2pt and 2pt_only
    print("[ANALYZE] Fitting PreUnblindingOODGuard (unified_b2pt & 2pt_only)...")
    s_va_uni = fit_2d_uni["flow"].sample(fit_2d_uni["x_va"], n_samples=400, seed=1425)
    guard_uni = sm.PreUnblindingOODGuard.fit(
        fit_2d_uni["x_tr"], d_uni[sl_tr], th2_tr,
        fit_2d_uni["x_va"], d_uni[sl_va], s_va_uni,
        probe_slices={"2pt_2d": slice(0, DIM_2D_2PT), "b2pt_2d": slice(DIM_2D_2PT, DIM_2D_TOTAL), "pk_3d": slice(DIM_2D_TOTAL, DIM_2D_TOTAL + DIM_3D_TOTAL)},
        n_ppc_draws=32, flow_layers=4, flow_epochs=250, seed=1426,
    )
    sc_te_uni = guard_uni.evaluate_alarms(fit_2d_uni["x_te"], d_uni[sl_te], s_te_uni, seed=1427)["scores"]

    s_va_2pt = fit_2d_2pt["flow"].sample(fit_2d_2pt["x_va"], n_samples=400, seed=1428)
    guard_2pt = sm.PreUnblindingOODGuard.fit(
        fit_2d_2pt["x_tr"], d_2pt[sl_tr], th2_tr,
        fit_2d_2pt["x_va"], d_2pt[sl_va], s_va_2pt,
        probe_slices={"2pt_2d": slice(0, DIM_2D_2PT), "pk_3d": slice(DIM_2D_2PT, DIM_2D_2PT + DIM_3D_TOTAL)},
        n_ppc_draws=32, flow_layers=4, flow_epochs=250, seed=1429,
    )
    sc_te_2pt = guard_2pt.evaluate_alarms(fit_2d_2pt["x_te"], d_2pt[sl_te], s_te_2pt, seed=1430)["scores"]

    # Evaluate all 10 paired CRN stress modes
    print("[ANALYZE] Evaluating all 10 paired CRN field-level stress modes...")
    truth_2d = np.tile(np.array([FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"]]), (n_stress, 1))
    truth_4d = np.tile(
        np.array([FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["A_bar"], FIDUCIAL_THETA["log10_k_bar"]]),
        (n_stress, 1),
    )

    samps_all = {k: {} for k in ("unified_b2pt_2d", "2pt_only_2d", "scalecut_b2pt_2d", "unified_b2pt_4d", "2pt_only_4d")}
    ood_uni_res, ood_2pt_res, obs_res, sc_all_u, sc_all_2 = {}, {}, {}, {}, {}

    for m in STRESS_MODES:
        dm_uni = np.concatenate([stress_2d[m], stress_3d], axis=1)
        dm_2pt = np.concatenate([stress_2d[m][:, :DIM_2D_2PT], stress_3d], axis=1)
        dm_sc = np.concatenate([stress_2d[m][:, keep_sc], stress_3d], axis=1)

        xm_u2 = fit_2d_uni["fe"](dm_uni)
        xm_2p2 = fit_2d_2pt["fe"](dm_2pt)
        xm_sc2 = fit_2d_sc["fe"](dm_sc)
        xm_u4 = fit_4d_uni["fe"](dm_uni)
        xm_2p4 = fit_4d_2pt["fe"](dm_2pt)

        samps_all["unified_b2pt_2d"][m] = fit_2d_uni["flow"].sample(xm_u2, n_samples=1500, seed=1440, temperature=tau_star_2d)
        samps_all["2pt_only_2d"][m] = fit_2d_2pt["flow"].sample(xm_2p2, n_samples=1500, seed=1441)
        samps_all["scalecut_b2pt_2d"][m] = fit_2d_sc["flow"].sample(xm_sc2, n_samples=1500, seed=1442)
        samps_all["unified_b2pt_4d"][m] = fit_4d_uni["flow"].sample(xm_u4, n_samples=1500, seed=1443)
        samps_all["2pt_only_4d"][m] = fit_4d_2pt["flow"].sample(xm_2p4, n_samples=1500, seed=1444)

        sc_all_u[m] = guard_uni.evaluate_alarms(xm_u2, dm_uni, samps_all["unified_b2pt_2d"][m], seed=1451)["scores"]
        ood_uni_res[m] = {
            ch: sm.compute_roc_metrics(sc_te_uni[ch], sc_all_u[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }
        sc_all_2[m] = guard_2pt.evaluate_alarms(xm_2p2, dm_2pt, samps_all["2pt_only_2d"][m], seed=1452)["scores"]
        ood_2pt_res[m] = {
            ch: sm.compute_roc_metrics(sc_te_2pt[ch], sc_all_2[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }
        if m != "dmo_nla_control":
            obs_res[m] = fls.summarize_observable_residuals(stress_2d[m], stress_2d["dmo_nla_control"])

    ood_crn_u, ood_crn_2 = {}, {}
    for m in STRESS_MODES:
        ood_crn_u[m] = {
            ch: sm.compute_roc_metrics(sc_all_u["dmo_nla_control"][ch], sc_all_u[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }
        ood_crn_2[m] = {
            ch: sm.compute_roc_metrics(sc_all_2["dmo_nla_control"][ch], sc_all_2[m][ch], target_fpr=0.05)
            for ch in ("probe_tension", "dual_gate_z", "flow_nll", "combined_max_z")
        }

    sbi_stress_results = {}
    for m in STRESS_MODES:
        sbi_stress_results[m] = {}
        for k_model in ("unified_b2pt_2d", "2pt_only_2d", "scalecut_b2pt_2d"):
            sbi_stress_results[m][k_model] = {
                "abs_bias": _summarize_bias(samps_all[k_model][m], truth_2d, ("S_8", "Omega_m")),
                "crn_shift": _summarize_crn_shift(
                    samps_all[k_model][m], samps_all[k_model]["dmo_nla_control"], ("S_8", "Omega_m")
                ),
            }
        for k_model in ("unified_b2pt_4d", "2pt_only_4d"):
            sbi_stress_results[m][k_model] = {
                "abs_bias": _summarize_bias(samps_all[k_model][m], truth_4d, ("S_8", "Omega_m", "A_bar", "log10_k_bar")),
                "crn_shift": _summarize_crn_shift(
                    samps_all[k_model][m], samps_all[k_model]["dmo_nla_control"], ("S_8", "Omega_m", "A_bar", "log10_k_bar")
                ),
            }
        sbi_stress_results[m]["hpd_coverage_2d_unified"] = _empirical_hpd_coverage_2d(samps_all["unified_b2pt_2d"][m], truth_2d)
        sbi_stress_results[m]["hpd_coverage_2d_2pt"] = _empirical_hpd_coverage_2d(samps_all["2pt_only_2d"][m], truth_2d)

    results = {
        "suite_config": {
            "nside": int(args.nside),
            "n_part": int(args.n_part),
            "box_mpc": float(args.box_mpc),
            "n_shells": int(args.n_shells),
            "n_stress": n_stress,
            "mean_halos_per_lightcone": float(np.mean(halo_counts)),
            "wave13_train_val_test": [n_train, n_val, n_test],
            "strictly_mock": True,
            "euclid_dr1_only": True,
            "halo_method": "peak_abundance_matched_sheth_tormen_hmf_log10M_13.5_15.3",
            "s19_regimes": {k: {"log10_mc": r.log10_mc, "theta_ej": r.theta_ej, "mu_beta": r.mu_beta} for k, r in fls.S19_REGIMES.items()},
            "ia_params": {"a1": 0.50, "bias_ta": 1.0, "a2": -0.75, "f_red": 0.30, "f_sat": 0.25, "a_c_red": 1.50, "a_s_red": 0.040, "a_s_blue": 0.010},
        },
        "fom_summary": fom_summary,
        "held_out_tarp": {
            "2d_unified_raw": {
                "ecp_68": float(tarp_te_2d["ecp_68"]),
                "ecp_95": float(tarp_te_2d["ecp_95"]),
                "iae": float(tarp_te_2d["integrated_abs_error"]),
                "ks_pvalue": float(tarp_te_2d["ks_pvalue"]),
            },
            "2d_unified_cal": {
                "best_temperature": tau_star_2d,
                "ecp_68": float(tarp_te_2d_cal["ecp_68"]),
                "ecp_95": float(tarp_te_2d_cal["ecp_95"]),
                "iae": float(tarp_te_2d_cal["integrated_abs_error"]),
                "ks_pvalue": float(tarp_te_2d_cal["ks_pvalue"]),
            },
            "4d_unified": {
                "ecp_68": float(tarp_te_4d["ecp_68"]),
                "ecp_95": float(tarp_te_4d["ecp_95"]),
                "iae": float(tarp_te_4d["integrated_abs_error"]),
                "ks_pvalue": float(tarp_te_4d["ks_pvalue"]),
            },
        },
        "observable_residuals": obs_res,
        "sbi_stress_results": sbi_stress_results,
        "ood_guard_unified_b2pt": ood_uni_res,
        "ood_guard_2pt_only": ood_2pt_res,
        "ood_guard_vs_crn_control_unified_b2pt": ood_crn_u,
        "ood_guard_vs_crn_control_2pt_only": ood_crn_2,
        "analyze_runtime_s": float(time.time() - t0),
    }

    plot_data = {}
    fig_paths = _make_figures(results, plot_data, Path(args.fig_dir))
    results["figure_paths"] = fig_paths

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ANALYZE] Wrote summary JSON -> {out_json} and {len(fig_paths)} figures in {time.time()-t0:.1f}s")


def run_fix_halo_ia_shard(args: argparse.Namespace) -> None:
    """Fast CRN refresh of ONLY ia_halo_cen_sat and combined_baryonify_halo_ia in an existing shard."""
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    shard_path = shard_dir / f"stress_shard_{int(args.shard_id):03d}.npz"
    if not shard_path.exists():
        print(f"[FIX_HALO_IA {args.shard_id}] Skipping missing shard {shard_path}")
        return
    old = dict(np.load(shard_path))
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
    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    s19_fid_tab = {"baryonify_fiducial": fls.build_s19_regime_table(cosmo_fid, fls.S19_REGIMES["baryonify_fiducial"], proj_cutoff=150.0, n_grid=1024)}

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

    i_start = int(args.shard_id) * int(args.n_per_shard)
    n_loc = int(old["vecs_3d"].shape[0])
    v_halo = np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64)
    v_comb = np.zeros((n_loc, DIM_2D_TOTAL), dtype=np.float64)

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

    for loc_i in range(n_loc):
        g_idx = i_start + loc_i
        lat = jax.random.normal(jax.random.key(args.seed + 50_000 + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        shells_j = _run_pm_shells(lat)
        shells_dmo = np.asarray(shells_j, dtype=np.float64)

        sh_sq = shells_j * shells_j
        sh_nl = sh_sq - jnp.mean(sh_sq, axis=-1, keepdims=True)
        dg_lin = beyond2pt.nbody_lens_overdensity(cosmo_fid, shells_j, chi_edges, z_grid, nz_lens, b1=(FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"]))
        dg_q = beyond2pt.nbody_lens_overdensity(
            cosmo_fid, sh_nl, chi_edges, z_grid, nz_lens,
            b1=(0.5 * FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[0]["b2_ref"], 0.5 * FIDUCIAL_THETA["alpha_b2"] * LENS_BINS_SPEC[1]["b2_ref"]),
        )
        rng = np.random.default_rng(args.seed + 700_000 + g_idx)
        dg_obs = np.asarray(dg_lin + dg_q, dtype=np.float64).copy()
        for lb in range(N_LENS_BINS):
            noise_l = np.zeros(npix, dtype=np.float64)
            noise_l[lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)
            dg_obs[lb] += noise_l
        alms_g = [sht.map2alm(jnp.asarray(dg_obs[lb], dtype=np.float64) * mask_lens_j, lmax=lmax, spin=0, nthreads=args.nthreads) for lb in range(N_LENS_BINS)]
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
        bary_fid = fls.baryonify_lightcone_shells(cosmo_fid, shells_dmo, halos, s19_fid_tab, nside=nside, epsilon_max=16.0, chunk=1 << 20)["baryonify_fiducial"]
        kap_bf, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, jnp.asarray(bary_fid, dtype=jnp.float64), chi_edges, z_grid, nz_src, a_ia=0.0, a_bar=0.0, nside=nside, lmax=lmax, nthreads=args.nthreads
        )
        q_bf, u_bf = kappa_to_shear_maps(kap_bf, nside=nside, lmax=lmax, nthreads=args.nthreads)

        q_hal, u_hal = fls.compute_ia_shear_maps(
            cosmo_fid, shells_dmo, chi_edges, z_grid, nz_src, halos,
            nside=nside, lmax=lmax, fp_pixels=fp_lo, mode="halo_cen_sat",
            a1=FIDUCIAL_THETA["A_IA"], bias_ta=1.0, a2=-0.75,
            f_red=0.30, f_sat=0.25, a_c_red=1.50, a_s_red=0.040, a_s_blue=0.010,
            nthreads=args.nthreads, seed=args.seed + 900_000 + 10 * g_idx,
        )
        v_halo[loc_i] = _fin(q_dmo + q_hal, u_dmo + u_hal, u1, u2, fg_fp, dg_obs, alms_g)
        v_comb[loc_i] = _fin(q_bf + q_hal, u_bf + u_hal, u1, u2, fg_fp, dg_obs, alms_g)

    old["vecs_2d_ia_halo_cen_sat"] = v_halo
    old["vecs_2d_combined_baryonify_halo_ia"] = v_comb
    _atomic_save_npz(Path(args.tmp_dir), shard_path, **old)
    print(f"[FIX_HALO_IA {args.shard_id}] Refreshed {shard_path} in {time.time() - t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("prep", "stress_shard", "fix_halo_ia_shard", "analyze"), required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-per-shard", type=int, default=8)
    p.add_argument("--n-stress", type=int, default=80)
    p.add_argument("--nside", type=int, default=1024)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=900.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--nthreads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--shard-dir", type=str, required=True)
    p.add_argument("--tmp-dir", type=str, default="/tmp")
    p.add_argument("--out-json", type=str, default="/project/6001537/cmurray/holiday_watershed/data/r3_w14_field_level_baryonify_ia_sbi_summary.json")
    p.add_argument("--fig-dir", type=str, default="/project/6001537/cmurray/holiday_watershed/figures")
    args = p.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode == "stress_shard":
        run_stress_shard(args)
    elif args.mode == "fix_halo_ia_shard":
        run_fix_halo_ia_shard(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()
