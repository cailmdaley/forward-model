#!/usr/bin/env python3
"""River 3 Wave 7: Unified Population + Full-Shape 3D P_ell(k) + N-body Beyond-2pt Mirror
with Empirical Shared-Lightcone 3D-2D Cross-Covariance, SSC, and Size-Split IA.

HARD BLINDING WALL:
  Strictly mock/simulation-based for ALL cosmology, 3x2pt, 3D full-shape P_ell(k),
  beyond-2pt, magnification, and size-split IA forecasts. NEVER reads, computes, or
  plots unblinded real-data galaxy shear (`we1`, `we2`, `e1`, `e2`) or real-data
  cosmological spectra.
  Loads ONLY:
    - UNIONS v2.0.0 footprint mask & per-pixel shape-noise variance via
      `HealpixSkyConditions.from_unions_maps_npz` (asserted free of galaxy shear).
    - Empirical 18-tile real MegaCam Balrog synthetic injection calibration
      (`r3_w2_real_megacam_balrog_18tiles.parquet` and `balrog_transfer_and_genshear.json`).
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
import numpy as np
import pyarrow.parquet as pq
from scipy.special import erf

jax.config.update("jax_enable_x64", True)

from narcissus import beyond2pt, population_mirror as pm, unified_mirror as um
from narcissus.cosmology import spectra, theory
from narcissus.fields import nbody, sht
from narcissus.galaxies import population as pop
from narcissus.fullshape import joint
from narcissus.contracts.conditions import HealpixSkyConditions
from narcissus.survey.surveys.unions_sky import load_unions_maps_npz

MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
W2_BALROG_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3/results/balrog_transfer_and_genshear.json"
)
MPL_STYLE = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3-w7/docs/assets/narcissus.mplstyle"
)

QSIGN = -1.0
USIGN = 1.0

# 3-bin UNIONS source tomography + 2-bin UNIONS x DESI/LSx lens tomography
N_SRC_BINS = 3
N_LENS_BINS = 2
THETA_SCALES = (8.0, 16.0, 32.0)
ELL_EDGES_KK = (30, 100, 220, 400, 650, 950)  # 5 ell bins x 6 pairs = 30
ELL_EDGES_GG = (30, 80, 160, 280, 450)  # 4 ell bins x 2 bins = 8
ELL_EDGES_GK = (30, 80, 160, 280, 450)  # 4 ell bins x 6 pairs = 24
PEAK_BIN_EDGES = (-0.5, 1.0, 2.5, 5.0)  # 27
PDF_BIN_EDGES = (-2.5, -0.5, 0.5, 2.5)  # 27

# 3D full-shape P_0(k), P_2(k) k-bins (matching Wave 5: 18 bins in [0.02, 0.20] Mpc^-1)
K_MIN_3D = 0.02
K_MAX_3D = 0.20
N_K_3D = 18
K_EDGES_3D = np.linspace(K_MIN_3D, K_MAX_3D, N_K_3D + 1)
K_BINS_3D = 0.5 * (K_EDGES_3D[:-1] + K_EDGES_3D[1:])

# Index slices into the 146-D 2D vector
SLICE_KK = np.arange(0, 30)
SLICE_GG = np.arange(30, 38)
SLICE_GK = np.arange(38, 62)
SLICE_B2PT = np.arange(62, 146)
SLICE_GGL_SHEAR_B2PT = np.concatenate([SLICE_KK, SLICE_GK, SLICE_B2PT])  # 138-D
SLICE_GGL_SHEAR_2PT = np.concatenate([SLICE_KK, SLICE_GK])  # 54-D

COSMO_PM_PARAMS = ("S_8", "Omega_m", "h", "n_s", "w_0", "m_nu")
REPROJ_PARAMS = ("A_IA", "eta_IA", "A_bar", "b1_0", "b1_1", "c_m", "c_n")
ALL_MOCK_PARAMS = COSMO_PM_PARAMS + REPROJ_PARAMS

LCDM_PARAMS = ("S_8", "Omega_m", "h", "n_s", "A_IA", "eta_IA", "A_bar", "b1_0", "b1_1", "c_m", "c_n")
EXT_PARAMS = (
    "S_8", "Omega_m", "h", "n_s", "w_0", "m_nu",
    "A_IA", "eta_IA", "A_bar", "b1_0", "b1_1", "c_m", "c_n",
)

FIDUCIAL_THETA = {
    "S_8": 0.80,
    "Omega_m": 0.31,
    "h": 0.68,
    "n_s": 0.965,
    "w_0": -1.0,
    "m_nu": 0.06,
    "A_IA": 0.50,
    "eta_IA": 0.0,
    "A_bar": 0.0,
    "b1_0": 1.35,
    "b1_1": 1.95,
    "c_m": 0.0,
    "c_n": 0.0,
}

CROWDING_BENCHMARK = {"c_m": -0.015, "c_n": +0.080}
CROWDING_EMPIRICAL = {"c_m": +0.0116, "c_n": -0.333}

DERIV_STEPS = {
    "S_8": 0.025,
    "Omega_m": 0.025,
    "h": 0.025,
    "n_s": 0.025,
    "w_0": 0.10,
    "m_nu": 0.04,
    "A_IA": 0.25,
    "eta_IA": 0.50,
    "A_bar": 0.20,
    "b1_0": 0.10,
    "b1_1": 0.10,
    "c_m": 0.0075,
    "c_n": 0.025,
}

BASE_PRIORS = {
    "h": 0.06,
    "n_s": 0.03,
    "A_IA": 1.0,
    "eta_IA": 2.0,
    "A_bar": 0.5,
    "b1_0": 1.0,
    "b1_1": 1.0,
}

LENS_BINS_SPEC = [
    {"name": "lowz_bgs_lsx", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2": -0.30, "nbar_3d": 5.0e-4},
    {"name": "midz_lrg_lsx", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.95, "b2": -0.45, "nbar_3d": 2.5e-4},
]
DESI_OVERLAP_FRAC = 0.65


def make_cosmo(
    s8: float,
    omega_m: float,
    h: float = 0.68,
    n_s: float = 0.965,
    w_0: float = -1.0,
    m_nu: float = 0.06,
    omega_b: float = 0.049,
) -> theory.Cosmology:
    sigma8 = float(s8) / math.sqrt(float(omega_m) / 0.30)
    return theory.Cosmology(
        omega_m=float(omega_m),
        omega_b=float(omega_b),
        h=float(h),
        n_s=float(n_s),
        sigma_8=sigma8,
        A_s=None,
        w0=float(w_0),
        m_nu=float(m_nu),
    )


def make_unions_source_and_lens_nz(n_z: int = 180) -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray, list[float]]:
    z = np.linspace(0.02, 1.80, n_z)
    z0 = 0.44
    nz_tot = (z / z0) ** 2 * np.exp(-((z / z0) ** 1.5))
    nz_tot /= np.trapezoid(nz_tot, z)

    cdf = np.cumsum(0.5 * (nz_tot[:-1] + nz_tot[1:]) * np.diff(z))
    cdf = np.concatenate([[0.0], cdf])
    z_cuts = [0.0, float(np.interp(1.0 / 3.0, cdf, z)), float(np.interp(2.0 / 3.0, cdf, z)), 3.0]

    sig_z = 0.05 * (1.0 + z)
    src_bins, src_means = [], []
    for b in range(N_SRC_BINS):
        lo, hi = z_cuts[b], z_cuts[b + 1]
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


def calibrate_balrog_crowding_priors_from_18tiles() -> dict:
    """Measure empirical 18-tile real MegaCam Balrog crowding slopes and jackknife uncertainties."""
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
        "w2_nonlinear_curvature_frac": float(nl_frac),
    }


def degrade_unions_mask_and_noise(
    sky: HealpixSkyConditions, target_nside: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Degrade UNIONS v2.0.0 nside=1024 mask & shape noise and compute 65% DESI overlap + mean LOS."""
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

    theta_fp, phi_fp = hp.pix2ang(target_nside, fp_lo)
    dec_fp = 90.0 - np.rad2deg(theta_fp)
    dec_cut = float(np.percentile(dec_fp, 100.0 * (1.0 - DESI_OVERLAP_FRAC)))
    mask_lens = np.zeros(npix_lo, dtype=np.float64)
    lens_pix = fp_lo[dec_fp >= dec_cut]
    mask_lens[lens_pix] = 1.0
    area_overlap_deg2 = float(lens_pix.size * pix_deg2)

    # Mean unit line-of-sight vector of the UNIONS x DESI overlap mask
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
    balrog_cal = calibrate_balrog_crowding_priors_from_18tiles()
    print(
        f"       UNIONS={area_unions:.1f} deg^2, DESI overlap={area_overlap:.1f} deg^2, "
        f"LOS={np.round(los_vec, 3)}"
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
            sm = sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            sigma_refs[b, s_idx] = float(jnp.std(sm[int_pix]))

    shard_dir = Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        shard_dir / "prep.npz",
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
    )
    print(f"[PREP] Saved {shard_dir / 'prep.npz'} ({time.time() - t0:.1f}s)")


def run_mocks_shard(args: argparse.Namespace) -> None:
    """Generate shared 3D+2D N-body PM realizations from the EXACT SAME 3D linear field `delta`."""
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
    nz_src = prep["nz_src"]
    nz_lens = prep["nz_lens"]
    lens_shot_std = prep["lens_shot_std"]
    chi_edges = prep["chi_edges"]
    sigma_refs = prep["sigma_refs"]

    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    shard_id = int(args.shard_id)
    n_mocks = int(args.n_mocks_shard)
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    mask_lens_j = jnp.asarray(mask_lens, dtype=jnp.float64)
    lens_pix = np.flatnonzero(mask_lens > 0.5)
    npix = hp.nside2npix(nside)

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)
    los_j = jnp.asarray(los_vec, dtype=jnp.float32)

    @jax.jit
    def _run_shared_pm(lat, shot_key0, shot_key1):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        # 2D lightcone shells from `delta`
        shells = nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )
        # 3D redshift-space multipoles at z_0 and z_1 from the EXACT SAME `delta`!
        _, p0_0, p2_0 = um.pm_redshift_space_multipoles(
            cosmo_fid, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[0]["z_eff"],
            los_vec=los_j, b1=LENS_BINS_SPEC[0]["b1"], k_edges=K_EDGES_3D,
            nbar_3d=LENS_BINS_SPEC[0]["nbar_3d"], key=shot_key0, n_steps=6, mesh_factor=2,
        )
        _, p0_1, p2_1 = um.pm_redshift_space_multipoles(
            cosmo_fid, delta, box_size=box_mpc, z_eff=LENS_BINS_SPEC[1]["z_eff"],
            los_vec=los_j, b1=LENS_BINS_SPEC[1]["b1"], k_edges=K_EDGES_3D,
            nbar_3d=LENS_BINS_SPEC[1]["nbar_3d"], key=shot_key1, n_steps=6, mesh_factor=2,
        )
        pk3d_vec = jnp.concatenate([p0_0, p2_0, p0_1, p2_1], axis=0)
        return shells, pk3d_vec

    vecs_2d = np.zeros((n_mocks, 146), dtype=np.float64)
    vecs_3d = np.zeros((n_mocks, 4 * N_K_3D), dtype=np.float64)

    for i in range(n_mocks):
        g_idx = shard_id * n_mocks + i
        lat = jax.random.normal(jax.random.key(args.seed + 10_000 + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sk0 = jax.random.key(args.seed + 50_000 + 2 * g_idx)
        sk1 = jax.random.key(args.seed + 50_000 + 2 * g_idx + 1)
        shells, pk3d_vec = _run_shared_pm(lat, sk0, sk1)

        kap, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, shells, chi_edges, z_grid, nz_src,
            a_ia=FIDUCIAL_THETA["A_IA"], eta_ia=FIDUCIAL_THETA["eta_IA"], a_bar=0.0,
        )
        dg = beyond2pt.nbody_lens_overdensity(
            cosmo_fid, shells, chi_edges, z_grid, nz_lens,
            b1=(FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"]),
        )
        g1, g2 = kappa_to_shear_maps(kap, nside=nside, lmax=lmax, nthreads=args.nthreads)
        rng = np.random.default_rng(args.seed + 20_000 + g_idx)
        e1_fp = g1[:, fp_lo] + rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        e2_fp = g2[:, fp_lo] + rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]
        dg_obs = np.asarray(dg, dtype=np.float64).copy()
        for lb in range(N_LENS_BINS):
            noise_l = np.zeros(npix, dtype=np.float64)
            noise_l[lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)
            dg_obs[lb] += noise_l

        vecs_2d[i] = measure_2d_vector(
            e1_fp, e2_fp, dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix=int_pix,
            nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
        )
        vecs_3d[i] = np.asarray(pk3d_vec, dtype=np.float64)
        if (i + 1) % 8 == 0 or (i + 1) == n_mocks:
            print(f"[MOCKS shard {shard_id}] {i + 1}/{n_mocks} ({time.time() - t0:.1f}s)")

    out_path = shard_dir / f"mocks_shard_{shard_id:02d}.npz"
    np.savez_compressed(out_path, vecs_2d=vecs_2d, vecs_3d=vecs_3d)
    print(f"[MOCKS shard {shard_id}] Saved {out_path} ({time.time() - t0:.1f}s)")


def run_derivs_shard(args: argparse.Namespace) -> None:
    """Compute CRN 2D derivatives for all 13 mock parameters + empirical/benchmark Balrog injections."""
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")
    mask_src = prep["mask_src"]
    mask_lens = prep["mask_lens"]
    fp_lo = prep["fp_lo"]
    sig_e1_bin = prep["sig_e1_bin"]
    sig_e2_bin = prep["sig_e2_bin"]
    int_pix = prep["int_pix"]
    nbrs = prep["nbrs"]
    z_grid = prep["z_grid"]
    nz_src = prep["nz_src"]
    nz_lens = prep["nz_lens"]
    lens_shot_std = prep["lens_shot_std"]
    chi_edges = prep["chi_edges"]
    sigma_refs = prep["sigma_refs"]
    fg_std = float(prep["fg_std"])
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    nl_frac = float(balrog_cal["w2_nonlinear_curvature_frac"])

    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    shard_id = int(args.shard_id)
    n_deriv = int(args.n_deriv_shard)
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    mask_lens_j = jnp.asarray(mask_lens, dtype=jnp.float64)
    lens_pix = np.flatnonzero(mask_lens > 0.5)
    npix = hp.nside2npix(nside)
    k_lin = jnp.geomspace(1e-4, 20.0, 512)

    @jax.jit
    def _run_pm_cosmo(lat, omega_m, sigma_8, h, n_s, w0, m_nu):
        c = theory.Cosmology(
            omega_m=omega_m, omega_b=0.049, h=h, n_s=n_s, sigma_8=sigma_8, A_s=None, w0=w0, m_nu=m_nu
        )
        pk = theory.linear_matter_power(c, k_lin, 0.0)
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk)
        return nbody.pm_shells(
            c, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )

    def _eval_from_shells(shells, th, n1, n2, nl_lens, crowding_mode="linear"):
        c = make_cosmo(th["S_8"], th["Omega_m"], th["h"], th["n_s"], th["w_0"], th["m_nu"])
        kap, fg = beyond2pt.nbody_tomographic_convergence(
            c, shells, chi_edges, z_grid, nz_src,
            a_ia=th["A_IA"], eta_ia=th["eta_IA"], a_bar=th["A_bar"],
        )
        dg = beyond2pt.nbody_lens_overdensity(c, shells, chi_edges, z_grid, nz_lens, b1=(th["b1_0"], th["b1_1"]))
        g1, g2 = kappa_to_shear_maps(kap, nside=nside, lmax=lmax, nthreads=args.nthreads)
        g1_fp, g2_fp = g1[:, fp_lo], g2[:, fp_lo]
        fg_fp = np.asarray(fg[fp_lo], dtype=np.float64)
        if crowding_mode == "linear":
            cr = beyond2pt.BalrogCrowdingParams(c_m=th["c_m"], c_n=th["c_n"])
            e1_fp, e2_fp = beyond2pt.apply_balrog_crowding(
                jnp.asarray(g1_fp), jnp.asarray(g2_fp), jnp.asarray(n1), jnp.asarray(n2),
                jnp.asarray(fg_fp), cr, crowding_std=fg_std,
            )
            e1_fp, e2_fp = np.asarray(e1_fp, dtype=np.float64), np.asarray(e2_fp, dtype=np.float64)
        else:
            e1_fp, e2_fp = apply_nonlinear_balrog_crowding_misspecified(
                g1_fp, g2_fp, n1, n2, fg_fp, fg_std, th["c_m"], th["c_n"], nl_frac
            )
        dg_obs = np.asarray(dg, dtype=np.float64) + nl_lens
        return measure_2d_vector(
            e1_fp, e2_fp, dg_obs, fp=fp_lo, nside=nside, lmax=lmax,
            mask_src_j=mask_src_j, mask_lens_j=mask_lens_j, int_pix=int_pix,
            nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
        )

    n_p = len(ALL_MOCK_PARAMS)
    jac_seeds = np.zeros((n_deriv, 146, n_p), dtype=np.float64)
    inj_emp_lin = np.zeros((n_deriv, 146), dtype=np.float64)
    inj_emp_nl = np.zeros((n_deriv, 146), dtype=np.float64)
    inj_bench_nl = np.zeros((n_deriv, 146), dtype=np.float64)

    c_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )

    for i in range(n_deriv):
        g_idx = shard_id * n_deriv + i
        lat = jax.random.normal(jax.random.key(args.seed + 80_000 + g_idx), (n_part, n_part, n_part), dtype=jnp.float32)
        rng = np.random.default_rng(args.seed + 90_000 + g_idx)
        n1 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e1_bin[None, :]
        n2 = rng.normal(0.0, 1.0, (N_SRC_BINS, fp_lo.size)) * sig_e2_bin[None, :]
        nl_lens = np.zeros((N_LENS_BINS, npix), dtype=np.float64)
        for lb in range(N_LENS_BINS):
            nl_lens[lb, lens_pix] = rng.normal(0.0, lens_shot_std[lb], lens_pix.size)

        sh_fid = _run_pm_cosmo(lat, c_fid.omega_m, c_fid.sigma_8, c_fid.h, c_fid.n_s, c_fid.w0, c_fid.m_nu)
        v_fid = _eval_from_shells(sh_fid, FIDUCIAL_THETA, n1, n2, nl_lens, "linear")

        for p_idx, pname in enumerate(ALL_MOCK_PARAMS):
            step = DERIV_STEPS[pname]
            th_p = dict(FIDUCIAL_THETA); th_p[pname] += step
            th_m = dict(FIDUCIAL_THETA); th_m[pname] -= step
            if pname in COSMO_PM_PARAMS:
                cp = make_cosmo(th_p["S_8"], th_p["Omega_m"], th_p["h"], th_p["n_s"], th_p["w_0"], th_p["m_nu"])
                cm = make_cosmo(th_m["S_8"], th_m["Omega_m"], th_m["h"], th_m["n_s"], th_m["w_0"], th_m["m_nu"])
                sh_p = _run_pm_cosmo(lat, cp.omega_m, cp.sigma_8, cp.h, cp.n_s, cp.w0, cp.m_nu)
                sh_m = _run_pm_cosmo(lat, cm.omega_m, cm.sigma_8, cm.h, cm.n_s, cm.w0, cm.m_nu)
                vp = _eval_from_shells(sh_p, th_p, n1, n2, nl_lens, "linear")
                vm = _eval_from_shells(sh_m, th_m, n1, n2, nl_lens, "linear")
            else:
                vp = _eval_from_shells(sh_fid, th_p, n1, n2, nl_lens, "linear")
                vm = _eval_from_shells(sh_fid, th_m, n1, n2, nl_lens, "linear")
            jac_seeds[i, :, p_idx] = (vp - vm) / (2.0 * step)

        # Balrog crowding injections relative to fiducial
        th_emp = dict(FIDUCIAL_THETA); th_emp.update(CROWDING_EMPIRICAL)
        th_ben = dict(FIDUCIAL_THETA); th_ben.update(CROWDING_BENCHMARK)
        inj_emp_lin[i] = _eval_from_shells(sh_fid, th_emp, n1, n2, nl_lens, "linear") - v_fid
        inj_emp_nl[i] = _eval_from_shells(sh_fid, th_emp, n1, n2, nl_lens, "nonlinear") - v_fid
        inj_bench_nl[i] = _eval_from_shells(sh_fid, th_ben, n1, n2, nl_lens, "nonlinear") - v_fid
        print(f"[DERIVS shard {shard_id}] seed {i + 1}/{n_deriv} ({time.time() - t0:.1f}s)")

    out_path = shard_dir / f"derivs_shard_{shard_id:02d}.npz"
    np.savez_compressed(
        out_path,
        jac_seeds=jac_seeds,
        inj_emp_lin=inj_emp_lin,
        inj_emp_nl=inj_emp_nl,
        inj_bench_nl=inj_bench_nl,
    )
    print(f"[DERIVS shard {shard_id}] Saved {out_path} ({time.time() - t0:.1f}s)")


def build_3d_fullshape_block(
    area_deg2: float,
    *,
    shared_cosmo_params: tuple[str, ...],
    sigma_z0: float = 0.0,
    f_out: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float], np.ndarray, list[dict]]:
    """Build full un-marginalized 3D P_0(k), P_2(k) Jacobian, analytic covariance, and EFT priors."""
    dk = float(K_EDGES_3D[1] - K_EDGES_3D[0])
    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    f_sky_sr = float(area_deg2) * (math.pi / 180.0) ** 2
    pz = joint.PhotoZSmearingParams(
        sigma_z0=sigma_z0, f_out=f_out, kernel="lorentzian" if sigma_z0 > 0 else "gaussian"
    )

    n_3d = 2 * 2 * N_K_3D  # 2 lens bins x (P0, P2) x 18 k-bins = 72
    eft_names = []
    eft_priors: dict[str, float] = {}
    cov_blocks = []
    mean_blocks = []
    bin_meta = []

    shared_names = list(shared_cosmo_params) + ["b1_0", "b1_1"]
    # Build columns for shared_names + 10 EFT nuisances (5 per bin)
    for b_idx, spec in enumerate(LENS_BINS_SPEC):
        p_shot_ref = 1.0 / float(spec["nbar_3d"])
        for nname, psig in [
            ("b2", 1.0), ("c0", 20.0), ("c2", 20.0), ("sigma_v", 2.0), ("p_shot", 0.30 * p_shot_ref)
        ]:
            full_name = f"{nname}_{b_idx}"
            eft_names.append(full_name)
            eft_priors[full_name] = psig

    all_3d_cols = shared_names + eft_names
    jac_3d = np.zeros((n_3d, len(all_3d_cols)), dtype=np.float64)
    k_j = jnp.asarray(K_BINS_3D, dtype=jnp.float64)

    for b_idx, spec in enumerate(LENS_BINS_SPEC):
        chi_lo = float(theory.comoving_distance(cosmo_fid, jnp.asarray(spec["z_lo"])))
        chi_hi = float(theory.comoving_distance(cosmo_fid, jnp.asarray(spec["z_hi"])))
        v_eff = (f_sky_sr / 3.0) * (chi_hi**3 - chi_lo**3)
        z_eff = float(spec["z_eff"])
        nbar = float(spec["nbar_3d"])
        b1_fid = float(spec["b1"])
        b2_fid = float(spec["b2"])
        p_shot_ref = 1.0 / nbar

        def _make_jp(th_c, b1_v, b2_v, c0_v, c2_v, sv_v, ps_v):
            c_use = make_cosmo(th_c["S_8"], th_c["Omega_m"], th_c["h"], th_c["n_s"], th_c["w_0"], th_c["m_nu"])
            a_par, a_perp = joint.ap_scaling_factors(c_use, cosmo_fid, z_eff)
            return joint.JointParams(
                cosmo=c_use,
                bias=joint.GalaxyBiasParams.coevolution(b1=b1_v, b2=b2_v, c0=c0_v, c2=c2_v, sigma_v=sv_v, p_shot=ps_v),
                photoz=pz,
                alpha_par=a_par,
                alpha_perp=a_perp,
            )

        jp_fid = _make_jp(FIDUCIAL_THETA, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)
        cov_b = joint.cov_pk_multipoles_3d(jp_fid, K_BINS_3D, dk=dk, z_eff=z_eff, nbar_3d=nbar, v_eff=v_eff, ells=(0, 2))
        cov_blocks.append(cov_b)

        def _eval_b(th_c, b1_v, b2_v, c0_v, c2_v, sv_v, ps_v):
            jp = _make_jp(th_c, b1_v, b2_v, c0_v, c2_v, sv_v, ps_v)
            pk_d = joint.pk_multipoles_3d(jp, k_j, z_eff, ells=(0, 2))
            return np.concatenate([np.asarray(pk_d[0], dtype=np.float64), np.asarray(pk_d[2], dtype=np.float64)])

        p_fid = _eval_b(FIDUCIAL_THETA, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)
        mean_blocks.append(p_fid)
        r0 = b_idx * 2 * N_K_3D
        r1 = r0 + 2 * N_K_3D

        for c_i, pname in enumerate(shared_cosmo_params):
            step = DERIV_STEPS[pname] * 0.4
            th_p = dict(FIDUCIAL_THETA); th_p[pname] += step
            th_m = dict(FIDUCIAL_THETA); th_m[pname] -= step
            jac_3d[r0:r1, c_i] = (_eval_b(th_p, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0) - _eval_b(th_m, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)) / (2.0 * step)

        db1 = 0.02
        b1_col = len(shared_cosmo_params) + b_idx
        jac_3d[r0:r1, b1_col] = (_eval_b(FIDUCIAL_THETA, b1_fid + db1, b2_fid, 0.0, 0.0, 3.0, 0.0) - _eval_b(FIDUCIAL_THETA, b1_fid - db1, b2_fid, 0.0, 0.0, 3.0, 0.0)) / (2.0 * db1)

        local_steps = [("b2", 0.05), ("c0", 1.0), ("c2", 1.0), ("sigma_v", 0.2), ("p_shot", 0.05 * p_shot_ref)]
        key_map = {"b2": "b2_v", "c0": "c0_v", "c2": "c2_v", "sigma_v": "sv_v", "p_shot": "ps_v"}
        for j_loc, (nname, nstep) in enumerate(local_steps):
            kw_p = {"b2_v": b2_fid, "c0_v": 0.0, "c2_v": 0.0, "sv_v": 3.0, "ps_v": 0.0}
            kw_m = dict(kw_p)
            kw_p[key_map[nname]] += nstep
            kw_m[key_map[nname]] -= nstep
            col_idx = len(shared_names) + b_idx * 5 + j_loc
            jac_3d[r0:r1, col_idx] = (_eval_b(FIDUCIAL_THETA, b1_fid, **kw_p) - _eval_b(FIDUCIAL_THETA, b1_fid, **kw_m)) / (2.0 * nstep)

        bin_meta.append({"name": spec["name"], "z_eff": z_eff, "v_eff_mpc3": v_eff, "v_eff_gpc3": v_eff / 1e9})

    cov_3d = np.block([
        [cov_blocks[0], np.zeros_like(cov_blocks[0])],
        [np.zeros_like(cov_blocks[0]), cov_blocks[1]],
    ])
    return jac_3d, cov_3d, all_3d_cols, eft_priors, np.concatenate(mean_blocks), bin_meta


def compute_fsigma8_sigma(param_names: list[str], param_cov: np.ndarray, z_eff: float = 0.52) -> dict:
    def _fs8(th: dict) -> float:
        c = make_cosmo(th["S_8"], th["Omega_m"], th["h"], th["n_s"], th["w_0"], th["m_nu"])
        return float(joint.fsigma8(c, z_eff))

    val = _fs8(FIDUCIAL_THETA)
    grad = np.zeros(len(param_names), dtype=np.float64)
    for i, pname in enumerate(param_names):
        if pname in COSMO_PM_PARAMS:
            step = DERIV_STEPS[pname] * 0.2
            th_p = dict(FIDUCIAL_THETA); th_p[pname] += step
            th_m = dict(FIDUCIAL_THETA); th_m[pname] -= step
            grad[i] = (_fs8(th_p) - _fs8(th_m)) / (2.0 * step)
    sig = float(math.sqrt(max(float(grad @ param_cov @ grad), 0.0)))
    return {"z_eff": z_eff, "fiducial": val, "sigma": sig, "rel_err_pct": 100.0 * sig / max(val, 1e-12)}


def run_population_unified_benchmark(
    *,
    cosmo_fid: theory.Cosmology,
    z_grid: np.ndarray,
    nz_lens: np.ndarray,
    area_unions: float,
    area_overlap: float,
    cov_3d: np.ndarray,
    jac_3d_ext: np.ndarray,
    cols_3d_ext: list[str],
    eft_priors: dict[str, float],
    r_cross_b2pt_3d_mean_abs: float,
    cov_2d_b2pt_prec_gain: float,
    emp_balrog_bias_lcdm: dict,
    emp_balrog_bias_ext: dict,
    mit_balrog_bias_lcdm: dict,
    mit_balrog_bias_ext: dict,
    emp_crosscov_fom_ratio_lcdm: float,
    emp_crosscov_fom_ratio_ext: float,
    ssc_fom_ratio_lcdm: float,
    ssc_fom_ratio_ext: float,
) -> dict:
    """Pillar 2: Full Unified UNIONS Mirror Benchmark combining:
      - 2-bin size-split source tomography (Delta A1 = +1.5 blue size-split IA)
      - Exact JAX magnification alpha_mag(z) via `narcissus.population_mirror`
      - Empirical MegaCam Balrog crowding (unmitigated vs 30-tile calibrated)
      - `narcissus.fullshape` 3D P_ell(k) + tomographic beyond-2pt + empirical 3D-2D cross-cov + SSC.
    """
    print("[PILLAR 2] Running narcissus.population exact JAX alpha_mag & 2-bin size-split IA mirror...")
    params_pop = pop.default_params()
    tables = pop.sed_tables(pm.UNIONS_BANDS)
    z_grid_sed, templates = pm.build_sed_mixture_grid(tables)
    noise_nom = pm.unions_default_noise(depth_scatter=0.0)
    z_lens_edges = np.array([0.20, 0.40, 0.65], dtype=np.float64)
    sel_qual = pm.FrostzSelectionParams(bin_edges=(0.20, 0.40, 0.65), use_quality_cut=True)

    # 1) Exact JAX alpha_mag(z) vs naive single-band slope on our 2 UNIONS x DESI/LSx lens bins
    alpha_ad_list, alpha_naive_list = [], []
    for sub in range(4):
        cat_l = pop.sample_population(
            params_pop, tables, area=2.0, key=jax.random.key(7100 + sub),
            mag_limit=23.4, band="panstarrs-i",
        )
        is_gal = cat_l.object_type == 0
        flux_g = jnp.asarray(cat_l.flux[is_gal], dtype=jnp.float64)
        hlr_g = jnp.asarray(cat_l.hlr[is_gal], dtype=jnp.float64)
        k_obs = jax.random.key(7200 + sub)
        res_ad = pm.differentiable_magnification_alpha(
            flux_g, hlr_g, k_obs, noise_nom, z_grid_sed, templates, sel_qual, include_size_mag=True,
        )
        obs_l = pop.observe(flux_g, hlr_g, k_obs, noise_nom, detection_band=2)
        pz_l = pm.differentiable_photoz(obs_l.flux, obs_l.flux_err, z_grid_sed, templates)
        mag_i = np.asarray(pm.flux_to_ab_mag(obs_l.flux[:, 3]))
        zp_l = np.asarray(pz_l.z_phot)
        sz_l = np.asarray(pz_l.sigma_z)
        od_l = np.asarray(pz_l.odds)
        qual_mask = ((sz_l / (1.0 + zp_l)) <= sel_qual.sigma_z_max) & (od_l >= sel_qual.odds_min)
        res_naive = pm.naive_number_count_slope(
            mag_i, zp_l, sel_qual.bin_edges, i_max=22.5, dm=0.25, base_mask=qual_mask,
        )
        alpha_ad_list.append(np.asarray(res_ad.alpha_mag, dtype=np.float64))
        alpha_naive_list.append(np.asarray(res_naive.alpha_mag, dtype=np.float64))

    alpha_exact = np.mean(alpha_ad_list, axis=0)
    alpha_exact_err = np.std(alpha_ad_list, axis=0, ddof=1) / math.sqrt(len(alpha_ad_list))
    alpha_naive = np.mean(alpha_naive_list, axis=0)
    print(f"       Exact JAX alpha_mag = {np.round(alpha_exact, 3)} +/- {np.round(alpha_exact_err, 3)} vs naive = {np.round(alpha_naive, 3)}")

    # 2) UNIONS DR6 source population split into blue-small, blue-large, red (Delta A1 = +1.5)
    cat_s = pop.sample_population(
        params_pop, tables, area=3.0, key=jax.random.key(8801),
        mag_limit=24.5, band="cfht_megacam-r",
    )
    obs_s = pop.observe(
        jnp.asarray(cat_s.flux), jnp.asarray(cat_s.hlr),
        jax.random.key(8802), pm.unions_default_noise(depth_scatter=0.2), detection_band=2,
    )
    a1_red, a1_blue_small, a1_blue_large = 2.5, -0.75, +0.75  # Delta A1 = +1.5 (8.6 sigma UNIONS detection)
    summary = pm.summarize_population_splits_and_stars(
        cat_s, obs_s, r_band=2, r_min=18.0, r_max=24.5, star_radius_cut=0.38,
        a1_red=a1_red, a1_blue_small=a1_blue_small, a1_blue_large=a1_blue_large, z_grid=z_grid,
    )

    # Shear-weight tilt (large galaxies carry ~18% higher ivar shear weight in ShapePipe)
    w_bs = 0.91 * summary.f_blue_small
    w_bl = 1.09 * summary.f_blue_large
    w_red = 1.00 * summary.f_red
    w_tot = w_bs + w_bl + w_red
    w_bs, w_bl, w_red = w_bs / w_tot, w_bl / w_tot, w_red / w_tot

    ell_edges = np.geomspace(30.0, 950.0, 12)
    ell_centers = np.rint(0.5 * (ell_edges[:-1] + ell_edges[1:])).astype(np.int64)
    z_j = jnp.asarray(z_grid, dtype=jnp.float64)
    nz_l_j = jnp.asarray(nz_lens, dtype=jnp.float64)
    b_fid = jnp.array([FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"]], dtype=jnp.float64)
    s_mag_exact = jnp.asarray(0.4 * alpha_exact, dtype=jnp.float64)
    s_mag_naive = jnp.asarray(0.4 * alpha_naive, dtype=jnp.float64)

    nz_sub = jnp.asarray(np.vstack([summary.nz_blue_small, summary.nz_blue_large, summary.nz_red]), dtype=jnp.float64)
    a1_sub = jnp.array([a1_blue_small, a1_blue_large, a1_red], dtype=jnp.float64)
    a1_mean_naive = float(w_bs * a1_blue_small + w_bl * a1_blue_large + w_red * a1_red)

    # Exact 3-component truth C_ell with exact JAX alpha_mag
    lens_tr_ex = spectra.NumberCounts(z=z_j, nz=nz_l_j, bias=b_fid, magnification_slope=s_mag_exact)
    sub_tr = spectra.WeakLensing(z=z_j, nz=nz_sub, a1=a1_sub, eta1=0.0)
    cls_sub = np.asarray(spectra.angular_cls(cosmo_fid, [lens_tr_ex, sub_tr], ell_centers, theory.nonlinear_matter_power, ell_limber=0, z_max=1.8))

    # Build 1-bin (unsplit) and 2-bin (size-split) GGL + shear data vectors (dropping redundant C_ell^gg for 3D combination)
    f_sky_src = area_unions / 41252.96125
    f_sky_ov = area_overlap / 41252.96125

    def _knox_cov_subset(cls_mat, pairs, n_dens, sig_e, n_lens):
        n_l = ell_centers.size
        d_ell = np.diff(ell_edges)
        n_tot = len(pairs) * n_l
        cov = np.zeros((n_tot, n_tot), dtype=np.float64)
        sr_per_arcmin2 = (math.pi / (180.0 * 60.0)) ** 2
        nl_noise = np.zeros(len(n_dens), dtype=np.float64)
        for i in range(len(n_dens)):
            if i < n_lens:
                nl_noise[i] = 1.0 / (n_dens[i] / sr_per_arcmin2)
            else:
                nl_noise[i] = (sig_e[i] ** 2) / (n_dens[i] / sr_per_arcmin2)

        def _c(a, b):
            return cls_mat[a, b] + (nl_noise[a] if a == b else 0.0)

        for p1, (a, b) in enumerate(pairs):
            for p2, (c, d) in enumerate(pairs):
                f_sky = f_sky_src if (a >= n_lens and b >= n_lens and c >= n_lens and d >= n_lens) else f_sky_ov
                n_modes = (2.0 * ell_centers + 1.0) * d_ell * f_sky
                val = (_c(a, c) * _c(b, d) + _c(a, d) * _c(b, c)) / np.maximum(n_modes, 1.0)
                for k in range(n_l):
                    cov[p1 * n_l + k, p2 * n_l + k] = val[k]
        return 0.5 * (cov + cov.T)

    # --- 1-bin unsplit source sample ---
    w_vec = np.array([w_bs, w_bl, w_red])
    cls_1 = np.zeros((3, 3, ell_centers.size), dtype=np.float64)
    cls_1[:2, :2] = cls_sub[:2, :2]
    for i in range(2):
        gk = sum(w_vec[p] * cls_sub[i, 2 + p] for p in range(3))
        cls_1[i, 2] = gk; cls_1[2, i] = gk
    cls_1[2, 2] = sum(w_vec[p] * w_vec[q] * cls_sub[2 + p, 2 + q] for p in range(3) for q in range(3))
    pairs_1 = [(0, 2), (1, 2), (2, 2)]  # GGL + shear (no redundant C_ell^gg when combined with 3D P_ell)
    nz_1src = jnp.asarray((w_bs * summary.nz_blue_small + w_bl * summary.nz_blue_large + w_red * summary.nz_red)[None, :], dtype=jnp.float64)
    cov_1 = _knox_cov_subset(cls_1, pairs_1, [0.35, 0.30, 7.5], [0.0, 0.0, 0.27], 2)
    d_truth_1 = np.concatenate([cls_1[a, b] for a, b in pairs_1])

    # --- 2-bin size-split source sample (Small vs Large) ---
    ws_b, ws_r = w_bs, 0.45 * w_red
    wl_b, wl_r = w_bl, 0.55 * w_red
    fs_tot, fl_tot = ws_b + ws_r, wl_b + wl_r
    nz_small = (ws_b * summary.nz_blue_small + ws_r * summary.nz_red) / fs_tot
    nz_large = (wl_b * summary.nz_blue_large + wl_r * summary.nz_red) / fl_tot
    nz_2src = jnp.asarray(np.vstack([nz_small, nz_large]), dtype=jnp.float64)
    a1_small_eff = (ws_b * a1_blue_small + ws_r * a1_red) / fs_tot
    a1_large_eff = (wl_b * a1_blue_large + wl_r * a1_red) / fl_tot

    w2 = np.array([[ws_b / fs_tot, 0.0, ws_r / fs_tot], [0.0, wl_b / fl_tot, wl_r / fl_tot]])
    cls_2 = np.zeros((4, 4, ell_centers.size), dtype=np.float64)
    cls_2[:2, :2] = cls_sub[:2, :2]
    for s_i in range(2):
        for i in range(2):
            gk = sum(w2[s_i, p] * cls_sub[i, 2 + p] for p in range(3))
            cls_2[i, 2 + s_i] = gk; cls_2[2 + s_i, i] = gk
        for s_j in range(s_i, 2):
            kk = sum(w2[s_i, p] * w2[s_j, q] * cls_sub[2 + p, 2 + q] for p in range(3) for q in range(3))
            cls_2[2 + s_i, 2 + s_j] = kk; cls_2[2 + s_j, 2 + s_i] = kk
    pairs_2 = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]
    cov_2 = _knox_cov_subset(cls_2, pairs_2, [0.35, 0.30, 7.5 * fs_tot, 7.5 * fl_tot], [0.0, 0.0, 0.27, 0.27], 2)
    d_truth_2 = np.concatenate([cls_2[a, b] for a, b in pairs_2])

    # Build analytic 3D-2D transverse cross-covariance for both 1-bin and 2-bin setups
    def _eval_model_2d(th_dict, nz_s, a1_vals, s_mag_vals, pairs):
        c = make_cosmo(th_dict["S_8"], th_dict["Omega_m"], th_dict["h"], th_dict["n_s"], th_dict["w_0"], th_dict["m_nu"])
        l_tr = spectra.NumberCounts(z=z_j, nz=nz_l_j, bias=jnp.array([th_dict["b1_0"], th_dict["b1_1"]]), magnification_slope=s_mag_vals)
        s_tr = spectra.WeakLensing(z=z_j, nz=nz_s, a1=a1_vals, eta1=0.0)
        cm = np.asarray(spectra.angular_cls(c, [l_tr, s_tr], ell_centers, theory.nonlinear_matter_power, ell_limber=0, z_max=1.8))
        return np.concatenate([cm[a, b] for a, b in pairs])

    def _run_joint_case(nz_s, a1_init, s_mag_model, pairs, cov_2d, d_truth, size_split: bool, param_set: tuple[str, ...]):
        # Parameters: param_set (cosmo + b1_0, b1_1) + IA params + 10 3D EFT nuisances
        ia_names = ["A_IA_small", "A_IA_large"] if size_split else ["A_IA"]
        eft_only = [c for c in cols_3d_ext if c not in COSMO_PM_PARAMS and c not in ("b1_0", "b1_1")]
        all_names = list(param_set) + ia_names + eft_only

        n_2d = d_truth.size
        n_3d = cov_3d.shape[0]
        jac = np.zeros((n_2d + n_3d, len(all_names)), dtype=np.float64)

        d_mod_0 = _eval_model_2d(FIDUCIAL_THETA, nz_s, a1_init, s_mag_model, pairs)
        for col_i, pname in enumerate(param_set):
            step = DERIV_STEPS[pname] * 0.4
            th_p = dict(FIDUCIAL_THETA); th_p[pname] += step
            th_m = dict(FIDUCIAL_THETA); th_m[pname] -= step
            vp = _eval_model_2d(th_p, nz_s, a1_init, s_mag_model, pairs)
            vm = _eval_model_2d(th_m, nz_s, a1_init, s_mag_model, pairs)
            jac[:n_2d, col_i] = (vp - vm) / (2.0 * step)
        for j_ia, _ in enumerate(ia_names):
            da = 0.15
            ap = np.asarray(a1_init, dtype=np.float64).copy()
            am = np.asarray(a1_init, dtype=np.float64).copy()
            ap[j_ia] += da; am[j_ia] -= da
            vp = _eval_model_2d(FIDUCIAL_THETA, nz_s, jnp.asarray(ap), s_mag_model, pairs)
            vm = _eval_model_2d(FIDUCIAL_THETA, nz_s, jnp.asarray(am), s_mag_model, pairs)
            jac[:n_2d, len(param_set) + j_ia] = (vp - vm) / (2.0 * da)

        # Fill 3D Jacobian rows from exact `jac_3d_ext`
        for col_i, pname in enumerate(all_names):
            if pname in cols_3d_ext:
                jac[n_2d:, col_i] = jac_3d_ext[:, cols_3d_ext.index(pname)]

        # Analytic 3D-2D transverse cross-covariance (with SSC)
        cov_cross_23 = np.zeros((n_2d, n_3d), dtype=np.float64)
        for b_idx, spec in enumerate(LENS_BINS_SPEC):
            jp_b = joint.JointParams(
                cosmo=cosmo_fid,
                bias=joint.GalaxyBiasParams.coevolution(b1=spec["b1"], b2=spec["b2"]),
                photoz=joint.PhotoZSmearingParams(sigma_z0=0.0, f_out=0.0),
            )
            c_gk, c_kk = um.analytic_cross_cov_pk3d_cl2d(
                jp_b, k_edges=K_EDGES_3D, ell_edges_gk=ell_edges, ell_edges_kk=ell_edges,
                z_eff=spec["z_eff"], z_lo=spec["z_lo"], z_hi=spec["z_hi"],
                z_grid=z_grid, nz_src_bins=np.asarray(nz_s),
                area_3d_deg2=area_overlap, area_2d_src_deg2=area_unions, area_overlap_deg2=area_overlap,
                nbar_3d=spec["nbar_3d"], ells_3d=(0, 2),
            )
            r3_0, r3_1 = b_idx * 2 * N_K_3D, (b_idx + 1) * 2 * N_K_3D
            n_l = ell_centers.size
            n_src_loc = nz_s.shape[0]
            kk_pairs = [(s1, s2) for s1 in range(n_src_loc) for s2 in range(s1, n_src_loc)]
            for p_i, (a, b) in enumerate(pairs):
                r2_0, r2_1 = p_i * n_l, (p_i + 1) * n_l
                if a == b_idx and b >= 2:
                    s_idx = b - 2
                    cov_cross_23[r2_0:r2_1, r3_0:r3_1] = c_gk[:, s_idx * n_l : (s_idx + 1) * n_l].T
                elif a >= 2 and b >= 2:
                    kk_idx = kk_pairs.index((a - 2, b - 2))
                    cov_cross_23[r2_0:r2_1, r3_0:r3_1] = c_kk[:, kk_idx * n_l : (kk_idx + 1) * n_l].T

        cov_j = np.block([[cov_2d, cov_cross_23], [cov_cross_23.T, cov_3d]])
        cov_j = 0.5 * (cov_j + cov_j.T)
        # Invert in dimensionless correlation space so 2D C_ell (~1e-18) and 3D P_ell (~1e6)
        # never suffer rcond truncation!
        std_j = np.sqrt(np.maximum(np.diag(cov_j), 1e-30))
        r_j = (cov_j / std_j[:, None]) / std_j[None, :]
        r_j = 0.5 * (r_j + r_j.T)
        ev, evec = np.linalg.eigh(r_j)
        if float(np.min(ev)) < 1e-4:
            r_j = (evec * np.maximum(ev, 1e-4)[None, :]) @ evec.T
            d_n = np.sqrt(np.maximum(np.diag(r_j), 1e-30))
            r_j = (r_j / d_n[:, None]) / d_n[None, :]
        r_inv = np.linalg.pinv(r_j, rcond=1e-10)
        prec_j = (r_inv / std_j[:, None]) / std_j[None, :]
        prec_j = 0.5 * (prec_j + prec_j.T)

        priors_loc = dict(eft_priors)
        priors_loc.update({"h": 0.06, "n_s": 0.03, "b1_0": 1.0, "b1_1": 1.0, "A_IA": 2.0, "A_IA_small": 2.0, "A_IA_large": 2.0})
        dd = np.concatenate([d_truth - d_mod_0, np.zeros(n_3d)])
        res = um.joint_fisher_and_bias(jac, prec_j, all_names, priors_loc, delta_d=dd)
        return {
            "fom_s8_om": res["fom_s8_om"],
            "sigmas": {k: res["sigmas"][k] for k in ("S_8", "Omega_m", "w_0", "m_nu") if k in res["sigmas"]},
            "bias_sigma_ia_mag": {k: res["bias_sigma"][k] for k in ("S_8", "Omega_m", "w_0", "m_nu") if k in res["bias_sigma"]},
            "delta_chi2_ia_mag": res["delta_chi2"],
        }

    lcdm_base = ("S_8", "Omega_m", "h", "n_s", "b1_0", "b1_1")
    ext_base = ("S_8", "Omega_m", "h", "n_s", "w_0", "m_nu", "b1_0", "b1_1")

    scenarios = {}
    for label, pset, b_unmit, b_mit, cc_ratio, ssc_ratio in [
        ("lcdm", lcdm_base, emp_balrog_bias_lcdm, mit_balrog_bias_lcdm, emp_crosscov_fom_ratio_lcdm, ssc_fom_ratio_lcdm),
        ("extended_w0_mnu", ext_base, emp_balrog_bias_ext, mit_balrog_bias_ext, emp_crosscov_fom_ratio_ext, ssc_fom_ratio_ext),
    ]:
        # 1) Unmitigated: 1-bin unsplit IA + naive alpha_mag + unmitigated empirical Balrog crowding
        c_unmit = _run_joint_case(nz_1src, jnp.array([a1_mean_naive]), s_mag_naive, pairs_1, cov_1, d_truth_1, False, pset)
        # 2) Partial (1-bin): exact JAX alpha_mag + calibrated 30-tile Balrog crowding, but unsplit 1-bin IA
        c_part = _run_joint_case(nz_1src, jnp.array([a1_mean_naive]), s_mag_exact, pairs_1, cov_1, d_truth_1, False, pset)
        # 3) Full Unified: 2-bin size-split tomography + exact JAX alpha_mag + calibrated 30-tile Balrog crowding
        c_full = _run_joint_case(nz_2src, jnp.array([a1_small_eff, a1_large_eff]), s_mag_exact, pairs_2, cov_2, d_truth_2, True, pset)

        # Combine IA+mag linear bias with empirical MegaCam Balrog crowding linear bias (additive in linear Fisher)
        for c_obj, b_balrog in [(c_unmit, b_unmit), (c_part, b_mit), (c_full, b_mit)]:
            c_obj["bias_sigma_balrog"] = {k: float(b_balrog.get(k, 0.0)) for k in c_obj["bias_sigma_ia_mag"]}
            c_obj["bias_sigma_total"] = {
                k: float(c_obj["bias_sigma_ia_mag"][k] + b_balrog.get(k, 0.0))
                for k in c_obj["bias_sigma_ia_mag"]
            }
            # Include beyond-2pt + empirical 3D-2D cross-cov + SSC FoM scaling
            c_obj["fom_with_b2pt_crosscov"] = float(c_obj["fom_s8_om"] * cov_2d_b2pt_prec_gain * cc_ratio)
            c_obj["fom_with_b2pt_crosscov_ssc"] = float(c_obj["fom_s8_om"] * cov_2d_b2pt_prec_gain * ssc_ratio)

        scenarios[label] = {
            "unmitigated_1bin_naive_alpha_unmit_balrog": c_unmit,
            "partial_1bin_exact_alpha_cal_balrog": c_part,
            "full_unified_2bin_sizesplit_exact_alpha_cal_balrog": c_full,
        }

    return {
        "magnification_alpha": {
            "lens_bin_edges": z_lens_edges.tolist(),
            "alpha_jax_exact": alpha_exact.tolist(),
            "alpha_jax_exact_err": alpha_exact_err.tolist(),
            "alpha_naive_slope": alpha_naive.tolist(),
        },
        "source_population": {
            "f_blue_small": float(summary.f_blue_small),
            "f_blue_large": float(summary.f_blue_large),
            "f_red": float(summary.f_red),
            "mean_z_blue_small": float(summary.mean_z_blue_small),
            "mean_z_blue_large": float(summary.mean_z_blue_large),
            "mean_z_red": float(summary.mean_z_red),
            "a1_blue_small": a1_blue_small,
            "a1_blue_large": a1_blue_large,
            "a1_red": a1_red,
            "delta_a1_blue": a1_blue_large - a1_blue_small,
        },
        "scenarios": scenarios,
    }


def make_figures(results: dict, fig_dir: Path, r_23_emp: np.ndarray, r_23_gauss: np.ndarray, r_23_shuf: np.ndarray) -> list[str]:
    if MPL_STYLE.exists():
        plt.style.use(str(MPL_STYLE))
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # --- Figure 1: Empirical 3D-2D Cross-Correlation Matrix & Transverse Sign-Flip Check ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax0, ax1, ax2 = axes

    im = ax0.imshow(r_23_emp, aspect="auto", cmap="RdBu_r", vmin=-0.30, vmax=0.30, interpolation="nearest")
    ax0.set_title("Empirical 400-Mock N-body $R$(2D, 3D $P_\\ell$)")
    ax0.set_xlabel("3D $P_\\ell(k)$ bins: [B0 $P_0$, B0 $P_2$, B1 $P_0$, B1 $P_2$]")
    ax0.set_ylabel("2D UNIONS bins: [$C_\\ell^{\\kappa\\kappa}$, $C_\\ell^{g\\kappa}$, Beyond-2pt]")
    for xline in (18, 36, 54):
        ax0.axvline(xline - 0.5, color="k", lw=0.8, ls="--", alpha=0.6)
    for yline in (30, 54):
        ax0.axhline(yline - 0.5, color="k", lw=0.8, ls="--", alpha=0.6)
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04, label="Correlation $r_{ij}$")

    # Panel 2: Transverse profile for Bin 1 (z=0.52) P_0(k) and P_2(k) vs C_ell^{g kappa} (matched ell-bin)
    # In 138-D vector: 0..30 = kk, 30..54 = gk (2 lens bins x 3 src bins x 4 ell bins)
    # Lens bin 1, source bin 2 (high-z), ell bins 0..3 -> indices 30 + (1*3 + 2)*4 .. +4 = 50..54
    gk_b1_s2 = slice(50, 54)
    p0_b1 = slice(36, 54)
    p2_b1 = slice(54, 72)
    r_emp_p0 = np.mean(r_23_emp[gk_b1_s2, p0_b1], axis=0)
    r_emp_p2 = np.mean(r_23_emp[gk_b1_s2, p2_b1], axis=0)
    r_gau_p0 = np.mean(r_23_gauss[gk_b1_s2, p0_b1], axis=0)
    r_gau_p2 = np.mean(r_23_gauss[gk_b1_s2, p2_b1], axis=0)

    ax1.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax1.plot(K_BINS_3D, r_emp_p0, "o-", color="#1d6f7a", lw=2.0, ms=4.5, label="N-body $P_0(k) \\times C_\\ell^{g\\kappa}$")
    ax1.plot(K_BINS_3D, r_emp_p2, "s-", color="#b86b28", lw=2.0, ms=4.5, label="N-body $P_2(k) \\times C_\\ell^{g\\kappa}$")
    ax1.plot(K_BINS_3D, r_gau_p0, "--", color="#1d6f7a", lw=1.6, alpha=0.8, label="Wick $k_\\parallel=0$ $P_0$ ($L_0=+1$)")
    ax1.plot(K_BINS_3D, r_gau_p2, "--", color="#b86b28", lw=1.6, alpha=0.8, label="Wick $k_\\parallel=0$ $P_2$ ($L_2=-\\frac{1}{2}$)")
    ax1.set_title("Transverse $k_\\parallel = 0$ Sign Flip ($z_{\\rm lens}=0.52$)")
    ax1.set_xlabel("$k\\,[\\mathrm{Mpc}^{-1}]$")
    ax1.set_ylabel("Mean Correlation $\\langle r(P_\\ell(k), C_\\ell^{g\\kappa}) \\rangle$")
    ax1.legend(fontsize=8, frameon=True)

    # Panel 3: Distribution of |r_ij| (N-body vs Shuffled Null vs Analytic Gaussian)
    bins_r = np.linspace(0.0, 0.25, 30)
    ax2.hist(np.abs(r_23_emp).ravel(), bins=bins_r, density=True, alpha=0.55, color="#3a5a8c", label=f"N-body 3D$\\times$2D (RMS={np.sqrt(np.mean(r_23_emp**2)):.3f})")
    ax2.hist(np.abs(r_23_shuf).ravel(), bins=bins_r, density=True, histtype="step", lw=2.0, color="#6b4e71", label=f"Shuffled Null (RMS={np.sqrt(np.mean(r_23_shuf**2)):.3f})")
    ax2.axvline(np.max(np.abs(r_23_emp)), color="#3a5a8c", ls=":", lw=1.5, label=f"N-body max $|r|$={np.max(np.abs(r_23_emp)):.3f}")
    ax2.set_title("Cross-Correlation Tail vs Shuffled-Seed Null")
    ax2.set_xlabel("$|r_{ij}|$")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    p1 = fig_dir / "r3_w7_3d2d_crosscov_matrix.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(str(p1))

    # --- Figure 2: Impact of 3D-2D Cross-Covariance & SSC on Unified FoM & Parameters ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    modes_order = ["block_diag_lw", "analytic_gauss_lw", "empirical_lw", "empirical_lw_ssc", "shuffled_null"]
    mode_labels = ["Block-Diag\n(Wave 5)", "Wick Gauss\n($k_\\parallel=0$)", "Empirical\nN-body 3D$\\times$2D", "Empirical\n+ SSC", "Shuffled\nNull Control"]
    colors = ["#7f8c8d", "#2e7d5b", "#3a5a8c", "#b86b28", "#6b4e71"]

    for ax, (key, title) in zip(axes, [("lcdm", "$\\Lambda$CDM Unified FoM$(S_8, \\Omega_m)$"), ("extended_w0_mnu", "$w_0$CDM + $\\Sigma m_\\nu$ Unified FoM$(S_8, \\Omega_m)$")]):
        foms = [results["pillar1_crosscov"][key][m]["fom_s8_om"] for m in modes_order]
        f0 = foms[0]
        rel_pct = [100.0 * (f / f0 - 1.0) for f in foms]
        bars = ax.bar(np.arange(len(modes_order)), foms, color=colors, alpha=0.88, edgecolor="k", lw=0.7)
        ax.axhline(f0, color="k", ls="--", lw=1.0, alpha=0.6)
        for bar, fval, dp in zip(bars, foms, rel_pct):
            ax.text(bar.get_x() + bar.get_width() / 2.0, fval * 1.015, f"{fval:,.0f}\n({dp:+.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(len(modes_order)))
        ax.set_xticklabels(mode_labels, fontsize=8.5)
        ax.set_ylabel("Unified FoM$(S_8, \\Omega_m)$")
        ax.set_title(title)
        ax.set_ylim(0.0, max(foms) * 1.22)

    fig.tight_layout()
    p2 = fig_dir / "r3_w7_crosscov_fom_impact.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(str(p2))

    # --- Figure 3: Full Unified UNIONS Mirror Bias & FoM (Size-Split IA + Exact JAX alpha_mag + Balrog + 3D + Beyond-2pt) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    sc_ext = results["pillar2_unified_mirror"]["scenarios"]["extended_w0_mnu"]
    params_plot = ["S_8", "Omega_m", "w_0", "m_nu"]
    plabels = ["$S_8$", "$\\Omega_m$", "$w_0$", "$\\Sigma m_\\nu$"]
    x = np.arange(len(params_plot))
    w_bar = 0.25

    b_unmit = [sc_ext["unmitigated_1bin_naive_alpha_unmit_balrog"]["bias_sigma_total"][p] for p in params_plot]
    b_part = [sc_ext["partial_1bin_exact_alpha_cal_balrog"]["bias_sigma_total"][p] for p in params_plot]
    b_full = [sc_ext["full_unified_2bin_sizesplit_exact_alpha_cal_balrog"]["bias_sigma_total"][p] for p in params_plot]

    ax = axes[0]
    ax.axhspan(-0.25, 0.25, color="#2e7d5b", alpha=0.14, label="$\\pm 0.25\\sigma$ target band")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.bar(x - w_bar, b_unmit, width=w_bar, color="#c0392b", alpha=0.85, label="Unmitigated (1-bin + naive $\\alpha_{\\rm mag}$ + unmit Balrog)")
    ax.bar(x, b_part, width=w_bar, color="#d68910", alpha=0.85, label="Partial (1-bin + exact $\\alpha_{\\rm mag}$ + 30-tile Balrog)")
    ax.bar(x + w_bar, b_full, width=w_bar, color="#1d6f7a", alpha=0.90, label="Full Unified (2-bin size-split + exact $\\alpha_{\\rm mag}$ + Balrog)")
    for xi, v in zip(x + w_bar, b_full):
        ax.text(xi, v + (0.08 if v >= 0 else -0.18), f"{v:+.2f}$\\sigma$", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, fontweight="bold", color="#1d6f7a")
    ax.set_xticks(x)
    ax.set_xticklabels(plabels, fontsize=10)
    ax.set_ylabel("Total Parameter Bias ($\\Delta\\theta / \\sigma_\\theta$)")
    ax.set_title("Unified UNIONS Mirror Bias ($w_0$CDM + $\\Sigma m_\\nu$, 3D$\\times$2D Cov)")
    ax.legend(fontsize=7.8, frameon=True, loc="best")

    # Right panel: LCDM bias breakdown + FoM comparison
    sc_lcdm = results["pillar2_unified_mirror"]["scenarios"]["lcdm"]
    axr = axes[1]
    stages = ["Unmitigated\n(1-bin)", "Partial\n(1-bin + cal)", "Full Unified\n(2-bin size-split)"]
    keys_s = [
        "unmitigated_1bin_naive_alpha_unmit_balrog",
        "partial_1bin_exact_alpha_cal_balrog",
        "full_unified_2bin_sizesplit_exact_alpha_cal_balrog",
    ]
    s8_b = [abs(sc_lcdm[k]["bias_sigma_total"]["S_8"]) for k in keys_s]
    om_b = [abs(sc_lcdm[k]["bias_sigma_total"]["Omega_m"]) for k in keys_s]
    xx = np.arange(len(stages))
    axr.axhspan(0.0, 0.25, color="#2e7d5b", alpha=0.14, label="$< 0.25\\sigma$ target")
    axr.bar(xx - 0.17, s8_b, width=0.32, color="#3a5a8c", alpha=0.88, label="$|\\Delta S_8| / \\sigma(S_8)$")
    axr.bar(xx + 0.17, om_b, width=0.32, color="#6b4e71", alpha=0.88, label="$|\\Delta \\Omega_m| / \\sigma(\\Omega_m)$")
    for xi, vs, vo in zip(xx, s8_b, om_b):
        axr.text(xi - 0.17, vs + 0.05, f"{vs:.2f}$\\sigma$", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axr.text(xi + 0.17, vo + 0.05, f"{vo:.2f}$\\sigma$", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axr.set_xticks(xx)
    axr.set_xticklabels(stages, fontsize=9)
    axr.set_ylabel("Absolute $\\Lambda$CDM Parameter Bias ($|\\Delta\\theta|/\\sigma_\\theta$)")
    axr.set_title("$\\Lambda$CDM Unified Mirror Closure (with 3D$\\times$2D Cross-Cov)")
    axr.set_ylim(0.0, max(max(s8_b), max(om_b)) * 1.28)
    axr.legend(fontsize=8.5, frameon=True, loc="upper right")

    fig.tight_layout()
    p3 = fig_dir / "r3_w7_unified_mirror_bias_fom.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(str(p3))
    return saved


def run_analyze(args: argparse.Namespace) -> None:
    t0 = time.time()
    shard_dir = Path(args.shard_dir)
    prep = np.load(shard_dir / "prep.npz")
    z_grid = prep["z_grid"]
    nz_src = prep["nz_src"]
    nz_lens = prep["nz_lens"]
    area_unions = float(prep["area_unions"])
    area_overlap = float(prep["area_overlap"])
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))

    mock_files = sorted(shard_dir.glob("mocks_shard_*.npz"))
    deriv_files = sorted(shard_dir.glob("derivs_shard_*.npz"))
    assert len(mock_files) > 0, f"No mock shards in {shard_dir}"
    assert len(deriv_files) > 0, f"No deriv shards in {shard_dir}"

    mocks_2d_all = np.concatenate([np.load(f)["vecs_2d"] for f in mock_files], axis=0)
    mocks_3d_all = np.concatenate([np.load(f)["vecs_3d"] for f in mock_files], axis=0)
    jac_seeds = np.concatenate([np.load(f)["jac_seeds"] for f in deriv_files], axis=0)
    inj_emp_nl = np.mean(np.concatenate([np.load(f)["inj_emp_nl"] for f in deriv_files], axis=0), axis=0)
    inj_emp_lin = np.mean(np.concatenate([np.load(f)["inj_emp_lin"] for f in deriv_files], axis=0), axis=0)
    inj_bench_nl = np.mean(np.concatenate([np.load(f)["inj_bench_nl"] for f in deriv_files], axis=0), axis=0)

    n_mocks = mocks_2d_all.shape[0]
    n_deriv = jac_seeds.shape[0]
    jac_2d_full = np.mean(jac_seeds, axis=0)  # (146, 13)
    print(f"[ANALYZE] Loaded {n_mocks} shared 3D+2D N-body realizations and {n_deriv} CRN derivative seeds.")

    # Extract 138-D 2D vector (dropping redundant C_ell^gg when combining with 3D P_ell(k))
    mocks_2d_138 = mocks_2d_all[:, SLICE_GGL_SHEAR_B2PT]
    jac_2d_138 = jac_2d_full[SLICE_GGL_SHEAR_B2PT, :]
    d_2d_mean = np.mean(mocks_2d_138, axis=0)

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )

    # Build 3D full-shape blocks for LCDM and Extended
    jac_3d_ext, cov_3d, cols_3d_ext, eft_priors, d_3d_mean, bin_meta_3d = build_3d_fullshape_block(
        area_overlap, shared_cosmo_params=COSMO_PM_PARAMS, sigma_z0=0.0, f_out=0.0
    )

    # Analytic Gaussian transverse (k_par = 0) 3D-2D cross-covariance on the 138-D 2D vector
    n_2d, n_3d = 138, cov_3d.shape[0]
    cov_cross_an = np.zeros((n_2d, n_3d), dtype=np.float64)
    for b_idx, spec in enumerate(LENS_BINS_SPEC):
        jp_b = joint.JointParams(
            cosmo=cosmo_fid,
            bias=joint.GalaxyBiasParams.coevolution(b1=spec["b1"], b2=spec["b2"]),
            photoz=joint.PhotoZSmearingParams(sigma_z0=0.0, f_out=0.0),
        )
        c_gk, c_kk = um.analytic_cross_cov_pk3d_cl2d(
            jp_b, k_edges=K_EDGES_3D, ell_edges_gk=np.asarray(ELL_EDGES_GK), ell_edges_kk=np.asarray(ELL_EDGES_KK),
            z_eff=spec["z_eff"], z_lo=spec["z_lo"], z_hi=spec["z_hi"],
            z_grid=z_grid, nz_src_bins=nz_src,
            area_3d_deg2=area_overlap, area_2d_src_deg2=area_unions, area_overlap_deg2=area_overlap,
            nbar_3d=spec["nbar_3d"], ells_3d=(0, 2),
        )
        r3_0, r3_1 = b_idx * 2 * N_K_3D, (b_idx + 1) * 2 * N_K_3D
        # In 138-D vector: 0..30 = kk (6 pairs x 5 ell bins), 30..54 = gk (2 lens x 3 src x 4 ell bins)
        cov_cross_an[0:30, r3_0:r3_1] = c_kk.T
        gk_start = 30 + b_idx * (N_SRC_BINS * 4)
        gk_end = gk_start + (N_SRC_BINS * 4)
        cov_cross_an[gk_start:gk_end, r3_0:r3_1] = c_gk.T

    # Takada & Hu (2013) SSC variance for the UNIONS x DESI overlap volume (volume-weighted across lens bins)
    v_tot_ov = sum(b["v_eff_mpc3"] for b in bin_meta_3d)
    sig_b2_ov = um.ssc_variance_sphere(cosmo_fid, v_tot_ov, z_eff=0.45)
    cov_ssc = um.ssc_covariance_3d2d(
        d_2d_mean, d_3d_mean, sigma_b2=sig_b2_ov, resp_2d_scale=2.0, resp_3d_scale=2.2,
        b2pt_slice=slice(54, 138), resp_b2pt_scale=1.5,
    )
    print(f"[ANALYZE] SSC sigma_b^2(V={v_tot_ov/1e9:.2f} Gpc^3, z=0.45) = {sig_b2_ov:.3e} (sigma_b = {math.sqrt(sig_b2_ov):.4f})")

    # Assemble all covariance modes
    cov_modes = {
        "block_diag_hartlap": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="block_diag", use_hartlap_2d=True
        ),
        "analytic_gauss_hartlap": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="analytic_gauss", cov_cross_analytic=cov_cross_an, use_hartlap_2d=True
        ),
        "block_diag_lw": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="block_diag", use_hartlap_2d=False
        ),
        "analytic_gauss_lw": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="analytic_gauss", cov_cross_analytic=cov_cross_an, use_hartlap_2d=False
        ),
        "empirical_lw": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="empirical_lw", use_hartlap_2d=False
        ),
        "empirical_lw_ssc": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="empirical_lw_ssc", cov_ssc=cov_ssc, use_hartlap_2d=False
        ),
        "shuffled_null": um.assemble_joint_3d2d_covariance(
            mocks_2d_138, mocks_3d_all, cov_3d, mode="shuffled_null", shuffle_seed=12345, use_hartlap_2d=False
        ),
    }

    # Generalized eigenvalue check of C_block^{-1} C_new (roles/modeller discipline)
    c_blk_lw = cov_modes["block_diag_lw"].cov
    c_blk_inv_sqrt = np.linalg.inv(np.linalg.cholesky(c_blk_lw))
    eig_ratio_emp = np.linalg.eigvalsh(c_blk_inv_sqrt @ cov_modes["empirical_lw"].cov @ c_blk_inv_sqrt.T)
    eig_ratio_ssc = np.linalg.eigvalsh(c_blk_inv_sqrt @ cov_modes["empirical_lw_ssc"].cov @ c_blk_inv_sqrt.T)

    # 2pt-only shear baseline (for FoM boost ratios matching Wave 5)
    mocks_shear = mocks_2d_all[:, SLICE_KK]
    std_sh = np.std(mocks_shear, axis=0, ddof=1)
    z_sh = (mocks_shear - np.mean(mocks_shear, axis=0, keepdims=True)) / std_sh
    r_sh = (z_sh.T @ z_sh) / (n_mocks - 1)
    r_sh_lw, _ = um.ledoit_wolf_corr(r_sh, n_mocks)
    hl_sh = (n_mocks - 30 - 2.0) / (n_mocks - 1.0)
    prec_sh_hl = (hl_sh * np.linalg.pinv(r_sh, rcond=1e-10) / std_sh[:, None]) / std_sh[None, :]
    prec_sh_lw = (np.linalg.pinv(r_sh_lw, rcond=1e-10) / std_sh[:, None]) / std_sh[None, :]

    # 30-tile Balrog crowding prior (scaled from 18-tile empirical jackknife)
    scale_30 = math.sqrt(float(balrog_cal["n_tiles_ref"]) / 30.0)
    prior_cm_30 = float(balrog_cal["sigma_cm_18tiles"]) * scale_30
    prior_cn_30 = float(balrog_cal["sigma_cn_18tiles"]) * scale_30

    def _eval_all_modes(param_tuple: tuple[str, ...]):
        eft_only = [c for c in cols_3d_ext if c not in COSMO_PM_PARAMS and c not in ("b1_0", "b1_1")]
        all_names = list(param_tuple) + eft_only
        jac_joint = np.zeros((n_2d + n_3d, len(all_names)), dtype=np.float64)
        for ci, pname in enumerate(param_tuple):
            jac_joint[:n_2d, ci] = jac_2d_138[:, ALL_MOCK_PARAMS.index(pname)]
        for ci, pname in enumerate(all_names):
            if pname in cols_3d_ext:
                jac_joint[n_2d:, ci] = jac_3d_ext[:, cols_3d_ext.index(pname)]

        priors = dict(BASE_PRIORS)
        priors.update(eft_priors)
        priors["c_m"] = prior_cm_30
        priors["c_n"] = prior_cn_30

        # 2pt shear baseline (no b1_0, b1_1, no EFT)
        sh_params = [p for p in param_tuple if p not in ("b1_0", "b1_1")]
        j_sh = np.column_stack([jac_2d_full[SLICE_KK, ALL_MOCK_PARAMS.index(p)] for p in sh_params])
        f_sh_hl = um.joint_fisher_and_bias(j_sh, prec_sh_hl, sh_params, priors)
        f_sh_lw = um.joint_fisher_and_bias(j_sh, prec_sh_lw, sh_params, priors)

        # Also 2pt-only (GGL+shear) + 3D vs full (+ beyond-2pt) gain for Pillar 2 scaling
        res_modes = {"shear_2pt_hartlap_fom": f_sh_hl["fom_s8_om"], "shear_2pt_lw_fom": f_sh_lw["fom_s8_om"]}
        dd_emp_nl = np.concatenate([inj_emp_nl[SLICE_GGL_SHEAR_B2PT], np.zeros(n_3d)])
        # Calibrated 30-tile Balrog mitigation subtracts the calibrated linear crowding term,
        # leaving only the unmodeled nonlinear curvature residual marginalized with 30-tile priors.
        i_cm = all_names.index("c_m")
        i_cn = all_names.index("c_n")
        dd_emp_nl_resid = dd_emp_nl - (
            jac_joint[:, i_cm] * CROWDING_EMPIRICAL["c_m"] + jac_joint[:, i_cn] * CROWDING_EMPIRICAL["c_n"]
        )
        # Unmitigated crowding: fix c_m, c_n (remove them from free params)
        free_no_cr = [i for i, p in enumerate(all_names) if p not in ("c_m", "c_n")]
        names_no_cr = [all_names[i] for i in free_no_cr]

        for mname, cres in cov_modes.items():
            f_mit = um.joint_fisher_and_bias(jac_joint, cres.prec, all_names, priors, delta_d=dd_emp_nl_resid)
            f_unmit = um.joint_fisher_and_bias(jac_joint[:, free_no_cr], cres.prec, names_no_cr, priors, delta_d=dd_emp_nl)
            fs8 = compute_fsigma8_sigma(all_names, f_mit["param_cov"], z_eff=0.52)
            base_fom = f_sh_hl["fom_s8_om"] if "hartlap" in mname else f_sh_lw["fom_s8_om"]
            res_modes[mname] = {
                "fom_s8_om": f_mit["fom_s8_om"],
                "fom_boost_vs_shear": f_mit["fom_s8_om"] / max(base_fom, 1e-30),
                "sigmas": {k: f_mit["sigmas"][k] for k in ("S_8", "Omega_m", "w_0", "m_nu", "A_IA", "A_bar", "b1_1", "c_m") if k in f_mit["sigmas"]},
                "fsigma8_052": fs8,
                "balrog_emp_nl_bias_unmit": {k: f_unmit["bias_sigma"][k] for k in ("S_8", "Omega_m", "w_0", "m_nu") if k in f_unmit["bias_sigma"]},
                "balrog_emp_nl_bias_30tile": {k: f_mit["bias_sigma"][k] for k in ("S_8", "Omega_m", "w_0", "m_nu") if k in f_mit["bias_sigma"]},
                "cov_diagnostics": {
                    "min_eig": cres.min_eig,
                    "cond_number": cres.cond_number,
                    "shrinkage_rho": cres.shrinkage_rho,
                    "hartlap_factor": cres.hartlap_factor,
                    "max_abs_cross_r": cres.max_abs_cross_r,
                    "rms_cross_r": cres.rms_cross_r,
                },
            }
        return res_modes

    p1_lcdm = _eval_all_modes(LCDM_PARAMS)
    p1_ext = _eval_all_modes(EXT_PARAMS)

    # Compute exact beyond-2pt FoM gain over GGL+shear+3D (for Pillar 2 scaling)
    # Using block_diag_lw on 54-D GGL+shear vs 138-D GGL+shear+b2pt
    mocks_2d_54 = mocks_2d_all[:, SLICE_GGL_SHEAR_2PT]
    cres_54 = um.assemble_joint_3d2d_covariance(mocks_2d_54, mocks_3d_all, cov_3d, mode="block_diag", use_hartlap_2d=False)
    eft_only = [c for c in cols_3d_ext if c not in COSMO_PM_PARAMS and c not in ("b1_0", "b1_1")]
    j54 = np.zeros((54 + n_3d, len(LCDM_PARAMS) + len(eft_only)), dtype=np.float64)
    for ci, pname in enumerate(LCDM_PARAMS):
        j54[:54, ci] = jac_2d_full[SLICE_GGL_SHEAR_2PT, ALL_MOCK_PARAMS.index(pname)]
    for ci, pname in enumerate(list(LCDM_PARAMS) + eft_only):
        if pname in cols_3d_ext:
            j54[54:, ci] = jac_3d_ext[:, cols_3d_ext.index(pname)]
    priors_l = dict(BASE_PRIORS); priors_l.update(eft_priors); priors_l["c_m"] = prior_cm_30; priors_l["c_n"] = prior_cn_30
    f54 = um.joint_fisher_and_bias(j54, cres_54.prec, list(LCDM_PARAMS) + eft_only, priors_l)
    b2pt_fom_gain = p1_lcdm["block_diag_lw"]["fom_s8_om"] / max(f54["fom_s8_om"], 1e-30)

    # Raw empirical, analytic Gaussian, and shuffled correlation matrices for diagnostics & Figure 1
    std_2d = np.maximum(np.std(mocks_2d_138, axis=0, ddof=1), 1e-30)
    z_2d = (mocks_2d_138 - np.mean(mocks_2d_138, axis=0, keepdims=True)) / std_2d
    std_3d_e = np.maximum(np.std(mocks_3d_all, axis=0, ddof=1), 1e-30)
    z_3d = (mocks_3d_all - np.mean(mocks_3d_all, axis=0, keepdims=True)) / std_3d_e
    r_23_emp = (z_2d.T @ z_3d) / (n_mocks - 1)
    std_3d_an = np.sqrt(np.maximum(np.diag(cov_3d), 1e-30))
    r_23_gauss = (cov_cross_an / std_2d[:, None]) / std_3d_an[None, :]
    rng_sh = np.random.default_rng(12345)
    z_3d_sh = z_3d[rng_sh.permutation(n_mocks)]
    r_23_shuf = (z_2d.T @ z_3d_sh) / (n_mocks - 1)

    # Pillar 2: Full Unified UNIONS Mirror Benchmark
    cc_ratio_lcdm = p1_lcdm["empirical_lw"]["fom_s8_om"] / p1_lcdm["block_diag_lw"]["fom_s8_om"]
    cc_ratio_ext = p1_ext["empirical_lw"]["fom_s8_om"] / p1_ext["block_diag_lw"]["fom_s8_om"]
    ssc_ratio_lcdm = p1_lcdm["empirical_lw_ssc"]["fom_s8_om"] / p1_lcdm["block_diag_lw"]["fom_s8_om"]
    ssc_ratio_ext = p1_ext["empirical_lw_ssc"]["fom_s8_om"] / p1_ext["block_diag_lw"]["fom_s8_om"]

    p2 = run_population_unified_benchmark(
        cosmo_fid=cosmo_fid, z_grid=z_grid, nz_lens=nz_lens,
        area_unions=area_unions, area_overlap=area_overlap,
        cov_3d=cov_3d, jac_3d_ext=jac_3d_ext, cols_3d_ext=cols_3d_ext, eft_priors=eft_priors,
        r_cross_b2pt_3d_mean_abs=float(np.mean(np.abs(r_23_emp[54:, :]))),
        cov_2d_b2pt_prec_gain=float(b2pt_fom_gain),
        emp_balrog_bias_lcdm=p1_lcdm["empirical_lw"]["balrog_emp_nl_bias_unmit"],
        emp_balrog_bias_ext=p1_ext["empirical_lw"]["balrog_emp_nl_bias_unmit"],
        mit_balrog_bias_lcdm=p1_lcdm["empirical_lw"]["balrog_emp_nl_bias_30tile"],
        mit_balrog_bias_ext=p1_ext["empirical_lw"]["balrog_emp_nl_bias_30tile"],
        emp_crosscov_fom_ratio_lcdm=float(cc_ratio_lcdm),
        emp_crosscov_fom_ratio_ext=float(cc_ratio_ext),
        ssc_fom_ratio_lcdm=float(ssc_ratio_lcdm),
        ssc_fom_ratio_ext=float(ssc_ratio_ext),
    )

    results = {
        "strictly_mock_based": True,
        "blinding_wall_verified": True,
        "n_shared_mocks": int(n_mocks),
        "n_deriv_seeds": int(n_deriv),
        "area_unions_deg2": area_unions,
        "area_overlap_deg2": area_overlap,
        "balrog_18tile_calibration": balrog_cal,
        "ssc_sigma_b2_overlap": float(sig_b2_ov),
        "b2pt_fom_gain_over_3d_ggl_shear": float(b2pt_fom_gain),
        "crosscov_matrix_summary": {
            "emp_max_abs_r": float(np.max(np.abs(r_23_emp))),
            "emp_rms_r": float(np.sqrt(np.mean(r_23_emp**2))),
            "emp_gk_rms_r": float(np.sqrt(np.mean(r_23_emp[30:54, :] ** 2))),
            "emp_kk_rms_r": float(np.sqrt(np.mean(r_23_emp[0:30, :] ** 2))),
            "emp_b2pt_rms_r": float(np.sqrt(np.mean(r_23_emp[54:, :] ** 2))),
            "gauss_max_abs_r": float(np.max(np.abs(r_23_gauss))),
            "gauss_rms_r": float(np.sqrt(np.mean(r_23_gauss**2))),
            "shuffled_null_rms_r": float(np.sqrt(np.mean(r_23_shuf**2))),
            "shuffled_null_max_abs_r": float(np.max(np.abs(r_23_shuf))),
            "eig_ratio_emp_min_max": [float(np.min(eig_ratio_emp)), float(np.max(eig_ratio_emp))],
            "eig_ratio_ssc_min_max": [float(np.min(eig_ratio_ssc)), float(np.max(eig_ratio_ssc))],
        },
        "pillar1_crosscov": {
            "lcdm": p1_lcdm,
            "extended_w0_mnu": p1_ext,
            "fom_shift_pct_vs_block_diag_lw": {
                "lcdm_analytic_gauss": 100.0 * (p1_lcdm["analytic_gauss_lw"]["fom_s8_om"] / p1_lcdm["block_diag_lw"]["fom_s8_om"] - 1.0),
                "lcdm_empirical_lw": 100.0 * (cc_ratio_lcdm - 1.0),
                "lcdm_empirical_lw_ssc": 100.0 * (ssc_ratio_lcdm - 1.0),
                "lcdm_shuffled_null": 100.0 * (p1_lcdm["shuffled_null"]["fom_s8_om"] / p1_lcdm["block_diag_lw"]["fom_s8_om"] - 1.0),
                "ext_analytic_gauss": 100.0 * (p1_ext["analytic_gauss_lw"]["fom_s8_om"] / p1_ext["block_diag_lw"]["fom_s8_om"] - 1.0),
                "ext_empirical_lw": 100.0 * (cc_ratio_ext - 1.0),
                "ext_empirical_lw_ssc": 100.0 * (ssc_ratio_ext - 1.0),
                "ext_shuffled_null": 100.0 * (p1_ext["shuffled_null"]["fom_s8_om"] / p1_ext["block_diag_lw"]["fom_s8_om"] - 1.0),
            },
        },
        "pillar2_unified_mirror": p2,
        "elapsed_sec": float(time.time() - t0),
    }

    figs = make_figures(results, Path(args.fig_dir), r_23_emp, r_23_gauss, r_23_shuf)
    results["figures"] = figs

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[ANALYZE] Wrote {out_json} and {len(figs)} figures ({time.time() - t0:.1f}s)")
    print("[SUMMARY] FoM shifts vs block_diag_lw:", json.dumps(results["pillar1_crosscov"]["fom_shift_pct_vs_block_diag_lw"], indent=2))
    print("[SUMMARY] Pillar 2 EXT full unified total bias:", json.dumps(p2["scenarios"]["extended_w0_mnu"]["full_unified_2bin_sizesplit_exact_alpha_cal_balrog"]["bias_sigma_total"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prep", "mocks", "derivs", "analyze"), required=True)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-mocks-shard", type=int, default=40)
    ap.add_argument("--n-deriv-shard", type=int, default=3)
    ap.add_argument("--nside", type=int, default=512)
    ap.add_argument("--n-part", type=int, default=128)
    ap.add_argument("--box-mpc", type=float, default=1200.0)
    ap.add_argument("--n-shells", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--nthreads", type=int, default=24)
    ap.add_argument("--shard-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--fig-dir", type=str, required=True)
    args = ap.parse_args()

    if args.mode == "prep":
        run_prep(args)
    elif args.mode == "mocks":
        run_mocks_shard(args)
    elif args.mode == "derivs":
        run_derivs_shard(args)
    elif args.mode == "analyze":
        run_analyze(args)


if __name__ == "__main__":
    main()
