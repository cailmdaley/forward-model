#!/usr/bin/env python3
"""River 3 Wave 5: Unified UNIONS 3x2pt + DESI/LSx 3D Full-Shape P_ell(k) + Tomographic nbody Beyond-2pt.

HARD BLINDING WALL:
  Strictly mock/simulation-based for ALL cosmology, 3x2pt, 3D full-shape P_ell(k),
  and beyond-2pt summary statistics. NEVER reads, computes, or plots unblinded
  real-data galaxy shear (`we1`, `we2`, `e1`, `e2`) or real-data cosmological
  spectra/peaks/PDFs/wavelets.
  Loads ONLY:
    - UNIONS v2.0.0 footprint mask & per-pixel shape-noise variance via
      `HealpixSkyConditions.from_unions_maps_npz` (asserted free of galaxy shear).
    - Empirical 18-tile real MegaCam Balrog injection calibration from Wave 2
      (`r3_w2_real_megacam_balrog_18tiles.parquet` and `balrog_transfer_and_genshear.json`).

Closes all three Wave 4 caveats:
  1. High-z PM lightcone coverage: 16 shells out to chi = 5100 Mpc (z = 1.82),
     covering 100% of the UNIONS bin-2 redshift tail (z <= 1.80) vs Wave 4's z = 1.15.
  2. Derivative convergence: n_deriv = 40 CRN realizations (10 shards x 4 seeds),
     with explicit convergence audit across n_deriv = [12, 18, 24, 32, 40].
  3. Empirical Balrog crowding sign & amplitude: evaluates BOTH the Wave 3/4
     benchmark (c_m = -0.015, c_n = +0.080) AND the empirical 18-tile MegaCam
     genshear slope (c_m = +0.0116, c_n = -0.333), exact and nonlinearly misspecified.

Runs the first unified UNIONS 3x2pt + DESI/LSx 3D Full-Shape P_ell(k) +
tomographic nbody beyond-2pt forecast in both LCDM and extended w0CDM + m_nu.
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

from narcissus import beyond2pt, nbody, sht, spectra, theory
from narcissus.fullshape import joint
from narcissus.surveys.unions_sky import HealpixSkyConditions

MAPS_NPZ_PATH = Path("/project/6001537/cmurray/unions_shear_systematics/out/maps_v2.0.0.npz")
BALROG_PARQUET_PATH = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r3_w2_real_megacam_balrog_18tiles.parquet"
)
W2_BALROG_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3/results/balrog_transfer_and_genshear.json"
)
MPL_STYLE = Path(
    "/project/6001537/cmurray/holiday_watershed/narcissus-river3-w5/docs/assets/narcissus.mplstyle"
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
PEAK_BIN_EDGES = (-0.5, 1.0, 2.5, 5.0)  # 3 x 3 x 3 = 27
PDF_BIN_EDGES = (-2.5, -0.5, 0.5, 2.5)  # var+skew (18) + high PDF (9) = 27

# Shared cosmological + astrophysical/systematics parameters differentiated on PM mocks
COSMO_PM_PARAMS = ("S_8", "Omega_m", "h", "n_s", "w_0", "m_nu")
REPROJ_PARAMS = ("A_IA", "eta_IA", "A_bar", "b1_0", "b1_1", "c_m", "c_n")
ALL_MOCK_PARAMS = COSMO_PM_PARAMS + REPROJ_PARAMS

LCDM_PARAMS = ("S_8", "Omega_m", "h", "n_s", "A_IA", "eta_IA", "A_bar", "b1_0", "b1_1", "c_m", "c_n")
EXT_PARAMS = (
    "S_8",
    "Omega_m",
    "h",
    "n_s",
    "w_0",
    "m_nu",
    "A_IA",
    "eta_IA",
    "A_bar",
    "b1_0",
    "b1_1",
    "c_m",
    "c_n",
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
    "b1_0": 1.35,  # BGS / low-z LSx (z ~ 0.30)
    "b1_1": 1.95,  # LRG / mid-z LSx (z ~ 0.52)
    "c_m": 0.0,  # fiducial derivative point (unbiased baseline; both injections evaluated separately)
    "c_n": 0.0,
}

# Benchmark (Wave 3/4) and Empirical 18-tile MegaCam genshear Balrog crowding injections
CROWDING_BENCHMARK = {"c_m": -0.015, "c_n": +0.080}
CROWDING_EMPIRICAL = {"c_m": +0.0116, "c_n": -0.333}

DERIV_STEPS = {
    "S_8": 0.025,
    "Omega_m": 0.025,
    "h": 0.025,
    "n_s": 0.025,
    "w_0": 0.10,
    "m_nu": 0.04,  # central FD around 0.06 eV -> [0.02, 0.10] eV
    "A_IA": 0.25,
    "eta_IA": 0.50,
    "A_bar": 0.20,
    "b1_0": 0.10,
    "b1_1": 0.10,
    "c_m": 0.0075,
    "c_n": 0.025,
}

# Proper, cited Gaussian priors for LCDM and extended w0CDM + m_nu forecasts
BASE_PRIORS = {
    "h": 0.06,  # broad non-Planck prior (DES/UNIONS-style H0 prior [0.55, 0.91] -> sigma ~ 0.06)
    "n_s": 0.03,  # broad non-Planck spectral index prior
    "A_IA": 1.0,
    "eta_IA": 2.0,
    "A_bar": 0.5,
    "b1_0": 1.0,
    "b1_1": 1.0,
}

# Lens sample specifications for UNIONS x DESI (3,500 deg^2) and UNIONS x LSx (5,402 deg^2)
LENS_BINS_SPEC = [
    {"name": "lowz_bgs_lsx", "z_lo": 0.20, "z_hi": 0.40, "z_eff": 0.30, "b1": 1.35, "b2": -0.30, "nbar_3d": 5.0e-4},
    {"name": "midz_lrg_lsx", "z_lo": 0.40, "z_hi": 0.65, "z_eff": 0.52, "b1": 1.95, "b2": -0.45, "nbar_3d": 2.5e-4},
]
DESI_OVERLAP_FRAC = 0.65  # ~3,511 deg^2 UNIONS x DESI overlap inside 5,402 deg^2 UNIONS mask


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
    """Build 3 UNIONS source n(z) bins (z <= 1.80) and 2 DESI/LSx lens n(z) bins."""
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
        p_in = 0.5 * (
            erf((hi - z) / (math.sqrt(2.0) * sig_z)) - erf((lo - z) / (math.sqrt(2.0) * sig_z))
        )
        nz_b = nz_tot * np.maximum(p_in, 0.0)
        nz_b /= np.trapezoid(nz_b, z)
        src_bins.append(nz_b)
        src_means.append(float(np.trapezoid(z * nz_b, z)))

    # 2 smooth top-hat-like lens redshift bins (z in [0.20, 0.40] and [0.40, 0.65])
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
        "w2_nonlinear_curvature_frac": float(nl_frac),
    }


def degrade_unions_mask_and_noise(
    sky: HealpixSkyConditions, target_nside: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Degrade UNIONS v2.0.0 nside=1024 mask & shape noise and build 65% DESI overlap sub-mask."""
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

    # Contiguous ~65% UNIONS x DESI overlap footprint (selected by RA/Dec percentile inside UNIONS)
    theta_fp, phi_fp = hp.pix2ang(target_nside, fp_lo)
    dec_fp = 90.0 - np.rad2deg(theta_fp)
    dec_cut = float(np.percentile(dec_fp, 100.0 * (1.0 - DESI_OVERLAP_FRAC)))
    mask_lens = np.zeros(npix_lo, dtype=np.float64)
    mask_lens[fp_lo[dec_fp >= dec_cut]] = 1.0
    area_overlap_deg2 = float(np.sum(mask_lens > 0.5) * pix_deg2)
    return mask_lo, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, area_unions_deg2, area_overlap_deg2


def compute_lens_shot_noise_std(
    cosmo: theory.Cosmology, nside: int
) -> np.ndarray:
    """Compute per-pixel Poisson overdensity shot-noise std sigma_g = 1/sqrt(N_pix) per lens bin."""
    pix_sr = float(hp.nside2pixarea(nside, degrees=False))
    stds = []
    for spec in LENS_BINS_SPEC:
        chi_lo = float(theory.comoving_distance(cosmo, jnp.asarray(spec["z_lo"])))
        chi_hi = float(theory.comoving_distance(cosmo, jnp.asarray(spec["z_hi"])))
        v_pix = (pix_sr / 3.0) * (chi_hi**3 - chi_lo**3)  # Mpc^3 per pixel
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
    """Nonlinearly misspecified real-Balrog crowding injection (no inverse crime)."""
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


def measure_full_mock_vector(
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
    """Compute the 146-D unified mock vector: [kk(30), gg(8), gk(24), peaks(27), pdf(27), st(18), cross_b2pt(12)]."""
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


# Index slices into the 146-D vector
SLICE_KK = np.arange(0, 30)
SLICE_GG = np.arange(30, 38)
SLICE_GK = np.arange(38, 62)
SLICE_B2PT = np.arange(62, 146)

PROBE_INDICES = {
    "shear_2pt": SLICE_KK,
    "shear_2pt_b2pt": np.concatenate([SLICE_KK, SLICE_B2PT]),  # 114
    "3x2pt": np.concatenate([SLICE_KK, SLICE_GG, SLICE_GK]),  # 62
    "ggl_shear_2pt": np.concatenate([SLICE_KK, SLICE_GK]),  # 54 (no redundant 2D C_ell^gg when combined with 3D P_ell)
    "3x2pt_b2pt": np.concatenate([SLICE_KK, SLICE_GG, SLICE_GK, SLICE_B2PT]),  # 146
    "ggl_shear_b2pt": np.concatenate([SLICE_KK, SLICE_GK, SLICE_B2PT]),  # 138 (combined with 3D P_ell(k))
}


def ledoit_wolf_corr(r: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    p = r.shape[0]
    tr_r2 = float(np.sum(r**2))
    tr_r_sq = float(np.trace(r) ** 2)
    num = (1.0 - 2.0 / p) * tr_r2 + tr_r_sq
    den = (n + 1.0 - 2.0 / p) * (tr_r2 - tr_r_sq / p)
    rho = float(np.clip(num / max(den, 1e-30), 0.0, 1.0))
    return (1.0 - rho) * r + rho * np.eye(p), rho


def invert_mock_cov(mock_samples: np.ndarray, *, use_shrinkage: bool = False) -> tuple[np.ndarray, float]:
    n_mocks, n_dim = mock_samples.shape
    std = np.maximum(np.std(mock_samples, axis=0, ddof=1), 1e-30)
    z = (mock_samples - np.mean(mock_samples, axis=0, keepdims=True)) / std
    r = (z.T @ z) / (n_mocks - 1)
    if use_shrinkage:
        r_reg, rho = ledoit_wolf_corr(r, n_mocks)
        r_inv = np.linalg.pinv(r_reg, rcond=1e-10)
        return (r_inv / std[:, None]) / std[None, :], float(rho)
    hartlap = max((n_mocks - n_dim - 2.0) / (n_mocks - 1.0), 0.05)
    r_inv = hartlap * np.linalg.pinv(r, rcond=1e-10)
    return (r_inv / std[:, None]) / std[None, :], float(hartlap)


def build_3d_fullshape_fisher(
    area_deg2: float,
    *,
    sigma_z0: float = 0.0,
    f_out: float = 0.0,
    k_min: float = 0.02,
    k_max: float = 0.20,
    n_k: int = 18,
    shared_cosmo_params: tuple[str, ...] = ("S_8", "Omega_m", "h", "n_s", "w_0", "m_nu"),
) -> tuple[list[str], np.ndarray, dict]:
    """Build exact marginalized 3D Full-Shape P_0(k), P_2(k) Fisher matrix via `narcissus.fullshape.joint`.

    Marginalizes per-bin 3D EFT nuisances (b2, c0, c2, sigma_v, p_shot) via Schur
    complement, returning the Fisher matrix on `shared_cosmo_params + ('b1_0', 'b1_1')`.
    """
    k_edges = np.linspace(k_min, k_max, n_k + 1)
    k_bins = 0.5 * (k_edges[:-1] + k_edges[1:])
    dk = k_edges[1] - k_edges[0]
    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"],
        FIDUCIAL_THETA["Omega_m"],
        FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"],
        FIDUCIAL_THETA["w_0"],
        FIDUCIAL_THETA["m_nu"],
    )
    f_sky_sr = float(area_deg2) * (math.pi / 180.0) ** 2
    pz = joint.PhotoZSmearingParams(
        sigma_z0=sigma_z0, f_out=f_out, kernel="lorentzian" if sigma_z0 > 0 else "gaussian"
    )

    shared_names = list(shared_cosmo_params) + ["b1_0", "b1_1"]
    f_shared_total = np.zeros((len(shared_names), len(shared_names)), dtype=np.float64)
    bin_meta = []

    for b_idx, spec in enumerate(LENS_BINS_SPEC):
        chi_lo = float(theory.comoving_distance(cosmo_fid, jnp.asarray(spec["z_lo"])))
        chi_hi = float(theory.comoving_distance(cosmo_fid, jnp.asarray(spec["z_hi"])))
        v_eff = (f_sky_sr / 3.0) * (chi_hi**3 - chi_lo**3)  # Mpc^3
        z_eff = float(spec["z_eff"])
        nbar = float(spec["nbar_3d"])
        b1_fid = float(spec["b1"])
        b2_fid = float(spec["b2"])
        p_shot_ref = 1.0 / nbar

        def _make_jp(th_c: dict, b1_v: float, b2_v: float, c0_v: float, c2_v: float, sv_v: float, ps_v: float):
            c_use = make_cosmo(th_c["S_8"], th_c["Omega_m"], th_c["h"], th_c["n_s"], th_c["w_0"], th_c["m_nu"])
            a_par, a_perp = joint.ap_scaling_factors(c_use, cosmo_fid, z_eff)
            return joint.JointParams(
                cosmo=c_use,
                bias=joint.GalaxyBiasParams.coevolution(
                    b1=b1_v, b2=b2_v, c0=c0_v, c2=c2_v, sigma_v=sv_v, p_shot=ps_v
                ),
                photoz=pz,
                alpha_par=a_par,
                alpha_perp=a_perp,
            )

        jp_fid = _make_jp(FIDUCIAL_THETA, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)
        cov_3d = joint.cov_pk_multipoles_3d(
            jp_fid, k_bins, dk=dk, z_eff=z_eff, nbar_3d=nbar, v_eff=v_eff, ells=(0, 2)
        )
        prec_3d = np.linalg.inv(cov_3d)
        k_j = jnp.asarray(k_bins, dtype=jnp.float64)

        def _eval_vec(th_c, b1_v, b2_v, c0_v, c2_v, sv_v, ps_v):
            jp = _make_jp(th_c, b1_v, b2_v, c0_v, c2_v, sv_v, ps_v)
            pk_d = joint.pk_multipoles_3d(jp, k_j, z_eff, ells=(0, 2))
            return np.concatenate([np.asarray(pk_d[0], dtype=np.float64), np.asarray(pk_d[2], dtype=np.float64)])

        p_fid = _eval_vec(FIDUCIAL_THETA, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)
        snr = float(math.sqrt(max(float(p_fid @ prec_3d @ p_fid), 0.0)))

        # Local parameter vector: shared_cosmo + [b1_this] + [b2, c0, c2, sigma_v, p_shot]
        local_nuis = [("b2", 0.05, 1.0), ("c0", 1.0, 20.0), ("c2", 1.0, 20.0), ("sigma_v", 0.2, 2.0), ("p_shot", 0.05 * p_shot_ref, 0.30 * p_shot_ref)]
        cols = []
        # Cosmo derivatives
        for pname in shared_cosmo_params:
            step = DERIV_STEPS[pname] * 0.4
            th_p = dict(FIDUCIAL_THETA)
            th_m = dict(FIDUCIAL_THETA)
            th_p[pname] += step
            th_m[pname] -= step
            vp = _eval_vec(th_p, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)
            vm = _eval_vec(th_m, b1_fid, b2_fid, 0.0, 0.0, 3.0, 0.0)
            cols.append((vp - vm) / (2.0 * step))
        # b1 derivative
        db1 = 0.02
        vp = _eval_vec(FIDUCIAL_THETA, b1_fid + db1, b2_fid, 0.0, 0.0, 3.0, 0.0)
        vm = _eval_vec(FIDUCIAL_THETA, b1_fid - db1, b2_fid, 0.0, 0.0, 3.0, 0.0)
        cols.append((vp - vm) / (2.0 * db1))
        # 3D-only EFT nuisance derivatives
        for nname, nstep, _ in local_nuis:
            kw_p = {"b2_v": b2_fid, "c0_v": 0.0, "c2_v": 0.0, "sv_v": 3.0, "ps_v": 0.0}
            kw_m = dict(kw_p)
            key_map = {"b2": "b2_v", "c0": "c0_v", "c2": "c2_v", "sigma_v": "sv_v", "p_shot": "ps_v"}
            kw_p[key_map[nname]] += nstep
            kw_m[key_map[nname]] -= nstep
            vp = _eval_vec(FIDUCIAL_THETA, b1_fid, **kw_p)
            vm = _eval_vec(FIDUCIAL_THETA, b1_fid, **kw_m)
            cols.append((vp - vm) / (2.0 * nstep))

        jac_loc = np.column_stack(cols)
        f_loc = jac_loc.T @ prec_3d @ jac_loc
        n_s = len(shared_cosmo_params) + 1
        # Add EFT priors to the 5 nuisance parameters and Schur-complement them out
        for j, (_, _, psig) in enumerate(local_nuis):
            f_loc[n_s + j, n_s + j] += 1.0 / (psig**2)
        f_aa = f_loc[:n_s, :n_s]
        f_ab = f_loc[:n_s, n_s:]
        f_bb = f_loc[n_s:, n_s:]
        f_marg = f_aa - f_ab @ np.linalg.solve(f_bb, f_ab.T)

        # Scatter into f_shared_total
        idx_map = list(range(len(shared_cosmo_params))) + [len(shared_cosmo_params) + b_idx]
        f_shared_total[np.ix_(idx_map, idx_map)] += f_marg
        bin_meta.append({"name": spec["name"], "z_eff": z_eff, "v_eff_gpc3": v_eff / 1e9, "snr": snr})

    return shared_names, f_shared_total, {"area_deg2": area_deg2, "sigma_z0": sigma_z0, "f_out": f_out, "bins": bin_meta}


def compute_fsigma8_sigma(param_names: list[str], param_cov: np.ndarray, z_eff: float = 0.52) -> dict:
    """Propagate parameter covariance to derived f*sigma_8(z_eff) via central finite differences."""
    def _fs8(th: dict) -> float:
        c = make_cosmo(th["S_8"], th["Omega_m"], th["h"], th["n_s"], th["w_0"], th["m_nu"])
        return float(joint.fsigma8(c, z_eff))

    val = _fs8(FIDUCIAL_THETA)
    grad = np.zeros(len(param_names), dtype=np.float64)
    for i, pname in enumerate(param_names):
        if pname in COSMO_PM_PARAMS:
            step = DERIV_STEPS[pname] * 0.2
            th_p = dict(FIDUCIAL_THETA)
            th_m = dict(FIDUCIAL_THETA)
            th_p[pname] += step
            th_m[pname] -= step
            grad[i] = (_fs8(th_p) - _fs8(th_m)) / (2.0 * step)
    sig = float(math.sqrt(max(float(grad @ param_cov @ grad), 0.0)))
    return {"z_eff": z_eff, "fiducial": val, "sigma": sig, "rel_err_pct": 100.0 * sig / max(val, 1e-12)}


def run_prep(args: argparse.Namespace) -> None:
    t0 = time.time()
    nside = int(args.nside)
    lmax = 2 * nside
    n_part = int(args.n_part)
    box_mpc = float(args.box_mpc)
    n_shells = int(args.n_shells)

    print(f"[PREP 1/4] Loading UNIONS v2.0.0 mask & noise (strictly blind) -> nside={nside}, lmax={lmax}...")
    sky = HealpixSkyConditions.from_unions_maps_npz(MAPS_NPZ_PATH)
    assert not any(k in sky.maps for k in ("we1", "we2", "e1", "e2", "g1", "g2"))
    mask_src, mask_lens, fp_lo, sig_e1_bin, sig_e2_bin, area_unions, area_overlap = degrade_unions_mask_and_noise(
        sky, target_nside=nside
    )
    mask_src_j = jnp.asarray(mask_src, dtype=jnp.float64)
    int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, fp_lo)
    z_grid, nz_src, z_src_means, nz_lens, z_lens_means = make_unions_source_and_lens_nz()
    balrog_cal = calibrate_balrog_crowding_priors_from_18tiles()
    print(
        f"      UNIONS={area_unions:.1f} deg^2, DESI overlap={area_overlap:.1f} deg^2, "
        f"z_src={[round(z, 3) for z in z_src_means]}, z_lens={[round(z, 3) for z in z_lens_means]}"
    )

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"],
        FIDUCIAL_THETA["Omega_m"],
        FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"],
        FIDUCIAL_THETA["w_0"],
        FIDUCIAL_THETA["m_nu"],
    )
    lens_shot_std = compute_lens_shot_noise_std(cosmo_fid, nside)

    # Full z <= 1.82 shell geometry (16 shells to 5100 Mpc) vs Wave 4 truncated (12 shells to 3700 Mpc)
    chi_edges_full = np.linspace(200.0, 5100.0, n_shells + 1)
    chi_edges_w4 = np.linspace(200.0, 3700.0, 13)
    bg_fid = nbody.background(cosmo_fid)
    z_max_full = float(1.0 / bg_fid.a_of_chi(jnp.asarray(chi_edges_full[-1])) - 1.0)
    z_max_w4 = float(1.0 / bg_fid.a_of_chi(jnp.asarray(chi_edges_w4[-1])) - 1.0)
    print(f"      Full lightcone chi_max={chi_edges_full[-1]:.0f} Mpc (z_max={z_max_full:.3f}) vs Wave 4 z_max={z_max_w4:.3f}")

    print("[PREP 2/4] Computing narcissus.spectra exact tomographic weak-lensing theory (z <= 1.80)...")
    ell_th = np.arange(2, lmax + 1, dtype=np.int64)
    wl_tracer = spectra.WeakLensing(
        z=jnp.asarray(z_grid),
        nz=jnp.asarray(nz_src),
        a1=FIDUCIAL_THETA["A_IA"],
        eta1=FIDUCIAL_THETA["eta_IA"],
        z_pivot=0.62,
    )
    cl_spectra_fid = np.asarray(
        spectra.angular_cls(cosmo_fid, [wl_tracer], ell_th, theory.nonlinear_matter_power, ell_limber=0),
        dtype=np.float64,
    )

    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)

    @jax.jit
    def _run_pm_full(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        return nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges_full, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )

    @jax.jit
    def _run_pm_w4(lat):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk_lin_fid)
        return nbody.pm_shells(
            cosmo_fid, delta, box_size=box_mpc, chi_edges=chi_edges_w4, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )

    print(f"[PREP 3/4] Running {args.n_prep_mocks} fiducial z<=1.82 vs z<=1.15 PM lightcones for calibration...")
    pm_cl_full = np.zeros((N_SRC_BINS, lmax + 1), dtype=np.float64)
    pm_cl_w4 = np.zeros((N_SRC_BINS, lmax + 1), dtype=np.float64)
    kap_cal, fg_cal = None, None
    for idx in range(args.n_prep_mocks):
        lat = jax.random.normal(jax.random.key(args.seed + idx), (n_part, n_part, n_part), dtype=jnp.float32)
        sh_full = _run_pm_full(lat)
        sh_w4 = _run_pm_w4(lat)
        kp_full, fg_full = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_full, chi_edges_full, z_grid, nz_src, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        kp_w4, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_w4, chi_edges_w4, z_grid, nz_src, a_ia=FIDUCIAL_THETA["A_IA"], a_bar=0.0
        )
        if idx == 0:
            kap_cal, fg_cal = kp_full, fg_full
        for b in range(N_SRC_BINS):
            alm_f = hp.map2alm(np.asarray(kp_full[b], dtype=np.float64), lmax=lmax)
            alm_w = hp.map2alm(np.asarray(kp_w4[b], dtype=np.float64), lmax=lmax)
            pm_cl_full[b] += hp.alm2cl(alm_f) / args.n_prep_mocks
            pm_cl_w4[b] += hp.alm2cl(alm_w) / args.n_prep_mocks
        print(f"      prep lightcone {idx + 1}/{args.n_prep_mocks} ({time.time() - t0:.1f}s)")

    ell_band = (ell_th >= 100) & (ell_th <= 300)
    spectra_ratio_full = {
        f"bin{b}": float(np.median(pm_cl_full[b, 2 : lmax + 1][ell_band] / np.maximum(cl_spectra_fid[b, b][ell_band], 1e-30)))
        for b in range(N_SRC_BINS)
    }
    spectra_ratio_w4 = {
        f"bin{b}": float(np.median(pm_cl_w4[b, 2 : lmax + 1][ell_band] / np.maximum(cl_spectra_fid[b, b][ell_band], 1e-30)))
        for b in range(N_SRC_BINS)
    }
    print(f"      PM/spectra ratio (100<=ell<=300): z<=1.82={spectra_ratio_full} vs z<=1.15={spectra_ratio_w4}")

    # Calibrate fixed fiducial sigma_refs & fg_std
    fg_std = float(np.std(np.asarray(fg_cal[fp_lo], dtype=np.float64)))
    rng_cal = np.random.default_rng(args.seed + 10)
    g1_cal, g2_cal = kappa_to_shear_maps(kap_cal, nside=nside, lmax=lmax, nthreads=args.nthreads)
    n_fp = int(fp_lo.size)
    n1_cal = rng_cal.normal(0.0, 1.0, size=(N_SRC_BINS, n_fp)) * sig_e1_bin[None, :]
    n2_cal = rng_cal.normal(0.0, 1.0, size=(N_SRC_BINS, n_fp)) * sig_e2_bin[None, :]
    e1_cal = g1_cal[:, fp_lo] + n1_cal
    e2_cal = g2_cal[:, fp_lo] + n2_cal

    npix = hp.nside2npix(nside)
    ell_idx_cal, _ = hp.Alm.getlm(lmax)
    sigma_refs = np.zeros((N_SRC_BINS, len(THETA_SCALES)), dtype=np.float64)
    for b in range(N_SRC_BINS):
        q_b = np.zeros(npix, dtype=np.float64)
        u_b = np.zeros(npix, dtype=np.float64)
        q_b[fp_lo] = QSIGN * e1_cal[b]
        u_b[fp_lo] = USIGN * e2_cal[b]
        ke_b = beyond2pt.shear_to_kappa_e(jnp.asarray(q_b), jnp.asarray(u_b), nside=nside, lmax=lmax, nthreads=args.nthreads)
        alm_b = sht.map2alm(ke_b * mask_src_j, lmax=lmax, spin=0, nthreads=args.nthreads)
        for s_idx, th in enumerate(THETA_SCALES):
            bm = beyond2pt.aperture_mass_beam(lmax, float(th), ratio=2.0)
            sm = sht.alm2map(alm_b * bm[ell_idx_cal], nside=nside, lmax=lmax, spin=0, nthreads=args.nthreads)
            sigma_refs[b, s_idx] = float(jnp.std(sm[int_pix]))

    print("[PREP 4/4] Saving prep.npz...")
    args.shard_dir.mkdir(parents=True, exist_ok=True)
    prep_path = args.shard_dir / "prep.npz"
    np.savez_compressed(
        prep_path,
        mask_src=mask_src,
        mask_lens=mask_lens,
        fp_lo=fp_lo,
        int_pix=int_pix,
        nbrs=nbrs,
        sig_e1_bin=sig_e1_bin,
        sig_e2_bin=sig_e2_bin,
        lens_shot_std=lens_shot_std,
        area_unions_deg2=np.array(area_unions),
        area_overlap_deg2=np.array(area_overlap),
        z_grid=z_grid,
        nz_src=nz_src,
        z_src_means=np.array(z_src_means),
        nz_lens=nz_lens,
        z_lens_means=np.array(z_lens_means),
        chi_edges_full=chi_edges_full,
        z_max_full=np.array(z_max_full),
        z_max_w4=np.array(z_max_w4),
        sigma_refs=sigma_refs,
        fg_std=np.array(fg_std),
        pm_cl_full=pm_cl_full,
        pm_cl_w4=pm_cl_w4,
        cl_spectra_fid=cl_spectra_fid,
        balrog_cal_json=np.array(json.dumps(balrog_cal)),
        spectra_ratio_full_json=np.array(json.dumps(spectra_ratio_full)),
        spectra_ratio_w4_json=np.array(json.dumps(spectra_ratio_w4)),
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
    mask_src_j = jnp.asarray(prep["mask_src"], dtype=jnp.float64)
    mask_lens_j = jnp.asarray(prep["mask_lens"], dtype=jnp.float64)
    fp_lo = prep["fp_lo"]
    int_pix = prep["int_pix"]
    nbrs = prep["nbrs"]
    sig_e1_bin = prep["sig_e1_bin"]
    sig_e2_bin = prep["sig_e2_bin"]
    lens_shot_std = prep["lens_shot_std"]
    z_grid = prep["z_grid"]
    nz_src = prep["nz_src"]
    nz_lens = prep["nz_lens"]
    chi_edges = prep["chi_edges_full"]
    sigma_refs = prep["sigma_refs"]
    fg_std = float(prep["fg_std"])
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    nl_frac = float(balrog_cal["w2_nonlinear_curvature_frac"])
    n_fp = int(fp_lo.size)
    npix = hp.nside2npix(nside)

    cosmo_fid = make_cosmo(
        FIDUCIAL_THETA["S_8"], FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["h"],
        FIDUCIAL_THETA["n_s"], FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"],
    )
    k_lin = jnp.geomspace(1e-4, 20.0, 512)
    pk_lin_fid = theory.linear_matter_power(cosmo_fid, k_lin, 0.0)

    pert_cosmo_pk = {}
    for pname in COSMO_PM_PARAMS:
        step = DERIV_STEPS[pname]
        for sgn_lab, sgn in (("plus", +1.0), ("minus", -1.0)):
            th = dict(FIDUCIAL_THETA)
            th[pname] = th[pname] + sgn * step
            c_p = make_cosmo(th["S_8"], th["Omega_m"], th["h"], th["n_s"], th["w_0"], th["m_nu"])
            pk_p = theory.linear_matter_power(c_p, k_lin, 0.0)
            pert_cosmo_pk[(pname, sgn_lab)] = (c_p, pk_p)

    @jax.jit
    def _run_pm(lat, c, pk):
        delta = nbody.linear_field(lat, box_mpc, k_lin, pk)
        return nbody.pm_shells(
            c, delta, box_size=box_mpc, chi_edges=chi_edges, nside=nside,
            n_steps_init=2, shells_per_step=2, mesh_factor=2, n_blocks=4,
        )

    n_mocks = int(args.n_mocks_shard)
    n_deriv = int(args.n_deriv_shard)
    n_dim = 146
    pm_mocks = np.zeros((n_mocks, n_dim), dtype=np.float64)
    deriv_jacs = np.zeros((n_deriv, n_dim, len(ALL_MOCK_PARAMS)), dtype=np.float64)
    # 4 Balrog crowding shift vectors per derivative seed: benchmark (exact, nl) + empirical (exact, nl)
    shift_bench_exact = np.zeros((n_deriv, n_dim), dtype=np.float64)
    shift_bench_nl = np.zeros((n_deriv, n_dim), dtype=np.float64)
    shift_emp_exact = np.zeros((n_deriv, n_dim), dtype=np.float64)
    shift_emp_nl = np.zeros((n_deriv, n_dim), dtype=np.float64)

    print(f"[SHARD {sid}] Running {n_mocks} PM mocks (z<=1.82) + {n_deriv} CRN deriv seeds (13 params)...")
    b1_fid_arr = jnp.asarray([FIDUCIAL_THETA["b1_0"], FIDUCIAL_THETA["b1_1"]], dtype=jnp.float64)

    for m in range(n_mocks):
        m_global = sid * n_mocks + m
        rng = np.random.default_rng(args.seed + 10000 + m_global)
        lat = jax.random.normal(jax.random.key(args.seed + 20000 + m_global), (n_part, n_part, n_part), dtype=jnp.float32)
        sh = _run_pm(lat, cosmo_fid, pk_lin_fid)
        kp, _ = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh, chi_edges, z_grid, nz_src, a_ia=FIDUCIAL_THETA["A_IA"], eta_ia=FIDUCIAL_THETA["eta_IA"], a_bar=0.0
        )
        dg = beyond2pt.nbody_lens_overdensity(cosmo_fid, sh, chi_edges, z_grid, nz_lens, b1=b1_fid_arr)
        g1, g2 = kappa_to_shear_maps(kp, nside=nside, lmax=lmax, nthreads=args.nthreads)
        n1 = rng.normal(0.0, 1.0, size=(N_SRC_BINS, n_fp)) * sig_e1_bin[None, :]
        n2 = rng.normal(0.0, 1.0, size=(N_SRC_BINS, n_fp)) * sig_e2_bin[None, :]
        dg_noise = rng.normal(0.0, 1.0, size=(N_LENS_BINS, npix)) * lens_shot_std[:, None]
        pm_mocks[m] = measure_full_mock_vector(
            g1[:, fp_lo] + n1, g2[:, fp_lo] + n2, np.asarray(dg, dtype=np.float64) + dg_noise,
            fp=fp_lo, nside=nside, lmax=lmax, mask_src_j=mask_src_j, mask_lens_j=mask_lens_j,
            int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
        )
        if (m + 1) % 8 == 0 or m == 0:
            print(f"      [SHARD {sid}] mock {m + 1}/{n_mocks} ({time.time() - t0:.1f}s)")

    # CRN derivatives & crowding injections
    for d_idx in range(n_deriv):
        d_global = sid * n_deriv + d_idx
        rng_d = np.random.default_rng(args.seed + 50000 + d_global)
        lat_d = jax.random.normal(jax.random.key(args.seed + 60000 + d_global), (n_part, n_part, n_part), dtype=jnp.float32)
        n1_d = rng_d.normal(0.0, 1.0, size=(N_SRC_BINS, n_fp)) * sig_e1_bin[None, :]
        n2_d = rng_d.normal(0.0, 1.0, size=(N_SRC_BINS, n_fp)) * sig_e2_bin[None, :]
        dg_noise_d = rng_d.normal(0.0, 1.0, size=(N_LENS_BINS, npix)) * lens_shot_std[:, None]

        sh_fid = _run_pm(lat_d, cosmo_fid, pk_lin_fid)
        kp_fid, fg_fid = beyond2pt.nbody_tomographic_convergence(
            cosmo_fid, sh_fid, chi_edges, z_grid, nz_src, a_ia=FIDUCIAL_THETA["A_IA"], eta_ia=FIDUCIAL_THETA["eta_IA"], a_bar=0.0
        )
        dg_fid = np.asarray(beyond2pt.nbody_lens_overdensity(cosmo_fid, sh_fid, chi_edges, z_grid, nz_lens, b1=b1_fid_arr), dtype=np.float64)
        g1_fid, g2_fid = kappa_to_shear_maps(kp_fid, nside=nside, lmax=lmax, nthreads=args.nthreads)
        g1_fp = g1_fid[:, fp_lo]
        g2_fp = g2_fid[:, fp_lo]
        fg_fp = np.asarray(fg_fid[fp_lo], dtype=np.float64)[None, :]

        v_fid = measure_full_mock_vector(
            g1_fp + n1_d, g2_fp + n2_d, dg_fid + dg_noise_d,
            fp=fp_lo, nside=nside, lmax=lmax, mask_src_j=mask_src_j, mask_lens_j=mask_lens_j,
            int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
        )

        # 6 cosmological parameters (each requires +/- PM lightcone with identical CRN latents)
        for p_idx, pname in enumerate(COSMO_PM_PARAMS):
            step = DERIV_STEPS[pname]
            vecs = {}
            for sgn_lab in ("plus", "minus"):
                c_p, pk_p = pert_cosmo_pk[(pname, sgn_lab)]
                sh_p = _run_pm(lat_d, c_p, pk_p)
                kp_p, _ = beyond2pt.nbody_tomographic_convergence(
                    c_p, sh_p, chi_edges, z_grid, nz_src, a_ia=FIDUCIAL_THETA["A_IA"], eta_ia=FIDUCIAL_THETA["eta_IA"], a_bar=0.0
                )
                dg_p = np.asarray(beyond2pt.nbody_lens_overdensity(c_p, sh_p, chi_edges, z_grid, nz_lens, b1=b1_fid_arr), dtype=np.float64)
                g1_p, g2_p = kappa_to_shear_maps(kp_p, nside=nside, lmax=lmax, nthreads=args.nthreads)
                vecs[sgn_lab] = measure_full_mock_vector(
                    g1_p[:, fp_lo] + n1_d, g2_p[:, fp_lo] + n2_d, dg_p + dg_noise_d,
                    fp=fp_lo, nside=nside, lmax=lmax, mask_src_j=mask_src_j, mask_lens_j=mask_lens_j,
                    int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
                )
            deriv_jacs[d_idx, :, p_idx] = (vecs["plus"] - vecs["minus"]) / (2.0 * step)

        # 7 re-projection / crowding parameters (reuse sh_fid!)
        base_idx = len(COSMO_PM_PARAMS)
        for r_idx, pname in enumerate(REPROJ_PARAMS):
            step = DERIV_STEPS[pname]
            vecs = {}
            for sgn_lab, sgn in (("plus", +1.0), ("minus", -1.0)):
                th = dict(FIDUCIAL_THETA)
                th[pname] = th[pname] + sgn * step
                if pname in ("A_IA", "eta_IA", "A_bar"):
                    kp_p, _ = beyond2pt.nbody_tomographic_convergence(
                        cosmo_fid, sh_fid, chi_edges, z_grid, nz_src,
                        a_ia=th["A_IA"], eta_ia=th["eta_IA"], a_bar=th["A_bar"],
                        nside=nside, lmax=lmax, nthreads=args.nthreads,
                    )
                    g1_p, g2_p = kappa_to_shear_maps(kp_p, nside=nside, lmax=lmax, nthreads=args.nthreads)
                    e1_use, e2_use = g1_p[:, fp_lo] + n1_d, g2_p[:, fp_lo] + n2_d
                    dg_use = dg_fid + dg_noise_d
                elif pname in ("b1_0", "b1_1"):
                    b1_p = jnp.asarray([th["b1_0"], th["b1_1"]], dtype=jnp.float64)
                    dg_p = np.asarray(beyond2pt.nbody_lens_overdensity(cosmo_fid, sh_fid, chi_edges, z_grid, nz_lens, b1=b1_p), dtype=np.float64)
                    e1_use, e2_use = g1_fp + n1_d, g2_fp + n2_d
                    dg_use = dg_p + dg_noise_d
                else:  # c_m, c_n
                    e1_c, e2_c = beyond2pt.apply_balrog_crowding(
                        g1_fp, g2_fp, n1_d, n2_d, fg_fp,
                        beyond2pt.BalrogCrowdingParams(c_m=th["c_m"], c_n=th["c_n"]),
                        crowding_std=fg_std,
                    )
                    e1_use, e2_use = np.asarray(e1_c), np.asarray(e2_c)
                    dg_use = dg_fid + dg_noise_d
                vecs[sgn_lab] = measure_full_mock_vector(
                    e1_use, e2_use, dg_use,
                    fp=fp_lo, nside=nside, lmax=lmax, mask_src_j=mask_src_j, mask_lens_j=mask_lens_j,
                    int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
                )
            deriv_jacs[d_idx, :, base_idx + r_idx] = (vecs["plus"] - vecs["minus"]) / (2.0 * step)

        # Evaluate BOTH benchmark AND empirical 18-tile MegaCam Balrog crowding shifts (exact + nonlinear)
        for label, cfg, out_ex, out_nl in (
            ("bench", CROWDING_BENCHMARK, shift_bench_exact, shift_bench_nl),
            ("emp", CROWDING_EMPIRICAL, shift_emp_exact, shift_emp_nl),
        ):
            e1_ex, e2_ex = beyond2pt.apply_balrog_crowding(
                g1_fp, g2_fp, n1_d, n2_d, fg_fp,
                beyond2pt.BalrogCrowdingParams(c_m=cfg["c_m"], c_n=cfg["c_n"]),
                crowding_std=fg_std,
            )
            out_ex[d_idx] = (
                measure_full_mock_vector(
                    np.asarray(e1_ex), np.asarray(e2_ex), dg_fid + dg_noise_d,
                    fp=fp_lo, nside=nside, lmax=lmax, mask_src_j=mask_src_j, mask_lens_j=mask_lens_j,
                    int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
                )
                - v_fid
            )
            e1_nl, e2_nl = apply_nonlinear_balrog_crowding_misspecified(
                g1_fp, g2_fp, n1_d, n2_d, fg_fp, fg_std, cfg["c_m"], cfg["c_n"], nl_frac
            )
            out_nl[d_idx] = (
                measure_full_mock_vector(
                    e1_nl, e2_nl, dg_fid + dg_noise_d,
                    fp=fp_lo, nside=nside, lmax=lmax, mask_src_j=mask_src_j, mask_lens_j=mask_lens_j,
                    int_pix=int_pix, nbrs=nbrs, sigma_refs=sigma_refs, nthreads=args.nthreads,
                )
                - v_fid
            )
        print(f"      [SHARD {sid}] deriv seed {d_idx + 1}/{n_deriv} ({time.time() - t0:.1f}s)")

    out_prefix = "mock" if (n_mocks > 0 and n_deriv == 0) else ("deriv" if (n_deriv > 0 and n_mocks == 0) else "shard")
    out_path = args.shard_dir / f"{out_prefix}_{sid}.npz"
    np.savez_compressed(
        out_path,
        pm_mocks=pm_mocks,
        deriv_jacs=deriv_jacs,
        shift_bench_exact=shift_bench_exact,
        shift_bench_nl=shift_bench_nl,
        shift_emp_exact=shift_emp_exact,
        shift_emp_nl=shift_emp_nl,
    )
    print(f"SHARD {out_prefix}_{sid} DONE in {time.time() - t0:.1f}s -> {out_path}")


def _plot_ellipse(ax, mean_xy, cov2, n_std=1.515, **kwargs):
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2.0 * n_std * np.sqrt(np.maximum(vals, 1e-30))
    ell = Ellipse(xy=mean_xy, width=w, height=h, angle=theta, **kwargs)
    ax.add_patch(ell)
    return ell


def make_figures(results: dict, fig_dir: Path) -> dict[str, str]:
    if MPL_STYLE.exists():
        plt.style.use(str(MPL_STYLE))
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Figure 1: Wave 4 Caveat Closure (z<=1.82 tail, n_deriv convergence, empirical Balrog sign)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: High-z lightcone bin-2 recovery
    ax = axes[0]
    bins_x = np.arange(N_SRC_BINS)
    r_w4 = [results["highz_closure"]["pm_over_spectra_z115"][f"bin{b}"] for b in range(N_SRC_BINS)]
    r_full = [results["highz_closure"]["pm_over_spectra_z182"][f"bin{b}"] for b in range(N_SRC_BINS)]
    w_b = 0.34
    ax.bar(bins_x - w_b / 2, r_w4, w_b, label=r"Wave 4 ($z \leq 1.15$, 12 shells)", color="#d08770")
    ax.bar(bins_x + w_b / 2, r_full, w_b, label=r"Wave 5 ($z \leq 1.88$, 16 shells)", color="#5e81ac")
    ax.axhline(1.0, color="#2e3440", ls="--", lw=1.1, label=r"`narcissus.spectra` exact")
    ax.set_xticks(bins_x)
    ax.set_xticklabels([f"Bin {b}\n($\\bar{{z}}={results['config']['z_src_means'][b]:.2f}$)" for b in range(N_SRC_BINS)])
    ax.set_ylim(0.84, 1.07)
    ax.set_ylabel(r"Median $C_\ell^{\rm PM} / C_\ell^{\rm spectra}$ ($100 \leq \ell \leq 300$)")
    ax.set_title("Caveat 1: High-$z$ Bin-2 Tail Recovery")
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")
    for xi, (v4, v5) in enumerate(zip(r_w4, r_full)):
        ax.text(xi - w_b / 2, v4 + 0.005, f"{v4:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w_b / 2, v5 + 0.005, f"{v5:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel B: n_deriv convergence
    ax = axes[1]
    nd_list = [int(k) for k in results["nderiv_convergence"]["n_deriv_grid"]]
    fom_2pt_b2 = [results["nderiv_convergence"]["fom_gain_b2pt_vs_2pt"][str(n)] for n in nd_list]
    fom_uni = [results["nderiv_convergence"]["fom_gain_unified_vs_2pt"][str(n)] for n in nd_list]
    ax.plot(nd_list, fom_2pt_b2, "o-", color="#5e81ac", lw=2.0, label="3x2pt + B2pt / 2pt Shear")
    ax.plot(nd_list, fom_uni, "s-", color="#bf616a", lw=2.2, label="Unified (3x2pt+3D+B2pt) / 2pt")
    ax.axvline(18, color="#4c566a", ls=":", lw=1.1, label="Wave 4 ($n_{\\rm deriv}=18$)")
    ax.axvline(36, color="#a3be8c", ls="--", lw=1.1, label="Target ($n_{\\rm deriv} \\geq 36$)")
    ax.set_xlabel(r"CRN Derivative Realizations $n_{\rm deriv}$")
    ax.set_ylabel(r"$(S_8, \Omega_m)$ FoM Gain (Hartlap)")
    ax.set_title("Caveat 2: CRN Derivative Convergence")
    ax.legend(fontsize=7.8, frameon=True)

    # Panel C: Both Benchmark AND Empirical 18-tile MegaCam Balrog crowding sign
    ax = axes[2]
    cm = results["balrog_crowding_audit"]
    cats = ["Unmitigated\n(Bench)", "Unmitigated\n(Empirical)", "18-Tile Prior\n(Bench NL)", "18-Tile Prior\n(Emp NL)", "Unified+3D\n(Emp NL)"]
    s8_vals = [
        abs(cm["unmitigated_b2pt"]["bench_nl"]["S_8"]),
        abs(cm["unmitigated_b2pt"]["emp_nl"]["S_8"]),
        abs(cm["balrog_18tiles_b2pt"]["bench_nl"]["S_8"]),
        abs(cm["balrog_18tiles_b2pt"]["emp_nl"]["S_8"]),
        abs(cm["unified_18tiles"]["emp_nl"]["S_8"]),
    ]
    om_vals = [
        abs(cm["unmitigated_b2pt"]["bench_nl"]["Omega_m"]),
        abs(cm["unmitigated_b2pt"]["emp_nl"]["Omega_m"]),
        abs(cm["balrog_18tiles_b2pt"]["bench_nl"]["Omega_m"]),
        abs(cm["balrog_18tiles_b2pt"]["emp_nl"]["Omega_m"]),
        abs(cm["unified_18tiles"]["emp_nl"]["Omega_m"]),
    ]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, s8_vals, 0.34, label=r"$|\Delta S_8|/\sigma$", color="#bf616a")
    ax.bar(xc + 0.18, om_vals, 0.34, label=r"$|\Delta \Omega_m|/\sigma$", color="#5e81ac")
    ax.axhline(0.3, color="#2e3440", ls="--", lw=1.1, label=r"$0.3\sigma$ threshold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.4)
    ax.set_ylabel(r"Residual Cosmological Bias ($|\Delta\theta|/\sigma$)")
    ax.set_title("Caveat 3: Benchmark vs Empirical Balrog Sign")
    ax.legend(fontsize=7.6, frameon=True)

    fig.tight_layout()
    p1 = fig_dir / "r3_w5_caveat_closure_z18_nderiv_balrog.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["caveat_closure"] = str(p1)

    # ------------------------------------------------------------------
    # Figure 2: Flagship Unified 3x2pt + 3D Full-Shape P_ell(k) + Beyond-2pt Forecast
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    lcdm = results["lcdm_forecasts_hl"]
    mean_xy = (FIDUCIAL_THETA["Omega_m"], FIDUCIAL_THETA["S_8"])

    ax = axes[0]
    specs = [
        ("1_shear_2pt", "1. UNIONS 2pt Shear", "#4c566a", "--", 1.6),
        ("2_3x2pt", "2. UNIONS 3×2pt (angular)", "#88c0d0", "-", 1.7),
        ("3_3x2pt_fullshape_desi", "3. 3×2pt + DESI 3D $P_\\ell(k)$", "#ebcb8b", "-", 1.9),
        ("4_3x2pt_beyond2pt", "4. 3×2pt + Tomo Beyond-2pt", "#5e81ac", "-", 1.9),
        ("5_unified_desi", "5. Unified 3×2pt+3D+B2pt", "#bf616a", "-", 2.4),
    ]
    for key, lab, col, ls, lw in specs:
        pnames = lcdm[key]["params"]
        i_s8, i_om = pnames.index("S_8"), pnames.index("Omega_m")
        pc = np.array(lcdm[key]["param_cov"])
        c2 = np.array([[pc[i_om, i_om], pc[i_om, i_s8]], [pc[i_s8, i_om], pc[i_s8, i_s8]]])
        if key == "5_unified_desi":
            _plot_ellipse(ax, mean_xy, c2, facecolor=col, edgecolor=col, lw=lw, alpha=0.22)
            _plot_ellipse(ax, mean_xy, c2, facecolor="none", edgecolor=col, lw=lw, label=lab)
        else:
            _plot_ellipse(ax, mean_xy, c2, facecolor="none", edgecolor=col, lw=lw, ls=ls, label=lab)
    ax.plot(mean_xy[0], mean_xy[1], "k+", ms=7, mew=1.5)
    sig_om0 = lcdm["1_shear_2pt"]["sigmas"]["Omega_m"]
    sig_s80 = lcdm["1_shear_2pt"]["sigmas"]["S_8"]
    ax.set_xlim(mean_xy[0] - 2.1 * sig_om0, mean_xy[0] + 2.1 * sig_om0)
    ax.set_ylim(mean_xy[1] - 2.1 * sig_s80, mean_xy[1] + 2.1 * sig_s80)
    ax.set_xlabel(r"$\Omega_m$")
    ax.set_ylabel(r"$S_8 = \sigma_8 (\Omega_m / 0.3)^{0.5}$")
    ax.set_title(r"$\Lambda$CDM 68% CL Contours (30-Tile Balrog Prior)")
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")

    ax = axes[1]
    bar_keys = [
        ("1_shear_2pt", "1. 2pt Shear"),
        ("2_3x2pt", "2. 3×2pt"),
        ("3_3x2pt_fullshape_lsx", "3a. 3×2pt+LSx 3D"),
        ("3_3x2pt_fullshape_desi", "3b. 3×2pt+DESI 3D"),
        ("4_3x2pt_beyond2pt", "4. 3×2pt+B2pt"),
        ("5_unified_lsx", "5a. Unified (LSx)"),
        ("5_unified_desi", "5b. Unified (DESI)"),
    ]
    yb = np.arange(len(bar_keys))
    fom0_hl = lcdm["1_shear_2pt"]["fom_s8_om"]
    fom0_lw = results["lcdm_forecasts_lw"]["1_shear_2pt"]["fom_s8_om"]
    g_hl = [lcdm[k]["fom_s8_om"] / fom0_hl for k, _ in bar_keys]
    g_lw = [results["lcdm_forecasts_lw"][k]["fom_s8_om"] / fom0_lw for k, _ in bar_keys]
    ax.barh(yb - 0.18, g_hl, 0.34, label="Hartlap (320 PM mocks)", color="#bf616a")
    ax.barh(yb + 0.18, g_lw, 0.34, label="Ledoit-Wolf OAS", color="#5e81ac", alpha=0.85)
    ax.axvline(1.0, color="#4c566a", ls="--", lw=1.0)
    ax.set_yticks(yb)
    ax.set_yticklabels([lab for _, lab in bar_keys], fontsize=8.0)
    ax.set_xlabel(r"$(S_8, \Omega_m)$ FoM / FoM$_{\rm 2pt\,shear}$")
    ax.set_title("Unified FoM Gains (DESI Spec-$z$ vs LSx Photo-$z$)")
    ax.legend(fontsize=7.8, frameon=True, loc="lower right")
    for yi, gv in enumerate(g_hl):
        ax.text(gv + 0.08, yi - 0.18, f"{gv:.2f}×", va="center", fontsize=7.6, fontweight="bold")

    ax = axes[2]
    # Nuisance self-calibration: sigma(A_IA), sigma(A_bar), sigma(b1_1), sigma(c_m) [free c_m test]
    sc = results["self_calibration_audit"]
    nuis_labs = [r"$A_{\rm IA}$", r"$A_{\rm bar}$", r"$b_{1,{\rm LRG}}$", r"$c_m$ (free)"]
    xn = np.arange(len(nuis_labs))
    s_3x2 = [sc["3x2pt"]["A_IA"], sc["3x2pt"]["A_bar"], sc["3x2pt"]["b1_1"], sc["3x2pt_b2pt_free_cm"]["c_m"]]
    s_3d = [sc["3x2pt_desi"]["A_IA"], sc["3x2pt_desi"]["A_bar"], sc["3x2pt_desi"]["b1_1"], sc["unified_desi_free_cm"]["c_m"]]
    s_uni = [sc["unified_desi"]["A_IA"], sc["unified_desi"]["A_bar"], sc["unified_desi"]["b1_1"], sc["unified_desi_free_cm"]["c_m"]]
    # Normalize each parameter to the 3x2pt (or 3x2pt+b2pt for c_m) baseline
    r_3d = [b / max(a, 1e-12) for a, b in zip(s_3x2, s_3d)]
    r_uni = [c / max(a, 1e-12) for a, c in zip(s_3x2, s_uni)]
    ax.bar(xn - 0.18, r_3d, 0.34, label="3×2pt + DESI 3D $P_\\ell$", color="#ebcb8b", edgecolor="#2e3440", lw=0.6)
    ax.bar(xn + 0.18, r_uni, 0.34, label="Full Unified (3×2pt+3D+B2pt)", color="#bf616a", edgecolor="#2e3440", lw=0.6)
    ax.axhline(1.0, color="#4c566a", ls="--", lw=1.0, label="Baseline (without 3D $P_\\ell$)")
    ax.set_xticks(xn)
    ax.set_xticklabels(nuis_labs, fontsize=8.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel(r"Relative Uncertainty $\sigma / \sigma_{\rm baseline}$")
    ax.set_title("Nuisance & Self-Calibration Impact of 3D $P_\\ell(k)$")
    ax.legend(fontsize=7.5, frameon=True, loc="lower right")
    for xi, rv in enumerate(r_uni):
        ax.text(xi + 0.18, rv + 0.02, f"{rv:.2f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    fig.tight_layout()
    p2 = fig_dir / "r3_w5_unified_3x2pt_fullshape_beyond2pt_fom.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["unified_fom"] = str(p2)

    # ------------------------------------------------------------------
    # Figure 3: Extended w0CDM + m_nu + f*sigma8 Degeneracy Breaking
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    ext = results["ext_w0_mnu_forecasts_hl"]

    ax = axes[0]
    mean_wm = (FIDUCIAL_THETA["w_0"], FIDUCIAL_THETA["m_nu"])
    for key, lab, col, ls, lw in specs:
        pnames = ext[key]["params"]
        i_w, i_m = pnames.index("w_0"), pnames.index("m_nu")
        pc = np.array(ext[key]["param_cov"])
        c2 = np.array([[pc[i_w, i_w], pc[i_w, i_m]], [pc[i_m, i_w], pc[i_m, i_m]]])
        if key == "5_unified_desi":
            _plot_ellipse(ax, mean_wm, c2, facecolor=col, edgecolor=col, lw=lw, alpha=0.22)
            _plot_ellipse(ax, mean_wm, c2, facecolor="none", edgecolor=col, lw=lw, label=lab)
        else:
            _plot_ellipse(ax, mean_wm, c2, facecolor="none", edgecolor=col, lw=lw, ls=ls, label=lab)
    ax.plot(mean_wm[0], mean_wm[1], "k+", ms=7, mew=1.5)
    sig_w0 = min(ext["2_3x2pt"]["sigmas"]["w_0"], 0.6)
    sig_m0 = min(ext["2_3x2pt"]["sigmas"]["m_nu"], 0.4)
    ax.set_xlim(mean_wm[0] - 2.0 * sig_w0, mean_wm[0] + 2.0 * sig_w0)
    ax.set_ylim(max(-0.05, mean_wm[1] - 2.0 * sig_m0), mean_wm[1] + 2.0 * sig_m0)
    ax.set_xlabel(r"Dark Energy Equation of State $w_0$")
    ax.set_ylabel(r"Neutrino Mass Sum $\Sigma m_\nu$ [eV]")
    ax.set_title(r"Extended $w_0$CDM + $\Sigma m_\nu$ Degeneracy Breaking")
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    ax = axes[1]
    par_show = [("S_8", r"$S_8$"), ("Omega_m", r"$\Omega_m$"), ("w_0", r"$w_0$"), ("m_nu", r"$\Sigma m_\nu$"), ("fsigma8", r"$f\sigma_8(0.52)$")]
    xp = np.arange(len(par_show))
    def _get_sig(d, k):
        return d["fsigma8"]["sigma"] if k == "fsigma8" else d["sigmas"][k]

    base_s = [_get_sig(ext["1_shear_2pt"], k) for k, _ in par_show]
    r_3x2 = [_get_sig(ext["2_3x2pt"], k) / b for (k, _), b in zip(par_show, base_s)]
    r_3d = [_get_sig(ext["3_3x2pt_fullshape_desi"], k) / b for (k, _), b in zip(par_show, base_s)]
    r_b2 = [_get_sig(ext["4_3x2pt_beyond2pt"], k) / b for (k, _), b in zip(par_show, base_s)]
    r_un = [_get_sig(ext["5_unified_desi"], k) / b for (k, _), b in zip(par_show, base_s)]
    w4 = 0.19
    ax.bar(xp - 1.5 * w4, r_3x2, w4, label="3×2pt", color="#88c0d0")
    ax.bar(xp - 0.5 * w4, r_3d, w4, label="3×2pt + DESI 3D", color="#ebcb8b")
    ax.bar(xp + 0.5 * w4, r_b2, w4, label="3×2pt + B2pt", color="#5e81ac")
    ax.bar(xp + 1.5 * w4, r_un, w4, label="Full Unified", color="#bf616a")
    ax.axhline(1.0, color="#4c566a", ls="--", lw=1.0, label="2pt Shear baseline")
    ax.set_xticks(xp)
    ax.set_xticklabels([lab for _, lab in par_show], fontsize=8.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel(r"Relative Error $\sigma / \sigma_{\rm 2pt\,shear}$")
    ax.set_title(r"Extended Cosmology Tightening ($w_0$CDM + $\Sigma m_\nu$)")
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")

    fig.tight_layout()
    p3 = fig_dir / "r3_w5_extended_w0_mnu_fsigma8_forecast.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["extended_w0_mnu"] = str(p3)
    return paths


def run_aggregate(args: argparse.Namespace) -> None:
    t0 = time.time()
    prep = np.load(args.shard_dir / "prep.npz", allow_pickle=False)
    area_unions = float(prep["area_unions_deg2"])
    area_overlap = float(prep["area_overlap_deg2"])
    balrog_cal = json.loads(str(prep["balrog_cal_json"]))
    spectra_ratio_full = json.loads(str(prep["spectra_ratio_full_json"]))
    spectra_ratio_w4 = json.loads(str(prep["spectra_ratio_w4_json"]))

    pm_list, jac_list = [], []
    sb_ex_list, sb_nl_list, se_ex_list, se_nl_list = [], [], [], []
    mock_files = sorted(args.shard_dir.glob("mock_*.npz"))
    deriv_files = sorted(args.shard_dir.glob("deriv_*.npz"))
    if mock_files and deriv_files:
        for sp in mock_files:
            s = np.load(sp, allow_pickle=False)
            pm_list.append(s["pm_mocks"])
        for sp in deriv_files:
            s = np.load(sp, allow_pickle=False)
            jac_list.append(s["deriv_jacs"])
            sb_ex_list.append(s["shift_bench_exact"])
            sb_nl_list.append(s["shift_bench_nl"])
            se_ex_list.append(s["shift_emp_exact"])
            se_nl_list.append(s["shift_emp_nl"])
    else:
        for sid in range(int(args.n_shards)):
            sp = args.shard_dir / f"shard_{sid}.npz"
            assert sp.exists(), f"Missing shard file {sp}"
            s = np.load(sp, allow_pickle=False)
            pm_list.append(s["pm_mocks"])
            jac_list.append(s["deriv_jacs"])
            sb_ex_list.append(s["shift_bench_exact"])
            sb_nl_list.append(s["shift_bench_nl"])
            se_ex_list.append(s["shift_emp_exact"])
            se_nl_list.append(s["shift_emp_nl"])

    pm_mocks = np.concatenate(pm_list, axis=0)
    deriv_jacs = np.concatenate(jac_list, axis=0)
    n_mocks_tot = int(pm_mocks.shape[0])
    n_deriv_tot = int(deriv_jacs.shape[0])
    jac_mean = np.mean(deriv_jacs, axis=0)  # (146, 13)

    shifts_mean = {
        "bench_exact": np.mean(np.concatenate(sb_ex_list, axis=0), axis=0),
        "bench_nl": np.mean(np.concatenate(sb_nl_list, axis=0), axis=0),
        "emp_exact": np.mean(np.concatenate(se_ex_list, axis=0), axis=0),
        "emp_nl": np.mean(np.concatenate(se_nl_list, axis=0), axis=0),
    }

    print(f"[AGG 1/4] Merged {n_mocks_tot} PM mocks (z<=1.82) and {n_deriv_tot} CRN deriv seeds (13 params).")

    # Build 3D Full-Shape Fisher blocks (DESI spec-z overlap & LSx photo-z full UNIONS)
    print("[AGG 2/4] Building narcissus.fullshape.joint 3D P_ell(k) Fisher blocks (DESI spec-z & LSx photo-z)...")
    fs_names_desi, f3d_desi, meta_desi = build_3d_fullshape_fisher(area_overlap, sigma_z0=0.0, f_out=0.0)
    fs_names_lsx, f3d_lsx, meta_lsx = build_3d_fullshape_fisher(area_unions, sigma_z0=0.01, f_out=0.02)

    # Precompute mock Fisher matrices per probe subset (Hartlap & Ledoit-Wolf)
    def _mock_fisher_for_subset(sub_name: str, jac_use: np.ndarray, *, use_lw: bool = False):
        idx = PROBE_INDICES[sub_name]
        prec, reg_val = invert_mock_cov(pm_mocks[:, idx], use_shrinkage=use_lw)
        j_sub = jac_use[idx, :]
        f_sub = j_sub.T @ prec @ j_sub
        scores = {k: j_sub.T @ (prec @ v[idx]) for k, v in shifts_mean.items()}
        return f_sub, scores, reg_val

    # 18-tile & 30-tile & 100-tile Balrog crowding prior widths
    sig_cm_18 = float(balrog_cal["sigma_cm_18tiles"])
    sig_cn_18 = float(balrog_cal["sigma_cn_18tiles"])
    def _priors_with_balrog(n_tiles: float | None, *, include_ext: bool = False) -> dict[str, float]:
        pr = dict(BASE_PRIORS)
        if include_ext:
            pr["w_0"] = 1.0  # broad non-informative prior on w_0
            pr["m_nu"] = 0.5  # broad non-informative prior on m_nu
        if n_tiles is not None:
            scale = math.sqrt(18.0 / float(n_tiles))
            pr["c_m"] = sig_cm_18 * scale
            pr["c_n"] = sig_cn_18 * scale
        return pr

    def _run_suite(param_set: tuple[str, ...], *, use_lw: bool = False, n_balrog_tiles: float | None = 30.0) -> dict:
        include_ext = "w_0" in param_set
        pr = _priors_with_balrog(n_balrog_tiles, include_ext=include_ext)
        out = {}
        # 1. UNIONS 2pt shear alone (drop b1_0, b1_1)
        p_sh = [p for p in param_set if p not in ("b1_0", "b1_1")]
        f_sh, sc_sh, reg_sh = _mock_fisher_for_subset("shear_2pt", jac_mean, use_lw=use_lw)
        out["1_shear_2pt"] = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
            p_sh, {"mock": (ALL_MOCK_PARAMS, f_sh)}, pr, bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_sh.items()}
        )
        out["1_shear_2pt"]["reg"] = reg_sh

        # 2. UNIONS 3x2pt (angular)
        f_3x2, sc_3x2, reg_3x2 = _mock_fisher_for_subset("3x2pt", jac_mean, use_lw=use_lw)
        out["2_3x2pt"] = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
            param_set, {"mock": (ALL_MOCK_PARAMS, f_3x2)}, pr, bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_3x2.items()}
        )
        out["2_3x2pt"]["reg"] = reg_3x2

        # 3a/3b. UNIONS 3x2pt + 3D Full-Shape P_ell(k) (dropping redundant 2D C_ell^gg!)
        f_ggl, sc_ggl, reg_ggl = _mock_fisher_for_subset("ggl_shear_2pt", jac_mean, use_lw=use_lw)
        for tag, f3d, f3n in (("desi", f3d_desi, fs_names_desi), ("lsx", f3d_lsx, fs_names_lsx)):
            out[f"3_3x2pt_fullshape_{tag}"] = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
                param_set,
                {"mock_ggl_shear": (ALL_MOCK_PARAMS, f_ggl), f"3d_{tag}": (f3n, f3d)},
                pr,
                bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_ggl.items()},
            )
            out[f"3_3x2pt_fullshape_{tag}"]["reg"] = reg_ggl

        # 4. UNIONS 3x2pt + Tomographic Beyond-2pt
        f_3b, sc_3b, reg_3b = _mock_fisher_for_subset("3x2pt_b2pt", jac_mean, use_lw=use_lw)
        out["4_3x2pt_beyond2pt"] = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
            param_set, {"mock": (ALL_MOCK_PARAMS, f_3b)}, pr, bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_3b.items()}
        )
        out["4_3x2pt_beyond2pt"]["reg"] = reg_3b

        # 5a/5b. Full Unified: UNIONS 3x2pt + 3D Full-Shape P_ell(k) + Tomographic Beyond-2pt
        f_gb, sc_gb, reg_gb = _mock_fisher_for_subset("ggl_shear_b2pt", jac_mean, use_lw=use_lw)
        for tag, f3d, f3n in (("desi", f3d_desi, fs_names_desi), ("lsx", f3d_lsx, fs_names_lsx)):
            out[f"5_unified_{tag}"] = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
                param_set,
                {"mock_ggl_shear_b2pt": (ALL_MOCK_PARAMS, f_gb), f"3d_{tag}": (f3n, f3d)},
                pr,
                bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_gb.items()},
            )
            out[f"5_unified_{tag}"]["reg"] = reg_gb

        # Add derived f*sigma8(0.52) to every entry
        for k, res_k in out.items():
            res_k["fsigma8"] = compute_fsigma8_sigma(res_k["params"], np.array(res_k["param_cov"]), z_eff=0.52)
        return out

    print("[AGG 3/4] Running LCDM, extended w0CDM+m_nu, n_deriv convergence, and Balrog audits...")
    lcdm_hl = _run_suite(LCDM_PARAMS, use_lw=False, n_balrog_tiles=30.0)
    lcdm_lw = _run_suite(LCDM_PARAMS, use_lw=True, n_balrog_tiles=30.0)
    ext_hl = _run_suite(EXT_PARAMS, use_lw=False, n_balrog_tiles=30.0)
    ext_lw = _run_suite(EXT_PARAMS, use_lw=True, n_balrog_tiles=30.0)

    # Caveat 2: n_deriv convergence across [12, 18, 24, 32, 40]
    nd_grid = [n for n in (12, 18, 24, 32, 40) if n <= n_deriv_tot]
    if n_deriv_tot not in nd_grid:
        nd_grid.append(n_deriv_tot)
    nd_conv = {"n_deriv_grid": nd_grid, "fom_gain_b2pt_vs_2pt": {}, "fom_gain_unified_vs_2pt": {}, "sigma_s8_unified": {}, "sigma_om_unified": {}}
    pr30 = _priors_with_balrog(30.0, include_ext=False)
    for nd in nd_grid:
        j_nd = np.mean(deriv_jacs[:nd], axis=0)
        f_sh_n, _, _ = _mock_fisher_for_subset("shear_2pt", j_nd, use_lw=False)
        f_3b_n, _, _ = _mock_fisher_for_subset("3x2pt_b2pt", j_nd, use_lw=False)
        f_gb_n, _, _ = _mock_fisher_for_subset("ggl_shear_b2pt", j_nd, use_lw=False)
        r_sh = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher([p for p in LCDM_PARAMS if p not in ("b1_0", "b1_1")], {"m": (ALL_MOCK_PARAMS, f_sh_n)}, pr30)
        r_3b = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_3b_n)}, pr30)
        r_un = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_gb_n), "3d": (fs_names_desi, f3d_desi)}, pr30)
        nd_conv["fom_gain_b2pt_vs_2pt"][str(nd)] = float(r_3b["fom_s8_om"] / r_sh["fom_s8_om"])
        nd_conv["fom_gain_unified_vs_2pt"][str(nd)] = float(r_un["fom_s8_om"] / r_sh["fom_s8_om"])
        nd_conv["sigma_s8_unified"][str(nd)] = float(r_un["sigmas"]["S_8"])
        nd_conv["sigma_om_unified"][str(nd)] = float(r_un["sigmas"]["Omega_m"])

    # Caveat 3: Balrog crowding audit (Benchmark vs Empirical 18-tile sign)
    # Unmitigated: ignores crowding completely -> full shift delta_d hits cosmology.
    # Calibrated forward-model (18/30-tile Balrog prior centered at calibrated (c_m, c_n)):
    #   exact 2-param model absorbs delta_d_exact cleanly (0.00 sigma);
    #   ONLY nonlinear misspecification residual (delta_d_nl - delta_d_exact) leaks into cosmology!
    p_no_crowd = tuple(p for p in LCDM_PARAMS if p not in ("c_m", "c_n"))
    f_3b, sc_3b, _ = _mock_fisher_for_subset("3x2pt_b2pt", jac_mean, use_lw=False)
    f_gb, sc_gb, _ = _mock_fisher_for_subset("ggl_shear_b2pt", jac_mean, use_lw=False)

    idx_3b = PROBE_INDICES["3x2pt_b2pt"]
    prec_3b, _ = invert_mock_cov(pm_mocks[:, idx_3b], use_shrinkage=False)
    j_3b = jac_mean[idx_3b, :]
    idx_gb = PROBE_INDICES["ggl_shear_b2pt"]
    prec_gb, _ = invert_mock_cov(pm_mocks[:, idx_gb], use_shrinkage=False)
    j_gb = jac_mean[idx_gb, :]

    resid_shifts = {
        "bench_exact": np.zeros_like(shifts_mean["bench_exact"]),
        "bench_nl": shifts_mean["bench_nl"] - shifts_mean["bench_exact"],
        "emp_exact": np.zeros_like(shifts_mean["emp_exact"]),
        "emp_nl": shifts_mean["emp_nl"] - shifts_mean["emp_exact"],
    }
    sc_3b_resid = {k: j_3b.T @ (prec_3b @ v[idx_3b]) for k, v in resid_shifts.items()}
    sc_gb_resid = {k: j_gb.T @ (prec_gb @ v[idx_gb]) for k, v in resid_shifts.items()}

    res_unmit = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        p_no_crowd, {"m": (ALL_MOCK_PARAMS, f_3b)}, BASE_PRIORS, bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_3b.items()}
    )
    res_18_b2 = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_3b)}, _priors_with_balrog(18.0), bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_3b_resid.items()}
    )
    res_18_uni = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_gb), "3d": (fs_names_desi, f3d_desi)}, _priors_with_balrog(18.0),
        bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_gb_resid.items()}
    )
    res_30_uni = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_gb), "3d": (fs_names_desi, f3d_desi)}, _priors_with_balrog(30.0),
        bias_blocks={k: (ALL_MOCK_PARAMS, v) for k, v in sc_gb_resid.items()}
    )
    res_free_b2 = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_3b)}, _priors_with_balrog(None)
    )
    res_free_uni = beyond2pt.compose_fullshape_3x2pt_beyond2pt_fisher(
        LCDM_PARAMS, {"m": (ALL_MOCK_PARAMS, f_gb), "3d": (fs_names_desi, f3d_desi)}, _priors_with_balrog(None)
    )

    balrog_audit = {
        "benchmark_injection": CROWDING_BENCHMARK,
        "empirical_injection": CROWDING_EMPIRICAL,
        "unmitigated_b2pt": {k: v["delta_over_sigma"] for k, v in res_unmit["biases"].items()},
        "balrog_18tiles_b2pt": {k: v["delta_over_sigma"] for k, v in res_18_b2["biases"].items()},
        "unified_18tiles": {k: v["delta_over_sigma"] for k, v in res_18_uni["biases"].items()},
        "unified_30tiles": {k: v["delta_over_sigma"] for k, v in res_30_uni["biases"].items()},
    }

    self_cal_audit = {
        "3x2pt": lcdm_hl["2_3x2pt"]["sigmas"],
        "3x2pt_desi": lcdm_hl["3_3x2pt_fullshape_desi"]["sigmas"],
        "3x2pt_b2pt": lcdm_hl["4_3x2pt_beyond2pt"]["sigmas"],
        "unified_desi": lcdm_hl["5_unified_desi"]["sigmas"],
        "3x2pt_b2pt_free_cm": {**res_free_b2["sigmas"], "fom_s8_om": res_free_b2["fom_s8_om"]},
        "unified_desi_free_cm": {**res_free_uni["sigmas"], "fom_s8_om": res_free_uni["fom_s8_om"]},
    }

    results = {
        "config": {
            "blinding": "STRICTLY MOCK/SIMULATION-BASED (ZERO REAL GALAXY SHEAR READ OR PLOTTED)",
            "area_unions_deg2": area_unions,
            "area_overlap_deg2": area_overlap,
            "n_mocks_pm": n_mocks_tot,
            "n_deriv_crn": n_deriv_tot,
            "n_shells": int(len(prep["chi_edges_full"]) - 1),
            "chi_max_mpc": float(prep["chi_edges_full"][-1]),
            "z_max_full": float(prep["z_max_full"]),
            "z_max_w4": float(prep["z_max_w4"]),
            "z_src_means": [float(x) for x in prep["z_src_means"]],
            "z_lens_means": [float(x) for x in prep["z_lens_means"]],
            "balrog_cal": balrog_cal,
            "fullshape_desi": meta_desi,
            "fullshape_lsx": meta_lsx,
        },
        "highz_closure": {
            "pm_over_spectra_z182": spectra_ratio_full,
            "pm_over_spectra_z115": spectra_ratio_w4,
        },
        "nderiv_convergence": nd_conv,
        "balrog_crowding_audit": balrog_audit,
        "self_calibration_audit": self_cal_audit,
        "lcdm_forecasts_hl": lcdm_hl,
        "lcdm_forecasts_lw": lcdm_lw,
        "ext_w0_mnu_forecasts_hl": ext_hl,
        "ext_w0_mnu_forecasts_lw": ext_lw,
    }

    print("[AGG 4/4] Generating publication figures and writing JSON...")
    fig_paths = make_figures(results, args.fig_dir)
    results["figures"] = fig_paths
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print crisp headline summary
    f0 = lcdm_hl["1_shear_2pt"]["fom_s8_om"]
    print("\n=== RIVER 3 WAVE 5 HEADLINE SUMMARY (LCDM, Hartlap, 30-tile Balrog prior) ===")
    for k in ("1_shear_2pt", "2_3x2pt", "3_3x2pt_fullshape_lsx", "3_3x2pt_fullshape_desi", "4_3x2pt_beyond2pt", "5_unified_lsx", "5_unified_desi"):
        r = lcdm_hl[k]
        print(
            f"  {k:24s}: FoM={r['fom_s8_om']:8.1f} ({r['fom_s8_om']/f0:5.2f}x) | "
            f"sig(S8)={r['sigmas']['S_8']:.4f} | sig(Om)={r['sigmas']['Omega_m']:.4f} | "
            f"sig(AIA)={r['sigmas']['A_IA']:.3f}"
        )
    print(f"AGGREGATE DONE in {time.time() - t0:.1f}s -> {args.out_json}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("prep", "shard", "aggregate"), required=True)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=10)
    p.add_argument("--n-prep-mocks", type=int, default=6)
    p.add_argument("--n-mocks-shard", type=int, default=32)
    p.add_argument("--n-deriv-shard", type=int, default=4)
    p.add_argument("--nside", type=int, default=512)
    p.add_argument("--n-part", type=int, default=128)
    p.add_argument("--box-mpc", type=float, default=1200.0)
    p.add_argument("--n-shells", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--nthreads", type=int, default=24)
    p.add_argument("--shard-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--fig-dir", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "prep":
        run_prep(args)
    elif args.mode == "shard":
        run_shard(args)
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
