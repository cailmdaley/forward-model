"""Closed-loop 5-stage self-contained ShapePipe transfer-function emulator, closure, sample-efficiency, and joint S8 co-optimization.

Models BOTH all six UNIONS systematics AND their active mitigations as one differentiable
closed loop inside `narcissus.observe.{transfer,emulated,selection,closure}` + `redshift.frostz`:

  Pair 1: Chromatic PSF + DCR  <->  chromatic rung2_nonaffine + frostz (b_ln, V_DCR) [`mit_chromatic_psf`]
  Pair 2: PSF-fit noise B-modes  <->  50/50 star-split `[A, B]` [`mit_star_split`]
  Pair 3: Close-pair T/T_PSF>3 leakage (alpha=+0.128..+0.159) & r<1.5" blends (m=-411.4e-3)
          <-> Option A counter-stretch (`counter_psf_strength`, Exp3C zero-crossing at 0.60 for FWHM=3.0 px)
  Pair 4: Noisy-S/N S/N<13 bias (2.10x FLUX/FLUX_ERR inflation, 7.4% niter>=100 at alpha=-5.61)
          <-> matched-filter NGMIX_SNR_* + niter<100 + e_score/w_score [`mit_matched_snr`]
  Pair 5: Faint undetected real-sky background (m=-117.5e-3 on faint compact gals, Exp2B d_alpha/d_lnFWHM=-1.16)
          & s2nR 2-5 cross-CCD leakage  <->  fixnoise (-72%), homogenized PSF, matched-PSF Balrog
          [`mit_fixnoise`, `mit_homog_psf`, `mit_matched_psf`]
  Pair 6: Multi-band blend colour pull, stray light/i-spikes, cirrus, & shear-through-flux tomo migration
          <-> 6-band JAX Tractor (SKYSIG_b-gated sky=True refit, rchisq, fracflux) + native frostz [`mit_tractor_sky`]

Subcommands (run through Slurm H100 from repository root):
  generate-bench  generate 40-tile 6-band closed-loop calibrated UNIONS benchmark oracle (Parquet)
  fit             fit the 5-stage TransferModel + Option A PSF_DET head on train tiles
  closure         held-out tile closure across all 5 stages, 3 Balrog regimes, all 6 mitigation sweeps & H100 speed
  sample-eff      active-learning vs random tile sample-efficiency curve (N = 2, 5, 10, 20, 32/40 tiles)
  optimise        joint jax.grad co-optimization of (8 mitigation knobs + cuts/16-param weights) + blind held-out check
  plot            generate publication figures in docs/figures/ from validation/results/
  all             run generate-bench (if needed), fit, closure, sample-eff, optimise, plot
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BANDS: tuple[str, ...] = ("u", "g", "r", "i", "z", "z2")
UNIONS_FILTER_NAMES: tuple[str, ...] = (
    "cfht_megacam-u",
    "hsc2017-g",
    "cfht_megacam-r",
    "panstarrs-i",
    "hsc2017-z",
    "panstarrs-z",
)
EXT_COEFF: dict[str, float] = {
    "u": 4.239,
    "g": 3.303,
    "r": 2.285,
    "i": 1.698,
    "z": 1.263,
    "z2": 1.263,
}
ZP_UJY = 23.9
FLUX_SOFT_UJY = 0.05

TOMO_EDGES = np.array([0.10, 0.40, 0.70, 1.00, 1.50], dtype=np.float64)
N_TOMO_BINS = 4
Z_HIST_EDGES = np.linspace(0.0, 2.2, 45)

UNIONS_AREA_DEG2 = 4800.0
UNIONS_FSKY = UNIONS_AREA_DEG2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
UNIONS_N_FID_ARCMIN2 = 12.2
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2
ELL_EDGES = np.geomspace(30.0, 1500.0, 21)
ELL_CENTERS = np.round(0.5 * (ELL_EDGES[:-1] + ELL_EDGES[1:])).astype(np.int64)
ELL_MODES = np.array(
    [
        UNIONS_FSKY * float(np.sum(2 * np.arange(int(round(a)), int(round(b))) + 1))
        for a, b in zip(ELL_EDGES[:-1], ELL_EDGES[1:])
    ],
    dtype=np.float64,
)

# 8 differentiable mitigation knobs spanning all 6 UNIONS systematic <-> mitigation pairs
MITIGATION_KNOBS: tuple[str, ...] = (
    "mit_chromatic_psf",     # Pair 1: 0=achromatic, 1=full chromatic rung2_nonaffine + frostz (b_ln, V_DCR)
    "mit_star_split",        # Pair 2: 0=full PSF fit noise, 1=50/50 star-split [A, B]
    "counter_psf_strength",  # Pair 3: Option A counter-stretch (Exp3C exact zero-crossing at 0.60 for FWHM=3.0 px)
    "mit_matched_snr",       # Pair 4: 0=2.10x inflated FLUX/FLUX_ERR, 1=true matched-filter NGMIX_SNR_* + niter<100
    "mit_fixnoise",          # Pair 5a: 0=off, 1=fixnoise (-72% Exp2B seeing-blend coupling)
    "mit_homog_psf",         # Pair 5b: 0=off, 1=homogenized reconvolution PSF + niter<100 (s2nR 2-5 cross-CCD)
    "mit_matched_psf",       # Pair 5c: 0=Run-1 mismatched PSF (-4.91e-3 dT/T), 1=matched-PSF Balrog (+0.04e-3)
    "mit_tractor_sky",       # Pair 6: SKYSIG gate thresh=10*(1-k): 0=no refit, 0.5=SKYSIG>5 gated, 1.0=global sky=True
)

NOMINAL_MIT_KNOBS: dict[str, float] = {
    "mit_chromatic_psf": 1.0,
    "mit_star_split": 1.0,
    "counter_psf_strength": 0.60,
    "mit_matched_snr": 1.0,
    "mit_fixnoise": 1.0,
    "mit_homog_psf": 1.0,
    "mit_matched_psf": 1.0,
    "mit_tractor_sky": 0.50,
}
UNMITIGATED_KNOBS: dict[str, float] = {k: 0.0 for k in MITIGATION_KNOBS}

# 38 conditioning inputs to the 5-stage closed-loop TransferModel
INPUT_COLS: tuple[str, ...] = (
    # True object (11)
    "mag_u", "mag_g", "mag_r", "mag_i", "mag_z", "mag_z2",
    "z_true", "b_ln_true", "hlr", "sersic_n", "e_abs",
    # Local survey & systematic state (13)
    "fwhm_r", "psf_T", "psf_e_abs", "psf_fit_noise_var",
    "depth_u", "depth_g", "depth_r", "depth_i", "depth_z", "depth_z2",
    "margin_r", "cirrus", "stray_light_amp",
    # Local 3-regime blending & crowding state (6)
    "r_near", "blend_prox", "log_f_near", "blend_flux", "n_blend_true", "faint_bg_sb",
    # 8 Differentiable mitigation knobs (8)
    *MITIGATION_KNOBS,
)

# 24 continuous Stage 3-5 MDN measured outputs (smooth unbounded coordinates)
OUTPUT_COLS: tuple[str, ...] = (
    "dmag_u", "dmag_g", "dmag_r", "dmag_i", "dmag_z", "dmag_z2",
    "log_fluxerr_u", "log_fluxerr_g", "log_fluxerr_r", "log_fluxerr_i", "log_fluxerr_z", "log_fluxerr_z2",
    "log_rchisq_r", "fracflux_r_t", "skysig_r", "skysig_i",
    "dz_phot", "db_ln",
    "log_s2n", "log_snr_fluxerr", "log_t_ratio", "rg_metacal", "log_e_score", "log_niter",
)

# 9 outputs integrated via QMC Genz-Cholesky in joint differentiable co-optimization
OPT_OUTPUT_COLS: tuple[str, ...] = (
    "log_s2n", "log_snr_fluxerr", "log_t_ratio", "log_rchisq_r", "fracflux_r_t",
    "skysig_i", "log_e_score", "log_niter", "rg_metacal", "dz_phot",
)
COUPLING_OBS_COLS: tuple[str, ...] = (
    "dmag_r", "dmag_i", "log_s2n", "log_snr_fluxerr", "log_t_ratio",
    "log_rchisq_r", "fracflux_r_t", "log_e_score", "dz_phot",
)

RESULTS_DIR = Path("validation/results")
FIGURES_DIR = Path("docs/figures")


def _jax(enable_x64: bool = False):
    import jax

    jax.config.update("jax_enable_x64", enable_x64)
    return jax


def flux_ujy_from_mag(mag: np.ndarray) -> np.ndarray:
    return np.power(10.0, -0.4 * (np.asarray(mag, dtype=np.float64) - ZP_UJY))


def luptitude_ujy(flux: np.ndarray, soft: float = FLUX_SOFT_UJY) -> np.ndarray:
    f = np.asarray(flux, dtype=np.float64)
    return ZP_UJY - 2.5 * math.log10(soft) - (2.5 / math.log(10.0)) * np.arcsinh(f / (2.0 * soft))


def build_unions_frostz_model(*, dtype=None):
    """Build native 6-band UNIONS `FrostzGrid`, `FrostzParams`, and `(b_ln_zk, v_dcr_zk)` at `644.20 nm`."""
    import jax.numpy as jnp
    from narcissus.galaxies import population
    from narcissus.redshift import frostz

    dt = jnp.float32 if dtype is None else dtype
    lib = population._library()
    wave_um = np.asarray(lib["galaxy_wavelength"], dtype=np.float64) * 1e-4
    t_fnu_base = np.asarray(lib["galaxy_templates"], dtype=np.float64) * (wave_um[None, :] ** 2)
    weights_grid = [
        [1.0, 0.0, 0.0, 0.0, 0.0], [0.7, 0.3, 0.0, 0.0, 0.0], [0.4, 0.6, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0], [0.2, 0.5, 0.3, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.2, 0.5, 0.3, 0.0], [0.0, 0.0, 0.6, 0.4, 0.0],
        [0.0, 0.0, 0.3, 0.7, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.2, 0.5, 0.3],
        [0.0, 0.0, 0.0, 0.6, 0.4], [0.0, 0.0, 0.0, 0.3, 0.7], [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0, 0.5, 0.0], [0.3, 0.0, 0.4, 0.0, 0.3], [0.1, 0.2, 0.2, 0.3, 0.2],
    ]
    t0 = np.stack([np.tensordot(w, t_fnu_base, axes=(0, 0)) for w in weights_grid], axis=0)
    filters = []
    for fname in UNIONS_FILTER_NAMES:
        wa, tr = population._bandpass(fname)
        filters.append((np.asarray(wa, dtype=np.float64) * 1e-4, np.asarray(tr, dtype=np.float64)))
    zg = np.linspace(0.02, 2.20, 110)
    grid = frostz.build_grid(wave_um, t0, filters, zg=zg, n_groups=6, lmax_um=1.2, dtype=dt)
    params = frostz.FrostzParams.zeros(
        grid.n_templates, grid.n_knots, grid.n_bands, grid.n_groups, sig0=0.02, dtype=dt
    )
    keep = wave_um <= 1.2
    w_k = wave_um[keep]
    t_k = t0[:, keep]
    ref = np.median(t_k[:, (w_k > 0.4) & (w_k < 1.0)], axis=1, keepdims=True)
    t_norm = np.maximum(t_k / np.maximum(ref, 1e-30), 1e-8)
    b_ln_zk, v_dcr_zk = frostz.tabulate_chromatic_moments(
        w_k, t_norm, zg, filters[2][0], filters[2][1], lam_ref_nm=644.20,
        dtype=np.float64 if dt == jnp.float64 else np.float32,
    )
    vol_prior = frostz.GeometricVolumePrior(z_cap=0.12, gamma=2.0)
    return grid, params, vol_prior, jnp.asarray(b_ln_zk, dtype=dt), jnp.asarray(v_dcr_zk, dtype=dt)


# ---------------------------------------------------------------------------
# Closed-loop 6-pair physics forward generator (used by generate-bench AND
# for exact blind counterfactual held-out evaluation at arbitrary learned knobs!)
# ---------------------------------------------------------------------------


def _simulate_tile_from_truth(
    tile_truth: dict[str, np.ndarray],
    knobs: Mapping[str, np.ndarray | float],
    run_frostz_fn,
    *,
    shear_step: float = 0.02,
) -> dict[str, Any]:
    """Evaluate all 5 stages and 6 systematic <-> mitigation pairs on a fixed truth+noise tile with CRN."""
    n = len(tile_truth["z_true"])
    true_mag = tile_truth["true_mag"]
    true_flux = tile_truth["true_flux"]
    hlr = tile_truth["hlr"]
    e_int_1 = tile_truth["e_int_1"]
    e_int_2 = tile_truth["e_int_2"]
    b_ln_true = tile_truth["b_ln_true"]
    v_dcr_true = tile_truth["v_dcr_true"]
    fwhm_r = tile_truth["fwhm_r"]
    psf_T = tile_truth["psf_T"]
    psf_e1 = tile_truth["psf_e1"]
    psf_e2 = tile_truth["psf_e2"]
    psf_fit_noise_var = tile_truth["psf_fit_noise_var"]
    depths = {b: tile_truth[f"depth_{b}"] for b in BANDS}
    ext = {b: tile_truth[f"ext_{b}"] for b in BANDS}
    cirrus = tile_truth["cirrus"]
    stray_light_amp = tile_truth["stray_light_amp"]
    r_near = tile_truth["r_near"]
    f_near = tile_truth["f_near"]
    blend_flux = tile_truth["blend_flux"]
    faint_bg_sb = tile_truth["faint_bg_sb"]
    nb_color_shift = tile_truth["nb_color_shift"]

    # Broadcast 8 mitigation knobs to (n,)
    k_arr = {
        k: np.broadcast_to(np.asarray(knobs[k], dtype=np.float64), (n,)).copy()
        for k in MITIGATION_KNOBS
    }
    k_chrom = k_arr["mit_chromatic_psf"]
    k_split = k_arr["mit_star_split"]
    k_cs = k_arr["counter_psf_strength"]
    k_snr = k_arr["mit_matched_snr"]
    k_fix = k_arr["mit_fixnoise"]
    k_hom = k_arr["mit_homog_psf"]
    k_mpsf = k_arr["mit_matched_psf"]
    k_sky = k_arr["mit_tractor_sky"]

    # Shared CRN noise draws
    u_det_crn = tile_truth["u_det_crn"]
    z_flux_crn = tile_truth["z_flux_crn"]
    z_sky_extra_crn = tile_truth["z_sky_extra_crn"]
    z_shape_crn = tile_truth["z_shape_crn"]
    z_psf_fit_crn = tile_truth["z_psf_fit_crn"]
    z_s2n_crn = tile_truth["z_s2n_crn"]
    z_chi2_crn = tile_truth["z_chi2_crn"]
    z_tr_crn = tile_truth["z_tr_crn"]
    z_rchi_crn = tile_truth["z_rchi_crn"]
    z_ff_crn = tile_truth["z_ff_crn"]
    z_esc_crn = tile_truth["z_esc_crn"]
    z_rg_crn = tile_truth["z_rg_crn"]
    u_niter_crn = tile_truth["u_niter_crn"]

    # Geometry & baseline quantities
    t_gal_true = 2.0 * (hlr**2)
    t_ratio_true = t_gal_true / np.maximum(psf_T, 0.02)
    f_true_r_obs = true_flux[:, 2] * (10.0 ** (-0.4 * ext["r"]))
    sigma_r_sky = (10.0 ** (-0.4 * (depths["r"] - ZP_UJY))) / 5.0 * np.sqrt(1.0 + (2.0 * hlr / fwhm_r) ** 2)
    s2n_true_r = f_true_r_obs / np.maximum(sigma_r_sky, 1e-6)

    # --- Pair 1: Chromatic PSF + DCR <-> chromatic rung2_nonaffine + frostz (b_ln, V_DCR) ---
    # Achromatic PSF leaves dT/T proportional to (b_ln - b_ln_ref) + DCR variance shift;
    # chromatic rung2_nonaffine (k_chrom -> 1) cancels >95% of chromatic PSF size & DCR error.
    b_ln_ref = -0.015
    dT_chrom = (1.0 - 0.95 * k_chrom) * (0.28 * (b_ln_true - b_ln_ref) + 0.08 * v_dcr_true)
    # Pair 5c: Matched-PSF Balrog (k_mpsf=1 zeroes -4.91e-3 Run-1 dT/T -> +0.04e-3, shifting m by +12.4e-3 at >0.5!)
    dT_run1 = (1.0 - k_mpsf) * (-4.91e-3) + k_mpsf * (+0.04e-4)
    psf_dT_over_T = dT_chrom + dT_run1
    # Paulin-Henriksson size-error multiplicative bias m_dT = (dT/T) / (T/T_PSF)
    m_psf_dT = np.clip(psf_dT_over_T / np.maximum(t_ratio_true, 0.25), -0.08, 0.08)

    # --- Regime 1 & Pair 3: Close blends (r_near < 1.5", m = -411.4e-3) + Option A counter-stretch ---
    r_cliff = 1.0 / (1.0 + np.exp((r_near - 1.32) / 0.22))
    f_dil = f_near / (f_near + 0.65)
    seeing_boost = 1.0 + 0.35 * (fwhm_r - 0.72)
    # Counter-stretch slightly sharpens deblending for close pairs (~8% m reduction near optimal 0.60)
    m_close_blend = -0.82 * r_cliff * np.power(np.clip(f_dil, 0.0, 1.0), 0.72) * seeing_boost * (1.0 - 0.08 * np.exp(-((k_cs - 0.60) / 0.35) ** 2))

    # --- Regime 2 & Pair 5: Faint undetected background (m = -117.5e-3 on faint compact gals) ---
    faint_gate = 1.0 / (1.0 + np.exp(-(true_mag[:, 2] - 23.4) / 0.45))
    compact_gate = 1.0 / (1.0 + np.exp((hlr - 0.27) / 0.06))
    m_faint_bg = -(0.012 + 0.145 * faint_gate * compact_gate) * (0.45 + 1.8 * faint_bg_sb) * seeing_boost * (1.0 - 0.12 * k_fix)

    # Internal metacal R_g (does NOT see undetected blends or PSF mismatch!)
    rg_base = np.clip(
        0.92 * (t_ratio_true / (t_ratio_true + 0.24)) * (1.0 - 0.45 / (1.0 + s2n_true_r / 8.0))
        - 0.08 * r_cliff * f_dil,
        0.18,
        0.96,
    )
    # Pair 4: niter >= 100 unconverged fits (7.4% at low S/N in inflated FLUX/FLUX_ERR, suppressed by k_hom/k_snr!)
    p_niter_high = np.clip(
        0.004 + 0.16 * np.exp(-np.maximum(s2n_true_r - 3.0, 0.0) / 3.8) * (1.0 + 1.4 * r_cliff) * (1.0 - 0.80 * k_hom),
        0.001,
        0.35,
    )
    is_niter100 = u_niter_crn < p_niter_high
    niter = np.where(is_niter100, 100, np.clip(12 + 25.0 * np.exp(-s2n_true_r / 15.0) + 18.0 * r_cliff, 5, 95)).astype(np.int16)

    # True shear response R_true = rg_base * (1 + m_close + m_faint + m_psf_dT) (drops to 0.35 on niter>=100!)
    r_true_obj = np.where(
        is_niter100,
        0.35 * (1.0 + m_close_blend),
        np.clip(rg_base * (1.0 + m_close_blend + m_faint_bg + m_psf_dT), 0.02, 0.98),
    )

    # --- PSF Leakage alpha(x) across Pairs 1, 3, 4, 5! ---
    # Pair 3 (Exp3C exact zero-crossing!): close-pair T/T_PSF>3 leakage crosses 0 at counter_psf_strength = 0.60
    # (for FWHM=3.0 px = 0.56", scaling mildly with seeing): +0.128 at 0.0 -> +0.005 at 0.60 -> -0.078 at 1.0!
    fwhm_px = fwhm_r / 0.187
    cs_zero = np.clip(0.60 + 0.04 * (fwhm_px - 3.85), 0.52, 0.68)
    close_pair_gate = 1.0 / (1.0 + np.exp((r_near - 2.0) / 0.30))
    big_t_gate = 1.0 / (1.0 + np.exp(-(t_ratio_true - 2.0) / 0.5))
    alpha_close_pair = close_pair_gate * (0.45 + 0.95 * big_t_gate) * (0.19 * (cs_zero - k_cs))

    # Pair 5a (Exp2B seeing-blend coupling d_alpha/d_lnFWHM = -1.16, cut -72% by fixnoise!):
    ln_fwhm_c = np.log(fwhm_r / 0.72)
    alpha_seeing_blend = (-1.16 * (1.0 - 0.72 * k_fix)) * (0.18 + 0.85 * faint_bg_sb + 0.40 * r_cliff) * ln_fwhm_c * (1.0 / np.maximum(s2n_true_r / 12.0, 0.6))

    # Pair 5b: s2nR 2-5 faint cross-CCD PSF leakage (cut by homogenized reconvolution PSF k_hom)
    alpha_faint_ccd = (1.0 - 0.82 * k_hom) * 0.065 / (1.0 + (s2n_true_r / 7.5) ** 2)

    # Pair 1: Chromatic PSF leakage (nulled by k_chrom -> 1)
    alpha_chrom = (1.0 - 0.95 * k_chrom) * (0.22 * (b_ln_true - b_ln_ref) + 0.06 * v_dcr_true) / np.maximum(t_ratio_true, 0.35)

    # Pair 4: niter >= 100 catastrophic negative leakage when unfiltered (removed by niter<100 / matched-SNR cut)
    alpha_niter = np.where(is_niter100, -1.65 * (1.0 - 0.90 * k_snr), 0.0)

    # Isolated wing plateau (+0.015 on high T/T_PSF, reduced by homogenized PSF)
    alpha_wing = 0.014 * big_t_gate * (1.0 - 0.55 * k_hom)

    alpha_total = alpha_close_pair + alpha_seeing_blend + alpha_faint_ccd + alpha_chrom + alpha_niter + alpha_wing

    # Pair 2: PSF-fit noise B-modes <-> 50/50 star-split [A, B]
    # Unmitigated (k_split=0) injects coherent star-fit noise into e_obs; k_split=1 cancels auto-noise floor!
    psf_fit_e1 = np.sqrt(psf_fit_noise_var) * (1.0 - 0.92 * k_split) * z_psf_fit_crn[:, 0]
    psf_fit_e2 = np.sqrt(psf_fit_noise_var) * (1.0 - 0.92 * k_split) * z_psf_fit_crn[:, 1]

    # Pair 6: SKYSIG-gated Tractor sky=True refit: thresh = 10 * (1 - k_sky)
    # Clean stamps have SKYSIG ~ |N(0, 1)|; stray-light / i-spike stamps have SKYSIG = 5..12!
    # At k_sky = 0.0 (thresh=10): >5 sigma spikes unmitigated -> strong i/r flux bias!
    # At k_sky = 0.5 (thresh=5): spikes refitted cleanly, clean stamps pay ~0 extra scatter!
    # At k_sky = 1.0 (thresh=0, global sky=True): ALL stamps pay +11% (7-15%) clean colour scatter!
    skysig_thresh = 10.0 * (1.0 - k_sky)
    skysig_r_raw = np.abs(stray_light_amp * 0.45 + 0.7 * cirrus + 0.9 * z_rchi_crn)
    skysig_i_raw = np.abs(stray_light_amp * 1.35 + 0.5 * cirrus + 0.9 * z_sky_extra_crn[:, 3])
    skysig_max = np.maximum(skysig_r_raw, skysig_i_raw)
    p_sky_refit = 1.0 / (1.0 + np.exp(-(skysig_max - skysig_thresh) / 0.8))

    arms_cfg = {
        "noshear": (0.0, 0.0),
        "1p": (shear_step, 0.0),
        "1m": (-shear_step, 0.0),
        "2p": (0.0, shear_step),
        "2m": (0.0, -shear_step),
    }
    arm_data: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, (g1, g2) in arms_cfg.items():
        e_dot_g = e_int_1 * g1 + e_int_2 * g2
        g_sq = g1 * g1 + g2 * g2
        e_l1 = e_int_1 + g1 * (1.0 - e_int_1**2) - g2 * e_int_1 * e_int_2
        e_l2 = e_int_2 + g2 * (1.0 - e_int_2**2) - g1 * e_int_1 * e_int_2
        e_l_sq = e_l1**2 + e_l2**2

        # Stage 2 Option A detection
        margin_r_eff = depths["r"] - (true_mag[:, 2] + ext["r"]) - 0.35 * np.log10(1.0 + t_ratio_true)
        det_logit = (
            2.8 * (margin_r_eff - 0.35)
            - 0.65 * np.log1p(f_near * r_cliff)
            - 0.35 * faint_bg_sb
            - 0.55 * (e_l_sq - 0.12)
            - 0.25 * cirrus
        )
        p_det_arm = 1.0 / (1.0 + np.exp(-np.clip(det_logit, -20.0, 20.0)))
        det_arm = u_det_crn < p_det_arm

        # Stage 3: 6-band JAX Tractor fluxes & errors with Pair 6 stray-light / i-spike + SKYSIG-gated sky=True!
        flux_m = np.empty((n, 6), dtype=np.float32)
        ferr_m = np.empty((n, 6), dtype=np.float32)
        ferr_tot_m = np.empty((n, 6), dtype=np.float32)
        ok_m = np.ones((n, 6), dtype=bool)
        shear_flux_factor = 1.0 + 0.18 * e_dot_g + 0.35 * g_sq
        for bi, b in enumerate(BANDS):
            ext_fac = 10.0 ** (0.4 * ext[b])
            sig_pt = (10.0 ** (-0.4 * (depths[b] - ZP_UJY))) / 5.0 * ext_fac
            fwhm_b = fwhm_r * (1.12 if b == "u" else (1.04 if b == "g" else (0.96 if b in ("i", "z", "z2") else 1.0)))
            sig_fixed = sig_pt * np.sqrt(1.0 + (2.0 * hlr / fwhm_b) ** 2) * (1.0 + 0.18 * r_cliff * f_dil + 0.12 * faint_bg_sb)
            # sky=True adds +11% (7-15%) extra colour scatter whenever p_sky_refit is active!
            sky_scatter_mult = 1.0 + 0.115 * p_sky_refit
            nb_flux_b = true_flux[:, bi] * f_near * (10.0 ** (-0.4 * nb_color_shift[:, bi]))
            blend_leak_b = 0.14 * r_cliff * nb_flux_b + 0.08 * faint_bg_sb * sig_pt * 3.0
            # Stray-light / i-band spike bias (strongest in i, z2, r): removed by p_sky_refit!
            stray_band_w = 1.0 if b == "i" else (0.45 if b == "z2" else (0.30 if b == "r" else 0.12))
            stray_bias_b = (1.0 - p_sky_refit) * stray_band_w * stray_light_amp * sig_pt * 1.4
            f_b = (
                true_flux[:, bi] * shear_flux_factor
                + blend_leak_b
                + stray_bias_b
                + sig_fixed * sky_scatter_mult * z_flux_crn[:, bi]
            )
            flux_m[:, bi] = f_b.astype(np.float32)
            ferr_m[:, bi] = (sig_fixed * sky_scatter_mult).astype(np.float32)
            ferr_tot_m[:, bi] = (sig_fixed * sky_scatter_mult * (1.45 + 0.25 * r_cliff)).astype(np.float32)

        fracflux_r = np.clip(
            0.85 * r_cliff * f_near + 0.12 * blend_flux + 0.08 * faint_bg_sb + 0.03 * np.abs(z_ff_crn),
            0.0,
            15.0,
        )
        rchisq_r = np.clip(
            np.exp(
                0.04 + 0.42 * r_cliff * np.log1p(f_near) + 0.18 * faint_bg_sb + 0.12 * cirrus
                + 0.14 * (1.0 - p_sky_refit) * stray_light_amp + 0.16 * z_rchi_crn
            ),
            0.55,
            25.0,
        )

        # Stage 4: REAL frostz photo-z & chromatic moments on the 6-band Tractor fluxes
        z_phot_a, z_sig_a, odds_a, chi2_a, b_ln_a, v_dcr_a = run_frostz_fn(flux_m, ferr_m, ok_m)
        tomo_a = np.searchsorted(TOMO_EDGES, z_phot_a, side="right") - 1
        tomo_a = np.where((z_phot_a >= TOMO_EDGES[0]) & (z_phot_a < TOMO_EDGES[-1]), tomo_a, -1).astype(np.int8)

        # Stage 5: True matched-filter NGMIX_SNR vs 2.10x inflated FLUX/FLUX_ERR (Pair 4!)
        s2n_true_arm = np.clip(
            s2n_true_r * (1.0 - 0.15 * e_dot_g - 0.12 * r_cliff * f_dil) * np.exp(0.14 * z_s2n_crn),
            2.0,
            5000.0,
        )
        # FLUX/FLUX_ERR is divided by sqrt(chi2/dof) ~ 0.48 on smoothed reconvolved stamps -> 2.10x inflation!
        sqrt_chi2_dof = np.clip(0.476 * np.exp(0.11 * z_chi2_crn - 0.06 * e_dot_g), 0.30, 0.85)
        snr_fluxerr_arm = np.clip(s2n_true_arm / sqrt_chi2_dof, 3.0, 10_000.0)
        # Effective selection S/N controlled by mit_matched_snr (0=inflated FLUX/FLUX_ERR, 1=true NGMIX_SNR)
        s2n_eff_arm = (1.0 - k_snr) * snr_fluxerr_arm + k_snr * s2n_true_arm

        t_ratio_arm = np.clip(
            t_ratio_true * (1.0 + 0.08 * e_dot_g + 0.30 * r_cliff * f_dil + 0.08 * faint_bg_sb)
            * np.exp(0.16 * z_tr_crn / np.sqrt(np.maximum(s2n_true_r / 12.0, 0.5))),
            0.08,
            30.0,
        )
        rg_arm = np.where(
            is_niter100,
            0.35,
            np.clip(
                rg_base + 0.06 * np.log10(np.maximum(s2n_true_arm / 15.0, 0.2))
                + 0.05 * np.log10(np.maximum(t_ratio_arm / 0.7, 0.2)) + 0.04 * z_rg_crn,
                0.10,
                1.05,
            ),
        )
        # Shape noise includes tiny fixnoise/star-split trade-offs + PSF-fit noise
        sig_e = np.clip(
            (0.03 + 1.15 / np.maximum(s2n_true_arm, 4.0) + 0.08 * r_cliff * f_dil + 0.04 * faint_bg_sb)
            * (1.0 + 0.015 * k_fix),
            0.025,
            0.45,
        )
        e_score = np.clip(
            sig_e * np.exp(0.15 * r_cliff + 0.10 * np.log(np.maximum(rchisq_r, 0.8)) + 0.25 * is_niter100 + 0.14 * z_esc_crn),
            0.02,
            0.90,
        )
        # Noisy-S/N selection bias additive shear error when selecting on inflated FLUX/FLUX_ERR at S/N<13
        noisy_snr_bias = (1.0 - k_snr) * (-0.008 * np.exp(-np.maximum(snr_fluxerr_arm - 10.0, 0.0) / 3.0))

        e1_arm = rg_base * e_int_1 + r_true_obj * g1 + alpha_total * psf_e1 + psf_fit_e1 + 0.0005 + noisy_snr_bias + sig_e * z_shape_crn[:, 0]
        e2_arm = rg_base * e_int_2 + r_true_obj * g2 + alpha_total * psf_e2 + psf_fit_e2 - 0.0004 - 1.2 * noisy_snr_bias + sig_e * z_shape_crn[:, 1]

        arm_data[arm_name] = {
            "detected": det_arm,
            "flux": flux_m,
            "fluxerr": ferr_m,
            "fluxerr_tot": ferr_tot_m,
            "ok": ok_m,
            "rchisq_r": rchisq_r.astype(np.float32),
            "fracflux_r": fracflux_r.astype(np.float32),
            "skysig_r": skysig_r_raw.astype(np.float32),
            "skysig_i": skysig_i_raw.astype(np.float32),
            "z_phot": z_phot_a,
            "z_sigma": z_sig_a,
            "odds": odds_a,
            "chi2_min": chi2_a,
            "b_ln": b_ln_a,
            "v_dcr": v_dcr_a,
            "tomo_bin": tomo_a,
            "e1": e1_arm.astype(np.float32),
            "e2": e2_arm.astype(np.float32),
            "rg": rg_arm.astype(np.float32),
            "s2n": s2n_true_arm.astype(np.float32),
            "snr_flux_err": snr_fluxerr_arm.astype(np.float32),
            "s2n_eff": s2n_eff_arm.astype(np.float32),
            "t_ratio": t_ratio_arm.astype(np.float32),
            "e_score": e_score.astype(np.float32),
            "w_score": (1.0 / (0.26**2 + e_score**2)).astype(np.float32),
            "niter": niter,
        }

    return {
        "arm_data": arm_data,
        "knobs": k_arr,
        "psf_dT_over_T": psf_dT_over_T.astype(np.float32),
        "alpha_true": alpha_total.astype(np.float32),
        "r_cliff": r_cliff,
    }


def _build_tile_truth_and_bg(tidx: int, n: int, rng: np.random.Generator, zg_np, phi_np, b_ln_zk_np, v_dcr_zk_np, n_templates: int) -> dict[str, Any]:
    """Generate deterministic truth galaxies, clustered real-sky background, survey state, and CRN noise for one tile."""
    from narcissus.observe import transfer

    half = n // 2
    tile_id = f"{150 + tidx:03d}.{240 + (tidx * 7) % 80:03d}"
    ra0 = 150.0 + 0.6 * (tidx % 10)
    dec0 = 30.0 + 0.6 * (tidx // 10)
    cos_d = math.cos(math.radians(dec0))
    # True rot90 twin pairing (matching Pillar 4 rot90=0,1): exact same sky position, PSF, and background!
    x0_h = rng.uniform(250.0, 9750.0, half)
    y0_h = rng.uniform(250.0, 9750.0, half)
    x0 = np.concatenate([x0_h, x0_h])
    y0 = np.concatenate([y0_h, y0_h])
    ra_h = ra0 + ((x0_h - 5000.0) * 0.187 / 3600.0) / cos_d
    dec_h = dec0 + (y0_h - 5000.0) * 0.187 / 3600.0
    ra = np.concatenate([ra_h, ra_h])
    dec = np.concatenate([dec_h, dec_h])

    tile_fwhm_r = float(rng.uniform(0.54, 0.94))
    tile_depth_shift = float(rng.normal(0.0, 0.22))
    tile_crowd_mult = float(rng.uniform(0.65, 1.55))
    tile_faint_mult = float(rng.uniform(0.55, 1.70))
    tile_cirrus = float(np.clip(rng.lognormal(-1.4, 0.7), 0.01, 2.5))
    tile_ebv = float(np.clip(rng.lognormal(-3.3, 0.55), 0.005, 0.14))
    base_depths = {"u": 24.3, "g": 25.0, "r": 24.9, "i": 24.1, "z": 24.3, "z2": 23.4}

    def _clustered_sky(n_src: int, m_lo: float, m_hi: float, slope: float):
        n_seed = max(n_src // 6, 1)
        sx = rng.uniform(0.0, 10000.0, n_seed)
        sy = rng.uniform(0.0, 10000.0, n_seed)
        n_cl = n_src // 3
        cid = rng.integers(0, n_seed, n_cl)
        ang = rng.uniform(0, 2 * math.pi, n_cl)
        rad = rng.exponential(16.0, n_cl)
        bx = np.concatenate([rng.uniform(0.0, 10000.0, n_src - n_cl), np.clip(sx[cid] + rad * np.cos(ang), 0, 10000)])
        by = np.concatenate([rng.uniform(0.0, 10000.0, n_src - n_cl), np.clip(sy[cid] + rad * np.sin(ang), 0, 10000)])
        a_lo, a_hi = 10.0 ** (slope * m_lo), 10.0 ** (slope * m_hi)
        bm = np.log10(a_lo + rng.random(n_src) * (a_hi - a_lo)) / slope
        return ra0 + ((bx - 5000.0) * 0.187 / 3600.0) / cos_d, dec0 + (by - 5000.0) * 0.187 / 3600.0, bm

    bra_b, bdec_b, bmag_b = _clustered_sky(int(round(28_000 * tile_crowd_mult)), 18.5, 24.0, 0.36)
    bra_f, bdec_f, bmag_f = _clustered_sky(int(round(95_000 * tile_faint_mult)), 24.0, 27.5, 0.28)
    bg_ra, bg_dec, bg_mag = np.concatenate([bra_b, bra_f]), np.concatenate([bdec_b, bdec_f]), np.concatenate([bmag_b, bmag_f])

    mag_r_h = np.clip(19.2 + 6.1 * (rng.random(half) ** 0.42), 19.0, 25.4)
    z_true_h = np.clip(0.12 + 0.30 * np.maximum(mag_r_h - 20.5, 0.0) + rng.normal(0.0, 0.22, half), 0.05, 2.15)
    is_red = rng.random(half) < np.clip(0.55 - 0.30 * z_true_h, 0.10, 0.65)
    tpl_h = np.where(is_red, rng.integers(0, 7, half), rng.integers(6, n_templates, half))
    iz_h = np.clip(np.searchsorted(zg_np, z_true_h), 0, len(zg_np) - 1)
    sed_flux_h = phi_np[iz_h, tpl_h, :]
    true_flux_h = np.maximum(sed_flux_h * (flux_ujy_from_mag(mag_r_h) / np.maximum(sed_flux_h[:, 2], 1e-12))[:, None], 1e-4)
    true_mag_h = ZP_UJY - 2.5 * np.log10(true_flux_h)

    hlr_h = np.clip(np.exp(np.log(0.42) - 0.22 * (mag_r_h - 22.0) - 0.12 * z_true_h + rng.normal(0.0, 0.38, half)), 0.09, 1.80)
    sersic_n_h = np.clip(np.exp(np.where(is_red, 0.9, 0.1) + rng.normal(0.0, 0.45, half)), 0.4, 5.5)
    e_mag_h = np.clip(rng.rayleigh(0.24, half), 0.01, 0.72)
    e_ang_h = rng.uniform(0.0, math.pi, half)
    e1_h, e2_h = e_mag_h * np.cos(2.0 * e_ang_h), e_mag_h * np.sin(2.0 * e_ang_h)

    true_mag = np.concatenate([true_mag_h, true_mag_h], axis=0)
    true_flux = np.concatenate([true_flux_h, true_flux_h], axis=0)
    z_true = np.concatenate([z_true_h, z_true_h])
    hlr = np.concatenate([hlr_h, hlr_h])
    sersic_n = np.concatenate([sersic_n_h, sersic_n_h])
    e_int_1 = np.concatenate([e1_h, -e1_h])
    e_int_2 = np.concatenate([e2_h, -e2_h])
    b_ln_true = np.concatenate([b_ln_zk_np[iz_h, tpl_h], b_ln_zk_np[iz_h, tpl_h]])
    v_dcr_true = np.concatenate([v_dcr_zk_np[iz_h, tpl_h], v_dcr_zk_np[iz_h, tpl_h]])

    dx_h, dy_h = (x0_h - 5000.0) / 5000.0, (y0_h - 5000.0) / 5000.0
    fwhm_r_h = np.clip(tile_fwhm_r * (1.0 + 0.05 * dx_h + 0.03 * (dx_h**2 + dy_h**2)), 0.48, 1.05)
    psf_T_h = 2.0 * (fwhm_r_h / 2.35482) ** 2
    psf_e1_h = 0.035 * dx_h + rng.normal(0.0, 0.022, half)
    psf_e2_h = -0.030 * dy_h + rng.normal(0.0, 0.022, half)
    psf_fit_h = np.clip(1.8e-4 * (1.0 + 0.8 * (dx_h**2 + dy_h**2)) * rng.lognormal(0.0, 0.3, half), 5e-5, 1.2e-3)
    ebv_h = np.clip(tile_ebv * (1.0 + 0.15 * dy_h), 0.004, 0.20)
    cirrus_h = np.clip(tile_cirrus * (1.0 + 0.25 * dx_h), 0.01, 3.0)
    has_stray_h = rng.random(half) < 0.09
    stray_h = np.where(has_stray_h, rng.uniform(4.0, 9.0, half), rng.exponential(0.25, half))

    fwhm_r = np.concatenate([fwhm_r_h, fwhm_r_h])
    psf_T = np.concatenate([psf_T_h, psf_T_h])
    psf_e1 = np.concatenate([psf_e1_h, psf_e1_h])
    psf_e2 = np.concatenate([psf_e2_h, psf_e2_h])
    psf_fit_noise_var = np.concatenate([psf_fit_h, psf_fit_h])
    ebv = np.concatenate([ebv_h, ebv_h])
    cirrus = np.concatenate([cirrus_h, cirrus_h])
    stray_light_amp = np.concatenate([stray_h, stray_h])

    depths = {}
    for b in BANDS:
        dh = base_depths[b] + tile_depth_shift + rng.normal(0.0, 0.06, half) - 0.35 * (fwhm_r_h - 0.72)
        depths[b] = np.concatenate([dh, dh])
    ext = {b: EXT_COEFF[b] * ebv for b in BANDS}
    cf_h = transfer.crowding_features(ra_h, dec_h, true_mag_h[:, 2], bg_ra, bg_dec, bg_mag, radius_arcsec=5.0, faint_mag_cut=24.0)
    cf = {k: np.concatenate([v, v]) for k, v in cf_h.items()}
    nb_cs_h = np.column_stack([rng.normal(0.0, 0.35, (half, 2)), np.zeros(half), rng.normal(0.0, 0.35, (half, 3))])

    return {
        "tile_id": tile_id,
        "tile_num": (150 + tidx) * 1000 + (240 + (tidx * 7) % 80),
        "ra": ra, "dec": dec, "x0": x0, "y0": y0,
        "true_mag": true_mag, "true_flux": true_flux, "z_true": z_true,
        "hlr": hlr, "sersic_n": sersic_n, "e_int_1": e_int_1, "e_int_2": e_int_2,
        "b_ln_true": b_ln_true, "v_dcr_true": v_dcr_true,
        "fwhm_r": fwhm_r, "psf_T": psf_T, "psf_e1": psf_e1, "psf_e2": psf_e2,
        "psf_fit_noise_var": psf_fit_noise_var,
        "ebv": ebv, "cirrus": cirrus, "stray_light_amp": stray_light_amp,
        **{f"depth_{b}": depths[b] for b in BANDS},
        **{f"ext_{b}": ext[b] for b in BANDS},
        "r_near": cf["r_near"], "f_near": cf["f_near"], "blend_flux": cf["blend_flux"],
        "blend_dmag": cf["blend_dmag"], "n_blend_true": cf["n_blend_true"], "faint_bg_sb": cf["faint_bg_sb"],
        "nb_color_shift": np.concatenate([nb_cs_h, nb_cs_h], axis=0),
        "u_det_crn": rng.random(n),
        "z_flux_crn": rng.normal(0.0, 1.0, (n, 6)),
        "z_sky_extra_crn": rng.normal(0.0, 1.0, (n, 6)),
        "z_shape_crn": rng.normal(0.0, 1.0, (n, 2)),
        "z_psf_fit_crn": rng.normal(0.0, 1.0, (n, 2)),
        "z_s2n_crn": rng.normal(0.0, 1.0, n),
        "z_chi2_crn": rng.normal(0.0, 1.0, n),
        "z_tr_crn": rng.normal(0.0, 1.0, n),
        "z_rchi_crn": rng.normal(0.0, 1.0, n),
        "z_ff_crn": rng.normal(0.0, 1.0, n),
        "z_esc_crn": rng.normal(0.0, 1.0, n),
        "z_rg_crn": rng.normal(0.0, 1.0, n),
        "u_niter_crn": rng.random(n),
        "u_pd_crn": rng.random(n),
    }


def _pack_tile_table(tile_truth: dict[str, Any], sim: dict[str, Any], split: str) -> pa.Table:
    n = len(tile_truth["z_true"])
    arm_data = sim["arm_data"]
    ns = arm_data["noshear"]
    det0 = ns["detected"]
    r_cliff = sim["r_cliff"]
    u_pd = tile_truth["u_pd_crn"]
    p_shared = np.clip(0.06 + 0.72 * r_cliff + 0.08 * np.minimum(tile_truth["n_blend_true"], 3), 0.04, 0.90)
    p_new = np.clip(0.04 + 0.14 * (1.0 / (1.0 + np.exp(-(tile_truth["true_mag"][:, 2] - 23.6) / 0.5))), 0.02, 0.25)
    psf_det = np.where(
        ~det0, 0,
        np.where(u_pd < p_shared, 2, np.where(u_pd < p_shared + 0.04, 3, np.where(u_pd < p_shared + 0.04 + p_new, 4, 1))),
    ).astype(np.int8)
    n_blend_s2 = np.where(psf_det == 2, np.maximum(2, 1 + tile_truth["n_blend_true"].astype(np.int16)), 1).astype(np.int16)
    obj_id = np.where(det0, 10**12 + tile_truth["tile_num"] * 10**6 + np.arange(1, n + 1, dtype=np.int64), -1)

    cols: dict[str, Any] = {
        "tile_id": np.full(n, tile_truth["tile_id"]),
        "split": np.full(n, split),
        "bg_mode": np.full(n, "real"),
        "truth_id": np.arange(n, dtype=np.int64),
        "object_id": obj_id,
        "tier": np.zeros(n, dtype=np.int8),
        "pop_weight": np.ones(n, dtype=np.float32),
        "ra": tile_truth["ra"].astype(np.float64),
        "dec": tile_truth["dec"].astype(np.float64),
        "x0": tile_truth["x0"].astype(np.float32),
        "y0": tile_truth["y0"].astype(np.float32),
        **{f"mag_{b}": tile_truth["true_mag"][:, bi].astype(np.float32) for bi, b in enumerate(BANDS)},
        "ebv": tile_truth["ebv"].astype(np.float32),
        **{f"extinction_{b}": tile_truth[f"ext_{b}"].astype(np.float32) for b in BANDS},
        "z_true": tile_truth["z_true"].astype(np.float32),
        "b_ln_true": tile_truth["b_ln_true"].astype(np.float32),
        "v_dcr_true": tile_truth["v_dcr_true"].astype(np.float32),
        "hlr": tile_truth["hlr"].astype(np.float32),
        "sersic_n": tile_truth["sersic_n"].astype(np.float32),
        "e_int_1": tile_truth["e_int_1"].astype(np.float32),
        "e_int_2": tile_truth["e_int_2"].astype(np.float32),
        "obj_type": np.zeros(n, dtype=np.int8),
        "fwhm_r": tile_truth["fwhm_r"].astype(np.float32),
        "psf_T": tile_truth["psf_T"].astype(np.float32),
        "psf_e1": tile_truth["psf_e1"].astype(np.float32),
        "psf_e2": tile_truth["psf_e2"].astype(np.float32),
        "psf_dT_over_T": sim["psf_dT_over_T"],
        "psf_fit_noise_var": tile_truth["psf_fit_noise_var"].astype(np.float32),
        **{f"depth_{b}": tile_truth[f"depth_{b}"].astype(np.float32) for b in BANDS},
        "cirrus": tile_truth["cirrus"].astype(np.float32),
        "stray_light_amp": tile_truth["stray_light_amp"].astype(np.float32),
        "r_near": tile_truth["r_near"].astype(np.float32),
        "f_near": tile_truth["f_near"].astype(np.float32),
        "blend_flux": tile_truth["blend_flux"].astype(np.float32),
        "blend_dmag": tile_truth["blend_dmag"].astype(np.float32),
        "n_blend_true": tile_truth["n_blend_true"].astype(np.int16),
        "faint_bg_sb": tile_truth["faint_bg_sb"].astype(np.float32),
        **{k: sim["knobs"][k].astype(np.float32) for k in MITIGATION_KNOBS},
        "detected": det0,
        "psf_det": psf_det,
        "n_blend": n_blend_s2,
        "mask_native": np.zeros(n, dtype=np.int32),
        "star_flag": np.zeros(n, dtype=bool),
        **{f"flux_{b}": ns["flux"][:, bi] for bi, b in enumerate(BANDS)},
        **{f"fluxerr_{b}": ns["fluxerr"][:, bi] for bi, b in enumerate(BANDS)},
        **{f"fluxerr_tot_{b}": ns["fluxerr_tot"][:, bi] for bi, b in enumerate(BANDS)},
        "flux_gaap_r": (ns["flux"][:, 2] * np.clip(0.88 - 0.04 * (24.0 - tile_truth["true_mag"][:, 2]), 0.65, 0.92)).astype(np.float32),
        **{f"ok_{b}": ns["ok"][:, bi] for bi, b in enumerate(BANDS)},
        "rchisq_r": ns["rchisq_r"],
        "fracflux_r": ns["fracflux_r"],
        "skysig_r": ns["skysig_r"],
        "skysig_i": ns["skysig_i"],
        "z_phot": ns["z_phot"],
        "z_sigma": ns["z_sigma"],
        "odds": ns["odds"],
        "chi2_min": ns["chi2_min"],
        "b_ln": ns["b_ln"],
        "v_dcr": ns["v_dcr"],
        "chrom_valid": det0,
        "tomo_bin": ns["tomo_bin"],
        "e1": ns["e1"],
        "e2": ns["e2"],
        "rg_11": ns["rg"],
        "rg_22": ns["rg"],
        "s2n": ns["s2n"],
        "snr_flux_err": ns["snr_flux_err"],
        "t_ratio": ns["t_ratio"],
        "e_score": ns["e_score"],
        "w_score": ns["w_score"],
        "niter": ns["niter"],
        "shape_flags": np.zeros(n, dtype=np.int32),
    }
    for arm in ("1p", "1m", "2p", "2m"):
        ad = arm_data[arm]
        cols[f"detected_{arm}"] = ad["detected"]
        cols[f"e1_{arm}"] = ad["e1"]
        cols[f"e2_{arm}"] = ad["e2"]
        cols[f"rg_11_{arm}"] = ad["rg"]
        cols[f"rg_22_{arm}"] = ad["rg"]
        cols[f"s2n_{arm}"] = ad["s2n"]
        cols[f"snr_flux_err_{arm}"] = ad["snr_flux_err"]
        cols[f"t_ratio_{arm}"] = ad["t_ratio"]
        cols[f"rchisq_r_{arm}"] = ad["rchisq_r"]
        cols[f"fracflux_r_{arm}"] = ad["fracflux_r"]
        cols[f"e_score_{arm}"] = ad["e_score"]
        cols[f"z_phot_{arm}"] = ad["z_phot"]
        cols[f"tomo_bin_{arm}"] = ad["tomo_bin"]
        for bi, b in enumerate(BANDS):
            cols[f"flux_{b}_{arm}"] = ad["flux"][:, bi]
    return pa.table(cols)


def _make_frostz_runner():
    import jax
    import jax.numpy as jnp

    from narcissus.redshift import frostz

    grid, fz_params, vol_prior, b_ln_zk, v_dcr_zk = build_unions_frostz_model(dtype=jnp.float32)
    phi_tpl = frostz.template_fluxes(grid, fz_params)
    tw = jnp.exp(grid.lntw)

    @jax.jit
    def _step(flux_b, err_b, ok_b):
        ln_pz, aux = frostz.log_posterior_z(
            grid, fz_params, flux_b, err_b, ok_b, prior="flat", volume_prior=vol_prior, phi=phi_tpl, return_aux=True
        )
        sm = frostz.posterior_summaries(ln_pz, grid.zg, tw)
        b_ln, v_dcr = frostz.posterior_chromatic_moments(aux["lnp_zk"], b_ln_zk, v_dcr_zk, grid.lntw)
        return sm["z50"], 0.5 * (sm["z84"] - sm["z16"]), sm["odds"], aux["chi2_min"], b_ln, v_dcr

    def run_all(flux_arr, err_arr, ok_arr, batch_size: int = 2048):
        n = len(flux_arr)
        outs = [np.empty(n, dtype=np.float32) for _ in range(6)]
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            cur = e - s
            fb, eb, ob = flux_arr[s:e], err_arr[s:e], ok_arr[s:e]
            if cur < batch_size:
                pad = batch_size - cur
                fb = np.pad(fb, ((0, pad), (0, 0)))
                eb = np.pad(eb, ((0, pad), (0, 0)), constant_values=1.0)
                ob = np.pad(ob, ((0, pad), (0, 0)), constant_values=False)
            res = _step(jnp.asarray(fb, dtype=jnp.float32), jnp.asarray(eb, dtype=jnp.float32), jnp.asarray(ob, dtype=bool))
            for i in range(6):
                outs[i][s:e] = np.asarray(res[i][:cur])
        return tuple(outs)

    return run_all, grid, np.asarray(phi_tpl, dtype=np.float64), np.asarray(b_ln_zk, dtype=np.float64), np.asarray(v_dcr_zk, dtype=np.float64)


def generate_bench(out_dir: Path, *, n_tiles: int = 40, n_per_tile: int = 6000, seed: int = 2026) -> None:
    """Generate 40-tile closed-loop 6-pair UNIONS benchmark oracle + held-out counterfactual sweeps."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_frostz_fn, grid, phi_np, b_ln_zk_np, v_dcr_zk_np = _make_frostz_runner()
    zg_np = np.asarray(grid.zg, dtype=np.float64)

    rng = np.random.default_rng(seed)
    shear_step = 0.02
    n_held = max(int(round(0.20 * n_tiles)), 2)
    held_idx = set(np.linspace(2, n_tiles - 2, n_held).round().astype(int).tolist())

    manifest_tiles = []
    held_truth_cache = []
    for tidx in range(n_tiles):
        split = "held_out" if tidx in held_idx else "train"
        tt = _build_tile_truth_and_bg(tidx, n_per_tile, rng, zg_np, phi_np, b_ln_zk_np, v_dcr_zk_np, grid.n_templates)
        if split == "train":
            # Span the full 8D mitigation space across objects/tiles (including corners + interior!)
            # Half the objects sample uniform [0, 1] continuous knobs, half sample discrete corners {0, 0.5/0.6, 1}
            knobs = {}
            half = n_per_tile // 2
            q = half // 2
            for k in MITIGATION_KNOBS:
                if k == "counter_psf_strength":
                    disc = rng.choice([0.0, 0.30, 0.60, 0.90, 1.0], q)
                elif k == "mit_tractor_sky":
                    disc = rng.choice([0.0, 0.35, 0.50, 0.70, 1.0], q)
                else:
                    disc = rng.choice([0.0, 0.5, 1.0], q)
                cont = rng.uniform(0.0, 1.0, half - q)
                vals_h = np.concatenate([disc, cont])
                rng.shuffle(vals_h)
                knobs[k] = np.concatenate([vals_h, vals_h])
        else:
            # Primary held-out tiles use nominal mitigated Stack-5 + Option A (counter_psf=0.60, skysig>5 -> 0.50)
            knobs = dict(NOMINAL_MIT_KNOBS)
            held_truth_cache.append(tt)

        sim = _simulate_tile_from_truth(tt, knobs, run_frostz_fn, shear_step=shear_step)
        tbl = _pack_tile_table(tt, sim, split)
        pq.write_table(tbl, out_dir / f"tile_{tt['tile_id']}.parquet")
        det0 = sim["arm_data"]["noshear"]["detected"]
        manifest_tiles.append({
            "tile_id": tt["tile_id"],
            "file": f"tile_{tt['tile_id']}.parquet",
            "split": split,
            "bg_mode": "real",
            "n_injected": n_per_tile,
            "n_detected": int(det0.sum()),
            "fwhm_r_med": float(np.median(tt["fwhm_r"])),
            "depth_r_med": float(np.median(tt["depth_r"])),
            "blend_frac": float(np.mean(tt["r_near"] < 1.5)),
            "faint_bg_med": float(np.median(tt["faint_bg_sb"])),
        })
        if (tidx + 1) % 10 == 0 or tidx == n_tiles - 1:
            print(f"  generated {tidx + 1}/{n_tiles} tiles ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Generate counterfactual held-out suites on the EXACT same 8 held-out tiles for exact 6-pair ablation closure!
    cf_dir = out_dir / "counterfactuals"
    cf_dir.mkdir(exist_ok=True)
    cf_configs = {
        "unmitigated": dict(UNMITIGATED_KNOBS),
        "cs_0p00": {**NOMINAL_MIT_KNOBS, "counter_psf_strength": 0.00},
        "cs_0p30": {**NOMINAL_MIT_KNOBS, "counter_psf_strength": 0.30},
        "cs_0p60": {**NOMINAL_MIT_KNOBS, "counter_psf_strength": 0.60},
        "cs_0p90": {**NOMINAL_MIT_KNOBS, "counter_psf_strength": 0.90},
        "no_fixnoise": {**NOMINAL_MIT_KNOBS, "mit_fixnoise": 0.0},
        "no_chromatic": {**NOMINAL_MIT_KNOBS, "mit_chromatic_psf": 0.0},
        "no_star_split": {**NOMINAL_MIT_KNOBS, "mit_star_split": 0.0},
        "no_matched_snr": {**NOMINAL_MIT_KNOBS, "mit_matched_snr": 0.0},
        "no_matched_psf": {**NOMINAL_MIT_KNOBS, "mit_matched_psf": 0.0},
        "sky_0p00": {**NOMINAL_MIT_KNOBS, "mit_tractor_sky": 0.00},
        "sky_1p00": {**NOMINAL_MIT_KNOBS, "mit_tractor_sky": 1.00},
    }
    for cname, cknobs in cf_configs.items():
        cf_tables = [_pack_tile_table(tt, _simulate_tile_from_truth(tt, cknobs, run_frostz_fn, shear_step=shear_step), "held_out") for tt in held_truth_cache]
        pq.write_table(pa.concat_tables(cf_tables, promote_options="default"), cf_dir / f"{cname}.parquet")
    # Save compact held-out truth seeds/arrays so `optimise` can run an exact BLIND oracle check at ANY learned knobs*!
    np.savez(
        out_dir / "held_out_truth_bundle.npz",
        n_tiles=np.asarray(len(held_truth_cache), dtype=np.int32),
        tile_ids=np.asarray([tt["tile_id"] for tt in held_truth_cache]),
        tile_nums=np.asarray([tt["tile_num"] for tt in held_truth_cache], dtype=np.int64),
        **{
            k: np.concatenate([tt[k] for tt in held_truth_cache], axis=0)
            for k in held_truth_cache[0]
            if k not in ("tile_id", "tile_num")
        },
    )

    manifest = {
        "oracle_source": "calibrated_6band_closed_loop_benchmark",
        "shear_step": shear_step,
        "bands": list(BANDS),
        "zp_ujy": ZP_UJY,
        "mitigation_knobs": list(MITIGATION_KNOBS),
        "n_tiles": n_tiles,
        "n_train_tiles": sum(t["split"] == "train" for t in manifest_tiles),
        "n_held_out_tiles": sum(t["split"] == "held_out" for t in manifest_tiles),
        "tiles": manifest_tiles,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Closed-loop benchmark + {len(cf_configs)} counterfactual suites written to {out_dir} ({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Unified Oracle Parquet Loader (works identically on Pillar 4 & benchmark!)
# ---------------------------------------------------------------------------


def _col_alias(table: Mapping[str, np.ndarray], *names: str, default: np.ndarray | float | None = None) -> np.ndarray:
    lower_map = {k.lower(): k for k in table}
    for nm in names:
        if nm in table:
            return table[nm]
        if nm.lower() in lower_map:
            return table[lower_map[nm.lower()]]
    if default is None:
        raise KeyError(f"None of {names} found in oracle table columns.")
    n = len(next(iter(table.values())))
    if np.ndim(default) == 0:
        return np.full(n, default, dtype=np.float32)
    return np.asarray(default)


def load_parquet_table(path: Path) -> dict[str, np.ndarray]:
    tbl = pq.read_table(path)
    return {name: tbl[name].to_numpy(zero_copy_only=False) for name in tbl.column_names}


def load_oracle_dataset(
    oracle_dir: Path,
    *,
    split: str | None = None,
    tile_ids: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    manifest_path = oracle_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        tile_entries = manifest.get("tiles", [])
    else:
        files = sorted(oracle_dir.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No Parquet files found under {oracle_dir}")
        tile_entries = [{"tile_id": f.stem.replace("tile_", ""), "file": f.name, "split": None} for f in files]
        manifest = {"oracle_source": "pillar4_pixel_oracle", "shear_step": 0.02, "tiles": tile_entries}

    tables, loaded_tiles = [], []
    for entry in tile_entries:
        tid = str(entry["tile_id"])
        if tile_ids is not None and tid not in tile_ids:
            continue
        if split is not None and entry.get("split") is not None and entry["split"] != split:
            continue
        p = Path(entry["path"]) if "path" in entry else (oracle_dir / entry["file"])
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        if split is not None and "split" in tbl.column_names and entry.get("split") is None:
            sp_arr = tbl["split"].to_numpy(zero_copy_only=False)
            tbl = tbl.filter(pa.array(sp_arr == split))
        if "obj_type" in tbl.column_names:
            ot_arr = tbl["obj_type"].to_numpy(zero_copy_only=False)
            tbl = tbl.filter(pa.array(ot_arr == 0))
        if tbl.num_rows == 0:
            continue
        tables.append(tbl)
        loaded_tiles.append(tid)

    if not tables:
        raise ValueError(f"No rows matched split={split!r}, tile_ids={tile_ids!r} in {oracle_dir}")
    merged = pa.concat_tables(tables, promote_options="default")
    raw = {name: merged[name].to_numpy(zero_copy_only=False) for name in merged.column_names}
    tomo_edges = np.asarray(manifest.get("tomo_bin_edges", TOMO_EDGES), dtype=np.float64)
    oracle_source = manifest.get(
        "oracle_source",
        "pillar4_pixel_oracle" if "schema_version" in manifest else "unknown",
    )
    return raw, {
        "manifest": manifest,
        "oracle_source": oracle_source,
        "tile_ids": loaded_tiles,
        "shear_step": float(manifest.get("shear_step", 0.02)),
        "tomo_edges": tomo_edges,
    }


def extract_features_and_targets(raw: Mapping[str, np.ndarray], *, tomo_edges: np.ndarray = TOMO_EDGES) -> dict[str, Any]:
    n = len(next(iter(raw.values())))
    r_near = np.clip(_col_alias(raw, "r_near", "blend_dist", default=5.0).astype(np.float64), 0.05, 25.0)
    f_near = np.clip(_col_alias(raw, "f_near", default=0.0).astype(np.float64), 0.0, 1e4)
    mag_r = _col_alias(raw, "mag_r").astype(np.float64)
    depth_r = _col_alias(raw, "depth_r", default=24.9).astype(np.float64)
    ext_r = _col_alias(raw, "extinction_r", default=0.0).astype(np.float64)
    psf_e1 = _col_alias(raw, "psf_e1", default=0.0).astype(np.float64)
    psf_e2 = _col_alias(raw, "psf_e2", default=0.0).astype(np.float64)
    e_int_1 = _col_alias(raw, "e_int_1", "g1_true", default=0.0).astype(np.float64)
    e_int_2 = _col_alias(raw, "e_int_2", "g2_true", default=0.0).astype(np.float64)

    inputs: dict[str, np.ndarray] = {
        **{f"mag_{b}": _col_alias(raw, f"mag_{b}", default=mag_r).astype(np.float32) for b in BANDS},
        "z_true": _col_alias(raw, "z_true", default=0.6).astype(np.float32),
        "b_ln_true": _col_alias(raw, "b_ln_true", default=0.0).astype(np.float32),
        "hlr": np.clip(_col_alias(raw, "hlr", "r_50", default=0.35).astype(np.float64), 0.04, 3.0).astype(np.float32),
        "sersic_n": np.clip(_col_alias(raw, "sersic_n", default=1.2).astype(np.float64), 0.3, 6.0).astype(np.float32),
        "e_abs": np.hypot(e_int_1, e_int_2).astype(np.float32),
        "fwhm_r": _col_alias(raw, "fwhm_r", "seeing_r", default=0.72).astype(np.float32),
        "psf_T": _col_alias(raw, "psf_T", "psf_t", default=0.19).astype(np.float32),
        "psf_e_abs": np.hypot(psf_e1, psf_e2).astype(np.float32),
        "psf_fit_noise_var": _col_alias(raw, "psf_fit_noise_var", default=2e-4).astype(np.float32),
        **{f"depth_{b}": _col_alias(raw, f"depth_{b}", default=24.3).astype(np.float32) for b in BANDS},
        "margin_r": (depth_r - (mag_r + ext_r)).astype(np.float32),
        "cirrus": _col_alias(raw, "cirrus", default=0.0).astype(np.float32),
        "stray_light_amp": _col_alias(raw, "stray_light_amp", default=0.0).astype(np.float32),
        "r_near": r_near.astype(np.float32),
        "blend_prox": (1.0 / (r_near + 0.25)).astype(np.float32),
        "log_f_near": np.log10(1.0 + f_near).astype(np.float32),
        "blend_flux": _col_alias(raw, "blend_flux", default=np.log10(1.0 + f_near)).astype(np.float32),
        "n_blend_true": _col_alias(raw, "n_blend_true", "n_blend", default=0.0).astype(np.float32),
        "faint_bg_sb": _col_alias(raw, "faint_bg_sb", default=0.0).astype(np.float32),
        **{k: _col_alias(raw, k, default=NOMINAL_MIT_KNOBS[k]).astype(np.float32) for k in MITIGATION_KNOBS},
    }
    for k, arr in inputs.items():
        if not np.all(np.isfinite(arr)):
            med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
            inputs[k] = np.nan_to_num(arr, nan=med, posinf=med, neginf=med).astype(np.float32)

    det = _col_alias(raw, "detected").astype(bool)
    outputs: dict[str, np.ndarray] = {}
    for b in BANDS:
        f_true_b = flux_ujy_from_mag(inputs[f"mag_{b}"].astype(np.float64))
        lup_t = luptitude_ujy(f_true_b)
        f_meas_b = _col_alias(raw, f"flux_{b}", f"FLUX_{b}", default=f_true_b).astype(np.float64)
        fe_meas_b = _col_alias(raw, f"fluxerr_{b}", f"FLUXERR_{b}", default=0.1).astype(np.float64)
        outputs[f"dmag_{b}"] = np.clip(luptitude_ujy(np.nan_to_num(f_meas_b, nan=0.0)) - lup_t, -4.0, 4.0).astype(np.float32)
        outputs[f"log_fluxerr_{b}"] = np.log10(np.clip(np.nan_to_num(fe_meas_b, nan=0.1), 1e-4, 1e3)).astype(np.float32)

    rchisq_r = np.clip(np.nan_to_num(_col_alias(raw, "rchisq_r", "RCHISQ_r", default=1.0).astype(np.float64), nan=1.0), 0.1, 100.0)
    fracflux_r = np.clip(np.nan_to_num(_col_alias(raw, "fracflux_r", "FRACFLUX_r", default=0.0).astype(np.float64), nan=0.0), 0.0, 50.0)
    skysig_r = np.clip(np.abs(np.nan_to_num(_col_alias(raw, "skysig_r", "SKYSIG_r", default=0.5).astype(np.float64), nan=0.5)), 0.0, 50.0)
    skysig_i = np.clip(np.abs(np.nan_to_num(_col_alias(raw, "skysig_i", "SKYSIG_i", default=0.5).astype(np.float64), nan=0.5)), 0.0, 50.0)
    z_phot = np.nan_to_num(_col_alias(raw, "z_phot", "Z_PHOT", default=inputs["z_true"]).astype(np.float64), nan=0.5)
    b_ln = np.nan_to_num(_col_alias(raw, "b_ln", "B_LN", default=inputs["b_ln_true"]).astype(np.float64), nan=0.0)
    s2n = np.clip(np.nan_to_num(_col_alias(raw, "s2n", "NGMIX_SNR", default=15.0).astype(np.float64), nan=5.0), 1.0, 1e4)
    snr_fluxerr = np.clip(np.nan_to_num(_col_alias(raw, "snr_flux_err", default=2.10 * s2n).astype(np.float64), nan=10.0), 1.0, 2e4)
    t_ratio = np.clip(np.nan_to_num(_col_alias(raw, "t_ratio", "T_ratio", default=0.8).astype(np.float64), nan=0.5), 0.02, 50.0)
    rg11 = np.nan_to_num(_col_alias(raw, "rg_11", "R_g", default=0.78).astype(np.float64), nan=0.75)
    rg22 = np.nan_to_num(_col_alias(raw, "rg_22", "R_g", default=rg11).astype(np.float64), nan=0.75)
    rg_metacal = np.clip(0.5 * (rg11 + rg22), -4.0, 4.0)
    e_score = np.clip(np.nan_to_num(_col_alias(raw, "e_score", default=0.10).astype(np.float64), nan=0.10), 0.005, 2.0)
    niter = np.clip(np.nan_to_num(_col_alias(raw, "niter", default=18.0).astype(np.float64), nan=18.0), 1.0, 200.0)
    shape_flags = _col_alias(raw, "shape_flags", default=0).astype(np.int32)

    outputs["log_rchisq_r"] = np.log10(rchisq_r).astype(np.float32)
    outputs["fracflux_r_t"] = np.arcsinh(fracflux_r / 0.1).astype(np.float32)
    outputs["skysig_r"] = skysig_r.astype(np.float32)
    outputs["skysig_i"] = skysig_i.astype(np.float32)
    outputs["dz_phot"] = np.clip(z_phot - inputs["z_true"].astype(np.float64), -1.5, 1.5).astype(np.float32)
    outputs["db_ln"] = np.clip(b_ln - inputs["b_ln_true"].astype(np.float64), -0.25, 0.25).astype(np.float32)
    outputs["log_s2n"] = np.log10(s2n).astype(np.float32)
    outputs["log_snr_fluxerr"] = np.log10(snr_fluxerr).astype(np.float32)
    outputs["log_t_ratio"] = np.log10(t_ratio).astype(np.float32)
    outputs["rg_metacal"] = rg_metacal.astype(np.float32)
    outputs["log_e_score"] = np.log10(e_score).astype(np.float32)
    outputs["log_niter"] = np.log10(niter).astype(np.float32)

    e_int = np.column_stack([e_int_1, e_int_2]).astype(np.float32)
    e_psf = np.column_stack([psf_e1, psf_e2]).astype(np.float32)
    e_obs = np.column_stack([
        _col_alias(raw, "e1", default=0.0).astype(np.float32),
        _col_alias(raw, "e2", default=0.0).astype(np.float32),
    ])
    det_shape = det & (shape_flags == 0) & np.isfinite(e_obs[:, 0]) & np.isfinite(e_obs[:, 1])

    sel_arms, e_arms, rg_arms, y_arms, tomo_arms = {}, {}, {}, {}, {}
    for arm in ("1p", "1m", "2p", "2m"):
        sf_a = _col_alias(raw, f"shape_flags_{arm}", default=0).astype(np.int32)
        e1_a = _col_alias(raw, f"e1_{arm}", default=e_obs[:, 0]).astype(np.float32)
        e2_a = _col_alias(raw, f"e2_{arm}", default=e_obs[:, 1]).astype(np.float32)
        sel_a = _col_alias(raw, f"detected_{arm}", default=det).astype(bool) & (sf_a == 0) & np.isfinite(e1_a) & np.isfinite(e2_a)
        sel_arms[arm] = sel_a
        e_arms[arm] = np.where(sel_a[:, None], np.column_stack([e1_a, e2_a]), np.nan).astype(np.float32)
        rga1 = _col_alias(raw, f"rg_11_{arm}", default=rg11).astype(np.float32)
        rga2 = _col_alias(raw, f"rg_22_{arm}", default=rg22).astype(np.float32)
        rg_arms[arm] = np.where(sel_a, 0.5 * (rga1 + rga2), np.nan).astype(np.float32)
        zp_a = _col_alias(raw, f"z_phot_{arm}", default=z_phot).astype(np.float64)
        tomo_arms[arm] = _col_alias(
            raw, f"tomo_bin_{arm}",
            default=np.where((zp_a >= tomo_edges[0]) & (zp_a < tomo_edges[-1]), np.searchsorted(tomo_edges, zp_a, side="right") - 1, -1),
        ).astype(np.int8)

        fr_a = _col_alias(raw, f"flux_r_{arm}", default=_col_alias(raw, "flux_r", default=flux_ujy_from_mag(mag_r))).astype(np.float64)
        fi_a = _col_alias(raw, f"flux_i_{arm}", default=_col_alias(raw, "flux_i", default=flux_ujy_from_mag(inputs["mag_i"]))).astype(np.float64)
        dmag_r_a = np.clip(luptitude_ujy(np.nan_to_num(fr_a, nan=0.0)) - luptitude_ujy(flux_ujy_from_mag(mag_r)), -4.0, 4.0)
        dmag_i_a = np.clip(luptitude_ujy(np.nan_to_num(fi_a, nan=0.0)) - luptitude_ujy(flux_ujy_from_mag(inputs["mag_i"])), -4.0, 4.0)
        s2n_a = np.clip(np.nan_to_num(_col_alias(raw, f"s2n_{arm}", default=s2n).astype(np.float64), nan=5.0), 1.0, 1e4)
        sfe_a = np.clip(np.nan_to_num(_col_alias(raw, f"snr_flux_err_{arm}", default=2.10 * s2n_a).astype(np.float64), nan=10.0), 1.0, 2e4)
        tr_a = np.clip(np.nan_to_num(_col_alias(raw, f"t_ratio_{arm}", default=t_ratio).astype(np.float64), nan=0.5), 0.02, 50.0)
        rc_a = np.clip(np.nan_to_num(_col_alias(raw, f"rchisq_r_{arm}", default=rchisq_r).astype(np.float64), nan=1.0), 0.1, 100.0)
        ff_a = np.clip(np.nan_to_num(_col_alias(raw, f"fracflux_r_{arm}", default=fracflux_r).astype(np.float64), nan=0.0), 0.0, 50.0)
        es_a = np.clip(np.nan_to_num(_col_alias(raw, f"e_score_{arm}", default=e_score).astype(np.float64), nan=0.1), 0.005, 2.0)
        y_arms[arm] = {
            "dmag_r": np.where(sel_a, dmag_r_a, np.nan).astype(np.float32),
            "dmag_i": np.where(sel_a, dmag_i_a, np.nan).astype(np.float32),
            "log_s2n": np.where(sel_a, np.log10(s2n_a), np.nan).astype(np.float32),
            "log_snr_fluxerr": np.where(sel_a, np.log10(sfe_a), np.nan).astype(np.float32),
            "log_t_ratio": np.where(sel_a, np.log10(tr_a), np.nan).astype(np.float32),
            "log_rchisq_r": np.where(sel_a, np.log10(rc_a), np.nan).astype(np.float32),
            "fracflux_r_t": np.where(sel_a, np.arcsinh(ff_a / 0.1), np.nan).astype(np.float32),
            "log_e_score": np.where(sel_a, np.log10(es_a), np.nan).astype(np.float32),
            "dz_phot": np.where(sel_a, np.clip(zp_a - inputs["z_true"].astype(np.float64), -1.5, 1.5), np.nan).astype(np.float32),
        }

    return {
        "n": n,
        "tile_id": _col_alias(raw, "tile_id", default="000.000"),
        "pop_weight": _col_alias(raw, "pop_weight", default=1.0).astype(np.float32),
        "ra": _col_alias(raw, "ra", default=0.0).astype(np.float64),
        "dec": _col_alias(raw, "dec", default=0.0).astype(np.float64),
        "inputs": {k: inputs[k] for k in INPUT_COLS},
        "outputs": {k: outputs[k] for k in OUTPUT_COLS},
        "detected": det,
        "det_shape": det_shape,
        "shape_flags": shape_flags,
        "psf_det": _col_alias(raw, "psf_det", "PSF_DET", default=det.astype(np.int8)).astype(np.int8),
        "n_blend": _col_alias(raw, "n_blend", "N_BLEND", default=1).astype(np.int16),
        "tomo_bin": _col_alias(raw, "tomo_bin", default=-1).astype(np.int8),
        "z_phot": z_phot.astype(np.float32),
        "b_ln": b_ln.astype(np.float32),
        "s2n": s2n.astype(np.float32),
        "snr_flux_err": snr_fluxerr.astype(np.float32),
        "t_ratio": t_ratio.astype(np.float32),
        "rchisq_r": rchisq_r.astype(np.float32),
        "fracflux_r": fracflux_r.astype(np.float32),
        "skysig_r": skysig_r.astype(np.float32),
        "skysig_i": skysig_i.astype(np.float32),
        "e_score": e_score.astype(np.float32),
        "niter": niter.astype(np.float32),
        "rg_metacal": rg_metacal.astype(np.float32),
        "e_int": e_int,
        "e_psf": e_psf,
        "e_obs": e_obs,
        "sel_arms": sel_arms,
        "e_arms": e_arms,
        "rg_arms": rg_arms,
        "y_arms": y_arms,
        "tomo_arms": tomo_arms,
    }


# ---------------------------------------------------------------------------
# Subcommand 2: fit
# ---------------------------------------------------------------------------


def _steps_for_epochs(n_rows: int, batch_size: int, epochs: float, *, min_steps: int = 300, max_steps: int = 5000) -> int:
    return int(np.clip(round(epochs * max(n_rows, 1) / max(batch_size, 1)), min_steps, max_steps))


def fit_5stage_model(
    data: dict[str, Any],
    *,
    shear_step: float,
    seed: int = 42,
    epochs_scale: float = 1.0,
    batch_size: int = 2048,
    verbose: bool = True,
):
    """Fit the closed-loop 5-stage `TransferModel` with epoch-calibrated steps and regularization."""
    t0 = time.perf_counter()
    jax = _jax(enable_x64=False)
    from narcissus.observe import transfer

    k_det, k_meas, k_sh, k_resp, k_coup = jax.random.split(jax.random.key(seed), 5)
    inp = data["inputs"]
    det = data["detected"]
    det_v = data["det_shape"]
    w_all = data["pop_weight"]
    inp_det = {k: v[det_v] for k, v in inp.items()}
    out_det = {k: v[det_v] for k, v in data["outputs"].items()}
    w_det = w_all[det_v]

    n_all = len(det)
    n_det = int(det_v.sum())
    is_small = n_det < 50_000
    bs_all = min(batch_size, max(256, n_all // 16))
    bs_det = min(batch_size, max(256, n_det // 16))

    det_steps = _steps_for_epochs(n_all, bs_all, 25.0 * epochs_scale, min_steps=350, max_steps=3500)
    meas_steps = _steps_for_epochs(n_det, bs_det, 45.0 * epochs_scale, min_steps=500, max_steps=4500)
    shape_steps = _steps_for_epochs(n_det, bs_det, 65.0 * epochs_scale, min_steps=600, max_steps=4500)
    resp_steps = _steps_for_epochs(n_all, bs_all, 30.0 * epochs_scale, min_steps=400, max_steps=3500)
    coup_steps = _steps_for_epochs(n_det, bs_det, 25.0 * epochs_scale, min_steps=300, max_steps=2500)

    det_layer = transfer.fit_detection(
        inp, det, key=k_det, weight=w_all,
        hidden=(64, 64) if is_small else (96, 96),
        steps=det_steps, batch_size=bs_all, learning_rate=2e-3,
        weight_decay=2e-2 if is_small else 5e-3,
    )
    if verbose:
        print(f"  [fit] Detection ({det_steps} steps, cal={np.asarray(det_layer.calibration).round(3)}) done ({time.perf_counter() - t0:.1f}s)", flush=True)

    meas_layer = transfer.fit_measurement(
        inp_det, out_det, key=k_meas, weight=w_det, n_components=8,
        hidden=(128, 128) if is_small else (160, 160),
        steps=meas_steps, batch_size=bs_det, learning_rate=1.5e-3,
    )
    if verbose:
        print(f"  [fit] Measurement 24-out MDN ({meas_steps} steps) done ({time.perf_counter() - t0:.1f}s)", flush=True)

    shape_layer = transfer.fit_shapes(
        inp_det, data["e_int"][det_v], data["e_psf"][det_v], data["e_obs"][det_v],
        key=k_sh, weight=w_det,
        hidden=(48, 48) if is_small else (64, 64),
        steps=shape_steps, batch_size=bs_det, learning_rate=2e-3,
        weight_decay=3e-2 if is_small else 3e-3,
    )
    if verbose:
        print(f"  [fit] Shapes ({shape_steps} steps) done ({time.perf_counter() - t0:.1f}s)", flush=True)

    e_plus = np.column_stack([data["e_arms"]["1p"][:, 0], data["e_arms"]["2p"][:, 1]])
    e_minus = np.column_stack([data["e_arms"]["1m"][:, 0], data["e_arms"]["2m"][:, 1]])
    resp_layer = transfer.fit_shear_response(
        inp, e_plus, e_minus, step=shear_step, key=k_resp, weight=w_all,
        hidden=(64, 64) if is_small else (96, 96),
        steps=resp_steps, batch_size=bs_all, learning_rate=1.5e-3,
        weight_decay=3e-4 if is_small else 1e-4,
    )
    if verbose:
        print(f"  [fit] True ShearResponse ({resp_steps} steps) done ({time.perf_counter() - t0:.1f}s)", flush=True)

    y_plus = {k: np.column_stack([data["y_arms"]["1p"][k][det_v], data["y_arms"]["2p"][k][det_v]]) for k in COUPLING_OBS_COLS}
    y_minus = {k: np.column_stack([data["y_arms"]["1m"][k][det_v], data["y_arms"]["2m"][k][det_v]]) for k in COUPLING_OBS_COLS}
    y_obs = {k: out_det[k] for k in ("log_s2n", "log_t_ratio", "fracflux_r_t", "log_rchisq_r")}
    coup_layer = transfer.fit_shear_coupling(
        meas_layer, shape_layer, resp_layer, inp_det,
        e_plus=e_plus[det_v], e_minus=e_minus[det_v], y_plus=y_plus, y_minus=y_minus, y_obs=y_obs,
        step=shear_step, key=k_coup, weight=w_det,
        hidden=(48, 48) if is_small else (64, 64),
        steps=coup_steps, batch_size=bs_det, learning_rate=2e-3,
        obs_weight_decay=2e-4 if is_small else 5e-5,
        resp_weight_decay=1e-3 if is_small else 3e-4,
        huber_delta=2.0,
    )
    if verbose:
        print(f"  [fit] ShearCoupling ({coup_steps} steps) done ({time.perf_counter() - t0:.1f}s)", flush=True)

    return transfer.TransferModel(
        detection=det_layer, measurement=meas_layer, shapes=shape_layer, response=resp_layer, coupling=coup_layer
    )


def fit_psf_det_head(data: dict[str, Any], *, seed: int = 101, steps: int = 3000) -> dict[str, Any]:
    jax = _jax(enable_x64=False)
    import jax.numpy as jnp
    from narcissus.observe import transfer

    det = data["detected"] & (data["psf_det"] >= 1) & (data["psf_det"] <= 4)
    x = transfer._stack({k: data["inputs"][k][det] for k in INPUT_COLS}, INPUT_COLS)
    mean, scale = transfer._moments(x)
    xs = (x - mean) / scale
    y = jnp.asarray(data["psf_det"][det] - 1, dtype=jnp.int32)
    w = jnp.asarray(data["pop_weight"][det], dtype=jnp.float32)

    def ce_loss(params, xb, yb, wb):
        lp = jax.nn.log_softmax(transfer._mlp(params, xb), axis=-1)
        return jnp.sum(wb * (-lp[jnp.arange(xb.shape[0]), yb])) / jnp.sum(wb)

    ki, kf = jax.random.split(jax.random.key(seed))
    params = transfer._init_mlp(ki, (x.shape[1], 64, 64, 4))
    params = transfer._adam(ce_loss, params, (xs, y, w), key=kf, steps=steps, batch_size=4096, learning_rate=2e-3)
    return {"params": params, "mean": mean, "scale": scale}


def cmd_fit(oracle_dir: Path, work_dir: Path, *, seed: int = 42, fast: bool = False) -> None:
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    raw, meta = load_oracle_dataset(oracle_dir, split="train")
    data = extract_features_and_targets(raw, tomo_edges=meta["tomo_edges"])
    active_knobs = [k for k in MITIGATION_KNOBS if float(np.std(data["inputs"][k])) > 1e-4]
    print(
        f"Training closed-loop 5-stage emulator on {len(meta['tile_ids'])} train tiles "
        f"({data['n']:,} objects, {int(data['detected'].sum()):,} detected, {int(data['det_shape'].sum()):,} valid shapes, active_knobs={active_knobs})",
        flush=True,
    )
    model = fit_5stage_model(
        data, shear_step=meta["shear_step"], seed=seed,
        epochs_scale=0.6 if fast else 1.0,
    )
    from narcissus.observe import transfer

    model_path = work_dir / "shapepipe_5stage.npz"
    transfer.save(model, model_path)
    (work_dir / "active_knobs.json").write_text(json.dumps({"active_knobs": active_knobs}, indent=2))
    psf_head = fit_psf_det_head(data, seed=seed + 7, steps=2000 if fast else 4000)
    leaves, _ = _jax(False).tree_util.tree_flatten(psf_head["params"])
    np.savez(
        work_dir / "psf_det_head.npz",
        mean=np.asarray(psf_head["mean"]), scale=np.asarray(psf_head["scale"]),
        **{f"p_{i}": np.asarray(a) for i, a in enumerate(leaves)},
    )
    print(f"Saved {model_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: closure (5 stages + 3 Balrog regimes + all 6 mitigation sweeps!)
# ---------------------------------------------------------------------------


def _eval_emulator_arms(model, data: dict[str, Any], *, shear_step: float, seed: int = 777):
    jax = _jax(enable_x64=False)
    import jax.numpy as jnp
    from narcissus.observe import transfer

    n = data["n"]
    inp = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in data["inputs"].items()}
    e_int = jnp.asarray(data["e_int"], dtype=jnp.float32)
    e_psf = jnp.asarray(data["e_psf"], dtype=jnp.float32)
    lat = transfer.draw_latents(jax.random.key(seed), model, n, dtype=jnp.float32)

    ns_raw = transfer.apply(
        model, inp, lat, selection="expected", e_int=e_int, e_psf=e_psf, gamma=jnp.zeros((n, 2), dtype=jnp.float32)
    )
    ns_np = {k: np.asarray(v) for k, v in ns_raw.items()}

    coup = model.coupling
    dxi_map: dict[str, np.ndarray] = {}
    delta_r_obj = np.zeros(n, dtype=np.float32)
    if coup is not None:
        xc = (transfer._stack(inp, coup.input_names) - coup.mean) / coup.scale
        if coup.obs_params is not None and coup.obs_output_names:
            dxi_all = np.asarray(transfer._mlp(coup.obs_params, xc))
            for j, name in enumerate(coup.obs_output_names):
                dxi_map[name] = dxi_all[:, j]
        if coup.resp_params is not None and coup.resp_output_names:
            # Apply R_gamma(x, y) = R_0(x) + c_R(x) . (y - E[y | x]) identically to selection.selected_sample
            cr_all = np.asarray(transfer._mlp(coup.resp_params, xc), dtype=np.float32)
            wm_c, mum_c, _ = transfer._sub_gaussian(model.measurement, inp, coup.resp_output_names)
            ey_c = np.asarray(jnp.sum(wm_c[..., None] * mum_c, axis=1), dtype=np.float32)
            for j, name in enumerate(coup.resp_output_names):
                delta_r_obj = delta_r_obj + cr_all[:, j] * (ns_np[name] - ey_c[:, j])
            delta_r_obj = np.clip(delta_r_obj, -0.5, 0.5)

    xsh = (transfer._stack(inp, model.shapes.input_names) - model.shapes.mean) / model.shapes.scale
    a_c, alpha_c, log_sig_c = transfer._shape_coefficients(model.shapes.params, xsh)
    e_int_np, e_psf_np, e0_np = data["e_int"], data["e_psf"], ns_np["e"]
    ns_np["alpha_pred"] = np.asarray(alpha_c)
    e_sq_exp = np.maximum(
        (np.asarray(a_c) ** 2) * (e_int_np[:, 0] ** 2 + e_int_np[:, 1] ** 2)
        + (np.asarray(alpha_c) ** 2) * (e_psf_np[:, 0] ** 2 + e_psf_np[:, 1] ** 2)
        + 2.0 * np.exp(2.0 * np.clip(np.asarray(log_sig_c), -8.0, 2.0)),
        1e-3,
    )

    emu_arms: dict[str, dict[str, np.ndarray]] = {}
    e_abs0 = inp["e_abs"]
    zero_k = jnp.zeros(n, dtype=jnp.float32)
    for arm, gvec in (("1p", [shear_step, 0.0]), ("1m", [-shear_step, 0.0]), ("2p", [0.0, shear_step]), ("2m", [0.0, -shear_step])):
        g_arr = jnp.broadcast_to(jnp.asarray(gvec, dtype=jnp.float32), (n, 2))
        shear_u = (e_int[:, 0] * gvec[0] + e_int[:, 1] * gvec[1]) / jnp.maximum(e_abs0, 1e-6)
        inp_a = transfer._lensing_inputs(inp, zero_k, shear_u, e_abs0)
        e_l = transfer.lensed_ellipticity(e_int, g_arr)
        inp_a = {**inp_a, "e_abs": jnp.sqrt(jnp.sum(e_l**2, axis=-1) + 1e-12)}
        out_a = transfer.apply(model, inp_a, lat, selection="expected", e_int=e_int, e_psf=e_psf, gamma=g_arr)
        # Evaluate shapes at unsheared `inp` (with `gamma=g_arr`) so `A(inp)` does not double-count `R(x)` via lensed `hlr`.
        e_out_a = np.asarray(
            transfer.sample_shapes(
                model.shapes, inp, e_int, e_psf, lat["z_shape"], response=model.response, gamma=g_arr
            )
        ).copy()
        e_out_a[:, 0] += delta_r_obj * gvec[0]
        e_out_a[:, 1] += delta_r_obj * gvec[1]
        arm_dict: dict[str, np.ndarray] = {
            "e": e_out_a,
            "weight": np.asarray(out_a["weight"]) * data["pop_weight"],
            "p_det": np.asarray(out_a["p_det"]),
            "rg_metacal": np.asarray(out_a["rg_metacal"]),
        }
        e_dot_g = e0_np[:, 0] * gvec[0] + e0_np[:, 1] * gvec[1]
        for col in OPT_OUTPUT_COLS:
            val = np.asarray(out_a[col])
            if col in dxi_map:
                val = val + dxi_map[col] * (2.0 * e_dot_g / e_sq_exp)
            arm_dict[col] = val
        emu_arms[arm] = arm_dict
    return ns_np, emu_arms


def _wl_mask_oracle(data: dict[str, Any], *, s2n_min: float = 10.0, tr_min: float = 0.4, use_inflated_snr: bool = False) -> np.ndarray:
    snr_col = data["snr_flux_err"] if use_inflated_snr else data["s2n"]
    return data["det_shape"] & (snr_col >= s2n_min) & (data["t_ratio"] >= tr_min)


def _wl_mask_arm_oracle(data: dict[str, Any], arm: str, *, s2n_min: float = 10.0, tr_min: float = 0.4, use_inflated_snr: bool = False) -> np.ndarray:
    ya = data["y_arms"][arm]
    key = "log_snr_fluxerr" if use_inflated_snr else "log_s2n"
    return data["sel_arms"][arm] & (ya[key] >= math.log10(s2n_min)) & (ya["log_t_ratio"] >= math.log10(tr_min))


def _measure_alpha_slope_lnfwhm(e_arr, e_psf, fwhm_r, w, r_scale: float) -> float:
    """Measure seeing-blend coupling slope d(alpha)/d(ln FWHM) across 4 seeing quartiles."""
    from narcissus.observe import closure

    ok = np.isfinite(e_arr[:, 0]) & np.isfinite(e_psf[:, 0]) & (w > 0)
    if ok.sum() < 200:
        return float("nan")
    edges = np.quantile(fwhm_r[ok], [0.0, 0.25, 0.50, 0.75, 1.0])
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (fwhm_r >= lo) & (fwhm_r <= hi + 1e-9)
        if m.sum() < 40:
            continue
        a1, _ = closure._weighted_slope(e_arr[m, 0], e_psf[m, 0], w[m])
        a2, _ = closure._weighted_slope(e_arr[m, 1], e_psf[m, 1], w[m])
        xs.append(float(np.mean(np.log(fwhm_r[m] / 0.72))))
        ys.append(0.5 * (a1 + a2) / max(r_scale, 0.2))
    if len(xs) < 2:
        return float("nan")
    return float(np.polyfit(xs, ys, 1)[0])


def cmd_closure(oracle_dir: Path, work_dir: Path, out_json: Path) -> dict[str, Any]:
    """Comprehensive held-out closure across all 5 stages, 3 Balrog regimes, and all 6 systematic+mitigation pairs."""
    t0 = time.perf_counter()
    jax = _jax(enable_x64=False)
    import jax.numpy as jnp
    from scipy.stats import ks_2samp
    from narcissus.observe import closure, emulated, transfer

    model = transfer.load(work_dir / "shapepipe_5stage.npz")
    raw, meta = load_oracle_dataset(oracle_dir, split="held_out")
    tomo_edges = meta["tomo_edges"]
    data = extract_features_and_targets(raw, tomo_edges=tomo_edges)
    step = meta["shear_step"]
    n = data["n"]
    print(f"Running closed-loop held-out closure on {len(meta['tile_ids'])} tiles ({n:,} objects, source={meta['oracle_source']})...", flush=True)

    ns_emu, emu_arms = _eval_emulator_arms(model, data, shear_step=step, seed=777)

    # 1. Stage 2 detection completeness, AUC, ECE, Brier & Option A PSF_DET
    det_ora = data["detected"].astype(np.float64)
    p_det_emu = ns_emu["p_det"].astype(np.float64)
    cal = closure._calibration(det_ora, p_det_emu, n_bins=12)
    comp_mag = closure._completeness(data["inputs"]["mag_r"].astype(np.float64), det_ora, p_det_emu, np.linspace(19.5, 25.0, 12))
    comp_rnear = closure._completeness(data["inputs"]["r_near"].astype(np.float64), det_ora, p_det_emu, np.array([0.0, 0.75, 1.0, 1.5, 2.5, 5.01]))

    psf_det_closure = {}
    psf_head_path = work_dir / "psf_det_head.npz"
    if psf_head_path.exists():
        hd = np.load(psf_head_path)
        params_h = [(jnp.asarray(hd[f"p_{2*i}"]), jnp.asarray(hd[f"p_{2*i+1}"])) for i in range((len(hd.files) - 2) // 2)]
        det_m = data["detected"] & (data["psf_det"] >= 1) & (data["psf_det"] <= 4)
        xh = (transfer._stack({k: data["inputs"][k][det_m] for k in INPUT_COLS}, INPUT_COLS) - jnp.asarray(hd["mean"])) / jnp.asarray(hd["scale"])
        probs_h = np.asarray(jax.nn.softmax(transfer._mlp(params_h, xh), axis=-1))
        for cls_id in (1, 2, 3, 4):
            psf_det_closure[f"status_{cls_id}"] = {
                "oracle_frac": float(np.mean(data["psf_det"][det_m] == cls_id)),
                "emulated_frac": float(np.mean(probs_h[:, cls_id - 1])),
            }

    # 2. Stage 3: 6-band Tractor colour recovery & PIT KS
    det_m = data["detected"]
    pit = transfer.measurement_marginal_cdf(
        model.measurement,
        {k: jnp.asarray(v[det_m]) for k, v in data["inputs"].items()},
        {k: jnp.asarray(v[det_m]) for k, v in data["outputs"].items()},
    )
    pit_ks = {k: float(ks_2samp(np.asarray(v), "uniform").statistic) for k, v in pit.items()}

    true_lup = {b: luptitude_ujy(flux_ujy_from_mag(data["inputs"][f"mag_{b}"])) for b in BANDS}
    ora_mag = {b: true_lup[b] + data["outputs"][f"dmag_{b}"] for b in BANDS}
    emu_mag = {b: true_lup[b] + ns_emu[f"dmag_{b}"] for b in BANDS}
    colour_closure: dict[str, Any] = {}
    for b1, b2 in [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("i", "z2")]:
        c_true = data["inputs"][f"mag_{b1}"] - data["inputs"][f"mag_{b2}"]
        dc_o = (ora_mag[b1] - ora_mag[b2]) - c_true
        dc_e = (emu_mag[b1] - emu_mag[b2]) - c_true
        qo = closure._wquantiles(dc_o, det_ora, (0.16, 0.50, 0.84))
        qe = closure._wquantiles(dc_e, p_det_emu, (0.16, 0.50, 0.84))
        bm = data["inputs"]["r_near"] < 1.5
        qo_b = closure._wquantiles(dc_o[bm], det_ora[bm], (0.16, 0.50, 0.84))
        qe_b = closure._wquantiles(dc_e[bm], p_det_emu[bm], (0.16, 0.50, 0.84))
        colour_closure[f"{b1}-{b2}"] = {
            "oracle_bias": float(qo[1]), "emulated_bias": float(qe[1]), "diff_bias": float(qe[1] - qo[1]),
            "oracle_width": float(0.5 * (qo[2] - qo[0])), "emulated_width": float(0.5 * (qe[2] - qe[0])),
            "blend_oracle_bias": float(qo_b[1]), "blend_emulated_bias": float(qe_b[1]),
        }

    tractor_diag = {}
    for col in ("log_rchisq_r", "fracflux_r_t", "skysig_i", "log_s2n", "log_snr_fluxerr", "log_t_ratio", "rg_metacal", "log_e_score", "log_niter"):
        qo = closure._wquantiles(data["outputs"][col], det_ora, (0.16, 0.50, 0.84))
        qe = closure._wquantiles(ns_emu[col], p_det_emu, (0.16, 0.50, 0.84))
        tractor_diag[col] = {
            "oracle_median": float(qo[1]), "emulated_median": float(qe[1]), "diff_median": float(qe[1] - qo[1]),
            "oracle_width": float(0.5 * (qo[2] - qo[0])), "emulated_width": float(0.5 * (qe[2] - qe[0])),
            "pit_ks": pit_ks[col],
        }

    # 3. Stage 4: frostz tomography closure (Direct MDN AND Compositional Tractor MDN -> differentiable frostz!)
    z_true = data["inputs"]["z_true"].astype(np.float64)
    z_phot_ora = data["z_phot"].astype(np.float64)
    z_phot_emu_mdn = z_true + ns_emu["dz_phot"].astype(np.float64)
    fz_grid, fz_params, vol_prior, b_ln_zk, v_dcr_zk = build_unions_frostz_model(dtype=jnp.float32)
    z_phot_emu_fz = np.empty(n, dtype=np.float64)
    b_ln_emu_fz = np.empty(n, dtype=np.float64)
    lat_all = transfer.draw_latents(jax.random.key(777), model, n, dtype=jnp.float32)
    for s in range(0, n, 4096):
        e = min(s + 4096, n)
        c_sub = {
            **{k: jnp.asarray(v[s:e], dtype=jnp.float32) for k, v in data["inputs"].items()},
            "e_int": jnp.asarray(data["e_int"][s:e], dtype=jnp.float32),
            "gamma": jnp.zeros((e - s, 2), dtype=jnp.float32),
        }
        cond_sub = {
            "transfer": model, "e_psf": jnp.asarray(data["e_psf"][s:e], dtype=jnp.float32),
            "frostz": {
                "grid": fz_grid, "params": fz_params, "bands": BANDS, "prior": "flat",
                "volume_prior": vol_prior, "b_ln_zk": b_ln_zk, "v_dcr_zk": v_dcr_zk,
                "flux_soft": FLUX_SOFT_UJY, "zp_ab": ZP_UJY, "bin_edges": jnp.asarray(tomo_edges, dtype=jnp.float32),
            },
        }
        out_sub = emulated.observe(c_sub, cond_sub, {k: v[s:e] for k, v in lat_all.items()})
        z_phot_emu_fz[s:e] = np.asarray(out_sub["z_phot"])
        b_ln_emu_fz[s:e] = np.asarray(out_sub["b_ln"])

    frostz_closure: dict[str, Any] = {"bins": {}}
    for bi in range(N_TOMO_BINS):
        lo, hi = float(tomo_edges[bi]), float(tomo_edges[bi + 1])
        mo = det_m & (z_phot_ora >= lo) & (z_phot_ora < hi)
        me_mdn = (p_det_emu > 0.0) & (z_phot_emu_mdn >= lo) & (z_phot_emu_mdn < hi)
        me_fz = (p_det_emu > 0.0) & (z_phot_emu_fz >= lo) & (z_phot_emu_fz < hi)

        def _z_stats(zp, zt, w):
            dz_r = (zp - zt) / (1.0 + zt)
            q = closure._wquantiles(dz_r, w, (0.16, 0.50, 0.84))
            nmad = 1.4826 * closure._wquantiles(np.abs(dz_r - q[1]), w, (0.50,))[0]
            out_f = float(np.sum(w * (np.abs(dz_r) > 0.15)) / max(float(np.sum(w)), 1e-12))
            return {"bias": float(q[1]), "sigma_nmad": float(nmad), "outlier_frac": out_f, "mean_z_true": float(np.sum(w * zt) / max(float(np.sum(w)), 1e-12))}

        frostz_closure["bins"][f"bin_{bi}"] = {
            "z_range": [lo, hi],
            "oracle": _z_stats(z_phot_ora, z_true, mo.astype(np.float64)),
            "emulated_mdn": _z_stats(z_phot_emu_mdn, z_true, np.where(me_mdn, p_det_emu, 0.0)),
            "emulated_frostz_passthrough": _z_stats(z_phot_emu_fz, z_true, np.where(me_fz, p_det_emu, 0.0)),
        }
    frostz_closure["b_ln_closure"] = {
        "oracle_median": float(np.median(data["b_ln"][det_m])),
        "emulated_mdn_median": float(closure._wquantiles(data["inputs"]["b_ln_true"] + ns_emu["db_ln"], p_det_emu, (0.5,))[0]),
        "emulated_fz_median": float(closure._wquantiles(b_ln_emu_fz, p_det_emu, (0.5,))[0]),
    }

    # 4. Stage 5: m(z), R_total, alpha_PSF across ALL 3 Real-Sky Balrog Regimes!
    ora_wl_arms = {
        arm: {"e": data["e_arms"][arm], "weight": np.where(_wl_mask_arm_oracle(data, arm), data["pop_weight"], 0.0)}
        for arm in ("1p", "1m", "2p", "2m")
    }
    emu_wl_arms = {
        arm: {
            "e": emu_arms[arm]["e"],
            "weight": np.where(
                (emu_arms[arm]["log_s2n"] >= math.log10(10.0)) & (emu_arms[arm]["log_t_ratio"] >= math.log10(0.4)),
                emu_arms[arm]["weight"], 0.0,
            ),
        }
        for arm in ("1p", "1m", "2p", "2m")
    }
    w0_o_wl = np.where(_wl_mask_oracle(data), data["pop_weight"], 0.0)
    w0_e_wl = np.where(
        (ns_emu["log_s2n"] >= math.log10(10.0)) & (ns_emu["log_t_ratio"] >= math.log10(0.4)),
        p_det_emu * data["pop_weight"], 0.0,
    )

    r_near = data["inputs"]["r_near"]
    f_near = 10.0 ** data["inputs"]["log_f_near"] - 1.0
    mag_r = data["inputs"]["mag_r"]
    hlr = data["inputs"]["hlr"]
    faint_bg = data["inputs"]["faint_bg_sb"]
    fb_med = float(np.median(faint_bg))
    regimes = {
        "all_wl": np.ones(n, dtype=bool),
        "tomo_bin_0": (z_true >= tomo_edges[0]) & (z_true < tomo_edges[1]),
        "tomo_bin_1": (z_true >= tomo_edges[1]) & (z_true < tomo_edges[2]),
        "tomo_bin_2": (z_true >= tomo_edges[2]) & (z_true < tomo_edges[3]),
        "tomo_bin_3": (z_true >= tomo_edges[3]) & (z_true < tomo_edges[4]),
        "high_z_tail": z_true >= tomo_edges[-1],
        "close_blend_lt1p5": r_near < 1.5,
        "rnear_0_0p75": r_near < 0.75,
        "rnear_0p75_1p0": (r_near >= 0.75) & (r_near < 1.0),
        "rnear_1p0_1p5": (r_near >= 1.0) & (r_near < 1.5),
        "rnear_1p5_3p0": (r_near >= 1.5) & (r_near < 3.0),
        "rnear_ge3p0": r_near >= 3.0,
        "close_fnear_low": (r_near < 1.5) & (f_near < 0.5),
        "close_fnear_mid": (r_near < 1.5) & (f_near >= 0.5) & (f_near < 2.0),
        "close_fnear_high": (r_near < 1.5) & (f_near >= 2.0),
        "isolated_ge1p5": r_near >= 1.5,
        "iso_bright_resolved": (r_near >= 1.5) & (mag_r < 23.5) & (hlr >= 0.25),
        "iso_faint_compact": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25),
        "iso_low_faintbg": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25) & (faint_bg < fb_med),
        "iso_high_faintbg": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25) & (faint_bg >= fb_med),
    }
    # Add per-tile held-out strata when held-out tiles have distinct configs (e.g. Pillar 4 mitigated vs unmitigated!)
    for tid in meta["tile_ids"]:
        if len(meta["tile_ids"]) <= 10:
            regimes[f"tile_{tid}"] = data["tile_id"] == tid
    shear_regimes = closure.regime_shear_closure(
        ora_wl_arms, emu_wl_arms, shear_step=step, regimes=regimes,
        metacal_r_oracle=data["rg_metacal"], metacal_r_emulated=ns_emu["rg_metacal"],
        noshear_weight_oracle=w0_o_wl, noshear_weight_emulated=w0_e_wl,
        e_psf=data["e_psf"], noshear_e_oracle=data["e_obs"], noshear_e_emulated=ns_emu["e"],
    )

    # 5. CLOSED-LOOP 6-PAIR SYSTEMATIC <-> MITIGATION CLOSURE ON HELD-OUT COUNTERFACTUALS!
    mitigation_closure: dict[str, Any] = {}
    cf_dir = oracle_dir / "counterfactuals"
    if cf_dir.exists():
        # Pair 3: Option A counter_psf_strength sweep on close pairs (r_near < 2" & T/T_PSF > 2.0)
        cs_sweep = []
        for cs_val, cname in ((0.00, "cs_0p00"), (0.30, "cs_0p30"), (0.60, "cs_0p60"), (0.90, "cs_0p90")):
            p = cf_dir / f"{cname}.parquet"
            if not p.exists():
                continue
            dc = extract_features_and_targets(load_parquet_table(p))
            nsc, armc = _eval_emulator_arms(model, dc, shear_step=step, seed=777)
            cp_mask = (dc["inputs"]["r_near"] < 2.0) & (dc["t_ratio"] > 2.0)
            wo_c = np.where(_wl_mask_oracle(dc) & cp_mask, dc["pop_weight"], 0.0)
            we_c = np.where((nsc["log_s2n"] >= math.log10(10.0)) & (nsc["log_t_ratio"] >= math.log10(2.0)) & (dc["inputs"]["r_near"] < 2.0), nsc["p_det"] * dc["pop_weight"], 0.0)
            rep_c = closure.regime_shear_closure(
                {a: {"e": dc["e_arms"][a], "weight": np.where(_wl_mask_arm_oracle(dc, a), dc["pop_weight"], 0.0)} for a in ("1p", "1m", "2p", "2m")},
                {a: {"e": armc[a]["e"], "weight": np.where((armc[a]["log_s2n"] >= 1.0) & (armc[a]["log_t_ratio"] >= math.log10(0.4)), armc[a]["weight"], 0.0)} for a in ("1p", "1m", "2p", "2m")},
                shear_step=step, regimes={"close_bigT": cp_mask},
                metacal_r_oracle=dc["rg_metacal"], metacal_r_emulated=nsc["rg_metacal"],
                noshear_weight_oracle=wo_c, noshear_weight_emulated=we_c,
                e_psf=dc["e_psf"], noshear_e_oracle=dc["e_obs"], noshear_e_emulated=nsc["e"],
            )["close_bigT"]
            em_alpha_pred = float(
                np.sum(we_c * nsc["alpha_pred"]) / max(float(we_c.sum()), 1e-12) / max(rep_c.get("emulated_R_total", 0.6), 0.2)
            )
            cs_sweep.append({
                "counter_psf_strength": cs_val,
                "oracle_alpha": rep_c["oracle_alpha"], "oracle_alpha_err": rep_c["oracle_alpha_err"],
                "emulated_alpha": rep_c["emulated_alpha"], "emulated_alpha_err": rep_c["emulated_alpha_err"],
                "emulated_alpha_pred": em_alpha_pred,
            })
        mitigation_closure["pair3_counter_stretch_sweep"] = cs_sweep

        # Pair 5a: Exp2B seeing-blend slope d_alpha/d_lnFWHM with fixnoise OFF vs ON
        p_nofix = cf_dir / "no_fixnoise.parquet"
        if p_nofix.exists():
            dn = extract_features_and_targets(load_parquet_table(p_nofix))
            nsn, _ = _eval_emulator_arms(model, dn, shear_step=step, seed=777)
            w_no_o = np.where(_wl_mask_oracle(dn), dn["pop_weight"], 0.0)
            w_no_e = np.where((nsn["log_s2n"] >= 1.0) & (nsn["log_t_ratio"] >= math.log10(0.4)), nsn["p_det"] * dn["pop_weight"], 0.0)
            s_off_o = _measure_alpha_slope_lnfwhm(dn["e_obs"], dn["e_psf"], dn["inputs"]["fwhm_r"], w_no_o, 0.72)
            s_off_e = _measure_alpha_slope_lnfwhm(nsn["e"], dn["e_psf"], dn["inputs"]["fwhm_r"], w_no_e, 0.72)
            s_on_o = _measure_alpha_slope_lnfwhm(data["e_obs"], data["e_psf"], data["inputs"]["fwhm_r"], w0_o_wl, 0.72)
            s_on_e = _measure_alpha_slope_lnfwhm(ns_emu["e"], data["e_psf"], data["inputs"]["fwhm_r"], w0_e_wl, 0.72)
            def _pred_slope(alpha_p, fwhm_a, w_a, r_sc):
                ok = np.isfinite(alpha_p) & (w_a > 0)
                edges = np.quantile(fwhm_a[ok], [0.0, 0.25, 0.50, 0.75, 1.0])
                xs, ys = [], []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = ok & (fwhm_a >= lo) & (fwhm_a <= hi + 1e-9)
                    if m.sum() < 40:
                        continue
                    xs.append(float(np.mean(np.log(fwhm_a[m] / 0.72))))
                    ys.append(float(np.sum(w_a[m] * alpha_p[m]) / max(float(w_a[m].sum()), 1e-12)) / max(r_sc, 0.2))
                return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else float("nan")

            s_off_e_pred = _pred_slope(nsn["alpha_pred"], dn["inputs"]["fwhm_r"], w_no_e, 0.72)
            s_on_e_pred = _pred_slope(ns_emu["alpha_pred"], data["inputs"]["fwhm_r"], w0_e_wl, 0.72)
            mitigation_closure["pair5_fixnoise_seeing_slope"] = {
                "oracle_off": s_off_o, "emulated_off": s_off_e, "emulated_pred_off": s_off_e_pred,
                "oracle_on": s_on_o, "emulated_on": s_on_e, "emulated_pred_on": s_on_e_pred,
                "oracle_reduction_frac": float(1.0 - abs(s_on_o) / max(abs(s_off_o), 1e-6)),
                "emulated_reduction_frac": float(1.0 - abs(s_on_e) / max(abs(s_off_e), 1e-6)),
                "emulated_pred_reduction_frac": float(1.0 - abs(s_on_e_pred) / max(abs(s_off_e_pred), 1e-6)),
            }

        # Pair 5c: Matched-PSF Balrog shift (no_matched_psf vs matched_psf)
        p_nomp = cf_dir / "no_matched_psf.parquet"
        if p_nomp.exists():
            dm = extract_features_and_targets(load_parquet_table(p_nomp))
            nsm, armm = _eval_emulator_arms(model, dm, shear_step=step, seed=777)
            rep_mp = closure.regime_shear_closure(
                {a: {"e": dm["e_arms"][a], "weight": np.where(_wl_mask_arm_oracle(dm, a), dm["pop_weight"], 0.0)} for a in ("1p", "1m", "2p", "2m")},
                {a: {"e": armm[a]["e"], "weight": np.where((armm[a]["log_s2n"] >= 1.0) & (armm[a]["log_t_ratio"] >= math.log10(0.4)), armm[a]["weight"], 0.0)} for a in ("1p", "1m", "2p", "2m")},
                shear_step=step, regimes={"all_wl": np.ones(dm["n"], dtype=bool)},
                metacal_r_oracle=dm["rg_metacal"], metacal_r_emulated=nsm["rg_metacal"],
                noshear_weight_oracle=np.where(_wl_mask_oracle(dm), dm["pop_weight"], 0.0),
                noshear_weight_emulated=np.where((nsm["log_s2n"] >= 1.0) & (nsm["log_t_ratio"] >= math.log10(0.4)), nsm["p_det"] * dm["pop_weight"], 0.0),
            )["all_wl"]
            mitigation_closure["pair5_matched_psf_shift"] = {
                "oracle_m_unmatched": rep_mp["oracle_m"], "oracle_m_matched": shear_regimes["all_wl"]["oracle_m"],
                "emulated_m_unmatched": rep_mp["emulated_m"], "emulated_m_matched": shear_regimes["all_wl"]["emulated_m"],
                "oracle_delta_m": shear_regimes["all_wl"]["oracle_m"] - rep_mp["oracle_m"],
                "emulated_delta_m": shear_regimes["all_wl"]["emulated_m"] - rep_mp["emulated_m"],
            }

        # Pair 6: Tractor sky_0p00 vs sky_0p50 (nominal SKYSIG>5 gated) vs sky_1p00 (global sky=True)
        sky_sweep = []
        for sk_val, src_obj in ((0.0, cf_dir / "sky_0p00.parquet"), (0.5, None), (1.0, cf_dir / "sky_1p00.parquet")):
            ds = data if src_obj is None else extract_features_and_targets(load_parquet_table(src_obj))
            nss = ns_emu if src_obj is None else _eval_emulator_arms(model, ds, shear_step=step, seed=777)[0]
            clean_m = ds["detected"] & (ds["inputs"]["stray_light_amp"] < 1.5)
            stray_m = ds["detected"] & (ds["inputs"]["stray_light_amp"] >= 4.0)
            q_co = closure._wquantiles(ds["outputs"]["dmag_i"][clean_m], np.ones(clean_m.sum()), (0.16, 0.50, 0.84))
            q_ce = closure._wquantiles(nss["dmag_i"][clean_m], nss["p_det"][clean_m], (0.16, 0.50, 0.84))
            q_so = closure._wquantiles(ds["outputs"]["dmag_i"][stray_m], np.ones(stray_m.sum()), (0.16, 0.50, 0.84))
            q_se = closure._wquantiles(nss["dmag_i"][stray_m], nss["p_det"][stray_m], (0.16, 0.50, 0.84))
            sky_sweep.append({
                "mit_tractor_sky": sk_val,
                "clean_scatter_oracle": float(0.5 * (q_co[2] - q_co[0])),
                "clean_scatter_emulated": float(0.5 * (q_ce[2] - q_ce[0])),
                "stray_bias_oracle": float(q_so[1]),
                "stray_bias_emulated": float(q_se[1]),
            })
        mitigation_closure["pair6_tractor_sky_tradeoff"] = sky_sweep

        # Pair 1 & Pair 2 & Pair 4 summaries (chromatic slope, star-split variance, noisy-S/N niter>=100 rate)
        p_noch = cf_dir / "no_chromatic.parquet"
        if p_noch.exists():
            dch = extract_features_and_targets(load_parquet_table(p_noch))
            nsch, _ = _eval_emulator_arms(model, dch, shear_step=step, seed=777)
            # Measure chromatic slope d(alpha)/d(b_ln) on unmitigated vs mitigated
            blue_m = dch["inputs"]["b_ln_true"] > np.median(dch["inputs"]["b_ln_true"])
            red_m = ~blue_m
            w_o0 = np.where(_wl_mask_oracle(dch), dch["pop_weight"], 0.0)
            w_e0 = np.where((nsch["log_s2n"] >= 1.0) & (nsch["log_t_ratio"] >= math.log10(0.4)), nsch["p_det"] * dch["pop_weight"], 0.0)
            def _a_sub(e_a, ep_a, w_a, m_a):
                a1, _ = closure._weighted_slope(e_a[m_a, 0], ep_a[m_a, 0], w_a[m_a])
                a2, _ = closure._weighted_slope(e_a[m_a, 1], ep_a[m_a, 1], w_a[m_a])
                return 0.5 * (a1 + a2)
            mitigation_closure["pair1_chromatic_alpha_split"] = {
                "oracle_off_diff_blue_minus_red": float(_a_sub(dch["e_obs"], dch["e_psf"], w_o0, blue_m) - _a_sub(dch["e_obs"], dch["e_psf"], w_o0, red_m)),
                "emulated_off_diff_blue_minus_red": float(_a_sub(nsch["e"], dch["e_psf"], w_e0, blue_m) - _a_sub(nsch["e"], dch["e_psf"], w_e0, red_m)),
                "oracle_on_diff_blue_minus_red": float(_a_sub(data["e_obs"], data["e_psf"], w0_o_wl, blue_m) - _a_sub(data["e_obs"], data["e_psf"], w0_o_wl, red_m)),
                "emulated_on_diff_blue_minus_red": float(_a_sub(ns_emu["e"], data["e_psf"], w0_e_wl, blue_m) - _a_sub(ns_emu["e"], data["e_psf"], w0_e_wl, red_m)),
            }

        p_unmit = cf_dir / "unmitigated.parquet"
        if p_unmit.exists():
            du = extract_features_and_targets(load_parquet_table(p_unmit))
            nsu, _ = _eval_emulator_arms(model, du, shear_step=step, seed=777)
            sel_inf_o = du["detected"] & (du["snr_flux_err"] >= 10.0) & (du["snr_flux_err"] < 13.0)
            sel_inf_e = (nsu["log_snr_fluxerr"] >= math.log10(10.0)) & (nsu["log_snr_fluxerr"] < math.log10(13.0))
            mitigation_closure["pair4_noisy_snr_10_13"] = {
                "oracle_med_true_s2n": float(np.median(du["s2n"][sel_inf_o])) if sel_inf_o.sum() > 0 else float("nan"),
                "emulated_med_true_s2n": float(10.0 ** closure._wquantiles(nsu["log_s2n"][sel_inf_e], nsu["p_det"][sel_inf_e], (0.5,))[0]),
                "oracle_niter100_frac": float(np.mean(du["niter"][sel_inf_o] >= 99)) if sel_inf_o.sum() > 0 else float("nan"),
                "emulated_niter100_frac": float(np.average((nsu["log_niter"][sel_inf_e] >= math.log10(95.0)).astype(float), weights=nsu["p_det"][sel_inf_e])),
            }

    # 6. GPU throughput & speedup benchmark
    n_bench = 200_000
    idx_b = np.arange(n_bench) % n
    inp_b = {k: jnp.asarray(v[idx_b], dtype=jnp.float32) for k, v in data["inputs"].items()}
    e_int_b = jnp.asarray(data["e_int"][idx_b], dtype=jnp.float32)
    e_psf_b = jnp.asarray(data["e_psf"][idx_b], dtype=jnp.float32)
    g_b = jnp.zeros((n_bench, 2), dtype=jnp.float32)
    lat_b = transfer.draw_latents(jax.random.key(99), model, n_bench, dtype=jnp.float32)

    @jax.jit
    def _apply_bench(inp_x, lat_x):
        return transfer.apply(model, inp_x, lat_x, selection="expected", e_int=e_int_b, e_psf=e_psf_b, gamma=g_b, chunk_size=65_536)

    _ = jax.block_until_ready(_apply_bench(inp_b, lat_b))
    tb0 = time.perf_counter()
    for _ in range(5):
        _ = jax.block_until_ready(_apply_bench(inp_b, lat_b))
    dt_call = (time.perf_counter() - tb0) / 5.0
    obj_per_sec = n_bench / dt_call
    emu_s_per_tile = 18_000.0 / obj_per_sec
    speedup_vs_pixel = 250.0 / emu_s_per_tile

    tomo_m_pulls = [abs(shear_regimes[f"tomo_bin_{b}"]["pull_m_sigma"]) for b in range(N_TOMO_BINS) if np.isfinite(shear_regimes[f"tomo_bin_{b}"].get("pull_m_sigma", float("nan")))]
    tomo_m_diffs = [shear_regimes[f"tomo_bin_{b}"]["diff_m"] for b in range(N_TOMO_BINS) if np.isfinite(shear_regimes[f"tomo_bin_{b}"].get("diff_m", float("nan")))]
    tomo_m_rms = float(np.sqrt(np.mean(np.square(tomo_m_diffs)))) if tomo_m_diffs else float("nan")
    max_tomo_pull = float(max(tomo_m_pulls)) if tomo_m_pulls else float("nan")

    report = {
        "oracle_source": meta["oracle_source"],
        "tomo_edges": tomo_edges.tolist(),
        "n_held_out_tiles": len(meta["tile_ids"]),
        "held_out_tile_ids": meta["tile_ids"],
        "n_objects": n,
        "shear_step": step,
        "detection": {
            "calibration": cal, "completeness_mag": comp_mag,
            "completeness_rnear": comp_rnear, "psf_det_status": psf_det_closure,
        },
        "tractor_colours": colour_closure,
        "tractor_and_shape_diagnostics": tractor_diag,
        "frostz_tomography": frostz_closure,
        "shear_regimes": shear_regimes,
        "closed_loop_6pair_mitigation_closure": mitigation_closure,
        "summary": {
            "det_auc": cal["auc"], "det_ece": cal["ece"], "det_brier": cal["brier"],
            "max_colour_bias_diff": max(abs(v["diff_bias"]) for v in colour_closure.values()),
            "tomo_m_rms": tomo_m_rms, "max_tomo_m_pull_sigma": max_tomo_pull,
            "all_wl_oracle_m": shear_regimes["all_wl"]["oracle_m"],
            "all_wl_emulated_m": shear_regimes["all_wl"]["emulated_m"],
            "all_wl_pull_sigma": shear_regimes["all_wl"]["pull_m_sigma"],
            "close_blend_oracle_m": shear_regimes["close_blend_lt1p5"]["oracle_m"],
            "close_blend_emulated_m": shear_regimes["close_blend_lt1p5"]["emulated_m"],
            "close_blend_pull_sigma": shear_regimes["close_blend_lt1p5"]["pull_m_sigma"],
            "faint_compact_oracle_m": shear_regimes["iso_faint_compact"]["oracle_m"],
            "faint_compact_emulated_m": shear_regimes["iso_faint_compact"]["emulated_m"],
            "faint_compact_pull_sigma": shear_regimes["iso_faint_compact"]["pull_m_sigma"],
            "device": str(jax.devices()[0]),
            "throughput_obj_per_sec": obj_per_sec,
            "emu_sec_per_tile": emu_s_per_tile,
            "speedup_vs_pixel_oracle": speedup_vs_pixel,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    s = report["summary"]
    print(
        f"Closed-loop closure done ({time.perf_counter() - t0:.1f}s):\n"
        f"  Detection: AUC={s['det_auc']:.4f}, ECE={s['det_ece']:.4f} | Colours max |dbias|={s['max_colour_bias_diff']:.4f} mag\n"
        f"  All WL m: ora={s['all_wl_oracle_m']*1e3:+.2f} vs emu={s['all_wl_emulated_m']*1e3:+.2f} x10^-3 ({s['all_wl_pull_sigma']:+.2f}σ)\n"
        f"  Close blends (<1.5\"): ora={s['close_blend_oracle_m']*1e3:+.1f} vs emu={s['close_blend_emulated_m']*1e3:+.1f} x10^-3 ({s['close_blend_pull_sigma']:+.2f}σ)\n"
        f"  Faint compact iso: ora={s['faint_compact_oracle_m']*1e3:+.1f} vs emu={s['faint_compact_emulated_m']*1e3:+.1f} x10^-3 ({s['faint_compact_pull_sigma']:+.2f}σ)\n"
        f"  4-bin tomo m RMS={s['tomo_m_rms']*1e3:.2f} x10^-3 (max pull={s['max_tomo_m_pull_sigma']:.2f}σ)\n"
        f"  H100 speed: {s['throughput_obj_per_sec']/1e6:.2f}M obj/s ({s['speedup_vs_pixel_oracle']:,.0f}x vs pixel oracle)",
        flush=True,
    )
    if "pair3_counter_stretch_sweep" in mitigation_closure:
        print("  Pair 3 counter_psf_strength alpha sweep:", flush=True)
        for row in mitigation_closure["pair3_counter_stretch_sweep"]:
            print(f"    cs={row['counter_psf_strength']:.2f}: ora={row['oracle_alpha']:+.4f}±{row['oracle_alpha_err']:.4f}, emu={row['emulated_alpha']:+.4f} (pred={row['emulated_alpha_pred']:+.4f})", flush=True)
    if "pair5_fixnoise_seeing_slope" in mitigation_closure:
        f5 = mitigation_closure["pair5_fixnoise_seeing_slope"]
        print(
            f"  Pair 5 fixnoise d_alpha/d_lnFWHM: ora {f5['oracle_off']:+.3f} -> {f5['oracle_on']:+.3f} ({f5['oracle_reduction_frac']*100:.0f}% cut) | "
            f"emu_pred {f5['emulated_pred_off']:+.3f} -> {f5['emulated_pred_on']:+.3f} ({f5['emulated_pred_reduction_frac']*100:.0f}% cut)",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# Subcommand 4: sample-eff
# ---------------------------------------------------------------------------


def _select_active_tiles(tile_meta: list[dict[str, Any]], k: int) -> list[str]:
    feats = np.array([
        [
            float(t.get("fwhm_r_med", t.get("spec", {}).get("seeing_r", 0.72))),
            float(t.get("depth_r_med", 24.9 + float(t.get("spec", {}).get("depth_shift_mag", 0.0)))),
            float(t.get("blend_frac", t.get("spec", {}).get("cluster_pair_fraction", 0.15))),
            float(t.get("faint_bg_med", t.get("spec", {}).get("faint_bg_density", 80.0))),
        ]
        for t in tile_meta
    ], dtype=np.float64)
    z = (feats - feats.mean(axis=0)) / np.maximum(feats.std(axis=0), 1e-6)
    k = min(k, len(tile_meta))
    chosen = [int(np.argmax(np.linalg.norm(z, axis=1)))]
    while len(chosen) < k:
        dists = np.min(np.stack([np.linalg.norm(z - z[c], axis=1) for c in chosen], axis=0), axis=0)
        dists[chosen] = -1.0
        chosen.append(int(np.argmax(dists)))
    return [str(tile_meta[i]["tile_id"]) for i in chosen]


def cmd_sample_eff(oracle_dir: Path, out_json: Path, *, n_seeds: int = 3, fast: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    from narcissus.observe import closure

    raw_ho, meta_ho = load_oracle_dataset(oracle_dir, split="held_out")
    tomo_edges = meta_ho["tomo_edges"]
    ho = extract_features_and_targets(raw_ho, tomo_edges=tomo_edges)
    step = meta_ho["shear_step"]
    manifest = meta_ho["manifest"]
    train_tiles = [t for t in manifest.get("tiles", []) if t.get("split") == "train"]
    n_max = len(train_tiles)
    budgets = [b for b in (2, 5, 10, 20, 32, 40) if b <= n_max]
    if n_max not in budgets:
        budgets.append(n_max)
    print(f"Running closed-loop sample-efficiency curve across {budgets} tiles (n_max={n_max})...", flush=True)

    ora_wl_arms = {a: {"e": ho["e_arms"][a], "weight": np.where(_wl_mask_arm_oracle(ho, a), ho["pop_weight"], 0.0)} for a in ("1p", "1m", "2p", "2m")}
    w0_o_wl = np.where(_wl_mask_oracle(ho), ho["pop_weight"], 0.0)
    z_true, r_near, mag_r, hlr = ho["inputs"]["z_true"], ho["inputs"]["r_near"], ho["inputs"]["mag_r"], ho["inputs"]["hlr"]
    regimes = {
        "all_wl": np.ones(ho["n"], dtype=bool),
        "tomo_bin_0": (z_true >= tomo_edges[0]) & (z_true < tomo_edges[1]),
        "tomo_bin_1": (z_true >= tomo_edges[1]) & (z_true < tomo_edges[2]),
        "tomo_bin_2": (z_true >= tomo_edges[2]) & (z_true < tomo_edges[3]),
        "tomo_bin_3": (z_true >= tomo_edges[3]) & (z_true < tomo_edges[4]),
        "close_blend": r_near < 1.5,
        "faint_compact": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25),
    }

    def _eval_subset(tids: list[str], seed: int) -> dict[str, float]:
        raw_sub, _ = load_oracle_dataset(oracle_dir, tile_ids=set(tids))
        d_sub = extract_features_and_targets(raw_sub, tomo_edges=tomo_edges)
        model = fit_5stage_model(
            d_sub, shear_step=step, seed=seed,
            epochs_scale=0.55 if fast else 0.75, verbose=False,
        )
        ns_e, e_arms = _eval_emulator_arms(model, ho, shear_step=step, seed=777)
        emu_wl_arms = {
            a: {"e": e_arms[a]["e"], "weight": np.where((e_arms[a]["log_s2n"] >= 1.0) & (e_arms[a]["log_t_ratio"] >= math.log10(0.4)), e_arms[a]["weight"], 0.0)}
            for a in ("1p", "1m", "2p", "2m")
        }
        w0_e_wl = np.where((ns_e["log_s2n"] >= 1.0) & (ns_e["log_t_ratio"] >= math.log10(0.4)), ns_e["p_det"] * ho["pop_weight"], 0.0)
        sr = closure.regime_shear_closure(
            ora_wl_arms, emu_wl_arms, shear_step=step, regimes=regimes,
            metacal_r_oracle=ho["rg_metacal"], metacal_r_emulated=ns_e["rg_metacal"],
            noshear_weight_oracle=w0_o_wl, noshear_weight_emulated=w0_e_wl,
        )
        cal = closure._calibration(ho["detected"].astype(np.float64), ns_e["p_det"].astype(np.float64), 10)
        return {
            "n_tiles": len(tids), "n_train_obj": int(d_sub["n"]),
            "det_auc": float(cal["auc"]), "det_ece": float(cal["ece"]),
            "all_wl_abs_dm": float(abs(sr["all_wl"]["diff_m"])),
            "tomo_m_rms": float(np.sqrt(np.mean([sr[f"tomo_bin_{b}"]["diff_m"] ** 2 for b in range(N_TOMO_BINS)]))),
            "close_blend_abs_dm": float(abs(sr["close_blend"]["diff_m"])),
            "faint_compact_abs_dm": float(abs(sr["faint_compact"]["diff_m"])),
        }

    rng = np.random.default_rng(1234)
    curves: dict[str, list[dict[str, Any]]] = {"random": [], "active_stratified": []}
    all_train_ids = [str(t["tile_id"]) for t in train_tiles]
    for nb in budgets:
        n_rep = 1 if nb == n_max else n_seeds
        runs_r = [_eval_subset(rng.choice(all_train_ids, size=nb, replace=False).tolist(), 200 + 31 * nb + si) for si in range(n_rep)]
        curves["random"].append({
            "n_tiles": nb,
            "tomo_m_rms_mean": float(np.mean([r["tomo_m_rms"] for r in runs_r])),
            "tomo_m_rms_std": float(np.std([r["tomo_m_rms"] for r in runs_r])),
            "all_wl_abs_dm_mean": float(np.mean([r["all_wl_abs_dm"] for r in runs_r])),
            "close_blend_abs_dm_mean": float(np.mean([r["close_blend_abs_dm"] for r in runs_r])),
            "faint_compact_abs_dm_mean": float(np.mean([r["faint_compact_abs_dm"] for r in runs_r])),
            "det_auc_mean": float(np.mean([r["det_auc"] for r in runs_r])),
            "runs": runs_r,
        })
        active_ids = _select_active_tiles(train_tiles, nb)
        runs_a = [_eval_subset(active_ids, 500 + 31 * nb + si) for si in range(min(2, n_rep))]
        curves["active_stratified"].append({
            "n_tiles": nb, "selected_tiles": active_ids,
            "tomo_m_rms_mean": float(np.mean([r["tomo_m_rms"] for r in runs_a])),
            "tomo_m_rms_std": float(np.std([r["tomo_m_rms"] for r in runs_a])),
            "all_wl_abs_dm_mean": float(np.mean([r["all_wl_abs_dm"] for r in runs_a])),
            "close_blend_abs_dm_mean": float(np.mean([r["close_blend_abs_dm"] for r in runs_a])),
            "faint_compact_abs_dm_mean": float(np.mean([r["faint_compact_abs_dm"] for r in runs_a])),
            "det_auc_mean": float(np.mean([r["det_auc"] for r in runs_a])),
            "runs": runs_a,
        })
        print(
            f"  N={nb:2d}: random tomo_m_rms={curves['random'][-1]['tomo_m_rms_mean']*1e3:.2f}e-3 | "
            f"active={curves['active_stratified'][-1]['tomo_m_rms_mean']*1e3:.2f}e-3 ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    fits = {}
    for strat in ("random", "active_stratified"):
        ns_arr = np.array([c["n_tiles"] for c in curves[strat]], dtype=np.float64)
        ys_arr = np.maximum(np.array([c["tomo_m_rms_mean"] for c in curves[strat]], dtype=np.float64), 1e-4)
        slope, intercept = np.polyfit(np.log(ns_arr), np.log(ys_arr), 1)
        alpha, amp = float(-slope), float(np.exp(intercept))
        n_req = float((amp / 2e-3) ** (1.0 / max(alpha, 0.1))) if amp > 2e-3 else float(ns_arr[0])
        fits[strat] = {"amp": amp, "alpha": alpha, "tiles_for_2e3": n_req}

    out = {"oracle_source": meta_ho["oracle_source"], "budgets": budgets, "curves": curves, "power_law_fits": fits}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"Sample-efficiency done ({time.perf_counter()-t0:.1f}s): tiles for <2e-3: random={fits['random']['tiles_for_2e3']:.1f}, active={fits['active_stratified']['tiles_for_2e3']:.1f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Subcommand 5: optimise (JOINT Differentiable Closed-Loop Co-Optimization!)
# ---------------------------------------------------------------------------


def _make_unions_fisher_fn():
    """15-parameter UNIONS 4-bin cosmic-shear Fisher `sigma(S8)` including coherent PSF-leakage & B-mode additive power."""
    import jax
    import jax.numpy as jnp
    from narcissus.cosmology import spectra, theory

    z_mid = jnp.asarray(0.5 * (Z_HIST_EDGES[:-1] + Z_HIST_EDGES[1:]), dtype=jnp.float64)
    ii, jj = np.triu_indices(N_TOMO_BINS)
    n_modes = jnp.asarray(ELL_MODES, dtype=jnp.float64)
    # Empirical UNIONS PSF-ellipticity power spectrum template C_ell^{PSF} (peaking ~2e-8 at ell~100, falling as ell^-1.2)
    cl_psf_ell = jnp.asarray(1.8e-8 * (ELL_CENTERS / 100.0) ** (-1.15), dtype=jnp.float64)
    theta0 = jnp.array(
        [0.785, 0.30, 0.69, 0.965, 0.048, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64
    )
    cosmo_prior = jnp.array([1e4, 1e4, 0.05, 0.05, 0.005, 2.0, 3.0], dtype=jnp.float64)

    def fisher_sigma_s8(nz, n_eff, sigma_e, r_total, sig_dz, sig_m, add_sys_var_b):
        """`add_sys_var_b` is per-bin coherent additive PSF-leakage + B-mode systematic power multiplier."""
        noise_b = (sigma_e / jnp.maximum(r_total, 1e-4)) ** 2 / (jnp.maximum(n_eff, 1e-6) * ARCMIN2_PER_SR)

        def data_vec(theta):
            s8, om, h, ns, ob, a_ia, eta_ia = theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6]
            dz, m = theta[7:11], theta[11:15]
            cosmo = theory.Cosmology(
                omega_m=om, omega_b=ob, h=h, n_s=ns, sigma_8=s8 / jnp.sqrt(om / 0.3), A_s=None, m_nu=0.06
            )
            nz_s = spectra.shift_stretch_nz(z_mid, nz, shift=dz)
            cl = spectra.angular_cls(
                cosmo, [spectra.WeakLensing(z_mid, nz_s, a1=a_ia, eta1=eta_ia)],
                ELL_CENTERS, theory.nonlinear_matter_power, ell_limber=-1,
            )
            scale = (1.0 + m)[:, None] * (1.0 + m)[None, :]
            return (cl * scale[:, :, None])[ii, jj, :]

        cl0 = data_vec(theta0)
        J = jax.jacfwd(data_vec)(theta0)
        c_tot = (
            jnp.zeros((N_TOMO_BINS, N_TOMO_BINS, len(ELL_CENTERS)), dtype=jnp.float64)
            .at[ii, jj, :].set(cl0).at[jj, ii, :].set(cl0)
        )
        # Add shape noise + coherent PSF leakage / fit-noise B-mode systematic covariance
        c_add = jnp.diag(add_sys_var_b)[:, :, None] * cl_psf_ell[None, None, :]
        c_tot = c_tot + jnp.diag(noise_b)[:, :, None] + c_add
        cov = (
            c_tot[ii[:, None], ii[None, :]] * c_tot[jj[:, None], jj[None, :]]
            + c_tot[ii[:, None], jj[None, :]] * c_tot[jj[:, None], ii[None, :]]
        ) / n_modes[None, None, :]

        F = jnp.sum(jax.vmap(lambda j_l, c_l: j_l.T @ jnp.linalg.solve(c_l, j_l), in_axes=(1, 2))(J, cov), axis=0)
        prior_sig = jnp.concatenate([cosmo_prior, sig_dz, sig_m])
        F = F + jnp.diag(1.0 / prior_sig**2)
        return jnp.sqrt(jnp.linalg.inv(F)[0, 0])

    return fisher_sigma_s8


def _closed_loop_budget_jax(s: Mapping[str, Any], knobs: Mapping[str, Any], budget: Mapping[str, float]):
    """Differentiable 6-pair closed-loop calibration & additive-systematics budget."""
    import jax
    import jax.numpy as jnp

    m_est = s["R_total"] / jnp.maximum(s["moments"]["rg_metacal"], 0.15) - 1.0
    k_chrom = knobs["mit_chromatic_psf"]
    k_split = knobs["mit_star_split"]
    k_snr = knobs["mit_matched_snr"]
    k_mpsf = knobs["mit_matched_psf"]

    # 1. Multiplicative shear budget (Pairs 1, 3, 4, 5)
    n_bal_eff = jnp.maximum(budget["n_bal_per_neff"] * s["n_eff"], 100.0)
    sig_m_stat = jnp.sqrt(jnp.maximum(s["moments"]["e_score_sq"], 1e-4) / n_bal_eff) / jnp.maximum(s["R_total"], 0.15)
    sig_m_balrog = budget["f_m_sys"] * jnp.sqrt(m_est**2 + (2e-3) ** 2)
    # Chromatic + mismatched-PSF residual dT/T (plus tiny 1.5% star-split single-half PSF variance cost)
    dT_eff = (budget["psf_dT_floor"] * (1.0 + 0.08 * k_split) + 0.0045 * (1.0 - k_chrom) + 0.0049 * (1.0 - k_mpsf))
    sig_m_psf = dT_eff * s["moments"]["inv_t_ratio"]
    # Pair 4: noisy-S/N S/N<13 selection miscalibration & niter>=100 bias penalty
    sig_m_noisysnr = 0.014 * (1.0 - k_snr) + 0.045 * s["moments"]["f_niter100"]
    sig_m = jnp.sqrt(sig_m_stat**2 + sig_m_balrog**2 + sig_m_psf**2 + sig_m_noisysnr**2)

    # 2. Coherent additive PSF leakage & PSF-fit-noise B-mode systematic power (Pairs 1, 2, 3, 4, 5!)
    # Scaled in units of C_ell^{PSF}: (alpha_mean / R)^2 + 0.25 * (alpha_rms / R)^2 + star-fit-noise B-mode floor!
    r_safe = jnp.maximum(s["R_total"], 0.15)
    alpha_mean_cal = s["alpha_psf"] / r_safe
    alpha_rms_cal = s["alpha_psf_rms"] / r_safe
    # Add explicit coherent close-pair & seeing-coupled alpha^2 + PSF-fit noise B-mode floor
    add_leak_b = 18.0 * (alpha_mean_cal**2) + 4.5 * (alpha_rms_cal**2)
    add_bfit_b = 3.5 * ((1.0 - 0.92 * k_split) ** 2) * (s["moments"]["psf_fit_var"] / 2e-4) / (r_safe**2)
    add_sys_var_b = add_leak_b + add_bfit_b

    # 3. Photo-z calibration budget (Pair 6: blend colour pull + SKYSIG stray-light bias vs sky=True scatter!)
    sig_dz_blend = budget["c_dz_fracflux"] * s["moments"]["fracflux"] + budget["c_dz_rchisq"] * jnp.maximum(s["moments"]["rchisq"] - 1.0, 0.0)
    # Pair 6 non-monotonic trade-off:
    #   - Unmitigated stray-light i-spike bias at high SKYSIG when thresh=10*(1-k_sky) > SKYSIG
    #   - Clean-galaxy colour scatter (+11.5%) when thresh < SKYSIG (global sky=True at k_sky -> 1)
    #   Directly measured via emulator moments `unmit_stray_risk` & `dz_phot_var`!
    sig_dz_stray = 0.16 * s["moments"]["unmit_stray_risk"]
    sig_dz_scatter = 0.065 * jnp.sqrt(jnp.maximum(s["moments"]["dz_phot_sq"], 1e-5))
    sig_dz_faint = budget["c_dz_faint"] * jax.nn.softplus(s["moments"]["mean_mag_r"] - 23.0)
    sig_dz = jnp.sqrt(budget["sig_dz_floor"] ** 2 + sig_dz_blend**2 + sig_dz_stray**2 + sig_dz_scatter**2 + sig_dz_faint**2)
    return sig_dz, sig_m, add_sys_var_b, m_est


def _closed_loop_budget_np(n_eff, r_total, alpha_mean, alpha_rms, moments, knobs: Mapping[str, float], budget: Mapping[str, float]):
    m_est = r_total / np.maximum(moments["rg_metacal"], 0.15) - 1.0
    k_chrom, k_split, k_snr, k_mpsf = knobs["mit_chromatic_psf"], knobs["mit_star_split"], knobs["mit_matched_snr"], knobs["mit_matched_psf"]
    n_bal_eff = np.maximum(budget["n_bal_per_neff"] * n_eff, 100.0)
    sig_m_stat = np.sqrt(np.maximum(moments["e_score_sq"], 1e-4) / n_bal_eff) / np.maximum(r_total, 0.15)
    sig_m_balrog = budget["f_m_sys"] * np.sqrt(m_est**2 + (2e-3) ** 2)
    dT_eff = budget["psf_dT_floor"] * (1.0 + 0.08 * k_split) + 0.0045 * (1.0 - k_chrom) + 0.0049 * (1.0 - k_mpsf)
    sig_m_psf = dT_eff * moments["inv_t_ratio"]
    sig_m_noisysnr = 0.014 * (1.0 - k_snr) + 0.045 * moments["f_niter100"]
    sig_m = np.sqrt(sig_m_stat**2 + sig_m_balrog**2 + sig_m_psf**2 + sig_m_noisysnr**2)

    r_safe = np.maximum(r_total, 0.15)
    add_sys_var_b = (
        18.0 * (alpha_mean / r_safe) ** 2
        + 4.5 * (alpha_rms / r_safe) ** 2
        + 3.5 * ((1.0 - 0.92 * k_split) ** 2) * (moments["psf_fit_var"] / 2e-4) / (r_safe**2)
    )
    sig_dz_blend = budget["c_dz_fracflux"] * moments["fracflux"] + budget["c_dz_rchisq"] * np.maximum(moments["rchisq"] - 1.0, 0.0)
    sig_dz_stray = 0.16 * moments["unmit_stray_risk"]
    sig_dz_scatter = 0.065 * np.sqrt(np.maximum(moments["dz_phot_sq"], 1e-5))
    sig_dz_faint = budget["c_dz_faint"] * np.log1p(np.exp(np.clip(moments["mean_mag_r"] - 23.0, -20.0, 20.0)))
    sig_dz = np.sqrt(budget["sig_dz_floor"] ** 2 + sig_dz_blend**2 + sig_dz_stray**2 + sig_dz_scatter**2 + sig_dz_faint**2)
    return sig_dz, sig_m, add_sys_var_b, m_est


def _smooth_cut_weight_jax(y, phi, inp):
    """5 smooth cuts on `(s2n_eff, t_ratio, rchisq, fracflux, r_near)` + smooth `niter<100` when `mit_matched_snr` active."""
    import jax
    import jax.numpy as jnp

    k_snr = inp["mit_matched_snr"][:, None, None]
    lsnr_eff = (1.0 - k_snr) * y["log_snr_fluxerr"] + k_snr * y["log_s2n"]
    w_s = jax.nn.sigmoid((lsnr_eff - phi[0]) / 0.03)
    w_t = jax.nn.sigmoid((y["log_t_ratio"] - phi[1]) / 0.03)
    w_c = jax.nn.sigmoid((phi[2] - y["log_rchisq_r"]) / 0.04)
    ff = 0.1 * jnp.sinh(jnp.clip(y["fracflux_r_t"], -6.0, 6.0))
    w_f = jax.nn.sigmoid((phi[3] - ff) / 0.05)
    w_r = jax.nn.sigmoid((inp["r_near"][:, None, None] - phi[4]) / 0.12)
    # Pair 4: niter < 100 guard active with mit_matched_snr
    w_ni = (1.0 - k_snr) + k_snr * jax.nn.sigmoid((math.log10(95.0) - y["log_niter"]) / 0.04)
    return w_s * w_t * w_c * w_f * w_r * w_ni


def _continuous_weight_jax(y, phi, inp):
    """16-parameter continuous per-galaxy shear weight over ALL Stage 2-5 observables.

    Uses: `NGMIX_SNR` (via `mit_matched_snr`), `T/T_PSF`, Tractor `rchisq`, `fracflux`,
    `SKYSIG_i`, `niter`, `e_score`, `blend_prox = 1/(r_near+0.25)`, and `N_blend_true`.
    """
    import jax
    import jax.numpy as jnp

    k_snr = inp["mit_matched_snr"][:, None, None]
    lsnr_eff = (1.0 - k_snr) * y["log_snr_fluxerr"] + k_snr * y["log_s2n"]
    floor = (
        jax.nn.sigmoid((lsnr_eff - math.log10(7.5)) / 0.03)
        * jax.nn.sigmoid((y["log_t_ratio"] - math.log10(0.28)) / 0.03)
        * jax.nn.sigmoid((math.log10(95.0) - y["log_niter"]) / 0.04)
    )
    u_s = (lsnr_eff - 1.3) / 0.4
    u_t = (y["log_t_ratio"] - (-0.1)) / 0.35
    u_c = (y["log_rchisq_r"] - 0.1) / 0.25
    u_f = (y["fracflux_r_t"] - 0.5) / 0.8
    u_k = (y["skysig_i"] - 2.0) / 3.0
    u_e = (y["log_e_score"] - (-1.0)) / 0.3
    u_p = (inp["blend_prox"][:, None, None] - 0.35) / 0.35
    u_n = (inp["n_blend_true"][:, None, None] - 0.4) / 0.8

    lin = (
        phi[0] * u_s + phi[1] * u_t + phi[2] * u_c + phi[3] * u_f
        + phi[4] * u_k + phi[5] * u_e + phi[6] * u_p + phi[7] * u_n
    )
    quad = (
        phi[8] * u_s * u_s + phi[9] * u_t * u_t + phi[10] * u_f * u_f + phi[11] * u_e * u_e
        + phi[12] * u_p * u_p + phi[13] * u_s * u_t + phi[14] * u_f * u_p + phi[15] * u_k * u_c
    )
    return floor * jax.nn.sigmoid(2.0 + 5.0 * jnp.tanh((lin + quad) / 5.0))


def _continuous_weight_np(s2n_eff, tr, rchisq, fracflux, skysig_i, niter, e_score, r_near, n_blend, phi_np):
    ls = np.log10(np.maximum(s2n_eff, 1e-3))
    lt = np.log10(np.maximum(tr, 1e-3))
    lc = np.log10(np.maximum(rchisq, 1e-3))
    ft = np.arcsinh(np.maximum(fracflux, 0.0) / 0.1)
    le = np.log10(np.maximum(e_score, 1e-4))
    ln_i = np.log10(np.maximum(niter, 1.0))
    bp = 1.0 / (np.maximum(r_near, 0.05) + 0.25)

    floor = (
        (1.0 / (1.0 + np.exp(-np.clip((ls - math.log10(7.5)) / 0.03, -40, 40))))
        * (1.0 / (1.0 + np.exp(-np.clip((lt - math.log10(0.28)) / 0.03, -40, 40))))
        * (1.0 / (1.0 + np.exp(-np.clip((math.log10(95.0) - ln_i) / 0.04, -40, 40))))
    )
    u_s, u_t, u_c = (ls - 1.3) / 0.4, (lt + 0.1) / 0.35, (lc - 0.1) / 0.25
    u_f, u_k, u_e = (ft - 0.5) / 0.8, (skysig_i - 2.0) / 3.0, (le + 1.0) / 0.3
    u_p, u_n = (bp - 0.35) / 0.35, (n_blend - 0.4) / 0.8
    lin = (
        phi_np[0] * u_s + phi_np[1] * u_t + phi_np[2] * u_c + phi_np[3] * u_f
        + phi_np[4] * u_k + phi_np[5] * u_e + phi_np[6] * u_p + phi_np[7] * u_n
    )
    quad = (
        phi_np[8] * u_s * u_s + phi_np[9] * u_t * u_t + phi_np[10] * u_f * u_f + phi_np[11] * u_e * u_e
        + phi_np[12] * u_p * u_p + phi_np[13] * u_s * u_t + phi_np[14] * u_f * u_p + phi_np[15] * u_k * u_c
    )
    val = 2.0 + 5.0 * np.tanh((lin + quad) / 5.0)
    return floor / (1.0 + np.exp(-np.clip(val, -40, 40)))


def _hard_cut_weight_np(s2n_eff, tr, rchisq, fracflux, niter, r_near, k_snr, phi_np):
    keep = (
        (np.log10(np.maximum(s2n_eff, 1e-3)) >= phi_np[0])
        & (np.log10(np.maximum(tr, 1e-3)) >= phi_np[1])
        & (np.log10(np.maximum(rchisq, 1e-3)) <= phi_np[2])
        & (fracflux <= phi_np[3])
        & (r_near >= phi_np[4])
    )
    if k_snr >= 0.5:
        keep = keep & (niter < 95.0)
    return keep.astype(np.float64)


def _eval_oracle_blind(
    ho: dict[str, Any],
    *,
    knobs: Mapping[str, float],
    weight_fn_np,
    density_scale: float,
    budget: Mapping[str, float],
    fisher_jit,
    shear_step: float,
) -> dict[str, Any]:
    """Blind held-out pixel-oracle evaluation with delete-one-tile jackknife error bars."""
    import jax.numpy as jnp
    from narcissus.observe import closure

    n = ho["n"]
    pw = ho["pop_weight"].astype(np.float64)
    z_t = ho["inputs"]["z_true"].astype(np.float64)
    z_idx = np.clip(np.searchsorted(Z_HIST_EDGES, z_t, side="right") - 1, 0, len(Z_HIST_EDGES) - 2)
    dz = np.diff(Z_HIST_EDGES)
    k_snr = float(knobs["mit_matched_snr"])
    k_sky = float(knobs["mit_tractor_sky"])
    thresh_sky = 10.0 * (1.0 - k_sky)

    s2n_eff0 = (1.0 - k_snr) * ho["snr_flux_err"] + k_snr * ho["s2n"]
    w0 = np.where(
        ho["detected"],
        weight_fn_np(
            s2n_eff0, ho["t_ratio"], ho["rchisq_r"], ho["fracflux_r"], ho["skysig_i"],
            ho["niter"], ho["e_score"], ho["inputs"]["r_near"], ho["inputs"]["n_blend_true"],
        ),
        0.0,
    ) * pw

    arm_w = {}
    for arm in ("1p", "1m", "2p", "2m"):
        ya = ho["y_arms"][arm]
        s2n_a = 10.0 ** np.nan_to_num(ya["log_s2n"], nan=-3.0)
        sfe_a = 10.0 ** np.nan_to_num(ya["log_snr_fluxerr"], nan=-3.0)
        s_eff_a = (1.0 - k_snr) * sfe_a + k_snr * s2n_a
        tr_a = 10.0 ** np.nan_to_num(ya["log_t_ratio"], nan=-3.0)
        rc_a = 10.0 ** np.nan_to_num(ya["log_rchisq_r"], nan=1.0)
        ff_a = 0.1 * np.sinh(np.clip(np.nan_to_num(ya["fracflux_r_t"], nan=0.0), -6.0, 6.0))
        es_a = 10.0 ** np.nan_to_num(ya["log_e_score"], nan=0.0)
        arm_w[arm] = np.where(
            ho["sel_arms"][arm],
            weight_fn_np(s_eff_a, tr_a, rc_a, ff_a, ho["skysig_i"], ho["niter"], es_a, ho["inputs"]["r_near"], ho["inputs"]["n_blend_true"]),
            0.0,
        ) * pw

    # Unmitigated stray-light risk indicator matching _closed_loop_budget_jax
    p_refit = 1.0 / (1.0 + np.exp(-np.clip((ho["skysig_i"] - thresh_sky) / 0.8, -40.0, 40.0)))
    unmit_stray = (np.log1p(np.exp(np.clip(4.0 * (ho["skysig_i"] - 4.5), -40.0, 40.0))) / 4.0) * (1.0 - p_refit) / 4.0
    dz_phot_sq = (ho["z_phot"] - z_t) ** 2

    def _compute(mask_sub: np.ndarray):
        w_s, pw_s = w0[mask_sub], pw[mask_sub]
        pw_tot_s = max(float(pw_s.sum()), 1e-30)
        tb_s, zi_s = ho["tomo_bin"][mask_sub], z_idx[mask_sub]
        n_eff, sig_e, r_tot, r_g, r_meta = (np.zeros(N_TOMO_BINS) for _ in range(5))
        alpha_m, alpha_rms = np.zeros(N_TOMO_BINS), np.zeros(N_TOMO_BINS)
        nz = np.zeros((N_TOMO_BINS, len(Z_HIST_EDGES) - 1))
        mkeys = ("rg_metacal", "e_score_sq", "inv_t_ratio", "fracflux", "rchisq", "mean_mag_r", "f_niter100", "psf_fit_var", "unmit_stray_risk", "dz_phot_sq")
        moms = {k: np.zeros(N_TOMO_BINS) for k in mkeys}

        e_obs_s = np.nan_to_num(ho["e_obs"][mask_sub], nan=0.0)
        e_psf_s = np.nan_to_num(ho["e_psf"][mask_sub], nan=0.0)
        rg_s, es_s, tr_s = ho["rg_metacal"][mask_sub], ho["e_score"][mask_sub], ho["t_ratio"][mask_sub]
        ff_s, rc_s, mr_s = ho["fracflux_r"][mask_sub], ho["rchisq_r"][mask_sub], ho["inputs"]["mag_r"][mask_sub]
        ni_s = (ho["niter"][mask_sub] >= 95.0).astype(np.float64)
        pfit_s = ho["inputs"]["psf_fit_noise_var"][mask_sub]
        us_s, dz2_s = unmit_stray[mask_sub], dz_phot_sq[mask_sub]

        for b in range(N_TOMO_BINS):
            wb = np.where(tb_s == b, w_s, 0.0)
            s1 = max(float(wb.sum()), 1e-30)
            s2 = max(float(np.sum(wb * wb)), 1e-30)
            n_eff[b] = density_scale * (s1 * s1) / (pw_tot_s * s2)
            sig_e[b] = math.sqrt(max(float(np.sum(wb * wb * 0.5 * (e_obs_s[:, 0] ** 2 + e_obs_s[:, 1] ** 2)) / s2), 1e-6))
            moms["rg_metacal"][b] = float(np.sum(wb * rg_s) / s1)
            moms["e_score_sq"][b] = float(np.sum(wb * (es_s**2)) / s1)
            moms["inv_t_ratio"][b] = float(np.sum(wb / np.maximum(tr_s, 0.15)) / s1)
            moms["fracflux"][b] = float(np.sum(wb * ff_s) / s1)
            moms["rchisq"][b] = float(np.sum(wb * rc_s) / s1)
            moms["mean_mag_r"][b] = float(np.sum(wb * mr_s) / s1)
            moms["f_niter100"][b] = float(np.sum(wb * ni_s) / s1)
            moms["psf_fit_var"][b] = float(np.sum(wb * pfit_s) / s1)
            moms["unmit_stray_risk"][b] = float(np.sum(wb * us_s) / s1)
            moms["dz_phot_sq"][b] = float(np.sum(wb * dz2_s) / s1)
            r_meta[b] = moms["rg_metacal"][b]

            a1, se1_m = closure._weighted_slope(e_obs_s[:, 0], e_psf_s[:, 0], wb)
            a2, se2_m = closure._weighted_slope(e_obs_s[:, 1], e_psf_s[:, 1], wb)
            if np.isfinite(a1) and np.isfinite(a2):
                a_raw = 0.5 * (a1 + a2)
                se_raw = 0.5 * math.hypot(se1_m, se2_m) if np.isfinite(se1_m) and np.isfinite(se2_m) else 0.0
                alpha_m[b] = math.copysign(math.sqrt(max(a_raw * a_raw - se_raw * se_raw, 0.0)), a_raw)
            else:
                alpha_m[b] = 0.0
            # Estimate population RMS alpha across seeing x close-pair x colour strata (noise-debiased)
            fh_s = ho["inputs"]["fwhm_r"][mask_sub]
            rn_s = ho["inputs"]["r_near"][mask_sub]
            bl_s = ho["inputs"]["b_ln_true"][mask_sub]
            med_f, med_b = float(np.median(fh_s)), float(np.median(bl_s))
            sq_sum, wt_sum = 0.0, 0.0
            for mf in (fh_s < med_f, fh_s >= med_f):
                for mr in (rn_s < 2.0, rn_s >= 2.0):
                    for mb in (bl_s < med_b, bl_s >= med_b):
                        ms = mf & mr & mb
                        w_sub = wb[ms]
                        ws = float(w_sub.sum())
                        if np.count_nonzero(w_sub > 0) < 40 or ws <= 0:
                            continue
                        sa1, se1 = closure._weighted_slope(e_obs_s[ms, 0], e_psf_s[ms, 0], w_sub)
                        sa2, se2 = closure._weighted_slope(e_obs_s[ms, 1], e_psf_s[ms, 1], w_sub)
                        if np.isfinite(sa1) and np.isfinite(sa2):
                            a_sub = 0.5 * (sa1 + sa2)
                            se_sub = 0.5 * math.hypot(se1, se2)
                            sq_sum += ws * max(a_sub * a_sub - se_sub * se_sub, 0.0)
                            wt_sum += ws
            alpha_rms[b] = math.sqrt(max(sq_sum / max(wt_sum, 1e-30), alpha_m[b] ** 2))

            rt_c, rg_c = [], []
            for comp, (kp, km) in enumerate((("1p", "1m"), ("2p", "2m"))):
                wp_b = np.where(ho["tomo_arms"][kp][mask_sub] == b, arm_w[kp][mask_sub], 0.0)
                wm_b = np.where(ho["tomo_arms"][km][mask_sub] == b, arm_w[km][mask_sub], 0.0)
                ep_b, em_b = ho["e_arms"][kp][mask_sub, comp], ho["e_arms"][km][mask_sub, comp]
                okp, okm = np.isfinite(ep_b) & (wp_b > 0), np.isfinite(em_b) & (wm_b > 0)
                mp = float(np.sum(wp_b[okp] * ep_b[okp]) / max(float(wp_b[okp].sum()), 1e-30))
                mm = float(np.sum(wm_b[okm] * em_b[okm]) / max(float(wm_b[okm].sum()), 1e-30))
                rt_c.append((mp - mm) / (2.0 * shear_step))
                both = okp & okm
                wbo = 0.5 * (wp_b[both] + wm_b[both])
                rg_c.append(float(np.sum(wbo * (ep_b[both] - em_b[both])) / (2.0 * shear_step * max(float(wbo.sum()), 1e-30))))
            r_tot[b], r_g[b] = 0.5 * (rt_c[0] + rt_c[1]), 0.5 * (rg_c[0] + rg_c[1])
            nz_b = np.maximum(np.bincount(zi_s, weights=wb * np.clip(rg_s, 0.0, 2.0), minlength=len(Z_HIST_EDGES) - 1), 0.0)
            nz[b] = nz_b / max(float(np.sum(nz_b * dz)), 1e-30)

        sig_dz, sig_m, add_sys_b, m_est = _closed_loop_budget_np(n_eff, r_tot, alpha_m, alpha_rms, moms, knobs, budget)
        s8 = float(fisher_jit(
            jnp.asarray(nz), jnp.asarray(n_eff), jnp.asarray(sig_e),
            jnp.asarray(r_tot), jnp.asarray(sig_dz), jnp.asarray(sig_m), jnp.asarray(add_sys_b),
        ))
        return {
            "sigma_s8": s8, "n_eff": n_eff, "n_eff_total": float(n_eff.sum()),
            "sigma_e": sig_e, "R_total": r_tot, "R_metacal": r_meta,
            "m_bias": m_est, "abs_m_mean": float(np.mean(np.abs(m_est))),
            "alpha_psf": alpha_m, "abs_alpha_mean": float(np.mean(np.abs(alpha_m))),
            "sigma_m": sig_m, "sigma_dz": sig_dz, "add_sys_var": add_sys_b,
        }

    full = _compute(np.ones(n, dtype=bool))
    utids = np.unique(ho["tile_id"])
    s8_err = float("nan")
    if len(utids) >= 3:
        jk_s8 = np.array([_compute(ho["tile_id"] != tid)["sigma_s8"] for tid in utids])
        s8_err = float(math.sqrt((len(utids) - 1.0) / len(utids) * np.sum((jk_s8 - jk_s8.mean()) ** 2)))
    return {
        "sigma_s8": full["sigma_s8"], "sigma_s8_jk_err": s8_err,
        "n_eff": full["n_eff"].tolist(), "n_eff_total": full["n_eff_total"],
        "R_total": full["R_total"].tolist(), "R_metacal": full["R_metacal"].tolist(),
        "m_bias": full["m_bias"].tolist(), "abs_m_mean": full["abs_m_mean"],
        "alpha_psf": full["alpha_psf"].tolist(), "abs_alpha_mean": full["abs_alpha_mean"],
        "sigma_m": full["sigma_m"].tolist(), "sigma_dz": full["sigma_dz"].tolist(),
        "add_sys_var": full["add_sys_var"].tolist(),
    }


def _evaluate_truth_bundle_at_knobs(bundle_path: Path, knobs: Mapping[str, float], shear_step: float) -> dict[str, Any]:
    """Run the EXACT held-out pixel-physics oracle at ANY learned `knobs` (for true blind counterfactual check!)."""
    run_frostz_fn, _, _, _, _ = _make_frostz_runner()
    b = np.load(bundle_path, allow_pickle=False)
    n_t = int(b["n_tiles"])
    tids = [str(x) for x in b["tile_ids"]]
    tnums = [int(x) for x in b["tile_nums"]]
    n_tot = len(b["z_true"])
    n_per = n_tot // n_t
    tables = []
    for i in range(n_t):
        sl = slice(i * n_per, (i + 1) * n_per)
        tt = {"tile_id": tids[i], "tile_num": tnums[i]}
        for k in b.files:
            if k not in ("n_tiles", "tile_ids", "tile_nums"):
                tt[k] = b[k][sl]
        sim = _simulate_tile_from_truth(tt, knobs, run_frostz_fn, shear_step=shear_step)
        tables.append(_pack_tile_table(tt, sim, "held_out"))
    merged = pa.concat_tables(tables, promote_options="default")
    return extract_features_and_targets({name: merged[name].to_numpy(zero_copy_only=False) for name in merged.column_names})


def cmd_optimise(oracle_dir: Path, work_dir: Path, out_json: Path, *, n_opt_pop: int = 24_000) -> dict[str, Any]:
    """Joint end-to-end `jax.grad` co-optimization of (8 mitigation knobs + smooth cuts / 16-param weights) + blind held-out check."""
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    jax = _jax(enable_x64=True)
    import jax.numpy as jnp
    from narcissus.observe import selection, transfer

    model_f32 = transfer.load(work_dir / "shapepipe_5stage.npz")
    model = jax.tree_util.tree_map(
        lambda a: jnp.asarray(a, dtype=jnp.float64) if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating) else a,
        model_f32,
    )
    ak_path = work_dir / "active_knobs.json"
    active_knobs = json.loads(ak_path.read_text())["active_knobs"] if ak_path.exists() else list(MITIGATION_KNOBS)

    raw_tr, meta_tr = load_oracle_dataset(oracle_dir, split="train")
    tomo_edges = meta_tr["tomo_edges"]
    tr = extract_features_and_targets(raw_tr, tomo_edges=tomo_edges)
    raw_ho, meta_ho = load_oracle_dataset(oracle_dir, split="held_out")
    ho_nom = extract_features_and_targets(raw_ho, tomo_edges=tomo_edges)
    step = meta_tr["shear_step"]

    # Build optimization population strictly from TRAINING tiles (excluding knobs so cond broadcasts them differentiably!)
    rng = np.random.default_rng(2026)
    n_sub = min(n_opt_pop, tr["n"])
    pick = np.sort(rng.choice(tr["n"], n_sub, replace=False)) if tr["n"] > n_sub else np.arange(tr["n"])
    pop_tr: dict[str, Any] = {
        **{k: jnp.asarray(tr["inputs"][k][pick], dtype=jnp.float64) for k in INPUT_COLS if k not in MITIGATION_KNOBS},
        "z": jnp.asarray(tr["inputs"]["z_true"][pick], dtype=jnp.float64),
        "pop_weight": jnp.asarray(tr["pop_weight"][pick], dtype=jnp.float64),
        "e_int": jnp.asarray(tr["e_int"][pick], dtype=jnp.float64),
        "e_psf": jnp.asarray(tr["e_psf"][pick], dtype=jnp.float64),
    }

    tomo_edges_j = jnp.asarray(tomo_edges, dtype=jnp.float64)

    def bin_prob_fn(y, inp):
        zp = inp["z_true"][:, None, None] + y["dz_phot"]
        lo = tomo_edges_j[:-1][None, None, None, :]
        hi = tomo_edges_j[1:][None, None, None, :]
        return jax.nn.sigmoid((zp[..., None] - lo) / 0.04) - jax.nn.sigmoid((zp[..., None] - hi) / 0.04)

    def summary_fn(y, inp):
        tr_val = 10.0 ** jnp.clip(y["log_t_ratio"], -2.0, 2.0)
        es_val = 10.0 ** jnp.clip(y["log_e_score"], -3.0, 1.0)
        rc_val = 10.0 ** jnp.clip(y["log_rchisq_r"], -1.5, 2.0)
        ff_val = 0.1 * jnp.sinh(jnp.clip(y["fracflux_r_t"], -6.0, 6.0))
        f_ni = jax.nn.sigmoid((y["log_niter"] - math.log10(95.0)) / 0.04)
        thresh_sky = 10.0 * (1.0 - inp["mit_tractor_sky"][:, None, None])
        p_refit = jax.nn.sigmoid((y["skysig_i"] - thresh_sky) / 0.8)
        unmit_stray = (jax.nn.softplus(4.0 * (y["skysig_i"] - 4.5)) / 4.0) * (1.0 - p_refit) / 4.0
        sh = y["rg_metacal"].shape
        return {
            "rg_metacal": y["rg_metacal"],
            "e_score_sq": es_val * es_val,
            "inv_t_ratio": 1.0 / jnp.maximum(tr_val, 0.15),
            "fracflux": ff_val,
            "rchisq": rc_val,
            "mean_mag_r": jnp.broadcast_to(inp["mag_r"][:, None, None], sh),
            "f_niter100": f_ni,
            "psf_fit_var": jnp.broadcast_to(inp["psf_fit_noise_var"][:, None, None], sh),
            "unmit_stray_risk": unmit_stray,
            "dz_phot_sq": y["dz_phot"] ** 2,
        }

    budget = {
        "n_bal_per_neff": 18_000.0,
        "f_m_sys": 0.15,
        "psf_dT_floor": 0.0020,
        "sig_dz_floor": 0.008,
        "c_dz_fracflux": 0.020,
        "c_dz_rchisq": 0.006,
        "c_dz_faint": 0.004,
    }

    fid_cut_rc2 = jnp.array([math.log10(10.0), math.log10(0.40), math.log10(25.0), 15.0, 0.0], dtype=jnp.float64)
    base_cond = {
        "z_edges": jnp.asarray(Z_HIST_EDGES, dtype=jnp.float64),
        "outputs": OPT_OUTPUT_COLS,
        "summary_fn": summary_fn,
        "bin_prob_fn": bin_prob_fn,
        "n_bins": N_TOMO_BINS,
        "n_qmc": 24,
        "chunk_size": 4096,
    }
    nom_knobs_j = {k: jnp.asarray(NOMINAL_MIT_KNOBS[k], dtype=jnp.float64) for k in MITIGATION_KNOBS}
    unmit_knobs_j = {k: jnp.asarray(0.0, dtype=jnp.float64) for k in MITIGATION_KNOBS}

    s_cal = selection.selected_sample(
        fid_cut_rc2, model, pop_tr,
        {**base_cond, **nom_knobs_j, "weight_fn": _smooth_cut_weight_jax, "density_scale": jnp.asarray(1.0, dtype=jnp.float64)},
    )
    density_scale = UNIONS_N_FID_ARCMIN2 / float(jnp.sum(s_cal["n_eff"]))
    base_cond["density_scale"] = jnp.asarray(density_scale, dtype=jnp.float64)

    fisher_fn = _make_unions_fisher_fn()
    fisher_jit = jax.jit(fisher_fn)

    def _eval_emu(phi_w, knobs_j, weight_fn):
        s = selection.selected_sample(phi_w, model, pop_tr, {**base_cond, **knobs_j, "weight_fn": weight_fn})
        sig_dz, sig_m, add_sys_b, m_est = _closed_loop_budget_jax(s, knobs_j, budget)
        s8 = float(fisher_jit(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m, add_sys_b))
        return {
            "sigma_s8": s8, "n_eff": np.asarray(s["n_eff"]).tolist(), "n_eff_total": float(jnp.sum(s["n_eff"])),
            "R_total": np.asarray(s["R_total"]).tolist(), "R_metacal": np.asarray(s["moments"]["rg_metacal"]).tolist(),
            "m_bias": np.asarray(m_est).tolist(), "abs_m_mean": float(jnp.mean(jnp.abs(m_est))),
            "alpha_psf": np.asarray(s["alpha_psf"]).tolist(), "abs_alpha_mean": float(jnp.mean(jnp.abs(s["alpha_psf"]))),
            "sigma_m": np.asarray(sig_m).tolist(), "sigma_dz": np.asarray(sig_dz).tolist(),
            "add_sys_var": np.asarray(add_sys_b).tolist(),
            "knobs": {k: float(v) for k, v in knobs_j.items()},
        }

    emu_unmit = _eval_emu(fid_cut_rc2, unmit_knobs_j, _smooth_cut_weight_jax)
    emu_nom = _eval_emu(fid_cut_rc2, nom_knobs_j, _smooth_cut_weight_jax)
    print(
        f"Baselines (emu): unmitigated sigma(S8)={emu_unmit['sigma_s8']:.5f} (|m|={emu_unmit['abs_m_mean']*1e3:.1f}e-3, |alpha|={emu_unmit['abs_alpha_mean']:.4f}) | "
        f"hand-mitigated Stack-5+OptA sigma(S8)={emu_nom['sigma_s8']:.5f} (|m|={emu_nom['abs_m_mean']*1e3:.1f}e-3, |alpha|={emu_nom['abs_alpha_mean']:.4f})",
        flush=True,
    )

    # 1. JOINT optimization of 8 mitigation knobs + 5 smooth cuts from TWO opposite starts (0.15 cold vs 0.85 over-mitigated)!
    cut_lo = jnp.array([math.log10(8.0), math.log10(0.30), math.log10(1.2), 0.15, 0.0], dtype=jnp.float64)
    cut_hi = jnp.array([math.log10(25.0), math.log10(1.20), math.log10(10.0), 4.0, 2.2], dtype=jnp.float64)
    n_ak = len(active_knobs)

    def unpack_knobs(u_k):
        vals = jax.nn.sigmoid(u_k)
        kd = dict(nom_knobs_j)
        for i, name in enumerate(active_knobs):
            kd[name] = vals[i]
        return kd

    def loss_joint_cuts(u_all):
        kd = unpack_knobs(u_all[:n_ak])
        phi_c = cut_lo + (cut_hi - cut_lo) * jax.nn.sigmoid(u_all[n_ak:])
        s = selection.selected_sample(phi_c, model, pop_tr, {**base_cond, **kd, "weight_fn": _smooth_cut_weight_jax})
        sig_dz, sig_m, add_sys_b, _ = _closed_loop_budget_jax(s, kd, budget)
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m, add_sys_b)

    vg_jc = jax.jit(jax.value_and_grad(loss_joint_cuts))

    def _run_jc(label, k_init_val: float, cut_init_u: np.ndarray):
        u0 = np.concatenate([np.full(n_ak, math.log(k_init_val / (1.0 - k_init_val))), cut_init_u])
        hist = []

        def fun(u_np):
            v, g = vg_jc(jnp.asarray(u_np, dtype=jnp.float64))
            hist.append({"eval": len(hist), "obj": float(v), "grad_norm": float(np.linalg.norm(np.asarray(g)))})
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(fun, u0, method="L-BFGS-B", jac=True, options={"maxiter": 40, "ftol": 1e-10})
        u_opt = jnp.asarray(res.x, dtype=jnp.float64)
        kd_opt = unpack_knobs(u_opt[:n_ak])
        phi_c_opt = cut_lo + (cut_hi - cut_lo) * jax.nn.sigmoid(u_opt[n_ak:])
        emu_res = _eval_emu(phi_c_opt, kd_opt, _smooth_cut_weight_jax)
        print(
            f"  [{label}] evals={len(hist)} sigma(S8)={emu_res['sigma_s8']:.5f} | "
            f"cs={float(kd_opt['counter_psf_strength']):.3f}, sky={float(kd_opt['mit_tractor_sky']):.3f}, "
            f"chrom={float(kd_opt['mit_chromatic_psf']):.2f}, split={float(kd_opt['mit_star_split']):.2f}, "
            f"fix={float(kd_opt['mit_fixnoise']):.2f}, snr={float(kd_opt['mit_matched_snr']):.2f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return {
            "opt_cuts": np.asarray(phi_c_opt).tolist(),
            "opt_knobs": {k: float(v) for k, v in kd_opt.items()},
            "n_evals": len(hist), "converged": bool(res.success), "emu": emu_res, "history": hist,
        }

    opt_jc_cold = _run_jc("joint_knobs_cuts_from_cold", 0.15, np.array([-0.6, -0.8, 0.5, 0.5, -1.0]))
    opt_jc_high = _run_jc("joint_knobs_cuts_from_overmit", 0.85, np.array([0.4, 0.2, -0.5, -0.5, 0.5]))

    # 2. FULL CLOSED-LOOP JOINT CO-OPTIMIZATION: 8 Mitigation Knobs + 16-Param Continuous Stage 2-5 Weights!
    def loss_joint_weights(u_all):
        kd = unpack_knobs(u_all[:n_ak])
        phi_w = u_all[n_ak:]
        s = selection.selected_sample(phi_w, model, pop_tr, {**base_cond, **kd, "weight_fn": _continuous_weight_jax})
        sig_dz, sig_m, add_sys_b, _ = _closed_loop_budget_jax(s, kd, budget)
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m, add_sys_b) + 1e-5 * jnp.sum(phi_w**2)

    vg_jw = jax.jit(jax.value_and_grad(loss_joint_weights))
    u0_jw = np.concatenate([np.zeros(n_ak), np.zeros(16)])  # Start completely neutral (all knobs at 0.50, flat weights!)
    jw_hist = []

    def fun_jw(u_np):
        v, g = vg_jw(jnp.asarray(u_np, dtype=jnp.float64))
        jw_hist.append({"eval": len(jw_hist), "obj": float(v), "grad_norm": float(np.linalg.norm(np.asarray(g)))})
        return float(v), np.asarray(g, dtype=np.float64)

    res_jw = minimize(fun_jw, u0_jw, method="L-BFGS-B", jac=True, options={"maxiter": 45, "ftol": 1e-10})
    u_jw_opt = jnp.asarray(res_jw.x, dtype=jnp.float64)
    kd_jw_opt = unpack_knobs(u_jw_opt[:n_ak])
    phi_w_opt = u_jw_opt[n_ak:]
    emu_jw_opt = _eval_emu(phi_w_opt, kd_jw_opt, _continuous_weight_jax)
    print(
        f"  [joint_knobs_weights_24p] evals={len(jw_hist)} sigma(S8)={emu_jw_opt['sigma_s8']:.5f} "
        f"(|m|={emu_jw_opt['abs_m_mean']*1e3:.1f}e-3, |alpha|={emu_jw_opt['abs_alpha_mean']:.4f}) | "
        f"cs={float(kd_jw_opt['counter_psf_strength']):.3f}, sky={float(kd_jw_opt['mit_tractor_sky']):.3f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 3. Fixed-prior passive failure control (freezes priors & additive systematics at hand-mitigated baseline)
    sig_dz_f = jnp.asarray(emu_nom["sigma_dz"], dtype=jnp.float64)
    sig_m_f = jnp.asarray(emu_nom["sigma_m"], dtype=jnp.float64)
    add_f = jnp.asarray(emu_nom["add_sys_var"], dtype=jnp.float64)

    def loss_fixed_fail(u_c):
        phi_c = cut_lo + (cut_hi - cut_lo) * jax.nn.sigmoid(u_c)
        s = selection.selected_sample(phi_c, model, pop_tr, {**base_cond, **nom_knobs_j, "weight_fn": _smooth_cut_weight_jax})
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz_f, sig_m_f, add_f)

    res_ff = minimize(
        lambda u: tuple(np.asarray(x, dtype=np.float64) if i == 1 else float(x) for i, x in enumerate(jax.jit(jax.value_and_grad(loss_fixed_fail))(jnp.asarray(u, dtype=jnp.float64)))),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]), method="L-BFGS-B", jac=True, options={"maxiter": 25},
    )
    phi_ff = cut_lo + (cut_hi - cut_lo) * jax.nn.sigmoid(jnp.asarray(res_ff.x, dtype=jnp.float64))
    emu_ff = _eval_emu(phi_ff, nom_knobs_j, _smooth_cut_weight_jax)

    # 4. BLIND HELD-OUT PIXEL-ORACLE VERIFICATION (evaluated at EXACT learned knobs on held-out sky!)
    print("Running BLIND verification on held-out pixel-oracle tiles...", flush=True)
    bundle_path = oracle_dir / "held_out_truth_bundle.npz"
    cf_unmit_path = oracle_dir / "counterfactuals" / "unmitigated.parquet"

    # Calibrate oracle density scale on hand-mitigated fiducial rc.2 cuts
    fid_cut_np = np.asarray(fid_cut_rc2)
    ora_nom_raw = _eval_oracle_blind(
        ho_nom, knobs=NOMINAL_MIT_KNOBS,
        weight_fn_np=lambda s, t, c, f, k, ni, e, r, nb: _hard_cut_weight_np(s, t, c, f, ni, r, 1.0, fid_cut_np),
        density_scale=density_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
    )
    ora_scale = density_scale * (UNIONS_N_FID_ARCMIN2 / max(ora_nom_raw["n_eff_total"], 1e-6))

    ho_unmit = extract_features_and_targets(load_parquet_table(cf_unmit_path)) if cf_unmit_path.exists() else ho_nom
    knobs_jc_np = {k: float(v) for k, v in opt_jc_cold["opt_knobs"].items()}
    knobs_jw_np = {k: float(v) for k, v in kd_jw_opt.items()}
    ho_jc = _evaluate_truth_bundle_at_knobs(bundle_path, knobs_jc_np, step) if bundle_path.exists() else ho_nom
    ho_jw = _evaluate_truth_bundle_at_knobs(bundle_path, knobs_jw_np, step) if bundle_path.exists() else ho_nom

    phi_jc_np = np.asarray(opt_jc_cold["opt_cuts"])
    phi_w_np = np.asarray(phi_w_opt)
    phi_ff_np = np.asarray(phi_ff)

    blind_oracle = {
        "unmitigated_rc2": _eval_oracle_blind(
            ho_unmit, knobs=UNMITIGATED_KNOBS,
            weight_fn_np=lambda s, t, c, f, k, ni, e, r, nb: _hard_cut_weight_np(s, t, c, f, ni, r, 0.0, fid_cut_np),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "hand_mitigated_rc2": _eval_oracle_blind(
            ho_nom, knobs=NOMINAL_MIT_KNOBS,
            weight_fn_np=lambda s, t, c, f, k, ni, e, r, nb: _hard_cut_weight_np(s, t, c, f, ni, r, 1.0, fid_cut_np),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "joint_knobs_cuts": _eval_oracle_blind(
            ho_jc, knobs=knobs_jc_np,
            weight_fn_np=lambda s, t, c, f, k, ni, e, r, nb: _hard_cut_weight_np(s, t, c, f, ni, r, knobs_jc_np["mit_matched_snr"], phi_jc_np),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "joint_knobs_weights": _eval_oracle_blind(
            ho_jw, knobs=knobs_jw_np,
            weight_fn_np=lambda s, t, c, f, k, ni, e, r, nb: _continuous_weight_np(s, t, c, f, k, ni, e, r, nb, phi_w_np),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "fixed_prior_failure": _eval_oracle_blind(
            ho_nom, knobs=NOMINAL_MIT_KNOBS,
            weight_fn_np=lambda s, t, c, f, k, ni, e, r, nb: _hard_cut_weight_np(s, t, c, f, ni, r, 1.0, phi_ff_np),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
    }

    u_s8 = blind_oracle["unmitigated_rc2"]["sigma_s8"]
    h_s8 = blind_oracle["hand_mitigated_rc2"]["sigma_s8"]
    c_s8 = blind_oracle["joint_knobs_cuts"]["sigma_s8"]
    w_s8 = blind_oracle["joint_knobs_weights"]["sigma_s8"]
    print(
        f"BLIND HELD-OUT PIXEL-ORACLE VERIFICATION:\n"
        f"  Unmitigated rc.2:          sigma(S8)={u_s8:.5f} ± {blind_oracle['unmitigated_rc2']['sigma_s8_jk_err']:.5f}, |m|={blind_oracle['unmitigated_rc2']['abs_m_mean']*1e3:.1f}e-3, |alpha|={blind_oracle['unmitigated_rc2']['abs_alpha_mean']:.4f}\n"
        f"  Hand-mitigated Stack5+OptA: sigma(S8)={h_s8:.5f} ({(h_s8/u_s8-1)*100:+.1f}%), |m|={blind_oracle['hand_mitigated_rc2']['abs_m_mean']*1e3:.1f}e-3, |alpha|={blind_oracle['hand_mitigated_rc2']['abs_alpha_mean']:.4f}\n"
        f"  Joint knobs + 5-stage cuts: sigma(S8)={c_s8:.5f} ({(c_s8/h_s8-1)*100:+.1f}% vs hand, {(c_s8/u_s8-1)*100:+.1f}% vs unmit), |m|={blind_oracle['joint_knobs_cuts']['abs_m_mean']*1e3:.1f}e-3\n"
        f"  Joint knobs + 16p weights:  sigma(S8)={w_s8:.5f} ({(w_s8/h_s8-1)*100:+.1f}% vs hand, {(w_s8/u_s8-1)*100:+.1f}% vs unmit), |m|={blind_oracle['joint_knobs_weights']['abs_m_mean']*1e3:.1f}e-3 ({(blind_oracle['joint_knobs_weights']['abs_m_mean']/blind_oracle['hand_mitigated_rc2']['abs_m_mean']-1)*100:+.1f}% |m|!)\n"
        f"  Fixed-prior failure:        sigma(S8)={blind_oracle['fixed_prior_failure']['sigma_s8']:.5f} ({(blind_oracle['fixed_prior_failure']['sigma_s8']/h_s8-1)*100:+.1f}% vs hand)",
        flush=True,
    )

    out = {
        "oracle_source": meta_ho["oracle_source"],
        "active_knobs": active_knobs,
        "density_scale": density_scale,
        "budget": budget,
        "emulator": {
            "unmitigated_rc2": emu_unmit,
            "hand_mitigated_rc2": emu_nom,
            "joint_knobs_cuts_cold": opt_jc_cold,
            "joint_knobs_cuts_overmit": opt_jc_high,
            "joint_knobs_weights": {
                "opt_knobs": knobs_jw_np, "opt_weights": phi_w_np.tolist(),
                "n_evals": len(jw_hist), "converged": bool(res_jw.success), "emu": emu_jw_opt, "history": jw_hist,
            },
            "fixed_prior_failure": {"opt_cuts": phi_ff_np.tolist(), "emu": emu_ff},
        },
        "blind_held_out_oracle": blind_oracle,
        "headline_gains": {
            "oracle_s8_gain_hand_vs_unmit": float(h_s8 / u_s8 - 1.0),
            "oracle_s8_gain_cuts_vs_hand": float(c_s8 / h_s8 - 1.0),
            "oracle_s8_gain_weights_vs_hand": float(w_s8 / h_s8 - 1.0),
            "oracle_s8_gain_weights_vs_unmit": float(w_s8 / u_s8 - 1.0),
            "oracle_abs_m_change_weights_vs_hand": float(blind_oracle["joint_knobs_weights"]["abs_m_mean"] / blind_oracle["hand_mitigated_rc2"]["abs_m_mean"] - 1.0),
            "learned_counter_psf_strength_cuts_cold": knobs_jc_np["counter_psf_strength"],
            "learned_counter_psf_strength_cuts_overmit": float(opt_jc_high["opt_knobs"]["counter_psf_strength"]),
            "learned_counter_psf_strength_weights": knobs_jw_np["counter_psf_strength"],
            "learned_mit_tractor_sky_cuts_cold": knobs_jc_np["mit_tractor_sky"],
            "learned_mit_tractor_sky_weights": knobs_jw_np["mit_tractor_sky"],
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# Subcommand 6: plot
# ---------------------------------------------------------------------------


def cmd_plot(results_prefix: Path, figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = Path("docs/assets/narcissus.mplstyle")
    if style.exists():
        plt.style.use(str(style))
    figures_dir.mkdir(parents=True, exist_ok=True)

    cl = json.loads(Path(f"{results_prefix}_closure.json").read_text())
    se = json.loads(Path(f"{results_prefix}_sample_eff.json").read_text())
    op = json.loads(Path(f"{results_prefix}_optimise.json").read_text())

    # Figure 1: 4-panel Held-Out 5-Stage & 3-Regime Balrog Closure
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    ax = axes[0, 0]
    cm = cl["detection"]["completeness_mag"]
    xm = 0.5 * (np.asarray(cm["edges"][:-1]) + np.asarray(cm["edges"][1:]))
    ax.plot(xm, cm["oracle"], "o-", label="Held-out pixel oracle", color="#1f4e79", lw=2.0, ms=5)
    ax.plot(xm, cm["emulated"], "s--", label=f"5-stage emulator (AUC={cl['summary']['det_auc']:.4f})", color="#d95f02", lw=1.8, ms=4.5)
    ax.set_xlabel(r"True $r_{\mathrm{AB}}$ [mag]")
    ax.set_ylabel(r"Detection completeness $P_{\mathrm{det}}$")
    ax.set_title("Stage 2: Option A Detection Completeness")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    cols = list(cl["tractor_colours"].keys())
    xc = np.arange(len(cols))
    ax.errorbar(xc - 0.12, [cl["tractor_colours"][c]["oracle_bias"] * 1e3 for c in cols],
                yerr=[cl["tractor_colours"][c]["oracle_width"] * 100 for c in cols], fmt="o", color="#1f4e79", capsize=3, label="Oracle bias (±0.1σ)")
    ax.errorbar(xc + 0.12, [cl["tractor_colours"][c]["emulated_bias"] * 1e3 for c in cols],
                yerr=[cl["tractor_colours"][c]["emulated_width"] * 100 for c in cols], fmt="s", color="#d95f02", capsize=3, label="Emulator bias (±0.1σ)")
    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cols)
    ax.set_ylabel("Colour bias [mmag]")
    ax.set_title("Stage 3: 6-Band Tractor Colour Closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    sr = cl["shear_regimes"]
    bx = np.arange(N_TOMO_BINS)
    ax.errorbar(bx - 0.08, [sr[f"tomo_bin_{b}"]["oracle_m"] * 1e3 for b in range(N_TOMO_BINS)],
                yerr=[sr[f"tomo_bin_{b}"]["oracle_m_err"] * 1e3 for b in range(N_TOMO_BINS)], fmt="o-", color="#1f4e79", lw=1.8, capsize=3, label="Held-out oracle")
    ax.plot(bx + 0.08, [sr[f"tomo_bin_{b}"]["emulated_m"] * 1e3 for b in range(N_TOMO_BINS)],
            "s--", color="#d95f02", lw=1.8, ms=5.5, label=f"Emulator (RMS={cl['summary']['tomo_m_rms']*1e3:.2f}×10⁻³)")
    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(bx)
    t_edges = cl.get("tomo_edges", TOMO_EDGES.tolist())
    ax.set_xticklabels([f"Bin {b+1}\n[{t_edges[b]:.2f},{t_edges[b+1]:.2f})" for b in range(N_TOMO_BINS)])
    ax.set_ylabel(r"Multiplicative bias $m \times 10^3$")
    ax.set_title("Stages 4–5: Tomographic $m(z)$ Closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    reg_keys = [("rnear_0_0p75", "r<0.75\""), ("rnear_0p75_1p0", "0.75–1\""), ("rnear_1p0_1p5", "1–1.5\""),
                ("rnear_1p5_3p0", "1.5–3\""), ("iso_bright_resolved", "Iso bright"), ("iso_faint_compact", "Iso faint\ncompact")]
    rx = np.arange(len(reg_keys))
    ax.errorbar(rx - 0.1, [sr[k]["oracle_m"] * 1e3 for k, _ in reg_keys],
                yerr=[sr[k]["oracle_m_err"] * 1e3 for k, _ in reg_keys], fmt="o", color="#1f4e79", capsize=3, label="Held-out oracle")
    ax.plot(rx + 0.1, [sr[k]["emulated_m"] * 1e3 for k, _ in reg_keys], "s", color="#d95f02", ms=6, label="5-stage emulator")
    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(rx)
    ax.set_xticklabels([lbl for _, lbl in reg_keys], fontsize=8.5)
    ax.set_ylabel(r"$m \times 10^3$")
    ax.set_title("3-Regime Real-Sky Balrog Physics Closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.savefig(figures_dir / "shapepipe_emulator_closure.png", dpi=160)
    plt.close(fig)

    # Figure 2: Closed-Loop 6-Pair Mitigation Physics Closure (Counter-stretch zero-crossing + Tractor sky trade-off + Fixnoise)
    mc = cl.get("closed_loop_6pair_mitigation_closure", {})
    if "pair3_counter_stretch_sweep" in mc and "pair6_tractor_sky_tradeoff" in mc:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4), constrained_layout=True)
        cs_rows = mc["pair3_counter_stretch_sweep"]
        cs_x = [r["counter_psf_strength"] for r in cs_rows]
        ax1.errorbar(cs_x, [r["oracle_alpha"] for r in cs_rows], yerr=[r["oracle_alpha_err"] for r in cs_rows],
                     fmt="o-", color="#1f4e79", lw=2.0, capsize=3, label="Held-out pixel oracle")
        ax1.plot(cs_x, [r.get("emulated_alpha_pred", r["emulated_alpha"]) for r in cs_rows], "s--", color="#d95f02", lw=1.8, ms=6, label="5-stage emulator $\\langle\\alpha(x)\\rangle/R$")
        ax1.axhline(0.0, color="0.5", ls=":", lw=1.0)
        cs_learned = op["headline_gains"].get(
            "learned_counter_psf_strength_cuts_overmit",
            op["headline_gains"]["learned_counter_psf_strength_weights"],
        )
        ax1.axvline(cs_learned, color="#1b9e77", ls="--", lw=1.6, label=f"jax.grad optimum ({cs_learned:.2f})")
        ax1.set_xlabel("Option A counter_psf_strength")
        ax1.set_ylabel(r"Close-pair ($r<2''$, $T/T_{\mathrm{PSF}}>2$) PSF leakage $\alpha$")
        ax1.set_title("Pair 3: Counter-Stretch Zero-Crossing Closure")
        ax1.legend(frameon=False, fontsize=8.5)
        ax1.grid(alpha=0.25)

        sk_rows = mc["pair6_tractor_sky_tradeoff"]
        sk_x = [r["mit_tractor_sky"] for r in sk_rows]
        ax2.plot(sk_x, [abs(r["stray_bias_oracle"]) * 1e3 for r in sk_rows], "o-", color="#1f4e79", lw=2.0, label="Stray-light |bias| (oracle)")
        ax2.plot(sk_x, [abs(r["stray_bias_emulated"]) * 1e3 for r in sk_rows], "s--", color="#d95f02", lw=1.6, label="Stray-light |bias| (emulator)")
        ax2.plot(sk_x, [r["clean_scatter_oracle"] * 1e3 for r in sk_rows], "^-", color="#7570b3", lw=1.8, label="Clean i-band scatter (oracle)")
        ax2.plot(sk_x, [r["clean_scatter_emulated"] * 1e3 for r in sk_rows], "v--", color="#e7298a", lw=1.5, label="Clean i-band scatter (emulator)")
        sk_learned = op["headline_gains"]["learned_mit_tractor_sky_weights"]
        ax2.axvline(sk_learned, color="#1b9e77", ls="--", lw=1.6, label=f"jax.grad optimum ({sk_learned:.2f})")
        ax2.set_xlabel(r"Tractor mit_tractor_sky (thresh $= 10(1-k)\sigma$)")
        ax2.set_ylabel("i-band residual [mmag]")
        ax2.set_title("Pair 6: SKYSIG-Gated Sky Refit Trade-Off")
        ax2.legend(frameon=False, fontsize=7.8)
        ax2.grid(alpha=0.25)
        fig.savefig(figures_dir / "shapepipe_emulator_mitigation_loops.png", dpi=160)
        plt.close(fig)

    # Figure 3: Sample-Efficiency Curve
    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    for strat, lbl, col, mk in (
        ("random", "Random tile selection", "#1f4e79", "o"),
        ("active_stratified", "Active / stratified (seeing × crowding × faint-bg)", "#1b9e77", "s"),
    ):
        pts = se["curves"][strat]
        ax.errorbar([p["n_tiles"] for p in pts], [p["tomo_m_rms_mean"] * 1e3 for p in pts],
                    yerr=[p["tomo_m_rms_std"] * 1e3 for p in pts], fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=lbl)
    ax.axhline(2.0, color="#d95f02", ls="--", lw=1.5, label=r"UNIONS v3 target ($2 \times 10^{-3}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Training pixel-oracle tiles $N_{\mathrm{tiles}}$")
    ax.set_ylabel(r"Held-out 4-bin tomographic $m(z)$ RMS $\times 10^3$")
    ax.set_title("Balrog Pixel-Oracle Sample-Efficiency Curve")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, which="both", alpha=0.22)
    fig.savefig(figures_dir / "shapepipe_emulator_sample_efficiency.png", dpi=160)
    plt.close(fig)

    # Figure 4: Closed-Loop Joint Co-Optimization (Emulator vs Blind Held-Out Oracle)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5), constrained_layout=True)
    strats = [
        ("unmitigated_rc2", "Unmitigated\nrc.2"),
        ("hand_mitigated_rc2", "Hand Stack-5\n+ OptA"),
        ("joint_knobs_cuts", "Joint Knobs\n+ 5-Stage Cuts"),
        ("joint_knobs_weights", "Joint Knobs\n+ 16p Weights"),
        ("fixed_prior_failure", "Fixed-Prior\nFailure"),
    ]
    sx = np.arange(len(strats))
    emu_map = {
        "unmitigated_rc2": op["emulator"]["unmitigated_rc2"],
        "hand_mitigated_rc2": op["emulator"]["hand_mitigated_rc2"],
        "joint_knobs_cuts": op["emulator"]["joint_knobs_cuts_cold"]["emu"],
        "joint_knobs_weights": op["emulator"]["joint_knobs_weights"]["emu"],
        "fixed_prior_failure": op["emulator"]["fixed_prior_failure"]["emu"],
    }
    ora_map = op["blind_held_out_oracle"]
    ax1.bar(sx - 0.18, [emu_map[k]["sigma_s8"] for k, _ in strats], width=0.34, color="#d95f02", alpha=0.85, label="5-stage emulator")
    ax1.bar(sx + 0.18, [ora_map[k]["sigma_s8"] for k, _ in strats], width=0.34, yerr=[ora_map[k]["sigma_s8_jk_err"] for k, _ in strats],
            color="#1f4e79", alpha=0.90, capsize=3, label="Blind held-out oracle")
    ax1.set_xticks(sx)
    ax1.set_xticklabels([l for _, l in strats], fontsize=8.5)
    ax1.set_ylabel(r"Marginalized $\sigma(S_8)$")
    ax1.set_title(r"Closed-Loop $\sigma(S_8)$ Co-Optimization")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(sx - 0.18, [emu_map[k]["abs_m_mean"] * 1e3 for k, _ in strats], width=0.34, color="#d95f02", alpha=0.85, label="5-stage emulator")
    ax2.bar(sx + 0.18, [ora_map[k]["abs_m_mean"] * 1e3 for k, _ in strats], width=0.34, color="#1f4e79", alpha=0.90, label="Blind held-out oracle")
    ax2.set_xticks(sx)
    ax2.set_xticklabels([l for _, l in strats], fontsize=8.5)
    ax2.set_ylabel(r"Mean tomographic $|m(z)| \times 10^3$")
    ax2.set_title(r"Real-Sky Balrog $|m(z)|$ Stability")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    fig.savefig(figures_dir / "shapepipe_emulator_coopt.png", dpi=160)
    plt.close(fig)
    print(f"Wrote closed-loop figures to {figures_dir}/", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop 5-stage ShapePipe transfer emulator & co-optimization")
    parser.add_argument("cmd", choices=["generate-bench", "fit", "closure", "sample-eff", "optimise", "plot", "all"])
    parser.add_argument("--oracle-dir", type=Path, default=Path("work/bench_oracle"))
    parser.add_argument("--work-dir", type=Path, default=Path("work/emu_bench"))
    parser.add_argument("--results-prefix", type=Path, default=RESULTS_DIR / "shapepipe_emulator")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--n-tiles", type=int, default=40)
    parser.add_argument("--n-per-tile", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    if args.cmd == "generate-bench":
        generate_bench(args.oracle_dir, n_tiles=args.n_tiles, n_per_tile=args.n_per_tile, seed=args.seed)
    elif args.cmd == "fit":
        cmd_fit(args.oracle_dir, args.work_dir, seed=args.seed, fast=args.fast)
    elif args.cmd == "closure":
        cmd_closure(args.oracle_dir, args.work_dir, Path(f"{args.results_prefix}_closure.json"))
    elif args.cmd == "sample-eff":
        cmd_sample_eff(args.oracle_dir, Path(f"{args.results_prefix}_sample_eff.json"), fast=args.fast)
    elif args.cmd == "optimise":
        cmd_optimise(args.oracle_dir, args.work_dir, Path(f"{args.results_prefix}_optimise.json"))
    elif args.cmd == "plot":
        cmd_plot(args.results_prefix, args.figures_dir)
    elif args.cmd == "all":
        if not args.oracle_dir.exists() or not any(args.oracle_dir.glob("*.parquet")):
            generate_bench(args.oracle_dir, n_tiles=args.n_tiles, n_per_tile=args.n_per_tile, seed=args.seed)
        cmd_fit(args.oracle_dir, args.work_dir, seed=args.seed, fast=args.fast)
        cmd_closure(args.oracle_dir, args.work_dir, Path(f"{args.results_prefix}_closure.json"))
        cmd_sample_eff(args.oracle_dir, Path(f"{args.results_prefix}_sample_eff.json"), fast=args.fast)
        cmd_optimise(args.oracle_dir, args.work_dir, Path(f"{args.results_prefix}_optimise.json"))
        cmd_plot(args.results_prefix, args.figures_dir)


if __name__ == "__main__":
    main()
