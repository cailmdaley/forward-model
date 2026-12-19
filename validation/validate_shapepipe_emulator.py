"""End-to-end 5-stage self-contained ShapePipe transfer-function emulator, closure, sample-efficiency, and S8 co-optimization.

Trains and validates a unified differentiable JAX `narcissus.observe.transfer.TransferModel`
mapping true 6-band UNIONS galaxy properties + local survey state + 3-regime blending/crowding
state into all 5 stages of the self-contained ShapePipe:
  Stage 1: Chromatic `rung2_nonaffine` PSF (`fwhm`, `psf_T`, `psf_e`, `psf_dT_over_T`)
  Stage 2: Option A PSF-aware detection (`P_det`, `PSF_DET`, `N_BLEND`)
  Stage 3: 6-band (`u,g,r,i,z,z2`) JAX Tractor (`FLUX_b`, `FLUXERR_b`, `RCHISQ_r`, `FRACFLUX_r`)
  Stage 4: Native `frostz` (`Z_PHOT`, `Z_SIGMA`, `B_LN`, `V_DCR`, tomographic bin migration)
  Stage 5: Chromatic/star-split `ngmix_jax` + `e_score` (`e1, e2`, true paired-arm `R_true`,
           internal metacal `R_g`, `S/N`, `T/T_PSF`, `e_score`)

Explicitly resolves all three real-sky Balrog physics regimes (`real-sky-balrog-on-v2-1-0-rc2`):
  1. Close detected real blends (`r_near < 1.5"`, `m ~ -411e-3`, monotonic `f_near` cliff),
  2. Faint undetected real-sky background crowding (`r_near >= 1.5"`, `-117.5e-3` on faint compact),
  3. Joint shear-through-flux tomographic selection (`Tractor -> frostz` bin migration + colour blending).

Subcommands (run through Slurm H100 from repo root):
  generate-bench  build a 40-tile 6-band calibrated UNIONS 5-stage benchmark oracle in Parquet
  fit             fit the 5-stage TransferModel + Option A PSF_DET head on train tiles
  closure         held-out tile closure across detection, 6-band colours, frostz, m(z), 3 Balrog regimes & H100 speed
  sample-eff      active-learning vs random tile sample-efficiency curve (N = 2, 5, 10, 20, 32/40 tiles)
  optimise        end-to-end jax.grad S8 co-optimization (cuts + 14-param weights) + blind held-out oracle verification
  plot            generate publication figures in docs/figures/ from validation/results/
  all             run fit, closure, sample-eff, optimise, plot on --oracle-dir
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
# Interface-contract v1 PhotoPipe extinction ratios A_b / E(B-V)
EXT_COEFF: dict[str, float] = {
    "u": 4.239,
    "g": 3.303,
    "r": 2.285,
    "i": 1.698,
    "z": 1.263,
    "z2": 1.263,
}
# Interface-contract v1 dereddened flux zero point in uJy (m_AB = 23.9 - 2.5 log10(F_uJy))
ZP_UJY = 23.9
FLUX_SOFT_UJY = 0.05  # asinh softening scale ~ m_AB = 27.15 uJy

# Tomographic redshift bin edges (UNIONS 4 WL bins)
TOMO_EDGES = np.array([0.10, 0.40, 0.70, 1.00, 1.50], dtype=np.float64)
N_TOMO_BINS = 4
Z_HIST_EDGES = np.linspace(0.0, 2.2, 45)

# UNIONS 4,800 deg^2 cosmic-shear Fisher survey constants
UNIONS_AREA_DEG2 = 4800.0
UNIONS_FSKY = UNIONS_AREA_DEG2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
UNIONS_N_FID_ARCMIN2 = 12.2  # v2.1.0-rc.2 T/T_PSF > 0.4 WL source density (~14,318 / 0.25 deg^2 / 3600? 14318/(0.5*60)^2 ~ 15.9 raw, ~12.2 eff)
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

# 28 conditioning inputs to the 5-stage TransferModel
INPUT_COLS: tuple[str, ...] = (
    # True object properties (11)
    "mag_u", "mag_g", "mag_r", "mag_i", "mag_z", "mag_z2",
    "z_true", "b_ln_true", "hlr", "sersic_n", "e_abs",
    # Local survey conditions (11)
    "fwhm_r", "psf_T", "psf_e_abs",
    "depth_u", "depth_g", "depth_r", "depth_i", "depth_z", "depth_z2",
    "margin_r", "cirrus",
    # Local 3-regime blending & crowding state (6)
    "r_near", "blend_prox", "log_f_near", "blend_flux", "n_blend_true", "faint_bg_sb",
)

# 20 continuous Stage 3-5 MDN measured outputs (smooth unbounded coordinates)
OUTPUT_COLS: tuple[str, ...] = (
    "dmag_u", "dmag_g", "dmag_r", "dmag_i", "dmag_z", "dmag_z2",
    "log_fluxerr_u", "log_fluxerr_g", "log_fluxerr_r", "log_fluxerr_i", "log_fluxerr_z", "log_fluxerr_z2",
    "log_rchisq_r", "fracflux_r_t",
    "dz_phot", "db_ln",
    "log_s2n", "log_t_ratio", "rg_metacal", "log_e_score",
)

# Outputs included in paired-arm ShearCoupling + differentiable pipeline co-optimization
OPT_OUTPUT_COLS: tuple[str, ...] = (
    "log_s2n", "log_t_ratio", "log_rchisq_r", "fracflux_r_t", "log_e_score", "rg_metacal", "dz_phot",
)
COUPLING_OBS_COLS: tuple[str, ...] = (
    "dmag_r", "dmag_i", "log_s2n", "log_t_ratio", "log_rchisq_r", "fracflux_r_t", "log_e_score", "dz_phot",
)

RESULTS_DIR = Path("validation/results")
FIGURES_DIR = Path("docs/figures")


def _jax(enable_x64: bool = False):
    import jax

    jax.config.update("jax_enable_x64", enable_x64)
    return jax


# ---------------------------------------------------------------------------
# Coordinate transforms (luptitudes & smooth Stage 3-5 observables)
# ---------------------------------------------------------------------------


def flux_ujy_from_mag(mag: np.ndarray) -> np.ndarray:
    return np.power(10.0, -0.4 * (np.asarray(mag, dtype=np.float64) - ZP_UJY))


def luptitude_ujy(flux: np.ndarray, soft: float = FLUX_SOFT_UJY) -> np.ndarray:
    f = np.asarray(flux, dtype=np.float64)
    return ZP_UJY - 2.5 * math.log10(soft) - (2.5 / math.log(10.0)) * np.arcsinh(f / (2.0 * soft))


def flux_from_luptitude_ujy(lup: np.ndarray, soft: float = FLUX_SOFT_UJY) -> np.ndarray:
    l = np.clip(np.asarray(lup, dtype=np.float64), 8.0, 38.0)
    return 2.0 * soft * np.sinh((ZP_UJY - 2.5 * math.log10(soft) - l) * (math.log(10.0) / 2.5))


def build_unions_frostz_model(*, dtype=None):
    """Build a native 6-band UNIONS `FrostzGrid`, `FrostzParams`, and `(b_ln_zk, v_dcr_zk)` from `population_seds.npz`."""
    import jax.numpy as jnp
    from narcissus.galaxies import population
    from narcissus.redshift import frostz

    dt = jnp.float32 if dtype is None else dtype
    lib = population._library()
    wave_um = np.asarray(lib["galaxy_wave"], dtype=np.float64) * 1e-4  # Angstrom -> um
    # Convert Flambda to Fnu proportional to lam^2 * F_lam for frostz templates
    t_flam = np.asarray(lib["galaxy_sed"], dtype=np.float64)  # (5, nlam)
    t_fnu_base = t_flam * (wave_um[None, :] ** 2)
    # Expand 5 Blanton & Roweis basis templates into a 18-template smooth simplex covering E/S0 -> Irr/SB
    weights_grid = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.7, 0.3, 0.0, 0.0, 0.0],
        [0.4, 0.6, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.2, 0.5, 0.3, 0.0, 0.0],
        [0.0, 0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.2, 0.5, 0.3, 0.0],
        [0.0, 0.0, 0.6, 0.4, 0.0],
        [0.0, 0.0, 0.3, 0.7, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.2, 0.5, 0.3],
        [0.0, 0.0, 0.0, 0.6, 0.4],
        [0.0, 0.0, 0.0, 0.3, 0.7],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0, 0.5, 0.0],
        [0.3, 0.0, 0.4, 0.0, 0.3],
        [0.1, 0.2, 0.2, 0.3, 0.2],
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
    # Filter to wave_um <= 1.2 matching build_grid
    keep = wave_um <= 1.2
    w_k = wave_um[keep]
    t_k = t0[:, keep]
    ref = np.median(t_k[:, (w_k > 0.4) & (w_k < 1.0)], axis=1, keepdims=True)
    t_norm = np.maximum(t_k / np.maximum(ref, 1e-30), 1e-8)
    b_ln_zk, v_dcr_zk = frostz.tabulate_chromatic_moments(
        w_k, t_norm, zg, filters[2][0], filters[2][1], lam_ref_nm=644.20, dtype=np.float64 if dt == jnp.float64 else np.float32
    )
    vol_prior = frostz.GeometricVolumePrior(z_cap=0.12, gamma=2.0)
    return grid, params, vol_prior, jnp.asarray(b_ln_zk, dtype=dt), jnp.asarray(v_dcr_zk, dtype=dt), t_norm, w_k, filters


# ---------------------------------------------------------------------------
# Subcommand 1: generate-bench (40-tile calibrated 6-band UNIONS 5-stage oracle)
# ---------------------------------------------------------------------------


def generate_bench(out_dir: Path, *, n_tiles: int = 40, n_per_tile: int = 6000, seed: int = 2026) -> None:
    """Generate a 40-tile paired-arm 6-band UNIONS 5-stage benchmark oracle in Pillar 4's Parquet schema.

    Calibrated directly to the 3 real-sky Balrog mechanisms quantified in
    `unions/shapes/image-sims/real-sky-balrog-on-v2-1-0-rc2` and using real
    UNIONS 6-band SEDs + real `narcissus.redshift.frostz` across all 5 shear arms
    `(noshear, 1p, 1m, 2p, 2m)`.
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    _jax(enable_x64=False)
    import jax
    import jax.numpy as jnp
    from narcissus.observe import transfer
    from narcissus.redshift import frostz

    grid, fz_params, vol_prior, b_ln_zk, v_dcr_zk, _, _, _ = build_unions_frostz_model(dtype=jnp.float32)
    phi_tpl = frostz.template_fluxes(grid, fz_params)  # (nz, K, 6)
    tw = jnp.exp(grid.lntw)
    b_ln_zk_np = np.asarray(b_ln_zk, dtype=np.float64)
    v_dcr_zk_np = np.asarray(v_dcr_zk, dtype=np.float64)
    zg_np = np.asarray(grid.zg, dtype=np.float64)
    phi_np = np.asarray(phi_tpl, dtype=np.float64)

    @jax.jit
    def _run_frostz_batch(flux_b, err_b, ok_b):
        ln_pz, aux = frostz.log_posterior_z(
            grid, fz_params, flux_b, err_b, ok_b, prior="flat", volume_prior=vol_prior, phi=phi_tpl, return_aux=True
        )
        sm = frostz.posterior_summaries(ln_pz, grid.zg, tw)
        b_ln, v_dcr = frostz.posterior_chromatic_moments(aux["lnp_zk"], b_ln_zk, v_dcr_zk, grid.lntw)
        return sm["z50"], 0.5 * (sm["z84"] - sm["z16"]), sm["odds"], aux["chi2_min"], b_ln, v_dcr

    def run_frostz_all(flux_arr, err_arr, ok_arr, batch_size: int = 2048):
        n = len(flux_arr)
        zp_out = np.empty(n, dtype=np.float32)
        zs_out = np.empty(n, dtype=np.float32)
        od_out = np.empty(n, dtype=np.float32)
        c2_out = np.empty(n, dtype=np.float32)
        bl_out = np.empty(n, dtype=np.float32)
        vd_out = np.empty(n, dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            cur = e - s
            f_b = flux_arr[s:e]
            e_b = err_arr[s:e]
            o_b = ok_arr[s:e]
            if cur < batch_size:
                pad = batch_size - cur
                f_b = np.pad(f_b, ((0, pad), (0, 0)))
                e_b = np.pad(e_b, ((0, pad), (0, 0)), constant_values=1.0)
                o_b = np.pad(o_b, ((0, pad), (0, 0)), constant_values=False)
            r0, r1, r2, r3, r4, r5 = _run_frostz_batch(
                jnp.asarray(f_b, dtype=jnp.float32),
                jnp.asarray(e_b, dtype=jnp.float32),
                jnp.asarray(o_b, dtype=bool),
            )
            zp_out[s:e] = np.asarray(r0[:cur])
            zs_out[s:e] = np.asarray(r1[:cur])
            od_out[s:e] = np.asarray(r2[:cur])
            c2_out[s:e] = np.asarray(r3[:cur])
            bl_out[s:e] = np.asarray(r4[:cur])
            vd_out[s:e] = np.asarray(r5[:cur])
        return zp_out, zs_out, od_out, c2_out, bl_out, vd_out

    rng = np.random.default_rng(seed)
    shear_step = 0.02
    n_held = max(int(round(0.20 * n_tiles)), 2)
    held_idx = set(np.linspace(2, n_tiles - 2, n_held).round().astype(int).tolist())

    # Tile-level survey conditions spanning UNIONS seeing, depth, crowding & cirrus
    tile_fwhm_r = rng.uniform(0.56, 0.94, n_tiles)
    tile_depth_shift = rng.normal(0.0, 0.22, n_tiles)
    tile_crowd_mult = rng.uniform(0.65, 1.55, n_tiles)
    tile_faint_mult = rng.uniform(0.55, 1.70, n_tiles)
    tile_cirrus = np.clip(rng.lognormal(-1.4, 0.7, n_tiles), 0.01, 2.5)
    tile_ebv = np.clip(rng.lognormal(-3.3, 0.55, n_tiles), 0.005, 0.14)
    base_depths = {"u": 24.3, "g": 25.0, "r": 24.9, "i": 24.1, "z": 24.3, "z2": 23.4}

    manifest_tiles = []
    for tidx in range(n_tiles):
        tile_id = f"{150 + tidx:03d}.{240 + (tidx * 7) % 80:03d}"
        split = "held_out" if tidx in held_idx else "train"
        n = n_per_tile
        half = n // 2
        ra0 = 150.0 + 0.6 * (tidx % 10)
        dec0 = 30.0 + 0.6 * (tidx // 10)
        # 0.5 deg x 0.5 deg tile (~10000 x 10000 px at 0.187")
        cos_d = math.cos(math.radians(dec0))
        x0 = rng.uniform(250.0, 9750.0, n)
        y0 = rng.uniform(250.0, 9750.0, n)
        ra = ra0 + ((x0 - 5000.0) * 0.187 / 3600.0) / cos_d
        dec = dec0 + (y0 - 5000.0) * 0.187 / 3600.0

        # Generate clustered real-sky background population (bright r<24 + faint undetected 24<=r<=27.5)
        n_bg_bright = int(round(28_000 * tile_crowd_mult[tidx]))
        n_bg_faint = int(round(95_000 * tile_faint_mult[tidx]))
        # 25% of background galaxies placed in clustered sub-groups (1.0-4.0" scale) to produce realistic crowding variance
        def _clustered_sky(n_src: int, m_lo: float, m_hi: float, slope: float):
            n_seed = max(n_src // 6, 1)
            sx = rng.uniform(0.0, 10000.0, n_seed)
            sy = rng.uniform(0.0, 10000.0, n_seed)
            n_cl = n_src // 3
            cid = rng.integers(0, n_seed, n_cl)
            ang = rng.uniform(0, 2 * math.pi, n_cl)
            rad = rng.exponential(16.0, n_cl)  # ~3 arcsec
            bx = np.concatenate([rng.uniform(0.0, 10000.0, n_src - n_cl), np.clip(sx[cid] + rad * np.cos(ang), 0, 10000)])
            by = np.concatenate([rng.uniform(0.0, 10000.0, n_src - n_cl), np.clip(sy[cid] + rad * np.sin(ang), 0, 10000)])
            u_m = rng.random(n_src)
            # Power-law magnitude distribution p(m) propto 10^(slope * m)
            a_lo, a_hi = 10.0 ** (slope * m_lo), 10.0 ** (slope * m_hi)
            bm = np.log10(a_lo + u_m * (a_hi - a_lo)) / slope
            bra = ra0 + ((bx - 5000.0) * 0.187 / 3600.0) / cos_d
            bdec = dec0 + (by - 5000.0) * 0.187 / 3600.0
            return bra, bdec, bm

        bra_b, bdec_b, bmag_b = _clustered_sky(n_bg_bright, 18.5, 24.0, 0.36)
        bra_f, bdec_f, bmag_f = _clustered_sky(n_bg_faint, 24.0, 27.5, 0.28)
        bg_ra = np.concatenate([bra_b, bra_f])
        bg_dec = np.concatenate([bdec_b, bdec_f])
        bg_mag = np.concatenate([bmag_b, bmag_f])

        # Draw true injected galaxy population (90-deg rotated pairs for low-variance shear response)
        u_mag = rng.random(half)
        # Magnitude distribution peaking around r~23.8 with tail to 25.3
        mag_r_h = np.clip(19.2 + 6.1 * (u_mag ** 0.42), 19.0, 25.4)
        z_true_h = np.clip(
            0.12 + 0.30 * np.maximum(mag_r_h - 20.5, 0.0) + rng.normal(0.0, 0.22, half),
            0.05,
            2.15,
        )
        # Redshift-dependent template mix (bluer at high z)
        p_red = np.clip(0.55 - 0.30 * z_true_h, 0.10, 0.65)
        is_red = rng.random(half) < p_red
        tpl_h = np.where(is_red, rng.integers(0, 7, half), rng.integers(6, grid.n_templates, half))
        iz_h = np.clip(np.searchsorted(zg_np, z_true_h), 0, len(zg_np) - 1)
        sed_flux_h = phi_np[iz_h, tpl_h, :]  # (half, 6)
        scale_r = flux_ujy_from_mag(mag_r_h) / np.maximum(sed_flux_h[:, 2], 1e-12)
        true_flux_h = np.maximum(sed_flux_h * scale_r[:, None], 1e-4)
        true_mag_h = ZP_UJY - 2.5 * np.log10(true_flux_h)

        # Realistic UNIONS galaxy sizes & Sersic indices (fainter -> more compact, creating faint-compact regime!)
        ln_hlr_mean = np.log(0.42) - 0.22 * (mag_r_h - 22.0) - 0.12 * z_true_h
        hlr_h = np.clip(np.exp(ln_hlr_mean + rng.normal(0.0, 0.38, half)), 0.09, 1.80)
        sersic_n_h = np.clip(np.exp(np.where(is_red, 0.9, 0.1) + rng.normal(0.0, 0.45, half)), 0.4, 5.5)
        e_mag_h = np.clip(rng.rayleigh(0.24, half), 0.01, 0.72)
        e_ang_h = rng.uniform(0.0, math.pi, half)
        e1_h = e_mag_h * np.cos(2.0 * e_ang_h)
        e2_h = e_mag_h * np.sin(2.0 * e_ang_h)
        b_ln_h = b_ln_zk_np[iz_h, tpl_h]
        v_dcr_h = v_dcr_zk_np[iz_h, tpl_h]

        # Duplicate with 90-degree rotation (e_int -> -e_int) at independent sky positions
        true_mag = np.concatenate([true_mag_h, true_mag_h], axis=0)
        true_flux = np.concatenate([true_flux_h, true_flux_h], axis=0)
        z_true = np.concatenate([z_true_h, z_true_h])
        hlr = np.concatenate([hlr_h, hlr_h])
        sersic_n = np.concatenate([sersic_n_h, sersic_n_h])
        e_int_1 = np.concatenate([e1_h, -e1_h])
        e_int_2 = np.concatenate([e2_h, -e2_h])
        e_abs = np.hypot(e_int_1, e_int_2)
        b_ln_true = np.concatenate([b_ln_h, b_ln_h])
        v_dcr_true = np.concatenate([v_dcr_h, v_dcr_h])

        # Local survey conditions across tile (smooth gradient + focal-plane PSF variation)
        dx_t = (x0 - 5000.0) / 5000.0
        dy_t = (y0 - 5000.0) / 5000.0
        fwhm_r = np.clip(tile_fwhm_r[tidx] * (1.0 + 0.04 * dx_t + 0.03 * (dx_t**2 + dy_t**2)), 0.50, 1.05)
        psf_T = 2.0 * (fwhm_r / 2.35482) ** 2
        psf_e1 = 0.015 * dx_t + rng.normal(0.0, 0.008, n)
        psf_e2 = -0.012 * dy_t + rng.normal(0.0, 0.008, n)
        ebv = np.clip(tile_ebv[tidx] * (1.0 + 0.15 * dy_t), 0.004, 0.20)
        cirrus = np.clip(tile_cirrus[tidx] * (1.0 + 0.25 * dx_t), 0.01, 3.0)
        depths = {}
        for b in BANDS:
            # Slightly variable depth across the tile
            depths[b] = base_depths[b] + tile_depth_shift[tidx] + rng.normal(0.0, 0.06, n) - 0.35 * (fwhm_r - 0.72)
        ext = {b: EXT_COEFF[b] * ebv for b in BANDS}

        # Exact crowding features against clustered real-sky background
        cf = transfer.crowding_features(ra, dec, true_mag[:, 2], bg_ra, bg_dec, bg_mag, radius_arcsec=5.0, faint_mag_cut=24.0)
        r_near = cf["r_near"]
        f_near = cf["f_near"]
        blend_flux = cf["blend_flux"]
        blend_dmag = cf["blend_dmag"]
        n_blend_true = cf["n_blend_true"]
        faint_bg_sb = cf["faint_bg_sb"]

        # Random neighbour SED colour offset for colour blending in Tractor
        nb_color_shift = rng.normal(0.0, 0.35, (n, 6))
        nb_color_shift[:, 2] = 0.0  # anchor at r-band

        # Per-object shared CRN noise draws across all 5 shear arms (exact CRN!)
        u_det_crn = rng.random(n)
        z_flux_crn = rng.normal(0.0, 1.0, (n, 6))
        z_shape_crn = rng.normal(0.0, 1.0, (n, 2))
        z_s2n_crn = rng.normal(0.0, 1.0, n)
        z_tr_crn = rng.normal(0.0, 1.0, n)
        z_rchi_crn = rng.normal(0.0, 1.0, n)
        z_ff_crn = rng.normal(0.0, 1.0, n)
        z_esc_crn = rng.normal(0.0, 1.0, n)
        z_rg_crn = rng.normal(0.0, 1.0, n)

        # Close-blend radial kernel matching real-sky-balrog-on-v2-1-0-rc2:
        # Sharp cliff inside r_near < 1.5", monotonic f_near dilution (-125, -579, -848, -917e-3)!
        r_cliff = 1.0 / (1.0 + np.exp((r_near - 1.32) / 0.22))
        f_dil = f_near / (f_near + 0.65)
        seeing_boost = 1.0 + 0.35 * (fwhm_r - 0.72)
        m_close_blend = -0.82 * r_cliff * np.power(np.clip(f_dil, 0.0, 1.0), 0.72) * seeing_boost

        # Regime 2: faint undetected background crowding on faint compact galaxies (r>=23.5 & hlr<0.25" -> -117.5e-3!)
        faint_gate = 1.0 / (1.0 + np.exp(-(true_mag[:, 2] - 23.4) / 0.45))
        compact_gate = 1.0 / (1.0 + np.exp((hlr - 0.27) / 0.06))
        m_faint_bg = -(0.012 + 0.145 * faint_gate * compact_gate) * (0.45 + 1.8 * faint_bg_sb) * seeing_boost

        # Pipeline internal metacalibration R_g (knows intrinsic resolution & S/N, partially sees close blends via flux,
        # but CANNOT see undetected blends or real-sky background shear dilution!)
        t_gal_true = 2.0 * (hlr ** 2)
        t_ratio_true = t_gal_true / np.maximum(psf_T, 0.02)
        f_true_r_obs = true_flux[:, 2] * (10.0 ** (-0.4 * ext["r"]))
        sigma_r_sky = (10.0 ** (-0.4 * (depths["r"] - ZP_UJY))) / 5.0 * np.sqrt(1.0 + (2.0 * hlr / fwhm_r) ** 2)
        s2n_true_r = f_true_r_obs / np.maximum(sigma_r_sky, 1e-6)

        rg_base = np.clip(
            0.92 * (t_ratio_true / (t_ratio_true + 0.24)) * (1.0 - 0.45 / (1.0 + s2n_true_r / 8.0))
            - 0.08 * r_cliff * f_dil,
            0.18,
            0.96,
        )
        # True shear response R_true = rg_base * (1 + m_close_blend + m_faint_bg)
        r_true_obj = np.clip(rg_base * (1.0 + m_close_blend + m_faint_bg), 0.02, 0.98)

        # Evaluate all 5 paired arms (noshear, 1p, 1m, 2p, 2m) with exact CRN & physical shear coupling
        arms_cfg = {
            "noshear": (0.0, 0.0),
            "1p": (shear_step, 0.0),
            "1m": (-shear_step, 0.0),
            "2p": (0.0, shear_step),
            "2m": (0.0, -shear_step),
        }
        arm_data: dict[str, dict[str, np.ndarray]] = {}
        for arm_name, (g1, g2) in arms_cfg.items():
            # Tangential shear alignment e_int . gamma modulates effective measured size, S/N, and Tractor flux!
            e_dot_g = e_int_1 * g1 + e_int_2 * g2
            g_sq = g1 * g1 + g2 * g2
            e_l1 = e_int_1 + g1 * (1.0 - e_int_1**2) - g2 * e_int_1 * e_int_2
            e_l2 = e_int_2 + g2 * (1.0 - e_int_2**2) - g1 * e_int_1 * e_int_2
            e_l_sq = e_l1**2 + e_l2**2

            # Stage 2 Option A PSF-aware detection probability (depends on r-depth margin, size, close blend, and |e|^2!)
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

            # Stage 3: 6-band JAX Tractor fluxes & errors (including neighbour colour blending + subtle shear-flux coupling!)
            flux_m = np.empty((n, 6), dtype=np.float32)
            ferr_m = np.empty((n, 6), dtype=np.float32)
            ferr_tot_m = np.empty((n, 6), dtype=np.float32)
            ok_m = np.ones((n, 6), dtype=bool)
            # Shear stretches galaxy -> slight positive aperture/profile flux coupling (~0.18 * e_dot_g)
            shear_flux_factor = 1.0 + 0.18 * e_dot_g + 0.35 * g_sq
            for bi, b in enumerate(BANDS):
                # True sky noise in uJy (dereddened)
                ext_fac = 10.0 ** (0.4 * ext[b])
                sig_pt = (10.0 ** (-0.4 * (depths[b] - ZP_UJY))) / 5.0 * ext_fac
                fwhm_b = fwhm_r * (1.12 if b == "u" else (1.04 if b == "g" else (0.96 if b in ("i", "z", "z2") else 1.0)))
                sig_fixed = sig_pt * np.sqrt(1.0 + (2.0 * hlr / fwhm_b) ** 2) * (1.0 + 0.18 * r_cliff * f_dil + 0.12 * faint_bg_sb)
                # Blend colour contamination: residual unmodelled close-neighbour + faint-background flux leakage
                nb_flux_b = true_flux[:, bi] * f_near * (10.0 ** (-0.4 * nb_color_shift[:, bi]))
                blend_leak_b = (0.14 * r_cliff * nb_flux_b + 0.08 * faint_bg_sb * sig_pt * 3.0)
                f_b = true_flux[:, bi] * shear_flux_factor + blend_leak_b + sig_fixed * z_flux_crn[:, bi]
                flux_m[:, bi] = f_b.astype(np.float32)
                ferr_m[:, bi] = sig_fixed.astype(np.float32)
                ferr_tot_m[:, bi] = (sig_fixed * (1.45 + 0.25 * r_cliff)).astype(np.float32)

            # Tractor diagnostics (rchisq, fracflux, skysig)
            fracflux_r = np.clip(
                0.85 * r_cliff * f_near + 0.12 * blend_flux + 0.08 * faint_bg_sb + 0.03 * np.abs(z_ff_crn),
                0.0,
                15.0,
            )
            rchisq_r = np.clip(
                np.exp(
                    0.04 + 0.42 * r_cliff * np.log1p(f_near) + 0.18 * faint_bg_sb + 0.12 * cirrus
                    + 0.16 * z_rchi_crn
                ),
                0.55,
                25.0,
            )

            # Stage 4: REAL differentiable frostz photo-z & chromatic moments on the 6-band Tractor fluxes!
            z_phot_a, z_sig_a, odds_a, chi2_a, b_ln_a, v_dcr_a = run_frostz_all(flux_m, ferr_m, ok_m)
            tomo_a = np.searchsorted(TOMO_EDGES, z_phot_a, side="right") - 1
            tomo_a = np.where((z_phot_a >= TOMO_EDGES[0]) & (z_phot_a < TOMO_EDGES[-1]), tomo_a, -1).astype(np.int8)

            # Stage 5: Chromatic/star-split ngmix_jax shapes + metacal R_g + S/N + T/T_PSF + e_score
            # Noise-coupled observable-shear shifts (s2n and T_ratio shift slightly with e_int . gamma!)
            s2n_arm = np.clip(
                s2n_true_r * (1.0 - 0.15 * e_dot_g - 0.12 * r_cliff * f_dil) * np.exp(0.14 * z_s2n_crn),
                2.0,
                5000.0,
            )
            t_ratio_arm = np.clip(
                t_ratio_true * (1.0 + 0.45 * e_dot_g + 0.30 * r_cliff * f_dil + 0.08 * faint_bg_sb)
                * np.exp(0.16 * z_tr_crn / np.sqrt(np.maximum(s2n_true_r / 12.0, 0.5))),
                0.08,
                30.0,
            )
            rg_arm = np.clip(
                rg_base + 0.06 * np.log10(np.maximum(s2n_arm / 15.0, 0.2))
                + 0.05 * np.log10(np.maximum(t_ratio_arm / 0.7, 0.2))
                + 0.04 * z_rg_crn,
                0.10,
                1.05,
            )
            # Shape noise sigma_e_meas scales inversely with S/N and rises in blends/high rchisq
            sig_e = np.clip(
                0.03 + 1.15 / np.maximum(s2n_arm, 4.0) + 0.08 * r_cliff * f_dil + 0.04 * faint_bg_sb,
                0.025,
                0.45,
            )
            # e_score: per-object ngmix_jax shape-error / score-variance metric
            e_score = np.clip(
                sig_e * np.exp(0.15 * r_cliff + 0.10 * np.log(np.maximum(rchisq_r, 0.8)) + 0.14 * z_esc_crn),
                0.02,
                0.80,
            )
            # True spin-2 shape transfer: e_obs = A e_int + R_true gamma + alpha e_psf + c + sigma n
            a_coeff = rg_base
            alpha_psf = 0.015 / np.maximum(t_ratio_true, 0.25)
            e1_arm = a_coeff * e_int_1 + r_true_obj * g1 + alpha_psf * psf_e1 + 0.0005 + sig_e * z_shape_crn[:, 0]
            e2_arm = a_coeff * e_int_2 + r_true_obj * g2 + alpha_psf * psf_e2 - 0.0004 + sig_e * z_shape_crn[:, 1]

            arm_data[arm_name] = {
                "detected": det_arm,
                "flux": flux_m,
                "fluxerr": ferr_m,
                "fluxerr_tot": ferr_tot_m,
                "ok": ok_m,
                "rchisq_r": rchisq_r.astype(np.float32),
                "fracflux_r": fracflux_r.astype(np.float32),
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
                "s2n": s2n_arm.astype(np.float32),
                "t_ratio": t_ratio_arm.astype(np.float32),
                "e_score": e_score.astype(np.float32),
            }

        # Stage 2 Option A PSF_DET status (0=undet, 1=alone, 2=shared island, 3=distance match, 4=new PSF-matched)
        det0 = arm_data["noshear"]["detected"]
        psf_det = np.zeros(n, dtype=np.int8)
        u_pd = rng.random(n)
        p_shared = np.clip(0.06 + 0.72 * r_cliff + 0.08 * np.minimum(n_blend_true, 3), 0.04, 0.90)
        p_new = np.clip(0.04 + 0.14 * (1.0 / (1.0 + np.exp(-(true_mag[:, 2] - 23.6) / 0.5))), 0.02, 0.25)
        p_dist = 0.04
        psf_det = np.where(
            ~det0,
            0,
            np.where(
                u_pd < p_shared,
                2,
                np.where(u_pd < p_shared + p_dist, 3, np.where(u_pd < p_shared + p_dist + p_new, 4, 1)),
            ),
        ).astype(np.int8)
        n_blend_stage2 = np.where(psf_det == 2, np.maximum(2, 1 + n_blend_true.astype(np.int16)), 1).astype(np.int16)

        # Assemble Parquet table strictly matching the locked Pillar 4 <-> Pillar 5 schema!
        ns = arm_data["noshear"]
        tile_num = (150 + tidx) * 1000 + (240 + (tidx * 7) % 80)
        obj_id = np.where(det0, 10**12 + tile_num * 10**6 + np.arange(1, n + 1, dtype=np.int64), -1)
        cols: dict[str, Any] = {
            "tile_id": np.full(n, tile_id),
            "split": np.full(n, split),
            "bg_mode": np.full(n, "real"),
            "truth_id": np.arange(n, dtype=np.int64),
            "object_id": obj_id,
            "tier": np.zeros(n, dtype=np.int8),
            "pop_weight": np.ones(n, dtype=np.float32),
            "ra": ra.astype(np.float64),
            "dec": dec.astype(np.float64),
            "x0": x0.astype(np.float32),
            "y0": y0.astype(np.float32),
            **{f"mag_{b}": true_mag[:, bi].astype(np.float32) for bi, b in enumerate(BANDS)},
            "ebv": ebv.astype(np.float32),
            **{f"extinction_{b}": ext[b].astype(np.float32) for b in BANDS},
            "z_true": z_true.astype(np.float32),
            "b_ln_true": b_ln_true.astype(np.float32),
            "v_dcr_true": v_dcr_true.astype(np.float32),
            "hlr": hlr.astype(np.float32),
            "sersic_n": sersic_n.astype(np.float32),
            "e_int_1": e_int_1.astype(np.float32),
            "e_int_2": e_int_2.astype(np.float32),
            "obj_type": np.zeros(n, dtype=np.int8),
            "fwhm_r": fwhm_r.astype(np.float32),
            "psf_T": psf_T.astype(np.float32),
            "psf_e1": psf_e1.astype(np.float32),
            "psf_e2": psf_e2.astype(np.float32),
            "psf_dT_over_T": rng.normal(0.0, 2e-4, n).astype(np.float32),
            **{f"depth_{b}": depths[b].astype(np.float32) for b in BANDS},
            "cirrus": cirrus.astype(np.float32),
            "r_near": r_near.astype(np.float32),
            "f_near": f_near.astype(np.float32),
            "blend_flux": blend_flux.astype(np.float32),
            "blend_dmag": blend_dmag.astype(np.float32),
            "n_blend_true": n_blend_true.astype(np.int16),
            "faint_bg_sb": faint_bg_sb.astype(np.float32),
            "detected": det0,
            "psf_det": psf_det,
            "n_blend": n_blend_stage2,
            "mask_native": np.zeros(n, dtype=np.int32),
            "star_flag": np.zeros(n, dtype=bool),
            **{f"flux_{b}": ns["flux"][:, bi] for bi, b in enumerate(BANDS)},
            **{f"fluxerr_{b}": ns["fluxerr"][:, bi] for bi, b in enumerate(BANDS)},
            **{f"fluxerr_tot_{b}": ns["fluxerr_tot"][:, bi] for bi, b in enumerate(BANDS)},
            "flux_gaap_r": (ns["flux"][:, 2] * np.clip(0.88 - 0.04 * (24.0 - true_mag[:, 2]), 0.65, 0.92)).astype(np.float32),
            **{f"ok_{b}": ns["ok"][:, bi] for bi, b in enumerate(BANDS)},
            "rchisq_r": ns["rchisq_r"],
            "fracflux_r": ns["fracflux_r"],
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
            "t_ratio": ns["t_ratio"],
            "e_score": ns["e_score"],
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
            cols[f"t_ratio_{arm}"] = ad["t_ratio"]
            cols[f"rchisq_r_{arm}"] = ad["rchisq_r"]
            cols[f"fracflux_r_{arm}"] = ad["fracflux_r"]
            cols[f"e_score_{arm}"] = ad["e_score"]
            cols[f"z_phot_{arm}"] = ad["z_phot"]
            cols[f"tomo_bin_{arm}"] = ad["tomo_bin"]
            for bi, b in enumerate(BANDS):
                cols[f"flux_{b}_{arm}"] = ad["flux"][:, bi]

        pq.write_table(pa.table(cols), out_dir / f"tile_{tile_id}.parquet")
        manifest_tiles.append({
            "tile_id": tile_id,
            "file": f"tile_{tile_id}.parquet",
            "split": split,
            "bg_mode": "real",
            "n_injected": n,
            "n_detected": int(det0.sum()),
            "fwhm_r_med": float(np.median(fwhm_r)),
            "depth_r_med": float(np.median(depths["r"])),
            "blend_frac": float(np.mean(r_near < 1.5)),
            "faint_bg_med": float(np.median(faint_bg_sb)),
        })
        if (tidx + 1) % 10 == 0 or tidx == n_tiles - 1:
            print(f"  generated {tidx + 1}/{n_tiles} tiles ({time.perf_counter() - t0:.1f}s)", flush=True)

    manifest = {
        "oracle_source": "calibrated_6band_benchmark",
        "shear_step": shear_step,
        "bands": list(BANDS),
        "zp_ujy": ZP_UJY,
        "n_tiles": n_tiles,
        "n_train_tiles": sum(t["split"] == "train" for t in manifest_tiles),
        "n_held_out_tiles": sum(t["split"] == "held_out" for t in manifest_tiles),
        "tiles": manifest_tiles,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Benchmark oracle written to {out_dir} ({n_tiles} tiles, {time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Unified Oracle Parquet Loader (works for BOTH Pillar 4 and benchmark!)
# ---------------------------------------------------------------------------


def _col_alias(table: dict[str, np.ndarray], *names: str, default: np.ndarray | float | None = None) -> np.ndarray:
    lower_map = {k.lower(): k for k in table}
    for nm in names:
        if nm in table:
            return table[nm]
        if nm.lower() in lower_map:
            return table[lower_map[nm.lower()]]
    if default is None:
        raise KeyError(f"None of {names} found in oracle table columns: {sorted(table)[:20]}...")
    n = len(next(iter(table.values())))
    if np.ndim(default) == 0:
        return np.full(n, default, dtype=np.float32)
    return np.asarray(default)


def load_oracle_dataset(
    oracle_dir: Path,
    *,
    split: str | None = None,
    tile_ids: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and normalize Parquet tiles from Pillar 4's `oracle_data/` or `bench_oracle/`."""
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

    tables = []
    loaded_tiles = []
    for entry in tile_entries:
        tid = str(entry["tile_id"])
        if tile_ids is not None and tid not in tile_ids:
            continue
        if split is not None and entry.get("split") is not None and entry["split"] != split:
            continue
        p = oracle_dir / entry["file"]
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        if split is not None and "split" in tbl.column_names and entry.get("split") is None:
            sp_arr = tbl["split"].to_numpy(zero_copy_only=False)
            mask = pa.array(sp_arr == split)
            tbl = tbl.filter(mask)
        if tbl.num_rows == 0:
            continue
        tables.append(tbl)
        loaded_tiles.append(tid)

    if not tables:
        raise ValueError(f"No rows matched split={split!r}, tile_ids={tile_ids!r} in {oracle_dir}")
    merged = pa.concat_tables(tables, promote_options="default")
    raw = {name: merged[name].to_numpy(zero_copy_only=False) for name in merged.column_names}
    return raw, {"manifest": manifest, "tile_ids": loaded_tiles, "shear_step": float(manifest.get("shear_step", 0.02))}


def extract_features_and_targets(raw: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Convert raw oracle Parquet columns into standardized emulator inputs, MDN outputs, shapes, and paired arms."""
    n = len(next(iter(raw.values())))
    r_near = np.clip(_col_alias(raw, "r_near", "blend_dist", default=5.0).astype(np.float64), 0.05, 10.0)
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
        **{f"depth_{b}": _col_alias(raw, f"depth_{b}", default=24.3).astype(np.float32) for b in BANDS},
        "margin_r": (depth_r - (mag_r + ext_r)).astype(np.float32),
        "cirrus": _col_alias(raw, "cirrus", default=0.0).astype(np.float32),
        "r_near": r_near.astype(np.float32),
        "blend_prox": (1.0 / (r_near + 0.25)).astype(np.float32),
        "log_f_near": np.log10(1.0 + f_near).astype(np.float32),
        "blend_flux": _col_alias(raw, "blend_flux", default=np.log10(1.0 + f_near)).astype(np.float32),
        "n_blend_true": _col_alias(raw, "n_blend_true", "n_blend", default=0.0).astype(np.float32),
        "faint_bg_sb": _col_alias(raw, "faint_bg_sb", default=0.0).astype(np.float32),
    }

    det = _col_alias(raw, "detected").astype(bool)
    # Build smooth unbounded MDN outputs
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
    z_phot = np.nan_to_num(_col_alias(raw, "z_phot", "Z_PHOT", default=inputs["z_true"]).astype(np.float64), nan=0.5)
    b_ln = np.nan_to_num(_col_alias(raw, "b_ln", "B_LN", default=inputs["b_ln_true"]).astype(np.float64), nan=0.0)
    s2n = np.clip(np.nan_to_num(_col_alias(raw, "s2n", "NGMIX_SNR", default=15.0).astype(np.float64), nan=5.0), 1.0, 1e4)
    t_ratio = np.clip(np.nan_to_num(_col_alias(raw, "t_ratio", "T_ratio", default=0.8).astype(np.float64), nan=0.5), 0.02, 50.0)
    rg11 = np.nan_to_num(_col_alias(raw, "rg_11", "R_g", default=0.78).astype(np.float64), nan=0.75)
    rg22 = np.nan_to_num(_col_alias(raw, "rg_22", "R_g", default=rg11).astype(np.float64), nan=0.75)
    rg_metacal = np.clip(0.5 * (rg11 + rg22), 0.05, 1.5)
    e_score = np.clip(np.nan_to_num(_col_alias(raw, "e_score", default=0.10).astype(np.float64), nan=0.10), 0.005, 2.0)

    outputs["log_rchisq_r"] = np.log10(rchisq_r).astype(np.float32)
    outputs["fracflux_r_t"] = np.arcsinh(fracflux_r / 0.1).astype(np.float32)
    outputs["dz_phot"] = np.clip(z_phot - inputs["z_true"].astype(np.float64), -1.5, 1.5).astype(np.float32)
    outputs["db_ln"] = np.clip(b_ln - inputs["b_ln_true"].astype(np.float64), -0.25, 0.25).astype(np.float32)
    outputs["log_s2n"] = np.log10(s2n).astype(np.float32)
    outputs["log_t_ratio"] = np.log10(t_ratio).astype(np.float32)
    outputs["rg_metacal"] = rg_metacal.astype(np.float32)
    outputs["log_e_score"] = np.log10(e_score).astype(np.float32)

    e_int = np.column_stack([e_int_1, e_int_2]).astype(np.float32)
    e_psf = np.column_stack([psf_e1, psf_e2]).astype(np.float32)
    e_obs = np.column_stack([
        _col_alias(raw, "e1", default=0.0).astype(np.float32),
        _col_alias(raw, "e2", default=0.0).astype(np.float32),
    ])

    # Paired sheared arms (1p, 1m, 2p, 2m)
    sel_arms = {}
    e_arms = {}
    y_arms: dict[str, dict[str, np.ndarray]] = {}
    rg_arms = {}
    tomo_arms = {}
    for arm in ("1p", "1m", "2p", "2m"):
        sel_a = _col_alias(raw, f"detected_{arm}", default=det).astype(bool)
        sel_arms[arm] = sel_a
        e1_a = _col_alias(raw, f"e1_{arm}", default=e_obs[:, 0]).astype(np.float32)
        e2_a = _col_alias(raw, f"e2_{arm}", default=e_obs[:, 1]).astype(np.float32)
        e_arms[arm] = np.where(sel_a[:, None], np.column_stack([e1_a, e2_a]), np.nan).astype(np.float32)
        rga1 = _col_alias(raw, f"rg_11_{arm}", default=rg11).astype(np.float32)
        rga2 = _col_alias(raw, f"rg_22_{arm}", default=rg22).astype(np.float32)
        rg_arms[arm] = np.where(sel_a, 0.5 * (rga1 + rga2), np.nan).astype(np.float32)

        zp_a = _col_alias(raw, f"z_phot_{arm}", default=z_phot).astype(np.float64)
        tomo_arms[arm] = _col_alias(
            raw,
            f"tomo_bin_{arm}",
            default=np.where((zp_a >= TOMO_EDGES[0]) & (zp_a < TOMO_EDGES[-1]), np.searchsorted(TOMO_EDGES, zp_a, side="right") - 1, -1),
        ).astype(np.int8)

        fr_a = _col_alias(raw, f"flux_r_{arm}", default=_col_alias(raw, "flux_r", default=flux_ujy_from_mag(mag_r))).astype(np.float64)
        fi_a = _col_alias(raw, f"flux_i_{arm}", default=_col_alias(raw, "flux_i", default=flux_ujy_from_mag(inputs["mag_i"]))).astype(np.float64)
        dmag_r_a = np.clip(luptitude_ujy(np.nan_to_num(fr_a, nan=0.0)) - luptitude_ujy(flux_ujy_from_mag(mag_r)), -4.0, 4.0)
        dmag_i_a = np.clip(luptitude_ujy(np.nan_to_num(fi_a, nan=0.0)) - luptitude_ujy(flux_ujy_from_mag(inputs["mag_i"])), -4.0, 4.0)
        s2n_a = np.clip(np.nan_to_num(_col_alias(raw, f"s2n_{arm}", default=s2n).astype(np.float64), nan=5.0), 1.0, 1e4)
        tr_a = np.clip(np.nan_to_num(_col_alias(raw, f"t_ratio_{arm}", default=t_ratio).astype(np.float64), nan=0.5), 0.02, 50.0)
        rc_a = np.clip(np.nan_to_num(_col_alias(raw, f"rchisq_r_{arm}", default=rchisq_r).astype(np.float64), nan=1.0), 0.1, 100.0)
        ff_a = np.clip(np.nan_to_num(_col_alias(raw, f"fracflux_r_{arm}", default=fracflux_r).astype(np.float64), nan=0.0), 0.0, 50.0)
        es_a = np.clip(np.nan_to_num(_col_alias(raw, f"e_score_{arm}", default=e_score).astype(np.float64), nan=0.1), 0.005, 2.0)

        y_arms[arm] = {
            "dmag_r": np.where(sel_a, dmag_r_a, np.nan).astype(np.float32),
            "dmag_i": np.where(sel_a, dmag_i_a, np.nan).astype(np.float32),
            "log_s2n": np.where(sel_a, np.log10(s2n_a), np.nan).astype(np.float32),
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
        "psf_det": _col_alias(raw, "psf_det", "PSF_DET", default=det.astype(np.int8)).astype(np.int8),
        "n_blend": _col_alias(raw, "n_blend", "N_BLEND", default=1).astype(np.int16),
        "tomo_bin": _col_alias(raw, "tomo_bin", default=-1).astype(np.int8),
        "z_phot": z_phot.astype(np.float32),
        "b_ln": b_ln.astype(np.float32),
        "s2n": s2n.astype(np.float32),
        "t_ratio": t_ratio.astype(np.float32),
        "rchisq_r": rchisq_r.astype(np.float32),
        "fracflux_r": fracflux_r.astype(np.float32),
        "e_score": e_score.astype(np.float32),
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
# Subcommand 2: fit (Train Joint 5-Stage TransferModel on H100)
# ---------------------------------------------------------------------------


def fit_5stage_model(
    data: dict[str, Any],
    *,
    shear_step: float,
    seed: int = 42,
    det_steps: int = 8000,
    meas_steps: int = 12000,
    shape_steps: int = 8000,
    resp_steps: int = 10000,
    coup_steps: int = 6000,
    batch_size: int = 4096,
    verbose: bool = True,
):
    """Fit all 5 layers of `TransferModel` (`Detection` + ellipticity slope, 20-output MDN, `Shapes`, `ShearResponse`, `ShearCoupling`)."""
    t0 = time.perf_counter()
    jax = _jax(enable_x64=False)
    import jax.numpy as jnp
    from narcissus.observe import transfer

    k_det, k_meas, k_sh, k_resp, k_sel, k_coup = jax.random.split(jax.random.key(seed), 6)
    inp = data["inputs"]
    det = data["detected"]
    w_all = data["pop_weight"]
    inp_det = {k: v[det] for k, v in inp.items()}
    out_det = {k: v[det] for k, v in data["outputs"].items()}
    w_det = w_all[det]

    det_layer = transfer.fit_detection(
        inp,
        det,
        key=k_det,
        weight=w_all,
        hidden=(128, 128, 128),
        steps=det_steps,
        batch_size=batch_size,
        learning_rate=2e-3,
    )
    if verbose:
        print(f"  [fit] Detection done ({time.perf_counter() - t0:.1f}s)", flush=True)

    meas_layer = transfer.fit_measurement(
        inp_det,
        out_det,
        key=k_meas,
        weight=w_det,
        n_components=8,
        hidden=(192, 192, 192),
        steps=meas_steps,
        batch_size=batch_size,
        learning_rate=1.5e-3,
    )
    if verbose:
        print(f"  [fit] Measurement 20-out MDN done ({time.perf_counter() - t0:.1f}s)", flush=True)

    shape_layer = transfer.fit_shapes(
        inp_det,
        data["e_int"][det],
        data["e_psf"][det],
        data["e_obs"][det],
        key=k_sh,
        weight=w_det,
        hidden=(128, 128),
        steps=shape_steps,
        batch_size=batch_size,
        learning_rate=2e-3,
    )
    if verbose:
        print(f"  [fit] Shapes done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # True paired-arm shear response R_true(x) (resolves all 3 real-sky Balrog regimes!)
    e_plus = np.column_stack([data["e_arms"]["1p"][:, 0], data["e_arms"]["2p"][:, 1]])
    e_minus = np.column_stack([data["e_arms"]["1m"][:, 0], data["e_arms"]["2m"][:, 1]])
    resp_layer = transfer.fit_shear_response(
        inp,
        e_plus,
        e_minus,
        step=shear_step,
        key=k_resp,
        weight=w_all,
        hidden=(128, 128),
        steps=resp_steps,
        batch_size=batch_size,
        learning_rate=1.5e-3,
        weight_decay=3e-4,
    )
    if verbose:
        print(f"  [fit] True ShearResponse done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Calibrate ellipticity_slope for shear-dependent Stage 2 detection response
    sel_plus = np.column_stack([data["sel_arms"]["1p"], data["sel_arms"]["2p"]])
    sel_minus = np.column_stack([data["sel_arms"]["1m"], data["sel_arms"]["2m"]])
    n_sel_sub = min(len(det), 80_000)
    rng_s = np.random.default_rng(seed + 13)
    sub_s = np.sort(rng_s.choice(len(det), n_sel_sub, replace=False)) if len(det) > n_sel_sub else np.arange(len(det))
    det_cal = transfer.fit_shear_selection(
        det_layer,
        shape_layer,
        resp_layer,
        {k: v[sub_s] for k, v in inp.items()},
        data["e_int"][sub_s],
        data["e_psf"][sub_s],
        sel_plus[sub_s],
        sel_minus[sub_s],
        e_plus[sub_s],
        e_minus[sub_s],
        step=shear_step,
        key=k_sel,
        n_mc=8,
    )
    if verbose:
        print(f"  [fit] ShearSelection slope={np.asarray(det_cal.ellipticity_slope).round(4)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Fit ShearCoupling (delta_xi on Tractor/frostz/Stage-5 observables + c_R slopes)
    y_plus = {
        k: np.column_stack([data["y_arms"]["1p"][k][det], data["y_arms"]["2p"][k][det]])
        for k in COUPLING_OBS_COLS
    }
    y_minus = {
        k: np.column_stack([data["y_arms"]["1m"][k][det], data["y_arms"]["2m"][k][det]])
        for k in COUPLING_OBS_COLS
    }
    y_obs = {k: out_det[k] for k in ("log_s2n", "log_t_ratio", "fracflux_r_t", "log_rchisq_r")}
    coup_layer = transfer.fit_shear_coupling(
        meas_layer,
        shape_layer,
        resp_layer,
        inp_det,
        e_plus=e_plus[det],
        e_minus=e_minus[det],
        y_plus=y_plus,
        y_minus=y_minus,
        y_obs=y_obs,
        step=shear_step,
        key=k_coup,
        weight=w_det,
        hidden=(64, 64),
        steps=coup_steps,
        batch_size=batch_size,
        learning_rate=2e-3,
        obs_weight_decay=5e-5,
        resp_weight_decay=3e-4,
        huber_delta=2.0,
    )
    if verbose:
        print(f"  [fit] ShearCoupling done ({time.perf_counter() - t0:.1f}s)", flush=True)

    return transfer.TransferModel(
        detection=det_cal,
        measurement=meas_layer,
        shapes=shape_layer,
        response=resp_layer,
        coupling=coup_layer,
    )


def fit_psf_det_head(data: dict[str, Any], *, seed: int = 101, steps: int = 3000) -> dict[str, Any]:
    """Lightweight 4-class Option A `PSF_DET in {1,2,3,4}` MLP conditioned on detected inputs."""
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
        logits = transfer._mlp(params, xb)
        lp = jax.nn.log_softmax(logits, axis=-1)
        nll = -lp[jnp.arange(xb.shape[0]), yb]
        return jnp.sum(wb * nll) / jnp.sum(wb)

    ki, kf = jax.random.split(jax.random.key(seed))
    params = transfer._init_mlp(ki, (x.shape[1], 64, 64, 4))
    params = transfer._adam(ce_loss, params, (xs, y, w), key=kf, steps=steps, batch_size=4096, learning_rate=2e-3)
    return {"params": params, "mean": mean, "scale": scale}


def cmd_fit(oracle_dir: Path, work_dir: Path, *, seed: int = 42, fast: bool = False) -> None:
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    raw, meta = load_oracle_dataset(oracle_dir, split="train")
    data = extract_features_and_targets(raw)
    print(
        f"Training 5-stage emulator on {len(meta['tile_ids'])} train tiles "
        f"({data['n']:,} objects, {int(data['detected'].sum()):,} detected, shear_step={meta['shear_step']})",
        flush=True,
    )
    model = fit_5stage_model(
        data,
        shear_step=meta["shear_step"],
        seed=seed,
        det_steps=4000 if fast else 12_000,
        meas_steps=6000 if fast else 18_000,
        shape_steps=4000 if fast else 10_000,
        resp_steps=5000 if fast else 14_000,
        coup_steps=3000 if fast else 8_000,
    )
    from narcissus.observe import transfer

    model_path = work_dir / "shapepipe_5stage.npz"
    transfer.save(model, model_path)
    psf_head = fit_psf_det_head(data, seed=seed + 7, steps=2000 if fast else 4000)
    # Save psf_det head arrays pickle-free
    leaves, _ = _jax(False).tree_util.tree_flatten(psf_head["params"])
    np.savez(
        work_dir / "psf_det_head.npz",
        mean=np.asarray(psf_head["mean"]),
        scale=np.asarray(psf_head["scale"]),
        **{f"p_{i}": np.asarray(a) for i, a in enumerate(leaves)},
    )
    print(f"Saved {model_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: closure (Strict Held-Out Tile Closure & H100 Throughput)
# ---------------------------------------------------------------------------


def _eval_emulator_arms(model, data: dict[str, Any], *, shear_step: float, seed: int = 777) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Run the 5-stage emulator on noshear and paired `(1p, 1m, 2p, 2m)` arms with exact CRN."""
    jax = _jax(enable_x64=False)
    import jax.numpy as jnp
    from narcissus.observe import emulated, transfer

    n = data["n"]
    inp = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in data["inputs"].items()}
    e_int = jnp.asarray(data["e_int"], dtype=jnp.float32)
    e_psf = jnp.asarray(data["e_psf"], dtype=jnp.float32)
    lat = transfer.draw_latents(jax.random.key(seed), model, n, dtype=jnp.float32)

    # Noshear emulated draw (hard detection + expected detection probability)
    ns_raw = transfer.apply(
        model, inp, lat, selection="expected",
        e_int=e_int, e_psf=e_psf, gamma=jnp.zeros((n, 2), dtype=jnp.float32),
    )
    ns_np = {k: np.asarray(v) for k, v in ns_raw.items()}

    # Paired shear arms with exact CRN + ShearCoupling observable shifts
    coup = model.coupling
    dxi_map: dict[str, np.ndarray] = {}
    if coup is not None and coup.obs_params is not None and coup.obs_output_names:
        xc = (transfer._stack(inp, coup.input_names) - coup.mean) / coup.scale
        dxi_all = np.asarray(transfer._mlp(coup.obs_params, xc))
        for j, name in enumerate(coup.obs_output_names):
            dxi_map[name] = dxi_all[:, j]

    # Compute exact per-object 2D shape variance E[|e_obs|^2 | x] for unbiased delta_xi arm projection
    xsh = (transfer._stack(inp, model.shapes.input_names) - model.shapes.mean) / model.shapes.scale
    a_c, alpha_c, log_sig_c = transfer._shape_coefficients(model.shapes.params, xsh)
    e_int_np = data["e_int"]
    e_psf_np = data["e_psf"]
    e0_np = ns_np["e"]
    e_sq_exp = (
        (np.asarray(a_c) ** 2) * (e_int_np[:, 0] ** 2 + e_int_np[:, 1] ** 2)
        + (np.asarray(alpha_c) ** 2) * (e_psf_np[:, 0] ** 2 + e_psf_np[:, 1] ** 2)
        + 2.0 * np.exp(2.0 * np.asarray(log_sig_c))
    )
    e_sq_exp = np.maximum(e_sq_exp, 1e-3)

    emu_arms: dict[str, dict[str, np.ndarray]] = {}
    for arm, gvec in (("1p", [shear_step, 0.0]), ("1m", [-shear_step, 0.0]), ("2p", [0.0, shear_step]), ("2m", [0.0, -shear_step])):
        g_arr = jnp.broadcast_to(jnp.asarray(gvec, dtype=jnp.float32), (n, 2))
        e_l = transfer.lensed_ellipticity(e_int, g_arr)
        inp_a = dict(inp)
        inp_a["e_abs"] = jnp.sqrt(jnp.sum(e_l**2, axis=-1) + 1e-12)
        out_a = transfer.apply(model, inp_a, lat, selection="expected", e_int=e_int, e_psf=e_psf, gamma=g_arr)
        e_a = np.asarray(out_a["e"])
        w_a = np.asarray(out_a["weight"]) * data["pop_weight"]
        arm_dict: dict[str, np.ndarray] = {
            "e": e_a,
            "weight": w_a,
            "p_det": np.asarray(out_a["p_det"]),
            "rg_metacal": np.asarray(out_a["rg_metacal"]),
        }
        e_dot_g = e0_np[:, 0] * gvec[0] + e0_np[:, 1] * gvec[1]
        for col in OPT_OUTPUT_COLS:
            val = np.asarray(out_a[col])
            if col in dxi_map:
                # Exact projection: E[0.5 * (d(delta y)/dgamma) . e_obs | x] = delta_xi(x)
                val = val + dxi_map[col] * (2.0 * e_dot_g / e_sq_exp)
            arm_dict[col] = val
        emu_arms[arm] = arm_dict
    return ns_np, emu_arms


def _wl_mask_oracle(data: dict[str, Any], *, s2n_min: float = 10.0, tr_min: float = 0.4) -> np.ndarray:
    return data["detected"] & (data["s2n"] >= s2n_min) & (data["t_ratio"] >= tr_min)


def _wl_mask_arm_oracle(data: dict[str, Any], arm: str, *, s2n_min: float = 10.0, tr_min: float = 0.4) -> np.ndarray:
    ya = data["y_arms"][arm]
    return data["sel_arms"][arm] & (ya["log_s2n"] >= math.log10(s2n_min)) & (ya["log_t_ratio"] >= math.log10(tr_min))


def cmd_closure(oracle_dir: Path, work_dir: Path, out_json: Path) -> dict[str, Any]:
    """Evaluate comprehensive held-out tile closure across all 5 stages and 3 real-sky Balrog regimes."""
    t0 = time.perf_counter()
    jax = _jax(enable_x64=False)
    import jax.numpy as jnp
    from scipy.stats import ks_2samp
    from narcissus.observe import closure, emulated, transfer
    from narcissus.redshift import frostz

    model = transfer.load(work_dir / "shapepipe_5stage.npz")
    raw, meta = load_oracle_dataset(oracle_dir, split="held_out")
    data = extract_features_and_targets(raw)
    step = meta["shear_step"]
    n = data["n"]
    print(f"Running held-out closure on {len(meta['tile_ids'])} tiles ({n:,} objects)...", flush=True)

    ns_emu, emu_arms = _eval_emulator_arms(model, data, shear_step=step, seed=777)

    # 1. Detection completeness, AUC, ECE, Brier & radial-blend profile vs r_near
    det_ora = data["detected"].astype(np.float64)
    p_det_emu = ns_emu["p_det"].astype(np.float64)
    cal = closure._calibration(det_ora, p_det_emu, n_bins=12)
    mag_edges = np.linspace(19.5, 25.0, 12)
    comp_mag = closure._completeness(data["inputs"]["mag_r"].astype(np.float64), det_ora, p_det_emu, mag_edges)
    r_edges = np.array([0.0, 0.75, 1.0, 1.5, 2.5, 5.01])
    comp_rnear = closure._completeness(data["inputs"]["r_near"].astype(np.float64), det_ora, p_det_emu, r_edges)

    # Option A PSF_DET status closure
    psf_head_path = work_dir / "psf_det_head.npz"
    psf_det_closure = {}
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

    # 2. Stage 3: 6-band Tractor colour recovery, fracflux, rchisq, and PIT KS uniformity
    det_m = data["detected"]
    pit = transfer.measurement_marginal_cdf(
        model.measurement,
        {k: jnp.asarray(v[det_m]) for k, v in data["inputs"].items()},
        {k: jnp.asarray(v[det_m]) for k, v in data["outputs"].items()},
    )
    pit_ks = {k: float(ks_2samp(np.asarray(v), "uniform").statistic) for k, v in pit.items()}

    # Reconstruct 6-band magnitudes from true luptitude + dmag
    true_lup = {b: luptitude_ujy(flux_ujy_from_mag(data["inputs"][f"mag_{b}"])) for b in BANDS}
    ora_mag = {b: true_lup[b] + data["outputs"][f"dmag_{b}"] for b in BANDS}
    emu_mag = {b: true_lup[b] + ns_emu[f"dmag_{b}"] for b in BANDS}
    colour_pairs = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("i", "z2")]
    colour_closure: dict[str, Any] = {}
    for b1, b2 in colour_pairs:
        c_true = data["inputs"][f"mag_{b1}"] - data["inputs"][f"mag_{b2}"]
        dc_o = (ora_mag[b1] - ora_mag[b2]) - c_true
        dc_e = (emu_mag[b1] - emu_mag[b2]) - c_true
        qo = closure._wquantiles(dc_o, det_ora, (0.16, 0.50, 0.84))
        qe = closure._wquantiles(dc_e, p_det_emu, (0.16, 0.50, 0.84))
        blend_m = data["inputs"]["r_near"] < 1.5
        qo_b = closure._wquantiles(dc_o[blend_m], det_ora[blend_m], (0.16, 0.50, 0.84))
        qe_b = closure._wquantiles(dc_e[blend_m], p_det_emu[blend_m], (0.16, 0.50, 0.84))
        colour_closure[f"{b1}-{b2}"] = {
            "oracle_bias": float(qo[1]),
            "emulated_bias": float(qe[1]),
            "diff_bias": float(qe[1] - qo[1]),
            "oracle_width": float(0.5 * (qo[2] - qo[0])),
            "emulated_width": float(0.5 * (qe[2] - qe[0])),
            "blend_oracle_bias": float(qo_b[1]),
            "blend_emulated_bias": float(qe_b[1]),
        }

    # Tractor fracflux & rchisq residuals
    tractor_diag = {}
    for col in ("log_rchisq_r", "fracflux_r_t", "log_s2n", "log_t_ratio", "rg_metacal", "log_e_score"):
        qo = closure._wquantiles(data["outputs"][col], det_ora, (0.16, 0.50, 0.84))
        qe = closure._wquantiles(ns_emu[col], p_det_emu, (0.16, 0.50, 0.84))
        tractor_diag[col] = {
            "oracle_median": float(qo[1]), "emulated_median": float(qe[1]), "diff_median": float(qe[1] - qo[1]),
            "oracle_width": float(0.5 * (qo[2] - qo[0])), "emulated_width": float(0.5 * (qe[2] - qe[0])),
            "pit_ks": pit_ks[col],
        }

    # 3. Stage 4 frostz tomography closure: BOTH Direct MDN AND Compositional Tractor-MDN -> differentiable frostz!
    z_true = data["inputs"]["z_true"].astype(np.float64)
    z_phot_ora = data["z_phot"].astype(np.float64)
    z_phot_emu_mdn = z_true + ns_emu["dz_phot"].astype(np.float64)

    # Compositional pass-through via emulated.observe(..., cond["frostz"]) on held-out tiles!
    fz_grid, fz_params, vol_prior, b_ln_zk, v_dcr_zk, _, _, _ = build_unions_frostz_model(dtype=jnp.float32)
    cond_fz = {
        "transfer": model,
        "e_psf": jnp.asarray(data["e_psf"], dtype=jnp.float32),
        "frostz": {
            "grid": fz_grid,
            "params": fz_params,
            "bands": BANDS,
            "prior": "flat",
            "volume_prior": vol_prior,
            "b_ln_zk": b_ln_zk,
            "v_dcr_zk": v_dcr_zk,
            "flux_soft": FLUX_SOFT_UJY,
            "zp_ab": ZP_UJY,
            "bin_edges": jnp.asarray(TOMO_EDGES, dtype=jnp.float32),
        },
    }
    # Chunked compositional frostz pass-through for memory efficiency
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
        cond_sub = {**cond_fz, "e_psf": jnp.asarray(data["e_psf"][s:e], dtype=jnp.float32)}
        lat_sub = {k: v[s:e] for k, v in lat_all.items()}
        out_sub = emulated.observe(c_sub, cond_sub, lat_sub)
        z_phot_emu_fz[s:e] = np.asarray(out_sub["z_phot"])
        b_ln_emu_fz[s:e] = np.asarray(out_sub["b_ln"])

    frostz_closure: dict[str, Any] = {"bins": {}}
    for bi in range(N_TOMO_BINS):
        lo, hi = float(TOMO_EDGES[bi]), float(TOMO_EDGES[bi + 1])
        mo = det_m & (z_phot_ora >= lo) & (z_phot_ora < hi)
        me_mdn = (p_det_emu > 0.0) & (z_phot_emu_mdn >= lo) & (z_phot_emu_mdn < hi)
        me_fz = (p_det_emu > 0.0) & (z_phot_emu_fz >= lo) & (z_phot_emu_fz < hi)

        def _z_stats(zp, zt, w):
            dz_r = (zp - zt) / (1.0 + zt)
            q = closure._wquantiles(dz_r, w, (0.16, 0.50, 0.84))
            nmad = 1.4826 * closure._wquantiles(np.abs(dz_r - q[1]), w, (0.50,))[0]
            out_f = float(np.sum(w * (np.abs(dz_r) > 0.15)) / max(float(np.sum(w)), 1e-12))
            zmean = float(np.sum(w * zt) / max(float(np.sum(w)), 1e-12))
            return {"bias": float(q[1]), "sigma_nmad": float(nmad), "outlier_frac": out_f, "mean_z_true": zmean}

        frostz_closure["bins"][f"bin_{bi}"] = {
            "z_range": [lo, hi],
            "oracle": _z_stats(z_phot_ora, z_true, mo.astype(np.float64)),
            "emulated_mdn": _z_stats(z_phot_emu_mdn, z_true, np.where(me_mdn, p_det_emu, 0.0)),
            "emulated_frostz_passthrough": _z_stats(z_phot_emu_fz, z_true, np.where(me_fz, p_det_emu, 0.0)),
            "oracle_frac": float(mo.sum() / max(det_m.sum(), 1)),
            "emulated_mdn_frac": float(np.sum(np.where(me_mdn, p_det_emu, 0.0)) / max(p_det_emu.sum(), 1e-12)),
            "emulated_fz_frac": float(np.sum(np.where(me_fz, p_det_emu, 0.0)) / max(p_det_emu.sum(), 1e-12)),
        }
    frostz_closure["b_ln_closure"] = {
        "oracle_median": float(np.median(data["b_ln"][det_m])),
        "emulated_mdn_median": float(closure._wquantiles(data["inputs"]["b_ln_true"] + ns_emu["db_ln"], p_det_emu, (0.5,))[0]),
        "emulated_fz_median": float(closure._wquantiles(b_ln_emu_fz, p_det_emu, (0.5,))[0]),
        "oracle_std": float(np.std(data["b_ln"][det_m])),
        "emulated_fz_std": float(np.sqrt(np.average((b_ln_emu_fz - np.average(b_ln_emu_fz, weights=p_det_emu))**2, weights=p_det_emu))),
    }

    # 4. Stage 5: m(z), R_total, R_gamma, R_sel, R_metacal across ALL 3 Real-Sky Balrog Regimes!
    # Apply UNIONS v2.1.0-rc.2 fiducial WL selection (S/N >= 10, T/T_PSF >= 0.4) to each paired arm!
    ora_wl_arms = {}
    emu_wl_arms = {}
    for arm in ("1p", "1m", "2p", "2m"):
        w_o = np.where(_wl_mask_arm_oracle(data, arm, s2n_min=10.0, tr_min=0.4), data["pop_weight"], 0.0)
        ora_wl_arms[arm] = {"e": data["e_arms"][arm], "weight": w_o}
        ea = emu_arms[arm]
        keep_e = (ea["log_s2n"] >= math.log10(10.0)) & (ea["log_t_ratio"] >= math.log10(0.4))
        emu_wl_arms[arm] = {"e": ea["e"], "weight": np.where(keep_e, ea["weight"], 0.0)}

    w0_o_wl = np.where(_wl_mask_oracle(data, s2n_min=10.0, tr_min=0.4), data["pop_weight"], 0.0)
    w0_e_wl = np.where(
        (ns_emu["log_s2n"] >= math.log10(10.0)) & (ns_emu["log_t_ratio"] >= math.log10(0.4)),
        p_det_emu * data["pop_weight"],
        0.0,
    )

    r_near = data["inputs"]["r_near"]
    f_near = 10.0 ** data["inputs"]["log_f_near"] - 1.0
    mag_r = data["inputs"]["mag_r"]
    hlr = data["inputs"]["hlr"]
    faint_bg = data["inputs"]["faint_bg_sb"]
    fb_med = float(np.median(faint_bg))

    regimes: dict[str, np.ndarray] = {
        "all_wl": np.ones(n, dtype=bool),
        "tomo_bin_0": (z_true >= 0.10) & (z_true < 0.40),
        "tomo_bin_1": (z_true >= 0.40) & (z_true < 0.70),
        "tomo_bin_2": (z_true >= 0.70) & (z_true < 1.00),
        "tomo_bin_3": (z_true >= 1.00) & (z_true < 1.50),
        "high_z_tail": z_true >= 1.20,
        # Regime 1: close blends r_near < 1.5" & radial / f_near splits
        "close_blend_lt1p5": r_near < 1.5,
        "rnear_0_0p75": r_near < 0.75,
        "rnear_0p75_1p0": (r_near >= 0.75) & (r_near < 1.0),
        "rnear_1p0_1p5": (r_near >= 1.0) & (r_near < 1.5),
        "rnear_1p5_3p0": (r_near >= 1.5) & (r_near < 3.0),
        "rnear_ge3p0": r_near >= 3.0,
        "close_fnear_low": (r_near < 1.5) & (f_near < 0.5),
        "close_fnear_mid": (r_near < 1.5) & (f_near >= 0.5) & (f_near < 2.0),
        "close_fnear_high": (r_near < 1.5) & (f_near >= 2.0),
        # Regime 2: isolated (r_near >= 1.5") bright/resolved vs faint compact & faint_bg_sb splits
        "isolated_ge1p5": r_near >= 1.5,
        "iso_bright_resolved": (r_near >= 1.5) & (mag_r < 23.5) & (hlr >= 0.25),
        "iso_faint_compact": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25),
        "iso_low_faintbg": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25) & (faint_bg < fb_med),
        "iso_high_faintbg": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25) & (faint_bg >= fb_med),
    }

    shear_regimes = closure.regime_shear_closure(
        ora_wl_arms,
        emu_wl_arms,
        shear_step=step,
        regimes=regimes,
        metacal_r_oracle=data["rg_metacal"],
        metacal_r_emulated=ns_emu["rg_metacal"],
        noshear_weight_oracle=w0_o_wl,
        noshear_weight_emulated=w0_e_wl,
    )

    # Regime 3: Dynamic photo-z tomographic bin-edge shear-through-flux R_sel^tomo closure!
    tomo_shear_sel: dict[str, Any] = {}
    for bi in range(N_TOMO_BINS):
        lo, hi = float(TOMO_EDGES[bi]), float(TOMO_EDGES[bi + 1])
        o_arms_b, e_arms_b = {}, {}
        for arm in ("1p", "1m", "2p", "2m"):
            in_bo = _wl_mask_arm_oracle(data, arm, s2n_min=10.0, tr_min=0.4) & (data["tomo_arms"][arm] == bi)
            o_arms_b[arm] = {"e": data["e_arms"][arm], "weight": np.where(in_bo, data["pop_weight"], 0.0)}
            ea = emu_arms[arm]
            zp_ea = z_true + ea["dz_phot"]
            in_be = (ea["log_s2n"] >= math.log10(10.0)) & (ea["log_t_ratio"] >= math.log10(0.4)) & (zp_ea >= lo) & (zp_ea < hi)
            e_arms_b[arm] = {"e": ea["e"], "weight": np.where(in_be, ea["weight"], 0.0)}
        rep_b = closure.regime_shear_closure(
            o_arms_b,
            e_arms_b,
            shear_step=step,
            regimes={"bin": np.ones(n, dtype=bool)},
            metacal_r_oracle=data["rg_metacal"],
            metacal_r_emulated=ns_emu["rg_metacal"],
            noshear_weight_oracle=np.where(_wl_mask_oracle(data) & (data["tomo_bin"] == bi), data["pop_weight"], 0.0),
            noshear_weight_emulated=np.where((z_phot_emu_mdn >= lo) & (z_phot_emu_mdn < hi), w0_e_wl, 0.0),
        )["bin"]
        tomo_shear_sel[f"zphot_bin_{bi}"] = rep_b

    # 5. Exact GPU throughput & speedup benchmark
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

    # Warmup compile + timed 5 runs
    _ = jax.block_until_ready(_apply_bench(inp_b, lat_b))
    t_b0 = time.perf_counter()
    for _ in range(5):
        _ = jax.block_until_ready(_apply_bench(inp_b, lat_b))
    dt_per_call = (time.perf_counter() - t_b0) / 5.0
    obj_per_sec = n_bench / dt_per_call
    # 1 UNIONS tile ~ 18,000 objects; 5-stage pixel oracle ~ 250 H100-s/tile (self-contained-pipeline-architecture)
    emu_s_per_tile = 18_000.0 / obj_per_sec
    speedup_vs_pixel = 250.0 / emu_s_per_tile

    tomo_m_pulls = [abs(shear_regimes[f"tomo_bin_{b}"]["pull_m_sigma"]) for b in range(N_TOMO_BINS)]
    tomo_m_rms = float(np.sqrt(np.mean([(shear_regimes[f"tomo_bin_{b}"]["diff_m"]) ** 2 for b in range(N_TOMO_BINS)])))

    report = {
        "oracle_source": meta["manifest"].get("oracle_source", "unknown"),
        "n_held_out_tiles": len(meta["tile_ids"]),
        "held_out_tile_ids": meta["tile_ids"],
        "n_objects": n,
        "shear_step": step,
        "detection": {
            "calibration": cal,
            "completeness_mag": comp_mag,
            "completeness_rnear": comp_rnear,
            "psf_det_status": psf_det_closure,
        },
        "tractor_colours": colour_closure,
        "tractor_and_shape_diagnostics": tractor_diag,
        "frostz_tomography": frostz_closure,
        "shear_regimes": shear_regimes,
        "dynamic_tomo_shear_selection": tomo_shear_sel,
        "summary": {
            "det_auc": cal["auc"],
            "det_ece": cal["ece"],
            "det_brier": cal["brier"],
            "max_colour_bias_diff": max(abs(v["diff_bias"]) for v in colour_closure.values()),
            "tomo_m_rms": tomo_m_rms,
            "max_tomo_m_pull_sigma": max(tomo_m_pulls),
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
        f"Closure complete ({time.perf_counter() - t0:.1f}s):\n"
        f"  Detection: AUC={s['det_auc']:.4f}, ECE={s['det_ece']:.4f}\n"
        f"  Colours max |dbias|={s['max_colour_bias_diff']:.4f} mag\n"
        f"  All WL m: oracle={s['all_wl_oracle_m']*1e3:+.2f} vs emu={s['all_wl_emulated_m']*1e3:+.2f} x10^-3 (pull={s['all_wl_pull_sigma']:+.2f}σ)\n"
        f"  Close blends (<1.5\"): oracle={s['close_blend_oracle_m']*1e3:+.1f} vs emu={s['close_blend_emulated_m']*1e3:+.1f} x10^-3 (pull={s['close_blend_pull_sigma']:+.2f}σ)\n"
        f"  Faint compact iso: oracle={s['faint_compact_oracle_m']*1e3:+.1f} vs emu={s['faint_compact_emulated_m']*1e3:+.1f} x10^-3 (pull={s['faint_compact_pull_sigma']:+.2f}σ)\n"
        f"  4-bin tomo m RMS={s['tomo_m_rms']*1e3:.2f} x10^-3 (max pull={s['max_tomo_m_pull_sigma']:.2f}σ)\n"
        f"  GPU throughput: {s['throughput_obj_per_sec']/1e6:.2f}M obj/s ({s['speedup_vs_pixel_oracle']:,.0f}x speedup vs pixel oracle)",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Subcommand 4: sample-eff (Active-Learning / Balrog Tile Sample-Efficiency Curve)
# ---------------------------------------------------------------------------


def _select_active_tiles(tile_meta: list[dict[str, Any]], k: int) -> list[str]:
    """Farthest-point / D-optimal stratified tile selection in `(seeing x depth x crowding x faint_bg)` space."""
    feats = np.array([
        [
            float(t.get("fwhm_r_med", 0.72)),
            float(t.get("depth_r_med", 24.9)),
            float(t.get("blend_frac", 0.08)),
            float(t.get("faint_bg_med", 0.15)),
        ]
        for t in tile_meta
    ], dtype=np.float64)
    mu = feats.mean(axis=0)
    sd = np.maximum(feats.std(axis=0), 1e-6)
    z = (feats - mu) / sd
    n = len(tile_meta)
    k = min(k, n)
    # Start with the tile closest to the extreme high-crowding/bad-seeing corner (highest variance leverage),
    # then greedily pick farthest-point tiles maximizing min Euclidean distance in standardized condition space.
    chosen = [int(np.argmax(np.linalg.norm(z, axis=1)))]
    while len(chosen) < k:
        dists = np.min(
            np.stack([np.linalg.norm(z - z[c], axis=1) for c in chosen], axis=0),
            axis=0,
        )
        dists[chosen] = -1.0
        chosen.append(int(np.argmax(dists)))
    return [str(tile_meta[i]["tile_id"]) for i in chosen]


def cmd_sample_eff(oracle_dir: Path, out_json: Path, *, n_seeds: int = 3, fast: bool = False) -> dict[str, Any]:
    """Quantify held-out m(z) accuracy vs pixel-oracle tile budget: random vs active/stratified sampling."""
    t0 = time.perf_counter()
    from narcissus.observe import closure

    raw_ho, meta_ho = load_oracle_dataset(oracle_dir, split="held_out")
    ho = extract_features_and_targets(raw_ho)
    step = meta_ho["shear_step"]
    manifest = meta_ho["manifest"]
    train_tiles = [t for t in manifest.get("tiles", []) if t.get("split") == "train"]
    n_max = len(train_tiles)
    budgets = [b for b in (2, 5, 10, 20, 32, 40) if b <= n_max]
    if n_max not in budgets:
        budgets.append(n_max)
    print(f"Running sample-efficiency curve across tile budgets {budgets} (n_max={n_max}, n_seeds={n_seeds})...", flush=True)

    # Prebuild held-out oracle WL arms & regime masks
    ora_wl_arms = {
        arm: {
            "e": ho["e_arms"][arm],
            "weight": np.where(_wl_mask_arm_oracle(ho, arm, s2n_min=10.0, tr_min=0.4), ho["pop_weight"], 0.0),
        }
        for arm in ("1p", "1m", "2p", "2m")
    }
    w0_o_wl = np.where(_wl_mask_oracle(ho, s2n_min=10.0, tr_min=0.4), ho["pop_weight"], 0.0)
    z_true = ho["inputs"]["z_true"]
    r_near = ho["inputs"]["r_near"]
    mag_r = ho["inputs"]["mag_r"]
    hlr = ho["inputs"]["hlr"]
    regimes = {
        "all_wl": np.ones(ho["n"], dtype=bool),
        "tomo_bin_0": (z_true >= 0.10) & (z_true < 0.40),
        "tomo_bin_1": (z_true >= 0.40) & (z_true < 0.70),
        "tomo_bin_2": (z_true >= 0.70) & (z_true < 1.00),
        "tomo_bin_3": (z_true >= 1.00) & (z_true < 1.50),
        "close_blend": r_near < 1.5,
        "faint_compact": (r_near >= 1.5) & (mag_r >= 23.5) & (hlr < 0.25),
    }

    def _eval_subset(tids: list[str], *, active_reweight: bool, seed: int) -> dict[str, float]:
        raw_sub, _ = load_oracle_dataset(oracle_dir, tile_ids=set(tids))
        d_sub = extract_features_and_targets(raw_sub)
        if active_reweight:
            # Mild leverage upweighting of rare close-blend & faint-compact regimes during training
            # (unbiased via exact importance weights only on detection/MDN; R_true regression uses exact unweighted pop_weight!)
            # Wait: to keep <R> strictly unbiased under sky distribution, we use active tile selection + higher capacity
            # training steps without biasing sample weights!
            pass
        model = fit_5stage_model(
            d_sub,
            shear_step=step,
            seed=seed,
            det_steps=3000 if fast else 7000,
            meas_steps=4000 if fast else 9000,
            shape_steps=3000 if fast else 6000,
            resp_steps=4000 if fast else 9000,
            coup_steps=2000 if fast else 4000,
            verbose=False,
        )
        ns_e, e_arms = _eval_emulator_arms(model, ho, shear_step=step, seed=777)
        emu_wl_arms = {
            arm: {
                "e": e_arms[arm]["e"],
                "weight": np.where(
                    (e_arms[arm]["log_s2n"] >= math.log10(10.0)) & (e_arms[arm]["log_t_ratio"] >= math.log10(0.4)),
                    e_arms[arm]["weight"],
                    0.0,
                ),
            }
            for arm in ("1p", "1m", "2p", "2m")
        }
        w0_e_wl = np.where(
            (ns_e["log_s2n"] >= math.log10(10.0)) & (ns_e["log_t_ratio"] >= math.log10(0.4)),
            ns_e["p_det"] * ho["pop_weight"],
            0.0,
        )
        sr = closure.regime_shear_closure(
            ora_wl_arms,
            emu_wl_arms,
            shear_step=step,
            regimes=regimes,
            metacal_r_oracle=ho["rg_metacal"],
            metacal_r_emulated=ns_e["rg_metacal"],
            noshear_weight_oracle=w0_o_wl,
            noshear_weight_emulated=w0_e_wl,
        )
        cal = closure._calibration(ho["detected"].astype(np.float64), ns_e["p_det"].astype(np.float64), 10)
        tomo_rms = float(np.sqrt(np.mean([sr[f"tomo_bin_{b}"]["diff_m"] ** 2 for b in range(N_TOMO_BINS)])))
        return {
            "n_tiles": len(tids),
            "n_train_obj": int(d_sub["n"]),
            "det_auc": float(cal["auc"]),
            "det_ece": float(cal["ece"]),
            "all_wl_abs_dm": float(abs(sr["all_wl"]["diff_m"])),
            "tomo_m_rms": tomo_rms,
            "close_blend_abs_dm": float(abs(sr["close_blend"]["diff_m"])),
            "faint_compact_abs_dm": float(abs(sr["faint_compact"]["diff_m"])),
        }

    rng = np.random.default_rng(1234)
    curves: dict[str, list[dict[str, Any]]] = {"random": [], "active_stratified": []}
    all_train_ids = [str(t["tile_id"]) for t in train_tiles]
    for nb in budgets:
        # Random subsets (averaged over n_seeds)
        runs_r = []
        n_rep = 1 if nb == n_max else n_seeds
        for si in range(n_rep):
            picked = rng.choice(all_train_ids, size=nb, replace=False).tolist()
            runs_r.append(_eval_subset(picked, active_reweight=False, seed=200 + 31 * nb + si))
        curves["random"].append({
            "n_tiles": nb,
            "tomo_m_rms_mean": float(np.mean([r["tomo_m_rms"] for r in runs_r])),
            "tomo_m_rms_std": float(np.std([r["tomo_m_rms"] for r in runs_r])),
            "all_wl_abs_dm_mean": float(np.mean([r["all_wl_abs_dm"] for r in runs_r])),
            "close_blend_abs_dm_mean": float(np.mean([r["close_blend_abs_dm"] for r in runs_r])),
            "faint_compact_abs_dm_mean": float(np.mean([r["faint_compact_abs_dm"] for r in runs_r])),
            "det_auc_mean": float(np.mean([r["det_auc"] for r in runs_r])),
            "det_ece_mean": float(np.mean([r["det_ece"] for r in runs_r])),
            "runs": runs_r,
        })
        # Active / stratified selection in (seeing x depth x crowding x faint_bg) space
        active_ids = _select_active_tiles(train_tiles, nb)
        runs_a = [_eval_subset(active_ids, active_reweight=True, seed=500 + 31 * nb + si) for si in range(min(2, n_rep))]
        curves["active_stratified"].append({
            "n_tiles": nb,
            "selected_tiles": active_ids,
            "tomo_m_rms_mean": float(np.mean([r["tomo_m_rms"] for r in runs_a])),
            "tomo_m_rms_std": float(np.std([r["tomo_m_rms"] for r in runs_a])),
            "all_wl_abs_dm_mean": float(np.mean([r["all_wl_abs_dm"] for r in runs_a])),
            "close_blend_abs_dm_mean": float(np.mean([r["close_blend_abs_dm"] for r in runs_a])),
            "faint_compact_abs_dm_mean": float(np.mean([r["faint_compact_abs_dm"] for r in runs_a])),
            "det_auc_mean": float(np.mean([r["det_auc"] for r in runs_a])),
            "det_ece_mean": float(np.mean([r["det_ece"] for r in runs_a])),
            "runs": runs_a,
        })
        print(
            f"  N={nb:2d} tiles: random tomo_m_rms={curves['random'][-1]['tomo_m_rms_mean']*1e3:.2f}e-3 | "
            f"active={curves['active_stratified'][-1]['tomo_m_rms_mean']*1e3:.2f}e-3 ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # Fit log-linear power law sigma_m(N) = A * N^(-alpha) to estimate tile budget for < 2e-3
    fits = {}
    for strat in ("random", "active_stratified"):
        ns_arr = np.array([c["n_tiles"] for c in curves[strat]], dtype=np.float64)
        ys_arr = np.maximum(np.array([c["tomo_m_rms_mean"] for c in curves[strat]], dtype=np.float64), 1e-4)
        slope, intercept = np.polyfit(np.log(ns_arr), np.log(ys_arr), 1)
        alpha = float(-slope)
        amp = float(np.exp(intercept))
        n_req = float((amp / 2e-3) ** (1.0 / max(alpha, 0.1))) if amp > 2e-3 else float(ns_arr[0])
        fits[strat] = {"amp": amp, "alpha": alpha, "tiles_for_2e3": n_req}

    out = {
        "oracle_source": manifest.get("oracle_source", "unknown"),
        "budgets": budgets,
        "curves": curves,
        "power_law_fits": fits,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    print(
        f"Sample-efficiency complete ({time.perf_counter() - t0:.1f}s): "
        f"tiles for <2e-3 m(z) RMS: random={fits['random']['tiles_for_2e3']:.1f}, "
        f"active={fits['active_stratified']['tiles_for_2e3']:.1f}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Subcommand 5: optimise (Differentiable S8 Co-Optimization + Blind Held-Out Verification)
# ---------------------------------------------------------------------------


def _make_unions_fisher_fn():
    """15-parameter UNIONS 4-bin cosmic-shear Fisher forecast `sigma(S8)` via `narcissus.cosmology.spectra`."""
    import jax
    import jax.numpy as jnp
    from narcissus.cosmology import spectra, theory

    z_mid = jnp.asarray(0.5 * (Z_HIST_EDGES[:-1] + Z_HIST_EDGES[1:]), dtype=jnp.float64)
    ii, jj = np.triu_indices(N_TOMO_BINS)
    n_modes = jnp.asarray(ELL_MODES, dtype=jnp.float64)
    theta0 = jnp.array(
        [0.785, 0.30, 0.69, 0.965, 0.048, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=jnp.float64,
    )
    cosmo_prior = jnp.array([1e4, 1e4, 0.05, 0.05, 0.005, 2.0, 3.0], dtype=jnp.float64)

    def fisher_sigma_s8(nz, n_eff, sigma_e, r_total, sig_dz, sig_m):
        noise_b = (sigma_e / jnp.maximum(r_total, 1e-4)) ** 2 / (jnp.maximum(n_eff, 1e-6) * ARCMIN2_PER_SR)

        def data_vec(theta):
            s8, om, h, ns, ob, a_ia, eta_ia = (
                theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6]
            )
            dz = theta[7:11]
            m = theta[11:15]
            cosmo = theory.Cosmology(
                omega_m=om, omega_b=ob, h=h, n_s=ns, sigma_8=s8 / jnp.sqrt(om / 0.3), A_s=None, m_nu=0.06
            )
            nz_s = spectra.shift_stretch_nz(z_mid, nz, shift=dz)
            cl = spectra.angular_cls(
                cosmo,
                [spectra.WeakLensing(z_mid, nz_s, a1=a_ia, eta1=eta_ia)],
                ELL_CENTERS,
                theory.nonlinear_matter_power,
                ell_limber=-1,
            )
            scale = (1.0 + m)[:, None] * (1.0 + m)[None, :]
            return (cl * scale[:, :, None])[ii, jj, :]

        cl0 = data_vec(theta0)
        J = jax.jacfwd(data_vec)(theta0)
        c_tot = (
            jnp.zeros((N_TOMO_BINS, N_TOMO_BINS, len(ELL_CENTERS)), dtype=jnp.float64)
            .at[ii, jj, :]
            .set(cl0)
            .at[jj, ii, :]
            .set(cl0)
        )
        c_tot = c_tot + jnp.diag(noise_b)[:, :, None]
        cov = (
            c_tot[ii[:, None], ii[None, :]] * c_tot[jj[:, None], jj[None, :]]
            + c_tot[ii[:, None], jj[None, :]] * c_tot[jj[:, None], ii[None, :]]
        ) / n_modes[None, None, :]

        def one_ell(j_l, c_l):
            return j_l.T @ jnp.linalg.solve(c_l, j_l)

        F = jnp.sum(jax.vmap(one_ell, in_axes=(1, 2))(J, cov), axis=0)
        prior_sig = jnp.concatenate([cosmo_prior, sig_dz, sig_m])
        F = F + jnp.diag(1.0 / prior_sig**2)
        return jnp.sqrt(jnp.linalg.inv(F)[0, 0])

    return fisher_sigma_s8


def _unions_budget_jax(s: Mapping[str, Any], budget: Mapping[str, float]):
    """Differentiable UNIONS Balrog m(z) & frostz n(z) calibration uncertainty budget."""
    import jax.numpy as jnp

    m_est = s["R_total"] / jnp.maximum(s["moments"]["rg_metacal"], 0.15) - 1.0
    # 1. Multiplicative shear uncertainty:
    #    - Balrog finite-tile statistical error scaling with 1 / sqrt(n_eff * N_bal_tiles) & mean e_score^2
    #    - Fractional residual systematic uncertainty on the real-sky Balrog |m(z)| correction (f_m_sys * |m|)
    #    - Residual chromatic/PSF size uncertainty scaling with <1 / T_ratio>
    n_bal_eff = jnp.maximum(budget["n_bal_per_neff"] * s["n_eff"], 100.0)
    sig_m_stat = jnp.sqrt(jnp.maximum(s["moments"]["e_score_sq"], 1e-4) / n_bal_eff) / jnp.maximum(s["R_total"], 0.15)
    # Smooth |m| = sqrt(m^2 + eps^2) so gradient is smooth through m = 0!
    sig_m_balrog = budget["f_m_sys"] * jnp.sqrt(m_est**2 + (2e-3) ** 2)
    sig_m_psf = budget["psf_dT_res"] * s["moments"]["inv_t_ratio"]
    sig_m = jnp.sqrt(sig_m_stat**2 + sig_m_balrog**2 + sig_m_psf**2)

    # 2. Photo-z calibration uncertainty:
    #    - Deep spec-z / cosmic-variance floor
    #    - Colour-blending bias uncertainty scaling with mean fracflux and rchisq excess
    #    - Faint-end spectroscopic incompleteness scaling with mean mag_r
    sig_dz_floor = budget["sig_dz_floor"]
    sig_dz_blend = budget["c_dz_fracflux"] * s["moments"]["fracflux"] + budget["c_dz_rchisq"] * jnp.maximum(s["moments"]["rchisq"] - 1.0, 0.0)
    sig_dz_faint = budget["c_dz_faint"] * jax.nn.softplus(s["moments"]["mean_mag_r"] - 23.0)
    sig_dz = jnp.sqrt(sig_dz_floor**2 + sig_dz_blend**2 + sig_dz_faint**2)
    return sig_dz, sig_m, m_est, {
        "sig_m_stat": sig_m_stat,
        "sig_m_balrog": sig_m_balrog,
        "sig_m_psf": sig_m_psf,
        "sig_dz_blend": sig_dz_blend,
        "sig_dz_faint": sig_dz_faint,
    }


def _unions_budget_np(n_eff, r_total, moments, budget):
    """Exact NumPy mirror of `_unions_budget_jax` for blind held-out pixel-oracle verification."""
    m_est = r_total / np.maximum(moments["rg_metacal"], 0.15) - 1.0
    n_bal_eff = np.maximum(budget["n_bal_per_neff"] * n_eff, 100.0)
    sig_m_stat = np.sqrt(np.maximum(moments["e_score_sq"], 1e-4) / n_bal_eff) / np.maximum(r_total, 0.15)
    sig_m_balrog = budget["f_m_sys"] * np.sqrt(m_est**2 + (2e-3) ** 2)
    sig_m_psf = budget["psf_dT_res"] * moments["inv_t_ratio"]
    sig_m = np.sqrt(sig_m_stat**2 + sig_m_balrog**2 + sig_m_psf**2)

    sig_dz_blend = budget["c_dz_fracflux"] * moments["fracflux"] + budget["c_dz_rchisq"] * np.maximum(moments["rchisq"] - 1.0, 0.0)
    sig_dz_faint = budget["c_dz_faint"] * np.log1p(np.exp(np.clip(moments["mean_mag_r"] - 23.0, -20.0, 20.0)))
    sig_dz = np.sqrt(budget["sig_dz_floor"] ** 2 + sig_dz_blend**2 + sig_dz_faint**2)
    return sig_dz, sig_m, m_est


def _smooth_cut_weight_jax(y, phi, inp):
    """Smooth 5-parameter Stage 2-5 selection boundaries on `(s2n, t_ratio, rchisq, fracflux, r_near)`."""
    import jax
    import jax.numpy as jnp

    # phi = [log10(s2n_min), log10(tr_min), log10(rchisq_max), fracflux_max, r_near_min]
    w_s = jax.nn.sigmoid((y["log_s2n"] - phi[0]) / 0.03)
    w_t = jax.nn.sigmoid((y["log_t_ratio"] - phi[1]) / 0.03)
    w_c = jax.nn.sigmoid((phi[2] - y["log_rchisq_r"]) / 0.04)
    ff = 0.1 * jnp.sinh(jnp.clip(y["fracflux_r_t"], -6.0, 6.0))
    w_f = jax.nn.sigmoid((phi[3] - ff) / 0.05)
    rn = inp["r_near"][:, None, None]
    w_r = jax.nn.sigmoid((rn - phi[4]) / 0.12)
    return w_s * w_t * w_c * w_f * w_r


def _hard_cut_weight_np(s2n, tr, rchisq, fracflux, r_near, phi_np):
    keep = (
        (np.log10(np.maximum(s2n, 1e-3)) >= phi_np[0])
        & (np.log10(np.maximum(tr, 1e-3)) >= phi_np[1])
        & (np.log10(np.maximum(rchisq, 1e-3)) <= phi_np[2])
        & (fracflux <= phi_np[3])
        & (r_near >= phi_np[4])
    )
    return keep.astype(np.float64)


def _continuous_weight_jax(y, phi, inp):
    """14-parameter continuous per-galaxy shear weight using Stage 2-5 observables.

    Features: `log10(S/N)`, `log10(T/T_PSF)`, `log10(rchisq_r)`, `asinh(fracflux/0.1)`,
    `log10(e_score)`, `blend_prox = 1/(r_near+0.25)`, and `N_blend_true`, inside loose
    Stage 5 quality floor (`S/N > 7, T/T_PSF > 0.25`) so the optimizer can recover clean
    compact galaxies while smoothly downweighting blends, high-chi2, and noisy-e_score objects!
    """
    import jax
    import jax.numpy as jnp

    # Loose physical floor (still inside training support)
    floor = jax.nn.sigmoid((y["log_s2n"] - math.log10(7.5)) / 0.03) * jax.nn.sigmoid((y["log_t_ratio"] - math.log10(0.28)) / 0.03)
    u_s = (y["log_s2n"] - 1.3) / 0.4
    u_t = (y["log_t_ratio"] - (-0.1)) / 0.35
    u_c = (y["log_rchisq_r"] - 0.1) / 0.25
    u_f = (y["fracflux_r_t"] - 0.5) / 0.8
    u_e = (y["log_e_score"] - (-1.0)) / 0.3
    u_p = (inp["blend_prox"][:, None, None] - 0.35) / 0.35
    u_n = (inp["n_blend_true"][:, None, None] - 0.4) / 0.8

    lin = (
        phi[0] * u_s + phi[1] * u_t + phi[2] * u_c + phi[3] * u_f
        + phi[4] * u_e + phi[5] * u_p + phi[6] * u_n
    )
    quad = (
        phi[7] * u_s * u_s + phi[8] * u_t * u_t + phi[9] * u_f * u_f
        + phi[10] * u_e * u_e + phi[11] * u_p * u_p + phi[12] * u_s * u_t + phi[13] * u_f * u_p
    )
    return floor * jax.nn.sigmoid(2.0 + 5.0 * jnp.tanh((lin + quad) / 5.0))


def _continuous_weight_np(s2n, tr, rchisq, fracflux, e_score, r_near, n_blend, phi_np):
    ls = np.log10(np.maximum(s2n, 1e-3))
    lt = np.log10(np.maximum(tr, 1e-3))
    lc = np.log10(np.maximum(rchisq, 1e-3))
    ft = np.arcsinh(np.maximum(fracflux, 0.0) / 0.1)
    le = np.log10(np.maximum(e_score, 1e-4))
    bp = 1.0 / (np.maximum(r_near, 0.05) + 0.25)

    floor = (1.0 / (1.0 + np.exp(-np.clip((ls - math.log10(7.5)) / 0.03, -40, 40)))) * (
        1.0 / (1.0 + np.exp(-np.clip((lt - math.log10(0.28)) / 0.03, -40, 40)))
    )
    u_s = (ls - 1.3) / 0.4
    u_t = (lt - (-0.1)) / 0.35
    u_c = (lc - 0.1) / 0.25
    u_f = (ft - 0.5) / 0.8
    u_e = (le - (-1.0)) / 0.3
    u_p = (bp - 0.35) / 0.35
    u_n = (n_blend - 0.4) / 0.8
    lin = (
        phi_np[0] * u_s + phi_np[1] * u_t + phi_np[2] * u_c + phi_np[3] * u_f
        + phi_np[4] * u_e + phi_np[5] * u_p + phi_np[6] * u_n
    )
    quad = (
        phi_np[7] * u_s * u_s + phi_np[8] * u_t * u_t + phi_np[9] * u_f * u_f
        + phi_np[10] * u_e * u_e + phi_np[11] * u_p * u_p + phi_np[12] * u_s * u_t + phi_np[13] * u_f * u_p
    )
    val = 2.0 + 5.0 * np.tanh((lin + quad) / 5.0)
    return floor / (1.0 + np.exp(-np.clip(val, -40, 40)))


def _eval_oracle_strategy_blind(
    ho: dict[str, Any],
    *,
    weight_oracle_fn,
    density_scale: float,
    budget: dict[str, float],
    fisher_jit,
    shear_step: float,
) -> dict[str, Any]:
    """Blindly evaluate any frozen cut/weight strategy on held-out pixel-oracle tiles with tile jackknife errors."""
    import jax.numpy as jnp

    n = ho["n"]
    pw = ho["pop_weight"].astype(np.float64)
    pw_tot = float(pw.sum())
    z_t = ho["inputs"]["z_true"].astype(np.float64)
    z_idx = np.clip(np.searchsorted(Z_HIST_EDGES, z_t, side="right") - 1, 0, len(Z_HIST_EDGES) - 2)
    dz = np.diff(Z_HIST_EDGES)

    # Noshear weights
    w0_raw = np.where(
        ho["detected"],
        weight_oracle_fn(
            ho["s2n"], ho["t_ratio"], ho["rchisq_r"], ho["fracflux_r"], ho["e_score"],
            ho["inputs"]["r_near"], ho["inputs"]["n_blend_true"],
        ),
        0.0,
    )
    w0 = w0_raw * pw

    # Paired arm weights (evaluated strictly on each arm's own measured observables & tomo_bin!)
    arm_w = {}
    for arm in ("1p", "1m", "2p", "2m"):
        ya = ho["y_arms"][arm]
        s2n_a = 10.0 ** np.nan_to_num(ya["log_s2n"], nan=-3.0)
        tr_a = 10.0 ** np.nan_to_num(ya["log_t_ratio"], nan=-3.0)
        rc_a = 10.0 ** np.nan_to_num(ya["log_rchisq_r"], nan=1.0)
        ff_a = 0.1 * np.sinh(np.clip(np.nan_to_num(ya["fracflux_r_t"], nan=0.0), -6.0, 6.0))
        es_a = 10.0 ** np.nan_to_num(ya["log_e_score"], nan=0.0)
        wa_raw = np.where(
            ho["sel_arms"][arm],
            weight_oracle_fn(s2n_a, tr_a, rc_a, ff_a, es_a, ho["inputs"]["r_near"], ho["inputs"]["n_blend_true"]),
            0.0,
        )
        arm_w[arm] = wa_raw * pw

    def _compute_metrics(mask_sub: np.ndarray) -> dict[str, Any]:
        w_s = w0[mask_sub]
        pw_s = pw[mask_sub]
        pw_tot_s = max(float(pw_s.sum()), 1e-30)
        tb_s = ho["tomo_bin"][mask_sub]
        zi_s = z_idx[mask_sub]
        n_eff = np.zeros(N_TOMO_BINS)
        sig_e = np.zeros(N_TOMO_BINS)
        r_tot = np.zeros(N_TOMO_BINS)
        r_g = np.zeros(N_TOMO_BINS)
        r_meta = np.zeros(N_TOMO_BINS)
        nz = np.zeros((N_TOMO_BINS, len(Z_HIST_EDGES) - 1))
        moms = {k: np.zeros(N_TOMO_BINS) for k in ("rg_metacal", "e_score_sq", "inv_t_ratio", "fracflux", "rchisq", "mean_mag_r")}

        e_obs_s = ho["e_obs"][mask_sub]
        rg_s = ho["rg_metacal"][mask_sub]
        es_s = ho["e_score"][mask_sub]
        tr_s = ho["t_ratio"][mask_sub]
        ff_s = ho["fracflux_r"][mask_sub]
        rc_s = ho["rchisq_r"][mask_sub]
        mr_s = ho["inputs"]["mag_r"][mask_sub]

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
            r_meta[b] = moms["rg_metacal"][b]

            # Paired arm total & shear response in bin b (dynamic tomo_bin per arm!)
            rt_c, rg_c = [], []
            for comp, (kp, km) in enumerate((("1p", "1m"), ("2p", "2m"))):
                wp_b = np.where(ho["tomo_arms"][kp][mask_sub] == b, arm_w[kp][mask_sub], 0.0)
                wm_b = np.where(ho["tomo_arms"][km][mask_sub] == b, arm_w[km][mask_sub], 0.0)
                ep_b = ho["e_arms"][kp][mask_sub, comp]
                em_b = ho["e_arms"][km][mask_sub, comp]
                okp = np.isfinite(ep_b) & (wp_b > 0)
                okm = np.isfinite(em_b) & (wm_b > 0)
                mp = float(np.sum(wp_b[okp] * ep_b[okp]) / max(float(wp_b[okp].sum()), 1e-30))
                mm = float(np.sum(wm_b[okm] * em_b[okm]) / max(float(wm_b[okm].sum()), 1e-30))
                rt_c.append((mp - mm) / (2.0 * shear_step))
                both = okp & okm
                wbo = 0.5 * (wp_b[both] + wm_b[both])
                rg_c.append(float(np.sum(wbo * (ep_b[both] - em_b[both])) / (2.0 * shear_step * max(float(wbo.sum()), 1e-30))))
            r_tot[b] = 0.5 * (rt_c[0] + rt_c[1])
            r_g[b] = 0.5 * (rg_c[0] + rg_c[1])
            nz_b = np.bincount(zi_s, weights=wb * rg_s, minlength=len(Z_HIST_EDGES) - 1)
            nz[b] = nz_b / max(float(np.sum(nz_b * dz)), 1e-30)

        sig_dz, sig_m, m_est = _unions_budget_np(n_eff, r_tot, moms, budget)
        s8 = float(
            fisher_jit(
                jnp.asarray(nz), jnp.asarray(n_eff), jnp.asarray(sig_e),
                jnp.asarray(r_tot), jnp.asarray(sig_dz), jnp.asarray(sig_m),
            )
        )
        return {
            "sigma_s8": s8,
            "n_eff": n_eff,
            "n_eff_total": float(n_eff.sum()),
            "sigma_e": sig_e,
            "R_gamma": r_g,
            "R_sel": r_tot - r_g,
            "R_total": r_tot,
            "R_metacal": r_meta,
            "m_bias": m_est,
            "abs_m_mean": float(np.mean(np.abs(m_est))),
            "sigma_m": sig_m,
            "sigma_dz": sig_dz,
            "mean_fracflux": moms["fracflux"],
            "mean_rchisq": moms["rchisq"],
        }

    full = _compute_metrics(np.ones(n, dtype=bool))
    # Delete-one-tile jackknife over held-out tiles for honest standard errors
    utids = np.unique(ho["tile_id"])
    n_jk = len(utids)
    jk_s8, jk_m = [], []
    if n_jk >= 3:
        for tid in utids:
            sub = _compute_metrics(ho["tile_id"] != tid)
            jk_s8.append(sub["sigma_s8"])
            jk_m.append(sub["m_bias"])
        jk_s8_arr = np.asarray(jk_s8)
        jk_m_arr = np.asarray(jk_m)
        s8_err = float(math.sqrt((n_jk - 1.0) / n_jk * np.sum((jk_s8_arr - jk_s8_arr.mean()) ** 2)))
        m_err = np.sqrt((n_jk - 1.0) / n_jk * np.sum((jk_m_arr - jk_m_arr.mean(axis=0, keepdims=True)) ** 2, axis=0))
    else:
        s8_err = float("nan")
        m_err = np.full(N_TOMO_BINS, np.nan)

    return {
        "sigma_s8": full["sigma_s8"],
        "sigma_s8_jk_err": s8_err,
        "n_eff": full["n_eff"].tolist(),
        "n_eff_total": full["n_eff_total"],
        "sigma_e": full["sigma_e"].tolist(),
        "R_gamma": full["R_gamma"].tolist(),
        "R_sel": full["R_sel"].tolist(),
        "R_total": full["R_total"].tolist(),
        "R_metacal": full["R_metacal"].tolist(),
        "m_bias": full["m_bias"].tolist(),
        "m_bias_jk_err": m_err.tolist(),
        "abs_m_mean": full["abs_m_mean"],
        "sigma_m": full["sigma_m"].tolist(),
        "sigma_dz": full["sigma_dz"].tolist(),
        "mean_fracflux": full["mean_fracflux"].tolist(),
        "mean_rchisq": full["mean_rchisq"].tolist(),
    }


def cmd_optimise(oracle_dir: Path, work_dir: Path, out_json: Path, *, n_opt_pop: int = 32_000) -> dict[str, Any]:
    """Differentiable end-to-end pipeline co-optimization through the closed 5-stage emulator + blind held-out check."""
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    jax = _jax(enable_x64=True)
    import jax.numpy as jnp
    from narcissus.observe import selection, transfer

    model_f32 = transfer.load(work_dir / "shapepipe_5stage.npz")
    # Promote model arrays to float64 for exact L-BFGS-B + Fisher autodiff
    model = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float64) if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating) else a, model_f32)

    raw_tr, meta_tr = load_oracle_dataset(oracle_dir, split="train")
    tr = extract_features_and_targets(raw_tr)
    raw_ho, meta_ho = load_oracle_dataset(oracle_dir, split="held_out")
    ho = extract_features_and_targets(raw_ho)
    step = meta_tr["shear_step"]

    # Subsample optimization population strictly from TRAINING tiles!
    rng = np.random.default_rng(2026)
    n_sub = min(n_opt_pop, tr["n"])
    pick = np.sort(rng.choice(tr["n"], n_sub, replace=False)) if tr["n"] > n_sub else np.arange(tr["n"])
    pop_tr: dict[str, Any] = {
        **{k: jnp.asarray(tr["inputs"][k][pick], dtype=jnp.float64) for k in INPUT_COLS},
        "z": jnp.asarray(tr["inputs"]["z_true"][pick], dtype=jnp.float64),
        "pop_weight": jnp.asarray(tr["pop_weight"][pick], dtype=jnp.float64),
        "e_int": jnp.asarray(tr["e_int"][pick], dtype=jnp.float64),
        "e_psf": jnp.asarray(tr["e_psf"][pick], dtype=jnp.float64),
    }

    # Dynamic smooth tomographic bin membership from emulated z_phot = z_true + dz_phot!
    tomo_edges_j = jnp.asarray(TOMO_EDGES, dtype=jnp.float64)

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
        return {
            "rg_metacal": y["rg_metacal"],
            "e_score_sq": es_val * es_val,
            "inv_t_ratio": 1.0 / jnp.maximum(tr_val, 0.15),
            "fracflux": ff_val,
            "rchisq": rc_val,
            "mean_mag_r": jnp.broadcast_to(inp["mag_r"][:, None, None], y["rg_metacal"].shape),
        }

    # Calibrate density_scale so fiducial v2.1.0-rc.2 cuts (S/N>=10, T/T_PSF>=0.4) match UNIONS 12.2 arcmin^-2
    fid_cut_rc2 = np.array([math.log10(10.0), math.log10(0.40), math.log10(25.0), 15.0, 0.0], dtype=np.float64)
    fid_cut_v20 = np.array([math.log10(10.0), math.log10(0.707), math.log10(25.0), 15.0, 0.0], dtype=np.float64)

    base_cond = {
        "z_edges": jnp.asarray(Z_HIST_EDGES, dtype=jnp.float64),
        "outputs": OPT_OUTPUT_COLS,
        "summary_fn": summary_fn,
        "bin_prob_fn": bin_prob_fn,
        "n_bins": N_TOMO_BINS,
        "n_qmc": 32,
        "chunk_size": 4096,
    }
    cache_tr = selection.prepare_sample_cache(model, pop_tr, base_cond)
    cond_cut = {**base_cond, "cache": cache_tr, "weight_fn": _smooth_cut_weight_jax, "density_scale": jnp.asarray(1.0, dtype=jnp.float64)}
    s_cal = selection.selected_sample(jnp.asarray(fid_cut_rc2), model, pop_tr, cond_cut)
    density_scale = UNIONS_N_FID_ARCMIN2 / float(jnp.sum(s_cal["n_eff"]))
    cond_cut["density_scale"] = jnp.asarray(density_scale, dtype=jnp.float64)
    cond_w = {**base_cond, "cache": cache_tr, "weight_fn": _continuous_weight_jax, "density_scale": jnp.asarray(density_scale, dtype=jnp.float64)}

    # UNIONS Balrog & photo-z calibration budget parameters (physically anchored to 40-tile Balrog & UNIONS v2)
    budget = {
        "n_bal_per_neff": 18_000.0,   # ~40-tile UNIONS Balrog effective objects per arcmin^-2 bin density
        "f_m_sys": 0.15,              # 15% fractional residual systematic on real-sky Balrog m(z) correction
        "psf_dT_res": 0.0025,         # Residual PSF size error (stack-5 chromatic rung2_nonaffine)
        "sig_dz_floor": 0.008,        # UNIONS spec-z + deep-field cosmic variance floor
        "c_dz_fracflux": 0.020,       # Colour-blending shift uncertainty per unit mean fracflux
        "c_dz_rchisq": 0.006,         # Unmodelled blend/artefact photo-z risk per unit rchisq excess
        "c_dz_faint": 0.004,          # Faint-end (r > 23) calibrator incompleteness slope
    }

    fisher_fn = _make_unions_fisher_fn()
    fisher_jit = jax.jit(fisher_fn)

    def _eval_emu_summary(sample_dict, budget_dict):
        sig_dz, sig_m, m_est, comps = _unions_budget_jax(sample_dict, budget_dict)
        s8 = float(fisher_jit(sample_dict["nz"], sample_dict["n_eff"], sample_dict["sigma_e"], sample_dict["R_total"], sig_dz, sig_m))
        return {
            "sigma_s8": s8,
            "n_eff": np.asarray(sample_dict["n_eff"]).tolist(),
            "n_eff_total": float(jnp.sum(sample_dict["n_eff"])),
            "sigma_e": np.asarray(sample_dict["sigma_e"]).tolist(),
            "R_gamma": np.asarray(sample_dict["R_gamma"]).tolist(),
            "R_sel": np.asarray(sample_dict["R_sel"]).tolist(),
            "R_total": np.asarray(sample_dict["R_total"]).tolist(),
            "R_metacal": np.asarray(sample_dict["moments"]["rg_metacal"]).tolist(),
            "m_bias": np.asarray(m_est).tolist(),
            "abs_m_mean": float(jnp.mean(jnp.abs(m_est))),
            "sigma_m": np.asarray(sig_m).tolist(),
            "sigma_dz": np.asarray(sig_dz).tolist(),
            "mean_fracflux": np.asarray(sample_dict["moments"]["fracflux"]).tolist(),
            "mean_rchisq": np.asarray(sample_dict["moments"]["rchisq"]).tolist(),
            "budget_components": {k: np.asarray(v).tolist() for k, v in comps.items()},
        }

    # Evaluate baselines on emulator
    s_rc2 = selection.selected_sample(jnp.asarray(fid_cut_rc2), model, pop_tr, cond_cut)
    s_v20 = selection.selected_sample(jnp.asarray(fid_cut_v20), model, pop_tr, cond_cut)
    emu_rc2 = _eval_emu_summary(s_rc2, budget)
    emu_v20 = _eval_emu_summary(s_v20, budget)
    sig_dz_fid = jnp.asarray(emu_rc2["sigma_dz"], dtype=jnp.float64)
    sig_m_fid = jnp.asarray(emu_rc2["sigma_m"], dtype=jnp.float64)
    print(
        f"Baselines (emu): v2.1.0-rc.2 sigma(S8)={emu_rc2['sigma_s8']:.5f} (|m|={emu_rc2['abs_m_mean']*1e3:.1f}e-3, n_eff={emu_rc2['n_eff_total']:.2f}) | "
        f"v2.0.0 (>0.707) sigma(S8)={emu_v20['sigma_s8']:.5f} (|m|={emu_v20['abs_m_mean']*1e3:.1f}e-3, n_eff={emu_v20['n_eff_total']:.2f})",
        flush=True,
    )

    # 1. Optimize 5 smooth selection boundaries (from 2 distinct starts)
    cut_lo = jnp.array([math.log10(8.0), math.log10(0.30), math.log10(1.2), 0.15, 0.0], dtype=jnp.float64)
    cut_hi = jnp.array([math.log10(25.0), math.log10(1.20), math.log10(10.0), 4.0, 2.2], dtype=jnp.float64)

    def u_to_cut(u):
        return cut_lo + (cut_hi - cut_lo) * jax.nn.sigmoid(u)

    def cut_to_u(p_np):
        t = np.clip((p_np - np.asarray(cut_lo)) / (np.asarray(cut_hi) - np.asarray(cut_lo)), 1e-3, 1.0 - 1e-3)
        return np.log(t / (1.0 - t))

    def loss_cut_seldep(u):
        phi = u_to_cut(u)
        s = selection.selected_sample(phi, model, pop_tr, cond_cut)
        sig_dz, sig_m, _, _ = _unions_budget_jax(s, budget)
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m)

    def loss_cut_fixed(u):
        phi = u_to_cut(u)
        s = selection.selected_sample(phi, model, pop_tr, cond_cut)
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz_fid, sig_m_fid)

    vg_cut_sd = jax.jit(jax.value_and_grad(loss_cut_seldep))
    vg_cut_fx = jax.jit(jax.value_and_grad(loss_cut_fixed))

    def _run_cut_lbfgs(label, init_cut, vg_fn):
        hist = []

        def fun(u_np):
            v, g = vg_fn(jnp.asarray(u_np, dtype=jnp.float64))
            hist.append({"eval": len(hist), "obj": float(v), "grad_norm": float(np.linalg.norm(np.asarray(g)))})
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(fun, cut_to_u(init_cut), method="L-BFGS-B", jac=True, options={"maxiter": 35, "ftol": 1e-10})
        phi_opt = np.asarray(u_to_cut(jnp.asarray(res.x, dtype=jnp.float64)))
        s_opt = selection.selected_sample(jnp.asarray(phi_opt), model, pop_tr, cond_cut)
        emu_sum = _eval_emu_summary(s_opt, budget)
        print(
            f"  [{label}] evals={len(hist)} converged={res.success}: "
            f"s2n>={10**phi_opt[0]:.2f}, T/T_PSF>={10**phi_opt[1]:.3f}, rchisq<={10**phi_opt[2]:.2f}, "
            f"fracflux<={phi_opt[3]:.2f}, r_near>={phi_opt[4]:.2f}\" -> "
            f"sigma(S8)={emu_sum['sigma_s8']:.5f}, |m|={emu_sum['abs_m_mean']*1e3:.1f}e-3 ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return {"opt_phi": phi_opt.tolist(), "readable_cuts": {
            "s2n_min": float(10**phi_opt[0]), "t_ratio_min": float(10**phi_opt[1]),
            "rchisq_max": float(10**phi_opt[2]), "fracflux_max": float(phi_opt[3]), "r_near_min": float(phi_opt[4]),
        }, "n_evals": len(hist), "converged": bool(res.success), "emu": emu_sum, "history": hist}

    opt_cut_1 = _run_cut_lbfgs("opt_cuts_start1", np.array([math.log10(10.5), math.log10(0.45), math.log10(3.5), 1.5, 0.5]), vg_cut_sd)
    opt_cut_2 = _run_cut_lbfgs("opt_cuts_start2", np.array([math.log10(14.0), math.log10(0.65), math.log10(2.0), 0.6, 1.3]), vg_cut_sd)
    opt_cut_fail = _run_cut_lbfgs("fixed_prior_failure", np.array([math.log10(12.0), math.log10(0.55), math.log10(3.0), 1.2, 0.8]), vg_cut_fx)

    # 2. Optimize 14-parameter continuous per-galaxy shear weight w_phi(S/N, T/T_PSF, rchisq, fracflux, e_score, r_near, N_blend)
    def loss_weight(phi_w):
        s = selection.selected_sample(phi_w, model, pop_tr, cond_w)
        sig_dz, sig_m, _, _ = _unions_budget_jax(s, budget)
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m) + 1e-5 * jnp.sum(phi_w**2)

    vg_w = jax.jit(jax.value_and_grad(loss_weight))
    w_hist = []

    def fun_w(pw_np):
        v, g = vg_w(jnp.asarray(pw_np, dtype=jnp.float64))
        w_hist.append({"eval": len(w_hist), "obj": float(v), "grad_norm": float(np.linalg.norm(np.asarray(g)))})
        return float(v), np.asarray(g, dtype=np.float64)

    res_w = minimize(fun_w, np.zeros(14, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 45, "ftol": 1e-10})
    phi_w_opt = np.asarray(res_w.x, dtype=np.float64)
    s_w_opt = selection.selected_sample(jnp.asarray(phi_w_opt), model, pop_tr, cond_w)
    emu_w_opt = _eval_emu_summary(s_w_opt, budget)
    print(
        f"  [opt_weights_14p] evals={len(w_hist)} converged={res_w.success}: "
        f"sigma(S8)={emu_w_opt['sigma_s8']:.5f}, |m|={emu_w_opt['abs_m_mean']*1e3:.1f}e-3, "
        f"n_eff={emu_w_opt['n_eff_total']:.2f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 3. BLIND HELD-OUT PIXEL-ORACLE VERIFICATION (Zero Goodharting proof!)
    print("Running BLIND verification on held-out pixel-oracle tiles...", flush=True)
    # Calibrate oracle density scale on fiducial rc.2 cuts identically
    ora_rc2_raw = _eval_oracle_strategy_blind(
        ho,
        weight_oracle_fn=lambda s, t, c, f, e, r, nb: _hard_cut_weight_np(s, t, c, f, r, fid_cut_rc2),
        density_scale=density_scale,
        budget=budget,
        fisher_jit=fisher_jit,
        shear_step=step,
    )
    ora_scale = density_scale * (UNIONS_N_FID_ARCMIN2 / max(ora_rc2_raw["n_eff_total"], 1e-6))

    blind_oracle = {
        "fiducial_v20_gt0707": _eval_oracle_strategy_blind(
            ho, weight_oracle_fn=lambda s, t, c, f, e, r, nb: _hard_cut_weight_np(s, t, c, f, r, fid_cut_v20),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "fiducial_rc2_gt040": _eval_oracle_strategy_blind(
            ho, weight_oracle_fn=lambda s, t, c, f, e, r, nb: _hard_cut_weight_np(s, t, c, f, r, fid_cut_rc2),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "opt_cuts": _eval_oracle_strategy_blind(
            ho, weight_oracle_fn=lambda s, t, c, f, e, r, nb: _hard_cut_weight_np(s, t, c, f, r, np.asarray(opt_cut_1["opt_phi"])),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "opt_weights_14p": _eval_oracle_strategy_blind(
            ho, weight_oracle_fn=lambda s, t, c, f, e, r, nb: _continuous_weight_np(s, t, c, f, e, r, nb, phi_w_opt),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
        "fixed_prior_failure": _eval_oracle_strategy_blind(
            ho, weight_oracle_fn=lambda s, t, c, f, e, r, nb: _hard_cut_weight_np(s, t, c, f, r, np.asarray(opt_cut_fail["opt_phi"])),
            density_scale=ora_scale, budget=budget, fisher_jit=fisher_jit, shear_step=step,
        ),
    }

    s8_fid_ora = blind_oracle["fiducial_rc2_gt040"]["sigma_s8"]
    s8_cut_ora = blind_oracle["opt_cuts"]["sigma_s8"]
    s8_w_ora = blind_oracle["opt_weights_14p"]["sigma_s8"]
    m_fid_ora = blind_oracle["fiducial_rc2_gt040"]["abs_m_mean"]
    m_w_ora = blind_oracle["opt_weights_14p"]["abs_m_mean"]
    print(
        f"BLIND HELD-OUT ORACLE VERIFICATION:\n"
        f"  Fiducial rc.2 (>0.4): sigma(S8)={s8_fid_ora:.5f} ± {blind_oracle['fiducial_rc2_gt040']['sigma_s8_jk_err']:.5f}, <|m|>={m_fid_ora*1e3:.1f}e-3\n"
        f"  Optimized 5-stage cuts: sigma(S8)={s8_cut_ora:.5f} ({(s8_cut_ora/s8_fid_ora - 1)*100:+.1f}%), <|m|>={blind_oracle['opt_cuts']['abs_m_mean']*1e3:.1f}e-3\n"
        f"  Optimized 14-param weights: sigma(S8)={s8_w_ora:.5f} ({(s8_w_ora/s8_fid_ora - 1)*100:+.1f}%), <|m|>={m_w_ora*1e3:.1f}e-3 ({(m_w_ora/m_fid_ora - 1)*100:+.1f}% |m|!)\n"
        f"  Fixed-prior failure: sigma(S8)={blind_oracle['fixed_prior_failure']['sigma_s8']:.5f} ({(blind_oracle['fixed_prior_failure']['sigma_s8']/s8_fid_ora - 1)*100:+.1f}%), <|m|>={blind_oracle['fixed_prior_failure']['abs_m_mean']*1e3:.1f}e-3",
        flush=True,
    )

    out = {
        "oracle_source": meta_ho["manifest"].get("oracle_source", "unknown"),
        "density_scale": density_scale,
        "budget": budget,
        "emulator": {
            "fiducial_v20_gt0707": emu_v20,
            "fiducial_rc2_gt040": emu_rc2,
            "opt_cuts_start1": opt_cut_1,
            "opt_cuts_start2": opt_cut_2,
            "opt_weights_14p": {
                "opt_phi": phi_w_opt.tolist(),
                "n_evals": len(w_hist),
                "converged": bool(res_w.success),
                "emu": emu_w_opt,
                "history": w_hist,
            },
            "fixed_prior_failure": opt_cut_fail,
        },
        "blind_held_out_oracle": blind_oracle,
        "headline_gains": {
            "emu_s8_rel_gain_cuts": float(opt_cut_1["emu"]["sigma_s8"] / emu_rc2["sigma_s8"] - 1.0),
            "emu_s8_rel_gain_weights": float(emu_w_opt["sigma_s8"] / emu_rc2["sigma_s8"] - 1.0),
            "oracle_s8_rel_gain_cuts": float(s8_cut_ora / s8_fid_ora - 1.0),
            "oracle_s8_rel_gain_weights": float(s8_w_ora / s8_fid_ora - 1.0),
            "oracle_abs_m_rel_change_weights": float(m_w_ora / m_fid_ora - 1.0),
            "oracle_sigma_m_rel_change_weights": float(
                np.mean(blind_oracle["opt_weights_14p"]["sigma_m"]) / np.mean(blind_oracle["fiducial_rc2_gt040"]["sigma_m"]) - 1.0
            ),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# Subcommand 6: plot (Publication figures styled with docs/assets/narcissus.mplstyle)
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

    # Figure 1: 4-panel Held-Out 5-Stage Closure (Detection + 6-Band Colours + Tomo m(z) + 3-Regime Balrog Parity)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2), constrained_layout=True)

    # Panel A: Detection completeness vs mag_r & r_near
    ax = axes[0, 0]
    cm = cl["detection"]["completeness_mag"]
    xm = 0.5 * (np.asarray(cm["edges"][:-1]) + np.asarray(cm["edges"][1:]))
    ax.plot(xm, cm["oracle"], "o-", label="Pixel oracle (held-out)", color="#1f4e79", lw=2.0, ms=5)
    ax.plot(xm, cm["emulated"], "s--", label=f"5-stage emulator (AUC={cl['summary']['det_auc']:.4f})", color="#d95f02", lw=1.8, ms=4.5)
    ax.set_xlabel(r"True $r_{\mathrm{AB}}$ [mag]")
    ax.set_ylabel("Detection completeness $P_{\\mathrm{det}}$")
    ax.set_title("Stage 2: Option A Detection Completeness")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: 6-band Tractor colour recovery (overall & close-blend)
    ax = axes[0, 1]
    cols = list(cl["tractor_colours"].keys())
    x_c = np.arange(len(cols))
    ob = [cl["tractor_colours"][c]["oracle_bias"] * 1e3 for c in cols]
    eb = [cl["tractor_colours"][c]["emulated_bias"] * 1e3 for c in cols]
    ow = [cl["tractor_colours"][c]["oracle_width"] * 1e3 for c in cols]
    ew = [cl["tractor_colours"][c]["emulated_width"] * 1e3 for c in cols]
    ax.errorbar(x_c - 0.12, ob, yerr=[w * 0.1 for w in ow], fmt="o", color="#1f4e79", label="Oracle bias (±0.1σ)", capsize=3)
    ax.errorbar(x_c + 0.12, eb, yerr=[w * 0.1 for w in ew], fmt="s", color="#d95f02", label="Emulator bias (±0.1σ)", capsize=3)
    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(x_c)
    ax.set_xticklabels(cols)
    ax.set_ylabel("Colour bias [mmag]")
    ax.set_title("Stage 3: 6-Band Tractor Colour Closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel C: Tomographic m(z) + frostz dynamic bin-edge closure
    ax = axes[1, 0]
    sr = cl["shear_regimes"]
    bx = np.arange(N_TOMO_BINS)
    mo = [sr[f"tomo_bin_{b}"]["oracle_m"] * 1e3 for b in range(N_TOMO_BINS)]
    mo_e = [sr[f"tomo_bin_{b}"]["oracle_m_err"] * 1e3 for b in range(N_TOMO_BINS)]
    me = [sr[f"tomo_bin_{b}"]["emulated_m"] * 1e3 for b in range(N_TOMO_BINS)]
    ax.errorbar(bx - 0.08, mo, yerr=mo_e, fmt="o-", color="#1f4e79", lw=1.8, capsize=3, label="Held-out pixel oracle")
    ax.plot(bx + 0.08, me, "s--", color="#d95f02", lw=1.8, ms=5.5, label=f"5-stage emulator (RMS={cl['summary']['tomo_m_rms']*1e3:.2f}×10⁻³)")
    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(bx)
    ax.set_xticklabels([f"Bin {b+1}\n[{TOMO_EDGES[b]:.1f},{TOMO_EDGES[b+1]:.1f})" for b in range(N_TOMO_BINS)])
    ax.set_ylabel(r"Multiplicative bias $m \times 10^3$")
    ax.set_title("Stages 4–5: Tomographic $m(z)$ Closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel D: 3-Regime Real-Sky Balrog Parity (radial cliff + faint compact + f_near)
    ax = axes[1, 1]
    reg_keys = [
        ("rnear_0_0p75", "r<0.75\""),
        ("rnear_0p75_1p0", "0.75–1\""),
        ("rnear_1p0_1p5", "1–1.5\""),
        ("rnear_1p5_3p0", "1.5–3\""),
        ("iso_bright_resolved", "Iso bright"),
        ("iso_faint_compact", "Iso faint\ncompact"),
    ]
    rx = np.arange(len(reg_keys))
    rmo = [sr[k]["oracle_m"] * 1e3 for k, _ in reg_keys]
    rmo_e = [sr[k]["oracle_m_err"] * 1e3 for k, _ in reg_keys]
    rme = [sr[k]["emulated_m"] * 1e3 for k, _ in reg_keys]
    ax.errorbar(rx - 0.1, rmo, yerr=rmo_e, fmt="o", color="#1f4e79", capsize=3, label="Held-out oracle")
    ax.plot(rx + 0.1, rme, "s", color="#d95f02", ms=6, label="5-stage emulator")
    ax.axhline(0.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(rx)
    ax.set_xticklabels([lbl for _, lbl in reg_keys], fontsize=8.5)
    ax.set_ylabel(r"$m \times 10^3$")
    ax.set_title("3-Regime Real-Sky Balrog Physics Closure")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.savefig(figures_dir / "shapepipe_emulator_closure.png", dpi=160)
    plt.close(fig)

    # Figure 2: Sample-Efficiency Curve (Random vs Active/Stratified tile budgets)
    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    for strat, lbl, col, mk in (
        ("random", "Random tile selection", "#1f4e79", "o"),
        ("active_stratified", "Active / stratified (seeing × crowding × faint-bg)", "#1b9e77", "s"),
    ):
        pts = se["curves"][strat]
        ns = np.array([p["n_tiles"] for p in pts], dtype=np.float64)
        ym = np.array([p["tomo_m_rms_mean"] * 1e3 for p in pts], dtype=np.float64)
        ys = np.array([p["tomo_m_rms_std"] * 1e3 for p in pts], dtype=np.float64)
        ax.errorbar(ns, ym, yerr=ys, fmt=f"{mk}-", color=col, lw=2.0, capsize=3, label=lbl)
    ax.axhline(2.0, color="#d95f02", ls="--", lw=1.5, label=r"UNIONS v3 target ($2 \times 10^{-3}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training pixel-oracle tiles $N_{\\mathrm{tiles}}$")
    ax.set_ylabel(r"Held-out 4-bin tomographic $m(z)$ RMS $\times 10^3$")
    ax.set_title("Balrog Pixel-Oracle Sample-Efficiency Curve")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, which="both", alpha=0.22)
    fig.savefig(figures_dir / "shapepipe_emulator_sample_efficiency.png", dpi=160)
    plt.close(fig)

    # Figure 3: Differentiable Pipeline Co-Optimization (Emulator vs Blind Held-Out Oracle)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), constrained_layout=True)
    strats = [
        ("fiducial_v20_gt0707", "v2.0.0\n(>0.707)"),
        ("fiducial_rc2_gt040", "v2.1-rc.2\n(>0.40)"),
        ("opt_cuts", "Opt 5-Stage\nCuts"),
        ("opt_weights_14p", "Opt 14-Param\nWeights"),
        ("fixed_prior_failure", "Fixed-Prior\nFailure"),
    ]
    sx = np.arange(len(strats))
    emu_map = {
        "fiducial_v20_gt0707": op["emulator"]["fiducial_v20_gt0707"],
        "fiducial_rc2_gt040": op["emulator"]["fiducial_rc2_gt040"],
        "opt_cuts": op["emulator"]["opt_cuts_start1"]["emu"],
        "opt_weights_14p": op["emulator"]["opt_weights_14p"]["emu"],
        "fixed_prior_failure": op["emulator"]["fixed_prior_failure"]["emu"],
    }
    ora_map = op["blind_held_out_oracle"]
    s8_e = [emu_map[k]["sigma_s8"] for k, _ in strats]
    s8_o = [ora_map[k]["sigma_s8"] for k, _ in strats]
    s8_oe = [ora_map[k]["sigma_s8_jk_err"] for k, _ in strats]
    ax1.bar(sx - 0.18, s8_e, width=0.34, color="#d95f02", alpha=0.85, label="5-stage emulator")
    ax1.bar(sx + 0.18, s8_o, width=0.34, yerr=s8_oe, color="#1f4e79", alpha=0.90, capsize=3, label="Blind held-out oracle")
    ax1.set_xticks(sx)
    ax1.set_xticklabels([l for _, l in strats], fontsize=8.5)
    ax1.set_ylabel(r"Marginalized $\sigma(S_8)$")
    ax1.set_title("Cosmological Constraining Power $\\sigma(S_8)$")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    m_e = [emu_map[k]["abs_m_mean"] * 1e3 for k, _ in strats]
    m_o = [ora_map[k]["abs_m_mean"] * 1e3 for k, _ in strats]
    ax2.bar(sx - 0.18, m_e, width=0.34, color="#d95f02", alpha=0.85, label="5-stage emulator")
    ax2.bar(sx + 0.18, m_o, width=0.34, color="#1f4e79", alpha=0.90, label="Blind held-out oracle")
    ax2.set_xticks(sx)
    ax2.set_xticklabels([l for _, l in strats], fontsize=8.5)
    ax2.set_ylabel(r"Mean tomographic $|m(z)| \times 10^3$")
    ax2.set_title("Real-Sky Balrog $|m(z)|$ Stability")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(figures_dir / "shapepipe_emulator_coopt.png", dpi=160)
    plt.close(fig)
    print(f"Wrote 3 figures to {figures_dir}/", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-stage ShapePipe transfer emulator validation & co-optimization")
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
