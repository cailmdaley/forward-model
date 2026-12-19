#!/usr/bin/env python3
"""River 1 Wave 12 — Stage 2: End-to-End 20-Tile Real-Sky Balrog `genshear` Stress Test
with Empirical Real-Sky Astrometric, DCR, and Color-Knot Centroid Offsets.

Injects the Stage 1 real-sky measured astrometric scatter, per-tile coherent WCS
offsets, coherent N-S differential chromatic refraction (DCR) vs `(g-r)*tan(z)`,
and per-bin `S1-S4` intrinsic galaxy color-knot centroid offsets (raw vs per-tile
star-affine aligned, and with vs without linear DCR correction) into the identical
20-tile real-sky noise-replaced uberseg Balrog `genshear` (`gs_0.4_smooth`) 90-deg
CRN + `+-e_PSF` + `+-g` suite as Wave 10/11 (8,000 pairs = 16,000 galaxies/arm,
strictly Euclid DR1-only morphology).

Explicitly measures:
  - multiplicative bias `m` and `Delta m` vs true center,
  - additive shear `c_1, c_2` and `Delta c_1` (testing whether coherent N-S DCR
    induces a quadratic `e_1 < 0` additive bias!),
  - PSF leakage `alpha_PSF` (`alpha_same + alpha_sel`) and propagated star-only
    MegaCam coadd `dxi_+/xi_+` (`theta >= 3'`) vs UNIONS's `0.30%` budget,
  - `FoM` retention relative to Wave 11's true-center, `2<->3` pure-`r` fallback,
    and `mcal_0.707`.

HARD BLINDING WALL: Strictly injected mock galaxies on real UNIONS empty-sky
stamps + real PSF star statistics ONLY. ZERO real UNIONS galaxy shear (`e1, e2`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import time

from astropy.io import fits
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import numpy as np
from scipy import ndimage

from narcissus.images.psf.astrometric_dcr_decoupling import (
    MAUNAKEA_LAT_DEG,
    EmpiricalOffsetModel,
    compute_paired_contrast,
    compute_xi_plus_budget_frac,
    meridian_tan_z,
    sample_empirical_centroid_offsets_px,
    score_paired_genshear,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
W6_REAL_COADD_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w6_epoch_template_and_real_coadd.json")
W10_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w10_genshear_psf_leakage_summary.json")
W11_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w11_practical_decoupled_centroiding_summary.json")
STAGE1_CENSUS_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w12_real_sky_astrom_dcr_census.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w12_empirical_offset_balrog_summary.json")

STAMP_SIZE = 65
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577

BINS = ("S1", "S2", "S3", "S4")
SEED = 2026121610  # Exact Wave 10/11 CRN seed
PAIRS_PER_BIN_TILE = 100  # 20 tiles x 100 pairs/bin = 2,000 pairs/bin = 8,000 pairs = 16,000 gals/arm
G_TRUE = 0.02


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def moffat_fwhm_from_T(T: float, beta: float = PSF_BETA) -> float:
    """Convert quadrupole trace T = <x^2 + y^2> (arcsec^2) to Moffat FWHM (arcsec)."""
    # For Moffat(beta): T = 2 * alpha^2 / (beta - 2) for beta > 2, FWHM = 2 * alpha * sqrt(2^(1/beta) - 1)
    if beta <= 2.0:
        return float(2.35482 * np.sqrt(max(T, 1e-6) / 2.0))
    alpha = np.sqrt(max(T, 1e-6) * (beta - 2.0) / 2.0)
    return float(2.0 * alpha * np.sqrt(2.0 ** (1.0 / beta) - 1.0))


def build_uberseg_mask(
    image: np.ndarray,
    sigma_sky: float,
    base_mask: np.ndarray,
    center: tuple[float, float],
    detect_sigma: float = 3.5,
) -> np.ndarray:
    """Zero-oracle post-injection uberseg neighbor mask (identical to Wave 8–11)."""
    smooth = ndimage.gaussian_filter(image.astype(np.float64), sigma=1.2)
    det = (smooth > detect_sigma * sigma_sky / 2.5) & (~base_mask)
    labels, n_seg = ndimage.label(det)
    if n_seg <= 1:
        return base_mask.copy()
    cy, cx = int(round(center[0])), int(round(center[1]))
    ny, nx = image.shape
    cy = max(0, min(ny - 1, cy))
    cx = max(0, min(nx - 1, cx))
    cen_patch = labels[max(0, cy - 2) : min(ny, cy + 3), max(0, cx - 2) : min(nx, cx + 3)]
    nz = cen_patch[cen_patch > 0]
    if nz.size == 0:
        return base_mask.copy()
    # Pick label closest to center
    vals, cnts = np.unique(nz, return_counts=True)
    target_lbl = int(vals[np.argmax(cnts)])
    nbr_mask = (labels > 0) & (labels != target_lbl)
    if not np.any(nbr_mask):
        return base_mask.copy()
    # Voronoi/uberseg partition between target segment and neighbor segments
    d_tgt = ndimage.distance_transform_edt(labels != target_lbl)
    d_nbr = ndimage.distance_transform_edt(~nbr_mask)
    return base_mask | (d_nbr < d_tgt)


def measure_windowed_centroid(
    image: np.ndarray,
    sigma_sky: float,
    init_center: tuple[float, float],
    sigma_win_px: float = 2.5,
    n_iter: int = 8,
) -> tuple[float, float]:
    """Iterative Gaussian-windowed centroid (identical to Wave 10/11 round mode)."""
    ny, nx = image.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    cy, cx = float(init_center[0]), float(init_center[1])
    inv2s2 = 0.5 / (sigma_win_px * sigma_win_px)
    im = image.astype(np.float64)
    for _ in range(n_iter):
        w = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) * inv2s2)
        denom = float(np.sum(w * im))
        if denom <= 3.0 * sigma_sky:
            return float(init_center[0]), float(init_center[1])
        cy_new = float(np.sum(w * im * yy) / denom)
        cx_new = float(np.sum(w * im * xx) / denom)
        if np.hypot(cy_new - init_center[0], cx_new - init_center[1]) > 5.0:
            return float(init_center[0]), float(init_center[1])
        if np.hypot(cy_new - cy, cx_new - cx) < 1e-4:
            cy, cx = cy_new, cx_new
            break
        cy, cx = cy_new, cx_new
    return cy, cx


def select_diverse_unions_tiles(n_tiles: int = 20, min_yyy: int = 292) -> list[dict[str, object]]:
    """Select identical 20 real UNIONS CFIS tiles as Wave 10/11."""
    candidates = []
    for tf in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        parts = tf.name.split(".")
        if len(parts) < 5:
            continue
        try:
            yyy = int(parts[2])
        except ValueError:
            continue
        if yyy < min_yyy:
            continue
        try:
            hdr = fits.getheader(tf)
            iq = float(hdr.get("IQFINAL", np.nan))
            ra = float(hdr["CRVAL1"])
            dec = float(hdr["CRVAL2"])
            gain = float(hdr.get("GAIN", 60.0))
            sat = float(hdr.get("SATURATE", 9000.0))
            cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
            cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
            px_scale = float(np.sqrt(cd11 * cd22) * 3600.0)
            n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (np.isfinite(iq) and 0.45 <= iq <= 1.05 and n1 >= 9000 and n2 >= 9000):
            continue
        candidates.append({
            "tile_id": f"{parts[1]}.{parts[2]}",
            "path": str(tf),
            "ra": ra,
            "dec": dec,
            "iqfinal": iq,
            "gain": gain,
            "saturate": sat,
            "pixel_scale": px_scale,
            "naxis1": n1,
            "naxis2": n2,
        })
    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    if len(candidates) <= n_tiles:
        selected = candidates
    else:
        idx = np.linspace(0, len(candidates) - 1, n_tiles, dtype=int)
        selected = [candidates[i] for i in idx]

    for info in selected:
        with fits.open(info["path"], memmap=True) as hdul:
            sub = np.asarray(hdul[0].data[3500:6500:3, 3500:6500:3], dtype=np.float64)
        ok = np.isfinite(sub) & (sub != 0.0) & (sub < info["saturate"])
        med = float(np.median(sub[ok]))
        mad = float(1.4826 * np.median(np.abs(sub[ok] - med)))
        info["sky_med_adu"] = med
        info["sigma_sky_adu"] = max(mad, 0.5)
    return selected


def extract_real_sky_stamps_for_tile(
    tile_info: dict[str, object], n_pairs: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extract real UNIONS empty-sky background stamps from a CFIS tile."""
    rng = np.random.default_rng(seed)
    n1, n2 = int(tile_info["naxis1"]), int(tile_info["naxis2"])
    med = float(tile_info["sky_med_adu"])
    sig = float(tile_info["sigma_sky_adu"])
    sat = float(tile_info["saturate"])
    half = STAMP_SIZE // 2
    margin = 400
    stamps = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    masks = np.zeros((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    with fits.open(tile_info["path"], memmap=True) as hdul:
        img = hdul[0].data
        got = 0
        tries = 0
        while got < n_pairs and tries < n_pairs * 40:
            tries += 1
            cy = int(rng.integers(margin, n2 - margin))
            cx = int(rng.integers(margin, n1 - margin))
            cut = np.asarray(img[cy - half : cy + half + 1, cx - half : cx + half + 1], dtype=np.float32)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            bad = (~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)
            if np.mean(bad) > 0.05:
                continue
            # Reject bright stars right at injection center
            cen = cut[half - 4 : half + 5, half - 4 : half + 5] - med
            if np.max(cen) > 6.0 * sig:
                continue
            stamps[got] = np.where(bad, 0.0, cut - med)
            masks[got] = bad
            got += 1
    if got < n_pairs:
        raise RuntimeError(f"Only extracted {got}/{n_pairs} real sky stamps from {tile_info['tile_id']}")
    return stamps, masks


def sample_dr1_galaxies(
    burst9: dict[str, np.ndarray],
    bin_name: str,
    n_pairs: int,
    sigma_sky: float,
    iqfinal: float,
    px_scale: float,
    gr_mean: float,
    gr_std: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Sample Euclid DR1-only morphology + empirical (g-r) colors for 90-deg CRN pairs."""
    hlr_p = np.asarray(burst9[f"dr1_{bin_name}_hlr"], dtype=np.float64)
    n_p = np.asarray(burst9[f"dr1_{bin_name}_n"], dtype=np.float64)
    e_p = np.asarray(burst9[f"dr1_{bin_name}_e"], dtype=np.float64)
    snr_p = np.asarray(burst9[f"dr1_{bin_name}_snr"], dtype=np.float64)
    ok = (
        np.isfinite(hlr_p) & (hlr_p >= 0.08) & (hlr_p <= 1.80)
        & np.isfinite(n_p) & np.isfinite(e_p)
        & np.isfinite(snr_p) & (snr_p >= 6.5) & (snr_p <= 350.0)
    )
    valid_idx = np.flatnonzero(ok)
    idx = valid_idx[rng.integers(0, len(valid_idx), size=n_pairs)]
    hlr = np.clip(hlr_p[idx], 0.10, 1.50)
    n_ser = np.clip(n_p[idx], 0.50, 4.00)
    e_mag = np.clip(e_p[idx], 0.0, 0.70)
    snr_d = snr_p[idx]

    u_row = rng.random(size=(n_pairs, 3))
    phi = u_row[:, 0] * np.pi
    dx = u_row[:, 1] - 0.5
    dy = u_row[:, 2] - 0.5
    e1_a = e_mag * np.cos(2.0 * phi)
    e2_a = e_mag * np.sin(2.0 * phi)
    gr_col = np.clip(rng.normal(gr_mean, gr_std, size=n_pairs), -0.3, 2.2)

    sig_gal = hlr / 1.18
    sig_psf = float(iqfinal) / 2.35482
    n_eff_pix = 4.0 * np.pi * (sig_gal**2 + sig_psf**2) / (float(px_scale) ** 2)
    flux = snr_d * float(sigma_sky) * np.sqrt(n_eff_pix)

    return {
        "flux": np.concatenate([flux, flux]),
        "hlr": np.concatenate([hlr, hlr]),
        "n_ser": np.concatenate([n_ser, n_ser]),
        "e1": np.concatenate([e1_a, -e1_a]),
        "e2": np.concatenate([e2_a, -e2_a]),
        "dx": np.concatenate([dx, dx]),
        "dy": np.concatenate([dy, dy]),
        "gr": np.concatenate([gr_col, gr_col]),
    }


def build_empirical_arm_models(census: dict[str, object]) -> dict[str, dict[str, EmpiricalOffsetModel]]:
    """Build per-bin (`S1-S4`) empirical offset models directly from Stage 1 real-sky census."""
    vis = census["unions_r_vs_euclid_dr1_vis"]
    leg = census["unions_r_vs_legacy_dr9n_wide_dec32_80"]
    dcr_tbl = census["physical_dcr_band_scaling"]

    vis_tile = vis["per_tile_star_offsets"]
    vis_star_floor = vis["stars_bright_affine_floor"]["mad_1d"]
    vis_dcr_slope = float(vis["dcr_stars_gr_affine"]["slope_y"])
    star_gr_ref = float(vis["dcr_stars_gr_affine"]["color_ref"])

    leg_tile = leg.get("per_tile_galaxy_offsets_fallback", {"tile_mu_x_rms": 0.015, "tile_mu_y_rms": 0.015})
    leg_dcr_slope = float(leg["dcr_galaxies_gr_affine"]["slope_y"])

    g_dcr_slope = float(dcr_tbl["g"]["diff_dcr_slope_vs_r_arcsec_per_mag_tanz"])
    u_dcr_slope = float(dcr_tbl["u"]["diff_dcr_slope_vs_r_arcsec_per_mag_tanz"])

    models_by_arm: dict[str, dict[str, EmpiricalOffsetModel]] = {
        "vis_emp_raw": {},
        "vis_emp_affine": {},
        "vis_emp_affine_dcr": {},
        "ground_grz_emp_raw": {},
        "ground_grz_emp_affine": {},
        "ground_g_dcr_uncorr": {},
        "ground_u_dcr_extreme": {},
        "coherent_dcr_0p05_stress": {},
    }

    for b in BINS:
        vb = vis["galaxies_by_bin"][b]
        lb = leg["galaxies_by_bin"][b]
        # Per-bin intrinsic color-knot scatter (all matched galaxies incl. real blends, or isolated)
        ck_all = float(vb["color_knot_excess_all"]["sigma_color_knot_1d"])
        ck_vis_rand = float(np.sqrt(vis_star_floor**2 + ck_all**2))

        # Ground g/r/z random scatter (subtracting tile offset in quadrature from Legacy raw MAD)
        leg_mad = float(lb["raw"]["mad_1d"])
        leg_t_rms = float(np.sqrt(0.5 * (leg_tile["tile_mu_x_rms"] ** 2 + leg_tile["tile_mu_y_rms"] ** 2)))
        # Subtract approximate MegaCam r photon noise already modeled by ext_snr_ratio=1.5
        leg_rand_aff = float(np.sqrt(max(leg_mad**2 - leg_t_rms**2 - 0.025**2, 0.015**2)))

        models_by_arm["vis_emp_raw"][b] = EmpiricalOffsetModel(
            name="vis_emp_raw",
            tile_mu_sigma_x=float(vis_tile["tile_mu_x_rms"]),
            tile_mu_sigma_y=float(vis_tile["tile_mu_y_rms"]),
            global_mu_x=float(vis["stars_raw"]["med_x"]),
            global_mu_y=float(vis["stars_raw"]["med_y"]),
            sigma_rand_x=ck_vis_rand,
            sigma_rand_y=ck_vis_rand,
            dcr_slope_y=vis_dcr_slope,
            color_ref=star_gr_ref,
            ext_snr_ratio=5.0,
        )
        models_by_arm["vis_emp_affine"][b] = EmpiricalOffsetModel(
            name="vis_emp_affine",
            tile_mu_sigma_x=0.0,
            tile_mu_sigma_y=0.0,
            global_mu_x=0.0,
            global_mu_y=0.0,
            sigma_rand_x=ck_vis_rand,
            sigma_rand_y=ck_vis_rand,
            dcr_slope_y=vis_dcr_slope,
            color_ref=star_gr_ref,
            ext_snr_ratio=5.0,
        )
        models_by_arm["vis_emp_affine_dcr"][b] = EmpiricalOffsetModel(
            name="vis_emp_affine_dcr",
            tile_mu_sigma_x=0.0,
            tile_mu_sigma_y=0.0,
            global_mu_x=0.0,
            global_mu_y=0.0,
            sigma_rand_x=ck_vis_rand,
            sigma_rand_y=ck_vis_rand,
            dcr_slope_y=0.0,
            color_ref=star_gr_ref,
            ext_snr_ratio=5.0,
        )
        models_by_arm["ground_grz_emp_raw"][b] = EmpiricalOffsetModel(
            name="ground_grz_emp_raw",
            tile_mu_sigma_x=float(leg_tile["tile_mu_x_rms"]),
            tile_mu_sigma_y=float(leg_tile["tile_mu_y_rms"]),
            global_mu_x=float(lb["raw"]["med_x"]),
            global_mu_y=float(lb["raw"]["med_y"]),
            sigma_rand_x=leg_rand_aff,
            sigma_rand_y=leg_rand_aff,
            dcr_slope_y=leg_dcr_slope,
            color_ref=star_gr_ref,
            ext_snr_ratio=1.5,
        )
        models_by_arm["ground_grz_emp_affine"][b] = EmpiricalOffsetModel(
            name="ground_grz_emp_affine",
            tile_mu_sigma_x=0.0,
            tile_mu_sigma_y=0.0,
            global_mu_x=0.0,
            global_mu_y=0.0,
            sigma_rand_x=leg_rand_aff,
            sigma_rand_y=leg_rand_aff,
            dcr_slope_y=leg_dcr_slope,
            color_ref=star_gr_ref,
            ext_snr_ratio=1.5,
        )
        models_by_arm["ground_g_dcr_uncorr"][b] = EmpiricalOffsetModel(
            name="ground_g_dcr_uncorr",
            tile_mu_sigma_x=0.0,
            tile_mu_sigma_y=0.0,
            global_mu_x=0.0,
            global_mu_y=0.0,
            sigma_rand_x=ck_vis_rand,
            sigma_rand_y=ck_vis_rand,
            dcr_slope_y=g_dcr_slope,
            color_ref=star_gr_ref,
            ext_snr_ratio=1.5,
        )
        models_by_arm["ground_u_dcr_extreme"][b] = EmpiricalOffsetModel(
            name="ground_u_dcr_extreme",
            tile_mu_sigma_x=0.0,
            tile_mu_sigma_y=0.0,
            global_mu_x=0.0,
            global_mu_y=0.0,
            sigma_rand_x=ck_vis_rand,
            sigma_rand_y=ck_vis_rand,
            dcr_slope_y=u_dcr_slope,
            color_ref=star_gr_ref,
            ext_snr_ratio=1.0,
        )
        models_by_arm["coherent_dcr_0p05_stress"][b] = EmpiricalOffsetModel(
            name="coherent_dcr_0p05_stress",
            tile_mu_sigma_x=0.0,
            tile_mu_sigma_y=0.0,
            global_mu_x=0.0,
            global_mu_y=0.0,
            sigma_rand_x=0.0,
            sigma_rand_y=0.0,
            dcr_slope_y=0.0,
            color_ref=star_gr_ref,
            fixed_dcr_y=0.05,
            ext_snr_ratio=5.0,
        )
    return models_by_arm


def run_gs_0p4_smooth(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run `genshear` Moments `gs_0.4_smooth` on a stamp batch."""
    n_obj = len(imgs)
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([cen_y, cen_x])
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=mks.astype(bool),
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigma_sky.astype(np.float64),
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=obj_seeds.astype(np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(12.5, 500.0), size=(0.40, 9.0), delta=0.25),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    return {
        "e1": np.asarray(est.e[:, 0], dtype=np.float64),
        "e2": np.asarray(est.e[:, 1], dtype=np.float64),
        "w": np.asarray(est.w, dtype=np.float64),
        "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
        "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
        "flags": np.asarray(est.flags, dtype=np.int32),
    }


def _render_chunk(args: tuple) -> tuple[int, dict[str, object]]:
    (
        s0, flux, hlr, n_ser, e1, e2, dx_sub, dy_sub, gr, tan_z, bin_id, tile_id,
        T_t, e1_t, e2_t, T_m, e1_m, e2_m,
        sky_stamps, sky_masks, sigma_sky, gain, px_scale, seeds,
        arm_models, tile_mu_draws,
    ) = args
    n_c = len(flux)
    half = (STAMP_SIZE - 1) / 2.0
    arms = ("ep", "em", "gp", "gm")
    imgs = {a: np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mks = {a: np.zeros((n_c, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    psfs = {a: np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}

    arm_names = ("baseline_true_cen", "baseline_coupled_round") + tuple(arm_models.keys())
    cen_y = {an: {a: np.empty(n_c, dtype=np.float64) for a in arms} for an in arm_names}
    cen_x = {an: {a: np.empty(n_c, dtype=np.float64) for a in arms} for an in arm_names}

    for i in range(n_c):
        sc = float(px_scale[i])
        sig = float(sigma_sky[i])
        gn = max(float(gain[i]), 10.0)
        bname = BINS[int(bin_id[i])]
        tid = int(tile_id[i])

        rng_i = np.random.default_rng(int(seeds[i]))
        z_shot = rng_i.normal(0.0, 1.0, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        z_repl = rng_i.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
        bg = sky_stamps[i].astype(np.float32)
        bmk = sky_masks[i].astype(bool)

        fwhm_t = moffat_fwhm_from_T(float(T_t[i]), beta=PSF_BETA)
        fwhm_m = moffat_fwhm_from_T(float(T_m[i]), beta=PSF_BETA)
        cy_true = half + float(dy_sub[i])
        cx_true = half + float(dx_sub[i])

        # Isotropic external-band PSF (uncorrelated with MegaCam r-band PSF ellipticity)
        p_ext = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t, flux=1.0)
        ext_gal_by_g: dict[float, np.ndarray] = {}
        for g_val in (0.0, +G_TRUE, -G_TRUE):
            gal_g = galsim.Sersic(
                n=float(n_ser[i]), half_light_radius=float(hlr[i]), flux=float(flux[i]), trunc=4.5 * float(hlr[i]),
            ).shear(g1=float(e1[i]), g2=float(e2[i]))
            if g_val != 0.0:
                gal_g = gal_g.shear(g1=g_val, g2=0.0)
            gal_g = gal_g.shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)
            ext_gal_by_g[g_val] = galsim.Convolve([gal_g, p_ext]).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto"
            ).array.astype(np.float32)

        # Compute external-band centroids for each empirical offset model (CRN across +-g and +-e_PSF!)
        ext_cen_by_g: dict[tuple[str, float], tuple[float, float]] = {}
        for m_idx, mname in enumerate(arm_models.keys()):
            mod: EmpiricalOffsetModel = arm_models[mname][bname]
            tmx, tmy = tile_mu_draws[mname][tid]
            for g_val in (0.0, +G_TRUE, -G_TRUE):
                rng_ext = np.random.default_rng(int(seeds[i]) + 40000000 + m_idx * 100003)
                # External-band photon noise centroid
                sig_ext = sig / max(mod.ext_snr_ratio, 0.25)
                im_ext = ext_gal_by_g[g_val] + rng_ext.normal(0.0, sig_ext, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
                ey0, ex0 = measure_windowed_centroid(im_ext, sig_ext, init_center=(cy_true, cx_true))
                # Empirical real-sky astrometric + tile WCS + coherent DCR + color-knot offset
                off_x_px, off_y_px = sample_empirical_centroid_offsets_px(
                    mod,
                    n_objects=1,
                    pixel_scale_arcsec=sc,
                    rng=rng_ext,
                    colors=np.array([float(gr[i])]),
                    tan_z=np.array([float(tan_z[i])]),
                    tile_mu_x_arcsec=float(tmx),
                    tile_mu_y_arcsec=float(tmy),
                )
                ext_cen_by_g[(mname, g_val)] = (ey0 + float(off_y_px[0]), ex0 + float(off_x_px[0]))

        # Render the 4 MegaCam r-band coadd arms: ep=(+e, 0), em=(-e, 0), gp=(+e, +g), gm=(+e, -g)
        psf_cache: dict[float, tuple[galsim.GSObject, np.ndarray]] = {}
        for sgn in (+1.0, -1.0):
            et1, et2 = sgn * float(e1_t[i]), sgn * float(e2_t[i])
            em1, em2 = sgn * float(e1_m[i]), sgn * float(e2_m[i])
            pt = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_t, flux=1.0).shear(e1=et1, e2=et2)
            pm = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m, flux=1.0).shear(e1=em1, e2=em2)
            pim = pm.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array.astype(np.float32)
            psf_cache[sgn] = (pt, pim)

        for aname, sgn, g_val in (("ep", +1.0, 0.0), ("em", -1.0, 0.0), ("gp", +1.0, +G_TRUE), ("gm", +1.0, -G_TRUE)):
            pt, pim = psf_cache[sgn]
            gal_base = galsim.Sersic(
                n=float(n_ser[i]), half_light_radius=float(hlr[i]), flux=float(flux[i]), trunc=4.5 * float(hlr[i]),
            ).shear(g1=float(e1[i]), g2=float(e2[i]))
            if g_val != 0.0:
                gal_base = gal_base.shear(g1=g_val, g2=0.0)
            gal_base = gal_base.shift(float(dx_sub[i]) * sc, float(dy_sub[i]) * sc)
            gal_im = galsim.Convolve([gal_base, pt]).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, method="auto"
            ).array.astype(np.float32)
            shot = z_shot * np.sqrt(np.maximum(gal_im, 0.0) / gn).astype(np.float32)
            comb = bg + gal_im + shot

            mk_ub = build_uberseg_mask(comb, sigma_sky=sig, base_mask=bmk, center=(cy_true, cx_true))
            comb_gs = np.where(mk_ub, z_repl, comb).astype(np.float32)
            comb_gs = np.where(bmk, 0.0, comb_gs).astype(np.float32)

            imgs[aname][i] = comb_gs
            mks[aname][i] = bmk
            psfs[aname][i] = pim

            cen_y["baseline_true_cen"][aname][i] = cy_true
            cen_x["baseline_true_cen"][aname][i] = cx_true

            cy_c, cx_c = measure_windowed_centroid(comb_gs, sig, init_center=(cy_true, cx_true))
            cen_y["baseline_coupled_round"][aname][i] = cy_c
            cen_x["baseline_coupled_round"][aname][i] = cx_c

            for mname in arm_models.keys():
                ey, ex = ext_cen_by_g[(mname, g_val)]
                cen_y[mname][aname][i] = ey
                cen_x[mname][aname][i] = ex

    return s0, {"imgs": imgs, "mks": mks, "psfs": psfs, "cen_y": cen_y, "cen_x": cen_x}


def _subset(d: dict[str, np.ndarray], m: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[m] for k, v in d.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--n-workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    log(f"=== River 1 Wave 12 Stage 2: Empirical-Offset Real-Sky Balrog Stress Test (n_tiles={args.n_tiles}, workers={args.n_workers}) ===")
    census = json.loads(STAGE1_CENSUS_JSON.read_text())
    arm_models = build_empirical_arm_models(census)
    vis_bins = census["unions_r_vs_euclid_dr1_vis"]["galaxies_by_bin"]

    tiles = select_diverse_unions_tiles(n_tiles=args.n_tiles)
    burst9 = dict(np.load(BURST9_NPZ))

    n_pairs_tot = len(tiles) * len(BINS) * PAIRS_PER_BIN_TILE
    n_obj_tot = 2 * n_pairs_tot

    # Pre-draw coherent per-tile WCS offsets for each arm (shared by all galaxies on tile ti)
    rng_tile = np.random.default_rng(SEED + 888888)
    tile_mu_draws: dict[str, list[tuple[float, float]]] = {}
    for mname, bdict in arm_models.items():
        m0 = bdict["S1"]
        draws = []
        for _ in range(len(tiles)):
            tx = float(rng_tile.normal(0.0, m0.tile_mu_sigma_x)) if m0.tile_mu_sigma_x > 0.0 else 0.0
            ty = float(rng_tile.normal(0.0, m0.tile_mu_sigma_y)) if m0.tile_mu_sigma_y > 0.0 else 0.0
            draws.append((tx, ty))
        tile_mu_draws[mname] = draws

    flux = np.empty(n_obj_tot, dtype=np.float64)
    hlr = np.empty(n_obj_tot, dtype=np.float64)
    n_ser = np.empty(n_obj_tot, dtype=np.float64)
    e1 = np.empty(n_obj_tot, dtype=np.float64)
    e2 = np.empty(n_obj_tot, dtype=np.float64)
    dx = np.empty(n_obj_tot, dtype=np.float64)
    dy = np.empty(n_obj_tot, dtype=np.float64)
    gr = np.empty(n_obj_tot, dtype=np.float64)
    tan_z = np.empty(n_obj_tot, dtype=np.float64)
    sig = np.empty(n_obj_tot, dtype=np.float64)
    gain = np.empty(n_obj_tot, dtype=np.float64)
    px = np.empty(n_obj_tot, dtype=np.float64)
    pair_id = np.empty(n_obj_tot, dtype=np.int64)
    tile_id = np.empty(n_obj_tot, dtype=np.int64)
    bin_id = np.empty(n_obj_tot, dtype=np.int8)
    seeds = np.empty(n_obj_tot, dtype=np.int64)
    sky_stamps = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    sky_masks = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    T_t = np.empty(n_obj_tot, dtype=np.float64)
    e1_t = np.empty(n_obj_tot, dtype=np.float64)
    e2_t = np.empty(n_obj_tot, dtype=np.float64)
    T_m = np.empty(n_obj_tot, dtype=np.float64)
    e1_m = np.empty(n_obj_tot, dtype=np.float64)
    e2_m = np.empty(n_obj_tot, dtype=np.float64)

    p_cursor = 0
    for ti, tinfo in enumerate(tiles):
        sig_t = float(tinfo["sigma_sky_adu"])
        gain_t = float(tinfo["gain"])
        sc_t = float(tinfo["pixel_scale"])
        iq_t = float(tinfo["iqfinal"])
        T_tile = 2.0 * (iq_t / 2.35482) ** 2
        tz_t = float(meridian_tan_z(np.array([float(tinfo["dec"])]), MAUNAKEA_LAT_DEG)[0])

        for bi, bname in enumerate(BINS):
            tb_key = ti * 10 + bi
            rng_gal = np.random.default_rng(SEED + tb_key * 100003)
            gr_mean = float(vis_bins[bname]["med_gr"])
            gr_std = float(vis_bins[bname].get("std_gr", 0.35))
            gal = sample_dr1_galaxies(
                burst9, bname, PAIRS_PER_BIN_TILE, sig_t, iq_t, sc_t, gr_mean, gr_std, rng_gal
            )
            st_p, mk_p = extract_real_sky_stamps_for_tile(tinfo, PAIRS_PER_BIN_TILE, seed=SEED + 2000000 + tb_key * 10007)

            # Empirical MegaCam coadd PSF + static_res_rbf residual distribution (Wave 6/10/11)
            rng_psf = np.random.default_rng(SEED + 1000000 + tb_key * 10007)
            t_tr = np.clip(T_tile * rng_psf.normal(1.0, 0.035, size=PAIRS_PER_BIN_TILE), 0.05, 0.60)
            e1_tr = np.clip(rng_psf.normal(0.0, 0.025, size=PAIRS_PER_BIN_TILE), -0.15, 0.15)
            e2_tr = np.clip(rng_psf.normal(0.0, 0.025, size=PAIRS_PER_BIN_TILE), -0.15, 0.15)
            t_md = np.clip(t_tr * (1.0 + rng_psf.normal(0.0, 0.004, size=PAIRS_PER_BIN_TILE)), 0.05, 0.60)
            e1_md = np.clip(e1_tr + rng_psf.normal(0.0, 0.0022, size=PAIRS_PER_BIN_TILE), -0.15, 0.15)
            e2_md = np.clip(e2_tr + rng_psf.normal(0.0, 0.0022, size=PAIRS_PER_BIN_TILE), -0.15, 0.15)

            o0 = 2 * p_cursor
            o1 = o0 + 2 * PAIRS_PER_BIN_TILE
            flux[o0:o1] = gal["flux"]
            hlr[o0:o1] = gal["hlr"]
            n_ser[o0:o1] = gal["n_ser"]
            e1[o0:o1] = gal["e1"]
            e2[o0:o1] = gal["e2"]
            dx[o0:o1] = gal["dx"]
            dy[o0:o1] = gal["dy"]
            gr[o0:o1] = gal["gr"]
            tan_z[o0:o1] = tz_t
            sig[o0:o1] = sig_t
            gain[o0:o1] = gain_t
            px[o0:o1] = sc_t
            pids = np.arange(p_cursor, p_cursor + PAIRS_PER_BIN_TILE, dtype=np.int64)
            pair_id[o0:o1] = np.concatenate([pids, pids])
            tile_id[o0:o1] = ti
            bin_id[o0:o1] = bi
            pair_seeds = SEED + 5000000 + tb_key * 10000 + np.arange(PAIRS_PER_BIN_TILE, dtype=np.int64)
            seeds[o0:o1] = np.concatenate([pair_seeds, pair_seeds])
            sky_stamps[o0:o1] = np.concatenate([st_p, st_p], axis=0)
            sky_masks[o0:o1] = np.concatenate([mk_p, mk_p], axis=0)
            T_t[o0:o1] = np.concatenate([t_tr, t_tr])
            e1_t[o0:o1] = np.concatenate([e1_tr, e1_tr])
            e2_t[o0:o1] = np.concatenate([e2_tr, e2_tr])
            T_m[o0:o1] = np.concatenate([t_md, t_md])
            e1_m[o0:o1] = np.concatenate([e1_md, e1_md])
            e2_m[o0:o1] = np.concatenate([e2_md, e2_md])
            p_cursor += PAIRS_PER_BIN_TILE

    log(f"Prepared 20-tile catalog ({n_pairs_tot:,} pairs, {n_obj_tot:,} galaxies) in {time.time() - t0:.1f}s")

    # Parallel stamp rendering + external-band centroid sampling
    t_ren = time.time()
    chunk = max(1, (n_obj_tot + args.n_workers - 1) // args.n_workers)
    tasks = []
    for s0 in range(0, n_obj_tot, chunk):
        s1 = min(n_obj_tot, s0 + chunk)
        tasks.append((
            s0, flux[s0:s1], hlr[s0:s1], n_ser[s0:s1], e1[s0:s1], e2[s0:s1], dx[s0:s1], dy[s0:s1],
            gr[s0:s1], tan_z[s0:s1], bin_id[s0:s1], tile_id[s0:s1],
            T_t[s0:s1], e1_t[s0:s1], e2_t[s0:s1], T_m[s0:s1], e1_m[s0:s1], e2_m[s0:s1],
            sky_stamps[s0:s1], sky_masks[s0:s1], sig[s0:s1], gain[s0:s1], px[s0:s1], seeds[s0:s1],
            arm_models, tile_mu_draws,
        ))

    arms = ("ep", "em", "gp", "gm")
    arm_names = ("baseline_true_cen", "baseline_coupled_round") + tuple(arm_models.keys())
    imgs = {a: np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mks = {a: np.zeros((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    psfs = {a: np.empty((n_obj_tot, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    cen_y = {an: {a: np.empty(n_obj_tot, dtype=np.float64) for a in arms} for an in arm_names}
    cen_x = {an: {a: np.empty(n_obj_tot, dtype=np.float64) for a in arms} for an in arm_names}

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.n_workers, mp_context=ctx) as pool:
        for s0, res in pool.map(_render_chunk, tasks):
            nc = len(res["imgs"]["ep"])
            for a in arms:
                imgs[a][s0 : s0 + nc] = res["imgs"][a]
                mks[a][s0 : s0 + nc] = res["mks"][a]
                psfs[a][s0 : s0 + nc] = res["psfs"][a]
                for an in arm_names:
                    cen_y[an][a][s0 : s0 + nc] = res["cen_y"][an][a]
                    cen_x[an][a][s0 : s0 + nc] = res["cen_x"][an][a]
    log(f"Rendered stamps + 10 centroid grids in {time.time() - t_ren:.1f}s")

    # Load star-only MegaCam coadd rho_0, rho_1, rho_2 for exact Wave 10/11 dxi_+/xi_+ budget
    w6 = json.loads(W6_REAL_COADD_JSON.read_text())
    w6_rbf = w6["real_coadd_bmodes"]["all_real_coadd_allvisits"]["static_res_rbf"]
    w10 = json.loads(W10_SUMMARY_JSON.read_text())
    star_rho0 = w10["real_star_rho0_and_ep_mx2"]
    theta = np.asarray(w6_rbf["theta_arcmin"], dtype=np.float64)
    prod_mask = theta >= 3.0
    rho0_xip = np.asarray(star_rho0["rho0_xip"], dtype=np.float64)[prod_mask]
    r1_xip = np.asarray(w6_rbf["rho1_xip"], dtype=np.float64)[prod_mask]
    r2_xip = np.asarray(w6_rbf["rho2_xip"], dtype=np.float64)[prod_mask]
    xi_base = (1.4e-4 * (theta / 1.0) ** (-0.78) * np.exp(-theta / 180.0))[prod_mask]
    tomo_xi_scale = {"pooled": 1.0, "S1": 0.35, "S2": 0.85, "S3": 1.45, "S4": 2.25}

    # Evaluate genshear gs_0.4_smooth for each arm
    half = (STAMP_SIZE - 1) / 2.0
    all_metrics: dict[str, dict[str, object]] = {}
    raw_metrics_obj: dict[str, dict[str, object]] = {}
    budgets: dict[str, dict[str, object]] = {}

    for an in arm_names:
        t_a = time.time()
        gs_ep = run_gs_0p4_smooth(imgs["ep"], mks["ep"], psfs["ep"], cen_y[an]["ep"], cen_x[an]["ep"], sig, px, seeds)
        gs_em = run_gs_0p4_smooth(imgs["em"], mks["em"], psfs["em"], cen_y[an]["em"], cen_x[an]["em"], sig, px, seeds)
        gs_gp = run_gs_0p4_smooth(imgs["gp"], mks["gp"], psfs["gp"], cen_y[an]["gp"], cen_x[an]["gp"], sig, px, seeds)
        gs_gm = run_gs_0p4_smooth(imgs["gm"], mks["gm"], psfs["gm"], cen_y[an]["gm"], cen_x[an]["gm"], sig, px, seeds)

        all_metrics[an] = {}
        raw_metrics_obj[an] = {}
        budgets[an] = {}
        for sc, mask in [("pooled", np.ones(n_obj_tot, dtype=bool))] + [(b, bin_id == bi) for bi, b in enumerate(BINS)]:
            met = score_paired_genshear(
                _subset(gs_ep, mask), _subset(gs_em, mask),
                _subset(gs_gp, mask), _subset(gs_gm, mask),
                pair_id[mask], tile_id[mask], e1_m[mask], e2_m[mask], g_true=G_TRUE,
            )
            raw_metrics_obj[an][sc] = met
            dy_p = (cen_y[an]["ep"][mask] - (half + dy[mask])) * px[mask]
            dx_p = (cen_x[an]["ep"][mask] - (half + dx[mask])) * px[mask]
            entry = {k: v for k, v in asdict(met).items() if not k.startswith("jk_")}
            entry["cen_rms_arcsec"] = float(np.sqrt(np.mean(dx_p**2 + dy_p**2)))
            entry["cen_rms_1d_arcsec"] = float(np.sqrt(0.5 * np.mean(dx_p**2 + dy_p**2)))
            entry["mean_dx_arcsec"] = float(np.mean(dx_p))
            entry["mean_dy_arcsec"] = float(np.mean(dy_p))
            all_metrics[an][sc] = entry

            budgets[an][sc] = compute_xi_plus_budget_frac(
                met.alpha_psf, rho0_xip, r1_xip, r2_xip, xi_base * tomo_xi_scale[sc], beta=1.0, budget_frac=0.003
            )

        mp = all_metrics[an]["pooled"]
        s4b = budgets[an]["S4"]
        log(
            f"  [{an:26s}] a={mp['alpha_psf']:+.4f}+/-{mp['alpha_psf_err']:.4f} | "
            f"m={mp['m']:+.4f}+/-{mp['m_err']:.4f} | c1={mp['c1']:+.5f}+/-{mp['c1_err']:.5f} | "
            f"FoM/p={mp['fom_per_pair']:.2f} | S4 xi={s4b['max_abs_frac_leakage_pct']:.3f}% | "
            f"cen1d={mp['cen_rms_1d_arcsec']:.4f}\" ({time.time() - t_a:.1f}s)"
        )

    # Correlated CRN contrasts vs baseline_true_cen and vs baseline_coupled_round
    contrasts_vs_true: dict[str, dict[str, object]] = {}
    contrasts_vs_coupled: dict[str, dict[str, object]] = {}
    for an in arm_names:
        contrasts_vs_true[an] = {}
        contrasts_vs_coupled[an] = {}
        for sc in ("pooled",) + BINS:
            contrasts_vs_true[an][sc] = asdict(
                compute_paired_contrast(raw_metrics_obj[an][sc], raw_metrics_obj["baseline_true_cen"][sc])
            )
            contrasts_vs_coupled[an][sc] = asdict(
                compute_paired_contrast(raw_metrics_obj[an][sc], raw_metrics_obj["baseline_coupled_round"][sc])
            )

    # Load Wave 11 reference benchmarks (split_2_3_cross & mcal_0.707) for direct comparison
    w11_ref = {}
    if W11_SUMMARY_JSON.exists():
        w11 = json.loads(W11_SUMMARY_JSON.read_text())
        for rk in ("baseline_true_cen", "split_2_3_cross", "mcal_0.707_coupled_round"):
            if rk in w11.get("recipes", {}):
                w11_ref[rk] = {
                    sc: {
                        "fom_per_pair": w11["recipes"][rk][sc]["fom_per_pair"],
                        "alpha_psf": w11["recipes"][rk][sc]["alpha_psf"],
                        "m": w11["recipes"][rk][sc]["m"],
                    }
                    for sc in ("pooled",) + BINS
                }

    out = {
        "schema_version": "r1_w12_empirical_offset_balrog_v1",
        "blinding_guardrail": "STRICT_INJECTED_MOCK_BALROG_ONLY_ZERO_REAL_GALAXY_SHEAR",
        "euclid_dr1_only": True,
        "n_tiles": len(tiles),
        "n_pairs_total": n_pairs_tot,
        "n_galaxies_per_arm": n_obj_tot,
        "runtime_sec": float(time.time() - t0),
        "tile_decs_deg": [float(t["dec"]) for t in tiles],
        "tile_tanz_range": [
            float(np.min(meridian_tan_z(np.array([t["dec"] for t in tiles]), MAUNAKEA_LAT_DEG))),
            float(np.max(meridian_tan_z(np.array([t["dec"] for t in tiles]), MAUNAKEA_LAT_DEG))),
        ],
        "empirical_models": {
            mname: {b: asdict(mod) for b, mod in bdict.items()}
            for mname, bdict in arm_models.items()
        },
        "arms": all_metrics,
        "xi_plus_budgets_ge_3arcmin": budgets,
        "contrasts_vs_true_cen": contrasts_vs_true,
        "contrasts_vs_coupled_round": contrasts_vs_coupled,
        "wave11_reference": w11_ref,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as fp:
        json.dump(out, fp, indent=2)
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
